#!/usr/bin/env python3
"""Head-to-head benchmark of three occupancy physics regimes through the four-cell GAME evaluator.

Compares on identical splits, scanners, and seeds:
  1. Continuous baselines:
       - additive_pwm             : independent sigmoid PWM sum (no 3D, no search floor, no reservoir)
       - continuous_c10_boltzmann : occupancy-gated C=10 3D Boltzmann (smooth tails, no search floor)
  2. Piecewise-smooth search-floor + finite TF copy-number reservoir:
       - search_floor_reservoir_c10 : exact zero below learned per-TF tau_ns, finite reservoir N_k,
                                      C=10 3D steric competition + opposite-groove synergy
  3. Discrete models:
       - discrete_ste_c10           : SearchFloorReservoirC10Net with STE hard {0, 1} forward occupancy
       - discrete_hard_from_sfr     : PureDiscreteC10Model (hard tau_ns, integer max_copies, discrete
                                      greedy C=10 clash exclusion + closed-form ridge/logistic readout)
                                      using scanner/tau/copies from search_floor_reservoir_c10
       - discrete_hard_standalone   : (fixed-PWM tasks only) PureDiscreteC10Model with ZERO gradient
                                      descent — raw fixed PWMs + raw TFin3D footprints, tuning only a
                                      single global tau_ns and integer max_copies on validation loss

Evaluated across four benchmarks:
  1. vep_3d_cooccupancy_unseen_pairs : 8 real TFin3D TFs, 10 unseen pairs, 1-bp causal & neutral SNVs
  2. feature_kept_sahu               : real 80-bp Sahu sequences, quantitative 48-word truth,
                                       de-novo learned filters (NO word-catalog leakage), uniform &
                                       Markov site-preserving redraws, 1-bp causal & neutral SNVs
  3. exp_sahu_signal_vs_shuffle      : real human STARR-seq vs. shuffled, 48 Tier-1 human TF PFMs
  4. exp_dream_demo                  : real measured yeast promoter expression, 32 learned filters
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BUILDERS = HERE / "builders"
for d in (str(HERE), str(BUILDERS)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_experimental import build_dream_demo, build_sahu_signal_vs_shuffle  # noqa: E402
from build_feature_kept import build_feature_kept  # noqa: E402
from evaluator import evaluate_native, verify_native_game_equivalence  # noqa: E402
from footprint_layer import (  # noqa: E402
    AdditivePWMNet,
    FootprintC10BoltzmannNet,
    StrandTiedScanner,
    load_compact_atlas,
    seqs_to_onehot,
)
from run_footprint_benchmark import build_dna_3d_cooccupancy_vep_bundle  # noqa: E402
from schema import load_bundle, parse_vector  # noqa: E402
from search_floor_models import PureDiscreteC10Model, SearchFloorReservoirC10Net  # noqa: E402


def _split_arrays(bundle) -> tuple[list[str], np.ndarray, list[str], np.ndarray, list[str], np.ndarray, bool]:
    is_cls = bundle.prediction_type == "classification"
    tr_s, tr_y, va_s, va_y, te_s, te_y = [], [], [], [], [], []
    for row in bundle.sequences:
        sp = row["split"]
        y = float(parse_vector(row, "label", 1)[0])
        if sp == "train":
            tr_s.append(row["sequence"])
            tr_y.append(y)
        elif sp == "val":
            va_s.append(row["sequence"])
            va_y.append(y)
        elif sp == "test":
            te_s.append(row["sequence"])
            te_y.append(y)
    return (
        tr_s, np.asarray(tr_y, dtype=np.float32),
        va_s, np.asarray(va_y, dtype=np.float32),
        te_s, np.asarray(te_y, dtype=np.float32),
        is_cls,
    )


def _train_torch_model(
    model: torch.nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    is_cls: bool,
    epochs: int,
    lr: float,
    batch_size: int = 128,
    weight_decay: float = 1e-4,
    seed: int = 17,
) -> tuple[float, float]:
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    n = X_tr.shape[0]
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            yb = y_tr[idx]
            opt.zero_grad()
            pred = model(xb)
            if is_cls:
                loss = F.binary_cross_entropy_with_logits(pred, yb)
            else:
                loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(X_va)
            vloss = float(
                F.binary_cross_entropy_with_logits(vp, y_va).item()
                if is_cls
                else F.mse_loss(vp, y_va).item()
            )
            if vloss < best_val:
                best_val = vloss
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return time.perf_counter() - t0, best_val


def _null_snv_diagnostics(bundle, predict_fn) -> dict[str, float | None]:
    if not bundle.variants:
        return dict(frac_zero_null_snv=None, null_median_abs=None, null_p95_abs=None)
    null_rows = [
        r for r in bundle.variants
        if r.get("split") in ("test_locus", "test") and r.get("kind") == "neutral_bg"
    ]
    if not null_rows:
        return dict(frac_zero_null_snv=None, null_median_abs=None, null_p95_abs=None)
    refs = [r["ref_seq"] for r in null_rows]
    alts = [r["alt_seq"] for r in null_rows]
    pr = np.asarray(predict_fn(refs), dtype=np.float64).reshape(-1)
    pa = np.asarray(predict_fn(alts), dtype=np.float64).reshape(-1)
    ad = np.abs(pa - pr)
    return dict(
        frac_zero_null_snv=float(np.mean(ad < 1e-7)),
        null_median_abs=float(np.median(ad)),
        null_p95_abs=float(np.percentile(ad, 95)),
    )


def _soft_pwms_from_words(words: list[str], width: int = 7) -> np.ndarray:
    """Build realistic soft log-odds PWMs (p_match=0.80, p_mismatch=0.067) from a word catalog.

    Each word is centered in a width-7 filter with zero-padded flanks; 1-2 bp mismatches retain
    positive sub-consensus scores just like real JASPAR/SELEX PWMs, creating realistic background
    clutter tails on real genomic DNA while providing zero access to feature weights or active/null status.
    """
    bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    match_sc = float(np.log(0.80 / 0.25))      # +1.163
    mismatch_sc = float(np.log(0.0667 / 0.25))  # -1.321
    pwms = np.zeros((len(words), 4, width), dtype=np.float32)
    for k, w in enumerate(words):
        off = (width - len(w)) // 2
        for j, ch in enumerate(w):
            pwms[k, :, off + j] = mismatch_sc
            pwms[k, bmap[ch], off + j] = match_sc
    return pwms


def _fit_best_discrete(
    build_fn,
    grid: list[tuple],
    X_tr: torch.Tensor,
    y_tr: np.ndarray,
    X_va: torch.Tensor,
    y_va: np.ndarray,
    is_cls: bool,
) -> tuple[PureDiscreteC10Model, dict, float, float]:
    t0 = time.perf_counter()
    best_model = None
    best_val = float("inf")
    best_cfg = {}
    for g1, g2 in grid:
        m = build_fn(g1, g2)
        m.fit(X_tr, y_tr, X_va, y_va)
        vp = m.predict(X_va)
        if is_cls:
            # Stable BCE with logits
            vp_c = np.clip(vp, -30.0, 30.0)
            vloss = float(np.mean(np.logaddexp(0.0, vp_c) - y_va * vp_c))
        else:
            vloss = float(np.mean((vp - y_va) ** 2))
        if vloss < best_val:
            best_val = vloss
            best_model = m
            best_cfg = dict(p1=g1, p2=g2)
    return best_model, best_cfg, time.perf_counter() - t0, best_val


def run_bundle_comparison(
    bundle_dir: Path,
    *,
    entries: list[dict] | None,
    pwms: np.ndarray | None,
    trainable_scanner: bool,
    n_learned_filters: int = 32,
    filter_width: int = 9,
    epochs: int = 30,
    lr: float = 0.02,
    seed: int = 17,
    check_game_equiv: bool = False,
) -> dict:
    bundle = load_bundle(bundle_dir)
    tr_s, tr_y, va_s, va_y, te_s, te_y, is_cls = _split_arrays(bundle)
    X_tr = seqs_to_onehot(tr_s)
    X_va = seqs_to_onehot(va_s)
    X_te = seqs_to_onehot(te_s)
    y_tr_t = torch.tensor(tr_y, dtype=torch.float32)
    y_va_t = torch.tensor(va_y, dtype=torch.float32)

    fps = [e["footprint"] for e in entries] if entries is not None else None
    cal_q = 0.97 if trainable_scanner else 0.998
    bs = 64 if len(tr_s) <= 600 else 128
    X_cal = X_tr[: min(512, len(X_tr))]

    def make_scanner() -> StrandTiedScanner:
        if pwms is not None:
            return StrandTiedScanner(init_pwms=pwms, trainable=trainable_scanner, seed=seed)
        return StrandTiedScanner(init_pwms=None, K=n_learned_filters, width=filter_width, trainable=True, seed=seed)

    sfr_smooth = SearchFloorReservoirC10Net(
        make_scanner(),
        footprints=fps,
        out_dim=1,
        n_steps=2,
        train_footprints=trainable_scanner,
        ste_binary=False,
        init_tau_ns=0.0,
        init_copy_number=2.5,
        seed=seed,
    )
    sfr_smooth.calibrate_search_floor_from_dna(X_cal, quantile=cal_q)

    sfr_ste = SearchFloorReservoirC10Net(
        make_scanner(),
        footprints=fps,
        out_dim=1,
        n_steps=2,
        train_footprints=trainable_scanner,
        ste_binary=True,
        init_tau_ns=0.0,
        init_copy_number=2.5,
        seed=seed,
    )
    sfr_ste.calibrate_search_floor_from_dna(X_cal, quantile=cal_q)

    torch_models: dict[str, torch.nn.Module] = {
        "additive_pwm": AdditivePWMNet(make_scanner(), out_dim=1),
        "continuous_c10_boltzmann": FootprintC10BoltzmannNet(
            make_scanner(),
            footprints=fps,
            out_dim=1,
            n_steps=2,
            train_footprints=trainable_scanner,
            seed=seed,
        ),
        "search_floor_reservoir_c10": sfr_smooth,
        "discrete_ste_c10": sfr_ste,
    }

    results: dict[str, dict] = {}
    game_equiv: dict[str, dict] = {}
    trained_sfr: SearchFloorReservoirC10Net | None = None

    for name, model in torch_models.items():
        fit_s, best_val = _train_torch_model(
            model, X_tr, y_tr_t, X_va, y_va_t,
            is_cls=is_cls, epochs=epochs, lr=lr, batch_size=bs, seed=seed,
        )

        def make_predict(m: torch.nn.Module, cls_flag: bool):
            @torch.no_grad()
            def _pred(seqs: list[str]) -> np.ndarray:
                m.eval()
                out = []
                for i in range(0, len(seqs), 256):
                    xb = seqs_to_onehot(seqs[i : i + 256])
                    logits = m(xb)
                    vals = torch.sigmoid(logits) if cls_flag else logits
                    out.append(vals.detach().cpu().numpy())
                return np.concatenate(out, axis=0).astype(np.float64)
            return _pred

        predict_fn = make_predict(model, is_cls)
        ev = evaluate_native(bundle, predict_fn, predictor_name=name)
        diag: dict[str, float | None] = _null_snv_diagnostics(bundle, predict_fn)
        if isinstance(model, SearchFloorReservoirC10Net):
            with torch.no_grad():
                _, p_te = model.forward_with_occupancy(X_te)
                diag["frac_zero_occ"] = float((p_te == 0.0).float().mean().item())
                diag["median_tau_ns"] = float(model.tau_ns.median().item())
                diag["median_copy_N"] = float(model.copy_numbers().median().item())
            if name == "search_floor_reservoir_c10":
                trained_sfr = model

        results[name] = dict(
            fit_s=round(fit_s, 2),
            val_loss=round(best_val, 4),
            params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            diagnostics=diag,
            scores=ev["scores"],
        )
        if check_game_equiv and name == "search_floor_reservoir_c10":
            eq = verify_native_game_equivalence(bundle, predict_fn, predictor_name=name, batch_size=128, atol=1e-5)
            game_equiv[name] = dict(max_pred_diff=eq["max_pred_diff"], max_metric_diff=eq["max_metric_diff"])

    # Pure discrete model 1: distilled from trained SearchFloorReservoirC10Net (hard 0/1 placement + ridge/logistic).
    assert trained_sfr is not None
    shift_grid = [(sh, ct) for sh in (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0) for ct in (0.35, 0.45)]
    disc_sfr, cfg_sfr, fit_ds, val_ds = _fit_best_discrete(
        lambda sh, ct: PureDiscreteC10Model.from_reservoir_net(
            trained_sfr, tau_shift=sh, clash_thr=ct, opp_thr=0.50, is_classification=is_cls
        ),
        shift_grid,
        X_tr, tr_y, X_va, va_y, is_cls,
    )

    def make_disc_predict(dm: PureDiscreteC10Model, cls_flag: bool):
        def _pred(seqs: list[str]) -> np.ndarray:
            out = []
            for i in range(0, len(seqs), 256):
                xb = seqs_to_onehot(seqs[i : i + 256])
                raw = dm.predict(xb)
                vals = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0))) if cls_flag else raw
                out.append(vals)
            return np.concatenate(out, axis=0).astype(np.float64)
        return _pred

    pred_ds = make_disc_predict(disc_sfr, is_cls)
    ev_ds = evaluate_native(bundle, pred_ds, predictor_name="discrete_hard_from_sfr")
    feats_te = disc_sfr.extract_discrete_features(X_te)
    diag_ds = _null_snv_diagnostics(bundle, pred_ds)
    diag_ds.update(
        mean_bound_sites_per_seq=float(feats_te[:, : disc_sfr.K].sum(axis=1).mean()),
        mean_opp_pairs_per_seq=float(feats_te[:, disc_sfr.K].mean()),
        selected_tau_shift=cfg_sfr["p1"],
        selected_clash_thr=cfg_sfr["p2"],
    )
    results["discrete_hard_from_sfr"] = dict(
        fit_s=round(fit_ds, 2),
        val_loss=round(val_ds, 4),
        params=int(disc_sfr.K + 2),  # readout weights + intercept (plus inherited scanner/thresholds)
        diagnostics=diag_ds,
        scores=ev_ds["scores"],
    )
    if check_game_equiv:
        eq = verify_native_game_equivalence(bundle, pred_ds, predictor_name="discrete_hard_from_sfr", batch_size=128, atol=1e-5)
        game_equiv["discrete_hard_from_sfr"] = dict(max_pred_diff=eq["max_pred_diff"], max_metric_diff=eq["max_metric_diff"])

    # Pure discrete model 2 (fixed-PWM tasks only): standalone ZERO-backprop pure discrete baseline!
    if not trainable_scanner and pwms is not None:
        raw_scanner = make_scanner()
        # Render exact structural C=10 footprint kernels without any training.
        tmp_net = SearchFloorReservoirC10Net(raw_scanner, footprints=fps, n_steps=1, train_footprints=False, seed=seed)
        with torch.no_grad():
            F_kern_raw = tmp_net.render_kernels().detach().cpu().numpy()
            a_cal = raw_scanner(X_cal)  # [B, 2K, L]
            K_raw = raw_scanner.K
            a_tf = torch.cat([a_cal[:, :K_raw, :], a_cal[:, K_raw:, :]], dim=2).permute(1, 0, 2).reshape(K_raw, -1)
            q_taus = {
                q: torch.quantile(a_tf, q, dim=1).cpu().numpy().astype(np.float64)
                for q in (0.99, 0.995, 0.998, 0.999)
            }
        # Compare both unlabeled per-TF quantile thresholds (width-invariant) and global scalar thresholds.
        standalone_grid = (
            [(("q", q), cap) for q in (0.99, 0.995, 0.998, 0.999) for cap in (1.0, 2.0, 4.0)]
            + [(("tau", tau), cap) for tau in (0.0, 1.0, 2.0) for cap in (1.0, 2.0, 4.0)]
        )

        def _build_standalone(spec, cap):
            mode, val = spec
            tau_vec = q_taus[val] if mode == "q" else np.full(raw_scanner.K, val, dtype=np.float64)
            return PureDiscreteC10Model(
                scanner=raw_scanner,
                F_kern_np=F_kern_raw,
                tau_ns_np=tau_vec,
                max_copies_np=np.full(raw_scanner.K, cap, dtype=np.float64),
                clash_thr=0.45,
                opp_thr=0.50,
                is_classification=is_cls,
            )

        disc_raw, cfg_raw, fit_dr, val_dr = _fit_best_discrete(
            _build_standalone,
            standalone_grid,
            X_tr, tr_y, X_va, va_y, is_cls,
        )
        pred_dr = make_disc_predict(disc_raw, is_cls)
        ev_dr = evaluate_native(bundle, pred_dr, predictor_name="discrete_hard_standalone")
        feats_te_r = disc_raw.extract_discrete_features(X_te)
        diag_dr = _null_snv_diagnostics(bundle, pred_dr)
        diag_dr.update(
            mean_bound_sites_per_seq=float(feats_te_r[:, : disc_raw.K].sum(axis=1).mean()),
            mean_opp_pairs_per_seq=float(feats_te_r[:, disc_raw.K].mean()),
            selected_threshold_spec=f"{cfg_raw['p1'][0]}={cfg_raw['p1'][1]}",
            selected_max_copies=int(cfg_raw["p2"]),
        )
        results["discrete_hard_standalone"] = dict(
            fit_s=round(fit_dr, 2),
            val_loss=round(val_dr, 4),
            params=int(disc_raw.K + 4),  # K+1 readout + intercept + global threshold spec + global cap
            diagnostics=diag_dr,
            scores=ev_dr["scores"],
        )

    return dict(task=bundle.manifest["task_name"], models=results, game_equiv=game_equiv)


def _fmt(v, spec: str = ".3f") -> str:
    return "N/A" if v is None else format(v, spec)


def _print_report(report: dict) -> None:
    print(f"\n=== {report['task']} ===", flush=True)
    for mname, info in report["models"].items():
        sc = info["scores"]
        st = sc["seq_total"]
        vt = sc["var_total"]
        vf = sc["var_feature"]
        dg = info["diagnostics"]
        if st.get("prediction_type") == "classification":
            rd = st.get("redraws", {}).get("dinuc_full", {})
            dauc_s = _fmt(rd.get("delta_auroc"), "+.4f")
            extra = ""
            if "frac_zero_occ" in dg:
                extra = f" | zero_occ={dg['frac_zero_occ']:.3f} tau={dg['median_tau_ns']:+.2f} N={dg['median_copy_N']:.2f}"
            elif "mean_bound_sites_per_seq" in dg:
                extra = f" | bound={dg['mean_bound_sites_per_seq']:.2f}/seq"
            print(
                f"  {mname:26s} | p={info['params']:5d} | {info['fit_s']:5.1f}s | "
                f"AUROC={_fmt(st.get('auroc'), '.4f')} AUPRC={_fmt(st.get('auprc'), '.4f')} | dinuc_dAUC={dauc_s}{extra}",
                flush=True,
            )
        else:
            line = (
                f"  {mname:26s} | p={info['params']:5d} | {info['fit_s']:5.1f}s | "
                f"seq_r={_fmt(st.get('pearson_r'))} R2={_fmt(st.get('r2'))}"
            )
            rds = st.get("redraws", {})
            if "uniform_keep_sites" in rds:
                u_rms = _fmt(rds["uniform_keep_sites"].get("pred_rms_diff"))
                m_rms = _fmt(rds.get("markov_keep_sites", {}).get("pred_rms_diff"))
                line += f" | redr_rms(U/M)={u_rms}/{m_rms}"
            elif "dinuc_full" in rds:
                dr = rds["dinuc_full"].get("delta_r")
                if dr is not None:
                    line += f" | dinuc_dr={dr:+.3f}"
            if vt.get("available"):
                nc = vf.get("neutral_clutter", {})
                f0 = dg.get("frac_zero_null_snv")
                med = dg.get("null_median_abs")
                f0_s = "" if f0 is None else f" z0={f0:.0%}"
                med_s = "" if med is None else f" med={med:.4f}"
                line += (
                    f" | SNV_r={_fmt(vt.get('snv_r'))} slp={_fmt(vt.get('snv_slope'))} "
                    f"null_rms={_fmt(nc.get('rms'), '.4f')}{med_s} "
                    f"n/c={_fmt(vf.get('null_to_causal_snv_energy_per_snv'), '.4f')}{f0_s}"
                )
            if "frac_zero_occ" in dg:
                line += f" | z_occ={dg['frac_zero_occ']:.3f} tau={dg['median_tau_ns']:+.2f} N={dg['median_copy_N']:.2f}"
            elif "mean_bound_sites_per_seq" in dg:
                line += f" | bound={dg['mean_bound_sites_per_seq']:.2f}"
            print(line, flush=True)
    if report.get("game_equiv"):
        print("  GAME HTTP equivalence:", report["game_equiv"], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, required=True)
    ap.add_argument("--sahu-signal", type=Path, required=True)
    ap.add_argument("--sahu-shuffled", type=Path, required=True)
    ap.add_argument("--dream-demo", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", default=["vep3d", "fksahu", "sahu", "dream"])
    ap.add_argument("--out", type=Path, default=Path("benchmarks/vep_game/search_floor_benchmark_results.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    entries, pwms = load_compact_atlas(args.atlas)
    print(f"Loaded TFin3D compact atlas: {len(entries)} human TF motifs (W_pad={pwms.shape[2]})", flush=True)

    all_reports: dict[str, dict] = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)

        if "vep3d" in args.tasks:
            b_vep, sel_e, sel_p = build_dna_3d_cooccupancy_vep_bundle(entries, pwms, root / "vep_3d")
            rep_vep = run_bundle_comparison(
                b_vep, entries=sel_e, pwms=sel_p, trainable_scanner=False,
                epochs=45, lr=0.03, seed=17, check_game_equiv=True,
            )
            _print_report(rep_vep)
            all_reports["vep_3d_cooccupancy"] = rep_vep

        if "fksahu" in args.tasks:
            b_fk = build_feature_kept(
                args.sahu_signal, tag="sahu", out_dir=root / "fk_sahu",
                max_seqs=1500, n_redraw_test=100, n_train_snv_loci=40, n_test_snv_loci=80,
                neutral_snvs_per_locus=2, probe_reps=2, seed=68211,
            )
            fk_bundle = load_bundle(b_fk)
            fk_words = list(dict.fromkeys(r["feature_id"] for r in fk_bundle.insertions))
            fk_soft_pwms = _soft_pwms_from_words(fk_words, width=7)
            rep_fk = run_bundle_comparison(
                b_fk, entries=None, pwms=fk_soft_pwms, trainable_scanner=False,
                epochs=25, lr=0.03, seed=17, check_game_equiv=False,
            )
            rep_fk["task"] = "feature_kept_sahu_soft_pwm"
            _print_report(rep_fk)
            all_reports["feature_kept_sahu_soft_pwm"] = rep_fk

        if "sahu" in args.tasks:
            tier1_idx = [i for i, e in enumerate(entries) if e["tier"] == 1][:48]
            t1_entries = [entries[i] for i in tier1_idx]
            t1_pwms = pwms[tier1_idx]
            b_sahu = build_sahu_signal_vs_shuffle(
                args.sahu_signal, args.sahu_shuffled, root / "exp_sahu",
                max_per_class=700, n_redraw_test=80,
            )
            rep_sahu = run_bundle_comparison(
                b_sahu, entries=t1_entries, pwms=t1_pwms, trainable_scanner=False,
                epochs=20, lr=0.02, seed=17, check_game_equiv=False,
            )
            _print_report(rep_sahu)
            all_reports["exp_sahu_signal_vs_shuffle"] = rep_sahu

        if "dream" in args.tasks:
            b_dream = build_dream_demo(args.dream_demo, root / "exp_dream", n_redraw_test=80)
            rep_dream = run_bundle_comparison(
                b_dream, entries=None, pwms=None, trainable_scanner=True,
                n_learned_filters=32, filter_width=9, epochs=25, lr=0.015, seed=17, check_game_equiv=False,
            )
            _print_report(rep_dream)
            all_reports["exp_dream_demo"] = rep_dream

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_reports, indent=2) + "\n")
    print(f"\nSaved full benchmark results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
