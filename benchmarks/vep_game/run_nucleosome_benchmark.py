#!/usr/bin/env python3
"""Controlled A/B benchmark of adjustable low-weight nucleosome competition (NucleosomeCompetitionField).

Directly compares matched `search_floor_reservoir_c10` (`use_nucleosome=False`) against
`search_floor_reservoir_c10_nuc` (`use_nucleosome=True`, initialized at low `alpha_nuc=0.02`
and free to adjust during training) on identical splits, scanners, and seeds across four tasks:
  1. vep_nuc_collaborative          : synthetic chromatin VEP (Mirny collaborative nucleosome eviction
                                      + poly(dA:dT) NDRs + 1-bp causal & neutral SNVs)
  2. vep_3d_cooccupancy_unseen_pairs: naked-DNA negative control (verifies low alpha_nuc does not
                                      degrade naked-DNA accuracy or neutral wiggle)
  3. exp_sahu_signal_vs_shuffle     : real human STARR-seq vs. shuffled (48 Tier-1 human PFMs)
  4. exp_dream_demo                 : real measured yeast promoter expression (6,369 sequences,
                                      32 de-novo learned filters — classic NDR / poly-A chromatin system)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BUILDERS = HERE / "builders"
for d in (str(HERE), str(BUILDERS)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_experimental import build_dream_demo, build_sahu_signal_vs_shuffle  # noqa: E402
from evaluator import evaluate_native, verify_native_game_equivalence  # noqa: E402
from footprint_layer import StrandTiedScanner, load_compact_atlas, seqs_to_onehot  # noqa: E402
from run_footprint_benchmark import (  # noqa: E402
    ALPHABET,
    BASE_IDX,
    _sample_consensus_site,
    build_dna_3d_cooccupancy_vep_bundle,
)
from run_search_floor_benchmark import (  # noqa: E402
    _fmt,
    _null_snv_diagnostics,
    _split_arrays,
    _train_torch_model,
)
from schema import dinucleotide_shuffle, load_bundle, write_tsv  # noqa: E402
from search_floor_models import SearchFloorReservoirC10Net  # noqa: E402


def build_nucleosome_collaborative_vep_bundle(
    atlas_entries: list[dict],
    pwms: np.ndarray,
    out_dir: Path,
    *,
    n_train: int = 400,
    n_val: int = 120,
    n_test: int = 240,
    seq_len: int = 80,
    seed: int = 8201,
) -> tuple[Path, list[dict], np.ndarray]:
    """Synthetic Mirny collaborative nucleosome-TF competition VEP bundle on 80-bp DNA.

    Uses the same 8 real human TFin3D TFs, embedded into either GC-rich (nucleosome-favoring)
    or poly(dA:dT)-containing (nucleosome-depleted) 80-bp backgrounds:
      - A single TF on GC-rich nucleosomal DNA is strongly suppressed by the nucleosome.
      - Two non-overlapping TFs 16-36 bp apart inside the same nucleosome window collaboratively
        evict the nucleosome (Mirny 2010: Z_TF = prod(1 + q_i)), unlocking high activity!
      - A poly(dA:dT) tract also excludes the nucleosome and unlocks even a single TF.
    Includes 1-bp causal TF-disrupting SNVs and background neutral SNVs (with true delta from DNA).
    """
    want_tfs = ["SPI1", "CREB1", "FOXK1", "ELK1", "HNF4A", "POU2F2", "SOX4", "SRF"]
    by_tf = {}
    for idx, e in enumerate(atlas_entries):
        if e["tf"] in want_tfs and e["tf"] not in by_tf:
            by_tf[e["tf"]] = (e, pwms[idx])
    sel_entries = [by_tf[t][0] for t in want_tfs if t in by_tf]
    sel_pwms = np.stack([by_tf[t][1] for t in want_tfs if t in by_tf], axis=0)
    K = len(sel_entries)
    tfs = [e["tf"] for e in sel_entries]
    fps = [e["footprint"] for e in sel_entries]
    scanner = StrandTiedScanner(init_pwms=sel_pwms, trainable=False)

    @torch.no_grad()
    def chromatin_truth(seqs: list[str]) -> np.ndarray:
        """Exact biophysical Mirny nucleosome-TF equilibrium truth computed purely from DNA."""
        x = seqs_to_onehot(seqs)
        a = scanner(x).numpy()  # [B, 2K, L]
        out = np.zeros(len(seqs), dtype=np.float64)
        for bi, s in enumerate(seqs):
            # Sequence-dependent nucleosome Boltzmann weight across the 80-bp enhancer:
            gc_frac = sum(1 for c in s if c in "CG") / len(s)
            aa_tt = sum(1 for i in range(len(s) - 1) if s[i : i + 2] in ("AA", "TT")) / (len(s) - 1)
            # Strong nucleosome on GC-rich DNA; depleted on poly(dA:dT)-rich DNA.
            e_nuc = 3.5 * (2.0 * gc_frac - 1.0) - 5.5 * (aa_tt - 0.125)
            w_nuc = 4.0 * math.exp(float(np.clip(e_nuc, -5.0, 5.0)))

            # Collect specific TF hits above search floor (a > 0.0) across the enhancer.
            qs = []
            for k in range(K):
                sc_pos = float(np.max(a[bi, k]))
                sc_neg = float(np.max(a[bi, K + k]))
                sc = max(sc_pos, sc_neg)
                if sc > 0.0:
                    qs.append(float(math.exp(min(sc, 6.0)) - 1.0))

            # Exact Mirny collaborative partition across the nucleosome window:
            # Z_TF = prod_i (1 + q_i); p_i = q_i / (1 + q_i + w_nuc / prod_{j != i}(1 + q_j))
            z_tf = 1.0
            for q in qs:
                z_tf *= (1.0 + q)
            p_nuc = w_nuc / (w_nuc + z_tf)
            act = 0.0
            for q in qs:
                z_others = z_tf / (1.0 + q)
                act += q / (1.0 + q + w_nuc / z_others)
            # Small basal NDR accessibility bonus + TF activation.
            out[bi] = act + 0.35 * (1.0 - p_nuc)
        return out

    rng = np.random.default_rng(seed)

    def make_seq():
        # Vary background chromatin state: 45% GC-rich, 35% neutral random, 20% poly-A NDR-rich.
        u = rng.random()
        if u < 0.45:
            probs = [0.15, 0.35, 0.35, 0.15]
            bg_tag = "gc_nuc"
        elif u < 0.80:
            probs = [0.25, 0.25, 0.25, 0.25]
            bg_tag = "neutral_bg"
        else:
            probs = [0.35, 0.15, 0.15, 0.35]
            bg_tag = "at_ndr"
        bg = list("".join(ALPHABET[int(rng.choice(4, p=probs))] for _ in range(seq_len)))
        if bg_tag == "at_ndr":
            p_a = int(rng.integers(5, seq_len - 18))
            tract = "A" * 12 if rng.random() < 0.5 else "T" * 12
            bg[p_a : p_a + 12] = list(tract)

        # Plant 0, 1, or 2 non-overlapping TFs (16-36 bp apart -> zero direct 3D contact, pure Mirny!).
        r_n = rng.random()
        n_sites = 0 if r_n < 0.10 else (1 if r_n < 0.55 else 2)
        sites = []
        if n_sites >= 1:
            k1 = int(rng.integers(K))
            s1 = "+" if rng.random() < 0.5 else "-"
            w1 = fps[k1]["width"]
            p1 = int(rng.integers(8, 32))
            bg[p1 : p1 + w1] = list(_sample_consensus_site(sel_entries[k1]["pfm"], rng, s1))
            sites.append((k1, s1, p1, p1 + w1))
        if n_sites == 2:
            k2 = int((k1 + 1 + rng.integers(K - 1)) % K)
            s2 = "+" if rng.random() < 0.5 else "-"
            w2 = fps[k2]["width"]
            p2 = int(rng.integers(max(p1 + w1 + 8, 42), seq_len - w2 - 6))
            bg[p2 : p2 + w2] = list(_sample_consensus_site(sel_entries[k2]["pfm"], rng, s2))
            sites.append((k2, s2, p2, p2 + w2))
        return "".join(bg), sites, f"{bg_tag}_n{n_sites}"

    out_dir.mkdir(parents=True, exist_ok=True)
    seq_rows, test_meta = [], []
    for sp, n_sp in (("train", n_train), ("val", n_val), ("test", n_test)):
        dnas, sts, cgs = [], [], []
        for _ in range(n_sp):
            d, st, cg = make_seq()
            dnas.append(d)
            sts.append(st)
            cgs.append(cg)
        ys = chromatin_truth(dnas)
        for i, (d, st, cg, y) in enumerate(zip(dnas, sts, cgs, ys)):
            sid = f"nuc_{sp}_{i:04d}"
            y_obs = float(y + (rng.normal(0.0, 0.05) if sp != "test" else 0.0))
            seq_rows.append(dict(id=sid, sequence=d, split=sp, carrier_group=cg, label_0=f"{y_obs:.6f}"))
            if sp == "test":
                test_meta.append((sid, d, st, float(y)))
    write_tsv(out_dir / "sequences.tsv", seq_rows)

    redraw_rows = []
    for sid, d, _, _ in test_meta[:100]:
        redraw_rows.append(dict(
            id=f"rd_dinuc_{sid}", parent_id=sid, redraw_kind="dinuc_full",
            sequence=dinucleotide_shuffle(d, rng), split="test",
        ))
    write_tsv(out_dir / "redraws.tsv", redraw_rows)

    # 1-bp causal TF-disrupting SNVs + chance-gain-filtered background SNVs on test split.
    var_rows = []
    for sid, d, sites, ref_y in test_meta[:100]:
        covered = np.zeros(seq_len, dtype=bool)
        for j, (k, _, p0, p1) in enumerate(sites):
            covered[max(0, p0 - 2) : min(seq_len, p1 + 2)] = True
            mpos = (p0 + p1) // 2
            rb = d[mpos]
            ab = ALPHABET[(BASE_IDX[rb] + 1 + int(rng.integers(3))) % 4]
            alt = d[:mpos] + ab + d[mpos + 1 :]
            delta = float(chromatin_truth([alt])[0]) - ref_y
            if abs(delta) >= 0.02:
                var_rows.append(dict(
                    variant_id=f"test_causal_{sid}_{j}", locus_id=sid, split="test_locus",
                    kind="causal_disrupt", stratum="tf_site", feature_id=tfs[k],
                    pos=mpos, ref_base=rb, alt_base=ab, chance_gain_checked="1",
                    ref_seq=d, alt_seq=alt, delta_true_0=f"{delta:.6f}",
                ))
        free = np.flatnonzero(~covered)
        kept = 0
        for _ in range(24):
            if kept >= 2 or free.size == 0:
                break
            mpos = int(free[int(rng.integers(free.size))])
            rb = d[mpos]
            # Swap within same GC/AT class (A<->T or C<->G) outside poly-A so true nucleosome delta ~= 0.
            ab = {"A": "T", "T": "A", "C": "G", "G": "C"}[rb]
            alt = d[:mpos] + ab + d[mpos + 1 :]
            delta = float(chromatin_truth([alt])[0]) - ref_y
            if abs(delta) >= 5e-3:
                continue
            var_rows.append(dict(
                variant_id=f"test_neutral_{sid}_{kept}", locus_id=sid, split="test_locus",
                kind="neutral_bg", stratum="null", feature_id="none",
                pos=mpos, ref_base=rb, alt_base=ab, chance_gain_checked="1",
                ref_seq=d, alt_seq=alt, delta_true_0="0.000000",
            ))
            kept += 1
    write_tsv(out_dir / "variants.tsv", var_rows)

    manifest = dict(
        task_name="vep_nuc_collaborative",
        tier="synthetic",
        prediction_type="regression",
        species="synthetic_tfin3d_chromatin",
        cell_type="synthetic_mirny_nucleosome_80bp",
        output_dim=1,
        output_names=["activity"],
        has_mechanistic_truth=True,
        has_variants=True,
        has_redraws=True,
        has_insertions=False,
        tfs=tfs,
        split_counts=dict(train=n_train, val=n_val, test=n_test, variants=len(var_rows), redraws=len(redraw_rows)),
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out_dir, sel_entries, sel_pwms


def run_ab_nucleosome(
    bundle_dir: Path,
    *,
    entries: list[dict] | None,
    pwms: np.ndarray | None,
    trainable_scanner: bool,
    n_learned_filters: int = 32,
    filter_width: int = 9,
    epochs: int = 30,
    lr: float = 0.02,
    init_alpha_nuc: float = 0.02,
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

    models = {}
    for mname, use_nuc in (("sfr_c10_no_nuc", False), ("sfr_c10_with_nuc", True)):
        m = SearchFloorReservoirC10Net(
            make_scanner(),
            footprints=fps,
            out_dim=1,
            n_steps=2,
            train_footprints=trainable_scanner,
            ste_binary=False,
            init_tau_ns=0.0,
            init_copy_number=2.5,
            use_nucleosome=use_nuc,
            init_alpha_nuc=init_alpha_nuc,
            nuc_half_window=24,
            seed=seed,
        )
        m.calibrate_search_floor_from_dna(X_cal, quantile=cal_q)
        models[mname] = m

    results: dict[str, dict] = {}
    game_equiv: dict[str, dict] = {}

    for mname, model in models.items():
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
        ev = evaluate_native(bundle, predict_fn, predictor_name=mname)
        diag: dict[str, float | None] = _null_snv_diagnostics(bundle, predict_fn)
        with torch.no_grad():
            _, p_te, p_nuc_te = model.forward_full(X_te)
            diag["frac_zero_occ"] = float((p_te == 0.0).float().mean().item())
            diag["median_tau_ns"] = float(model.tau_ns.median().item())
            diag["median_copy_N"] = float(model.copy_numbers().median().item())
            if model.nucleosome is not None and p_nuc_te is not None:
                diag["alpha_nuc"] = float(model.nucleosome.alpha_nuc().item())
                diag["w_gc"] = float(model.nucleosome.w_gc.item())
                diag["w_polyA"] = float(model.nucleosome.w_polyA.item())
                diag["w_rot"] = float(model.nucleosome.w_rot.item())
                diag["median_nuc_sens"] = float(torch.sigmoid(model.nucleosome.raw_nuc_sens).median().item())
                diag["w_nuc_basal"] = float(model.w_nuc_basal.mean().item())
                diag["mean_p_nuc"] = float(p_nuc_te.mean().item())

        results[mname] = dict(
            fit_s=round(fit_s, 2),
            val_loss=round(best_val, 4),
            params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            diagnostics=diag,
            scores=ev["scores"],
        )
        if check_game_equiv and mname == "sfr_c10_with_nuc":
            eq = verify_native_game_equivalence(bundle, predict_fn, predictor_name=mname, batch_size=128, atol=1e-5)
            game_equiv[mname] = dict(max_pred_diff=eq["max_pred_diff"], max_metric_diff=eq["max_metric_diff"])

    return dict(task=bundle.manifest["task_name"], init_alpha_nuc=init_alpha_nuc, models=results, game_equiv=game_equiv)


def _print_ab(report: dict) -> None:
    print(f"\n=== {report['task']} (init_alpha_nuc={report['init_alpha_nuc']}) ===", flush=True)
    for mname, info in report["models"].items():
        sc = info["scores"]
        st = sc["seq_total"]
        vt = sc["var_total"]
        vf = sc["var_feature"]
        dg = info["diagnostics"]
        nuc_s = ""
        if "alpha_nuc" in dg:
            nuc_s = (
                f" | alpha={dg['alpha_nuc']:.3f} pnuc={dg['mean_p_nuc']:.3f} "
                f"w(gc/pA/rot)={dg['w_gc']:+.2f}/{dg['w_polyA']:+.2f}/{dg['w_rot']:+.2f} "
                f"basal={dg['w_nuc_basal']:+.2f}"
            )
        if st.get("prediction_type") == "classification":
            rd = st.get("redraws", {}).get("dinuc_full", {})
            print(
                f"  {mname:20s} | p={info['params']:5d} | {info['fit_s']:5.1f}s | "
                f"AUROC={_fmt(st.get('auroc'), '.4f')} AUPRC={_fmt(st.get('auprc'), '.4f')} | "
                f"dinuc_dAUC={_fmt(rd.get('delta_auroc'), '+.4f')}{nuc_s}",
                flush=True,
            )
        else:
            line = (
                f"  {mname:20s} | p={info['params']:5d} | {info['fit_s']:5.1f}s | "
                f"seq_r={_fmt(st.get('pearson_r'))} R2={_fmt(st.get('r2'))}"
            )
            rds = st.get("redraws", {})
            if "dinuc_full" in rds and rds["dinuc_full"].get("delta_r") is not None:
                line += f" | dinuc_dr={rds['dinuc_full']['delta_r']:+.3f}"
            if vt.get("available"):
                nc = vf.get("neutral_clutter", {})
                f0 = dg.get("frac_zero_null_snv")
                med = dg.get("null_median_abs")
                line += (
                    f" | SNV_r={_fmt(vt.get('snv_r'))} slp={_fmt(vt.get('snv_slope'))} "
                    f"null_rms={_fmt(nc.get('rms'), '.4f')} med={_fmt(med, '.4f')} "
                    f"n/c={_fmt(vf.get('null_to_causal_snv_energy_per_snv'), '.4f')} z0={f0:.0%}"
                )
            line += nuc_s
            print(line, flush=True)
    if report.get("game_equiv"):
        print("  GAME HTTP equivalence:", report["game_equiv"], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, required=True)
    ap.add_argument("--sahu-signal", type=Path, required=True)
    ap.add_argument("--sahu-shuffled", type=Path, required=True)
    ap.add_argument("--dream-demo", type=Path, required=True)
    ap.add_argument("--init-alpha-nuc", type=float, default=0.02)
    ap.add_argument("--tasks", nargs="+", default=["nuc_vep", "vep3d", "sahu", "dream"])
    ap.add_argument("--out", type=Path, default=Path("benchmarks/vep_game/nucleosome_benchmark_results.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    entries, pwms = load_compact_atlas(args.atlas)
    all_reports: dict[str, dict] = {}

    with TemporaryDirectory() as tmp:
        root = Path(tmp)

        if "nuc_vep" in args.tasks:
            b_nuc, sel_e, sel_p = build_nucleosome_collaborative_vep_bundle(entries, pwms, root / "vep_nuc")
            rep = run_ab_nucleosome(
                b_nuc, entries=sel_e, pwms=sel_p, trainable_scanner=False,
                epochs=45, lr=0.03, init_alpha_nuc=args.init_alpha_nuc, seed=17, check_game_equiv=True,
            )
            _print_ab(rep)
            all_reports["vep_nuc_collaborative"] = rep

        if "vep3d" in args.tasks:
            b_vep, sel_e, sel_p = build_dna_3d_cooccupancy_vep_bundle(entries, pwms, root / "vep_3d")
            rep = run_ab_nucleosome(
                b_vep, entries=sel_e, pwms=sel_p, trainable_scanner=False,
                epochs=45, lr=0.03, init_alpha_nuc=args.init_alpha_nuc, seed=17, check_game_equiv=False,
            )
            _print_ab(rep)
            all_reports["vep_3d_cooccupancy"] = rep

        if "sahu" in args.tasks:
            tier1_idx = [i for i, e in enumerate(entries) if e["tier"] == 1][:48]
            t1_entries = [entries[i] for i in tier1_idx]
            t1_pwms = pwms[tier1_idx]
            b_sahu = build_sahu_signal_vs_shuffle(
                args.sahu_signal, args.sahu_shuffled, root / "exp_sahu",
                max_per_class=700, n_redraw_test=80,
            )
            rep = run_ab_nucleosome(
                b_sahu, entries=t1_entries, pwms=t1_pwms, trainable_scanner=False,
                epochs=20, lr=0.02, init_alpha_nuc=args.init_alpha_nuc, seed=17, check_game_equiv=False,
            )
            _print_ab(rep)
            all_reports["exp_sahu_signal_vs_shuffle"] = rep

        if "dream" in args.tasks:
            b_dream = build_dream_demo(args.dream_demo, root / "exp_dream", n_redraw_test=80)
            rep = run_ab_nucleosome(
                b_dream, entries=None, pwms=None, trainable_scanner=True,
                n_learned_filters=32, filter_width=9, epochs=25, lr=0.015,
                init_alpha_nuc=args.init_alpha_nuc, seed=17, check_game_equiv=False,
            )
            _print_ab(rep)
            all_reports["exp_dream_demo"] = rep

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_reports, indent=2) + "\n")
    print(f"\nSaved nucleosome A/B benchmark results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
