#!/usr/bin/env python3
"""Evaluate TFin3D C=10 3D-footprint Boltzmann co-occupancy models through the four-cell GAME evaluator.

Runs matched head-to-head comparisons across:
  1. Real DNA 3D co-occupancy VEP (80-bp sequences embedded with real TFin3D PFMs + 1-bp SNVs
     including competitive steric relief, opposite-groove synergy, and chance-gain-filtered
     neutral background clutter — full 4-cell evaluation: seq_total, seq_feature, var_total, var_feature).
  2. Real Experimental Sahu (exp_sahu_signal_vs_shuffle: 80-bp human STARR-seq promoters vs.
     shuffled controls, scanned with real human TFin3D PFMs + PFMC2 v0.3 footprints).
  3. Real Experimental DREAM demo (exp_dream_demo: measured yeast promoter expression on 80-bp
     variable regions — tests de-novo C=10 footprint learning with no human PDB prior).

Also verifies Native == live localhost GAME HTTP equivalence (< 1e-5) on a trained C=10 model.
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
from evaluator import evaluate_native, verify_native_game_equivalence  # noqa: E402
from footprint_layer import (  # noqa: E402
    AdditivePWMNet,
    FootprintC10BoltzmannNet,
    Overlap1DBoltzmannNet,
    StrandTiedScanner,
    UnconstrainedPWMCNN,
    load_compact_atlas,
    seqs_to_onehot,
)
from schema import dinucleotide_shuffle, load_bundle, parse_vector, rc, write_tsv  # noqa: E402

ALPHABET = "ACGT"
BASE_IDX = {b: i for i, b in enumerate(ALPHABET)}


def _sample_consensus_site(pfm: list[list[float]], rng: np.random.Generator, strand: str) -> str:
    mat = np.asarray(pfm, dtype=np.float64) + 0.1
    probs = mat / mat.sum(axis=0, keepdims=True)
    # Draw high-affinity site (power-sharpened consensus) so PWM scores cleanly above background.
    sharp = probs ** 3.0
    sharp /= sharp.sum(axis=0, keepdims=True)
    chars = [ALPHABET[int(rng.choice(4, p=sharp[:, j]))] for j in range(sharp.shape[1])]
    s = "".join(chars)
    return s if strand == "+" else rc(s)


def _score_pair_discrete(fp_a: dict, g_a: float, s_a: str, fp_b: dict, g_b: float, s_b: str) -> str:
    """Exact discrete PFMC2 v0.3 balanced rule matching TFin3D/pfmc2/footprint.py."""
    B_TWIST = 360.0 / 10.5

    def flip_mask(m):
        if m == "ND" or m is None:
            return "ND"
        mi = int(m)
        return (mi & 3) | ((mi & 4) << 1) | ((mi & 8) >> 1)

    def proj(fp, g0, st):
        w = int(fp["width"])
        env = fp["envelope"]
        masks = fp["col_masks"]
        if st == "+":
            gmap = {int(round(g0)) + i: masks[i] for i in range(w)}
            dna = (g0 + env["dna_pos_min"] - 1.0, g0 + env["dna_pos_max"] - 1.0)
            body = (g0 + env["body_pos_min"] - 1.0, g0 + env["body_pos_max"] - 1.0)
            gs = (env["phi_start"] + (g0 - 1.0) * B_TWIST) % 360.0
        else:
            gmap = {int(round(g0)) + (w - 1 - i): flip_mask(masks[i]) for i in range(w)}
            dna = (g0 + w - env["dna_pos_max"], g0 + w - env["dna_pos_min"])
            body = (g0 + w - env["body_pos_max"], g0 + w - env["body_pos_min"])
            gs = (180.0 - (env["phi_start"] + env["phi_span"]) + (g0 + w - 2.0) * B_TWIST) % 360.0
        return gmap, dna, body, (gs, float(env["phi_span"])), (env["r_min_A"], env["r_max_A"])

    def iv_ov(a, b):
        return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))

    def arc_ov(s1, sp1, s2, sp2):
        def ivs(s, sp):
            s = s % 360.0
            return [(s, s + sp)] if s + sp <= 360.0 else [(s, 360.0), (0.0, s + sp - 360.0)]
        tot = 0.0
        for a1, b1 in ivs(s1, sp1):
            for a2, b2 in ivs(s2, sp2):
                tot += max(0.0, min(b1, b2) - max(a1, a2))
        return min(360.0, tot)

    ga, da, ba, aa, ra = proj(fp_a, g_a, s_a)
    gb, db, bb, ab, rb = proj(fp_b, g_b, s_b)
    grv_cl, opp_grv = 0, 0
    for g in set(ga).intersection(gb):
        ma, mb = ga[g], gb[g]
        if ma == "ND" or mb == "ND":
            continue
        ma, mb = int(ma), int(mb)
        if (ma & mb) & 3:
            grv_cl += 1
        if ((ma & 1) and (mb & 2)) or ((ma & 2) and (mb & 1)):
            opp_grv += 1
    dna_ov = iv_ov(da, db)
    body_ov = iv_ov(ba, bb)
    phi_ov = arc_ov(aa[0], aa[1], ab[0], ab[1])
    r_ov = iv_ov(ra, rb)
    if grv_cl >= 3 or (grv_cl >= 1 and phi_ov >= 15.0):
        return "clash"
    if dna_ov >= 1.5 and phi_ov >= 15.0:
        return "clash"
    if body_ov >= 2.0 and phi_ov >= 25.0 and r_ov >= 4.0:
        return "clash"
    if opp_grv >= 1:
        return "opp_coop"
    return "compatible"


def build_dna_3d_cooccupancy_vep_bundle(
    atlas_entries: list[dict],
    pwms: np.ndarray,
    out_dir: Path,
    *,
    n_train: int = 400,
    n_val: int = 120,
    n_test: int = 240,
    seq_len: int = 80,
    seed: int = 7101,
) -> tuple[Path, list[dict], np.ndarray]:
    """Build a DNA-level 3D co-occupancy VEP bundle with real PFMs + 1-bp SNVs & neutral clutter.

    Uses 8 diverse real human TFs from atlas_v03_compact.json (6 major + 2 minor groove),
    strictly holding out 10 TF pairs for test so unseen-pair generalization is tested on real DNA!
    Ground truth is computed purely from DNA via scanned PWM affinities + exact discrete 3D rules.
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

    unseen_set = {
        ("SPI1", "SOX4"), ("POU2F2", "SOX4"), ("FOXK1", "SRF"), ("ELK1", "SRF"),
        ("SPI1", "ELK1"), ("CREB1", "HNF4A"), ("FOXK1", "POU2F2"), ("CREB1", "POU2F2"),
        ("ELK1", "HNF4A"), ("HNF4A", "SOX4"),
    }
    all_pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    train_pairs = [p for p in all_pairs if (tfs[p[0]], tfs[p[1]]) not in unseen_set and (tfs[p[1]], tfs[p[0]]) not in unseen_set]
    unseen_pairs = [p for p in all_pairs if p not in train_pairs]

    scanner = StrandTiedScanner(init_pwms=sel_pwms, trainable=False)

    @torch.no_grad()
    def dna_truth(seqs: list[str]) -> np.ndarray:
        """Exact sequence-defined discrete 3D co-occupancy truth from scanned PWM peaks."""
        x = seqs_to_onehot(seqs)
        a = scanner(x).numpy()  # [B, 2K, L]
        out = np.zeros(len(seqs), dtype=np.float64)
        for bi in range(len(seqs)):
            # Extract top candidate bound hits (a > -1.0 -> sigmoid > 0.27) per TF/strand peak.
            hits = []
            for k in range(K):
                for st_i, st in ((0, "+"), (1, "-")):
                    u = k if st_i == 0 else K + k
                    pos = int(np.argmax(a[bi, u]))
                    sc = float(a[bi, u, pos])
                    if sc > -1.0:
                        occ = 1.0 / (1.0 + np.exp(-sc))
                        g0 = float(pos) - 0.5 * (fps[k]["width"] - 1.0)
                        hits.append((occ, k, st, g0, pos))
            hits.sort(key=lambda h: -h[0])
            kept = []
            act = 0.0
            for h in hits[:4]:
                occ, k, st, g0, _ = h
                clashed = False
                opp_bonus = 0.0
                for prev in kept:
                    rel = _score_pair_discrete(fps[k], g0, st, fps[prev[1]], prev[3], prev[2])
                    if rel == "clash":
                        clashed = True
                        break
                    if rel == "opp_coop":
                        opp_bonus += 0.8 * occ * prev[0]
                if not clashed:
                    act += occ + opp_bonus
                    kept.append(h)
            out[bi] = act
        return out

    rng = np.random.default_rng(seed)

    def make_seq(pair_pool):
        bg = list("".join(ALPHABET[int(rng.integers(4))] for _ in range(seq_len)))
        sites = []
        if rng.random() < 0.15:
            k1 = int(rng.integers(K))
            s1 = "+" if rng.random() < 0.5 else "-"
            w1 = fps[k1]["width"]
            p1 = int(rng.integers(15, seq_len - 15 - w1))
            site1 = _sample_consensus_site(sel_entries[k1]["pfm"], rng, s1)
            bg[p1 : p1 + w1] = list(site1)
            sites.append((k1, s1, p1, p1 + w1, "single"))
            cg = "single"
        else:
            k1, k2 = pair_pool[int(rng.integers(len(pair_pool)))]
            if rng.random() < 0.5:
                k1, k2 = k2, k1
            s1 = "+" if rng.random() < 0.5 else "-"
            s2 = "+" if rng.random() < 0.5 else "-"
            w1, w2 = fps[k1]["width"], fps[k2]["width"]
            c1 = int(rng.integers(22, seq_len - 22))
            delta = int(rng.integers(-10, 11))
            c2 = int(np.clip(c1 + delta, 14, seq_len - 14))
            p1 = int(np.clip(round(c1 - 0.5 * w1), 2, seq_len - w1 - 2))
            p2 = int(np.clip(round(c2 - 0.5 * w2), 2, seq_len - w2 - 2))
            site1 = _sample_consensus_site(sel_entries[k1]["pfm"], rng, s1)
            site2 = _sample_consensus_site(sel_entries[k2]["pfm"], rng, s2)
            # Place non-overlapping or overlapping (higher-priority site written second).
            bg[p2 : p2 + w2] = list(site2)
            bg[p1 : p1 + w1] = list(site1)
            rel = _score_pair_discrete(fps[k1], float(p1), s1, fps[k2], float(p2), s2)
            sites.append((k1, s1, p1, p1 + w1, rel))
            sites.append((k2, s2, p2, p2 + w2, rel))
            cg = rel
        return "".join(bg), sites, cg

    out_dir.mkdir(parents=True, exist_ok=True)
    seq_rows = []
    test_meta = []
    train_meta = []
    for sp, n_sp, pool in (("train", n_train, train_pairs), ("val", n_val, train_pairs), ("test", n_test, unseen_pairs)):
        dna_list, s_list, cg_list = [], [], []
        for _ in range(n_sp):
            d, st, cg = make_seq(pool)
            dna_list.append(d); s_list.append(st); cg_list.append(cg)
        clean = dna_truth(dna_list)
        y = clean + rng.normal(0.0, 0.08, size=n_sp)
        for i in range(n_sp):
            sid = f"{sp}_{i:05d}"
            seq_rows.append(dict(id=sid, sequence=dna_list[i], split=sp, carrier_group=cg_list[i],
                                 label_0=f"{y[i]:.6f}", clean_0=f"{clean[i]:.6f}"))
            if sp == "test":
                test_meta.append((sid, dna_list[i], s_list[i], float(clean[i])))
            elif sp == "train":
                train_meta.append((sid, dna_list[i], s_list[i], float(clean[i])))
    write_tsv(out_dir / "sequences.tsv", seq_rows)

    # Redraws on test sequences (dinuc_full).
    redraw_rows = [
        dict(id=f"rd_dinuc_{sid}", parent_id=sid, redraw_kind="dinuc_full",
             sequence=dinucleotide_shuffle(dna, rng), split="test")
        for sid, dna, _, _ in test_meta[:80]
    ]
    write_tsv(out_dir / "redraws.tsv", redraw_rows)

    # 1-bp SNVs (causal motif disruptions on train & test + chance-gain-filtered neutral background SNVs on test).
    var_rows = []
    for sp_tag, meta_list, add_neutral in (("train", train_meta[:40], False), ("test", test_meta[:80], True)):
        for sid, dna, sites, ref_clean in meta_list:
            covered = np.zeros(seq_len, dtype=bool)
            for _, _, p0, p1, _ in sites:
                covered[max(0, p0 - 2) : min(seq_len, p1 + 2)] = True
            for j, (k, _, p0, p1, rel) in enumerate(sites):
                mpos = (p0 + p1) // 2
                rb = dna[mpos]
                ab = ALPHABET[(BASE_IDX[rb] + 1 + int(rng.integers(3))) % 4]
                alt = dna[:mpos] + ab + dna[mpos + 1 :]
                delta = float(dna_truth([alt])[0]) - ref_clean
                if abs(delta) < 0.05:
                    continue
                var_rows.append(dict(
                    variant_id=f"{sp_tag}_causal_{sid}_{j}",
                    locus_id=sid,
                    split=f"{sp_tag}_locus",
                    kind="causal_disrupt",
                    stratum=rel,
                    feature_id=tfs[k],
                    pos=mpos,
                    ref_base=rb,
                    alt_base=ab,
                    chance_gain_checked="1",
                    ref_seq=dna,
                    alt_seq=alt,
                    delta_true_0=f"{delta:.6f}",
                ))
            if add_neutral:
                free = np.flatnonzero(~covered)
                kept_n = 0
                for att in range(24):
                    if kept_n >= 2 or free.size == 0:
                        break
                    mpos = int(free[int(rng.integers(free.size))])
                    rb = dna[mpos]
                    ab = ALPHABET[(BASE_IDX[rb] + 1 + int(rng.integers(3))) % 4]
                    alt = dna[:mpos] + ab + dna[mpos + 1 :]
                    delta = float(dna_truth([alt])[0]) - ref_clean
                    if abs(delta) >= 1e-3:
                        continue
                    var_rows.append(dict(
                        variant_id=f"{sp_tag}_neutral_{sid}_{kept_n}",
                        locus_id=sid,
                        split=f"{sp_tag}_locus",
                        kind="neutral_bg",
                        stratum="null",
                        feature_id="none",
                        pos=mpos,
                        ref_base=rb,
                        alt_base=ab,
                        chance_gain_checked="1",
                        ref_seq=dna,
                        alt_seq=alt,
                        delta_true_0="0.000000",
                    ))
                    kept_n += 1
    write_tsv(out_dir / "variants.tsv", var_rows)

    manifest = dict(
        task_name="vep_3d_cooccupancy_unseen_pairs",
        tier="synthetic",
        prediction_type="regression",
        species="synthetic_tfin3d_8tf",
        cell_type="synthetic_3d_cooccupancy_80bp",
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


def train_and_eval_bundle(
    bundle_dir: Path,
    atlas_entries: list[dict] | None,
    pwms: np.ndarray | None,
    *,
    trainable_scanner: bool = False,
    n_learned_filters: int = 32,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 0.02,
    seed: int = 17,
    check_game_equiv: bool = False,
) -> dict:
    bundle = load_bundle(bundle_dir)
    is_cls = bundle.prediction_type == "classification"
    tr_rows = [r for r in bundle.sequences if r["split"] == "train"]
    va_rows = [r for r in bundle.sequences if r["split"] == "val"]

    X_tr = seqs_to_onehot([r["sequence"] for r in tr_rows])
    Y_tr = torch.tensor([float(parse_vector(r, "label", 1)[0]) for r in tr_rows], dtype=torch.float32)
    X_va = seqs_to_onehot([r["sequence"] for r in va_rows])
    Y_va = torch.tensor([float(parse_vector(r, "label", 1)[0]) for r in va_rows], dtype=torch.float32)

    fps = [e["footprint"] for e in atlas_entries] if atlas_entries is not None else None

    def make_scanner():
        return StrandTiedScanner(
            init_pwms=pwms,
            K=pwms.shape[0] if pwms is not None else n_learned_filters,
            width=pwms.shape[2] if pwms is not None else 11,
            trainable=trainable_scanner,
            seed=seed,
        )

    specs = [
        ("additive_pwm", lambda: AdditivePWMNet(make_scanner()), 0.0, 0),
        ("overlap_1d_boltzmann", lambda: Overlap1DBoltzmannNet(make_scanner(), footprints=fps), 0.0, 0),
        ("unconstrained_cnn", lambda: UnconstrainedPWMCNN(make_scanner(), hidden=24, k_len=15), 0.0, 0),
    ]
    if fps is not None:
        specs.append(("tfin3d_c10_frozen", lambda: FootprintC10BoltzmannNet(make_scanner(), footprints=fps, train_footprints=False, seed=seed), 0.0, 0))
        specs.append(("tfin3d_c10_anchored", lambda: FootprintC10BoltzmannNet(make_scanner(), footprints=fps, train_footprints=True, seed=seed), 0.5, epochs // 2))
    else:
        specs.append(("c10_denovo_boltzmann", lambda: FootprintC10BoltzmannNet(make_scanner(), footprints=None, train_footprints=True, seed=seed), 0.0, 0))

    results = {}
    game_eq = None
    for name, ctor, anchor_w, warmup_ep in specs:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = ctor()
        if warmup_ep > 0 and isinstance(model, FootprintC10BoltzmannNet):
            model.set_footprints_trainable(False)

        fp_names = {"groove_logits", "body_d_min", "body_d_max", "phi_cos", "phi_sin", "logit_h"}
        fp_params = [p for n, p in model.named_parameters() if n in fp_names]
        other_params = [p for n, p in model.named_parameters() if n not in fp_names]
        opt = torch.optim.AdamW([
            {"params": other_params, "lr": lr, "weight_decay": 1e-4},
            {"params": fp_params, "lr": lr * 0.2, "weight_decay": 0.0 if anchor_w > 0 else 1e-4},
        ])

        t0 = time.perf_counter()
        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        N = len(Y_tr)
        for ep in range(epochs):
            if warmup_ep > 0 and ep == warmup_ep and isinstance(model, FootprintC10BoltzmannNet):
                model.set_footprints_trainable(True)
            model.train()
            perm = rng.permutation(N)
            for s0 in range(0, N, batch_size):
                idx = perm[s0 : s0 + batch_size]
                opt.zero_grad(set_to_none=True)
                pred = model(X_tr[idx])
                loss = F.binary_cross_entropy_with_logits(pred, Y_tr[idx]) if is_cls else F.mse_loss(pred, Y_tr[idx])
                if anchor_w > 0.0 and isinstance(model, FootprintC10BoltzmannNet) and model.train_footprints:
                    loss = loss + anchor_w * model.prior_anchor_loss()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vpred = model(X_va)
                vloss = float((F.binary_cross_entropy_with_logits(vpred, Y_va) if is_cls else F.mse_loss(vpred, Y_va)).item())
            if vloss < best_val:
                best_val = vloss
                best_state = copy.deepcopy(model.state_dict())

        fit_s = time.perf_counter() - t0
        model.load_state_dict(best_state)
        model.eval()

        @torch.no_grad()
        def predict_fn(seqs: list[str], m=model) -> np.ndarray:
            return m(seqs_to_onehot(seqs)).cpu().numpy()[:, None]

        ev = evaluate_native(bundle, predict_fn, predictor_name=name, batch_size=128)
        results[name] = dict(
            fit_s=round(fit_s, 2),
            val_loss=round(best_val, 4),
            params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            scores=ev["scores"],
        )
        if check_game_equiv and name == "tfin3d_c10_frozen":
            eq = verify_native_game_equivalence(bundle, predict_fn, predictor_name=name, batch_size=128, atol=1e-5)
            game_eq = dict(max_pred_diff=eq["max_pred_diff"], max_metric_diff=eq["max_metric_diff"],
                           native_s=round(eq["native_s"], 4), game_http_s=round(eq["game_http_s"], 4))

    return dict(task=bundle.manifest["task_name"], models=results, game_equiv=game_eq)


def _print_summary(report: dict) -> None:
    print(f"\n=== {report['task']} ===", flush=True)
    for mname, info in report["models"].items():
        sc = info["scores"]
        st = sc["seq_total"]
        vt = sc["var_total"]
        vf = sc["var_feature"]
        if st.get("prediction_type") == "classification":
            rd = st.get("redraws", {}).get("dinuc_full", {})
            dauc = rd.get("delta_auroc")
            dauc_str = "N/A" if dauc is None else f"{dauc:+.4f}"
            print(
                f"  {mname:24s} | params={info['params']:6d} | fit={info['fit_s']:5.1f}s | "
                f"AUROC={st['auroc']:.4f} AUPRC={st['auprc']:.4f} | dinuc_dAUROC={dauc_str}",
                flush=True,
            )
        else:
            line = (
                f"  {mname:24s} | params={info['params']:6d} | fit={info['fit_s']:5.1f}s | "
                f"seq_r={st['pearson_r']:.3f} R2={st['r2']:.3f}"
            )
            if vt.get("available"):
                nc = vf.get("neutral_clutter", {})
                line += (
                    f" | SNV_r={vt['snv_r']:.3f} slope={vt['snv_slope']:.3f} "
                    f"null_rms={nc.get('rms', 0.0):.4f} null/causal={vf.get('null_to_causal_snv_energy_per_snv', 0.0):.4f}"
                )
            print(line, flush=True)
    if report.get("game_equiv"):
        print("  GAME equivalence check:", report["game_equiv"], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, required=True, help="Path to TFin3D atlas_v03_compact.json")
    ap.add_argument("--sahu-signal", type=Path, required=True)
    ap.add_argument("--sahu-shuffled", type=Path, required=True)
    ap.add_argument("--dream-demo", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("footprint_benchmark_results.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    entries, pwms = load_compact_atlas(args.atlas)
    print(f"Loaded TFin3D compact atlas: {len(entries)} human TF motifs (W_pad={pwms.shape[2]})", flush=True)

    all_reports = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1. DNA-level 3D Co-occupancy VEP (unseen pairs + 1-bp SNVs + live GAME equivalence)
        b_vep, sel_e, sel_p = build_dna_3d_cooccupancy_vep_bundle(entries, pwms, root / "vep_3d")
        rep_vep = train_and_eval_bundle(b_vep, sel_e, sel_p, trainable_scanner=False, epochs=45, lr=0.03, seed=17, check_game_equiv=True)
        _print_summary(rep_vep)
        all_reports["vep_3d_cooccupancy"] = rep_vep

        # 2. Real Experimental Sahu (human STARR-seq signal vs shuffled, using top-48 Tier-1 human TF footprints)
        tier1_idx = [i for i, e in enumerate(entries) if e["tier"] == 1][:48]
        t1_entries = [entries[i] for i in tier1_idx]
        t1_pwms = pwms[tier1_idx]
        b_sahu = build_sahu_signal_vs_shuffle(args.sahu_signal, args.sahu_shuffled, root / "exp_sahu", max_per_class=1000, n_redraw_test=100)
        rep_sahu = train_and_eval_bundle(b_sahu, t1_entries, t1_pwms, trainable_scanner=False, epochs=30, lr=0.02, seed=17, check_game_equiv=True)
        _print_summary(rep_sahu)
        all_reports["exp_sahu_signal_vs_shuffle"] = rep_sahu

        # 3. Real Experimental DREAM demo (measured yeast expression, de-novo learned filters + C=10 footprint)
        b_dream = build_dream_demo(args.dream_demo, root / "exp_dream", n_redraw_test=100)
        rep_dream = train_and_eval_bundle(b_dream, None, None, trainable_scanner=True, n_learned_filters=32, epochs=25, lr=0.015, seed=17, check_game_equiv=False)
        _print_summary(rep_dream)
        all_reports["exp_dream_demo"] = rep_dream

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_reports, indent=2) + "\n")
    print(f"\nSaved full benchmark results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
