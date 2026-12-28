"""Meta-Round 2: Composed Minimal-Loop SAN + Loop-Compression Ablations + Real DNA (M3) + Cold Protein DMS Meta-Test (M4).

Evaluates:
  1. Tracks M1 & M2 (3 seeds): A5_Unified_MinLoop_SAN vs Loop-Compression ablations
     (no_prevnorm, no_comp, 1peel, 0peel) + corrected A4_Mini_Adversarial_Loop eff_K check.
  2. Track M3 (Real DREAM Yeast Promoters N=8k, 2 seeds): B0 vs A1 vs A3 vs A4 vs A5.
  3. Track M4 (LOCKED COLD CROSS-MODALITY META-TEST: Real Human Protein DMS GRB2-SH3, 2 seeds):
     B0 vs A1 vs A3 vs A5 evaluated cold with zero protein-specific tuning!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meta_self_abstractor.benchmarks import (
    build_track_m1,
    build_track_m2,
    evaluate_predictions,
    load_track_m3_dream_yeast,
    load_track_m4_grb2_dms,
)
from meta_self_abstractor.models import (
    train_a1_internal_mdl,
    train_a3_orthogonal_anchor_inject,
    train_a4_mini_adversarial_loop,
    train_a5_unified_minloop,
    train_b0_e2e_cnn,
)


def agg_rows(rows: list[dict]) -> dict:
    keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float))]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        out[k] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


def fmt_row(name: str, agg: dict) -> str:
    extra = ""
    if "rare_r" in agg:
        extra += f" | rare_r={agg['rare_r']:.3f} rare_rec={agg['rare_rec']:.2f} snv_r={agg['snv_r']:.3f} clut={agg['clutter']:.3f}"
    if "exc_rec" in agg:
        extra += f" | exc={agg['exc_rec']:.2f} hid_r={agg['hidden_novel_r']:.3f} null_lk={agg['null_leak']:.3f}"
    return (
        f"{name:<28} | R2={agg['test_r2']:.4f} r={agg['test_r']:.4f} NLL={agg['test_nll']:.3f} "
        f"MDL={agg['mdl_bits_per_sample']:.3f}b{extra} | "
        f"effP={int(agg['eff_params']):5d} K={int(agg['eff_K']):2d} | "
        f"L(loop)=({int(agg['K_loop'])},{int(agg['S_outer'])},{int(agg['N_aux'])}) {agg['wall_sec']:.1f}s"
    )


def main():
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    all_res = {}

    # 1. Meta-Round 2 + Loop-Compression Ablations on Tracks M1 & M2 (3 seeds)
    seeds_syn = [0, 1, 2]
    a5_variants = [
        ("A5_Unified_MinLoop_SAN", lambda trk, seed, device: train_a5_unified_minloop(
            trk, n_peels=2, use_competition=True, do_merge=True, use_prev_norm=True,
            name="A5_Unified_MinLoop_SAN", seed=seed, device=device)),
        ("A5_ablate_1peel", lambda trk, seed, device: train_a5_unified_minloop(
            trk, n_peels=1, use_competition=True, do_merge=True, use_prev_norm=True,
            name="A5_ablate_1peel", seed=seed, device=device)),
        ("A5_ablate_0peel", lambda trk, seed, device: train_a5_unified_minloop(
            trk, n_peels=0, use_competition=True, do_merge=False, use_prev_norm=True,
            name="A5_ablate_0peel", seed=seed, device=device)),
        ("A5_ablate_no_prevnorm", lambda trk, seed, device: train_a5_unified_minloop(
            trk, n_peels=2, use_competition=True, do_merge=True, use_prev_norm=False,
            name="A5_ablate_no_prevnorm", seed=seed, device=device)),
        ("A5_ablate_no_comp", lambda trk, seed, device: train_a5_unified_minloop(
            trk, n_peels=2, use_competition=False, do_merge=True, use_prev_norm=True,
            name="A5_ablate_no_comp", seed=seed, device=device)),
        ("A4_Mini_Adversarial_fixedK", train_a4_mini_adversarial_loop),
    ]

    for tname, builder in [("M1_abstract_from_within", build_track_m1), ("M2_minimal_damage_inject", build_track_m2)]:
        print(f"\n================ {tname} (Meta-Round 2 + Ablations) ================", flush=True)
        tracks = [builder(seed=s) for s in seeds_syn]
        all_res[tname] = {}
        for vname, fn in a5_variants:
            rows = []
            for s, trk in zip(seeds_syn, tracks):
                out = fn(trk, seed=s * 11 + 7, device=dev)
                rows.append(evaluate_predictions(out["predict"], trk, out["model_stats"], out["loop_stats"]))
            agg = agg_rows(rows)
            all_res[tname][vname] = {"mean": agg, "seeds": rows}
            print(fmt_row(vname, agg), flush=True)

    # 2. Track M3: Real Biological DNA (DREAM 2022 Yeast Promoters, N=8,000, 2 seeds)
    print("\n================ M3_real_dream_yeast_N8k (Real DNA) ================", flush=True)
    trk_m3 = load_track_m3_dream_yeast(n_train=8000, n_val=1500, n_test=2500, seed=42)
    m3_models = [
        ("B0_E2E_CNN", lambda trk, seed, device: train_b0_e2e_cnn(trk, epochs=35, seed=seed, device=device)),
        ("A1_Internal_MDL_Gate", lambda trk, seed, device: train_a1_internal_mdl(trk, epochs=55, seed=seed, device=device)),
        ("A3_Orthogonal_Anchor_Inject", lambda trk, seed, device: train_a3_orthogonal_anchor_inject(trk, epochs=55, seed=seed, device=device)),
        ("A4_Mini_Adversarial_Loop", train_a4_mini_adversarial_loop),
        ("A5_Unified_MinLoop_SAN", lambda trk, seed, device: train_a5_unified_minloop(trk, epochs=60, seed=seed, device=device)),
    ]
    all_res["M3_real_dream_yeast_N8k"] = {}
    for mname, fn in m3_models:
        rows = []
        for s in (0, 1):
            out = fn(trk_m3, seed=s * 13 + 5, device=dev)
            rows.append(evaluate_predictions(out["predict"], trk_m3, out["model_stats"], out["loop_stats"]))
        agg = agg_rows(rows)
        all_res["M3_real_dream_yeast_N8k"][mname] = {"mean": agg, "seeds": rows}
        print(fmt_row(mname, agg), flush=True)

    # 3. Track M4: LOCKED COLD CROSS-MODALITY META-TEST (Real Human Protein DMS GRB2-SH3, 2 seeds)
    print("\n================ M4_cold_protein_grb2_sh3 (COLD Cross-Modality Meta-Test) ================", flush=True)
    trk_m4 = load_track_m4_grb2_dms(seed=42)
    m4_models = [
        ("B0_E2E_CNN", lambda trk, seed, device: train_b0_e2e_cnn(trk, epochs=35, seed=seed, device=device)),
        ("A1_Internal_MDL_Gate", lambda trk, seed, device: train_a1_internal_mdl(trk, epochs=55, seed=seed, device=device)),
        ("A3_Orthogonal_Anchor_Inject", lambda trk, seed, device: train_a3_orthogonal_anchor_inject(trk, epochs=55, seed=seed, device=device)),
        ("A5_Unified_MinLoop_SAN", lambda trk, seed, device: train_a5_unified_minloop(trk, epochs=60, seed=seed, device=device)),
    ]
    all_res["M4_cold_protein_grb2_sh3"] = {}
    for mname, fn in m4_models:
        rows = []
        for s in (0, 1):
            out = fn(trk_m4, seed=s * 13 + 5, device=dev)
            rows.append(evaluate_predictions(out["predict"], trk_m4, out["model_stats"], out["loop_stats"]))
        agg = agg_rows(rows)
        all_res["M4_cold_protein_grb2_sh3"][mname] = {"mean": agg, "seeds": rows}
        print(fmt_row(mname, agg), flush=True)

    out_path = ROOT / "meta_self_abstractor/runs/round2_and_real.json"
    out_path.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
