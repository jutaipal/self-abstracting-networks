"""Meta-Round 1: Portfolio -> Falsify -> Failure-Mode Audit on Tracks M1 & M2.

Runs 3 seeds across all 5 distinct self-abstracting network families:
  - B0_E2E_CNN              : (K_loop=0, S_outer=1, N_aux=0)
  - A1_Internal_MDL_Gate    : (K_loop=1, S_outer=1, N_aux=0)
  - A2_Dual_Timescale_SlotPeel : (K_loop=2, S_outer=1, N_aux=0)
  - A3_Orthogonal_Anchor_Inject: (K_loop=2, S_outer=1, N_aux=0)
  - A4_Mini_Adversarial_Loop: (K_loop=5, S_outer=3, N_aux=2)

Saves full raw JSON + aggregated summary table in meta_self_abstractor/runs/round1_portfolio.json.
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

from meta_self_abstractor.benchmarks import build_track_m1, build_track_m2, evaluate_predictions
from meta_self_abstractor.models import (
    train_a1_internal_mdl,
    train_a2_dual_timescale_slotpeel,
    train_a3_orthogonal_anchor_inject,
    train_a4_mini_adversarial_loop,
    train_b0_e2e_cnn,
)


def aggregate_seeds(rows: list[dict]) -> dict:
    keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float))]
    agg = {}
    for k in keys:
        vals = [r[k] for r in rows]
        agg[k] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals)), 4)
    return agg


def main():
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    print(f"[Meta-Round 1] Device={dev} (8 threads, confound-free timing) | 3 seeds x 5 families x 2 tracks (M1, M2)", flush=True)

    trainers = [
        ("B0_E2E_CNN", train_b0_e2e_cnn),
        ("A1_Internal_MDL_Gate", train_a1_internal_mdl),
        ("A2_Dual_Timescale_SlotPeel", train_a2_dual_timescale_slotpeel),
        ("A3_Orthogonal_Anchor_Inject", train_a3_orthogonal_anchor_inject),
        ("A4_Mini_Adversarial_Loop", train_a4_mini_adversarial_loop),
    ]
    seeds = [0, 1, 2]
    results = {"M1_abstract_from_within": {}, "M2_minimal_damage_inject": {}}

    for track_name, builder in [
        ("M1_abstract_from_within", build_track_m1),
        ("M2_minimal_damage_inject", build_track_m2),
    ]:
        print(f"\n================ {track_name} ================")
        tracks = [builder(seed=s) for s in seeds]
        for fam_name, fn in trainers:
            seed_rows = []
            for s, trk in zip(seeds, tracks):
                out = fn(trk, seed=s * 11 + 7, device=dev)
                m = evaluate_predictions(out["predict"], trk, out["model_stats"], out["loop_stats"])
                seed_rows.append(m)
            agg = aggregate_seeds(seed_rows)
            results[track_name][fam_name] = {"mean": agg, "seeds": seed_rows}

            extra = ""
            if "exc_rec" in agg:
                extra = f" | exc={agg['exc_rec']:.2f} hid_r={agg['hidden_novel_r']:.3f} null_lk={agg['null_leak']:.3f}"
            print(
                f"{fam_name:<28} | R2={agg['test_r2']:.4f} NLL={agg['test_nll']:.3f} "
                f"MDL={agg['mdl_bits_per_sample']:.3f}b | rare_r={agg['rare_r']:.3f} rare_rec={agg['rare_rec']:.2f} "
                f"snv_r={agg['snv_r']:.3f} clut={agg['clutter']:.3f}{extra} | "
                f"effP={int(agg['eff_params']):5d} K={int(agg['eff_K']):2d} | "
                f"L(loop)=({int(agg['K_loop'])},{int(agg['S_outer'])},{int(agg['N_aux'])}) {agg['wall_sec']:.1f}s",
                flush=True,
            )

    out_path = ROOT / "meta_self_abstractor/runs/round1_portfolio.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
