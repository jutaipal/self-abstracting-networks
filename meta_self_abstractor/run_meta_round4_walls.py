"""Meta-Round 4: Wall 1 (Zero-Prior M1 Degenerate Peel vs In-Graph Grad Seed) & Wall 2 (Multi-Scale Real DNA M3 + Protein DMS M4)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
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
from meta_self_abstractor.models_a7 import train_a7_multiscale_san
from meta_self_abstractor.run_meta_round2_and_real import agg_rows, fmt_row


def main():
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    res = {}

    # Wall 1 discriminating tests on M1 & M2 (3 seeds)
    w1_variants = [
        ("A7_MultiScale_1Prim", lambda trk, s, d: train_a7_multiscale_san(
            trk, n_peels=0, use_multiscale=True, use_pos_linear=False, name="A7_MultiScale_1Prim", seed=s, device=d)),
        ("A7_DegenPeel_1peel", lambda trk, s, d: train_a7_multiscale_san(
            trk, n_peels=1, use_multiscale=True, use_pos_linear=False, use_grad_seeding=False, name="A7_DegenPeel_1peel", seed=s, device=d)),
        ("A7_DegenPeel_2peel", lambda trk, s, d: train_a7_multiscale_san(
            trk, n_peels=2, use_multiscale=True, use_pos_linear=False, use_grad_seeding=False, name="A7_DegenPeel_2peel", seed=s, device=d)),
        ("A7_InGraphGrad_2peel", lambda trk, s, d: train_a7_multiscale_san(
            trk, n_peels=2, use_multiscale=True, use_pos_linear=False, use_grad_seeding=True, name="A7_InGraphGrad_2peel", seed=s, device=d)),
    ]

    for tname, builder in [("M1_abstract_from_within", build_track_m1), ("M2_minimal_damage_inject", build_track_m2)]:
        print(f"\n================ {tname} (Wall 1 Discriminating Tests) ================", flush=True)
        tracks = [builder(seed=s) for s in (0, 1, 2)]
        res[tname] = {}
        for vname, fn in w1_variants:
            rows = []
            for s, trk in zip((0, 1, 2), tracks):
                out = fn(trk, s * 11 + 7, dev)
                rows.append(evaluate_predictions(out["predict"], trk, out["model_stats"], out["loop_stats"]))
            agg = agg_rows(rows)
            res[tname][vname] = {"mean": agg, "seeds": rows}
            print(fmt_row(vname, agg), flush=True)

    # Wall 2 discriminating tests on Real DREAM Yeast (M3) & Real Human Protein DMS (M4)
    w2_variants = [
        ("A7_MultiScale_1Prim_nopos", lambda trk, s, d: train_a7_multiscale_san(
            trk, epochs=60, n_peels=0, use_multiscale=True, use_pos_linear=False, name="A7_MultiScale_1Prim_nopos", seed=s, device=d)),
        ("A7_MultiScale_1Prim_pos", lambda trk, s, d: train_a7_multiscale_san(
            trk, epochs=60, n_peels=0, use_multiscale=True, use_pos_linear=True, name="A7_MultiScale_1Prim_pos", seed=s, device=d)),
        ("A7_DegenPeel_1peel_pos", lambda trk, s, d: train_a7_multiscale_san(
            trk, epochs=60, n_peels=1, use_multiscale=True, use_pos_linear=True, name="A7_DegenPeel_1peel_pos", seed=s, device=d)),
    ]

    for tname, trk in [
        ("M3_real_dream_yeast_N8k", load_track_m3_dream_yeast(n_train=8000, n_val=1500, n_test=2500, seed=42)),
        ("M4_protein_grb2_sh3_wall2", load_track_m4_grb2_dms(seed=42)),
    ]:
        print(f"\n================ {tname} (Wall 2 Multi-Scale Tests) ================", flush=True)
        res[tname] = {}
        for vname, fn in w2_variants:
            rows = []
            for s in (0, 1):
                out = fn(trk, s * 13 + 5, dev)
                rows.append(evaluate_predictions(out["predict"], trk, out["model_stats"], out["loop_stats"]))
            agg = agg_rows(rows)
            res[tname][vname] = {"mean": agg, "seeds": rows}
            print(fmt_row(vname, agg), flush=True)

    out_path = ROOT / "meta_self_abstractor/runs/round4_walls.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
