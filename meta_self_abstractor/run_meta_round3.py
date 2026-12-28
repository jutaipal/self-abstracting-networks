"""Meta-Round 3: Testing Append-Only Residual Birth (A6_AppendPeel_WhiteBox & A6_AppendPeel_Hybrid).

Evaluates on M1 (zero-prior rare-under-masking), M2 (minimal-damage prior injection),
and M3 (real DREAM yeast promoters N=8k), keeping Track M4 cold-test uncontaminated
(and reporting M4 separately as a clearly labeled post-Round-2 verification check).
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
from meta_self_abstractor.models import train_a6_append_peel
from meta_self_abstractor.run_meta_round2_and_real import agg_rows, fmt_row


def main():
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    res = {}

    variants = [
        ("A6_AppendPeel_WhiteBox", False),
        ("A6_AppendPeel_Hybrid", True),
    ]

    for tname, builder in [("M1_abstract_from_within", build_track_m1), ("M2_minimal_damage_inject", build_track_m2)]:
        print(f"\n================ {tname} (Meta-Round 3) ================", flush=True)
        tracks = [builder(seed=s) for s in (0, 1, 2)]
        res[tname] = {}
        for vname, use_e2e in variants:
            rows = []
            for s, trk in zip((0, 1, 2), tracks):
                out = train_a6_append_peel(trk, use_e2e_residual=use_e2e, name=vname, seed=s * 11 + 7, device=dev)
                rows.append(evaluate_predictions(out["predict"], trk, out["model_stats"], out["loop_stats"]))
            agg = agg_rows(rows)
            res[tname][vname] = {"mean": agg, "seeds": rows}
            print(fmt_row(vname, agg), flush=True)

    print("\n================ M3_real_dream_yeast_N8k (Meta-Round 3) ================", flush=True)
    trk_m3 = load_track_m3_dream_yeast(n_train=8000, n_val=1500, n_test=2500, seed=42)
    res["M3_real_dream_yeast_N8k"] = {}
    for vname, use_e2e in variants:
        rows = []
        for s in (0, 1):
            out = train_a6_append_peel(trk_m3, epochs=64, use_e2e_residual=use_e2e, name=vname, seed=s * 13 + 5, device=dev)
            rows.append(evaluate_predictions(out["predict"], trk_m3, out["model_stats"], out["loop_stats"]))
        agg = agg_rows(rows)
        res["M3_real_dream_yeast_N8k"][vname] = {"mean": agg, "seeds": rows}
        print(fmt_row(vname, agg), flush=True)

    print("\n================ M4_protein_grb2_sh3 (Post-Round-2 Cross-Modality Check) ================", flush=True)
    trk_m4 = load_track_m4_grb2_dms(seed=42)
    res["M4_protein_grb2_sh3_post_check"] = {}
    for vname, use_e2e in variants:
        rows = []
        for s in (0, 1):
            out = train_a6_append_peel(trk_m4, epochs=64, use_e2e_residual=use_e2e, name=vname, seed=s * 13 + 5, device=dev)
            rows.append(evaluate_predictions(out["predict"], trk_m4, out["model_stats"], out["loop_stats"]))
        agg = agg_rows(rows)
        res["M4_protein_grb2_sh3_post_check"][vname] = {"mean": agg, "seeds": rows}
        print(fmt_row(vname, agg), flush=True)

    out_path = ROOT / "meta_self_abstractor/runs/round3_append_peel.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
