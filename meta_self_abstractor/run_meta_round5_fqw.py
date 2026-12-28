"""Meta-Round 5: Blind Cycle-0 FQW Routing across ALL 5 Tracks (M1-M5) + Wall 3 Ablations on M5 Domainome."""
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
from meta_self_abstractor.fqw_router import blind_fqw_route
from meta_self_abstractor.models_a8 import train_a8_fqw_routed
from meta_self_abstractor.run_cold_domainome_m5 import load_track_m5_domainome_pf00046
from meta_self_abstractor.run_meta_round2_and_real import agg_rows, fmt_row


def main():
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    res = {}

    # 1. Blind FQW Routing Verification on M1 & M2 (3 seeds each, ZERO manual domain flags!)
    for tname, builder in [("M1_abstract_from_within", build_track_m1), ("M2_minimal_damage_inject", build_track_m2)]:
        print(f"\n================ {tname} (Blind FQW-Routed A8) ================", flush=True)
        tracks = [builder(seed=s) for s in (0, 1, 2)]
        rows, routes = [], []
        for s, trk in zip((0, 1, 2), tracks):
            out = train_a8_fqw_routed(trk, epochs=70, name="A8_FQW_Routed_SAN", seed=s * 11 + 7, device=dev)
            rows.append(evaluate_predictions(out["predict"], trk, out["model_stats"], out["loop_stats"]))
            routes.append({"profile": out["fqw_profile"], "route": out["fqw_route"]})
        agg = agg_rows(rows)
        res[tname] = {"A8_FQW_Routed_SAN": {"mean": agg, "seeds": rows, "routes": routes}}
        print(f"  [FQW seed0 profile] {routes[0]['profile']}", flush=True)
        print(f"  [FQW seed0 route  ] {routes[0]['route']}", flush=True)
        print(fmt_row("A8_FQW_Routed_SAN", agg), flush=True)

    # 2. Blind FQW Routing on Real DNA (M3 DREAM Yeast) & Real Protein DMS (M4 GRB2-SH3)
    for tname, trk, eps in [
        ("M3_real_dream_yeast_N8k", load_track_m3_dream_yeast(n_train=8000, n_val=1500, n_test=2500, seed=42), 60),
        ("M4_protein_grb2_sh3", load_track_m4_grb2_dms(seed=42), 60),
    ]:
        print(f"\n================ {tname} (Blind FQW-Routed A8) ================", flush=True)
        tr_x, tr_y, _ = trk["train"]
        rinfo = blind_fqw_route(tr_x, tr_y, window_width=8, n_hess_samples=16, n_hess_pairs=10, seed=42, dev=dev)
        print(f"  [FQW profile] {rinfo['profile']} ({rinfo['elapsed_s']}s)", flush=True)
        print(f"  [FQW route  ] {rinfo['route']}", flush=True)
        rows = []
        for s in (0, 1):
            out = train_a8_fqw_routed(trk, epochs=eps, route_info=rinfo, name="A8_FQW_Routed_SAN", seed=s * 13 + 5, device=dev)
            rows.append(evaluate_predictions(out["predict"], trk, out["model_stats"], out["loop_stats"]))
        agg = agg_rows(rows)
        res[tname] = {"A8_FQW_Routed_SAN": {"mean": agg, "seeds": rows, "fqw": rinfo}}
        print(fmt_row("A8_FQW_Routed_SAN", agg), flush=True)

    # 3. Track M5 (Real Domainome PF00046, 6 unseen human homeodomains): Blind FQW Route + Wall 3 Ablations!
    print("\n================ M5_domainome_pf00046 (Blind FQW + Wall 3 Ablations) ================", flush=True)
    trk_m5 = load_track_m5_domainome_pf00046(seed=42)
    tr_x5, tr_y5, _ = trk_m5["train"]
    rinfo5 = blind_fqw_route(tr_x5, tr_y5, window_width=8, n_hess_samples=16, n_hess_pairs=10, seed=42, dev=dev)
    print(f"  [FQW M5 profile] {rinfo5['profile']} ({rinfo5['elapsed_s']}s)", flush=True)
    print(f"  [FQW M5 route  ] {rinfo5['route']}", flush=True)

    m5_variants = [
        ("A8_M5_hier_pos_only", {"use_ctx_bilinear": False, "hessian_pairs": []}),
        ("A8_M5_plus_ctx_bilinear", {"use_ctx_bilinear": True, "hessian_pairs": []}),
        ("A8_FQW_Routed_SAN_full", None),  # Exact blind FQW route!
    ]
    res["M5_domainome_pf00046"] = {"fqw": rinfo5}
    for vname, ov in m5_variants:
        rows = []
        for s in (0, 1):
            out = train_a8_fqw_routed(
                trk_m5, epochs=45, route_info=rinfo5, route_override=ov,
                name=vname, seed=s * 13 + 5, device=dev,
            )
            rows.append(evaluate_predictions(out["predict"], trk_m5, out["model_stats"], out["loop_stats"]))
        agg = agg_rows(rows)
        res["M5_domainome_pf00046"][vname] = {"mean": agg, "seeds": rows}
        print(fmt_row(vname, agg), flush=True)

    out_path = ROOT / "meta_self_abstractor/runs/round5_fqw_routed.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
