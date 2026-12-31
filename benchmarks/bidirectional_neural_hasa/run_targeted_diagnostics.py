#!/usr/bin/env python3
"""Targeted scientific diagnostics for Bidirectional Neural Residual Self-Abstraction:
  1. Law-3 Shuffled / High-Dim Decoy Injection Stress Test (`calibrated_gated` vs `wide_uncalibrated` vs `none`)
  2. Exact ESOL real-world discovered rules & physicochemical inspection
  3. Full statistical comparison summary (Wilcoxon / paired win-loss / complexity ratios)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
torch.set_num_threads(1)

from san.hasa.bidirectional_residual import _build_fluid_mlp


def run_law3_decoy_injection_test() -> Dict[str, Any]:
    """Direct test of Feature-Injection Law 3: injecting 24 irrelevant/shuffled Crystal
    features alongside raw inputs into Fluid (`calibrated_gated` vs `wide_uncalibrated` vs `none`)."""
    import torch.nn as nn

    seeds = [42, 43, 44, 45, 46]
    n_tr, n_sc, n_te = 400, 150, 400
    d_x = 8
    d_phi_decoy = 24  # 24 irrelevant / shuffled crystal channels!

    modes = ["none", "calibrated_gated", "additive_only", "wide_uncalibrated"]
    out: Dict[str, Dict[str, List[float]]] = {m: {"id_rmse": [], "ood_rmse": [], "inj_norm": []} for m in modes}

    for sd in seeds:
        rng = np.random.default_rng(sd)
        X_tr = rng.normal(size=(n_tr, d_x))
        X_sc = rng.normal(size=(n_sc, d_x))
        X_id = rng.normal(size=(n_te, d_x))
        X_ood = rng.normal(size=(n_te, d_x))
        # Shuffled/irrelevant crystal priors that drift OOD (e.g., spurious polynomial features)
        P_tr = rng.normal(size=(n_tr, d_phi_decoy))
        P_sc = rng.normal(size=(n_sc, d_phi_decoy))
        P_id = rng.normal(size=(n_te, d_phi_decoy))
        P_ood = rng.normal(2.0, 1.5, size=(n_te, d_phi_decoy))

        def _f(X: np.ndarray) -> np.ndarray:
            return 1.5 * np.sin(X[:, 0] + X[:, 1]) + 1.2 * np.tanh(X[:, 2] - X[:, 3]) + 0.8 * X[:, 4]

        y_tr = _f(X_tr) + rng.normal(0.0, 0.15, size=n_tr)
        y_sc = _f(X_sc) + rng.normal(0.0, 0.15, size=n_sc)
        y_id = _f(X_id) + rng.normal(0.0, 0.15, size=n_te)
        y_ood = _f(X_ood) + rng.normal(0.0, 0.15, size=n_te)

        xt_tr = torch.tensor(X_tr, dtype=torch.float32)
        xt_sc = torch.tensor(X_sc, dtype=torch.float32)
        xt_id = torch.tensor(X_id, dtype=torch.float32)
        xt_ood = torch.tensor(X_ood, dtype=torch.float32)
        pt_tr = torch.tensor(P_tr, dtype=torch.float32)
        pt_sc = torch.tensor(P_sc, dtype=torch.float32)
        pt_id = torch.tensor(P_id, dtype=torch.float32)
        pt_ood = torch.tensor(P_ood, dtype=torch.float32)
        yt_tr = torch.tensor(y_tr, dtype=torch.float32)
        yt_sc = torch.tensor(y_sc, dtype=torch.float32)

        for mode in modes:
            torch.manual_seed(sd + 100)
            m = _build_fluid_mlp(d_x, d_phi_decoy if mode != "none" else 0, 64, 2, mode, 8.0)
            inj_p = m.injection_parameters()
            tr_p = m.trunk_parameters()
            pg = [{"params": tr_p, "weight_decay": 1e-3}]
            if inj_p:
                pg.append({"params": inj_p, "weight_decay": 3e-2})
            opt = torch.optim.AdamW(pg, lr=1e-2)

            best_v = float("inf")
            best_sd_dict = {k: v.detach().clone() for k, v in m.state_dict().items()}
            for _ in range(160):
                m.train()
                opt.zero_grad()
                pred = m(xt_tr, None if mode == "none" else pt_tr)
                loss = nn.functional.mse_loss(pred, yt_tr)
                loss.backward()
                opt.step()
                m.eval()
                with torch.no_grad():
                    vl = float(nn.functional.mse_loss(m(xt_sc, None if mode == "none" else pt_sc), yt_sc).item())
                if vl < best_v:
                    best_v = vl
                    best_sd_dict = {k: v.detach().clone() for k, v in m.state_dict().items()}
            m.load_state_dict(best_sd_dict)
            m.eval()

            # Apply per-column val_screen gate for calibrated modes
            if mode in ("calibrated_gated", "additive_only"):
                with torch.no_grad():
                    vb = float(nn.functional.mse_loss(m(xt_sc, pt_sc), yt_sc).item())
                    drop_c = []
                    for c in range(d_phi_decoy):
                        pm = pt_sc.clone()
                        pm[:, c] = 0.0
                        vd = float(nn.functional.mse_loss(m(xt_sc, pm), yt_sc).item())
                        if vb >= vd * 0.995:
                            drop_c.append(c)
                    if drop_c:
                        for p in m.injection_parameters():
                            if p.ndim == 2 and p.shape[1] == d_phi_decoy:
                                p.data[:, drop_c] = 0.0

            with torch.no_grad():
                pid = m(xt_id, None if mode == "none" else pt_id).numpy()
                pood = m(xt_ood, None if mode == "none" else pt_ood).numpy()
            id_rmse = float(np.sqrt(np.mean((y_id - pid) ** 2)))
            ood_rmse = float(np.sqrt(np.mean((y_ood - pood) ** 2)))
            if mode == "wide_uncalibrated":
                inj_norm = float(torch.norm(m.fc_x.weight[:, d_x:]).item())
            else:
                inj_norm = float(np.sqrt(sum(float(torch.sum(p ** 2).item()) for p in m.injection_parameters())))
            out[mode]["id_rmse"].append(id_rmse)
            out[mode]["ood_rmse"].append(ood_rmse)
            out[mode]["inj_norm"].append(inj_norm)

    agg = {}
    print("=== LAW-3 DECOY / SHUFFLED PRIOR INJECTION STRESS TEST (24 decoy channels, 5 seeds) ===")
    for mode in modes:
        agg[mode] = {
            "id_rmse_mean": round(float(np.mean(out[mode]["id_rmse"])), 4),
            "id_rmse_sd": round(float(np.std(out[mode]["id_rmse"])), 4),
            "ood_rmse_mean": round(float(np.mean(out[mode]["ood_rmse"])), 4),
            "ood_rmse_sd": round(float(np.std(out[mode]["ood_rmse"])), 4),
            "inj_norm_mean": round(float(np.mean(out[mode]["inj_norm"])), 4),
        }
        v = agg[mode]
        print(
            f"  {mode:<20} | ID_RMSE={v['id_rmse_mean']:.3f}±{v['id_rmse_sd']:.3f} | "
            f"OOD_RMSE={v['ood_rmse_mean']:.3f}±{v['ood_rmse_sd']:.3f} | ||W_inj||_F={v['inj_norm_mean']:.3f}"
        )
    return agg


def inspect_esol_and_trajectories() -> Dict[str, Any]:
    res_path = BENCH_DIR / "results" / "benchmark_results.json"
    d = json.loads(res_path.read_text(encoding="utf-8"))
    feat_names = [
        "MolLogP", "MolWt", "NumRotBonds", "AromProp", "TPSA",
        "NumHDonors", "NumHAcceptors", "RingCount", "FracCSP3",
        "HeavyAtomCount", "LabuteASA", "BalabanJ", "BertzCT", "HallKierAlpha",
    ]
    print("\n=== ESOL DISCOVERED CRYSTAL FEATURES (Bidirectional_HASA, 5 seeds) ===")
    esol_runs = [r for r in d["runs"] if r["regime"] == "R9_real_esol_solubility" and r["arm"] == "Bidirectional_HASA"]
    esol_summary = []
    for r in esol_runs:
        readable = []
        for fid in r["final_crystal_features"]:
            s = fid
            for j in range(len(feat_names) - 1, -1, -1):
                s = s.replace(f"_{j}", f"_{feat_names[j]}").replace(f"({j}", f"({feat_names[j]}")
            readable.append(s)
        print(
            f"  seed={r['seed']}: ID={r['id']['rmse']:.3f} OOD={r['ood']['rmse']:.3f} "
            f"IC={r['id']['interpretable_coverage_var']:.2f} alpha={r['fluid_alpha']:.2f} "
            f"H2={r['complexity']['hessian_energy_h2']:.2f} feats={readable}"
        )
        esol_summary.append({
            "seed": r["seed"],
            "id_rmse": r["id"]["rmse"],
            "ood_rmse": r["ood"]["rmse"],
            "ic_var": r["id"]["interpretable_coverage_var"],
            "alpha": r["fluid_alpha"],
            "features_readable": readable,
        })
    return {"esol_seeds": esol_summary}


def main() -> None:
    law3 = run_law3_decoy_injection_test()
    esol = inspect_esol_and_trajectories()
    out_path = BENCH_DIR / "results" / "targeted_diagnostics.json"
    out_path.write_text(json.dumps({"law3_decoy_injection": law3, "esol": esol}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
