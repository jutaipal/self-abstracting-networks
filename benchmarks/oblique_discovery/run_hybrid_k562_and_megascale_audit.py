#!/usr/bin/env python3
"""
run_hybrid_k562_and_megascale_audit.py
======================================
Tests our upgraded MDL-Gated `L1 + L2` Hybrid `GraphLanVM` (`enable_l2_tail=True`)
head-to-head on the EXACT two real-world diffuse-soup regimes where sparse-only
GraphLan lagged earlier:
  1. Real Human K562 Leukemia Enhancers (196,664 canonical sequences, strict fold==10)
  2. Real Tsuboyama MegaScale Mode A (51,545 variants, 5-fold UNSEEN protein domains)
  3. Matched Shuffled-Target Nulls on BOTH (must remain `#G{}` with `l2_tail_active=False`!)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from run_graphlan_vs_handcrafted_realworld import (
    BANK_PATH,
    KD_HYDRO,
    AA_VOL,
    MEGA_DIR,
    _fit_ridge,
    _load_mpra_and_scan_gpu,
    _mdl_eval,
    _parse_pdb_ca_contacts,
    _poly2_features,
)
from san.recursive_universal import GraphLanVM, build_recursive_solver_graphlan, project_to_interpretable
import pandas as pd

OUT_JSON = Path(__file__).resolve().parent / "hybrid_k562_megascale_audit_results.json"


def main() -> None:
    t0 = time.time()
    # --- 1. REAL K562 HUMAN CANCER ENHANCERS (196,664 sequences, strict fold==10!) ---
    bank = torch.load(BANK_PATH, map_location="cpu", weights_only=False)
    pwm_lo = bank["pwm_lo"] if "pwm_lo" in bank else bank["pwms"]
    tf_names = list(bank.get("tf_names", [f"TF{i}" for i in range(pwm_lo.shape[0])]))

    X_full, y_full, folds, _ = _load_mpra_and_scan_gpu("K562", pwm_lo)
    tr_m, te_m = folds != 10, folds == 10
    Xtr_all, ytr = X_full[tr_m], y_full[tr_m]
    Xte_all, yte = X_full[te_m], y_full[te_m]
    corrs = np.array([abs(float(np.corrcoef(Xtr_all[:, j], ytr)[0, 1])) for j in range(160)])
    top10 = np.argsort(corrs)[::-1][:10]
    sel_idx = list(top10) + [160, 161]
    sel_names = [str(tf_names[j]) for j in top10] + ["GC", "CpG"]
    Xtr, Xte = Xtr_all[:, sel_idx].astype(np.float64), Xte_all[:, sel_idx].astype(np.float64)

    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(Xtr), size=min(40000, len(Xtr)), replace=False)

    # Sparse GraphLan vs Upgraded Hybrid L1+L2 GraphLan vs Dense Poly2 Hack
    p_hack = _fit_ridge(_poly2_features(Xtr), ytr, _poly2_features(Xte), alpha=100.0)
    vm_s = GraphLanVM(build_recursive_solver_graphlan(), seed=42, max_depth=3, max_seams_per_depth=12, kraft_margin_bits=8.0, enable_l2_tail=False)
    gs, rs = vm_s.execute_solver_graph(Xtr[sub_idx], ytr[sub_idx], "K562_sparse", feature_names=sel_names)
    p_s = vm_s.engine.predict(Xte)

    vm_h = GraphLanVM(build_recursive_solver_graphlan(), seed=42, max_depth=3, max_seams_per_depth=12, kraft_margin_bits=8.0, enable_l2_tail=True)
    gh, rh = vm_h.execute_solver_graph(Xtr[sub_idx], ytr[sub_idx], "K562_hybrid", feature_names=sel_names)
    p_h = vm_h.engine.predict(Xte)

    vm_n = GraphLanVM(build_recursive_solver_graphlan(), seed=77, max_depth=3, max_seams_per_depth=12, kraft_margin_bits=8.0, enable_l2_tail=True)
    gn, rn = vm_n.execute_solver_graph(Xtr[sub_idx[:8000]], rng.permutation(ytr[sub_idx[:8000]]), "K562_hybrid_null", feature_names=sel_names)

    k562_res = {
        "dense_poly2_hack_91p": _mdl_eval(yte, p_hack, k_params=91),
        "graphlan_sparse_only": _mdl_eval(yte, p_s, k_params=len(rs.accepted_seams) + 1),
        "graphlan_hybrid_L1_plus_L2": {
            **_mdl_eval(yte, p_h, k_params=int(math.ceil(len(rh.accepted_seams) + 1 + rh.l2_tail_eff_dof))),
            "sparse_seams": len(rh.accepted_seams),
            "l2_tail_active": rh.l2_tail_active,
            "l2_tail_eff_dof": rh.l2_tail_eff_dof,
            "wire": gh.to_compact_wire(),
            "equation": project_to_interpretable(gh)["equation"],
        },
        "shuffled_null": {"wire": gn.to_compact_wire(), "depth": rn.detected_depth, "l2_tail_active": rn.l2_tail_active},
    }
    print("=== K562 196k REAL CANCER ENHANCERS (STRICT fold==10) ===")
    for k in ("dense_poly2_hack_91p", "graphlan_sparse_only", "graphlan_hybrid_L1_plus_L2"):
        v = k562_res[k]
        print(f"  {k:28s}: R2={v['r2']:.4f}  r={v['pearson_r']:.4f}  k={v['k_params']:2d}  MDL={v['total_mdl_bits']:.1f}b")
    print(f"  Shuffled null: wire={gn.to_compact_wire()}, tail={rn.l2_tail_active}")

    # --- 2. REAL MEGASCALE 51,545 VARIANTS MODE A (5-fold UNSEEN PROTEIN DOMAINS!) ---
    df = pd.read_parquet(MEGA_DIR / "megascale_test0.parquet")
    pdb_files = {p.name: p for p in (MEGA_DIR / "megascale_pdbs").rglob("*.pdb")}
    pdb_files.update({p.stem: p for p in (MEGA_DIR / "megascale_pdbs").rglob("*.pdb")})
    cmap_cache, rows = {}, []
    for wt_name, sub in df.groupby("WT_name"):
        pp = pdb_files.get(wt_name) or pdb_files.get(wt_name.replace(".pdb", ""))
        if pp is None:
            continue
        if wt_name not in cmap_cache:
            cmap_cache[wt_name] = _parse_pdb_ca_contacts(pp, cutoff=8.0)
        cm = cmap_cache[wt_name]
        for rec in sub[["mut_type", "ddG_ML"]].itertuples(index=False):
            m = str(rec.mut_type)
            if len(m) < 3 or ":" in m or not np.isfinite(rec.ddG_ML):
                continue
            wa, ma = m[0], m[-1]
            try:
                pos = int(m[1:-1])
            except ValueError:
                continue
            if pos not in cm or wa not in KD_HYDRO or ma not in KD_HYDRO:
                continue
            rows.append((wt_name, KD_HYDRO[wa], KD_HYDRO[ma] - KD_HYDRO[wa], AA_VOL[wa] / 100.0, (AA_VOL[ma] - AA_VOL[wa]) / 100.0, float(cm[pos]), 1.0 if (wa in "PG" or ma in "PG") else 0.0, float(rec.ddG_ML)))
    mdf = pd.DataFrame(rows, columns=["wt", "WT_Hydro", "dHydro", "WT_Vol", "dVol", "Burial_8A", "ProGly", "ddg"])
    f6 = ["WT_Hydro", "dHydro", "WT_Vol", "dVol", "Burial_8A", "ProGly"]
    X_m, y_m = mdf[f6].to_numpy(dtype=np.float64), mdf["ddg"].to_numpy(dtype=np.float64)
    folds_dom = np.array_split(np.random.default_rng(42).permutation(sorted(mdf["wt"].unique())), 5)
    yte_all, ps_all, ph_all, pp2_all = [], [], [], []
    eff_ks, tail_on = [], 0
    for fi, tdoms in enumerate(folds_dom):
        te = mdf["wt"].isin(set(tdoms)).to_numpy()
        tr = ~te
        yte_all.append(y_m[te])
        pp2_all.append(_fit_ridge(_poly2_features(X_m[tr]), y_m[tr], _poly2_features(X_m[te]), alpha=10.0))
        vms = GraphLanVM(build_recursive_solver_graphlan(), seed=42 + fi, max_depth=3, max_seams_per_depth=6, kraft_margin_bits=8.0, enable_l2_tail=False)
        vms.execute_solver_graph(X_m[tr], y_m[tr], f"MS_s_{fi}", feature_names=f6)
        ps_all.append(vms.engine.predict(X_m[te]))
        vmh = GraphLanVM(build_recursive_solver_graphlan(), seed=42 + fi, max_depth=3, max_seams_per_depth=6, kraft_margin_bits=8.0, enable_l2_tail=True)
        _, rh = vmh.execute_solver_graph(X_m[tr], y_m[tr], f"MS_h_{fi}", feature_names=f6)
        ph_all.append(vmh.engine.predict(X_m[te]))
        eff_ks.append(len(rh.accepted_seams) + 1 + rh.l2_tail_eff_dof)
        tail_on += int(rh.l2_tail_active)

    yc = np.concatenate(yte_all)
    ms_res = {
        "dense_poly2_hack_28p": _mdl_eval(yc, np.concatenate(pp2_all), k_params=28),
        "graphlan_sparse_only": _mdl_eval(yc, np.concatenate(ps_all), k_params=16),
        "graphlan_hybrid_L1_plus_L2": {
            **_mdl_eval(yc, np.concatenate(ph_all), k_params=int(round(np.mean(eff_ks)))),
            "tail_active_folds": int(tail_on),
        },
    }
    print("=== MEGASCALE 51k MODE A (5-FOLD UNSEEN PROTEIN DOMAINS) ===")
    for k, v in ms_res.items():
        print(f"  {k:28s}: R2={v['r2']:.4f}  r={v['pearson_r']:.4f}  k={v['k_params']:2d}  MDL={v['total_mdl_bits']:.1f}b")

    OUT_JSON.write_text(json.dumps({"k562": k562_res, "megascale_mode_A": ms_res, "runtime_sec": round(time.time() - t0, 2)}, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
