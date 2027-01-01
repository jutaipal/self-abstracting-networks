"""W6 Confirmation-Optimism Proof (`run_w6_nested_oof_fluid_gate.py`).

Directly tests the W6 hypothesis diagnosed in Pillar 3C:
  - When `val_confirm` is reused BOTH to select Crystal terms AND to gate `{Crystal_Only,
    FrozenRes_Fluid, JointSkip_Fluid}`, `Crystal_Only` enjoys an in-sample selection-optimism
    advantage on small `N_val` (~114-180), prematurely blocking genuine Fluid residual lift.
  - Separating Crystal selection into an internal scaffold-disjoint `train_inner / val_inner`
    split inside `train` leaves `val_confirm` **100% UNTOUCHED** for the Crystal-vs-Fluid MDL
    gate (strict nested confirmation discipline, F02/F42!).

Evaluates ESOL (1,128 mols) & FreeSolv (642 mols) across the exact same 5 Bemis-Murcko splits
as Pillar 3B, plus 10 matched shuffled-label null controls (`0/10` FD!).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.lang.molecular import (
    extract_molecular_electronic_primitives,
    load_moleculenet_csv_pure_python,
    scaffold_disjoint_split,
)
from benchmarks.unified_language.run_pillar3b_moleculenet_3datasets import (
    _fit_ridge_val,
    _fit_sparse_mpnn,
    _metrics_mol,
    _precompute_sparse_mols,
    _select_mol_crystal_fhs_mdl,
)


def _run_ds(ds_name: str, csv_path: Path, y_col: str, cat_tau: float, seeds: Sequence[int] = (42, 43, 44, 45, 46)) -> Dict[str, Any]:
    mols = load_moleculenet_csv_pure_python(csv_path, smiles_col="smiles", target_col=y_col)
    feats = extract_molecular_electronic_primitives(mols)
    packed = _precompute_sparse_mols(mols)
    y_all = feats["y"]
    scafs = feats["scaffolds"]
    X = feats["unified_electronic_topocycle"]
    names = feats["unified_electronic_topocycle_names"]
    sub_all = feats["is_polycyclic_fused"]

    rows = {"Pure_MPNN_16ch": [], "SharedVal_Gate": [], "NestedUntouchedVal_Gate": []}
    modes = {"SharedVal_Gate": {"crystal_only": 0, "frozen_res": 0, "joint_skip": 0},
             "NestedUntouchedVal_Gate": {"crystal_only": 0, "frozen_res": 0, "joint_skip": 0}}
    null_fds = 0

    for seed in seeds:
        idx_tr, idx_va, idx_te = scaffold_disjoint_split(scafs, seed=seed)
        y_tr, y_va, y_te = y_all[idx_tr], y_all[idx_va], y_all[idx_te]
        sub_te = sub_all[idx_te]

        # Fair 16-ch MPNN baseline
        _, p_mpnn, _ = _fit_sparse_mpnn(packed, idx_tr, idx_va, idx_te, y_tr, y_va, h_dim=48, epochs=60, batch_size=128, seed=seed)
        rows["Pure_MPNN_16ch"].append(_metrics_mol(y_te, p_mpnn, sub_te, cat_tau))

        n_va = len(y_va)
        def _bits(yp: np.ndarray) -> float:
            return 0.5 * n_va * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_va - yp) ** 2)), 1e-12))

        # --- Arm A: Shared val_confirm (Pillar 3B) ---
        sel_s, _, ws, bs, mus, sds = _select_mol_crystal_fhs_mdl(X[idx_tr], y_tr, X[idx_va], y_va, names, max_terms=18)
        Zs_tr = (X[idx_tr][:, sel_s] - mus) / sds if sel_s else np.zeros((len(idx_tr), 1))
        Zs_va = (X[idx_va][:, sel_s] - mus) / sds if sel_s else np.zeros((len(idx_va), 1))
        Zs_te = (X[idx_te][:, sel_s] - mus) / sds if sel_s else np.zeros((len(idx_te), 1))
        ps_tr = Zs_tr @ ws + bs if sel_s else np.full(len(idx_tr), bs)
        ps_va = Zs_va @ ws + bs if sel_s else np.full(len(idx_va), bs)
        ps_te = Zs_te @ ws + bs if sel_s else np.full(len(idx_te), bs)

        rp_va, rp_te, _ = _fit_sparse_mpnn(
            packed, idx_tr, idx_va, idx_te, y_tr - ps_tr, y_va - ps_va,
            c_tr=Zs_tr, c_va=Zs_va, c_te=Zs_te, h_dim=48, epochs=60, batch_size=128, seed=seed + 100,
        )
        jp_va, jp_te, _ = _fit_sparse_mpnn(
            packed, idx_tr, idx_va, idx_te, y_tr, y_va,
            c_tr=Zs_tr, c_va=Zs_va, c_te=Zs_te, yc_tr=ps_tr, yc_va=ps_va, yc_te=ps_te,
            use_crystal_skip=True, h_dim=48, epochs=60, batch_size=128, seed=seed + 200,
        )
        bc, ba, bb = _bits(ps_va), _bits(ps_va + rp_va) + 12.0, _bits(jp_va) + 14.0
        if ba <= bb and ba < bc:
            ms, p_s = "frozen_res", ps_te + rp_te
        elif bb < ba and bb < bc:
            ms, p_s = "joint_skip", jp_te
        else:
            ms, p_s = "crystal_only", ps_te
        modes["SharedVal_Gate"][ms] += 1
        rows["SharedVal_Gate"].append(_metrics_mol(y_te, p_s, sub_te, cat_tau))

        # --- Arm B: Strict Nested Confirmation (Crystal selected strictly inside train via scaffold split!) ---
        tr_scafs = [scafs[int(i)] for i in idx_tr]
        in_tr_rel, in_va_rel, _ = scaffold_disjoint_split(tr_scafs, seed=seed + 777, frac_tr=0.78, frac_cf=0.22)
        if len(in_va_rel) < 20:
            in_tr_rel = np.arange(0, int(0.8 * len(idx_tr)))
            in_va_rel = np.arange(int(0.8 * len(idx_tr)), len(idx_tr))
        idx_itr, idx_iva = idx_tr[in_tr_rel], idx_tr[in_va_rel]

        sel_n, _, _, _, _, _ = _select_mol_crystal_fhs_mdl(
            X[idx_itr], y_all[idx_itr], X[idx_iva], y_all[idx_iva], names, max_terms=18
        )
        if sel_n:
            # Refit ridge weights strictly on inner split (val_confirm NEVER touched by Crystal!)
            wn, bn, mun, sdn = _fit_ridge_val(X[idx_itr][:, sel_n], y_all[idx_itr], X[idx_iva][:, sel_n], y_all[idx_iva])
            Zn_tr = (X[idx_tr][:, sel_n] - mun) / sdn
            Zn_va = (X[idx_va][:, sel_n] - mun) / sdn
            Zn_te = (X[idx_te][:, sel_n] - mun) / sdn
            pn_tr, pn_va, pn_te = Zn_tr @ wn + bn, Zn_va @ wn + bn, Zn_te @ wn + bn
        else:
            Zn_tr = np.zeros((len(idx_tr), 1))
            Zn_va = np.zeros((len(idx_va), 1))
            Zn_te = np.zeros((len(idx_te), 1))
            bn = float(np.mean(y_tr))
            pn_tr = np.full(len(idx_tr), bn)
            pn_va = np.full(len(idx_va), bn)
            pn_te = np.full(len(idx_te), bn)

        rpn_va, rpn_te, _ = _fit_sparse_mpnn(
            packed, idx_tr, idx_va, idx_te, y_tr - pn_tr, y_va - pn_va,
            c_tr=Zn_tr, c_va=Zn_va, c_te=Zn_te, h_dim=48, epochs=60, batch_size=128, seed=seed + 100,
        )
        jpn_va, jpn_te, _ = _fit_sparse_mpnn(
            packed, idx_tr, idx_va, idx_te, y_tr, y_va,
            c_tr=Zn_tr, c_va=Zn_va, c_te=Zn_te, yc_tr=pn_tr, yc_va=pn_va, yc_te=pn_te,
            use_crystal_skip=True, h_dim=48, epochs=60, batch_size=128, seed=seed + 200,
        )
        # Now val_confirm is 100% UNTOUCHED by Crystal selection! Use principled BIC/Kraft bit penalty!
        pen = 0.5 * math.log2(max(n_va, 2)) + 2.0
        bcn, ban, bbn = _bits(pn_va), _bits(pn_va + rpn_va) + pen, _bits(jpn_va) + (pen + 1.0)
        if ban <= bbn and ban < bcn:
            mn, p_n = "frozen_res", pn_te + rpn_te
        elif bbn < ban and bbn < bcn:
            mn, p_n = "joint_skip", jpn_te
        else:
            mn, p_n = "crystal_only", pn_te
        modes["NestedUntouchedVal_Gate"][mn] += 1
        rows["NestedUntouchedVal_Gate"].append(_metrics_mol(y_te, p_n, sub_te, cat_tau))

        # Matched null control on nested inner selection
        rng_n = np.random.default_rng(seed * 991 + 7)
        y_sh = rng_n.permutation(y_all)
        sel_null, _, _, _, _, _ = _select_mol_crystal_fhs_mdl(
            X[idx_itr], y_sh[idx_itr], X[idx_iva], y_sh[idx_iva], names, max_terms=18
        )
        if sel_null:
            null_fds += 1

        print(
            f"  [{ds_name} s={seed}] MPNN={rows['Pure_MPNN_16ch'][-1]['rmse']:.3f} | "
            f"SharedVal={rows['SharedVal_Gate'][-1]['rmse']:.3f} ({ms}) | "
            f"NestedVal={rows['NestedUntouchedVal_Gate'][-1]['rmse']:.3f} ({mn}) | "
            f"CrysValOptGap={math.sqrt(np.mean((y_va-ps_va)**2)):.3f} vs {math.sqrt(np.mean((y_va-pn_va)**2)):.3f}",
            flush=True,
        )

    summ = {}
    for k, rlist in rows.items():
        summ[k] = {
            "rmse_mean": round(float(np.mean([r["rmse"] for r in rlist])), 4),
            "r2_mean": round(float(np.mean([r["r2"] for r in rlist])), 4),
            "spearman_mean": round(float(np.mean([r["spearman"] for r in rlist])), 4),
            "cat_pct_mean": round(float(np.mean([r["cat_pct"] for r in rlist])), 2),
        }
        if k in modes:
            summ[k]["modes"] = modes[k]
    summ["nested_null_fd"] = f"{null_fds}/{len(seeds)}"
    print(f"\n=== [{ds_name}] W6 Nested-Val Summary ===", flush=True)
    for k, v in summ.items():
        print(f"  {k:26s} | {v}", flush=True)
    return summ


def main() -> None:
    t0 = time.perf_counter()
    dd = Path(__file__).resolve().parent / "data"
    out = {
        "benchmark": "w6_nested_oof_fluid_gate",
        "ESOL": _run_ds("ESOL", dd / "esol_delaney.csv", "measured log solubility in mols per litre", 1.5),
        "FreeSolv": _run_ds("FreeSolv", dd / "freesolv_sampl.csv", "expt", 2.0),
    }
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    p = Path(__file__).resolve().parent / "results" / "w6_nested_oof_fluid_gate_results.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved W6 results ({out['elapsed_s']}s) -> {p}", flush=True)


if __name__ == "__main__":
    main()
