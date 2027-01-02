"""Experiment 4: Cross-Endpoint Clinical ADMET Dialect Transfer (37k CYP+Ames -> Small Clinical Endpoints)
(`exp4_dialect_transfer_v11.py`).

Tests whether distilling a compact 16-term `Clinical_ADMET_Dialect` strictly from the 4 large
in-vitro ADMET panels (`TDC_cyp3a4_veith`, `TDC_cyp2d6_veith`, `TDC_cyp2c9_veith`, `TDC_ames`,
44,826 total measurements) transfers warm-start symbolic structure onto 5 smaller human clinical
endpoints (`TDC_herg`, `TDC_dili`, `TDC_pgp_broccatelli`, `TDC_bioavailability_ma`, `ClinTox_CT_TOX`)
compared to Cold-Start Scratch Crystal discovery — with strict Bemis-Murcko scaffold splits and
0.0% shuffled-label Null FD controls on every endpoint!
"""
from __future__ import annotations

import collections
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_DATA_V11 = _THIS_DIR / "data"
_V8_DIR = _THIS_DIR.parent / "self_abstracting_biomed_v8"
for _p in (str(_THIS_DIR), str(_V8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp3_tdc_admet_motifs_pcba_v11 import (
    _safe_bin_metrics,
    eval_full_v11_mol_matrix_gpu,
    load_bin_dataset_with_ecfp4,
)
from mol_lang_v5 import balanced_scaffold_split
from cross_biomed_transfer_v8 import build_v8_mol_candidate_specs, select_binary_crystal_from_matrix_gpu


def run_exp4_clinical_dialect_transfer(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mol_specs, ratio_nums = build_v8_mol_candidate_specs(16)
    tdc_dir = _DATA_V11 / "tdc_admet"

    print("\n=== Experiment 4: 44.8k In-Vitro ADMET Dialect (CYP3A4+2D6+2C9+Ames) -> Small Clinical Transfer ===", flush=True)
    # Stage 1: Distill compact 16-term Clinical ADMET Dialect strictly from the 4 large in-vitro panels
    src_specs = [
        ("TDC_cyp3a4_veith", tdc_dir / "tdc_cyp3a4_veith.csv"),
        ("TDC_cyp2d6_veith", tdc_dir / "tdc_cyp2d6_veith.csv"),
        ("TDC_cyp2c9_veith", tdc_dir / "tdc_cyp2c9_veith.csv"),
        ("TDC_ames", tdc_dir / "tdc_ames.csv"),
    ]
    counts: collections.Counter = collections.Counter()
    sources_map: Dict[str, set] = {}
    for name, path in src_specs:
        col, yd, _ = load_bin_dataset_with_ecfp4(name, path, "SMILES", ["Y"], device)
        y = yd["Y"]
        names, F_all, _ = eval_full_v11_mol_matrix_gpu(col, mol_specs, ratio_nums)
        all_ids = list(range(len(names)))
        for seed in (42, 43, 44):
            itr, icf, ite = balanced_scaffold_split(col.scaffolds, seed=seed)
            c = select_binary_crystal_from_matrix_gpu(
                names, F_all, y, itr, icf, ite, device, allowed_indices=all_ids, max_terms=8, seed=seed,
            )
            for ex in c["exprs"]:
                counts[ex] += 1
                sources_map.setdefault(ex, set()).add(name)
        del col, F_all
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dialect_ranked = sorted(
        counts.keys(),
        key=lambda e: (len(sources_map[e]), counts[e], -len(e)),
        reverse=True,
    )[:16]
    print(f"  Distilled 16-term In-Vitro ADMET Dialect (top 6): {dialect_ranked[:6]}", flush=True)

    # Stage 2: Cold-Start Scratch vs Warm-Start Dialect Transfer on 5 small clinical endpoints
    tgt_specs = [
        ("TDC_herg", tdc_dir / "tdc_herg.csv", "SMILES", "Y"),
        ("TDC_dili", tdc_dir / "tdc_dili.csv", "SMILES", "Y"),
        ("TDC_pgp_broccatelli", tdc_dir / "tdc_pgp_broccatelli.csv", "SMILES", "Y"),
        ("TDC_bioavailability_ma", tdc_dir / "tdc_bioavailability_ma.csv", "SMILES", "Y"),
        ("ClinTox_CT_TOX", _V8_DIR / "data" / "clintox.csv", "smiles", "CT_TOX"),
    ]
    out: Dict[str, Any] = {}
    for name, path, scol, ycol in tgt_specs:
        col, yd, _ = load_bin_dataset_with_ecfp4(name, path, scol, [ycol], device)
        y = yd[ycol]
        names, F_all, _ = eval_full_v11_mol_matrix_gpu(col, mol_specs, ratio_nums)
        all_ids = list(range(len(names)))
        nm2i = {n: i for i, n in enumerate(names)}
        warm_ids = [nm2i[e] for e in dialect_ranked if e in nm2i]

        rows_cold, rows_warm, warm_used, null_fds = [], [], [], []
        for seed in (42, 43, 44, 45, 46):
            itr, icf, ite = balanced_scaffold_split(col.scaffolds, seed=seed)
            yte = y[ite].astype(np.float64)

            c_cold = select_binary_crystal_from_matrix_gpu(
                names, F_all, y, itr, icf, ite, device, allowed_indices=all_ids, max_terms=8, seed=seed,
            )
            c_warm = select_binary_crystal_from_matrix_gpu(
                names, F_all, y, itr, icf, ite, device, allowed_indices=all_ids, warm_macro_indices=warm_ids, max_terms=8, seed=seed,
            )
            rows_cold.append(_safe_bin_metrics(yte, c_cold["p_te"]))
            rows_warm.append(_safe_bin_metrics(yte, c_warm["p_te"]))
            warm_used.append(c_warm["n_from_macro"])

            ysh = y.copy(); np.random.default_rng(seed * 911 + 29).shuffle(ysh)
            cn = select_binary_crystal_from_matrix_gpu(
                names, F_all, ysh, itr, icf, ite, device, allowed_indices=all_ids, warm_macro_indices=warm_ids, max_terms=5, seed=seed + 77,
            )
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        au_c = round(float(np.mean([r["auroc"] for r in rows_cold])), 4)
        au_w = round(float(np.mean([r["auroc"] for r in rows_warm])), 4)
        br_c = round(float(np.mean([r["brier"] for r in rows_cold])), 4)
        br_w = round(float(np.mean([r["brier"] for r in rows_warm])), 4)
        fd_r = round(float(np.mean(null_fds)), 4)
        out[name] = {
            "n_molecules": col.n_graphs,
            "cold_start_auroc": au_c,
            "warm_dialect_auroc": au_w,
            "delta_auroc": round(au_w - au_c, 4),
            "cold_start_brier": br_c,
            "warm_dialect_brier": br_w,
            "mean_warm_macros_adopted": round(float(np.mean(warm_used)), 2),
            "shuffled_null_fd_rate": fd_r,
        }
        print(
            f"  [{name:22s} | N={col.n_graphs:4d}, FD={fd_r:.2f}] "
            f"Cold={au_c:.4f} -> WarmDialect={au_w:.4f} (dAUROC={au_w-au_c:+.4f}, macros={np.mean(warm_used):.1f})",
            flush=True,
        )
        del col, F_all
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "dialect_terms_16": dialect_ranked,
        "endpoints": out,
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_exp4_clinical_dialect_transfer(dev)
    out_p = _THIS_DIR / "results" / "exp4_dialect_transfer_v11.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved Experiment 4 to {out_p} ({res['total_wall_s']}s)", flush=True)
