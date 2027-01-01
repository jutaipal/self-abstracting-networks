"""Comprehensive pytest suite for `benchmarks/self_abstracting_lang_v4/`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from unfamiliar_tasks import build_unfamiliar_mixed_suite
from lang_v4 import WeightedGraphSplit, eval_coupled_pde_loop_gpu, eval_weighted_min_plus_fixpoint_gpu, solve_v4_frontier_task_gpu
from online_lang_v4 import LifelongOnlineLangV4
from esol_mol_benchmark import load_esol_molecular_graphs, run_esol_molecular_benchmark, scaffold_disjoint_split
from run_lang_v4_benchmark import run_frontiers_1_and_3


def test_frontier1_and_3_global_weighted_bellman_and_coupled_pde() -> None:
    device = resolve_device(prefer_cuda=True)
    res = run_frontiers_1_and_3(device, seeds=(42, 43))
    s_v4 = res["arm_summary"]["LangV4_Full"]
    s_v3 = res["arm_summary"]["LangV3_Local_Unweighted"]
    assert s_v4["solve_rate_all"] >= 0.99
    assert s_v4["null_fd_rate"] == 0.0
    assert s_v4["solve_rate_all"] > s_v3["solve_rate_all"]
    assert res["task_summary"]["F3_weighted_bellman_32node"]["LangV4_Full"]["mean_nrmse"] < 1e-3
    assert res["task_summary"]["F3_coupled_2reg_pde_34node"]["LangV4_Full"]["mean_nrmse"] < 0.08


def test_frontier2_anytime_kraft_eliminates_online_null_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    agent = LifelongOnlineLangV4(alpha=0.05)
    # Run 2 rounds across seeds (44, 46) that leaked in LangV3 and verify strict 0% FD!
    null_fds = 0
    for s_val in (44, 46):
        suite = build_unfamiliar_mixed_suite(device, seed=s_val, is_meta_dev=False)
        for ti, task in enumerate(suite):
            rec = agent.solve_and_learn_online(task, seed=s_val * 100 + ti * 13)
            if task.is_null and rec["n_selected"] > 0:
                null_fds += 1
    assert null_fds == 0


def test_frontier4_esol_scaffold_disjoint_and_real_mol_null_control() -> None:
    device = resolve_device(prefer_cuda=True)
    csv_path = _THIS_DIR / "data" / "esol_delaney.csv"
    A, W, X, M, y, scaffolds = load_esol_molecular_graphs(csv_path, device)
    assert len(y) >= 1100
    idx_tr, idx_cf, idx_te = scaffold_disjoint_split(scaffolds, seed=42)
    assert len({scaffolds[i] for i in idx_tr} & {scaffolds[i] for i in idx_te}) == 0

    res = run_esol_molecular_benchmark(seeds=(42, 43), prefer_cuda=True)
    # Discovered Crystal alone must beat BagOfAtoms_Linear (proving graph structure helps real solubility!)
    assert res["summary"]["LangV4_Crystal_Only"]["rmse_mean"] < res["summary"]["BagOfAtoms_Linear"]["rmse_mean"]
    # Crystal + MDL Fluid must achieve strong R2 (> 0.75) and Spearman (> 0.88) on real scaffold-disjoint molecules
    assert res["summary"]["LangV4_Crystal_Plus_MDL_Fluid"]["r2_mean"] > 0.75
    assert res["summary"]["LangV4_Crystal_Plus_MDL_Fluid"]["spearman_mean"] > 0.88
    # Shuffled real-molecule null control must produce 0% FD!
    assert res["shuffled_real_mol_null_fd_rate"] == 0.0
