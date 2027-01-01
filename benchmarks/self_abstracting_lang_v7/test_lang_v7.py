"""Comprehensive pytest suite for `benchmarks/self_abstracting_lang_v7/`."""
from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_V6_DIR = _THIS_DIR.parent / "self_abstracting_lang_v6"
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from polymorphic_online_v7 import PolymorphicOnlineLangV7
from polymorphic_online_v5 import PolymorphicGraphTask, _make_weighted_bf_task
from certified_fixpoint_v5 import make_wall1_task_splits
from diff_fixpoint_v7 import run_medium_diff_fixpoint_v7_benchmark
from mol_cls_sparse_v7 import run_hard_binary_moleculenet_benchmark, run_sparse_256node_scaling_benchmark


def test_easy_3way_cascading_polymorphic_v7_solves_100pct_wpde_with_zero_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    agent = PolymorphicOnlineLangV7(alpha=0.05)

    for ep, s in enumerate((42, 43)):
        r_bf = agent.solve_and_learn_online(
            PolymorphicGraphTask(f"bf_{ep}", "node_weighted_pde", "Weighted_BF", False, "node", True, _make_weighted_bf_task(s, device)),
            seed=100 + ep,
        )
        r_dh = agent.solve_and_learn_online(
            PolymorphicGraphTask(f"dh_{ep}", "node_weighted_pde", "Dirichlet", False, "node", False, make_wall1_task_splits("W1_dirichlet_harmonic_34node", s, device)[:3]),
            seed=120 + ep,
        )
        assert r_bf["solved"] and r_dh["solved"]

    nl_tr, nl_cf, nl_te, _ = make_wall1_task_splits("W1_null_struct_28node", 42, device)
    r_nl = agent.solve_and_learn_online(PolymorphicGraphTask("nl", "node_weighted_pde", "Null", True, "node", False, (nl_tr, nl_cf, nl_te)), seed=140)
    assert not r_nl["false_discovery"]


def test_medium_diff_projected_adam_2reg_beats_discrete_offgrid_zero_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    res = run_medium_diff_fixpoint_v7_benchmark(device, seeds=(42, 43))
    s7 = res["arm_summary"]["LangV7_DiffProjected_2RegAST"]
    s6 = res["arm_summary"]["LangV6_Discrete_2RegAST"]
    assert s7["null_fd_rate"] == 0.0
    assert s7["mean_nrmse_non_null"] < s6["mean_nrmse_non_null"]
    assert s7["solve_rate_all"] >= s6["solve_rate_all"]


def test_hard_binary_bace_classification_and_sparse_256node_scaling() -> None:
    device = resolve_device(prefer_cuda=True)
    res_bace = run_hard_binary_moleculenet_benchmark("BACE", device, seeds=(42, 43))
    assert res_bace["shuffled_real_mol_null_fd_rate"] == 0.0
    assert res_bace["summary"]["LangV7_3Way_BernMDL_Hybrid"]["auroc_mean"] > 0.72

    sp = run_sparse_256node_scaling_benchmark(device, seeds=(42, 43))
    assert sp["sparse_vs_dense_max_err"] < 1e-4
    assert sp["memory_reduction_factor"] > 4.0
    assert sp["signal_solve_rate_256n"] >= 0.99
    assert sp["null_fd_rate_256n"] == 0.0
