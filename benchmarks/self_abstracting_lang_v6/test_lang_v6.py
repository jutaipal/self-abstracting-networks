"""Comprehensive pytest suite for `benchmarks/self_abstracting_lang_v6/`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from mol_lang_v6 import run_moleculenet_v6_benchmark
from multi_reg_fixpoint_v6 import run_wall2_multireg_fixpoint_benchmark
from polymorphic_online_v6 import PolymorphicOnlineLangV6
from polymorphic_online_v5 import PolymorphicGraphTask, _make_weighted_bf_task
from certified_fixpoint_v5 import make_wall1_task_splits


def test_wall1_12ch_electronic_and_3way_mdl_improves_esol_and_freesolv_zero_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    res_esol = run_moleculenet_v6_benchmark("ESOL", device, seeds=(42, 43))
    assert res_esol["shuffled_real_mol_null_fd_rate"] == 0.0
    assert res_esol["summary"]["LangV6_3Way_MDL_Hybrid"]["r2_mean"] > 0.80

    res_fs = run_moleculenet_v6_benchmark("FreeSolv", device, seeds=(42, 43))
    assert res_fs["shuffled_real_mol_null_fd_rate"] == 0.0
    assert res_fs["summary"]["LangV6_Crystal_12ch_Only"]["r2_mean"] > 0.72


def test_wall2_block_jacobian_2reg_synthesis_solves_gray_scott_and_fhn_with_zero_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    res = run_wall2_multireg_fixpoint_benchmark(device, seeds=(42, 43))
    s6 = res["arm_summary"]["LangV6_2Reg_SynthesizedAST"]
    s5 = res["arm_summary"]["LangV5_1Reg_CertifiedAST"]
    assert s6["solve_rate_all"] >= 0.99
    assert s6["null_fd_rate"] == 0.0
    assert s6["mean_distractor_prune_rate"] >= 0.99
    assert s6["solve_rate_all"] > s5["solve_rate_all"]


def test_wall3_low_rank_escalating_polymorphic_solves_rare_wpde_with_zero_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    agent = PolymorphicOnlineLangV6(alpha=0.05)

    # Even on the VERY FIRST 4 episodes from F_setup=0, low-rank + Kraft-penalized escalation solves!
    solved_cnt = 0
    for ep, s in enumerate((42, 43)):
        r_bf = agent.solve_and_learn_online(
            PolymorphicGraphTask(f"bf_{ep}", "node_weighted_pde", "Weighted_BF", False, "node", True, _make_weighted_bf_task(s, device)),
            seed=100 + ep,
        )
        r_dh = agent.solve_and_learn_online(
            PolymorphicGraphTask(f"dh_{ep}", "node_weighted_pde", "Dirichlet", False, "node", False, make_wall1_task_splits("W1_dirichlet_harmonic_34node", s, device)[:3]),
            seed=120 + ep,
        )
        solved_cnt += int(r_bf["solved"]) + int(r_dh["solved"])
    assert solved_cnt >= 3  # >= 75% immediately from cold start F_setup=0!

    # Strict 0.0% FD on structured null even with escalation enabled!
    nl_tr, nl_cf, nl_te, _ = make_wall1_task_splits("W1_null_struct_28node", 42, device)
    r_nl = agent.solve_and_learn_online(PolymorphicGraphTask("nl", "node_weighted_pde", "Null", True, "node", False, (nl_tr, nl_cf, nl_te)), seed=140)
    assert not r_nl["false_discovery"]
