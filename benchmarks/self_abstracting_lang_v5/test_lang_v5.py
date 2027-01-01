"""Comprehensive pytest suite for `benchmarks/self_abstracting_lang_v5/`."""
from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from certified_fixpoint_v5 import run_wall1_certified_fixpoint_benchmark
from mol_lang_v5 import run_single_moleculenet_benchmark
from polymorphic_online_v5 import PolymorphicOnlineLangV5, PolymorphicGraphTask, _make_weighted_bf_task
from certified_fixpoint_v5 import make_wall1_task_splits
from mol_lang_v5 import balanced_scaffold_split, compute_apsp_topological_channels_gpu, load_moleculenet_graphs
import numpy as np


def test_wall1_certified_ast_fixpoint_prunes_unstable_and_solves_nonlinear_dirichlet() -> None:
    device = resolve_device(prefer_cuda=True)
    res = run_wall1_certified_fixpoint_benchmark(device, seeds=(42, 43))
    s5 = res["arm_summary"]["LangV5_CertifiedASTFixpoint"]
    s4 = res["arm_summary"]["LangV4_FixedTemplates"]
    assert s5["solve_rate_all"] >= 0.99
    assert s5["null_fd_rate"] == 0.0
    assert s5["mean_distractor_prune_rate"] >= 0.99
    assert s5["solve_rate_all"] > s4["solve_rate_all"]


def test_wall2_higher_order_mol_lang_v5_esol_and_freesolv_with_zero_null_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    for ds in ("ESOL", "FreeSolv"):
        res = run_single_moleculenet_benchmark(ds, device, seeds=(42, 43))
        assert res["shuffled_real_mol_null_fd_rate"] == 0.0
        assert res["summary"]["LangV5_Crystal_Only"]["rmse_mean"] < res["summary"]["BagOfAtoms_Linear"]["rmse_mean"]
        assert res["summary"]["LangV5_Crystal_Plus_MDL_Fluid"]["r2_mean"] > 0.72


def test_wall3_polymorphic_online_agent_handles_all_three_domains_with_zero_null_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    agent = PolymorphicOnlineLangV5(alpha=0.05)

    # 1) Cold-start polymorphic exploration over weighted/PDE node tasks (6 episodes)
    wpde_solved = 0
    for ep, s in enumerate((42, 43, 44)):
        bf = PolymorphicGraphTask(f"bf_{ep}", "node_weighted_pde", "Weighted_BF", False, "node", True, _make_weighted_bf_task(s, device))
        r_bf = agent.solve_and_learn_online(bf, seed=100 + ep)
        assert r_bf["arm"] in agent.NODE_WPDE_ARMS
        wpde_solved += int(r_bf["solved"])

        dh = PolymorphicGraphTask(f"dh_{ep}", "node_weighted_pde", "Dirichlet", False, "node", False, make_wall1_task_splits("W1_dirichlet_harmonic_34node", s, device)[:3])
        r_dh = agent.solve_and_learn_online(dh, seed=120 + ep)
        assert r_dh["arm"] in agent.NODE_WPDE_ARMS
        wpde_solved += int(r_dh["solved"])
    assert wpde_solved >= 1  # Bandit discovers solving arms online from F_setup=0!

    # Node structured null must yield 0 FD!
    nl_tr, nl_cf, nl_te, _ = make_wall1_task_splits("W1_null_struct_28node", 42, device)
    r_nl = agent.solve_and_learn_online(PolymorphicGraphTask("nl", "node_weighted_pde", "Null", True, "node", False, (nl_tr, nl_cf, nl_te)), seed=140)
    assert not r_nl["false_discovery"]

    # 2) Real FreeSolv molecular task + shuffled-label real-molecule null control!
    A, W, X6, M, y, sc = load_moleculenet_graphs("FreeSolv")
    X10 = compute_apsp_topological_channels_gpu(A, X6, M, device)
    itr, icf, ite = balanced_scaffold_split(sc, seed=42)
    mol_t = PolymorphicGraphTask("t3", "graph_molecular", "FreeSolv", False, "graph", True,
                                 {"A": A, "W": W, "X10": X10, "M": M, "y": y, "idx_tr": itr, "idx_cf": icf, "idx_te": ite, "device": device})
    r3 = agent.solve_and_learn_online(mol_t, seed=103)
    assert r3["arm"] in agent.GRAPH_MOL_ARMS
    assert r3["solved"]

    y_sh = y.copy()
    np.random.default_rng(77).shuffle(y_sh)
    mol_null = PolymorphicGraphTask("t4", "graph_molecular", "FreeSolv_Null", True, "graph", True,
                                    {"A": A, "W": W, "X10": X10, "M": M, "y": y_sh, "idx_tr": itr, "idx_cf": icf, "idx_te": ite, "device": device})
    r4 = agent.solve_and_learn_online(mol_null, seed=104)
    assert not r4["false_discovery"]
