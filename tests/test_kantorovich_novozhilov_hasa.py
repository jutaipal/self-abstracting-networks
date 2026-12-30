"""Tests for `san.hasa.kantorovich_novozhilov` (Dudkin–Ershov IAD, Novozhilov Feedback-Cost Partition,
Gol'shtein–Tret'yakov Proximal Stabilization, and Kantorovich Rental Valuation Gate)."""
from __future__ import annotations

import subprocess
import sys
import numpy as np

from san.hasa import (
    dudkin_ershov_iad_solve,
    golshtein_tretyakov_proximal_step,
    kantorovich_rental_slot_gate,
    novozhilov_feedback_cost_partition,
)
from san.hasa.kantorovich_novozhilov import KANTOROVICH_NOVOZHILOV_PROVENANCE


def test_kantorovich_novozhilov_is_strictly_zero_torch_and_zero_scipy() -> None:
    code = (
        "import sys, san, san.hasa, san.hasa.kantorovich_novozhilov; "
        "assert 'torch' not in sys.modules; assert 'scipy' not in sys.modules; "
        "print('ZERO_HEAVY_DEPS_KN_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "ZERO_HEAVY_DEPS_KN_OK" in out
    assert "KantorovichNovozhilovSANTheory.lean" in KANTOROVICH_NOVOZHILOV_PROVENANCE["lean_file"]


def test_dudkin_ershov_iad_converges_and_matches_exact_leontief_solution() -> None:
    # 6-sector productive Leontief input-output matrix (spectral radius < 1)
    A = np.array([
        [0.15, 0.08, 0.05, 0.02, 0.01, 0.01],
        [0.10, 0.12, 0.06, 0.03, 0.01, 0.01],
        [0.02, 0.03, 0.18, 0.12, 0.02, 0.01],
        [0.01, 0.02, 0.14, 0.15, 0.03, 0.02],
        [0.01, 0.01, 0.02, 0.02, 0.20, 0.12],
        [0.01, 0.01, 0.01, 0.02, 0.15, 0.18],
    ], dtype=np.float64)
    y = np.array([10.0, 12.0, 8.0, 15.0, 6.0, 9.0], dtype=np.float64)
    x_exact = np.linalg.solve(np.eye(6) - A, y)

    # Start with overly coarse 2-group aggregation [[0,1,2], [3,4,5]]
    res = dudkin_ershov_iad_solve(A, y, groups=[[0, 1, 2], [3, 4, 5]], max_iter=35, tol=1e-7)
    assert res.converged is True
    assert np.allclose(res.x_solution, x_exact, atol=1e-5)
    assert res.residual_history[-1] < res.residual_history[0]


def test_novozhilov_feedback_cost_partitions_compatible_and_walls_incompatible_contexts() -> None:
    # GaryMoore & Santana have tiny mutual feedback cost (0.04); Vivaldi moderate with Blues (0.28);
    # Reggae/C64 has high feedback cost (>0.65) against Blues/Baroque -> strictly isolated!
    names = ["GaryMoore", "Santana", "Vivaldi", "Reggae_C64"]
    C_fb = np.array([
        [0.00, 0.04, 0.28, 0.72],
        [0.05, 0.00, 0.30, 0.68],
        [0.25, 0.31, 0.00, 0.65],
        [0.75, 0.70, 0.66, 0.00],
    ], dtype=np.float64)
    part = novozhilov_feedback_cost_partition(names, C_fb, max_feedback_cost=0.15, direct_coding_saving=0.25)
    assert ["GaryMoore", "Santana"] in part.partitions
    assert ["Vivaldi"] in part.partitions
    assert ["Reggae_C64"] in part.partitions
    assert part.accepted_merges == 1
    assert part.rejected_merges >= 3
    assert part.total_feedback_cost_avoided > 1.0


def test_golshtein_tretyakov_proximal_breaks_plateau_ties() -> None:
    # Degenerate flat plateau: all 3 candidates have identical raw loss = 0.50!
    losses = np.array([0.50, 0.50, 0.50])
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]])
    prev = np.array([1.0, 0.0])
    idx, aug = golshtein_tretyakov_proximal_step(losses, coords, prev, gamma=0.4)
    assert idx == 1  # Strictly locks onto prev_coord on a flat plateau -> zero oscillation!
    assert aug[1] < aug[0] and aug[1] < aug[2]


def test_kantorovich_rental_slot_gate() -> None:
    active = {"motif_A": 12.0, "motif_B": 4.5, "motif_C": 8.0}
    # At full capacity (max_capacity=3), live rental price = 4.5 ("motif_B")!
    d_reject = kantorovich_rental_slot_gate(active, candidate_gain=3.8, max_capacity=3)
    assert d_reject.accepted is False
    assert d_reject.rental_price == 4.5
    assert d_reject.displaced_slot_name is None

    d_accept = kantorovich_rental_slot_gate(active, candidate_gain=7.2, max_capacity=3)
    assert d_accept.accepted is True
    assert d_accept.displaced_slot_name == "motif_B"
    assert np.isclose(d_accept.net_surplus, 2.7)
