"""Unit tests for the Pruned, Deduplicated Sparse Wolfram & Graph-CA Last-Resort Fallback."""
from __future__ import annotations

import numpy as np


def test_pruning_removes_trivial_dead_and_duplicate_1d_rules():
    from san.hasa import prune_1d_wolfram_rules
    from san.hasa.wolfram_fallback import TRIVIAL_1D_RULES

    pruned_t12 = prune_1d_wolfram_rules(steps=12, width=31)
    # Must remove trivial constants/shifts, fast-dying rules, and duplicates (well under 256!)
    assert len(pruned_t12) < 180
    assert all(r not in TRIVIAL_1D_RULES for r in pruned_t12)
    # Canonical chaotic/universal rules must survive pruning!
    assert 30 in pruned_t12
    assert 90 in pruned_t12
    assert 110 in pruned_t12


def test_sparse_wolfram_1d_recovers_rule30_rule110_no_middle_frames_and_rejects_noise():
    from san.hasa import SparseWolfram1DFallback, rollout_eca_1d

    rng = np.random.default_rng(1601)
    X0 = rng.integers(0, 2, size=(120, 25), dtype=np.uint8)
    X_ood = rng.integers(0, 2, size=(40, 25), dtype=np.uint8)

    for true_rule in (30, 110):
        Y12 = rollout_eca_1d(X0, true_rule, steps=12)
        Y_ood_24 = rollout_eca_1d(X_ood, true_rule, steps=24)  # unseen deeper rollout OOD!
        fb = SparseWolfram1DFallback(candidate_steps=(1, 4, 8, 12), seed=1601)
        res = fb.fit(X0[:60], Y12[:60], X0[60:], Y12[60:])
        assert res.accepted is True
        assert res.rule_id == true_rule
        assert res.steps == 12
        assert float(np.mean(res.predict(X_ood, steps=24) == Y_ood_24)) == 1.0

    # Random bit noise -> strictly rejected (0 false alarms!)
    Y_noise = rng.integers(0, 2, size=(120, 25), dtype=np.uint8)
    fb_n = SparseWolfram1DFallback(candidate_steps=(1, 4, 8, 12), seed=1602)
    res_n = fb_n.fit(X0[:60], Y_noise[:60], X0[60:], Y_noise[60:])
    assert res_n.accepted is False
    assert res_n.rule_id is None


def test_sparse_graph_ca_recovers_conway_life_multistep_and_rejects_noise():
    from san.hasa import SparseGraphCAFallback, build_2d_moore_adj_matrix, rollout_graph_outer_totalistic

    rng = np.random.default_rng(1603)
    A = build_2d_moore_adj_matrix(8, 8, periodic=True)
    X0 = (rng.uniform(0, 1, size=(100, 64)) < 0.35).astype(np.uint8)
    X_ood = (rng.uniform(0, 1, size=(30, 64)) < 0.35).astype(np.uint8)

    # Conway's Game of Life (B3/S23) rolled 3 steps with ZERO intermediate frames!
    Y3 = rollout_graph_outer_totalistic(X0, A, birth_set=(3,), survive_set=(2, 3), steps=3)
    Y_ood_6 = rollout_graph_outer_totalistic(X_ood, A, birth_set=(3,), survive_set=(2, 3), steps=6)

    fb = SparseGraphCAFallback(candidate_steps=(1, 2, 3, 4), seed=1603)
    res = fb.fit(X0[:50], Y3[:50], X0[50:], Y3[50:], A)
    assert res.accepted is True
    assert res.rule_name == "Conway_Life_B3_S23"
    assert res.steps == 3
    assert float(np.mean(res.predict(X_ood, A, steps=6) == Y_ood_6)) == 1.0

    # Random 2D bit noise -> strictly rejected!
    Y_noise = rng.integers(0, 2, size=(100, 64), dtype=np.uint8)
    res_n = fb.fit(X0[:50], Y_noise[:50], X0[50:], Y_noise[50:], A)
    assert res_n.accepted is False
