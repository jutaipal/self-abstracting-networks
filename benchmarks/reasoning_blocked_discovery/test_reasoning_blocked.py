"""
test_reasoning_blocked.py
Unit tests verifying all 3 Reasoning-Error-Blocked Discovery challenges + F03 null controls:
  1. F46 raw-space background hypersphere subtraction rescues nonlinear graph/energy recovery at d=256
     while rejecting pure noise (0 rank)
  2. F06+F34+F45 Formal Fog recovers exact localized zero-marginal Mechanism C and rejects pure Mech A
  3. F44 auto-hardening slashes heavy-tail diffusivity error while staying silent on clean Gaussian data
  4. F47 50/50 boundary probing yields higher Shannon bits/query and OOD IoU than uniform random queries
"""

from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from challenge1_f46_background_shell import run_f46_episode
from challenge2_f06_f34_f45_fog import run_f06_f34_f45_episode
from challenge3_f44_f47_tails_bandwidth import (
    run_f44_heavy_tail_episode,
    run_f47_bandwidth_episode,
)


def test_f46_raw_background_hypersphere_subtraction_at_d256_and_null():
    res = run_f46_episode(ambient_dim=256, seed=7070)
    assert res["est_rank"] == 3
    assert res["graph_auroc_f46"] > 0.90
    assert res["energy_r2_f46"] > 0.75
    assert res["energy_r2_naive"] < 0.25
    assert res["energy_r2_f46"] > res["energy_r2_post_debias"] + 0.35

    res_null = run_f46_episode(ambient_dim=256, seed=7070, null_signal=True)
    assert res_null["null_false_positive"] is False
    assert res_null["est_rank"] == 0


def test_f06_f34_f45_formal_fog_recovery_and_null():
    res = run_f06_f34_f45_episode(seed=7070, has_hidden_mech_c=True)
    assert res["exact_mech_c_recovered"] is True
    assert res["max_marginal_corr_r2"] < 0.05  # F34: strictly weak/zero marginal signal
    assert res["hasa_full"]["rare_rmse"] < 0.35 * res["global_A"]["rare_rmse"]
    assert res["hasa_full"]["q99_err"] < 0.45 * res["global_A"]["q99_err"]

    res_null = run_f06_f34_f45_episode(seed=7070, has_hidden_mech_c=False)
    assert res_null["discovered_rare"] is False


def test_f44_heavy_tail_auto_hardening_and_gaussian_silence():
    r_ht = run_f44_heavy_tail_episode(seed=7070, heavy_tail=True)
    assert r_ht["f44_triggered"] is True
    assert r_ht["f44_rel_err"] < 0.15
    assert r_ht["f44_rel_err"] < 0.30 * r_ht["ols_rel_err"]
    assert r_ht["conservation_err"] < 1e-13

    r_clean = run_f44_heavy_tail_episode(seed=7070, heavy_tail=False)
    assert r_clean["f44_triggered"] is False
    assert r_clean["f44_rel_err"] == r_clean["ols_rel_err"]


def test_f47_max_entropy_boundary_beats_uniform_bandwidth():
    r = run_f47_bandwidth_episode(seed=7070, query_budgets=(20, 40, 80))
    assert r["f47_bits_per_query"] > r["uniform_bits_per_query"] + 0.30
    assert r["f47_iou_by_q"][80] > r["uniform_iou_by_q"][80] + 0.10
