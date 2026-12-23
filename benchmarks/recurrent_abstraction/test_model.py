"""Correctness, null-safety, outlier-resistance, Hasse-cover, and determinism tests."""

from __future__ import annotations

import unittest
import numpy as np

from data import generate_problem
from metrics import evaluate_model
from model import (
    _fit_ridge_half,
    _fit_ridge_robust,
    _kfold_zero_grounded_gate,
    _seed_from_twin_residual,
    _zero_grounded_gate,
    fit_twin_feedback,
    fit_twin_v2,
)


class TestTwinFeedback(unittest.TestCase):
    def test_decoy_probes_have_exact_zero_true_effect(self) -> None:
        for sc in ("main_hybrid", "family_hasse"):
            prob = generate_problem(seed=1001, scenario=sc, n_train=512, n_test=256, n_probe=64)
            max_decoy_truth = float(np.max(np.abs(prob.true_probe_delta[20:])))
            self.assertLess(max_decoy_truth, 1e-12)

    def test_zero_grounded_gate_rejects_pure_null(self) -> None:
        rng = np.random.default_rng(42)
        fp_2 = 0
        fp_3 = 0
        trials = 100
        for _ in range(trials):
            t1 = rng.normal(size=(40, 6))
            t2 = rng.normal(size=(40, 6))
            t3 = rng.normal(size=(40, 6))
            pi2, _ = _zero_grounded_gate(t1, t2, c_fdr=3.8, use_neg_symmetry=True)
            pi3, _ = _kfold_zero_grounded_gate([t1, t2, t3], c_fdr=3.8)
            fp_2 += int(np.sum(pi2 > 0.0))
            fp_3 += int(np.sum(pi3 > 0.0))
        self.assertLess(fp_2 / (trials * 40), 0.005)
        self.assertLess(fp_3 / (trials * 40), 0.005)

    def test_ridge_sandwich_tstats_calibrated_under_null(self) -> None:
        rng = np.random.default_rng(7)
        Z = rng.normal(size=(512, 20))
        Y = rng.normal(scale=3.0, size=(512, 6))
        _, _, t_stats, _, _, _ = _fit_ridge_half(Z, Y, lam=4.0)
        sd = float(np.std(t_stats))
        self.assertGreater(sd, 0.85)
        self.assertLess(sd, 1.15)

    def test_huber_ridge_resists_extreme_outliers(self) -> None:
        rng = np.random.default_rng(13)
        Z = rng.normal(size=(512, 10))
        B_true = np.zeros((10, 4))
        B_true[:3] = 2.0
        Y = Z @ B_true + rng.normal(scale=0.3, size=(512, 4))
        Y_spiked = Y.copy()
        Y_spiked[:12] += 40.0  # ~2.3% massive corruption
        B_ols, _, _, _, _, _ = _fit_ridge_half(Z, Y_spiked, lam=2.0)
        B_rob, _, _, _, _, _ = _fit_ridge_robust(Z, Y_spiked, lam=2.0)
        err_ols = float(np.mean((B_ols - B_true) ** 2))
        err_rob = float(np.mean((B_rob - B_true) ** 2))
        self.assertLess(err_rob, 0.25 * err_ols)

    def test_htwin_cancels_single_replica_outlier_spike(self) -> None:
        rng = np.random.default_rng(99)
        d, C, n = 32, 6, 512
        X1 = rng.normal(size=(n, d))
        X2 = rng.normal(size=(n, d))
        R1 = rng.normal(scale=0.5, size=(n, C))
        R2 = rng.normal(scale=0.5, size=(n, C))
        e0 = np.zeros(d)
        e0[0] = 1.0
        X1[:5] = 4.0 * e0[None, :]
        R1[:5] = 50.0
        V_new, _ = _seed_from_twin_residual(X1, R1, X2, R2, np.zeros((d, 0)), n_seed=4, use_surprise=True)
        if V_new.shape[1] > 0:
            max_spike_cos = float(np.max(np.abs(V_new.T @ e0)))
            self.assertLess(max_spike_cos, 0.5)

    def test_whole_label_permutation_zero_false_power_v1_and_v2(self) -> None:
        prob = generate_problem(seed=2026, scenario="whole_label_perm", n_train=1024, n_val=256, n_test=512, n_probe=64)
        for model in (
            fit_twin_feedback(prob, name="twin_full", n_cycles=6, inner_steps=10),
            fit_twin_v2(prob, name="twin_v2_hasse", n_cycles=6, inner_steps=10, use_hasse=True),
        ):
            m = evaluate_model(prob, model)
            self.assertLess(m["decoy_rms"], 0.15)
            self.assertLess(m["pred_energy"], 0.25)

    def test_family_hasse_permutation_rejects_decoy_families(self) -> None:
        prob = generate_problem(seed=2027, scenario="family_hasse_perm", n_train=768, n_val=256, n_test=512, n_probe=64)
        model = fit_twin_v2(prob, name="twin_v2_hasse", n_cycles=6, inner_steps=10, use_hasse=True)
        m = evaluate_model(prob, model)
        self.assertLess(m["decoy_rms"], 0.10)
        self.assertLess(m["pred_energy"], 0.20)

    def test_deterministic_same_seed_replay(self) -> None:
        p1 = generate_problem(seed=3001, scenario="family_hasse", n_train=768, n_val=256, n_test=256, n_probe=32)
        p2 = generate_problem(seed=3001, scenario="family_hasse", n_train=768, n_val=256, n_test=256, n_probe=32)
        m1 = fit_twin_v2(p1, name="twin_v2_hasse", n_cycles=4, inner_steps=8, use_hasse=True)
        m2 = fit_twin_v2(p2, name="twin_v2_hasse", n_cycles=4, inner_steps=8, use_hasse=True)
        self.assertTrue(np.allclose(m1.W, m2.W, atol=1e-12))
        self.assertTrue(np.allclose(m1.B, m2.B, atol=1e-12))

    def test_mid_training_prior_addition_expands_slots(self) -> None:
        prob = generate_problem(seed=4001, scenario="mid_prior_add", n_train=1024, n_val=256, n_test=256, n_probe=32)
        model = fit_twin_v2(prob, name="twin_v2_hasse", n_cycles=6, inner_steps=8, use_hasse=True)
        expected_M = prob.W_prior_init.shape[1] + prob.n_plastic + prob.W_prior_late.shape[1]
        self.assertEqual(model.W.shape[1], expected_M)


if __name__ == "__main__":
    unittest.main()
