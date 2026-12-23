"""Correctness, null-safety, outlier-resistance, and determinism tests for TwinFeedbackNet."""

from __future__ import annotations

import unittest
import numpy as np

from data import generate_problem
from metrics import evaluate_model
from model import _fit_ridge_half, _seed_from_twin_residual, _zero_grounded_gate, fit_twin_feedback


class TestTwinFeedback(unittest.TestCase):
    def test_decoy_probes_have_exact_zero_true_effect(self) -> None:
        prob = generate_problem(seed=1001, scenario="main_hybrid", n_train=512, n_test=256, n_probe=64)
        max_decoy_truth = float(np.max(np.abs(prob.true_probe_delta[20:])))
        self.assertLess(max_decoy_truth, 1e-12)

    def test_zero_grounded_gate_rejects_pure_null(self) -> None:
        rng = np.random.default_rng(42)
        false_positives = 0
        trials = 100
        for _ in range(trials):
            t1 = rng.normal(size=(40, 6))
            t2 = rng.normal(size=(40, 6))
            pi, _ = _zero_grounded_gate(t1, t2, c_fdr=3.6, use_neg_symmetry=True)
            false_positives += int(np.sum(pi > 0.0))
        # Across 4,000 null slots, false positive rate must be tiny (< 0.5%)
        self.assertLess(false_positives / (trials * 40), 0.005)

    def test_ridge_sandwich_tstats_calibrated_under_null(self) -> None:
        rng = np.random.default_rng(7)
        Z = rng.normal(size=(512, 20))
        Y = rng.normal(scale=3.0, size=(512, 6))
        _, _, t_stats, _, _, _ = _fit_ridge_half(Z, Y, lam=4.0)
        # Under pure null, empirical SD of t_stats should be close to 1.0 regardless of Y scale
        sd = float(np.std(t_stats))
        self.assertGreater(sd, 0.85)
        self.assertLess(sd, 1.15)

    def test_htwin_cancels_single_replica_outlier_spike(self) -> None:
        rng = np.random.default_rng(99)
        d, C, n = 32, 6, 512
        X1 = rng.normal(size=(n, d))
        X2 = rng.normal(size=(n, d))
        R1 = rng.normal(scale=0.5, size=(n, C))
        R2 = rng.normal(scale=0.5, size=(n, C))
        # Inject a massive outlier spike along direction e_0 in D1 ONLY
        e0 = np.zeros(d)
        e0[0] = 1.0
        X1[:5] = 4.0 * e0[None, :]
        R1[:5] = 50.0
        V_new, _ = _seed_from_twin_residual(X1, R1, X2, R2, np.zeros((d, 0)), n_seed=4, use_surprise=True)
        # No direction should align with the single-replica spike e0
        if V_new.shape[1] > 0:
            max_spike_cos = float(np.max(np.abs(V_new.T @ e0)))
            self.assertLess(max_spike_cos, 0.5)

    def test_whole_label_permutation_zero_false_power(self) -> None:
        prob = generate_problem(seed=2026, scenario="whole_label_perm", n_train=1024, n_val=256, n_test=512, n_probe=64)
        model = fit_twin_feedback(prob, name="twin_full", n_cycles=6, inner_steps=10)
        m = evaluate_model(prob, model)
        self.assertLess(m["decoy_rms"], 0.15)
        self.assertLess(m["pred_energy"], 0.25)

    def test_deterministic_same_seed_replay(self) -> None:
        p1 = generate_problem(seed=3001, scenario="main_hybrid", n_train=1024, n_val=256, n_test=256, n_probe=32)
        p2 = generate_problem(seed=3001, scenario="main_hybrid", n_train=1024, n_val=256, n_test=256, n_probe=32)
        m1 = fit_twin_feedback(p1, name="twin_full", n_cycles=5, inner_steps=8)
        m2 = fit_twin_feedback(p2, name="twin_full", n_cycles=5, inner_steps=8)
        self.assertTrue(np.allclose(m1.W, m2.W, atol=1e-12))
        self.assertTrue(np.allclose(m1.B, m2.B, atol=1e-12))

    def test_mid_training_prior_addition_expands_slots(self) -> None:
        prob = generate_problem(seed=4001, scenario="mid_prior_add", n_train=1024, n_val=256, n_test=256, n_probe=32)
        model = fit_twin_feedback(prob, name="twin_full", n_cycles=6, inner_steps=8, allow_mid_prior_add=True)
        expected_M = prob.W_prior_init.shape[1] + prob.n_plastic + prob.W_prior_late.shape[1]
        self.assertEqual(model.W.shape[1], expected_M)


if __name__ == "__main__":
    unittest.main()
