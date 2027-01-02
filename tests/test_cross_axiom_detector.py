"""Unit tests for generalized CrossRepresentationDetector & SAN custom primitive."""

from __future__ import annotations

import math
import unittest

import numpy as np

from san.hasa import (
    CrossRepresentationDetector,
    build_cross_representation_pillar,
    cross_representation_primitive,
)


class TestCrossRepresentationDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = CrossRepresentationDetector(bank_bits=8192, z_threshold=4.0)

    def test_detects_strided_inverted_pi_digits(self) -> None:
        pi_s3_inv = self.detector.bank["pi"][::3].translate(str.maketrans("01", "10"))
        sample = pi_s3_inv[1200 : 1200 + 300]
        rep = self.detector.detect(bits=sample)
        self.assertTrue(rep.detected)
        self.assertEqual(rep.winning_channel, "digit_comb")
        self.assertEqual(rep.digit_comb.constant, "pi")
        self.assertEqual(rep.digit_comb.stride, 3)
        self.assertTrue(rep.digit_comb.inverted)
        self.assertEqual(rep.digit_comb.offset, 3600)
        self.assertLess(rep.kraft_p_bound, 1e-50)

    def test_detects_nonlinearly_warped_sturmian_rotation(self) -> None:
        alpha = math.sqrt(2.0) - 1.0
        raw = np.array([(0.417 + n * alpha) % 1.0 for n in range(400)])
        warped = np.sinh(2.0 * raw) + 7.0  # unknown monotonic frame warp
        rep = self.detector.detect(warped, seed=11)
        self.assertTrue(rep.detected)
        self.assertGreater(rep.confidence_z, 10.0)

    def test_detects_warped_logistic_chaos(self) -> None:
        x = np.empty(400)
        x[0] = 0.2718281828
        for i in range(1, 400):
            x[i] = 4.0 * x[i - 1] * (1.0 - x[i - 1])
        warped = np.exp(3.0 * x) - 4.2
        rep = self.detector.detect(warped, seed=12)
        self.assertTrue(rep.detected)
        self.assertGreater(rep.confidence_z, 10.0)

    def test_detects_dual_basis_sparse_harmonic(self) -> None:
        rng = np.random.default_rng(99)
        t = np.arange(400, dtype=float)
        # Sparse in Fourier dual basis, warped nonlinearly + noise
        sig = np.sin(2.0 * math.pi * 0.173 * t) + 0.8 * np.cos(2.0 * math.pi * 0.311 * t)
        warped = np.tanh(sig) + 0.15 * rng.normal(size=len(t))
        rep = self.detector.detect(warped, seed=13)
        self.assertTrue(rep.detected)
        self.assertIn(rep.winning_channel, ("dual_spectral_sparsity_comb", "ordinal_dynamical_comb"))

    def test_detects_catalog_quantization_via_cf_comb(self) -> None:
        rng = np.random.default_rng(77)
        # Simulated 2-decimal rounded catalog values (like GWOSC chi_eff)
        quant = np.round(rng.uniform(-0.4, 0.4, size=300), 2)
        rep = self.detector.detect(quant, seed=14)
        self.assertTrue(rep.detected)
        self.assertEqual(rep.winning_channel, "cf_quantization_comb")

    def test_zero_false_positives_on_25_gaussian_nulls(self) -> None:
        rng = np.random.default_rng(20270102)
        fps = 0
        for i in range(25):
            x = rng.normal(size=350)
            rep = self.detector.detect(x, n_shuffles=24, seed=500 + i)
            if rep.detected:
                fps += 1
        self.assertEqual(fps, 0)

    def test_custom_primitive_modes(self) -> None:
        x = np.linspace(0.0, 2.0, 20)
        for mode in ("dual_phase_sin", "dual_phase_cos", "fractional_shift", "cf_reciprocal_part"):
            out = cross_representation_primitive(x, mode=mode, freq=math.pi)
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(np.all(np.isfinite(out)))

    def test_pillar_abstains_on_noise_and_recovers_hidden_dual_phase(self) -> None:
        rng = np.random.default_rng(123)
        # 1. Pure GIGO noise -> must abstain cleanly
        X_n = rng.normal(size=(300, 2))
        y_n = rng.normal(size=300)
        p_null = build_cross_representation_pillar(
            X_n[:180], y_n[:180], X_n[180:240], y_n[180:240], seed=1
        )
        self.assertTrue(p_null.provenance.get("gigo_abstained") or p_null.provenance.get("screen_abstained"))

        # 2. Hidden dual-basis harmonic in X[:, 0] (linear corr ~ 0, dual phase R^2 > 0.85!)
        X_s = rng.uniform(0.0, 1.0, size=(360, 2))
        y_s = np.sin(2.0 * math.pi * 3.0 * X_s[:, 0]) + 0.5 * np.cos(2.0 * math.pi * 3.0 * X_s[:, 0]) + 0.08 * rng.normal(size=360)
        pillar = build_cross_representation_pillar(
            X_s[:220], y_s[:220], X_s[220:290], y_s[220:290], seed=2
        )
        self.assertFalse(pillar.provenance.get("gigo_abstained", True))
        pred_confirm = pillar.predictor_fn(X_s[290:])
        y_confirm = y_s[290:]
        r2_confirm = 1.0 - float(np.sum((y_confirm - pred_confirm) ** 2)) / float(np.sum((y_confirm - np.mean(y_confirm)) ** 2))
        self.assertGreater(r2_confirm, 0.85)


if __name__ == "__main__":
    unittest.main()
