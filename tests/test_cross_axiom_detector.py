"""Unit tests for Kraft-weighted MDL CrossRepresentationDetector & SAN primitive."""

from __future__ import annotations

import math
import unittest

import numpy as np

from san.hasa import (
    CrossRepresentationDetector,
    build_cross_representation_pillar,
    cross_representation_primitive,
    elias_gamma_bits,
)


class TestCrossRepresentationDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = CrossRepresentationDetector(bank_bits=8192, z_threshold=4.0)

    def test_mdl_bank_kraft_inequality_and_ordering(self) -> None:
        # 35 MDL-ordered generators; exact prefix-free Kraft sum <= 1.0
        self.assertGreaterEqual(len(self.detector.mdl_entries), 35)
        self.assertLessEqual(self.detector.generator_kraft_sum, 1.0)
        # Shortest fundamental constants come first
        top6 = [e.name for e in self.detector.mdl_entries[:6]]
        self.assertEqual(top6, ["sqrt2", "pi", "phi", "e", "ln2", "sqrt3"])
        self.assertEqual(elias_gamma_bits(1), 1)
        self.assertEqual(elias_gamma_bits(2), 3)

    def test_early_digit_pays_strictly_fewer_prior_bits_than_deep_offset(self) -> None:
        early = self.detector.bank["sqrt2"][0:40]
        deep = self.detector.bank["sqrt2"][4000:4040]
        r_early = self.detector.detect(bits=early)
        r_deep = self.detector.detect(bits=deep)
        self.assertTrue(r_early.detected)
        self.assertEqual(r_early.digit_comb.constant, "sqrt2")
        self.assertEqual(r_early.digit_comb.offset, 0)
        self.assertLess(r_early.digit_comb.prior_bits, r_deep.digit_comb.prior_bits)
        self.assertGreater(r_early.digit_comb.mdl_gain_bits, r_deep.digit_comb.mdl_gain_bits)

    def test_detects_strided_inverted_pi_and_derived_mdl_constants(self) -> None:
        # 1. Strided + polarity-inverted pi
        pi_s3_inv = self.detector.bank["pi"][::3].translate(str.maketrans("01", "10"))
        rep = self.detector.detect(bits=pi_s3_inv[1200 : 1200 + 300])
        self.assertTrue(rep.detected)
        self.assertEqual(rep.winning_channel, "digit_comb")
        self.assertEqual(rep.digit_comb.constant, "pi")
        self.assertEqual(rep.digit_comb.stride, 3)
        self.assertTrue(rep.digit_comb.inverted)
        self.assertEqual(rep.digit_comb.offset, 3600)
        self.assertLess(rep.kraft_p_bound, 1e-50)

        # 2. Cube root cbrt2, zeta(2)=pi^2/6, periodic CF [0;1,2], Thue-Morse, Fibonacci, Champernowne
        for cname in ("cbrt2", "zeta2", "cf_1_2", "thue_morse", "fibonacci_word", "champernowne2"):
            sample = self.detector.bank[cname][500:750]
            r = self.detector.detect(bits=sample)
            self.assertTrue(r.detected, f"Failed to detect {cname}")
            self.assertEqual(r.winning_channel, "digit_comb")
            self.assertGreater(r.digit_comb.mdl_gain_bits, 100.0)

    def test_detects_nonlinearly_warped_sturmian_rotation(self) -> None:
        alpha = math.sqrt(2.0) - 1.0
        raw = np.array([(0.417 + n * alpha) % 1.0 for n in range(400)])
        warped = np.sinh(2.0 * raw) + 7.0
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
        sig = np.sin(2.0 * math.pi * 0.173 * t) + 0.8 * np.cos(2.0 * math.pi * 0.311 * t)
        warped = np.tanh(sig) + 0.15 * rng.normal(size=len(t))
        rep = self.detector.detect(warped, seed=13)
        self.assertTrue(rep.detected)
        self.assertIn(rep.winning_channel, ("dual_spectral_sparsity_comb", "ordinal_dynamical_comb"))

    def test_detects_catalog_quantization_via_cf_comb(self) -> None:
        rng = np.random.default_rng(77)
        quant = np.round(rng.uniform(-0.4, 0.4, size=300), 2)
        rep = self.detector.detect(quant, seed=14)
        self.assertTrue(rep.detected)
        self.assertIn(rep.winning_channel, ("cf_quantization_comb", "replicated_lattice"))

    def test_reverse_graph_origin_detects_noisy_integer_hops_and_ultrametric_tree(self) -> None:
        rng = np.random.default_rng(31415)
        # 1. Noisy integer-hop lattice shifted by arbitrary unknown offset +17.391
        #    (macroscopically looks like a Gaussian cloud, microscopically discrete graph hops!)
        hops = rng.integers(-6, 7, size=320).astype(float)
        x_lattice = 17.391 + 0.37 * hops + rng.normal(0.0, 0.03, size=320)
        rep_lat = self.detector.detect(x_lattice, seed=15)
        self.assertTrue(rep_lat.detected)
        self.assertIsNotNone(rep_lat.graph_origin)
        self.assertTrue(rep_lat.graph_origin["detected"])
        self.assertGreater(rep_lat.graph_origin["z_lattice_comb"], 6.0)

        # 2. Hierarchical 2-level ultrametric tree clusters (distinct branches)
        centers = np.array([-10.0, -9.8, 10.0, 10.2])
        x_tree = centers[rng.integers(0, 4, size=320)] + rng.normal(0.0, 0.02, size=320)
        rep_tree = self.detector.detect(x_tree, seed=16)
        self.assertTrue(rep_tree.detected)
        self.assertIsNotNone(rep_tree.graph_origin)
        self.assertGreater(rep_tree.graph_origin["z_ultrametric_collapse"], 6.0)

    def test_zero_false_positives_on_30_gaussian_nulls(self) -> None:
        rng = np.random.default_rng(20270102)
        fps = 0
        for i in range(30):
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
        X_n = rng.normal(size=(300, 2))
        y_n = rng.normal(size=300)
        p_null = build_cross_representation_pillar(
            X_n[:180], y_n[:180], X_n[180:240], y_n[180:240], seed=1
        )
        self.assertTrue(p_null.provenance.get("gigo_abstained") or p_null.provenance.get("screen_abstained"))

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


    def test_ties_and_bit_diagnostics(self):
        tied = self.detector.detect(np.ones(350),seed=21)
        self.assertFalse(tied.dual_spectral["detected"])
        self.assertFalse(tied.graph_origin["graph_identified"])
        bits = "".join(map(str,np.random.default_rng(8721).integers(2,size=600)))
        result = self.detector.detect(bits=bits)
        for item in [result.ordinal_dynamical,result.dual_spectral,result.cf_quantization,result.graph_origin]:
            self.assertIsNotNone(item)
        self.assertTrue(result.graph_origin["imposed_byte_grid"])
        self.assertFalse(result.graph_origin["detected"])

if __name__ == "__main__":
    unittest.main()
