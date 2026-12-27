"""NumPy-only regression tests. Run from this directory with unittest."""
import unittest

import numpy as np

if __package__:
    from .paired_recovery import PairedInterventions, evaluate_predictor, paired_summary
else:
    from paired_recovery import PairedInterventions, evaluate_predictor, paired_summary


class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.probes = PairedInterventions()
        self.beta = np.array([1., 0., 2.])
        self.x = np.array([[1., 0., 0.], [1., 0., 0.5]])
        self.add(0, self.x)
        # Editing a zero-coefficient motif changes the third feature.
        self.add(1, np.array([[0., 1., .5], [0., 1., 1.]]))

    def add(self, k, x):
        self.probes.add(k, x, np.zeros_like(x), x, self.beta)

    def score(self, weights):
        return evaluate_predictor(lambda x: x @ weights, self.probes, [0], [1],
                                  self.x, self.x @ self.beta, 0.)

    def test_perfect_with_collateral_effects(self):
        m = self.score(self.beta)
        self.assertEqual(m.rare_rec_frac, 1.)
        self.assertEqual(m.relative_errors, (0.,))
        self.assertEqual(m.null_error_rms, 0.)
        self.assertEqual(m.null_rms, 1.5)
        self.assertEqual(m.legacy_rare_rec_frac, 0.)
        self.assertEqual(paired_summary([m.paired_fields()])["null_error_rms"], 0.)

    def test_omission(self):
        m = self.score([0., 0., 2.])
        self.assertEqual(m.rare_rec_frac, 0.)
        self.assertEqual(m.relative_errors, (1.,))

    def test_cancelling_errors(self):
        self.add(1, np.zeros_like(self.x))
        m = self.score([2., 0., -2.])
        self.assertEqual(m.rare_mean_ratio, 1.)
        self.assertEqual(m.legacy_rare_rec_frac, 1.)
        self.assertEqual(m.rare_rec_frac, 0.)

    def test_boundary_and_control_error(self):
        m = self.score([.5, 1., 2.])
        self.assertEqual(m.rare_rec_frac, 1.)
        self.assertEqual(m.null_error_rms, 1.)
        self.assertEqual(self.score([.499, 0., 2.]).rare_rec_frac, 0.)

    def test_zero_mean_effect(self):
        self.add(0, np.array([[1., 0., 0.], [-1., 0., 0.]]))
        self.assertEqual(self.score(self.beta).rare_rec_frac, 1.)

    def test_unexcited_target(self):
        self.add(0, np.zeros_like(self.x))
        with self.assertRaisesRegex(ValueError, "Uninformative"):
            self.score(self.beta)

    def test_bad_predictions(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            self.score([np.nan, 0., 2.])


if __name__ == "__main__":
    unittest.main()
