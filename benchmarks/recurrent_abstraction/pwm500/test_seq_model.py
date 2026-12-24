"""Track 2 correctness, null-safety, prior-addition, and Native/GAME equivalence tests."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_BENCH = HERE.parent.parent
VEP_DIR = REPO_BENCH / "vep_game"
VEP_BUILDERS = VEP_DIR / "builders"
for p in (str(HERE), str(VEP_DIR), str(VEP_BUILDERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from panel_utils import PowerPanel, build_imperfect_partial_prior, evaluate_pwm500_predictions  # noqa: E402
from seq_model import (  # noqa: E402
    StrandTiedPWMConv,
    _seed_windows_from_cross_half_residual,
    fit_twin_hasse_seq,
    onehot_batch,
)


import os
JASPAR_DEFAULT = Path(os.environ.get("PWM500_HOME", str(Path.home() / "pwm500-runs"))) / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"


class TestTrack2SeqModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not JASPAR_DEFAULT.exists():
            raise unittest.SkipTest(f"JASPAR file not found at {JASPAR_DEFAULT}")
        cls.jaspar = JASPAR_DEFAULT
        cls.device = torch.device("cpu")
        cls.panel = PowerPanel(cls.jaspar, seed=67901, mode="independent")
        cls.prior = build_imperfect_partial_prior(cls.panel)

    def test_exact_reverse_complement_equivariance(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.integers(0, 4, size=(16, 256), dtype=np.uint8)
        x_rc = (3 - x[:, ::-1]).copy()
        enc = StrandTiedPWMConv(self.prior.filters_init[:24], self.prior.thresholds_init[:24])
        enc.eval()
        with torch.no_grad():
            z1 = enc(onehot_batch(x, self.device)).numpy()
            z2 = enc(onehot_batch(x_rc, self.device)).numpy()
        self.assertLess(float(np.max(np.abs(z1 - z2))), 1e-5)

    def test_prior_bank_stratification_and_no_overlap(self) -> None:
        sup = self.prior.supplied_active_mask
        mis = self.prior.missing_active_mask
        self.assertFalse(bool(np.any(sup & mis)))
        self.assertGreater(int(np.sum(sup & self.panel.groups["rare_strong"])), 0)
        self.assertGreater(int(np.sum(mis & self.panel.groups["rare_strong"])), 0)

    def test_permuted_labels_zero_false_power(self) -> None:
        x_tr, _, y_tr = self.panel.sample(128, 1, "base")
        y_perm = y_tr.copy()
        rng = np.random.default_rng(999)
        y_perm[:64] = y_perm[:64][rng.permutation(64)]
        y_perm[64:] = y_perm[64:][rng.permutation(64)]
        model = fit_twin_hasse_seq(
            x_tr, y_perm, seed=11, name="twin_perm", device=self.device,
            F_prior_init=self.prior.filters_init[:64],
            th_prior_init=self.prior.thresholds_init[:64],
            family_ids_init=self.prior.family_ids_init[:64],
            n_plastic=16, n_cycles=3, local_epochs=1, batch_size=32,
        )
        # Under permuted labels, executable readout should remain zeroed
        self.assertLess(float(np.max(np.abs(model.B))), 1e-4)

    def test_mid_training_prior_addition_and_deterministic_replay(self) -> None:
        x_tr, _, y_tr = self.panel.sample(128, 2, "base")
        kwargs = dict(
            seed=22, name="twin_mid", device=self.device,
            F_prior_init=self.prior.filters_init[:32],
            th_prior_init=self.prior.thresholds_init[:32],
            family_ids_init=self.prior.family_ids_init[:32],
            F_prior_late=self.prior.filters_late[:24],
            th_prior_late=self.prior.thresholds_late[:24],
            family_ids_late=self.prior.family_ids_late[:24],
            n_plastic=16, n_cycles=2, local_epochs=1, batch_size=32,
        )
        m1 = fit_twin_hasse_seq(x_tr, y_tr, **kwargs)
        m2 = fit_twin_hasse_seq(x_tr, y_tr, **kwargs)
        self.assertEqual(len(m1.filters), 32 + 16 + 24)
        self.assertLess(float(np.max(np.abs(m1.filters - m2.filters))), 1e-6)
        self.assertLess(float(np.max(np.abs(m1.B - m2.B))), 1e-6)

    def test_cross_half_window_seeder_rejects_permuted_null(self) -> None:
        x_tr, _, y_tr = self.panel.sample(128, 3, "base")
        rng = np.random.default_rng(77)
        r1 = y_tr[:64][rng.permutation(64)].astype(np.float64)
        r2 = y_tr[64:][rng.permutation(64)].astype(np.float64)
        F_new, _ = _seed_windows_from_cross_half_residual(
            x_tr[:64], r1, x_tr[64:], r2, np.zeros((0, 4, 16), dtype=np.float32),
            n_seed=6, device=self.device, seed=42, batch_size=32,
        )
        self.assertLessEqual(len(F_new), 1)

    def test_native_and_live_game_http_exact_equivalence(self) -> None:
        """Build a compact real-JASPAR PWM500-VEP bundle and verify exact Native == GAME HTTP."""
        from build_pwm500_vep import build_pwm500_vep  # noqa: E402
        from evaluator import verify_native_game_equivalence  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "pwm500_vep_smoke"
            build_pwm500_vep(
                source_jaspar=self.jaspar,
                out_dir=bundle_dir,
                seed=67902,
                power_mode="independent",
                bg_mode="independent",
                n_train=64,
                n_val=32,
                n_test=32,
                n_redraw_loci=8,
                n_train_snv_loci=8,
                n_test_snv_loci=16,
                neutral_snvs_per_locus=2,
                probe_reps=1,
            )
            x_tr, _, y_tr = self.panel.sample(64, 4, "base")
            model = fit_twin_hasse_seq(
                x_tr, y_tr, seed=33, name="twin_game_check", device=self.device,
                F_prior_init=self.prior.filters_init[:40],
                th_prior_init=self.prior.thresholds_init[:40],
                family_ids_init=self.prior.family_ids_init[:40],
                n_plastic=8, n_cycles=2, local_epochs=1, batch_size=32,
            )

            eq = verify_native_game_equivalence(
                bundle_dir,
                predict_fn=lambda seqs: model.predict_dna(seqs, batch_size=32),
                predictor_name="twin_hasse_seq",
                batch_size=32,
                atol=1e-6,
            )
            self.assertLessEqual(eq["max_pred_diff"], 1e-6)
            self.assertLessEqual(eq["max_metric_diff"], 1e-6)
            self.assertGreater(eq["unique_sequences"], 100)


if __name__ == "__main__":
    unittest.main()
