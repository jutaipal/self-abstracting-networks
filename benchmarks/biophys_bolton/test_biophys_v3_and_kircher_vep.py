"""Unit tests for BiophysStatMechAdapter v3 (160-TF Tier 1-4 + 1KX5 + .admc2) and Practice #5 Kircher SNV VEP."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from biophys_adapter import BiophysStatMechAdapter, HumanDDGPWMPrior  # noqa: E402
from fiberseq_ddg_160tf_admc2_gpu_game import FiberSeqDDG160TFADMC2Net  # noqa: E402
from fiberseq_statmech_bolton_game import rc_m6a_logits, rc_x6  # noqa: E402
from human_160tf_admc2_mpra_vep_gpu_game import (  # noqa: E402
    HumanStatMechV3Net,
    score_snv_delta_metrics,
)
from human_lentimpra_bolton_game import rc_seq_tensor  # noqa: E402


class TestBiophysV3AndKircherVEP(unittest.TestCase):
    def test_160tf_prior_rc_invariance_and_admc2_coverage(self):
        prior = HumanDDGPWMPrior(max_tfs=256, atlas_version="v03_160tf", use_admc2_dinuc=True)
        self.assertEqual(prior.n_tfs, 160)
        self.assertGreaterEqual(prior.n_admc2_tfs, 4)
        for tf in ("GATA1", "TAL1", "CTCF", "ZNF713", "ZSCAN9", "MAX", "SPI1"):
            self.assertIn(tf, prior.tf_names)

        torch.manual_seed(0)
        x = torch.zeros(2, 4, 200)
        idx = torch.randint(0, 4, (2, 200))
        x.scatter_(1, idx.unsqueeze(1), 1.0)
        x_rc = torch.flip(x, dims=[1, 2])
        ddg_f = prior(x)
        ddg_r = torch.flip(prior(x_rc), dims=[2])
        self.assertLess(float((ddg_f - ddg_r).abs().max().item()), 1e-5)

    def test_adapter_v3_zero_init_and_conservation(self):
        torch.manual_seed(1)
        L = 220
        x_dna = torch.zeros(2, 4, L)
        x_dna.scatter_(1, torch.randint(0, 4, (2, L)).unsqueeze(1), 1.0)
        x_in = torch.cat([x_dna, torch.randn(2, 2, L)], dim=1)
        ad = BiophysStatMechAdapter(
            aux_channels=2,
            n_species=8,
            footprint=10,
            hidden_dim=32,
            out_dim=2,
            trunk_dim=16,
            ctx_dim=4,
            use_3d_helical=True,
            use_human_ddg_prior=True,
            use_nuc_competition=True,
            w_nuc=147,
            atlas_version="v03_160tf",
            use_admc2_dinuc=True,
            use_admc2_stem=True,
        )
        out = ad(x_in, trunk_emb=torch.randn(2, 16, L), chromatin_ctx=torch.randn(2, 4))
        self.assertEqual(float(out["per_base_delta"].detach().abs().max().item()), 0.0)
        self.assertEqual(float(out["scalar_delta"].detach().abs().max().item()), 0.0)
        self.assertEqual(ad.n_known, 160)

    def test_fiberseq_160tf_rc_equivariance_eval(self):
        torch.manual_seed(2)
        m = FiberSeqDDG160TFADMC2Net(n_denovo=8, channels=32, n_blocks=2).eval()
        x6 = torch.zeros(2, 6, 300)
        x6[:, :4, :].scatter_(1, torch.randint(0, 4, (2, 300)).unsqueeze(1), 1.0)
        with torch.no_grad():
            lg_f, pn_f = m(x6)
            lg_r, pn_r = m(rc_x6(x6))
        self.assertLess(float((lg_f - rc_m6a_logits(lg_r)).abs().max().item()), 1e-4)
        self.assertLess(float((pn_f - torch.flip(pn_r, dims=[2])).abs().max().item()), 1e-4)

    def test_snv_metrics_flank_clutter_ordering(self):
        rng = np.random.default_rng(7)
        y_true = np.concatenate([rng.normal(0.0, 0.03, 100), np.array([-1.2, -0.9, 0.8, 1.1, -0.7, 0.9])])
        pvals = np.concatenate([np.full(100, 0.6), np.full(6, 1e-6)])
        dy_clean = y_true + rng.normal(0.0, 0.02, len(y_true))
        dy_clutter = y_true + rng.normal(0.0, 0.4, len(y_true))
        m_clean = score_snv_delta_metrics(y_true, pvals, dy_clean)
        m_clutter = score_snv_delta_metrics(y_true, pvals, dy_clutter)
        self.assertLess(m_clean["flank_clutter_ratio"], m_clutter["flank_clutter_ratio"])
        self.assertEqual(m_clean["high_sign_acc"], 1.0)


if __name__ == "__main__":
    unittest.main()
