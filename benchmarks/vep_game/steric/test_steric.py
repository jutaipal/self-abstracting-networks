"""Automated tests for 3D B-DNA steric geometry, competitive occupancy, CLT metrics, and GAME equivalence."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
BUILDERS_DIR = VEP_DIR / 'builders'
for d in (str(HERE), str(VEP_DIR), str(BUILDERS_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_pfmc2_3d_vep import build_pfmc2_3d_vep  # noqa: E402
from evaluator import verify_native_game_equivalence  # noqa: E402
from models_overlap import MotifOccupancyNet, SanMatrixNet, ShortKmerCNN, seqs_to_onehot  # noqa: E402
from pfmc2_geometry import (  # noqa: E402
    build_1d_clash_kernel,
    build_3d_clash_kernel,
    build_differentiable_3d_clash_kernel,
    competitive_occupancy_torch,
    global_com_xyz,
    load_tfin3d_clean_atlas,
)
from schema import load_bundle, verify_bundle_integrity  # noqa: E402


class TestStericGeometryAndVep(unittest.TestCase):
    def test_dyad_symmetry_reverse_strand(self):
        """A protein centered on the B-DNA dyad (phi_rel=90 deg) must stay invariant under strand flip."""
        w = 11
        pos = 6.0  # exact center
        # At center base (5 steps from base 1), twist = 5 * 360/10.5 deg; major-groove dyad is +90 deg relative to center.
        twist_center = 5.0 * (360.0 / 10.5)
        phi_fwd = (twist_center + 90.0) % 360.0
        xyz_f = global_com_xyz(10.0, 0, w, pos, phi_fwd, 12.0)
        xyz_r = global_com_xyz(10.0, 1, w, pos, phi_fwd, 12.0)
        np.testing.assert_allclose(xyz_f, xyz_r, atol=1e-6)

    def test_clique_and_chain_competitive_occupancy(self):
        C_cliq = torch.ones((3, 3, 1))
        C_cliq.diagonal().zero_()
        E = torch.tensor([[[3.0], [1.5], [0.5]]])
        p = competitive_occupancy_torch(E, C_cliq, n_iters=6).squeeze()
        a = torch.exp(E.squeeze())
        p_exact = a / (1.0 + a.sum())
        self.assertLess(float((p - p_exact).abs().max().item()), 1e-5)

        C_chain = torch.zeros((1, 1, 5))
        C_chain[0, 0, [0, 1, 3, 4]] = 1.0
        E_chain = torch.full((1, 1, 15), -10.0)
        E_chain[0, 0, 5] = 6.0
        E_chain[0, 0, 7] = 1.0
        E_chain[0, 0, 9] = 4.0
        p_chain = competitive_occupancy_torch(E_chain, C_chain, n_iters=8).squeeze()
        self.assertGreater(float(p_chain[5]), 0.95)
        self.assertLess(float(p_chain[7]), 0.05)
        self.assertGreater(float(p_chain[9]), 0.90)

    def test_numpy_vs_torch_3d_kernel_equivalence(self):
        motifs, _ = load_tfin3d_clean_atlas()
        sub = [m for m in motifs if m.width == 12][:4]
        C_np, _ = build_3d_clash_kernel(sub, max_dp=8, radius_scale=0.85, soft_temp_A=2.0, use_groove_hb=False)
        C_th = build_differentiable_3d_clash_kernel(
            torch.tensor([m.pfm_position for m in sub], dtype=torch.float32),
            torch.tensor([math.radians(m.phi_deg) for m in sub], dtype=torch.float32),
            torch.tensor([m.r_A for m in sub], dtype=torch.float32),
            torch.tensor([0.85 * m.radius_A for m in sub], dtype=torch.float32),
            width=12, max_dp=8, soft_temp_A=2.0,
        ).numpy()
        C_th = np.where(C_th < 0.02, 0.0, C_th)
        self.assertLess(float(np.abs(C_np - C_th).max()), 1e-5)

    def test_models_forward_and_native_game_equivalence(self):
        with TemporaryDirectory() as td:
            bdir = Path(td) / 'mini_pfmc2'
            build_pfmc2_3d_vep(bdir, n_train=64, n_val=32, n_test=32, n_redraw_loci=16,
                               n_train_snv_loci=8, n_test_snv_loci=16)
            bundle = load_bundle(bdir)
            info = verify_bundle_integrity(bundle)
            self.assertGreater(info['neutral_variants_checked'], 0)

            anchor = seqs_to_onehot([r['sequence'] for r in bundle.sequences[:16]])
            for model in (
                ShortKmerCNN(bundle.output_dim, channels=16, kernel_size=5),
                MotifOccupancyNet(bundle.output_dim, n_motifs=8, width=14, mode='unconstrained'),
                MotifOccupancyNet(bundle.output_dim, n_motifs=8, width=14, mode='1d_steric'),
                MotifOccupancyNet(bundle.output_dim, n_motifs=8, width=14, mode='3d_learned'),
                SanMatrixNet(bundle.output_dim, anchor=anchor, n_motifs=8, width=14, use_3d_steric=True),
            ):
                model.eval()
                y = model(anchor)
                self.assertEqual(tuple(y.shape), (16, bundle.output_dim))
                diag = model.overlap_diagnostics(anchor)
                self.assertEqual(tuple(diag['per_pos_multiplicity'].shape), (16, 160))

            m3d = MotifOccupancyNet(bundle.output_dim, n_motifs=8, width=14, mode='3d_learned').eval()
            eq = verify_native_game_equivalence(
                bdir, lambda seqs: m3d(seqs_to_onehot(seqs)).detach().numpy().astype(np.float64)
            )
            self.assertLess(eq['max_pred_diff'], 1e-6)
            self.assertLess(eq['max_metric_diff'], 1e-6)
            sc = eq['scores']
            self.assertTrue(sc['clt_cancellation']['available'])
            self.assertIn('flank_clash', sc['var_feature']['neutral_clutter']['by_stratum'])
            self.assertIn('distant', sc['var_feature']['neutral_clutter']['by_stratum'])

    def test_admc2_dinuc_and_probound_ns(self):
        """Verify exact RC invariance, zero-dinuc equivalence, and gradient flow for ADMC2 + ProBound NS."""
        torch.manual_seed(7)
        seqs = [
            'ACGTACGTACGTACGTTTGCAATCGATCGATCGATCGGATCCAAATTTCCCGGGAAATTT',
            'GCTAGCTAGCTAGCTAACGTTTGCAACTGACTGACTGACTGGCCAATTGGCCAATTGGCC',
            'TTTTAAAACCCCGGGGACGTACGTACGTACGTACGTACGTTGCATGCATGCATGCATGCA',
        ]
        x = seqs_to_onehot(seqs)
        x_rc = x.flip((1, 2))

        from models_overlap import MultiScaleMotifOccupancyNet

        m_base = MotifOccupancyNet(out_dim=3, n_motifs=6, width=10, mode='3d_learned').eval()
        m_admc2 = MotifOccupancyNet(
            out_dim=3, n_motifs=6, width=10, mode='3d_learned',
            use_admc2_dinuc=True, dinuc_sparse=True, use_probound_ns=False,
        ).eval()
        # Copy shared weights and zero dinuc_weight -> exact equivalence with mono baseline
        with torch.no_grad():
            for name, p in m_base.named_parameters():
                dict(m_admc2.named_parameters())[name].copy_(p)
            m_admc2.dinuc_weight.zero_()
        self.assertLess(float((m_base(x) - m_admc2(x)).abs().max().item()), 1e-6)

        # Non-zero random dinuc weights + ProBound NS must remain strictly RC-invariant
        m_full = MotifOccupancyNet(
            out_dim=3, n_motifs=6, width=10, mode='3d_learned',
            use_admc2_dinuc=True, dinuc_sparse=True, use_probound_ns=True,
        )
        with torch.no_grad():
            m_full.dinuc_weight.normal_(0.0, 0.5)
            m_full.dinuc_gate_logits.normal_(0.0, 1.0)
        m_full.eval()
        y_f = m_full(x)
        y_r = m_full(x_rc)
        self.assertLess(float((y_f - y_r).abs().max().item()), 1e-5)

        # Gradient flow through dinuc_weight, dinuc_gate_logits, log_alpha_ns, and regularization_loss
        m_full.train()
        loss = (m_full(x) ** 2).mean() + m_full.regularization_loss()
        loss.backward()
        self.assertIsNotNone(m_full.dinuc_weight.grad)
        self.assertGreater(float(m_full.dinuc_weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(m_full.dinuc_gate_logits.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(m_full.log_alpha_ns.grad.abs().sum().item()), 0.0)

        # MultiScaleMotifOccupancyNet RC invariance
        ms = MultiScaleMotifOccupancyNet(
            out_dim=3, widths=(7, 11), motifs_per_scale=(4, 4), mode='3d_learned',
            use_admc2_dinuc=True, dinuc_sparse=True, use_probound_ns=True,
        ).eval()
        self.assertLess(float((ms(x) - ms(x_rc)).abs().max().item()), 1e-5)

        # 2nd local steric-syntax layer RC invariance
        syn = MotifOccupancyNet(
            out_dim=3, n_motifs=6, width=10, mode='3d_learned',
            use_steric_syntax=True, syntax_channels=8, syntax_kernel=7,
        )
        with torch.no_grad():
            syn.syntax_head.weight.normal_(0.0, 0.3)
        syn.eval()
        self.assertLess(float((syn(x) - syn(x_rc)).abs().max().item()), 1e-5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
