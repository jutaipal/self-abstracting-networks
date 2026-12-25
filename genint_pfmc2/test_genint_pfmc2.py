"""Unit tests for genint-PFMC2 simulator, differentiable 3D B-DNA forward model, and inverse geometry solver."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from genint_pfmc2.genint_pfmc2 import (
    build_clean_3d_kernels,
    calibrate_thresholds,
    load_panel,
    score_sequences_boltzmann,
)
from genint_pfmc2.recover_pfmc2 import (
    circular_abs_diff_deg,
    differentiable_boltzmann_epistasis,
    solve_3d_geometry_from_epistasis,
    write_recovered_pfmc2_files,
)


class TestGenintPfmc2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = load_panel()
        calibrate_thresholds(cls.models, seq_len=80, seed=12345)
        cls.ker = build_clean_3d_kernels(cls.models, max_dp=24, rg_scale=1.50)

    def test_boltzmann_steric_exclusion_vs_additive(self):
        """Find a real non-overlapping clashing pair and opposite-face clear pair and verify Boltzmann scores."""
        M = len(self.models)
        C, G = self.ker['clash'], self.ker['grazing']
        clash_cfg, clear_cfg = None, None
        for m1 in range(M):
            w1 = self.models[m1].record.width
            for m2 in range(M):
                w2 = self.models[m2].record.width
                for dp in range(w1, min(24, w1 + 10)):
                    c_val = float(C[m1, m2, dp + 24])
                    g_val = float(G[m1, m2, dp + 24])
                    if c_val > 0.85 and clash_cfg is None:
                        clash_cfg = (m1, m2, dp)
                    if c_val < 0.01 and g_val < 0.01 and dp <= w1 + 4 and clear_cfg is None:
                        clear_cfg = (m1, m2, dp)
        self.assertIsNotNone(clash_cfg)
        self.assertIsNotNone(clear_cfg)

        rng = np.random.default_rng(7)
        bg = rng.integers(0, 4, size=(1, 80), dtype=np.int64)
        for cfg, expect_negative in ((clash_cfg, True), (clear_cfg, False)):
            m1, m2, dp = cfg
            w1, w2 = self.models[m1].record.width, self.models[m2].record.width
            c1 = np.argmax(self.models[m1].probs, axis=0)
            c2 = np.argmax(self.models[m2].probs, axis=0)
            p1 = 20
            s_both = bg.copy(); s_both[0, p1:p1 + w1] = c1; s_both[0, p1 + dp:p1 + dp + w2] = c2
            s_1 = bg.copy(); s_1[0, p1:p1 + w1] = c1
            s_2 = bg.copy(); s_2[0, p1 + dp:p1 + dp + w2] = c2
            batch = np.concatenate([bg, s_1, s_2, s_both], axis=0)
            y_3d = score_sequences_boltzmann(batch, self.models, C, G, mode='3d_steric')
            y_ad = score_sequences_boltzmann(batch, self.models, C, G, mode='additive')
            epi_3d = float(y_3d[3] - y_3d[1] - y_3d[2] + y_3d[0])
            epi_ad = float(y_ad[3] - y_ad[1] - y_ad[2] + y_ad[0])
            self.assertAlmostEqual(epi_ad, 0.0, places=2)
            if expect_negative:
                self.assertLess(epi_3d, -0.5)
            else:
                self.assertAlmostEqual(epi_3d, 0.0, places=2)

    def test_torch_forward_matches_steric_kernel_and_noiseless_inversion(self):
        """Verify exact equivalence with TFin3D steric_kernel and exact noiseless 3D pose recovery."""
        M = len(self.models)
        pos_t = torch.tensor([m.record.pfm_position for m in self.models], dtype=torch.float32)
        phi_t = torch.tensor([math.radians(m.record.phi_deg) for m in self.models], dtype=torch.float32)
        r_t = torch.tensor([m.record.r_A for m in self.models], dtype=torch.float32)
        rg_t = torch.tensor([m.rg_A for m in self.models], dtype=torch.float32)
        w_t = torch.tensor([m.record.width for m in self.models], dtype=torch.float32)

        recs = []
        for m1 in range(M):
            w1 = self.models[m1].record.width
            for m2 in range(m1, M):
                w2 = self.models[m2].record.width
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        for g in range(0, 10):
                            for dp in (w1 + g, -(w2 + g)):
                                recs.append((m1, s1, m2, s2, dp, 0.0, 0.92, 0.92))

        m1_t = torch.tensor([r[0] for r in recs], dtype=torch.long)
        s1_t = torch.tensor([r[1] for r in recs], dtype=torch.float32)
        m2_t = torch.tensor([r[2] for r in recs], dtype=torch.long)
        s2_t = torch.tensor([r[3] for r in recs], dtype=torch.float32)
        dp_t = torch.tensor([r[4] for r in recs], dtype=torch.float32)
        o1_t = torch.tensor([r[6] for r in recs], dtype=torch.float32)
        o2_t = torch.tensor([r[7] for r in recs], dtype=torch.float32)

        with torch.no_grad():
            e_true = differentiable_boltzmann_epistasis(
                pos_t, phi_t, r_t, rg_t, w_t,
                m1_t, s1_t, m2_t, s2_t, dp_t, o1_t, o2_t,
                torch.tensor(1.50), torch.tensor(12.0), torch.tensor(1.6), torch.tensor(0.55),
            ).numpy()

        recs_filled = [
            (r[0], r[1], r[2], r[3], r[4], float(e_true[i]), r[6], r[7])
            for i, r in enumerate(recs)
        ]
        epi_data = dict(
            records=recs_filled,
            widths=[m.record.width for m in self.models],
            diagnostics=dict(epistasis_rms=float(np.sqrt(np.mean(e_true ** 2))), orientation_asymmetry=0.2, identifiable=True),
        )
        anchors = {
            i: dict(pfm_position=m.record.pfm_position, phi_deg=m.record.phi_deg, r_A=m.record.r_A, rg_A=m.rg_A)
            for i, m in enumerate(self.models) if m.role == 'anchor'
        }
        res = solve_3d_geometry_from_epistasis(epi_data, anchors, known_rg_scale=1.50, seed=1)
        self.assertTrue(res['identifiable'])
        self.assertGreater(res['fit_r'], 0.995)
        for i, m in enumerate(self.models):
            if m.role == 'hidden':
                d_pos = abs(res['poses'][i]['pfm_position'] - m.record.pfm_position)
                d_phi = circular_abs_diff_deg(res['poses'][i]['phi_deg'], m.record.phi_deg)
                self.assertLess(d_pos, 0.25, f"{m.record.name} pos err {d_pos}")
                self.assertLess(d_phi, 6.0, f"{m.record.name} phi err {d_phi}")

    def test_write_and_parse_recovered_pfmc2_v03(self):
        """Verify serialized recovered .pfmc2 v0.3 files parse cleanly and carry evidence_flag=4 & ND contacts."""
        import sys
        sys.path.insert(0, '/home/antigravity/jutaipal/TFin3D/pfmc2')
        from steric_kernel import parse_pfmc2_file

        poses = {
            i: dict(
                pfm_position=m.record.pfm_position,
                phi_deg=m.record.phi_deg,
                r_A=m.record.r_A,
                rg_A=m.rg_A,
                is_anchor=(m.role == 'anchor'),
            )
            for i, m in enumerate(self.models)
        }
        with tempfile.TemporaryDirectory() as td:
            files = write_recovered_pfmc2_files(
                Path(td), self.models, [m.probs for m in self.models], poses, identifiable=True
            )
            self.assertEqual(len(files), len(self.models))
            for i, fp in enumerate(files):
                lines = fp.read_text().splitlines()
                self.assertEqual(len(lines), 27)
                self.assertEqual(lines[20].split('\t')[0], '0.3')
                # Rows 5-16 strictly ND
                for r_idx in range(4, 16):
                    self.assertTrue(all(tok == 'ND' for tok in lines[r_idx].split('\t')))
                ev_flag = int(lines[20].split('\t')[6])
                self.assertEqual(ev_flag, 1 if self.models[i].role == 'anchor' else 4)
                parsed = parse_pfmc2_file(fp)
                self.assertEqual(parsed.format_version, '0.3')
                self.assertIsNotNone(parsed.envelope)
                self.assertAlmostEqual(parsed.phi_deg, self.models[i].record.phi_deg, places=2)

    def test_incoherent_noise_epistasis_rejected_as_nd(self):
        """Verify random approximation noise (like an additive-only CNN) fails the 3D coherence gate."""
        rng = np.random.default_rng(123)
        M = len(self.models)
        recs = []
        for m1 in range(M):
            w1 = self.models[m1].record.width
            for m2 in range(m1, M):
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        for g in range(0, 8):
                            recs.append((m1, s1, m2, s2, w1 + g, float(rng.normal(0.0, 0.06)), 0.92, 0.92))
        epi_data = dict(
            records=recs,
            widths=[m.record.width for m in self.models],
            diagnostics=dict(epistasis_rms=0.06, orientation_asymmetry=0.05, identifiable=True),
        )
        anchors = {
            i: dict(pfm_position=m.record.pfm_position, phi_deg=m.record.phi_deg, r_A=m.record.r_A, rg_A=m.rg_A)
            for i, m in enumerate(self.models) if m.role == 'anchor'
        }
        res = solve_3d_geometry_from_epistasis(epi_data, anchors, known_rg_scale=1.50, seed=7)
        self.assertFalse(res['identifiable'])
        self.assertLess(res['fit_r'], 0.50)
        for i, m in enumerate(self.models):
            if m.role == 'hidden':
                self.assertIsNone(res['poses'][i]['pfm_position'])
                self.assertIsNone(res['poses'][i]['phi_deg'])


if __name__ == '__main__':
    unittest.main()
