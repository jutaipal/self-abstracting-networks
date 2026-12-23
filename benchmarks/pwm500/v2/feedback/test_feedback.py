"""Correctness, selectivity, null-invariance, and exact mid-epoch resume tests.

Run: python3 test_feedback.py /path/to/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt
"""
from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent
PWM500_DIR = V2_DIR.parent
for d in (str(HERE), str(V2_DIR), str(PWM500_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from data import C, M, W  # noqa: E402
from power import PowerPanel  # noqa: E402
import trainer as tr_mod  # noqa: E402

from feedback_op import (  # noqa: E402
    DetectorGradientFeedback,
    FeedbackConfig,
    reverse_complement_permutation,
)
from runner import ARM_ORDER, stage_plan  # noqa: E402


def _make_orthogonal_directions(k: int, dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn((dim, k), generator=g, dtype=torch.float64)
    # Zero-center each base column (4 x 16) so directions remain orthogonal after Net.encode centering.
    a = a.reshape(4, dim // 4, k)
    a = a - a.mean(dim=0, keepdim=True)
    a = a.reshape(dim, k)
    q, _ = torch.linalg.qr(a)
    return q.T  # (k, dim)


def test_algebraic_and_reversibility() -> None:
    """Verify symmetry, PSD bounds, strand symmetry, exact matrix inversion, and temporal decay."""
    for dtype, tol in ((torch.float64, 1e-11), (torch.float32, 1e-5)):
        for mode in ('direct', 'memory', 'combined'):
            cfg = FeedbackConfig(mode=mode, lam=0.75, rho=0.80, beta=0.50, tau_p=0.5)
            fb = DetectorGradientFeedback(num_detectors=16, channels=4, width=16, cfg=cfg, dtype=dtype)
            rc = reverse_complement_permutation(4, 16, dtype=dtype)
            assert torch.allclose(rc @ rc.T, torch.eye(64, dtype=dtype), atol=1e-6)
            assert torch.allclose(rc @ rc, torch.eye(64, dtype=dtype), atol=1e-6)

            # Construct synthetic confirmed data so P_t and M_t are nontrivial.
            gen = torch.Generator().manual_seed(101)
            dirs = _make_orthogonal_directions(4, 64, seed=11).to(dtype)
            conv_w = torch.randn((16, 4, 16), generator=gen, dtype=dtype) * 0.1
            conv_w[0] = dirs[0].reshape(4, 16)
            conv_w[1] = dirs[1].reshape(4, 16)
            head_w = torch.zeros((8, 16), dtype=dtype)
            head_w[:, 0] = 3.0
            head_w[:, 1] = 2.0

            z1 = torch.randn((256, 16), generator=gen, dtype=dtype)
            z2 = torch.randn((256, 16), generator=gen, dtype=dtype)
            y1 = z1[:, 0:1] * 3.0 + z1[:, 1:2] * 2.0 + 0.3 * torch.randn((256, 8), generator=gen, dtype=dtype)
            y2 = z2[:, 0:1] * 3.0 + z2[:, 1:2] * 2.0 + 0.3 * torch.randn((256, 8), generator=gen, dtype=dtype)

            stat = fb.update_from_partitions(conv_w, head_w, z1, y1, z2, y2, active=True)
            assert stat['q_trace'] > 0.1, f'Expected nontrivial Q_t for {mode}: {stat}'

            # Symmetry, PSD bounds, and strand-flip invariance.
            assert torch.allclose(fb.Q, fb.Q.T, atol=tol)
            eigs = torch.linalg.eigvalsh(fb.Q)
            assert float(eigs.min()) >= -tol and float(eigs.max()) < 1.0
            assert torch.allclose(rc @ fb.Q @ rc.T, fb.Q, atol=tol)

            # Exact matrix inversion G = invert_matrix(apply_matrix(G)).
            G = torch.randn((16, 64), generator=gen, dtype=dtype)
            G_mod = fb.apply_matrix(G)
            G_rec = fb.invert_matrix(G_mod)
            err = float((G - G_rec).abs().max())
            assert err < tol, f'Matrix inversion error {err} >= {tol} for {mode} ({dtype})'

            # Contraction and positive inner product (never flips descent direction).
            inner = float((G_mod * G).sum())
            raw_sq = float((G * G).sum())
            mod_sq = float((G_mod * G_mod).sum())
            assert inner >= (1.0 - cfg.lam - 1e-5) * raw_sq
            assert mod_sq <= raw_sq + 1e-4

            # Exact reduction to G (I - lam Q) when alpha is uniform.
            saved_alpha = fb.alpha.clone()
            fb.alpha.fill_(cfg.lam)
            G_uniform = fb.apply_matrix(G)
            expected = G @ (torch.eye(64, dtype=dtype) - cfg.lam * fb.Q)
            assert torch.allclose(G_uniform, expected, atol=tol)
            fb.alpha.copy_(saved_alpha)

            # Orthogonal direction is untouched (G_perp Q == 0 => G'_perp == G_perp).
            null_vec = fb.Q_eigvecs[:, 0]
            if float(fb.Q_eigvals[0]) < 1e-6:
                G_orth = null_vec[None, :].repeat(16, 1)
                assert torch.allclose(fb.apply_matrix(G_orth), G_orth, atol=tol)

            # Temporal reversibility: removing confirmation zeroes P_t and decays M_t by rho.
            m_before = fb.M_mem.clone()
            y1_null = torch.randn((256, 8), generator=gen, dtype=dtype)
            y2_null = torch.randn((256, 8), generator=gen, dtype=dtype)
            fb.update_from_partitions(conv_w, head_w, z1, y1_null, z2, y2_null, active=True)
            assert float(torch.trace(fb.P)) < 1e-4
            assert torch.allclose(fb.M_mem, cfg.rho * m_before, atol=1e-3)

    print('PASS algebraic properties, strand symmetry, boundedness, exact matrix inversion, and temporal decay')


def test_selectivity_and_residual_protection() -> None:
    """Verify redundant copycats are suppressed while rare strong and nested specialisations are protected."""
    cfg = FeedbackConfig(mode='direct', lam=0.80, rho=0.80, tau_p=0.25, tau_exp=3.5, tau_res=2.5)
    fb = DetectorGradientFeedback(num_detectors=20, channels=4, width=16, cfg=cfg, dtype=torch.float64)
    gen = torch.Generator().manual_seed(202)
    dirs = _make_orthogonal_directions(4, 64, seed=22)  # u0, u1, u2, u3 mutually orthogonal

    conv_w = torch.randn((20, 4, 16), generator=gen, dtype=torch.float64) * 0.05
    u0, u2, u3 = dirs[0], dirs[1], dirs[2]
    # Detector 0: dominant common mechanism (u0).
    conv_w[0] = u0.reshape(4, 16)
    # Detector 1: redundant copycat of Detector 0 (u0).
    conv_w[1] = u0.reshape(4, 16)
    # Detector 2: orthogonal rare strong mechanism (u2).
    conv_w[2] = u2.reshape(4, 16)
    # Detector 3: nested specialisation (shares 60% u0 + 80% u3 flanking component).
    nested_dir = 0.6 * u0 + 0.8 * u3
    conv_w[3] = nested_dir.reshape(4, 16)
    # Detector 4: high-frequency unconfirmed noise along distinct direction dirs[3].
    conv_w[4] = dirs[3].reshape(4, 16)

    head_w = torch.zeros((8, 20), dtype=torch.float64)
    head_w[:, 0] = 5.0    # Dominant already-established readout
    head_w[:, 4] = 2.0    # Even with nonzero head weight, unconfirmed noise must not enter P_t

    n_part = 512
    def sample_part(seed_offset: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(300 + seed_offset)
        z = torch.randn((n_part, 20), generator=g, dtype=torch.float64)
        # Detector 1 is a near-exact redundant copy of Detector 0.
        z[:, 1] = 0.99 * z[:, 0] + 0.05 * torch.randn(n_part, generator=g, dtype=torch.float64)
        # Detector 3 (nested specialisation) shares signal with Detector 0 PLUS unique component.
        unique_nested = torch.randn(n_part, generator=g, dtype=torch.float64)
        z[:, 3] = 0.6 * z[:, 0] + 0.8 * unique_nested
        # Detector 4 has 10x higher activation SD (high frequency/energy) but zero target link.
        z[:, 4] = 10.0 * torch.randn(n_part, generator=g, dtype=torch.float64)

        y = torch.zeros((n_part, 8), dtype=torch.float64)
        y += z[:, 0:1] * 8.0                             # Dominant common signal (all 8 contexts)
        y[:, 0] += z[:, 2] * 3.0                         # Orthogonal rare strong private signal
        y[:, 1] += unique_nested * 3.0                   # Nested specialisation independent residual
        y += 0.5 * torch.randn((n_part, 8), generator=g, dtype=torch.float64)
        return z, y

    z1, y1 = sample_part(1)
    z2, y2 = sample_part(2)
    fb.update_from_partitions(conv_w, head_w, z1, y1, z2, y2, active=True)

    # 1. Dominant detector 0 enters P_t; high-frequency noise detector 4 does NOT.
    assert float(fb.evidence[0]) > 0.9
    assert float(fb.evidence[4]) == 0.0
    dom_proj = float(u0 @ fb.Q @ u0)
    noise_proj = float(dirs[3] @ fb.Q @ dirs[3])
    assert dom_proj > 0.5, f'Dominant direction not represented in Q: {dom_proj}'
    assert noise_proj < 0.05, f'Unconfirmed high-variance noise leaked into Q: {noise_proj}'

    # Reverse-complement of dominant motif is also suppressed.
    rc = reverse_complement_permutation(4, 16, dtype=torch.float64)
    u0_rc = rc @ u0
    assert float(u0_rc @ fb.Q @ u0_rc) > 0.5

    # 2. Redundant copycat (det 1) has near-zero protection => strong suppression along u0.
    assert float(fb.protection[1]) < 0.05
    assert float(fb.alpha[1]) > 0.70

    # 3. Orthogonal rare strong (det 2) AND nested specialisation (det 3) are strongly protected!
    assert float(fb.protection[2]) > 0.85, f'Rare strong not protected: {fb.protection[2]}'
    assert float(fb.protection[3]) > 0.85, f'Nested specialisation not protected: {fb.protection[3]}'
    assert float(fb.alpha[2]) < 0.15
    assert float(fb.alpha[3]) < 0.15

    # Check actual gradient preservation on u0 probe gradient across detectors 1, 2, 3.
    G = torch.zeros((20, 64), dtype=torch.float64)
    G[1] = u0            # Copycat trying to learn u0 again -> suppressed
    G[2] = u2            # Rare strong along u2 -> untouched
    G[3] = u0            # Nested specialisation needing shared u0 core -> protected!
    G_mod = fb.apply_matrix(G)

    copy_ratio = float(G_mod[1].norm() / G[1].norm())
    rare_ratio = float(G_mod[2].norm() / G[2].norm())
    nested_ratio = float(G_mod[3].norm() / G[3].norm())
    assert copy_ratio < 0.65, f'Copycat gradient not suppressed enough: {copy_ratio}'
    assert rare_ratio > 0.99, f'Orthogonal rare gradient distorted: {rare_ratio}'
    assert nested_ratio > 0.90, f'Nested specialisation shared core not protected: {nested_ratio}'

    print(
        f'PASS selectivity: copycat_ratio={copy_ratio:.3f}, rare_ratio={rare_ratio:.3f}, '
        f'nested_ratio={nested_ratio:.3f}, noise_proj={noise_proj:.4f}'
    )


def test_permuted_null_invariance() -> None:
    """Under permuted labels across all 628 detectors, Q_t must remain near zero."""
    cfg = FeedbackConfig(mode='direct', lam=0.75, rho=0.80)
    fb = DetectorGradientFeedback(num_detectors=M, channels=4, width=W, cfg=cfg, dtype=torch.float32)
    gen = torch.Generator().manual_seed(404)
    conv_w = torch.randn((M, 4, W), generator=gen)
    head_w = torch.randn((C, M), generator=gen) * 0.1
    z1 = torch.randn((256, M), generator=gen)
    z2 = torch.randn((256, M), generator=gen)
    y1 = torch.randn((256, C), generator=gen)
    y2 = torch.randn((256, C), generator=gen)
    stat = fb.update_from_partitions(conv_w, head_w, z1, y1, z2, y2, active=True)
    assert stat['confirmed_count'] <= 2, f'Too many false confirmations under null: {stat}'
    assert stat['q_trace'] < 0.1, f'Null Q_t trace too high: {stat}'
    print(f'PASS permuted null invariance: confirmed={stat["confirmed_count"]}, q_trace={stat["q_trace"]:.4f}')


def test_pwm500_v2_and_exact_resume(jaspar_path: Path) -> None:
    """Verify full grid count (192 fits) and bit-for-bit exact resume mid-run with active feedback."""
    cfg_full, sizes_full, seeds_full = stage_plan('full')
    assert sizes_full == [4096, 16384]
    assert len(seeds_full) == 8
    assert len(ARM_ORDER) == 6
    assert len(sizes_full) * len(seeds_full) * 2 * len(ARM_ORDER) == 192

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panel = PowerPanel(jaspar_path, 67001, 'independent')
    x, _, y = panel.sample(64, 1, 'base')
    v, _, vy = panel.sample(16, 2, 'base')
    cut = 32
    mu = y[:cut].mean(0)
    sd = np.clip(y[:cut].std(0), 1e-4, None)
    cfg = dict(batch=8, epochs=2)
    # Lower tau_exp slightly only in this tiny n=32 resume check so Q_t is non-zero at epoch 1->2
    # and the resume test exercises nontrivial feedback state serialization (M_mem, P, Q, alpha).
    fb_cfg = FeedbackConfig(mode='combined', lam=0.75, rho=0.80, beta=0.50, tau_exp=0.5, tau_res=0.5, warmup_epochs=1)
    device = torch.device('cpu')

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        ref_dir = root / 'ref'
        ref_dir.mkdir()
        ref_snaps = {}

        def observe_ref(model, b, ep):
            ref_snaps[ep] = (model.conv.weight.detach().clone(), b.detach().clone())

        info_ref, trace_ref = tr_mod.train_with_feedback(
            ref_dir, cfg, x[:cut], (y[:cut] - mu) / sd, v, (vy - mu) / sd,
            67001, fb_cfg, device, observe_ref,
        )
        assert trace_ref[0]['q_trace'] > 0.0, 'Expected active Q_t in resume test'
        assert trace_ref[1]['mean_suppressed_frac'] > 0.0, 'Expected active suppression on epoch 2'

        # Interrupt right after epoch 1 checkpoint is saved, then resume.
        int_dir = root / 'interrupted'
        int_dir.mkdir()
        int_snaps = {}

        def observe_int(model, b, ep):
            int_snaps[ep] = (model.conv.weight.detach().clone(), b.detach().clone())

        orig_atomic = tr_mod.atomic

        class SyntheticStop(Exception):
            pass

        def stop_on_checkpoint(path, writer):
            orig_atomic(path, writer)
            if path.name == 'checkpoint.pt':
                raise SyntheticStop

        tr_mod.atomic = stop_on_checkpoint
        try:
            tr_mod.train_with_feedback(
                int_dir, cfg, x[:cut], (y[:cut] - mu) / sd, v, (vy - mu) / sd,
                67001, fb_cfg, device, observe_int,
            )
        except SyntheticStop:
            pass
        else:
            raise AssertionError('Expected SyntheticStop after epoch 1 checkpoint')
        finally:
            tr_mod.atomic = orig_atomic

        info_res, trace_res = tr_mod.train_with_feedback(
            int_dir, cfg, x[:cut], (y[:cut] - mu) / sd, v, (vy - mu) / sd,
            67001, fb_cfg, device, observe_int,
        )

        # Bit-for-bit equality of weights, effective heads, history, and feedback traces.
        for ep in (1, 2):
            assert torch.equal(ref_snaps[ep][0], int_snaps[ep][0]), f'conv weight mismatch at epoch {ep}'
            assert torch.equal(ref_snaps[ep][1], int_snaps[ep][1]), f'head weight mismatch at epoch {ep}'
        assert info_ref['history'] == info_res['history']
        assert trace_ref == trace_res

    print('PASS PWM500 v2 integration, 192-fit grid check, and exact bit-for-bit mid-epoch resume')


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python3 test_feedback.py /path/to/jaspar_pfms.txt')
    test_algebraic_and_reversibility()
    test_selectivity_and_residual_protection()
    test_permuted_null_invariance()
    test_pwm500_v2_and_exact_resume(Path(sys.argv[1]))
    print('ALL FEEDBACK CORRECTNESS TESTS PASSED')


if __name__ == '__main__':
    main()
