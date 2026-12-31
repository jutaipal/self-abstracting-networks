"""Tests for `san.guards.confounder` and opt-in `san.asa.DeepLIFTResidualProposer`."""
from __future__ import annotations

import subprocess
import sys
import numpy as np
import pytest


def test_confounder_guard_is_zero_torch_and_in_provenance():
    code = (
        "import sys, san, san.guards, san.asa; "
        "from san.guards import audit_channel_attributions, mask_confounder_channels, bounded_motif_density_bound; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "print('ZERO_TORCH_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "ZERO_TORCH_OK" in out

    from san.guards import THEORY_PROVENANCE
    for name in ("ConfounderAuditResult", "audit_channel_attributions", "mask_confounder_channels", "bounded_motif_density_bound"):
        assert name in THEORY_PROVENANCE


def test_confounder_guard_math_and_masking():
    from san.guards import (
        audit_channel_attributions,
        bounded_motif_density_bound,
        mask_confounder_channels,
    )

    phi = np.zeros((4, 5, 20), dtype=np.float64)
    phi[:, 0, :] = 0.2   # causal channel (distributed)
    phi[:, 4, 3] = 10.0  # strong localized confounder spike on ch 4
    aud = audit_channel_attributions(phi, confounder_channels=(4,))
    assert aud.confounder_warning is True
    assert aud.confounder_attr_share > 0.65
    assert aud.hijack_warning is True
    assert aud.top20_attr_concentration > 0.65

    X = np.ones((3, 5, 10), dtype=np.float32)
    X_m = mask_confounder_channels(X, confounder_channels=(3, 4))
    assert float(X_m[:, 3:, :].sum()) == 0.0
    assert float(X[:, 3:, :].sum()) > 0.0  # non-mutating

    assert bounded_motif_density_bound(k=8, L=64, max_weight=2.0) == pytest.approx(0.25)


def test_deeplift_exact_conservation_and_pure_null_zero_fp():
    import torch
    from san.asa import DeepLIFTResidualProposer, ResidualCritiqueConv1D

    torch.manual_seed(0)
    net = ResidualCritiqueConv1D(in_ch=6, n_filters=16, k_sizes=(3, 5))
    x = torch.randn(8, 6, 32)
    phi, cons_err = net.exact_deeplift_rescale(x)
    assert phi.shape == (8, 6, 32)
    assert cons_err < 1e-3

    # Pure random noise -> 0 proposals
    rng = np.random.default_rng(11)
    seqs = [rng.integers(0, 6, size=32) for _ in range(240)]
    X = np.zeros((240, 6, 32), dtype=np.float32)
    ar = np.arange(32)
    for i, s in enumerate(seqs):
        X[i, s, ar] = 1.0
    resid = rng.normal(0.0, 0.5, size=240)
    proposer = DeepLIFTResidualProposer(epochs=14, seed=11)
    props, rep = proposer.propose(X, seqs, resid)
    assert rep.triggered is False
    assert props == []


def test_deeplift_flags_confounder_and_recovers_zero_marginal_gapped_pair():
    from san.asa import DeepLIFTResidualProposer, select_deeplift_proposals_kraft_mdl

    rng = np.random.default_rng(202)
    N, L, A = 480, 44, 8
    MOT_A, MOT_B = (1, 2, 3), (4, 5, 6)

    def _gen(n: int, conf_sign: float):
        seqs, ys = [], []
        X = np.zeros((n, A + 2, L), dtype=np.float32)
        ar = np.arange(L)
        for i in range(n):
            y = i % 2
            s = rng.integers(0, A, size=L)
            for t in range(L - 2):
                if tuple(s[t : t + 3]) in (MOT_A, MOT_B):
                    s[t] = 0
            if y == 1:
                p1 = int(rng.integers(4, L - 14))
                gap = int(rng.integers(3, 6))
                s[p1 : p1 + 3] = MOT_A
                s[p1 + 3 + gap : p1 + 6 + gap] = MOT_B
            else:
                p1 = int(rng.integers(2, 10))
                p2 = int(rng.integers(L - 10, L - 4))
                if i % 4 == 0:
                    s[p1 : p1 + 3], s[p2 : p2 + 3] = MOT_B, MOT_A
                else:
                    s[p1 : p1 + 3], s[p2 : p2 + 3] = MOT_A, MOT_B
            X[i, s, ar] = 1.0
            c_val = (1.0 if y == 1 else -1.0) * conf_sign + float(rng.normal(0.0, 0.3))
            X[i, A, :] = c_val
            X[i, A + 1, :] = -0.7 * c_val
            seqs.append(s)
            ys.append(float(y) - 0.5)
        return X, seqs, np.array(ys, dtype=np.float64)

    X_tr, seqs_tr, r_tr = _gen(N, +1.0)
    _, seqs_va, r_va = _gen(160, -1.0)

    proposer = DeepLIFTResidualProposer(k_motif=3, max_proposals=16, epochs=24, gap_range=(2, 6), seed=202)
    props, rep = proposer.propose(X_tr, seqs_tr, r_tr, confounder_channels=(A, A + 1))

    assert rep.confounder_warning is True
    assert rep.confounder_attr_share > 0.35
    assert rep.triggered is True
    assert rep.conservation_err < 1e-2

    acc, gains = select_deeplift_proposals_kraft_mdl(props, seqs_tr, r_tr, seqs_va, r_va, alpha=0.05)
    assert len(acc) >= 1
    assert any(p.kind == "gapped_pair" and p.motif_a == MOT_A and p.motif_b == MOT_B for p in acc)
    assert gains[0] > 10.0


def test_predictive_asa_optin_deeplift_default_off_and_optin_on():
    from san.asa import PredictiveASA

    # Default flag is strictly False
    asa_def = PredictiveASA()
    assert asa_def.use_deeplift_proposer is False
    assert asa_def.confounder_channels is None

    # Opt-in smoke test on PredictiveASA(backend='router', use_deeplift_proposer=True) with native (N, C, L) sequences
    rng = np.random.default_rng(7)
    X_tr = np.zeros((80, 5, 24), dtype=np.float32)
    X_va = np.zeros((40, 5, 24), dtype=np.float32)
    for i in range(80):
        X_tr[i, rng.integers(0, 4, size=24), np.arange(24)] = 1.0
        X_tr[i, 4, :] = float(rng.normal(0.0, 1.0))
    for i in range(40):
        X_va[i, rng.integers(0, 4, size=24), np.arange(24)] = 1.0
        X_va[i, 4, :] = float(rng.normal(0.0, 1.0))
    y_tr = rng.normal(0.0, 0.5, 80).astype(np.float32)
    y_va = rng.normal(0.0, 0.5, 40).astype(np.float32)

    asa_opt = PredictiveASA(
        schedule=("simple",),
        use_deeplift_proposer=True,
        confounder_channels=(4,),
        deeplift_proposer_kwargs={"epochs": 8},
        seed=7,
    )
    rep = asa_opt.fit(X_tr, y_tr, X_va, y_va)
    assert "deeplift_proposal_report" in rep.metrics
    assert rep.metrics["deeplift_proposal_report"]["triggered"] is False
