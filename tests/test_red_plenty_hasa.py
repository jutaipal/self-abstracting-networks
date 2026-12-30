"""Tests for opt-in Modified 'Red Plenty' in `san.hasa.red_plenty`."""
from __future__ import annotations

import math
import subprocess
import sys
import numpy as np
import pytest


def test_red_plenty_hasa_is_zero_torch():
    code = (
        "import sys, san, san.hasa; "
        "from san.hasa import RedPlentyPriorMixerWorker, fit_kantorovich_oof_mixer, "
        "nested_macro_invariant_augment, kantorovich_optimal_alpha, kantorovich_pareto_risk; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'scipy' not in sys.modules, 'scipy leaked!'; "
        "print('ZERO_TORCH_HASA_RP_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "ZERO_TORCH_HASA_RP_OK" in out


def test_kantorovich_theorems_exact_identities():
    from san.hasa import (
        kantorovich_optimal_alpha,
        kantorovich_pareto_risk,
        kraft_shadow_price_accept,
    )

    for V, B in [(0.8, 0.2), (2.5, 1.0), (0.3, 3.0)]:
        a = kantorovich_optimal_alpha(V, B)
        r = kantorovich_pareto_risk(V, B)
        assert 0.0 < a < 1.0
        assert r < min(V, B)
        assert math.isclose(r, (1.0 - a) ** 2 * V + a ** 2 * B, rel_tol=1e-12)
        assert math.isclose(1.0 / r, 1.0 / V + 1.0 / B, rel_tol=1e-12)

    assert kraft_shadow_price_accept(0.35, 0.12) is True
    assert kraft_shadow_price_accept(0.10, 0.12) is False


def test_oof_mixer_beats_single_streams_and_rejects_inverted_bad_prior():
    from san.hasa import RedPlentyPriorMixerWorker

    rng = np.random.default_rng(123)
    n = 120
    y = (np.arange(n) % 2).astype(np.float64)
    sign = 2.0 * y - 1.0
    # Noisy real OOF + complementary noisy external prior -> optimal mix strictly beats both!
    lg_real = 0.85 * sign + rng.normal(0.0, 1.0, size=n)
    lg_prior = 0.85 * sign + rng.normal(0.0, 1.0, size=n)

    worker = RedPlentyPriorMixerWorker()
    res = worker.fit_oof(lg_real, lg_prior, y)
    assert 0.15 <= res.alpha_star <= 0.85
    assert res.prior_rejected is False
    assert res.oof_mixed_nll_bits < res.oof_real_nll_bits
    assert res.oof_mixed_nll_bits < res.oof_prior_nll_bits

    # Inverted bad prior -> automatically rejected (alpha* == 0.0)!
    res_bad = worker.fit_oof(lg_real, -lg_prior, y)
    assert res_bad.alpha_star <= 0.05
    assert res_bad.prior_rejected is True


def test_group_weighted_oof_guards_against_shifted_prior_group():
    from san.hasa import fit_kantorovich_oof_mixer

    rng = np.random.default_rng(77)
    n = 80
    y = (np.arange(n) % 2).astype(np.float64)
    sign = 2.0 * y - 1.0
    groups = np.array(["G0"] * 40 + ["G1"] * 40)
    # Real works moderately on BOTH G0 and G1; prior works great on G0 but FAILS (inverted!) on G1!
    lg_real = 1.1 * sign + rng.normal(0.0, 0.7, size=n)
    lg_prior = np.concatenate([2.0 * sign[:40], -1.6 * sign[40:]]) + rng.normal(0.0, 0.5, size=n)

    res_grp = fit_kantorovich_oof_mixer(lg_real, lg_prior, y, groups=groups)
    assert res_grp.used_group_weighting is True
    assert res_grp.alpha_star <= 0.15  # Group-weighted OOF rejects group-unstable prior!


def test_nested_macro_invariant_projection_annihilates_nuisance_correlation():
    from san.hasa import nested_macro_invariant_augment

    rng = np.random.default_rng(9)
    L, A = 30, 6
    seqs, ys = [], []
    for i in range(40):
        y = float(i % 2)
        s = rng.integers(0, A, size=L)
        # Causal macro anchor at pos 4..6
        s[4:7] = (1, 2, 3) if y == 1.0 else (0, 0, 0)
        # Spurious nuisance shortcut at pos 20..22 (100% correlated with y!)
        s[20:23] = (4, 4, 4) if y == 1.0 else (5, 5, 5)
        seqs.append(s)
        ys.append(y)

    def _macro_mask(s: np.ndarray) -> np.ndarray:
        m = np.zeros(len(s), dtype=bool)
        m[4:7] = True
        return m

    aug_seqs, aug_ys = nested_macro_invariant_augment(seqs, ys, _macro_mask, alphabet_size=A, K=20, seed=9)
    assert len(aug_seqs) == 40 * 20
    # Causal macro anchor stays 100% intact; spurious nuisance correlation collapses to ~0!
    causal_hit = np.array([int(tuple(s[4:7]) == (1, 2, 3)) for s in aug_seqs])
    nuis_hit = np.array([int(tuple(s[20:23]) == (4, 4, 4)) for s in aug_seqs])
    assert abs(float(np.corrcoef(causal_hit, aug_ys)[0, 1])) > 0.99
    assert abs(float(np.corrcoef(nuis_hit, aug_ys)[0, 1])) < 0.12
