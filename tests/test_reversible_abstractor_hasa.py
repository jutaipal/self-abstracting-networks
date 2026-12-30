"""Tests for `san.hasa.reversible_abstractor` (`KantorovichNovozhilovAbstractor`)."""
from __future__ import annotations

import subprocess
import sys
import numpy as np

from san.hasa import KantorovichNovozhilovAbstractor


def _make_ctx(n: int, d: int, weights: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, d))
    z = np.zeros(n, dtype=np.float64)
    for j, w in weights.items():
        z += w * X[:, j]
    z += rng.normal(0.0, 0.45, size=n)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))
    return X, (rng.random(n) < p).astype(np.float64)


def test_reversible_abstractor_is_strictly_zero_torch_and_zero_scipy() -> None:
    code = (
        "import sys, san, san.hasa; from san.hasa import KantorovichNovozhilovAbstractor; "
        "assert 'torch' not in sys.modules; assert 'scipy' not in sys.modules; "
        "print('ZERO_HEAVY_DEPS_REVERSIBLE_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "ZERO_HEAVY_DEPS_REVERSIBLE_OK" in out


def test_reversible_abstractor_splits_trap_and_revises_under_drift() -> None:
    d = 10
    tr = {
        "C1": _make_ctx(45, d, {0: +2.1, 1: +1.6}, 101),
        "C2": _make_ctx(45, d, {0: +2.1, 1: +1.6}, 102),
        "C3_Trap": _make_ctx(55, d, {0: -2.2, 3: +1.9}, 103),
    }
    rsa = KantorovichNovozhilovAbstractor(max_capacity=3, alpha_fwer=0.05, novozhilov_split_bits=2.0, seed=42)
    rep = rsa.fit(tr)
    # Trap context must be split into its own singleton cluster!
    assert any(cl == ["C3_Trap"] for cl in rep.clusters.values())
    assert rep.n_reversible_splits >= 1

    # Now drift C2 to opposite law and verify reversible revision!
    X_drift, y_drift = _make_ctx(70, d, {0: -2.2, 4: +2.1}, 202)
    revised, stale_nll, rev_nll = rsa.revise_on_new_batch("C2", X_drift, y_drift)
    assert revised is True
    assert rev_nll < stale_nll
    assert rsa.contexts_["C2"].revision_count == 1


def test_reversible_abstractor_recovers_uncertain_direction_and_zero_null_fps() -> None:
    d = 10
    X_tr, y_tr = _make_ctx(90, d, {0: +2.2, 2: -2.3}, 303)
    rsa = KantorovichNovozhilovAbstractor(max_capacity=3, alpha_fwer=0.05, seed=42)
    rep = rsa.fit({"BothSigns": (X_tr, y_tr)})
    assert 0 in rep.per_context_active_features["BothSigns"]
    assert 2 in rep.per_context_active_features["BothSigns"]

    # Pure null control -> 0 spurious features!
    null_data = {f"N{i}": _make_ctx(60, d, {}, 500 + i) for i in range(3)}
    rsa_n = KantorovichNovozhilovAbstractor(max_capacity=3, alpha_fwer=0.05, seed=42)
    rep_n = rsa_n.fit(null_data)
    assert sum(len(v) for v in rep_n.per_context_active_features.values()) == 0
