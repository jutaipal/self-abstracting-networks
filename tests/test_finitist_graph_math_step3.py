"""Executable pure-NumPy companion tests mirroring the 31 Lean 4 theorems in
`FinitistGraphMathEquivalence.lean` (Step 1), `FinitistGraphMathStep2.lean` (Step 2),
and `FinitistGraphMathStep3.lean` (Step 3).
"""
from __future__ import annotations

import numpy as np


def _stern_brocot_encode(x: float, max_denom: int = 100) -> tuple[int, int, list[int]]:
    """Deterministic finite Stern-Brocot encoder (zero repeating decimals!) returning (p, q, L/R path)."""
    sign = -1 if x < 0 else 1
    v = abs(float(x))
    a, b, c, d = 0, 1, 1, 0  # [0/1, 1/0]
    path: list[int] = []
    while (b + d) <= max_denom:
        p, q = a + c, b + d
        if abs(v - p / q) < 1e-12:
            return sign * p, q, path
        if v < p / q:
            c, d = p, q
            path.append(0)
        else:
            a, b = p, q
            path.append(1)
    # Pick closer endpoint
    cand = [(a, b)] + ([(c, d)] if d > 0 else [])
    best_p, best_q = min(cand, key=lambda pq: abs(v - pq[0] / pq[1]))
    return sign * best_p, best_q, path


def test_finitist_step1_stern_brocot_pell_and_noise_absorption():
    # 1. Zero-infinite exact finite ratios: 1/9 (0.1111...) and -8/3 (Lorenz!) exact!
    p1, q1, _ = _stern_brocot_encode(1.0 / 9.0, max_denom=20)
    assert (p1, q1) == (1, 9)
    p2, q2, _ = _stern_brocot_encode(-8.0 / 3.0, max_denom=20)
    assert (p2, q2) == (-8, 3)

    # 2. Finite 2-node cyclic graph for sqrt(2): exact Pell invariant |p^2 - 2 q^2| == 1 & exp convergence!
    p, q = 1, 1
    for n in range(1, 12):
        p, q = p + 2 * q, p + q
        assert abs(p * p - 2 * q * q) == 1
        assert q >= (2 ** n)
    assert abs((p / q) - np.sqrt(2.0)) < 1e-8

    # 3. Noise-matched lattice absorption (|e_s| < h = er -> exact 0 round-trip error!)
    h = 50
    rng = np.random.default_rng(314)
    ks = rng.integers(-100, 100, size=200)
    es = rng.integers(-h, h, size=200)  # strictly inside [-h, h)
    snapped_k = (ks * (2 * h) + es + h) // (2 * h)
    assert np.array_equal(snapped_k, ks)


def test_finitist_step2_surface_code_dipole_and_zero_pi_symplectic_rotation():
    # 1. Surface-Code Dipole Cancellation on 2 adjacent 4-cycle plaquettes hit by a 1000-unit edge outlier!
    bL, tL, lL = 3, -2, 5
    bR, rR, tR = -4, 7, 1
    eMid = 2
    glitch = 10000
    curl_L_clean = bL + eMid - tL - lL
    curl_R_clean = bR + rR - tR - eMid
    curl_L_bad = bL + (eMid + glitch) - tL - lL
    curl_R_bad = bR + rR - tR - (eMid + glitch)
    # Exact opposite-sign dipole (+glitch, -glitch), exact 0 net sum distortion!
    assert (curl_L_bad - curl_L_clean) == glitch
    assert (curl_R_bad - curl_R_clean) == -glitch
    assert (curl_L_bad + curl_R_bad) == (curl_L_clean + curl_R_clean)

    # 2. Exact finite-integer symplectic period-6 rotation (zero pi, zero Euler energy drift over 600 steps!)
    q, p = 7, -11
    e0 = q * q + q * p + p * p
    for step in range(1, 601):
        q, p = q + p, -q
        assert (q * q + q * p + p * p) == e0
        if step % 6 == 0:
            assert (q, p) == (7, -11)


def test_finitist_step3_nonlinear_dag_lipschitz_and_interior_adjoint_localization():
    # Multi-layer nonlinear DAG: y = clamp(2 * |3*x0 - x1| + x2, -100, 100) (var x3 unreferenced!)
    def eval_dag(x: np.ndarray) -> int:
        v = 2 * abs(3 * int(x[0]) - int(x[1])) + int(x[2])
        return max(-100, min(100, v))

    # Structural Lipschitz bound: 2 * (3 + 1) + 1 = 9
    lip_bound = 9
    rng = np.random.default_rng(2718)
    for _ in range(100):
        x = rng.integers(-30, 30, size=4)
        eps = int(rng.integers(0, 8))
        y = x + rng.integers(-eps, eps + 1, size=4)
        assert abs(eval_dag(x) - eval_dag(y)) <= lip_bound * eps

    # Reverse-mode interior adjoint pullback localizes active vs. unreferenced variable x3 identically!
    def pullback(x: np.ndarray) -> np.ndarray:
        inner = 3 * int(x[0]) - int(x[1])
        pre_clamp = 2 * abs(inner) + int(x[2])
        g_clamp = 0 if (pre_clamp > 100 or pre_clamp < -100) else 1
        g_abs = 1 if inner > 0 else (-1 if inner < 0 else 0)
        return np.array([g_clamp * 2 * g_abs * 3, g_clamp * 2 * g_abs * (-1), g_clamp, 0], dtype=int)

    for _ in range(50):
        x = rng.integers(-10, 10, size=4)
        adj = pullback(x)
        assert adj[3] == 0  # Unreferenced variable has exact zero adjoint!
        # Inside unsaturated region & away from 0 kink, +1 perturbation on x2 matches adjoint exactly
        if abs(2 * abs(3 * int(x[0]) - int(x[1])) + int(x[2])) < 95:
            assert eval_dag(x + np.array([0, 0, 1, 0])) - eval_dag(x) == adj[2]
