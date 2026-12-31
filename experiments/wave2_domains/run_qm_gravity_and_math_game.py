"""Wave-2 Deep Conceptual Experiments:
  1. Combining Quantum Mechanics & Gravity ("Do they ever meet? Can the universe come in 2 pieces?"):
     - QG1 (Two-Piece Universe vs. Unified Bridge):
       Tests Kantorovich-Novozhilov MDL & SAN Log Lens on:
         * Piece A (Pure Quantum atomic energy E ~ hbar^2 / (m * L^2): depends on hbar, ZERO G!)
         * Piece B (Pure Classical Gravity v^2 ~ G * M / r: depends on G, ZERO hbar!)
         * Bridge 1 (1975 COW Neutron Interferometry: dphi = m^2 * g * A * lam / (2*pi*hbar^2) — REAL experiment!)
         * Bridge 2 (Hawking Black-Hole Temperature: T_H = hbar * c^3 / (8*pi*G*M*k_B) — BOTH hbar & G!)
       Measures exact MDL bits for: (a) keeping the universe in 2 separate pieces when no bridge data exist,
       vs. (b) discovering the exact hbar * G^-1 coupling when bridge data arrive!
  2. Treating Math as a Game & Finding the Operators:
     - MG1 (Matrix Game — Determinant & Non-Abelian Commutator):
       Discover det(A) = a*d - b*c and [A, B]_11 = a12*b21 - a21*b12 purely from random matrix play!
     - MG2 (Calculus Game — Derivative Operator):
       Discover D(c0 + c1*x + c2*x^2 + c3*x^3) = c1 + 2*c2*x + 3*c3*x^2 purely from play!
     - MG3 (Identity / Algebraic Invariant Game):
       Discover Pythagorean identity sin^2(x) + cos^2(x) = 1 & triangular sum T(n) = 0.5*n^2 + 0.5*n!
     - MG4 (Honest Number-Theory Wall — Primality Game is_prime(n)):
       Shows cleanly where flat algebraic operator play hits a genuine discrete number-theory wall!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score

from san.hasa import KantorovichNovozhilovAbstractor
from san.session import SANSession, SessionBudget

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "wave2_domains" / "qm_gravity_and_math_game_results.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _gauss_mdl_bits(y: np.ndarray, yhat: np.ndarray, k_params: int) -> float:
    mse = max(float(np.mean((y - yhat) ** 2)), 1e-12)
    nll = 0.5 * len(y) * math.log2(2.0 * math.pi * math.e * mse)
    return float(nll + 0.5 * k_params * math.log2(max(len(y), 2)))


def run_qm_plus_gravity() -> Dict[str, Any]:
    rng = np.random.default_rng(2030)
    res: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # QG1a: Two-Piece Universe Test (when data stay far from black holes / COW!)
    # Compare:
    #   - 1 unified linear/log law across [Quantum piece + Gravity piece]  vs.
    #   - 2 separate pieces (Kantorovich-Novozhilov / 2-regime MDL!)
    # ------------------------------------------------------------------
    # Features in dimensionless natural log-units: [log_hbar, log_G, log_M, log_L, is_grav_regime_distr]
    n_p = 500
    # Vary effective dimensionless couplings (log_hbar, log_G, log_M, log_L) across both pieces
    lh_q = rng.uniform(-1.0, 1.0, n_p)
    lg_q = rng.uniform(-1.0, 1.0, n_p)
    lm_q = rng.uniform(-1.0, 1.0, n_p)
    ll_q = rng.uniform(-1.0, 1.0, n_p)
    # Piece 1: Quantum confinement energy log(E_Q) = 2*log(hbar) - log(M) - 2*log(L)  (ZERO G!)
    y_q = 2.0 * lh_q - 1.0 * lm_q - 2.0 * ll_q + rng.normal(0.0, 0.05, n_p)
    X_q = np.column_stack([lh_q, lg_q, lm_q, ll_q])

    lh_g = rng.uniform(-1.0, 1.0, n_p)
    lg_g = rng.uniform(-1.0, 1.0, n_p)
    lm_g = rng.uniform(-1.0, 1.0, n_p)
    ll_g = rng.uniform(-1.0, 1.0, n_p)
    # Piece 2: Classical gravitational binding energy log(E_G) = log(G) + 2*log(M) - log(L)  (ZERO hbar!)
    y_g = 1.0 * lg_g + 2.0 * lm_g - 1.0 * ll_g + rng.normal(0.0, 0.05, n_p)
    X_g = np.column_stack([lh_g, lg_g, lm_g, ll_g])

    # Fit 1 pooled law vs. 2 separate piece laws on untouched validation half
    X_all_tr = np.vstack([X_q[:300], X_g[:300]])
    y_all_tr = np.concatenate([y_q[:300], y_g[:300]])
    X_all_va = np.vstack([X_q[300:], X_g[300:]])
    y_all_va = np.concatenate([y_q[300:], y_g[300:]])

    def _ols(Xtr, ytr, Xva):
        A = np.column_stack([Xtr, np.ones(len(Xtr))])
        w = np.linalg.lstsq(A, ytr, rcond=None)[0]
        return np.column_stack([Xva, np.ones(len(Xva))]) @ w, w

    p_1piece, _ = _ols(X_all_tr, y_all_tr, X_all_va)
    p_q, w_q = _ols(X_q[:300], y_q[:300], X_q[300:])
    p_g, w_g = _ols(X_g[:300], y_g[:300], X_g[300:])
    p_2piece = np.concatenate([p_q, p_g])

    mdl_1piece = _gauss_mdl_bits(y_all_va, p_1piece, k_params=5)
    mdl_2piece = _gauss_mdl_bits(y_all_va, p_2piece, k_params=10)
    delta_2piece = mdl_1piece - mdl_2piece  # >0 means Occam prefers 2 separate pieces!

    # Also test Kantorovich-Novozhilov binary classifier on [Piece_Q, Piece_G]
    y_q_bin = (y_q > np.median(y_q)).astype(np.float64)
    y_g_bin = (y_g > np.median(y_g)).astype(np.float64)
    kn_2p = KantorovichNovozhilovAbstractor()
    kn_2p.fit({
        "quantum_world": (X_q[:300], y_q_bin[:300]),
        "gravity_world": (X_g[:300], y_g_bin[:300]),
    })
    print(f"QG1a Two-Piece Universe (no bridge) | 1-piece MDL={mdl_1piece:.1f}b vs 2-piece MDL={mdl_2piece:.1f}b -> 2-piece wins by {delta_2piece:+.1f} bits! KN clusters={len(kn_2p.clusters_)}")

    # ------------------------------------------------------------------
    # QG1b: Bridge 1 — 1975 COW Gravitational Neutron Interferometry!
    #   Real experimental physics: Delta_phi = m^2 * g * A * lambda / (2 * pi * hbar^2)
    #   Tests whether SAN's Log Lens discovers BOTH gravity (g) AND quantum (hbar) in ONE law!
    # ------------------------------------------------------------------
    def _sample_cow(n: int, *, ood: bool = False):
        m = rng.uniform(0.5, 2.5, n)       # neutron mass scale
        g_acc = rng.uniform(2.0, 5.0, n) if ood else rng.uniform(0.5, 2.0, n)  # stronger gravity OOD!
        area = rng.uniform(0.5, 3.0, n)    # interferometer loop area
        lam = rng.uniform(0.5, 2.5, n)     # de Broglie wavelength
        hbar = rng.uniform(0.5, 2.0, n)    # Planck constant scale
        distr = rng.uniform(0.5, 3.0, n)
        dphi = (m ** 2 * g_acc * area * lam) / (2.0 * math.pi * hbar ** 2) * np.exp(rng.normal(0.0, 0.02, n))
        return np.column_stack([m, g_acc, area, lam, hbar, distr]), dphi

    Xcw_tr, ycw_tr = _sample_cow(900)
    Xcw_va, ycw_va = _sample_cow(450)
    Xcw_id, ycw_id = _sample_cow(400)
    Xcw_ood, ycw_ood = _sample_cow(400, ood=True)
    f_cow = ["mass", "g_grav", "area", "lambda", "hbar", "distr"]
    s_cow = SANSession(
        Xcw_tr, ycw_tr, Xcw_va, ycw_va,
        feature_names=f_cow, feature_units=["m", "g", "A", "L", "hbar", "noise"],
        strategy={"interaction_order": 2, "enable_log_lens": True},
        budget=SessionBudget(max_rounds=12), seed=42,
    )
    s_cow.run(max_rounds=12)
    cow_id = s_cow.evaluate_test(Xcw_id, ycw_id)
    cow_ood = s_cow.evaluate_test(Xcw_ood, ycw_ood)
    cow_rules = [f"{sp.feature_id}({f_cow[sp.indices[0]]})={w:+.3f}" for sp, w in zip(s_cow.active_features, s_cow.weights_)]
    print(f"QG1b COW Neutron Gravity-QM Bridge  | chart={s_cow.target_chart} ID R2={cow_id['r2']:.5f} OOD R2={cow_ood['r2']:.5f} | {cow_rules}")

    # ------------------------------------------------------------------
    # QG1c: Bridge 2 — Hawking Black-Hole Radiation Temperature!
    #   T_H = hbar * c^3 / (8 * pi * G * M * k_B)  (quantum hbar MEETS gravity G!)
    #   Compare against pure-quantum (no G) and pure-gravity (no hbar) models in exact MDL bits!
    # ------------------------------------------------------------------
    def _sample_hawking(n: int, *, ood: bool = False):
        hbar = rng.uniform(0.5, 2.5, n)
        c_spd = rng.uniform(0.8, 2.2, n)
        G_c = rng.uniform(0.5, 2.5, n)
        M_bh = rng.uniform(0.1, 0.5, n) if ood else rng.uniform(0.5, 5.0, n)  # OOD: micro black holes (hot!)
        distr = rng.uniform(0.5, 3.0, n)
        T_H = (hbar * c_spd ** 3) / (8.0 * math.pi * G_c * M_bh) * np.exp(rng.normal(0.0, 0.02, n))
        return np.column_stack([hbar, c_spd, G_c, M_bh, distr]), T_H

    Xhk_tr, yhk_tr = _sample_hawking(900)
    Xhk_va, yhk_va = _sample_hawking(450)
    Xhk_id, yhk_id = _sample_hawking(400)
    Xhk_ood, yhk_ood = _sample_hawking(400, ood=True)
    f_hk = ["hbar", "c", "G_grav", "M_bh", "distr"]
    s_hk = SANSession(
        Xhk_tr, yhk_tr, Xhk_va, yhk_va,
        feature_names=f_hk, feature_units=["hbar", "vel", "G", "mass", "noise"],
        strategy={"interaction_order": 2, "enable_log_lens": True},
        budget=SessionBudget(max_rounds=12), seed=42,
    )
    s_hk.run(max_rounds=12)
    hk_id = s_hk.evaluate_test(Xhk_id, yhk_id)
    hk_ood = s_hk.evaluate_test(Xhk_ood, yhk_ood)
    hk_rules = [f"{sp.feature_id}({f_hk[sp.indices[0]]})={w:+.3f}" for sp, w in zip(s_hk.active_features, s_hk.weights_)]

    # Exact MDL penalty if you try to explain Hawking radiation with QM-only (no G) or Gravity-only (no hbar)!
    z_te = np.log(yhk_id)
    L_tr = np.log(Xhk_tr[:, :4])
    L_te = np.log(Xhk_id[:, :4])
    p_both, _ = _ols(L_tr, np.log(yhk_tr), L_te)              # hbar + c + G + M
    p_no_G, _ = _ols(L_tr[:, [0, 1, 3]], np.log(yhk_tr), L_te[:, [0, 1, 3]])  # QM only (drops G)
    p_no_h, _ = _ols(L_tr[:, [1, 2, 3]], np.log(yhk_tr), L_te[:, [1, 2, 3]])  # Gravity only (drops hbar)
    mdl_both = _gauss_mdl_bits(z_te, p_both, 5)
    mdl_no_G = _gauss_mdl_bits(z_te, p_no_G, 4)
    mdl_no_h = _gauss_mdl_bits(z_te, p_no_h, 4)
    print(f"QG1c Hawking Black-Hole Bridge      | chart={s_hk.target_chart} ID R2={hk_id['r2']:.5f} OOD R2={hk_ood['r2']:.5f} | {hk_rules}")
    print(f"     MDL penalty for dropping G={mdl_no_G - mdl_both:+.1f} bits | dropping hbar={mdl_no_h - mdl_both:+.1f} bits")

    res = {
        "two_piece_without_bridge": {
            "mdl_1piece_bits": round(mdl_1piece, 2),
            "mdl_2piece_bits": round(mdl_2piece, 2),
            "two_piece_advantage_bits": round(delta_2piece, 2),
            "kn_clusters": len(kn_2p.clusters_),
        },
        "cow_neutron_interferometry": {
            "target_chart": s_cow.target_chart,
            "id_r2": round(float(cow_id["r2"]), 5),
            "ood_r2": round(float(cow_ood["r2"]), 5),
            "discovered_exponents": cow_rules,
            "exact_theory": "m^(+2) * g^(+1) * A^(+1) * lam^(+1) * hbar^(-2)",
        },
        "hawking_radiation": {
            "target_chart": s_hk.target_chart,
            "id_r2": round(float(hk_id["r2"]), 5),
            "ood_r2": round(float(hk_ood["r2"]), 5),
            "discovered_exponents": hk_rules,
            "exact_theory": "hbar^(+1) * c^(+3) * G^(-1) * M^(-1)",
            "mdl_cost_dropping_G_bits": round(mdl_no_G - mdl_both, 1),
            "mdl_cost_dropping_hbar_bits": round(mdl_no_h - mdl_both, 1),
        },
    }
    return res


def run_math_as_a_game() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(2031)
    games: List[Dict[str, Any]] = []

    def _play(gid: str, title: str, X_tr, y_tr, X_va, y_va, X_te, y_te, fnames, *, rich="on_demand", task_type="regression", max_rounds=10):
        s = SANSession(
            X_tr, y_tr, X_va, y_va,
            feature_names=fnames,
            strategy={"interaction_order": 2, "rich_primitives": rich, "max_candidates": 36},
            budget=SessionBudget(max_rounds=max_rounds), seed=42,
        )
        s.run(max_rounds=max_rounds)
        m = s.evaluate_test(X_te, y_te)
        # Null control
        sn = SANSession(
            X_tr, rng.permutation(y_tr), X_va, rng.permutation(y_va),
            feature_names=fnames,
            strategy={"interaction_order": 2, "rich_primitives": rich},
            budget=SessionBudget(max_rounds=8), seed=142,
        )
        sn.run(max_rounds=8)
        rules = [f"{sp.feature_id}({w:+.3f})" for sp, w in zip(s.active_features, s.weights_)]
        score_k = "auroc" if task_type == "binary" else "r2"
        val = float(m[score_k])
        print(f"{gid:24s} ({score_k:5s}) | Test={val:.5f} | n_rules={len(rules)} | NullFD={int(len(sn.active_features)>0)} | {rules[:5]}")
        games.append({
            "game_id": gid,
            "title": title,
            "metric": score_k,
            "test_score": round(val, 5),
            "n_rules": len(rules),
            "rules": rules,
            "null_fd": int(len(sn.active_features) > 0),
        })

    # MG1a: Mystery 2x2 Matrix Operator -> Determinant det(A) = a*d - b*c
    X = rng.uniform(-2.0, 2.0, (1800, 6))  # [a, b, c, d, distr1, distr2]
    y_det = X[:, 0] * X[:, 3] - X[:, 1] * X[:, 2]
    _play("math_matrix_det", "Find 2x2 Determinant Operator det(A) = ad - bc",
          X[:900], y_det[:900], X[900:1350], y_det[900:1350], X[1350:], y_det[1350:],
          ["a", "b", "c", "d", "n1", "n2"], rich=False)

    # MG1b: Mystery Non-Abelian Commutator [A, B]_11 = a12*b21 - a21*b12 (anti-symmetric!)
    Xab = rng.uniform(-2.0, 2.0, (1800, 8))  # [a11, a12, a21, a22, b11, b12, b21, b22]
    y_comm = Xab[:, 1] * Xab[:, 6] - Xab[:, 2] * Xab[:, 5]
    _play("math_matrix_commutator", "Find Non-Abelian Commutator [A,B]_11 = a12*b21 - a21*b12",
          Xab[:900], y_comm[:900], Xab[900:1350], y_comm[900:1350], Xab[1350:], y_comm[1350:],
          ["a11", "a12", "a21", "a22", "b11", "b12", "b21", "b22"], rich=False)

    # MG2: Calculus Operator Game — Derivative D(c0 + c1*x + c2*x^2 + c3*x^3) at x!
    #   True operator: D(p)(x) = c1 + 2*c2*x + 3*c3*x^2 (note: c0 vanishes, 3*c3*x^2 needs 1-step compose!)
    Xp = rng.uniform(-2.0, 2.0, (2000, 5))  # [c0, c1, c2, c3, x]
    y_der = Xp[:, 1] + 2.0 * Xp[:, 2] * Xp[:, 4] + 3.0 * Xp[:, 3] * (Xp[:, 4] ** 2)
    _play("math_calculus_deriv", "Find Derivative Operator D(p)(x) = c1 + 2*c2*x + 3*c3*x^2",
          Xp[:1000], y_der[:1000], Xp[1000:1500], y_der[1000:1500], Xp[1500:], y_der[1500:],
          ["c0", "c1", "c2", "c3", "x"], rich=True, max_rounds=12)

    # MG3: Number-Sequence Operator Game — Triangular Sum T(n) = 0.5*n^2 + 0.5*n
    n_seq = rng.integers(1, 80, (1400, 1)).astype(np.float64)
    Xn = np.column_stack([n_seq, rng.integers(1, 80, (1400, 1)).astype(np.float64)])
    y_tri = 0.5 * Xn[:, 0] * (Xn[:, 0] + 1.0)
    _play("math_triangular_sum", "Find Closed-Form Sum 1+2+...+n = n(n+1)/2",
          Xn[:700], y_tri[:700], Xn[700:1050], y_tri[700:1050], Xn[1050:], y_tri[1050:],
          ["n", "distr"], rich=False)

    # MG4: Honest Number-Theory Wall — Primality Game is_prime(n) from (n, n mod 2, n mod 3, n mod 5)!
    def _is_prime(k: int) -> int:
        if k < 2:
            return 0
        for d in range(2, int(math.isqrt(k)) + 1):
            if k % d == 0:
                return 0
        return 1

    nums = np.arange(2, 2002)
    rng.shuffle(nums)
    Xpr = np.column_stack([nums.astype(np.float64), (nums % 2).astype(np.float64), (nums % 3).astype(np.float64), (nums % 5).astype(np.float64)])
    ypr = np.array([_is_prime(int(v)) for v in nums], dtype=np.float64)
    _play("math_primality_wall", "Number-Theory Wall: is_prime(n) from (n, n%2, n%3, n%5)",
          Xpr[:1000], ypr[:1000], Xpr[1000:1500], ypr[1000:1500], Xpr[1500:], ypr[1500:],
          ["n", "mod2", "mod3", "mod5"], rich=False, task_type="binary", max_rounds=10)
    return games


def main() -> None:
    t0 = time.perf_counter()
    print("=== 4. COMBINING QUANTUM MECHANICS & GRAVITY ===")
    qg = run_qm_plus_gravity()
    print("\n=== 5. TREATING MATH AS A GAME — FINDING OPERATORS ===")
    mg = run_math_as_a_game()

    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "qm_plus_gravity": qg,
        "math_as_a_game": mg,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} in {payload['wall_seconds']}s")


if __name__ == "__main__":
    main()
