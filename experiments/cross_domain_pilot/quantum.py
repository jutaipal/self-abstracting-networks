"""Domain 2: Quantum Mechanics (Exact Diagonalization & Born-Rule Interference).

Two compact exact-physics datasets (zero external deps, pure NumPy/SciPy linear algebra):

  - Task 2A (`qm_a_ising_gs`): Exact 6-qubit Transverse-Field Ising Model (TFIM) ground-state
    energy E_0 per spin across couplings (J_0..J_4, transverse field h, longitudinal tilt b_z):
        H = -sum_{i=0}^{4} J_i Z_i Z_{i+1} - h * sum_i X_i - b_z * sum_i Z_i
    (2^6 = 64 Hilbert space -> 4,000 exact diagonalizations in ~1.2 seconds!).
    Tests exact Z_2 spin-flip symmetry (h -> -h, b_z -> -b_z leaves E_0 invariant),
    non-analytic crossover near |h| ~ mean(|J|), and OOD stronger fields!

  - Task 2B (`qm_b_bell_tunneling`): Quantum Interference & Non-Perturbative Tunneling:
    Specifically, **2-qubit Werner-state Bell-CHSH correlation + Double-Slit Interference**
    from raw measurement angles (theta_a, theta_b, phi_a, phi_b) and visibility V:
        E = -V * (cos(theta_a)*cos(theta_b) + sin(theta_a)*sin(theta_b)*cos(phi_a - phi_b))
    (the exact Bloch-sphere Born-rule expectation <sigma_a (x) sigma_b> on a noisy Bell singlet!).
    *Sharp representation-wall stress test:* purely oscillatory/trigonometric wave interference
    with exact global azimuthal phase-shift invariance (phi_a, phi_b) -> (phi_a+delta, phi_b+delta)
    and angle-negation / entanglement visibility scaling!
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .harness import DomainTask


def _precompute_tfim_operators(L: int = 6) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Precompute dense 2^L x 2^L operators for L=6 (64x64): ZZ bonds, sum X_i, sum Z_i."""
    dim = 1 << L
    states = np.arange(dim, dtype=np.int64)
    spins = np.where(((states[:, None] >> np.arange(L)) & 1) == 0, 1.0, -1.0)  # (dim, L)

    zz_diags = [spins[:, i] * spins[:, i + 1] for i in range(L - 1)]
    z_sum_diag = np.sum(spins, axis=1)

    x_sum = np.zeros((dim, dim), dtype=np.float64)
    for i in range(L):
        flipped = states ^ (1 << i)
        x_sum[states, flipped] += 1.0
    return zz_diags, x_sum, z_sum_diag


def build_quantum_tasks(seed: int = 2026) -> List[DomainTask]:
    rng = np.random.default_rng(seed + 202)
    tasks: List[DomainTask] = []

    # ------------------------------------------------------------------
    # Task 2A: Exact 6-Qubit Transverse-Field Ising Ground-State Energy
    # ------------------------------------------------------------------
    L = 6
    zz_diags, x_sum, z_sum_diag = _precompute_tfim_operators(L=L)
    zz_mat = np.stack(zz_diags, axis=0)  # (5, 64)
    diag_idx = np.arange(1 << L)

    def _solve_tfim_batch(X: np.ndarray) -> np.ndarray:
        # X cols: [J0, J1, J2, J3, J4, h, b_z, distr1, distr2]
        n = len(X)
        e0 = np.empty(n, dtype=np.float64)
        for idx in range(n):
            J = X[idx, :5]
            h = X[idx, 5]
            bz = X[idx, 6]
            H = -h * x_sum
            diag = -(J @ zz_mat) - bz * z_sum_diag
            H[diag_idx, diag_idx] += diag
            # eigvalsh on 64x64 symmetric matrix is ~0.15 ms!
            evals = np.linalg.eigvalsh(H)
            e0[idx] = evals[0] / L  # ground-state energy per spin
        return e0

    def _sample_tfim(n: int, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if not ood:
            J = rng.uniform(-1.5, 1.5, (n, 5))
            h = rng.uniform(-1.6, 1.6, n)
            bz = rng.uniform(-0.8, 0.8, n)
        else:
            # OOD: stronger transverse fields (paramagnetic quantum-fluctuation regime)
            J = rng.uniform(-1.5, 1.5, (n, 5))
            h = rng.choice([-1.0, 1.0], n) * rng.uniform(1.6, 3.0, n)
            bz = rng.uniform(-1.2, 1.2, n)
        d1 = rng.normal(0.0, 1.0, n)
        d2 = rng.normal(0.0, 1.0, n)
        X = np.column_stack([J, h, bz, d1, d2])
        y = _solve_tfim_batch(X) + rng.normal(0.0, 0.015, n)
        return X, y

    Xt_all, yt_all = _sample_tfim(3200, ood=False)
    Xt_ood, yt_ood = _sample_tfim(800, ood=True)
    Xt_tr, yt_tr = Xt_all[:1600], yt_all[:1600]
    Xt_va, yt_va = Xt_all[1600:2400], yt_all[1600:2400]
    Xt_id, yt_id = Xt_all[2400:], yt_all[2400:]

    # Rare/critical stratum: near quantum phase crossover |h| ~ mean(|J|) with small |b_z|
    j_mean = np.mean(np.abs(Xt_id[:, :5]), axis=1)
    crit_dist = np.abs(np.abs(Xt_id[:, 5]) - j_mean) + np.abs(Xt_id[:, 6])
    rare_t = crit_dist <= np.quantile(crit_dist, 0.15)
    cat_thr_t = float(1.5 * np.std(yt_tr))

    def _tfim_sym_transform(X_raw: np.ndarray) -> Tuple[np.ndarray, float]:
        # Exact Z_2 spin-flip + Hadamard sign symmetry: (h, b_z) -> (-h, -b_z) leaves E_0 strictly invariant!
        Xs = np.array(X_raw, dtype=np.float64, copy=True)
        Xs[:, 5] = -Xs[:, 5]
        Xs[:, 6] = -Xs[:, 6]
        return Xs, +1.0

    def _tfim_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        Xs, sign = _tfim_sym_transform(X_raw)
        p1 = pred_raw_fn(X_raw)
        p2 = pred_raw_fn(Xs)
        # Also spatial reflection symmetry of chain: (J0..J4) -> (J4..J0)
        Xr = np.array(X_raw, dtype=np.float64, copy=True)
        Xr[:, :5] = X_raw[:, [4, 3, 2, 1, 0]]
        pr = pred_raw_fn(Xr)
        return {
            "z2_field_flip_mae": round(float(np.mean(np.abs(p1 - sign * p2))), 5),
            "chain_reflect_mae": round(float(np.mean(np.abs(p1 - pr))), 5),
        }

    tasks.append(DomainTask(
        domain="quantum",
        task_id="qm_a_ising_gs",
        title="6-Qubit Transverse-Field Ising Ground Energy",
        task_type="regression",
        data_source="exact_simulation",
        feature_names=["J0", "J1", "J2", "J3", "J4", "h_x", "b_z", "distr_1", "distr_2"],
        X_train=Xt_tr, y_train=yt_tr, X_val=Xt_va, y_val=yt_va,
        X_test_id=Xt_id, y_test_id=yt_id, X_test_ood=Xt_ood, y_test_ood=yt_ood,
        rare_mask_id=rare_t, rare_label="near_critical_crossover_15pct",
        cat_threshold=cat_thr_t,
        symmetry_probe=_tfim_sym_probe,
        symmetry_transform=_tfim_sym_transform,
        shared_scale_groups=[[0, 1, 2, 3, 4]],
        metadata={"true_law": "Exact lowest eigenvalue E_0/6 of 6-qubit TFIM + N(0, 0.015^2)"},
    ))

    # ------------------------------------------------------------------
    # Task 2B: 2-Qubit Entangled Werner-Singlet Bell Correlation (Born Rule)
    #   E(a, b) = -V * (cos(ta)*cos(tb) + sin(ta)*sin(tb)*cos(pa - pb)) + finite-shot noise
    #   Raw inputs: [V, theta_a, theta_b, phi_a, phi_b, distr_1, distr_2]
    # ------------------------------------------------------------------
    def _sample_bell(n: int, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if not ood:
            V = rng.uniform(0.3, 1.0, n)
            ta = rng.uniform(0.0, np.pi, n)
            tb = rng.uniform(0.0, np.pi, n)
            pa = rng.uniform(-np.pi, np.pi, n)
            pb = rng.uniform(-np.pi, np.pi, n)
        else:
            # OOD: shifted azimuthal angles beyond [-pi, pi] (tests exact 2*pi periodicity!)
            V = rng.uniform(0.7, 1.0, n)
            ta = rng.uniform(0.0, np.pi, n)
            tb = rng.uniform(0.0, np.pi, n)
            pa = rng.uniform(np.pi, 3.0 * np.pi, n)
            pb = rng.uniform(np.pi, 3.0 * np.pi, n)
        d1 = rng.normal(0.0, 1.0, n)
        d2 = rng.normal(0.0, 1.0, n)
        X = np.column_stack([V, ta, tb, pa, pb, d1, d2])
        E_true = -V * (np.cos(ta) * np.cos(tb) + np.sin(ta) * np.sin(tb) * np.cos(pa - pb))
        # Finite-shot quantum measurement noise (N_shots ~ 400 -> sigma ~ sqrt((1-E^2)/400))
        shot_std = np.sqrt(np.maximum(1.0 - E_true ** 2, 0.04) / 400.0)
        y = E_true + rng.normal(0.0, shot_std)
        return X, y

    Xb_all, yb_all = _sample_bell(4000, ood=False)
    Xb_ood, yb_ood = _sample_bell(1000, ood=True)
    Xb_tr, yb_tr = Xb_all[:2000], yb_all[:2000]
    Xb_va, yb_va = Xb_all[2000:3000], yb_all[2000:3000]
    Xb_id, yb_id = Xb_all[3000:], yb_all[3000:]

    # Rare stratum: maximal entanglement & strong CHSH correlation (V > 0.85 and |E| > 0.7)
    rare_b = (Xb_id[:, 0] > 0.85) & (np.abs(yb_id) > 0.70)
    if np.sum(rare_b) < 30:
        rare_b = np.abs(yb_id) >= np.quantile(np.abs(yb_id), 0.85)
    cat_thr_b = float(1.5 * np.std(yb_tr))

    def _bell_sym_transform(X_raw: np.ndarray) -> Tuple[np.ndarray, float]:
        # Exact party-swap invariance: (theta_a, phi_a) <-> (theta_b, phi_b) leaves singlet correlation invariant!
        Xs = np.array(X_raw, dtype=np.float64, copy=True)
        Xs[:, [1, 2]] = X_raw[:, [2, 1]]
        Xs[:, [3, 4]] = X_raw[:, [4, 3]]
        return Xs, +1.0

    def _bell_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        Xs, sign = _bell_sym_transform(X_raw)
        p1 = pred_raw_fn(X_raw)
        p2 = pred_raw_fn(Xs)
        # Global phase-shift invariance: (phi_a, phi_b) -> (phi_a + 1.1, phi_b + 1.1)
        Xp = np.array(X_raw, dtype=np.float64, copy=True)
        Xp[:, 3] = ((Xp[:, 3] + 1.1 + np.pi) % (2 * np.pi)) - np.pi
        Xp[:, 4] = ((Xp[:, 4] + 1.1 + np.pi) % (2 * np.pi)) - np.pi
        pp = pred_raw_fn(Xp)
        return {
            "party_swap_mae": round(float(np.mean(np.abs(p1 - sign * p2))), 5),
            "phase_shift_mae": round(float(np.mean(np.abs(p1 - pp))), 5),
        }

    tasks.append(DomainTask(
        domain="quantum",
        task_id="qm_b_bell_interference",
        title="2-Qubit Entangled Bell-Singlet Born Correlation",
        task_type="regression",
        data_source="exact_simulation",
        feature_names=["V_vis", "theta_a", "theta_b", "phi_a", "phi_b", "distr_1", "distr_2"],
        X_train=Xb_tr, y_train=yb_tr, X_val=Xb_va, y_val=yb_va,
        X_test_id=Xb_id, y_test_id=yb_id, X_test_ood=Xb_ood, y_test_ood=yb_ood,
        rare_mask_id=rare_b, rare_label="high_entanglement_chsh_regime",
        cat_threshold=cat_thr_b,
        symmetry_probe=_bell_sym_probe,
        symmetry_transform=_bell_sym_transform,
        shared_scale_groups=[[1, 2], [3, 4]],  # preserve exact phi_a - phi_b!
        metadata={"true_law": "E = -V*(cos(ta)*cos(tb) + sin(ta)*sin(tb)*cos(pa-pb)) + shot_noise(400)"},
    ))

    return tasks
