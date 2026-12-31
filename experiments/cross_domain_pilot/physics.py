"""Domain 1: Classical / Newtonian Physics Measurements -> Laws.

Two compact measurement datasets (N ~ 4,000 each) with realistic sensor noise,
distractor channels, strict OOD extrapolation boxes, and exact physical symmetry probes:

  - Task 1A (`phys_a_mechanics`): Noisy experimental measurements of a 1D mechanical system
    (mass m, position x, velocity v, spring stiffness k, linear damping gamma, quadratic drag c_d,
    plus 3 uninformative sensor distractors) -> net force / mechanical energy law:
        E_mech = 0.5 * m * v^2 + 0.5 * k * x^2 + m * g * h - c_drag * v * |v| * x_sign_term
    Actually let's use exact **Newtonian Force Measurement** F = -k*x - gamma*v - c_d*v*|v| + m*a_ext
    OR **Mechanical Energy & Nonlinear Drag Force** where `pair_prod`, `square`, and `pos_part_prod`
    are directly in-reach for SAN (exact F = -k*x - gamma*v - c_d*v*|v| + alpha*m*g + noise)!
    Wait: v*|v| = max(0, v)*v - max(0, -v)*v = pos_part_prod(v, v) - neg_part_prod(v, v) -> exact!
    And k*x, gamma*v, m*g are exact bilinear/linear terms!

  - Task 1B (`phys_b_gravity`): Noisy 2-body Newtonian gravitational force magnitude
    F = G * m1 * m2 / ((x1 - x2)^2 + (y1 - y2)^2) from raw Cartesian positions (x1, y1, x2, y2),
    masses (m1, m2), plus 2 distractors.
    *Sharp representation-wall stress test:* in raw Cartesian space, current SAN lacks division,
    inverse powers, and Euclidean norm, while exact mass-swap (m1 <-> m2) and translation/reflection
    symmetries hold!
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .harness import DomainTask


def build_physics_tasks(seed: int = 2026) -> List[DomainTask]:
    rng = np.random.default_rng(seed + 101)
    tasks: List[DomainTask] = []

    # ------------------------------------------------------------------
    # Task 1A: Noisy Newtonian Force Measurements (Hooke + Quadratic Drag + Gravity)
    #   F_meas = -k*x - gamma*v - c_d * v * |v| + 0.6 * m * sin_slope + eps
    #   (sin_slope = ramp tilt u in [-1, 1]; exact bilinear + signed quadratic drag!)
    # ------------------------------------------------------------------
    def _sample_mech(n: int, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if not ood:
            m = rng.uniform(0.5, 3.0, n)
            x = rng.uniform(-2.0, 2.0, n)
            v = rng.uniform(-2.5, 2.5, n)
            k = rng.uniform(0.5, 3.0, n)
            gamma = rng.uniform(0.1, 1.2, n)
            c_d = rng.uniform(0.1, 0.8, n)
            tilt = rng.uniform(-1.0, 1.0, n)
        else:
            # OOD extrapolation: larger speeds & displacements (nonlinear drag dominates!)
            m = rng.uniform(2.5, 5.0, n)
            x = rng.uniform(-3.5, 3.5, n)
            v = rng.choice([-1.0, 1.0], n) * rng.uniform(2.5, 4.2, n)
            k = rng.uniform(1.0, 3.5, n)
            gamma = rng.uniform(0.2, 1.4, n)
            c_d = rng.uniform(0.2, 1.0, n)
            tilt = rng.uniform(-1.0, 1.0, n)
        # 3 uninformative sensor distractors (temp, pressure, humidity)
        d1 = rng.normal(0.0, 1.0, n)
        d2 = rng.normal(0.0, 1.0, n)
        d3 = rng.normal(0.0, 1.0, n)
        X = np.column_stack([m, x, v, k, gamma, c_d, tilt, d1, d2, d3])
        # Exact Newtonian force law (g = 2.0 in scaled lab units)
        F_true = -k * x - gamma * v - c_d * v * np.abs(v) + 2.0 * m * tilt
        # Realistic sensor noise (~5% of ID std)
        noise = rng.normal(0.0, 0.25, n)
        y = F_true + noise
        return X, y

    X_all, y_all = _sample_mech(4000, ood=False)
    X_ood, y_ood = _sample_mech(1000, ood=True)
    # 50% train (2000), 25% val (1000), 25% test_id (1000)
    X_tr, y_tr = X_all[:2000], y_all[:2000]
    X_va, y_va = X_all[2000:3000], y_all[2000:3000]
    X_id, y_id = X_all[3000:], y_all[3000:]

    # Rare/tail stratum: high nonlinear quadratic-drag tail (|c_d * v * |v|| top 15%)
    drag_mag = np.abs(X_id[:, 5] * X_id[:, 2] * np.abs(X_id[:, 2]))
    rare_id = drag_mag >= np.quantile(drag_mag, 0.85)
    cat_thr = float(1.5 * np.std(y_tr))

    def _mech_sym_transform(X_raw: np.ndarray) -> Tuple[np.ndarray, float]:
        # Parity reversal (x, v, tilt) -> (-x, -v, -tilt) strictly negates force F -> -F!
        Xs = np.array(X_raw, dtype=np.float64, copy=True)
        Xs[:, 1] = -Xs[:, 1]
        Xs[:, 2] = -Xs[:, 2]
        Xs[:, 6] = -Xs[:, 6]
        return Xs, -1.0

    def _mech_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        Xs, sign = _mech_sym_transform(X_raw)
        p1 = pred_raw_fn(X_raw)
        p2 = pred_raw_fn(Xs)
        viol = np.abs(p1 - sign * p2)
        return {
            "parity_antisym_mae": round(float(np.mean(viol)), 5),
            "parity_antisym_max": round(float(np.max(viol)), 5),
        }

    tasks.append(DomainTask(
        domain="physics",
        task_id="phys_a_mechanics",
        title="Newtonian Force Law (Hooke + Drag + Ramp)",
        task_type="regression",
        data_source="exact_simulation",
        feature_names=["m", "x", "v", "k", "gamma", "c_d", "tilt", "distr_T", "distr_P", "distr_H"],
        X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
        X_test_id=X_id, y_test_id=y_id, X_test_ood=X_ood, y_test_ood=y_ood,
        rare_mask_id=rare_id, rare_label="high_quadratic_drag_tail_15pct",
        cat_threshold=cat_thr,
        symmetry_probe=_mech_sym_probe,
        symmetry_transform=_mech_sym_transform,
        metadata={"true_law": "F = -k*x - gamma*v - c_d*v*|v| + 2*m*tilt + N(0, 0.25^2)"},
    ))

    # ------------------------------------------------------------------
    # Task 1B: 2-Body Newtonian Gravity from Raw Cartesian Coordinates
    #   F = G * m1 * m2 / ((x1 - x2)^2 + (y1 - y2)^2), G = 1.0
    #   Target: F (raw force magnitude, heavy-tailed inverse-square!)
    # ------------------------------------------------------------------
    def _sample_grav(n: int, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        while len(ys) < n:
            batch = n * 2
            if not ood:
                m1 = rng.uniform(0.5, 3.0, batch)
                m2 = rng.uniform(0.5, 3.0, batch)
                x1 = rng.uniform(-2.0, 2.0, batch)
                y1 = rng.uniform(-2.0, 2.0, batch)
                x2 = rng.uniform(-2.0, 2.0, batch)
                y2 = rng.uniform(-2.0, 2.0, batch)
                r2 = (x1 - x2) ** 2 + (y1 - y2) ** 2
                keep = (r2 >= 0.64) & (r2 <= 12.0)  # r in [0.8, ~3.46]
            else:
                # OOD: heavier masses (3..5) and closer approaches r in [0.55, 0.85] OR wider orbits
                m1 = rng.uniform(2.5, 4.5, batch)
                m2 = rng.uniform(2.5, 4.5, batch)
                x1 = rng.uniform(-2.5, 2.5, batch)
                y1 = rng.uniform(-2.5, 2.5, batch)
                x2 = rng.uniform(-2.5, 2.5, batch)
                y2 = rng.uniform(-2.5, 2.5, batch)
                r2 = (x1 - x2) ** 2 + (y1 - y2) ** 2
                keep = (r2 >= 0.64) & (r2 <= 14.0)
            m1, m2, x1, y1, x2, y2, r2 = m1[keep], m2[keep], x1[keep], y1[keep], x2[keep], y2[keep], r2[keep]
            d1 = rng.normal(0.0, 1.0, len(m1))
            d2 = rng.normal(0.0, 1.0, len(m1))
            F = (m1 * m2) / r2 + rng.normal(0.0, 0.05, len(m1))
            X_b = np.column_stack([m1, m2, x1, y1, x2, y2, d1, d2])
            xs.append(X_b)
            ys.append(F)
        X_out = np.vstack(xs)[:n]
        y_out = np.concatenate(ys)[:n]
        return X_out, y_out

    Xg_all, yg_all = _sample_grav(4000, ood=False)
    Xg_ood, yg_ood = _sample_grav(1000, ood=True)
    Xg_tr, yg_tr = Xg_all[:2000], yg_all[:2000]
    Xg_va, yg_va = Xg_all[2000:3000], yg_all[2000:3000]
    Xg_id, yg_id = Xg_all[3000:], yg_all[3000:]

    r2_id = (Xg_id[:, 2] - Xg_id[:, 4]) ** 2 + (Xg_id[:, 3] - Xg_id[:, 5]) ** 2
    rare_g = r2_id <= np.quantile(r2_id, 0.15)  # Close-approach inverse-square spike!
    cat_thr_g = float(1.5 * np.std(yg_tr))

    def _grav_sym_transform(X_raw: np.ndarray) -> Tuple[np.ndarray, float]:
        # Exact body-swap invariance: (m1, x1, y1) <-> (m2, x2, y2) leaves F invariant!
        Xs = np.array(X_raw, dtype=np.float64, copy=True)
        Xs[:, [0, 1]] = X_raw[:, [1, 0]]
        Xs[:, [2, 4]] = X_raw[:, [4, 2]]
        Xs[:, [3, 5]] = X_raw[:, [5, 3]]
        return Xs, +1.0

    def _grav_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        Xs, sign = _grav_sym_transform(X_raw)
        p1 = pred_raw_fn(X_raw)
        p2 = pred_raw_fn(Xs)
        # Also test translation invariance: shift both bodies by (+1.0, -0.7)
        Xt = np.array(X_raw, dtype=np.float64, copy=True)
        Xt[:, 2] += 1.0
        Xt[:, 4] += 1.0
        Xt[:, 3] -= 0.7
        Xt[:, 5] -= 0.7
        p_tr = pred_raw_fn(Xt)
        return {
            "body_swap_mae": round(float(np.mean(np.abs(p1 - sign * p2))), 5),
            "translation_shift_mae": round(float(np.mean(np.abs(p1 - p_tr))), 5),
        }

    tasks.append(DomainTask(
        domain="physics",
        task_id="phys_b_gravity",
        title="2-Body Newtonian Gravity (Raw Cartesian 1/r^2)",
        task_type="regression",
        data_source="exact_simulation",
        feature_names=["m1", "m2", "x1", "y1", "x2", "y2", "distr_1", "distr_2"],
        X_train=Xg_tr, y_train=yg_tr, X_val=Xg_va, y_val=yg_va,
        X_test_id=Xg_id, y_test_id=yg_id, X_test_ood=Xg_ood, y_test_ood=yg_ood,
        rare_mask_id=rare_g, rare_label="close_approach_15pct",
        cat_threshold=cat_thr_g,
        symmetry_probe=_grav_sym_probe,
        symmetry_transform=_grav_sym_transform,
        shared_scale_groups=[[0, 1], [2, 3, 4, 5]],  # preserve exact dx = x1-x2 and m1,m2 scale!
        metadata={"true_law": "F = m1*m2 / ((x1-x2)^2 + (y1-y2)^2) + N(0, 0.05^2)"},
    ))

    return tasks
