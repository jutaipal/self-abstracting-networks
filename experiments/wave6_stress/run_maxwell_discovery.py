"""Can SAN Discover Maxwell's Equations, the Displacement Current, Speed of Light c, and Lorentz Force?

Zero-hint electromagnetic field discovery test (`experiments/wave6_stress/run_maxwell_discovery.py`):
Generates physically exact 3D+1D electromagnetic fields (superposition of exact propagating EM waves
at c = 2.50, localized Gaussian electrostatic charges, and time-varying magnetostatic/dynamic currents)
with non-trivial physical constants (eps0 = 0.80, mu0 = 0.20 => c = 1/sqrt(mu0*eps0) = 2.500),
estimates local spatial & temporal partial derivatives by centered finite differences, and asks
blind `SANSession` + zero-label `ImplicitInvariantDiscoverer` to recover all four Maxwell equations,
Maxwell's 1861 displacement current, the Lorentz force, and the wave dispersion relation—with
strict random-field null controls!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from san.hasa import ImplicitInvariantDiscoverer
from san.session import SANSession, SessionBudget

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "wave6_stress"
OUT.mkdir(parents=True, exist_ok=True)

EPS0 = 0.80
MU0 = 0.20
C_TRUE = 1.0 / math.sqrt(MU0 * EPS0)  # Exact c = 2.5000!


def eval_exact_em_fields(pts: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact analytical 3D+1D EM field (E, B) obeying ALL 4 Maxwell equations identically!
    Combines:
      1. 3 propagating plane EM waves with exact omega = c * |k|, B = (k x E) / omega
      2. 2 localized Gaussian electrostatic potentials phi(r) -> E_stat = -grad(phi) (rho != 0)
      3. 1 localized time-varying magnetic vector potential A(r, t) -> B = curl(A), E = -dA/dt
         (automatically guarantees div(B) = 0 and Faraday's law curl(E) = -dB/dt identically,
         while giving rich non-zero J = (1/mu0)*curl(B) - eps0*dE/dt AND displacement current!)
    """
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    n = len(x)
    E = np.zeros((n, 3), dtype=np.float64)
    B = np.zeros((n, 3), dtype=np.float64)

    # 1. Propagating EM waves (exact vacuum solutions: div E = 0, div B = 0, J = 0, dE/dt != 0!)
    waves = [
        (np.array([1.2, 0.0, 0.0]), np.array([0.0, 1.4, 0.6]), 0.3),
        (np.array([0.0, 0.9, 0.7]), np.array([1.1, 0.0, 0.0]), 1.1),
        (np.array([0.6, -0.8, 0.5]), np.array([0.8, 0.6, 0.0]), 2.2),
    ]
    for k_vec, E0, ph0 in waves:
        # Ensure transverse k . E0 = 0
        E0_t = E0 - (np.dot(E0, k_vec) / np.dot(k_vec, k_vec)) * k_vec
        omega = C_TRUE * float(np.linalg.norm(k_vec))
        phase = k_vec[0] * x + k_vec[1] * y + k_vec[2] * z - omega * t + ph0
        c_ph = np.cos(phase)
        B0 = np.cross(k_vec, E0_t) / omega
        E += c_ph[:, None] * E0_t[None, :]
        B += c_ph[:, None] * B0[None, :]

    # 2. Localized electrostatic Gaussian potentials phi(r) = A * exp(-|r - r0|^2 / (2 s^2))
    #    E_stat = -grad(phi) = A * (r - r0) / s^2 * exp(...)
    charges = [
        (np.array([0.7, -0.5, 0.3]), 2.4, 0.9),
        (np.array([-0.8, 0.6, -0.4]), -1.9, 1.1),
    ]
    for r0, amp, sig in charges:
        dx, dy, dz = x - r0[0], y - r0[1], z - r0[2]
        r2 = dx * dx + dy * dy + dz * dz
        g = amp * np.exp(-0.5 * r2 / (sig * sig)) / (sig * sig)
        E[:, 0] += g * dx
        E[:, 1] += g * dy
        E[:, 2] += g * dz

    # 3. Localized time-varying vector potential A(r, t) = [Ax, Ay, Az] * cos(w_a * t)
    #    Choose Ax = exp(-r^2/2) * y, Ay = -exp(-r^2/2) * x, Az = exp(-r^2/2) * (x - y)
    #    Then B = curl(A) (div B = 0 identically!), E_ind = -dA/dt (curl E_ind = -dB/dt identically!)
    w_a = 1.7
    r2 = x * x + y * y + z * z
    g0 = np.exp(-0.45 * r2)
    ct = np.cos(w_a * t)
    st = np.sin(w_a * t)
    # A = [g0 * y, -g0 * x, g0 * (0.8*x - 0.6*y)] * ct
    # E_ind = -dA/dt = +w_a * st * [g0 * y, -g0 * x, g0 * (0.8*x - 0.6*y)]
    E[:, 0] += 1.5 * w_a * st * (g0 * y)
    E[:, 1] += 1.5 * w_a * st * (-g0 * x)
    E[:, 2] += 1.5 * w_a * st * (g0 * (0.8 * x - 0.6 * y))
    # Exact analytical curl(A) = [dAz/dy - dAy/dz, dAx/dz - dAz/dx, dAy/dx - dAx/dy]
    dg_dx = -0.9 * x * g0
    dg_dy = -0.9 * y * g0
    dg_dz = -0.9 * z * g0
    dAz_dy = dg_dy * (0.8 * x - 0.6 * y) - 0.6 * g0
    dAy_dz = -dg_dz * x
    dAx_dz = dg_dz * y
    dAz_dx = dg_dx * (0.8 * x - 0.6 * y) + 0.8 * g0
    dAy_dx = -dg_dx * x - g0
    dAx_dy = dg_dy * y + g0
    B[:, 0] += 1.5 * ct * (dAz_dy - dAy_dz)
    B[:, 1] += 1.5 * ct * (dAx_dz - dAz_dx)
    B[:, 2] += 1.5 * ct * (dAy_dx - dAx_dy)
    return E, B


def sample_em_dataset(n: int, seed: int, *, ood: bool = False, noise: float = 0.01) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    box = 2.6 if ood else 1.5
    pts = rng.uniform(-box, box, (n, 3))
    t = rng.uniform(3.0, 7.0, n) if ood else rng.uniform(0.0, 3.0, n)
    E, B = eval_exact_em_fields(pts, t)

    # Centered finite-difference space & time derivatives (sensor stencil h = 1e-4)
    h = 1e-4
    dE = np.zeros((n, 3, 3), dtype=np.float64)  # dE[:, comp, axis]
    dB = np.zeros((n, 3, 3), dtype=np.float64)
    for ax in range(3):
        dp = np.zeros_like(pts)
        dp[:, ax] = h
        Ep, Bp = eval_exact_em_fields(pts + dp, t)
        Em, Bm = eval_exact_em_fields(pts - dp, t)
        dE[:, :, ax] = (Ep - Em) / (2.0 * h)
        dB[:, :, ax] = (Bp - Bm) / (2.0 * h)
    Et_p, Bt_p = eval_exact_em_fields(pts, t + h)
    Et_m, Bt_m = eval_exact_em_fields(pts, t - h)
    dE_dt = (Et_p - Et_m) / (2.0 * h)
    dB_dt = (Bt_p - Bt_m) / (2.0 * h)

    # Exact physical sources rho & J from Maxwell's equations
    div_E = dE[:, 0, 0] + dE[:, 1, 1] + dE[:, 2, 2]
    div_B = dB[:, 0, 0] + dB[:, 1, 1] + dB[:, 2, 2]
    curl_E = np.column_stack([
        dE[:, 2, 1] - dE[:, 1, 2],
        dE[:, 0, 2] - dE[:, 2, 0],
        dE[:, 1, 0] - dE[:, 0, 1],
    ])
    curl_B = np.column_stack([
        dB[:, 2, 1] - dB[:, 1, 2],
        dB[:, 0, 2] - dB[:, 2, 0],
        dB[:, 1, 0] - dB[:, 0, 1],
    ])
    rho = EPS0 * div_E
    J = (1.0 / MU0) * curl_B - EPS0 * dE_dt

    # Verify numerical exactness of Maxwell generator
    assert float(np.max(np.abs(div_B))) < 1e-6
    assert float(np.max(np.abs(curl_E + dB_dt))) < 1e-6

    # Build rich 28-column sensor table with realistic measurement noise + 2 distractors
    cols = []
    names = []
    for c_i, cn in enumerate(("x", "y", "z")):
        cols.append(E[:, c_i]); names.append(f"E{cn}")
    for c_i, cn in enumerate(("x", "y", "z")):
        cols.append(B[:, c_i]); names.append(f"B{cn}")
    for c_i, cn in enumerate(("x", "y", "z")):
        for a_i, an in enumerate(("x", "y", "z")):
            cols.append(dE[:, c_i, a_i]); names.append(f"dE{cn}_d{an}")
    for c_i, cn in enumerate(("x", "y", "z")):
        for a_i, an in enumerate(("x", "y", "z")):
            cols.append(dB[:, c_i, a_i]); names.append(f"dB{cn}_d{an}")
    for c_i, cn in enumerate(("x", "y", "z")):
        cols.append(dE_dt[:, c_i]); names.append(f"dE{cn}_dt")
    for c_i, cn in enumerate(("x", "y", "z")):
        cols.append(dB_dt[:, c_i]); names.append(f"dB{cn}_dt")
    for c_i, cn in enumerate(("x", "y", "z")):
        cols.append(J[:, c_i]); names.append(f"J{cn}")
    cols.append(rho); names.append("rho")
    cols.append(rng.normal(0, 1, n)); names.append("distr0")
    cols.append(rng.normal(0, 1, n)); names.append("distr1")

    X = np.column_stack(cols)
    if noise > 0.0:
        X = X + rng.normal(0.0, noise, X.shape)
    return {"X": X, "names": names, "curl_B": curl_B, "E": E, "B": B, "rho": rho, "J": J, "dE_dt": dE_dt, "dB_dt": dB_dt}


def _fmt_rules(sess: SANSession, names: list[str]) -> list[str]:
    out = []
    for sp, w in zip(sess.active_features, sess.weights_):
        nm = sp.feature_id
        for i in range(len(names) - 1, -1, -1):
            nm = nm.replace(f"_{i}_", f"_{names[i]}_")
            if nm.endswith(f"_{i}"):
                nm = nm[: -(len(str(i)) + 1)] + f"_{names[i]}"
        out.append(f"{w:+.4f}*{nm}")
    return out


def main() -> None:
    t0 = time.perf_counter()
    tr = sample_em_dataset(700, seed=7001, ood=False, noise=0.01)
    va = sample_em_dataset(350, seed=7002, ood=False, noise=0.01)
    te = sample_em_dataset(400, seed=7003, ood=True, noise=0.0)
    names = tr["names"]
    idx_of = {nm: i for i, nm in enumerate(names)}
    res: Dict[str, Any] = {"true_constants": {"eps0": EPS0, "mu0": MU0, "c": C_TRUE, "mu0_eps0": round(MU0 * EPS0, 4)}}

    # -----------------------------------------------------------------------
    # M1: Gauss's Law for Electricity (rho = eps0 * (dEx/dx + dEy/dy + dEz/dz))
    # -----------------------------------------------------------------------
    # Candidate pool: ALL 26 field/derivative/distractor columns (excluding rho & J & dE_dt)
    m1_cols = [i for i, nm in enumerate(names) if nm not in ("rho", "Jx", "Jy", "Jz", "dEx_dt", "dEy_dt", "dEz_dt", "dBx_dt", "dBy_dt", "dBz_dt")]
    m1_names = [names[i] for i in m1_cols]
    s1 = SANSession(
        tr["X"][:, m1_cols], tr["X"][:, idx_of["rho"]],
        va["X"][:, m1_cols], va["X"][:, idx_of["rho"]],
        feature_names=m1_names,
        strategy={"interaction_order": 1, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=8), seed=7101,
    )
    s1.run()
    res["M1_Gauss_Electricity"] = {
        "n_candidate_cols": len(m1_cols),
        "discovered_rules": _fmt_rules(s1, m1_names),
        "ood_r2": round(float(s1.evaluate_test(te["X"][:, m1_cols], te["rho"])["r2"]), 5),
        "true_eq": f"rho = +{EPS0:.2f}*dEx_dx +{EPS0:.2f}*dEy_dy +{EPS0:.2f}*dEz_dz",
    }

    # -----------------------------------------------------------------------
    # M2: Gauss's Law for Magnetism (div B = 0 — "No Magnetic Monopoles"!)
    #     Blind ZERO-LABEL `ImplicitInvariantDiscoverer` on all 9 dB_i/dx_j + 2 distractors!
    # -----------------------------------------------------------------------
    m2_cols = [idx_of[f"dB{c}_d{a}"] for c in ("x", "y", "z") for a in ("x", "y", "z")] + [idx_of["distr0"], idx_of["distr1"]]
    m2_names = [names[i] for i in m2_cols]
    disc = ImplicitInvariantDiscoverer(min_confirm_r2=0.95, max_rounds=6, rich_primitives=False, seed=7102)
    invs_b = disc.discover(tr["X"][:, m2_cols], va["X"][:, m2_cols], X_test=te["X"][:, m2_cols], feature_names=m2_names)
    res["M2_Gauss_Magnetism_Blind_Zero_Label"] = {
        "n_candidate_cols": len(m2_cols),
        "n_invariants_found": len(invs_b),
        "top_equation": invs_b[0].equation_str if invs_b else None,
        "ood_r2": invs_b[0].test_r2 if invs_b else None,
        "true_eq": "dBx_dx = -1.0000*dBy_dy -1.0000*dBz_dz  (i.e. div B = 0)",
    }

    # -----------------------------------------------------------------------
    # M3: Faraday's Law of Induction (dBz/dt = dEx/dy - dEy/dx)
    # -----------------------------------------------------------------------
    m3_cols = [i for i, nm in enumerate(names) if nm not in ("dBx_dt", "dBy_dt", "dBz_dt", "rho", "Jx", "Jy", "Jz")]
    m3_names = [names[i] for i in m3_cols]
    s3 = SANSession(
        tr["X"][:, m3_cols], tr["X"][:, idx_of["dBz_dt"]],
        va["X"][:, m3_cols], va["X"][:, idx_of["dBz_dt"]],
        feature_names=m3_names,
        strategy={"interaction_order": 1, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=8), seed=7103,
    )
    s3.run()
    res["M3_Faraday_Induction"] = {
        "n_candidate_cols": len(m3_cols),
        "discovered_rules": _fmt_rules(s3, m3_names),
        "ood_r2": round(float(s3.evaluate_test(te["X"][:, m3_cols], te["dB_dt"][:, 2])["r2"]), 5),
        "true_eq": "dBz_dt = +1.0000*dEx_dy -1.0000*dEy_dx",
    }

    # -----------------------------------------------------------------------
    # M4: Ampere-Maxwell Law & MAXWELL'S 1861 DISPLACEMENT CURRENT!
    #     Predict (curl B)_z = dBy/dx - dBx/dy from ALL fields, currents J, dE/dt, dB/dt, rho, distractors!
    #     Compare Pre-Maxwell Ampere (without dE/dt) vs Full Maxwell (with dE/dt) in MDL bits,
    #     AND extract the speed of light c = 1 / sqrt(mu0 * eps0)!
    # -----------------------------------------------------------------------
    m4_cols = [i for i, nm in enumerate(names) if not nm.startswith("dB")]
    m4_names = [names[i] for i in m4_cols]
    y4_tr = tr["X"][:, idx_of["dBy_dx"]] - tr["X"][:, idx_of["dBx_dy"]]
    y4_va = va["X"][:, idx_of["dBy_dx"]] - va["X"][:, idx_of["dBx_dy"]]
    y4_te = te["curl_B"][:, 2]
    s4 = SANSession(
        tr["X"][:, m4_cols], y4_tr,
        va["X"][:, m4_cols], y4_va,
        feature_names=m4_names,
        strategy={"interaction_order": 1, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=8), seed=7104,
    )
    s4.run()
    # Extract recovered mu0 (weight on Jz) and mu0*eps0 (weight on dEz_dt) -> implied speed of light c!
    w_map = {m4_names[sp.indices[0]]: float(w) for sp, w in zip(s4.active_features, s4.weights_) if sp.kind == "linear"}
    mu0_hat = w_map.get("Jz", 0.0)
    mu0_eps0_hat = w_map.get("dEz_dt", 0.0)
    c_hat = (1.0 / math.sqrt(mu0_eps0_hat)) if mu0_eps0_hat > 0 else None

    # Pre-Maxwell Ampere ablation (forbidding dE/dt) -> measure exact MDL bits won by displacement current!
    m4_pre_cols = [i for i in m4_cols if not names[i].endswith("_dt")]
    s4_pre = SANSession(
        tr["X"][:, m4_pre_cols], y4_tr,
        va["X"][:, m4_pre_cols], y4_va,
        strategy={"interaction_order": 1, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=8), seed=7104,
    )
    s4_pre.run()
    mdl_pre = s4_pre.audit_validation_splits()["val_confirm_mdl_bits"]
    mdl_maxwell = s4.audit_validation_splits()["val_confirm_mdl_bits"]
    res["M4_Ampere_Maxwell_and_Speed_of_Light"] = {
        "n_candidate_cols": len(m4_cols),
        "discovered_rules": _fmt_rules(s4, m4_names),
        "ood_r2_full_maxwell": round(float(s4.evaluate_test(te["X"][:, m4_cols], y4_te)["r2"]), 5),
        "ood_r2_pre_maxwell_ampere": round(float(s4_pre.evaluate_test(te["X"][:, m4_pre_cols], y4_te)["r2"]), 5),
        "displacement_current_occam_bits_saved": round(float(mdl_pre - mdl_maxwell), 2),
        "mu0_hat": round(mu0_hat, 5),
        "mu0_eps0_hat": round(mu0_eps0_hat, 5),
        "speed_of_light_c_hat": round(c_hat, 4) if c_hat else None,
        "true_c": C_TRUE,
        "true_eq": f"(curl B)_z = +{MU0:.2f}*Jz +{MU0*EPS0:.2f}*dEz_dt  => c = {C_TRUE:.3f}",
    }

    # -----------------------------------------------------------------------
    # M5: Lorentz Force F_x = E_x + v_y*B_z - v_z*B_y  &  EM Wave Dispersion omega = c*|k|
    # -----------------------------------------------------------------------
    rng5 = np.random.default_rng(7105)
    # 5a. Lorentz force on unit-charge particles moving through (E, B)
    def _lorentz_data(n_p: int, ood_p: bool = False):
        sc = 3.0 if ood_p else 1.5
        v = rng5.uniform(-sc, sc, (n_p, 3))
        Ef = rng5.uniform(-sc, sc, (n_p, 3))
        Bf = rng5.uniform(-sc, sc, (n_p, 3))
        Fx = Ef[:, 0] + v[:, 1] * Bf[:, 2] - v[:, 2] * Bf[:, 1]
        X_l = np.hstack([v, Ef, Bf, rng5.normal(0, 1, (n_p, 2))])
        return X_l, Fx

    Xl_tr, yl_tr = _lorentz_data(700)
    Xl_va, yl_va = _lorentz_data(350)
    Xl_te, yl_te = _lorentz_data(400, ood_p=True)
    l_names = ["vx", "vy", "vz", "Ex", "Ey", "Ez", "Bx", "By", "Bz", "d0", "d1"]
    s5a = SANSession(
        Xl_tr, yl_tr + rng5.normal(0, 0.02, 700),
        Xl_va, yl_va + rng5.normal(0, 0.02, 350),
        feature_names=l_names,
        strategy={"interaction_order": 2, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=8), seed=7105,
    )
    s5a.run()

    # 5b. EM Wave Dispersion: omega^2 = c^2 * (kx^2 + ky^2 + kz^2)  OR  omega = c * |k|
    def _disp_data(n_p: int, ood_p: bool = False):
        sc = 5.0 if ood_p else 2.0
        k = rng5.uniform(-sc, sc, (n_p, 3))
        om = C_TRUE * np.linalg.norm(k, axis=1)
        return np.hstack([k, rng5.normal(0, 1, (n_p, 2))]), om

    Xd_tr, yd_tr = _disp_data(700)
    Xd_va, yd_va = _disp_data(350)
    Xd_te, yd_te = _disp_data(400, ood_p=True)
    d_names = ["kx", "ky", "kz", "d0", "d1"]
    s5b = SANSession(
        Xd_tr, yd_tr + rng5.normal(0, 0.02, 700),
        Xd_va, yd_va + rng5.normal(0, 0.02, 350),
        feature_names=d_names,
        feature_units=["k", "k", "k", "n", "n"],
        strategy={"interaction_order": 2, "rich_primitives": "on_demand", "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=8), seed=7106,
    )
    s5b.run()
    # Also blind zero-label on (kx, ky, kz, omega) -> omega^2 = c^2*(kx^2 + ky^2 + kz^2)!
    disc_w = ImplicitInvariantDiscoverer(min_confirm_r2=0.95, max_rounds=6, rich_primitives=False, seed=7107)
    X_w_tr = np.column_stack([Xd_tr[:, :3], yd_tr, Xd_tr[:, 3]])
    X_w_va = np.column_stack([Xd_va[:, :3], yd_va, Xd_va[:, 3]])
    X_w_te = np.column_stack([Xd_te[:, :3], yd_te, Xd_te[:, 3]])
    # Give omega both signs (+/- omega) so square chart tests omega^2 = c^2 * |k|^2!
    sgn_tr = rng5.choice([-1.0, 1.0], len(yd_tr))
    sgn_va = rng5.choice([-1.0, 1.0], len(yd_va))
    sgn_te = rng5.choice([-1.0, 1.0], len(yd_te))
    X_w_tr[:, 3] *= sgn_tr; X_w_va[:, 3] *= sgn_va; X_w_te[:, 3] *= sgn_te
    invs_w = disc_w.discover(X_w_tr, X_w_va, X_test=X_w_te, feature_names=["kx", "ky", "kz", "omega", "d0"])

    res["M5_Lorentz_and_Light_Dispersion"] = {
        "lorentz_Fx_rules": _fmt_rules(s5a, l_names),
        "lorentz_Fx_ood_r2": round(float(s5a.evaluate_test(Xl_te, yl_te)["r2"]), 5),
        "dispersion_omega_rules": _fmt_rules(s5b, d_names),
        "dispersion_omega_ood_r2": round(float(s5b.evaluate_test(Xd_te, yd_te)["r2"]), 5),
        "blind_light_cone_invariant": invs_w[0].equation_str if invs_w else None,
        "blind_light_cone_ood_r2": invs_w[0].test_r2 if invs_w else None,
    }

    # -----------------------------------------------------------------------
    # M6: Strict Random-Field Null Control (0 false Maxwell laws!)
    # -----------------------------------------------------------------------
    rng_n = np.random.default_rng(7199)
    sn_sup = SANSession(
        tr["X"][:, m1_cols], rng_n.normal(0, 1, len(tr["X"])),
        va["X"][:, m1_cols], rng_n.normal(0, 1, len(va["X"])),
        strategy={"interaction_order": 2, "rich_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=6), seed=7199,
    )
    sn_sup.run()
    invs_null = disc.discover(rng_n.normal(0, 1, (700, 11)), rng_n.normal(0, 1, (350, 11)))
    res["M6_Strict_Null_Controls"] = {
        "supervised_null_rules": len(sn_sup.active_features),
        "blind_zero_label_null_invariants": len(invs_null),
    }

    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
    out_p = OUT / "maxwell_discovery_results.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
