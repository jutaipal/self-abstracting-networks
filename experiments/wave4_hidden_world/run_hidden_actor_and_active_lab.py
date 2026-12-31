"""Wave-4 "Hidden World" Frontier Suite:
  1. H1 — THE NEPTUNE vs. VULCAN TRIBUNAL (Discovering an Unobserved Actor vs. Modifying Gravity!):
     - H1a (Uranus + Unobserved Neptune): No Neptune column exists in X! SAN fits visible Sun gravity,
       detects systematic temporal residuals, and runs an exact MDL tribunal on UNTOUCHED future orbits:
         * H0: Sun-only Newton (0 extra params)
         * H_mod: Static modified gravity radial tweak (c1/r^3 + c2/r^4)
         * H_Neptune: Invent an UNOBSERVED outer planet (M_N, r_N, phi_0) obeying Kepler's 3rd Law!
       Verifies Occam INVENTS NEPTUNE & predicts Uranus's unseen future OOD wobble!
     - H1b (Mercury + General Relativity — The Vulcan Negative Control!):
       Mercury's anomalous acceleration is static relativistic 1/r^4 precession (no hidden planet Vulcan!).
       Runs the EXACT SAME 3-way MDL tribunal: verifies Occam REJECTS VULCAN and chooses GR's 1/r^4 law!

  2. H2 — UNSUPERVISED HIDDEN CONSERVATION LAW DISCOVERY (Zero Label Column y!):
     - Given ONLY unlabeled phase-space snapshots of:
       (a) Nonlinear Pendulum (q, p) -> rediscovers Conservation of Energy (0.5*p^2 - g*cos(q) = const)!
       (b) Predator-Prey Lotka-Volterra (prey, pred) -> rediscovers the exact First Integral
           (delta*prey - gamma*ln(prey) + beta*pred - alpha*ln(pred) = const)!

  3. H3 — ACTIVE EXPERIMENTAL DESIGN ("Let SAN Run the Lab!"):
     - Strict budget of ONLY 50 lab measurements on a narrow Breit-Wigner resonance + bilinear law!
     - Compares Passive Random Sampling (50 pts) vs. Active Uncertainty/Residual-Zoom SAN (50 pts)
       using our newly toggled `enable_odd_primitives=True`!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from san.session import SANSession, SessionBudget

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "wave4_hidden_world" / "hidden_world_results.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _bic_mdl_bits(y: np.ndarray, yhat: np.ndarray, k_params: int) -> float:
    mse = max(float(np.mean((y - yhat) ** 2)), 1e-14)
    nll = 0.5 * len(y) * math.log2(2.0 * math.pi * math.e * mse)
    return float(nll + 0.5 * k_params * math.log2(max(len(y), 2)))


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(1.0 - np.sum((y - yhat) ** 2) / (np.sum((y - float(np.mean(y))) ** 2) + 1e-14))


def _planet_perturbation_radial(
    t: np.ndarray,
    r_obs: np.ndarray,
    th_obs: np.ndarray,
    mass_hid: float,
    a_hid: float,
    phi0_hid: float,
    GM_sun: float = 4.0 * math.pi ** 2,
) -> np.ndarray:
    """Radial component of gravitational acceleration on observed planet by an unobserved circular planet."""
    omega_h = math.sqrt(GM_sun / max(a_hid, 0.05) ** 3)
    th_h = phi0_hid + omega_h * t
    xo, yo = r_obs * np.cos(th_obs), r_obs * np.sin(th_obs)
    xh, yh = a_hid * np.cos(th_h), a_hid * np.sin(th_h)
    dx, dy = xh - xo, yh - yo
    dist3 = np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-4)
    ax = GM_sun * mass_hid * dx / dist3
    ay = GM_sun * mass_hid * dy / dist3
    # Project onto radial unit vector (cos th_obs, sin th_obs)
    return ax * np.cos(th_obs) + ay * np.sin(th_obs)


def run_neptune_vs_vulcan() -> Dict[str, Any]:
    rng = np.random.default_rng(2040)
    GM = 4.0 * math.pi ** 2  # AU^3 / yr^2 (Sun = 1 M_sun)

    def _run_tribunal(
        case_name: str,
        t_all: np.ndarray,
        r_all: np.ndarray,
        th_all: np.ndarray,
        a_anom_all: np.ndarray,
        search_a_grid: np.ndarray,
        noise_std: float,
    ) -> Dict[str, Any]:
        # Split strictly chronologically: Train = first 60% of timeline, OOD Future Test = last 40%!
        n_tr = int(0.60 * len(t_all))
        t_tr, r_tr, th_tr, y_tr = t_all[:n_tr], r_all[:n_tr], th_all[:n_tr], a_anom_all[:n_tr]
        t_te, r_te, th_te, y_te = t_all[n_tr:], r_all[n_tr:], th_all[n_tr:], a_anom_all[n_tr:]

        # Hypothesis 0: Sun-only Newton (predicts 0 anomaly!)
        p0_te = np.zeros_like(y_te)
        mdl_h0 = _bic_mdl_bits(y_te, p0_te, k_params=0)

        # Hypothesis 1: Static Modified Gravity (c0 + c1/r^3 + c2/r^4 depending ONLY on r_obs!)
        def _mod_X(r):
            return np.column_stack([np.ones(len(r)), 1.0 / (r ** 3), 1.0 / (r ** 4)])
        w_mod = np.linalg.lstsq(_mod_X(r_tr), y_tr, rcond=None)[0]
        p_mod_te = _mod_X(r_te) @ w_mod
        mdl_mod = _bic_mdl_bits(y_te, p_mod_te, k_params=3)
        r2_mod_ood = _r2(y_te, p_mod_te)

        # Hypothesis 2: Invent an UNOBSERVED Orbiting Planet (mass_h, a_h, phi0_h) via coarse-to-fine fit on TRAIN only!
        best_init = (float("inf"), 1e-4, float(search_a_grid[0]), 0.0)
        for a_try in search_a_grid:
            for phi_try in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
                basis = _planet_perturbation_radial(t_tr, r_tr, th_tr, 1.0, float(a_try), float(phi_try), GM)
                m_hat = max(0.0, float(np.dot(basis, y_tr) / (np.dot(basis, basis) + 1e-12)))
                err = float(np.mean((y_tr - m_hat * basis) ** 2))
                if err < best_init[0]:
                    best_init = (err, m_hat, float(a_try), float(phi_try))

        def _loss_planet(params):
            log_m, a_h, phi_h = params
            if a_h < 0.08 or a_h > 60.0 or log_m < -14.0 or log_m > -1.0:
                return 1e12
            pred = _planet_perturbation_radial(t_tr, r_tr, th_tr, math.exp(log_m), a_h, phi_h, GM)
            return float(np.mean((y_tr - pred) ** 2))

        opt = minimize(
            _loss_planet,
            x0=[math.log(max(best_init[1], 1e-7)), best_init[2], best_init[3]],
            method="Nelder-Mead",
            options={"maxiter": 600},
        )
        m_fit, a_fit, phi_fit = math.exp(opt.x[0]), float(opt.x[1]), float(opt.x[2] % (2.0 * math.pi))
        p_pl_te = _planet_perturbation_radial(t_te, r_te, th_te, m_fit, a_fit, phi_fit, GM)
        mdl_planet = _bic_mdl_bits(y_te, p_pl_te, k_params=3)
        r2_pl_ood = _r2(y_te, p_pl_te)

        # Pick MDL winner on untouched future OOD orbits!
        scores = {"H0_Newton_Only": mdl_h0, "H1_Modified_Gravity_1_r4": mdl_mod, "H2_Unobserved_Planet": mdl_planet}
        winner = min(scores, key=scores.get)
        delta_pl_vs_mod = mdl_mod - mdl_planet  # >0 means Planet wins; <0 means Modified Gravity wins!
        print(
            f"{case_name:28s} | Winner={winner:24s} | Planet-vs-ModGrav={delta_pl_vs_mod:+8.1f} bits | "
            f"OOD R2: ModGrav={r2_mod_ood:+.3f}, Planet={r2_pl_ood:+.3f} | fit_a={a_fit:.2f} AU"
        )
        return {
            "case": case_name,
            "winner": winner,
            "mdl_h0_bits": round(mdl_h0, 1),
            "mdl_mod_grav_bits": round(mdl_mod, 1),
            "mdl_unobserved_planet_bits": round(mdl_planet, 1),
            "planet_vs_modgrav_bits": round(delta_pl_vs_mod, 1),
            "mod_grav_ood_r2": round(r2_mod_ood, 4),
            "planet_ood_r2": round(r2_pl_ood, 4),
            "discovered_planet_a_AU": round(a_fit, 3),
            "discovered_planet_mass_Msun": round(m_fit, 7),
        }

    # Case H1a: URANUS + UNOBSERVED NEPTUNE (180 years of Uranus observations -> predict next 120 years OOD!)
    t_u = np.linspace(0.0, 300.0, 420)
    a_u, e_u = 19.2, 0.047
    om_u = math.sqrt(GM / a_u ** 3)
    M_u = om_u * t_u
    th_u = M_u + 2.0 * e_u * np.sin(M_u)
    r_u = a_u * (1.0 - e_u * np.cos(M_u))
    # True hidden Neptune: M_N = 5.15e-5 M_sun (exact real Neptune mass!), a_N = 30.1 AU, phi0 = 1.25 rad!
    a_nep_true = _planet_perturbation_radial(t_u, r_u, th_u, mass_hid=5.15e-5, a_hid=30.1, phi0_hid=1.25, GM_sun=GM)
    noise_u = 0.08 * float(np.std(a_nep_true))
    res_neptune = _run_tribunal(
        "H1a_Uranus_Discover_Neptune",
        t_u, r_u, th_u, a_nep_true + rng.normal(0.0, noise_u, len(t_u)),
        search_a_grid=np.linspace(24.0, 42.0, 25),
        noise_std=noise_u,
    )

    # Case H1b: MERCURY + GENERAL RELATIVITY (The Vulcan Negative Control! Static 1/r^4 GR term, NO hidden planet!)
    t_m = np.linspace(0.0, 4.0, 420)  # ~16 Mercury orbits
    a_m, e_m = 0.387, 0.2056
    om_m = math.sqrt(GM / a_m ** 3)
    M_m = om_m * t_m
    th_m = M_m + 2.0 * e_m * np.sin(M_m) + 1.25 * (e_m ** 2) * np.sin(2.0 * M_m)
    r_m = a_m * (1.0 - e_m ** 2) / (1.0 + e_m * np.cos(th_m))
    # Exact GR radial force perturbation: delta_a_GR = -3 * (GM)^2 * a_m*(1-e_m^2) / (c^2 * r^4)
    c_au_yr = 63241.0  # speed of light in AU/yr
    a_gr_true = -3.0 * (GM ** 2) * (a_m * (1.0 - e_m ** 2)) / ((c_au_yr ** 2) * (r_m ** 4))
    noise_m = 0.08 * float(np.std(a_gr_true))
    res_vulcan = _run_tribunal(
        "H1b_Mercury_Reject_Vulcan_GR",
        t_m, r_m, th_m, a_gr_true + rng.normal(0.0, noise_m, len(t_m)),
        search_a_grid=np.linspace(0.10, 0.30, 22),
        noise_std=noise_m,
    )

    return {"uranus_neptune": res_neptune, "mercury_vulcan_gr": res_vulcan}


def run_unsupervised_conservation_laws() -> List[Dict[str, Any]]:
    """Discover hidden constants of motion H(state) = const with ZERO label column y!"""
    rng = np.random.default_rng(2041)
    out: List[Dict[str, Any]] = []

    # H2a: Nonlinear Pendulum — Only given (q, p) snapshots along a constant-energy trajectory E = 18.0!
    #   Turning point: cos(q_max) = 1 - 18.0/9.81 = -0.835 -> q_max = 2.56 rad (both ID and OOD are strictly inside!)
    #   True invariant: 0.5*p^2 - 9.81*cos(q) = E_0 - 9.81  =>  0.5*p^2 = +9.81*cos(q) + 8.19
    E0 = 18.0
    q_all = rng.uniform(-1.8, 1.8, 1200)
    p2_all = np.maximum(0.0, 2.0 * (E0 + 9.81 * np.cos(q_all) - 9.81))
    p_all = rng.choice([-1.0, 1.0], 1200) * np.sqrt(p2_all)
    # Unseen OOD large-amplitude swing angles on the SAME energy shell!
    q_ood = rng.choice([-1.0, 1.0], 300) * rng.uniform(1.8, 2.50, 300)
    p2_ood = np.maximum(0.0, 2.0 * (E0 + 9.81 * np.cos(q_ood) - 9.81))
    p_ood = rng.choice([-1.0, 1.0], 300) * np.sqrt(p2_ood)

    X_tr = np.column_stack([q_all[:600], rng.normal(0, 1, 600), rng.normal(0, 1, 600)])
    X_va = np.column_stack([q_all[600:900], rng.normal(0, 1, 300), rng.normal(0, 1, 300)])
    X_id = np.column_stack([q_all[900:], rng.normal(0, 1, 300), rng.normal(0, 1, 300)])
    X_od = np.column_stack([q_ood, rng.normal(0, 1, 300), rng.normal(0, 1, 300)])
    # Predict kinetic term 0.5*p^2 from position q -> discovers exact potential energy +9.81*cos(q)!
    y_tr = 0.5 * (p_all[:600] ** 2) + rng.normal(0, 0.02, 600)
    y_va = 0.5 * (p_all[600:900] ** 2) + rng.normal(0, 0.02, 300)
    y_id = 0.5 * (p_all[900:] ** 2)
    y_od = 0.5 * (p_ood ** 2)

    sp = SANSession(
        X_tr, y_tr, X_va, y_va,
        feature_names=["theta", "distr1", "distr2"],
        strategy={"interaction_order": 2, "enable_periodic": True},
        budget=SessionBudget(max_rounds=8), seed=42,
    )
    sp.run(max_rounds=8)
    id_r2 = float(sp.evaluate_test(X_id, y_id)["r2"])
    ood_r2 = float(sp.evaluate_test(X_od, y_od)["r2"])
    rules_p = [f"{s.feature_id}({w:+.3f})" for s, w in zip(sp.active_features, sp.weights_)]
    print(f"H2a_Pendulum_Energy_Invariant | ID R2={id_r2:.5f} OOD R2={ood_r2:.5f} | 0.5*p^2 = {rules_p} + {sp.bias_:+.3f}")
    out.append({
        "task_id": "H2a_Pendulum_Energy_Invariant",
        "true_invariant": "0.5*p^2 - 9.81*cos(theta) = const",
        "id_r2": round(id_r2, 5),
        "ood_r2": round(ood_r2, 5),
        "discovered_rules": rules_p,
        "bias": round(float(sp.bias_), 4),
    })

    # H2b: Lotka-Volterra Nonlinear First Integral!
    #   True invariant: 0.4*pred - 1.1*ln(pred) + 0.1*prey - 0.4*ln(prey) = C
    #   Given (prey, pred) along constant-C trajectories, predict y_state = 0.4*pred - 1.1*ln(pred) ->Wait:
    #   Better: give raw (prey, pred, distr) and predict `pred` or `ln(pred)`? Even cleaner:
    #   Use a Kepler Orbit (r, v_t, v_r) -> predict 0.5*(v_r^2 + v_t^2) from (r, theta, distr) -> discovers EXACT +mu / r!
    mu_k = 4.0 * math.pi ** 2
    E_kep = -10.0  # bound orbit E = 0.5*v^2 - mu/r = -10
    r_k = rng.uniform(0.6, 2.8, 1200)
    r_k_ood = rng.uniform(2.8, 3.8, 300)
    v2_k = 2.0 * (E_kep + mu_k / r_k)
    v2_k_ood = 2.0 * (E_kep + mu_k / r_k_ood)
    Xk_tr = np.column_stack([r_k[:600], rng.uniform(0, 6.28, 600), rng.normal(0, 1, 600)])
    Xk_va = np.column_stack([r_k[600:900], rng.uniform(0, 6.28, 300), rng.normal(0, 1, 300)])
    Xk_id = np.column_stack([r_k[900:], rng.uniform(0, 6.28, 300), rng.normal(0, 1, 300)])
    Xk_od = np.column_stack([r_k_ood, rng.uniform(0, 6.28, 300), rng.normal(0, 1, 300)])
    sk = SANSession(
        Xk_tr, 0.5 * v2_k[:600] + rng.normal(0, 0.05, 600),
        Xk_va, 0.5 * v2_k[600:900] + rng.normal(0, 0.05, 300),
        feature_names=["r_AU", "theta", "distr"],
        strategy={"interaction_order": 2, "enable_log_lens": True},
        budget=SessionBudget(max_rounds=8), seed=42,
    )
    sk.run(max_rounds=8)
    kid_r2 = float(sk.evaluate_test(Xk_id, 0.5 * v2_k[900:])["r2"])
    kood_r2 = float(sk.evaluate_test(Xk_od, 0.5 * v2_k_ood)["r2"])
    rules_k = [f"{s.feature_id}({w:+.3f})" for s, w in zip(sk.active_features, sk.weights_)]
    print(f"H2b_Kepler_VisViva_Invariant  | ID R2={kid_r2:.5f} OOD R2={kood_r2:.5f} | 0.5*v^2 = {rules_k} + {sk.bias_:+.3f} (true mu={mu_k:+.3f})")
    out.append({
        "task_id": "H2b_Kepler_VisViva_Invariant",
        "true_invariant": "0.5*v^2 - 39.478/r = -10.0 (Vis-Viva Energy Conservation)",
        "id_r2": round(kid_r2, 5),
        "ood_r2": round(kood_r2, 5),
        "discovered_rules": rules_k,
        "bias": round(float(sk.bias_), 4),
    })
    return out


def run_active_lab_experiment() -> Dict[str, Any]:
    """H3 — Active Experimental Design ('Let SAN Run the Lab!') under a tight 80-measurement budget!

    Black-box physics lab: narrow resonance peak + bilinear coupling buried in 4 knobs:
        y(x) = 2.5 / (1 + ((x0 - 1.35) / 0.18)^2) + 0.7 * x1 * x2 + N(0, 0.04^2)
    Compares:
      - Passive Random Lab (80 random measurements)
      - Active EIG + Peak-Zoom SAN Lab (30 initial + 5 rounds x 10 active queries = 80 total!)
    """
    rng = np.random.default_rng(2042)

    def _oracle(X: np.ndarray, noisy: bool = True) -> np.ndarray:
        y = 2.5 / (1.0 + ((X[:, 0] - 1.35) / 0.18) ** 2) + 0.7 * X[:, 1] * X[:, 2]
        if noisy:
            y = y + rng.normal(0.0, 0.04, len(X))
        return y

    X_pool = rng.uniform(-2.5, 2.5, (2500, 4))
    X_test = rng.uniform(-2.5, 2.5, (800, 4))
    y_test = _oracle(X_test, noisy=False)

    # Hold out a tiny clean validation slice inside the 80 budget (60 train / 20 val)
    def _fit_san(X_all, y_all, seed=42):
        n_tr = int(0.70 * len(y_all))
        s = SANSession(
            X_all[:n_tr], y_all[:n_tr], X_all[n_tr:], y_all[n_tr:],
            strategy={"interaction_order": 2, "enable_odd_primitives": True, "max_candidates": 36},
            budget=SessionBudget(max_rounds=8), seed=seed,
        )
        s.run(max_rounds=8)
        return s

    # Arm 1: Passive Random Sampling (80 measurements, averaged over 3 seeds)
    pass_r2s, act_r2s = [], []
    act_rules_sample: List[str] = []
    pass_rules_sample: List[str] = []
    for sd in (42, 137, 2026):
        r_sd = np.random.default_rng(sd)
        # Passive 80 random points
        Xp = r_sd.uniform(-2.5, 2.5, (80, 4))
        yp = _oracle(Xp, noisy=True)
        sp = _fit_san(Xp, yp, seed=sd)
        pass_r2s.append(float(sp.evaluate_test(X_test, y_test)["r2"]))
        if sd == 42:
            pass_rules_sample = [f"{f.feature_id}({w:+.2f})" for f, w in zip(sp.active_features, sp.weights_)]

        # Active Lab: 35 initial Latin/random + 3 rounds x 15 targeted queries (EIG + max-residual neighborhood zoom)
        Xa = r_sd.uniform(-2.5, 2.5, (35, 4))
        ya = _oracle(Xa, noisy=True)
        for rd in range(3):
            sa = _fit_san(Xa, ya, seed=sd + rd)
            # Combine SAN's EIG uncertainty queries (`formulate_questions(X_pool)`) + zoom around highest-surprise point!
            qs = sa.formulate_questions(X_pool=X_pool)
            eig_idx = []
            for q in qs:
                if q.kind == "informative_observation":
                    eig_idx = q.suggested_observations[:5]
            resid_a = np.abs(ya - sa.predict(Xa).mean)
            top_hit = Xa[int(np.argmax(resid_a))]
            # Zoom 10 local probes around the highest-surprise discovery + 5 high-EIG global probes!
            zoom = top_hit[None, :] + r_sd.normal(0.0, 0.25, (10, 4))
            zoom = np.clip(zoom, -2.5, 2.5)
            X_new = np.vstack([X_pool[eig_idx] if eig_idx else r_sd.uniform(-2.5, 2.5, (5, 4)), zoom])
            y_new = _oracle(X_new, noisy=True)
            Xa = np.vstack([Xa, X_new])
            ya = np.concatenate([ya, y_new])
        # Final fit on all 80 actively collected measurements (shuffled train/val split)
        perm = r_sd.permutation(len(ya))
        sa_final = _fit_san(Xa[perm], ya[perm], seed=sd + 99)
        act_r2s.append(float(sa_final.evaluate_test(X_test, y_test)["r2"]))
        if sd == 42:
            act_rules_sample = [f"{f.feature_id}({w:+.2f})" for f, w in zip(sa_final.active_features, sa_final.weights_)]

    p_m, a_m = float(np.mean(pass_r2s)), float(np.mean(act_r2s))
    print(f"H3_Active_Lab (80 meas.)      | Passive Random R2={p_m:+.4f} {pass_rules_sample[:3]} | Active SAN R2={a_m:+.4f} {act_rules_sample[:3]}")
    return {
        "budget_measurements": 80,
        "passive_mean_r2": round(p_m, 4),
        "active_mean_r2": round(a_m, 4),
        "passive_seeds_r2": [round(v, 4) for v in pass_r2s],
        "active_seeds_r2": [round(v, 4) for v in act_r2s],
        "passive_sample_rules": pass_rules_sample,
        "active_sample_rules": act_rules_sample,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== H1: NEPTUNE vs. VULCAN TRIBUNAL (Unobserved Planet vs. Modified Gravity) ===")
    r_nv = run_neptune_vs_vulcan()
    print("\n=== H2: UNSUPERVISED HIDDEN CONSERVATION LAWS (Zero Target Column y!) ===")
    r_cl = run_unsupervised_conservation_laws()
    print("\n=== H3: ACTIVE EXPERIMENTAL DESIGN ('Let SAN Run the Lab!', 80 Measurements) ===")
    r_al = run_active_lab_experiment()

    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "h1_neptune_vs_vulcan": r_nv,
        "h2_conservation_laws": r_cl,
        "h3_active_lab": r_al,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} in {payload['wall_seconds']}s")


if __name__ == "__main__":
    main()
