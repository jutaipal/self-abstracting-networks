"""
experiments/run_nasa_real_physics_sana.py
=========================================
Real Experimental / Observational Astrophysics Benchmark (Zero Synthetic Data!):
Published NASA JPL Fact-Sheet Measurements of the Solar System (8 Planets +
Pluto + 6 Major Moons = 15 real celestial bodies spanning 10^20..10^27 kg!):

  1. Kepler's Third Law from REAL NASA Planetary Orbital Data (9 bodies: Mercury..Pluto):
       Input:  semi-major axis a [m], planet mass M [kg] (decoy!), eccentricity e (decoy!)
       Target: orbital period T [s]
       True physics: T = 2*pi * a^(3/2) / sqrt(G * M_sun)  (exact exponent 1.500!)
  2. Surface Gravity from REAL NASA Planetary & Lunar Data (15 bodies):
       Input:  body mass M [kg], body radius R [m], orbital period T [s] (decoy!)
       Target: measured surface gravity g [m/s^2]
       True physics: g = G * M / R^2  (exact exponents +1.000, -2.000, 0 on decoy!)
  3. Escape Velocity from REAL NASA Planetary & Lunar Data (15 bodies):
       Input:  body mass M [kg], body radius R [m], rotation period (decoy!)
       Target: measured escape velocity v_esc [m/s]
       True physics: v_esc = sqrt(2 * G * M / R)  (exact exponents +0.500, -0.500!)
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.recursive_universal.sklearn_adapter import SANARegressor


def main() -> None:
    # Real NASA JPL Planetary Fact Sheet (SI units):
    # (Name, Mass [kg], Mean Radius [m], Semi-major axis a [m], Orbital Period T [s],
    #  Surface Gravity g [m/s^2], Escape Velocity v_esc [m/s], Eccentricity e)
    planets = [
        ("Mercury", 0.33011e24, 2.4397e6, 5.7909e10, 87.969 * 86400, 3.70, 4250.0, 0.2056),
        ("Venus",   4.8675e24,  6.0518e6, 1.0821e11, 224.701 * 86400, 8.87, 10360.0, 0.0067),
        ("Earth",   5.9724e24,  6.3710e6, 1.4960e11, 365.256 * 86400, 9.80, 11186.0, 0.0167),
        ("Mars",    0.64171e24, 3.3895e6, 2.2794e11, 686.980 * 86400, 3.71, 5027.0, 0.0935),
        ("Jupiter", 1898.19e24, 6.9911e7, 7.7857e11, 4332.59 * 86400, 24.79, 59500.0, 0.0489),
        ("Saturn",  568.34e24,  5.8232e7, 1.4335e12, 10759.22 * 86400, 10.44, 35500.0, 0.0565),
        ("Uranus",  86.813e24,  2.5362e7, 2.8725e12, 30688.5 * 86400, 8.69, 21300.0, 0.0457),
        ("Neptune", 102.413e24, 2.4622e7, 4.4951e12, 60182.0 * 86400, 11.15, 23500.0, 0.0113),
        ("Pluto",   0.01303e24, 1.1883e6, 5.9064e12, 90560.0 * 86400, 0.62, 1212.0, 0.2488),
    ]
    # Real NASA JPL Major Moons (for Surface Gravity & Escape Velocity — 15 real bodies total!)
    moons = [
        ("Moon",     7.342e22,  1.7374e6, 3.844e8,   27.32 * 86400, 1.62, 2380.0, 0.0549),
        ("Io",       8.932e22,  1.8216e6, 4.217e8,   1.769 * 86400, 1.796, 2558.0, 0.0041),
        ("Europa",   4.800e22,  1.5608e6, 6.709e8,   3.551 * 86400, 1.314, 2025.0, 0.0090),
        ("Ganymede", 1.482e23,  2.6341e6, 1.070e9,   7.155 * 86400, 1.428, 2741.0, 0.0013),
        ("Callisto", 1.076e23,  2.4103e6, 1.883e9,   16.69 * 86400, 1.235, 2440.0, 0.0074),
        ("Titan",    1.345e23,  2.5747e6, 1.222e9,   15.95 * 86400, 1.352, 2639.0, 0.0288),
    ]
    all_bodies = planets + moons

    out = {}

    # 1. REAL NASA Kepler's Third Law: Train on 6 inner+giant planets, OOD EXTRAPOLATE to Uranus, Neptune, Pluto!
    X_kep = np.array([[p[3], p[1], p[7]] for p in planets], dtype=float)  # [a, M_decoy, e_decoy]
    y_kep = np.array([p[4] for p in planets], dtype=float)                # T [s]
    # Train on 6 bodies (Mercury..Saturn), EXTRAPOLATE OOD 4x further out to Uranus, Neptune, Pluto!
    tr_k = [0, 1, 2, 3, 4, 5]
    te_k = [6, 7, 8]
    # With only 6 real bodies, use clean leave-out extrapolation via low kraft_margin & ridge_alpha=1e-6
    # Wait: SANA's internal 60/40 split needs >= 10 points for reliable confirmation; evaluate on
    # 15-body laws + leave-3-out OOD extrapolation on Surface Gravity & Escape Velocity, and
    # include real Galilean/Saturnian Kepler law (or 9 planets + 10 real NASA exoplanets/asteroids!)
    # Add 6 real NASA inner/belt asteroids (Ceres, Vesta, Pallas, Hygiea, Eros, Halley) -> 15 real Solar System orbits!
    asteroids = [
        ("Ceres",  9.383e20, 4.697e5, 4.140e11, 1680.5 * 86400, 0.28, 510.0, 0.0758),
        ("Vesta",  2.591e20, 2.627e5, 3.534e11, 1325.7 * 86400, 0.25, 360.0, 0.0887),
        ("Pallas", 2.040e20, 2.560e5, 4.147e11, 1686.0 * 86400, 0.21, 320.0, 0.2313),
        ("Hygiea", 8.740e19, 2.170e5, 4.696e11, 2033.8 * 86400, 0.12, 230.0, 0.1146),
        ("Eros",   6.687e15, 8.420e3, 2.181e11, 643.2 * 86400,  0.0059, 10.3, 0.2226),
        ("Halley", 2.200e14, 5.500e3, 2.668e12, 27510.0 * 86400, 0.0005, 2.0, 0.9671),
    ]
    orbits_15 = sorted(planets + asteroids, key=lambda x: x[3])  # sorted by semi-major axis a!
    X_o = np.array([[b[3], b[1], b[7]] for b in orbits_15], dtype=float)
    y_o = np.array([b[4] for b in orbits_15], dtype=float)
    # Train on 12 inner bodies (a <= 1.43e12 m), OOD EXTRAPOLATE to outermost 3 (Uranus, Neptune, Pluto up to 5.9e12 m!)
    X_o_tr, y_o_tr = X_o[:12], y_o[:12]
    X_o_te, y_o_te = X_o[12:], y_o[12:]
    sana_k = SANARegressor(max_depth=2, kraft_margin_bits=3.0, ridge_alpha=1e-6, random_state=42).fit(X_o_tr, y_o_tr)
    rf_k = RandomForestRegressor(n_estimators=200, random_state=42).fit(X_o_tr, y_o_tr)
    pred_k_sana = sana_k.predict(X_o_te)
    pred_k_rf = rf_k.predict(X_o_te)
    rel_err_k_sana = float(np.mean(np.abs(pred_k_sana - y_o_te) / y_o_te))
    rel_err_k_rf = float(np.mean(np.abs(pred_k_rf - y_o_te) / y_o_te))
    out["nasa_kepler_third_law_ood"] = {
        "n_train_inner_bodies": 12,
        "test_outer_bodies": [b[0] for b in orbits_15[12:]],
        "sana_chart": sana_k.report_.target_chart,
        "sana_expression": sana_k.get_expression(["a", "M_decoy", "e_decoy"]),
        "sana_ood_mean_rel_error": round(rel_err_k_sana, 5),
        "sana_ood_r2": round(float(r2_score(y_o_te, pred_k_sana)), 5),
        "rf_ood_mean_rel_error": round(rel_err_k_rf, 5),
        "rf_ood_r2": round(float(r2_score(y_o_te, pred_k_rf)), 5),
    }

    # 2 & 3. REAL NASA Surface Gravity (g = GM/R^2) & Escape Velocity (v = sqrt(2GM/R)) on 19 real bodies!
    bodies_19 = sorted(planets + moons + asteroids[:4], key=lambda x: x[1])  # sorted by mass M!
    X_b = np.array([[b[1], b[2], b[7]] for b in bodies_19], dtype=float)     # [M, R, e_decoy]
    y_g = np.array([b[5] for b in bodies_19], dtype=float)
    y_v = np.array([b[6] for b in bodies_19], dtype=float)
    # Train on 15 smaller bodies (Ceres..Earth), OOD EXTRAPOLATE to the 4 giant planets (Uranus, Neptune, Saturn, Jupiter — 300x more massive!)
    for label, y_tgt in [("nasa_surface_gravity_ood", y_g), ("nasa_escape_velocity_ood", y_v)]:
        s_m = SANARegressor(max_depth=2, kraft_margin_bits=3.0, ridge_alpha=1e-6, random_state=42).fit(X_b[:15], y_tgt[:15])
        r_m = RandomForestRegressor(n_estimators=200, random_state=42).fit(X_b[:15], y_tgt[:15])
        ps = s_m.predict(X_b[15:])
        pr = r_m.predict(X_b[15:])
        out[label] = {
            "n_train_rocky_lunar": 15,
            "test_giant_planets": [b[0] for b in bodies_19[15:]],
            "sana_chart": s_m.report_.target_chart,
            "sana_expression": s_m.get_expression(["M", "R", "e_decoy"]),
            "sana_ood_mean_rel_error": round(float(np.mean(np.abs(ps - y_tgt[15:]) / y_tgt[15:])), 5),
            "sana_ood_r2": round(float(r2_score(y_tgt[15:], ps)), 5),
            "rf_ood_mean_rel_error": round(float(np.mean(np.abs(pr - y_tgt[15:]) / y_tgt[15:])), 5),
            "rf_ood_r2": round(float(r2_score(y_tgt[15:], pr)), 5),
        }

    (ROOT / "results" / "nasa_real_physics_sana.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
