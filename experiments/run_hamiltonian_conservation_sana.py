"""
experiments/run_hamiltonian_conservation_sana.py
================================================
Physics Killer Demo: Discovering Exact Conserved Hamiltonians & Potentials
from Noisy Phase-Space Measurements + Decoy Coordinates (Zero Prior Physics!)

Compares SANA (`SANARegressor`) against standard degree-2/3 Poly+LASSO (SINDy-style)
and 200-tree RandomForest across 6 canonical physics systems + 1 pure-chaos null:
  1. Kepler 2-Body Orbital Energy:   H = p_r^2/(2m) + L^2/(2m r^2) - GMm/r
  2. Relativistic Energy-Momentum:   E = sqrt(p^2 c^2 + m^2 c^4)
  3. Nonlinear Physical Pendulum:    H = p^2/(2 m L^2) + m g L (1 - cos(theta))
  4. Toda Lattice Exponential Pair:  V = exp(q1 - q2)
  5. Henon-Heiles Galactic Chaos:    V = 0.5*(x^2 + y^2) + x^2*y - (1/3)*y^3
  6. Double-Well / Higgs Potential:  V = -(phi1^2 + phi2^2) + 0.5*(phi1^2 + phi2^2)^2
  7. Pure-Chaos Unrelated Null:      Should accept ZERO conserved seams (0 FP)!
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.recursive_universal.sklearn_adapter import SANARegressor


def main() -> None:
    rng = np.random.default_rng(2027)
    n_tr, n_te = 600, 300
    n_tot = n_tr + n_te

    systems = [
        ("Kepler_2Body_Hamiltonian",
         ["r", "pr", "L", "decoy1", "decoy2"],
         lambda r: np.column_stack([r.uniform(0.8, 3.5, n_tot), r.uniform(-2.0, 2.0, n_tot), r.uniform(0.5, 2.5, n_tot), r.uniform(-2, 2, n_tot), r.uniform(-2, 2, n_tot)]),
         lambda X: 0.5 * X[:, 1]**2 + 0.5 * (X[:, 2]**2) / (X[:, 0]**2) - 2.0 / X[:, 0]),
        ("Relativistic_Dispersion_E",
         ["p", "m", "decoy1", "decoy2", "decoy3"],
         lambda r: np.column_stack([r.uniform(0.2, 4.0, n_tot), r.uniform(0.5, 3.0, n_tot), r.uniform(-2, 2, n_tot), r.uniform(-2, 2, n_tot), r.uniform(-2, 2, n_tot)]),
         lambda X: np.sqrt((X[:, 0]**2) * 9.0 + (X[:, 1]**2) * 81.0)),
        ("Nonlinear_Pendulum_Hamiltonian",
         ["theta", "p", "decoy1", "decoy2", "decoy3"],
         lambda r: np.column_stack([r.uniform(-2.8, 2.8, n_tot), r.uniform(-2.5, 2.5, n_tot), r.uniform(-2, 2, n_tot), r.uniform(-2, 2, n_tot), r.uniform(-2, 2, n_tot)]),
         lambda X: 0.5 * X[:, 1]**2 + 3.0 * (1.0 - np.cos(X[:, 0]))),
        ("Toda_Lattice_Potential",
         ["q1", "q2", "decoy1", "decoy2", "decoy3"],
         lambda r: np.column_stack([r.uniform(-1.5, 1.5, n_tot), r.uniform(-1.5, 1.5, n_tot), r.uniform(-1.5, 1.5, n_tot), r.uniform(-1.5, 1.5, n_tot), r.uniform(-1.5, 1.5, n_tot)]),
         lambda X: np.exp(X[:, 0] - X[:, 1])),
        ("Henon_Heiles_Galactic_Potential",
         ["x", "y", "decoy1", "decoy2", "decoy3"],
         lambda r: np.column_stack([r.uniform(-1.5, 1.5, n_tot), r.uniform(-1.5, 1.5, n_tot), r.uniform(-1.5, 1.5, n_tot), r.uniform(-1.5, 1.5, n_tot), r.uniform(-1.5, 1.5, n_tot)]),
         lambda X: 0.5 * (X[:, 0]**2 + X[:, 1]**2) + (X[:, 0]**2) * X[:, 1] - (1.0 / 3.0) * (X[:, 1]**3)),
        ("Higgs_Mexican_Hat_Potential",
         ["phi1", "phi2", "decoy1", "decoy2"],
         lambda r: np.column_stack([r.uniform(-1.8, 1.8, n_tot), r.uniform(-1.8, 1.8, n_tot), r.uniform(-1.8, 1.8, n_tot), r.uniform(-1.8, 1.8, n_tot)]),
         lambda X: -(X[:, 0]**2 + X[:, 1]**2) + 0.5 * (X[:, 0]**2 + X[:, 1]**2)**2),
    ]

    poly = PolynomialFeatures(degree=3, include_bias=False)
    results = []
    for name, fnames, gen_X, law in systems:
        X = gen_X(rng)
        y_clean = law(X)
        # Add realistic 1% sensor noise on training observations
        y_noisy = y_clean + rng.normal(0.0, 0.01 * float(np.std(y_clean)), size=n_tot)
        Xtr, Xte, ytr, yte_c = X[:n_tr], X[n_tr:], y_noisy[:n_tr], y_clean[n_tr:]

        t0 = time.time()
        sana = SANARegressor(max_depth=4, random_state=42).fit(Xtr, ytr)
        dt = round(time.time() - t0, 3)
        r2_sana = float(r2_score(yte_c, sana.predict(Xte)))
        expr = sana.get_expression(fnames)
        decoys_used = [fn for fn in fnames if fn.startswith("decoy") and fn in expr]

        P_tr, P_te = poly.fit_transform(Xtr), poly.transform(Xte)
        lasso = LassoCV(cv=5, random_state=42, max_iter=5000).fit(P_tr, ytr)
        r2_lasso = float(r2_score(yte_c, lasso.predict(P_te)))
        lasso_nz = int(np.sum(np.abs(lasso.coef_) > 1e-3))

        rf = RandomForestRegressor(n_estimators=200, random_state=42).fit(Xtr, ytr)
        r2_rf = float(r2_score(yte_c, rf.predict(Xte)))

        row = {
            "system": name,
            "sana_r2": round(r2_sana, 5),
            "sana_chart": sana.report_.target_chart,
            "sana_seams": len(sana.report_.accepted_seams),
            "sana_decoys": len(decoys_used),
            "sana_sec": dt,
            "poly3_lasso_r2": round(r2_lasso, 5),
            "poly3_lasso_terms": lasso_nz,
            "rf_r2": round(r2_rf, 5),
        }
        results.append(row)
        print(
            f"{name:32s} | SANA={r2_sana:.5f} (chart={sana.report_.target_chart:3s}, k={len(sana.report_.accepted_seams):2d}, decoys={len(decoys_used)}, {dt:.2f}s) "
            f"| Poly3-LASSO={r2_lasso:.5f} (k={lasso_nz:2d}) | RF={r2_rf:.5f}"
        )

    # Pure chaos null check
    Xn = rng.uniform(-2.0, 2.0, size=(n_tr, 5))
    yn = rng.normal(0.0, 1.0, size=n_tr)
    null_reg = SANARegressor(max_depth=4, random_state=42).fit(Xn, yn)
    null_fp = len(null_reg.report_.accepted_seams)
    print(f"Pure_Chaos_Null                  | SANA accepted seams = {null_fp} (0 = exact null calibration)")

    out = {"noise_level": "1pct", "systems": results, "pure_chaos_null_seams": null_fp}
    (ROOT / "results" / "hamiltonian_conservation_sana.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
