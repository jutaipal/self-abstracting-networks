"""
experiments/run_biophysics_antifog_sana.py
==========================================
Compact (< 1 MB, CPU-only) Physics-Grounded Anti-Fog Biology Validation Suite
testing SANA's thermodynamic dual-chart (`logit` / `log`) + oblique `urH-ASA`
intervention against standard additive/polynomial LASSO, Ridge, and RandomForest:

  1. Shea-Ackers / Boltzmann Additive TF Binding (ZERO True Epistasis):
       y = sigmoid(1.8 * TF1 - 1.6 * TF2 + 0.0) + noise  (+ 3 decoy genes)
     -> Tests whether raw-chart LASSO/poly hallucinates FAKE epistasis (TF1*TF2)
        while SANA transfers into the thermodynamic `logit` chart with 0 fake seams!
  2. True Cooperative TF-TF Epistasis inside Hill/Boltzmann Saturation:
       y = sigmoid(1.2 * TF1 + 1.1 * TF2 + 2.2 * TF1 * TF2) + noise  (+ 3 decoys)
     -> Tests whether SANA recovers the TRUE cooperativity seam in `logit` chart
        while still admitting 0 decoy genes!
  3. Confounded Cancer Driver vs. Co-Expressed Passenger Circuit (r = 0.996):
       Wave-0 passive observational data: Passenger = Driver + 0.08 * eps
       True causal law: Proliferation = 2.0 * Driver + 0.0 * Passenger
     -> Tests passive observational Rashomon failure (`cond > 200`), SANA's
        `urH-ASA` oblique intervention proposal `v*`, and exact driver recovery
        after just 15 oblique perturbations!
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.recursive_universal.solver import RecursiveSCurHASA


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def main() -> None:
    out = {}

    # -------------------------------------------------------------------------
    # TEST 1: ADDITIVE BOLTZMANN / HILL TF BINDING (ZERO TRUE EPISTASIS!)
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(2027)
    X = rng.uniform(-2.0, 2.0, size=(800, 5))  # TF1, TF2, Decoy1, Decoy2, Decoy3
    y_clean = sigmoid(1.8 * X[:, 0] - 1.6 * X[:, 1])
    y_noisy = np.clip(y_clean + rng.normal(0.0, 0.015, size=800), 1e-4, 1.0 - 1e-4)
    Xtr, Xte, ytr, yte_c = X[:550], X[550:], y_noisy[:550], y_clean[550:]

    sana1 = RecursiveSCurHASA(max_depth=3, seed=42)
    rep1 = sana1.fit(Xtr, ytr, universe_name="boltzmann_additive_no_epistasis")
    r2_sana1 = float(r2_score(yte_c, sana1.predict(Xte)))
    sana1_fake_epi = sum(1 for sp in rep1.accepted_seams if sp.kind in ("prod", "recursive_prod", "triple_prod", "quad", "quad_raw"))
    sana1_decoys = sum(1 for sp in rep1.accepted_seams if any(c >= 2 for c in sp.cols if c < 5))

    # Compare against standard degree-2 Poly+LASSO (classic genetics interaction screen!)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    P_tr, P_te = poly.fit_transform(Xtr), poly.transform(Xte)
    p_names = poly.get_feature_names_out(["TF1", "TF2", "D1", "D2", "D3"])
    lasso = LassoCV(cv=5, random_state=42).fit(P_tr, ytr)
    r2_lasso1 = float(r2_score(yte_c, lasso.predict(P_te)))
    lasso_fake_epi = [p_names[i] for i, w in enumerate(lasso.coef_) if abs(w) > 0.01 and (" " in p_names[i] or "^2" in p_names[i])]
    r2_rf1 = float(r2_score(yte_c, RandomForestRegressor(n_estimators=200, random_state=42).fit(Xtr, ytr).predict(Xte)))

    out["test1_additive_boltzmann_zero_epistasis"] = {
        "sana_chart": rep1.target_chart,
        "sana_r2_clean": round(r2_sana1, 5),
        "sana_seams": [sp.name for sp in rep1.accepted_seams],
        "sana_fake_epistasis_count": sana1_fake_epi,
        "sana_decoy_count": sana1_decoys,
        "poly_lasso_r2_clean": round(r2_lasso1, 5),
        "poly_lasso_fake_epistasis_terms": lasso_fake_epi,
        "rf_r2_clean": round(r2_rf1, 5),
    }

    # -------------------------------------------------------------------------
    # TEST 2: TRUE COOPERATIVE TF-TF EPISTASIS INSIDE BOLTZMANN SATURATION
    # -------------------------------------------------------------------------
    X2 = rng.uniform(-1.8, 1.8, size=(800, 5))
    y2_clean = sigmoid(1.2 * X2[:, 0] + 1.1 * X2[:, 1] + 2.2 * X2[:, 0] * X2[:, 1])
    y2_noisy = np.clip(y2_clean + rng.normal(0.0, 0.015, size=800), 1e-4, 1.0 - 1e-4)
    X2tr, X2te, y2tr, y2te_c = X2[:550], X2[550:], y2_noisy[:550], y2_clean[550:]

    sana2 = RecursiveSCurHASA(max_depth=3, seed=42)
    rep2 = sana2.fit(X2tr, y2tr, universe_name="boltzmann_true_cooperativity")
    r2_sana2 = float(r2_score(y2te_c, sana2.predict(X2te)))
    has_true_epi = any(sp.kind == "prod" and set(sp.cols) == {0, 1} for sp in rep2.accepted_seams)
    sana2_decoys = sum(1 for sp in rep2.accepted_seams if any(c >= 2 for c in sp.cols if c < 5))
    r2_lasso2 = float(r2_score(y2te_c, LassoCV(cv=5, random_state=42).fit(poly.fit_transform(X2tr), y2tr).predict(poly.transform(X2te))))
    r2_rf2 = float(r2_score(y2te_c, RandomForestRegressor(n_estimators=200, random_state=42).fit(X2tr, y2tr).predict(X2te)))

    out["test2_true_cooperative_boltzmann"] = {
        "sana_chart": rep2.target_chart,
        "sana_r2_clean": round(r2_sana2, 5),
        "sana_seams": [sp.name for sp in rep2.accepted_seams],
        "true_tf1_tf2_recovered": has_true_epi,
        "sana_decoy_count": sana2_decoys,
        "poly_lasso_r2_clean": round(r2_lasso2, 5),
        "rf_r2_clean": round(r2_rf2, 5),
    }

    # -------------------------------------------------------------------------
    # TEST 3: CONFOUNDED CANCER DRIVER VS. PASSENGER -> OBLIQUE urH-ASA PROBE
    # -------------------------------------------------------------------------
    z_conf = rng.normal(0.0, 1.0, size=400)
    driver = z_conf + rng.normal(0.0, 0.04, size=400)
    passenger = z_conf + rng.normal(0.0, 0.04, size=400)
    decoy = rng.normal(0.0, 1.0, size=400)
    X_w0 = np.column_stack([driver, passenger, decoy])
    y_w0 = 2.0 * driver + rng.normal(0.0, 0.08, size=400)

    sana3 = RecursiveSCurHASA(max_depth=2, seed=42)
    rep3_w0 = sana3.fit(X_w0, y_w0, universe_name="cancer_wave0_confounded")
    prop = sana3.propose_oblique_intervention()
    v_star = prop.probe_vector  # Principal orthogonal eigenvector (roughly [1/sqrt(2), -1/sqrt(2), 0])

    # Run just 20 oblique HTS perturbations along v_star (CRISPRi driver vs passenger contrast!)
    amps = rng.uniform(-2.0, 2.0, size=20)
    X_w1 = np.outer(amps, v_star) + rng.normal(0.0, 0.05, size=(20, 3))
    y_w1 = 2.0 * X_w1[:, 0] + rng.normal(0.0, 0.08, size=20)

    X_comb = np.vstack([X_w0, X_w1])
    y_comb = np.concatenate([y_w0, y_w1])
    sana3_w1 = RecursiveSCurHASA(max_depth=2, seed=42)
    rep3_w1 = sana3_w1.fit(X_comb, y_comb, universe_name="cancer_wave1_oblique_resolved")

    # Compare passive Ridge (fails on counter-correlated interventional test!) vs SANA after 20 oblique probes
    X_int_test = np.column_stack([rng.uniform(-2, 2, 200), rng.uniform(-2, 2, 200), rng.uniform(-2, 2, 200)])
    y_int_test = 2.0 * X_int_test[:, 0]
    r2_passive_ridge = float(r2_score(y_int_test, RidgeCV().fit(X_w0, y_w0).predict(X_int_test)))
    r2_sana_after_oblique = float(r2_score(y_int_test, sana3_w1.predict(X_int_test)))

    out["test3_cancer_confounder_oblique_resolution"] = {
        "wave0_corr_driver_passenger": round(float(np.corrcoef(driver, passenger)[0, 1]), 5),
        "wave0_condition_number": rep3_w0.condition_number,
        "wave0_is_degenerate_f54": rep3_w0.is_degenerate_f54,
        "urhasa_oblique_probe_vector": [round(float(v), 4) for v in v_star],
        "urhasa_expected_info_gain_bits": round(prop.expected_info_gain_bits, 2),
        "passive_ridge_interventional_r2": round(r2_passive_ridge, 4),
        "sana_after_20_oblique_probes_r2": round(r2_sana_after_oblique, 5),
        "sana_wave1_seams": [sp.name for sp in rep3_w1.accepted_seams],
        "wave1_condition_number": rep3_w1.condition_number,
    }

    out_path = ROOT / "results" / "biophysics_antifog_sana.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
