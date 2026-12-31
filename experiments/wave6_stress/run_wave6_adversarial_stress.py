"""Wave-6 Adversarial Stress-Test & Bug-Hunting Suite (`experiments/wave6_stress/run_wave6_adversarial_stress.py`).

Probes 6 structurally tricky real-world & adversarial regimes designed to expose hidden engine
assumptions, performance cliffs, crashes, or statistical blind spots in SAN:
  S1: High-Dimensional Wide Data (`d = 2,000 >> n = 150`, correlated spectra + multiple-testing null)
  S2: Extreme Rare Events & Class Imbalance (Real FDA `ClinTox` + `1.2%` rare-event anomaly stress)
  S3: Messy Sensors (`50-sigma` cosmic-ray outliers, `NaN` dropouts, Real SILSO zero-inflated sunspots)
  S4: Native Multiclass (`K >= 3`: Real SDSS 3-class STAR/GALAXY/QSO + Real DermaMNIST 7-class)
  S5: Non-Euclidean & Constrained Geometry (Circular `0..360 deg` seam + Simplex `sum(x)=1` geochemistry)
  S6: Causal & Path-Dependent Traps (Simpson's Paradox sign-flip + Ferromagnetic Hysteresis loop)
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score

from san.hasa import KantorovichNovozhilovAbstractor
from san.hasa.spatial_2d_primitives import extract_2d_dataset_features
from san.session import MulticlassSAN, SANSession, SessionBudget

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "results" / "wave6_stress"
OUT.mkdir(parents=True, exist_ok=True)


def safe_call(fn):
    t0 = time.perf_counter()
    try:
        res = fn()
        res["wall_s"] = round(time.perf_counter() - t0, 3)
        res["status"] = res.get("status", "OK")
        return res
    except Exception as exc:
        return {
            "status": "CRASH",
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
            "wall_s": round(time.perf_counter() - t0, 3),
        }


# ---------------------------------------------------------------------------
# S1: Wide `d >> n` (d = 2,000, n_train = 150) Correlated Spectra + Null
# ---------------------------------------------------------------------------
def run_s1_wide_d_gt_n() -> Dict[str, Any]:
    rng = np.random.default_rng(6101)
    n_tr, n_va, n_te, d = 150, 80, 150, 2000

    def _gen_ar1(n: int) -> np.ndarray:
        Z = rng.normal(0.0, 1.0, (n, d))
        # Block-correlated wavelength channels (AR-1 along spectrum, rho=0.85)
        X = np.empty_like(Z)
        X[:, 0] = Z[:, 0]
        s = math.sqrt(1.0 - 0.85 ** 2)
        for j in range(1, d):
            X[:, j] = 0.85 * X[:, j - 1] + s * Z[:, j]
        return X

    X_tr, X_va, X_te = _gen_ar1(n_tr), _gen_ar1(n_va), _gen_ar1(n_te)
    y_tr = 2.0 * X_tr[:, 137] - 1.5 * X_tr[:, 842] + 1.2 * X_tr[:, 137] * X_tr[:, 842] + rng.normal(0, 0.25, n_tr)
    y_va = 2.0 * X_va[:, 137] - 1.5 * X_va[:, 842] + 1.2 * X_va[:, 137] * X_va[:, 842] + rng.normal(0, 0.25, n_va)
    y_te = 2.0 * X_te[:, 137] - 1.5 * X_te[:, 842] + 1.2 * X_te[:, 137] * X_te[:, 842]

    t_init0 = time.perf_counter()
    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        strategy={"interaction_order": 2, "rich_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=6),
        seed=6101,
    )
    t_init = time.perf_counter() - t_init0
    t_run0 = time.perf_counter()
    sess.run(max_rounds=6)
    t_run = time.perf_counter() - t_run0
    te_r2 = float(sess.evaluate_test(X_te, y_te)["r2"])

    # Strict d=2,000 multiple-testing null control!
    sn = SANSession(
        X_tr, rng.normal(0, 1, n_tr), X_va, rng.normal(0, 1, n_va),
        strategy={"interaction_order": 2, "rich_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=6),
        seed=6102,
    )
    sn.run(max_rounds=6)

    ridge = Ridge(alpha=10.0).fit(X_tr, y_tr)
    p_r = ridge.predict(X_te)
    ridge_r2 = float(1.0 - np.sum((y_te - p_r) ** 2) / np.sum((y_te - np.mean(y_te)) ** 2))

    return {
        "d": d,
        "n_train": n_tr,
        "init_wall_s": round(t_init, 3),
        "run_wall_s": round(t_run, 3),
        "san_test_r2": round(te_r2, 4),
        "ridge_test_r2": round(ridge_r2, 4),
        "san_rules": [sp.feature_id for sp in sess.active_features],
        "null_fd_d2000": len(sn.active_features),
        "null_rules": [sp.feature_id for sp in sn.active_features],
    }


# ---------------------------------------------------------------------------
# S2: Extreme Rare Events (`1.2%` positive rate + Real FDA ClinTox)
# ---------------------------------------------------------------------------
def run_s2_rare_events() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # S2a: Extreme 1.2% positive rate across 10 seeds (check zero-positive confirm split & Newton stability!)
    zero_pos_cf = 0
    crashes = 0
    n_found = 0
    aurocs = []
    null_fps = 0
    for s in range(10):
        rng = np.random.default_rng(6200 + s)
        n_tr, n_va, n_te = 800, 300, 500
        X = rng.normal(0, 1, (n_tr + n_va + n_te, 12))
        logits = -5.5 + 2.2 * X[:, 0] + 1.5 * X[:, 1]
        p = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.random(len(X)) < p).astype(float)
        if y[:n_tr].sum() < 2 or y[n_tr : n_tr + n_va].sum() < 2 or y[n_tr + n_va :].sum() < 2:
            continue
        try:
            sess = SANSession(
                X[:n_tr], y[:n_tr], X[n_tr : n_tr + n_va], y[n_tr : n_tr + n_va],
                budget=SessionBudget(max_rounds=6), seed=6200 + s,
            )
            if float(np.sum(sess.y_val[sess._val_confirm_idx])) == 0.0:
                zero_pos_cf += 1
            sess.run()
            if sess.active_features:
                n_found += 1
            aurocs.append(float(sess.evaluate_test(X[n_tr + n_va :], y[n_tr + n_va :])["auroc"]))
        except Exception as exc:
            crashes += 1
            out[f"seed_{s}_crash"] = f"{type(exc).__name__}: {exc}"

        # Rare-event null control
        y_n = rng.permutation(y)
        try:
            sn = SANSession(
                X[:n_tr], y_n[:n_tr], X[n_tr : n_tr + n_va], y_n[n_tr : n_tr + n_va],
                budget=SessionBudget(max_rounds=6), seed=7200 + s,
            )
            sn.run()
            if sn.active_features:
                null_fps += 1
        except Exception:
            crashes += 1

    out["extreme_1p2pct"] = {
        "n_seeds_run": len(aurocs) + crashes,
        "crashes": crashes,
        "zero_positive_val_confirm_splits": zero_pos_cf,
        "seeds_with_rules": n_found,
        "mean_test_auroc": round(float(np.mean(aurocs)), 4) if aurocs else None,
        "null_fps": null_fps,
    }

    # S2b: Real FDA ClinTox (`CT_TOX` ~7.5% rare positive rate, RDKit descriptors)
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    X_list, y_list = [], []
    with gzip.open(DATA / "wave2_domains" / "clintox_fda.csv.gz", "rt") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None:
                continue
            feats = [
                Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol),
                Descriptors.NumRotatableBonds(mol), Descriptors.RingCount(mol),
                Descriptors.FractionCSP3(mol), float(mol.GetNumHeavyAtoms()),
                Descriptors.BalabanJ(mol),
            ]
            if all(np.isfinite(feats)):
                X_list.append(feats)
                y_list.append(float(row["CT_TOX"]))
    Xc, yc = np.asarray(X_list, dtype=np.float64), np.asarray(y_list, dtype=np.float64)
    rng = np.random.default_rng(6210)
    perm = rng.permutation(len(yc))
    Xc, yc = Xc[perm], yc[perm]
    n1, n2 = int(0.6 * len(yc)), int(0.8 * len(yc))
    sc = SANSession(
        Xc[:n1], yc[:n1], Xc[n1:n2], yc[n1:n2],
        strategy={"interaction_order": 2, "rich_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=8), seed=6210,
    )
    sc.run()
    # Logistic baseline
    mu, sd = Xc[:n1].mean(0), np.maximum(Xc[:n1].std(0), 1e-8)
    lr = LogisticRegression(max_iter=500).fit((Xc[:n1] - mu) / sd, yc[:n1])
    lr_auc = float(roc_auc_score(yc[n2:], lr.predict_proba((Xc[n2:] - mu) / sd)[:, 1]))
    # Null
    ycn = rng.permutation(yc)
    scn = SANSession(Xc[:n1], ycn[:n1], Xc[n1:n2], ycn[n1:n2], budget=SessionBudget(max_rounds=6), seed=6211)
    scn.run()
    out["real_fda_clintox"] = {
        "n_total": len(yc),
        "pos_rate": round(float(np.mean(yc)), 4),
        "val_confirm_positives": int(np.sum(sc.y_val[sc._val_confirm_idx])),
        "h0_logistic_auroc": round(lr_auc, 4),
        "san_auroc": round(float(sc.evaluate_test(Xc[n2:], yc[n2:])["auroc"]), 4),
        "san_rules": [sp.feature_id for sp in sc.active_features],
        "null_fd": len(scn.active_features),
    }
    return out


# ---------------------------------------------------------------------------
# S3: Messy Sensors (`50-sigma` Outliers, `NaN` Dropouts, Real SILSO Sunspots)
# ---------------------------------------------------------------------------
def run_s3_messy_sensors() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # S3a: Real SILSO Sunspots (1749-2026, zero-inflated non-negative counts!)
    t_yr, sn = [], []
    with open(DATA / "wave6_stress" / "silso_sunspots_monthly.csv") as f:
        for line in f:
            parts = [p.strip() for p in line.split(";")]
            if len(parts) >= 4:
                val = float(parts[3])
                if val >= 0.0:
                    t_yr.append(float(parts[2]))
                    sn.append(val)
    t_yr = np.asarray(t_yr, dtype=np.float64)
    sn = np.asarray(sn, dtype=np.float64)
    # Predict sunspot number at t from lags (t-1, t-3, t-12, t-132 [11-yr cycle]) + calendar phase
    lags = [1, 3, 6, 12, 66, 132]
    mx = max(lags)
    X_s = np.column_stack([sn[mx - L : len(sn) - L] for L in lags] + [np.sin(2 * np.pi * t_yr[mx:] / 11.0), np.cos(2 * np.pi * t_yr[mx:] / 11.0)])
    y_s = sn[mx:]
    # Chronological split: train 1760-1920, val 1920-1976, OOD test 1976-2026!
    n_tot = len(y_s)
    i1, i2 = int(0.60 * n_tot), int(0.80 * n_tot)
    ss = SANSession(
        X_s[:i1], y_s[:i1], X_s[i1:i2], y_s[i1:i2],
        feature_names=[f"lag_{L}m" for L in lags] + ["sin_11y", "cos_11y"],
        strategy={"interaction_order": 2, "rich_primitives": "on_demand", "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=8), seed=6301,
    )
    ss.run()
    pred_ood = ss.predict(X_s[i2:]).mean
    out["real_silso_sunspots"] = {
        "n_months": n_tot,
        "n_exact_zeros_in_y": int(np.sum(y_s == 0.0)),
        "target_chart": ss.target_chart,
        "ood_50yr_r2": round(float(ss.evaluate_test(X_s[i2:], y_s[i2:])["r2"]), 4),
        "ood_50yr_rmse": round(float(ss.evaluate_test(X_s[i2:], y_s[i2:])["rmse"]), 2),
        "n_negative_predictions": int(np.sum(pred_ood < 0.0)),
        "min_pred": round(float(np.min(pred_ood)), 2),
        "rules": [sp.feature_id for sp in ss.active_features],
    }

    # S3b: 50-sigma Cosmic-Ray Outliers (1% corrupted y in train AND val!)
    rng = np.random.default_rng(6302)
    X_o = rng.normal(0, 1, (1000, 8))
    y_clean = 2.0 * X_o[:, 0] - 1.5 * X_o[:, 1]
    y_obs = y_clean + rng.normal(0, 0.1, 1000)
    # Inject 1% massive 50-sigma cosmic-ray spikes in train & val!
    spike_tr = rng.choice(500, 5, replace=False)
    spike_va = 500 + rng.choice(250, 3, replace=False)
    y_obs[spike_tr] += 50.0
    y_obs[spike_va] += 50.0
    so = SANSession(
        X_o[:500], y_obs[:500], X_o[500:750], y_obs[500:750],
        strategy={"interaction_order": 2, "rich_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=6), seed=6302,
    )
    so.run()
    so_rob = SANSession(
        X_o[:500], y_obs[:500], X_o[500:750], y_obs[500:750],
        strategy={"interaction_order": 2, "robust_loss": "student_t"},
        budget=SessionBudget(max_rounds=6), seed=6302,
    )
    so_rob.run()
    out["outlier_50sigma_1pct"] = {
        "gaussian_san_rules": [sp.feature_id for sp in so.active_features],
        "gaussian_clean_test_r2": round(float(so.evaluate_test(X_o[750:], y_clean[750:])["r2"]), 4),
        "student_t_san_rules": [sp.feature_id for sp in so_rob.active_features],
        "student_t_san_weights": [round(float(w), 3) for w in so_rob.weights_],
        "student_t_clean_test_r2": round(float(so_rob.evaluate_test(X_o[750:], y_clean[750:])["r2"]), 4),
        "student_t_clean_test_rmse": round(float(so_rob.evaluate_test(X_o[750:], y_clean[750:])["rmse"]), 4),
    }

    # S3c: NaN Sensor Dropout on Nonzero-Mean Sensors (`mean=120, std=10`, 5% NaN!)
    X_nz = rng.normal(120.0, 10.0, (800, 4))
    y_nz = 2.0 * X_nz[:, 0] - 1.5 * X_nz[:, 1]
    X_nan = X_nz.copy()
    X_nan[rng.random(X_nan.shape) < 0.05] = np.nan
    out["nan_sensor_5pct_nonzero_mean"] = safe_call(lambda: _run_nan_probe(X_nan, X_nz, y_nz))
    return out


def _run_nan_probe(X_nan: np.ndarray, X_clean: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    s = SANSession(X_nan[:400], y[:400], X_nan[400:600], y[400:600], budget=SessionBudget(max_rounds=5), seed=6303)
    s.run()
    p = s.predict(X_nan[600:]).mean
    return {
        "n_rules": len(s.active_features),
        "rules": [(sp.feature_id, round(float(w), 3)) for sp, w in zip(s.active_features, s.weights_)],
        "weights_all_finite": bool(np.all(np.isfinite(s.weights_))) and math.isfinite(s.bias_),
        "pred_nan_frac": round(float(np.mean(~np.isfinite(p))), 4),
        "clean_test_r2": round(float(s.evaluate_test(X_clean[600:], y[600:])["r2"]), 4),
        "nan_test_r2": round(float(s.evaluate_test(X_nan[600:], y[600:])["r2"]), 4),
    }


# ---------------------------------------------------------------------------
# S4: Native Multiclass (`K >= 3` — SDSS 3-class + DermaMNIST 7-class)
# ---------------------------------------------------------------------------
def run_s4_multiclass() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # S4a: Real DermaMNIST 7-Class (check naive integer label-ordering sensitivity vs OvR SAN!)
    dm = np.load(DATA / "wave5_med_blind" / "dermamnist.npz")
    Xtr, _, _ = extract_2d_dataset_features(dm["train_images"][:2000])
    Xva, _, _ = extract_2d_dataset_features(dm["val_images"][:600])
    Xte, _, _ = extract_2d_dataset_features(dm["test_images"][:800])
    ytr = dm["train_labels"][:2000].ravel().astype(np.int64)
    yva = dm["val_labels"][:600].ravel().astype(np.int64)
    yte = dm["test_labels"][:800].ravel().astype(np.int64)
    # Test naive integer SAN under original vs permuted class IDs!
    s_naive = SANSession(Xtr, ytr.astype(float), Xva, yva.astype(float), budget=SessionBudget(max_rounds=6), seed=6420)
    s_naive.run()
    acc_naive7 = float(accuracy_score(yte, np.clip(np.rint(s_naive.predict(Xte).mean), 0, 6)))
    perm_map = np.array([3, 6, 0, 5, 1, 4, 2], dtype=np.int64)
    inv_map = np.argsort(perm_map)
    s_naive_p = SANSession(Xtr, perm_map[ytr].astype(float), Xva, perm_map[yva].astype(float), budget=SessionBudget(max_rounds=6), seed=6420)
    s_naive_p.run()
    pred_p = inv_map[np.clip(np.rint(s_naive_p.predict(Xte).mean).astype(int), 0, 6)]
    acc_naive7_perm = float(accuracy_score(yte, pred_p))
    # Compare against native label-permutation-invariant MulticlassSAN & Multinomial Logistic
    mc7 = MulticlassSAN(Xtr, ytr, Xva, yva, budget=SessionBudget(max_rounds=5), seed=6430).run()
    m_mc7 = mc7.evaluate_test(Xte, yte)
    mc7_p = MulticlassSAN(Xtr, perm_map[ytr], Xva, perm_map[yva], budget=SessionBudget(max_rounds=5), seed=6430).run()
    m_mc7_p = mc7_p.evaluate_test(Xte, perm_map[yte])
    mu7, sd7 = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-8)
    acc_lr7 = float(accuracy_score(yte, LogisticRegression(max_iter=500).fit((Xtr - mu7) / sd7, ytr).predict((Xte - mu7) / sd7)))
    out["real_derma_7class"] = {
        "naive_integer_san_acc_order1": round(acc_naive7, 4),
        "naive_integer_san_acc_order2": round(acc_naive7_perm, 4),
        "naive_order_artifact_gap": round(abs(acc_naive7 - acc_naive7_perm), 4),
        "multiclass_san_acc_order1": m_mc7["accuracy"],
        "multiclass_san_acc_order2": m_mc7_p["accuracy"],
        "multiclass_san_order_gap": round(abs(m_mc7["accuracy"] - m_mc7_p["accuracy"]), 6),
        "multiclass_san_rules_per_class": m_mc7["rules_per_class"],
        "multinomial_logistic_acc": round(acc_lr7, 4),
    }

    # S4b: Clean 3-Class Synthetic (symmetric 3 clusters -> proves label-ordering artifact cleanly!)
    rng = np.random.default_rng(6401)
    centers = np.array([[0.0, 2.5], [-2.2, -1.3], [2.2, -1.3]])
    y3 = rng.integers(0, 3, size=1200)
    X3 = centers[y3] + rng.normal(0, 0.7, (1200, 2))
    X3 = np.hstack([X3, rng.normal(0, 1, (1200, 4))])
    s3_a = SANSession(X3[:600], y3[:600].astype(float), X3[600:900], y3[600:900].astype(float), budget=SessionBudget(max_rounds=6), seed=6401)
    s3_a.run()
    acc3_a = float(accuracy_score(y3[900:], np.clip(np.rint(s3_a.predict(X3[900:]).mean), 0, 2)))
    p3 = np.array([2, 0, 1])
    inv3 = np.argsort(p3)
    s3_b = SANSession(X3[:600], p3[y3[:600]].astype(float), X3[600:900], p3[y3[600:900]].astype(float), budget=SessionBudget(max_rounds=6), seed=6401)
    s3_b.run()
    acc3_b = float(accuracy_score(y3[900:], inv3[np.clip(np.rint(s3_b.predict(X3[900:]).mean).astype(int), 0, 2)]))
    ovr3 = np.column_stack([
        (lambda sk: (sk.run(), sk.predict(X3[900:]).mean)[1])(
            SANSession(X3[:600], (y3[:600] == k).astype(float), X3[600:900], (y3[600:900] == k).astype(float), budget=SessionBudget(max_rounds=5), seed=6440 + k)
        )
        for k in range(3)
    ])
    out["synthetic_3class_symmetry"] = {
        "naive_integer_san_acc_order1": round(acc3_a, 4),
        "naive_integer_san_acc_order2": round(acc3_b, 4),
        "ovr_binary_san_acc": round(float(accuracy_score(y3[900:], np.argmax(ovr3, axis=1))), 4),
    }
    return out


# ---------------------------------------------------------------------------
# S5: Non-Euclidean Geometry (Degrees 0..360 Seam + Compositional Simplex sum=1)
# ---------------------------------------------------------------------------
def run_s5_geometry() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    rng = np.random.default_rng(6501)

    # S5a: Circular angles in RAW DEGREES [0, 360) vs RADIANS!
    deg = rng.uniform(0.0, 360.0, (1000, 4))
    y_circ = np.cos(np.deg2rad(deg[:, 0] - deg[:, 1])) + rng.normal(0, 0.05, 1000)
    s_deg = SANSession(
        deg[:500], y_circ[:500], deg[500:750], y_circ[500:750],
        feature_units=["deg", "deg", "deg", "deg"],
        strategy={"interaction_order": 2, "rich_primitives": True, "enable_odd_primitives": True},
        budget=SessionBudget(max_rounds=8), seed=6501,
    )
    s_deg.run()
    rad = np.deg2rad(deg)
    s_rad = SANSession(
        rad[:500], y_circ[:500], rad[500:750], y_circ[500:750],
        feature_units=["rad", "rad", "rad", "rad"],
        strategy={"interaction_order": 2, "rich_primitives": True},
        budget=SessionBudget(max_rounds=8), seed=6501,
    )
    s_rad.run()
    out["circular_angle_seam"] = {
        "raw_degrees_test_r2": round(float(s_deg.evaluate_test(deg[750:], y_circ[750:])["r2"]), 4),
        "raw_degrees_rules": [sp.feature_id for sp in s_deg.active_features],
        "radians_test_r2": round(float(s_rad.evaluate_test(rad[750:], y_circ[750:])["r2"]), 4),
        "radians_rules": [sp.feature_id for sp in s_rad.active_features],
    }

    # S5b: Compositional Simplex (`sum(x) = 1`, exact rank deficiency + Aitchison log-ratio!)
    Xc = rng.dirichlet(np.ones(6) * 2.0, size=1000)
    yc = 2.0 * np.log(Xc[:, 0] / Xc[:, 1]) + rng.normal(0, 0.08, 1000)
    sc = SANSession(
        Xc[:500], yc[:500], Xc[500:750], yc[500:750],
        strategy={"interaction_order": 2, "rich_primitives": "on_demand", "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=8), seed=6502,
    )
    sc.run()
    scn = SANSession(
        Xc[:500], rng.normal(0, 1, 500), Xc[500:750], rng.normal(0, 1, 250),
        strategy={"interaction_order": 2, "rich_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=6), seed=6503,
    )
    scn.run()
    out["compositional_simplex"] = {
        "test_r2": round(float(sc.evaluate_test(Xc[750:], yc[750:])["r2"]), 4),
        "rules": [sp.feature_id for sp in sc.active_features],
        "cov_inv_finite": bool(np.all(np.isfinite(sc.cov_inv_))),
        "null_fd": len(scn.active_features),
    }
    return out


# ---------------------------------------------------------------------------
# S6: Causal & Path-Dependent Traps (Simpson's Paradox + Magnetic Hysteresis)
# ---------------------------------------------------------------------------
def run_s6_causal_and_hysteresis() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    rng = np.random.default_rng(6601)

    # S6a: Simpson's Paradox across 5 hospital sites!
    # Within EVERY site: y = +2.0 * dose + baseline_site (positive effect of dose!)
    # Across sites: sicker sites have higher baseline_site = -4.0 * site_id, and higher dose = +1.0 * site_id
    # -> Pooled slope of y vs dose is NEGATIVE (-2.0)!
    n_per = 200
    X_list, y_list, g_list = [], [], []
    ctx_tr, ctx_te = {}, {}
    for g in range(5):
        dose = rng.normal(loc=1.5 * g, scale=0.6, size=n_per)
        noise_feat = rng.normal(0, 1, n_per)
        y_g = 2.0 * dose - 6.0 * g + rng.normal(0, 0.3, n_per)
        Xg = np.column_stack([dose, noise_feat])
        X_list.append(Xg)
        y_list.append(y_g)
        g_list.extend([f"site_{g}"] * n_per)
        ctx_tr[f"site_{g}"] = (Xg[:140], (y_g[:140] > np.median(y_g[:140])).astype(float))
        ctx_te[f"site_{g}"] = (Xg[140:], (y_g[140:] > np.median(y_g[:140])).astype(float))
    Xp = np.vstack(X_list)
    yp = np.concatenate(y_list)
    gp = np.array(g_list)
    perm = rng.permutation(len(yp))
    Xp, yp, gp = Xp[perm], yp[perm], gp[perm]
    # Pooled SAN (blind to site ID)
    sp = SANSession(Xp[:600], yp[:600], Xp[600:800], yp[600:800], budget=SessionBudget(max_rounds=4), seed=6601)
    sp.run()
    # Site-aware SAN (given site indicator column)
    site_num = np.array([float(s.split("_")[1]) for s in gp])[:, None]
    X_with_site = np.hstack([Xp, site_num])
    ss_site = SANSession(X_with_site[:600], yp[:600], X_with_site[600:800], yp[600:800], budget=SessionBudget(max_rounds=6), seed=6601)
    ss_site.run()
    # Group-disjoint val_groups test (sites 0..2 train, sites 3..4 val -> OOD site extrapolation!)
    mask_tr = site_num.ravel() <= 2
    s_grp = SANSession(
        Xp[mask_tr], yp[mask_tr], Xp[~mask_tr], yp[~mask_tr],
        val_groups=gp[~mask_tr], budget=SessionBudget(max_rounds=4), seed=6602,
    )
    s_grp.run()
    out["simpsons_paradox"] = {
        "true_within_site_slope": +2.0,
        "pooled_san_dose_weight": round(float(sp.weights_[0]), 3) if len(sp.weights_) else 0.0,
        "pooled_san_sign_flipped": bool(len(sp.weights_) > 0 and sp.weights_[0] < 0),
        "site_aware_san_rules": [(sp_.feature_id, round(float(w), 3)) for sp_, w in zip(ss_site.active_features, ss_site.weights_)],
        "val_groups_unseen_sites_rules": [(sp_.feature_id, round(float(w), 3)) for sp_, w in zip(s_grp.active_features, s_grp.weights_)],
    }

    # S6b: Ferromagnetic Hysteresis Loop (same H has TWO different magnetizations M!)
    # Up-branch: M = tanh(2*(H - 0.8)); Down-branch: M = tanh(2*(H + 0.8))
    H = rng.uniform(-2.5, 2.5, 1000)
    branch = rng.choice([-1.0, 1.0], 1000)  # -1 = down, +1 = up
    M = np.tanh(2.0 * (H - 0.8 * branch)) + rng.normal(0, 0.04, 1000)
    X_memless = np.column_stack([H, rng.normal(0, 1, 1000)])
    X_with_dir = np.column_stack([H, branch, rng.normal(0, 1, 1000)])
    s_ml = SANSession(
        X_memless[:500], M[:500], X_memless[500:750], M[500:750],
        strategy={"interaction_order": 2, "rich_primitives": True}, budget=SessionBudget(max_rounds=6), seed=6610,
    )
    s_ml.run()
    s_wd = SANSession(
        X_with_dir[:500], M[:500], X_with_dir[500:750], M[500:750],
        strategy={"interaction_order": 2, "rich_primitives": True, "enable_odd_primitives": True},
        budget=SessionBudget(max_rounds=8), seed=6610,
    )
    s_wd.run()
    # KN with branch contexts ("ramp_up" vs "ramp_down") on binary magnetization sign (M > 0)
    kn = KantorovichNovozhilovAbstractor()
    kn.fit({
        "ramp_up": (X_memless[:500][branch[:500] > 0], (M[:500][branch[:500] > 0] > 0).astype(float)),
        "ramp_down": (X_memless[:500][branch[:500] < 0], (M[:500][branch[:500] < 0] > 0).astype(float)),
    })
    p_up = kn.predict_proba("ramp_up", X_memless[750:][branch[750:] > 0])
    p_dn = kn.predict_proba("ramp_down", X_memless[750:][branch[750:] < 0])
    kn_auc = 0.5 * (
        roc_auc_score((M[750:][branch[750:] > 0] > 0).astype(float), p_up)
        + roc_auc_score((M[750:][branch[750:] < 0] > 0).astype(float), p_dn)
    )
    out["ferromagnetic_hysteresis"] = {
        "memoryless_san_r2": round(float(s_ml.evaluate_test(X_memless[750:], M[750:])["r2"]), 4),
        "memoryless_rules": [sp_.feature_id for sp_ in s_ml.active_features],
        "branch_aware_san_r2": round(float(s_wd.evaluate_test(X_with_dir[750:], M[750:])["r2"]), 4),
        "branch_aware_rules": [sp_.feature_id for sp_ in s_wd.active_features],
        "kn_context_split_clusters": len(kn.clusters_),
        "kn_hysteresis_sign_auroc": round(float(kn_auc), 4),
    }
    return out


def main() -> None:
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}
    sections = [
        ("S1_wide_d2000_n150", run_s1_wide_d_gt_n),
        ("S2_rare_events", run_s2_rare_events),
        ("S3_messy_sensors", run_s3_messy_sensors),
        ("S4_multiclass", run_s4_multiclass),
        ("S5_geometry", run_s5_geometry),
        ("S6_causal_hysteresis", run_s6_causal_and_hysteresis),
    ]
    for name, fn in sections:
        print(f"\n=== {name} ===")
        r = safe_call(fn)
        results[name] = r
        print(json.dumps(r, indent=2))

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    out_path = OUT / "wave6_stress_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path} in {results['total_wall_s']}s")


if __name__ == "__main__":
    main()
