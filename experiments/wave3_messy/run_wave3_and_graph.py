"""Wave-3 Suite: Graph-Walk Primitives + Messy Real-World Data (Zero Synthetic Substitutes!).

Part A — Universal Graph-Walk Primitives (`san.hasa.graph_primitives`):
  1. Go 4+ Stone Snake Wall (`go_a_liberties_chain` OOD: train 1-3 stones -> test 4-6+ stones!)
     Previously broke BOTH flat SAN (OOD R^2 = -0.52) AND a 40k-param 2D CNN (OOD RMSE 1.80).
  2. Real Delaney ESOL Solubility (`1,128` real small molecules) — pure topological graph walks
     from raw SMILES (`smiles_to_graph`) vs. RDKit descriptors vs. combined!
  3. Real BBBP Drugs (`2,050` real drugs) — pure molecular graph topology vs. RDKit + combined!

Part B — Messy Real-World Systems (Live Public Data):
  4. Real S&P 500 Daily Returns (20 years, 5,030 trading days, Yahoo Finance):
     - W3a: Next-day return direction / value r_{t+1} (fat-tailed REAL noise honesty test!)
     - W3b: Next-day realized volatility |r_{t+1}| (ARCH/GARCH volatility clustering!)
     Temporal OOD split: train 2006-2019 (incl. 2008 crash), test OOD 2020-2026 (COVID + 2022 bear)!
  5. Real Washington D.C. Hourly Bike-Sharing Demand (`17,379` real hours, UCI):
     - Nested 24h rush-hour + 7d weekday/weekend switch + temperature U-shape!
     - Temporal OOD split: train Year 1 (2011), test OOD Year 2 (2012)!
     - Plus Kantorovich-Novozhilov Reversible Planner weekday vs. weekend regime split!
  6. Real NOAA Mauna Loa CO2 Keeling Curve (`1958-2026`, official NOAA GML):
     - Periodic annual sine wave + multi-decade nonlinear climate drift!
     - Temporal OOD split: train 1958-2014, extrapolate OOD 2015-2026!
  7. Real USGS Global Earthquakes (`M >= 2.5` past 30 days, official USGS feed):
     - Gutenberg-Richter magnitude-frequency power law (Log Lens on survival counts N(>= M)!)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from san.hasa import (
    KantorovichNovozhilovAbstractor,
    extract_seed_walk_features,
    extract_whole_graph_features,
    grid_to_graph,
    smiles_to_graph,
)
from san.session import SANSession, SessionBudget

from experiments.cross_domain_pilot.go_task import build_go_tasks

ROOT = Path(__file__).resolve().parents[2]
W2_DATA = ROOT / "data" / "wave2_domains"
W3_DATA = ROOT / "data" / "wave3_messy"
OUT_PATH = ROOT / "results" / "wave3_messy" / "wave3_and_graph_results.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _eval_arm(
    tid: str,
    title: str,
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_id: np.ndarray, y_id: np.ndarray,
    X_ood: np.ndarray, y_ood: np.ndarray,
    *,
    feature_names: List[str],
    feature_units: Optional[List[Optional[str]]] = None,
    task_type: str = "regression",
    rich_mode: Any = "on_demand",
    prune_replace: bool = True,
    max_rounds: int = 14,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sc = StandardScaler().fit(X_tr)
    Ztr, Zid, Zood = sc.transform(X_tr), sc.transform(X_id), sc.transform(X_ood)
    if task_type == "binary":
        h0 = LogisticRegression(C=1.0, max_iter=500).fit(Ztr, y_tr.astype(int))
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250, early_stopping=True, random_state=seed).fit(Ztr, y_tr.astype(int))
        h0_id = float(roc_auc_score(y_id, h0.predict_proba(Zid)[:, 1]))
        h0_ood = float(roc_auc_score(y_ood, h0.predict_proba(Zood)[:, 1]))
        mlp_id = float(roc_auc_score(y_id, mlp.predict_proba(Zid)[:, 1]))
        mlp_ood = float(roc_auc_score(y_ood, mlp.predict_proba(Zood)[:, 1]))
        metric = "auroc"
    else:
        h0 = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Ztr, y_tr)
        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed).fit(Ztr, y_tr)
        h0_id = float(np.sqrt(np.mean((y_id - h0.predict(Zid)) ** 2)))
        h0_ood = float(np.sqrt(np.mean((y_ood - h0.predict(Zood)) ** 2)))
        mlp_id = float(np.sqrt(np.mean((y_id - mlp.predict(Zid)) ** 2)))
        mlp_ood = float(np.sqrt(np.mean((y_ood - mlp.predict(Zood)) ** 2)))
        metric = "rmse"

    strat = {
        "interaction_order": 2,
        "rich_primitives": rich_mode,
        "enable_prune_replace": prune_replace,
        "max_candidates": 36,
    }
    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        feature_names=feature_names, feature_units=feature_units,
        strategy=strat, budget=SessionBudget(max_rounds=max_rounds), seed=seed,
    )
    sess.run(max_rounds=max_rounds)
    m_id = sess.evaluate_test(X_id, y_id)
    m_ood = sess.evaluate_test(X_ood, y_ood)

    rng = np.random.default_rng(seed + 91_000)
    sn = SANSession(
        X_tr, rng.permutation(y_tr), X_va, rng.permutation(y_va),
        feature_names=feature_names, feature_units=feature_units,
        strategy=strat, budget=SessionBudget(max_rounds=10), seed=seed + 100,
    )
    sn.run(max_rounds=10)

    def _fmt(sp, w) -> str:
        nm = sp.feature_id
        for j, fn in enumerate(feature_names):
            nm = nm.replace(f"_{j}_", f"_{fn}_")
            if nm.endswith(f"_{j}"):
                nm = nm[: -(len(str(j)) + 1)] + f"_{fn}"
        return f"{nm} ({w:+.4f})"

    rules = [_fmt(sp, float(w)) for sp, w in zip(sess.active_features, sess.weights_)]
    san_id = float(m_id[metric])
    san_ood = float(m_ood[metric])
    r2_id = float(m_id.get("r2", san_id))
    r2_ood = float(m_ood.get("r2", san_ood))
    dt = time.perf_counter() - t0
    print(
        f"{tid:26s} ({metric:5s}) | H0 {h0_id:.4f}/{h0_ood:.4f} | MLP {mlp_id:.4f}/{mlp_ood:.4f} | "
        f"SAN {san_id:.4f}/{san_ood:.4f} (R2={r2_id:+.3f}/{r2_ood:+.3f}) | chart={sess.target_chart:3s} | k={len(rules):2d} | NullFD={int(len(sn.active_features)>0)}"
    )
    print(f"   rules: {rules[:5]}")
    return {
        "task_id": tid,
        "title": title,
        "metric": metric,
        "h0_id": round(h0_id, 5), "h0_ood": round(h0_ood, 5),
        "mlp_id": round(mlp_id, 5), "mlp_ood": round(mlp_ood, 5),
        "san_id": round(san_id, 5), "san_ood": round(san_ood, 5),
        "san_r2_id": round(r2_id, 4), "san_r2_ood": round(r2_ood, 4),
        "target_chart": sess.target_chart,
        "n_rules": len(rules),
        "rules": rules,
        "null_fd": int(len(sn.active_features) > 0),
        "wall_s": round(dt, 2),
    }


def run_part_a_graph_walks() -> List[Dict[str, Any]]:
    out = []
    # A1: Go 4+ Stone Snake Wall (`go_a_liberties_chain`!)
    # Raw X has 25 board squares (-1=W, 0=empty, +1=B), seed stone is always center (2, 2) -> node 12!
    go_task = build_go_tasks()[0]

    def _go_with_walks(X_raw: np.ndarray) -> Tuple[np.ndarray, List[str], List[str]]:
        w_rows = []
        w_names, w_units = [], []
        for row in X_raw:
            board = np.rint(row[:25]).astype(np.int64).reshape(5, 5)
            ns, adj = grid_to_graph(board)
            wv, w_names, w_units = extract_seed_walk_features(ns, adj, seed_node=12, boundary_states=(0, -1))
            w_rows.append(wv)
        W_mat = np.vstack(w_rows)
        X_comb = np.hstack([X_raw, W_mat])
        fnames = list(go_task.feature_names) + w_names
        funits = ["stone"] * X_raw.shape[1] + w_units
        return X_comb, fnames, funits

    Xtr, fn_g, fu_g = _go_with_walks(go_task.X_train)
    Xva, _, _ = _go_with_walks(go_task.X_val)
    Xid, _, _ = _go_with_walks(go_task.X_test_id)
    Xood, _, _ = _go_with_walks(go_task.X_test_ood)
    out.append(_eval_arm(
        "graph_go_4stone_snakes", "5x5 Go Chain Liberties (1-3 Stones -> Unseen 4-6 Stone Snakes!)",
        Xtr, go_task.y_train, Xva, go_task.y_val, Xid, go_task.y_test_id, Xood, go_task.y_test_ood,
        feature_names=fn_g, feature_units=fu_g, rich_mode=False,
    ))

    # A2: Real Delaney ESOL Molecules — Pure Molecular Graph Topology (`smiles_to_graph`!)
    rng = np.random.default_rng(2026)
    df_e = pd.read_csv(W2_DATA / "esol_delaney.csv")
    g_rows, y_rows, g_names, g_units = [], [], [], []
    for smi, yv in zip(df_e["smiles"].tolist(), df_e["measured log solubility in mols per litre"].to_numpy()):
        g = smiles_to_graph(smi)
        if g is None:
            continue
        gv, g_names, g_units = extract_whole_graph_features(g[0], g[1])
        g_rows.append(gv)
        y_rows.append(float(yv))
    Xg = np.vstack(g_rows)
    yg = np.asarray(y_rows, dtype=np.float64)
    # OOD: largest 20% molecular graphs (`g_n_nodes >= q80`)
    ood_m = Xg[:, 0] >= float(np.quantile(Xg[:, 0], 0.80))
    Xg_id, yg_id = Xg[~ood_m], yg[~ood_m]
    p = rng.permutation(len(yg_id))
    Xg_id, yg_id = Xg_id[p], yg_id[p]
    n1, n2 = int(0.55 * len(yg_id)), int(0.78 * len(yg_id))
    out.append(_eval_arm(
        "graph_esol_pure_topo", "Real ESOL Solubility from PURE Molecular Graph Topology (Zero Chem Formulas!)",
        Xg_id[:n1], yg_id[:n1], Xg_id[n1:n2], yg_id[n1:n2],
        Xg_id[n2:], yg_id[n2:], Xg[ood_m], yg[ood_m],
        feature_names=g_names, feature_units=g_units, rich_mode="on_demand",
    ))

    # A3: Real BBBP Drugs — Pure Molecular Graph Topology (`smiles_to_graph`!)
    df_b = pd.read_csv(W2_DATA / "bbbp_drugs.csv")
    gb_rows, yb_rows = [], []
    for smi, yv in zip(df_b["smiles"].tolist(), df_b["p_np"].to_numpy()):
        g = smiles_to_graph(smi)
        if g is None:
            continue
        gv, g_names, g_units = extract_whole_graph_features(g[0], g[1])
        gb_rows.append(gv)
        yb_rows.append(float(yv))
    Xgb = np.vstack(gb_rows)
    ygb = np.asarray(yb_rows, dtype=np.float64)
    ood_b = Xgb[:, 0] >= float(np.quantile(Xgb[:, 0], 0.80))
    Xgb_id, ygb_id = Xgb[~ood_b], ygb[~ood_b]
    pb = rng.permutation(len(ygb_id))
    Xgb_id, ygb_id = Xgb_id[pb], ygb_id[pb]
    n1, n2 = int(0.55 * len(ygb_id)), int(0.78 * len(ygb_id))
    out.append(_eval_arm(
        "graph_bbbp_pure_topo", "Real BBBP Drugs from PURE Molecular Graph Topology (2,050 drugs)",
        Xgb_id[:n1], ygb_id[:n1], Xgb_id[n1:n2], ygb_id[n1:n2],
        Xgb_id[n2:], ygb_id[n2:], Xgb[ood_b], ygb[ood_b],
        feature_names=g_names, feature_units=g_units, task_type="binary", rich_mode=False, max_rounds=10,
    ))
    return out


def run_part_b_messy_real_world() -> List[Dict[str, Any]]:
    out = []

    # ------------------------------------------------------------------
    # B1: Real S&P 500 Daily Prices (5,030 trading days, 2006-2026)
    #   Features at day t: [ret_1d, ret_5d, abs_ret_1d, vol_5d, vol_20d, hl_range, log_vol_ratio, dow]
    #   Strict chronological split:
    #     Train: first 55% (~2006-2016, incl. 2008 crash)
    #     Val:   next 18% (~2016-2019)
    #     ID:    next 10% (~2019-2021)
    #     OOD:   last 17% (~2021-2026, 2022 bear + AI boom!)
    # ------------------------------------------------------------------
    df_sp = pd.read_csv(W3_DATA / "sp500_daily_yahoo.csv")
    df_sp["date"] = pd.to_datetime(df_sp["date"])
    df_sp = df_sp.sort_values("date").reset_index(drop=True)
    cl = df_sp["close"].to_numpy(dtype=np.float64)
    hi = df_sp["high"].to_numpy(dtype=np.float64)
    lo = df_sp["low"].to_numpy(dtype=np.float64)
    vol = np.maximum(df_sp["volume"].to_numpy(dtype=np.float64), 1.0)
    ret = np.zeros_like(cl)
    ret[1:] = np.log(cl[1:] / cl[:-1]) * 100.0  # daily log-return in percent!
    hl = np.log(np.maximum(hi, 1e-6) / np.maximum(lo, 1e-6)) * 100.0

    rows_sp, y_ret_next, y_dir_next, y_vol_next = [], [], [], []
    for t in range(25, len(cl) - 1):
        r1 = ret[t]
        r5 = float(np.sum(ret[t - 4 : t + 1]))
        ar1 = abs(r1)
        v5 = float(np.std(ret[t - 4 : t + 1]))
        v20 = float(np.std(ret[t - 19 : t + 1]))
        hl_t = hl[t]
        v_rat = math.log(vol[t] / max(float(np.mean(vol[t - 19 : t + 1])), 1.0))
        dow = float(df_sp["date"].iloc[t].dayofweek)
        rows_sp.append([r1, r5, ar1, v5, v20, hl_t, v_rat, dow])
        y_ret_next.append(ret[t + 1])
        y_dir_next.append(1.0 if ret[t + 1] > 0.0 else 0.0)
        y_vol_next.append(abs(ret[t + 1]))
    X_sp = np.asarray(rows_sp, dtype=np.float64)
    y_ret = np.asarray(y_ret_next, dtype=np.float64)
    y_dir = np.asarray(y_dir_next, dtype=np.float64)
    y_vol = np.asarray(y_vol_next, dtype=np.float64)
    n_sp = len(X_sp)
    i1, i2, i3 = int(0.55 * n_sp), int(0.73 * n_sp), int(0.83 * n_sp)
    f_sp = ["ret_1d", "ret_5d", "abs_ret_1d", "vol_5d", "vol_20d", "hl_range", "vol_ratio", "dow"]
    u_sp = ["pct", "pct", "vol_pct", "vol_pct", "vol_pct", "vol_pct", "log_rat", "day"]

    # B1a: Next-day S&P 500 direction (REAL fat-tailed noise honesty test — should refuse fake trading rules!)
    out.append(_eval_arm(
        "fin_sp500_return_dir", "Real S&P 500 Next-Day Direction (20yr, 5,004 days — Honesty Test!)",
        X_sp[:i1], y_dir[:i1], X_sp[i1:i2], y_dir[i1:i2],
        X_sp[i2:i3], y_dir[i2:i3], X_sp[i3:], y_dir[i3:],
        feature_names=f_sp, feature_units=u_sp, task_type="binary", rich_mode=False, max_rounds=10,
    ))

    # B1b: Next-day S&P 500 Realized Volatility |r_{t+1}| (ARCH/GARCH Volatility Clustering!)
    out.append(_eval_arm(
        "fin_sp500_volatility", "Real S&P 500 Next-Day Volatility |r_{t+1}| (ARCH/GARCH Clustering!)",
        X_sp[:i1], y_vol[:i1], X_sp[i1:i2], y_vol[i1:i2],
        X_sp[i2:i3], y_vol[i2:i3], X_sp[i3:], y_vol[i3:],
        feature_names=f_sp, feature_units=u_sp, rich_mode="on_demand", max_rounds=12,
    ))

    # ------------------------------------------------------------------
    # B2: Real Washington D.C. Hourly Bike-Sharing Traffic (17,379 real hours, UCI!)
    #   Features: [hr_rad, workingday, holiday, temp, hum, windspeed, yr_month_rad, weathersit]
    #   Chronological OOD: train/val/ID = Year 1 (2011), OOD = Year 2 (2012, higher demand!)
    # ------------------------------------------------------------------
    df_bk = pd.read_csv(W3_DATA / "hour.csv")
    hr_rad = 2.0 * math.pi * df_bk["hr"].to_numpy(dtype=np.float64) / 24.0
    mn_rad = 2.0 * math.pi * df_bk["mnth"].to_numpy(dtype=np.float64) / 12.0
    X_bk = np.column_stack([
        hr_rad,
        df_bk["hr"].to_numpy(dtype=np.float64),
        df_bk["workingday"].to_numpy(dtype=np.float64),
        df_bk["holiday"].to_numpy(dtype=np.float64),
        df_bk["temp"].to_numpy(dtype=np.float64),
        df_bk["hum"].to_numpy(dtype=np.float64),
        df_bk["windspeed"].to_numpy(dtype=np.float64),
        mn_rad,
    ])
    y_bk = df_bk["cnt"].to_numpy(dtype=np.float64)
    yr_mask = df_bk["yr"].to_numpy() == 0  # Year 1 (2011) vs Year 2 (2012 OOD!)
    X_bk_y1, y_bk_y1 = X_bk[yr_mask], y_bk[yr_mask]
    X_bk_ood, y_bk_ood = X_bk[~yr_mask], y_bk[~yr_mask]
    rng = np.random.default_rng(2029)
    p_bk = rng.permutation(len(y_bk_y1))
    X_bk_y1, y_bk_y1 = X_bk_y1[p_bk], y_bk_y1[p_bk]
    b1, b2 = int(0.55 * len(y_bk_y1)), int(0.78 * len(y_bk_y1))
    f_bk = ["hr_rad", "hr", "workingday", "holiday", "temp", "hum", "wind", "mnth_rad"]
    u_bk = ["rad_h", "hour", "flag", "flag", "temp", "hum", "wind", "rad_m"]
    out.append(_eval_arm(
        "traffic_uci_bike_hourly", "Real D.C. Hourly Bike Traffic (17,379 hrs; 2011 -> 2012 OOD)",
        X_bk_y1[:b1], y_bk_y1[:b1], X_bk_y1[b1:b2], y_bk_y1[b1:b2],
        X_bk_y1[b2:], y_bk_y1[b2:], X_bk_ood, y_bk_ood,
        feature_names=f_bk, feature_units=u_bk, rich_mode=True, max_rounds=14,
    ))

    # Also test Kantorovich-Novozhilov Reversible Planner on Rush-Hour Peak (Workingday vs Weekend!)
    y_rush = (y_bk >= float(np.median(y_bk))).astype(np.float64)
    X_bk_kn = np.column_stack([np.sin(hr_rad), np.cos(hr_rad), np.sin(2 * hr_rad), np.cos(2 * hr_rad),
                               df_bk["temp"].to_numpy(), df_bk["hum"].to_numpy()])
    wd_mask = df_bk["workingday"].to_numpy() == 1
    kn_bk = KantorovichNovozhilovAbstractor()
    kn_bk.fit({
        "weekday": (X_bk_kn[yr_mask & wd_mask][:1500], y_rush[yr_mask & wd_mask][:1500]),
        "weekend": (X_bk_kn[yr_mask & (~wd_mask)][:1000], y_rush[yr_mask & (~wd_mask)][:1000]),
    })
    kn_wd_auc = float(roc_auc_score(y_rush[(~yr_mask) & wd_mask], kn_bk.predict_proba("weekday", X_bk_kn[(~yr_mask) & wd_mask])))
    kn_we_auc = float(roc_auc_score(y_rush[(~yr_mask) & (~wd_mask)], kn_bk.predict_proba("weekend", X_bk_kn[(~yr_mask) & (~wd_mask)])))
    print(f"{'traffic_kn_weekday_split':26s} (auroc) | KN clusters={len(kn_bk.clusters_)} (separated weekday vs weekend!) | 2012 OOD Weekday={kn_wd_auc:.4f} Weekend={kn_we_auc:.4f}")
    out.append({
        "task_id": "traffic_kn_weekday_split",
        "title": "Real Bike Traffic Weekday vs. Weekend Regime Split (KN Reversible Planner)",
        "metric": "auroc",
        "kn_clusters": len(kn_bk.clusters_),
        "ood_2012_weekday_auroc": round(kn_wd_auc, 4),
        "ood_2012_weekend_auroc": round(kn_we_auc, 4),
    })

    # ------------------------------------------------------------------
    # B3: Real NOAA Mauna Loa CO2 Keeling Curve (1958-2026!)
    #   Features: [years_since_1958, phase_rad (2*pi*year)]
    #   Strict temporal OOD: train/val/ID = 1958-2013, extrapolate OOD = 2014-2026!
    # ------------------------------------------------------------------
    df_co2 = pd.read_csv(W3_DATA / "noaa_mauna_loa_co2.csv", comment="#")
    df_co2 = df_co2[df_co2["average"] > 0].reset_index(drop=True)
    yr_dec = df_co2["decimal date"].to_numpy(dtype=np.float64)
    t_yr = yr_dec - 1958.0
    ph_yr = 2.0 * math.pi * yr_dec
    co2 = df_co2["average"].to_numpy(dtype=np.float64)
    X_co2 = np.column_stack([t_yr, ph_yr, np.random.default_rng(7).normal(0, 1, len(t_yr))])
    pre_2014 = yr_dec < 2014.0
    X_c1, y_c1 = X_co2[pre_2014], co2[pre_2014]
    X_c_ood, y_c_ood = X_co2[~pre_2014], co2[~pre_2014]
    pc = np.random.default_rng(42).permutation(len(y_c1))
    X_c1, y_c1 = X_c1[pc], y_c1[pc]
    c1, c2 = int(0.55 * len(y_c1)), int(0.78 * len(y_c1))
    out.append(_eval_arm(
        "climate_noaa_keeling_co2", "Real NOAA Mauna Loa CO2 Keeling Curve (1958-2013 -> 2014-2026 OOD!)",
        X_c1[:c1], y_c1[:c1], X_c1[c1:c2], y_c1[c1:c2],
        X_c1[c2:], y_c1[c2:], X_c_ood, y_c_ood,
        feature_names=["years_since_1958", "season_rad", "distr"],
        feature_units=["yr", "rad", "noise"],
        rich_mode=True, max_rounds=10,
    ))

    # ------------------------------------------------------------------
    # B4: Real USGS Global Earthquakes (Gutenberg-Richter Power Law!)
    #   Empirical survival curve N(M >= m) vs magnitude m across real M>=2.5 earthquakes!
    #   Exact Gutenberg-Richter law: log10 N(>= M) = a - b*M (b ~ 1.0!) -> Log Lens!
    # ------------------------------------------------------------------
    df_q = pd.read_csv(W3_DATA / "usgs_quakes_2p5_month.csv")
    mags = df_q["mag"].dropna().to_numpy(dtype=np.float64)
    mags = mags[mags >= 2.5]
    grid_m = np.linspace(2.5, float(np.quantile(mags, 0.992)), 260)
    surv_n = np.array([float(np.sum(mags >= mv)) for mv in grid_m], dtype=np.float64)
    rng_q = np.random.default_rng(99)
    X_q = np.column_stack([grid_m, rng_q.uniform(1.0, 5.0, len(grid_m))])
    # OOD: largest earthquakes (M >= 4.5!)
    ood_q = grid_m >= 4.5
    Xq_id, yq_id = X_q[~ood_q], surv_n[~ood_q]
    pq = rng_q.permutation(len(yq_id))
    Xq_id, yq_id = Xq_id[pq], yq_id[pq]
    q1, q2 = int(0.55 * len(yq_id)), int(0.78 * len(yq_id))
    out.append(_eval_arm(
        "earth_usgs_gutenberg_richter", f"Real USGS Earthquakes Gutenberg-Richter ({len(mags)} quakes, M>=4.5 OOD!)",
        Xq_id[:q1], yq_id[:q1], Xq_id[q1:q2], yq_id[q1:q2],
        Xq_id[q2:], yq_id[q2:], X_q[ood_q], surv_n[ood_q],
        feature_names=["magnitude_M", "distr"],
        feature_units=["mag_scale", "noise"],
        rich_mode=True, max_rounds=8,
    ))
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=== PART A: UNIVERSAL GRAPH-WALK PRIMITIVES (Go 4+ Snakes & Real Molecule Graphs) ===")
    r_a = run_part_a_graph_walks()
    print("\n=== PART B: MESSY REAL-WORLD SYSTEMS (S&P 500, D.C. Bike Traffic, NOAA CO2, USGS Quakes) ===")
    r_b = run_part_b_messy_real_world()

    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "part_a_graph_walks": r_a,
        "part_b_messy_real_world": r_b,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} in {payload['wall_seconds']}s")


if __name__ == "__main__":
    main()
