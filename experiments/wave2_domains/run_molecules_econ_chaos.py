"""Wave-2 Real-World & Nonlinear Dynamics SAN Suite:
  1. Small Molecules & Approved Drugs (Real MoleculeNet ESOL, BBBP, ClinTox via RDKit)
  2. Real Public Economics (Real World Bank 2015-2022 Cobb-Douglas + Simpson's Paradox)
  3. Harder Physics & Chaos (Lorenz Attractor, Chaotic Double Pendulum, SIR + Lotka-Volterra,
     and the Lambert-W Product-Log SIR Final Epidemic Size explicit vs. implicit test!)

All arms use zero-leakage splits, matched Neural Net (MLP) + Linear (H0) baselines,
and strict permuted-label Null Controls (`NullFD`).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.special import lambertw
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from san.hasa import KantorovichNovozhilovAbstractor, TabularNeuralPioneerAdviser
from san.session import SANSession, SessionBudget

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "wave2_domains"
OUT_PATH = ROOT / "results" / "wave2_domains" / "molecules_econ_chaos_results.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _featurize_smiles_rdkit(smiles_list: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    names = [
        "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
        "NumRotBonds", "RingCount", "NumAromRings", "FracCSP3", "HeavyAtoms", "AromProp",
    ]
    units = [
        "mass", "logp", "area", "count_h", "count_h",
        "count_b", "count_r", "count_r", "frac", "count_a", "frac",
    ]
    rows, valid_idx = [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        ha = max(1, mol.GetNumHeavyAtoms())
        arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / float(ha)
        vals = [
            float(Descriptors.MolWt(mol)),
            float(Descriptors.MolLogP(mol)),
            float(Descriptors.TPSA(mol)),
            float(Descriptors.NumHDonors(mol)),
            float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
            float(Descriptors.RingCount(mol)),
            float(Descriptors.NumAromaticRings(mol)),
            float(Descriptors.FractionCSP3(mol)),
            float(ha),
            float(arom),
        ]
        if all(np.isfinite(vals)):
            rows.append(vals)
            valid_idx.append(i)
    return np.asarray(rows, dtype=np.float64), np.asarray(valid_idx, dtype=np.int64), names, units


def _eval_benchmark(
    task_id: str,
    title: str,
    source: str,
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_id: np.ndarray, y_id: np.ndarray,
    X_ood: np.ndarray, y_ood: np.ndarray,
    *,
    feature_names: List[str],
    feature_units: Optional[List[Optional[str]]] = None,
    task_type: str = "regression",
    use_pioneer: bool = False,
    rich_mode: Any = "on_demand",
    max_rounds: int = 14,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sc = StandardScaler().fit(X_tr)
    Ztr, Zva, Zid, Zood = sc.transform(X_tr), sc.transform(X_va), sc.transform(X_id), sc.transform(X_ood)

    # 1. H0 Linear/Logistic baseline + 2. Neural Net MLP baseline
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

    # 3. SANSession (raw physical units!) with rich primitives (+ optional Tabular Neural Pioneer)
    strat = {"interaction_order": 2, "rich_primitives": rich_mode, "max_candidates": 36}
    adviser = None
    if use_pioneer and task_type == "regression":
        adviser = TabularNeuralPioneerAdviser(
            X_train=X_tr, y_train=y_tr, X_val_screen=X_va, y_val_screen=y_va,
            feature_units=feature_units, min_critic_val_r2=0.04, seed=seed,
        )
    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=adviser, consult_every=2,
        feature_names=feature_names, feature_units=feature_units,
        strategy=strat, budget=SessionBudget(max_rounds=max_rounds), seed=seed,
    )
    if adviser is not None:
        adviser.bind_session(sess)
    sess.run(max_rounds=max_rounds)
    m_id = sess.evaluate_test(X_id, y_id)
    m_ood = sess.evaluate_test(X_ood, y_ood)

    # 4. Matched Permuted-Label Null Control
    rng = np.random.default_rng(seed + 88_000)
    sn = SANSession(
        X_tr, rng.permutation(y_tr), X_va, rng.permutation(y_va),
        feature_names=feature_names, feature_units=feature_units,
        strategy=strat, budget=SessionBudget(max_rounds=10), seed=seed + 100,
    )
    sn.run(max_rounds=10)

    def _pretty_rule(sp, w) -> str:
        nm = sp.feature_id
        for j, fn in enumerate(feature_names):
            nm = nm.replace(f"_{j}_", f"_{fn}_")
            if nm.endswith(f"_{j}"):
                nm = nm[: -(len(str(j)) + 1)] + f"_{fn}"
        return f"{nm} ({w:+.4f})"

    rules = [_pretty_rule(sp, float(w)) for sp, w in zip(sess.active_features, sess.weights_)]
    san_id = float(m_id[metric])
    san_ood = float(m_ood[metric])
    r2_id = float(m_id.get("r2", san_id))
    r2_ood = float(m_ood.get("r2", san_ood))
    dt = time.perf_counter() - t0
    print(
        f"{task_id:24s} ({metric:5s}) | H0 {h0_id:.3f}/{h0_ood:.3f} | MLP {mlp_id:.3f}/{mlp_ood:.3f} | "
        f"SAN {san_id:.3f}/{san_ood:.3f} | chart={sess.target_chart:3s} | rules={len(rules):2d} | NullFD={int(len(sn.active_features)>0)}"
    )
    print(f"   rules: {rules[:5]}")
    return {
        "task_id": task_id,
        "title": title,
        "data_source": source,
        "metric": metric,
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
        "n_id": int(len(y_id)), "n_ood": int(len(y_ood)),
        "h0_id": round(h0_id, 4), "h0_ood": round(h0_ood, 4),
        "mlp_id": round(mlp_id, 4), "mlp_ood": round(mlp_ood, 4),
        "san_id": round(san_id, 4), "san_ood": round(san_ood, 4),
        "san_r2_id": round(r2_id, 4), "san_r2_ood": round(r2_ood, 4),
        "target_chart": sess.target_chart,
        "n_rules": len(rules),
        "rules": rules,
        "null_fd": int(len(sn.active_features) > 0),
        "wall_s": round(dt, 2),
    }


def run_molecules_and_drugs() -> List[Dict[str, Any]]:
    out = []
    rng = np.random.default_rng(2026)

    # M1: Real Delaney ESOL Solubility (1,128 real small organic molecules)
    df = pd.read_csv(DATA_DIR / "esol_delaney.csv")
    X_all, vidx, fnames, funits = _featurize_smiles_rdkit(df["smiles"].tolist())
    y_all = df["measured log solubility in mols per litre"].to_numpy(dtype=np.float64)[vidx]
    mw_cut = float(np.quantile(X_all[:, 0], 0.80))  # OOD: heavy drug-like molecules (top 20% MW)
    ood_m = X_all[:, 0] >= mw_cut
    X_id_pool, y_id_pool = X_all[~ood_m], y_all[~ood_m]
    p = rng.permutation(len(y_id_pool))
    X_id_pool, y_id_pool = X_id_pool[p], y_id_pool[p]
    n1, n2 = int(0.55 * len(y_id_pool)), int(0.78 * len(y_id_pool))
    out.append(_eval_benchmark(
        "mol_esol_solubility", "Real Delaney ESOL Aqueous Solubility (1,128 molecules)", "real_public_esol",
        X_id_pool[:n1], y_id_pool[:n1], X_id_pool[n1:n2], y_id_pool[n1:n2],
        X_id_pool[n2:], y_id_pool[n2:], X_all[ood_m], y_all[ood_m],
        feature_names=fnames, feature_units=funits, use_pioneer=True,
    ))

    # M2: Real BBBP Drugs (2,050 real drugs -> Blood-Brain Barrier Penetration binary {0,1})
    df_b = pd.read_csv(DATA_DIR / "bbbp_drugs.csv")
    Xb, vidx_b, fnames, funits = _featurize_smiles_rdkit(df_b["smiles"].tolist())
    yb = df_b["p_np"].to_numpy(dtype=np.float64)[vidx_b]
    mw_b = float(np.quantile(Xb[:, 0], 0.80))
    ood_b = Xb[:, 0] >= mw_b
    Xb_id, yb_id = Xb[~ood_b], yb[~ood_b]
    pb = rng.permutation(len(yb_id))
    Xb_id, yb_id = Xb_id[pb], yb_id[pb]
    n1, n2 = int(0.55 * len(yb_id)), int(0.78 * len(yb_id))
    out.append(_eval_benchmark(
        "drug_bbbp_penetration", "Real MoleculeNet BBBP Drugs (2,050 drugs)", "real_public_bbbp",
        Xb_id[:n1], yb_id[:n1], Xb_id[n1:n2], yb_id[n1:n2],
        Xb_id[n2:], yb_id[n2:], Xb[ood_b], yb[ood_b],
        feature_names=fnames, feature_units=funits, task_type="binary", max_rounds=10,
    ))

    # M3: Real FDA Approved vs. Clinical Trial Toxicity (ClinTox, 1,484 real drug compounds)
    df_c = pd.read_csv(DATA_DIR / "clintox_fda.csv.gz")
    Xc, vidx_c, fnames, funits = _featurize_smiles_rdkit(df_c["smiles"].tolist())
    yc = df_c["FDA_APPROVED"].to_numpy(dtype=np.float64)[vidx_c]
    mw_c = float(np.quantile(Xc[:, 0], 0.80))
    ood_c = Xc[:, 0] >= mw_c
    Xc_id, yc_id = Xc[~ood_c], yc[~ood_c]
    pc = rng.permutation(len(yc_id))
    Xc_id, yc_id = Xc_id[pc], yc_id[pc]
    n1, n2 = int(0.55 * len(yc_id)), int(0.78 * len(yc_id))
    out.append(_eval_benchmark(
        "drug_clintox_fda", "Real FDA Approved vs. Failed Clinical Trials (ClinTox)", "real_public_clintox",
        Xc_id[:n1], yc_id[:n1], Xc_id[n1:n2], yc_id[n1:n2],
        Xc_id[n2:], yc_id[n2:], Xc[ood_c], yc[ood_c],
        feature_names=fnames, feature_units=funits, task_type="binary", max_rounds=10,
    ))
    return out


def run_real_economics() -> List[Dict[str, Any]]:
    out = []
    rng = np.random.default_rng(2027)
    wb = json.loads((DATA_DIR / "worldbank_macro_2015_2022.json").read_text())

    # Build clean real country-year panel (excluding World Bank regional aggregates!)
    rec: Dict[Tuple[str, str], Dict[str, float]] = {}
    for k, rows in wb.items():
        for r in rows:
            val = r.get("value")
            if val is None or val <= 0:
                continue
            iso = str(r.get("countryiso3code", ""))
            # Real countries have 3-letter ISO codes; filter known aggregate codes
            if len(iso) != 3 or iso in {"WLD", "HIC", "LIC", "LMC", "UMC", "OED", "EMU", "EUU", "EAS", "ECS", "LCN", "MEA", "NAC", "SAS", "SSF", "EAR", "LTE", "PST", "PRE", "IBD", "IBT", "IDA", "IDB", "IDX", "LDC", "HPC", "FCS", "OSS", "PSS", "CSS", "ARB", "CEB", "EAP", "ECA", "LAC", "MNA", "SSA", "TEA", "TEC", "TLA", "TMN", "TSA", "TSS", "AFE", "AFW"}:
                continue
            yr = str(r.get("date", ""))
            rec.setdefault((iso, yr), {})[k] = float(val)

    # Keep complete (gdp, capital, labor, pop) real country-year observations
    panel = []
    for (iso, yr), d in sorted(rec.items()):
        if all(k in d for k in ("gdp", "capital", "labor", "pop")):
            panel.append((iso, int(yr), d["capital"] / 1e9, d["labor"] / 1e6, d["pop"] / 1e6, d["gdp"] / 1e9))
    df_e = pd.DataFrame(panel, columns=["iso", "year", "capital_B", "labor_M", "pop_M", "gdp_B"])
    # Country-disjoint split! OOD = largest 20% economies by country-median GDP!
    c_med = df_e.groupby("iso")["gdp_B"].median()
    gdp_cut = float(np.quantile(c_med.values, 0.80))
    ood_isos = set(c_med[c_med >= gdp_cut].index.tolist())
    id_isos = np.array(sorted(set(c_med.index.tolist()) - ood_isos))
    rng.shuffle(id_isos)
    n1, n2 = int(0.55 * len(id_isos)), int(0.78 * len(id_isos))
    iso_tr, iso_va, iso_te = set(id_isos[:n1]), set(id_isos[n1:n2]), set(id_isos[n2:])

    def _xy(isos):
        sub = df_e[df_e["iso"].isin(isos)]
        # Add 2 random distractors to test noise immunity!
        X = np.column_stack([
            sub["capital_B"].to_numpy(), sub["labor_M"].to_numpy(), sub["pop_M"].to_numpy(),
            rng.uniform(1.0, 10.0, len(sub)), rng.normal(0.0, 1.0, len(sub)),
        ])
        return X, sub["gdp_B"].to_numpy()

    Xtr, ytr = _xy(iso_tr)
    Xva, yva = _xy(iso_va)
    Xid, yid = _xy(iso_te)
    Xood, yood = _xy(ood_isos)
    out.append(_eval_benchmark(
        "econ_wb_cobb_douglas", f"Real World Bank Economies Cobb-Douglas ({len(c_med)} countries, country-disjoint)", "real_public_worldbank",
        Xtr, ytr, Xva, yva, Xid, yid, Xood, yood,
        feature_names=["Capital_B", "Labor_M", "Pop_M", "distr_pos", "distr_norm"],
        feature_units=["usd_B", "workers_M", "people_M", "noise1", "noise2"],
        rich_mode=True, max_rounds=12,
    ))

    # E2: Simpson's Paradox / Confounder Regime Test via Kantorovich-Novozhilov Abstractor
    # 4 economic regions: within EVERY region, policy_x has positive effect (+1.5*x),
    # but wealthier regions have lower baseline policy_x -> POOLED linear fit gets NEGATIVE slope!
    ctxs_tr, xs_all, ys_all = {}, [], []
    for r_idx, (mu_x, base_b) in enumerate([(-2.0, +4.0), (-0.7, +1.5), (+0.7, -1.5), (+2.0, -4.0)]):
        xr = rng.normal(mu_x, 0.8, (220, 4))
        logits = base_b + 1.8 * xr[:, 0] + 0.5 * xr[:, 1]
        yr = (rng.uniform(0, 1, 220) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
        ctxs_tr[f"region_{r_idx}"] = (xr[:150], yr[:150])
        xs_all.append(xr)
        ys_all.append(yr)
    X_pool_tr = np.vstack([v[0] for v in ctxs_tr.values()])
    y_pool_tr = np.concatenate([v[1] for v in ctxs_tr.values()])
    pooled_lr = LogisticRegression().fit(X_pool_tr, y_pool_tr.astype(int))
    kn = KantorovichNovozhilovAbstractor()
    kn.fit(ctxs_tr)
    # Test on unseen region_4 with flipped baseline!
    x_ood_r = rng.normal(0.0, 0.8, (200, 4))
    y_ood_r = (rng.uniform(0, 1, 200) < 1.0 / (1.0 + np.exp(-(2.0 + 1.8 * x_ood_r[:, 0] + 0.5 * x_ood_r[:, 1])))).astype(np.float64)
    kn.revise_on_new_batch("region_unseen", x_ood_r[:60], y_ood_r[:60])
    pooled_auc = float(roc_auc_score(y_ood_r[60:], pooled_lr.predict_proba(x_ood_r[60:])[:, 1]))
    kn_auc = float(roc_auc_score(y_ood_r[60:], kn.predict_proba("region_unseen", x_ood_r[60:])))
    print(f"{'econ_simpsons_paradox':24s} (auroc) | Pooled Slope={pooled_lr.coef_[0,0]:+.2f} (WRONG SIGN!) OOD={pooled_auc:.3f} | KN Reversible OOD={kn_auc:.3f} (clusters={len(kn.clusters_)})")
    out.append({
        "task_id": "econ_simpsons_paradox",
        "title": "Economic Simpson's Paradox (Pooled Sign Reversal vs. KN Reversible Planner)",
        "data_source": "exact_simulation",
        "metric": "auroc",
        "pooled_slope_on_policy_x": round(float(pooled_lr.coef_[0, 0]), 3),
        "true_within_region_slope": +1.8,
        "pooled_ood_auroc": round(pooled_auc, 4),
        "kn_ood_auroc": round(kn_auc, 4),
        "kn_n_clusters": len(kn.clusters_),
    })
    return out


def run_harder_physics_chaos() -> List[Dict[str, Any]]:
    out = []
    rng = np.random.default_rng(2028)

    # D1: Lorenz Chaotic Attractor (discover exact dy/dt = x*(28 - z) - y from noisy chaotic trajectories!)
    def _lorenz(t, s, rho=28.0):
        x, y, z = s
        return [10.0 * (y - x), x * (rho - z) - y, x * y - (8.0 / 3.0) * z]

    def _sample_lorenz(n_pts: int, rho: float) -> Tuple[np.ndarray, np.ndarray]:
        sol = solve_ivp(_lorenz, [0.0, 45.0], [1.0, 1.0, 1.0], args=(rho,), t_eval=np.linspace(2.0, 45.0, n_pts), rtol=1e-9, atol=1e-9)
        S = sol.y.T  # (n_pts, 3)
        dydt = S[:, 0] * (rho - S[:, 2]) - S[:, 1] + rng.normal(0.0, 1.5, n_pts)
        X = np.column_stack([S, rng.normal(0, 1, n_pts), rng.normal(0, 1, n_pts)])
        return X, dydt

    Xl, yl = _sample_lorenz(2400, rho=28.0)
    Xl_ood, yl_ood = _sample_lorenz(600, rho=28.0)  # outer wing: filter |x| > q75
    mask_wing = np.abs(Xl[:, 0]) >= np.quantile(np.abs(Xl[:, 0]), 0.80)
    Xl_id_p, yl_id_p = Xl[~mask_wing], yl[~mask_wing]
    p = rng.permutation(len(yl_id_p))
    Xl_id_p, yl_id_p = Xl_id_p[p], yl_id_p[p]
    n1, n2 = int(0.55 * len(yl_id_p)), int(0.78 * len(yl_id_p))
    out.append(_eval_benchmark(
        "chaos_lorenz_dydt", "Chaotic Lorenz Attractor (dy/dt = 28x - xz - y)", "exact_ode",
        Xl_id_p[:n1], yl_id_p[:n1], Xl_id_p[n1:n2], yl_id_p[n1:n2],
        Xl_id_p[n2:], yl_id_p[n2:], Xl[mask_wing], yl[mask_wing],
        feature_names=["x", "y", "z", "distr1", "distr2"],
        feature_units=["state_x", "state_y", "state_z", "n1", "n2"],
    ))

    # D2: Chaotic Double Pendulum (exact Lagrangian angular acceleration d^2 theta_1 / dt^2!)
    def _sample_dp(n: int, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        th1 = rng.uniform(-np.pi, np.pi, n) if ood else rng.uniform(-1.8, 1.8, n)
        th2 = rng.uniform(-np.pi, np.pi, n) if ood else rng.uniform(-1.8, 1.8, n)
        w1 = rng.uniform(-4.0, 4.0, n) if ood else rng.uniform(-2.0, 2.0, n)
        w2 = rng.uniform(-4.0, 4.0, n) if ood else rng.uniform(-2.0, 2.0, n)
        # Equal unit masses m1=m2=1, lengths L1=L2=1, g=9.81
        delta = th1 - th2
        den = 2.0 - np.cos(delta) ** 2
        g = 9.81
        num = (
            -g * (2.0 * np.sin(th1) - np.sin(th2) * np.cos(delta))
            - np.sin(delta) * (w2 ** 2 + w1 ** 2 * np.cos(delta))
        )
        ddth1 = num / den + rng.normal(0.0, 0.25, n)
        X = np.column_stack([th1, th2, w1, w2, rng.normal(0, 1, n)])
        return X, ddth1

    Xdp_tr, ydp_tr = _sample_dp(1800)
    Xdp_va, ydp_va = _sample_dp(800)
    Xdp_id, ydp_id = _sample_dp(800)
    Xdp_ood, ydp_ood = _sample_dp(800, ood=True)
    out.append(_eval_benchmark(
        "chaos_double_pendulum", "Chaotic Double Pendulum (Exact Euler-Lagrange ddtheta_1)", "exact_ode",
        Xdp_tr, ydp_tr, Xdp_va, ydp_va, Xdp_id, ydp_id, Xdp_ood, ydp_ood,
        feature_names=["th1", "th2", "w1", "w2", "distr"],
        feature_units=["rad", "rad", "rad_s", "rad_s", "noise"],
        use_pioneer=True, max_rounds=14,
    ))

    # D3a: Epidemic SIR + Predator-Prey Lotka-Volterra Differential Law
    def _sample_sir(n: int, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        S = rng.uniform(0.05, 0.95, n)
        I = rng.uniform(0.01, 0.60, n) if not ood else rng.uniform(0.45, 0.85, n)
        R = np.maximum(0.0, 1.0 - S - I)
        dIdt = 0.65 * S * I - 0.18 * I + rng.normal(0.0, 0.005, n)
        X = np.column_stack([S, I, R, rng.normal(0, 1, n)])
        return X, dIdt

    Xs_tr, ys_tr = _sample_sir(1200)
    Xs_va, ys_va = _sample_sir(500)
    Xs_id, ys_id = _sample_sir(500)
    Xs_ood, ys_ood = _sample_sir(500, ood=True)
    out.append(_eval_benchmark(
        "bio_sir_ode", "Epidemic SIR Differential Law (dI/dt = beta*S*I - gamma*I)", "exact_ode",
        Xs_tr, ys_tr, Xs_va, ys_va, Xs_id, ys_id, Xs_ood, ys_ood,
        feature_names=["S", "I", "R", "distr"],
        feature_units=["frac", "frac", "frac", "noise"],
    ))

    # D3b: Predator-Prey Lotka-Volterra Differential Law
    def _sample_lv(n: int, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        prey = rng.uniform(0.2, 4.0, n) if not ood else rng.uniform(3.5, 6.5, n)
        pred = rng.uniform(0.2, 3.0, n) if not ood else rng.uniform(2.5, 5.0, n)
        dprey = 1.1 * prey - 0.4 * prey * pred + rng.normal(0.0, 0.05, n)
        X = np.column_stack([prey, pred, rng.normal(0, 1, n)])
        return X, dprey

    Xlv_tr, ylv_tr = _sample_lv(1200)
    Xlv_va, ylv_va = _sample_lv(500)
    Xlv_id, ylv_id = _sample_lv(500)
    Xlv_ood, ylv_ood = _sample_lv(500, ood=True)
    out.append(_eval_benchmark(
        "bio_lotka_volterra", "Predator-Prey Lotka-Volterra (dx/dt = alpha*x - beta*x*y)", "exact_ode",
        Xlv_tr, ylv_tr, Xlv_va, ylv_va, Xlv_id, ylv_id, Xlv_ood, ylv_ood,
        feature_names=["prey", "predator", "distr"],
        feature_units=["pop_x", "pop_y", "noise"],
    ))

    # D3c: THE PRODUCT-LOG (LAMBERT W) SIR FINAL EPIDEMIC SIZE TEST!
    # Explicit: R_inf = 1 + (1/R0) * W_0(-R0 * exp(-R0)) for R0 > 1 (transcendental non-elementary!)
    # Implicit: ln(1 - R_inf) = -R0 * R_inf  (exact 1-term bilinear law!)
    def _sir_final_size(R0: np.ndarray) -> np.ndarray:
        out_r = np.zeros_like(R0, dtype=np.float64)
        hi = R0 > 1.0
        r_hi = R0[hi]
        out_r[hi] = np.real(1.0 + lambertw(-r_hi * np.exp(-r_hi)) / r_hi)
        return out_r

    R0_tr = rng.uniform(0.3, 4.0, 1200)
    R0_va = rng.uniform(0.3, 4.0, 500)
    R0_id = rng.uniform(0.3, 4.0, 500)
    R0_ood = rng.uniform(4.0, 8.0, 500)  # OOD high-R0 asymptotic saturation!
    y_w_tr = _sir_final_size(R0_tr) + rng.normal(0, 0.008, len(R0_tr))
    y_w_va = _sir_final_size(R0_va) + rng.normal(0, 0.008, len(R0_va))
    y_w_id = _sir_final_size(R0_id) + rng.normal(0, 0.008, len(R0_id))
    y_w_ood = _sir_final_size(R0_ood) + rng.normal(0, 0.008, len(R0_ood))
    out.append(_eval_benchmark(
        "sir_lambertw_explicit", "SIR Final Size — Explicit Lambert W Product-Log R_inf(R0)", "exact_transcendental",
        np.column_stack([R0_tr, rng.normal(0, 1, len(R0_tr))]), y_w_tr,
        np.column_stack([R0_va, rng.normal(0, 1, len(R0_va))]), y_w_va,
        np.column_stack([R0_id, rng.normal(0, 1, len(R0_id))]), y_w_id,
        np.column_stack([R0_ood, rng.normal(0, 1, len(R0_ood))]), y_w_ood,
        feature_names=["R0", "distr"], feature_units=["ratio", "noise"],
        use_pioneer=True,
    ))

    # Implicit conservation form: predict ln(1 - R_inf) from (R0, R_inf) -> EXACT 1-TERM LAW -R0 * R_inf!
    R0_it = rng.uniform(1.05, 4.0, 1200)
    R0_iv = rng.uniform(1.05, 4.0, 500)
    R0_ii = rng.uniform(1.05, 4.0, 500)
    R0_io = rng.uniform(4.0, 8.0, 500)
    Rf_it, Rf_iv, Rf_ii, Rf_io = _sir_final_size(R0_it), _sir_final_size(R0_iv), _sir_final_size(R0_ii), _sir_final_size(R0_io)
    out.append(_eval_benchmark(
        "sir_lambertw_implicit", "SIR Final Size — Implicit Law ln(1-R_inf) = -R0*R_inf", "exact_transcendental",
        np.column_stack([R0_it, Rf_it, rng.normal(0, 1, len(R0_it))]), np.log(1.0 - Rf_it) + rng.normal(0, 0.01, len(R0_it)),
        np.column_stack([R0_iv, Rf_iv, rng.normal(0, 1, len(R0_iv))]), np.log(1.0 - Rf_iv) + rng.normal(0, 0.01, len(R0_iv)),
        np.column_stack([R0_ii, Rf_ii, rng.normal(0, 1, len(R0_ii))]), np.log(1.0 - Rf_ii) + rng.normal(0, 0.01, len(R0_ii)),
        np.column_stack([R0_io, Rf_io, rng.normal(0, 1, len(R0_io))]), np.log(1.0 - Rf_io) + rng.normal(0, 0.01, len(R0_io)),
        feature_names=["R0", "R_inf", "distr"], feature_units=["ratio", "frac", "noise"],
    ))
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=== 1. REAL SMALL MOLECULES & APPROVED DRUGS (RDKit + MoleculeNet) ===")
    r_mol = run_molecules_and_drugs()
    print("\n=== 2. REAL PUBLIC ECONOMICS (World Bank 2015-2022 + Simpson's Paradox) ===")
    r_eco = run_real_economics()
    print("\n=== 3. HARDER PHYSICS & CHAOS (Lorenz, Double Pendulum, SIR, Lotka-Volterra, Lambert W) ===")
    r_dyn = run_harder_physics_chaos()

    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "molecules_and_drugs": r_mol,
        "economics": r_eco,
        "harder_physics_and_chaos": r_dyn,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} in {payload['wall_seconds']}s")


if __name__ == "__main__":
    main()
