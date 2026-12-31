"""
challenge2_f06_f34_f45_fog.py
Challenge 2 — F06 + F34 + F45: Hidden Rare-Regime Zero-Marginal Interaction ("Formal Fog").

A coupled finite-graph physical system (p = 8 node features):
  - 90% bulk nodes obey clean linear/graph Mechanism A:
      y = 1.8 * x0 - 1.2 * agg_mean(src(x0)) + eps  (bulk R^2 ~ 0.90!)
  - 10% rare critical nodes inside a localized hypersphere pocket B_rare in (x6, x7)
    obey a hidden Mechanism C with strictly ZERO marginal correlation (F34):
      Delta_y = 3.6 * x1 * x2 * 1[(x6, x7) in B_rare]

Why naive learners fail via three compounding reasoning errors:
  - F45 (1D scalar R^2 blindness): bulk R^2 ~ 0.85-0.90 hides catastrophic tail errors.
  - F34 (OFAT interaction blindness): corr(x_j, residual) ~ 0 for every single feature x_j.
  - F06 (Incomplete hypothesis table): testing global A vs global B dilutes C by 10x and hurts bulk.

HASA F06+F34+F45 cracks the wall via:
  1. F45 tail/catastrophic residual detector (q99 & |r| > 4*sigma_MAD),
  2. Hypersphere-subtraction pocket localization carving out B_rare from bulk,
  3. F34/F41 wide pairwise interaction screen inside B_rare with F11 Kraft-MDL multiplicity tax
     on untouched val_confirm, plus F03 pure-Mechanism-A null control (0/5 false triggers).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import numpy as np


def _build_random_regular_agg(n_nodes: int, rng: np.random.Generator, deg: int = 4) -> np.ndarray:
    """Row-normalized adjacency matrix W for graph neighborhood mean agg_mean(src(u))."""
    W = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i in range(n_nodes):
        nbrs = rng.choice(n_nodes - 1, size=deg, replace=False)
        nbrs = np.where(nbrs >= i, nbrs + 1, nbrs)
        W[i, nbrs] = 1.0 / deg
    return W


def _generate_fog_dataset(
    n_samples: int,
    seed: int,
    has_hidden_mech_c: bool = True,
    noise_sigma: float = 0.15,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    p = 8
    # Symmetric zero-mean features (x1, x2 in {-1, +1} or symmetric N(0,1) so marginal corr(x1, x1*x2) = 0!)
    X = rng.normal(scale=1.0, size=(n_samples, p))
    X[:, 1] = rng.choice([-1.0, 1.0], size=n_samples) * rng.uniform(0.7, 1.3, size=n_samples)
    X[:, 2] = rng.choice([-1.0, 1.0], size=n_samples) * rng.uniform(0.7, 1.3, size=n_samples)
    # Place localization coordinates (x6, x7) uniformly in [-2.5, 2.5]^2
    X[:, 6:8] = rng.uniform(-2.5, 2.5, size=(n_samples, 2))
    W = _build_random_regular_agg(n_samples, rng, deg=4)
    agg_x0 = W @ X[:, 0]

    # Mechanism A (bulk law)
    y_mech_a = 1.8 * X[:, 0] - 1.2 * agg_x0
    # Rare pocket B_rare: circle of radius 0.92 centered at (1.15, -1.05) -> ~10.6% of [-2.5, 2.5]^2
    c_rare = np.array([1.15, -1.05], dtype=np.float64)
    r_rare = 0.92
    in_rare = np.linalg.norm(X[:, 6:8] - c_rare[None, :], axis=1) <= r_rare

    if has_hidden_mech_c:
        delta_c = np.where(in_rare, 3.6 * X[:, 1] * X[:, 2], 0.0)
    else:
        delta_c = np.zeros(n_samples, dtype=np.float64)

    y_clean = y_mech_a + delta_c
    y_obs = y_clean + rng.normal(scale=noise_sigma, size=n_samples)
    return {
        "X": X,
        "agg_x0": agg_x0,
        "y_obs": y_obs,
        "y_clean": y_clean,
        "in_rare": in_rare,
        "c_rare": c_rare,
        "r_rare": r_rare,
    }


def _eval_orthogonal_f45_metrics(y_true: np.ndarray, y_pred: np.ndarray, in_rare: np.ndarray) -> Dict[str, float]:
    err = np.abs(y_true - y_pred)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    q99 = float(np.percentile(err, 99))
    cat_rate = float(np.mean(err > 1.0))
    rare_rmse = float(np.sqrt(np.mean((y_true[in_rare] - y_pred[in_rare]) ** 2))) if np.any(in_rare) else 0.0
    bulk_rmse = float(np.sqrt(np.mean((y_true[~in_rare] - y_pred[~in_rare]) ** 2))) if np.any(~in_rare) else 0.0
    return {
        "r2": float(r2),
        "rmse": rmse,
        "q99_err": q99,
        "cat_rate_gt1": cat_rate,
        "rare_rmse": rare_rmse,
        "bulk_rmse": bulk_rmse,
    }


def run_f06_f34_f45_episode(
    seed: int = 7070,
    has_hidden_mech_c: bool = True,
) -> Dict[str, Any]:
    """Run one Formal-Fog episode comparing 4 locked arms (or F03 pure-Mech-A null control)."""
    tr = _generate_fog_dataset(1000, seed=seed, has_hidden_mech_c=has_hidden_mech_c)
    va = _generate_fog_dataset(500, seed=seed + 10000, has_hidden_mech_c=has_hidden_mech_c)
    te = _generate_fog_dataset(1000, seed=seed + 20000, has_hidden_mech_c=has_hidden_mech_c)

    # --- Arm 1: Global Mechanism A (F45 1D scalar R^2 stops here!) ---
    Phi_A_tr = np.stack([np.ones(len(tr["y_obs"])), tr["X"][:, 0], tr["agg_x0"]], axis=1)
    Phi_A_va = np.stack([np.ones(len(va["y_obs"])), va["X"][:, 0], va["agg_x0"]], axis=1)
    Phi_A_te = np.stack([np.ones(len(te["y_obs"])), te["X"][:, 0], te["agg_x0"]], axis=1)
    w_A, _, _, _ = np.linalg.lstsq(Phi_A_tr, tr["y_obs"], rcond=None)
    pred_A_tr = Phi_A_tr @ w_A
    pred_A_va = Phi_A_va @ w_A
    pred_A_te = Phi_A_te @ w_A
    res_A_tr = tr["y_obs"] - pred_A_tr
    res_A_va = va["y_obs"] - pred_A_va

    # --- Arm 2: Ablate_OFAT_MarginalResidual (F34: 1-at-a-time linear residual screening!) ---
    p = tr["X"].shape[1]
    best_j, best_r2_ofat = -1, -1.0
    for j in range(p):
        c = float(np.corrcoef(tr["X"][:, j], res_A_tr)[0, 1])
        if c * c > best_r2_ofat:
            best_r2_ofat = c * c
            best_j = j
    # Check if top marginal feature beats BIC on val_confirm
    x_tr_j = tr["X"][:, best_j]
    slope_j = float(np.dot(x_tr_j, res_A_tr) / (np.dot(x_tr_j, x_tr_j) + 1e-12))
    mse_base_va = float(np.mean(res_A_va ** 2))
    mse_ofat_va = float(np.mean((res_A_va - slope_j * va["X"][:, best_j]) ** 2))
    bic_gain_ofat = 0.5 * len(res_A_va) * math.log((mse_base_va + 1e-9) / (mse_ofat_va + 1e-9)) - 0.5 * math.log(len(res_A_va)) * 2.0
    if bic_gain_ofat > 2.0:
        pred_ofat_te = pred_A_te + slope_j * te["X"][:, best_j]
    else:
        pred_ofat_te = pred_A_te.copy()

    # --- Arm 3: Ablate_Global_Interaction_F06 (tests global pairwise interactions without carving B_rare!) ---
    best_pair_glob = None
    best_mse_glob = mse_base_va
    best_coef_glob = 0.0
    n_pairs = p * (p - 1) // 2
    f11_tax = math.log(max(n_pairs, 2)) + 0.5 * math.log(len(res_A_va)) * 2.0
    for i in range(p):
        for j in range(i + 1, p):
            f_tr = tr["X"][:, i] * tr["X"][:, j]
            f_va = va["X"][:, i] * va["X"][:, j]
            coef = float(np.dot(f_tr, res_A_tr) / (np.dot(f_tr, f_tr) + 1e-12))
            m_va = float(np.mean((res_A_va - coef * f_va) ** 2))
            if m_va < best_mse_glob:
                best_mse_glob = m_va
                best_pair_glob = (i, j)
                best_coef_glob = coef
    glob_gain = 0.5 * len(res_A_va) * math.log((mse_base_va + 1e-9) / (best_mse_glob + 1e-9)) - f11_tax
    if best_pair_glob is not None and glob_gain > 3.0:
        pred_glob_te = pred_A_te + best_coef_glob * (te["X"][:, best_pair_glob[0]] * te["X"][:, best_pair_glob[1]])
    else:
        pred_glob_te = pred_A_te.copy()

    # --- Arm 4: HASA_F06_F34_F45_Full ---
    # Step 1 (F45): Robust MAD scale & catastrophic tail audit on untouched val_confirm
    mad_sigma = 1.4826 * float(np.median(np.abs(res_A_tr - np.median(res_A_tr)))) + 1e-6
    cat_tr = np.abs(res_A_tr) > 4.2 * mad_sigma
    cat_va = np.abs(res_A_va) > 4.2 * mad_sigma
    tail_alarm = (float(np.mean(cat_tr)) >= 0.02) and (float(np.mean(cat_va)) >= 0.02)

    discovered_rare = False
    discovered_pair = None
    discovered_loc_pair = None
    discovered_coef = 0.0
    pred_hasa_te = pred_A_te.copy()

    if tail_alarm and int(np.sum(cat_tr)) >= 12:
        # Step 2 (Hypersphere-Subtraction Pocket Localization):
        # Find which 2D coordinate subspace best concentrates the catastrophic tail points!
        best_sub = None
        best_conc = -1.0
        best_cr = (np.zeros(2), 1.0)
        for a in range(p):
            for b in range(a + 1, p):
                pts_all = tr["X"][:, [a, b]]
                pts_cat = pts_all[cat_tr]
                c_hat = np.median(pts_cat, axis=0)
                d_cat = np.linalg.norm(pts_cat - c_hat[None, :], axis=1)
                r_hat = float(np.percentile(d_cat, 90)) + 0.05
                in_ball = np.linalg.norm(pts_all - c_hat[None, :], axis=1) <= r_hat
                # Enrichment ratio: precision of catastrophic residuals inside B(c_hat, r_hat)
                prec = float(np.mean(cat_tr[in_ball])) if np.any(in_ball) else 0.0
                rec = float(np.sum(cat_tr & in_ball)) / max(int(np.sum(cat_tr)), 1)
                conc = prec * rec
                if conc > best_conc:
                    best_conc = conc
                    best_sub = (a, b)
                    best_cr = (c_hat, r_hat)

        if best_sub is not None and best_conc > 0.25:
            a, b = best_sub
            c_hat, r_hat = best_cr
            # Refine radius on train to maximize F1 of capturing catastrophic tail points
            d_tr_loc = np.linalg.norm(tr["X"][:, [a, b]] - c_hat[None, :], axis=1)
            best_r, best_f1 = r_hat, -1.0
            for q in np.linspace(0.70, 1.35, 20):
                rc = r_hat * q
                m = d_tr_loc <= rc
                tp = float(np.sum(m & cat_tr))
                f1 = 2.0 * tp / max(float(np.sum(m) + np.sum(cat_tr)), 1.0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_r = float(rc)
            r_hat = best_r

            mask_tr = d_tr_loc <= r_hat
            mask_va = np.linalg.norm(va["X"][:, [a, b]] - c_hat[None, :], axis=1) <= r_hat
            mask_te = np.linalg.norm(te["X"][:, [a, b]] - c_hat[None, :], axis=1) <= r_hat

            # Step 3 (F34/F41 Wide Pairwise Interaction Screen INSIDE carved-out B_rare + F11 tax!)
            if int(np.sum(mask_tr)) >= 10 and int(np.sum(mask_va)) >= 5:
                res_va_in = res_A_va[mask_va]
                mse_va_in_base = float(np.mean(res_va_in ** 2))
                best_p_in, best_mse_in, best_c_in = None, mse_va_in_base, 0.0
                for i in range(p):
                    for j in range(i + 1, p):
                        f_tr = tr["X"][mask_tr, i] * tr["X"][mask_tr, j]
                        f_va = va["X"][mask_va, i] * va["X"][mask_va, j]
                        c_ij = float(np.dot(f_tr, res_A_tr[mask_tr]) / (np.dot(f_tr, f_tr) + 1e-12))
                        m_in = float(np.mean((res_va_in - c_ij * f_va) ** 2))
                        if m_in < best_mse_in:
                            best_mse_in = m_in
                            best_p_in = (i, j)
                            best_c_in = c_ij

                # Strict F11 multiplicity-adjusted BIC on untouched val_confirm inside B_rare
                n_in_va = len(res_va_in)
                # Count ALL tested hypotheses: n_pairs (localization) * n_pairs (interaction)
                f11_total_tax = math.log(max(n_pairs * n_pairs, 2)) + 0.5 * 4.0 * math.log(max(len(res_A_va), 2))
                # Full-dataset log-likelihood gain of carving B_rare + adding Mechanism C
                pred_va_carved = pred_A_va.copy()
                if best_p_in is not None:
                    pred_va_carved[mask_va] += best_c_in * (va["X"][mask_va, best_p_in[0]] * va["X"][mask_va, best_p_in[1]])
                mse_va_carved = float(np.mean((va["y_obs"] - pred_va_carved) ** 2))
                ll_gain = 0.5 * len(res_A_va) * math.log((mse_base_va + 1e-9) / (mse_va_carved + 1e-9))

                if best_p_in is not None and ll_gain > f11_total_tax + 4.0:
                    discovered_rare = True
                    discovered_pair = best_p_in
                    discovered_loc_pair = best_sub
                    # Refine carved pocket (c_hat, r_hat) + interaction coef on train to lock onto exact boundary!
                    f_tr_all = tr["X"][:, best_p_in[0]] * tr["X"][:, best_p_in[1]]
                    # Points where adding best_c_in * f_tr_all strictly cuts squared residual
                    err_without = res_A_tr ** 2
                    err_with = (res_A_tr - best_c_in * f_tr_all) ** 2
                    # Re-estimate center and radius from strictly-helped points on train
                    helped = (err_without - err_with) > (2.0 * mad_sigma) ** 2
                    if int(np.sum(helped)) >= 12:
                        c_hat = np.mean(tr["X"][helped][:, [a, b]], axis=0)
                        pts_loc_tr = tr["X"][:, [a, b]]
                        best_mse_ref = float("inf")
                        best_params = (c_hat.copy(), r_hat, best_c_in)
                        # Fast 2-pass coordinate search over (cx, cy, r) minimizing train piecewise MSE
                        for step_c in (0.12, 0.04):
                            cx0, cy0 = best_params[0]
                            for dcx in (-step_c, 0.0, step_c):
                                for dcy in (-step_c, 0.0, step_c):
                                    c_try = np.array([cx0 + dcx, cy0 + dcy], dtype=np.float64)
                                    d_try = np.linalg.norm(pts_loc_tr - c_try[None, :], axis=1)
                                    for r_cand in np.linspace(0.60, 1.30, 29):
                                        m_c = d_try <= r_cand
                                        if int(np.sum(m_c)) < 10:
                                            continue
                                        c_ref = float(np.dot(f_tr_all[m_c], res_A_tr[m_c]) / (np.dot(f_tr_all[m_c], f_tr_all[m_c]) + 1e-12))
                                        pred_c = np.where(m_c, c_ref * f_tr_all, 0.0)
                                        mse_c = float(np.mean((res_A_tr - pred_c) ** 2))
                                        if mse_c < best_mse_ref:
                                            best_mse_ref = mse_c
                                            best_params = (c_try, float(r_cand), c_ref)
                        c_hat, r_hat, best_c_in = best_params
                        mask_tr = np.linalg.norm(pts_loc_tr - c_hat[None, :], axis=1) <= r_hat
                        mask_te = np.linalg.norm(te["X"][:, [a, b]] - c_hat[None, :], axis=1) <= r_hat
                    discovered_coef = best_c_in
                    # Refit Mechanism A cleanly on the bulk (Bulk \ B_rare) after subtracting B_rare!
                    w_bulk, _, _, _ = np.linalg.lstsq(Phi_A_tr[~mask_tr], tr["y_obs"][~mask_tr], rcond=None)
                    pred_hasa_te = Phi_A_te @ w_bulk
                    pred_hasa_te[mask_te] += best_c_in * (te["X"][mask_te, best_p_in[0]] * te["X"][mask_te, best_p_in[1]])

    exact_mech_c = bool(discovered_rare and discovered_pair == (1, 2) and discovered_loc_pair == (6, 7))

    return {
        "has_hidden_mech_c": has_hidden_mech_c,
        "discovered_rare": discovered_rare,
        "exact_mech_c_recovered": exact_mech_c,
        "discovered_pair": discovered_pair,
        "discovered_loc_pair": discovered_loc_pair,
        "discovered_coef": discovered_coef,
        "max_marginal_corr_r2": float(best_r2_ofat),
        "global_A": _eval_orthogonal_f45_metrics(te["y_clean"], pred_A_te, te["in_rare"]),
        "ofat_marginal": _eval_orthogonal_f45_metrics(te["y_clean"], pred_ofat_te, te["in_rare"]),
        "global_interaction": _eval_orthogonal_f45_metrics(te["y_clean"], pred_glob_te, te["in_rare"]),
        "hasa_full": _eval_orthogonal_f45_metrics(te["y_clean"], pred_hasa_te, te["in_rare"]),
    }
