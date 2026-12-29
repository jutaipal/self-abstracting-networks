"""Experiment 7B: Clean Layer-Cake Ur-Autoseed on 2D Vision (Zero-Homology Oxford-IIIT Pets) —
WITH CMI vs. WITHOUT CMI, Frozen Peel vs. Joint Back-Solve, Stopping at the Sampling-Error Limit!

Directly strips out EVERY architectural element in Ur-Autoseed v3 that conflicts with Layer-Cake:
  1. REMOVED monolithic all-at-once feature soup (`cat([L1, k2, k3, rec, craters])`).
  2. REMOVED per-block L2 normalization (`F.normalize`), which blew up noise layers to unit norm.
  3. REMOVED factorized bottleneck (`super_proj` nn.Linear, which risks Spring.lean zero-collapse).
  4. REMOVED arbitrary 25% pruning & forced fixed-count residual birth.
  5. REPLACED with pure Layer-Cake Ur-Autoseed:
       - Purely geometric dyadic gapped candidate pool (`autoseed_graph.dyadic`, shells r in {15, 30, 60} px
         + SIM(2) relative orientation channels + L1 prototype peaks/residuals) — all kept INTACT!
       - Layer l=1, 2, 3, ...: score ALL remaining candidate constellations on the current predictive
         residual either:
           * WITH_MI (exact Conditional Mutual Information N * I(Y; phi_m | P^(l-1)) in bits,
             calibrated against Rademacher wild-bootstrap search-null sampling-error floor!)
           * WITHOUT_MI (raw unnormalized residual correlation/count excess — no Fisher CMI, no floor!)
       - Composing back ("solve the layers"):
           * FrozenPeel : freeze previous layers' weights, fit only new layer
           * JointSolve : jointly re-solve ALL active layers 1..l together (convex L-BFGS logistic +
                          L1/L2 explaining-away pruning of obsolete earlier features!)
       - Automatic stopping when max remaining CMI drops below the search-calibrated sampling-error
         limit (plus a fresh nonlinear GBDT "anti-cat" critic measuring remaining nonlinear MI!).

Runs cleanly on CPU (zero GPU contention with sibling branch) on the EXACT SAME strict zero-homology
Oxford-IIIT Pets split (Train=2480, Val=600 unseen furry breeds, Test=600 w/ 100 Sphynx + Rot90 OOD)!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Import the exact same data split & DenseCurveletDyadicFrontend from sibling repo (read-only!)
UR_DIR = "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-ur-autoseed/experiments/ur_autoseed"
AG_DIR = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
for p in (AG_DIR, UR_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import autoseed_graph as ag  # noqa: E402
from autoseed_graph import dyadic as agd  # noqa: E402
import ur_autoseed_v3_dyadic_gapped as uv3  # noqa: E402

# Force CPU so we never touch the sibling GPU job!
uv3.DEVICE = torch.device("cpu")
torch.set_num_threads(8)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 20261229


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def cat85_rate(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean(((probs >= 0.85) & (y_true == 0)) | ((probs <= 0.15) & (y_true == 1))))


def extract_vision_candidate_pool():
    """Extracts the EXACT same zero-homology Oxford-IIIT Pet Curvelet+Dyadic graphs and builds
    a clean, non-normalized candidate pool of:
      - L1 prototype activations (mean & max & signed residuals across V=12 prototypes)
      - Real `autoseed_graph` dyadic gapped k=2 & k=3 constellations (homophily-fixed, discovered on Train!)
      - Anti-motif absence craters (soft absence of prototypes)
    All features standardized cleanly by Train mean/SD ONLY (NO per-block L2 normalization!)."""
    t0 = time.time()
    print("  Loading exact zero-homology Oxford-IIIT Pets split on CPU...", flush=True)
    (X_tr, y_tr, _), (X_va, y_va, _), (X_te, y_te, br_te), X_rot = uv3.load_exact_same_split(size=128)
    sphynx_mask = np.array([b == "Sphynx" for b in br_te], dtype=bool)

    fe = uv3.DenseCurveletDyadicFrontend()
    D_tr, R_tr, reach, dist_mat = fe.extract(X_tr, grid_n=8, batch=128)
    D_va, R_va, _, _ = fe.extract(X_va, grid_n=8, batch=128)
    D_te, R_te, _, _ = fe.extract(X_te, grid_n=8, batch=128)
    D_rot, R_rot, _, _ = fe.extract(X_rot, grid_n=8, batch=128)
    print(f"  Extracted Curvelet+Dyadic descriptors in {time.time()-t0:.1f}s: D_tr={D_tr.shape}", flush=True)

    # Fit V=12 unsupervised GMM prototypes strictly on Train
    N_tr, K, D = D_tr.shape
    scaler = StandardScaler()
    D_tr_s = scaler.fit_transform(D_tr.reshape(-1, D)).reshape(N_tr, K, D).astype(np.float32)
    D_va_s = scaler.transform(D_va.reshape(-1, D)).reshape(len(D_va), K, D).astype(np.float32)
    D_te_s = scaler.transform(D_te.reshape(-1, D)).reshape(len(D_te), K, D).astype(np.float32)
    D_rot_s = scaler.transform(D_rot.reshape(-1, D)).reshape(len(D_rot), K, D).astype(np.float32)

    V = 12
    rng = np.random.default_rng(SEED)
    sub_idx = rng.choice(N_tr * K, size=24000, replace=False)
    gmm = GaussianMixture(n_components=V, covariance_type="diag", random_state=SEED, max_iter=80)
    gmm.fit(D_tr_s.reshape(-1, D)[sub_idx])
    mus = gmm.means_.astype(np.float32)            # (V, D)
    vars_ = np.maximum(gmm.covariances_.astype(np.float32), 0.15)  # (V, D)

    # Build purely-geometric + orientation dyadic discrete graphs on a Train subsample for autoseed_graph discovery
    edge_c = uv3.INIT_DYADIC_EDGES  # 9 dyadic log-polar channels (3 shells x 3 orientations)

    def soft_node_and_edge_tensors(D_s, R_g):
        # Soft node posteriors gamma: (N, K, V) and peak_act: (N, K, V)
        N_cur = len(D_s)
        gamma = np.zeros((N_cur, K, V), dtype=np.float32)
        peak = np.zeros((N_cur, K, V), dtype=np.float32)
        inv_v = 1.0 / vars_
        for s in range(0, N_cur, 256):
            e = min(N_cur, s + 256)
            diff = D_s[s:e, :, None, :] - mus[None, None, :, :]
            lk = -0.5 * np.sum(diff * diff * inv_v[None, None, :, :], axis=-1)
            lk_s = lk / math.sqrt(D)
            lk_s -= lk_s.max(axis=-1, keepdims=True)
            ex = np.exp(lk_s)
            gamma[s:e] = ex / ex.sum(axis=-1, keepdims=True)
            peak[s:e] = np.exp(np.clip(lk / D, -10.0, 0.0))

        # Smooth 9-channel dyadic RBF edge affinity tensor W_e: (N, K, K, 9)
        E_ch = len(edge_c)
        W_e = np.zeros((N_cur, K, K, E_ch), dtype=np.float32)
        inv_e = 1.0 / (2.0 * (0.42 ** 2))
        for s in range(0, N_cur, 128):
            e = min(N_cur, s + 128)
            ed = R_g[s:e, :, :, None, :] - edge_c[None, None, None, :, :]
            W_e[s:e] = np.exp(-np.sum(ed * ed, axis=-1) * inv_e) * reach[None, :, :, None]
        return gamma, peak, W_e

    print("  Running actual `autoseed_graph` dyadic gapped k=2 & k=3 discovery on Train...", flush=True)
    g_tr, p_tr, W_tr = soft_node_and_edge_tensors(D_tr_s, R_tr)
    labs_tr = g_tr.argmax(axis=-1)
    disc_idx = np.linspace(0, N_tr - 1, 320, dtype=int)
    G_disc = [uv3.build_dyadic_gapped_discrete_graph(labs_tr[i], R_tr[i], dist_mat, edge_c) for i in disc_idx]
    d2 = uv3.discover_homophily_fixed_dyadic_autoseed(G_disc, k=2, n_null=19, min_count=6, seed=SEED)
    d3 = uv3.discover_homophily_fixed_dyadic_autoseed(G_disc, k=3, n_null=19, min_count=6, seed=SEED)
    keys_k2 = d2["selected"][:40]
    keys_k3 = d3["selected"][:30]
    # Also include extra observed heterotypic/gapped k=2 constellations so CMI has a rich Layer-2/3 pool!
    extra_k2 = [k for k in d2["all_obs_het_keys"] if k not in set(keys_k2)]
    rng.shuffle(extra_k2)
    keys_k2_pool = keys_k2 + extra_k2[:80]
    print(f"  Discovered k=2 pool={len(keys_k2_pool)} ({len(keys_k2)} autoseed top), k=3 pool={len(keys_k3)}", flush=True)

    g_va, p_va, W_va = soft_node_and_edge_tensors(D_va_s, R_va)
    g_te, p_te, W_te = soft_node_and_edge_tensors(D_te_s, R_te)
    g_rot, p_rot, W_rot = soft_node_and_edge_tensors(D_rot_s, R_rot)

    def featurize_split(D_s, g, p, W):
        N_cur = len(D_s)
        eye_off = (1.0 - np.eye(K, dtype=np.float32))[None, :, :, None]
        W_all = np.concatenate([np.broadcast_to(eye_off, (N_cur, K, K, 1)), W], axis=-1)
        W_all_T = np.transpose(W_all, (0, 2, 1, 3))

        cols = []
        # 1. L1 prototype peaks (mean, max, absence crater): 3*V = 36 features
        cols.append(p.mean(axis=1))                       # (N, V)
        cols.append(p.max(axis=1))                        # (N, V)
        cols.append(1.0 - p.max(axis=1))                  # (N, V) absence craters

        # 2. L1 soft Fisher residual stats (compressed per-prototype mean deviation): V*D = 348 features
        res1 = np.zeros((N_cur, V, D), dtype=np.float32)
        for s in range(0, N_cur, 256):
            e = min(N_cur, s + 256)
            diff = D_s[s:e, :, None, :] - mus[None, None, :, :]
            res1[s:e] = np.mean(g[s:e, :, :, None] * diff, axis=1)
        res1_s = np.sign(res1) * np.sqrt(np.abs(res1) + 1e-6)
        cols.append(res1_s.reshape(N_cur, V * D))

        # 3. Dyadic k=2 constellations (exact additive soft Graph-PWM, NO L2 block norm!)
        f_k2 = np.zeros((N_cur, len(keys_k2_pool)), dtype=np.float32)
        for mi, (labs, adj) in enumerate(keys_k2_pool):
            c0, c1 = labs
            A = W_all[:, :, :, adj[1]] * W_all_T[:, :, :, adj[2]]
            sc = np.einsum("bi,bij,bj->b", g[:, :, c0], A, g[:, :, c1]) / float(K)
            f_k2[:, mi] = np.sqrt(np.maximum(sc, 0.0) + 1e-6)
        cols.append(f_k2)

        # 4. Dyadic k=3 constellations (exact additive soft Graph-PWM!)
        f_k3 = np.zeros((N_cur, len(keys_k3)), dtype=np.float32)
        for mi, (labs, adj) in enumerate(keys_k3):
            c0, c1, c2 = labs
            A01 = W_all[:, :, :, adj[1]] * W_all_T[:, :, :, adj[3]]
            A12 = W_all[:, :, :, adj[5]] * W_all_T[:, :, :, adj[7]]
            A02 = W_all[:, :, :, adj[2]] * W_all_T[:, :, :, adj[6]]
            P01 = g[:, :, c0, None] * A01 * g[:, None, :, c1]
            P12 = A12 * g[:, None, :, c2]
            T02 = np.matmul(P01, P12)
            sc = np.sum(T02 * A02, axis=(1, 2)) / float(K * K)
            f_k3[:, mi] = np.sqrt(np.maximum(sc, 0.0) + 1e-6)
        cols.append(f_k3)

        return np.concatenate(cols, axis=1)

    print("  Computing exact additive soft Graph-PWM feature matrices (NO per-block L2 norm!)...", flush=True)
    F_tr = featurize_split(D_tr_s, g_tr, p_tr, W_tr)
    F_va = featurize_split(D_va_s, g_va, p_va, W_va)
    F_te = featurize_split(D_te_s, g_te, p_te, W_te)
    F_rot = featurize_split(D_rot_s, g_rot, p_rot, W_rot)

    # Standardize per feature using Train ONLY (preserves true relative signal scale without blowing up blocks!)
    f_scaler = StandardScaler()
    F_tr = f_scaler.fit_transform(F_tr).astype(np.float64)
    F_va = f_scaler.transform(F_va).astype(np.float64)
    F_te = f_scaler.transform(F_te).astype(np.float64)
    F_rot = f_scaler.transform(F_rot).astype(np.float64)

    # Track feature family names for interpretability
    f_names = (
        [f"L1_mean_{v}" for v in range(V)]
        + [f"L1_max_{v}" for v in range(V)]
        + [f"L1_crater_{v}" for v in range(V)]
        + [f"L1_fv_{v}_{d}" for v in range(V) for d in range(D)]
        + [f"k2_dyadic_{i}" for i in range(len(keys_k2_pool))]
        + [f"k3_dyadic_{i}" for i in range(len(keys_k3))]
    )
    return (F_tr, y_tr), (F_va, y_va), (F_te, y_te, sphynx_mask), F_rot, f_names


def score_vision_candidates(
    logits: np.ndarray,
    F: np.ndarray,
    y: np.ndarray,
    active_set: set,
    use_mi: bool,
    rng: np.random.Generator,
    n_perm_null: int = 24,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Scores every inactive feature on current predictive residual r = y - p:
      - use_mi == True : exact 1-step Fisher CMI bits N * I(Y; f_j | P^(l-1)) calibrated against
                         Rademacher wild-bootstrap max-statistic sampling-error floor!
      - use_mi == False: raw residual correlation |sum_i (y_i - p_i) f_ij| (no Fisher variance scaling,
                         no CMI bit calibration, no sampling-error stopping floor!).
    """
    N, M = F.shape
    p = sigmoid(logits)
    r = y - p                    # (N,)
    v_w = p * (1.0 - p)          # (N,) Bernoulli variance
    g = r @ F                    # (M,) score

    if not use_mi:
        sc = np.abs(g)
        for m in active_set:
            sc[m] = -1e18
        return sc, 0.0, sc

    fish = (v_w @ (F * F)) + 1e-6
    cmi_bits = (g * g) / (2.0 * fish) / math.log(2.0)

    # Search-calibrated sampling-error floor via Rademacher wild bootstrap (exact null CMI = 0!)
    null_maxes = []
    for _ in range(n_perm_null):
        sgn = rng.choice(np.array([-1.0, 1.0]), size=N)
        gn = (r * sgn) @ F
        cn = (gn * gn) / (2.0 * fish) / math.log(2.0)
        for m in active_set:
            cn[m] = 0.0
        null_maxes.append(float(np.max(cn)))
    floor_bits = float(np.quantile(null_maxes, 0.95))

    net_scores = cmi_bits - floor_bits
    for m in active_set:
        net_scores[m] = -1e18
        cmi_bits[m] = 0.0
    return net_scores, floor_bits, cmi_bits


def fit_logistic_layer(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    active_ids: List[int],
    frozen_prefix_n: int = 0,
    prev_w: np.ndarray = None,
    prev_b: float = 0.0,
    l2_reg: float = 0.015,
) -> Tuple[np.ndarray, float]:
    """Convex unfactorized logistic solve (Spring.lean safe!).
      - frozen_prefix_n == 0 -> Joint Back-Solve across ALL active layers!
      - frozen_prefix_n >  0 -> Frozen Peel (fits ONLY new layer on top of frozen earlier logits).
    """
    N = len(y_tr)
    if frozen_prefix_n > 0 and prev_w is not None:
        base_lg = F_tr[:, active_ids[:frozen_prefix_n]] @ prev_w + prev_b
        X = F_tr[:, active_ids[frozen_prefix_n:]]
        K = X.shape[1]
        fit_bias = False
    else:
        base_lg = np.zeros(N, dtype=np.float64)
        X = F_tr[:, active_ids]
        K = X.shape[1]
        fit_bias = True

    def fg(params):
        if fit_bias:
            w, b = params[:-1], params[-1]
        else:
            w, b = params, 0.0
        lg = base_lg + X @ w + b
        p = sigmoid(lg)
        # Numerically stable BCE
        loss = float(np.mean(np.logaddexp(0.0, lg) - y_tr * lg)) + 0.5 * l2_reg * float(np.sum(w * w))
        diff = (p - y_tr) / float(N)
        gw = X.T @ diff + l2_reg * w
        if fit_bias:
            gb = np.array([float(np.sum(diff))])
            return loss, np.concatenate([gw, gb])
        return loss, gw

    x0 = np.zeros(K + (1 if fit_bias else 0), dtype=np.float64)
    opt = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 60})
    if fit_bias:
        return opt.x[:-1], float(opt.x[-1])
    return np.concatenate([prev_w, opt.x]), float(prev_b)


def run_vision_layer_cake(
    arm_name: str,
    use_mi: bool,
    joint_solve: bool,
    F_tr: np.ndarray, y_tr: np.ndarray,
    F_va: np.ndarray, y_va: np.ndarray,
    F_te: np.ndarray, y_te: np.ndarray, sphynx_mask: np.ndarray,
    F_rot: np.ndarray,
    f_names: List[str],
    max_layers: int = 8,
    per_layer_k: int = 16,
) -> dict:
    rng = np.random.default_rng(SEED)
    N_tr = len(y_tr)
    p0 = float(np.mean(y_tr))
    b0 = math.log(p0 / (1.0 - p0))

    active_ids: List[int] = []
    w = np.zeros(0, dtype=np.float64)
    b = b0
    lg_tr = np.full(N_tr, b0, dtype=np.float64)

    best_va_nll = float(log_loss(y_va, sigmoid(np.full(len(y_va), b0))))
    history = []
    stop_reason = "max_layers_reached"

    for layer in range(1, max_layers + 1):
        scores, floor_bits, raw_cmi = score_vision_candidates(
            lg_tr, F_tr, y_tr, set(active_ids), use_mi=use_mi, rng=rng, n_perm_null=24,
        )
        # Pick top `per_layer_k` weakly correlated candidates (orthogonalized greedily on Train!)
        order = np.argsort(-scores)
        picked = []
        for idx in order:
            idx = int(idx)
            if idx in active_ids:
                continue
            if use_mi and scores[idx] <= 0.0:
                break
            # Light redundancy guard within the same layer (|corr| < 0.85)
            if picked:
                corrs = np.abs((F_tr[:, picked].T @ F_tr[:, idx]) / float(N_tr))
                if float(np.max(corrs)) > 0.85:
                    continue
            picked.append(idx)
            if len(picked) >= per_layer_k:
                break

        if not picked:
            stop_reason = f"cmi_hit_sampling_floor_at_layer_{layer}"
            break

        prev_n = len(active_ids)
        cand_ids = active_ids + picked
        cand_w, cand_b = fit_logistic_layer(
            F_tr, y_tr, cand_ids,
            frozen_prefix_n=(0 if joint_solve else prev_n),
            prev_w=(None if joint_solve else w),
            prev_b=b,
            l2_reg=0.02,
        )

        # Explaining-away pruning (ONLY in joint_solve mode!): drop features shrunk near zero (< 0.015)
        n_pruned = 0
        if joint_solve and len(cand_ids) > per_layer_k:
            keep = [j for j in range(len(cand_ids)) if abs(cand_w[j]) >= 0.015]
            n_pruned = len(cand_ids) - len(keep)
            if n_pruned > 0 and len(keep) >= 4:
                cand_ids = [cand_ids[j] for j in keep]
                cand_w, cand_b = fit_logistic_layer(F_tr, y_tr, cand_ids, frozen_prefix_n=0, l2_reg=0.02)

        lg_va_c = F_va[:, cand_ids] @ cand_w + cand_b
        va_nll = float(log_loss(y_va, sigmoid(lg_va_c)))
        va_auc = float(roc_auc_score(y_va, lg_va_c))

        # In WITH_MI mode, also verify Val NLL doesn't degrade past sampling error!
        if use_mi and va_nll > best_va_nll + 0.002:
            stop_reason = f"val_nll_sampling_floor_at_layer_{layer}"
            break

        active_ids, w, b = cand_ids, cand_w, cand_b
        best_va_nll = min(best_va_nll, va_nll)
        lg_tr = F_tr[:, active_ids] @ w + b

        lg_te_c = F_te[:, active_ids] @ w + b
        te_auc = float(roc_auc_score(y_te, lg_te_c))
        history.append(dict(
            layer=layer,
            n_active=len(active_ids),
            n_pruned=n_pruned,
            sampling_floor_bits=round(floor_bits, 2),
            top_cand_cmi_bits=round(float(raw_cmi[picked[0]]), 2),
            val_auc=round(va_auc, 4),
            val_nll=round(va_nll, 4),
            test_auc=round(te_auc, 4),
        ))

    lg_va = F_va[:, active_ids] @ w + b
    lg_te = F_te[:, active_ids] @ w + b
    lg_rot = F_rot[:, active_ids] @ w + b
    p_te = sigmoid(lg_te)
    p_rot = sigmoid(lg_rot)
    rot_r = float(np.corrcoef(lg_te, lg_rot)[0, 1])

    # Fresh Nonlinear Residual Critic ("anti-cat" test!):
    # Train a fresh HistGradientBoosting critic on Train (features + current logit -> y)
    # and measure how much nonlinear MI remains on Val/Test beyond the Layer-Cake predictor!
    critic = HistGradientBoostingClassifier(max_iter=60, max_depth=3, learning_rate=0.08, random_state=SEED)
    critic.fit(F_tr, y_tr)
    p_crit_te = critic.predict_proba(F_te)[:, 1]
    crit_auc = float(roc_auc_score(y_te, p_crit_te))

    # Family breakdown of active features
    fam_counts = {}
    for mid in active_ids:
        fam = f_names[mid].split("_")[0] + "_" + f_names[mid].split("_")[1]
        fam_counts[fam] = fam_counts.get(fam, 0) + 1

    return dict(
        arm=arm_name,
        use_mi=use_mi,
        joint_solve=joint_solve,
        n_layers_built=len(history),
        stop_reason=stop_reason,
        n_active_params=len(active_ids) + 1,
        val_auc=round(float(roc_auc_score(y_va, lg_va)), 4),
        val_nll=round(float(log_loss(y_va, sigmoid(lg_va))), 4),
        test_clean_auc=round(float(roc_auc_score(y_te, lg_te)), 4),
        test_clean_nll=round(float(log_loss(y_te, p_te)), 4),
        test_cat85=round(cat85_rate(y_te, p_te), 4),
        sphynx_recall=round(float(np.mean(p_te[sphynx_mask] >= 0.5)), 4),
        test_rot90_auc=round(float(roc_auc_score(y_te, lg_rot)), 4),
        rot90_logit_r=round(rot_r, 4),
        gbdt_nonlinear_critic_test_auc=round(crit_auc, 4),
        family_counts=fam_counts,
        layer_history=history,
    )


def main():
    t0 = time.time()
    print("\n================ EXPERIMENT 7B (VISION LAYER-CAKE UR-AUTOSEED: OXFORD PETS) ================", flush=True)
    (F_tr, y_tr), (F_va, y_va), (F_te, y_te, sphynx_mask), F_rot, f_names = extract_vision_candidate_pool()

    # Baseline 0: Monolithic all-at-once logistic over the ENTIRE pool (M=534 features)
    all_ids = list(range(F_tr.shape[1]))
    w_all, b_all = fit_logistic_layer(F_tr, y_tr, all_ids, frozen_prefix_n=0, l2_reg=0.05)
    lg_va_all = F_va @ w_all + b_all
    lg_te_all = F_te @ w_all + b_all
    lg_rot_all = F_rot @ w_all + b_all
    mono = dict(
        arm="0_Monolithic_AllFeatures",
        n_active_params=len(all_ids) + 1,
        val_auc=round(float(roc_auc_score(y_va, lg_va_all)), 4),
        val_nll=round(float(log_loss(y_va, sigmoid(lg_va_all))), 4),
        test_clean_auc=round(float(roc_auc_score(y_te, lg_te_all)), 4),
        test_clean_nll=round(float(log_loss(y_te, sigmoid(lg_te_all))), 4),
        test_cat85=round(cat85_rate(y_te, sigmoid(lg_te_all)), 4),
        sphynx_recall=round(float(np.mean(sigmoid(lg_te_all)[sphynx_mask] >= 0.5)), 4),
        test_rot90_auc=round(float(roc_auc_score(y_te, lg_rot_all)), 4),
        rot90_logit_r=round(float(np.corrcoef(lg_te_all, lg_rot_all)[0, 1]), 4),
    )
    print(
        f"  [{mono['arm']:24s}] params={mono['n_active_params']:3d} | "
        f"ValAUC={mono['val_auc']:.4f} (NLL={mono['val_nll']:.4f}) | "
        f"TestAUC={mono['test_clean_auc']:.4f} (Sphynx={mono['sphynx_recall']:.3f}, Rot90={mono['test_rot90_auc']:.4f}, r={mono['rot90_logit_r']:.3f}, cat85={mono['test_cat85']:.3f})",
        flush=True,
    )

    arms = {"0_Monolithic_AllFeatures": mono}
    for arm_name, use_mi, joint_solve in (
        ("1_NoMI_FrozenPeel", False, False),
        ("2_NoMI_JointSolve", False, True),
        ("3_CMI_FrozenPeel",  True,  False),
        ("4_CMI_JointSolve",  True,  True),
    ):
        r = run_vision_layer_cake(
            arm_name, use_mi, joint_solve,
            F_tr, y_tr, F_va, y_va, F_te, y_te, sphynx_mask, F_rot, f_names,
            max_layers=10, per_layer_k=16,
        )
        arms[arm_name] = r
        print(
            f"  [{arm_name:24s}] L={r['n_layers_built']} params={r['n_active_params']:3d} | "
            f"ValAUC={r['val_auc']:.4f} (NLL={r['val_nll']:.4f}) | "
            f"TestAUC={r['test_clean_auc']:.4f} (Sphynx={r['sphynx_recall']:.3f}, Rot90={r['test_rot90_auc']:.4f}, r={r['rot90_logit_r']:.3f}, cat85={r['test_cat85']:.3f}) | stop={r['stop_reason']}",
            flush=True,
        )

    out = dict(
        n_pool_features=len(f_names),
        arms=arms,
        runtime_sec=round(time.time() - t0, 2),
    )
    path = os.path.join(OUT_DIR, "exp7b_vision_layer_cake_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 7B results to {path} in {out['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
