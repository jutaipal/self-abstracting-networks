"""Shared Cross-Domain F45 Evaluation & Matched-Model SAN Benchmark Harness.

Runs one uniform, zero-leakage scientific protocol across all 5 pilot domains
(Newtonian Physics, Quantum Mechanics, Astronomy, Chess, Go):
  - 4-way disjoint split: train / val_screen / val_confirm / locked test_id + locked test_ood
  - Matched Null Control (permuted labels) verifying zero false discoveries under Kraft MDL
  - 6 matched model arms:
      1. H0_Additive_Ridge       : additive linear/logistic baseline ceiling
      2. f_BB_MLP (+ f_BB_CNN)   : strong end-to-end black-box baseline
      3. SAN_Default_ASA         : out-of-the-box SANSession (blind prior=None, Kraft gate)
      4. SAN_Visionary_ASA       : SANSession + VisionaryAdviser + AdviceDeviationAdviser
      5. HASA_CrystalFluid       : Tier-0 Kraft-gated H-ASA consolidation (Crystal + Fluid)
      6. Crystal_Plus_Fluid      : val_screen-fit blend + Law-of-Total-Variance sigma check
  - Full AGENTS.md F45 multi-metric vector (`san.eval.evaluate_predictor_f45`),
    black-box residual hunter `r_BB` whitening, OOD gap, domain symmetry violation,
    discovered rules, description length (bits), and wall-clock time.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression, RidgeCV

from san.core.types import Prediction, UncertaintyEstimate
from san.eval.metrics import evaluate_predictor_f45
from san.session import SANSession, SessionBudget
from san.visionary import AdviceDeviationAdviser, VisionaryAdviser


def _law_of_total_variance_sigma(
    y_screen: np.ndarray,
    preds_screen: Sequence[np.ndarray],
    sigmas_screen: Sequence[Optional[np.ndarray]],
    weights: np.ndarray,
    pred_ens_screen: np.ndarray,
    *,
    predictor_fns: Sequence[Callable[[np.ndarray], np.ndarray]],
    sigma_fns: Sequence[Callable[[np.ndarray], Optional[np.ndarray]]],
) -> Tuple[Callable[[np.ndarray], np.ndarray], float]:
    """Law-of-Total-Variance ensemble uncertainty calibrated strictly on `val_screen`:
        sigma^2(x) = sum_k w_k * sigma_k^2(x) + sum_k w_k * (mu_k(x) - mu_bar(x))^2
    with 1-parameter Gaussian NLL multiplier `c_cal` fit strictly on `val_screen`."""
    y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
    Ps = np.column_stack([np.asarray(p, dtype=np.float64).ravel() for p in preds_screen])
    K = Ps.shape[1]
    w_tilde = np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
    w_tilde = w_tilde / max(float(np.sum(w_tilde)), 1e-12)
    fallback_vars = np.array([max(float(np.mean((y_sc - Ps[:, k]) ** 2)), 1e-6) for k in range(K)])
    Vs = np.zeros_like(Ps)
    for k in range(K):
        sk = sigmas_screen[k]
        Vs[:, k] = np.maximum(np.asarray(sk, dtype=np.float64).ravel() ** 2, 1e-8) if sk is not None else fallback_vars[k]
    mu_bar_sc = Ps @ w_tilde
    raw_var_sc = np.maximum(Vs @ w_tilde + ((Ps - mu_bar_sc[:, None]) ** 2) @ w_tilde, 1e-8)
    resid2_sc = (y_sc - np.asarray(pred_ens_screen, dtype=np.float64).ravel()) ** 2
    c_cal = float(np.clip(math.sqrt(max(float(np.mean(resid2_sc / raw_var_sc)), 1e-6)), 0.2, 5.0))

    def _sigma_fn(X: np.ndarray) -> np.ndarray:
        Px = np.column_stack([np.asarray(fn(X), dtype=np.float64).ravel() for fn in predictor_fns])
        Vx = np.zeros_like(Px)
        for k in range(K):
            sk = sigma_fns[k](X)
            Vx[:, k] = np.maximum(np.asarray(sk, dtype=np.float64).ravel() ** 2, 1e-8) if sk is not None else fallback_vars[k]
        mu_bar = Px @ w_tilde
        raw_var = np.maximum(Vx @ w_tilde + ((Px - mu_bar[:, None]) ** 2) @ w_tilde, 1e-8)
        return c_cal * np.sqrt(raw_var)

    return _sigma_fn, c_cal


@dataclass
class DomainTask:
    domain: str
    task_id: str
    title: str
    task_type: str  # "regression" | "binary"
    data_source: str  # "real_public" | "exact_simulation"
    feature_names: List[str]
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test_id: np.ndarray
    y_test_id: np.ndarray
    X_test_ood: np.ndarray
    y_test_ood: np.ndarray
    rare_mask_id: np.ndarray
    rare_label: str
    cat_threshold: float
    val_groups: Optional[np.ndarray] = None
    symmetry_probe: Optional[Callable[[Callable[[np.ndarray], np.ndarray], np.ndarray], Dict[str, float]]] = None
    symmetry_transform: Optional[Callable[[np.ndarray], Tuple[np.ndarray, float]]] = None
    # symmetry_transform(X) -> (X_sym, sign) where sign=+1 for invariance, -1 for antisymmetry
    grid_shape: Optional[Tuple[int, int, int]] = None  # (C, H, W) if 2D board grid
    shared_scale_groups: Optional[List[List[int]]] = None  # indices sharing one scale (preserves exact diffs!)
    feature_units: Optional[List[Optional[str]]] = None    # physical units preventing cross-unit abs_diff!
    metadata: Dict[str, Any] = field(default_factory=dict)


class GroupAwareScaler:
    """Train-only scaler that preserves exact differences inside homogeneous groups
    (e.g., SDSS u,g,r,i,z magnitudes, spatial coords, board stones)."""

    def __init__(self, shared_groups: Optional[List[List[int]]] = None) -> None:
        self.shared_groups = shared_groups or []
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "GroupAwareScaler":
        X2 = np.asarray(X, dtype=np.float64)
        d = X2.shape[1]
        mu = np.mean(X2, axis=0)
        sd = np.std(X2, axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        for grp in self.shared_groups:
            if not grp:
                continue
            g_mu = float(np.mean(X2[:, grp]))
            g_sd = float(np.std(X2[:, grp]))
            if g_sd < 1e-8:
                g_sd = 1.0
            for j in grp:
                mu[j] = g_mu
                sd[j] = g_sd
        self.mean_ = mu
        self.scale_ = sd
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _CompactMLP(nn.Module):
    def __init__(self, d_in: int, hidden: Tuple[int, int] = (128, 64), out_dim: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden[0]),
            nn.SiLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.SiLU(),
            nn.Linear(hidden[1], out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _CompactGridCNN(nn.Module):
    def __init__(self, grid_shape: Tuple[int, int, int], out_dim: int = 1) -> None:
        super().__init__()
        c, h, w = grid_shape
        self.grid_shape = grid_shape
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * h * w, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, h, w = self.grid_shape
        xg = x.view(-1, c, h, w)
        return self.head(self.conv(xg))


def _fit_torch_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    task_type: str,
    seed: int,
    grid_shape: Optional[Tuple[int, int, int]] = None,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    hidden: Tuple[int, int] = (128, 64),
) -> Tuple[nn.Module, float]:
    """Fast, deterministic compact MLP/CNN with early stopping strictly on `val_screen`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _get_device()
    out_dim = 1 if task_type == "binary" else 2  # mean + log_sigma for regression
    if grid_shape is not None:
        model: nn.Module = _CompactGridCNN(grid_shape, out_dim=out_dim).to(device)
    else:
        model = _CompactMLP(X_tr.shape[1], hidden=hidden, out_dim=out_dim).to(device)

    x_tr_t = torch.as_tensor(np.array(X_tr, dtype=np.float32, copy=True), device=device)
    y_tr_t = torch.as_tensor(np.array(y_tr, dtype=np.float32, copy=True), device=device)
    x_va_t = torch.as_tensor(np.array(X_va, dtype=np.float32, copy=True), device=device)
    y_va_t = torch.as_tensor(np.array(y_va, dtype=np.float32, copy=True), device=device)

    y_std = max(float(np.std(y_tr)), 1e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    n = len(X_tr)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 17)

    bce = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = x_tr_t[idx], y_tr_t[idx]
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            if task_type == "binary":
                loss = bce(out.squeeze(-1), yb)
            else:
                mu = out[:, 0]
                log_s = torch.clamp(out[:, 1], min=-5.0, max=4.0)
                if ep < 15:
                    # Warm-start mean first so heteroscedastic head doesn't collapse
                    loss = torch.mean(((yb - mu) / y_std) ** 2)
                else:
                    var = torch.exp(2.0 * log_s) + 1e-4
                    loss = 0.5 * torch.mean(torch.log(var) + ((yb - mu) ** 2) / var)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            vo = model(x_va_t)
            if task_type == "binary":
                vloss = float(bce(vo.squeeze(-1), y_va_t).item())
            else:
                vmu = vo[:, 0]
                if ep < 15:
                    vloss = float(torch.mean(((y_va_t - vmu) / y_std) ** 2).item())
                else:
                    vlog_s = torch.clamp(vo[:, 1], min=-5.0, max=4.0)
                    vvar = torch.exp(2.0 * vlog_s) + 1e-4
                    vloss = float((0.5 * torch.mean(torch.log(vvar) + ((y_va_t - vmu) ** 2) / vvar)).item())
            if vloss < best_loss - 1e-5:
                best_loss = vloss
                best_state = copy.deepcopy(model.state_dict())
                bad = 0
            else:
                bad += 1
                if ep >= 20 and bad >= 12:
                    break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_loss


def _predict_torch(model: nn.Module, X: np.ndarray, *, task_type: str) -> Prediction:
    device = next(model.parameters()).device
    with torch.no_grad():
        xt = torch.as_tensor(X, dtype=torch.float32, device=device)
        out = model(xt).detach().cpu().numpy()
    if task_type == "binary":
        logits = np.clip(out.ravel(), -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return Prediction(mean=probs, probs=probs)
    mu = out[:, 0].astype(np.float64)
    sigma = np.exp(np.clip(out[:, 1], -5.0, 4.0)).astype(np.float64)
    sigma = np.maximum(sigma, 1e-4)
    return Prediction(mean=mu, uncertainty=UncertaintyEstimate(total_std=sigma))


class _SANBinaryWrapper:
    """Thin train-only logistic readout over SANSession's Kraft-selected feature basis."""

    def __init__(self, session: SANSession, y_train_bin: np.ndarray) -> None:
        self.session = session
        Z_tr = session._build_design(session.X_train, session.active_features)
        # Drop constant bias column (index 0) since LogisticRegression fits intercept
        if Z_tr.shape[1] > 1:
            self.clf: Optional[LogisticRegression] = LogisticRegression(C=2.0, max_iter=500)
            self.clf.fit(Z_tr[:, 1:], (y_train_bin > 0.5).astype(int))
        else:
            self.clf = None
            self.base_p = float(np.clip(np.mean(y_train_bin), 1e-5, 1.0 - 1e-5))

    def predict(self, X: np.ndarray) -> Prediction:
        Z = self.session._build_design(np.atleast_2d(np.asarray(X, dtype=np.float64)), self.session.active_features)
        if self.clf is None:
            p = np.full(len(Z), self.base_p, dtype=np.float64)
        else:
            p = np.clip(self.clf.predict_proba(Z[:, 1:])[:, 1], 1e-6, 1.0 - 1e-6)
        return Prediction(mean=p, probs=p)


def _fit_rbb_residual_hunter(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    pred_tr: np.ndarray,
    X_va_scr: np.ndarray,
    y_va_scr: np.ndarray,
    pred_va_scr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    pred_te: np.ndarray,
    *,
    task_type: str,
    seed: int,
) -> Dict[str, float]:
    """Black-box residual hunter r_BB(X) -> (y - f(X)): quantifies how much structured signal
    remains unwhitened on strictly held-out `test_id`."""
    if task_type == "regression":
        r_tr = y_tr - pred_tr
        r_va = y_va_scr - pred_va_scr
        r_te = y_te - pred_te
        var_r_te = float(np.var(r_te))
        if var_r_te < 1e-12:
            return {"rbb_var_frac_remaining": 0.0, "rbb_r2_on_resid": 0.0}
        mdl, _ = _fit_torch_model(
            X_tr, r_tr, X_va_scr, r_va,
            task_type="regression", seed=seed + 701, epochs=55, hidden=(64, 32),
        )
        r_hat = _predict_torch(mdl, X_te, task_type="regression").mean
        mse_after = float(np.mean((r_te - r_hat) ** 2))
        mse_before = float(np.mean(r_te ** 2))
        r2_resid = max(0.0, 1.0 - mse_after / max(mse_before, 1e-12))
        var_y_te = max(float(np.var(y_te)), 1e-12)
        var_explained_of_y = max(0.0, (mse_before - mse_after) / var_y_te)
        return {
            "rbb_r2_on_resid": round(r2_resid, 5),
            "rbb_var_frac_remaining": round(var_explained_of_y, 5),
        }
    else:
        # Binary: train residual hunter on (y - p_hat), test AUROC gain of logit(p_hat) + alpha*r_hat
        p_tr = np.clip(pred_tr, 1e-5, 1.0 - 1e-5)
        p_va = np.clip(pred_va_scr, 1e-5, 1.0 - 1e-5)
        p_te = np.clip(pred_te, 1e-5, 1.0 - 1e-5)
        r_tr = y_tr - p_tr
        r_va = y_va_scr - p_va
        mdl, _ = _fit_torch_model(
            X_tr, r_tr, X_va_scr, r_va,
            task_type="regression", seed=seed + 701, epochs=55, hidden=(64, 32),
        )
        r_va_hat = _predict_torch(mdl, X_va_scr, task_type="regression").mean
        r_te_hat = _predict_torch(mdl, X_te, task_type="regression").mean
        base_auc = evaluate_predictor_f45(lambda _: Prediction(mean=p_te, probs=p_te), X_te, y_te, task="binary")["auroc"]
        logit_va = np.log(p_va / (1.0 - p_va))
        logit_te = np.log(p_te / (1.0 - p_te))
        best_alpha = 0.0
        best_va_auc = evaluate_predictor_f45(lambda _: Prediction(mean=p_va, probs=p_va), X_va_scr, y_va_scr, task="binary")["auroc"]
        for alpha in (0.5, 1.0, 2.0, 4.0):
            p_cand = 1.0 / (1.0 + np.exp(-np.clip(logit_va + alpha * r_va_hat, -20, 20)))
            a = evaluate_predictor_f45(lambda _: Prediction(mean=p_cand, probs=p_cand), X_va_scr, y_va_scr, task="binary")["auroc"]
            if a > best_va_auc + 1e-4:
                best_va_auc = a
                best_alpha = alpha
        p_comb = 1.0 / (1.0 + np.exp(-np.clip(logit_te + best_alpha * r_te_hat, -20, 20)))
        comb_auc = evaluate_predictor_f45(lambda _: Prediction(mean=p_comb, probs=p_comb), X_te, y_te, task="binary")["auroc"]
        return {
            "rbb_delta_auroc": round(max(0.0, comb_auc - base_auc), 5),
            "rbb_base_auroc": round(base_auc, 5),
        }


def _describe_san_rules(session: SANSession, top_k: int = 10) -> List[str]:
    if not session.active_features or len(session.weights_) == 0:
        return []
    pairs = []
    fnames = session.feature_names
    for spec, w in zip(session.active_features, session.weights_):
        names = [fnames[i] if i < len(fnames) else f"x{i}" for i in spec.indices]
        label = f"{spec.kind}({','.join(names)})"
        if spec.kind == "threshold":
            label += f"@{spec.params.get('threshold', 0.0):.2f}"
        pairs.append((abs(float(w)), f"{float(w):+.3f} * {label}"))
    pairs.sort(key=lambda t: t[0], reverse=True)
    return [s for _, s in pairs[:top_k]]


def _eval_arm(
    predict_fn: Callable[[np.ndarray], Prediction],
    task: DomainTask,
    X_id_s: np.ndarray,
    X_ood_s: np.ndarray,
    *,
    scaler: GroupAwareScaler,
    rbb_stats: Optional[Dict[str, float]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    id_res = evaluate_predictor_f45(
        predict_fn,
        X_id_s,
        task.y_test_id,
        rare_mask=task.rare_mask_id,
        cat_threshold=task.cat_threshold,
        task=task.task_type,
    )
    ood_res = evaluate_predictor_f45(
        predict_fn,
        X_ood_s,
        task.y_test_ood,
        cat_threshold=task.cat_threshold,
        task=task.task_type,
    )
    sym_stats: Dict[str, float] = {}
    if task.symmetry_probe is not None:
        raw_fn = lambda X_raw: predict_fn(scaler.transform(X_raw)).mean
        sym_stats = task.symmetry_probe(raw_fn, task.X_test_id)
    out: Dict[str, Any] = {
        "id": id_res,
        "ood": ood_res,
        "symmetry": sym_stats,
    }
    if rbb_stats:
        out["rbb"] = rbb_stats
    if extra:
        out.update(extra)
    return out


def _fit_additive_h0(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va_scr: np.ndarray, y_va_scr: np.ndarray, task_type: str
) -> Callable[[np.ndarray], Prediction]:
    if task_type == "binary":
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X_tr, (y_tr > 0.5).astype(int))
        def _pred_bin(X: np.ndarray) -> Prediction:
            p = np.clip(clf.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
            return Prediction(mean=p, probs=p)
        return _pred_bin
    else:
        reg = RidgeCV(alphas=np.logspace(-4, 3, 25))
        reg.fit(X_tr, y_tr)
        sig = max(float(np.std(y_va_scr - reg.predict(X_va_scr))), 1e-4)
        def _pred_reg(X: np.ndarray) -> Prediction:
            mu = reg.predict(X).astype(np.float64)
            return Prediction(mean=mu, uncertainty=UncertaintyEstimate(total_std=np.full_like(mu, sig)))
        return _pred_reg


def _run_single_seed(task: DomainTask, seed: int, *, san_max_rounds: int = 16) -> Dict[str, Any]:
    scaler = GroupAwareScaler(shared_groups=task.shared_scale_groups).fit(task.X_train)
    X_tr = scaler.transform(task.X_train)
    X_va = scaler.transform(task.X_val)
    X_id = scaler.transform(task.X_test_id)
    X_ood = scaler.transform(task.X_test_ood)

    # Create exact same val_screen / val_confirm split index as SANSession so ALL arms share it!
    probe_sess = SANSession(
        X_tr, task.y_train, X_va, task.y_val,
        val_confirm_frac=0.35, val_groups=task.val_groups,
        feature_names=task.feature_names, cat_threshold=task.cat_threshold, seed=seed,
    )
    scr_idx = probe_sess._val_screen_idx
    cnf_idx = probe_sess._val_confirm_idx
    X_scr, y_scr = X_va[scr_idx], task.y_val[scr_idx]
    X_cnf, y_cnf = X_va[cnf_idx], task.y_val[cnf_idx]

    arms: Dict[str, Any] = {}

    # --- Arm 1: H0_Additive_Ridge ---
    t0 = time.perf_counter()
    h0_fn = _fit_additive_h0(X_tr, task.y_train, X_scr, y_scr, task.task_type)
    t_h0 = time.perf_counter() - t0
    rbb_h0 = _fit_rbb_residual_hunter(
        X_tr, task.y_train, h0_fn(X_tr).mean,
        X_scr, y_scr, h0_fn(X_scr).mean,
        X_id, task.y_test_id, h0_fn(X_id).mean,
        task_type=task.task_type, seed=seed,
    )
    arms["H0_Additive_Ridge"] = _eval_arm(
        h0_fn, task, X_id, X_ood, scaler=scaler, rbb_stats=rbb_h0,
        extra={"train_seconds": round(t_h0, 4), "n_params": int(X_tr.shape[1] + 1)},
    )

    # --- Arm 2: f_BB_MLP (+ optional f_BB_CNN for 2D board grids) ---
    t0 = time.perf_counter()
    mlp_mdl, _ = _fit_torch_model(
        X_tr, task.y_train, X_scr, y_scr,
        task_type=task.task_type, seed=seed, epochs=80, hidden=(128, 64),
    )
    t_mlp = time.perf_counter() - t0
    mlp_fn = lambda X, m=mlp_mdl: _predict_torch(m, X, task_type=task.task_type)
    n_mlp_params = int(sum(p.numel() for p in mlp_mdl.parameters()))
    arms["f_BB_MLP"] = _eval_arm(
        mlp_fn, task, X_id, X_ood, scaler=scaler,
        extra={"train_seconds": round(t_mlp, 4), "n_params": n_mlp_params},
    )

    best_bb_fn = mlp_fn
    best_bb_name = "f_BB_MLP"
    if task.grid_shape is not None:
        t0 = time.perf_counter()
        cnn_mdl, _ = _fit_torch_model(
            X_tr, task.y_train, X_scr, y_scr,
            task_type=task.task_type, seed=seed + 31, grid_shape=task.grid_shape, epochs=70,
        )
        t_cnn = time.perf_counter() - t0
        cnn_fn = lambda X, m=cnn_mdl: _predict_torch(m, X, task_type=task.task_type)
        n_cnn_params = int(sum(p.numel() for p in cnn_mdl.parameters()))
        arms["f_BB_CNN"] = _eval_arm(
            cnn_fn, task, X_id, X_ood, scaler=scaler,
            extra={"train_seconds": round(t_cnn, 4), "n_params": n_cnn_params},
        )
        # Pick better black box on val_screen for Crystal+Fluid test
        m_scr = evaluate_predictor_f45(mlp_fn, X_scr, y_scr, task=task.task_type)
        c_scr = evaluate_predictor_f45(cnn_fn, X_scr, y_scr, task=task.task_type)
        key_cmp = "bce_bits" if task.task_type == "binary" else "rmse"
        if c_scr[key_cmp] < m_scr[key_cmp]:
            best_bb_fn = cnn_fn
            best_bb_name = "f_BB_CNN"

    # --- Arm 3: SAN_Default_ASA (out-of-the-box SANSession, blind prior=None) ---
    san_strategy = {
        "interaction_order": 2,
        "enable_hinge_pairs": True,
        "max_candidates": 48,
        "max_stall_rounds": 4,
        "pair_corr_floor": 0.05,
        "ridge_alpha": 1e-2,
    }
    # Native binary {0,1} support fixed in BUG-001: pass task.y_train / task.y_val directly!
    t0 = time.perf_counter()
    san_sess = SANSession(
        X_tr, task.y_train, X_va, task.y_val,
        prior=None,
        strategy=san_strategy,
        budget=SessionBudget(max_rounds=san_max_rounds, max_wall_seconds=35.0),
        kraft_alpha=0.05,
        val_confirm_frac=0.35,
        val_groups=task.val_groups,
        feature_names=task.feature_names,
        feature_units=task.feature_units,
        cat_threshold=task.cat_threshold,
        seed=seed,
    )
    san_sess.run()
    t_san = time.perf_counter() - t0
    san_fn = san_sess.predict

    rbb_san = _fit_rbb_residual_hunter(
        X_tr, task.y_train, san_fn(X_tr).mean,
        X_scr, y_scr, san_fn(X_scr).mean,
        X_id, task.y_test_id, san_fn(X_id).mean,
        task_type=task.task_type, seed=seed,
    )
    dl_san = san_sess.description_length()
    arms["SAN_Default_ASA"] = _eval_arm(
        san_fn, task, X_id, X_ood, scaler=scaler, rbb_stats=rbb_san,
        extra={
            "train_seconds": round(t_san, 4),
            "n_active_rules": len(san_sess.active_features),
            "n_params": len(san_sess.active_features) + 1,
            "total_dl_bits": round(float(dl_san.total_mdl_bits or 0.0), 2),
            "model_dl_bits": round(float(dl_san.model_bits or 0.0), 2),
            "rounds_run": san_sess.round_idx,
            "top_rules": _describe_san_rules(san_sess, top_k=10),
        },
    )

    # --- Arm 4: SAN_Visionary_ASA (SANSession + VisionaryAdviser + AdviceDeviationAdviser) ---
    t0 = time.perf_counter()
    vis_adv = AdviceDeviationAdviser(
        VisionaryAdviser(only_on_stall=True, n_proposals=4, seed=seed),
        deviation_mode="lazy_on_stall",
        seed=seed,
    )
    vis_sess = SANSession(
        X_tr, task.y_train, X_va, task.y_val,
        adviser=vis_adv,
        prior=None,
        strategy=san_strategy,
        budget=SessionBudget(max_rounds=san_max_rounds, max_wall_seconds=35.0),
        kraft_alpha=0.05,
        val_confirm_frac=0.35,
        val_groups=task.val_groups,
        feature_names=task.feature_names,
        feature_units=task.feature_units,
        cat_threshold=task.cat_threshold,
        seed=seed,
    )
    vis_sess.run()
    t_vis = time.perf_counter() - t0
    vis_fn = vis_sess.predict
    dl_vis = vis_sess.description_length()
    arms["SAN_Visionary_ASA"] = _eval_arm(
        vis_fn, task, X_id, X_ood, scaler=scaler,
        extra={
            "train_seconds": round(t_vis, 4),
            "n_active_rules": len(vis_sess.active_features),
            "n_params": len(vis_sess.active_features) + 1,
            "total_dl_bits": round(float(dl_vis.total_mdl_bits or 0.0), 2),
            "model_dl_bits": round(float(dl_vis.model_bits or 0.0), 2),
            "rounds_run": vis_sess.round_idx,
            "top_rules": _describe_san_rules(vis_sess, top_k=10),
        },
    )

    # --- Arm 5: HASA_Symmetry_Gate (Tier-2C symmetry-enforced SAN / BB, gated strictly on val_confirm) ---
    if task.symmetry_transform is not None:
        sym_fn_t = task.symmetry_transform

        def _symmetrize(base_fn: Callable[[np.ndarray], Prediction], X_scaled: np.ndarray) -> Prediction:
            # Invert scaling to apply exact raw-space domain symmetry, then rescale
            X_raw = X_scaled * scaler.scale_ + scaler.mean_
            X_sym_raw, sign = sym_fn_t(X_raw)
            X_sym_s = scaler.transform(X_sym_raw)
            p1 = base_fn(X_scaled)
            p2 = base_fn(X_sym_s)
            if task.task_type == "binary":
                if sign > 0:
                    pm = 0.5 * (p1.mean + p2.mean)
                else:
                    pm = 0.5 * (p1.mean + (1.0 - p2.mean))
                pm = np.clip(pm, 1e-6, 1.0 - 1e-6)
                return Prediction(mean=pm, probs=pm)
            else:
                mu = 0.5 * (p1.mean + sign * p2.mean)
                sig = None
                if p1.uncertainty is not None and p2.uncertainty is not None:
                    s1 = p1.uncertainty.resolved_std()
                    s2 = p2.uncertainty.resolved_std()
                    if s1 is not None and s2 is not None:
                        sig = UncertaintyEstimate(total_std=0.5 * (s1 + s2))
                return Prediction(mean=mu, uncertainty=sig)

        sym_san_fn = lambda X: _symmetrize(san_fn, X)
        # Gate on val_confirm: accept only if val_confirm loss does not degrade
        m_base_c = evaluate_predictor_f45(san_fn, X_cnf, y_cnf, task=task.task_type)
        m_sym_c = evaluate_predictor_f45(sym_san_fn, X_cnf, y_cnf, task=task.task_type)
        loss_key = "bce_bits" if task.task_type == "binary" else "nll_bits"
        accepted_sym = bool(m_sym_c[loss_key] <= m_base_c[loss_key] + 1e-4)
        chosen_fn = sym_san_fn if accepted_sym else san_fn
        arms["HASA_Symmetry_SAN"] = _eval_arm(
            chosen_fn, task, X_id, X_ood, scaler=scaler,
            extra={
                "symmetry_gate_accepted": accepted_sym,
                "confirm_loss_delta": round(float(m_sym_c[loss_key] - m_base_c[loss_key]), 5),
                "n_params": len(san_sess.active_features) + 1,
            },
        )

    # --- Arm 6: Crystal_Plus_Fluid (f_BB + SAN orthogonal blend & Law-of-Total-Variance sigma) ---
    p_bb_scr = best_bb_fn(X_scr)
    p_san_scr = san_fn(X_scr)
    p_bb_cnf = best_bb_fn(X_cnf)
    p_san_cnf = san_fn(X_cnf)
    if task.task_type == "binary":
        # Fit blend weight strictly on val_screen (1D grid over simplex)
        best_w = 1.0
        best_bce = float("inf")
        for w in np.linspace(0.0, 1.0, 21):
            pm = np.clip(w * p_bb_scr.mean + (1.0 - w) * p_san_scr.mean, 1e-6, 1.0 - 1e-6)
            b = float(-np.mean(y_scr * np.log2(pm) + (1.0 - y_scr) * np.log2(1.0 - pm)))
            if b < best_bce:
                best_bce = b
                best_w = float(w)
        # Gate on val_confirm vs pure best_bb
        pm_c = np.clip(best_w * p_bb_cnf.mean + (1.0 - best_w) * p_san_cnf.mean, 1e-6, 1.0 - 1e-6)
        b_blend_c = float(-np.mean(y_cnf * np.log2(pm_c) + (1.0 - y_cnf) * np.log2(1.0 - pm_c)))
        b_bb_c = float(-np.mean(y_cnf * np.log2(p_bb_cnf.mean) + (1.0 - y_cnf) * np.log2(1.0 - p_bb_cnf.mean)))
        w_use = best_w if b_blend_c <= b_bb_c else 1.0

        def _blend_bin(X: np.ndarray, w=w_use) -> Prediction:
            pb = best_bb_fn(X).mean
            ps = san_fn(X).mean
            pm = np.clip(w * pb + (1.0 - w) * ps, 1e-6, 1.0 - 1e-6)
            return Prediction(mean=pm, probs=pm)

        arms["Crystal_Plus_Fluid"] = _eval_arm(
            _blend_bin, task, X_id, X_ood, scaler=scaler,
            extra={
                "fluid_backbone": best_bb_name,
                "w_fluid": round(w_use, 3),
                "w_crystal_san": round(1.0 - w_use, 3),
                "confirm_accepted": bool(b_blend_c <= b_bb_c),
            },
        )
    else:
        best_w = 1.0
        best_mse = float("inf")
        for w in np.linspace(0.0, 1.0, 21):
            mu = w * p_bb_scr.mean + (1.0 - w) * p_san_scr.mean
            mse = float(np.mean((y_scr - mu) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_w = float(w)
        mu_c = best_w * p_bb_cnf.mean + (1.0 - best_w) * p_san_cnf.mean
        mse_blend_c = float(np.mean((y_cnf - mu_c) ** 2))
        mse_bb_c = float(np.mean((y_cnf - p_bb_cnf.mean) ** 2))
        w_use = best_w if mse_blend_c <= mse_bb_c + 1e-6 else 1.0
        weights_arr = np.array([w_use, 1.0 - w_use], dtype=np.float64)
        sigma_fn, c_cal = _law_of_total_variance_sigma(
            y_scr,
            [p_bb_scr.mean, p_san_scr.mean],
            [
                p_bb_scr.uncertainty.resolved_std() if p_bb_scr.uncertainty else None,
                p_san_scr.uncertainty.resolved_std() if p_san_scr.uncertainty else None,
            ],
            weights_arr,
            w_use * p_bb_scr.mean + (1.0 - w_use) * p_san_scr.mean,
            predictor_fns=[lambda X: best_bb_fn(X).mean, lambda X: san_fn(X).mean],
            sigma_fns=[
                lambda X: best_bb_fn(X).uncertainty.resolved_std() if best_bb_fn(X).uncertainty else None,
                lambda X: san_fn(X).uncertainty.resolved_std() if san_fn(X).uncertainty else None,
            ],
        )

        def _blend_reg(X: np.ndarray, w=w_use, sfn=sigma_fn) -> Prediction:
            mu = w * best_bb_fn(X).mean + (1.0 - w) * san_fn(X).mean
            sig = sfn(X) if sfn is not None else np.full_like(mu, 1.0)
            return Prediction(mean=mu, uncertainty=UncertaintyEstimate(total_std=sig))

        arms["Crystal_Plus_Fluid"] = _eval_arm(
            _blend_reg, task, X_id, X_ood, scaler=scaler,
            extra={
                "fluid_backbone": best_bb_name,
                "w_fluid": round(w_use, 3),
                "w_crystal_san": round(1.0 - w_use, 3),
                "ltv_c_cal": round(float(c_cal), 4),
                "confirm_accepted": bool(mse_blend_c <= mse_bb_c + 1e-6),
            },
        )

    # --- Arm 0: Null_Permuted_Control (verify 0 false discoveries under Kraft gate) ---
    rng_null = np.random.default_rng(seed + 9999)
    y_tr_null = rng_null.permutation(task.y_train)
    y_va_null = rng_null.permutation(task.y_val)
    null_sess = SANSession(
        X_tr, y_tr_null, X_va, y_va_null,
        prior=None,
        strategy=san_strategy,
        budget=SessionBudget(max_rounds=8, max_wall_seconds=15.0),
        kraft_alpha=0.05,
        val_confirm_frac=0.35,
        val_groups=task.val_groups,
        feature_names=task.feature_names,
        feature_units=task.feature_units,
        cat_threshold=task.cat_threshold,
        seed=seed + 99,
    )
    null_sess.run()
    arms["Null_Permuted_Control"] = {
        "n_false_discoveries": len(null_sess.active_features),
        "accepted_rules": _describe_san_rules(null_sess, top_k=5),
        "rounds_run": null_sess.round_idx,
    }

    return {"seed": seed, "arms": arms}


def _agg_nested(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate numeric metrics across seeds as mean +- std, keeping representative rules from seed 0."""
    arm_names = list(seed_runs[0]["arms"].keys())
    summary: Dict[str, Any] = {}
    for arm in arm_names:
        arm_list = [r["arms"][arm] for r in seed_runs if arm in r["arms"]]
        if arm == "Null_Permuted_Control":
            fd = [int(a["n_false_discoveries"]) for a in arm_list]
            summary[arm] = {
                "false_discoveries_per_seed": fd,
                "mean_false_discoveries": round(float(np.mean(fd)), 4),
                "total_false_discoveries": int(sum(fd)),
            }
            continue
        agg_arm: Dict[str, Any] = {}
        for section in ("id", "ood", "symmetry", "rbb"):
            if section in arm_list[0] and isinstance(arm_list[0][section], dict):
                sec_out: Dict[str, Any] = {}
                for k, v in arm_list[0][section].items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        vals = [float(a[section][k]) for a in arm_list if k in a.get(section, {}) and a[section][k] is not None]
                        if vals:
                            sec_out[k] = round(float(np.mean(vals)), 5)
                            sec_out[f"{k}_std"] = round(float(np.std(vals)), 5)
                agg_arm[section] = sec_out
        for k, v in arm_list[0].items():
            if k in ("id", "ood", "symmetry", "rbb"):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals = [float(a[k]) for a in arm_list if k in a]
                agg_arm[k] = round(float(np.mean(vals)), 4)
            else:
                agg_arm[k] = v
        summary[arm] = agg_arm
    return summary


def run_task_benchmark(
    task: DomainTask,
    *,
    seeds: Sequence[int] = (42, 137, 2026),
    san_max_rounds: int = 16,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    seed_runs = [_run_single_seed(task, int(s), san_max_rounds=san_max_rounds) for s in seeds]
    wall = time.perf_counter() - t0
    return {
        "domain": task.domain,
        "task_id": task.task_id,
        "title": task.title,
        "task_type": task.task_type,
        "data_source": task.data_source,
        "n_train": int(len(task.y_train)),
        "n_val": int(len(task.y_val)),
        "n_test_id": int(len(task.y_test_id)),
        "n_test_ood": int(len(task.y_test_ood)),
        "n_features": int(task.X_train.shape[1]),
        "feature_names": list(task.feature_names),
        "rare_label": task.rare_label,
        "rare_count_id": int(np.sum(task.rare_mask_id)),
        "cat_threshold": float(task.cat_threshold),
        "seeds": [int(s) for s in seeds],
        "wall_seconds": round(wall, 3),
        "metadata": task.metadata,
        "summary": _agg_nested(seed_runs),
        "per_seed": seed_runs,
    }
