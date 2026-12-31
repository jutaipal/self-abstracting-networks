"""Matched-Budget Neural Architectures, Baselines & Evaluation Metrics for FHS Falsification.

Provides:
  - 4 genuinely heterogeneous PyTorch architectures (`MLPNet`, `ResNetTab`, `BottleneckNet`,
    `TanhWideNet`) with differing widths, depths, activations, and skip-connection topologies,
    each exposing `.hidden_features(X)` for Split-Probe CCA & single-model influence splits.
  - Exact FLOPs, parameter counts, and structural MDL bit accounting for every baseline arm:
      * Single_MLP, Single_MLP_Reg, Pruned_MLP, Ensemble_Disjoint, Ensemble_FullData,
        Distilled_MLP, SingleModel_FHS, FHS_Spectral, FHS_Graph_Crystal, FHS_Graph_BiDir.
  - Full F45 multi-metric evaluation vector (ID RMSE, ID R^2, OOD RMSE, Rare RMSE,
    Catastrophic Error %, q99, proper Gaussian NLL bits, 95% coverage, mechanism recovery
    precision/recall/F1, active params, FLOPs/sample, structural MDL bits).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import torch
import torch.nn as nn


class MLPNet(nn.Module):
    """2-layer ReLU/GELU MLP."""

    def __init__(self, d_in: int, hidden: int = 64, act: str = "gelu", dropout: float = 0.0):
        super().__init__()
        self.d_in = d_in
        self.hidden = hidden
        self.fc1 = nn.Linear(d_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.act_name = act
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_name == "relu":
            return torch.relu(x)
        if self.act_name == "tanh":
            return torch.tanh(x)
        if self.act_name == "silu":
            return torch.nn.functional.silu(x)
        return torch.nn.functional.gelu(x)

    def hidden_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self._act(self.fc1(x)))
        h = self.drop(self._act(self.fc2(h)))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.hidden_features(x)).squeeze(-1)

    def flops_per_sample(self) -> int:
        return 2 * self.d_in * self.hidden + 2 * self.hidden * self.hidden + 2 * self.hidden + 2 * self.hidden


class ResNetTab(nn.Module):
    """4-layer GELU ResNet with skip connections (different depth & topology!)."""

    def __init__(self, d_in: int, hidden: int = 32):
        super().__init__()
        self.d_in = d_in
        self.hidden = hidden
        self.inp = nn.Linear(d_in, hidden)
        self.b1 = nn.Linear(hidden, hidden)
        self.b2 = nn.Linear(hidden, hidden)
        self.b3 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def hidden_features(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.inp(x))
        h = h + 0.5 * torch.nn.functional.gelu(self.b1(h))
        h = h + 0.5 * torch.nn.functional.gelu(self.b2(h))
        h = h + 0.5 * torch.nn.functional.gelu(self.b3(h))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.hidden_features(x)).squeeze(-1)

    def flops_per_sample(self) -> int:
        return 2 * self.d_in * self.hidden + 3 * (2 * self.hidden * self.hidden + 2 * self.hidden) + 2 * self.hidden


class BottleneckNet(nn.Module):
    """3-layer SiLU bottleneck MLP (widths 48 -> 16 -> 48)."""

    def __init__(self, d_in: int, wide: int = 48, narrow: int = 16):
        super().__init__()
        self.d_in = d_in
        self.wide = wide
        self.narrow = narrow
        self.fc1 = nn.Linear(d_in, wide)
        self.fc2 = nn.Linear(wide, narrow)
        self.fc3 = nn.Linear(narrow, wide)
        self.out = nn.Linear(wide, 1)

    def hidden_features(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.fc1(x))
        h = torch.nn.functional.silu(self.fc2(h))
        h = torch.nn.functional.silu(self.fc3(h))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.hidden_features(x)).squeeze(-1)

    def flops_per_sample(self) -> int:
        return 2 * self.d_in * self.wide + 4 * self.wide * self.narrow + 2 * self.wide + (2 * self.wide + self.narrow)


class TanhWideNet(nn.Module):
    """1-hidden-layer wide Tanh network (width 96)."""

    def __init__(self, d_in: int, hidden: int = 96):
        super().__init__()
        self.d_in = d_in
        self.hidden = hidden
        self.fc1 = nn.Linear(d_in, hidden)
        self.out = nn.Linear(hidden, 1)

    def hidden_features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc1(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.hidden_features(x)).squeeze(-1)

    def flops_per_sample(self) -> int:
        return 2 * self.d_in * self.hidden + 4 * self.hidden


def build_heterogeneous_arch(arch_idx: int, d_in: int) -> nn.Module:
    idx = arch_idx % 4
    if idx == 0:
        return MLPNet(d_in, hidden=64, act="relu")
    if idx == 1:
        return ResNetTab(d_in, hidden=32)
    if idx == 2:
        return BottleneckNet(d_in, wide=48, narrow=16)
    return TanhWideNet(d_in, hidden=96)


def train_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    epochs: int = 180,
    lr: float = 6e-3,
    weight_decay: float = 1e-3,
    seed: int = 0,
) -> nn.Module:
    """Fast deterministic CPU training with optional validation early-stopping."""
    torch.manual_seed(seed)
    xt = torch.as_tensor(X_train, dtype=torch.float32)
    yt = torch.as_tensor(y_train, dtype=torch.float32)
    has_val = X_val is not None and y_val is not None and len(X_val) > 0
    if has_val:
        xv = torch.as_tensor(X_val, dtype=torch.float32)
        yv = torch.as_tensor(y_val, dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val = float("inf")
    best_state = None

    for ep in range(int(epochs)):
        model.train()
        opt.zero_grad()
        pred = model(xt)
        loss = torch.mean((pred - yt) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        if has_val and ((ep + 1) % 6 == 0 or ep == epochs - 1):
            model.eval()
            with torch.no_grad():
                vloss = float(torch.mean((model(xv) - yv) ** 2).item())
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def prune_and_finetune(
    parent_model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    prune_fraction: float = 0.80,
    finetune_epochs: int = 60,
    seed: int = 0,
) -> Tuple[nn.Module, int]:
    """Unstructured magnitude pruning (80% weights zeroed) + fine-tuning baseline."""
    import copy

    model = copy.deepcopy(parent_model)
    weights = []
    for name, p in model.named_parameters():
        if "weight" in name:
            weights.append(p.detach().abs().ravel())
    all_w = torch.cat(weights)
    thresh = float(torch.quantile(all_w, prune_fraction).item())

    masks = {}
    nnz_total = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "weight" in name:
                m = (p.abs() >= thresh).to(p.dtype)
                p.mul_(m)
                masks[name] = m
                nnz_total += int(m.sum().item())
            else:
                nnz_total += p.numel()

    torch.manual_seed(seed)
    xt = torch.as_tensor(X_train, dtype=torch.float32)
    yt = torch.as_tensor(y_train, dtype=torch.float32)
    xv = torch.as_tensor(X_val, dtype=torch.float32)
    yv = torch.as_tensor(y_val, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    best_v = float("inf")
    best_st = None
    for ep in range(finetune_epochs):
        model.train()
        opt.zero_grad()
        loss = torch.mean((model(xt) - yt) ** 2)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in masks:
                    p.mul_(masks[name])
        if (ep + 1) % 5 == 0 or ep == finetune_epochs - 1:
            model.eval()
            with torch.no_grad():
                vl = float(torch.mean((model(xv) - yv) ** 2).item())
            if vl < best_v:
                best_v = vl
                best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    return model, nnz_total


def predict_torch(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(X, dtype=torch.float32)).detach().cpu().numpy().astype(np.float64).ravel()


def hidden_torch(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model.hidden_features(torch.as_tensor(X, dtype=torch.float32)).detach().cpu().numpy().astype(np.float64)


def count_torch_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def infer_neural_active_vars(model: Any, X_probe: np.ndarray, rel_thresh: float = 0.25) -> Set[int]:
    """Input-gradient attribution proxy for neural baselines' mechanism recovery."""
    from san.fhs.operators import compute_model_gradients

    J = compute_model_gradients(model, X_probe[:128])
    imp = np.sqrt(np.mean(J ** 2, axis=0))
    mx = float(np.max(imp))
    if mx < 0.08:
        return set()
    return {int(j) for j in range(len(imp)) if imp[j] >= rel_thresh * mx and imp[j] > 0.08}


def evaluate_f45_arm(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_cf: np.ndarray,
    y_cf: np.ndarray,
    X_id: np.ndarray,
    y_id_true: np.ndarray,
    y_id_obs: np.ndarray,
    X_ood: np.ndarray,
    y_ood_true: np.ndarray,
    rare_mask_id: Optional[np.ndarray],
    rare_mask_ood: Optional[np.ndarray],
    true_active_vars: Set[int],
    detected_vars: Set[int],
    cat_threshold: float,
    n_params: int,
    flops: int,
    mdl_bits: float,
    wall_s: float,
) -> Dict[str, Any]:
    """Compute full F45 multi-metric vector on untouched ID & OOD test sets."""
    p_cf = np.asarray(predict_fn(X_cf), dtype=np.float64).ravel()
    p_id = np.asarray(predict_fn(X_id), dtype=np.float64).ravel()
    p_ood = np.asarray(predict_fn(X_ood), dtype=np.float64).ravel()

    # Calibrate predictive sigma strictly on confirmation split (zero test peeking!)
    sigma_hat = max(float(np.sqrt(np.mean((y_cf - p_cf) ** 2))), 1e-4)

    err_id = p_id - y_id_true
    err_ood = p_ood - y_ood_true
    rmse_id = float(np.sqrt(np.mean(err_id ** 2)))
    rmse_ood = float(np.sqrt(np.mean(err_ood ** 2)))

    var_true = float(np.var(y_id_true))
    r2_id = float(1.0 - np.mean(err_id ** 2) / var_true) if var_true > 1e-9 else float(-np.mean(err_id ** 2))

    # Proper Gaussian NLL in bits per sample against noisy ID observations & 95% empirical coverage
    nll_per_sample = float(0.5 * math.log2(2.0 * math.pi * (sigma_hat ** 2)) + 0.5 * float(np.mean(((y_id_obs - p_id) / sigma_hat) ** 2)) / math.log(2.0))
    cov_95 = float(np.mean(np.abs(y_id_obs - p_id) <= 1.96 * sigma_hat))

    cat_id = float(np.mean(np.abs(err_id) > cat_threshold))
    cat_ood = float(np.mean(np.abs(err_ood) > cat_threshold))
    q99_id = float(np.quantile(np.abs(err_id), 0.99))
    q99_ood = float(np.quantile(np.abs(err_ood), 0.99))

    rare_rmse_id = float(np.sqrt(np.mean(err_id[rare_mask_id] ** 2))) if (rare_mask_id is not None and np.any(rare_mask_id)) else float("nan")
    rare_rmse_ood = float(np.sqrt(np.mean(err_ood[rare_mask_ood] ** 2))) if (rare_mask_ood is not None and np.any(rare_mask_ood)) else float("nan")

    # Mechanism recovery (exact active-variable Precision, Recall, F1, False Discoveries)
    tp = len(true_active_vars & detected_vars)
    fp = len(detected_vars - true_active_vars)
    fn = len(true_active_vars - detected_vars)
    if len(true_active_vars) == 0:
        prec = 1.0 if fp == 0 else 0.0
        rec = 1.0
        f1 = 1.0 if fp == 0 else 0.0
    else:
        prec = tp / max(tp + fp, 1)
        rec = tp / len(true_active_vars)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12) if (prec + rec) > 0 else 0.0

    return {
        "rmse_id": round(rmse_id, 5),
        "r2_id": round(r2_id, 5),
        "rmse_ood": round(rmse_ood, 5),
        "rare_rmse_id": None if math.isnan(rare_rmse_id) else round(rare_rmse_id, 5),
        "rare_rmse_ood": None if math.isnan(rare_rmse_ood) else round(rare_rmse_ood, 5),
        "cat_err_id": round(cat_id, 4),
        "cat_err_ood": round(cat_ood, 4),
        "q99_id": round(q99_id, 4),
        "q99_ood": round(q99_ood, 4),
        "nll_bits_per_sample": round(nll_per_sample, 4),
        "cov_95": round(cov_95, 4),
        "mech_prec": round(prec, 4),
        "mech_rec": round(rec, 4),
        "mech_f1": round(f1, 4),
        "mech_fp": int(fp),
        "n_params": int(n_params),
        "flops": int(flops),
        "mdl_bits": round(float(mdl_bits), 2),
        "wall_s": round(float(wall_s), 3),
    }
