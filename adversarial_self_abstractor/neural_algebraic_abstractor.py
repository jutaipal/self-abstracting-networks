"""Domain-Agnostic Neural-to-Algebraic Self-Abstractor (Gradient/Epistasis + Wake-Sleep MDL).

Public-safe, general-purpose module for `adversarial_self_abstractor`.
Contains ZERO domain-specific motif libraries, ZERO hardcoded PWM/ADM/dimer/biology
primitives, and ZERO unpublished data.

Core mathematical principle
---------------------------
Given any 1D spatial/sequence tensor X [N, A, L] (alphabet size A, length L, optional
group involution symmetry sigma), target Y [N, B], and a trained black-box neural
network f_AI(X) -> [N, B], this module autonomously synthesizes a compact library of
typed algebraic operators from four universal combinators:

  1. `Order1Factor(W1, beta, mu, mode, pool_radius)`:
     Shift-equivariant additive local contraction over window w, aggregated over a
     spatial neighborhood by either linear mean (`mode="linear_avg"`) or grand-canonical
     partition function (`mode="boltzmann"`, log(1 + mean exp(beta * (s - mu)))).
     - When w=1, linear_avg: discovers macroscopic composition fields.
     - When w>1, boltzmann: spontaneously discovers continuous position-weight templates
       (equivalent to PWMs in sequence domains) with zero k-mer enumeration.

  2. `Order2Factor(W1, W2, lag, active_pairs, beta, mu, mode, pool_radius)`:
     Upgrades an Order1Factor with a double-centered (strictly Order-1-orthogonal)
     pairwise contraction tensor W2[a, b, j] coupling position j and position j + lag.
     - Triggered autonomously by probing exact 2nd-order discrete epistasis inside f_AI
       across lags lag in {1, 2, ...}.
     - When lag=1 on sequence data, spontaneously discovers 1st-order Markov / adjacent
       dinucleotide models (ADMs) strictly when pairwise epistasis beats the MDL bit cost.

  3. `PairwiseComposition(idx_a, idx_b, bin_offset)`:
     Composes any two previously minted library operators A_a, A_b via local product
     (offset=0) or symmetric shifted cross-product (offset>0), discovering cooperative
     pairs, dimers, or periodic self-interactions.

  4. `Wake-Sleep Two-Part MDL Loop`:
     Minimizes explicit two-part validation code length
       MDL_val(M) = L(D | M) + L(M)
     alternating Wake (1st-order gradient patch clustering + 2nd-order epistasis lag
     probing + pairwise composition on signed AI-Advantage Residuals Delta_AI_win) with
     Sleep (flank trimming, sparse pair pruning, redundancy elimination, and correlated
     operator merging).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import math
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact Algebraic Involution Helpers & Tensor Primitives
# =============================================================================
def apply_involution_x(x: torch.Tensor, involution: Optional[Sequence[int]]) -> torch.Tensor:
    """Apply group involution (alphabet permutation + spatial reversal) to X [B, A, L]."""
    if involution is None:
        return x
    idx = torch.as_tensor(involution, dtype=torch.long, device=x.device)
    return x.index_select(1, idx).flip(dims=[-1])


def apply_involution_w1(w1: torch.Tensor, involution: Optional[Sequence[int]]) -> torch.Tensor:
    """Apply group involution to Order-1 weight tensor W1 [A, w]."""
    if involution is None:
        return w1
    idx = torch.as_tensor(involution, dtype=torch.long, device=w1.device)
    return w1.index_select(0, idx).flip(dims=[-1])


def apply_involution_w2(w2: torch.Tensor, involution: Optional[Sequence[int]]) -> torch.Tensor:
    """Apply group involution to Order-2 pairwise tensor W2 [A, A, w - lag].

    Under reversal + alphabet involution sigma:
      position (j, j + lag) with letters (a, b) maps to
      position (w - 1 - lag - j, w - 1 - j) with letters (sigma(b), sigma(a)).
    """
    if involution is None:
        return w2
    idx = torch.as_tensor(involution, dtype=torch.long, device=w2.device)
    return w2.permute(1, 0, 2).index_select(0, idx).index_select(1, idx).flip(dims=[-1])


def center_w1(w1: torch.Tensor) -> torch.Tensor:
    """Zero-sum gauge per column for Order-1 weight tensor [A, w]."""
    return w1 - w1.mean(dim=0, keepdim=True)


def double_center_w2(w2: torch.Tensor) -> torch.Tensor:
    """Double-centered gauge for Order-2 tensor [A, A, P]: strictly orthogonal to Order-1."""
    out = w2 - w2.mean(dim=0, keepdim=True)
    out = out - out.mean(dim=1, keepdim=True)
    return out


def make_pair_features(x: torch.Tensor, lag: int) -> torch.Tensor:
    """Construct shifted Kronecker pair tensor X^(2)_lag [B, A*A, L - lag]."""
    b, a, l = x.shape
    x_l = x[:, :, : l - lag]   # [B, A, L-lag]
    x_r = x[:, :, lag:]        # [B, A, L-lag]
    # [B, A, 1, L-lag] * [B, 1, A, L-lag] -> [B, A*A, L-lag]
    return (x_l.unsqueeze(2) * x_r.unsqueeze(1)).reshape(b, a * a, l - lag)


def pool_to_bins(
    field_bp: torch.Tensor,
    n_bins: int,
    mode: str,
    pool_radius_bins: int,
) -> torch.Tensor:
    """Pool bp-level spatial energy/occupancy field [B, L_eff] -> [B, n_bins].

    - `mode="boltzmann"`: input is exp(beta * (s - mu)) >= 0; computes exact
      grand-canonical log-partition function log(1 + mean_{i in R(b)} exp(...)).
    - `mode="linear_avg"`: computes spatial mean over window R(b).
    """
    bsz, l_eff = field_bp.shape
    # Resample / average onto exact n_bins first (preserving exact averages!)
    if n_bins == 1:
        bin_vals = field_bp.mean(dim=1, keepdim=True)
    else:
        bin_vals = F.adaptive_avg_pool1d(field_bp.unsqueeze(1), n_bins).squeeze(1)

    if pool_radius_bins > 0 and n_bins > 1:
        k = 2 * pool_radius_bins + 1
        padded = F.pad(bin_vals.unsqueeze(1), (pool_radius_bins, pool_radius_bins), mode="replicate")
        bin_vals = F.avg_pool1d(padded, kernel_size=k, stride=1).squeeze(1)

    if mode == "boltzmann":
        return torch.log1p(torch.clamp(bin_vals, min=0.0))
    return bin_vals


# =============================================================================
# 2. Universal Typed Algebraic Operators
# =============================================================================
@dataclass
class Order1Factor:
    """Shift-equivariant additive local factor + partition-function / linear pooling."""
    op_id: str
    w1: np.ndarray                 # [A, w], zero-mean per column
    beta: float = 2.0
    mu: float = 1.5
    mode: str = "boltzmann"        # "boltzmann" or "linear_avg"
    pool_radius_bins: int = 0
    origin: str = "grad_cluster"
    upgraded_to_order2: bool = False

    @property
    def alphabet_size(self) -> int:
        return int(self.w1.shape[0])

    @property
    def width(self) -> int:
        return int(self.w1.shape[1])

    def effective_params(self) -> int:
        a, w = self.w1.shape
        extra = 3 if self.mode == "boltzmann" else 1
        return (a - 1) * w + extra

    def struct_bits(self) -> float:
        # Operator type (2 bits) + mode (1 bit) + width (~4 bits) + radius (~3 bits)
        return 10.0

    def evaluate(
        self,
        x: torch.Tensor,
        n_bins: int,
        involution: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        w1_t = center_w1(torch.as_tensor(self.w1, dtype=x.dtype, device=x.device))
        return eval_order1_tensor(
            x, w1_t, self.beta, self.mu, n_bins, self.mode, self.pool_radius_bins, involution
        )


@dataclass
class Order2Factor:
    """Order-1 + orthogonal Order-2 pairwise contraction at spatial lag >= 1."""
    op_id: str
    w1: np.ndarray                 # [A, w], zero-mean per column
    w2: np.ndarray                 # [A, A, w - lag], double-centered, masked to active_pairs
    lag: int = 1
    active_pairs: tuple[int, ...] = ()
    beta: float = 2.0
    mu: float = 1.5
    mode: str = "boltzmann"
    pool_radius_bins: int = 0
    origin: str = "epistasis_upgrade"
    epistasis_spectrum: dict[int, float] = field(default_factory=dict)

    @property
    def alphabet_size(self) -> int:
        return int(self.w1.shape[0])

    @property
    def width(self) -> int:
        return int(self.w1.shape[1])

    def effective_params(self) -> int:
        a, w = self.w1.shape
        n_act = len(self.active_pairs) if self.active_pairs else int(self.w2.shape[2])
        extra = 3 if self.mode == "boltzmann" else 1
        return (a - 1) * w + ((a - 1) ** 2) * n_act + extra

    def struct_bits(self) -> float:
        max_p = max(1, self.width - self.lag)
        n_act = max(1, len(self.active_pairs))
        # Operator type + lag + sparse pair index encoding
        return 12.0 + math.log2(max(2, self.lag + 1)) + n_act * math.log2(max(2, max_p))

    def evaluate(
        self,
        x: torch.Tensor,
        n_bins: int,
        involution: Optional[Sequence[int]] = None,
        x_pair_cache: Optional[dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        w1_t = center_w1(torch.as_tensor(self.w1, dtype=x.dtype, device=x.device))
        w2_t = double_center_w2(torch.as_tensor(self.w2, dtype=x.dtype, device=x.device))
        mask = torch.zeros(w2_t.shape[2], dtype=x.dtype, device=x.device)
        if self.active_pairs:
            mask[list(self.active_pairs)] = 1.0
        else:
            mask[:] = 1.0
        w2_t = w2_t * mask.view(1, 1, -1)
        return eval_order2_tensor(
            x, w1_t, w2_t, self.lag, self.beta, self.mu, n_bins, self.mode,
            self.pool_radius_bins, involution, x_pair_cache=x_pair_cache
        )


@dataclass
class PairwiseComposition:
    """Composes two previously discovered abstractions with optional spatial bin offset."""
    op_id: str
    parent_a: str
    parent_b: str
    bin_offset: int = 0
    origin: str = "composition"

    def effective_params(self) -> int:
        return 1

    def struct_bits(self, lib_size: int = 8) -> float:
        return 6.0 + 2.0 * math.log2(max(2, lib_size)) + math.log2(max(2, self.bin_offset + 2))


def eval_order1_tensor(
    x: torch.Tensor,
    w1: torch.Tensor,
    beta: torch.Tensor | float,
    mu: torch.Tensor | float,
    n_bins: int,
    mode: str,
    pool_radius_bins: int,
    involution: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Differentiable forward evaluation of an Order1Factor."""
    w1_c = center_w1(w1)
    s_fwd = F.conv1d(x, w1_c.unsqueeze(0)).squeeze(1)  # [B, L - w + 1]
    if involution is not None:
        w1_inv = apply_involution_w1(w1_c, involution)
        s_rev = F.conv1d(x, w1_inv.unsqueeze(0)).squeeze(1)
        if mode == "boltzmann":
            # Grand-canonical partition sum over both orientations
            e_fwd = torch.exp(torch.clamp(beta * (s_fwd - mu), -20.0, 14.0))
            e_rev = torch.exp(torch.clamp(beta * (s_rev - mu), -20.0, 14.0))
            field = 0.5 * (e_fwd + e_rev)
        else:
            field = 0.5 * (s_fwd + s_rev)
    else:
        if mode == "boltzmann":
            field = torch.exp(torch.clamp(beta * (s_fwd - mu), -20.0, 14.0))
        else:
            field = s_fwd
    return pool_to_bins(field, n_bins=n_bins, mode=mode, pool_radius_bins=pool_radius_bins)


def eval_order2_tensor(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    lag: int,
    beta: torch.Tensor | float,
    mu: torch.Tensor | float,
    n_bins: int,
    mode: str,
    pool_radius_bins: int,
    involution: Optional[Sequence[int]] = None,
    x_pair_cache: Optional[dict[int, torch.Tensor]] = None,
) -> torch.Tensor:
    """Differentiable forward evaluation of an Order2Factor."""
    a, w = w1.shape
    p = w - lag
    w1_c = center_w1(w1)
    w2_c = double_center_w2(w2)

    if x_pair_cache is not None and lag in x_pair_cache:
        x2 = x_pair_cache[lag]
    else:
        x2 = make_pair_features(x, lag)
        if x_pair_cache is not None:
            x_pair_cache[lag] = x2

    s1_fwd = F.conv1d(x, w1_c.unsqueeze(0)).squeeze(1)                          # [B, L - w + 1]
    s2_fwd = F.conv1d(x2, w2_c.reshape(1, a * a, p)).squeeze(1)                 # [B, L - w + 1]
    s_fwd = s1_fwd + s2_fwd

    if involution is not None:
        w1_inv = apply_involution_w1(w1_c, involution)
        w2_inv = apply_involution_w2(w2_c, involution)
        s1_rev = F.conv1d(x, w1_inv.unsqueeze(0)).squeeze(1)
        s2_rev = F.conv1d(x2, w2_inv.reshape(1, a * a, p)).squeeze(1)
        s_rev = s1_rev + s2_rev
        if mode == "boltzmann":
            e_fwd = torch.exp(torch.clamp(beta * (s_fwd - mu), -20.0, 14.0))
            e_rev = torch.exp(torch.clamp(beta * (s_rev - mu), -20.0, 14.0))
            field = 0.5 * (e_fwd + e_rev)
        else:
            field = 0.5 * (s_fwd + s_rev)
    else:
        if mode == "boltzmann":
            field = torch.exp(torch.clamp(beta * (s_fwd - mu), -20.0, 14.0))
        else:
            field = s_fwd
    return pool_to_bins(field, n_bins=n_bins, mode=mode, pool_radius_bins=pool_radius_bins)


def eval_composition(phi_a: torch.Tensor, phi_b: torch.Tensor, bin_offset: int) -> torch.Tensor:
    """Evaluate PairwiseComposition on standardized non-negative/centered bin profiles [N, B]."""
    if bin_offset == 0 or phi_a.shape[1] == 1:
        return phi_a * phi_b
    b_len = phi_a.shape[1]
    pad_b = F.pad(phi_b.unsqueeze(1), (bin_offset, bin_offset), mode="replicate").squeeze(1)
    left = pad_b[:, :b_len]
    right = pad_b[:, 2 * bin_offset : 2 * bin_offset + b_len]
    return 0.5 * phi_a * (left + right)


# =============================================================================
# 3. Signed AI-Advantage Residual & Two-Part MDL Scoring
# =============================================================================
def compute_ai_advantage_residual(
    y_true: np.ndarray,
    y_g: np.ndarray,
    y_ai: np.ndarray,
) -> np.ndarray:
    """Signed residual where f_AI is strictly closer to Y than G is."""
    err_g = np.abs(y_true - y_g)
    err_ai = np.abs(y_true - y_ai)
    adv = np.maximum(0.0, err_g - err_ai)
    return (np.sign(y_true - y_g) * adv).astype(np.float32)


def two_part_mdl_bits(
    mse_val: float,
    n_val: int,
    n_train: int,
    operators: Sequence[Order1Factor | Order2Factor | PairwiseComposition],
    mdl_lambda: float = 1.0,
) -> dict[str, float]:
    """Compute sample-size-consistent two-part cross-validated MDL in bits:
      MDL(M) = N_train * [0.5 * log2(2 * pi * e * MSE_val)] + mdl_lambda * L(M)
    i.e., exact bits/sample out-of-sample data codelength + model codelength amortized over
    the N_train samples used to fit the parameters (avoiding artificial N_train/N_val penalty
    inflation when the held-out validation split is smaller than train).
    """
    var = max(float(mse_val), 1e-12)
    n_eff = float(max(n_train, n_val))
    l_data = 0.5 * n_eff * math.log2(2.0 * math.pi * math.e * var)
    bits_per_param = 0.5 * math.log2(max(2.0, float(n_train)))
    n_ops = len(operators)
    l_model = bits_per_param  # intercept parameter
    tot_params = 1
    for op in operators:
        p = op.effective_params()
        tot_params += p
        if isinstance(op, PairwiseComposition):
            sb = op.struct_bits(lib_size=max(2, n_ops))
        else:
            sb = op.struct_bits()
        l_model += p * bits_per_param + sb
    total = l_data + mdl_lambda * l_model
    return {
        "mdl_total_bits": float(total),
        "l_data_bits": float(l_data),
        "l_model_bits": float(l_model),
        "effective_params": int(tot_params),
    }


def fit_head_and_predict(
    Phi_tr: np.ndarray,
    y_tr: np.ndarray,
    Phi_va: np.ndarray,
    Phi_te: Optional[np.ndarray] = None,
    link: str = "linear",
    l2: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, float]:
    """Fit head (linear ridge or logistic/sigmoid Newton-LBFGS) on flattened [M, K] features."""
    n_tr = y_tr.shape[0]
    if Phi_tr.shape[1] == 0:
        mu = float(np.mean(y_tr))
        p_tr = np.full_like(y_tr, mu, dtype=np.float32)
        p_va = np.full(Phi_va.shape[0], mu, dtype=np.float32)
        p_te = np.full(Phi_te.shape[0], mu, dtype=np.float32) if Phi_te is not None else None
        return p_tr, p_va, p_te, np.zeros(0, dtype=np.float32), mu

    # Standardize columns using train stats only
    mean = Phi_tr.mean(axis=0, keepdims=True)
    std = np.maximum(Phi_tr.std(axis=0, keepdims=True), 1e-6)
    Z_tr = (Phi_tr - mean) / std
    Z_va = (Phi_va - mean) / std
    Z_te = (Phi_te - mean) / std if Phi_te is not None else None

    k = Z_tr.shape[1]
    if link == "linear":
        A_mat = np.concatenate([Z_tr, np.ones((n_tr, 1), dtype=np.float64)], axis=1)
        reg = np.eye(k + 1, dtype=np.float64) * l2
        reg[-1, -1] = 0.0
        w_full = np.linalg.solve(A_mat.T @ A_mat + reg, A_mat.T @ y_tr.astype(np.float64))
        w_std = w_full[:k].astype(np.float32)
        b0 = float(w_full[k])
        p_tr = (Z_tr @ w_std + b0).astype(np.float32)
        p_va = (Z_va @ w_std + b0).astype(np.float32)
        p_te = (Z_te @ w_std + b0).astype(np.float32) if Z_te is not None else None
        return p_tr, p_va, p_te, w_std, b0

    # Bounded sigmoid link: minimize MSE(sigmoid(Z @ w + b0), y) via damped Gauss-Newton
    z_t = torch.from_numpy(Z_tr.astype(np.float32))
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    y_mean = float(np.clip(np.mean(y_tr), 1e-3, 1.0 - 1e-3))
    w_t = nn.Parameter(torch.zeros(k, dtype=torch.float32))
    b_t = nn.Parameter(torch.tensor(math.log(y_mean / (1.0 - y_mean)), dtype=torch.float32))
    opt = torch.optim.LBFGS([w_t, b_t], lr=0.8, max_iter=35, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        pred = torch.sigmoid(z_t @ w_t + b_t)
        loss = F.mse_loss(pred, y_t) + (l2 / max(1, n_tr)) * (w_t @ w_t)
        loss.backward()
        return loss

    opt.step(closure)
    w_std = w_t.detach().numpy().astype(np.float32)
    b0 = float(b_t.detach().item())
    p_tr = (1.0 / (1.0 + np.exp(-np.clip(Z_tr @ w_std + b0, -25.0, 25.0)))).astype(np.float32)
    p_va = (1.0 / (1.0 + np.exp(-np.clip(Z_va @ w_std + b0, -25.0, 25.0)))).astype(np.float32)
    p_te = (
        (1.0 / (1.0 + np.exp(-np.clip(Z_te @ w_std + b0, -25.0, 25.0)))).astype(np.float32)
        if Z_te is not None
        else None
    )
    return p_tr, p_va, p_te, w_std, b0


# =============================================================================
# 4. Opening the Black Box: 1st-Order Gradient Clustering + 2nd-Order Epistasis
# =============================================================================
def extract_gradient_patch_proposals(
    f_ai: Callable[[torch.Tensor], torch.Tensor],
    x_tr: torch.Tensor,
    delta_ai_win: np.ndarray,
    width: int,
    n_clusters: int = 4,
    max_patches: int = 500,
    involution: Optional[Sequence[int]] = None,
    batch_size: int = 64,
    rng: Optional[np.random.Generator] = None,
    g_cur_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    search_bin_margin: int = 0,
) -> list[np.ndarray]:
    """Open f_AI via 1st-order input gradients of the FUNCTIONAL DIVERGENCE (f_AI(X) - G(X))
    weighted by signed Delta_AI_win, and cluster aligned continuous attribution patches into
    candidate Order1Factor templates [A, w].

    Differentiating (f_AI(X) - G(X)) instead of raw f_AI(X) cancels out every already-discovered
    abstraction at the single-position level, isolating ONLY what f_AI uses that G lacks!
    ZERO k-mer enumeration and ZERO domain motif catalogs!
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n_seq, a_sz, seq_len = x_tr.shape
    n_bins = delta_ai_win.shape[1]
    bin_bp = seq_len / float(n_bins)
    half = width // 2

    # Compute input gradients separately for positive and negative AI-win tails
    all_patches: list[np.ndarray] = []
    for sign in (+1.0, -1.0):
        weights = np.maximum(0.0, sign * delta_ai_win).astype(np.float32)
        if float(weights.max()) < 1e-4:
            continue
        flat_w = weights.ravel()
        k_top = min(len(flat_w), max(40, int(0.15 * len(flat_w))))
        thresh = float(np.partition(flat_w, -k_top)[-k_top])
        w_mask = np.where(weights >= max(thresh, 1e-5), weights, 0.0).astype(np.float32)
        seq_active = np.where(w_mask.sum(axis=1) > 0)[0]
        if len(seq_active) == 0:
            continue
        if len(seq_active) > 512:
            probs = w_mask[seq_active].sum(axis=1)
            probs = probs / probs.sum()
            seq_active = rng.choice(seq_active, size=512, replace=False, p=probs)

        grad_chunks = []
        for s0 in range(0, len(seq_active), batch_size):
            idx_b = seq_active[s0 : s0 + batch_size]
            xb = x_tr[idx_b].detach().clone().requires_grad_(True)
            wb = torch.from_numpy(w_mask[idx_b]).to(x_tr.device)
            pred_div = f_ai(xb) if g_cur_fn is None else (f_ai(xb) - g_cur_fn(xb))
            loss = (sign * pred_div * wb).sum()
            g = torch.autograd.grad(loss, xb, create_graph=False)[0]
            g = g - g.mean(dim=1, keepdim=True)
            grad_chunks.append((idx_b, g.detach().cpu().numpy(), xb.detach().cpu().numpy()))

        # Extract local peak attribution patches [A, width] from active bins
        scored_patches: list[tuple[float, np.ndarray]] = []
        for idx_b, g_np, x_np in grad_chunks:
            for bi_local, seq_i in enumerate(idx_b):
                # Position saliency = signed contribution of actual input letter
                sal = (g_np[bi_local] * x_np[bi_local]).sum(axis=0)  # [L]
                # Restrict to positions near active bins of this sequence
                act_bins = np.where(w_mask[seq_i] > 0)[0]
                for b_idx in act_bins:
                    c0 = max(half, int((b_idx - search_bin_margin) * bin_bp))
                    c1 = min(seq_len - width + half, int((b_idx + 1 + search_bin_margin) * bin_bp))
                    if c1 <= c0:
                        continue
                    # Pick top 1-2 peak positions inside this bin (non-overlapping)
                    local_sal = np.abs(sal[c0:c1])
                    pk = c0 + int(np.argmax(local_sal))
                    score = float(local_sal[pk - c0]) * float(w_mask[seq_i, b_idx])
                    if score <= 1e-8:
                        continue
                    patch = g_np[bi_local, :, pk - half : pk - half + width].copy()
                    # Orient patch so signed attribution of observed sequence is positive
                    obs_dot = float((patch * x_np[bi_local, :, pk - half : pk - half + width]).sum())
                    if obs_dot < 0:
                        patch = -patch
                    nrm = float(np.linalg.norm(patch))
                    if nrm > 1e-7:
                        scored_patches.append((score, patch / nrm))

        if not scored_patches:
            continue
        scored_patches.sort(key=lambda t: t[0], reverse=True)
        for _, p in scored_patches[: max_patches // 2]:
            all_patches.append(p)

    if not all_patches:
        return []

    P = np.stack(all_patches, axis=0)  # [M, A, w]
    M = P.shape[0]
    inv_arr = np.asarray(involution, dtype=np.int64) if involution is not None else None

    def _best_align(patch: np.ndarray, center: np.ndarray, max_shift: int = 2) -> tuple[float, np.ndarray]:
        best_sim = -1e9
        best_aligned = patch
        cands = [patch]
        if inv_arr is not None:
            cands.append(patch[inv_arr, :][:, ::-1])
        for cand in cands:
            for sh in range(-max_shift, max_shift + 1):
                if sh == 0:
                    shifted = cand
                elif sh > 0:
                    shifted = np.pad(cand[:, :-sh], ((0, 0), (sh, 0)))
                else:
                    shifted = np.pad(cand[:, -sh:], ((0, 0), (0, -sh)))
                sim = float(np.sum(shifted * center))
                if sim > best_sim:
                    best_sim = sim
                    best_aligned = shifted
        return best_sim, best_aligned

    # Farthest-point seeding for diverse templates
    k_eff = min(n_clusters, M)
    centers = [P[0].copy()]
    for _ in range(1, k_eff):
        min_sims = np.array([max(_best_align(P[i], c, max_shift=1)[0] for c in centers) for i in range(M)])
        nxt = int(np.argmin(min_sims))
        centers.append(P[nxt].copy())

    # 4 iterations of shift+involution-aligned spherical k-means
    for _ in range(4):
        sums = [np.zeros((a_sz, width), dtype=np.float64) for _ in range(k_eff)]
        counts = [0] * k_eff
        for i in range(M):
            best_c, best_sim, best_p = 0, -1e9, P[i]
            for ci, c in enumerate(centers):
                sim, aligned = _best_align(P[i], c, max_shift=2)
                if sim > best_sim:
                    best_sim, best_c, best_p = sim, ci, aligned
            sums[best_c] += best_p
            counts[best_c] += 1
        for ci in range(k_eff):
            if counts[ci] > 0:
                c_new = sums[ci] - sums[ci].mean(axis=0, keepdims=True)
                nrm = float(np.linalg.norm(c_new))
                if nrm > 1e-7:
                    centers[ci] = (c_new / nrm).astype(np.float32)

    # Deduplicate near-identical centroids
    unique_centers: list[np.ndarray] = []
    for c in centers:
        if all(_best_align(c, u, max_shift=2)[0] < 0.78 for u in unique_centers):
            unique_centers.append(c.astype(np.float32))
    return unique_centers


@torch.no_grad()
def probe_second_order_epistasis(
    f_ai: Callable[[torch.Tensor], torch.Tensor],
    x_tr: torch.Tensor,
    op: Order1Factor,
    n_bins: int,
    max_lag: int = 3,
    n_patches: int = 48,
    involution: Optional[Sequence[int]] = None,
    batch_size: int = 256,
    op_baseline_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> dict[str, object]:
    """Probe exact discrete 2nd-order RESIDUAL epistasis inside f_AI across top active patches of `op`.

    Works on ANY black-box network (including piecewise-linear ReLU CNNs where analytic
    2nd derivatives vanish almost everywhere!).

    Crucial distinction from naive double-mutant epistasis:
      1D saturation / threshold nonlinearity g(sum_j w_j) creates uniform apparent epistasis
      across ALL lags (1, 2, 3...). To isolate *true* intrinsic pairwise coupling:
        - If `op_baseline_fn` is provided (current Order-1 model prediction), we evaluate
          epistasis on the residual r(x) = f_AI(x) - op_baseline_fn(x) so 1D threshold
          saturation cancels out!
        - We measure BOTH destructive epistasis (disruptor x disruptor) AND compensatory
          sign-reversing rescue (whether a second mutation *restores* activity lost by the
          first, which is mathematically impossible for any 1D monotonic saturation!).
    """
    n_seq, a_sz, seq_len = x_tr.shape
    w = op.width
    if w < 2:
        return {"lag_spectrum": {}, "lag_peak": {}, "best_lag": 1, "epistasis_ratio": 0.0, "pair_scores": [], "pair_profile": np.zeros(0)}

    w1_t = center_w1(torch.as_tensor(op.w1, dtype=x_tr.dtype, device=x_tr.device))
    s_fwd = F.conv1d(x_tr, w1_t.unsqueeze(0)).squeeze(1)  # [N, L - w + 1]
    if involution is not None:
        w1_inv = apply_involution_w1(w1_t, involution)
        s_rev = F.conv1d(x_tr, w1_inv.unsqueeze(0)).squeeze(1)
        is_rev = s_rev > s_fwd
        s_best = torch.maximum(s_fwd, s_rev)
    else:
        is_rev = torch.zeros_like(s_fwd, dtype=torch.bool)
        s_best = s_fwd

    seq_max, seq_pos = s_best.max(dim=1)
    k_p = min(n_patches, n_seq)
    top_seqs = torch.topk(seq_max, k=k_p).indices.cpu().numpy()

    bin_bp = seq_len / float(n_bins)
    base_xs = x_tr[top_seqs]  # [P, A, L]
    base_pos = seq_pos[top_seqs].cpu().numpy()
    base_rev = is_rev[top_seqs, seq_pos[top_seqs]].cpu().numpy()
    base_bins = np.clip(((base_pos + w // 2) / bin_bp).astype(int), 0, n_bins - 1)

    def _eval_at_bins(x_batch: torch.Tensor, b_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out_ai = np.zeros(len(b_idx), dtype=np.float32)
        out_res = np.zeros(len(b_idx), dtype=np.float32)
        for i0 in range(0, len(b_idx), batch_size):
            i1 = min(len(b_idx), i0 + batch_size)
            xb = x_batch[i0:i1]
            bi_t = torch.as_tensor(b_idx[i0:i1], dtype=torch.long, device=xb.device)
            ar = torch.arange(i1 - i0, device=xb.device)
            p_ai = f_ai(xb)[ar, bi_t]
            out_ai[i0:i1] = p_ai.cpu().numpy()
            if op_baseline_fn is not None:
                p_b = op_baseline_fn(xb)[ar, bi_t]
                out_res[i0:i1] = (p_ai - p_b).cpu().numpy()
            else:
                out_res[i0:i1] = out_ai[i0:i1]
        return out_ai, out_res

    f0_ai, f0_res = _eval_at_bins(base_xs, base_bins)

    # 1. Single mutations across all w local offsets
    single_mut_x = []
    single_mut_meta = []
    single_mut_bins = []
    for pi in range(k_p):
        p0 = int(base_pos[pi])
        rev_flag = bool(base_rev[pi])
        for j in range(w):
            phys = p0 + (w - 1 - j if rev_flag else j)
            cur = int(base_xs[pi, :, phys].argmax().item())
            for alt in range(a_sz):
                if alt == cur:
                    continue
                xm = base_xs[pi].clone()
                xm[:, phys] = 0.0
                xm[alt, phys] = 1.0
                single_mut_x.append(xm)
                single_mut_meta.append((pi, j, alt))
                single_mut_bins.append(base_bins[pi])

    f1_ai, f1_res = _eval_at_bins(torch.stack(single_mut_x, dim=0), np.asarray(single_mut_bins, dtype=np.int64))
    best_alt = np.zeros((k_p, w), dtype=np.int64)
    best_df1_ai = np.zeros((k_p, w), dtype=np.float32)
    best_df1_res = np.zeros((k_p, w), dtype=np.float32)
    best_abs = np.full((k_p, w), -1.0, dtype=np.float32)
    for idx_m, (pi, j, alt) in enumerate(single_mut_meta):
        df_ai = float(f1_ai[idx_m] - f0_ai[pi])
        if abs(df_ai) > best_abs[pi, j]:
            best_abs[pi, j] = abs(df_ai)
            best_df1_ai[pi, j] = df_ai
            best_df1_res[pi, j] = float(f1_res[idx_m] - f0_res[pi])
            best_alt[pi, j] = alt

    mean_1st = float(np.mean(np.max(best_abs, axis=1))) + 1e-8

    # 2. Double mutations for lags 1..min(max_lag, w - 1)
    max_l = min(max_lag, w - 1)
    dbl_x = []
    dbl_meta = []
    dbl_bins = []
    for pi in range(k_p):
        p0 = int(base_pos[pi])
        rev_flag = bool(base_rev[pi])
        for lag in range(1, max_l + 1):
            for j in range(w - lag):
                phys1 = p0 + (w - 1 - j if rev_flag else j)
                phys2 = p0 + (w - 1 - (j + lag) if rev_flag else (j + lag))
                xm = base_xs[pi].clone()
                xm[:, phys1] = 0.0
                xm[best_alt[pi, j], phys1] = 1.0
                xm[:, phys2] = 0.0
                xm[best_alt[pi, j + lag], phys2] = 1.0
                dbl_x.append(xm)
                dbl_meta.append((pi, lag, j))
                dbl_bins.append(base_bins[pi])

    f2_ai, f2_res = _eval_at_bins(torch.stack(dbl_x, dim=0), np.asarray(dbl_bins, dtype=np.int64))

    lag_pos_epi: dict[int, np.ndarray] = {l: np.zeros(w - l, dtype=np.float64) for l in range(1, max_l + 1)}
    lag_pos_cnt: dict[int, np.ndarray] = {l: np.zeros(w - l, dtype=np.float64) for l in range(1, max_l + 1)}
    for idx_d, (pi, lag, j) in enumerate(dbl_meta):
        # Residual epistasis (cancels 1D threshold saturation!) + compensatory rescue bonus
        df12_r = float(f2_res[idx_d] - f0_res[pi])
        epi_r = abs(df12_r - float(best_df1_res[pi, j]) - float(best_df1_res[pi, j + lag]))
        # Compensatory rescue on raw f_AI: double mutant moves BACK toward f0 vs worst single mutant
        d1, d2 = float(best_df1_ai[pi, j]), float(best_df1_ai[pi, j + lag])
        d12 = float(f2_ai[idx_d] - f0_ai[pi])
        rescue = max(0.0, min(abs(d1), abs(d2)) - abs(d12)) if (d1 * d2 > 0) else 0.0
        lag_pos_epi[lag][j] += epi_r + 1.5 * rescue
        lag_pos_cnt[lag][j] += 1.0

    lag_spectrum: dict[int, float] = {}
    lag_peak: dict[int, float] = {}
    for l in range(1, max_l + 1):
        prof = lag_pos_epi[l] / np.maximum(lag_pos_cnt[l], 1.0)
        lag_pos_epi[l] = prof
        lag_spectrum[l] = float(np.mean(prof))
        lag_peak[l] = float(np.max(prof)) if len(prof) > 0 else 0.0

    best_lag = max(lag_peak.keys(), key=lambda l: lag_peak[l])
    best_prof = lag_pos_epi[best_lag]
    epistasis_ratio = float(lag_peak[best_lag] / mean_1st)
    pair_scores = [round(float(v), 5) for v in best_prof]
    return {
        "lag_spectrum": {k: round(v, 5) for k, v in lag_spectrum.items()},
        "lag_peak": {k: round(v, 5) for k, v in lag_peak.items()},
        "lag_profiles": lag_pos_epi,
        "best_lag": int(best_lag),
        "epistasis_ratio": round(epistasis_ratio, 4),
        "mean_1st_order": round(mean_1st, 5),
        "pair_scores": pair_scores,
        "pair_profile": best_prof,
    }


# =============================================================================
# 5. Fast GPU Polishing of Candidate Operators on Train Split Only
# =============================================================================
def trim_weak_flanks_w1(w1: np.ndarray, rel_thresh: float = 0.22, min_width: int = 4) -> np.ndarray:
    """Trim low-information outer padding columns from an Order-1 template [A, w]."""
    w = center_w1(torch.as_tensor(w1, dtype=torch.float32)).numpy()
    if w.shape[1] <= min_width:
        return w.astype(np.float32)
    col_norms = np.linalg.norm(w, axis=0)
    pk = float(col_norms.max())
    if pk <= 1e-8:
        return w.astype(np.float32)
    keep = np.where(col_norms >= rel_thresh * pk)[0]
    if len(keep) < min_width:
        return w.astype(np.float32)
    lo, hi = int(keep[0]), int(keep[-1]) + 1
    if hi - lo < min_width:
        return w.astype(np.float32)
    return w[:, lo:hi].copy().astype(np.float32)


def polish_order1_operator(
    w1_init: np.ndarray,
    x_tr: torch.Tensor,
    target_y_tr: torch.Tensor,
    n_bins: int,
    mode: str,
    pool_radius_bins: int,
    involution: Optional[Sequence[int]] = None,
    steps: int = 55,
    lr: float = 0.045,
    l2_w: float = 0.015,
    auto_trim: bool = True,
    base_eta_tr: Optional[torch.Tensor] = None,
    link: str = "linear",
    sample_weights: Optional[torch.Tensor] = None,
) -> tuple[np.ndarray, float, float]:
    """Differentiably polish (W1, beta, mu) strictly on Train conditioned on frozen current G!

    Optimizes link(base_eta_tr + scale * phi(X) + bias) -> target_y_tr so Adam gets ZERO
    credit for re-discovering operators already in G and 100% credit for orthogonal gains.
    """
    w1_p = nn.Parameter(center_w1(torch.as_tensor(w1_init, dtype=torch.float32, device=x_tr.device).clone()))
    with torch.no_grad():
        s0 = F.conv1d(x_tr, w1_p.unsqueeze(0)).squeeze(1)
        mu_init = float(torch.quantile(s0.reshape(-1), 0.96).item()) if mode == "boltzmann" else 0.0
    raw_beta = nn.Parameter(torch.tensor(2.0, dtype=torch.float32, device=x_tr.device))
    mu_p = nn.Parameter(torch.tensor(mu_init, dtype=torch.float32, device=x_tr.device))
    scale_p = nn.Parameter(torch.tensor(0.1, dtype=torch.float32, device=x_tr.device))
    bias_p = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=x_tr.device))

    params = [w1_p, scale_p, bias_p] + ([raw_beta, mu_p] if mode == "boltzmann" else [])
    opt = torch.optim.Adam(params, lr=lr)
    y_flat = target_y_tr.reshape(-1)
    eta_flat = base_eta_tr.reshape(-1) if base_eta_tr is not None else torch.zeros_like(y_flat)
    w_flat = sample_weights.reshape(-1) if sample_weights is not None else None
    y_var = float(y_flat.var().item()) + 1e-6

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        beta_val = F.softplus(raw_beta) + 0.25 if mode == "boltzmann" else 1.0
        phi = eval_order1_tensor(
            x_tr, w1_p, beta_val, mu_p, n_bins, mode, pool_radius_bins, involution
        ).reshape(-1)
        lin = eta_flat + scale_p * phi + bias_p
        pred = torch.sigmoid(lin) if link == "sigmoid" else lin
        sq_err = (pred - y_flat) ** 2
        mse = (sq_err * w_flat).mean() if w_flat is not None else sq_err.mean()
        loss = mse / y_var + l2_w * (center_w1(w1_p) ** 2).mean()
        loss.backward()
        opt.step()

    w1_out = center_w1(w1_p.detach()).cpu().numpy().astype(np.float32)
    beta_out = float((F.softplus(raw_beta.detach()) + 0.25).item()) if mode == "boltzmann" else 1.0
    mu_out = float(mu_p.detach().item()) if mode == "boltzmann" else 0.0
    if auto_trim and mode == "boltzmann" and w1_out.shape[1] > 5:
        w1_trim = trim_weak_flanks_w1(w1_out, rel_thresh=0.22, min_width=5)
        if w1_trim.shape[1] < w1_out.shape[1]:
            w1_out, beta_out, mu_out = polish_order1_operator(
                w1_trim, x_tr, target_y_tr, n_bins, mode, pool_radius_bins,
                involution=involution, steps=20, lr=lr * 0.6, l2_w=l2_w, auto_trim=False,
                base_eta_tr=base_eta_tr, link=link, sample_weights=sample_weights,
            )
    return w1_out, beta_out, mu_out


def polish_order2_operator(
    op: Order1Factor,
    lag: int,
    active_pairs: tuple[int, ...],
    x_tr: torch.Tensor,
    target_res_tr: torch.Tensor,
    n_bins: int,
    involution: Optional[Sequence[int]] = None,
    x_pair_cache: Optional[dict[int, torch.Tensor]] = None,
    steps: int = 80,
    lr: float = 0.06,
    l2_w2: float = 3e-3,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Upgrade an Order1Factor -> Order2Factor(lag, active_pairs) strictly on Train."""
    a, w = op.w1.shape
    p = w - lag
    w1_p = nn.Parameter(center_w1(torch.as_tensor(op.w1, dtype=torch.float32, device=x_tr.device).clone()))
    w2_p = nn.Parameter(torch.zeros((a, a, p), dtype=torch.float32, device=x_tr.device))
    mask = torch.zeros(p, dtype=torch.float32, device=x_tr.device)
    mask[list(active_pairs)] = 1.0

    # Inverse softplus for op.beta
    b_init = math.log(math.expm1(max(0.1, op.beta - 0.25))) if op.mode == "boltzmann" else 1.0
    raw_beta = nn.Parameter(torch.tensor(b_init, dtype=torch.float32, device=x_tr.device))
    mu_p = nn.Parameter(torch.tensor(float(op.mu), dtype=torch.float32, device=x_tr.device))
    scale_p = nn.Parameter(torch.tensor(0.2, dtype=torch.float32, device=x_tr.device))
    bias_p = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=x_tr.device))

    params = [w1_p, w2_p, scale_p, bias_p] + ([raw_beta, mu_p] if op.mode == "boltzmann" else [])
    opt = torch.optim.Adam(params, lr=lr)
    y_flat = target_res_tr.reshape(-1)
    y_std = float(y_flat.std().item()) + 1e-6

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        beta_val = F.softplus(raw_beta) + 0.25 if op.mode == "boltzmann" else 1.0
        w2_masked = double_center_w2(w2_p) * mask.view(1, 1, -1)
        phi = eval_order2_tensor(
            x_tr, w1_p, w2_masked, lag, beta_val, mu_p, n_bins, op.mode,
            op.pool_radius_bins, involution, x_pair_cache=x_pair_cache
        ).reshape(-1)
        pred = scale_p * phi + bias_p
        loss = (
            F.mse_loss(pred, y_flat) / (y_std ** 2)
            + 1e-3 * (center_w1(w1_p) ** 2).mean()
            + l2_w2 * (w2_masked ** 2).mean()
        )
        loss.backward()
        opt.step()

    w1_out = center_w1(w1_p.detach()).cpu().numpy().astype(np.float32)
    w2_out = (double_center_w2(w2_p.detach()) * mask.view(1, 1, -1)).cpu().numpy().astype(np.float32)
    beta_out = float((F.softplus(raw_beta.detach()) + 0.25).item()) if op.mode == "boltzmann" else 1.0
    mu_out = float(mu_p.detach().item()) if op.mode == "boltzmann" else 0.0
    return w1_out, w2_out, beta_out, mu_out


# =============================================================================
# 6. Full Domain-Agnostic Wake-Sleep Neural-to-Algebraic Self-Abstractor
# =============================================================================
class NeuralAlgebraicSelfAbstractor:
    """Domain-agnostic Wake-Sleep Self-Abstractor driven by f_AI internals + two-part MDL."""

    def __init__(
        self,
        involution: Optional[Sequence[int]] = None,
        link: str = "linear",
        patch_width: int = 11,
        pool_radii: Sequence[int] = (0,),
        allow_composition_macro: bool = True,
        max_lag: int = 3,
        max_active_pairs: int = 4,
        epistasis_ratio_thresh: float = 0.10,
        mdl_lambda: float = 1.0,
        min_mdl_gain_bits: float = 2.0,
        polish_steps: int = 55,
        seed: int = 42,
    ):
        self.involution = tuple(involution) if involution is not None else None
        self.link = link
        self.patch_width = int(patch_width)
        self.pool_radii = tuple(pool_radii)
        self.allow_composition_macro = bool(allow_composition_macro)
        self.max_lag = int(max_lag)
        self.max_active_pairs = int(max_active_pairs)
        self.epistasis_ratio_thresh = float(epistasis_ratio_thresh)
        self.mdl_lambda = float(mdl_lambda)
        self.min_mdl_gain_bits = float(min_mdl_gain_bits)
        self.polish_steps = int(polish_steps)
        self.rng = np.random.default_rng(seed)
        self.library: list[Order1Factor | Order2Factor | PairwiseComposition] = []
        self.history: list[dict] = []
        self._op_counter = 0

    def _next_id(self, prefix: str) -> str:
        self._op_counter += 1
        return f"{prefix}_{self._op_counter}"

    @torch.no_grad()
    def _eval_library_matrix(
        self,
        ops: Sequence[Order1Factor | Order2Factor | PairwiseComposition],
        x_t: torch.Tensor,
        n_bins: int,
        x_pair_cache: dict[int, torch.Tensor],
    ) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
        """Evaluate every operator in `ops` -> flattened [N * B, K] numpy array + tensor dict."""
        n_seq = x_t.shape[0]
        if not ops:
            return np.zeros((n_seq * n_bins, 0), dtype=np.float32), {}
        phi_map: dict[str, torch.Tensor] = {}
        cols = []
        for op in ops:
            if isinstance(op, Order1Factor):
                phi = op.evaluate(x_t, n_bins=n_bins, involution=self.involution)
            elif isinstance(op, Order2Factor):
                phi = op.evaluate(x_t, n_bins=n_bins, involution=self.involution, x_pair_cache=x_pair_cache)
            elif isinstance(op, PairwiseComposition):
                phi = eval_composition(phi_map[op.parent_a], phi_map[op.parent_b], op.bin_offset)
            else:
                raise TypeError(f"Unknown operator type: {type(op)}")
            phi_map[op.op_id] = phi
            cols.append(phi.reshape(-1).cpu().numpy())
        return np.stack(cols, axis=1).astype(np.float32), phi_map

    def _score_candidate_library(
        self,
        ops: Sequence[Order1Factor | Order2Factor | PairwiseComposition],
        x_tr: torch.Tensor,
        y_tr: np.ndarray,
        x_va: torch.Tensor,
        y_va: np.ndarray,
        n_bins: int,
        cache_tr: dict[int, torch.Tensor],
        cache_va: dict[int, torch.Tensor],
        x_te: Optional[torch.Tensor] = None,
        y_te: Optional[np.ndarray] = None,
        cache_te: Optional[dict[int, torch.Tensor]] = None,
    ) -> dict:
        Phi_tr, _ = self._eval_library_matrix(ops, x_tr, n_bins, cache_tr)
        Phi_va, _ = self._eval_library_matrix(ops, x_va, n_bins, cache_va)
        Phi_te = None
        if x_te is not None and cache_te is not None:
            Phi_te, _ = self._eval_library_matrix(ops, x_te, n_bins, cache_te)

        y_tr_f = y_tr.reshape(-1)
        y_va_f = y_va.reshape(-1)
        p_tr, p_va, p_te, w_std, b0 = fit_head_and_predict(
            Phi_tr, y_tr_f, Phi_va, Phi_te, link=self.link
        )
        mse_tr = float(np.mean((y_tr_f - p_tr) ** 2))
        mse_va = float(np.mean((y_va_f - p_va) ** 2))
        r_va = float(np.corrcoef(y_va_f, p_va)[0, 1]) if np.std(p_va) > 1e-8 else 0.0
        mdl = two_part_mdl_bits(
            mse_val=mse_va,
            n_val=len(y_va_f),
            n_train=len(y_tr_f),
            operators=ops,
            mdl_lambda=self.mdl_lambda,
        )
        out = {
            "mse_tr": mse_tr,
            "mse_va": mse_va,
            "r_va": r_va,
            "p_tr": p_tr.reshape(y_tr.shape),
            "p_va": p_va.reshape(y_va.shape),
            "w_std": w_std,
            "b0": b0,
            **mdl,
        }
        if p_te is not None and y_te is not None:
            y_te_f = y_te.reshape(-1)
            out["mse_te"] = float(np.mean((y_te_f - p_te) ** 2))
            out["r_te"] = float(np.corrcoef(y_te_f, p_te)[0, 1]) if np.std(p_te) > 1e-8 else 0.0
            out["p_te"] = p_te.reshape(y_te.shape)
        return out

    def _sleep_refactor(
        self,
        x_tr: torch.Tensor,
        y_tr: np.ndarray,
        x_va: torch.Tensor,
        y_va: np.ndarray,
        n_bins: int,
        cache_tr: dict[int, torch.Tensor],
        cache_va: dict[int, torch.Tensor],
        cur_eval: dict,
        verbose: bool = True,
    ) -> tuple[dict, list[str]]:
        """Sleep Phase: downward compression / refactoring strictly minimizing Val MDL!

        Moves:
          1. Flank trimming of uninformative outer columns on Order1/Order2 factors.
          2. Sparse pruning of weak pairwise slots on Order2 factors.
          3. Backward redundancy elimination (dropping subsumed operators).
          4. Merging highly correlated (|r| > 0.72) Order1 factors into one factor.
        """
        actions: list[str] = []

        # Move 1: Flank trimming on Order1Factor (shrink width w to cut L(M)!)
        for idx, op in enumerate(self.library):
            if not isinstance(op, Order1Factor) or op.width <= 4:
                continue
            col_norms = np.linalg.norm(op.w1, axis=0)
            pk = float(col_norms.max())
            if pk <= 1e-8:
                continue
            keep = np.where(col_norms >= 0.22 * pk)[0]
            if len(keep) < 3:
                continue
            lo, hi = int(keep[0]), int(keep[-1]) + 1
            if lo == 0 and hi == op.width:
                continue
            trimmed = copy.deepcopy(op)
            trimmed.w1 = op.w1[:, lo:hi].copy()
            cand_lib = list(self.library)
            cand_lib[idx] = trimmed
            ev = self._score_candidate_library(cand_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
            if ev["mdl_total_bits"] < cur_eval["mdl_total_bits"] - 0.5:
                gain = cur_eval["mdl_total_bits"] - ev["mdl_total_bits"]
                self.library[idx] = trimmed
                cur_eval = ev
                msg = f"SLEEP_TRIM({op.op_id}: w {op.width}->{trimmed.width}, ΔMDL=-{gain:.1f}b)"
                actions.append(msg)
                if verbose:
                    print(f"    [Sleep] {msg}", flush=True)

        # Move 2: Sparse pruning of weak active pair slots on Order2Factor
        for idx, op in enumerate(self.library):
            if not isinstance(op, Order2Factor) or len(op.active_pairs) <= 1:
                continue
            pair_norms = [(p_i, float(np.linalg.norm(op.w2[:, :, p_i]))) for p_i in op.active_pairs]
            pair_norms.sort(key=lambda t: t[1])
            weakest_p = pair_norms[0][0]
            pruned = copy.deepcopy(op)
            pruned.active_pairs = tuple(p_i for p_i in op.active_pairs if p_i != weakest_p)
            pruned.w2[:, :, weakest_p] = 0.0
            cand_lib = list(self.library)
            cand_lib[idx] = pruned
            ev = self._score_candidate_library(cand_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
            if ev["mdl_total_bits"] < cur_eval["mdl_total_bits"] - 0.5:
                gain = cur_eval["mdl_total_bits"] - ev["mdl_total_bits"]
                self.library[idx] = pruned
                cur_eval = ev
                msg = f"SLEEP_SPARSIFY_O2({op.op_id}: drop pair {weakest_p}, ΔMDL=-{gain:.1f}b)"
                actions.append(msg)
                if verbose:
                    print(f"    [Sleep] {msg}", flush=True)

        # Move 3: Redundancy elimination (never drop a parent referenced by an active PairwiseComposition)
        protected_ids = set()
        for op in self.library:
            if isinstance(op, PairwiseComposition):
                protected_ids.add(op.parent_a)
                protected_ids.add(op.parent_b)

        improved = True
        while improved and len(self.library) > 1:
            improved = False
            best_drop = None
            best_ev = cur_eval
            for idx, op in enumerate(self.library):
                if op.op_id in protected_ids:
                    continue
                cand_lib = self.library[:idx] + self.library[idx + 1 :]
                ev = self._score_candidate_library(cand_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                if ev["mdl_total_bits"] < best_ev["mdl_total_bits"] - 0.5:
                    best_ev = ev
                    best_drop = idx
            if best_drop is not None:
                dropped = self.library.pop(best_drop)
                gain = cur_eval["mdl_total_bits"] - best_ev["mdl_total_bits"]
                cur_eval = best_ev
                improved = True
                msg = f"SLEEP_PRUNE({dropped.op_id}, ΔMDL=-{gain:.1f}b)"
                actions.append(msg)
                if verbose:
                    print(f"    [Sleep] {msg}", flush=True)

        # Move 4: Merge correlated OR template-similar sibling Order1 factors into ONE unified factor!
        # Two cases of true algebraic abstraction:
        #   (a) High spatial activation correlation |r| > 0.72 -> redundant copies, drop weaker one.
        #   (b) High aligned W1 template similarity (e.g. two XOR branches like CC[CG]GGA & CC[TA]GGA
        #       sharing flanking template CC__GGA while disagreeing on 2 coupled internal positions!)
        #       -> UNIFY BOTH Order1 factors into ONE Order2Factor(lag=1) via two-part MDL!
        Phi_tr, _ = self._eval_library_matrix(self.library, x_tr, n_bins, cache_tr)
        o1_all = [i for i, op in enumerate(self.library) if isinstance(op, Order1Factor) and op.mode == "boltzmann"]
        inv_arr = np.asarray(self.involution, dtype=np.int64) if self.involution is not None else None

        def _align_templates(wa: np.ndarray, wb: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            """Align two Order-1 templates [A, w_a], [A, w_b] under shift & involution."""
            w_max = max(wa.shape[1], wb.shape[1])
            pa = np.zeros((wa.shape[0], w_max), dtype=np.float32)
            pa[:, : wa.shape[1]] = wa
            na = float(np.linalg.norm(pa)) + 1e-8
            cands = [wb]
            if inv_arr is not None:
                cands.append(wb[inv_arr, :][:, ::-1])
            best_s, best_b = -1e9, np.zeros_like(pa)
            for cb in cands:
                pb_base = np.zeros((wb.shape[0], w_max), dtype=np.float32)
                pb_base[:, : cb.shape[1]] = cb
                nb = float(np.linalg.norm(pb_base)) + 1e-8
                for sh in range(-2, 3):
                    if sh == 0:
                        sb = pb_base
                    elif sh > 0:
                        sb = np.pad(pb_base[:, :-sh], ((0, 0), (sh, 0)))
                    else:
                        sb = np.pad(pb_base[:, -sh:], ((0, 0), (0, -sh)))
                    sim = float(np.sum(pa * sb) / (na * nb))
                    if sim > best_s:
                        best_s, best_b = sim, sb
            return best_s, pa, best_b

        if len(o1_all) >= 2:
            # 4a: Activation-redundant drop (only for non-protected)
            best_pair, best_corr = None, 0.72
            for ii in range(len(o1_all)):
                for jj in range(ii + 1, len(o1_all)):
                    ia, ib = o1_all[ii], o1_all[jj]
                    if self.library[ia].op_id in protected_ids or self.library[ib].op_id in protected_ids:
                        continue
                    ca, cb = Phi_tr[:, ia], Phi_tr[:, ib]
                    if np.std(ca) > 1e-6 and np.std(cb) > 1e-6:
                        corr = abs(float(np.corrcoef(ca, cb)[0, 1]))
                        if corr > best_corr:
                            best_corr = corr
                            best_pair = (ia, ib)
            if best_pair is not None:
                ia, ib = best_pair
                for drop_i in (ib, ia):
                    cand_lib = self.library[:drop_i] + self.library[drop_i + 1 :]
                    ev = self._score_candidate_library(cand_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    if ev["mdl_total_bits"] < cur_eval["mdl_total_bits"] - 0.5:
                        dropped = self.library.pop(drop_i)
                        gain = cur_eval["mdl_total_bits"] - ev["mdl_total_bits"]
                        cur_eval = ev
                        msg = f"SLEEP_MERGE_DROP({dropped.op_id}, corr={best_corr:.2f}, ΔMDL=-{gain:.1f}b)"
                        actions.append(msg)
                        if verbose:
                            print(f"    [Sleep] {msg}", flush=True)
                        break

        # 4b: Template-Similarity Unification: 2 sibling Order1 factors -> 1 unified Order2Factor(lag=1)!
        o1_now = [i for i, op in enumerate(self.library) if isinstance(op, Order1Factor) and op.mode == "boltzmann" and op.width >= 4]
        if len(o1_now) >= 2:
            best_tpair, best_tsim, best_pa, best_pb = None, 0.42, None, None
            for ii in range(len(o1_now)):
                for jj in range(ii + 1, len(o1_now)):
                    ia, ib = o1_now[ii], o1_now[jj]
                    op_a, op_b = self.library[ia], self.library[ib]
                    if op_a.pool_radius_bins != op_b.pool_radius_bins:
                        continue
                    sim, pa, pb = _align_templates(op_a.w1, op_b.w1)
                    if sim > best_tsim:
                        best_tsim, best_tpair, best_pa, best_pb = sim, (ia, ib), pa, pb
            if best_tpair is not None and best_pa is not None and best_pb is not None:
                ia, ib = best_tpair
                op_a, op_b = self.library[ia], self.library[ib]
                # Positions where the two sibling templates DISAGREE are the exact coupled loci!
                diff_col = np.linalg.norm(best_pa - best_pb, axis=0)  # [w_max]
                w_m = best_pa.shape[1]
                # Adjacent pair disagreement score for lag=1
                adj_score = diff_col[:-1] + diff_col[1:]
                # Pick top 1-2 adjacent pairs where siblings diverge
                top_p = sorted(int(k) for k in np.argsort(adj_score)[-min(2, len(adj_score)):])
                pk_a = float(adj_score.max())
                act_p = tuple(k for k in top_p if float(adj_score[k]) >= 0.65 * pk_a) or (int(np.argmax(adj_score)),)
                w1_avg = 0.5 * (best_pa + best_pb)
                seed_o1 = Order1Factor(
                    op_id=op_a.op_id, w1=w1_avg, beta=0.5 * (op_a.beta + op_b.beta),
                    mu=0.5 * (op_a.mu + op_b.mu), mode=op_a.mode, pool_radius_bins=op_a.pool_radius_bins
                )
                # Fit unified Order2Factor against partial residual of all OTHER base operators
                other_ops = [
                    o for idx_o, o in enumerate(self.library)
                    if idx_o not in (ia, ib) and not isinstance(o, PairwiseComposition)
                ]
                if other_ops:
                    ev_o = self._score_candidate_library(other_ops, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    part_res = torch.from_numpy((y_tr - ev_o["p_tr"]).astype(np.float32)).to(x_tr.device)
                else:
                    part_res = torch.from_numpy((y_tr - y_tr.mean()).astype(np.float32)).to(x_tr.device)
                w1_u, w2_u, beta_u, mu_u = polish_order2_operator(
                    seed_o1, lag=1, active_pairs=act_p, x_tr=x_tr, target_res_tr=part_res,
                    n_bins=n_bins, involution=self.involution, x_pair_cache=cache_tr,
                    steps=int(self.polish_steps * 1.5), lr=0.07
                )
                unified = Order2Factor(
                    op_id=op_a.op_id, w1=w1_u, w2=w2_u, lag=1, active_pairs=act_p,
                    beta=beta_u, mu=mu_u, mode=op_a.mode, pool_radius_bins=op_a.pool_radius_bins,
                    origin=f"sleep_unify({op_a.op_id}+{op_b.op_id},tsim={best_tsim:.2f})",
                )
                # Build refactored library: replace op_a with unified, remove op_b, and deduplicate compositions!
                new_lib = []
                seen_comps = set()
                for idx_o, o in enumerate(self.library):
                    if idx_o == ia:
                        new_lib.append(unified)
                    elif idx_o == ib:
                        continue
                    elif isinstance(o, PairwiseComposition):
                        pa_id = op_a.op_id if o.parent_a == op_b.op_id else o.parent_a
                        pb_id = op_a.op_id if o.parent_b == op_b.op_id else o.parent_b
                        if pa_id == pb_id and o.bin_offset == 0:
                            continue
                        key = (min(pa_id, pb_id), max(pa_id, pb_id), o.bin_offset)
                        if key in seen_comps:
                            continue
                        seen_comps.add(key)
                        c_copy = copy.deepcopy(o)
                        c_copy.parent_a, c_copy.parent_b = pa_id, pb_id
                        new_lib.append(c_copy)
                    else:
                        new_lib.append(o)
                ev_u = self._score_candidate_library(new_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                if ev_u["mdl_total_bits"] < cur_eval["mdl_total_bits"] - 1.0:
                    gain = cur_eval["mdl_total_bits"] - ev_u["mdl_total_bits"]
                    self.library = new_lib
                    cur_eval = ev_u
                    msg = (
                        f"SLEEP_UNIFY_O2({op_a.op_id}+{op_b.op_id}->{unified.op_id}[lag=1,pairs={act_p}], "
                        f"tsim={best_tsim:.2f}, ΔMDL=-{gain:.1f}b)"
                    )
                    actions.append(msg)
                    if verbose:
                        print(f"    [Sleep] {msg}", flush=True)

        return cur_eval, actions

    def fit(
        self,
        f_ai: Callable[[torch.Tensor], torch.Tensor],
        x_tr: torch.Tensor,
        y_tr: np.ndarray,
        x_va: torch.Tensor,
        y_va: np.ndarray,
        n_rounds: int = 8,
        x_te: Optional[torch.Tensor] = None,
        y_te: Optional[np.ndarray] = None,
        sleep_every: int = 2,
        verbose: bool = True,
    ) -> dict:
        """Run the full domain-agnostic Wake-Sleep Neural-to-Algebraic Self-Abstraction loop."""
        n_bins = int(y_tr.shape[1])
        a_sz = int(x_tr.shape[1])
        cache_tr: dict[int, torch.Tensor] = {}
        cache_va: dict[int, torch.Tensor] = {}
        cache_te: dict[int, torch.Tensor] = {}

        # Precompute f_AI predictions once (frozen black box)
        with torch.no_grad():
            def _batched_pred(xt: torch.Tensor) -> np.ndarray:
                outs = []
                for i0 in range(0, len(xt), 128):
                    outs.append(f_ai(xt[i0 : i0 + 128]).cpu().numpy())
                return np.concatenate(outs, axis=0)

            y_ai_tr = _batched_pred(x_tr)
            y_ai_va = _batched_pred(x_va)
            y_ai_te = _batched_pred(x_te) if x_te is not None else None

        ai_mse_va = float(np.mean((y_va - y_ai_va) ** 2))
        ai_r_va = float(np.corrcoef(y_va.ravel(), y_ai_va.ravel())[0, 1])
        ai_r_te = float(np.corrcoef(y_te.ravel(), y_ai_te.ravel())[0, 1]) if (y_te is not None and y_ai_te is not None) else None
        ai_mse_te = float(np.mean((y_te - y_ai_te) ** 2)) if (y_te is not None and y_ai_te is not None) else None

        cur_eval = self._score_candidate_library(
            self.library, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, x_te, y_te, cache_te
        )
        self.history = [{
            "round": 0,
            "action": "INIT_EMPTY",
            "n_ops": 0,
            "val_r": round(cur_eval["r_va"], 4),
            "val_mse": round(cur_eval["mse_va"], 6),
            "val_mdl_bits": round(cur_eval["mdl_total_bits"], 2),
            "l_data_bits": round(cur_eval["l_data_bits"], 2),
            "l_model_bits": round(cur_eval["l_model_bits"], 2),
            "effective_params": cur_eval["effective_params"],
            "test_r": round(cur_eval["r_te"], 4) if "r_te" in cur_eval else None,
            "test_mse": round(cur_eval["mse_te"], 6) if "mse_te" in cur_eval else None,
        }]
        if verbose:
            te_str = f" | test_r={ai_r_te:.4f}" if ai_r_te is not None else ""
            print(
                f"[ASA-Alg] Black-box f_AI: val_r={ai_r_va:.4f} (MSE={ai_mse_va:.5f}){te_str} | "
                f"Empty G0 Val MDL={cur_eval['mdl_total_bits']:.1f} bits",
                flush=True,
            )

        for rd in range(1, n_rounds + 1):
            # 1. Signed AI-Advantage Residual + differentiable current G_cur(X) for functional divergence!
            delta_adv = compute_ai_advantage_residual(y_tr, cur_eval["p_tr"], y_ai_tr)
            raw_res = (y_tr - cur_eval["p_tr"]).astype(np.float32)
            y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(x_tr.device)
            # Frozen current linear predictor eta_cur so polishing optimizes EXACT joint link(eta_cur + alpha*phi)!
            if self.link == "sigmoid":
                p_clip = np.clip(cur_eval["p_tr"], 1e-4, 1.0 - 1e-4)
                base_eta_t = torch.from_numpy(np.log(p_clip / (1.0 - p_clip)).astype(np.float32)).to(x_tr.device)
            else:
                base_eta_t = torch.from_numpy(cur_eval["p_tr"].astype(np.float32)).to(x_tr.device)
            # AI-advantage sample weights emphasize bins where AI beats G while keeping full dataset calibration
            adv_abs = np.abs(delta_adv)
            adv_w_np = 1.0 + 2.0 * (adv_abs / (float(adv_abs.mean()) + 1e-6))
            adv_w_t = torch.from_numpy((adv_w_np / float(adv_w_np.mean())).astype(np.float32)).to(x_tr.device)

            # Differentiable G_cur(X) used BOTH for functional divergence gradients nabla_X(f_AI - G)
            # AND for 2nd-order residual epistasis probing!
            g_w_std = cur_eval["w_std"]
            g_b0 = float(cur_eval["b0"])
            Phi_tr_cur, _ = self._eval_library_matrix(self.library, x_tr, n_bins, cache_tr)
            g_mean_t = torch.as_tensor(Phi_tr_cur.mean(axis=0), dtype=x_tr.dtype, device=x_tr.device) if len(self.library) else None
            g_std_t = torch.as_tensor(np.maximum(Phi_tr_cur.std(axis=0), 1e-6), dtype=x_tr.dtype, device=x_tr.device) if len(self.library) else None
            g_w_t = torch.as_tensor(g_w_std, dtype=x_tr.dtype, device=x_tr.device) if len(self.library) else None

            def _cur_g_fn(xb: torch.Tensor) -> torch.Tensor:
                if not self.library:
                    return torch.full((xb.shape[0], n_bins), g_b0, dtype=xb.dtype, device=xb.device)
                pmap: dict[str, torch.Tensor] = {}
                loc_cache: dict[int, torch.Tensor] = {}
                cols_t = []
                for o in self.library:
                    if isinstance(o, Order1Factor):
                        ph = o.evaluate(xb, n_bins=n_bins, involution=self.involution)
                    elif isinstance(o, Order2Factor):
                        ph = o.evaluate(xb, n_bins=n_bins, involution=self.involution, x_pair_cache=loc_cache)
                    else:
                        ph = eval_composition(pmap[o.parent_a], pmap[o.parent_b], o.bin_offset)
                    pmap[o.op_id] = ph
                    cols_t.append(ph)
                stk = torch.stack(cols_t, dim=-1)
                z = (stk - g_mean_t.view(1, 1, -1)) / g_std_t.view(1, 1, -1)
                lin = (z * g_w_t.view(1, 1, -1)).sum(dim=-1) + g_b0
                return torch.sigmoid(lin) if self.link == "sigmoid" else lin

            candidates: list[tuple[str, list, dict]] = []

            # ---- WAKE POOL A: 1st-Order Functional Divergence Gradient Patch Clustering -> Order1Factor ----
            grad_seeds = extract_gradient_patch_proposals(
                f_ai=f_ai,
                x_tr=x_tr,
                delta_ai_win=delta_adv if float(np.abs(delta_adv).max()) > 1e-4 else raw_res,
                width=self.patch_width,
                n_clusters=4,
                involution=self.involution,
                rng=self.rng,
                g_cur_fn=_cur_g_fn if len(self.library) > 0 else None,
            )
            for s_idx, w1_init in enumerate(grad_seeds):
                for rad in self.pool_radii:
                    w1_pol, beta_pol, mu_pol = polish_order1_operator(
                        w1_init, x_tr, y_tr_t, n_bins, "boltzmann", rad,
                        involution=self.involution, steps=self.polish_steps,
                        base_eta_tr=base_eta_t, link=self.link, sample_weights=adv_w_t,
                    )
                    op_new = Order1Factor(
                        op_id=self._next_id("O1"),
                        w1=w1_pol, beta=beta_pol, mu=mu_pol,
                        mode="boltzmann", pool_radius_bins=rad,
                        origin=f"grad_cluster_{s_idx}",
                    )
                    cand_lib = self.library + [op_new]
                    ev = self._score_candidate_library(cand_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"ADD_ORDER1({op_new.op_id}, boltz, w={op_new.width}, r={rad})", cand_lib, ev))

            # ---- WAKE POOL B: Macroscopic Linear-Average Order1 (w=1) & Order2 (w=2, lag=1) ----
            if self.allow_composition_macro and rd <= 5:
                has_w1_lin = any(isinstance(o, Order1Factor) and o.mode == "linear_avg" and o.width == 1 for o in self.library)
                has_w2_lin = any(isinstance(o, Order2Factor) and o.mode == "linear_avg" and o.width == 2 for o in self.library)
                max_rad = max(self.pool_radii)
                if not has_w1_lin:
                    w1_macro = self.rng.normal(0.0, 0.2, size=(a_sz, 1)).astype(np.float32)
                    w1_p, _, _ = polish_order1_operator(
                        w1_macro, x_tr, y_tr_t, n_bins, "linear_avg", max_rad,
                        involution=self.involution, steps=35, lr=0.08,
                        base_eta_tr=base_eta_t, link=self.link, sample_weights=adv_w_t, auto_trim=False,
                    )
                    op_m1 = Order1Factor(
                        op_id=self._next_id("O1_macro"),
                        w1=w1_p, beta=1.0, mu=0.0,
                        mode="linear_avg", pool_radius_bins=max_rad,
                        origin="macro_order1_linear",
                        upgraded_to_order2=True,
                    )
                    cand_lib = self.library + [op_m1]
                    ev = self._score_candidate_library(cand_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"ADD_MACRO_ORDER1({op_m1.op_id}, lin, w=1, r={max_rad})", cand_lib, ev))
                if not has_w2_lin:
                    base_o1 = Order1Factor(
                        op_id=self._next_id("O2_macro"),
                        w1=np.zeros((a_sz, 2), dtype=np.float32),
                        beta=1.0, mu=0.0, mode="linear_avg", pool_radius_bins=max_rad,
                    )
                    res_target_t = torch.from_numpy(raw_res).to(x_tr.device)
                    w1_p, w2_p, _, _ = polish_order2_operator(
                        base_o1, lag=1, active_pairs=(0,), x_tr=x_tr, target_res_tr=res_target_t,
                        n_bins=n_bins, involution=self.involution, x_pair_cache=cache_tr, steps=45, lr=0.08
                    )
                    op_m2 = Order2Factor(
                        op_id=base_o1.op_id, w1=w1_p, w2=w2_p, lag=1, active_pairs=(0,),
                        beta=1.0, mu=0.0, mode="linear_avg", pool_radius_bins=max_rad,
                        origin="macro_order2_linear",
                    )
                    cand_lib = self.library + [op_m2]
                    ev = self._score_candidate_library(cand_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"ADD_MACRO_ORDER2({op_m2.op_id}, lin, w=2, lag=1, r={max_rad})", cand_lib, ev))

            # ---- WAKE POOL C: 2nd-Order Residual Epistasis-Triggered Order1 -> Order2(lag) Upgrade ----
            for idx, op in enumerate(self.library):
                if not isinstance(op, Order1Factor) or op.upgraded_to_order2 or op.width < 3 or op.mode != "boltzmann":
                    continue
                epi = probe_second_order_epistasis(
                    f_ai=f_ai, x_tr=x_tr, op=op, n_bins=n_bins,
                    max_lag=self.max_lag, n_patches=48, involution=self.involution,
                    op_baseline_fn=_cur_g_fn,
                )
                mean_1st_e = float(epi["mean_1st_order"]) + 1e-8
                lag_profiles = epi.get("lag_profiles", {})
                # Evaluate EVERY lag whose 2nd-order epistasis passes threshold and let Val MDL choose!
                other_ops = [o for j, o in enumerate(self.library) if j != idx and not isinstance(o, PairwiseComposition)]
                if other_ops:
                    ev_other = self._score_candidate_library(other_ops, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    part_res = torch.from_numpy((y_tr - ev_other["p_tr"]).astype(np.float32)).to(x_tr.device)
                else:
                    part_res = torch.from_numpy((y_tr - y_tr.mean()).astype(np.float32)).to(x_tr.device)

                for cand_lag, prof in lag_profiles.items():
                    if len(prof) == 0:
                        continue
                    pk_e = float(np.max(prof))
                    lag_ratio = pk_e / mean_1st_e
                    if lag_ratio < self.epistasis_ratio_thresh:
                        continue
                    n_sel = min(self.max_active_pairs, len(prof))
                    top_p = sorted(int(i) for i in np.argsort(prof)[-n_sel:])
                    act_pairs = tuple(p_i for p_i in top_p if float(prof[p_i]) >= 0.35 * pk_e)
                    if not act_pairs:
                        act_pairs = (int(np.argmax(prof)),)

                    w1_u, w2_u, beta_u, mu_u = polish_order2_operator(
                        op, lag=int(cand_lag), active_pairs=act_pairs, x_tr=x_tr, target_res_tr=part_res,
                        n_bins=n_bins, involution=self.involution, x_pair_cache=cache_tr,
                        steps=int(self.polish_steps * 1.4)
                    )
                    op_up = Order2Factor(
                        op_id=op.op_id,  # preserves op_id so existing compositions stay valid!
                        w1=w1_u, w2=w2_u, lag=int(cand_lag), active_pairs=act_pairs,
                        beta=beta_u, mu=mu_u, mode=op.mode, pool_radius_bins=op.pool_radius_bins,
                        origin=f"epistasis_upgrade(lag={cand_lag},ratio={lag_ratio:.2f})",
                        epistasis_spectrum=epi["lag_peak"],
                    )
                    cand_lib = list(self.library)
                    cand_lib[idx] = op_up
                    ev = self._score_candidate_library(cand_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append(
                        (f"UPGRADE_ORDER2({op.op_id}, lag={cand_lag}, pairs={act_pairs}, epi={lag_ratio:.2f})", cand_lib, ev)
                    )

            # ---- WAKE POOL D: PairwiseComposition(A_a, A_b, bin_offset) ----
            base_ops = [o for o in self.library if not isinstance(o, PairwiseComposition)]
            existing_comps = {
                (o.parent_a, o.parent_b, o.bin_offset)
                for o in self.library if isinstance(o, PairwiseComposition)
            }
            if len(base_ops) >= 2:
                _, phi_tr_map = self._eval_library_matrix(self.library, x_tr, n_bins, cache_tr)
                offsets = (0, 1, 2) if n_bins > 3 else (0,)
                best_comp_score, best_comp_spec = 0.0, None
                r_flat = (0.7 * delta_adv + 0.3 * raw_res).ravel()
                r_c = r_flat - r_flat.mean()
                r_nrm = float(np.linalg.norm(r_c)) + 1e-8
                for ia in range(len(base_ops)):
                    for ib in range(ia, len(base_ops)):
                        oa, ob = base_ops[ia], base_ops[ib]
                        for off in offsets:
                            if ia == ib and off == 0:
                                continue
                            if (oa.op_id, ob.op_id, off) in existing_comps:
                                continue
                            prod = eval_composition(phi_tr_map[oa.op_id], phi_tr_map[ob.op_id], off).reshape(-1).cpu().numpy()
                            p_c = prod - prod.mean()
                            p_nrm = float(np.linalg.norm(p_c)) + 1e-8
                            corr = abs(float(np.dot(p_c, r_c) / (p_nrm * r_nrm)))
                            if corr > best_comp_score:
                                best_comp_score = corr
                                best_comp_spec = (oa.op_id, ob.op_id, off)
                if best_comp_spec is not None and best_comp_score > 0.03:
                    pa, pb, off = best_comp_spec
                    op_c = PairwiseComposition(
                        op_id=self._next_id("COMP"), parent_a=pa, parent_b=pb, bin_offset=off
                    )
                    cand_lib = self.library + [op_c]
                    ev = self._score_candidate_library(cand_lib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"COMPOSE({pa} x {pb}, off={off})", cand_lib, ev))

            # Select best candidate strictly by Validation Two-Part MDL!
            if not candidates:
                if verbose:
                    print(f"  [Round {rd:2d}] No candidates generated — stopping.", flush=True)
                break
            candidates.sort(key=lambda t: t[2]["mdl_total_bits"])
            best_desc, best_lib, best_ev = candidates[0]
            mdl_gain = cur_eval["mdl_total_bits"] - best_ev["mdl_total_bits"]

            if mdl_gain >= self.min_mdl_gain_bits:
                # If an Order1 was upgraded to Order2, mark any rejected upgrades? No, only mark accepted ones
                self.library = best_lib
                cur_eval = self._score_candidate_library(
                    self.library, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, x_te, y_te, cache_te
                )
                gate = "ACCEPT"
            else:
                gate = "REJECT_MDL"

            sleep_actions: list[str] = []
            if gate == "ACCEPT" and (rd % sleep_every == 0 or rd == n_rounds):
                cur_eval, sleep_actions = self._sleep_refactor(
                    x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, cur_eval, verbose=verbose
                )
                if x_te is not None:
                    cur_eval = self._score_candidate_library(
                        self.library, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, x_te, y_te, cache_te
                    )

            row = {
                "round": rd,
                "gate": gate,
                "action": best_desc,
                "mdl_gain_bits": round(float(mdl_gain), 2),
                "sleep_actions": sleep_actions,
                "n_ops": len(self.library),
                "val_r": round(cur_eval["r_va"], 4),
                "val_mse": round(cur_eval["mse_va"], 6),
                "val_mdl_bits": round(cur_eval["mdl_total_bits"], 2),
                "l_data_bits": round(cur_eval["l_data_bits"], 2),
                "l_model_bits": round(cur_eval["l_model_bits"], 2),
                "effective_params": cur_eval["effective_params"],
                "test_r": round(cur_eval["r_te"], 4) if "r_te" in cur_eval else None,
                "test_mse": round(cur_eval["mse_te"], 6) if "mse_te" in cur_eval else None,
            }
            self.history.append(row)
            if verbose:
                te_s = f" | test_r={cur_eval['r_te']:.4f}" if "r_te" in cur_eval else ""
                print(
                    f"  [Round {rd:2d}] {gate:10s} {best_desc:48s} | ΔMDL={-mdl_gain:+7.1f}b | "
                    f"ops={len(self.library):2d} ({cur_eval['effective_params']:3d}p) | "
                    f"val_r={cur_eval['r_va']:.4f} MDL={cur_eval['mdl_total_bits']:.1f}b{te_s}",
                    flush=True,
                )
            if gate == "REJECT_MDL":
                # Also run one final Sleep pass before stopping
                cur_eval, final_sleep = self._sleep_refactor(
                    x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, cur_eval, verbose=verbose
                )
                if final_sleep and x_te is not None:
                    cur_eval = self._score_candidate_library(
                        self.library, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, x_te, y_te, cache_te
                    )
                break

        # Final complementary synergy ensemble with f_AI (weights fit strictly on val!)
        synergy = {}
        if x_te is not None and y_te is not None and y_ai_te is not None:
            alphas = np.linspace(0.0, 1.0, 41)
            va_mses = [float(np.mean((y_va - (a * cur_eval["p_va"] + (1.0 - a) * y_ai_va)) ** 2)) for a in alphas]
            a_best = float(alphas[int(np.argmin(va_mses))])
            ens_te = a_best * cur_eval["p_te"] + (1.0 - a_best) * y_ai_te
            synergy = {
                "alpha_G_val": round(a_best, 3),
                "test_r": round(float(np.corrcoef(y_te.ravel(), ens_te.ravel())[0, 1]), 4),
                "test_mse": round(float(np.mean((y_te - ens_te) ** 2)), 6),
            }

        return {
            "ai_val_r": round(ai_r_va, 4),
            "ai_val_mse": round(ai_mse_va, 6),
            "ai_test_r": round(ai_r_te, 4) if ai_r_te is not None else None,
            "ai_test_mse": round(ai_mse_te, 6) if ai_mse_te is not None else None,
            "final_eval": {k: v for k, v in cur_eval.items() if k not in ("p_tr", "p_va", "p_te", "w_std")},
            "head_weights_std": [round(float(x), 4) for x in cur_eval["w_std"]],
            "synergy_ensemble": synergy,
            "history": self.history,
            "library_summary": [
                {
                    "op_id": op.op_id,
                    "type": type(op).__name__,
                    "origin": op.origin,
                    "effective_params": op.effective_params(),
                    **(
                        {"width": op.width, "mode": op.mode, "beta": round(op.beta, 3), "mu": round(op.mu, 3), "pool_radius": op.pool_radius_bins}
                        if isinstance(op, Order1Factor)
                        else (
                            {
                                "width": op.width, "lag": op.lag, "active_pairs": list(op.active_pairs),
                                "mode": op.mode, "beta": round(op.beta, 3), "mu": round(op.mu, 3),
                                "pool_radius": op.pool_radius_bins, "epistasis_spectrum": op.epistasis_spectrum,
                            }
                            if isinstance(op, Order2Factor)
                            else {"parent_a": op.parent_a, "parent_b": op.parent_b, "bin_offset": op.bin_offset}
                        )
                    ),
                }
                for op in self.library
            ],
        }
