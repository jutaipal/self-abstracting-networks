"""Scale 2 — Hierarchical FQW on Coarse-Grained Averages + `autoseed_graph` Edit-Graph Local Maxima.

Two universal scaling bridges between flat Scale-1 FQW-JTH and large/deep problems:
  1. **Huddinge-1 Edit-Graph Local Maxima (`select_edit_local_maxima`):**
     Inspired by `autoseed_graph` (Nitta et al. 2015 / `autoseed_graph`): given scored candidate
     operators or skeletons and a 1-edit adjacency relation (1 primitive swap, 1 shift, or
     1 edge/node edit), keep ONLY strict local maxima — deduplicating near-copies with zero
     clustering or arbitrary similarity thresholds!
  2. **Hierarchical Level-2 FQW on Level-1 Pooled Averages (`Level2CoarseGrainer` &
     `run_hierarchical_fqw_round`):**
     Extracts spatial activation maps from K accepted Level-1 operators (shape `(B, K, L_fine)`),
     coarse-grains them by spatial average/max pooling (`pool_stride`, e.g. 4 or 8) into a
     compact Level-2 tensor `Z_L2` of shape `(B, K, L_coarse)`, and runs the exact same small
     `FQW-JTH` engine (or pairwise cross-channel composition) on `Z_L2`!
     This turns mesoscale dimers, cooperative syntax, and motifs-of-motifs on long sequences
     back into tiny objects that exact FQW solves in milliseconds!
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fqw_engine import FQWSkeleton, discover_abstraction_fqw


def skeleton_edit_distance(a: FQWSkeleton, b: FQWSkeleton) -> int:
    """Hamming / Huddinge-1 edit distance between two FQW structural skeletons."""
    return int(
        (a.symmetry != b.symmetry)
        + (a.scope != b.scope)
        + (a.pooling != b.pooling)
        + (a.gate != b.gate)
    )


def select_edit_local_maxima(
    scored_items: list[tuple[float, object]],
    dist_fn,
    max_edit: int = 1,
) -> list[tuple[float, object]]:
    """`autoseed_graph`-inspired threshold-free deduplication via edit-graph local maxima.

    Keeps an item `(score_i, obj_i)` iff no neighbor within `1 <= dist_fn(obj_i, obj_j) <= max_edit`
    has a strictly higher score (breaking exact ties by keeping the first in list order).
    """
    ordered = sorted(scored_items, key=lambda x: -float(x[0]))
    peaks = []
    for idx_i, (sc_i, obj_i) in enumerate(ordered):
        dominated = False
        for idx_j, (sc_j, obj_j) in enumerate(ordered):
            if idx_i == idx_j:
                continue
            d = dist_fn(obj_i, obj_j)
            if 1 <= d <= max_edit:
                if sc_j > sc_i or (sc_j == sc_i and idx_j < idx_i):
                    dominated = True
                    break
        if not dominated:
            peaks.append((sc_i, obj_i))
    return peaks


def extract_term_spatial_map(module: nn.Module, X: torch.Tensor) -> torch.Tensor:
    """Extract a differentiable spatial activation map `(B, L_out)` from ANY Level-1 term
    (`FQWOperator`, `SoftAnchoredPWMModule`, `GrandCanonicalOrder1Module`, or generic module).
    """
    # 1. Explicit `.spatial_map(X)` if provided (e.g. GrandCanonicalOrder1Module)
    if hasattr(module, "spatial_map") and callable(module.spatial_map):
        m = module.spatial_map(X)
        return m.squeeze(1) if m.ndim == 3 else m

    # 2. SoftAnchoredPWMModule (`W_prior + delta_W`)
    if hasattr(module, "W_prior") and hasattr(module, "delta_W"):
        W = module.W_prior + module.delta_W
        Wc = W - W.mean(dim=1, keepdim=True)
        s_fwd = F.conv1d(X, Wc).squeeze(1)
        if not getattr(module, "stranded", False):
            s_rev = F.conv1d(X, torch.flip(Wc, dims=[1, 2])).squeeze(1)
            return torch.maximum(s_fwd, s_rev)
        return s_fwd

    # 3. FQWOperator with local kernel `W_loc`
    if hasattr(module, "W_loc"):
        Wc = module.W_loc - module.W_loc.mean(dim=1, keepdim=True)
        s_fwd = F.conv1d(X, Wc)  # (B, K, L_w)
        if getattr(module, "sk", None) is not None and module.sk.symmetry == "shift_flip":
            s_rev = F.conv1d(X, torch.flip(Wc, dims=[1, 2]))
            s_best = torch.maximum(s_fwd, s_rev)
        else:
            s_best = s_fwd
        return s_best.mean(dim=1)  # (B, L_w)

    # 4. FQWOperator / EKI with positional matrix `W_pos` or `ddg`
    for attr in ("W_pos", "ddg", "ddg_f"):
        if hasattr(module, attr):
            W = getattr(module, attr)
            return (X * W[None, :, :]).sum(dim=1)  # (B, L)

    # 5. Fallback: broadcast scalar output uniformly across L
    y = module(X).squeeze(-1)
    return y.unsqueeze(-1).expand(X.shape[0], X.shape[2])


class Level2CoarseGrainer(nn.Module):
    """Pools K Level-1 spatial activation maps into a compact coarse tensor `Z_L2: (B, K, L_coarse)`."""

    def __init__(self, level1_terms: list[nn.Module], pool_stride: int = 4, pool_mode: str = "avg_and_peak"):
        super().__init__()
        self.level1_terms = nn.ModuleList(level1_terms)
        self.pool_stride = max(1, int(pool_stride))
        self.pool_mode = pool_mode

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        maps = []
        min_L = None
        for m in self.level1_terms:
            sm = extract_term_spatial_map(m, X)  # (B, L_m)
            min_L = sm.shape[-1] if min_L is None else min(min_L, sm.shape[-1])
            maps.append(sm)
        # Align lengths cleanly and pool into coarse bins
        aligned = torch.stack([m[:, :min_L] for m in maps], dim=1)  # (B, K, min_L)
        if self.pool_stride > 1 and min_L >= 2 * self.pool_stride:
            if self.pool_mode == "avg":
                coarse = F.avg_pool1d(aligned, kernel_size=self.pool_stride, stride=self.pool_stride)
            elif self.pool_mode == "max":
                coarse = F.max_pool1d(aligned, kernel_size=self.pool_stride, stride=self.pool_stride)
            else:
                # Soft peak-preserving coarse average (0.5 * avg + 0.5 * max) -> preserves both density & sharp hits!
                c_avg = F.avg_pool1d(aligned, kernel_size=self.pool_stride, stride=self.pool_stride)
                c_max = F.max_pool1d(aligned, kernel_size=self.pool_stride, stride=self.pool_stride)
                coarse = 0.5 * (c_avg + c_max)
        else:
            coarse = aligned
        # Normalize each channel smoothly so Level-2 operators stay well-conditioned
        c_std = coarse.std(dim=(0, 2), keepdim=True).clamp(min=1e-4)
        c_mean = coarse.mean(dim=(0, 2), keepdim=True)
        return (coarse - c_mean) / c_std


class HierarchicalLevel2Wrapper(nn.Module):
    """Wraps a fitted Level-2 operator (operating on coarse `Z_L2`) so it takes raw `X` directly."""

    def __init__(self, coarse_grainer: Level2CoarseGrainer, level2_op: nn.Module):
        super().__init__()
        self.coarse_grainer = coarse_grainer
        self.level2_op = level2_op

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            Z = self.coarse_grainer(X)
        return self.level2_op(Z)


class CoarsePairwiseCompositionOp(nn.Module):
    """Level-2 Pairwise Composition on pooled Level-1 channels `Z_L2: (B, K, L_c)`.

    Directly captures cooperative dimers, AND-gates, and offset spacing between ANY pair
    of already-discovered Level-1 abstractions `(a, b)` at coarse offsets `d in {0, 1, ..., max_off}`!
    """

    def __init__(self, K: int, max_offset: int = 3):
        super().__init__()
        self.K = int(K)
        self.max_offset = int(max_offset)
        self.pairs = [(a, b) for a in range(K) for b in range(a, K)]
        n_p = len(self.pairs)
        self.w_global_prod = nn.Parameter(torch.zeros(n_p))
        self.w_local_off = nn.Parameter(torch.zeros(n_p, self.max_offset + 1))
        self.out_bias = nn.Parameter(torch.zeros(1))

    def param_count(self) -> int:
        with torch.no_grad():
            g_act = int((self.w_global_prod.abs() > 0.02).sum().item())
            l_act = int((self.w_local_off.abs() > 0.02).sum().item())
        return max(2, g_act + l_act + 1)

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        # Z: (B, K, L_c) -> positive-rectified coarse occupancies
        Za = F.softplus(Z)
        z_max = Za.max(dim=-1).values  # (B, K) global presence per Level-1 abstraction
        out = torch.zeros(Z.shape[0], device=Z.device, dtype=Z.dtype) + self.out_bias
        L_c = Z.shape[-1]
        for idx, (a, b) in enumerate(self.pairs):
            # Global co-occurrence / AND cooperativity
            out = out + self.w_global_prod[idx] * (z_max[:, a] * z_max[:, b])
            # Offset-specific local spacing cooperativity
            for d in range(min(self.max_offset + 1, L_c)):
                if d == 0:
                    c_d = (Za[:, a, :] * Za[:, b, :]).max(dim=-1).values
                else:
                    c_fwd = (Za[:, a, :-d] * Za[:, b, d:]).max(dim=-1).values
                    c_rev = (Za[:, b, :-d] * Za[:, a, d:]).max(dim=-1).values
                    c_d = 0.5 * (c_fwd + c_rev)
                out = out + self.w_local_off[idx, d] * c_d
        return out


def run_hierarchical_fqw_round(
    level1_terms: list[nn.Module],
    X_tr: torch.Tensor,
    res_tr: torch.Tensor,
    X_va: torch.Tensor,
    res_va: torch.Tensor,
    weights_tr: torch.Tensor | None = None,
    pool_stride: int = 4,
    steps: int = 200,
    seed: int = 0,
) -> dict | None:
    """Scale 2: Run Hierarchical FQW + Pairwise Composition on coarse-grained Level-1 averages `Z_L2`.

    Tests BOTH:
      (a) Coarse Pairwise Composition (`CoarsePairwiseCompositionOp` over all K Level-1 pairs & offsets),
      (b) Level-2 `FQW-JTH` (fast) directly on the compressed tensor `Z_L2` (when L_coarse >= 6)!
    Returns the strictly better candidate by held-out prequential MDL wrapped to accept raw `X`.
    """
    if len(level1_terms) < 1:
        return None
    dev = X_tr.device
    N_tr = X_tr.shape[0]
    w_t = (
        torch.ones(N_tr, device=dev) / float(N_tr)
        if weights_tr is None
        else (weights_tr / torch.clamp(weights_tr.sum(), min=1e-9))
    )
    y_var_va = max(float(torch.var(res_va).item()), 1e-8)

    grainer = Level2CoarseGrainer(level1_terms, pool_stride=pool_stride, pool_mode="avg_and_peak").to(dev)
    with torch.no_grad():
        Z_tr = grainer(X_tr)
        Z_va = grainer(X_va)

    K, L_c = Z_tr.shape[1], Z_tr.shape[2]
    candidates = []

    # Candidate A: Coarse Pairwise Composition (co-occurrence + local offset syntax over Level-1 averages)
    torch.manual_seed(seed)
    comp_op = CoarsePairwiseCompositionOp(K=K, max_offset=min(4, max(1, L_c // 2))).to(dev)
    opt = torch.optim.Adam(comp_op.parameters(), lr=0.06)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = comp_op(Z_tr)
        l1 = 1e-3 * (comp_op.w_global_prod.abs().mean() + comp_op.w_local_off.abs().mean())
        loss = (w_t * ((pred - res_tr) ** 2)).sum() + l1
        loss.backward()
        opt.step()
    comp_op.eval()
    with torch.no_grad():
        va_p = comp_op(Z_va)
        vmse = float(torch.mean((va_p - res_va) ** 2).item())
        vr2 = 1.0 - vmse / y_var_va
        nll = 0.5 * math.log2(2.0 * math.pi * math.e * max(vmse, 1e-6))
        k_eff = comp_op.param_count()
        pbits = (0.25 * k_eff) / float(N_tr)
    candidates.append({
        "name": f"HierL2_CoarsePairComp(K={K},Lc={L_c})",
        "source": "FQW-JTH:hierarchical_L2",
        "model": HierarchicalLevel2Wrapper(grainer, comp_op),
        "val_mse": round(vmse, 5),
        "val_r2": round(vr2, 4),
        "nll_bits": round(nll, 4),
        "k_eff": int(k_eff),
        "param_bits": round(pbits, 4),
        "mdl_bits": round(nll + pbits, 4),
        "extracted_pfm": None,
    })

    # Candidate B: Full Level-2 FQW-JTH on coarse tensor `Z_L2` (if spatial length L_c >= 6)
    if L_c >= 6:
        # Lightweight smooth surrogate on Z_tr -> res_tr to guide Level-2 Jacobian/Hessian triage!
        torch.manual_seed(seed + 1)
        surr = nn.Sequential(
            nn.Conv1d(K, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(16 * L_c, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        ).to(dev)
        opt_s = torch.optim.Adam(surr.parameters(), lr=1e-2)
        for _ in range(80):
            opt_s.zero_grad(set_to_none=True)
            F.mse_loss(surr(Z_tr).squeeze(-1), res_tr).backward()
            opt_s.step()
        surr.eval()
        fqw_l2 = discover_abstraction_fqw(
            lambda z: surr(z).squeeze(-1),
            Z_tr, res_tr, Z_va, res_va,
            weights_tr=None if weights_tr is None else weights_tr.detach().cpu().numpy(),
            local_w=min(4, L_c // 2),
            fqw_tier="fast",
            seed=seed + 2,
        )
        w2 = fqw_l2["winner"]
        candidates.append({
            "name": f"HierL2_FQW({w2['name']})",
            "source": "FQW-JTH:hierarchical_L2",
            "model": HierarchicalLevel2Wrapper(grainer, w2["model"]),
            "val_mse": w2["val_mse"],
            "val_r2": w2["val_r2"],
            "nll_bits": w2["nll_bits"],
            "k_eff": int(w2["k_eff"]),
            "param_bits": w2["param_bits"],
            "mdl_bits": w2["mdl_bits"],
            "extracted_pfm": None,
        })

    candidates.sort(key=lambda d: d["mdl_bits"])
    return candidates[0]
