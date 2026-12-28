"""Finite Quotiented Wolfram (FQW) + Local Jacobian/Hessian Abstraction Discovery Engine.

End-to-end domain-agnostic pipeline with ZERO biology or PWM hardcoding:
  1. **Syntactic Enumeration:** Generates the Cartesian product of small differentiable
     tensor operators `(symmetry, scope, pooling, gate)` over inputs X in R^{B x C x L}:
       - symmetry in {"none", "shift", "shift_flip", "perm"}
       - scope    in {"w1", "local_w", "pairwise", "global"}
       - pooling  in {"sum", "mean", "max", "boltzmann_lse"}
       - gate     in {"identity", "sigmoid"}
     -> 4 x 4 x 4 x 2 = 128 syntactic operator tuples.
  2. **Behavioral Equivalence Quotienting (Finite Quotiented Wolfram):**
     Instantiates every syntactic tuple with deterministic shared probe parameters and
     collapses behaviorally identical operators (|corr| >= 0.999 up to affine gauge on a
     finite probe set) into the minimal canonical quotient catalog Q << 128.
  3. **Local Jacobian & Hessian Geometry Triage:**
     Profiles the trained black box f_AI(X) via `profile_blackbox_geometry` (locality,
     shift equivariance, flip invariance, cross-position Hessian interaction ratio,
     off-diagonal rank-1 fit, Hessian sparsity) and ranks the Q quotiented skeletons.
  4. **Continuous Parameter Fitting + MDL Selection:**
     Fits continuous parameters inside each top-K surviving FQW skeleton via Adam on
     train split (optionally weighted by continuous AI-advantage w_adv), evaluates
     held-out validation/test R^2, NLL, and two-part MDL bits/sample, and returns the
     MDL-optimal discovered abstraction + its extracted interpretable weight matrix!
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .abstraction_discovery import profile_blackbox_geometry, quotient_operator_catalog


SYMMETRIES = ("none", "shift", "shift_flip", "perm")
SCOPES = ("w1", "local_w", "pairwise", "global")
SCOPES_EXPANDED = ("w1", "local_w", "local_multi", "local_adm", "pairwise", "global")
POOLINGS = ("sum", "mean", "max", "boltzmann_lse")
GATES = ("identity", "sigmoid", "product_sigmoid")

# Compute-budget presets for FQW-JTH ("fast" for large/slow tasks, "standard", "expanded" matrix)
FQW_TIER_CONFIGS = {
    "fast": {
        "scopes": SCOPES,
        "top_k_skeletons": 3,
        "n_restarts": 3,
        "steps": 180,
        "n_hess_samples": 12,
        "n_hess_pairs": 10,
    },
    "standard": {
        "scopes": SCOPES,
        "top_k_skeletons": 5,
        "n_restarts": 4,
        "steps": 240,
        "n_hess_samples": 24,
        "n_hess_pairs": 12,
    },
    "expanded": {
        "scopes": SCOPES_EXPANDED,
        "top_k_skeletons": 7,
        "n_restarts": 5,
        "steps": 260,
        "n_hess_samples": 24,
        "n_hess_pairs": 14,
    },
}


@dataclass(frozen=True)
class FQWSkeleton:
    symmetry: str
    scope: str
    pooling: str
    gate: str

    @property
    def name(self) -> str:
        return f"{self.symmetry}|{self.scope}|{self.pooling}|{self.gate}"


class FQWOperator(nn.Module):
    """Generic differentiable PyTorch realization of ANY (symmetry, scope, pooling, gate) tuple.

    Contains zero domain-specific names or biological assumptions:
      - `scope='w1'`      : kernel width 1 (pointwise per-channel linear score)
      - `scope='local_w'` : contiguous local window of width `local_w` (e.g. 8)
      - `scope='pairwise'`: pointwise linear + sparse/low-rank cross-position 2nd-order coupling
      - `scope='global'`  : full-sequence linear projection (C x L)
    """

    def __init__(
        self,
        sk: FQWSkeleton,
        C: int,
        L: int,
        local_w: int = 8,
        n_filters: int = 1,
        pair_rank: int = 4,
        active_pairs: list[tuple[int, int]] | None = None,
    ):
        super().__init__()
        self.sk = sk
        self.C = int(C)
        self.L = int(L)
        self.local_w = min(int(local_w), L)
        self.n_filters = int(n_filters)
        self.pair_rank = int(pair_rank)
        self.active_pairs = list(active_pairs) if active_pairs else []

        # Effective parameterization determined purely by (symmetry, scope)
        if sk.scope == "pairwise":
            self.w_add = nn.Parameter(torch.randn(C, L) * 0.05)
            if self.active_pairs:
                # Sparse Hessian-localized pairwise tensors J_{p} in R^{C x C} (zero dense overfitting!)
                self.J_sparse = nn.Parameter(torch.randn(len(self.active_pairs), C, C) * 0.05)
            else:
                self.U = nn.Parameter(torch.randn(pair_rank, C, L) * 0.05)
                self.V = nn.Parameter(torch.randn(pair_rank, C, L) * 0.05)
            self.pair_scale = nn.Parameter(torch.ones(1))
        elif sk.scope == "global" or (sk.symmetry == "none" and sk.scope in ("w1", "local_w")):
            # Position-specific (no translation sharing); 2 channels for Twin-Boltzmann product_sigmoid!
            if sk.gate == "product_sigmoid":
                self.W_pos = nn.Parameter(torch.randn(2, C, L) * 0.05)
                self.out_scale = nn.Parameter(torch.ones(2))
                self.out_bias = nn.Parameter(torch.tensor([1.0, 0.5]))
            else:
                self.W_pos = nn.Parameter(torch.randn(C, L) * 0.05)
        elif sk.symmetry == "perm":
            # Full position-permutation invariance -> single channel vector (C,) shared across all L!
            if sk.gate == "product_sigmoid":
                self.w_ch = nn.Parameter(torch.randn(2, C) * 0.1)
                self.out_scale = nn.Parameter(torch.ones(2))
                self.out_bias = nn.Parameter(torch.tensor([1.0, 0.5]))
            else:
                self.w_ch = nn.Parameter(torch.randn(C) * 0.1)
        elif sk.scope == "local_multi":
            # Expanded matrix: multi-filter (2-motif) lateral Boltzmann competition
            self.kw = self.local_w
            self.W_loc = nn.Parameter(torch.randn(max(2, n_filters), C, self.kw) * 0.15)
            self.b_loc = nn.Parameter(torch.zeros(max(2, n_filters)))
            self.w_mix = nn.Parameter(torch.ones(max(2, n_filters)))
        elif sk.scope == "local_adm":
            # Expanded matrix: 1st-order local window + adjacent-position dinucleotide/pair coupling!
            self.kw = self.local_w
            self.W_loc = nn.Parameter(torch.randn(1, C, self.kw) * 0.15)
            self.W_adj = nn.Parameter(torch.randn(1, C * C, max(1, self.kw - 1)) * 0.05)
            self.b_loc = nn.Parameter(torch.zeros(1))
        else:
            # Translation-equivariant ("shift" or "shift_flip") local kernel of width 1 or local_w
            kw = 1 if sk.scope == "w1" else self.local_w
            self.kw = kw
            n_f_eff = max(2, n_filters) if sk.gate == "product_sigmoid" else n_filters
            self.W_loc = nn.Parameter(torch.randn(n_f_eff, C, kw) * 0.15)
            self.b_loc = nn.Parameter(torch.zeros(n_f_eff))

        # Scalar readout affine parameters + learnable inverse temperature + affine range for sigmoid gates
        if not hasattr(self, "out_scale"):
            self.out_scale = nn.Parameter(torch.ones(1))
        if not hasattr(self, "out_bias"):
            self.out_bias = nn.Parameter(torch.zeros(1))
        self.log_beta = nn.Parameter(torch.tensor(math.log(2.5)))
        if sk.gate in ("sigmoid", "product_sigmoid"):
            self.gate_scale = nn.Parameter(torch.ones(1))
            self.gate_shift = nn.Parameter(torch.zeros(1))

    def param_count(self) -> int:
        # Count genuinely active effective parameters (excluding trivial gauge degrees of freedom)
        sk = self.sk
        if sk.scope == "pairwise":
            if self.active_pairs:
                return len(self.active_pairs) * (self.C * self.C) + (self.C - 1) * self.L + 2
            # Estimate active parameters via thresholded magnitude (L1-induced sparsity on U, V)
            with torch.no_grad():
                u_n = (self.U ** 2).sum(dim=1)  # (R, L)
                v_n = (self.V ** 2).sum(dim=1)
                thr_u = 0.05 * float(u_n.max().item() + 1e-8)
                thr_v = 0.05 * float(v_n.max().item() + 1e-8)
                n_act_uv = int(((u_n > thr_u).sum() + (v_n > thr_v).sum()).item()) * self.C
                w_n = (self.w_add ** 2).sum(dim=0)
                n_act_add = int((w_n > 0.02 * float(w_n.max().item() + 1e-8)).sum().item()) * (self.C - 1)
            return max(4, n_act_add + n_act_uv + 2)
        if sk.scope == "global" or (sk.symmetry == "none" and sk.scope in ("w1", "local_w")):
            with torch.no_grad():
                thr = 0.03 * float(self.W_pos.abs().max().item() + 1e-8)
                n_act = int((self.W_pos.abs() > thr).sum().item())
            return max(4, n_act + (4 if sk.gate == "product_sigmoid" else 2))
        if sk.symmetry == "perm":
            return (2 * (self.C - 1) + 4) if sk.gate == "product_sigmoid" else ((self.C - 1) + 2)
        if sk.scope == "local_multi":
            K_m = self.W_loc.shape[0]
            return K_m * ((self.C - 1) * self.kw + 2) + 2
        if sk.scope == "local_adm":
            return (self.C - 1) * self.kw + (self.C - 1) * (self.C - 1) * max(1, self.kw - 1) + 3
        # Translation-equivariant local kernel (C-1 gauge-fixed per position * kw * n_filters)
        return self.W_loc.shape[0] * ((self.C - 1) * self.kw + 1) + 2

    def _pool(self, s: torch.Tensor, beta_override: float | None = None) -> torch.Tensor:
        # s: (B, K, M) -> (B, K)
        p = self.sk.pooling
        if p == "sum":
            return s.sum(dim=-1)
        if p == "mean":
            return s.mean(dim=-1)
        if p == "max":
            return s.max(dim=-1).values
        # boltzmann_lse: smooth free-energy pooling (1/beta) * logsumexp(beta * s)
        beta = beta_override if beta_override is not None else float(torch.clamp(self.log_beta.exp(), 0.5, 6.0).item())
        return (1.0 / beta) * torch.logsumexp(beta * s, dim=-1)

    def forward(self, X: torch.Tensor, beta_override: float | None = None) -> torch.Tensor:
        sk = self.sk
        if sk.scope == "pairwise":
            # X: (B, C, L)
            add_term = (X * self.w_add[None, :, :]).sum(dim=(1, 2))
            if self.active_pairs:
                cross = torch.zeros(X.shape[0], device=X.device, dtype=X.dtype)
                for p_idx, (i_p, j_p) in enumerate(self.active_pairs):
                    cross = cross + torch.einsum("bc,cd,bd->b", X[:, :, i_p], self.J_sparse[p_idx], X[:, :, j_p])
            else:
                # Cross-position bilinear terms: sum_r (sum_i <U_ri, X_i> * sum_j <V_rj, X_j> - sum_i <U_ri, X_i><V_ri, X_i>)
                u_pos = torch.einsum("bcl,rcl->brl", X, self.U)  # (B, R, L)
                v_pos = torch.einsum("bcl,rcl->brl", X, self.V)  # (B, R, L)
                cross = (u_pos.sum(dim=-1) * v_pos.sum(dim=-1) - (u_pos * v_pos).sum(dim=-1)).sum(dim=-1)
            raw = add_term + self.pair_scale * cross
        elif sk.scope == "global" or (sk.symmetry == "none" and sk.scope in ("w1", "local_w")):
            if sk.gate == "product_sigmoid":
                # Twin-Boltzmann (e.g. 3-state fold * bind): two positional energy channels (B, 2, L)
                s = torch.einsum("bcl,kcl->bkl", X, self.W_pos)  # (B, 2, L)
                pooled2 = self._pool(s, beta_override=beta_override)  # (B, 2)
                z2 = torch.clamp(pooled2 * self.out_scale[None, :] + self.out_bias[None, :], -10.0, 10.0)
                return self.gate_scale * (torch.sigmoid(z2[:, 0]) * torch.sigmoid(z2[:, 1])) + self.gate_shift
            # Position-specific (works for both one-hot AND general continuous tensors!)
            s = (X * self.W_pos[None, :, :]).sum(dim=1, keepdim=True)  # (B, 1, L)
            raw = self._pool(s, beta_override=beta_override).squeeze(-1)
        elif sk.symmetry == "perm":
            if sk.gate == "product_sigmoid":
                wc = self.w_ch - self.w_ch.mean(dim=1, keepdim=True)  # (2, C)
                s = torch.einsum("bcl,kc->bkl", X, wc)  # (B, 2, L)
                pooled2 = self._pool(s, beta_override=beta_override)
                z2 = torch.clamp(pooled2 * self.out_scale[None, :] + self.out_bias[None, :], -10.0, 10.0)
                return self.gate_scale * (torch.sigmoid(z2[:, 0]) * torch.sigmoid(z2[:, 1])) + self.gate_shift
            wc = self.w_ch - self.w_ch.mean()
            s = torch.einsum("bcl,c->bl", X, wc).unsqueeze(1)  # (B, 1, L)
            raw = self._pool(s, beta_override=beta_override).squeeze(-1)
        elif sk.scope == "local_multi":
            Wc = self.W_loc - self.W_loc.mean(dim=1, keepdim=True)  # (K_m, C, kw)
            s_fwd = F.conv1d(X, Wc)  # (B, K_m, L_w)
            if sk.symmetry == "shift_flip":
                s_rev = F.conv1d(X, torch.flip(Wc, dims=[1, 2]))
                s_all = torch.cat([s_fwd, s_rev], dim=-1)
            else:
                s_all = s_fwd
            # Local lateral Boltzmann competition across filters at every position!
            comp = F.softmax(s_all, dim=1) * s_all
            pooled = self._pool(comp, beta_override=beta_override) + self.b_loc[None, :]
            raw = (pooled * self.w_mix[None, :]).sum(dim=-1)
        elif sk.scope == "local_adm":
            Wc = self.W_loc - self.W_loc.mean(dim=1, keepdim=True)
            s_fwd = F.conv1d(X, Wc)  # (B, 1, L - kw + 1)
            # Adjacent outer-product feature tensor: (B, C*C, L-1)
            X_adj = (X[:, :, :-1].unsqueeze(2) * X[:, :, 1:].unsqueeze(1)).reshape(X.shape[0], self.C * self.C, self.L - 1)
            Wa = self.W_adj - self.W_adj.mean(dim=1, keepdim=True)
            s_adj_fwd = F.conv1d(X_adj, Wa)
            s_fwd = s_fwd + s_adj_fwd
            if sk.symmetry == "shift_flip":
                s_rev = F.conv1d(X, torch.flip(Wc, dims=[1, 2]))
                X_rc = torch.flip(X, dims=[1, 2])
                X_adj_rc = (X_rc[:, :, :-1].unsqueeze(2) * X_rc[:, :, 1:].unsqueeze(1)).reshape(X.shape[0], self.C * self.C, self.L - 1)
                s_rev = s_rev + F.conv1d(X_adj_rc, Wa)
                s_all = torch.cat([s_fwd, s_rev], dim=-1)
            else:
                s_all = s_fwd
            pooled = self._pool(s_all, beta_override=beta_override) + self.b_loc[None, :]
            raw = pooled.sum(dim=-1)
        else:
            Wc = self.W_loc - self.W_loc.mean(dim=1, keepdim=True)  # (K, C, kw)
            s_fwd = F.conv1d(X, Wc)  # (B, K, L_out)
            if sk.symmetry == "shift_flip":
                Wc_rc = torch.flip(Wc, dims=[1, 2])
                s_rev = F.conv1d(X, Wc_rc)
                s_all = torch.cat([s_fwd, s_rev], dim=-1)
            else:
                s_all = s_fwd
            pooled = self._pool(s_all, beta_override=beta_override) + self.b_loc[None, :]
            if sk.gate == "product_sigmoid" and pooled.shape[1] >= 2:
                # Twin-Boltzmann cooperative local AND-gate: sigma(s_1) * sigma(s_2)!
                z2 = torch.clamp(self.out_scale * pooled[:, :2] + self.out_bias, -10.0, 10.0)
                return self.gate_scale * (torch.sigmoid(z2[:, 0]) * torch.sigmoid(z2[:, 1])) + self.gate_shift
            raw = pooled.sum(dim=-1)

        z = self.out_scale * raw + self.out_bias
        if sk.gate == "sigmoid":
            return self.gate_scale * torch.sigmoid(torch.clamp(z, -10.0, 10.0)) + self.gate_shift
        if sk.gate == "product_sigmoid":
            # Fallback for pairwise/local_adm with product_sigmoid -> symmetric squared sigmoid
            return self.gate_scale * (torch.sigmoid(torch.clamp(z, -10.0, 10.0)) ** 2) + self.gate_shift
        return z


def build_quotiented_fqw_catalog(
    C: int = 4,
    L: int = 24,
    local_w: int = 8,
    scopes: tuple[str, ...] = SCOPES,
    seed: int = 0,
) -> dict:
    """Enumerate all syntactic `(symmetry, scope, pooling, gate)` tuples (128 standard,
    192 expanded) and collapse behaviorally identical ones via finite-probe quotienting.
    """
    torch.manual_seed(seed)
    X_probe = torch.randn(48, C, L)

    # Shared deterministic reference weights per structural type so identical mathematical
    # formulas evaluate identically on X_probe regardless of syntactic spelling!
    kw_eff = min(local_w, L)
    ref_W_pos = torch.randn(C, L) * 0.5
    ref_W_pos2 = torch.randn(2, C, L) * 0.5
    ref_w_ch = torch.randn(C) * 0.5
    ref_w_ch2 = torch.randn(2, C) * 0.5
    ref_W_loc1 = torch.randn(1, C, 1) * 0.5
    ref_W_loc1_2 = torch.randn(2, C, 1) * 0.5
    ref_W_locW = torch.randn(1, C, kw_eff) * 0.5
    ref_W_multi = torch.randn(2, C, kw_eff) * 0.5
    ref_W_adj = torch.randn(1, C * C, max(1, kw_eff - 1)) * 0.25
    ref_w_add = torch.randn(C, L) * 0.3
    ref_U = torch.randn(3, C, L) * 0.4
    ref_V = torch.randn(3, C, L) * 0.4

    all_skeletons: dict[str, FQWSkeleton] = {}
    ops: dict[str, callable] = {}

    for sym, scp, pool, gate in itertools.product(SYMMETRIES, scopes, POOLINGS, GATES):
        sk = FQWSkeleton(sym, scp, pool, gate)
        all_skeletons[sk.name] = sk
        mod = FQWOperator(sk, C=C, L=L, local_w=local_w, n_filters=1, pair_rank=3)
        with torch.no_grad():
            if hasattr(mod, "W_pos"):
                mod.W_pos.copy_(ref_W_pos2 if mod.W_pos.ndim == 3 else ref_W_pos)
            if hasattr(mod, "w_ch"):
                mod.w_ch.copy_(ref_w_ch2 if mod.w_ch.ndim == 2 else ref_w_ch)
            if hasattr(mod, "W_loc"):
                if mod.W_loc.shape[0] == 2:
                    mod.W_loc.copy_(ref_W_loc1_2 if mod.kw == 1 else ref_W_multi)
                    if hasattr(mod, "w_mix"):
                        mod.w_mix.fill_(1.0)
                else:
                    mod.W_loc.copy_(ref_W_loc1 if mod.kw == 1 else ref_W_locW)
                mod.b_loc.zero_()
            if hasattr(mod, "W_adj"):
                mod.W_adj.copy_(ref_W_adj)
            if hasattr(mod, "w_add"):
                mod.w_add.copy_(ref_w_add)
                mod.U.copy_(ref_U)
                mod.V.copy_(ref_V)
                mod.pair_scale.fill_(1.0)
            mod.out_scale.fill_(1.0)
            mod.out_bias.zero_()
            mod.log_beta.fill_(math.log(2.5))
            if hasattr(mod, "gate_scale"):
                mod.gate_scale.fill_(1.0)
                mod.gate_shift.zero_()

        def _make_fn(m):
            def _fn(x_np):
                with torch.no_grad():
                    return m(torch.from_numpy(x_np.astype(np.float32))).numpy()
            return _fn

        ops[sk.name] = _make_fn(mod)

    q_res = quotient_operator_catalog(ops, X_probe.numpy(), corr_tol=0.999)
    canonical_skeletons = [all_skeletons[nm] for nm in q_res["representatives"]]
    q_res["canonical_skeletons"] = canonical_skeletons
    return q_res


def score_fqw_skeleton_by_geometry(sk: FQWSkeleton, prof: dict) -> float:
    """Zero-domain-label geometric compatibility score between an FQW skeleton and
    a black box's measured Jacobian/Hessian fingerprint."""
    loc = prof["locality_score"]
    shf = prof["shift_equivariance_score"]
    flp = prof["flip_invariance_score"]
    uni = prof["pos_uniformity"]
    inter = prof["interaction_ratio"]
    inter_peak = prof.get("interaction_peak", inter)
    r1 = prof["hessian_rank1_fit"]
    sp = prof["hessian_sparsity"]
    has_inter = float(1.0 - np.exp(-max(inter, 0.5 * inter_peak) / 0.12))
    has_sparse_inter = float(1.0 - np.exp(-inter_peak / 0.25))

    # 1. Symmetry alignment
    if sk.symmetry == "shift_flip":
        s_sym = 0.50 * shf + 0.50 * flp - 0.25 * (1.0 - flp)
    elif sk.symmetry == "shift":
        s_sym = 0.65 * shf + 0.35 * (1.0 - flp)
    elif sk.symmetry == "perm":
        s_sym = 0.60 * uni * (1.0 - loc) + 0.40 * (1.0 - has_inter)
    else:  # "none" (positional)
        s_sym = 0.60 * (1.0 - shf) + 0.40 * (1.0 - loc)

    # 2. Scope alignment
    if sk.scope == "local_w":
        s_scp = 0.70 * loc + 0.30 * shf
    elif sk.scope == "local_multi":
        s_scp = 0.55 * loc + 0.35 * shf + 0.10 * has_inter
    elif sk.scope == "local_adm":
        s_scp = 0.50 * loc + 0.25 * shf + 0.25 * has_sparse_inter
    elif sk.scope == "pairwise":
        s_scp = 0.55 * has_sparse_inter + 0.45 * sp * (1.0 - 0.5 * r1)
    elif sk.scope == "global":
        s_scp = 0.55 * (1.0 - loc) + 0.45 * (1.0 - shf)
    else:  # "w1"
        s_scp = 0.50 * (1.0 - loc) + 0.50 * (1.0 - has_sparse_inter)

    # 3. Pooling alignment (smooth peak pooling for high locality vs sum for global/additive)
    if sk.scope == "pairwise":
        s_pool = 0.55 * has_sparse_inter + 0.45 * sp
    elif sk.pooling in ("boltzmann_lse", "max"):
        s_pool = 0.70 * loc + 0.30 * shf
    elif sk.pooling == "sum":
        s_pool = 0.70 * (1.0 - loc) + 0.30 * (1.0 - shf)
    else:  # mean (identical to sum for linear, shrunk by 1/L inside nonlinear gates)
        s_pool = 0.55 * (1.0 - loc) + 0.25 * (1.0 - shf)

    # 4. Output gate alignment (sigmoid / twin-Boltzmann product_sigmoid when global nonlinear Hessian dominates)
    rank1_global = has_inter * r1 * (1.0 - sp) * (1.0 - loc)
    rank2_global = has_inter * (1.0 - sp) * (1.0 - loc) * (0.65 + 0.35 * (1.0 - r1))
    if sk.gate == "sigmoid":
        s_gate = 0.90 * rank1_global + 0.10 * has_inter
    elif sk.gate == "product_sigmoid":
        # Twin-Boltzmann (e.g. 3-state fold*bind or 2-TF AND): rises whenever global nonlinear Hessian is non-rank-1 or strong!
        s_gate = 0.88 * rank2_global + 0.12 * has_inter
    else:
        s_gate = 1.0 - 0.85 * max(rank1_global, rank2_global)

    return float(0.30 * s_sym + 0.32 * s_scp + 0.16 * s_pool + 0.22 * s_gate)


def fit_fqw_skeleton(
    sk: FQWSkeleton,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    weights_tr: torch.Tensor | None = None,
    active_pairs: list[tuple[int, int]] | None = None,
    local_w: int = 8,
    n_restarts: int = 4,
    steps: int = 240,
    lr: float = 0.06,
    l1_pair: float = 2e-3,
    seed: int = 0,
) -> dict:
    """Fit continuous parameters inside a single FQW skeleton via Adam + temperature annealing."""
    dev = X_tr.device
    N_tr, C, L = X_tr.shape
    w_t = (
        torch.ones(N_tr, device=dev) / float(N_tr)
        if weights_tr is None
        else (weights_tr / torch.clamp(weights_tr.sum(), min=1e-9))
    )

    best_state = None
    best_val_mse = float("inf")
    y_var_va = max(float(torch.var(y_va).item()), 1e-8)

    # Multi-restart only needed for non-convex local/pairwise/nonlinear skeletons; 1 restart suffices for convex linear
    n_runs = n_restarts if (sk.scope in ("local_w", "local_multi", "local_adm", "pairwise") or sk.gate in ("sigmoid", "product_sigmoid")) else 1
    for r_i in range(n_runs):
        torch.manual_seed(seed + 101 * r_i)
        mod = FQWOperator(sk, C=C, L=L, local_w=local_w, n_filters=1, pair_rank=4, active_pairs=active_pairs).to(dev)
        opt = torch.optim.Adam(mod.parameters(), lr=lr)

        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            beta_t = (1.5 + 2.0 * (step / max(steps - 1, 1))) if sk.pooling == "boltzmann_lse" else None
            pred = mod(X_tr, beta_override=beta_t)
            mse_w = (w_t * ((pred - y_tr) ** 2)).sum()
            reg = 1e-4 * sum((p ** 2).mean() for p in mod.parameters())
            if sk.scope == "pairwise" and hasattr(mod, "U"):
                reg = reg + l1_pair * (mod.U.abs().mean() + mod.V.abs().mean())
            loss = mse_w + reg
            loss.backward()
            opt.step()

        with torch.no_grad():
            beta_ev = 3.5 if sk.pooling == "boltzmann_lse" else None
            val_pred = mod(X_va, beta_override=beta_ev)
            val_mse = float(torch.mean((val_pred - y_va) ** 2).item())
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}

    best_mod = FQWOperator(sk, C=C, L=L, local_w=local_w, n_filters=1, pair_rank=4, active_pairs=active_pairs).to(dev)
    best_mod.load_state_dict(best_state)
    best_mod.eval()

    with torch.no_grad():
        beta_ev = 3.5 if sk.pooling == "boltzmann_lse" else None
        va_pred = best_mod(X_va, beta_override=beta_ev)
        val_mse = float(torch.mean((va_pred - y_va) ** 2).item())
        val_r2 = 1.0 - val_mse / y_var_va
        # Prequential held-out NLL (already pays overfitting!) + mild active-parameter parsimony tie-breaker
        # (avoids double-counting full 0.5*k*log2(N)/N BIC on top of held-out val_nll; see MetaLearningTheory.lean)
        sigma2 = max(val_mse, 1e-6)
        nll_bits = 0.5 * math.log2(2.0 * math.pi * math.e * sigma2)
        k_eff = best_mod.param_count()
        param_bits_per_sample = (0.25 * k_eff) / float(N_tr)
        mdl_bits = nll_bits + param_bits_per_sample

    # If the fitted operator has a single translation-equivariant local kernel W_loc, also compute
    # its smooth Boltzmann-responsibility PFM (zero discrete cutoffs!)
    extracted_pfm = None
    if hasattr(best_mod, "W_loc") and best_mod.W_loc.shape[0] == 1 and best_mod.kw >= 4:
        with torch.no_grad():
            Wc = best_mod.W_loc - best_mod.W_loc.mean(dim=1, keepdim=True)  # (1, C, W)
            # Align sign with out_scale so positive energy = high target
            sgn = 1.0 if float(best_mod.out_scale.item()) >= 0.0 else -1.0
            Wc_s = sgn * Wc
            beta_ev = 3.5
            s_fwd = F.conv1d(X_tr, Wc_s)  # (N, 1, L_w)
            L_w = s_fwd.shape[-1]
            if sk.symmetry == "shift_flip":
                s_rev = F.conv1d(X_tr, torch.flip(Wc_s, dims=[1, 2]))
                s_all = torch.cat([s_fwd, s_rev], dim=-1).squeeze(1)
            else:
                s_all = s_fwd.squeeze(1)
            p_site = F.softmax(beta_ev * s_all, dim=-1)
            z_seq = (1.0 / beta_ev) * torch.logsumexp(beta_ev * s_all, dim=-1)
            z_med = torch.median(z_seq)
            gate = torch.sigmoid(2.0 * (z_seq - z_med))
            w_eff = (w_t * float(N_tr)) * gate
            patches = X_tr.unfold(2, best_mod.kw, 1)  # (N, C, L_w, W)
            if sk.symmetry == "shift_flip":
                c_fwd = torch.einsum("nl,nblw->bw", w_eff[:, None] * p_site[:, :L_w], patches)
                c_rev = torch.einsum("nl,nblw->bw", w_eff[:, None] * p_site[:, L_w:], patches).flip(dims=[0, 1])
                counts = (c_fwd + c_rev).cpu().numpy().astype(np.float64) + 0.5
            else:
                counts = torch.einsum("nl,nblw->bw", w_eff[:, None] * p_site, patches).cpu().numpy().astype(np.float64) + 0.5
            extracted_pfm = counts / counts.sum(axis=0, keepdims=True)

    return {
        "skeleton": sk,
        "name": sk.name,
        "model": best_mod,
        "val_mse": round(val_mse, 5),
        "val_r2": round(val_r2, 4),
        "nll_bits": round(nll_bits, 4),
        "k_eff": int(k_eff),
        "param_bits": round(param_bits_per_sample, 4),
        "mdl_bits": round(mdl_bits, 4),
        "extracted_pfm": extracted_pfm,
    }


def discover_abstraction_fqw(
    blackbox_fn,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    weights_tr: np.ndarray | None = None,
    local_w: int = 8,
    fqw_tier: str = "standard",
    top_k_skeletons: int | None = None,
    n_restarts: int | None = None,
    steps: int | None = None,
    max_seconds: float | None = None,
    seed: int = 0,
) -> dict:
    """Full end-to-end FQW-JTH (Finite Quotiented Wolfram + Jacobian/Hessian Triage).

    Supports three compute tiers (`fqw_tier = "fast" | "standard" | "expanded"`) plus
    an optional wall-clock budget `max_seconds` so slow workloads gracefully cap work.
    """
    t0 = time.perf_counter()
    if fqw_tier not in FQW_TIER_CONFIGS:
        raise ValueError(f"Unknown fqw_tier={fqw_tier!r}; expected one of {tuple(FQW_TIER_CONFIGS)}")
    cfg = FQW_TIER_CONFIGS[fqw_tier]
    k_top = int(top_k_skeletons) if top_k_skeletons is not None else int(cfg["top_k_skeletons"])
    n_rst = int(n_restarts) if n_restarts is not None else int(cfg["n_restarts"])
    n_stp = int(steps) if steps is not None else int(cfg["steps"])

    _, C, L = X_tr.shape
    catalog = build_quotiented_fqw_catalog(C=C, L=L, local_w=local_w, scopes=cfg["scopes"], seed=seed)
    profile = profile_blackbox_geometry(
        blackbox_fn, X_tr[: min(len(X_tr), 120)],
        weights=None if weights_tr is None else weights_tr[: min(len(X_tr), 120)],
        window_width=local_w,
        n_hess_samples=int(cfg["n_hess_samples"]),
        n_hess_pairs=int(cfg["n_hess_pairs"]),
        seed=seed,
    )

    scored_q = [
        (score_fqw_skeleton_by_geometry(sk, profile), sk)
        for sk in catalog["canonical_skeletons"]
    ]
    scored_q.sort(key=lambda x: -x[0])

    shortlist = scored_q[: max(1, k_top)]
    w_t = None if weights_tr is None else torch.from_numpy(np.asarray(weights_tr, dtype=np.float32)).to(X_tr.device)

    fitted = []
    hess_pairs = profile.get("top_hessian_pairs") or None
    budget_hit = False
    for idx_s, (geom_sc, sk) in enumerate(shortlist):
        if max_seconds is not None and idx_s >= 1 and (time.perf_counter() - t0) >= float(max_seconds):
            budget_hit = True
            break
        res = fit_fqw_skeleton(
            sk, X_tr, y_tr, X_va, y_va,
            weights_tr=w_t, active_pairs=hess_pairs if sk.scope == "pairwise" else None,
            local_w=local_w, n_restarts=n_rst, steps=n_stp, seed=seed,
        )
        res["geom_score"] = round(float(geom_sc), 4)
        res["source"] = f"FQW-JTH:{fqw_tier}"
        fitted.append(res)

    fitted.sort(key=lambda d: d["mdl_bits"])
    winner = fitted[0]
    return {
        "fqw_tier": fqw_tier,
        "budget_hit": budget_hit,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_syntactic": catalog["n_syntactic"],
        "n_quotient": catalog["n_quotient"],
        "compression_ratio": catalog["compression_ratio"],
        "geometry_profile": profile,
        "top_geometry_ranked": [(round(sc, 4), sk.name) for sc, sk in scored_q[:8]],
        "fitted_candidates": [
            {k: v for k, v in d.items() if k not in ("model", "extracted_pfm", "skeleton")}
            for d in fitted
        ],
        "winner": winner,
    }
