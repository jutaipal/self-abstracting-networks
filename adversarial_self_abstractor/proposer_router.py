"""Three-Tier Modular Proposer Router: SIMPLE vs. FQW-JTH (Zero-Prior) vs. EKI (Existing Knowledge) vs. MIXED.

Cleanly separates three orthogonal discovery engines that all compete on ONE shared
reversible validation MDL gate with full per-term provenance:
  - **Tier 0 (`simple`):** Ultra-fast 0th/1st-order background & global composition peeling
    (mean offset + global channel composition) so heavier tiers don't waste compute on trivial bias.
  - **Tier 1 (`fqw_jth`):** Pure zero-prior brute-force discovery via Finite Quotiented Wolfram
    + local Jacobian & Hessian triage (`fqw_tier = "fast" | "standard" | "expanded"`), with
    wall-clock budget fallback (`max_round_seconds`).
  - **Tier 2 (`eki`):** Soft, revisable Existing Knowledge Injector where either a **Human**
    or an **LLM** injects candidate `EKIPrior` objects (motifs, 3D contact pairs, skeleton hints,
    or custom differentiable modules). Bad/mismatched priors are rejected cleanly by the MDL gate!
  - **`mixed` (Recommended):** Alternates rounds across tiers (default:
    `("simple", "fqw_jth", "eki", "fqw_jth")`), peeling residuals after every accepted term,
    weighting each new round by continuous AI-advantage `w_adv(x_i)`, and finishing with a
    **Downward MDL Compression** pass that prunes any redundant term!
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn as nn

from .algo_library_eki import build_algo_library_eki_priors
from .eki import EKIPrior, evaluate_eki_prior
from .feature_keeper import FeatureKeeperProposerBridge
from .fqw_engine import FQWOperator, FQWSkeleton, discover_abstraction_fqw, fit_fqw_skeleton
from .hierarchical_fqw import run_hierarchical_fqw_round
from .minloop_san_solver import run_minloop_san_round


def _compute_continuous_ai_advantage(y, pred_bio, pred_ai, tau: float | None = None) -> np.ndarray:
    """Standalone continuous per-example AI-advantage weight w_adv(x_i) >= 0 (no discrete cutoff)."""
    y_a = np.asarray(y, dtype=np.float64)
    delta = (y_a - np.asarray(pred_bio, dtype=np.float64)) ** 2 - (y_a - np.asarray(pred_ai, dtype=np.float64)) ** 2
    scale = float(tau) if tau is not None else max(float(np.std(delta)), 1e-4)
    z = np.clip(delta / scale, -20.0, 20.0)
    w = np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)
    return (w / max(float(np.mean(w)), 1e-9)).astype(np.float64)


# ---------------------------------------------------------------------------
# Problem 1 & Problem 2 Theoretical Primitives (Lean 4 verified in
# `inference-time-self-abstraction`: PingPongAndFluidCrystal.lean)
# ---------------------------------------------------------------------------
def kraft_weight(t: int) -> float:
    """Universal telescoping Kraft weight w_t = 1 / (t * (t + 1)), sum_{t>=1} w_t = 1."""
    t_i = max(int(t), 1)
    return 1.0 / float(t_i * (t_i + 1))


def kraft_selection_bits(M_t: int, t: int, alpha: float = 0.05) -> float:
    """Exact Gaussian-tail / Kraft anytime selection surcharge in TOTAL bits:
        s_t = log2(2 * M_t / (alpha * w_t)),  w_t = 1 / (t * (t + 1)).
    Guarantees anytime FWER <= alpha across unbounded adaptive ping-pong rounds!
    """
    return math.log2(2.0 * max(int(M_t), 1) / max(float(alpha) * kraft_weight(t), 1e-12))


def _is_binary_target(y: torch.Tensor) -> bool:
    """Detect strict binary {0, 1} targets cleanly."""
    with torch.no_grad():
        u = torch.unique(y.detach())
        if u.numel() == 0 or u.numel() > 2:
            return False
        vals = [float(v.item()) for v in u]
        return all((abs(v) < 1e-6 or abs(v - 1.0) < 1e-6) for v in vals)


def _safe_logit(p: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    pc = torch.clamp(p, eps, 1.0 - eps)
    return torch.log(pc / (1.0 - pc))


def exact_total_nll_gain_bits(
    y_va: torch.Tensor,
    pred_before: torch.Tensor,
    pred_after: torch.Tensor,
    sigma_noise: float | None = None,
    likelihood: str = "gaussian",  # "gaussian" | "binary"
) -> float:
    """Exact total held-out log-likelihood ratio gain in TOTAL bits over N_va samples.

    Supports both Gaussian regression (`likelihood="gaussian"`) and native Bernoulli
    cross-entropy (`likelihood="binary"`, exact total BCE gain in bits on {0, 1} targets).
    """
    with torch.no_grad():
        if likelihood == "binary":
            y_d = y_va.double()
            p0 = torch.clamp(pred_before.double(), 1e-5, 1.0 - 1e-5)
            p1 = torch.clamp(pred_after.double(), 1e-5, 1.0 - 1e-5)
            bce0 = -torch.sum(y_d * torch.log2(p0) + (1.0 - y_d) * torch.log2(1.0 - p0))
            bce1 = -torch.sum(y_d * torch.log2(p1) + (1.0 - y_d) * torch.log2(1.0 - p1))
            return float((bce0 - bce1).item())
        r0 = (y_va - pred_before).double()
        r1 = (y_va - pred_after).double()
        rss0 = float(torch.sum(r0 * r0).item())
        rss1 = float(torch.sum(r1 * r1).item())
        n_va = max(int(y_va.numel()), 1)
    if sigma_noise is not None and sigma_noise > 0.0:
        s2 = max(float(sigma_noise) ** 2, rss1 / float(n_va), 1e-9)
        return (rss0 - rss1) / (2.0 * s2 * math.log(2.0))
    return 0.5 * float(n_va) * math.log2(max(rss0, 1e-12) / max(rss1, 1e-12))


class PolygenicConvFluidAdapter(nn.Module):
    """Compact L2-shrunk 2-layer continuous Fluid residual adapter for polygenic/dense
    sequence signals (Problem 2 Fluid-vs-Crystal MDL switch).

    Optionally RC-equivariant for 4-channel DNA (A,C,G,T -> T,G,C,A reversed), with
    BatchNorm + small non-zero head initialization (avoiding the zero-head saddle point)
    and dual mean + soft-max pooling.
    """

    def __init__(
        self,
        C_in: int,
        n_filters: int = 32,
        kernel_size: int = 7,
        rc_equivariant: bool = True,
    ):
        super().__init__()
        self.C_in = int(C_in)
        self.n_filters = int(n_filters)
        self.kernel_size = int(kernel_size)
        self.rc_equivariant = bool(rc_equivariant and C_in == 4)
        pad1 = kernel_size // 2
        self.c1 = nn.Conv1d(C_in, n_filters, kernel_size=kernel_size, padding=pad1, bias=False)
        self.b1 = nn.BatchNorm1d(n_filters)
        self.c2 = nn.Conv1d(n_filters, n_filters, kernel_size=5, padding=4, dilation=2, bias=False)
        self.b2 = nn.BatchNorm1d(n_filters)
        self.head = nn.Linear(2 * n_filters, 1, bias=True)
        nn.init.kaiming_normal_(self.c1.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.c2.weight, nonlinearity="relu")
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def _encode_strand(self, X: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.b1(self.c1(X)))
        if h.shape[-1] >= 5:
            h = torch.nn.functional.gelu(self.b2(self.c2(h)))
        h_mean = h.mean(dim=-1)
        h_max = h.amax(dim=-1)
        return torch.cat([h_mean, h_max], dim=-1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.rc_equivariant:
            X_rc = torch.flip(X, dims=[1, 2])
            feat = 0.5 * (self._encode_strand(X) + self._encode_strand(X_rc))
        else:
            feat = self._encode_strand(X)
        return self.head(feat).squeeze(-1)


class BlackBoxFluidBridge(nn.Module):
    """1-parameter shrunk Fluid distillation bridge: alpha * (f_AI(X) - f_crystal(X)) + bias."""

    def __init__(self, blackbox_fn, base_crystal_fn, alpha: float = 0.5, bias: float = 0.0):
        super().__init__()
        self._bb_fn = blackbox_fn
        self._base_fn = base_crystal_fn
        self.alpha = nn.Parameter(torch.tensor(float(alpha), dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.tensor(float(bias), dtype=torch.float32), requires_grad=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            bb = self._bb_fn(X)
            if bb.ndim > 1:
                bb = bb.squeeze(-1)
            base = self._base_fn(X)
            if base.ndim > 1:
                base = base.squeeze(-1)
        return self.alpha * (bb - base) + self.bias


class BinaryLogitFluidWrapper(nn.Module):
    """Exact probability-space residual adapter for binary {0, 1} targets trained in log-odds space:
        p_new(X) = sigmoid(logit(base_snap(X)) + delta_logit(X))
    Returns `p_new(X) - base_snap(X)` so `composed(X) = base(X) + wrapper(X) = p_new(X) in (0, 1)`.
    """

    def __init__(self, base_crystal_fn, delta_logit_mod: nn.Module):
        super().__init__()
        self._base_fn = base_crystal_fn
        self.delta_mod = delta_logit_mod

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base = self._base_fn(X)
            if base.ndim > 1:
                base = base.squeeze(-1)
            base_logit = _safe_logit(base)
        d = self.delta_mod(X)
        if d.ndim > 1:
            d = d.squeeze(-1)
        return torch.sigmoid(base_logit + d) - base


class BinaryBlackBoxLogitBridge(nn.Module):
    """2-parameter log-odds Fluid distillation bridge for binary {0, 1} targets:
        delta_logit(X) = alpha * (logit(f_AI(X)) - logit(base(X))) + bias.
    """

    def __init__(self, blackbox_fn, base_crystal_fn, alpha: float = 0.5, bias: float = 0.0):
        super().__init__()
        self._bb_fn = blackbox_fn
        self._base_fn = base_crystal_fn
        self.alpha = nn.Parameter(torch.tensor(float(alpha), dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.tensor(float(bias), dtype=torch.float32), requires_grad=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            bb = self._bb_fn(X)
            if bb.ndim > 1:
                bb = bb.squeeze(-1)
            base = self._base_fn(X)
            if base.ndim > 1:
                base = base.squeeze(-1)
            bb_l = _safe_logit(bb)
            base_l = _safe_logit(base)
        return torch.sigmoid(base_l + self.alpha * (bb_l - base_l) + self.bias) - base


def fit_fluid_residual_candidates(
    composed: "ComposedAbstractionModel",
    blackbox_fn,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    fluid_source: str = "polygenic_conv",  # "polygenic_conv" | "blackbox" | "auto"
    rc_equivariant: bool = True,
    steps: int = 160,
    batch_size: int = 256,
    likelihood: str = "gaussian",  # "gaussian" | "binary"
    seed: int = 0,
) -> tuple[dict | None, int]:
    """Fit compact continuous Fluid residual candidates STRICTLY on training residuals
    and return `(best_candidate_dict, M_fluid_tested)`.

    When `likelihood == "binary"`, trains natively with `BCEWithLogitsLoss` in log-odds space
    and selects strictly by held-out Bernoulli BCE (bits).
    """
    dev = X_tr.device
    N_tr, C_in, L_in = X_tr.shape
    with torch.no_grad():
        base_tr = composed(X_tr)
        base_va = composed(X_va)
        res_tr = y_tr - base_tr
        base_logit_tr = _safe_logit(base_tr) if likelihood == "binary" else None
        base_logit_va = _safe_logit(base_va) if likelihood == "binary" else None

    # Freeze a snapshot predictor of current crystal terms for binary logit wrappers / BB bridge
    snap_terms = [m for m in composed.terms]
    snap_scales = list(composed.term_scales)
    snap_mean = float(composed.base_mean) + float(composed.recal_bias)

    def _snap_crystal(Xq: torch.Tensor, _terms=snap_terms, _sc=snap_scales, _bm=snap_mean) -> torch.Tensor:
        out = torch.full((Xq.shape[0],), _bm, device=Xq.device, dtype=Xq.dtype)
        for i_t, tm in enumerate(_terms):
            p = tm(Xq)
            s_i = _sc[i_t] if i_t < len(_sc) else 1.0
            out = out + s_i * (p.squeeze(-1) if p.ndim > 1 else p)
        return out

    def _val_loss_score(va_pred: torch.Tensor) -> float:
        if likelihood == "binary":
            p = torch.clamp(va_pred.double(), 1e-5, 1.0 - 1e-5)
            yd = y_va.double()
            return float((-torch.mean(yd * torch.log2(p) + (1.0 - yd) * torch.log2(1.0 - p))).item())
        return float(torch.mean((y_va - va_pred) ** 2).item())

    cands: list[dict] = []

    if fluid_source in ("polygenic_conv", "auto") and L_in >= 6:
        k_sz = min(7, L_in)
        for ci, (n_filt, wd) in enumerate([(24, 5e-3), (32, 2e-2)]):
            torch.manual_seed(seed + 101 * (ci + 1))
            mod = PolygenicConvFluidAdapter(
                C_in=C_in, n_filters=n_filt, kernel_size=k_sz, rc_equivariant=rc_equivariant
            ).to(dev)
            opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
            mod.train()
            gen = torch.Generator(device="cpu").manual_seed(seed + ci)
            for _ in range(steps):
                if N_tr > batch_size:
                    idx = torch.randint(0, N_tr, (batch_size,), generator=gen).to(dev)
                    xb = X_tr[idx]
                    yb_or_rb = y_tr[idx] if likelihood == "binary" else res_tr[idx]
                    blb = base_logit_tr[idx] if likelihood == "binary" else None
                else:
                    xb = X_tr
                    yb_or_rb = y_tr if likelihood == "binary" else res_tr
                    blb = base_logit_tr
                opt.zero_grad(set_to_none=True)
                pred = mod(xb)
                if likelihood == "binary":
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(blb + pred, yb_or_rb)
                else:
                    loss = torch.mean((pred - yb_or_rb) ** 2)
                loss.backward()
                opt.step()
                sched.step()
            mod.eval()
            if likelihood == "binary":
                wrapped = BinaryLogitFluidWrapper(_snap_crystal, mod).to(dev)
                with torch.no_grad():
                    va_pred = torch.sigmoid(base_logit_va + mod(X_va))
                c_mod = wrapped
            else:
                with torch.no_grad():
                    va_pred = base_va + mod(X_va)
                c_mod = mod
            k_eff_fl = max(4, n_filt // 2)
            cands.append({
                "model": c_mod,
                "name": f"Fluid:PolygenicConv{'BCE' if likelihood == 'binary' else ''}(F={n_filt},wd={wd})",
                "source": "FLUID:polygenic_conv",
                "k_eff": k_eff_fl,
                "val_loss": _val_loss_score(va_pred),
                "va_pred": va_pred,
            })

    if fluid_source in ("blackbox", "auto") and blackbox_fn is not None:
        with torch.no_grad():
            bb_tr = blackbox_fn(X_tr)
            if bb_tr.ndim > 1:
                bb_tr = bb_tr.squeeze(-1)
        if likelihood == "binary":
            with torch.no_grad():
                diff_l_tr = (_safe_logit(bb_tr) - base_logit_tr).detach()
                diff_l_va = (_safe_logit(blackbox_fn(X_va).squeeze(-1)) - base_logit_va).detach()
            alpha_p = nn.Parameter(torch.tensor(0.5, device=dev))
            bias_p = nn.Parameter(torch.tensor(0.0, device=dev))
            opt_b = torch.optim.Adam([alpha_p, bias_p], lr=0.05)
            for _ in range(120):
                opt_b.zero_grad(set_to_none=True)
                a_c = torch.clamp(alpha_p, 0.0, 1.0)
                logits_b = base_logit_tr + a_c * diff_l_tr + bias_p
                loss_b = torch.nn.functional.binary_cross_entropy_with_logits(logits_b, y_tr) + 1e-3 * (a_c ** 2 + bias_p ** 2)
                loss_b.backward()
                opt_b.step()
            a_hat = float(torch.clamp(alpha_p.detach(), 0.0, 1.0).item())
            b_hat = float(bias_p.detach().item())
            br = BinaryBlackBoxLogitBridge(blackbox_fn, _snap_crystal, alpha=a_hat, bias=b_hat).to(dev)
            with torch.no_grad():
                va_pred = torch.sigmoid(base_logit_va + a_hat * diff_l_va + b_hat)
            cands.append({
                "model": br,
                "name": f"Fluid:BlackBoxLogitBridge(a={a_hat:.2f})",
                "source": "FLUID:blackbox_bridge",
                "k_eff": 2,
                "val_loss": _val_loss_score(va_pred),
                "va_pred": va_pred,
            })
        else:
            with torch.no_grad():
                diff_tr = (bb_tr - base_tr).double()
                r_tr_d = res_tr.double()
                d_mean = float(diff_tr.mean().item())
                r_mean = float(r_tr_d.mean().item())
                dc = diff_tr - d_mean
                rc = r_tr_d - r_mean
                num = float(torch.sum(dc * rc).item())
                den = float(torch.sum(dc * dc).item()) + 10.0
                alpha_hat = max(0.0, min(1.0, num / max(den, 1e-8)))
                bias_hat = r_mean - alpha_hat * d_mean
                br = BlackBoxFluidBridge(blackbox_fn, _snap_crystal, alpha=alpha_hat, bias=bias_hat).to(dev)
                va_pred = base_va + br(X_va)
            cands.append({
                "model": br,
                "name": f"Fluid:BlackBoxBridge(a={alpha_hat:.2f})",
                "source": "FLUID:blackbox_bridge",
                "k_eff": 2,
                "val_loss": _val_loss_score(va_pred),
                "va_pred": va_pred,
            })

    if not cands:
        return None, 0
    best = min(cands, key=lambda c: c["val_loss"])
    return best, len(cands)


class ITSADeploymentWrapper:
    """Lightweight Inference-Time Self-Abstraction (ITSA) wrapper around any trained
    `ComposedAbstractionModel` for strictly causal online test-time streams.

    Runs the fast frozen Crystal/Hybrid model by default (`0%` null drift!) and promotes
    a Kraft-guarded episode recalibration `(scale * base + offset)` ONLY when collective
    prequential LOO-MDL gain clears `b_sw + kraft_selection_bits`.
    """

    def __init__(
        self,
        model: "ComposedAbstractionModel",
        base_sigma: float,
        *,
        alpha: float = 0.05,
        check_interval: int = 12,
        min_support: int = 12,
    ):
        self.model = model
        self.base_sigma = float(max(base_sigma, 1e-4))
        self.alpha = float(alpha)
        self.check_interval = int(check_interval)
        self.min_support = int(min_support)
        self.scale: float = 1.0
        self.offset: float = 0.0
        self.active_recal: bool = False
        self.n_promotions: int = 0
        self._hist_base: list[float] = []
        self._hist_y: list[float] = []

    def predict_one(self, x_tensor: torch.Tensor) -> tuple[float, float]:
        """Strictly causal prediction for a single input BEFORE observing y."""
        self.model.eval()
        with torch.no_grad():
            xq = x_tensor.unsqueeze(0) if x_tensor.ndim == 2 else x_tensor
            b = float(self.model(xq).squeeze().item())
        mu = (self.scale * b + self.offset) if self.active_recal else b
        return mu, self.base_sigma

    def observe(self, x_tensor: torch.Tensor, y_obs: float) -> bool:
        """Observe y_obs AFTER predicting and test Kraft-guarded episode recalibration."""
        self.model.eval()
        with torch.no_grad():
            xq = x_tensor.unsqueeze(0) if x_tensor.ndim == 2 else x_tensor
            b = float(self.model(xq).squeeze().item())
        self._hist_base.append(b)
        self._hist_y.append(float(y_obs))
        n = len(self._hist_y)
        if n < self.min_support or n % self.check_interval != 0:
            return False

        b_arr = np.asarray(self._hist_base, dtype=np.float64)
        y_arr = np.asarray(self._hist_y, dtype=np.float64)
        # Candidate 1: pure offset shift; Candidate 2: affine recalibration (scale, offset)
        A = np.column_stack([b_arr, np.ones(n)])
        # Ridge toward (1, 0) for finite-sample stability
        reg = np.diag([1.0, 0.5])
        rhs = A.T @ y_arr + np.array([1.0, 0.0])
        theta = np.linalg.solve(A.T @ A + reg, rhs)
        # Exact hat-matrix LOO residuals for honest prequential gain!
        H = A @ np.linalg.solve(A.T @ A + reg, A.T)
        h_diag = np.clip(np.diag(H), 0.0, 0.85)
        r_loo = (y_arr - A @ theta) / (1.0 - h_diag)
        rss0 = float(np.sum((y_arr - b_arr) ** 2))
        rss_loo = float(np.sum(r_loo * r_loo))
        s2 = max(self.base_sigma ** 2, rss_loo / float(n))
        gain_bits = (rss0 - rss_loo) / (2.0 * s2 * math.log(2.0))
        round_idx = max(1, n // self.check_interval)
        req_bits = 2.0 + kraft_selection_bits(2, round_idx, alpha=self.alpha)
        if gain_bits > req_bits:
            self.scale = float(theta[0])
            self.offset = float(theta[1])
            if not self.active_recal:
                self.n_promotions += 1
            self.active_recal = True
            return True
        return False


class LatentEnergyTermWrapper(nn.Module):
    """Wraps a nonlinear envelope module (`sigmoid`) so subsequent FQW-JTH / EKI terms can
    compose directly INSIDE the latent free energy:
        y = y_shift + y_scale * sigmoid(base_latent(X) + sum_k delta_E_k(X))
    instead of only additively outside the nonlinearity!
    """

    def __init__(self, base_module: nn.Module):
        super().__init__()
        self.base_module = base_module
        self.latent_terms = nn.ModuleList()
        # Extract initial affine link parameters from FQWOperator or EKITwoStateBoltzmannDelta
        dev = next(base_module.parameters()).device
        y_sc = float(getattr(base_module, "gate_scale", getattr(base_module, "y_span", torch.tensor(1.0))).detach().item())
        y_sh = float(getattr(base_module, "gate_shift", getattr(base_module, "y_lo", torch.tensor(0.0))).detach().item())
        self.y_scale = nn.Parameter(torch.tensor([y_sc], dtype=torch.float32, device=dev))
        self.y_shift = nn.Parameter(torch.tensor([y_sh], dtype=torch.float32, device=dev))

    def base_latent_energy(self, X: torch.Tensor) -> torch.Tensor:
        """Compute pre-sigmoid latent free energy eta_0(X) from the base envelope module."""
        m = self.base_module
        if isinstance(m, FQWOperator) and m.sk.gate == "sigmoid":
            # Temporarily read pre-sigmoid z = out_scale * raw + out_bias
            if m.sk.scope == "global" or (m.sk.symmetry == "none" and m.sk.scope in ("w1", "local_w")):
                s = (X * m.W_pos[None, :, :]).sum(dim=1, keepdim=True)
                raw = m._pool(s).squeeze(-1)
                return m.out_scale * raw + m.out_bias
        if hasattr(m, "ddg") and hasattr(m, "dg0"):
            return -(m.dg0 + (X * m.ddg[None]).sum(dim=(1, 2)))
        # Generic safe inverse-sigmoid recovery
        y0 = m(X).squeeze(-1)
        p = torch.clamp((y0 - self.y_shift.detach()) / (self.y_scale.detach().sign() * self.y_scale.detach().abs().clamp(min=1e-4)), 1e-4, 1.0 - 1e-4)
        return torch.log(p / (1.0 - p))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        eta = self.base_latent_energy(X)
        for lt in self.latent_terms:
            e_add = lt(X)
            if e_add.ndim > 1:
                e_add = e_add.squeeze(-1)
            eta = eta + e_add
        eta = torch.clamp(eta, -12.0, 12.0)
        return self.y_shift + self.y_scale * torch.sigmoid(eta)


def fit_latent_energy_candidate(
    envelope: LatentEnergyTermWrapper,
    delta_module: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    weights_tr: torch.Tensor | None = None,
    steps: int = 220,
    lr: float = 0.04,
) -> tuple[nn.Module, float, dict]:
    """Fit a new candidate `delta_module` INSIDE `envelope`'s latent free energy
    `y = y_shift + y_scale * sigmoid(eta_base(X) + delta_module(X))` (base frozen)."""
    dev = X_tr.device
    N_tr = X_tr.shape[0]
    w_t = (
        torch.ones(N_tr, device=dev) / float(N_tr)
        if weights_tr is None
        else (weights_tr / torch.clamp(weights_tr.sum(), min=1e-9))
    )
    delta_module = delta_module.to(dev)
    with torch.no_grad():
        eta_tr = envelope.base_latent_energy(X_tr)
        for lt in envelope.latent_terms:
            eta_tr = eta_tr + lt(X_tr).squeeze(-1)
        eta_va = envelope.base_latent_energy(X_va)
        for lt in envelope.latent_terms:
            eta_va = eta_va + lt(X_va).squeeze(-1)

    y_sc = envelope.y_scale.detach().clone().requires_grad_(True)
    y_sh = envelope.y_shift.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam(list(delta_module.parameters()) + [y_sc, y_sh], lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        de = delta_module(X_tr).squeeze(-1)
        pred = y_sh + y_sc * torch.sigmoid(torch.clamp(eta_tr + de, -12.0, 12.0))
        reg = 5e-4 * sum((p ** 2).mean() for p in delta_module.parameters())
        loss = (w_t * ((pred - y_tr) ** 2)).sum() + reg
        loss.backward()
        opt.step()

    delta_module.eval()
    with torch.no_grad():
        de_va = delta_module(X_va).squeeze(-1)
        va_pred = y_sh + y_sc * torch.sigmoid(torch.clamp(eta_va + de_va, -12.0, 12.0))
        k_eff = 0
        for p in delta_module.parameters():
            if p.requires_grad:
                thr = 0.03 * float(p.abs().max().item() + 1e-8)
                k_eff += int((p.abs() > thr).sum().item())
        k_eff = max(2, k_eff)
    return delta_module, float(y_sc.detach().item()), {
        "y_shift": float(y_sh.detach().item()),
        "va_pred": va_pred,
        "k_eff": k_eff,
    }


class ComposedAbstractionModel(nn.Module):
    """Composition of accepted interpretable terms from SIMPLE / FQW-JTH / EKI / HIERARCHICAL_FQW / ALGO_EKI,
    supporting BOTH additive output composition AND latent-energy composition inside a nonlinear
    Boltzmann sigmoid envelope, with full provenance for every term and optional natural-frequency
    readout recalibration."""

    def __init__(self, base_mean: float = 0.0):
        super().__init__()
        self.base_mean = float(base_mean)
        self.terms = nn.ModuleList()
        self.term_meta: list[dict] = []
        self.latent_envelope_idx: int | None = None
        self.term_scales: list[float] = []
        self.recal_bias: float = 0.0

    def add_term(self, module: nn.Module, meta: dict):
        # Auto-wrap the first nonlinear sigmoid envelope so later terms can compose INSIDE its latent energy!
        is_sig_env = (
            self.latent_envelope_idx is None
            and (
                (isinstance(module, FQWOperator) and module.sk.gate == "sigmoid")
                or (hasattr(module, "ddg") and hasattr(module, "dg0"))
            )
        )
        if is_sig_env:
            wrapped = LatentEnergyTermWrapper(module)
            self.latent_envelope_idx = len(self.terms)
            self.terms.append(wrapped)
            m2 = dict(meta)
            m2["is_latent_envelope"] = True
            self.term_meta.append(m2)
        else:
            self.terms.append(module)
            self.term_meta.append(dict(meta))
        self.term_scales.append(1.0)

    def add_latent_energy_term(self, delta_module: nn.Module, y_scale: float, y_shift: float, meta: dict):
        assert self.latent_envelope_idx is not None
        env = self.terms[self.latent_envelope_idx]
        env.latent_terms.append(delta_module)
        with torch.no_grad():
            env.y_scale.fill_(float(y_scale))
            env.y_shift.fill_(float(y_shift))
        m2 = dict(meta)
        m2["composed_in_latent_energy"] = True
        self.term_meta.append(m2)

    def remove_term(self, idx: int):
        new_terms = nn.ModuleList([m for i, m in enumerate(self.terms) if i != idx])
        self.terms = new_terms
        self.term_meta.pop(idx)
        if idx < len(self.term_scales):
            self.term_scales.pop(idx)
        if self.latent_envelope_idx == idx:
            self.latent_envelope_idx = None
        elif self.latent_envelope_idx is not None and idx < self.latent_envelope_idx:
            self.latent_envelope_idx -= 1

    def recalibrate_readout_on_natural_train(self, X_tr: torch.Tensor, y_tr: torch.Tensor, ridge: float = 1e-2) -> None:
        """Return-to-natural-frequencies calibration (`PARTICULAR_ALGORITHM.md` Step 4):
        fits exact scalar weights on top of frozen term outputs on unweighted TRAIN ONLY
        so AI-advantage weighting during discovery never leaves scale/intercept bias."""
        if len(self.terms) == 0:
            return
        self.eval()
        with torch.no_grad():
            cols = []
            for m in self.terms:
                p = m(X_tr)
                cols.append((p.squeeze(-1) if p.ndim > 1 else p).double())
            P = torch.stack(cols, dim=1)  # (N, K)
            K = P.shape[1]
            A = torch.cat([torch.ones((P.shape[0], 1), device=P.device, dtype=torch.float64), P], dim=1)
            y_d = y_tr.double() - float(self.base_mean)
            # Ridge shrink toward (0, 1, 1, ..., 1)
            reg = torch.diag(torch.tensor([1e-4] + [ridge] * K, device=P.device, dtype=torch.float64))
            prior = torch.tensor([0.0] + [1.0] * K, device=P.device, dtype=torch.float64)
            theta = torch.linalg.solve(A.T @ A + reg, A.T @ y_d + reg @ prior)
            self.recal_bias = float(theta[0].item())
            self.term_scales = [float(theta[k + 1].item()) for k in range(K)]

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        out = torch.full((X.shape[0],), self.base_mean + self.recal_bias, device=X.device, dtype=X.dtype)
        for i, m in enumerate(self.terms):
            p = m(X)
            if p.ndim > 1:
                p = p.squeeze(-1)
            sc = self.term_scales[i] if i < len(self.term_scales) else 1.0
            out = out + sc * p
        return out

    def total_k_eff(self) -> int:
        return 1 + sum(int(m.get("k_eff", 1)) for m in self.term_meta)


def _mdl_score(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    k_eff: int,
    n_train: int,
    likelihood: str = "gaussian",
) -> dict:
    """Held-out prequential NLL + calibrated active-parameter parsimony (Gaussian or Bernoulli BCE)."""
    mse = float(torch.mean((y_true - y_pred) ** 2).item())
    var = max(float(torch.var(y_true).item()), 1e-8)
    r2 = 1.0 - mse / var
    if likelihood == "binary":
        p = torch.clamp(y_pred.double(), 1e-5, 1.0 - 1e-5)
        yd = y_true.double()
        nll_bits = float((-torch.mean(yd * torch.log2(p) + (1.0 - yd) * torch.log2(1.0 - p))).item())
    else:
        sigma2 = max(mse, 1e-6)
        nll_bits = 0.5 * math.log2(2.0 * math.pi * math.e * sigma2)
    param_bits = (0.25 * int(k_eff)) / float(max(n_train, 1))
    return {
        "val_mse": round(mse, 5),
        "val_r2": round(r2, 4),
        "nll_bits": round(nll_bits, 4),
        "param_bits": round(param_bits, 4),
        "mdl_bits": round(nll_bits + param_bits, 4),
        "k_eff": int(k_eff),
    }


def _eval_with_candidate(
    composed: ComposedAbstractionModel,
    cand_mod: nn.Module,
    cand_k_eff: int,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    n_train: int,
    likelihood: str = "gaussian",
) -> dict:
    with torch.no_grad():
        base_pred = composed(X_va)
        c_pred = cand_mod(X_va)
        if c_pred.ndim > 1:
            c_pred = c_pred.squeeze(-1)
        return _mdl_score(y_va, base_pred + c_pred, composed.total_k_eff() + cand_k_eff, n_train, likelihood=likelihood)


def run_simple_round(
    composed: ComposedAbstractionModel,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    weights_tr: torch.Tensor | None = None,
    seed: int = 0,
) -> dict | None:
    """Tier 0 (`simple`): ultra-fast global composition / additive background peel."""
    with torch.no_grad():
        res_tr = y_tr - composed(X_tr)
        res_va = y_va - composed(X_va)
    sk = FQWSkeleton("perm", "w1", "sum", "identity")
    cand = fit_fqw_skeleton(
        sk, X_tr, res_tr, X_va, res_va, weights_tr=weights_tr,
        n_restarts=1, steps=120, lr=0.08, seed=seed,
    )
    cand["source"] = "SIMPLE"
    return cand


def run_fqw_jth_round(
    composed: ComposedAbstractionModel,
    blackbox_fn,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    weights_tr: np.ndarray | None = None,
    fqw_tier: str = "standard",
    local_w: int = 8,
    max_seconds: float | None = None,
    seed: int = 0,
) -> dict:
    """Tier 1 (`fqw_jth`): zero-prior Finite Quotiented Wolfram + local Jacobian/Hessian on residual."""
    with torch.no_grad():
        res_tr = y_tr - composed(X_tr)
        res_va = y_va - composed(X_va)

    def _residual_bb_fn(x: torch.Tensor) -> torch.Tensor:
        out_bb = blackbox_fn(x)
        if out_bb.ndim > 1:
            out_bb = out_bb.squeeze(-1)
        # Differentiable residual: grad_x(f_AI - f_bio) and Hess_x(f_AI - f_bio) cancel explained mechanisms!
        return out_bb - composed(x)

    fqw_out = discover_abstraction_fqw(
        _residual_bb_fn, X_tr, res_tr, X_va, res_va,
        weights_tr=weights_tr, local_w=local_w, fqw_tier=fqw_tier,
        max_seconds=max_seconds, seed=seed,
    )
    winner = fqw_out["winner"]
    winner["fqw_meta"] = {
        "fqw_tier": fqw_out["fqw_tier"],
        "n_syntactic": fqw_out["n_syntactic"],
        "n_quotient": fqw_out["n_quotient"],
        "budget_hit": fqw_out["budget_hit"],
        "elapsed_s": fqw_out["elapsed_s"],
        "geometry_profile": fqw_out["geometry_profile"],
    }
    return winner


def run_eki_round(
    composed: ComposedAbstractionModel,
    eki_priors: list[EKIPrior],
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    weights_tr: torch.Tensor | None = None,
    used_prior_names: set[str] | None = None,
    steps: int = 180,
    seed: int = 0,
) -> dict | None:
    """Tier 2 (`eki`): evaluate all unused Human/LLM `EKIPrior` candidates on the current residual
    and return the best one by held-out MDL (subject to the caller's reversible MDL gate!)."""
    if not eki_priors:
        return None
    used = used_prior_names or set()
    with torch.no_grad():
        res_tr = y_tr - composed(X_tr)
        res_va = y_va - composed(X_va)

    best = None
    scored_all = []
    for i, pr in enumerate(eki_priors):
        if pr.name in used:
            continue
        ev = evaluate_eki_prior(pr, X_tr, res_tr, X_va, res_va, weights_tr=weights_tr, steps=steps, seed=seed + i)
        scored_all.append({
            "prior_name": pr.name,
            "source": pr.source,
            "val_r2": ev["val_r2"],
            "mdl_bits": ev["mdl_bits"],
            "k_eff": ev["k_eff"],
        })
        if best is None or ev["mdl_bits"] < best["mdl_bits"]:
            best = ev
    if best is not None:
        best["eki_candidates_evaluated"] = scored_all
    return best


class _FeatureKeeperLinearResidual(nn.Module):
    """Sparse linear residual module over features selected by `FeatureKeeperProposerBridge`."""

    def __init__(self, feature_indices: list[int], weights: np.ndarray, bias: float, c_in: int, l_in: int):
        super().__init__()
        self.feature_indices = list(feature_indices)
        self.c_in = int(c_in)
        self.l_in = int(l_in)
        self.register_buffer("w", torch.as_tensor(weights, dtype=torch.float32))
        self.register_buffer("b", torch.tensor(float(bias), dtype=torch.float32))

    def _extract_bank(self, X: torch.Tensor) -> torch.Tensor:
        comp = X.mean(dim=2)  # (N, C)
        flat = X.reshape(X.shape[0], -1)  # (N, C*L)
        return torch.cat([comp, flat], dim=1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        bank = self._extract_bank(X)
        sel = bank[:, self.feature_indices]
        return sel @ self.w + self.b


def run_feature_keeper_round(
    composed: ComposedAbstractionModel,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    round_idx: int = 1,
    alpha: float = 0.05,
    top_k: int = 8,
    seed: int = 0,
) -> dict | None:
    """Tier 0.5 (`feature_keeper`): exact O(N) conditional Feature-Keeper conformal screen
    (`Y* = y_hat + perm(r)`) over composition + positional features. Returns None cleanly
    when no candidate clears the conformal FWER + telescoping Kraft floor!"""
    with torch.no_grad():
        y_pred_tr = composed(X_tr).detach().cpu().numpy()
        y_tr_np = y_tr.detach().cpu().numpy()
        x_np = X_tr.detach().cpu().numpy()
    N, C_in, L_in = x_np.shape
    phi_comp = x_np.mean(axis=2)
    phi_flat = x_np.reshape(N, -1)
    Phi_tr = np.concatenate([phi_comp, phi_flat], axis=1).astype(np.float64)
    names = [f"comp_c{c}" for c in range(C_in)] + [
        f"c{c}_p{p}" for c in range(C_in) for p in range(L_in)
    ]
    bridge = FeatureKeeperProposerBridge(task="regression", n_null=39, alpha=float(alpha))
    scr = bridge.screen_candidates(
        y_tr_np, y_pred_tr, Phi_tr, feature_names=names,
        round_idx=round_idx, top_k=top_k, seed=seed,
    )
    if scr["stopped"] or not scr["accepted_ids"]:
        return None

    ids = list(scr["accepted_ids"])
    res_tr = y_tr_np - y_pred_tr
    A = Phi_tr[:, ids]
    A_aug = np.concatenate([A, np.ones((N, 1), dtype=np.float64)], axis=1)
    reg = 1e-3 * np.eye(len(ids) + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    coef = np.linalg.solve(A_aug.T @ A_aug + reg, A_aug.T @ res_tr)
    mod = _FeatureKeeperLinearResidual(ids, coef[:-1], float(coef[-1]), C_in, L_in).to(X_tr.device)
    return {
        "model": mod,
        "k_eff": max(1, len(ids)),
        "name": f"FeatureKeeper({len(ids)}f:{','.join(scr['accepted_names'][:3])})",
        "source": "FEATURE_KEEPER",
        "feature_keeper_meta": {
            "accepted_names": list(scr["accepted_names"]),
            "floor_bits": scr["floor_bits"],
            "top_cmi_bits": scr["top_cmi_bits"],
        },
    }


def run_mixed_self_abstraction(
    blackbox_fn,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    eki_priors: list[EKIPrior] | None = None,
    schedule: tuple[str, ...] = ("simple", "fqw_jth", "eki", "fqw_jth"),
    fqw_tier: str = "standard",
    escalate_fqw_to_expanded: bool = False,
    compose_in_latent_energy: bool = True,
    algo_library_priors: list[EKIPrior] | None = None,
    algo_involution: tuple[int, ...] | None = None,
    pool_stride_l2: int = 4,
    local_w: int = 8,
    min_mdl_gain_bits: float = 0.02,
    gate_mode: str = "kraft",  # "kraft" (exact anytime Telescoping Kraft Guard) | "legacy"
    target_type: str = "auto",  # "auto" | "gaussian" | "binary" (native Bernoulli BCE on {0, 1})
    kraft_alpha: float = 0.05,
    sigma_noise: float | None = None,
    early_stop_on_saturation: bool = False,
    enable_fluid_switch: bool = False,
    fluid_source: str = "polygenic_conv",  # "polygenic_conv" | "blackbox" | "auto"
    fluid_rc_equivariant: bool = True,
    fluid_steps: int = 160,
    max_round_seconds: float | None = None,
    compress_at_end: bool = True,
    null_strategy: str = "auto",
    feature_keeper_alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Unified multi-round 3-scale self-abstraction supporting:
      - `simple`           : Tier 0 fast global composition peel
      - `fqw_jth`          : Tier 1 zero-prior FQW-JTH (`fast` | `standard` | `expanded`)
      - `hierarchical_fqw` : Scale 2 Hierarchical FQW on coarse-grained Level-1 averages `Z_L2`
      - `eki`              : Tier 2 soft revisable Human/LLM `EKIPrior` injection
      - `algo_eki`         : Scale 3 algorithm-mined `EKI:algo_library` (Grand-Canonical Order-1,
                             Orthogonal Order-2 Lag, Spectral FFT, Hierarchical Low-Rank Contacts)
    Plus optional **Latent-Energy Composition** (`compose_in_latent_energy=True`) allowing
    subsequent terms to compose directly INSIDE a discovered Boltzmann sigmoid envelope!
    """
    t_start = time.perf_counter()
    N_tr, C_in, L_in = X_tr.shape
    likelihood = (
        ("binary" if _is_binary_target(y_tr) else "gaussian")
        if target_type == "auto"
        else str(target_type)
    )
    composed = ComposedAbstractionModel(base_mean=float(torch.mean(y_tr).item())).to(X_tr.device)

    with torch.no_grad():
        ai_tr_pred = blackbox_fn(X_tr).squeeze(-1).cpu().numpy()
        y_tr_np = y_tr.cpu().numpy()
        cur_stats = _mdl_score(y_va, composed(X_va), composed.total_k_eff(), N_tr, likelihood=likelihood)

    history = [{"round": 0, "tier": "init_mean", "accepted": True, **cur_stats}]
    used_priors: set[str] = set()
    fqw_rounds_done = 0
    last_hess_pairs: list[tuple[int, int]] = []
    N_va = int(y_va.numel())
    controller_action = "CONTINUE_PINGPONG"
    consecutive_rejects = 0
    rounds_executed = 0

    for r_idx, tier in enumerate(schedule, start=1):
        # Problem 1 Exact Information-Theoretic Noise-Floor Early-Stop (`CERTIFIED_DONE`, Thm 9):
        # Only certify done when TOTAL excess bits above N_va * sigma_noise^2 cannot clear
        # half the round's Kraft selection surcharge (never use a fixed % MSE cutoff!).
        if gate_mode == "kraft" and sigma_noise is not None and sigma_noise > 0.0:
            with torch.no_grad():
                rss_va_cur = float(torch.sum((y_va - composed(X_va)) ** 2).item())
            excess_bits = (rss_va_cur - float(N_va) * (sigma_noise ** 2)) / (
                2.0 * (sigma_noise ** 2) * math.log(2.0)
            )
            if excess_bits <= 0.5 * kraft_selection_bits(4, r_idx, alpha=kraft_alpha):
                controller_action = "CERTIFIED_DONE"
                history.append({
                    "round": r_idx, "tier": tier, "accepted": False,
                    "reason": "certified_noise_floor", "excess_bits": round(excess_bits, 3),
                    **cur_stats,
                })
                break

        rounds_executed = r_idx
        t_r = time.perf_counter()
        with torch.no_grad():
            bio_tr_np = composed(X_tr).cpu().numpy()
        w_adv_np = _compute_continuous_ai_advantage(y_tr_np, bio_tr_np, ai_tr_pred)
        w_adv_t = torch.from_numpy(w_adv_np.astype(np.float32)).to(X_tr.device)

        cand = None
        replace_cand = None
        latent_cand_pack = None
        only_linear_simple = (
            len(composed.terms) >= 1
            and composed.latent_envelope_idx is None
            and all(m.get("source") == "SIMPLE" for m in composed.term_meta)
        )

        if tier == "simple":
            cand = run_simple_round(composed, X_tr, y_tr, X_va, y_va, weights_tr=w_adv_t, seed=seed + r_idx)
        elif tier == "feature_keeper":
            cand = run_feature_keeper_round(
                composed, X_tr, y_tr, X_va, y_va,
                round_idx=r_idx, alpha=float(feature_keeper_alpha), seed=seed + 19 * r_idx,
            )
        elif tier == "fqw_jth":
            use_tier = "expanded" if (escalate_fqw_to_expanded and fqw_rounds_done >= 1) else fqw_tier
            cand = run_fqw_jth_round(
                composed, blackbox_fn, X_tr, y_tr, X_va, y_va,
                weights_tr=w_adv_np, fqw_tier=use_tier, local_w=local_w,
                max_seconds=max_round_seconds, seed=seed + 13 * r_idx,
            )
            if only_linear_simple:
                # Nonlinear Boltzmann gates cannot compose additively after linear SIMPLE without breaking monotonicity;
                # ALSO allow FQW-JTH to compete as a clean full replacement of the linear SIMPLE baseline!
                fresh_comp = ComposedAbstractionModel(base_mean=float(composed.base_mean)).to(X_tr.device)
                replace_cand = run_fqw_jth_round(
                    fresh_comp, blackbox_fn, X_tr, y_tr, X_va, y_va,
                    weights_tr=None, fqw_tier=use_tier, local_w=local_w,
                    max_seconds=max_round_seconds, seed=seed + 13 * r_idx,
                )
            fqw_rounds_done += 1
            hp = cand.get("fqw_meta", {}).get("geometry_profile", {}).get("top_hessian_pairs", [])
            if hp:
                last_hess_pairs = [tuple(p) for p in hp]
        elif tier == "hierarchical_fqw":
            with torch.no_grad():
                res_tr = y_tr - composed(X_tr)
                res_va = y_va - composed(X_va)
            cand = run_hierarchical_fqw_round(
                list(composed.terms), X_tr, res_tr, X_va, res_va,
                weights_tr=w_adv_t, pool_stride=pool_stride_l2, seed=seed + 23 * r_idx,
            )
        elif tier in ("eki", "algo_eki"):
            if tier == "algo_eki" and algo_library_priors is None and len(composed.terms) >= 1:
                # Refresh sparse contact candidates from the CURRENT differentiable residual Hessian!
                from .abstraction_discovery import profile_blackbox_geometry
                def _cur_res_bb(x: torch.Tensor) -> torch.Tensor:
                    ob = blackbox_fn(x)
                    return (ob.squeeze(-1) if ob.ndim > 1 else ob) - composed(x)
                prof_res = profile_blackbox_geometry(
                    _cur_res_bb, X_tr[: min(len(X_tr), 120)],
                    weights=w_adv_np[: min(len(X_tr), 120)],
                    window_width=local_w, n_hess_samples=16, n_hess_pairs=16, seed=seed + r_idx,
                )
                hp_res = prof_res.get("top_hessian_pairs", [])
                if hp_res:
                    last_hess_pairs = [tuple(p) for p in hp_res]

            priors_use = (
                list(eki_priors or [])
                if tier == "eki"
                else (
                    list(algo_library_priors)
                    if algo_library_priors is not None
                    else build_algo_library_eki_priors(
                        C=C_in, L=L_in, contact_pairs=last_hess_pairs or None,
                        involution=algo_involution, local_w=local_w,
                    )
                )
            )
            cand = run_eki_round(
                composed, priors_use, X_tr, y_tr, X_va, y_va,
                weights_tr=w_adv_t, used_prior_names=used_priors, seed=seed + 17 * r_idx,
            )

            # Latent-Energy Composition check: if a nonlinear sigmoid envelope is active, ALSO try
            # composing each unused custom/contact EKI prior directly INSIDE the latent free energy!
            if compose_in_latent_energy and composed.latent_envelope_idx is not None:
                env = composed.terms[composed.latent_envelope_idx]
                with torch.no_grad():
                    other_tr = composed(X_tr) - env(X_tr)
                    other_va = composed(X_va) - env(X_va)
                y_env_tr = y_tr - other_tr
                y_env_va = y_va - other_va
                best_lat_mdl = float("inf")
                for p_i, pr in enumerate(priors_use):
                    if pr.name in used_priors or pr.kind not in ("custom_module", "contact_pairs"):
                        continue
                    torch.manual_seed(seed + 31 * r_idx + p_i)
                    if pr.kind == "custom_module":
                        d_mod = pr.payload(C_in, L_in) if callable(pr.payload) else pr.payload
                    else:
                        from .algo_library_eki import HierarchicalPairwiseContactModule
                        d_mod = HierarchicalPairwiseContactModule(C_in, L_in, pairs=list(pr.payload), rank=2)
                    d_fit, y_sc, info_lat = fit_latent_energy_candidate(
                        env, d_mod, X_tr, y_env_tr, X_va, y_env_va, weights_tr=w_adv_t, steps=220, lr=0.04
                    )
                    st_lat = _mdl_score(
                        y_va, other_va + info_lat["va_pred"],
                        composed.total_k_eff() + int(info_lat["k_eff"]), N_tr,
                    )
                    if st_lat["mdl_bits"] < best_lat_mdl:
                        best_lat_mdl = st_lat["mdl_bits"]
                        latent_cand_pack = {
                            "delta_mod": d_fit,
                            "y_scale": y_sc,
                            "y_shift": info_lat["y_shift"],
                            "stats": st_lat,
                            "k_eff": int(info_lat["k_eff"]),
                            "name": f"LatentEKI:{pr.name}",
                            "prior_name": pr.name,
                            "source": f"{pr.source}[latent_energy]",
                            "citation": pr.citation,
                        }
        elif tier == "minloop_san":
            cand = run_minloop_san_round(
                composed, blackbox_fn, X_tr, y_tr, X_va, y_va,
                weights_tr=w_adv_t, local_w=local_w, seed=seed + 29 * r_idx,
            )
            if only_linear_simple:
                fresh_comp = ComposedAbstractionModel(base_mean=float(composed.base_mean)).to(X_tr.device)
                replace_cand = run_minloop_san_round(
                    fresh_comp, blackbox_fn, X_tr, y_tr, X_va, y_va,
                    weights_tr=None, local_w=local_w, seed=seed + 29 * r_idx,
                )
        else:
            raise ValueError(
                f"Unknown schedule tier={tier!r}; expected 'simple', 'feature_keeper', 'fqw_jth', 'hierarchical_fqw', 'minloop_san', 'eki', or 'algo_eki'"
            )

        if cand is None and replace_cand is None and latent_cand_pack is None:
            history.append({
                "round": r_idx, "tier": tier, "accepted": False, "reason": "no_candidate",
                "elapsed_s": round(time.perf_counter() - t_r, 3), **cur_stats,
            })
            continue

        # Reversible MDL gate: pick strictly best among output-additive, direct replacement (over linear SIMPLE), and latent-energy!
        trial_stats_out = (
            _eval_with_candidate(composed, cand["model"], int(cand["k_eff"]), X_va, y_va, N_tr, likelihood=likelihood)
            if cand is not None else None
        )
        trial_stats_rep = None
        if replace_cand is not None:
            fresh_ev = ComposedAbstractionModel(base_mean=float(composed.base_mean)).to(X_tr.device)
            trial_stats_rep = _eval_with_candidate(
                fresh_ev, replace_cand["model"], int(replace_cand["k_eff"]), X_va, y_va, N_tr, likelihood=likelihood
            )

        best_mode = "out"
        trial_stats = trial_stats_out
        if trial_stats_rep is not None and (trial_stats is None or trial_stats_rep["mdl_bits"] < trial_stats["mdl_bits"]):
            best_mode = "replace"
            trial_stats = trial_stats_rep
        if latent_cand_pack is not None and (trial_stats is None or latent_cand_pack["stats"]["mdl_bits"] < trial_stats["mdl_bits"]):
            best_mode = "latent"
            trial_stats = latent_cand_pack["stats"]

        use_latent = (best_mode == "latent")
        use_replace = (best_mode == "replace")

        if use_latent:
            cand_name = latent_cand_pack["name"]
            cand_source = latent_cand_pack["source"]
            cand_k_eff = int(latent_cand_pack["k_eff"])
            with torch.no_grad():
                env_cur = composed.terms[composed.latent_envelope_idx]
                trial_pred_va = (composed(X_va) - env_cur(X_va)) + latent_cand_pack["stats"].get("_va_pred", torch.zeros_like(y_va))
        elif use_replace:
            cand_name = replace_cand["name"]
            cand_source = replace_cand.get("source", tier)
            cand_k_eff = int(replace_cand["k_eff"])
            with torch.no_grad():
                p_r = replace_cand["model"](X_va)
                trial_pred_va = float(composed.base_mean) + (p_r.squeeze(-1) if p_r.ndim > 1 else p_r)
        else:
            cand_name = cand["name"]
            cand_source = cand.get("source", tier)
            cand_k_eff = int(cand["k_eff"])
            with torch.no_grad():
                p_c = cand["model"](X_va)
                trial_pred_va = composed(X_va) + (p_c.squeeze(-1) if p_c.ndim > 1 else p_c)

        # Compute exact total-bit validation gain & Telescoping Kraft threshold vs. legacy per-sample cutoff
        chosen_cand = replace_cand if use_replace else cand
        if tier == "simple":
            M_t = 1
        elif tier == "fqw_jth":
            M_t = int((chosen_cand or {}).get("fqw_meta", {}).get("n_quotient", 16))
        elif tier in ("eki", "algo_eki"):
            M_t = max(1, len((chosen_cand or {}).get("eki_candidates_evaluated", [1])))
        else:
            M_t = 4

        with torch.no_grad():
            cur_pred_va = composed(X_va)
        if use_latent:
            # Compute total NLL gain directly from validated MSE ratio when latent wrapper is used
            rss0 = float(torch.sum((y_va - cur_pred_va) ** 2).item())
            rss1 = float(trial_stats["val_mse"]) * float(N_va)
            if sigma_noise is not None and sigma_noise > 0.0:
                s2 = max(float(sigma_noise) ** 2, rss1 / max(float(N_va), 1.0), 1e-9)
                total_gain_bits = (rss0 - rss1) / (2.0 * s2 * math.log(2.0))
            else:
                total_gain_bits = 0.5 * float(N_va) * math.log2(max(rss0, 1e-12) / max(rss1, 1e-12))
        else:
            total_gain_bits = exact_total_nll_gain_bits(
                y_va, cur_pred_va, trial_pred_va, sigma_noise=sigma_noise, likelihood=likelihood
            )

        mdl_gain = cur_stats["mdl_bits"] - trial_stats["mdl_bits"]
        if gate_mode == "legacy":
            sel_margin = max(min_mdl_gain_bits, 0.01 * math.log2(2.0 + r_idx))
            accepted = mdl_gain > sel_margin
            req_total_bits = sel_margin * float(N_va)
        else:
            # Problem 1 Exact Anytime Telescoping Kraft Guard (total bits on N_va)
            s_kraft = kraft_selection_bits(M_t, r_idx, alpha=kraft_alpha)
            param_total_bits = 0.25 * float(cand_k_eff) * (float(N_va) / float(max(N_tr, 1)))
            req_total_bits = s_kraft + param_total_bits
            sel_margin = req_total_bits / float(max(N_va, 1))
            accepted = total_gain_bits > req_total_bits

        entry = {
            "round": r_idx,
            "tier": tier,
            "source": cand_source,
            "candidate_name": cand_name,
            "composed_in_latent_energy": bool(use_latent),
            "replaced_linear_simple": bool(use_replace),
            "accepted": bool(accepted),
            "mdl_gain_bits": round(float(mdl_gain), 4),
            "sel_margin_bits": round(float(sel_margin), 4),
            "total_gain_bits": round(float(total_gain_bits), 3),
            "req_total_bits": round(float(req_total_bits), 3),
            "M_t": int(M_t),
            "elapsed_s": round(time.perf_counter() - t_r, 3),
        }
        if chosen_cand is not None and "fqw_meta" in chosen_cand:
            entry["fqw_meta"] = chosen_cand["fqw_meta"]
        if chosen_cand is not None and "eki_candidates_evaluated" in chosen_cand:
            entry["eki_candidates_evaluated"] = chosen_cand["eki_candidates_evaluated"]

        if accepted:
            consecutive_rejects = 0
            if use_latent:
                composed.add_latent_energy_term(
                    latent_cand_pack["delta_mod"],
                    latent_cand_pack["y_scale"],
                    latent_cand_pack["y_shift"],
                    {
                        "round": r_idx,
                        "name": latent_cand_pack["name"],
                        "source": latent_cand_pack["source"],
                        "k_eff": int(latent_cand_pack["k_eff"]),
                        "prior_name": latent_cand_pack["prior_name"],
                        "citation": latent_cand_pack["citation"],
                    },
                )
                used_priors.add(latent_cand_pack["prior_name"])
            else:
                if use_replace:
                    while len(composed.terms) > 0:
                        composed.remove_term(0)
                composed.add_term(chosen_cand["model"], {
                    "round": r_idx,
                    "name": chosen_cand["name"],
                    "source": chosen_cand.get("source", tier),
                    "k_eff": int(chosen_cand["k_eff"]),
                    "extracted_pfm": chosen_cand.get("extracted_pfm"),
                    "prior_name": chosen_cand.get("prior_name"),
                    "citation": chosen_cand.get("citation"),
                })
                if chosen_cand.get("prior_name"):
                    used_priors.add(chosen_cand["prior_name"])
                if use_replace and chosen_cand.get("fqw_meta"):
                    hp_r = chosen_cand["fqw_meta"].get("geometry_profile", {}).get("top_hessian_pairs", [])
                    if hp_r:
                        last_hess_pairs = [tuple(p) for p in hp_r]
            cur_stats = trial_stats
        else:
            consecutive_rejects += 1
        entry.update(cur_stats)
        history.append(entry)

        if early_stop_on_saturation and consecutive_rejects >= 2:
            controller_action = "EXIT_TO_INNOVATE"
            break

    # Natural-frequency readout recalibration (strictly on unweighted TRAIN, accepted iff val improves!)
    if gate_mode == "kraft" and len(composed.terms) >= 1:
        old_scales = list(composed.term_scales)
        old_bias = float(composed.recal_bias)
        composed.recalibrate_readout_on_natural_train(X_tr, y_tr)
        with torch.no_grad():
            st_recal = _mdl_score(y_va, composed(X_va), composed.total_k_eff(), N_tr, likelihood=likelihood)
        if st_recal["nll_bits"] < cur_stats["nll_bits"]:
            cur_stats = st_recal
        else:
            composed.term_scales = old_scales
            composed.recal_bias = old_bias

    # Problem 2 Fluid-vs-Crystal MDL Switch (optional post-Crystal continuous residual adapter):
    # Unlocks ONLY when remaining dense/polygenic residual clears `b_sw + kraft_selection_bits`
    # on held-out validation data (stays OFF on pure sparse worlds -> 0% false unlock!).
    fluid_unlocked = False
    fluid_gain_bits = 0.0
    if enable_fluid_switch:
        t_fl = time.perf_counter()
        best_fl, m_fl = fit_fluid_residual_candidates(
            composed, blackbox_fn, X_tr, y_tr, X_va, y_va,
            fluid_source=fluid_source,
            rc_equivariant=fluid_rc_equivariant,
            steps=fluid_steps,
            likelihood=likelihood,
            seed=seed + 777,
        )
        if best_fl is not None and m_fl > 0:
            with torch.no_grad():
                cur_pred_va = composed(X_va)
            fluid_gain_bits = exact_total_nll_gain_bits(
                y_va, cur_pred_va, best_fl["va_pred"], sigma_noise=sigma_noise, likelihood=likelihood
            )
            r_fl = rounds_executed + 1
            b_sw = 2.0
            param_fl = 0.25 * float(best_fl["k_eff"]) * (float(N_va) / float(max(N_tr, 1)))
            req_fl_bits = b_sw + kraft_selection_bits(m_fl, r_fl, alpha=kraft_alpha) + param_fl
            fl_stats = _mdl_score(
                y_va, best_fl["va_pred"], composed.total_k_eff() + int(best_fl["k_eff"]), N_tr, likelihood=likelihood
            )
            fl_accepted = fluid_gain_bits > req_fl_bits
            fl_entry = {
                "round": r_fl,
                "tier": "fluid_switch",
                "source": best_fl["source"],
                "candidate_name": best_fl["name"],
                "accepted": bool(fl_accepted),
                "total_gain_bits": round(float(fluid_gain_bits), 3),
                "req_total_bits": round(float(req_fl_bits), 3),
                "M_t": int(m_fl),
                "elapsed_s": round(time.perf_counter() - t_fl, 3),
            }
            if fl_accepted:
                fluid_unlocked = True
                composed.add_term(best_fl["model"], {
                    "round": r_fl,
                    "name": best_fl["name"],
                    "source": best_fl["source"],
                    "k_eff": int(best_fl["k_eff"]),
                })
                cur_stats = fl_stats
            fl_entry.update(cur_stats)
            history.append(fl_entry)

    # Optional downward MDL compression pass (only prune top-level additive terms when >1)
    pruned_terms = []
    if compress_at_end and len(composed.terms) > 1 and len(composed.terms) == len(composed.term_meta):
        improved = True
        while improved and len(composed.terms) > 1:
            improved = False
            for idx in range(len(composed.terms)):
                with torch.no_grad():
                    sc_i = composed.term_scales[idx] if idx < len(composed.term_scales) else 1.0
                    y_minus = composed(X_va) - sc_i * composed.terms[idx](X_va).squeeze(-1)
                k_minus = composed.total_k_eff() - int(composed.term_meta[idx]["k_eff"])
                st_minus = _mdl_score(y_va, y_minus, k_minus, N_tr, likelihood=likelihood)
                if st_minus["mdl_bits"] <= cur_stats["mdl_bits"] - 1e-4:
                    pruned_terms.append(composed.term_meta[idx]["name"])
                    composed.remove_term(idx)
                    cur_stats = st_minus
                    improved = True
                    break

    # Final Problem 1 4-Way Controller Status Diagnosis
    with torch.no_grad():
        final_rss_va = float(torch.sum((y_va - composed(X_va)) ** 2).item())
    if controller_action != "CERTIFIED_DONE":
        if sigma_noise is not None and sigma_noise > 0.0:
            ex_b = (final_rss_va - float(N_va) * (sigma_noise ** 2)) / (
                2.0 * (sigma_noise ** 2) * math.log(2.0)
            )
            if ex_b <= 0.5 * kraft_selection_bits(4, max(rounds_executed, 1), alpha=kraft_alpha):
                controller_action = "CERTIFIED_DONE"
            else:
                controller_action = "EXIT_TO_INNOVATE"
        elif len(composed.term_meta) == 0:
            controller_action = "ARCHIVE_DORMANT"
        elif consecutive_rejects > 0 and not fluid_unlocked:
            controller_action = "EXIT_TO_INNOVATE"
        else:
            controller_action = "CONTINUE_PINGPONG"

    fk_audit = None
    if null_strategy == "feature_keeper":
        with torch.no_grad():
            y_pred_final = composed(X_tr).detach().cpu().numpy()
            x_np_final = X_tr.detach().cpu().numpy()
        phi_f = np.concatenate(
            [x_np_final.mean(axis=2), x_np_final.reshape(len(x_np_final), -1)], axis=1
        ).astype(np.float64)
        fk_task = "binary" if likelihood == "binary" else "regression"
        fk_scr = FeatureKeeperProposerBridge(
            task=fk_task, n_null=39, alpha=float(feature_keeper_alpha)
        ).screen_candidates(y_tr_np, y_pred_final, phi_f, round_idx=len(schedule) + 1, seed=seed + 999)
        fk_audit = {
            "residual_stopped": bool(fk_scr["stopped"]),
            "floor_bits": fk_scr["floor_bits"],
            "top_residual_cmi_bits": fk_scr["top_cmi_bits"],
            "n_remaining_candidates": len(fk_scr["accepted_ids"]),
        }

    out_dict = {
        "schedule": list(schedule),
        "fqw_tier": fqw_tier,
        "gate_mode": gate_mode,
        "likelihood": likelihood,
        "controller_action": controller_action,
        "rounds_executed": rounds_executed,
        "fluid_unlocked": bool(fluid_unlocked),
        "fluid_gain_bits": round(float(fluid_gain_bits), 3),
        "final_stats": cur_stats,
        "total_elapsed_s": round(time.perf_counter() - t_start, 3),
        "n_accepted_terms": len(composed.term_meta),
        "pruned_terms": pruned_terms,
        "term_provenance": [
            {k: v for k, v in m.items() if k != "extracted_pfm"}
            for m in composed.term_meta
        ],
        "history": history,
        "model": composed,
    }
    if fk_audit is not None:
        out_dict["feature_keeper_audit"] = fk_audit
    return out_dict
