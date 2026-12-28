"""Existing Knowledge Injector (EKI) — Soft, Revisable Prior Interface for Humans & LLMs.

Strictly separated from zero-prior brute-force discovery (`FQW-JTH`) so provenance is
always auditable (`source = "EKI:human" | "EKI:llm" | "EKI:database"` vs `"FQW-JTH"`).

Every EKI injection obeys the Soft-Prior Integration Law (`MetaLearningTheory.lean`):
  - Enters as a **soft, revisable** candidate (never rigid/hard-coded),
  - Competes on the exact same held-out MDL scoreboard as `SIMPLE` and `FQW-JTH`,
  - Includes a learnable residual delta (`W_prior + delta`) anchored softly to the prior,
  - If valid -> strict MDL & sample-efficiency gain; if wrong -> rejected by the MDL gate!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fqw_engine import FQWOperator, FQWSkeleton, fit_fqw_skeleton


@dataclass
class EKIPrior:
    """Structured existing-knowledge candidate proposed by a Human scientist or an LLM."""
    name: str
    kind: str                          # "pfm_motif" | "contact_pairs" | "skeleton_hint" | "custom_module"
    payload: object                    # PFM (4, W) ndarray | list[(i,j)] | FQWSkeleton | nn.Module factory
    source: str = "EKI:human"          # "EKI:human" | "EKI:llm" | "EKI:database"
    rationale: str = ""
    citation: str | None = None
    anchor_l2: float = 0.25            # Soft L2 tether toward prior (sum-squared delta_W; larger = stronger prior)
    metadata: dict = field(default_factory=dict)


class SoftAnchoredPWMModule(nn.Module):
    """Soft, revisable double-stranded Boltzmann PWM initialized from an EKI PFM prior.

    Parameterizes `W = W_prior + delta_W` with a soft L2 anchor on `delta_W` so a valid
    prior starts near the optimum (fast convergence, fewer effective bits), while a slightly
    corrupted prior can be continuously revised by data (`delta_W != 0`)!
    """

    def __init__(self, pfm_prior: np.ndarray, stranded: bool = False):
        super().__init__()
        p = np.asarray(pfm_prior, dtype=np.float64)
        p = np.clip(p, 1e-3, 1.0)
        p = p / p.sum(axis=0, keepdims=True)
        w0 = np.log(p / 0.25)
        w0 = w0 - w0.mean(axis=0, keepdims=True)
        # Normalize W_prior to O(1) Boltzmann energy scale so step-1 gradients never smash delta_W
        w0 = w0 / (float(np.sqrt(np.mean(w0 ** 2))) + 1e-6) * 0.55
        self.register_buffer("W_prior", torch.from_numpy(w0.astype(np.float32)).unsqueeze(0))  # (1, C, W)
        self.delta_W = nn.Parameter(torch.zeros_like(self.W_prior))
        self.stranded = bool(stranded)
        self.out_scale = nn.Parameter(torch.tensor([0.5]))
        self.out_bias = nn.Parameter(torch.zeros(1))
        self.log_beta = nn.Parameter(torch.tensor(math.log(2.5)))

    def forward(self, X: torch.Tensor, beta_override: float | None = None) -> torch.Tensor:
        W = self.W_prior + self.delta_W
        Wc = W - W.mean(dim=1, keepdim=True)
        s_fwd = F.conv1d(X, Wc)
        if self.stranded:
            s_all = s_fwd
        else:
            s_rev = F.conv1d(X, torch.flip(Wc, dims=[1, 2]))
            s_all = torch.cat([s_fwd, s_rev], dim=-1)
        beta = beta_override if beta_override is not None else float(torch.clamp(self.log_beta.exp(), 0.5, 6.0).item())
        pooled = (1.0 / beta) * torch.logsumexp(beta * s_all, dim=-1).squeeze(1)
        return self.out_scale * pooled + self.out_bias

    def anchor_penalty(self) -> torch.Tensor:
        return (self.delta_W ** 2).sum()

    def effective_param_count(self) -> int:
        # Soft-prior MDL credit: unchanged entries pay ~0 extra bits; revised entries pay full bits!
        with torch.no_grad():
            d_rms = float(torch.sqrt((self.delta_W ** 2).mean()).item())
            w_rms = float(torch.sqrt((self.W_prior ** 2).mean()).item()) + 1e-6
            rev_frac = min(1.0, d_rms / (0.5 * w_rms))
            C, W = self.W_prior.shape[1], self.W_prior.shape[2]
            # Base cost: 2 readout params + ~1 bit index into prior + revised delta degrees of freedom
            return int(max(3, round(3 + rev_frac * (C - 1) * W)))


def evaluate_eki_prior(
    prior: EKIPrior,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    weights_tr: torch.Tensor | None = None,
    steps: int = 200,
    lr: float = 0.05,
    seed: int = 0,
) -> dict:
    """Softly fit and score a single Human/LLM `EKIPrior` on train/val with MDL accounting."""
    dev = X_tr.device
    N_tr, C, L = X_tr.shape
    w_t = (
        torch.ones(N_tr, device=dev) / float(N_tr)
        if weights_tr is None
        else (weights_tr / torch.clamp(weights_tr.sum(), min=1e-9))
    )
    y_var_va = max(float(torch.var(y_va).item()), 1e-8)

    if prior.kind == "skeleton_hint":
        sk = prior.payload
        assert isinstance(sk, FQWSkeleton)
        res = fit_fqw_skeleton(
            sk, X_tr, y_tr, X_va, y_va, weights_tr=w_t,
            local_w=int(prior.metadata.get("local_w", 8)),
            n_restarts=int(prior.metadata.get("n_restarts", 3)),
            steps=steps, lr=lr, seed=seed,
        )
        res["source"] = prior.source
        res["prior_name"] = prior.name
        res["rationale"] = prior.rationale
        res["citation"] = prior.citation
        return res

    if prior.kind == "contact_pairs":
        sk = FQWSkeleton("none", "pairwise", "sum", str(prior.metadata.get("gate", "identity")))
        res = fit_fqw_skeleton(
            sk, X_tr, y_tr, X_va, y_va, weights_tr=w_t,
            active_pairs=list(prior.payload),
            n_restarts=2, steps=steps, lr=lr, seed=seed,
        )
        res["source"] = prior.source
        res["prior_name"] = prior.name
        res["rationale"] = prior.rationale
        res["citation"] = prior.citation
        return res

    if prior.kind == "pfm_motif":
        torch.manual_seed(seed)
        mod = SoftAnchoredPWMModule(prior.payload, stranded=bool(prior.metadata.get("stranded", False))).to(dev)
        # Stage 1: calibrate readout scale/bias with delta_W frozen (prevents step-1 gradient blowup!)
        opt_ro = torch.optim.Adam([mod.out_scale, mod.out_bias, mod.log_beta], lr=0.08)
        for _ in range(max(40, steps // 3)):
            opt_ro.zero_grad(set_to_none=True)
            pred = mod(X_tr, beta_override=2.5)
            loss = (w_t * ((pred - y_tr) ** 2)).sum()
            loss.backward()
            opt_ro.step()
        # Stage 2: unlock soft anchored revision delta_W (tethered by anchor_l2 * sum(delta_W^2))
        opt = torch.optim.Adam(mod.parameters(), lr=min(lr, 0.03))
        n_s2 = max(60, steps - max(40, steps // 3))
        for step in range(n_s2):
            opt.zero_grad(set_to_none=True)
            beta_t = 2.5 + 1.0 * (step / max(n_s2 - 1, 1))
            pred = mod(X_tr, beta_override=beta_t)
            loss = (w_t * ((pred - y_tr) ** 2)).sum() + float(prior.anchor_l2) * mod.anchor_penalty()
            loss.backward()
            opt.step()
        mod.eval()
        with torch.no_grad():
            va_pred = mod(X_va, beta_override=3.5)
            val_mse = float(torch.mean((va_pred - y_va) ** 2).item())
            val_r2 = 1.0 - val_mse / y_var_va
            sigma2 = max(val_mse, 1e-6)
            nll_bits = 0.5 * math.log2(2.0 * math.pi * math.e * sigma2)
            k_eff = mod.effective_param_count()
            param_bits = (0.25 * k_eff) / float(N_tr)
            mdl_bits = nll_bits + param_bits
            W_eff = (mod.W_prior + mod.delta_W).squeeze(0).cpu().numpy()
            W_eff = W_eff - W_eff.mean(axis=0, keepdims=True)
            # Softmax PFM representation of revised motif
            eW = np.exp(np.clip(W_eff, -10.0, 10.0))
            pfm_rev = eW / eW.sum(axis=0, keepdims=True)
        return {
            "name": f"EKI:{prior.name}",
            "prior_name": prior.name,
            "source": prior.source,
            "rationale": prior.rationale,
            "citation": prior.citation,
            "model": mod,
            "val_mse": round(val_mse, 5),
            "val_r2": round(val_r2, 4),
            "nll_bits": round(nll_bits, 4),
            "k_eff": int(k_eff),
            "param_bits": round(param_bits, 4),
            "mdl_bits": round(mdl_bits, 4),
            "extracted_pfm": pfm_rev,
        }

    if prior.kind == "custom_module":
        torch.manual_seed(seed)
        mod = prior.payload(C, L).to(dev) if callable(prior.payload) else prior.payload.to(dev)
        opt = torch.optim.Adam(mod.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = mod(X_tr).squeeze(-1)
            loss = (w_t * ((pred - y_tr) ** 2)).sum() + 1e-4 * sum((p ** 2).mean() for p in mod.parameters())
            loss.backward()
            opt.step()
        mod.eval()
        with torch.no_grad():
            va_pred = mod(X_va).squeeze(-1)
            val_mse = float(torch.mean((va_pred - y_va) ** 2).item())
            val_r2 = 1.0 - val_mse / y_var_va
            sigma2 = max(val_mse, 1e-6)
            nll_bits = 0.5 * math.log2(2.0 * math.pi * math.e * sigma2)
            k_eff = 0
            for p in mod.parameters():
                if p.requires_grad:
                    thr = 0.03 * float(p.abs().max().item() + 1e-8)
                    k_eff += int((p.abs() > thr).sum().item())
            k_eff = max(1, k_eff)
            param_bits = (0.25 * k_eff) / float(N_tr)
            mdl_bits = nll_bits + param_bits
        return {
            "name": f"EKI:{prior.name}",
            "prior_name": prior.name,
            "source": prior.source,
            "rationale": prior.rationale,
            "citation": prior.citation,
            "model": mod,
            "val_mse": round(val_mse, 5),
            "val_r2": round(val_r2, 4),
            "nll_bits": round(nll_bits, 4),
            "k_eff": int(k_eff),
            "param_bits": round(param_bits, 4),
            "mdl_bits": round(mdl_bits, 4),
            "extracted_pfm": None,
        }

    raise ValueError(f"Unsupported EKIPrior kind={prior.kind!r}")
