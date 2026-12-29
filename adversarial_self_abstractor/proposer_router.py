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
    Boltzmann sigmoid envelope, with full provenance for every term."""

    def __init__(self, base_mean: float = 0.0):
        super().__init__()
        self.base_mean = float(base_mean)
        self.terms = nn.ModuleList()
        self.term_meta: list[dict] = []
        self.latent_envelope_idx: int | None = None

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
        if self.latent_envelope_idx == idx:
            self.latent_envelope_idx = None
        elif self.latent_envelope_idx is not None and idx < self.latent_envelope_idx:
            self.latent_envelope_idx -= 1

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        out = torch.full((X.shape[0],), self.base_mean, device=X.device, dtype=X.dtype)
        for m in self.terms:
            p = m(X)
            if p.ndim > 1:
                p = p.squeeze(-1)
            out = out + p
        return out

    def total_k_eff(self) -> int:
        return 1 + sum(int(m.get("k_eff", 1)) for m in self.term_meta)


def _mdl_score(y_true: torch.Tensor, y_pred: torch.Tensor, k_eff: int, n_train: int) -> dict:
    """Held-out prequential NLL + calibrated active-parameter parsimony (no BIC double-counting)."""
    mse = float(torch.mean((y_true - y_pred) ** 2).item())
    var = max(float(torch.var(y_true).item()), 1e-8)
    r2 = 1.0 - mse / var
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
) -> dict:
    with torch.no_grad():
        base_pred = composed(X_va)
        c_pred = cand_mod(X_va)
        if c_pred.ndim > 1:
            c_pred = c_pred.squeeze(-1)
        return _mdl_score(y_va, base_pred + c_pred, composed.total_k_eff() + cand_k_eff, n_train)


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
    composed = ComposedAbstractionModel(base_mean=float(torch.mean(y_tr).item())).to(X_tr.device)

    with torch.no_grad():
        ai_tr_pred = blackbox_fn(X_tr).squeeze(-1).cpu().numpy()
        y_tr_np = y_tr.cpu().numpy()
        cur_stats = _mdl_score(y_va, composed(X_va), composed.total_k_eff(), N_tr)

    history = [{"round": 0, "tier": "init_mean", "accepted": True, **cur_stats}]
    used_priors: set[str] = set()
    fqw_rounds_done = 0
    last_hess_pairs: list[tuple[int, int]] = []

    for r_idx, tier in enumerate(schedule, start=1):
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
        sel_margin = max(min_mdl_gain_bits, 0.01 * math.log2(2.0 + r_idx))
        trial_stats_out = (
            _eval_with_candidate(composed, cand["model"], int(cand["k_eff"]), X_va, y_va, N_tr)
            if cand is not None else None
        )
        trial_stats_rep = None
        if replace_cand is not None:
            fresh_ev = ComposedAbstractionModel(base_mean=float(composed.base_mean)).to(X_tr.device)
            trial_stats_rep = _eval_with_candidate(
                fresh_ev, replace_cand["model"], int(replace_cand["k_eff"]), X_va, y_va, N_tr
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
        elif use_replace:
            cand_name = replace_cand["name"]
            cand_source = replace_cand.get("source", tier)
        else:
            cand_name = cand["name"]
            cand_source = cand.get("source", tier)

        mdl_gain = cur_stats["mdl_bits"] - trial_stats["mdl_bits"]
        accepted = mdl_gain > sel_margin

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
            "elapsed_s": round(time.perf_counter() - t_r, 3),
        }
        chosen_cand = replace_cand if use_replace else cand
        if chosen_cand is not None and "fqw_meta" in chosen_cand:
            entry["fqw_meta"] = chosen_cand["fqw_meta"]
        if chosen_cand is not None and "eki_candidates_evaluated" in chosen_cand:
            entry["eki_candidates_evaluated"] = chosen_cand["eki_candidates_evaluated"]

        if accepted:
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
        entry.update(cur_stats)
        history.append(entry)

    # Optional downward MDL compression pass (only prune top-level additive terms when >1)
    pruned_terms = []
    if compress_at_end and len(composed.terms) > 1 and len(composed.terms) == len(composed.term_meta):
        improved = True
        while improved and len(composed.terms) > 1:
            improved = False
            for idx in range(len(composed.terms)):
                with torch.no_grad():
                    y_minus = composed(X_va) - composed.terms[idx](X_va).squeeze(-1)
                k_minus = composed.total_k_eff() - int(composed.term_meta[idx]["k_eff"])
                st_minus = _mdl_score(y_va, y_minus, k_minus, N_tr)
                if st_minus["mdl_bits"] <= cur_stats["mdl_bits"] - 1e-4:
                    pruned_terms.append(composed.term_meta[idx]["name"])
                    composed.remove_term(idx)
                    cur_stats = st_minus
                    improved = True
                    break

    fk_audit = None
    if null_strategy == "feature_keeper":
        with torch.no_grad():
            y_pred_final = composed(X_tr).detach().cpu().numpy()
            x_np_final = X_tr.detach().cpu().numpy()
        phi_f = np.concatenate(
            [x_np_final.mean(axis=2), x_np_final.reshape(len(x_np_final), -1)], axis=1
        ).astype(np.float64)
        fk_scr = FeatureKeeperProposerBridge(
            task="regression", n_null=39, alpha=float(feature_keeper_alpha)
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
