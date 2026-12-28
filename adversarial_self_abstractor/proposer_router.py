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

from .eki import EKIPrior, evaluate_eki_prior
from .fqw_engine import FQWSkeleton, discover_abstraction_fqw, fit_fqw_skeleton


def _compute_continuous_ai_advantage(y, pred_bio, pred_ai, tau: float | None = None) -> np.ndarray:
    """Standalone continuous per-example AI-advantage weight w_adv(x_i) >= 0 (no discrete cutoff)."""
    y_a = np.asarray(y, dtype=np.float64)
    delta = (y_a - np.asarray(pred_bio, dtype=np.float64)) ** 2 - (y_a - np.asarray(pred_ai, dtype=np.float64)) ** 2
    scale = float(tau) if tau is not None else max(float(np.std(delta)), 1e-4)
    z = np.clip(delta / scale, -20.0, 20.0)
    w = np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)
    return (w / max(float(np.mean(w)), 1e-9)).astype(np.float64)


class ComposedAbstractionModel(nn.Module):
    """Additive composition of accepted interpretable terms from SIMPLE / FQW-JTH / EKI,
    preserving full provenance (`source`, `name`, `k_eff`, `extracted_pfm`) for every term."""

    def __init__(self, base_mean: float = 0.0):
        super().__init__()
        self.base_mean = float(base_mean)
        self.terms = nn.ModuleList()
        self.term_meta: list[dict] = []

    def add_term(self, module: nn.Module, meta: dict):
        self.terms.append(module)
        self.term_meta.append(dict(meta))

    def remove_term(self, idx: int):
        new_terms = nn.ModuleList([m for i, m in enumerate(self.terms) if i != idx])
        self.terms = new_terms
        self.term_meta.pop(idx)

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
    local_w: int = 8,
    min_mdl_gain_bits: float = 0.02,
    max_round_seconds: float | None = None,
    compress_at_end: bool = True,
    seed: int = 0,
) -> dict:
    """Unified multi-round self-abstraction supporting pure `SIMPLE`, pure `FQW-JTH`, pure `EKI`,
    or `MIXED` schedules with continuous AI-advantage weighting, reversible MDL gating,
    per-term provenance, and downward MDL compression.

    Examples:
      - Pure zero-prior brute-force: `schedule=("simple", "fqw_jth", "fqw_jth")`
      - Pure EKI (human/LLM):        `schedule=("simple", "eki", "eki")`
      - Recommended Mixed:           `schedule=("simple", "fqw_jth", "eki", "fqw_jth")`
      - Fast / slow-task mode:       `fqw_tier="fast", max_round_seconds=10.0`
    """
    t_start = time.perf_counter()
    N_tr = X_tr.shape[0]
    composed = ComposedAbstractionModel(base_mean=float(torch.mean(y_tr).item())).to(X_tr.device)

    with torch.no_grad():
        ai_tr_pred = blackbox_fn(X_tr).squeeze(-1).cpu().numpy()
        y_tr_np = y_tr.cpu().numpy()
        cur_stats = _mdl_score(y_va, composed(X_va), composed.total_k_eff(), N_tr)
    history = [{"round": 0, "tier": "init_mean", "accepted": True, **cur_stats}]
    used_priors: set[str] = set()
    fqw_rounds_done = 0

    for r_idx, tier in enumerate(schedule, start=1):
        t_r = time.perf_counter()
        # Continuous per-example AI-advantage weight w_adv(x_i) on current residual!
        with torch.no_grad():
            bio_tr_np = composed(X_tr).cpu().numpy()
        w_adv_np = _compute_continuous_ai_advantage(y_tr_np, bio_tr_np, ai_tr_pred)
        w_adv_t = torch.from_numpy(w_adv_np.astype(np.float32)).to(X_tr.device)

        cand = None
        if tier == "simple":
            cand = run_simple_round(composed, X_tr, y_tr, X_va, y_va, weights_tr=w_adv_t, seed=seed + r_idx)
        elif tier == "fqw_jth":
            use_tier = "expanded" if (escalate_fqw_to_expanded and fqw_rounds_done >= 1) else fqw_tier
            cand = run_fqw_jth_round(
                composed, blackbox_fn, X_tr, y_tr, X_va, y_va,
                weights_tr=w_adv_np, fqw_tier=use_tier, local_w=local_w,
                max_seconds=max_round_seconds, seed=seed + 13 * r_idx,
            )
            fqw_rounds_done += 1
        elif tier == "eki":
            cand = run_eki_round(
                composed, eki_priors or [], X_tr, y_tr, X_va, y_va,
                weights_tr=w_adv_t, used_prior_names=used_priors, seed=seed + 17 * r_idx,
            )
        else:
            raise ValueError(f"Unknown schedule tier={tier!r}; expected 'simple', 'fqw_jth', or 'eki'")

        if cand is None:
            history.append({
                "round": r_idx, "tier": tier, "accepted": False, "reason": "no_candidate",
                "elapsed_s": round(time.perf_counter() - t_r, 3), **cur_stats,
            })
            continue

        # Reversible MDL gate on joint composed model (using adaptive selection surcharge!)
        sel_margin = max(min_mdl_gain_bits, 0.01 * math.log2(2.0 + r_idx))
        trial_stats = _eval_with_candidate(composed, cand["model"], int(cand["k_eff"]), X_va, y_va, N_tr)
        mdl_gain = cur_stats["mdl_bits"] - trial_stats["mdl_bits"]
        accepted = mdl_gain > sel_margin

        entry = {
            "round": r_idx,
            "tier": tier,
            "source": cand.get("source", tier),
            "candidate_name": cand["name"],
            "accepted": bool(accepted),
            "mdl_gain_bits": round(float(mdl_gain), 4),
            "sel_margin_bits": round(float(sel_margin), 4),
            "elapsed_s": round(time.perf_counter() - t_r, 3),
        }
        if "fqw_meta" in cand:
            entry["fqw_meta"] = cand["fqw_meta"]
        if "eki_candidates_evaluated" in cand:
            entry["eki_candidates_evaluated"] = cand["eki_candidates_evaluated"]

        if accepted:
            composed.add_term(cand["model"], {
                "round": r_idx,
                "name": cand["name"],
                "source": cand.get("source", tier),
                "k_eff": int(cand["k_eff"]),
                "extracted_pfm": cand.get("extracted_pfm"),
                "prior_name": cand.get("prior_name"),
                "citation": cand.get("citation"),
            })
            if cand.get("prior_name"):
                used_priors.add(cand["prior_name"])
            cur_stats = trial_stats
        entry.update(cur_stats)
        history.append(entry)

    # Optional downward MDL compression pass: prune any term whose removal improves/preserves MDL
    pruned_terms = []
    if compress_at_end and len(composed.terms) > 1:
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

    return {
        "schedule": list(schedule),
        "fqw_tier": fqw_tier,
        "final_stats": cur_stats,
        "total_elapsed_s": round(time.perf_counter() - t_start, 3),
        "n_accepted_terms": len(composed.terms),
        "pruned_terms": pruned_terms,
        "term_provenance": [
            {k: v for k, v in m.items() if k != "extracted_pfm"}
            for m in composed.term_meta
        ],
        "history": history,
        "model": composed,
    }
