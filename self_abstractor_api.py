"""Unified Self-Abstractor API — One Clean Entry Point Across All 4 Modes.

Unifies:
  1. `mode="generative"`     : Explicit interpretable GenerativeModel + Real-vs-Gen adversary
                               + held-out Two-Part MDL (`AdversarialSelfExtractor`).
  2. `mode="discriminative"` : No P(X) generator; abstracts black-box f_AI(X) -> P(Y|X) via
                               functional-divergence Wake-Sleep MDL (`UnifiedFQWSelfAbstractor`).
  3. `mode="hybrid"`         : Runs BOTH generative P(X) whitening and discriminative P(Y|X) abstraction.
  4. `mode="inference"`      : Runtime Inference-Time Self-Abstractor for frozen foundation models
                               (AR LLMs, Block Diffusion, etc.) — extracts zero-count/overrepresented
                               token MIN vetoes + motif MAX/MIN contrasts over bounded ping-pong
                               calibration rounds (default: 1 bounce to prevent small-N overfitting).
  5. `mode="auto"` (default) : Infers the exact mode from the supplied arguments.

Guarantees:
  - `prior=None, ping_pong="auto"` preserves bit-for-bit default behavior of underlying engines.
  - Soft priors (`prior_mode="soft"`) speed up discovery when accurate and automatically relax
    to the unconstrained default on stall.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from adversarial_self_abstractor.feature_keeper import (
    PerLayerAutoAbstractionGate,
    compress_feature_hypersphere,
    hypersphere_denoise_1edit,
    measure_positional_coupling,
)
from adversarial_self_extraction.core.engine import ASEConfig, ASEResult, AdversarialSelfExtractor, kraft_warp_margin_bits
from self_abstractor_theory_primitives import (
    CoveringNetKraftGate,
    SpectralRLCTPhaseSwitch,
    UniversalVilleSwitch,
    conformal_hypersphere_denoise,
)
from adversarial_self_extraction.core.interfaces import DomainAdapter, GenerativeModel, Rule
from adversarial_self_extraction.core.lifecycle import (
    effective_candidate_rank,
    kraft_residual_selection_bits,
    kraft_selection_bits,
)
from adversarial_self_extraction.core.priors import (
    MAX_SAFE_WARP,
    MAX_WARP,
    PRIOR_FIELD_STATUS,
    PRIOR_PRESETS,
    PriorController,
    SearchSchedule,
    StructurePrior,
    VALID_NULL_STRATEGIES,
    VALID_STAGES,
    VALID_WARP_TYPES,
    WARP_SCALE_TABLE,
    apply_stage_warp_to_fqw,
    normalize_null_strategy,
    normalize_stage,
    normalize_warp,
    normalize_warp_type,
    resolve_ase_config,
    resolve_fqw_kwargs,
)

AbstractionMode = Literal["auto", "generative", "discriminative", "hybrid", "combined", "inference"]


@dataclass
class InferenceAbstractionArtifact:
    """Reusable, serializable runtime steering artifact extracted in `mode="inference"`."""
    token_min_penalties: Dict[Any, float]       # token -> negative log-odds veto (strongest for zero-count in target!)
    motif_min_penalties: Dict[Tuple[Any, ...], float]  # n-gram overproduced by generator vs. target
    motif_max_boosts: Dict[Tuple[Any, ...], float]     # n-gram underproduced by generator vs. target
    round_history: List[Dict[str, Any]] = field(default_factory=list)
    polish_steps: int = 0
    memory_slots: int = 8
    memory_decay: str = "decay_on_use"

    def score_token_bias(self, token: Any, left_context: Sequence[Any] = ()) -> float:
        """Compute additive logit bias for candidate `token` given `left_context`."""
        bias = -float(self.token_min_penalties.get(token, 0.0))
        if left_context:
            for k in (2, 3):
                if len(left_context) >= k - 1:
                    gram = tuple(left_context[-(k - 1):]) + (token,)
                    bias -= float(self.motif_min_penalties.get(gram, 0.0))
                    bias += float(self.motif_max_boosts.get(gram, 0.0))
        return bias

    def to_rules(self) -> List[Rule]:
        """Convert top MIN/MAX runtime biases into standard `Rule` objects for uniform auditing."""
        rules: List[Rule] = []
        for tok, pen in sorted(self.token_min_penalties.items(), key=lambda kv: -kv[1])[:25]:
            rules.append(Rule(
                rule_id=f"inf_tok_min:{tok!r}",
                kind="token_min_veto",
                description=f"Veto overproduced generator token {tok!r} (-{pen:.2f})",
                spec={"token": tok},
                polarity=-1,
                code_bits=6.0,
                weight=-float(pen),
                param_bits=4.0,
                lifecycle_op="inference_self_abstract",
            ))
        for gram, pen in sorted(self.motif_min_penalties.items(), key=lambda kv: -kv[1])[:25]:
            rules.append(Rule(
                rule_id=f"inf_motif_min:{gram!r}",
                kind="motif_min_veto",
                description=f"Veto overproduced motif {gram!r} (-{pen:.2f})",
                spec={"pattern": list(gram), "k": len(gram)},
                polarity=-1,
                code_bits=8.0,
                weight=-float(pen),
                param_bits=4.0,
                lifecycle_op="inference_self_abstract",
            ))
        for gram, boost in sorted(self.motif_max_boosts.items(), key=lambda kv: -kv[1])[:25]:
            rules.append(Rule(
                rule_id=f"inf_motif_max:{gram!r}",
                kind="motif_max_boost",
                description=f"Boost underproduced target motif {gram!r} (+{boost:.2f})",
                spec={"pattern": list(gram), "k": len(gram)},
                polarity=+1,
                code_bits=8.0,
                weight=+float(boost),
                param_bits=4.0,
                lifecycle_op="inference_self_abstract",
            ))
        return rules


@dataclass
class UnifiedAbstractionResult:
    """Standardized return object across all 4 modes of `run_self_abstractor`."""
    mode: str
    stage: str
    warp: Union[str, int]
    warp_type: str
    resolved_prior: Optional[Dict[str, Any]]
    ping_pong_setting: Union[str, int]
    ping_pong_executed: int
    polish_steps: int
    rules: List[Rule]
    summary_metrics: Dict[str, Any]
    backend_result: Any
    prior_relaxation_events: List[Dict[str, Any]] = field(default_factory=list)
    warp_events: List[Dict[str, Any]] = field(default_factory=list)
    pre_warp_checkpoint: Optional[Any] = None
    null_strategy: str = "auto"
    wall_seconds: float = 0.0

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "stage": self.stage,
            "warp": self.warp,
            "warp_type": self.warp_type,
            "null_strategy": self.null_strategy,
            "resolved_prior": self.resolved_prior,
            "ping_pong_setting": self.ping_pong_setting,
            "ping_pong_executed": self.ping_pong_executed,
            "polish_steps": self.polish_steps,
            "n_rules": len(self.rules),
            "summary_metrics": self.summary_metrics,
            "prior_relaxation_events": self.prior_relaxation_events,
            "warp_events": self.warp_events,
            "has_pre_warp_checkpoint": self.pre_warp_checkpoint is not None,
            "wall_seconds": round(self.wall_seconds, 4),
        }


def _infer_mode(
    mode: AbstractionMode,
    adapter: Optional[DomainAdapter],
    f_ai: Optional[Callable],
    y_train: Optional[Any],
    draft_generator: Optional[Callable],
    train_samples: Optional[Sequence[Any]] = None,
    null_strategy: str = "auto",
) -> str:
    if mode != "auto":
        if mode not in ("generative", "discriminative", "hybrid", "combined", "inference"):
            raise ValueError(f"Unknown mode={mode!r}; expected one of auto|generative|discriminative|hybrid|combined|inference")
        return mode
    has_gen = (adapter is not None) or (null_strategy == "feature_keeper" and train_samples is not None)
    has_disc = (f_ai is not None) or (y_train is not None)
    has_inf = draft_generator is not None
    if has_gen and has_disc:
        return "hybrid"
    if has_inf and not has_gen and not has_disc:
        return "inference"
    if has_disc and not has_gen:
        return "discriminative"
    if has_gen:
        return "generative"
    raise ValueError(
        "Cannot infer mode='auto': provide `adapter` (generative), `train_samples` with `null_strategy='feature_keeper'`, "
        "`f_ai`+`X_train` (discriminative), both (hybrid), or `draft_generator`+`target_samples` (inference)."
    )


def _extract_inference_contrast(
    target_token_seqs: Sequence[Sequence[Any]],
    draft_token_seqs: Sequence[Sequence[Any]],
    prior: Optional[StructurePrior],
    min_llr: float = 1.25,
) -> Tuple[Dict[Any, float], Dict[Tuple[Any, ...], float], Dict[Tuple[Any, ...], float]]:
    """Domain-agnostic BPE/token + n-gram Adversarial Self-Extraction contrasting generator drafts vs. target."""
    t_tgt, t_gen = Counter(), Counter()
    for seq in target_token_seqs:
        t_tgt.update(seq)
    for seq in draft_token_seqs:
        t_gen.update(seq)
    n_t = sum(t_tgt.values()) + 1.0
    n_g = sum(t_gen.values()) + 1.0

    tok_min: Dict[Any, float] = {}
    allow_min = (prior is None or prior.polarity_prior != "max" or prior.prior_mode != "strict")
    allow_max = (prior is None or prior.polarity_prior != "min" or prior.prior_mode != "strict")
    if prior is not None and prior.noise_level is not None and float(prior.noise_level) >= 0.25:
        min_llr = max(min_llr, 1.25 + 1.2 * float(prior.noise_level))

    if allow_min:
        for tok, cg in t_gen.items():
            if cg < 2:
                continue
            ct = t_tgt.get(tok, 0)
            p_g = (cg + 0.5) / (n_g + 400.0)
            p_t = (ct + 0.5) / (n_t + 400.0)
            llr = math.log(p_g / p_t)
            if llr > min_llr:
                mult = 0.85 if ct == 0 else 0.50
                tok_min[tok] = min(4.2 if ct == 0 else 2.5, mult * (llr - 0.9))

    motif_min: Dict[Tuple[Any, ...], float] = {}
    motif_max: Dict[Tuple[Any, ...], float] = {}
    max_k = 3
    if prior is not None and prior.locality_radius is not None:
        max_k = max(2, min(4, int(prior.locality_radius)))
    if prior is not None and prior.interaction_order is not None:
        max_k = 1 if int(prior.interaction_order) == 1 else max(max_k, min(4, int(prior.interaction_order) + 1))

    for k in range(2, max_k + 1):
        c_t, c_g = Counter(), Counter()
        for seq in target_token_seqs:
            for i in range(len(seq) - k + 1):
                c_t[tuple(seq[i:i + k])] += 1
        for seq in draft_token_seqs:
            for i in range(len(seq) - k + 1):
                c_g[tuple(seq[i:i + k])] += 1
        st = sum(c_t.values()) + 1.0
        sg = sum(c_g.values()) + 1.0
        for gram in set(c_t.keys()) | set(c_g.keys()):
            vt, vg = c_t.get(gram, 0), c_g.get(gram, 0)
            if vt + vg < 3:
                continue
            pt = (vt + 0.5) / (st + 200.0)
            pg = (vg + 0.5) / (sg + 200.0)
            llr = math.log(pt / pg)
            if allow_min and llr < -0.60 and vg >= 2:
                motif_min[gram] = min(2.5, -0.70 * llr)
            elif allow_max and llr > 0.70 and vt >= 3:
                motif_max[gram] = min(2.0, 0.55 * llr)

    return tok_min, motif_min, motif_max


def _run_inference_mode(
    target_samples: Sequence[Any],
    draft_generator: Callable[[Sequence[Any], Optional[InferenceAbstractionArtifact]], Sequence[Any]],
    cal_prompts: Sequence[Any],
    tokenize_fn: Optional[Callable[[Any], Sequence[Any]]],
    prior: Optional[StructurePrior],
    ping_pong: Union[str, int],
    polish_steps: int,
) -> Tuple[InferenceAbstractionArtifact, int, Dict[str, Any]]:
    """Bounded closed-loop Inference-Time Self-Abstraction (default: 1 bounce to avoid small-N overfit!)."""
    if tokenize_fn is None:
        tokenize_fn = lambda s: s.split() if isinstance(s, str) else list(s)

    target_seqs = [list(tokenize_fn(s)) for s in target_samples]
    # Empirical small-N rule: default to 1 ping-pong bounce for inference-time calibration;
    # allow 2 bounces only if caller explicitly asks or calibration set is large (>= 30 prompts).
    if ping_pong == "auto":
        n_rounds = 1 if len(cal_prompts) < 30 else 2
    else:
        n_rounds = int(ping_pong)
        if n_rounds < 0:
            raise ValueError(f"ping_pong must be 'auto' or int >= 0, got {n_rounds}")

    mem_slots = prior.memory_slots if (prior and prior.memory_slots is not None) else 8
    mem_decay = prior.memory_decay if (prior and prior.memory_decay is not None) else "decay_on_use"

    if n_rounds == 0:
        # One-shot static target-only extraction (zero calibration bounces)
        artifact = InferenceAbstractionArtifact(
            token_min_penalties={},
            motif_min_penalties={},
            motif_max_boosts={},
            round_history=[{"round": 0, "note": "one_shot_no_ping_pong"}],
            polish_steps=polish_steps,
            memory_slots=mem_slots,
            memory_decay=mem_decay,
        )
        return artifact, 0, {"rounds_executed": 0, "n_token_min": 0, "n_motif_min": 0, "n_motif_max": 0}

    artifact: Optional[InferenceAbstractionArtifact] = None
    all_draft_seqs: List[List[Any]] = []
    round_history: List[Dict[str, Any]] = []
    target_vocab = {tok for seq in target_seqs for tok in seq}

    for rnd in range(1, n_rounds + 1):
        drafts = list(draft_generator(cal_prompts, artifact))
        draft_seqs = [list(tokenize_fn(d)) for d in drafts]
        all_draft_seqs.extend(draft_seqs)

        # Measure zero-count anomaly rate in this round's drafts before updating
        total_toks = sum(len(s) for s in draft_seqs)
        oov_toks = sum(1 for s in draft_seqs for t in s if t not in target_vocab)
        oov_rate = oov_toks / max(total_toks, 1)

        tok_min, motif_min, motif_max = _extract_inference_contrast(target_seqs, all_draft_seqs, prior=prior)
        round_history.append({
            "round": rnd,
            "n_drafts": len(drafts),
            "zero_count_token_rate": round(oov_rate, 4),
            "n_token_min": len(tok_min),
            "n_motif_min": len(motif_min),
            "n_motif_max": len(motif_max),
        })
        artifact = InferenceAbstractionArtifact(
            token_min_penalties=tok_min,
            motif_min_penalties=motif_min,
            motif_max_boosts=motif_max,
            round_history=list(round_history),
            polish_steps=polish_steps,
            memory_slots=mem_slots,
            memory_decay=mem_decay,
        )
        # Early small-N stop in auto mode once zero-count anomaly rate is already clean (< 2%)
        if ping_pong == "auto" and oov_rate < 0.02:
            break

    assert artifact is not None
    metrics = {
        "rounds_executed": len(round_history),
        "n_token_min": len(artifact.token_min_penalties),
        "n_motif_min": len(artifact.motif_min_penalties),
        "n_motif_max": len(artifact.motif_max_boosts),
        "final_zero_count_rate": round_history[-1]["zero_count_token_rate"],
    }
    return artifact, len(round_history), metrics


def _is_binary_matrix(samples: Any) -> bool:
    """Return True iff `samples` is a 2D binary {0, 1}^{N x d} matrix suitable for MaxEntFeatureKeeper (d <= 14)."""
    if isinstance(samples, np.ndarray) and samples.ndim == 2 and 1 <= samples.shape[1] <= 14:
        if np.issubdtype(samples.dtype, np.number):
            uniq = np.unique(samples)
            return len(uniq) <= 2 and all(float(u) in (0.0, 1.0) for u in uniq)
    return False


def _encode_sequence_corpus(
    train_samples: Sequence[Any],
    val_samples: Optional[Sequence[Any]] = None,
) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]], int, List[str]]:
    """Convert integer arrays or string/token sequences into integer numpy arrays + token vocabulary."""
    first = train_samples[0]
    if isinstance(first, np.ndarray) and np.issubdtype(first.dtype, np.integer):
        tr = [np.asarray(s, dtype=np.int64) for s in train_samples]
        va = None if val_samples is None else [np.asarray(s, dtype=np.int64) for s in val_samples]
        mx = max(int(np.max(s)) for s in tr if len(s) > 0)
        if va:
            mx = max(mx, max(int(np.max(s)) for s in va if len(s) > 0))
        V = mx + 1
        return tr, va, V, [str(i) for i in range(V)]
    if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], (int, np.integer)):
        tr = [np.asarray(s, dtype=np.int64) for s in train_samples]
        va = None if val_samples is None else [np.asarray(s, dtype=np.int64) for s in val_samples]
        mx = max(int(np.max(s)) for s in tr if len(s) > 0)
        if va:
            mx = max(mx, max(int(np.max(s)) for s in va if len(s) > 0))
        V = mx + 1
        return tr, va, V, [str(i) for i in range(V)]

    # String or arbitrary hashable token sequences
    def _as_toks(s: Any) -> List[Any]:
        return list(s) if isinstance(s, str) else list(s)

    vocab_set = set()
    tr_raw = [_as_toks(s) for s in train_samples]
    va_raw = None if val_samples is None else [_as_toks(s) for s in val_samples]
    for s in tr_raw:
        vocab_set.update(s)
    if va_raw:
        for s in va_raw:
            vocab_set.update(s)
    tok_names = sorted(vocab_set, key=lambda x: str(x))
    t2i = {t: i for i, t in enumerate(tok_names)}
    tr = [np.array([t2i[t] for t in s], dtype=np.int64) for s in tr_raw]
    va = None if va_raw is None else [np.array([t2i[t] for t in s], dtype=np.int64) for s in va_raw]
    return tr, va, len(tok_names), [str(t) for t in tok_names]


def _eval_crystal_fluid_gate(
    crystal_val: np.ndarray,
    fluid_val: np.ndarray,
    y_val: np.ndarray,
    switch_overhead_bits: float = 1.0,
    alpha_grid: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> Dict[str, Any]:
    """1-bit Val-MDL Crystal vs. Crystal+Fluid switch (plus 4-bit quantized alpha = 5-bit header).

    Uses `autoseed_graph.crystal_fluid_mdl_gate` directly for binary labels when available, and
    the exact Gaussian Val-MDL analog (N/2 * log2(MSE_crystal / MSE_blend) - 5.0 bits) for regression.
    """
    c = np.asarray(crystal_val, dtype=np.float64).ravel()
    f = np.asarray(fluid_val, dtype=np.float64).ravel()
    y = np.asarray(y_val, dtype=np.float64).ravel()
    uniq = np.unique(y)
    is_binary = len(uniq) <= 2 and all(float(u) in (0.0, 1.0) for u in uniq)

    if is_binary:
        try:
            from autoseed_graph import crystal_fluid_mdl_gate
            return dict(crystal_fluid_mdl_gate(c, f, y, switch_overhead_bits=switch_overhead_bits, alpha_grid=alpha_grid))
        except Exception:
            pass
        def _bin_nll_bits(lg: np.ndarray) -> float:
            return float(np.sum(np.logaddexp(0.0, lg) - y * lg)) / math.log(2.0)
        crys_bits = _bin_nll_bits(c)
        best_bits, best_alpha = crys_bits, 0.0
        for a in alpha_grid:
            b = _bin_nll_bits((1.0 - float(a)) * c + float(a) * f)
            if b < best_bits:
                best_bits, best_alpha = b, float(a)
        alpha_bits = math.ceil(math.log2(max(2, len(alpha_grid))))
        net_gain = (crys_bits - best_bits) - (switch_overhead_bits + alpha_bits)
        use_fluid = bool(net_gain > 0.0 and best_alpha > 0.0)
        return dict(
            task="binary",
            use_fluid=use_fluid,
            alpha=best_alpha if use_fluid else 0.0,
            crystal_val_bits=round(crys_bits, 2),
            blend_val_bits=round(best_bits, 2),
            net_val_mdl_gain_bits=round(net_gain, 2),
        )

    # Exact Gaussian Val-MDL gate with identical 1-bit switch + 4-bit quantized alpha header
    N = max(1, len(y))
    mse_crys = max(float(np.mean((y - c) ** 2)), 1e-12)
    best_mse, best_alpha = mse_crys, 0.0
    for a in alpha_grid:
        blend = (1.0 - float(a)) * c + float(a) * f
        mse_b = max(float(np.mean((y - blend) ** 2)), 1e-12)
        if mse_b < best_mse:
            best_mse, best_alpha = mse_b, float(a)
    alpha_bits = math.ceil(math.log2(max(2, len(alpha_grid))))
    raw_gain_bits = 0.5 * float(N) * math.log2(mse_crys / best_mse)
    net_gain = raw_gain_bits - (switch_overhead_bits + alpha_bits)
    use_fluid = bool(net_gain > 0.0 and best_alpha > 0.0)
    return dict(
        task="regression",
        use_fluid=use_fluid,
        alpha=best_alpha if use_fluid else 0.0,
        crystal_val_mse=round(mse_crys, 6),
        blend_val_mse=round(best_mse, 6),
        net_val_mdl_gain_bits=round(net_gain, 2),
    )


def _run_generative_feature_keeper(
    *,
    train_samples: Sequence[Any],
    val_samples: Optional[Sequence[Any]],
    prior: Optional[StructurePrior],
    ping_pong: Union[str, int],
    feature_keeper_alpha: float,
    rebuild_samples: int,
    hypersphere_denoise: bool,
    seed: int,
) -> Tuple[List[Rule], Dict[str, Any], Dict[str, Any], int]:
    """Run adapter-free generative Feature-Keeper (`MaxEntFeatureKeeper` or `CausalFeatureKeeper`)."""
    from adversarial_self_abstractor.feature_keeper import CausalFeatureKeeper, MaxEntFeatureKeeper

    if _is_binary_matrix(train_samples):
        Z_tr = np.asarray(train_samples, dtype=np.float64)
        Z_va = None if val_samples is None else np.asarray(val_samples, dtype=np.float64)
        max_order = 2
        if prior is not None and prior.interaction_order is not None:
            max_order = max(1, min(3, int(prior.interaction_order)))
        max_layers = 6 if ping_pong == "auto" else max(1, int(ping_pong)) if int(ping_pong) > 0 else 1
        fk = MaxEntFeatureKeeper(d=Z_tr.shape[1], max_order=max_order)
        fk.fit(
            Z_tr, Z_va=Z_va, max_layers=max_layers, n_null=39,
            alpha=float(feature_keeper_alpha), seed=seed,
        )
        hs_audit = None
        if hypersphere_denoise and len(fk.theta) > 0:
            se_est = max(0.05, 1.0 / math.sqrt(max(1.0, float(len(Z_tr)))))
            comp = compress_feature_hypersphere(fk.theta, se=np.full(len(fk.theta), se_est), alpha=float(feature_keeper_alpha))
            th_new = comp["compressed"]
            va_before = fk.nll_bits_per_sample(Z_va) if Z_va is not None else fk.nll_bits_per_sample(Z_tr)
            A = fk.Phi_states[:, fk.active_ids]
            lg = A @ th_new
            lg -= np.max(lg)
            p_new = np.exp(lg)
            p_new /= np.sum(p_new)
            old_th, old_p = fk.theta, fk.probs
            fk.theta, fk.probs = th_new, p_new
            va_after = fk.nll_bits_per_sample(Z_va) if Z_va is not None else fk.nll_bits_per_sample(Z_tr)
            accepted_hs = bool(va_after <= va_before + 1e-4 and comp["n_zeroed"] > 0)
            if not accepted_hs:
                fk.theta, fk.probs = old_th, old_p
            else:
                keep_idx = [j for j in range(len(fk.active_ids)) if abs(fk.theta[j]) > 0.0]
                fk.active_ids = [fk.active_ids[j] for j in keep_idx]
                fk.theta = fk.theta[keep_idx]
            hs_audit = {
                "accepted": accepted_hs,
                "n_zeroed": int(comp["n_zeroed"]),
                "n_nonzero": int(comp["n_nonzero"]),
                "val_nll_before": round(va_before, 4),
                "val_nll_after": round(va_after, 4),
            }
        rules = [
            Rule(
                rule_id=f"fk_maxent:{fk.feat_names[fid]}",
                kind="feature_keeper_maxent",
                description=f"MaxEnt Feature-Keeper {fk.feat_names[fid]} (theta={float(th):+.3f})",
                spec={"feature_id": int(fid), "tuple": list(fk.feat_tuples[fid])},
                polarity=+1 if float(th) >= 0.0 else -1,
                code_bits=2.0,
                weight=float(th),
                param_bits=4.0,
                lifecycle_op="feature_keeper_peel",
            )
            for fid, th in zip(fk.active_ids, fk.theta)
        ]
        metrics: Dict[str, Any] = {
            "engine": "MaxEntFeatureKeeper",
            "stop_reason": fk.stop_reason,
            "n_layers": len(fk.history),
            "n_rules": len(rules),
            "entropy_bits": round(fk.entropy_bits(), 4),
            "train_nll_bits": round(fk.nll_bits_per_sample(Z_tr), 4),
            "val_nll_bits": round(fk.nll_bits_per_sample(Z_va), 4) if Z_va is not None else None,
        }
        if hs_audit is not None:
            metrics["hypersphere_denoise"] = hs_audit
        backend: Dict[str, Any] = {"engine": fk, "history": fk.history}
        if rebuild_samples > 0:
            Z_reb = fk.rebuild(n_samples=int(rebuild_samples), seed=seed + 101)
            mu_tr = fk.eval_features(Z_tr).mean(axis=0)
            mu_reb = fk.eval_features(Z_reb).mean(axis=0)
            if np.std(mu_tr) > 1e-9 and np.std(mu_reb) > 1e-9:
                fid_r = float(np.corrcoef(mu_tr, mu_reb)[0, 1])
            else:
                fid_r = 1.0
            tr_set = {tuple(row.astype(int)) for row in Z_tr}
            copy_rate = float(np.mean([tuple(row.astype(int)) in tr_set for row in Z_reb]))
            probe = Z_va if Z_va is not None else Z_tr[: min(32, len(Z_tr))]
            ind_scores = [fk.score_individuality(probe[i])["individuality_excess_bits"] for i in range(min(32, len(probe)))]
            metrics["rebuilt_fidelity"] = round(fid_r, 4)
            metrics["verbatim_copy_rate"] = round(copy_rate, 4)
            metrics["individuality_surprisal"] = round(float(np.mean(ind_scores)), 4)
            backend["rebuilt_samples"] = Z_reb
        return rules, metrics, backend, len(fk.history)

    # 1D sequence corpus -> CausalFeatureKeeper (exact O(N), Z=1)
    seqs_tr, seqs_va, V, tok_names = _encode_sequence_corpus(train_samples, val_samples)
    single_lags: Tuple[int, ...] = (1, 2, 3, 4, 6, 8)
    pair_lags: Tuple[Tuple[int, int], ...] = ((1, 2), (1, 3), (2, 3), (1, 4), (3, 6))
    if prior is not None and prior.locality_radius is not None:
        rad = max(1, int(prior.locality_radius))
        single_lags = tuple(d for d in single_lags if d <= rad) or (1,)
        pair_lags = tuple((a, b) for a, b in pair_lags if max(a, b) <= rad)
    if prior is not None and prior.interaction_order is not None and int(prior.interaction_order) == 1:
        pair_lags = ()

    init_confounder = "composition"
    if prior is not None and prior.confounder_structure in ("composition", "dinucleotide", "none"):
        init_confounder = str(prior.confounder_structure)

    max_layers = 12 if ping_pong == "auto" else max(1, int(ping_pong)) if int(ping_pong) > 0 else 1
    cfk = CausalFeatureKeeper(
        vocab_size=V, token_names=tok_names,
        single_lags=single_lags, pair_lags=pair_lags,
    )
    cfk.fit(
        seqs_tr, seqs_va=seqs_va, max_layers=max_layers, n_null=39,
        alpha=float(feature_keeper_alpha), init_confounder=init_confounder, seed=seed,
    )
    hs_audit = None
    if hypersphere_denoise and len(cfk.weights) > 0:
        non_conf = [j for j, r in enumerate(cfk.rules) if not r.name.startswith("confounder:")]
        if non_conf:
            n_toks = max(1, sum(len(s) for s in seqs_tr))
            se_est = max(0.03, 1.0 / math.sqrt(float(n_toks)))
            comp = compress_feature_hypersphere(
                cfk.weights[non_conf], se=np.full(len(non_conf), se_est), alpha=float(feature_keeper_alpha),
            )
            w_cand = cfk.weights.copy()
            w_cand[non_conf] = comp["compressed"]
            probe_s = seqs_va if seqs_va is not None else seqs_tr
            va_before = cfk.nll_bits_per_symbol(probe_s)
            old_w = cfk.weights
            cfk.weights = w_cand
            va_after = cfk.nll_bits_per_symbol(probe_s)
            accepted_hs = bool(va_after <= va_before + 1e-4 and comp["n_zeroed"] > 0)
            if not accepted_hs:
                cfk.weights = old_w
            else:
                keep_idx = [
                    j for j, r in enumerate(cfk.rules)
                    if r.name.startswith("confounder:") or abs(cfk.weights[j]) > 0.0
                ]
                cfk.rules = [cfk.rules[j] for j in keep_idx]
                cfk.weights = cfk.weights[keep_idx]
            hs_audit = {
                "accepted": accepted_hs,
                "n_zeroed": int(comp["n_zeroed"]),
                "n_nonzero": int(comp["n_nonzero"]),
                "val_nll_before": round(va_before, 4),
                "val_nll_after": round(va_after, 4),
            }
    rules = [
        Rule(
            rule_id=f"fk_causal:{r.name}",
            kind="feature_keeper_confounder" if r.name.startswith("confounder:") else "feature_keeper_causal",
            description=f"Causal Feature-Keeper {r.name} (w={float(w_j):+.3f})",
            spec={"conds": [list(c) for c in r.conds], "target": int(r.target)},
            polarity=+1 if float(w_j) >= 0.0 else -1,
            code_bits=float(r.cost_bits),
            weight=float(w_j),
            param_bits=4.0,
            lifecycle_op="feature_keeper_confounder" if r.name.startswith("confounder:") else "feature_keeper_peel",
        )
        for r, w_j in zip(cfk.rules, cfk.weights)
    ]
    metrics = {
        "engine": "CausalFeatureKeeper",
        "init_confounder": init_confounder,
        "stop_reason": cfk.stop_reason,
        "n_layers": len(cfk.history),
        "n_rules": len(rules),
        "n_discovered_rules": sum(1 for r in cfk.rules if not r.name.startswith("confounder:")),
        "entropy_bits": round(cfk.conditional_entropy_bits(seqs_tr), 4),
        "train_nll_bits": round(cfk.nll_bits_per_symbol(seqs_tr), 4),
        "val_nll_bits": round(cfk.nll_bits_per_symbol(seqs_va), 4) if seqs_va is not None else None,
    }
    if hs_audit is not None:
        metrics["hypersphere_denoise"] = hs_audit
    backend = {"engine": cfk, "history": cfk.history}
    if rebuild_samples > 0:
        reb_len = int(round(float(np.median([len(s) for s in seqs_tr]))))
        reb_seqs = cfk.rebuild(n_samples=int(rebuild_samples), length=max(cfk.max_lag + 2, reb_len), seed=seed + 101)
        def _bigram_vec(corpus: Sequence[np.ndarray]) -> np.ndarray:
            v = np.zeros(V * V, dtype=np.float64)
            for s in corpus:
                if len(s) >= 2:
                    codes = s[:-1] * V + s[1:]
                    v += np.bincount(codes, minlength=V * V)
            return v / max(float(v.sum()), 1.0)
        b_tr = _bigram_vec(seqs_tr)
        b_reb = _bigram_vec(reb_seqs)
        fid_r = float(np.corrcoef(b_tr, b_reb)[0, 1]) if (np.std(b_tr) > 1e-9 and np.std(b_reb) > 1e-9) else 1.0
        win = min(12, reb_len)
        tr_wins = {tuple(s[i : i + win]) for s in seqs_tr for i in range(max(0, len(s) - win + 1))}
        n_w, n_copy = 0, 0
        for s in reb_seqs:
            for i in range(max(0, len(s) - win + 1)):
                n_w += 1
                if tuple(s[i : i + win]) in tr_wins:
                    n_copy += 1
        copy_rate = float(n_copy) / float(max(n_w, 1))
        probe_seqs = seqs_va if seqs_va is not None else seqs_tr[: min(16, len(seqs_tr))]
        ind_vals = [cfk.score_individuality(s)["individuality_surprisal_bits"] for s in probe_seqs[:16]]
        metrics["rebuilt_fidelity"] = round(fid_r, 4)
        metrics["verbatim_copy_rate"] = round(copy_rate, 4)
        metrics["individuality_surprisal"] = round(float(np.mean(ind_vals)), 4)
        backend["rebuilt_samples"] = reb_seqs
    return rules, metrics, backend, len(cfk.history)


class ZeroLabelCollisionRouter:
    """Domain-agnostic zero-label inference-time collision router (Wall 4 + Law 3).

    Routes inputs between a fast Tier-0 Crystal and a heavy Tier-1 solver using ONLY
    label-free geometric collision signals:
      1. Law 3 symmetric feature clash:
             S_clash(x) = sum_j |c_j(x)| - |sum_j c_j(x)| = 2 * min(C_+(x), C_-(x)),
         which vanishes whenever all active feature contributions agree in sign and
         spikes whenever strong positive and negative rules collide.
      2. Unsupervised SignedAutoseed forbidden-context crater surprise:
             S_crater(x) = max/mean -log2 P_train(tok | ctx) over rare/zero-count n-grams.
      3. Tier-0 predictive entropy (bits) or uncertainty proxy.

    Thresholds are calibrated strictly on clean validation inputs (zero labels!) via a
    finite-sample conformal quantile so null abstention on clean inputs stays <= alpha.
    """

    def __init__(self, ngram_n: int = 3, smooth: float = 0.5) -> None:
        self.ngram_n = max(1, int(ngram_n))
        self.smooth = float(smooth)
        self.ngram_counts_: Dict[Tuple[Any, ...], int] = {}
        self.ctx_counts_: Dict[Tuple[Any, ...], int] = {}
        self.vocab_size_: int = 1
        self.signal_stats_: Dict[str, Tuple[float, float]] = {}
        self.signal_weights_: Dict[str, float] = {}
        self.threshold_: Optional[float] = None
        self.alpha_: float = 0.05

    @staticmethod
    def score_clash(feature_contribs: Any) -> np.ndarray:
        """Exact Law 3 symmetric clash score: sum(|c_j|) - |sum(c_j)| == 2*min(C_+, C_-)."""
        c = np.asarray(feature_contribs, dtype=np.float64)
        if c.ndim == 1:
            c = c[None, :]
        return np.sum(np.abs(c), axis=-1) - np.abs(np.sum(c, axis=-1))

    @staticmethod
    def score_predictive_entropy(probs: Any) -> np.ndarray:
        """Shannon entropy in bits for binary (N,) or multiclass (N, C) probabilities."""
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim == 1:
            p1 = np.clip(p, 1e-12, 1.0 - 1e-12)
            p0 = 1.0 - p1
            return -(p1 * np.log2(p1) + p0 * np.log2(p0))
        pc = np.clip(p, 1e-12, 1.0)
        pc = pc / np.maximum(np.sum(pc, axis=-1, keepdims=True), 1e-12)
        return -np.sum(pc * np.log2(pc), axis=-1)

    def fit_ngrams(self, train_sequences: Sequence[Sequence[Any]]) -> "ZeroLabelCollisionRouter":
        """Fit unsupervised n-gram context counts on clean training sequences (zero labels)."""
        n = self.ngram_n
        ng: Dict[Tuple[Any, ...], int] = {}
        cc: Dict[Tuple[Any, ...], int] = {}
        vocab = set()
        for seq in train_sequences:
            s = list(seq)
            vocab.update(s)
            if len(s) < n:
                continue
            for i in range(len(s) - n + 1):
                gram = tuple(s[i : i + n])
                ctx = gram[:-1]
                ng[gram] = ng.get(gram, 0) + 1
                cc[ctx] = cc.get(ctx, 0) + 1
        self.ngram_counts_ = ng
        self.ctx_counts_ = cc
        self.vocab_size_ = max(len(vocab), 2)
        return self

    def score_autoseed_crater(
        self,
        sequences: Sequence[Sequence[Any]],
        agg: str = "max",
    ) -> np.ndarray:
        """Unsupervised negative-shoulder / forbidden-context crater surprise in bits."""
        if not self.ngram_counts_:
            raise RuntimeError("Call fit_ngrams(train_sequences) before score_autoseed_crater().")
        n = self.ngram_n
        v = float(self.vocab_size_)
        sm = self.smooth
        scores = np.zeros(len(sequences), dtype=np.float64)
        for idx, seq in enumerate(sequences):
            s = list(seq)
            if len(s) < n:
                scores[idx] = 0.0
                continue
            surprises = []
            for i in range(len(s) - n + 1):
                gram = tuple(s[i : i + n])
                ctx = gram[:-1]
                c_g = float(self.ngram_counts_.get(gram, 0))
                c_ctx = float(self.ctx_counts_.get(ctx, 0))
                p_hat = (c_g + sm) / (c_ctx + sm * v)
                surprises.append(-math.log2(max(p_hat, 1e-12)))
            if agg == "mean":
                scores[idx] = float(np.mean(surprises))
            elif agg == "sum":
                scores[idx] = float(np.sum(surprises))
            else:
                scores[idx] = float(np.max(surprises))
        return scores

    def combine_signals(
        self,
        signals: Dict[str, Any],
        weights: Optional[Dict[str, float]] = None,
        fit_stats: bool = False,
    ) -> np.ndarray:
        """Standardize and linearly combine zero-label collision signals using calibration stats."""
        if not signals:
            raise ValueError("signals dict must be non-empty")
        keys = list(signals.keys())
        if fit_stats:
            self.signal_stats_ = {}
            self.signal_weights_ = dict(weights) if weights is not None else {k: 1.0 for k in keys}
            for k in keys:
                arr = np.asarray(signals[k], dtype=np.float64).ravel()
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med)))
                scale = 1.4826 * mad if mad > 1e-9 else float(np.std(arr))
                if scale < 1e-9:
                    scale = 1.0
                self.signal_stats_[k] = (med, scale)
        w_map = weights if weights is not None else self.signal_weights_
        out = None
        for k in keys:
            arr = np.asarray(signals[k], dtype=np.float64).ravel()
            med, scale = self.signal_stats_.get(k, (0.0, 1.0))
            z = (arr - med) / scale
            w = float(w_map.get(k, 1.0))
            out = w * z if out is None else out + w * z
        assert out is not None
        return out

    def fit_calibration(self, clean_scores: Any, alpha: float = 0.05) -> float:
        """Set finite-sample conformal abstention threshold on clean calibration scores (zero labels)."""
        s = np.asarray(clean_scores, dtype=np.float64).ravel()
        if len(s) == 0:
            raise ValueError("clean_scores must be non-empty")
        a = float(alpha)
        if not (0.0 < a < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {a}")
        self.alpha_ = a
        n = len(s)
        # Finite-sample conformal quantile: ceil((n + 1) * (1 - alpha)) / n
        q = min(1.0, math.ceil((n + 1) * (1.0 - a)) / float(n))
        self.threshold_ = float(np.quantile(s, q, method="higher" if q < 1.0 else "linear"))
        return self.threshold_

    def route(self, scores: Any, budget: Optional[float] = None) -> np.ndarray:
        """Return boolean escalation mask (True => escalate to Tier-1 solver)."""
        s = np.asarray(scores, dtype=np.float64).ravel()
        n = len(s)
        if n == 0:
            return np.zeros(0, dtype=bool)
        if budget is not None:
            b = float(budget)
            if b <= 0.0:
                return np.zeros(n, dtype=bool)
            if b >= 1.0:
                return np.ones(n, dtype=bool)
            k = max(1, min(n, int(round(b * n))))
            idx = np.argsort(s, kind="mergesort")[::-1][:k].copy()
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            return mask
        if self.threshold_ is None:
            raise RuntimeError("Call fit_calibration(clean_scores, alpha) or specify budget.")
        return s > self.threshold_


def estimate_spectral_deff(
    X: Any,
    tau2_over_sigma2: float = 1.0,
) -> Dict[str, Any]:
    """Exact anisotropic spectral effective dimension & Fluid log-det complexity (Wall 6).

    For covariate matrix X (shape N x d) with sample covariance eigenvalues lambda_1..lambda_d
    and prior SNR `r = tau^2 / sigma^2`:
      - `spectral_d_eff`          = sum_j (r * lambda_j) / (1 + r * lambda_j) in [0, d]
      - `spectral_logdet_bits`    = 0.5 * sum_j log2(1 + r * lambda_j)
      - `isotropic_logdet_bits`   = 0.5 * d * log2(1 + r * mean(lambda))
      - `anisotropy_savings_bits` = isotropic - spectral >= 0  (Schur-concavity!)
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"X must be 2D with N >= 2 and d >= 1, got shape {arr.shape}")
    N, d = arr.shape
    Xc = arr - np.mean(arr, axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / float(N)
    eigs = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    r = max(1e-12, float(tau2_over_sigma2))
    d_eff = float(np.sum((r * eigs) / (1.0 + r * eigs)))
    spec_bits = float(0.5 * np.sum(np.log2(1.0 + r * eigs)))
    mean_eig = float(np.mean(eigs))
    iso_bits = float(0.5 * d * math.log2(1.0 + r * mean_eig))
    return {
        "nominal_d": int(d),
        "spectral_d_eff": round(d_eff, 4),
        "spectral_logdet_bits": round(spec_bits, 4),
        "isotropic_logdet_bits": round(iso_bits, 4),
        "anisotropy_savings_bits": round(max(0.0, iso_bits - spec_bits), 4),
        "compression_ratio": round(d_eff / float(d), 4),
    }


class UniversalVilleShiftGate:
    """Exact anytime-valid Universal Mixture Ville E-Process for online shift detection (Wall 2).

    Combines a K-regime library martingale and a strictly causal shadow-TTT martingale:
        M_t^univ = (1 - w) * M_t^{K-regime} + w * M_t^{causal-TTT},   E_{H_0}[M_t^univ] == 1.
    By Ville's inequality, P_{H_0}(exists t >= 1: log2 M_t^univ >= log2(1 / alpha)) <= alpha
    across an unbounded horizon with zero time union-bound penalty.
    """

    def __init__(self, alpha: float = 0.02, mix_weight: float = 0.5) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not (0.0 <= float(mix_weight) <= 1.0):
            raise ValueError(f"mix_weight must be in [0, 1], got {mix_weight}")
        self.alpha = float(alpha)
        self.mix_weight = float(mix_weight)
        self.threshold_bits = float(math.log2(1.0 / self.alpha))
        self.reset()

    def reset(self) -> None:
        self.t: int = 0
        self.log2_m_regime: float = 0.0
        self.log2_m_ttt: float = 0.0
        self.triggered: bool = False
        self.trigger_step: Optional[int] = None

    @property
    def log2_e_value(self) -> float:
        w = self.mix_weight
        if w <= 0.0:
            return self.log2_m_regime
        if w >= 1.0:
            return self.log2_m_ttt
        a = math.log(1.0 - w) + self.log2_m_regime * math.log(2.0)
        b = math.log(w) + self.log2_m_ttt * math.log(2.0)
        mx = max(a, b)
        return float((mx + math.log(math.exp(a - mx) + math.exp(b - mx))) / math.log(2.0))

    def update(self, log2_lr_regime: float, log2_lr_ttt: float = 0.0) -> Dict[str, Any]:
        """Advance one strictly causal step with per-step log2 likelihood-ratio increments."""
        self.t += 1
        self.log2_m_regime += float(log2_lr_regime)
        self.log2_m_ttt += float(log2_lr_ttt)
        ev_bits = self.log2_e_value
        if not self.triggered and ev_bits >= self.threshold_bits:
            self.triggered = True
            self.trigger_step = self.t
        return {
            "t": self.t,
            "log2_e_value": round(ev_bits, 4),
            "threshold_bits": round(self.threshold_bits, 4),
            "triggered": self.triggered,
            "trigger_step": self.trigger_step,
        }


def run_self_abstractor(
    *,
    mode: AbstractionMode = "auto",
    stage: str = "auto",
    warp: Union[str, int] = "auto",
    warp_type: str = "jump",
    warp_gate: str = "fixed",
    warp_kraft_alpha: float = 0.05,
    gate_mode: str = "fixed",
    kraft_alpha: float = 0.05,
    prior: Optional[Union[StructurePrior, str, Path, Dict[str, Any]]] = None,
    ping_pong: Union[str, int] = "auto",
    polish_steps: int = 0,
    null_strategy: str = "auto",
    feature_keeper_alpha: float = 0.05,
    crystal_fluid_gate: bool = False,
    rebuild_samples: int = 0,
    hypersphere_denoise: bool = False,
    # Generative / Combined mode inputs (`AdversarialSelfExtractor` or `FeatureKeeper`):
    adapter: Optional[DomainAdapter] = None,
    train_samples: Optional[Sequence[Any]] = None,
    val_samples: Optional[Sequence[Any]] = None,
    initial_model: Optional[GenerativeModel] = None,
    ase_config: Optional[ASEConfig] = None,
    adversary_levels: Optional[Tuple[int, ...]] = None,  # Multi-adversary ensemble levels (default (0, 1, 2) in mode='combined')
    # Discriminative / No-Generator mode inputs (`UnifiedFQWSelfAbstractor`):
    f_ai: Optional[Callable] = None,
    X_train: Optional[Any] = None,
    y_train: Optional[Any] = None,
    X_val: Optional[Any] = None,
    y_val: Optional[Any] = None,
    X_test: Optional[Any] = None,
    y_test: Optional[Any] = None,
    fqw_kwargs: Optional[Dict[str, Any]] = None,
    # Inference-time mode inputs (frozen LLM / diffusion steerer):
    target_samples: Optional[Sequence[Any]] = None,
    draft_generator: Optional[Callable[[Sequence[Any], Optional[InferenceAbstractionArtifact]], Sequence[Any]]] = None,
    cal_prompts: Optional[Sequence[Any]] = None,
    tokenize_fn: Optional[Callable[[Any], Sequence[Any]]] = None,
    seed: int = 42,
    verbose: bool = True,
) -> UnifiedAbstractionResult:
    """Unified high-level entry point for all 4 self-abstractor modes.

    See `API_GUIDE_HUMANS.md` and `API_GUIDE_AGENTS.md` for full contracts and examples.
    """
    t0 = time.perf_counter()
    norm_stage = normalize_stage(stage)
    norm_warp = normalize_warp(warp)
    norm_warp_type = normalize_warp_type(warp_type)
    norm_null = normalize_null_strategy(null_strategy)
    if not (0.0 < float(feature_keeper_alpha) < 1.0):
        raise ValueError(f"feature_keeper_alpha must be in (0, 1), got {feature_keeper_alpha}")
    if int(rebuild_samples) < 0:
        raise ValueError(f"rebuild_samples must be >= 0, got {rebuild_samples}")
    resolved_prior = StructurePrior.from_spec(prior)
    resolved_mode = _infer_mode(
        mode, adapter, f_ai, y_train, draft_generator,
        train_samples=train_samples, null_strategy=norm_null,
    )

    if resolved_mode == "generative" and norm_null == "feature_keeper" and adapter is None:
        if train_samples is None:
            raise ValueError("mode='generative' with null_strategy='feature_keeper' requires `train_samples`.")
        rules, metrics, backend, n_layers = _run_generative_feature_keeper(
            train_samples=train_samples,
            val_samples=val_samples,
            prior=resolved_prior,
            ping_pong=ping_pong,
            feature_keeper_alpha=float(feature_keeper_alpha),
            rebuild_samples=int(rebuild_samples),
            hypersphere_denoise=bool(hypersphere_denoise),
            seed=seed,
        )
        if resolved_prior is not None:
            metrics["prior_wiring_audit"] = resolved_prior.audit_wiring("generative")
        return UnifiedAbstractionResult(
            mode="generative",
            stage=norm_stage,
            warp=norm_warp,
            warp_type=norm_warp_type,
            resolved_prior=resolved_prior.to_dict() if resolved_prior else None,
            ping_pong_setting=ping_pong,
            ping_pong_executed=n_layers,
            polish_steps=0,
            rules=rules,
            summary_metrics=metrics,
            backend_result=backend,
            null_strategy=norm_null,
            wall_seconds=time.perf_counter() - t0,
        )

    if resolved_mode in ("generative", "combined"):
        if adapter is None or train_samples is None or val_samples is None:
            raise ValueError(f"mode={resolved_mode!r} requires `adapter`, `train_samples`, and `val_samples`.")
        cfg = ase_config if ase_config is not None else ASEConfig(seed=seed, verbose=verbose)
        eff_adv = adversary_levels if adversary_levels is not None else ((0, 1, 2) if resolved_mode == "combined" else None)
        # Attach prior / ping_pong / stage / warp / warp_type / warp_gate / adversary_levels onto a cloned config only if explicitly set
        if (
            resolved_prior is not None
            or ping_pong != "auto"
            or norm_stage != "auto"
            or norm_warp != "auto"
            or norm_warp_type != "jump"
            or warp_gate != "fixed"
            or warp_kraft_alpha != 0.05
            or gate_mode != "fixed"
            or kraft_alpha != 0.05
            or eff_adv is not None
        ):
            import copy
            cfg = copy.deepcopy(cfg)
            if resolved_prior is not None:
                cfg.prior = resolved_prior
            if ping_pong != "auto":
                cfg.ping_pong = ping_pong
            if norm_stage != "auto":
                cfg.stage = norm_stage
            if norm_warp != "auto":
                cfg.warp = norm_warp
            if norm_warp_type != "jump":
                cfg.warp_type = norm_warp_type
            if warp_gate != "fixed":
                cfg.warp_gate = warp_gate
            if warp_kraft_alpha != 0.05:
                cfg.warp_kraft_alpha = warp_kraft_alpha
            if gate_mode != "fixed":
                cfg.gate_mode = gate_mode
            if kraft_alpha != 0.05:
                cfg.kraft_alpha = float(kraft_alpha)
            if eff_adv is not None:
                cfg.adversary_levels = tuple(eff_adv)
        res: ASEResult = AdversarialSelfExtractor(adapter, cfg).run(
            train_samples, val_samples, initial_model=initial_model
        )
        last = res.history[-1] if res.history else None
        metrics = {
            "stop_reason": res.stop_reason,
            "n_rules": len(res.final_model.get_rules()),
            "model_bits": res.final_model.model_bits(),
            "val_nll_bits": last.val_nll_bits_after if last else res.final_model.mean_nll_bits(val_samples),
            "val_mdl_bits": last.val_mdl_bits_after if last else res.final_model.total_mdl_bits(val_samples),
            "final_disc_val_auc": last.disc_val_auc if last else None,
            "lifecycle_counts": dict(res.lifecycle_counts),
        }
        if last and last.per_adversary_auc:
            metrics["per_adversary_auc"] = dict(last.per_adversary_auc)
        if resolved_prior is not None:
            metrics["prior_wiring_audit"] = resolved_prior.audit_wiring(resolved_mode)
        if res.pre_warp_checkpoint is not None:
            pre_mdl = res.pre_warp_checkpoint.total_mdl_bits(val_samples)
            metrics["pre_warp_val_mdl_bits"] = pre_mdl
            metrics["warp11_improved_over_checkpoint"] = bool(metrics["val_mdl_bits"] < pre_mdl)
        if cfg.warp_gate != "fixed":
            metrics["warp_gate"] = cfg.warp_gate
            metrics["warp_kraft_alpha"] = float(cfg.warp_kraft_alpha)

        # If mode='combined' ALSO received supervised f_ai + X_train/y_train, fuse with discriminative FQW too!
        if resolved_mode == "combined" and f_ai is not None and X_train is not None and y_train is not None and X_val is not None and y_val is not None:
            disc_out = run_self_abstractor(
                mode="discriminative", stage=norm_stage, warp=norm_warp, warp_type=norm_warp_type,
                prior=resolved_prior, ping_pong=ping_pong,
                null_strategy=norm_null, feature_keeper_alpha=feature_keeper_alpha,
                crystal_fluid_gate=crystal_fluid_gate,
                f_ai=f_ai, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test, fqw_kwargs=fqw_kwargs, seed=seed, verbose=verbose,
            )
            return UnifiedAbstractionResult(
                mode="combined",
                stage=norm_stage,
                warp=norm_warp,
                warp_type=norm_warp_type,
                resolved_prior=resolved_prior.to_dict() if resolved_prior else None,
                ping_pong_setting=ping_pong,
                ping_pong_executed=len(res.history) + disc_out.ping_pong_executed,
                polish_steps=0,
                rules=res.final_model.get_rules() + disc_out.rules,
                summary_metrics={"multi_adversary_generative": metrics, "discriminative": disc_out.summary_metrics},
                backend_result={"generative": res, "discriminative": disc_out.backend_result},
                prior_relaxation_events=list(res.prior_relaxation_events),
                warp_events=list(res.warp_events),
                pre_warp_checkpoint=res.pre_warp_checkpoint,
                null_strategy=norm_null,
                wall_seconds=time.perf_counter() - t0,
            )

        return UnifiedAbstractionResult(
            mode=resolved_mode,
            stage=norm_stage,
            warp=norm_warp,
            warp_type=norm_warp_type,
            resolved_prior=resolved_prior.to_dict() if resolved_prior else None,
            ping_pong_setting=ping_pong,
            ping_pong_executed=len(res.history),
            polish_steps=0,
            rules=res.final_model.get_rules(),
            summary_metrics=metrics,
            backend_result=res,
            prior_relaxation_events=list(res.prior_relaxation_events),
            warp_events=list(res.warp_events),
            pre_warp_checkpoint=res.pre_warp_checkpoint,
            null_strategy=norm_null,
            wall_seconds=time.perf_counter() - t0,
        )

    if resolved_mode == "discriminative":
        if f_ai is None or X_train is None or y_train is None or X_val is None or y_val is None:
            raise ValueError("mode='discriminative' requires `f_ai`, `X_train`, `y_train`, `X_val`, and `y_val`.")
        import torch
        from adversarial_self_abstractor.unified_fqw_abstractor import UnifiedFQWSelfAbstractor

        init_kw, fit_kw = resolve_fqw_kwargs(fqw_kwargs or {}, resolved_prior, ping_pong=ping_pong)
        init_kw, fit_kw = apply_stage_warp_to_fqw(init_kw, fit_kw, stage=norm_stage, warp=norm_warp)
        init_kw.setdefault("seed", seed)
        fit_kw.setdefault("verbose", verbose)
        abs_engine = UnifiedFQWSelfAbstractor(**init_kw)
        x_tr_t = X_train if isinstance(X_train, torch.Tensor) else torch.as_tensor(X_train, dtype=torch.float32)
        x_va_t = X_val if isinstance(X_val, torch.Tensor) else torch.as_tensor(X_val, dtype=torch.float32)
        x_te_t = None if X_test is None else (X_test if isinstance(X_test, torch.Tensor) else torch.as_tensor(X_test, dtype=torch.float32))
        y_tr_np = np.asarray(y_train, dtype=np.float32)
        y_va_np = np.asarray(y_val, dtype=np.float32)
        y_te_np = None if y_test is None else np.asarray(y_test, dtype=np.float32)
        # Gracefully accept 1D scalar targets (N,) alongside 2D binned targets (N, n_bins)
        if y_tr_np.ndim == 1:
            y_tr_np = y_tr_np[:, None]
            y_va_np = y_va_np[:, None]
            if y_te_np is not None and y_te_np.ndim == 1:
                y_te_np = y_te_np[:, None]

            def _wrapped_f_ai(xt: torch.Tensor) -> torch.Tensor:
                out = f_ai(xt)
                return out.unsqueeze(-1) if out.ndim == 1 else out

            f_ai_eff = _wrapped_f_ai
        else:
            f_ai_eff = f_ai

        fqw_res = abs_engine.fit(
            f_ai_eff, x_tr_t, y_tr_np, x_va_t, y_va_np,
            x_te=x_te_t, y_te=y_te_np,
            **fit_kw,
        )
        rules = [
            Rule(
                rule_id=getattr(op, "op_id", f"fqw_op_{i}"),
                kind=type(op).__name__,
                description=f"{type(op).__name__}({getattr(op, 'op_id', i)})",
                spec={"origin": getattr(op, "origin", "fqw")},
                polarity=0,
                code_bits=float(op.struct_bits()) if hasattr(op, "struct_bits") else 10.0,
                param_bits=float(op.effective_params()) if hasattr(op, "effective_params") else 4.0,
                lifecycle_op="fqw_wake_sleep",
            )
            for i, op in enumerate(abs_engine.library)
        ]
        metrics = {
            "n_operators": len(abs_engine.library),
            "val_r2": fqw_res.get("val_r2", fqw_res.get("final_val", {}).get("r2")),
            "val_mdl_bits": fqw_res.get("val_mdl_bits", fqw_res.get("final_val", {}).get("mdl_total_bits")),
            "geometry_profile": abs_engine.geometry_profile,
        }
        if norm_null == "feature_keeper" or crystal_fluid_gate:
            ev_fk = abs_engine._score_library(
                abs_engine.library, x_tr_t, y_tr_np, x_va_t, y_va_np, y_tr_np.shape[1], {}, {}
            )
            crys_tr = np.asarray(ev_fk["p_tr"], dtype=np.float64)
            crys_va = np.asarray(ev_fk["p_va"], dtype=np.float64)

        if norm_null == "feature_keeper":
            from adversarial_self_abstractor.feature_keeper import FeatureKeeperProposerBridge

            y_tr_1d = y_tr_np.mean(axis=1) if y_tr_np.ndim > 1 else y_tr_np
            uniq_y = np.unique(y_tr_1d)
            fk_task = "binary" if (len(uniq_y) <= 2 and all(float(u) in (0.0, 1.0) for u in uniq_y)) else "regression"
            crys_tr_1d = crys_tr.mean(axis=1) if crys_tr.ndim > 1 else crys_tr
            x_tr_np = x_tr_t.detach().cpu().numpy()
            if x_tr_np.ndim == 3:
                # Compact candidate bank: global channel composition + per-position channel activations
                phi_comp = x_tr_np.mean(axis=2)  # (N, C)
                phi_flat = x_tr_np.reshape(len(x_tr_np), -1)  # (N, C*L)
                Phi_tr = np.concatenate([phi_comp, phi_flat], axis=1)
                f_names = [f"comp_c{c}" for c in range(x_tr_np.shape[1])] + [
                    f"c{c}_p{p}" for c in range(x_tr_np.shape[1]) for p in range(x_tr_np.shape[2])
                ]
            else:
                Phi_tr = x_tr_np.reshape(len(x_tr_np), -1)
                f_names = [f"f{i}" for i in range(Phi_tr.shape[1])]
            bridge = FeatureKeeperProposerBridge(task=fk_task, n_null=39, alpha=float(feature_keeper_alpha))
            fk_gate = bridge.screen_candidates(
                y_tr_1d, crys_tr_1d, Phi_tr, feature_names=f_names, round_idx=1, seed=seed,
            )
            metrics["feature_keeper_gate"] = {
                "task": fk_task,
                "alpha": float(feature_keeper_alpha),
                "residual_stopped": bool(fk_gate["stopped"]),
                "floor_bits": fk_gate["floor_bits"],
                "top_residual_cmi_bits": fk_gate["top_cmi_bits"],
                "remaining_candidates": list(fk_gate["accepted_names"][:8]),
            }
        if crystal_fluid_gate:
            with torch.no_grad():
                fluid_va = f_ai_eff(x_va_t).detach().cpu().numpy()
            metrics["crystal_fluid_gate"] = _eval_crystal_fluid_gate(crys_va, fluid_va, y_va_np)
        if resolved_prior is not None:
            metrics["prior_wiring_audit"] = resolved_prior.audit_wiring("discriminative")
        return UnifiedAbstractionResult(
            mode="discriminative",
            stage=norm_stage,
            warp=norm_warp,
            warp_type=norm_warp_type,
            resolved_prior=resolved_prior.to_dict() if resolved_prior else None,
            ping_pong_setting=ping_pong,
            ping_pong_executed=len(abs_engine.history),
            polish_steps=0,
            rules=rules,
            summary_metrics=metrics,
            backend_result={"engine": abs_engine, "fit_output": fqw_res},
            null_strategy=norm_null,
            wall_seconds=time.perf_counter() - t0,
        )

    if resolved_mode == "hybrid":
        gen_out = run_self_abstractor(
            mode="generative", stage=norm_stage, warp=norm_warp, warp_type=norm_warp_type,
            warp_gate=warp_gate, warp_kraft_alpha=warp_kraft_alpha,
            gate_mode=gate_mode, kraft_alpha=kraft_alpha,
            prior=resolved_prior, ping_pong=ping_pong,
            null_strategy=norm_null, feature_keeper_alpha=feature_keeper_alpha,
            rebuild_samples=rebuild_samples, hypersphere_denoise=hypersphere_denoise,
            adapter=adapter, train_samples=train_samples, val_samples=val_samples,
            initial_model=initial_model, ase_config=ase_config, seed=seed, verbose=verbose,
        )
        disc_out = run_self_abstractor(
            mode="discriminative", stage=norm_stage, warp=norm_warp, warp_type=norm_warp_type,
            prior=resolved_prior, ping_pong=ping_pong,
            null_strategy=norm_null, feature_keeper_alpha=feature_keeper_alpha,
            crystal_fluid_gate=crystal_fluid_gate,
            f_ai=f_ai, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
            X_test=X_test, y_test=y_test, fqw_kwargs=fqw_kwargs, seed=seed, verbose=verbose,
        )
        return UnifiedAbstractionResult(
            mode="hybrid",
            stage=norm_stage,
            warp=norm_warp,
            warp_type=norm_warp_type,
            resolved_prior=resolved_prior.to_dict() if resolved_prior else None,
            ping_pong_setting=ping_pong,
            ping_pong_executed=gen_out.ping_pong_executed + disc_out.ping_pong_executed,
            polish_steps=0,
            rules=gen_out.rules + disc_out.rules,
            summary_metrics={"generative": gen_out.summary_metrics, "discriminative": disc_out.summary_metrics},
            backend_result={"generative": gen_out.backend_result, "discriminative": disc_out.backend_result},
            prior_relaxation_events=gen_out.prior_relaxation_events,
            warp_events=gen_out.warp_events,
            pre_warp_checkpoint=gen_out.pre_warp_checkpoint,
            null_strategy=norm_null,
            wall_seconds=time.perf_counter() - t0,
        )

    # mode == "inference"
    if target_samples is None or draft_generator is None or cal_prompts is None:
        raise ValueError("mode='inference' requires `target_samples`, `draft_generator`, and `cal_prompts`.")
    eff_polish = polish_steps
    if norm_stage == "polish" and eff_polish == 0:
        eff_polish = 2
    eff_pp = ping_pong
    if eff_pp == "auto" and (norm_stage == "escape" or (isinstance(norm_warp, int) and norm_warp >= 9)):
        eff_pp = 2
    artifact, rounds_exec, inf_metrics = _run_inference_mode(
        target_samples=target_samples,
        draft_generator=draft_generator,
        cal_prompts=cal_prompts,
        tokenize_fn=tokenize_fn,
        prior=resolved_prior,
        ping_pong=eff_pp,
        polish_steps=eff_polish,
    )
    if resolved_prior is not None:
        inf_metrics["prior_wiring_audit"] = resolved_prior.audit_wiring("inference")
    return UnifiedAbstractionResult(
        mode="inference",
        stage=norm_stage,
        warp=norm_warp,
        warp_type=norm_warp_type,
        resolved_prior=resolved_prior.to_dict() if resolved_prior else None,
        ping_pong_setting=ping_pong,
        ping_pong_executed=rounds_exec,
        polish_steps=eff_polish,
        rules=artifact.to_rules(),
        summary_metrics=inf_metrics,
        backend_result=artifact,
        null_strategy=norm_null,
        wall_seconds=time.perf_counter() - t0,
    )


def _cli_main(argv: Optional[Sequence[str]] = None) -> None:
    """Lightweight inspection CLI: `python -m self_abstractor_api --list-presets | --show-prior <name> | --show-warp-scale`."""
    p = argparse.ArgumentParser(prog="python -m self_abstractor_api", description="Unified Self-Abstractor API helper.")
    p.add_argument("--list-presets", action="store_true", help="List available StructurePrior presets")
    p.add_argument("--show-prior", default=None, help="Print JSON schema of a StructurePrior preset or file")
    p.add_argument("--show-warp-scale", action="store_true", help="Print the 0..11 warp (wormhole barrier-escape) table")
    p.add_argument("--show-prior-status", action="store_true", help="Print wiring status (wired vs declared_for_future) of every StructurePrior field")
    args = p.parse_args(argv)
    if args.list_presets:
        print(json.dumps(sorted(PRIOR_PRESETS.keys()), indent=2))
    elif args.show_prior:
        pr = StructurePrior.from_spec(args.show_prior)
        print(StructurePrior().to_json() if pr is None else pr.to_json())
    elif args.show_warp_scale:
        print(json.dumps(WARP_SCALE_TABLE, indent=2))
    elif args.show_prior_status:
        print(json.dumps(PRIOR_FIELD_STATUS, indent=2))
    else:
        p.print_help()


__all__ = [
    "AbstractionMode",
    "ASEConfig",
    "ASEResult",
    "AdversarialSelfExtractor",
    "InferenceAbstractionArtifact",
    "MAX_SAFE_WARP",
    "MAX_WARP",
    "PRIOR_FIELD_STATUS",
    "PRIOR_PRESETS",
    "PerLayerAutoAbstractionGate",
    "PriorController",
    "SearchSchedule",
    "StructurePrior",
    "UnifiedAbstractionResult",
    "UniversalVilleShiftGate",
    "VALID_NULL_STRATEGIES",
    "VALID_STAGES",
    "VALID_WARP_TYPES",
    "CoveringNetKraftGate",
    "SpectralRLCTPhaseSwitch",
    "UniversalVilleSwitch",
    "WARP_SCALE_TABLE",
    "ZeroLabelCollisionRouter",
    "compress_feature_hypersphere",
    "conformal_hypersphere_denoise",
    "effective_candidate_rank",
    "estimate_spectral_deff",
    "hypersphere_denoise_1edit",
    "kraft_residual_selection_bits",
    "kraft_selection_bits",
    "kraft_warp_margin_bits",
    "measure_positional_coupling",
    "run_self_abstractor",
]

if __name__ == "__main__":
    _cli_main()
