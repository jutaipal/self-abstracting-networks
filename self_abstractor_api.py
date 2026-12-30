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

from adversarial_self_extraction.core.engine import ASEConfig, ASEResult, AdversarialSelfExtractor, kraft_warp_margin_bits
from self_abstractor_theory_primitives import (
    CoveringNetKraftGate,
    SpectralRLCTPhaseSwitch,
    UniversalVilleSwitch,
    conformal_hypersphere_denoise,
)
from adversarial_self_extraction.core.interfaces import DomainAdapter, GenerativeModel, Rule
from adversarial_self_extraction.core.priors import (
    MAX_SAFE_WARP,
    MAX_WARP,
    PRIOR_FIELD_STATUS,
    PRIOR_PRESETS,
    PriorController,
    SearchSchedule,
    StructurePrior,
    VALID_STAGES,
    VALID_WARP_TYPES,
    WARP_SCALE_TABLE,
    apply_stage_warp_to_fqw,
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
    wall_seconds: float = 0.0

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "stage": self.stage,
            "warp": self.warp,
            "warp_type": self.warp_type,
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
) -> str:
    if mode != "auto":
        if mode not in ("generative", "discriminative", "hybrid", "combined", "inference"):
            raise ValueError(f"Unknown mode={mode!r}; expected one of auto|generative|discriminative|hybrid|combined|inference")
        return mode
    has_gen = adapter is not None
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
        "Cannot infer mode='auto': provide `adapter` (generative), `f_ai`+`X_train` (discriminative), "
        "both (hybrid), or `draft_generator`+`target_samples` (inference)."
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


def run_self_abstractor(
    *,
    mode: AbstractionMode = "auto",
    stage: str = "auto",
    warp: Union[str, int] = "auto",
    warp_type: str = "jump",
    warp_gate: str = "fixed",
    warp_kraft_alpha: float = 0.05,
    prior: Optional[Union[StructurePrior, str, Path, Dict[str, Any]]] = None,
    ping_pong: Union[str, int] = "auto",
    polish_steps: int = 0,
    # Generative / Combined mode inputs (`AdversarialSelfExtractor`):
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
    resolved_prior = StructurePrior.from_spec(prior)
    resolved_mode = _infer_mode(mode, adapter, f_ai, y_train, draft_generator)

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
            wall_seconds=time.perf_counter() - t0,
        )

    if resolved_mode == "hybrid":
        gen_out = run_self_abstractor(
            mode="generative", stage=norm_stage, warp=norm_warp, warp_type=norm_warp_type,
            warp_gate=warp_gate, warp_kraft_alpha=warp_kraft_alpha,
            prior=resolved_prior, ping_pong=ping_pong,
            adapter=adapter, train_samples=train_samples, val_samples=val_samples,
            initial_model=initial_model, ase_config=ase_config, seed=seed, verbose=verbose,
        )
        disc_out = run_self_abstractor(
            mode="discriminative", stage=norm_stage, warp=norm_warp, warp_type=norm_warp_type, prior=resolved_prior, ping_pong=ping_pong,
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
    "PriorController",
    "SearchSchedule",
    "StructurePrior",
    "UnifiedAbstractionResult",
    "VALID_STAGES",
    "VALID_WARP_TYPES",
    "CoveringNetKraftGate",
    "SpectralRLCTPhaseSwitch",
    "UniversalVilleSwitch",
    "WARP_SCALE_TABLE",
    "ZeroLabelCollisionRouter",
    "conformal_hypersphere_denoise",
    "kraft_warp_margin_bits",
    "run_self_abstractor",
]

if __name__ == "__main__":
    _cli_main()
