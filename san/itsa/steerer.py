"""Frozen-Generator Logit Contrast Steerer (`san.itsa.steerer`).

Pure Python stdlib (zero PyTorch / NumPy required). Cleanly separates lightweight runtime
token / n-gram logit-bias calibration for frozen LLMs and block-diffusion models from full
online causal `DynamicReversibleITSA`.

Layer 3 (`self_abstractor_api.py`, `mode="inference"`) delegates down to this module.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from san.core.priors import StructurePrior
from san.core.types import AbstractionReport, CostReport, Provenance, Rule


@dataclass
class InferenceAbstractionArtifact:
    """Reusable, serializable runtime steering artifact extracted by `LogitContrastSteerer`."""
    token_min_penalties: Dict[Any, float]
    motif_min_penalties: Dict[Tuple[Any, ...], float]
    motif_max_boosts: Dict[Tuple[Any, ...], float]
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

    def to_rules(self) -> List[Any]:
        """Convert top MIN/MAX runtime biases into legacy `adversarial_self_extraction` `Rule` objects."""
        from adversarial_self_extraction.core.interfaces import Rule as LegacyRule

        rules: List[Any] = []
        for tok, pen in sorted(self.token_min_penalties.items(), key=lambda kv: -kv[1])[:25]:
            rules.append(LegacyRule(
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
            rules.append(LegacyRule(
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
            rules.append(LegacyRule(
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

    def to_san_rules(self) -> List[Rule]:
        """Convert top MIN/MAX runtime biases into zero-dependency `san.core.Rule` objects."""
        out: List[Rule] = []
        for tok, pen in sorted(self.token_min_penalties.items(), key=lambda kv: -kv[1])[:25]:
            out.append(Rule(
                rule_id=f"inf_tok_min:{tok!r}",
                kind="token_min_veto",
                description=f"Veto overproduced generator token {tok!r} (-{pen:.2f})",
                spec={"token": tok},
                polarity=-1,
                weight=-float(pen),
                provenance=Provenance(origin="san.itsa.LogitContrastSteerer", op="inference_self_abstract"),
            ))
        for gram, pen in sorted(self.motif_min_penalties.items(), key=lambda kv: -kv[1])[:25]:
            out.append(Rule(
                rule_id=f"inf_motif_min:{gram!r}",
                kind="motif_min_veto",
                description=f"Veto overproduced motif {gram!r} (-{pen:.2f})",
                spec={"pattern": list(gram), "k": len(gram)},
                polarity=-1,
                weight=-float(pen),
                provenance=Provenance(origin="san.itsa.LogitContrastSteerer", op="inference_self_abstract"),
            ))
        for gram, boost in sorted(self.motif_max_boosts.items(), key=lambda kv: -kv[1])[:25]:
            out.append(Rule(
                rule_id=f"inf_motif_max:{gram!r}",
                kind="motif_max_boost",
                description=f"Boost underproduced target motif {gram!r} (+{boost:.2f})",
                spec={"pattern": list(gram), "k": len(gram)},
                polarity=+1,
                weight=+float(boost),
                provenance=Provenance(origin="san.itsa.LogitContrastSteerer", op="inference_self_abstract"),
            ))
        return out


def extract_inference_contrast(
    target_token_seqs: Sequence[Sequence[Any]],
    draft_token_seqs: Sequence[Sequence[Any]],
    prior: Optional[StructurePrior],
    min_llr: float = 1.25,
) -> Tuple[Dict[Any, float], Dict[Tuple[Any, ...], float], Dict[Tuple[Any, ...], float]]:
    """Domain-agnostic token + n-gram contrast between generator drafts and target sequences."""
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
                c_t[tuple(seq[i : i + k])] += 1
        for seq in draft_token_seqs:
            for i in range(len(seq) - k + 1):
                c_g[tuple(seq[i : i + k])] += 1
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


def run_logit_contrast_calibration(
    target_samples: Sequence[Any],
    draft_generator: Callable[[Sequence[Any], Optional[InferenceAbstractionArtifact]], Sequence[Any]],
    cal_prompts: Sequence[Any],
    tokenize_fn: Optional[Callable[[Any], Sequence[Any]]],
    prior: Optional[StructurePrior],
    ping_pong: Union[str, int],
    polish_steps: int,
) -> Tuple[InferenceAbstractionArtifact, int, Dict[str, Any]]:
    """Bounded closed-loop logit-contrast calibration (default: 1 bounce to avoid small-N overfit)."""
    if tokenize_fn is None:
        tokenize_fn = lambda s: s.split() if isinstance(s, str) else list(s)

    target_seqs = [list(tokenize_fn(s)) for s in target_samples]
    if ping_pong == "auto":
        n_rounds = 1 if len(cal_prompts) < 30 else 2
    else:
        n_rounds = int(ping_pong)
        if n_rounds < 0:
            raise ValueError(f"ping_pong must be 'auto' or int >= 0, got {n_rounds}")

    mem_slots = prior.memory_slots if (prior and prior.memory_slots is not None) else 8
    mem_decay = prior.memory_decay if (prior and prior.memory_decay is not None) else "decay_on_use"

    if n_rounds == 0:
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

        total_toks = sum(len(s) for s in draft_seqs)
        oov_toks = sum(1 for s in draft_seqs for t in s if t not in target_vocab)
        oov_rate = oov_toks / max(total_toks, 1)

        tok_min, motif_min, motif_max = extract_inference_contrast(target_seqs, all_draft_seqs, prior=prior)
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


class LogitContrastSteerer:
    """Bounded ping-pong MIN/MAX token & n-gram logit steerer for frozen generators."""

    def __init__(
        self,
        *,
        prior: Optional[Any] = None,
        ping_pong: Union[str, int] = "auto",
        polish_steps: int = 0,
        tokenize_fn: Optional[Callable[[Any], Sequence[Any]]] = None,
    ) -> None:
        self.prior = StructurePrior.from_spec(prior)
        self.ping_pong = ping_pong
        self.polish_steps = int(polish_steps)
        self.tokenize_fn = tokenize_fn
        self.artifact_: Optional[InferenceAbstractionArtifact] = None

    def fit(
        self,
        target_samples: Sequence[Any],
        draft_generator: Callable[[Sequence[Any], Optional[InferenceAbstractionArtifact]], Sequence[Any]],
        cal_prompts: Sequence[Any],
    ) -> AbstractionReport:
        t0 = time.perf_counter()
        artifact, rounds_exec, metrics = run_logit_contrast_calibration(
            target_samples=target_samples,
            draft_generator=draft_generator,
            cal_prompts=cal_prompts,
            tokenize_fn=self.tokenize_fn,
            prior=self.prior,
            ping_pong=self.ping_pong,
            polish_steps=self.polish_steps,
        )
        self.artifact_ = artifact
        rules = artifact.to_san_rules()
        return AbstractionReport(
            method="LogitContrastSteerer",
            mode="inference_logit_steering",
            model=artifact,
            metrics=metrics,
            cost=CostReport(wall_seconds=time.perf_counter() - t0, n_params=len(rules)),
            rules=rules,
            provenance=Provenance(
                origin="san.itsa.LogitContrastSteerer",
                op="calibrate",
                extra={"rounds_executed": rounds_exec},
            ),
            backend_result=artifact,
        )

    def score_token_bias(self, token: Any, left_context: Sequence[Any] = ()) -> float:
        if self.artifact_ is None:
            raise RuntimeError("LogitContrastSteerer has not been calibrated yet; call fit() first.")
        return float(self.artifact_.score_token_bias(token, left_context=left_context))


__all__ = [
    "InferenceAbstractionArtifact",
    "LogitContrastSteerer",
    "extract_inference_contrast",
    "run_logit_contrast_calibration",
]
