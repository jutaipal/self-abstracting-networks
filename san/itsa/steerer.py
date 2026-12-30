"""Frozen-Generator Logit Contrast Steerer (`san.itsa.steerer`).

Cleanly separates lightweight runtime token / n-gram logit-bias calibration for frozen LLMs
and block-diffusion models (legacy `run_self_abstractor(mode='inference')`) from full
online causal `DynamicReversibleITSA`.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence, Union

from san.core.priors import StructurePrior
from san.core.types import AbstractionReport, CostReport, Provenance, Rule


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
        self.artifact_: Any = None

    def fit(
        self,
        target_samples: Sequence[Any],
        draft_generator: Callable[[Sequence[Any], Any], Sequence[Any]],
        cal_prompts: Sequence[Any],
    ) -> AbstractionReport:
        from self_abstractor_api import _run_inference_mode

        t0 = time.perf_counter()
        artifact, rounds_exec, metrics = _run_inference_mode(
            target_samples=target_samples,
            draft_generator=draft_generator,
            cal_prompts=cal_prompts,
            tokenize_fn=self.tokenize_fn,
            prior=self.prior,
            ping_pong=self.ping_pong,
            polish_steps=self.polish_steps,
        )
        self.artifact_ = artifact
        rules = [Rule.from_legacy_rule(r) for r in artifact.to_rules()]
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


__all__ = ["LogitContrastSteerer"]
