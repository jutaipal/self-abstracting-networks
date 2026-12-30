"""Generative Adversarial Self-Abstractor (`san.asa.generative`).

Consolidates the generative abstraction engines from `adversarial_self_extraction` (ASE)
and `adversarial_self_abstractor.feature_keeper` under one unified ASA interface:
  - `GenerativeASA`: domain-adapter adversarial real-vs-generated whitening with
    Two-Part MDL, Phase-6 `kraft_meff`, `replace_swap`, `EnsembleDiscriminator`,
    Law-2 zero-val-peeking warps, optional Phase-6 `CrystalFluidHybridModel`, and
    optional external `san.core.FeatureProposer` injection without rewriting engine internals.
  - `FeatureKeeperASA`: adapter-free evolving-null `MaxEntFeatureKeeper` (binary `{0,1}^d`)
    and `CausalFeatureKeeper` (1D discrete sequences).
"""
from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from adversarial_self_extraction.core.engine import ASEConfig, ASEResult, AdversarialSelfExtractor
from adversarial_self_extraction.core.interfaces import DomainAdapter, GenerativeModel
from adversarial_self_extraction.core.interfaces import Rule as LegacyRule

from san.core.priors import StructurePrior
from san.core.protocols import FeatureProposer
from san.core.types import (
    AbstractionReport,
    CostReport,
    DescriptionLength,
    Provenance,
    ResidualPacket,
    RevisionHistory,
    RevisionRecord,
    Rule,
)


class _ProposerAugmentedAdapter(DomainAdapter):
    """Non-invasive wrapper that merges proposals from external `san.core.FeatureProposer`s
    into a `DomainAdapter` without modifying `AdversarialSelfExtractor` internals."""

    def __init__(self, base: DomainAdapter, proposers: Sequence[FeatureProposer]):
        self._base = base
        self._proposers = list(proposers)
        self.name = base.name
        self.tensor_ndim = base.tensor_ndim

    def to_tensor(self, samples: Sequence[Any]) -> np.ndarray:
        return self._base.to_tensor(samples)

    def summary_features(self, samples: Sequence[Any]) -> np.ndarray:
        return self._base.summary_features(samples)

    def initial_model(self, train_samples: Sequence[Any], rng: np.random.Generator) -> GenerativeModel:
        return self._base.initial_model(train_samples, rng)

    def fit_model(
        self,
        rules: Sequence[LegacyRule],
        train_samples: Sequence[Any],
        rng: np.random.Generator,
        base_model: Optional[GenerativeModel] = None,
    ) -> GenerativeModel:
        return self._base.fit_model(rules, train_samples, rng=rng, base_model=base_model)

    def evaluate_rule(self, rule: LegacyRule, samples: Sequence[Any]) -> np.ndarray:
        return self._base.evaluate_rule(rule, samples)

    def propose_emerge_candidates(
        self,
        real_samples: Sequence[Any],
        gen_samples: Sequence[Any],
        w_pos: np.ndarray,
        w_neg: np.ndarray,
        site_attr_pos: np.ndarray,
        site_attr_neg: np.ndarray,
        current_rules: Sequence[LegacyRule],
        cycle: int,
        rng: np.random.Generator,
    ) -> List[LegacyRule]:
        cands = list(
            self._base.propose_emerge_candidates(
                real_samples, gen_samples, w_pos, w_neg,
                site_attr_pos, site_attr_neg, current_rules, cycle, rng,
            )
        )
        seen = {r.rule_id for r in cands} | {r.rule_id for r in current_rules}
        san_cur = [Rule.from_legacy_rule(r) for r in current_rules]
        pkt = ResidualPacket(
            kind="generative",
            sample_weights=w_pos,
            neg_weights=w_neg,
            site_attr_pos=site_attr_pos,
            site_attr_neg=site_attr_neg,
            metadata={"cycle": cycle},
        )
        for prop in self._proposers:
            for cp in prop.propose(
                {"real_samples": real_samples, "gen_samples": gen_samples},
                residuals=pkt,
                current_rules=san_cur,
            ):
                for sr in cp.add_rules:
                    if sr.rule_id in seen:
                        continue
                    dl = sr.description_length
                    cands.append(
                        LegacyRule(
                            rule_id=sr.rule_id,
                            kind=sr.kind,
                            description=sr.description,
                            spec=dict(sr.spec),
                            polarity=int(sr.polarity),
                            code_bits=float(dl.struct_bits) if (dl and dl.struct_bits is not None) else 8.0,
                            weight=float(sr.weight) if sr.weight is not None else 0.0,
                            param_bits=float(dl.param_bits) if (dl and dl.param_bits is not None) else 6.0,
                            parent_ids=tuple(sr.provenance.parent_ids),
                            birth_cycle=int(cycle),
                            lifecycle_op=str(cp.op or sr.provenance.op),
                        )
                    )
                    seen.add(sr.rule_id)
        return cands

    def propose_fragment_candidates(self, rule, real_samples, gen_samples, log_odds_real, log_odds_gen, cycle, rng):
        return self._base.propose_fragment_candidates(
            rule, real_samples, gen_samples, log_odds_real, log_odds_gen, cycle, rng
        )

    def propose_merge_candidates(self, current_rules, cycle):
        return self._base.propose_merge_candidates(current_rules, cycle)

    def sample_distance(self, a: Any, b: Any) -> float:
        return self._base.sample_distance(a, b)

    def sample_hash(self, x: Any) -> str:
        return self._base.sample_hash(x)

    def make_defective_generator(self, train_samples: Sequence[Any], rng: np.random.Generator) -> GenerativeModel:
        return self._base.make_defective_generator(train_samples, rng)

    def evaluate_ground_truth(self, model: GenerativeModel, test_samples: Sequence[Any]) -> Dict[str, Any]:
        return self._base.evaluate_ground_truth(model, test_samples)


class GenerativeASA:
    """Consolidated Generative Adversarial Self-Abstractor (formerly ASE).

    Implements `Learner`, `Generator`, `HasRules`, `HasDescriptionLength`, and `Reversible`
    once fitted. Preserves bit-for-bit behavior of `AdversarialSelfExtractor` under defaults.
    """

    def __init__(
        self,
        adapter: DomainAdapter,
        config: Optional[ASEConfig] = None,
        *,
        prior: Optional[Any] = None,
        proposers: Sequence[FeatureProposer] = (),
        fit_crystal_fluid_hybrid: bool = False,
        seed: int = 42,
        verbose: bool = False,
    ) -> None:
        self.base_adapter = adapter
        self.proposers = list(proposers)
        self.adapter: DomainAdapter = (
            _ProposerAugmentedAdapter(adapter, self.proposers) if self.proposers else adapter
        )
        self.config = copy.deepcopy(config) if config is not None else ASEConfig(seed=seed, verbose=verbose)
        if prior is not None:
            self.config.prior = StructurePrior.from_spec(prior)
        self.fit_crystal_fluid_hybrid = bool(fit_crystal_fluid_hybrid)

        self.model_: Optional[GenerativeModel] = None
        self.ase_result_: Optional[ASEResult] = None
        self.hybrid_info_: Optional[Dict[str, Any]] = None
        self.revision_history_: RevisionHistory = RevisionHistory()

    def fit(
        self,
        train_samples: Sequence[Any],
        val_samples: Sequence[Any],
        *,
        initial_model: Optional[GenerativeModel] = None,
    ) -> AbstractionReport:
        t0 = time.perf_counter()
        ase_res = AdversarialSelfExtractor(self.adapter, self.config).run(
            train_samples, val_samples, initial_model=initial_model
        )
        model: GenerativeModel = ase_res.final_model
        hybrid_info = None
        if self.fit_crystal_fluid_hybrid:
            from adversarial_self_extraction.core.fluid_hybrid import fit_1bit_crystal_fluid_hybrid
            from adversarial_self_extraction.core.rule_ebm import CausalRuleGenerativeModel

            if isinstance(model, CausalRuleGenerativeModel):
                model, hybrid_info = fit_1bit_crystal_fluid_hybrid(model, train_samples, val_samples)

        self.ase_result_ = ase_res
        self.model_ = model
        self.hybrid_info_ = hybrid_info

        rev_hist = RevisionHistory()
        for rec in ase_res.history:
            for op in rec.accepted_ops:
                rev_hist.append(
                    RevisionRecord(
                        step=int(rec.cycle),
                        op=str(op.get("op", "edit")),
                        accepted=True,
                        added_ids=(str(op["rule_id"]),) if "rule_id" in op else (),
                        removed_ids=(str(op["removed_rule_id"]),) if "removed_rule_id" in op else (),
                        delta_mdl_bits=(
                            float(op["delta_mdl_bits"]) if "delta_mdl_bits" in op else None
                        ),
                        gate_name=self.config.gate_mode,
                        reason=str(op.get("description", "")),
                    )
                )
        self.revision_history_ = rev_hist

        val_nll = float(np.sum(model.log_prob_bits(val_samples)))
        dl = DescriptionLength(
            struct_bits=float(model.model_bits()),
            data_nll_bits=val_nll,
            notes=f"gate_mode={self.config.gate_mode}",
        )
        rules = [Rule.from_legacy_rule(r) for r in model.get_rules()]
        last = ase_res.history[-1] if ase_res.history else None
        metrics: Dict[str, Any] = {
            "stop_reason": ase_res.stop_reason,
            "val_nll_bits_per_sample": float(val_nll / max(1, len(val_samples))),
            "val_mdl_bits": float(dl.total_mdl_bits or 0.0),
            "final_disc_val_auc": last.disc_val_auc if last else None,
            "lifecycle_counts": dict(ase_res.lifecycle_counts),
        }
        if hybrid_info is not None:
            metrics["crystal_fluid_hybrid"] = hybrid_info

        return AbstractionReport(
            method="GenerativeASA",
            mode="generative",
            model=self,
            metrics=metrics,
            cost=CostReport(
                wall_seconds=time.perf_counter() - t0,
                n_discriminator_calls=len(ase_res.history),
                n_params=len(rules),
            ),
            description_length=dl,
            rules=rules,
            revision_history=rev_hist,
            provenance=Provenance(
                origin="san.asa.GenerativeASA",
                op="fit",
                extra={"adapter": self.base_adapter.name},
            ),
            backend_result=ase_res,
        )

    def _require_model(self) -> GenerativeModel:
        if self.model_ is None:
            raise RuntimeError("GenerativeASA has not been fitted yet; call fit() first.")
        return self.model_

    def sample(self, n: int, rng: np.random.Generator) -> List[Any]:
        return self._require_model().sample(n, rng)

    def log_prob_bits(self, samples: Sequence[Any]) -> np.ndarray:
        return self._require_model().log_prob_bits(samples)

    def get_rules(self) -> List[Rule]:
        return [Rule.from_legacy_rule(r) for r in self._require_model().get_rules()]

    def description_length(self, data: Any = None) -> DescriptionLength:
        m = self._require_model()
        nll = float(np.sum(m.log_prob_bits(data))) if data is not None else None
        return DescriptionLength(struct_bits=float(m.model_bits()), data_nll_bits=nll)

    def checkpoint(self) -> Any:
        return (
            copy.deepcopy(self.model_),
            copy.deepcopy(self.ase_result_),
            copy.deepcopy(self.hybrid_info_),
            list(self.revision_history_.records),
        )

    def rollback(self, snapshot: Any) -> None:
        m, res, hyb, hist = snapshot
        self.model_ = copy.deepcopy(m)
        self.ase_result_ = copy.deepcopy(res)
        self.hybrid_info_ = copy.deepcopy(hyb)
        self.revision_history_ = RevisionHistory(records=list(hist))


class FeatureKeeperASA:
    """Adapter-free evolving-null Generative ASA (`MaxEntFeatureKeeper` / `CausalFeatureKeeper`)."""

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        prior: Optional[Any] = None,
        ping_pong: Any = "auto",
        rebuild_samples: int = 0,
        hypersphere_denoise: bool = False,
        seed: int = 42,
    ) -> None:
        self.alpha = float(alpha)
        self.prior = StructurePrior.from_spec(prior)
        self.ping_pong = ping_pong
        self.rebuild_samples = int(rebuild_samples)
        self.hypersphere_denoise = bool(hypersphere_denoise)
        self.seed = int(seed)
        self.engine_: Any = None
        self.rules_: List[Rule] = []

    def fit(
        self,
        train_samples: Sequence[Any],
        val_samples: Optional[Sequence[Any]] = None,
    ) -> AbstractionReport:
        from self_abstractor_api import _run_generative_feature_keeper

        t0 = time.perf_counter()
        leg_rules, metrics, backend, n_layers = _run_generative_feature_keeper(
            train_samples=train_samples,
            val_samples=val_samples,
            prior=self.prior,
            ping_pong=self.ping_pong,
            feature_keeper_alpha=self.alpha,
            rebuild_samples=self.rebuild_samples,
            hypersphere_denoise=self.hypersphere_denoise,
            seed=self.seed,
        )
        self.engine_ = backend["engine"]
        self.rules_ = [Rule.from_legacy_rule(r) for r in leg_rules]
        return AbstractionReport(
            method="FeatureKeeperASA",
            mode="generative",
            model=self,
            metrics=metrics,
            cost=CostReport(wall_seconds=time.perf_counter() - t0, n_params=len(self.rules_)),
            rules=list(self.rules_),
            provenance=Provenance(origin="san.asa.FeatureKeeperASA", op="fit", extra={"n_layers": n_layers}),
            backend_result=backend,
        )

    def get_rules(self) -> List[Rule]:
        return list(self.rules_)


__all__ = ["ASEConfig", "ASEResult", "FeatureKeeperASA", "GenerativeASA"]
