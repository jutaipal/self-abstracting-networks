"""Domain-agnostic interfaces for Adversarial Self-Extraction (ASE).

All domain-specific representations (synthetic worlds, Omniglot drawing programs,
Mozart/Haydn musical structures) implement `DomainAdapter` and `Rule`, keeping the
core abstraction engine completely domain-agnostic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class Rule:
    """An explicit, reusable, interpretable generative rule/mechanism.

    Attributes:
        rule_id: Unique canonical identifier (used for deduplication & tracking).
        kind: Structural family (e.g., 'local_motif', 'transition', 'pair_coupling',
              'global_invariant', 'exception', 'stroke_primitive', 'junction',
              'harmonic_phrase', etc.).
        description: Human-readable symbolic rule statement.
        spec: Domain-specific serializable rule specification (tuples/dicts/ints).
        polarity: +1 for overrepresented/attracting rule, -1 for underrepresented/
                  forbidden/repelling rule, 0 for undetermined (signed by fit).
        code_bits: Explicit prefix-free structural description length L_struct(r) in bits.
        weight: Learned natural-frequency parameter theta_r (0.0 before fitting).
        param_bits: Explicit parameter encoding cost L_param(theta_r) in bits.
        parent_ids: Lineage tracking for emerge/fragment/merge/specialise events.
        birth_cycle: ASE cycle in which this rule was introduced.
        lifecycle_op: How this rule was created ('init', 'emerge', 'fragment',
                      'specialise', 'merge', 'autoseed').
    """
    rule_id: str
    kind: str
    description: str
    spec: Dict[str, Any]
    polarity: int = 0
    code_bits: float = 8.0
    weight: float = 0.0
    param_bits: float = 6.0
    parent_ids: Tuple[str, ...] = ()
    birth_cycle: int = 0
    lifecycle_op: str = "emerge"

    def total_bits(self) -> float:
        return float(self.code_bits + self.param_bits)

    def clone(self, **overrides: Any) -> "Rule":
        data = dict(
            rule_id=self.rule_id,
            kind=self.kind,
            description=self.description,
            spec=dict(self.spec),
            polarity=self.polarity,
            code_bits=self.code_bits,
            weight=self.weight,
            param_bits=self.param_bits,
            parent_ids=tuple(self.parent_ids),
            birth_cycle=self.birth_cycle,
            lifecycle_op=self.lifecycle_op,
        )
        data.update(overrides)
        return Rule(**data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "kind": self.kind,
            "description": self.description,
            "spec": self.spec,
            "polarity": int(self.polarity),
            "code_bits": float(self.code_bits),
            "weight": float(self.weight),
            "param_bits": float(self.param_bits),
            "total_bits": float(self.total_bits()),
            "parent_ids": list(self.parent_ids),
            "birth_cycle": int(self.birth_cycle),
            "lifecycle_op": self.lifecycle_op,
        }


@dataclass
class CandidateProposal:
    """A candidate structural edit to the generative model."""
    op: str  # 'emerge', 'fragment', 'specialise', 'merge', 'disappear', 'pair_emerge'
    add_rules: List[Rule] = field(default_factory=list)
    remove_rule_ids: List[str] = field(default_factory=list)
    score: float = 0.0
    rao_bits: float = 0.0
    disc_cov: float = 0.0
    reason: str = ""


class GenerativeModel(ABC):
    """Abstract interpretable generative model supporting sampling, NLL, and MDL."""

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator) -> List[Any]:
        """Generate n independent synthetic observations (zero training-data copying)."""

    @abstractmethod
    def log_prob_bits(self, samples: Sequence[Any]) -> np.ndarray:
        """Return per-sample negative log2-probability -log2 P_M(x) in bits (shape (N,))."""

    @abstractmethod
    def model_bits(self) -> float:
        """Return explicit prefix-free model description length L(M) in bits."""

    @abstractmethod
    def get_rules(self) -> List[Rule]:
        """Return active interpretable rules in this model."""

    def mean_nll_bits(self, samples: Sequence[Any]) -> float:
        return float(np.mean(self.log_prob_bits(samples)))

    def total_mdl_bits(self, samples: Sequence[Any]) -> float:
        """Two-part MDL: L(M) + sum_{x in D} -log2 P_M(x)."""
        nll = self.log_prob_bits(samples)
        return float(self.model_bits() + float(np.sum(nll)))

    def describe(self) -> Dict[str, Any]:
        rules = self.get_rules()
        return {
            "n_rules": len(rules),
            "model_bits": float(self.model_bits()),
            "rules": [r.to_dict() for r in rules],
        }


class DomainAdapter(ABC):
    """Thin domain representation bridge keeping domain details separate from core ASE."""

    name: str = "abstract_domain"
    tensor_ndim: int = 2  # 2 => (C, L) 1D sequence; 3 => (C, H, W) 2D grid/image

    @abstractmethod
    def to_tensor(self, samples: Sequence[Any]) -> np.ndarray:
        """Convert domain samples into float32 tensor: (N, C, L) or (N, C, H, W)."""

    @abstractmethod
    def summary_features(self, samples: Sequence[Any]) -> np.ndarray:
        """Compact domain-native feature matrix (N, F) for independent tabular critics."""

    @abstractmethod
    def initial_model(
        self,
        train_samples: Sequence[Any],
        rng: np.random.Generator,
    ) -> GenerativeModel:
        """Construct the minimal base/null interpretable model M_0 (empty rule set)."""

    @abstractmethod
    def fit_model(
        self,
        rules: Sequence[Rule],
        train_samples: Sequence[Any],
        rng: np.random.Generator,
        base_model: Optional[GenerativeModel] = None,
    ) -> GenerativeModel:
        """Fit rule weights strictly at natural frequencies on train_samples."""

    @abstractmethod
    def evaluate_rule(self, rule: Rule, samples: Sequence[Any]) -> np.ndarray:
        """Evaluate rule feature count/activation phi_r(x) on samples, shape (N,)."""

    @abstractmethod
    def propose_emerge_candidates(
        self,
        real_samples: Sequence[Any],
        gen_samples: Sequence[Any],
        w_pos: np.ndarray,
        w_neg: np.ndarray,
        site_attr_pos: np.ndarray,
        site_attr_neg: np.ndarray,
        current_rules: Sequence[Rule],
        cycle: int,
        rng: np.random.Generator,
    ) -> List[Rule]:
        """Mine positive (overrepresented) & negative (underrepresented) candidate rules
        guided by discriminator residual weights and localized per-site attributions."""

    def propose_fragment_candidates(
        self,
        rule: Rule,
        real_samples: Sequence[Any],
        gen_samples: Sequence[Any],
        log_odds_real: np.ndarray,
        log_odds_gen: np.ndarray,
        cycle: int,
        rng: np.random.Generator,
    ) -> List[CandidateProposal]:
        """Optional domain-assisted specialization/fragmentation of an existing rule
        whose instances show bimodal discriminator residuals."""
        return []

    def propose_merge_candidates(
        self,
        current_rules: Sequence[Rule],
        cycle: int,
    ) -> List[CandidateProposal]:
        """Optional domain-assisted merging/generalization of structurally similar rules
        with compatible learned weights."""
        return []

    @abstractmethod
    def sample_distance(self, a: Any, b: Any) -> float:
        """Domain-native distance in [0, 1] (or >= 0) for diversity & memorization audits."""

    def sample_hash(self, x: Any) -> str:
        """Canonical string key for exact memorization / originality checking."""
        return repr(x)

    def make_defective_generator(
        self,
        train_samples: Sequence[Any],
        rng: np.random.Generator,
    ) -> GenerativeModel:
        """Deliberately defective generator used to calibrate discriminator power."""
        return self.initial_model(train_samples, rng)

    def evaluate_ground_truth(
        self,
        model: GenerativeModel,
        test_samples: Sequence[Any],
    ) -> Dict[str, Any]:
        """Hidden oracle evaluation (never called during discovery or model selection)."""
        return {}
