"""Soft Structural Priors & Automatic Fallback Controller for Self-Abstraction.

Design contract (STRICT INVARIANT):
  1. When `prior is None` (or `StructurePrior()` with all fields unset), every resolver
     and ranker is a strict NO-OP — preserving bit-for-bit identical default behavior.
  2. When a user or agent provides a `StructurePrior`, it acts as a *soft* guide:
     - Tightens/orders budgets & proposal priority to speed up discovery when the prior matches.
     - NEVER bypasses the held-out Two-Part MDL gate (a bad prior cannot force bad rules in).
     - Automatically relaxes (`prior_strength *= 0.5 -> 0.0`) on stall when `prior_mode == "soft"`,
       self-healing back to the unconstrained default ladder.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from san.core.types import CandidateProposal, Rule


_COMPLEXITY_PRESETS: Dict[str, float] = {
    "low": 0.03,      # rule-governed / formal / low-entropy (tight compression, fast stop)
    "medium": 0.12,   # structured creative / regulatory / multi-scale
    "high": 0.30,     # high-entropy / noisy / small-N online calibration
}


@dataclass
class StructurePrior:
    """Optional, domain-agnostic structural expectation for speeding up self-abstraction.

    Every field defaults to `None` ("auto"), which preserves exact default behavior.
    Fields may be specified individually or loaded from `PRIOR_PRESETS` / JSON.
    """
    # 1. Expected solution complexity relative to raw data bits: rho = L(M*) / L(D)
    expected_complexity_ratio: Optional[Union[float, str]] = None  # float in (0,1] or "low"|"medium"|"high"

    # 2. Topology, causality & correlation length
    topology: Optional[str] = None          # "1d_seq" | "2d_grid" | "3d_spatiotemporal" | "graph"
    causality_mode: Optional[str] = None    # "causal" | "bidirectional" | "anchored"
    locality_radius: Optional[int] = None   # expected local correlation length R (e.g., 6, 24, 64)

    # 3. Scale hierarchy & coarse-graining
    n_scales: Optional[int] = None
    scale_factors: Optional[Tuple[int, ...]] = None
    segmentation: Optional[str] = None      # "fixed" | "delimiter" | "surprisal_peaks"

    # 4. Symmetries & invariances (pool statistical power across equivalence orbits)
    invariances: Optional[Tuple[str, ...]] = None  # e.g., ("translation", "rc", "entity_renaming", "transposition")

    # 5. Signal polarity & preferred rule families
    polarity_prior: Optional[str] = None    # "max" | "min" | "two_sided"
    preferred_rule_kinds: Optional[Tuple[str, ...]] = None  # soft ranking bonus for matching Rule.kind

    # 6. Periodicity & limited-context working memory
    periodicity: Optional[float] = None     # e.g., 10.5 (DNA), 12.0 (ballad syllables), 4.0 (bars)
    memory_slots: Optional[int] = None      # capacity M of episodic/anchor working memory
    memory_decay: Optional[str] = None      # "persistent" | "decay_on_use" | "adaptive"

    # 7. Statistical learning theory priors (dimensionality, noise floor, epistasis, tail, regime, confounders)
    intrinsic_dimensionality: Optional[int] = None    # expected effective dimension / latent rank d_eff (>= 1)
    noise_level: Optional[float] = None               # expected irreducible noise floor in [0.0, 1.0] (e.g., 1 - R^2_ceil)
    interaction_order: Optional[int] = None           # expected max epistasis/coupling order: 1=additive, 2=pairwise, 3+=higher
    sparsity: Optional[float] = None                  # expected active-mechanism fraction in (0, 1]
    feature_tail_exponent: Optional[float] = None     # power-law mechanism tail exponent alpha > 0 (smaller = heavier rare tail)
    regime_heterogeneity: Optional[str] = None        # "stationary" | "mixture" | "nonstationary"
    confounder_structure: Optional[str] = None        # "none" | "composition" | "dinucleotide" | "length" | "batch"
    measurement_link: Optional[str] = None            # "linear" | "log" | "boltzmann" | "binary"

    # 8. Soft-fallback policy (controls how prior yields to evidence on stall)
    prior_mode: str = "soft"                # "soft" (auto-relax on stall) | "strict" (fixed ablation)
    prior_strength: float = 1.0             # initial soft ranking bonus weight (>= 0)

    def is_empty(self) -> bool:
        """Return True iff no structural hint was set (strict no-op default)."""
        skip = {"prior_mode", "prior_strength"}
        return all(getattr(self, f.name) is None for f in fields(self) if f.name not in skip)

    def validate(self) -> None:
        """Validate ranges and enums of all explicitly set prior fields."""
        if self.expected_complexity_ratio is not None:
            self.complexity_value()
        if self.intrinsic_dimensionality is not None and int(self.intrinsic_dimensionality) < 1:
            raise ValueError(f"intrinsic_dimensionality must be >= 1, got {self.intrinsic_dimensionality}")
        if self.noise_level is not None and not (0.0 <= float(self.noise_level) <= 1.0):
            raise ValueError(f"noise_level must be in [0.0, 1.0], got {self.noise_level}")
        if self.interaction_order is not None and int(self.interaction_order) < 1:
            raise ValueError(f"interaction_order must be >= 1, got {self.interaction_order}")
        if self.sparsity is not None and not (0.0 < float(self.sparsity) <= 1.0):
            raise ValueError(f"sparsity must be in (0.0, 1.0], got {self.sparsity}")
        if self.feature_tail_exponent is not None and float(self.feature_tail_exponent) <= 0.0:
            raise ValueError(f"feature_tail_exponent must be > 0, got {self.feature_tail_exponent}")
        if self.regime_heterogeneity is not None and self.regime_heterogeneity not in ("stationary", "mixture", "nonstationary"):
            raise ValueError(f"Unknown regime_heterogeneity={self.regime_heterogeneity!r}")
        if self.confounder_structure is not None and self.confounder_structure not in ("none", "composition", "dinucleotide", "length", "batch"):
            raise ValueError(f"Unknown confounder_structure={self.confounder_structure!r}")
        if self.measurement_link is not None and self.measurement_link not in ("linear", "log", "boltzmann", "binary"):
            raise ValueError(f"Unknown measurement_link={self.measurement_link!r}")

    def audit_wiring(self, mode: str) -> Dict[str, List[str]]:
        """Explicitly report which set prior fields are actively wired vs. declared-for-future in `mode`."""
        eff_mode = "discriminative" if mode == "predictive" else ("hybrid" if mode == "joint" else mode)
        skip = {"prior_mode", "prior_strength"}
        set_fields = [f.name for f in fields(self) if f.name not in skip and getattr(self, f.name) is not None]
        wired, unwired = [], []
        for fn in set_fields:
            st = PRIOR_FIELD_STATUS.get(fn, {})
            if st.get(eff_mode, "declared_for_future") == "wired":
                wired.append(fn)
            else:
                unwired.append(fn)
        return {"wired": wired, "unwired": unwired}

    def complexity_value(self) -> Optional[float]:
        """Resolve numeric expected complexity ratio rho in (0, 1], or None if unset."""
        v = self.expected_complexity_ratio
        if v is None or v == "auto":
            return None
        if isinstance(v, str):
            key = v.strip().lower()
            if key not in _COMPLEXITY_PRESETS:
                raise ValueError(f"Unknown expected_complexity_ratio={v!r}; use float or one of {list(_COMPLEXITY_PRESETS)}")
            return _COMPLEXITY_PRESETS[key]
        fv = float(v)
        if not (0.0 < fv <= 1.0):
            raise ValueError(f"expected_complexity_ratio must be in (0, 1], got {fv}")
        return fv

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StructurePrior":
        valid = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - valid
        if unknown:
            raise ValueError(f"Unknown StructurePrior field(s): {sorted(unknown)}")
        clean = dict(data)
        for tk in ("scale_factors", "invariances", "preferred_rule_kinds"):
            if clean.get(tk) is not None and isinstance(clean[tk], list):
                clean[tk] = tuple(clean[tk])
        return cls(**clean)

    @classmethod
    def from_spec(cls, spec: Optional[Union["StructurePrior", str, Path, Dict[str, Any]]]) -> Optional["StructurePrior"]:
        """Parse None, a StructurePrior, a preset name, a JSON file path, or a dict."""
        if spec is None:
            return None
        if isinstance(spec, cls):
            if not spec.is_empty():
                spec.validate()
            return None if spec.is_empty() else copy.deepcopy(spec)
        if isinstance(spec, dict):
            p = cls.from_dict(spec)
            if not p.is_empty():
                p.validate()
            return None if p.is_empty() else p
        if isinstance(spec, (str, Path)):
            s = str(spec).strip()
            if not s or s.lower() in ("none", "default", "auto", "blind_default"):
                return None
            if s in PRIOR_PRESETS:
                p = copy.deepcopy(PRIOR_PRESETS[s])
                return None if p.is_empty() else p
            path = Path(s)
            if path.is_file():
                return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
            # Allow inline JSON string
            if s.startswith("{"):
                return cls.from_dict(json.loads(s))
            raise ValueError(
                f"Unknown prior spec {s!r}. Pass None, a preset name ({sorted(PRIOR_PRESETS)}), "
                f"a JSON file path, or a StructurePrior/dict."
            )
        raise TypeError(f"Unsupported prior spec type: {type(spec).__name__}")


# Explicit wiring transparency registry: documents exactly which StructurePrior fields actively
# shape each mode today vs. are declared early from theory (`declared_for_future`).
PRIOR_FIELD_STATUS: Dict[str, Dict[str, str]] = {
    "expected_complexity_ratio": {"generative": "wired", "combined": "wired", "discriminative": "wired", "hybrid": "wired", "inference": "wired"},
    "topology":                  {"generative": "declared_for_future", "combined": "declared_for_future", "discriminative": "declared_for_future", "hybrid": "declared_for_future", "inference": "declared_for_future"},
    "causality_mode":            {"generative": "declared_for_future", "combined": "declared_for_future", "discriminative": "declared_for_future", "hybrid": "declared_for_future", "inference": "wired"},
    "locality_radius":           {"generative": "wired", "combined": "wired", "discriminative": "wired", "hybrid": "wired", "inference": "wired"},
    "n_scales":                  {"generative": "declared_for_future", "combined": "declared_for_future", "discriminative": "declared_for_future", "hybrid": "declared_for_future", "inference": "declared_for_future"},
    "scale_factors":             {"generative": "declared_for_future", "combined": "declared_for_future", "discriminative": "declared_for_future", "hybrid": "declared_for_future", "inference": "declared_for_future"},
    "segmentation":              {"generative": "declared_for_future", "combined": "declared_for_future", "discriminative": "declared_for_future", "hybrid": "declared_for_future", "inference": "declared_for_future"},
    "invariances":               {"generative": "declared_for_future", "combined": "declared_for_future", "discriminative": "wired", "hybrid": "wired", "inference": "declared_for_future"},
    "polarity_prior":            {"generative": "wired", "combined": "wired", "discriminative": "declared_for_future", "hybrid": "wired", "inference": "wired"},
    "preferred_rule_kinds":      {"generative": "wired", "combined": "wired", "discriminative": "declared_for_future", "hybrid": "wired", "inference": "declared_for_future"},
    "periodicity":               {"generative": "wired", "combined": "wired", "discriminative": "wired", "hybrid": "wired", "inference": "declared_for_future"},
    "memory_slots":              {"generative": "declared_for_future", "combined": "declared_for_future", "discriminative": "declared_for_future", "hybrid": "declared_for_future", "inference": "wired"},
    "memory_decay":              {"generative": "declared_for_future", "combined": "declared_for_future", "discriminative": "declared_for_future", "hybrid": "declared_for_future", "inference": "wired"},
    # Statistical learning theory priors:
    "intrinsic_dimensionality":  {"generative": "wired", "combined": "wired", "discriminative": "wired", "hybrid": "wired", "inference": "declared_for_future"},
    "noise_level":               {"generative": "wired", "combined": "wired", "discriminative": "wired", "hybrid": "wired", "inference": "wired"},
    "interaction_order":         {"generative": "wired", "combined": "wired", "discriminative": "wired", "hybrid": "wired", "inference": "wired"},
    "sparsity":                  {"generative": "wired", "combined": "wired", "discriminative": "wired", "hybrid": "wired", "inference": "declared_for_future"},
    "feature_tail_exponent":     {"generative": "wired", "combined": "wired", "discriminative": "declared_for_future", "hybrid": "wired", "inference": "declared_for_future"},
    "regime_heterogeneity":      {"generative": "wired", "combined": "wired", "discriminative": "declared_for_future", "hybrid": "wired", "inference": "declared_for_future"},
    "confounder_structure":      {"generative": "wired", "combined": "wired", "discriminative": "wired", "hybrid": "wired", "inference": "declared_for_future"},
    "measurement_link":          {"generative": "declared_for_future", "combined": "declared_for_future", "discriminative": "wired", "hybrid": "wired", "inference": "declared_for_future"},
}


# Ready-to-use domain presets (all opt-in; default remains `None` / blind_default)
PRIOR_PRESETS: Dict[str, StructurePrior] = {
    "blind_default": StructurePrior(),
    "rule_governed_1d": StructurePrior(
        expected_complexity_ratio="low",
        topology="1d_seq",
        causality_mode="causal",
        locality_radius=6,
        n_scales=2,
        invariances=("translation",),
        polarity_prior="two_sided",
    ),
    "literary_prose": StructurePrior(
        expected_complexity_ratio="medium",
        topology="1d_seq",
        causality_mode="bidirectional",
        locality_radius=48,
        n_scales=3,
        scale_factors=(1, 4, 16),
        segmentation="delimiter",
        invariances=("translation", "entity_renaming"),
        polarity_prior="two_sided",
        memory_slots=8,
        memory_decay="decay_on_use",
    ),
    "metered_verse": StructurePrior(
        expected_complexity_ratio=0.08,
        topology="1d_seq",
        causality_mode="anchored",
        locality_radius=16,
        n_scales=2,
        invariances=("translation",),
        polarity_prior="two_sided",
        periodicity=12.0,
        memory_slots=6,
        memory_decay="persistent",
    ),
    "genomic_regulatory": StructurePrior(
        expected_complexity_ratio=0.10,
        topology="1d_seq",
        causality_mode="bidirectional",
        locality_radius=16,
        n_scales=2,
        invariances=("translation", "rc"),
        polarity_prior="two_sided",
        periodicity=10.5,
    ),
    "inference_online_cal": StructurePrior(
        expected_complexity_ratio="high",
        topology="1d_seq",
        causality_mode="bidirectional",
        polarity_prior="two_sided",
        memory_slots=8,
        memory_decay="decay_on_use",
        prior_mode="soft",
    ),
}


class PriorController:
    """Tracks active soft-prior strength across cycles and relaxes automatically on stall."""

    def __init__(self, prior: Optional[StructurePrior]):
        self.prior = None if (prior is None or prior.is_empty()) else copy.deepcopy(prior)
        self.active_strength: float = float(self.prior.prior_strength) if self.prior is not None else 0.0
        self.relaxation_events: List[Dict[str, Any]] = []

    @property
    def active(self) -> bool:
        return self.prior is not None and self.active_strength > 1e-6

    def relax_on_stall(self, cycle: int, disc_val_auc: float) -> bool:
        """Decay soft-prior strength when a cycle accepts zero edits despite a strong critic.

        Returns True iff relaxation occurred. Strict priors never relax.
        """
        if not self.active or self.prior is None:
            return False
        if self.prior.prior_mode != "soft":
            return False
        old_s = self.active_strength
        new_s = 0.0 if old_s <= 0.30 else round(old_s * 0.5, 4)
        self.active_strength = new_s
        self.relaxation_events.append({
            "cycle": int(cycle),
            "disc_val_auc": float(disc_val_auc),
            "old_strength": old_s,
            "new_strength": new_s,
            "action": "fallback_to_default" if new_s == 0.0 else "soft_relax",
        })
        return True


def resolve_ase_config(
    base_cfg: Any,
    prior: Optional[StructurePrior],
    n_train: int,
    n_val: int,
    ping_pong: Union[str, int] = "auto",
) -> Any:
    """Return a resolved clone of `ASEConfig` honoring `prior` and `ping_pong`.

    STRICT DEFAULT INVARIANT: when `prior is None` (or empty) and `ping_pong == "auto"`,
    returns `base_cfg` completely unchanged!
    """
    no_prior = (prior is None or prior.is_empty())
    if no_prior and ping_pong == "auto":
        return base_cfg

    cfg = copy.deepcopy(base_cfg)

    # Apply ping_pong bounce count first
    if isinstance(ping_pong, int):
        if ping_pong < 0:
            raise ValueError(f"ping_pong must be 'auto' or an integer >= 0, got {ping_pong}")
        # ping_pong == 0 => single pass (no iterative adversary alternation beyond cycle 1)
        cfg.max_cycles = 1 if ping_pong == 0 else int(ping_pong)
        if ping_pong == 0:
            cfg.enable_escalation = False
            cfg.enable_pair_escape = False
    elif ping_pong != "auto":
        raise ValueError(f"ping_pong must be 'auto' or int >= 0, got {ping_pong!r}")

    if no_prior:
        return cfg

    # Complexity-ratio prior -> budget, MDL margin & compression tuning
    rho = prior.complexity_value()
    if rho is not None:
        if rho <= 0.05:
            # Low complexity / rule-governed: faster stop, tighter MDL margin, strong compression
            if ping_pong == "auto":
                cfg.max_cycles = min(cfg.max_cycles, 5)
            cfg.selection_margin_bits = max(cfg.selection_margin_bits, 1.5)
            cfg.enable_compression = True
        elif rho >= 0.25:
            # High complexity / noisy or small-N: guard against over-extraction!
            if ping_pong == "auto":
                # Kraft/sample-size cap: prevent multi-round overfitting on tiny validation splits
                safe_cycles = 2 if n_val < 40 else min(cfg.max_cycles, 4)
                cfg.max_cycles = safe_cycles
            cfg.max_rules_added_per_cycle = min(cfg.max_rules_added_per_cycle, 2)
            cfg.selection_margin_bits = max(cfg.selection_margin_bits, 1.25 + 0.5 * math.log2(max(2.0, 64.0 / max(n_val, 1))))

    # Polarity prior -> enable two-sided whenever MIN or two_sided requested
    if prior.polarity_prior in ("min", "two_sided"):
        cfg.enable_two_sided = True
    elif prior.polarity_prior == "max" and prior.prior_mode == "strict":
        cfg.enable_two_sided = False

    # Statistical learning theory priors (dimensionality, noise floor, interaction order, sparsity, tail, regime)
    if prior.intrinsic_dimensionality is not None:
        # BIC-inspired scaling: higher latent dimension widens candidate inspection & adjusts MDL margin
        d_eff = int(prior.intrinsic_dimensionality)
        cfg.top_k_emerge_test = max(cfg.top_k_emerge_test, min(16, 4 + d_eff))
        if d_eff <= 3:
            cfg.selection_margin_bits = max(cfg.selection_margin_bits, 1.25)

    if prior.noise_level is not None:
        # Higher irreducible noise floor -> stricter MDL margin & higher critic stop floor to prevent noise memorization!
        nl = float(prior.noise_level)
        if nl >= 0.30:
            cfg.selection_margin_bits = max(cfg.selection_margin_bits, 1.5 + 3.0 * (nl - 0.25))
            cfg.disc_stop_auc_thresh = max(cfg.disc_stop_auc_thresh, min(0.58, 0.525 + 0.08 * nl))
        elif nl <= 0.05:
            # Nearly noiseless deterministic regime -> allow finer resolution
            cfg.selection_margin_bits = min(cfg.selection_margin_bits, 0.75)

    if prior.interaction_order is not None:
        k_int = int(prior.interaction_order)
        if k_int == 1:
            cfg.enable_pair_escape = False
        elif k_int >= 2:
            cfg.enable_pair_escape = True
            cfg.enable_fragment = True

    if prior.sparsity is not None:
        sp = float(prior.sparsity)
        if sp <= 0.15:
            cfg.max_rules_added_per_cycle = min(cfg.max_rules_added_per_cycle, 2)
            cfg.enable_compression = True

    if prior.feature_tail_exponent is not None and float(prior.feature_tail_exponent) <= 2.0:
        # Heavy power-law rare tail -> keep critic escalation & wider candidate inspection active
        cfg.enable_escalation = True
        cfg.top_k_emerge_test = max(cfg.top_k_emerge_test, 10)

    if prior.regime_heterogeneity == "mixture":
        cfg.enable_fragment = True
    elif prior.regime_heterogeneity == "stationary" and prior.prior_mode == "strict":
        cfg.enable_fragment = False

    return cfg


def rank_proposals_with_prior(
    scored_props: List[CandidateProposal],
    prior: Optional[StructurePrior],
    active_strength: float,
) -> List[CandidateProposal]:
    """Softly re-rank scored proposals according to `StructurePrior` without deleting any candidate.

    STRICT INVARIANT: returns the exact original list order when `prior is None` or `active_strength <= 0`.
    """
    if prior is None or prior.is_empty() or active_strength <= 1e-6 or len(scored_props) <= 1:
        return scored_props

    # Scale soft bonus relative to the score spread so it guides tie-breaks/priority without overriding huge Rao evidence
    scores = [float(p.score) for p in scored_props]
    spread = max(max(scores) - min(scores), 1.0)
    unit_bonus = 0.22 * spread * float(active_strength)

    pref_kinds = {k.lower() for k in (prior.preferred_rule_kinds or ())}

    def _prior_bonus(prop: CandidateProposal) -> float:
        if not prop.add_rules:
            return 0.0
        r: Rule = prop.add_rules[0]
        bonus = 0.0
        # Polarity preference
        if prior.polarity_prior == "min" and r.polarity < 0:
            bonus += 1.0 * unit_bonus
        elif prior.polarity_prior == "max" and r.polarity > 0:
            bonus += 1.0 * unit_bonus
        # Preferred rule kinds
        if pref_kinds and r.kind.lower() in pref_kinds:
            bonus += 1.2 * unit_bonus
        # Locality radius preference (soft penalty if rule span greatly exceeds expected locality_radius)
        if prior.locality_radius is not None:
            span = _infer_rule_span(r)
            if span is not None:
                if span <= prior.locality_radius:
                    bonus += 0.4 * unit_bonus
                else:
                    bonus -= 0.4 * unit_bonus
        # Periodicity preference
        if prior.periodicity is not None:
            desc_l = (r.kind + " " + r.description).lower()
            if any(tok in desc_l for tok in ("period", "spectral", "phase", "rhyme", "meter", "lag")):
                bonus += 0.8 * unit_bonus
        return bonus

    return sorted(scored_props, key=lambda p: float(p.score) + _prior_bonus(p), reverse=True)


def _infer_rule_span(r: Rule) -> Optional[int]:
    spec = r.spec or {}
    for key in ("span", "length", "order", "k", "lag", "distance", "radius"):
        if key in spec and isinstance(spec[key], (int, float)):
            return int(abs(spec[key]))
    if "pattern" in spec and isinstance(spec["pattern"], (list, tuple, bytes, str)):
        return len(spec["pattern"])
    return None


def resolve_fqw_kwargs(
    base_kwargs: Dict[str, Any],
    prior: Optional[StructurePrior],
    ping_pong: Union[str, int] = "auto",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Translate `StructurePrior` + `ping_pong` into `(init_kwargs, fit_kwargs)` for `UnifiedFQWSelfAbstractor`.

    Preserves exact defaults when `prior is None` and `ping_pong == "auto"`.
    """
    init_kw = dict(base_kwargs.get("init_kwargs", {}))
    fit_kw = dict(base_kwargs.get("fit_kwargs", {}))

    if isinstance(ping_pong, int):
        if ping_pong < 0:
            raise ValueError(f"ping_pong must be 'auto' or int >= 0, got {ping_pong}")
        fit_kw["n_rounds"] = 1 if ping_pong == 0 else int(ping_pong)
        if ping_pong == 0:
            fit_kw["sleep_every"] = 999  # single Wake pass, no alternating Sleep ping-pong

    if prior is None or prior.is_empty():
        return init_kw, fit_kw

    rho = prior.complexity_value()
    if rho is not None:
        if rho <= 0.05:
            init_kw.setdefault("min_mdl_gain_bits", 4.0)
            if ping_pong == "auto":
                fit_kw.setdefault("n_rounds", 5)
        elif rho >= 0.25:
            init_kw.setdefault("min_mdl_gain_bits", 5.0)
            if ping_pong == "auto":
                fit_kw.setdefault("n_rounds", 3)

    if prior.locality_radius is not None:
        init_kw.setdefault("patch_width", max(3, min(15, int(prior.locality_radius))))
        init_kw.setdefault("max_lag", max(1, min(6, int(prior.locality_radius) // 2)))

    if prior.periodicity is not None:
        init_kw.setdefault("enable_periodic", True)

    if prior.invariances is not None:
        inv = {s.lower() for s in prior.invariances}
        if "rc" in inv or "reverse_complement" in inv:
            # Standard ACGT reverse-complement involution (0<->3, 1<->2)
            init_kw.setdefault("candidate_involution", (3, 2, 1, 0))

    if prior.intrinsic_dimensionality is not None:
        init_kw.setdefault("max_active_pairs", max(1, min(8, int(prior.intrinsic_dimensionality))))

    if prior.noise_level is not None and float(prior.noise_level) >= 0.25:
        init_kw.setdefault("min_mdl_gain_bits", max(3.0, 3.0 + 6.0 * float(prior.noise_level)))

    if prior.interaction_order is not None:
        if int(prior.interaction_order) == 1:
            init_kw.setdefault("epistasis_ratio_thresh", 0.99)
            if "max_active_pairs" not in base_kwargs.get("init_kwargs", {}):
                init_kw["max_active_pairs"] = 0
        elif int(prior.interaction_order) >= 2:
            init_kw.setdefault("epistasis_ratio_thresh", 0.06)

    if prior.sparsity is not None and float(prior.sparsity) <= 0.15:
        fit_kw.setdefault("sleep_every", 1)

    if prior.measurement_link is not None:
        link_map = {"linear": "linear", "log": "linear", "boltzmann": "logistic", "binary": "logistic"}
        if prior.measurement_link in link_map:
            init_kw.setdefault("link", link_map[prior.measurement_link])

    return init_kw, fit_kw


# ==============================================================================
# Search Stage & Warp (Wormhole Barrier-Escape) Controls
# ==============================================================================
VALID_STAGES: Tuple[str, ...] = ("auto", "bootstrap", "mid_search", "polish", "escape")
_STAGE_ALIASES: Dict[str, str] = {"warp": "escape", "early": "bootstrap", "mid": "mid_search", "late": "polish"}
VALID_WARP_TYPES: Tuple[str, ...] = ("jump", "landscape", "both")
_WARP_TYPE_ALIASES: Dict[str, str] = {"tunnel": "jump", "homotopy": "landscape", "all": "both"}
MAX_SAFE_WARP: int = 10
MAX_WARP: int = 11  # Explicit opt-in destructive basin-shattering / max-homotopy tunneling


@dataclass
class SearchSchedule:
    """Resolved search-control parameters derived from `(stage, warp, warp_type)`."""
    stage: str = "auto"
    warp: Union[str, int] = "auto"
    warp_type: str = "jump"           # "jump" | "landscape" | "both"
    is_default: bool = True
    # Type 1: Jump / Tunnel warp (moves through undisturbed landscape)
    pair_pool: int = 4
    cross_polarity_pairs: bool = False
    proactive_pair_search: bool = False
    destructive_shatter: bool = False
    shatter_fraction: float = 0.0
    tunnel_budget_bits: float = 0.0
    force_critic_escalation: bool = False
    # Type 2: Landscape / Homotopy warp (deforms F(M) via lambda*L(M) + q_beta data tilt, then unwarps to natural!)
    enable_landscape_warp: bool = False
    landscape_lambda_mdl: float = 1.0    # < 1.0 flattens compositional MDL barriers during warp phase
    landscape_beta_tilt: float = 0.0     # > 0.0 tilts data measure toward high-residual / rare / epistatic tail
    landscape_recruit_k: int = 0         # max candidate rules recruited in warped landscape before unwarping
    landscape_proactive: bool = False    # run landscape homotopy even before single-step stalls

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_stage(stage: Optional[str]) -> str:
    if stage is None:
        return "auto"
    s = str(stage).strip().lower()
    s = _STAGE_ALIASES.get(s, s)
    if s not in VALID_STAGES:
        raise ValueError(f"Unknown stage={stage!r}; expected one of {VALID_STAGES} (or alias 'warp').")
    return s


def normalize_warp_type(warp_type: Optional[str]) -> str:
    if warp_type is None:
        return "jump"
    wt = str(warp_type).strip().lower()
    wt = _WARP_TYPE_ALIASES.get(wt, wt)
    if wt not in VALID_WARP_TYPES:
        raise ValueError(
            f"Unknown warp_type={warp_type!r}; expected one of {VALID_WARP_TYPES} "
            f"(aliases: 'tunnel'->'jump', 'homotopy'->'landscape')."
        )
    return wt


def normalize_warp(warp: Union[str, int, None]) -> Union[str, int]:
    if warp is None:
        return "auto"
    if isinstance(warp, str):
        w_str = warp.strip().lower()
        if w_str in ("auto", "default", "none"):
            return "auto"
        try:
            w_int = int(w_str)
        except ValueError as exc:
            raise ValueError(f"warp must be 'auto' or an integer in 0..{MAX_WARP}, got {warp!r}") from exc
    elif isinstance(warp, bool):
        raise ValueError(f"warp must be 'auto' or an integer in 0..{MAX_WARP}, got bool {warp!r}")
    elif isinstance(warp, int):
        w_int = warp
    else:
        raise ValueError(f"warp must be 'auto' or an integer in 0..{MAX_WARP}, got {warp!r}")
    if not (0 <= w_int <= MAX_WARP):
        raise ValueError(f"warp must be between 0 and {MAX_WARP} (0..10 monotone, 11 destructive escape), got {w_int}")
    return w_int


def resolve_stage_and_warp(
    base_cfg: Any,
    stage: Optional[str] = "auto",
    warp: Union[str, int, None] = "auto",
    warp_type: Optional[str] = "jump",
) -> Tuple[Any, SearchSchedule]:
    """Resolve `(stage, warp, warp_type)` into a cloned `ASEConfig` and `SearchSchedule`.

    STRICT DEFAULT INVARIANT: when `stage == 'auto'`, `warp == 'auto'`, and `warp_type == 'jump'`,
    returns `(base_cfg, SearchSchedule(is_default=True))` completely untouched!
    """
    st = normalize_stage(stage)
    wp = normalize_warp(warp)
    wt = normalize_warp_type(warp_type)
    if st == "auto" and wp == "auto" and wt == "jump":
        return base_cfg, SearchSchedule(stage="auto", warp="auto", warp_type="jump", is_default=True)

    cfg = copy.deepcopy(base_cfg)

    # Resolve effective integer warp when stage or landscape warp_type is explicit and warp is 'auto'
    # NOTE: 'auto' NEVER triggers destructive warp=11 (caps at <= 10)!
    if wp == "auto":
        eff_warp = {"bootstrap": 0, "mid_search": 4, "polish": 2, "escape": 9, "auto": 5}[st]
    else:
        eff_warp = int(wp)

    # 1. Stage-level lifecycle adjustments
    if st == "bootstrap":
        cfg.start_disc_level = 0
        cfg.disc_epochs = max(6, int(round(cfg.disc_epochs * 0.55)))
        cfg.max_rules_added_per_cycle = max(cfg.max_rules_added_per_cycle, 4)
        cfg.selection_margin_bits = max(cfg.selection_margin_bits, 1.5)
        cfg.enable_fragment = False
        cfg.enable_compression = False
    elif st == "mid_search":
        cfg.enable_two_sided = True
        cfg.enable_fragment = True
        cfg.enable_compression = True
    elif st == "polish":
        cfg.start_disc_level = max(cfg.start_disc_level, max(0, cfg.max_disc_level - 1))
        cfg.max_rules_added_per_cycle = 1
        cfg.selection_margin_bits = max(cfg.selection_margin_bits, 1.5)
        cfg.enable_fragment = True
        cfg.enable_compression = True
    elif st == "escape":
        cfg.enable_two_sided = True
        cfg.enable_escalation = True
        cfg.enable_pair_escape = True
        cfg.keep_version_space = True

    # 2. Warp-level configuration across Type 1 ("jump") and Type 2 ("landscape")!
    sched = SearchSchedule(stage=st, warp=eff_warp, warp_type=wt, is_default=False)
    use_jump = wt in ("jump", "both")
    use_land = wt in ("landscape", "both")

    if eff_warp == 0:
        cfg.enable_pair_escape = False
        sched.pair_pool = 0
        sched.enable_landscape_warp = False
        return cfg, sched

    if use_jump:
        if eff_warp <= 3:
            cfg.enable_pair_escape = True
            sched.pair_pool = 4
        elif eff_warp <= 6:
            cfg.enable_pair_escape = True
            cfg.top_k_emerge_test = max(cfg.top_k_emerge_test, 10)
            sched.pair_pool = 6 if eff_warp <= 5 else 8
            sched.cross_polarity_pairs = True
        elif eff_warp <= 10:
            cfg.enable_pair_escape = True
            cfg.enable_escalation = True
            cfg.keep_version_space = True
            cfg.top_k_emerge_test = max(cfg.top_k_emerge_test, 14)
            cfg.version_space_tol_bits = max(cfg.version_space_tol_bits, 12.0)
            sched.pair_pool = 10 if eff_warp <= 8 else 12
            sched.cross_polarity_pairs = True
            sched.force_critic_escalation = True
        else:
            # WARP 11 (JUMP): EXPLICIT OPT-IN DESTRUCTIVE BASIN SHATTERING + UPHILL MDL TUNNELING!
            cfg.enable_pair_escape = True
            cfg.enable_escalation = True
            cfg.enable_two_sided = True
            cfg.keep_version_space = True
            cfg.top_k_emerge_test = max(cfg.top_k_emerge_test, 16)
            cfg.version_space_tol_bits = max(cfg.version_space_tol_bits, 24.0)
            sched.pair_pool = 16
            sched.cross_polarity_pairs = True
            sched.proactive_pair_search = True
            sched.destructive_shatter = True
            sched.shatter_fraction = 0.50
            sched.tunnel_budget_bits = 18.0
            sched.force_critic_escalation = True
    else:
        # Pure landscape mode keeps jump pool minimal unless needed
        sched.pair_pool = 4

    if use_land:
        # TYPE 2: HOMOTOPY LANDSCAPE WARP (MDL-temperature lambda < 1 + critic-residual data tilt q_beta)
        # Always unwarps back to natural frequency (beta=0, lambda=1) + downward compression + unwarped MDL verdict!
        sched.enable_landscape_warp = True
        cfg.enable_compression = True
        cfg.keep_version_space = True
        if eff_warp <= 3:
            sched.landscape_lambda_mdl = 0.65
            sched.landscape_beta_tilt = 0.35
            sched.landscape_recruit_k = 2
            sched.landscape_proactive = False
        elif eff_warp <= 6:
            cfg.top_k_emerge_test = max(cfg.top_k_emerge_test, 10)
            sched.landscape_lambda_mdl = 0.40
            sched.landscape_beta_tilt = 0.70
            sched.landscape_recruit_k = 3
            sched.landscape_proactive = False
        elif eff_warp <= 10:
            cfg.enable_escalation = True
            cfg.top_k_emerge_test = max(cfg.top_k_emerge_test, 14)
            sched.landscape_lambda_mdl = 0.22
            sched.landscape_beta_tilt = 1.10
            sched.landscape_recruit_k = 4
            sched.landscape_proactive = True
            sched.force_critic_escalation = True
        else:
            # WARP 11 (LANDSCAPE): EXTREME HOMOTOPY (lambda=0.10, strong rare-tail tilt beta=1.60,
            # up to 5 rules recruited in warped funnel, then hard unwarp + Sleep compression + optional shatter!)
            cfg.enable_escalation = True
            cfg.enable_two_sided = True
            cfg.top_k_emerge_test = max(cfg.top_k_emerge_test, 16)
            cfg.version_space_tol_bits = max(cfg.version_space_tol_bits, 24.0)
            sched.landscape_lambda_mdl = 0.10
            sched.landscape_beta_tilt = 1.60
            sched.landscape_recruit_k = 5
            sched.landscape_proactive = True
            sched.destructive_shatter = True
            sched.shatter_fraction = 0.50
            sched.force_critic_escalation = True

    return cfg, sched


def apply_stage_warp_to_fqw(
    init_kw: Dict[str, Any],
    fit_kw: Dict[str, Any],
    stage: Optional[str] = "auto",
    warp: Union[str, int, None] = "auto",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Map `(stage, warp)` cleanly onto `UnifiedFQWSelfAbstractor` kwargs without altering default."""
    st = normalize_stage(stage)
    wp = normalize_warp(warp)
    if st == "auto" and wp == "auto":
        return init_kw, fit_kw

    ik = dict(init_kw)
    fk = dict(fit_kw)
    eff_warp = (
        {"bootstrap": 0, "mid_search": 4, "polish": 2, "escape": 9, "auto": 3}[st]
        if wp == "auto"
        else int(wp)
    )
    if st == "bootstrap":
        ik.setdefault("polish_steps", 25)
        fk.setdefault("n_rounds", 3)
        fk.setdefault("sleep_every", 99)
    elif st == "polish":
        ik.setdefault("min_mdl_gain_bits", 4.0)
        fk.setdefault("sleep_every", 1)
    elif st == "escape" or eff_warp >= 7:
        ik.setdefault("max_active_pairs", 6 if eff_warp >= 10 else 5)
        ik.setdefault("max_lag", 5 if eff_warp >= 10 else 4)
        ik.setdefault("epistasis_ratio_thresh", 0.05 if eff_warp == 11 else 0.07)
        if eff_warp == 11:
            ik.setdefault("min_mdl_gain_bits", 1.0)
    return ik, fk


WARP_SCALE_TABLE: List[Dict[str, Any]] = [
    {"warp": "auto", "regime": "default", "monotone_mdl": True, "effect": "Untouched default (or stage default <= 10; never triggers warp 11 automatically)"},
    {"warp": 0, "regime": "impulse", "monotone_mdl": True, "effect": "1-step greedy local edits only (pair_escape off; fastest cold start)"},
    {"warp": "1-3", "regime": "light", "monotone_mdl": True, "effect": "Bounded 2-step pair_emerge over top-4 candidates on stall"},
    {"warp": "4-6", "regime": "medium", "monotone_mdl": True, "effect": "Wider pair_emerge (top-6..8) + cross-polarity MAX+MIN pairs"},
    {"warp": "7-10", "regime": "strong", "monotone_mdl": True, "effect": "Wide compound pool (top-10..12), broad version space, forced critic escalation"},
    {"warp": 11, "regime": "DESTRUCTIVE_TUNNEL", "monotone_mdl": False, "effect": "Evicts up to 50% of entrenched error-correlated rules, tunnels uphill across MDL ridges (<=18b), top-16 proactive compound jumps; snapshots pre_warp_checkpoint"},
]

VALID_NULL_STRATEGIES: Tuple[str, ...] = ("auto", "static", "feature_keeper")


def normalize_null_strategy(null_strategy: Optional[str]) -> str:
    """Validate and normalize `null_strategy` ('auto' | 'static' | 'feature_keeper')."""
    if null_strategy is None:
        return "auto"
    s = str(null_strategy).strip().lower()
    if s not in VALID_NULL_STRATEGIES:
        raise ValueError(
            f"Unknown null_strategy={null_strategy!r}; expected one of {VALID_NULL_STRATEGIES}"
        )
    return s

