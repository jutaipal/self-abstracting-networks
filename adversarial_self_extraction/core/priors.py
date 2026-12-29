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

from .interfaces import CandidateProposal, Rule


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

    # 7. Soft-fallback policy (controls how prior yields to evidence on stall)
    prior_mode: str = "soft"                # "soft" (auto-relax on stall) | "strict" (fixed ablation)
    prior_strength: float = 1.0             # initial soft ranking bonus weight (>= 0)

    def is_empty(self) -> bool:
        """Return True iff no structural hint was set (strict no-op default)."""
        skip = {"prior_mode", "prior_strength"}
        return all(getattr(self, f.name) is None for f in fields(self) if f.name not in skip)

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
            return None if spec.is_empty() else copy.deepcopy(spec)
        if isinstance(spec, dict):
            p = cls.from_dict(spec)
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

    return init_kw, fit_kw
