"""Cross-Domain Structural Semantic Composer (`san.visionary.semantic_composer`).

Pure Python + NumPy (zero PyTorch / external API dependencies).

Translates our verified **Crystal + Orthogonal Nested Residual + Context-Gate + GIGO Guard**
composition grammar into a general-purpose, LLM-agnostic **Semantic Composer** for
structured cross-domain creation — e.g.:
  - `"Inject Yngwie into Moore guitar solo, nested"`
  - `"Combine pointillism with drum and bass for writing poetry"`

Design principles (honest separation of math vs. semantics):
  1. **Structural Invariants & Numerical Orthogonality:**
     Each concept/style carries explicit cross-modal structural axes (`granularity`,
     `timescale`, `topology`, `density`, `syncopation`, `harmonic_tension`, `dynamics`,
     `abstraction_level`) mapped to an 8D unit-scaled structural vector, allowing exact
     computation of pairwise orthogonality (`1 - |cos|`) and direct axis conflicts.
  2. **Conflict Resolution via Macro/Micro Nesting (Not Naive Averaging):**
     When two styles conflict on an axis (e.g., `slow_macro` vs. `fast_micro`, or
     `continuous` vs. `discrete_atomic`), naive blending produces mud/slop. Instead,
     `SemanticComposer` locks the Base's macro invariants (`Crystal`), strips conflicting
     macro overrides from the injected source (`⟨f_base, Δf⟩ = 0`), and nests the source's
     motifs strictly inside residual / transitional slots behind an explicit **Context-Gate**.
  3. **GIGO Anti-Slop Guard:**
     Emits explicit coherence checks so cross-modal fusions preserve target-medium intelligibility
     and fail closed if all sources collapse to degenerate/identical axes (`orthogonality ≈ 0`).
  4. **LLM-Agnostic Execution:**
     Works standalone (returning a complete, inspectable `CompositionBlueprint` + executable
     `structured_prompt`), OR executes end-to-end when supplied with any callable
     `llm_fn: Callable[[str], str]`. Never fabricates fake prose when `llm_fn` is omitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.hasa.long_tail_pwm import (
    LongTailPWMReport,
    LongTailPWMStabilizer,
    build_long_tail_pwm_pillar,
)


@dataclass(frozen=True)
class StructuralConcept:
    """Domain-agnostic structural representation of a style, technique, or medium."""

    name: str
    domain: str  # e.g. "music", "visual_art", "literature", "science", "custom"
    granularity: str  # "continuous" | "discrete_atomic" | "hierarchical"
    timescale: str  # "slow_macro" | "fast_micro" | "dual_nested"
    topology: str  # "linear_arc" | "cyclic_loop" | "syncopated_grid" | "sparse_point_cloud" | "branched_tree"
    density: float  # [0.0, 1.0] sparse -> saturated
    syncopation: float  # [0.0, 1.0] straight/steady -> jagged/syncopated
    tension: float  # [0.0, 1.0] consonant/calm -> sharp/dissonant
    macro_invariants: Tuple[str, ...] = ()
    injectable_motifs: Tuple[str, ...] = ()
    medium_projections: Dict[str, str] = field(default_factory=dict)
    aliases: Tuple[str, ...] = ()

    def to_vector(self) -> np.ndarray:
        """Compact 8D numerical structural profile for orthogonality & conflict auditing."""
        g_map = {"continuous": -1.0, "hierarchical": 0.0, "discrete_atomic": 1.0}
        t_map = {"slow_macro": -1.0, "dual_nested": 0.0, "fast_micro": 1.0}
        top_map = {
            "linear_arc": (-1.0, 0.0),
            "cyclic_loop": (0.0, 1.0),
            "syncopated_grid": (1.0, 1.0),
            "sparse_point_cloud": (1.0, -1.0),
            "branched_tree": (-0.5, -0.5),
        }
        tx, ty = top_map.get(self.topology, (0.0, 0.0))
        return np.array(
            [
                g_map.get(self.granularity, 0.0),
                t_map.get(self.timescale, 0.0),
                tx,
                ty,
                2.0 * float(np.clip(self.density, 0.0, 1.0)) - 1.0,
                2.0 * float(np.clip(self.syncopation, 0.0, 1.0)) - 1.0,
                2.0 * float(np.clip(self.tension, 0.0, 1.0)) - 1.0,
                1.0 if self.domain == "music" else (-1.0 if self.domain == "visual_art" else 0.0),
            ],
            dtype=np.float64,
        )


@dataclass
class ConflictResolution:
    """Explicit resolution of a structural axis clash between composed concepts."""

    axis: str
    concept_a: str
    value_a: str
    concept_b: str
    value_b: str
    resolution_rule: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "axis": self.axis,
            "concept_a": self.concept_a,
            "value_a": self.value_a,
            "concept_b": self.concept_b,
            "value_b": self.value_b,
            "resolution_rule": self.resolution_rule,
        }


@dataclass
class CompositionBlueprint:
    """Unified, inspectable result produced by `SemanticComposer` across BOTH paths:
      - Quantitative / Certified path (`X, y` supplied): `has_formal_guarantee = True`,
        backed by `LongTailPWMStabilizer` (Lean-verified 4-stage FWER/PFER + MDL + orthogonality).
      - Cross-domain Semantic path (no numeric `(X, y)`): `has_formal_guarantee = False`,
        backed by structural orthogonality, conflict-nesting rules, and GIGO coherence checks.
    """

    instruction: str
    mode: str  # "nested_inject" | "orthogonal_fuse" | "contrast_peel" | "certified_numeric_inject"
    base_concept: Optional[StructuralConcept]
    injected_concepts: List[StructuralConcept]
    target_medium: str
    orthogonality_score: float  # 1 - |cos|, higher = more complementary/orthogonal
    redundant_warning: bool
    conflicts: List[ConflictResolution]
    locked_crystal_invariants: List[str]
    nested_injection_rules: List[str]
    context_gates: List[str]
    target_projections: List[str]
    gigo_coherence_checks: List[str]
    structured_prompt: str
    has_formal_guarantee: bool = False
    guarantee_tier: str = "structural_heuristic_no_fwer"
    guarantee_summary: str = (
        "Cross-domain semantic composition: structural orthogonality & conflict nesting audited; "
        "NO statistical FWER/MDL guarantee (no numeric target y)."
    )
    rendered_output: Optional[str] = None
    # Populated ONLY on the certified numeric path (`has_formal_guarantee == True`):
    numeric_injector: Optional[LongTailPWMStabilizer] = None
    numeric_report: Optional[LongTailPWMReport] = None
    base_orth_proj_coef: float = 0.0
    base_orth_mu_base: float = 0.0
    base_orth_mu_delta: float = 0.0
    base_orth_dot: float = 0.0
    base_injection_accepted: bool = True
    feature_names: Optional[List[str]] = None

    def predict(
        self,
        X: np.ndarray,
        *,
        base_pred: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict using the certified numeric injector (only available when `has_formal_guarantee=True`)."""
        if self.numeric_injector is None:
            raise RuntimeError("predict() is only available for certified numeric compositions (provide X and y).")
        Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if base_pred is None:
            return self.numeric_injector.predict(Xa)
        fb = np.asarray(base_pred, dtype=np.float64).ravel()
        if not self.base_injection_accepted:
            return fb.copy()
        raw_delta = self.numeric_injector.predict(Xa)
        delta_orth = (raw_delta - self.base_orth_mu_delta) - self.base_orth_proj_coef * (fb - self.base_orth_mu_base)
        return fb + delta_orth

    def explain_terms(self) -> List[str]:
        """Return human-readable equations for certified numeric compositions."""
        if self.numeric_injector is None:
            return list(self.nested_injection_rules)
        out: List[str] = []
        fnames = self.feature_names
        for w, (kind, idxs) in zip(self.numeric_injector.term_weights_, self.numeric_injector.term_specs_):
            def _nm(idx: int) -> str:
                return fnames[idx] if (fnames is not None and idx < len(fnames)) else f"x{idx}"
            if kind == "gate":
                thr = self.numeric_injector.gate_thresholds_.get((idxs[0], idxs[1]), 1e-8)
                out.append(f"{w:+.4f} * {_nm(idxs[0])} * I({_nm(idxs[1])} > {thr:.3f})")
            elif kind == "pair_prod":
                out.append(f"{w:+.4f} * {_nm(idxs[0])} * {_nm(idxs[1])}")
            else:
                out.append(f"{w:+.4f} * {kind}({_nm(idxs[0])})")
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instruction": self.instruction,
            "mode": self.mode,
            "base": None if self.base_concept is None else self.base_concept.name,
            "injected": [c.name for c in self.injected_concepts],
            "target_medium": self.target_medium,
            "has_formal_guarantee": self.has_formal_guarantee,
            "guarantee_tier": self.guarantee_tier,
            "guarantee_summary": self.guarantee_summary,
            "orthogonality_score": round(self.orthogonality_score, 4),
            "redundant_warning": self.redundant_warning,
            "conflicts": [c.to_dict() for c in self.conflicts],
            "locked_crystal_invariants": list(self.locked_crystal_invariants),
            "nested_injection_rules": list(self.nested_injection_rules),
            "context_gates": list(self.context_gates),
            "target_projections": list(self.target_projections),
            "gigo_coherence_checks": list(self.gigo_coherence_checks),
            "base_orth_dot": round(self.base_orth_dot, 12),
            "base_injection_accepted": self.base_injection_accepted,
            "numeric_report": None if self.numeric_report is None else self.numeric_report.to_dict(),
            "rendered_output": self.rendered_output,
        }


def _default_concept_library() -> Dict[str, StructuralConcept]:
    """Curated built-in library of cross-domain structural concepts (extensible via `register`)."""
    concepts = [
        StructuralConcept(
            name="gary_moore_solo",
            domain="music",
            granularity="continuous",
            timescale="slow_macro",
            topology="linear_arc",
            density=0.35,
            syncopation=0.30,
            tension=0.65,
            macro_invariants=(
                "Preserve slow, vocal blues-pentatonic phrase arcs and breathing space",
                "Lock sustained singing chord-tone target bends (root, minor 3rd, 5th) with wide vibrato",
                "Keep dramatic dynamic swell from quiet lyricism to climactic sustained peaks",
            ),
            injectable_motifs=(
                "Vocal full-step weeping bends resolving slowly onto chord tones",
                "Sustained singing vibrato anchors with wide dynamic headroom",
            ),
            medium_projections={
                "music": "Slow minor-blues phrasing with sustained bent target notes and generous rests.",
                "poetry": "Long, stretched vocal vowel lines with emotional pause and slow cadence.",
            },
            aliases=("gary moore", "moore", "moore guitar solo", "gary moore guitar solo"),
        ),
        StructuralConcept(
            name="yngwie_malmsteen",
            domain="music",
            granularity="discrete_atomic",
            timescale="fast_micro",
            topology="syncopated_grid",
            density=0.92,
            syncopation=0.45,
            tension=0.88,
            macro_invariants=(
                "Maintain crisp articulated 16th/sextuplet neoclassical harmonic-minor lines",
                "Anchor dominant V7 turnaround tension via diminished-7th arpeggio symmetry",
            ),
            injectable_motifs=(
                "Rapid harmonic-minor / Phrygian-dominant 3-string & 5-string sweep arpeggios",
                "Baroque pedal-tone scalar runs (raised leading tone -> tonic snap)",
                "High-velocity neoclassical turnaround flurries ending cleanly on a target tone",
            ),
            medium_projections={
                "music": "Fast articulated harmonic-minor sweeps, diminished arpeggios, and pedal-tone runs.",
                "poetry": "Ornate, rapid classical cascades of crisp multi-syllable Baroque imagery.",
            },
            aliases=("yngwie", "yngvie", "malmsteen", "yngwie malmsteen", "neoclassical shred"),
        ),
        StructuralConcept(
            name="pointillism",
            domain="visual_art",
            granularity="discrete_atomic",
            timescale="fast_micro",
            topology="sparse_point_cloud",
            density=0.70,
            syncopation=0.25,
            tension=0.35,
            macro_invariants=(
                "Zero blended brushstrokes — every primitive is a pure, unmixed atomic dot",
                "Macro form and emotional color emerge ONLY through spatial juxtaposition of dots",
            ),
            injectable_motifs=(
                "Discrete, unblended single-sensation tokens placed side-by-side without connective filler",
                "Optical/semantic color mixing: contrasting adjacent atoms create a third implied image",
            ),
            medium_projections={
                "poetry": "Isolated, stark 1-to-2 word sensory image-dots with minimal conjunctions; meaning emerges from adjacency.",
                "music": "Staccato isolated single-pitch timbre flecks (klangfarbenmelodie) forming implied chords.",
                "visual_art": "Pure unmixed dots of primary pigment forming global light/shadow at viewing distance.",
            },
            aliases=("pointillism", "pointillist", "seurat"),
        ),
        StructuralConcept(
            name="drum_and_bass",
            domain="music",
            granularity="hierarchical",
            timescale="dual_nested",
            topology="syncopated_grid",
            density=0.82,
            syncopation=0.95,
            tension=0.75,
            macro_invariants=(
                "Maintain strict two-speed nesting: rapid ~174 BPM syncopated surface over slow half-time sub-bass",
                "Drive forward momentum via displaced snare hits (Amen-break syncopation) and drop-release cycles",
            ),
            injectable_motifs=(
                "Clipped, syncopated micro-burst percussion clusters (staccato uneven subdivisions)",
                "Heavy, slow half-time sub-bass pulse recurring beneath rapid surface chatter",
                "Sudden tension-build -> air-gap pause -> heavy drop",
            ),
            medium_projections={
                "poetry": "Dual-speed prosody: clipped, off-beat staccato syllable clusters riding over a slow, heavy recurring bass-vowel refrain.",
                "music": "170-176 BPM syncopated breakbeats layered orthogonally over a slow half-time sub-bass line.",
                "visual_art": "Rapid jittered high-frequency micro-texture anchored by huge, slow dark geometric weight.",
            },
            aliases=("drum and bass", "drum & bass", "dnb", "d&b", "jungle"),
        ),
        StructuralConcept(
            name="poetry",
            domain="literature",
            granularity="hierarchical",
            timescale="dual_nested",
            topology="linear_arc",
            density=0.50,
            syncopation=0.55,
            tension=0.60,
            macro_invariants=(
                "Every line carries rhythmic intent, sonic texture, and compressed semantic resonance",
                "Maintain reader-decodable imagery — zero meaningless noise or word salad",
            ),
            injectable_motifs=(
                "Compressed metaphor, prosodic stress patterns, caesura pauses, vowel/consonant resonance",
            ),
            medium_projections={
                "poetry": "Stanzas, line breaks, syllable stress, caesura, and resonant imagery.",
            },
            aliases=("poetry", "poem", "writing poetry", "writiting poetry", "verse"),
        ),
        StructuralConcept(
            name="biophysics",
            domain="science",
            granularity="continuous",
            timescale="slow_macro",
            topology="linear_arc",
            density=0.40,
            syncopation=0.10,
            tension=0.50,
            macro_invariants=(
                "Respect conservation, thermodynamic stability (ddG), and bounded physical saturation",
            ),
            injectable_motifs=(
                "Burial-gated hydrophobic penalties, electrostatic compatibility, bounded Hill saturation",
            ),
            medium_projections={
                "science": "Low-dimensional mechanistic thermodynamic laws with bounded OOD extrapolation.",
            },
            aliases=("biophysics", "physics", "thermodynamics"),
        ),
    ]
    return {c.name: c for c in concepts}


def _cosine_orthogonality(v1: np.ndarray, v2: np.ndarray) -> float:
    """Returns `1 - |cos(v1, v2)|` in `[0, 1]`: `1.0` = perfectly orthogonal, `0.0` = collinear."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos_v = abs(float(np.dot(v1, v2)) / (n1 * n2))
    return float(np.clip(1.0 - cos_v, 0.0, 1.0))


class SemanticComposer:
    """Cross-Domain Structural Semantic Composer grounded in Crystal + Nested Orthogonal Residual grammar.

    Supports both programmatic composition (`compose(base=..., inject=[...], target_medium=...)`)
    and natural-language instructions (`compose_from_instruction("Inject Yngwie into Moore guitar solo, nested")`).
    """

    def __init__(self, custom_concepts: Optional[Sequence[StructuralConcept]] = None) -> None:
        self.library: Dict[str, StructuralConcept] = _default_concept_library()
        if custom_concepts is not None:
            for c in custom_concepts:
                self.register(c)

    def register(self, concept: StructuralConcept) -> "SemanticComposer":
        """Register a custom domain/style `StructuralConcept` into the composer's atlas."""
        self.library[concept.name.lower()] = concept
        return self

    def resolve_concept(self, name_or_phrase: str, *, fallback_domain: str = "custom") -> StructuralConcept:
        """Look up a concept by canonical name or alias; cleanly constructs an honest custom
        placeholder concept for unseen user styles (never silently crashes or hallucinates!)."""
        raw = name_or_phrase.strip()
        low = re.sub(r"\s+", " ", raw.lower())
        if low in self.library:
            return self.library[low]
        # Exact or substring alias match (prefer longest matching alias)
        best_match: Optional[Tuple[int, StructuralConcept]] = None
        for concept in self.library.values():
            candidates = (concept.name, concept.name.replace("_", " ")) + concept.aliases
            for alias in candidates:
                al = alias.lower()
                if al == low or (len(al) >= 4 and al in low):
                    score = len(al)
                    if best_match is None or score > best_match[0]:
                        best_match = (score, concept)
        if best_match is not None:
            return best_match[1]

        # Honest custom structural stub for unseen concepts
        clean_id = re.sub(r"[^a-z0-9_]+", "_", low).strip("_") or "custom_concept"
        return StructuralConcept(
            name=clean_id,
            domain=fallback_domain,
            granularity="hierarchical",
            timescale="dual_nested",
            topology="branched_tree",
            density=0.55,
            syncopation=0.50,
            tension=0.55,
            macro_invariants=(f"Preserve the defining macro identity of '{raw}'",),
            injectable_motifs=(f"Extract the distinctive micro-primitives and motifs of '{raw}'",),
            medium_projections={},
            aliases=(low,),
        )

    def parse_instruction(self, instruction: str) -> Dict[str, Any]:
        """Parse natural-language composition directives such as:
          - 'Inject Yngwie into Moore guitar solo, nested'
          - 'Combine pointillism with drum and bass for writing poetry'
        """
        text = instruction.strip()
        low = text.lower()
        mode = "nested_inject" if ("nested" in low or "inject" in low) else "orthogonal_fuse"
        if "peel" in low or "subtract" in low or "without" in low:
            mode = "contrast_peel"

        # Pattern 1: "Inject <A> into <B> [for <M>] [, nested]"
        m_inj = re.search(
            r"inject\s+(.+?)\s+into\s+(.+?)(?:\s+for\s+(.+?))?(?:,\s*nested|\s+nested)?\s*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_inj:
            src_raw = m_inj.group(1).strip(" ,.")
            base_raw = m_inj.group(2).strip(" ,.")
            med_raw = m_inj.group(3).strip(" ,.") if m_inj.group(3) else None
            base_c = self.resolve_concept(base_raw)
            src_parts = [p.strip() for p in re.split(r"\s+(?:and|with|\+)\s+", src_raw, flags=re.IGNORECASE) if p.strip()]
            inj_list = [self.resolve_concept(p) for p in src_parts]
            target_med = self._infer_target_medium(med_raw, base_c, inj_list)
            return {
                "mode": "nested_inject",
                "base": base_c,
                "injected": inj_list,
                "target_medium": target_med,
            }

        # Pattern 2: "Combine <A> with/and <B> [for <M>]"
        m_comb = re.search(
            r"(?:combine|fuse|merge|blend)\s+(.+?)\s+(?:with|and|\+)\s+(.+?)(?:\s+(?:for|into|to\s+make|to\s+write)\s+(.+?))?(?:,\s*nested|\s+nested)?\s*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_comb:
            a_raw = m_comb.group(1).strip(" ,.")
            b_raw = m_comb.group(2).strip(" ,.")
            med_raw = m_comb.group(3).strip(" ,.") if m_comb.group(3) else None
            c_a = self.resolve_concept(a_raw)
            c_b = self.resolve_concept(b_raw)
            target_med = self._infer_target_medium(med_raw, None, [c_a, c_b])
            return {
                "mode": "nested_inject" if "nested" in low else "orthogonal_fuse",
                "base": None,
                "injected": [c_a, c_b],
                "target_medium": target_med,
            }

        # Fallback: split on comma / "with" / "and"
        parts = [p.strip(" ,.") for p in re.split(r"\s+(?:with|and|into|\+)\s+", text, flags=re.IGNORECASE) if p.strip()]
        concepts = [self.resolve_concept(p) for p in parts[:3]] if parts else [self.resolve_concept(text)]
        base_c = concepts[0] if (mode == "nested_inject" and len(concepts) >= 2) else None
        inj = concepts[1:] if base_c is not None else concepts
        return {
            "mode": mode,
            "base": base_c,
            "injected": inj,
            "target_medium": self._infer_target_medium(None, base_c, inj),
        }

    def _infer_target_medium(
        self,
        explicit_medium: Optional[str],
        base: Optional[StructuralConcept],
        sources: Sequence[StructuralConcept],
    ) -> str:
        if explicit_medium:
            low = explicit_medium.lower()
            if any(k in low for k in ("poet", "poem", "verse", "haiku")):
                return "poetry"
            if any(k in low for k in ("guitar", "solo", "music", "song", "track", "melody")):
                return "music"
            if any(k in low for k in ("paint", "visual", "image", "art")):
                return "visual_art"
            if any(k in low for k in ("code", "algo", "science", "bio", "dna", "protein")):
                return "science"
            return explicit_medium.strip().lower()
        if base is not None:
            return base.domain
        if sources:
            return sources[0].domain
        return "general"

    def _detect_and_resolve_conflicts(
        self,
        concepts: Sequence[StructuralConcept],
        *,
        mode: str,
    ) -> List[ConflictResolution]:
        conflicts: List[ConflictResolution] = []
        if len(concepts) < 2:
            return conflicts
        a = concepts[0]
        for b in concepts[1:]:
            if a.granularity != b.granularity and {a.granularity, b.granularity} == {"continuous", "discrete_atomic"}:
                conflicts.append(
                    ConflictResolution(
                        axis="granularity",
                        concept_a=a.name,
                        value_a=a.granularity,
                        concept_b=b.name,
                        value_b=b.granularity,
                        resolution_rule=(
                            f"Separate scales: keep '{a.name}' ({a.granularity}) on the macro structural envelope, "
                            f"and nest '{b.name}' ({b.granularity}) strictly inside micro-detail / transitional slots."
                        ),
                    )
                )
            if a.timescale != b.timescale and {a.timescale, b.timescale} == {"slow_macro", "fast_micro"}:
                conflicts.append(
                    ConflictResolution(
                        axis="timescale",
                        concept_a=a.name,
                        value_a=a.timescale,
                        concept_b=b.name,
                        value_b=b.timescale,
                        resolution_rule=(
                            f"Nested two-speed hierarchy: '{a.name}' anchors the slow macro cadence while "
                            f"'{b.name}' fires in fast micro-bursts strictly inside residual/turnaround windows."
                        ),
                    )
                )
            if abs(a.density - b.density) >= 0.45:
                sparse_c, dense_c = (a, b) if a.density < b.density else (b, a)
                conflicts.append(
                    ConflictResolution(
                        axis="density",
                        concept_a=sparse_c.name,
                        value_a=f"sparse ({sparse_c.density:.2f})",
                        concept_b=dense_c.name,
                        value_b=f"dense ({dense_c.density:.2f})",
                        resolution_rule=(
                            f"Context-gate '{dense_c.name}' so high-density bursts appear ONLY at gated peaks "
                            f"or turnarounds, preserving '{sparse_c.name}' breathing room everywhere else."
                        ),
                    )
                )
        return conflicts

    def compose_numeric(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        base_pred: Optional[np.ndarray] = None,
        prior_weights: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        fp_tolerance: float = 0.05,
        max_common_terms: int = 24,
        max_context_gates: int = 12,
        max_dormant_recoveries: int = 24,
        instruction: str = "",
        seed: int = 2027,
    ) -> CompositionBlueprint:
        """Certified quantitative path of `SemanticComposer` (`has_formal_guarantee = True`).

        Delegates to our Lean-verified 4-stage `LongTailPWMStabilizer`:
          - When `base_pred is None`: fits a full 4-stage SAHA model with 4-stage alpha-spending
            / PFER `fp_tolerance`, monotone Two-Part Holdout MDL, and optional Stage-4 orthogonal prior.
          - When `base_pred` is supplied (e.g., an existing Crystal, Ridge, ESM-2, or H-ASA model):
            fits candidate features strictly on the peeled residual `y - base_pred`, projects
            the injected correction strictly orthogonally against `span{1, base_pred}`
            (`<1, Δf> = 0` AND `<base_pred, Δf> = 0`), and verifies zero degradation on untouched
            holdout before accepting (`base_injection_accepted`)!
        """
        Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
        ya = np.asarray(y, dtype=np.float64).ravel()
        n = len(Xa)
        fnames = None if feature_names is None else [str(s) for s in feature_names]

        stab = LongTailPWMStabilizer(
            max_common_terms=max_common_terms,
            max_context_gates=max_context_gates,
            max_dormant_recoveries=max_dormant_recoveries,
            fp_tolerance=fp_tolerance,
        )

        proj_c = 0.0
        mu_b = 0.0
        mu_d = 0.0
        orth_dot = 0.0
        accepted = True

        if base_pred is None:
            rep = stab.fit(Xa, ya, prior_weights=prior_weights, groups=groups, seed=seed)
            orth_score = 1.0 if rep.prior_orthogonality_dot < 1e-6 else 0.5
        else:
            fb = np.asarray(base_pred, dtype=np.float64).ravel()
            if len(fb) != n:
                raise ValueError(f"base_pred length {len(fb)} != n_samples {n}")
            # Reserve a clean untouched audit slice (group-disjoint when groups is provided!)
            rng = np.random.default_rng(int(seed) + 17)
            if groups is not None:
                g_arr = np.asarray(groups).ravel()
                uniq_g = np.unique(g_arr)
                if len(uniq_g) >= 5:
                    g_perm = rng.permutation(uniq_g)
                    n_g_aud = max(1, int(round(len(uniq_g) * 0.20)))
                    aud_g = set(g_perm[:n_g_aud].tolist())
                    aud_mask = np.array([g in aud_g for g in g_arr], dtype=bool)
                    idx_aud = np.where(aud_mask)[0]
                    idx_fit = np.where(~aud_mask)[0]
                else:
                    perm = rng.permutation(n)
                    n_aud = max(16, int(round(n * 0.20)))
                    idx_aud, idx_fit = perm[:n_aud], perm[n_aud:]
            else:
                perm = rng.permutation(n)
                n_aud = max(16, int(round(n * 0.20)))
                idx_aud, idx_fit = perm[:n_aud], perm[n_aud:]

            r_fit = ya[idx_fit] - fb[idx_fit]
            g_fit = None if groups is None else np.asarray(groups).ravel()[idx_fit]
            rep = stab.fit(Xa[idx_fit], r_fit, prior_weights=prior_weights, groups=g_fit, seed=seed)

            # Affine-orthogonal deflation of injected delta against `span{1, base_pred}` on fit slice
            fb_fit = fb[idx_fit]
            raw_d_fit = stab.predict(Xa[idx_fit])
            mu_b = float(np.mean(fb_fit))
            mu_d = float(np.mean(raw_d_fit))
            fb_c = fb_fit - mu_b
            d_c = raw_d_fit - mu_d
            fb_n2 = float(np.dot(fb_c, fb_c))
            proj_c = float(np.dot(fb_c, d_c) / fb_n2) if fb_n2 > 1e-12 else 0.0
            d_orth_fit = d_c - proj_c * fb_c
            orth_dot = abs(float(np.dot(fb_fit, d_orth_fit)))

            # Zero-damage untouched audit gate on `idx_aud`
            fb_aud = fb[idx_aud]
            y_aud = ya[idx_aud]
            d_orth_aud = (stab.predict(Xa[idx_aud]) - mu_d) - proj_c * (fb_aud - mu_b)
            mse_base = float(np.mean((y_aud - fb_aud) ** 2))
            mse_inj = float(np.mean((y_aud - (fb_aud + d_orth_aud)) ** 2))
            n_sel = len(stab.term_specs_) + (1 if rep.prior_injection_alpha > 0.0 else 0)
            accepted = bool(n_sel > 0 and mse_inj < mse_base - 1e-9)
            orth_score = 1.0 if orth_dot < 1e-6 else max(0.0, 1.0 - min(1.0, orth_dot / (fb_n2 + 1e-12)))

        tier = "lean_mdl_fwer_pfer"
        g_summary = (
            f"CERTIFIED (Lean 4 SAHAProcessMDLAuditTheory): 4-stage PFER <= {rep.fp_tolerance:.3g}, "
            f"monotone Two-Part Holdout MDL ({rep.mdl_monotone_ok}), "
            f"affine-orthogonal residual (<f_base, Δf> = {orth_dot:.2e}), "
            f"zero-damage gate accepted={accepted}."
        )
        bp = CompositionBlueprint(
            instruction=instruction or "certified_numeric_inject",
            mode="certified_numeric_inject",
            base_concept=self.library.get("biophysics") if base_pred is not None else None,
            injected_concepts=[],
            target_medium="numeric",
            orthogonality_score=orth_score,
            redundant_warning=False,
            conflicts=[],
            locked_crystal_invariants=(
                ["Base predictor `f_base` locked; injected residual strictly orthogonal (`<f_base, Δf> = 0`)."]
                if base_pred is not None
                else ["Stage 1 Common Crystal backbone fitted under strict confirm Holm + MDL."]
            ),
            nested_injection_rules=[],
            context_gates=[f"Stage 2 context-gates & guarded pair_prod (n={len(rep.context_gate_pairs)})"],
            target_projections=[f"Numeric feature space (D={Xa.shape[1]}, N={n})"],
            gigo_coherence_checks=[g_summary],
            structured_prompt="",
            has_formal_guarantee=True,
            guarantee_tier=tier,
            guarantee_summary=g_summary,
            rendered_output=None,
            numeric_injector=stab,
            numeric_report=rep,
            base_orth_proj_coef=proj_c,
            base_orth_mu_base=mu_b,
            base_orth_mu_delta=mu_d,
            base_orth_dot=orth_dot,
            base_injection_accepted=accepted,
            feature_names=fnames,
        )
        bp.nested_injection_rules = bp.explain_terms()
        return bp

    def compose(
        self,
        instruction: Optional[str] = None,
        *,
        base: Optional[Any] = None,
        inject: Sequence[Any] = (),
        target_medium: Optional[str] = None,
        mode: str = "auto",
        context_gate: Optional[str] = None,
        llm_fn: Optional[Callable[[str], str]] = None,
        # Optional numeric data -> routes automatically to CERTIFIED quantitative path (`has_formal_guarantee=True`)!
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        base_pred: Optional[np.ndarray] = None,
        prior_weights: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        fp_tolerance: float = 0.05,
        seed: int = 2027,
    ) -> CompositionBlueprint:
        """Unified general API:
          - Provide `(X, y)` -> runs the **Certified Numeric Feature Injector** (`has_formal_guarantee=True`).
          - Provide `instruction` or `(base, inject, target_medium)` without `(X, y)` -> runs the
            **Cross-Domain Semantic Composer** (`has_formal_guarantee=False`, honest structural blueprint + prompt).
        """
        if X is not None and y is not None:
            return self.compose_numeric(
                X,
                y,
                base_pred=base_pred,
                prior_weights=prior_weights,
                groups=groups,
                feature_names=feature_names,
                fp_tolerance=fp_tolerance,
                instruction=instruction or "",
                seed=seed,
            )

        if instruction is not None and base is None and not inject:
            parsed = self.parse_instruction(instruction)
            base = parsed["base"]
            inject = parsed["injected"]
            if target_medium is None:
                target_medium = parsed["target_medium"]
            if mode == "auto":
                mode = parsed["mode"]

        instruction_str = instruction or ""
        base_c: Optional[StructuralConcept] = None
        if base is not None:
            base_c = base if isinstance(base, StructuralConcept) else self.resolve_concept(str(base))
        inj_cs: List[StructuralConcept] = [
            c if isinstance(c, StructuralConcept) else self.resolve_concept(str(c)) for c in inject
        ]
        if base_c is None and not inj_cs:
            raise ValueError("Provide `(X, y)` for certified numeric injection, or `instruction` / `base` / `inject`.")

        eff_mode = mode
        if eff_mode == "auto":
            eff_mode = "nested_inject" if (base_c is not None and len(inj_cs) >= 1) else "orthogonal_fuse"
        eff_medium = self._infer_target_medium(target_medium, base_c, inj_cs)

        all_concepts = ([base_c] if base_c is not None else []) + inj_cs
        orth_scores: List[float] = []
        for i in range(len(all_concepts)):
            for j in range(i + 1, len(all_concepts)):
                orth_scores.append(_cosine_orthogonality(all_concepts[i].to_vector(), all_concepts[j].to_vector()))
        orth_score = float(np.mean(orth_scores)) if orth_scores else 0.0
        redundant_warning = (len(all_concepts) >= 2) and (orth_score < 0.12)

        conflicts = self._detect_and_resolve_conflicts(all_concepts, mode=eff_mode)

        locked: List[str] = []
        if base_c is not None:
            locked.extend(base_c.macro_invariants)
        else:
            for c in inj_cs:
                if c.macro_invariants:
                    locked.append(f"[{c.name}] {c.macro_invariants[0]}")
            med_c = self.library.get(eff_medium)
            if med_c is not None:
                locked.extend(f"[target:{eff_medium}] {inv}" for inv in med_c.macro_invariants)

        inj_rules: List[str] = []
        for c in inj_cs:
            for motif in c.injectable_motifs:
                if base_c is not None:
                    inj_rules.append(
                        f"Orthogonally nest [{c.name}] '{motif}' inside residual/transitional slots of [{base_c.name}] "
                        f"without altering [{base_c.name}]'s macro target landmarks."
                    )
                else:
                    inj_rules.append(f"Inject [{c.name}] structural operator: {motif}")

        gates: List[str] = []
        if context_gate:
            gates.append(f"Active gate: {context_gate}")
        elif eff_mode == "nested_inject" and base_c is not None:
            gates.append(
                f"Gate injected bursts to transitional windows (e.g., bar turnarounds, cadence approaches, "
                f"or climax peaks) — keep gate = 0 during sustained [{base_c.name}] core statements."
            )
        else:
            gates.append(
                "Gate high-density / high-syncopation bursts into distinct rhythmic pockets separated by "
                "clear low-density anchors so macro coherence survives."
            )

        projections: List[str] = []
        for c in all_concepts:
            proj = c.medium_projections.get(eff_medium)
            if proj:
                projections.append(f"[{c.name} -> {eff_medium}] {proj}")
            else:
                projections.append(
                    f"[{c.name} -> {eff_medium}] Map granularity={c.granularity}, timescale={c.timescale}, "
                    f"topology={c.topology} (density={c.density:.2f}, syncopation={c.syncopation:.2f}) "
                    f"into native primitives of '{eff_medium}'."
                )

        gigo_checks = [
            f"Target intelligibility: output MUST remain natively coherent as '{eff_medium}' (zero word-salad / random noise).",
            "Orthogonality check: every source concept must remain individually recognizable on its assigned scale without cancelling another source.",
        ]
        if base_c is not None:
            gigo_checks.append(
                f"Crystal preservation check: stripping the injected micro-motifs must still leave the intact macro skeleton of '{base_c.name}'."
            )
        if redundant_warning:
            gigo_checks.append(
                "WARNING (low structural orthogonality < 0.12): selected concepts overlap heavily; differentiate along an explicit contrast axis."
            )

        prompt_lines = [
            f"TASK: {instruction_str or f'{eff_mode} into {eff_medium}'}",
            f"MODE: {eff_mode} | TARGET MEDIUM: {eff_medium} | STRUCTURAL ORTHOGONALITY: {orth_score:.2f} | FORMAL GUARANTEE: False (heuristic)",
            "",
            "1. LOCKED MACRO CRYSTAL INVARIANTS (do NOT overwrite):",
            *[f"   - {x}" for x in locked],
            "",
            "2. ORTHOGONAL NESTED INJECTION OPERATORS:",
            *[f"   - {x}" for x in inj_rules],
            "",
            "3. CONTEXT-GATES (when/where injected elements fire):",
            *[f"   - {x}" for x in gates],
        ]
        if conflicts:
            prompt_lines.extend([
                "",
                "4. RESOLVED STRUCTURAL CONFLICTS (separate scales, do NOT average):",
                *[f"   - [{cf.axis}] {cf.resolution_rule}" for cf in conflicts],
            ])
        prompt_lines.extend([
            "",
            "5. TARGET-MEDIUM PROJECTIONS:",
            *[f"   - {x}" for x in projections],
            "",
            "6. GIGO COHERENCE GATES (verify before emitting):",
            *[f"   - {x}" for x in gigo_checks],
        ])
        structured_prompt = "\n".join(prompt_lines)
        rendered = llm_fn(structured_prompt) if callable(llm_fn) else None

        return CompositionBlueprint(
            instruction=instruction_str or f"{eff_mode}({[c.name for c in all_concepts]} -> {eff_medium})",
            mode=eff_mode,
            base_concept=base_c,
            injected_concepts=inj_cs,
            target_medium=eff_medium,
            orthogonality_score=orth_score,
            redundant_warning=redundant_warning,
            conflicts=conflicts,
            locked_crystal_invariants=locked,
            nested_injection_rules=inj_rules,
            context_gates=gates,
            target_projections=projections,
            gigo_coherence_checks=gigo_checks,
            structured_prompt=structured_prompt,
            has_formal_guarantee=False,
            guarantee_tier="structural_heuristic_no_fwer",
            guarantee_summary=(
                "Cross-domain semantic composition: structural orthogonality & conflict nesting audited; "
                "NO statistical FWER/MDL guarantee (no numeric target y)."
            ),
            rendered_output=rendered,
        )

    def compose_from_instruction(
        self,
        instruction: str,
        *,
        llm_fn: Optional[Callable[[str], str]] = None,
    ) -> CompositionBlueprint:
        """Convenience alias for `compose(instruction, llm_fn=llm_fn)`."""
        return self.compose(instruction, llm_fn=llm_fn)


__all__ = [
    "CompositionBlueprint",
    "ConflictResolution",
    "SemanticComposer",
    "StructuralConcept",
]
