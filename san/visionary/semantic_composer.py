"""Cross-Domain Structural Semantic Composer (`san.visionary.semantic_composer`).

Pure Python + NumPy (zero PyTorch, zero `san.hasa` top-level import — strictly decoupled!).

Translates our **Crystal + Orthogonal Nested Residual + Context-Gate + Contrast-Peel + GIGO Guard**
composition grammar into a general-purpose, LLM-agnostic **Semantic Composer** for structured
cross-domain creation, e.g.:
  - `"Inject Yngwie into Moore guitar solo, nested"`
  - `"Combine drum and bass with pointillism for poetry"`
  - `"Peel baroque shred from Yngwie"`

For certified quantitative feature/prior injection on numeric `(X, y)` datasets, use
`san.hasa.CertifiedResidualInjector` / `san.hasa.inject_certified_residual` directly (or
call `SemanticComposer.compose_numeric(...)`, which lazily imports `san.hasa` on demand).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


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
        """Compact 7D domain-neutral structural profile for orthogonality & conflict auditing.

        Uses strictly domain-neutral structural axes (`granularity`, `timescale`, `topology_x`,
        `topology_y`, `density`, `syncopation`, `tension`) with ZERO arbitrary domain-label bias!
        """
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
    """Small, clean, inspectable structural plan produced by `SemanticComposer`."""

    instruction: str
    mode: str  # "nested_inject" | "orthogonal_fuse" | "contrast_peel" | "vector_compose"
    base_concept: Optional[StructuralConcept]
    injected_concepts: List[StructuralConcept]
    target_medium: str
    orthogonality_score: float  # 1 - |cos| on 7D domain-neutral structural axes
    redundant_warning: bool
    conflicts: List[ConflictResolution]
    locked_crystal_invariants: List[str]
    nested_injection_rules: List[str]
    context_gates: List[str]
    target_projections: List[str]
    gigo_coherence_checks: List[str]
    structured_prompt: str
    title: Optional[str] = None
    max_duration_s: Optional[float] = None
    credits: List[str] = field(default_factory=list)
    masterpiece_vector_applied: bool = False
    masterpiece_shift_7d: Optional[List[float]] = None
    kintsugi_vector_applied: bool = False
    kintsugi_shift_7d: Optional[List[float]] = None
    inspiration_associations: List[Tuple[str, float]] = field(default_factory=list)
    target_vector_7d: Optional[List[float]] = None
    has_formal_guarantee: bool = False
    guarantee_tier: str = "structural_heuristic_no_fwer"
    guarantee_summary: str = (
        "Cross-domain semantic composition: structural orthogonality & conflict nesting audited; "
        "NO statistical FWER/MDL guarantee (no numeric target y)."
    )
    rendered_output: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instruction": self.instruction,
            "title": self.title,
            "max_duration_s": self.max_duration_s,
            "credits": list(self.credits),
            "mode": self.mode,
            "base": None if self.base_concept is None else self.base_concept.name,
            "injected": [c.name for c in self.injected_concepts],
            "target_medium": self.target_medium,
            "has_formal_guarantee": self.has_formal_guarantee,
            "guarantee_tier": self.guarantee_tier,
            "guarantee_summary": self.guarantee_summary,
            "orthogonality_score": round(self.orthogonality_score, 4),
            "redundant_warning": self.redundant_warning,
            "masterpiece_vector_applied": self.masterpiece_vector_applied,
            "masterpiece_shift_7d": self.masterpiece_shift_7d,
            "kintsugi_vector_applied": self.kintsugi_vector_applied,
            "kintsugi_shift_7d": self.kintsugi_shift_7d,
            "inspiration_associations": [[n, round(s, 4)] for n, s in self.inspiration_associations],
            "target_vector_7d": self.target_vector_7d,
            "conflicts": [c.to_dict() for c in self.conflicts],
            "locked_crystal_invariants": list(self.locked_crystal_invariants),
            "nested_injection_rules": list(self.nested_injection_rules),
            "context_gates": list(self.context_gates),
            "target_projections": list(self.target_projections),
            "gigo_coherence_checks": list(self.gigo_coherence_checks),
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
            aliases=("gary moore guitar solo", "moore guitar solo", "gary moore", "moore"),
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
            aliases=("yngwie malmsteen", "neoclassical shred", "malmsteen", "yngwie"),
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
            aliases=("writing poetry", "poetry", "poem", "verse"),
        ),
        StructuralConcept(
            name="prose",
            domain="literature",
            granularity="continuous",
            timescale="slow_macro",
            topology="linear_arc",
            density=0.72,
            syncopation=0.10,
            tension=0.25,
            macro_invariants=(
                "Preserve factual clarity, logical sequence, and literal referents",
                "Maintain grammatical completeness and explicit connective scaffolding",
            ),
            injectable_motifs=(
                "Expository clauses, explicit causal connectives, uniform paragraph cadence",
            ),
            medium_projections={
                "poetry": "Unbroken narrative sentences stripped of meter, caesura, and line breaks.",
                "music": "Even, unaccented spoken-cadence phrasing without metric periodicity.",
            },
            aliases=("prose", "plain prose", "technical prose", "essay"),
        ),
        StructuralConcept(
            name="spoken_word",
            domain="music",
            granularity="discrete_atomic",
            timescale="fast_micro",
            topology="linear_arc",
            density=0.75,
            syncopation=0.35,
            tension=0.30,
            macro_invariants=(
                "Lock consonant bursts, sibilants, and co-articulated CV transitions at 1.0x natural speed",
                "Preserve full word intelligibility (F45 onset contrast invariant)",
            ),
            injectable_motifs=(
                "Crisp unvoiced onsets, natural conversational pitch glides, rapid unstressed syllables",
            ),
            medium_projections={
                "music": "Spoken lyrics with intact consonant articulation and conversational prosody.",
                "poetry": "Direct conversational cadence grounded in everyday speech rhythm.",
            },
            aliases=("spoken word", "speech", "spoken", "spoken voice"),
        ),
        StructuralConcept(
            name="singing",
            domain="music",
            granularity="continuous",
            timescale="dual_nested",
            topology="periodic_loop",
            density=0.48,
            syncopation=0.58,
            tension=0.78,
            macro_invariants=(
                "Align voiced vowel P-centers dead-on musical beats (consonants anticipate pre-beat)",
                "Sustain diaphragmatic breath support (messa di voce), pitch-locked melody, and singer's formant ring",
            ),
            injectable_motifs=(
                "Pitch-locked melodic contours, delayed 5 Hz vibrato, vowel-only sustain, portamento glides",
            ),
            medium_projections={
                "music": "Sustained pitched vowels with vibrato, breath support, and beat-locked P-centers.",
                "poetry": "Lyrical musicality, resonant open vowels, and metric refrain.",
            },
            aliases=("singing", "sung voice", "vocal melody", "song"),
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
        StructuralConcept(
            name="autoseed",
            domain="science",
            granularity="discrete_atomic",
            timescale="dual_nested",
            topology="branched_tree",
            density=0.45,
            syncopation=0.35,
            tension=0.55,
            macro_invariants=(
                "Grow global structure recursively from a minimal 3-to-4-atom seed motif",
                "Every variation remains traceable by a reversible edit path back to the origin seed",
            ),
            injectable_motifs=(
                "Minimal 4-note recursive seed motif expanding by single-interval mutations across bars",
                "Self-similar rhythmic/melodic branching with reversible return to the original seed",
            ),
            medium_projections={
                "music": "A sparse 4-note seed motif that recursively self-replicates, mutates, and resolves back to its root.",
                "poetry": "A 3-word root phrase that unfolds stanza-by-stanza and collapses back to its origin.",
                "science": "Recursive seed-graph motif discovery with reversible split/pool edits.",
            },
            aliases=("autoseed", "autoseed graph", "recursive seed"),
        ),
        StructuralConcept(
            name="hierarchical_self_abstractor",
            domain="science",
            granularity="hierarchical",
            timescale="dual_nested",
            topology="branched_tree",
            density=0.62,
            syncopation=0.55,
            tension=0.72,
            macro_invariants=(
                "Separate slow invariant Crystal backbone from fast orthogonal Fluid residual",
                "Follow Wake expansion (exploration) with Sleep consolidation (compression to pure essence)",
            ),
            injectable_motifs=(
                "Wake-to-Sleep compression arc: build rich multi-layer tension, then collapse cleanly to the minimal Crystal theme",
                "Strict orthogonal layering where melody, rhythm, and harmonic sweeps never mask each other",
            ),
            medium_projections={
                "music": "Multi-scale Wake expansion (layered rhythm + counter-melody) followed by Sleep consolidation back to pure theme.",
                "poetry": "Dense exploratory middle stanzas compressed into an epigrammatic closing line.",
            },
            aliases=("hierarchical self abstractors", "hierarchical self-abstractors", "hierarchical self abstractor", "hasa", "h-asa"),
        ),
        StructuralConcept(
            name="splintered_hyperspheres",
            domain="topology",
            granularity="discrete_atomic",
            timescale="slow_macro",
            topology="sparse_point_cloud",
            density=0.52,
            syncopation=0.65,
            tension=0.80,
            macro_invariants=(
                "Split high-dimensional energy into distinct orbital shards around a hollow resonant center",
                "Keep shard voices spatially separated in stereo/frequency so no shard collapses into mud",
            ),
            injectable_motifs=(
                "Orbiting stereo harmonic shards (crystalline bell/pad fragments circling a hollow low-mid center)",
                "Phase-shifted polyrhythmic shard echoes converging onto a unified resonant climax",
            ),
            medium_projections={
                "music": "Three spatially pan-separated harmonic shards orbiting a spacious hollow center before converging.",
                "visual_art": "Faceted luminous shells suspended around a dark resonant void.",
            },
            aliases=("splintered hyperspheres", "splintered hypersphere", "hypersphere shards", "hollow shell"),
        ),
        StructuralConcept(
            name="ordinary_work",
            domain="meta",
            granularity="hierarchical",
            timescale="slow_macro",
            topology="cyclic_loop",
            density=0.55,
            syncopation=0.25,
            tension=0.35,
            macro_invariants=("Predictable repeating loop with moderate dynamic range and safe cadences",),
            injectable_motifs=("Conventional diatonic progression with flat dynamics",),
            aliases=("ordinary works", "ordinary work", "ordinary"),
        ),
        StructuralConcept(
            name="masterpiece_archetype",
            domain="meta",
            granularity="hierarchical",
            timescale="dual_nested",
            topology="linear_arc",
            density=0.68,
            syncopation=0.72,
            tension=0.86,
            macro_invariants=(
                "High macro-to-micro contrast: intimate quiet opening escalating to an earned structural climax and luminous release",
                "Zero wasted filler: every motif pays off earlier seeds (maximum compression + emotional resonance)",
            ),
            injectable_motifs=(
                "Dramatic mode-shift liberation (minor tension breaking into luminous major/Lydian release)",
                "Thematic recall uniting all movements into a single compressed closing statement",
            ),
            medium_projections={
                "music": "High dynamic contrast, earned thematic development, minor-to-major liberation climax, and compressed closing recall.",
                "poetry": "Inevitable structural turn (volta) where every early image locks into final resonance.",
            },
            aliases=("masterpiece", "masterpieces", "magnum opus"),
        ),
        StructuralConcept(
            name="kintsugi",
            domain="craft",
            granularity="discrete_atomic",
            timescale="dual_nested",
            topology="branched_tree",
            density=0.44,
            syncopation=0.68,
            tension=0.74,
            macro_invariants=(
                "Preserve repeatable systematic imperfections as the artist's unmistakable signature rather than smoothing them to the mean",
                "Highlight every structural fracture seam with deliberate golden harmonic/timbral emphasis (kintsugi gold seam)",
            ),
            injectable_motifs=(
                "Consistent micro-rubato drag/push and bruised blue-note/Lydian crack recurring across every movement",
                "Golden-seam harmonic chime/bow-rosin grit spotlighting phrase transitions instead of hiding seams",
            ),
            medium_projections={
                "music": "Repeatable human micro-rubato asymmetry, bow-rosin grit, and golden overtone highlights along phrase seams.",
                "visual_art": "Visible fracture seams traced with luminous gold leaf rather than invisible repair.",
                "poetry": "Intentional prosodic stutter or slant-rhyme recurring as a structural signature.",
            },
            aliases=("kintsugi", "golden seam", "systematic imperfection", "systematic error", "wabi-sabi"),
        ),
        StructuralConcept(
            name="bach_cello_suites",
            domain="music",
            granularity="continuous",
            timescale="slow_macro",
            topology="linear_arc",
            density=0.42,
            syncopation=0.30,
            tension=0.68,
            macro_invariants=(
                "Sustain resonant bowed-cello compound polyphony (bass pedal + singing tenor line implied by one voice)",
                "Preserve woody low-mid gravity (65–880 Hz) and natural bow-stroke breathing space",
            ),
            injectable_motifs=(
                "Broken-chord cello prelude arpeggio ascending from open D/C string into singing upper A-string lament",
                "Expressive cello portamento slide and warm bridge-formant vibrato on long cadence holds",
            ),
            medium_projections={
                "music": "Resonant solo bowed cello combining bass gravity, vocal portamento, and compound Baroque arpeggios.",
                "poetry": "Single unadorned voice carrying simultaneous inner bass refrain and upper lyrical line.",
            },
            aliases=("bach cello", "cello suite", "cello suites", "solo cello", "cello"),
        ),
        StructuralConcept(
            name="rachmaninoff_romantic",
            domain="music",
            granularity="continuous",
            timescale="slow_macro",
            topology="linear_arc",
            density=0.72,
            syncopation=0.35,
            tension=0.90,
            macro_invariants=(
                "Build sweeping long-breathed chromatic arcs that surge toward overwhelming emotional peaks before subsiding",
                "Interweave dark inner counter-melodies beneath a soaring cantabile top voice",
            ),
            injectable_motifs=(
                "Lush minor-to-major chromatic suspension swelling across 4 bars into a radiant bell-like climax",
                "Rolling low-register arpeggiated accompaniment lifting a slow singing string melody",
            ),
            medium_projections={
                "music": "Late-romantic sweeping string & piano swells, dark inner counter-lines, and cathartic climaxes.",
            },
            aliases=("rachmaninoff", "late romantic", "romantic strings"),
        ),
        StructuralConcept(
            name="coltrane_sheets",
            domain="music",
            granularity="hierarchical",
            timescale="dual_nested",
            topology="cyclic_loop",
            density=0.84,
            syncopation=0.78,
            tension=0.88,
            macro_invariants=(
                "Anchor deep hypnotic modal pedal drones while upper voices ascend in ecstatic harmonic waves",
                "Escalate harmonic substitution density smoothly without losing spiritual pulse",
            ),
            injectable_motifs=(
                "Rapid cascading 'sheets of sound' modal arpeggio runs strictly over held drone pedals",
                "Major-third cyclic modulation steps lifting tension into luminous modal release",
            ),
            medium_projections={
                "music": "Modal pedal drones supporting dense cascading arpeggio waves and ecstatic spiritual ascent.",
            },
            aliases=("coltrane", "sheets of sound", "modal jazz"),
        ),
        StructuralConcept(
            name="aphex_idm",
            domain="music",
            granularity="discrete_atomic",
            timescale="fast_micro",
            topology="syncopated_grid",
            density=0.78,
            syncopation=0.94,
            tension=0.76,
            macro_invariants=(
                "Juxtapose hyper-intricate micro-sliced percussion grids against fragile, warm, nostalgic ambient harmony",
                "Keep micro-glitch transients razor-crisp so emotional melodic pads remain untouched beneath",
            ),
            injectable_motifs=(
                "Micro-stuttered breakbeat ratchets tucked into offbeat pockets around a gentle lullaby chord",
                "Warm analog tape pitch-drift paired with surgical sub-10ms percussive precision",
            ),
            medium_projections={
                "music": "Fragile warm ambient chords contrasted orthogonally with surgical micro-sliced IDM percussion.",
            },
            aliases=("aphex", "aphex twin", "idm", "glitch ambient"),
        ),
        StructuralConcept(
            name="gothic_cathedral",
            domain="architecture",
            granularity="hierarchical",
            timescale="slow_macro",
            topology="branched_tree",
            density=0.46,
            syncopation=0.18,
            tension=0.66,
            macro_invariants=(
                "Use vast vertical acoustic space and long reverberant decay as an active structural voice",
                "Frame intricate ribbed details inside towering, calm geometric symmetry",
            ),
            injectable_motifs=(
                "Long cathedral stone reverberation tails uniting separate phrases into overlapping harmonic halos",
                "Pointed vertical harmonic voicings opening wide intervals between bass foundation and high overtones",
            ),
            medium_projections={
                "music": "Long cathedral acoustic decay, open fifth/octave vertical voicings, and unhurried stone stillness.",
                "visual_art": "Soaring ribbed vaults casting colored light across deep shadow.",
            },
            aliases=("cathedral", "gothic cathedral", "stone acoustics"),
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
    """Cross-Domain Structural Semantic Composer (`san.visionary`).

    Lightweight, standalone, zero-`san.hasa`-import structural composer supporting:
      - `nested_inject`: lock Base Crystal macro invariants + nest Source motifs behind Context-Gates,
      - `orthogonal_fuse`: fuse 2+ cross-domain structural operators into a target medium,
      - `contrast_peel`: explicitly subtract/peel unwanted motifs from a Base while locking the residual!

    For certified numeric injection on `(X, y)`, prefer `san.hasa.CertifiedResidualInjector`
    (or call `compose_numeric(...)` which lazily imports `san.hasa` on demand).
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

    def _all_aliases_longest_first(self) -> List[Tuple[str, StructuralConcept]]:
        pairs: List[Tuple[str, StructuralConcept]] = []
        for concept in self.library.values():
            for a in (concept.name, concept.name.replace("_", " ")) + concept.aliases:
                al = a.strip().lower()
                if al:
                    pairs.append((al, concept))
        pairs.sort(key=lambda t: -len(t[0]))
        return pairs

    def resolve_concept(self, name_or_phrase: str, *, fallback_domain: str = "custom") -> StructuralConcept:
        """Look up a concept by canonical name, multi-word alias, or close spelling match;
        cleanly constructs an honest custom placeholder concept for unseen user styles."""
        raw = name_or_phrase.strip()
        low = re.sub(r"\s+", " ", raw.lower())
        if low in self.library:
            return self.library[low]

        # 1. Exact or substring match against known aliases (longest match first)
        aliases_sorted = self._all_aliases_longest_first()
        for al, concept in aliases_sorted:
            if al == low or (len(al) >= 4 and al in low):
                return concept

        # 2. Clean spelling-variant fallback (handles e.g. "Yngvie" -> "yngwie", "writiting poetry" -> "poetry")
        alias_keys = [al for al, _ in aliases_sorted]
        close_full = difflib.get_close_matches(low, alias_keys, n=1, cutoff=0.78)
        if close_full:
            for al, concept in aliases_sorted:
                if al == close_full[0]:
                    return concept
        # Word-level close match for short single/two-word phrases
        tokens = [tok for tok in re.findall(r"[a-z]+", low) if len(tok) >= 5]
        for tok in tokens:
            close_tok = difflib.get_close_matches(tok, alias_keys, n=1, cutoff=0.80)
            if close_tok:
                for al, concept in aliases_sorted:
                    if al == close_tok[0]:
                        return concept

        # 3. Honest custom structural stub for unseen concepts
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

    def _split_concept_list(self, text: str) -> List[str]:
        """Split a phrase of 1+ concepts without tearing apart multi-word aliases like 'drum and bass'."""
        protected = text.strip(" ,.")
        placeholders: Dict[str, str] = {}
        # Protect multi-word library aliases containing 'and'/'with' (longest first!)
        for idx_a, (al, _) in enumerate(self._all_aliases_longest_first()):
            if " " in al and re.search(re.escape(al), protected, flags=re.IGNORECASE):
                tok = f"__ALIAS_{idx_a}__"
                protected = re.sub(re.escape(al), tok, protected, flags=re.IGNORECASE)
                placeholders[tok] = al

        # Prefer splitting on explicit 'with' or '+' before falling back to 'and'
        if re.search(r"\s+(?:with|\+)\s+", protected, flags=re.IGNORECASE):
            raw_parts = re.split(r"\s+(?:with|\+)\s+", protected, flags=re.IGNORECASE)
        else:
            raw_parts = re.split(r"\s+(?:and|,)\s+", protected, flags=re.IGNORECASE)

        out: List[str] = []
        for p in raw_parts:
            restored = p.strip(" ,.")
            for tok, orig in placeholders.items():
                restored = restored.replace(tok, orig)
            if restored:
                out.append(restored)
        return out

    def masterpiece_vector(
        self,
        *,
        ordinary: Optional[Any] = None,
        masterpiece: Optional[Any] = None,
    ) -> np.ndarray:
        """Compute the 7D domain-neutral directional vector `v_masterpiece - v_ordinary`
        pointing from ordinary works of an artist toward masterpieces."""
        c_ord = self.library["ordinary_work"] if ordinary is None else (
            ordinary if isinstance(ordinary, StructuralConcept) else self.resolve_concept(str(ordinary))
        )
        c_mp = self.library["masterpiece_archetype"] if masterpiece is None else (
            masterpiece if isinstance(masterpiece, StructuralConcept) else self.resolve_concept(str(masterpiece))
        )
        return c_mp.to_vector() - c_ord.to_vector()

    def kintsugi_vector(
        self,
        base: Optional[Any] = None,
        *,
        crack_strength: float = 0.35,
    ) -> np.ndarray:
        """Compute the 7D **Kintsugi Vector** (`v_kintsugi = b_crack + λ · Π_⊥(b_crack)`):
        a deterministic, non-zero-mean systematic-error + golden-seam signature vector.

        Unlike zero-mean sampling noise (`E[ε] = 0`, which is anonymous and averages out),
        systematic error (`b ≠ 0`) is repeatable across movements — turning an artist's
        consistent imperfection/constraint into an incompressible personal signature
        highlighted with gold strictly along the orthogonal seam."""
        c_kin = self.library["kintsugi"]
        c_ord = self.library["ordinary_work"]
        v_base = (
            self.library["ordinary_work"].to_vector()
            if base is None
            else (base.to_vector() if isinstance(base, StructuralConcept) else self.resolve_concept(str(base)).to_vector())
        )
        # Raw systematic directional fracture away from sterile ordinary symmetry
        b_crack = c_kin.to_vector() - c_ord.to_vector()
        # Orthogonal golden seam component (highlights the crack without flattening base identity!)
        b_norm2 = float(np.dot(v_base, v_base))
        if b_norm2 > 1e-12:
            b_orth = b_crack - (float(np.dot(b_crack, v_base)) / b_norm2) * v_base
        else:
            b_orth = b_crack
        v_kin = 0.45 * b_crack + 0.55 * b_orth
        n_v = float(np.linalg.norm(v_kin))
        if n_v > 1e-12:
            v_kin = v_kin * (float(np.clip(crack_strength, 0.05, 1.5)) * float(np.sqrt(7.0)) / n_v)
        return v_kin

    def speech_to_singing_vector(self, *, strength: float = 1.0) -> np.ndarray:
        """Compute the 7D directional **Speech-to-Singing Vector** `λ · (v_singing - v_spoken_word)`.
        Locks consonant/articulation intelligibility while shifting pitch quantization, vowel sustain,
        breath support, and harmonic tension continuously from speech (λ=0) to singing (λ=1)."""
        return float(strength) * (self.library["singing"].to_vector() - self.library["spoken_word"].to_vector())

    def prose_to_poetry_vector(self, *, strength: float = 1.0) -> np.ndarray:
        """Compute the 7D directional **Prose-to-Poetry Vector** `λ · (v_poetry - v_prose)`.
        Preserves the core semantic truth/imagery spine while compressing expository filler (MDL peel),
        increasing metric syncopation/caesura, and sharpening cadential tension."""
        return float(strength) * (self.library["poetry"].to_vector() - self.library["prose"].to_vector())

    def apply_prose_to_poetry(self, prose: str, *, strength: float = 1.0) -> Dict[str, Any]:
        """Apply the **Prose-to-Poetry Vector** (`λ ∈ [0, 1.2]`) directly to English prose.
        - Locks concrete content nouns/verbs as the semantic invariant spine (zero word salad).
        - Peels bureaucratic filler (MDL compression) and projects clauses onto breath-paced lines
          with caesura pauses and stressed line endings proportional to `strength`."""
        lam = float(np.clip(strength, 0.0, 1.2))
        raw = " ".join(prose.strip().split())
        vec = self.prose_to_poetry_vector(strength=lam)
        if lam < 0.15 or not raw:
            return {
                "strength": round(lam, 2),
                "vector_7d": [round(float(x), 4) for x in vec],
                "compression_ratio": 1.0,
                "output": raw,
            }

        # 1. MDL filler-peeling (scales with λ — preserves every concrete image & verb!)
        text = raw
        if lam >= 0.35:
            text = re.sub(r"\bin order to\b", "to", text, flags=re.IGNORECASE)
            filler_phrases = [
                r"\bit is important to note that\b",
                r"\bthat is to say,?\b",
                r"\bfurthermore,?\b",
                r"\bmoreover,?\b",
                r"\bhowever,?\b",
                r"\btherefore,?\b",
                r"\bessentially,?\b",
                r"\bbasically,?\b",
                r"\bactually,?\b",
                r"\bvery\s+",
                r"\bquite\s+",
                r"\bthat\s+(?=(?:the|a|an|our|their|every|no|all)\b)",
            ]
            for pat in filler_phrases:
                text = re.sub(pat, "", text, flags=re.IGNORECASE)
        if lam >= 0.75:
            # Trim redundant expository hedges while keeping core assertions intact
            for pat in (r"\bwhich\s+is\b", r"\bthere\s+is\s+", r"\bwe\s+can\s+see\s+that\b", r"\bin\s+the\s+end,?\b"):
                text = re.sub(pat, "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s{2,}", " ", text).strip(" ,")

        # 2. Clause & breath-unit segmentation -> line breaks + caesura (scales with λ!)
        # Split on sentence boundaries first, then on rhythmic hinges (;, :, —, ',', conjunctions)
        clauses: List[str] = []
        for sent in re.split(r"(?<=[.!?])\s+", text):
            sent = sent.strip()
            if not sent:
                continue
            if lam >= 0.50:
                sub = re.split(r"\s*(?:[;—]|,\s+(?=(?:and|but|yet|while|until|where|when|though|so|or)\b)|,\s+)", sent)
            else:
                sub = re.split(r"\s*[;—]\s*", sent)
            for s in sub:
                s = s.strip(" ,;.")
                if s:
                    clauses.append(s)

        # Wrap long clauses at rhythmic stress hinges (~5-7 words per poetic line at λ=1.0)
        max_words = max(4, int(round(13 - 7 * min(lam, 1.0))))
        lines: List[str] = []
        stanza_breaks: List[int] = []
        for idx_c, cl in enumerate(clauses):
            words = cl.split()
            while len(words) > max_words + 2:
                # Prefer breaking right before a preposition/conjunction near midpoint
                mid = max(3, min(max_words, len(words) // 2 + 1))
                cut = mid
                for j in range(max(2, mid - 2), min(len(words) - 2, mid + 3)):
                    if words[j].lower() in ("and", "but", "yet", "or", "in", "of", "on", "to", "from", "with", "without", "through", "into", "over", "under", "until", "while"):
                        cut = j
                        break
                lines.append(" ".join(words[:cut]).strip(" ,"))
                words = words[cut:]
            if words:
                lines.append(" ".join(words).strip(" ,"))
            if lam >= 0.85 and len(lines) >= 4 and len(lines) % 4 == 0 and idx_c < len(clauses) - 1:
                stanza_breaks.append(len(lines))

        # 3. Clean capitalization & subtle em-dash caesura at high λ
        formatted: List[str] = []
        for li, ln in enumerate(lines):
            if not ln:
                continue
            ln_out = ln[0].upper() + ln[1:] if len(ln) > 1 else ln.upper()
            if lam >= 0.90 and len(ln_out.split()) >= 5 and "—" not in ln_out:
                w = ln_out.split()
                for j in range(2, len(w) - 1):
                    if w[j].lower() in ("yet", "but", "still", "only", "never"):
                        ln_out = " ".join(w[:j]) + " — " + " ".join(w[j:])
                        break
            formatted.append(ln_out)
            if (li + 1) in stanza_breaks:
                formatted.append("")

        poem = "\n".join(formatted).strip()
        orig_words = max(1, len(raw.split()))
        out_words = len(re.findall(r"\w+", poem))
        return {
            "strength": round(lam, 2),
            "vector_7d": [round(float(x), 4) for x in vec],
            "orthogonality_prose_vs_poetry": round(_cosine_orthogonality(self.library["prose"].to_vector(), self.library["poetry"].to_vector()), 4),
            "compression_ratio": round(out_words / orig_words, 3),
            "line_count": len([x for x in formatted if x]),
            "output": poem,
        }

    def inspiration_vector_retrieve(
        self,
        base: Optional[StructuralConcept],
        *,
        exclude_names: Sequence[str] = (),
        top_k: int = 3,
        prefer_other_domains: bool = True,
    ) -> List[Tuple[StructuralConcept, float]]:
        """Free cross-domain association via the Inspiration Vector: retrieves the `top_k`
        most structurally orthogonal concepts from other areas of the composer's atlas."""
        excl = set(n.lower() for n in exclude_names) | {
            "ordinary_work", "masterpiece_archetype", "prose", "spoken_word", "singing",
        }
        if base is not None:
            excl.add(base.name.lower())
            v_ref = base.to_vector()
            base_dom = base.domain
        else:
            v_ref = self.library["ordinary_work"].to_vector()
            base_dom = "music"

        scored: List[Tuple[float, StructuralConcept]] = []
        for c in self.library.values():
            if c.name.lower() in excl:
                continue
            orth = _cosine_orthogonality(v_ref, c.to_vector())
            # Small bonus when associating across genuinely distinct domains (free cross-domain inspiration!)
            bonus = 0.08 if (prefer_other_domains and c.domain != base_dom) else 0.0
            scored.append((orth + bonus, c))
        scored.sort(key=lambda t: (-t[0], t[1].name))
        out: List[Tuple[StructuralConcept, float]] = []
        for _, c in scored[: max(1, int(top_k))]:
            out.append((c, _cosine_orthogonality(v_ref, c.to_vector())))
        return out

    @staticmethod
    def _extract_directive_metadata(text: str) -> Dict[str, Any]:
        """Extract title ('Call it ...'), max duration ('2 minutes max', '90 seconds'),
        credits ('credit A, B, and C'), masterpiece vector, and inspiration vector flags."""
        low = text.lower()
        title: Optional[str] = None
        m_title = re.search(
            r"(?:call\s+it|titled?|named?)\s+['\"]?([A-Za-z0-9][A-Za-z0-9\s\-':]+?)['\"]?(?:[.,;]|$)",
            text,
            flags=re.IGNORECASE,
        )
        if m_title:
            title = m_title.group(1).strip(" .,'\"")

        max_dur_s: Optional[float] = None
        m_min = re.search(r"(\d+(?:\.\d+)?)\s*(?:minutes?|mins?)\s*(?:max|maximum|or\s+less)?", low)
        m_sec = re.search(r"(\d+(?:\.\d+)?)\s*(?:seconds?|secs?)\s*(?:max|maximum|or\s+less)?", low)
        if m_min:
            max_dur_s = float(m_min.group(1)) * 60.0
        elif m_sec:
            max_dur_s = float(m_sec.group(1))

        credits: List[str] = []
        m_cred = re.search(r"credits?\s+(.+?)(?:\s+where\s+relevant|[.!]|$)", text, flags=re.IGNORECASE)
        if m_cred:
            raw_c = m_cred.group(1).strip(" ,.")
            parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", raw_c, flags=re.IGNORECASE)
            credits = [p.strip(" ,.") for p in parts if p.strip(" ,.")]

        use_masterpiece = ("masterpiece vector" in low) or ("towards masterpieces" in low) or ("compose your first masterpiece" in low)
        use_inspiration = ("inspiration vector" in low) or ("associate freely" in low)
        use_kintsugi = ("kintsugi" in low) or ("systematic error" in low) or ("systematic imperfection" in low) or ("golden seam" in low)
        return {
            "title": title,
            "max_duration_s": max_dur_s,
            "credits": credits,
            "use_masterpiece_vector": use_masterpiece,
            "use_inspiration_vector": use_inspiration,
            "use_kintsugi_vector": use_kintsugi,
        }

    def parse_instruction(self, instruction: str) -> Dict[str, Any]:
        """Parse natural-language composition directives cleanly (order-invariant across multi-word aliases!):
          - 'Inject Yngwie into Moore guitar solo, nested'
          - 'Combine drum and bass with pointillism for poetry'
          - 'Peel baroque shred from Yngwie' / 'Gary Moore without blues bends'
          - 'Compose your first masterpiece, use masterpiece vector ... Call it ... credit ...'
        """
        text = instruction.strip()
        low = text.lower()
        meta = self._extract_directive_metadata(text)

        # Pattern 0: Free / Vector Masterpiece Composition ("Compose ... masterpiece / inspiration / kintsugi vector")
        if meta["use_masterpiece_vector"] or meta["use_inspiration_vector"] or meta["use_kintsugi_vector"]:
            # Resolve any explicitly mentioned library concepts + credited concepts
            mentioned: List[StructuralConcept] = []
            seen_n: set[str] = set()
            for cr in meta["credits"]:
                cc = self.resolve_concept(cr)
                if cc.name not in seen_n:
                    seen_n.add(cc.name)
                    mentioned.append(cc)
            for al, cc in self._all_aliases_longest_first():
                if cc.name in ("ordinary_work", "masterpiece_archetype") or cc.name in seen_n:
                    continue
                if len(al) >= 5 and al in low:
                    seen_n.add(cc.name)
                    mentioned.append(cc)
            if "cello" in low:
                base_c = self.library["bach_cello_suites"]
            elif any(k in low for k in ("guitar", "solo", "song", "music", "compose")):
                base_c = self.library["gary_moore_solo"]
            else:
                base_c = mentioned[0] if mentioned else self.library["ordinary_work"]
            if base_c.name in seen_n:
                mentioned = [c for c in mentioned if c.name != base_c.name]
            t_med = self._infer_target_medium("music" if ("minute" in low or "compose" in low) else None, base_c, mentioned)
            return {
                "mode": "vector_compose",
                "base": base_c,
                "injected": mentioned,
                "target_medium": t_med,
                **meta,
            }

        # Pattern 1: Contrast-Peel ("Peel/Subtract/Remove <X> from <Y> [for <M>]")
        m_peel = re.search(
            r"(?:peel|subtract|strip|remove)\s+(.+?)\s+(?:from|out\s+of)\s+(.+?)(?:\s+for\s+(.+?))?\s*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_peel:
            peel_raw = m_peel.group(1).strip(" ,.")
            base_raw = m_peel.group(2).strip(" ,.")
            med_raw = m_peel.group(3).strip(" ,.") if m_peel.group(3) else None
            base_c = self.resolve_concept(base_raw)
            peel_list = [self.resolve_concept(p) for p in self._split_concept_list(peel_raw)]
            return {
                "mode": "contrast_peel",
                "base": base_c,
                "injected": peel_list,
                "target_medium": self._infer_target_medium(med_raw, base_c, peel_list),
                **meta,
            }

        # Pattern 1b: "<Base> without <Peel> [for <M>]"
        m_wo = re.search(
            r"(.+?)\s+without\s+(.+?)(?:\s+for\s+(.+?))?\s*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_wo:
            base_c = self.resolve_concept(m_wo.group(1).strip(" ,."))
            peel_list = [self.resolve_concept(p) for p in self._split_concept_list(m_wo.group(2).strip(" ,."))]
            med_raw = m_wo.group(3).strip(" ,.") if m_wo.group(3) else None
            return {
                "mode": "contrast_peel",
                "base": base_c,
                "injected": peel_list,
                "target_medium": self._infer_target_medium(med_raw, base_c, peel_list),
                **meta,
            }

        # Pattern 2: "Inject <A> into <B> [for <M>] [, nested]"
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
            inj_list = [self.resolve_concept(p) for p in self._split_concept_list(src_raw)]
            return {
                "mode": "nested_inject",
                "base": base_c,
                "injected": inj_list,
                "target_medium": self._infer_target_medium(med_raw, base_c, inj_list),
                **meta,
            }

        # Pattern 3: "Combine/Fuse/Merge/Blend <sources...> [for/into/to write <M>]"
        m_comb = re.search(
            r"(?:combine|fuse|merge|blend)\s+(.+?)(?:\s+(?:for|into|to\s+make|to\s+write)\s+(.+?))?(?:,\s*nested|\s+nested)?\s*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_comb:
            body_raw = m_comb.group(1).strip(" ,.")
            med_raw = m_comb.group(2).strip(" ,.") if m_comb.group(2) else None
            parts = self._split_concept_list(body_raw)
            inj_list = [self.resolve_concept(p) for p in parts]
            return {
                "mode": "nested_inject" if "nested" in low else "orthogonal_fuse",
                "base": None,
                "injected": inj_list,
                "target_medium": self._infer_target_medium(med_raw, None, inj_list),
                **meta,
            }

        # Fallback: split cleanly while preserving multi-word aliases
        parts = self._split_concept_list(text)
        concepts = [self.resolve_concept(p) for p in parts[:3]] if parts else [self.resolve_concept(text)]
        mode = "nested_inject" if ("nested" in low and len(concepts) >= 2) else "orthogonal_fuse"
        base_c = concepts[0] if (mode == "nested_inject" and len(concepts) >= 2) else None
        inj = concepts[1:] if base_c is not None else concepts
        return {
            "mode": mode,
            "base": base_c,
            "injected": inj,
            "target_medium": self._infer_target_medium(None, base_c, inj),
            **meta,
        }

    def _infer_target_medium(
        self,
        explicit_medium: Optional[str],
        base: Optional[StructuralConcept],
        sources: Sequence[StructuralConcept],
    ) -> str:
        if explicit_medium:
            low = explicit_medium.lower().strip()
            # Direct keyword match or fuzzy match against known media words
            med_keywords = {
                "poetry": ("poet", "poem", "verse", "haiku", "poetry"),
                "music": ("guitar", "solo", "music", "song", "track", "melody"),
                "visual_art": ("paint", "visual", "image", "art"),
                "science": ("code", "algo", "science", "bio", "dna", "protein"),
            }
            for med_name, kws in med_keywords.items():
                if any(k in low for k in kws):
                    return med_name
            # Clean fuzzy token fallback (e.g. slight typos like "writiting poetry" or "poetri")
            all_kw = [(k, m) for m, kws in med_keywords.items() for k in kws]
            for tok in re.findall(r"[a-z]+", low):
                hit = difflib.get_close_matches(tok, [k for k, _ in all_kw], n=1, cutoff=0.78)
                if hit:
                    for k, m in all_kw:
                        if k == hit[0]:
                            return m
            return low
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
                rule = (
                    f"Strip '{b.name}' ({b.granularity}) artifacts while reinforcing '{a.name}' ({a.granularity}) continuity."
                    if mode == "contrast_peel"
                    else f"Separate scales: keep '{a.name}' ({a.granularity}) on the macro structural envelope, "
                    f"and nest '{b.name}' ({b.granularity}) strictly inside micro-detail / transitional slots."
                )
                conflicts.append(
                    ConflictResolution(
                        axis="granularity",
                        concept_a=a.name,
                        value_a=a.granularity,
                        concept_b=b.name,
                        value_b=b.granularity,
                        resolution_rule=rule,
                    )
                )
            if a.timescale != b.timescale and {a.timescale, b.timescale} == {"slow_macro", "fast_micro"}:
                rule = (
                    f"Peel '{b.name}' ({b.timescale}) bursts completely, retaining only '{a.name}' ({a.timescale}) pacing."
                    if mode == "contrast_peel"
                    else f"Nested two-speed hierarchy: '{a.name}' anchors the slow macro cadence while "
                    f"'{b.name}' fires in fast micro-bursts strictly inside residual/turnaround windows."
                )
                conflicts.append(
                    ConflictResolution(
                        axis="timescale",
                        concept_a=a.name,
                        value_a=a.timescale,
                        concept_b=b.name,
                        value_b=b.timescale,
                        resolution_rule=rule,
                    )
                )
            if abs(a.density - b.density) >= 0.45:
                sparse_c, dense_c = (a, b) if a.density < b.density else (b, a)
                rule = (
                    f"Enforce sparse residual density matching '{a.name}' by excising '{b.name}' clutter."
                    if mode == "contrast_peel"
                    else f"Context-gate '{dense_c.name}' so high-density bursts appear ONLY at gated peaks "
                    f"or turnarounds, preserving '{sparse_c.name}' breathing room everywhere else."
                )
                conflicts.append(
                    ConflictResolution(
                        axis="density",
                        concept_a=sparse_c.name,
                        value_a=f"sparse ({sparse_c.density:.2f})",
                        concept_b=dense_c.name,
                        value_b=f"dense ({dense_c.density:.2f})",
                        resolution_rule=rule,
                    )
                )
        return conflicts

    def compose(
        self,
        instruction: Optional[str] = None,
        *,
        base: Optional[Any] = None,
        inject: Sequence[Any] = (),
        target_medium: Optional[str] = None,
        mode: str = "auto",
        context_gate: Optional[str] = None,
        use_masterpiece_vector: Optional[bool] = None,
        use_inspiration_vector: Optional[bool] = None,
        use_kintsugi_vector: Optional[bool] = None,
        inspiration_top_k: int = 3,
        title: Optional[str] = None,
        max_duration_s: Optional[float] = None,
        credits: Optional[Sequence[str]] = None,
        llm_fn: Optional[Callable[[str], str]] = None,
    ) -> CompositionBlueprint:
        """Build a clean cross-domain structural `CompositionBlueprint` (`has_formal_guarantee=False`)."""
        parsed_meta: Dict[str, Any] = {}
        if instruction is not None and base is None and not inject:
            parsed = self.parse_instruction(instruction)
            base = parsed["base"]
            inject = parsed["injected"]
            if target_medium is None:
                target_medium = parsed["target_medium"]
            if mode == "auto":
                mode = parsed["mode"]
            parsed_meta = parsed
        elif instruction is not None:
            parsed_meta = self._extract_directive_metadata(instruction)

        eff_title = title if title is not None else parsed_meta.get("title")
        eff_max_dur = max_duration_s if max_duration_s is not None else parsed_meta.get("max_duration_s")
        eff_credits = list(credits) if credits is not None else list(parsed_meta.get("credits", []))
        eff_mp = bool(parsed_meta.get("use_masterpiece_vector", False)) if use_masterpiece_vector is None else bool(use_masterpiece_vector)
        eff_insp = bool(parsed_meta.get("use_inspiration_vector", False)) if use_inspiration_vector is None else bool(use_inspiration_vector)
        eff_kin = bool(parsed_meta.get("use_kintsugi_vector", False)) if use_kintsugi_vector is None else bool(use_kintsugi_vector)

        instruction_str = instruction or ""
        base_c: Optional[StructuralConcept] = None
        if base is not None:
            base_c = base if isinstance(base, StructuralConcept) else self.resolve_concept(str(base))
        inj_cs: List[StructuralConcept] = [
            c if isinstance(c, StructuralConcept) else self.resolve_concept(str(c)) for c in inject
        ]
        if base_c is None and not inj_cs:
            raise ValueError("Provide `instruction`, or at least one of `base` / `inject`.")

        # Free cross-domain association via the Inspiration Vector!
        insp_pairs: List[Tuple[str, float]] = []
        if eff_insp:
            existing_names = ([base_c.name] if base_c is not None else []) + [c.name for c in inj_cs]
            retrieved = self.inspiration_vector_retrieve(base_c, exclude_names=existing_names, top_k=inspiration_top_k)
            for rc, orth_v in retrieved:
                inj_cs.append(rc)
                insp_pairs.append((rc.name, orth_v))

        eff_mode = mode
        if eff_mode == "auto":
            if eff_mp or eff_insp or eff_kin:
                eff_mode = "vector_compose"
            else:
                eff_mode = "nested_inject" if (base_c is not None and len(inj_cs) >= 1) else "orthogonal_fuse"
        if eff_mode not in ("nested_inject", "orthogonal_fuse", "contrast_peel", "vector_compose"):
            raise ValueError(f"Unsupported mode {eff_mode!r}; use 'nested_inject', 'orthogonal_fuse', 'contrast_peel', or 'vector_compose'.")

        eff_medium = self._infer_target_medium(target_medium, base_c, inj_cs)
        all_concepts = ([base_c] if base_c is not None else []) + inj_cs

        # Compute 7D target structural vector (+ Masterpiece Vector + Kintsugi Systematic-Error Vector!)
        v_base = base_c.to_vector() if base_c is not None else np.mean([c.to_vector() for c in inj_cs], axis=0)
        mp_shift_vec: Optional[np.ndarray] = None
        kin_shift_vec: Optional[np.ndarray] = None
        v_acc = v_base.copy()
        if eff_mp:
            mp_shift_vec = self.masterpiece_vector()
            v_acc = v_acc + 0.65 * mp_shift_vec
        if eff_kin:
            kin_shift_vec = self.kintsugi_vector(base=base_c)
            v_acc = v_acc + kin_shift_vec
        v_target = np.clip(v_acc, -1.0, 1.0)

        # Pairwise domain-neutral structural orthogonality (7D vector: 1 - |cos|)
        orth_scores: List[float] = []
        for i in range(len(all_concepts)):
            for j in range(i + 1, len(all_concepts)):
                orth_scores.append(_cosine_orthogonality(all_concepts[i].to_vector(), all_concepts[j].to_vector()))
        orth_score = float(np.mean(orth_scores)) if orth_scores else 0.0
        redundant_warning = (len(all_concepts) >= 2) and (orth_score < 0.12)

        conflicts = self._detect_and_resolve_conflicts(all_concepts, mode=eff_mode)

        # 1. Locked Crystal Invariants + 2. Mode-specific Operators + 3. Context-Gates
        locked: List[str] = []
        op_rules: List[str] = []
        gates: List[str] = []

        if eff_mode == "contrast_peel":
            target_base = base_c or (inj_cs[0] if inj_cs else None)
            peel_sources = inj_cs if base_c is not None else inj_cs[1:]
            if target_base is not None:
                locked.extend(
                    f"[residual:{target_base.name}] Retain core invariant after peeling: {inv}"
                    for inv in target_base.macro_invariants
                )
                if not locked:
                    locked.append(f"[residual:{target_base.name}] Preserve orthogonal residual identity of '{target_base.name}'.")
            for c in peel_sources:
                if c.injectable_motifs:
                    for motif in c.injectable_motifs:
                        op_rules.append(
                            f"PEEL / SUBTRACT [{c.name}]: remove '{motif}' completely from the output."
                        )
                else:
                    op_rules.append(f"PEEL / SUBTRACT [{c.name}]: remove all signature clichés and patterns of '{c.name}'.")
            gates.append(
                context_gate
                or (
                    "Peel gate = ACTIVE everywhere: reject any candidate motif matching the subtracted "
                    f"source(s) {[c.name for c in peel_sources]}, keeping strictly the orthogonal complement."
                )
            )
        else:
            if base_c is not None:
                locked.extend(base_c.macro_invariants)
            else:
                for c in inj_cs:
                    if c.macro_invariants:
                        locked.append(f"[{c.name}] {c.macro_invariants[0]}")
                med_c = self.library.get(eff_medium)
                if med_c is not None:
                    locked.extend(f"[target:{eff_medium}] {inv}" for inv in med_c.macro_invariants)

            if eff_mp:
                locked.extend(self.library["masterpiece_archetype"].macro_invariants)
                op_rules.append(
                    "MASTERPIECE VECTOR (v_masterpiece - v_ordinary): amplify macro-to-micro dynamic contrast, "
                    "sharpen tension-release arc, eliminate redundant filler, and earn a climactic liberation turn."
                )
            if eff_kin:
                locked.extend(self.library["kintsugi"].macro_invariants)
                op_rules.append(
                    "KINTSUGI VECTOR (systematic error b != 0 + golden seam Π_⊥(b)): preserve a consistent, repeatable "
                    "human asymmetry (micro-rubato lag, bruised harmonic inflection, bow-rosin grit) and spotlight seams "
                    "with luminous golden overtones instead of averaging flaws away to sterile perfection."
                )

            for c in inj_cs:
                for motif in c.injectable_motifs:
                    if base_c is not None:
                        op_rules.append(
                            f"Orthogonally nest [{c.name}] '{motif}' inside residual/transitional slots of [{base_c.name}] "
                            f"without altering [{base_c.name}]'s macro target landmarks."
                        )
                    else:
                        op_rules.append(f"Inject [{c.name}] structural operator: {motif}")

            if context_gate:
                gates.append(f"Active gate: {context_gate}")
            elif eff_mode in ("nested_inject", "vector_compose") and base_c is not None:
                gates.append(
                    f"Gate injected bursts to transitional windows (e.g., bar turnarounds, cadence approaches, "
                    f"or climax peaks) — keep gate = 0 during sustained [{base_c.name}] core statements."
                )
            else:
                gates.append(
                    "Gate high-density / high-syncopation bursts into distinct rhythmic pockets separated by "
                    "clear low-density anchors so macro coherence survives."
                )

        # 4. Target-Medium Projections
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

        # 5. GIGO Anti-Slop Coherence Checks
        gigo_checks = [
            f"Target intelligibility: output MUST remain natively coherent as '{eff_medium}' (zero word-salad / random noise).",
        ]
        if eff_max_dur is not None:
            gigo_checks.append(f"Duration constraint: total rendered length MUST satisfy <= {eff_max_dur:.1f}s.")
        if eff_credits:
            gigo_checks.append(f"Attribution check: explicitly honor and credit {', '.join(eff_credits)}.")
        if eff_mode == "contrast_peel":
            peel_names = [c.name for c in (inj_cs if base_c is not None else inj_cs[1:])]
            gigo_checks.append(
                f"Subtraction audit: verify ZERO peeled motifs from {peel_names} leak into the final output, "
                "while the residual base remains recognizable."
            )
        else:
            gigo_checks.append(
                "Orthogonality check: every source concept must remain individually recognizable on its assigned scale without cancelling another source."
            )
            if base_c is not None:
                gigo_checks.append(
                    f"Crystal preservation check: stripping the injected micro-motifs must still leave the intact macro skeleton of '{base_c.name}'."
                )
        if redundant_warning:
            gigo_checks.append(
                "WARNING (low structural orthogonality < 0.12): selected concepts overlap heavily; differentiate along an explicit contrast axis."
            )

        op_header = "2. CONTRAST-PEEL SUBTRACTION OPERATORS:" if eff_mode == "contrast_peel" else "2. ORTHOGONAL NESTED INJECTION & VECTOR OPERATORS:"
        header_meta = f"MODE: {eff_mode} | TARGET MEDIUM: {eff_medium} | ORTHOGONALITY: {orth_score:.2f} | FORMAL GUARANTEE: False (heuristic)"
        if eff_title:
            header_meta = f"TITLE: {eff_title} | " + header_meta
        if eff_max_dur is not None:
            header_meta += f" | MAX DURATION: {eff_max_dur:.0f}s"

        prompt_lines = [
            f"TASK: {instruction_str or f'{eff_mode} into {eff_medium}'}",
            header_meta,
            "",
            "1. LOCKED MACRO CRYSTAL INVARIANTS (do NOT overwrite):",
            *[f"   - {x}" for x in locked],
            "",
            op_header,
            *[f"   - {x}" for x in op_rules],
            "",
            "3. CONTEXT-GATES:",
            *[f"   - {x}" for x in gates],
        ]
        if conflicts:
            prompt_lines.extend([
                "",
                "4. RESOLVED STRUCTURAL CONFLICTS:",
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
        if eff_credits:
            prompt_lines.extend(["", f"CREDITS: {', '.join(eff_credits)}"])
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
            nested_injection_rules=op_rules,
            context_gates=gates,
            target_projections=projections,
            gigo_coherence_checks=gigo_checks,
            structured_prompt=structured_prompt,
            title=eff_title,
            max_duration_s=eff_max_dur,
            credits=eff_credits,
            masterpiece_vector_applied=eff_mp,
            masterpiece_shift_7d=None if mp_shift_vec is None else [round(float(x), 4) for x in mp_shift_vec],
            kintsugi_vector_applied=eff_kin,
            kintsugi_shift_7d=None if kin_shift_vec is None else [round(float(x), 4) for x in kin_shift_vec],
            inspiration_associations=insp_pairs,
            target_vector_7d=[round(float(x), 4) for x in v_target],
            has_formal_guarantee=False,
            guarantee_tier="structural_heuristic_no_fwer",
            guarantee_summary=(
                "Cross-domain semantic composition: structural orthogonality & conflict nesting audited; "
                "NO statistical FWER/MDL guarantee (no numeric target y)."
            ),
            rendered_output=rendered,
        )

    def compose_numeric(
        self,
        X: Optional[np.ndarray],
        y: Optional[np.ndarray],
        *,
        base_pred: Optional[np.ndarray] = None,
        base_predictor: Any = None,
        prior_weights: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        fp_tolerance: float = 0.05,
        max_common_terms: int = 24,
        max_context_gates: int = 12,
        max_dormant_recoveries: int = 24,
        seed: int = 2027,
    ) -> Any:
        """Thin lazy convenience bridge to `san.hasa.inject_certified_residual(...)`.

        Imports `san.hasa` strictly inside this method so `san.visionary` stays 100% decoupled.
        Returns a fitted `CertifiedResidualInjector` (`san.core.Predictor` with `has_formal_guarantee=True`).
        """
        if X is None or y is None:
            raise ValueError(
                "compose_numeric() requires BOTH `X` and `y`. "
                "Pass both for certified numeric injection, or use compose(instruction=...) for semantic composition."
            )
        from san.hasa.certified_injector import inject_certified_residual

        return inject_certified_residual(
            X,
            y,
            base_pred=base_pred,
            base_predictor=base_predictor,
            prior_weights=prior_weights,
            groups=groups,
            feature_names=feature_names,
            fp_tolerance=fp_tolerance,
            max_common_terms=max_common_terms,
            max_context_gates=max_context_gates,
            max_dormant_recoveries=max_dormant_recoveries,
            seed=seed,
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
