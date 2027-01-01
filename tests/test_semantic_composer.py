"""Comprehensive verification tests for decoupled `SemanticComposer` (`san.visionary`)
and `CertifiedResidualInjector` / `inject_certified_residual` (`san.hasa`).

Verifies every architectural and regression requirement:
  1. Strict module decoupling (subprocess isolation: `import san.visionary` NEVER imports `san.hasa` or `torch`).
  2. SemanticComposer modes & bug fixes:
       - "Inject Yngvie into Moore guitar solo, nested" (fuzzy spelling match without hardcoded typos!),
       - "Combine drum and bass with pointillism for poetry" (reversed order with multi-word alias!),
       - "Peel Yngwie from Gary Moore" / "Peel baroque shred from Yngwie" (`contrast_peel` emits genuine subtraction rules!),
       - Domain-neutral 7D structural vector (no arbitrary music/visual_art bias!).
  3. Certified numeric injector (`san.hasa.CertifiedResidualInjector` + `inject_certified_residual`):
       - Implements `san.core.Predictor` (returns `san.core.Prediction`) and `san.core.HasRules` (`get_rules()`),
       - Scale-invariant cosine orthogonality (`|cos(f_base_c, Δf_orth)| < 1e-10`),
       - Does NOT label arbitrary datasets `"biophysics"`,
       - Recovers PWM500 (`R² > 0.96`), boosts base predictor (`+0.10 R²`), and rejects pure noise with zero damage,
       - `SemanticComposer.compose_numeric(X=..., y=None)` raises a clear `ValueError`.
"""
from __future__ import annotations

import subprocess
import sys
import numpy as np
import pytest

from san.core import HasRules, Prediction, Predictor
from san.hasa import (
    CertifiedResidualInjector,
    inject_certified_residual,
    make_pwm500_long_tail_benchmark,
)
from san.visionary import SemanticComposer, StructuralConcept


def test_san_visionary_import_is_strictly_decoupled_from_san_hasa_and_torch():
    """Subprocess isolation check: `import san.visionary` MUST NOT pull in `san.hasa` or `torch`."""
    code = (
        "import sys; import san.visionary; "
        "from san.visionary import SemanticComposer; "
        "bp = SemanticComposer().compose('Combine drum and bass with pointillism for poetry'); "
        "assert 'san.hasa' not in sys.modules, f'Unexpected san.hasa import: {[k for k in sys.modules if k.startswith(\"san.hasa\")]}'; "
        "assert 'torch' not in sys.modules; "
        "assert bp.has_formal_guarantee is False; "
        "print('DECOUPLED_OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Subprocess decoupling check failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "DECOUPLED_OK" in res.stdout


def test_semantic_composer_yngwie_into_moore_nested():
    comp = SemanticComposer()
    bp = comp.compose("Inject Yngvie into Moore guitar solo, nested")

    assert bp.mode == "nested_inject"
    assert bp.base_concept is not None and bp.base_concept.name == "gary_moore_solo"
    assert len(bp.injected_concepts) == 1 and bp.injected_concepts[0].name == "yngwie_malmsteen"
    assert bp.target_medium == "music"
    assert bp.has_formal_guarantee is False
    assert bp.guarantee_tier == "structural_heuristic_no_fwer"
    assert bp.orthogonality_score > 0.25
    conflict_axes = {c.axis for c in bp.conflicts}
    assert {"granularity", "timescale", "density"}.issubset(conflict_axes)
    assert len(bp.locked_crystal_invariants) >= 2
    assert len(bp.context_gates) >= 1
    assert "FORMAL GUARANTEE: False" in bp.structured_prompt
    assert bp.rendered_output is None
    # Blueprint stays cleanly decoupled from numeric fields
    assert not hasattr(bp, "numeric_injector")


def test_semantic_composer_reversed_order_multiword_alias_and_spelling_tolerance():
    """Reversed order 'Combine drum and bass with pointillism for poetry' MUST NOT split 'drum and bass' on 'and'."""
    comp = SemanticComposer()
    bp_rev = comp.compose("Combine drum and bass with pointillism for poetry")
    bp_fwd = comp.compose("Combine pointillism with drum and bass for poetry")

    assert bp_rev.mode == "orthogonal_fuse"
    assert bp_rev.target_medium == "poetry"
    assert {c.name for c in bp_rev.injected_concepts} == {"drum_and_bass", "pointillism"}
    assert {c.name for c in bp_fwd.injected_concepts} == {"drum_and_bass", "pointillism"}
    assert abs(bp_rev.orthogonality_score - bp_fwd.orthogonality_score) < 1e-12

    # Minor spelling variants still resolve cleanly without hardcoded typo aliases
    bp_typo = comp.compose("combine pointillism with drum and bass for writiting poetry")
    assert bp_typo.target_medium == "poetry"
    assert {c.name for c in bp_typo.injected_concepts} == {"drum_and_bass", "pointillism"}


def test_semantic_composer_contrast_peel_emits_genuine_subtraction_rules():
    """'Peel X from Y' MUST enter `contrast_peel` mode and emit explicit subtraction/peeling rules."""
    comp = SemanticComposer()
    bp = comp.compose("Peel Yngwie from Gary Moore")

    assert bp.mode == "contrast_peel"
    assert bp.base_concept is not None and bp.base_concept.name == "gary_moore_solo"
    assert len(bp.injected_concepts) == 1 and bp.injected_concepts[0].name == "yngwie_malmsteen"
    assert bp.has_formal_guarantee is False
    assert all("PEEL / SUBTRACT" in r for r in bp.nested_injection_rules)
    assert not any("Inject [" in r for r in bp.nested_injection_rules)
    assert any("[residual:gary_moore_solo]" in inv for inv in bp.locked_crystal_invariants)
    assert any("Subtraction audit" in g for g in bp.gigo_coherence_checks)
    assert "CONTRAST-PEEL SUBTRACTION OPERATORS" in bp.structured_prompt

    # Also test arbitrary unseen X/Y ("Peel ornament from brutalism")
    bp2 = comp.compose("Peel ornament from brutalism")
    assert bp2.mode == "contrast_peel"
    assert bp2.base_concept is not None and bp2.base_concept.name == "brutalism"
    assert bp2.injected_concepts[0].name == "ornament"
    assert any("PEEL / SUBTRACT" in r for r in bp2.nested_injection_rules)


def test_structural_concept_vector_is_domain_neutral():
    """Two concepts with identical structural axes in different domains MUST have identical 7D vectors."""
    c_music = StructuralConcept(
        name="a", domain="music", granularity="continuous", timescale="slow_macro",
        topology="linear_arc", density=0.4, syncopation=0.2, tension=0.6,
    )
    c_art = StructuralConcept(
        name="b", domain="visual_art", granularity="continuous", timescale="slow_macro",
        topology="linear_arc", density=0.4, syncopation=0.2, tension=0.6,
    )
    v1, v2 = c_music.to_vector(), c_art.to_vector()
    assert len(v1) == 7
    np.testing.assert_allclose(v1, v2, atol=1e-12)


def test_compose_numeric_requires_both_X_and_y():
    comp = SemanticComposer()
    X_dummy = np.zeros((50, 4))
    y_dummy = np.zeros(50)
    with pytest.raises(ValueError, match="BOTH `X` and `y`"):
        comp.compose_numeric(X=X_dummy, y=None)
    with pytest.raises(ValueError, match="BOTH `X` and `y`"):
        comp.compose_numeric(X=None, y=y_dummy)


def test_certified_residual_injector_predictor_contract_scale_invariant_and_zero_damage():
    """Verify `CertifiedResidualInjector` / `inject_certified_residual`:
      - implements `san.core.Predictor` (returns `san.core.Prediction`) & `HasRules`,
      - scale-invariant cosine orthogonality (`|cos| < 1e-10`) even when base_pred is scaled by 1e4!,
      - never hardcodes 'biophysics' on arbitrary datasets,
      - recovers PWM500 (`R² > 0.96`), boosts base predictor, and rejects pure noise with zero damage.
    """
    data = make_pwm500_long_tail_benchmark(n_samples=1200, n_pwms=500, noise_std=0.25, seed=2027)
    X_tr, y_tr = data["X"][:960], data["y_noisy"][:960]
    X_te, y_te = data["X"][960:], data["y_clean"][960:]
    fnames = [f"PWM_{i}" for i in range(500)]

    # 1. Direct certified fit via 2-line API
    inj = inject_certified_residual(X_tr, y_tr, feature_names=fnames, fp_tolerance=0.05, seed=2027)
    assert isinstance(inj, Predictor)
    assert isinstance(inj, HasRules)
    assert inj.has_formal_guarantee is True
    assert inj.guarantee_tier == "lean_mdl_fwer_pfer"
    assert inj.report_ is not None and inj.report_.stabilizer_report.mdl_monotone_ok is True
    assert "biophysics" not in str(inj.report_.to_dict()).lower()

    pred = inj.predict(X_te)
    assert isinstance(pred, Prediction)
    assert pred.metadata["has_formal_guarantee"] is True
    r2_te = float(1.0 - np.mean((y_te - pred.mean) ** 2) / np.var(y_te))
    assert r2_te > 0.96
    assert any("PWM_" in term for term in inj.explain_terms())
    rules = inj.get_rules()
    assert len(rules) >= 15

    # 2. Scale-invariant affine-orthogonal nested injection into an existing base_pred (scaled 1000x!)
    scale_f = 1000.0
    base_tr = scale_f * (X_tr[:, :6] @ np.array([2.4, -2.1, 1.9, -1.7, 1.6, -1.5]))
    base_te = scale_f * (X_te[:, :6] @ np.array([2.4, -2.1, 1.9, -1.7, 1.6, -1.5]))
    y_tr_s = scale_f * y_tr
    y_te_s = scale_f * y_te
    r2_base = float(1.0 - np.mean((y_te_s - base_te) ** 2) / np.var(y_te_s))

    inj_nest = SemanticComposer().compose_numeric(
        X=X_tr,
        y=y_tr_s,
        base_pred=base_tr,
        feature_names=fnames,
        fp_tolerance=0.05,
        seed=2027,
    )
    assert isinstance(inj_nest, CertifiedResidualInjector)
    assert inj_nest.has_formal_guarantee is True
    assert inj_nest.report_ is not None
    assert inj_nest.report_.base_injection_accepted is True
    assert inj_nest.report_.base_orth_cosine < 1e-10  # Scale-invariant even at 1000x scale!
    assert inj_nest.report_.orthogonality_score > 0.999999
    pred_nest = inj_nest.predict(X_te, base_pred=base_te)
    assert isinstance(pred_nest, Prediction)
    r2_nest = float(1.0 - np.mean((y_te_s - pred_nest.mean) ** 2) / np.var(y_te_s))
    assert r2_nest > r2_base + 0.10

    # 3. Pure-noise candidate features injected into base_pred -> zero-damage rejection!
    rng = np.random.default_rng(777)
    X_noise_tr = rng.normal(0.0, 1.0, size=(len(X_tr), 40))
    X_noise_te = rng.normal(0.0, 1.0, size=(len(X_te), 40))
    inj_noise = inject_certified_residual(
        X_noise_tr,
        y_tr,
        base_pred=base_tr / scale_f,
        fp_tolerance=0.05,
        seed=777,
    )
    assert inj_noise.has_formal_guarantee is True
    assert inj_noise.report_ is not None and inj_noise.report_.base_injection_accepted is False
    pred_noise = inj_noise.predict(X_noise_te, base_pred=base_te / scale_f)
    np.testing.assert_allclose(pred_noise.mean, base_te / scale_f, atol=1e-12)


def test_semantic_composer_masterpiece_and_inspiration_vectors_directive():
    """Verify masterpiece vector (`v_masterpiece - v_ordinary`), free cross-domain inspiration
    vector retrieval, metadata directives (title, max duration, credits), and scientific concepts."""
    comp = SemanticComposer()
    prompt = (
        "Compose your first masterpiece, use masterpiece vector that points from ordinary works "
        "of the same artist towards masterpieces. Call it Information wants to be free. "
        "Short 2 minutes max. Associate freely to take inspiration using the inspiration vector "
        "from other areas that you know, credit Autoseed and Hierarchical Self Abstractors, "
        "and Splintered Hyperspheres where relevant"
    )
    bp = comp.compose(prompt)

    assert bp.mode == "vector_compose"
    assert bp.title == "Information wants to be free"
    assert bp.max_duration_s == 120.0
    assert bp.credits == [
        "Autoseed",
        "Hierarchical Self Abstractors",
        "Splintered Hyperspheres",
    ]
    assert bp.masterpiece_vector_applied is True
    assert bp.masterpiece_shift_7d is not None and len(bp.masterpiece_shift_7d) == 7
    assert bp.target_vector_7d is not None and len(bp.target_vector_7d) == 7
    # Free cross-domain inspiration retrieval MUST attach orthogonal external concepts
    assert len(bp.inspiration_associations) >= 2
    insp_names = {name for name, _ in bp.inspiration_associations}
    assert any(n in insp_names for n in ("drum_and_bass", "pointillism", "poetry", "architecture", "biophysics"))
    # Credited scientific concepts MUST be present in the structural injection list
    inj_names = {c.name for c in bp.injected_concepts}
    assert {"autoseed", "hierarchical_self_abstractor", "splintered_hyperspheres"}.issubset(inj_names)
    assert bp.orthogonality_score > 0.35
    assert bp.has_formal_guarantee is False
    assert "TITLE: Information wants to be free" in bp.structured_prompt
    assert "MAX DURATION: 120s" in bp.structured_prompt
    assert "CREDITS: Autoseed, Hierarchical Self Abstractors, Splintered Hyperspheres" in bp.structured_prompt


def test_semantic_composer_kintsugi_vector_and_expanded_cello_atlas():
    """Verify the Kintsugi Vector (systematic-error golden seam) and expanded masterpiece atlas."""
    comp = SemanticComposer()
    assert len(comp.library) >= 17
    assert {"kintsugi", "bach_cello_suites", "rachmaninoff_romantic", "coltrane_sheets", "aphex_idm", "gothic_cathedral"}.issubset(comp.library.keys())

    # Deterministic, non-zero systematic signature vector
    kv1 = comp.kintsugi_vector(base="bach_cello_suites")
    kv2 = comp.kintsugi_vector(base="bach_cello_suites")
    np.testing.assert_allclose(kv1, kv2, atol=1e-12)
    assert float(np.linalg.norm(kv1)) > 0.25

    bp = comp.compose(
        "Compose with solo cello, use masterpiece vector, inspiration vector, and kintsugi systematic imperfection. "
        "Call it Golden Seam. 2 minutes max."
    )
    assert bp.mode == "vector_compose"
    assert bp.base_concept is not None and bp.base_concept.name == "bach_cello_suites"
    assert bp.masterpiece_vector_applied is True
    assert bp.kintsugi_vector_applied is True
    assert bp.kintsugi_shift_7d is not None and len(bp.kintsugi_shift_7d) == 7
    assert any("KINTSUGI VECTOR" in r for r in bp.nested_injection_rules)
    assert bp.has_formal_guarantee is False


