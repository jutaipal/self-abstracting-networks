"""Tests for unified `SemanticComposer` covering BOTH execution paths:
  1. Cross-domain semantic path (`has_formal_guarantee=False`):
       - "Inject Yngvie into Moore guitar solo, nested"
       - "Combine pointillism with drum and bass for writiting poetry"
       - Unseen custom concept graceful handling + optional `llm_fn` callback.
  2. Certified quantitative path (`has_formal_guarantee=True`, `guarantee_tier="lean_mdl_fwer_pfer"`):
       - Direct numeric `compose(X=..., y=...)` on `PWM500`,
       - Nested affine-orthogonal injection into an existing `base_pred` (`<base_pred, Δf> = 0`),
       - Zero-damage rejection when candidate features are pure noise!
"""
from __future__ import annotations

import numpy as np

from san.hasa import make_pwm500_long_tail_benchmark
from san.visionary import SemanticComposer


def test_semantic_composer_yngwie_into_moore_nested():
    comp = SemanticComposer()
    bp = comp.compose("Inject Yngvie into Moore guitar solo, nested")

    assert bp.mode == "nested_inject"
    assert bp.base_concept is not None and bp.base_concept.name == "gary_moore_solo"
    assert len(bp.injected_concepts) == 1 and bp.injected_concepts[0].name == "yngwie_malmsteen"
    assert bp.target_medium == "music"
    assert bp.has_formal_guarantee is False
    assert bp.guarantee_tier == "structural_heuristic_no_fwer"
    assert bp.orthogonality_score > 0.30
    conflict_axes = {c.axis for c in bp.conflicts}
    assert {"granularity", "timescale", "density"}.issubset(conflict_axes)
    assert len(bp.locked_crystal_invariants) >= 2
    assert len(bp.context_gates) >= 1
    assert "FORMAL GUARANTEE: False" in bp.structured_prompt
    assert bp.rendered_output is None


def test_semantic_composer_pointillism_dnb_poetry_and_llm_callback():
    comp = SemanticComposer()
    seen_prompts = []

    def fake_llm(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "rust. spark. iron— // sub-low hum // click-tick-flash."

    bp = comp.compose(
        "combine pointillism with drum and bass for writiting poetry",
        llm_fn=fake_llm,
    )
    assert bp.mode == "orthogonal_fuse"
    assert bp.base_concept is None
    assert {c.name for c in bp.injected_concepts} == {"pointillism", "drum_and_bass"}
    assert bp.target_medium == "poetry"
    assert bp.has_formal_guarantee is False
    assert any("pointillism -> poetry" in p for p in bp.target_projections)
    assert any("drum_and_bass -> poetry" in p for p in bp.target_projections)
    assert len(seen_prompts) == 1
    assert bp.rendered_output == "rust. spark. iron— // sub-low hum // click-tick-flash."

    # Graceful handling of unseen custom concepts (never crashes!)
    bp_custom = comp.compose("Inject brutalism into haiku, nested")
    assert bp_custom.has_formal_guarantee is False
    assert bp_custom.base_concept is not None and bp_custom.base_concept.name == "haiku"
    assert bp_custom.injected_concepts[0].name == "brutalism"


def test_semantic_composer_certified_numeric_path_direct_and_nested_base_pred():
    comp = SemanticComposer()
    data = make_pwm500_long_tail_benchmark(n_samples=1200, n_pwms=500, noise_std=0.25, seed=2027)
    X_tr, y_tr = data["X"][:960], data["y_noisy"][:960]
    X_te, y_te = data["X"][960:], data["y_clean"][960:]
    fnames = [f"PWM_{i}" for i in range(500)]

    # 1. Direct certified numeric composition (`has_formal_guarantee == True`)
    bp_num = comp.compose(
        "Fit PWM500 with strict FWER",
        X=X_tr,
        y=y_tr,
        feature_names=fnames,
        fp_tolerance=0.05,
        seed=2027,
    )
    assert bp_num.has_formal_guarantee is True
    assert bp_num.guarantee_tier == "lean_mdl_fwer_pfer"
    assert bp_num.numeric_report is not None and bp_num.numeric_report.mdl_monotone_ok is True
    r2_te = float(1.0 - np.mean((y_te - bp_num.predict(X_te)) ** 2) / np.var(y_te))
    assert r2_te > 0.96
    assert any("PWM_" in term for term in bp_num.explain_terms())

    # 2. Nested affine-orthogonal injection into an existing base predictor (e.g. only common PWMs 0..5!)
    base_tr = X_tr[:, :6] @ np.array([2.4, -2.1, 1.9, -1.7, 1.6, -1.5])
    base_te = X_te[:, :6] @ np.array([2.4, -2.1, 1.9, -1.7, 1.6, -1.5])
    r2_base = float(1.0 - np.mean((y_te - base_te) ** 2) / np.var(y_te))

    bp_nest = comp.compose(
        "Inject long-tail PWMs into base crystal, nested",
        X=X_tr,
        y=y_tr,
        base_pred=base_tr,
        feature_names=fnames,
        fp_tolerance=0.05,
        seed=2027,
    )
    assert bp_nest.has_formal_guarantee is True
    assert bp_nest.base_injection_accepted is True
    assert bp_nest.base_orth_dot < 1e-8
    pred_nest = bp_nest.predict(X_te, base_pred=base_te)
    r2_nest = float(1.0 - np.mean((y_te - pred_nest) ** 2) / np.var(y_te))
    assert r2_nest > r2_base + 0.10

    # 3. Pure-noise candidate features injected into base_pred -> zero-damage rejection!
    rng = np.random.default_rng(777)
    X_noise_tr = rng.normal(0.0, 1.0, size=(len(X_tr), 40))
    X_noise_te = rng.normal(0.0, 1.0, size=(len(X_te), 40))
    bp_noise = comp.compose(
        "Inject pure noise into base crystal, nested",
        X=X_noise_tr,
        y=y_tr,
        base_pred=base_tr,
        fp_tolerance=0.05,
        seed=777,
    )
    assert bp_noise.has_formal_guarantee is True
    assert bp_noise.base_injection_accepted is False
    np.testing.assert_allclose(bp_noise.predict(X_noise_te, base_pred=base_te), base_te, atol=1e-12)
