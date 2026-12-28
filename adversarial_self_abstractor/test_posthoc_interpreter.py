"""Unit tests for the strictly post-hoc PostHocInterpreter layer."""
from __future__ import annotations

import numpy as np

from adversarial_self_abstractor.neural_algebraic_abstractor import Order1Factor
from adversarial_self_abstractor.posthoc_interpreter import (
    PostHocInterpreter,
    format_interpretation_markdown,
    iupac_to_pfm,
    pfm_to_log_odds,
)
from adversarial_self_abstractor.unified_fqw_abstractor import (
    AsymmetricOffsetComposition,
    CenterSurroundFactor,
    CompetitivePartitionFactor,
    PeriodicSpectralFactor,
    RunLengthHomopolymerFactor,
)


def test_canonical_motif_identification_and_cpg_flag() -> None:
    interp = PostHocInterpreter(include_builtin_fallback=True, n_perm=150, seed=0)

    # Construct live Order1Factors from known motifs (without telling the interpreter their names!)
    lo_sp, _ = pfm_to_log_odds(iupac_to_pfm("GGGGCGGGG"))
    lo_nfy, _ = pfm_to_log_odds(iupac_to_pfm("CGATTGGCT"))
    lo_ets, _ = pfm_to_log_odds(iupac_to_pfm("ACCGGAAGT"))

    ops = [
        Order1Factor("O1_a", w1=lo_sp, beta=2.5, mu=1.5, mode="boltzmann", pool_radius_bins=1),
        Order1Factor("O1_b", w1=lo_nfy, beta=2.5, mu=1.5, mode="boltzmann", pool_radius_bins=1),
        Order1Factor("O1_c", w1=lo_ets, beta=2.5, mu=1.5, mode="boltzmann", pool_radius_bins=1),
        RunLengthHomopolymerFactor("RUN_1", u=np.array([-1.0, -1.0, 3.0, -1.0], dtype=np.float32), bias=0.0, run_len=5, pool_radius_bins=1),
        PeriodicSpectralFactor("PER_1", u=np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32), period=10.5),
        AsymmetricOffsetComposition("AOFF_1", parent_a="O1_b", parent_b="O1_a", signed_offset=3),
        CompetitivePartitionFactor("ST_1", parent_a="O1_a", parent_b="RUN_1", gamma_a=2.0, gamma_b=2.5),
        CenterSurroundFactor("CS_1", parent_id="O1_b", contrast_mode="dog", radius_out=2),
    ]
    weights = [0.40, 0.25, 0.20, -0.30, 0.15, 0.12, 0.18, -0.09]
    rep = interp.interpret_library(ops, head_weights_std=weights)

    by_id = {it["op_id"]: it for it in rep["operators"]}
    assert "SP1" in by_id["O1_a"]["motif_match"]["best_tf"]
    assert by_id["O1_a"]["tier"] == "CANONICAL_MATCH"
    assert by_id["O1_a"]["motif_match"]["cpg_sensitivity"]["has_cpg_core"] is True

    assert "NFY" in by_id["O1_b"]["motif_match"]["best_tf"]
    assert by_id["O1_b"]["tier"] == "CANONICAL_MATCH"

    assert "ETS" in by_id["O1_c"]["motif_match"]["best_tf"] or "GABPA" in by_id["O1_c"]["motif_match"]["best_tf"]
    assert by_id["O1_c"]["motif_match"]["cpg_sensitivity"]["has_cpg_core"] is True

    # Higher-order compositions must inherit biological parent names!
    assert "NFY" in by_id["AOFF_1"]["interpretation"] and "SP1" in by_id["AOFF_1"]["interpretation"]
    assert "150 bp downstream" in by_id["AOFF_1"]["interpretation"]
    assert "homopolymer" in by_id["RUN_1"]["interpretation"].lower()
    assert "10.5-bp" in by_id["PER_1"]["interpretation"]
    assert "NDR center-vs-flank" in by_id["CS_1"]["interpretation"]

    md = format_interpretation_markdown(rep)
    assert "| `O1_a` |" in md and "CANONICAL_MATCH" in md


def test_novel_random_pattern_flagged_as_candidate_novel() -> None:
    interp = PostHocInterpreter(include_builtin_fallback=True, n_perm=100, seed=1)
    # Flat/uninformative noise matrix must not falsely claim a canonical match
    rng = np.random.default_rng(99)
    w_noise = rng.normal(0.0, 0.05, size=(4, 7)).astype(np.float32)
    op = Order1Factor("O1_noise", w1=w_noise)
    rep = interp.interpret_library([op], head_weights_std=[0.05])
    it = rep["operators"][0]
    assert it["tier"] in ("CANDIDATE_NOVEL", "FAMILY_VARIANT")
    assert it["motif_match"]["total_ic_bits"] < 1.5
