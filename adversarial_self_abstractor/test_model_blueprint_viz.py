"""Unit tests for the public mechanistic circuit blueprint & live-locus anatomy visualizers."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from adversarial_self_abstractor.model_blueprint_viz import (
    plot_locus_mechanistic_anatomy,
    plot_model_circuit_blueprint,
)
from adversarial_self_abstractor.neural_algebraic_abstractor import Order1Factor
from adversarial_self_abstractor.posthoc_interpreter import (
    PostHocInterpreter,
    iupac_to_pfm,
    pfm_to_log_odds,
)
from adversarial_self_abstractor.unified_fqw_abstractor import (
    AsymmetricOffsetComposition,
    CenterSurroundFactor,
    RunLengthHomopolymerFactor,
)


def test_plot_model_circuit_blueprint_and_locus_anatomy(tmp_path: Path) -> None:
    interp = PostHocInterpreter(include_builtin_fallback=True, n_perm=80, seed=0)
    lo_sp, _ = pfm_to_log_odds(iupac_to_pfm("GGGGCGGGG"))
    lo_nfy, _ = pfm_to_log_odds(iupac_to_pfm("CGATTGGCT"))

    ops = [
        Order1Factor("O1_sp", w1=lo_sp, beta=2.5, mu=1.5, mode="boltzmann", pool_radius_bins=1),
        Order1Factor("O1_nfy", w1=lo_nfy, beta=2.5, mu=1.5, mode="boltzmann", pool_radius_bins=3),
        RunLengthHomopolymerFactor("RUN_g5", u=np.array([-1.0, -1.0, 3.0, -1.0], dtype=np.float32), bias=0.0, run_len=5, pool_radius_bins=1),
        AsymmetricOffsetComposition("AOFF_1", parent_a="O1_nfy", parent_b="O1_sp", signed_offset=-3),
        CenterSurroundFactor("CS_1", parent_id="O1_sp", contrast_mode="dog", radius_out=2),
    ]
    weights = [0.42, 0.24, -0.31, -0.09, -0.06]
    rep = interp.interpret_library(
        ops,
        head_weights_std=weights,
        pruned_log=["SLEEP_PRUNE(PRIOR_1, ΔMDL=-4.2b)"],
        initial_prior_names={"PRIOR_1": "TF_REDUNDANT"},
    )

    by_id = {it["op_id"]: it for it in rep["operators"]}
    assert by_id["AOFF_1"]["parents"] == ["O1_nfy", "O1_sp"]
    assert by_id["AOFF_1"]["syntax_kind"] == "asym_offset"
    assert by_id["CS_1"]["parents"] == ["O1_sp"]
    assert by_id["CS_1"]["syntax_kind"] == "center_surround_dog"

    bp_png = tmp_path / "synthetic_circuit_blueprint.png"
    res_bp = plot_model_circuit_blueprint(
        rep,
        bp_png,
        title="Synthetic Test Circuit Blueprint",
        metrics_subtitle="5 active operators | 1 Sleep-pruned prior",
        bias_b0=-0.75,
        dpi=120,
    )
    assert res_bp.exists() and res_bp.stat().st_size > 10_000
    assert bp_png.with_suffix(".pdf").exists()

    # Test live locus anatomy renderer on synthetic tracks
    x = np.arange(-475, 1525, 50, dtype=np.float64)
    gnames = ["Motif Openers", "Run [G]^5 (−)", "Level-2 Syntax"]
    gcols = {"Motif Openers": "#009E73", "Run [G]^5 (−)": "#7C3AED", "Level-2 Syntax": "#E69F00"}
    meta_g = {
        "Motif Openers": 0.9 * np.exp(-((x + 50) / 180) ** 2),
        "Run [G]^5 (−)": -0.35 * np.exp(-((x - 400) / 300) ** 2),
        "Level-2 Syntax": -0.15 * np.exp(-((x + 50) / 250) ** 2),
    }
    meta_true = 1.0 / (1.0 + np.exp(-(-0.8 + sum(meta_g.values()))))
    meta_pred = 1.0 / (1.0 + np.exp(-(-0.8 + 0.92 * sum(meta_g.values()))))

    loc_png = tmp_path / "synthetic_locus_anatomy.png"
    res_loc = plot_locus_mechanistic_anatomy(
        x_coords_bp=x,
        group_names=gnames,
        group_colors=gcols,
        metaprofile_groups=meta_g,
        metaprofile_y_true=meta_true,
        metaprofile_y_pred=meta_pred,
        metaprofile_y_ai=meta_true * 0.98,
        locus_examples=[
            {
                "title": "Synthetic Locus 1 (r = 0.95)",
                "subtitle": "Motif openers drive sharp NDR peak",
                "y_true": meta_true,
                "y_pred_G": meta_pred,
                "y_pred_AI": meta_true,
                "group_contribs": meta_g,
                "annotations": [(-50, "SP1 + NFY peak", "#00664B"), (400, "RUN [G]^5 (−)", "#7C3AED")],
            }
        ],
        out_path=loc_png,
        dpi=120,
    )
    assert res_loc.exists() and res_loc.stat().st_size > 10_000
    assert loc_png.with_suffix(".pdf").exists()
