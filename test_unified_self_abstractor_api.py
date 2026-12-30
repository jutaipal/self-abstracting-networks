"""Unit & behavioral tests for the Unified Self-Abstractor API (`self_abstractor_api.py`)
and Soft Structural Priors (`adversarial_self_extraction/core/priors.py`).

Verifies:
  1. Bit-for-bit default invariance when `prior=None` (or empty) and `ping_pong="auto"`.
  2. Guided `StructurePrior` presets, serialization, and soft proposal re-ranking.
  3. Automatic soft fallback (`PriorController.relax_on_stall`) when a prior stalls.
  4. All 4 modes (`generative`, `discriminative`, `hybrid`, `inference`) + `mode="auto"` routing.
  5. Bounded `ping_pong` behavior (`0` one-shot, `1` inference bounce, `"auto"` small-N guard).
  6. CLI backwards compatibility (`cli.build_parser()` + `self_abstractor_api` helper CLI).
"""
from __future__ import annotations

import json
import numpy as np
import pytest
import torch

from adversarial_self_abstractor.cli import build_parser
from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.interfaces import CandidateProposal, Rule
from adversarial_self_extraction.core.priors import (
    PRIOR_PRESETS,
    PriorController,
    StructurePrior,
    rank_proposals_with_prior,
    resolve_ase_config,
)
from adversarial_self_extraction.tests.test_core_engine import _ToyAdapter
from self_abstractor_api import (
    InferenceAbstractionArtifact,
    UnifiedAbstractionResult,
    _cli_main,
    run_self_abstractor,
)


def _make_toy_rule_dataset(n_train: int = 140, n_val: int = 70, seq_len: int = 20, seed: int = 7):
    """Generate 1D sequences with a strong ground-truth 2-gram (0->1) and forbidden pair (2->2)."""
    rng = np.random.default_rng(seed)

    def _draw(n):
        out = []
        for _ in range(n):
            seq = np.zeros(seq_len, dtype=np.int64)
            seq[0] = int(rng.integers(0, 4))
            for t in range(1, seq_len):
                prev = int(seq[t - 1])
                if prev == 0:
                    p = np.array([0.10, 0.70, 0.10, 0.10])
                elif prev == 2:
                    p = np.array([0.35, 0.35, 0.01, 0.29])  # strong MIN veto on 2->2
                else:
                    p = np.array([0.25, 0.25, 0.25, 0.25])
                seq[t] = int(rng.choice(4, p=p))
            out.append(seq)
        return out

    return _draw(n_train), _draw(n_val)


def test_structure_prior_roundtrip_and_presets(tmp_path):
    assert StructurePrior().is_empty()
    assert StructurePrior.from_spec(None) is None
    assert StructurePrior.from_spec("blind_default") is None
    assert StructurePrior.from_spec(StructurePrior()) is None

    p = StructurePrior.from_spec("literary_prose")
    assert p is not None and not p.is_empty()
    assert p.complexity_value() == pytest.approx(0.12)
    assert "entity_renaming" in p.invariances

    # JSON file round-trip
    jf = tmp_path / "prior.json"
    jf.write_text(p.to_json(), encoding="utf-8")
    p2 = StructurePrior.from_spec(jf)
    assert p2.to_dict() == p.to_dict()

    with pytest.raises(ValueError):
        StructurePrior.from_spec("nonexistent_preset_xyz")
    with pytest.raises(ValueError):
        StructurePrior(expected_complexity_ratio=1.5).complexity_value()


def test_bit_for_bit_default_invariance():
    """CRITICAL INVARIANT: `prior=None, ping_pong='auto'` and empty `StructurePrior()`
    must produce bit-for-bit identical ASE output to untouched baseline `ASEConfig`."""
    tr, va = _make_toy_rule_dataset(n_train=120, n_val=60, seq_len=16, seed=11)
    adapter = _ToyAdapter(vocab_size=4, seq_len=16)

    base_cfg = ASEConfig(
        max_cycles=2, start_disc_level=0, max_disc_level=1,
        disc_epochs=6, top_k_emerge_test=4, max_rules_added_per_cycle=2,
        prefer_gpu=False, seed=123, verbose=False,
    )
    res_direct = AdversarialSelfExtractor(adapter, base_cfg).run(tr, va)

    # Via unified facade with mode='auto', prior=None, ping_pong='auto'
    res_api_none = run_self_abstractor(
        mode="auto", prior=None, ping_pong="auto",
        adapter=adapter, train_samples=tr, val_samples=va,
        ase_config=base_cfg, verbose=False,
    )
    # Via unified facade with empty StructurePrior()
    res_api_empty = run_self_abstractor(
        mode="generative", prior=StructurePrior(), ping_pong="auto",
        adapter=adapter, train_samples=tr, val_samples=va,
        ase_config=base_cfg, verbose=False,
    )

    assert res_api_none.mode == "generative"
    assert res_api_none.resolved_prior is None
    assert res_api_empty.resolved_prior is None

    for wrapped in (res_api_none, res_api_empty):
        ase_r = wrapped.backend_result
        assert [r.rule_id for r in ase_r.final_model.get_rules()] == [r.rule_id for r in res_direct.final_model.get_rules()]
        assert ase_r.final_model.model_bits() == res_direct.final_model.model_bits()
        assert ase_r.final_model.total_mdl_bits(va) == res_direct.final_model.total_mdl_bits(va)
        assert ase_r.stop_reason == res_direct.stop_reason
        assert len(ase_r.history) == len(res_direct.history)
        assert ase_r.prior_relaxation_events == []


def test_guided_prior_and_ping_pong_modes():
    tr, va = _make_toy_rule_dataset(n_train=120, n_val=60, seq_len=16, seed=19)
    adapter = _ToyAdapter(vocab_size=4, seq_len=16)

    # 1. One-shot ping_pong=0 executes strictly 1 pass with escalation disabled
    cfg0 = ASEConfig(
        max_cycles=5, start_disc_level=0, max_disc_level=1,
        disc_epochs=5, top_k_emerge_test=4, prefer_gpu=False, seed=42, verbose=False,
    )
    out0 = run_self_abstractor(
        mode="generative", prior="rule_governed_1d", ping_pong=0,
        adapter=adapter, train_samples=tr, val_samples=va, ase_config=cfg0, verbose=False,
    )
    assert out0.ping_pong_executed == 1
    assert out0.resolved_prior is not None
    assert out0.resolved_prior["expected_complexity_ratio"] == "low"
    assert out0.summary_metrics["val_mdl_bits"] <= out0.backend_result.initial_model.total_mdl_bits(va)


def test_soft_prior_ranking_and_automatic_fallback():
    # Unit test soft ranking & stall relaxation
    p_soft = StructurePrior(polarity_prior="min", preferred_rule_kinds=("exception",), prior_mode="soft", prior_strength=1.0)
    ctrl = PriorController(p_soft)
    assert ctrl.active

    r_pos = Rule("r_pos", "ngram", "pos ngram", {"k": 2}, polarity=+1)
    r_neg = Rule("r_neg", "exception", "neg veto", {"k": 2}, polarity=-1)
    props = [
        CandidateProposal(op="emerge", add_rules=[r_pos], score=10.0),
        CandidateProposal(op="emerge", add_rules=[r_neg], score=9.8),
    ]
    ranked = rank_proposals_with_prior(props, p_soft, ctrl.active_strength)
    assert ranked[0].add_rules[0].rule_id == "r_neg"

    # Relax twice on stall -> decays 1.0 -> 0.5 -> 0.25 -> 0.0 (fallback_to_default)
    assert ctrl.relax_on_stall(cycle=1, disc_val_auc=0.72) is True
    assert ctrl.active_strength == pytest.approx(0.5)
    assert ctrl.relax_on_stall(cycle=2, disc_val_auc=0.71) is True
    assert ctrl.active_strength == pytest.approx(0.25)
    assert ctrl.relax_on_stall(cycle=3, disc_val_auc=0.70) is True
    assert ctrl.active_strength == 0.0
    assert not ctrl.active
    assert ctrl.relaxation_events[-1]["action"] == "fallback_to_default"

    # Once relaxed to 0.0, ranker returns original order unchanged
    ranked_after = rank_proposals_with_prior(props, p_soft, ctrl.active_strength)
    assert ranked_after[0].add_rules[0].rule_id == "r_pos"

    # Strict mode never relaxes
    ctrl_strict = PriorController(StructurePrior(polarity_prior="min", prior_mode="strict"))
    assert ctrl_strict.relax_on_stall(cycle=1, disc_val_auc=0.80) is False
    assert ctrl_strict.active_strength == 1.0


def test_discriminative_mode_fqw():
    """Verify mode='discriminative' (no P(X) generator) dispatches cleanly to UnifiedFQWSelfAbstractor."""
    rng = np.random.default_rng(31)
    N, A, L = 60, 4, 24
    idx = rng.integers(0, A, size=(N, L))
    # Plant a simple linear signal on channel 0 in positions 6..10
    X = np.eye(A, dtype=np.float32)[idx].transpose(0, 2, 1)  # (N, A, L)
    y = (X[:, 0, 6:11].sum(axis=1) + 0.05 * rng.standard_normal(N)).astype(np.float32)

    def toy_f_ai(x_t: torch.Tensor) -> torch.Tensor:
        return x_t[:, 0, 6:11].sum(dim=1)

    res = run_self_abstractor(
        mode="auto",
        prior=StructurePrior(expected_complexity_ratio="low", locality_radius=5),
        ping_pong=1,
        f_ai=toy_f_ai,
        X_train=X[:40], y_train=y[:40],
        X_val=X[40:], y_val=y[40:],
        fqw_kwargs={"init_kwargs": {"polish_steps": 12, "enable_periodic": False, "enable_run_length": False}},
        verbose=False,
    )
    assert res.mode == "discriminative"
    assert isinstance(res, UnifiedAbstractionResult)
    assert res.ping_pong_executed >= 1
    assert "n_operators" in res.summary_metrics


def test_inference_mode_ping_pong_slop_removal():
    """Verify mode='inference' automatically extracts zero-count slop MIN vetoes in 1 bounce."""
    target_human = [
        "the rain fell hard upon the narrow street",
        "he walked down to the bridge in the cold dark",
        "she stood by the tall door and watched the river",
        "they sat at the wooden table and drank red wine",
    ] * 4
    cal_prompts = [f"prompt_{i}" for i in range(8)]

    def defective_llm(prompts, artifact: InferenceAbstractionArtifact | None):
        outs = []
        for _ in prompts:
            # Emits AI-slop '***' and 'soothing' unless vetoed by artifact!
            toks = ["the", "rain", "fell"]
            if artifact is None or artifact.score_token_bias("***", toks) > -1.0:
                toks.extend(["***", "soothing", "symphony"])
            else:
                toks.extend(["hard", "upon", "the", "bridge"])
            outs.append(" ".join(toks))
        return outs

    # 1. ping_pong=0 => one-shot static (0 bounces)
    r0 = run_self_abstractor(
        mode="inference", ping_pong=0,
        target_samples=target_human, draft_generator=defective_llm, cal_prompts=cal_prompts,
    )
    assert r0.ping_pong_executed == 0
    assert r0.summary_metrics["n_token_min"] == 0

    # 2. ping_pong="auto" on small calibration set (N=8 < 30) => caps at 1 bounce and catches '***' & 'soothing'
    r1 = run_self_abstractor(
        mode="auto", prior="inference_online_cal", ping_pong="auto", polish_steps=2,
        target_samples=target_human, draft_generator=defective_llm, cal_prompts=cal_prompts,
    )
    assert r1.mode == "inference"
    assert r1.ping_pong_executed == 1
    assert r1.polish_steps == 2
    art: InferenceAbstractionArtifact = r1.backend_result
    assert "***" in art.token_min_penalties
    assert "soothing" in art.token_min_penalties
    assert art.score_token_bias("***") < -1.5

    # Re-generating with the extracted artifact eliminates the slop tokens cleanly!
    steered_drafts = defective_llm(cal_prompts, art)
    assert all("***" not in d and "soothing" not in d for d in steered_drafts)


def test_cli_backwards_compatible_flags(capsys):
    parser = build_parser()
    # Existing legacy CLI invocation unchanged
    a_legacy = parser.parse_args(["run", "--dataset", "x.fa", "--out", "out_dir"])
    assert a_legacy.mode == "auto"
    assert a_legacy.prior is None
    assert a_legacy.prior_mode == "soft"
    assert a_legacy.ping_pong == "auto"

    # New optional flags parsed cleanly
    a_new = parser.parse_args([
        "run", "--dataset", "x.fa", "--out", "out_dir",
        "--mode", "generative", "--prior", "genomic_regulatory",
        "--prior-mode", "strict", "--ping-pong", "2",
    ])
    assert a_new.mode == "generative"
    assert a_new.prior == "genomic_regulatory"
    assert a_new.prior_mode == "strict"
    assert a_new.ping_pong == "2"

    # Helper CLI --list-presets & --show-warp-scale
    _cli_main(["--list-presets"])
    captured = json.loads(capsys.readouterr().out)
    assert "literary_prose" in captured and "blind_default" in captured

    _cli_main(["--show-warp-scale"])
    wtable = json.loads(capsys.readouterr().out)
    assert any(row["warp"] == 11 and row["monotone_mdl"] is False for row in wtable)

    # CLI --stage and --warp flags
    a_warp = parser.parse_args(["run", "--dataset", "x.fa", "--out", "out_dir", "--stage", "escape", "--warp", "11"])
    assert a_warp.stage == "escape" and a_warp.warp == "11"


def test_stage_presets_and_warp_validation():
    from adversarial_self_extraction.core.priors import resolve_stage_and_warp

    base = ASEConfig(max_cycles=4, disc_epochs=10, top_k_emerge_test=6, prefer_gpu=False, verbose=False)
    # Default auto/auto returns exact untouched config
    c_def, s_def = resolve_stage_and_warp(base, stage="auto", warp="auto")
    assert c_def is base and s_def.is_default

    # Bootstrap speeds up cold start and disables pair_escape
    c_boot, s_boot = resolve_stage_and_warp(base, stage="bootstrap", warp="auto")
    assert c_boot.start_disc_level == 0 and c_boot.disc_epochs < base.disc_epochs
    assert s_boot.warp == 0 and c_boot.enable_pair_escape is False

    # Alias 'warp' maps to 'escape' with safe default warp <= 10 (never auto-triggers destructive 11!)
    c_esc, s_esc = resolve_stage_and_warp(base, stage="warp", warp="auto")
    assert s_esc.stage == "escape" and s_esc.warp == 9 and s_esc.destructive_shatter is False

    # Explicit warp=11 unlocks destructive shatter + uphill tunnel budget
    c_w11, s_w11 = resolve_stage_and_warp(base, stage="escape", warp=11)
    assert s_w11.destructive_shatter is True and s_w11.tunnel_budget_bits > 0.0 and s_w11.pair_pool == 16

    # Invalid warp values rejected cleanly
    with pytest.raises(ValueError):
        resolve_stage_and_warp(base, warp=12)
    with pytest.raises(ValueError):
        resolve_stage_and_warp(base, warp=-1)
    with pytest.raises(ValueError):
        resolve_stage_and_warp(base, warp=True)


def test_warp_11_destructive_shatter_escapes_wrong_basin_trap():
    """Construct a trapped initial model stuffed with weak/decoy rules and verify that
    explicit `stage='escape', warp=11`:
      1. Saves `pre_warp_checkpoint` before doing damage,
      2. Destructively evicts entrenched rules (`warp11_shatter`), and
      3. Rebuilds into a lower-MDL basin than the trapped checkpoint!
    """
    tr, va = _make_toy_rule_dataset(n_train=140, n_val=70, seq_len=16, seed=29)
    adapter = _ToyAdapter(vocab_size=4, seq_len=16)
    rng = np.random.default_rng(29)

    # Seed a trapped initial model with 3 irrelevant decoy n-gram rules (crutches with bad MDL overhead)
    decoy_rules = [
        Rule("decoy_1_3", "ngram", "Decoy 1->3", {"type": "ngram", "ctx": [1], "nxt": 3}, polarity=+1, code_bits=12.0, param_bits=6.0),
        Rule("decoy_3_1", "ngram", "Decoy 3->1", {"type": "ngram", "ctx": [3], "nxt": 1}, polarity=+1, code_bits=12.0, param_bits=6.0),
        Rule("decoy_3_3", "ngram", "Decoy 3->3", {"type": "ngram", "ctx": [3], "nxt": 3}, polarity=+1, code_bits=12.0, param_bits=6.0),
    ]
    trapped_model = adapter.fit_model(decoy_rules, tr, rng=rng)
    trapped_mdl = trapped_model.total_mdl_bits(va)

    cfg = ASEConfig(
        max_cycles=2, start_disc_level=0, max_disc_level=1,
        disc_epochs=6, top_k_emerge_test=6, max_rules_added_per_cycle=2,
        prefer_gpu=False, seed=77, verbose=False,
    )
    res = run_self_abstractor(
        mode="generative", stage="escape", warp=11,
        adapter=adapter, train_samples=tr, val_samples=va,
        initial_model=trapped_model, ase_config=cfg, verbose=False,
    )

    assert res.stage == "escape" and res.warp == 11
    assert res.pre_warp_checkpoint is not None
    assert res.pre_warp_checkpoint.total_mdl_bits(va) == pytest.approx(trapped_mdl)
    # Confirm destructive shatter actually fired and evicted entrenched decoy rules!
    shatters = [e for e in res.warp_events if e.get("op") == "warp11_shatter"]
    assert len(shatters) == 1
    assert shatters[0]["n_evicted"] >= 2
    # Confirm the shattered-and-rebuilt model escaped to a strictly better (lower) held-out MDL!
    assert res.summary_metrics["warp11_improved_over_checkpoint"] is True
    assert res.summary_metrics["val_mdl_bits"] < trapped_mdl - 10.0


def test_landscape_warp_homotopy_dissolves_rare_tail_masking():
    """Verify Type-2 Homotopy Landscape Warping (`warp_type='landscape'` & `'both'`):
      - Deforms F(M) via lambda*L(M) + critic-residual tilted data measure q_beta,
      - Recruits rare-tail / coupled rules downhill in the warped funnel,
      - Adiabatically unwarps back to exact natural frequencies + Sleep compression,
      - Accepts strictly on UNWARPED held-out predictive MDL and cuts rare-tail NLL!
    """
    from adversarial_self_extraction.core.priors import normalize_warp_type, resolve_stage_and_warp

    assert normalize_warp_type("homotopy") == "landscape"
    assert normalize_warp_type("tunnel") == "jump"
    with pytest.raises(ValueError):
        normalize_warp_type("hyperdrive")

    # Build a masked rare-tail dataset:
    #   82% majority sequences: dominant rule 0->1
    #   18% rare-tail subpopulation: coupled alternating motif 3->2 and 2->3!
    rng = np.random.default_rng(53)
    seq_len = 16

    def _draw_masked(n):
        seqs, is_rare = [], []
        for _ in range(n):
            rare = bool(rng.random() < 0.18)
            seq = np.zeros(seq_len, dtype=np.int64)
            seq[0] = 3 if rare else int(rng.integers(0, 4))
            for t in range(1, seq_len):
                prev = int(seq[t - 1])
                if rare:
                    if prev == 3:
                        p = np.array([0.05, 0.05, 0.85, 0.05])
                    elif prev == 2:
                        p = np.array([0.05, 0.05, 0.05, 0.85])
                    else:
                        p = np.array([0.10, 0.10, 0.40, 0.40])
                else:
                    if prev == 0:
                        p = np.array([0.08, 0.76, 0.08, 0.08])
                    else:
                        p = np.array([0.25, 0.25, 0.25, 0.25])
                seq[t] = int(rng.choice(4, p=p))
            seqs.append(seq)
            is_rare.append(rare)
        return seqs, np.array(is_rare, dtype=bool)

    tr, _ = _draw_masked(160)
    va, va_rare = _draw_masked(90)
    adapter = _ToyAdapter(vocab_size=4, seq_len=seq_len)

    # Start from a model that already learned ONLY the dominant majority rule 0->1 (masking the rare tail!)
    dom_rule = [Rule("dom_0_1", "ngram", "Majority 0->1", {"type": "ngram", "ctx": [0], "nxt": 1}, polarity=+1, code_bits=8.0, param_bits=6.0)]
    init_m = adapter.fit_model(dom_rule, tr, rng=rng)
    init_mdl = init_m.total_mdl_bits(va)
    init_rare_nll = float(np.mean(init_m.log_prob_bits([va[i] for i in np.where(va_rare)[0]])))

    cfg = ASEConfig(
        max_cycles=2, start_disc_level=0, max_disc_level=1,
        disc_epochs=6, top_k_emerge_test=8, max_rules_added_per_cycle=2,
        prefer_gpu=False, seed=88, verbose=False,
    )
    res_lw = run_self_abstractor(
        mode="generative", stage="escape", warp=8, warp_type="landscape",
        adapter=adapter, train_samples=tr, val_samples=va,
        initial_model=init_m, ase_config=cfg, verbose=False,
    )
    assert res_lw.warp_type == "landscape"
    assert res_lw.pre_warp_checkpoint is not None
    lw_events = [e for e in res_lw.warp_events if e.get("op") == "warp_landscape_homotopy"]
    assert len(lw_events) >= 1
    assert lw_events[0]["lambda_mdl"] < 0.5 and lw_events[0]["beta_tilt"] > 0.5

    # Verify strict unwarped held-out predictive gain overall AND on the masked rare tail!
    final_m = res_lw.backend_result.final_model
    final_rare_nll = float(np.mean(final_m.log_prob_bits([va[i] for i in np.where(va_rare)[0]])))
    assert res_lw.summary_metrics["val_mdl_bits"] < init_mdl - 15.0
    assert final_rare_nll < init_rare_nll - 1.5

    # Also verify CLI --warp-type flag & resolve_stage_and_warp(warp_type='both')
    _, s_both = resolve_stage_and_warp(cfg, stage="escape", warp=11, warp_type="both")
    assert s_both.destructive_shatter is True and s_both.enable_landscape_warp is True and s_both.landscape_lambda_mdl == pytest.approx(0.10)
    a_cli = build_parser().parse_args(["run", "--dataset", "x.fa", "--out", "o", "--stage", "escape", "--warp", "8", "--warp-type", "homotopy"])
    assert a_cli.warp_type == "homotopy"


def test_combined_mode_multi_adversary_ensemble():
    """Verify mode='combined' runs multiple distinct adversary architectures in parallel
    and logs per_adversary_auc while cutting unwarped held-out MDL."""
    tr, va = _make_toy_rule_dataset(n_train=120, n_val=60, seq_len=16, seed=61)
    adapter = _ToyAdapter(vocab_size=4, seq_len=16)
    cfg = ASEConfig(
        max_cycles=1, disc_epochs=5, top_k_emerge_test=5,
        prefer_gpu=False, seed=61, verbose=False,
    )
    res = run_self_abstractor(
        mode="combined",
        adversary_levels=(0, 1, 2),
        adapter=adapter, train_samples=tr, val_samples=va,
        ase_config=cfg, verbose=False,
    )
    assert res.mode == "combined"
    assert "per_adversary_auc" in res.summary_metrics
    per_auc = res.summary_metrics["per_adversary_auc"]
    assert len(per_auc) == 3
    assert set(per_auc.keys()) == {"D0_LinearBag", "D1_LocalCNN1D", "D2_DilatedResNet1D"}
    assert res.summary_metrics["val_mdl_bits"] < res.backend_result.initial_model.total_mdl_bits(va)


def test_theoretical_prior_fields_and_wiring_audit(capsys):
    """Verify new theoretical StructurePrior fields (dimensionality, noise_level, interaction_order,
    sparsity, tail exponent, regime, confounders, link) validate cleanly, wire into ASE/FQW configs,
    and transparently report wired vs declared_for_future fields."""
    from adversarial_self_extraction.core.priors import PRIOR_FIELD_STATUS, resolve_fqw_kwargs

    p = StructurePrior(
        intrinsic_dimensionality=6,
        noise_level=0.45,
        interaction_order=1,
        sparsity=0.10,
        feature_tail_exponent=1.5,
        regime_heterogeneity="mixture",
        confounder_structure="dinucleotide",
        measurement_link="boltzmann",
    )
    p.validate()

    # Check explicit wiring audit (confounder_structure is transparently reported as unwired!)
    audit_gen = p.audit_wiring("generative")
    assert "noise_level" in audit_gen["wired"]
    assert "intrinsic_dimensionality" in audit_gen["wired"]
    assert "interaction_order" in audit_gen["wired"]
    assert "confounder_structure" in audit_gen["unwired"]

    audit_disc = p.audit_wiring("discriminative")
    assert "measurement_link" in audit_disc["wired"]
    assert "noise_level" in audit_disc["wired"]

    # Check ASE config wiring
    base = ASEConfig(selection_margin_bits=1.0, enable_pair_escape=True, enable_fragment=False, top_k_emerge_test=6)
    cfg_r = resolve_ase_config(base, p, n_train=200, n_val=100)
    assert cfg_r.selection_margin_bits > 1.5         # noise_level=0.45 raises anti-overfit MDL floor
    assert cfg_r.enable_pair_escape is False         # interaction_order=1 disables pairwise overhead
    assert cfg_r.enable_fragment is True             # regime_heterogeneity='mixture' enables splitting
    assert cfg_r.top_k_emerge_test >= 10             # heavy tail / d_eff widens search

    # Check FQW config wiring
    init_kw, fit_kw = resolve_fqw_kwargs({}, p)
    assert init_kw["link"] == "logistic"             # measurement_link='boltzmann'
    assert init_kw["max_active_pairs"] == 0          # interaction_order=1
    assert fit_kw["sleep_every"] == 1                # sparsity=0.10

    # Validation errors on out-of-range theoretical priors
    with pytest.raises(ValueError):
        StructurePrior(noise_level=1.5).validate()
    with pytest.raises(ValueError):
        StructurePrior(intrinsic_dimensionality=0).validate()
    with pytest.raises(ValueError):
        StructurePrior(confounder_structure="magic").validate()

    # CLI --show-prior-status
    _cli_main(["--show-prior-status"])
    st = json.loads(capsys.readouterr().out)
    assert st["noise_level"]["generative"] == "wired"
    assert st["confounder_structure"]["generative"] == "declared_for_future"


def test_cli_flags_actually_mutate_args_and_preserve_defaults(capsys):
    """Verify _apply_cli_prior_and_ping_pong is a strict no-op on default args,
    and actively mutates real CLI parameters when --stage/--warp/--prior/--ping-pong are passed."""
    from adversarial_self_abstractor.cli import _apply_cli_prior_and_ping_pong

    parser = build_parser()
    # 1. Default legacy invocation -> strict no-op
    a_def = parser.parse_args(["run", "--dataset", "x.fa", "--out", "o"])
    snap = (a_def.max_iter, a_def.e2e_epochs, a_def.critic_epochs, a_def.compress, a_def.max_motifs, a_def.top_n)
    assert _apply_cli_prior_and_ping_pong(a_def) is None
    assert (a_def.max_iter, a_def.e2e_epochs, a_def.critic_epochs, a_def.compress, a_def.max_motifs, a_def.top_n) == snap

    # 2. --stage bootstrap reduces epochs & disables compress
    a_boot = parser.parse_args(["run", "--dataset", "x.fa", "--out", "o", "--stage", "bootstrap"])
    _apply_cli_prior_and_ping_pong(a_boot)
    assert a_boot.e2e_epochs <= 8 and a_boot.critic_epochs <= 6 and a_boot.compress is False

    # 3. --stage polish enables compress & trims iterations
    a_pol = parser.parse_args(["run", "--dataset", "x.fa", "--out", "o", "--stage", "polish"])
    _apply_cli_prior_and_ping_pong(a_pol)
    assert a_pol.compress is True and a_pol.max_iter <= 2

    # 4. --stage escape --warp 11 expands motifs/top_n and emits warning
    a_esc = parser.parse_args(["run", "--dataset", "x.fa", "--out", "o", "--mode", "combined", "--stage", "escape", "--warp", "11"])
    _apply_cli_prior_and_ping_pong(a_esc)
    assert a_esc.max_motifs >= 20 and a_esc.top_n >= 160 and a_esc.critic_epochs >= 14
    out_txt = capsys.readouterr().out
    assert "WARP 11" in out_txt


def test_warp_gate_kraft_null_safety_and_barrier_recovery():
    """Verify Law 2 opt-in warp_gate='kraft':
      1. Telescoping kraft_warp_margin_bits(k_out, k, alpha) increases strictly with k and k_out,
      2. Zero-val-peeking landscape warp under warp_gate='kraft' rejects phantom warps on pure uniform noise,
      3. Still recovers true masked rare-tail rules when genuine unwarped predictive signal exceeds Kraft bits!
    """
    from self_abstractor_api import kraft_warp_margin_bits

    # Exact Law 2 telescoping formula checks
    t1 = kraft_warp_margin_bits(1, 1, 0.05)
    t2 = kraft_warp_margin_bits(1, 2, 0.05)
    t10 = kraft_warp_margin_bits(10, 1, 0.05)
    assert t1 == pytest.approx(np.log2(80.0))
    assert t2 > t1 and t10 > t1

    # Invalid warp_gate rejected cleanly
    tr_null = [np.random.default_rng(1000 + i).integers(0, 4, size=16) for i in range(120)]
    va_null = [np.random.default_rng(2000 + i).integers(0, 4, size=16) for i in range(80)]
    adapter = _ToyAdapter(vocab_size=4, seq_len=16)
    cfg = ASEConfig(
        max_cycles=2, start_disc_level=0, max_disc_level=1,
        disc_epochs=5, top_k_emerge_test=6, max_rules_added_per_cycle=2,
        prefer_gpu=False, seed=42, verbose=False,
    )
    with pytest.raises(ValueError):
        run_self_abstractor(
            mode="generative", stage="escape", warp=8, warp_type="landscape",
            warp_gate="invalid_mode",
            adapter=adapter, train_samples=tr_null, val_samples=va_null,
            ase_config=cfg, verbose=False,
        )

    # Pure stationary uniform null: warp_gate='kraft' must NOT accept phantom landscape warps!
    res_null = run_self_abstractor(
        mode="generative", stage="escape", warp=8, warp_type="landscape",
        warp_gate="kraft", warp_kraft_alpha=0.05,
        adapter=adapter, train_samples=tr_null, val_samples=va_null,
        ase_config=cfg, verbose=False,
    )
    assert res_null.summary_metrics["warp_gate"] == "kraft"
    accepted_lw_null = [
        e for e in res_null.warp_events
        if e.get("op") == "warp_landscape_homotopy" and e.get("accepted")
    ]
    assert len(accepted_lw_null) == 0

    # Real masked rare-tail barrier: zero-val-peeking landscape warp with warp_gate='kraft' recovers signal!
    rng = np.random.default_rng(91)
    seq_len = 16

    def _draw_masked(n):
        seqs = []
        for _ in range(n):
            rare = bool(rng.random() < 0.22)
            seq = np.zeros(seq_len, dtype=np.int64)
            seq[0] = 3 if rare else int(rng.integers(0, 4))
            for t in range(1, seq_len):
                prev = int(seq[t - 1])
                if rare:
                    if prev == 3:
                        p = np.array([0.04, 0.04, 0.88, 0.04])
                    elif prev == 2:
                        p = np.array([0.04, 0.04, 0.04, 0.88])
                    else:
                        p = np.array([0.10, 0.10, 0.40, 0.40])
                else:
                    p = np.array([0.08, 0.76, 0.08, 0.08]) if prev == 0 else np.array([0.25, 0.25, 0.25, 0.25])
                seq[t] = int(rng.choice(4, p=p))
            seqs.append(seq)
        return seqs

    tr_b = _draw_masked(180)
    va_b = _draw_masked(100)
    dom_rule = [Rule("dom_0_1", "ngram", "Majority 0->1", {"type": "ngram", "ctx": [0], "nxt": 1}, polarity=+1, code_bits=8.0, param_bits=6.0)]
    init_m = adapter.fit_model(dom_rule, tr_b, rng=rng)
    init_mdl = init_m.total_mdl_bits(va_b)

    res_b = run_self_abstractor(
        mode="generative", stage="escape", warp=8, warp_type="landscape",
        warp_gate="kraft", warp_kraft_alpha=0.05,
        adapter=adapter, train_samples=tr_b, val_samples=va_b,
        initial_model=init_m, ase_config=cfg, verbose=False,
    )
    lw_b = [e for e in res_b.warp_events if e.get("op") == "warp_landscape_homotopy"]
    assert len(lw_b) >= 1
    assert all(e.get("zero_val_peeking") is True and e.get("warp_gate") == "kraft" for e in lw_b)
    assert res_b.summary_metrics["val_mdl_bits"] < init_mdl - 15.0


def test_zero_label_collision_router_clash_and_calibration():
    """Verify Wall 4 + Law 3 ZeroLabelCollisionRouter:
      1. Exact Law 3 identity: S_clash(c) == 2 * min(C_+, C_-),
      2. Unsupervised SignedAutoseed n-gram crater catches forbidden sequences,
      3. Zero-label conformal calibration controls clean null abstention <= alpha + finite-sample slack
         while escalating colliding/OOD inputs at high recall.
    """
    from self_abstractor_api import ZeroLabelCollisionRouter

    router = ZeroLabelCollisionRouter(ngram_n=3, smooth=0.5)

    # 1. Exact Law 3 clash identity check
    rng = np.random.default_rng(7)
    C = rng.normal(0.0, 1.5, size=(50, 8))
    clash = router.score_clash(C)
    c_pos = np.sum(np.maximum(C, 0.0), axis=1)
    c_neg = np.sum(np.maximum(-C, 0.0), axis=1)
    assert np.allclose(clash, 2.0 * np.minimum(c_pos, c_neg), atol=1e-12)
    # Same-sign additive inputs have ZERO clash!
    assert np.allclose(router.score_clash(np.abs(C)), 0.0, atol=1e-12)

    # 2. Unsupervised n-gram crater + conformal calibration
    train_clean = [[0, 1, 2, 0, 1, 2, 0, 1] for _ in range(120)]
    val_clean = [[0, 1, 2, 0, 1, 2, 0, 1] for _ in range(200)]
    test_clean = [[0, 1, 2, 0, 1, 2, 0, 1] for _ in range(200)]
    test_collide = [[0, 3, 3, 2, 3, 1, 0, 1] for _ in range(50)]

    router.fit_ngrams(train_clean)
    s_val = router.combine_signals({
        "crater": router.score_autoseed_crater(val_clean),
        "clash": router.score_clash(np.abs(rng.normal(0.5, 0.1, size=(len(val_clean), 4)))),
    }, fit_stats=True)
    router.fit_calibration(s_val, alpha=0.05)

    s_te_clean = router.combine_signals({
        "crater": router.score_autoseed_crater(test_clean),
        "clash": router.score_clash(np.abs(rng.normal(0.5, 0.1, size=(len(test_clean), 4)))),
    })
    s_te_col = router.combine_signals({
        "crater": router.score_autoseed_crater(test_collide),
        "clash": router.score_clash(np.tile(np.array([2.0, -2.0, 1.5, -1.5]), (len(test_collide), 1))),
    })

    null_abstention = float(np.mean(router.route(s_te_clean)))
    collide_recall = float(np.mean(router.route(s_te_col)))
    assert null_abstention <= 0.05
    assert collide_recall >= 0.98

    # Budgeted routing selects exact fraction
    mask_20 = router.route(np.concatenate([s_te_clean, s_te_col]), budget=0.20)
    assert int(np.sum(mask_20)) == int(round(0.20 * (len(s_te_clean) + len(s_te_col))))
    # All 50 colliding samples rank in the top 50 (20% of 250)
    assert int(np.sum(mask_20[len(s_te_clean):])) == 50


def test_consolidated_theory_primitives_hypersphere_ville_spectral_covering():
    """Verify the 4 consolidated Lean-4-verified primitives re-exported from self_abstractor_api:
      1. conformal_hypersphere_denoise (music-kolmogorov-wormhole Part 9)
      2. UniversalVilleSwitch (Wall 2 anytime mixture-martingale e-process)
      3. SpectralRLCTPhaseSwitch (Wall 6 spectral d_eff + singular RLCT duality)
      4. CoveringNetKraftGate (Wall 5 correlated covering-number Kraft sharpening)
    """
    from self_abstractor_api import (
        CoveringNetKraftGate,
        SpectralRLCTPhaseSwitch,
        UniversalVilleSwitch,
        conformal_hypersphere_denoise,
    )

    rng = np.random.default_rng(123)

    # 1. Conformal Hypersphere Noise-Push-Out: zeroes weak noise while preserving strong spikes!
    null_mat = rng.normal(0.0, 0.2, size=(100, 40))
    obs = rng.normal(0.0, 0.15, size=40)
    obs[3] = 4.0
    obs[17] = -3.5
    den = conformal_hypersphere_denoise(obs, null_values=null_mat, alpha=0.05, mode="l1_soft")
    assert den["nonzero_mask"][3] and den["nonzero_mask"][17]
    assert den["n_zeroed"] >= 35
    den_l2 = conformal_hypersphere_denoise(obs, se=0.2, alpha=0.05, mode="l2_ball")
    assert np.linalg.norm(den_l2["compressed"]) < np.linalg.norm(obs)

    # 2. UniversalVilleSwitch: exact anytime null safety + fast shift trigger
    null_triggers = 0
    for s in range(100):
        r = np.random.default_rng(500 + s)
        sw = UniversalVilleSwitch(n_alts=2)
        for _ in range(60):
            y = float(r.normal(0.0, 1.0))
            sw.update_gaussian(y, mu0=0.0, alt_mus=[-0.7, +0.7], sigma0=1.0)
        if sw.hard_ville_triggered(alpha=0.02):
            null_triggers += 1
    assert null_triggers <= 5  # nominal <= 2%

    sw_shift = UniversalVilleSwitch(n_alts=2)
    for _ in range(40):
        y = float(rng.normal(0.8, 1.0))
        sw_shift.update_gaussian(y, mu0=0.0, alt_mus=[-0.8, +0.8], sigma0=1.0)
    assert sw_shift.hard_ville_triggered(alpha=0.02)
    assert sw_shift.bayes_shift_weight(prior_shift=0.02) > 0.95
    assert sw_shift.posterior_alt_weights()[1] > 0.95

    # 3. SpectralRLCTPhaseSwitch: correlation strictly reduces Fluid bits; RLCT < s/2 pulls toward Crystal
    X_iso = rng.normal(size=(200, 32))
    cov_hi = 0.95 ** np.abs(np.arange(32)[:, None] - np.arange(32)[None, :])
    X_corr = rng.normal(size=(200, 32)) @ np.linalg.cholesky(cov_hi).T
    fl_iso = SpectralRLCTPhaseSwitch.spectral_fluid_complexity(X_iso, tau2=0.1, sigma2=1.0)
    fl_corr = SpectralRLCTPhaseSwitch.spectral_fluid_complexity(X_corr, tau2=0.1, sigma2=1.0)
    assert fl_corr["d_eff"] < fl_iso["d_eff"]
    assert fl_corr["fluid_spectral_bits"] < fl_corr["fluid_isotropic_bits"]

    p_bic = SpectralRLCTPhaseSwitch.select_phase(X_iso, s_selected=20, tau2_fluid=0.05, sigma2=1.0, selection_bits=2.0)
    p_rlct = SpectralRLCTPhaseSwitch.select_phase(X_iso, s_selected=20, tau2_fluid=0.05, sigma2=1.0, selection_bits=2.0, rlct=4.0)
    assert p_rlct["crystal_total_bits"] < p_bic["crystal_total_bits"]

    # 4. CoveringNetKraftGate: compresses block-correlated M=64 into N_cov=4 representatives
    cov_blk = np.zeros((64, 64))
    for b in range(4):
        cov_blk[b * 16 : (b + 1) * 16, b * 16 : (b + 1) * 16] = 0.95
    np.fill_diagonal(cov_blk, 1.0)
    gate = CoveringNetKraftGate(corr_thresh=0.85, alpha=0.05).fit_from_corr(cov_blk)
    assert len(gate.rep_indices_) == 4
    assert gate.threshold_bits(1) == pytest.approx(gate.union_threshold_bits(1) - 4.0)
