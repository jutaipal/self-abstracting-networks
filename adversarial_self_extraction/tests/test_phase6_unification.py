"""Unit tests for Phase 6 unified mechanisms consolidated into core/:
  1. `ema_regime` and transformation-preserving shifted/within-voice `motif_copy`
     exact batch-vs-step parity.
  2. Effective-Rank M_eff participation ratio & non-double-counting `kraft_meff` gate.
  3. `CrystalFluidHybridModel` normalization, Zero-Label Selective Fluid Routing,
     and closed-loop Two-Way Fluid -> Crystal Crystallization.
  4. Bounded 1-out/1-in Hamming-2 `replace_swap` wormhole move escaping a coarse-vs-fine
     MDL barrier.
"""
from __future__ import annotations

import math
import numpy as np

from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.fluid_hybrid import (
    CrystalFluidHybridModel,
    crystallize_fluid_to_crystal,
    fit_1bit_crystal_fluid_hybrid,
)
from adversarial_self_extraction.core.interfaces import CandidateProposal, Rule
from adversarial_self_extraction.core.lifecycle import (
    effective_candidate_rank,
    evaluate_proposal_mdl_gate,
    kraft_residual_selection_bits,
)
from adversarial_self_extraction.core.rule_ebm import (
    _eval_rule_delta_on_seq,
    _eval_rule_delta_step,
    fit_causal_rule_model,
)
from adversarial_self_extraction.domains.music import MusicDomainAdapter


def test_ema_regime_and_shifted_motif_copy_batch_vs_step():
    rng = np.random.default_rng(123)
    V, L = 16, 28
    seq = rng.integers(0, V, size=L, dtype=np.int64)
    # Plant both exact and shifted motif repeats inside seq
    seq[10] = seq[2]
    seq[11] = seq[3]
    seq[18] = (seq[10] // 8) * 8 + ((seq[10] % 8 + 1) % 8)
    seq[19] = (seq[11] // 8) * 8 + ((seq[11] % 8 + 1) % 8)
    seq[4:8] = 5  # boost EMA for token 5

    specs = [
        {"type": "ema_regime", "src": 5, "nxt": 9, "thresh": 0.18, "decay": 0.75},
        {"type": "motif_copy", "period": 8},
        {"type": "motif_copy", "period": 8, "shift": 0},
        {"type": "motif_copy", "period": 8, "shift": 1, "block_size": 0},
        {"type": "motif_copy", "period": 8, "shift": 1, "block_size": 8},
        {"type": "motif_copy", "period": 8, "shift": -1, "block_size": 8},
    ]
    for spec in specs:
        batch = _eval_rule_delta_on_seq(spec, seq, V)
        step = np.zeros_like(batch)
        for t in range(L):
            step[t] = _eval_rule_delta_step(spec, seq[:t], t, L, V)
        assert np.allclose(batch, step, atol=1e-12), f"Batch vs step mismatch for {spec}"

    # Verify shift=0 matches omitted shift bit-for-bit
    b0 = _eval_rule_delta_on_seq({"type": "motif_copy", "period": 8}, seq, V)
    b1 = _eval_rule_delta_on_seq({"type": "motif_copy", "period": 8, "shift": 0}, seq, V)
    assert np.array_equal(b0, b1)
    # Verify block_size=8 shifted copy never crosses voice boundary {0..7} <-> {8..15}
    b_voice = _eval_rule_delta_on_seq({"type": "motif_copy", "period": 8, "shift": 1, "block_size": 8}, seq, V)
    assert b_voice[19, (seq[11] // 8) * 8 + ((seq[11] % 8 + 1) % 8)] == 1.0


def test_effective_candidate_rank_and_kraft_meff():
    rng = np.random.default_rng(7)
    N = 200
    col = rng.normal(size=(N, 1))
    # 10 identical copies -> M_eff == 1.0
    m_dup = effective_candidate_rank(np.repeat(col, 10, axis=1))
    assert abs(m_dup - 1.0) < 1e-6

    # 8 orthogonal columns -> M_eff == 8.0
    Q, _ = np.linalg.qr(rng.normal(size=(N, 8)))
    m_orth = effective_candidate_rank(Q)
    assert abs(m_orth - 8.0) < 0.15

    # Eigenvalues are [4, 4, 1, 1] => exact participation ratio = (10^2)/(16+16+1+1) = 100/34 ~= 2.941
    mix = np.hstack([np.repeat(Q[:, :2], 4, axis=1), Q[:, 2:4]])
    m_mix = effective_candidate_rank(mix)
    assert abs(m_mix - (100.0 / 34.0)) < 0.15

    # Residual Kraft surcharge subtracts structural complexity already paid in L(M)
    s_no_struct = kraft_residual_selection_bits(m_eff=10.0, round_step=1, delta_struct_bits=0.0, alpha=0.05)
    s_with_struct = kraft_residual_selection_bits(m_eff=10.0, round_step=1, delta_struct_bits=18.0, alpha=0.05)
    assert s_no_struct > 8.0
    assert s_with_struct == 0.0  # 9.64b - 18b -> 0 (already fully paid by L(M))


def test_crystal_fluid_hybrid_and_two_way_crystallization():
    rng = np.random.default_rng(42)
    V, L = 6, 20
    # Generate data with a clear causal EMA regime: when token 0 has high recent EMA, token 3 is strongly boosted!
    true_rule = Rule(
        rule_id="true_ema_0_to_3",
        kind="ema_regime",
        description="EMA(0)>=0.18 => 3",
        spec={"type": "ema_regime", "src": 0, "nxt": 3, "thresh": 0.18, "decay": 0.75},
        polarity=1,
        code_bits=12.0,
        weight=2.4,
    )
    from adversarial_self_extraction.core.rule_ebm import CausalRuleGenerativeModel
    gt = CausalRuleGenerativeModel(
        vocab_size=V, seq_len=L, base_logits=np.zeros(V), rules=[true_rule], weights=np.array([2.4])
    )
    train_s = gt.sample(160, rng)
    val_s = gt.sample(80, rng)
    test_s = gt.sample(80, rng)

    empty_crystal = fit_causal_rule_model(V, L, [], train_s)
    hyb, info = fit_1bit_crystal_fluid_hybrid(empty_crystal, train_s, val_s)
    assert info["fluid_activated"] is True
    assert hyb.total_mdl_bits(val_s) < empty_crystal.total_mdl_bits(val_s)

    # Sampling & positive log_prob_bits sanity
    gen = hyb.sample(12, rng)
    assert len(gen) == 12 and all(len(s) == L for s in gen)
    nlls = hyb.log_prob_bits(test_s)
    assert np.all(nlls > 0.0)

    # Zero-label selective routing curve sanity
    rt = hyb.evaluate_selective_routing(val_s, test_s, budgets=(0.0, 0.30, 1.0))
    assert rt["full_fluid_nll"] < rt["crystal_nll"]
    assert 0.0 <= rt["curve"][1]["gain_captured_frac"] <= 1.2

    # Two-way Fluid -> Crystal crystallization must extract ema_reg_0_to_3 and lower pure Crystal MDL!
    crys_hyb, cinfo = crystallize_fluid_to_crystal(empty_crystal, train_s, val_s, max_rounds=2, max_rules_per_round=3)
    assert cinfo["n_crystallized"] >= 1
    assert cinfo["best_pure_crystal_val_mdl"] < cinfo["init_crystal_val_mdl"] - 10.0
    assert cinfo["final_joint_val_mdl"] <= cinfo["init_joint_val_mdl"] + 1e-9
    crys_ids = {r.rule_id for r in cinfo["best_pure_crystal_model"].get_rules()}
    assert "ema_reg_0_to_3" in crys_ids


def test_replace_swap_wormhole_escapes_hamming1_trap():
    """Plant a coarse-vs-fine Hamming-1 MDL barrier:
    Ground truth: [0, 1] -> 2 (exact 2-gram, weight +3.0).
    Initial model starts with a broad proxy [1] -> 2 (1-gram, high code_bits=28 so keeping BOTH
    proxy + fine pays redundant code cost, whereas SWAPPING proxy -> fine strictly drops MDL!).
    """
    rng = np.random.default_rng(99)
    V, L = 5, 18
    from adversarial_self_extraction.core.rule_ebm import CausalRuleGenerativeModel
    true_r = Rule("ng_0_1_to_2", "ngram", "[0,1]=>2", {"type": "ngram", "ctx": [0, 1], "nxt": 2}, code_bits=12.0)
    gt = CausalRuleGenerativeModel(V, L, np.zeros(V), [true_r], np.array([3.2]))
    tr = gt.sample(220, rng)
    va = gt.sample(100, rng)

    # Coarse proxy rule that absorbs part of [0,1]=>2 but is strictly inferior
    coarse_r = Rule("ng_1_to_2", "ngram", "[1]=>2", {"type": "ngram", "ctx": [1], "nxt": 2}, code_bits=10.0)
    adapter = MusicDomainAdapter("wormhole_test", vocab_size=V, seq_len=L)
    m_coarse = adapter.fit_model([coarse_r], tr, rng=rng)

    # Direct 1-out/1-in replace_swap gate test
    swap_prop = CandidateProposal(
        op="replace_swap",
        add_rules=[true_r],
        remove_rule_ids=[coarse_r.rule_id],
        reason="swap coarse [1]=>2 for fine [0,1]=>2",
    )
    dec = evaluate_proposal_mdl_gate(adapter, m_coarse, swap_prop, tr, va, rng=rng, gate_mode="kraft_meff", n_candidates_screened=4.0)
    assert dec.accepted and dec.new_model is not None
    assert dec.delta_mdl_bits < -20.0
    final_ids = {r.rule_id for r in dec.new_model.get_rules()}
    assert final_ids == {"ng_0_1_to_2"}
