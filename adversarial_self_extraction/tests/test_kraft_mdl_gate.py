"""Unit tests for the Problem-1 Anytime Telescoping Kraft Guard in ASE `core/lifecycle.py` & `core/engine.py`."""
from __future__ import annotations

import numpy as np

from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.interfaces import CandidateProposal, Rule
from adversarial_self_extraction.core.lifecycle import (
    evaluate_proposal_mdl_gate,
    kraft_selection_bits,
    kraft_weight,
)
from adversarial_self_extraction.domains.music import MusicDomainAdapter


def test_telescoping_kraft_weights_and_monotonicity():
    for T in (1, 10, 50):
        s = sum(kraft_weight(t) for t in range(1, T + 1))
        assert abs(s - T / (T + 1.0)) < 1e-12
        assert s < 1.0
    assert kraft_selection_bits(20, 2, 0.05) > kraft_selection_bits(5, 2, 0.05)
    assert kraft_selection_bits(10, 4, 0.05) > kraft_selection_bits(10, 1, 0.05)


def test_kraft_gate_blocks_weak_noise_and_accepts_true_signal():
    rng = np.random.default_rng(123)
    adapter = MusicDomainAdapter("synth_test", vocab_size=4, seq_len=16)

    # 1. Pure uniform random null: Kraft gate must accept 0 phantom rules over 3 cycles!
    null_tr = [rng.integers(0, 4, size=16, dtype=np.int64) for _ in range(120)]
    null_va = [rng.integers(0, 4, size=16, dtype=np.int64) for _ in range(80)]
    cfg = ASEConfig(
        max_cycles=2,
        disc_epochs=6,
        gate_mode="kraft",
        kraft_alpha=0.05,
        prefer_gpu=False,
        verbose=False,
        seed=123,
    )
    res_null = AdversarialSelfExtractor(adapter, cfg).run(null_tr, null_va)
    assert len(res_null.final_model.get_rules()) == 0, f"Expected 0 null rules, got {res_null.final_model.get_rules()}"

    # 2. Strong deterministic bigram rule (0 -> 1 with prob 0.90): Kraft gate accepts it cleanly!
    def _sample_sig(n: int):
        out = []
        for _ in range(n):
            s = np.zeros(16, dtype=np.int64)
            s[0] = int(rng.integers(0, 4))
            for t in range(1, 16):
                if s[t - 1] == 0 and rng.random() < 0.90:
                    s[t] = 1
                else:
                    s[t] = int(rng.integers(0, 4))
            out.append(s)
        return out

    sig_tr = _sample_sig(160)
    sig_va = _sample_sig(100)
    base_m = adapter.initial_model(sig_tr, rng)
    r_true = Rule(
        rule_id="ng2_0_1",
        kind="ngram",
        description="0 -> 1 (+)",
        spec={"type": "ngram", "ctx": (0,), "nxt": 1},
        polarity=1,
        code_bits=6.0,
    )
    dec = evaluate_proposal_mdl_gate(
        adapter,
        base_m,
        CandidateProposal(op="emerge", add_rules=[r_true]),
        sig_tr,
        sig_va,
        rng=rng,
        gate_mode="kraft",
        n_candidates_screened=16,
        round_step=1,
        kraft_alpha=0.05,
    )
    assert dec.accepted and dec.new_model is not None
    assert dec.required_margin_bits >= kraft_selection_bits(16, 1, 0.05) - 1e-6


if __name__ == "__main__":
    test_telescoping_kraft_weights_and_monotonicity()
    test_kraft_gate_blocks_weak_noise_and_null()
    print("ASE KRAFT GATE TESTS PASSED!")
