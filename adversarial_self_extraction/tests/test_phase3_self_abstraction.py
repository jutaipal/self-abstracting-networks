"""Unit tests for Phase 3 self-abstraction operators (`run_cap`, `macro_chain`, `token_set_prev`,
`propose_meta_class_merges`) and permutation-equivariant `GraphMPNN2WL` critic."""
from __future__ import annotations

import numpy as np
import torch

from adversarial_self_extraction.core.discriminators import GraphMPNN2WL
from adversarial_self_extraction.core.interfaces import Rule
from adversarial_self_extraction.core.rule_ebm import (
    _eval_rule_delta_on_seq,
    _eval_rule_delta_step,
    fit_causal_rule_model,
)
from adversarial_self_extraction.core.self_abstraction import (
    extract_macro_motifs_from_rules,
    propose_meta_class_merges,
)


def test_phase3_causal_rules_step_and_batch_equivalence():
    rng = np.random.default_rng(17)
    seq = rng.integers(0, 6, size=24, dtype=np.int64)
    rules = [
        Rule("rc_any", "run_cap", "universal run cap", {"type": "run_cap", "tok": -1, "min_run": 2}),
        Rule("rc_tok", "run_cap", "tok run cap", {"type": "run_cap", "tok": 2, "min_run": 2}),
        Rule("mc", "macro_chain", "macro chain", {"type": "macro_chain", "macro_ctx": [1, 3], "gap": 2, "nxt": 4}),
        Rule("ts", "token_set_prev", "meta class", {"type": "token_set_prev", "lag": 1, "prev_set": [0, 1], "nxt_list": [4, 5]}),
    ]
    for r in rules:
        batch = _eval_rule_delta_on_seq(r.spec, seq, vocab_size=6)
        for t in range(len(seq)):
            step = _eval_rule_delta_step(r.spec, seq[:t], t, len(seq), vocab_size=6)
            assert np.allclose(batch[t], step), f"Mismatch at t={t} for {r.rule_id}"

    # Verify exact model fitting & sampling with universal run_cap
    seqs = [rng.integers(0, 4, size=16, dtype=np.int64) for _ in range(30)]
    m = fit_causal_rule_model(vocab_size=4, seq_len=16, rules=rules[:2], train_samples=seqs)
    samps = m.sample(8, rng)
    assert len(samps) == 8 and m.mean_nll_bits(seqs) > 0.0


def test_graph_mpnn_2wl_permutation_invariance():
    torch.manual_seed(0)
    net = GraphMPNN2WL(in_channels=6, hidden=24).eval()
    rng = np.random.default_rng(23)
    N = 7
    A = np.zeros((2, 6, N, N), dtype=np.float32)
    for b in range(2):
        A[b, 0] = (rng.random((N, N)) < 0.25).astype(np.float32)
        A[b, 1] = (rng.random((N, N)) < 0.20).astype(np.float32)
        np.fill_diagonal(A[b, 0], 0.0)
        np.fill_diagonal(A[b, 1], 0.0)
        for u in range(N):
            A[b, 2 + (u % 4), u, u] = 1.0

    perm = np.array([3, 0, 5, 1, 6, 2, 4])
    A_perm = A[:, :, perm, :][:, :, :, perm]
    with torch.no_grad():
        y1 = net(torch.as_tensor(A))
        y2 = net(torch.as_tensor(A_perm))
    assert torch.allclose(y1, y2, atol=1e-5), f"GraphMPNN2WL not permutation invariant: {y1} vs {y2}"


def test_macro_motif_extraction_and_meta_class_merge():
    rules = [
        Rule("r1", "ngram", "a->c", {"type": "ngram", "ctx": [0], "nxt": 2}, polarity=1, weight=1.1),
        Rule("r2", "ngram", "b->c", {"type": "ngram", "ctx": [1], "nxt": 2}, polarity=1, weight=1.0),
        Rule("r3", "ngram", "d->e", {"type": "ngram", "ctx": [3, 4], "nxt": 5}, polarity=1, weight=1.5),
    ]
    macros = extract_macro_motifs_from_rules(rules)
    assert len(macros) == 3 and macros[0][1] == (3, 4, 5)
    merges = propose_meta_class_merges(rules, vocab_size=6, cycle=2)
    assert len(merges) == 1
    assert set(merges[0].remove_rule_ids) == {"r1", "r2"}
