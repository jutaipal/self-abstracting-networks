"""Smoke & unit tests for the domain-agnostic Adversarial Self-Extraction core engine."""
from __future__ import annotations

import numpy as np
from adversarial_self_extraction.core.autoseed_baseline import extract_autoseed_oneshot_model
from adversarial_self_extraction.core.discriminators import train_neural_discriminator
from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor, select_most_informative_intervention
from adversarial_self_extraction.core.interfaces import DomainAdapter, GenerativeModel, Rule
from adversarial_self_extraction.core.neural_baseline import MarkovStatisticalModel, NeuralAutoregressiveBaseline
from adversarial_self_extraction.core.rule_ebm import (
    CausalRuleGenerativeModel,
    evaluate_rule_on_sequences,
    fit_causal_rule_model,
    mine_sequence_and_grid_candidates,
    propose_sequence_fragment_and_specialise,
    propose_sequence_merges,
)


class _ToyAdapter(DomainAdapter):
    name = "toy_smoke"
    tensor_ndim = 2

    def __init__(self, vocab_size: int = 4, seq_len: int = 24):
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    def to_tensor(self, samples):
        arr = np.zeros((len(samples), self.vocab_size, self.seq_len), dtype=np.float32)
        for i, s in enumerate(samples):
            arr[i, s, np.arange(self.seq_len)] = 1.0
        return arr

    def summary_features(self, samples):
        feats = []
        for s in samples:
            c = np.bincount(s, minlength=self.vocab_size) / float(len(s))
            bi = np.zeros(self.vocab_size * self.vocab_size)
            for t in range(len(s) - 1):
                bi[s[t] * self.vocab_size + s[t + 1]] += 1.0
            bi /= max(1.0, len(s) - 1)
            feats.append(np.concatenate([c, bi]))
        return np.stack(feats).astype(np.float32)

    def initial_model(self, train_samples, rng):
        return fit_causal_rule_model(self.vocab_size, self.seq_len, [], train_samples)

    def fit_model(self, rules, train_samples, rng, base_model=None):
        return fit_causal_rule_model(self.vocab_size, self.seq_len, rules, train_samples)

    def evaluate_rule(self, rule, samples):
        return evaluate_rule_on_sequences(rule, samples, self.vocab_size)

    def propose_emerge_candidates(self, real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng):
        return mine_sequence_and_grid_candidates(
            real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg,
            vocab_size=self.vocab_size, current_rules=current_rules, cycle=cycle,
            max_ngram=3, max_lag=6, enable_balance_rules=False,
        )

    def propose_fragment_candidates(self, rule, real_samples, gen_samples, log_odds_real, log_odds_gen, cycle, rng):
        return propose_sequence_fragment_and_specialise(rule, real_samples, log_odds_real, self.vocab_size, cycle)

    def propose_merge_candidates(self, current_rules, cycle):
        return propose_sequence_merges(current_rules, self.vocab_size, cycle)

    def sample_distance(self, a, b):
        return float(np.mean(np.asarray(a) != np.asarray(b)))


def test_end_to_end_ase_recovers_omitted_rule():
    rng = np.random.default_rng(7)
    V, L = 4, 24
    # Ground truth: 2 rules — local positive rule (0->1) AND distal lag-4 rule (x[t-4]==2 -> x[t]==3)
    gt_rules = [
        Rule("ngram_0_to_1", "ngram", "0->1", {"type": "ngram", "ctx": [0], "nxt": 1}, polarity=+1, weight=2.5),
        Rule("lag4_2_to_3", "lag_pair", "x[t-4]=2 -> 3", {"type": "lag_pair", "lag": 4, "src": 2, "dst": 3}, polarity=+1, weight=2.8),
    ]
    gt_model = CausalRuleGenerativeModel(V, L, np.zeros(V), gt_rules, np.array([2.5, 2.8]))
    tr = gt_model.sample(500, rng)
    va = gt_model.sample(200, rng)
    te = gt_model.sample(200, rng)

    # Deliberately omit lag4_2_to_3 from initial model!
    adapter = _ToyAdapter(V, L)
    init_m = adapter.fit_model([gt_rules[0].clone()], tr, rng)
    cfg = ASEConfig(max_cycles=4, disc_epochs=14, seed=7, verbose=True)
    res = AdversarialSelfExtractor(adapter, cfg).run(tr, va, initial_model=init_m)

    found_ids = {r.rule_id for r in res.final_model.get_rules()}
    assert "lag4_2_to_3" in found_ids, f"Expected omitted rule lag4_2_to_3, got {found_ids}"
    assert res.final_model.mean_nll_bits(te) < init_m.mean_nll_bits(te) - 0.5

    # Also test baselines B, C, E + EIG intervention selector
    mb = MarkovStatisticalModel(V, L, order=1).fit(tr)
    mc = extract_autoseed_oneshot_model(tr, V, L, seed=7)
    me = NeuralAutoregressiveBaseline(V, L, d_model=32, n_layers=1, epochs=8, seed=7).fit(tr, va)
    assert mb.mean_nll_bits(te) > 0 and mc.mean_nll_bits(te) > 0 and me.mean_nll_bits(te) > 0

    eig = select_most_informative_intervention(
        [init_m, res.final_model],
        [{"probe": "x0=2"}, {"probe": "x0=0"}],
        lambda m, iv: np.array([0.8, 0.2]) if (iv["probe"] == "x0=2" and len(m.get_rules()) > 1) else np.array([0.5, 0.5]),
    )
    assert eig["uncertain"] and eig["best_intervention"]["probe"] == "x0=2"


if __name__ == "__main__":
    test_end_to_end_ase_recovers_omitted_rule()
    print("ALL CORE SMOKE TESTS PASSED!")
