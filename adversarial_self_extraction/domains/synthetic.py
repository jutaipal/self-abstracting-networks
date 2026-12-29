"""Benchmark 1: Synthetic Worlds with Known Ground Truth.

Implements five synthetic world families sharing one clean DomainAdapter interface:
  1. recursive_grammar:           Nested bracket/motif PCFG with stack closure & forbidden mismatches.
  2. cellular_automaton:          2D spacetime stochastic Elementary CA (Rule 110) + rare 2-row exception.
  3. interacting_dynamics:        Coupled multi-agent discrete-state oscillators + repulsive collision + burst.
  4. hierarchical_rare_exception: Multi-level rule hierarchy + forbidden motif + distal lag + rare (~3-4%) exception.
  5. observational_equivalence:   Confounded observationally indistinguishable mechanisms requiring EIG interventions.

Ground-truth rules are strictly quarantined inside `evaluate_ground_truth()` and NEVER
exposed to ASE during discovery or model selection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..core.interfaces import CandidateProposal, DomainAdapter, GenerativeModel, Rule
from ..core.rule_ebm import (
    CausalRuleGenerativeModel,
    evaluate_rule_on_sequences,
    fit_causal_rule_model,
    mine_sequence_and_grid_candidates,
    propose_sequence_fragment_and_specialise,
    propose_sequence_merges,
)


@dataclass
class SyntheticWorldSpec:
    world_type: str
    vocab_size: int
    seq_len: int
    grid_shape: Optional[Tuple[int, int]]
    n_agents: Optional[int]
    noise: float
    complexity: int
    gt_rules: List[Rule]
    rare_rule_ids: List[str]
    negative_rule_ids: List[str]
    gt_model: CausalRuleGenerativeModel
    oracle_sampler: Any  # Optional exact custom ground-truth sampler


def _noise_to_temp(noise: float) -> float:
    """Convert noise level eta in [0, 0.35] into inverse-temperature scaling for GT weights."""
    # noise=0.02 -> sharp rules (scale=1.0), noise=0.08 -> 0.80, noise=0.18 -> 0.55
    return max(0.30, 1.0 - 2.4 * float(noise))


def build_synthetic_world(
    world_type: str,
    noise: float = 0.05,
    complexity: int = 4,
    seed: int = 0,
) -> SyntheticWorldSpec:
    """Construct a ground-truth synthetic world with controllable noise and complexity."""
    scale = _noise_to_temp(noise)

    if world_type == "recursive_grammar":
        V, L = 6, 24  # 0='(', 1=')', 2='[', 3=']', 4='a', 5='b'
        base = np.array([0.35, -0.2, 0.30, -0.2, 0.25, 0.15], dtype=np.float64)
        all_rules = [
            Rule("bal_forbid_unmatched_close_0x1_2x3", "balance_match",
                 "FORBID unmatched close ) or ]",
                 {"type": "balance_match", "pairs": [[0, 1], [2, 3]], "mode": "forbid_unmatched_close"},
                 polarity=-1, weight=-4.8 * scale),
            Rule("bal_match_top_0x1_2x3", "balance_match",
                 "MATCH top-of-stack close ) or ]",
                 {"type": "balance_match", "pairs": [[0, 1], [2, 3]], "mode": "match_top"},
                 polarity=+1, weight=2.4 * scale),
            Rule("bal_force_close_near_end_0x1_2x3", "balance_match",
                 "FORCE close open brackets near end",
                 {"type": "balance_match", "pairs": [[0, 1], [2, 3]], "mode": "force_close_near_end"},
                 polarity=+1, weight=5.2 * scale),
            Rule("bal_forbid_open_near_end_0x1_2x3", "balance_match",
                 "FORBID opening bracket when remaining < depth",
                 {"type": "balance_match", "pairs": [[0, 1], [2, 3]], "mode": "forbid_open_near_end"},
                 polarity=-1, weight=-5.0 * scale),
            Rule("ngram_0_to_4", "ngram", "IF '(' THEN 'a' (+)",
                 {"type": "ngram", "ctx": [0], "nxt": 4}, polarity=+1, weight=2.2 * scale),
            Rule("ngram_2_to_5", "ngram", "IF '[' THEN 'b' (+)",
                 {"type": "ngram", "ctx": [2], "nxt": 5}, polarity=+1, weight=2.1 * scale),
            Rule("ngram_4_4_to_4", "ngram", "FORBID 'aaa' (-)",
                 {"type": "ngram", "ctx": [4, 4], "nxt": 4}, polarity=-1, weight=-3.2 * scale),
            Rule("lag4_4_to_5", "lag_pair", "IF x[t-4]='a' THEN 'b' (+)",
                 {"type": "lag_pair", "lag": 4, "src": 4, "dst": 5}, polarity=+1, weight=1.8 * scale),
        ]
        k_use = max(4, min(len(all_rules), complexity + 2))
        rules = all_rules[:k_use]
        w = np.array([r.weight for r in rules], dtype=np.float64)
        gt = CausalRuleGenerativeModel(V, L, base, rules, w)
        return SyntheticWorldSpec(
            world_type=world_type, vocab_size=V, seq_len=L, grid_shape=None, n_agents=None,
            noise=noise, complexity=complexity, gt_rules=rules,
            rare_rule_ids=["bal_force_close_near_end_0x1_2x3", "ngram_4_4_to_4"],
            negative_rule_ids=[r.rule_id for r in rules if r.polarity < 0],
            gt_model=gt, oracle_sampler=None,
        )

    if world_type == "cellular_automaton":
        # 2D spacetime grid T=8, W=6 (L=48), V=2: Stochastic Rule 110 + rare 2-row-back exception!
        # Rule 110: (111)->0, (110)->1, (101)->1, (100)->0, (011)->1, (010)->1, (001)->1, (000)->0
        V = 2
        T, W = 8, 6
        L = T * W
        base = np.array([0.4, -0.4], dtype=np.float64)
        r110_ones = [(1, 1, 0), (1, 0, 1), (0, 1, 1), (0, 1, 0), (0, 0, 1)]
        r110_zeros = [(1, 1, 1), (1, 0, 0), (0, 0, 0)]
        rules: List[Rule] = []
        for (l, c, r) in r110_ones:
            rules.append(Rule(
                f"ca_{l}{c}{r}_to_1", "grid_ca", f"Rule110 ({l},{c},{r}) -> 1 (+)",
                {"type": "grid_ca", "stencil": [l, c, r], "nxt": 1},
                polarity=+1, weight=3.6 * scale,
            ))
        for (l, c, r) in r110_zeros[: max(1, min(3, complexity - 1))]:
            rules.append(Rule(
                f"ca_{l}{c}{r}_to_1", "grid_ca", f"Rule110 FORBID ({l},{c},{r}) -> 1 (-)",
                {"type": "grid_ca", "stencil": [l, c, r], "nxt": 1},
                polarity=-1, weight=-3.0 * scale,
            ))
        # Rare spacetime exception (~5%): when (1,1,0) AND cell 2 rows back at same col == 1, flip to 0!
        rare_exc = Rule(
            "caexc_ca_110_to_1_dt2_dc0_v1_to_0", "grid_ca_exc",
            "RARE CA EXCEPTION: (1,1,0) & cell(t-2,c)==1 -> 0",
            {"type": "grid_ca_exc", "stencil": [1, 1, 0], "guard_dt": 2, "guard_dc": 0, "guard_val": 1, "nxt": 0},
            polarity=+1, weight=6.2 * scale,
        )
        if complexity >= 3:
            rules.append(rare_exc)
        w = np.array([r.weight for r in rules], dtype=np.float64)
        gt = CausalRuleGenerativeModel(V, L, base, rules, w, grid_shape=(T, W))
        return SyntheticWorldSpec(
            world_type=world_type, vocab_size=V, seq_len=L, grid_shape=(T, W), n_agents=None,
            noise=noise, complexity=complexity, gt_rules=rules,
            rare_rule_ids=[rare_exc.rule_id] if complexity >= 3 else [],
            negative_rule_ids=[r.rule_id for r in rules if r.polarity < 0],
            gt_model=gt, oracle_sampler=None,
        )

    if world_type == "interacting_dynamics":
        # M=4 coupled discrete oscillators, T=8 steps (L=32), V=4 states
        V, M, T = 4, 4, 8
        L = T * M
        base = np.zeros(V, dtype=np.float64)
        all_rules = [
            # Self-advance clock: s -> (s+1)%4
            Rule("agent_off0_s0_self-1_to_1", "coupled_agent", "Self clock 0->1",
                 {"type": "coupled_agent", "tgt_agent": -1, "src_offset": 0, "src_val": 0, "self_val": -1, "nxt": 1},
                 polarity=+1, weight=2.8 * scale),
            Rule("agent_off0_s1_self-1_to_2", "coupled_agent", "Self clock 1->2",
                 {"type": "coupled_agent", "tgt_agent": -1, "src_offset": 0, "src_val": 1, "self_val": -1, "nxt": 2},
                 polarity=+1, weight=2.8 * scale),
            Rule("agent_off0_s2_self-1_to_3", "coupled_agent", "Self clock 2->3",
                 {"type": "coupled_agent", "tgt_agent": -1, "src_offset": 0, "src_val": 2, "self_val": -1, "nxt": 3},
                 polarity=+1, weight=2.8 * scale),
            # Inter-agent synchronization pull: right neighbor (+1) in state 2 pulls agent to 2
            Rule("agent_off1_s2_self-1_to_2", "coupled_agent", "Sync pull: nbr(+1)=2 -> 2",
                 {"type": "coupled_agent", "tgt_agent": -1, "src_offset": 1, "src_val": 2, "self_val": -1, "nxt": 2},
                 polarity=+1, weight=2.9 * scale),
            # Repulsive collision (negative rule!): if left neighbor (+3 mod 4) is 3, forbid state 0
            Rule("agent_off3_s3_self-1_to_0", "coupled_agent", "Repulsion: nbr(+3)=3 FORBID 0",
                 {"type": "coupled_agent", "tgt_agent": -1, "src_offset": 3, "src_val": 3, "self_val": -1, "nxt": 0},
                 polarity=-1, weight=-3.6 * scale),
            # Rare resonant burst: when self==3 AND nbr(+1)==3, reset burst to 1!
            Rule("agent_off1_s3_self3_to_1", "coupled_agent", "RARE BURST: self=3 & nbr(+1)=3 -> 1",
                 {"type": "coupled_agent", "tgt_agent": -1, "src_offset": 1, "src_val": 3, "self_val": 3, "nxt": 1},
                 polarity=+1, weight=4.6 * scale),
        ]
        k_use = max(3, min(len(all_rules), complexity + 2))
        rules = all_rules[:k_use]
        w = np.array([r.weight for r in rules], dtype=np.float64)
        gt = CausalRuleGenerativeModel(V, L, base, rules, w, n_agents=M)
        return SyntheticWorldSpec(
            world_type=world_type, vocab_size=V, seq_len=L, grid_shape=None, n_agents=M,
            noise=noise, complexity=complexity, gt_rules=rules,
            rare_rule_ids=["agent_off1_s3_self3_to_1"] if k_use >= 6 else [],
            negative_rule_ids=[r.rule_id for r in rules if r.polarity < 0],
            gt_model=gt, oracle_sampler=None,
        )

    if world_type == "hierarchical_rare_exception":
        # Multi-level hierarchy + negative forbidden rule + distal lag + rare (~3-4%) exception
        V, L = 5, 28
        base = np.array([0.2, 0.2, 0.0, 0.1, -0.2], dtype=np.float64)
        all_rules = [
            Rule("ngram_0_1_to_2", "ngram", "General L1: (0,1) -> 2 (+)",
                 {"type": "ngram", "ctx": [0, 1], "nxt": 2}, polarity=+1, weight=3.4 * scale),
            Rule("ngram_2_3_to_4", "ngram", "General L1: (2,3) -> 4 (+)",
                 {"type": "ngram", "ctx": [2, 3], "nxt": 4}, polarity=+1, weight=3.2 * scale),
            Rule("ngram_1_1_to_1", "ngram", "FORBID triple-1: (1,1) -> 1 (-)",
                 {"type": "ngram", "ctx": [1, 1], "nxt": 1}, polarity=-1, weight=-3.8 * scale),
            Rule("lag4_4_to_0", "lag_pair", "Distal L2: x[t-4]=4 -> 0 (+)",
                 {"type": "lag_pair", "lag": 4, "src": 4, "dst": 0}, polarity=+1, weight=2.7 * scale),
            # Rare exception (~3-4% of positions): (0,1)->2 is OVERRIDDEN to 4 when x[t-4]==3!
            Rule("exc_ngram_0_1_to_2_lag4_3_to_4", "context_exc",
                 "RARE EXCEPTION: (0,1) & x[t-4]==3 -> 4 (+)",
                 {"type": "context_exc", "ctx": [0, 1], "guard_lag": 4, "guard_val": 3, "nxt": 4},
                 polarity=+1, weight=5.8 * scale),
            # Periodic recurrence (phrase return every 6 steps)
            Rule("period_copy_6", "period_copy", "L3 Phrase return x[t]==x[t-6] (+)",
                 {"type": "period_copy", "period": 6, "shift": 0}, polarity=+1, weight=1.6 * scale),
        ]
        k_use = max(2, min(len(all_rules), complexity + 1))
        rules = all_rules[:k_use]
        w = np.array([r.weight for r in rules], dtype=np.float64)
        gt = CausalRuleGenerativeModel(V, L, base, rules, w)
        return SyntheticWorldSpec(
            world_type=world_type, vocab_size=V, seq_len=L, grid_shape=None, n_agents=None,
            noise=noise, complexity=complexity, gt_rules=rules,
            rare_rule_ids=["exc_ngram_0_1_to_2_lag4_3_to_4"] if k_use >= 5 else [],
            negative_rule_ids=[r.rule_id for r in rules if r.polarity < 0],
            gt_model=gt, oracle_sampler=None,
        )

    if world_type == "observational_equivalence":
        # Observationally indistinguishable lag-2 vs lag-3 causal mechanism!
        # In observational regime, token 0 ALWAYS occurs in locked pairs (0, 0) at (t-3, t-2)
        # followed by a spacer (not 0) at t-1, so x[t-3]==0 <==> x[t-2]==0 at target sites!
        # True hidden cause is lag2_0_to_2 (seed%2==0) or lag3_0_to_2 (seed%2==1).
        V, L = 4, 20
        true_lag = 2 if (seed % 2 == 0) else 3
        true_rule = Rule(
            f"lag{true_lag}_0_to_2", "lag_pair",
            f"TRUE CAUSAL RULE: x[t-{true_lag}]==0 -> x[t]=2",
            {"type": "lag_pair", "lag": true_lag, "src": 0, "dst": 2},
            polarity=+1, weight=3.8 * scale,
        )
        # Observational sampler generates confounded (0,0) doublets so lag-2 and lag-3
        # have IDENTICAL observational distributions!
        def _obs_sampler(n: int, rng_s: np.random.Generator) -> List[np.ndarray]:
            out = []
            p_trig = 1.0 / (1.0 + math.exp(-3.8 * scale))
            for _ in range(n):
                seq = np.zeros(L, dtype=np.int64)
                # Build blocks of 4: either [0, 0, spacer(1|3), target(2 w.p. p_trig)] or [1|3, 1|3, 1|3, 1|3]
                t = 0
                while t < L:
                    if t + 4 <= L and rng_s.random() < 0.45:
                        seq[t] = 0
                        seq[t + 1] = 0
                        seq[t + 2] = int(rng_s.choice([1, 3]))
                        if rng_s.random() < p_trig:
                            seq[t + 3] = 2
                        else:
                            seq[t + 3] = int(rng_s.choice([1, 3]))
                        t += 4
                    else:
                        seq[t] = int(rng_s.choice([1, 3]))
                        t += 1
                out.append(seq)
            return out

        gt = CausalRuleGenerativeModel(V, L, np.zeros(V), [true_rule], np.array([3.8 * scale]))
        return SyntheticWorldSpec(
            world_type=world_type, vocab_size=V, seq_len=L, grid_shape=None, n_agents=None,
            noise=noise, complexity=1, gt_rules=[true_rule],
            rare_rule_ids=[], negative_rule_ids=[],
            gt_model=gt, oracle_sampler=_obs_sampler,
        )

    raise ValueError(f"Unknown synthetic world_type: {world_type}")


def sample_synthetic_dataset(
    spec: SyntheticWorldSpec,
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int = 0,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    rng = np.random.default_rng(seed)
    sampler = spec.oracle_sampler if spec.oracle_sampler is not None else spec.gt_model.sample
    return sampler(n_train, rng), sampler(n_val, rng), sampler(n_test, rng)


class SyntheticWorldAdapter(DomainAdapter):
    """Domain adapter for all synthetic world families.

    Notice: ASE NEVER reads `self.spec.gt_rules`! Only `evaluate_ground_truth()`
    (called by the independent post-hoc evaluator) inspects `self.spec.gt_rules`.
    """

    def __init__(self, spec: SyntheticWorldSpec):
        self.spec = spec
        self.name = f"synth_{spec.world_type}"
        self.vocab_size = spec.vocab_size
        self.seq_len = spec.seq_len
        self.grid_shape = spec.grid_shape
        self.n_agents = spec.n_agents
        self.tensor_ndim = 3 if spec.grid_shape is not None else 2

    def to_tensor(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        N = len(samples)
        V = self.vocab_size
        if self.grid_shape is not None:
            T, W = self.grid_shape
            arr = np.zeros((N, V, T, W), dtype=np.float32)
            for i, s in enumerate(samples):
                g = np.asarray(s, dtype=np.int64).reshape(T, W)
                for v in range(V):
                    arr[i, v] = (g == v).astype(np.float32)
            return arr
        L = self.seq_len
        arr = np.zeros((N, V, L), dtype=np.float32)
        idx_t = np.arange(L)
        for i, s in enumerate(samples):
            sa = np.asarray(s, dtype=np.int64)
            arr[i, sa, idx_t] = 1.0
        return arr

    def summary_features(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        """Rich domain-neutral statistical summary features for independent tabular critics
        (unigrams, bigrams, lag-2/3/4/6 match rates, bracket balance stats, CA/grid transitions)."""
        V = self.vocab_size
        L = self.seq_len
        feats = []
        for s in samples:
            sa = np.asarray(s, dtype=np.int64)
            uni = np.bincount(sa, minlength=V) / float(L)
            # Bigram matrix flattened
            bi = np.zeros(V * V, dtype=np.float32)
            for t in range(L - 1):
                bi[sa[t] * V + sa[t + 1]] += 1.0
            bi /= max(1.0, L - 1)
            # Lag autocorrelations & period matches
            lags = []
            for d in [2, 3, 4, 6]:
                if d < L:
                    lags.append(float(np.mean(sa[d:] == sa[:-d])))
                else:
                    lags.append(0.0)
            # Pairwise count diffs (captures balance invariants)
            extra = []
            if V >= 4:
                extra.append(float(np.sum(sa == 0) - np.sum(sa == 1)) / L)
                extra.append(float(np.sum(sa == 2) - np.sum(sa == 3)) / L)
                # Prefix min balance
                b01 = np.cumsum((sa == 0).astype(int) - (sa == 1).astype(int))
                extra.append(float(np.min(b01)) / L)
                extra.append(float(np.max(b01)) / L)
            if self.grid_shape is not None:
                T, W = self.grid_shape
                g = sa.reshape(T, W)
                # 8 CA transition frequencies (for binary CA)
                ca_f = np.zeros(16, dtype=np.float32)
                prev = g[:-1]
                left = np.roll(prev, 1, axis=1)
                right = np.roll(prev, -1, axis=1)
                nxt = g[1:]
                code = (left * 4 + prev * 2 + right) * 2 + nxt
                for k in range(16):
                    ca_f[k] = float(np.mean(code == k))
                extra.extend(ca_f.tolist())
            feats.append(np.concatenate([uni, bi, np.array(lags + extra, dtype=np.float32)]))
        return np.stack(feats).astype(np.float32)

    def initial_model(self, train_samples: Sequence[np.ndarray], rng: np.random.Generator) -> GenerativeModel:
        return fit_causal_rule_model(
            self.vocab_size, self.seq_len, [], train_samples,
            grid_shape=self.grid_shape, n_agents=self.n_agents,
        )

    def fit_model(
        self,
        rules: Sequence[Rule],
        train_samples: Sequence[np.ndarray],
        rng: np.random.Generator,
        base_model: Optional[GenerativeModel] = None,
    ) -> GenerativeModel:
        return fit_causal_rule_model(
            self.vocab_size, self.seq_len, rules, train_samples,
            grid_shape=self.grid_shape, n_agents=self.n_agents,
        )

    def evaluate_rule(self, rule: Rule, samples: Sequence[np.ndarray]) -> np.ndarray:
        return evaluate_rule_on_sequences(
            rule, samples, self.vocab_size,
            grid_shape=self.grid_shape, n_agents=self.n_agents,
        )

    def propose_emerge_candidates(
        self,
        real_samples: Sequence[np.ndarray],
        gen_samples: Sequence[np.ndarray],
        w_pos: np.ndarray,
        w_neg: np.ndarray,
        site_attr_pos: np.ndarray,
        site_attr_neg: np.ndarray,
        current_rules: Sequence[Rule],
        cycle: int,
        rng: np.random.Generator,
    ) -> List[Rule]:
        return mine_sequence_and_grid_candidates(
            real_samples=real_samples,
            gen_samples=gen_samples,
            w_pos=w_pos,
            w_neg=w_neg,
            site_attr_pos=site_attr_pos,
            site_attr_neg=site_attr_neg,
            vocab_size=self.vocab_size,
            current_rules=current_rules,
            cycle=cycle,
            grid_shape=self.grid_shape,
            n_agents=self.n_agents,
            max_ngram=3 if self.vocab_size >= 5 else 4,
            max_lag=8,
            enable_balance_rules=(self.grid_shape is None and self.n_agents is None),
            enable_period_rules=(self.grid_shape is None),
        )

    def propose_fragment_candidates(
        self,
        rule: Rule,
        real_samples: Sequence[np.ndarray],
        gen_samples: Sequence[np.ndarray],
        log_odds_real: np.ndarray,
        log_odds_gen: np.ndarray,
        cycle: int,
        rng: np.random.Generator,
    ) -> List[CandidateProposal]:
        return propose_sequence_fragment_and_specialise(
            rule=rule,
            real_samples=real_samples,
            logits_real=log_odds_real,
            vocab_size=self.vocab_size,
            cycle=cycle,
            grid_shape=self.grid_shape,
        )

    def propose_merge_candidates(
        self,
        current_rules: Sequence[Rule],
        cycle: int,
    ) -> List[CandidateProposal]:
        return propose_sequence_merges(current_rules, self.vocab_size, cycle)

    def sample_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.asarray(a) != np.asarray(b)))

    def sample_hash(self, x: np.ndarray) -> str:
        return ",".join(str(int(v)) for v in x)

    def make_defective_generator(
        self,
        train_samples: Sequence[np.ndarray],
        rng: np.random.Generator,
    ) -> GenerativeModel:
        # Deliberately defective: uniform iid unigram model (zero structural rules)
        return self.initial_model(train_samples, rng)

    def evaluate_ground_truth(
        self,
        model: GenerativeModel,
        test_samples: Sequence[np.ndarray],
    ) -> Dict[str, Any]:
        """Hidden oracle evaluation: exact mechanism recovery (precision/recall/F1),
        rare mechanism recovery, negative mechanism recovery, and oracle NLL gap."""
        gt_rules = self.spec.gt_rules
        found_rules = model.get_rules()
        gt_ids = {r.rule_id for r in gt_rules}
        found_ids = {r.rule_id for r in found_rules}

        # Exact + semantic match (handles e.g. CA stencil -> 0 vs negative CA stencil -> 1,
        # or single-pair vs joint-pair balance rules)
        matched_gt = set()
        matched_found = set()
        for gr in gt_rules:
            for fr in found_rules:
                if _rules_semantically_match(gr, fr, self.vocab_size):
                    matched_gt.add(gr.rule_id)
                    matched_found.add(fr.rule_id)

        n_gt = len(gt_ids)
        n_found = len(found_ids)
        recall = float(len(matched_gt) / max(1, n_gt))
        precision = float(len(matched_found) / max(1, n_found)) if n_found > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        rare_ids = set(self.spec.rare_rule_ids)
        rare_rec = float(len(matched_gt & rare_ids) / max(1, len(rare_ids))) if rare_ids else float("nan")
        neg_ids = set(self.spec.negative_rule_ids)
        neg_rec = float(len(matched_gt & neg_ids) / max(1, len(neg_ids))) if neg_ids else float("nan")

        oracle_nll = float(self.spec.gt_model.mean_nll_bits(test_samples))
        model_nll = float(model.mean_nll_bits(test_samples))

        return {
            "n_gt_rules": n_gt,
            "n_found_rules": n_found,
            "matched_gt_ids": sorted(matched_gt),
            "missed_gt_ids": sorted(gt_ids - matched_gt),
            "mechanism_recall": recall,
            "mechanism_precision": precision,
            "mechanism_f1": f1,
            "rare_mechanism_recall": rare_rec,
            "negative_mechanism_recall": neg_rec,
            "oracle_test_nll_bits": oracle_nll,
            "excess_nll_over_oracle_bits": float(model_nll - oracle_nll),
        }


def _rules_semantically_match(gt: Rule, cand: Rule, vocab_size: int) -> bool:
    if gt.rule_id == cand.rule_id:
        return True
    gs, cs = gt.spec, cand.spec
    if gs["type"] != cs["type"]:
        return False
    # For binary CA, stencil->0 (+) is equivalent to stencil->1 (-)
    if gs["type"] == "grid_ca" and vocab_size == 2:
        if gs["stencil"] == cs["stencil"]:
            same_dir = (gs["nxt"] == cs["nxt"] and gt.polarity * cand.polarity > 0)
            opp_dir = (gs["nxt"] != cs["nxt"] and gt.polarity * cand.polarity < 0)
            return bool(same_dir or opp_dir)
    if gs["type"] == "grid_ca_exc" and vocab_size == 2:
        if (gs["stencil"] == cs["stencil"]
                and gs["guard_dt"] == cs["guard_dt"]
                and gs["guard_dc"] == cs["guard_dc"]
                and gs["guard_val"] == cs["guard_val"]):
            return True
    if gs["type"] == "balance_match":
        if gs.get("mode") == cs.get("mode"):
            g_pairs = {tuple(p) for p in gs["pairs"]}
            c_pairs = {tuple(p) for p in cs["pairs"]}
            return len(g_pairs & c_pairs) > 0
    return False
