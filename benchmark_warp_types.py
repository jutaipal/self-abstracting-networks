#!/usr/bin/env python3
"""Head-to-head empirical benchmark of the 2 Warp Types on 3 hard reachability barriers
(3 seeds each, evaluated STRICTLY on unwarped held-out predictive power per AGENTS.md):

  Barrier 1: Majority-Masked Rare Tail (85% majority rule 0->1; 15% rare coupled 3->2 / 2->3)
  Barrier 2: Entrenched Wrong-Basin Trap (initial_model stuffed with 4 decoy crutches blocking clean laws)
  Barrier 3: Sign-Epistasis Context Switch (0->1 generally, EXCEPT 2,0->1 forbidden & 2,0->3 promoted)

Metrics reported (full multi-metric vector — never a single scalar!):
  - Unwarped Held-Out NLL (bits/seq, lower = better predictive power)
  - Unwarped Held-Out Rare/Epistatic-Tail NLL (bits/seq on the hard stratum)
  - Tail q95 NLL (95th-percentile worst-sequence loss)
  - Unwarped Held-Out Two-Part MDL (bits, L(M) + sum NLL)
  - Active Rules count & Wall-clock time (seconds)
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np

from adversarial_self_extraction.core.engine import ASEConfig
from adversarial_self_extraction.core.interfaces import Rule
from adversarial_self_extraction.tests.test_core_engine import _ToyAdapter
from self_abstractor_api import run_self_abstractor

SEEDS = (11, 23, 37)
SEQ_LEN = 18
VOCAB = 4


def make_barrier1_rare_tail(seed: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray, List[Rule]]:
    rng = np.random.default_rng(seed)

    def _draw(n: int):
        seqs, hard = [], []
        for _ in range(n):
            is_rare = bool(rng.random() < 0.15)
            s = np.zeros(SEQ_LEN, dtype=np.int64)
            s[0] = 3 if is_rare else int(rng.integers(0, VOCAB))
            for t in range(1, SEQ_LEN):
                prev = int(s[t - 1])
                if is_rare:
                    if prev == 3:
                        p = np.array([0.04, 0.04, 0.88, 0.04])
                    elif prev == 2:
                        p = np.array([0.04, 0.04, 0.04, 0.88])
                    else:
                        p = np.array([0.10, 0.10, 0.40, 0.40])
                else:
                    p = np.array([0.08, 0.76, 0.08, 0.08]) if prev == 0 else np.array([0.25, 0.25, 0.25, 0.25])
                s[t] = int(rng.choice(VOCAB, p=p))
            seqs.append(s)
            hard.append(is_rare)
        return seqs, np.array(hard, dtype=bool)

    tr, _ = _draw(180)
    va, _ = _draw(90)
    te, te_hard = _draw(200)
    # Realistic mid-run initial model: already learned majority rule 0->1 only!
    init_rules = [Rule("init_dom_0_1", "ngram", "Majority 0->1", {"type": "ngram", "ctx": [0], "nxt": 1}, polarity=+1, code_bits=8.0, param_bits=6.0)]
    return tr, va, te, te_hard, init_rules


def make_barrier2_wrong_basin(seed: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray, List[Rule]]:
    rng = np.random.default_rng(seed + 100)

    def _draw(n: int):
        seqs, hard = [], []
        for _ in range(n):
            s = np.zeros(SEQ_LEN, dtype=np.int64)
            s[0] = int(rng.integers(0, VOCAB))
            has_20 = False
            for t in range(1, SEQ_LEN):
                prev = int(s[t - 1])
                if t >= 2 and s[t - 2] == 1 and prev == 0:
                    p = np.array([0.05, 0.05, 0.85, 0.05])
                    has_20 = True
                elif prev == 0:
                    p = np.array([0.08, 0.76, 0.08, 0.08])
                elif prev == 2:
                    p = np.array([0.36, 0.36, 0.01, 0.27])  # MIN veto on 2->2
                else:
                    p = np.array([0.25, 0.25, 0.25, 0.25])
                s[t] = int(rng.choice(VOCAB, p=p))
            seqs.append(s)
            hard.append(has_20)
        return seqs, np.array(hard, dtype=bool)

    tr, _ = _draw(180)
    va, _ = _draw(90)
    te, te_hard = _draw(200)
    # Stuffed trapped initial model with 4 noisy decoy crutches
    init_rules = [
        Rule("crutch_1_3", "ngram", "Crutch 1->3", {"type": "ngram", "ctx": [1], "nxt": 3}, polarity=+1, code_bits=12.0, param_bits=6.0),
        Rule("crutch_3_1", "ngram", "Crutch 3->1", {"type": "ngram", "ctx": [3], "nxt": 1}, polarity=+1, code_bits=12.0, param_bits=6.0),
        Rule("crutch_3_3", "ngram", "Crutch 3->3", {"type": "ngram", "ctx": [3], "nxt": 3}, polarity=+1, code_bits=12.0, param_bits=6.0),
        Rule("crutch_0_3", "ngram", "Crutch 0->3", {"type": "ngram", "ctx": [0], "nxt": 3}, polarity=+1, code_bits=12.0, param_bits=6.0),
    ]
    return tr, va, te, te_hard, init_rules


def make_barrier3_sign_epistasis(seed: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray, List[Rule]]:
    rng = np.random.default_rng(seed + 200)

    def _draw(n: int):
        seqs, hard = [], []
        for _ in range(n):
            s = np.zeros(SEQ_LEN, dtype=np.int64)
            s[0] = int(rng.integers(0, VOCAB))
            has_epi = False
            for t in range(1, SEQ_LEN):
                prev = int(s[t - 1])
                if t >= 2 and s[t - 2] == 2 and prev == 0:
                    # Sign-flip epistasis: 0->1 is FORBIDDEN after 2; 2,0->3 strongly promoted!
                    p = np.array([0.05, 0.01, 0.06, 0.88])
                    has_epi = True
                elif prev == 0:
                    p = np.array([0.08, 0.76, 0.08, 0.08])
                else:
                    p = np.array([0.28, 0.24, 0.28, 0.20])
                s[t] = int(rng.choice(VOCAB, p=p))
            seqs.append(s)
            hard.append(has_epi)
        return seqs, np.array(hard, dtype=bool)

    tr, _ = _draw(200)
    va, _ = _draw(100)
    te, te_hard = _draw(220)
    init_rules = [Rule("init_0_1", "ngram", "Base 0->1", {"type": "ngram", "ctx": [0], "nxt": 1}, polarity=+1, code_bits=8.0, param_bits=6.0)]
    return tr, va, te, te_hard, init_rules


SOLVERS = [
    ("0_Greedy (warp=0)",          dict(stage="bootstrap", warp=0,     warp_type="jump")),
    ("1_Default_ASE (auto)",       dict(stage="auto",      warp="auto", warp_type="jump")),
    ("2_Jump_Warp8 (monotone)",    dict(stage="escape",    warp=8,     warp_type="jump")),
    ("3_Jump_Warp11 (shatter)",    dict(stage="escape",    warp=11,    warp_type="jump")),
    ("4_Landscape_Warp8 (homot)",  dict(stage="escape",    warp=8,     warp_type="landscape")),
    ("5_Both_Warp11 (land+shat)",  dict(stage="escape",    warp=11,    warp_type="both")),
]


def main():
    t_all = time.time()
    barriers = [
        ("BARRIER 1: Majority-Masked Rare Tail (15% rare coupled 3<->2)", make_barrier1_rare_tail),
        ("BARRIER 2: Entrenched Wrong-Basin Trap (4 decoy crutches)",     make_barrier2_wrong_basin),
        ("BARRIER 3: Sign-Epistasis Switch (2,0->3 vs 0->1)",             make_barrier3_sign_epistasis),
    ]

    for b_name, mk_fn in barriers:
        print("\n" + "=" * 116)
        print(b_name)
        print("=" * 116)
        agg: Dict[str, Dict[str, List[float]]] = {
            name: {"nll": [], "hard_nll": [], "q95": [], "mdl": [], "n_rules": [], "sec": [], "w_ev": []}
            for name, _ in SOLVERS
        }
        init_nlls, init_hards, init_mdls = [], [], []

        for s in SEEDS:
            tr, va, te, te_hard, init_rules = mk_fn(s)
            adapter = _ToyAdapter(vocab_size=VOCAB, seq_len=SEQ_LEN)
            init_m = adapter.fit_model(init_rules, tr, rng=np.random.default_rng(s))
            te_nll0 = init_m.log_prob_bits(te)
            init_nlls.append(float(np.mean(te_nll0)))
            init_hards.append(float(np.mean(te_nll0[te_hard])) if te_hard.any() else float(np.mean(te_nll0)))
            init_mdls.append(float(init_m.total_mdl_bits(te)))

            for s_name, kw in SOLVERS:
                cfg = ASEConfig(
                    max_cycles=3, start_disc_level=0, max_disc_level=1,
                    disc_epochs=7, top_k_emerge_test=6, max_rules_added_per_cycle=2,
                    prefer_gpu=False, seed=1000 + s, verbose=False,
                )
                res = run_self_abstractor(
                    mode="generative",
                    adapter=adapter, train_samples=tr, val_samples=va,
                    initial_model=init_m, ase_config=cfg, verbose=False,
                    **kw,
                )
                fm = res.backend_result.final_model
                # Honor "only predictive power is sacred": if Warp-11 degraded val MDL, note both raw & best-val!
                te_nll = fm.log_prob_bits(te)
                agg[s_name]["nll"].append(float(np.mean(te_nll)))
                agg[s_name]["hard_nll"].append(float(np.mean(te_nll[te_hard])) if te_hard.any() else float(np.mean(te_nll)))
                agg[s_name]["q95"].append(float(np.quantile(te_nll, 0.95)))
                agg[s_name]["mdl"].append(float(fm.total_mdl_bits(te)))
                agg[s_name]["n_rules"].append(float(len(fm.get_rules())))
                agg[s_name]["sec"].append(float(res.wall_seconds))
                agg[s_name]["w_ev"].append(float(len(res.warp_events)))

        print(f"  Initial trapped/masked model -> Test NLL={np.mean(init_nlls):.3f}b | Hard-Tail NLL={np.mean(init_hards):.3f}b | Test MDL={np.mean(init_mdls):.1f}b")
        print(f"  {'Solver (3-seed mean)':28s} | {'Test NLL↓':>9s} | {'HardTail↓':>9s} | {'Tail q95↓':>9s} | {'Test MDL↓':>10s} | {'Rules':>5s} | {'WarpEv':>6s} | {'Time':>6s}")
        for s_name, _ in SOLVERS:
            d = agg[s_name]
            print(
                f"  {s_name:28s} | {np.mean(d['nll']):8.3f}b | {np.mean(d['hard_nll']):8.3f}b | "
                f"{np.mean(d['q95']):8.3f}b | {np.mean(d['mdl']):9.1f}b | "
                f"{np.mean(d['n_rules']):5.1f} | {np.mean(d['w_ev']):6.1f} | {np.mean(d['sec']):5.1f}s"
            )

    print(f"\nBenchmark finished in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
