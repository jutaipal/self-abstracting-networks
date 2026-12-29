"""Baseline C: One-Shot Autoseed Extraction WITHOUT Adversarial Revision.

Mines Huddinge-1 local-maxima positive & negative n-gram motifs (and calibrated
shoulders) directly from real observations against a 1st-order Markov structural null
(no neural discriminator, no iterative adversarial residual revision), then fits the
exact same CausalRuleGenerativeModel at natural frequencies.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import List, Optional, Sequence, Tuple
import numpy as np

from .interfaces import Rule
from .rule_ebm import CausalRuleGenerativeModel, fit_causal_rule_model


def _sample_markov1_null(seqs: Sequence[np.ndarray], vocab_size: int, rng: np.random.Generator) -> List[np.ndarray]:
    trans = defaultdict(list)
    starts = []
    for s in seqs:
        sa = np.asarray(s, dtype=np.int64)
        starts.append(int(sa[0]))
        for i in range(len(sa) - 1):
            trans[int(sa[i])].append(int(sa[i + 1]))
    out = []
    for s in seqs:
        L = len(s)
        cur = int(starts[int(rng.integers(0, len(starts)))])
        seq = np.zeros(L, dtype=np.int64)
        seq[0] = cur
        for t in range(1, L):
            nxts = trans.get(cur)
            cur = int(nxts[int(rng.integers(0, len(nxts)))]) if nxts else int(rng.integers(0, vocab_size))
            seq[t] = cur
        out.append(seq)
    return out


def extract_autoseed_oneshot_model(
    train_samples: Sequence[np.ndarray],
    vocab_size: int,
    seq_len: int,
    ks: Tuple[int, ...] = (2, 3, 4),
    n_null: int = 9,
    z_thresh: float = 2.5,
    max_rules: int = 16,
    grid_shape: Optional[Tuple[int, int]] = None,
    n_agents: Optional[int] = None,
    seed: int = 0,
) -> CausalRuleGenerativeModel:
    """One-shot Huddinge-1 Autoseed extraction (positive peaks + negative anti-motifs)
    with zero adversarial revision."""
    rng = np.random.default_rng(seed)
    V = int(vocab_size)
    bits_v = math.log2(max(2, V))
    null_sets = [_sample_markov1_null(train_samples, V, rng) for _ in range(n_null)]

    def _count_k(seqs: Sequence[np.ndarray], k: int) -> Counter:
        c = Counter()
        for s in seqs:
            sa = np.asarray(s, dtype=np.int64)
            for t in range(len(sa) - k + 1):
                c[tuple(int(x) for x in sa[t: t + k])] += 1
        return c

    selected_rules: List[Tuple[float, Rule]] = []
    for k in ks:
        obs = _count_k(train_samples, k)
        null_cnts = [_count_k(ns, k) for ns in null_sets]
        all_keys = set(obs.keys())
        for nc in null_cnts:
            all_keys.update(nc.keys())

        pos_z = {}
        neg_z = {}
        for key in all_keys:
            o = float(obs.get(key, 0))
            nvals = np.array([float(nc.get(key, 0)) for nc in null_cnts], dtype=np.float64)
            mu = float(np.mean(nvals))
            sd = float(np.std(nvals)) + math.sqrt(mu + 1.0)
            z = (o - mu) / max(sd, 1.0)
            if z >= z_thresh and o >= 6:
                pos_z[key] = z
            elif -z >= z_thresh and mu >= 6:
                neg_z[key] = -z

        # Huddinge-1 local maxima filter
        for sign_tag, pol, zdict in [("+", +1, pos_z), ("-", -1, neg_z)]:
            for key, zv in sorted(zdict.items(), key=lambda x: x[1], reverse=True):
                is_max = True
                for j in range(k):
                    for alt in range(V):
                        if alt == key[j]:
                            continue
                        nk = key[:j] + (alt,) + key[j + 1:]
                        if zdict.get(nk, 0.0) > zv:
                            is_max = False
                            break
                    if not is_max:
                        break
                if is_max:
                    ctx, nxt = key[:-1], key[-1]
                    rid = f"ngram_{'_'.join(map(str, ctx))}_to_{nxt}"
                    selected_rules.append((
                        zv,
                        Rule(
                            rule_id=rid, kind="ngram",
                            description=f"AUTOSEED({sign_tag}) prev={ctx} -> {nxt} (z={zv:.1f})",
                            spec={"type": "ngram", "ctx": list(ctx), "nxt": int(nxt)},
                            polarity=pol,
                            code_bits=4.0 + k * bits_v,
                            birth_cycle=0, lifecycle_op="autoseed",
                        ),
                    ))

    # Deduplicate and keep top max_rules by |z|
    selected_rules.sort(key=lambda x: x[0], reverse=True)
    seen = set()
    rules = []
    for _, r in selected_rules:
        if r.rule_id not in seen:
            seen.add(r.rule_id)
            rules.append(r)
        if len(rules) >= max_rules:
            break

    return fit_causal_rule_model(
        vocab_size=V, seq_len=seq_len, rules=rules,
        train_samples=train_samples, grid_shape=grid_shape, n_agents=n_agents,
    )
