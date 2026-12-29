"""Domain-Agnostic Recursive Self-Abstraction Operators (Stage-1 Model -> Stage-2 Meta-Model).

Given an already-converged interpretable ASE model M_1 (with discovered rules R_1),
self-abstraction inspects BOTH:
  1. The structure of M_1's own discovered rules R_1 (promoting top Level-1 motifs into
     named Level-2 Macro-Motif symbols, clustering functionally equivalent rules into
     compact Meta-Classes, and lifting lower-order graph subgraphs into super-motifs), AND
  2. The remaining neural discriminator residuals between real data and M_1's forward samples
     (mining Level-2 macro-motif syntax chains, metrical/positional phase rules, and global
     run-length / persistence regulation rules).

Every proposed self-abstraction is gated by the exact same held-out Two-Part MDL criterion
inside `AdversarialSelfExtractor` — guaranteeing that Stage-2 only keeps meta-abstractions
that genuinely improve held-out compression and/or compress L(M)!
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .interfaces import CandidateProposal, Rule


def extract_macro_motifs_from_rules(
    rules: Sequence[Rule],
    max_macros: int = 8,
    min_weight: float = 0.35,
) -> List[Tuple[str, Tuple[int, ...], float]]:
    """Promote highest-weight discovered Level-1 positive n-gram rules into named Level-2
    Macro-Motif non-terminals `M_k = (ctx + (nxt,))`!"""
    scored: List[Tuple[float, str, Tuple[int, ...]]] = []
    seen = set()
    for r in rules:
        if r.weight < min_weight:
            continue
        sp = r.spec
        if sp.get("type") == "ngram":
            full = tuple(int(c) for c in sp["ctx"]) + (int(sp["nxt"]),)
            if len(full) >= 2 and all(c >= 0 for c in full) and full not in seen:
                seen.add(full)
                scored.append((float(r.weight), r.rule_id, full))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [(f"M{i}", full, w) for i, (w, _rid, full) in enumerate(scored[:max_macros])]


def propose_stage2_sequence_self_abstractions(
    real_samples: Sequence[np.ndarray],
    gen_samples: Sequence[np.ndarray],
    w_pos: np.ndarray,
    w_neg: np.ndarray,
    vocab_size: int,
    seq_len: int,
    current_rules: Sequence[Rule],
    cycle: int,
    vocab_names: Optional[Sequence[str]] = None,
    phase_periods: Sequence[int] = (4, 8, 16),
) -> List[Rule]:
    """Mine Stage-2 self-abstracted rules directly on top of a converged Level-1 sequence model:
      1. Universal & token-specific `run_cap` (persistence / repeat-run saturation control)
      2. Metrical / phrase-position `phase_token` rules (`t mod P == phase => tok`)
      3. Level-2 `macro_chain` transitions linking discovered Level-1 macro-motifs to lagged targets!
    """
    existing = {r.rule_id for r in current_rules}
    cands: List[Rule] = []
    vname = (lambda v: vocab_names[v] if vocab_names and 0 <= v < len(vocab_names) else str(v))

    # 1. Universal self-abstracted run-length regulation (tok = -1: applies across ALL V symbols!)
    for min_run in (2, 3, 4):
        rid = f"runcap_any_r{min_run}"
        if rid not in existing:
            cands.append(Rule(
                rule_id=rid, kind="run_cap",
                description=f"SELF-ABS UNIVERSAL RUN-CAP (any tok x{min_run} => continue)",
                spec={"type": "run_cap", "tok": -1, "min_run": min_run},
                polarity=-1, code_bits=6.0 + math.log2(8),
                birth_cycle=cycle, lifecycle_op="emerge",
            ))

    # Token-specific run caps where real vs gen run-lengths diverge most
    run_r: Counter = Counter()
    run_g: Counter = Counter()
    for s, wp in zip(real_samples, w_pos):
        for rlen in (2, 3):
            for t in range(rlen, len(s)):
                v = int(s[t - 1])
                if all(int(s[t - 1 - j]) == v for j in range(1, rlen)) and int(s[t]) == v:
                    run_r[(v, rlen)] += float(wp)
    for s, wn in zip(gen_samples, w_neg):
        for rlen in (2, 3):
            for t in range(rlen, len(s)):
                v = int(s[t - 1])
                if all(int(s[t - 1 - j]) == v for j in range(1, rlen)) and int(s[t]) == v:
                    run_g[(v, rlen)] += float(wn)
    tot_r = max(1.0, float(np.sum(w_pos)))
    tot_g = max(1.0, float(np.sum(w_neg)))
    run_scored = []
    for key in set(run_r.keys()) | set(run_g.keys()):
        mr = run_r.get(key, 0.0) / tot_r
        mg = run_g.get(key, 0.0) / tot_g
        z = (mr - mg) / math.sqrt(mg + mr + 0.05)
        if abs(z) > 0.15:
            run_scored.append((abs(z), z, key))
    run_scored.sort(reverse=True)
    for _az, z, (v, rlen) in run_scored[:6]:
        rid = f"runcap_t{v}_r{rlen}"
        if rid not in existing:
            pol = 1 if z > 0 else -1
            cands.append(Rule(
                rule_id=rid, kind="run_cap",
                description=f"SELF-ABS RUN-CAP [{vname(v)} x{rlen}] => {vname(v)} ({'+' if pol > 0 else '-'})",
                spec={"type": "run_cap", "tok": int(v), "min_run": int(rlen)},
                polarity=pol, code_bits=6.0 + math.log2(vocab_size) + 2.0,
                birth_cycle=cycle, lifecycle_op="emerge",
            ))

    # 2. Metrical / phrase-position `phase_token` rules (`t % P == ph => tok`)
    ph_scored = []
    for P in phase_periods:
        if seq_len < P:
            continue
        cnt_r = np.zeros((P, vocab_size), dtype=np.float64)
        cnt_g = np.zeros((P, vocab_size), dtype=np.float64)
        for s, wp in zip(real_samples, w_pos):
            for t in range(len(s)):
                cnt_r[t % P, int(s[t])] += float(wp)
        for s, wn in zip(gen_samples, w_neg):
            for t in range(len(s)):
                cnt_g[t % P, int(s[t])] += float(wn)
        cnt_r /= tot_r
        cnt_g /= tot_g
        for ph in range(P):
            for v in range(vocab_size):
                diff = cnt_r[ph, v] - cnt_g[ph, v]
                z = diff / math.sqrt(cnt_g[ph, v] + cnt_r[ph, v] + 0.05)
                if abs(z) > 0.12:
                    ph_scored.append((abs(z), z, P, ph, v))
    ph_scored.sort(reverse=True)
    for _az, z, P, ph, v in ph_scored[:8]:
        rid = f"phase_p{P}_ph{ph}_t{v}"
        if rid not in existing:
            pol = 1 if z > 0 else -1
            cands.append(Rule(
                rule_id=rid, kind="phase_token",
                description=f"SELF-ABS METRIC PHASE [t%{P}=={ph}] => {vname(v)} ({'+' if pol > 0 else '-'})",
                spec={"type": "phase_token", "period": int(P), "phase": int(ph), "nxt": int(v)},
                polarity=pol, code_bits=6.0 + math.log2(P) + math.log2(vocab_size),
                birth_cycle=cycle, lifecycle_op="emerge",
            ))

    # 3. Level-2 Macro-Motif Chains: promote discovered Level-1 positive n-grams -> macro_chain(M_i, gap, nxt)
    macros = extract_macro_motifs_from_rules(current_rules, max_macros=6, min_weight=0.35)
    if macros:
        mc_r: Counter = Counter()
        mc_g: Counter = Counter()
        for mname, mctx, _mw in macros:
            m = len(mctx)
            for gap in (1, 2, 3, 4):
                start = m + gap
                for s, wp in zip(real_samples, w_pos):
                    if len(s) <= start:
                        continue
                    mask = np.ones(len(s) - start, dtype=bool)
                    for j, tk in enumerate(mctx):
                        mask &= (s[j: len(s) - start + j] == tk)
                    for idx in np.nonzero(mask)[0] + start:
                        mc_r[(mname, mctx, gap, int(s[idx]))] += float(wp)
                for s, wn in zip(gen_samples, w_neg):
                    if len(s) <= start:
                        continue
                    mask = np.ones(len(s) - start, dtype=bool)
                    for j, tk in enumerate(mctx):
                        mask &= (s[j: len(s) - start + j] == tk)
                    for idx in np.nonzero(mask)[0] + start:
                        mc_g[(mname, mctx, gap, int(s[idx]))] += float(wn)
        mc_scored = []
        for key in set(mc_r.keys()) | set(mc_g.keys()):
            mr = mc_r.get(key, 0.0) / tot_r
            mg = mc_g.get(key, 0.0) / tot_g
            z = (mr - mg) / math.sqrt(mg + mr + 0.04)
            if abs(z) > 0.14:
                mc_scored.append((abs(z), z, key))
        mc_scored.sort(reverse=True)
        for _az, z, (mname, mctx, gap, nxt) in mc_scored[:8]:
            m_str = "_".join(str(c) for c in mctx)
            rid = f"mchain_{m_str}_g{gap}_to_{nxt}"
            if rid not in existing:
                pol = 1 if z > 0 else -1
                lbl = "->".join(vname(c) for c in mctx)
                cands.append(Rule(
                    rule_id=rid, kind="macro_chain",
                    description=f"SELF-ABS MACRO {mname}[{lbl}] +(gap={gap}) => {vname(nxt)} ({'+' if pol > 0 else '-'})",
                    spec={"type": "macro_chain", "macro_ctx": list(mctx), "gap": int(gap), "nxt": int(nxt)},
                    polarity=pol, code_bits=6.0 + math.log2(max(2, len(macros))) + 2.0 + math.log2(vocab_size),
                    birth_cycle=cycle, lifecycle_op="emerge",
                ))
    return cands


def propose_meta_class_merges(
    current_rules: Sequence[Rule],
    vocab_size: int,
    cycle: int,
    vocab_names: Optional[Sequence[str]] = None,
    max_weight_diff: float = 0.45,
) -> List[CandidateProposal]:
    """Self-abstract Level-1 rules by clustering 2+ rules with identical target `nxt` and
    similar learned weights into a single compact `merged_ngram` Meta-Class rule, saving L(M)!"""
    by_target: Dict[Tuple[int, int], List[Rule]] = defaultdict(list)
    for r in current_rules:
        if r.spec.get("type") == "ngram":
            ctx = r.spec["ctx"]
            nxt = int(r.spec["nxt"])
            by_target[(len(ctx), nxt)].append(r)

    vname = (lambda v: vocab_names[v] if vocab_names and 0 <= v < len(vocab_names) else str(v))
    out: List[CandidateProposal] = []
    for (_clen, nxt), group in by_target.items():
        if len(group) < 2:
            continue
        group_sorted = sorted(group, key=lambda r: r.weight)
        for i in range(len(group_sorted) - 1):
            r1, r2 = group_sorted[i], group_sorted[i + 1]
            if r1.polarity != r2.polarity or abs(r1.weight - r2.weight) > max_weight_diff:
                continue
            c1, c2 = tuple(r1.spec["ctx"]), tuple(r2.spec["ctx"])
            rid = f"metaclass_{'_'.join(map(str, c1))}_OR_{'_'.join(map(str, c2))}_to_{nxt}"
            s1 = "->".join(vname(c) for c in c1)
            s2 = "->".join(vname(c) for c in c2)
            # Meta-class merges two rules into ONE parameter (saves 6 param bits + shared header!)
            code_bits = 6.0 + (len(c1) + 1) * math.log2(vocab_size) + 1.5
            merged = Rule(
                rule_id=rid, kind="merged_ngram",
                description=f"META-CLASS [{s1} | {s2}] => {vname(nxt)} ({'+' if r1.polarity > 0 else '-'})",
                spec={"type": "merged_ngram", "ctx_list": [list(c1), list(c2)], "nxt_list": [nxt]},
                polarity=r1.polarity, code_bits=code_bits,
                parent_ids=[r1.rule_id, r2.rule_id], birth_cycle=cycle, lifecycle_op="merge",
            )
            out.append(CandidateProposal(
                op="merge", add_rules=[merged], remove_rule_ids=[r1.rule_id, r2.rule_id],
                score=abs(r1.weight) + abs(r2.weight),
                reason=f"Self-abstracted functional meta-class merging {r1.rule_id} & {r2.rule_id}",
            ))
    return out[:6]
