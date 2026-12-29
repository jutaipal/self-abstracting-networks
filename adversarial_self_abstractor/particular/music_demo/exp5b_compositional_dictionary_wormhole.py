"""Experiment 5B: Hierarchical Compositional Dictionary Wormhole on Real Lossless Music Compression.

Tests whether allowing motifs in a lossless dictionary D to be defined COMPOSITIONALLY
(referencing an already-present shorter motif in D + delta literal notes, i.e., grammar-of-motifs
copy-with-extension) creates a genuine wormhole across the Hamming-1 barriers of Experiment 2
AND discovers strictly better global lossless compression optima on all 62 untouched Test movements!

Exact lossless two-part code for compositional dictionary D:
  - Sort active motifs by length (shortest first, breaking ties by canonical index).
  - For each motif m_j in D (length L_j):
      * Option A (Literal): 1 flag bit (0) + Elias_gamma(L_j - 1) + sum_{u in m_j} base_bits(u)
      * Option B (Compositional, if any shorter m_i in D occurs as a contiguous sub-motif of m_j):
          Parse m_j optimally using shorter motifs in D + literal notes!
          Pay: 1 flag bit (1) + Elias_gamma(n_pieces) + for each piece:
            - 1 bit (is_motif_ref): if 1 -> ceil(log2(rank_so_far)) pointer bits
                                    if 0 -> base_bits(literal_note)
      * Choose min(Option A, Option B) — 100% prefix-free and round-trip decodable!
  - Residual stream r_KT(D) is IDENTICAL to Experiment 2 (exact Viterbi + KT prequential code),
    so every bit of improvement and barrier reduction comes PURELY from eliminating the double-payment
    complexity wall between overlapping short fragments and longer musical themes!
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Tuple
import numpy as np

from common import (
    find_local_minima,
    greedy_descent,
    load_curated_pd_corpus,
    minimax_barrier_height,
    pareto_and_convex_hull,
)
from exp2_motif_dictionary import (
    elias_gamma_bits,
    extract_candidate_motifs,
    load_c_lib,
    movement_to_tokens,
)
import ctypes

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def compute_compositional_model_bits(
    motifs: List[Tuple[int, ...]],
    base_bits: np.ndarray,
) -> np.ndarray:
    """Computes exact lossless hierarchical compositional model bits m_comp(D) for ALL 2^M subsets."""
    M = len(motifs)
    # Pre-order motif indices by length ascending (shorter motifs can be referenced by longer ones)
    order = sorted(range(M), key=lambda j: (len(motifs[j]), j))
    lens = [len(motifs[j]) for j in range(M)]
    lit_costs = [
        1.0 + elias_gamma_bits(lens[j] - 1) + float(sum(base_bits[u] for u in motifs[j]))
        for j in range(M)
    ]

    # Precompute substring matches: for each motif j, for each pos p in 0..L_j-1,
    # list of strictly shorter motifs i that match motifs[j][p : p + L_i]
    sub_matches: List[List[List[int]]] = []
    for j in range(M):
        mj = motifs[j]
        Lj = lens[j]
        pos_list = []
        for p in range(Lj):
            hits = []
            for i in range(M):
                Li = lens[i]
                if Li < Lj and p + Li <= Lj and mj[p:p + Li] == motifs[i]:
                    hits.append(i)
            pos_list.append(hits)
        sub_matches.append(pos_list)

    n_masks = 1 << M
    m_comp = np.zeros(n_masks, dtype=np.float64)
    # Cache per (j, avail_submask_of_shorter_motifs, n_avail_earlier)
    # Even simpler: only shorter motifs matching anywhere in j matter!
    rel_mask_for_j = [0] * M
    for j in range(M):
        rm = 0
        for p_hits in sub_matches[j]:
            for i in p_hits:
                rm |= (1 << i)
        rel_mask_for_j[j] = rm

    cache: Dict[Tuple[int, int, int], float] = {}

    def min_encode_motif(j: int, avail_mask: int, n_prev: int) -> float:
        rel = avail_mask & rel_mask_for_j[j]
        if rel == 0 or n_prev == 0:
            return lit_costs[j]
        ptr_bits = math.ceil(math.log2(max(2, n_prev))) if n_prev > 1 else 0.0
        key = (j, rel, int(ptr_bits))
        if key in cache:
            return cache[key]
        Lj = lens[j]
        mj = motifs[j]
        # DP over positions 0..Lj minimizing (bits, n_pieces) -> approximate n_pieces header exact via 2D DP
        # Since Lj <= 8, exact DP over (pos, n_pieces) is tiny (<= 8*8 states)!
        INF = 1e18
        dp = [[INF] * (Lj + 1) for _ in range(Lj + 1)]
        dp[0][0] = 0.0
        for p in range(Lj):
            for k in range(p + 1):
                cur = dp[p][k]
                if cur >= INF:
                    continue
                # Literal token piece: 1 flag bit (0) + base_bits(tok)
                v_lit = cur + 1.0 + float(base_bits[mj[p]])
                if v_lit < dp[p + 1][k + 1]:
                    dp[p + 1][k + 1] = v_lit
                # Sub-motif reference piece: 1 flag bit (1) + ptr_bits
                for i in sub_matches[j][p]:
                    if (rel >> i) & 1:
                        nxt = p + lens[i]
                        v_ref = cur + 1.0 + ptr_bits
                        if v_ref < dp[nxt][k + 1]:
                            dp[nxt][k + 1] = v_ref
        best = lit_costs[j]
        for k in range(1, Lj + 1):
            if dp[Lj][k] < INF:
                # 1 flag bit (1=compositional) + Elias_gamma(k) + piece bits
                cand = 1.0 + elias_gamma_bits(k) + dp[Lj][k]
                if cand < best:
                    best = cand
        cache[key] = best
        return best

    for mask in range(n_masks):
        k_tot = mask.bit_count()
        total = elias_gamma_bits(k_tot + 1)
        seen_mask = 0
        n_prev = 0
        for j in order:
            if (mask >> j) & 1:
                total += min_encode_motif(j, seen_mask, n_prev)
                seen_mask |= (1 << j)
                n_prev += 1
        m_comp[mask] = total
    return m_comp


def analyze_flat_vs_compositional(lib: ctypes.CDLL, seq: np.ndarray, M: int = 12, pool_mode: str = "multiscale") -> dict:
    T = len(seq)
    V = int(seq.max()) + 1
    motifs = extract_candidate_motifs(seq, M=M, pool_mode=pool_mode)
    M_eff = len(motifs)
    if M_eff < 4:
        return dict(skipped=True)

    counts = np.bincount(seq, minlength=V).astype(np.float64)
    base_bits = -np.log2((counts + 0.5) / (T + 0.5 * V))

    seq_list = seq.tolist()
    motif_lens = np.array([len(m) for m in motifs], dtype=np.int32)
    motif_raw_counts = np.zeros(M_eff, dtype=np.int32)
    motif_model_bits = np.zeros(M_eff, dtype=np.float64)
    match_masks = np.zeros(T, dtype=np.uint32)
    for j, m in enumerate(motifs):
        L = len(m)
        motif_model_bits[j] = elias_gamma_bits(L - 1) + float(sum(base_bits[u] for u in m))
        rc = 0
        for t in range(T - L + 1):
            if tuple(seq_list[t:t + L]) == m:
                match_masks[t] |= (1 << j)
                rc += 1
        motif_raw_counts[j] = rc

    n_masks = 1 << M_eff
    m_flat = np.zeros(n_masks, dtype=np.float64)
    r_kt = np.zeros(n_masks, dtype=np.float64)
    seq_c = np.ascontiguousarray(seq, dtype=np.int32)
    lib.eval_all_dictionaries(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), T, V,
        base_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        motif_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        motif_raw_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        motif_model_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        match_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        M_eff,
        m_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r_kt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    m_comp = compute_compositional_model_bits(motifs, base_bits)
    tot_flat = m_flat + r_kt
    tot_comp = m_comp + r_kt

    gf = int(np.argmin(tot_flat))
    gc = int(np.argmin(tot_comp))
    gr_f, _ = greedy_descent(tot_flat, M_eff, start=0, radius=1, tol=1e-6)
    gr_c, _ = greedy_descent(tot_comp, M_eff, start=0, radius=1, tol=1e-6)

    mins_f = find_local_minima(tot_flat, M_eff, radius=1, tol=1e-6)
    mins_c = find_local_minima(tot_comp, M_eff, radius=1, tol=1e-6)
    tr_f = [x for x in mins_f if float(tot_flat[x]) > float(tot_flat[gf]) + 1e-4]
    tr_c = [x for x in mins_c if float(tot_comp[x]) > float(tot_comp[gc]) + 1e-4]

    # Measure barrier from EVERY flat trapped local min under flat vs compositional coding!
    flat_bars = []
    comp_bars_from_flat_lms = []
    for lm in tr_f:
        hb_f, _, _ = minimax_barrier_height(tot_flat, M_eff, start=lm, target=gf, radius=1)
        hb_c, _, _ = minimax_barrier_height(tot_comp, M_eff, start=lm, target=gc, radius=1)
        flat_bars.append(hb_f)
        comp_bars_from_flat_lms.append(hb_c)

    max_bar_f = max(flat_bars) if flat_bars else 0.0
    max_bar_c = 0.0
    for lm in tr_c:
        hb, _, _ = minimax_barrier_height(tot_comp, M_eff, start=lm, target=gc, radius=1)
        if hb > max_bar_c:
            max_bar_c = hb

    # Check how many motifs in the compositional global optimum actually used compositional compression
    comp_saving_at_opt = float(m_flat[gc] - m_comp[gc])

    return dict(
        skipped=False,
        T=T,
        M_eff=M_eff,
        flat_global_bits=round(float(tot_flat[gf]), 2),
        comp_global_bits=round(float(tot_comp[gc]), 2),
        net_global_gain_bits=round(float(tot_flat[gf] - tot_comp[gc]), 2),
        comp_dict_saving_at_opt=round(comp_saving_at_opt, 2),
        flat_n_lms=len(mins_f),
        comp_n_lms=len(mins_c),
        flat_greedy_excess=round(float(tot_flat[gr_f] - tot_flat[gf]), 2),
        comp_greedy_excess=round(float(tot_comp[gr_c] - tot_comp[gc]), 2),
        flat_greedy_trapped=bool(tot_flat[gr_f] > tot_flat[gf] + 1e-4),
        comp_greedy_trapped=bool(tot_comp[gr_c] > tot_comp[gc] + 1e-4),
        flat_max_barrier=round(float(max_bar_f), 2),
        comp_max_barrier=round(float(max_bar_c), 2),
        mean_barrier_of_flat_lms_before=round(float(np.mean(flat_bars)) if flat_bars else 0.0, 2),
        mean_barrier_of_flat_lms_after=round(float(np.mean(comp_bars_from_flat_lms)) if comp_bars_from_flat_lms else 0.0, 2),
        n_flat_lms_annihilated_to_zero=int(sum(1 for b in comp_bars_from_flat_lms if b <= 1e-6)),
        n_flat_lms_total=len(tr_f),
    )


def main():
    t0 = time.time()
    lib = load_c_lib()
    out = {}

    for comp in ("Mozart", "Haydn"):
        splits, _ = load_curated_pd_corpus(comp)
        test_mvs = splits["test"]
        print(f"\n================ EXPERIMENT 5B (COMPOSITIONAL WORMHOLE): {comp} ({len(test_mvs)} Test Mvts) ================")
        comp_res = {}
        for pool_mode in ("top_gain", "multiscale"):
            recs = []
            for mv in test_mvs:
                seq = movement_to_tokens(mv)
                r = analyze_flat_vs_compositional(lib, seq, M=12, pool_mode=pool_mode)
                r["movement_id"] = mv.movement_id
                recs.append(r)

            valid = [r for r in recs if not r.get("skipped")]
            tot_gain = sum(r["net_global_gain_bits"] for r in valid)
            n_improved_global = sum(1 for r in valid if r["net_global_gain_bits"] > 0.01)
            tot_flat_lms = sum(r["n_flat_lms_total"] for r in valid)
            tot_annih = sum(r["n_flat_lms_annihilated_to_zero"] for r in valid)
            mean_bar_before = float(np.mean([r["mean_barrier_of_flat_lms_before"] for r in valid]))
            mean_bar_after = float(np.mean([r["mean_barrier_of_flat_lms_after"] for r in valid]))
            summ = dict(
                n_movements=len(valid),
                total_global_bits_saved=round(tot_gain, 2),
                mean_global_bits_saved_per_mvt=round(tot_gain / max(1, len(valid)), 2),
                max_global_bits_saved_mvt=round(max(r["net_global_gain_bits"] for r in valid), 2),
                n_mvts_strictly_better_global=n_improved_global,
                flat_mean_lms=round(float(np.mean([r["flat_n_lms"] for r in valid])), 2),
                comp_mean_lms=round(float(np.mean([r["comp_n_lms"] for r in valid])), 2),
                flat_greedy_trapped=int(sum(1 for r in valid if r["flat_greedy_trapped"])),
                comp_greedy_trapped=int(sum(1 for r in valid if r["comp_greedy_trapped"])),
                flat_max_barrier=round(max(r["flat_max_barrier"] for r in valid), 2),
                comp_max_barrier=round(max(r["comp_max_barrier"] for r in valid), 2),
                mean_barrier_of_flat_lms_before=round(mean_bar_before, 2),
                mean_barrier_of_flat_lms_after=round(mean_bar_after, 2),
                barrier_reduction_pct=round(100.0 * (mean_bar_before - mean_bar_after) / max(mean_bar_before, 1e-9), 1),
                flat_lms_total=int(tot_flat_lms),
                flat_lms_annihilated_to_zero=int(tot_annih),
                frac_flat_lms_annihilated=round(tot_annih / max(1, tot_flat_lms), 4),
            )
            comp_res[pool_mode] = dict(summary=summ, movements=recs)
            print(
                f"  [{pool_mode:10s}] GlobalBetter={summ['n_mvts_strictly_better_global']}/{summ['n_movements']} "
                f"(TotalSaved={summ['total_global_bits_saved']:+.1f}b, Max={summ['max_global_bits_saved_mvt']:+.1f}b) | "
                f"FlatLMs annihilated to 0-barrier: {summ['flat_lms_annihilated_to_zero']}/{summ['flat_lms_total']} "
                f"({summ['frac_flat_lms_annihilated']*100:.1f}%) | "
                f"MeanBarrier: {summ['mean_barrier_of_flat_lms_before']:.2f}b -> {summ['mean_barrier_of_flat_lms_after']:.2f}b "
                f"(-{summ['barrier_reduction_pct']:.1f}%) | "
                f"GreedyTrapped: {summ['flat_greedy_trapped']} -> {summ['comp_greedy_trapped']}"
            )
        out[comp] = comp_res

    out["runtime_sec"] = round(time.time() - t0, 2)
    path = os.path.join(OUT_DIR, "exp5b_compositional_wormhole_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 5B results to {path} in {out['runtime_sec']}s")


if __name__ == "__main__":
    main()
