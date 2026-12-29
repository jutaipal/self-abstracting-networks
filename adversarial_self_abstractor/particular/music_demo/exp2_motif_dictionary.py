"""Experiment 2: Exhaustive 2^12 = 4,096-Dictionary Lossless Motif Compression of Real Movements.

Tests whether REAL public-domain Mozart & Haydn movements naturally exhibit strict local minima
in exact two-part lossless Kolmogorov compression L(D) = m(D) + r_KT(D):
  - Input: exact transposition-invariant melodic+rhythmic sequence (iv_t, dur_t) of each movement.
  - Model: dictionary D subset of M=12 automatically discovered recurring motifs (lengths 2..8).
  - Exact optimal Viterbi shortest-path parse + exact Krichevsky-Trofimov (KT) prequential stream code.
  - Round-trip lossless decode verified in Python against C engine to < 1e-9 bits.
  - Exhaustive 4,096-node Hamming-1 edit graph audit:
      * Strict Hamming-1 local minima count
      * Greedy 1-step (j=1, h=0) trapping rate & bits lost vs global optimum
      * Exact minimax barrier height H(a_greedy, a*) and H(a_local, a*) (SearchBarrier.lean, Gates.lean)
      * Minimum move radius j (e.g., j=2 simultaneous drop+add swap) to escape
      * Exact Pareto front vs lower convex hull -> linear-price skipped optima (Cutoff.lean)
      * Paired comparison against length- and bigram-matched 1st-order Markov null surrogates!
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import time
from collections import Counter, defaultdict
from typing import Dict, List, Tuple
import numpy as np
from scipy.special import gammaln

from common import (
    N_DUR,
    N_IV,
    MovementScore,
    find_local_minima,
    greedy_descent,
    load_curated_pd_corpus,
    minimax_barrier_height,
    pareto_and_convex_hull,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
SO_PATH = os.path.join(BASE_DIR, "libviterbi_kt.so")
C_PATH = os.path.join(BASE_DIR, "viterbi_kt.c")
os.makedirs(OUT_DIR, exist_ok=True)


def load_c_lib() -> ctypes.CDLL:
    if not os.path.exists(SO_PATH) or os.path.getmtime(C_PATH) > os.path.getmtime(SO_PATH):
        subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", C_PATH, "-lm", "-o", SO_PATH])
    lib = ctypes.CDLL(SO_PATH)
    lib.eval_all_dictionaries.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.eval_all_dictionaries.restype = None
    return lib


def elias_gamma_bits(n: int) -> float:
    if n <= 1:
        return 1.0
    return float(2 * int(math.floor(math.log2(n))) + 1)


def movement_to_tokens(mv: MovementScore) -> np.ndarray:
    """Losslessly encodes (iv_t, dur_t) into compact contiguous atomic token IDs 0..V-1."""
    iv_i = np.clip(mv.iv.astype(np.int32) + 12, 0, N_IV - 1)
    du_i = np.clip(mv.dur_q.astype(np.int32), 0, N_DUR - 1)
    raw = iv_i * N_DUR + du_i
    uniq, inv = np.unique(raw, return_inverse=True)
    return inv.astype(np.int32)


def sample_markov1_surrogate(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Length-matched 1st-order Markov null surrogate with exact empirical bigram transitions."""
    T = len(seq)
    trans: Dict[int, List[int]] = defaultdict(list)
    for t in range(T - 1):
        trans[int(seq[t])].append(int(seq[t + 1]))
    out = np.zeros(T, dtype=np.int32)
    out[0] = int(seq[0])
    all_toks = seq.tolist()
    for t in range(1, T):
        nxt_list = trans.get(int(out[t - 1]))
        if nxt_list:
            out[t] = nxt_list[int(rng.integers(0, len(nxt_list)))]
        else:
            out[t] = all_toks[int(rng.integers(0, T))]
    # Re-index contiguously
    _, inv = np.unique(out, return_inverse=True)
    return inv.astype(np.int32)


def extract_candidate_motifs(
    seq: np.ndarray,
    M: int = 12,
    pool_mode: str = "top_gain",
    min_count: int = 3,
    max_len: int = 8,
) -> List[Tuple[int, ...]]:
    """Automatically discovers M candidate recurring motifs (lengths 2..max_len)."""
    T = len(seq)
    V = int(seq.max()) + 1
    counts = np.bincount(seq, minlength=V).astype(np.float64)
    base_bits = -np.log2((counts + 0.5) / (T + 0.5 * V))

    # Count non-overlapping occurrences for all substrings of length 2..max_len
    occ_pos: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    seq_list = seq.tolist()
    for L in range(2, max_len + 1):
        for t in range(T - L + 1):
            sub = tuple(seq_list[t:t + L])
            occ_pos[sub].append(t)

    scored = []
    for sub, positions in occ_pos.items():
        if len(positions) < min_count:
            continue
        # Non-overlapping greedy count
        L = len(sub)
        non_ov = 0
        last_end = -1
        for p in positions:
            if p >= last_end:
                non_ov += 1
                last_end = p + L
        if non_ov < min_count:
            continue
        lit_bits = float(sum(base_bits[u] for u in sub))
        # Standalone marginal gain estimate
        sym_bits = -math.log2((non_ov + 0.5) / (T + 0.5 * (V + 1)))
        est_gain = (non_ov - 1) * lit_bits - non_ov * sym_bits - elias_gamma_bits(L - 1)
        if est_gain > 0.0:
            scored.append((est_gain, L, non_ov, sub))

    if pool_mode == "top_gain":
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [x[3] for x in scored[:M]]
    elif pool_mode == "multiscale":
        # Balanced across length buckets: L=2, L=3, L=4, L>=5 (up to M/4 each, backfill from top_gain)
        buckets = {0: [], 1: [], 2: [], 3: []}
        scored.sort(key=lambda x: (-x[0], -x[1]))
        for item in scored:
            L = item[1]
            b = 0 if L == 2 else (1 if L == 3 else (2 if L == 4 else 3))
            buckets[b].append(item)
        chosen: List[Tuple[int, ...]] = []
        chosen_set = set()
        per_b = max(1, M // 4)
        for b in (0, 1, 2, 3):
            for item in buckets[b][:per_b]:
                if item[3] not in chosen_set:
                    chosen.append(item[3])
                    chosen_set.add(item[3])
        for item in scored:
            if len(chosen) >= M:
                break
            if item[3] not in chosen_set:
                chosen.append(item[3])
                chosen_set.add(item[3])
        return chosen[:M]
    else:
        raise ValueError(pool_mode)


def python_verify_roundtrip(
    seq: np.ndarray,
    motifs: List[Tuple[int, ...]],
    mask: int,
    c_model_bits: float,
    c_resid_bits: float,
):
    """Independent Python verification of lossless round-trip decoding and exact KT bit length."""
    T = len(seq)
    V = int(seq.max()) + 1
    M = len(motifs)
    counts = np.bincount(seq, minlength=V).astype(np.float64)
    base_bits = -np.log2((counts + 0.5) / (T + 0.5 * V))

    active = [j for j in range(M) if (mask >> j) & 1]
    k = len(active)
    m_bits = elias_gamma_bits(k + 1)
    for j in active:
        m_bits += elias_gamma_bits(len(motifs[j]) - 1) + float(sum(base_bits[u] for u in motifs[j]))
    assert abs(m_bits - c_model_bits) < 1e-9, (m_bits, c_model_bits)

    # Check raw counts and run exact same 3-pass Viterbi + decode check
    seq_list = seq.tolist()
    A = V + k
    cur_atom = base_bits.copy()
    cur_motif = {}
    for j in active:
        L = len(motifs[j])
        raw_c = sum(1 for t in range(T - L + 1) if tuple(seq_list[t:t + L]) == motifs[j])
        cur_motif[j] = -math.log2((raw_c + 0.5) / (T + 0.5 * A))

    best_r = math.inf
    best_parse = None
    for it in range(3):
        dp = [math.inf] * (T + 1)
        ch = [-1] * (T + 1)
        dp[0] = 0.0
        for t in range(T):
            bv = dp[t]
            va = bv + float(cur_atom[seq_list[t]])
            if va < dp[t + 1]:
                dp[t + 1] = va
                ch[t + 1] = -1
            for j in active:
                L = len(motifs[j])
                if t + L <= T and tuple(seq_list[t:t + L]) == motifs[j]:
                    vm = bv + cur_motif[j]
                    if vm < dp[t + L]:
                        dp[t + L] = vm
                        ch[t + L] = j
        # Backtrack and verify exact lossless decode!
        parse = []
        pos = T
        while pos > 0:
            c = ch[pos]
            if c < 0:
                parse.append((-1, seq_list[pos - 1]))
                pos -= 1
            else:
                parse.append((c, None))
                pos -= len(motifs[c])
        parse.reverse()
        decoded = []
        for kind, val in parse:
            if kind < 0:
                decoded.append(val)
            else:
                decoded.extend(motifs[kind])
        assert decoded == seq_list, "Lossless round-trip decode FAILED!"

        S_len = len(parse)
        ca = Counter(val for kind, val in parse if kind < 0)
        cm = Counter(kind for kind, _ in parse if kind >= 0)
        half_A = 0.5 * A
        nats = float(gammaln(S_len + half_A) - gammaln(half_A))
        for cnt in list(ca.values()) + list(cm.values()):
            nats -= float(gammaln(cnt + 0.5) - gammaln(0.5))
        r_bits = nats / math.log(2.0)
        if r_bits < best_r:
            best_r = r_bits
            best_parse = parse
        elif it >= 1:
            break
        denom = S_len + half_A
        cur_atom = np.array([-math.log2((ca[a] + 0.5) / denom) for a in range(V)])
        cur_motif = {j: -math.log2((cm[j] + 0.5) / denom) for j in active}

    assert abs(best_r - c_resid_bits) < 1e-7, (best_r, c_resid_bits)
    return best_parse


def analyze_sequence(
    lib: ctypes.CDLL,
    seq: np.ndarray,
    M: int = 12,
    pool_mode: str = "top_gain",
    verify_roundtrip: bool = False,
) -> dict:
    """Exhaustively analyzes all 2^M lossless motif dictionaries for one sequence."""
    T = len(seq)
    V = int(seq.max()) + 1
    motifs = extract_candidate_motifs(seq, M=M, pool_mode=pool_mode)
    M_eff = len(motifs)
    if M_eff < 4:
        return dict(skipped=True, T=T, V=V, M_eff=M_eff)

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
    out_m = np.zeros(n_masks, dtype=np.float64)
    out_r = np.zeros(n_masks, dtype=np.float64)

    seq_c = np.ascontiguousarray(seq, dtype=np.int32)
    lib.eval_all_dictionaries(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), T, V,
        base_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        motif_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        motif_raw_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        motif_model_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        match_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        M_eff,
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    tot = out_m + out_r
    g_idx = int(np.argmin(tot))
    g_val = float(tot[g_idx])
    empty_val = float(tot[0])

    if verify_roundtrip:
        python_verify_roundtrip(seq, motifs, g_idx, float(out_m[g_idx]), float(out_r[g_idx]))
        python_verify_roundtrip(seq, motifs, 0, float(out_m[0]), float(out_r[0]))

    # 1. Exact Hamming-1 local minima
    mins1 = find_local_minima(tot, M_eff, radius=1, tol=1e-6)
    trapped1 = [m for m in mins1 if float(tot[m]) > g_val + 1e-4]

    # 2. Greedy 1-step (j=1, h=0) from empty dictionary (standard BPE/greedy induction)
    gr_end, gr_trace = greedy_descent(tot, M_eff, start=0, radius=1, tol=1e-6)
    gr_trapped = bool(float(tot[gr_end]) > g_val + 1e-4)
    gr_excess = float(tot[gr_end] - g_val)
    if gr_trapped:
        gr_bar_r1, _, gr_path_r1 = minimax_barrier_height(tot, M_eff, start=gr_end, target=g_idx, radius=1)
        gr_bar_r2, _, _ = minimax_barrier_height(tot, M_eff, start=gr_end, target=g_idx, radius=2)
    else:
        gr_bar_r1, gr_bar_r2, gr_path_r1 = 0.0, 0.0, [g_idx]

    # 3. Also test greedy 2-step (j=2, h=0 — allows simultaneous drop-short + add-long swap!)
    gr2_end, _ = greedy_descent(tot, M_eff, start=0, radius=2, tol=1e-6)
    gr2_excess = float(tot[gr2_end] - g_val)

    # 4. Barrier stats across ALL trapped Hamming-1 local minima
    max_bar_r1 = 0.0
    max_excess_lm = 0.0
    worst_lm = None
    for lm in trapped1:
        hb, _, _ = minimax_barrier_height(tot, M_eff, start=lm, target=g_idx, radius=1)
        ex = float(tot[lm] - g_val)
        if hb > max_bar_r1:
            max_bar_r1 = hb
            worst_lm = dict(
                mask=int(lm),
                barrier_r1=float(hb),
                excess_bits=ex,
                lm_lens=[int(motif_lens[j]) for j in range(M_eff) if (lm >> j) & 1],
                global_lens=[int(motif_lens[j]) for j in range(M_eff) if (g_idx >> j) & 1],
            )
        if ex > max_excess_lm:
            max_excess_lm = ex

    # 5. Exact Pareto front & linear-price skipped optima (Cutoff.lean)
    pf = pareto_and_convex_hull(out_m, out_r)

    return dict(
        skipped=False,
        T=T,
        V=V,
        M_eff=M_eff,
        motif_lens=[int(x) for x in motif_lens],
        empty_bits=empty_val,
        global_bits=g_val,
        net_compression_bits=float(empty_val - g_val),
        global_mask=int(g_idx),
        global_k=bin(g_idx).count("1"),
        global_motif_lens=[int(motif_lens[j]) for j in range(M_eff) if (g_idx >> j) & 1],
        n_local_minima_r1=len(mins1),
        n_trapped_r1=len(trapped1),
        greedy_r1_trapped=gr_trapped,
        greedy_r1_excess_bits=gr_excess,
        greedy_r1_barrier_to_global=float(gr_bar_r1),
        greedy_r1_barrier_r2=float(gr_bar_r2),
        greedy_r1_motif_lens=[int(motif_lens[j]) for j in range(M_eff) if (gr_end >> j) & 1],
        greedy_r2_excess_bits=gr2_excess,
        max_lm_barrier_r1=float(max_bar_r1),
        max_lm_excess_bits=float(max_excess_lm),
        worst_lm=worst_lm,
        pareto_count=len(pf["pareto"]),
        hull_count=len(pf["hull"]),
        skipped_by_linear_price=len(pf["skipped"]),
        skipped_frac=float(len(pf["skipped"]) / max(1, len(pf["pareto"]))),
        _arrays=(out_m, out_r) if verify_roundtrip else None,
    )


def summarize_records(recs: List[dict]) -> dict:
    valid = [r for r in recs if not r.get("skipped", False)]
    n = len(valid)
    if n == 0:
        return dict(n=0)
    has_trapped = [1 if r["n_trapped_r1"] > 0 else 0 for r in valid]
    gr_trapped = [1 if r["greedy_r1_trapped"] else 0 for r in valid]
    gr2_trapped = [1 if r["greedy_r2_excess_bits"] > 1e-4 else 0 for r in valid]
    return dict(
        n_movements=n,
        mean_T=round(float(np.mean([r["T"] for r in valid])), 1),
        mean_compression_bits=round(float(np.mean([r["net_compression_bits"] for r in valid])), 2),
        frac_with_any_trapped_lm=round(float(np.mean(has_trapped)), 4),
        count_with_any_trapped_lm=int(sum(has_trapped)),
        mean_n_local_minima_r1=round(float(np.mean([r["n_local_minima_r1"] for r in valid])), 2),
        max_n_local_minima_r1=int(max(r["n_local_minima_r1"] for r in valid)),
        mean_max_lm_barrier_r1=round(float(np.mean([r["max_lm_barrier_r1"] for r in valid])), 2),
        max_lm_barrier_r1=round(float(max(r["max_lm_barrier_r1"] for r in valid)), 2),
        frac_greedy_r1_trapped=round(float(np.mean(gr_trapped)), 4),
        count_greedy_r1_trapped=int(sum(gr_trapped)),
        mean_greedy_r1_excess_when_trapped=round(
            float(np.mean([r["greedy_r1_excess_bits"] for r in valid if r["greedy_r1_trapped"]]))
            if sum(gr_trapped) else 0.0, 2
        ),
        max_greedy_r1_excess_bits=round(float(max(r["greedy_r1_excess_bits"] for r in valid)), 2),
        max_greedy_r1_barrier_bits=round(float(max(r["greedy_r1_barrier_to_global"] for r in valid)), 2),
        frac_greedy_r2_trapped=round(float(np.mean(gr2_trapped)), 4),
        count_greedy_r2_trapped=int(sum(gr2_trapped)),
        mean_pareto_count=round(float(np.mean([r["pareto_count"] for r in valid])), 2),
        mean_skipped_frac=round(float(np.mean([r["skipped_frac"] for r in valid])), 4),
    )


def main():
    t0 = time.time()
    lib = load_c_lib()
    rng = np.random.default_rng(20261229)
    all_out = {}

    for comp in ("Mozart", "Haydn"):
        splits, _ = load_curated_pd_corpus(comp)
        test_mvs = splits["test"]
        print(f"\n================ EXPERIMENT 2: {comp} ({len(test_mvs)} untouched Test movements) ================")
        comp_res = {}
        saved_showcase = False

        for pool_mode in ("top_gain", "multiscale"):
            real_recs = []
            null_recs = []
            for idx, mv in enumerate(test_mvs):
                seq = movement_to_tokens(mv)
                verify = (idx < 2 and pool_mode == "top_gain")
                rec = analyze_sequence(lib, seq, M=12, pool_mode=pool_mode, verify_roundtrip=verify)
                rec["movement_id"] = mv.movement_id
                rec["work_id"] = mv.work_id
                arrs = rec.pop("_arrays", None)
                real_recs.append(rec)

                # Paired length- and bigram-matched 1st-order Markov null surrogate
                null_seq = sample_markov1_surrogate(seq, rng)
                nrec = analyze_sequence(lib, null_seq, M=12, pool_mode=pool_mode, verify_roundtrip=False)
                nrec["movement_id"] = mv.movement_id + "_markov1_null"
                nrec.pop("_arrays", None)
                null_recs.append(nrec)

            # Save the richest trapped movement's exact 4,096-point lattice for plotting!
            if pool_mode == "top_gain" and not saved_showcase:
                trapped_real = [
                    (i, r) for i, r in enumerate(real_recs)
                    if not r.get("skipped") and r["greedy_r1_trapped"]
                ]
                if not trapped_real:
                    trapped_real = [
                        (i, r) for i, r in enumerate(real_recs)
                        if not r.get("skipped") and r["n_trapped_r1"] > 0
                    ]
                if trapped_real:
                    trapped_real.sort(key=lambda x: (-x[1]["greedy_r1_excess_bits"], -x[1]["max_lm_barrier_r1"]))
                    best_i, best_r = trapped_real[0]
                    seq_b = movement_to_tokens(test_mvs[best_i])
                    rec_b = analyze_sequence(lib, seq_b, M=12, pool_mode="top_gain", verify_roundtrip=True)
                    out_m, out_r = rec_b.pop("_arrays")
                    np.savez_compressed(
                        os.path.join(OUT_DIR, f"exp2_{comp.lower()}_showcase.npz"),
                        model_bits=out_m,
                        resid_bits=out_r,
                        movement_id=test_mvs[best_i].movement_id,
                    )
                    saved_showcase = True

            s_real = summarize_records(real_recs)
            s_null = summarize_records(null_recs)
            comp_res[pool_mode] = dict(
                real_summary=s_real,
                markov1_null_summary=s_null,
                real_movements=real_recs,
                null_movements=null_recs,
            )
            print(f"  [{pool_mode:10s}] REAL  : any_LM={s_real['count_with_any_trapped_lm']}/{s_real['n_movements']} "
                  f"({s_real['frac_with_any_trapped_lm']*100:.1f}%), "
                  f"mean_LMs={s_real['mean_n_local_minima_r1']}, "
                  f"greedy_r1_trapped={s_real['count_greedy_r1_trapped']}/{s_real['n_movements']} "
                  f"(max_excess={s_real['max_greedy_r1_excess_bits']:.1f}b, max_barrier={s_real['max_lm_barrier_r1']:.1f}b), "
                  f"greedy_r2_trapped={s_real['count_greedy_r2_trapped']}/{s_real['n_movements']}, "
                  f"Pareto_skipped={s_real['mean_skipped_frac']*100:.1f}%")
            print(f"  [{pool_mode:10s}] MARKOV: any_LM={s_null['count_with_any_trapped_lm']}/{s_null['n_movements']} "
                  f"({s_null['frac_with_any_trapped_lm']*100:.1f}%), "
                  f"mean_LMs={s_null['mean_n_local_minima_r1']}, "
                  f"greedy_r1_trapped={s_null['count_greedy_r1_trapped']}/{s_null['n_movements']} "
                  f"(max_excess={s_null['max_greedy_r1_excess_bits']:.1f}b, max_barrier={s_null['max_lm_barrier_r1']:.1f}b), "
                  f"greedy_r2_trapped={s_null['count_greedy_r2_trapped']}/{s_null['n_movements']}, "
                  f"Pareto_skipped={s_null['mean_skipped_frac']*100:.1f}%")

        all_out[comp] = comp_res

    all_out["runtime_sec"] = round(time.time() - t0, 2)
    path = os.path.join(OUT_DIR, "exp2_motif_dictionary_results.json")
    with open(path, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved Experiment 2 results to {path} in {all_out['runtime_sec']}s")


if __name__ == "__main__":
    main()
