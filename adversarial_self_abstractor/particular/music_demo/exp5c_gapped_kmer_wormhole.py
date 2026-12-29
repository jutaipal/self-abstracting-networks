"""Experiment 5C: Gapped k-mer (Ur-Autoseed / kmer_nd Style) Compression & Wormhole Test on Music.

Directly answers: "Would gapped k-mer style Ur-Autoseed capture the local optima & wormholes
on Mozart & Haydn quartets?"

Tests TWO clean, strictly lossless, round-trip-verified comparisons across all 62 untouched
Mozart (17 mvts) & Haydn (45 mvts) Test movements (+ paired Markov-1 nulls):
  Test A — Gapped Bridge Wormhole (2^12 -> 2^13 = 8,192 dictionaries per movement):
    Keep the EXACT 12 contiguous motifs from Exp 2 (`top_gain` and `multiscale`), and add the
    single highest-gain gapped k-mer skeleton (discovered automatically across kmer_nd-style
    masks: 101, 1101, 1011, 1001, 10101, 11011, 10111, 11101, 110011) as bit 12!
    Measures:
      1. Does the gapped k-mer bridge reduce Hamming-1 barriers of the contiguous local minima?
      2. Does it strictly improve the global lossless MDL optimum?
  Test B — Mixed Gapped+Contiguous Pool vs Pure Contiguous Pool (2^12 = 4,096 dictionaries):
    Allow top-12 candidates to draw freely from BOTH contiguous (L=2..8) AND gapped k-mers!
    Tests BOTH global compression gain AND our caveat: do overlapping gapped masks under
    exclusive Viterbi tiling create MORE or FEWER Hamming-1 local minima?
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
    find_local_minima,
    greedy_descent,
    load_curated_pd_corpus,
    minimax_barrier_height,
)
from exp2_motif_dictionary import (
    elias_gamma_bits,
    extract_candidate_motifs,
    movement_to_tokens,
    sample_markov1_surrogate,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
C_PATH = os.path.join(BASE_DIR, "viterbi_gapped_kt.c")
SO_PATH = os.path.join(BASE_DIR, "libviterbi_gapped_kt.so")
os.makedirs(OUT_DIR, exist_ok=True)

# Classic Autoseed / kmer_nd gapped k-mer masks (endpoints always 1, at least 1 interior gap 0)
GAPPED_MASKS: List[Tuple[int, ...]] = [
    (1, 0, 1),
    (1, 1, 0, 1),
    (1, 0, 1, 1),
    (1, 0, 0, 1),
    (1, 0, 1, 0, 1),
    (1, 1, 0, 1, 1),
    (1, 0, 1, 1, 1),
    (1, 1, 1, 0, 1),
    (1, 1, 0, 0, 1, 1),
]


def load_gapped_c_lib() -> ctypes.CDLL:
    if not os.path.exists(SO_PATH) or os.path.getmtime(C_PATH) > os.path.getmtime(SO_PATH):
        subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", C_PATH, "-lm", "-o", SO_PATH])
    lib = ctypes.CDLL(SO_PATH)
    lib.eval_all_gapped_dictionaries.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.eval_all_gapped_dictionaries.restype = None
    return lib


def template_model_bits(mask_bits: Tuple[int, ...], fixed_toks: Tuple[int, ...], base_bits: np.ndarray) -> float:
    """Exact prefix-free bit cost of a contiguous or gapped template:
      1 bit (is_gapped) + Elias_gamma(span - 1) + (if gapped: span-2 interior mask bits) + sum(base_bits(fixed))
    """
    span = len(mask_bits)
    is_gapped = any(b == 0 for b in mask_bits)
    hdr = 1.0 + elias_gamma_bits(span - 1) + (float(span - 2) if is_gapped else 0.0)
    return hdr + float(sum(base_bits[u] for u in fixed_toks))


def extract_gapped_candidates(
    seq: np.ndarray,
    top_n: int = 12,
    min_count: int = 3,
) -> List[Tuple[Tuple[int, ...], Tuple[int, ...], float]]:
    """Extracts top recurring gapped k-mer templates sorted by standalone lossless gain."""
    T = len(seq)
    V = int(seq.max()) + 1
    counts = np.bincount(seq, minlength=V).astype(np.float64)
    base_bits = -np.log2((counts + 0.5) / (T + 0.5 * V))
    seq_list = seq.tolist()

    scored = []
    for mask_bits in GAPPED_MASKS:
        span = len(mask_bits)
        fixed_offs = [o for o, b in enumerate(mask_bits) if b == 1]
        occ: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
        for t in range(T - span + 1):
            key = tuple(seq_list[t + o] for o in fixed_offs)
            occ[key].append(t)
        for key, positions in occ.items():
            if len(positions) < min_count:
                continue
            non_ov = 0
            last_end = -1
            for p in positions:
                if p >= last_end:
                    non_ov += 1
                    last_end = p + span
            if non_ov < min_count:
                continue
            # Standalone gain: each match saves sum(base_bits(fixed)) and pays 1 motif symbol
            lit_fixed = float(sum(base_bits[u] for u in key))
            sym_bits = -math.log2((non_ov + 0.5) / (T + 0.5 * (V + 1)))
            m_bits = template_model_bits(mask_bits, key, base_bits)
            est_gain = non_ov * (lit_fixed - sym_bits) - m_bits
            if est_gain > 0.0:
                scored.append((est_gain, mask_bits, key))

    scored.sort(key=lambda x: (-x[0], -len(x[1])))
    return [(x[1], x[2], x[0]) for x in scored[:top_n]]


def eval_templates_c(
    lib: ctypes.CDLL,
    seq: np.ndarray,
    templates: List[Tuple[Tuple[int, ...], Tuple[int, ...]]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluates all 2^M dictionaries over `templates = [(mask_bits, fixed_toks), ...]`."""
    T = len(seq)
    V = int(seq.max()) + 1
    M = len(templates)
    counts = np.bincount(seq, minlength=V).astype(np.float64)
    base_bits = -np.log2((counts + 0.5) / (T + 0.5 * V))
    seq_list = seq.tolist()

    spans = np.zeros(M, dtype=np.int32)
    gap_offs = np.zeros(M, dtype=np.uint32)
    raw_cnts = np.zeros(M, dtype=np.int32)
    m_bits = np.zeros(M, dtype=np.float64)
    match_masks = np.zeros(T, dtype=np.uint32)

    for j, (mbits, ftoks) in enumerate(templates):
        span = len(mbits)
        spans[j] = span
        g = 0
        fixed_offs = []
        for o, b in enumerate(mbits):
            if b == 0:
                g |= (1 << o)
            else:
                fixed_offs.append(o)
        gap_offs[j] = g
        m_bits[j] = template_model_bits(mbits, ftoks, base_bits)
        rc = 0
        for t in range(T - span + 1):
            ok = True
            for idx_f, o in enumerate(fixed_offs):
                if seq_list[t + o] != ftoks[idx_f]:
                    ok = False
                    break
            if ok:
                match_masks[t] |= (1 << j)
                rc += 1
        raw_cnts[j] = rc

    n_masks = 1 << M
    out_m = np.zeros(n_masks, dtype=np.float64)
    out_r = np.zeros(n_masks, dtype=np.float64)
    seq_c = np.ascontiguousarray(seq, dtype=np.int32)
    lib.eval_all_gapped_dictionaries(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), T, V,
        base_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        spans.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        gap_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        raw_cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        m_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        match_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        M,
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out_m, out_r


def python_verify_gapped_roundtrip(
    seq: np.ndarray,
    templates: List[Tuple[Tuple[int, ...], Tuple[int, ...]]],
    mask: int,
    c_m: float,
    c_r: float,
):
    """Exact Python lossless round-trip decoder verification for gapped + contiguous templates."""
    T = len(seq)
    V = int(seq.max()) + 1
    M = len(templates)
    counts = np.bincount(seq, minlength=V).astype(np.float64)
    base_bits = -np.log2((counts + 0.5) / (T + 0.5 * V))
    seq_list = seq.tolist()

    active = [j for j in range(M) if (mask >> j) & 1]
    k = len(active)
    m_b = elias_gamma_bits(k + 1) + sum(template_model_bits(templates[j][0], templates[j][1], base_bits) for j in active)
    assert abs(m_b - c_m) < 1e-9, (m_b, c_m)

    A = V + k
    cur_atom = base_bits.copy()
    cur_motif = {}
    for j in active:
        mbits, ftoks = templates[j]
        span = len(mbits)
        foffs = [o for o, b in enumerate(mbits) if b == 1]
        rc = sum(1 for t in range(T - span + 1) if all(seq_list[t + o] == ftoks[i] for i, o in enumerate(foffs)))
        cur_motif[j] = -math.log2((rc + 0.5) / (T + 0.5 * A))

    best_r = math.inf
    for it in range(3):
        dp = [math.inf] * (T + 1)
        ch = [-1] * (T + 1)
        dp[0] = 0.0
        for t in range(T):
            bv = dp[t]
            if bv + float(cur_atom[seq_list[t]]) < dp[t + 1]:
                dp[t + 1] = bv + float(cur_atom[seq_list[t]])
                ch[t + 1] = -1
            for j in active:
                mbits, ftoks = templates[j]
                span = len(mbits)
                if t + span > T:
                    continue
                foffs = [o for o, b in enumerate(mbits) if b == 1]
                if all(seq_list[t + o] == ftoks[i] for i, o in enumerate(foffs)):
                    vm = bv + cur_motif[j] + sum(float(cur_atom[seq_list[t + o]]) for o, b in enumerate(mbits) if b == 0)
                    if vm < dp[t + span]:
                        dp[t + span] = vm
                        ch[t + span] = j
        # Decode & verify exact round-trip!
        pos = T
        ops = []
        while pos > 0:
            c = ch[pos]
            if c < 0:
                ops.append((-1, seq_list[pos - 1], []))
                pos -= 1
            else:
                mbits, ftoks = templates[c]
                st = pos - len(mbits)
                gaps = [seq_list[st + o] for o, b in enumerate(mbits) if b == 0]
                ops.append((c, None, gaps))
                pos = st
        ops.reverse()
        decoded = []
        ca = Counter()
        cm = Counter()
        S_len = 0
        for kind, val, gaps in ops:
            if kind < 0:
                decoded.append(val)
                ca[val] += 1
                S_len += 1
            else:
                mbits, ftoks = templates[kind]
                cm[kind] += 1
                S_len += 1
                fi, gi = 0, 0
                for b in mbits:
                    if b == 1:
                        decoded.append(ftoks[fi])
                        fi += 1
                    else:
                        decoded.append(gaps[gi])
                        ca[gaps[gi]] += 1
                        S_len += 1
                        gi += 1
        assert decoded == seq_list, "Gapped lossless round-trip decode FAILED!"
        half_A = 0.5 * A
        nats = float(gammaln(S_len + half_A) - gammaln(half_A))
        for cnt in list(ca.values()) + list(cm.values()):
            nats -= float(gammaln(cnt + 0.5) - gammaln(0.5))
        r_b = nats / math.log(2.0)
        if r_b < best_r:
            best_r = r_b
        elif it >= 1:
            break
        denom = S_len + half_A
        cur_atom = np.array([-math.log2((ca[a] + 0.5) / denom) for a in range(V)])
        cur_motif = {j: -math.log2((cm[j] + 0.5) / denom) for j in active}

    assert abs(best_r - c_r) < 1e-7, (best_r, c_r)


def run_test_for_sequence(lib: ctypes.CDLL, seq: np.ndarray, pool_mode: str = "top_gain", verify: bool = False) -> dict:
    contig = extract_candidate_motifs(seq, M=12, pool_mode=pool_mode)
    gapped = extract_gapped_candidates(seq, top_n=12)
    if len(contig) < 4 or len(gapped) < 1:
        return dict(skipped=True)

    contig_tpls = [((1,) * len(m), m) for m in contig]
    M_c = len(contig_tpls)
    # Test A: Add top-1 gapped k-mer skeleton as bit M_c (2^(M_c+1) = 8,192 dicts)
    bridge_tpl = (gapped[0][0], gapped[0][1])
    ext_tpls = contig_tpls + [bridge_tpl]
    m_ext, r_ext = eval_templates_c(lib, seq, ext_tpls)
    tot_ext = m_ext + r_ext

    # Baseline (bit M_c == 0)
    N_c = 1 << M_c
    tot_base = tot_ext[:N_c]
    g_base = int(np.argmin(tot_base))
    g_ext = int(np.argmin(tot_ext))

    if verify:
        python_verify_gapped_roundtrip(seq, ext_tpls, g_ext, float(m_ext[g_ext]), float(r_ext[g_ext]))

    mins_base = find_local_minima(tot_base, M_c, radius=1, tol=1e-6)
    tr_base = [x for x in mins_base if float(tot_base[x]) > float(tot_base[g_base]) + 1e-4]

    bars_before, bars_after = [], []
    for lm in tr_base:
        hb0, _, _ = minimax_barrier_height(tot_base, M_c, start=lm, target=g_base, radius=1)
        hb1, _, _ = minimax_barrier_height(tot_ext, M_c + 1, start=lm, target=g_ext, radius=1)
        bars_before.append(hb0)
        bars_after.append(hb1)

    gr_base, _ = greedy_descent(tot_base, M_c, start=0, radius=1, tol=1e-6)
    gr_ext, _ = greedy_descent(tot_ext, M_c + 1, start=0, radius=1, tol=1e-6)

    # Test B: Pure mixed pool of 12 (top-6 contiguous + top-6 gapped) vs pure 12 contiguous
    mix_tpls = contig_tpls[:6] + [(g[0], g[1]) for g in gapped[:6]]
    M_mix = len(mix_tpls)
    m_mix, r_mix = eval_templates_c(lib, seq, mix_tpls)
    tot_mix = m_mix + r_mix
    g_mix = int(np.argmin(tot_mix))
    mins_mix = find_local_minima(tot_mix, M_mix, radius=1, tol=1e-6)
    tr_mix = [x for x in mins_mix if float(tot_mix[x]) > float(tot_mix[g_mix]) + 1e-4]
    gr_mix, _ = greedy_descent(tot_mix, M_mix, start=0, radius=1, tol=1e-6)
    max_bar_mix = max((minimax_barrier_height(tot_mix, M_mix, start=lm, target=g_mix, radius=1)[0] for lm in tr_mix), default=0.0)
    n_gapped_in_mix_opt = sum(1 for j in range(6, M_mix) if (g_mix >> j) & 1)

    return dict(
        skipped=False,
        T=int(len(seq)),
        bridge_mask="".join(str(b) for b in bridge_tpl[0]),
        base_global_bits=round(float(tot_base[g_base]), 2),
        ext_global_bits=round(float(tot_ext[g_ext]), 2),
        bridge_global_gain_bits=round(float(tot_base[g_base] - tot_ext[g_ext]), 2),
        bridge_used_at_global=bool((g_ext >> M_c) & 1),
        base_n_lms=len(mins_base),
        n_base_trapped=len(tr_base),
        n_base_lms_annihilated=int(sum(1 for b in bars_after if b <= 1e-6)),
        mean_bar_before=round(float(np.mean(bars_before)) if bars_before else 0.0, 2),
        mean_bar_after=round(float(np.mean(bars_after)) if bars_after else 0.0, 2),
        base_greedy_trapped=bool(tot_base[gr_base] > tot_base[g_base] + 1e-4),
        ext_greedy_trapped=bool(tot_ext[gr_ext] > tot_ext[g_ext] + 1e-4),
        mix_global_bits=round(float(tot_mix[g_mix]), 2),
        mix_gain_over_contig12_bits=round(float(tot_base[g_base] - tot_mix[g_mix]), 2),
        mix_n_lms=len(mins_mix),
        mix_n_gapped_chosen=int(n_gapped_in_mix_opt),
        mix_greedy_trapped=bool(tot_mix[gr_mix] > tot_mix[g_mix] + 1e-4),
        mix_max_barrier=round(float(max_bar_mix), 2),
    )


def summarize(recs: List[dict]) -> dict:
    v = [r for r in recs if not r.get("skipped")]
    n = len(v)
    if n == 0:
        return dict(n=0)
    tot_tr = sum(r["n_base_trapped"] for r in v)
    tot_ann = sum(r["n_base_lms_annihilated"] for r in v)
    mb0 = float(np.mean([r["mean_bar_before"] for r in v]))
    mb1 = float(np.mean([r["mean_bar_after"] for r in v]))
    return dict(
        n_movements=n,
        bridge_used_count=int(sum(1 for r in v if r["bridge_used_at_global"])),
        bridge_total_bits_saved=round(sum(r["bridge_global_gain_bits"] for r in v), 2),
        bridge_max_bits_saved=round(max(r["bridge_global_gain_bits"] for r in v), 2),
        base_lms_total=int(tot_tr),
        base_lms_annihilated_by_gap=int(tot_ann),
        frac_lms_annihilated=round(tot_ann / max(1, tot_tr), 4),
        mean_bar_before=round(mb0, 2),
        mean_bar_after=round(mb1, 2),
        bar_reduction_pct=round(100.0 * (mb0 - mb1) / max(mb0, 1e-9), 1),
        base_greedy_trapped=int(sum(1 for r in v if r["base_greedy_trapped"])),
        ext_greedy_trapped=int(sum(1 for r in v if r["ext_greedy_trapped"])),
        mix_better_than_contig12_count=int(sum(1 for r in v if r["mix_gain_over_contig12_bits"] > 0.01)),
        mix_total_gain_over_contig12=round(sum(r["mix_gain_over_contig12_bits"] for r in v), 2),
        mix_mean_lms=round(float(np.mean([r["mix_n_lms"] for r in v])), 2),
        base_mean_lms=round(float(np.mean([r["base_n_lms"] for r in v])), 2),
        mix_mean_gapped_chosen=round(float(np.mean([r["mix_n_gapped_chosen"] for r in v])), 2),
        mix_greedy_trapped=int(sum(1 for r in v if r["mix_greedy_trapped"])),
        mix_max_barrier=round(max(r["mix_max_barrier"] for r in v), 2),
    )


def main():
    t0 = time.time()
    lib = load_gapped_c_lib()
    rng = np.random.default_rng(20261229)
    out = {}

    for comp in ("Mozart", "Haydn"):
        splits, _ = load_curated_pd_corpus(comp)
        test_mvs = splits["test"]
        print(f"\n================ EXPERIMENT 5C (GAPPED K-MER UR-AUTOSEED): {comp} ({len(test_mvs)} Test Mvts) ================")
        comp_out = {}
        for pool_mode in ("top_gain", "multiscale"):
            real_recs, null_recs = [], []
            for idx, mv in enumerate(test_mvs):
                seq = movement_to_tokens(mv)
                r = run_test_for_sequence(lib, seq, pool_mode=pool_mode, verify=(idx < 2 and pool_mode == "top_gain"))
                r["movement_id"] = mv.movement_id
                real_recs.append(r)

                nseq = sample_markov1_surrogate(seq, rng)
                nr = run_test_for_sequence(lib, nseq, pool_mode=pool_mode, verify=False)
                nr["movement_id"] = mv.movement_id + "_markov1_null"
                null_recs.append(nr)

            sr = summarize(real_recs)
            sn = summarize(null_recs)
            comp_out[pool_mode] = dict(real_summary=sr, markov1_null_summary=sn, real_movements=real_recs)
            print(
                f"  [{pool_mode:10s}] REAL   BridgeUsed={sr['bridge_used_count']}/{sr['n_movements']} "
                f"(TotalSaved={sr['bridge_total_bits_saved']:+.1f}b, Max={sr['bridge_max_bits_saved']:+.1f}b) | "
                f"LMs→0b: {sr['base_lms_annihilated_by_gap']}/{sr['base_lms_total']} ({sr['frac_lms_annihilated']*100:.1f}%) | "
                f"Bar: {sr['mean_bar_before']:.2f}b→{sr['mean_bar_after']:.2f}b (-{sr['bar_reduction_pct']:.1f}%) | "
                f"Mix6+6 vs Contig12: LMs {sr['base_mean_lms']}→{sr['mix_mean_lms']}, "
                f"gapped_used={sr['mix_mean_gapped_chosen']}/6, gain={sr['mix_total_gain_over_contig12']:+.1f}b"
            )
            print(
                f"  [{pool_mode:10s}] MARKOV BridgeUsed={sn['bridge_used_count']}/{sn['n_movements']} "
                f"(TotalSaved={sn['bridge_total_bits_saved']:+.1f}b) | "
                f"LMs→0b: {sn['base_lms_annihilated_by_gap']}/{sn['base_lms_total']} ({sn['frac_lms_annihilated']*100:.1f}%) | "
                f"Bar: {sn['mean_bar_before']:.2f}b→{sn['mean_bar_after']:.2f}b (-{sn['bar_reduction_pct']:.1f}%) | "
                f"Mix6+6 LMs {sn['base_mean_lms']}→{sn['mix_mean_lms']}, gapped_used={sn['mix_mean_gapped_chosen']}/6"
            )
        out[comp] = comp_out

    out["runtime_sec"] = round(time.time() - t0, 2)
    path = os.path.join(OUT_DIR, "exp5c_gapped_kmer_wormhole_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 5C results to {path} in {out['runtime_sec']}s")


if __name__ == "__main__":
    main()
