"""Autoseed Multinomial-1 PWMs & Parent-Anchored Shard Extension on Music:
Testing the Hypothesis "One Assumes That the k-mers Are Not Lonely".

Rigorous, strictly leak-free evaluation on TWO real musical corpora:
  1. 19-Guitarist Lead-Solo Corpus (206 real MIDI/WJazzD solos) — 5-fold song-split CV
     + G4 4-Family Layer-Cake CMI test (does PWM rescue Moore Blues from L=0 abstention?)
  2. Mozart vs. Haydn Public-Domain String Quartets (strict whole-quartet split!)

Directly tests:
  (Q1) Are musical k-mers lonely? Compare 1-mismatch neighborhood excess of Huddinge-1
       local maxima (using `autoseed_graph.kmer_nd.local_maxima`) against a Markov-1 null
       across k = 3, 4, 5, 6!
  (Q2) Do Autoseed Multinomial-1 PWMs (1-edit neighborhood pooling with `exclude_selected`)
       and Parent-Anchored Shard Extension (extending k=4 cores to W=6..8 fuzzy licks only
       at flank positions with genuine excess over Markov-1 conditional background) beat
       exact k-mers out-of-sample — or add orthogonal signal?
  (Q3) Does adding Shard-Extended Musical PWMs to `autoseed_graph.layer_cake` rescue
       Moore/Classic-Blues from L=0 abstention at strict alpha=0.05?
"""

import glob
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-ur-autoseed")
from autoseed_graph import kmer_nd
from autoseed_graph.layer_cake import layer_cake_fit_binary

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR, extract_lead_guitar_from_midi, load_wjazzd_metheny,
    tokenize_guitar_solo, discover_signed_guitarist_autoseed, doc_ur_v3_vector,
)

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-music-kolmogorov/adversarial_self_abstractor/particular/music_demo")
from common import load_curated_pd_corpus

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/music_autoseed_pwm_shards"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. COMPACT MUSICAL INTERVAL ALPHABET (9 SYMBOLS — ANALOGOUS TO DNA/AA ALPHABET)
# ==============================================================================
# Quantize melodic semitone intervals into 9 musically meaningful contour classes:
#   0: <= -5 (wide leap down)
#   1: -4..-3 (3rd down: blues min3 / triad!)
#   2: -2     (whole step down)
#   3: -1     (half step / chromatic down)
#   4:  0     (unison / repeated note)
#   5: +1     (half step / chromatic up)
#   6: +2     (whole step up)
#   7: +3..+4 (3rd up: blues min3 / triad!)
#   8: >= +5  (wide leap up: 4th/5th/octave!)
ALPH_LABELS = ["<-4", "-3", "-2", "-1", "0", "+1", "+2", "+3", ">+4"]
A = len(ALPH_LABELS)  # 9


def ivs_to_alph(ivs: np.ndarray) -> np.ndarray:
    arr = np.asarray(ivs, dtype=np.int32)
    out = np.empty(len(arr), dtype=np.uint8)
    out[arr <= -5] = 0
    out[(arr == -4) | (arr == -3)] = 1
    out[arr == -2] = 2
    out[arr == -1] = 3
    out[arr == 0] = 4
    out[arr == 1] = 5
    out[arr == 2] = 6
    out[(arr == 3) | (arr == 4)] = 7
    out[arr >= 5] = 8
    return out


def markov1_surrogate(seqs: List[np.ndarray], seed: int = 0) -> List[np.ndarray]:
    """Generates exact length-matched 1st-order Markov null sequences preserving
    unigram + bigram interval transition probabilities (destroying k>=3 motifs!)."""
    rng = np.random.default_rng(seed)
    trans = np.ones((A, A), dtype=np.float64) * 0.5
    init = np.ones(A, dtype=np.float64) * 0.5
    for s in seqs:
        if len(s) < 2:
            continue
        init[s[0]] += 1.0
        for a, b in zip(s[:-1], s[1:]):
            trans[a, b] += 1.0
    init /= init.sum()
    trans /= trans.sum(axis=1, keepdims=True)
    c_init = np.cumsum(init)
    c_trans = np.cumsum(trans, axis=1)
    out = []
    for s in seqs:
        L = len(s)
        if L == 0:
            out.append(s.copy())
            continue
        syn = np.empty(L, dtype=np.uint8)
        cur = int(np.searchsorted(c_init, rng.random()))
        syn[0] = min(A - 1, cur)
        for i in range(1, L):
            cur = int(np.searchsorted(c_trans[cur], rng.random()))
            cur = min(A - 1, cur)
            syn[i] = cur
        out.append(syn)
    return out


def markov1_model(seqs: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Fits exact (unigram, bigram transition) background P_0 for log-odds PWM scoring."""
    uni = np.ones(A, dtype=np.float64)
    trans = np.ones((A, A), dtype=np.float64)
    for s in seqs:
        if len(s) == 0:
            continue
        for x in s:
            uni[x] += 1.0
        for a, b in zip(s[:-1], s[1:]):
            trans[a, b] += 1.0
    uni /= uni.sum()
    trans /= trans.sum(axis=1, keepdims=True)
    return uni, trans


# ==============================================================================
# 2. EXPERIMENT 1: "ARE MUSICAL K-MERS LONELY?" (HUDDINGE-1 CLOUD TEST)
# ==============================================================================
def test_kmer_loneliness(seqs: List[np.ndarray], ks=(3, 4, 5, 6), n_null: int = 8) -> dict:
    """Tests whether Huddinge-1 local-maximum k-mers in real music sit inside a
    statistically enriched 1-substitution cloud (NOT lonely!) compared against
    exact Markov-1 null sequences of identical length and bigram transitions."""
    results = {}
    for k in ks:
        obs_counts = kmer_nd.count_patches(seqs, (k,))
        tot_obs = max(1, sum(obs_counts.values()))
        # Markov-1 expected counts (averaged across n_null draws)
        null_sum = Counter()
        null_cloud_ratios = []
        null_n_nonlonely = []
        null_ics = []

        for r in range(n_null):
            syn = markov1_surrogate(seqs, seed=1000 * k + r)
            nc = kmer_nd.count_patches(syn, (k,))
            for kk, v in nc.items():
                null_sum[kk] += v

        # Expected count map
        exp_map = {kk: v / float(n_null) for kk, v in null_sum.items()}
        # Log-enrichment score for Huddinge-1 local maxima (require obs >= 6)
        enr_scores = {}
        excess_map = {}
        for kk, c in obs_counts.items():
            e = exp_map.get(kk, 0.0)
            if c >= 6:
                enr_scores[kk] = (c + 2.0) / (e + 2.0)
            excess_map[kk] = c - e

        peaks = kmer_nd.local_maxima(enr_scores, (k,), min_score=1.45)

        # For each top peak (up to 40), measure its 1-mismatch neighborhood cloud!
        top_peaks = peaks[:40]
        peak_set = {p.tobytes() for p, _ in top_peaks}

        def _measure_cloud(p_arr, c_map, e_map):
            seed_k = p_arr.tobytes()
            c_seed = float(c_map.get(seed_k, 0))
            e_seed = float(e_map.get(seed_k, 0.0))
            nbr_obs = 0.0
            nbr_exp = 0.0
            nbr_pos_excess = 0
            n_nbrs = 0
            pos_ics = []
            for pos in range(k):
                w = np.zeros(A, dtype=np.float64)
                cur = int(p_arr[pos])
                w[cur] = max(0.0, c_seed - e_seed)
                for sym in range(A):
                    if sym == cur:
                        continue
                    q = p_arr.copy()
                    q[pos] = sym
                    qk = q.tobytes()
                    if qk in peak_set:
                        continue
                    co = float(c_map.get(qk, 0))
                    ce = float(e_map.get(qk, 0.0))
                    nbr_obs += co
                    nbr_exp += ce
                    n_nbrs += 1
                    if co - ce >= 2.0:
                        nbr_pos_excess += 1
                    w[sym] = max(0.0, co - ce)
                tot_w = w.sum()
                if tot_w > 0:
                    pr = w / tot_w
                    h = -float(np.sum(pr[pr > 0] * np.log2(pr[pr > 0])))
                    pos_ics.append(max(0.0, math.log2(A) - h))
            cloud_ratio = (nbr_obs + 5.0) / (nbr_exp + 5.0)
            cloud_z = (nbr_obs - nbr_exp) / math.sqrt(max(1.0, nbr_exp))
            return cloud_ratio, cloud_z, nbr_pos_excess, float(np.mean(pos_ics)) if pos_ics else math.log2(A)

        real_ratios, real_zs, real_n_ex, real_ics = [], [], [], []
        for p_arr, _ in top_peaks:
            cr, cz, ne, ic = _measure_cloud(p_arr, obs_counts, exp_map)
            real_ratios.append(cr)
            real_zs.append(cz)
            real_n_ex.append(ne)
            real_ics.append(ic)

        # Matched null check: take a fresh independent Markov-1 draw, find its top spurious peaks, measure THEIR clouds!
        syn_ctrl = markov1_surrogate(seqs, seed=9999 + k)
        ctrl_counts = kmer_nd.count_patches(syn_ctrl, (k,))
        ctrl_enr = {kk: (c + 2.0) / (exp_map.get(kk, 0.0) + 2.0) for kk, c in ctrl_counts.items() if c >= 6}
        ctrl_peaks = kmer_nd.local_maxima(ctrl_enr, (k,), min_score=1.30)[:40]
        ctrl_ratios, ctrl_zs = [], []
        for p_arr, _ in ctrl_peaks:
            cr, cz, _, _ = _measure_cloud(p_arr, ctrl_counts, exp_map)
            ctrl_ratios.append(cr)
            ctrl_zs.append(cz)

        frac_nonlonely = float(np.mean([z >= 2.0 for z in real_zs])) if real_zs else 0.0
        frac_ctrl_nonlonely = float(np.mean([z >= 2.0 for z in ctrl_zs])) if ctrl_zs else 0.0

        results[f"k={k}"] = dict(
            k=k,
            n_huddinge_peaks=len(peaks),
            n_evaluated=len(top_peaks),
            real_cloud_enrichment=round(float(np.mean(real_ratios)) if real_ratios else 1.0, 3),
            real_cloud_median_z=round(float(np.median(real_zs)) if real_zs else 0.0, 2),
            real_frac_non_lonely_z2=round(frac_nonlonely, 3),
            real_mean_pos_excess_nbrs=round(float(np.mean(real_n_ex)) if real_n_ex else 0.0, 2),
            real_mean_pwm_ic_bits=round(float(np.mean(real_ics)) if real_ics else 0.0, 3),
            max_possible_ic_bits=round(math.log2(A), 3),
            null_n_peaks=len(ctrl_peaks),
            null_cloud_enrichment=round(float(np.mean(ctrl_ratios)) if ctrl_ratios else 1.0, 3),
            null_cloud_median_z=round(float(np.median(ctrl_zs)) if ctrl_zs else 0.0, 2),
            null_frac_non_lonely_z2=round(frac_ctrl_nonlonely, 3),
        )
    return results


# ==============================================================================
# 3. GENUINE AUTOSEED MULTINOMIAL-1 PWM + PARENT-ANCHORED SHARD EXTENSION!
# ==============================================================================
def discover_autoseed_pwms(
    pos_seqs: List[np.ndarray],
    neg_seqs: List[np.ndarray],
    k_core: int = 4,
    max_pwms: int = 8,
    extend_shards: bool = True,
    max_flank: int = 2,
    shard_min_ic_gain: float = 0.22,
    min_pos_count: int = 4,
    precomp_pos_c: Counter = None,
    precomp_neg_c: Counter = None,
    precomp_bg: tuple = None,
) -> List[dict]:
    """Discovers class-enriched Huddinge-1 local-maximum k-mer seeds (strictly on training
    fold!), builds their Autoseed Multinomial-1 PWMs (1-mismatch cloud with `exclude_selected`),
    and optionally runs Parent-Anchored Shard Extension outward up to `max_flank` notes on
    each side — keeping ONLY flank slots with genuine excess over the class's background
    Markov-1 conditional distribution (`vertical_shard` suppression of passive carry-over!)."""
    pos_c = precomp_pos_c if precomp_pos_c is not None else kmer_nd.count_patches(pos_seqs, (k_core,))
    neg_c = precomp_neg_c if precomp_neg_c is not None else kmer_nd.count_patches(neg_seqs, (k_core,))
    tot_p = max(1.0, float(sum(pos_c.values())))
    tot_n = max(1.0, float(sum(neg_c.values())))
    scale = tot_p / tot_n

    # Excess and smoothed enrichment score (pos vs neg)
    enr = {}
    excess = {}
    for kk, cp in pos_c.items():
        cn = neg_c.get(kk, 0) * scale
        excess[kk] = cp - cn
        if cp >= min_pos_count:
            enr[kk] = (cp + 1.5) / (cn + 1.5)

    peaks = kmer_nd.local_maxima(enr, (k_core,), min_score=1.35)
    # Rank by z-weighted excess so we get genuine high-support enriched seeds, not rare noise!
    scored = []
    for p_arr, sc_val in peaks:
        kk = p_arr.tobytes()
        cp = float(pos_c[kk])
        cn = float(neg_c.get(kk, 0)) * scale
        z = (cp - cn) / math.sqrt(max(1.5, cn + 1.5))
        if z >= 1.2:
            scored.append((z, p_arr, sc_val, cp, cn))
    scored.sort(key=lambda x: -x[0])
    chosen = scored[:max_pwms]
    if not chosen:
        return []

    chosen_keys = {p_arr.tobytes() for _, p_arr, _, _, _ in chosen}
    if precomp_bg is not None:
        bg_uni, bg_trans, bg_rev_trans = precomp_bg
    else:
        bg_uni, bg_trans = markov1_model(neg_seqs if neg_seqs else pos_seqs)
        bg_rev_trans = markov1_model([s[::-1] for s in (neg_seqs if neg_seqs else pos_seqs)])[1]

    # Concatenate sequences with sentinel 255 for fast vectorized anchored-flank lookup!
    def _concat_with_sep(slist):
        if not slist:
            return np.zeros(0, dtype=np.uint8)
        parts = []
        for s in slist:
            if len(s) >= k_core + 2:
                parts.append(s)
                parts.append(np.array([255, 255, 255, 255], dtype=np.uint8))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint8)

    pos_cat = _concat_with_sep(pos_seqs) if (extend_shards and max_flank > 0) else None
    neg_cat = _concat_with_sep(neg_seqs[:45]) if (extend_shards and max_flank > 0) else None  # subsample neg for fast flank null
    pos_win = np.lib.stride_tricks.sliding_window_view(pos_cat, k_core) if (pos_cat is not None and len(pos_cat) >= k_core) else None
    neg_win = np.lib.stride_tricks.sliding_window_view(neg_cat, k_core) if (neg_cat is not None and len(neg_cat) >= k_core) else None

    pwms = []
    for z, p_arr, sc_val, cp, cn in chosen:
        seed_k = p_arr.tobytes()
        base_ex = max(0.5, float(excess.get(seed_k, 0.0)))

        # --- Step A: Multinomial-1 Core PWM (seed + 1-mismatch cloud, excluding other peaks!) ---
        core_mat = np.zeros((k_core, A), dtype=np.float64)
        for pos in range(k_core):
            cur = int(p_arr[pos])
            core_mat[pos, cur] = base_ex + 0.35
            for sym in range(A):
                if sym == cur:
                    continue
                q = p_arr.copy()
                q[pos] = sym
                qk = q.tobytes()
                if qk in chosen_keys:
                    core_mat[pos, sym] = 0.35  # Exclude competing peak (Autoseed `exclude_selected`)!
                else:
                    core_mat[pos, sym] = max(0.0, float(excess.get(qk, 0.0))) + 0.35
            core_mat[pos] /= core_mat[pos].sum()

        def _col_ic(pr):
            return max(0.0, math.log2(A) + float(np.sum(pr[pr > 0] * np.log2(pr[pr > 0]))))

        # --- Step B: Parent-Anchored Shard Extension (vectorized!) ---
        left_cols, right_cols = [], []
        if extend_shards and max_flank > 0 and pos_win is not None:
            def _anchored_flanks_vec(cat_arr, win_arr):
                fl_L = [np.zeros(A, dtype=np.float64) for _ in range(max_flank)]
                fl_R = [np.zeros(A, dtype=np.float64) for _ in range(max_flank)]
                if win_arr is None or len(win_arr) == 0:
                    return fl_L, fl_R, 0
                mism = np.sum(win_arr != p_arr[None, :], axis=1)
                hits = np.flatnonzero(mism <= 1)
                L_c = len(cat_arr)
                for off in range(1, max_flank + 1):
                    li = hits - off
                    li = li[li >= 0]
                    lv = cat_arr[li]
                    lv = lv[lv < A]
                    if len(lv):
                        fl_L[off - 1] = np.bincount(lv, minlength=A).astype(np.float64)
                    ri = hits + k_core - 1 + off
                    ri = ri[ri < L_c]
                    rv = cat_arr[ri]
                    rv = rv[rv < A]
                    if len(rv):
                        fl_R[off - 1] = np.bincount(rv, minlength=A).astype(np.float64)
                return fl_L, fl_R, len(hits)

            pL, pR, n_ph = _anchored_flanks_vec(pos_cat, pos_win)
            nL, nR, n_nh = _anchored_flanks_vec(neg_cat, neg_win)

            # Parent-anchored shard test (vertical_shard principle!):
            # Expected flank counts given the core seed = neg_anchored_flank_dist * n_ph (or Markov-1 if n_nh < 5)
            for side, p_fl, n_fl, out_cols, anchor_sym, trans_m in [
                ("L", pL, nL, left_cols, int(p_arr[0]), bg_rev_trans),
                ("R", pR, nR, right_cols, int(p_arr[-1]), bg_trans),
            ]:
                prev_sym = anchor_sym
                for off in range(max_flank):
                    obs_v = p_fl[off]
                    tot_f = obs_v.sum()
                    if tot_f < 6.0:
                        break
                    # Parent-anchored null distribution: blend empirical neg-anchored flank + Markov-1 conditional
                    if n_fl[off].sum() >= 6.0:
                        null_p = (n_fl[off] + 1.0) / (n_fl[off].sum() + A)
                    else:
                        null_p = trans_m[prev_sym] if off == 0 else bg_uni
                    exp_v = null_p * tot_f
                    # Vertical shard excess (C_obs - C_exp_given_parent) + KL divergence in bits!
                    obs_p = (obs_v + 0.5) / (tot_f + 0.5 * A)
                    kl_bits = float(np.sum(obs_p * np.log2(obs_p / np.maximum(null_p, 1e-6))))
                    # Chi-square / G-test significance gate (prevents passive dangling-note carry-over!)
                    g_stat = 2.0 * tot_f * kl_bits * math.log(2.0)
                    # Accept flank slot ONLY if KL > threshold AND G-stat > 14.0 (~p < 0.08 df=8)
                    if kl_bits >= shard_min_ic_gain and g_stat >= 14.0:
                        # Excess-weighted PWM column
                        ex_w = np.maximum(0.0, obs_v - exp_v) + 0.35
                        col_p = ex_w / ex_w.sum()
                        out_cols.append(col_p)
                        prev_sym = int(np.argmax(col_p))
                    else:
                        break  # Stop shard extension when information hits background!

        # Assemble full PWM: [left_flanks (reversed) | core_mat | right_flanks]
        cols = list(reversed(left_cols)) + [core_mat[i] for i in range(k_core)] + right_cols
        pwm_probs = np.stack(cols, axis=0)  # (W, A)
        log_odds = np.log2(np.maximum(pwm_probs, 1e-4) / np.maximum(bg_uni[None, :], 1e-4))
        col_ics = [round(_col_ic(pwm_probs[i]), 3) for i in range(len(cols))]
        consensus = [ALPH_LABELS[int(np.argmax(pwm_probs[i]))] for i in range(len(cols))]

        pwms.append(dict(
            seed=[ALPH_LABELS[int(x)] for x in p_arr],
            consensus=consensus,
            width=int(len(cols)),
            core_width=int(k_core),
            n_left_ext=len(left_cols),
            n_right_ext=len(right_cols),
            z_seed=round(float(z), 2),
            pos_count=int(cp),
            probs=pwm_probs,
            log_odds=log_odds,
            col_ics=col_ics,
            total_ic=round(float(sum(col_ics)), 2),
        ))
    return pwms


def scan_seq_with_pwms(seq: np.ndarray, pwms: List[dict]) -> np.ndarray:
    """Scans a musical interval sequence with a bank of Autoseed PWMs, returning 2 physics-backed
    features per PWM:
      1. `max_lod`: best match log-odds score anywhere in the solo (peak binding affinity)
      2. `occ`:     length-normalized LogSumExp occupancy = logsumexp(lod / T) - log(L)
                    (total fuzzy PWM occurrence density across the solo, smooth & noise-robust!)"""
    out = np.zeros(len(pwms) * 2, dtype=np.float64)
    L = len(seq)
    for i, m in enumerate(pwms):
        W = m["width"]
        if L < W:
            continue
        w = np.lib.stride_tricks.sliding_window_view(seq, W)  # (L-W+1, W)
        lod = m["log_odds"]  # (W, A)
        scores = np.sum(lod[np.arange(W)[None, :], w], axis=1)
        out[2 * i] = float(np.max(scores))
        # Soft TF-occupancy (Boltzmann partition function over sequence positions!)
        out[2 * i + 1] = float(logsumexp(scores * 0.7) - math.log(len(scores)))
    return out


# ==============================================================================
# 4. LEAK-FREE BENCHMARK 1: 19-GUITARIST SOLO CLASSIFICATION (5-FOLD CV)
# ==============================================================================
def run_guitarist_pwm_benchmark():
    print("\n================ [1] LOADING 206-SONG, 19-GUITARIST CORPUS ================", flush=True)
    raw = {}
    for a in sorted(os.listdir(BITMIDI_DIR)):
        p = os.path.join(BITMIDI_DIR, a)
        if os.path.isdir(p):
            ds = []
            for mp in sorted(glob.glob(os.path.join(p, "*.mid"))):
                r = extract_lead_guitar_from_midi(mp)
                if r is not None:
                    d = tokenize_guitar_solo(r)
                    pitches = np.array([n[2] for n in r["notes"]], dtype=np.int32)
                    d["alph_seq"] = ivs_to_alph(np.diff(pitches))
                    ds.append(d)
            if len(ds) >= 4:
                raw[a] = ds
    raw["Pat_Metheny"] = []
    for r in load_wjazzd_metheny():
        d = tokenize_guitar_solo(r)
        pitches = np.array([n[2] for n in r["notes"]], dtype=np.int32)
        d["alph_seq"] = ivs_to_alph(np.diff(pitches))
        raw["Pat_Metheny"].append(d)

    artists = sorted(raw.keys())
    all_docs, all_seqs, all_y = [], [], []
    for ci, a in enumerate(artists):
        for d in raw[a]:
            all_docs.append(d)
            all_seqs.append(d["alph_seq"])
            all_y.append(ci)
    all_y = np.array(all_y, dtype=np.int64)
    print(f"  Loaded {len(all_docs)} solos across {len(artists)} guitarists ({sum(len(s) for s in all_seqs):,} interval tokens)", flush=True)

    # --- PART A: ARE GUITARIST K-MERS LONELY? ---
    print("\n================ [2] TEST: ARE MUSICAL K-MERS LONELY? (GUITARISTS) ================", flush=True)
    lonely_guitar = test_kmer_loneliness(all_seqs, ks=(3, 4, 5, 6), n_null=8)
    for k_lbl, st in lonely_guitar.items():
        print(f"  {k_lbl}: {st['n_huddinge_peaks']:3d} peaks | Cloud Enrich={st['real_cloud_enrichment']:.2f}x (Null {st['null_cloud_enrichment']:.2f}x) | "
              f"Median Cloud Z={st['real_cloud_median_z']:+5.2f} (Null {st['null_cloud_median_z']:+5.2f}) | "
              f"Non-Lonely(Z>=2)={100*st['real_frac_non_lonely_z2']:4.1f}% (Null {100*st['null_frac_non_lonely_z2']:4.1f}%) | "
              f"PWM IC={st['real_mean_pwm_ic_bits']:.2f}/{st['max_possible_ic_bits']:.2f}b", flush=True)

    # --- PART B: STRICT 5-FOLD CV BENCHMARK (ZERO LEAKAGE — PWMS & K-MERS REFIT PER FOLD!) ---
    print("\n================ [3] STRICT 5-FOLD CV: EXACT K-MERS vs AUTOSEED PWM vs SHARD-PWM ================", flush=True)
    # Precompute per-song k=4 and k=5 patch counts ONCE (50x speedup, exact same math!)
    song_c4 = [kmer_nd.count_patches([s], (4,)) if len(s) >= 4 else Counter() for s in all_seqs]
    song_c5 = [kmer_nd.count_patches([s], (5,)) if len(s) >= 5 else Counter() for s in all_seqs]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_cls = len(artists)
    probs = {k: np.zeros((len(all_docs), n_cls), dtype=np.float64)
             for k in ("exact_kmer_urv3", "exact_k4_only", "pwm_core_k4", "pwm_shard_ext", "pwm_k5_shard_ext", "combined_kmer_plus_shard_pwm")}
    n_sharded_ext_widths = []

    for fi, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(all_docs)), all_y)):
        # 1. Exact k-mer Ur-Autoseed v3 baseline (refit strictly on train fold!)
        tr_by_art = defaultdict(list)
        tr_seqs_by_art = defaultdict(list)
        tr_c4_by_art = defaultdict(Counter)
        tr_c5_by_art = defaultdict(Counter)
        tot_tr_c4, tot_tr_c5 = Counter(), Counter()
        for i in tr_idx:
            a = artists[all_y[i]]
            tr_by_art[a].append(all_docs[i])
            tr_seqs_by_art[a].append(all_seqs[i])
            tr_c4_by_art[a].update(song_c4[i])
            tr_c5_by_art[a].update(song_c5[i])
            tot_tr_c4.update(song_c4[i])
            tot_tr_c5.update(song_c5[i])

        bg_u, bg_t = markov1_model([all_seqs[i] for i in tr_idx])
        bg_rt = markov1_model([all_seqs[i][::-1] for i in tr_idx])[1]
        fold_bg = (bg_u, bg_t, bg_rt)

        vocab_f, _, _, _, _ = discover_signed_guitarist_autoseed(tr_by_art, top_k_vocab=180)
        X_ur_tr = np.stack([doc_ur_v3_vector(all_docs[i], vocab_f) for i in tr_idx])
        X_ur_te = np.stack([doc_ur_v3_vector(all_docs[i], vocab_f) for i in te_idx])

        bank_core, bank_shard, bank_k5_shard, exact_k4_keys = [], [], [], []
        for ci, a in enumerate(artists):
            pos_s = tr_seqs_by_art[a]
            neg_s = [all_seqs[i] for i in tr_idx if all_y[i] != ci]
            neg_c4 = tot_tr_c4 - tr_c4_by_art[a]
            neg_c5 = tot_tr_c5 - tr_c5_by_art[a]
            pw_c = discover_autoseed_pwms(pos_s, neg_s, k_core=4, max_pwms=6, extend_shards=False, min_pos_count=3,
                                          precomp_pos_c=tr_c4_by_art[a], precomp_neg_c=neg_c4, precomp_bg=fold_bg)
            pw_s = discover_autoseed_pwms(pos_s, neg_s, k_core=4, max_pwms=6, extend_shards=True, max_flank=2, shard_min_ic_gain=0.22, min_pos_count=3,
                                          precomp_pos_c=tr_c4_by_art[a], precomp_neg_c=neg_c4, precomp_bg=fold_bg)
            pw_5 = discover_autoseed_pwms(pos_s, neg_s, k_core=5, max_pwms=6, extend_shards=True, max_flank=2, shard_min_ic_gain=0.22, min_pos_count=3,
                                          precomp_pos_c=tr_c5_by_art[a], precomp_neg_c=neg_c5, precomp_bg=fold_bg)
            bank_core.extend(pw_c)
            bank_shard.extend(pw_s)
            bank_k5_shard.extend(pw_5)
            for m in pw_c:
                exact_k4_keys.append(bytes([ALPH_LABELS.index(x) for x in m["seed"]]))
            if fi == 0:
                n_sharded_ext_widths.extend([m["width"] for m in pw_s])

        exact_k4_keys = list(dict.fromkeys(exact_k4_keys))

        def _exact_k4_vec(idx):
            c = song_c4[idx]
            tot = max(1.0, float(len(all_seqs[idx]) - 3))
            return np.array([math.log1p(c.get(k, 0)) / math.sqrt(tot) for k in exact_k4_keys], dtype=np.float64)

        X_ek4_tr = np.stack([_exact_k4_vec(i) for i in tr_idx])
        X_ek4_te = np.stack([_exact_k4_vec(i) for i in te_idx])
        X_pwc_tr = np.stack([scan_seq_with_pwms(all_seqs[i], bank_core) for i in tr_idx])
        X_pwc_te = np.stack([scan_seq_with_pwms(all_seqs[i], bank_core) for i in te_idx])
        X_pws_tr = np.stack([scan_seq_with_pwms(all_seqs[i], bank_shard) for i in tr_idx])
        X_pws_te = np.stack([scan_seq_with_pwms(all_seqs[i], bank_shard) for i in te_idx])
        X_pw5_tr = np.stack([scan_seq_with_pwms(all_seqs[i], bank_k5_shard) for i in tr_idx])
        X_pw5_te = np.stack([scan_seq_with_pwms(all_seqs[i], bank_k5_shard) for i in te_idx])

        X_cmb_tr = np.hstack([X_ur_tr, X_pws_tr, X_pw5_tr])
        X_cmb_te = np.hstack([X_ur_te, X_pws_te, X_pw5_te])

        y_tr = all_y[tr_idx]
        for key, Xtr, Xte, Cval in [
            ("exact_kmer_urv3", X_ur_tr, X_ur_te, 0.25),
            ("exact_k4_only",   X_ek4_tr, X_ek4_te, 0.20),
            ("pwm_core_k4",     X_pwc_tr, X_pwc_te, 0.15),
            ("pwm_shard_ext",   X_pws_tr, X_pws_te, 0.15),
            ("pwm_k5_shard_ext", X_pw5_tr, X_pw5_te, 0.15),
            ("combined_kmer_plus_shard_pwm", X_cmb_tr, X_cmb_te, 0.15),
        ]:
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=Cval, max_iter=1500, class_weight="balanced")
            clf.fit(sc.transform(Xtr), y_tr)
            probs[key][te_idx] = clf.predict_proba(sc.transform(Xte))

    cv_summary = {}
    for key, P in probs.items():
        aucs = [roc_auc_score((all_y == c).astype(int), P[:, c]) for c in range(n_cls)]
        top1 = float(np.mean(np.argmax(P, axis=1) == all_y))
        top3 = float(np.mean([all_y[i] in np.argsort(-P[i])[:3] for i in range(len(all_y))]))
        cv_summary[key] = dict(
            macro_auc=round(float(np.mean(aucs)), 4),
            top1_acc=round(top1, 4),
            top3_acc=round(top3, 4),
        )
        print(f"  [{key:28s}] Macro AUC = {np.mean(aucs):.4f} | Top-1 = {100*top1:5.1f}% | Top-3 = {100*top3:5.1f}%", flush=True)

    # --- PART C: G4 4-FAMILY LAYER-CAKE TEST (DOES SHARD-PWM RESCUE MOORE BLUES AT ALPHA=0.05?) ---
    print("\n================ [4] G4 4-FAMILY LAYER-CAKE: EXACT K-MERS vs +SHARD-EXTENDED PWMs (STRICT ALPHA=0.05) ================", flush=True)
    families = {
        "moore":   {"Gary_Moore", "BB_King", "Eric_Clapton", "David_Gilmour", "Jimi_Hendrix"},
        "santana": {"Carlos_Santana", "Slash", "Pat_Metheny"},
        "reggae":  {"Bob_Marley", "Mark_Knopfler"},
        "yngwie":  {"Alexi_Laiho_COB", "Helloween_Shred", "Emppu_Nightwish", "Kirk_Hammett", "Randy_Rhoads_Ozzy", "Eddie_Van_Halen", "Ritchie_Blackmore"},
    }
    art_all = [artists[c] for c in all_y]
    g4_lc_results = {}
    for fam, aset in families.items():
        y_fam = np.array([1.0 if a in aset else 0.0 for a in art_all], dtype=np.float64)
        # Strict 5-fold OOF evaluation for Layer-Cake (Exact k-mers ONLY vs Shard-PWM ONLY vs Combined!)
        skf_f = StratifiedKFold(n_splits=5, shuffle=True, random_state=77)
        oof = {m: np.zeros(len(all_docs)) for m in ("exact_kmer_lc", "shard_pwm_lc", "combined_lc")}
        k_counts = {m: [] for m in ("exact_kmer_lc", "shard_pwm_lc", "combined_lc")}
        sample_rules = {}

        for fi, (tr_i, te_i) in enumerate(skf_f.split(np.zeros(len(all_docs)), y_fam.astype(int))):
            # Exact k-mer features (fit strictly on train fold)
            tr_by_a = defaultdict(list)
            for i in tr_i:
                tr_by_a[art_all[i]].append(all_docs[i])
            voc, _, _, _, _ = discover_signed_guitarist_autoseed(tr_by_a, top_k_vocab=180)
            X_ex_tr = np.stack([doc_ur_v3_vector(all_docs[i], voc) for i in tr_i])
            X_ex_te = np.stack([doc_ur_v3_vector(all_docs[i], voc) for i in te_i])

            # Shard-Extended PWMs discovered strictly on train fold (both positive-enriched AND negative-enriched!)
            pos_tr_s = [all_seqs[i] for i in tr_i if y_fam[i] == 1.0]
            neg_tr_s = [all_seqs[i] for i in tr_i if y_fam[i] == 0.0]
            pw_pos = discover_autoseed_pwms(pos_tr_s, neg_tr_s, k_core=4, max_pwms=10, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=4)
            pw_neg = discover_autoseed_pwms(neg_tr_s, pos_tr_s, k_core=4, max_pwms=10, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=4)
            bank_fam = pw_pos + pw_neg
            pwm_names = ([f"+PWM({''.join(m['consensus'])},W={m['width']})" for m in pw_pos] +
                         [f"-PWM({''.join(m['consensus'])},W={m['width']})" for m in pw_neg])
            pwm_feat_names = [f"{nm}_{t}" for nm in pwm_names for t in ("max", "occ")]

            X_pw_tr = np.stack([scan_seq_with_pwms(all_seqs[i], bank_fam) for i in tr_i])
            X_pw_te = np.stack([scan_seq_with_pwms(all_seqs[i], bank_fam) for i in te_i])

            style_names = [f"pc_{i}" for i in range(12)] + [
                "fast_16th", "shred_burst", "hold_frac", "rest_frac", "offbeat_sync",
                "chrom_frac", "min3_blues", "step_frac", "leap_frac", "rep_frac", "dir_rev",
                "harm_min", "dorian_6", "blues_b5", "mean_pitch", "std_pitch", "bend_rate", "poly_rate",
            ]
            ex_names = [f"{v[0]}:{v[1]}" for v in voc] + style_names

            for mode, Xtr, Xte, fnames in [
                ("exact_kmer_lc", X_ex_tr, X_ex_te, ex_names),
                ("shard_pwm_lc",  X_pw_tr, X_pw_te, pwm_feat_names),
                ("combined_lc",   np.hstack([X_ex_tr, X_pw_tr]), np.hstack([X_ex_te, X_pw_te]), ex_names + pwm_feat_names),
            ]:
                sc = StandardScaler().fit(Xtr)
                Xtr_z, Xte_z = sc.transform(Xtr), sc.transform(Xte)
                fit = layer_cake_fit_binary(
                    Xtr_z, y_fam[tr_i], max_layers=6, per_layer_k=4, joint_solve=True,
                    prune_tol=0.02, max_corr=0.80, l2_reg=0.08, n_null=32, alpha=0.05, seed=100 + fi,
                )
                aids = fit["active_ids"]
                k_counts[mode].append(len(aids))
                if aids:
                    oof[mode][te_i] = Xte_z[:, aids] @ fit["weights"] + fit["bias"]
                else:
                    oof[mode][te_i] = float(fit["bias"])
                if fi == 0:
                    sample_rules[mode] = [(fnames[j], round(float(w), 3)) for j, w in sorted(zip(aids, fit["weights"]), key=lambda kv: -abs(kv[1]))[:4]]

        g4_lc_results[fam] = {}
        line = f"  Family [{fam:7s}]:"
        for mode in ("exact_kmer_lc", "shard_pwm_lc", "combined_lc"):
            auc = float(roc_auc_score(y_fam, oof[mode]))
            mk = float(np.mean(k_counts[mode]))
            g4_lc_results[fam][mode] = dict(cv_auc=round(auc, 4), mean_k=round(mk, 2), fold0_rules=sample_rules[mode])
            line += f"  {mode}={auc:.3f}(k={mk:.1f})"
        print(line, flush=True)
        print(f"    Fold-0 Shard-PWM rules: {sample_rules['shard_pwm_lc']}", flush=True)

    # Full-corpus showcase PWMs for iconic guitarists (for Sequence Logo visualization!)
    showcase_artists = ["Gary_Moore", "BB_King", "Carlos_Santana", "Alexi_Laiho_COB", "Eddie_Van_Halen", "Bob_Marley"]
    showcase_pwms = {}
    for a in showcase_artists:
        pos_s = [d["alph_seq"] for d in raw[a]]
        neg_s = [d["alph_seq"] for b in artists if b != a for d in raw[b]]
        pws = discover_autoseed_pwms(pos_s, neg_s, k_core=4, max_pwms=3, extend_shards=True, max_flank=2, shard_min_ic_gain=0.20, min_pos_count=3)
        showcase_pwms[a] = pws

    return lonely_guitar, cv_summary, g4_lc_results, showcase_pwms, n_sharded_ext_widths


# ==============================================================================
# 5. LEAK-FREE BENCHMARK 2: MOZART VS HAYDN STRING QUARTETS (WHOLE-QUARTET SPLIT!)
# ==============================================================================
def run_classical_pwm_benchmark():
    print("\n================ [5] INDEPENDENT DOMAIN CHECK: MOZART vs HAYDN QUARTETS ================", flush=True)
    # Build (composer, work_id, alph_seq) across ALL curated pre-1931 PD quartets
    items = []
    for comp in ("Mozart", "Haydn"):
        sp, _ = load_curated_pd_corpus(comp)
        for part in ("train", "val", "test"):
            for mv in sp[part]:
                seq = ivs_to_alph(np.asarray(mv.iv, dtype=np.int32))
                if len(seq) >= 40:
                    items.append((comp.lower(), mv.work_id, seq))

    all_seqs = [x[2] for x in items]
    print(f"  Loaded {len(items)} quartet movements ({sum(len(s) for s in all_seqs):,} interval tokens)", flush=True)

    lonely_cls = test_kmer_loneliness(all_seqs, ks=(3, 4, 5, 6), n_null=8)
    for k_lbl, st in lonely_cls.items():
        print(f"  [Classical] {k_lbl}: {st['n_huddinge_peaks']:3d} peaks | Cloud Enrich={st['real_cloud_enrichment']:.2f}x (Null {st['null_cloud_enrichment']:.2f}x) | "
              f"Median Cloud Z={st['real_cloud_median_z']:+5.2f} (Null {st['null_cloud_median_z']:+5.2f}) | "
              f"Non-Lonely(Z>=2)={100*st['real_frac_non_lonely_z2']:4.1f}% (Null {100*st['null_frac_non_lonely_z2']:4.1f}%)", flush=True)

    # Group-split 5-fold CV by quartet_id (ZERO quartet leakage!)
    qids = sorted(list({(c, q) for c, q, _ in items}))
    q_comp = np.array([1 if c == "mozart" else 0 for c, _ in qids])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_all = np.array([1 if c == "mozart" else 0 for c, _, _ in items])

    oof = {k: np.zeros(len(items)) for k in ("exact_k4_only", "pwm_core_k4", "pwm_shard_ext", "pwm_shard_layer_cake")}
    lc_ks = []
    for fi, (tr_q, te_q) in enumerate(skf.split(np.zeros(len(qids)), q_comp)):
        tr_set = {qids[i] for i in tr_q}
        tr_idx = [i for i, (c, q, _) in enumerate(items) if (c, q) in tr_set]
        te_idx = [i for i, (c, q, _) in enumerate(items) if (c, q) not in tr_set]

        pos_s = [items[i][2] for i in tr_idx if y_all[i] == 1]
        neg_s = [items[i][2] for i in tr_idx if y_all[i] == 0]

        pw_c = (discover_autoseed_pwms(pos_s, neg_s, k_core=4, max_pwms=12, extend_shards=False, min_pos_count=6) +
                discover_autoseed_pwms(neg_s, pos_s, k_core=4, max_pwms=12, extend_shards=False, min_pos_count=6))
        pw_s = (discover_autoseed_pwms(pos_s, neg_s, k_core=4, max_pwms=12, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=6) +
                discover_autoseed_pwms(neg_s, pos_s, k_core=4, max_pwms=12, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=6))

        ek4_keys = list(dict.fromkeys([bytes([ALPH_LABELS.index(x) for x in m["seed"]]) for m in pw_c]))
        def _ek4(s):
            c = kmer_nd.count_patches([s], (4,))
            return np.array([math.log1p(c.get(k, 0)) / math.sqrt(max(1.0, len(s) - 3)) for k in ek4_keys])

        X_ek_tr = np.stack([_ek4(items[i][2]) for i in tr_idx])
        X_ek_te = np.stack([_ek4(items[i][2]) for i in te_idx])
        X_pc_tr = np.stack([scan_seq_with_pwms(items[i][2], pw_c) for i in tr_idx])
        X_pc_te = np.stack([scan_seq_with_pwms(items[i][2], pw_c) for i in te_idx])
        X_ps_tr = np.stack([scan_seq_with_pwms(items[i][2], pw_s) for i in tr_idx])
        X_ps_te = np.stack([scan_seq_with_pwms(items[i][2], pw_s) for i in te_idx])

        for mode, Xtr, Xte in [("exact_k4_only", X_ek_tr, X_ek_te), ("pwm_core_k4", X_pc_tr, X_pc_te), ("pwm_shard_ext", X_ps_tr, X_ps_te)]:
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=0.20, max_iter=1500, class_weight="balanced").fit(sc.transform(Xtr), y_all[tr_idx])
            oof[mode][te_idx] = clf.predict_proba(sc.transform(Xte))[:, 1]

        sc_lc = StandardScaler().fit(X_ps_tr)
        fit = layer_cake_fit_binary(
            sc_lc.transform(X_ps_tr), y_all[tr_idx].astype(float),
            max_layers=6, per_layer_k=4, joint_solve=True, prune_tol=0.02, max_corr=0.80, l2_reg=0.08, n_null=32, alpha=0.05, seed=55 + fi,
        )
        lc_ks.append(len(fit["active_ids"]))
        oof["pwm_shard_layer_cake"][te_idx] = (sc_lc.transform(X_ps_te)[:, fit["active_ids"]] @ fit["weights"] + fit["bias"]) if fit["active_ids"] else float(fit["bias"])

    cls_summary = {}
    for mode, p in oof.items():
        auc = float(roc_auc_score(y_all, p))
        cls_summary[mode] = round(auc, 4)
        print(f"  [Classical Quartet-CV] {mode:22s} ROC-AUC = {auc:.4f}" + (f" (mean k={np.mean(lc_ks):.1f})" if "layer_cake" in mode else ""), flush=True)

    # Full-corpus Mozart vs Haydn top Shard-Extended PWM
    pos_all = [s for c, _, s in items if c == "mozart"]
    neg_all = [s for c, _, s in items if c == "haydn"]
    moz_pwms = discover_autoseed_pwms(pos_all, neg_all, k_core=4, max_pwms=2, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=6)
    return lonely_cls, cls_summary, moz_pwms


# ==============================================================================
# 6. PUBLICATION-STYLE SUMMARY FIGURE (LONELINESS + BENCHMARK + MUSICAL PWM LOGOS)
# ==============================================================================
def plot_results(lonely_g, lonely_c, cv_g, g4_lc, cls_cv, showcase_pwms, moz_pwms):
    fig = plt.figure(figsize=(15.5, 9.8), facecolor="#0f172a")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)

    def _style_ax(ax, title):
        ax.set_facecolor("#1e293b")
        ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Panel A: Are musical k-mers lonely? (1-mismatch cloud Z-score vs Markov-1 null)
    ax1 = fig.add_subplot(gs[0, 0])
    ks = [3, 4, 5, 6]
    x = np.arange(len(ks))
    w = 0.20
    ax1.bar(x - 1.5*w, [lonely_g[f"k={k}"]["real_cloud_median_z"] for k in ks], w, color="#38bdf8", label="Guitarists (Real)")
    ax1.bar(x - 0.5*w, [lonely_g[f"k={k}"]["null_cloud_median_z"] for k in ks], w, color="#475569", label="Guitarists (Markov-1 Null)")
    ax1.bar(x + 0.5*w, [lonely_c[f"k={k}"]["real_cloud_median_z"] for k in ks], w, color="#f59e0b", label="Mozart/Haydn (Real)")
    ax1.bar(x + 1.5*w, [lonely_c[f"k={k}"]["null_cloud_median_z"] for k in ks], w, color="#64748b", label="Classical (Markov-1 Null)")
    ax1.axhline(2.0, color="#34d399", ls="--", lw=1.0, alpha=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels([f"k={k}" for k in ks])
    ax1.set_ylabel("Median 1-Mismatch Cloud Z-Score", color="#cbd5e1", fontsize=9)
    ax1.legend(fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    _style_ax(ax1, "A. Musical k-mers Are NOT Lonely (1-Edit Cloud Z)")

    # Panel B: 19-Guitarist & Classical Head-to-Head AUC
    ax2 = fig.add_subplot(gs[0, 1])
    labels_b = ["Exact k=4\nSeeds Only", "Autoseed\nCore PWM", "Shard-Ext\nPWM (W=4..8)", "Ur-v3 Exact\nk-mers", "Ur-v3 +\nShard-PWM"]
    vals_g = [cv_g["exact_k4_only"]["macro_auc"], cv_g["pwm_core_k4"]["macro_auc"],
              cv_g["pwm_shard_ext"]["macro_auc"], cv_g["exact_kmer_urv3"]["macro_auc"],
              cv_g["combined_kmer_plus_shard_pwm"]["macro_auc"]]
    cols_b = ["#64748b", "#38bdf8", "#0ea5e9", "#f59e0b", "#34d399"]
    bars = ax2.bar(np.arange(len(labels_b)), vals_g, color=cols_b, width=0.62)
    for b, v in zip(bars, vals_g):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.3f}", ha="center", color="#f8fafc", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0.50, 0.90)
    ax2.set_xticks(np.arange(len(labels_b))); ax2.set_xticklabels(labels_b, fontsize=7.8)
    ax2.set_ylabel("5-Fold Song-Split Macro ROC-AUC", color="#cbd5e1", fontsize=9)
    _style_ax(ax2, "B. 19-Guitarist Out-of-Sample AUC (Zero Leakage)")

    # Panel C: G4 4-Family Layer-Cake (Strict alpha=0.05) + Classical Quartet CV
    ax3 = fig.add_subplot(gs[0, 2])
    fams = ["moore", "santana", "reggae", "yngwie"]
    xf = np.arange(len(fams) + 1)
    ex_v = [g4_lc[f]["exact_kmer_lc"]["cv_auc"] for f in fams] + [cls_cv["exact_k4_only"]]
    pw_v = [g4_lc[f]["shard_pwm_lc"]["cv_auc"] for f in fams] + [cls_cv["pwm_shard_ext"]]
    cb_v = [g4_lc[f]["combined_lc"]["cv_auc"] for f in fams] + [cls_cv["pwm_shard_layer_cake"]]
    ax3.bar(xf - 0.25, ex_v, 0.24, color="#64748b", label="Exact k-mers")
    ax3.bar(xf,        pw_v, 0.24, color="#38bdf8", label="Shard-PWM")
    ax3.bar(xf + 0.25, cb_v, 0.24, color="#34d399", label="Combined / LC")
    ax3.axhline(0.50, color="#94a3b8", ls=":", lw=1.0)
    ax3.set_ylim(0.42, 0.96)
    ax3.set_xticks(xf); ax3.set_xticklabels(["Moore\nBlues", "Santana\nLatin", "Reggae\nDub", "Yngwie\nShred", "Mozart vs\nHaydn"], fontsize=8)
    ax3.set_ylabel("5-Fold CV ROC-AUC", color="#cbd5e1", fontsize=9)
    ax3.legend(fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower right")
    _style_ax(ax3, "C. Layer-Cake (α=0.05) & Classical Quartet CV")

    # Bottom Row: Real Discovered Shard-Extended Musical PWM Heatmaps / Logos (3 iconic examples!)
    picks = []
    for a in ("Gary_Moore", "Eddie_Van_Halen", "Alexi_Laiho_COB"):
        if showcase_pwms.get(a):
            picks.append((a.replace("_", " "), showcase_pwms[a][0]))
    for idx, (title_a, m) in enumerate(picks[:3]):
        ax = fig.add_subplot(gs[1, idx])
        # Weight probabilities by position IC (Information-Content-scaled PWM!)
        mat = m["probs"].T * np.array(m["col_ics"])[None, :]  # (A, W)
        im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0.0, vmax=max(1.2, float(mat.max())))
        ax.set_yticks(np.arange(A)); ax.set_yticklabels(ALPH_LABELS, fontsize=8)
        pos_lbls = []
        for p in range(m["width"]):
            if p < m["n_left_ext"]:
                pos_lbls.append(f"L-{m['n_left_ext']-p}\n({m['consensus'][p]})")
            elif p < m["n_left_ext"] + m["core_width"]:
                pos_lbls.append(f"C{p-m['n_left_ext']+1}\n({m['consensus'][p]})")
            else:
                pos_lbls.append(f"R+{p-m['n_left_ext']-m['core_width']+1}\n({m['consensus'][p]})")
        ax.set_xticks(np.arange(m["width"])); ax.set_xticklabels(pos_lbls, fontsize=7.8)
        # Mark core boundaries
        if m["n_left_ext"] > 0:
            ax.axvline(m["n_left_ext"] - 0.5, color="#38bdf8", ls="--", lw=1.4)
        if m["n_right_ext"] > 0:
            ax.axvline(m["n_left_ext"] + m["core_width"] - 0.5, color="#38bdf8", ls="--", lw=1.4)
        ax.set_ylabel("Interval Step (semitones)", color="#cbd5e1", fontsize=8.5)
        _style_ax(ax, f"D{idx+1}. {title_a} Musical PWM (W={m['width']}, IC={m['total_ic']:.1f}b, Z={m['z_seed']:.1f})")

    fig.suptitle("Autoseed Musical PWMs & Parent-Anchored Shard Extension — Testing Whether Musical k-mers Are Lonely",
                 color="#f59e0b", fontsize=13, fontweight="bold", y=0.98)
    out_png = os.path.join(OUT_DIR, "music_autoseed_pwm_shards_summary.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n  Saved figure -> {out_png}", flush=True)


def main():
    t0 = time.time()
    lonely_g, cv_g, g4_lc, showcase_pwms, ext_widths = run_guitarist_pwm_benchmark()
    lonely_c, cls_cv, moz_pwms = run_classical_pwm_benchmark()
    plot_results(lonely_g, lonely_c, cv_g, g4_lc, cls_cv, showcase_pwms, moz_pwms)

    # Serializable summary (strip numpy arrays from showcase_pwms)
    def _clean(m):
        return {k: v for k, v in m.items() if k not in ("probs", "log_odds")}

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        guitarist_kmer_loneliness=lonely_g,
        classical_kmer_loneliness=lonely_c,
        guitarist_19cls_5fold_cv=cv_g,
        g4_layer_cake_alpha005_cv=g4_lc,
        classical_mozart_haydn_quartet_cv=cls_cv,
        shard_extension_width_hist=dict(Counter(ext_widths)),
        showcase_guitarist_pwms={a: [_clean(m) for m in v] for a, v in showcase_pwms.items()},
        showcase_mozart_pwms=[_clean(m) for m in moz_pwms],
    )
    out_json = os.path.join(OUT_DIR, "music_autoseed_pwm_shards_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE in {summary['runtime_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
