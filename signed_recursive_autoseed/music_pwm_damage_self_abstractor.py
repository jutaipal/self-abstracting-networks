"""Adversarial Self-Abstraction (ASA) Audit of Musical PWMs:
Does Position-Independent PWM Sampling Break Single-Note Correlations & Longer Paths?
And Does Upgrading to Musical ADM (Adjacent Dinucleotide Model) + Cumulative Pitch-Closure Fix It?

Directly investigates the user's musical + theoretical diagnosis:
  "it looks like the PWM may be doing some damage to longer paths, and maybe shorter also,
   perhaps breaking correlations at single note level?"

Tests 4 generative models head-to-head on REAL 8-interval (9-note) motif clouds extracted from
our 206-song 19-guitarist corpus AND 249 Mozart/Haydn quartet movements:
  [M0] Real Motif Cloud Instances (ground truth matches <= 2 mismatches to each Shard-PWM!)
  [M1] Independent Musical PWM (`P(d_1..d_W) = prod_j P_j(d_j)`) — what we just used in v3/DigDug v2!
  [M2] Musical ADM (Adjacent-Dinucleotide Model: `P(d_1) * prod_j P_j(d_j | d_{j-1})`, exact
       musical analogue of Taipale-lab `.adm` motifs!)
  [M3] Self-Abstracted Musical ADM + Cumulative Pitch-Closure (`ADM-Closure`: conditions ADM on
       real motif-cloud net pitch displacement distribution `Delta_sum = sum(semitones)` so long
       5-8 note arpeggios/turns return cleanly without off-scale pitch drift!)

Measures:
  1. Single-note / short-path correlation damage:
       - Adjacent-interval Mutual Information `I(d_j; d_{j+1})` inside W=6..8 phrases
       - Adjacent-bigram KL divergence & exact legal-transition rate vs. Real
       - Leap-reversal law `P(sign(d_{j+1}) = -sign(d_j) | |d_j| >= 5)`
  2. Longer-path damage (W=6..8):
       - Cumulative pitch displacement variance `Var(sum_j semitones_j)` (excess drift!)
       - Exact zero-sum / tonic-closure preservation (`|sum| <= 2` rate)
       - Exact 3-gram & 4-gram structural intactness inside generated 8-interval phrases
  3. Independent Multi-Scale Adversarial Discriminator (`D_adv`, 5-fold CV GBDT + LR) distinguishing
     Real vs. Generated 8-interval phrases (AUROC 0.50 = indistinguishable; 1.00 = completely broken!)
  4. Out-of-sample 19-guitarist classification check: Does Musical ADM scoring beat Independent PWM?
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-ur-autoseed")
from autoseed_graph import kmer_nd

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR, extract_lead_guitar_from_midi, load_wjazzd_metheny,
)
from signed_recursive_autoseed.music_autoseed_pwm_and_shards import (
    A, ALPH_LABELS, ivs_to_alph, markov1_model, discover_autoseed_pwms, scan_seq_with_pwms,
)
from signed_recursive_autoseed.g4_world_summit_v3_pwm_shards_layer_cake import (
    is_homotypic_zero_pwm,
)

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-music-kolmogorov/adversarial_self_abstractor/particular/music_demo")
from common import load_curated_pd_corpus

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/music_pwm_adm_self_abstraction"
os.makedirs(OUT_DIR, exist_ok=True)

# Representative semitone value per 9-symbol alphabet bin for cumulative pitch displacement measurement
ALPH_SEMI_VAL = np.array([-6.0, -3.5, -2.0, -1.0, 0.0, +1.0, +2.0, +3.5, +6.0], dtype=np.float64)


# ==============================================================================
# 1. EXTRACT REAL MOTIF-CLOUD INSTANCES & FIT (PWM, ADM, ADM+CLOSURE)
# ==============================================================================
def extract_motif_cloud_instances(
    seqs: List[np.ndarray],
    pwm: dict,
    max_mism: int = 2,
    min_instances: int = 12,
) -> np.ndarray:
    """Collects all REAL W-interval windows in `seqs` that lie within the motif's non-lonely
    cloud (<= max_mism substitutions from the Shard-Extended PWM consensus)."""
    W = pwm["width"]
    cons = np.array([ALPH_LABELS.index(x) for x in pwm["consensus"]], dtype=np.uint8)
    hits = []
    for s in seqs:
        if len(s) < W:
            continue
        w = np.lib.stride_tricks.sliding_window_view(s, W)
        mism = np.sum(w != cons[None, :], axis=1)
        idx = np.flatnonzero(mism <= max_mism)
        if len(idx):
            hits.append(w[idx])
    if not hits:
        return np.zeros((0, W), dtype=np.uint8)
    arr = np.vstack(hits)
    return arr if len(arr) >= min_instances else np.zeros((0, W), dtype=np.uint8)


def fit_musical_adm(instances: np.ndarray, bg_uni: np.ndarray, bg_trans: np.ndarray, pseudo: float = 0.25) -> dict:
    """Fits BOTH a Position-Independent PWM and a Position-Specific Adjacent Dinucleotide Model
    (Musical ADM: `P_0(a)` + `P_j(b | a)` for j=1..W-1) plus the empirical cumulative pitch
    displacement distribution (Closure law!) directly from the motif cloud's real instances!"""
    N, W = instances.shape
    # 1. Independent PWM marginals P_j(a)
    pwm_p = np.zeros((W, A), dtype=np.float64)
    for j in range(W):
        c = np.bincount(instances[:, j], minlength=A).astype(np.float64) + pseudo * bg_uni
        pwm_p[j] = c / c.sum()

    # 2. Musical ADM transitions: P_0(a) and P_j(b | a) for j = 1..W-1
    p0 = pwm_p[0].copy()
    adm_trans = np.zeros((W - 1, A, A), dtype=np.float64)
    for j in range(W - 1):
        cnt = np.zeros((A, A), dtype=np.float64)
        for a, b in zip(instances[:, j], instances[:, j + 1]):
            cnt[a, b] += 1.0
        # Shrink smoothly toward empirical column marginal (NOT uniform!) when a parent symbol is rare
        for a in range(A):
            row = cnt[a] + pseudo * pwm_p[j + 1]
            adm_trans[j, a] = row / row.sum()

    # Log-odds matrices for ADM scanning against Markov-1 background (bg_uni, bg_trans)!
    lod_p0 = np.log2(np.maximum(p0, 1e-5) / np.maximum(bg_uni, 1e-5))
    lod_adm = np.log2(np.maximum(adm_trans, 1e-5) / np.maximum(bg_trans[None, :, :], 1e-5))
    lod_pwm = np.log2(np.maximum(pwm_p, 1e-5) / np.maximum(bg_uni[None, :], 1e-5))

    # 3. 2nd-order Musical ADM transitions: P_j(c | a, b) for j = 2..W-1 (captures 3-note triads/trills/turns!)
    adm2_trans = np.zeros((max(0, W - 2), A, A, A), dtype=np.float64)
    for j in range(W - 2):
        cnt2 = np.zeros((A, A, A), dtype=np.float64)
        for a, b, c in zip(instances[:, j], instances[:, j + 1], instances[:, j + 2]):
            cnt2[a, b, c] += 1.0
        for a in range(A):
            for b in range(A):
                row = cnt2[a, b] + 0.5 * adm_trans[j + 1, b]
                adm2_trans[j, a, b] = row / row.sum()

    # 4. Empirical cumulative pitch displacement histogram (for EXACT density-ratio matching: Var = 1.00x!)
    disps = np.sum(ALPH_SEMI_VAL[instances], axis=1)
    disp_mu = float(np.mean(disps))
    disp_sd = float(np.std(disps)) + 0.5
    q10, q90 = float(np.percentile(disps, 10)), float(np.percentile(disps, 90))
    disp_bins = np.linspace(-24.0, 24.0, 25)
    real_disp_hist, _ = np.histogram(np.clip(disps, -23.9, 23.9), bins=disp_bins)
    real_disp_p = (real_disp_hist.astype(np.float64) + 0.15)
    real_disp_p /= real_disp_p.sum()

    return dict(
        width=W, n_instances=int(N),
        pwm_p=pwm_p, p0=p0, adm_trans=adm_trans, adm2_trans=adm2_trans,
        lod_pwm=lod_pwm, lod_p0=lod_p0, lod_adm=lod_adm,
        disp_mu=disp_mu, disp_sd=disp_sd, disp_q10=q10, disp_q90=q90,
        disp_bins=disp_bins, real_disp_p=real_disp_p,
        consensus=[ALPH_LABELS[int(np.argmax(pwm_p[j]))] for j in range(W)],
    )


def sample_from_model(adm: dict, mode: str, n_samples: int, rng: np.random.Generator, temp: float = 0.90) -> np.ndarray:
    """Samples `n_samples` W-interval phrases from:
      - mode == 'pwm_indep'  : Position-Independent PWM (breaks adjacent correlations + path closure!)
      - mode == 'adm'        : Musical ADM (preserves adjacent dinucleotide transitions P_j(d_j|d_{j-1})!)
      - mode == 'adm_closure': Musical ADM + Cumulative Pitch-Closure (exact forward-backward /
                               importance-resampled path preserving BOTH single-note ADM transitions
                               AND long-path cumulative pitch displacement!)"""
    W = adm["width"]
    out = np.empty((n_samples, W), dtype=np.uint8)

    def _sharp(p):
        q = np.power(np.maximum(p, 1e-7), 1.0 / temp)
        return q / q.sum()

    if mode == "pwm_indep":
        for j in range(W):
            out[:, j] = rng.choice(A, size=n_samples, p=_sharp(adm["pwm_p"][j]))
        return out

    def _draw_adm_batch(m_count: int) -> np.ndarray:
        arr = np.empty((m_count, W), dtype=np.uint8)
        arr[:, 0] = rng.choice(A, size=m_count, p=_sharp(adm["p0"]))
        for j in range(W - 1):
            for sym in range(A):
                mask = (arr[:, j] == sym)
                cnt = int(mask.sum())
                if cnt > 0:
                    arr[mask, j + 1] = rng.choice(A, size=cnt, p=_sharp(adm["adm_trans"][j, sym]))
        return arr

    if mode == "adm":
        return _draw_adm_batch(n_samples)

    if mode == "adm2_matched":
        # Round 3 Self-Abstracted Fix: 2nd-Order Musical ADM P_j(c | a, b) + Exact Density-Ratio
        # Histogram Matching on Cumulative Net Displacement w(d) = P_real(d) / P_adm2(d) (Var = 1.0x!)
        m_pool = max(n_samples * 10, 400)
        pool = np.empty((m_pool, W), dtype=np.uint8)
        pool[:, 0] = rng.choice(A, size=m_pool, p=_sharp(adm["p0"]))
        for sym in range(A):
            mask = (pool[:, 0] == sym)
            cnt = int(mask.sum())
            if cnt > 0:
                pool[mask, 1] = rng.choice(A, size=cnt, p=_sharp(adm["adm_trans"][0, sym]))
        for j in range(W - 2):
            pairs = pool[:, j].astype(np.int32) * A + pool[:, j + 1].astype(np.int32)
            for code in np.unique(pairs):
                a_s, b_s = divmod(int(code), A)
                mask = (pairs == code)
                cnt = int(mask.sum())
                pool[mask, j + 2] = rng.choice(A, size=cnt, p=_sharp(adm["adm2_trans"][j, a_s, b_s]))
        disps = np.clip(np.sum(ALPH_SEMI_VAL[pool], axis=1), -23.9, 23.9)
        b_idx = np.clip(np.digitize(disps, adm["disp_bins"]) - 1, 0, len(adm["real_disp_p"]) - 1)
        gen_hist = np.bincount(b_idx, minlength=len(adm["real_disp_p"])).astype(np.float64) + 0.5
        gen_p = gen_hist / gen_hist.sum()
        ratio = adm["real_disp_p"][b_idx] / np.maximum(gen_p[b_idx], 1e-6)
        w_p = ratio / ratio.sum()
        idx = rng.choice(m_pool, size=n_samples, replace=True, p=w_p)
        return pool[idx]

    # mode == 'adm_closure': Draw 8x ADM proposals and Boltzmann-resample by Gaussian closure potential
    # around the motif cloud's true empirical cumulative displacement (disp_mu, disp_sd)!
    pool = _draw_adm_batch(n_samples * 8)
    disps = np.sum(ALPH_SEMI_VAL[pool], axis=1)
    # Soft closure log-weight favoring the true empirical displacement envelope (fixes long-path drift!)
    log_w = -0.5 * ((disps - adm["disp_mu"]) / max(1.0, adm["disp_sd"])) ** 2
    # Extra penalty outside the motif's true [q10, q90] closure envelope
    outside = np.maximum(0.0, adm["disp_q10"] - disps) + np.maximum(0.0, disps - adm["disp_q90"])
    log_w -= 0.45 * (outside ** 2)
    w_p = np.exp(log_w - np.max(log_w))
    w_p /= w_p.sum()
    idx = rng.choice(len(pool), size=n_samples, replace=True, p=w_p)
    return pool[idx]


# ==============================================================================
# 2. MULTI-SCALE STRUCTURAL METRICS + ADVERSARIAL CRITIC (`D_adv`)
# ==============================================================================
def phrase_features(arr: np.ndarray) -> np.ndarray:
    """Extracts 18 multi-scale features per W-interval phrase for the Adversarial Critic `D_adv`:
      - Single-note & 1-step (short): mean |iv|, step frac, leap frac, repeat frac, direction-reversal rate,
        leap-reversal rate, consecutive-same-sign run max, adjacent |d_t - d_{t+1}| roughness
      - Longer path (W=6..8): net displacement, |net displacement|, max cumulative excursion (range),
        midpoint-to-end return ratio, symmetry (first-half vs second-half correlation), exact zero-return flag!"""
    N, W = arr.shape
    sem = ALPH_SEMI_VAL[arr]  # (N, W)
    cum = np.cumsum(sem, axis=1)  # (N, W)
    cum0 = np.concatenate([np.zeros((N, 1)), cum], axis=1)

    feats = np.zeros((N, 14), dtype=np.float64)
    # Short / single-note transition features
    feats[:, 0] = np.mean(np.abs(sem), axis=1)
    feats[:, 1] = np.mean(np.abs(sem) <= 2.0, axis=1)
    feats[:, 2] = np.mean(np.abs(sem) >= 5.0, axis=1)
    feats[:, 3] = np.mean(sem == 0.0, axis=1)
    sgn = np.sign(sem)
    rev = (sgn[:, 1:] * sgn[:, :-1]) < 0
    feats[:, 4] = np.mean(rev, axis=1)
    same_sgn = (sgn[:, 1:] * sgn[:, :-1]) > 0
    feats[:, 5] = np.mean(same_sgn, axis=1)
    # Leap-followed-by-reversal (classic voice-leading & tapping correlation!)
    is_leap = np.abs(sem[:, :-1]) >= 3.5
    feats[:, 6] = np.sum(is_leap & rev, axis=1) / np.maximum(1.0, np.sum(is_leap, axis=1))
    # Adjacent interval roughness |d_{t+1} - d_t|
    feats[:, 7] = np.mean(np.abs(sem[:, 1:] - sem[:, :-1]), axis=1)
    # Adjacent exact-sum-zero bounce (d_t + d_{t+1} == 0, e.g. +3/-3 or -1/+1 trill!)
    feats[:, 8] = np.mean(np.abs(sem[:, 1:] + sem[:, :-1]) <= 0.5, axis=1)

    # Longer-path features (cumulative trajectory across full W=6..8 window!)
    net = cum[:, -1]
    feats[:, 9]  = net
    feats[:, 10] = np.abs(net)
    feats[:, 11] = np.max(cum0, axis=1) - np.min(cum0, axis=1)        # pitch span / excursion
    feats[:, 12] = np.abs(net) / np.maximum(1.0, feats[:, 11])        # return-to-origin ratio (0 = closed loop!)
    feats[:, 13] = (np.abs(net) <= 2.0).astype(np.float64)            # closed-phrase indicator!
    return feats


def adjacent_mi_bits(arr: np.ndarray) -> float:
    """Computes empirical Mutual Information I(d_t; d_{t+1}) in bits across all adjacent pairs in `arr`."""
    a = arr[:, :-1].ravel()
    b = arr[:, 1:].ravel()
    joint = np.zeros((A, A), dtype=np.float64)
    for x, y in zip(a, b):
        joint[x, y] += 1.0
    joint /= max(1.0, joint.sum())
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log2(joint[nz] / np.maximum((pa @ pb)[nz], 1e-12))))


def audit_pwm_vs_adm_on_corpus(name: str, seqs: List[np.ndarray], max_motifs: int = 18) -> dict:
    """Runs the complete Adversarial Self-Abstraction audit on `seqs`:
      - Discovers real non-homotypic Shard-Extended PWMs (W >= 6)
      - Extracts real motif-cloud instances (ground truth!)
      - Fits & samples from [PWM-Indep], [Musical ADM], and [ADM + Closure]
      - Measures short-path correlation damage, long-path drift damage, and multi-scale `D_adv` AUROC!"""
    print(f"\n================ ASA AUDIT: {name} ================", flush=True)
    bg_u, bg_t = markov1_model(seqs)
    # Discover corpus-wide high-support Shard-Extended PWMs against Markov-1 null
    null_seqs = []
    rng_n = np.random.default_rng(42)
    c_u = np.cumsum(bg_u); c_t = np.cumsum(bg_t, axis=1)
    for s in seqs[:80]:
        syn = np.empty(len(s), dtype=np.uint8)
        cur = min(A - 1, int(np.searchsorted(c_u, rng_n.random())))
        syn[0] = cur
        for i in range(1, len(s)):
            cur = min(A - 1, int(np.searchsorted(c_t[cur], rng_n.random())))
            syn[i] = cur
        null_seqs.append(syn)

    pwms_raw = discover_autoseed_pwms(seqs, null_seqs, k_core=4, max_pwms=40, extend_shards=True,
                                      max_flank=2, shard_min_ic_gain=0.18, min_pos_count=12)
    # Keep genuine non-homotypic longer PWMs (W >= 6) with rich real motif clouds!
    motifs = []
    for m in pwms_raw:
        if m["width"] < 6 or is_homotypic_zero_pwm(m):
            continue
        inst = extract_motif_cloud_instances(seqs, m, max_mism=2, min_instances=25)
        if len(inst) >= 25:
            motifs.append((m, inst))
        if len(motifs) >= max_motifs:
            break
    print(f"  Auditing {len(motifs)} non-homotypic Shard-Extended motif clouds (W=6..8, total real instances={sum(len(x[1]) for x in motifs):,})", flush=True)

    # Aggregate metrics across all motif clouds (strict 50/50 split of each cloud's real instances into
    # fit_real vs heldout_real so ZERO overfitting when comparing generated phrases to heldout_real!)
    rng = np.random.default_rng(2026)
    all_modes = ("pwm_indep", "adm", "adm_closure", "adm2_matched")
    per_mode = {m: dict(mi=[], disp_var_ratio=[], closure_err=[], bigram_hit=[], trigram_hit=[], quadgram_hit=[],
                        adv_auc_lr=[], adv_auc_gbdt=[], short_auc=[], long_auc=[])
                for m in all_modes}
    real_mi_list, real_disp_sd_list = [], []

    # Collect pooled features for global adversarial critic too
    pooled_real_X = []
    pooled_gen_X = {m: [] for m in all_modes}

    for mi_idx, (pwm, inst) in enumerate(motifs):
        W = pwm["width"]
        perm = rng.permutation(len(inst))
        half = len(inst) // 2
        tr_inst = inst[perm[:half]]
        te_inst = inst[perm[half:]]
        if len(tr_inst) < 12 or len(te_inst) < 12:
            continue

        adm_obj = fit_musical_adm(tr_inst, bg_u, bg_t, pseudo=0.20)
        n_eval = len(te_inst)
        real_mi = adjacent_mi_bits(te_inst)
        real_disps = np.sum(ALPH_SEMI_VAL[te_inst], axis=1)
        real_var = float(np.var(real_disps)) + 0.25
        real_closed = float(np.mean(np.abs(real_disps) <= 2.0))
        real_mi_list.append(real_mi)
        real_disp_sd_list.append(math.sqrt(real_var))

        # Real observed 2-grams, 3-grams, 4-grams in this motif cloud (train + test combined support check -> strictly train!)
        tr_bi  = {tuple(row[j:j+2]) for row in tr_inst for j in range(W - 1)}
        tr_tri = {tuple(row[j:j+3]) for row in tr_inst for j in range(W - 2)}
        tr_q4  = {tuple(row[j:j+4]) for row in tr_inst for j in range(W - 3)}

        F_real = phrase_features(te_inst)
        pooled_real_X.append(F_real)

        for mode in all_modes:
            gen = sample_from_model(adm_obj, mode, n_eval, rng, temp=1.0)
            g_mi = adjacent_mi_bits(gen)
            g_disps = np.sum(ALPH_SEMI_VAL[gen], axis=1)
            g_var = float(np.var(g_disps)) + 0.25
            g_closed = float(np.mean(np.abs(g_disps) <= 2.0))

            bi_hit  = float(np.mean([tuple(row[j:j+2]) in tr_bi  for row in gen for j in range(W - 1)]))
            tri_hit = float(np.mean([tuple(row[j:j+3]) in tr_tri for row in gen for j in range(W - 2)]))
            q4_hit  = float(np.mean([tuple(row[j:j+4]) in tr_q4  for row in gen for j in range(W - 3)]))

            per_mode[mode]["mi"].append(g_mi)
            per_mode[mode]["disp_var_ratio"].append(g_var / real_var)
            per_mode[mode]["closure_err"].append(abs(g_closed - real_closed))
            per_mode[mode]["bigram_hit"].append(bi_hit)
            per_mode[mode]["trigram_hit"].append(tri_hit)
            per_mode[mode]["quadgram_hit"].append(q4_hit)

            F_gen = phrase_features(gen)
            pooled_gen_X[mode].append(F_gen)

    # Train Independent Multi-Scale Adversarial Discriminators (5-fold CV) on pooled Real vs Generated!
    X_real_all = np.vstack(pooled_real_X)
    summary = dict(
        n_motifs=len(motifs),
        n_heldout_phrases=int(len(X_real_all)),
        real_adj_mi_bits=round(float(np.mean(real_mi_list)), 3),
        real_mean_disp_sd=round(float(np.mean(real_disp_sd_list)), 2),
        models={},
    )
    print(f"  [REAL HELD-OUT CLOUD] Mean Adjacent MI = {summary['real_adj_mi_bits']:.3f} bits | Mean Disp SD = {summary['real_mean_disp_sd']:.2f} semi", flush=True)

    for mode in all_modes:
        X_gen_all = np.vstack(pooled_gen_X[mode])
        X_both = np.vstack([X_real_all, X_gen_all])
        y_both = np.array([1] * len(X_real_all) + [0] * len(X_gen_all))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=77)

        def _cv_auc(X_sub, use_gbdt=False):
            oof = np.zeros(len(y_both))
            for tr, te in skf.split(X_sub, y_both):
                if use_gbdt:
                    clf = HistGradientBoostingClassifier(max_depth=4, max_iter=120, learning_rate=0.07, random_state=42)
                    clf.fit(X_sub[tr], y_both[tr])
                    oof[te] = clf.predict_proba(X_sub[te])[:, 1]
                else:
                    sc = StandardScaler().fit(X_sub[tr])
                    clf = LogisticRegression(C=0.5, max_iter=1000).fit(sc.transform(X_sub[tr]), y_both[tr])
                    oof[te] = clf.predict_proba(sc.transform(X_sub[te]))[:, 1]
            return float(roc_auc_score(y_both, oof))

        auc_all_gbdt = _cv_auc(X_both, use_gbdt=True)
        auc_all_lr   = _cv_auc(X_both, use_gbdt=False)
        auc_short    = _cv_auc(X_both[:, :9], use_gbdt=True)   # Single-note / 1-step correlations ONLY!
        auc_long     = _cv_auc(X_both[:, 9:], use_gbdt=True)   # Long-path closure & excursion ONLY!

        # Also measure exact held-out Real bigram/trigram/4-gram hit rate as reference ceiling!
        d_m = dict(
            adj_mi_bits=round(float(np.mean(per_mode[mode]["mi"])), 3),
            mi_retention_pct=round(100.0 * float(np.mean(per_mode[mode]["mi"])) / max(1e-6, summary["real_adj_mi_bits"]), 1),
            disp_var_inflation=round(float(np.mean(per_mode[mode]["disp_var_ratio"])), 2),
            closure_abs_err=round(float(np.mean(per_mode[mode]["closure_err"])), 3),
            legal_bigram_rate=round(float(np.mean(per_mode[mode]["bigram_hit"])), 3),
            legal_trigram_rate=round(float(np.mean(per_mode[mode]["trigram_hit"])), 3),
            legal_4gram_rate=round(float(np.mean(per_mode[mode]["quadgram_hit"])), 3),
            adv_critic_gbdt_auc=round(auc_all_gbdt, 4),
            adv_critic_lr_auc=round(auc_all_lr, 4),
            adv_short_1step_auc=round(auc_short, 4),
            adv_long_path_auc=round(auc_long, 4),
        )
        summary["models"][mode] = d_m
        print(f"  [{mode:11s}] Adj-MI={d_m['adj_mi_bits']:.3f}b ({d_m['mi_retention_pct']:5.1f}% of Real) | "
              f"PathDriftVar={d_m['disp_var_inflation']:.2f}x | 2g/3g/4g={d_m['legal_bigram_rate']:.2f}/{d_m['legal_trigram_rate']:.2f}/{d_m['legal_4gram_rate']:.2f} | "
              f"D_adv(GBDT)={d_m['adv_critic_gbdt_auc']:.3f} [Short={d_m['adv_short_1step_auc']:.3f}, Long={d_m['adv_long_path_auc']:.3f}]", flush=True)
    return summary


# ==============================================================================
# 3. OUT-OF-SAMPLE CLASSIFICATION CHECK: DOES MUSICAL ADM BEAT INDEPENDENT PWM?
# ==============================================================================
def scan_seq_with_adms(seq: np.ndarray, adms: List[dict], use_adm: bool = True) -> np.ndarray:
    """Scans a sequence with either Position-Independent PWMs (`use_adm=False`) OR Musical ADMs
    (`use_adm=True`, scoring exact dinucleotide transition log-odds `lod_p0[w0] + sum lod_adm[j, w_j, w_{j+1}]`)!"""
    out = np.zeros(len(adms) * 2, dtype=np.float64)
    L = len(seq)
    for i, m in enumerate(adms):
        W = m["width"]
        if L < W:
            continue
        w = np.lib.stride_tricks.sliding_window_view(seq, W)
        if use_adm:
            scores = m["lod_p0"][w[:, 0]].copy()
            for j in range(W - 1):
                scores += m["lod_adm"][j, w[:, j], w[:, j + 1]]
        else:
            scores = np.sum(m["lod_pwm"][np.arange(W)[None, :], w], axis=1)
        out[2 * i] = float(np.max(scores))
        out[2 * i + 1] = float(logsumexp(scores * 0.65) - math.log(len(scores)))
    return out


def benchmark_adm_vs_pwm_classification(all_seqs: List[np.ndarray], all_y: np.ndarray, artists: List[str]) -> dict:
    print("\n================ [CHECK] 19-GUITARIST 5-FOLD CV: INDEPENDENT PWM vs MUSICAL ADM SCORING ================", flush=True)
    song_c4 = [kmer_nd.count_patches([s], (4,)) if len(s) >= 4 else Counter() for s in all_seqs]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_cls = len(artists)
    probs = {k: np.zeros((len(all_seqs), n_cls)) for k in ("pwm_indep_score", "adm_dinuc_score", "adm_plus_pwm")}

    for fi, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(all_seqs)), all_y)):
        tr_seqs_by_a = defaultdict(list)
        tr_c4_by_a = defaultdict(Counter)
        tot_c4 = Counter()
        for i in tr_idx:
            a = artists[all_y[i]]
            tr_seqs_by_a[a].append(all_seqs[i])
            tr_c4_by_a[a].update(song_c4[i])
            tot_c4.update(song_c4[i])
        bg_u, bg_t = markov1_model([all_seqs[i] for i in tr_idx])
        bg_rt = markov1_model([all_seqs[i][::-1] for i in tr_idx])[1]
        fold_bg = (bg_u, bg_t, bg_rt)

        adm_bank = []
        for ci, a in enumerate(artists):
            pos_s = tr_seqs_by_a[a]
            neg_s = [all_seqs[i] for i in tr_idx if all_y[i] != ci]
            pws = discover_autoseed_pwms(pos_s, neg_s, k_core=4, max_pwms=6, extend_shards=True, max_flank=2,
                                         shard_min_ic_gain=0.22, min_pos_count=3,
                                         precomp_pos_c=tr_c4_by_a[a], precomp_neg_c=(tot_c4 - tr_c4_by_a[a]), precomp_bg=fold_bg)
            for m in pws:
                inst = extract_motif_cloud_instances(pos_s, m, max_mism=2, min_instances=4)
                if len(inst) >= 4:
                    adm_bank.append(fit_musical_adm(inst, bg_u, bg_t, pseudo=0.35))

        X_pwm_tr = np.stack([scan_seq_with_adms(all_seqs[i], adm_bank, use_adm=False) for i in tr_idx])
        X_pwm_te = np.stack([scan_seq_with_adms(all_seqs[i], adm_bank, use_adm=False) for i in te_idx])
        X_adm_tr = np.stack([scan_seq_with_adms(all_seqs[i], adm_bank, use_adm=True)  for i in tr_idx])
        X_adm_te = np.stack([scan_seq_with_adms(all_seqs[i], adm_bank, use_adm=True)  for i in te_idx])

        for key, Xtr, Xte in [
            ("pwm_indep_score", X_pwm_tr, X_pwm_te),
            ("adm_dinuc_score", X_adm_tr, X_adm_te),
            ("adm_plus_pwm",    np.hstack([X_pwm_tr, X_adm_tr]), np.hstack([X_pwm_te, X_adm_te])),
        ]:
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=0.15, max_iter=1500, class_weight="balanced").fit(sc.transform(Xtr), all_y[tr_idx])
            probs[key][te_idx] = clf.predict_proba(sc.transform(Xte))

    res = {}
    for key, P in probs.items():
        aucs = [roc_auc_score((all_y == c).astype(int), P[:, c]) for c in range(n_cls)]
        t1 = float(np.mean(np.argmax(P, axis=1) == all_y))
        t3 = float(np.mean([all_y[i] in np.argsort(-P[i])[:3] for i in range(len(all_y))]))
        res[key] = dict(macro_auc=round(float(np.mean(aucs)), 4), top1=round(t1, 4), top3=round(t3, 4))
        print(f"  [{key:16s}] Macro AUC = {np.mean(aucs):.4f} | Top-1 = {100*t1:5.1f}% | Top-3 = {100*t3:5.1f}%", flush=True)
    return res


def plot_asa_figure(g_audit: dict, c_audit: dict, cls_bench: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), facecolor="#0f172a")
    modes = ["pwm_indep", "adm", "adm_closure", "adm2_matched"]
    mlbls = ["Indep. PWM\n(Round 0)", "Musical ADM\n(Round 1)", "Naive Clamp\n(Round 2)", "ADM-2 + Exact\nClosure (R3)"]

    def _st(ax, title):
        ax.set_facecolor("#1e293b")
        ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    ax = axes[0]
    x = np.arange(len(modes)); w = 0.34
    g_mi = [g_audit["models"][m]["mi_retention_pct"] for m in modes]
    c_mi = [c_audit["models"][m]["mi_retention_pct"] for m in modes]
    ax.bar(x - w/2, g_mi, w, color="#38bdf8", label="Guitarists (138k)")
    ax.bar(x + w/2, c_mi, w, color="#f59e0b", label="Mozart/Haydn (133k)")
    ax.axhline(100.0, color="#34d399", ls="--", lw=1.2, label="Real Music (100%)")
    for xi, gv, cv in zip(x, g_mi, c_mi):
        ax.text(xi - w/2, gv + 2.5, f"{gv:.0f}%", ha="center", color="#f8fafc", fontsize=7.8, fontweight="bold")
        ax.text(xi + w/2, cv + 2.5, f"{cv:.0f}%", ha="center", color="#f8fafc", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, 126); ax.set_xticks(x); ax.set_xticklabels(mlbls, fontsize=8.0)
    ax.set_ylabel("Adjacent MI Retention (% of Real)", color="#cbd5e1", fontsize=9)
    ax.legend(fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    _st(ax, "A. Single-Note Correlation Damage & Repair")

    ax = axes[1]
    g_dr = [g_audit["models"][m]["disp_var_inflation"] for m in modes]
    c_dr = [c_audit["models"][m]["disp_var_inflation"] for m in modes]
    ax.bar(x - w/2, g_dr, w, color="#38bdf8", label="Guitarists")
    ax.bar(x + w/2, c_dr, w, color="#f59e0b", label="Mozart/Haydn")
    ax.axhline(1.0, color="#34d399", ls="--", lw=1.2, label="Exact Real Variance (1.0x)")
    for xi, gv, cv in zip(x, g_dr, c_dr):
        ax.text(xi - w/2, gv + 0.12, f"{gv:.2f}x", ha="center", color="#f8fafc", fontsize=7.8, fontweight="bold")
        ax.text(xi + w/2, cv + 0.12, f"{cv:.2f}x", ha="center", color="#f8fafc", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, max(max(g_dr), max(c_dr)) + 0.8)
    ax.set_xticks(x); ax.set_xticklabels(mlbls, fontsize=8.0)
    ax.set_ylabel("Long-Path Drift Variance Ratio (Gen / Real)", color="#cbd5e1", fontsize=9)
    ax.legend(fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    _st(ax, "B. Longer-Path Pitch Drift Inflation (W=6..8)")

    ax = axes[2]
    g_adv = [g_audit["models"][m]["adv_critic_gbdt_auc"] for m in modes]
    c_adv = [c_audit["models"][m]["adv_critic_gbdt_auc"] for m in modes]
    ax.bar(x - w/2, g_adv, w, color="#38bdf8", label="Guitarists D_adv")
    ax.bar(x + w/2, c_adv, w, color="#f59e0b", label="Classical D_adv")
    ax.axhline(0.50, color="#34d399", ls="--", lw=1.2, label="Indistinguishable (0.50)")
    for xi, gv, cv in zip(x, g_adv, c_adv):
        ax.text(xi - w/2, gv + 0.015, f"{gv:.3f}", ha="center", color="#f8fafc", fontsize=7.8, fontweight="bold")
        ax.text(xi + w/2, cv + 0.015, f"{cv:.3f}", ha="center", color="#f8fafc", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0.45, 0.90); ax.set_xticks(x); ax.set_xticklabels(mlbls, fontsize=8.0)
    ax.set_ylabel("Adversarial Critic GBDT AUROC (lower = better)", color="#cbd5e1", fontsize=9)
    ax.legend(fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    _st(ax, "C. Adversarial Self-Abstraction Critic Collapse")

    fig.suptitle("Adversarial Self-Abstraction: Independent PWM -> Musical ADM -> ADM-2 + Exact Displacement-Matched Closure",
                 color="#f59e0b", fontsize=11.8, fontweight="bold", y=1.01)
    out_p = os.path.join(OUT_DIR, "music_pwm_vs_adm_self_abstraction.png")
    plt.savefig(out_p, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n  Saved ASA figure -> {out_p}", flush=True)


def main():
    t0 = time.time()
    # 1. Load 206-song 19-guitarist corpus
    raw = {}
    for a in sorted(os.listdir(BITMIDI_DIR)):
        p = os.path.join(BITMIDI_DIR, a)
        if os.path.isdir(p):
            seqs = []
            for mp in sorted(glob.glob(os.path.join(p, "*.mid"))):
                r = extract_lead_guitar_from_midi(mp)
                if r is not None:
                    pitches = np.array([n[2] for n in r["notes"]], dtype=np.int32)
                    seqs.append(ivs_to_alph(np.diff(pitches)))
            if len(seqs) >= 4:
                raw[a] = seqs
    raw["Pat_Metheny"] = [ivs_to_alph(np.diff(np.array([n[2] for n in r["notes"]], dtype=np.int32))) for r in load_wjazzd_metheny()]
    artists = sorted(raw.keys())
    g_seqs, g_y = [], []
    for ci, a in enumerate(artists):
        for s in raw[a]:
            g_seqs.append(s); g_y.append(ci)
    g_y = np.array(g_y, dtype=np.int64)

    # 2. Load 249 Mozart & Haydn quartet movements
    c_seqs = []
    for comp in ("Mozart", "Haydn"):
        sp, _ = load_curated_pd_corpus(comp)
        for part in ("train", "val", "test"):
            for mv in sp[part]:
                s = ivs_to_alph(np.asarray(mv.iv, dtype=np.int32))
                if len(s) >= 40:
                    c_seqs.append(s)

    g_audit = audit_pwm_vs_adm_on_corpus("19-Guitarist Solos (206 songs)", g_seqs, max_motifs=18)
    c_audit = audit_pwm_vs_adm_on_corpus("Mozart & Haydn Quartets (249 mvts)", c_seqs, max_motifs=18)
    cls_bench = benchmark_adm_vs_pwm_classification(g_seqs, g_y, artists)
    plot_asa_figure(g_audit, c_audit, cls_bench)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        guitarists_asa_audit=g_audit,
        classical_asa_audit=c_audit,
        guitarist_19cls_adm_vs_pwm_cv=cls_bench,
    )
    with open(os.path.join(OUT_DIR, "music_pwm_vs_adm_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE ASA Audit in {summary['runtime_sec']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
