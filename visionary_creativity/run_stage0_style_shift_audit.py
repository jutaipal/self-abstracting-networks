"""Empirical Autoseed Style-Shift Decomposition:
"Did new styles introduce new features, re-weigh existing features, combine old features
in unexpected ways, or rebalance features vs. 'what remains' (residuals & forbidden holes)?"

Runs across 3 independent modalities using real `autoseed_graph.kmer_nd` local-maximum discovery,
exact signed Poisson-deviance scoring against structural nulls (per `signed-recursive-autoseed` &
`lean4_autoseed`), and Zero-NN RI-MWS scattering hypersphere `S^27` (exact space of Anti-Cat Print 23):

  Modality 1 (Music — 250-Year Classical Canon, midi_canon, N=299 works):
    M1: Baroque (Vivaldi + Bach, 1678-1750)       -> Classical (Mozart, 1756-1791)
    M2: Classical (Mozart, 1756-1791)             -> Romantic (Beethoven + Chopin + Wagner, 1770-1883)
    M3: Classical/Romantic (Mozart + Brahms)      -> Impressionist/Nordic (Debussy + Sibelius, 1862-1957)

  Modality 2 (Literature — 115-Year Prose Evolution, data/authors, zero character names):
    L1: Regency Classicism (Austen, 1811-1815)    -> Victorian Gothic/Romantic (Brontes, 1847-1853)
    L2: 19th-C Canon (Austen + Brontes)           -> Modernist Iceberg Minimalism (Hemingway, 1925-1926)

  Modality 3 (Visual Manifold — S^27 RI-MWS Hypersphere, exact Anti-Cat space):
    V1: High Renaissance Sfumato (Mona Lisa 1503) -> Dutch Baroque Chiaroscuro (Pearl Earring 1665) vs LFW Humans
    V2: Cats (Anti-Cat reference domain)          -> Humans & Flowers (Peak vs Forbidden-Hole vs Residual mass)
"""
import glob
import io
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from autoseed_graph import kmer_nd

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/visionary-creativity/results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 0. DOMAIN-INDEPENDENT SIGNED AUTOSEED 4-AXIS STYLE-SHIFT DECOMPOSER
# ==============================================================================
def signed_poisson_z(obs: np.ndarray, exp: np.ndarray) -> np.ndarray:
    """Exact signed Poisson deviance z-score (finite at obs == 0, per lean4_autoseed)."""
    obs = np.asarray(obs, dtype=np.float64)
    exp = np.maximum(np.asarray(exp, dtype=np.float64), 1e-9)
    ratio = np.where(obs > 0, obs / exp, 1.0)
    dev = 2.0 * np.maximum(0.0, np.where(obs > 0, obs * np.log(ratio) - (obs - exp), exp))
    return np.sign(obs - exp) * np.sqrt(dev)


def markov1_expected_k3(seqs, V: int) -> np.ndarray:
    """Exact 1st-order Markov structural null expectation for all V^3 3-mers."""
    c1 = np.zeros(V, dtype=np.float64)
    c2 = np.zeros((V, V), dtype=np.float64)
    total_tri = 0
    for s in seqs:
        if len(s) < 3:
            continue
        total_tri += len(s) - 2
        np.add.at(c1, s, 1.0)
        np.add.at(c2, (s[:-1], s[1:]), 1.0)
    # P(a, b, c) = P(a, b) * P(c | b)
    p_ab = (c2 + 1e-6) / (c2.sum() + 1e-6 * V * V)
    row_sum = c2.sum(axis=1, keepdims=True)
    p_c_given_b = (c2 + 1e-6) / (row_sum + 1e-6 * V)
    exp = total_tri * p_ab[:, :, None] * p_c_given_b[None, :, :]
    return exp


def count_k3_tensor(seqs, V: int) -> np.ndarray:
    """Count all V^3 3-mers using autoseed_graph.kmer_nd.count_patches."""
    valid = [np.asarray(s, dtype=np.uint8) for s in seqs if len(s) >= 3]
    if not valid:
        return np.zeros((V, V, V), dtype=np.int64)
    counts = kmer_nd.count_patches(valid, shape=(3,))
    tensor = np.zeros((V, V, V), dtype=np.int64)
    for k, c in counts.items():
        tensor[int(k[0]), int(k[1]), int(k[2])] = int(c)
    return tensor


def discover_signed_autoseed_k3(seqs, V: int, z_pos: float = 2.5, z_neg: float = -2.5, lam_min: float = 5.0):
    """Run real `autoseed_graph.kmer_nd.local_maxima` on both positive excess (peaks)
    and negative deficit with support floor lam >= lam_min (forbidden holes)."""
    obs = count_k3_tensor(seqs, V)
    exp = markov1_expected_k3(seqs, V)
    z = signed_poisson_z(obs, exp)

    # Pass ALL V^3 patches into kmer_nd.local_maxima so every patch is compared against
    # its complete Huddinge-1 neighbourhood (substitution + 1-step shift)!
    pos_scores_all = {}
    neg_scores_all = {}
    pos_sig = set()
    neg_sig = set()
    for a in range(V):
        for b in range(V):
            for c in range(V):
                bk = bytes((a, b, c))
                zi = float(z[a, b, c])
                pos_scores_all[bk] = zi if obs[a, b, c] >= 5 else -1e9
                neg_scores_all[bk] = (-zi) if exp[a, b, c] >= lam_min else -1e9
                if zi >= z_pos and obs[a, b, c] >= 5:
                    pos_sig.add((a, b, c))
                if zi <= z_neg and exp[a, b, c] >= lam_min:
                    neg_sig.add((a, b, c))

    pos_peaks = {(int(p[0]), int(p[1]), int(p[2])) for p, _ in kmer_nd.local_maxima(pos_scores_all, shape=(3,), min_score=z_pos)}
    neg_holes = {(int(p[0]), int(p[1]), int(p[2])) for p, _ in kmer_nd.local_maxima(neg_scores_all, shape=(3,), min_score=-z_neg)}
    return dict(obs=obs, exp=exp, z=z, pos_peaks=pos_peaks, neg_holes=neg_holes,
                pos_sig=pos_sig, neg_sig=neg_sig)


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64) + 1e-12
    q = np.asarray(q, dtype=np.float64) + 1e-12
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def doc_k3_profile(seqs, V: int, keys: list) -> np.ndarray:
    """Per-document frequency vector over a specific list of 3-mer keys."""
    key_to_idx = {k: i for i, k in enumerate(keys)}
    M = len(keys)
    X = np.zeros((len(seqs), max(M, 1)), dtype=np.float64)
    if M == 0:
        return X
    for di, s in enumerate(seqs):
        n = max(len(s) - 2, 1)
        for t in range(len(s) - 2):
            idx = key_to_idx.get((int(s[t]), int(s[t + 1]), int(s[t + 2])))
            if idx is not None:
                X[di, idx] += 1.0
        X[di] /= n
    return X


def doc_residual_profile(seqs, V: int, banned_k3: set) -> np.ndarray:
    """Anti-Style stripped profile: masks every token covered by ANY significant peak/hole
    and extracts diffuse non-optima unigram + bigram + transition entropy from WHAT REMAINS."""
    rows = []
    for s in seqs:
        L = len(s)
        keep = np.ones(L, dtype=bool)
        for t in range(L - 2):
            if (int(s[t]), int(s[t + 1]), int(s[t + 2])) in banned_k3:
                keep[t:t + 3] = False
        rem = s[keep]
        # Diffuse residual features: unigram probs + non-banned bigrams + entropy + retained fraction
        u = np.bincount(rem, minlength=V).astype(np.float64)
        u = u / max(u.sum(), 1.0)
        bg = np.zeros((V, V), dtype=np.float64)
        for t in range(L - 1):
            if keep[t] and keep[t + 1]:
                bg[int(s[t]), int(s[t + 1])] += 1.0
        bg_flat = bg.ravel() / max(bg.sum(), 1.0)
        ent = float(-np.sum(u[u > 0] * np.log2(u[u > 0])))
        rows.append(np.concatenate([u, bg_flat, [ent, float(keep.mean())]]))
    return np.asarray(rows, dtype=np.float64)


def eval_binary_auc(X_tr, y_tr, X_te, y_te, seed=42) -> dict:
    sc = StandardScaler().fit(X_tr)
    lr = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(sc.transform(X_tr), y_tr)
    p_lr = lr.predict_proba(sc.transform(X_te))[:, 1]
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=seed).fit(X_tr, y_tr)
    p_rf = rf.predict_proba(X_te)[:, 1]
    return dict(
        lr_auc=round(float(roc_auc_score(y_te, p_lr)), 4),
        rf_auc=round(float(roc_auc_score(y_te, p_rf)), 4),
        ens_auc=round(float(roc_auc_score(y_te, 0.5 * (p_lr + p_rf))), 4),
    )


def analyze_sequence_style_shift(name: str, old_seqs: list, new_seqs: list, V: int, vocab_names: list, seed: int = 42) -> dict:
    """Full 4-Axis Autoseed Style-Shift Decomposition with strict 50/50 document-level
    Discovery vs. Held-Out Evaluation split."""
    rng = np.random.default_rng(seed)
    idx_o = rng.permutation(len(old_seqs))
    idx_n = rng.permutation(len(new_seqs))
    o_disc = [old_seqs[i] for i in idx_o[:len(old_seqs) // 2]]
    o_eval = [old_seqs[i] for i in idx_o[len(old_seqs) // 2:]]
    n_disc = [new_seqs[i] for i in idx_n[:len(new_seqs) // 2]]
    n_eval = [new_seqs[i] for i in idx_n[len(new_seqs) // 2:]]

    res_o = discover_signed_autoseed_k3(o_disc, V)
    res_n = discover_signed_autoseed_k3(n_disc, V)

    def fmt_k(k):
        return "->".join(vocab_names[x] for x in k)

    # --- AXIS 1: FEATURE BIRTH & TABOO INVERSION ---
    old_peaks = res_o["pos_peaks"]
    new_peaks = res_n["pos_peaks"]
    old_holes = res_o["neg_holes"]
    new_holes = res_n["neg_holes"]

    # Genuinely new peaks: positive local maxima in New that were NOT significant positive in Old (z_old < 2.0)
    born_peaks = sorted([k for k in new_peaks if res_o["z"][k] < 2.0], key=lambda k: -res_n["z"][k])
    # Retained peaks: positive local maxima in New that were already positive in Old
    retained_peaks = sorted([k for k in new_peaks if res_o["z"][k] >= 2.0], key=lambda k: -res_n["z"][k])
    # Taboo Inversions (Hole -> Peak): depleted in Old (z_old <= -2.0, exp >= 5) AND enriched in New (z_new >= +2.0)
    taboo_inversions = []
    peak_extinctions = []
    for a in range(V):
        for b in range(V):
            for c in range(V):
                k = (a, b, c)
                if res_o["z"][k] <= -2.0 and res_o["exp"][k] >= 5.0 and res_n["z"][k] >= 2.0 and res_n["obs"][k] >= 5:
                    taboo_inversions.append((k, float(res_o["z"][k]), float(res_n["z"][k])))
                if res_o["z"][k] >= 2.0 and res_o["obs"][k] >= 5 and res_n["z"][k] <= -2.0 and res_n["exp"][k] >= 5.0:
                    peak_extinctions.append((k, float(res_o["z"][k]), float(res_n["z"][k])))
    taboo_inversions.sort(key=lambda x: -(x[2] - x[1]))
    peak_extinctions.sort(key=lambda x: -(x[1] - x[2]))

    # --- AXIS 2: FEATURE RE-WEIGHTING (SAME OLD VOCABULARY, NEW WEIGHTS) ---
    old_peak_list = sorted(old_peaks)
    p_o_on_old = np.array([res_o["obs"][k] for k in old_peak_list], dtype=np.float64) / max(res_o["obs"].sum(), 1.0)
    p_n_on_old = np.array([res_n["obs"][k] for k in old_peak_list], dtype=np.float64) / max(res_n["obs"].sum(), 1.0)
    reweight_js = js_divergence(p_o_on_old, p_n_on_old) if len(old_peak_list) >= 2 else 0.0
    reweight_rho = float(spearmanr(p_o_on_old, p_n_on_old).statistic) if len(old_peak_list) >= 3 else 0.0
    if math.isnan(reweight_rho):
        reweight_rho = 0.0

    # Held-out classification comparison: Old-Peaks Reweight Only vs Born-Peaks Only vs Both vs Residual-Only!
    y_tr = np.array([0] * len(o_disc) + [1] * len(n_disc))
    y_te = np.array([0] * len(o_eval) + [1] * len(n_eval))
    all_tr = o_disc + n_disc
    all_te = o_eval + n_eval

    auc_old_reweight = eval_binary_auc(
        doc_k3_profile(all_tr, V, old_peak_list), y_tr,
        doc_k3_profile(all_te, V, old_peak_list), y_te, seed=seed
    ) if len(old_peak_list) > 0 else dict(lr_auc=0.5, rf_auc=0.5, ens_auc=0.5)

    auc_born_only = eval_binary_auc(
        doc_k3_profile(all_tr, V, born_peaks), y_tr,
        doc_k3_profile(all_te, V, born_peaks), y_te, seed=seed
    ) if len(born_peaks) > 0 else dict(lr_auc=0.5, rf_auc=0.5, ens_auc=0.5)

    union_peaks = sorted(old_peaks | new_peaks)
    auc_all_peaks = eval_binary_auc(
        doc_k3_profile(all_tr, V, union_peaks), y_tr,
        doc_k3_profile(all_te, V, union_peaks), y_te, seed=seed
    ) if len(union_peaks) > 0 else dict(lr_auc=0.5, rf_auc=0.5, ens_auc=0.5)

    # --- AXIS 3: UNEXPECTED COMBINATORIAL SYNTHESIS (BROKEN PMI TABOOS AT LAG 1..3) ---
    def pmi_matrix(seqs):
        u = np.zeros(V, dtype=np.float64)
        c = np.zeros((V, V), dtype=np.float64)
        for s in seqs:
            np.add.at(u, s, 1.0)
            for lag in (1, 2, 3):
                if len(s) > lag:
                    np.add.at(c, (s[:-lag], s[lag:]), 1.0)
        pu = (u + 1.0) / (u.sum() + V)
        pc = (c + 0.5) / (c.sum() + 0.5 * V * V)
        pmi = np.log2(pc / (pu[:, None] * pu[None, :] + 1e-12))
        return pmi, c, u

    pmi_o, c_o_pair, u_o = pmi_matrix(o_disc)
    pmi_n, c_n_pair, u_n = pmi_matrix(n_disc)
    # Familiar primitives: present >= 0.5% in BOTH Old and New
    fam_mask = (u_o / max(u_o.sum(), 1) >= 0.005) & (u_n / max(u_n.sum(), 1) >= 0.005)
    unexpected_combos = []
    for a in range(V):
        if not fam_mask[a]:
            continue
        for b in range(V):
            if not fam_mask[b]:
                continue
            if pmi_o[a, b] <= -0.25 and pmi_n[a, b] >= 0.25 and c_n_pair[a, b] >= 20:
                unexpected_combos.append(((a, b), float(pmi_o[a, b]), float(pmi_n[a, b])))
    unexpected_combos.sort(key=lambda x: -(x[2] - x[1]))
    # Purely combinatorial shift: fraction of familiar pairs with |Delta PMI| >= 0.5
    fam_pairs = [(a, b) for a in range(V) for b in range(V) if fam_mask[a] and fam_mask[b]]
    combo_rewired_frac = float(np.mean([abs(pmi_n[a, b] - pmi_o[a, b]) >= 0.5 for a, b in fam_pairs])) if fam_pairs else 0.0

    # --- AXIS 4: FEATURE-VS-"WHAT REMAINS" BALANCE (PEAK MASS vs HOLE MASS vs RESIDUAL MASS) ---
    # Measure strictly on HELD-OUT evaluation works to prevent overfitting!
    def mass_partition(seqs):
        tot = 0
        m_old_pk = 0
        m_new_born = 0
        m_old_hole = 0
        m_own_pk = 0
        m_rem = 0
        born_set = set(born_peaks)
        old_hole_sig = res_o["neg_sig"]
        all_sig_peaks = old_peaks | new_peaks
        for s in seqs:
            for t in range(len(s) - 2):
                k = (int(s[t]), int(s[t + 1]), int(s[t + 2]))
                tot += 1
                in_op = k in old_peaks
                in_nb = k in born_set
                in_oh = k in old_hole_sig
                if in_op:
                    m_old_pk += 1
                if in_nb:
                    m_new_born += 1
                if in_oh:
                    m_old_hole += 1
                if not (in_op or in_nb or in_oh):
                    m_rem += 1
        tot = max(tot, 1)
        return dict(
            old_peak_mass=round(m_old_pk / tot, 4),
            born_peak_mass=round(m_new_born / tot, 4),
            old_hole_mass=round(m_old_hole / tot, 4),
            residual_mass=round(m_rem / tot, 4),
        )

    part_old = mass_partition(o_eval)
    part_new = mass_partition(n_eval)

    # Own-peak concentration: fraction of tokens covered by a style's OWN positive peaks (vs "what remains")
    def own_peak_frac(seqs, peaks):
        tot, hit = 0, 0
        for s in seqs:
            for t in range(len(s) - 2):
                tot += 1
                if (int(s[t]), int(s[t + 1]), int(s[t + 2])) in peaks:
                    hit += 1
        return round(hit / max(tot, 1), 4)

    own_pk_old = own_peak_frac(o_eval, old_peaks)
    own_pk_new = own_peak_frac(n_eval, new_peaks)
    # Anti-Style Stripped Residual AUROC: strip ALL significant peaks & holes of BOTH Old & New!
    banned_all = res_o["pos_sig"] | res_o["neg_sig"] | res_n["pos_sig"] | res_n["neg_sig"]
    auc_residual = eval_binary_auc(
        doc_residual_profile(all_tr, V, banned_all), y_tr,
        doc_residual_profile(all_te, V, banned_all), y_te, seed=seed
    )

    return dict(
        case=name,
        n_old=len(old_seqs),
        n_new=len(new_seqs),
        axis1_feature_birth=dict(
            n_old_peaks=len(old_peaks),
            n_new_peaks=len(new_peaks),
            n_born_peaks=len(born_peaks),
            n_retained_peaks=len(retained_peaks),
            birth_frac=round(len(born_peaks) / max(len(new_peaks), 1), 4),
            n_taboo_inversions=len(taboo_inversions),
            n_peak_extinctions=len(peak_extinctions),
            top_born=[f"{fmt_k(k)} (z:{res_o['z'][k]:+.1f}->{res_n['z'][k]:+.1f})" for k in born_peaks[:5]],
            top_taboo_inversions=[f"{fmt_k(k)} (z:{zo:+.1f}->{zn:+.1f})" for k, zo, zn in taboo_inversions[:5]],
            top_extinctions=[f"{fmt_k(k)} (z:{zo:+.1f}->{zn:+.1f})" for k, zo, zn in peak_extinctions[:4]],
        ),
        axis2_reweighting=dict(
            reweight_js_bits=round(reweight_js, 4),
            reweight_spearman_rho=round(reweight_rho, 4),
            auc_old_peaks_reweight_only=auc_old_reweight,
            auc_born_peaks_only=auc_born_only,
            auc_all_peaks=auc_all_peaks,
        ),
        axis3_combinatorial=dict(
            n_broken_taboo_combos=len(unexpected_combos),
            combo_rewired_frac=round(combo_rewired_frac, 4),
            top_unexpected_combos=[
                f"({vocab_names[a]} .. {vocab_names[b]}) PMI:{po:+.2f}->{pn:+.2f}"
                for (a, b), po, pn in unexpected_combos[:5]
            ],
        ),
        axis4_feature_vs_residual=dict(
            old_eval_mass=part_old,
            new_eval_mass=part_new,
            own_peak_concentration_old=own_pk_old,
            own_peak_concentration_new=own_pk_new,
            delta_own_peak_concentration=round(own_pk_new - own_pk_old, 4),
            old_hole_intrusion_ratio=round(part_new["old_hole_mass"] / max(part_old["old_hole_mass"], 1e-4), 3),
            anti_style_residual_auc=auc_residual,
        ),
    )


# ==============================================================================
# 1. MODALITY 1: WESTERN CLASSICAL MUSIC (250 YEARS, MIDI_CANON)
# ==============================================================================
def load_classical_music_sequences():
    from run_track_ad_10composer_urstyles_and_circular_shorts import parse_midi_file, MIDI_CANON

    # Compact 12-symbol melodic-contour + 12-symbol harmonic-voicing vocabularies
    VOICING_VOCAB = ["S1", "OCT", "DY3", "DY5", "DY6", "DYD", "MAJ3", "MAJ4", "MIN3", "MIN4", "DOM7_DIM", "AUG_SUS_THK"]
    V_MAP = {
        "S1": 0, "OCT": 1, "DY3": 2, "DY5": 3, "DY6": 4, "DYD": 5,
        "MAJ3": 6, "MAJ4": 7, "MIN3": 8, "MIN4": 9,
        "DOM7": 10, "DIM": 10,
        "AUG": 11, "SUS": 11, "THK5+": 11, "OTH3": 11, "OTH4": 11,
    }
    # 11-symbol signed melodic interval bins:
    # 0:leap_dn(<=-5), 1:skip_dn(-4,-3), 2:step_dn(-2), 3:semi_dn(-1), 4:rep(0),
    # 5:semi_up(+1), 6:step_up(+2), 7:skip_up(+3,+4), 8:fifth_up(+5..+7), 9:leap_up(>=+8)
    MEL_VOCAB = ["LEAP-", "SKIP-", "STEP-", "SEMI-", "REP", "SEMI+", "STEP+", "SKIP+", "P5+", "LEAP+"]
    def bin_iv(iv):
        if iv <= -5: return 0
        if iv <= -3: return 1
        if iv == -2: return 2
        if iv == -1: return 3
        if iv == 0:  return 4
        if iv == 1:  return 5
        if iv == 2:  return 6
        if iv <= 4:  return 7
        if iv <= 7:  return 8
        return 9

    by_comp_harm = defaultdict(list)
    by_comp_mel = defaultdict(list)
    for comp in ["Vivaldi", "Bach", "Mozart", "Beethoven", "Chopin", "Wagner", "Brahms", "Tchaikovsky", "Debussy", "Sibelius"]:
        cdir = os.path.join(MIDI_CANON, comp)
        for p in sorted(glob.glob(os.path.join(cdir, "*.mid"))):
            doc = parse_midi_file(p, comp)
            if doc is None or len(doc["ch_seq"]) < 60:
                continue
            by_comp_harm[comp].append(np.array([V_MAP.get(c, 11) for c in doc["ch_seq"]], dtype=np.int64))
            by_comp_mel[comp].append(np.array([bin_iv(iv) for iv in doc["top_iv"]], dtype=np.int64))
    return by_comp_harm, VOICING_VOCAB, by_comp_mel, MEL_VOCAB


# ==============================================================================
# 2. MODALITY 2: ENGLISH LITERATURE (115 YEARS, ZERO CHARACTER NAMES)
# ==============================================================================
def load_literature_sequences():
    sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-text-detect")
    from run_stylo_ase_and_poe_gen import STYLE16_VOCAB, text_to_style16

    AUTHORS_DIR = "/home/agy/.gemini/antigravity-cli/scratch/autoseed-text-detect/data/authors"
    groups = {
        "Austen":    ["austen_sense.txt", "austen_pride.txt", "austen_emma.txt"],
        "Brontes":   ["cbronte_jane_eyre.txt", "ebronte_wuthering.txt", "abronte_wildfell.txt", "cbronte_villette.txt"],
        "Hemingway": ["hemingway_in_our_time.txt", "hemingway_sun.txt"],
    }
    by_author = defaultdict(list)
    for auth, files in groups.items():
        for fn in files:
            path = os.path.join(AUTHORS_DIR, fn)
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            # Slice into independent 2,500-char narrative passages (~320 style tokens each)
            txt = re.sub(r"\s+", " ", txt).strip()
            step = 2600
            for start in range(1000, len(txt) - 2500, step):
                seq = text_to_style16(txt[start:start + 2500], max_len=320)
                if len(seq) >= 120:
                    by_author[auth].append(seq)
            # Cap at 160 balanced passages per author group
            if len(by_author[auth]) > 160:
                by_author[auth] = by_author[auth][:160]
    return by_author, STYLE16_VOCAB


# ==============================================================================
# 3. MODALITY 3: VISUAL MANIFOLD (S^27 RI-MWS — EXACT ANTI-CAT SPACE!)
# ==============================================================================
def analyze_visual_manifold_shifts():
    """Directly quantifies Peak Mass, Forbidden-Hole Mass (Anti-Cat V_neg!), and
    Diffuse Residual ('What Remains') on the exact 28-D RI-MWS hypersphere S^27."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps
    from run_track_k_multimode_mws_and_prints import rgb_to_opponent
    from run_track_aa_dual_evoflow_and_anti_art import (
        load_4domain_anthology_128,
        discover_depleted_holes_on_sphere,
        HUMAN_DIR,
    )
    from run_track_s_iconic_excess_portraits import load_painting_face_crop

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp = load_4domain_anthology_128(n_per_domain=100, n_test_per=40, size=128, seed=2026)
    mws = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)

    def get_Y(imgs):
        return [rgb_to_opponent(im)[0] for im in imgs]

    # Discover Positive Peaks (V_pos) and Forbidden Holes (V_neg) on Cats (the Anti-Cat reference!)
    # AND on Humans (for Mona Lisa vs Pearl Earring chiaroscuro comparison!)
    cat_cfg = discover_depleted_holes_on_sphere(get_Y(sp["cats"][0][:80]), mws, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=42)
    hum_cfg = discover_depleted_holes_on_sphere(get_Y(sp["humans"][0][:80]), mws, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=43)
    flw_cfg = discover_depleted_holes_on_sphere(get_Y(sp["flowers"][0][:80]), mws, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=44)

    @torch.no_grad()
    def sphere_mass_partition(imgs, ref_cfg, own_cfg=None, thresh=0.55):
        ys = get_Y(imgs)
        M = encode_images_to_maps(ys, mws, device=device, bs=32)  # (N, 28, 16, 16)
        Ms = (M - ref_cfg["ch_mu"].to(device)) / ref_cfg["ch_sd"].to(device)
        Mn = F.normalize(Ms, dim=1)  # unit vectors on S^27
        V_pos = ref_cfg["V_pos"].to(device)
        V_neg = ref_cfg["V_neg"].to(device)

        sim_pos = torch.einsum("nchw,kc->nkhw", Mn, V_pos).max(dim=1).values  # (N, 16, 16)
        sim_neg = torch.einsum("nchw,kc->nkhw", Mn, V_neg).max(dim=1).values

        # Patch-level assignment: Ref Peak vs Ref Forbidden Hole vs "What Remains" (Diffuse Residual!)
        is_pos = (sim_pos >= thresh) & (sim_pos >= sim_neg)
        is_hole = (sim_neg >= thresh) & (sim_neg > sim_pos)
        is_rem = ~(is_pos | is_hole)

        out = dict(
            ref_peak_align=round(float(sim_pos.mean()), 4),
            ref_hole_align=round(float(sim_neg.mean()), 4),
            ref_peak_frac=round(float(is_pos.float().mean()), 4),
            ref_hole_frac=round(float(is_hole.float().mean()), 4),
            residual_frac=round(float(is_rem.float().mean()), 4),
            peak_to_residual_ratio=round(float(is_pos.float().mean() / max(float(is_rem.float().mean()), 1e-4)), 3),
        )
        if own_cfg is not None:
            V_own = own_cfg["V_pos"].to(device)
            # Cosine similarity between new domain's own peaks and old domain's peaks & holes!
            max_sim_to_old_peaks = torch.mm(V_own, V_pos.T).max(dim=1).values
            max_sim_to_old_holes = torch.mm(V_own, V_neg.T).max(dim=1).values
            out["new_peaks_sim_to_old_peaks"] = round(float(max_sim_to_old_peaks.mean()), 4)
            out["new_peaks_sim_to_old_holes"] = round(float(max_sim_to_old_holes.mean()), 4)
            out["n_genuinely_new_peaks_cos_lt_06"] = int((max_sim_to_old_peaks < 0.60).sum())
            out["n_hole_inverted_peaks_cos_gt_04"] = int((max_sim_to_old_holes > 0.40).sum())
        return out

    mona = load_painting_face_crop(os.path.join(HUMAN_DIR, "mona_lisa.jpg"), (295, 190, 615, 510), size=128)
    verm = load_painting_face_crop(os.path.join(HUMAN_DIR, "pearl_earring.jpg"), (200, 155, 740, 695), size=128)

    # Also load Print 23 (Zero-NN Anti-Cat) to show where pure Anti-Cat sits as an anchor!
    anticat_path = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_aa_results/prints_300dpi/mws_autoseed_print_23_zeronn_forbidden_hole_anti_cat.png"
    im_ac = Image.open(anticat_path).convert("RGB").crop((120, 120, 2280, 2280)).resize((128, 128), Image.Resampling.LANCZOS)
    anticat_128 = np.asarray(im_ac, dtype=np.float32) / 255.0

    visual_results = dict(
        V2_cats_to_domains=dict(
            cats_heldout=sphere_mass_partition(sp["cats"][1], cat_cfg, cat_cfg),
            humans_heldout=sphere_mass_partition(sp["humans"][1], cat_cfg, hum_cfg),
            flowers_heldout=sphere_mass_partition(sp["flowers"][1], cat_cfg, flw_cfg),
            zeronn_anti_cat_anchor=sphere_mass_partition([anticat_128], cat_cfg),
        ),
        V1_portrait_styles_vs_human_manifold=dict(
            modern_lfw_humans=sphere_mass_partition(sp["humans"][1], hum_cfg),
            renaissance_mona_lisa_1503=sphere_mass_partition([mona], hum_cfg),
            baroque_pearl_earring_1665=sphere_mass_partition([verm], hum_cfg),
        ),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return visual_results


# ==============================================================================
# 4. SUMMARY FIGURE & MAIN
# ==============================================================================
def plot_style_shift_summary(seq_cases: list, vis_res: dict, out_png: str):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), dpi=160)
    fig.suptitle(
        "Empirical Autoseed Decomposition of Historical Style Shifts: Birth, Re-weighting, Combinatorics & 'What Remains'",
        fontsize=12.5, fontweight="bold", y=0.98
    )

    labels = [c["case"].replace(" -> ", "\n-> ") for c in seq_cases]
    x = np.arange(len(seq_cases))

    # Panel A: Mechanism AUC Breakdown (Old-Peak Reweighting vs Born Peaks vs Anti-Style Residual!)
    ax = axes[0]
    w = 0.26
    a_re = [c["axis2_reweighting"]["auc_old_peaks_reweight_only"]["ens_auc"] for c in seq_cases]
    a_bn = [c["axis2_reweighting"]["auc_born_peaks_only"]["ens_auc"] for c in seq_cases]
    a_rs = [c["axis4_feature_vs_residual"]["anti_style_residual_auc"]["ens_auc"] for c in seq_cases]
    ax.bar(x - w, a_re, width=w, color="#2b6cb0", label="Re-weighting Old Peaks Only")
    ax.bar(x,     a_bn, width=w, color="#d97706", label="Born New Peaks Only")
    ax.bar(x + w, a_rs, width=w, color="#7c3aed", label="'What Remains' (Anti-Style Residual)")
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_ylim(0.45, 1.05)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Held-Out Old-vs-New AUROC")
    ax.set_title("A. Where Does the Style Shift Live?", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Feature Birth, Taboo Inversion & Peak-vs-Residual Concentration Shift
    ax = axes[1]
    birth_f = [c["axis1_feature_birth"]["birth_frac"] for c in seq_cases]
    hole_rat = [min(c["axis4_feature_vs_residual"]["old_hole_intrusion_ratio"], 3.0) for c in seq_cases]
    own_old = [c["axis4_feature_vs_residual"]["own_peak_concentration_old"] for c in seq_cases]
    own_new = [c["axis4_feature_vs_residual"]["own_peak_concentration_new"] for c in seq_cases]
    ax.bar(x - 0.18, own_old, width=0.34, color="#64748b", label="Old Style: Own-Peak Mass")
    ax.bar(x + 0.18, own_new, width=0.34, color="#059669", label="New Style: Own-Peak Mass")
    for i in range(len(seq_cases)):
        n_ti = seq_cases[i]["axis1_feature_birth"]["n_taboo_inversions"]
        n_cb = seq_cases[i]["axis3_combinatorial"]["n_broken_taboo_combos"]
        ax.text(x[i], max(own_old[i], own_new[i]) + 0.015, f"Birth:{birth_f[i]*100:.0f}%\nInv:{n_ti} | Comb:{n_cb}",
                ha="center", va="bottom", fontsize=7.2, color="#1e293b")
    ax.set_ylim(0, max(max(own_old), max(own_new)) + 0.14)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Fraction of Mass in Own Autoseed Peaks (vs Residual)")
    ax.set_title("B. Peak Concentration vs. Birth & Taboo Inversions", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Visual Manifold S^27 — Peaks vs Forbidden Holes vs 'What Remains'
    ax = axes[2]
    v_items = [
        ("Cats\n(Ref)", vis_res["V2_cats_to_domains"]["cats_heldout"]),
        ("Humans\n(vs Cat)", vis_res["V2_cats_to_domains"]["humans_heldout"]),
        ("Flowers\n(vs Cat)", vis_res["V2_cats_to_domains"]["flowers_heldout"]),
        ("Anti-Cat\n(Print 23)", vis_res["V2_cats_to_domains"]["zeronn_anti_cat_anchor"]),
        ("Mona Lisa\n(vs Hum)", vis_res["V1_portrait_styles_vs_human_manifold"]["renaissance_mona_lisa_1503"]),
        ("Vermeer\n(vs Hum)", vis_res["V1_portrait_styles_vs_human_manifold"]["baroque_pearl_earring_1665"]),
    ]
    vx = np.arange(len(v_items))
    pk = np.array([d["ref_peak_frac"] for _, d in v_items])
    hl = np.array([d["ref_hole_frac"] for _, d in v_items])
    rm = np.array([d["residual_frac"] for _, d in v_items])
    ax.bar(vx, pk, color="#2563eb", label="Ref Positive Peaks")
    ax.bar(vx, rm, bottom=pk, color="#94a3b8", label="'What Remains' (Diffuse Residual)")
    ax.bar(vx, hl, bottom=pk + rm, color="#dc2626", label="Ref Forbidden Holes (Anti-Cat Space)")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(vx); ax.set_xticklabels([k for k, _ in v_items], fontsize=7.8)
    ax.set_ylabel("Fraction of S^27 Scattering Patches")
    ax.set_title("C. Visual Manifold S^27: Peaks vs Holes vs Residual", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    t0 = time.time()
    print("=== LOADING HISTORICAL CORPORA ===", flush=True)
    by_comp_harm, V_VOIC, by_comp_mel, V_MEL = load_classical_music_sequences()
    by_auth, V_TXT = load_literature_sequences()
    print("  Music counts:", {k: len(v) for k, v in by_comp_harm.items()}, flush=True)
    print("  Text counts :", {k: len(v) for k, v in by_auth.items()}, flush=True)

    seq_cases = []
    # M1: Baroque -> Classical (Harmony)
    seq_cases.append(analyze_sequence_style_shift(
        "M1: Baroque -> Classical (Harm)",
        by_comp_harm["Vivaldi"] + by_comp_harm["Bach"],
        by_comp_harm["Mozart"],
        len(V_VOIC), V_VOIC, seed=101
    ))
    # M2: Classical -> Romantic (Harmony)
    seq_cases.append(analyze_sequence_style_shift(
        "M2: Classical -> Romantic (Harm)",
        by_comp_harm["Mozart"],
        by_comp_harm["Beethoven"] + by_comp_harm["Chopin"] + by_comp_harm["Wagner"],
        len(V_VOIC), V_VOIC, seed=102
    ))
    # M3: Classical/Rom -> Impressionist/Nordic (Harmony)
    seq_cases.append(analyze_sequence_style_shift(
        "M3: Canon -> Debussy/Sibelius (Harm)",
        by_comp_harm["Mozart"] + by_comp_harm["Brahms"],
        by_comp_harm["Debussy"] + by_comp_harm["Sibelius"],
        len(V_VOIC), V_VOIC, seed=103
    ))
    # M3b: Classical/Rom -> Impressionist/Nordic (Melody)
    seq_cases.append(analyze_sequence_style_shift(
        "M3b: Canon -> Debussy/Sibelius (Mel)",
        by_comp_mel["Mozart"] + by_comp_mel["Brahms"],
        by_comp_mel["Debussy"] + by_comp_mel["Sibelius"],
        len(V_MEL), V_MEL, seed=104
    ))
    # L1: Austen (Regency) -> Brontes (Victorian Gothic)
    seq_cases.append(analyze_sequence_style_shift(
        "L1: Austen -> Brontes (Prose)",
        by_auth["Austen"],
        by_auth["Brontes"],
        len(V_TXT), V_TXT, seed=201
    ))
    # L2: 19th-C Canon -> Hemingway (Modernist Iceberg)
    seq_cases.append(analyze_sequence_style_shift(
        "L2: 19th-C -> Hemingway (Prose)",
        by_auth["Austen"] + by_auth["Brontes"],
        by_auth["Hemingway"],
        len(V_TXT), V_TXT, seed=202
    ))

    print("=== ANALYZING VISUAL S^27 MANIFOLD SHIFTS (ANTI-CAT SPACE) ===", flush=True)
    vis_res = analyze_visual_manifold_shifts()

    out = dict(
        runtime_sec=round(time.time() - t0, 2),
        sequence_cases=seq_cases,
        visual_cases=vis_res,
    )
    out_json = os.path.join(OUT_DIR, "style_evolution_autoseed_audit.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)

    out_png = os.path.join(OUT_DIR, "style_evolution_autoseed_audit.png")
    plot_style_shift_summary(seq_cases, vis_res, out_png)

    print(f"\nDone in {time.time() - t0:.1f}s -> {out_json}", flush=True)
    for c in seq_cases:
        a1 = c["axis1_feature_birth"]
        a2 = c["axis2_reweighting"]
        a3 = c["axis3_combinatorial"]
        a4 = c["axis4_feature_vs_residual"]
        print(f"\n[{c['case']}] (Old={c['n_old']}, New={c['n_new']})")
        print(f"  Axis 1 (Birth): {a1['n_born_peaks']}/{a1['n_new_peaks']} ({a1['birth_frac']*100:.1f}%) born | TabooInv={a1['n_taboo_inversions']} | Extinct={a1['n_peak_extinctions']}")
        print(f"    Top born     : {a1['top_born'][:3]}")
        print(f"    Taboo flips  : {a1['top_taboo_inversions'][:3]}")
        print(f"  Axis 2 (Rewt) : JS={a2['reweight_js_bits']:.3f}b, rho={a2['reweight_spearman_rho']:+.2f} | AUC(OldRewt)={a2['auc_old_peaks_reweight_only']['ens_auc']} vs AUC(Born)={a2['auc_born_peaks_only']['ens_auc']} vs AUC(All)={a2['auc_all_peaks']['ens_auc']}")
        print(f"  Axis 3 (Comb) : BrokenTabooCombos={a3['n_broken_taboo_combos']} ({a3['combo_rewired_frac']*100:.1f}% pairs rewired) | {a3['top_unexpected_combos'][:3]}")
        print(f"  Axis 4 (Rem)  : OwnPeakMass {a4['own_peak_concentration_old']:.3f} -> {a4['own_peak_concentration_new']:.3f} (Delta={a4['delta_own_peak_concentration']:+.3f}) | OldHoleIntrusion={a4['old_hole_intrusion_ratio']}x | Anti-Style Residual AUC={a4['anti_style_residual_auc']['ens_auc']}")

    print("\n[Visual Manifold S^27 — Exact Anti-Cat Space]")
    for grp, d in vis_res.items():
        print(f"  {grp}:")
        for k, v in d.items():
            print(f"    {k:28s}: Peak={v['ref_peak_frac']:.3f} | Hole={v['ref_hole_frac']:.3f} | Residual={v['residual_frac']:.3f} (align pk={v['ref_peak_align']:.3f}, hole={v['ref_hole_align']:.3f})")


if __name__ == "__main__":
    main()
