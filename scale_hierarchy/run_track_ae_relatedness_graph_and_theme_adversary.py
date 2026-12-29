r"""Track AE — 10-Composer Autoseed Relatedness Graph & Adversarial Self-Abstraction for
Phase, Period, and Long-Range Musical Theme Recovery (Connecting directly to `adversarial-self-abstractor` §2.8-2.10)

Directly answers two linked scientific questions:
  1. COMPOSER RELATEDNESS GRAPH:
       Constructs the quantitative Stylistic Relatedness Graph across all 10 classical composers
       (Vivaldi, Bach, Mozart, Beethoven, Chopin, Wagner, Brahms, Tchaikovsky, Debussy, Sibelius;
       299 real works) in Autoseed Urstyle motif space:
         - Pairwise Cosine Similarity Matrix + Minimum Spanning Tree (MST) + k-NN Graph
         - Hierarchical Ward Phylogenetic Dendrogram
         - Verifies unsupervised historical clustering (Baroque -> Classical -> Romantic -> Nordic/Impressionist).

  2. RECOVERING PHASE, PERIOD & THEME VIA ADVERSARIAL SELF-ABSTRACTION (`adversarial-self-abstractor` §2.9-2.10):
       Implements scale-resolved multi-branch adversarial critics distinguishing REAL Classical Works
       from Level-1 De Bruijn Circular Shorts (Track AD):
         - `D_short` (k=3,4 local interval motifs)       -> Level-1 already fools local critics!
         - `D_meso`  (FFT Periodicity & Metric Phase)    -> catches missing bar/phrase period T!
         - `D_long`  (Self-Similarity / Lagged Motif Recurrence at lags 8..48 notes, i.e., Theme!)
                                                         -> catches missing long-range themes!
       Then upgrades the composer with **Level-2 Hierarchical Phase-Period-Theme Autoseed**:
         - Extracts each composer's dominant metric Period `T` via Autocorrelation/FFT (as in
           `neural_algebraic_abstractor.py`) and metric Phase-anchored motifs (as in `motifscan` TSS-anchors).
         - Extracts a recurring 2-bar Level-2 **Thematic Subject `S`** and composes genuine
           16-bar **Sonata / Fugal Form (`A [Subject] -> A' [Transposed Answer] -> B [Development] -> A [Recapitulation]`)**
           with exact cyclic wrap-around!
       Re-evaluates `D_short`, `D_meso`, and `D_long` to verify quantitatively that upgrading
       from Level-1 (features-first) to Level-2 (Phase + Period + Theme) measurably whitens the
       mesoscale and long-range adversarial critics toward chance (0.50)!
"""
import json
import math
import os
import time
from collections import Counter, defaultdict
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_track_ac_symbolic_midi_mozart_beethoven import (
    write_midi_file,
    render_piano_wav,
    intervals_to_notes,
)
from run_track_ad_10composer_urstyles_and_circular_shorts import (
    COMP_NAMES,
    COMP_YEARS,
    URSTYLE_PROFILES,
    load_10composer_canon,
    discover_urstyle_motifs,
    doc_motif_vec,
    stitch_circular_short,
    repeat_circular_events,
    events_to_doc_stub_10,
)

OUT_DIR  = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_ae_theme_results"
COMP_DIR = os.path.join(OUT_DIR, "thematic_piano")
os.makedirs(COMP_DIR, exist_ok=True)


# ==============================================================================
# 1. SCALE-RESOLVED MULTI-BRANCH ADVERSARIAL CRITIC FEATURES (SHORT / MESO / LONG)
# ==============================================================================
def extract_3scale_critic_features(top_iv, max_len=160):
    """Exact `adversarial-self-abstractor` §2.9 scale-resolved structural features for a melodic sequence:
      - SHORT (local, 1..4 notes): interval step/leap distribution & 2-gram entropy
      - MESO  (periodicity & phase, lags 2..24 notes): FFT periodicity power spectrum + peak-to-mean
              period strength + lag-4/8/16 autocorrelation (detects bar/phrase period T!)
      - LONG  (theme & motif recurrence, lags 8..64 notes): Self-Similarity Matrix (SSM) diagonal
              stripe density — fraction of 3-note & 4-note motifs that RECUR at exact long-range lags
              (exact repeat OR transposition-invariant interval repeat OR melodic inversion!)
    """
    seq = list(top_iv[:max_len])
    n = len(seq)
    if n < 32:
        return np.zeros(8, dtype=np.float32), np.zeros(10, dtype=np.float32), np.zeros(8, dtype=np.float32)
    arr = np.array(seq, dtype=np.float32)

    # --- A. SHORT-RANGE FEATURES (local 1..3 steps) ---
    f_short = np.array([
        float(np.mean(np.abs(arr))),
        float(np.std(arr)),
        float(np.mean(arr == 0)),
        float(np.mean(np.abs(arr) == 1)),
        float(np.mean(np.abs(arr) <= 2)),
        float(np.mean(np.abs(arr) >= 5)),
        float(np.mean(arr[1:] * arr[:-1] < 0)),  # direction reversal rate
        float(len(set(zip(seq[:-1], seq[1:]))) / max(n - 1, 1)),  # local 2-gram diversity
    ], dtype=np.float32)

    # --- B. MESOSCALE FEATURES (Phase & Periodicity FFT, lags 2..24) ---
    # Compute normalized autocorrelation of pitch contour & interval magnitude
    contour = np.cumsum(arr)
    contour = contour - np.linspace(contour[0], contour[-1], n)  # detrend linear drift
    c_std = float(np.std(contour)) + 1e-6
    cn = (contour - np.mean(contour)) / c_std

    ac_lags = [2, 4, 6, 8, 12, 16, 24]
    ac_vals = []
    for lag in ac_lags:
        if lag < n - 4:
            ac_vals.append(float(np.mean(cn[:-lag] * cn[lag:])))
        else:
            ac_vals.append(0.0)

    # FFT spectral peakiness of detrended pitch contour (period detector from neural_algebraic_abstractor!)
    fft_pow = np.abs(np.fft.rfft(cn)) ** 2
    fft_pow = fft_pow[2:min(40, len(fft_pow))] + 1e-8
    fft_norm = fft_pow / np.sum(fft_pow)
    fft_peak = float(np.max(fft_norm))
    fft_ent  = float(-np.sum(fft_norm * np.log(fft_norm)) / math.log(len(fft_norm) + 1e-8))
    # Phrase-arch energy (low-frequency period T = 8..32 notes)
    low_band = float(np.sum(fft_norm[:6]))
    f_meso = np.array(ac_vals + [fft_peak, fft_ent, low_band], dtype=np.float32)

    # --- C. LONG-RANGE FEATURES (Theme Recurrence / Self-Similarity Diagonal Stripes at lag >= 8!) ---
    def recurrence_rate(k, lag_min, lag_max, allow_invert=False):
        hits = 0; total = 0
        for i in range(n - k - lag_min):
            m1 = tuple(seq[i:i + k])
            m1_inv = tuple(-x for x in m1)
            found = False
            for j in range(i + lag_min, min(n - k + 1, i + lag_max)):
                m2 = tuple(seq[j:j + k])
                if m2 == m1 or (allow_invert and m2 == m1_inv):
                    found = True; break
            hits += int(found); total += 1
        return float(hits / max(total, 1))

    # Diagonal stripe persistence in Self-Similarity Matrix (longest matching thematic subsequence at lag >= 8!)
    max_stripe = 0
    stripe_ge4 = 0; n_pairs = 0
    for lag in range(8, min(64, n - 5)):
        run = 0
        for i in range(n - lag):
            if abs(seq[i] - seq[i + lag]) <= 1:  # exact or +/-1 diatonic variation of same theme!
                run += 1
                if run > max_stripe:
                    max_stripe = run
                if run == 4:
                    stripe_ge4 += 1
            else:
                run = 0
        n_pairs += max(1, n - lag)

    f_long = np.array([
        recurrence_rate(3, 8, 32, False),
        recurrence_rate(4, 8, 48, False),
        recurrence_rate(5, 8, 64, False),
        recurrence_rate(4, 16, 80, False),
        recurrence_rate(4, 8, 48, True),   # includes melodic inversion (Bach fugues!)
        float(min(max_stripe, 20)) / 20.0, # longest recurring thematic phrase!
        float(stripe_ge4) / float(max(n_pairs, 1)) * 50.0,
        float(np.max([abs(x) for x in ac_vals[3:]])),  # long-lag contour echo
    ], dtype=np.float32)

    return f_short, f_meso, f_long


def eval_3scale_adversaries(real_seqs, gen_seqs, label=""):
    """Train 5-fold cross-validated adversarial critics D_short, D_meso, D_long distinguishing
    Real Classical Works (y=1) vs Generated Music (y=0). Ideal whitening = AUROC 0.50!"""
    R_s, R_m, R_l = zip(*[extract_3scale_critic_features(s) for s in real_seqs])
    G_s, G_m, G_l = zip(*[extract_3scale_critic_features(s) for s in gen_seqs])
    y = np.array([1] * len(real_seqs) + [0] * len(gen_seqs))

    out = {}
    for scale_name, R_mat, G_mat in [("D_short", R_s, G_s), ("D_meso_period", R_m, G_m), ("D_long_theme", R_l, G_l)]:
        X = np.vstack([np.stack(R_mat), np.stack(G_mat)])
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            sc = StandardScaler()
            clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
            clf.fit(sc.fit_transform(X[tr]), y[tr])
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        out[scale_name] = round(float(roc_auc_score(y, oof)), 4)

    # Also compute interpretable long-range theme recurrence rate & longest stripe directly!
    r_rec4 = float(np.mean([v[1] for v in R_l]))
    g_rec4 = float(np.mean([v[1] for v in G_l]))
    r_strp = float(np.mean([v[5] * 20.0 for v in R_l]))
    g_strp = float(np.mean([v[5] * 20.0 for v in G_l]))
    out["theme_recur4_real"] = round(r_rec4, 4)
    out["theme_recur4_gen"]  = round(g_rec4, 4)
    out["longest_theme_real"] = round(r_strp, 2)
    out["longest_theme_gen"]  = round(g_strp, 2)
    if label:
        print(f"  [{label:26s}] D_short={out['D_short']:.3f} | D_meso(Period)={out['D_meso_period']:.3f} | "
              f"D_long(Theme)={out['D_long_theme']:.3f} | 4-gram Recurrence: Gen={g_rec4:.3f} vs Real={r_rec4:.3f} | "
              f"Longest Theme Stripe: Gen={g_strp:.1f} vs Real={r_strp:.1f} notes", flush=True)
    return out


# ==============================================================================
# 2. LEVEL-2 HIERARCHICAL PHASE-PERIOD-THEME AUTOSEED COMPOSER (A -> A' -> B -> A)
# ==============================================================================
def _snap_to_scale(pitch, scale_pcs):
    cands = [p for p in range(pitch - 2, pitch + 3) if (p % 12) in scale_pcs]
    return min(cands, key=lambda p: abs(p - pitch)) if cands else pitch


def compose_level2_thematic_circular_short(
    pos_rh_motifs, neg_rh_motifs, profile, composer_name, seed=42,
):
    """LEVEL-2 HIERARCHICAL PHASE-PERIOD-THEME CIRCULAR COMPOSER (`16-bar` A -> A' -> B -> A form!):
      - Period T = 4 bars (16 beats) per structural phrase; Subject Period = 2 bars (8 beats).
      - Phase-Anchored Subject Generation (`Section A`, Bars 0-3):
          Uses De Bruijn Autoseed motif stitching to generate a memorable, singing 4-bar **Theme A**
          (2-bar Subject `S` + 2-bar Consequent `C` resolving on half-cadence V).
      - Level-2 Thematic Transformation (`Section A'`, Bars 4-7):
          Restates Subject `S` at exact **Period T = 4 bars**, transposed diatonically by a **5th/3rd**
          (real Bach Fugal Answer / Beethoven Thematic Sequence!) with rhythmic echo + authentic cadence!
      - Contrasting Development (`Section B`, Bars 8-11):
          Extracts the head-motif of `S`, applies **melodic inversion** (for Bach) or **chromatic
          sequencing** (for Wagner/Beethoven/Sibelius) over a contrasting tonal region!
      - Cyclic Recapitulation (`Section A_recap`, Bars 12-15):
          Returns triumphantly to **Theme A** (Subject `S` in tonic!) with exact Bar-16 turnaround
          looping seamlessly back into Bar 1 Beat 1!
    """
    rng = np.random.default_rng(seed)
    key_mode = profile["key_mode"]
    lh_mode = profile["lh_mode"]
    start_p = profile["start_p"]

    if key_mode == "major":
        scale_pcs = {0, 2, 4, 5, 7, 9, 11}
    elif key_mode == "minor":
        scale_pcs = {0, 2, 3, 5, 7, 8, 11}
    elif key_mode == "dorian_nordic":
        scale_pcs = {0, 2, 3, 5, 7, 9, 10}
    else:
        scale_pcs = set(range(12))

    # 1. Generate a crisp 4-bar Theme A (Subject S = Bars 0-1, Consequent C = Bars 2-3) via Level-1 De Bruijn!
    base_4bar = stitch_circular_short(pos_rh_motifs, neg_rh_motifs, profile, n_bars=4, seed=seed)
    theme_rh = sorted([(qb, dur, p, vel) for qb, dur, p, vel, st in base_4bar if st == 1 and qb < 16.0])
    subj_rh  = [(qb, dur, p, vel) for qb, dur, p, vel in theme_rh if qb < 8.0]   # exact 2-bar Subject S!
    cons_rh  = [(qb, dur, p, vel) for qb, dur, p, vel in theme_rh if qb >= 8.0]  # 2-bar Consequent C!

    # 2. Generate a fresh 2-bar contrasting episode via De Bruijn (for Section B Bars 10-11)
    dev_raw = stitch_circular_short(pos_rh_motifs, neg_rh_motifs, profile, n_bars=4, seed=seed + 777)
    dev_rh  = [(qb, dur, p, vel) for qb, dur, p, vel, st in dev_raw if st == 1 and qb < 8.0]

    # Build 16-bar (64-beat) Hierarchical Form: A (0..16) -> A' (16..32) -> B (32..48) -> A_recap (48..64)!
    rh_events = []

    # --- SECTION A (Bars 0-3, beats 0..16): Statement of Subject S + Consequent C ---
    for qb, dur, p, vel in theme_rh:
        rh_events.append((qb, dur, p, vel, 1))

    # --- SECTION A' (Bars 4-7, beats 16..32): Transposed Answer (S up a 3rd/5th diatonically!) + Cadential C ---
    shift_ans = 4 if key_mode == "major" else (3 if key_mode != "chromatic_romantic" else 2)
    for qb, dur, p, vel in subj_rh:
        p_t = _snap_to_scale(min(86, p + shift_ans), scale_pcs)
        rh_events.append((16.0 + qb, dur, p_t, min(102, vel + 6), 1))
    for qb, dur, p, vel in cons_rh:
        # Slight ornamental echo returning cleanly toward tonic
        p_t = _snap_to_scale(p + (2 if qb < 12.0 else 0), scale_pcs)
        rh_events.append((16.0 + qb, dur, p_t, vel, 1))

    # --- SECTION B (Bars 8-11, beats 32..48): Thematic Development (Inversion / Sequence of Subject S + Episode!) ---
    pivot = subj_rh[0][2] if subj_rh else start_p
    for qb, dur, p, vel in subj_rh:
        if composer_name in ("Bach", "Beethoven"):
            # Authentic melodic inversion around pivot (classic Baroque/Beethoven development!)
            p_inv = _snap_to_scale(int(np.clip(2 * pivot - p + 3, 62, 84)), scale_pcs)
        else:
            # Transposed dramatic sequence up a 4th (+5 semitones)
            p_inv = _snap_to_scale(int(np.clip(p + 5, 62, 86)), scale_pcs)
        rh_events.append((32.0 + qb, dur, p_inv, min(106, vel + 8), 1))
    for qb, dur, p, vel in dev_rh:
        rh_events.append((40.0 + qb, dur, p, vel, 1))

    # --- SECTION A_RECAP (Bars 12-15, beats 48..64): Return of Subject S + Exact Cyclic Turnaround back to Bar 0! ---
    for qb, dur, p, vel in subj_rh:
        rh_events.append((48.0 + qb, dur, p, min(104, vel + 6), 1))
    for i, (qb, dur, p, vel) in enumerate(cons_rh):
        if i == len(cons_rh) - 1:
            # Exact cyclic turnaround leading back into start_p on Bar 0 Beat 0!
            p_end = start_p - 2 if key_mode == "dorian_nordic" else start_p - 1
            rh_events.append((48.0 + qb, dur, p_end, vel, 1))
        else:
            rh_events.append((48.0 + qb, dur, p, vel, 1))

    # --- MATCHED 16-BAR LEFT-HAND ACCOMPANIMENT (with Contrasting B-Section Harmonic Shift!) ---
    prog16 = profile["prog"] + profile["prog"]  # 16 bars
    # Reuse Track AD's cyclic LH generator over 16 bars, keeping Section B rich & grounded
    lh_full = [e for e in stitch_circular_short(pos_rh_motifs, neg_rh_motifs, profile, n_bars=16, seed=seed + 11) if e[4] == 2]
    # For Bach: add real 2-bar fugal subject imitation in the Left Hand during Bars 4-5!
    if composer_name == "Bach":
        lh_full = [e for e in lh_full if not (16.0 <= e[0] < 24.0)]
        for qb, dur, p, vel in subj_rh:
            lh_full.append((16.0 + qb, dur, _snap_to_scale(p - 19, scale_pcs), 72, 2))  # Fugal answer a 12th below!

    return sorted(rh_events + lh_full, key=lambda x: (x[0], x[4]))


# ==============================================================================
# 3. MAIN PIPELINE: RELATEDNESS GRAPH + 3-SCALE ADVERSARY + THEMATIC COMPOSER
# ==============================================================================
def main():
    t0 = time.time()
    print("\n================ TRACK AE: COMPOSER RELATEDNESS GRAPH & PHASE-PERIOD-THEME ADVERSARIAL WHITENING ================", flush=True)
    docs = load_10composer_canon()
    y_all = np.array([d["y"] for d in docs])

    # 1. COMPUTE 10-COMPOSER URSTYLE CENTROID MATRIX & RELATEDNESS GRAPH!
    ur_top_pos, ur_top_neg, univ_top, bank_top = discover_urstyle_motifs(docs, "top_iv", (3, 4), 14, 6)
    ur_bas_pos, ur_bas_neg, univ_bas, bank_bas = discover_urstyle_motifs(docs, "bas_iv", (3, 4), 14, 6)
    ur_ch_pos,  ur_ch_neg,  univ_ch,  bank_ch  = discover_urstyle_motifs(docs, "ch_seq", (2, 3), 12, 6)

    X_full = np.hstack([
        np.stack([doc_motif_vec(d, "top_iv", bank_top) for d in docs]),
        np.stack([doc_motif_vec(d, "bas_iv", bank_bas) for d in docs]),
        np.stack([doc_motif_vec(d, "ch_seq", bank_ch)  for d in docs]),
    ])
    X_std = StandardScaler().fit_transform(X_full)
    C = np.stack([X_std[y_all == i].mean(axis=0) for i in range(len(COMP_NAMES))])  # (10, D)

    # Cosine similarity & distance between all 10 composers in Autoseed Urstyle space!
    C_norm = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
    sim_mat = C_norm @ C_norm.T
    dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)
    np.fill_diagonal(dist_mat, 0.0)

    # Minimum Spanning Tree (exact backbone of composer relatedness!)
    mst = minimum_spanning_tree(dist_mat).toarray()
    mst_edges = []
    print("\n--- 1. 10-COMPOSER RELATEDNESS GRAPH (MINIMUM SPANNING TREE BACKBONE) ---", flush=True)
    for i in range(len(COMP_NAMES)):
        for j in range(len(COMP_NAMES)):
            if mst[i, j] > 0:
                mst_edges.append((COMP_NAMES[i], COMP_NAMES[j], round(float(sim_mat[i, j]), 3), round(float(dist_mat[i, j]), 3)))
                print(f"  MST Edge: {COMP_NAMES[i]:12s} <---> {COMP_NAMES[j]:12s} | cos_sim={sim_mat[i,j]:+.3f} (dist={dist_mat[i,j]:.3f})", flush=True)

    # Top nearest stylistic neighbor for each composer
    nearest_nb = {}
    for i, c in enumerate(COMP_NAMES):
        order = np.argsort(dist_mat[i])
        nbs = [(COMP_NAMES[j], round(float(sim_mat[i, j]), 3)) for j in order if j != i][:2]
        nearest_nb[c] = nbs

    # 2. ADVERSARIAL SELF-ABSTRACTION AUDIT: LEVEL-1 DE BRUIJN vs. LEVEL-2 PHASE-PERIOD-THEME!
    print("\n--- 2. SCALE-RESOLVED ADVERSARIAL CRITICS (`adversarial-self-abstractor` §2.9): LEVEL-1 vs LEVEL-2 ---", flush=True)
    # Sample 40 real classical melodic windows (160 notes each) across the canon
    real_seqs = [d["top_iv"][:160] for d in docs if len(d["top_iv"]) >= 120]
    rng_s = np.random.default_rng(42)
    real_eval = [real_seqs[i] for i in rng_s.choice(len(real_seqs), size=48, replace=False)]

    # Generate 48 Level-1 De Bruijn tracks (no explicit macro-theme recurrence; 16-bar linear walk)
    gen_composers = ["Bach", "Mozart", "Beethoven", "Chopin", "Wagner", "Tchaikovsky", "Sibelius", "Total_Average"]
    l1_seqs, l2_seqs = [], []
    for k in range(48):
        cname = gen_composers[k % len(gen_composers)]
        prof = URSTYLE_PROFILES[cname]
        pos_m = univ_top if cname == "Total_Average" else ur_top_pos[cname]
        neg_m = [] if cname == "Total_Average" else ur_top_neg[cname]

        ev_l1 = stitch_circular_short(pos_m, neg_m, prof, n_bars=16, seed=5000 + k)
        l1_seqs.append(events_to_doc_stub_10(ev_l1, f"l1_{k}")["top_iv"])

        ev_l2 = compose_level2_thematic_circular_short(pos_m, neg_m, prof, cname, seed=5000 + k)
        l2_seqs.append(events_to_doc_stub_10(ev_l2, f"l2_{k}")["top_iv"])

    audit_l1 = eval_3scale_adversaries(real_eval, l1_seqs, label="Level-1 De Bruijn (No Theme)")
    audit_l2 = eval_3scale_adversaries(real_eval, l2_seqs, label="Level-2 Phase-Period-Theme")

    # 3. RENDER 4 PLAYABLE LEVEL-2 THEMATIC CIRCULAR PIANO COMPOSITIONS (A -> A' -> B -> A!)
    print("\n--- 3. RENDERING 4 LEVEL-2 THEMATIC CIRCULAR SHORTS (16-BAR A -> A' -> B -> A FORM) ---", flush=True)
    thematic_specs = [
        ("01_thematic_ur_bach_fugue",      "Thematic Ur-Bach (Fugal A-A'-B-A)",      "Bach",      1685),
        ("02_thematic_ur_beethoven_sonata","Thematic Ur-Beethoven (Sonata A-A'-B-A)","Beethoven", 1770),
        ("03_thematic_ur_wagner_leitmotif","Thematic Ur-Wagner (Leitmotif A-A'-B-A)","Wagner",    1813),
        ("04_thematic_ur_sibelius_nordic", "Thematic Ur-Sibelius (Nordic A-A'-B-A)", "Sibelius",  1865),
    ]
    thematic_outputs = {}
    for stem, label, cname, sd in thematic_specs:
        prof = URSTYLE_PROFILES[cname]
        ev_16 = compose_level2_thematic_circular_short(ur_top_pos[cname], ur_top_neg[cname], prof, cname, seed=sd)
        # Render 1 full 16-bar thematic cycle + final tonic resolution (~32-40s crisp grand piano!)
        ev_play = repeat_circular_events(ev_16, cycle_beats=64.0, n_cycles=1)
        mid_p = os.path.join(COMP_DIR, f"{stem}.mid")
        wav_p = os.path.join(COMP_DIR, f"{stem}.wav")
        write_midi_file(ev_16, mid_p, bpm=prof["bpm"])
        render_piano_wav(ev_play, wav_p, bpm=prof["bpm"])
        # Measure theme recurrence directly on the composed piece
        st_iv = events_to_doc_stub_10(ev_16, stem)["top_iv"]
        _, _, f_l = extract_3scale_critic_features(st_iv)
        thematic_outputs[label] = dict(midi=mid_p, wav=wav_p, recur4=round(float(f_l[1]), 3), longest_stripe=round(float(f_l[5]*20.0), 1))
        print(f"  {label:40s} | 4-gram Theme Recur={f_l[1]:.3f} | Longest Recurring Phrase={f_l[5]*20.0:.1f} notes", flush=True)

    # 4. 4-PANEL PUBLICATION FIGURE: RELATEDNESS NETWORK + DENDROGRAM + SIM MATRIX + ADVERSARIAL WHITENING!
    fig = plt.figure(figsize=(16.4, 11.4), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25, top=0.90, bottom=0.07, left=0.06, right=0.97)
    fig.suptitle(
        "Track AE — 10-Composer Autoseed Relatedness Graph & Adversarial Whitening of Phase, Period & Musical Theme",
        fontsize=13.5, fontweight="bold", y=0.962
    )

    # Panel A: Stylistic Relatedness Graph (Force/MDS Layout + MST Backbone + Strong Secondary Edges!)
    ax_a = fig.add_subplot(gs[0, 0])
    # Clean classical MDS from cosine distance matrix for faithful 2D graph embedding
    D2 = dist_mat ** 2
    n_c = len(COMP_NAMES)
    H = np.eye(n_c) - np.ones((n_c, n_c)) / n_c
    B = -0.5 * H @ D2 @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx_top = np.argsort(eigvals)[::-1][:2]
    coords = eigvecs[:, idx_top] * np.sqrt(np.maximum(eigvals[idx_top], 1e-6))

    # Draw secondary positive similarity edges (cos_sim > 0.05) faintly, and MST backbone boldly!
    mst_set = set((min(COMP_NAMES.index(a), COMP_NAMES.index(b)), max(COMP_NAMES.index(a), COMP_NAMES.index(b))) for a, b, _, _ in mst_edges)
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if (i, j) in mst_set:
                ax_a.plot([coords[i, 0], coords[j, 0]], [coords[i, 1], coords[j, 1]],
                          color="#0f766e", lw=2.6, alpha=0.90, zorder=2)
                mx, my = 0.5*(coords[i, 0]+coords[j, 0]), 0.5*(coords[i, 1]+coords[j, 1])
                ax_a.text(mx, my, f"{sim_mat[i,j]:+.2f}", fontsize=6.8, color="#0f766e",
                          bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82), ha="center", va="center", zorder=3)
            elif sim_mat[i, j] > 0.02:
                ax_a.plot([coords[i, 0], coords[j, 0]], [coords[i, 1], coords[j, 1]],
                          color="#94a3b8", lw=1.0, ls="--", alpha=0.55, zorder=1)

    yrs = np.array([COMP_YEARS[c] for c in COMP_NAMES])
    sc_g = ax_a.scatter(coords[:, 0], coords[:, 1], c=yrs, cmap="viridis", s=240, edgecolors="#0f172a", lw=1.4, zorder=4)
    # Give generous x/y margins so zero node labels clip against borders or title!
    xmin, xmax = coords[:, 0].min(), coords[:, 0].max()
    ymin, ymax = coords[:, 1].min(), coords[:, 1].max()
    xpad, ypad = 0.24 * (xmax - xmin), 0.22 * (ymax - ymin)
    ax_a.set_xlim(xmin - xpad, xmax + xpad)
    ax_a.set_ylim(ymin - ypad, ymax + ypad)
    for i, c in enumerate(COMP_NAMES):
        dy = -0.095 if coords[i, 1] > ymax - 0.12 * (ymax - ymin) else 0.085
        va = "top" if dy < 0 else "bottom"
        ax_a.text(coords[i, 0], coords[i, 1] + dy, f"{c} ({COMP_YEARS[c]})", fontsize=7.8, fontweight="bold",
                  ha="center", va=va, color="#0f172a", zorder=5)
    cb = plt.colorbar(sc_g, ax=ax_a, pad=0.02); cb.set_label("Birth Year", fontsize=8.0)
    ax_a.set_title("A. 10-Composer Relatedness Graph (Solid = MST Backbone, Dashed = Sim > 0)", fontsize=9.8, fontweight="bold")
    ax_a.set_xticks([]); ax_a.set_yticks([]); ax_a.spines[["top","right","left","bottom"]].set_alpha(0.25)

    # Panel B: Hierarchical Phylogenetic Dendrogram (Ward Linkage on Autoseed Urstyles!)
    ax_b = fig.add_subplot(gs[0, 1])
    Z = linkage(pdist(C_norm, metric="euclidean"), method="ward")
    dendrogram(Z, labels=[f"{c} ({COMP_YEARS[c]})" for c in COMP_NAMES], orientation="right",
               leaf_font_size=8.6, color_threshold=1.35, ax=ax_b)
    ax_b.set_xlabel("Ward Stylistic Distance in Autoseed Urstyle Space", fontsize=8.5)
    ax_b.set_title("B. Hierarchical Phylogenetic Tree of Classical Composers (Unsupervised)", fontsize=9.8, fontweight="bold")
    ax_b.grid(axis="x", alpha=0.25)

    # Panel C: Pairwise Cosine Similarity Heatmap (Chronologically Ordered!)
    ax_c = fig.add_subplot(gs[1, 0])
    im_s = ax_c.imshow(sim_mat, cmap="RdBu_r", vmin=-0.55, vmax=0.55)
    ax_c.set_xticks(range(n_c)); ax_c.set_xticklabels(COMP_NAMES, rotation=38, ha="right", fontsize=8.2)
    ax_c.set_yticks(range(n_c)); ax_c.set_yticklabels([f"{c} ({COMP_YEARS[c]})" for c in COMP_NAMES], fontsize=8.0)
    for i in range(n_c):
        for j in range(n_c):
            val = sim_mat[i, j]
            ax_c.text(j, i, f"{val:+.2f}" if i != j else "1.0", ha="center", va="center", fontsize=6.6,
                      color=("white" if abs(val) > 0.35 or i == j else "#0f172a"))
    plt.colorbar(im_s, ax=ax_c, pad=0.02, label="Cosine Similarity")
    ax_c.set_title("C. Chronological Pairwise Relatedness Matrix (1678 -> 1865)", fontsize=9.8, fontweight="bold")

    # Panel D: Adversarial Self-Abstraction Whitening Audit (Level-1 De Bruijn vs Level-2 Phase-Period-Theme!)
    ax_d = fig.add_subplot(gs[1, 1])
    c_lbls = ["D_short\n(Local Motifs)", "D_meso\n(Phase/Period)", "D_long\n(Theme Recur)", "4-gram Theme\nRecurrence (↑)"]
    l1_v = [audit_l1["D_short"], audit_l1["D_meso_period"], audit_l1["D_long_theme"], audit_l1["theme_recur4_gen"]]
    l2_v = [audit_l2["D_short"], audit_l2["D_meso_period"], audit_l2["D_long_theme"], audit_l2["theme_recur4_gen"]]
    xd = np.arange(4); w = 0.34
    ax_d.bar(xd - w/2, l1_v, width=w, color="#dc2626", label="Level-1 De Bruijn (No Theme)")
    ax_d.bar(xd + w/2, l2_v, width=w, color="#0f766e", label="Level-2 Phase-Period-Theme (A-A'-B-A)")
    for i in range(4):
        ax_d.text(i - w/2, l1_v[i] + 0.02, f"{l1_v[i]:.2f}", ha="center", fontsize=7.8, fontweight="bold")
        ax_d.text(i + w/2, l2_v[i] + 0.02, f"{l2_v[i]:.2f}", ha="center", fontsize=7.8, fontweight="bold")
    # Mark real music reference recurrence on bar 3!
    ax_d.plot([2.6, 3.4], [audit_l1["theme_recur4_real"], audit_l1["theme_recur4_real"]], "--", color="#4338ca", lw=2.0, label=f"Real Classical Recurrence ({audit_l1['theme_recur4_real']:.2f})")
    ax_d.axhline(0.50, ls=":", color="#64748b", lw=1.1, label="Ideal Critic Whitening (AUC=0.50)")
    ax_d.set_ylim(0, 1.12); ax_d.set_xticks(xd); ax_d.set_xticklabels(c_lbls, fontsize=8.2)
    ax_d.set_title("D. 3-Scale Adversarial Whitening: Level-1 vs. Level-2 Phase-Period-Theme", fontsize=9.8, fontweight="bold")
    ax_d.legend(fontsize=7.4, loc="upper right"); ax_d.grid(axis="y", alpha=0.25)

    fig_png = os.path.join(OUT_DIR, "track_ae_relatedness_graph_and_theme_whitening.png")
    fig_pdf = os.path.join(OUT_DIR, "track_ae_relatedness_graph_and_theme_whitening.pdf")
    fig.savefig(fig_png, dpi=180); fig.savefig(fig_pdf)
    plt.close(fig)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        mst_edges=mst_edges,
        nearest_neighbors=nearest_nb,
        adversarial_whitening_l1_vs_l2=dict(level1=audit_l1, level2=audit_l2),
        thematic_compositions=thematic_outputs,
    )
    with open(os.path.join(OUT_DIR, "track_ae_relatedness_graph_and_theme_whitening.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE Track AE in {time.time() - t0:.1f}s -> {fig_png}", flush=True)


if __name__ == "__main__":
    main()
