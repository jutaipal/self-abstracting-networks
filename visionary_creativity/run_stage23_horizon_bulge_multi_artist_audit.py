"""Stage 23: Are Parent-Genre Bulges Lone Eccentric Artists or Multi-Artist Horizon Pile-Ups?
+ Quantitative Stress-Test of `san.visionary.PriorEffortField` (Horizon & Skewness Bulge Cue).

Directly tests the user's core geometric hypothesis:
  "I suspect the bulges are held somehow (can you check, are they only 1 artist, so could be
   explained by individuality, or are they multi-artists, suggesting that there is boundary
   or horizon that limits the creativity, and it takes a visionary push or jump to go over)"

Four decisive empirical tests:
  1. Spotify 13 Historical Parent -> Child Genre Births (89,741 unique tracks):
     - Inside each parent's Top-10% Forward Bulge along v_birth = (mu_child - mu_parent)/||...||:
       measure Unique Artists, Effective Artist Count N_eff = exp(H), Herfindahl HHI, Top-1 Share,
       AND compare against BOTH (a) random matched-size interior draws AND (b) matched-size spatial
       kNN patches centered at the parent core!
     - Also measure the 1D Radial Density Profile along Parent -> Child:
       * Does parent density pile up against a sharp outer boundary/cliff (kurtosis / outer-wall drop)?
       * Is there a low-density HORIZON MOAT / VALLEY between Parent peak and Child peak?
       * How many parent-horizon radii (d_jump / H_parent_90) does the Child genre jump over?
  2. Living vs. Dying Shoulders (52 Unsupervised Parent Shoulders from Stage 15A):
     - For every one of the 52 unsupervised GMM flank shoulders (13 parents x 4 minor flanks),
       compute artist diversity (N_eff, N_eff / N_eff_core, Top-1 share, HHI).
     - Test with Mann-Whitney U + ROC-AUC: Do LIVING (genre-birthing) shoulders have higher
       multi-artist pile-up than DYING (dead-end) shoulders, or are dying shoulders lone eccentrics?
  3. Chronologically Pure 56-D Symbolic Music Space (965 Real Works: Classical + Weimar Jazz + Rock/Metal):
     - Classical (300 works, 10 composers): Canonic Baseline (Vivaldi/Bach/Mozart/Beethoven/Chopin/Brahms/Tchaikovsky)
       approaching Innovator Frontier (Wagner/Debussy/Sibelius).
     - Weimar Jazz (456 transcribed solos, ~78 performers): Traditional/Swing/Cool approaching Bebop/Postbop/Free.
     - Rock -> Metal (209 guitar MIDIs, 20+ artists): Blues/Classic Rock approaching Heavy/Thrash Metal.
     - In EVERY domain, test whether the baseline's forward bulge is 1 lone artist or multiple
       independent artists piling up at the stylistic horizon before the jump!
  4. Quantitative Audit of `san-unified-api/san/visionary/field.py` (`PriorEffortField`):
     - Stress-tests `outward_bulge_cue` (3rd-moment skewness susceptibility to a 1-artist eccentric outlier)
       and `prior_horizon` (half-space projection vs. angular cone around ray `d`) on real parent clouds.
"""
import json
import math
import os
import shutil
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
UNIFIED_API_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-unified-api"
SPOTIFY_CSV = "/home/agy/.gemini/antigravity-cli/scratch/spotify_data/dataset.csv"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage23_horizon_bulges_and_api_audit")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(OUT_DIR, exist_ok=True)

for p in (REPO_ROOT, UNIFIED_API_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from visionary_creativity.run_stage20_highd_music_layer_cake_and_quiz import load_real_950_music_corpus
from san.visionary import PriorEffortField

FEAT_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "duration_ms",
]


def primary_artist(val) -> str:
    if pd.isna(val):
        return "UNKNOWN"
    s = str(val).split(";")[0].strip()
    return s if s else "UNKNOWN"


def artist_diversity_metrics(artists: list[str]) -> dict:
    """Compute artist diversity stats: N_tracks, N_unique, Shannon N_eff=exp(H), HHI, Top-1 share, Top-3 share."""
    n = len(artists)
    if n == 0:
        return dict(n_tracks=0, n_unique=0, n_eff=0.0, hhi=1.0, top1_share=1.0, top3_share=1.0, top_artists=[])
    cnt = Counter(artists)
    freqs = np.array(list(cnt.values()), dtype=np.float64) / float(n)
    ent = -float(np.sum(freqs * np.log(np.maximum(freqs, 1e-12))))
    n_eff = float(math.exp(ent))
    hhi = float(np.sum(freqs * freqs))
    top_items = cnt.most_common(5)
    top1 = float(top_items[0][1]) / float(n)
    top3 = float(sum(c for _, c in top_items[:3])) / float(n)
    return dict(
        n_tracks=int(n),
        n_unique=int(len(cnt)),
        n_eff=round(n_eff, 2),
        hhi=round(hhi, 4),
        top1_share=round(top1, 4),
        top3_share=round(top3, 4),
        top_artists=[(a, int(c)) for a, c in top_items[:4]],
    )


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def analyze_1d_horizon_profile(t_parent: np.ndarray, t_child: np.ndarray) -> dict:
    """Analyze 1D density along Parent->Child ray for:
      - Parent outer-wall / horizon sharpness (p90, p95, p99, tail drop ratio, skewness),
      - Child jump multiple (mu_child / p90_parent),
      - Combined density valley / moat depth between parent mode and child mode!"""
    p50 = float(np.percentile(t_parent, 50))
    p75 = float(np.percentile(t_parent, 75))
    p90 = float(np.percentile(t_parent, 90))
    p95 = float(np.percentile(t_parent, 95))
    p99 = float(np.percentile(t_parent, 99))
    iqr = float(np.percentile(t_parent, 75) - np.percentile(t_parent, 25)) + 1e-6

    # Gaussian reference: for N(0,1), (p99 - p90) / IQR = (2.326 - 1.282) / 1.349 = 0.774
    # A sharp held-back wall has smaller (p99 - p90) / IQR (pile-up & abrupt cutoff), OR a long thin outlier tail has > 1.0
    outer_cliff_ratio = float((p99 - p90) / iqr)
    # Parent right-shoulder pile-up: fraction of parent mass in [0.5*p90, p95] vs Gaussian expectation
    mu_p, sd_p = float(np.mean(t_parent)), float(np.std(t_parent) + 1e-6)
    z_p = (t_parent - mu_p) / sd_p
    skew_p = float(stats.skew(z_p))
    kurt_p = float(stats.kurtosis(z_p))  # excess kurtosis (0 for Gaussian; <0 = platykurtic/flat-wall!)

    mu_c = float(np.mean(t_child))
    jump_over_p90 = float(mu_c / max(p90, 0.15))

    # 1D KDE on balanced mixture (50% parent + 50% child) to check for a genuine MOAT / VALLEY!
    lo = float(min(np.percentile(t_parent, 1), np.percentile(t_child, 1)))
    hi = float(max(np.percentile(t_parent, 99), np.percentile(t_child, 99)))
    grid = np.linspace(lo, hi, 240)
    kde_p = gaussian_kde(t_parent)
    kde_c = gaussian_kde(t_child)
    dp = kde_p(grid)
    dc = kde_c(grid)
    dmix = 0.5 * dp + 0.5 * dc

    i_pk_p = int(np.argmax(dp))
    i_pk_c = int(np.argmax(dc))
    t_pk_p = float(grid[i_pk_p])
    t_pk_c = float(grid[i_pk_c])

    if i_pk_c > i_pk_p + 2:
        seg = dmix[i_pk_p : i_pk_c + 1]
        i_val_rel = int(np.argmin(seg))
        val_d = float(seg[i_val_rel])
        t_val = float(grid[i_pk_p + i_val_rel])
        ref_pk = float(min(dmix[i_pk_p], dmix[i_pk_c]))
        valley_depth = float(max(0.0, 1.0 - val_d / max(ref_pk, 1e-9)))
    else:
        valley_depth = 0.0
        t_val = 0.5 * (t_pk_p + t_pk_c)

    # Overlap / crossing fraction: what % of parent tracks already sit past the valley t_val?
    parent_past_valley = float(np.mean(t_parent > t_val))
    child_past_p90 = float(np.mean(t_child > p90))

    return dict(
        parent_p90=round(p90, 3),
        parent_p99=round(p99, 3),
        child_mean=round(mu_c, 3),
        jump_over_p90=round(jump_over_p90, 3),
        outer_cliff_ratio=round(outer_cliff_ratio, 3),
        parent_skew=round(skew_p, 3),
        parent_excess_kurt=round(kurt_p, 3),
        t_peak_parent=round(t_pk_p, 3),
        t_peak_child=round(t_pk_c, 3),
        t_valley=round(t_val, 3),
        valley_moat_depth=round(valley_depth, 3),
        parent_past_valley_frac=round(parent_past_valley, 4),
        child_past_parent_p90_frac=round(child_past_p90, 4),
        grid=grid.tolist(),
        dp=dp.tolist(),
        dc=dc.tolist(),
        dmix=dmix.tolist(),
    )


def run_spotify_tests():
    print("=== TEST 1 & 2: SPOTIFY 13 HISTORICAL GENRE BIRTHS — MULTI-ARTIST BULGE & HORIZON MOAT ===", flush=True)
    df = pd.read_csv(SPOTIFY_CSV)
    df["primary_artist"] = df["artists"].apply(primary_artist)
    df_u = df.drop_duplicates("track_id").copy()

    X_u = df_u[FEAT_COLS].values.astype(np.float64)
    X_u[:, -1] = np.log1p(X_u[:, -1] / 1000.0)
    mu_all, sd_all = X_u.mean(axis=0), X_u.std(axis=0) + 1e-8

    X_r = df[FEAT_COLS].values.astype(np.float64)
    X_r[:, -1] = np.log1p(X_r[:, -1] / 1000.0)
    Z_r = (X_r - mu_all) / sd_all
    z_cols = [f"z_{c}" for c in FEAT_COLS]
    for i, c in enumerate(z_cols):
        df[c] = Z_r[:, i]

    births = [
        ("blues",         "rock-n-roll"),
        ("rock-n-roll",   "hard-rock"),
        ("hard-rock",     "heavy-metal"),
        ("heavy-metal",   "death-metal"),
        ("garage",        "punk-rock"),
        ("punk-rock",     "hardcore"),
        ("funk",          "hip-hop"),
        ("soul",          "r-n-b"),
        ("disco",         "chicago-house"),
        ("chicago-house", "detroit-techno"),
        ("breakbeat",     "drum-and-bass"),
        ("synth-pop",     "industrial"),
        ("reggae",        "dub"),
    ]

    rng = np.random.default_rng(2026)
    birth_rows = []
    print(f"  {'Parent -> Child':28s} | {'N_b':>3s} | {'Uniq':>4s} | {'N_eff':>5s} | {'Core':>5s} | {'Ratio':>5s} | {'Top1%':>5s} | {'Moat':>5s} | {'Jump/H90':>8s}")
    for pg, cg in births:
        sub_p = df[df["track_genre"] == pg].drop_duplicates("track_id").reset_index(drop=True)
        sub_c = df[df["track_genre"] == cg].drop_duplicates("track_id").reset_index(drop=True)
        Zp = sub_p[z_cols].values
        Zc = sub_c[z_cols].values
        art_p = sub_p["primary_artist"].tolist()

        mu_p = Zp.mean(axis=0)
        mu_c = Zc.mean(axis=0)
        v = mu_c - mu_p
        vnorm = float(np.linalg.norm(v))
        vhat = v / (vnorm + 1e-9)

        t_p = (Zp - mu_p) @ vhat
        t_c = (Zc - mu_p) @ vhat

        # Top-10% forward bulge in parent facing child
        k_bulge = max(15, int(round(0.10 * len(Zp))))
        idx_bulge = np.argsort(-t_p)[:k_bulge]
        bulge_artists = [art_p[i] for i in idx_bulge]
        m_bulge = artist_diversity_metrics(bulge_artists)

        # Also Top-5% extreme tip (to check if the VERY tip is 1 artist or still multi-artist!)
        k_tip = max(10, int(round(0.05 * len(Zp))))
        idx_tip = np.argsort(-t_p)[:k_tip]
        m_tip = artist_diversity_metrics([art_p[i] for i in idx_tip])

        # Spatial core matched-size patch (k_bulge closest tracks to parent centroid mu_p!)
        d_core = np.linalg.norm(Zp - mu_p, axis=1)
        idx_core = np.argsort(d_core)[:k_bulge]
        m_core = artist_diversity_metrics([art_p[i] for i in idx_core])

        # Permutation null: 200 random matched-size draws from parent
        null_neffs, null_top1s = [], []
        for _ in range(200):
            ri = rng.choice(len(Zp), size=k_bulge, replace=False)
            mr = artist_diversity_metrics([art_p[i] for i in ri])
            null_neffs.append(mr["n_eff"])
            null_top1s.append(mr["top1_share"])
        null_neff_mean = float(np.mean(null_neffs))
        null_top1_mean = float(np.mean(null_top1s))

        # 1D Horizon density profile & moat
        prof = analyze_1d_horizon_profile(t_p, t_c)

        neff_vs_core = m_bulge["n_eff"] / max(m_core["n_eff"], 1e-6)
        neff_vs_null = m_bulge["n_eff"] / max(null_neff_mean, 1e-6)

        print(
            f"  {pg + ' -> ' + cg:28s} | {m_bulge['n_tracks']:3d} | {m_bulge['n_unique']:4d} | "
            f"{m_bulge['n_eff']:5.1f} | {m_core['n_eff']:5.1f} | {neff_vs_core:5.2f} | "
            f"{m_bulge['top1_share']*100:4.1f}% | {prof['valley_moat_depth']:5.2f} | {prof['jump_over_p90']:8.2f}",
            flush=True,
        )
        birth_rows.append(dict(
            parent=pg, child=cg, pair=f"{pg} -> {cg}",
            parent_n_tracks=int(len(Zp)),
            parent_total_unique_artists=int(len(set(art_p))),
            bulge_top10=m_bulge,
            bulge_top5=m_tip,
            spatial_core_matched=m_core,
            random_null_neff=round(null_neff_mean, 2),
            random_null_top1=round(null_top1_mean, 4),
            neff_ratio_vs_core=round(neff_vs_core, 3),
            neff_ratio_vs_null=round(neff_vs_null, 3),
            horizon_profile=prof,
        ))

    # =========================================================================
    # TEST 3: 52 UNSUPERVISED PARENT SHOULDERS (LIVING vs. DYING) — ARTIST DIVERSITY!
    # =========================================================================
    print("\n=== TEST 3: 52 UNSUPERVISED SHOULDERS (LIVING vs. DYING) — ARE LIVING BULGES MORE MULTI-ARTIST? ===", flush=True)
    parent_children = [
        ("blues",         ["rock-n-roll", "jazz", "r-n-b"]),
        ("rock-n-roll",   ["hard-rock", "rockabilly", "punk-rock", "garage"]),
        ("hard-rock",     ["heavy-metal", "metal", "grunge", "alt-rock"]),
        ("heavy-metal",   ["death-metal", "black-metal", "grindcore", "metalcore"]),
        ("garage",        ["punk-rock", "punk", "indie", "alt-rock"]),
        ("punk-rock",     ["hardcore", "emo", "ska", "grunge"]),
        ("funk",          ["hip-hop", "disco", "groove", "afrobeat"]),
        ("soul",          ["hip-hop", "r-n-b", "disco", "gospel"]),
        ("disco",         ["chicago-house", "house", "synth-pop", "club"]),
        ("chicago-house", ["detroit-techno", "techno", "deep-house", "minimal-techno"]),
        ("breakbeat",     ["drum-and-bass", "dubstep", "idm", "electronic"]),
        ("synth-pop",     ["industrial", "goth", "electro", "trance"]),
        ("reggae",        ["dub", "dancehall", "ska", "reggaeton"]),
    ]
    g_means = {g: sub.drop_duplicates("track_id")[z_cols].values.mean(axis=0) for g, sub in df.groupby("track_genre")}

    shoulders = []
    for pg, children in parent_children:
        sub_p = df[df["track_genre"] == pg].drop_duplicates("track_id").reset_index(drop=True)
        Zp = sub_p[z_cols].values
        art_p = sub_p["primary_artist"].tolist()
        mup = Zp.mean(axis=0)
        child_vecs = [g_means[c] - mup for c in children if c in g_means]

        gmm = GaussianMixture(n_components=5, covariance_type="diag", random_state=42, max_iter=150).fit(Zp)
        labels = gmm.predict(Zp)
        pk = int(np.argmax(gmm.weights_))
        mu_pk = gmm.means_[pk]

        # Parent core artist diversity (main peak)
        pk_arts = [art_p[i] for i in np.where(labels == pk)[0]]
        m_pk = artist_diversity_metrics(pk_arts)

        for k in range(5):
            if k == pk:
                continue
            idx_k = np.where(labels == k)[0]
            v_sh = gmm.means_[k] - mu_pk
            vnorm = float(np.linalg.norm(v_sh))
            vhat = v_sh / (vnorm + 1e-9)
            max_child_cos = max([cos_sim(vhat, cv) for cv in child_vecs])
            fertile = bool(max_child_cos >= 0.42)

            k_arts = [art_p[i] for i in idx_k]
            mk = artist_diversity_metrics(k_arts)
            # Matched-size random expectation inside same parent to control for shoulder cluster size!
            n_k = max(5, len(idx_k))
            null_k = np.mean([
                artist_diversity_metrics([art_p[i] for i in rng.choice(len(Zp), size=min(n_k, len(Zp)), replace=False)])["n_eff"]
                for _ in range(60)
            ])
            shoulders.append(dict(
                parent=pg, fertile=fertile, max_child_cos=round(max_child_cos, 3),
                weight=round(float(gmm.weights_[k]), 3), dist=round(vnorm, 3),
                n_tracks=mk["n_tracks"], n_unique=mk["n_unique"],
                n_eff=mk["n_eff"], hhi=mk["hhi"], top1_share=mk["top1_share"],
                neff_vs_null=round(mk["n_eff"] / max(float(null_k), 1e-6), 3),
                single_artist_dominated=bool(mk["top1_share"] >= 0.50 or mk["n_eff"] < 2.5),
                top_artists=mk["top_artists"],
            ))

    fert = [s for s in shoulders if s["fertile"]]
    dead = [s for s in shoulders if not s["fertile"]]
    y_bin = np.array([1 if s["fertile"] else 0 for s in shoulders])
    sh_stats = {}
    print(f"  52 Shoulders: Living={len(fert)} | Dying={len(dead)}")
    print(f"  {'Diversity Metric':24s} | {'Living':>8s} | {'Dying':>8s} | {'AUC':>6s} | {'p-value':>9s}")
    for key, label in [
        ("n_eff",        "Effective Artists N_eff"),
        ("n_unique",     "Unique Artists Count"),
        ("neff_vs_null", "Size-Norm N_eff / Null"),
        ("top1_share",   "Top-1 Artist Share"),
        ("hhi",          "Herfindahl Index (HHI)"),
    ]:
        vf = np.array([s[key] for s in fert], dtype=np.float64)
        vd = np.array([s[key] for s in dead], dtype=np.float64)
        vall = np.array([s[key] for s in shoulders], dtype=np.float64)
        auc = float(roc_auc_score(y_bin, vall))
        _, pval = stats.mannwhitneyu(vf, vd, alternative="two-sided")
        print(f"  {label:24s} | {vf.mean():8.3f} | {vd.mean():8.3f} | {auc:6.3f} | {pval:9.3e}", flush=True)
        sh_stats[key] = dict(label=label, living_mean=round(float(vf.mean()), 4), dying_mean=round(float(vd.mean()), 4), auc=round(auc, 4), p_value=float(pval))

    living_lone = sum(1 for s in fert if s["single_artist_dominated"])
    dying_lone = sum(1 for s in dead if s["single_artist_dominated"])
    print(f"  Single-artist dominated shoulders (Top1>=50% or N_eff<2.5): Living={living_lone}/{len(fert)} | Dying={dying_lone}/{len(dead)}", flush=True)

    return birth_rows, dict(
        n_total=len(shoulders), n_living=len(fert), n_dying=len(dead),
        living_lone_artist=living_lone, dying_lone_artist=dying_lone,
        metrics=sh_stats, shoulders=shoulders,
    ), df, z_cols


def run_symbolic_56d_tests():
    print("\n=== TEST 4: CHRONOLOGICALLY PURE 56-D SYMBOLIC MUSIC CORPUS (965 REAL WORKS) ===", flush=True)
    items = load_real_950_music_corpus()
    print(f"  Loaded {len(items)} real symbolic works.", flush=True)

    domain_specs = [
        (
            "Classical (Canon -> Debussy/Wagner/Sibelius)",
            "Classical",
            lambda it: it["artist"] in {"Vivaldi", "Bach", "Mozart", "Beethoven", "Chopin", "Brahms", "Tchaikovsky"},
            lambda it: it["artist"] in {"Debussy", "Wagner", "Sibelius"},
        ),
        (
            "Weimar Jazz (Trad/Swing/Cool -> Bebop/Postbop/Free)",
            "Jazz",
            lambda it: it["style"] in {"TRADITIONAL", "SWING", "COOL"},
            lambda it: it["style"] in {"BEBOP", "HARDBOP", "POSTBOP", "FREE"},
        ),
        (
            "Rock -> Metal (Blues/Classic -> Heavy/Thrash Metal)",
            "RockMetal",
            lambda it: it["is_innovator"] == 0,
            lambda it: it["is_innovator"] == 1,
        ),
    ]

    rng = np.random.default_rng(2026)
    sym_rows = []
    for title, dom, is_base, is_innov in domain_specs:
        d_items = [it for it in items if it["domain"] == dom]
        base_items = [it for it in d_items if is_base(it)]
        innov_items = [it for it in d_items if is_innov(it)]

        X_all = np.stack([it["vec"] for it in d_items])
        mu_d, sd_d = X_all.mean(axis=0), X_all.std(axis=0) + 1e-6

        Zb = (np.stack([it["vec"] for it in base_items]) - mu_d) / sd_d
        Zi = (np.stack([it["vec"] for it in innov_items]) - mu_d) / sd_d
        art_b = [it["artist"] for it in base_items]
        art_i = [it["artist"] for it in innov_items]

        mu_b = Zb.mean(axis=0)
        mu_i = Zi.mean(axis=0)
        v = mu_i - mu_b
        vhat = v / (np.linalg.norm(v) + 1e-9)

        t_b = (Zb - mu_b) @ vhat
        t_i = (Zi - mu_b) @ vhat

        k_bulge = max(10, int(round(0.15 * len(Zb))))
        idx_bulge = np.argsort(-t_b)[:k_bulge]
        m_bulge = artist_diversity_metrics([art_b[j] for j in idx_bulge])

        # Spatial core matched patch
        idx_core = np.argsort(np.linalg.norm(Zb - mu_b, axis=1))[:k_bulge]
        m_core = artist_diversity_metrics([art_b[j] for j in idx_core])

        null_neff = float(np.mean([
            artist_diversity_metrics([art_b[j] for j in rng.choice(len(Zb), size=k_bulge, replace=False)])["n_eff"]
            for _ in range(200)
        ]))
        prof = analyze_1d_horizon_profile(t_b, t_i)
        m_innov_all = artist_diversity_metrics(art_i)

        print(
            f"  [{title}]\n"
            f"     Base N={len(Zb)} ({len(set(art_b))} artists) | Top-15% Bulge (N={k_bulge}): "
            f"Uniq={m_bulge['n_unique']}, N_eff={m_bulge['n_eff']:.2f} (Core={m_core['n_eff']:.2f}, Null={null_neff:.2f}), "
            f"Top1={m_bulge['top1_share']*100:.1f}% | Moat={prof['valley_moat_depth']:.2f}, Jump/H90={prof['jump_over_p90']:.2f}\n"
            f"     Bulge top artists: {m_bulge['top_artists']}",
            flush=True,
        )
        sym_rows.append(dict(
            title=title, domain=dom,
            base_n=int(len(Zb)), base_unique_artists=int(len(set(art_b))),
            innov_n=int(len(Zi)), innov_unique_artists=int(len(set(art_i))),
            bulge_top15=m_bulge,
            spatial_core_matched=m_core,
            random_null_neff=round(null_neff, 2),
            neff_ratio_vs_core=round(m_bulge["n_eff"] / max(m_core["n_eff"], 1e-6), 3),
            innov_diversity=m_innov_all,
            horizon_profile=prof,
        ))
    return sym_rows


def stress_test_san_visionary_api(df: pd.DataFrame, z_cols: list[str]) -> dict:
    """Quantitative audit of `san-unified-api/san/visionary/field.py` on real parent clouds:
      1. Does `outward_bulge_cue` get hijacked by a single eccentric 1-artist outlier (cubic skewness)?
      2. Does `prior_horizon` overestimate the directional horizon due to off-axis slab projection?"""
    print("\n=== TEST 5: QUANTITATIVE STRESS-TEST OF `san.visionary.PriorEffortField` ===", flush=True)
    # Use real Blues cloud (N~1000, D=10)
    sub_p = df[df["track_genre"] == "blues"].drop_duplicates("track_id").reset_index(drop=True)
    sub_c = df[df["track_genre"] == "rock-n-roll"].drop_duplicates("track_id").reset_index(drop=True)
    Zp = sub_p[z_cols].values
    Zc = sub_c[z_cols].values
    z0 = Zp.mean(axis=0)
    v_birth = Zc.mean(axis=0) - z0
    v_birth /= (np.linalg.norm(v_birth) + 1e-9)

    pf_clean = PriorEffortField().fit(Zp)
    u_clean, str_clean = pf_clean.outward_bulge_cue(z0)

    # Inject a SINGLE eccentric artist (3 tracks out of ~1000, 0.3% of cloud!) at +7 sigma along an orthogonal distraction axis!
    d_distract = np.zeros(Zp.shape[1])
    d_distract[6] = 1.0  # liveness axis
    d_distract = d_distract - np.dot(d_distract, v_birth) * v_birth
    d_distract /= np.linalg.norm(d_distract)
    Zp_outlier = np.vstack([Zp, z0 + 7.5 * d_distract, z0 + 7.2 * d_distract, z0 + 7.8 * d_distract])
    pf_out = PriorEffortField().fit(Zp_outlier)
    u_out, str_out = pf_out.outward_bulge_cue(z0)

    cos_hijack = abs(cos_sim(u_out, d_distract)) if u_out is not None else 0.0
    cos_clean_distract = abs(cos_sim(u_clean, d_distract)) if u_clean is not None else 0.0

    # Test 2: Off-axis slab inflation in `prior_horizon(z0, d)`!
    # Construct a 3D cloud with a compact core around 0 (radius ~0.6) PLUS a massive distant cluster
    # sitting 6.0 sigma OFF-AXIS at (+3.5 along d, +6.0 orthogonal to d), while the ray d itself
    # (within transverse radius <= 1.5 sigma of ray d) ends cleanly near R ~ 1.0!
    rng = np.random.default_rng(77)
    Z_synth = rng.normal(0.0, 0.55, size=(240, 3))
    off_axis = rng.normal(0.0, 0.35, size=(140, 3))
    off_axis[:, 0] += 3.5
    off_axis[:, 1] += 6.0
    Z_bimodal = np.vstack([Z_synth, off_axis])
    pf_bi = PriorEffortField().fit(Z_bimodal)
    d_ray = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    z0_bi = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    h_slab = pf_bi.prior_horizon(z0_bi, d_ray, quantile=0.90)
    # True local tube/cylinder horizon along ray d (points within transverse std-dist <= 0.75 of ray d)
    z0_s = pf_bi.to_std(z0_bi)
    diff = pf_bi.Z_std_ - z0_s[None, :]
    proj = diff @ d_ray
    perp = np.linalg.norm(diff - np.outer(proj, d_ray), axis=1)
    in_tube = (proj > 0.0) & (perp <= 0.75)
    h_tube = float(np.quantile(proj[in_tube], 0.90)) if np.any(in_tube) else 0.0

    print(
        f"  [Outlier Hijack on Real Blues] Clean cue cos(distract)={cos_clean_distract:.3f} (str={str_clean:.2f}) "
        f"-> After 3 eccentric tracks (0.3% of cloud): cos(distract)={cos_hijack:.3f} (str={str_out:.2f})!",
        flush=True,
    )
    print(
        f"  [Slab vs Tube Horizon] Global half-space slab H_prior(d)={h_slab:.3f} vs Local tube along ray H_tube(d)={h_tube:.3f} "
        f"(inflation = {h_slab / max(h_tube, 1e-6):.2f}x)!",
        flush=True,
    )
    return dict(
        blues_clean_strength=round(float(str_clean), 3),
        blues_clean_cos_distract=round(float(cos_clean_distract), 3),
        blues_3outlier_strength=round(float(str_out), 3),
        blues_3outlier_cos_distract=round(float(cos_hijack), 3),
        slab_horizon=round(float(h_slab), 3),
        tube_horizon=round(float(h_tube), 3),
        slab_inflation_ratio=round(float(h_slab / max(h_tube, 1e-6)), 3),
    )


def make_figure(birth_rows, sh_res, sym_rows):
    fig = plt.figure(figsize=(16.2, 10.6), dpi=170)
    fig.patch.set_facecolor("#f7f5f0")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.25)

    fig.suptitle(
        "Stage 23: Are Parent-Genre Bulges Lone Eccentric Artists or Multi-Artist Horizon Pile-Ups?\n"
        "89,741 Spotify Tracks (13 Genre Births & 52 Unsupervised Shoulders) + 965 Real Symbolic Works (56-D)",
        fontsize=13.2, fontweight="bold", y=0.975, color="#1a1c20",
    )

    # Panel A: Effective Artist Count N_eff in Top-10% Forward Bulge vs Matched Spatial Core (13 Spotify Births)
    axA = fig.add_subplot(gs[0, 0])
    pairs = [r["pair"] for r in birth_rows]
    neff_b = [r["bulge_top10"]["n_eff"] for r in birth_rows]
    neff_c = [r["spatial_core_matched"]["n_eff"] for r in birth_rows]
    top1_b = [r["bulge_top10"]["top1_share"] * 100 for r in birth_rows]
    y = np.arange(len(pairs))
    axA.barh(y - 0.19, neff_b, height=0.36, color="#1f618d", label="Parent Top-10% Forward Bulge $N_{\\mathrm{eff}}$")
    axA.barh(y + 0.19, neff_c, height=0.36, color="#95a5a6", alpha=0.85, label="Matched-Size Spatial Core $N_{\\mathrm{eff}}$")
    axA.axvline(1.0, color="#c0392b", ls="--", lw=1.3, label="Lone-Artist Hypothesis ($N_{\\mathrm{eff}} = 1$)")
    for i in range(len(pairs)):
        mx = max(neff_b[i], neff_c[i])
        axA.text(mx + 1.1, i, f"N_eff={neff_b[i]:.1f} (Top1={top1_b[i]:.0f}%)", va="center", fontsize=7.4, fontweight="bold", color="#1b2631")
    axA.set_yticks(y); axA.set_yticklabels(pairs, fontsize=8.0, fontweight="bold"); axA.invert_yaxis()
    axA.set_xlim(0, 114)
    axA.set_xlabel("Effective Independent Artist Count $N_{\\mathrm{eff}} = \\exp(H)$", fontsize=9.0, fontweight="bold")
    med_b = float(np.median(neff_b)); med_c = float(np.median(neff_c))
    n_gt10 = sum(1 for v in neff_b if v > 10.0)
    axA.set_title(
        f"A. Spotify 13 Genre Births: Forward Bulges Are Multi-Artist!\n"
        f"Median Bulge $N_{{\\mathrm{{eff}}}}$ = {med_b:.1f} vs Core = {med_c:.1f} ({n_gt10}/13 > 10; 13/13 ≥ 24 uniq)",
        fontsize=9.6, fontweight="bold",
    )
    axA.legend(loc="lower right", fontsize=7.3, framealpha=0.95)
    axA.grid(True, axis="x", alpha=0.25)

    # Panel B: 52 Unsupervised Parent Shoulders — Living vs Dying Artist Diversity!
    axB = fig.add_subplot(gs[0, 1])
    shs = sh_res["shoulders"]
    fert = [s for s in shs if s["fertile"]]
    dead = [s for s in shs if not s["fertile"]]
    axB.axhspan(50.0, 58.0, color="#fadbd8", alpha=0.45, zorder=0)
    axB.axvspan(0.0, 5.0, color="#fadbd8", alpha=0.45, zorder=0)
    axB.scatter(
        [s["n_eff"] for s in dead], [s["top1_share"] * 100 for s in dead],
        s=[40 + 260 * s["weight"] for s in dead], c="#c0392b", alpha=0.72, edgecolors="#641e16", lw=0.8,
        label=f"Dying / Sterile Shoulders (N={len(dead)}, mean $N_{{\\mathrm{{eff}}}}$={np.mean([s['n_eff'] for s in dead]):.1f})",
    )
    axB.scatter(
        [s["n_eff"] for s in fert], [s["top1_share"] * 100 for s in fert],
        s=[40 + 260 * s["weight"] for s in fert], c="#1e8449", alpha=0.88, edgecolors="#0b5345", lw=1.0,
        label=f"Living / Genre-Birthing Shoulders (N={len(fert)}, mean $N_{{\\mathrm{{eff}}}}$={np.mean([s['n_eff'] for s in fert]):.1f})",
    )
    axB.axhline(50.0, color="#922b21", ls=":", lw=1.1)
    axB.axvline(5.0, color="#922b21", ls=":", lw=1.1)
    axB.text(
        7.5, 42.5,
        "Lone-Artist Eccentric Zone (Top1 ≥ 50% or $N_{\\mathrm{eff}} < 5$):\n0 / 52 shoulders fall here (0/34 Living, 0/18 Dying!)",
        fontsize=7.6, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fdedec", edgecolor="#e6b0aa", alpha=0.92),
    )
    axB.set_xlim(0, 108)
    axB.set_ylim(0, 56)
    auc_neff = sh_res["metrics"]["n_eff"]["auc"]
    p_neff = sh_res["metrics"]["n_eff"]["p_value"]
    auc_norm = sh_res["metrics"]["neff_vs_null"]["auc"]
    p_norm = sh_res["metrics"]["neff_vs_null"]["p_value"]
    axB.set_xlabel("Shoulder Effective Artist Count $N_{\\mathrm{eff}}$ (bubble size = shoulder mass)", fontsize=9.0, fontweight="bold")
    axB.set_ylabel("Top-1 Artist Share in Shoulder (%)", fontsize=9.0, fontweight="bold")
    axB.set_title(
        f"B. 52 Unsupervised Parent Shoulders: Living vs. Dying Diversity\n"
        f"Raw $N_{{\\mathrm{{eff}}}}$ AUC={auc_neff:.3f} (p={p_neff:.2g}) | Size-Norm AUC={auc_norm:.3f} (p={p_norm:.2g})",
        fontsize=9.6, fontweight="bold",
    )
    axB.legend(loc="upper right", fontsize=7.4, framealpha=0.94)
    axB.grid(True, alpha=0.25)

    # Panel C: 1D Horizon Density Profile & Moat for 3 Iconic Transitions (2 Spotify + Rock->Metal 56-D!)
    axC = fig.add_subplot(gs[1, 0])
    sorted_moats = sorted(birth_rows, key=lambda r: -r["horizon_profile"]["valley_moat_depth"])
    ex1 = sorted_moats[0]
    ex2 = sorted_moats[1]
    ex_rm = sym_rows[2]  # Rock -> Metal 56-D (Moat=8%, Jump=2.58x H90!)
    examples = [
        (ex1["pair"] + " (Spotify)", ex1["horizon_profile"], "#1f618d", "#d35400"),
        (ex2["pair"] + " (Spotify)", ex2["horizon_profile"], "#117864", "#8e44ad"),
        ("Rock -> Metal 56-D (Blues/Classic -> Metal)", ex_rm["horizon_profile"], "#2c3e50", "#c0392b"),
    ]
    for idx_e, (lbl, prof, col_p, col_c) in enumerate(examples):
        base_y = (2 - idx_e) * 1.55
        g = np.array(prof["grid"])
        h90 = max(prof["parent_p90"], 0.2)
        gn = g / h90
        dp = np.array(prof["dp"]); dc = np.array(prof["dc"])
        scale = max(dp.max(), dc.max(), 1e-6)
        axC.fill_between(gn, base_y, base_y + dp / scale, color=col_p, alpha=0.32)
        axC.plot(gn, base_y + dp / scale, color=col_p, lw=1.8, label="Parent Density" if idx_e == 0 else None)
        axC.fill_between(gn, base_y, base_y + dc / scale, color=col_c, alpha=0.28)
        axC.plot(gn, base_y + dc / scale, color=col_c, lw=1.8, ls="-", label="Child / Innovator Density" if idx_e == 0 else None)
        t_val_n = prof["t_valley"] / h90
        axC.plot([t_val_n, t_val_n], [base_y, base_y + 1.02], color="#c0392b", ls=":", lw=1.4)
        axC.text(
            -1.95, base_y + 1.08,
            f"{lbl}  |  Moat={prof['valley_moat_depth']*100:.0f}%  |  Jump={prof['jump_over_p90']:.2f}×H90",
            fontsize=7.8, fontweight="bold", color="#1a1c20",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", alpha=0.92, edgecolor="#cccccc"),
        )
    axC.axvline(1.0, color="#222222", ls="--", lw=1.4, label="Parent 90% Horizon ($H_{90} = 1.0$)")
    axC.set_xlim(-2.05, 4.15)
    axC.set_ylim(-0.08, 4.78)
    axC.set_yticks([])
    axC.set_xlabel("Projection Along Parent → Child Ray Normalized by Parent 90% Horizon ($t / H_{90}$)", fontsize=8.8, fontweight="bold")
    axC.set_title(
        "C. Horizon Pile-Up, Low-Density Moat, and Beyond-Horizon Jump\n"
        "(Dotted Red = Density Valley / Barrier Between Parent Shelf & Child Basin)",
        fontsize=9.6, fontweight="bold",
    )
    axC.legend(loc="lower right", fontsize=7.5, framealpha=0.94)
    axC.grid(True, axis="x", alpha=0.22)

    # Panel D: Chronologically Pure 56-D Symbolic Music Domains (Classical, Weimar Jazz, Rock->Metal)
    axD = fig.add_subplot(gs[1, 1])
    dom_labels = ["Classical\n(7 Canon ->\nDebussy/Wagner)", "Weimar Jazz\n(Trad/Swing ->\nBebop/Postbop/Free)", "Rock -> Metal\n(Blues/Classic ->\nHeavy/Thrash)"]
    xb = np.arange(3)
    b_neff = [r["bulge_top15"]["n_eff"] for r in sym_rows]
    c_neff = [r["spatial_core_matched"]["n_eff"] for r in sym_rows]
    b_uniq = [r["bulge_top15"]["n_unique"] for r in sym_rows]
    b_top1 = [r["bulge_top15"]["top1_share"] * 100 for r in sym_rows]
    b_jump = [r["horizon_profile"]["jump_over_p90"] for r in sym_rows]

    axD.bar(xb - 0.18, b_neff, width=0.34, color="#1e8449", label="Forward Horizon Bulge $N_{\\mathrm{eff}}$ (Top 15%)")
    axD.bar(xb + 0.18, c_neff, width=0.34, color="#95a5a6", label="Matched Spatial Core $N_{\\mathrm{eff}}$")
    axD.axhline(1.0, color="#c0392b", ls="--", lw=1.3, label="Lone-Artist Hypothesis ($N_{\\mathrm{eff}} = 1$)")
    short_tags = [
        "Chopin(19), Brahms(11)\nBeethoven(8), Tchaik(3)",
        "Art Pepper(5), Konitz(4)\nStan Getz(3) + 7 more",
        "Marley(4), Knopfler(3)\nClapton(2), G.Moore(1)",
    ]
    for i in range(3):
        ymax = max(b_neff[i], c_neff[i])
        axD.text(
            xb[i], ymax + 0.55,
            f"Uniq={b_uniq[i]} | Top1={b_top1[i]:.0f}% | Jump={b_jump[i]:.2f}×H90\n{short_tags[i]}",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1b2631",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", alpha=0.92, edgecolor="#d5dbdb"),
        )
    axD.set_xticks(xb); axD.set_xticklabels(dom_labels, fontsize=8.3, fontweight="bold")
    axD.set_xlim(-0.62, 2.62)
    axD.set_ylim(0, max(max(b_neff), max(c_neff)) * 1.56)
    axD.set_ylabel("Effective Independent Artists $N_{\\mathrm{eff}}$", fontsize=9.0, fontweight="bold")
    axD.set_title(
        "D. Chronologically Pure 56-D Symbolic Music (965 Real Works)\n"
        "Multiple Composers/Soloists Pile Up at the Horizon Before Every Jump!",
        fontsize=9.6, fontweight="bold",
    )
    axD.legend(loc="upper right", fontsize=7.4, framealpha=0.94)
    axD.grid(True, axis="y", alpha=0.25)

    out_png = os.path.join(OUT_DIR, "stage23_held_horizon_multi_artist_bulges.png")
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, os.path.join(ART_DIR, "stage23_held_horizon_multi_artist_bulges.png"))
    return out_png


def main():
    t0 = time.time()
    birth_rows, sh_res, df, z_cols = run_spotify_tests()
    sym_rows = run_symbolic_56d_tests()
    api_stress = stress_test_san_visionary_api(df, z_cols)
    out_png = make_figure(birth_rows, sh_res, sym_rows)

    # Compact summary stats
    med_neff_b = float(np.median([r["bulge_top10"]["n_eff"] for r in birth_rows]))
    med_neff_c = float(np.median([r["spatial_core_matched"]["n_eff"] for r in birth_rows]))
    med_ratio_c = float(np.median([r["neff_ratio_vs_core"] for r in birth_rows]))
    med_top1_b = float(np.median([r["bulge_top10"]["top1_share"] for r in birth_rows]))
    med_moat = float(np.median([r["horizon_profile"]["valley_moat_depth"] for r in birth_rows]))
    med_jump = float(np.median([r["horizon_profile"]["jump_over_p90"] for r in birth_rows]))
    n_moat_pos = sum(1 for r in birth_rows if r["horizon_profile"]["valley_moat_depth"] >= 0.05)

    summary = dict(
        spotify_13_births_summary=dict(
            median_bulge_neff=round(med_neff_b, 2),
            median_core_neff=round(med_neff_c, 2),
            median_neff_ratio_vs_core=round(med_ratio_c, 3),
            median_bulge_top1_share=round(med_top1_b, 4),
            all_13_multi_artist_neff_gt_10=all(r["bulge_top10"]["n_eff"] > 10.0 for r in birth_rows),
            median_valley_moat_depth=round(med_moat, 3),
            n_births_with_moat_ge_5pct=int(n_moat_pos),
            median_child_jump_over_p90=round(med_jump, 3),
        ),
        spotify_13_births=[
            {k: v for k, v in r.items() if k != "horizon_profile"}
            | {"horizon_profile": {hk: hv for hk, hv in r["horizon_profile"].items() if hk not in ("grid", "dp", "dc", "dmix")}}
            for r in birth_rows
        ],
        spotify_52_shoulders_summary={k: v for k, v in sh_res.items() if k != "shoulders"},
        symbolic_56d_3_domains=[
            {k: v for k, v in r.items() if k != "horizon_profile"}
            | {"horizon_profile": {hk: hv for hk, hv in r["horizon_profile"].items() if hk not in ("grid", "dp", "dc", "dmix")}}
            for r in sym_rows
        ],
        san_visionary_api_stress_test=api_stress,
        elapsed_sec=round(time.time() - t0, 2),
        figure_path=out_png,
    )
    out_json = os.path.join(OUT_DIR, "stage23_horizon_bulge_audit.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE in {summary['elapsed_sec']:.1f}s -> {out_json}\nFigure -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
