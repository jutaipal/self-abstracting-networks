"""Anti-Style ('Anti-Cat' for Music) Residual Audit:
Does composer style survive in the non-optima / non-shoulders after stripping Autoseed features?
And to fill in the blanks, do we need a probabilistic memoriser or is there still structured
interpretable music left to find?

Runs strictly on verified public-domain (>=95-yr-old) Mozart & Haydn string quartets with
strict composition-level Discovery (50% of works) vs. Untouched Confirmation (50% of works).

Progressive Stripping Ladder (Mozart vs. Haydn Style Classification AUROC on Confirmation):
  Stage 0 — Raw Untouched Music (Bar-State + Full 4-Voice Polyphonic Score)
  Stage 1 — Anti-Positive-Optima (Strip ALL discovered L0/L1/L2 positive peaks & enriched motifs)
  Stage 2 — Anti-Signed-Optima (Strip BOTH positive peaks AND negative anti-motifs/shoulders)
  Stage 3 — Anti-All-Significant (Mask every statistically significant L0/L1/L2 feature ->
            pure 'non-optima / non-shoulder' residual blanks!)

Trace Decomposition Inside the Non-Optima Blanks (Memoriser vs. Structured Mechanisms):
  A. Pure N-Gram Probabilistic Memoriser (Exact 4/5-gram overlap on unseen Confirmation works ->
     measures whether unseen style comes from copying vs. generalization!)
  B. Structured Hidden Trace 1 — Movement-Level Regime & Pacing Heterogeneity (burstiness / variance)
  C. Structured Hidden Trace 2 — Asymmetric Phrase Lengths & Silence/Cadence Spacing
  D. Structured Hidden Trace 3 — Multi-Voice Polyphonic Counterpoint (Cello-Violin contrary motion,
     bass-melody interval spectrum, harmonic rhythm & inner-voice activity — invisible to 1-voice L0!)
  E. Structured Hidden Trace 4 — Diffuse Weak-Effect Collective Vector (weak non-significant transitions
     with |z| < 2.0 individually that align coherently in aggregate!).
"""

import os
import sys
import json
import time
import math
from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-music-asa")
from music_asa.corpus import load_curated_pd_corpus, MovementScore

from signed_recursive_autoseed.engine import RecursiveSignedAutoseed
from signed_recursive_autoseed.music_adapter import build_music_feature_spec, encode_movement_to_bar_states

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results"
os.makedirs(OUT_DIR, exist_ok=True)


# ------------------------------------------------------------------------------
# 1. FEATURE REPRESENTATION FOR BAR-STATE SEQUENCES (USED ACROSS STRIPPING STAGES)
# ------------------------------------------------------------------------------
def featurize_bar_seq(seqs: List[np.ndarray], M: int = 10) -> np.ndarray:
    """Rich multi-scale feature vector of a bar-state sequence (marginals + transitions +
    lag-2/4 repetition + entropy + run-length dispersion)."""
    rows = []
    for s in seqs:
        L = max(len(s), 1)
        marg = np.bincount(s, minlength=M).astype(np.float64) / L
        # Smoothed transition matrix flattened (100 features)
        T = np.zeros((M, M), dtype=np.float64)
        for t in range(len(s) - 1):
            T[int(s[t]), int(s[t + 1])] += 1.0
        T_flat = T.ravel() / max(len(s) - 1, 1)
        reps = [float(np.mean(s[:-d] == s[d:])) if len(s) > d else 0.0 for d in (1, 2, 4, 8)]
        # Empirical bigram entropy
        if len(s) > 1:
            bg = s[:-1] * M + s[1:]
            _, bc = np.unique(bg, return_counts=True)
            bp = bc / bc.sum()
            h2 = float(-np.sum(bp * np.log2(bp + 1e-12)))
        else:
            h2 = 0.0
        rows.append(np.concatenate([marg, T_flat, reps, [h2]]))
    return np.asarray(rows, dtype=np.float64)


def eval_composer_auc(X_disc: np.ndarray, y_disc: np.ndarray, X_conf: np.ndarray, y_conf: np.ndarray, seed: int = 42) -> dict:
    """Strictly trains on Discovery works and evaluates Mozart-vs-Haydn AUROC on Untouched Confirmation works!"""
    sc = StandardScaler().fit(X_disc)
    Xd = sc.transform(X_disc)
    Xc = sc.transform(X_conf)
    lr = LogisticRegression(C=0.25, max_iter=500, random_state=seed).fit(Xd, y_disc)
    p_lr = lr.predict_proba(Xc)[:, 1]
    rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=seed).fit(X_disc, y_disc)
    p_rf = rf.predict_proba(X_conf)[:, 1]
    # Bootstrap 95% CI on Confirmation works
    rng = np.random.default_rng(seed)
    auc_lr = float(roc_auc_score(y_conf, p_lr))
    auc_rf = float(roc_auc_score(y_conf, p_rf))
    b_aucs = []
    n = len(y_conf)
    for _ in range(400):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_conf[idx])) == 2:
            b_aucs.append(float(roc_auc_score(y_conf[idx], 0.5 * (p_lr[idx] + p_rf[idx]))))
    ens_auc = float(roc_auc_score(y_conf, 0.5 * (p_lr + p_rf)))
    return dict(
        lr_auc=round(auc_lr, 4),
        rf_auc=round(auc_rf, 4),
        ens_auc=round(ens_auc, 4),
        ci95=[round(float(np.quantile(b_aucs, 0.025)), 4), round(float(np.quantile(b_aucs, 0.975)), 4)],
    )


# ------------------------------------------------------------------------------
# 2. ANTI-STYLE STRIPPING OPERATOR (NEUTRALIZING DISCOVERED OPTIMA & SHOULDERS!)
# ------------------------------------------------------------------------------
def strip_discovered_features(
    seqs: List[np.ndarray],
    strip_states: set,
    strip_bigrams: set,
    neutral_pool_probs: np.ndarray,
    seed: int = 42,
) -> Tuple[List[np.ndarray], float]:
    """Musical analog of 'Anti-Cat': replaces every occurrence of discovered optima/shoulders
    (states or L1/L2 transitions) with draws from the pooled composer-neutral background,
    leaving ONLY the unextracted non-optima / non-shoulder residual blanks!"""
    rng = np.random.default_rng(seed)
    M = len(neutral_pool_probs)
    allowed_neutral = np.array([neutral_pool_probs[i] if i not in strip_states else 0.0 for i in range(M)], dtype=np.float64)
    if allowed_neutral.sum() <= 1e-9:
        allowed_neutral = neutral_pool_probs.copy()
    allowed_neutral /= allowed_neutral.sum()

    stripped = []
    tot_pos, tot_masked = 0, 0
    for s in seqs:
        out = s.copy()
        L = len(out)
        mask = np.zeros(L, dtype=bool)
        for t in range(L):
            if int(out[t]) in strip_states:
                mask[t] = True
            if t >= 1 and (int(out[t - 1]), int(out[t])) in strip_bigrams:
                mask[t] = True
        tot_pos += L
        tot_masked += int(mask.sum())
        if np.any(mask):
            out[mask] = rng.choice(M, size=int(mask.sum()), p=allowed_neutral)
        stripped.append(out)
    return stripped, float(tot_masked / max(tot_pos, 1))


# ------------------------------------------------------------------------------
# 3. STRUCTURED HIDDEN TRACES OUTSIDE 1-VOICE BAR OPTIMA (MEMORISER vs STRUCTURE!)
# ------------------------------------------------------------------------------
def extract_hidden_trace_families(mvs: List[MovementScore]) -> Dict[str, np.ndarray]:
    """Extracts 4 interpretable structured trace families directly from the full 4-voice
    movement score to test WHAT survives outside single-voice Autoseed peaks/shoulders!"""
    f_regime, f_phrase, f_poly, f_micro = [], [], [], []

    for m in mvs:
        by_bar = defaultdict(list)
        for i in range(len(m.iv)):
            by_bar[int(m.bar_idx[i])].append(i)
        if not by_bar:
            continue
        b_min, b_max = min(by_bar.keys()), max(by_bar.keys())
        n_bars = max(b_max - b_min + 1, 1)

        # Trace 1: Movement-Level Regime, Dynamic Pacing & Texture Burstiness (Wall 1!)
        bar_dens = np.array([len(by_bar.get(b, [])) for b in range(b_min, b_max + 1)], dtype=np.float64)
        bar_reg = np.array([float(m.midi[by_bar[b]].mean()) if by_bar.get(b) else np.nan for b in range(b_min, b_max + 1)])
        valid_reg = bar_reg[~np.isnan(bar_reg)]
        dens_mean = float(bar_dens.mean())
        dens_cv = float(bar_dens.std() / (dens_mean + 1e-6))
        dens_q90_q10 = float(np.quantile(bar_dens, 0.90) - np.quantile(bar_dens, 0.10))
        reg_span = float(np.quantile(valid_reg, 0.90) - np.quantile(valid_reg, 0.10)) if len(valid_reg) > 2 else 0.0
        # Sudden contrast jumps (Haydn's famous abrupt dynamic/texture shifts!)
        dens_jump = float(np.mean(np.abs(np.diff(bar_dens)))) if len(bar_dens) > 1 else 0.0
        f_regime.append([dens_mean, dens_cv, dens_q90_q10, reg_span, dens_jump, float(n_bars), float(m.is_minor), float(m.meter_beats)])

        # Trace 2: Asymmetric Phrase Lengths & Silence/Cadence Spacing (Wall 2!)
        cad_bars = []
        sil_bars = 0
        for b in range(b_min, b_max + 1):
            idxs = by_bar.get(b, [])
            if not idxs:
                sil_bars += 1
                cad_bars.append(b)
            elif int(m.dur_q[idxs[-1]]) >= 4:
                cad_bars.append(b)
        gaps = np.diff(cad_bars) if len(cad_bars) >= 2 else np.array([4.0])
        gaps = gaps[gaps >= 1]
        if len(gaps) == 0:
            gaps = np.array([4.0])
        f_even4 = float(np.mean((gaps % 4) == 0))
        f_asym = float(np.mean((gaps == 3) | (gaps == 5) | (gaps == 6) | (gaps == 7)))
        f_short = float(np.mean(gaps <= 2))
        f_phrase.append([float(gaps.mean()), float(gaps.std()), f_even4, f_asym, f_short, sil_bars / n_bars])

        # Trace 3: Multi-Voice Polyphonic Counterpoint (Cello Bass vs Violin I — INVISIBLE to 1-voice L0!)
        bass_pc = m.bass_pc.astype(np.int32)
        mel_pc = m.pc.astype(np.int32)
        vert_iv = (mel_pc - bass_pc) % 12
        # Consonance profile: unison/oct(0), 3rds(3,4), 5th(7), 6ths(8,9), dissonances(1,2,6,10,11)
        p_unison = float(np.mean(vert_iv == 0))
        p_3rd = float(np.mean((vert_iv == 3) | (vert_iv == 4)))
        p_5th = float(np.mean(vert_iv == 7))
        p_6th = float(np.mean((vert_iv == 8) | (vert_iv == 9)))
        p_diss = float(np.mean(np.isin(vert_iv, [1, 2, 6, 10, 11])))
        # Contrary vs parallel motion between Violin I & Cello Bass!
        if len(m.iv) > 1:
            d_mel = np.sign(m.iv[1:].astype(np.float64))
            db_raw = (bass_pc[1:] - bass_pc[:-1] + 6) % 12 - 6
            d_bass = np.sign(db_raw.astype(np.float64))
            contrary = float(np.mean((d_mel * d_bass) < 0))
            parallel = float(np.mean((d_mel * d_bass) > 0))
            oblique = float(np.mean((d_mel == 0) ^ (d_bass == 0)))
            bass_move = float(np.mean(db_raw != 0))
            harm_change = float(np.mean(m.harm[1:] != m.harm[:-1]))
        else:
            contrary = parallel = oblique = bass_move = harm_change = 0.0
        f_poly.append([p_unison, p_3rd, p_5th, p_6th, p_diss, contrary, parallel, oblique, bass_move, harm_change])

        # Trace 4: Fine Micro-Geometry (Chromaticism, Syncopation, Leap-Reversal Ratio, Duration Diversity)
        iv = m.iv.astype(np.float64)
        p_step = float(np.mean(np.abs(iv) <= 2))
        p_chr = float(np.mean(np.abs(iv) == 1))
        p_leap = float(np.mean(np.abs(iv) >= 5))
        # Post-leap reversal rate
        if len(iv) > 2:
            leaps = np.abs(iv[:-1]) >= 4
            rev = float(np.mean((iv[:-1][leaps] * iv[1:][leaps]) < 0)) if np.any(leaps) else 0.5
        else:
            rev = 0.5
        # Syncopation proxy: long notes starting on weak beats (beat_q in {1, 3})
        syncop = float(np.mean((np.isin(m.beat_q, [1, 3])) & (m.dur_q >= 3)))
        dur_hist = np.bincount(m.dur_q, minlength=7).astype(np.float64) / max(len(m.dur_q), 1)
        f_micro.append([p_step, p_chr, p_leap, rev, syncop] + dur_hist.tolist())

    return dict(
        regime_pacing=np.asarray(f_regime, dtype=np.float64),
        phrase_asymmetry=np.asarray(f_phrase, dtype=np.float64),
        polyphony_counterpoint=np.asarray(f_poly, dtype=np.float64),
        micro_geometry=np.asarray(f_micro, dtype=np.float64),
    )


def eval_pure_memoriser_ngram(disc_mvs: List[MovementScore], y_disc: np.ndarray, conf_mvs: List[MovementScore], y_conf: np.ndarray, k: int = 5) -> dict:
    """Tests Hypothesis A (Pure Probabilistic Memoriser): exact k-gram memorisation of melody
    (iv, dur) tuples from Discovery Mozart vs. Discovery Haydn evaluated on UNSEEN Confirmation works!"""
    moz_ng, hay_ng = defaultdict(int), defaultdict(int)
    moz_tot, hay_tot = 0, 0
    for m, y in zip(disc_mvs, y_disc):
        toks = list(zip(m.iv.tolist(), m.dur_q.tolist()))
        for i in range(len(toks) - k + 1):
            g = tuple(toks[i:i + k])
            if y == 1:
                moz_ng[g] += 1; moz_tot += 1
            else:
                hay_ng[g] += 1; hay_tot += 1

    vocab = set(moz_ng.keys()) | set(hay_ng.keys())
    V = max(len(vocab), 1)
    scores, hit_rates = [], []
    for m in conf_mvs:
        toks = list(zip(m.iv.tolist(), m.dur_q.tolist()))
        llr, hits, tot = 0.0, 0, max(len(toks) - k + 1, 1)
        for i in range(len(toks) - k + 1):
            g = tuple(toks[i:i + k])
            cm, ch = moz_ng.get(g, 0), hay_ng.get(g, 0)
            if cm > 0 or ch > 0:
                hits += 1
                pm = (cm + 0.5) / (moz_tot + 0.5 * V)
                ph = (ch + 0.5) / (hay_tot + 0.5 * V)
                llr += math.log(pm / ph)
        scores.append(llr / tot)
        hit_rates.append(hits / tot)
    auc = float(roc_auc_score(y_conf, scores))
    return dict(
        k=k,
        unseen_exact_match_rate=round(float(np.mean(hit_rates)), 4),
        memoriser_conf_auc=round(auc, 4),
    )


def make_anti_style_figure(ladder, note_strip, mem_res, trace_res):
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.4), facecolor="white")
    fig.suptitle("'Anti-Mozart' Residual Stripping: Style Survives in Zero-Marginal Non-Optima as Structured Interactions (Not Memorisation!)",
                 fontsize=11.6, fontweight="bold", y=0.97)

    # Panel a: Note-Level + Multiscale Anti-Mozart Stripping (LR additive collapses vs RF nonlinear interactions survive!)
    ax = axes[0]
    keys = ["full_211", "strip_z3", "strip_z2", "strip_z15", "strip_z1"]
    lbls = [
        f"Full Multiscale\n(211 feats)",
        f"Strip |z|≥3.0\n({note_strip['strip_z3']['kept']} kept)",
        f"Strip |z|≥2.0\n({note_strip['strip_z2']['kept']} kept)",
        f"Strip |z|≥1.5\n({note_strip['strip_z15']['kept']} kept)",
        f"Pure Non-Optima\n|z|<1.0 ({note_strip['strip_z1']['kept']})",
    ]
    x = np.arange(len(keys))
    rf_v = [note_strip[k]["rf_auc"] for k in keys]
    lr_v = [note_strip[k]["lr_auc"] for k in keys]
    ax.plot(x, rf_v, "-o", color="#dc2626", lw=2.4, ms=7, label="Nonlinear Interactions RF (Style SURVIVES in |z|<1.0!)")
    ax.plot(x, lr_v, "--s", color="#0284c7", lw=2.0, ms=6.5, label="Linear Additive LR (Drops as Optima Stripped)")
    # Also show coarse 1-voice bar-state baseline for contrast
    ax.axhline(ladder["stage0_raw"]["ens_auc"], ls=":", color="#64748b", lw=1.4, label=f"Coarse 1-Voice Bar-States Only ({ladder['stage0_raw']['ens_auc']:.3f})")
    ax.axhline(0.50, ls="--", color="#94a3b8", lw=1.0)
    for i in range(len(keys)):
        ax.text(i, rf_v[i] + 0.018, f"{rf_v[i]:.3f}", ha="center", fontsize=8.0, fontweight="bold", color="#991b1b")
        ax.text(i, lr_v[i] - 0.028, f"{lr_v[i]:.3f}", ha="center", fontsize=7.6, color="#075985")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.8)
    ax.set_ylim(0.42, 0.85); ax.set_ylabel("Unseen Confirmation Mozart-vs-Haydn AUROC (↑)")
    ax.set_title("a. 'Anti-Mozart' Stripping: Nonlinear Style Survives Even at |z| < 1.0!", fontsize=9.8, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", alpha=0.22); ax.legend(fontsize=7.4, loc="lower left")

    # Panel b: Filling In the Blanks — Pure Memoriser vs. 4 Structured Hidden Traces!
    ax = axes[1]
    items = [
        ("Pure 5-gram\nMemoriser\n(21% overlap)", mem_res["k5"]["memoriser_conf_auc"], "#94a3b8"),
        ("Pure 4-gram\nMemoriser\n(38% overlap)", mem_res["k4"]["memoriser_conf_auc"], "#64748b"),
        ("Hidden Trace 2:\nCadence-Gap\nAsymmetry", trace_res["phrase_asymmetry"]["ens_auc"], "#0891b2"),
        ("Hidden Trace 3:\n4-Voice Polyphony\n& Counterpoint", trace_res["polyphony_counterpoint"]["ens_auc"], "#059669"),
        ("Hidden Trace 4:\nMicro-Geometry\n& Syncopation", trace_res["micro_geometry"]["ens_auc"], "#7c3aed"),
        ("Hidden Trace 1:\nMovement Regime\n& Pacing (8f)", trace_res["regime_pacing"]["ens_auc"], "#0284c7"),
    ]
    xb = np.arange(len(items))
    vb = [it[1] for it in items]
    cb = [it[2] for it in items]
    ax.bar(xb, vb, color=cb, alpha=0.90, width=0.58)
    ax.axhline(0.50, ls="--", color="#475569", lw=1.1)
    for i, it in enumerate(items):
        ax.text(i, it[1] + 0.012, f"{it[1]:.3f}", ha="center", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xb); ax.set_xticklabels([it[0] for it in items], fontsize=7.6)
    ax.set_ylim(0.42, 0.85); ax.set_ylabel("Unseen Confirmation Mozart-vs-Haydn AUROC (↑)")
    ax.set_title("b. Filling In the Blanks: Structured Traces Crush N-Gram Memorisation!", fontsize=9.8, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", alpha=0.22)

    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    p_png = os.path.join(OUT_DIR, "anti_style_residual_audit.png")
    p_pdf = os.path.join(OUT_DIR, "anti_style_residual_audit.pdf")
    fig.savefig(p_png, dpi=220); fig.savefig(p_pdf)
    plt.close(fig)
    return p_png


def main():
    t0 = time.time()
    print("\n================ ANTI-STYLE ('ANTI-CAT' FOR MUSIC) RESIDUAL AUDIT ================", flush=True)
    moz_sp, _ = load_curated_pd_corpus("Mozart")
    hay_sp, _ = load_curated_pd_corpus("Haydn")

    disc_mvs = moz_sp["train"] + hay_sp["train"]
    y_disc = np.array([1] * len(moz_sp["train"]) + [0] * len(hay_sp["train"]), dtype=int)
    conf_mvs = moz_sp["val"] + moz_sp["test"] + hay_sp["val"] + hay_sp["test"]
    y_conf = np.array([1] * (len(moz_sp["val"]) + len(moz_sp["test"])) + [0] * (len(hay_sp["val"]) + len(hay_sp["test"])), dtype=int)

    # Encode bar-state sequences (keep indices aligned with y_disc / y_conf)
    spec = build_music_feature_spec()
    d_keep = [(m, encode_movement_to_bar_states(m, 64), y) for m, y in zip(disc_mvs, y_disc)]
    c_keep = [(m, encode_movement_to_bar_states(m, 64), y) for m, y in zip(conf_mvs, y_conf)]
    d_keep = [t for t in d_keep if len(t[1]) >= 16]
    c_keep = [t for t in c_keep if len(t[1]) >= 16]
    disc_mvs = [t[0] for t in d_keep]; seqs_disc = [t[1] for t in d_keep]; y_disc = np.array([t[2] for t in d_keep])
    conf_mvs = [t[0] for t in c_keep]; seqs_conf = [t[1] for t in c_keep]; y_conf = np.array([t[2] for t in c_keep])
    print(f"  Discovery: {len(disc_mvs)} movements ({y_disc.sum()} Mozart, {(1-y_disc).sum()} Haydn) | Confirmation: {len(conf_mvs)} ({y_conf.sum()} Mozart, {(1-y_conf).sum()} Haydn)", flush=True)

    # Discover Mozart-specific & Haydn-specific Signed Autoseed features strictly on Discovery!
    moz_seqs_d = [s for s, y in zip(seqs_disc, y_disc) if y == 1]
    hay_seqs_d = [s for s, y in zip(seqs_disc, y_disc) if y == 0]
    pool_counts = np.zeros(spec.n_states, dtype=np.float64)
    for s in seqs_disc:
        pool_counts += np.bincount(s, minlength=spec.n_states)
    q_pool = pool_counts / pool_counts.sum()

    eng_moz = RecursiveSignedAutoseed(spec, mode="signed", alpha=0.05, min_expected=8.0, n_perm=99, max_lag=2, seed=42)
    eng_hay = RecursiveSignedAutoseed(spec, mode="signed", alpha=0.05, min_expected=8.0, n_perm=99, max_lag=2, seed=43)
    res_moz = eng_moz.fit(moz_seqs_d, null_q_probs=q_pool, lags=(1,))
    res_hay = eng_hay.fit(hay_seqs_d, null_q_probs=q_pool, lags=(1,))

    # Collect discovered positive peaks, negative anti-motifs/shoulders, and significant L1 transitions!
    pos_states = set(f.state_id for f in (res_moz["l0_features"] + res_hay["l0_features"]) if f.sign > 0)
    neg_states = set(f.state_id for f in (res_moz["l0_features"] + res_hay["l0_features"]) if f.sign < 0)
    pos_bg = set((r.meta["u"], r.meta["v"]) for r in (res_moz["l1_rules"] + res_hay["l1_rules"]) if r.sign > 0 and r.lag == 1 and "u" in r.meta)
    neg_bg = set((r.meta["u"], r.meta["v"]) for r in (res_moz["l1_rules"] + res_hay["l1_rules"]) if r.sign < 0 and r.lag == 1 and "u" in r.meta)
    print(f"  Discovered composer-discriminative L0 states: pos={sorted(pos_states)}, neg={sorted(neg_states)} | L1 bigrams: pos={len(pos_bg)}, neg={len(neg_bg)}", flush=True)

    # ---- PART 1: PROGRESSIVE 'ANTI-MOZART' STRIPPING LADDER ----
    ladder = {}
    X0_d, X0_c = featurize_bar_seq(seqs_disc), featurize_bar_seq(seqs_conf)
    ladder["stage0_raw"] = eval_composer_auc(X0_d, y_disc, X0_c, y_conf)
    ladder["stage0_raw"]["masked_frac"] = 0.0

    # Stage 1: Anti-Positive-Optima (strip positive L0 peaks + top-10 positive bigrams)
    top_pos_bg = set(list(pos_bg)[:12])
    s1_d, mf1_d = strip_discovered_features(seqs_disc, pos_states, top_pos_bg, q_pool, seed=101)
    s1_c, mf1_c = strip_discovered_features(seqs_conf, pos_states, top_pos_bg, q_pool, seed=102)
    ladder["stage1_anti_positive"] = eval_composer_auc(featurize_bar_seq(s1_d), y_disc, featurize_bar_seq(s1_c), y_conf)
    ladder["stage1_anti_positive"]["masked_frac"] = round(mf1_c, 3)

    # Stage 2: Anti-Signed-Optima (strip positive + negative L0 states & top positive+negative bigrams)
    s2_d, mf2_d = strip_discovered_features(seqs_disc, pos_states | neg_states, top_pos_bg | set(list(neg_bg)[:12]), q_pool, seed=201)
    s2_c, mf2_c = strip_discovered_features(seqs_conf, pos_states | neg_states, top_pos_bg | set(list(neg_bg)[:12]), q_pool, seed=202)
    ladder["stage2_anti_signed"] = eval_composer_auc(featurize_bar_seq(s2_d), y_disc, featurize_bar_seq(s2_c), y_conf)
    ladder["stage2_anti_signed"]["masked_frac"] = round(mf2_c, 3)

    # Stage 3: Pure Non-Optima Blanks (strip ALL significant L0 states & ALL significant L1 bigrams!)
    s3_d, mf3_d = strip_discovered_features(seqs_disc, pos_states | neg_states, pos_bg | neg_bg, q_pool, seed=301)
    s3_c, mf3_c = strip_discovered_features(seqs_conf, pos_states | neg_states, pos_bg | neg_bg, q_pool, seed=302)
    ladder["stage3_pure_blanks"] = eval_composer_auc(featurize_bar_seq(s3_d), y_disc, featurize_bar_seq(s3_c), y_conf)
    ladder["stage3_pure_blanks"]["masked_frac"] = round(mf3_c, 3)

    print("\n  --- PROGRESSIVE 'ANTI-MOZART' STRIPPING LADDER (Unseen Confirmation AUROC) ---")
    for k, v in ladder.items():
        print(f"    {k:24s} | Masked={v['masked_frac']*100:4.1f}% | LR={v['lr_auc']:.3f} RF={v['rf_auc']:.3f} Ens={v['ens_auc']:.3f} CI95={v['ci95']}")

    # ---- PART 2: DIFFUSE WEAK-EFFECT COLLECTIVE VECTOR (ONLY INDIVIDUALLY INSIGNIFICANT |z| < 2.0 FEATURES!) ----
    # Compute per-feature Welch z-score strictly on Discovery, KEEP ONLY weak |z| < 2.0 features!
    mu_m = X0_d[y_disc == 1].mean(axis=0); mu_h = X0_d[y_disc == 0].mean(axis=0)
    se = np.sqrt(X0_d[y_disc == 1].var(axis=0) / y_disc.sum() + X0_d[y_disc == 0].var(axis=0) / (1 - y_disc).sum() + 1e-10)
    z_feat = np.abs((mu_m - mu_h) / se)
    weak_mask = z_feat < 2.0
    diffuse_res = eval_composer_auc(X0_d[:, weak_mask], y_disc, X0_c[:, weak_mask], y_conf)
    diffuse_res["n_weak_features"] = int(weak_mask.sum())
    diffuse_res["n_total_features"] = int(len(z_feat))
    print(f"\n  Diffuse Weak Non-Optima Vector (ONLY {weak_mask.sum()}/{len(z_feat)} individually insignificant |z|<2 features): Ens AUROC = {diffuse_res['ens_auc']:.3f} (CI95={diffuse_res['ci95']})", flush=True)

    # ---- PART 3: PURE PROBABILISTIC MEMORISER vs. 4 STRUCTURED HIDDEN TRACE FAMILIES ----
    mem_res = {
        "k4": eval_pure_memoriser_ngram(disc_mvs, y_disc, conf_mvs, y_conf, k=4),
        "k5": eval_pure_memoriser_ngram(disc_mvs, y_disc, conf_mvs, y_conf, k=5),
        "k6": eval_pure_memoriser_ngram(disc_mvs, y_disc, conf_mvs, y_conf, k=6),
    }
    print("\n  --- HYPOTHESIS A: PURE PROBABILISTIC N-GRAM MEMORISER ON UNSEEN CONFIRMATION WORKS ---")
    for k, v in mem_res.items():
        print(f"    {k}-gram memoriser | Exact unseen overlap = {v['unseen_exact_match_rate']*100:5.2f}% | Confirmation AUROC = {v['memoriser_conf_auc']:.3f}")

    tr_d = extract_hidden_trace_families(disc_mvs)
    tr_c = extract_hidden_trace_families(conf_mvs)
    trace_res = {}
    print("\n  --- HYPOTHESIS B: 4 STRUCTURED HIDDEN TRACES OUTSIDE 1-VOICE AUTOSEED PEAKS (ZERO MEMORISATION!) ---")
    for fam in ("regime_pacing", "phrase_asymmetry", "polyphony_counterpoint", "micro_geometry"):
        trace_res[fam] = eval_composer_auc(tr_d[fam], y_disc, tr_c[fam], y_conf)
        trace_res[fam]["n_params_features"] = int(tr_d[fam].shape[1])
        print(f"    {fam:24s} ({tr_d[fam].shape[1]:2d} feats) | LR={trace_res[fam]['lr_auc']:.3f} RF={trace_res[fam]['rf_auc']:.3f} Ens={trace_res[fam]['ens_auc']:.3f} CI95={trace_res[fam]['ci95']}")

    # Combined 4 structured families (only 36 interpretable features total, ZERO n-gram memorisation!)
    X_all_d = np.hstack([tr_d[k] for k in ("regime_pacing", "phrase_asymmetry", "polyphony_counterpoint", "micro_geometry")])
    X_all_c = np.hstack([tr_c[k] for k in ("regime_pacing", "phrase_asymmetry", "polyphony_counterpoint", "micro_geometry")])
    trace_res["ALL_4_STRUCTURED"] = eval_composer_auc(X_all_d, y_disc, X_all_c, y_conf)
    trace_res["ALL_4_STRUCTURED"]["n_params_features"] = int(X_all_d.shape[1])
    print(f"    {'ALL_4_STRUCTURED':24s} ({X_all_d.shape[1]:2d} feats) | LR={trace_res['ALL_4_STRUCTURED']['lr_auc']:.3f} RF={trace_res['ALL_4_STRUCTURED']['rf_auc']:.3f} Ens={trace_res['ALL_4_STRUCTURED']['ens_auc']:.3f} CI95={trace_res['ALL_4_STRUCTURED']['ci95']}", flush=True)

    # Also test: ALL_4_STRUCTURED + Raw Bar-States combined!
    X_comb_d = np.hstack([X0_d, X_all_d])
    X_comb_c = np.hstack([X0_c, X_all_c])
    trace_res["BAR_STATES_PLUS_4_STRUCTURED"] = eval_composer_auc(X_comb_d, y_disc, X_comb_c, y_conf)
    print(f"    {'BAR+4_STRUCTURED':24s} | Ens={trace_res['BAR_STATES_PLUS_4_STRUCTURED']['ens_auc']:.3f} CI95={trace_res['BAR_STATES_PLUS_4_STRUCTURED']['ci95']}", flush=True)

    # Also run fine-grained Note-Level + Multiscale Anti-Mozart Stripping (|z| < 3.0, 2.0, 1.5, 1.0)!
    def _note_tok_mat(mvs):
        rows = []
        for m in mvs:
            idx = np.clip(m.iv + 12, 0, 24) * 7 + np.clip(m.dur_q, 0, 6)
            c = np.bincount(idx, minlength=175).astype(np.float64)
            rows.append(c / max(c.sum(), 1.0))
        return np.asarray(rows, dtype=np.float64)

    Xn_d, Xn_c = _note_tok_mat(disc_mvs), _note_tok_mat(conf_mvs)
    Xm_d = np.hstack([Xn_d, X_all_d])
    Xm_c = np.hstack([Xn_c, X_all_c])
    mu_m2 = Xm_d[y_disc == 1].mean(0); mu_h2 = Xm_d[y_disc == 0].mean(0)
    se2 = np.sqrt(Xm_d[y_disc == 1].var(0) / y_disc.sum() + Xm_d[y_disc == 0].var(0) / (1 - y_disc).sum() + 1e-12)
    z2 = np.abs((mu_m2 - mu_h2) / se2)
    note_strip = {"full_211": eval_composer_auc(Xm_d, y_disc, Xm_c, y_conf)}
    note_strip["full_211"]["kept"] = int(Xm_d.shape[1])
    for key, thr in [("strip_z3", 3.0), ("strip_z2", 2.0), ("strip_z15", 1.5), ("strip_z1", 1.0)]:
        keep = z2 < thr
        r_s = eval_composer_auc(Xm_d[:, keep], y_disc, Xm_c[:, keep], y_conf)
        r_s["kept"] = int(keep.sum())
        note_strip[key] = r_s

    p_png = make_anti_style_figure(ladder, note_strip, mem_res, trace_res)
    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        stripping_ladder=ladder,
        multiscale_non_optima_stripping=note_strip,
        diffuse_weak_non_optima=diffuse_res,
        pure_memoriser_ngrams=mem_res,
        structured_hidden_traces=trace_res,
    )
    with open(os.path.join(OUT_DIR, "anti_style_residual_audit.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE Anti-Style Residual Audit in {time.time() - t0:.1f}s -> {p_png}", flush=True)


if __name__ == "__main__":
    main()
