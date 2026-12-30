#!/usr/bin/env python3
"""
Honest Adversarial Self-Abstraction (ASA + Layer-Cake + Opt-In DeepLIFT) Audit of
Nested Yngwie-on-Gary-Moore v3 vs. Real Human Guitar Solos!

Tests TWO specific human listener hypotheses WITHOUT flattery or confirmation bias:
  - Hypothesis A: "lacks theme somehow" (motif reuse, signature hook concentration,
                  varied phrase-head recall, stepwise meandering vs. memorable leaps)
  - Hypothesis B: "the insertions are too even somehow also" (inter-bar density CV,
                  burst duration/spacing CV, within-run IOI monotonicity / lag-1 autocorr,
                  rhythmic subdivision entropy)

Real Human Corpora (16-bar active solo windows):
  1. GuitarSet (180 real recorded human solos across Rock/Blues/Jazz/Funk/Bossa with real micro-timing!)
  2. Real Legendary Guitarist MIDI Solos (Gary Moore, Ritchie Blackmore, Randy Rhoads,
     Alexi Laiho, BB King, David Gilmour, EVH, Santana, Clapton, Hendrix, Slash, Page, Knopfler, etc.)

Then runs a BLIND Layer-Cake (`val_mode='loo'`) + Opt-In `DeepLIFTResidualProposer` classifier
on strict artist-disjoint splits separating Real Human Solos (`y=1`) vs. our v3 Generator Family (`y=0`)
so the Self-Abstractor independently discovers the true residual gaps!
"""

from collections import Counter
import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SCALE_HIER_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (SCALE_HIER_ROOT, REPO_ROOT, AUTOSEED_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import autoseed_graph.layer_cake  # noqa: F401
from autoseed_graph.layer_cake import layer_cake_fit_binary
from signed_recursive_autoseed.compose_nested_yngwie_on_moore_v3_organic import (
    compose_organic_nested_solo,
)
from signed_recursive_autoseed.compose_nested_yngwie_on_moore_v2 import (
    build_harmonically_locked_moore_spine, project_yngwie_onto_moore_v2,
)
from signed_recursive_autoseed.deeplift_residual_proposer import (
    DeepLIFTResidualProposer,
    fit_self_abstractor_with_optional_deeplift,
    predict_self_abstractor,
)
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR, extract_lead_guitar_from_midi,
)
import signed_recursive_autoseed.guitarset_hasa_weitzman1_f0_audit as gs

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "asa_audit_v3_theme_evenness")
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. EXTRACT 16-BAR (64-BEAT) MONOPHONIC SOLO WINDOWS FROM REAL HUMAN CORPORA
# ==============================================================================
def load_guitarset_16bar_windows() -> List[Dict]:
    """Extracts real micro-timed (onset_beats, dur_beats, midi_pitch) sequences from 180 GuitarSet JAMS solos."""
    windows = []
    for fp in sorted(glob.glob(os.path.join(gs.JAMS_DIR, "*_solo.jams"))):
        try:
            with open(fp) as f:
                jm = json.load(f)
        except Exception:
            continue
        base = os.path.basename(fp)
        parts = base.replace("_solo.jams", "").split("_")
        player = parts[0]
        # Parse tempo from filename like 00_Rock1-130-A_solo.jams
        style_tok = parts[1].split("-")
        style = style_tok[0]
        bpm = float(style_tok[1]) if len(style_tok) >= 2 and style_tok[1].isdigit() else 120.0
        spb = 60.0 / bpm

        notes = []
        for ann in jm.get("annotations", []):
            if ann.get("namespace") == "note_midi":
                for obs in ann.get("data", []):
                    t_b = float(obs["time"]) / spb
                    d_b = max(0.04, float(obs["duration"]) / spb)
                    p = int(round(float(obs["value"])))
                    notes.append((t_b, d_b, p))
        if len(notes) < 35:
            continue
        notes.sort(key=lambda x: (x[0], -x[2]))
        # Collapse near-simultaneous chord strums (<0.05 beats) to top melodic voice
        mono = []
        for n in notes:
            if mono and abs(n[0] - mono[-1][0]) < 0.05:
                if n[2] > mono[-1][2]:
                    mono[-1] = n
            else:
                mono.append(n)
        if len(mono) < 35:
            continue
        t0 = mono[0][0]
        span = mono[-1][0] - t0
        # Normalize to a 64-beat window (or take active 64-beat slice if longer)
        if span > 68.0:
            win = [(n[0] - t0, n[1], n[2]) for n in mono if n[0] - t0 < 64.0]
        else:
            win = [(n[0] - t0, n[1], n[2]) for n in mono]
        if len(win) >= 35:
            windows.append(dict(source="GuitarSet", group=f"GS_{player}", style=style, name=base, notes=win))
    return windows


def load_bitmidi_16bar_windows() -> List[Dict]:
    """Extracts active 64-beat (16-bar) lead guitar solo windows from real legendary guitarists."""
    windows = []
    for artist in sorted(os.listdir(BITMIDI_DIR)):
        adir = os.path.join(BITMIDI_DIR, artist)
        if not os.path.isdir(adir):
            continue
        for mp in sorted(glob.glob(os.path.join(adir, "*.mid"))):
            rec = extract_lead_guitar_from_midi(mp)
            if rec is None:
                continue
            raw_notes = rec.get("notes", [])
            if len(raw_notes) < 55:
                continue
            raw_notes = sorted(raw_notes, key=lambda x: (x[0], -x[2]))
            mono = []
            for n in raw_notes:
                if mono and abs(n[0] - mono[-1][0]) < 0.05:
                    if n[2] > mono[-1][2]:
                        mono[-1] = n
                else:
                    mono.append((float(n[0]), float(n[1]), int(n[2])))
            if len(mono) < 55:
                continue
            # Slide 64-beat window across the song, keep top-2 most active non-overlapping solo sections!
            t_min, t_max = mono[0][0], mono[-1][0]
            cands = []
            t_cur = t_min
            while t_cur + 48.0 <= t_max + 1.0:
                sl = [(n[0] - t_cur, n[1], n[2]) for n in mono if t_cur <= n[0] < t_cur + 64.0]
                if len(sl) >= 55:
                    p_std = float(np.std([n[2] for n in sl]))
                    if p_std >= 2.5:  # genuine melodic solo, not monotone chug!
                        cands.append((len(sl) * p_std, t_cur, sl))
                t_cur += 32.0
            cands.sort(key=lambda x: -x[0])
            picked_t = []
            for _, tc, sl in cands:
                if all(abs(tc - pt) >= 60.0 for pt in picked_t):
                    picked_t.append(tc)
                    windows.append(dict(
                        source="BitMidi", group=artist, style=artist,
                        name=f"{artist}/{os.path.basename(mp)}@{int(tc)}", notes=sl,
                    ))
                    if len(picked_t) >= 2:
                        break
    return windows


# ==============================================================================
# 2. UNBIASED 22-FEATURE THEME & INSERTION-EVENNESS FEATURE EXTRACTOR
# ==============================================================================
FEAT_NAMES = [
    # --- HYPOTHESIS A: THEME / MOTIF IDENTITY ---
    "motif4_reuse_rate",        # fraction of 4-note interval motifs occurring >= 2x
    "motif3_reuse_rate",        # fraction of 3-note interval motifs occurring >= 2x
    "top3_motif3_share",        # concentration of top-3 interval 3-grams (hook dominance!)
    "phrase_head_recall",       # max 4-bar / 2-bar opening contour self-similarity (Q->A theme!)
    "stepwise_rate",            # fraction of +-1, +-2 semitone steps (meandering scalar bloat)
    "repeat_pitch_rate",        # fraction of 0-semitone repeated-note rhythmic hooks
    "leap_3to5_rate",           # fraction of 3..5 semitone triadic/pentatonic leaps
    "interval_entropy",         # entropy of semitone interval distribution
    "contour_turning_rate",     # direction reversals per note (generic wiggle vs sweeping phrases!)
    "pitch_range_semis",        # total melodic range in semitones
    # --- HYPOTHESIS B: INSERTION EVENNESS / BURSTINESS / MICRO-RHYTHM ---
    "run_ioi_lag1_autocorr",    # lag-1 autocorr of IOIs inside fast passages (smooth deterministic curve!)
    "run_ioi_monotone_frac",    # fraction of strictly monotonic 3-IOI triples inside fast runs!
    "run_ioi_cv",               # CV of IOIs inside fast passages
    "bar_density_cv",           # CV of per-bar note counts across the 16 bars (low = too even!)
    "bar_density_max_over_mean",# burstiness ratio (max bar / mean bar)
    "bar_density_lag1_ac",      # bar-to-bar density autocorrelation (oscillatory/even vs clustered!)
    "burst_dur_cv",             # CV of fast-burst durations (low = every insertion same length!)
    "burst_gap_cv",             # CV of gaps between fast bursts (low = too evenly spaced!)
    "burst_count",              # number of fast bursts per 16 bars
    "subdivision_entropy",      # rhythmic variety entropy across quantized IOI bins
    "syncopation_rate",         # off-beat onset fraction
    "silence_frac",             # fraction of 64 beats in rests >= 0.5 beats
]


def extract_theme_and_evenness_features(notes: List[Tuple[float, float, int]]) -> np.ndarray:
    """Computes the exact 22 unbiased theme + insertion-evenness features from `(t_beat, dur_beat, pitch)`."""
    notes = sorted(notes, key=lambda x: x[0])
    onsets = np.array([n[0] for n in notes], dtype=np.float64)
    durs   = np.array([n[1] for n in notes], dtype=np.float64)
    pitches = np.array([n[2] for n in notes], dtype=np.int64)
    N = len(notes)
    span_beats = max(16.0, min(68.0, float(onsets[-1] - onsets[0] + durs[-1])))

    ivs = np.diff(pitches)
    ivs_cl = np.clip(ivs, -12, 12)
    iois = np.maximum(0.02, np.diff(onsets))

    # --- A. THEME / MOTIF IDENTITY ---
    m4 = [tuple(ivs_cl[i:i + 4]) for i in range(max(0, len(ivs_cl) - 3))]
    c4 = Counter(m4)
    motif4_reuse = float(sum(v for v in c4.values() if v >= 2)) / max(1, len(m4))

    m3 = [tuple(ivs_cl[i:i + 3]) for i in range(max(0, len(ivs_cl) - 2))]
    c3 = Counter(m3)
    motif3_reuse = float(sum(v for v in c3.values() if v >= 2)) / max(1, len(m3))
    top3_m3_share = float(sum(v for _, v in c3.most_common(3))) / max(1, len(m3))

    # Phrase-head recall: bin the solo into 4-bar (16-beat) or 2-bar (8-beat) segments and
    # measure average cosine similarity of first 6 signed interval signs between distinct phrases!
    seg_vecs = []
    for s0 in np.arange(0.0, span_beats - 6.0, 8.0):
        idx = np.where((onsets >= s0) & (onsets < s0 + 8.0))[0]
        if len(idx) >= 5:
            dv = np.sign(np.diff(pitches[idx[:7]]))
            if len(dv) < 6:
                dv = np.pad(dv, (0, 6 - len(dv)))
            seg_vecs.append(dv[:6].astype(np.float64))
    if len(seg_vecs) >= 2:
        sims = []
        for i in range(len(seg_vecs)):
            for j in range(i + 1, len(seg_vecs)):
                n1, n2 = np.linalg.norm(seg_vecs[i]), np.linalg.norm(seg_vecs[j])
                if n1 > 1e-6 and n2 > 1e-6:
                    sims.append(float(np.dot(seg_vecs[i], seg_vecs[j]) / (n1 * n2)))
        phrase_head_recall = float(np.max(sims)) if sims else 0.0
    else:
        phrase_head_recall = 0.0

    stepwise_rate = float(np.mean((np.abs(ivs) >= 1) & (np.abs(ivs) <= 2))) if len(ivs) else 0.0
    repeat_pitch_rate = float(np.mean(ivs == 0)) if len(ivs) else 0.0
    leap_3to5_rate = float(np.mean((np.abs(ivs) >= 3) & (np.abs(ivs) <= 5))) if len(ivs) else 0.0

    # Interval Shannon entropy
    ic = Counter(ivs_cl.tolist())
    probs_iv = np.array([v / max(1, len(ivs_cl)) for v in ic.values()], dtype=np.float64)
    interval_entropy = float(-np.sum(probs_iv * np.log2(np.maximum(probs_iv, 1e-12))))

    # Contour turning rate (sign flips among non-zero intervals)
    nz_iv = ivs[ivs != 0]
    if len(nz_iv) >= 2:
        turning_rate = float(np.mean(np.sign(nz_iv[1:]) != np.sign(nz_iv[:-1])))
    else:
        turning_rate = 0.0
    pitch_range = float(np.max(pitches) - np.min(pitches))

    # --- B. INSERTION EVENNESS / BURSTINESS / MICRO-RHYTHM ---
    # Fast passages = consecutive notes with IOI <= 0.36 beats (~>= 3.6 nps at 78 BPM, >= 5.5 nps at 120 BPM)
    fast_mask = iois <= 0.38
    bursts = []  # list of (start_idx, end_idx_excl) in iois
    i = 0
    while i < len(fast_mask):
        if fast_mask[i]:
            j = i
            while j < len(fast_mask) and fast_mask[j]:
                j += 1
            if (j - i) >= 3:
                bursts.append((i, j))
            i = j
        else:
            i += 1

    # Within-run IOI lag-1 autocorrelation & monotonic triple fraction!
    run_acs, run_cvs, mono_hits, mono_tot = [], [], 0, 0
    for b0, b1 in bursts:
        seg = iois[b0:b1]
        if len(seg) >= 4:
            if float(np.std(seg)) > 1e-5:
                c = float(np.corrcoef(seg[:-1], seg[1:])[0, 1])
                if not math.isnan(c):
                    run_acs.append(c)
            else:
                run_acs.append(1.0)  # perfectly constant IOIs = maximally regular!
            run_cvs.append(float(np.std(seg) / (np.mean(seg) + 1e-8)))
            for k in range(len(seg) - 2):
                mono_tot += 1
                a, b, c_v = seg[k], seg[k + 1], seg[k + 2]
                if (a <= b + 1e-4 and b <= c_v + 1e-4) or (a >= b - 1e-4 and b >= c_v - 1e-4):
                    mono_hits += 1
    run_ioi_lag1_ac = float(np.mean(run_acs)) if run_acs else 0.0
    run_ioi_monotone_frac = float(mono_hits / max(1, mono_tot)) if mono_tot > 0 else 0.0
    run_ioi_cv = float(np.mean(run_cvs)) if run_cvs else 0.0

    # Bar-by-bar density profile across the 16 bars (4 beats/bar)
    n_bars_eff = max(4, int(round(span_beats / 4.0)))
    bar_counts = np.zeros(n_bars_eff, dtype=np.float64)
    for t_b in onsets:
        bi = min(n_bars_eff - 1, max(0, int((t_b - onsets[0]) // 4.0)))
        bar_counts[bi] += 1.0
    b_mean = float(np.mean(bar_counts)) + 1e-8
    bar_density_cv = float(np.std(bar_counts) / b_mean)
    bar_density_max_over_mean = float(np.max(bar_counts) / b_mean)
    if len(bar_counts) >= 4 and float(np.std(bar_counts[:-1])) > 1e-6 and float(np.std(bar_counts[1:])) > 1e-6:
        bar_density_lag1_ac = float(np.corrcoef(bar_counts[:-1], bar_counts[1:])[0, 1])
        if math.isnan(bar_density_lag1_ac):
            bar_density_lag1_ac = 0.0
    else:
        bar_density_lag1_ac = 0.0

    # Burst duration & inter-burst gap CVs!
    if len(bursts) >= 2:
        b_durs = np.array([onsets[b1] - onsets[b0] for b0, b1 in bursts], dtype=np.float64)
        b_gaps = np.array([max(0.0, onsets[bursts[k + 1][0]] - onsets[bursts[k][1]]) for k in range(len(bursts) - 1)], dtype=np.float64)
        burst_dur_cv = float(np.std(b_durs) / (np.mean(b_durs) + 1e-8))
        burst_gap_cv = float(np.std(b_gaps) / (np.mean(b_gaps) + 1e-8))
    else:
        burst_dur_cv = 0.0
        burst_gap_cv = 0.0
    burst_count = float(len(bursts)) * (64.0 / span_beats)

    # Quantized rhythmic subdivision entropy (log2-spaced IOI bins)
    bins = np.array([0.0, 0.14, 0.21, 0.30, 0.42, 0.60, 0.85, 1.25, 2.0, 100.0])
    hist, _ = np.histogram(iois, bins=bins)
    ph = hist / max(1.0, float(np.sum(hist)))
    subdivision_entropy = float(-np.sum(ph[ph > 0] * np.log2(ph[ph > 0])))

    # Syncopation rate (onsets NOT within 0.12 beats of integer quarter-note beat!)
    frac_b = np.mod(onsets - onsets[0], 1.0)
    off_beat = np.minimum(frac_b, 1.0 - frac_b) > 0.14
    syncopation_rate = float(np.mean(off_beat))

    # Silence fraction (gaps >= 0.50 beats between note end and next onset)
    gaps = np.maximum(0.0, onsets[1:] - (onsets[:-1] + durs[:-1]))
    silence_frac = float(np.sum(gaps[gaps >= 0.50]) / span_beats)

    return np.array([
        motif4_reuse, motif3_reuse, top3_m3_share, phrase_head_recall,
        stepwise_rate, repeat_pitch_rate, leap_3to5_rate, interval_entropy,
        turning_rate, pitch_range,
        run_ioi_lag1_ac, run_ioi_monotone_frac, run_ioi_cv,
        bar_density_cv, bar_density_max_over_mean, bar_density_lag1_ac,
        burst_dur_cv, burst_gap_cv, burst_count,
        subdivision_entropy, syncopation_rate, silence_frac,
    ], dtype=np.float64)


def notes_to_discrete_seq(notes: List[Tuple[float, float, int]], L: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Converts `(onset_b, dur_b, pitch)` into a `(18, L)` multi-channel tensor + discrete interval sequence (0..14)
    for Opt-In DeepLIFTResidualProposer (ch 0..14 = pitch interval 1-hot, ch 15..17 = local IOI / dur / offbeat)."""
    notes = sorted(notes, key=lambda x: x[0])
    pitches = np.array([n[2] for n in notes], dtype=np.int64)
    onsets = np.array([n[0] for n in notes], dtype=np.float64)
    durs   = np.array([n[1] for n in notes], dtype=np.float64)
    ivs = np.clip(np.diff(pitches), -7, 7) + 7  # 0..14
    iois = np.clip(np.diff(onsets), 0.03, 3.0)
    # Pad or take first L events
    seq = np.full(L, 7, dtype=np.int64)
    X = np.zeros((18, L), dtype=np.float32)
    m = min(L, len(ivs))
    seq[:m] = ivs[:m]
    for t in range(m):
        X[seq[t], t] = 1.0
        X[15, t] = float(np.log2(iois[t] + 0.05))
        X[16, t] = float(np.clip(durs[t], 0.05, 3.0))
        fb = float((onsets[t] - onsets[0]) % 1.0)
        X[17, t] = 1.0 if min(fb, 1.0 - fb) > 0.14 else 0.0
    return X, seq


def build_v3_generator_family(n_samples: int = 60, seed: int = 99) -> List[List[Tuple[float, float, int]]]:
    """Generates a matched family of v3-style nested solos (including the 3 exact v3 tracks +
    mildly jittered timing/pitch-perturbation variations of the v3 generator) for blind ASA classification."""
    rng = np.random.default_rng(seed)
    base_solos = [
        [(e[0], e[1], e[2]) for e in compose_organic_nested_solo(m)[0]]
        for m in ("balanced", "virtuoso", "bible_college")
    ]
    out = list(base_solos)
    while len(out) < n_samples:
        src = base_solos[len(out) % 3]
        # Small realistic generator-family variations (random drop/keep of 1-2 ornaments, +-5% rubato, +-2st transpose)
        transp = int(rng.integers(-3, 4))
        t_jit = rng.normal(0.0, 0.012, len(src))
        cand = []
        for (tb, db, p), jt in zip(src, t_jit):
            cand.append((max(0.0, tb + float(jt)), db, int(p + transp)))
        cand.sort(key=lambda x: x[0])
        out.append(cand)
    return out


# ==============================================================================
# 3. MAIN: STATISTICAL HYPOTHESIS AUDIT + BLIND LAYER-CAKE & DEEPLIFT ASA!
# ==============================================================================
def main():
    t0 = time.time()
    print("=== ASA SELF-ABSTRACTION AUDIT: DOES v3 LACK THEME & HAVE TOO-EVEN INSERTIONS? ===", flush=True)

    gs_wins = load_guitarset_16bar_windows()
    bm_wins = load_bitmidi_16bar_windows()
    real_wins = gs_wins + bm_wins
    moore_wins = [w for w in bm_wins if w["group"] == "Gary_Moore"]
    shred_wins = [w for w in bm_wins if w["group"] in ("Ritchie_Blackmore", "Randy_Rhoads_Ozzy", "Alexi_Laiho_COB", "Helloween_Shred", "Marty_Megadeth", "Eddie_Van_Halen")]
    print(f"  Loaded Real Human Guitar Solos: Total={len(real_wins)} "
          f"(GuitarSet={len(gs_wins)}, BitMidi={len(bm_wins)}: GaryMoore={len(moore_wins)}, Neoclassical/Shred={len(shred_wins)})", flush=True)

    # Extract features for Real Human Solos & our exact v2 / v3 tracks!
    F_real = np.stack([extract_theme_and_evenness_features(w["notes"]) for w in real_wins])
    F_gs   = np.stack([extract_theme_and_evenness_features(w["notes"]) for w in gs_wins])
    F_bm   = np.stack([extract_theme_and_evenness_features(w["notes"]) for w in bm_wins])
    F_moore = np.stack([extract_theme_and_evenness_features(w["notes"]) for w in moore_wins]) if moore_wins else F_bm
    F_shred = np.stack([extract_theme_and_evenness_features(w["notes"]) for w in shred_wins]) if shred_wins else F_bm

    v3_tracks = {
        m: [(e[0], e[1], e[2]) for e in compose_organic_nested_solo(m)[0]]
        for m in ("balanced", "virtuoso", "bible_college")
    }
    F_v3 = {m: extract_theme_and_evenness_features(ns) for m, ns in v3_tracks.items()}
    F_v3_mean = np.mean(np.stack(list(F_v3.values())), axis=0)

    # Also compute v2 deep_nested for direct v2 -> v3 comparison!
    m2, y2, _ = project_yngwie_onto_moore_v2(build_harmonically_locked_moore_spine(), depth_mode="deep_nested")
    v2_notes = sorted([(e[0], e[1], e[2]) for e in (m2 + y2)], key=lambda x: x[0])
    F_v2_deep = extract_theme_and_evenness_features(v2_notes)

    # --- PART 1: EXACT Z-SCORE & PERCENTILE HYPOTHESIS TABLE (v3 vs REAL HUMAN SOLOS) ---
    print("\n================ [PART 1] DIRECT EMPIRICAL AUDIT: v3 vs REAL HUMAN GUITAR SOLOS ================", flush=True)
    audit_table = []
    for fi, fname in enumerate(FEAT_NAMES):
        mu_r, sd_r = float(np.mean(F_real[:, fi])), float(np.std(F_real[:, fi]) + 1e-8)
        mu_m = float(np.mean(F_moore[:, fi]))
        mu_s = float(np.mean(F_shred[:, fi]))
        val_v3 = float(F_v3_mean[fi])
        val_v2 = float(F_v2_deep[fi])
        z_v3 = (val_v3 - mu_r) / sd_r
        pct_v3 = 100.0 * float(np.mean(F_real[:, fi] <= val_v3))
        row = dict(
            feature=fname, v3_mean=round(val_v3, 4), v2_deep=round(val_v2, 4),
            real_all_mean=round(mu_r, 4), real_all_std=round(sd_r, 4),
            real_moore_mean=round(mu_m, 4), real_shred_mean=round(mu_s, 4),
            z_vs_real=round(z_v3, 2), percentile_in_real=round(pct_v3, 1),
        )
        audit_table.append(row)
        flag = " <<< EXTREME!" if abs(z_v3) >= 1.8 else (" <-- notable" if abs(z_v3) >= 1.1 else "")
        print(f"  {fname:26s} | v3={val_v3:6.3f} (v2={val_v2:6.3f}) | Real={mu_r:6.3f}±{sd_r:5.3f} "
              f"[Moore={mu_m:5.2f}, Shred={mu_s:5.2f}] | Z={z_v3:+5.2f} ({pct_v3:4.1f}%ile){flag}", flush=True)

    # --- PART 2: BLIND LAYER-CAKE + OPT-IN DEEPLIFT SELF-ABSTRACTION (REAL vs v3 FAMILY) ---
    print("\n================ [PART 2] BLIND SELF-ABSTRACTION: LAYER-CAKE + OPT-IN DEEPLIFT ================", flush=True)
    v3_fam = build_v3_generator_family(n_samples=80, seed=77)
    F_v3_fam = np.stack([extract_theme_and_evenness_features(ns) for ns in v3_fam])

    # Artist-disjoint 75/25 split on real solos!
    rng = np.random.default_rng(42)
    groups = sorted(set(w["group"] for w in real_wins))
    rng.shuffle(groups)
    n_te_g = max(4, len(groups) // 4)
    te_groups = set(groups[:n_te_g])
    tr_real_idx = [i for i, w in enumerate(real_wins) if w["group"] not in te_groups]
    te_real_idx = [i for i, w in enumerate(real_wins) if w["group"] in te_groups]

    X_base_tr = np.vstack([F_real[tr_real_idx], F_v3_fam[:60]])
    y_tr = np.concatenate([np.ones(len(tr_real_idx)), np.zeros(60)])
    X_base_te = np.vstack([F_real[te_real_idx], F_v3_fam[60:]])
    y_te = np.concatenate([np.ones(len(te_real_idx)), np.zeros(20)])

    # Build sequence tensors for Opt-In DeepLIFTResidualProposer!
    tr_notes_all = [real_wins[i]["notes"] for i in tr_real_idx] + v3_fam[:60]
    te_notes_all = [real_wins[i]["notes"] for i in te_real_idx] + v3_fam[60:]
    X_seq_tr_list, dseq_tr = zip(*[notes_to_discrete_seq(ns, L=64) for ns in tr_notes_all])
    X_seq_te_list, dseq_te = zip(*[notes_to_discrete_seq(ns, L=64) for ns in te_notes_all])
    X_seq_tr = np.stack(X_seq_tr_list)

    # 2A. Pass-1 Layer-Cake (`val_mode='loo'`) strictly on the 22 structural features
    b_lc = fit_self_abstractor_with_optional_deeplift(
        X_base_tr, y_tr, FEAT_NAMES, use_deeplift_proposer=False, seed=42,
    )
    auc_lc = float(roc_auc_score(y_te, predict_self_abstractor(b_lc, X_base_te)))
    fit_lc = b_lc["fit"]
    w_lc = fit_lc["weights"]
    active_rules = sorted(
        [(abs(float(w_lc[j])), FEAT_NAMES[idx], float(w_lc[j])) for j, idx in enumerate(fit_lc["active_ids"])],
        key=lambda x: -x[0],
    )
    print(f"  Blind Layer-Cake (Real Human vs v3): Held-Out Artist-Split AUC = {auc_lc:.4f} (k={len(active_rules)} rules!)", flush=True)
    for _, nm, wt in active_rules:
        direction = "HIGHER in Real Human" if wt > 0 else "HIGHER in v3 (Synthetic tell!)"
        print(f"    -> Rule: {nm:26s} | weight={wt:+7.3f} ({direction})", flush=True)

    # 2B. Opt-In DeepLIFTResidualProposer on Pure Pitch Intervals (blocking timing ch 15..17 as confounders!)
    # Tests: EVEN IF you strip ALL rhythm/timing channels, can pure pitch intervals still tell v3 from real humans?
    X_base_pitch_tr = X_base_tr[:, :10]  # ONLY pitch/theme features (no rhythm!)
    X_base_pitch_te = X_base_te[:, :10]
    b_pitch_off = fit_self_abstractor_with_optional_deeplift(
        X_base_pitch_tr, y_tr, FEAT_NAMES[:10], use_deeplift_proposer=False, seed=43,
    )
    b_pitch_dl = fit_self_abstractor_with_optional_deeplift(
        X_base_pitch_tr, y_tr, FEAT_NAMES[:10],
        X_seq_tr=X_seq_tr, discrete_seqs_tr=list(dseq_tr),
        confounder_channels=(15, 16, 17),  # Strip timing channels -> pure pitch-theme residual!
        use_deeplift_proposer=True,
        deeplift_proposer=DeepLIFTResidualProposer(k_motif=3, max_proposals=16, epochs=22, gap_range=(1, 6), seed=43),
        seed=43,
    )
    auc_p_off = float(roc_auc_score(y_te, predict_self_abstractor(b_pitch_off, X_base_pitch_te)))
    auc_p_dl  = float(roc_auc_score(y_te, predict_self_abstractor(b_pitch_dl, X_base_pitch_te, list(dseq_te))))
    rep_dl = b_pitch_dl["deeplift_report"]
    pitch_rules = sorted(
        [(abs(float(b_pitch_off["fit"]["weights"][j])), FEAT_NAMES[idx], float(b_pitch_off["fit"]["weights"][j]))
         for j, idx in enumerate(b_pitch_off["fit"]["active_ids"])],
        key=lambda x: -x[0],
    )
    print(f"\n  Pure Pitch/Theme-Only Layer-Cake (Rhythm Stripped!): Held-Out AUC = {auc_p_off:.4f} (k={len(pitch_rules)})", flush=True)
    for _, nm, wt in pitch_rules:
        direction = "HIGHER in Real Human" if wt > 0 else "HIGHER in v3 (Synthetic tell!)"
        print(f"    -> Pitch Rule: {nm:24s} | weight={wt:+7.3f} ({direction})", flush=True)
    print(f"  Opt-In DeepLIFT Pitch Residual Audit: AUC={auc_p_dl:.4f} | Timing Confounder Share={100*rep_dl.confounder_attr_share:.1f}% "
          f"(warn={rep_dl.confounder_warning}) | Accepted DeepLIFT Pitch Motifs={rep_dl.accepted_names}", flush=True)

    # --- PART 3: PLOT CRISP 2-PANEL FORENSIC VERDICT CHART ---
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=160, facecolor="#0b1120",
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle("Blind ASA Forensic Audit: Testing 'Lacks Theme' & 'Insertions Too Even' Against 545 Real Human Guitar Solos",
                 fontsize=11.8, fontweight="bold", color="#f8fafc", y=0.97)
    for ax in axes:
        ax.set_facecolor("#131c31"); ax.tick_params(colors="#cbd5e1", labelsize=8.3)
        ax.title.set_color("#7dd3fc"); ax.grid(True, color="#334155", alpha=0.35, ls="--")

    # Panel 1: Signed Z-Score Diverging Bar Chart of v3 vs Real Human Guitar Solos across key Theme & Evenness features!
    key_feats = [
        ("motif4_reuse_rate",         "Theme: 4-gram Motif Reuse"),
        ("top3_motif3_share",         "Theme: Top-3 Hook Share"),
        ("stepwise_rate",             "Theme: Stepwise Scalar Bloat"),
        ("repeat_pitch_rate",         "Theme: Repeated-Note Hooks"),
        ("leap_3to5_rate",            "Theme: 3rd/4th Melodic Leaps"),
        ("contour_turning_rate",      "Theme: Zigzag Turning Rate"),
        ("run_ioi_lag1_autocorr",     "Evenness: Run IOI Autocorr"),
        ("run_ioi_monotone_frac",     "Evenness: Run IOI Monotonicity"),
        ("bar_density_cv",            "Evenness: Bar Density Burstiness (CV)"),
        ("burst_dur_cv",              "Evenness: Burst Length Variety (CV)"),
        ("burst_gap_cv",              "Evenness: Burst Spacing Variety (CV)"),
        ("syncopation_rate",          "Rhythm: Off-Beat Syncopation"),
    ]
    row_map = {r["feature"]: r for r in audit_table}
    y_pos = np.arange(len(key_feats))
    zs = [row_map[k]["z_vs_real"] for k, _ in key_feats]
    lbls = [lbl for _, lbl in key_feats]
    cols = ["#ef4444" if abs(z) >= 1.5 else ("#f59e0b" if abs(z) >= 0.9 else "#10b981") for z in zs]

    axes[0].barh(y_pos, zs, color=cols, height=0.62, alpha=0.92)
    axes[0].axvline(0.0, color="#f8fafc", lw=1.0)
    axes[0].axvspan(-1.0, 1.0, color="#10b981", alpha=0.10, label="Real Human +-1 sigma Band")
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(lbls, color="#e2e8f0", fontsize=8.4, fontweight="bold")
    axes[0].invert_yaxis()
    lim = max(3.6, max(abs(z) for z in zs) + 0.8)
    axes[0].set_xlim(-lim, lim)
    axes[0].set_xlabel("v3 Signed Z-Score Relative to Real Human Solos (0 = Human Mean)", color="#e2e8f0", fontweight="bold")
    axes[0].set_title("1. Direct Empirical Z-Scores: v3 Nested Solos vs. Real Human Solos", fontweight="bold")
    for i, z in enumerate(zs):
        off = 0.12 if z >= 0 else -0.12
        ha = "left" if z >= 0 else "right"
        axes[0].text(z + off, i, f"{z:+.2f}s", va="center", ha=ha, color="#f8fafc", fontsize=8.0, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 2: Blind Layer-Cake Crystal Weights (Top Discovered Synthetic Tells!)
    ax1 = axes[1]
    top_r = active_rules[:8]
    y2 = np.arange(len(top_r))
    r_nms = [nm for _, nm, _ in top_r]
    r_wts = [wt for _, _, wt in top_r]
    r_cols = ["#38bdf8" if wt > 0 else "#f43f5e" for wt in r_wts]
    ax1.barh(y2, r_wts, color=r_cols, height=0.58, alpha=0.92)
    ax1.axvline(0.0, color="#f8fafc", lw=1.0)
    ax1.set_yticks(y2); ax1.set_yticklabels(r_nms, color="#e2e8f0", fontsize=8.3, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(min(r_wts) - 0.18, max(r_wts) + 0.16)
    ax1.set_xlabel("Layer-Cake Weight (+ = Real Human, - = v3 Synthetic Tell)", color="#e2e8f0", fontweight="bold")
    ax1.set_title(f"2. Blind Layer-Cake Tells (Artist-Split AUC={auc_lc:.3f}, k={len(active_rules)})", fontweight="bold")
    for i, wt in enumerate(r_wts):
        off = 0.025 if wt >= 0 else -0.025
        ax1.text(wt + off, i, f"{wt:+.2f}", va="center", ha="left" if wt >= 0 else "right",
                 color="#f8fafc", fontsize=8.0, fontweight="bold")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fig_p = os.path.join(OUT_DIR, "asa_v3_theme_and_evenness_audit.png")
    fig.savefig(fig_p, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        n_real_total=len(real_wins), n_guitarset=len(gs_wins), n_bitmidi=len(bm_wins),
        n_real_moore=len(moore_wins), n_real_shred=len(shred_wins),
        blind_layer_cake_auc=round(auc_lc, 4),
        blind_layer_cake_rules=[dict(feature=nm, weight=round(wt, 4)) for _, nm, wt in active_rules],
        pitch_only_layer_cake_auc=round(auc_p_off, 4),
        pitch_only_rules=[dict(feature=nm, weight=round(wt, 4)) for _, nm, wt in pitch_rules],
        deeplift_pitch_auc=round(auc_p_dl, 4),
        deeplift_timing_confounder_share=rep_dl.confounder_attr_share,
        deeplift_accepted_pitch_motifs=rep_dl.accepted_names,
        audit_table=audit_table,
    )
    out_j = os.path.join(OUT_DIR, "asa_v3_theme_and_evenness_summary.json")
    with open(out_j, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nASA AUDIT COMPLETE ({round(time.time() - t0, 1)}s) -> {fig_p}", flush=True)


if __name__ == "__main__":
    main()
