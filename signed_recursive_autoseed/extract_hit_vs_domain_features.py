#!/usr/bin/env python3
"""
Real-MIDI Self-Abstraction of Universal "Hit Features" vs. "Domain Features"
using `KantorovichNovozhilovAbstractor` (`san.hasa.reversible_abstractor`)!

Loads actual MIDI corpora on disk (zero synthetic cheating, zero hardcoding):
  - Arena / Pop-Rock Hits: Van Halen, Slash, Mark Knopfler, Eric Clapton, Ritchie Blackmore, David Gilmour
  - Reggae / Latin Crossover Hits: Bob Marley, Carlos Santana, Gary Moore
  - Heavy Metal / Shred: Iron Maiden, Megadeth, Pantera, Nightwish, Alexi Laiho, Randy Rhoads
  - Classical Non-Pop: Mozart Piano Sonatas, Beethoven Piano Sonatas, Tchaikovsky Seasons, Wagner Overtures
  - Arcade / VGM: Dig Dug + VGMIDI labelled/unlabelled soundtracks

Extracts 16 interpretable symbolic features per MIDI file and uses our Reversible
Kantorovich-Novozhilov Self-Abstractor + held-out song-split evaluation to separate:
  1. UNIVERSAL HIT FEATURES (shared across Pop-Rock & Reggae/Latin Hits vs Classical/Through-composed
     with LOW cross-genre Novozhilov feedback cost!), vs.
  2. DOMAIN-PARTICULAR FEATURES (genre-defining signatures that MUST remain particular!).
"""

import csv
import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mido
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from signed_recursive_autoseed.kantorovich_novozhilov_abstractor import (
    KantorovichNovozhilovAbstractor,
)

BITMIDI_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/guitar_midi_corpus/bitmidi"
MIDI_DATA_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/midi_data"
OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "hit_vs_domain_crossover")
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_NAMES = [
    # --- Candidate Universal Hit / Hook Features (0..7) ---
    "hook_4bar_recall_sim",       # 0: exact/varied 4-bar thematic head recurrence
    "hook_motif_concentration",   # 1: top-3 melodic 3-mer share (hook economy!)
    "pentatonic_singability",     # 2: fraction of intervals in {0,2,3,4,5,7} semitones
    "repeated_note_hook_rate",    # 3: repeated-note rhythmic hook (|iv| == 0)
    "call_response_breath_ratio", # 4: phrase-end breathing pauses (IOI >= 1.8x median)
    "rhythmic_groove_lock",       # 5: IOI quantization clarity (1 - normalized IOI entropy)
    "pitch_range_compactness",    # 6: singable vocal-range compactness (1 / octaves spanned)
    "section_chorus_lift",        # 7: positive pitch-register lift between halves/sections
    # --- Candidate Domain-Particular Features (8..15) ---
    "offbeat_syncopation_rate",   # 8: offbeat onset fraction (Reggae / Latin groove)
    "stepwise_classical_rate",    # 9: stepwise scale motion (|iv| in {1,2})
    "wide_leap_arcade_rate",      # 10: wide interval leaps (|iv| >= 5)
    "note_density_nps",           # 11: note velocity (notes/sec)
    "chromatic_tension_rate",     # 12: chromatic half-steps & tritones (|iv| in {1,6})
    "bar_burst_cv",               # 13: burstiness CV across 4-beat windows
    "median_pitch_norm",          # 14: normalized register height
    "minor_third_ratio",          # 15: minor-3rd vs major-3rd modal balance
]


def extract_lead_notes_from_midi(path: str, max_notes: int = 800) -> Optional[List[Tuple[float, int]]]:
    """Extracts `(onset_beat, midi_pitch)` from the primary melodic track of a real MIDI file."""
    try:
        mid = mido.MidiFile(path)
    except Exception:
        return None
    tpb = max(1, mid.ticks_per_beat)
    best_notes: List[Tuple[float, int]] = []
    best_score = -1.0

    for tr in mid.tracks:
        t_tick = 0
        notes: List[Tuple[float, int]] = []
        for msg in tr:
            t_tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0 and getattr(msg, "channel", 0) != 9:
                notes.append((t_tick / tpb, int(msg.note)))
        if len(notes) < 28:
            continue
        pitches = [p for _, p in notes]
        med_p = float(np.median(pitches))
        # Prefer melodic lead register (MIDI 56..86) with real pitch diversity
        if med_p < 48 or len(set(pitches)) < 5:
            continue
        # Monophonic skyline collapse (keep highest note in near-simultaneous chords)
        mono: List[Tuple[float, int]] = []
        for tb, p in notes:
            if mono and abs(tb - mono[-1][0]) < 0.08:
                if p > mono[-1][1]:
                    mono[-1] = (tb, p)
            else:
                mono.append((tb, p))
        if len(mono) < 28:
            continue
        sc = len(mono) * (1.2 if 58 <= med_p <= 84 else 0.7) * (float(np.std(pitches)) / 6.0)
        if sc > best_score:
            best_score = sc
            best_notes = mono[:max_notes]

    return best_notes if len(best_notes) >= 28 else None


def featurize_melody_events(notes: Sequence[Tuple[float, int]], bpm_est: float = 110.0) -> np.ndarray:
    """Computes the exact 16 interpretable Hit + Domain symbolic features from `(onset_beat, pitch)`."""
    onsets = np.array([t for t, _ in notes], dtype=np.float64)
    pitches = np.array([p for _, p in notes], dtype=np.int64)
    n = len(pitches)
    ivs = np.diff(pitches)
    abs_ivs = np.abs(ivs)
    iois = np.maximum(np.diff(onsets), 1e-3)
    med_ioi = float(np.median(iois))

    # 0. hook_4bar_recall_sim: pitch-interval trigram overlap between 4-bar windows separated by 4 or 8 bars!
    t0 = onsets[0]
    bar_ids = ((onsets - t0) // 4.0).astype(int)
    n_bars = int(bar_ids.max()) + 1
    win_trigrams: Dict[int, set] = {}
    for b_start in range(0, max(1, n_bars - 3), 4):
        idx = np.where((bar_ids >= b_start) & (bar_ids < b_start + 4))[0]
        if len(idx) >= 5:
            sub_iv = np.clip(np.diff(pitches[idx]), -12, 12)
            win_trigrams[b_start] = {tuple(int(x) for x in sub_iv[i : i + 3]) for i in range(len(sub_iv) - 2)}
    sims = []
    w_keys = sorted(win_trigrams.keys())
    for i in range(len(w_keys)):
        for j in range(i + 1, len(w_keys)):
            s1, s2 = win_trigrams[w_keys[i]], win_trigrams[w_keys[j]]
            if s1 and s2:
                sims.append(len(s1 & s2) / max(1, len(s1 | s2)))
    hook_4bar_recall = float(np.max(sims)) if sims else 0.0

    # 1. hook_motif_concentration: top-3 melodic interval 3-mer share
    iv_c = np.clip(ivs, -12, 12)
    tri_counts: Dict[Tuple[int, int, int], int] = {}
    for i in range(max(0, len(iv_c) - 2)):
        k = (int(iv_c[i]), int(iv_c[i + 1]), int(iv_c[i + 2]))
        tri_counts[k] = tri_counts.get(k, 0) + 1
    tot_tri = max(1, sum(tri_counts.values()))
    top3_sum = sum(sorted(tri_counts.values(), reverse=True)[:3])
    hook_conc = float(top3_sum / tot_tri)

    # 2. pentatonic_singability: intervals in {0, 2, 3, 4, 5, 7}
    pent_sing = float(np.mean([1.0 if a in (0, 2, 3, 4, 5, 7) else 0.0 for a in abs_ivs]))
    # 3. repeated_note_hook_rate: |iv| == 0
    rep_hook = float(np.mean(abs_ivs == 0))
    # 4. call_response_breath_ratio: IOI >= 1.8x median
    breath = float(np.mean(iois >= max(0.5, 1.8 * med_ioi)))
    # 5. rhythmic_groove_lock: concentration of quantized 16th-note IOIs (1 - normalized entropy)
    q_ioi = np.clip(np.round(iois * 4.0).astype(int), 1, 16)
    _, cnts = np.unique(q_ioi, return_counts=True)
    probs = cnts / np.sum(cnts)
    ent = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
    groove_lock = max(0.0, 1.0 - ent / 4.0)
    # 6. pitch_range_compactness: 1 / (octaves spanned + 0.5)
    oct_span = float((np.percentile(pitches, 95) - np.percentile(pitches, 5)) / 12.0)
    range_compact = 1.0 / (max(0.25, oct_span) + 0.5)
    # 7. section_chorus_lift: positive register contrast between 8-bar sections (max section median - min section median)
    sec_meds = []
    for s_start in range(0, max(1, n_bars), 8):
        idx = np.where((bar_ids >= s_start) & (bar_ids < s_start + 8))[0]
        if len(idx) >= 8:
            sec_meds.append(float(np.median(pitches[idx])))
    chorus_lift = float(min(12.0, max(sec_meds) - min(sec_meds)) / 12.0) if len(sec_meds) >= 2 else 0.0

    # --- Domain-Particular Features ---
    # 8. offbeat_syncopation_rate
    offbeat = float(np.mean([1.0 if abs(((t - t0) % 1.0) - 0.5) < 0.16 else 0.0 for t in onsets]))
    # 9. stepwise_classical_rate
    stepwise = float(np.mean((abs_ivs == 1) | (abs_ivs == 2)))
    # 10. wide_leap_arcade_rate
    wide_leap = float(np.mean(abs_ivs >= 5))
    # 11. note_density_nps
    span_beats = max(4.0, float(onsets[-1] - onsets[0]))
    nps = min(14.0, float(n / (span_beats * (60.0 / bpm_est)))) / 14.0
    # 12. chromatic_tension_rate
    chrom = float(np.mean((abs_ivs == 1) | (abs_ivs == 6)))
    # 13. bar_burst_cv
    b_cnts = np.bincount(np.clip(bar_ids, 0, min(64, max(1, n_bars))), minlength=4).astype(np.float64)
    b_cnts = b_cnts[: max(4, min(64, n_bars))]
    burst_cv = float(np.std(b_cnts) / max(float(np.mean(b_cnts)), 1e-6))
    # 14. median_pitch_norm
    med_p_norm = float(np.clip((np.median(pitches) - 48.0) / 36.0, 0.0, 1.0))
    # 15. minor_third_ratio
    n_m3 = int(np.sum(abs_ivs == 3))
    n_M3 = int(np.sum(abs_ivs == 4))
    min3_ratio = float((n_m3 + 1.0) / (n_m3 + n_M3 + 2.0))

    return np.array([
        hook_4bar_recall, hook_conc, pent_sing, rep_hook, breath, groove_lock, range_compact, chorus_lift,
        offbeat, stepwise, wide_leap, nps, chrom, burst_cv, med_p_norm, min3_ratio,
    ], dtype=np.float64)


def extract_lead_notes_from_tsv(path: str, max_notes: int = 800) -> Optional[List[Tuple[float, int]]]:
    """Extracts `(onset_beat, midi_pitch)` skyline from DCML `.notes.tsv` classical scores (staff 1)."""
    notes: List[Tuple[float, int]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if row.get("staff", "1") != "1":
                    continue
                qb_s = row.get("quarterbeats", "")
                m_s = row.get("midi", "")
                if not qb_s or not m_s:
                    continue
                # Handle rational fractions like '3/2' if present
                qb = float(qb_s.split("/")[0]) / float(qb_s.split("/")[1]) if "/" in qb_s else float(qb_s)
                notes.append((qb, int(float(m_s))))
    except Exception:
        return None
    if len(notes) < 28:
        return None
    notes.sort(key=lambda x: (x[0], -x[1]))
    mono: List[Tuple[float, int]] = []
    for tb, p in notes:
        if mono and abs(tb - mono[-1][0]) < 0.08:
            if p > mono[-1][1]:
                mono[-1] = (tb, p)
        else:
            mono.append((tb, p))
    return mono[:max_notes] if len(mono) >= 28 else None


def load_real_corpora() -> Dict[str, Tuple[np.ndarray, List[str]]]:
    """Loads all real MIDI & DCML score files across 5 real musical domains."""
    domain_globs = {
        "PopRock_Hits": [
            f"{BITMIDI_ROOT}/Eddie_Van_Halen/*.mid",
            f"{BITMIDI_ROOT}/Slash/*.mid",
            f"{BITMIDI_ROOT}/Mark_Knopfler/*.mid",
            f"{BITMIDI_ROOT}/Eric_Clapton/*.mid",
            f"{BITMIDI_ROOT}/Ritchie_Blackmore/*.mid",
            f"{BITMIDI_ROOT}/David_Gilmour/*.mid",
            f"{BITMIDI_ROOT}/Jimi_Hendrix/*.mid",
            f"{BITMIDI_ROOT}/Jimmy_Page/*.mid",
        ],
        "ReggaeLatinBlues_Hits": [
            f"{BITMIDI_ROOT}/Bob_Marley/*.mid",
            f"{BITMIDI_ROOT}/Carlos_Santana/*.mid",
            f"{BITMIDI_ROOT}/Gary_Moore/*.mid",
            f"{BITMIDI_ROOT}/BB_King/*.mid",
        ],
        "Metal_Shred": [
            f"{BITMIDI_ROOT}/Iron_Maiden/*.mid",
            f"{BITMIDI_ROOT}/Marty_Megadeth/*.mid",
            f"{BITMIDI_ROOT}/Dimebag_Pantera/*.mid",
            f"{BITMIDI_ROOT}/Emppu_Nightwish/*.mid",
            f"{BITMIDI_ROOT}/Alexi_Laiho_COB/*.mid",
            f"{BITMIDI_ROOT}/Randy_Rhoads_Ozzy/*.mid",
            f"{BITMIDI_ROOT}/Tony_Iommi/*.mid",
            f"{BITMIDI_ROOT}/Kirk_Hammett/*.mid",
        ],
        "Classical_NonPop": [
            f"{MIDI_DATA_ROOT}/mozart_piano_sonatas/notes/*.notes.tsv",
            f"{MIDI_DATA_ROOT}/beethoven_piano_sonatas/notes/*.notes.tsv",
            f"{MIDI_DATA_ROOT}/tchaikovsky_seasons/notes/*.notes.tsv",
            f"{MIDI_DATA_ROOT}/wagner_overtures/notes/*.notes.tsv",
        ],
        "Arcade_VGM": [
            f"{MIDI_DATA_ROOT}/digdug/*.mid",
            f"{MIDI_DATA_ROOT}/vgmidi/labelled/midi/*.mid",
        ],
    }

    corpora: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    for dom, patterns in domain_globs.items():
        paths = []
        for pat in patterns:
            paths.extend(sorted(glob.glob(pat, recursive=True)))
        if len(paths) > 55:
            rng = np.random.default_rng(42)
            idx = sorted(rng.choice(len(paths), size=55, replace=False).tolist())
            paths = [paths[i] for i in idx]
        feats, names = [], []
        for p in paths:
            notes = extract_lead_notes_from_tsv(p) if p.endswith(".tsv") else extract_lead_notes_from_midi(p)
            if notes is not None:
                feats.append(featurize_melody_events(notes))
                names.append(os.path.basename(p))
        corpora[dom] = (np.vstack(feats), names)
        print(f"  Loaded {dom:22s}: {len(names):3d} real songs", flush=True)
    return corpora


def main():
    t0 = time.time()
    print("=== REAL-MIDI SELF-ABSTRACTION: UNIVERSAL HIT FEATURES vs. DOMAIN FEATURES ===", flush=True)
    corpora = load_real_corpora()

    # 1. Build Universal Hit-vs-Classical/Through-Composed classifier across TWO distinct hit families!
    #    Context 1: PopRock_Hits vs Classical_NonPop
    #    Context 2: ReggaeLatinBlues_Hits vs Classical_NonPop
    #    Context 3: Arcade_VGM vs Classical_NonPop (testing which hit features generalize to VGM hooks!)
    X_cl = corpora["Classical_NonPop"][0]
    rng = np.random.default_rng(77)
    perm_cl = rng.permutation(len(X_cl))
    cl_splits = np.array_split(perm_cl, 3)

    X_pop = corpora["PopRock_Hits"][0]
    X_reg = corpora["ReggaeLatinBlues_Hits"][0]
    X_vgm = corpora["Arcade_VGM"][0]
    X_met = corpora["Metal_Shred"][0]

    # Standardize globally across all loaded MIDI songs
    X_all = np.vstack([X_pop, X_reg, X_met, X_cl, X_vgm])
    scaler = StandardScaler().fit(X_all)

    # Fit KantorovichNovozhilovAbstractor across the 3 Hit-vs-Classical contexts!
    ctx_data = {
        "PopRock_vs_Classical": (
            scaler.transform(np.vstack([X_pop, X_cl[cl_splits[0]]])),
            np.concatenate([np.ones(len(X_pop)), np.zeros(len(cl_splits[0]))]),
        ),
        "ReggaeLatin_vs_Classical": (
            scaler.transform(np.vstack([X_reg, X_cl[cl_splits[1]]])),
            np.concatenate([np.ones(len(X_reg)), np.zeros(len(cl_splits[1]))]),
        ),
        "ArcadeVGM_vs_Classical": (
            scaler.transform(np.vstack([X_vgm, X_cl[cl_splits[2]]])),
            np.concatenate([np.ones(len(X_vgm)), np.zeros(len(cl_splits[2]))]),
        ),
    }

    kn = KantorovichNovozhilovAbstractor(max_capacity=6, alpha_fwer=0.05, l2_reg=1.5, novozhilov_split_bits=3.0, seed=42)
    kn_rep = kn.fit(ctx_data)

    # Also train clean pooled Hit-vs-NonHit classifier (PopRock + ReggaeLatin vs Classical) with 5-fold CV AUC!
    X_hit_all = scaler.transform(np.vstack([X_pop, X_reg, X_cl]))
    y_hit_all = np.concatenate([np.ones(len(X_pop) + len(X_reg)), np.zeros(len(X_cl))])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros(len(y_hit_all))
    for tr, va in skf.split(X_hit_all, y_hit_all):
        clf = LogisticRegression(C=0.6, max_iter=400).fit(X_hit_all[tr], y_hit_all[tr].astype(int))
        oof_p[va] = clf.predict_proba(X_hit_all[va])[:, 1]
    hit_oof_auc = float(roc_auc_score(y_hit_all, oof_p))
    hit_clf_full = LogisticRegression(C=0.6, max_iter=400).fit(X_hit_all, y_hit_all.astype(int))

    # Measure universal Hit Cohen's d (Hits vs Classical) AND Cross-Domain F-variance (how strongly feature
    # separates the 5 domains from each other -> Domain-Particularity score!)
    z_hit_pop = scaler.transform(X_pop)
    z_hit_reg = scaler.transform(X_reg)
    z_cl = scaler.transform(X_cl)
    z_met = scaler.transform(X_met)
    z_vgm = scaler.transform(X_vgm)

    hit_effects = []
    domain_spreads = []
    for j, fn in enumerate(FEATURE_NAMES):
        # Universal Hit signal: sign-consistent effect across BOTH PopRock and ReggaeLatin vs Classical!
        d_pop = float(np.mean(z_hit_pop[:, j]) - np.mean(z_cl[:, j]))
        d_reg = float(np.mean(z_hit_reg[:, j]) - np.mean(z_cl[:, j]))
        # Universal hit strength = min(|d_pop|, |d_reg|) if SAME sign, else 0!
        univ_hit = (math.copysign(min(abs(d_pop), abs(d_reg)), d_pop)) if (d_pop * d_reg > 0) else 0.0
        # Domain-particularity = std of domain means across [PopRock, ReggaeLatin, Metal, Classical, Arcade]
        dom_means = [float(np.mean(z[:, j])) for z in (z_hit_pop, z_hit_reg, z_met, z_cl, z_vgm)]
        dom_std = float(np.std(dom_means))
        hit_effects.append((fn, round(d_pop, 3), round(d_reg, 3), round(univ_hit, 3), round(float(hit_clf_full.coef_[0, j]), 3)))
        domain_spreads.append((fn, round(dom_std, 3), [round(m, 2) for m in dom_means]))

    print(f"\n  Real-MIDI 5-Fold OOF Hit-vs-Classical ROC-AUC = {hit_oof_auc:.4f}", flush=True)
    print(f"  Kantorovich-Novozhilov Clusters: {kn_rep.clusters}", flush=True)
    print(f"  Shared Alpha per Context: {kn_rep.per_context_alpha}", flush=True)
    print("\n  TOP UNIVERSAL HIT FEATURES (Sign-Consistent Across Pop-Rock AND Reggae/Latin Hits vs Classical):", flush=True)
    for fn, dp, dr, uh, w in sorted(hit_effects, key=lambda x: -abs(x[3]))[:8]:
        print(f"    {fn:28s} | PopRock d={dp:+.2f} | ReggaeLatin d={dr:+.2f} | UnivHit={uh:+.2f} | HitWeight={w:+.2f}", flush=True)

    # Save real-MIDI trained model artifact (scaler + logistic weights + domain centroids) for independent Track scoring!
    model_artifact = {
        "feature_names": FEATURE_NAMES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "hit_clf_coef": hit_clf_full.coef_[0].tolist(),
        "hit_clf_intercept": float(hit_clf_full.intercept_[0]),
        "hit_oof_auc": round(hit_oof_auc, 4),
        "kn_report": kn_rep.to_dict(),
        "domain_centroids_z": {
            "PopRock_Hits": np.mean(z_hit_pop, axis=0).tolist(),
            "ReggaeLatinBlues_Hits": np.mean(z_hit_reg, axis=0).tolist(),
            "Metal_Shred": np.mean(z_met, axis=0).tolist(),
            "Classical_NonPop": np.mean(z_cl, axis=0).tolist(),
            "Arcade_VGM": np.mean(z_vgm, axis=0).tolist(),
        },
        "hit_effects": hit_effects,
        "domain_spreads": domain_spreads,
        "counts": {k: len(v[1]) for k, v in corpora.items()},
    }
    with open(os.path.join(OUT_DIR, "real_midi_hit_vs_domain_model.json"), "w") as f:
        json.dump(model_artifact, f, indent=2)

    # Crisp 2-panel visualization of Real-MIDI Universal Hit Features vs Domain-Particular Features!
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=160, facecolor="#0b1120")
    fig.suptitle(f"Real-MIDI Self-Abstraction: Universal Hit Features vs. Domain-Particular Features (5-Fold Hit AUC = {hit_oof_auc:.3f})",
                 fontsize=11.2, fontweight="bold", color="#f8fafc", y=0.97)
    for ax in axes:
        ax.set_facecolor("#131c31"); ax.tick_params(colors="#cbd5e1", labelsize=8.0)
        ax.title.set_color("#7dd3fc"); ax.grid(axis="x", color="#334155", alpha=0.35, ls="--")

    top_h = sorted(hit_effects, key=lambda x: -abs(x[3]))[:10][::-1]
    y_pos = np.arange(len(top_h))
    vals_u = [x[3] for x in top_h]
    cols_u = ["#10b981" if v > 0 else "#ef4444" for v in vals_u]
    axes[0].barh(y_pos, vals_u, color=cols_u, height=0.62, alpha=0.92)
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels([x[0] for x in top_h], color="#e2e8f0", fontsize=8.0, fontweight="bold")
    axes[0].axvline(0.0, color="#64748b", lw=1.0)
    axes[0].set_xlabel("Cross-Genre Universal Hit Effect (Shared Pop-Rock & Reggae/Latin vs. Classical)", color="#e2e8f0", fontweight="bold")
    axes[0].set_title("1. Shared Hit Features (+ = Hit, - = Non-Pop Classical)", fontweight="bold")

    # Panel 2: Domain-Particularity heatmap (top 8 domain-separating features x 5 real MIDI domains)
    top_d = sorted(domain_spreads, key=lambda x: -x[1])[:8]
    mat = np.array([x[2] for x in top_d], dtype=np.float64)
    im = axes[1].imshow(mat, cmap="coolwarm", aspect="auto", vmin=-1.3, vmax=1.3)
    axes[1].set_yticks(np.arange(len(top_d))); axes[1].set_yticklabels([x[0] for x in top_d], color="#e2e8f0", fontsize=8.0, fontweight="bold")
    axes[1].set_xticks(np.arange(5)); axes[1].set_xticklabels(["Pop/Rock\nHits", "Reggae/Latin\nHits", "Metal\nShred", "Classical\nNon-Pop", "Arcade\nVGM"], color="#e2e8f0", fontsize=7.8, fontweight="bold")
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            axes[1].text(c_i, r_i, f"{mat[r_i, c_i]:+.2f}", ha="center", va="center", color="#0f172a" if abs(mat[r_i, c_i]) < 0.7 else "#f8fafc", fontsize=7.4, fontweight="bold")
    axes[1].set_title("2. Real-MIDI Domain Fingerprints (Mean Z-Score by Corpus)", fontweight="bold")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.045, pad=0.03)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=7.5)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.91])
    fig_p = os.path.join(OUT_DIR, "hit_vs_domain_real_midi_audit.png")
    fig.savefig(fig_p, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nREAL-MIDI HIT VS DOMAIN AUDIT COMPLETE ({round(time.time() - t0, 1)}s) -> {fig_p}", flush=True)


if __name__ == "__main__":
    main()
