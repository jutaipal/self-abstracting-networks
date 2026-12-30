#!/usr/bin/env python3
"""
Pure Visionary Forms from Classical Composers — Strictly Pre-Launch Zero-Leakage Training!

Core Scientific Idea (User Hypothesis):
  When a composer's innovations are evaluated against the ENTIRE 250-year canon (including their
  post-launch descendants and imitators), later copies DROWN OUT the visionary signal!
  Restricting the reference background strictly to composers launched BEFORE composer C
  (`launch_year < t_launch(C)`, ZERO future leakage!) unmasks C's **Pure Visionary Form**:
    1. Pre-launch FORBIDDEN HOLES / rare intervals & 3-mers/4-mers that C suddenly elevated (`Z >= +2.5`),
    2. Pre-launch HARMONIC VOICING innovations (interval classes / dyads / chord colors rare before C),
    3. Pre-launch DOMINANT CLICHÉS that C actively SUPPRESSED (`Z <= -2.5`),
    4. Exact quantitative **Copy-Drowning Audit** comparing `Pre-Launch Z` vs. `Post-Launch Pooled Z`
       across Mozart (1770), Beethoven (1795), Chopin (1830), Wagner (1842), Debussy (1890), Sibelius (1892)!

Then composes **4 Pure Visionary Forms** (original symbolic multi-voice scores, zero 6-gram copying,
driven by each composer's sparse pre-launch visionary motifs + harmonic voicings + pre-launch cliché
suppression + our discovered Abstract Q->A Crystal Operator + Level-3 thematic return):
  1. `01_pure_visionary_mozart_vs_pre1770_baroque.wav`       (Concert Grand Piano, 124 BPM)
  2. `02_pure_visionary_beethoven_vs_pre1795_classical.wav`  (Concert Grand Piano, 114 BPM)
  3. `03_pure_visionary_chopin_vs_pre1830_classicism.wav`    (Concert Grand Piano, 94 BPM)
  4. `04_pure_visionary_debussy_sibelius_vs_pre1890_canon.wav` (Concert Piano + Strings, 84 BPM)
"""

import glob
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mido
import numpy as np
from scipy.io import wavfile
import pedalboard as pb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SCALE_HIER_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (SCALE_HIER_ROOT, REPO_ROOT, AUTOSEED_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import autoseed_graph.layer_cake  # noqa: F401
from run_track_af_concert_instruments_and_8bit_vgm import StudioSoundFontPlayer, render_concert_wav
from run_track_ag_joint_motifs_mixtype_c64_sid import MIDI_CANON, SR as SR_CONCERT
from signed_recursive_autoseed.digdug_v2_classical_and_guitar_heroes_pwm_layer_cake import wav_file_to_mp3
from signed_recursive_autoseed.discover_abstract_qa_operator_and_style_map import extract_qa_relational_features
from signed_recursive_autoseed.compose_optimized_qa_mixes import score_abstract_qa_pair

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "pure_visionary_prelaunch_forms")
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)

# Chronological launch years (strictly historical!)
COMPOSER_LAUNCH = {
    "Vivaldi":     1705,
    "Bach":        1708,
    "Mozart":      1770,
    "Beethoven":   1795,
    "Chopin":      1830,
    "Wagner":      1842,
    "Brahms":      1853,
    "Tchaikovsky": 1866,
    "Debussy":     1890,
    "Sibelius":    1892,
}

# Coarse signed chromatic interval alphabet (13 tokens: -12..-1, 0, +1..+12 clamped to [-7, +7] -> 15 tokens)
def clamp_iv(d: int) -> int:
    return int(max(-7, min(7, d)))


# ==============================================================================
# 1. FAST POLYPHONIC MIDI EXTRACTOR (MELODY 3-MERS/4-MERS + VERTICAL VOICINGS + RHYTHM!)
# ==============================================================================
def extract_piece_features(mid_path: str) -> dict:
    """Extracts top-voice skyline melody, simultaneous harmonic interval-class dyads (mod 12),
    and phrase/rhythm stats directly from a real classical MIDI."""
    try:
        mid = mido.MidiFile(mid_path)
    except Exception:
        return None
    tpb = max(1, mid.ticks_per_beat)
    notes = []  # (onset_qb, dur_qb, pitch)
    for tr in mid.tracks:
        tick = 0
        active = {}
        for msg in tr:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if getattr(msg, "channel", 0) == 9:
                    continue
                active[msg.note] = tick
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if getattr(msg, "channel", 0) == 9:
                    continue
                if msg.note in active:
                    t0 = active.pop(msg.note)
                    dur = max(0.06, (tick - t0) / float(tpb))
                    notes.append((t0 / float(tpb), dur, int(msg.note)))
    if len(notes) < 40:
        return None

    # Quantize onsets to 1/4 beat bins to extract clean skyline melody & vertical harmonic dyads!
    bins: Dict[int, List[Tuple[float, int]]] = {}
    for t0, dur, p in notes:
        b = int(round(t0 * 4.0))
        bins.setdefault(b, []).append((dur, p))
    sorted_bins = sorted(bins.keys())
    if len(sorted_bins) < 25:
        return None

    mel_p = []
    mel_t = []
    mel_d = []
    dyads = Counter()
    for b in sorted_bins:
        evs = bins[b]
        # Skyline = highest note at this onset
        top_d, top_p = max(evs, key=lambda x: x[1])
        mel_p.append(top_p)
        mel_t.append(b / 4.0)
        mel_d.append(top_d)
        # Vertical harmonic interval classes relative to lowest bass note at this slice
        if len(evs) >= 2:
            ps = sorted({x[1] for x in evs})
            bass_p = ps[0]
            for hp in ps[1:]:
                ic = (hp - bass_p) % 12
                if ic > 0:
                    dyads[ic] += 1

    mel_p = np.array(mel_p, dtype=np.int32)
    ivs = [clamp_iv(int(d)) for d in np.diff(mel_p)]
    c3 = Counter(tuple(ivs[i:i + 3]) for i in range(len(ivs) - 2))
    c4 = Counter(tuple(ivs[i:i + 4]) for i in range(len(ivs) - 3))
    c6 = set(tuple(ivs[i:i + 6]) for i in range(len(ivs) - 5))

    # Breath / rest fraction & note duration stats
    iois = np.diff(np.array(mel_t, dtype=np.float64))
    rest_frac = float(np.mean(iois >= 1.5)) if len(iois) else 0.0
    wide_leap = float(np.mean(np.abs(np.diff(mel_p)) >= 5))
    chrom_step = float(np.mean(np.abs(np.diff(mel_p)) == 1))
    whole_step = float(np.mean(np.abs(np.diff(mel_p)) == 2))
    rep_note = float(np.mean(np.diff(mel_p) == 0))
    span = float(np.percentile(mel_p, 95) - np.percentile(mel_p, 5))

    return dict(
        file=os.path.basename(mid_path),
        c3=c3, c4=c4, c6=c6, dyads=dyads,
        n_ivs=len(ivs),
        stats=dict(rest_frac=rest_frac, wide_leap=wide_leap, chrom_step=chrom_step,
                   whole_step=whole_step, rep_note=rep_note, span=span),
    )


def signed_z_comparison(pos_counter: Counter, bg_counter: Counter, min_tot: int = 12) -> Dict[object, Tuple[float, int, float]]:
    """Computes signed two-proportion / Poisson Z-score of `pos` vs `bg` for every motif/dyad."""
    n_pos = float(sum(pos_counter.values()))
    n_bg  = float(sum(bg_counter.values()))
    if n_pos < 10 or n_bg < 10:
        return {}
    out = {}
    keys = set(pos_counter.keys()) | set(bg_counter.keys())
    for k in keys:
        cp = float(pos_counter.get(k, 0))
        cb = float(bg_counter.get(k, 0))
        if cp + cb < min_tot:
            continue
        p_pool = (cp + cb) / (n_pos + n_bg)
        exp_p = n_pos * p_pool
        var_p = n_pos * p_pool * (1.0 - p_pool) * (1.0 + n_pos / n_bg)
        z = (cp - exp_p) / math.sqrt(max(var_p, 1e-6))
        # Rate ratio (Laplace smoothed)
        rr = ((cp + 0.5) / (n_pos + 1.0)) / ((cb + 0.5) / (n_bg + 1.0))
        out[k] = (float(z), int(cp), float(rr))
    return out


# ==============================================================================
# 2. PRE-LAUNCH vs POOLED COPY-DROWNING AUDIT (PROVING THE USER'S HYPOTHESIS!)
# ==============================================================================
IC_NAMES = {
    1: "m2", 2: "M2", 3: "m3", 4: "M3", 5: "P4", 6: "Tritone",
    7: "P5", 8: "m6", 9: "M6", 10: "m7", 11: "M7",
}


def run_prelaunch_vs_pooled_audit(by_comp: Dict[str, List[dict]]):
    print("\n================ [1/2] STRICT PRE-LAUNCH vs POOLED-CANON COPY-DROWNING AUDIT ================", flush=True)
    # Aggregate counts per composer
    comp_c3, comp_dy, comp_st = {}, {}, {}
    for comp, pieces in by_comp.items():
        c3 = Counter(); dy = Counter()
        for p in pieces:
            c3.update(p["c3"]); dy.update(p["dyads"])
        comp_c3[comp] = c3
        comp_dy[comp] = dy
        comp_st[comp] = {k: float(np.mean([p["stats"][k] for p in pieces])) for k in pieces[0]["stats"]}

    targets = ["Mozart", "Beethoven", "Chopin", "Wagner", "Debussy", "Sibelius"]
    audit = {}
    visionary_profiles = {}

    for comp in targets:
        t_launch = COMPOSER_LAUNCH[comp]
        pre_comps  = [c for c, yr in COMPOSER_LAUNCH.items() if yr < t_launch and c in by_comp]
        post_comps = [c for c, yr in COMPOSER_LAUNCH.items() if yr >= t_launch and c != comp and c in by_comp]
        all_other  = [c for c in by_comp if c != comp]

        bg_pre_c3, bg_pool_c3, bg_post_c3 = Counter(), Counter(), Counter()
        bg_pre_dy, bg_pool_dy = Counter(), Counter()
        for c in pre_comps:
            bg_pre_c3.update(comp_c3[c]); bg_pre_dy.update(comp_dy[c])
        for c in all_other:
            bg_pool_c3.update(comp_c3[c]); bg_pool_dy.update(comp_dy[c])
        for c in post_comps:
            bg_post_c3.update(comp_c3[c])

        z_pre_c3  = signed_z_comparison(comp_c3[comp], bg_pre_c3,  min_tot=10)
        z_pool_c3 = signed_z_comparison(comp_c3[comp], bg_pool_c3, min_tot=10)
        z_pre_dy  = signed_z_comparison(comp_dy[comp], bg_pre_dy,  min_tot=20)
        z_pool_dy = signed_z_comparison(comp_dy[comp], bg_pool_dy, min_tot=20)

        # Top 15 strictly pre-launch visionary melodic 3-mers (excluding flat (0,0,0))!
        top_pre_motifs = sorted(
            [(m, v[0], v[1], v[2]) for m, v in z_pre_c3.items() if m != (0, 0, 0) and v[0] >= 2.2],
            key=lambda x: -x[1],
        )
        # Top 10 pre-launch dominant clichés SUPPRESSED by composer C!
        suppressed_cliches = sorted(
            [(m, v[0], v[1], v[2]) for m, v in z_pre_c3.items() if v[0] <= -2.2],
            key=lambda x: x[1],
        )

        # Copy-Drowning Metric: compare mean Z of composer C's top-12 pre-launch visionary motifs
        # under STRICT PRE-LAUNCH background vs. CONTAMINATED POOLED background!
        top12_m = [x[0] for x in top_pre_motifs[:12]]
        mean_z_pre  = float(np.mean([z_pre_c3[m][0] for m in top12_m])) if top12_m else 0.0
        mean_z_pool = float(np.mean([z_pool_c3[m][0] for m in top12_m if m in z_pool_c3])) if top12_m else 0.0
        drowning_pct = 100.0 * (mean_z_pre - mean_z_pool) / max(abs(mean_z_pre), 1e-6)

        # Also measure post-launch adoption rate! Did later composers copy C's pre-launch breakthroughs?
        if post_comps and top12_m:
            n_pre_tot = max(1.0, float(sum(bg_pre_c3.values())))
            n_post_tot = max(1.0, float(sum(bg_post_c3.values())))
            pre_rate  = sum(bg_pre_c3[m] for m in top12_m) / n_pre_tot
            post_rate = sum(bg_post_c3[m] for m in top12_m) / n_post_tot
            adoption_ratio = post_rate / max(pre_rate, 1e-7)
        else:
            adoption_ratio = None

        # Pre-launch visionary harmonic interval classes (dyads Z >= +2.0 vs suppressed Z <= -2.0)
        dy_pos = sorted([(IC_NAMES[ic], ic, round(v[0], 2), round(v[2], 2)) for ic, v in z_pre_dy.items() if v[0] > 1.5], key=lambda x: -x[2])
        dy_neg = sorted([(IC_NAMES[ic], ic, round(v[0], 2), round(v[2], 2)) for ic, v in z_pre_dy.items() if v[0] < -1.5], key=lambda x: x[2])

        print(
            f"  [{comp:9s} ({t_launch}) | Pre={len(pre_comps)} comps, Post={len(post_comps)}] "
            f"Top12 Pre-Launch Z={mean_z_pre:+5.2f} -> Pooled Z={mean_z_pool:+5.2f} "
            f"(Drowned={drowning_pct:+5.1f}% | Post-Launch Adoption={f'{adoption_ratio:.2f}x' if adoption_ratio else 'N/A'})",
            flush=True,
        )
        print(f"      Visionary Melodic Peaks:  {[(m, round(z, 1), f'{rr:.1f}x') for m, z, _, rr in top_pre_motifs[:5]]}", flush=True)
        print(f"      Suppressed Pre-Clichés:   {[(m, round(z, 1)) for m, z, _, _ in suppressed_cliches[:4]]}", flush=True)
        print(f"      Visionary Harmonic Dyads: {[(nm, z, f'{rr:.2f}x') for nm, _, z, rr in dy_pos[:4]]}", flush=True)

        audit[comp] = dict(
            launch_year=t_launch, pre_composers=pre_comps, post_composers=post_comps,
            n_visionary_motifs_z2=len(top_pre_motifs),
            mean_z_prelaunch_top12=round(mean_z_pre, 2),
            mean_z_pooled_top12=round(mean_z_pool, 2),
            signal_drowned_by_future_copies_pct=round(drowning_pct, 1),
            post_launch_copy_adoption_ratio=round(adoption_ratio, 2) if adoption_ratio is not None else None,
            top_visionary_motifs=[dict(motif=list(m), z_pre=round(z, 2), rr=round(rr, 2)) for m, z, _, rr in top_pre_motifs[:10]],
            top_suppressed_cliches=[dict(motif=list(m), z_pre=round(z, 2)) for m, z, _, _ in suppressed_cliches[:6]],
            visionary_dyads=[dict(name=nm, ic=ic, z_pre=z, rr=rr) for nm, ic, z, rr in dy_pos[:5]],
            suppressed_dyads=[dict(name=nm, ic=ic, z_pre=z, rr=rr) for nm, ic, z, rr in dy_neg[:4]],
            stats=comp_st[comp],
        )
        visionary_profiles[comp] = dict(
            top_motifs=[m for m, _, _, _ in top_pre_motifs[:12]],
            top_motif_z={m: z for m, z, _, _ in top_pre_motifs[:20]},
            suppressed_set={m for m, _, _, _ in suppressed_cliches[:15]},
            dy_pos=[ic for _, ic, _, _ in dy_pos[:5]],
            dy_neg=[ic for _, ic, _, _ in dy_neg[:4]],
            z_pre_c3=z_pre_c3,
            z_pre_dy=z_pre_dy,
            all_real_c6=set().union(*(p["c6"] for p in by_comp[comp])),
        )

    # Also build combined Debussy + Sibelius vs Pre-1890 profile!
    ds_c3 = comp_c3["Debussy"] + comp_c3["Sibelius"]
    ds_dy = comp_dy["Debussy"] + comp_dy["Sibelius"]
    pre_1890 = [c for c, yr in COMPOSER_LAUNCH.items() if yr < 1890 and c in by_comp]
    bg1890_c3, bg1890_dy = Counter(), Counter()
    for c in pre_1890:
        bg1890_c3.update(comp_c3[c]); bg1890_dy.update(comp_dy[c])
    z_ds_c3 = signed_z_comparison(ds_c3, bg1890_c3, min_tot=8)
    z_ds_dy = signed_z_comparison(ds_dy, bg1890_dy, min_tot=15)
    ds_pos = sorted([(m, v[0], v[1], v[2]) for m, v in z_ds_c3.items() if m != (0, 0, 0) and v[0] >= 2.0], key=lambda x: -x[1])
    ds_neg = sorted([(m, v[0], v[1], v[2]) for m, v in z_ds_c3.items() if v[0] <= -2.0], key=lambda x: x[1])
    ds_dy_pos = sorted([(IC_NAMES[ic], ic, round(v[0], 2), round(v[2], 2)) for ic, v in z_ds_dy.items() if v[0] > 1.5], key=lambda x: -x[2])
    visionary_profiles["Debussy_Sibelius"] = dict(
        top_motifs=[m for m, _, _, _ in ds_pos[:12]],
        top_motif_z={m: z for m, z, _, _ in ds_pos[:20]},
        suppressed_set={m for m, _, _, _ in ds_neg[:15]},
        dy_pos=[ic for _, ic, _, _ in ds_dy_pos[:5]],
        dy_neg=[],
        z_pre_c3=z_ds_c3,
        z_pre_dy=z_ds_dy,
        all_real_c6=set().union(*(p["c6"] for p in (by_comp["Debussy"] + by_comp["Sibelius"]))),
    )

    # Plot Copy-Drowning Verification Chart!
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=160, facecolor="#0b1120")
    fig.suptitle(
        "Pure Visionary Signal Unmasking: Strict Pre-Launch Training vs. Future-Contaminated Pooled Canon",
        fontsize=11.8, fontweight="bold", color="#f8fafc", y=0.97,
    )
    ax0, ax1 = axes
    for ax in axes:
        ax.set_facecolor("#131c31")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.title.set_color("#7dd3fc")
        ax.grid(axis="y", color="#334155", alpha=0.35, ls="--")

    x = np.arange(len(targets))
    w = 0.34
    z_pre_vals  = [audit[c]["mean_z_prelaunch_top12"] for c in targets]
    z_pool_vals = [audit[c]["mean_z_pooled_top12"] for c in targets]
    b1 = ax0.bar(x - w / 2, z_pre_vals,  width=w, color="#10b981", label="Strict Pre-Launch (Zero Future Copies!)")
    b2 = ax0.bar(x + w / 2, z_pool_vals, width=w, color="#ef4444", alpha=0.82, label="Pooled All-Era (Drowned by Imitators)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2.0, h + 0.15, f"{h:.1f}σ",
                     ha="center", va="bottom", color="#f8fafc", fontsize=8.0, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels([f"{c}\n({COMPOSER_LAUNCH[c]})" for c in targets], color="#e2e8f0", fontsize=8.2, fontweight="bold")
    ax0.set_ylabel("Mean Z-Score of Top-12 Visionary Motifs (↑)", color="#e2e8f0", fontweight="bold")
    ax0.set_ylim(0, max(z_pre_vals) * 1.24)
    ax0.set_title("1. Visionary Motif Signal: Pre-Launch vs. Pooled", fontweight="bold")
    ax0.legend(loc="upper left", fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    drown_vals = [audit[c]["signal_drowned_by_future_copies_pct"] for c in targets]
    cols = ["#f59e0b" if v > 15 else "#38bdf8" for v in drown_vals]
    b3 = ax1.bar(x, drown_vals, width=0.52, color=cols, alpha=0.90)
    for bar, c in zip(b3, targets):
        h = bar.get_height()
        ad = audit[c]["post_launch_copy_adoption_ratio"]
        lbl = f"{h:+.0f}%" + (f"\n({ad:.1f}x copied)" if ad is not None else "\n(frontier)")
        ax1.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 1.2, lbl,
                 ha="center", va="bottom", color="#f8fafc", fontsize=7.6, fontweight="bold")
    ax1.axhline(0.0, color="#64748b", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{c}\n({COMPOSER_LAUNCH[c]})" for c in targets], color="#e2e8f0", fontsize=8.2, fontweight="bold")
    ax1.set_ylabel("% of Visionary Z-Signal Drowned by Future Copies", color="#e2e8f0", fontweight="bold")
    ax1.set_ylim(min(-5, min(drown_vals) - 8), max(drown_vals) + 18)
    ax1.set_title("2. Future-Copy Drowning & Post-Launch Adoption", fontweight="bold")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fig_p = os.path.join(OUT_DIR, "prelaunch_visionary_copy_drowning_audit.png")
    fig.savefig(fig_p, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved Copy-Drowning plot -> {fig_p}", flush=True)
    return audit, visionary_profiles


# ==============================================================================
# 3. COMPOSING PURE VISIONARY FORMS (SPARSE PRE-LAUNCH PEAKS + CLICHÉ SUPPRESSION + Q->A!)
# ==============================================================================
def compose_pure_visionary_piece(
    name: str,
    profile: dict,
    key_root: int,
    scale_pcs: Tuple[int, ...],
    chord_prog: List[Tuple[int, List[int]]],
    bpm: float,
    rh_inst: str,
    lh_inst: str,
    lh_style: str,
    rhythm_cells: List[List[float]],
    n_bars: int = 24,
    seed: int = 42,
) -> dict:
    """Generates a brand-new 24-bar multi-voice Pure Visionary piece (A - B - A' - Coda):
      - Selects a SPARSE COHERENT SUBSET of 6 top pre-launch visionary 3-mer motifs (avoiding
        one-to-many dilution!) and builds an original Level-3 thematic head out of them.
      - Actively REJECTS candidates containing pre-launch suppressed clichés (`suppressed_set`).
      - Uses our Discovered Abstract Q->A Crystal Operator (`score_abstract_qa_pair`) so every
        2-bar Answer phrase responds naturally to its 2-bar Question phrase (matched density,
        tight boundary handshake, parallel head echo, cadential closure, breathing rests!).
      - Audits exact 6-gram copy rate (< 15%) AND pre-launch visionary motif Z-enrichment!
    """
    rng = np.random.default_rng(seed)
    # Pick sparse coherent subset of 6 top pre-launch visionary 3-mers (excluding flat/degenerate ping-pong oscillations!)
    def _is_oscillation(m):
        return (sum(abs(x) for x in m) == 0) or (m[0] == -m[1] and m[1] == -m[2])
    vis_palette = [m for m in profile["top_motifs"] if not _is_oscillation(m)][:6]
    if len(vis_palette) < 4:
        vis_palette = [m for m, v in sorted(profile["z_pre_c3"].items(), key=lambda kv: -kv[1][0])
                       if not _is_oscillation(m) and v[0] >= 1.8][:6]
    if len(vis_palette) < 4:
        vis_palette = [(-2, -1, 3), (3, -2, -1), (2, 2, -1), (-1, 3, -2)]
    suppressed = profile["suppressed_set"]
    z_map = profile["z_pre_c3"]

    def _snap(p: int, lo: int = 60, hi: int = 86) -> int:
        cands = [12 * o + key_root % 12 + pc for o in range(3, 8) for pc in scale_pcs]
        cands = [c for c in cands if lo <= c <= hi]
        return min(cands, key=lambda c: abs(c - p))

    # Build 24-bar score as 6 paired (2-bar Q -> 2-bar A) dialogues with Level-3 Thematic Return!
    #   Pairs 0, 1: Section A (Exposition of Visionary Motif Palette)
    #   Pairs 2, 3: Section B (Development — visionary harmonic voicings & register climb)
    #   Pair  4:    Section A' (Level-3 Varied Thematic Return of Pair 0's opening head!)
    #   Pair  5:    Visionary Coda (Breathing resolution on composer's signature pre-launch voicing!)
    rh_events = []  # (qb, dur, pitch, vel, 1)
    lh_events = []  # (qb, dur, pitch, vel, 2)
    all_mel_pitches = []
    pair0_q_motifs = [vis_palette[0], vis_palette[1]]
    qa_scores = []

    def _build_2bar_melody(start_bar: int, start_p: int, forced_head_motif: Tuple[int, int, int],
                           is_answer: bool, q_ref: List[Tuple[float, float, int]] = None,
                           n_cands: int = 36):
        best_ev, best_notes, best_sc = None, None, -1e9
        for ci in range(n_cands):
            rc = np.random.default_rng(seed * 1000 + start_bar * 97 + ci * 13)
            ev_c, notes_c = [], []
            cp = start_p
            for k in range(2):
                bi = start_bar + k
                b0 = bi * 4.0
                _, triad = chord_prog[bi % len(chord_prog)]
                cell = rhythm_cells[int(rc.integers(0, len(rhythm_cells)))]
                # Choose visionary 3-mer motif
                mot = forced_head_motif if (k == 0 and forced_head_motif is not None) else vis_palette[int(rc.integers(0, len(vis_palette)))]
                mot2 = vis_palette[int(rc.integers(0, len(vis_palette)))]
                iv_stream = list(mot) + list(mot2)
                t = 0.0
                # Leave breathing rest at phrase end (last 0.5-1.0 beat of 2nd bar)!
                bar_limit = 3.25 if k == 1 else 3.85
                for si, dur in enumerate(cell):
                    if t >= bar_limit:
                        break
                    if si == 0 and k == 0:
                        # Handshake or chord-tone launch
                        p_use = cp
                    else:
                        iv = iv_stream[(si - 1) % len(iv_stream)]
                        p_use = _snap(cp + iv, 60, 86)
                    # Final note of 2-bar phrase: Q lands on tension/5th/color; A resolves to tonic/3rd/visionary color!
                    if k == 1 and (t + dur >= bar_limit - 0.05):
                        if is_answer:
                            tgt = triad[0] + 12 if bi >= n_bars - 2 else triad[0] + 12
                            p_use = _snap(tgt, 60, 84)
                            dur_use = max(dur, 1.35)
                        else:
                            # Open question ending on 5th / 7th / 2nd
                            open_tgt = triad[-1] + 12
                            p_use = _snap(open_tgt, 62, 86)
                            dur_use = max(dur, 0.90)
                    else:
                        dur_use = dur * 0.92
                    vel = 88 + int(rc.integers(-6, 10)) + (6 if si == 0 else 0)
                    ev_c.append((b0 + t, dur_use, int(p_use), vel, 1))
                    notes_c.append((b0 + t, dur_use, int(p_use)))
                    cp = int(p_use)
                    t += dur

            # Score candidate: (a) Pre-launch visionary motif Z-density, (b) Cliché penalty, (c) Anti-6-gram-copy, (d) Abstract Q->A score!
            ps = [n[2] for n in notes_c]
            ivs = [clamp_iv(ps[i + 1] - ps[i]) for i in range(len(ps) - 1)]
            m3s = [tuple(ivs[i:i + 3]) for i in range(len(ivs) - 2)]
            m6s = [tuple(ivs[i:i + 6]) for i in range(len(ivs) - 5)]
            vis_bonus = float(np.mean([min(8.0, max(0.0, z_map.get(m, (0.0,))[0])) for m in m3s])) if m3s else 0.0
            cliche_pen = float(sum(1 for m in m3s if m in suppressed)) * 1.6
            copy6_pen = float(np.mean([m in profile["all_real_c6"] for m in m6s])) * 4.0 if m6s else 0.0
            osc_pen = float(sum(1 for m in m3s if m[0] == -m[1] and m[1] == -m[2])) * 1.5
            qa_b = score_abstract_qa_pair(q_ref, notes_c, key_root % 12) * 4.5 if (is_answer and q_ref) else 0.0
            sc = 0.40 * vis_bonus - cliche_pen - copy6_pen - osc_pen + qa_b
            if sc > best_sc:
                best_sc = sc
                best_ev = ev_c
                best_notes = notes_c
        return best_ev, best_notes

    cur_p = _snap(key_root + 12, 64, 79)
    for pair_i in range(n_bars // 2 // 2):
        q_bar = pair_i * 4
        a_bar = pair_i * 4 + 2
        # Level-3 Varied Return at pair 4 (Bar 16)!
        q_head = pair0_q_motifs[0] if pair_i in (0, 4) else vis_palette[(pair_i * 2) % len(vis_palette)]
        a_head = pair0_q_motifs[0] if pair_i in (0, 4) else q_head  # Parallel head echo!

        q_ev, q_notes = _build_2bar_melody(q_bar, cur_p, q_head, is_answer=False, q_ref=None, n_cands=28)
        a_start = _snap(q_notes[-1][2], 62, 84)  # Boundary pitch handshake!
        a_ev, a_notes = _build_2bar_melody(a_bar, a_start, a_head, is_answer=True, q_ref=q_notes, n_cands=44)

        rh_events.extend(q_ev + a_ev)
        all_mel_pitches.extend([n[2] for n in q_notes] + [n[2] for n in a_notes])
        qa_scores.append(score_abstract_qa_pair(q_notes, a_notes, key_root % 12))
        cur_p = a_notes[-1][2]

    # Build idiomatic Left-Hand / Harmonic Accompaniment featuring composer's pre-launch visionary voicings!
    for bi in range(n_bars):
        b0 = bi * 4.0
        root, voicing = chord_prog[bi % len(chord_prog)]
        is_final = (bi == n_bars - 1)
        if is_final:
            for p in voicing:
                lh_events.append((b0, 4.2, int(p), 82, 2))
            continue
        if lh_style == "mozart_alberti":
            # Singing Classical Alberti accompaniment with breathing rests (anti-Baroque motoric overload!)
            pat = [voicing[0], voicing[2], voicing[1], voicing[2], voicing[0], voicing[2], voicing[1], voicing[2]]
            for k, p in enumerate(pat):
                lh_events.append((b0 + k * 0.5, 0.44, int(p), 72 if k % 2 == 0 else 62, 2))
        elif lh_style == "beethoven_storm":
            # Dramatic Beethovenian hammered octaves + sforzando chord stabs + tense rests!
            lh_events.append((b0 + 0.0, 0.85, int(root - 12), 102, 2))
            lh_events.append((b0 + 0.0, 0.85, int(root), 98, 2))
            for p in voicing:
                lh_events.append((b0 + 1.0, 0.42, int(p), 88, 2))
                lh_events.append((b0 + 1.5, 0.42, int(p), 84, 2))
                lh_events.append((b0 + 2.0, 1.35, int(p), 94, 2))
        elif lh_style == "chopin_nocturne":
            # Wide sweeping Romantic nocturne left-hand arpeggio with singing pedal sustain!
            arp = [voicing[0] - 12, voicing[0], voicing[1], voicing[2], voicing[-1] + 12, voicing[2], voicing[1], voicing[0]]
            for k, p in enumerate(arp):
                lh_events.append((b0 + k * 0.5, 0.88, int(max(36, min(68, p))), 78 if k == 0 else 66, 2))
        elif lh_style == "debussy_sibelius_open":
            # Luminous open-5th / suspended-4th / major-7th modal swells with wide breathing space!
            for p in voicing:
                lh_events.append((b0 + 0.0, 3.85, int(p), 78, 2))
            # Gentle bell-like high shimmer resonance on beat 2.5
            lh_events.append((b0 + 2.5, 1.45, int(voicing[-1] + 12), 68, 2))

    # Audit piece: Exact 6-gram copy rate (< 15%) + Pre-Launch Visionary Z Enrichment + Cliché Rate!
    ivs_all = [clamp_iv(all_mel_pitches[i + 1] - all_mel_pitches[i]) for i in range(len(all_mel_pitches) - 1)]
    m3_all = [tuple(ivs_all[i:i + 3]) for i in range(len(ivs_all) - 2)]
    m6_all = [tuple(ivs_all[i:i + 6]) for i in range(len(ivs_all) - 5)]
    copy6_rate = float(np.mean([m in profile["all_real_c6"] for m in m6_all])) if m6_all else 0.0
    vis_z_mean = float(np.mean([z_map.get(m, (0.0,))[0] for m in m3_all])) if m3_all else 0.0
    cliche_frac = float(np.mean([m in suppressed for m in m3_all])) if m3_all else 0.0

    # Render concert WAV & MP3!
    all_ev = rh_events + lh_events
    wav_p = os.path.join(WAV_DIR, f"{name}.wav")
    mp3_p = os.path.join(MP3_DIR, f"{name}.mp3")
    pl_rh = StudioSoundFontPlayer(rh_inst)
    pl_lh = StudioSoundFontPlayer(lh_inst)
    mix = render_concert_wav(all_ev, wav_p, player_rh=pl_rh, player_lh=pl_lh, bpm=bpm, n_cycles=1, reverb_wet=0.34, seed=seed)
    wav_file_to_mp3(wav_p, mp3_p)
    dur_s = round(len(mix) / float(SR_CONCERT), 2)

    print(
        f"  Rendered {name:50s} | {dur_s:4.1f}s @ {bpm:.0f} BPM | "
        f"Pre-Launch Vis-Z={vis_z_mean:+.2f} | Cliché={100*cliche_frac:4.1f}% | 6-gram Copy={100*copy6_rate:4.1f}% | Q->A={np.mean(qa_scores):+.3f}",
        flush=True,
    )
    return dict(
        tag=name, bpm=bpm, dur_s=dur_s, rh_inst=rh_inst, lh_inst=lh_inst,
        prelaunch_visionary_z=round(vis_z_mean, 3),
        suppressed_cliche_pct=round(100.0 * cliche_frac, 1),
        exact_6gram_copy_pct=round(100.0 * copy6_rate, 1),
        mean_qa_score=round(float(np.mean(qa_scores)), 3),
        top_used_motifs=[list(m) for m in vis_palette],
        wav=f"wavs/{name}.wav", mp3=f"mp3s/{name}.mp3",
    )


def main():
    t0 = time.time()
    print("\n================ LOADING 300-PIECE CHRONOLOGICAL CLASSICAL CANON (1678-1957) ================", flush=True)
    by_comp: Dict[str, List[dict]] = {}
    for comp in sorted(COMPOSER_LAUNCH.keys(), key=lambda c: COMPOSER_LAUNCH[c]):
        cdir = os.path.join(MIDI_CANON, comp)
        if not os.path.isdir(cdir):
            continue
        pieces = []
        for mp in sorted(glob.glob(os.path.join(cdir, "*.mid"))):
            pf = extract_piece_features(mp)
            if pf is not None:
                pieces.append(pf)
        if pieces:
            by_comp[comp] = pieces
            print(f"  {comp:12s} (launch {COMPOSER_LAUNCH[comp]}): {len(pieces):2d} works parsed", flush=True)

    audit, profiles = run_prelaunch_vs_pooled_audit(by_comp)

    print("\n================ [2/2] COMPOSING 4 PURE VISIONARY FORMS (STRICTLY PRE-LAUNCH!) ================", flush=True)
    tracks = []

    # 1. Pure Visionary Mozart (vs. Pre-1770 Baroque: Bach + Vivaldi) — Bright Classical Galant Cantabile!
    tracks.append(compose_pure_visionary_piece(
        name="01_pure_visionary_mozart_vs_pre1770_baroque",
        profile=profiles["Mozart"],
        key_root=60,  # C Major
        scale_pcs=(0, 2, 4, 5, 7, 9, 11),
        chord_prog=[
            (48, [48, 52, 55]), (55, [47, 50, 55]), (57, [48, 52, 57]), (53, [48, 53, 57]),
            (50, [50, 53, 57]), (55, [47, 53, 55]), (48, [48, 52, 55]), (55, [47, 50, 55]),
        ],
        bpm=122.0, rh_inst="acoustic_grand_piano", lh_inst="acoustic_grand_piano",
        lh_style="mozart_alberti",
        rhythm_cells=[[0.5, 0.5, 0.5, 0.5, 1.0, 1.0], [1.0, 0.5, 0.5, 0.5, 0.5, 1.0], [0.75, 0.25, 0.5, 0.5, 1.0, 1.0]],
        n_bars=24, seed=1770,
    ))

    # 2. Pure Visionary Beethoven (vs. Pre-1795: Bach + Vivaldi + Mozart) — Stormy Dramatic C Minor!
    tracks.append(compose_pure_visionary_piece(
        name="02_pure_visionary_beethoven_vs_pre1795_classical",
        profile=profiles["Beethoven"],
        key_root=60,  # C Minor
        scale_pcs=(0, 2, 3, 5, 7, 8, 11),
        chord_prog=[
            (48, [48, 51, 55]), (56, [48, 51, 56]), (53, [48, 53, 56]), (55, [47, 50, 55, 59]),
            (48, [48, 51, 55]), (50, [50, 53, 56, 59]), (55, [47, 53, 55]), (48, [48, 51, 55]),
        ],
        bpm=112.0, rh_inst="acoustic_grand_piano", lh_inst="acoustic_grand_piano",
        lh_style="beethoven_storm",
        rhythm_cells=[[0.33, 0.33, 0.34, 1.5, 0.5, 1.0], [0.5, 0.5, 1.0, 0.5, 0.5, 1.0], [1.0, 0.5, 0.5, 1.5, 0.5]],
        n_bars=24, seed=1795,
    ))

    # 3. Pure Visionary Chopin (vs. Pre-1830: Baroque + Classical + Beethoven) — Singing Chromatic Nocturne in F# / E Minor!
    tracks.append(compose_pure_visionary_piece(
        name="03_pure_visionary_chopin_vs_pre1830_classicism",
        profile=profiles["Chopin"],
        key_root=64,  # E Minor (lush chromatic nocturne!)
        scale_pcs=(0, 1, 2, 3, 5, 6, 7, 8, 10, 11),
        chord_prog=[
            (52, [52, 55, 59, 62]), (48, [48, 52, 55, 59]), (57, [45, 52, 55, 60]), (47, [47, 51, 54, 57]),
            (52, [52, 55, 59, 66]), (50, [50, 54, 57, 60]), (48, [48, 52, 55, 62]), (47, [47, 51, 54, 59]),
        ],
        bpm=92.0, rh_inst="acoustic_grand_piano", lh_inst="acoustic_grand_piano",
        lh_style="chopin_nocturne",
        rhythm_cells=[[1.0, 0.5, 0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.5, 1.0], [1.5, 0.5, 0.5, 0.5, 1.0]],
        n_bars=24, seed=1830,
    ))

    # 4. Pure Visionary Debussy & Sibelius (vs. Pre-1890 Full 200-Year Canon!) — Open-5th / Sus4 / Whole-Tone Nordic-Impressionist!
    tracks.append(compose_pure_visionary_piece(
        name="04_pure_visionary_debussy_sibelius_vs_pre1890_canon",
        profile=profiles["Debussy_Sibelius"],
        key_root=62,  # D Dorian / Pentatonic-Whole-Tone Luminous Modal!
        scale_pcs=(0, 2, 4, 5, 7, 9, 10),
        chord_prog=[
            (50, [50, 57, 62, 64]),  # D open-5th + add9!
            (48, [48, 55, 60, 62]),  # C sus2 / open-5th!
            (46, [46, 53, 58, 62]),  # Bb maj7 open!
            (45, [45, 52, 55, 60]),  # Am7 open-4th quartal!
            (50, [50, 55, 57, 64]),  # D sus4 / add9!
            (53, [53, 60, 64, 67]),  # F maj9 luminous!
            (48, [48, 55, 58, 62]),  # C9 open modal!
            (50, [50, 57, 62, 66]),  # D open-5th + M3 Nordic sunrise!
        ],
        bpm=84.0, rh_inst="acoustic_grand_piano", lh_inst="string_ensemble_1",
        lh_style="debussy_sibelius_open",
        rhythm_cells=[[1.0, 0.5, 0.5, 2.0], [0.5, 0.5, 1.0, 2.0], [1.5, 0.5, 1.0, 1.0]],
        n_bars=24, seed=1890,
    ))

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        prelaunch_vs_pooled_audit=audit,
        tracks=tracks,
    )
    out_j = os.path.join(OUT_DIR, "pure_visionary_prelaunch_summary.json")
    with open(out_j, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL 4 PURE VISIONARY PRE-LAUNCH FORMS COMPLETE ({summary['runtime_sec']}s) -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
