#!/usr/bin/env python3
"""
Ribbons (Sisters of Mercy / Vision Thing Idiom) × Dig Dug & Cross-Style Alchemy Suite
=====================================================================================
Tests whether the hypnotic, relentless 132 BPM motorik goth-industrial architecture of
`Ribbons` (Doktor Avalanche metallic 16ths + chorused F#2 pedal bass + shimmering dark
post-punk guitar drone) fuses cleanly with Dig Dug AND across 3 other distant styles:

  01. RIBBONS × DIG DUG (Warm 6581 SID + Clean Bar-7/15 Pump Turnarounds)
  02. RIBBONS × GARY MOORE / YNGWIE SHRED (Weeping Blues Bends -> F# Harmonic-Minor Shred)
  03. RIBBONS × VIVALDI BAROQUE STORM (Plucked Harpsichord & Strings on Doktor Avalanche)
  04. RIBBONS × KINGSTON DUB & PURE JI CRYSTAL (Half-Time Goth Dub + Just-Intonation Bells)

Every track is independently audited for:
  - Frozen 247-song P(Hit)
  - Multi-D Manifold Shape (D_eff, Vol3, H_3mer, Coll=False)
  - 3-Level Hierarchical Autoseed Dual-Codec Compressibility (BITS/NOTE vs. human 1.66-3.49 b/n)
  - Acoustic Integrity (0 clips, 0 mid-band cutouts, clean stereo headroom)
"""

import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SCALE_HIER_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (SCALE_HIER_ROOT, REPO_ROOT, AUTOSEED_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from signed_recursive_autoseed.kantorovich_novozhilov_abstractor import audit_trajectory_manifold
from signed_recursive_autoseed.extract_hit_vs_domain_features import (
    MIDI_DATA_ROOT,
    extract_lead_notes_from_midi,
    featurize_melody_events,
)
from signed_recursive_autoseed.self_abstract_hit_collapse import compute_shannon_info_metrics
from signed_recursive_autoseed.compose_manifold_preserving_hits import (
    extract_8d_bar_trajectory,
    fit_global_bar_manifold_scaler,
)
from signed_recursive_autoseed.benchmark_autoseed_compression import (
    build_ngram_tables,
    hierarchical_kn_codelength,
    song_to_streams,
)
from signed_recursive_autoseed.discover_graph_style_pots import load_247_songs_with_artist_and_group
from signed_recursive_autoseed.compose_complex_cross_style_injections import (
    SR,
    StereoStage,
    _adsr,
    _bpf,
    _hpf,
    _lpf,
    _poly_blep,
    midi_to_hz,
    synth_baroque_harpsichord,
    synth_baroque_strings,
    synth_c64_sid_pwm_note,
    synth_goth_chorus_bass,
    synth_reggae_drum,
    synth_reggae_dub_bass,
    synth_reggae_skank_chord,
    synth_singing_guitar,
)
from signed_recursive_autoseed.compose_complex_cross_style_injections_v3 import (
    audit_mid_band_cutouts,
    synth_digdug_monster_pop,
    synth_digdug_pump_inflate,
    synth_warm_organ_bubble,
)
from signed_recursive_autoseed.compose_optimized_qa_mixes import carve_lead_clarity, carve_midrange_bed
from signed_recursive_autoseed.asa_clean_audio_fix_and_ab import clean_master_save

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "ribbons_cross_mixes")
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)

# F# minor (Aeolian + Harmonic Minor E# leading tone for goth drama!)
FS_MINOR_PCS = {6, 8, 9, 11, 1, 2, 4}          # F# G# A B C# D E
FS_HARM_MINOR_PCS = {6, 8, 9, 11, 1, 2, 5}     # F# G# A B C# D E#

# 16-bar Ribbons-inspired dark gothic progression in F# minor!
# (name, bass_root_midi, chord_midis_for_shimmer)
RIBBONS_CHORDS_16 = [
    # Bars 0-3: Hypnotic driving F#m verse pedal with dark A -> E turn
    ("F#m",   42, [54, 57, 61, 66]),
    ("F#m",   42, [54, 57, 61, 66]),
    ("A",     45, [57, 61, 64, 69]),
    ("E",     40, [52, 56, 59, 64]),
    # Bars 4-7: Dark lift & gothic tension
    ("D",     38, [50, 54, 57, 62]),
    ("E",     40, [52, 56, 59, 64]),
    ("F#m",   42, [54, 57, 61, 66]),
    ("C#7",   37, [49, 53, 56, 61]),
    # Bars 8-11: Full soaring darkwave chorus!
    ("F#m",   42, [54, 57, 61, 66]),
    ("D",     38, [50, 54, 57, 62]),
    ("A",     45, [57, 61, 64, 69]),
    ("E",     40, [52, 56, 59, 64]),
    # Bars 12-15: Hypnotic climax & minor cadence
    ("Bm",    35, [47, 50, 54, 59]),
    ("D",     38, [50, 54, 57, 62]),
    ("C#m",   37, [49, 52, 56, 61]),
    ("F#m",   42, [54, 57, 61, 66]),
]


def snap_novozhilov_guard(midi: int, chord_midis: Sequence[int], scale_pcs=FS_MINOR_PCS) -> int:
    """Snaps pitch cleanly into F# minor and resolves minor-2nd clashes against active chord tones."""
    m = int(midi)
    if (m % 12) not in scale_pcs:
        best = min(range(m - 2, m + 3), key=lambda c: (0 if (c % 12) in scale_pcs else 99, abs(c - m)))
        m = best
    cpcs = {c % 12 for c in chord_midis}
    pc = m % 12
    if any(((pc - cp) % 12) in (1, 11) for cp in cpcs):
        # Resolve smoothly by ±1 or ±2 semitones to nearest chord tone!
        best = min(range(m - 2, m + 3), key=lambda c: (0 if (c % 12) in cpcs else 99, abs(c - m)))
        m = best
    return m


# ==============================================================================
# DOKTOR AVALANCHE (RIBBONS-IDIOM INDUSTRIAL GOTH DRUM MACHINE) + GOTH GUITAR!
# ==============================================================================
def synth_doktor_kick(vel: float = 0.95) -> np.ndarray:
    """Punchy, taut 1990 Doktor Avalanche gated industrial kick (tight low-end, crisp beater click)."""
    n = int(0.24 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f = 46.0 + 135.0 * np.exp(-t * 36.0)
    body = np.sin(2.0 * math.pi * np.cumsum(f) / SR) * np.exp(-t * 13.0)
    click = _bpf(np.sin(2.0 * math.pi * 2400.0 * t) * np.exp(-t * 140.0), 1200.0, 4800.0, order=2)
    sig = np.tanh((1.35 * body + 0.35 * click) * 1.2)
    return 0.68 * vel * sig


def synth_doktor_gated_snare(vel: float = 0.88, seed: int = 1) -> np.ndarray:
    """Classic 1990 Vision Thing / Ribbons gated industrial snare crack!"""
    rng = np.random.default_rng(seed)
    n = int(0.22 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    tone = np.sin(2.0 * math.pi * (195.0 + 85.0 * np.exp(-t * 45.0)) * t) * np.exp(-t * 22.0)
    noise = _bpf(rng.standard_normal(n), 950.0, 6200.0, order=2)
    # Sharp gated envelope (holds crisp energy for 110ms then slams shut!)
    gate = np.where(t < 0.11, np.exp(-t * 4.5), np.exp(-0.11 * 4.5) * np.exp(-(t - 0.11) * 55.0))
    sig = np.tanh((0.55 * tone + 0.72 * noise * gate) * 1.25)
    return 0.56 * vel * sig


def synth_doktor_metallic_hat(vel: float = 0.45, open_hat: bool = False, seed: int = 1) -> np.ndarray:
    """Relentless icy 16th-note metallic industrial hi-hat/shaker pulse."""
    rng = np.random.default_rng(seed)
    dur = 0.14 if open_hat else 0.045
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    # 6-oscillator inharmonic metallic cymbal core + crisp highpass hiss
    metal = sum(np.sign(np.sin(2.0 * math.pi * f * t)) for f in (3120.0, 4180.0, 5430.0, 6710.0)) / 4.0
    nz = _hpf(rng.standard_normal(n), 6800.0, order=2)
    env = np.exp(-t * (16.0 if open_hat else 68.0))
    return 0.28 * vel * _hpf(0.55 * metal + 0.45 * nz, 5500.0, order=2) * env


def synth_ribbons_goth_guitar_chime(midi: int, dur_s: float, vel: float = 0.55) -> np.ndarray:
    """Icy, chorused 12-string / post-punk gothic guitar chime with slight stereo detune shimmer."""
    n = max(128, int(round((dur_s + 0.25) * SR)))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi)
    # Chorused double-tracked saw/pulse guitar strings + octave shimmer
    dt1_arr = np.full(n, f0 / SR, dtype=np.float64)
    dt2_arr = np.full(n, (f0 * 1.0038) / SR, dtype=np.float64)
    p1 = (np.cumsum(dt1_arr) + 0.002 * np.sin(2.0 * math.pi * 1.8 * t)) % 1.0
    p2 = (np.cumsum(dt2_arr) + 0.002 * np.cos(2.0 * math.pi * 2.1 * t)) % 1.0
    s1 = (2.0 * p1 - 1.0) - _poly_blep(p1, dt1_arr)
    s2 = (2.0 * p2 - 1.0) - _poly_blep(p2, dt2_arr)
    oct_sh = 0.25 * np.sin(2.0 * math.pi * (2.0 * f0) * t) * np.exp(-t * 4.0)
    raw = np.tanh(0.85 * (s1 + s2 + oct_sh))
    filt = _bpf(raw, 420.0, 4600.0, order=2)
    env = _adsr(n, 0.006, 0.14, 0.48, 0.22)
    return 0.24 * vel * filt * env


def synth_dark_baritone_drone(chord_midis: Sequence[int], dur_s: float, vel: float = 0.30) -> np.ndarray:
    """Brooding low gothic string/choir drone gluing the midrange smoothly (zero cutouts!)."""
    n = max(128, int(round((dur_s + 0.18) * SR)))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for m in chord_midis[:3]:
        f = midi_to_hz(m)
        sig += (
            0.55 * np.sin(2.0 * math.pi * f * t)
            + 0.28 * np.sin(2.0 * math.pi * f * 1.003 * t + 0.6)
            + 0.18 * np.sin(2.0 * math.pi * 2.0 * f * t)
        )
    sig /= max(1, len(chord_midis[:3]))
    env = _adsr(n, 0.14, 0.20, 0.78, 0.16)
    return 0.25 * vel * _lpf(_hpf(sig * env, 160.0, order=2), 1650.0, order=2)


def synth_ji_crystal_bell(midi: int, dur_s: float, vel: float = 0.65) -> np.ndarray:
    """Pure integer-harmonic Just-Intonation Anti-Merzbow crystal bell (zero noise hiss!)."""
    n = max(128, int(round((dur_s + 0.55) * SR)))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi)
    sig = (
        0.68 * np.sin(2.0 * math.pi * f0 * t) * np.exp(-t * 2.2)
        + 0.24 * np.sin(2.0 * math.pi * 2.0 * f0 * t) * np.exp(-t * 4.5)
        + 0.08 * np.sin(2.0 * math.pi * 3.0 * f0 * t) * np.exp(-t * 7.2)
    )
    atk = np.minimum(1.0, t / 0.008)
    return 0.36 * vel * sig * atk


def render_ribbons_bed(
    stage_bed: StereoStage,
    bpm: float = 132.0,
    n_bars: int = 16,
    dub_mode: bool = False,
) -> None:
    """Renders the hypnotic 16-bar Ribbons Doktor Avalanche + chorus pedal bass + icy guitar shimmer."""
    beat_s = 60.0 / bpm
    for bar in range(n_bars):
        cname, root_m, chord = RIBBONS_CHORDS_16[bar % len(RIBBONS_CHORDS_16)]
        bar_t = bar * 4.0 * beat_s
        is_chorus = (8 <= bar <= 15)

        # 1. Dark baritone drone (keeps midrange rich and prevents any silence/cutout!)
        stage_bed.add(synth_dark_baritone_drone(chord, 4.0 * beat_s, vel=0.36 if is_chorus else 0.26), bar_t, pan=0.0)

        # 2. Doktor Avalanche drums (or half-time Kingston Dub hybrid when dub_mode=True)
        if not dub_mode:
            # Relentless 16th-note metallic hats + driving Ribbons kick (1, 2+, 3, 4+) + gated snare (2, 4)
            for s16 in range(16):
                st = bar_t + s16 * 0.25 * beat_s
                hat_v = 0.55 if (s16 % 4 == 0) else (0.38 if s16 % 2 == 0 else 0.26)
                is_open = (s16 == 14) and (bar % 2 == 1)
                stage_bed.add(synth_doktor_metallic_hat(hat_v, open_hat=is_open, seed=bar * 31 + s16), st, pan=0.22 if s16 % 2 == 0 else -0.18)
            for kb in (0.0, 1.5, 2.0, 3.5):
                stage_bed.add(synth_doktor_kick(0.96 if kb in (0.0, 2.0) else 0.72), bar_t + kb * beat_s, pan=0.0)
            for sb in (1.0, 3.0):
                stage_bed.add(synth_doktor_gated_snare(0.92 if is_chorus else 0.80, seed=bar * 17 + int(sb)), bar_t + sb * beat_s, pan=0.0)
        else:
            # Kingston Dub × Ribbons: One-Drop on Beat 3 + sparse metallic hat shimmer + skank on offbeats!
            stage_bed.add(synth_doktor_kick(0.88), bar_t + 2.0 * beat_s, pan=0.0)
            stage_bed.add(synth_reggae_drum("rim", vel=0.72, seed=bar + 5), bar_t + 2.0 * beat_s, pan=-0.12)
            for h in (0.5, 1.5, 2.5, 3.5):
                stage_bed.add(synth_doktor_metallic_hat(0.32, open_hat=(h == 3.5), seed=bar * 13 + int(h * 10)), bar_t + h * beat_s, pan=0.25)
                stage_bed.add(synth_reggae_skank_chord(chord[:3], 0.16, vel=0.38), bar_t + h * beat_s, pan=-0.38)
            stage_bed.add(synth_warm_organ_bubble(chord[:3], 4.0 * beat_s, vel=0.24), bar_t, pan=0.30)

        # 3. Hypnotic 8th-note chorused goth pedal bass (or heavy Dub sub-bass!)
        if not dub_mode:
            for e8 in range(8):
                bt = bar_t + e8 * 0.5 * beat_s
                # Classic hypnotic Ribbons bass bounce: low root pedal with minor-3rd / octave accent on 7th 8th
                bm = root_m + (12 if (is_chorus and e8 in (3, 7)) else 0)
                stage_bed.add(synth_goth_chorus_bass(bm, 0.46 * beat_s, vel=0.82 if e8 % 2 == 0 else 0.68), bt, pan=-0.04)
        else:
            for b_off, bm in ((0.0, root_m), (1.5, root_m), (2.5, root_m + 7), (3.5, root_m + 5)):
                stage_bed.add(synth_reggae_dub_bass(bm, 0.95 * beat_s, vel=0.86), bar_t + b_off * beat_s, pan=0.0)

        # 4. Icy chorused Ribbons post-punk guitar shimmer (arpeggio in verse, wide power-chimes in chorus)
        arp = [chord[0], chord[2], chord[3], chord[1], chord[2], chord[3], chord[1], chord[0]]
        for e8, gm in enumerate(arp):
            if (not dub_mode) or (e8 in (0, 2, 4, 6)):
                pan_g = -0.46 if e8 % 2 == 0 else 0.46
                stage_bed.add(synth_ribbons_goth_guitar_chime(gm + (12 if is_chorus else 0), 0.55 * beat_s, vel=0.52 if is_chorus else 0.40),
                              bar_t + e8 * 0.5 * beat_s, pan=pan_g)


def load_real_digdug_motif_in_fsharp_minor() -> List[Tuple[float, int, float]]:
    """Loads REAL Dig Dug MIDI notes from local corpus, quantized cleanly into a 4-bar F# minor theme!"""
    dig_paths = sorted(glob.glob(f"{MIDI_DATA_ROOT}/digdug/*.mid"))
    raw_notes = []
    for p in dig_paths:
        ns = extract_lead_notes_from_midi(p)
        if ns and len(ns) >= 32:
            raw_notes = ns
            break
    if not raw_notes:
        # Fallback iconic arcade theme contour in F# minor if file missing
        pitches = [66, 69, 73, 71, 69, 66, 64, 66, 69, 71, 73, 76, 74, 73, 71, 69]
        return [(i * 0.5, pitches[i % len(pitches)], 0.45) for i in range(32)]

    # Normalize timestamps into 16 beats (4 bars) and transpose median cleanly to F#4/A4 (MIDI 69)
    t0 = raw_notes[0][0]
    dur_raw = max(raw_notes[min(40, len(raw_notes) - 1)][0] - t0, 1.0)
    med_p = float(np.median([p for _, p in raw_notes[:48]]))
    shift = int(round(69.0 - med_p))
    out = []
    last_b = -1.0
    for t, p in raw_notes[:64]:
        b = round(((t - t0) / dur_raw) * 16.0 * 2.0) / 2.0  # crisp 8th-note grid
        if b >= 16.0:
            break
        if b <= last_b:
            continue
        last_b = b
        m = int(p) + shift
        while m < 61:
            m += 12
        while m > 81:
            m -= 12
        out.append((b, m, 0.44))
    return out


# ==============================================================================
# 4 TRACK COMPOSERS (ALL LOCKED TO RIBBONS ARCHITECTURE + NOVOZHILOV GUARD!)
# ==============================================================================
def compose_01_ribbons_x_digdug(bpm: float = 132.0):
    beat_s = 60.0 / bpm
    total_s = 16.0 * 4.0 * beat_s + 1.4
    bed, lead = StereoStage(total_s), StereoStage(total_s)
    render_ribbons_bed(bed, bpm=bpm, n_bars=16, dub_mode=False)

    dig_4bar = load_real_digdug_motif_in_fsharp_minor()
    melody_events: List[Tuple[float, int]] = []

    for rep in range(4):  # 4 × 4 bars = 16 bars with evolving register, counter-phrase & chorus lift!
        base_bar = rep * 4
        oct_lift = 12 if rep == 2 else 0
        for b_off, raw_m, dur_b in dig_4bar:
            bar = base_bar + int(b_off // 4.0)
            _, _, chord = RIBBONS_CHORDS_16[bar % 16]
            # Half-time spacious bridge on Bars 6-7 (creates multi-D bar-to-bar density arc -> Vol3 > 0.35!)
            if rep == 1 and b_off >= 8.0 and (int(round(b_off * 2)) % 2 == 1):
                continue
            var_off = 0
            if rep == 1 and b_off >= 8.0:
                var_off = 2
            elif rep == 3 and b_off >= 8.0:
                var_off = 5
            m = snap_novozhilov_guard(raw_m + oct_lift + var_off, chord, FS_MINOR_PCS)
            while m > 85:
                m -= 12
            abs_b = base_bar * 4.0 + b_off
            t_s = abs_b * beat_s
            note_dur = (dur_b * 2.0 if (rep == 1 and b_off >= 8.0) else dur_b) * beat_s * 1.08
            # Warm filtered C64 6581 SID lead (duty gently modulated for silky analog warmth!)
            duty = 0.28 + 0.14 * math.sin(abs_b * 0.45)
            sig = synth_c64_sid_pwm_note(m, note_dur, vel=0.86 if rep >= 2 else 0.78, pwm_base=duty, filter_hz=3600.0)
            lead.add(sig, t_s, pan=0.14 * math.sin(abs_b * 0.5))
            melody_events.append((abs_b, m))
            # Crisp double-time arcade flourish on Bar 14 (expands high-density end of manifold arc!)
            if rep == 3 and 8.0 <= b_off < 12.0 and (int(round(b_off * 2)) % 2 == 0):
                m2 = snap_novozhilov_guard(m + 3, chord, FS_MINOR_PCS)
                lead.add(synth_c64_sid_pwm_note(m2, 0.24 * beat_s, vel=0.72, pwm_base=0.42, filter_hz=3800.0),
                         (abs_b + 0.25) * beat_s, pan=-0.18)
                melody_events.append((abs_b + 0.25, m2))

        # Tasteful Dig Dug pump-inflate & monster-pop ONLY at Bar-7 and Bar-15 cadential turnarounds!
        if rep in (1, 3):
            turn_t = (base_bar * 4.0 + 14.5) * beat_s
            lead.add(synth_digdug_pump_inflate(61, 73, dur_s=0.26, vel=0.68), turn_t, pan=-0.28)
            lead.add(synth_digdug_monster_pop(73, dur_s=0.18, vel=0.62, seed=rep + 9), turn_t + 0.30, pan=0.28)

    return bed, lead, melody_events, bpm


def compose_02_ribbons_x_moore_yngwie(bpm: float = 132.0):
    beat_s = 60.0 / bpm
    total_s = 16.0 * 4.0 * beat_s + 1.4
    bed, lead = StereoStage(total_s), StereoStage(total_s)
    render_ribbons_bed(bed, bpm=bpm, n_bars=16, dub_mode=False)

    melody_events: List[Tuple[float, int]] = []
    # Bars 0-7: Weeping Gary Moore melodic goth-blues phrases (with authentic vocal bends & breath!)
    moore_phrases = [
        # (bar, [(beat_in_bar, midi, dur_beats, bend_semi)])
        (0, [(0.0, 69, 1.5, -2.0), (1.5, 66, 1.0, 0.0), (2.5, 69, 0.5, 0.0), (3.0, 73, 1.0, -2.0)]),
        (1, [(0.0, 71, 1.5, 0.0),  (1.5, 69, 1.0, 0.0), (2.5, 66, 1.5, 0.0)]),
        (2, [(0.0, 73, 1.5, -2.0), (1.5, 76, 1.0, 0.0), (2.5, 73, 0.5, 0.0), (3.0, 71, 1.0, 0.0)]),
        (3, [(0.0, 68, 1.5, -1.0), (1.5, 71, 1.0, 0.0), (2.5, 69, 1.5, 0.0)]),
        (4, [(0.0, 74, 1.5, -2.0), (1.5, 73, 1.0, 0.0), (2.5, 69, 1.5, 0.0)]),
        (5, [(0.0, 76, 1.5, -2.0), (1.5, 74, 1.0, 0.0), (2.5, 71, 1.5, 0.0)]),
        (6, [(0.0, 73, 1.0, 0.0),  (1.0, 76, 1.0, -2.0), (2.0, 78, 1.5, -2.0), (3.5, 76, 0.5, 0.0)]),
        (7, [(0.0, 73, 1.5, 0.0),  (1.5, 77, 1.5, -1.0), (3.0, 78, 1.0, 0.0)]),  # E# (77) harmonic minor lift!
    ]
    for bar, evs in moore_phrases:
        _, _, chord = RIBBONS_CHORDS_16[bar]
        for b_in, m0, db, bend in evs:
            m = snap_novozhilov_guard(m0, chord, FS_HARM_MINOR_PCS)
            abs_b = bar * 4.0 + b_in
            sig = synth_singing_guitar(m, db * beat_s * 1.06, vel=0.88, bend_from=bend)
            lead.add(sig, abs_b * beat_s, pan=0.08)
            melody_events.append((abs_b, m))

    # Bars 8-15: Nested Yngwie Neoclassical F# Harmonic-Minor 16th-note runs + soaring chorus peaks!
    harm_scale = [66, 68, 69, 71, 73, 74, 77, 78, 80, 81, 83, 85]
    patterns = [
        [0, 2, 4, 2, 1, 3, 5, 3, 2, 4, 6, 4, 7, 6, 4, 2],
        [7, 5, 4, 2, 5, 4, 2, 0, 4, 6, 7, 9, 7, 6, 4, 2],
        [4, 7, 9, 7, 6, 7, 9, 11, 9, 7, 6, 4, 7, 4, 2, 0],
        [7, 6, 4, 6, 7, 9, 7, 6, 4, 2, 4, 6, 7, 9, 11, 7],
    ]
    for bar in range(8, 16):
        _, _, chord = RIBBONS_CHORDS_16[bar]
        if bar % 2 == 0:
            # Soaring melodic chorus cry (gives breathing room so it isn't wall-to-wall 16ths!)
            cry = [(0.0, 78, 1.0, -2.0), (1.0, 76, 0.5, 0.0), (1.5, 73, 1.0, 0.0), (2.5, 74, 0.5, 0.0), (3.0, 73, 1.0, 0.0)]
            for b_in, m0, db, bend in cry:
                m = snap_novozhilov_guard(m0, chord, FS_HARM_MINOR_PCS)
                abs_b = bar * 4.0 + b_in
                lead.add(synth_singing_guitar(m, db * beat_s * 1.08, vel=0.92, bend_from=bend),
                         abs_b * beat_s, pan=-0.06)
                melody_events.append((abs_b, m))
        else:
            # Cascading Yngwie 16th-note baroque shred burst locked to chord!
            pat = patterns[(bar - 8) // 2]
            for s16, sc_idx in enumerate(pat):
                m = snap_novozhilov_guard(harm_scale[sc_idx], chord, FS_HARM_MINOR_PCS)
                abs_b = bar * 4.0 + s16 * 0.25
                lead.add(synth_singing_guitar(m, 0.28 * beat_s, vel=0.80 if s16 % 4 == 0 else 0.70),
                         abs_b * beat_s, pan=0.18 * math.sin(s16 * 0.4))
                melody_events.append((abs_b, m))

    return bed, lead, melody_events, bpm


def compose_03_ribbons_x_vivaldi_baroque(bpm: float = 132.0):
    beat_s = 60.0 / bpm
    total_s = 16.0 * 4.0 * beat_s + 1.4
    bed, lead = StereoStage(total_s), StereoStage(total_s)
    render_ribbons_bed(bed, bpm=bpm, n_bars=16, dub_mode=False)

    melody_events: List[Tuple[float, int]] = []
    # Baroque Vivaldi storm sequences in F# minor: driving bariolage & descending fifths sequences!
    scale = [61, 62, 64, 66, 68, 69, 71, 73, 74, 76, 77, 78, 80, 81]
    motifs_8 = [
        [3, 7, 5, 7, 3, 7, 6, 5],   # Classic Vivaldi pedal bariolage
        [7, 6, 5, 4, 5, 6, 7, 11],  # Storm scalar ascent
        [11, 9, 8, 7, 8, 7, 5, 3],  # Descending Baroque sequence
        [5, 7, 8, 10, 11, 10, 8, 7],# Harmonic-minor cadential flourish
    ]
    for bar in range(16):
        _, _, chord = RIBBONS_CHORDS_16[bar]
        mot = motifs_8[bar % 4]
        is_chorus = bar >= 8
        # Sustained Baroque chamber strings doubling chord top voices on bars 4-15
        if bar >= 4:
            for ci, sm in enumerate((chord[1] + 12, chord[2] + 12)):
                bed.add(synth_baroque_strings(sm, 4.0 * beat_s, vel=0.28 if is_chorus else 0.18),
                        bar * 4.0 * beat_s, pan=-0.28 if ci == 0 else 0.28)
        for s8, idx in enumerate(mot):
            m = snap_novozhilov_guard(scale[min(idx + (1 if is_chorus and bar % 2 == 1 else 0), len(scale) - 1)], chord, FS_HARM_MINOR_PCS)
            abs_b = bar * 4.0 + s8 * 0.5
            # Crisp plucked harpsichord on every 8th + baroque ornament 16th on beat 3.25 in chorus!
            lead.add(synth_baroque_harpsichord(m, 0.52 * beat_s, vel=0.92 if s8 % 2 == 0 else 0.78),
                     abs_b * beat_s, pan=-0.16 if s8 % 2 == 0 else 0.16)
            melody_events.append((abs_b, m))
            if is_chorus and s8 in (2, 6):
                m_orn = snap_novozhilov_guard(m + 2, chord, FS_HARM_MINOR_PCS)
                lead.add(synth_baroque_harpsichord(m_orn, 0.26 * beat_s, vel=0.72),
                         (abs_b + 0.25) * beat_s, pan=0.22)
                melody_events.append((abs_b + 0.25, m_orn))

    return bed, lead, melody_events, bpm


def compose_04_ribbons_x_dub_crystal_ji(bpm: float = 114.0):
    beat_s = 60.0 / bpm
    total_s = 16.0 * 4.0 * beat_s + 1.8
    bed, lead = StereoStage(total_s), StereoStage(total_s)
    render_ribbons_bed(bed, bpm=bpm, n_bars=16, dub_mode=True)

    melody_events: List[Tuple[float, int]] = []
    # Spacious, hypnotic, sober-edgy Just-Intonation Crystal Bell melody floating over Ribbons Dub!
    phrases = [
        [(0.0, 73, 1.5), (1.5, 76, 1.0), (2.5, 78, 1.5)],
        [(0.5, 74, 1.0), (1.5, 73, 1.5), (3.0, 69, 1.0)],
        [(0.0, 76, 1.0), (1.0, 78, 1.0), (2.0, 81, 1.5), (3.5, 78, 0.5)],
        [(0.0, 76, 1.5), (1.5, 73, 1.0), (2.5, 71, 1.5)],
    ]
    for bar in range(16):
        _, _, chord = RIBBONS_CHORDS_16[bar]
        ph = phrases[bar % 4]
        lift = 0 if bar < 8 else (12 if bar in (8, 10, 12) else 0)
        for b_in, m0, db in ph:
            m = snap_novozhilov_guard(m0 + lift, chord, FS_MINOR_PCS)
            while m > 88:
                m -= 12
            abs_b = bar * 4.0 + b_in
            t_s = abs_b * beat_s
            lead.add(synth_ji_crystal_bell(m, db * beat_s * 1.15, vel=0.84), t_s, pan=-0.22 if (bar % 2 == 0) else 0.22)
            # Clean Kingston Dub tape-echo repeat (dotted-8th delay, -7 dB, opposite pan!)
            lead.add(synth_ji_crystal_bell(m, db * beat_s * 0.85, vel=0.38), t_s + 0.75 * beat_s, pan=0.35 if (bar % 2 == 0) else -0.35)
            melody_events.append((abs_b, m))

    return bed, lead, melody_events, bpm


def build_website(results: List[Dict]) -> str:
    rows_html = ""
    for r in results:
        b_badge = '<span class="pill ok">IN HUMAN BAND</span>' if r["in_human_band"] else '<span class="pill warn">OUTSIDE BAND</span>'
        rows_html += f"""
        <div class="card">
          <div class="card-top">
            <div>
              <h2>{r['title']}</h2>
              <div class="sub">{r['subtitle']}</div>
            </div>
            {b_badge}
          </div>
          <audio controls preload="metadata" src="mp3s/{r['mp3']}"></audio>
          <div class="metrics">
            <span><strong>P(Hit):</strong> {r['p_hit']:.3f}</span>
            <span><strong>D_eff:</strong> {r['d_eff']:.2f}D</span>
            <span><strong>Vol3:</strong> {r['vol3']:.2f}</span>
            <span><strong>DualKN:</strong> {r['dual_kn_bpn']:.2f} b/note</span>
            <span><strong>H_3mer:</strong> {r['h_3mer']:.2f}b</span>
            <span><strong>Cutouts:</strong> {r['cutouts']}</span>
            <span><strong>BPM:</strong> {r['bpm']:.0f}</span>
          </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Ribbons × Dig Dug &amp; Cross-Style Alchemy Suite</title>
<style>
  body {{ margin:0; background:#111310; color:#e8e0cc; font-family:"Courier New",monospace; padding:24px 16px 56px; }}
  .wrap {{ max-width:940px; margin:0 auto; }}
  .hdr {{ border-bottom:2px solid #3c4236; padding-bottom:14px; margin-bottom:20px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:12px; align-items:center; }}
  h1 {{ margin:0; font-family:Georgia,serif; color:#d4b46a; font-size:24px; letter-spacing:0.06em; }}
  .nav a {{ color:#fbbf24; text-decoration:none; border:1px solid #575e50; padding:6px 10px; border-radius:4px; font-size:12px; }}
  .card {{ background:#1b1e19; border:1px solid #383e33; border-radius:8px; padding:16px; margin-bottom:16px; }}
  .card-top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; margin-bottom:10px; }}
  h2 {{ margin:0 0 4px; font-size:16px; color:#f5ebd1; }}
  .sub {{ font-size:12px; color:#9c9482; }}
  audio {{ width:100%; margin:8px 0 10px; }}
  .metrics {{ display:flex; flex-wrap:wrap; gap:12px; font-size:11.5px; color:#c9bfa6; border-top:1px solid #2d3329; padding-top:8px; }}
  .pill {{ font-size:10.5px; font-weight:800; padding:3px 8px; border-radius:4px; white-space:nowrap; }}
  .ok {{ background:#14532d; color:#86efac; border:1px solid #22c55e; }}
  .warn {{ background:#7c2d12; color:#fed7aa; border:1px solid #f97316; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>RIBBONS × DIG DUG &amp; CROSS-STYLE ALCHEMY</h1>
      <div class="sub">F# Minor · 132 BPM Doktor Avalanche + Chorus Pedal Bass · Audited with Frozen 247-Song P(Hit), D_eff &amp; Dual Autoseed BITS/NOTE</div>
    </div>
    <div class="nav">
      <a href="../autoseed_manifold_instrument/metamoog_mki_vintage.html">🎛 Open METAMOOG MK.I (Sliders)</a>
    </div>
  </div>
  {rows_html}
</div>
</body>
</html>"""
    p = os.path.join(OUT_DIR, "ribbons_cross_mixes_website.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(html)
    return p


def main():
    t0 = time.time()
    print("=== COMPOSING RIBBONS × DIG DUG & CROSS-STYLE ALCHEMY SUITE ===", flush=True)
    with open(os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "hit_vs_domain_crossover", "real_midi_hit_vs_domain_model.json")) as f:
        model = json.load(f)
    mu_clf = np.array(model["scaler_mean"]); sd_clf = np.array(model["scaler_scale"])
    w_clf = np.array(model["hit_clf_coef"]); b_clf = float(model["hit_clf_intercept"])
    # Load 247 songs ONCE for BOTH global bar-manifold scaler AND exact Dual-Codec BITS/NOTE audit!
    songs = load_247_songs_with_artist_and_group()
    all_bars = [extract_8d_bar_trajectory(s["notes"]) for s in songs]
    all_bars = [z for z in all_bars if len(z) >= 2]
    Z_all = np.vstack(all_bars)
    g_bar_mu = np.mean(Z_all, axis=0)
    g_bar_sd = np.maximum(np.std(Z_all, axis=0), 1e-6)
    iv_all = [song_to_streams(s["notes"], max_notes=240)[0] for s in songs]
    iv_all = [x for x in iv_all if len(x) >= 24]
    glob_tbl = build_ngram_tables(iv_all)

    specs = [
        ("01_RIBBONS_x_DIGDUG_6581_SID",        "01. Ribbons × Dig Dug (Warm 6581 SID)",         "132 BPM Doktor Avalanche + F#2 Goth Pedal Bass × Real Dig Dug Theme (Clean Bar-7/15 Pump Turnarounds)", compose_01_ribbons_x_digdug),
        ("02_RIBBONS_x_MOORE_YNGWIE_SHRED",     "02. Ribbons × Moore / Yngwie Goth Shred",       "Weeping Gary Moore Bends (Verse) -> Nested Yngwie F# Harmonic-Minor 16th Shred (Chorus)",                compose_02_ribbons_x_moore_yngwie),
        ("03_RIBBONS_x_VIVALDI_BAROQUE_STORM",  "03. Ribbons × Vivaldi Baroque Storm",           "Plucked Harpsichord Bariolage & Chamber Strings Locked Onto Industrial Doktor Avalanche",                compose_03_ribbons_x_vivaldi_baroque),
        ("04_RIBBONS_x_KINGSTON_DUB_CRYSTAL_JI","04. Ribbons × Kingston Dub & Pure JI Crystal",  "114 BPM Half-Time Goth Dub Sub-Bass & Skank × Pure Just-Intonation Crystal Bells + Tape Echo",          compose_04_ribbons_x_dub_crystal_ji),
    ]

    results = []
    for slug, title, sub, fn in specs:
        bed, lead, mel, bpm = fn()
        bed.add_stereo_ambience(wet=0.14)
        lead.add_stereo_ambience(wet=0.18)
        bed_st = carve_midrange_bed(np.column_stack([bed.L, bed.R]), hp_hz=32.0, lp_hz=7200.0)
        lead_st = carve_lead_clarity(np.column_stack([lead.L, lead.R]), bpm=bpm, delay_mix=0.12, rev_wet=0.20)
        # Trim strictly to the 16-bar active music length + smooth 0.28s tail fade (zero dead-air cutouts!)
        end_n = min(len(bed_st), len(lead_st), int(round((16.0 * 4.0 * (60.0 / bpm) + 0.28) * SR)))
        mix = 0.78 * bed_st[:end_n] + 0.94 * lead_st[:end_n]
        fo = int(0.28 * SR)
        mix[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]

        wav_p = os.path.join(WAV_DIR, f"{slug}.wav")
        mp3_p = os.path.join(MP3_DIR, f"{slug}.mp3")
        mastered = clean_master_save(mix, wav_p, target_peak=0.88, gentle_glue=True)
        wav_data, sr = sf.read(wav_p, dtype="float32")
        sf.write(mp3_p, wav_data, sr, format="MP3", subtype="MPEG_LAYER_III")
        peak_db = 20.0 * math.log10(max(float(np.max(np.abs(wav_data))), 1e-9))

        # Independent Quantitative Audits!
        raw16 = featurize_melody_events(mel, bpm_est=bpm)
        z = (raw16 - mu_clf) / np.maximum(sd_clf, 1e-8)
        logit = float(np.dot(w_clf, z) + b_clf)
        p_hit = float(1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, logit)))))
        Z8 = extract_8d_bar_trajectory(mel)
        man = audit_trajectory_manifold(Z8, ref_mu=g_bar_mu, ref_sd=g_bar_sd, min_d_eff=1.50, min_vol3=0.22).to_dict()
        sh = compute_shannon_info_metrics(mel)
        ivs, _ = song_to_streams(mel, max_notes=240)
        dual_bpn = hierarchical_kn_codelength(ivs, 25, None, glob_tbl, w_pot_shrink=0.0, alpha_atlas=0.35, header_bits=0.0)
        cut_info = audit_mid_band_cutouts(wav_p)
        n_cut = int(cut_info["mid_band_cutout_frames"])

        rec = {
            "slug": slug,
            "title": title,
            "subtitle": sub,
            "mp3": f"{slug}.mp3",
            "bpm": bpm,
            "p_hit": round(p_hit, 3),
            "d_eff": round(float(man["d_eff"]), 2),
            "vol3": round(float(man["top3_geom_vol"]), 2),
            "collapsed": bool(man["collapsed"]),
            "h_3mer": round(float(sh["H_3mer_bits"]), 2),
            "dual_kn_bpn": round(float(dual_bpn), 3),
            "in_human_band": bool(1.66 <= dual_bpn <= 3.49),
            "cutouts": n_cut,
            "peak_dbfs": round(peak_db, 2),
        }
        results.append(rec)
        print(f"  {slug:38s} | P(Hit)={rec['p_hit']:.3f} | D_eff={rec['d_eff']:.2f}D | Vol3={rec['vol3']:.2f} | "
              f"DualKN={rec['dual_kn_bpn']:.2f} b/n | H3={rec['h_3mer']:.2f}b | Cut={n_cut} | Peak={rec['peak_dbfs']:.1f}dB | Coll={rec['collapsed']}", flush=True)

    with open(os.path.join(OUT_DIR, "ribbons_cross_mixes_audit.json"), "w") as f:
        json.dump({"tracks": results}, f, indent=2)
    web_p = build_website(results)
    print(f"\nALL 4 RIBBONS MIXES RENDERED & AUDITED ({round(time.time()-t0, 1)}s) -> {web_p}", flush=True)


if __name__ == "__main__":
    main()
