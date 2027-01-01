"""Render `the_golden_bargain.wav` — "The Golden Bargain"
A 5-Act Kintsugi Masterpiece on Copyright, Patent, Tradeoff, and Shared Light.

Musical Narrative & Leitmotif Transformation (~114s, 44.1 kHz 16-bit stereo PCM, unified 96 BPM pulse):
  - Act I   (0:00 – 0:18, Bars 0–6)  : The Open Commons — airy acoustic harp/guitar & JI crystal bells
                                       introduce the open 4-note Innovation Theme [D–A–E–F#].
  - Act II  (0:18 – 0:38, Bars 7–14) : Copyright Enters (First Shadow) — dark low cello & 16' cathedral
                                       organ drop into Bb/C# shadow; the brooding Copyright motif
                                       [A4–Bb4–F4–E4] encloses the melody in dark minor gravity.
  - Act III (0:38 – 1:00, Bars 15–23): Patent Echoes (Deepest Darkness) — Patent echoes Copyright
                                       a fifth lower in dark Phrygian [D4–Eb4–Bb3–A3], interlocked with
                                       ticking spiccato clockwork strings, low contrabass tritone pressure,
                                       and passionate low-register solo cello lament.
  - Act IV  (1:00 – 1:22, Bars 24–32): Light from the Tradeoff — a warm Lydian shaft of light
                                       (Gmaj7#11 -> A6/9, bright B/C#/F# bells & rising solo cello)
                                       pierces through the held dark bass without erasing it.
  - Act V   (1:22 – 1:54, Bars 33–45): Kintsugi Reconciliation & Radiant Finale — Copyright [A–B–F#–E]
                                       and Patent [D–E–B–A] each shift by a single semitone into glowing
                                       D Major counterpoint weaving around the Open Commons theme, gilded
                                       by Kintsugi 12th chimes, then resting into a serene Dmaj9 sunset!
"""
from __future__ import annotations

import json
import math
import sys
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Import proven physical-modeling DSP primitives from sibling semantic_pedalboard
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from semantic_pedalboard import (
    SR,
    StereoBus,
    _load_semantic_composer,
    fft_filter,
    midi_to_hz,
    stereo_space_reverb,
    synth_acoustic_autoseed_note,
    synth_bowed_cello,
    synth_chamber_strings_ostinato,
    synth_crystal_bell,
    synth_drum,
    synth_hypersphere_pad,
    synth_sub_bass,
)


def synth_dark_cathedral_organ(
    midi_notes: List[int],
    dur_s: float,
    *,
    darkness: float = 0.75,
    swell: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deep 16' Subbass + 8' Bourdon + dark reed cathedral organ for Copyright & Patent shadows."""
    n = max(int(dur_s * SR), 256)
    t = np.arange(n, dtype=np.float64) / SR
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)
    env = np.minimum(1.0, t / 0.28) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.45))
    wind = 1.0 + 0.012 * np.sin(2.0 * np.pi * 1.2 * t)
    stops = [
        (0.5, 0.78),                          # 16' Subbass gravity
        (1.0, 0.95),                          # 8' Principal
        (2.0, 0.40 * (1.15 - 0.5 * darkness)),
        (3.0, 0.22 * (1.10 - 0.4 * darkness)),
        (4.0, 0.14 * (1.05 - 0.6 * darkness)),
    ]
    for idx, mn in enumerate(midi_notes):
        f0 = midi_to_hz(mn)
        v = np.zeros(n, dtype=np.float64)
        for mult, w in stops:
            det = 1.0 + 0.0012 * ((idx % 3) - 1)
            v += w * np.sin(2.0 * np.pi * f0 * mult * det * t + 0.4 * idx)
        pan_l = 0.55 + 0.26 * math.cos(idx * 1.2)
        pan_r = 1.10 - pan_l
        L += pan_l * v
        R += pan_r * v
    sc = 0.092 * swell / max(len(midi_notes), 1)
    lp_cut = 1600.0 + 1800.0 * (1.0 - darkness)
    return (
        fft_filter(L * env * wind * sc, hp_hz=36.0, lp_hz=lp_cut, order=2),
        fft_filter(R * env * wind * sc, hp_hz=36.0, lp_hz=lp_cut, order=2),
    )


def synth_harp_glow(midi_note: float, dur_s: float, *, vel: float = 0.75, seed: int = 1) -> np.ndarray:
    """Luminous concert harp / plucked acoustic shimmer for the Open Commons & Tradeoff light."""
    ac = synth_acoustic_autoseed_note(midi_note, dur_s, vel=vel, harmonic_shimmer=0.55, seed=seed)
    n = len(ac)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)
    air = 0.22 * vel * np.sin(2.0 * np.pi * f0 * t) * np.exp(-t * 1.1) + 0.14 * vel * np.sin(4.0 * np.pi * f0 * t) * np.exp(-t * 2.4)
    return fft_filter(0.76 * ac + air, hp_hz=120.0, lp_hz=7200.0, order=2)


def spectral_centroid_hz(L: np.ndarray, R: np.ndarray, t0: float, t1: float) -> float:
    """Measure average spectral centroid (Hz) in [t0, t1] — objectively audits dark vs. bright tone!"""
    i0 = max(0, int(round(t0 * SR)))
    i1 = min(len(L), int(round(t1 * SR)))
    if i1 - i0 < 512:
        return 0.0
    mono = 0.5 * (L[i0:i1] + R[i0:i1])
    mag = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / SR)
    denom = float(np.sum(mag)) + 1e-12
    return float(np.sum(freqs * mag) / denom)


def rms_dbfs(L: np.ndarray, R: np.ndarray, t0: float, t1: float) -> float:
    i0 = max(0, int(round(t0 * SR)))
    i1 = min(len(L), int(round(t1 * SR)))
    if i1 <= i0:
        return -90.0
    p = 0.5 * (float(np.mean(L[i0:i1] ** 2)) + float(np.mean(R[i0:i1] ** 2)))
    return float(10.0 * math.log10(max(p, 1e-12)))


def render_the_golden_bargain(out_wav_path: str | Path, *, seed: int = 2027) -> Dict:
    # 1. Run SemanticComposer to generate & audit the structural blueprint (Masterpiece + Inspiration + Kintsugi!)
    SC = _load_semantic_composer()
    bp_dict: Dict = {}
    if SC is not None:
        bp = SC().compose(
            "Compose your first masterpiece with solo cello, rachmaninoff, gothic cathedral, "
            "use masterpiece vector, inspiration vector, and kintsugi systematic imperfection. "
            "Call it The Golden Bargain. Short 2 minutes max. "
            "Credit Autoseed, Hierarchical Self Abstractors, and Splintered Hyperspheres where relevant."
        )
        bp_dict = bp.to_dict()

    # Unified elastic master pulse: 96 BPM -> 1 beat = 0.625s, 1 bar (4 beats) = 2.50s!
    # 45 bars total (+ 2.5s serene tail) = 115.0s (1 min 55 sec, strictly <= 120s, ZERO tempo snaps!)
    bpm = 96.0
    b = 60.0 / bpm            # 0.625s per beat
    bar_s = 4.0 * b           # 2.500s per bar
    total_s = 45.0 * bar_s + 2.5   # 115.0s
    n_tot = int(round(total_s * SR))

    # Orthogonal dedicated stems
    bus_harp = StereoBus(n_tot)       # Open Commons / Tradeoff harp & acoustic plucks
    bus_bells = StereoBus(n_tot)      # Pure JI light & Kintsugi golden seam chimes
    bus_organ = StereoBus(n_tot)      # Dark 16' cathedral organ (Copyright & Patent shadows -> warm reconciliation)
    bus_strings = StereoBus(n_tot)    # Chamber strings & clockwork Patent spiccato
    bus_pad = StereoBus(n_tot)        # Luminous stereo hypersphere halo (light & reconciliation)
    bus_cello = StereoBus(n_tot)      # Expressive solo bowed cello (the human soul of the piece!)
    bus_bass = StereoBus(n_tot)       # Deep contrabass / sub-bass harmonic gravity
    bus_perc = StereoBus(n_tot)       # Subtle heartbeat pulse / clockwork ticks / warm brushes

    # Exact Act boundaries (all aligned on unified 2.50s bar boundaries!)
    t_act1 = 0.0                # Bars  0..6  (0.0s  – 17.5s): Act I   — Open Commons
    t_act2 = 7.0 * bar_s        # Bars  7..14 (17.5s – 37.5s): Act II  — Copyright Shadow
    t_act3 = 15.0 * bar_s       # Bars 15..23 (37.5s – 60.0s): Act III — Patent Echo (Deepest Darkness)
    t_act4 = 24.0 * bar_s       # Bars 24..32 (60.0s – 82.5s): Act IV  — Light from the Tradeoff
    t_act5 = 33.0 * bar_s       # Bars 33..45 (82.5s – 115.0s): Act V  — Kintsugi Reconciliation & Beautiful Ending

    # ==========================================================================
    # ACT I (Bars 0–6, 0.0s – 17.5s): THE OPEN COMMONS (Bright, Airy D Major 9)
    # Open Innovation Theme: [D4(62), A4(69), E5(76), F#5(78)]
    # ==========================================================================
    act1_chords = [
        (0, [62, 69, 76, 78], [50, 57, 64, 66], 38),   # Dmaj9 open fifths
        (1, [62, 69, 76, 78], [50, 57, 64, 66], 38),   # Dmaj9
        (2, [67, 74, 78, 81], [43, 50, 57, 66], 31),   # Gmaj9 (Lydian lift)
        (3, [64, 69, 73, 76], [45, 52, 57, 64], 33),   # A6/9
        (4, [62, 69, 76, 78], [50, 57, 64, 66], 38),   # Dmaj9
        (5, [67, 74, 78, 81], [43, 50, 57, 62], 31),   # Gmaj7
        (6, [64, 69, 74, 76], [45, 52, 57, 62], 33),   # A7sus4 (poised on the threshold of enclosure...)
    ]
    for bar_i, motif, pad_v, sub_r in act1_chords:
        bt = bar_i * bar_s
        # Airy sunlit pad halo
        pL, pR = synth_hypersphere_pad(pad_v, bar_s + 0.8 * b, swell=0.38 + 0.04 * bar_i, bright=0.72, orbit_hz=0.12, phase0=bar_i)
        bus_pad.add_stereo(pL, pR, bt, gain=0.72)

        # Open Commons plucked harp motif (breathing gently on beats 0, 0.75, 1.75, 2.75)
        for k, (bo, mn) in enumerate(zip([0.0, 0.75, 1.75, 2.75], motif)):
            h = synth_harp_glow(mn, 2.2 * b, vel=0.72 + 0.03 * bar_i, seed=seed + bar_i * 17 + k)
            bus_harp.add_mono(h, bt + bo * b, pan=-0.35 + 0.24 * k, gain=0.82)
            if k in (1, 2, 3):
                bell = synth_crystal_bell(mn + 12, 2.0 * b, vel=0.46, glassy=0.38)
                bus_bells.add_mono(bell, bt + (bo + 0.25) * b, pan=0.58 if k == 2 else -0.58, gain=0.72)

        if bar_i >= 2:
            bus_bass.add_mono(synth_sub_bass(sub_r, 3.8 * b, vel=0.45 + 0.04 * bar_i, warmth=0.14), bt, pan=0.0, gain=0.55)

    # Warm solo cello enters gently in Bars 4–6 singing the Open Commons melody before darkness arrives
    act1_cello = [
        (16.0, 2.2, 50, None, 0.56),   # D3 warm open string
        (18.5, 1.5, 57, None, 0.62),   # A3
        (20.0, 2.8, 62, 64,   0.66),   # D4 -> E4 lyrical swell
        (23.25, 1.5, 66, None, 0.68),  # F#4 sunlight peak
        (25.0, 2.8, 64, 62,   0.62),   # E4 -> D4 gentle descent toward Bar 7 shadow!
    ]
    for idx, (sb, db, mn, bto, gn) in enumerate(act1_cello):
        sig = synth_bowed_cello(mn, db * b, midi_bend_to=bto, bow_pressure=0.62, vib_depth_semi=0.22, gain=gn, seed=seed + 200 + idx)
        bus_cello.add_mono(sig, sb * b, pan=0.0, gain=0.92)

    # ==========================================================================
    # ACT II (Bars 7–14, 17.5s – 37.5s): COPYRIGHT ENTERS (DARK TONES APPEAR!)
    # Dark 16' organ drops into Bb/C# shadow; the Copyright Motif [A4 -> Bb4 -> F4 -> E4]
    # encloses the bright D major open commons into brooding D minor / Bb minor shadow!
    # ==========================================================================
    copyright_motif_hi = [69, 70, 65, 64]   # A4 -> Bb4 (enclosure!) -> F4 -> E4
    copyright_motif_lo = [57, 58, 53, 52]   # A3 -> Bb3 -> F3 -> E3 (dark cello voice)
    act2_prog = [
        # (bar_idx, sub_r, organ_notes, str_root, darkness)
        (7,  38, [38, 45, 50, 53], 50, 0.65),   # Dm (sudden shadow falls — F# collapses to F!)
        (8,  34, [34, 41, 46, 53], 46, 0.72),   # Bb (heavy flat-VI gravity!)
        (9,  31, [31, 38, 43, 46], 43, 0.76),   # Gm
        (10, 33, [33, 40, 45, 49], 45, 0.78),   # A7 (C# tension)
        (11, 38, [38, 45, 50, 53], 50, 0.80),   # Dm deeper
        (12, 34, [34, 41, 46, 49], 46, 0.84),   # Bbm (dark borrowed minor iv shadow!)
        (13, 31, [31, 38, 43, 46], 43, 0.85),   # Gm
        (14, 33, [33, 39, 45, 49], 45, 0.88),   # A7b5 (tritone Eb creeps in -> announcing Patent!)
    ]
    for bar_i, sub_r, org_v, str_r, dark in act2_prog:
        bt = bar_i * bar_s
        loc = bar_i - 7

        # Dark 16' Cathedral Pipe Organ enters — immediate unmistakable dark acoustic shift!
        oL, oR = synth_dark_cathedral_organ(org_v, bar_s + 0.9 * b, darkness=dark, swell=0.62 + 0.06 * loc)
        bus_organ.add_stereo(oL, oR, bt, gain=0.92)

        # Somber chamber strings holding the enclosure walls
        sL = synth_chamber_strings_ostinato(str_r, bar_s * 0.95, spiccato=False, intensity=0.55 + 0.05 * loc, seed=seed + 500 + bar_i)
        sR = synth_chamber_strings_ostinato(str_r, bar_s * 0.95, spiccato=False, intensity=0.55 + 0.05 * loc, seed=seed + 550 + bar_i)
        bus_strings.add_mono(sL, bt, pan=-0.62, gain=0.62)
        bus_strings.add_mono(sR, bt + 0.012, pan=0.62, gain=0.62)

        # Deep dark sub-bass pulse
        bus_bass.add_mono(synth_sub_bass(sub_r, 3.85 * b, vel=0.72 + 0.03 * loc, warmth=0.22), bt, pan=0.0, gain=0.78)

        # The COPYRIGHT MOTIF [A -> Bb -> F -> E]: echoed in dark muted acoustic harp/pluck on bars 7, 9, 11, 13
        if loc % 2 == 0:
            for k, (bo, mn) in enumerate(zip([0.0, 1.0, 2.0, 3.0], copyright_motif_hi)):
                # Darker, drier pluck (low-passed feeling of enclosure!)
                pl = synth_acoustic_autoseed_note(mn - 12, 1.35 * b, vel=0.68, harmonic_shimmer=0.08, seed=seed + 700 + bar_i * 7 + k)
                bus_harp.add_mono(fft_filter(pl, lp_hz=1850.0, order=2), bt + bo * b, pan=-0.42 + 0.14 * k, gain=0.76)

        # Slow solemn heartbeat drum pulse (deep dark muffled timpani/kick — zero bright cymbals in shadow!)
        bus_perc.add_mono(fft_filter(synth_drum("kick", vel=0.60 + 0.04 * loc, seed=seed + 800 + bar_i), lp_hz=680.0), bt, pan=0.0, gain=0.76)
        if loc >= 2:
            bus_perc.add_mono(fft_filter(synth_drum("kick", vel=0.44 + 0.03 * loc, seed=seed + 820 + bar_i), lp_hz=620.0), bt + 2.5 * b, pan=0.0, gain=0.66)
            bus_perc.add_mono(fft_filter(synth_drum("rim", vel=0.36, seed=seed + 840 + bar_i), lp_hz=1450.0), bt + 2.0 * b, pan=-0.20, gain=0.52)

    # Solo Cello in Act II: states the Copyright Motif [A3 -> Bb3 -> F3 -> E3] in brooding baritone, then tries to resist!
    act2_cello = [
        # Bars 7-8: Copyright Motif #1 (explicit, unforgettable!)
        (28.0, 1.2, 57, None, 0.80),   # A3
        (29.25, 1.5, 58, None, 0.86),  # Bb3! (dark minor-2nd shadow!)
        (31.0, 1.6, 53, None, 0.82),   # F3
        (32.75, 2.8, 52, None, 0.78),  # E3 brooding hold
        # Bars 9-10: Cello answers in G minor -> A7
        (36.0, 1.3, 55, None, 0.80),   # G3
        (37.5, 1.5, 58, 60,   0.86),   # Bb3 -> C4 yearning slide
        (39.25, 2.2, 57, None, 0.84),  # A3
        (41.75, 2.0, 61, None, 0.86),  # C#4 sharp tension
        # Bars 11-14: Copyright Motif #2 (deeper, darker over Bbm -> A7b5!)
        (44.0, 1.2, 57, None, 0.84),   # A3
        (45.25, 1.8, 58, None, 0.90),  # Bb3
        (47.25, 1.6, 53, None, 0.86),  # F3
        (49.0, 2.6, 52, 51,   0.88),   # E3 -> Eb3!! (dark semitone slide directly into Patent!)
        (52.0, 2.0, 55, None, 0.84),   # G3
        (54.25, 2.4, 51, 50,  0.90),   # Eb3 -> D3 ominous Phrygian cadence into Act III!
        (57.0, 2.8, 49, None, 0.88),   # C#3 deep dark bass bow leading straight into Patent!
    ]
    for idx, (sb, db, mn, bto, gn) in enumerate(act2_cello):
        sig = fft_filter(
            synth_bowed_cello(mn, db * b, midi_bend_to=bto, bow_pressure=0.74, vib_depth_semi=0.25, gain=gn, seed=seed + 900 + idx),
            lp_hz=1750.0, order=2,
        )
        bus_cello.add_mono(sig, sb * b, pan=0.0, gain=0.98)

    # ==========================================================================
    # ACT III (Bars 15–23, 37.5s – 60.0s): PATENT ECHOES — DEEPEST DARKNESS!
    # Patent echoes Copyright a fifth lower in dark Phrygian: [D4 -> Eb4 -> Bb3 -> A3]
    # Interlocking clockwork spiccato strings + 16' organ + deep Phrygian bass (D -> Eb -> C -> A)
    # ==========================================================================
    patent_motif = [62, 63, 58, 57]    # D4 -> Eb4 (Phrygian shadow!) -> Bb3 -> A3
    act3_prog = [
        (15, 38, [26, 38, 45, 50], 50, 0.92),   # D Phrygian pedal (ultra-deep D1 organ!)
        (16, 39, [27, 39, 46, 51], 51, 0.95),   # Eb major/minor dark Phrygian bII wall!
        (17, 36, [24, 36, 43, 48], 48, 0.94),   # Cm (dark brooding!)
        (18, 33, [21, 33, 39, 45], 45, 0.96),   # A dim / tritone shadow!
        (19, 38, [26, 38, 45, 50], 50, 0.96),   # D Phrygian peak darkness
        (20, 39, [27, 39, 46, 51], 51, 0.98),   # Eb shadow + Copyright & Patent canon overlap!
        (21, 34, [22, 34, 41, 46], 46, 0.95),   # Bbm (deepest trough)
        (22, 31, [23, 31, 38, 43], 43, 0.88),   # Gm -> preparing to crack open!
        (23, 33, [21, 33, 40, 45], 45, 0.78),   # A7sus4 -> first hairline golden crack at bar 23.5!
    ]
    for bar_i, sub_r, org_v, str_r, dark in act3_prog:
        bt = bar_i * bar_s
        loc = bar_i - 15

        # Massive dark 16' cathedral organ wall (tapers slightly on bar 23 as light approaches)
        oL, oR = synth_dark_cathedral_organ(org_v, bar_s + 0.85 * b, darkness=dark, swell=0.92 if loc < 8 else 0.74)
        bus_organ.add_stereo(oL, oR, bt, gain=0.98)

        # Mechanical interlocking Patent spiccato clockwork (16th/8th alternating L/R)
        for st in range(8):
            st_t = bt + st * 0.5 * b
            sp_r = str_r if st % 2 == 0 else (str_r - 5)
            sp = synth_chamber_strings_ostinato(sp_r, 0.42 * b, spiccato=True, intensity=0.72 + 0.04 * min(loc, 5), seed=seed + 1200 + bar_i * 11 + st)
            bus_strings.add_mono(fft_filter(sp, lp_hz=1700.0, order=2), st_t, pan=-0.68 if st % 2 == 0 else 0.68, gain=0.70)

        # Deep contrabass / sub-bass Phrygian weight (D1 -> Eb1 -> C1 -> A0!)
        bus_bass.add_mono(synth_sub_bass(sub_r, 3.85 * b, vel=0.90, warmth=0.28), bt, pan=0.0, gain=0.86)

        # CANON ECHO: Patent motif [D -> Eb -> Bb -> A] answered half-bar later by Copyright [A -> Bb -> F -> E]!
        if loc in (0, 2, 4, 5):
            for k, (bo, mn) in enumerate(zip([0.0, 1.0, 2.0, 3.0], patent_motif)):
                p_low = synth_acoustic_autoseed_note(mn - 12, 1.2 * b, vel=0.76, harmonic_shimmer=0.05, seed=seed + 1500 + bar_i * 7 + k)
                bus_harp.add_mono(fft_filter(p_low, lp_hz=1350.0, order=2), bt + bo * b, pan=0.52, gain=0.80)
        if loc in (4, 5):
            # Overlapping Copyright echo on the left — both dark enclosures locking in canon!
            for k, (bo, mn) in enumerate(zip([0.5, 1.5, 2.5, 3.5], copyright_motif_hi)):
                c_low = synth_acoustic_autoseed_note(mn - 12, 1.1 * b, vel=0.72, harmonic_shimmer=0.05, seed=seed + 1600 + bar_i * 7 + k)
                bus_harp.add_mono(fft_filter(c_low, lp_hz=1500.0, order=2), bt + bo * b, pan=-0.52, gain=0.76)

        # Deep dark mechanical clockwork percussion (muffled low kicks + dark woody ticks < 1200 Hz -> deepest shadow!)
        for kb, kv in [(0.0, 0.90), (1.5, 0.62), (2.5, 0.78)]:
            bus_perc.add_mono(fft_filter(synth_drum("kick", vel=kv, seed=seed + 1700 + bar_i * 5 + int(kb * 2)), lp_hz=520.0), bt + kb * b, pan=0.0, gain=0.80)
        for rb in (1.0, 3.0):
            bus_perc.add_mono(fft_filter(synth_drum("rim", vel=0.56, seed=seed + 1750 + bar_i * 3 + int(rb)), lp_hz=1180.0), bt + rb * b, pan=-0.18 if rb == 1.0 else 0.18, gain=0.64)
        if loc >= 2 and loc < 8:
            for hb in range(8):
                tick = fft_filter(synth_drum("rim" if hb in (3, 7) else "kick", vel=0.26, seed=seed + 1800 + bar_i * 9 + hb), lp_hz=950.0)
                bus_perc.add_mono(tick, bt + hb * 0.5 * b, pan=0.25 if hb % 2 == 0 else -0.25, gain=0.46)

        # At the very end of Bar 23 (58.75s): FIRST HAIRLINE GOLDEN CRACK OF LIGHT (single high F#5 bell!)
        if bar_i == 23:
            crack_bell = synth_crystal_bell(78, 3.2 * b, vel=0.72, glassy=0.38)  # F#5 piercing dark A7sus4!
            bus_bells.add_mono(crack_bell, bt + 2.5 * b, pan=0.22, gain=0.88)

    # Solo Cello in Act III: passionate, anguished Patent Echo [D3 -> Eb3 -> Bb2 -> A2] in deepest dark C/G register!
    act3_cello = [
        # Bars 15-16: Patent Motif stated on the rich dark G/C strings!
        (60.0, 1.3, 50, None, 0.90),   # D3
        (61.5, 1.8, 51, None, 0.96),   # Eb3!! (unmistakable Phrygian Patent shadow!)
        (63.5, 1.6, 46, None, 0.90),   # Bb2 deep C-string resonance
        (65.25, 2.5, 45, None, 0.88),  # A2 dark depth
        # Bars 17-18: Rising anguish against the clockwork enclosure
        (68.0, 1.4, 48, None, 0.88),   # C3
        (69.5, 1.6, 51, 53,   0.94),   # Eb3 -> F3 urgent slide
        (71.5, 2.0, 50, None, 0.90),   # D3
        (73.75, 2.0, 51, 50,  0.92),   # Eb3 -> D3 tritone friction
        # Bars 19-21: Peak darkness — cello climbs a full octave crying out the Patent+Copyright motif!
        (76.0, 1.3, 62, None, 0.96),   # D4
        (77.5, 1.8, 63, None, 1.00),   # Eb4 agonizing peak!
        (79.5, 1.6, 58, None, 0.94),   # Bb3
        (81.25, 2.4, 57, None, 0.92),  # A3
        (84.0, 2.2, 53, 55,   0.90),   # F3 -> G3 over Bbm
        # Bars 22-23: Turning upward from despair toward the Tradeoff crack of light!
        (88.0, 1.8, 55, 57,   0.86),   # G3 -> A3
        (90.0, 2.2, 58, 59,   0.88),   # Bb3 -> **B3 natural!!** (first dark->light inflection!)
        (92.5, 3.2, 61, 62,   0.90),   # C#4 -> D4 lifting directly into Act IV Tradeoff!
    ]
    for idx, (sb, db, mn, bto, gn) in enumerate(act3_cello):
        sig = fft_filter(
            synth_bowed_cello(mn, db * b, midi_bend_to=bto, bow_pressure=0.86, vib_depth_semi=0.26, gain=gn, seed=seed + 2100 + idx),
            lp_hz=1380.0, order=2,
        )
        bus_cello.add_mono(sig, sb * b, pan=0.0, gain=1.06)

    # ==========================================================================
    # ACT IV (Bars 24–32, 60.0s – 82.5s): LIGHT APPEARS FROM THE TRADEOFF!
    # The dark low bass pedal DOES NOT VANISH — instead, warm Lydian light (Gmaj7#11 -> A6/9 -> Bm9 -> Dmaj9)
    # refracts THROUGH the shadow, showing how internalizing value funds the illumination!
    # ==========================================================================
    act4_prog = [
        # (bar_i, sub_r, pad_voicing, harp_arp, bright)
        (24, 31, [43, 50, 54, 59, 61], [67, 71, 74, 78, 81], 0.56),   # Gmaj7#11 — first warm sunrise!
        (25, 33, [45, 52, 57, 61, 66], [69, 73, 76, 81, 85], 0.62),   # A6/9
        (26, 35, [47, 54, 57, 61, 62], [71, 74, 78, 81, 85], 0.66),   # Bm9 (bittersweet tradeoff!)
        (27, 38, [50, 57, 61, 64, 66], [74, 78, 81, 85, 88], 0.72),   # Dmaj9 (brightening!)
        (28, 31, [43, 50, 54, 59, 61], [67, 74, 78, 81, 85], 0.76),   # Gmaj7#11 fuller
        (29, 33, [45, 52, 57, 61, 66], [69, 76, 81, 85, 88], 0.80),   # A6/9
        (30, 35, [47, 54, 57, 62, 66], [71, 78, 81, 86, 88], 0.84),   # Bm11
        (31, 31, [43, 50, 54, 59, 62], [67, 74, 79, 83, 86], 0.88),   # Gmaj9 rising swell
        (32, 33, [45, 52, 57, 62, 66], [69, 76, 81, 86, 88], 0.92),   # A13sus4 radiant lift into Reconciliation!
    ]
    for bar_i, sub_r, pad_v, arp, br in act4_prog:
        bt = bar_i * bar_s
        loc = bar_i - 24

        # Warm glowing stereo Hypersphere pad gradually replacing the dark organ shadow!
        pL, pR = synth_hypersphere_pad(pad_v, bar_s + 0.9 * b, swell=0.62 + 0.04 * loc, bright=br, orbit_hz=0.16, phase0=bar_i)
        bus_pad.add_stereo(pL, pR, bt, gain=0.88)

        # Gentle residual warm cathedral organ foundation (the Tradeoff keeps structural foundation!)
        if loc < 5:
            oL, oR = synth_dark_cathedral_organ(pad_v[:3], bar_s + 0.8 * b, darkness=max(0.25, 0.65 - 0.10 * loc), swell=0.42 - 0.04 * loc)
            bus_organ.add_stereo(oL, oR, bt, gain=0.62)

        # Rising sunlit Harp + Crystal Bell arpeggios ("Light from the Tradeoff"!)
        for k, mn in enumerate(arp):
            nt = bt + k * 0.72 * b
            hp = synth_harp_glow(mn, 1.9 * b, vel=0.66 + 0.03 * loc, seed=seed + 2400 + bar_i * 13 + k)
            bus_harp.add_mono(hp, nt, pan=-0.58 + 0.29 * k, gain=0.84)
            if k >= 2:
                bl = synth_crystal_bell(mn, 1.4 * b, vel=0.32 + 0.03 * loc, glassy=0.35)
                bus_bells.add_mono(bl, nt + 0.12 * b, pan=0.64 - 0.22 * (k - 2), gain=0.64)

        # Warm soaring chamber strings lifting from bar 27+
        if loc >= 3:
            stL = synth_chamber_strings_ostinato(pad_v[0], bar_s * 0.96, spiccato=False, intensity=0.58 + 0.06 * (loc - 3), seed=seed + 2600 + bar_i)
            stR = synth_chamber_strings_ostinato(pad_v[0] + 12, bar_s * 0.96, spiccato=False, intensity=0.52 + 0.06 * (loc - 3), seed=seed + 2650 + bar_i)
            bus_strings.add_mono(stL, bt, pan=-0.58, gain=0.66)
            bus_strings.add_mono(stR, bt + 0.015, pan=0.58, gain=0.66)

        # Warm supportive bass foundation
        bus_bass.add_mono(synth_sub_bass(sub_r, 3.85 * b, vel=0.72 + 0.02 * loc, warmth=0.20), bt, pan=0.0, gain=0.74)

        # Light organic percussion (soft pulse building gently toward Act V reconciliation)
        bus_perc.add_mono(synth_drum("kick", vel=0.54 + 0.04 * loc, seed=seed + 2800 + bar_i), bt, pan=0.0, gain=0.62)
        if loc >= 3:
            bus_perc.add_mono(synth_drum("kick", vel=0.46 + 0.03 * loc, seed=seed + 2820 + bar_i), bt + 2.5 * b, pan=0.0, gain=0.58)
            bus_perc.add_mono(synth_drum("snare", vel=0.44 + 0.04 * loc, seed=seed + 2840 + bar_i), bt + 2.0 * b, pan=-0.06, gain=0.54)
            for hb in range(8):
                bus_perc.add_mono(synth_drum("hat", vel=0.26 + 0.02 * loc, seed=seed + 2860 + bar_i * 8 + hb), bt + hb * 0.5 * b, pan=0.26 if hb % 2 == 0 else -0.26, gain=0.46)

        # Kintsugi Golden Seam Chime on Bar 24 (Shadow -> Tradeoff) and Bar 32 (Tradeoff -> Reconciliation)
        if bar_i in (24, 32):
            gold = synth_crystal_bell(81 if bar_i == 24 else 85, 2.8 * b, vel=0.56, glassy=0.40)
            bus_bells.add_mono(gold, bt + 0.05 * b, pan=0.32 if bar_i == 24 else -0.32, gain=0.74)

    # Solo Cello in Act IV: rising from dark tenor into luminous singing upper A-string!
    act4_cello = [
        (96.5, 2.0, 59, None, 0.78),   # B3 (bright Lydian 3rd over G!)
        (98.75, 1.8, 61, 62,  0.82),   # C#4 -> D4 warm awakening
        (101.0, 2.4, 66, None, 0.86),  # F#4 sunlight hold!
        (103.75, 1.6, 64, None, 0.82), # E4
        (105.5, 2.2, 62, 64,  0.84),   # D4 -> E4 over Bm9
        (108.0, 3.0, 66, None, 0.88),  # F#4 over Dmaj9
        (112.0, 1.8, 67, 69,  0.90),   # G4 -> A4 soaring upward!
        (114.0, 2.2, 71, None, 0.92),  # B4 radiant A-string bloom
        (116.5, 2.4, 73, 74,  0.94),   # C#5 -> D5 yearning summit!
        (119.5, 2.0, 71, None, 0.90),  # B4
        (122.0, 2.0, 69, 71,  0.92),   # A4 -> B4
        (124.25, 2.2, 74, None, 0.94), # D5
        (126.75, 2.0, 73, None, 0.92), # C#5
        (129.0, 3.2, 73, 74,  0.96),   # C#5 -> D5 breathless lift straight into Act V Reconciliation!
    ]
    for idx, (sb, db, mn, bto, gn) in enumerate(act4_cello):
        sig = synth_bowed_cello(mn, db * b, midi_bend_to=bto, bow_pressure=0.78, vib_depth_semi=0.26, gain=gn, seed=seed + 3100 + idx)
        bus_cello.add_mono(sig, sb * b, pan=0.0, gain=1.02)

    # ==========================================================================
    # ACT V (Bars 33–44, 82.5s – 115.0s): KINTSUGI RECONCILIATION & BEAUTIFUL ENDING!
    # THE PAYOFF:
    #   - Reconciled Copyright: [A4 -> B4 -> F#4 -> E4]  (Bb->B, F->F#: luminous D Major!)
    #   - Reconciled Patent   : [D4 -> E4 -> B3  -> A3]  (Eb->E, Bb->B: exact canon a 5th below!)
    # Both motifs now interlock joyfully around the Open Commons theme [D, A, E, F#],
    # gilded with Kintsugi golden chimes, then gently taper into a breathtaking Dmaj9 sunset!
    # ==========================================================================
    rec_copyright = [69, 71, 66, 64]   # A4 -> B4 -> F#4 -> E4 (Reconciled Copyright!)
    rec_patent = [62, 64, 59, 57]      # D4 -> E4 -> B3  -> A3 (Reconciled Patent!)
    act5_prog = [
        # Part V-A: Radiant Full Reconciliation Climax (Bars 33–38)
        (33, 38, [50, 57, 61, 64, 66], 1.00, True),   # Dmaj9!
        (34, 35, [47, 54, 57, 61, 62], 0.98, True),   # Bm9
        (35, 31, [43, 50, 54, 59, 61], 1.00, True),   # Gmaj7#11 (Lydian joy!)
        (36, 33, [45, 52, 57, 61, 66], 0.98, True),   # A6/9
        (37, 38, [50, 57, 61, 64, 66], 0.94, True),   # Dmaj9 (grand warmth)
        (38, 31, [43, 50, 54, 59, 62], 0.80, True),   # Gmaj9 (begin graceful taper)
        # Part V-B: Serene Kintsugi Consolidation & Beautiful Ending (Bars 39–44)
        (39, 33, [45, 52, 57, 62, 66], 0.66, False),  # A13sus4 exhale
        (40, 38, [50, 57, 61, 64, 66], 0.56, False),  # Dmaj9 peaceful stillness
        (41, 35, [47, 54, 57, 62, 66], 0.48, False),  # Bm9 tender memory
        (42, 31, [43, 50, 54, 59, 62], 0.42, False),  # Gmaj9 warm sunset
        (43, 33, [45, 52, 57, 61, 64], 0.36, False),  # A6/9 gentle cadence
        (44, 38, [50, 57, 62, 66, 73, 76], 0.32, False), # Final luminous Dmaj9 resolution!
    ]
    for bar_i, sub_r, pad_v, eng_w, full_orch in act5_prog:
        bt = bar_i * bar_s
        loc = bar_i - 33

        # Radiant converging Hypersphere Cathedral Halo
        pL, pR = synth_hypersphere_pad(pad_v, bar_s + (2.5 * b if bar_i == 44 else 1.1 * b), swell=0.88 * eng_w, bright=0.92 if full_orch else 0.62, orbit_hz=0.14 if full_orch else 0.06, phase0=bar_i)
        bus_pad.add_stereo(pL, pR, bt, gain=0.92)

        # Warm glowing chamber strings (orchestral warmth in V-A, silky cushion in V-B)
        if bar_i <= 42:
            stL = synth_chamber_strings_ostinato(pad_v[0], bar_s * 1.02, spiccato=False, intensity=0.86 * eng_w, seed=seed + 3500 + bar_i)
            stR = synth_chamber_strings_ostinato(pad_v[0] + 12, bar_s * 1.02, spiccato=False, intensity=0.76 * eng_w, seed=seed + 3550 + bar_i)
            bus_strings.add_mono(stL, bt, pan=-0.62 * eng_w, gain=0.78)
            bus_strings.add_mono(stR, bt + 0.012, pan=0.62 * eng_w, gain=0.78)

        # THE RECONCILED CANON: Copyright (Left, +12) & Patent (Right) weaving harmoniously together!
        if bar_i <= 43:
            for k, (bo, mn_c, mn_p) in enumerate(zip([0.0, 1.0, 2.0, 3.0], rec_copyright, rec_patent)):
                # Reconciled Copyright in luminous harp/bell on Left
                hc = synth_harp_glow(mn_c, 2.0 * b, vel=0.76 * eng_w, seed=seed + 3700 + bar_i * 7 + k)
                bus_harp.add_mono(hc, bt + bo * b, pan=-0.52 * eng_w, gain=0.86)
                # Reconciled Patent answering half-beat later on Right (exact canon, now in glowing harmony!)
                hp = synth_harp_glow(mn_p, 2.0 * b, vel=0.72 * eng_w, seed=seed + 3800 + bar_i * 7 + k)
                bus_harp.add_mono(hp, bt + (bo + 0.5) * b, pan=0.52 * eng_w, gain=0.84)
                if full_orch and k in (1, 3):
                    bl = synth_crystal_bell(mn_c + 12, 1.6 * b, vel=0.38 * eng_w, glassy=0.34)
                    bus_bells.add_mono(bl, bt + (bo + 0.25) * b, pan=0.66 if k == 1 else -0.66, gain=0.68)

        # Deep warm supportive bass
        if bar_i <= 43:
            bus_bass.add_mono(synth_sub_bass(sub_r, 3.9 * b, vel=0.84 * eng_w, warmth=0.22), bt, pan=0.0, gain=0.76)

        # Triumphant gentle percussion in V-A (tapers smoothly on bar 38 -> vanishes cleanly into V-B!)
        if full_orch:
            d_w = 0.72 if bar_i < 38 else 0.36
            if bar_i in (33, 37):
                bus_perc.add_mono(synth_drum("crash", vel=0.72 * eng_w, seed=seed + 3900 + bar_i), bt, pan=-0.18 if bar_i == 33 else 0.18, gain=0.68)
            for kb, kv in [(0.0, 0.86), (2.5, 0.70)]:
                if bar_i == 38 and kb > 0.5:
                    continue
                bus_perc.add_mono(synth_drum("kick", vel=kv, seed=seed + 3920 + bar_i * 5 + int(kb * 2)), bt + kb * b, pan=0.0, gain=d_w)
            for sb_p in (1.0, 3.0):
                if bar_i == 38 and sb_p > 1.5:
                    continue
                bus_perc.add_mono(synth_drum("snare", vel=0.68, seed=seed + 3940 + bar_i * 5 + int(sb_p)), bt + sb_p * b, pan=-0.05, gain=d_w * 0.88)
            if bar_i < 38:
                for hb in range(8):
                    bus_perc.add_mono(synth_drum("hat", vel=0.34 if hb % 2 == 0 else 0.18, seed=seed + 3960 + bar_i * 8 + hb), bt + hb * 0.5 * b, pan=0.28 if hb % 2 == 0 else -0.28, gain=0.52)

        # Kintsugi Golden Seam Chime on Bar 33 (Reconciliation sunrise) & Bar 39 (transition to serene coda)
        if bar_i in (33, 39):
            gold = synth_crystal_bell(81, 3.0 * b, vel=0.58, glassy=0.40)
            bus_bells.add_mono(gold, bt, pan=0.28 if bar_i == 33 else -0.28, gain=0.76)

    # Solo Cello in Act V: Soaring, Glorious D-Major Reconciliation Anthem -> Serene Final Open Commons Sigh!
    act5_cello = [
        # Part V-A (Bars 33–38): Ecstatic, luminous soaring cello melody uniting all themes!
        (132.0, 2.2, 74, None, 0.98),  # D5 radiant sunrise!
        (134.5, 1.5, 78, None, 0.98),  # F#5!
        (136.0, 2.6, 81, None, 1.00),  # A5 soaring high peak over Bm9!
        (139.0, 1.4, 78, None, 0.94),  # F#5
        (140.5, 2.4, 76, 78,   0.98),  # E5 -> F#5 ecstatic bend over Gmaj7#11!
        (143.25, 1.5, 74, None, 0.94), # D5
        (145.0, 2.8, 73, 74,   0.96),  # C#5 -> D5 over A6/9
        (148.0, 2.4, 78, None, 0.96),  # F#5
        (150.75, 1.6, 76, None, 0.92), # E5
        (152.5, 3.2, 74, None, 0.88),  # D5 warm serene float across Bar 38->39 into the coda!
        # Part V-B (Bars 39–43): Tender, breathtaking cello lullaby recalling the Open Commons [D, A, E, F# -> D]!
        (156.5, 2.6, 69, None, 0.78),  # A4 warm tenor glow
        (159.5, 2.8, 66, None, 0.76),  # F#4
        (162.5, 2.4, 64, 66,   0.74),  # E4 -> F#4 tender kiss
        (165.25, 2.8, 62, None, 0.72), # D4
        (168.5, 2.8, 59, 61,   0.68),  # B3 -> C#4 over G->A
        (171.75, 3.4, 64, 62,  0.66),  # E4 -> D4 peaceful sigh into final chord!
        # Final bar 44: single glowing sustained cello D3 + open harmonic D4 resting into cathedral silence
        (176.0, 6.2, 50, None, 0.58),  # D3 rich warm resting fundamental
    ]
    for idx, (sb, db, mn, bto, gn) in enumerate(act5_cello):
        bp = 0.84 if sb < 155.0 else 0.60
        sig = synth_bowed_cello(mn, db * b, midi_bend_to=bto, bow_pressure=bp, vib_depth_semi=0.25 if sb < 174 else 0.16, gain=gn, seed=seed + 4200 + idx)
        bus_cello.add_mono(sig, sb * b, pan=0.0, gain=1.02)

    # Final luminous Dmaj9 open-commons arpeggiated harp + crystal harmonic resolution chord (Bar 44 -> end)
    fin_t = 44.0 * bar_s
    fin_dur = max(4.2, total_s - fin_t - 0.15)
    for idx, mn in enumerate([50, 57, 62, 66, 73, 76, 81, 86]):
        hp_f = synth_harp_glow(mn, fin_dur, vel=0.58 if idx < 5 else 0.44, seed=seed + 4900 + idx)
        bus_harp.add_mono(hp_f, fin_t + idx * 0.065, pan=-0.28 + 0.08 * idx, gain=0.82)
        if idx >= 4:
            bl_f = synth_crystal_bell(mn, fin_dur, vel=0.38, glassy=0.30)
            bus_bells.add_mono(bl_f, fin_t + idx * 0.065, pan=0.22 - 0.06 * (idx - 4), gain=0.68)

    # ==========================================================================
    # MASTERING: ORTHOGONAL SPECTRAL CARVING, CONCERT-HALL SPACE & WARM LIMITING
    # ==========================================================================
    cello_L = fft_filter(bus_cello.L, hp_hz=62.0, lp_hz=5600.0, order=2)
    cello_R = fft_filter(bus_cello.R, hp_hz=62.0, lp_hz=5600.0, order=2)
    cello_L, cello_R = stereo_space_reverb(cello_L, cello_R, tail_s=2.8, wet=0.34, decay_s=0.74)

    harp_L, harp_R = stereo_space_reverb(bus_harp.L, bus_harp.R, tail_s=3.0, wet=0.36, decay_s=0.78)
    bell_L, bell_R = stereo_space_reverb(bus_bells.L, bus_bells.R, tail_s=3.2, wet=0.40, decay_s=0.85)
    org_L, org_R = stereo_space_reverb(bus_organ.L, bus_organ.R, tail_s=3.0, wet=0.30, decay_s=0.78)
    str_L, str_R = stereo_space_reverb(bus_strings.L, bus_strings.R, tail_s=2.4, wet=0.26, decay_s=0.62)
    pad_L, pad_R = stereo_space_reverb(bus_pad.L, bus_pad.R, tail_s=2.8, wet=0.26, decay_s=0.72)
    prc_L, prc_R = stereo_space_reverb(bus_perc.L, bus_perc.R, tail_s=1.2, wet=0.12, decay_s=0.28)
    bas_L = fft_filter(bus_bass.L, hp_hz=28.0, lp_hz=128.0, order=2)
    bas_R = fft_filter(bus_bass.R, hp_hz=28.0, lp_hz=128.0, order=2)

    mix_L = 1.18 * harp_L + 1.05 * bell_L + 0.94 * org_L + 0.84 * str_L + 0.86 * pad_L + 1.28 * cello_L + 0.82 * bas_L + 0.72 * prc_L
    mix_R = 1.18 * harp_R + 1.05 * bell_R + 0.94 * org_R + 0.84 * str_R + 0.86 * pad_R + 1.28 * cello_R + 0.82 * bas_R + 0.72 * prc_R

    mix_L = fft_filter(mix_L, hp_hz=24.0, lp_hz=18500.0, order=2)
    mix_R = fft_filter(mix_R, hp_hz=24.0, lp_hz=18500.0, order=2)

    pk_pre = max(float(np.max(np.abs(mix_L))), float(np.max(np.abs(mix_R))), 1e-9)
    dr = 0.88 / pk_pre
    mix_L = np.tanh(1.10 * dr * mix_L) / math.tanh(1.10)
    mix_R = np.tanh(1.10 * dr * mix_R) / math.tanh(1.10)

    pk_post = max(float(np.max(np.abs(mix_L))), float(np.max(np.abs(mix_R))), 1e-9)
    g = 0.89 / pk_post
    mix_L *= g
    mix_R *= g

    fi = min(int(0.05 * SR), n_tot // 20)
    fo = min(int(1.80 * SR), n_tot // 8)
    mix_L[:fi] *= np.linspace(0.0, 1.0, fi)
    mix_R[:fi] *= np.linspace(0.0, 1.0, fi)
    mix_L[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.6
    mix_R[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.6

    out_path = Path(out_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.column_stack([mix_L, mix_R])
    pcm_i16 = np.clip(np.round(pcm * 32767.0), -32767, 32767).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm_i16.tobytes())

    acts = [
        ("Act I. Open Commons (Innovation Theme)", t_act1, t_act2),
        ("Act II. Copyright Enters (First Shadow)", t_act2, t_act3),
        ("Act III. Patent Echoes (Deepest Darkness)", t_act3, t_act4),
        ("Act IV. Light from the Tradeoff (Lydian Sunrise)", t_act4, t_act5),
        ("Act V. Kintsugi Reconciliation & Beautiful Ending", t_act5, total_s),
    ]
    act_stats = []
    for name, a0, a1 in acts:
        act_stats.append({
            "act": name,
            "start_s": round(a0, 2),
            "end_s": round(a1, 2),
            "rms_dbfs": round(rms_dbfs(mix_L, mix_R, a0, a1), 2),
            "spectral_centroid_hz": round(spectral_centroid_hz(mix_L, mix_R, a0, a1), 1),
        })

    seams = []
    for name, ts in [("Act1->Act2 (Copyright)", t_act2), ("Act2->Act3 (Patent)", t_act3), ("Act3->Act4 (Tradeoff)", t_act4), ("Act4->Act5 (Reconcile)", t_act5)]:
        pre = rms_dbfs(mix_L, mix_R, ts - 1.2, ts - 0.05)
        post = rms_dbfs(mix_L, mix_R, ts + 0.05, ts + 1.2)
        seams.append({"seam": name, "t_s": round(ts, 2), "delta_db": round(post - pre, 2)})

    pk_db = float(20.0 * math.log10(max(float(np.max(np.abs(pcm))), 1e-12)))
    rms_all = rms_dbfs(mix_L, mix_R, 0.0, total_s)
    return {
        "title": "The Golden Bargain",
        "subtitle": "A Kintsugi Sonata on Copyright, Patent, Tradeoff, and Shared Light",
        "wav_path": str(out_path),
        "duration_s": round(total_s, 2),
        "peak_dbfs": round(pk_db, 2),
        "rms_dbfs": round(rms_all, 2),
        "crest_factor_db": round(pk_db - rms_all, 2),
        "clipping_samples": int(np.sum(np.abs(pcm_i16) >= 32766)),
        "acts": act_stats,
        "seams": seams,
        "semantic_blueprint_summary": {
            "mode": bp_dict.get("mode"),
            "base": bp_dict.get("base"),
            "orthogonality_score": bp_dict.get("orthogonality_score"),
            "masterpiece_vector_applied": bp_dict.get("masterpiece_vector_applied"),
            "kintsugi_vector_applied": bp_dict.get("kintsugi_vector_applied"),
            "inspiration_associations": bp_dict.get("inspiration_associations"),
            "has_formal_guarantee": bp_dict.get("has_formal_guarantee", False),
        },
    }


if __name__ == "__main__":
    out_wav = THIS_DIR / "results" / "the_golden_bargain.wav"
    report = render_the_golden_bargain(out_wav)
    print(json.dumps(report, indent=2))
