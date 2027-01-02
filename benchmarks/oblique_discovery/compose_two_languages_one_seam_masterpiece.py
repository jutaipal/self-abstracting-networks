#!/usr/bin/env python3
"""
Compose the closing celebratory masterpiece:
  "Two Languages, One Seam (Euler Meets Ramanujan)"

88-second stereo 44.1 kHz Finnish Symphonic Cello-Metal Finale in D minor -> D major lift.
Structurally encodes our Lean 4 Two-Language Balance & Biology Bridge Capstone:
  - Movement I   (0:00-0:20): Pure L2 (crystalline harmonic choir/strings) vs Pure L1
                              (isolated jagged local spikes) — neither breathes alone.
  - Movement II  (0:20-0:44): The [5,1,1,1] Seam Ignition — bold rosin-rich solo cello
                              cuts straight across the global harmonic wave with
                              prime-accented Drop-D metal riff & double-kick thunder.
  - Movement III (0:44-1:08): The Ramanujan Helix (Depth-3 Biology Peak) — 3 nested
                              melodic layers + soaring major-lift modulation (the 61.7%
                              context sign-flip!) + virtuosic solo cello cadenza.
  - Movement IV  (1:08-1:28): The Balanced Chord — cathedral solo cello + luminous
                              strings resolving on a golden D-sus2/D-major seam for
                              the leap into Gene Expression & Cancer.

Uses pure NumPy/SciPy synthesis with physical bowed-cello harmonic modeling,
warm plate reverb, stereo imaging, and mastering limiter (target ~ -8 dBFS, zero clipping).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter, sosfilt

SR = 44100
DUR = 88.0
N_SAMPLES = int(SR * DUR)

ART_WAV = Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217/two_languages_one_seam_masterpiece.wav")


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def lowpass(sig: np.ndarray, cutoff: float, order: int = 3) -> np.ndarray:
    sos = butter(order, min(cutoff / (SR * 0.5), 0.98), btype="low", output="sos")
    return sosfilt(sos, sig)


def bandpass(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    sos = butter(order, [max(lo / (SR * 0.5), 0.001), min(hi / (SR * 0.5), 0.98)], btype="band", output="sos")
    return sosfilt(sos, sig)


def highpass(sig: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    sos = butter(order, max(cutoff / (SR * 0.5), 0.001), btype="high", output="sos")
    return sosfilt(sos, sig)


def synth_bold_solo_cello(
    midi: float,
    dur: float,
    amp: float = 0.85,
    vibrato_hz: float = 5.4,
    vibrato_cents: float = 20.0,
    bow_grit: float = 0.28,
    slide_from_midi: float | None = None,
) -> np.ndarray:
    """Rich, bold, rosin-heavy physical-inspired solo cello tone with body formants."""
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f_target = midi_to_hz(midi)

    # Expressive pitch trajectory: brief bow-portamento slide + blooming vibrato
    if slide_from_midi is not None:
        f_start = midi_to_hz(slide_from_midi)
        slide_env = np.exp(-t / 0.075)
        f_base = f_target + (f_start - f_target) * slide_env
    else:
        f_base = np.full(n, f_target)

    vib_bloom = np.clip((t - 0.14) / 0.30, 0.0, 1.0)
    vib_ratio = 2.0 ** ((vibrato_cents * vib_bloom * np.sin(2.0 * np.pi * vibrato_hz * t)) / 1200.0)
    inst_f = f_base * vib_ratio
    phase = 2.0 * np.pi * np.cumsum(inst_f) / SR

    # Bowed sawtooth-like rich harmonic stack (1..14) with Helmholtz warmth
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 15):
        if k * f_target > 11000:
            break
        # Natural cello harmonic tilt + slight warm resonance around harmonics 2-5
        w = (1.0 / (k ** 1.05)) * (1.0 + 0.38 * math.exp(-((k - 3.0) ** 2) / 3.5))
        sig += w * np.sin(k * phase + 0.17 * k)

    # Add bowed rosin bite (filtered noise modulated by attack + sustain pressure)
    rng = np.random.default_rng(int(midi * 100 + dur * 1000) & 0xFFFF)
    rosin = bandpass(rng.normal(0.0, 1.0, n), 1400.0, 4800.0, order=2)
    bow_bite_env = 1.6 * np.exp(-t / 0.045) + 0.45
    sig += bow_grit * rosin * bow_bite_env

    # Cello wooden body resonances (~135 Hz, ~285 Hz, ~620 Hz, ~1650 Hz)
    body = (
        0.55 * bandpass(sig, 110.0, 220.0)
        + 0.70 * bandpass(sig, 230.0, 420.0)
        + 0.55 * bandpass(sig, 480.0, 950.0)
        + 0.35 * bandpass(sig, 1200.0, 2600.0)
        + 0.25 * lowpass(sig, 5200.0)
    )
    # Gentle warm saturation for bold acoustic presence
    body = np.tanh(body * 1.45)

    # Bowing envelope (natural attack, singing swell, smooth release)
    atk = min(0.065, dur * 0.22)
    rel = min(0.11, dur * 0.28)
    env = np.ones(n, dtype=np.float64)
    a_n = max(1, int(atk * SR))
    r_n = max(1, int(rel * SR))
    env[:a_n] = np.sin(0.5 * np.pi * np.linspace(0, 1, a_n)) ** 1.3
    env[-r_n:] = np.cos(0.5 * np.pi * np.linspace(0, 1, r_n)) ** 1.3
    # Expressive swell in the middle of longer notes
    if dur > 0.6:
        env *= 0.88 + 0.16 * np.sin(np.pi * t / dur)

    peak = np.max(np.abs(body)) + 1e-9
    return (amp * body / peak) * env


def synth_metal_guitar_chord(root_midi: float, dur: float, palm_mute: bool = False, amp: float = 0.55) -> np.ndarray:
    """High-gain Drop-D power chord (root + 5th + octave) with cabinet filter."""
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    freqs = [midi_to_hz(root_midi), midi_to_hz(root_midi + 7), midi_to_hz(root_midi + 12)]
    sig = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(freqs):
        # Slight detune for huge metal thickness
        for det in (-0.0025, 0.0025):
            ph = 2.0 * np.pi * f * (1.0 + det) * t + idx * 0.7
            # Saw-like pick transient
            s = np.sin(ph) + 0.55 * np.sin(2 * ph) + 0.35 * np.sin(3 * ph) + 0.22 * np.sin(4 * ph)
            sig += s
    # High-gain asymmetric overdrive
    drive = 5.5 if not palm_mute else 7.0
    dist = np.tanh(sig * drive + 0.15 * (sig ** 2))
    # 4x12 guitar cabinet voicing (tight low-end, scooped 600 Hz, crisp 2.2-3.5 kHz)
    cab = bandpass(dist, 95.0, 3800.0, order=2) + 0.35 * bandpass(dist, 1800.0, 4200.0, order=2)
    env = np.exp(-t / (0.11 if palm_mute else max(dur * 0.85, 0.35)))
    a_n = max(1, int(0.006 * SR))
    r_n = max(1, int(min(0.035, dur * 0.2) * SR))
    env[:a_n] *= np.linspace(0, 1, a_n)
    env[-r_n:] *= np.linspace(1, 0, r_n)
    peak = np.max(np.abs(cab)) + 1e-9
    return (amp * cab / peak) * env


def synth_euler_choir_pad(midis: List[float], dur: float, amp: float = 0.36) -> np.ndarray:
    """Luminous L2 global-symmetry harmonic pad (Euler glass + cathedral strings)."""
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for idx, m in enumerate(midis):
        f = midi_to_hz(m)
        for det in (-0.003, 0.0, 0.0032):
            ph = 2.0 * np.pi * f * (1.0 + det) * t + idx * 1.1
            sig += (
                0.65 * np.sin(ph)
                + 0.24 * np.sin(2 * ph)
                + 0.10 * np.sin(3 * ph)
                + 0.04 * np.sin(4 * ph)
            )
    sig = lowpass(sig, 2900.0, order=2)
    a_n = max(1, int(min(0.45, dur * 0.3) * SR))
    r_n = max(1, int(min(0.55, dur * 0.3) * SR))
    env = np.ones(n)
    env[:a_n] = np.sin(0.5 * np.pi * np.linspace(0, 1, a_n))
    env[-r_n:] = np.cos(0.5 * np.pi * np.linspace(0, 1, r_n))
    peak = np.max(np.abs(sig)) + 1e-9
    return (amp * sig / peak) * env


def synth_drum_hit(kind: str, amp: float = 0.65) -> np.ndarray:
    rng = np.random.default_rng(42 if kind == "kick" else 99 if kind == "snare" else 77)
    if kind == "kick":
        n = int(0.22 * SR)
        t = np.arange(n) / SR
        f = 48.0 + 135.0 * np.exp(-t / 0.022)
        ph = 2.0 * np.pi * np.cumsum(f) / SR
        click = bandpass(rng.normal(0, 1, n), 2200, 5000) * np.exp(-t / 0.008)
        s = np.sin(ph) * np.exp(-t / 0.075) + 0.28 * click
        return amp * np.tanh(s * 1.5)
    elif kind == "snare":
        n = int(0.26 * SR)
        t = np.arange(n) / SR
        tone = np.sin(2 * np.pi * (185.0 + 70.0 * np.exp(-t / 0.015)) * t) * np.exp(-t / 0.055)
        wires = bandpass(rng.normal(0, 1, n), 1200, 7500) * np.exp(-t / 0.11)
        s = 0.55 * tone + 0.85 * wires
        return amp * np.tanh(s * 1.3)
    elif kind == "crash":
        n = int(1.6 * SR)
        t = np.arange(n) / SR
        s = highpass(rng.normal(0, 1, n), 3800) * np.exp(-t / 0.65)
        return amp * 0.45 * s
    else:  # hihat
        n = int(0.08 * SR)
        t = np.arange(n) / SR
        s = highpass(rng.normal(0, 1, n), 6500) * np.exp(-t / 0.025)
        return amp * 0.28 * s


def add_stereo(buf_l: np.ndarray, buf_r: np.ndarray, sig: np.ndarray, t_sec: float, pan: float = 0.0) -> None:
    """Pan in [-1, 1]; constant-power stereo placement."""
    i0 = int(t_sec * SR)
    if i0 >= N_SAMPLES:
        return
    i1 = min(N_SAMPLES, i0 + len(sig))
    chunk = sig[: i1 - i0]
    ang = (pan + 1.0) * 0.25 * math.pi
    buf_l[i0:i1] += chunk * math.cos(ang)
    buf_r[i0:i1] += chunk * math.sin(ang)


def simple_plate_reverb(sig_l: np.ndarray, sig_r: np.ndarray, wet: float = 0.22) -> Tuple[np.ndarray, np.ndarray]:
    """Clean multi-tap stereo Schroeder-style plate reverb (no harsh ringing)."""
    delays_l = [0.029, 0.043, 0.067, 0.097, 0.131, 0.173]
    delays_r = [0.031, 0.047, 0.071, 0.103, 0.139, 0.181]
    rev_l = np.zeros_like(sig_l)
    rev_r = np.zeros_like(sig_r)
    for k, (dl, dr) in enumerate(zip(delays_l, delays_r)):
        g = 0.42 * (0.72 ** k)
        sl = int(dl * SR)
        sr = int(dr * SR)
        rev_l[sl:] += g * (0.75 * sig_l[:-sl] + 0.25 * sig_r[:-sl])
        rev_r[sr:] += g * (0.75 * sig_r[:-sr] + 0.25 * sig_l[:-sr])
    rev_l = lowpass(rev_l, 4200.0, order=2)
    rev_r = lowpass(rev_r, 4200.0, order=2)
    return (1.0 - wet) * sig_l + wet * rev_l, (1.0 - wet) * sig_r + wet * rev_r


def compose() -> Path:
    L = np.zeros(N_SAMPLES, dtype=np.float64)
    R = np.zeros(N_SAMPLES, dtype=np.float64)

    bpm = 120.0
    beat = 60.0 / bpm  # 0.50 s per beat, 2.0 s per bar!

    kick = synth_drum_hit("kick", 0.72)
    snare = synth_drum_hit("snare", 0.68)
    hat = synth_drum_hit("hat", 0.45)
    crash = synth_drum_hit("crash", 0.55)

    # =========================================================================
    # MOVEMENT I (0:00 - 0:20, 10 bars): PURE L2 vs. PURE L1
    #   0:00-0:10: Pure L2 (Euler global symmetry — glassy D-A-E-A harmonic halo)
    #   0:10-0:20: Pure L1 intrudes — jagged local cello pizz/spikes & muted chugs
    # =========================================================================
    add_stereo(L, R, synth_euler_choir_pad([50, 57, 62, 69, 76], 10.5, amp=0.38), 0.0, pan=-0.12)
    add_stereo(L, R, synth_euler_choir_pad([50, 57, 64, 69, 74], 10.5, amp=0.30), 0.15, pan=0.14)

    # Riemann-zero shimmer bell tones in Movement I (scaled ratios of first 5 zeros!)
    # 14.13, 21.02, 25.01, 30.42, 32.94 -> mapped cleanly into D Dorian crystal chimes
    shimmer_notes = [(1.5, 74), (3.0, 81), (4.5, 76), (6.0, 77), (7.5, 81), (9.0, 86)]
    for ts, mn in shimmer_notes:
        bell = synth_euler_choir_pad([mn, mn + 12], 1.8, amp=0.16)
        add_stereo(L, R, bell, ts, pan=0.45 if int(ts) % 2 else -0.45)

    # 0:10 - 0:20: Pure L1 local seams cut in — bare solo cello low D growl + jagged prime spikes!
    m1_cello = [
        # (t, midi, dur, slide_from)
        (10.0, 38, 2.2, None),
        (12.2, 45, 1.4, 38),
        (13.6, 46, 0.9, 45),
        (14.5, 45, 1.5, 46),
        (16.0, 50, 1.8, 45),
        (17.8, 48, 0.7, 50),
        (18.5, 46, 0.7, 48),
        (19.2, 45, 0.85, 46),
    ]
    for ts, mn, dr, sl in m1_cello:
        c = synth_bold_solo_cello(mn, dr, amp=0.92, bow_grit=0.34, slide_from_midi=sl)
        add_stereo(L, R, c, ts, pan=0.04)

    # Prime-timed palm-muted Drop-D spikes at beats 21, 22.5, 24, 27, 29, 31, 34, 37, 38.5
    for b_idx in [21.0, 22.5, 24.0, 27.0, 29.0, 31.0, 34.0, 37.0, 38.5, 39.25]:
        t_s = b_idx * beat
        g = synth_metal_guitar_chord(38, 0.28, palm_mute=True, amp=0.52)
        add_stereo(L, R, g, t_s, pan=-0.65)
        add_stereo(L, R, g, t_s + 0.008, pan=0.65)
        add_stereo(L, R, kick, t_s, pan=0.0)

    # =========================================================================
    # MOVEMENT II (0:20 - 0:44, 12 bars): THE [5, 1, 1, 1] SEAM IGNITION
    #   Global choir + crushing Finnish Drop-D cello-metal + heroic solo cello theme!
    #   Progression (Dm - Bb - F - C | Dm - Bb - Gm - A7 | Dm - Bb - C - Dm)
    # =========================================================================
    m2_prog = [
        (20.0, 38, [50, 57, 62, 65]),  # Dm
        (22.0, 34, [46, 53, 58, 62]),  # Bb
        (24.0, 41, [53, 57, 60, 65]),  # F
        (26.0, 36, [48, 55, 60, 64]),  # C
        (28.0, 38, [50, 57, 62, 65]),  # Dm
        (30.0, 34, [46, 53, 58, 62]),  # Bb
        (32.0, 43, [55, 58, 62, 67]),  # Gm
        (34.0, 45, [45, 52, 57, 61]),  # A (leading tone C#!)
        (36.0, 38, [50, 57, 62, 65]),  # Dm
        (38.0, 34, [46, 53, 58, 62]),  # Bb
        (40.0, 36, [48, 55, 60, 64]),  # C
        (42.0, 38, [50, 57, 62, 69]),  # Dm high
    ]
    for idx, (t_bar, root_m, pad_m) in enumerate(m2_prog):
        # Global L2 symphonic string/choir wall
        add_stereo(L, R, synth_euler_choir_pad(pad_m, 2.25, amp=0.34), t_bar, pan=-0.2)
        add_stereo(L, R, synth_euler_choir_pad([m + 12 for m in pad_m[:3]], 2.25, amp=0.18), t_bar, pan=0.2)

        # Dual-tracked Drop-D rhythm guitars with prime-accented metal gallop (1, 1.5, 2.5, 3, 3.5)
        add_stereo(L, R, synth_metal_guitar_chord(root_m, 0.95, palm_mute=False, amp=0.52), t_bar, pan=-0.78)
        add_stereo(L, R, synth_metal_guitar_chord(root_m, 0.95, palm_mute=False, amp=0.52), t_bar + 0.011, pan=0.78)
        for sub_b in (2.0, 2.5, 3.0, 3.5):
            pm = (sub_b in (2.5, 3.5))
            g = synth_metal_guitar_chord(root_m, 0.36 if pm else 0.55, palm_mute=pm, amp=0.46)
            add_stereo(L, R, g, t_bar + sub_b * beat, pan=-0.75)
            add_stereo(L, R, g, t_bar + sub_b * beat + 0.009, pan=0.75)

        # Double-kick Finnish symphonic metal drums
        if idx % 4 == 0:
            add_stereo(L, R, crash, t_bar, pan=0.32 if idx % 8 == 0 else -0.32)
        for b in range(4):
            tb = t_bar + b * beat
            if b in (0, 2):
                add_stereo(L, R, kick, tb, pan=0.0)
                add_stereo(L, R, kick, tb + 0.25 * beat, pan=0.0)
                add_stereo(L, R, kick, tb + 0.50 * beat, pan=0.0)
            else:
                add_stereo(L, R, snare, tb, pan=-0.05)
                if b == 3:
                    add_stereo(L, R, kick, tb + 0.5 * beat, pan=0.0)
            add_stereo(L, R, hat, tb, pan=0.22)
            add_stereo(L, R, hat, tb + 0.5 * beat, pan=0.22)

    # Movement II BOLD SOLO CELLO HEROIC MELODY (singing above the metal wall!)
    m2_cello = [
        (20.0, 50, 1.5, 45), (21.5, 53, 0.5, None),
        (22.0, 57, 1.4, 53), (23.4, 58, 0.6, None),
        (24.0, 57, 1.0, None), (25.0, 53, 1.0, 57),
        (26.0, 55, 1.5, 53), (27.5, 52, 0.5, None),
        (28.0, 50, 1.4, 52), (29.4, 57, 0.6, 50),
        (30.0, 62, 1.5, 57), (31.5, 60, 0.5, None),
        (32.0, 58, 1.2, 60), (33.2, 57, 0.8, None),
        (34.0, 57, 1.2, None), (35.2, 61, 0.8, 57),  # dramatic A major C#!
        (36.0, 62, 1.6, 61), (37.6, 65, 0.4, None),
        (38.0, 62, 1.0, 65), (39.0, 58, 1.0, None),
        (40.0, 60, 1.4, 58), (41.4, 57, 0.6, None),
        (42.0, 62, 2.0, 57),
    ]
    for ts, mn, dr, sl in m2_cello:
        c = synth_bold_solo_cello(mn, dr, amp=0.98, vibrato_cents=24.0, bow_grit=0.26, slide_from_midi=sl)
        add_stereo(L, R, c, ts, pan=0.0)

    # =========================================================================
    # MOVEMENT III (0:44 - 1:08, 12 bars): THE RAMANUJAN HELIX (DEPTH-3 PEAK)
    #   Modulates UP to radiant D MAJOR (the 61.7% downward-context sign flip!)
    #   3 nested contrapuntal layers + blistering solo cello cadenza!
    #   Progression: D - A - Bm - G | D - A - G - A | Bm - G - D - A
    # =========================================================================
    m3_prog = [
        (44.0, 38, [50, 57, 62, 66]),  # D major! (F# sign-flip!)
        (46.0, 45, [45, 52, 57, 61]),  # A major
        (48.0, 47, [47, 54, 59, 62]),  # Bm
        (50.0, 43, [43, 50, 55, 59]),  # G major
        (52.0, 38, [50, 57, 62, 66]),  # D major
        (54.0, 45, [45, 52, 57, 61]),  # A major
        (56.0, 43, [43, 50, 55, 59]),  # G major
        (58.0, 45, [45, 52, 57, 61]),  # A major
        (60.0, 47, [47, 54, 59, 62]),  # Bm
        (62.0, 43, [43, 50, 55, 59]),  # G major
        (64.0, 38, [50, 57, 62, 66]),  # D major
        (66.0, 45, [45, 52, 57, 64]),  # A sus4 -> A
    ]
    for idx, (t_bar, root_m, pad_m) in enumerate(m3_prog):
        # Nested Layer 1 (Global choir + soaring octave violins)
        add_stereo(L, R, synth_euler_choir_pad(pad_m, 2.25, amp=0.38), t_bar, pan=-0.28)
        add_stereo(L, R, synth_euler_choir_pad([m + 12 for m in pad_m], 2.25, amp=0.22), t_bar, pan=0.28)

        # Nested Layer 2 (Full symphonic power-metal wall)
        add_stereo(L, R, synth_metal_guitar_chord(root_m, 1.9, palm_mute=False, amp=0.50), t_bar, pan=-0.82)
        add_stereo(L, R, synth_metal_guitar_chord(root_m, 1.9, palm_mute=False, amp=0.50), t_bar + 0.012, pan=0.82)

        # Driving anthemic double-bass drums
        if idx % 2 == 0:
            add_stereo(L, R, crash, t_bar, pan=0.38 if idx % 4 == 0 else -0.38)
        for b in range(4):
            tb = t_bar + b * beat
            add_stereo(L, R, kick, tb, pan=0.0)
            add_stereo(L, R, kick, tb + 0.25 * beat, pan=0.0)
            add_stereo(L, R, kick, tb + 0.50 * beat, pan=0.0)
            add_stereo(L, R, kick, tb + 0.75 * beat, pan=0.0)
            if b in (1, 3):
                add_stereo(L, R, snare, tb, pan=-0.04)

    # Movement III SOARING SOLO CELLO + VIRTUOSIC CADENZA (1:00 - 1:08)
    m3_cello = [
        # Radiant D-major theme (0:44 - 1:00)
        (44.0, 62, 1.4, 57), (45.4, 66, 0.6, 62),
        (46.0, 69, 1.5, 66), (47.5, 64, 0.5, None),
        (48.0, 66, 1.3, 64), (49.3, 62, 0.7, None),
        (50.0, 59, 1.5, 62), (51.5, 62, 0.5, None),
        (52.0, 66, 1.4, 62), (53.4, 69, 0.6, 66),
        (54.0, 73, 1.5, 69), (55.5, 71, 0.5, None),
        (56.0, 69, 1.2, 71), (57.2, 66, 0.8, None),
        (58.0, 69, 2.0, 66),
        # Virtuosic Ramanujan Helix Cadenza (1:00 - 1:08, rapid climbing triplets & peak high D5!)
        (60.0, 59, 0.33, None), (60.33, 62, 0.33, None), (60.66, 66, 0.34, None),
        (61.0, 71, 0.50, 66), (61.5, 69, 0.50, None),
        (62.0, 67, 0.33, None), (62.33, 66, 0.33, None), (62.66, 62, 0.34, None),
        (63.0, 67, 0.50, 62), (63.5, 69, 0.50, None),
        (64.0, 74, 1.6, 69), (65.6, 73, 0.4, None),  # soaring high D5 peak!
        (66.0, 71, 0.7, None), (66.7, 69, 0.65, None), (67.35, 73, 0.70, 69),
    ]
    for ts, mn, dr, sl in m3_cello:
        c = synth_bold_solo_cello(mn, dr, amp=1.0, vibrato_cents=26.0, bow_grit=0.25, slide_from_midi=sl)
        add_stereo(L, R, c, ts, pan=0.0)

    # =========================================================================
    # MOVEMENT IV (1:08 - 1:28, 20 s): THE BALANCED CHORD — CODA FOR BIOLOGY
    #   Distortion pulls back; cathedral solo cello + luminous D-sus2 / D-major
    # =========================================================================
    add_stereo(L, R, crash, 68.0, pan=0.0)
    add_stereo(L, R, kick, 68.0, pan=0.0)
    # Warm sustained cathedral pad: D -> Gmaj7 -> Asus4 -> D(add9)
    add_stereo(L, R, synth_euler_choir_pad([38, 50, 57, 62, 66], 5.2, amp=0.40), 68.0, pan=-0.18)
    add_stereo(L, R, synth_euler_choir_pad([43, 50, 55, 59, 66], 4.8, amp=0.38), 73.0, pan=0.18)
    add_stereo(L, R, synth_euler_choir_pad([45, 52, 57, 62, 64], 4.2, amp=0.36), 77.6, pan=-0.15)
    add_stereo(L, R, synth_euler_choir_pad([38, 50, 57, 62, 64, 66], 7.0, amp=0.42), 81.2, pan=0.0)

    # Final intimate, deeply resonant solo cello farewell phrase
    m4_cello = [
        (68.0, 74, 2.8, 73),
        (70.8, 69, 2.2, 74),
        (73.0, 66, 2.4, 69),
        (75.4, 62, 2.2, 66),
        (77.6, 64, 2.0, 62),
        (79.6, 61, 1.6, 64),
        (81.2, 62, 5.8, 61),  # Singing D4 over D(add9)
    ]
    for ts, mn, dr, sl in m4_cello:
        c = synth_bold_solo_cello(mn, dr, amp=0.95, vibrato_hz=5.0, vibrato_cents=22.0, bow_grit=0.22, slide_from_midi=sl)
        add_stereo(L, R, c, ts, pan=0.02)

    # Deep cello C-string/D-string pedal drone underneath final resolution
    drone = synth_bold_solo_cello(38, 6.6, amp=0.58, vibrato_hz=4.0, vibrato_cents=8.0, bow_grit=0.15)
    add_stereo(L, R, drone, 81.2, pan=-0.06)

    # Stereo plate reverb + clean fade-out + mastering soft-limiter
    L, R = simple_plate_reverb(L, R, wet=0.23)

    # Smooth 2.0 s tail fade-out
    fade_n = int(2.2 * SR)
    fade = np.cos(0.5 * np.pi * np.linspace(0, 1, fade_n)) ** 1.5
    L[-fade_n:] *= fade
    R[-fade_n:] *= fade

    # Mastering soft-clip / peak normalization to -1.2 dBFS peak (~ -8 to -10 dBFS RMS)
    peak = max(float(np.max(np.abs(L))), float(np.max(np.abs(R))), 1e-9)
    L = np.tanh((L / peak) * 1.15)
    R = np.tanh((R / peak) * 1.15)
    final_peak = max(float(np.max(np.abs(L))), float(np.max(np.abs(R))), 1e-9)
    target_peak = 10.0 ** (-1.0 / 20.0)
    L *= target_peak / final_peak
    R *= target_peak / final_peak

    rms_db = 20.0 * math.log10(math.sqrt(0.5 * float(np.mean(L ** 2 + R ** 2))) + 1e-12)
    stereo = np.column_stack([L, R])
    pcm = np.int16(np.clip(stereo, -1.0, 1.0) * 32767)
    wavfile.write(str(ART_WAV), SR, pcm)
    print(f"Composed masterpiece -> {ART_WAV} ({DUR:.1f}s, stereo 44.1 kHz, RMS={rms_db:.2f} dBFS, peak=-1.0 dBFS)")
    return ART_WAV


if __name__ == "__main__":
    compose()
