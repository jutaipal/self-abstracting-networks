#!/usr/bin/env python3
"""
compose_nested_in_the_seam_masterpiece.py
=========================================
Celebratory Finnish Symphonic Cello-Metal Masterpiece:
  "Nested in the Seam (The Light-Cone Symphony)"

Musical architecture encoding our compositional discoveries:
  - Key: D minor -> Picardy D major resolution (132 BPM, 4/4, ~82 seconds)
  - Solo Cello FRONT AND CENTER (rich multi-formant wooden cello resonance
    at 180/420/950/2400 Hz, expressive delayed vibrato, realistic bow attack,
    warm stereo hall reverb — honoring Jussi's exact mix request!)
  - Movement I  (0:00 - 0:18): Solo Cello Kintsugi theme over deep D1 cello drone
  - Movement II (0:18 - 0:40): Finnish Symphonic Metal Drive (drop-D chug +
    punchy kick/snare/hi-hat + soaring Cello lead + symphonic choir/strings)
  - Movement III(0:40 - 1:02): Nested Compression Canon — exact same melodic
    motif playing simultaneously at 2x (lead cello) and 0.5x (low brass/strings)
    over driving double-kick metal!
  - Movement IV (1:02 - 1:22): Grand Light-Cone Finale resolving to majestic
    D-major harmonic chord with sustained solo cello!
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
import numpy as np
from scipy import signal

SR = 44100
BPM = 132.0
BEAT = 60.0 / BPM  # ~0.4545 s

OUT_WAV = Path(
    "/home/agy/.gemini/antigravity-cli/brain/"
    "5543c501-f96e-40fe-8ebb-74a6169f4217/nested_in_the_seam_masterpiece.wav"
)


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def cello_voice(freq: float, dur: float, amp: float = 1.0, vib_depth: float = 0.011, bite: float = 0.45) -> np.ndarray:
    """Rich expressive bowed Solo Cello with multi-formant wooden body resonances."""
    n = max(int(dur * SR), 1)
    t = np.arange(n, dtype=np.float64) / SR
    # Delayed expressive vibrato (ramps in naturally over 0.16s)
    vib_env = np.clip((t - 0.10) / 0.18, 0.0, 1.0)
    inst_f = freq * (1.0 + vib_depth * vib_env * np.sin(2.0 * math.pi * 5.6 * t))
    phase = 2.0 * math.pi * np.cumsum(inst_f) / SR

    # Bowed sawtooth-like rich harmonic spectrum (up to 14th harmonic, warm rolloff)
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, 15):
        if freq * h > 11000.0:
            break
        # Natural cello odd/even wooden balance
        w = (1.0 / (h ** 1.05)) * (1.15 if h in (1, 2, 3, 5) else 0.88)
        sig += w * np.sin(h * phase + 0.15 * h)

    # Bow rosin attack transient (band-limited noise burst in first 35 ms)
    rng = np.random.default_rng(int(freq * 100) % 100000)
    bow_noise = rng.normal(0.0, 1.0, n) * np.exp(-t / 0.025) * bite * 0.18
    sig += bow_noise

    # Cello wooden body resonant formants (A0 ~ 180Hz, B1 ~ 420Hz, bridge hill ~ 950Hz, air ~ 2200Hz)
    body = np.zeros(n, dtype=np.float64)
    for fc, q, gain in ((185.0, 2.5, 0.90), (430.0, 3.0, 0.75), (960.0, 2.2, 0.55), (2150.0, 2.0, 0.30)):
        b, a = signal.iirpeak(fc / (SR * 0.5), q)
        body += gain * signal.lfilter(b, a, sig)
    out = 0.52 * sig + 0.48 * body

    # Expressive bow envelope (smooth attack, musical sustain, tapered release)
    att = min(int(0.055 * SR), n // 3)
    rel = min(int(0.11 * SR), n // 3)
    env = np.ones(n, dtype=np.float64)
    if att > 1:
        env[:att] = 0.5 * (1.0 - np.cos(np.pi * np.arange(att) / att))
    if rel > 1:
        env[-rel:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(rel) / rel))
    # Subtle phrasing swell
    env *= (0.90 + 0.14 * np.sin(math.pi * t / max(dur, 1e-4)))
    return out * env * amp


def metal_guitar_chug(freq: float, dur: float, palm_mute: bool = True, amp: float = 0.65) -> np.ndarray:
    """Drop-D high-gain power-chord rhythm (root + 5th + octave, tube overdrive + cab LP)."""
    n = max(int(dur * SR), 1)
    t = np.arange(n, dtype=np.float64) / SR
    raw = np.zeros(n, dtype=np.float64)
    for mult, g in ((1.0, 1.0), (1.4983, 0.78), (2.0, 0.55)):
        ph = 2.0 * math.pi * (freq * mult) * t
        raw += g * (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.33 * np.sin(3 * ph))
    # Soft-clipping tube overdrive
    drive = np.tanh(3.6 * raw)
    # 4x12 guitar cabinet low-pass (3.8 kHz) + mid-scoop warmth
    b_lp, a_lp = signal.butter(3, 3800.0 / (SR * 0.5), btype="low")
    b_hp, a_hp = signal.butter(2, 85.0 / (SR * 0.5), btype="high")
    cab = signal.lfilter(b_hp, a_hp, signal.lfilter(b_lp, a_lp, drive))
    if palm_mute:
        env = np.exp(-t / max(dur * 0.42, 0.04)) * np.minimum(t / 0.004, 1.0)
    else:
        env = np.minimum(t / 0.008, 1.0) * np.minimum((dur - t) / 0.03, 1.0)
        env = np.clip(env, 0.0, 1.0)
    return cab * env * amp


def string_pad_chord(midis: list[float], dur: float, amp: float = 0.35) -> np.ndarray:
    """Warm symphonic string ensemble pad."""
    n = max(int(dur * SR), 1)
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for m in midis:
        f0 = midi_to_hz(m)
        for det in (-0.0035, 0.0, +0.0038):
            f = f0 * (1.0 + det)
            ph = 2.0 * math.pi * f * t
            sig += (np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.22 * np.sin(3 * ph) + 0.10 * np.sin(4 * ph))
    sig /= max(len(midis) * 3.0, 1.0)
    b_lp, a_lp = signal.butter(2, 2600.0 / (SR * 0.5), btype="low")
    sig = signal.lfilter(b_lp, a_lp, sig)
    att = min(int(0.22 * SR), n // 3)
    rel = min(int(0.28 * SR), n // 3)
    env = np.ones(n, dtype=np.float64)
    if att > 1:
        env[:att] = np.linspace(0.0, 1.0, att)
    if rel > 1:
        env[-rel:] = np.linspace(1.0, 0.0, rel)
    return sig * env * amp


def kick_drum(amp: float = 0.95) -> np.ndarray:
    n = int(0.18 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    # Tight metal double-kick click + sub punch (160 Hz -> 48 Hz)
    f = 48.0 + 130.0 * np.exp(-t / 0.018)
    ph = 2.0 * math.pi * np.cumsum(f) / SR
    sub = np.sin(ph) * np.exp(-t / 0.065)
    click = np.sin(2.0 * math.pi * 2400.0 * t) * np.exp(-t / 0.004) * 0.35
    return np.tanh(1.5 * (sub + click)) * amp


def snare_drum(amp: float = 0.80) -> np.ndarray:
    n = int(0.22 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(777)
    tone = np.sin(2.0 * math.pi * 195.0 * t) * np.exp(-t / 0.045) * 0.65
    noise = rng.normal(0.0, 1.0, n) * np.exp(-t / 0.085)
    b, a = signal.butter(2, [900.0 / (SR * 0.5), 7500.0 / (SR * 0.5)], btype="band")
    wires = signal.lfilter(b, a, noise) * 0.85
    return np.tanh(1.3 * (tone + wires)) * amp


def hihat_cymbal(open_hat: bool = False, amp: float = 0.25) -> np.ndarray:
    dur = 0.55 if open_hat else 0.065
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(999 if open_hat else 888)
    noise = rng.normal(0.0, 1.0, n)
    b, a = signal.butter(3, 6200.0 / (SR * 0.5), btype="high")
    filt = signal.lfilter(b, a, noise)
    tau = 0.20 if open_hat else 0.020
    return filt * np.exp(-t / tau) * amp


def add_stereo_reverb(left: np.ndarray, right: np.ndarray, wet: float = 0.24) -> tuple[np.ndarray, np.ndarray]:
    """Lush, clean Schroeder-style stereo hall reverb with early reflections."""
    out_l = left.copy()
    out_r = right.copy()
    taps_l = [(0.023, 0.32), (0.047, 0.25), (0.079, 0.19), (0.131, 0.14), (0.211, 0.10), (0.317, 0.06)]
    taps_r = [(0.029, 0.32), (0.053, 0.25), (0.089, 0.19), (0.149, 0.14), (0.229, 0.10), (0.347, 0.06)]
    rev_l = np.zeros_like(left)
    rev_r = np.zeros_like(right)
    for dt_s, g in taps_l:
        d = int(dt_s * SR)
        rev_l[d:] += g * (0.7 * left[:-d] + 0.3 * right[:-d])
    for dt_s, g in taps_r:
        d = int(dt_s * SR)
        rev_r[d:] += g * (0.7 * right[:-d] + 0.3 * left[:-d])
    b, a = signal.butter(2, 4200.0 / (SR * 0.5), btype="low")
    rev_l = signal.lfilter(b, a, rev_l)
    rev_r = signal.lfilter(b, a, rev_r)
    return (1.0 - wet * 0.35) * out_l + wet * rev_l, (1.0 - wet * 0.35) * out_r + wet * rev_r


def place(buf: np.ndarray, clip: np.ndarray, beat_pos: float, gain: float = 1.0) -> None:
    s = int(beat_pos * BEAT * SR)
    if s >= len(buf) or s < 0:
        return
    e = min(s + len(clip), len(buf))
    buf[s:e] += clip[: e - s] * gain


def main() -> None:
    # 180 beats (~81.8 seconds at 132 BPM = 45 bars of 4/4!)
    total_beats = 184
    n_tot = int((total_beats * BEAT + 2.5) * SR)
    mix_l = np.zeros(n_tot, dtype=np.float64)
    mix_r = np.zeros(n_tot, dtype=np.float64)

    def add_stereo(clip: np.ndarray, beat_pos: float, pan: float = 0.0, gain: float = 1.0) -> None:
        # pan in [-1 (L), +1 (R)]
        gl = gain * math.cos((pan + 1.0) * math.pi / 4.0)
        gr = gain * math.sin((pan + 1.0) * math.pi / 4.0)
        place(mix_l, clip, beat_pos, gl)
        place(mix_r, clip, beat_pos, gr)

    kick_s = kick_drum(0.95)
    snare_s = snare_drum(0.82)
    hat_c = hihat_cymbal(False, 0.22)
    hat_o = hihat_cymbal(True, 0.30)

    # Core Finnish Symphonic D-Minor Progression (8-bar cycle = 32 beats):
    #   Dm (D2=38) -> Bb (Bb1=34) -> F (F2=41) -> C (C2=36)
    #   Gm (G1=43) -> Dm (D2=38) -> Bb (Bb1=34) -> A7 (A1=33)
    prog_roots = [38, 34, 41, 36, 43, 38, 34, 33]
    prog_chords = [
        [50, 53, 57, 62],  # Dm
        [46, 50, 53, 58],  # Bb
        [48, 53, 57, 60],  # F
        [48, 52, 55, 60],  # C
        [46, 50, 55, 58],  # Gm
        [50, 53, 57, 62],  # Dm
        [46, 50, 53, 58],  # Bb
        [45, 49, 52, 57],  # A major (dominant pull to Dm!)
    ]

    # Signature Kintsugi Solo Cello Theme (16 beats = 4 bars, soaring melancholic Nordic motif!)
    # (midi_note, start_beat_offset, duration_beats)
    theme_a = [
        (50, 0.0, 2.0), (57, 2.0, 1.5), (58, 3.5, 0.5),
        (57, 4.0, 1.5), (53, 5.5, 1.5), (50, 7.0, 1.0),
        (53, 8.0, 2.0), (60, 10.0, 1.5), (57, 11.5, 0.5),
        (55, 12.0, 2.5), (52, 14.5, 1.5),
    ]
    theme_b = [
        (55, 0.0, 2.0), (62, 2.0, 1.5), (60, 3.5, 0.5),
        (58, 4.0, 1.5), (57, 5.5, 1.5), (53, 7.0, 1.0),
        (58, 8.0, 2.0), (57, 10.0, 1.0), (55, 11.0, 1.0),
        (57, 12.0, 2.5), (55, 14.5, 0.75), (53, 15.25, 0.75),
    ]

    # =========================================================================
    # MOVEMENT I (Beats 0..32, 0:00-0:15): SOLO CELLO IN THE SEAM
    # =========================================================================
    for bar in range(8):
        b0 = bar * 4.0
        # Deep resonant cello drone + warm strings
        drone = cello_voice(midi_to_hz(prog_roots[bar]), 4.05 * BEAT, amp=0.52, vib_depth=0.005, bite=0.25)
        add_stereo(drone, b0, pan=-0.12, gain=1.0)
        pad = string_pad_chord(prog_chords[bar], 4.1 * BEAT, amp=0.28)
        add_stereo(pad, b0, pan=+0.20, gain=1.0)
    # Solo Cello front-and-center!
    for m, off, dur in theme_a:
        add_stereo(cello_voice(midi_to_hz(m), dur * BEAT * 1.03, amp=1.18, vib_depth=0.012, bite=0.50), off, pan=0.0, gain=1.0)
    for m, off, dur in theme_b:
        add_stereo(cello_voice(midi_to_hz(m), dur * BEAT * 1.03, amp=1.22, vib_depth=0.013, bite=0.55), 16.0 + off, pan=0.0, gain=1.0)

    # =========================================================================
    # MOVEMENT II (Beats 32..96, 0:15-0:44): SYMPHONIC FINNISH CELLO-METAL DRIVE
    # =========================================================================
    for rep in range(2):
        sec_start = 32.0 + rep * 32.0
        for bar in range(8):
            b0 = sec_start + bar * 4.0
            root_f = midi_to_hz(prog_roots[bar])
            # Symphonic strings + sub-bass cello foundation
            add_stereo(string_pad_chord(prog_chords[bar], 4.05 * BEAT, amp=0.38), b0, pan=0.0, gain=1.0)
            add_stereo(cello_voice(root_f, 4.0 * BEAT, amp=0.48, vib_depth=0.004, bite=0.3), b0, pan=0.0, gain=1.0)
            # Double-tracked stereo drop-D metal rhythm guitars (gallop + open accents!)
            for sub in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
                pm = sub not in (0.0, 2.0)
                g_l = metal_guitar_chug(root_f, 0.48 * BEAT, palm_mute=pm, amp=0.52)
                g_r = metal_guitar_chug(root_f * 1.0025, 0.48 * BEAT, palm_mute=pm, amp=0.52)
                add_stereo(g_l, b0 + sub, pan=-0.72, gain=1.0)
                add_stereo(g_r, b0 + sub, pan=+0.72, gain=1.0)
            # Tight Finnish metal drums (driving kick + snare on 2 & 4 + hats)
            for kpos in (0.0, 0.5, 1.5, 2.0, 2.5, 3.5):
                add_stereo(kick_s, b0 + kpos, pan=0.0, gain=0.92)
            add_stereo(snare_s, b0 + 1.0, pan=0.05, gain=0.88)
            add_stereo(snare_s, b0 + 3.0, pan=0.05, gain=0.92)
            for hpos in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
                add_stereo(hat_o if (hpos == 0.0 and bar % 2 == 0) else hat_c, b0 + hpos, pan=-0.25, gain=0.80)

        # Soaring Solo Cello Lead (+ octave higher on 2nd pass for epic lift!)
        oct_shift = 12 if rep == 1 else 0
        for m, off, dur in theme_a:
            c1 = cello_voice(midi_to_hz(m + oct_shift), dur * BEAT * 1.04, amp=1.32, vib_depth=0.013, bite=0.60)
            add_stereo(c1, sec_start + off, pan=-0.05, gain=1.0)
            if rep == 1:
                # Harmony 3rd/lower cello doubling for massive Finnish symphonic warmth
                c2 = cello_voice(midi_to_hz(m), dur * BEAT * 1.04, amp=0.68, vib_depth=0.010, bite=0.45)
                add_stereo(c2, sec_start + off, pan=+0.15, gain=1.0)
        for m, off, dur in theme_b:
            c1 = cello_voice(midi_to_hz(m + oct_shift), dur * BEAT * 1.04, amp=1.36, vib_depth=0.014, bite=0.62)
            add_stereo(c1, sec_start + 16.0 + off, pan=-0.05, gain=1.0)
            if rep == 1:
                c2 = cello_voice(midi_to_hz(m), dur * BEAT * 1.04, amp=0.72, vib_depth=0.010, bite=0.45)
                add_stereo(c2, sec_start + 16.0 + off, pan=+0.15, gain=1.0)

    # =========================================================================
    # MOVEMENT III (Beats 96..144, 0:44-1:05): NESTED COMPRESSION CANON (DOUBLE-KICK!)
    # Exact same motif simultaneously at 2x (fast lead cello) AND 0.5x (deep macro cello)!
    # =========================================================================
    sec3 = 96.0
    for bar in range(12):
        b0 = sec3 + bar * 4.0
        root_f = midi_to_hz(prog_roots[bar % 8])
        add_stereo(string_pad_chord(prog_chords[bar % 8], 4.05 * BEAT, amp=0.42), b0, pan=0.0, gain=1.0)
        # Relentless 16th-note double-kick metal drive!
        for kpos in np.arange(0.0, 4.0, 0.25):
            add_stereo(kick_s, b0 + float(kpos), pan=0.0, gain=0.78 if (kpos % 0.5 == 0) else 0.58)
        add_stereo(snare_s, b0 + 1.0, pan=0.04, gain=0.95)
        add_stereo(snare_s, b0 + 3.0, pan=0.04, gain=0.98)
        for sub in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
            add_stereo(metal_guitar_chug(root_f, 0.45 * BEAT, palm_mute=(sub not in (0.0, 2.0)), amp=0.56), b0 + sub, pan=-0.76, gain=1.0)
            add_stereo(metal_guitar_chug(root_f * 1.003, 0.45 * BEAT, palm_mute=(sub not in (0.0, 2.0)), amp=0.56), b0 + sub, pan=+0.76, gain=1.0)
        add_stereo(hat_o, b0, pan=-0.25, gain=0.85)
        add_stereo(hat_o, b0 + 2.0, pan=+0.25, gain=0.80)

    # NESTED COMPRESSION: 0.5x macro-scale theme in deep baritone cello (beats 96..128)
    for m, off, dur in theme_a:
        add_stereo(cello_voice(midi_to_hz(m - 12), dur * 2.0 * BEAT, amp=0.95, vib_depth=0.008, bite=0.40),
                   sec3 + off * 2.0, pan=-0.18, gain=1.0)
    # Simultaneous 2x micro-scale theme in soaring high cello (repeating across beats 96..144!)
    for r3 in range(3):
        for m, off, dur in theme_a:
            add_stereo(cello_voice(midi_to_hz(m + 12), dur * 0.5 * BEAT * 1.05, amp=1.22, vib_depth=0.011, bite=0.58),
                       sec3 + r3 * 16.0 + off * 0.5, pan=+0.10, gain=1.0)
        for m, off, dur in theme_b:
            add_stereo(cello_voice(midi_to_hz(m + 12), dur * 0.5 * BEAT * 1.05, amp=1.25, vib_depth=0.012, bite=0.60),
                       sec3 + r3 * 16.0 + 8.0 + off * 0.5, pan=+0.10, gain=1.0)

    # =========================================================================
    # MOVEMENT IV (Beats 144..184, 1:05-1:23): GOLD IN THE HORIZON (D-MAJOR PICARDY FINALE!)
    # =========================================================================
    sec4 = 144.0
    # Final cadence: Bb -> C -> Dm -> A7 -> D MAJOR (F# = 54, 66 — radiant Picardy resolution!)
    fin_bars = [
        (34, [46, 50, 53, 58], 58),  # Bb
        (36, [48, 52, 55, 60], 60),  # C
        (38, [50, 53, 57, 62], 62),  # Dm
        (33, [45, 49, 52, 57], 61),  # A7 (C#)
        (38, [50, 54, 57, 62], 62),  # D MAJOR!
        (38, [50, 54, 57, 66], 66),  # D MAJOR (high F#!)
        (38, [38, 50, 54, 57, 62], 62),
        (38, [38, 50, 54, 57, 62], 50),
    ]
    for idx, (rt, ch, mel) in enumerate(fin_bars):
        b0 = sec4 + idx * 4.0
        dur_b = 8.0 if idx == 6 else 4.0
        if idx == 7:
            continue
        add_stereo(string_pad_chord(ch, dur_b * BEAT * 1.15, amp=0.50), b0, pan=0.0, gain=1.0)
        add_stereo(cello_voice(midi_to_hz(rt), dur_b * BEAT * 1.10, amp=0.65, vib_depth=0.005, bite=0.30), b0, pan=-0.10, gain=1.0)
        add_stereo(cello_voice(midi_to_hz(mel), dur_b * BEAT * 1.15, amp=1.35, vib_depth=0.015, bite=0.45), b0, pan=0.0, gain=1.0)
        if idx < 5:
            add_stereo(metal_guitar_chug(midi_to_hz(rt), 3.8 * BEAT, palm_mute=False, amp=0.50), b0, pan=-0.70, gain=1.0)
            add_stereo(metal_guitar_chug(midi_to_hz(rt) * 1.002, 3.8 * BEAT, palm_mute=False, amp=0.50), b0, pan=+0.70, gain=1.0)
            add_stereo(kick_s, b0, pan=0.0, gain=1.0)
            add_stereo(hat_o, b0, pan=0.0, gain=0.9)
            add_stereo(snare_s, b0 + 2.0, pan=0.0, gain=0.9)

    # Apply lush stereo hall reverb + warm gentle mastering limiter
    out_l, out_r = add_stereo_reverb(mix_l, mix_r, wet=0.25)
    # Soft master bus polish + exact -1 dBFS peak normalization
    out_l = np.tanh(out_l * 0.72)
    out_r = np.tanh(out_r * 0.72)
    peak = max(float(np.max(np.abs(out_l))), float(np.max(np.abs(out_r))), 1e-9)
    gain = 0.89 / peak
    out_l *= gain
    out_r *= gain

    # Smooth 2.5s fade-out tail
    fade = int(2.5 * SR)
    ramp = np.linspace(1.0, 0.0, fade) ** 1.5
    out_l[-fade:] *= ramp
    out_r[-fade:] *= ramp

    stereo = np.column_stack([out_l, out_r])
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUT_WAV), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    dur_sec = len(out_l) / SR
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(stereo ** 2))) + 1e-12)
    print(f"Composed masterpiece: {OUT_WAV} ({dur_sec:.1f}s stereo 44.1kHz, RMS={rms_db:.1f} dBFS)")


if __name__ == "__main__":
    main()
