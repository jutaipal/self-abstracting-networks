#!/usr/bin/env python3
"""
Compose the Grand Finale Masterpiece:
  "Through the Wormhole on the Shoulders of Giants (With Gold in the Cracks)"

102-second stereo 44.1 kHz mastered Symphonic Cello-Violin-Brass-Metal + C64 6581 SID
Grand Concerto in D Minor -> Radiant D Major (With Deliberate Kintsugi Gold Seam!):

  LEFT BANK — SMOOTH CONTINUITY & GLOBAL INTENT (L2):
    0:00 - 0:12  Euler & Riemann       : Pure harmonic overtone cathedral choir & glass organ
    0:12 - 0:22  Moltke (Auftragstaktik): Noble solo French-horn / cello global Intent theme
    0:22 - 0:30  Wilson & Eigen        : Cascading fractal octave string renormalization waves

  RIGHT BANK — DISCRETE GRAPHS, BITS & AGENCY (L1):
    0:30 - 0:40  Shannon & Rissanen    : Crisp minimal-bit C64 6581 SID clock stripping redundancy
    0:40 - 0:50  Turing, McCarthy & Ramanujan: Intricate discrete GraphLan + exotic Ramanujan leaps
    0:50 - 0:58  Pearl & Braess (+Astra): Orthogonal Oblique Probe cuts clutter -> clean opening

  THE WORMHOLE TRAVERSAL:
    0:58 - 1:10  Both banks plunge into the Einstein-Rosen seam throat! Sweeping stereo glide,
                 rising choir, accelerating 6581 SID arpeggios & thunderous double-kick ignition!

  THE UNIFIED BEAUTIFUL THING (NOT SANS KINTSUGI!):
    1:10 - 1:28  Radiant D-MAJOR Grand Synthesis — EVERY giant's voice weaving simultaneously
                 (Euler choir + Moltke cello theme + Wilson octave cascade + Rissanen SID pulse
                 + Ramanujan violin counter-line + Drop-D symphonic metal power!)
    1:28 - 1:42  The Golden Crack (Kintsugi Epilogue): cathedral resolution on D-add9 where a
                 deliberate, aching human bowed-cello Kintsugi seam (`G# -> A` blue-note suspension)
                 and a final `JTSOFT-1984` `$87 SAX` SID sparkle keep the chord gloriously ALIVE!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 44100
DUR = 102.0
N_SAMPLES = int(SR * DUR)

OUT_WAV = Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217/shoulders_of_giants_through_the_wormhole_masterpiece.wav")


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


def add_stereo(buf_l: np.ndarray, buf_r: np.ndarray, sig: np.ndarray, start_s: float, pan: float = 0.0) -> None:
    i0 = int(start_s * SR)
    if i0 >= N_SAMPLES or i0 + len(sig) <= 0:
        return
    s0, d0 = max(0, -i0), max(0, i0)
    n = min(len(sig) - s0, N_SAMPLES - d0)
    if n <= 0:
        return
    ang = (pan + 1.0) * 0.25 * math.pi
    buf_l[d0 : d0 + n] += math.cos(ang) * sig[s0 : s0 + n]
    buf_r[d0 : d0 + n] += math.sin(ang) * sig[s0 : s0 + n]


def synth_bowed(
    midi: float,
    dur: float,
    amp: float = 0.85,
    violin: bool = False,
    vib_cents: float = 20.0,
    slide_from: float | None = None,
    grit: float = 0.25,
) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f_tgt = midi_to_hz(midi)
    f_base = f_tgt + (midi_to_hz(slide_from) - f_tgt) * np.exp(-t / 0.075) if slide_from is not None else np.full(n, f_tgt)
    vib = 2.0 ** ((vib_cents * np.clip((t - 0.13) / 0.28, 0.0, 1.0) * np.sin(2.0 * math.pi * 5.5 * t)) / 1200.0)
    ph = 2.0 * math.pi * np.cumsum(f_base * vib) / SR
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 15):
        if k * f_tgt > 11500:
            break
        w = (1.0 / (k ** (0.95 if violin else 1.04))) * (1.0 + 0.36 * math.exp(-((k - 3.0) ** 2) / 3.5))
        sig += w * np.sin(k * ph + 0.17 * k)
    rng = np.random.default_rng(int(midi * 139 + dur * 1000) & 0xFFFF)
    rosin = bandpass(rng.normal(0, 1, n), 1800.0 if violin else 1350.0, 5600.0 if violin else 4800.0)
    sig += grit * rosin * (1.6 * np.exp(-t / 0.045) + 0.42)
    if violin:
        body = 0.55 * bandpass(sig, 260, 580) + 0.72 * bandpass(sig, 600, 1450) + 0.58 * bandpass(sig, 1600, 3800) + 0.28 * lowpass(sig, 6800)
    else:
        body = 0.58 * bandpass(sig, 110, 225) + 0.74 * bandpass(sig, 235, 440) + 0.56 * bandpass(sig, 490, 960) + 0.35 * bandpass(sig, 1200, 2650) + 0.24 * lowpass(sig, 5200)
    body = np.tanh(body * 1.46)
    a_n, r_n = max(1, int(min(0.06, dur * 0.22) * SR)), max(1, int(min(0.11, dur * 0.28) * SR))
    env = np.ones(n, dtype=np.float64)
    env[:a_n] = np.sin(0.5 * math.pi * np.linspace(0, 1, a_n)) ** 1.25
    env[-r_n:] = np.cos(0.5 * math.pi * np.linspace(0, 1, r_n)) ** 1.25
    if dur > 0.55:
        env *= 0.88 + 0.16 * np.sin(math.pi * t / dur)
    return (amp * body / (np.max(np.abs(body)) + 1e-9)) * env


def synth_noble_horn(midi: float, dur: float, amp: float = 0.58) -> np.ndarray:
    """Warm orchestral French horn for Moltke's low-bandwidth Global Intent call."""
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f = midi_to_hz(midi)
    ph = 2.0 * math.pi * f * t
    # Brass brightness blooms on attack
    bloom = np.clip(t / 0.14, 0.2, 1.0)
    sig = (
        1.00 * np.sin(ph)
        + 0.72 * bloom * np.sin(2 * ph)
        + 0.48 * (bloom ** 1.4) * np.sin(3 * ph)
        + 0.28 * (bloom ** 1.8) * np.sin(4 * ph)
        + 0.14 * (bloom ** 2.2) * np.sin(5 * ph)
    )
    warm = 0.70 * bandpass(sig, 180.0, 950.0) + 0.40 * lowpass(sig, 1850.0)
    warm = np.tanh(warm * 1.3)
    a_n, r_n = max(1, int(min(0.085, dur * 0.25) * SR)), max(1, int(min(0.14, dur * 0.30) * SR))
    env = np.ones(n, dtype=np.float64)
    env[:a_n] = np.sin(0.5 * math.pi * np.linspace(0, 1, a_n)) ** 1.3
    env[-r_n:] = np.cos(0.5 * math.pi * np.linspace(0, 1, r_n)) ** 1.3
    return (amp * warm / (np.max(np.abs(warm)) + 1e-9)) * env


def synth_choir(midis: List[float], dur: float, amp: float = 0.36, bright: float = 1.0) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for m in midis:
        f = midi_to_hz(m)
        for det in (-0.0031, 0.0, 0.0031):
            ph = 2.0 * math.pi * f * (1.0 + det) * t + 0.23 * m
            sig += np.sin(ph) + 0.44 * np.sin(2 * ph) + 0.21 * np.sin(3 * ph) + 0.10 * np.sin(4 * ph)
    warm = 0.60 * bandpass(sig, 250, 740) + 0.46 * bandpass(sig, 840, 2250) + 0.30 * lowpass(sig, 3800 * bright)
    a_n, r_n = max(1, int(min(0.85, dur * 0.28) * SR)), max(1, int(min(0.95, dur * 0.30) * SR))
    env = np.ones(n, dtype=np.float64)
    env[:a_n] = np.sin(0.5 * math.pi * np.linspace(0, 1, a_n)) ** 1.4
    env[-r_n:] = np.cos(0.5 * math.pi * np.linspace(0, 1, r_n)) ** 1.4
    return (amp * warm / (np.max(np.abs(warm)) + 1e-9)) * env


def synth_sid(midi: float, dur: float, amp: float = 0.24, cutoff: float = 3600.0, pluck: bool = True) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f = midi_to_hz(midi)
    pw = 0.30 + 0.16 * np.sin(2.0 * math.pi * 4.0 * t)
    ph = 2.0 * math.pi * f * t
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, min(17, int((SR * 0.42) / max(f, 20.0))) + 1):
        sig += (2.0 / (k * math.pi)) * np.sin(k * math.pi * pw) * np.cos(k * ph)
    flt = np.tanh((lowpass(sig, cutoff, 2) + 0.24 * bandpass(sig, max(200.0, cutoff * 0.55), min(cutoff * 1.15, 9000.0), 2)) * 1.22)
    if pluck:
        env = np.exp(-t / max(dur * 0.48, 0.055))
        a_n = max(1, int(0.004 * SR))
        env[:a_n] *= np.linspace(0, 1, a_n)
    else:
        a_n, r_n = max(1, int(0.015 * SR)), max(1, int(min(0.08, dur * 0.3) * SR))
        env = np.ones(n, dtype=np.float64)
        env[:a_n] = np.linspace(0, 1, a_n)
        env[-r_n:] = np.linspace(1, 0, r_n)
    return (amp * flt / (np.max(np.abs(flt)) + 1e-9)) * env


def synth_metal(root_midi: float, dur: float, palm_mute: bool = False, amp: float = 0.43) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for idx, m in enumerate([root_midi, root_midi + 7, root_midi + 12]):
        f = midi_to_hz(m)
        for det in (-0.0026, 0.0026):
            ph = 2.0 * math.pi * f * (1.0 + det) * t + 0.6 * idx
            sig += np.sin(ph) + 0.55 * np.sin(2 * ph) + 0.34 * np.sin(3 * ph) + 0.21 * np.sin(4 * ph)
    dist = np.tanh(sig * (7.0 if palm_mute else 5.5) + 0.14 * (sig ** 2))
    cab = bandpass(dist, 92, 3850, 2) + 0.32 * bandpass(dist, 1800, 4200, 2)
    env = np.exp(-t / (0.105 if palm_mute else max(dur * 0.85, 0.32)))
    a_n, r_n = max(1, int(0.005 * SR)), max(1, int(min(0.035, dur * 0.2) * SR))
    env[:a_n] *= np.linspace(0, 1, a_n)
    env[-r_n:] *= np.linspace(1, 0, r_n)
    return (amp * cab / (np.max(np.abs(cab)) + 1e-9)) * env


def synth_bass(midi: float, dur: float, amp: float = 0.45) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    ph = 2.0 * math.pi * midi_to_hz(midi) * t
    sig = lowpass(np.tanh((0.9 * np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.18 * np.sin(3 * ph)) * 1.4), 500.0)
    env = np.exp(-t / max(dur * 0.9, 0.25))
    a_n = max(1, int(0.008 * SR))
    env[:a_n] *= np.linspace(0, 1, a_n)
    return (amp * sig / (np.max(np.abs(sig)) + 1e-9)) * env


def synth_kick(amp: float = 0.68) -> np.ndarray:
    n = int(0.24 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    ph = 2.0 * math.pi * np.cumsum(45.0 + 135.0 * np.exp(-t / 0.024)) / SR
    click = bandpass(np.random.default_rng(17).normal(0, 1, n), 1800, 5000) * np.exp(-t / 0.007)
    sig = np.sin(ph) * np.exp(-t / 0.095) + 0.22 * click
    return amp * np.tanh(sig * 1.48) / (np.max(np.abs(sig)) + 1e-9)


def synth_snare(amp: float = 0.46) -> np.ndarray:
    n = int(0.25 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    noise = bandpass(np.random.default_rng(31).normal(0, 1, n), 900, 7200) * np.exp(-t / 0.084)
    body = np.sin(2.0 * math.pi * (185.0 + 62.0 * np.exp(-t / 0.015)) * t) * np.exp(-t / 0.055)
    return amp * np.tanh((0.64 * noise + 0.54 * body) * 1.4) / (np.max(np.abs(0.64 * noise + 0.54 * body)) + 1e-9)


def synth_hat(amp: float = 0.14, open_hat: bool = False) -> np.ndarray:
    dur = 0.22 if open_hat else 0.055
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    sig = highpass(np.random.default_rng(53 if open_hat else 49).normal(0, 1, n), 6800.0, 3) * np.exp(-t / (0.09 if open_hat else 0.018))
    return amp * sig / (np.max(np.abs(sig)) + 1e-9)


def synth_crash(amp: float = 0.24) -> np.ndarray:
    n = int(2.3 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    sig = bandpass(np.random.default_rng(71).normal(0, 1, n), 3400, 12500, 2) * np.exp(-t / 0.75)
    return amp * sig / (np.max(np.abs(sig)) + 1e-9)


def cathedral_reverb(sig_l: np.ndarray, sig_r: np.ndarray, wet: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
    delays_l = [0.0297, 0.0433, 0.0677, 0.0983, 0.151, 0.217]
    delays_r = [0.0319, 0.0467, 0.0727, 0.1039, 0.159, 0.229]
    gains = [0.43, 0.35, 0.28, 0.21, 0.15, 0.10]
    wl, wr = np.zeros_like(sig_l), np.zeros_like(sig_r)
    for dl, dr, g in zip(delays_l, delays_r, gains):
        sl, sr = int(dl * SR), int(dr * SR)
        wl[sl:] += g * sig_l[:-sl] + 0.35 * g * sig_r[:-sl]
        wr[sr:] += g * sig_r[:-sr] + 0.35 * g * sig_l[:-sr]
    return (1.0 - wet) * sig_l + wet * lowpass(wl, 4200, 2), (1.0 - wet) * sig_r + wet * lowpass(wr, 4200, 2)


def compose() -> None:
    L = np.zeros(N_SAMPLES, dtype=np.float64)
    R = np.zeros(N_SAMPLES, dtype=np.float64)
    kick, snare = synth_kick(), synth_snare()
    hat_c, hat_o, crash = synth_hat(0.14, False), synth_hat(0.17, True), synth_crash()

    # =========================================================================
    # LEFT BANK (0:00 - 0:30): CONTINUITY, GLOBAL INTENT & RENORMALIZATION
    # =========================================================================
    # 0:00 - 0:12 · GIANT 1: EULER & RIEMANN (Pure D-sus2 / D-minor harmonic overtone choir)
    add_stereo(L, R, synth_choir([50, 57, 62, 64, 69], 6.4, amp=0.35, bright=0.90), 0.0, pan=-0.25)
    add_stereo(L, R, synth_choir([50, 53, 57, 62, 69], 6.4, amp=0.37, bright=1.00), 5.8, pan=-0.15)
    # Crystalline Euler overtone chime notes (D5 -> A5 -> D6)
    for st, m in [(2.0, 74), (4.5, 81), (7.5, 77), (9.8, 81)]:
        add_stereo(L, R, synth_bowed(m, 2.8, amp=0.36, violin=True, vib_cents=14.0, grit=0.12), st, pan=-0.35)

    # 0:12 - 0:22 · GIANT 2: MOLTKE (Noble 4-Note Global Intent Call on French Horn + Cello!)
    add_stereo(L, R, synth_choir([50, 57, 62, 65], 5.4, amp=0.28, bright=0.95), 12.0, pan=-0.20)
    add_stereo(L, R, synth_choir([46, 53, 58, 62], 5.2, amp=0.28, bright=0.95), 17.0, pan=-0.20)
    # Iconic 4-note Moltke Intent motif (D4 -> A4 -> G4 -> F4 -> E4 -> D4)
    moltke = [(12.2, 62, 2.2), (14.4, 69, 2.4), (16.8, 67, 1.5), (18.3, 65, 1.5), (19.8, 64, 1.1), (20.9, 62, 1.4)]
    for st, m, d in moltke:
        add_stereo(L, R, synth_noble_horn(m, d, amp=0.58), st, pan=-0.32)
        add_stereo(L, R, synth_bowed(m - 12, d, amp=0.48, violin=False), st, pan=-0.18)

    # 0:22 - 0:30 · GIANT 3: WILSON & EIGEN (Fractal Octave Coarse-Graining Cascade!)
    add_stereo(L, R, synth_choir([48, 55, 60, 64, 72], 4.5, amp=0.30, bright=1.05), 22.0, pan=-0.15)
    add_stereo(L, R, synth_choir([45, 52, 57, 61, 69], 4.2, amp=0.32, bright=1.10), 26.2, pan=-0.10)
    # Self-similar 3-scale string cascade (1x, 2x, 4x octave zoom!)
    rg_scale = [62, 64, 65, 69, 74, 76, 77, 81]
    for i_rg, m in enumerate(rg_scale):
        add_stereo(L, R, synth_bowed(m, 0.95, amp=0.54, violin=(i_rg >= 4)), 22.2 + i_rg * 0.92, pan=-0.30 + 0.04 * i_rg)

    # =========================================================================
    # RIGHT BANK (0:30 - 0:58): BITS, GRAPHLAN, OBLIQUE INTERVENTION & BRAESS
    # =========================================================================
    # 0:30 - 0:40 · GIANT 4: SHANNON & RISSANEN (Crisp Minimal-Bit 6581 SID MDL Clock!)
    mdl_pitches = [62, 69, 74, 69, 65, 69, 74, 77]
    step = 0.25
    t = 30.0
    k = 0
    while t < 39.9:
        # Progressively compress redundancy away in bars 3-4!
        if t < 35.0 or (k % 2 == 0):
            add_stereo(L, R, synth_sid(mdl_pitches[k % 8], 0.22, amp=0.26, cutoff=2400 + 200 * (t - 30.0), pluck=True), t, pan=0.35)
        if k % 4 == 0:
            add_stereo(L, R, synth_bass(38 if (k // 8) % 2 == 0 else 41, 0.85, amp=0.34), t, pan=0.15)
        t += step
        k += 1

    # 0:40 - 0:50 · GIANT 5: TURING, McCARTHY & RAMANUJAN (Discrete GraphLan + Exotic Leaps!)
    # Ramanujan-flavored D-harmonic-minor / Phrygian leaps (D -> Eb -> F# -> G -> A -> Bb -> C# -> D!)
    ram = [62, 63, 66, 67, 69, 70, 73, 74, 73, 70, 69, 66, 67, 69, 74, 81]
    for i_r, m in enumerate(ram):
        st = 40.0 + i_r * 0.60
        add_stereo(L, R, synth_bowed(m, 0.58, amp=0.62, violin=True, vib_cents=16.0), st, pan=0.30)
        add_stereo(L, R, synth_sid(m + 12, 0.25, amp=0.19, cutoff=4200.0, pluck=True), st, pan=0.45)
        add_stereo(L, R, synth_sid(m, 0.25, amp=0.16, cutoff=3200.0, pluck=True), st + 0.30, pan=0.20)
        if i_r % 2 == 0:
            add_stereo(L, R, synth_bass(38 if i_r < 8 else 45, 1.1, amp=0.38), st, pan=0.0)
            add_stereo(L, R, kick, st, pan=0.0)

    # 0:50 - 0:58 · GIANT 6: PEARL & BRAESS (+ ASTRA)
    # 0:50-0:54: Congested collinear chord -> 0:54: Orthogonal Oblique Probe cuts clutter -> 2 clean voices!
    add_stereo(L, R, synth_choir([50, 52, 53, 55, 57, 58], 3.8, amp=0.30, bright=0.85), 50.0, pan=0.15)  # Confounded cluster
    add_stereo(L, R, synth_noble_horn(68, 1.6, amp=0.55), 52.0, pan=-0.35)  # Oblique G# probe!
    # 0:54 - 0:58: Braess pruning strips cluster -> pure crisp A7 dominant resolving into THE WORMHOLE!
    add_stereo(L, R, crash, 54.0, pan=0.0)
    add_stereo(L, R, synth_bowed(69, 3.8, amp=0.76, violin=False, slide_from=68), 54.0, pan=-0.10)
    add_stereo(L, R, synth_sid(81, 0.5, amp=0.24, cutoff=4600, pluck=True), 54.0, pan=0.35)
    add_stereo(L, R, synth_sid(79, 0.5, amp=0.24, cutoff=4600, pluck=True), 55.0, pan=-0.35)
    add_stereo(L, R, synth_sid(76, 0.5, amp=0.24, cutoff=4600, pluck=True), 56.0, pan=0.35)
    add_stereo(L, R, synth_sid(73, 1.8, amp=0.26, cutoff=5000, pluck=False), 57.0, pan=0.0)

    # =========================================================================
    # THE WORMHOLE TRAVERSAL (0:58 - 1:10): ALL 6 GIANTS PLUNGE INTO THE SEAM!
    # Driving Drop-D Metal + Double-Kick + Left-to-Right Stereo Sweeping Arpeggios!
    # =========================================================================
    add_stereo(L, R, crash, 58.0, pan=-0.4)
    add_stereo(L, R, crash, 58.0, pan=0.4)
    wh_bars = [
        (58.0, 38, [50, 53, 57, 62]),  # Dm
        (60.0, 34, [46, 50, 53, 62]),  # Bb
        (62.0, 36, [48, 52, 55, 64]),  # C
        (64.0, 38, [50, 53, 57, 69]),  # Dm
        (66.0, 34, [46, 50, 53, 65]),  # Bb
        (68.0, 33, [45, 49, 52, 69]),  # A7 -> EXPLODES INTO RADIANT D MAJOR!
    ]
    for b_i, (st, root, pad_m) in enumerate(wh_bars):
        add_stereo(L, R, synth_choir(pad_m, 2.3, amp=0.30, bright=1.15), st, pan=0.0)
        for off in [0.0, 0.25, 0.50, 1.00, 1.50]:
            pm = off in (0.0, 0.25, 1.00)
            add_stereo(L, R, synth_metal(root, 0.22 if pm else 0.48, palm_mute=pm, amp=0.42), st + off, pan=-0.68)
            add_stereo(L, R, synth_metal(root, 0.22 if pm else 0.48, palm_mute=pm, amp=0.42), st + off + 0.006, pan=0.68)
        add_stereo(L, R, synth_bass(root, 1.95, amp=0.46), st, pan=0.0)
        for bt_i in range(4):
            bt = st + bt_i * 0.50
            add_stereo(L, R, kick, bt, pan=0.0)
            add_stereo(L, R, kick, bt + 0.25, pan=0.0)
            if bt_i in (1, 3):
                add_stereo(L, R, snare, bt, pan=0.04)
            add_stereo(L, R, hat_o if bt_i == 3 else hat_c, bt, pan=-0.25)
        # Sweeping stereo Wormhole SID spiral (panning Left -> Right -> Left!)
        arp = [pad_m[0] + 12, pad_m[1] + 12, pad_m[2] + 12, pad_m[3] + 12]
        for s_i in range(8):
            pan_sw = 0.72 * math.sin(2.0 * math.pi * (s_i / 8.0))
            add_stereo(L, R, synth_sid(arp[s_i % 4], 0.23, amp=0.21, cutoff=3600 + 250 * b_i), st + s_i * 0.25, pan=pan_sw)
        # Rising Heroic Cello cutting through the wormhole
        add_stereo(L, R, synth_bowed(pad_m[3], 1.85, amp=0.80, violin=False, slide_from=pad_m[2]), st, pan=-0.08)

    # Snare roll lift at 69.25 -> 70.0 into Radiant D MAJOR!
    for k_r in range(6):
        add_stereo(L, R, synth_snare(0.22 + 0.04 * k_r), 69.25 + k_r * 0.125, pan=0.0)

    # =========================================================================
    # THE UNIFIED BEAUTIFUL THING (1:10 - 1:28): ALL GIANTS IN RADIANT D MAJOR!
    # Euler Choir + Moltke Horn/Cello Theme + Wilson Octaves + Rissanen SID +
    # Ramanujan Violin Counter-Line + Symphonic Drop-D Metal!
    # Progression: D -> A -> Bm -> G -> D -> A -> G -> D!
    # =========================================================================
    add_stereo(L, R, crash, 70.0, pan=-0.38)
    add_stereo(L, R, crash, 70.0, pan=0.38)
    uni_bars = [
        (70.0, 38, [50, 54, 57, 62, 69]),  # D MAJOR!
        (72.0, 33, [45, 49, 52, 57, 69]),  # A
        (74.0, 35, [47, 50, 54, 59, 66]),  # Bm
        (76.0, 43, [55, 59, 62, 67, 74]),  # G
        (78.0, 38, [50, 54, 57, 62, 74]),  # D MAJOR (Helix +1!)
        (80.0, 33, [45, 49, 52, 61, 73]),  # A
        (82.0, 43, [55, 59, 62, 69, 74]),  # G
        (84.0, 38, [50, 54, 57, 62, 74]),  # D MAJOR Peak!
        (86.0, 38, [50, 54, 57, 66, 74]),  # D MAJOR Hold into Golden Crack!
    ]
    for b_i, (st, root, pad_m) in enumerate(uni_bars):
        add_stereo(L, R, synth_choir(pad_m, 2.45, amp=0.35, bright=1.25), st, pan=0.0)
        if b_i < 8:
            for off in [0.0, 0.50, 1.00, 1.50]:
                add_stereo(L, R, synth_metal(root, 0.48, palm_mute=False, amp=0.43), st + off, pan=-0.70)
                add_stereo(L, R, synth_metal(root, 0.48, palm_mute=False, amp=0.43), st + off + 0.006, pan=0.70)
            for bt_i in range(4):
                bt = st + bt_i * 0.50
                add_stereo(L, R, kick, bt, pan=0.0)
                add_stereo(L, R, kick, bt + 0.25, pan=0.0)
                if bt_i in (1, 3):
                    add_stereo(L, R, snare, bt, pan=0.03)
                add_stereo(L, R, hat_o if bt_i in (0, 2) else hat_c, bt, pan=-0.25)
        add_stereo(L, R, synth_bass(root, 2.0, amp=0.48), st, pan=0.0)
        if b_i in (0, 4, 7):
            add_stereo(L, R, crash, st, pan=0.25 if b_i % 2 else -0.25)
        # Rissanen/Turing crisp SID arpeggio braiding through the unified chord!
        arp = [pad_m[1] + 12, pad_m[2] + 12, pad_m[3] + 12, pad_m[4] + 12]
        for s_i in range(8):
            add_stereo(L, R, synth_sid(arp[s_i % 4], 0.24, amp=0.20, cutoff=5200.0, pluck=True), st + s_i * 0.25, pan=0.40 if s_i % 2 else -0.40)

    # Moltke's Noble Theme Transformed into Radiant D MAJOR on Solo Cello + Horn + Violin!
    grand_theme = [
        (70.0, 74, 1.45, 69), (71.45, 73, 0.55, None),  # D5 -> C#5
        (72.0, 69, 1.45, None), (73.45, 71, 0.55, None),# A4 -> B4
        (74.0, 74, 1.45, 71), (75.45, 73, 0.55, None),  # D5 -> C#5
        (76.0, 71, 1.95, None),                          # B4
        (78.0, 74, 1.00, 71), (79.0, 76, 1.00, None),   # D5 -> E5
        (80.0, 78, 1.45, 76), (81.45, 76, 0.55, None),  # F#5! (Radiant D-Major 3rd!)
        (82.0, 74, 1.45, None), (83.45, 76, 0.55, None),# D5 -> E5
        (84.0, 78, 2.00, 76),                            # F#5
        (86.0, 81, 2.40, 78),                            # A5 triumphant peak!
    ]
    for st, m, d, sl in grand_theme:
        add_stereo(L, R, synth_bowed(m - 12, d, amp=0.88, violin=False, vib_cents=23.0, slide_from=(sl - 12 if sl else None)), st, pan=-0.12)
        add_stereo(L, R, synth_bowed(m, d, amp=0.58, violin=True, vib_cents=21.0, slide_from=sl), st, pan=0.22)
        if st in (70.0, 78.0, 84.0, 86.0):
            add_stereo(L, R, synth_noble_horn(m - 12, d, amp=0.45), st, pan=-0.28)

    # =========================================================================
    # THE GOLDEN CRACK — KINTSUGI EPILOGUE (1:28 - 1:42): NOT STERILE PERFECTION!
    # Glowing D-add9 Cathedral Choir -> Deliberate aching human Cello Kintsugi Crack
    # (`G#4 -> A4` radiant blue-note seam with extra bow rosin!) + final `$87 SAX` SID sparkle!
    # =========================================================================
    add_stereo(L, R, synth_choir([50, 54, 57, 62, 64, 69], 12.8, amp=0.38, bright=1.05), 88.2, pan=0.0)
    add_stereo(L, R, synth_bass(38, 11.5, amp=0.28), 88.2, pan=0.0)
    # Solo Cello plays the deliberate Kintsugi Golden Seam (`F#4 -> G#4 [THE CRACK!] -> A4 -> D5`)!
    add_stereo(L, R, synth_bowed(66, 2.4, amp=0.72, violin=False, grit=0.22, slide_from=64), 88.5, pan=-0.06)   # F#4
    add_stereo(L, R, synth_bowed(68, 2.6, amp=0.82, violin=False, grit=0.36, vib_cents=26.0, slide_from=66), 90.9, pan=0.0)  # G#4 — THE GOLDEN KINTSUGI CRACK!
    add_stereo(L, R, synth_bowed(69, 3.0, amp=0.78, violin=False, grit=0.24, slide_from=68), 93.5, pan=-0.04)  # A4 — healed in liquid gold!
    add_stereo(L, R, synth_bowed(74, 4.8, amp=0.70, violin=False, grit=0.16, slide_from=69), 96.2, pan=0.0)    # D5 — luminous resolution!

    # Final JTSOFT-1984 `$87 SAX` C64 6581 SID Kintsugi Sparkle (A5 -> E6 -> D6 with a tiny G#5 glint!)
    for st, m, p in [(91.4, 80, 0.32), (93.8, 81, -0.32), (95.4, 86, 0.0), (97.0, 90, 0.28)]:
        add_stereo(L, R, synth_sid(m, 3.0, amp=0.17, cutoff=3200.0, pluck=True), st, pan=p)

    # Mastering
    L, R = cathedral_reverb(L, R, wet=0.26)
    fi, fo = int(0.35 * SR), int(3.4 * SR)
    L[:fi] *= np.linspace(0, 1, fi)
    R[:fi] *= np.linspace(0, 1, fi)
    L[-fo:] *= np.cos(0.5 * math.pi * np.linspace(0, 1, fo)) ** 1.5
    R[-fo:] *= np.cos(0.5 * math.pi * np.linspace(0, 1, fo)) ** 1.5

    stereo = np.tanh(np.column_stack([L, R]) * 1.15)
    peak = float(np.max(np.abs(stereo))) + 1e-9
    stereo = stereo * ((10.0 ** (-0.8 / 20.0)) / peak)
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(stereo ** 2))) + 1e-12)
    peak_db = 20.0 * math.log10(float(np.max(np.abs(stereo))) + 1e-12)
    pcm16 = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)

    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(OUT_WAV, SR, pcm16)
    print(f"Mastered '{OUT_WAV.name}' ({DUR:.1f}s stereo 44.1kHz): peak={peak_db:.2f} dBFS, RMS={rms_db:.2f} dBFS")


if __name__ == "__main__":
    compose()
