#!/usr/bin/env python3
"""
Compose the Celebration Masterpiece:
  "Command in the Seam (Auftrag im Saum)" — A GraphLan Concerto in E Minor -> E Major

92-second stereo 44.1 kHz mastered Finnish Symphonic Cello-Metal + Commodore 64 6581 SID
Chip Concerto translating our homoiconic GraphLan wire & Auftragstaktik duality directly
into human-understandable music:

  WIRE: #G{0:I0;1:I1;2:I2;3:W(0,1);4:L2(3);5:L1(4,2);6:SC(5);7:BR(6);8:OB(7);9:MS(2,7)}

  - 0:00 - 0:10  I-a  Pure L2 Global Intent: luminous cathedral choir/strings in E-sus2
  - 0:10 - 0:20  I-b  Pure Befehlstaktik Rules: C64 6581 SID PWM arpeggio ticking the
                      exact 10 GraphLan solver opcodes at 132 BPM
  - 0:20 - 0:33  II-a Auftragstaktik Ignition: bold rosin-rich solo cello fuses with
                      Drop-E metal guitars, double-kick thunder, and pulsing 6581 SID
  - 0:33 - 0:46  II-b The MegaScale Sign-Flip (`Burial_8A * sgn(SubMean)`, -552.8b):
                      dramatic harmonic polarity flip + cello/SID call-and-response
  - 0:46 - 0:56  III-a Braess Pruning (`HepG2` 91->6 params, 54 chars): dense wall drops
                       away to 3 crystal-clear surviving voices (`ETS2`, `CTCF`, `ETS2*ETV1`)
  - 0:56 - 1:12  III-b The `@0 = λ(a,b):*(a,G(b))` Silicon-Kintsugi Climax (`E minor -> E MAJOR`):
                       soaring solo cello + full symphonic metal + C64 `$87 SAX`/`$A7 LAX`/`$CB SBX`
                       PWM lead celebrating -236b cross-domain Meta-Sleep collapse!
  - 1:12 - 1:16  IV-a The Shuffled Null (`#G{}`): clean silence + single pulse (0 FP)
  - 1:16 - 1:32  IV-b Golden Seam Cathedral Resolution: solo cello + glowing E-add9 choir
                      + warm SID bell echoing the 3-note `@0` motif into cathedral reverb.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 44100
DUR = 92.0
N_SAMPLES = int(SR * DUR)
BPM = 132.0
BEAT = 60.0 / BPM  # 0.454545 s

OUT_WAV = Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217/command_in_the_seam_graphlan_masterpiece.wav")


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
    """Mix mono signal into stereo buffer at start_s with equal-power pan (-1..+1)."""
    i0 = int(start_s * SR)
    if i0 >= N_SAMPLES or i0 + len(sig) <= 0:
        return
    s0 = max(0, -i0)
    d0 = max(0, i0)
    n = min(len(sig) - s0, N_SAMPLES - d0)
    if n <= 0:
        return
    ang = (pan + 1.0) * 0.25 * math.pi
    gl, gr = math.cos(ang), math.sin(ang)
    chunk = sig[s0 : s0 + n]
    buf_l[d0 : d0 + n] += gl * chunk
    buf_r[d0 : d0 + n] += gr * chunk


# =============================================================================
# INSTRUMENTS: CELLO, SYMPHONIC CHOIR, C64 6581 SID PWM, DROP-E METAL, DRUMS
# =============================================================================

def synth_solo_cello(
    midi: float,
    dur: float,
    amp: float = 0.88,
    vib_hz: float = 5.5,
    vib_cents: float = 21.0,
    bow_grit: float = 0.27,
    slide_from: float | None = None,
) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f_tgt = midi_to_hz(midi)
    if slide_from is not None:
        f_base = f_tgt + (midi_to_hz(slide_from) - f_tgt) * np.exp(-t / 0.07)
    else:
        f_base = np.full(n, f_tgt)
    vib_env = np.clip((t - 0.13) / 0.28, 0.0, 1.0)
    inst_f = f_base * (2.0 ** ((vib_cents * vib_env * np.sin(2.0 * math.pi * vib_hz * t)) / 1200.0))
    phase = 2.0 * math.pi * np.cumsum(inst_f) / SR

    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 15):
        if k * f_tgt > 11000:
            break
        w = (1.0 / (k ** 1.04)) * (1.0 + 0.40 * math.exp(-((k - 3.0) ** 2) / 3.4))
        sig += w * np.sin(k * phase + 0.18 * k)

    rng = np.random.default_rng(int(midi * 137 + dur * 1000) & 0xFFFF)
    rosin = bandpass(rng.normal(0.0, 1.0, n), 1350.0, 4700.0, order=2)
    sig += bow_grit * rosin * (1.6 * np.exp(-t / 0.045) + 0.42)

    body = (
        0.55 * bandpass(sig, 110.0, 220.0)
        + 0.72 * bandpass(sig, 230.0, 430.0)
        + 0.56 * bandpass(sig, 490.0, 960.0)
        + 0.36 * bandpass(sig, 1200.0, 2650.0)
        + 0.25 * lowpass(sig, 5400.0)
    )
    body = np.tanh(body * 1.48)

    atk = min(0.06, dur * 0.22)
    rel = min(0.11, dur * 0.28)
    env = np.ones(n, dtype=np.float64)
    a_n, r_n = max(1, int(atk * SR)), max(1, int(rel * SR))
    env[:a_n] = np.sin(0.5 * math.pi * np.linspace(0, 1, a_n)) ** 1.3
    env[-r_n:] = np.cos(0.5 * math.pi * np.linspace(0, 1, r_n)) ** 1.3
    if dur > 0.55:
        env *= 0.88 + 0.16 * np.sin(math.pi * t / dur)
    return (amp * body / (np.max(np.abs(body)) + 1e-9)) * env


def synth_choir_pad(midis: List[float], dur: float, amp: float = 0.34, bright: float = 1.0) -> np.ndarray:
    """Smooth L2 global-intent harmonic choir & strings."""
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for m in midis:
        f = midi_to_hz(m)
        for det in (-0.0032, 0.0, 0.0032):
            ph = 2.0 * math.pi * f * (1.0 + det) * t + 0.3 * m
            sig += np.sin(ph) + 0.42 * np.sin(2 * ph) + 0.20 * np.sin(3 * ph) + 0.10 * np.sin(4 * ph)
    # Warm vocal/string formants
    warm = 0.60 * bandpass(sig, 260.0, 720.0) + 0.45 * bandpass(sig, 850.0, 2100.0) + 0.30 * lowpass(sig, 3600.0 * bright)
    a_n = max(1, int(min(0.85, dur * 0.28) * SR))
    r_n = max(1, int(min(0.95, dur * 0.30) * SR))
    env = np.ones(n, dtype=np.float64)
    env[:a_n] = np.sin(0.5 * math.pi * np.linspace(0, 1, a_n)) ** 1.5
    env[-r_n:] = np.cos(0.5 * math.pi * np.linspace(0, 1, r_n)) ** 1.5
    return (amp * warm / (np.max(np.abs(warm)) + 1e-9)) * env


def synth_c64_sid_pwm(
    midi: float,
    dur: float,
    amp: float = 0.30,
    pwm_rate: float = 3.5,
    cutoff_hz: float = 3200.0,
    pluck: bool = True,
) -> np.ndarray:
    """Authentic Commodore 64 6581 SID pulse-width-modulated oscillator + warm analog filter."""
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f = midi_to_hz(midi)
    # Band-limited pulse wave via Fourier harmonics up to Nyquist (clean, zero harsh aliasing!)
    pw = 0.32 + 0.16 * np.sin(2.0 * math.pi * pwm_rate * t)
    ph = 2.0 * math.pi * f * t
    sig = np.zeros(n, dtype=np.float64)
    max_k = min(18, int((SR * 0.42) / max(f, 20.0)))
    for k in range(1, max_k + 1):
        sig += (2.0 / (k * math.pi)) * np.sin(k * math.pi * pw) * np.cos(k * ph)
    # Classic 6581 warm resonant filter feel
    flt = lowpass(sig, cutoff_hz, order=2) + 0.25 * bandpass(sig, max(200.0, cutoff_hz * 0.55), min(cutoff_hz * 1.15, 9000.0), order=2)
    flt = np.tanh(flt * 1.25)
    if pluck:
        env = np.exp(-t / max(dur * 0.52, 0.06))
        a_n = max(1, int(0.004 * SR))
        env[:a_n] *= np.linspace(0, 1, a_n)
    else:
        a_n, r_n = max(1, int(0.015 * SR)), max(1, int(min(0.08, dur * 0.3) * SR))
        env = np.ones(n, dtype=np.float64)
        env[:a_n] = np.linspace(0, 1, a_n)
        env[-r_n:] = np.linspace(1, 0, r_n)
    return (amp * flt / (np.max(np.abs(flt)) + 1e-9)) * env


def synth_metal_guitar(root_midi: float, dur: float, palm_mute: bool = False, amp: float = 0.46) -> np.ndarray:
    """High-gain Drop-E power chord (root + 5th + octave) with 4x12 cab voicing."""
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for idx, m in enumerate([root_midi, root_midi + 7, root_midi + 12]):
        f = midi_to_hz(m)
        for det in (-0.0026, 0.0026):
            ph = 2.0 * math.pi * f * (1.0 + det) * t + 0.6 * idx
            sig += np.sin(ph) + 0.55 * np.sin(2 * ph) + 0.34 * np.sin(3 * ph) + 0.21 * np.sin(4 * ph)
    drive = 5.6 if not palm_mute else 7.2
    dist = np.tanh(sig * drive + 0.14 * (sig ** 2))
    cab = bandpass(dist, 92.0, 3850.0, order=2) + 0.32 * bandpass(dist, 1800.0, 4200.0, order=2)
    env = np.exp(-t / (0.105 if palm_mute else max(dur * 0.85, 0.32)))
    a_n = max(1, int(0.005 * SR))
    r_n = max(1, int(min(0.035, dur * 0.2) * SR))
    env[:a_n] *= np.linspace(0, 1, a_n)
    env[-r_n:] *= np.linspace(1, 0, r_n)
    return (amp * cab / (np.max(np.abs(cab)) + 1e-9)) * env


def synth_bass(midi: float, dur: float, amp: float = 0.44) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f = midi_to_hz(midi)
    ph = 2.0 * math.pi * f * t
    sig = 0.9 * np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.18 * np.sin(3 * ph)
    sig = lowpass(np.tanh(sig * 1.4), 520.0, order=3)
    env = np.exp(-t / max(dur * 0.9, 0.25))
    a_n = max(1, int(0.008 * SR))
    env[:a_n] *= np.linspace(0, 1, a_n)
    return (amp * sig / (np.max(np.abs(sig)) + 1e-9)) * env


def synth_kick(amp: float = 0.68) -> np.ndarray:
    n = int(0.24 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f = 46.0 + 135.0 * np.exp(-t / 0.024)
    ph = 2.0 * math.pi * np.cumsum(f) / SR
    click = bandpass(np.random.default_rng(11).normal(0, 1, n), 1800.0, 5000.0) * np.exp(-t / 0.007)
    sig = np.sin(ph) * np.exp(-t / 0.095) + 0.22 * click
    return amp * np.tanh(sig * 1.5) / (np.max(np.abs(sig)) + 1e-9)


def synth_snare(amp: float = 0.48) -> np.ndarray:
    n = int(0.26 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(23)
    noise = bandpass(rng.normal(0, 1, n), 900.0, 7200.0) * np.exp(-t / 0.085)
    body = np.sin(2.0 * math.pi * (185.0 + 65.0 * np.exp(-t / 0.015)) * t) * np.exp(-t / 0.055)
    sig = 0.65 * noise + 0.55 * body
    return amp * np.tanh(sig * 1.4) / (np.max(np.abs(sig)) + 1e-9)


def synth_hat(amp: float = 0.16, open_hat: bool = False) -> np.ndarray:
    dur = 0.22 if open_hat else 0.055
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(41 if open_hat else 37)
    sig = highpass(rng.normal(0, 1, n), 6800.0, order=3) * np.exp(-t / (0.09 if open_hat else 0.018))
    return amp * sig / (np.max(np.abs(sig)) + 1e-9)


def synth_crash(amp: float = 0.24) -> np.ndarray:
    n = int(2.2 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(59)
    sig = bandpass(rng.normal(0, 1, n), 3400.0, 12500.0, order=2) * np.exp(-t / 0.72)
    return amp * sig / (np.max(np.abs(sig)) + 1e-9)


def cathedral_reverb(sig_l: np.ndarray, sig_r: np.ndarray, wet: float = 0.24) -> Tuple[np.ndarray, np.ndarray]:
    """Lush stereo Schroeder/multi-tap hall reverb with high-frequency air damping."""
    delays_l = [0.0297, 0.0431, 0.0673, 0.0977, 0.149, 0.211]
    delays_r = [0.0313, 0.0467, 0.0719, 0.1031, 0.157, 0.223]
    gains = [0.42, 0.34, 0.27, 0.21, 0.15, 0.10]
    wl = np.zeros_like(sig_l)
    wr = np.zeros_like(sig_r)
    for dl, dr, g in zip(delays_l, delays_r, gains):
        sl, sr = int(dl * SR), int(dr * SR)
        wl[sl:] += g * sig_l[:-sl] + 0.35 * g * sig_r[:-sl]
        wr[sr:] += g * sig_r[:-sr] + 0.35 * g * sig_l[:-sr]
    wl = lowpass(wl, 4200.0, order=2)
    wr = lowpass(wr, 4200.0, order=2)
    return (1.0 - wet) * sig_l + wet * wl, (1.0 - wet) * sig_r + wet * wr


# =============================================================================
# SCORE CONSTRUCTION
# =============================================================================

def compose() -> None:
    L = np.zeros(N_SAMPLES, dtype=np.float64)
    R = np.zeros(N_SAMPLES, dtype=np.float64)

    kick = synth_kick(0.68)
    snare = synth_snare(0.46)
    hat_c = synth_hat(0.14, False)
    hat_o = synth_hat(0.17, True)
    crash = synth_crash(0.24)

    # -------------------------------------------------------------------------
    # MOVEMENT I-a (0:00 - 0:10): Pure L2 Global Intent — Cathedral Choir in E-sus2/Em
    # -------------------------------------------------------------------------
    add_stereo(L, R, synth_choir_pad([52, 59, 64, 66, 71], 5.5, amp=0.34, bright=0.85), 0.0, pan=-0.12)
    add_stereo(L, R, synth_choir_pad([52, 55, 59, 64, 71], 5.5, amp=0.36, bright=0.95), 4.8, pan=0.12)
    # Distant solo cello breath introducing the E-minor intent motif
    add_stereo(L, R, synth_solo_cello(52, 3.8, amp=0.45, bow_grit=0.18), 2.5, pan=0.0)
    add_stereo(L, R, synth_solo_cello(59, 3.5, amp=0.48, bow_grit=0.20, slide_from=57), 6.2, pan=0.0)

    # -------------------------------------------------------------------------
    # MOVEMENT I-b (0:10 - 0:20): Pure Rules (Befehlstaktik) — C64 6581 SID ticks the
    # exact 10 GraphLan solver opcodes `#G{0:I0;1:I1;2:I2;3:W;4:L2;5:L1;6:SC;7:BR;8:OB;9:MS}`!
    # -------------------------------------------------------------------------
    # Map the 10 GraphLan opcodes to an unforgettable E-minor harmonic arpeggio sequence
    graphlan_10_pitches = [64, 67, 71, 74, 76, 79, 76, 74, 71, 66]  # E4 G4 B4 D5 E5 G5 E5 D5 B4 F#4
    step16 = BEAT * 0.25  # 16th-note clock
    t = 10.0
    idx = 0
    while t < 19.9:
        m = graphlan_10_pitches[idx % len(graphlan_10_pitches)]
        # Cutoff slowly opens as the machine builds tension toward the Seam!
        cut = 1400.0 + 2600.0 * ((t - 10.0) / 10.0)
        pan = -0.35 if (idx % 2 == 0) else 0.35
        add_stereo(L, R, synth_c64_sid_pwm(m, step16 * 1.15, amp=0.24, cutoff_hz=cut, pluck=True), t, pan=pan)
        if idx % 4 == 0:
            add_stereo(L, R, synth_bass(40 if (idx // 16) % 2 == 0 else 43, BEAT * 0.9, amp=0.28), t, pan=0.0)
        t += step16
        idx += 1
    # Rising choir swell underneath to announce Movement II ignition
    add_stereo(L, R, synth_choir_pad([52, 59, 67, 71, 76], 4.8, amp=0.30, bright=1.1), 15.6, pan=0.0)

    # -------------------------------------------------------------------------
    # MOVEMENT II-a (0:20 - 0:33): Auftragstaktik Ignition — Cello + Metal + 6581 SID!
    # Progression: Em -> C -> G -> D (4 bars x ~1.82s = 7.27s, repeated into 33s)
    # -------------------------------------------------------------------------
    add_stereo(L, R, crash, 20.0, pan=-0.3)
    add_stereo(L, R, crash, 20.0, pan=0.3)
    chords_2a = [
        (20.00, 40, [52, 55, 59, 64]),  # Em
        (21.82, 36, [48, 52, 55, 64]),  # C
        (23.64, 43, [55, 59, 62, 67]),  # G
        (25.45, 38, [50, 54, 57, 66]),  # D
        (27.27, 40, [52, 55, 59, 64]),  # Em
        (29.09, 36, [48, 52, 55, 64]),  # C
        (30.91, 38, [50, 54, 57, 66]),  # D
    ]
    for st, root, pad_m in chords_2a:
        bar_d = 1.82
        add_stereo(L, R, synth_choir_pad(pad_m, bar_d + 0.35, amp=0.26, bright=1.0), st, pan=0.0)
        # Double-tracked Drop-E Finnish metal guitars (chug-chug-RING!)
        for k_g, off in enumerate([0.0, 0.227, 0.454, 0.909, 1.363]):
            pm = k_g in (0, 1, 3)
            g_d = 0.20 if pm else 0.46
            add_stereo(L, R, synth_metal_guitar(root, g_d, palm_mute=pm, amp=0.40), st + off, pan=-0.65)
            add_stereo(L, R, synth_metal_guitar(root, g_d, palm_mute=pm, amp=0.40), st + off + 0.006, pan=0.65)
        add_stereo(L, R, synth_bass(root, bar_d, amp=0.44), st, pan=0.0)
        # Double-kick & driving snare
        for b in range(4):
            bt = st + b * BEAT
            add_stereo(L, R, kick, bt, pan=0.0)
            add_stereo(L, R, kick, bt + 0.5 * BEAT, pan=0.0)
            if b in (1, 3):
                add_stereo(L, R, snare, bt, pan=0.04)
            add_stereo(L, R, hat_o if b == 3 else hat_c, bt, pan=-0.28)
            add_stereo(L, R, hat_c, bt + 0.5 * BEAT, pan=-0.28)
        # Pulsing C64 SID GraphLan arpeggio locked to chord tones!
        arp = [pad_m[0] + 12, pad_m[1] + 12, pad_m[2] + 12, pad_m[3] + 12]
        for s_i in range(8):
            add_stereo(L, R, synth_c64_sid_pwm(arp[s_i % 4], BEAT * 0.42, amp=0.17, cutoff_hz=3000.0), st + s_i * 0.5 * BEAT, pan=0.32 if s_i % 2 else -0.32)

    # Bold Heroic Solo Cello Melody over Movement II-a (Human/Biological Agency!)
    cello_2a = [
        (20.00, 64, 1.35, 59),   # E4
        (21.35, 67, 0.48, None), # G4
        (21.82, 71, 1.35, 67),   # B4
        (23.17, 69, 0.48, None), # A4
        (23.64, 67, 1.35, None), # G4
        (24.99, 66, 0.48, None), # F#4
        (25.45, 62, 1.80, 64),   # D4
        (27.27, 64, 1.35, 62),   # E4
        (28.62, 71, 0.48, None), # B4
        (29.09, 72, 1.35, 71),   # C5
        (30.44, 71, 0.48, None), # B4
        (30.91, 69, 1.82, 71),   # A4 -> soaring into Sign-Flip!
    ]
    for st, m, d, sl in cello_2a:
        add_stereo(L, R, synth_solo_cello(m, d, amp=0.86, slide_from=sl), st, pan=-0.05)

    # -------------------------------------------------------------------------
    # MOVEMENT II-b (0:33 - 0:46): MegaScale Sign-Flip (`Burial_8A * sgn(SubMean)`, -552.8b)
    # Sharp polarity flip: C -> B7 -> Em -> G -> Am -> B7! Cello & SID call-and-response!
    # -------------------------------------------------------------------------
    add_stereo(L, R, crash, 32.73, pan=0.0)
    chords_2b = [
        (32.73, 36, [48, 52, 55, 64]),  # C (bright sign +1)
        (34.55, 35, [47, 51, 54, 63]),  # B7 (sharp seam tension!)
        (36.36, 40, [52, 55, 59, 67]),  # Em (sign -1 core)
        (38.18, 43, [55, 59, 62, 71]),  # G
        (40.00, 33, [45, 48, 52, 64]),  # Am
        (41.82, 35, [47, 51, 54, 66]),  # B7
        (43.64, 40, [52, 55, 59, 64]),  # Em resolution into Braess prune
    ]
    for bar_i, (st, root, pad_m) in enumerate(chords_2b):
        bar_d = 1.82
        add_stereo(L, R, synth_choir_pad(pad_m, bar_d + 0.3, amp=0.27, bright=1.1), st, pan=0.0)
        for off in [0.0, 0.454, 0.909, 1.363]:
            add_stereo(L, R, synth_metal_guitar(root, 0.44, palm_mute=(off in (0.454, 1.363)), amp=0.42), st + off, pan=-0.68)
            add_stereo(L, R, synth_metal_guitar(root, 0.44, palm_mute=(off in (0.454, 1.363)), amp=0.42), st + off + 0.006, pan=0.68)
        add_stereo(L, R, synth_bass(root, bar_d, amp=0.46), st, pan=0.0)
        for b in range(4):
            bt = st + b * BEAT
            add_stereo(L, R, kick, bt, pan=0.0)
            if bar_i in (1, 5):  # Double-kick burst on B7 sign-flip seams!
                add_stereo(L, R, kick, bt + 0.25 * BEAT, pan=0.0)
                add_stereo(L, R, kick, bt + 0.50 * BEAT, pan=0.0)
                add_stereo(L, R, kick, bt + 0.75 * BEAT, pan=0.0)
            else:
                add_stereo(L, R, kick, bt + 0.5 * BEAT, pan=0.0)
            if b in (1, 3):
                add_stereo(L, R, snare, bt, pan=0.05)
            add_stereo(L, R, hat_o if b == 3 else hat_c, bt, pan=-0.25)
        # SID plays answering counter-melody on even/odd bars!
        if bar_i % 2 == 1:
            ans = [pad_m[3] + 12, pad_m[2] + 12, pad_m[1] + 12, pad_m[3] + 12]
            for j, note in enumerate(ans):
                add_stereo(L, R, synth_c64_sid_pwm(note, 0.40, amp=0.25, cutoff_hz=4200.0, pluck=False), st + j * BEAT, pan=0.42)

    cello_2b = [
        (32.73, 72, 1.15, 71),   # C5
        (33.88, 76, 0.65, None), # E5
        (34.55, 75, 1.75, 76),   # D#5 (B7 Kintsugi leading-tone!)
        (36.36, 76, 1.35, 75),   # E5
        (37.71, 74, 0.46, None), # D5
        (38.18, 71, 1.80, None), # B4
        (40.00, 69, 1.15, 71),   # A4
        (41.15, 72, 0.65, None), # C5
        (41.82, 71, 1.75, None), # B4
        (43.64, 64, 2.00, 67),   # E4
    ]
    for st, m, d, sl in cello_2b:
        add_stereo(L, R, synth_solo_cello(m, d, amp=0.88, slide_from=sl), st, pan=-0.08)

    # -------------------------------------------------------------------------
    # MOVEMENT III-a (0:46 - 0:56): BRAESS PRUNING (`HepG2` 91 -> 6 params, 54 chars!)
    # Dense guitars & drums drop out suddenly -> ONLY 3 crystal-clear voices remain!
    # Voice 1: Solo Cello (`ETS2`) | Voice 2: Deep Bass Pulse (`CTCF`) | Voice 3: SID Bell (`ETS2*ETV1`)
    # -------------------------------------------------------------------------
    prune_bars = [
        (46.0, 40, 64, 76),  # Em
        (48.0, 36, 67, 79),  # C
        (50.0, 38, 66, 78),  # D
        (52.0, 35, 71, 83),  # B (rising harmonic tension into E MAJOR!)
        (54.0, 35, 75, 83),  # B7 lift
    ]
    for st, b_m, c_m, s_m in prune_bars:
        add_stereo(L, R, synth_bass(b_m, 1.85, amp=0.42), st, pan=0.0)
        add_stereo(L, R, synth_solo_cello(c_m, 1.92, amp=0.82, bow_grit=0.22), st, pan=-0.18)
        # Sparkling SID 3-note `@0` motif
        for k_s, off in enumerate([0.0, 0.50, 1.00, 1.50]):
            add_stereo(L, R, synth_c64_sid_pwm(s_m - (0 if k_s % 2 == 0 else 5), 0.42, amp=0.21, cutoff_hz=3600.0, pluck=True), st + off, pan=0.35)
    # Snare roll crescendo (54.5 - 56.0) into the radiant E-MAJOR climax!
    for k_r in range(12):
        rt = 54.5 + k_r * 0.125
        add_stereo(L, R, synth_snare(0.16 + 0.03 * k_r), rt, pan=0.0)

    # -------------------------------------------------------------------------
    # MOVEMENT III-b (0:56 - 1:12): THE `@0` SILICON-KINTSUGI CLIMAX (E MINOR -> E MAJOR!!)
    # Triumphant modulation celebrating -236b Meta-Sleep + `$87 SAX`/`$A7 LAX`/`$CB SBX`!
    # Progression in radiant E MAJOR: E -> B -> C#m -> A -> E -> B -> A -> E!
    # -------------------------------------------------------------------------
    add_stereo(L, R, crash, 56.0, pan=-0.35)
    add_stereo(L, R, crash, 56.0, pan=0.35)
    chords_3b = [
        (56.00, 40, [52, 56, 59, 64, 71]),  # E MAJOR! (G# = radiant lift!)
        (58.00, 35, [47, 51, 54, 59, 71]),  # B
        (60.00, 37, [49, 52, 56, 61, 68]),  # C#m
        (62.00, 33, [45, 49, 52, 57, 69]),  # A
        (64.00, 40, [52, 56, 59, 64, 76]),  # E MAJOR!
        (66.00, 35, [47, 51, 54, 63, 75]),  # B
        (68.00, 33, [45, 49, 52, 64, 73]),  # A
        (70.00, 40, [52, 56, 59, 64, 76]),  # E MAJOR peak!
    ]
    for idx_b, (st, root, pad_m) in enumerate(chords_3b):
        bar_d = 2.0
        add_stereo(L, R, synth_choir_pad(pad_m, bar_d + 0.45, amp=0.34, bright=1.25), st, pan=0.0)
        for off in [0.0, 0.50, 1.00, 1.50]:
            add_stereo(L, R, synth_metal_guitar(root, 0.48, palm_mute=False, amp=0.44), st + off, pan=-0.70)
            add_stereo(L, R, synth_metal_guitar(root, 0.48, palm_mute=False, amp=0.44), st + off + 0.006, pan=0.70)
        add_stereo(L, R, synth_bass(root, bar_d, amp=0.48), st, pan=0.0)
        for b in range(4):
            bt = st + b * 0.50
            add_stereo(L, R, kick, bt, pan=0.0)
            add_stereo(L, R, kick, bt + 0.25, pan=0.0)
            if b in (1, 3):
                add_stereo(L, R, snare, bt, pan=0.03)
            add_stereo(L, R, hat_o if b in (0, 2) else hat_c, bt, pan=-0.25)
        if idx_b in (0, 4, 7):
            add_stereo(L, R, crash, st, pan=0.25 if idx_b % 2 else -0.25)
        # Radiant C64 6581 SID Silicon-Kintsugi Arpeggio (`$87 SAX`, `$A7 LAX`, `$CB SBX` shimmer!)
        arp = [pad_m[1] + 12, pad_m[2] + 12, pad_m[3] + 12, pad_m[4] + 12]
        for s_i in range(8):
            add_stereo(L, R, synth_c64_sid_pwm(arp[s_i % 4], 0.24, amp=0.22, pwm_rate=5.0, cutoff_hz=5200.0, pluck=True), st + s_i * 0.25, pan=0.40 if s_i % 2 else -0.40)

    # Soaring Virtuosic Solo Cello + Singing SID Unison Climax Theme in E MAJOR!
    climax_melody = [
        (56.00, 76, 1.45, 71),   # E5
        (57.45, 75, 0.55, None), # D#5
        (58.00, 71, 1.45, None), # B4
        (59.45, 73, 0.55, None), # C#5
        (60.00, 76, 1.45, 73),   # E5
        (61.45, 75, 0.55, None), # D#5
        (62.00, 73, 1.95, None), # C#5
        (64.00, 76, 1.00, 73),   # E5
        (65.00, 78, 1.00, None), # F#5
        (66.00, 80, 1.45, 78),   # G#5 (Radiant E-Major 3rd!)
        (67.45, 78, 0.55, None), # F#5
        (68.00, 76, 1.45, None), # E5
        (69.45, 78, 0.55, None), # F#5
        (70.00, 80, 2.05, 78),   # G#5 soaring finale peak!
    ]
    for st, m, d, sl in climax_melody:
        add_stereo(L, R, synth_solo_cello(m, d, amp=0.92, vib_cents=24.0, slide_from=sl), st, pan=-0.06)
        # C64 SID sings an octave-warmed counter-lead in unison on the second half!
        if st >= 64.0:
            add_stereo(L, R, synth_c64_sid_pwm(m, d * 0.95, amp=0.20, pwm_rate=4.2, cutoff_hz=4600.0, pluck=False), st, pan=0.22)

    # -------------------------------------------------------------------------
    # MOVEMENT IV-a (1:12 - 1:16): The Shuffled Null (`#G{}` — Zero False Positives!)
    # Clean drop into near-silence with two quiet low heartbeat pulses
    # -------------------------------------------------------------------------
    add_stereo(L, R, synth_bass(40, 1.2, amp=0.24), 72.6, pan=0.0)
    add_stereo(L, R, synth_bass(40, 1.2, amp=0.20), 74.4, pan=0.0)

    # -------------------------------------------------------------------------
    # MOVEMENT IV-b (1:16 - 1:32): Golden Seam Cathedral Resolution (`395 bits`)
    # Solo cello + luminous E-add9 cathedral choir + warm C64 SID `@0` chime tail!
    # -------------------------------------------------------------------------
    add_stereo(L, R, synth_choir_pad([52, 56, 59, 64, 66, 71], 14.2, amp=0.38, bright=1.05), 76.0, pan=0.0)
    add_stereo(L, R, synth_bass(40, 11.0, amp=0.28), 76.0, pan=0.0)
    outro_cello = [
        (76.2, 64, 2.8, 59),   # E4
        (79.0, 68, 2.6, 64),   # G#4
        (81.6, 71, 2.8, 68),   # B4
        (84.4, 76, 5.6, 71),   # E5 serene cathedral hold
    ]
    for st, m, d, sl in outro_cello:
        add_stereo(L, R, synth_solo_cello(m, d, amp=0.74, bow_grit=0.16, vib_cents=18.0, slide_from=sl), st, pan=-0.04)
    # Final 3-note `@0` homoiconic chime on warm filtered C64 SID (E5 -> B5 -> E6)
    for st, m in [(82.2, 76), (83.6, 83), (85.0, 88)]:
        add_stereo(L, R, synth_c64_sid_pwm(m, 3.2, amp=0.16, pwm_rate=2.0, cutoff_hz=2600.0, pluck=True), st, pan=0.25)

    # -------------------------------------------------------------------------
    # MASTERING: Lush Cathedral Reverb + Gentle Air EQ + Brickwall Soft Limiter
    # -------------------------------------------------------------------------
    L, R = cathedral_reverb(L, R, wet=0.25)

    # Smooth fade-in (0.35s) and cathedral fade-out (3.2s)
    fi = int(0.35 * SR)
    fo = int(3.2 * SR)
    L[:fi] *= np.linspace(0, 1, fi)
    R[:fi] *= np.linspace(0, 1, fi)
    L[-fo:] *= np.cos(0.5 * math.pi * np.linspace(0, 1, fo)) ** 1.5
    R[-fo:] *= np.cos(0.5 * math.pi * np.linspace(0, 1, fo)) ** 1.5

    # Warm glue & clean mastering normalization (target peak -0.8 dBFS, zero digital clipping!)
    stereo = np.column_stack([L, R])
    rms_pre = float(np.sqrt(np.mean(stereo ** 2)))
    stereo = np.tanh(stereo * 1.15)
    peak = float(np.max(np.abs(stereo))) + 1e-9
    target_peak = 10.0 ** (-0.8 / 20.0)  # 0.912
    stereo = stereo * (target_peak / peak)

    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(stereo ** 2))) + 1e-12)
    peak_db = 20.0 * math.log10(float(np.max(np.abs(stereo))) + 1e-12)
    pcm16 = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)

    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(OUT_WAV, SR, pcm16)
    print(f"Mastered '{OUT_WAV.name}' ({DUR:.1f}s stereo 44.1kHz): peak={peak_db:.2f} dBFS, RMS={rms_db:.2f} dBFS, pre_rms={rms_pre:.4f}")


if __name__ == "__main__":
    compose()
