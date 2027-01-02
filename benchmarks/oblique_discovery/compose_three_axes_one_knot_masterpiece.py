#!/usr/bin/env python3
"""
Compose the Celebration Masterpiece:
  "Three Axes, One Knot (Kolme Ulottuvuutta)" — A Dimensional Concerto in A Minor -> A Major

88-second stereo 44.1 kHz mastered Symphonic Cello-Violin-Metal + C64 6581 SID Concerto
where you can literally HEAR why D=1, D=2, and D=4 fail and why D=3 is the unique
Goldilocks spatial dimension proved in `DimensionThreeUniquenessAndAuftragstaktikTheory.lean`:

  - 0:00 - 0:08  I-a  D = 1 (The Trapped Line): lone cello trapped on 1 monophonic string
  - 0:08 - 0:16  I-b  D = 2 (Kuratowski Collision + Even-D Huygens Wake): two voices clash
                      and leave a blurred, smeared infinite echo wake (even-D channel jam!)
  - 0:16 - 0:34  II   D = 4 (Ehrenfest Orbital Collapse, 4 - D = 0, -1): unstable spiraling
                      polyrhythm sliding downward as knots untie under heavy metal tension
  - 0:34 - 0:54  III-a D = 3 LOCKS IN! (6/8 Finnish Symphonic Cello-Metal Waltz in A Minor):
                      smeared wake vanishes (clean odd-D Huygens light cone!); THREE independent
                      interwoven voices (Solo Cello, Violin Counter-Line, C64 6581 SID Arpeggio)
                      braid into a 3D Borromean Knot in Left-Center-Right stereo!
  - 0:54 - 1:10  III-b The Covering Helix Lift (A Minor -> RADIANT A MAJOR!):
                      each 3-giant loop climbs one octave higher with non-zero holonomy!
  - 1:10 - 1:28  IV   Unique Integer {3} Cathedral Finale: sharp zero-wake Huygens bells
                      over glowing A-add9 strings and a stable -1/r solo cello hold.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 44100
DUR = 88.0
N_SAMPLES = int(SR * DUR)

OUT_WAV = Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217/three_axes_one_knot_d3_masterpiece.wav")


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
    s0 = max(0, -i0)
    d0 = max(0, i0)
    n = min(len(sig) - s0, N_SAMPLES - d0)
    if n <= 0:
        return
    ang = (pan + 1.0) * 0.25 * math.pi
    buf_l[d0 : d0 + n] += math.cos(ang) * sig[s0 : s0 + n]
    buf_r[d0 : d0 + n] += math.sin(ang) * sig[s0 : s0 + n]


def synth_bowed_string(
    midi: float,
    dur: float,
    amp: float = 0.85,
    violin: bool = False,
    vib_hz: float = 5.6,
    vib_cents: float = 20.0,
    slide_from: float | None = None,
    drift_semitones: float = 0.0,
) -> np.ndarray:
    """Expressive Solo Cello or Solo Violin voice with physical body formants."""
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f_tgt = midi_to_hz(midi)
    if slide_from is not None:
        f_base = f_tgt + (midi_to_hz(slide_from) - f_tgt) * np.exp(-t / 0.065)
    else:
        f_base = np.full(n, f_tgt)
    if abs(drift_semitones) > 1e-6:
        f_base = f_base * (2.0 ** ((drift_semitones * (t / max(dur, 0.01))) / 12.0))
    vib_env = np.clip((t - 0.12) / 0.25, 0.0, 1.0)
    inst_f = f_base * (2.0 ** ((vib_cents * vib_env * np.sin(2.0 * math.pi * vib_hz * t)) / 1200.0))
    phase = 2.0 * math.pi * np.cumsum(inst_f) / SR

    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 14):
        if k * f_tgt > 12000:
            break
        w = (1.0 / (k ** (0.95 if violin else 1.05))) * (1.0 + 0.35 * math.exp(-((k - 3.0) ** 2) / 3.5))
        sig += w * np.sin(k * phase + 0.19 * k)

    rng = np.random.default_rng(int(midi * 131 + dur * 1000) & 0xFFFF)
    rosin = bandpass(rng.normal(0, 1, n), 1800.0 if violin else 1300.0, 5600.0 if violin else 4600.0)
    sig += (0.20 if violin else 0.26) * rosin * (1.5 * np.exp(-t / 0.04) + 0.38)

    if violin:
        body = (
            0.55 * bandpass(sig, 260.0, 580.0)
            + 0.72 * bandpass(sig, 600.0, 1400.0)
            + 0.58 * bandpass(sig, 1600.0, 3800.0)
            + 0.28 * lowpass(sig, 6800.0)
        )
    else:
        body = (
            0.58 * bandpass(sig, 110.0, 225.0)
            + 0.74 * bandpass(sig, 235.0, 440.0)
            + 0.56 * bandpass(sig, 490.0, 960.0)
            + 0.34 * bandpass(sig, 1200.0, 2600.0)
            + 0.24 * lowpass(sig, 5200.0)
        )
    body = np.tanh(body * 1.45)

    atk = min(0.055, dur * 0.22)
    rel = min(0.10, dur * 0.28)
    env = np.ones(n, dtype=np.float64)
    a_n, r_n = max(1, int(atk * SR)), max(1, int(rel * SR))
    env[:a_n] = np.sin(0.5 * math.pi * np.linspace(0, 1, a_n)) ** 1.25
    env[-r_n:] = np.cos(0.5 * math.pi * np.linspace(0, 1, r_n)) ** 1.25
    if dur > 0.5:
        env *= 0.88 + 0.16 * np.sin(math.pi * t / dur)
    return (amp * body / (np.max(np.abs(body)) + 1e-9)) * env


def synth_choir(midis: List[float], dur: float, amp: float = 0.34, bright: float = 1.0) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for m in midis:
        f = midi_to_hz(m)
        for det in (-0.0030, 0.0, 0.0030):
            ph = 2.0 * math.pi * f * (1.0 + det) * t + 0.27 * m
            sig += np.sin(ph) + 0.42 * np.sin(2 * ph) + 0.20 * np.sin(3 * ph)
    warm = 0.60 * bandpass(sig, 260.0, 740.0) + 0.46 * bandpass(sig, 850.0, 2200.0) + 0.28 * lowpass(sig, 3800.0 * bright)
    a_n, r_n = max(1, int(min(0.75, dur * 0.28) * SR)), max(1, int(min(0.85, dur * 0.30) * SR))
    env = np.ones(n, dtype=np.float64)
    env[:a_n] = np.sin(0.5 * math.pi * np.linspace(0, 1, a_n)) ** 1.4
    env[-r_n:] = np.cos(0.5 * math.pi * np.linspace(0, 1, r_n)) ** 1.4
    return (amp * warm / (np.max(np.abs(warm)) + 1e-9)) * env


def synth_sid_bell(midi: float, dur: float, amp: float = 0.24, cutoff: float = 3800.0, clean_huygens: bool = True) -> np.ndarray:
    """C64 6581 SID pulse/bell — crisp zero-wake in D=3 vs smeared tail in D=2!"""
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f = midi_to_hz(midi)
    pw = 0.30 + 0.14 * np.sin(2.0 * math.pi * 3.8 * t)
    ph = 2.0 * math.pi * f * t
    sig = np.zeros(n, dtype=np.float64)
    max_k = min(16, int((SR * 0.42) / max(f, 20.0)))
    for k in range(1, max_k + 1):
        sig += (2.0 / (k * math.pi)) * np.sin(k * math.pi * pw) * np.cos(k * ph)
    flt = lowpass(sig, cutoff, order=2)
    if clean_huygens:
        env = np.exp(-t / max(dur * 0.42, 0.055))
    else:
        # Smeared non-Huygens wake (even-dimension echo smear!)
        env = 1.0 / (1.0 + 3.0 * t)
        flt = lowpass(flt, 1600.0, order=2)
    a_n = max(1, int(0.004 * SR))
    env[:a_n] *= np.linspace(0, 1, a_n)
    return (amp * np.tanh(flt * 1.2) / (np.max(np.abs(flt)) + 1e-9)) * env


def synth_metal_guitar(root_midi: float, dur: float, palm_mute: bool = False, amp: float = 0.42) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for idx, m in enumerate([root_midi, root_midi + 7, root_midi + 12]):
        f = midi_to_hz(m)
        for det in (-0.0025, 0.0025):
            ph = 2.0 * math.pi * f * (1.0 + det) * t + 0.5 * idx
            sig += np.sin(ph) + 0.54 * np.sin(2 * ph) + 0.33 * np.sin(3 * ph) + 0.20 * np.sin(4 * ph)
    dist = np.tanh(sig * (7.0 if palm_mute else 5.4) + 0.14 * (sig ** 2))
    cab = bandpass(dist, 92.0, 3800.0, order=2) + 0.30 * bandpass(dist, 1800.0, 4200.0, order=2)
    env = np.exp(-t / (0.10 if palm_mute else max(dur * 0.85, 0.30)))
    a_n, r_n = max(1, int(0.005 * SR)), max(1, int(min(0.03, dur * 0.2) * SR))
    env[:a_n] *= np.linspace(0, 1, a_n)
    env[-r_n:] *= np.linspace(1, 0, r_n)
    return (amp * cab / (np.max(np.abs(cab)) + 1e-9)) * env


def synth_bass(midi: float, dur: float, amp: float = 0.44) -> np.ndarray:
    n = max(1, int(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    ph = 2.0 * math.pi * midi_to_hz(midi) * t
    sig = lowpass(np.tanh((0.9 * np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.18 * np.sin(3 * ph)) * 1.4), 500.0)
    env = np.exp(-t / max(dur * 0.9, 0.25))
    a_n = max(1, int(0.008 * SR))
    env[:a_n] *= np.linspace(0, 1, a_n)
    return (amp * sig / (np.max(np.abs(sig)) + 1e-9)) * env


def synth_kick(amp: float = 0.66) -> np.ndarray:
    n = int(0.24 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    ph = 2.0 * math.pi * np.cumsum(45.0 + 130.0 * np.exp(-t / 0.023)) / SR
    click = bandpass(np.random.default_rng(13).normal(0, 1, n), 1800.0, 5000.0) * np.exp(-t / 0.007)
    sig = np.sin(ph) * np.exp(-t / 0.092) + 0.22 * click
    return amp * np.tanh(sig * 1.45) / (np.max(np.abs(sig)) + 1e-9)


def synth_snare(amp: float = 0.45) -> np.ndarray:
    n = int(0.25 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    noise = bandpass(np.random.default_rng(29).normal(0, 1, n), 900.0, 7200.0) * np.exp(-t / 0.082)
    body = np.sin(2.0 * math.pi * (185.0 + 60.0 * np.exp(-t / 0.015)) * t) * np.exp(-t / 0.055)
    sig = 0.64 * noise + 0.54 * body
    return amp * np.tanh(sig * 1.38) / (np.max(np.abs(sig)) + 1e-9)


def synth_hat(amp: float = 0.14, open_hat: bool = False) -> np.ndarray:
    dur = 0.22 if open_hat else 0.055
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    sig = highpass(np.random.default_rng(47 if open_hat else 43).normal(0, 1, n), 6800.0, order=3) * np.exp(-t / (0.09 if open_hat else 0.018))
    return amp * sig / (np.max(np.abs(sig)) + 1e-9)


def synth_crash(amp: float = 0.23) -> np.ndarray:
    n = int(2.2 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    sig = bandpass(np.random.default_rng(61).normal(0, 1, n), 3400.0, 12500.0, order=2) * np.exp(-t / 0.72)
    return amp * sig / (np.max(np.abs(sig)) + 1e-9)


def cathedral_reverb(sig_l: np.ndarray, sig_r: np.ndarray, wet: float = 0.23) -> Tuple[np.ndarray, np.ndarray]:
    delays_l = [0.0293, 0.0439, 0.0677, 0.0983, 0.149, 0.213]
    delays_r = [0.0317, 0.0463, 0.0721, 0.1037, 0.157, 0.227]
    gains = [0.42, 0.34, 0.27, 0.21, 0.15, 0.10]
    wl, wr = np.zeros_like(sig_l), np.zeros_like(sig_r)
    for dl, dr, g in zip(delays_l, delays_r, gains):
        sl, sr = int(dl * SR), int(dr * SR)
        wl[sl:] += g * sig_l[:-sl] + 0.34 * g * sig_r[:-sl]
        wr[sr:] += g * sig_r[:-sr] + 0.34 * g * sig_l[:-sr]
    return (1.0 - wet) * sig_l + wet * lowpass(wl, 4200.0, 2), (1.0 - wet) * sig_r + wet * lowpass(wr, 4200.0, 2)


def compose() -> None:
    L = np.zeros(N_SAMPLES, dtype=np.float64)
    R = np.zeros(N_SAMPLES, dtype=np.float64)
    kick, snare = synth_kick(), synth_snare()
    hat_c, hat_o, crash = synth_hat(0.14, False), synth_hat(0.17, True), synth_crash()

    # -------------------------------------------------------------------------
    # MOVEMENT I-a (0:00 - 0:08): D = 1 — Trapped on One Monophonic Line (strictly center!)
    # -------------------------------------------------------------------------
    d1_notes = [(0.2, 57, 2.2), (2.5, 57, 1.8), (4.4, 58, 1.4), (5.8, 57, 2.0)]
    for st, m, d in d1_notes:
        add_stereo(L, R, synth_bowed_string(m, d, amp=0.58, violin=False, vib_cents=12.0), st, pan=0.0)

    # -------------------------------------------------------------------------
    # MOVEMENT I-b (0:08 - 0:16): D = 2 — Kuratowski Collision + Even-D Smeared Huygens Wake!
    # Two voices try to cross (A4 <-> E5) and jam on a semitone clash + infinite smeared wake
    # -------------------------------------------------------------------------
    d2_a = [(8.0, 57, 2.0), (10.0, 60, 2.0), (12.0, 64, 2.0), (14.0, 63, 2.0)]
    d2_b = [(8.0, 64, 2.0), (10.0, 61, 2.0), (12.0, 59, 2.0), (14.0, 62, 2.0)]
    for st, m, d in d2_a:
        add_stereo(L, R, synth_bowed_string(m, d, amp=0.52, violin=False), st, pan=-0.35)
    for st, m, d in d2_b:
        add_stereo(L, R, synth_bowed_string(m, d, amp=0.45, violin=True), st, pan=0.35)
    # Smeared even-dimensional non-Huygens pulses lingering muddily!
    for k in range(6):
        add_stereo(L, R, synth_sid_bell(69 + (k % 3) * 2, 2.6, amp=0.20, clean_huygens=False), 8.3 + k * 1.2, pan=-0.2 if k % 2 else 0.2)

    # -------------------------------------------------------------------------
    # MOVEMENT II (0:16 - 0:34): D = 4 — Ehrenfest Orbital Collapse (`4 - D = 0, -1`)!
    # Unstable 4-voice polyrhythm spiraling downward with palm-muted metal dread!
    # -------------------------------------------------------------------------
    add_stereo(L, R, crash, 16.0, pan=0.0)
    t = 16.0
    step4 = 0.45
    bar_idx = 0
    # Chromatic destabilizing roots: A -> G# -> G -> F# -> F -> E (spiraling inward!)
    collapse_roots = [45, 44, 43, 42, 41, 40, 41, 40, 40, 40]
    for r_i, root in enumerate(collapse_roots):
        st = 16.0 + r_i * 1.80
        # 4-beat jagged metal chugs
        for k_g, off in enumerate([0.0, 0.30, 0.60, 0.90, 1.35]):
            add_stereo(L, R, synth_metal_guitar(root, 0.24, palm_mute=(k_g != 4), amp=0.40), st + off, pan=-0.65)
            add_stereo(L, R, synth_metal_guitar(root, 0.24, palm_mute=(k_g != 4), amp=0.40), st + off + 0.006, pan=0.65)
        add_stereo(L, R, synth_bass(root, 1.75, amp=0.44), st, pan=0.0)
        for b in range(4):
            bt = st + b * 0.45
            add_stereo(L, R, kick, bt, pan=0.0)
            if b in (1, 3):
                add_stereo(L, R, snare, bt, pan=0.04)
            add_stereo(L, R, hat_c, bt + 0.225, pan=-0.25)
        # Spiraling Ehrenfest violin/cello orbits drifting downward by -1.5 semitones (unstable!)
        add_stereo(L, R, synth_bowed_string(root + 24, 1.65, amp=0.55, violin=True, drift_semitones=-1.5), st, pan=0.45)
        add_stereo(L, R, synth_bowed_string(root + 12, 1.65, amp=0.62, violin=False, drift_semitones=-1.0), st, pan=-0.45)
        # Unknotting SID glissando bursts
        for s_k in range(4):
            add_stereo(L, R, synth_sid_bell(root + 36 - s_k * 2, 0.28, amp=0.16, cutoff=2800.0, clean_huygens=True), st + s_k * 0.42, pan=0.3 if s_k % 2 else -0.3)

    # Dramatic tension pause & snare pickup at 33.2 -> 34.0!
    for k_r in range(6):
        add_stereo(L, R, synth_snare(0.22 + 0.04 * k_r), 33.25 + k_r * 0.125, pan=0.0)

    # -------------------------------------------------------------------------
    # MOVEMENT III-a (0:34 - 0:54): D = 3 LOCKS IN!!
    # Soaring 6/8 Symphonic Cello-Metal Waltz in A Minor (3 beats x 2 = 3D Symmetry!)
    # 3 interwoven Borromean voices: Cello (L), Violin (R), Clean Huygens SID (C/Pan)
    # 1 bar of 6/8 = 6 eighth-notes x 0.3333s = 2.00 s (exact!)
    # -------------------------------------------------------------------------
    add_stereo(L, R, crash, 34.0, pan=-0.35)
    add_stereo(L, R, crash, 34.0, pan=0.35)
    e8 = 2.0 / 6.0  # 0.33333 s (triplet feel!)
    chords_3a = [
        (34.0, 45, [57, 60, 64, 69]),  # Am
        (36.0, 41, [53, 57, 60, 69]),  # F
        (38.0, 36, [48, 52, 55, 67]),  # C
        (40.0, 43, [55, 59, 62, 67]),  # G
        (42.0, 45, [57, 60, 64, 69]),  # Am
        (44.0, 41, [53, 57, 60, 69]),  # F
        (46.0, 38, [50, 53, 57, 69]),  # Dm
        (48.0, 40, [52, 56, 59, 68]),  # E7 (dominant tension!)
        (50.0, 45, [57, 60, 64, 72]),  # Am
        (52.0, 40, [52, 56, 59, 71]),  # E7 -> LIFT INTO RADIANT A MAJOR!
    ]
    for st, root, pad_m in chords_3a:
        add_stereo(L, R, synth_choir(pad_m, 2.35, amp=0.28, bright=1.05), st, pan=0.0)
        # 6/8 sweeping Finnish symphonic metal rhythm (ONE-two-three FOUR-five-six!)
        for idx_g, (off_i, pm) in enumerate([(0, False), (2, True), (3, False), (5, True)]):
            add_stereo(L, R, synth_metal_guitar(root, 0.58 if not pm else 0.22, palm_mute=pm, amp=0.40), st + off_i * e8, pan=-0.68)
            add_stereo(L, R, synth_metal_guitar(root, 0.58 if not pm else 0.22, palm_mute=pm, amp=0.40), st + off_i * e8 + 0.006, pan=0.68)
        add_stereo(L, R, synth_bass(root, 1.95, amp=0.45), st, pan=0.0)
        # 6/8 rolling drums (Kick on 1,3,6; Snare on 4!)
        for k_i in [0, 2, 5]:
            add_stereo(L, R, kick, st + k_i * e8, pan=0.0)
        add_stereo(L, R, snare, st + 3 * e8, pan=0.04)
        for h_i in range(6):
            add_stereo(L, R, hat_o if h_i in (0, 3) else hat_c, st + h_i * e8, pan=-0.26)
        # Voice 3 (Clean Zero-Wake Huygens SID Bell braided in 3-note triplets!)
        arp = [pad_m[0] + 12, pad_m[1] + 12, pad_m[2] + 12, pad_m[3] + 12, pad_m[2] + 12, pad_m[1] + 12]
        for s_i in range(6):
            add_stereo(L, R, synth_sid_bell(arp[s_i], 0.30, amp=0.18, cutoff=4200.0, clean_huygens=True), st + s_i * e8, pan=0.35 * math.sin(s_i * math.pi / 3.0))

    # Voice 1 (Bold Heroic Solo Cello — Left-Center) & Voice 2 (Violin Borromean Counter-Line — Right-Center)
    cello_3a = [
        (34.0, 69, 1.33, 64), (35.33, 72, 0.67, None),  # A4 -> C5
        (36.0, 76, 1.33, 72), (37.33, 74, 0.67, None),  # E5 -> D5
        (38.0, 72, 1.33, None), (39.33, 71, 0.67, None),# C5 -> B4
        (40.0, 67, 2.00, 69),                            # G4
        (42.0, 69, 1.33, 67), (43.33, 76, 0.67, None),  # A4 -> E5
        (44.0, 77, 1.33, 76), (45.33, 76, 0.67, None),  # F5 -> E5
        (46.0, 74, 1.33, None), (47.33, 72, 0.67, None),# D5 -> C5
        (48.0, 71, 2.00, 72),                            # B4
        (50.0, 72, 1.33, 71), (51.33, 76, 0.67, None),  # C5 -> E5
        (52.0, 76, 2.00, 74),                            # E5 soaring into A MAJOR!
    ]
    violin_3a = [
        (34.0, 76, 1.00, None), (35.0, 72, 1.00, None),
        (36.0, 69, 1.00, None), (37.0, 72, 1.00, None),
        (38.0, 76, 1.00, None), (39.0, 79, 1.00, None),
        (40.0, 74, 2.00, 76),
        (42.0, 76, 1.00, None), (43.0, 81, 1.00, 79),
        (44.0, 81, 1.00, None), (45.0, 77, 1.00, None),
        (46.0, 77, 1.00, None), (47.0, 74, 1.00, None),
        (48.0, 76, 2.00, 74),
        (50.0, 81, 1.00, 79), (51.0, 79, 1.00, None),
        (52.0, 80, 2.00, 79),  # G#5 leading straight into radiant A MAJOR!
    ]
    for st, m, d, sl in cello_3a:
        add_stereo(L, R, synth_bowed_string(m, d, amp=0.86, violin=False, slide_from=sl), st, pan=-0.22)
    for st, m, d, sl in violin_3a:
        add_stereo(L, R, synth_bowed_string(m, d, amp=0.52, violin=True, slide_from=sl), st, pan=0.28)

    # -------------------------------------------------------------------------
    # MOVEMENT III-b (0:54 - 1:10): THE COVERING HELIX LIFT (A MINOR -> RADIANT A MAJOR!!)
    # Every completed 3-giant loop climbs one floor higher! Progression: A -> E -> F#m -> D!
    # -------------------------------------------------------------------------
    add_stereo(L, R, crash, 54.0, pan=-0.35)
    add_stereo(L, R, crash, 54.0, pan=0.35)
    chords_3b = [
        (54.0, 45, [57, 61, 64, 69, 76]),  # A MAJOR! (C# = pure sunrise!)
        (56.0, 40, [52, 56, 59, 64, 76]),  # E
        (58.0, 42, [54, 57, 61, 66, 73]),  # F#m
        (60.0, 38, [50, 54, 57, 62, 74]),  # D
        (62.0, 45, [57, 61, 64, 73, 81]),  # A MAJOR (Helix Floor +1!)
        (64.0, 40, [52, 56, 59, 71, 80]),  # E
        (66.0, 38, [50, 54, 57, 69, 78]),  # D
        (68.0, 45, [57, 61, 64, 73, 81]),  # A MAJOR peak!
    ]
    for b_i, (st, root, pad_m) in enumerate(chords_3b):
        add_stereo(L, R, synth_choir(pad_m, 2.40, amp=0.35, bright=1.25), st, pan=0.0)
        for off_i in [0, 3]:
            add_stereo(L, R, synth_metal_guitar(root, 0.95, palm_mute=False, amp=0.44), st + off_i * e8, pan=-0.70)
            add_stereo(L, R, synth_metal_guitar(root, 0.95, palm_mute=False, amp=0.44), st + off_i * e8 + 0.006, pan=0.70)
        add_stereo(L, R, synth_bass(root, 2.0, amp=0.48), st, pan=0.0)
        for k_i in [0, 1, 2, 4, 5]:
            add_stereo(L, R, kick, st + k_i * e8, pan=0.0)
        add_stereo(L, R, snare, st + 3 * e8, pan=0.03)
        for h_i in range(6):
            add_stereo(L, R, hat_o if h_i in (0, 3) else hat_c, st + h_i * e8, pan=-0.25)
        if b_i in (0, 4, 7):
            add_stereo(L, R, crash, st, pan=0.25 if b_i % 2 else -0.25)
        arp = [pad_m[1] + 12, pad_m[2] + 12, pad_m[3] + 12, pad_m[4] + 12, pad_m[3] + 12, pad_m[2] + 12]
        for s_i in range(6):
            add_stereo(L, R, synth_sid_bell(arp[s_i], 0.28, amp=0.20, cutoff=5200.0, clean_huygens=True), st + s_i * e8, pan=0.38 if s_i % 2 else -0.38)

    climax_cello = [
        (54.0, 81, 1.33, 76), (55.33, 80, 0.67, None),  # A5 -> G#5
        (56.0, 76, 1.33, None), (57.33, 78, 0.67, None),# E5 -> F#5
        (58.0, 81, 1.33, 78), (59.33, 80, 0.67, None),  # A5 -> G#5
        (60.0, 78, 2.00, None),                          # F#5
        (62.0, 81, 1.00, 78), (63.0, 83, 1.00, None),   # A5 -> B5 (Helix climbs!)
        (64.0, 85, 1.33, 83), (65.33, 83, 0.67, None),  # C#6! (Radiant A-Major 3rd!)
        (66.0, 81, 1.33, None), (67.33, 83, 0.67, None),# A5 -> B5
        (68.0, 85, 2.10, 83),                            # C#6 triumphant hold!
    ]
    for st, m, d, sl in climax_cello:
        add_stereo(L, R, synth_bowed_string(m - 12, d, amp=0.88, violin=False, vib_cents=23.0, slide_from=(sl - 12 if sl else None)), st, pan=-0.12)
        add_stereo(L, R, synth_bowed_string(m, d, amp=0.58, violin=True, vib_cents=21.0, slide_from=sl), st, pan=0.18)

    # -------------------------------------------------------------------------
    # MOVEMENT IV (1:10 - 1:28): UNIQUE INTEGER {3} CATHEDRAL FINALE
    # Clean sharp Huygens bells (zero smeared wake!) over glowing A-add9 3-axis strings!
    # -------------------------------------------------------------------------
    add_stereo(L, R, synth_choir([57, 61, 64, 69, 71, 76], 15.8, amp=0.38, bright=1.08), 70.2, pan=0.0)
    add_stereo(L, R, synth_bass(45, 12.5, amp=0.28), 70.2, pan=0.0)
    outro_cello = [
        (70.6, 69, 2.8, 64),  # A4
        (73.4, 73, 2.8, 69),  # C#5
        (76.2, 76, 3.0, 73),  # E5
        (79.2, 81, 6.2, 76),  # A5 serene stable -1/r orbital hold
    ]
    for st, m, d, sl in outro_cello:
        add_stereo(L, R, synth_bowed_string(m, d, amp=0.72, violin=False, vib_cents=18.0, slide_from=sl), st, pan=-0.06)
    # Three crystal-clear zero-wake Huygens bells representing the 3 Spatial Axes (X, Y, Z)!
    for st, m, p in [(77.0, 81, -0.40), (78.6, 88, 0.0), (80.2, 93, 0.40)]:
        add_stereo(L, R, synth_sid_bell(m, 3.2, amp=0.18, cutoff=3200.0, clean_huygens=True), st, pan=p)

    # Mastering
    L, R = cathedral_reverb(L, R, wet=0.24)
    fi, fo = int(0.30 * SR), int(3.0 * SR)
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
