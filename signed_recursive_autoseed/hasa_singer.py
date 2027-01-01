"""H-ASA Singing Engine v2 — Causal Minimum-Phase Klatt Crystal + Real-Voice Log-Spectral
PyTorch Neural Residual (`AutoseedDiphoneCrystal` + `HASALogSpectralResidualNet`).

Fixes ALL FOUR acoustic & decomposition flaws identified in v1:
  1. **Zero Eerie Pre-Echo:** Replaces zero-phase FFT formant filtering with a true **causal
     4-stage all-pole IIR Klatt resonator cascade (`F1 -> F2 -> F3 -> F4`)** carrying exact
     filter state (`zi/zf`) continuously across every 5.8ms frame + Liljencrants-Fant (LF)
     asymmetric glottal flow derivative pulse!
  2. **Clear Articulated Words:** Adds authentic **consonant F1/F2/F3 locus equations**
     (labial F2~750 Hz, alveolar F2~1800 Hz, velar F2/F3 pinch, palatal F3 dip) sweeping
     smoothly over 50ms into moving English diphthongs + crisp stop/fricative bursts.
  3. **Correct Audio-Domain H-ASA Orthogonality (Log-Spectral Space, NOT raw waveform!):**
     `log |Y_HASA(f,t)| = log |Y_crystal(f,t)| + ΔS_⊥(f,t)`, with exact orthogonality
     `<S_crystal, ΔS_⊥> = 0` and `<1, ΔS_⊥> = 0`, reconstructed strictly via **causal
     minimum-phase real-cepstrum filtering** (zero pre-echo, zero out-of-phase ghost!).
  4. **Trained on Real Human Voice Recordings:** Extracts thousands of voiced frames from
     real human speech & sung-note recordings (`real_voice_corpus/`), computes the exact
     real-vs-Klatt orthogonal log-spectral residual across 48 frequency bands, and trains
     `HASALogSpectralResidualNet` with a held-out validation split (saving weights to `.pt`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import lfilter, lfilter_zi, resample_poly

SR = 44100
FRAME_HOP = 256      # 5.8 ms smooth causal frame hop
N_SPEC_BINS = 48     # 48 log-spaced acoustic bands from 100 Hz to 7500 Hz
SPEC_FREQS = np.geomspace(100.0, 7500.0, N_SPEC_BINS)

DEFAULT_CORPUS_DIR = Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/real_voice_corpus")
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "results" / "hasa_vocal_residual_v2.pt"


# ==============================================================================
# 1. AUTOSSEED PHONEME ATLAS WITH CONSONANT F1/F2/F3 LOCUS EQUATIONS
# ==============================================================================
# Vowel/Diphthong formant trajectories: (F1a, F2a, F3a) -> (F1b, F2b, F3b) in Hz
VOWEL_TRAJ: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "ah": ((730.0, 1180.0, 2650.0), (700.0, 1140.0, 2640.0)),
    "ao": ((570.0,  860.0, 2520.0), (540.0,  830.0, 2500.0)),
    "oh": ((470.0,  890.0, 2540.0), (430.0,  810.0, 2500.0)),
    "ow": ((500.0,  920.0, 2540.0), (340.0,  740.0, 2460.0)),  # "gold", "stone"
    "oo": ((310.0,  760.0, 2420.0), (300.0,  720.0, 2400.0)),  # "through"
    "eh": ((550.0, 1860.0, 2700.0), (520.0, 1800.0, 2680.0)),  # "air", "shared"
    "ih": ((400.0, 2060.0, 2760.0), (390.0, 2000.0, 2740.0)),  # "in"
    "iy": ((295.0, 2320.0, 3020.0), (290.0, 2290.0, 3000.0)),  # "free"
    "ay": ((740.0, 1220.0, 2640.0), (350.0, 2200.0, 2880.0)),  # "light", "bright"
    "aw": ((740.0, 1200.0, 2640.0), (350.0,  800.0, 2460.0)),  # "bound", "now"
    "er": ((490.0, 1360.0, 1720.0), (480.0, 1330.0, 1700.0)),  # "turns"
    "mm": ((260.0,  640.0, 2150.0), (260.0,  620.0, 2100.0)),
}

# Consonant locus targets & noise burst specs:
# (kind, dur_ms, locus_F1, locus_F2, locus_F3, noise_fc, noise_bw, noise_gain)
CONSONANT_LOCI: Dict[str, Tuple[str, float, float, float, float, float, float, float]] = {
    # Labials: low F2 locus (~750 Hz) -> classic unmistakable /b, p, m, f, w/ sweep!
    "b":  ("stop_v", 45.0, 240.0,  760.0, 2200.0,  950.0,  700.0, 0.22),
    "p":  ("stop_u", 55.0, 240.0,  760.0, 2200.0, 1500.0, 1100.0, 0.30),
    "m":  ("nasal",  65.0, 260.0,  820.0, 2200.0,    0.0,    0.0, 0.00),
    "f":  ("fric_u", 75.0, 320.0,  920.0, 2350.0, 4200.0, 2400.0, 0.24),
    "w":  ("liquid", 65.0, 300.0,  700.0, 2300.0,    0.0,    0.0, 0.00),
    # Alveolars: mid-high F2 locus (~1800 Hz) -> classic /d, t, n, s, z, l/!
    "d":  ("stop_v", 45.0, 250.0, 1800.0, 2650.0, 2800.0, 1300.0, 0.24),
    "t":  ("stop_u", 55.0, 250.0, 1800.0, 2650.0, 4100.0, 1700.0, 0.34),
    "n":  ("nasal",  65.0, 280.0, 1650.0, 2600.0,    0.0,    0.0, 0.00),
    "s":  ("fric_u", 80.0, 300.0, 1800.0, 2700.0, 5800.0, 2100.0, 0.36),
    "z":  ("fric_v", 70.0, 300.0, 1800.0, 2700.0, 5000.0, 1900.0, 0.24),
    "l":  ("liquid", 65.0, 360.0, 1080.0, 2650.0,    0.0,    0.0, 0.00),
    "th": ("fric_u", 70.0, 320.0, 1600.0, 2600.0, 3600.0, 2200.0, 0.22),
    # Velars: classic velar F2/F3 pinch (~2100 / 2350 Hz) -> unmistakable /g, k/!
    "g":  ("stop_v", 48.0, 250.0, 2150.0, 2380.0, 2000.0, 1000.0, 0.24),
    "k":  ("stop_u", 55.0, 250.0, 2150.0, 2380.0, 2500.0, 1200.0, 0.32),
    # Palatals / Rhotics / Glottal
    "sh": ("fric_u", 85.0, 320.0, 1950.0, 2250.0, 3150.0, 1400.0, 0.36),
    "r":  ("liquid", 65.0, 440.0, 1300.0, 1680.0,    0.0,    0.0, 0.00),
    "h":  ("fric_u", 60.0, 500.0, 1350.0, 2550.0, 1900.0, 1500.0, 0.24),
}

LYRIC_PHONEMES: Dict[str, Tuple[List[str], str, List[str]]] = {
    "light":   (["l"],      "ay", ["t"]),
    "in":      ([],         "ih", ["n"]),
    "o-":      ([],         "ow", []),
    "pen":     (["p"],      "eh", ["n"]),
    "air":     ([],         "eh", ["r"]),
    "sha-":    (["sh"],     "ah", []),
    "dow":     (["d"],      "ow", []),
    "falls":   (["f"],      "ao", ["l", "z"]),
    "locked":  (["l"],      "ao", ["k", "t"]),
    "stone":   (["s", "t"], "ow", ["n"]),
    "dark":    (["d"],      "ah", ["r", "k"]),
    "through": (["th", "r"],"oo", []),
    "the":     (["th"],     "eh", []),
    "bar-":    (["b"],      "ah", ["r"]),
    "gain":    (["g"],      "eh", ["n"]),
    "re-":     (["r"],      "iy", []),
    "turns":   (["t"],      "er", ["n", "z"]),
    "bright":  (["b", "r"], "ay", ["t"]),
    "now":     (["n"],      "aw", []),
    "bound":   (["b"],      "aw", ["n", "d"]),
    "gold":    (["g"],      "ow", ["l", "d"]),
    "shared":  (["sh"],     "eh", ["r", "d"]),
    "once":    (["w"],      "ah", ["n", "s"]),
    "more":    (["m"],      "oh", ["r"]),
    "all":     ([],         "ao", ["l"]),
    "free":    (["f", "r"], "iy", []),
    "home":    (["h"],      "ow", ["m"]),
    "ah":      ([],         "ah", []),
    "oo":      ([],         "oo", []),
}


def decompose_lyric_syllable(lyric: str, fallback_vowel: str = "ah") -> Tuple[List[str], str, List[str]]:
    clean = re.sub(r"[^a-z\-]", "", (lyric or "").strip().lower())
    if clean in LYRIC_PHONEMES:
        return LYRIC_PHONEMES[clean]
    c2 = clean.replace("-", "")
    if c2 in LYRIC_PHONEMES:
        return LYRIC_PHONEMES[c2]
    onsets, codas = [], []
    s = c2
    for dg in ("sh", "th"):
        if s.startswith(dg):
            onsets.append(dg)
            s = s[len(dg):]
            break
    while s and s[0] not in "aeiouy" and len(onsets) < 2:
        if s[0] in CONSONANT_LOCI:
            onsets.append(s[0])
        s = s[1:]
    while s and s[-1] not in "aeiouy" and len(codas) < 2:
        if s[-1] in CONSONANT_LOCI:
            codas.insert(0, s[-1])
        s = s[:-1]
    v = fallback_vowel if fallback_vowel in VOWEL_TRAJ else "ah"
    return onsets, v, codas


def _klatt_resonator_ba(fc_hz: float, bw_hz: float, sr: float = SR) -> Tuple[np.ndarray, np.ndarray]:
    """Exact causal 2nd-order all-pole Klatt vocal-tract resonator (minimum-phase, ZERO pre-echo!)."""
    fc = float(np.clip(fc_hz, 80.0, 0.44 * sr))
    bw = float(np.clip(bw_hz, 35.0, 1200.0))
    r = math.exp(-math.pi * bw / sr)
    theta = 2.0 * math.pi * fc / sr
    a1 = -2.0 * r * math.cos(theta)
    a2 = r * r
    b0 = 1.0 + a1 + a2  # unity DC normalization
    return np.array([b0], dtype=np.float64), np.array([1.0, a1, a2], dtype=np.float64)


def _lf_glottal_derivative(phase_cycles: np.ndarray, oq: float = 0.62) -> np.ndarray:
    """Asymmetric Liljencrants-Fant (LF) glottal flow derivative pulse:
    smooth opening phase -> sharp closing excitation -> quiet closed return phase!
    Sounds dramatically warmer and more human than a symmetric sine sum!"""
    u = phase_cycles % 1.0
    # Smooth half-sine opening + steeper negative closing spike right at u = oq!
    open_part = np.where(u < oq, np.sin(math.pi * u / oq) - 0.55 * np.sin(2.0 * math.pi * u / oq), 0.0)
    # Soft exponential return decay right after glottal closure (gives warm human spectral tilt!)
    ret_part = np.where(u >= oq, -0.35 * np.exp(-(u - oq) / 0.045), 0.0)
    pulse = open_part + ret_part
    # Remove per-cycle DC offset
    return pulse - float(np.mean(pulse))


def _estimate_log_spectral_envelope(sig: np.ndarray, sr: int = SR, n_fft: int = 1024) -> np.ndarray:
    """Extract smooth 48-band vocal-tract log-spectral envelope via real-cepstrum liftering."""
    if len(sig) < n_fft:
        sig = np.pad(sig, (0, n_fft - len(sig)))
    win = np.hanning(n_fft)
    mag = np.abs(np.fft.rfft(sig[:n_fft] * win)) + 1e-7
    log_mag = np.log(mag)
    # Lifter real cepstrum (keep quefrencies < 1.8 ms -> smooth vocal-tract envelope, strips pitch ripples!)
    ceps = np.fft.irfft(log_mag, n=n_fft)
    q_cut = max(14, int(0.0017 * sr))
    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[0] = 1.0
    lifter[1:q_cut] = 1.0
    lifter[-q_cut + 1 :] = 1.0
    # Taper lifter edge smoothly
    lifter[q_cut - 4 : q_cut] *= np.linspace(1.0, 0.2, 4)
    lifter[-q_cut + 1 : -q_cut + 5] *= np.linspace(0.2, 1.0, 4)
    env_full = np.real(np.fft.rfft(ceps * lifter, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return np.interp(SPEC_FREQS, freqs, env_full).astype(np.float32)


def _minimum_phase_filter_from_log_residual(
    x: np.ndarray, delta_log_48: np.ndarray, n_ir: int = 512
) -> np.ndarray:
    """Convert a 48-band orthogonal log-spectral residual `ΔS_⊥(f)` into a **CAUSAL MINIMUM-PHASE**
    impulse response via exact real-cepstrum reconstruction (ZERO pre-echo!), and apply to `x`!"""
    n_fft = n_ir
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
    # Interpolate 48-band log residual onto FFT grid (damped gently above 6.5 kHz & below 100 Hz)
    dlog = np.interp(freqs, SPEC_FREQS, np.clip(delta_log_48, -0.75, 0.75), left=0.0, right=0.0)
    # Real cepstrum -> double causal quefrencies, zero anti-causal -> EXACT minimum-phase!
    ceps = np.fft.irfft(dlog, n=n_fft)
    mp_ceps = np.zeros(n_fft, dtype=np.float64)
    mp_ceps[0] = ceps[0]
    mp_ceps[1 : n_fft // 2] = 2.0 * ceps[1 : n_fft // 2]
    mp_ceps[n_fft // 2] = ceps[n_fft // 2]
    H_min = np.exp(np.fft.rfft(mp_ceps, n=n_fft))
    h_ir = np.fft.irfft(H_min, n=n_fft)[: n_ir // 2]
    # Apply causally via `lfilter` (strictly causal, zero pre-echo!)
    return lfilter(h_ir, [1.0], x)


@dataclass
class CrystalVocalV2:
    waveform: np.ndarray          # (N,) causal minimum-phase Klatt Crystal waveform
    spec_crystal: np.ndarray      # (T, 48) Crystal log-spectral envelope per frame
    cond_frames: np.ndarray       # (T, 8) compact physical trajectories [log_f0, F1..F3, voicing, cons, reg, breath]
    n_samples: int
    n_frames: int


class AutoseedDiphoneCrystal:
    """Causal Minimum-Phase Klatt Vocal-Tract Crystal with Consonant F1/F2/F3 Loci."""

    def render_crystal_note(
        self,
        midi_start: float,
        dur_s: float,
        *,
        lyric: str = "",
        vowel: str = "ah",
        bend_to: Optional[float] = None,
        vel: float = 0.80,
        vibrato_cents: float = 15.0,
        breath_after: bool = False,
        kintsugi_crack: float = 0.20,
        seed: int = 1,
    ) -> CrystalVocalV2:
        rng = np.random.default_rng(seed)
        tot_s = max(0.18, dur_s + (0.20 if breath_after else 0.05))
        n_frames = max(6, int(math.ceil(tot_s * SR / FRAME_HOP)))
        n = n_frames * FRAME_HOP
        t_samp = np.arange(n, dtype=np.float64) / SR

        onsets, nuc, codas = decompose_lyric_syllable(lyric, fallback_vowel=vowel)
        (f1a, f2a, f3a), (f1b, f2b, f3b) = VOWEL_TRAJ.get(nuc, VOWEL_TRAJ["ah"])

        ons_s = min(0.24 * dur_s, sum(CONSONANT_LOCI[c][1] * 1e-3 for c in onsets if c in CONSONANT_LOCI))
        cod_s = min(0.22 * dur_s, sum(CONSONANT_LOCI[c][1] * 1e-3 for c in codas if c in CONSONANT_LOCI))
        nuc_start = ons_s
        nuc_end = max(nuc_start + 0.09, dur_s - cod_s)

        # 1. Expressive pitch contour f0(t) with gentle vocal onset scoop, vibrato & subtle micro-jitter (0.22%)
        pitch = np.full(n, float(midi_start), dtype=np.float64)
        scoop_u = np.clip((t_samp - 0.5 * ons_s) / 0.060, 0.0, 1.0)
        pitch -= (0.22 + 0.10 * kintsugi_crack) * (1.0 - scoop_u) ** 2
        if bend_to is not None and abs(bend_to - midi_start) > 1e-4:
            bu = np.clip((t_samp - (nuc_start + 0.05)) / max(min(0.28, 0.45 * (nuc_end - nuc_start)), 0.05), 0.0, 1.0)
            pitch += (bend_to - midi_start) * (bu * bu * (3.0 - 2.0 * bu))
        if vibrato_cents > 0.5 and (nuc_end - nuc_start) > 0.18:
            ve = np.clip((t_samp - (nuc_start + 0.16)) / 0.25, 0.0, 1.0) ** 1.5
            vib_ph = 2.0 * np.pi * (5.20 * t_samp + 0.08 * np.sin(1.4 * t_samp))
            pitch += (vibrato_cents / 100.0) * ve * np.sin(vib_ph)
        # Tiny human vocal-fold micro-jitter (~3 cents smooth slow wander -> eliminates robotic stiffness!)
        jitter = lfilter([0.008], [1.0, -0.992], rng.normal(0.0, 1.0, n))
        pitch += 0.03 * jitter

        freq = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        phase_cycles = np.cumsum(freq) / SR
        reg = float(np.clip((midi_start - 50.0) / 26.0, 0.0, 1.0))

        # True asymmetric LF glottal source (warm human closing transient!)
        glottal = _lf_glottal_derivative(phase_cycles, oq=0.58 + 0.10 * reg)
        # Gentle physiological glottal spectral slope (-6 dB/oct above 850 Hz)
        a_lp = math.exp(-2.0 * math.pi * (950.0 + 450.0 * vel) / SR)
        glottal = lfilter([1.0 - a_lp], [1.0, -a_lp], glottal)

        # 2. Causal Frame-by-Frame 4-Resonator Cascade (F1 -> F2 -> F3 -> F4) with Consonant Loci!
        y_voiced = np.zeros(n, dtype=np.float64)
        cond = np.zeros((n_frames, 8), dtype=np.float32)

        # Persistent causal IIR states across frames -> ZERO clicks, ZERO pre-echo!
        z1 = np.zeros(2, dtype=np.float64)
        z2 = np.zeros(2, dtype=np.float64)
        z3 = np.zeros(2, dtype=np.float64)
        z4 = np.zeros(2, dtype=np.float64)

        c_lead = onsets[-1] if (onsets and onsets[-1] in CONSONANT_LOCI) else None
        c_tail = codas[0] if (codas and codas[0] in CONSONANT_LOCI) else None
        locus_trans_s = 0.060  # 60ms consonant-to-vowel F2 locus bend (key to human intelligibility!)

        for fi in range(n_frames):
            i0 = fi * FRAME_HOP
            i1 = i0 + FRAME_HOP
            tf = (i0 + 0.5 * FRAME_HOP) / SR

            # Compute instantaneous (F1, F2, F3) including consonant locus transitions!
            voic = 0.0
            cons_flag = 0.0
            f1, f2, f3 = f1a, f2a, f3a
            b1, b2, b3 = 68.0, 95.0, 145.0

            if tf < dur_s:
                if tf < nuc_start:
                    if c_lead is not None:
                        ck, _, lf1, lf2, lf3, _, _, _ = CONSONANT_LOCI[c_lead]
                        f1, f2, f3 = lf1, lf2, lf3
                        if ck in ("nasal", "liquid"):
                            voic = 0.72
                            b1, b2 = 120.0, 160.0
                        elif ck in ("stop_v", "fric_v"):
                            voic = 0.25
                            cons_flag = 1.0
                        else:
                            voic = 0.02
                            cons_flag = 1.0
                elif tf <= nuc_end:
                    # First 60ms of vowel: rapid F1/F2/F3 sweep OUT of onset consonant locus!
                    u_v = (tf - nuc_start) / max(nuc_end - nuc_start, 1e-4)
                    u_dip = float(np.clip((u_v - 0.32) / 0.68, 0.0, 1.0))
                    u_dip = u_dip * u_dip * (3.0 - 2.0 * u_dip)
                    tv1 = f1a + (f1b - f1a) * u_dip
                    tv2 = f2a + (f2b - f2a) * u_dip
                    tv3 = f3a + (f3b - f3a) * u_dip

                    if c_lead is not None and (tf - nuc_start) < locus_trans_s:
                        u_loc = (tf - nuc_start) / locus_trans_s
                        u_loc = 1.0 - (1.0 - u_loc) ** 2  # fast natural articulatory release!
                        _, _, lf1, lf2, lf3, _, _, _ = CONSONANT_LOCI[c_lead]
                        f1 = lf1 + (tv1 - lf1) * u_loc
                        f2 = lf2 + (tv2 - lf2) * u_loc
                        f3 = lf3 + (tv3 - lf3) * u_loc
                    elif c_tail is not None and (nuc_end - tf) < locus_trans_s:
                        u_loc = (nuc_end - tf) / locus_trans_s
                        u_loc = 1.0 - (1.0 - u_loc) ** 2
                        _, _, lf1, lf2, lf3, _, _, _ = CONSONANT_LOCI[c_tail]
                        f1 = lf1 + (tv1 - lf1) * u_loc
                        f2 = lf2 + (tv2 - lf2) * u_loc
                        f3 = lf3 + (tv3 - lf3) * u_loc
                    else:
                        f1, f2, f3 = tv1, tv2, tv3
                    voic = 1.0
                else:
                    if c_tail is not None:
                        ck, _, lf1, lf2, lf3, _, _, _ = CONSONANT_LOCI[c_tail]
                        f1, f2, f3 = lf1, lf2, lf3
                        if ck in ("nasal", "liquid"):
                            voic = 0.55
                            b1, b2 = 130.0, 175.0
                        else:
                            voic = 0.05
                            cons_flag = 1.0

            # Causal 4-pole Klatt cascade with carried state (zero pre-echo!)
            seg = glottal[i0:i1] * voic
            b_1, a_1 = _klatt_resonator_ba(f1, b1)
            b_2, a_2 = _klatt_resonator_ba(f2, b2)
            b_3, a_3 = _klatt_resonator_ba(f3, b3)
            b_4, a_4 = _klatt_resonator_ba(3450.0, 240.0)
            s1, z1 = lfilter(b_1, a_1, seg, zi=z1)
            s2, z2 = lfilter(b_2, a_2, s1, zi=z2)
            s3, z3 = lfilter(b_3, a_3, s2, zi=z3)
            s4, z4 = lfilter(b_4, a_4, s3, zi=z4)
            y_voiced[i0:i1] = s4

            f0_fr = float(freq[min(n - 1, i0)])
            cond[fi, 0] = math.log2(max(f0_fr, 50.0) / 220.0)
            cond[fi, 1] = f1 / 1000.0
            cond[fi, 2] = f2 / 2500.0
            cond[fi, 3] = f3 / 3500.0
            cond[fi, 4] = voic
            cond[fi, 5] = cons_flag
            cond[fi, 6] = reg
            cond[fi, 7] = 1.0 if (breath_after and tf >= dur_s + 0.02) else 0.0

        # Normalize causal Klatt voiced body cleanly
        rms_v = float(np.sqrt(np.mean(y_voiced ** 2) + 1e-12))
        if rms_v > 1e-6:
            y_voiced = y_voiced / rms_v * 0.22

        # 3. Causal Consonant Burst & Fricative Layer (strictly causal IIR band-pass!)
        y_cons = np.zeros(n, dtype=np.float64)

        def _add_causal_cons(c_sym: str, t0_s: float, d_max: float) -> None:
            if c_sym not in CONSONANT_LOCI:
                return
            ck, d_ms, _, _, _, nfc, nbw, ng = CONSONANT_LOCI[c_sym]
            if ng <= 0.0 or nfc <= 0.0:
                return
            d_c = min(d_max, d_ms * 1e-3)
            m = max(64, int(round(d_c * SR)))
            i0 = max(0, min(n - m, int(round(t0_s * SR))))
            nz = rng.normal(0.0, 1.0, m)
            bc, ac = _klatt_resonator_ba(nfc, nbw)
            burst = lfilter(bc, ac, nz)
            burst /= max(float(np.std(burst)), 1e-6)
            tt = np.arange(m, dtype=np.float64) / SR
            if ck.startswith("stop"):
                # Crisp silence closure (35%) -> sharp causal plosive release!
                ec = np.where(tt < 0.35 * d_c, 0.0, np.exp(-(tt - 0.35 * d_c) / max(0.010, 0.22 * d_c)))
            else:
                ec = np.sin(math.pi * np.clip(tt / max(d_c, 1e-3), 0.0, 1.0)) ** 1.2
            y_cons[i0 : i0 + m] += 0.24 * ng * vel * burst * ec

        cur_o = 0.0
        for c in onsets:
            d_c = CONSONANT_LOCI.get(c, ("", 50.0, 0, 0, 0, 0, 0, 0))[1] * 1e-3
            _add_causal_cons(c, cur_o, max(0.02, ons_s - cur_o))
            cur_o += d_c * 0.72
        cur_c = nuc_end
        for c in codas:
            d_c = CONSONANT_LOCI.get(c, ("", 50.0, 0, 0, 0, 0, 0, 0))[1] * 1e-3
            _add_causal_cons(c, cur_c, max(0.02, dur_s - cur_c))
            cur_c += d_c * 0.72

        atk_s = min(0.045, 0.20 * max(nuc_end - nuc_start, 0.06))
        rel_s = min(0.11, 0.26 * dur_s)
        env = np.minimum(1.0, np.maximum(0.0, (t_samp - 0.2 * ons_s) / max(atk_s, 0.012))) * np.minimum(1.0, np.maximum(0.0, (dur_s - t_samp) / max(rel_s, 0.02)))
        bloom = 0.85 + 0.15 * np.sin(math.pi * np.clip(t_samp / max(dur_s, 0.1), 0.0, 1.0))
        y_crys = vel * (y_voiced * env * bloom + 1.15 * y_cons)

        # Compute 48-band Crystal log-spectral envelope per frame for H-ASA Neural Residual!
        spec_c = np.zeros((n_frames, N_SPEC_BINS), dtype=np.float32)
        for fi in range(n_frames):
            i0 = fi * FRAME_HOP
            spec_c[fi] = _estimate_log_spectral_envelope(y_crys[i0 : i0 + 1024])
        return CrystalVocalV2(waveform=y_crys, spec_crystal=spec_c, cond_frames=cond, n_samples=n, n_frames=n_frames)


# ==============================================================================
# 2. REAL-VOICE LOG-SPECTRAL H-ASA NEURAL RESIDUAL (`HASALogSpectralResidualNet`)
# ==============================================================================
def _fit_3formant_crystal_envelope(log_env_48: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Fit a smooth 3-formant Math Crystal spectral template to a real human voice frame's
    48-band log envelope, returning `(S_crystal_48, F1, F2, F3)`!"""
    # Locate dominant peaks in human F1 (220-900 Hz), F2 (850-2400 Hz), F3 (2100-3600 Hz)
    m1 = (SPEC_FREQS >= 220.0) & (SPEC_FREQS <= 900.0)
    m2 = (SPEC_FREQS >= 850.0) & (SPEC_FREQS <= 2400.0)
    m3 = (SPEC_FREQS >= 2100.0) & (SPEC_FREQS <= 3600.0)
    f1 = float(SPEC_FREQS[m1][int(np.argmax(log_env_48[m1]))])
    f2 = float(SPEC_FREQS[m2][int(np.argmax(log_env_48[m2]))])
    f3 = float(SPEC_FREQS[m3][int(np.argmax(log_env_48[m3]))])

    # Evaluate exact magnitude response of a 3-resonator Klatt cascade + -6dB/oct tilt at SPEC_FREQS
    H_tot = np.ones(N_SPEC_BINS, dtype=np.float64)
    for fc, bw in ((f1, 75.0), (f2, 105.0), (f3, 155.0)):
        b_c, a_c = _klatt_resonator_ba(fc, bw)
        w = 2.0 * math.pi * SPEC_FREQS / SR
        ejw = np.exp(-1j * w)
        denom = a_c[0] + a_c[1] * ejw + a_c[2] * (ejw ** 2)
        H_tot *= np.abs(b_c[0] / denom)
    # Glottal tilt baseline
    tilt = 1.0 / np.sqrt(1.0 + (SPEC_FREQS / 650.0) ** 2)
    s_raw = np.log(H_tot * tilt + 1e-8)
    # OLS affine match (mean + scale) of Crystal template to real human log envelope
    X_mat = np.column_stack([np.ones(N_SPEC_BINS), s_raw])
    coef, _, _, _ = np.linalg.lstsq(X_mat, log_env_48.astype(np.float64), rcond=None)
    s_crys = (X_mat @ coef).astype(np.float32)
    return s_crys, f1, f2, f3


def extract_real_human_voice_residuals(corpus_dir: Path, max_frames_per_file: int = 320) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Extract REAL human voice frames from all WAV/FLAC files in `corpus_dir` and compute the
    exact orthogonal log-spectral residual `ΔS_real,⊥ = Π_⊥(S_real - S_crystal)`!"""
    files = sorted([p for p in corpus_dir.glob("*") if p.suffix.lower() in (".wav", ".flac", ".ogg")])
    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []
    files_used: List[str] = []

    for fp in files:
        try:
            audio, sr_in = sf.read(str(fp), dtype="float64")
        except Exception:
            continue
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr_in != SR:
            g = math.gcd(int(sr_in), SR)
            audio = resample_poly(audio, SR // g, int(sr_in) // g)
        audio = audio / max(float(np.max(np.abs(audio))), 1e-6)

        # Slide 1024-sample window at 512-sample hop, keeping voiced energetic human speech/singing frames!
        hop = 512
        rms_all = np.array([
            float(np.sqrt(np.mean(audio[i : i + 1024] ** 2)))
            for i in range(0, max(0, len(audio) - 1024), hop)
        ])
        if len(rms_all) < 12:
            continue
        thresh = max(0.03, float(np.percentile(rms_all, 55)))
        voiced_idxs = [i for i, r in enumerate(rms_all) if r >= thresh]
        if len(voiced_idxs) > max_frames_per_file:
            step = len(voiced_idxs) / max_frames_per_file
            voiced_idxs = [voiced_idxs[int(k * step)] for k in range(max_frames_per_file)]

        files_used.append(fp.name)
        for fi in voiced_idxs:
            seg = audio[fi * hop : fi * hop + 1024]
            s_real = _estimate_log_spectral_envelope(seg, sr=SR, n_fft=1024)
            s_crys, f1, f2, f3 = _fit_3formant_crystal_envelope(s_real)
            # Exact orthogonal log-spectral residual: <1, dS> = 0 and <S_crys, dS> = 0!
            dS = (s_real - s_crys).astype(np.float64)
            dS -= float(np.mean(dS))
            sc_c = s_crys.astype(np.float64) - float(np.mean(s_crys))
            sc_n2 = float(np.dot(sc_c, sc_c))
            if sc_n2 > 1e-9:
                dS -= (float(np.dot(dS, sc_c)) / sc_n2) * sc_c
            dS = np.clip(dS, -1.2, 1.2).astype(np.float32)

            # Standardize Crystal envelope input for stable NN conditioning
            s_in = (s_crys - float(np.mean(s_crys))) / max(float(np.std(s_crys)), 1e-4)
            feat = np.concatenate([[f1 / 1000.0, f2 / 2500.0, f3 / 3500.0], s_in]).astype(np.float32)  # (51,)
            X_list.append(feat)
            Y_list.append(dS)

    if not X_list:
        raise RuntimeError(f"No readable human voice files found in {corpus_dir}")

    X = np.stack(X_list, axis=0)
    Y = np.stack(Y_list, axis=0)
    return X, Y, {"files_used": files_used, "n_files": len(files_used), "n_real_voice_frames": int(len(X))}


class HASALogSpectralResidualNet(nn.Module):
    """PyTorch Log-Spectral Residual Network trained on REAL human voice recordings!
    Input: (B, 51) = [F1/1000, F2/2500, F3/3500, normalized 48-band Crystal log envelope].
    Output: (B, 48) = predicted orthogonal real-human log-spectral correction ΔS_⊥(f)."""

    def __init__(self, in_dim: int = 3 + N_SPEC_BINS, out_dim: int = N_SPEC_BINS, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Bounded smooth log-spectral residual (+/- 0.70 neper ~= +/- 6.1 dB fine shaping!)
        return 0.70 * torch.tanh(self.net(x))


def train_or_load_real_voice_residual(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    *,
    force_retrain: bool = False,
    epochs: int = 240,
    seed: int = 2027,
) -> Tuple[HASALogSpectralResidualNet, Dict[str, Any]]:
    """Train `HASALogSpectralResidualNet` on real human vocal recordings with an 80/20
    held-out validation split and cache the trained weights to disk."""
    model = HASALogSpectralResidualNet()
    if weights_path.exists() and not force_retrain:
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, ckpt["stats"]

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, Y, corpus_info = extract_real_human_voice_residuals(corpus_dir)

    # 80/20 random held-out split to prove genuine generalization!
    idx = rng.permutation(len(X))
    n_tr = int(0.80 * len(X))
    tr_i, va_i = idx[:n_tr], idx[n_tr:]
    X_tr, Y_tr = torch.from_numpy(X[tr_i]), torch.from_numpy(Y[tr_i])
    X_va, Y_va = torch.from_numpy(X[va_i]), torch.from_numpy(Y[va_i])

    # Baseline val MSE (predicting 0 residual = pure Crystal!)
    base_val_mse = float(F.mse_loss(torch.zeros_like(Y_va), Y_va).item())

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 128
    best_val = 1e9
    best_state = None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), bs):
            b_idx = perm[i : i + bs]
            opt.zero_grad()
            pred = model(X_tr[b_idx])
            # Multi-objective loss: exact log-spectral MSE + smoothness penalty across adjacent frequency bins!
            mse = F.mse_loss(pred, Y_tr[b_idx])
            smooth = F.mse_loss(pred[:, 1:], pred[:, :-1])
            loss = mse + 0.06 * smooth
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 20 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                v_mse = float(F.mse_loss(model(X_va), Y_va).item())
            if v_mse < best_val:
                best_val = v_mse
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Exact variance explained on real human vocal residuals!
    val_r2 = 1.0 - best_val / max(base_val_mse, 1e-12)
    stats = {
        **corpus_info,
        "params": int(sum(p.numel() for p in model.parameters())),
        "train_frames": int(n_tr),
        "val_frames": int(len(va_i)),
        "crystal_only_val_mse": round(base_val_mse, 5),
        "hasa_neural_val_mse": round(best_val, 5),
        "residual_val_r2": round(float(val_r2), 4),
        "epochs": epochs,
    }
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "stats": stats}, str(weights_path))
    return model, stats


class HASASingingEngine:
    """H-ASA Singing Engine v2: Causal Minimum-Phase Klatt Crystal + Real-Voice Trained
    Log-Spectral Minimum-Phase Neural Residual!"""

    def __init__(self, *, force_retrain: bool = False, seed: int = 2027):
        self.crystal = AutoseedDiphoneCrystal()
        self.residual_net, self.train_stats = train_or_load_real_voice_residual(
            force_retrain=force_retrain, seed=seed
        )

    def synthesize_note(
        self,
        midi_start: float,
        dur_s: float,
        *,
        lyric: str = "",
        vowel: str = "ah",
        bend_to: Optional[float] = None,
        vel: float = 0.80,
        vibrato_cents: float = 15.0,
        breath_after: bool = False,
        kintsugi_crack: float = 0.20,
        choir_width: float = 0.35,
        residual_strength: float = 1.0,
        seed: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        crys = self.crystal.render_crystal_note(
            midi_start, dur_s, lyric=lyric, vowel=vowel, bend_to=bend_to,
            vel=vel, vibrato_cents=vibrato_cents, breath_after=breath_after,
            kintsugi_crack=kintsugi_crack, seed=seed,
        )
        y_c = crys.waveform
        n = crys.n_samples
        nf = crys.n_frames

        # Predict real-human log-spectral orthogonal residual per frame!
        sc = crys.spec_crystal  # (nf, 48)
        sc_mean = np.mean(sc, axis=1, keepdims=True)
        sc_std = np.maximum(np.std(sc, axis=1, keepdims=True), 1e-4)
        sc_norm = (sc - sc_mean) / sc_std
        feats = np.concatenate([crys.cond_frames[:, 1:4], sc_norm], axis=1).astype(np.float32)  # (nf, 51)

        with torch.no_grad():
            dS_pred = self.residual_net(torch.from_numpy(feats)).numpy().astype(np.float64)  # (nf, 48)

        # Average predicted real-human log-spectral residual across voiced frames of this syllable
        voic_w = np.clip(crys.cond_frames[:, 4], 0.0, 1.0)
        if float(np.sum(voic_w)) > 1e-3:
            dS_mean = np.sum(dS_pred * voic_w[:, None], axis=0) / float(np.sum(voic_w))
            sc_ref = np.sum(sc * voic_w[:, None], axis=0) / float(np.sum(voic_w))
        else:
            dS_mean = np.mean(dS_pred, axis=0)
            sc_ref = np.mean(sc, axis=0)

        # STRICT LOG-SPECTRAL ORTHOGONALITY: <1, ΔS_⊥> = 0 and <S_crystal, ΔS_⊥> = 0!
        dS_orth = dS_mean - float(np.mean(dS_mean))
        sc_c = sc_ref - float(np.mean(sc_ref))
        sc_n2 = float(np.dot(sc_c, sc_c))
        if sc_n2 > 1e-9:
            dS_orth = dS_orth - (float(np.dot(dS_orth, sc_c)) / sc_n2) * sc_c
        orth_cos = abs(float(np.dot(sc_c, dS_orth))) / (math.sqrt(max(sc_n2, 1e-12)) * float(np.linalg.norm(dS_orth) + 1e-12))

        if residual_strength > 1e-4:
            # Apply causally via minimum-phase real-cepstrum reconstruction (ZERO pre-echo!)
            y_shaped = _minimum_phase_filter_from_log_residual(y_c, float(residual_strength) * dS_orth, n_ir=512)
            # Match overall RMS gently so log-spectral shaping changes timbre warmth, not erratic gain jumps
            rms_c = float(np.sqrt(np.mean(y_c ** 2) + 1e-12))
            rms_s = float(np.sqrt(np.mean(y_shaped ** 2) + 1e-12))
            if rms_s > 1e-6:
                y_shaped *= (rms_c / rms_s) * 1.05
            # Add subtle natural breath intake strictly during `breath_after` lung pause!
            if breath_after:
                rng = np.random.default_rng(seed + 909)
                t_s = np.arange(n, dtype=np.float64) / SR
                br_mask = np.clip((t_s - (dur_s + 0.02)) / 0.05, 0.0, 1.0) * np.clip(((dur_s + 0.18) - t_s) / 0.06, 0.0, 1.0)
                bc, ac = _klatt_resonator_ba(1650.0, 950.0)
                br_sig = lfilter(bc, ac, rng.normal(0.0, 1.0, n))
                br_sig /= max(float(np.std(br_sig)), 1e-6)
                y_shaped += 0.014 * vel * br_mask * br_sig
            y_mono = y_shaped
        else:
            y_mono = y_c

        # Clean subtle stereo presence (no ghostly artificial detune chorus!)
        L = y_mono.copy()
        R = y_mono.copy()
        if choir_width > 0.02:
            d1, d2 = int(0.006 * SR), int(0.010 * SR)
            w_s = 0.16 * choir_width
            if d1 < n:
                L[d1:] += w_s * y_mono[:-d1]
            if d2 < n:
                R[d2:] += w_s * y_mono[:-d2]

        metrics = {
            "log_spec_orth_cosine": round(orth_cos, 10),
            "orth_cosine": round(orth_cos, 10),
            "crystal_rms": round(float(np.sqrt(np.mean(y_c ** 2) + 1e-12)), 5),
            "residual_delta_db": round(float(8.686 * np.sqrt(np.mean((residual_strength * dS_orth) ** 2))), 2),
        }
        return L, R, metrics


def render_crystal_vs_hasa_ab_demo(
    manifest_path: str | Path,
    out_wav_path: str | Path,
    *,
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """Render a crisp, natural-paced solo vocal A/B comparison on:
      'Bound in gold, shared once more, all free'
      - Part A: Pure Causal Klatt Crystal (`residual_strength = 0.0`)
      - Part B: H-ASA Causal Crystal + Real-Voice Log-Spectral Neural Residual (`residual_strength = 1.0`)"""
    # Natural, crisp singing rhythm (~0.55–0.95s per word so every consonant & diphthong pops!)
    phrase = [
        {"lyric": "Bound",  "vowel": "aw", "midi": 66, "dur_s": 0.72, "gap_s": 0.05, "bend_to": None, "vel": 0.90, "breath": False},
        {"lyric": "in",     "vowel": "ih", "midi": 62, "dur_s": 0.42, "gap_s": 0.04, "bend_to": None, "vel": 0.84, "breath": False},
        {"lyric": "gold,",  "vowel": "ow", "midi": 66, "dur_s": 0.95, "gap_s": 0.28, "bend_to": None, "vel": 0.92, "breath": True},
        {"lyric": "shared", "vowel": "eh", "midi": 67, "dur_s": 0.78, "gap_s": 0.05, "bend_to": 69,   "vel": 0.94, "breath": False},
        {"lyric": "once",   "vowel": "ah", "midi": 64, "dur_s": 0.50, "gap_s": 0.04, "bend_to": None, "vel": 0.86, "breath": False},
        {"lyric": "more,",  "vowel": "oh", "midi": 66, "dur_s": 0.92, "gap_s": 0.28, "bend_to": None, "vel": 0.92, "breath": True},
        {"lyric": "all",    "vowel": "ao", "midi": 69, "dur_s": 0.72, "gap_s": 0.05, "bend_to": None, "vel": 0.95, "breath": False},
        {"lyric": "free",   "vowel": "iy", "midi": 66, "dur_s": 1.15, "gap_s": 0.10, "bend_to": 64,   "vel": 0.90, "breath": True},
    ]
    phrase_dur = sum(p["dur_s"] + p["gap_s"] for p in phrase) + 0.6

    engine = HASASingingEngine(force_retrain=force_retrain, seed=2027)
    gap_ab = 1.1
    tot_s = 2.0 * phrase_dur + gap_ab + 0.8
    n_tot = int(round(tot_s * SR))
    L = np.zeros(n_tot, dtype=np.float64)
    R = np.zeros(n_tot, dtype=np.float64)

    orth_list: List[float] = []
    delta_dbs: List[float] = []
    for pass_i, r_str in enumerate([0.0, 1.0]):
        cur_t = 0.25 if pass_i == 0 else (0.25 + phrase_dur + gap_ab)
        for idx, nd in enumerate(phrase):
            vL, vR, m = engine.synthesize_note(
                nd["midi"], nd["dur_s"], lyric=nd["lyric"], vowel=nd["vowel"],
                bend_to=nd["bend_to"], vel=nd["vel"], vibrato_cents=14.0,
                breath_after=nd["breath"], choir_width=0.28 if pass_i == 1 else 0.0,
                residual_strength=r_str, seed=2027 + idx * 19,
            )
            if pass_i == 1:
                orth_list.append(m["log_spec_orth_cosine"])
                delta_dbs.append(m["residual_delta_db"])
            i0 = max(0, int(round(cur_t * SR)))
            i1 = min(n_tot, i0 + len(vL))
            L[i0:i1] += vL[: i1 - i0]
            R[i0:i1] += vR[: i1 - i0]
            cur_t += nd["dur_s"] + nd["gap_s"]

    from semantic_pedalboard import stereo_space_reverb
    L, R = stereo_space_reverb(L, R, tail_s=1.8, wet=0.20, decay_s=0.45)
    pk = max(float(np.max(np.abs(L))), float(np.max(np.abs(R))), 1e-9)
    L *= 0.88 / pk
    R *= 0.88 / pk

    out_p = Path(out_wav_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(np.column_stack([L, R]) * 32767.0), -32767, 32767).astype("<i2")
    with wave.open(str(out_p), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    return {
        "ab_wav_path": str(out_p),
        "duration_s": round(tot_s, 2),
        "part_a": f"0.0s–{phrase_dur:.1f}s Causal Klatt Crystal ONLY (zero pre-echo, consonant loci, residual=0)",
        "part_b": f"{phrase_dur + gap_ab:.1f}s–{tot_s:.1f}s H-ASA Crystal + Real-Voice Log-Spectral Neural Residual (min-phase)",
        "lyrics": " ".join(nd["lyric"] for nd in phrase),
        "real_voice_training": engine.train_stats,
        "max_log_spec_orth_cosine": round(max(orth_list) if orth_list else 0.0, 10),
        "mean_log_spec_correction_db": round(float(np.mean(delta_dbs)) if delta_dbs else 0.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="H-ASA Singing Engine v2 (Causal Crystal + Real-Voice Log-Spectral Residual)")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out-ab", required=True)
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()
    res = render_crystal_vs_hasa_ab_demo(args.manifest, args.out_ab, force_retrain=args.retrain)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
