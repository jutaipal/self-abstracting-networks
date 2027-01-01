"""Semantic Pedalboard for HyperTone Studio — Maps `san.visionary.SemanticComposer`
blueprints (cross-domain concepts, Masterpiece Vector, Inspiration Vector, duration &
credit directives) onto studio-grade stereo 44.1 kHz audio pedals & multi-movement renders.

Strictly keeps DSP/audio synthesis inside HyperTone Studio (`signed_recursive_autoseed`)
so `san.visionary` remains 100% lightweight, domain-neutral, and decoupled.

Usage (CLI):
    python3 signed_recursive_autoseed/semantic_pedalboard.py \
        --instruction "Compose your first masterpiece, ..." \
        --out signed_recursive_autoseed/results/information_wants_to_be_free.wav

Usage (Python / HyperTone Studio Server):
    from signed_recursive_autoseed.semantic_pedalboard import render_semantic_pedal_track
    meta = render_semantic_pedal_track(instruction, out_wav_path)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SR = 44100


# ==============================================================================
# 1. OPTIONAL IMPORT OF `san.visionary.SemanticComposer` (DECOUPLED BRIDGE)
# ==============================================================================
def _load_semantic_composer():
    try:
        from san.visionary import SemanticComposer
        return SemanticComposer
    except Exception:
        # Check sibling SAN worktree if running from HyperTone Studio checkout
        candidates = [
            Path(__file__).resolve().parents[2] / "san-unified-api-wt",
            Path(__file__).resolve().parents[1],
        ]
        for cand in candidates:
            if (cand / "san" / "visionary" / "semantic_composer.py").exists():
                if str(cand) not in sys.path:
                    sys.path.insert(0, str(cand))
                try:
                    from san.visionary import SemanticComposer
                    return SemanticComposer
                except Exception:
                    pass
    return None


@dataclass
class PedalState:
    """DSP pedal intensities extracted from a `SemanticComposer` blueprint."""
    title: str
    max_duration_s: float
    credits: List[str]
    mode: str
    masterpiece_vector: float        # [0, 1] dynamic contrast + liberation arc intensity
    autoseed_pedal: float            # [0, 1] 4-note recursive seed motif & reversible mutations
    hypersphere_pedal: float         # [0, 1] 3-shard orbiting stereo shell around hollow center
    hasa_wake_sleep_pedal: float     # [0, 1] Wake expansion -> Sleep compression arc
    dnb_break_pedal: float           # [0, 1] 171 BPM orthogonal breakbeat over half-time sub
    pointillism_pedal: float         # [0, 1] stereo klangfarbenmelodie staccato flecks
    poetry_caesura_pedal: float      # [0, 1] breathing pauses + climactic air-gap caesura
    guitar_overdrive: float          # [0, 1] 12AX7 singing lead & power-chord grit
    orthogonality_score: float
    has_formal_guarantee: bool
    blueprint_dict: Dict[str, Any]


def blueprint_to_pedals(instruction: str, *, max_duration_override: Optional[float] = None) -> PedalState:
    """Run `SemanticComposer.compose(instruction)` and project its 7D vector & concepts
    onto concrete audio pedals."""
    SC = _load_semantic_composer()
    if SC is not None:
        bp = SC().compose(instruction)
        bd = bp.to_dict()
        title = bp.title or "Semantic Pedal Composition"
        max_dur = float(max_duration_override or bp.max_duration_s or 108.0)
        credits = list(bp.credits)
        mode = str(bp.mode)
        inj = set(c.name for c in bp.injected_concepts)
        if bp.base_concept is not None:
            inj.add(bp.base_concept.name)
        insp_names = {n for n, _ in bp.inspiration_associations}
        all_names = inj | insp_names
        mp_flag = bool(bp.masterpiece_vector_applied)
        tv = bp.target_vector_7d or [0.0] * 7
        orth = float(bp.orthogonality_score)
        guar = bool(bp.has_formal_guarantee)
    else:
        low = instruction.lower()
        title = "Information wants to be free" if "information wants to be free" in low else "Semantic Pedal Composition"
        max_dur = float(max_duration_override or 120.0)
        credits = [
            c for c, k in [
                ("Autoseed", "autoseed"),
                ("Hierarchical Self Abstractors", "hierarchical"),
                ("Splintered Hyperspheres", "splintered"),
            ] if k in low
        ]
        mode = "vector_compose"
        all_names = {"gary_moore_solo", "autoseed", "hierarchical_self_abstractor", "splintered_hyperspheres", "drum_and_bass", "pointillism", "poetry"}
        mp_flag = "masterpiece" in low
        tv = [-1.0, -0.35, -1.0, -0.65, -0.13, 0.21, 0.96]
        orth = 0.63
        guar = False
        bd = {
            "instruction": instruction,
            "title": title,
            "max_duration_s": max_dur,
            "credits": credits,
            "mode": mode,
            "has_formal_guarantee": False,
        }

    tension_axis = max(0.0, min(1.0, 0.5 * (tv[6] + 1.0))) if len(tv) >= 7 else 0.85
    sync_axis = max(0.0, min(1.0, 0.5 * (tv[5] + 1.0))) if len(tv) >= 6 else 0.65

    return PedalState(
        title=title,
        max_duration_s=max(30.0, min(max_dur, 180.0)),
        credits=credits,
        mode=mode,
        masterpiece_vector=0.95 if mp_flag else 0.50,
        autoseed_pedal=0.92 if "autoseed" in all_names else 0.45,
        hypersphere_pedal=0.92 if "splintered_hyperspheres" in all_names else 0.35,
        hasa_wake_sleep_pedal=0.95 if "hierarchical_self_abstractor" in all_names else 0.60,
        dnb_break_pedal=0.82 if "drum_and_bass" in all_names else 0.30 * sync_axis,
        pointillism_pedal=0.85 if "pointillism" in all_names else 0.25,
        poetry_caesura_pedal=0.88 if "poetry" in all_names else 0.40,
        guitar_overdrive=0.85 if ("gary_moore_solo" in all_names or "yngwie_malmsteen" in all_names or mp_flag) else 0.55 * tension_axis,
        orthogonality_score=orth,
        has_formal_guarantee=guar,
        blueprint_dict=bd,
    )


# ==============================================================================
# 2. PHYSICAL-MODELING & STUDIO DSP PRIMITIVES (PURE NUMPY — ZERO BLOAT!)
# ==============================================================================
def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((float(m) - 69.0) / 12.0))


def fft_filter(
    x: np.ndarray,
    *,
    hp_hz: Optional[float] = None,
    lp_hz: Optional[float] = None,
    notch_hz: Optional[float] = None,
    notch_depth: float = 0.0,
    notch_bw_oct: float = 0.5,
    order: int = 2,
) -> np.ndarray:
    n = len(x)
    if n < 16:
        return x
    f = np.fft.rfftfreq(n, 1.0 / SR)
    H = np.ones_like(f)
    if hp_hz is not None and hp_hz > 1.0:
        H *= (f ** (2 * order)) / (f ** (2 * order) + hp_hz ** (2 * order) + 1e-18)
    if lp_hz is not None and lp_hz < 0.49 * SR:
        H *= 1.0 / np.sqrt(1.0 + (f / lp_hz) ** (2 * order))
    if notch_hz is not None and notch_depth > 0.0:
        H *= 1.0 - notch_depth * np.exp(-0.5 * ((np.log2(np.maximum(f, 15.0) / notch_hz)) / notch_bw_oct) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * H, n=n)


def cabinet_ir_eq(
    x: np.ndarray,
    *,
    lp_hz: float = 3650.0,
    hp_hz: float = 115.0,
    mid_hz: float = 920.0,
    mid_boost: float = 1.48,
    pres_hz: float = 2500.0,
    pres_boost: float = 1.24,
) -> np.ndarray:
    """Warm 4x12 Celestion guitar speaker cabinet curve with anti-mud dip at 420 Hz."""
    n = len(x)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    hp = (f ** 2) / (f ** 2 + hp_hz ** 2 + 1e-12)
    lp = 1.0 / (1.0 + (f / lp_hz) ** 4)
    mid = 1.0 + (mid_boost - 1.0) * np.exp(-0.5 * ((np.log2(np.maximum(f, 20.0) / mid_hz)) / 0.65) ** 2)
    pres = 1.0 + (pres_boost - 1.0) * np.exp(-0.5 * ((np.log2(np.maximum(f, 20.0) / pres_hz)) / 0.45) ** 2)
    notch = 1.0 - 0.22 * np.exp(-0.5 * ((np.log2(np.maximum(f, 20.0) / 420.0)) / 0.38) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * (hp * lp * mid * pres * notch), n=n)


def ks_plucked_string(
    midi_note: float,
    dur_s: float,
    *,
    brightness: float = 0.72,
    damp: float = 0.9968,
    pick_pos: float = 0.20,
    palm_mute: bool = False,
    seed: int = 1,
) -> np.ndarray:
    """Vectorized physical-modeling extended Karplus-Strong plucked guitar string."""
    n = max(int(dur_s * SR), 128)
    f0 = midi_to_hz(midi_note)
    L = max(int(round(SR / f0)), 8)
    rng = np.random.default_rng(seed)

    exc = rng.normal(0.0, 1.0, L)
    for k in range(1, L):
        exc[k] = brightness * exc[k] + (1.0 - brightness) * exc[k - 1]
    comb_d = max(1, int(round(pick_pos * L)))
    if comb_d < L:
        exc[comb_d:] -= 0.76 * exc[:-comb_d]
    exc -= float(np.mean(exc))
    exc /= float(np.max(np.abs(exc))) + 1e-9

    if palm_mute:
        damp = min(damp, 0.970)
        lp_a = 0.30
    else:
        lp_a = 0.52 if brightness > 0.62 else 0.40

    out = np.zeros(n, dtype=np.float64)
    out[: min(L, n)] = exc[: min(L, n)]
    cur = exc.copy()
    pos = L
    while pos < n:
        shifted = np.empty_like(cur)
        shifted[0] = cur[-1]
        shifted[1:] = cur[:-1]
        cur = damp * (lp_a * cur + (1.0 - lp_a) * shifted)
        take = min(L, n - pos)
        out[pos : pos + take] = cur[:take]
        pos += take

    rel = min(int(0.035 * SR), n // 4)
    if rel > 2:
        out[-rel:] *= np.linspace(1.0, 0.0, rel)
    return out


def synth_acoustic_autoseed_note(
    midi_note: float,
    dur_s: float,
    *,
    vel: float = 0.85,
    harmonic_shimmer: float = 0.25,
    seed: int = 1,
) -> np.ndarray:
    """Warm nylon/steel-string acoustic guitar pluck blended with pure octave harmonic shimmer."""
    ks = ks_plucked_string(midi_note, dur_s, brightness=0.62, damp=0.9972, pick_pos=0.26, seed=seed)
    n = len(ks)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)
    # Warm wooden body resonance + gentle glass overtone
    body = (
        0.35 * np.sin(2.0 * np.pi * f0 * t) * np.exp(-t * 1.45)
        + harmonic_shimmer * 0.22 * np.sin(4.0 * np.pi * f0 * t) * np.exp(-t * 2.6)
    )
    atk = np.minimum(1.0, t / 0.005)
    sig = (0.78 * ks + body) * atk
    return vel * fft_filter(sig, hp_hz=95.0, lp_hz=5200.0, order=2)


def synth_singing_lead_guitar(
    midi_start: float,
    dur_s: float,
    *,
    midi_bend_to: Optional[float] = None,
    bend_delay_s: float = 0.05,
    bend_time_s: float = 0.22,
    vib_depth_semi: float = 0.28,
    vib_rate_hz: float = 5.2,
    vib_delay_s: float = 0.16,
    drive: float = 6.2,
    gain: float = 1.0,
    seed: int = 1,
) -> np.ndarray:
    """Hybrid Karplus-Strong pick transient + continuous pitch-bending string + 12AX7 tube saturation."""
    n = max(int(dur_s * SR), 96)
    t = np.arange(n, dtype=np.float64) / SR

    ks_atk = ks_plucked_string(
        midi_start, min(dur_s, 0.16), brightness=0.78, damp=0.992, pick_pos=0.20, seed=seed
    )
    atk_full = np.zeros(n, dtype=np.float64)
    klen = min(n, len(ks_atk))
    atk_full[:klen] = ks_atk[:klen] * np.exp(-t[:klen] / 0.062)

    pitch = np.full(n, float(midi_start), dtype=np.float64)
    if midi_bend_to is not None and abs(midi_bend_to - midi_start) > 1e-4:
        u = np.clip((t - bend_delay_s) / max(bend_time_s, 0.025), 0.0, 1.0)
        pitch = pitch + (midi_bend_to - midi_start) * (u * u * (3.0 - 2.0 * u))
    if vib_depth_semi > 0.0 and dur_s > vib_delay_s:
        ve = np.clip((t - vib_delay_s) / 0.22, 0.0, 1.0) ** 2
        pitch = pitch + vib_depth_semi * ve * np.sin(2.0 * np.pi * vib_rate_hz * t)

    freq = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(freq) / SR

    body = np.zeros(n, dtype=np.float64)
    p_ratio = 0.21
    for k in range(1, 10):
        comb_w = abs(math.sin(k * math.pi * p_ratio)) / (k ** 1.08)
        h_env = np.exp(-t * (0.24 * (k - 1) + 0.36))
        body += comb_w * h_env * np.sin(k * phase + 0.22 * k)

    if dur_s > 0.75 and drive >= 5.0:
        fb_env = np.clip((t - 0.50) / 0.85, 0.0, 1.0) ** 2
        body += 0.28 * fb_env * np.sin(2.0 * phase)

    env = np.minimum(1.0, t / 0.006) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.032))
    raw = (0.72 * atk_full + 0.94 * body) * env

    st1 = np.tanh(drive * (raw + 0.12 * raw * raw))
    st2 = np.tanh(1.55 * (st1 - 0.07 * st1 * st1))
    return gain * st2


def synth_bowed_cello(
    midi_start: float,
    dur_s: float,
    *,
    midi_bend_to: Optional[float] = None,
    bend_delay_s: float = 0.04,
    bend_time_s: float = 0.24,
    vib_depth_semi: float = 0.24,
    vib_rate_hz: float = 5.1,
    vib_delay_s: float = 0.18,
    bow_pressure: float = 0.78,
    gain: float = 1.0,
    seed: int = 1,
) -> np.ndarray:
    """Expressive physical-modeling bowed solo cello:
      - Continuous Helmholtz slip-stick bowed string harmonic series (warm 1/k^1.22 rolloff),
      - Authentic wooden cello body formant resonances (A0 ~92 Hz, B1- ~185 Hz, B1+ ~275 Hz, bridge hill ~780 Hz),
      - Subtle rosin bow-hair friction transient on attack & smooth portamento + human vibrato!"""
    n = max(int(dur_s * SR), 128)
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)

    # Smooth cello portamento / expressive pitch slide + warm lyrical vibrato
    pitch = np.full(n, float(midi_start), dtype=np.float64)
    if midi_bend_to is not None and abs(midi_bend_to - midi_start) > 1e-4:
        u = np.clip((t - bend_delay_s) / max(bend_time_s, 0.04), 0.0, 1.0)
        pitch = pitch + (midi_bend_to - midi_start) * (u * u * (3.0 - 2.0 * u))
    if vib_depth_semi > 0.0 and dur_s > vib_delay_s:
        ve = np.clip((t - vib_delay_s) / 0.28, 0.0, 1.0) ** 1.7
        # Natural subtle vibrato rate drift (sounds human, never robotic LFO!)
        vib_ph = 2.0 * np.pi * (vib_rate_hz * t + 0.12 * np.sin(1.7 * t))
        pitch = pitch + vib_depth_semi * ve * np.sin(vib_ph)

    freq = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(freq) / SR

    # Bowed Helmholtz slip-stick excitation (rich odd+even harmonics with realistic bow-contact point notch)
    bow_ratio = 0.125  # ~1/8 string length from bridge (warm concert solo position!)
    body = np.zeros(n, dtype=np.float64)
    # Bow swells dynamically across the note (espressivo crescendo -> gentle taper!)
    swell_curve = 0.72 + 0.28 * np.sin(np.pi * np.clip(t / max(dur_s, 0.12), 0.0, 1.0))
    for k in range(1, 14):
        if k * float(np.max(freq)) > 9500.0:
            break
        comb_w = max(0.18, abs(math.sin(k * math.pi * bow_ratio)) / 0.38)
        w = comb_w / (k ** (1.18 - 0.16 * bow_pressure))
        # Higher harmonics bloom slightly slower as bow catches the string
        h_atk = np.minimum(1.0, t / (0.045 + 0.012 * k))
        body += w * h_atk * np.sin(k * phase + 0.18 * k)

    # Subtle bow-hair rosin transient (band-passed noise strictly on bow catch & sustain)
    rosin = fft_filter(rng.normal(0.0, 1.0, n), hp_hz=1200.0, lp_hz=4200.0, order=2)
    rosin_env = 0.11 * np.exp(-t / 0.055) + 0.022 * swell_curve
    raw = body * swell_curve + bow_pressure * rosin * rosin_env

    # Apply realistic Stradivari/Montagnana cello wooden body formant filter in FFT domain!
    f = np.fft.rfftfreq(n, 1.0 / SR)
    f_safe = np.maximum(f, 20.0)
    hp = (f ** 2) / (f ** 2 + 58.0 ** 2 + 1e-12)
    lp = 1.0 / (1.0 + (f / (3600.0 + 900.0 * bow_pressure)) ** 4)
    a0 = 1.0 + 0.55 * np.exp(-0.5 * ((np.log2(f_safe / 95.0)) / 0.32) ** 2)
    b1m = 1.0 + 0.65 * np.exp(-0.5 * ((np.log2(f_safe / 185.0)) / 0.34) ** 2)
    b1p = 1.0 + 0.52 * np.exp(-0.5 * ((np.log2(f_safe / 285.0)) / 0.36) ** 2)
    bridge = 1.0 + 0.58 * np.exp(-0.5 * ((np.log2(f_safe / 780.0)) / 0.55) ** 2)
    air = 1.0 + 0.25 * np.exp(-0.5 * ((np.log2(f_safe / 2200.0)) / 0.48) ** 2)
    shaped = np.fft.irfft(np.fft.rfft(raw) * (hp * lp * a0 * b1m * b1p * bridge * air), n=n)

    # Smooth legato bow envelope (zero sharp pick click!)
    atk_s = min(0.085, 0.26 * dur_s)
    rel_s = min(0.14, 0.28 * dur_s)
    env = np.minimum(1.0, t / max(atk_s, 0.015)) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / max(rel_s, 0.02)))
    sig = np.tanh(1.18 * shaped * env)
    return gain * 0.72 * sig


def synth_chamber_strings_ostinato(
    root_midi: float, dur_s: float, *, spiccato: bool = False, intensity: float = 0.75, seed: int = 1
) -> np.ndarray:
    """Red-Plenty chamber cello+viola ensemble chord (Root + 5th + Octave) carved cleanly
    around the solo cello vocal pocket so the soloist NEVER gets buried!"""
    n = max(int(dur_s * SR), 128)
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    # 3 voices with subtle ensemble chorus detuning
    for idx, off in enumerate((0.0, 7.0, 12.0)):
        f0 = midi_to_hz(root_midi + off)
        for det in (0.9975, 1.0, 1.0026):
            ph = 2.0 * np.pi * f0 * det * t + 0.6 * idx
            sig += (0.55 if idx < 2 else 0.36) * (
                np.sin(ph)
                + 0.42 * np.sin(2.0 * ph)
                + 0.22 * np.sin(3.0 * ph)
                + 0.11 * np.sin(4.0 * ph)
                + 0.05 * np.sin(5.0 * ph)
            )
    if spiccato:
        env = np.minimum(1.0, t / 0.022) * np.exp(-t * 5.2) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.03))
    else:
        env = np.minimum(1.0, t / 0.09) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.12))
    # Red Plenty spectral pocket carving: gentle dip at 340-750 Hz so solo cello sings right through!
    shaped = fft_filter(sig * env * 0.15 * intensity, hp_hz=125.0, lp_hz=3100.0, notch_hz=520.0, notch_depth=0.34, notch_bw_oct=0.65)
    return np.tanh(1.15 * shaped)


def synth_power_chord(
    root_midi: float, dur_s: float, *, palm_mute: bool = False, drive: float = 7.2, seed: int = 1
) -> np.ndarray:
    """3-string Karplus-Strong guitar power chord with realistic 6ms strum spread."""
    s1 = ks_plucked_string(root_midi, dur_s, brightness=0.80, palm_mute=palm_mute, pick_pos=0.16, seed=seed)
    s2 = ks_plucked_string(root_midi + 7.0, dur_s, brightness=0.78, palm_mute=palm_mute, pick_pos=0.18, seed=seed + 13)
    s3 = ks_plucked_string(root_midi + 12.0, dur_s, brightness=0.74, palm_mute=palm_mute, pick_pos=0.20, seed=seed + 29)
    d1, d2 = int(0.006 * SR), int(0.012 * SR)
    mix = s1.copy()
    if d1 < len(mix):
        mix[d1:] += 0.82 * s2[:-d1]
    if d2 < len(mix):
        mix[d2:] += 0.56 * s3[:-d2]
    st1 = np.tanh(drive * (mix + 0.10 * mix * mix))
    return np.tanh(1.4 * st1)


def synth_crystal_bell(midi_note: float, dur_s: float, *, vel: float = 0.70, glassy: float = 0.30) -> np.ndarray:
    """Pure Just-Intonation crystal bell / vibraphone (Pointillism + Splintered Hypersphere shards)."""
    n = max(int(dur_s * SR), 128)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)
    sig = (
        0.72 * np.sin(2.0 * np.pi * f0 * t) * np.exp(-t * 1.85)
        + 0.24 * np.sin(4.0 * np.pi * f0 * t) * np.exp(-t * 3.8)
        + 0.10 * np.sin(6.0 * np.pi * f0 * t) * np.exp(-t * 6.5)
        + glassy * 0.12 * np.sin(2.0 * np.pi * f0 * 2.756 * t) * np.exp(-t * 11.0)
    )
    atk = np.minimum(1.0, t / 0.005)
    rel = np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.04))
    return vel * sig * atk * rel


def synth_hypersphere_pad(
    midi_notes: List[int],
    dur_s: float,
    *,
    swell: float = 1.0,
    bright: float = 0.55,
    orbit_hz: float = 0.16,
    phase0: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warm, spacious cathedral-analog pad with gentle stereo orbital motion and hollow low-mid center."""
    n = max(int(dur_s * SR), 256)
    t = np.arange(n, dtype=np.float64) / SR
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)

    env = np.minimum(1.0, t / 0.38) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.55))
    orbit = np.sin(2.0 * np.pi * orbit_hz * t + phase0)
    for idx, mn in enumerate(midi_notes):
        f0 = midi_to_hz(mn)
        v = np.zeros(n, dtype=np.float64)
        for det, w in ((0.9982, 0.38), (1.0, 0.52), (1.0018, 0.38)):
            ph = 2.0 * np.pi * f0 * det * t + 0.7 * idx
            v += w * (
                np.sin(ph)
                + (0.36 + 0.28 * bright) * np.sin(2.0 * ph)
                + (0.14 + 0.16 * bright) * np.sin(3.0 * ph)
                + (0.06 + 0.12 * bright) * np.sin(4.0 * ph)
            )
        pan_val = np.clip(0.42 * math.cos(idx * 1.45) + 0.28 * orbit, -0.88, 0.88)
        ang = (pan_val + 1.0) * 0.25 * math.pi
        L += v * np.cos(ang)
        R += v * np.sin(ang)

    scale = 0.095 * swell / max(len(midi_notes), 1)
    L = fft_filter(L * env * scale, hp_hz=110.0, lp_hz=2600.0 + 2200.0 * bright, notch_hz=450.0, notch_depth=0.28)
    R = fft_filter(R * env * scale, hp_hz=110.0, lp_hz=2600.0 + 2200.0 * bright, notch_hz=450.0, notch_depth=0.28)
    return L, R


def synth_sub_bass(midi_note: float, dur_s: float, *, vel: float = 0.85, warmth: float = 0.22) -> np.ndarray:
    """Clean, deep half-time sub-bass (sine fundamental + subtle warm 2nd harmonic)."""
    n = max(int(dur_s * SR), 128)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)
    sig = np.sin(2.0 * np.pi * f0 * t) + warmth * np.sin(4.0 * np.pi * f0 * t) * np.exp(-t * 2.2)
    env = np.minimum(1.0, t / 0.018) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.065))
    return 0.42 * vel * np.tanh(1.15 * sig) * env


def synth_drum(kind: str, *, vel: float = 0.80, seed: int = 1) -> np.ndarray:
    """Tight studio percussion for orthogonal 171 BPM breakbeat + half-time pulse."""
    rng = np.random.default_rng(seed)
    if kind == "kick":
        n = int(0.24 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        f = 44.0 + 108.0 * np.exp(-t * 36.0)
        body = np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11.5)
        click = fft_filter(rng.normal(0, 1, n), hp_hz=1400.0, lp_hz=4200.0) * np.exp(-t * 140.0)
        return 0.56 * vel * np.tanh(1.35 * (body + 0.16 * click))
    if kind == "snare":
        n = int(0.18 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        tone = np.sin(2.0 * np.pi * (195.0 + 85.0 * np.exp(-t * 48.0)) * t) * np.exp(-t * 22.0)
        wire = fft_filter(rng.normal(0, 1, n), hp_hz=1350.0, lp_hz=7600.0) * np.exp(-t * 18.0)
        return 0.40 * vel * np.tanh(1.25 * (0.50 * tone + 0.70 * wire))
    if kind == "ghost_snare":
        n = int(0.085 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        wire = fft_filter(rng.normal(0, 1, n), hp_hz=1800.0, lp_hz=7800.0) * np.exp(-t * 38.0)
        return 0.22 * vel * wire
    if kind == "rim":
        n = int(0.055 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        sig = np.sin(2.0 * np.pi * 1580.0 * t) + 0.55 * rng.normal(0, 1, n)
        return 0.26 * vel * fft_filter(sig, hp_hz=1100.0, lp_hz=3600.0) * np.exp(-t * 62.0)
    if kind == "crash":
        n = int(1.65 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        nz = fft_filter(rng.normal(0, 1, n), hp_hz=3800.0, lp_hz=11500.0)
        shimmer = 1.0 + 0.14 * np.sin(2.0 * np.pi * 6.5 * t)
        return 0.18 * vel * nz * shimmer * np.minimum(1.0, t / 0.008) * np.exp(-t * 2.1)
    # hi-hat (tight DnB tick)
    n = int(0.055 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    nz = fft_filter(rng.normal(0, 1, n), hp_hz=6400.0, lp_hz=13000.0)
    return 0.14 * vel * nz * np.exp(-t * 58.0)


def stereo_space_reverb(
    l_in: np.ndarray, r_in: np.ndarray, *, tail_s: float = 2.6, wet: float = 0.28, decay_s: float = 0.68
) -> Tuple[np.ndarray, np.ndarray]:
    """Silky FFT stereo concert-hall / cathedral impulse response reverb (warm, zero metallic ring)."""
    n = len(l_in)
    ir_len = int(tail_s * SR)
    rng = np.random.default_rng(2027)
    t_ir = np.arange(ir_len, dtype=np.float64) / SR
    env = np.exp(-t_ir / decay_s) * (1.0 - np.exp(-t_ir / 0.022))

    ir_l = fft_filter(rng.normal(0, 1, ir_len) * env, hp_hz=190.0, lp_hz=4400.0, order=2)
    ir_r = fft_filter(rng.normal(0, 1, ir_len) * env, hp_hz=190.0, lp_hz=4400.0, order=2)
    # Add crisp early architectural reflections
    for d_s, g in [(0.023, 0.34), (0.041, 0.25), (0.067, 0.18), (0.103, 0.12)]:
        idx = int(d_s * SR)
        if idx < ir_len:
            ir_l[idx] += g
        idx2 = int((d_s + 0.0045) * SR)
        if idx2 < ir_len:
            ir_r[idx2] += g

    ir_l /= np.sqrt(float(np.sum(ir_l ** 2)) + 1e-12)
    ir_r /= np.sqrt(float(np.sum(ir_r ** 2)) + 1e-12)

    fft_n = 1 << int(math.ceil(math.log2(n + ir_len)))
    L_f = np.fft.rfft(l_in, fft_n)
    R_f = np.fft.rfft(r_in, fft_n)
    wet_l = np.fft.irfft(L_f * np.fft.rfft(ir_l, fft_n), fft_n)[:n]
    wet_r = np.fft.irfft(R_f * np.fft.rfft(ir_r, fft_n), fft_n)[:n]
    # Gentle cross-feed for lush stereo width
    out_l = l_in + wet * (0.78 * wet_l + 0.22 * wet_r)
    out_r = r_in + wet * (0.78 * wet_r + 0.22 * wet_l)
    return out_l, out_r


class StereoBus:
    def __init__(self, n_samples: int):
        self.n = n_samples
        self.L = np.zeros(n_samples, dtype=np.float64)
        self.R = np.zeros(n_samples, dtype=np.float64)

    def add_mono(self, sig: np.ndarray, start_s: float, *, pan: float = 0.0, gain: float = 1.0) -> None:
        i0 = int(round(start_s * SR))
        if i0 < 0 or i0 >= self.n:
            return
        i1 = min(self.n, i0 + len(sig))
        seg = sig[: i1 - i0] * gain
        ang = (max(-1.0, min(1.0, pan)) + 1.0) * 0.25 * math.pi
        self.L[i0:i1] += seg * math.cos(ang)
        self.R[i0:i1] += seg * math.sin(ang)

    def add_stereo(self, l_sig: np.ndarray, r_sig: np.ndarray, start_s: float, *, gain: float = 1.0) -> None:
        i0 = int(round(start_s * SR))
        if i0 < 0 or i0 >= self.n:
            return
        i1 = min(self.n, i0 + len(l_sig))
        self.L[i0:i1] += l_sig[: i1 - i0] * gain
        self.R[i0:i1] += r_sig[: i1 - i0] * gain


def _rms_dbfs(L: np.ndarray, R: np.ndarray, t0: float, t1: float) -> float:
    i0 = max(0, int(round(t0 * SR)))
    i1 = min(len(L), int(round(t1 * SR)))
    if i1 <= i0:
        return -90.0
    p = 0.5 * (float(np.mean(L[i0:i1] ** 2)) + float(np.mean(R[i0:i1] ** 2)))
    return float(10.0 * math.log10(max(p, 1e-12)))


def _envelope_orthogonality(a: np.ndarray, b: np.ndarray, win_ms: float = 60.0) -> float:
    """Compute temporal non-overlap `1 - cos(|env_a|, |env_b|)` between two tracks."""
    step = max(1, int(win_ms * 1e-3 * SR))
    m = min(len(a), len(b)) // step
    if m < 4:
        return 0.0
    ea = np.sqrt(np.mean(a[: m * step].reshape(m, step) ** 2, axis=1))
    eb = np.sqrt(np.mean(b[: m * step].reshape(m, step) ** 2, axis=1))
    na = float(np.linalg.norm(ea))
    nb = float(np.linalg.norm(eb))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return float(1.0 - float(np.dot(ea, eb)) / (na * nb))


# ==============================================================================
# 3. MASTERPIECE COMPOSER: "INFORMATION WANTS TO BE FREE" (<= 120s)
# ==============================================================================
def render_semantic_pedal_track(
    instruction: str,
    out_wav_path: str | Path,
    *,
    max_duration_override: Optional[float] = None,
    lead_instrument: str = "guitar",
    seed: int = 2027,
) -> Dict[str, Any]:
    """Compose and render a complete, multi-movement stereo 44.1 kHz WAV driven by
    `SemanticComposer` + `SemanticPedalboard`.

    Supports 3 lead modes:
      - `guitar`: Karplus-Strong + 12AX7 tube electric guitar lead + power chords
      - `cello`: physical-modeling bowed solo cello + Red-Plenty chamber-string ensemble
      - `cello_original`: keeps the full original rock/electronic arrangement & power-chord/DnB drive,
        swapping ONLY the solo lead to a passionate high-presence concert/amplified solo cello
        with Kintsugi golden-seam micro-rubato and harmonic seam highlights!"""
    pedals = blueprint_to_pedals(instruction, max_duration_override=max_duration_override)
    voice = str(lead_instrument or "guitar").strip().lower()
    if "cello" in instruction.lower() and voice == "guitar":
        voice = "cello_original" if "original" in instruction.lower() else "cello"
    is_cello_chamber = (voice == "cello")
    is_cello_orig = (voice == "cello_original")
    is_any_cello = is_cello_chamber or is_cello_orig
    is_cello = is_cello_chamber  # controls chamber-vs-power-chord backing!
    kintsugi_on = ("kintsugi" in instruction.lower()) or is_cello_orig

    # Target duration strictly <= pedals.max_duration_s (aim ~108s for 120s cap!)
    target_cap = min(pedals.max_duration_s, 120.0)
    time_scale = min(1.0, (target_cap - 4.0) / 104.0)
    total_s = min(target_cap - 0.5, 107.8 * time_scale + 2.5)
    n_tot = int(round(total_s * SR))

    # Dedicated orthogonal buses so we can mix, carve, reverb, and measure true separation!
    bus_acoustic = StereoBus(n_tot)    # Autoseed acoustic pluck + harmonic motif
    bus_shards = StereoBus(n_tot)      # Splintered Hyperspheres orbiting shards + pointillism flecks
    bus_pad = StereoBus(n_tot)         # Cathedral/analog hollow-center harmonic halo
    bus_lead = StereoBus(n_tot)        # Singing lead voice (solo cello OR 12AX7 electric guitar)
    bus_rhythm_g = StereoBus(n_tot)    # Chamber string ostinato (cello mode) OR power chords (guitar mode)
    bus_bass = StereoBus(n_tot)        # Deep half-time sub-bass
    bus_drums = StereoBus(n_tot)       # Orthogonal dual-speed breakbeat + half-time groove

    # --------------------------------------------------------------------------
    # UNIFIED ELASTIC PULSE (ELIMINATES ALL JARRING BPM CLIFFS!)
    # Every movement shares ONE continuous 104 BPM master pulse:
    #   - Movement I   (0..18.5s): half-time intimate feel (8 bars @ 104 BPM)
    #   - Movement II  (18.5..46.2s): orbiting 3-shard pulse (12 bars @ 104 BPM)
    #   - Movement IIIA(46.2..64.6s): Wake expansion + 1.5x (156 BPM) DnB overlay (8 bars @ 104 BPM)
    #   - Volta Air-Gap(64.6..66.9s): 4-beat poetic caesura (F -> F# liberation in cathedral tail!)
    #   - Movement IIIB(66.9..85.4s): D Major / Lydian Climax with 2-bar Sleep taper (8 bars @ 104 BPM)
    #   - Movement IV  (85.4..108s): Sleep Consolidation with gentle organic ritardando (7 bars)
    # --------------------------------------------------------------------------
    b_master = (60.0 / 104.0) * time_scale
    b1 = b_master
    b2 = b_master
    b3 = b_master
    b4 = b_master * 1.06

    t_m1 = 0.0
    t_m2 = t_m1 + 32.0 * b1                # ~18.46s
    t_m3a = t_m2 + 48.0 * b2               # ~46.15s
    t_gap = t_m3a + 32.0 * b3              # ~64.62s
    gap_dur = 4.0 * b_master               # exact 1-bar poetic caesura (stays locked to the pulse!)
    t_m3b = t_gap + gap_dur                # ~66.92s
    t_m4 = t_m3b + 32.0 * b3               # ~85.38s

    def _render_solo_note(
        midi_start: float,
        dur_s: float,
        *,
        midi_bend_to: Optional[float] = None,
        bend_delay_s: float = 0.05,
        bend_time_s: float = 0.22,
        vib_depth_semi: float = 0.26,
        vib_rate_hz: float = 5.2,
        drive: float = 5.5,
        gain: float = 1.0,
        seed_i: int = 1,
    ) -> np.ndarray:
        if is_cello_chamber:
            # Place chamber cello in its warm, resonant concert baritone/tenor register (-12 semitones down)
            m0 = midi_start - 12.0
            m1 = None if midi_bend_to is None else (midi_bend_to - 12.0)
            bp = float(np.clip(0.50 + 0.05 * drive, 0.55, 0.96))
            return synth_bowed_cello(
                m0, dur_s, midi_bend_to=m1, bend_delay_s=bend_delay_s, bend_time_s=bend_time_s,
                vib_depth_semi=vib_depth_semi * 0.85, vib_rate_hz=vib_rate_hz,
                bow_pressure=bp, gain=gain * 1.18, seed=seed_i,
            )
        if is_cello_orig:
            # Original-mix Concert/Amplified Solo Cello: keeps warm cello register in low phrases,
            # soars on the upper A-string (-5 semitones in high climax, never buried!) with subtle
            # warm Class-A tube-mic bite & repeatable Kintsugi bow-rosin expressiveness!
            shift = -12.0 if midi_start < 76 else -7.0
            m0 = midi_start + shift
            m1 = None if midi_bend_to is None else (midi_bend_to + shift)
            bp = float(np.clip(0.66 + 0.05 * drive, 0.68, 1.0))
            raw_c = synth_bowed_cello(
                m0, dur_s, midi_bend_to=m1, bend_delay_s=bend_delay_s + (0.018 if kintsugi_on else 0.0),
                bend_time_s=bend_time_s, vib_depth_semi=vib_depth_semi * 0.92, vib_rate_hz=vib_rate_hz,
                bow_pressure=bp, gain=gain * 1.24, seed=seed_i,
            )
            # Subtle Class-A tube-mic warmth (lets acoustic cello cut right through rock/DnB mix!)
            return np.tanh(1.55 * raw_c) / math.tanh(1.55)
        return synth_singing_lead_guitar(
            midi_start, dur_s, midi_bend_to=midi_bend_to, bend_delay_s=bend_delay_s, bend_time_s=bend_time_s,
            vib_depth_semi=vib_depth_semi, vib_rate_hz=vib_rate_hz, drive=drive, gain=gain, seed=seed_i,
        )

    # ==========================================================================
    # MOVEMENT I — AUTOSEED (0.0s -> ~20.9s): Minimal 4-Note Recursive Seed
    # Seed = [D4(62), F4(65), A4(69), E4(64)] — expands by single-interval mutations!
    # ==========================================================================
    autoseed_bars = [
        # (bar_idx, notes_4, root_bass, pad_chord)
        (0, [62, 65, 69, 64], None, [50, 57, 62]),             # Pure bare Autoseed (Dm add9)
        (1, [62, 65, 69, 64], None, [50, 57, 62]),             # Exact repetition -> establishes Crystal
        (2, [62, 65, 70, 69], 46,   [46, 53, 57, 62]),         # Mutation #1: E4->Bb4->A4 (Bbmaj7)
        (3, [62, 67, 70, 65], 43,   [43, 50, 53, 58]),         # Mutation #2: Gm7 reflection
        (4, [62, 65, 69, 64], 50,   [50, 57, 60, 64]),         # Recursive return + upper octave echo!
        (5, [65, 69, 72, 69], 46,   [46, 53, 57, 60]),         # Branch expands upward (F-A-C-A)
        (6, [67, 70, 74, 72], 43,   [43, 50, 55, 58]),         # Rising branch (Gm9)
        (7, [69, 67, 65, 64], 45,   [45, 52, 55, 61]),         # Dominant A7sus4 -> A7 cadence breath
    ]
    p_auto = pedals.autoseed_pedal
    p_pt = pedals.pointillism_pedal

    for bar_i, motif, bass_m, pad_ch in autoseed_bars:
        bt = t_m1 + bar_i * 4.0 * b1
        # Slow breathing pad beneath (enters ultra-soft, blooms by Bar 4)
        pad_sw = 0.22 + 0.06 * bar_i
        pL, pR = synth_hypersphere_pad(pad_ch, 4.35 * b1, swell=pad_sw, bright=0.22 + 0.03 * bar_i, orbit_hz=0.11, phase0=bar_i)
        bus_pad.add_stereo(pL, pR, bt, gain=0.78)

        # Bare 4-note Autoseed plucked on acoustic guitar (with poetic breathing space on beat 3.5!)
        beat_offsets = [0.0, 0.75, 1.5, 2.5]
        for k, (bo, mn) in enumerate(zip(beat_offsets, motif)):
            note_t = bt + bo * b1
            vel = (0.72 + 0.04 * bar_i) * (1.0 if k in (0, 2) else 0.84)
            sig = synth_acoustic_autoseed_note(mn, 1.65 * b1, vel=vel, harmonic_shimmer=0.35 * p_auto, seed=seed + bar_i * 31 + k)
            bus_acoustic.add_mono(sig, note_t, pan=-0.18 + 0.12 * k, gain=0.62 * p_auto)
            # From Bar 4+, recursive upper-octave crystal echo (self-similar tree branch!)
            if bar_i >= 4 and k in (1, 3):
                echo = synth_crystal_bell(mn + 12, 1.2 * b1, vel=0.36 * p_auto, glassy=0.22)
                bus_shards.add_mono(echo, note_t + 0.375 * b1, pan=0.52 if k == 1 else -0.52, gain=0.45)

        # Subtle pointillism glass flecks in bars 2..7 (unblended single-pitch atoms!)
        if bar_i >= 2 and p_pt > 0.2:
            fleck_pitches = [motif[2] + 12, motif[3] + 12]
            for fi, fp in enumerate(fleck_pitches):
                fl = synth_crystal_bell(fp, 0.55 * b1, vel=0.26 * p_pt, glassy=0.40)
                bus_shards.add_mono(fl, bt + (2.0 + 1.25 * fi) * b1, pan=(-0.72 if fi == 0 else 0.72), gain=0.48)

        if bass_m is not None:
            sb = synth_sub_bass(bass_m - 12, 3.8 * b1, vel=0.55 + 0.05 * bar_i, warmth=0.16)
            bus_bass.add_mono(sb, bt, pan=0.0, gain=0.58)

    # Intimate clean-tube guitar whisper answering the Autoseed in Bars 5–7 (pre-echo of main theme!)
    m1_lead_phrases = [
        # (start_beat_from_t_m1, dur_beats, midi, bend_to, gain)
        (20.5, 1.4, 74, None, 0.36),   # D5
        (22.0, 1.6, 77, 79,   0.40),   # F5 -> G5 soft sigh bend
        (24.25, 1.2, 76, None, 0.38),  # E5
        (25.5, 2.2, 74, None, 0.42),   # D5 singing hold
        (28.5, 1.3, 72, 74,   0.42),   # C5 -> D5
        (30.0, 1.8, 69, None, 0.44),   # A4 resting on dominant breath
    ]
    for idx, (sb, db, mn, bto, gn) in enumerate(m1_lead_phrases):
        sig = _render_solo_note(
            mn, db * b1, midi_bend_to=bto, bend_delay_s=0.08, bend_time_s=0.24,
            vib_depth_semi=0.24, vib_rate_hz=4.8, drive=3.0, gain=gn * (1.28 if is_cello else 1.0), seed_i=seed + 500 + idx
        )
        bus_lead.add_mono(sig, t_m1 + sb * b1, pan=0.04, gain=0.72)

    # ==========================================================================
    # MOVEMENT II — SPLINTERED HYPERSPHERES (~20.9s -> ~47.5s, 12 bars @ 108 BPM)
    # 3 Orbiting Stereo Shards around a Hollow Center + Singing Gary Moore Lead!
    # Progression (3 cycles of 4 bars): Dm9 -> Bbmaj7#11 -> Gm11 -> A7sus4/A7b9
    # ==========================================================================
    m2_chords = [
        # (root_sub, pad_voicing, shard_a_notes, shard_b_notes)
        (38, [50, 57, 60, 64, 65], [62, 69, 64, 65, 74], [81, 84, 76, 86, 81, 77, 88]),  # Dm9
        (34, [46, 53, 57, 62, 64], [65, 70, 69, 62, 74], [81, 86, 77, 88, 81, 74, 86]),  # Bbmaj7#11
        (31, [43, 50, 53, 58, 60], [67, 74, 70, 65, 72], [79, 82, 86, 77, 84, 79, 86]),  # Gm11
        (33, [45, 52, 55, 61, 64], [69, 73, 76, 67, 64], [81, 85, 88, 79, 85, 81, 76]),  # A7sus4 -> A7
    ]
    p_hs = pedals.hypersphere_pedal

    for bar_i in range(12):
        bt = t_m2 + bar_i * 4.0 * b2
        cycle = bar_i // 4
        root_sub, pad_v, sh_a, sh_b = m2_chords[bar_i % 4]

        # SHARD C (Orbiting Stereo Pad with carved hollow 450 Hz center)
        pL, pR = synth_hypersphere_pad(
            pad_v, 4.25 * b2, swell=0.58 + 0.14 * cycle, bright=0.45 + 0.12 * cycle,
            orbit_hz=0.18 + 0.04 * cycle, phase0=bar_i * 0.9
        )
        bus_pad.add_stereo(pL, pR, bt, gain=0.82 * p_hs)

        # SHARD A (Left Orbit -0.78: 5-step polyrhythmic acoustic/electric plucked Autoseed shard!)
        for step in range(5):
            st_t = bt + step * 0.75 * b2
            mn = sh_a[(step + bar_i) % len(sh_a)]
            sig = synth_acoustic_autoseed_note(mn, 0.72 * b2, vel=0.56 + 0.08 * cycle, harmonic_shimmer=0.35, seed=seed + 1000 + bar_i * 17 + step)
            pan_a = -0.78 + 0.14 * math.sin(bar_i * 0.8 + step * 0.5)
            bus_shards.add_mono(sig, st_t, pan=pan_a, gain=0.48 * p_hs)

        # SHARD B (Right Orbit +0.78: 7-step Pointillism crystalline flecks!)
        if p_pt > 0.15:
            for step in range(7):
                if (step + bar_i) % 2 == 0 or cycle >= 1:
                    st_t = bt + step * (4.0 / 7.0) * b2
                    mn = sh_b[(step + 2 * bar_i) % len(sh_b)]
                    sig = synth_crystal_bell(mn, 0.42 * b2, vel=(0.24 + 0.07 * cycle) * p_pt, glassy=0.36)
                    pan_b = 0.78 - 0.14 * math.cos(bar_i * 0.7 + step * 0.6)
                    bus_shards.add_mono(sig, st_t, pan=pan_b, gain=0.46 * p_hs)

        # Deep Half-Time Sub-Bass Pulse (D1 -> Bb0 -> G1 -> A1)
        sb = synth_sub_bass(root_sub, 3.85 * b2, vel=0.72 + 0.08 * cycle, warmth=0.22)
        bus_bass.add_mono(sb, bt, pan=0.0, gain=0.72)

        # Subtle Syncopated Rim / Half-time Kick Pulse entering in Cycle 1 & building in Cycle 2
        if bar_i >= 2:
            bus_drums.add_mono(synth_drum("kick", vel=0.52 + 0.12 * cycle, seed=seed + bar_i), bt, pan=0.0, gain=0.68)
            bus_drums.add_mono(synth_drum("rim", vel=0.48 + 0.10 * cycle, seed=seed + 30 + bar_i), bt + 2.0 * b2, pan=-0.16, gain=0.62)
            if cycle >= 1:
                bus_drums.add_mono(synth_drum("kick", vel=0.44 + 0.08 * cycle, seed=seed + 60 + bar_i), bt + 2.75 * b2, pan=0.0, gain=0.62)
                for h_i in range(8):
                    hv = 0.36 if h_i % 2 == 0 else 0.20
                    bus_drums.add_mono(synth_drum("hat", vel=hv * pedals.dnb_break_pedal, seed=seed + 90 + bar_i * 8 + h_i), bt + h_i * 0.5 * b2, pan=0.24, gain=0.55)
            if cycle == 2:
                # Anticipatory DnB ghost snares signaling Wake expansion!
                for gs in (1.25, 1.75, 3.25, 3.75):
                    bus_drums.add_mono(synth_drum("ghost_snare", vel=0.55 * pedals.dnb_break_pedal, seed=seed + 200 + bar_i * 7 + int(gs * 10)), bt + gs * b2, pan=-0.12, gain=0.65)

    # Movement II Singing Lead Guitar — Occupies the Hollow Center with Generous Poetic Rests!
    m2_lead = [
        # Cycle 0 (Bars 0-3): Lyrical statement of the Autoseed motif in vocal guitar voice
        (1.0,  1.2, 62, None, 0.56),   # D4
        (2.25, 1.1, 65, None, 0.60),   # F4
        (3.5,  2.2, 69, None, 0.66),   # A4 singing hold
        (6.0,  1.4, 67, 69,   0.64),   # G4 -> A4 blues bend
        (7.5,  2.0, 64, None, 0.60),   # E4 (caesura breath on bars 2-3!)
        (11.0, 1.2, 67, None, 0.62),   # G4
        (12.25, 1.4, 69, 70,  0.66),   # A4 -> Bb4 crying semitone bend
        (13.75, 2.0, 69, None, 0.68),  # A4 resolve
        # Cycle 1 (Bars 4-7): Escalating octave jump with vocal bends
        (16.5, 1.1, 74, None, 0.72),   # D5
        (17.75, 1.2, 77, None, 0.76),  # F5
        (19.0, 2.5, 81, None, 0.80),   # A5 soaring high sustain
        (22.0, 1.2, 79, 81,   0.78),   # G5 -> A5 expressive full-step bend
        (23.5, 1.8, 76, None, 0.74),   # E5
        (26.25, 1.2, 74, None, 0.72),  # D5
        (27.5, 1.6, 72, 74,   0.76),   # C5 -> D5
        (29.25, 2.4, 73, None, 0.78),  # C#5 harmonic-minor tension on A7!
        # Cycle 2 (Bars 8-11): Urgent upward climb into Movement III Wake!
        (33.0, 0.9, 74, None, 0.80),   # D5
        (34.0, 0.9, 76, None, 0.82),   # E5
        (35.0, 1.4, 77, 79,   0.86),   # F5 -> G5
        (36.75, 2.4, 81, None, 0.88),  # A5
        (40.0, 0.9, 82, None, 0.86),   # Bb5
        (41.0, 0.9, 81, None, 0.84),   # A5
        (42.0, 1.1, 79, None, 0.86),   # G5
        (43.25, 1.3, 77, 79,  0.88),   # F5 -> G5
        (44.75, 3.0, 79, 81,  0.92),   # G5 -> A5 dramatic bend launch into Wake!
    ]
    for idx, (sb, db, mn, bto, gn) in enumerate(m2_lead):
        sig = _render_solo_note(
            mn, db * b2, midi_bend_to=bto, bend_delay_s=0.06, bend_time_s=0.22,
            vib_depth_semi=0.30, vib_rate_hz=5.3, drive=4.8 + 1.8 * pedals.guitar_overdrive,
            gain=gn, seed_i=seed + 2000 + idx
        )
        bus_lead.add_mono(sig, t_m2 + sb * b2, pan=0.0, gain=0.72)

    # Smooth 2-bar crescendo bridge into Movement III-A (zero sudden wall-of-sound shock!)
    for b_idx, (gtr_r, ramp_g) in enumerate([(43, 0.24), (45, 0.44)]):
        bt_br = t_m2 + (10 + b_idx) * 4.0 * b2
        for sub_step in (0.0, 1.5, 2.5):
            dur_ch = 1.15 * b2
            if is_cello:
                cL = synth_chamber_strings_ostinato(gtr_r, dur_ch, spiccato=False, intensity=0.85, seed=seed + 2800 + b_idx)
                cR = synth_chamber_strings_ostinato(gtr_r, dur_ch, spiccato=False, intensity=0.85, seed=seed + 2900 + b_idx)
            else:
                cL = synth_power_chord(gtr_r, dur_ch, palm_mute=True, drive=5.0, seed=seed + 2800 + b_idx)
                cR = synth_power_chord(gtr_r, dur_ch, palm_mute=True, drive=5.2, seed=seed + 2900 + b_idx)
            bus_rhythm_g.add_mono(cL, bt_br + sub_step * b2, pan=-0.62, gain=ramp_g * 0.42)
            bus_rhythm_g.add_mono(cR, bt_br + sub_step * b2 + 0.008, pan=0.62, gain=ramp_g * 0.42)

    # ==========================================================================
    # MOVEMENT III-A — H-ASA WAKE EXPANSION (~47.5s -> ~64.4s, 8 bars @ 114 BPM)
    # Orthogonal Dual-Speed Breakbeat (171 BPM surface over 57 BPM half-time sub)
    # + Wide Stereo Power-Chord Guitars + Soaring Lead + Neoclassical Turnaround!
    # ==========================================================================
    m3a_prog = [
        (38, 50, [50, 57, 62, 65]),  # Dm
        (34, 46, [46, 53, 58, 62]),  # Bb
        (31, 43, [43, 50, 55, 58]),  # Gm
        (33, 45, [45, 52, 57, 61]),  # A7
    ]
    for bar_i in range(8):
        bt = t_m3a + bar_i * 4.0 * b3
        sub_r, gtr_r, pad_v = m3a_prog[bar_i % 4]

        # Wide stereo chamber strings ostinato (cello Red-Plenty mode!) OR double-tracked power chords (guitar mode)
        for sub_step, pm in [(0.0, False), (0.75, True), (1.5, False), (2.25, True), (2.75, True), (3.25, False)]:
            dur_ch = (0.72 if not pm else 0.38) * b3
            if is_cello:
                cL = synth_chamber_strings_ostinato(gtr_r, dur_ch, spiccato=pm, intensity=0.86, seed=seed + 3000 + bar_i * 19 + int(sub_step * 4))
                cR = synth_chamber_strings_ostinato(gtr_r, dur_ch, spiccato=pm, intensity=0.86, seed=seed + 3500 + bar_i * 19 + int(sub_step * 4))
                rg_g = 0.56
            else:
                cL = synth_power_chord(gtr_r, dur_ch, palm_mute=pm, drive=6.8 * pedals.guitar_overdrive + 1.2, seed=seed + 3000 + bar_i * 19 + int(sub_step * 4))
                cR = synth_power_chord(gtr_r, dur_ch, palm_mute=pm, drive=6.8 * pedals.guitar_overdrive + 1.4, seed=seed + 3500 + bar_i * 19 + int(sub_step * 4))
                rg_g = 0.38
            bus_rhythm_g.add_mono(cL, bt + sub_step * b3, pan=-0.68, gain=rg_g)
            bus_rhythm_g.add_mono(cR, bt + sub_step * b3 + 0.009, pan=0.68, gain=rg_g)

        # Organ/hypersphere harmonic glue
        pL, pR = synth_hypersphere_pad(pad_v, 4.1 * b3, swell=0.65, bright=0.68, orbit_hz=0.28, phase0=bar_i)
        bus_pad.add_stereo(pL, pR, bt, gain=0.62)

        # Heavy Half-Time Sub-Bass (orthogonal slow anchor!)
        bus_bass.add_mono(synth_sub_bass(sub_r, 3.8 * b3, vel=0.92, warmth=0.26), bt, pan=0.0, gain=0.80)

        # 171 BPM Orthogonal DnB Breakbeat (6-subdivision rapid syncopated chatter over slow kick/snare!)
        if bar_i in (0, 4):
            bus_drums.add_mono(synth_drum("crash", vel=0.72, seed=seed + 4000 + bar_i), bt, pan=0.18, gain=0.72)
        # Half-time backbone kick & crisp backbeat snare
        for kb, kv in [(0.0, 0.95), (1.75, 0.72), (2.75, 0.86)]:
            bus_drums.add_mono(synth_drum("kick", vel=kv, seed=seed + 4100 + bar_i * 10 + int(kb * 4)), bt + kb * b3, pan=0.0, gain=0.78)
        for sb_pos, sv in [(1.0, 0.88), (3.0, 0.94)]:
            bus_drums.add_mono(synth_drum("snare", vel=sv, seed=seed + 4200 + bar_i * 10 + int(sb_pos * 4)), bt + sb_pos * b3, pan=-0.06, gain=0.76)
        # Rapid 1.5x (171 BPM) syncopated ghost snares & crisp ticks (`inspiration: drum_and_bass`)
        dnb_w = pedals.dnb_break_pedal
        for k12 in range(12):
            ht = bt + k12 * (4.0 / 12.0) * b3
            bus_drums.add_mono(synth_drum("hat", vel=(0.55 if k12 % 3 == 0 else 0.30) * dnb_w, seed=seed + 4300 + bar_i * 12 + k12), ht, pan=0.28 if k12 % 2 == 0 else -0.22, gain=0.60)
            if k12 in (2, 5, 8, 11):
                bus_drums.add_mono(synth_drum("ghost_snare", vel=0.62 * dnb_w, seed=seed + 4400 + bar_i * 12 + k12), ht, pan=-0.16, gain=0.64)

        # High crystalline shard echoes locking on beat 3.5 turnaround
        fl = synth_crystal_bell(pad_v[-1] + 24, 0.45 * b3, vel=0.38 * p_pt, glassy=0.35)
        bus_shards.add_mono(fl, bt + 3.5 * b3, pan=0.75 if bar_i % 2 == 0 else -0.75, gain=0.52)

    # Movement III-A Lead Guitar: Fierce soaring blues-rock + nested harmonic-minor shred turnaround!
    m3a_lead = [
        (0.0,  1.6, 81, None, 0.88),   # A5 strong entrance
        (1.75, 1.0, 79, None, 0.84),   # G5
        (2.75, 1.1, 77, None, 0.86),   # F5
        (4.0,  2.2, 74, 76,   0.90),   # D5 -> E5 burning bend over Bb
        (6.5,  1.3, 77, None, 0.88),   # F5
        (8.0,  1.8, 79, 81,   0.92),   # G5 -> A5 over Gm
        (10.0, 1.5, 82, None, 0.90),   # Bb5
        (12.0, 1.6, 81, None, 0.90),   # A5 over A7
        # Bar 3 turnaround: fast nested neoclassical D harmonic-minor cascade!
        (13.75, 0.25, 85, None, 0.86), # C#6
        (14.00, 0.25, 86, None, 0.90), # D6
        (14.25, 0.25, 85, None, 0.86), # C#6
        (14.50, 0.25, 82, None, 0.86), # Bb5
        (14.75, 0.25, 81, None, 0.88), # A5
        (15.00, 0.25, 79, None, 0.86), # G5
        (15.25, 0.25, 77, None, 0.88), # F5
        (15.50, 0.45, 76, None, 0.88), # E5
        # Bars 4-7: Peak Wake tension pushing toward the liberation break!
        (16.0, 1.8, 86, None, 0.94),   # D6 high scream
        (18.0, 1.6, 84, 86,   0.92),   # C6 -> D6 bend
        (20.0, 2.0, 82, None, 0.92),   # Bb5
        (22.25, 1.5, 81, None, 0.90),  # A5
        (24.0, 1.6, 79, 81,   0.94),   # G5 -> A5
        (26.0, 1.6, 82, 84,   0.94),   # Bb5 -> C6
        (28.0, 3.6, 85, 86,   0.96),   # C#6 -> D6 gripping climax bend -> cuts clean into the Air-Gap!
    ]
    for idx, (sb, db, mn, bto, gn) in enumerate(m3a_lead):
        sig = _render_solo_note(
            mn, db * b3, midi_bend_to=bto, bend_delay_s=0.04, bend_time_s=min(0.20, db * b3 * 0.45),
            vib_depth_semi=0.30 if db >= 0.8 else 0.0, vib_rate_hz=5.4,
            drive=6.2 + 1.8 * pedals.guitar_overdrive, gain=gn, seed_i=seed + 5000 + idx
        )
        bus_lead.add_mono(sig, t_m3a + sb * b3, pan=0.0, gain=0.74)

    # ==========================================================================
    # THE VOLTA / AIR-GAP CAESURA (1 full 4-beat bar on the unified 104 BPM pulse!)
    # Drums & rhythm withdraw smoothly into a warm pad breath while the crystal
    # Autoseed mutates F -> F# ("Information Wants to Be Free"!)
    # ==========================================================================
    pL_v, pR_v = synth_hypersphere_pad([50, 57, 62, 66], gap_dur + 1.2 * b_master, swell=0.44, bright=0.52, orbit_hz=0.14)
    bus_pad.add_stereo(pL_v, pR_v, t_gap, gain=0.68)
    volta_motif = [74, 78, 81, 76]  # D5 -> **F#5** (LIBERATION!) -> A5 -> E5
    for k, mn in enumerate(volta_motif):
        vt = t_gap + (0.25 + k * 0.88) * b_master
        bell = synth_crystal_bell(mn, 1.85 * b_master, vel=0.88, glassy=0.32)
        bus_shards.add_mono(bell, vt, pan=-0.45 + 0.30 * k, gain=0.96)
        ac = synth_acoustic_autoseed_note(mn - 12, 1.75 * b_master, vel=0.82, harmonic_shimmer=0.48, seed=seed + 5900 + k)
        bus_acoustic.add_mono(ac, vt, pan=0.25 - 0.15 * k, gain=0.84)

    # ==========================================================================
    # MOVEMENT III-B — INFORMATION WANTS TO BE FREE (~66.2s -> ~83.0s, 8 bars @ 114 BPM)
    # Radiant D MAJOR / D LYDIAN Climax! All 3 Shards converge into a wide luminous halo,
    # singing guitar anthem soars in D Major, orthogonal breakbeat lifts the groove!
    # Progression: Dmaj9 -> Bm9 -> Gmaj7#11 -> A6/9 -> Dmaj9 -> F#m7 -> Gmaj9 -> A13sus4
    # ==========================================================================
    m3b_prog = [
        (38, 50, [50, 57, 61, 64, 66], [74, 78, 81, 88]),  # Dmaj9
        (35, 47, [47, 54, 57, 61, 62], [74, 78, 81, 85]),  # Bm9
        (31, 43, [43, 50, 54, 59, 61], [74, 78, 79, 85]),  # Gmaj7#11 (Lydian shimmer!)
        (33, 45, [45, 52, 57, 61, 66], [76, 81, 85, 88]),  # A6/9
        (38, 50, [50, 57, 61, 64, 66], [78, 81, 86, 88]),  # Dmaj9
        (42, 54, [42, 49, 54, 57, 64], [76, 81, 85, 88]),  # F#m7
        (31, 43, [43, 50, 54, 59, 62], [74, 79, 83, 86]),  # Gmaj9
        (33, 45, [45, 52, 55, 62, 66], [76, 81, 86, 88]),  # A13sus4 (radiant lift into Sleep!)
    ]
    for bar_i, (sub_r, gtr_r, pad_v, shard_v) in enumerate(m3b_prog):
        bt = t_m3b + bar_i * 4.0 * b3

        # Luminous converging Hypersphere Cathedral Pad (brighter, euphoric D Major!)
        pL, pR = synth_hypersphere_pad(pad_v, 4.35 * b3, swell=0.86, bright=0.88, orbit_hz=0.22, phase0=bar_i * 0.6)
        bus_pad.add_stereo(pL, pR, bt, gain=0.82)

        # Wide uplifting chamber strings (cello mode) OR open power-chord guitars (guitar mode)
        # Smooth 2-bar decrescendo taper on Bars 6-7 so Sleep Consolidation enters seamlessly!
        taper_w = 1.0 if bar_i < 6 else (0.68 if bar_i == 6 else 0.38)
        for sub_step in (0.0, 1.5, 2.5):
            dur_ch = (1.45 if sub_step != 1.5 else 0.95) * b3
            if is_cello:
                cL = synth_chamber_strings_ostinato(gtr_r, dur_ch, spiccato=False, intensity=0.88 * taper_w, seed=seed + 6000 + bar_i * 11 + int(sub_step * 2))
                cR = synth_chamber_strings_ostinato(gtr_r, dur_ch, spiccato=False, intensity=0.88 * taper_w, seed=seed + 6300 + bar_i * 11 + int(sub_step * 2))
                rg_g = 0.56
            else:
                cL = synth_power_chord(gtr_r, dur_ch, palm_mute=False, drive=5.4, seed=seed + 6000 + bar_i * 11 + int(sub_step * 2))
                cR = synth_power_chord(gtr_r, dur_ch, palm_mute=False, drive=5.6, seed=seed + 6300 + bar_i * 11 + int(sub_step * 2))
                rg_g = 0.35 * taper_w
            bus_rhythm_g.add_mono(cL, bt + sub_step * b3, pan=-0.66, gain=rg_g)
            bus_rhythm_g.add_mono(cR, bt + sub_step * b3 + 0.008, pan=0.66, gain=rg_g)

        # Sparkling Pointillism + Converging Hypersphere Shards dancing around the anthem!
        for si, mn in enumerate(shard_v):
            st_t = bt + si * 0.95 * b3
            bell = synth_crystal_bell(mn, 0.78 * b3, vel=0.36 * p_pt, glassy=0.38)
            pan_s = (-0.65 + 0.43 * si) if bar_i % 2 == 0 else (0.65 - 0.43 * si)
            bus_shards.add_mono(bell, st_t, pan=pan_s, gain=0.54 * p_hs)

        # Deep triumphant sub-bass
        bus_bass.add_mono(synth_sub_bass(sub_r, 3.85 * b3, vel=0.92, warmth=0.25), bt, pan=0.0, gain=0.80)

        # Uplifting kinetic breakbeat + shimmering crash cymbals on Bars 0 & 4
        if bar_i in (0, 4):
            bus_drums.add_mono(synth_drum("crash", vel=0.84, seed=seed + 6600 + bar_i), bt, pan=-0.20 if bar_i == 0 else 0.20, gain=0.76)
        # Taper drums gracefully across Bars 6 & 7 so Sleep Consolidation glides in with zero cliff!
        d_gain = 0.76 if bar_i < 6 else (0.54 if bar_i == 6 else 0.28)
        for kb, kv in [(0.0, 0.94), (1.75, 0.68), (2.75, 0.84)]:
            if bar_i == 7 and kb > 1.0:
                continue
            bus_drums.add_mono(synth_drum("kick", vel=kv, seed=seed + 6700 + bar_i * 7 + int(kb * 4)), bt + kb * b3, pan=0.0, gain=d_gain)
        for sb_pos, sv in [(1.0, 0.86), (3.0, 0.90)]:
            if bar_i == 7 and sb_pos > 1.5:
                continue
            bus_drums.add_mono(synth_drum("snare", vel=sv, seed=seed + 6800 + bar_i * 7 + int(sb_pos * 4)), bt + sb_pos * b3, pan=-0.05, gain=d_gain)
        if bar_i < 7:
            for k12 in range(12):
                ht = bt + k12 * (4.0 / 12.0) * b3
                bus_drums.add_mono(synth_drum("hat", vel=(0.50 if k12 % 3 == 0 else 0.26) * pedals.dnb_break_pedal, seed=seed + 6900 + bar_i * 12 + k12), ht, pan=0.25 if k12 % 2 == 0 else -0.25, gain=0.55)
                if k12 in (2, 8, 11):
                    bus_drums.add_mono(synth_drum("ghost_snare", vel=0.54 * pedals.dnb_break_pedal, seed=seed + 7000 + bar_i * 12 + k12), ht, pan=0.14, gain=0.56)

    # Movement III-B Anthem Lead Guitar — Joyous, Singing D Major / Lydian Liberation Theme!
    # Rewrites the 4-note Autoseed [D, F#, A, E] into an unforgettable soaring guitar hook!
    m3b_lead = [
        (0.0,  1.6, 78, None, 0.94),   # F#5! Radiant major third sunrise!
        (1.75, 1.0, 81, None, 0.92),   # A5
        (2.75, 1.2, 83, None, 0.92),   # B5
        (4.0,  2.4, 86, None, 0.96),   # D6 soaring peak over Bm9!
        (6.75, 1.1, 85, None, 0.90),   # C#6
        (8.0,  1.8, 83, 85,   0.94),   # B5 -> C#6 Lydian yearning bend over Gmaj7#11!
        (10.0, 1.8, 81, None, 0.92),   # A5
        (12.25, 1.4, 78, None, 0.88),  # F#5
        (13.75, 2.0, 76, 78,  0.90),   # E5 -> F#5 vocal scoop
        # Second 4-bar heroic answer: climbs even higher to F#6!
        (16.0, 1.5, 81, None, 0.94),   # A5
        (17.75, 1.0, 85, None, 0.94),  # C#6
        (18.75, 1.2, 86, None, 0.96),  # D6
        (20.0, 2.4, 88, None, 0.98),   # E6 singing high peak over F#m7!
        (22.75, 1.1, 86, None, 0.92),  # D6
        (24.0, 2.0, 83, 86,   0.96),   # B5 -> D6 glorious 1.5-step climax bend over Gmaj9!
        (26.25, 1.6, 85, None, 0.90),  # C#6
        (28.0, 3.8, 81, None, 0.86),   # A5 long luminous sustained release -> floats straight into Sleep!
    ]
    for idx, (sb, db, mn, bto, gn) in enumerate(m3b_lead):
        sig = _render_solo_note(
            mn, db * b3, midi_bend_to=bto, bend_delay_s=0.05, bend_time_s=0.22,
            vib_depth_semi=0.30, vib_rate_hz=5.3, drive=5.4 + 1.4 * pedals.guitar_overdrive,
            gain=gn, seed_i=seed + 7500 + idx
        )
        bus_lead.add_mono(sig, t_m3b + sb * b3, pan=0.0, gain=0.76)

    # Graceful singing solo bridge note floating right across the M1 -> M2 seam (eliminates M1->M2 breath dip!)
    m1_m2_bridge = _render_solo_note(
        69, 2.6 * b1, midi_bend_to=74, bend_delay_s=0.4 * b1, bend_time_s=1.2 * b1,
        vib_depth_semi=0.20, vib_rate_hz=4.9, drive=3.4, gain=0.48, seed_i=seed + 1999
    )
    bus_lead.add_mono(m1_m2_bridge, t_m2 - 0.85 * b1, pan=0.0, gain=0.72)

    # Kintsugi Golden Seams: deliberate luminous 3rd-harmonic (+19 semitones) gold chimes right on movement fractures!
    if kintsugi_on:
        for seam_i, (st_seam, root_m) in enumerate([(t_m2, 62), (t_m3a, 62), (t_gap, 66), (t_m3b, 66), (t_m4, 62)]):
            gold = synth_crystal_bell(root_m + 19, 2.2 * b_master, vel=0.52, glassy=0.40)
            bus_shards.add_mono(gold, max(0.0, st_seam - 0.12 * b_master), pan=0.35 if seam_i % 2 == 0 else -0.35, gain=0.68)

    # Graceful singing solo bridge note floating right across the M3B -> Sleep Consolidation seam!
    bridge_solo = _render_solo_note(
        78, 5.2 * b4, midi_bend_to=74, bend_delay_s=1.8 * b4, bend_time_s=1.4 * b4,
        vib_depth_semi=0.22, vib_rate_hz=4.9, drive=3.2, gain=0.68, seed_i=seed + 8099
    )
    bus_lead.add_mono(bridge_solo, t_m4 - 0.6 * b3, pan=0.0, gain=0.70)

    # ==========================================================================
    # MOVEMENT IV — SLEEP CONSOLIDATION (~83.0s -> ~106.5s, 8 bars @ 90 BPM -> rit.)
    # H-ASA Sleep phase: strips away rhythm & distortion -> collapses back to the pure
    # 4-note Autoseed motif, now permanently liberated in D MAJOR [D4, F#4, A4, E4 -> D4]!
    # ==========================================================================
    sleep_bars = [
        (0, [62, 66, 69, 64], 38, [50, 57, 61, 66], 0.88),   # Dmaj9 warm exhale
        (1, [62, 66, 71, 69], 35, [47, 54, 57, 62], 0.78),   # Bm7 reversible reflection
        (2, [62, 67, 71, 66], 31, [43, 50, 54, 59], 0.72),   # Gmaj7
        (3, [64, 69, 73, 69], 33, [45, 52, 57, 64], 0.64),   # A6/9 open stillness
        (4, [62, 66, 69, 64], 38, [50, 57, 62, 66], 0.56),   # Pure compressed D Major Autoseed!
        (5, [62, 66, 69, 64], 38, [50, 57, 62, 66], 0.46),   # Quieter still — shards reunited at center
        (6, [62, 66, 69, 74], 38, [50, 57, 62, 66, 76], 0.38), # Final ascending Autoseed -> D5!
    ]
    cur_t = t_m4
    for bar_i, motif, sub_r, pad_v, sw in sleep_bars:
        # Gentle organic ritardando across final bars (human rubato!)
        loc_b = b4 * (1.0 + 0.032 * max(0, bar_i - 2))
        dur_bar = 4.0 * loc_b

        pL, pR = synth_hypersphere_pad(
            pad_v, dur_bar + 1.15 * loc_b, swell=sw, bright=0.40 - 0.03 * bar_i, orbit_hz=0.07, phase0=bar_i
        )
        bus_pad.add_stereo(pL, pR, cur_t, gain=0.96)

        beat_offsets = [0.0, 0.85, 1.70, 2.75]
        for k, (bo, mn) in enumerate(zip(beat_offsets, motif)):
            nt = cur_t + bo * loc_b
            vel = (0.86 - 0.05 * bar_i) * (1.0 if k in (0, 3) else 0.86)
            ac = synth_acoustic_autoseed_note(mn, 2.2 * loc_b, vel=vel, harmonic_shimmer=0.48, seed=seed + 8200 + bar_i * 19 + k)
            # Stereo shards progressively reunite toward center (pan -> 0.0) in Sleep consolidation!
            shrink = max(0.0, 1.0 - bar_i / 6.0)
            bus_acoustic.add_mono(ac, nt, pan=(-0.22 + 0.14 * k) * shrink, gain=0.92)
            if k in (1, 3):
                bell = synth_crystal_bell(mn + 12, 1.75 * loc_b, vel=0.44 * (1.0 - 0.07 * bar_i), glassy=0.25)
                bus_shards.add_mono(bell, nt + 0.12 * loc_b, pan=(0.35 if k == 1 else -0.35) * shrink, gain=0.66)

        if bar_i <= 5:
            bus_bass.add_mono(synth_sub_bass(sub_r, dur_bar * 0.96, vel=0.68 - 0.08 * bar_i, warmth=0.16), cur_t, pan=0.0, gain=0.72)

        cur_t += dur_bar

    # Final luminous Dmaj9 natural harmonic resolution chord decaying cleanly to silence
    final_t = min(cur_t, total_s - 4.4)
    final_dur = max(3.6, total_s - final_t - 0.15)
    for idx, mn in enumerate([50, 57, 62, 66, 73, 76, 86]):
        ac_f = synth_acoustic_autoseed_note(mn, final_dur, vel=0.68 if idx < 4 else 0.50, harmonic_shimmer=0.55, seed=seed + 9000 + idx)
        bus_acoustic.add_mono(ac_f, final_t + idx * 0.048, pan=-0.18 + 0.06 * idx, gain=0.84)
        if idx >= 3:
            b_f = synth_crystal_bell(mn, final_dur, vel=0.44, glassy=0.28)
            bus_shards.add_mono(b_f, final_t + idx * 0.048, pan=0.15 - 0.05 * idx, gain=0.66)
    pL_end, pR_end = synth_hypersphere_pad([50, 57, 62, 66, 76], final_dur, swell=0.52, bright=0.36, orbit_hz=0.04, phase0=0.0)
    bus_pad.add_stereo(pL_end, pR_end, final_t, gain=0.78)

    # ==========================================================================
    # 4. ORTHOGONAL SPECTRAL CARVING, RED-PLENTY REBALANCING & STUDIO MASTERING
    # ==========================================================================
    if is_cello_chamber:
        # Red Plenty Chamber Mastering: preserve warm cello body (80 Hz - 4.8 kHz), carve sub < 115 Hz & gentle drums!
        lead_L = fft_filter(bus_lead.L, hp_hz=62.0, lp_hz=5400.0, order=2)
        lead_R = fft_filter(bus_lead.R, hp_hz=62.0, lp_hz=5400.0, order=2)
        rhy_L = fft_filter(bus_rhythm_g.L, hp_hz=125.0, lp_hz=3400.0, order=2)
        rhy_R = fft_filter(bus_rhythm_g.R, hp_hz=125.0, lp_hz=3400.0, order=2)
        lead_L, lead_R = stereo_space_reverb(lead_L, lead_R, tail_s=2.8, wet=0.34, decay_s=0.74)
        ac_L, ac_R = stereo_space_reverb(bus_acoustic.L, bus_acoustic.R, tail_s=2.8, wet=0.34, decay_s=0.72)
        sh_L, sh_R = stereo_space_reverb(bus_shards.L, bus_shards.R, tail_s=3.0, wet=0.38, decay_s=0.78)
        pad_L, pad_R = stereo_space_reverb(bus_pad.L, bus_pad.R, tail_s=2.6, wet=0.26, decay_s=0.68)
        rhy_L, rhy_R = stereo_space_reverb(rhy_L, rhy_R, tail_s=2.2, wet=0.26, decay_s=0.58)
        drm_L, drm_R = stereo_space_reverb(bus_drums.L, bus_drums.R, tail_s=1.1, wet=0.11, decay_s=0.26)
        bass_L = fft_filter(bus_bass.L, hp_hz=30.0, lp_hz=118.0, order=2)
        bass_R = fft_filter(bus_bass.R, hp_hz=30.0, lp_hz=118.0, order=2)
        # Red-Plenty central-planner bus allocation: solo cello leads clearly without fighting rhythm or sub!
        mix_L = 1.38 * ac_L + 1.12 * sh_L + 0.86 * pad_L + 1.24 * lead_L + 0.78 * rhy_L + 0.76 * bass_L + 0.64 * drm_L
        mix_R = 1.38 * ac_R + 1.12 * sh_R + 0.86 * pad_R + 1.24 * lead_R + 0.78 * rhy_R + 0.76 * bass_R + 0.64 * drm_R
    elif is_cello_orig:
        # Original-Mix Amplified Cello Mastering: keeps full original rock power-chords & DnB punch,
        # while carving a surgical 580 Hz pocket in the rhythm guitars so the bowed cello soars front-and-center!
        lead_L = fft_filter(bus_lead.L, hp_hz=72.0, lp_hz=6200.0, order=2)
        lead_R = fft_filter(bus_lead.R, hp_hz=72.0, lp_hz=6200.0, order=2)
        rhy_L = fft_filter(cabinet_ir_eq(bus_rhythm_g.L, lp_hz=3300.0, hp_hz=165.0, mid_hz=760.0, mid_boost=1.08), notch_hz=580.0, notch_depth=0.35, notch_bw_oct=0.65)
        rhy_R = fft_filter(cabinet_ir_eq(bus_rhythm_g.R, lp_hz=3300.0, hp_hz=165.0, mid_hz=760.0, mid_boost=1.08), notch_hz=580.0, notch_depth=0.35, notch_bw_oct=0.65)
        lead_L, lead_R = stereo_space_reverb(lead_L, lead_R, tail_s=2.6, wet=0.30, decay_s=0.66)
        ac_L, ac_R = stereo_space_reverb(bus_acoustic.L, bus_acoustic.R, tail_s=2.8, wet=0.34, decay_s=0.72)
        sh_L, sh_R = stereo_space_reverb(bus_shards.L, bus_shards.R, tail_s=3.0, wet=0.38, decay_s=0.78)
        pad_L, pad_R = stereo_space_reverb(bus_pad.L, bus_pad.R, tail_s=2.6, wet=0.24, decay_s=0.68)
        rhy_L, rhy_R = stereo_space_reverb(rhy_L, rhy_R, tail_s=1.4, wet=0.12, decay_s=0.34)
        drm_L, drm_R = stereo_space_reverb(bus_drums.L, bus_drums.R, tail_s=1.0, wet=0.09, decay_s=0.24)
        bass_L = fft_filter(bus_bass.L, hp_hz=30.0, lp_hz=160.0, order=2)
        bass_R = fft_filter(bus_bass.R, hp_hz=30.0, lp_hz=160.0, order=2)
        mix_L = 1.40 * ac_L + 1.15 * sh_L + 0.90 * pad_L + 1.32 * lead_L + 0.62 * rhy_L + 0.84 * bass_L + 0.82 * drm_L
        mix_R = 1.40 * ac_R + 1.15 * sh_R + 0.90 * pad_R + 1.32 * lead_R + 0.62 * rhy_R + 0.84 * bass_R + 0.82 * drm_R
    else:
        # Guitar speaker cabinet EQ on lead & rhythm electric guitars
        lead_L = cabinet_ir_eq(bus_lead.L, lp_hz=3750.0, hp_hz=125.0, mid_hz=960.0, mid_boost=1.52, pres_hz=2550.0, pres_boost=1.28)
        lead_R = cabinet_ir_eq(bus_lead.R, lp_hz=3750.0, hp_hz=125.0, mid_hz=960.0, mid_boost=1.52, pres_hz=2550.0, pres_boost=1.28)
        rhy_L = cabinet_ir_eq(bus_rhythm_g.L, lp_hz=3300.0, hp_hz=155.0, mid_hz=760.0, mid_boost=1.18, pres_hz=2200.0, pres_boost=1.10)
        rhy_R = cabinet_ir_eq(bus_rhythm_g.R, lp_hz=3300.0, hp_hz=155.0, mid_hz=760.0, mid_boost=1.18, pres_hz=2200.0, pres_boost=1.10)
        lead_L, lead_R = stereo_space_reverb(lead_L, lead_R, tail_s=2.4, wet=0.28, decay_s=0.62)
        ac_L, ac_R = stereo_space_reverb(bus_acoustic.L, bus_acoustic.R, tail_s=2.8, wet=0.34, decay_s=0.72)
        sh_L, sh_R = stereo_space_reverb(bus_shards.L, bus_shards.R, tail_s=3.0, wet=0.38, decay_s=0.78)
        pad_L, pad_R = stereo_space_reverb(bus_pad.L, bus_pad.R, tail_s=2.6, wet=0.24, decay_s=0.68)
        rhy_L, rhy_R = stereo_space_reverb(rhy_L, rhy_R, tail_s=1.4, wet=0.12, decay_s=0.34)
        drm_L, drm_R = stereo_space_reverb(bus_drums.L, bus_drums.R, tail_s=1.0, wet=0.09, decay_s=0.24)
        bass_L = fft_filter(bus_bass.L, hp_hz=30.0, lp_hz=210.0, order=2)
        bass_R = fft_filter(bus_bass.R, hp_hz=30.0, lp_hz=210.0, order=2)
        mix_L = 1.42 * ac_L + 1.15 * sh_L + 0.92 * pad_L + 0.84 * lead_L + 0.66 * rhy_L + 0.86 * bass_L + 0.84 * drm_L
        mix_R = 1.42 * ac_R + 1.15 * sh_R + 0.92 * pad_R + 0.84 * lead_R + 0.66 * rhy_R + 0.86 * bass_R + 0.84 * drm_R

    # Subtle DC block + gentle warm analog master glue (preserves full dynamic arc!)
    mix_L = fft_filter(mix_L, hp_hz=24.0, lp_hz=18500.0, order=2)
    mix_R = fft_filter(mix_R, hp_hz=24.0, lp_hz=18500.0, order=2)

    peak_pre = max(float(np.max(np.abs(mix_L))), float(np.max(np.abs(mix_R))), 1e-9)
    # Soft-clip only the very highest transient tips, keeping quiet movements completely untouched!
    drive_master = 0.88 / peak_pre
    mix_L = np.tanh(1.12 * drive_master * mix_L) / math.tanh(1.12)
    mix_R = np.tanh(1.12 * drive_master * mix_R) / math.tanh(1.12)

    peak_post = max(float(np.max(np.abs(mix_L))), float(np.max(np.abs(mix_R))), 1e-9)
    norm_g = 0.89 / peak_post  # -1.0 dBFS true-peak headroom (zero clipping!)
    mix_L *= norm_g
    mix_R *= norm_g

    # Clean fade-in (40ms) and natural tail fade-out (1.2s)
    fi = min(int(0.04 * SR), n_tot // 20)
    fo = min(int(1.25 * SR), n_tot // 8)
    mix_L[:fi] *= np.linspace(0.0, 1.0, fi)
    mix_R[:fi] *= np.linspace(0.0, 1.0, fi)
    mix_L[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.5
    mix_R[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.5

    # Write 16-bit stereo 44.1 kHz PCM WAV
    out_path = Path(out_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.column_stack([mix_L, mix_R])
    pcm_i16 = np.clip(np.round(pcm * 32767.0), -32767, 32767).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm_i16.tobytes())

    # ==========================================================================
    # 5. HONEST ACOUSTIC & STRUCTURAL TELEMETRY AUDIT
    # ==========================================================================
    peak_dbfs = float(20.0 * math.log10(max(float(np.max(np.abs(pcm))), 1e-12)))
    rms_all = _rms_dbfs(mix_L, mix_R, 0.0, total_s)
    movements = [
        {"name": "I. Autoseed (Recursive 4-Note Origin)", "start_s": round(t_m1, 2), "end_s": round(t_m2, 2), "rms_dbfs": round(_rms_dbfs(mix_L, mix_R, t_m1, t_m2), 2)},
        {"name": "II. Splintered Hyperspheres (3-Shard Orbit + Lead)", "start_s": round(t_m2, 2), "end_s": round(t_m3a, 2), "rms_dbfs": round(_rms_dbfs(mix_L, mix_R, t_m2, t_m3a), 2)},
        {"name": "III-A. Hierarchical Self-Abstractors (Wake Expansion)", "start_s": round(t_m3a, 2), "end_s": round(t_gap, 2), "rms_dbfs": round(_rms_dbfs(mix_L, mix_R, t_m3a, t_gap), 2)},
        {"name": "Volta. Caesura Air-Gap (F -> F# Liberation)", "start_s": round(t_gap, 2), "end_s": round(t_m3b, 2), "rms_dbfs": round(_rms_dbfs(mix_L, mix_R, t_gap, t_m3b), 2)},
        {"name": "III-B. Information Wants to Be Free (D Major Climax)", "start_s": round(t_m3b, 2), "end_s": round(t_m4, 2), "rms_dbfs": round(_rms_dbfs(mix_L, mix_R, t_m3b, t_m4), 2)},
        {"name": "IV. Sleep Consolidation (Compressed D Major Essence)", "start_s": round(t_m4, 2), "end_s": round(total_s, 2), "rms_dbfs": round(_rms_dbfs(mix_L, mix_R, t_m4, total_s), 2)},
    ]

    lead_mono = 0.5 * (lead_L + lead_R)
    shards_mono = 0.5 * (sh_L + sh_R)
    drums_mono = 0.5 * (drm_L + drm_R)

    return {
        "title": pedals.title,
        "lead_instrument": voice,
        "red_plenty_chamber_rebalance": is_cello_chamber,
        "kintsugi_golden_seams": kintsugi_on,
        "wav_path": str(out_path),
        "sample_rate": SR,
        "channels": 2,
        "duration_s": round(total_s, 2),
        "max_duration_s": round(pedals.max_duration_s, 2),
        "within_duration_budget": bool(total_s <= pedals.max_duration_s + 1e-6),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_all, 2),
        "crest_factor_db": round(peak_dbfs - rms_all, 2),
        "dynamic_range_m1_to_climax_db": round(movements[4]["rms_dbfs"] - movements[0]["rms_dbfs"], 2),
        "clipping_samples": int(np.sum(np.abs(pcm_i16) >= 32766)),
        "temporal_orthogonality_lead_vs_shards": round(_envelope_orthogonality(lead_mono, shards_mono), 4),
        "temporal_orthogonality_lead_vs_drums": round(_envelope_orthogonality(lead_mono, drums_mono), 4),
        "credits": pedals.credits,
        "has_formal_guarantee": pedals.has_formal_guarantee,
        "orthogonality_score": round(pedals.orthogonality_score, 4),
        "pedals": {
            "masterpiece_vector": round(pedals.masterpiece_vector, 3),
            "autoseed": round(pedals.autoseed_pedal, 3),
            "splintered_hyperspheres": round(pedals.hypersphere_pedal, 3),
            "hasa_wake_sleep": round(pedals.hasa_wake_sleep_pedal, 3),
            "dnb_breakbeat": round(pedals.dnb_break_pedal, 3),
            "pointillism": round(pedals.pointillism_pedal, 3),
            "poetry_caesura": round(pedals.poetry_caesura_pedal, 3),
            "guitar_overdrive": round(pedals.guitar_overdrive, 3),
        },
        "movements": movements,
        "blueprint": pedals.blueprint_dict,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="HyperTone Studio Semantic Pedalboard Renderer")
    ap.add_argument("--instruction", required=True, help="Natural-language SemanticComposer directive")
    ap.add_argument("--out", required=True, help="Output 44.1 kHz stereo WAV path")
    ap.add_argument("--max-duration", type=float, default=None, help="Optional override max duration in seconds")
    ap.add_argument("--voice", default="guitar", choices=["guitar", "cello", "cello_original"], help="Solo lead voice (guitar, cello chamber, or cello_original)")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    meta = render_semantic_pedal_track(
        args.instruction, args.out, max_duration_override=args.max_duration, lead_instrument=args.voice, seed=args.seed
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
