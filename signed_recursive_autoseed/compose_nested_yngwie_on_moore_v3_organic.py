#!/usr/bin/env python3
"""
Nested Style Projection v3 (ORGANIC CONTINUOUS FLOW): Yngwie Malmsteen on Gary Moore!

Eliminates the mechanical bar-by-bar `[BEND | SHRED] [BEND | SHRED]` segmentation of v2 via:
  1. ONE CONTINUOUS MONOPHONIC GUITAR & ONE UNIFIED 4x-OVERSAMPLED MARSHALL RIG:
       No more switching between two amp rigs or panning left/right at the seam! A single
       virtuoso guitar plays every crying bend, blues triplet, baroque turn, and harmonic-minor
       sweep with note-dependent pick/legato/choke physics (warm sustained singing on slow notes,
       crisp scalloped-fretboard articulation as phrasing accelerates!).
  2. MULTI-BAR CROSS-BARLINE PHRASE ARCS + REAL BREATHING RESTS:
       Breaks the rigid beat-0 downbeat cookie-cutter! Phrases cross barlines naturally, climax
       mid-bar or on syncopated beats, and leave real 1.5-3.0 beat breathing silences where the
       Hammond organ and slow-blues rhythm section breathe.
  3. ORGANIC RHYTHMIC MORPHING (ACCELERANDO & RITARDANDO):
       Instead of jumping abruptly from 0.4 nps to 15 nps, phrases accelerate naturally through
       quarter/dotted-8th blues -> 8th-note triplets -> flowing 16ths -> 16th-triplet sweeps
       and decelerate smoothly back into weeping GuitarSet-calibrated vibrato bends!
  4. 100% CHORD-SCALE LOCK PRESERVED FROM v2:
       Strict D Aeolian (C natural) on Bars 0-6 & 8-14; D Harmonic Minor (C#) + C#dim7 sweeps
       strictly on the A7b9 turnarounds (Bars 7 & 15) resolving via C# -> D (+1) bends!
"""

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pedalboard as pb
from scipy.signal import fftconvolve, resample_poly

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SCALE_HIER_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (SCALE_HIER_ROOT, REPO_ROOT, AUTOSEED_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import autoseed_graph.layer_cake  # noqa: F401
from run_track_ap_g3_duet_and_trio_authentic import (
    SR, STUDIO_DIR, cubic_resample, load_audio, place_mono, run_pb,
)
from run_track_ar_world_summit_fast_shred import _tube_amp_with_sag
from signed_recursive_autoseed.asa_clean_audio_fix_and_ab import clean_master_save
from signed_recursive_autoseed.compose_nested_yngwie_on_moore import (
    BPM, CHORDS_16, DIM7_GRID, D_HARM_MIN_GRID, D_NAT_MIN_GRID, N_BARS, SPB,
    audit_clean_audio, render_clean_slow_blues_backing,
)
from signed_recursive_autoseed.compose_nested_yngwie_on_moore_v2 import BAR_SCALE_MODE
from signed_recursive_autoseed.compose_optimized_qa_mixes import (
    carve_lead_clarity, carve_midrange_bed, smooth_envelope_duck,
)
from signed_recursive_autoseed.digdug_v2_classical_and_guitar_heroes_pwm_layer_cake import wav_file_to_mp3
from signed_recursive_autoseed.guitarset_calibrated_blues_and_lc_fix import (
    GuitarSetCalibratedBluesEngine,
)

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "nested_yngwie_on_moore_v3")
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)


# ==============================================================================
# 1. CONTINUOUS SINGLE-GUITAR ADAPTIVE VOICE ENGINE (ZERO RIG-SWITCHING SEAM!)
# ==============================================================================
class ContinuousVirtuosoGuitarEngine(GuitarSetCalibratedBluesEngine):
    """Renders a SINGLE unbroken guitar voice whose pick attack, choke, and vibrato morph
    continuously with each note's actual duration `dur_s` (smoothly bridging Gary Moore's
    singing slow bends & Yngwie's razor-sharp legato/alternate-picked cascades on ONE guitar!)."""

    def render_continuous_virtuoso(self, events: List[tuple], n_samples: int, bpm: float, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)

        # Continuous micro-timing: slow singing notes have organic 5.5 ms human pocket;
        # fast 16th/32nd runs tighten smoothly down to 1.6 ms precision!
        starts = []
        for ev in events:
            dur_s = max(0.035, ev[1] * spb)
            # Smooth speed factor alpha in [0, 1]: 0 = slow singing Moore, 1 = fast Yngwie run
            alpha = float(np.clip((0.28 - dur_s) / 0.20, 0.0, 1.0))
            jit_ms = 5.2 * (1.0 - alpha) + 1.5 * alpha
            pocket = 0.005 * (1.0 - alpha)
            t0 = max(0.0, ev[0] * spb + pocket + float(rng.normal(0.0, jit_ms / 1000.0)))
            starts.append(int(t0 * SR))

        prev_p = None
        for idx_ev, ev in enumerate(events):
            qb, dqb, p, vel, bnd, vib, artic, slide_in, rake, bend_mode, fb_mode, _ = ev
            s_idx = starts[idx_ev]
            dur_s = max(0.032, dqb * spb)
            alpha = float(np.clip((0.28 - dur_s) / 0.20, 0.0, 1.0))
            next_s_idx = starts[idx_ev + 1] if (idx_ev + 1 < len(starts)) else n_samples

            if rake and self.rake_noises:
                rk = self.rake_noises[int(rng.integers(0, len(self.rake_noises)))]
                place_mono(buf, rk[:int(0.022 * SR)], max(0, s_idx - int(0.020 * SR)), gain=0.18 * (vel / 110.0))

            # Always keep consistent string-zone mapping (single guitar neck continuity!)
            st, nf, base_m = self._choose_string(p, style="moore")
            use_art = artic
            if use_art == "auto":
                use_art = "soft" if vel < 74 else ("med" if vel < 100 else "hard")
            elif use_art == "legato":
                use_art = "ho" if (prev_p is not None and p > prev_p) else ("po" if (prev_p is not None and p < prev_p) else "soft")

            raw = self._get_sample(st, nf, use_art)
            # Adaptive smooth choke: tight 11 ms on rapid cascades, warm 24 ms overlap on slow singing notes
            choke_ms = 24.0 * (1.0 - alpha) + 11.0 * alpha
            choke_n = int(choke_ms / 1000.0 * SR)
            extra_tail = 0.50 if fb_mode in ("octave_2f", "fifth_3f") else (0.18 * (1.0 - alpha) + 0.05 * alpha)
            note_end_idx = min(min(n_samples, next_s_idx + choke_n), min(n_samples, s_idx + int((dur_s + extra_tail) * SR)))
            n_out = max(64, note_end_idx - s_idx)
            t = np.arange(n_out, dtype=np.float64) / SR

            semi_offset = np.zeros(n_out, dtype=np.float64)
            if abs(slide_in) > 1e-3:
                sl_dur = 0.080 * (1.0 - alpha) + 0.035 * alpha
                us = np.clip(t / sl_dur, 0.0, 1.0)
                semi_offset += slide_in * (1.0 - us * us * (3.0 - 2.0 * us))

            bend_finish_t = 0.0
            if abs(bnd) > 1e-3:
                rise_jitter = float(rng.uniform(0.93, 1.10))
                if bend_mode == "up":
                    b_del = 0.036
                    b_dur = min(max(0.140 * rise_jitter, dur_s * 0.22), 0.26)
                    ub = np.clip((t - b_del) / b_dur, 0.0, 1.0)
                    semi_offset += bnd * (ub * ub * (3.0 - 2.0 * ub))
                    bend_finish_t = b_del + b_dur
                elif bend_mode == "release":
                    t_up = min(0.18 * rise_jitter, dur_s * 0.25)
                    t_hold = min(0.32, dur_s * 0.34)
                    t_dn = min(0.20 * rise_jitter, dur_s * 0.25)
                    u1 = np.clip((t - 0.032) / max(t_up, 0.06), 0.0, 1.0)
                    u2 = np.clip((t - (0.032 + t_up + t_hold)) / max(t_dn, 0.06), 0.0, 1.0)
                    semi_offset += bnd * (u1 * u1 * (3.0 - 2.0 * u1) - u2 * u2 * (3.0 - 2.0 * u2))
                    bend_finish_t = 0.032 + t_up

            # GuitarSet-calibrated human vibrato on held notes (4.55 Hz, 265 ms clean-ring onset, +/-31c bloom)
            if vib > 1.0 and dur_s > 0.34:
                vib_c = min(float(vib) * 1.16, 32.0)
                vhz0 = 4.55 * float(rng.uniform(0.96, 1.04))
                v_start = max(0.255, bend_finish_t + 0.18)
                tv = np.maximum(0.0, t - v_start)
                u_v = np.clip(tv / 0.23, 0.0, 1.0)
                venv = u_v * u_v * (3.0 - 2.0 * u_v)
                inst_hz = vhz0 * (0.93 + 0.07 * np.clip(tv / 0.48, 0.0, 1.0))
                phase = 2.0 * np.pi * np.cumsum(inst_hz / SR) * (t >= v_start)
                semi_offset += (vib_c / 100.0) * venv * np.sin(phase)

            semi_total = float(p - base_m) + semi_offset
            ratio = np.power(2.0, semi_total / 12.0)
            pos = np.cumsum(ratio) - ratio[0]
            out = cubic_resample(raw.astype(np.float64), pos)

            env = np.ones(n_out, dtype=np.float64)
            atk_ms = 2.2 * (1.0 - alpha) + 0.85 * alpha
            atk_n = min(max(2, int(atk_ms / 1000.0 * SR)), n_out)
            env[:atk_n] = np.linspace(0.0, 1.0, atk_n)
            if next_s_idx < s_idx + int((dur_s + extra_tail) * SR) and next_s_idx > s_idx:
                c0 = max(atk_n, next_s_idx - s_idx)
                if n_out - c0 > 1:
                    env[c0:] *= np.cos(np.linspace(0.0, 0.5 * np.pi, n_out - c0)) ** 2
            else:
                r0 = min(n_out - 1, int(dur_s * SR))
                if n_out - r0 > 1:
                    env[r0:] *= np.exp(-np.linspace(0.0, 5.0, n_out - r0))

            sig = out * env * ((vel / 127.0) ** 0.72)

            if fb_mode in ("octave_2f", "fifth_3f") and dur_s >= 0.55:
                inst_midi = float(p) + semi_offset
                f_inst = 440.0 * np.power(2.0, (inst_midi - 69.0) / 12.0)
                rms_ref = float(np.sqrt(np.mean(sig[:min(n_out, int(0.25 * SR))] ** 2)) + 1e-5)
                mult = 2.0 if fb_mode == "octave_2f" else 3.0
                ph_fb = 2.0 * np.pi * np.cumsum(mult * f_inst / SR)
                fb_onset = max(0.35, bend_finish_t + 0.16)
                u_fb = np.clip((t - fb_onset) / max(0.45, dur_s * 0.48), 0.0, 1.0)
                fb_env = (u_fb * u_fb * (3.0 - 2.0 * u_fb)) * env
                sig = sig * (1.0 + 0.26 * u_fb) + np.sin(ph_fb) * fb_env * rms_ref * 0.78

            place_mono(buf, sig.astype(np.float32), s_idx, gain=1.0)
            prev_p = p

        return buf


def process_unified_4x_plexiblues_rig(di_mono: np.ndarray) -> np.ndarray:
    """ONE unified 4x-oversampled vintage Marshall Plexi + 4x12 U87/SM57 rig:
    warm Les Paul neck singing body (280/750 Hz) + clear baroque neck-pickup definition (1.35 kHz)
    so BOTH weeping slow bends and blazing 16th cascades live in one seamless sonic space!"""
    ir_sm57 = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "001a-SM57-V30-4x12.wav"), mono=True)
    ir_u87  = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_U87.wav"), mono=True)
    ir_441  = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_MD441.wav"), mono=True)
    for ir in (ir_sm57, ir_u87, ir_441):
        ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-8)

    pre = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=92.0),
        pb.PeakFilter(cutoff_frequency_hz=300.0, gain_db=3.6, q=0.85),   # Gary Moore neck-pickup warmth
        pb.PeakFilter(cutoff_frequency_hz=760.0, gain_db=3.4, q=1.0),    # Singing vocal mid
        pb.PeakFilter(cutoff_frequency_hz=1380.0, gain_db=2.8, q=1.15),  # Yngwie baroque note definition
        pb.LowpassFilter(cutoff_frequency_hz=3350.0),
    ])
    x = run_pb(pre, di_mono.astype(np.float32))
    x4 = resample_poly(x.astype(np.float64), 4, 1)
    amp4 = _tube_amp_with_sag(x4.astype(np.float32), drive1=2.55, drive2=1.72, sag_amt=0.31)
    amp = resample_poly(amp4.astype(np.float64), 1, 4)[:len(di_mono)].astype(np.float32)

    cab = (0.50 * fftconvolve(amp, ir_u87, mode="full")[:len(amp)] +
           0.32 * fftconvolve(amp, ir_sm57, mode="full")[:len(amp)] +
           0.18 * fftconvolve(amp, ir_441, mode="full")[:len(amp)]).astype(np.float32)
    cab /= (np.max(np.abs(cab)) + 1e-8)

    post = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=95.0),
        pb.LowpassFilter(cutoff_frequency_hz=3550.0),
        pb.Compressor(threshold_db=-15.5, ratio=2.1, attack_ms=14.0, release_ms=135.0),
        pb.Delay(delay_seconds=SPB * 0.50, feedback=0.18, mix=0.12),
        pb.Reverb(room_size=0.68, damping=0.64, wet_level=0.24, dry_level=0.84, width=0.92),
    ])
    out = run_pb(post, np.stack([cab, cab], axis=1))
    return out * (0.86 / (np.max(np.abs(out)) + 1e-8))


# ==============================================================================
# 2. ORGANIC CONTINUOUS COMPOSER (MULTI-BAR ARCS, CROSS-BARLINE FLOW, BREATHS!)
# ==============================================================================
def _ev(qb, dqb, p, vel, bnd=0.0, vib=0.0, art="med", sl=0.0, rake=False, bm="up", fb="none", tag="flow"):
    return (float(qb), float(dqb), int(p), int(vel), float(bnd), float(vib),
            str(art), float(sl), bool(rake), str(bm), str(fb), str(tag))


def _nearest_i(p: int, grid: List[int]) -> int:
    return int(np.argmin([abs(g - p) for g in grid]))


def _emit_accel_run(
    events: List[tuple],
    t_start: float,
    t_end: float,
    pitches: List[int],
    curve: str = "accel",  # "accel" | "decel" | "arch" | "even"
    vel_lo: int = 86,
    vel_hi: int = 112,
    tag: str = "flow_run",
) -> None:
    """Places `pitches` across [t_start, t_end] with ORGANIC rubato / rhythmic morphing
    (gradually accelerating from 8ths -> triplets -> 16ths, or decelerating out of a run!)
    instead of switching abruptly between two fixed grid speeds!"""
    n = len(pitches)
    if n <= 0:
        return
    # Weight each note's relative duration cleanly
    u = np.linspace(0.0, 1.0, n)
    if curve == "accel":
        # Starts ~1.85x slower (singing 8th/triplet feel) -> flows smoothly to crisp 16ths!
        w = 1.85 - 1.15 * (u ** 0.85)
    elif curve == "decel":
        # Exits fast 16ths -> smoothly widens into relaxed singing blues triplets!
        w = 0.72 + 1.15 * (u ** 1.15)
    elif curve == "arch":
        # Slower entry -> fast sparkling center -> relaxed landing into the crying bend!
        w = 1.45 - 0.75 * np.sin(np.pi * u)
    else:
        w = np.ones(n)
    durs = (t_end - t_start) * (w / float(np.sum(w)))
    cur_t = t_start
    for k, (mp, d) in enumerate(zip(pitches, durs)):
        frac = k / max(1, n - 1)
        vel = int(np.clip(round(vel_lo + (vel_hi - vel_lo) * frac + (5 if k % 4 == 0 else -2)), 76, 118))
        art = "hard" if (k == 0 or k % 4 == 0) else "legato"
        events.append(_ev(cur_t, max(0.06, float(d) * 0.96), mp, vel, art=art, tag=tag))
        cur_t += float(d)


def compose_organic_nested_solo(mode: str = "balanced") -> Tuple[List[tuple], Dict]:
    """Composes ONE continuous, non-segmented 16-bar solo where Gary Moore's slow crying bends
    and Yngwie's baroque neoclassical runs breathe inside 4 organic multi-bar arcs!
      Modes:
        - 'balanced'         : Sweet-spot organic flow (triplets -> 16th runs -> crying bends + real breaths)
        - 'virtuoso'         : Higher neoclassical density with long cross-barline arcs (still 0 mechanical bar cuts!)
        - 'bible_college'    : Reverent pure Gary Moore church blues (Bars 0-3) organically blooming across
                               barlines into full baroque blues storm over Hammond church organ!
    """
    evs: List[tuple] = []
    aeo = D_NAT_MIN_GRID
    hm  = D_HARM_MIN_GRID
    dim = DIM7_GRID

    def _walk_scale(grid, p_a, p_b, n_steps, wave=0):
        ia, ib = _nearest_i(p_a, grid), _nearest_i(p_b, grid)
        if n_steps <= 1:
            return [grid[ia]]
        out = []
        for k in range(n_steps):
            frac = k / float(n_steps - 1)
            base = ia + frac * (ib - ia)
            if wave > 0 and 0 < k < n_steps - 1:
                # Subtle baroque 4-note inflection inside the flowing melodic line
                w_off = [0, 1, 0, -1][k % 4] * (1 if wave == 1 else 1)
                idx = int(round(base)) + w_off
            else:
                idx = int(round(base))
            out.append(grid[max(0, min(len(grid) - 1, idx))])
        return out

    # ==========================================================================
    # PHRASE 1 (Bars 0..3: Dm9 -> Dm7 -> Gm7 -> Gm9)
    # Soulful Gary Moore opening that breathes across Bar 0->1, slips ONE gentle
    # baroque turn inside Bar 1 (not at the barline!), breathes cleanly on Bar 2,
    # then glides across Bar 2->3 into a crying A4->Bb4 bend!
    # ==========================================================================
    # Bar 0 (0.0 -> 3.0): Singing blues entrance (pickup F4 -> crying G4->A4 bend -> warm descent F4 -> E4 -> D4)
    evs.append(_ev(0.00, 0.35, 65, 92,  art="med",  sl=-2.0, tag="blues_pickup"))
    evs.append(_ev(0.38, 1.95, 67, 108, bnd=2.0, vib=29.0, art="hard", rake=True, bm="up", tag="moore_bend"))
    if mode == "bible_college":
        # Pure solemn church blues opening on Bars 0..3 (zero shred yet!)
        evs.append(_ev(2.50, 0.65, 65, 92, art="med", tag="blues_phrase"))
        evs.append(_ev(3.25, 0.65, 64, 88, art="soft", tag="blues_phrase"))
        evs.append(_ev(4.00, 2.55, 62, 102, vib=30.0, art="med", sl=-2.0, tag="moore_hold"))
        # Real breathing rest from 6.6 -> 7.65!
        evs.append(_ev(7.65, 0.32, 62, 86, art="soft", tag="blues_pickup"))
        evs.append(_ev(8.00, 2.65, 65, 108, bnd=2.0, vib=29.0, art="hard", rake=True, bm="release", tag="moore_bend"))
        # Another lush breath from 10.7 -> 11.55!
        evs.append(_ev(11.55, 0.42, 67, 94, art="med", tag="blues_pickup"))
        evs.append(_ev(12.00, 2.65, 69, 108, bnd=1.0, vib=30.0, art="hard", bm="up", tag="moore_bend"))
        # Gentle sighing breath at 14.7 -> 15.5 before Phrase 2 wakes up!
    else:
        # Organic blues-to-baroque phrasing crossing Bar 0 -> Bar 1!
        # Decelerating gentle baroque sigh right out of the A4 bend (69 -> 70 -> 69 -> 67 -> 65 -> 64 -> D4!)
        if mode == "virtuoso":
            p_p1 = [69, 70, 69, 67, 65, 67, 65, 64, 65, 64]
            _emit_accel_run(evs, 2.40, 3.95, p_p1, curve="arch", vel_lo=88, vel_hi=102, tag="yngwie_flow")
        else:
            p_p1 = [69, 70, 69, 67, 65, 64]
            _emit_accel_run(evs, 2.42, 3.95, p_p1, curve="decel", vel_lo=88, vel_hi=98, tag="yngwie_flow")
        # Lands smoothly on warm D4 hold on Bar 1 (4.00 -> 5.85), then REAL BREATHING REST (5.9 -> 6.85)!
        evs.append(_ev(4.00, 1.85, 62, 102, vib=29.0, art="med", tag="moore_hold"))
        # Organic accelerating pickup crossing Bar 1 -> Bar 2 (6.85 -> 7.98) straight into weeping F4->G4 bend!
        n_up1 = 10 if mode == "virtuoso" else 6
        _emit_accel_run(evs, 6.85, 7.96, _walk_scale(aeo, 62, 65, n_up1, wave=1), curve="accel", vel_lo=82, vel_hi=106, tag="yngwie_flow")
        # Bar 2 (Gm7): Weeping F4->G4->F4 release bend (8.00 -> 10.35), then REAL BREATH (10.4 -> 11.2)!
        evs.append(_ev(8.00, 2.35, 65, 110, bnd=2.0, vib=29.0, art="hard", rake=True, bm="release", tag="moore_bend"))
        # Cross-barline lyrical triplet/16th climb from F4 (65) -> G4 -> A4 -> into Bar 3 A4->Bb4 bend!
        n_up2 = 11 if mode == "virtuoso" else 7
        _emit_accel_run(evs, 11.15, 12.22, _walk_scale(aeo, 65, 67, n_up2, wave=1), curve="accel", vel_lo=84, vel_hi=108, tag="yngwie_flow")
        # Notice: Bar 3 bend lands slightly SYNCOPATED at beat 12.25 (not mechanically on 12.00!)
        evs.append(_ev(12.25, 2.25, 69, 108, bnd=1.0, vib=30.0, art="hard", bm="up", tag="moore_bend"))
        # Breathing space 14.55 -> 15.15 before Phrase 2 launches!

    # ==========================================================================
    # PHRASE 2 (Bars 4..7: C9 -> Fmaj7 -> Bbmaj7 -> A7b9)
    # ONE sweeping 4-bar organic acceleration across ALL 4 barlines:
    # starts crying on C9 -> rolls through triplets across Bar 4->5 -> blooms into
    # flowing 16th baroque waves across Bar 5->6 -> mid-bar crying D5 bend on Bar 6 ->
    # ignites A7b9 C#dim7 sweep crossing Bar 7->8 into Moore's weeping C#5->D5 climax!
    # ==========================================================================
    # Pickup crossing Bar 3 -> Bar 4 (15.15 -> 15.96) directly into C9 bend Bb4->C5!
    p_pickup2 = [67, 69] if mode == "bible_college" else [70, 69, 67, 69]
    _emit_accel_run(evs, 15.20, 15.96, p_pickup2, curve="accel", vel_lo=84, vel_hi=104, tag="blues_pickup")
    # Bar 4 (C9): Crying Bb4->C5 bend (16.00 -> 17.90) — pure Aeolian C natural!
    evs.append(_ev(16.00, 1.90, 70, 112, bnd=2.0, vib=30.0, art="hard", rake=True, bm="up", tag="moore_bend"))
    # Organic smooth melodic descent across Bar 4 -> Bar 5 (C5 -> Bb4 -> A4 -> G4 -> F4 -> G4 -> A4!)
    # NO sudden speed jump: starts as singing 8th notes & gradually weaves into baroque triplets!
    p_b45 = [72, 70, 69, 67, 65, 67, 69, 70, 69] if mode != "virtuoso" else [72, 70, 69, 70, 69, 67, 65, 67, 69, 70, 72, 70, 69]
    _emit_accel_run(evs, 17.98, 20.45, p_b45, curve="arch", vel_lo=90, vel_hi=106, tag="yngwie_flow")
    # Bar 5 (Fmaj7): Singing A4 lyrical hold on beat 20.50 (mid-bar anchor, crossing smoothly!)
    evs.append(_ev(20.50, 1.55, 69, 102, vib=29.0, art="med", tag="moore_hold"))
    # Accelerating Aeolian baroque wave climbing across Bar 5 -> Bar 6 (22.10 -> 24.48) straight into mid-bar C5->D5 bend!
    n_b56 = 16 if mode == "virtuoso" else (11 if mode == "balanced" else 9)
    _emit_accel_run(evs, 22.10, 24.46, _walk_scale(aeo, 69, 70, n_b56, wave=1), curve="accel", vel_lo=86, vel_hi=112, tag="yngwie_flow")
    # Bar 6 (Bbmaj7): Syncopated beat 24.50 crying bend C5->D5 (24.50 -> 26.55)
    evs.append(_ev(24.50, 2.05, 72, 114, bnd=2.0, vib=30.0, art="hard", rake=True, bm="up", tag="moore_bend"))
    # Smooth stepwise bridge from D5 (74) -> C5 -> Bb4 -> A4 -> G4 -> Bb4 -> C#5 across Bar 6->7 into A7b9!
    _emit_accel_run(evs, 26.62, 27.96, [74, 72, 70, 69, 70, 72], curve="decel", vel_lo=92, vel_hi=108, tag="yngwie_flow")
    # Bar 7 (A7b9 — NEOCLASSICAL PORTAL!): Dramatic C#5 hold (28.00 -> 29.25) that erupts seamlessly
    # into an accelerating C#dim7 -> D Harmonic Minor sweep crossing the barline straight into Bar 8!
    evs.append(_ev(28.00, 1.25, 73, 112, vib=24.0, art="hard", sl=-1.0, tag="moore_hold"))
    if mode == "virtuoso":
        # Full two-octave baroque C#dim7 sweep: C#5 -> Bb4 -> G4 -> E4 -> G4 -> Bb4 -> C#5 -> E5 -> G5 -> E5 -> C#5 -> Bb4 -> A4 -> Bb4 -> [C#5->D5 bend!]
        p_sw1 = [73, 70, 67, 64, 67, 70, 73, 76, 79, 76, 73, 70, 69, 70, 73, 70, 69, 70]
        # Wait: keep it strictly climbing cleanly at the end: down to E4 then blazing straight UP to Bb4 -> [Moore C#5->D5!]
        p_sw1 = [73, 70, 67, 64, 67, 70, 73, 76, 73, 70, 67, 69, 70, 73, 70, 73]
        # Even cleaner iconic Yngwie sweep ending on A4 -> Bb4 right below Moore's C#5->D5!
        p_sw1 = [73, 70, 67, 64, 67, 70, 73, 76, 79, 76, 73, 70, 69, 70]
    else:
        p_sw1 = [73, 70, 67, 64, 67, 70, 73, 76, 73, 70, 69, 70]
    _emit_accel_run(evs, 29.30, 31.96, p_sw1, curve="accel", vel_lo=94, vel_hi=118, tag="yngwie_dim7")

    # ==========================================================================
    # PHRASE 3 (Bars 8..11: Dm9 -> Dm7 -> Gm7 -> Gm9)
    # High-register crying climax + REAL BREATHING SPACE + continuous 2.5-bar singing arc!
    # ==========================================================================
    # Bar 8 (Dm9): Moore catches Yngwie's C#5 -> bends +1.0 to D5 with LUSH OCTAVE FEEDBACK (32.00 -> 35.10)!
    # Notice: NO shred in Bar 8! Let the weeping octave feedback ring for 3 full beats + 1 beat of pure silence!
    evs.append(_ev(32.00, 3.10, 73, 118, bnd=1.0, vib=32.0, art="hard", rake=True, bm="up", fb="octave_2f", tag="moore_bend"))
    # Pure breathing silence 35.15 -> 36.45! (Makes the next entrance feel human and electric!)

    # Bar 9 (Dm7): Enters smoothly mid-bar (36.50) on singing E5->F5 crying bend -> rolls organically into
    # an ascending Aeolian baroque cascade crossing Bar 9 -> Bar 10 right into high G5->A5 bend!
    evs.append(_ev(36.50, 1.45, 76, 110, bnd=1.0, vib=28.0, art="hard", bm="up", tag="moore_bend"))
    n_b910 = 14 if mode in ("virtuoso", "bible_college") else 9
    _emit_accel_run(evs, 38.02, 40.22, _walk_scale(aeo, 77, 77, n_b910, wave=1), curve="accel", vel_lo=88, vel_hi=114, tag="yngwie_flow")
    # Bar 10 (Gm7): Screaming high G5->A5 (+2, fifth feedback!) landing at 40.25 -> holds until 42.35
    evs.append(_ev(40.25, 2.10, 79, 118, bnd=2.0, vib=31.0, art="hard", rake=True, bm="up", fb="fifth_3f", tag="moore_bend"))
    # Flowing neoclassical pedal-point exhale descending across Bar 10 -> Bar 11 (42.42 -> 44.72) into warm Bb5/A5!
    if mode in ("virtuoso", "bible_college"):
        # High A5 pedal (81) alternating smoothly with descending scale (79, 77, 76, 74) then climbing back to G5->A5!
        p_ped = [81, 79, 81, 77, 81, 76, 77, 79, 81, 79, 77, 79]
    else:
        p_ped = [81, 79, 81, 77, 76, 77, 79]
    _emit_accel_run(evs, 42.42, 44.70, p_ped, curve="decel", vel_lo=94, vel_hi=106, tag="yngwie_pedal")
    # Bar 11 (Gm9): Singing A5->Bb5 crying bend at beat 44.75 -> 46.65, followed by crisp half-bar breath!
    evs.append(_ev(44.75, 1.90, 81, 110, bnd=1.0, vib=30.0, art="hard", bm="up", tag="moore_bend"))

    # ==========================================================================
    # PHRASE 4 (Bars 12..15 -> Climax: C9 -> Fmaj7 -> Bbmaj7 -> A7b9 -> Dm9!)
    # High crying C6 bend -> 2-bar unbroken accelerating cathedral storm crossing
    # Bars 13->14->15 -> final blistering C#dim7 sweep -> weeping C#6->D6 feedback!
    # ==========================================================================
    # Bar 12 (C9): High crying Bb5->C6 (+2, octave feedback!) with real breathing room after it!
    evs.append(_ev(47.65, 0.32, 81, 96, art="med", tag="blues_pickup"))
    evs.append(_ev(48.00, 2.55, 82, 118, bnd=2.0, vib=32.0, art="hard", rake=True, bm="up", fb="octave_2f", tag="moore_bend"))
    # Breath 50.60 -> 51.35!
    # Continuous 2-bar baroque climb from Bar 12.85 -> Bar 13 (Fmaj7) -> Bar 14 (Bbmaj7)!
    # Starts gently as lyrical 8ths around A5 (81) -> blossoms smoothly across Bar 13->14 into rapid Aeolian cascade!
    evs.append(_ev(51.35, 0.62, 81, 100, art="med", tag="blues_phrase"))
    evs.append(_ev(52.00, 1.35, 81, 106, vib=28.0, art="med", tag="moore_hold"))
    # Unbroken accelerating baroque wave from 53.40 -> 56.46 crossing Bar 13 -> Bar 14 straight into C6->D6 bend!
    n_storm = 22 if mode in ("virtuoso", "bible_college") else 14
    p_storm = _walk_scale(aeo, 81, 82, n_storm, wave=1)
    # Give the storm a dramatic mid-phrase dip down to F5 (77) then soaring climb up to Bb5 (82) -> [Moore C6->D6!]
    if mode in ("virtuoso", "bible_college"):
        p_storm = [81, 79, 77, 79, 81, 82, 81, 79, 77, 76, 77, 79, 81, 82, 84, 82, 81, 79, 81, 82]
    _emit_accel_run(evs, 53.42, 56.46, p_storm, curve="accel", vel_lo=88, vel_hi=116, tag="yngwie_flow")
    # Bar 14 (Bbmaj7): Syncopated high weeping C6->D6 bend (56.50 -> 58.60)
    evs.append(_ev(56.50, 2.10, 84, 118, bnd=2.0, vib=31.0, art="hard", rake=True, bm="up", tag="moore_bend"))
    # Smooth melodic bridge across Bar 14->15 (D6 -> C6 -> Bb5 -> A5 -> Bb5 -> C6) into A7b9!
    _emit_accel_run(evs, 58.66, 59.96, [86, 84, 82, 81, 82, 84], curve="decel", vel_lo=96, vel_hi=112, tag="yngwie_flow")
    # Bar 15 (A7b9): Dramatic C#6 (85) tension hold (60.00 -> 61.15) -> FINAL BLAZING C#dim7 SWEEP -> C#6->D6 CLIMAX!
    evs.append(_ev(60.00, 1.15, 85, 116, vib=25.0, art="hard", sl=-1.0, tag="moore_hold"))
    if mode in ("virtuoso", "bible_college"):
        p_sw2 = [85, 82, 79, 76, 73, 76, 79, 82, 85, 88, 85, 82, 81, 82]
    else:
        p_sw2 = [85, 82, 79, 76, 79, 82, 85, 82, 81, 82]
    _emit_accel_run(evs, 61.20, 63.96, p_sw2, curve="accel", vel_lo=96, vel_hi=120, tag="yngwie_dim7")
    # Bar 16 Climax (Dm9): Final weeping C#6 -> D6 (+1.0) octave-feedback resolution!
    evs.append(_ev(64.00, 3.70, 85, 124, bnd=1.0, vib=33.0, art="hard", rake=True, bm="up", fb="octave_2f", tag="moore_climax"))

    # Compute continuous-flow & anti-segmentation audit metrics!
    evs.sort(key=lambda x: x[0])
    iois = np.diff([e[0] for e in evs]) * SPB
    # Smoothness of speed changes: fraction of adjacent note transitions with smooth IOI ratio <= 2.5x
    # (vs segmented v2 which jumps abruptly from 1.5s holds straight to 0.06s 32nds = 25x ratio!)
    ioi_ratios = np.maximum(iois[1:], 1e-3) / np.maximum(iois[:-1], 1e-3)
    ioi_ratios = np.maximum(ioi_ratios, 1.0 / ioi_ratios)
    smooth_trans_pct = round(100.0 * float(np.mean(ioi_ratios <= 2.5)), 1)
    # Count cross-barline connected notes (note starts in bar b and next note starts <= 0.35 beats into bar b+1)
    cross_barlines = 0
    for k in range(len(evs) - 1):
        b0 = int(evs[k][0] // 4.0)
        b1 = int(evs[k + 1][0] // 4.0)
        if b1 == b0 + 1 and (evs[k + 1][0] - (evs[k][0] + evs[k][1])) < 0.25:
            cross_barlines += 1
    # Count real breathing rests (>= 0.65 beats of open space between consecutive note ends and starts)
    breaths = sum(1 for k in range(len(evs) - 1) if (evs[k + 1][0] - (evs[k][0] + evs[k][1])) >= 0.55)
    # Count chord-scale lock %
    in_sc = 0
    for e in evs:
        b = min(N_BARS - 1, int(e[0] // 4.0))
        grid = hm if BAR_SCALE_MODE[b] == "harm_min" else aeo
        valid = {g % 12 for g in grid}
        if e[2] % 12 in valid or (e[4] > 0 and int(round(e[2] + e[4])) % 12 in valid):
            in_sc += 1
    n_bends = sum(1 for e in evs if e[4] > 0.0)
    n_flow = sum(1 for e in evs if "yngwie" in e[11])
    max_nps = round(float(1.0 / max(0.05, float(np.min(iois)))), 2)

    stats = dict(
        mode=mode,
        total_notes=len(evs),
        crying_bends=n_bends,
        nested_flow_notes=n_flow,
        peak_instant_nps=max_nps,
        chord_scale_lock_pct=round(100.0 * in_sc / max(1, len(evs)), 1),
        cross_barline_phrases=cross_barlines,
        breathing_rests=breaths,
        smooth_tempo_transitions_pct=smooth_trans_pct,
        n_amp_rigs=1,
    )
    return evs, stats


def main():
    t0 = time.time()
    print("=== NESTED STYLE PROJECTION v3: ORGANIC CONTINUOUS ONE-GUITAR FLOW ===", flush=True)
    guitar = ContinuousVirtuosoGuitarEngine()
    n_samples = int((N_BARS * 4.0 + 4.8) * SPB * SR)

    dr_std, bs_std, org_std = render_clean_slow_blues_backing(n_samples, church_mode=False)
    dr_ch,  bs_ch,  org_ch  = render_clean_slow_blues_backing(n_samples, church_mode=True)

    tracks = [
        ("01_v3_organic_balanced_flow",
         "01. Organic Balanced Flow (One Guitar, Cross-Barline Arcs & Real Breaths)",
         "One unified Marshall Plexi guitar smoothly morphing between crying Gary Moore bends, triplets, flowing 16th baroque lines crossing barlines, real breathing rests, and A7b9 dim7 sweeps.",
         "balanced", False, 501),
        ("02_v3_organic_virtuoso_cathedral",
         "02. Organic Virtuoso Cathedral (Continuous Accelerating Baroque-Blues Arcs)",
         "Higher-density multi-bar neoclassical cascades and pedal-point exhales woven seamlessly across barlines into the exact same crying bends and breathing silences — zero mechanical bar-splitting!",
         "virtuoso", False, 502),
        ("03_v3_bible_college_continuous",
         "03. 'Kicked Out of Bible College' v3 (Hammond Church Organ -> Seamless Baroque Storm)",
         "Opens with pure solemn church blues over Hammond organ (Bars 1-4), then continuously accelerates across barlines into a full virtuoso baroque-blues storm without a single spliced cut!",
         "bible_college", True, 503),
    ]

    summary_rows = []
    plot_cache = {}
    for slug, title, desc, mode, is_church, sd in tracks:
        print(f"\n  Composing & rendering [{slug}] ({mode})...", flush=True)
        evs, st = compose_organic_nested_solo(mode=mode)
        plot_cache[mode] = (evs, st)

        # ONE continuous guitar voice -> ONE unified 4x-oversampled Marshall Plexi rig!
        di = guitar.render_continuous_virtuoso(evs, n_samples, BPM, seed=sd)
        lead_st = process_unified_4x_plexiblues_rig(di)
        lead_st = carve_lead_clarity(lead_st, BPM, delay_mix=0.08, rev_wet=0.12)

        dr, bs, org = (dr_ch, bs_ch, org_ch) if is_church else (dr_std, bs_std, org_std)
        if is_church:
            dr_env = np.ones(n_samples, dtype=np.float32)
            bar4_s = int(4 * 4.0 * SPB * SR)
            dr_env[:bar4_s] = 0.10
            xf = int(0.45 * SR)
            dr_env[bar4_s - xf:bar4_s] = np.linspace(0.10, 1.0, xf)
            dr = dr * dr_env[:, None]

        bed_raw = 0.54 * dr + 0.52 * bs + (0.62 if is_church else 0.44) * org
        bed_carved = carve_midrange_bed(bed_raw, hp_hz=42.0, lp_hz=4400.0)
        bed_ducked = smooth_envelope_duck(bed_carved, lead_st.mean(axis=1), duck_db=-3.8)

        mix = 0.96 * lead_st + 0.82 * bed_ducked
        wav_p = os.path.join(WAV_DIR, f"{slug}.wav")
        mp3_p = os.path.join(MP3_DIR, f"{slug}.mp3")
        mastered = clean_master_save(mix, wav_p, target_peak=0.89, gentle_glue=True)
        wav_file_to_mp3(wav_p, mp3_p)

        aud = audit_clean_audio(mastered)
        row = dict(slug=slug, title=title, desc=desc, wav=wav_p, mp3=mp3_p,
                   dur_sec=round(n_samples / SR, 1), **st, **aud)
        summary_rows.append(row)
        print(f"    -> {wav_p} ({row['dur_sec']}s) | Notes={st['total_notes']} | CrossBar={st['cross_barline_phrases']} | "
              f"Breaths={st['breathing_rests']} | SmoothSpeedTrans={st['smooth_tempo_transitions_pct']}% | "
              f"ScaleLock={st['chord_scale_lock_pct']}% | Peak={st['peak_instant_nps']}nps | Clicks={aud['click_spikes']}", flush=True)

    # Plot 2-panel Organic Continuous Flow vs. Rhythmic Acceleration Curve!
    fig, axes = plt.subplots(2, 1, figsize=(14.4, 7.6), dpi=160, facecolor="#0b1120",
                             gridspec_kw={"height_ratios": [1.65, 1.0]})
    fig.suptitle("Nested Style Projection v3: Organic Continuous One-Guitar Flow (Cross-Barline Arcs, Rubato Acceleration & Real Breaths)",
                 fontsize=11.8, fontweight="bold", color="#f8fafc", y=0.97)
    for ax in axes:
        ax.set_facecolor("#131c31"); ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.title.set_color("#7dd3fc"); ax.grid(True, color="#334155", alpha=0.35, ls="--")

    ax0 = axes[0]
    evs_v, st_v = plot_cache["virtuoso"]
    # Draw continuous connecting melodic ribbon across adjacent notes (broken ONLY at real breathing rests!)
    for k in range(len(evs_v) - 1):
        e0, e1 = evs_v[k], evs_v[k + 1]
        gap = e1[0] - (e0[0] + e0[1])
        if gap < 0.45:
            p0_end = e0[2] + (e0[4] if e0[9] != "release" else 0.0)
            ax0.plot([(e0[0] + e0[1]) / 4.0, e1[0] / 4.0], [p0_end, e1[2]], color="#64748b", lw=1.2, alpha=0.65, zorder=2)
    for e in evs_v:
        qb, dqb, p, _, bnd, _, _, _, _, bm, _, tag = e
        bx, bw = qb / 4.0, dqb / 4.0
        if bnd > 0.0 or "moore" in tag:
            p_end = p + (bnd if bm != "release" else 0.0)
            ax0.plot([bx, bx + bw], [p, p_end], color="#f59e0b", lw=4.6, solid_capstyle="round", zorder=4)
            ax0.scatter([bx], [p], color="#fef08a", s=30, zorder=5, edgecolors="#b45309", lw=0.7)
        else:
            col = "#f43f5e" if "dim7" in tag else ("#a78bfa" if "pedal" in tag else ("#34d399" if "blues" in tag else "#38bdf8"))
            ax0.scatter([bx], [p], color=col, s=19, alpha=0.92, zorder=3)
    # Shade real breathing rests!
    for k in range(len(evs_v) - 1):
        e0, e1 = evs_v[k], evs_v[k + 1]
        gap = e1[0] - (e0[0] + e0[1])
        if gap >= 0.55:
            ax0.axvspan((e0[0] + e0[1]) / 4.0, e1[0] / 4.0, color="#10b981", alpha=0.14, zorder=1)
            ax0.text(((e0[0] + e0[1]) + e1[0]) / 8.0, 60.2, "breath", ha="center", color="#34d399", fontsize=7.0, style="italic")

    for bi in range(N_BARS):
        _, _, clbl, _ = CHORDS_16[bi]
        is_hm = (BAR_SCALE_MODE[bi] == "harm_min")
        ax0.axvline(bi, color="#475569", lw=0.6, alpha=0.45)
        ax0.text(bi + 0.5, 88.2, f"{clbl}\n({'C#' if is_hm else 'C'})", ha="center", va="bottom",
                 color="#fb7185" if is_hm else "#94a3b8", fontsize=7.2, fontweight="bold")
    ax0.plot([], [], color="#f59e0b", lw=4.5, label="Crying Gary Moore Bends & Holds (Same Guitar!)")
    ax0.scatter([], [], color="#38bdf8", s=22, label="Accelerating Baroque / Aeolian Cross-Barline Flow")
    ax0.scatter([], [], color="#f43f5e", s=22, label="A7b9 C#dim7 Sweeps -> C#->D Climax Bend")
    ax0.axvspan(-5, -4, color="#10b981", alpha=0.22, label="Real Breathing Rests (Organ & Band Space)")
    ax0.set_xlim(-0.2, 16.9); ax0.set_ylim(59.0, 92.5)
    ax0.set_ylabel("MIDI Pitch", color="#e2e8f0", fontweight="bold")
    ax0.set_title(
        f"1. v3 Continuous Melodic Ribbon (Track 2): ONE Guitar Rig | {st_v['cross_barline_phrases']} Cross-Barline Phrases | "
        f"{st_v['breathing_rests']} Breathing Rests | {st_v['smooth_tempo_transitions_pct']}% Smooth Speed Transitions",
        fontweight="bold",
    )
    ax0.legend(loc="lower right", fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", ncol=2)

    # Panel 2: Instantaneous Local Note Speed Curve (Smooth Organic Waves instead of Square-Wave Bar Switching!)
    ax1 = axes[1]
    for mode, (col, lbl) in [
        ("balanced", ("#10b981", "01. Organic Balanced Flow")),
        ("virtuoso", ("#38bdf8", "02. Organic Virtuoso Cathedral")),
        ("bible_college", ("#f43f5e", "03. 'Bible College' Organ -> Baroque Storm")),
    ]:
        ev_m, _ = plot_cache[mode]
        t_grid = np.linspace(0.0, 16.5, 320)
        # Smooth Gaussian kernel density estimate of instantaneous note rate (sigma = 0.45 beats)
        onsets = np.array([e[0] for e in ev_m])
        kde_nps = np.zeros_like(t_grid)
        sig = 0.45
        for i_t, tb in enumerate(t_grid):
            w = np.exp(-0.5 * ((onsets - tb * 4.0) / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi))
            kde_nps[i_t] = float(np.sum(w)) / SPB
        ax1.plot(t_grid, kde_nps, lw=2.2, color=col, label=lbl, alpha=0.92)
    ax1.set_xlim(0.0, 16.5); ax1.set_ylim(0.0, 11.5)
    ax1.set_xlabel("Bar Number (Notice Organic Multi-Bar Waves & Breathing Valleys — No Cookie-Cutter Bar-by-Bar Toggle!)",
                   color="#e2e8f0", fontweight="bold")
    ax1.set_ylabel("Smooth Local Density (nps)", color="#e2e8f0", fontweight="bold")
    ax1.set_title("2. Organic Speed Morphing & Multi-Bar Breathing Envelope Across All 3 v3 Tracks", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", ncol=3)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig_p = os.path.join(OUT_DIR, "nested_yngwie_on_moore_v3_flow.png")
    fig.savefig(fig_p, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    out_j = os.path.join(OUT_DIR, "nested_yngwie_on_moore_v3_summary.json")
    with open(out_j, "w") as f:
        json.dump(dict(bpm=BPM, n_bars=N_BARS, runtime_sec=round(time.time() - t0, 1), tracks=summary_rows), f, indent=2)
    print(f"\nALL 3 v3 ORGANIC FLOW TRACKS COMPLETE ({round(time.time() - t0, 1)}s) -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
