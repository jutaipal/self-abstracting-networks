"""Expressive Electric Blues Guitar Engine (Zero-AI Physical DSP):
Adds TRUE electric guitar vocal expressiveness that was missing from straight-note MIDI playback:
  1. Vocal S-Curve Bends (`bend_up` +1/+2 semitones over 0.25-0.42s with top-of-bend wide vibrato!)
  2. Crying Bend-and-Release (`bend_release`: 0 -> +2.0 -> 0!)
  3. Microtonal Blues 3rd/7th Curl (`blues_curl`: +0.38 semitone vocal smear!)
  4. Two-String Unison Bend (`unison_bend`: fixed target string + second string bending UP +2
     semitones into raw acoustic beating & tube intermodulation!)
  5. Wide Asymmetric Finger Vibrato (`55-88 cents`, pulsing UPWARD from pitch with natural 0.10s onset!)
  6. Physical Guitar-to-Cabinet Harmonic Feedback Bloom (`2*f(t)` Octave & `3*f(t)` Octave+5th):
     Phase-locked continuously to the bent/vibrato instantaneous pitch `f(t)` and injected PRE-AMP
     into the nonlinear tube overdrive + 4x12 Marshall/Boogie cabinet IR so it genuinely blooms,
     growls, and sings like Gary Moore's *Parisienne Walkways* & Carlos Santana's *Europa*!

Outputs (44.1 kHz Stereo WAV on LAN + MP3 on CDN + Interactive Jukebox):
  00_AB_Blues_PlainNotes_vs_Bends_Vibrato_Feedback.wav
  01_Expressive_QA_GaryMoore_BendsFeedback_vs_AlexiLaiho_Shred.wav
  02_Expressive_QA_Santana_SustainFeedback_vs_Yngwie_Shred.wav
"""

import glob
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import List, Tuple

import numpy as np
from scipy.signal import fftconvolve
import pedalboard as pb

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from run_track_ap_g3_duet_and_trio_authentic import (
    SR, STUDIO_DIR, load_audio, cubic_resample, place_mono,
    RealGrowlyBass, MultiSampleKeyboards, master_save, audit_wav,
)
from run_track_ar_world_summit_fast_shred import (
    WorldGuitarEngine, WorldPercussionDrums, process_world_rig, render_world_bass,
)
from run_track_aq_long_qa_g3_contrast import render_organ_pad_simple

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR,
    extract_lead_guitar_from_midi,
    tokenize_guitar_solo,
    extract_artist_motif_bank,
    snap_to_scale,
    harmonize_in_scale,
)
from signed_recursive_autoseed.g3_shredders_map_and_zero_ai_qa_duels import (
    GUITARIST_PROFILES,
    verify_qa_dependence_permutation_test,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/g3_expressive_blues_feedback"
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)


# ==============================================================================
# 1. PHYSICAL BENDS, ASYMMETRIC VIBRATO, UNISON BENDS & HARMONIC FEEDBACK ENGINE
# ==============================================================================
class ExpressiveBluesFeedbackEngine(WorldGuitarEngine):
    """Extends WorldGuitarEngine with true physical blues articulation & pre-amp harmonic feedback!
    Event format (12-tuple):
      (qb, dqb, pitch, vel, bend_amt, vib_cents, artic, slide_in, rake,
       bend_mode, feedback_mode, unison_flag)
      - bend_mode:     'up' | 'release' | 'curl' | 'prebend_down'
      - feedback_mode: 'none' | 'octave_2f' | 'fifth_3f' | 'pinch'
      - unison_flag:   True -> adds a simultaneous fixed target string so the bend beats into unison!
    """

    def render_expressive_voice(self, events, n_samples: int, bpm: float,
                                guitarist: str = "moore", seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)

        cfg = {
            "moore":   dict(jit_ms=10.0, vib_hz=5.4, vib_del=0.11, choke_ms=28.0, pocket=0.008, atk_ms=2.2),
            "santana": dict(jit_ms=7.5,  vib_hz=5.8, vib_del=0.10, choke_ms=30.0, pocket=0.005, atk_ms=2.6),
            "yngwie":  dict(jit_ms=1.6,  vib_hz=6.7, vib_del=0.12, choke_ms=9.5,  pocket=-0.001, atk_ms=0.6),
        }[guitarist]

        starts = []
        for ev in events:
            qb = ev[0]
            t0 = max(0.0, qb * spb + cfg["pocket"] + float(rng.normal(0.0, cfg["jit_ms"] / 1000.0)))
            starts.append(int(t0 * SR))

        prev_p = None
        prev_end_qb = -10.0

        for idx_ev, ev in enumerate(events):
            # Support both legacy 9-tuple and new 12-tuple events!
            if len(ev) == 9:
                qb, dqb, p, vel, bnd, vib, artic, slide_in, rake = ev
                bend_mode, fb_mode, unison_flag = "up", "none", False
            else:
                qb, dqb, p, vel, bnd, vib, artic, slide_in, rake, bend_mode, fb_mode, unison_flag = ev

            s_idx = starts[idx_ev]
            dur_s = max(0.032, dqb * spb)
            next_s_idx = starts[idx_ev + 1] if (idx_ev + 1 < len(starts)) else n_samples

            # Pick rakes (iconic Gary Moore / SRV gritty muted-string lead-in!)
            if rake and self.rake_noises:
                rk1 = self.rake_noises[int(rng.integers(0, len(self.rake_noises)))]
                rk2 = self.rake_noises[int(rng.integers(0, len(self.rake_noises)))]
                place_mono(buf, rk1[:int(0.026 * SR)], max(0, s_idx - int(0.026 * SR)), gain=0.22 * (vel / 110.0))
                place_mono(buf, rk2[:int(0.020 * SR)], max(0, s_idx - int(0.012 * SR)), gain=0.30 * (vel / 110.0))

            # Subtle string slide/fret noise on position shifts
            if self.fret_noises and not rake and guitarist != "yngwie":
                gap_s = (qb - prev_end_qb) * spb
                if (prev_p is not None and abs(p - prev_p) >= 5 and artic != "legato") or (gap_s > 0.50):
                    fn = self.fret_noises[int(rng.integers(0, len(self.fret_noises)))]
                    place_mono(buf, fn, max(0, s_idx - int(0.045 * SR)), gain=0.055 * (vel / 110.0))

            st_style = "yngwie" if guitarist == "yngwie" else "moore"
            st, nf, base_m = self._choose_string(p, style=st_style)
            use_art = artic
            if use_art == "auto":
                use_art = "soft" if vel < 74 else ("med" if vel < 100 else "hard")
            elif use_art == "legato":
                use_art = "ho" if (prev_p is not None and p > prev_p) else ("po" if (prev_p is not None and p < prev_p) else "soft")

            raw = self._get_sample(st, nf, use_art)
            choke_n = int(cfg["choke_ms"] / 1000.0 * SR)
            # Extend sustain tail slightly when harmonic feedback blooms so feedback sings into the breath!
            extra_tail = 0.42 if fb_mode in ("octave_2f", "fifth_3f") else 0.18
            max_end_idx = min(n_samples, next_s_idx + choke_n)
            natural_end_idx = min(n_samples, s_idx + int((dur_s + extra_tail) * SR))
            note_end_idx = min(max_end_idx, natural_end_idx)
            n_out = max(64, note_end_idx - s_idx)
            t = np.arange(n_out, dtype=np.float64) / SR

            # ------------------------------------------------------------------
            # 1. CONTINUOUS EXPRESSIVE PITCH CURVE `pitch_midi(t)` (Bends + Slides + Wide Vibrato!)
            # ------------------------------------------------------------------
            semi_offset = np.full(n_out, float(rng.uniform(-2.0, 2.0)) / 100.0, dtype=np.float64)

            # Vocal slide-in (smooth cubic scoop from 2-4 semitones below!)
            if abs(slide_in) > 1e-3:
                sl_dur = 0.095 if guitarist in ("moore", "santana") else 0.042
                us = np.clip(t / sl_dur, 0.0, 1.0)
                semi_offset += slide_in * (1.0 - us * us * (3.0 - 2.0 * us))

            # Expressive blues bends (S-curve crying bend-up, bend-release, pre-bend drop, microtonal curl!)
            bend_finish_t = 0.0
            if abs(bnd) > 1e-3:
                if bend_mode == "up":
                    b_del = 0.045
                    # Genuine vocal crying scoop: 0.24..0.42s for whole-step blues bends!
                    b_dur = min(max(0.16, dur_s * 0.36), 0.42) if guitarist != "yngwie" else min(0.14, dur_s * 0.25)
                    ub = np.clip((t - b_del) / b_dur, 0.0, 1.0)
                    # Smoothstep with tiny human emotional overshoot (+0.05 semi) settling right on pitch!
                    curve = ub * ub * (3.0 - 2.0 * ub) + 0.035 * np.sin(np.pi * ub) * ub
                    semi_offset += bnd * curve
                    bend_finish_t = b_del + b_dur * 0.85
                elif bend_mode == "release":
                    # Iconic crying bend UP then RELEASE back down to root!
                    t_up = min(0.28, dur_s * 0.30)
                    t_hold = min(0.32, dur_s * 0.28)
                    t_dn = min(0.28, dur_s * 0.30)
                    u1 = np.clip((t - 0.03) / max(t_up, 0.08), 0.0, 1.0)
                    u2 = np.clip((t - (0.03 + t_up + t_hold)) / max(t_dn, 0.08), 0.0, 1.0)
                    c_up = u1 * u1 * (3.0 - 2.0 * u1)
                    c_dn = u2 * u2 * (3.0 - 2.0 * u2)
                    semi_offset += bnd * (c_up - c_dn)
                    bend_finish_t = 0.03 + t_up * 0.8
                elif bend_mode == "prebend_down":
                    # Starts already bent UP at +bnd, then cries slowly DOWN to 0!
                    b_dur = min(max(0.18, dur_s * 0.45), 0.40)
                    ud = np.clip((t - 0.06) / b_dur, 0.0, 1.0)
                    semi_offset += bnd * (1.0 - ud * ud * (3.0 - 2.0 * ud))
                    bend_finish_t = 0.06 + b_dur
                elif bend_mode == "curl":
                    # Subtle microtonal blues-3rd curl (+0.35..+0.48 semitones!)
                    b_dur = min(0.22, dur_s * 0.65)
                    uc = np.clip((t - 0.03) / max(b_dur, 0.07), 0.0, 1.0)
                    semi_offset += bnd * (uc * uc)
                    bend_finish_t = 0.03 + b_dur

            # WIDE ASYMMETRIC ELECTRIC GUITAR FINGER VIBRATO (pulses UPWARD from bent/fretted pitch!)
            if vib > 1.0 and dur_s > 0.16:
                vhz = cfg["vib_hz"] * float(rng.uniform(0.95, 1.06))
                # Start vibrato right after bend arrives (or after short 0.10s onset on straight sustained notes!)
                v_start = max(cfg["vib_del"], bend_finish_t * 0.85)
                # Slightly accelerating emotional vibrato rate on long weeping notes
                phase_v = 2.0 * np.pi * (vhz * np.maximum(0.0, t - v_start) + 0.35 * np.maximum(0.0, t - v_start) ** 2)
                venv = np.clip((t - v_start) / 0.14, 0.0, 1.0)
                # Real guitar finger vibrato can only stretch a string SHARP (asymmetric upward pulse + slight dip!)
                vw = 0.68 * (0.5 - 0.5 * np.cos(phase_v)) + 0.32 * np.sin(phase_v)
                semi_offset += (vib / 100.0) * venv * vw

            semi_total = float(p - base_m) + semi_offset
            ratio = np.power(2.0, semi_total / 12.0)
            pos = np.cumsum(ratio) - ratio[0]
            out = cubic_resample(raw.astype(np.float64), pos)

            # Amplitude envelope (with real singing pickup compression sustain on bent/feedback notes!)
            env = np.ones(n_out, dtype=np.float64)
            atk_n = min(max(2, int(cfg["atk_ms"] / 1000.0 * SR)), n_out)
            env[:atk_n] = np.linspace(0.0, 1.0, atk_n)

            if next_s_idx < natural_end_idx and next_s_idx > s_idx:
                c0 = max(atk_n, next_s_idx - s_idx)
                cn = n_out - c0
                if cn > 1:
                    env[c0:] *= np.cos(np.linspace(0.0, 0.5 * np.pi, cn)) ** 2
            else:
                r0 = min(n_out - 1, int(dur_s * SR))
                rn = n_out - r0
                if rn > 1:
                    env[r0:] *= np.exp(-np.linspace(0.0, 5.2, rn))

            vel_g = (vel / 127.0) ** 0.72
            sig = out * env * vel_g

            # ------------------------------------------------------------------
            # 2. TWO-STRING UNISON BEND (Fixed high string + bending string -> howling acoustic beating!)
            # ------------------------------------------------------------------
            if unison_flag and abs(bnd) >= 1.5 and guitarist != "yngwie":
                tgt_p = p + int(round(bnd))
                st2, nf2, bm2 = self._choose_string(tgt_p, style="yngwie")
                raw2 = self._get_sample(st2, nf2, "hard")
                # Fixed target string stays slightly detuned (+3 cents) with gentle vibrato so beating howls!
                r2 = np.power(2.0, (float(tgt_p - bm2) + 0.03) / 12.0)
                pos2 = np.arange(n_out, dtype=np.float64) * r2
                out2 = cubic_resample(raw2.astype(np.float64), pos2)
                sig = 0.68 * sig + 0.58 * out2 * env * vel_g

            # ------------------------------------------------------------------
            # 3. PHYSICAL PRE-AMP HARMONIC FEEDBACK BLOOM (2*f(t) Octave OR 3*f(t) Octave+5th!)
            #    Phase-locked continuously to the bent/vibrato pitch `f(t)` and injected BEFORE the
            #    tube overdrive & Marshall/Boogie 4x12 cabinet IR so it genuinely blooms & sings!
            # ------------------------------------------------------------------
            if fb_mode in ("octave_2f", "fifth_3f", "pinch") and dur_s >= 0.45:
                inst_midi = float(p) + semi_offset
                f_inst = 440.0 * np.power(2.0, (inst_midi - 69.0) / 12.0)
                # Keep amplitude proportional to real DI string RMS so it sits organically inside the tube amp!
                rms_ref = float(np.sqrt(np.mean(sig[:min(n_out, int(0.25 * SR))] ** 2)) + 1e-5)

                if fb_mode == "pinch":
                    # Immediate artificial pinch harmonic squeal (3*f + 4*f metallic overtone bite!)
                    ph3 = 2.0 * np.pi * np.cumsum(3.0 * f_inst / SR)
                    ph4 = 2.0 * np.pi * np.cumsum(4.0 * f_inst / SR)
                    p_env = np.exp(-t / max(0.35, dur_s * 0.7)) * np.clip(t / 0.012, 0.0, 1.0)
                    pinch_sig = (0.72 * np.sin(ph3) + 0.28 * np.sin(ph4)) * p_env * rms_ref * 0.95
                    sig = 0.65 * sig + pinch_sig * env
                else:
                    # Singing Guitar-Cabinet Acoustic Feedback Loop!
                    # Blooms smoothly after 0.28s into either 2*f (octave) or 3*f (octave+5th — Gary Moore/Santana!)
                    harm_mult = 2.0 if fb_mode == "octave_2f" else 3.0
                    # Slight natural acoustic phase drift / room resonance wobble
                    ph_fb = 2.0 * np.pi * np.cumsum(harm_mult * f_inst / SR)
                    ph_f1 = 2.0 * np.pi * np.cumsum(1.0 * f_inst / SR)
                    fb_onset = 0.26 if guitarist == "santana" else 0.32
                    fb_rise = max(0.38, min(0.85, dur_s * 0.55))
                    # Sigmoid acoustic feedback bloom (reaches singing sustain as the picked fundamental softens!)
                    u_fb = np.clip((t - fb_onset) / fb_rise, 0.0, 1.0)
                    fb_env = (u_fb * u_fb * (3.0 - 2.0 * u_fb)) * env
                    # Blend singing harmonic overtone + slight fundamental sustain reinforcement (pre-amp!)
                    fb_wave = (0.82 * np.sin(ph_fb) + 0.18 * np.sin(2.0 * ph_fb) + 0.25 * np.sin(ph_f1))
                    # Gentle breathy cabinet saturation modulation
                    fb_amp = (1.15 if guitarist == "santana" else 1.05) * rms_ref
                    # Sustain the natural note longer when feedback catches!
                    sig = sig * (1.0 + 0.35 * u_fb) + fb_wave * fb_env * fb_amp

            place_mono(buf, sig.astype(np.float32), s_idx, gain=1.0)
            prev_p = p
            prev_end_qb = qb + dqb

        return buf


# ==============================================================================
# 2. EXPRESSIVE BLUES + SANTANA VOCAL PHRASE COMPOSER (BENDS, CURLS, UNISON & FEEDBACK!)
# ==============================================================================
def compose_expressive_blues_phrase(
    artist: str,
    start_bar: int,
    n_bars: int,
    root_pc: int,
    scale_pcs: Tuple[int, ...],
    q_meta: dict = None,       # If provided -> DIRECT ZERO-AI ECHO ANSWER!
    is_question: bool = True,
    seed: int = 42,
) -> Tuple[list, dict]:
    """Composes authentically vocal electric blues / Santana phrases where bends, microtonal
    curls, bend-releases, unison bends, wide vibrato, and harmonic feedback bloom are FIRST-CLASS
    citizens — NOT flat straight MIDI notes!"""
    rng = np.random.default_rng(seed)
    b0 = start_bar * 4.0
    total_q = n_bars * 4.0
    end_limit = total_q - (0.45 if n_bars == 1 else 0.70)
    lo, hi = (60, 81) if artist == "Gary_Moore" else (64, 83)

    events = []
    t = 0.25

    def _p_deg(deg_semi, base_oct=60):
        p = base_oct + root_pc + deg_semi
        while p < lo: p += 12
        while p > hi: p -= 12
        return p

    # If answering a Question (Zero-AI Q->A Catch & Vocal Augmentation!):
    if q_meta is not None:
        q_end = q_meta["end_pitch"]
        while q_end < lo: q_end += 12
        while q_end > hi: q_end -= 12
        catch_p = snap_to_scale(q_end, root_pc, scale_pcs, lo, hi)
        echo_ivs = q_meta["tail_ivs"]

        # 1. CATCH Q's EXACT HANGING PITCH WITH A CRYING VOCAL BEND & WIDE VIBRATO!
        # Bend UP into the caught pitch (start 2 semitones below so we literally BEND INTO Q's exact note!)
        bend_from = max(lo, catch_p - 2)
        d_catch = 1.65 if n_bars >= 4 else (1.15 if n_bars == 2 else 0.85)
        fb_catch = "fifth_3f" if (n_bars >= 4 and artist == "Gary_Moore") else ("octave_2f" if n_bars >= 4 else "none")
        events.append((b0 + t, d_catch, bend_from, 114, 2.0, 74.0, "hard", 0.0, True, "up", fb_catch, n_bars >= 4))
        t += d_catch + (0.35 if n_bars >= 2 else 0.10)

        # 2. VOCAL AUGMENTATION ECHO OF Q's CONTOUR (stretching shredder's fast notes into singing bends & curls!)
        cur_p = catch_p
        for ki, iv in enumerate(echo_ivs[:3]):
            if t >= end_limit - 1.4:
                break
            cur_p = snap_to_scale(cur_p + iv, root_pc, scale_pcs, lo, hi)
            is_last_e = (ki == min(2, len(echo_ivs) - 1))
            dur = (1.15 if is_last_e else 0.42) if n_bars >= 2 else 0.35
            rel_pc = (cur_p - root_pc) % 12
            if is_last_e and n_bars >= 2:
                # Crying bend-and-release!
                events.append((b0 + t, dur, max(lo, cur_p - 2), 110, 2.0, 68.0, "auto", 0.0, False, "release", "none", False))
            elif rel_pc in (3, 10):
                # Microtonal blues 3rd / b7 curl!
                events.append((b0 + t, dur, cur_p, 100, 0.42, 42.0, "legato", 0.0, False, "curl", "none", False))
            else:
                events.append((b0 + t, dur, cur_p, 98, 0.0, 48.0 if dur > 0.4 else 0.0, "legato", -2.0 if ki == 0 else 0.0, False, "up", "none", False))
            t += dur + (0.20 if is_last_e else 0.0)
    else:
        # QUESTION OPENING: Expressive Vocal Blues / Santana Pickup -> Long Crying Bend -> Breathing Space!
        cur_p = _p_deg(7 if artist == "Carlos_Santana" else 5, 60)
        # Quick 2-note vocal grace pickup into a dramatic 2-beat singing bend!
        p_pre1 = snap_to_scale(cur_p - 2, root_pc, scale_pcs, lo, hi)
        events.append((b0 + t, 0.32, p_pre1, 92, 0.0, 0.0, "auto", -2.0, True, "up", "none", False))
        t += 0.32
        d_cry = 2.10 if n_bars >= 4 else (1.35 if n_bars == 2 else 0.90)
        fb_m = "octave_2f" if (artist == "Carlos_Santana" and n_bars >= 4) else ("fifth_3f" if n_bars >= 4 else "none")
        events.append((b0 + t, d_cry, cur_p, 114, 2.0, 76.0, "hard", 0.0, False, "up", fb_m, False))
        cur_p = cur_p + 2
        t += d_cry + (0.55 if n_bars >= 4 else 0.25)

    # MIDDLE EXPRESSIVE SPEECH-LIKE PHRASES (only for 4-bar / 2-bar passages!)
    while t < end_limit - 2.6:
        # Classic blues/Santana vocal lick: quick 3-note flurry -> expressive bend-release OR microtonal curl -> breath!
        lick = [(-2, 0.25), (-3, 0.25), (3, 0.35)] if artist == "Gary_Moore" else [(2, 0.30), (2, 0.30), (-2, 0.30)]
        for li, (iv, st_d) in enumerate(lick):
            if t >= end_limit - 2.0:
                break
            cur_p = snap_to_scale(cur_p + iv, root_pc, scale_pcs, lo, hi)
            rel_pc = (cur_p - root_pc) % 12
            if rel_pc in (3, 10) and li == len(lick) - 1:
                events.append((b0 + t, st_d + 0.35, cur_p, 104, 0.42, 55.0, "auto", 0.0, False, "curl", "none", False))
                t += st_d + 0.35
            else:
                events.append((b0 + t, st_d, cur_p, 96 + li * 4, 0.0, 0.0, "legato" if li > 0 else "auto", 0.0, False, "up", "none", False))
                t += st_d

        # Singing weeping bend-and-release OR unison bend climax!
        d_mid = min(1.85, max(0.85, end_limit - t - 1.5))
        if d_mid >= 0.80:
            use_uni = (artist == "Gary_Moore" and rng.random() < 0.55)
            b_m = "up" if use_uni else "release"
            fb_mid = "fifth_3f" if (d_mid >= 1.3 and rng.random() < 0.6) else "none"
            base_b = snap_to_scale(cur_p, root_pc, scale_pcs, lo, hi - 2)
            events.append((b0 + t, d_mid, base_b, 114, 2.0, 78.0, "hard", 0.0, True, b_m, fb_mid, use_uni))
            cur_p = base_b + (2 if b_m == "up" else 0)
            t += d_mid + 0.55
        else:
            break

    # CLOSING CADENCE:
    #   - If Question (?): bend UP into an UNRESOLVED TENSION TONE (5th or b7) with howling feedback bloom!
    #   - If Answer  (.): bend/slide cleanly into TONIC (I) with wide singing vibrato & warm octave/5th feedback!
    if is_question:
        tension_pcs = [pc for pc in (7, 10) if pc in scale_pcs] or [7]
        tgt_pc = tension_pcs[int(rng.integers(0, len(tension_pcs)))]
        cands = [p for p in range(lo + 2, hi + 1) if (p - root_pc) % 12 == tgt_pc]
        end_p = min(cands, key=lambda p: abs(p - (cur_p + 2)))
        # 2-note pickup into the hanging question bend!
        if t < end_limit - 1.2:
            p_lead = snap_to_scale(end_p - 3, root_pc, scale_pcs, lo, hi)
            events.append((b0 + t, 0.30, p_lead, 100, 0.0, 0.0, "auto", 0.0, False, "up", "none", False))
            t += 0.30
        d_end = max(0.65, min(2.20, end_limit - t))
        fb_end = "fifth_3f" if (d_end >= 1.1 and artist == "Gary_Moore") else ("octave_2f" if d_end >= 1.1 else "none")
        events.append((b0 + t, d_end, end_p - 2, 118, 2.0, 82.0, "hard", 0.0, True, "up", fb_end, n_bars >= 2))
    else:
        cands = [p for p in range(lo + 2, hi + 1) if (p - root_pc) % 12 == 0]
        res_p = min(cands, key=lambda p: abs(p - cur_p))
        d_end = max(0.75, min(2.40, end_limit - t))
        fb_end = "fifth_3f" if (d_end >= 1.15) else "octave_2f"
        # Bend UP into Tonic for maximum emotional resolution + singing harmonic feedback bloom!
        events.append((b0 + t, d_end, res_p - 2, 120, 2.0, 84.0, "hard", 0.0, True, "up", fb_end, False))

    sounded = [e[2] + (int(round(e[4])) if e[9] in ("up",) else 0) for e in events]
    tail_p = sounded[-5:] if len(sounded) >= 5 else sounded
    tail_ivs = [tail_p[i + 1] - tail_p[i] for i in range(len(tail_p) - 1)] or [2, 1, 2]
    head_ivs = [sounded[i + 1] - sounded[i] for i in range(min(4, len(sounded) - 1))] or [2, 1, 2]
    meta = dict(
        artist=artist,
        start_pitch=int(sounded[0]),
        end_pitch=int(sounded[-1]),
        tail_ivs=[int(x) for x in tail_ivs[-4:]],
        head_ivs=[int(x) for x in head_ivs],
        resolved_tonic=((sounded[-1] - root_pc) % 12 == 0),
    )
    return events, meta


def compose_shredder_qa_phrase(
    artist: str,
    motif_bank: List[Tuple[int, int, int]],
    start_bar: int,
    n_bars: int,
    root_pc: int,
    scale_pcs: Tuple[int, ...],
    q_meta: dict = None,
    is_question: bool = False,
    seed: int = 100,
) -> Tuple[list, dict]:
    """Blazing 15-18 nps Shredder (Alexi Laiho COB / Yngwie Malmsteen) WITH expressive climax bends,
    pinch harmonics, wide Yngwie scalloped-fretboard vibrato (72 cents!), and singing 3f climax feedback!"""
    rng = np.random.default_rng(seed)
    pr = GUITARIST_PROFILES[artist]
    lo, hi = pr["reg"]
    b0 = start_bar * 4.0
    total_q = n_bars * 4.0
    end_limit = total_q - (0.35 if n_bars == 1 else 0.55)
    t = 0.0
    events = []

    if q_meta is not None:
        q_end = q_meta["end_pitch"]
        while q_end < lo: q_end += 12
        while q_end > hi: q_end -= 12
        cur_p = snap_to_scale(q_end, root_pc, scale_pcs, lo, hi)
        echo_ivs = q_meta["tail_ivs"]
        # Direct 4x Rhythmic Diminution Echo of blues player's exact tail contour!
        events.append((b0 + t, pr["step"] * 0.95, cur_p, 112, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
        t += pr["step"]
        for rep in range(2):
            if rep == 1:
                cur_p = snap_to_scale(cur_p + 3, root_pc, scale_pcs, lo, hi)
            for iv in echo_ivs:
                if t >= end_limit - 1.1:
                    break
                cur_p = snap_to_scale(cur_p + iv, root_pc, scale_pcs, lo, hi)
                events.append((b0 + t, pr["step"] * 0.95, cur_p, 108, 0.0, 0.0, pr["leg"], 0.0, False, "up", "none", False))
                t += pr["step"]
    else:
        cur_p = snap_to_scale(60 + root_pc + 12, root_pc, scale_pcs, lo, hi)

    while t < end_limit - 1.1:
        motif = motif_bank[int(rng.integers(0, len(motif_bank)))]
        ivs = list(motif) + list(motif_bank[int(rng.integers(0, len(motif_bank)))])
        for ki, iv in enumerate(ivs):
            if t >= end_limit - 1.05:
                break
            cur_p = snap_to_scale(cur_p + iv, root_pc, scale_pcs, lo, hi)
            events.append((b0 + t, pr["step"] * 0.95, cur_p, 106 if ki % 4 == 0 else 98, 0.0, 0.0,
                           "auto" if ki % 3 == 0 else pr["leg"], 0.0, False, "up", "none", False))
            t += pr["step"]

    # Climax note: screaming high shredder bend + wide Yngwie/Laiho scalloped vibrato + pinch/3f harmonic feedback!
    tgt_pc = (7 if is_question else 0)
    cands = [p for p in range(lo + 2, hi + 1) if (p - root_pc) % 12 == tgt_pc]
    end_p = max(cands) if not is_question else min(cands, key=lambda p: abs(p - (cur_p + 4)))
    d_end = max(0.50, min(1.50, end_limit - t))
    fb_m = "pinch" if (artist == "Alexi_Laiho_COB" and is_question) else ("fifth_3f" if d_end >= 0.85 else "none")
    events.append((b0 + t, d_end, end_p - 2, 120, 2.0, 74.0, "hard", 0.0, False, "up", fb_m, False))

    sounded = [e[2] + (int(round(e[4])) if e[9] == "up" else 0) for e in events]
    tail_p = sounded[-5:] if len(sounded) >= 5 else sounded
    tail_ivs = [tail_p[i + 1] - tail_p[i] for i in range(len(tail_p) - 1)] or [2, 1, 2]
    head_ivs = [sounded[i + 1] - sounded[i] for i in range(min(4, len(sounded) - 1))] or [2, 1, 2]
    return events, dict(
        artist=artist, start_pitch=int(sounded[0]), end_pitch=int(sounded[-1]),
        tail_ivs=[int(x) for x in tail_ivs[-4:]], head_ivs=[int(x) for x in head_ivs],
        resolved_tonic=((sounded[-1] - root_pc) % 12 == 0),
    )


def save_wav_and_mp3(mix: np.ndarray, filename: str) -> dict:
    out_wav = os.path.join(WAV_DIR, filename)
    mastered = master_save(mix, out_wav)
    mp3_name = filename.replace(".wav", ".mp3")
    with pb.io.AudioFile(os.path.join(MP3_DIR, mp3_name), "w", SR, 2) as mf:
        mf.write(mastered.T.astype(np.float32))
    aud = audit_wav(mastered)
    aud["dur_s"] = round(len(mastered) / float(SR), 2)
    return aud


def render_ab_blues_showcase(guitar: ExpressiveBluesFeedbackEngine, drums: WorldPercussionDrums,
                             bass: RealGrowlyBass, organ: MultiSampleKeyboards) -> dict:
    """Direct 36-second A/B Comparison on the EXACT SAME D-Minor Blues Backing:
      - Bars 0..7  (0:00–0:20): BEFORE — Plain straight MIDI notes (0 bend, 0 vibrato, 0 feedback)
      - Bars 8..15 (0:20–0:41): AFTER  — Expressive Gary Moore Blues: vocal crying bends, bend-releases,
                                microtonal blues curls, 2-string unison bends, wide asymmetric 80-cent
                                finger vibrato, and howling 2f/3f pre-amp harmonic feedback bloom!"""
    bpm = 96.0
    spb = 60.0 / bpm
    total_bars = 16
    n_samples = int((total_bars * 4.0 + 4.0) * spb * SR)
    dm_chords = [(50, [50, 53, 57, 60]), (55, [55, 59, 62, 65]), (46, [46, 50, 53, 57]), (45, [45, 49, 52, 55])]
    chords = [dm_chords[b % 4] for b in range(total_bars)]
    bar_styles = ["blues_quiet"] * total_bars

    D_BLUES = (0, 3, 5, 6, 7, 10)
    ev_after, _ = compose_expressive_blues_phrase("Gary_Moore", 8, 8, 2, D_BLUES, q_meta=None, is_question=False, seed=909)
    # Build exact BEFORE twin (identical pitch targets & timings shifted to bars 0..7, stripped of all bends/vibrato/feedback!)
    ev_before = []
    for e in ev_after:
        qb, dqb, p, vel, bnd, vib, artic, sl, rk, bm, fb, uni = e
        tgt_p = p + (int(round(bnd)) if bm == "up" else 0)
        ev_before.append((qb - 32.0, dqb, tgt_p, vel, 0.0, 0.0, "auto", 0.0, False, "up", "none", False))

    dr_st = drums.render_world_drums(bar_styles, bpm, n_samples, seed=901)
    bs_mo = render_world_bass(bass, chords, bar_styles, bpm, n_samples)
    org_st = render_organ_pad_simple(chords, bpm, n_samples, organ)

    di_all = guitar.render_expressive_voice(ev_before + ev_after, n_samples, bpm, guitarist="moore", seed=909)
    # Push amp drive slightly richer so the 3f harmonic feedback blooms warmly like a live cranked Marshall JTM45!
    wet = process_world_rig(di_all, "santana_boogie")

    mix = np.zeros((n_samples, 2), dtype=np.float32)
    mix += dr_st * 0.45
    mix[:, 0] += bs_mo * 0.42; mix[:, 1] += bs_mo * 0.42
    mix += org_st * 0.16
    mix += wet * 0.92

    aud = save_wav_and_mp3(mix, "00_AB_Blues_PlainNotes_vs_Bends_Vibrato_Feedback.wav")
    aud["bpm"] = bpm
    print(f"  Rendered 00_AB_Blues_PlainNotes_vs_Bends_Vibrato_Feedback.wav | {aud['dur_s']:.1f}s (0-20s Plain vs 20-41s Expressive Bends+Vibrato+Feedback!)", flush=True)
    return aud


def render_expressive_qa_duel(
    filename: str, bpm: float, root_pc: int, chords_4bar: list,
    blues_art: str, blues_sc: Tuple[int, ...],
    shred_art: str, shred_sc: Tuple[int, ...],
    motif_banks: dict,
    guitar: ExpressiveBluesFeedbackEngine,
    drums: WorldPercussionDrums,
    bass: RealGrowlyBass,
    organ: MultiSampleKeyboards,
    seed: int = 910,
) -> Tuple[dict, list]:
    total_bars = 36
    spb = 60.0 / bpm
    n_samples = int((total_bars * 4.0 + 5.0) * spb * SR)
    chords = [chords_4bar[b % len(chords_4bar)] for b in range(total_bars)]
    bar_styles = []
    ev_L, ev_R = [], []
    qa_pairs = []

    pB = GUITARIST_PROFILES[blues_art]
    pS = GUITARIST_PROFILES[shred_art]

    # Round 1 (Bars 0..7): Blues/Santana asks crying 4-bar Question (Left) -> Shredder catches & fires 4x diminution Answer (Right)!
    eQ1, mQ1 = compose_expressive_blues_phrase(blues_art, 0, 4, root_pc, blues_sc, q_meta=None, is_question=True, seed=seed + 1)
    eA1, mA1 = compose_shredder_qa_phrase(shred_art, motif_banks[shred_art], 4, 4, root_pc, shred_sc, q_meta=mQ1, is_question=False, seed=seed + 2)
    ev_L += eQ1; ev_R += eA1; qa_pairs.append((mQ1, mA1))
    bar_styles += [pB["drum"]] * 4 + [pS["drum"]] * 4

    # Round 2 (Bars 8..15): Shredder fires blazing 4-bar Question w/ pinch climax (Right) -> Blues catches & stretches into weeping bend+feedback Answer (Left)!
    eQ2, mQ2 = compose_shredder_qa_phrase(shred_art, motif_banks[shred_art], 8, 4, root_pc, shred_sc, q_meta=None, is_question=True, seed=seed + 3)
    eA2, mA2 = compose_expressive_blues_phrase(blues_art, 12, 4, root_pc, blues_sc, q_meta=mQ2, is_question=False, seed=seed + 4)
    ev_R += eQ2; ev_L += eA2; qa_pairs.append((mQ2, mA2))
    bar_styles += [pS["drum"]] * 4 + [pB["drum"]] * 4

    # Round 3 & 4 (Bars 16..23): Trading 2s!
    eQ3, mQ3 = compose_expressive_blues_phrase(blues_art, 16, 2, root_pc, blues_sc, q_meta=None, is_question=True, seed=seed + 5)
    eA3, mA3 = compose_shredder_qa_phrase(shred_art, motif_banks[shred_art], 18, 2, root_pc, shred_sc, q_meta=mQ3, is_question=False, seed=seed + 6)
    eQ4, mQ4 = compose_shredder_qa_phrase(shred_art, motif_banks[shred_art], 20, 2, root_pc, shred_sc, q_meta=None, is_question=True, seed=seed + 7)
    eA4, mA4 = compose_expressive_blues_phrase(blues_art, 22, 2, root_pc, blues_sc, q_meta=mQ4, is_question=False, seed=seed + 8)
    ev_L += eQ3 + eA4; ev_R += eA3 + eQ4; qa_pairs.extend([(mQ3, mA3), (mQ4, mA4)])
    bar_styles += [pB["drum"]] * 2 + [pS["drum"]] * 2 + [pS["drum"]] * 2 + [pB["drum"]] * 2

    # Round 5 & 6 (Bars 24..27): Blistering Trading 1s!
    eQ5, mQ5 = compose_expressive_blues_phrase(blues_art, 24, 1, root_pc, blues_sc, q_meta=None, is_question=True, seed=seed + 9)
    eA5, mA5 = compose_shredder_qa_phrase(shred_art, motif_banks[shred_art], 25, 1, root_pc, shred_sc, q_meta=mQ5, is_question=False, seed=seed + 10)
    eQ6, mQ6 = compose_shredder_qa_phrase(shred_art, motif_banks[shred_art], 26, 1, root_pc, shred_sc, q_meta=None, is_question=True, seed=seed + 11)
    eA6, mA6 = compose_expressive_blues_phrase(blues_art, 27, 1, root_pc, blues_sc, q_meta=mQ6, is_question=False, seed=seed + 12)
    ev_L += eQ5 + eA6; ev_R += eA5 + eQ6; qa_pairs.extend([(mQ5, mA5), (mQ6, mA6)])
    bar_styles += [pB["drum"], pS["drum"], pS["drum"], pB["drum"]]

    # Bars 28..35: 8-bar Twin-Guitar Finale (Expressive crying bends + blazing harmonized shred + howling final 3f feedback!)
    eF1, mF1 = compose_expressive_blues_phrase(blues_art, 28, 4, root_pc, blues_sc, q_meta=None, is_question=True, seed=seed + 13)
    eF2, _   = compose_shredder_qa_phrase(shred_art, motif_banks[shred_art], 32, 4, root_pc, shred_sc, q_meta=mF1, is_question=False, seed=seed + 14)
    # Harmonize both finale halves in parallel 3rds across Left & Right!
    grid = sorted([12 * o + root_pc + pc for o in range(3, 8) for pc in shred_sc])
    def _harm12(evs, off=-2):
        out = []
        for e in evs:
            idx = min(range(len(grid)), key=lambda i: abs(grid[i] - e[2]))
            np_ = grid[max(0, min(len(grid) - 1, idx + off))]
            out.append((e[0], e[1], np_, max(76, int(e[3] * 0.94)), e[4], e[5], e[6], e[7], False, e[9], e[10], False))
        return out
    ev_L += eF1 + _harm12(eF2, -2)
    ev_R += _harm12(eF1, +2) + eF2
    bar_styles += ["finale_world"] * 8

    dr_st = drums.render_world_drums(bar_styles, bpm, n_samples, seed=seed)
    bs_mo = render_world_bass(bass, chords, bar_styles, bpm, n_samples)
    org_st = render_organ_pad_simple(chords, bpm, n_samples, organ)

    di_L = guitar.render_expressive_voice(ev_L, n_samples, bpm, guitarist=pB["vcfg"], seed=seed + 101)
    di_R = guitar.render_expressive_voice(ev_R, n_samples, bpm, guitarist=pS["vcfg"], seed=seed + 202)
    # Use rich sustaining Boogie/Marshall overdrive so blues feedback sings effortlessly!
    wet_L = process_world_rig(di_L, "santana_boogie")
    wet_R = process_world_rig(di_R, "yngwie_fast_shred")

    mix = np.zeros((n_samples, 2), dtype=np.float32)
    mix += dr_st * 0.46
    mix[:, 0] += bs_mo * 0.42; mix[:, 1] += bs_mo * 0.42
    mix += org_st * 0.14
    # Wide stereo stage: Blues Left (-0.75), Shredder Right (+0.75)
    gLL, gLR = math.sqrt(0.5 * 1.75), math.sqrt(0.5 * 0.25)
    mix[:, 0] += wet_L[:, 0] * gLL * 0.90 + wet_R[:, 0] * gLR * 0.86
    mix[:, 1] += wet_L[:, 1] * gLR * 0.90 + wet_R[:, 1] * gLL * 0.86

    aud = save_wav_and_mp3(mix, filename)
    aud["bpm"] = bpm
    # Count exact bends, vibrato notes, & feedback blooms in Blues track!
    n_bends = sum(1 for e in ev_L if abs(e[4]) > 0.2)
    n_vibs  = sum(1 for e in ev_L if e[5] >= 40.0)
    n_fb    = sum(1 for e in ev_L if e[10] in ("octave_2f", "fifth_3f"))
    aud["blues_expressiveness"] = dict(total_notes=len(ev_L), bent_or_curled=n_bends, wide_vibrato=n_vibs, feedback_blooms=n_fb)
    print(f"  Rendered {filename:60s} | {aud['dur_s']:.1f}s | Blues bends={n_bends}/{len(ev_L)}, vib={n_vibs}, feedback_blooms={n_fb}!", flush=True)
    return aud, qa_pairs


def write_jukebox_html(html_path: str, tracks: list, qa_proof: dict, cdn_base: str):
    cards = ""
    for tr in tracks:
        mp3f = tr["file"].replace(".wav", ".mp3")
        cards += f"""
      <div class="tcard">
        <div class="thead">
          <span class="ttitle">{tr['title']}</span>
          <span class="tbadge">{tr['bpm']:.0f} BPM · {tr['dur_s']:.0f}s</span>
        </div>
        <p class="tdesc">{tr['desc']}</p>
        <audio controls preload="none">
          <source src="wavs/{tr['file']}" type="audio/wav" />
          <source src="{cdn_base}/mp3s/{mp3f}" type="audio/mpeg" />
        </audio>
      </div>"""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Expressive Blues Bends, Wide Vibrato &amp; Harmonic Feedback — G3 Q–A Jukebox</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b1120; color: #f8fafc; padding: 26px 18px 64px; }}
    .wrap {{ max-width: 1040px; margin: 0 auto; }}
    h1 {{ text-align: center; color: #f59e0b; margin: 0 0 8px; }}
    .sub {{ text-align: center; color: #94a3b8; margin: 0 0 20px; font-size: 0.94rem; line-height: 1.5; }}
    .statbar {{ display: flex; justify-content: center; gap: 12px; flex-wrap: wrap; margin-bottom: 22px; }}
    .pill {{ background: #1e293b; border: 1px solid #38bdf8; border-radius: 999px; padding: 6px 14px; font-size: 0.84rem; color: #e2e8f0; }}
    .tracks {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
    .tcard {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }}
    .thead {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 6px; flex-wrap: wrap; }}
    .ttitle {{ font-weight: 700; font-size: 1.05rem; color: #38bdf8; }}
    .tbadge {{ font-size: 0.82rem; font-weight: 700; padding: 3px 9px; border-radius: 999px; background: #0f172a; color: #fbbf24; }}
    .tdesc {{ color: #cbd5e1; font-size: 0.89rem; margin: 0 0 12px; line-height: 1.45; }}
    audio {{ width: 100%; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Expressive Electric Blues (Bends, Wide Vibrato &amp; Pre-Amp Harmonic Feedback) vs. Shredders</h1>
    <p class="sub">
      Fixes the straight-MIDI blues tell with pure physical guitar DSP (zero neural AI): <strong>crying S-curve whole-step bends</strong>,
      <strong>bend-releases</strong>, <strong>microtonal blues-3rd curls (+42¢)</strong>, <strong>2-string unison bends</strong>,
      <strong>wide asymmetric upward finger vibrato (70–84¢)</strong>, and <strong>pre-amp 2f/3f acoustic cabinet harmonic feedback bloom</strong>!
    </p>
    <div class="statbar">
      <span class="pill">Zero-AI Q&rarr;A Permutation Proof: <strong>z = {qa_proof['z_score']:+.2f}&sigma;</strong> (p = {qa_proof['perm_p_value']:.4f})</span>
      <span class="pill">Pitch-Handoff: <strong>{qa_proof['matched_pitch_handoff']:.2f}</strong></span>
      <span class="pill">Tonic Resolution: <strong>{qa_proof['tonic_resolution_rate']*100:.0f}%</strong></span>
    </div>
    <div class="tracks">{cards}
    </div>
  </div>
</body>
</html>"""
    with open(html_path, "w") as f:
        f.write(html)


def main():
    t0 = time.time()
    print("\n================ EXPRESSIVE BLUES BENDS, WIDE VIBRATO & HARMONIC FEEDBACK G3 ENGINE ================", flush=True)

    # Load Alexi Laiho real COB motifs from our downloaded MIDI corpus!
    laiho_docs = []
    for mp in sorted(glob.glob(os.path.join(BITMIDI_DIR, "Alexi_Laiho_COB", "*.mid"))):
        r = extract_lead_guitar_from_midi(mp)
        if r is not None:
            laiho_docs.append(tokenize_guitar_solo(r))
    laiho_bank = extract_artist_motif_bank(laiho_docs, top_n=18)
    yngwie_bank = [
        (3, 1, -1), (2, 1, 2), (-2, -1, -2), (3, 3, -3), (1, 3, -3),
        (-1, -3, -1), (2, 1, 3), (-3, -1, -2), (3, 2, 1), (-2, -2, -1),
        (4, 3, -3), (-3, 3, 1), (1, 2, 2), (-1, -2, -2),
    ] + laiho_bank[:6]
    motif_banks = {"Alexi_Laiho_COB": laiho_bank, "Yngwie_Malmsteen": yngwie_bank}

    guitar = ExpressiveBluesFeedbackEngine()
    drums  = WorldPercussionDrums()
    bass   = RealGrowlyBass()
    organ  = MultiSampleKeyboards("rock_organ")

    dm_chords = [(50, [50, 53, 57, 60]), (55, [55, 59, 62, 65]), (46, [46, 50, 53, 57]), (45, [45, 49, 52, 55])]
    D_BLUES    = (0, 3, 5, 6, 7, 10)
    D_DORIAN   = (0, 2, 3, 5, 7, 9, 10)
    D_HARM_MIN = (0, 2, 3, 5, 7, 8, 11)

    aud_ab = render_ab_blues_showcase(guitar, drums, bass, organ)
    aud1, pairs1 = render_expressive_qa_duel(
        "01_Expressive_QA_GaryMoore_BendsFeedback_vs_AlexiLaiho_Shred.wav",
        118.0, 2, dm_chords, "Gary_Moore", D_BLUES, "Alexi_Laiho_COB", D_HARM_MIN,
        motif_banks, guitar, drums, bass, organ, seed=911,
    )
    aud2, pairs2 = render_expressive_qa_duel(
        "02_Expressive_QA_Santana_SustainFeedback_vs_Yngwie_Shred.wav",
        116.0, 2, dm_chords, "Carlos_Santana", D_DORIAN, "Yngwie_Malmsteen", D_HARM_MIN,
        motif_banks, guitar, drums, bass, organ, seed=922,
    )

    qa_proof = verify_qa_dependence_permutation_test(pairs1 + pairs2, n_perm=500, seed=42)
    print(f"  Zero-AI Expressive Q->A Proof: Matched={qa_proof['matched_score']:.4f} vs Null={qa_proof['exchanged_null_mean']:.4f} -> z={qa_proof['z_score']:+.2f} sigma (p={qa_proof['perm_p_value']:.4f})", flush=True)

    tracks = [
        dict(
            file="00_AB_Blues_PlainNotes_vs_Bends_Vibrato_Feedback.wav",
            title="Track 0 (A/B Demo): Plain Straight Notes (0:00–0:20) → Crying Bends, Wide Vibrato & 3f Harmonic Feedback (0:20–0:41)",
            desc="Exact same blues phrase on identical slow D-minor backing: first 8 bars play raw unbent MIDI notes; at 0:20 the Expressive Blues DSP kicks in with whole-step crying bends, bend-releases, microtonal +42¢ blues curls, 2-string unison bends, 76–84¢ asymmetric upward finger vibrato, and pre-amp 3f (octave+5th) cabinet harmonic feedback bloom!",
            **aud_ab,
        ),
        dict(
            file="01_Expressive_QA_GaryMoore_BendsFeedback_vs_AlexiLaiho_Shred.wav",
            title="Duel 1: Expressive Gary Moore (Left — Bends, Unison Bends & 3f Feedback) ↔ Alexi Laiho COB (Right — Pinch & Shred)",
            desc="36 bars @ 118 BPM (Trading 4s → 2s → 1s → Twin-Guitar Finale). Moore's blues voice now bends up into every target pitch with wide asymmetric vibrato and singing 3f cabinet feedback bloom; Laiho catches Moore's exact hanging pitch and fires it back at 4× shred velocity with pinch-harmonic climaxes!",
            **aud1,
        ),
        dict(
            file="02_Expressive_QA_Santana_SustainFeedback_vs_Yngwie_Shred.wav",
            title="Duel 2: Expressive Carlos Santana (Left — Latin Dorian Bends & 2f/3f Sustain Feedback) ↔ Yngwie Malmsteen (Right — Shred)",
            desc="36 bars @ 116 BPM (D Dorian / Harmonic Minor). Santana sings over Afro-Cuban cowbell & timbales with liquid Mesa/Boogie vocal bends and blooming octave/5th harmonic feedback; Yngwie answers on Right with blazing Marshall Plexi harmonic-minor cascades & wide scalloped-fretboard vibrato!",
            **aud2,
        ),
    ]

    cdn_base = "https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@signed-recursive-autoseed/signed_recursive_autoseed/results/g3_expressive_blues_feedback"
    write_jukebox_html(os.path.join(OUT_DIR, "g3_expressive_blues_jukebox.html"), tracks, qa_proof, cdn_base)
    json.dump(dict(runtime_sec=round(time.time() - t0, 1), qa_proof=qa_proof, tracks=tracks),
              open(os.path.join(OUT_DIR, "g3_expressive_blues_summary.json"), "w"), indent=2)
    print(f"\nDONE Expressive Blues Bends + Vibrato + Harmonic Feedback G3 Engine in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
