"""Track AP: Authentic Studio Sound Upgrade + G3-Style 3-Guitarist Q&A & Duetto Solos.

Major Authenticity Upgrades over Track AO:
  1. Monophonic Left-Hand Choke (20 ms mute when the next note triggers) BEFORE the tube amp,
     eliminating overlapping-note intermodulation mud on bends & shred runs.
  2. 4-Point Cubic Catmull-Rom Resampling (replaces linear interpolation -> zero digital sheen
     during continuous whole-step bends & finger vibrato).
  3. Dynamic Vintage Tube Amp Sag (RMS envelope-follower power-supply droop) + 4x oversampled
     dual-stage asymmetric 12AX7 overdrive + 3 DISTINCT Real 4x12 Cabinet IR blends:
       - Guitarist 1 ("MOORE / MOODY", Left -0.32): Warm Neck PAF Humbucker EQ + Blues Pick Rakes
         + Vocal Slide-Ins -> Marshall JTM45 Sag -> Marshall 4x12 U87 + MD441 IRs.
       - Guitarist 2 ("YNGWIE", Right +0.32): Glassy Neck Single-Coil Strat EQ + Scalloped-Fret
         6.4 Hz Vibrato + Real _ho/_po Legato -> DOD 250 / Plexi -> Kalthallen SM57 V30 4x12 IRs.
       - Guitarist 3 ("G3 LYRICAL / SATRIANI-BLACKMORE", Center 0.0): Singing Hot Bridge Humbucker
         -> Silver Jubilee Lead -> Kalthallen 003a SM57 + U87 IRs + Micro-Chorus + Tape Delay.
  4. 100% Real Close-Miked Studio Rock Drums: AVL Red Zeppelin 5pc (26" Ludwig Bonham Kick,
     Porkpie Snare / Edge / Sidestick, Sabian Rock Hi-Hats w/ choke, Zildjian A20/K17 Crashes,
     Zildjian 24" Ride, 3-Tom Ludwig 14"->16"->18" cascading rock fills, 5 velocity layers!).
  5. 100% Real 24-bit Recorded Electric Bass (karoryfer.growlybass, round-robin rr1/rr2).

Produces 3 G3-style studio stereo WAVs (44.1 kHz, 16-bit PCM):
  01_g3_duet_moore_moody_vs_yngwie_qa_blues_shred.wav       (24 bars @ 98 BPM, ~62s)
  02_g3_trio_moore_yngwie_satriani_qa_jam_full_band.wav     (28 bars @ 102 BPM, ~70s)
  03_g3_slow_blues_ballad_duet_moore_and_yngwie_piano.wav   (20 bars @ 84 BPM, ~60s)
"""

import os
import glob
import json
import time
import math
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import resample_poly, fftconvolve
import pedalboard as pb

SR = 44100
STUDIO_DIR = "/home/agy/.gemini/antigravity-cli/scratch/studio_samples"
SF_DIR = "/home/agy/.gemini/antigravity-cli/scratch/soundfont_samples"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_ap_g3_authentic_results"
WAV_DIR = os.path.join(OUT_DIR, "wavs")
os.makedirs(WAV_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Audio Utilities (Cubic Catmull-Rom, Resampling, Stereo Placement, Pedalboard)
# ---------------------------------------------------------------------------
def load_audio(path: str, mono: bool = True, trim_onset: bool = False) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if sr != SR:
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g, axis=0).astype(np.float32)
    if mono and x.ndim == 2:
        x = x.mean(axis=1)
    elif not mono and x.ndim == 1:
        x = np.stack([x, x], axis=1)
    if trim_onset:
        m = np.abs(x.mean(axis=1) if x.ndim == 2 else x)
        pk = float(np.max(m)) + 1e-9
        idx = np.where(m > 0.015 * pk)[0]
        if len(idx) > 0:
            start = max(0, int(idx[0]) - int(0.001 * SR))
            x = x[start:]
    return np.ascontiguousarray(x, dtype=np.float32)


def cubic_resample(raw: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """4-point Catmull-Rom cubic spline interpolation — eliminates linear-interp digital sheen!"""
    n = len(raw)
    valid = (pos >= 1.0) & (pos < n - 3.0)
    p = np.clip(pos, 1.0, n - 3.001)
    i = p.astype(np.int64)
    t = p - i
    y0 = raw[i - 1]; y1 = raw[i]; y2 = raw[i + 1]; y3 = raw[i + 2]
    a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3
    a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
    a2 = -0.5 * y0 + 0.5 * y2
    a3 = y1
    out = ((a0 * t + a1) * t + a2) * t + a3
    # Handle pos < 1 gracefully with linear on first sample
    head = pos < 1.0
    if np.any(head):
        ph = np.clip(pos[head], 0.0, n - 2.0)
        ih = ph.astype(np.int64)
        fh = ph - ih
        out[head] = (1.0 - fh) * raw[ih] + fh * raw[ih + 1]
        valid = valid | head
    return out * valid.astype(np.float64)


def place_mono(buf: np.ndarray, sig: np.ndarray, start_idx: int, gain: float = 1.0):
    if start_idx >= len(buf) or len(sig) == 0:
        return
    if start_idx < 0:
        sig = sig[-start_idx:]
        start_idx = 0
    end = min(len(buf), start_idx + len(sig))
    n = end - start_idx
    if n > 0:
        buf[start_idx:end] += gain * sig[:n]


def place_stereo(buf: np.ndarray, sig: np.ndarray, start_idx: int, gain: float = 1.0, pan: float = 0.0):
    if start_idx >= len(buf) or len(sig) == 0:
        return
    if start_idx < 0:
        sig = sig[-start_idx:]
        start_idx = 0
    end = min(len(buf), start_idx + len(sig))
    n = end - start_idx
    if n <= 0:
        return
    ang = (pan + 1.0) * 0.25 * np.pi
    gl, gr = float(np.cos(ang)) * gain, float(np.sin(ang)) * gain
    if sig.ndim == 1:
        buf[start_idx:end, 0] += gl * sig[:n]
        buf[start_idx:end, 1] += gr * sig[:n]
    else:
        buf[start_idx:end, 0] += gain * (1.0 - max(0.0, pan) * 0.55) * sig[:n, 0]
        buf[start_idx:end, 1] += gain * (1.0 - max(0.0, -pan) * 0.55) * sig[:n, 1]


def run_pb(board: pb.Pedalboard, sig: np.ndarray) -> np.ndarray:
    if sig.ndim == 1:
        return board(sig[None, :].astype(np.float32), SR)[0]
    return board(sig.T.astype(np.float32), SR).T


# ---------------------------------------------------------------------------
# 1. AUTHENTIC GUITAR ENGINE V2 (Monophonic Choke + Cubic Bends + Pick Rakes + Slide-Ins)
# ---------------------------------------------------------------------------
STRING_OPEN_MIDI = {"LowE": 40, "A": 45, "D": 50, "G": 55, "B": 59, "HighE": 64}
FRETS_AVAIL = [0, 1, 4, 7, 10, 13, 16, 19, 22]


class AuthenticGuitarEngineV2:
    def __init__(self):
        self.sdir = os.path.join(STUDIO_DIR, "geoffs_guitar_di", "geoffs-guitar-di", "Samples")
        self.cache = {}
        self.fret_noises = []
        self.rake_noises = []
        for p in sorted(glob.glob(os.path.join(STUDIO_DIR, "guitar_noises", "fingering*.wav"))):
            x = load_audio(p, mono=True, trim_onset=True)
            x /= (np.max(np.abs(x)) + 1e-8)
            self.fret_noises.append(x[:int(0.15 * SR)])
        for p in sorted(glob.glob(os.path.join(STUDIO_DIR, "guitar_noises", "muted*.wav"))):
            x = load_audio(p, mono=True, trim_onset=True)
            x /= (np.max(np.abs(x)) + 1e-8)
            self.rake_noises.append(x[:int(0.08 * SR)])

    def _choose_string(self, midi_p: int, style: str = "moore"):
        cands = []
        for st, open_m in STRING_OPEN_MIDI.items():
            fret = midi_p - open_m
            if 0 <= fret <= 24:
                if style == "moore":
                    # Blues players bend on thicker G & B strings (warm vocal woody tone!)
                    pen = abs(fret - 11.0) * 0.16
                    if st in ("G", "B") and 62 <= midi_p <= 79:
                        pen -= 1.4
                    if st == "D" and 55 <= midi_p <= 66:
                        pen -= 1.0
                elif style == "yngwie":
                    # Yngwie lives high on B & HighE scalloped frets (10..22) for glassy clarity
                    pen = abs(fret - 13.0) * 0.16
                    if st in ("HighE", "B") and midi_p >= 70:
                        pen -= 1.3
                else:
                    pen = abs(fret - 9.0) * 0.18
                nf = min(FRETS_AVAIL, key=lambda f: abs(f - fret))
                cands.append((abs(fret - nf) * 1.45 + pen, st, nf, open_m + nf))
        if not cands:
            return "HighE", 22, 86
        cands.sort(key=lambda t: t[0])
        _, st, nf, base_m = cands[0]
        return st, nf, base_m

    def _get_sample(self, st: str, fret: int, artic: str) -> np.ndarray:
        key = (st, fret, artic)
        if key not in self.cache:
            path = os.path.join(self.sdir, f"{st}_f{fret:02d}_{artic}.flac")
            if not os.path.exists(path):
                path = os.path.join(self.sdir, f"{st}_f{fret:02d}_med.flac")
            x = load_audio(path, mono=True, trim_onset=True)
            pk = float(np.max(np.abs(x))) + 1e-8
            tgt = {"soft": 0.50, "med": 0.74, "hard": 0.94, "ho": 0.70, "po": 0.68,
                   "mute_med": 0.68, "mute_hard": 0.90}.get(artic, 0.74)
            self.cache[key] = (x / pk * tgt).astype(np.float32)
        return self.cache[key]

    def render_solo_voice(self, events, n_samples: int, bpm: float,
                          guitarist: str = "moore", seed: int = 42) -> np.ndarray:
        """Monophonic lead guitar renderer with TRUE LEFT-HAND CHOKE (zero IMD mud!),
        cubic Catmull-Rom bends, pick rakes, vocal slide-ins, real _ho/_po, and fret noise!

        Event dict or tuple:
          (qb, dqb, pitch, vel, bend_st, vib_cents, artic, slide_in_st, rake)
        """
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)

        # Guitarist-specific human timing & vibrato signatures
        cfg = {
            "moore":    dict(jit_ms=9.5, vib_hz=4.9, vib_del=0.26, bend_spd=0.34, choke_ms=24.0),
            "yngwie":   dict(jit_ms=4.5, vib_hz=6.4, vib_del=0.18, bend_spd=0.22, choke_ms=16.0),
            "satriani": dict(jit_ms=6.5, vib_hz=5.6, vib_del=0.22, bend_spd=0.26, choke_ms=20.0),
        }[guitarist]

        # Precompute humanized start sample indices so every note cleanly chokes the previous one!
        starts = []
        for ev in events:
            qb = ev[0]
            # Subtle blues laid-back pocket for Moore (+6 ms behind the beat!), crisp on-top for Yngwie
            pocket = 0.006 if guitarist == "moore" else (-0.002 if guitarist == "yngwie" else 0.002)
            t0 = max(0.0, qb * spb + pocket + float(rng.normal(0.0, cfg["jit_ms"] / 1000.0)))
            starts.append(int(t0 * SR))

        prev_p = None
        prev_end_qb = -10.0

        for idx_ev, ev in enumerate(events):
            qb, dqb, p, vel, bnd, vib, artic, slide_in, rake = ev
            s_idx = starts[idx_ev]
            dur_s = max(0.045, dqb * spb)
            next_s_idx = starts[idx_ev + 1] if (idx_ev + 1 < len(starts)) else n_samples

            # 1. Pick Rake ("chk-chk-WAAAH!" — signature Gary Moore / Micky Moody blues launch!)
            if rake and self.rake_noises:
                rk1 = self.rake_noises[int(rng.integers(0, len(self.rake_noises)))]
                rk2 = self.rake_noises[int(rng.integers(0, len(self.rake_noises)))]
                place_mono(buf, rk1[:int(0.025 * SR)], max(0, s_idx - int(0.022 * SR)), gain=0.16 * (vel / 110.0))
                place_mono(buf, rk2[:int(0.020 * SR)], max(0, s_idx - int(0.011 * SR)), gain=0.24 * (vel / 110.0))

            # 2. Real Fretboard Slide / Fingering Noise on big shifts or phrase entries
            if self.fret_noises and not rake:
                gap_s = (qb - prev_end_qb) * spb
                if (prev_p is not None and abs(p - prev_p) >= 5 and artic != "legato") or (gap_s > 0.55):
                    fn = self.fret_noises[int(rng.integers(0, len(self.fret_noises)))]
                    place_mono(buf, fn, max(0, s_idx - int(0.048 * SR)), gain=0.05 * (vel / 110.0))

            # 3. Choose real DI sample & articulation
            st, nf, base_m = self._choose_string(p, style=guitarist)
            use_art = artic
            if use_art == "auto":
                use_art = "soft" if vel < 76 else ("med" if vel < 103 else "hard")
            elif use_art == "legato":
                if prev_p is not None and p > prev_p:
                    use_art = "ho"
                elif prev_p is not None and p < prev_p:
                    use_art = "po"
                else:
                    use_art = "soft"

            raw = self._get_sample(st, nf, use_art)

            # Enforce monophonic choke: note fades out smoothly within choke_ms of the NEXT note's onset!
            choke_n = int(cfg["choke_ms"] / 1000.0 * SR)
            max_end_idx = min(n_samples, next_s_idx + choke_n)
            natural_end_idx = min(n_samples, s_idx + int((dur_s + 0.16) * SR))
            note_end_idx = min(max_end_idx, natural_end_idx)
            n_out = max(64, note_end_idx - s_idx)
            t = np.arange(n_out, dtype=np.float64) / SR

            # Pitch trajectory: base shift + human intonation + optional slide-in + bend + delayed finger vibrato
            semi = np.full(n_out, float(p - base_m) + float(rng.uniform(-3.0, 3.0)) / 100.0, dtype=np.float64)

            if abs(slide_in) > 1e-3:
                sl_dur = 0.068 if guitarist == "moore" else 0.045
                us = np.clip(t / sl_dur, 0.0, 1.0)
                semi += slide_in * (1.0 - us * us * (3.0 - 2.0 * us))

            if abs(bnd) > 1e-3:
                b_del = 0.065 if guitarist == "moore" else 0.035
                b_dur = min(max(0.09, dur_s * cfg["bend_spd"]), 0.38)
                ub = np.clip((t - b_del) / b_dur, 0.0, 1.0)
                s_c = ub * ub * (3.0 - 2.0 * ub)
                semi += (bnd + 0.035 * np.sin(np.pi * ub)) * s_c

            if vib > 0.5 and dur_s > 0.22:
                vhz = cfg["vib_hz"] * float(rng.uniform(0.95, 1.05))
                venv = np.clip((t - cfg["vib_del"]) / 0.22, 0.0, 1.0)
                # Real guitar finger vibrato bends predominantly UP from center pitch!
                vw = 0.55 * np.sin(2.0 * np.pi * vhz * t) + 0.45 * (0.5 - 0.5 * np.cos(2.0 * np.pi * vhz * t))
                semi += (vib / 100.0) * venv * vw

            ratio = np.power(2.0, semi / 12.0)
            pos = np.cumsum(ratio) - ratio[0]
            out = cubic_resample(raw.astype(np.float64), pos)

            # Natural attack + clean release / monophonic choke envelope
            env = np.ones(n_out, dtype=np.float64)
            atk_n = min(int(0.002 * SR), n_out)
            if atk_n > 1:
                env[:atk_n] = np.linspace(0.0, 1.0, atk_n)

            # If choked by next note, fade cleanly across [next_s_idx - s_idx .. note_end_idx - s_idx]
            if next_s_idx < natural_end_idx and next_s_idx > s_idx:
                c0 = max(atk_n, next_s_idx - s_idx)
                cn = n_out - c0
                if cn > 1:
                    env[c0:] *= np.cos(np.linspace(0.0, 0.5 * np.pi, cn)) ** 2
            else:
                r0 = min(n_out - 1, int(dur_s * SR))
                rn = n_out - r0
                if rn > 1:
                    env[r0:] *= np.exp(-np.linspace(0.0, 5.5, rn))

            vel_g = (vel / 127.0) ** 0.70
            # Subtle harmonic feedback swell on long bent notes (>1.2s) — pure Gary Moore magic!
            if abs(bnd) > 0.5 and dur_s > 1.1:
                swell = 1.0 + 0.22 * np.clip((t - 0.45) / 0.85, 0.0, 1.0)
                env *= swell

            place_mono(buf, (out * env * vel_g).astype(np.float32), s_idx, gain=1.0)
            prev_p = p
            prev_end_qb = qb + dqb

        return buf

    def render_poly_rhythm(self, events, n_samples: int, bpm: float, seed: int = 99) -> np.ndarray:
        """Polyphonic real Strat rhythm guitar (chords & palm-mutes)."""
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)
        for qb, dqb, p, vel, artic in events:
            t0 = max(0.0, qb * spb + float(rng.normal(0.0, 0.005)))
            dur_s = max(0.05, dqb * spb)
            st, nf, base_m = self._choose_string(p, style="rhythm")
            raw = self._get_sample(st, nf, artic)
            n_out = max(64, int((dur_s + 0.12) * SR))
            pos = np.arange(n_out, dtype=np.float64) * (2.0 ** ((p - base_m) / 12.0))
            out = cubic_resample(raw.astype(np.float64), pos)
            env = np.ones(n_out, dtype=np.float64)
            r0 = min(n_out - 1, int(dur_s * SR))
            if n_out - r0 > 1:
                env[r0:] = np.exp(-np.linspace(0.0, 6.0, n_out - r0))
            place_mono(buf, (out * env * ((vel / 127.0) ** 0.75)).astype(np.float32), int(t0 * SR), gain=1.0)
        return buf


# ---------------------------------------------------------------------------
# 2. THREE DISTINCT REAL TUBE AMP + SAG + REAL 4x12 CABINET IR VOICINGS!
# ---------------------------------------------------------------------------
def _tube_amp_with_sag(x: np.ndarray, drive1: float, drive2: float, sag_amt: float = 0.28) -> np.ndarray:
    """4x oversampled dual-stage asymmetric 12AX7/EL34 tube amp with dynamic power-supply sag."""
    # Smooth RMS envelope follower for authentic vintage tube sag (droops on hard pick, blooms on sustain!)
    win = int(0.040 * SR)
    env = np.sqrt(np.maximum(fftconvolve(x ** 2, np.ones(win, dtype=np.float32) / win, mode="same"), 0.0) + 1e-8)
    sag = 1.0 / (1.0 + sag_amt * np.clip(env * 4.5, 0.0, 2.5))
    x_sagged = (x * sag).astype(np.float32)

    x4 = resample_poly(x_sagged, 4, 1)
    # Asymmetric triode stage 1 + warm power-tube stage 2
    g1 = np.tanh(drive1 * (x4 + 0.055)) - np.tanh(drive1 * 0.055)
    g2 = np.tanh(drive2 * (g1 - 0.032)) + np.tanh(drive2 * 0.032)
    return resample_poly(g2, 1, 4)[:len(x)].astype(np.float32)


def process_guitar_rig(di_mono: np.ndarray, rig: str) -> np.ndarray:
    ir_sm57a = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "001a-SM57-V30-4x12.wav"), mono=True)
    ir_sm57b = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "002a-SM57-V30-4x12.wav"), mono=True)
    ir_sm57c = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "003a-SM57-V30-4x12.wav"), mono=True)
    ir_u87   = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_U87.wav"), mono=True)
    ir_441   = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_MD441.wav"), mono=True)
    for ir in (ir_sm57a, ir_sm57b, ir_sm57c, ir_u87, ir_441):
        ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-8)

    if rig == "moore":
        # Gary Moore / Micky Moody: Warm Les Paul Neck PAF Humbucker -> Marshall JTM45 / Bluesbreaker
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=82.0),
            pb.PeakFilter(cutoff_frequency_hz=310.0, gain_db=4.2, q=0.9),   # Fat mahogany PAF body!
            pb.PeakFilter(cutoff_frequency_hz=780.0, gain_db=4.5, q=1.05),  # Vocal blues cry!
            pb.HighShelfFilter(cutoff_frequency_hz=2800.0, gain_db=-2.8),   # Smooth PAF warmth
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=3.6, drive2=2.2, sag_amt=0.35)
        cab = (0.62 * fftconvolve(amp, ir_u87, mode="full")[:len(amp)] +
               0.38 * fftconvolve(amp, ir_441, mode="full")[:len(amp)]).astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        st = np.stack([cab, cab], axis=1)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=90.0),
            pb.LowpassFilter(cutoff_frequency_hz=4100.0),
            pb.Compressor(threshold_db=-16.0, ratio=2.6, attack_ms=16.0, release_ms=150.0),
            pb.Delay(delay_seconds=0.40, feedback=0.20, mix=0.11),
            pb.Reverb(room_size=0.62, damping=0.70, wet_level=0.22, dry_level=0.84, width=0.85),
        ])
        out = run_pb(post, st)
        return out * (0.85 / (np.max(np.abs(out)) + 1e-8))

    elif rig == "yngwie":
        # Yngwie Malmsteen: Glassy Scalloped Neck Strat -> DOD 250 + Marshall Plexi -> SM57 V30 4x12!
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=105.0),
            pb.PeakFilter(cutoff_frequency_hz=550.0, gain_db=-2.0, q=1.1),  # Hollow Strat single-coil scoop!
            pb.PeakFilter(cutoff_frequency_hz=1650.0, gain_db=5.0, q=1.2),  # Singing scalloped-fret bell bite!
            pb.LowpassFilter(cutoff_frequency_hz=5600.0),
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=4.8, drive2=2.7, sag_amt=0.22)
        cab = (0.58 * fftconvolve(amp, ir_sm57a, mode="full")[:len(amp)] +
               0.42 * fftconvolve(amp, ir_sm57b, mode="full")[:len(amp)]).astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        st = np.stack([cab, cab], axis=1)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=105.0),
            pb.LowpassFilter(cutoff_frequency_hz=4500.0),
            pb.Compressor(threshold_db=-15.0, ratio=3.0, attack_ms=10.0, release_ms=110.0),
            pb.Delay(delay_seconds=0.31, feedback=0.24, mix=0.15),
            pb.Reverb(room_size=0.56, damping=0.66, wet_level=0.20, dry_level=0.84, width=0.85),
        ])
        out = run_pb(post, st)
        return out * (0.85 / (np.max(np.abs(out)) + 1e-8))

    elif rig == "satriani":
        # G3 Lyrical (Satriani / Blackmore): Singing Hot Bridge Humbucker -> Fluid Marshall Lead + Micro-Chorus!
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=115.0),
            pb.PeakFilter(cutoff_frequency_hz=1100.0, gain_db=4.8, q=1.15),
            pb.LowpassFilter(cutoff_frequency_hz=5200.0),
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=4.3, drive2=2.5, sag_amt=0.25)
        cab = (0.55 * fftconvolve(amp, ir_sm57c, mode="full")[:len(amp)] +
               0.45 * fftconvolve(amp, ir_u87, mode="full")[:len(amp)]).astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        st = np.stack([cab, cab], axis=1)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=100.0),
            pb.LowpassFilter(cutoff_frequency_hz=4350.0),
            pb.Chorus(rate_hz=0.75, depth=0.18, mix=0.16),
            pb.Delay(delay_seconds=0.37, feedback=0.24, mix=0.15),
            pb.Reverb(room_size=0.60, damping=0.68, wet_level=0.21, dry_level=0.84, width=0.90),
        ])
        out = run_pb(post, st)
        return out * (0.85 / (np.max(np.abs(out)) + 1e-8))

    else:  # "rhythm_crunch"
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=115.0),
            pb.PeakFilter(cutoff_frequency_hz=420.0, gain_db=-2.2, q=1.0),
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=2.1, drive2=1.4, sag_amt=0.18)
        cab = fftconvolve(amp, ir_u87, mode="full")[:len(amp)].astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        post = pb.Pedalboard([
            pb.LowpassFilter(cutoff_frequency_hz=3700.0),
            pb.Compressor(threshold_db=-18.0, ratio=2.4, attack_ms=12.0, release_ms=100.0),
            pb.Reverb(room_size=0.38, damping=0.72, wet_level=0.15, dry_level=0.88),
        ])
        return run_pb(post, cab)


# ---------------------------------------------------------------------------
# 3. 100% REAL CLOSE-MIKED STUDIO ROCK DRUMS: AVL RED ZEPPELIN 5pc!
# ---------------------------------------------------------------------------
class AVLRedZeppelinDrums:
    """Close-miked classic 1970s/80s studio rock kit (Ludwig 26" Kick, Porkpie Snare,
    Sabian Rock Hats w/ choke, Zildjian A20/K17 Crashes & 24" Ride, 3 Ludwig Toms!)."""

    def __init__(self):
        ddir = os.path.join(STUDIO_DIR, "avl_red_zeppelin")
        self.pieces = {}
        names = [
            "36-Ludwig26Kick", "37-Sidestick2", "38-PorkpieSnare", "40-PorkpieSnareEdge",
            "42-SabianRockHatClosed", "44-SabianRockHatPedal", "46-SabianRockHatSemiOpen", "48-SabianRockHatSwish",
            "49-ZildjianA20Crash", "57-ZildjianK17Crash", "51-ZildjianA24Ride", "53-ZildjianA24RideBell",
            "45-Ludwig14Tom", "41-Ludwig16FloorTom", "43-Ludwig18FloorTom",
        ]
        for nm in names:
            vels = []
            for v in range(1, 6):
                p = os.path.join(ddir, f"{nm}-{v}.flac")
                if os.path.exists(p):
                    vels.append(load_audio(p, mono=True, trim_onset=True))
            self.pieces[nm] = vels

    def _hit(self, nm: str, vel_1_to_5: int, rng: np.random.Generator) -> np.ndarray:
        arr = self.pieces[nm]
        idx = int(np.clip(vel_1_to_5 - 1, 0, len(arr) - 1))
        x = arr[idx]
        # Subtle micro-pitch humanization (+-0.6%) to eliminate identical-hit machine gunning!
        rate = float(rng.uniform(0.994, 1.006))
        pos = np.arange(int(len(x) / rate), dtype=np.float64) * rate
        return cubic_resample(x.astype(np.float64), pos).astype(np.float32)

    def render_groove(self, n_bars: int, bpm: float, n_samples: int,
                      mode: str = "g3_rock", fill_bars=(), crash_bars=(), seed: int = 77) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros((n_samples, 2), dtype=np.float32)
        hat = np.zeros((n_samples, 2), dtype=np.float32)
        open_hat_end = -1

        for bar in range(n_bars):
            is_fill = (bar in fill_bars)
            for step in range(8):
                swing = (0.022 if mode == "slow_ballad" else 0.014) * spb if (step % 2 == 1) else 0.0
                jit = float(rng.normal(0.0, 0.0055))
                t = max(0.0, (bar * 4.0 + step * 0.5) * spb + swing + jit)
                idx = int(t * SR)
                if idx >= n_samples:
                    continue

                if mode == "slow_ballad":
                    # Deep Gary Moore slow blues-ballad pocket (Sidestick first half -> Porkpie Snare second half!)
                    if step == 0:
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 3 if bar < 8 else 4, rng), idx, gain=0.86, pan=0.0)
                    elif step == 5 and bar % 2 == 1:
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 2, rng), idx, gain=0.62, pan=0.0)
                    elif step == 7 and bar in fill_bars:
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 3, rng), idx, gain=0.70, pan=0.0)

                    if is_fill and step >= 5:
                        if step == 5:
                            place_stereo(buf, self._hit("45-Ludwig14Tom", 3, rng), idx, gain=0.68, pan=-0.22)
                        elif step == 6:
                            place_stereo(buf, self._hit("41-Ludwig16FloorTom", 3, rng), idx, gain=0.72, pan=0.12)
                        elif step == 7:
                            place_stereo(buf, self._hit("43-Ludwig18FloorTom", 4, rng), idx, gain=0.78, pan=0.35)
                    else:
                        if step in (2, 6):
                            if bar < 8:
                                place_stereo(buf, self._hit("37-Sidestick2", 3, rng), idx, gain=0.72, pan=-0.04)
                            else:
                                place_stereo(buf, self._hit("38-PorkpieSnare", 4, rng), idx, gain=0.76, pan=-0.04)
                        elif step == 7 and bar % 2 == 0 and bar >= 8:
                            place_stereo(buf, self._hit("40-PorkpieSnareEdge", 1, rng), idx, gain=0.34, pan=-0.04)

                        # Silky Zildjian 24" Ride Cymbal
                        rv = 3 if step % 2 == 0 else 2
                        place_stereo(buf, self._hit("51-ZildjianA24Ride", rv, rng), idx,
                                     gain=0.34 if step % 2 == 0 else 0.24, pan=0.28)

                    if step == 0 and bar in crash_bars:
                        c_nm = "57-ZildjianK17Crash" if (bar % 8 == 0) else "49-ZildjianA20Crash"
                        place_stereo(buf, self._hit(c_nm, 3, rng), idx, gain=0.44, pan=-0.32 if bar % 8 == 0 else 0.34)

                else:  # "g3_rock" — Authentic live Whitesnake / Deep Purple / G3 Live rock pocket!
                    # 26" Ludwig Bonham Kick
                    if step == 0:
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 5, rng), idx, gain=0.94, pan=0.0)
                    elif step == 5:
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 4, rng), idx, gain=0.80, pan=0.0)
                    elif step == 3 and bar % 2 == 1:
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 3, rng), idx, gain=0.64, pan=0.0)

                    if is_fill and step >= 4:
                        # Real cascading 3-tom Ludwig fill (Snare -> 14" Tom -> 16" Floor -> 18" Floor!)
                        if step == 4:
                            place_stereo(buf, self._hit("38-PorkpieSnare", 4, rng), idx, gain=0.82, pan=-0.05)
                        elif step == 5:
                            place_stereo(buf, self._hit("45-Ludwig14Tom", 4, rng), idx, gain=0.78, pan=-0.26)
                        elif step == 6:
                            place_stereo(buf, self._hit("41-Ludwig16FloorTom", 4, rng), idx, gain=0.82, pan=0.14)
                        elif step == 7:
                            place_stereo(buf, self._hit("43-Ludwig18FloorTom", 5, rng), idx, gain=0.88, pan=0.38)
                    else:
                        if step in (2, 6):
                            place_stereo(buf, self._hit("38-PorkpieSnare", 5 if bar >= 12 else 4, rng), idx, gain=0.88, pan=-0.03)
                        elif step in (3, 7) and bar % 2 == 0:
                            # Authentic subtle Porkpie ghost-note snare!
                            place_stereo(buf, self._hit("40-PorkpieSnareEdge", 1, rng), idx, gain=0.32, pan=-0.03)

                        # Switch from Sabian Rock Hats to Zildjian 24" Ride during the climactic harmonized finale!
                        use_ride = (bar >= n_bars - 8)
                        if use_ride:
                            r_nm = "53-ZildjianA24RideBell" if step in (0, 4) else "51-ZildjianA24Ride"
                            place_stereo(buf, self._hit(r_nm, 4 if step % 2 == 0 else 2, rng), idx,
                                         gain=0.34 if step % 2 == 0 else 0.25, pan=0.28)
                        else:
                            if step == 7 and bar % 2 == 1:
                                h = self._hit("46-SabianRockHatSemiOpen", 3, rng)
                                place_stereo(hat, h, idx, gain=0.40, pan=-0.26)
                                open_hat_end = min(n_samples, idx + len(h))
                            else:
                                if open_hat_end > idx:
                                    cn = min(int(0.015 * SR), open_hat_end - idx)
                                    hat[idx:idx + cn] *= np.linspace(1.0, 0.0, cn)[:, None]
                                    hat[idx + cn:open_hat_end] = 0.0
                                    open_hat_end = -1
                                hv = 4 if step % 2 == 0 else 2
                                place_stereo(hat, self._hit("42-SabianRockHatClosed", hv, rng), idx,
                                             gain=0.38 if step % 2 == 0 else 0.26, pan=-0.26)

                    if step == 0 and bar in crash_bars:
                        c_nm = "49-ZildjianA20Crash" if (bar % 8 == 0) else "57-ZildjianK17Crash"
                        place_stereo(buf, self._hit(c_nm, 4, rng), idx, gain=0.52, pan=-0.35 if bar % 8 == 0 else 0.35)

        # Grand final hit (Kick + both Zildjian crashes!)
        end_idx = int(n_bars * 4.0 * spb * SR)
        if end_idx < n_samples:
            place_stereo(buf, self._hit("36-Ludwig26Kick", 5 if mode == "g3_rock" else 3, rng), end_idx, gain=0.92, pan=0.0)
            place_stereo(buf, self._hit("49-ZildjianA20Crash", 4 if mode == "g3_rock" else 3, rng), end_idx, gain=0.52, pan=-0.32)
            place_stereo(buf, self._hit("57-ZildjianK17Crash", 4 if mode == "g3_rock" else 3, rng), end_idx, gain=0.46, pan=0.34)

        drums = buf + hat
        # Real studio drum room ambience + analog bus punch (Pedalboard)
        bus = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=35.0),
            pb.LowShelfFilter(cutoff_frequency_hz=85.0, gain_db=2.8),
            pb.HighShelfFilter(cutoff_frequency_hz=6800.0, gain_db=-2.2),
            pb.Compressor(threshold_db=-13.0, ratio=2.8, attack_ms=16.0, release_ms=110.0),
            pb.Reverb(room_size=0.34, damping=0.68, wet_level=0.14, dry_level=0.90, width=0.80),
        ])
        return run_pb(bus, drums)


# ---------------------------------------------------------------------------
# 4. 100% REAL 24-BIT RECORDED ELECTRIC BASS (karoryfer.growlybass, Round-Robin!)
# ---------------------------------------------------------------------------
BASS_NOTE_MAP = {
    "db2": 37, "e2": 40, "gb2": 42, "a2": 45,
    "c3": 48, "eb3": 51, "gb3": 54, "a3": 57,
    "c4": 60, "eb4": 63, "gb4": 66, "a4": 69,
}


class RealGrowlyBass:
    def __init__(self):
        bdir = os.path.join(STUDIO_DIR, "growlybass")
        self.samples = {}
        for nm, midi_p in BASS_NOTE_MAP.items():
            rrs = []
            for tag in ("f_rr1", "f_rr2", "ff_rr1"):
                p = os.path.join(bdir, f"{nm}_{tag}.wav")
                if os.path.exists(p):
                    x = load_audio(p, mono=True, trim_onset=True)
                    x /= (np.max(np.abs(x)) + 1e-8)
                    rrs.append(x)
            if rrs:
                self.samples[midi_p] = rrs
        self.avail = sorted(self.samples.keys())
        self.rr_cnt = 0

    def render_bass(self, chords, bpm: float, n_samples: int, mode: str = "rock") -> np.ndarray:
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)
        for bar, (root, _) in enumerate(chords):
            r = root - 12  # D2 = 38, C2 = 36, Bb1 -> 46 or 34 -> keep cleanly in [36..52]
            if r < 36:
                r += 12
            b0 = bar * 4.0
            if mode == "slow_ballad":
                pats = [(0.0, 2.35, r, 0.92), (2.5, 0.95, r + 7, 0.78), (3.5, 0.48, r + 5, 0.76)]
            else:
                pats = [(0.0, 1.42, r, 0.95), (1.5, 0.92, r + 7, 0.82), (2.5, 0.92, r, 0.90), (3.5, 0.46, r + 5, 0.84)]
            for off, dqb, p, g in pats:
                self._place_note(buf, p, (b0 + off) * spb, dqb * spb, g)
        # Final root
        r0 = chords[0][0] - 12
        self._place_note(buf, r0, len(chords) * 4.0 * spb, 3.4 * spb, 0.95)

        # Warm Ampeg/Marshall U87 bass cabinet glue
        ir_u87 = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_U87.wav"), mono=True)
        ir_u87 /= (np.sqrt(np.sum(ir_u87 ** 2)) + 1e-8)
        cab = fftconvolve(buf, ir_u87, mode="full")[:len(buf)].astype(np.float32)
        mix_b = (0.55 * buf + 0.45 * cab).astype(np.float32)
        board = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=40.0),
            pb.LowShelfFilter(cutoff_frequency_hz=90.0, gain_db=3.8),
            pb.LowpassFilter(cutoff_frequency_hz=1550.0),
            pb.Compressor(threshold_db=-14.0, ratio=3.5, attack_ms=10.0, release_ms=95.0),
        ])
        out = run_pb(board, mix_b)
        return out * (0.82 / (np.max(np.abs(out)) + 1e-8))

    def _place_note(self, buf: np.ndarray, midi_p: int, t0: float, dur_s: float, gain: float):
        best = min(self.avail, key=lambda k: abs(k - midi_p))
        rrs = self.samples[best]
        raw = rrs[self.rr_cnt % len(rrs)]
        self.rr_cnt += 1
        ratio = 2.0 ** ((midi_p - best) / 12.0)
        n_out = max(64, int((dur_s + 0.14) * SR))
        pos = np.arange(n_out, dtype=np.float64) * ratio
        out = cubic_resample(raw.astype(np.float64), pos)
        env = np.ones(n_out, dtype=np.float64)
        r0 = min(n_out - 1, int(dur_s * SR))
        if n_out - r0 > 1:
            env[r0:] = np.exp(-np.linspace(0.0, 5.5, n_out - r0))
        place_mono(buf, (out * env * gain).astype(np.float32), int(t0 * SR), gain=1.0)


# ---------------------------------------------------------------------------
# 5. MULTI-SAMPLED STUDIO PIANO & HAMMOND B3 ORGAN
# ---------------------------------------------------------------------------
NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


class MultiSampleKeyboards:
    def __init__(self, folder_name: str):
        self.folder = os.path.join(SF_DIR, folder_name)
        self.samples = {}
        for fn in os.listdir(self.folder):
            if fn.endswith(".npy"):
                name = fn[:-4]
                for octv in range(0, 9):
                    for pc, nn in enumerate(NOTE_NAMES):
                        if name == f"{nn}{octv}":
                            self.samples[12 * (octv + 1) + pc] = np.load(os.path.join(self.folder, fn)).astype(np.float32)
        self.avail = sorted(self.samples.keys())

    def note(self, midi_p: int, dur_s: float, vel: int = 80) -> np.ndarray:
        best = min(self.avail, key=lambda k: abs(k - midi_p))
        raw = self.samples[best]
        n_out = max(64, int((dur_s + 0.35) * SR))
        pos = np.arange(n_out, dtype=np.float64) * (2.0 ** ((midi_p - best) / 12.0))
        out = cubic_resample(raw.astype(np.float64), pos)
        env = np.ones(n_out, dtype=np.float64)
        r0 = min(n_out - 1, int(dur_s * SR))
        if n_out - r0 > 1:
            env[r0:] = np.exp(-np.linspace(0.0, 5.2, n_out - r0))
        return (out * env * ((vel / 127.0) ** 0.78)).astype(np.float32)


def render_organ_pad(chords, bpm: float, n_samples: int, inst: MultiSampleKeyboards) -> np.ndarray:
    spb = 60.0 / bpm
    buf = np.zeros(n_samples, dtype=np.float32)
    for bar, (_, notes) in enumerate(chords):
        for p in notes:
            place_mono(buf, inst.note(p + 12, 3.85 * spb, 62), int(bar * 4.0 * spb * SR), gain=0.35)
    for p in [62, 65, 69]:
        place_mono(buf, inst.note(p, 3.4 * spb, 60), int(len(chords) * 4.0 * spb * SR), gain=0.35)
    st = np.stack([buf, buf], axis=1)
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=180.0),
        pb.LowpassFilter(cutoff_frequency_hz=2500.0),
        pb.Chorus(rate_hz=1.4, depth=0.35, mix=0.45),
        pb.Reverb(room_size=0.52, damping=0.72, wet_level=0.26, dry_level=0.80),
    ])
    out = run_pb(board, st)
    return out * (0.65 / (np.max(np.abs(out)) + 1e-8))


def render_piano_ballad(chords, bpm: float, n_samples: int, inst: MultiSampleKeyboards) -> np.ndarray:
    spb = 60.0 / bpm
    buf = np.zeros((n_samples, 2), dtype=np.float32)
    for bar, (root, notes) in enumerate(chords):
        b0 = bar * 4.0
        place_stereo(buf, inst.note(root - 12, 3.85 * spb, 74), int(b0 * spb * SR), gain=0.52, pan=-0.26)
        place_stereo(buf, inst.note(root, 3.50 * spb, 66), int((b0 + 0.5) * spb * SR), gain=0.46, pan=-0.16)
        arp = [notes[0] + 12, notes[1] + 12, notes[2] + 12, notes[1] + 12,
               notes[2] + 12, notes[0] + 12, notes[1] + 12, notes[2] + 12]
        for s, p in enumerate(arp):
            vel = 74 if s in (0, 4) else 56
            place_stereo(buf, inst.note(p, 1.0 * spb, vel), int((b0 + s * 0.5) * spb * SR),
                         gain=0.46, pan=0.16 + 0.08 * (s % 3 - 1))
    for j, p in enumerate([38, 50, 57, 62, 65, 69]):
        place_stereo(buf, inst.note(p, 3.6 * spb, 74), int((len(chords) * 4.0 + j * 0.05) * spb * SR),
                     gain=0.50, pan=-0.2 + j * 0.08)
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=72.0),
        pb.LowpassFilter(cutoff_frequency_hz=6200.0),
        pb.Reverb(room_size=0.64, damping=0.66, wet_level=0.25, dry_level=0.82),
    ])
    out = run_pb(board, buf)
    return out * (0.80 / (np.max(np.abs(out)) + 1e-8))


def make_rhythm_chords(chords):
    ev = []
    for bar, (root, notes) in enumerate(chords):
        b0 = bar * 4.0
        for j, p in enumerate(notes):
            ev.append((b0 + j * 0.03, 1.45, p, 72, "soft"))
        ev.append((b0 + 2.50, 0.45, root, 78, "mute_med"))
        ev.append((b0 + 3.50, 0.45, root + 7, 74, "mute_med"))
    for j, p in enumerate([50, 57, 62, 65]):
        ev.append((len(chords) * 4.0 + j * 0.04, 3.4, p, 76, "soft"))
    return ev


# ---------------------------------------------------------------------------
# 6. COMPOSITIONS: G3 DUET (MOORE/MOODY vs YNGWIE), G3 TRIO (3 GUITARISTS!), SLOW BALLAD DUET
# ---------------------------------------------------------------------------
# Event tuple: (qb, dqb, pitch, vel, bend_st, vib_cents, artic, slide_in_st, rake)

def _shift(events, bar_offset):
    qb_off = bar_offset * 4.0
    return [(e[0] + qb_off, *e[1:]) for e in events]


# Iconic reusable G3 Q&A phrases (D Minor Blues x D Harmonic Minor)
PHRASE_MOORE_Q1 = [
    # Soulful Gary Moore / Micky Moody 4-bar blues Question (pick rake -> singing G5->A5 bend -> Ab blue note!)
    (0.50, 0.45, 74, 88, 0.0, 0.0, "auto", -2.0, False),    # Slide-in D5
    (1.00, 0.50, 77, 94, 0.0, 0.0, "legato", 0.0, False),   # F5 hammer-on
    (1.50, 2.20, 79, 112, 2.0, 28.0, "auto", 0.0, True),    # PICK RAKE -> G5->A5 crying bend!
    # Breathing rest 3.70..5.50
    (5.50, 0.35, 81, 92, 0.0, 0.0, "auto", 0.0, False),
    (5.85, 0.35, 80, 90, 0.0, 0.0, "legato", 0.0, False),   # Ab5 blue note!
    (6.20, 0.35, 79, 88, 0.0, 0.0, "legato", 0.0, False),
    (6.55, 0.45, 77, 92, 0.0, 0.0, "auto", 0.0, False),
    (7.00, 1.60, 74, 98, 0.0, 26.0, "auto", 0.0, False),    # D5 warm vibrato
    # Rest 8.60..10.00
    (10.00, 0.45, 72, 86, 0.0, 0.0, "auto", -2.0, False),
    (10.50, 1.45, 76, 102, 1.0, 24.0, "auto", 0.0, True),   # E5->F5 half bend w/ rake!
    (12.20, 0.45, 74, 88, 0.0, 0.0, "auto", 0.0, False),
    (12.70, 1.90, 73, 100, 0.0, 26.0, "auto", 0.0, False),  # Open Question on C#5 over A7!
]

PHRASE_YNGWIE_A1 = [
    # Fiery Yngwie 4-bar neoclassical Answer (harmonic-minor sweep -> fast vibrato -> diminished-7th cascade!)
    (0.00, 0.25, 74, 96, 0.0, 0.0, "auto", 0.0, False),
    (0.25, 0.25, 76, 92, 0.0, 0.0, "legato", 0.0, False),
    (0.50, 0.25, 77, 94, 0.0, 0.0, "legato", 0.0, False),
    (0.75, 0.25, 79, 98, 0.0, 0.0, "auto", 0.0, False),
    (1.00, 0.25, 81, 100, 0.0, 0.0, "legato", 0.0, False),
    (1.25, 0.25, 82, 102, 0.0, 0.0, "legato", 0.0, False),
    (1.50, 0.25, 85, 106, 0.0, 0.0, "auto", 0.0, False),    # C#6!
    (1.75, 1.90, 86, 114, 0.0, 32.0, "auto", 0.0, False),   # D6 wide scalloped vibrato!
    # Rest 3.65..5.00
    (5.00, 0.25, 85, 100, 0.0, 0.0, "auto", 0.0, False),
    (5.25, 0.25, 82, 96, 0.0, 0.0, "legato", 0.0, False),
    (5.50, 0.25, 79, 98, 0.0, 0.0, "auto", 0.0, False),
    (5.75, 0.25, 76, 96, 0.0, 0.0, "legato", 0.0, False),
    (6.00, 0.25, 79, 100, 0.0, 0.0, "auto", 0.0, False),
    (6.25, 0.25, 82, 102, 0.0, 0.0, "legato", 0.0, False),
    (6.50, 0.25, 85, 106, 0.0, 0.0, "auto", 0.0, False),
    (6.75, 1.75, 84, 116, 2.0, 32.0, "auto", 0.0, False),   # C6->D6 soaring bend!
    # Rest 8.50..10.00 -> Crisp baroque turnaround into D5
    (10.00, 0.25, 81, 98, 0.0, 0.0, "auto", 0.0, False),
    (10.25, 0.25, 79, 94, 0.0, 0.0, "legato", 0.0, False),
    (10.50, 0.25, 77, 96, 0.0, 0.0, "legato", 0.0, False),
    (10.75, 0.25, 76, 98, 0.0, 0.0, "auto", 0.0, False),
    (11.00, 0.25, 77, 100, 0.0, 0.0, "legato", 0.0, False),
    (11.25, 0.25, 76, 96, 0.0, 0.0, "legato", 0.0, False),
    (11.50, 0.25, 74, 98, 0.0, 0.0, "auto", 0.0, False),
    (11.75, 0.25, 73, 102, 0.0, 0.0, "legato", 0.0, False),
    (12.00, 2.40, 74, 110, 0.0, 30.0, "auto", 0.0, False),  # Firm D5 neoclassical Answer!
]

PHRASE_SATRIANI_C1 = [
    # Guitarist 3 (Satriani / Blackmore): Singing lyrical Dorian/Blues melodies + octave leap!
    (0.50, 0.50, 69, 92, 0.0, 0.0, "auto", -2.0, False),    # Slide-in A4
    (1.00, 0.50, 74, 98, 0.0, 0.0, "legato", 0.0, False),   # D5
    (1.50, 0.50, 76, 100, 0.0, 0.0, "legato", 0.0, False),  # E5
    (2.00, 1.85, 77, 108, 2.0, 28.0, "auto", 0.0, False),   # F5->G5 singing vocal bend!
    # Rest 3.85..5.25
    (5.25, 0.35, 81, 100, 0.0, 0.0, "auto", -2.0, False),   # Slide up to A5
    (5.60, 0.40, 84, 104, 0.0, 0.0, "legato", 0.0, False),  # C6
    (6.00, 2.10, 81, 110, 0.0, 30.0, "auto", 0.0, False),   # Singing A5 sustain!
    # Rest 8.10..9.50
    (9.50, 0.33, 79, 96, 0.0, 0.0, "auto", 0.0, False),
    (9.83, 0.33, 81, 98, 0.0, 0.0, "legato", 0.0, False),
    (10.16, 0.34, 79, 96, 0.0, 0.0, "legato", 0.0, False),
    (10.50, 0.50, 77, 100, 0.0, 0.0, "auto", 0.0, False),
    (11.00, 0.50, 76, 98, 0.0, 0.0, "legato", 0.0, False),
    (11.50, 2.50, 79, 112, 2.0, 30.0, "auto", 0.0, True),   # Rake -> G5->A5 soaring Satriani hold!
]

# Short 2-bar & 1-bar trading Q&A licks!
TRADE_MOORE_2B_A = [
    (0.50, 0.45, 79, 96, 0.0, 0.0, "auto", -2.0, False),
    (1.00, 0.45, 81, 100, 0.0, 0.0, "legato", 0.0, False),
    (1.50, 0.50, 80, 98, 0.0, 0.0, "legato", 0.0, False),
    (2.00, 2.20, 82, 114, 2.0, 30.0, "auto", 0.0, True),    # Rake -> Bb5->C6 HUGE Gary Moore blues cry!
    (4.60, 0.40, 81, 96, 0.0, 0.0, "auto", 0.0, False),
    (5.00, 1.50, 79, 102, 0.0, 26.0, "auto", 0.0, False),
]

TRADE_YNGWIE_2B_A = [
    (0.00, 0.25, 81, 100, 0.0, 0.0, "auto", 0.0, False),
    (0.25, 0.25, 74, 92, 0.0, 0.0, "auto", 0.0, False),
    (0.50, 0.25, 82, 102, 0.0, 0.0, "auto", 0.0, False),
    (0.75, 0.25, 74, 92, 0.0, 0.0, "auto", 0.0, False),
    (1.00, 0.25, 85, 106, 0.0, 0.0, "auto", 0.0, False),
    (1.25, 0.25, 74, 92, 0.0, 0.0, "auto", 0.0, False),
    (1.50, 0.25, 86, 110, 0.0, 0.0, "auto", 0.0, False),
    (1.75, 0.25, 85, 102, 0.0, 0.0, "legato", 0.0, False),
    (2.00, 0.25, 81, 98, 0.0, 0.0, "legato", 0.0, False),
    (2.25, 0.25, 79, 96, 0.0, 0.0, "auto", 0.0, False),
    (2.50, 0.25, 77, 98, 0.0, 0.0, "legato", 0.0, False),
    (2.75, 0.25, 76, 98, 0.0, 0.0, "legato", 0.0, False),
    (3.00, 2.50, 74, 112, 0.0, 32.0, "auto", 0.0, False),
]

TRADE_MOORE_1B = [
    (0.25, 0.35, 74, 94, 0.0, 0.0, "auto", -2.0, False),
    (0.60, 0.40, 77, 98, 0.0, 0.0, "legato", 0.0, False),
    (1.00, 2.10, 79, 112, 2.0, 28.0, "auto", 0.0, True),    # Punchy 1-bar blues jab!
]

TRADE_YNGWIE_1B = [
    (0.00, 0.25, 86, 106, 0.0, 0.0, "auto", 0.0, False),
    (0.25, 0.25, 85, 100, 0.0, 0.0, "legato", 0.0, False),
    (0.50, 0.25, 81, 98, 0.0, 0.0, "legato", 0.0, False),
    (0.75, 0.25, 82, 102, 0.0, 0.0, "auto", 0.0, False),
    (1.00, 0.25, 85, 106, 0.0, 0.0, "legato", 0.0, False),
    (1.25, 2.00, 86, 114, 0.0, 32.0, "auto", 0.0, False),
]

TRADE_SATRIANI_1B = [
    (0.25, 0.35, 79, 98, 0.0, 0.0, "auto", -2.0, False),
    (0.60, 0.40, 81, 104, 0.0, 0.0, "legato", 0.0, False),
    (1.00, 2.10, 84, 114, 2.0, 30.0, "auto", 0.0, False),   # C6->D6 lyrical lift!
]

# Harmonized Twin-Guitar & 3-Guitar G3 Climax Finale (8 bars, parallel diatonic 3rds/6ths in D minor!)
FINALE_LEAD_MAIN = [
    (0.00, 0.50, 74, 104, 0.0, 0.0, "auto", -2.0, False),
    (0.50, 0.50, 76, 102, 0.0, 0.0, "legato", 0.0, False),
    (1.00, 0.50, 77, 106, 0.0, 0.0, "auto", 0.0, False),
    (1.50, 0.50, 79, 108, 0.0, 0.0, "legato", 0.0, False),
    (2.00, 1.80, 81, 114, 0.0, 28.0, "auto", 0.0, True),    # A5
    (4.50, 0.50, 79, 104, 0.0, 0.0, "auto", 0.0, False),
    (5.00, 0.50, 77, 102, 0.0, 0.0, "legato", 0.0, False),
    (5.50, 0.50, 76, 104, 0.0, 0.0, "auto", 0.0, False),
    (6.00, 1.80, 77, 110, 0.0, 28.0, "auto", 0.0, False),   # F5
    # Bars 3-4: Soaring climb to C6->D6 climax bend!
    (8.50, 0.50, 77, 104, 0.0, 0.0, "auto", 0.0, False),
    (9.00, 0.50, 79, 106, 0.0, 0.0, "legato", 0.0, False),
    (9.50, 0.50, 81, 110, 0.0, 0.0, "auto", 0.0, False),
    (10.00, 2.20, 82, 116, 2.0, 30.0, "auto", 0.0, True),   # Bb5->C6 dual harmonized bend!!
    (13.00, 0.50, 81, 106, 0.0, 0.0, "auto", 0.0, False),
    (13.50, 0.50, 79, 104, 0.0, 0.0, "legato", 0.0, False),
    (14.00, 1.80, 76, 110, 0.0, 28.0, "auto", 0.0, False),  # E5 over A7!
    # Bars 5-8: Grand G3 unison/harmonized descent & heroic D5 resolve!
    (16.00, 0.50, 79, 106, 0.0, 0.0, "auto", 0.0, False),
    (16.50, 0.50, 81, 110, 0.0, 0.0, "legato", 0.0, False),
    (17.00, 0.50, 82, 112, 0.0, 0.0, "auto", 0.0, False),
    (17.50, 0.50, 85, 114, 0.0, 0.0, "auto", 0.0, False),
    (18.00, 2.40, 86, 118, 0.0, 32.0, "auto", 0.0, False),  # D6 soaring peak!
    (21.50, 0.50, 81, 106, 0.0, 0.0, "auto", 0.0, False),
    (22.00, 0.50, 79, 104, 0.0, 0.0, "legato", 0.0, False),
    (22.50, 0.50, 77, 104, 0.0, 0.0, "legato", 0.0, False),
    (23.00, 0.50, 76, 106, 0.0, 0.0, "auto", 0.0, False),
    (23.50, 0.50, 73, 110, 0.0, 0.0, "auto", 0.0, False),
    (24.00, 4.20, 74, 116, 0.0, 28.0, "auto", 0.0, False),  # Grand heroic Dm resolution!
]

D_HARMONIC_MINOR_SCALE = [62, 64, 65, 67, 69, 70, 73, 74, 76, 77, 79, 81, 82, 85, 86, 88, 89]


def harmonize_diatonic(events, step_offset: int = 2):
    """Creates authentic Thin Lizzy / Yngwie / G3 diatonic harmony (3rds=+2 steps, lower 3rds=-2 steps)."""
    out = []
    for e in events:
        p = e[2]
        idx = min(range(len(D_HARMONIC_MINOR_SCALE)), key=lambda i: abs(D_HARMONIC_MINOR_SCALE[i] - p))
        h_idx = int(np.clip(idx + step_offset, 0, len(D_HARMONIC_MINOR_SCALE) - 1))
        hp = D_HARMONIC_MINOR_SCALE[h_idx]
        # Keep bends proportional cleanly (only harmonize static or matching whole-step bend!)
        out.append((e[0], e[1], hp, max(82, e[3] - 4), e[4], e[5], e[6], e[7], False))
    return out


BASE_8BAR_CHORDS = [
    (50, [50, 53, 57]), (50, [50, 53, 57]), (55, [55, 58, 62]), (57, [57, 61, 64, 67]),
    (58, [58, 62, 65]), (55, [55, 58, 62]), (57, [57, 61, 64, 67]), (50, [50, 53, 57]),
]


def master_save(st: np.ndarray, path: str) -> np.ndarray:
    master = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=30.0),
        pb.Compressor(threshold_db=-10.0, ratio=1.8, attack_ms=24.0, release_ms=150.0),
        pb.Limiter(threshold_db=-1.0, release_ms=85.0),
    ])
    out = run_pb(master, st)
    pk = float(np.max(np.abs(out))) + 1e-8
    out = (out / pk * 0.94).astype(np.float32)
    wavfile.write(path, SR, (np.clip(out, -1.0, 1.0) * 32767.0).astype(np.int16))
    return out


def audit_wav(sig: np.ndarray, sr: int = SR) -> dict:
    m = sig.mean(axis=1) if sig.ndim == 2 else sig
    nfft = 2048
    win = np.hanning(nfft)
    psd = np.mean([np.abs(np.fft.rfft(m[i:i + nfft] * win)) ** 2 for i in range(0, len(m) - nfft, nfft // 2)], axis=0)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    tot = float(np.sum(psd)) + 1e-12
    fizz = float(np.sum(psd[freqs > 4000.0]) / tot * 100.0)
    warm = float(np.sum(psd[(freqs >= 250.0) & (freqs <= 2500.0)]) / tot * 100.0)
    crest = float(20.0 * np.log10((np.max(np.abs(m)) + 1e-8) / (np.sqrt(np.mean(m ** 2)) + 1e-8)))
    return dict(harsh_fizz_gt4khz_pct=round(fizz, 2), warm_vocal_mid_pct=round(warm, 1), crest_factor_db=round(crest, 1))


def main():
    t0 = time.time()
    print("\n================ TRACK AP: AUTHENTIC G3 DUET & TRIO STUDIO ENGINE ================", flush=True)
    gtr = AuthenticGuitarEngineV2()
    drums = AVLRedZeppelinDrums()
    bass = RealGrowlyBass()
    organ = MultiSampleKeyboards("rock_organ")
    piano = MultiSampleKeyboards("acoustic_grand_piano")

    results = {}

    # ------------------------------------------------------------------
    # TRACK 1: G3 DUET — MOORE/MOODY (LEFT) vs. YNGWIE (RIGHT) Q&A + HARMONIZED CLIMAX (24 bars @ 98 BPM)
    # ------------------------------------------------------------------
    print("  [1/3] Rendering G3 Duet: Moore/Moody (Left) vs. Yngwie (Right) Q&A...", flush=True)
    bpm1, nb1 = 98.0, 24
    ns1 = int((nb1 * 4.0 + 7.0) * (60.0 / bpm1) * SR)
    ch1 = BASE_8BAR_CHORDS * 3

    moore_1 = (
        _shift(PHRASE_MOORE_Q1, 0) +
        _shift(TRADE_MOORE_2B_A, 8) +
        _shift(TRADE_MOORE_1B, 12) +
        _shift(TRADE_MOORE_1B, 14) +
        _shift(FINALE_LEAD_MAIN, 16)
    )
    yngwie_1 = (
        _shift(PHRASE_YNGWIE_A1, 4) +
        _shift(TRADE_YNGWIE_2B_A, 10) +
        _shift(TRADE_YNGWIE_1B, 13) +
        _shift(TRADE_YNGWIE_1B, 15) +
        _shift(harmonize_diatonic(FINALE_LEAD_MAIN, +2), 16)  # Soaring upper diatonic 3rd harmony!
    )

    st_m1 = process_guitar_rig(gtr.render_solo_voice(moore_1, ns1, bpm1, "moore", seed=11), "moore")
    st_y1 = process_guitar_rig(gtr.render_solo_voice(yngwie_1, ns1, bpm1, "yngwie", seed=12), "yngwie")
    st_g1 = np.zeros((ns1, 2), dtype=np.float32)
    place_stereo(st_g1, st_m1, 0, gain=0.92, pan=-0.34)
    place_stereo(st_g1, st_y1, 0, gain=0.88, pan=+0.34)

    rhy1 = process_guitar_rig(gtr.render_poly_rhythm(make_rhythm_chords(ch1), ns1, bpm1, seed=13), "rhythm_crunch")
    st_r1 = np.zeros((ns1, 2), dtype=np.float32); place_stereo(st_r1, rhy1, 0, gain=0.26, pan=0.18)
    b1 = bass.render_bass(ch1, bpm1, ns1, mode="rock"); st_b1 = np.stack([b1, b1], axis=1)
    org1 = render_organ_pad(ch1, bpm1, ns1, organ)
    dr1 = drums.render_groove(nb1, bpm1, ns1, mode="g3_rock",
                              fill_bars=(3, 7, 11, 15, 23), crash_bars=(0, 4, 8, 12, 16, 20), seed=101)

    p1 = os.path.join(WAV_DIR, "01_g3_duet_moore_moody_vs_yngwie_qa_blues_shred.wav")
    sig1 = master_save(0.86 * st_g1 + st_r1 + 0.44 * st_b1 + 0.56 * dr1 + 0.22 * org1, p1)
    results["01_g3_duet_moore_vs_yngwie"] = (p1, sig1, audit_wav(sig1))

    # ------------------------------------------------------------------
    # TRACK 2: G3 TRIO — MOORE/MOODY (L) + YNGWIE (R) + SATRIANI/BLACKMORE (C) (28 bars @ 102 BPM)
    # ------------------------------------------------------------------
    print("  [2/3] Rendering G3 Trio: Moore/Moody (L) x Yngwie (R) x Satriani/Blackmore (C)...", flush=True)
    bpm2, nb2 = 102.0, 28
    ns2 = int((nb2 * 4.0 + 7.0) * (60.0 / bpm2) * SR)
    ch2 = (BASE_8BAR_CHORDS * 4)[:28]

    moore_2 = (
        _shift(PHRASE_MOORE_Q1, 0) +
        _shift(TRADE_MOORE_2B_A, 12) +
        _shift(TRADE_MOORE_1B, 18) +
        _shift(harmonize_diatonic(FINALE_LEAD_MAIN, -2), 20)  # Warm lower-3rd harmony!
    )
    yngwie_2 = (
        _shift(PHRASE_YNGWIE_A1, 4) +
        _shift(TRADE_YNGWIE_2B_A, 14) +
        _shift(TRADE_YNGWIE_1B, 19) +
        _shift(harmonize_diatonic(FINALE_LEAD_MAIN, +2), 20)  # Soaring upper-3rd harmony!
    )
    satriani_2 = (
        _shift(PHRASE_SATRIANI_C1, 8) +
        _shift(TRADE_SATRIANI_1B, 16) +
        _shift(TRADE_SATRIANI_1B, 17) +
        _shift(FINALE_LEAD_MAIN, 20)                          # Center melody in 3-part G3 climax!
    )

    st_m2 = process_guitar_rig(gtr.render_solo_voice(moore_2, ns2, bpm2, "moore", seed=21), "moore")
    st_y2 = process_guitar_rig(gtr.render_solo_voice(yngwie_2, ns2, bpm2, "yngwie", seed=22), "yngwie")
    st_s2 = process_guitar_rig(gtr.render_solo_voice(satriani_2, ns2, bpm2, "satriani", seed=23), "satriani")
    st_g2 = np.zeros((ns2, 2), dtype=np.float32)
    place_stereo(st_g2, st_m2, 0, gain=0.88, pan=-0.42)
    place_stereo(st_g2, st_y2, 0, gain=0.86, pan=+0.42)
    place_stereo(st_g2, st_s2, 0, gain=0.90, pan=0.00)

    rhy2 = process_guitar_rig(gtr.render_poly_rhythm(make_rhythm_chords(ch2), ns2, bpm2, seed=24), "rhythm_crunch")
    st_r2 = np.zeros((ns2, 2), dtype=np.float32); place_stereo(st_r2, rhy2, 0, gain=0.24, pan=-0.15)
    b2 = bass.render_bass(ch2, bpm2, ns2, mode="rock"); st_b2 = np.stack([b2, b2], axis=1)
    org2 = render_organ_pad(ch2, bpm2, ns2, organ)
    dr2 = drums.render_groove(nb2, bpm2, ns2, mode="g3_rock",
                              fill_bars=(3, 7, 11, 15, 19, 27), crash_bars=(0, 4, 8, 12, 16, 20, 24), seed=202)

    p2 = os.path.join(WAV_DIR, "02_g3_trio_moore_yngwie_satriani_qa_jam_full_band.wav")
    sig2 = master_save(0.84 * st_g2 + st_r2 + 0.44 * st_b2 + 0.56 * dr2 + 0.22 * org2, p2)
    results["02_g3_trio_3guitarists"] = (p2, sig2, audit_wav(sig2))

    # ------------------------------------------------------------------
    # TRACK 3: SLOW BLUES BALLAD DUET — MOORE/MOODY & YNGWIE + GRAND PIANO + BALLAD DRUMS (20 bars @ 84 BPM)
    # ------------------------------------------------------------------
    print("  [3/3] Rendering Slow Blues Ballad Duet: Moore/Moody & Yngwie + Concert Piano...", flush=True)
    bpm3, nb3 = 84.0, 20
    ns3 = int((nb3 * 4.0 + 7.0) * (60.0 / bpm3) * SR)
    ch3 = (BASE_8BAR_CHORDS * 3)[:20]

    moore_3 = (
        _shift(PHRASE_MOORE_Q1, 0) +
        _shift(TRADE_MOORE_2B_A, 8) +
        _shift(FINALE_LEAD_MAIN, 12)
    )
    yngwie_3 = (
        _shift(PHRASE_YNGWIE_A1, 4) +
        _shift(TRADE_YNGWIE_2B_A, 10) +
        _shift(harmonize_diatonic(FINALE_LEAD_MAIN, +2), 12)
    )

    st_m3 = process_guitar_rig(gtr.render_solo_voice(moore_3, ns3, bpm3, "moore", seed=31), "moore")
    st_y3 = process_guitar_rig(gtr.render_solo_voice(yngwie_3, ns3, bpm3, "yngwie", seed=32), "yngwie")
    st_g3 = np.zeros((ns3, 2), dtype=np.float32)
    place_stereo(st_g3, st_m3, 0, gain=0.90, pan=-0.30)
    place_stereo(st_g3, st_y3, 0, gain=0.84, pan=+0.30)

    pi3 = render_piano_ballad(ch3, bpm3, ns3, piano)
    b3 = bass.render_bass(ch3, bpm3, ns3, mode="slow_ballad"); st_b3 = np.stack([b3, b3], axis=1)
    dr3 = drums.render_groove(nb3, bpm3, ns3, mode="slow_ballad",
                              fill_bars=(7, 11, 19), crash_bars=(0, 8, 12, 16), seed=303)

    p3 = os.path.join(WAV_DIR, "03_g3_slow_blues_ballad_duet_moore_and_yngwie_piano.wav")
    sig3 = master_save(0.84 * st_g3 + 0.48 * pi3 + 0.42 * st_b3 + 0.46 * dr3, p3)
    results["03_g3_slow_blues_ballad_duet"] = (p3, sig3, audit_wav(sig3))

    print("\n--- TRACK AP STUDIO AUDIT ---")
    for k, (wp, _, au) in results.items():
        print(f"  {k:32s} | Fizz(>4kHz)={au['harsh_fizz_gt4khz_pct']:4.2f}% | WarmMid={au['warm_vocal_mid_pct']:4.1f}% | Crest={au['crest_factor_db']:4.1f}dB")

    with open(os.path.join(OUT_DIR, "track_ap_g3_audit.json"), "w") as f:
        json.dump({k: {"wav": wp, "audit": au} for k, (wp, _, au) in results.items()}, f, indent=2)
    print(f"\nDONE Track AP in {time.time() - t0:.1f}s -> {WAV_DIR}", flush=True)


if __name__ == "__main__":
    main()
