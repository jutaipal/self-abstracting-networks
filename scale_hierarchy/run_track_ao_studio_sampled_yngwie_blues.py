"""Track AO: Studio-Sampled & Real-Cabinet-IR Guitar Solo + Acoustic Drumkit Mixes.

Replaces synthetic drums and static SoundFont lead tones with 100% real studio recordings
and Spotify Pedalboard C++ studio DSP:
  1. Lead & Rhythm Guitar: Real 24-bit Stratocaster DI recordings (geoffs-guitar-di, CC BY 4.0)
     with per-string fretboard selection, 3 velocity layers (soft/med/hard), REAL hammer-on
     (_ho) & pull-off (_po) legato recordings, REAL palm-mute (_mute) recordings, and REAL
     left-hand fingering/fret noises (karoryfer.emilyguitar).
  2. Guitar Amp & Speaker Cabinet: 4x oversampled asymmetric 12AX7/Plexi tube overdrive ->
     REAL Shure SM57-miked Celestion Vintage 30 4x12 + Marshall 4x12 U87 Cabinet Impulse
     Response convolution (Kalthallen / Speaker-Cabinets-IRs) -> Pedalboard Delay & Reverb.
  3. Acoustic Drums: 100% REAL 24-bit studio Salamander Drumkit (multi-velocity + 4x round-robin
     kick, snare, ghost-note snare, cross-stick, closed/semi-open/open hi-hat with choke,
     ride cymbal, 11.5s natural crash, hi-tom & floor-tom fills).
  4. Bass, Concert Grand Piano & Hammond B3: Multi-sampled FluidR3_GM processed through
     Pedalboard studio compression, cabinet warmth, Leslie chorus, and mastering limiter.

Outputs 4 studio stereo WAVs (44.1 kHz, 16-bit PCM) + MIDI + 4-panel audit figure.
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
from scipy.signal import butter, sosfilt, resample_poly, fftconvolve
import pedalboard as pb

SR = 44100
STUDIO_DIR = "/home/agy/.gemini/antigravity-cli/scratch/studio_samples"
SF_DIR = "/home/agy/.gemini/antigravity-cli/scratch/soundfont_samples"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_ao_studio_sampled_results"
MIX_DIR = os.path.join(OUT_DIR, "wavs")
os.makedirs(MIX_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers: resampling, trimming, stereo placement, Pedalboard utilities
# ---------------------------------------------------------------------------
def load_audio(path: str, mono: bool = False, trim_onset: bool = False) -> np.ndarray:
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
            start = max(0, int(idx[0]) - int(0.0012 * SR))
            x = x[start:]
    return np.ascontiguousarray(x, dtype=np.float32)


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
        buf[start_idx:end, 0] += (gain * (1.0 - max(0.0, pan) * 0.6)) * sig[:n, 0]
        buf[start_idx:end, 1] += (gain * (1.0 - max(0.0, -pan) * 0.6)) * sig[:n, 1]


def run_pb(board: pb.Pedalboard, sig: np.ndarray) -> np.ndarray:
    """Run Spotify Pedalboard (expects [channels, samples] float32)."""
    if sig.ndim == 1:
        out = board(sig[None, :].astype(np.float32), SR)
        return out[0]
    out = board(sig.T.astype(np.float32), SR)
    return out.T


# ---------------------------------------------------------------------------
# 1. REAL STRATOCASTER DI GUITAR SAMPLER (geoffs-guitar-di + fret noises)
# ---------------------------------------------------------------------------
STRING_OPEN_MIDI = {"LowE": 40, "A": 45, "D": 50, "G": 55, "B": 59, "HighE": 64}
FRETS_AVAIL = [0, 1, 4, 7, 10, 13, 16, 19, 22]


class RealStratDIGuitar:
    """24-bit real Stratocaster DI sampler with fretboard string selection,
    velocity layers (soft/med/hard), real hammer-on/pull-off legato, real palm mutes,
    real fingering/fret noises, and smooth time-varying pitch-bend + finger vibrato."""

    def __init__(self):
        self.sdir = os.path.join(STUDIO_DIR, "geoffs_guitar_di", "geoffs-guitar-di", "Samples")
        self.cache = {}
        self.fret_noises = []
        self.muted_noises = []
        for p in sorted(glob.glob(os.path.join(STUDIO_DIR, "guitar_noises", "fingering*.wav"))):
            x = load_audio(p, mono=True, trim_onset=True)
            x /= (np.max(np.abs(x)) + 1e-8)
            self.fret_noises.append(x[:int(0.18 * SR)])
        for p in sorted(glob.glob(os.path.join(STUDIO_DIR, "guitar_noises", "muted*.wav"))):
            x = load_audio(p, mono=True, trim_onset=True)
            x /= (np.max(np.abs(x)) + 1e-8)
            self.muted_noises.append(x[:int(0.12 * SR)])

    def _choose_string_and_fret(self, midi_p: int, prefer_warm_blues: bool = True):
        """Choose the most realistic string & closest sampled fret (<=1.5 st shift!)."""
        cands = []
        for st, open_m in STRING_OPEN_MIDI.items():
            fret = midi_p - open_m
            if 0 <= fret <= 24:
                # Guitarists prefer warm mid-fretboard (frets 5..17) on G/B/D for soulful blues bends
                if prefer_warm_blues:
                    pref_pen = abs(fret - 11.5) * 0.18
                    if st in ("G", "B") and 62 <= midi_p <= 78:
                        pref_pen -= 1.2
                    if st == "HighE" and midi_p >= 76:
                        pref_pen -= 1.0
                else:
                    pref_pen = abs(fret - 6.0) * 0.2
                nearest_f = min(FRETS_AVAIL, key=lambda f: abs(f - fret))
                shift = fret - nearest_f
                cands.append((abs(shift) * 1.4 + pref_pen, st, nearest_f, open_m + nearest_f))
        if not cands:
            # Clamp to highest HighE fret 22
            return "HighE", 22, 86
        cands.sort(key=lambda t: t[0])
        _, st, nf, base_m = cands[0]
        return st, nf, base_m

    def _get_sample(self, st: str, fret: int, artic: str) -> np.ndarray:
        key = (st, fret, artic)
        if key not in self.cache:
            fn = f"{st}_f{fret:02d}_{artic}.flac"
            path = os.path.join(self.sdir, fn)
            if not os.path.exists(path):
                # Fallback e.g. f00 has no _ho
                path = os.path.join(self.sdir, f"{st}_f{fret:02d}_med.flac")
            x = load_audio(path, mono=True, trim_onset=True)
            # Normalize DI consistently per articulation (preserving natural dynamic feel)
            pk = float(np.max(np.abs(x))) + 1e-8
            target = {"soft": 0.48, "med": 0.72, "hard": 0.92, "ho": 0.66, "po": 0.64,
                      "mute_med": 0.65, "mute_hard": 0.88}.get(artic, 0.72)
            self.cache[key] = (x / pk * target).astype(np.float32)
        return self.cache[key]

    def render_note(self, midi_p: int, dur_s: float, vel: int = 96,
                    bend_st: float = 0.0, bend_delay_s: float = 0.04,
                    vib_cents: float = 18.0, vib_hz: float = 5.5, vib_delay_s: float = 0.24,
                    artic: str = "auto", prev_p: int = None,
                    prefer_warm_blues: bool = True, rng: np.random.Generator = None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng(0)
        st, nf, base_m = self._choose_string_and_fret(midi_p, prefer_warm_blues=prefer_warm_blues)
        if artic == "auto":
            if vel < 74:
                artic = "soft"
            elif vel < 103:
                artic = "med"
            else:
                artic = "hard"
        elif artic == "legato":
            if prev_p is not None and midi_p > prev_p:
                artic = "ho"
            elif prev_p is not None and midi_p < prev_p:
                artic = "po"
            else:
                artic = "soft"

        raw = self._get_sample(st, nf, artic)
        tail_s = 0.06 if "mute" in artic else 0.22
        n_out = max(64, int((dur_s + tail_s) * SR))
        t = np.arange(n_out, dtype=np.float64) / SR

        # Subtle natural micro-intonation drift (+-3.5 cents like real human fingers)
        human_cents = float(rng.uniform(-3.5, 3.5))
        semi = np.full(n_out, float(midi_p - base_m) + human_cents / 100.0, dtype=np.float64)

        # Expressive blues string bend (smooth S-curve with natural vocal phrasing)
        if abs(bend_st) > 1e-3:
            b_dur = min(max(0.11, dur_s * 0.30), 0.36)
            u = np.clip((t - bend_delay_s) / b_dur, 0.0, 1.0)
            s_curve = u * u * (3.0 - 2.0 * u)
            # Slight organic 4-cent tension overshoot at bend apex
            overshoot = 0.04 * np.sin(np.pi * u) * (1.0 if bend_st > 0 else -1.0)
            semi += (bend_st + overshoot) * s_curve

        # Delayed human finger vibrato (only blooms on sustained notes)
        if vib_cents > 0.5 and dur_s > 0.24:
            # Slight natural vibrato speed variation
            v_hz = vib_hz * float(rng.uniform(0.95, 1.05))
            v_env = np.clip((t - vib_delay_s) / 0.20, 0.0, 1.0)
            # Real guitar finger vibrato bends mostly UP in pitch (half-rectified + sine blend)
            vib_wave = 0.65 * np.sin(2.0 * np.pi * v_hz * t) + 0.35 * (0.5 - 0.5 * np.cos(2.0 * np.pi * v_hz * t))
            semi += (vib_cents / 100.0) * v_env * vib_wave

        ratio = np.power(2.0, semi / 12.0)
        pos = np.cumsum(ratio) - ratio[0]
        valid = pos < (len(raw) - 2)
        pos_c = np.clip(pos, 0.0, len(raw) - 2.001)
        idx = pos_c.astype(np.int64)
        frac = pos_c - idx
        out = ((1.0 - frac) * raw[idx] + frac * raw[idx + 1]) * valid.astype(np.float64)

        # Clean natural release envelope (real 6..12s DI sustain, zero loop clicks!)
        env = np.ones(n_out, dtype=np.float64)
        atk_n = min(int(0.0025 * SR), n_out)
        if atk_n > 1:
            env[:atk_n] = np.linspace(0.0, 1.0, atk_n)
        rel_start = min(n_out - 1, int(dur_s * SR))
        rel_n = n_out - rel_start
        if rel_n > 1:
            env[rel_start:] = np.exp(-np.linspace(0.0, 5.2, rel_n))
        vel_g = (vel / 127.0) ** 0.72
        return (out * env * vel_g).astype(np.float32)

    def render_track(self, events, n_samples: int, bpm: float,
                     prefer_warm_blues: bool = True, humanize_ms: float = 7.0,
                     add_fret_noise: bool = True, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)
        prev_p = None
        prev_end = -10.0

        for ev in events:
            # ev: (qb, dur_qb, pitch, vel, bend_st, bend_del, vib_c, artic)
            qb, dqb, p, vel, bnd, bdel, vib, artic = ev
            jit = float(rng.normal(0.0, humanize_ms / 1000.0)) if humanize_ms > 0 else 0.0
            t0 = max(0.0, qb * spb + jit)
            dur_s = max(0.05, dqb * spb)
            s_idx = int(t0 * SR)

            # Real left-hand fingering/fret slide noise right before big leaps or new phrases!
            if add_fret_noise and self.fret_noises:
                gap = qb * spb - prev_end
                if (prev_p is not None and abs(p - prev_p) >= 5 and artic != "legato") or (gap > 0.45):
                    fn = self.fret_noises[int(rng.integers(0, len(self.fret_noises)))]
                    place_mono(buf, fn, max(0, s_idx - int(0.055 * SR)), gain=0.055 * (vel / 110.0))

            note_wav = self.render_note(
                p, dur_s, vel=vel, bend_st=bnd, bend_delay_s=bdel,
                vib_cents=vib, artic=artic, prev_p=prev_p,
                prefer_warm_blues=prefer_warm_blues, rng=rng
            )
            place_mono(buf, note_wav, s_idx, gain=1.0)
            prev_p = p
            prev_end = qb * spb + dur_s
        return buf


# ---------------------------------------------------------------------------
# 2. REAL STUDIO GUITAR AMP + REAL 4x12 MARSHALL / SM57 V30 CABINET IR CONVOLUTION
# ---------------------------------------------------------------------------
def amp_and_real_cab_ir(di_mono: np.ndarray, style: str = "plexi_blues") -> np.ndarray:
    """4x oversampled asymmetric 12AX7 tube amp -> REAL Shure SM57 V30 4x12 + Marshall U87 IR
    convolution -> Spotify Pedalboard studio delay & plate reverb."""
    ir_sm57 = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "001a-SM57-V30-4x12.wav"), mono=True)
    ir_u87 = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_U87.wav"), mono=True)
    ir_sm57 /= (np.sqrt(np.sum(ir_sm57 ** 2)) + 1e-8)
    ir_u87 /= (np.sqrt(np.sum(ir_u87 ** 2)) + 1e-8)

    if style == "plexi_blues":
        # Warm vintage Gary Moore / Yngwie neck-pickup Plexi + TS-808 blues overdrive
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=88.0),
            pb.PeakFilter(cutoff_frequency_hz=820.0, gain_db=4.8, q=1.05),  # Classic TS-808 vocal mid hump!
            pb.LowpassFilter(cutoff_frequency_hz=5800.0),
        ])
        x = run_pb(pre, di_mono)
        # 4x oversampled dual-stage asymmetric 12AX7 tube saturation (zero digital aliasing!)
        x4 = resample_poly(x, 4, 1)
        g1 = np.tanh(3.4 * (x4 + 0.045)) - np.tanh(3.4 * 0.045)
        g2 = np.tanh(2.1 * (g1 - 0.030)) + np.tanh(2.1 * 0.030)
        amp_out = resample_poly(g2, 1, 4)[:len(x)].astype(np.float32)

        # Blend 55% SM57 V30 4x12 (bite & woody vocal mids) + 45% Marshall U87 (silky warm studio room!)
        c_sm = fftconvolve(amp_out, ir_sm57, mode="full")[:len(amp_out)]
        c_u8 = fftconvolve(amp_out, ir_u87, mode="full")[:len(amp_out)]
        cab = (0.55 * c_sm + 0.45 * c_u8).astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)

        # Post-cabinet studio polish: smooth speaker top-end, compression, stereo tape delay & lush plate reverb
        st = np.stack([cab, cab], axis=1)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=95.0),
            pb.LowpassFilter(cutoff_frequency_hz=4400.0),
            pb.PeakFilter(cutoff_frequency_hz=1250.0, gain_db=2.2, q=1.0),
            pb.Compressor(threshold_db=-16.0, ratio=2.8, attack_ms=14.0, release_ms=140.0),
            pb.Delay(delay_seconds=0.36, feedback=0.22, mix=0.14),
            pb.Reverb(room_size=0.58, damping=0.68, wet_level=0.21, dry_level=0.84, width=0.85),
        ])
        out = run_pb(post, st)
        return out * (0.85 / (np.max(np.abs(out)) + 1e-8))

    elif style == "clean_rhythm":
        # Warm edge-of-breakup Fender/Marshall clean rhythm guitar
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=110.0),
            pb.PeakFilter(cutoff_frequency_hz=450.0, gain_db=-2.0, q=1.0),
        ])
        x = run_pb(pre, di_mono)
        x4 = resample_poly(x, 4, 1)
        amp_out = resample_poly(np.tanh(1.65 * x4), 1, 4)[:len(x)].astype(np.float32)
        cab = fftconvolve(amp_out, ir_u87, mode="full")[:len(amp_out)].astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        post = pb.Pedalboard([
            pb.LowpassFilter(cutoff_frequency_hz=3800.0),
            pb.Compressor(threshold_db=-18.0, ratio=2.5, attack_ms=10.0, release_ms=100.0),
            pb.Reverb(room_size=0.35, damping=0.7, wet_level=0.14, dry_level=0.90),
        ])
        return run_pb(post, cab)

    else:  # "metal_high_gain" — Tight, singing neoclassical metal (NO fizz, real SM57 V30 4x12!)
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=115.0),
            pb.PeakFilter(cutoff_frequency_hz=900.0, gain_db=5.5, q=1.15),
            pb.LowpassFilter(cutoff_frequency_hz=5400.0),
        ])
        x = run_pb(pre, di_mono)
        x4 = resample_poly(x, 4, 1)
        g1 = np.tanh(5.8 * (x4 + 0.055)) - np.tanh(5.8 * 0.055)
        g2 = np.tanh(3.2 * (g1 - 0.035)) + np.tanh(3.2 * 0.035)
        amp_out = resample_poly(g2, 1, 4)[:len(x)].astype(np.float32)

        c_sm = fftconvolve(amp_out, ir_sm57, mode="full")[:len(amp_out)]
        c_u8 = fftconvolve(amp_out, ir_u87, mode="full")[:len(amp_out)]
        cab = (0.72 * c_sm + 0.28 * c_u8).astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        st = np.stack([cab, cab], axis=1)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=95.0),
            pb.LowpassFilter(cutoff_frequency_hz=4500.0),
            pb.Compressor(threshold_db=-14.0, ratio=3.2, attack_ms=10.0, release_ms=110.0),
            pb.Reverb(room_size=0.42, damping=0.72, wet_level=0.14, dry_level=0.88),
        ])
        out = run_pb(post, st)
        return out * (0.85 / (np.max(np.abs(out)) + 1e-8))


# ---------------------------------------------------------------------------
# 3. 100% REAL 24-BIT SALAMANDER ACOUSTIC DRUMKIT (Round-Robin + Velocity + Choke)
# ---------------------------------------------------------------------------
class RealSalamanderDrumkit:
    def __init__(self):
        ddir = os.path.join(STUDIO_DIR, "salamander_drums")
        self.banks = {}
        prefixes = [
            "kick_OH_P_", "kick_OH_F_", "kick_OH_FF_",
            "snare_OH_MP_", "snare_OH_F_", "snare_OH_FF_", "snareStick_OH_F_",
            "hihatClosed_OH_P_", "hihatClosed_OH_F_", "hihatSemiOpen2_OH_F_", "hihatOpen_OH_F_",
            "crash1_OH_FF_", "ride1_OH_MP_", "ride1_OH_FF_", "hiTom_OH_F_", "loTom_OH_FF_"
        ]
        for pref in prefixes:
            files = sorted(glob.glob(os.path.join(ddir, f"{pref}*.flac")))
            self.banks[pref.rstrip("_")] = [load_audio(f, mono=False, trim_onset=True) for f in files]
        self.rr = {}

    def _hit(self, bank_name: str) -> np.ndarray:
        arr = self.banks[bank_name]
        idx = self.rr.get(bank_name, 0) % len(arr)
        self.rr[bank_name] = idx + 1
        return arr[idx]

    def render_blues_rock_drums(self, n_bars: int, bpm: float, n_samples: int,
                                mode: str = "blues_rock", seed: int = 101) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros((n_samples, 2), dtype=np.float32)
        hat_buf = np.zeros((n_samples, 2), dtype=np.float32)  # separate hat track so closed hat chokes open hat!
        open_hat_end = -1

        for bar in range(n_bars):
            for step in range(8):  # 8th-note pocket with subtle blues-rock swing!
                swing = 0.015 * spb if (step % 2 == 1) else 0.0
                jit = float(rng.normal(0.0, 0.0055))
                t = max(0.0, (bar * 4.0 + step * 0.5) * spb + swing + jit)
                idx = int(t * SR)
                if idx >= n_samples:
                    continue

                if mode == "ballad":
                    # Gentle Gary Moore slow blues-ballad groove (cross-stick bars 0-7, warm snare bars 8-15)
                    if step == 0:
                        place_stereo(buf, self._hit("kick_OH_P" if bar < 8 else "kick_OH_F"), idx,
                                     gain=0.68 if bar < 8 else 0.80)
                    elif step == 5 and bar % 2 == 1:
                        place_stereo(buf, self._hit("kick_OH_P"), idx, gain=0.52)

                    if step in (2, 6):
                        if bar < 8:
                            place_stereo(buf, self._hit("snareStick_OH_F"), idx, gain=0.58)
                        else:
                            place_stereo(buf, self._hit("snare_OH_F"), idx, gain=0.65)
                    elif step == 7 and bar in (3, 7, 11):
                        # Soft real ghost-note snare!
                        place_stereo(buf, self._hit("snare_OH_MP"), idx, gain=0.32)

                    # Silky acoustic ride cymbal on 8ths
                    ride_bank = "ride1_OH_MP" if step % 2 == 1 else "ride1_OH_FF"
                    place_stereo(buf, self._hit(ride_bank), idx,
                                 gain=0.22 if step % 2 == 1 else 0.30, pan=0.20)

                    # Real 11.5s crash shimmer at structural entrances
                    if step == 0 and bar in (0, 8, 12):
                        place_stereo(buf, self._hit("crash1_OH_FF"), idx, gain=0.38, pan=-0.22)

                    # Real acoustic tom fill into bar 8 & bar 12
                    if bar in (7, 11) and step == 6:
                        place_stereo(buf, self._hit("hiTom_OH_F"), idx, gain=0.55, pan=-0.18)
                    if bar in (7, 11) and step == 7:
                        place_stereo(buf, self._hit("loTom_OH_FF"), idx, gain=0.62, pan=0.25)

                else:  # "blues_rock"
                    # Punchy vintage Deep Purple / Gary Moore rock pocket
                    if step == 0:
                        place_stereo(buf, self._hit("kick_OH_FF"), idx, gain=0.88)
                    elif step == 5:
                        place_stereo(buf, self._hit("kick_OH_F"), idx, gain=0.72)
                    elif step == 3 and bar % 2 == 1:
                        place_stereo(buf, self._hit("kick_OH_P"), idx, gain=0.55)

                    if step in (2, 6):
                        place_stereo(buf, self._hit("snare_OH_FF" if bar >= 8 else "snare_OH_F"), idx, gain=0.80)
                    elif step in (3, 7) and bar % 2 == 0:
                        # Subtle real ghost-note snare!
                        place_stereo(buf, self._hit("snare_OH_MP"), idx, gain=0.28)

                    # Real hi-hat with authentic open -> closed choke!
                    if bar in (7, 11, 15) and step >= 5:
                        # Real tom fill instead of hat
                        if step == 5:
                            place_stereo(buf, self._hit("snare_OH_F"), idx, gain=0.68)
                        elif step == 6:
                            place_stereo(buf, self._hit("hiTom_OH_F"), idx, gain=0.70, pan=-0.20)
                        elif step == 7:
                            place_stereo(buf, self._hit("loTom_OH_FF"), idx, gain=0.78, pan=0.25)
                    else:
                        if step == 7 and bar % 2 == 1:
                            h = self._hit("hihatSemiOpen2_OH_F")
                            place_stereo(hat_buf, h, idx, gain=0.40, pan=-0.22)
                            open_hat_end = min(n_samples, idx + len(h))
                        else:
                            # Choke any ringing semi-open hat cleanly with 15 ms fade!
                            if open_hat_end > idx:
                                choke_n = min(int(0.015 * SR), open_hat_end - idx)
                                hat_buf[idx:idx + choke_n] *= np.linspace(1.0, 0.0, choke_n)[:, None]
                                hat_buf[idx + choke_n:open_hat_end] = 0.0
                                open_hat_end = -1
                            hb = "hihatClosed_OH_F" if step % 2 == 0 else "hihatClosed_OH_P"
                            place_stereo(hat_buf, self._hit(hb), idx,
                                         gain=0.38 if step % 2 == 0 else 0.25, pan=-0.22)

                    if step == 0 and bar in (0, 4, 8, 12):
                        place_stereo(buf, self._hit("crash1_OH_FF"), idx, gain=0.48, pan=0.22)

        # Final cymbal & kick hit on downbeat of bar n_bars
        end_idx = int(n_bars * 4.0 * spb * SR)
        if end_idx < n_samples:
            place_stereo(buf, self._hit("kick_OH_FF"), end_idx, gain=0.82 if mode == "blues_rock" else 0.65)
            place_stereo(buf, self._hit("crash1_OH_FF"), end_idx, gain=0.48 if mode == "blues_rock" else 0.36)

        drums = buf + hat_buf
        # Warm studio drum bus glue (Pedalboard Compressor + gentle warmth)
        bus = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=36.0),
            pb.LowShelfFilter(cutoff_frequency_hz=100.0, gain_db=2.2),
            pb.HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=-2.0),  # silky overheads, zero harshness!
            pb.Compressor(threshold_db=-14.0, ratio=2.6, attack_ms=18.0, release_ms=120.0),
        ])
        return run_pb(bus, drums)

    def render_metal_drums(self, n_bars: int, bpm: float, n_samples: int, seed: int = 202) -> np.ndarray:
        """Real acoustic power-metal drums (double-kick + cracking real snare + real crashes/toms)."""
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros((n_samples, 2), dtype=np.float32)

        for bar in range(n_bars):
            for step in range(8):
                jit = float(rng.normal(0.0, 0.0035))
                t = max(0.0, (bar * 4.0 + step * 0.5) * spb + jit)
                idx = int(t * SR)
                if idx >= n_samples:
                    continue

                # Driving acoustic double-kick during chorus & solo (bars 4-19)
                if bar < 4:
                    if step in (0, 4, 6):
                        place_stereo(buf, self._hit("kick_OH_FF"), idx, gain=0.88)
                else:
                    # Punchy 8th + galloping 16th double kick
                    if step in (0, 1, 3, 4, 5):
                        place_stereo(buf, self._hit("kick_OH_FF" if step % 2 == 0 else "kick_OH_F"), idx, gain=0.84)
                    if bar >= 12 and step in (2, 6):
                        idx16 = idx + int(0.25 * spb * SR)
                        if idx16 < n_samples:
                            place_stereo(buf, self._hit("kick_OH_F"), idx16, gain=0.68)

                if step in (2, 6):
                    place_stereo(buf, self._hit("snare_OH_FF"), idx, gain=0.86)

                # Real acoustic ride/hat/crash
                if bar in (3, 11, 19) and step >= 5:
                    if step == 5:
                        place_stereo(buf, self._hit("snare_OH_FF"), idx, gain=0.82)
                    elif step == 6:
                        place_stereo(buf, self._hit("hiTom_OH_F"), idx, gain=0.78, pan=-0.2)
                    elif step == 7:
                        place_stereo(buf, self._hit("loTom_OH_FF"), idx, gain=0.85, pan=0.25)
                else:
                    if bar >= 12:
                        place_stereo(buf, self._hit("ride1_OH_FF" if step % 2 == 0 else "ride1_OH_MP"), idx,
                                     gain=0.34 if step % 2 == 0 else 0.24, pan=0.22)
                    else:
                        place_stereo(buf, self._hit("hihatSemiOpen2_OH_F" if step % 2 == 0 else "hihatClosed_OH_F"),
                                     idx, gain=0.36 if step % 2 == 0 else 0.25, pan=-0.22)
                if step == 0 and bar in (0, 4, 8, 12, 16):
                    place_stereo(buf, self._hit("crash1_OH_FF"), idx, gain=0.52, pan=-0.25)

        end_idx = int(n_bars * 4.0 * spb * SR)
        if end_idx < n_samples:
            place_stereo(buf, self._hit("kick_OH_FF"), end_idx, gain=0.92)
            place_stereo(buf, self._hit("crash1_OH_FF"), end_idx, gain=0.55)

        bus = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=40.0),
            pb.LowShelfFilter(cutoff_frequency_hz=95.0, gain_db=2.8),
            pb.HighShelfFilter(cutoff_frequency_hz=6200.0, gain_db=-2.2),
            pb.Compressor(threshold_db=-12.0, ratio=3.2, attack_ms=12.0, release_ms=95.0),
        ])
        return run_pb(bus, buf)


# ---------------------------------------------------------------------------
# 4. MULTI-SAMPLED BASS, CONCERT GRAND PIANO & HAMMOND B3 ORGAN (FluidR3_GM + Pedalboard)
# ---------------------------------------------------------------------------
NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


class MultiSampleInstrument:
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

    def render_note(self, midi_p: int, dur_s: float, vel: int = 88) -> np.ndarray:
        best = min(self.avail, key=lambda k: abs(k - midi_p))
        raw = self.samples[best]
        ratio = 2.0 ** ((midi_p - best) / 12.0)
        n_out = max(64, int((dur_s + 0.35) * SR))
        pos = np.arange(n_out, dtype=np.float64) * ratio
        valid = pos < (len(raw) - 2)
        pos_c = np.clip(pos, 0.0, len(raw) - 2.001)
        idx = pos_c.astype(np.int64)
        frac = pos_c - idx
        out = ((1.0 - frac) * raw[idx] + frac * raw[idx + 1]) * valid
        env = np.ones(n_out, dtype=np.float64)
        rel_s = min(n_out - 1, int(dur_s * SR))
        if n_out - rel_s > 1:
            env[rel_s:] = np.exp(-np.linspace(0.0, 5.5, n_out - rel_s))
        return (out * env * ((vel / 127.0) ** 0.78)).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. COMPOSITIONS: (A) 16-BAR BLUESY YNGWIE SOLO + BAND  (B) 20-BAR METAL REIMAGINED
# ---------------------------------------------------------------------------
BLUES_CHORDS = [
    (50, [50, 53, 57]), (50, [50, 53, 57]), (55, [55, 58, 62]), (55, [55, 58, 62]),
    (58, [58, 62, 65]), (55, [55, 58, 62]), (57, [57, 61, 64, 67]), (57, [57, 61, 64, 67]),
    (50, [50, 53, 57]), (48, [48, 52, 55]), (58, [58, 62, 65]), (57, [57, 61, 64, 67]),
    (55, [55, 58, 62]), (50, [50, 53, 57]), (57, [57, 61, 64, 67]), (50, [50, 53, 57]),
]


def compose_bluesy_yngwie_solo():
    """16-bar Bluesy Yngwie Solo (D Minor Blues x D Harmonic Minor, 104 BPM) with real
    articulations ('auto' picked vs 'legato' real _ho/_po hammer-ons/pull-offs!)."""
    # tuple: (qb, dur_qb, pitch, vel, bend_st, bend_del, vib_cents, artic)
    ev = [
        # --- PHRASE 1 (Bars 1-4): Soulful Gary Moore Blues Cry + Real Breathing Rests ---
        (0.50, 0.45, 74, 86, 0.0, 0.0, 0.0, "auto"),     # D5 pickup
        (1.00, 0.50, 77, 94, 0.0, 0.0, 10.0, "legato"),  # F5 hammer-on!
        (1.50, 2.15, 79, 106, 2.0, 0.06, 26.0, "auto"),  # G5 -> A5 singing whole-step bend!
        # Rest 3.65..5.50 (real breath!)
        (5.50, 0.35, 81, 90, 0.0, 0.0, 0.0, "auto"),     # A5
        (5.85, 0.35, 80, 88, 0.0, 0.0, 0.0, "legato"),   # Ab5 blue-note pull-off!
        (6.20, 0.35, 79, 86, 0.0, 0.0, 0.0, "legato"),   # G5 pull-off!
        (6.55, 0.45, 77, 92, 0.0, 0.0, 0.0, "auto"),     # F5
        (7.00, 1.45, 74, 96, 0.0, 0.0, 24.0, "auto"),    # D5 warm singing vibrato!
        # Rest 8.45..9.50
        (9.50, 0.50, 72, 84, 0.0, 0.0, 0.0, "auto"),     # C5
        (10.00, 1.25, 76, 98, 1.0, 0.05, 22.0, "auto"),  # E5 -> F5 soulful half bend!
        (11.50, 0.45, 74, 86, 0.0, 0.0, 0.0, "auto"),
        (12.00, 1.60, 73, 96, 0.0, 0.0, 26.0, "auto"),   # C#5 harmonic minor cry over A7!
        # Rest 13.60..16.00 (space for piano/bass/drums to shine!)

        # --- PHRASE 2 (Bars 5-8): First Yngwie Harmonic-Minor Flurry -> Blues Bend ---
        (16.00, 0.25, 74, 92, 0.0, 0.0, 0.0, "auto"),
        (16.25, 0.25, 76, 88, 0.0, 0.0, 0.0, "legato"),
        (16.50, 0.25, 77, 90, 0.0, 0.0, 0.0, "legato"),
        (16.75, 0.25, 79, 94, 0.0, 0.0, 0.0, "auto"),
        (17.00, 0.25, 81, 96, 0.0, 0.0, 0.0, "legato"),
        (17.25, 0.25, 82, 98, 0.0, 0.0, 0.0, "legato"),
        (17.50, 0.25, 85, 102, 0.0, 0.0, 0.0, "auto"),   # C#6!
        (17.75, 1.85, 86, 110, 0.0, 0.0, 30.0, "auto"),  # D6 soaring high note!
        # Rest 19.60..21.00
        (21.00, 0.35, 84, 92, 0.0, 0.0, 0.0, "auto"),
        (21.35, 0.35, 81, 90, 0.0, 0.0, 0.0, "legato"),
        (21.70, 0.30, 80, 92, 0.0, 0.0, 0.0, "legato"),  # Ab5 blues bite!
        (22.00, 1.75, 79, 106, 2.0, 0.06, 28.0, "auto"), # G5 -> A5 expressive cry!
        # Yngwie diminished-7th turnaround over A7 (Bars 7-8)
        (25.00, 0.25, 81, 94, 0.0, 0.0, 0.0, "auto"),
        (25.25, 0.25, 79, 90, 0.0, 0.0, 0.0, "legato"),
        (25.50, 0.25, 77, 92, 0.0, 0.0, 0.0, "legato"),
        (25.75, 0.25, 76, 94, 0.0, 0.0, 0.0, "auto"),
        (26.00, 0.25, 77, 96, 0.0, 0.0, 0.0, "legato"),
        (26.25, 0.25, 76, 92, 0.0, 0.0, 0.0, "legato"),
        (26.50, 0.25, 74, 94, 0.0, 0.0, 0.0, "auto"),
        (26.75, 0.25, 73, 98, 0.0, 0.0, 0.0, "legato"),
        (27.00, 0.35, 70, 92, 0.0, 0.0, 0.0, "auto"),
        (27.35, 0.35, 73, 96, 0.0, 0.0, 0.0, "legato"),
        (27.70, 0.30, 76, 100, 0.0, 0.0, 0.0, "auto"),
        (28.00, 1.90, 77, 104, 2.0, 0.06, 26.0, "auto"), # F5 -> G5 suspended blues cry!
        # Rest 29.90..32.00

        # --- PHRASE 3 (Bars 9-12): Deep Emotional Blues Call-and-Response ---
        (32.50, 0.45, 79, 92, 0.0, 0.0, 0.0, "auto"),
        (33.00, 0.45, 81, 98, 0.0, 0.0, 0.0, "legato"),
        (33.50, 0.50, 80, 96, 0.0, 0.0, 0.0, "legato"),  # Ab5
        (34.00, 0.50, 79, 94, 0.0, 0.0, 0.0, "legato"),
        (34.50, 2.10, 82, 112, 2.0, 0.07, 30.0, "auto"), # Bb5 -> C6 HUGE crying blues bend!
        # Rest 36.60..38.00
        (38.00, 0.35, 81, 94, 0.0, 0.0, 0.0, "auto"),
        (38.35, 0.35, 79, 92, 0.0, 0.0, 0.0, "legato"),
        (38.70, 0.30, 77, 94, 0.0, 0.0, 0.0, "auto"),
        (39.00, 1.60, 79, 100, 0.0, 0.0, 26.0, "auto"),  # G5 warm vibrato
        # Rest 40.60..42.00
        (42.00, 0.50, 77, 92, 0.0, 0.0, 0.0, "auto"),
        (42.50, 0.50, 79, 98, 0.0, 0.0, 0.0, "legato"),
        (43.00, 1.65, 81, 106, 0.0, 0.0, 28.0, "auto"),  # A5 singing hold
        # Rest 44.65..47.25

        # --- PHRASE 4 (Bars 13-16): Yngwie Sweep Climax -> High C6->D6 Screaming Bend -> Resolution ---
        (47.25, 0.25, 74, 94, 0.0, 0.0, 0.0, "auto"),
        (47.50, 0.25, 77, 96, 0.0, 0.0, 0.0, "legato"),
        (47.75, 0.25, 81, 98, 0.0, 0.0, 0.0, "auto"),
        (48.00, 0.25, 86, 104, 0.0, 0.0, 0.0, "auto"),   # D6 sweep apex!
        (48.25, 0.25, 85, 100, 0.0, 0.0, 0.0, "legato"),
        (48.50, 0.25, 81, 96, 0.0, 0.0, 0.0, "legato"),
        (48.75, 0.25, 79, 94, 0.0, 0.0, 0.0, "auto"),
        (49.00, 0.25, 77, 96, 0.0, 0.0, 0.0, "legato"),
        (49.25, 0.25, 76, 94, 0.0, 0.0, 0.0, "legato"),
        (49.50, 0.25, 74, 98, 0.0, 0.0, 0.0, "auto"),
        (49.75, 0.25, 73, 102, 0.0, 0.0, 0.0, "legato"),
        (50.00, 1.30, 74, 104, 0.0, 0.0, 26.0, "auto"),  # D5 resolve!
        # Rest 51.30..52.50
        # Yngwie ascending harmonic-minor pedal climb -> Climax Bend!
        (52.50, 0.25, 76, 96, 0.0, 0.0, 0.0, "auto"),
        (52.75, 0.25, 77, 98, 0.0, 0.0, 0.0, "legato"),
        (53.00, 0.25, 79, 100, 0.0, 0.0, 0.0, "auto"),
        (53.25, 0.25, 81, 102, 0.0, 0.0, 0.0, "legato"),
        (53.50, 0.25, 82, 104, 0.0, 0.0, 0.0, "auto"),
        (53.75, 0.25, 81, 100, 0.0, 0.0, 0.0, "legato"),
        (54.00, 0.25, 82, 104, 0.0, 0.0, 0.0, "legato"),
        (54.25, 0.25, 85, 108, 0.0, 0.0, 0.0, "auto"),
        (54.50, 3.10, 84, 118, 2.0, 0.06, 32.0, "auto"), # C6 -> D6 CLIMAX Yngwie/Gary Moore bend!!
        # Rest 57.60..59.00
        (59.00, 0.35, 81, 92, 0.0, 0.0, 0.0, "auto"),
        (59.35, 0.35, 80, 90, 0.0, 0.0, 0.0, "legato"),  # Ab5 final blues kiss
        (59.70, 0.30, 79, 88, 0.0, 0.0, 0.0, "legato"),
        (60.00, 0.45, 77, 90, 0.0, 0.0, 0.0, "auto"),
        (60.45, 0.45, 76, 88, 0.0, 0.0, 0.0, "legato"),
        (60.90, 0.40, 73, 92, 0.0, 0.0, 0.0, "auto"),    # C#5 leading tone
        (61.35, 3.40, 74, 104, 0.0, 0.0, 26.0, "auto"),  # Final warm singing D5 fade!
    ]
    return ev


def compose_blues_rhythm_guitar():
    """Real recorded Stratocaster clean/crunch rhythm chords + real palm-mutes (_mute_med)."""
    ev = []
    for bar, (root, notes) in enumerate(BLUES_CHORDS):
        b0 = bar * 4.0
        # Gentle blues-rock strum on beat 1, subtle palm-muted accent on beat 2.5 & 4
        for j, p in enumerate(notes):
            ev.append((b0 + j * 0.03, 1.35, p, 72, 0.0, 0.0, 0.0, "soft"))
        ev.append((b0 + 2.50, 0.45, root, 76, 0.0, 0.0, 0.0, "mute_med"))
        ev.append((b0 + 3.50, 0.45, root + 7, 74, 0.0, 0.0, 0.0, "mute_med"))
    # Final ringing Dm chord on bar 16
    for j, p in enumerate([50, 57, 62, 65]):
        ev.append((64.0 + j * 0.04, 3.2, p, 76, 0.0, 0.0, 0.0, "soft"))
    return ev


def render_bass_track(chords, bpm: float, n_samples: int, bass_inst: MultiSampleInstrument, style: str = "blues") -> np.ndarray:
    spb = 60.0 / bpm
    buf = np.zeros(n_samples, dtype=np.float32)
    for bar, (root, _) in enumerate(chords):
        r = root - 12  # deep bass register (D2 = 38)
        b0 = bar * 4.0
        if style == "blues":
            pats = [(0.0, 1.45, r, 96), (1.5, 0.95, r + 7, 82), (2.5, 0.95, r, 90), (3.5, 0.50, r + 5, 84)]
        else:  # tight metal 8ths
            pats = [(s * 0.5, 0.46, r if s != 7 else r + 7, 102 if s % 2 == 0 else 88) for s in range(8)]
        for off, dqb, p, v in pats:
            place_mono(buf, bass_inst.render_note(p, dqb * spb, v), int((b0 + off) * spb * SR), gain=1.0)
    # Final root sustain
    place_mono(buf, bass_inst.render_note(chords[0][0] - 12, 3.2 * spb, 94), int(len(chords) * 4.0 * spb * SR), gain=1.0)

    # Warm bass studio chain: gentle U87 body + tight low-end compressor
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=42.0),
        pb.LowShelfFilter(cutoff_frequency_hz=95.0, gain_db=3.5),
        pb.LowpassFilter(cutoff_frequency_hz=1700.0),
        pb.Compressor(threshold_db=-14.0, ratio=3.5, attack_ms=10.0, release_ms=90.0),
    ])
    out = run_pb(board, buf)
    return out * (0.80 / (np.max(np.abs(out)) + 1e-8))


def render_organ_pad(chords, bpm: float, n_samples: int, organ_inst: MultiSampleInstrument) -> np.ndarray:
    spb = 60.0 / bpm
    buf = np.zeros(n_samples, dtype=np.float32)
    for bar, (_, notes) in enumerate(chords):
        b0 = bar * 4.0
        for p in notes:
            place_mono(buf, organ_inst.render_note(p + 12, 3.85 * spb, 62), int(b0 * spb * SR), gain=0.35)
    for p in [62, 65, 69]:
        place_mono(buf, organ_inst.render_note(p, 3.2 * spb, 60), int(len(chords) * 4.0 * spb * SR), gain=0.35)
    st = np.stack([buf, buf], axis=1)
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=180.0),
        pb.LowpassFilter(cutoff_frequency_hz=2600.0),
        pb.Chorus(rate_hz=1.4, depth=0.35, mix=0.45),  # Subtle Leslie rotary organ shimmer!
        pb.Reverb(room_size=0.50, damping=0.72, wet_level=0.28, dry_level=0.80),
    ])
    out = run_pb(board, st)
    return out * (0.65 / (np.max(np.abs(out)) + 1e-8))


def render_piano_ballad(chords, bpm: float, n_samples: int, piano_inst: MultiSampleInstrument) -> np.ndarray:
    spb = 60.0 / bpm
    buf = np.zeros((n_samples, 2), dtype=np.float32)
    for bar, (root, notes) in enumerate(chords):
        b0 = bar * 4.0
        # Left hand warm octave + 5th
        place_stereo(buf, piano_inst.render_note(root - 12, 3.8 * spb, 74), int(b0 * spb * SR), gain=0.55, pan=-0.28)
        place_stereo(buf, piano_inst.render_note(root, 3.5 * spb, 68), int((b0 + 0.5) * spb * SR), gain=0.48, pan=-0.18)
        # Right hand flowing Gary Moore ballad arpeggio
        arp = [notes[0] + 12, notes[1] + 12, notes[2] + 12, notes[1] + 12,
               notes[2] + 12, notes[0] + 12, notes[1] + 12, notes[2] + 12]
        for s, p in enumerate(arp):
            vel = 74 if s in (0, 4) else 58
            place_stereo(buf, piano_inst.render_note(p, 0.95 * spb, vel),
                         int((b0 + s * 0.5) * spb * SR), gain=0.46, pan=0.18 + 0.08 * (s % 3 - 1))
    for j, p in enumerate([38, 50, 57, 62, 65, 69]):
        place_stereo(buf, piano_inst.render_note(p, 3.5 * spb, 74),
                     int((len(chords) * 4.0 + j * 0.05) * spb * SR), gain=0.50, pan=-0.2 + j * 0.08)

    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=75.0),
        pb.LowpassFilter(cutoff_frequency_hz=6200.0),
        pb.Reverb(room_size=0.62, damping=0.65, wet_level=0.25, dry_level=0.82),
    ])
    out = run_pb(board, buf)
    return out * (0.80 / (np.max(np.abs(out)) + 1e-8))


def compose_neoclassical_metal_reimagined():
    """20-bar Neoclassical Arcade Metal (138 BPM, D Harmonic Minor):
    Real DI Palm-Muted Rhythm Chugs + Real Strat Neoclassical Shred Solo with breathing rests!"""
    chords = [
        (50, [50, 57, 62]), (50, [50, 57, 62]), (58, [58, 65, 70]), (57, [57, 64, 69]),
        (50, [50, 57, 62]), (55, [55, 62, 67]), (58, [58, 65, 70]), (57, [57, 64, 69]),
        (50, [50, 57, 62]), (48, [48, 55, 60]), (58, [58, 65, 70]), (57, [57, 64, 69]),
        (50, [50, 57, 62]), (55, [55, 62, 67]), (58, [58, 65, 70]), (57, [57, 64, 69]),
        (50, [50, 57, 62]), (58, [58, 65, 70]), (57, [57, 64, 69]), (50, [50, 57, 62]),
    ]
    # Rhythm guitar: authentic real palm-muted chugs (_mute_hard) + open power-chord accents (_hard)
    rhythm = []
    for bar, (r, notes) in enumerate(chords):
        b0 = bar * 4.0
        for s in range(8):
            if s in (0, 4):
                for p in notes[:2]:
                    rhythm.append((b0 + s * 0.5, 0.45, p - 12 if p >= 57 else p, 110, 0.0, 0.0, 0.0, "hard"))
            else:
                rhythm.append((b0 + s * 0.5, 0.38, r - 12 if r >= 55 else r, 102, 0.0, 0.0, 0.0, "mute_hard"))
    for p in [38, 45, 50]:
        rhythm.append((80.0, 3.0, p, 114, 0.0, 0.0, 0.0, "hard"))

    # Lead guitar: Bars 0-3 Mozart/DigDug main hook -> Bars 4-11 Shred + Breathing -> Bars 12-19 Climax Solo
    lead = [
        # Main Neoclassical Motif (Bars 0-3)
        (0.0, 0.5, 74, 104, 0.0, 0.0, 0.0, "auto"), (0.5, 0.5, 77, 100, 0.0, 0.0, 0.0, "legato"),
        (1.0, 0.5, 81, 108, 0.0, 0.0, 0.0, "auto"), (1.5, 0.5, 82, 104, 0.0, 0.0, 0.0, "legato"),
        (2.0, 1.5, 81, 110, 0.0, 0.0, 26.0, "auto"),
        (4.0, 0.5, 79, 102, 0.0, 0.0, 0.0, "auto"), (4.5, 0.5, 77, 100, 0.0, 0.0, 0.0, "legato"),
        (5.0, 0.5, 76, 102, 0.0, 0.0, 0.0, "auto"), (5.5, 0.5, 74, 100, 0.0, 0.0, 0.0, "legato"),
        (6.0, 1.5, 73, 108, 0.0, 0.0, 26.0, "auto"),
        # Dig Dug playful chromatic bounce inside D harmonic minor (Bars 2-3)
        (8.0, 0.5, 74, 104, 0.0, 0.0, 0.0, "auto"), (8.5, 0.5, 76, 102, 0.0, 0.0, 0.0, "auto"),
        (9.0, 0.5, 77, 106, 0.0, 0.0, 0.0, "auto"), (9.5, 0.5, 78, 104, 0.0, 0.0, 0.0, "legato"),
        (10.0, 1.4, 79, 110, 2.0, 0.05, 26.0, "auto"),  # G5 -> A5!
        (12.5, 0.5, 81, 102, 0.0, 0.0, 0.0, "auto"), (13.0, 0.5, 79, 100, 0.0, 0.0, 0.0, "legato"),
        (13.5, 0.5, 77, 102, 0.0, 0.0, 0.0, "auto"), (14.0, 1.4, 76, 106, 0.0, 0.0, 24.0, "auto"),

        # Breathing Solo Section 1 (Bars 4-11, generous phrase rests!)
        (17.0, 0.25, 74, 100, 0.0, 0.0, 0.0, "auto"), (17.25, 0.25, 76, 98, 0.0, 0.0, 0.0, "legato"),
        (17.5, 0.25, 77, 102, 0.0, 0.0, 0.0, "legato"), (17.75, 0.25, 81, 106, 0.0, 0.0, 0.0, "auto"),
        (18.0, 1.8, 82, 112, 2.0, 0.05, 28.0, "auto"),  # Bb5 -> C6!
        (21.5, 0.25, 81, 100, 0.0, 0.0, 0.0, "auto"), (21.75, 0.25, 79, 98, 0.0, 0.0, 0.0, "legato"),
        (22.0, 0.25, 77, 100, 0.0, 0.0, 0.0, "legato"), (22.25, 0.25, 76, 98, 0.0, 0.0, 0.0, "auto"),
        (22.5, 1.6, 74, 106, 0.0, 0.0, 26.0, "auto"),
        (25.5, 0.5, 77, 104, 0.0, 0.0, 0.0, "auto"), (26.0, 0.5, 79, 106, 0.0, 0.0, 0.0, "legato"),
        (26.5, 1.8, 81, 112, 0.0, 0.0, 28.0, "auto"),
        (29.0, 0.25, 82, 102, 0.0, 0.0, 0.0, "auto"), (29.25, 0.25, 81, 100, 0.0, 0.0, 0.0, "legato"),
        (29.5, 0.25, 79, 100, 0.0, 0.0, 0.0, "legato"), (29.75, 0.25, 77, 102, 0.0, 0.0, 0.0, "auto"),
        (30.0, 1.5, 76, 108, 0.0, 0.0, 26.0, "auto"),

        # Yngwie Pedal-Point + Sweep Climax (Bars 12-19)
        (48.0, 0.25, 81, 106, 0.0, 0.0, 0.0, "auto"), (48.25, 0.25, 74, 96, 0.0, 0.0, 0.0, "auto"),
        (48.5, 0.25, 82, 108, 0.0, 0.0, 0.0, "auto"), (48.75, 0.25, 74, 96, 0.0, 0.0, 0.0, "auto"),
        (49.0, 0.25, 85, 110, 0.0, 0.0, 0.0, "auto"), (49.25, 0.25, 74, 96, 0.0, 0.0, 0.0, "auto"),
        (49.5, 0.25, 86, 114, 0.0, 0.0, 0.0, "auto"), (49.75, 0.25, 85, 104, 0.0, 0.0, 0.0, "legato"),
        (50.0, 1.8, 86, 116, 0.0, 0.0, 30.0, "auto"),
        (53.5, 0.25, 82, 104, 0.0, 0.0, 0.0, "auto"), (53.75, 0.25, 79, 100, 0.0, 0.0, 0.0, "legato"),
        (54.0, 0.25, 74, 102, 0.0, 0.0, 0.0, "auto"), (54.25, 0.25, 79, 104, 0.0, 0.0, 0.0, "legato"),
        (54.5, 0.25, 82, 108, 0.0, 0.0, 0.0, "auto"), (54.75, 0.25, 86, 112, 0.0, 0.0, 0.0, "auto"),
        (55.0, 2.2, 84, 118, 2.0, 0.06, 32.0, "auto"),  # C6 -> D6 screaming climax bend!
        # Breathing tail & heroic Dm harmonic-minor resolution (Bars 16-19)
        (64.0, 0.5, 81, 104, 0.0, 0.0, 0.0, "auto"), (64.5, 0.5, 80, 102, 0.0, 0.0, 0.0, "legato"),
        (65.0, 0.5, 79, 102, 0.0, 0.0, 0.0, "legato"), (65.5, 0.5, 77, 104, 0.0, 0.0, 0.0, "auto"),
        (66.0, 1.8, 79, 110, 2.0, 0.05, 28.0, "auto"),
        (72.0, 0.5, 77, 104, 0.0, 0.0, 0.0, "auto"), (72.5, 0.5, 76, 104, 0.0, 0.0, 0.0, "legato"),
        (73.0, 0.5, 73, 108, 0.0, 0.0, 0.0, "auto"), (73.5, 0.5, 76, 108, 0.0, 0.0, 0.0, "legato"),
        (74.0, 2.0, 77, 112, 0.0, 0.0, 26.0, "auto"),
        (77.0, 0.5, 76, 106, 0.0, 0.0, 0.0, "auto"), (77.5, 0.5, 73, 110, 0.0, 0.0, 0.0, "auto"),
        (78.0, 4.5, 74, 116, 0.0, 0.0, 28.0, "auto"),
    ]
    return chords, rhythm, lead


# ---------------------------------------------------------------------------
# 6. MASTERING & QUANTITATIVE AUDIO NATURALNESS AUDIT
# ---------------------------------------------------------------------------
def master_and_save(st: np.ndarray, path: str) -> np.ndarray:
    master = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=30.0),
        pb.Compressor(threshold_db=-10.0, ratio=1.8, attack_ms=25.0, release_ms=160.0),
        pb.Limiter(threshold_db=-1.0, release_ms=90.0),
    ])
    out = run_pb(master, st)
    pk = float(np.max(np.abs(out))) + 1e-8
    out = (out / pk * 0.94).astype(np.float32)
    wavfile.write(path, SR, (np.clip(out, -1.0, 1.0) * 32767.0).astype(np.int16))
    return out


def audit_wav(sig: np.ndarray, sr: int = SR, solo_events=None, n_bars: int = 16) -> dict:
    m = sig.mean(axis=1) if sig.ndim == 2 else sig
    nfft = 2048 if sr >= 40000 else 1024
    hop = nfft // 2
    win = np.hanning(nfft)
    specs = [np.abs(np.fft.rfft(m[i:i + nfft] * win)) ** 2 for i in range(0, len(m) - nfft, hop)]
    psd = np.mean(specs, axis=0)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    tot = float(np.sum(psd)) + 1e-12
    fizz = float(np.sum(psd[freqs > 4000.0]) / tot * 100.0)
    warm = float(np.sum(psd[(freqs >= 250.0) & (freqs <= 2500.0)]) / tot * 100.0)
    win_rms = max(256, int(0.10 * sr))
    rms_f = np.array([np.sqrt(np.mean(m[i:i + win_rms] ** 2)) for i in range(0, len(m) - win_rms, win_rms // 2)])
    act = rms_f[rms_f > 0.015]
    dyn_cv = float(np.std(act) / (np.mean(act) + 1e-8)) if len(act) > 3 else 0.0
    crest_db = float(20.0 * np.log10((np.max(np.abs(m)) + 1e-8) / (np.sqrt(np.mean(m ** 2)) + 1e-8)))
    rest_pct = None
    if solo_events is not None:
        cov = np.zeros(n_bars * 16, dtype=bool)
        for ev in solo_events:
            qb, dqb = ev[0], ev[1]
            cov[max(0, int(qb * 4)):min(len(cov), int((qb + dqb) * 4))] = True
        rest_pct = round(float((1.0 - cov.mean()) * 100.0), 1)
    return dict(
        harsh_fizz_gt4khz_pct=round(fizz, 2),
        warm_vocal_mid_pct=round(warm, 1),
        dyn_breathing_cv=round(dyn_cv, 3),
        crest_factor_db=round(crest_db, 1),
        solo_rest_pct=rest_pct,
    )


def main():
    t0 = time.time()
    print("\n================ TRACK AO: STUDIO SAMPLED + REAL 4x12 IR + SALAMANDER DRUMS ================", flush=True)
    strat = RealStratDIGuitar()
    drums = RealSalamanderDrumkit()
    bass_inst = MultiSampleInstrument("electric_bass_finger")
    piano_inst = MultiSampleInstrument("acoustic_grand_piano")
    organ_inst = MultiSampleInstrument("rock_organ")

    # ---- A. 16-Bar Bluesy Yngwie Solo & 3 Studio Mixes (104 BPM) ----
    bpm = 104.0
    n_bars = 16
    n_samp = int((n_bars * 4.0 + 6.0) * (60.0 / bpm) * SR)

    solo_ev = compose_bluesy_yngwie_solo()
    rhythm_ev = compose_blues_rhythm_guitar()

    print("  Rendering Real Stratocaster DI lead + 4x12 SM57/U87 Cabinet IR...", flush=True)
    di_lead = strat.render_track(solo_ev, n_samp, bpm, prefer_warm_blues=True, humanize_ms=7.0, add_fret_noise=True, seed=42)
    st_lead = amp_and_real_cab_ir(di_lead, style="plexi_blues")

    print("  Rendering Real Stratocaster DI rhythm chords & palm-mutes...", flush=True)
    di_rhy = strat.render_track(rhythm_ev, n_samp, bpm, prefer_warm_blues=False, humanize_ms=6.0, add_fret_noise=False, seed=43)
    m_rhy = amp_and_real_cab_ir(di_rhy, style="clean_rhythm")
    st_rhy = np.zeros((n_samp, 2), dtype=np.float32)
    place_stereo(st_rhy, m_rhy, 0, gain=1.0, pan=0.38)

    print("  Rendering Fingered Bass, Hammond B3 Organ, Concert Grand Piano & Real 24-bit Salamander Drums...", flush=True)
    m_bass = render_bass_track(BLUES_CHORDS, bpm, n_samp, bass_inst, style="blues")
    st_bass = np.stack([m_bass, m_bass], axis=1)
    st_organ = render_organ_pad(BLUES_CHORDS, bpm, n_samp, organ_inst)
    st_piano = render_piano_ballad(BLUES_CHORDS, bpm, n_samp, piano_inst)
    st_drums_rock = drums.render_blues_rock_drums(n_bars, bpm, n_samp, mode="blues_rock", seed=101)
    st_drums_bal = drums.render_blues_rock_drums(n_bars, bpm, n_samp, mode="ballad", seed=102)

    mixes = {}
    # 01: Pure Real Strat DI + Real 4x12 SM57/U87 Cabinet IR (Solo Only)
    p1 = os.path.join(MIX_DIR, "01_studio_sampled_bluesy_yngwie_solo_guitar_only.wav")
    mixes["AO_01_StratDI_Guitar_Only"] = (p1, master_and_save(st_lead, p1), solo_ev, n_bars)

    # 02: Full Live Blues-Rock Band (Strat Lead + Strat Rhythm + Fingered Bass + Real Salamander Drums + B3 Organ)
    p2 = os.path.join(MIX_DIR, "02_studio_sampled_bluesy_yngwie_full_blues_rock_band.wav")
    m2_raw = 0.88 * st_lead + 0.30 * st_rhy + 0.44 * st_bass + 0.56 * st_drums_rock + 0.24 * st_organ
    mixes["AO_02_Full_BluesRock_RealDrums"] = (p2, master_and_save(m2_raw, p2), solo_ev, n_bars)

    # 03: Lush Concert Piano Ballad (Strat Lead + Real Concert Grand Piano + Fingered Bass + Real Salamander Ballad Drums)
    p3 = os.path.join(MIX_DIR, "03_studio_sampled_bluesy_yngwie_ballad_piano_and_real_drums.wav")
    m3_raw = 0.86 * st_lead + 0.46 * st_piano + 0.42 * st_bass + 0.46 * st_drums_bal
    mixes["AO_03_PianoBallad_RealDrums"] = (p3, master_and_save(m3_raw, p3), solo_ev, n_bars)

    # ---- B. Bonus Track 04: Neoclassical Arcade Metal Reimagined (Real DI + SM57 V30 4x12 + Real Salamander Metal Drums!) ----
    print("  Rendering Track 04: Neoclassical Metal Reimagined (Double-Tracked Real Strat DI + SM57 V30 IR + Real Metal Drums)...", flush=True)
    bpm_m = 138.0
    n_bars_m = 20
    n_samp_m = int((n_bars_m * 4.0 + 6.0) * (60.0 / bpm_m) * SR)
    m_chords, m_rhy_ev, m_lead_ev = compose_neoclassical_metal_reimagined()

    # True double-tracked rhythm guitars (two independent humanized performances panned hard L & R!)
    di_mr_l = strat.render_track(m_rhy_ev, n_samp_m, bpm_m, prefer_warm_blues=False, humanize_ms=6.5, add_fret_noise=False, seed=301)
    di_mr_r = strat.render_track(m_rhy_ev, n_samp_m, bpm_m, prefer_warm_blues=False, humanize_ms=6.5, add_fret_noise=False, seed=302)
    amp_mr_l = amp_and_real_cab_ir(di_mr_l, style="metal_high_gain").mean(axis=1)
    amp_mr_r = amp_and_real_cab_ir(di_mr_r, style="metal_high_gain").mean(axis=1)
    st_mr = np.stack([amp_mr_l, amp_mr_r], axis=1)

    di_ml = strat.render_track(m_lead_ev, n_samp_m, bpm_m, prefer_warm_blues=True, humanize_ms=5.5, add_fret_noise=True, seed=303)
    st_ml = amp_and_real_cab_ir(di_ml, style="metal_high_gain")
    m_mbass = render_bass_track(m_chords, bpm_m, n_samp_m, bass_inst, style="metal")
    st_mbass = np.stack([m_mbass, m_mbass], axis=1)
    st_mdrums = drums.render_metal_drums(n_bars_m, bpm_m, n_samp_m, seed=202)

    p4 = os.path.join(MIX_DIR, "04_studio_sampled_neoclassical_metal_real_di_and_drums.wav")
    m4_raw = 0.85 * st_ml + 0.44 * st_mr + 0.44 * st_mbass + 0.58 * st_mdrums
    mixes["AO_04_NeoclassicalMetal_RealDI_Drums"] = (p4, master_and_save(m4_raw, p4), m_lead_ev, n_bars_m)

    # ---- C. Audit Comparison: Track AM -> Track AN (Synth Drums) -> Track AO (100% Real Sampled + IRs) ----
    audits = {}
    for label, p_old in [
        ("OLD_AM_Metal_DoubleDist", "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_am_neoclassical_metal_results/metal_tracks/02_neoclassical_shred_solo_spotlight.wav"),
        ("OLD_AN_FullBand_SynthDrums", "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_an_bluesy_yngwie_solo_results/mixes/03_bluesy_yngwie_solo_full_blues_rock_band.wav"),
    ]:
        sr_old, s_old = wavfile.read(p_old)
        audits[label] = audit_wav(s_old.astype(np.float32) / 32767.0, sr=sr_old)

    for k, (wp, sig, evs, nb) in mixes.items():
        audits[k] = audit_wav(sig, sr=SR, solo_events=evs, n_bars=nb)

    print("\n--- QUANTITATIVE STUDIO REALISM AUDIT ---", flush=True)
    for k, v in audits.items():
        print(f"  {k:38s} | Fizz(>4kHz)={v['harsh_fizz_gt4khz_pct']:5.2f}% | WarmMid={v['warm_vocal_mid_pct']:4.1f}% | DynCV={v['dyn_breathing_cv']:.3f} | Crest={v['crest_factor_db']:4.1f}dB", flush=True)

    # ---- D. 4-Panel Verification Figure ----
    fig = plt.figure(figsize=(16.8, 10.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.25, top=0.90, bottom=0.09, left=0.06, right=0.97)
    fig.suptitle(
        "Track AO — Studio-Sampled Upgrade: Real Stratocaster DI + Shure SM57 4×12 Cabinet IR + Real 24-bit Salamander Acoustic Drums",
        fontsize=12.2, fontweight="bold", y=0.962
    )

    # Panel A: Fizz >4kHz & Crest Factor (Transient Punch!) across Generations AM -> AN -> AO
    ax = fig.add_subplot(gs[0, 0])
    keys_p = list(audits.keys())
    lbls_p = ["OLD AM\nDouble-Dist", "OLD AN\nSynth Drums", "AO 1\nStrat DI+IR", "AO 2\nFull Band", "AO 3\nPiano Ballad", "AO 4\nMetal Real"]
    x = np.arange(len(keys_p))
    fizz_v = [audits[k]["harsh_fizz_gt4khz_pct"] for k in keys_p]
    crest_v = [audits[k]["crest_factor_db"] for k in keys_p]
    ax2 = ax.twinx()
    ax.bar(x - 0.18, fizz_v, width=0.34, color="#dc2626", alpha=0.86, label="Harsh Fizz >4 kHz (%, ↓ = Warmer)")
    ax2.bar(x + 0.18, crest_v, width=0.34, color="#0284c7", alpha=0.86, label="Crest Factor (dB, ↑ = Real Acoustic Punch!)")
    for i in range(len(keys_p)):
        ax.text(i - 0.18, fizz_v[i] + 0.25, f"{fizz_v[i]:.1f}%", ha="center", fontsize=7.3, fontweight="bold", color="#991b1b")
        ax2.text(i + 0.18, crest_v[i] + 0.4, f"{crest_v[i]:.1f}", ha="center", fontsize=7.3, fontweight="bold", color="#075985")
    ax.set_xticks(x); ax.set_xticklabels(lbls_p, fontsize=7.4)
    ax.set_ylim(0, max(fizz_v) + 2.5); ax2.set_ylim(0, max(crest_v) + 5.5)
    ax.set_ylabel("Harsh High-Freq Fizz >4 kHz (%, ↓)", fontsize=8.2, color="#991b1b")
    ax2.set_ylabel("Acoustic Crest Factor (dB, ↑)", fontsize=8.2, color="#075985")
    ax.set_title("A. Real Cabinet IR & Salamander Drums Slash Fizz & Restore Acoustic Punch!", fontsize=9.2, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel B: Spectral Envelope — OLD AN (Synth Drums + IIR) vs NEW AO (Real Strat DI + SM57 4x12 IR + Real Drums)
    ax = fig.add_subplot(gs[0, 1])
    sr_an, s_an = wavfile.read("/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_an_bluesy_yngwie_solo_results/mixes/03_bluesy_yngwie_solo_full_blues_rock_band.wav")
    s_an = s_an.astype(np.float32) / 32767.0
    for sig_, sr_, col_, lbl_ in [
        (s_an, sr_an, "#dc2626", "OLD AN Mix 3 (FluidR3 + IIR + Synth Drums)"),
        (mixes["AO_01_StratDI_Guitar_Only"][1], SR, "#0284c7", "NEW AO 1 (Real Strat DI + SM57/U87 4×12 IR)"),
        (mixes["AO_02_Full_BluesRock_RealDrums"][1], SR, "#059669", "NEW AO 2 (Full Band + Real 24-bit Salamander Drums)"),
    ]:
        m_ = sig_.mean(axis=1)
        nf_ = 2048 if sr_ >= 40000 else 1024
        spec = np.mean([np.abs(np.fft.rfft(m_[i:i + nf_] * np.hanning(nf_))) for i in range(0, len(m_) - nf_, nf_ // 2)], axis=0)
        fr = np.fft.rfftfreq(nf_, 1.0 / sr_) / 1000.0
        db = 20.0 * np.log10(spec / (np.max(spec) + 1e-8) + 1e-6)
        ax.plot(fr, db, color=col_, lw=1.8, label=lbl_)
    ax.axvspan(4.0, 10.0, color="#fecaca", alpha=0.22, label="Harsh Fizz Region (>4 kHz)")
    ax.set_xlim(0, 10.0); ax.set_ylim(-65, 2)
    ax.set_xlabel("Frequency (kHz)", fontsize=8.2); ax.set_ylabel("Relative Spectral Energy (dB)", fontsize=8.2)
    ax.set_title("B. Real SM57/U87 4×12 Cabinet IR Resonance vs. Flat Synthetic Filter", fontsize=9.2, fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower left"); ax.grid(alpha=0.25)

    # Panel C: Full Blues-Rock Band Spectrogram (AO Mix 2 — Real Strat + Real Salamander Drums!)
    ax = fig.add_subplot(gs[1, 0])
    m2 = mixes["AO_02_Full_BluesRock_RealDrums"][1].mean(axis=1)
    fr2 = [np.abs(np.fft.rfft(m2[i:i + 1024] * np.hanning(1024))) for i in range(0, len(m2) - 1024, 512)]
    ax.imshow(np.log1p(14.0 * np.stack(fr2, axis=1))[:220, :], origin="lower", aspect="auto", cmap="inferno",
              extent=[0, len(m2) / SR, 0, (220 / 512.0) * (SR / 2000.0)])
    ax.set_xlabel("Time (seconds @ 104 BPM)", fontsize=8.2); ax.set_ylabel("Frequency (kHz)", fontsize=8.2)
    ax.set_title("C. AO Mix 2 Full Blues-Rock Band (Real Strat DI + Real 24-bit Salamander Drums)", fontsize=9.2, fontweight="bold")

    # Panel D: Neoclassical Metal Reimagined Spectrogram (AO Mix 4 — Real Double-Tracked DI + Real Metal Drums!)
    ax = fig.add_subplot(gs[1, 1])
    m4 = mixes["AO_04_NeoclassicalMetal_RealDI_Drums"][1].mean(axis=1)
    fr4 = [np.abs(np.fft.rfft(m4[i:i + 1024] * np.hanning(1024))) for i in range(0, len(m4) - 1024, 512)]
    ax.imshow(np.log1p(14.0 * np.stack(fr4, axis=1))[:220, :], origin="lower", aspect="auto", cmap="magma",
              extent=[0, len(m4) / SR, 0, (220 / 512.0) * (SR / 2000.0)])
    ax.set_xlabel("Time (seconds @ 138 BPM)", fontsize=8.2); ax.set_ylabel("Frequency (kHz)", fontsize=8.2)
    ax.set_title("D. AO Mix 4 Neoclassical Metal Reimagined (Real Double-Tracked Strat DI + Real Drums)", fontsize=9.2, fontweight="bold")

    fig_png = os.path.join(OUT_DIR, "track_ao_studio_sampled_audit.png")
    fig_pdf = os.path.join(OUT_DIR, "track_ao_studio_sampled_audit.pdf")
    fig.savefig(fig_png, dpi=180); fig.savefig(fig_pdf)
    plt.close(fig)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        sample_sources=dict(
            guitar_di="geoffs-guitar-di (24-bit S-style Stratocaster DI, CC BY 4.0, per-string + _ho/_po/_mute)",
            fret_noises="karoryfer.emilyguitar (real fingering/muted noises)",
            cabinet_irs=["Kalthallen 001a-SM57-V30-4x12.wav", "Marshall_4x12_U87.wav"],
            drums="Salamander Drumkit (24-bit stereo studio acoustic multi-velocity + 4x round-robin)",
            dsp_engine=f"Spotify Pedalboard {pb.__version__} + 4x oversampled 12AX7 tube amp",
        ),
        audit=audits,
        wavs={k: wp for k, (wp, _, _, _) in mixes.items()},
    )
    with open(os.path.join(OUT_DIR, "track_ao_studio_sampled_audit.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE Track AO in {time.time() - t0:.1f}s -> {fig_png}", flush=True)


if __name__ == "__main__":
    main()
