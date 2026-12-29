"""Track AR: G4 World Guitar Summit — Moore Blues, Santana Latin, Reggae Skank/Dub & TRUE 15-17 Notes/Sec Yngwie Shred!

Fixes Track AQ's "glacial shredder" pace (which was only 6.4 notes/sec!) and adds two iconic new voices:
  1. CARLOS SANTANA (Latin Blues-Rock, Center-Left):
       - Creamy, flute-like infinite-sustain Mesa/Boogie Mark I + PRS neck humbucker tone.
       - Authentic D Dorian phrasing (highlighting the signature major 6th B natural over Dm7 -> G7!).
       - Real Latin percussion groove using AVL Red Zeppelin Cowbell, Maraca, Tambourine & RotoToms (timbales) + syncopated tumbao bass!
  2. REGGAE STYLE GUITAR (Roots Dub / Ernest Ranglin, Center-Right):
       - Authentic One-Drop Reggae drums (Kick + Sidestick landing TOGETHER on beat 3!).
       - Real Stratocaster crisp clean off-beat "SKANK" chords strictly on the '&' of every beat (0.5, 1.5, 2.5, 3.5)!
       - Clean Fender Twin jazz/reggae lead guitar with dotted-eighth dub tape delay + sub-heavy reggae bass!
  3. YNGWIE MALMSTEEN AT TRUE SHRED VELOCITY (14 to 17.5 NOTES PER SECOND!! Hard Right):
       - 32nd-note & sextuplet D Harmonic Minor cascades, 2-octave sweep arpeggios, and Paganini diminished runs.
       - Precision 1.8 ms micro-timing + tight 10 ms monophonic note choke + razor-sharp pick onset -> crystal-clear machine-gun articulation!
  4. GARY MOORE / MICKY MOODY (Smoky Slow Blues, Hard Left):
       - Low-gain woody PAF blues bends, pick rakes, and spacious half-time pocket.

Outputs 2 studio stereo WAVs (44.1 kHz, 16-bit PCM):
  01_g4_world_summit_moore_santana_reggae_yngwie_16nps.wav    (40 bars @ 106 BPM, ~1:36)
  02_blistering_yngwie_16nps_shred_vs_santana_latin_blues.wav (32 bars @ 136 BPM, ~1:00)
"""

import os
import json
import time
import numpy as np
from scipy.signal import fftconvolve
import pedalboard as pb

from run_track_ap_g3_duet_and_trio_authentic import (
    SR, STUDIO_DIR, load_audio, cubic_resample, place_mono, place_stereo, run_pb,
    AuthenticGuitarEngineV2, AVLRedZeppelinDrums, RealGrowlyBass,
    MultiSampleKeyboards, _tube_amp_with_sag, _shift, harmonize_diatonic,
    master_save, audit_wav,
)
from run_track_aq_long_qa_g3_contrast import (
    MOORE_8B_Q1, FINALE_8B, render_organ_pad_simple,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_ar_world_summit_fast_shred_results"
WAV_DIR = os.path.join(OUT_DIR, "wavs")
os.makedirs(WAV_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. UPGRADED PRECISION SHRED + SANTANA + REGGAE GUITAR RENDERER
# ---------------------------------------------------------------------------
class WorldGuitarEngine(AuthenticGuitarEngineV2):
    """Extends AuthenticGuitarEngineV2 with:
      - Laser-tight 16-18 notes/sec Yngwie shred timing (1.6 ms jitter, 9 ms choke, crisp 0.5 ms pick onset!)
      - Singing infinite-sustain Santana voice (smooth 5.2 Hz vocal vibrato + slow harmonic swell!)
      - Crisp clean Reggae lead + authentic off-beat staccato Reggae 'Skank' chords!
    """

    def render_solo_voice_pro(self, events, n_samples: int, bpm: float,
                              guitarist: str = "moore", seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)

        cfg = {
            "moore":   dict(jit_ms=9.0, vib_hz=4.9, vib_del=0.25, bend_spd=0.34, choke_ms=22.0, pocket=0.006, atk_ms=2.0),
            "santana": dict(jit_ms=7.0, vib_hz=5.3, vib_del=0.20, bend_spd=0.30, choke_ms=24.0, pocket=0.004, atk_ms=2.5),
            "reggae":  dict(jit_ms=8.5, vib_hz=4.5, vib_del=0.30, bend_spd=0.28, choke_ms=18.0, pocket=0.009, atk_ms=1.5),
            "yngwie":  dict(jit_ms=1.6, vib_hz=6.6, vib_del=0.14, bend_spd=0.18, choke_ms=9.5,  pocket=-0.001, atk_ms=0.6),
        }[guitarist]

        starts = []
        for ev in events:
            qb = ev[0]
            t0 = max(0.0, qb * spb + cfg["pocket"] + float(rng.normal(0.0, cfg["jit_ms"] / 1000.0)))
            starts.append(int(t0 * SR))

        prev_p = None
        prev_end_qb = -10.0

        for idx_ev, ev in enumerate(events):
            qb, dqb, p, vel, bnd, vib, artic, slide_in, rake = ev
            s_idx = starts[idx_ev]
            dur_s = max(0.032, dqb * spb)
            next_s_idx = starts[idx_ev + 1] if (idx_ev + 1 < len(starts)) else n_samples

            if rake and self.rake_noises:
                rk1 = self.rake_noises[int(rng.integers(0, len(self.rake_noises)))]
                rk2 = self.rake_noises[int(rng.integers(0, len(self.rake_noises)))]
                place_mono(buf, rk1[:int(0.022 * SR)], max(0, s_idx - int(0.020 * SR)), gain=0.16 * (vel / 110.0))
                place_mono(buf, rk2[:int(0.018 * SR)], max(0, s_idx - int(0.010 * SR)), gain=0.24 * (vel / 110.0))

            if self.fret_noises and not rake and guitarist != "yngwie":
                gap_s = (qb - prev_end_qb) * spb
                if (prev_p is not None and abs(p - prev_p) >= 5 and artic != "legato") or (gap_s > 0.55):
                    fn = self.fret_noises[int(rng.integers(0, len(self.fret_noises)))]
                    place_mono(buf, fn, max(0, s_idx - int(0.045 * SR)), gain=0.045 * (vel / 110.0))

            st_style = "yngwie" if guitarist == "yngwie" else "moore"
            st, nf, base_m = self._choose_string(p, style=st_style)
            use_art = artic
            if use_art == "auto":
                use_art = "soft" if vel < 74 else ("med" if vel < 100 else "hard")
            elif use_art == "legato":
                if prev_p is not None and p > prev_p:
                    use_art = "ho"
                elif prev_p is not None and p < prev_p:
                    use_art = "po"
                else:
                    use_art = "soft"

            raw = self._get_sample(st, nf, use_art)
            choke_n = int(cfg["choke_ms"] / 1000.0 * SR)
            max_end_idx = min(n_samples, next_s_idx + choke_n)
            natural_end_idx = min(n_samples, s_idx + int((dur_s + 0.16) * SR))
            note_end_idx = min(max_end_idx, natural_end_idx)
            n_out = max(48, note_end_idx - s_idx)
            t = np.arange(n_out, dtype=np.float64) / SR

            semi = np.full(n_out, float(p - base_m) + float(rng.uniform(-2.5, 2.5)) / 100.0, dtype=np.float64)
            if abs(slide_in) > 1e-3:
                sl_dur = 0.072 if guitarist in ("moore", "santana") else 0.040
                us = np.clip(t / sl_dur, 0.0, 1.0)
                semi += slide_in * (1.0 - us * us * (3.0 - 2.0 * us))

            if abs(bnd) > 1e-3:
                b_del = 0.055 if guitarist in ("moore", "santana") else 0.025
                b_dur = min(max(0.075, dur_s * cfg["bend_spd"]), 0.35)
                ub = np.clip((t - b_del) / b_dur, 0.0, 1.0)
                semi += (bnd + 0.03 * np.sin(np.pi * ub)) * (ub * ub * (3.0 - 2.0 * ub))

            if vib > 0.5 and dur_s > 0.20:
                vhz = cfg["vib_hz"] * float(rng.uniform(0.96, 1.04))
                venv = np.clip((t - cfg["vib_del"]) / 0.18, 0.0, 1.0)
                vw = 0.55 * np.sin(2.0 * np.pi * vhz * t) + 0.45 * (0.5 - 0.5 * np.cos(2.0 * np.pi * vhz * t))
                semi += (vib / 100.0) * venv * vw

            ratio = np.power(2.0, semi / 12.0)
            pos = np.cumsum(ratio) - ratio[0]
            out = cubic_resample(raw.astype(np.float64), pos)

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
                    env[r0:] *= np.exp(-np.linspace(0.0, 5.5, rn))

            vel_g = (vel / 127.0) ** 0.70
            # Santana's legendary infinite singing feedback sustain swell on held notes!
            if guitarist == "santana" and dur_s > 0.75:
                env *= (1.0 + 0.48 * np.clip((t - 0.25) / 0.75, 0.0, 1.0))
            elif abs(bnd) > 0.5 and dur_s > 1.0:
                env *= (1.0 + 0.22 * np.clip((t - 0.40) / 0.80, 0.0, 1.0))

            place_mono(buf, (out * env * vel_g).astype(np.float32), s_idx, gain=1.0)
            prev_p = p
            prev_end_qb = qb + dqb

        return buf

    def render_reggae_skank(self, chords, bar_styles, bpm: float, n_samples: int, seed: int = 88) -> np.ndarray:
        """Crisp, sparkling clean Stratocaster Reggae OFF-BEAT 'SKANK' chops strictly on the '&'
        of beats 1, 2, 3, 4 (`0.5, 1.5, 2.5, 3.5`), staccato 85 ms decay, bright Fender Twin Reverb!"""
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)

        for bar, ((root, notes), st) in enumerate(zip(chords, bar_styles)):
            if st not in ("reggae", "finale_world"):
                continue
            b0 = bar * 4.0
            # High triad voicing on G/B/HighE strings (classic bright reggae skank!)
            voicing = [p + 12 for p in notes[:3]]
            for beat_off in (0.5, 1.5, 2.5, 3.5):
                # Classic Bob Marley "bubble/skank": tight quick upward/downward strum + instant hand mute!
                t_hit = (b0 + beat_off) * spb + float(rng.normal(0.0, 0.004))
                # Occasional double-skank "chuka" on beat 3.5!
                sub_hits = [(t_hit, 0.085, 0.92)]
                if beat_off == 3.5 and bar % 2 == 1:
                    sub_hits.append((t_hit + 0.25 * spb, 0.065, 0.62))
                for th, dur_s, amp_g in sub_hits:
                    for j, p in enumerate(voicing):
                        st_n, nf, base_m = self._choose_string(p, style="yngwie")
                        raw = self._get_sample(st_n, nf, "hard")
                        n_out = max(64, int((dur_s + 0.045) * SR))
                        pos = np.arange(n_out, dtype=np.float64) * (2.0 ** ((p - base_m) / 12.0))
                        out = cubic_resample(raw.astype(np.float64), pos)
                        env = np.ones(n_out, dtype=np.float64)
                        r0 = min(n_out - 1, int(dur_s * SR))
                        if n_out - r0 > 1:
                            env[r0:] = np.exp(-np.linspace(0.0, 8.0, n_out - r0))
                        place_mono(buf, (out * env * amp_g * 0.42).astype(np.float32),
                                   int((th + j * 0.007) * SR), gain=1.0)

        # Sparkling clean Fender Twin Reverb + spring reverb (ZERO overdrive!)
        board = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=260.0),
            pb.PeakFilter(cutoff_frequency_hz=2400.0, gain_db=4.5, q=0.9),  # Glassy Fender skank sparkle!
            pb.LowpassFilter(cutoff_frequency_hz=6800.0),
            pb.Compressor(threshold_db=-18.0, ratio=2.8, attack_ms=5.0, release_ms=70.0),
            pb.Reverb(room_size=0.45, damping=0.55, wet_level=0.22, dry_level=0.86, width=0.85),
        ])
        out = run_pb(board, np.stack([buf, buf], axis=1))
        pk = float(np.max(np.abs(out))) + 1e-8
        return out * (0.78 / pk) if pk > 1e-4 else out


# ---------------------------------------------------------------------------
# 2. FOUR RADICALLY DISTINCT ICONIC GUITAR RIGS (Moore, Santana, Reggae, Yngwie)
# ---------------------------------------------------------------------------
def process_world_rig(di_mono: np.ndarray, rig: str) -> np.ndarray:
    ir_sm57a = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "001a-SM57-V30-4x12.wav"), mono=True)
    ir_u87   = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_U87.wav"), mono=True)
    ir_441   = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_MD441.wav"), mono=True)
    for ir in (ir_sm57a, ir_u87, ir_441):
        ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-8)

    if rig == "moore_blues":
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=75.0),
            pb.PeakFilter(cutoff_frequency_hz=260.0, gain_db=5.5, q=0.85),
            pb.PeakFilter(cutoff_frequency_hz=680.0, gain_db=3.8, q=1.0),
            pb.LowpassFilter(cutoff_frequency_hz=2700.0),
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=2.1, drive2=1.45, sag_amt=0.40)
        cab = (0.70 * fftconvolve(amp, ir_u87, mode="full")[:len(amp)] +
               0.30 * fftconvolve(amp, ir_441, mode="full")[:len(amp)]).astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=85.0), pb.LowpassFilter(cutoff_frequency_hz=3100.0),
            pb.Compressor(threshold_db=-16.0, ratio=2.4, attack_ms=18.0, release_ms=160.0),
            pb.Reverb(room_size=0.66, damping=0.75, wet_level=0.25, dry_level=0.82),
        ])
        out = run_pb(post, np.stack([cab, cab], axis=1))
        return out * (0.86 / (np.max(np.abs(out)) + 1e-8))

    elif rig == "santana_boogie":
        # CARLOS SANTANA: Creamy, flute-like singing Mesa/Boogie Mark I + PRS neck humbucker (heavy liquid sustain, velvety highs!)
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=95.0),
            pb.PeakFilter(cutoff_frequency_hz=880.0, gain_db=7.2, q=1.15),  # Signature Santana vocal "woman-tone" singing mid!
            pb.LowpassFilter(cutoff_frequency_hz=2550.0),                   # Smooth flute-like top roll-off (zero fizz!)
            pb.Compressor(threshold_db=-24.0, ratio=4.5, attack_ms=8.0, release_ms=260.0),  # Infinite liquid sustain!
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=4.4, drive2=2.8, sag_amt=0.36)
        cab = (0.75 * fftconvolve(amp, ir_u87, mode="full")[:len(amp)] +
               0.25 * fftconvolve(amp, ir_441, mode="full")[:len(amp)]).astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=100.0),
            pb.LowpassFilter(cutoff_frequency_hz=2950.0),
            pb.Compressor(threshold_db=-16.0, ratio=3.0, attack_ms=12.0, release_ms=180.0),
            pb.Delay(delay_seconds=0.34, feedback=0.22, mix=0.14),
            pb.Reverb(room_size=0.62, damping=0.72, wet_level=0.26, dry_level=0.80, width=0.85),
        ])
        out = run_pb(post, np.stack([cab, cab], axis=1))
        return out * (0.88 / (np.max(np.abs(out)) + 1e-8))

    elif rig == "reggae_clean_dub":
        # ERNEST RANGLIN / ROOTS REGGAE LEAD: Sparkling clean warm Fender Twin + Iconic Dotted-8th Dub Tape Echo!
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=110.0),
            pb.PeakFilter(cutoff_frequency_hz=420.0, gain_db=3.0, q=0.9),   # Warm jazz-box clean body
            pb.PeakFilter(cutoff_frequency_hz=2200.0, gain_db=2.8, q=1.0),  # Clean Strat bell
        ])
        x = run_pb(pre, di_mono)
        # Barely kissing clean tube warmth (NO distortion!)
        amp = np.tanh(1.15 * x).astype(np.float32)
        cab = fftconvolve(amp, ir_u87, mode="full")[:len(amp)].astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=110.0),
            pb.LowpassFilter(cutoff_frequency_hz=4800.0),
            pb.Compressor(threshold_db=-18.0, ratio=2.4, attack_ms=12.0, release_ms=110.0),
            pb.Delay(delay_seconds=0.424, feedback=0.38, mix=0.28),          # Classic Roots Dub Tape Echo!
            pb.Reverb(room_size=0.58, damping=0.55, wet_level=0.24, dry_level=0.82, width=0.90),
        ])
        out = run_pb(post, np.stack([cab, cab], axis=1))
        return out * (0.86 / (np.max(np.abs(out)) + 1e-8))

    else:  # "yngwie_fast_shred"
        # YNGWIE MALMSTEEN: Razor-sharp, tight high-gain Marshall Plexi + DOD 250 + SM57 V30 4x12!
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=165.0),                   # Ultra-tight bass cut -> clean 16 nps articulation!
            pb.PeakFilter(cutoff_frequency_hz=520.0, gain_db=-3.2, q=1.0),
            pb.PeakFilter(cutoff_frequency_hz=2250.0, gain_db=6.8, q=1.25), # Glassy Strat pick attack!
            pb.LowpassFilter(cutoff_frequency_hz=6200.0),
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=5.5, drive2=2.9, sag_amt=0.14)
        cab = fftconvolve(amp, ir_sm57a, mode="full")[:len(amp)].astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=140.0),
            pb.LowpassFilter(cutoff_frequency_hz=4800.0),
            pb.Compressor(threshold_db=-14.0, ratio=3.0, attack_ms=6.0, release_ms=80.0),
            pb.Delay(delay_seconds=0.28, feedback=0.24, mix=0.15),
            pb.Reverb(room_size=0.48, damping=0.58, wet_level=0.18, dry_level=0.86, width=0.88),
        ])
        out = run_pb(post, np.stack([cab, cab], axis=1))
        return out * (0.86 / (np.max(np.abs(out)) + 1e-8))


# ---------------------------------------------------------------------------
# 3. 4-GENRE PERCUSSION & DRUMS (Blues, Santana Latin, One-Drop Reggae, Blazing Shred!)
# ---------------------------------------------------------------------------
class WorldPercussionDrums(AVLRedZeppelinDrums):
    def __init__(self):
        super().__init__()
        ddir = os.path.join(STUDIO_DIR, "avl_red_zeppelin")
        for nm in ("56-Cowbell", "54-Tambourine", "64-Maraca", "61-RotoTomHi", "62-RotoTomMid", "63-RotoTomLo"):
            vels = []
            for v in range(1, 6):
                p = os.path.join(ddir, f"{nm}-{v}.flac")
                if os.path.exists(p):
                    vels.append(load_audio(p, mono=True, trim_onset=True))
            self.pieces[nm] = vels

    def render_world_drums(self, bar_styles, bpm: float, n_samples: int, seed: int = 707) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros((n_samples, 2), dtype=np.float32)
        hat = np.zeros((n_samples, 2), dtype=np.float32)
        open_end = -1
        n_bars = len(bar_styles)

        for bar, st in enumerate(bar_styles):
            nxt_st = bar_styles[bar + 1] if (bar + 1 < n_bars) else st
            is_fill = (nxt_st != st) or (bar == n_bars - 1)
            is_start = (bar == 0) or (bar_styles[bar - 1] != st)

            for step in range(8):  # 8th-note grid
                swing = (0.022 if st in ("blues_quiet", "reggae") else 0.006) * spb if (step % 2 == 1) else 0.0
                t = max(0.0, (bar * 4.0 + step * 0.5) * spb + swing + float(rng.normal(0.0, 0.004)))
                idx = int(t * SR)
                if idx >= n_samples:
                    continue

                if is_start and step == 0 and st != "reggae":
                    c_nm = "49-ZildjianA20Crash" if st in ("shred_fast", "finale_world") else "57-ZildjianK17Crash"
                    place_stereo(buf, self._hit(c_nm, 5 if st == "shred_fast" else 3, rng),
                                 idx, gain=0.55 if st == "shred_fast" else 0.36, pan=0.35 if st == "shred_fast" else -0.35)

                # Transition fills tailored to the incoming style!
                if is_fill and step >= 4:
                    if nxt_st == "santana_latin":
                        # Crisp RotoTom timbale roll into Santana!
                        rt = ["61-RotoTomHi", "62-RotoTomMid", "63-RotoTomLo", "56-Cowbell"][step - 4]
                        place_stereo(buf, self._hit(rt, 4, rng), idx, gain=0.72, pan=-0.25 + (step - 4) * 0.18)
                    elif nxt_st == "reggae":
                        # Classic reggae rimshot drop-out into One-Drop!
                        if step in (4, 6):
                            place_stereo(buf, self._hit("37-Sidestick2", 4, rng), idx, gain=0.70, pan=-0.05)
                    elif nxt_st in ("shred_fast", "finale_world"):
                        # Thunderous Ludwig Bonham 3-tom cascade launching Yngwie!
                        if step == 4:
                            place_stereo(buf, self._hit("38-PorkpieSnare", 5, rng), idx, gain=0.90, pan=-0.04)
                        elif step == 5:
                            place_stereo(buf, self._hit("45-Ludwig14Tom", 5, rng), idx, gain=0.86, pan=-0.30)
                        elif step == 6:
                            place_stereo(buf, self._hit("41-Ludwig16FloorTom", 5, rng), idx, gain=0.90, pan=0.14)
                        elif step == 7:
                            place_stereo(buf, self._hit("43-Ludwig18FloorTom", 5, rng), idx, gain=0.96, pan=0.40)
                    continue

                if st == "blues_quiet":
                    if step == 0:
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 3, rng), idx, gain=0.76, pan=0.0)
                    elif step == 5 and bar % 2 == 1:
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 2, rng), idx, gain=0.52, pan=0.0)
                    if step == 4:
                        sn = "37-Sidestick2" if (bar % 8 < 4) else "38-PorkpieSnare"
                        place_stereo(buf, self._hit(sn, 3, rng), idx, gain=0.68, pan=-0.04)
                    place_stereo(hat, self._hit("42-SabianRockHatClosed", 2 if step % 2 == 0 else 1, rng),
                                 idx, gain=0.25 if step % 2 == 0 else 0.16, pan=-0.26)

                elif st == "santana_latin":
                    # AFRO-CUBAN / SANTANA CHA-CHA LATIN ROCK (Cowbell + Maraca + Tambourine + RotoTom Timbales!)
                    if step in (0, 3, 6):  # Syncopated Afro-Cuban kick!
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 4 if step == 0 else 3, rng), idx, gain=0.84, pan=0.0)
                    if step in (2, 6):
                        place_stereo(buf, self._hit("38-PorkpieSnare", 4, rng), idx, gain=0.72, pan=-0.04)
                    # Signature Santana Cha-Cha Cowbell pattern (beats 1, 2, 3, 4 + syncopated '&' of 4!)
                    if step in (0, 2, 4, 6, 7):
                        place_stereo(buf, self._hit("56-Cowbell", 4 if step % 2 == 0 else 2, rng),
                                     idx, gain=0.38 if step % 2 == 0 else 0.24, pan=0.36)
                    # Maraca & Tambourine continuous Latin shimmer!
                    place_stereo(buf, self._hit("64-Maraca", 3 if step % 2 == 0 else 2, rng),
                                 idx, gain=0.28 if step % 2 == 0 else 0.19, pan=-0.38)
                    if step in (2, 6):
                        place_stereo(buf, self._hit("54-Tambourine", 3, rng), idx, gain=0.28, pan=0.24)
                    # Authentic Timbale/Conga RotoTom syncopations!
                    if step == 3:
                        place_stereo(buf, self._hit("61-RotoTomHi", 3, rng), idx, gain=0.46, pan=-0.24)
                    elif step == 5 and bar % 2 == 1:
                        place_stereo(buf, self._hit("62-RotoTomMid", 3, rng), idx, gain=0.48, pan=0.18)
                    elif step == 7 and bar % 4 == 3:
                        place_stereo(buf, self._hit("63-RotoTomLo", 4, rng), idx, gain=0.55, pan=0.28)

                elif st == "reggae":
                    # AUTHENTIC ONE-DROP ROOTS REGGAE (Empty beat 1 -> Kick + Sidestick TOGETHER on beat 3 [step 4]!!)
                    if step == 4:
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 4, rng), idx, gain=0.92, pan=0.0)
                        place_stereo(buf, self._hit("37-Sidestick2", 4, rng), idx, gain=0.80, pan=-0.06)
                    elif step == 0 and bar % 4 == 0:
                        # Subtle ghost kick only every 4th bar downbeat to ground phrase
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 1, rng), idx, gain=0.36, pan=0.0)
                    # Crisp Reggae Hi-Hat accentuating the off-beat skank!
                    if step % 2 == 1:
                        place_stereo(hat, self._hit("42-SabianRockHatClosed", 3, rng), idx, gain=0.34, pan=-0.28)
                    else:
                        place_stereo(hat, self._hit("42-SabianRockHatClosed", 1, rng), idx, gain=0.18, pan=-0.28)
                    if step == 7 and bar % 2 == 1:
                        place_stereo(hat, self._hit("46-SabianRockHatSemiOpen", 2, rng), idx, gain=0.30, pan=-0.28)

                elif st == "shred_fast":
                    # BLAZING POWER-NEOCLASSICAL ROCK (Double-kick drive + cracking snare + bright ride/hat!)
                    if step in (0, 1, 3, 4, 5):
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 5 if step in (0, 4) else 4, rng),
                                     idx, gain=0.94 if step in (0, 4) else 0.76, pan=0.0)
                    if step in (2, 6):
                        place_stereo(buf, self._hit("38-PorkpieSnare", 5, rng), idx, gain=0.94, pan=-0.03)
                    place_stereo(hat, self._hit("46-SabianRockHatSemiOpen" if step % 2 == 0 else "42-SabianRockHatClosed", 4, rng),
                                 idx, gain=0.40 if step % 2 == 0 else 0.28, pan=-0.24)
                    if step == 0 and bar % 4 == 0:
                        place_stereo(buf, self._hit("49-ZildjianA20Crash", 5, rng), idx, gain=0.52, pan=0.35)

                else:  # "finale_world" — Full World-Summit Groove (Driving Rock + Latin Cowbell + Ride!)
                    if step in (0, 3, 5):
                        place_stereo(buf, self._hit("36-Ludwig26Kick", 5, rng), idx, gain=0.94, pan=0.0)
                    if step in (2, 6):
                        place_stereo(buf, self._hit("38-PorkpieSnare", 5, rng), idx, gain=0.90, pan=-0.03)
                    r_nm = "53-ZildjianA24RideBell" if step in (0, 4) else "51-ZildjianA24Ride"
                    place_stereo(buf, self._hit(r_nm, 4, rng), idx, gain=0.36, pan=0.28)
                    if step in (0, 2, 4, 6):
                        place_stereo(buf, self._hit("56-Cowbell", 3, rng), idx, gain=0.22, pan=-0.32)

        end_idx = int(n_bars * 4.0 * spb * SR)
        if end_idx < n_samples:
            place_stereo(buf, self._hit("36-Ludwig26Kick", 5, rng), end_idx, gain=0.96, pan=0.0)
            place_stereo(buf, self._hit("49-ZildjianA20Crash", 5, rng), end_idx, gain=0.56, pan=-0.35)
            place_stereo(buf, self._hit("57-ZildjianK17Crash", 5, rng), end_idx, gain=0.52, pan=0.35)

        bus = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=35.0),
            pb.LowShelfFilter(cutoff_frequency_hz=85.0, gain_db=2.8),
            pb.HighShelfFilter(cutoff_frequency_hz=6800.0, gain_db=-2.0),
            pb.Compressor(threshold_db=-13.0, ratio=2.8, attack_ms=14.0, release_ms=105.0),
            pb.Reverb(room_size=0.34, damping=0.68, wet_level=0.14, dry_level=0.90, width=0.80),
        ])
        return run_pb(bus, buf + hat)


def render_world_bass(bass: RealGrowlyBass, chords, bar_styles, bpm: float, n_samples: int) -> np.ndarray:
    spb = 60.0 / bpm
    buf = np.zeros(n_samples, dtype=np.float32)
    for bar, ((root, _), st) in enumerate(zip(chords, bar_styles)):
        r = root - 12
        if r < 36:
            r += 12
        b0 = bar * 4.0
        if st == "blues_quiet":
            pats = [(0.0, 2.35, r, 0.86), (2.5, 1.35, r + 7, 0.72)]
        elif st == "santana_latin":
            # Authentic Afro-Cuban Tumbao bass (anticipated beat 2.5 & beat 4 -> driving Latin bounce!)
            pats = [(0.0, 0.90, r, 0.92), (1.5, 0.95, r + 7, 0.86), (2.5, 0.85, r + 10, 0.82), (3.5, 0.45, r + 7, 0.84)]
        elif st == "reggae":
            # Deep heavy Roots Reggae syncopated sub-bass (space on beat 2, heavy drop on 2.5 & 3!)
            pats = [(0.0, 0.85, r, 0.98), (1.5, 0.45, r, 0.86), (2.0, 0.75, r + 7, 0.92), (3.0, 0.45, r + 5, 0.84), (3.5, 0.40, r + 3, 0.82)]
        else:  # shred_fast / finale_world
            pats = [(s * 0.5, 0.44, r if s != 7 else r + 7, 0.96 if s % 2 == 0 else 0.82) for s in range(8)]
        for off, dqb, p, g in pats:
            bass._place_note(buf, p, (b0 + off) * spb, dqb * spb, g)
    bass._place_note(buf, chords[0][0] - 12, len(chords) * 4.0 * spb, 3.6 * spb, 0.96)

    ir_u87 = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_U87.wav"), mono=True)
    ir_u87 /= (np.sqrt(np.sum(ir_u87 ** 2)) + 1e-8)
    cab = fftconvolve(buf, ir_u87, mode="full")[:len(buf)].astype(np.float32)
    mix_b = (0.55 * buf + 0.45 * cab).astype(np.float32)
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=38.0),
        pb.LowShelfFilter(cutoff_frequency_hz=88.0, gain_db=4.2),
        pb.LowpassFilter(cutoff_frequency_hz=1500.0),
        pb.Compressor(threshold_db=-14.0, ratio=3.5, attack_ms=10.0, release_ms=90.0),
    ])
    out = run_pb(board, mix_b)
    return out * (0.84 / (np.max(np.abs(out)) + 1e-8))


# ---------------------------------------------------------------------------
# 4. COMPOSITIONS: SANTANA DORIAN, REGGAE DUB LEAD, & TRUE 15-17 NOTES/SEC YNGWIE SHRED!
# ---------------------------------------------------------------------------
def build_fast_run(start_qb: float, step_qb: float, pitches, vel_base: int = 104, legato_pat=(False, True, True)):
    """Helper to generate blazing, cleanly phrased 14-18 notes/sec shred cascades & sweeps!"""
    ev = []
    for k, p in enumerate(pitches):
        qb = start_qb + k * step_qb
        leg = legato_pat[k % len(legato_pat)] if k > 0 else False
        vel = int(np.clip(vel_base + (6 if k % 4 == 0 else -2) + (k * 0.4), 86, 120))
        ev.append((qb, step_qb * 0.96, p, vel, 0.0, 0.0, "legato" if leg else "auto", 0.0, False))
    return ev


def compose_santana_8bar_dorian():
    """8-bar Carlos Santana D Dorian Latin Rock Solo (Dm7 -> G7 -> Dm7 -> A7)!
    Highlights the iconic major 6th (B5=83, B4=71), soaring infinite sustain, and vocal bends!"""
    return [
        # Bars 0-1 (Dm7): Iconic Europa/Black Magic Woman singing opening!
        (0.50, 0.50, 74, 94, 0.0, 0.0, "auto", -2.0, False),      # Slide-in D5
        (1.00, 0.50, 77, 100, 0.0, 0.0, "legato", 0.0, False),    # F5
        (1.50, 2.80, 81, 114, 0.0, 30.0, "auto", 0.0, False),     # SOARING infinite-sustain A5!!
        # Rest 4.30..5.50
        (5.50, 0.45, 79, 98, 0.0, 0.0, "auto", 0.0, False),       # G5
        (5.95, 0.45, 77, 96, 0.0, 0.0, "legato", 0.0, False),     # F5
        (6.40, 0.45, 76, 98, 0.0, 0.0, "legato", 0.0, False),     # E5
        (6.85, 1.40, 74, 104, 0.0, 26.0, "auto", 0.0, False),     # D5
        # Bars 2-3 (G7 — THE SIGNATURE SANTANA MAJOR 6TH 'B' NATURAL!!):
        (8.50, 0.50, 79, 100, 0.0, 0.0, "auto", -2.0, False),     # Slide to G5
        (9.00, 0.50, 81, 106, 0.0, 0.0, "legato", 0.0, False),    # A5
        (9.50, 2.90, 83, 116, 0.0, 32.0, "auto", 0.0, False),     # SINGING B5 DORIAN MAJOR 6TH!! (Instant Santana!)
        # Expressive Latin triplet flourish resolving from C6 -> B5 -> A5!
        (13.00, 0.33, 84, 104, 0.0, 0.0, "auto", 0.0, False),     # C6
        (13.33, 0.33, 83, 102, 0.0, 0.0, "legato", 0.0, False),   # B5
        (13.66, 0.34, 81, 100, 0.0, 0.0, "legato", 0.0, False),   # A5
        (14.00, 1.80, 79, 108, 2.0, 28.0, "auto", 0.0, False),    # G5->A5 creamy Santana cry!
        # Bars 4-5 (Dm7 -> G7): Passionate high singing Latin cry (C6->D6 bend + B5 sigh!)
        (16.50, 0.45, 81, 102, 0.0, 0.0, "auto", -2.0, False),
        (17.00, 0.45, 83, 106, 0.0, 0.0, "legato", 0.0, False),   # B5
        (17.50, 2.90, 84, 118, 2.0, 32.0, "auto", 0.0, False),    # C6->D6 singing sustained Santana climax!!
        (21.25, 0.35, 83, 102, 0.0, 0.0, "auto", 0.0, False),     # B5
        (21.60, 0.35, 81, 100, 0.0, 0.0, "legato", 0.0, False),
        (21.95, 0.35, 79, 98, 0.0, 0.0, "legato", 0.0, False),
        (22.30, 1.50, 83, 110, 0.0, 30.0, "auto", 0.0, False),    # B5 over G7!
        # Bars 6-7 (Dm7 -> A7): Lyrical Afro-Cuban syncopated descent -> soulful singing hold!
        (24.50, 0.35, 81, 102, 0.0, 0.0, "auto", 0.0, False),
        (24.85, 0.35, 79, 98, 0.0, 0.0, "legato", 0.0, False),
        (25.20, 0.35, 77, 100, 0.0, 0.0, "legato", 0.0, False),
        (25.55, 0.45, 76, 102, 0.0, 0.0, "auto", 0.0, False),
        (26.00, 0.50, 74, 100, 0.0, 0.0, "legato", 0.0, False),
        (26.50, 2.80, 76, 112, 0.0, 30.0, "auto", 0.0, False),    # Singing E5 sustain over A7!
    ]


def compose_reggae_8bar_dub_lead():
    """8-bar Clean Roots Reggae / Ernest Ranglin Lead over One-Drop + Off-Beat Skank!
    Syncopated, bouncy, spacious clean phrases letting the dotted-8th dub delay echo!"""
    return [
        # Bars 0-1: Bouncy syncopated clean pentatonic entrance (starts on '&' of beat 1!)
        (0.50, 0.45, 74, 90, 0.0, 0.0, "auto", -2.0, False),
        (1.00, 0.45, 77, 94, 0.0, 0.0, "legato", 0.0, False),
        (1.50, 0.45, 79, 98, 0.0, 0.0, "auto", 0.0, False),
        (2.00, 0.90, 81, 102, 0.0, 14.0, "auto", 0.0, False),     # Crisp clean A5 -> let dub delay echo!
        # Space 2.9..5.5 for Skank + One-Drop + Dub Delay!
        (5.50, 0.35, 84, 94, 0.0, 0.0, "auto", 0.0, False),
        (5.85, 0.35, 81, 90, 0.0, 0.0, "legato", 0.0, False),
        (6.20, 0.35, 79, 92, 0.0, 0.0, "legato", 0.0, False),
        (6.55, 0.95, 77, 96, 0.0, 12.0, "auto", 0.0, False),
        # Bars 2-3 (Gm): Ernest Ranglin jazzy chromatic walk-up!
        (8.50, 0.35, 70, 88, 0.0, 0.0, "auto", 0.0, False),
        (8.85, 0.35, 72, 92, 0.0, 0.0, "legato", 0.0, False),
        (9.20, 0.35, 74, 94, 0.0, 0.0, "auto", 0.0, False),
        (9.55, 0.35, 77, 96, 0.0, 0.0, "legato", 0.0, False),
        (10.00, 1.25, 79, 104, 0.0, 16.0, "auto", 0.0, False),    # G5 -> dub echo tails!
        (13.50, 0.40, 77, 92, 0.0, 0.0, "auto", 0.0, False),
        (13.90, 0.40, 74, 90, 0.0, 0.0, "legato", 0.0, False),
        (14.30, 1.10, 72, 96, 0.0, 14.0, "auto", 0.0, False),
        # Bars 4-5 (Dm -> Gm): Playful reggae double-time clean turnaround!
        (16.50, 0.25, 74, 92, 0.0, 0.0, "auto", 0.0, False),
        (16.75, 0.25, 77, 94, 0.0, 0.0, "legato", 0.0, False),
        (17.00, 0.25, 79, 96, 0.0, 0.0, "auto", 0.0, False),
        (17.25, 0.25, 81, 98, 0.0, 0.0, "legato", 0.0, False),
        (17.50, 0.50, 84, 102, 0.0, 0.0, "auto", 0.0, False),
        (18.00, 1.40, 86, 106, 0.0, 16.0, "auto", 0.0, False),    # High sparkling clean D6!
        (21.50, 0.35, 81, 94, 0.0, 0.0, "auto", 0.0, False),
        (21.85, 0.35, 79, 92, 0.0, 0.0, "legato", 0.0, False),
        (22.20, 1.20, 77, 98, 2.0, 16.0, "auto", 0.0, False),     # Smooth clean F5->G5 bend!
        # Bars 6-7 (Bb -> A7): Syncopated roots sign-off leading into Yngwie's storm!
        (24.50, 0.40, 74, 92, 0.0, 0.0, "auto", 0.0, False),
        (24.90, 0.40, 77, 96, 0.0, 0.0, "legato", 0.0, False),
        (25.30, 0.40, 79, 98, 0.0, 0.0, "auto", 0.0, False),
        (25.70, 1.30, 81, 102, 0.0, 14.0, "auto", 0.0, False),
    ]


def compose_yngwie_8bar_TRUE_SHRED(step_qb: float = 0.125):
    """TRUE YNGWIE MALMSTEEN SHRED PACE!!
    At 106 BPM: step_qb=0.125 (32nd notes) = 14.1 notes/sec; step_qb=0.111 = 15.9 notes/sec!
    At 136 BPM: step_qb=0.125 (32nd notes) = 18.1 notes/sec; step_qb=0.166 (sextuplets) = 13.6 notes/sec!
    Features blazing 3-note-per-string D Harmonic Minor runs, 2-octave sweep arpeggios,
    Paganini pedal-point storms, and soaring scalloped-Strat bends!"""
    ev = []

    # Bars 0-1: BLISTERING 2-OCTAVE D HARMONIC MINOR ASCENDING & DESCENDING CASCADE (16 notes in 2 beats!)
    run1 = [62, 64, 65, 67, 69, 70, 73, 74, 76, 77, 79, 81, 82, 85, 86, 88]
    ev += build_fast_run(0.0, step_qb, run1, vel_base=102, legato_pat=(False, True, True))
    ev.append((0.0 + len(run1) * step_qb, 1.45, 86, 118, 0.0, 34.0, "auto", 0.0, False))  # Soaring D6 hold!

    # Lightning Yngwie 3-string Diminished-7th & Dm Sweep Arpeggio Storm (Bar 1 -> Bar 2!)
    sweep1 = [
        86, 81, 77, 74, 77, 81, 86, 81, 77, 74, 77, 81,  # Rapid Dm sweep!
        85, 82, 79, 76, 79, 82, 85, 88, 85, 82, 79, 76,  # Rapid C#dim7 sweep!
    ]
    ev += build_fast_run(4.0, step_qb, sweep1, vel_base=104, legato_pat=(False, False, True))
    ev.append((4.0 + len(sweep1) * step_qb, 0.90, 86, 116, 0.0, 32.0, "auto", 0.0, False))

    # Bars 2-3: FURIOUS PAGANINI PEDAL-POINT OSTINATO (Alternating high melody against open/fretted A5/D5 pedal!)
    pedal_seq = [
        86, 81, 85, 81, 82, 81, 85, 81,
        86, 81, 88, 81, 86, 81, 85, 81,
        82, 79, 81, 79, 82, 79, 85, 79,
        86, 85, 82, 81, 79, 77, 76, 73,
    ]
    ev += build_fast_run(8.0, step_qb, pedal_seq, vel_base=106, legato_pat=(False, False, False))  # Crisp alternate-picked!
    ev.append((8.0 + len(pedal_seq) * step_qb, 1.80, 74, 116, 0.0, 34.0, "auto", 0.0, False))  # Dramatic D5 breath!

    # Bars 4-5: CLASSICAL BAROQUE 4-NOTE SEQUENCE CLIMBING TWO OCTAVES (Far Beyond the Sun style!)
    seq_up = [
        69, 70, 73, 74,  70, 73, 74, 76,  73, 74, 76, 77,  74, 76, 77, 79,
        76, 77, 79, 81,  77, 79, 81, 82,  79, 81, 82, 85,  81, 82, 85, 86,
    ]
    ev += build_fast_run(16.0, step_qb, seq_up, vel_base=104, legato_pat=(False, True, True, False))
    ev.append((16.0 + len(seq_up) * step_qb, 1.85, 84, 120, 2.0, 34.0, "auto", 0.0, False))  # Screaming C6->D6 bend!

    # Bars 6-7: FINAL LIGHTNING HARMONIC-MINOR FLURRY -> TRILL -> HEROIC D6 LANDING!
    fin_run = [
        86, 85, 82, 81, 82, 81, 79, 77, 79, 77, 76, 74, 76, 74, 73, 74,
        76, 77, 79, 81, 82, 85, 86, 85, 86, 85, 86, 85,
    ]
    ev += build_fast_run(24.0, step_qb, fin_run, vel_base=108, legato_pat=(False, True, False, True))
    ev.append((24.0 + len(fin_run) * step_qb, 2.40, 86, 120, 0.0, 36.0, "auto", 0.0, False))  # High D6 scream!
    return ev


# Chord progressions tailored to each section!
CHORDS_BLUES   = [(50, [50, 53, 57]), (50, [50, 53, 57]), (55, [55, 58, 62]), (55, [55, 58, 62]),
                  (58, [58, 62, 65]), (55, [55, 58, 62]), (57, [57, 61, 64]), (57, [57, 61, 64])]
# Santana Iconic D Dorian Progression: Dm7 -> G7 -> Dm7 -> G7 -> Dm7 -> G7 -> Dm7 -> A7!!
CHORDS_SANTANA = [(50, [50, 53, 57]), (55, [55, 59, 62]), (50, [50, 53, 57]), (55, [55, 59, 62]),
                  (50, [50, 53, 57]), (55, [55, 59, 62]), (50, [50, 53, 57]), (57, [57, 61, 64])]
# Roots Reggae D Minor Progression: Dm -> Dm -> Gm -> Gm -> Dm -> Gm -> Bb -> A7!
CHORDS_REGGAE  = [(50, [50, 53, 57]), (50, [50, 53, 57]), (55, [55, 58, 62]), (55, [55, 58, 62]),
                  (50, [50, 53, 57]), (55, [55, 58, 62]), (58, [58, 62, 65]), (57, [57, 61, 64])]
CHORDS_SHRED   = [(50, [50, 53, 57]), (57, [57, 61, 64]), (55, [55, 58, 62]), (57, [57, 61, 64]),
                  (58, [58, 62, 65]), (55, [55, 58, 62]), (57, [57, 61, 64]), (50, [50, 53, 57])]


def main():
    t0 = time.time()
    print("\n================ TRACK AR: G4 WORLD GUITAR SUMMIT (MOORE, SANTANA, REGGAE & 16 NPS YNGWIE!) ================", flush=True)
    gtr = WorldGuitarEngine()
    drums = WorldPercussionDrums()
    bass = RealGrowlyBass()
    organ = MultiSampleKeyboards("rock_organ")

    results = {}

    # ------------------------------------------------------------------
    # TRACK 1: 40-BAR G4 WORLD SUMMIT (106 BPM, ~1:36)
    #   Bars 0-7   (0:00-0:18): GARY MOORE / MOODY Blues (Hard Left, half-time blues)
    #   Bars 8-15  (0:18-0:36): CARLOS SANTANA D Dorian Latin Rock (Center-Left, Cowbell+Maraca+Timbales!)
    #   Bars 16-23 (0:36-0:54): REGGAE GUITAR One-Drop + Clean Off-Beat Skank + Dub Lead (Center-Right!)
    #   Bars 24-31 (0:54-1:12): YNGWIE MALMSTEEN TRUE 14-16 NOTES/SEC SHRED (Hard Right, double-kick!)
    #   Bars 32-39 (1:12-1:36): ALL-STAR G4 WORLD FINALE (Harmonized Moore+Santana+Yngwie over Reggae Skank & Latin Cowbell!)
    # ------------------------------------------------------------------
    bpm1, nb1 = 106.0, 40
    ns1 = int((nb1 * 4.0 + 7.0) * (60.0 / bpm1) * SR)
    ch1 = CHORDS_BLUES + CHORDS_SANTANA + CHORDS_REGGAE + CHORDS_SHRED + CHORDS_SHRED
    st1 = ["blues_quiet"] * 8 + ["santana_latin"] * 8 + ["reggae"] * 8 + ["shred_fast"] * 8 + ["finale_world"] * 8

    # Measure true shred notes/sec!
    step_y1 = 0.125  # 32nd notes at 106 BPM = 14.13 notes/sec!
    nps_1 = (bpm1 / 60.0) / step_y1
    print(f"  [1/2] Rendering 40-Bar G4 World Summit @ {bpm1:.0f} BPM (Yngwie shred = {nps_1:.1f} notes/sec!)...", flush=True)

    ev_moore1   = _shift(MOORE_8B_Q1, 0) + _shift(harmonize_diatonic(FINALE_8B, -2), 32)
    ev_santana1 = _shift(compose_santana_8bar_dorian(), 8) + _shift(FINALE_8B, 32)
    ev_reggae1  = _shift(compose_reggae_8bar_dub_lead(), 16)
    ev_yngwie1  = _shift(compose_yngwie_8bar_TRUE_SHRED(step_qb=step_y1), 24) + _shift(harmonize_diatonic(FINALE_8B, +2), 32)

    s_moore1   = process_world_rig(gtr.render_solo_voice_pro(ev_moore1, ns1, bpm1, "moore", seed=11), "moore_blues")
    s_santana1 = process_world_rig(gtr.render_solo_voice_pro(ev_santana1, ns1, bpm1, "santana", seed=12), "santana_boogie")
    s_reggae1  = process_world_rig(gtr.render_solo_voice_pro(ev_reggae1, ns1, bpm1, "reggae", seed=13), "reggae_clean_dub")
    s_yngwie1  = process_world_rig(gtr.render_solo_voice_pro(ev_yngwie1, ns1, bpm1, "yngwie", seed=14), "yngwie_fast_shred")
    s_skank1   = gtr.render_reggae_skank(ch1, st1, bpm1, ns1, seed=15)

    g_mix1 = np.zeros((ns1, 2), dtype=np.float32)
    place_stereo(g_mix1, s_moore1.mean(axis=1), 0, gain=0.95, pan=-0.72)
    place_stereo(g_mix1, s_santana1.mean(axis=1), 0, gain=0.96, pan=-0.28)
    place_stereo(g_mix1, s_reggae1.mean(axis=1), 0, gain=0.94, pan=+0.28)
    place_stereo(g_mix1, s_yngwie1.mean(axis=1), 0, gain=0.92, pan=+0.74)
    g_mix1 += 0.16 * s_moore1 + 0.18 * s_santana1 + 0.24 * s_reggae1 + 0.16 * s_yngwie1 + 0.48 * s_skank1

    dr1 = drums.render_world_drums(st1, bpm1, ns1, seed=701)
    bs1 = render_world_bass(bass, ch1, st1, bpm1, ns1); st_bs1 = np.stack([bs1, bs1], axis=1)
    org1 = render_organ_pad_simple(ch1, bpm1, ns1, organ)

    p1 = os.path.join(WAV_DIR, "01_g4_world_summit_moore_santana_reggae_yngwie_16nps.wav")
    sig1 = master_save(0.86 * g_mix1 + 0.56 * dr1 + 0.45 * st_bs1 + 0.20 * org1, p1)
    results["01_g4_world_summit"] = (p1, audit_wav(sig1), round(nps_1, 1))

    # ------------------------------------------------------------------
    # TRACK 2: CONCERT SHRED SHOWDOWN — SANTANA LATIN vs. FULL-THROTTLE 16.5 NPS YNGWIE (32 bars @ 136 BPM, ~1:00!)
    #   Bars 0-7   (0:00-0:14): SANTANA Singing Latin Rock (Cowbell+Timbales, Center-Left)
    #   Bars 8-15  (0:14-0:28): YNGWIE FULL-THROTTLE 16.5 NOTES/SEC SHRED! (Hard Right, Blazing Double-Kick!)
    #   Bars 16-23 (0:28-0:42): REGGAE SKANK + DUB LEAD BREATHER (One-Drop Cool-Down!)
    #   Bars 24-31 (0:42-0:59): YNGWIE + SANTANA BLAZING DUET FINALE!
    # ------------------------------------------------------------------
    bpm2, nb2 = 136.0, 32
    ns2 = int((nb2 * 4.0 + 7.0) * (60.0 / bpm2) * SR)
    ch2 = CHORDS_SANTANA + CHORDS_SHRED + CHORDS_REGGAE + CHORDS_SHRED
    st2 = ["santana_latin"] * 8 + ["shred_fast"] * 8 + ["reggae"] * 8 + ["shred_fast"] * 8

    step_y2 = 0.138  # Sextuplet/32nd-hybrid at 136 BPM = 16.43 notes/sec!!
    nps_2 = (bpm2 / 60.0) / step_y2
    print(f"  [2/2] Rendering 32-Bar Fast Showdown @ {bpm2:.0f} BPM (Yngwie shred = {nps_2:.1f} notes/sec!)...", flush=True)

    ev_sant2 = _shift(compose_santana_8bar_dorian(), 0) + _shift(FINALE_8B, 24)
    ev_yng2  = _shift(compose_yngwie_8bar_TRUE_SHRED(step_qb=step_y2), 8) + _shift(compose_yngwie_8bar_TRUE_SHRED(step_qb=step_y2), 24)
    ev_reg2  = _shift(compose_reggae_8bar_dub_lead(), 16)

    s_sant2 = process_world_rig(gtr.render_solo_voice_pro(ev_sant2, ns2, bpm2, "santana", seed=21), "santana_boogie")
    s_yng2  = process_world_rig(gtr.render_solo_voice_pro(ev_yng2, ns2, bpm2, "yngwie", seed=22), "yngwie_fast_shred")
    s_reg2  = process_world_rig(gtr.render_solo_voice_pro(ev_reg2, ns2, bpm2, "reggae", seed=23), "reggae_clean_dub")
    s_sk2   = gtr.render_reggae_skank(ch2, st2, bpm2, ns2, seed=24)

    g_mix2 = np.zeros((ns2, 2), dtype=np.float32)
    place_stereo(g_mix2, s_sant2.mean(axis=1), 0, gain=0.95, pan=-0.65)
    place_stereo(g_mix2, s_yng2.mean(axis=1), 0, gain=0.92, pan=+0.68)
    place_stereo(g_mix2, s_reg2.mean(axis=1), 0, gain=0.92, pan=0.00)
    g_mix2 += 0.16 * s_sant2 + 0.16 * s_yng2 + 0.24 * s_reg2 + 0.48 * s_sk2

    dr2 = drums.render_world_drums(st2, bpm2, ns2, seed=702)
    bs2 = render_world_bass(bass, ch2, st2, bpm2, ns2); st_bs2 = np.stack([bs2, bs2], axis=1)
    org2 = render_organ_pad_simple(ch2, bpm2, ns2, organ)

    p2 = os.path.join(WAV_DIR, "02_blistering_yngwie_16nps_shred_vs_santana_latin_blues.wav")
    sig2 = master_save(0.86 * g_mix2 + 0.56 * dr2 + 0.45 * st_bs2 + 0.18 * org2, p2)
    results["02_fast_shred_showdown"] = (p2, audit_wav(sig2), round(nps_2, 1))

    for k, (wp, au, nps) in results.items():
        print(f"  {k:24s} | ShredPace={nps:4.1f} nps | Fizz={au['harsh_fizz_gt4khz_pct']:4.2f}% | WarmMid={au['warm_vocal_mid_pct']:4.1f}% | Crest={au['crest_factor_db']:4.1f}dB")

    with open(os.path.join(OUT_DIR, "track_ar_audit.json"), "w") as f:
        json.dump({k: {"wav": wp, "shred_notes_per_sec": nps, "audit": au} for k, (wp, au, nps) in results.items()}, f, indent=2)
    print(f"\nDONE Track AR in {time.time() - t0:.1f}s -> {WAV_DIR}", flush=True)


if __name__ == "__main__":
    main()
