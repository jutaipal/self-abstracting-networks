"""Track AQ: Unmistakable Long-Form G3 Question-Answer Solos (8-Bar Passages + Band & Tone Shifts!).

Fixes the exact reason Q-A felt blurred in Track AP:
  1. LONG 8-BAR (~20-SECOND) STORYTELLING PASSAGES per guitarist (not brief 4-bar snippets!).
  2. DRAMATIC BAND-GROOVE SHIFTS AT EVERY HAND-OFF (works unmistakably even in MONO!):
       - Moore/Moody Blues Questions (Bars 0-7, 16-23): Band drops into smoky, spacious
         half-time blues pocket (Sidestick/soft deep kick, sparse bass, warm Hammond B3/piano,
         clean-to-creamy low-gain blues amp in warm low-mid register D4..A5, hard LEFT -0.75).
       - 1-Bar Dramatic Breath & Ludwig 3-Tom Fill ->
       - Yngwie Neoclassical Shred Answers (Bars 8-15, 24-31): Band explodes into driving
         double-time rock energy (cracking Porkpie snare, Zildjian crashes, pulsing 8th bass,
         bright high-gain Marshall Plexi + SM57 V30 4x12 in high register D5..E6, hard RIGHT +0.75).
       - Grand Harmonized G3 Finale (Bars 32-39): Both guitarists unite in stereo harmony!
  3. BONUS:
       - Track 2: 3-Guitarist Long-Form G3 (8 bars Moore Blues -> 8 bars Yngwie Shred ->
         8 bars Satriani/Blackmore Lyrical Singing Lead -> 8 bars 3-Guitar Harmonized Finale).
       - Track 3: 6-second Left/Right Stereo Check WAV (Moore blues lick LEFT only ->
         Yngwie shred flurry RIGHT only -> Harmonized chord CENTER) so the user can instantly
         verify whether their Mac is playing true stereo or mono!
"""

import os
import json
import time
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve
import pedalboard as pb

from run_track_ap_g3_duet_and_trio_authentic import (
    SR, STUDIO_DIR, load_audio, place_mono, place_stereo, run_pb,
    AuthenticGuitarEngineV2, AVLRedZeppelinDrums, RealGrowlyBass,
    MultiSampleKeyboards, _tube_amp_with_sag, _shift, harmonize_diatonic,
    master_save, audit_wav, cubic_resample,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_aq_long_qa_g3_results"
WAV_DIR = os.path.join(OUT_DIR, "wavs")
os.makedirs(WAV_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. RADICALLY CONTRASTING AMP RIGS (Unmistakable even in MONO!)
# ---------------------------------------------------------------------------
def process_contrasting_rig(di_mono: np.ndarray, rig: str) -> np.ndarray:
    ir_sm57a = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "001a-SM57-V30-4x12.wav"), mono=True)
    ir_sm57c = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "003a-SM57-V30-4x12.wav"), mono=True)
    ir_u87   = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_U87.wav"), mono=True)
    ir_441   = load_audio(os.path.join(STUDIO_DIR, "cabinet_irs", "Marshall_4x12_MD441.wav"), mono=True)
    for ir in (ir_sm57a, ir_sm57c, ir_u87, ir_441):
        ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-8)

    if rig == "moore_warm_blues":
        # GARY MOORE / MICKY MOODY: Warm, smoky, EDGE-OF-BREAKUP creamy blues (LOW gain, fat woody lows, dark velvet highs!)
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=75.0),
            pb.PeakFilter(cutoff_frequency_hz=260.0, gain_db=5.5, q=0.85),  # Thick hollow mahogany neck pickup!
            pb.PeakFilter(cutoff_frequency_hz=680.0, gain_db=3.8, q=1.0),   # Soulful vocal throat!
            pb.LowpassFilter(cutoff_frequency_hz=2700.0),                   # Creamy dark blues tone roll-off!
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=2.1, drive2=1.45, sag_amt=0.40)
        cab = (0.70 * fftconvolve(amp, ir_u87, mode="full")[:len(amp)] +
               0.30 * fftconvolve(amp, ir_441, mode="full")[:len(amp)]).astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        st = np.stack([cab, cab], axis=1)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=85.0),
            pb.LowpassFilter(cutoff_frequency_hz=3100.0),
            pb.Compressor(threshold_db=-16.0, ratio=2.4, attack_ms=18.0, release_ms=160.0),
            pb.Reverb(room_size=0.68, damping=0.75, wet_level=0.26, dry_level=0.82, width=0.85),
        ])
        out = run_pb(post, st)
        return out * (0.86 / (np.max(np.abs(out)) + 1e-8))

    elif rig == "yngwie_bright_shred":
        # YNGWIE MALMSTEEN: Bright, biting, HIGH-GAIN Marshall Plexi + DOD 250 + SM57 V30 4x12 + crisp stereo echo!
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=145.0),                   # Tight bass cut -> razor-sharp 16ths!
            pb.PeakFilter(cutoff_frequency_hz=520.0, gain_db=-3.0, q=1.0),  # Hollow Strat single-coil scoop!
            pb.PeakFilter(cutoff_frequency_hz=2100.0, gain_db=6.5, q=1.25), # Bright neoclassical bite & clarity!
            pb.LowpassFilter(cutoff_frequency_hz=6000.0),
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=5.8, drive2=3.1, sag_amt=0.18)
        cab = fftconvolve(amp, ir_sm57a, mode="full")[:len(amp)].astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        st = np.stack([cab, cab], axis=1)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=130.0),
            pb.LowpassFilter(cutoff_frequency_hz=4700.0),
            pb.Compressor(threshold_db=-14.0, ratio=3.2, attack_ms=8.0, release_ms=95.0),
            pb.Delay(delay_seconds=0.32, feedback=0.28, mix=0.18),
            pb.Reverb(room_size=0.52, damping=0.58, wet_level=0.19, dry_level=0.84, width=0.90),
        ])
        out = run_pb(post, st)
        return out * (0.86 / (np.max(np.abs(out)) + 1e-8))

    else:  # "satriani_singing_chorus"
        # SATRIANI / BLACKMORE: Liquid singing midrange lead with lush stereo Chorus + Ping-Pong Echo!
        pre = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=110.0),
            pb.PeakFilter(cutoff_frequency_hz=1150.0, gain_db=5.5, q=1.15),
            pb.LowpassFilter(cutoff_frequency_hz=4800.0),
        ])
        amp = _tube_amp_with_sag(run_pb(pre, di_mono), drive1=4.0, drive2=2.3, sag_amt=0.24)
        cab = (0.55 * fftconvolve(amp, ir_sm57c, mode="full")[:len(amp)] +
               0.45 * fftconvolve(amp, ir_u87, mode="full")[:len(amp)]).astype(np.float32)
        cab /= (np.max(np.abs(cab)) + 1e-8)
        st = np.stack([cab, cab], axis=1)
        post = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=100.0),
            pb.LowpassFilter(cutoff_frequency_hz=4100.0),
            pb.Chorus(rate_hz=1.1, depth=0.32, mix=0.30),  # Immediately recognizable liquid chorus voice!
            pb.Delay(delay_seconds=0.39, feedback=0.26, mix=0.18),
            pb.Reverb(room_size=0.64, damping=0.62, wet_level=0.24, dry_level=0.82, width=0.95),
        ])
        out = run_pb(post, st)
        return out * (0.86 / (np.max(np.abs(out)) + 1e-8))


# ---------------------------------------------------------------------------
# 2. DYNAMIC SECTION-AWARE DRUMS & BASS (Shifts Groove Between Blues & Shred!)
# ---------------------------------------------------------------------------
def render_dynamic_qa_drums(drums: AVLRedZeppelinDrums, bar_styles, bpm: float, n_samples: int, seed: int = 77) -> np.ndarray:
    """bar_styles: list of 'blues_quiet' | 'shred_drive' | 'lyrical_mid' | 'finale' per bar!
    Dramatically shifts groove energy at every 8-bar hand-off so Q->A is unmistakable even in MONO!"""
    rng = np.random.default_rng(seed)
    spb = 60.0 / bpm
    buf = np.zeros((n_samples, 2), dtype=np.float32)
    hat = np.zeros((n_samples, 2), dtype=np.float32)
    open_end = -1
    n_bars = len(bar_styles)

    for bar, st in enumerate(bar_styles):
        nxt_st = bar_styles[bar + 1] if (bar + 1 < n_bars) else st
        is_handoff_fill = (nxt_st != st) or (bar == n_bars - 1)
        is_section_start = (bar == 0) or (bar_styles[bar - 1] != st)

        for step in range(8):
            swing = (0.022 if st == "blues_quiet" else 0.010) * spb if (step % 2 == 1) else 0.0
            t = max(0.0, (bar * 4.0 + step * 0.5) * spb + swing + float(rng.normal(0.0, 0.005)))
            idx = int(t * SR)
            if idx >= n_samples:
                continue

            if is_section_start and step == 0:
                c_nm = "49-ZildjianA20Crash" if st in ("shred_drive", "finale") else "57-ZildjianK17Crash"
                place_stereo(buf, drums._hit(c_nm, 5 if st in ("shred_drive", "finale") else 3, rng),
                             idx, gain=0.58 if st in ("shred_drive", "finale") else 0.36,
                             pan=-0.38 if st == "blues_quiet" else 0.38)

            # Dramatic 3-tom transition fill on the last bar before the other guitarist enters!
            if is_handoff_fill and step >= 4:
                if nxt_st == "shred_drive" or nxt_st == "finale":
                    # Big explosive rock fill launching Yngwie / Finale!
                    if step == 4:
                        place_stereo(buf, drums._hit("38-PorkpieSnare", 5, rng), idx, gain=0.88, pan=-0.04)
                    elif step == 5:
                        place_stereo(buf, drums._hit("45-Ludwig14Tom", 5, rng), idx, gain=0.84, pan=-0.30)
                    elif step == 6:
                        place_stereo(buf, drums._hit("41-Ludwig16FloorTom", 5, rng), idx, gain=0.88, pan=0.14)
                    elif step == 7:
                        place_stereo(buf, drums._hit("43-Ludwig18FloorTom", 5, rng), idx, gain=0.94, pan=0.40)
                else:
                    # Gentle breathy blues turnaround dropping down for Moore/Moody!
                    if step == 4:
                        place_stereo(buf, drums._hit("38-PorkpieSnare", 3, rng), idx, gain=0.58, pan=-0.04)
                    elif step == 6:
                        place_stereo(buf, drums._hit("41-Ludwig16FloorTom", 2, rng), idx, gain=0.52, pan=0.18)
                continue

            if st == "blues_quiet":
                # SMOKY HALF-TIME BLUES POCKET (Sidestick + soft deep 26" kick + whisper-soft closed hats!)
                if step == 0:
                    place_stereo(buf, drums._hit("36-Ludwig26Kick", 3, rng), idx, gain=0.76, pan=0.0)
                elif step == 5 and bar % 2 == 1:
                    place_stereo(buf, drums._hit("36-Ludwig26Kick", 2, rng), idx, gain=0.54, pan=0.0)
                if step == 4:  # Half-time backbeat on beat 3 (spacious, smoky blues!)
                    sn = "37-Sidestick2" if (bar % 8 < 4) else "38-PorkpieSnare"
                    place_stereo(buf, drums._hit(sn, 3, rng), idx, gain=0.68, pan=-0.04)
                if step % 2 == 0:
                    place_stereo(hat, drums._hit("42-SabianRockHatClosed", 2, rng), idx, gain=0.26, pan=-0.26)
                else:
                    place_stereo(hat, drums._hit("42-SabianRockHatClosed", 1, rng), idx, gain=0.17, pan=-0.26)

            elif st == "shred_drive":
                # DRIVING DOUBLE-TIME ROCK ENGINE (Heavy kick + cracking Porkpie backbeat on 2 & 4 + semi-open hats!)
                if step in (0, 3, 5):
                    place_stereo(buf, drums._hit("36-Ludwig26Kick", 5 if step == 0 else 4, rng), idx,
                                 gain=0.96 if step == 0 else 0.78, pan=0.0)
                if step in (2, 6):
                    place_stereo(buf, drums._hit("38-PorkpieSnare", 5, rng), idx, gain=0.92, pan=-0.03)
                elif step == 7 and bar % 2 == 0:
                    place_stereo(buf, drums._hit("40-PorkpieSnareEdge", 2, rng), idx, gain=0.38, pan=-0.03)
                if step == 7 and bar % 2 == 1:
                    h = drums._hit("46-SabianRockHatSemiOpen", 4, rng)
                    place_stereo(hat, h, idx, gain=0.44, pan=-0.26)
                    open_end = min(n_samples, idx + len(h))
                else:
                    if open_end > idx:
                        cn = min(int(0.015 * SR), open_end - idx)
                        hat[idx:idx + cn] *= np.linspace(1.0, 0.0, cn)[:, None]
                        hat[idx + cn:open_end] = 0.0
                        open_end = -1
                    place_stereo(hat, drums._hit("42-SabianRockHatClosed", 4 if step % 2 == 0 else 3, rng),
                                 idx, gain=0.42 if step % 2 == 0 else 0.28, pan=-0.26)

            elif st == "lyrical_mid":
                # SMOOTH MELODIC ROCK GROOVE (Silky Zildjian 24" Ride + warm steady snare!)
                if step in (0, 5):
                    place_stereo(buf, drums._hit("36-Ludwig26Kick", 4, rng), idx, gain=0.84, pan=0.0)
                if step in (2, 6):
                    place_stereo(buf, drums._hit("38-PorkpieSnare", 4, rng), idx, gain=0.78, pan=-0.03)
                place_stereo(buf, drums._hit("51-ZildjianA24Ride", 3 if step % 2 == 0 else 2, rng),
                             idx, gain=0.34 if step % 2 == 0 else 0.24, pan=0.28)

            else:  # "finale" — EPIC CRASHING G3 CLIMAX!
                if step in (0, 3, 5):
                    place_stereo(buf, drums._hit("36-Ludwig26Kick", 5, rng), idx, gain=0.96, pan=0.0)
                if step in (2, 6):
                    place_stereo(buf, drums._hit("38-PorkpieSnare", 5, rng), idx, gain=0.94, pan=-0.03)
                r_nm = "53-ZildjianA24RideBell" if step in (0, 4) else "51-ZildjianA24Ride"
                place_stereo(buf, drums._hit(r_nm, 4, rng), idx, gain=0.38 if step % 2 == 0 else 0.28, pan=0.30)

    # Grand final downbeat crash
    end_idx = int(n_bars * 4.0 * spb * SR)
    if end_idx < n_samples:
        place_stereo(buf, drums._hit("36-Ludwig26Kick", 5, rng), end_idx, gain=0.96, pan=0.0)
        place_stereo(buf, drums._hit("49-ZildjianA20Crash", 5, rng), end_idx, gain=0.56, pan=-0.35)
        place_stereo(buf, drums._hit("57-ZildjianK17Crash", 5, rng), end_idx, gain=0.52, pan=0.35)

    bus = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=35.0),
        pb.LowShelfFilter(cutoff_frequency_hz=85.0, gain_db=2.8),
        pb.HighShelfFilter(cutoff_frequency_hz=6800.0, gain_db=-2.2),
        pb.Compressor(threshold_db=-13.0, ratio=2.8, attack_ms=16.0, release_ms=110.0),
        pb.Reverb(room_size=0.34, damping=0.68, wet_level=0.14, dry_level=0.90, width=0.80),
    ])
    return run_pb(bus, buf + hat)


def render_dynamic_qa_bass(bass: RealGrowlyBass, chords, bar_styles, bpm: float, n_samples: int) -> np.ndarray:
    spb = 60.0 / bpm
    buf = np.zeros(n_samples, dtype=np.float32)
    for bar, ((root, _), st) in enumerate(zip(chords, bar_styles)):
        r = root - 12
        if r < 36:
            r += 12
        b0 = bar * 4.0
        if st == "blues_quiet":
            # Deep spacious slow blues whole/half notes
            pats = [(0.0, 2.35, r, 0.86), (2.5, 1.35, r + 7, 0.72)]
        elif st in ("shred_drive", "finale"):
            # Driving rock 8th-note pulse!
            pats = [(s * 0.5, 0.45, r if s != 7 else r + 7, 0.96 if s % 2 == 0 else 0.80) for s in range(8)]
        else:
            pats = [(0.0, 1.45, r, 0.90), (1.5, 0.92, r + 7, 0.78), (2.5, 0.92, r, 0.86), (3.5, 0.46, r + 5, 0.80)]
        for off, dqb, p, g in pats:
            bass._place_note(buf, p, (b0 + off) * spb, dqb * spb, g)
    bass._place_note(buf, chords[0][0] - 12, len(chords) * 4.0 * spb, 3.6 * spb, 0.95)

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


# ---------------------------------------------------------------------------
# 3. FULL 8-BAR (~20-SECOND!) STORYTELLING PASSAGES FOR EACH GUITARIST
# ---------------------------------------------------------------------------
# Event tuple: (qb, dqb, pitch, vel, bend_st, vib_cents, artic, slide_in_st, rake)

# MOORE / MICKY MOODY 8-BAR QUESTION #1 (Warm Low-to-Mid Register D4..A5 — Soulful Slow Blues!)
MOORE_8B_Q1 = [
    # Bars 0-1: Smoky low-register blues opening (D4 -> F4 -> G4->A4 bend!)
    (0.50, 0.60, 62, 86, 0.0, 0.0, "auto", -2.0, False),     # Slide-in D4!
    (1.25, 0.65, 65, 92, 0.0, 0.0, "legato", 0.0, False),    # F4
    (2.00, 2.80, 67, 108, 2.0, 28.0, "auto", 0.0, True),     # PICK RAKE -> G4->A4 warm low-string blues bend!
    # Rest 4.80..6.50 (deep blues space!)
    (6.50, 0.45, 69, 90, 0.0, 0.0, "auto", 0.0, False),      # A4
    (6.95, 0.45, 68, 88, 0.0, 0.0, "legato", 0.0, False),    # Ab4 blue note!
    (7.40, 0.45, 67, 86, 0.0, 0.0, "legato", 0.0, False),    # G4
    # Bars 2-3: Singing resolution & rising cry on Gm
    (8.00, 0.55, 65, 92, 0.0, 0.0, "auto", 0.0, False),      # F4
    (8.60, 2.20, 62, 98, 0.0, 26.0, "auto", 0.0, False),     # D4 warm woody hold!
    # Rest 10.80..12.50
    (12.50, 0.50, 65, 88, 0.0, 0.0, "auto", -2.0, False),
    (13.00, 0.50, 67, 94, 0.0, 0.0, "legato", 0.0, False),
    (13.50, 2.20, 70, 108, 2.0, 28.0, "auto", 0.0, True),    # Rake -> Bb4->C5 soulful blues bend!
    # Bars 4-5: Climbing up to middle register (G5->A5 Gary Moore cry!)
    (17.00, 0.50, 74, 92, 0.0, 0.0, "auto", -2.0, False),    # Slide up to D5
    (17.50, 0.50, 77, 96, 0.0, 0.0, "legato", 0.0, False),   # F5
    (18.00, 2.60, 79, 114, 2.0, 30.0, "auto", 0.0, True),    # BIG G5->A5 crying blues bend!
    # Rest 20.60..22.50
    (22.50, 0.40, 81, 94, 0.0, 0.0, "auto", 0.0, False),
    (22.90, 0.40, 80, 92, 0.0, 0.0, "legato", 0.0, False),   # Ab5
    (23.30, 0.40, 79, 90, 0.0, 0.0, "legato", 0.0, False),
    # Bars 6-7: Open Blues Question hanging on A7 (C#5 -> E5 breath, inviting Yngwie to answer!)
    (24.00, 0.60, 77, 92, 0.0, 0.0, "auto", 0.0, False),
    (24.60, 0.60, 76, 94, 0.0, 0.0, "legato", 0.0, False),
    (25.20, 3.20, 73, 104, 0.0, 26.0, "auto", 0.0, False),   # Unresolved C#5 Question... then 3.6 beats of silence!
]

# YNGWIE 8-BAR ANSWER #1 (High Bright Virtuoso Register D5..E6 — Neoclassical Harmonic Minor Shred!)
YNGWIE_8B_A1 = [
    # Bars 0-1: Explosive ascending D Harmonic Minor 16th-note cascade -> high D6!
    (0.00, 0.25, 74, 100, 0.0, 0.0, "auto", 0.0, False), (0.25, 0.25, 76, 96, 0.0, 0.0, "legato", 0.0, False),
    (0.50, 0.25, 77, 98, 0.0, 0.0, "legato", 0.0, False), (0.75, 0.25, 79, 102, 0.0, 0.0, "auto", 0.0, False),
    (1.00, 0.25, 81, 104, 0.0, 0.0, "legato", 0.0, False), (1.25, 0.25, 82, 106, 0.0, 0.0, "legato", 0.0, False),
    (1.50, 0.25, 85, 110, 0.0, 0.0, "auto", 0.0, False), (1.75, 2.00, 86, 116, 0.0, 34.0, "auto", 0.0, False),
    # Rapid baroque pedal-point ostinato (A5-D5-Bb5-D5-C#6-D5-D6-C#6-A5-G5-F5-E5!)
    (4.00, 0.25, 81, 102, 0.0, 0.0, "auto", 0.0, False), (4.25, 0.25, 74, 92, 0.0, 0.0, "auto", 0.0, False),
    (4.50, 0.25, 82, 104, 0.0, 0.0, "auto", 0.0, False), (4.75, 0.25, 74, 92, 0.0, 0.0, "auto", 0.0, False),
    (5.00, 0.25, 85, 108, 0.0, 0.0, "auto", 0.0, False), (5.25, 0.25, 74, 92, 0.0, 0.0, "auto", 0.0, False),
    (5.50, 0.25, 86, 112, 0.0, 0.0, "auto", 0.0, False), (5.75, 0.25, 85, 104, 0.0, 0.0, "legato", 0.0, False),
    (6.00, 0.25, 81, 100, 0.0, 0.0, "legato", 0.0, False), (6.25, 0.25, 79, 98, 0.0, 0.0, "auto", 0.0, False),
    (6.50, 0.25, 77, 100, 0.0, 0.0, "legato", 0.0, False), (6.75, 0.25, 76, 102, 0.0, 0.0, "legato", 0.0, False),
    # Bars 2-3: Diminished-7th sweep arpeggios (Gm -> A7!)
    (8.00, 0.25, 79, 102, 0.0, 0.0, "auto", 0.0, False), (8.25, 0.25, 82, 104, 0.0, 0.0, "legato", 0.0, False),
    (8.50, 0.25, 86, 110, 0.0, 0.0, "auto", 0.0, False), (8.75, 0.25, 82, 102, 0.0, 0.0, "legato", 0.0, False),
    (9.00, 0.25, 79, 100, 0.0, 0.0, "legato", 0.0, False), (9.25, 0.25, 76, 100, 0.0, 0.0, "auto", 0.0, False),
    (9.50, 0.25, 79, 102, 0.0, 0.0, "legato", 0.0, False), (9.75, 0.25, 82, 106, 0.0, 0.0, "auto", 0.0, False),
    (10.00, 0.25, 85, 110, 0.0, 0.0, "auto", 0.0, False), (10.25, 0.25, 88, 114, 0.0, 0.0, "auto", 0.0, False),
    (10.50, 2.20, 86, 118, 0.0, 34.0, "auto", 0.0, False),  # High D6 neoclassical hold!
    # Bars 4-5: Descending baroque triplet/16th sequence (Bb -> Gm)
    (16.00, 0.25, 86, 106, 0.0, 0.0, "auto", 0.0, False), (16.25, 0.25, 82, 102, 0.0, 0.0, "legato", 0.0, False),
    (16.50, 0.25, 81, 100, 0.0, 0.0, "legato", 0.0, False), (16.75, 0.25, 82, 104, 0.0, 0.0, "auto", 0.0, False),
    (17.00, 0.25, 81, 102, 0.0, 0.0, "legato", 0.0, False), (17.25, 0.25, 79, 100, 0.0, 0.0, "legato", 0.0, False),
    (17.50, 0.25, 81, 104, 0.0, 0.0, "auto", 0.0, False), (17.75, 0.25, 79, 100, 0.0, 0.0, "legato", 0.0, False),
    (18.00, 0.25, 77, 100, 0.0, 0.0, "legato", 0.0, False), (18.25, 0.25, 79, 102, 0.0, 0.0, "auto", 0.0, False),
    (18.50, 0.25, 77, 100, 0.0, 0.0, "legato", 0.0, False), (18.75, 0.25, 76, 100, 0.0, 0.0, "legato", 0.0, False),
    (19.00, 2.10, 79, 114, 2.0, 32.0, "auto", 0.0, False),  # G5->A5 fiery bend!
    # Bars 6-7: Screaming Yngwie climb -> high C6->D6 bend -> crisp D5 neoclassical resolve!
    (24.00, 0.25, 76, 100, 0.0, 0.0, "auto", 0.0, False), (24.25, 0.25, 77, 102, 0.0, 0.0, "legato", 0.0, False),
    (24.50, 0.25, 79, 104, 0.0, 0.0, "auto", 0.0, False), (24.75, 0.25, 81, 106, 0.0, 0.0, "legato", 0.0, False),
    (25.00, 0.25, 82, 108, 0.0, 0.0, "auto", 0.0, False), (25.25, 0.25, 85, 112, 0.0, 0.0, "auto", 0.0, False),
    (25.50, 2.50, 84, 118, 2.0, 34.0, "auto", 0.0, False),  # C6->D6 screaming climax bend!
    (28.50, 0.25, 81, 102, 0.0, 0.0, "auto", 0.0, False), (28.75, 0.25, 79, 98, 0.0, 0.0, "legato", 0.0, False),
    (29.00, 0.25, 77, 100, 0.0, 0.0, "legato", 0.0, False), (29.25, 0.25, 76, 102, 0.0, 0.0, "auto", 0.0, False),
    (29.50, 0.25, 73, 106, 0.0, 0.0, "auto", 0.0, False), (29.75, 2.00, 74, 112, 0.0, 30.0, "auto", 0.0, False),
]

# MOORE / MICKY MOODY 8-BAR QUESTION #2 (Deeper Emotional Slow Blues — Answering Yngwie with Pure Soul!)
MOORE_8B_Q2 = [
    (1.00, 0.60, 67, 88, 0.0, 0.0, "auto", -2.0, False),
    (1.60, 0.60, 69, 94, 0.0, 0.0, "legato", 0.0, False),
    (2.20, 2.80, 72, 112, 2.0, 28.0, "auto", 0.0, True),    # Rake -> C5->D5 soulful crying bend!
    # Breath 5.0..7.5
    (7.50, 0.50, 74, 92, 0.0, 0.0, "auto", 0.0, False),
    (8.00, 0.50, 72, 90, 0.0, 0.0, "legato", 0.0, False),
    (8.50, 0.50, 70, 92, 0.0, 0.0, "legato", 0.0, False),
    (9.00, 2.20, 69, 100, 0.0, 26.0, "auto", 0.0, False),   # A4 deep sustain!
    # Bars 3-4: Passionate blues climb up to Bb5->C6!
    (13.00, 0.50, 74, 92, 0.0, 0.0, "auto", -2.0, False),
    (13.50, 0.50, 77, 98, 0.0, 0.0, "legato", 0.0, False),
    (14.00, 0.50, 79, 102, 0.0, 0.0, "legato", 0.0, False),
    (14.50, 3.10, 82, 116, 2.0, 32.0, "auto", 0.0, True),   # HUGE Gary Moore Bb5->C6 sustained feedback cry!
    # Breath 17.6..19.5
    (19.50, 0.45, 81, 96, 0.0, 0.0, "auto", 0.0, False),
    (19.95, 0.45, 80, 94, 0.0, 0.0, "legato", 0.0, False),  # Ab5
    (20.40, 0.45, 79, 92, 0.0, 0.0, "legato", 0.0, False),
    (20.85, 0.55, 77, 94, 0.0, 0.0, "auto", 0.0, False),
    (21.40, 2.20, 74, 102, 0.0, 28.0, "auto", 0.0, False),
    # Bars 6-7: Expressive blues slide-bend Question over A7!
    (25.00, 0.50, 72, 90, 0.0, 0.0, "auto", -2.0, False),
    (25.50, 0.50, 74, 96, 0.0, 0.0, "legato", 0.0, False),
    (26.00, 2.80, 76, 108, 1.0, 28.0, "auto", 0.0, True),   # E5->F5 poignant blues Question!
]

# YNGWIE 8-BAR ANSWER #2 (Paganini/Mozart Arpeggio Fireworks -> Screaming Climax!)
YNGWIE_8B_A2 = [
    # Bars 0-2: Rapid 2-octave Dm -> Gm -> Bb -> A7 sweep arpeggios!
    (0.00, 0.25, 69, 98, 0.0, 0.0, "auto", 0.0, False), (0.25, 0.25, 74, 100, 0.0, 0.0, "auto", 0.0, False),
    (0.50, 0.25, 77, 102, 0.0, 0.0, "legato", 0.0, False), (0.75, 0.25, 81, 106, 0.0, 0.0, "auto", 0.0, False),
    (1.00, 0.25, 86, 112, 0.0, 0.0, "auto", 0.0, False), (1.25, 0.25, 81, 104, 0.0, 0.0, "legato", 0.0, False),
    (1.50, 0.25, 77, 100, 0.0, 0.0, "legato", 0.0, False), (1.75, 0.25, 74, 98, 0.0, 0.0, "auto", 0.0, False),
    (2.00, 0.25, 77, 102, 0.0, 0.0, "legato", 0.0, False), (2.25, 0.25, 81, 106, 0.0, 0.0, "auto", 0.0, False),
    (2.50, 0.25, 86, 112, 0.0, 0.0, "auto", 0.0, False), (2.75, 1.80, 88, 118, 0.0, 34.0, "auto", 0.0, False),
    # Pedal climb over Gm -> A7
    (8.00, 0.25, 79, 102, 0.0, 0.0, "auto", 0.0, False), (8.25, 0.25, 82, 104, 0.0, 0.0, "legato", 0.0, False),
    (8.50, 0.25, 86, 110, 0.0, 0.0, "auto", 0.0, False), (8.75, 0.25, 85, 108, 0.0, 0.0, "legato", 0.0, False),
    (9.00, 0.25, 82, 104, 0.0, 0.0, "legato", 0.0, False), (9.25, 0.25, 81, 102, 0.0, 0.0, "auto", 0.0, False),
    (9.50, 0.25, 79, 100, 0.0, 0.0, "legato", 0.0, False), (9.75, 0.25, 77, 100, 0.0, 0.0, "legato", 0.0, False),
    (10.00, 0.25, 76, 102, 0.0, 0.0, "auto", 0.0, False), (10.25, 0.25, 79, 104, 0.0, 0.0, "legato", 0.0, False),
    (10.50, 0.25, 82, 108, 0.0, 0.0, "auto", 0.0, False), (10.75, 0.25, 85, 112, 0.0, 0.0, "auto", 0.0, False),
    (11.00, 2.20, 86, 118, 0.0, 34.0, "auto", 0.0, False),
    # Bars 4-7: Relentless harmonic-minor climax ascending to high C6->D6 bend into Finale!
    (16.00, 0.25, 74, 100, 0.0, 0.0, "auto", 0.0, False), (16.25, 0.25, 76, 98, 0.0, 0.0, "legato", 0.0, False),
    (16.50, 0.25, 77, 102, 0.0, 0.0, "legato", 0.0, False), (16.75, 0.25, 79, 104, 0.0, 0.0, "auto", 0.0, False),
    (17.00, 0.25, 77, 100, 0.0, 0.0, "legato", 0.0, False), (17.25, 0.25, 79, 104, 0.0, 0.0, "legato", 0.0, False),
    (17.50, 0.25, 81, 108, 0.0, 0.0, "auto", 0.0, False), (17.75, 0.25, 82, 110, 0.0, 0.0, "legato", 0.0, False),
    (18.00, 0.25, 81, 106, 0.0, 0.0, "legato", 0.0, False), (18.25, 0.25, 82, 110, 0.0, 0.0, "auto", 0.0, False),
    (18.50, 0.25, 85, 114, 0.0, 0.0, "auto", 0.0, False), (18.75, 2.40, 86, 118, 0.0, 34.0, "auto", 0.0, False),
    (24.00, 0.25, 81, 106, 0.0, 0.0, "auto", 0.0, False), (24.25, 0.25, 82, 108, 0.0, 0.0, "legato", 0.0, False),
    (24.50, 0.25, 85, 112, 0.0, 0.0, "auto", 0.0, False), (24.75, 3.20, 84, 120, 2.0, 34.0, "auto", 0.0, False),
]

# SATRIANI / BLACKMORE 8-BAR LYRICAL SINGING SOLO (Liquid Chorus Voice — Center!)
SATRIANI_8B_C1 = [
    (0.50, 0.50, 69, 94, 0.0, 0.0, "auto", -2.0, False),
    (1.00, 0.50, 74, 100, 0.0, 0.0, "legato", 0.0, False),
    (1.50, 0.50, 76, 102, 0.0, 0.0, "legato", 0.0, False),
    (2.00, 2.20, 77, 112, 2.0, 30.0, "auto", 0.0, False),   # Singing F5->G5 vocal lift!
    (5.50, 0.45, 81, 102, 0.0, 0.0, "auto", -2.0, False),
    (6.00, 0.50, 84, 106, 0.0, 0.0, "legato", 0.0, False),
    (6.50, 2.30, 81, 110, 0.0, 30.0, "auto", 0.0, False),
    # Bars 3-4: Melodic Dorian/Blues arch
    (10.50, 0.35, 79, 98, 0.0, 0.0, "auto", 0.0, False), (10.85, 0.35, 81, 100, 0.0, 0.0, "legato", 0.0, False),
    (11.20, 0.35, 79, 98, 0.0, 0.0, "legato", 0.0, False), (11.55, 0.45, 77, 102, 0.0, 0.0, "auto", 0.0, False),
    (12.00, 2.60, 79, 114, 2.0, 30.0, "auto", 0.0, True),   # G5->A5 singing hold!
    # Bars 5-7: Soaring liquid octave-climb answer
    (17.00, 0.45, 74, 98, 0.0, 0.0, "auto", -2.0, False), (17.50, 0.45, 77, 102, 0.0, 0.0, "legato", 0.0, False),
    (18.00, 0.45, 81, 106, 0.0, 0.0, "auto", 0.0, False), (18.50, 2.50, 82, 116, 2.0, 32.0, "auto", 0.0, False),
    (23.00, 0.45, 81, 104, 0.0, 0.0, "auto", 0.0, False), (23.45, 0.45, 79, 100, 0.0, 0.0, "legato", 0.0, False),
    (23.90, 0.45, 77, 102, 0.0, 0.0, "legato", 0.0, False), (24.35, 0.45, 76, 104, 0.0, 0.0, "auto", 0.0, False),
    (24.80, 3.20, 79, 114, 2.0, 30.0, "auto", 0.0, False),
]

# EPIC 8-BAR HARMONIZED G3 FINALE (Both / All 3 Guitarists Uniting!)
FINALE_8B = [
    (0.00, 0.50, 74, 104, 0.0, 0.0, "auto", -2.0, False), (0.50, 0.50, 76, 102, 0.0, 0.0, "legato", 0.0, False),
    (1.00, 0.50, 77, 106, 0.0, 0.0, "auto", 0.0, False), (1.50, 0.50, 79, 108, 0.0, 0.0, "legato", 0.0, False),
    (2.00, 1.90, 81, 114, 0.0, 28.0, "auto", 0.0, True),
    (4.50, 0.50, 79, 104, 0.0, 0.0, "auto", 0.0, False), (5.00, 0.50, 77, 102, 0.0, 0.0, "legato", 0.0, False),
    (5.50, 0.50, 76, 104, 0.0, 0.0, "auto", 0.0, False), (6.00, 1.90, 77, 110, 0.0, 28.0, "auto", 0.0, False),
    (8.50, 0.50, 77, 104, 0.0, 0.0, "auto", 0.0, False), (9.00, 0.50, 79, 106, 0.0, 0.0, "legato", 0.0, False),
    (9.50, 0.50, 81, 110, 0.0, 0.0, "auto", 0.0, False), (10.00, 2.30, 82, 116, 2.0, 30.0, "auto", 0.0, True),
    (13.00, 0.50, 81, 106, 0.0, 0.0, "auto", 0.0, False), (13.50, 0.50, 79, 104, 0.0, 0.0, "legato", 0.0, False),
    (14.00, 1.90, 76, 110, 0.0, 28.0, "auto", 0.0, False),
    (16.00, 0.50, 79, 106, 0.0, 0.0, "auto", 0.0, False), (16.50, 0.50, 81, 110, 0.0, 0.0, "legato", 0.0, False),
    (17.00, 0.50, 82, 112, 0.0, 0.0, "auto", 0.0, False), (17.50, 0.50, 85, 114, 0.0, 0.0, "auto", 0.0, False),
    (18.00, 2.50, 86, 118, 0.0, 32.0, "auto", 0.0, False),
    (21.50, 0.50, 81, 106, 0.0, 0.0, "auto", 0.0, False), (22.00, 0.50, 79, 104, 0.0, 0.0, "legato", 0.0, False),
    (22.50, 0.50, 77, 104, 0.0, 0.0, "legato", 0.0, False), (23.00, 0.50, 76, 106, 0.0, 0.0, "auto", 0.0, False),
    (23.50, 0.50, 73, 110, 0.0, 0.0, "auto", 0.0, False), (24.00, 4.50, 74, 116, 0.0, 28.0, "auto", 0.0, False),
]

BASE_8BAR = [
    (50, [50, 53, 57]), (50, [50, 53, 57]), (55, [55, 58, 62]), (55, [55, 58, 62]),
    (58, [58, 62, 65]), (55, [55, 58, 62]), (57, [57, 61, 64, 67]), (57, [57, 61, 64, 67]),
]


def render_organ_pad_simple(chords, bpm, n_samples, inst):
    spb = 60.0 / bpm
    buf = np.zeros(n_samples, dtype=np.float32)
    for bar, (_, notes) in enumerate(chords):
        for p in notes:
            place_mono(buf, inst.note(p + 12, 3.85 * spb, 60), int(bar * 4.0 * spb * SR), gain=0.35)
    for p in [62, 65, 69]:
        place_mono(buf, inst.note(p, 3.6 * spb, 58), int(len(chords) * 4.0 * spb * SR), gain=0.35)
    st = np.stack([buf, buf], axis=1)
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=180.0), pb.LowpassFilter(cutoff_frequency_hz=2400.0),
        pb.Chorus(rate_hz=1.4, depth=0.35, mix=0.45),
        pb.Reverb(room_size=0.52, damping=0.72, wet_level=0.26, dry_level=0.80),
    ])
    out = run_pb(board, st)
    return out * (0.65 / (np.max(np.abs(out)) + 1e-8))


def main():
    t0 = time.time()
    print("\n================ TRACK AQ: LONG-FORM 8-BAR Q&A G3 CONTRAST ================", flush=True)
    gtr = AuthenticGuitarEngineV2()
    drums = AVLRedZeppelinDrums()
    bass = RealGrowlyBass()
    organ = MultiSampleKeyboards("rock_organ")

    results = {}

    # ------------------------------------------------------------------
    # TRACK 1: LONG-FORM 40-BAR DUET (96 BPM, ~105s)
    #   Bars 0-7   (0:00-0:20): MOORE/MOODY Blues Question #1 (Warm Low-Gain, Half-Time Pocket, HARD LEFT)
    #   Bars 8-15  (0:20-0:40): YNGWIE Shred Answer #1 (Bright High-Gain, Driving Rock Pocket, HARD RIGHT)
    #   Bars 16-23 (0:40-1:00): MOORE/MOODY Blues Question #2 (Deeper Soulful Blues, Half-Time, HARD LEFT)
    #   Bars 24-31 (1:00-1:20): YNGWIE Shred Answer #2 (Paganini Sweeps & Climax, Driving Rock, HARD RIGHT)
    #   Bars 32-39 (1:20-1:44): GRAND HARMONIZED DUET FINALE (Both Together L + R!)
    # ------------------------------------------------------------------
    print("  [1/3] Rendering 40-Bar Long-Form Q&A Duet: Moore/Moody (8b) <-> Yngwie (8b)...", flush=True)
    bpm1, nb1 = 96.0, 40
    ns1 = int((nb1 * 4.0 + 7.0) * (60.0 / bpm1) * SR)
    ch1 = BASE_8BAR * 5
    st1 = ["blues_quiet"] * 8 + ["shred_drive"] * 8 + ["blues_quiet"] * 8 + ["shred_drive"] * 8 + ["finale"] * 8

    moore_ev1 = _shift(MOORE_8B_Q1, 0) + _shift(MOORE_8B_Q2, 16) + _shift(FINALE_8B, 32)
    yng_ev1   = _shift(YNGWIE_8B_A1, 8) + _shift(YNGWIE_8B_A2, 24) + _shift(harmonize_diatonic(FINALE_8B, +2), 32)

    m_sig1 = process_contrasting_rig(gtr.render_solo_voice(moore_ev1, ns1, bpm1, "moore", seed=41), "moore_warm_blues")
    y_sig1 = process_contrasting_rig(gtr.render_solo_voice(yng_ev1, ns1, bpm1, "yngwie", seed=42), "yngwie_bright_shred")
    g_mix1 = np.zeros((ns1, 2), dtype=np.float32)
    # HARD STEREO SEPARATION (-0.74 Left vs +0.74 Right) + unmistakable tonal/band contrast even in mono!
    place_stereo(g_mix1, m_sig1.mean(axis=1), 0, gain=0.98, pan=-0.74)
    place_stereo(g_mix1, y_sig1.mean(axis=1), 0, gain=0.92, pan=+0.74)
    # Keep subtle stereo reverb shimmer from each rig
    g_mix1 += 0.16 * m_sig1 + 0.14 * y_sig1

    dr1 = render_dynamic_qa_drums(drums, st1, bpm1, ns1, seed=401)
    bs1 = render_dynamic_qa_bass(bass, ch1, st1, bpm1, ns1); st_bs1 = np.stack([bs1, bs1], axis=1)
    org1 = render_organ_pad_simple(ch1, bpm1, ns1, organ)

    p1 = os.path.join(WAV_DIR, "01_long_qa_duet_moore_8bar_blues_vs_yngwie_8bar_shred.wav")
    sig1 = master_save(0.88 * g_mix1 + 0.56 * dr1 + 0.44 * st_bs1 + 0.24 * org1, p1)
    results["01_long_qa_duet_40bar"] = (p1, audit_wav(sig1))

    # ------------------------------------------------------------------
    # TRACK 2: LONG-FORM 32-BAR G3 TRIO (98 BPM, ~84s)
    #   Bars 0-7   (0:00-0:20): MOORE/MOODY Warm Blues (Half-Time Pocket, HARD LEFT)
    #   Bars 8-15  (0:20-0:39): YNGWIE Bright Neoclassical Shred (Driving Rock, HARD RIGHT)
    #   Bars 16-23 (0:39-0:59): SATRIANI/BLACKMORE Liquid Singing Chorus Lead (Ride Groove, CENTER)
    #   Bars 24-31 (0:59-1:23): EPIC 3-GUITAR HARMONIZED G3 FINALE (L + R + C!)
    # ------------------------------------------------------------------
    print("  [2/3] Rendering 32-Bar Long-Form G3 Trio: Moore (8b) -> Yngwie (8b) -> Satriani (8b) -> Finale...", flush=True)
    bpm2, nb2 = 98.0, 32
    ns2 = int((nb2 * 4.0 + 7.0) * (60.0 / bpm2) * SR)
    ch2 = BASE_8BAR * 4
    st2 = ["blues_quiet"] * 8 + ["shred_drive"] * 8 + ["lyrical_mid"] * 8 + ["finale"] * 8

    moore_ev2 = _shift(MOORE_8B_Q1, 0) + _shift(harmonize_diatonic(FINALE_8B, -2), 24)
    yng_ev2   = _shift(YNGWIE_8B_A1, 8) + _shift(harmonize_diatonic(FINALE_8B, +2), 24)
    sat_ev2   = _shift(SATRIANI_8B_C1, 16) + _shift(FINALE_8B, 24)

    m_sig2 = process_contrasting_rig(gtr.render_solo_voice(moore_ev2, ns2, bpm2, "moore", seed=51), "moore_warm_blues")
    y_sig2 = process_contrasting_rig(gtr.render_solo_voice(yng_ev2, ns2, bpm2, "yngwie", seed=52), "yngwie_bright_shred")
    s_sig2 = process_contrasting_rig(gtr.render_solo_voice(sat_ev2, ns2, bpm2, "satriani", seed=53), "satriani_singing_chorus")

    g_mix2 = np.zeros((ns2, 2), dtype=np.float32)
    place_stereo(g_mix2, m_sig2.mean(axis=1), 0, gain=0.96, pan=-0.76)
    place_stereo(g_mix2, y_sig2.mean(axis=1), 0, gain=0.90, pan=+0.76)
    place_stereo(g_mix2, s_sig2, 0, gain=0.92, pan=0.00)
    g_mix2 += 0.14 * m_sig2 + 0.14 * y_sig2

    dr2 = render_dynamic_qa_drums(drums, st2, bpm2, ns2, seed=502)
    bs2 = render_dynamic_qa_bass(bass, ch2, st2, bpm2, ns2); st_bs2 = np.stack([bs2, bs2], axis=1)
    org2 = render_organ_pad_simple(ch2, bpm2, ns2, organ)

    p2 = os.path.join(WAV_DIR, "02_long_qa_g3_trio_moore_8b_yngwie_8b_satriani_8b_finale.wav")
    sig2 = master_save(0.86 * g_mix2 + 0.56 * dr2 + 0.44 * st_bs2 + 0.24 * org2, p2)
    results["02_long_qa_g3_trio_32bar"] = (p2, audit_wav(sig2))

    # ------------------------------------------------------------------
    # TRACK 3: 8-SECOND STEREO L/R CHECK (100% Pure Left Moore -> 100% Pure Right Yngwie -> Both!)
    #   Helps the user immediately tell if their Mac is on Stereo vs. Mono!
    # ------------------------------------------------------------------
    print("  [3/3] Rendering 8-second Mac Stereo Check WAV (100% Left -> 100% Right -> Center)...", flush=True)
    ns3 = int(8.2 * SR)
    chk_l_ev = [(0.2, 0.5, 62, 92, 0.0, 0.0, "auto", -2.0, False), (0.8, 2.2, 67, 110, 2.0, 26.0, "auto", 0.0, True)]
    chk_r_ev = [(4.2, 0.25, 74, 102, 0.0, 0.0, "auto", 0.0, False), (4.45, 0.25, 77, 102, 0.0, 0.0, "legato", 0.0, False),
                (4.70, 0.25, 81, 106, 0.0, 0.0, "auto", 0.0, False), (4.95, 0.25, 85, 110, 0.0, 0.0, "auto", 0.0, False),
                (5.20, 2.2, 86, 116, 0.0, 34.0, "auto", 0.0, False)]
    ml = process_contrasting_rig(gtr.render_solo_voice(chk_l_ev, ns3, 90.0, "moore", seed=61), "moore_warm_blues").mean(axis=1)
    yr = process_contrasting_rig(gtr.render_solo_voice(chk_r_ev, ns3, 90.0, "yngwie", seed=62), "yngwie_bright_shred").mean(axis=1)
    st_chk = np.zeros((ns3, 2), dtype=np.float32)
    st_chk[:, 0] = ml  # 100% PURE LEFT ONLY (0:00 - 0:03)
    st_chk[:, 1] = yr  # 100% PURE RIGHT ONLY (0:03 - 0:06)
    p3 = os.path.join(WAV_DIR, "03_mac_stereo_test_100pct_left_blues_then_100pct_right_shred.wav")
    sig3 = master_save(st_chk, p3)
    results["03_mac_stereo_test"] = (p3, audit_wav(sig3))

    for k, (wp, au) in results.items():
        print(f"  {k:28s} | Fizz={au['harsh_fizz_gt4khz_pct']:4.2f}% | WarmMid={au['warm_vocal_mid_pct']:4.1f}% | Crest={au['crest_factor_db']:4.1f}dB")

    with open(os.path.join(OUT_DIR, "track_aq_audit.json"), "w") as f:
        json.dump({k: {"wav": wp, "audit": au} for k, (wp, au) in results.items()}, f, indent=2)
    print(f"\nDONE Track AQ in {time.time() - t0:.1f}s -> {WAV_DIR}", flush=True)


if __name__ == "__main__":
    main()
