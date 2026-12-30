#!/usr/bin/env python3
"""
Celebration Encore for:
  **Autoseed & Hierarchical Self-Abstractors (feat. Splintered Hyperspheres)**

Composes two original Sisters of Mercy / *Vision Thing* (1990)-style goth-rock arena tracks:
  Track 4: `04_signal_thing_sisters_of_mercy_vision_thing_goth_anthem.wav` (40 bars @ 124 BPM, E minor, ~79s)
           Thunderous Doktor Avalanche (metronomic DMX/909-style kick + cavernous gated-reverb snare
           + driving 16th hi-hats), picked 8th-note post-punk bass, shimmering Boss-CE2 chorus +
           dotted-8th delay goth arpeggios, heavy stomping Vision-Thing-style power riff, brooding
           cathedral strings & rock organ, and GuitarSet-calibrated arena lead guitar!
  Track 5: `05_vision_dug_sisters_x_digdug_celebration_encore.wav` (36 bars @ 126 BPM, D minor, ~70s)
           Celebration crossover uniting Doktor Avalanche + goth chorus guitar + heavy power riff
           + 1982 C64 6581 SID Dig Dug hook + Baroque harpsichord + GuitarSet blues & 16-nps shred!
"""

import json
import math
import os
import sys
import time
from typing import List, Tuple

import numpy as np
from scipy.signal import resample_poly
import pedalboard as pb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SCALE_HIER_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (SCALE_HIER_ROOT, REPO_ROOT, AUTOSEED_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

# Pre-load v0.1.8 autoseed_graph before older submodules insert legacy paths
import autoseed_graph.layer_cake  # noqa: F401
from signed_recursive_autoseed.guitarset_calibrated_blues_and_lc_fix import (
    GuitarSetCalibratedBluesEngine,
)

from run_track_af_concert_instruments_and_8bit_vgm import StudioSoundFontPlayer, render_concert_wav
from run_track_ag_joint_motifs_mixtype_c64_sid import build_digdug_authentic_joint_blocks
from run_track_ap_g3_duet_and_trio_authentic import (
    SR, AVLRedZeppelinDrums, RealGrowlyBass, MultiSampleKeyboards,
    place_mono, place_stereo, run_pb, master_save,
)
from run_track_ar_world_summit_fast_shred import process_world_rig
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import snap_to_scale
from signed_recursive_autoseed.digdug_v2_classical_and_guitar_heroes_pwm_layer_cake import wav_file_to_mp3
from signed_recursive_autoseed.compose_digdug_v3_classical_and_guitar import (
    render_sf_events_to_stereo_44k, render_sid_44k_padded,
)
from signed_recursive_autoseed.guitarset_calibrated_blues_and_lc_fix import (
    GuitarSetCalibratedBluesEngine,
)
from signed_recursive_autoseed.compose_3tier_hypersphere_adm_soundbites import (
    D_NAT_MIN, D_HARM_MIN, D_BLUES, build_all_hypersphere_adm_models, sample_semitones_hs_adm2,
)

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "digdug_v3_guitarset_hasa_classical")
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)

E_NAT_MIN = (4, 6, 7, 9, 11, 0, 2)
E_PHRYG   = (4, 5, 7, 9, 11, 0, 2)


# ==============================================================================
# 1. DOKTOR AVALANCHE: METRONOMIC GOTH-ROCK DRUM MACHINE WITH GATED 80s SNARE!
# ==============================================================================
class DoktorAvalancheDrums(AVLRedZeppelinDrums):
    """Iconic Sisters of Mercy drum machine sound:
      - Zero-swing metronomic precision (1.5 ms machine tightness, not loose blues swing!)
      - Punchy sub-layered DMX/909-style kick drum
      - Massive 1980s/1990s GATED REVERB snare crack (bright noise burst + cavernous plate gate!)
      - Relentless driving 16th/8th hi-hats, dark industrial floor-tom ostinatos, huge crash accents!
    """
    PIECE_ALIAS = {
        "kick":      "36-Ludwig26Kick",
        "snare":     "38-PorkpieSnare",
        "hh_closed": "42-SabianRockHatClosed",
        "hh_open":   "46-SabianRockHatSemiOpen",
        "crash":     "49-ZildjianA20Crash",
        "crash2":    "57-ZildjianK17Crash",
        "tom_high":  "45-Ludwig14Tom",
        "tom_mid":   "41-Ludwig16FloorTom",
        "tom_low":   "43-Ludwig18FloorTom",
    }

    def _hit(self, nm: str, vel_1_to_5: int, rng: np.random.Generator) -> np.ndarray:
        return super()._hit(self.PIECE_ALIAS.get(nm, nm), vel_1_to_5, rng)

    def render_doktor_avalanche(self, sections: List[str], bpm: float, n_samples: int, seed: int = 1990) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        st_main = np.zeros((n_samples, 2), dtype=np.float32)
        snare_bus = np.zeros((n_samples, 2), dtype=np.float32)

        # Synthesize punchy sub-kick layer (DMX/909 punch at 52 Hz) to reinforce real kick!
        t_k = np.arange(int(0.24 * SR), dtype=np.float64) / SR
        f_k = 135.0 * np.exp(-t_k / 0.022) + 48.0
        sub_kick = (np.sin(2.0 * np.pi * np.cumsum(f_k / SR)) * np.exp(-t_k / 0.085) * 0.55).astype(np.float32)

        # Synthesize gated 80s white-noise snare snap layer
        t_s = np.arange(int(0.26 * SR), dtype=np.float64) / SR
        gate_env = np.where(t_s < 0.175, 1.0, np.exp(-(t_s - 0.175) / 0.018))
        snap_noise = (rng.normal(0.0, 1.0, len(t_s)) * gate_env * np.exp(-t_s / 0.16) * 0.22).astype(np.float32)

        for bi, sec in enumerate(sections):
            b0 = bi * 4.0
            is_fill_bar = (bi % 4 == 3)
            # Crash on every 4-bar phrase boundary (except pure bare intro bar 0)
            if bi % 4 == 0 and bi > 0:
                cr = self._hit("crash", 5, rng)
                place_stereo(st_main, cr, int(b0 * spb * SR), gain=0.42, pan=-0.38 if (bi % 8 == 0) else 0.38)
            if bi == 0:
                cr = self._hit("crash", 4, rng)
                place_stereo(st_main, cr, int(b0 * spb * SR), gain=0.28, pan=-0.35)

            # Driving 16th-note / 8th-note hi-hat machine pulse
            if sec in ("intro", "verse", "chorus", "encore", "outro"):
                n_sub = 16 if sec in ("chorus", "encore") else 8
                step = 4.0 / n_sub
                for s in range(n_sub):
                    t_idx = int((b0 + s * step) * spb * SR)
                    is_open = (sec in ("chorus", "encore") and s in (6, 14)) or (sec == "verse" and s == 7)
                    hh = self._hit("hh_open" if is_open else "hh_closed", 4 if s % 2 == 0 else 2, rng)
                    g = 0.24 if is_open else (0.20 if s % 2 == 0 else 0.11)
                    place_stereo(st_main, hh, t_idx, gain=g, pan=0.26)
            elif sec == "bridge_toms":
                # Hypnotic gothic tribal floor-tom 8th-note ostinato (classic Sisters / Banshees bridge!)
                tom_pat = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
                for ti, qb_t in enumerate(tom_pat):
                    t_idx = int((b0 + qb_t) * spb * SR)
                    nm = "tom_low" if ti in (0, 2, 4, 6) else "tom_mid"
                    tm = self._hit(nm, 5 if ti % 2 == 0 else 3, rng)
                    place_stereo(st_main, tm, t_idx, gain=0.46 if ti % 2 == 0 else 0.30, pan=-0.22 if ti % 2 == 0 else 0.22)

            # Kick pattern: pounding Vision-Thing driving stomp!
            if sec in ("chorus", "encore"):
                kicks = [0.0, 0.75, 1.5, 2.0, 2.75, 3.5]
            elif sec == "bridge_toms":
                kicks = [0.0, 1.0, 2.0, 3.0]
            else:
                kicks = [0.0, 1.5, 2.0, 2.5, 3.5] if (bi % 2 == 1) else [0.0, 1.5, 2.5]
            for kb in kicks:
                t_idx = int((b0 + kb) * spb * SR)
                kk = self._hit("kick", 5, rng)
                place_stereo(st_main, kk, t_idx, gain=0.72, pan=0.0)
                place_stereo(st_main, sub_kick, t_idx, gain=0.52, pan=0.0)

            # Massive GATED SNARE on beats 2 & 4 (plus stomping Vision-Thing double-hit fill on bar 4!)
            snares = [1.0, 3.0]
            if is_fill_bar and sec != "outro":
                snares.extend([3.5, 3.75])
            for sb in snares:
                t_idx = int((b0 + sb) * spb * SR)
                sn = self._hit("snare", 5, rng)
                g_sn = 0.78 if sb in (1.0, 3.0) else 0.56
                place_stereo(snare_bus, sn, t_idx, gain=g_sn, pan=0.0)
                place_stereo(snare_bus, snap_noise, t_idx, gain=g_sn * 0.65, pan=0.0)

            # Occasional industrial tom fill at end of 8-bar sections
            if bi % 8 == 7 and sec != "outro":
                for k_f, (qb_f, tnm, pn) in enumerate([(3.0, "tom_high", -0.35), (3.25, "tom_mid", 0.0), (3.5, "tom_low", 0.35), (3.75, "tom_low", 0.38)]):
                    tf = self._hit(tnm, 5, rng)
                    place_stereo(st_main, tf, int((b0 + qb_f) * spb * SR), gain=0.48, pan=pn)

        # Process Snare Bus through cavernous 1980s Gated Plate Reverb + Punchy Compression!
        snare_fx = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=120.0),
            pb.Reverb(room_size=0.78, damping=0.22, wet_level=0.46, dry_level=0.88, width=0.95),
            pb.Compressor(threshold_db=-14.0, ratio=4.5, attack_ms=4.0, release_ms=75.0),
        ])
        snare_wet = run_pb(snare_fx, snare_bus)
        main_fx = pb.Pedalboard([
            pb.Compressor(threshold_db=-12.0, ratio=3.0, attack_ms=6.0, release_ms=90.0),
            pb.Reverb(room_size=0.32, damping=0.45, wet_level=0.14, dry_level=0.95, width=0.85),
        ])
        return run_pb(main_fx, st_main) + snare_wet


# ==============================================================================
# 2. GOTH POST-PUNK CHORUS GUITAR, HEAVY POWER RIFF & PICKED 8TH-NOTE BASS!
# ==============================================================================
def process_goth_chorus_arpeggio(stereo_in: np.ndarray, bpm: float) -> np.ndarray:
    """Signature 80s Sisters of Mercy / Cure / Bauhaus shimmering chorus + dotted-8th delay!"""
    dotted_8th = (60.0 / bpm) * 0.75
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=160.0),
        pb.Chorus(rate_hz=1.35, depth=0.62, centre_delay_ms=11.0, feedback=0.25, mix=0.68),
        pb.Delay(delay_seconds=dotted_8th, feedback=0.36, mix=0.32),
        pb.Reverb(room_size=0.74, damping=0.35, wet_level=0.38, dry_level=0.85, width=1.0),
        pb.LowpassFilter(cutoff_frequency_hz=7200.0),
    ])
    return run_pb(board, stereo_in)


def process_vision_thing_rhythm_wall(di_mono: np.ndarray) -> np.ndarray:
    """Thick, snarling 1990 Vision Thing arena rock guitar wall (tight low-end crunch + stereo spread)."""
    st = np.stack([di_mono, di_mono], axis=1).astype(np.float32)
    # Slight Haas stereo double-tracking (11 ms right offset) for massive twin-Marshall wall!
    shift = int(0.011 * SR)
    st[shift:, 1] = di_mono[:-shift] * 0.96
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=95.0),
        pb.Distortion(drive_db=26.0),
        pb.LowpassFilter(cutoff_frequency_hz=4400.0),
        pb.Chorus(rate_hz=0.45, depth=0.22, centre_delay_ms=9.0, feedback=0.05, mix=0.22),
        pb.Reverb(room_size=0.52, damping=0.42, wet_level=0.22, dry_level=0.92, width=0.95),
        pb.Compressor(threshold_db=-14.0, ratio=4.0, attack_ms=5.0, release_ms=80.0),
    ])
    return run_pb(board, st)


def render_postpunk_8th_bass(chords: List[Tuple[int, List[int]]], sections: List[str],
                             bpm: float, n_samples: int, bass: RealGrowlyBass) -> np.ndarray:
    """Relentless driving 8th-note post-punk/goth bass locked strictly to Doktor Avalanche!"""
    spb = 60.0 / bpm
    buf = np.zeros(n_samples, dtype=np.float32)
    for bi, (root, triad) in enumerate(chords):
        sec = sections[bi]
        b0 = bi * 4.0
        # Transpose into growling low bass register (E1=28 .. D2=38 .. E2=40)
        r_b = root - 12 if root >= 48 else root
        fifth = r_b + 7
        oct_u = r_b + 12
        for k in range(8):
            t_s = (b0 + k * 0.5) * spb
            # Classic goth bass: relentless root chug with octave/fifth push on beat 4-and!
            if sec == "outro" and bi == len(chords) - 1:
                if k == 0:
                    bass._place_note(buf, r_b, t_s, 3.8 * spb, gain=0.92)
                break
            if k == 7 and (bi % 2 == 1):
                p = oct_u if sec in ("chorus", "encore") else fifth
            elif k == 3 and sec == "intro":
                p = fifth
            else:
                p = r_b
            accent = 0.88 if (k % 2 == 0) else 0.72
            bass._place_note(buf, p, t_s, 0.44 * spb, gain=accent)
    # Add picked goth bass growl & slight chorus sheen
    b_fx = pb.Pedalboard([
        pb.Distortion(drive_db=7.5),
        pb.LowpassFilter(cutoff_frequency_hz=1850.0),
        pb.Compressor(threshold_db=-14.0, ratio=4.0, attack_ms=4.0, release_ms=65.0),
    ])
    out = run_pb(b_fx, np.stack([buf, buf], axis=1))
    return out.mean(axis=1)


# ==============================================================================
# TRACK 4: "SIGNAL THING" — ORIGINAL SISTERS OF MERCY / VISION THING GOTH ANTHEM!
# ==============================================================================
def render_track_4_signal_thing_goth_anthem(gtr, doktor: DoktorAvalancheDrums, bass: RealGrowlyBass) -> dict:
    print("\n================ [TRACK 4] SIGNAL THING (SISTERS OF MERCY / VISION THING GOTH ANTHEM, 40 BARS @ 124 BPM) ================", flush=True)
    bpm = 124.0
    # E Minor Arena Goth Harmony!
    Em = (40, [52, 55, 59]); D  = (38, [50, 54, 57]); C  = (36, [48, 52, 55])
    G  = (43, [55, 59, 62]); B7 = (47, [47, 51, 54]); Am = (45, [45, 48, 52])

    chords = (
        [Em, Em, Em, Em] +                       # 0-3:   Doktor Avalanche + Hypnotic E-minor Bass Intro
        [Em, Em, D, C] + [Em, Em, D, B7] +       # 4-11:  Verse 1: Goth Chorus Shimmer + Stomping Vision-Thing Power Riff!
        [Em, C, G, D] + [Em, C, D, B7] +         # 12-19: CHORUS 1: Massive Twin-Guitar Wall + Cathedral Strings + Singing Lead!
        [Em, D, C, B7] + [Am, C, D, B7] +        # 20-27: BRIDGE / SOLO: Tribal Tom Ostinato + GuitarSet-Calibrated Goth Guitar Solo!
        [Em, C, G, D] + [Em, C, D, B7] +         # 28-35: FINAL CHORUS: Full Arena Wall + Harmonized Twin-Guitar + Cathedral Choir/Strings!
        [Em, D, C, Em]                           # 36-39: STOMPING RIFF OUTRO & CAVERNOUS FINAL POWER CHORD!
    )
    sections = (
        ["intro"] * 4 +
        ["verse"] * 8 +
        ["chorus"] * 8 +
        ["bridge_toms"] * 8 +
        ["chorus"] * 8 +
        ["outro"] * 4
    )
    ns = int((len(chords) * 4.0 + 5.5) * (60.0 / bpm) * SR)

    # 1. Doktor Avalanche + Driving 8th-note Post-Punk Bass
    dr_st = doktor.render_doktor_avalanche(sections, bpm, ns, seed=1990)
    bs_mo = render_postpunk_8th_bass(chords, sections, bpm, ns, bass)

    # 2. Shimmering Boss-CE2 Goth Clean Arpeggio Guitar (Bars 2-39 — wide gothic shimmer!)
    arp_ev = []
    for bi in range(2, len(chords)):
        b0 = bi * 4.0
        _, triad = chords[bi]
        if bi == len(chords) - 1:
            for p in triad:
                arp_ev.append((b0, 3.8, p + 12, 92, 1))
            continue
        # Classic 80s dark goth 8th-note arpeggio (low-high-mid-octave shimmer!)
        notes_bar = [triad[0] + 12, triad[2] + 12, triad[1] + 12, triad[0] + 24,
                     triad[2] + 12, triad[1] + 12, triad[2] + 12, triad[0] + 12]
        for k, ap in enumerate(notes_bar):
            vel = 92 if k % 2 == 0 else 78
            arp_ev.append((b0 + k * 0.5, 0.72, int(ap), vel, 1))
    arp_raw = render_sf_events_to_stereo_44k(arp_ev, ns, bpm, "electric_guitar_clean", "electric_guitar_clean", reverb_wet=0.12, seed=1990)
    arp_st = process_goth_chorus_arpeggio(arp_raw, bpm)

    # 3. Heavy Stomping Vision-Thing-Style Power Riff (Bars 4-19, 28-39 — snarling low-register drive!)
    riff_ev = []
    for bi in range(4, len(chords)):
        sec = sections[bi]
        if sec == "bridge_toms":
            # Heavy sustained dark power chords on downbeats during tribal tom solo!
            b0 = bi * 4.0
            r = chords[bi][0] + 12  # E3/D3/C3
            for p in (r, r + 7):
                riff_ev.append((b0, 3.6, p, 108, 1))
            continue
        b0 = bi * 4.0
        r = chords[bi][0] + 12  # E3(52), D3(50), C3(48), G3(55), B2(47)
        if bi == len(chords) - 1:
            for p in (52, 59, 64):
                riff_ev.append((b0, 4.2, p, 122, 1))
            continue
        if sec == "verse" and chords[bi][0] == 40:
            # Iconic stomping E-minor goth-rock swagger riff: E - E - G - E - A - G - E!
            pat = [(0.0, 0.45, 52), (0.5, 0.45, 52), (1.0, 0.45, 55), (1.5, 0.45, 52),
                   (2.0, 0.50, 57), (2.5, 0.45, 55), (3.0, 0.85, 52)]
            for qb_o, dur_o, p_o in pat:
                riff_ev.append((b0 + qb_o, dur_o, p_o, 118, 1))
                riff_ev.append((b0 + qb_o, dur_o, p_o + 7, 106, 1))
        else:
            # Driving arena power-chord chug on beats 1, 2-and, 3, 4!
            hits = [(0.0, 0.90), (1.0, 0.45), (1.5, 0.45), (2.0, 0.90), (3.0, 0.85)]
            for qb_o, dur_o in hits:
                riff_ev.append((b0 + qb_o, dur_o, r, 118, 1))
                riff_ev.append((b0 + qb_o, dur_o, r + 7, 108, 1))
    riff_raw = render_sf_events_to_stereo_44k(riff_ev, ns, bpm, "distortion_guitar", "distortion_guitar", reverb_wet=0.06, seed=1991)
    riff_st = process_vision_thing_rhythm_wall(riff_raw.mean(axis=1))

    # 4. Brooding Cathedral Strings & Dark Rock Organ (Chorus 1, Bridge, Final Chorus, Outro)
    pad_ev = []
    for bi in range(12, len(chords)):
        b0 = bi * 4.0
        _, triad = chords[bi]
        dur_p = 4.2 if bi == len(chords) - 1 else 3.9
        for p in triad:
            pad_ev.append((b0, dur_p, p + 12, 86 if sections[bi] == "chorus" else 72, 1))
        pad_ev.append((b0, dur_p, triad[0], 82, 2))
    strings_st = render_sf_events_to_stereo_44k(pad_ev, ns, bpm, "string_ensemble_1", "rock_organ", reverb_wet=0.42, seed=1992)

    # 5. GuitarSet-Calibrated Arena Goth Lead Guitar!
    #    - Chorus 1 (Bars 12-19): Iconic brooding singing goth hook (E5 - G5 - F#5 - E5 - D5 -> B4->E5 bend!)
    #    - Bridge Solo (Bars 20-27): Expressive GuitarSet-calibrated bends + dark E-minor gothic sweeps!
    #    - Final Chorus (Bars 28-35): Twin-guitar harmonized 3rds soaring over Doktor Avalanche!
    def _chorus_hook(start_bar: int, climax: bool = False) -> list:
        b0 = start_bar * 4.0
        oct_shift = 12 if climax else 0
        # Dark, unforgettable, vocal arena-goth melody in E minor!
        return [
            (b0 + 0.00, 1.40, 64 + oct_shift, 110, 0.0, 26.0, "hard",   -2.0, True,  "up", "octave_2f", False), # E
            (b0 + 1.50, 0.50, 67 + oct_shift, 108, 0.0,  0.0, "legato",  0.0, False, "up", "none",      False), # G
            (b0 + 2.00, 1.85, 66 + oct_shift, 112, 0.0, 28.0, "auto",    0.0, False, "up", "none",      False), # F#
            (b0 + 4.00, 1.40, 64 + oct_shift, 110, 0.0, 24.0, "hard",    0.0, False, "up", "none",      False), # E (over C)
            (b0 + 5.50, 0.50, 62 + oct_shift, 106, 0.0,  0.0, "legato",  0.0, False, "up", "none",      False), # D
            (b0 + 6.00, 1.90, 67 + oct_shift, 116, 0.0, 28.0, "hard",    0.0, False, "up", "octave_2f", False), # G
            (b0 + 8.00, 1.40, 71 + oct_shift, 116, 0.0, 26.0, "hard",    0.0, True,  "up", "octave_2f", False), # B (over G)
            (b0 + 9.50, 0.50, 69 + oct_shift, 108, 0.0,  0.0, "legato",  0.0, False, "up", "none",      False), # A
            (b0 + 10.0, 1.85, 67 + oct_shift, 112, 0.0, 26.0, "auto",    0.0, False, "up", "none",      False), # G
            (b0 + 12.0, 3.60, 69 + oct_shift, 118, 2.0, 28.0, "hard",    0.0, False, "up", "fifth_3f",  False), # A -> bend up to B (over D)!

            # Second 4 bars: Dramatic gothic lift into high E!
            (b0 + 16.0, 1.40, 67 + oct_shift, 114, 0.0, 26.0, "hard",    0.0, False, "up", "none",      False), # G
            (b0 + 17.5, 0.50, 69 + oct_shift, 110, 0.0,  0.0, "legato",  0.0, False, "up", "none",      False), # A
            (b0 + 18.0, 1.90, 71 + oct_shift, 118, 0.0, 28.0, "hard",    0.0, False, "up", "octave_2f", False), # B
            (b0 + 20.0, 1.40, 72 + oct_shift, 116, 0.0, 26.0, "hard",    0.0, False, "up", "none",      False), # C
            (b0 + 21.5, 0.50, 71 + oct_shift, 112, 0.0,  0.0, "legato",  0.0, False, "up", "none",      False), # B
            (b0 + 22.0, 1.90, 69 + oct_shift, 116, 0.0, 28.0, "auto",    0.0, False, "up", "none",      False), # A
            (b0 + 24.0, 1.40, 74 + oct_shift, 118, 2.0, 28.0, "hard",    0.0, True,  "up", "octave_2f", False), # D -> bend to E!
            (b0 + 26.0, 1.80, 71 + oct_shift, 114, 0.0, 26.0, "auto",    0.0, False, "up", "none",      False), # B
            (b0 + 28.0, 3.80, 74 + oct_shift, 122, 2.0, 30.0, "hard",    0.0, True,  "up", "fifth_3f",  False), # D -> bend to E + 3f feedback!
        ]

    # Bridge GuitarSet-Calibrated Gothic Lead Solo (Bars 20-27, tribal toms underneath!)
    b_solo = 20 * 4.0
    ev_solo = [
        # Bars 20-21 (Em -> D): Low brooding slide-in + soaring weeping whole-step bend!
        (b_solo + 0.00, 0.45, 71, 108, 0.0,  0.0, "auto",  -2.0, True,  "up",      "none",      False),
        (b_solo + 0.50, 0.45, 74, 110, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),
        (b_solo + 1.00, 2.75, 74, 118, 2.0, 28.0, "hard",   0.0, False, "up",      "octave_2f", False),  # D5 -> E5!
        (b_solo + 4.00, 0.45, 76, 112, 0.0,  0.0, "auto",   0.0, False, "up",      "none",      False),
        (b_solo + 4.50, 0.45, 74, 108, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),
        (b_solo + 5.00, 2.70, 72, 114, 2.0, 28.0, "hard",   0.0, False, "release", "none",      False),  # C5->D5->C5 weeping release!
        # Bars 22-23 (C -> B7): Gothic Phrygian descent into howling B5!
        (b_solo + 8.00, 0.40, 71, 110, 0.0,  0.0, "auto",   0.0, False, "up",      "none",      False),
        (b_solo + 8.40, 0.40, 72, 112, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),
        (b_solo + 8.80, 0.40, 74, 114, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),
        (b_solo + 9.20, 0.40, 76, 116, 0.0,  0.0, "auto",   0.0, False, "up",      "none",      False),
        (b_solo + 9.60, 2.20, 79, 118, 0.0, 28.0, "hard",   0.0, False, "up",      "octave_2f", False),  # G5
        (b_solo + 12.0, 3.70, 78, 120, 1.0, 28.0, "hard",   0.0, True,  "up",      "fifth_3f",  False),  # F#5 -> G5 half-step gothic tension!
        # Bars 24-27 (Am -> C -> D -> B7): Fast gothic 16th-note surge -> soaring high E6 climax!
        (b_solo + 16.0, 0.25, 76, 112, 0.0, 0.0, "hard",   0.0, False, "up", "none", False),
        (b_solo + 16.25,0.25, 79, 110, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
        (b_solo + 16.50,0.25, 81, 112, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
        (b_solo + 16.75,0.25, 83, 114, 0.0, 0.0, "hard",   0.0, False, "up", "none", False),
        (b_solo + 17.00,0.25, 81, 110, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
        (b_solo + 17.25,0.25, 79, 108, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
        (b_solo + 17.50,0.25, 76, 110, 0.0, 0.0, "auto",   0.0, False, "up", "none", False),
        (b_solo + 17.75,0.25, 79, 112, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
        (b_solo + 18.00,2.00, 81, 118, 2.0, 28.0,"hard",   0.0, False, "up", "octave_2f", False),        # A5 -> B5!
        (b_solo + 20.50,0.35, 83, 114, 0.0, 0.0, "auto",   0.0, False, "up", "none", False),
        (b_solo + 20.85,0.35, 81, 110, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
        (b_solo + 21.20,0.35, 79, 110, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
        (b_solo + 21.55,2.20, 76, 116, 0.0, 28.0,"hard",   0.0, False, "up", "none", False),
        (b_solo + 24.00,0.35, 79, 114, 0.0, 0.0, "auto",   0.0, False, "up", "none", False),
        (b_solo + 24.35,0.35, 81, 116, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
        (b_solo + 24.70,0.35, 83, 118, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
        (b_solo + 25.05,2.60, 86, 120, 2.0, 28.0,"hard",   0.0, True,  "up", "octave_2f", False),        # D6 -> HIGH E6!
        (b_solo + 28.00,3.80, 83, 122, 0.0, 30.0,"hard",   0.0, True,  "up", "fifth_3f",  False),        # Ringing B5 feedback into Final Chorus!
    ]

    ev_lead_main = _chorus_hook(12, climax=False) + ev_solo + _chorus_hook(28, climax=False)
    # Harmonized twin-guitar 3rd above on Final Chorus (Bars 28-35) + final ringing E5 feedback!
    e_grid = sorted([12 * o + pc for o in range(3, 8) for pc in E_NAT_MIN])
    ev_lead_harm = []
    for e in _chorus_hook(28, climax=False):
        idx = min(range(len(e_grid)), key=lambda i: abs(e_grid[i] - e[2]))
        p_h = e_grid[min(len(e_grid) - 1, idx + 2)]
        ev_lead_harm.append((e[0], e[1], p_h, int(e[3] * 0.90), e[4], e[5], e[6], e[7], False, e[9], "none", False))
    ev_lead_main.append((39 * 4.0, 4.5, 76, 120, 0.0, 28.0, "hard", 0.0, True, "up", "fifth_3f", False))

    s_lead1 = process_world_rig(gtr.render_guitarset_human_voice(ev_lead_main, ns, bpm, "moore", seed=1990), "santana_boogie")
    s_lead2 = process_world_rig(gtr.render_guitarset_human_voice(ev_lead_harm, ns, bpm, "moore", seed=1991), "santana_boogie")

    # Add gothic cathedral delay/reverb sheen to lead guitar
    goth_lead_fx = pb.Pedalboard([
        pb.Delay(delay_seconds=(60.0 / bpm) * 0.75, feedback=0.26, mix=0.20),
        pb.Reverb(room_size=0.68, damping=0.38, wet_level=0.28, dry_level=0.90, width=0.95),
    ])
    s_lead1 = run_pb(goth_lead_fx, s_lead1)
    s_lead2 = run_pb(goth_lead_fx, s_lead2)

    mix = np.zeros((ns, 2), dtype=np.float32)
    mix += dr_st * 0.56
    mix[:, 0] += bs_mo * 0.44
    mix[:, 1] += bs_mo * 0.44
    mix += arp_st * 0.48
    mix += riff_st * 0.52
    mix += strings_st * 0.34
    place_stereo(mix, s_lead1.mean(axis=1), 0, gain=0.86, pan=-0.18)
    place_stereo(mix, s_lead2.mean(axis=1), 0, gain=0.68, pan=+0.38)
    mix += 0.14 * (s_lead1 + s_lead2)

    tag = "04_signal_thing_sisters_of_mercy_vision_thing_goth_anthem"
    wav_p = os.path.join(WAV_DIR, f"{tag}.wav")
    mp3_p = os.path.join(MP3_DIR, f"{tag}.mp3")
    mastered = master_save(mix, wav_p)
    wav_file_to_mp3(wav_p, mp3_p)
    rms = float(np.sqrt(np.mean(mastered ** 2)))
    peak = float(np.max(np.abs(mastered)))
    dur_s = round(len(mastered) / float(SR), 2)
    print(f"  Rendered Track 4: {dur_s:.1f}s | rms={rms:.3f} peak={peak:.3f}", flush=True)
    return dict(
        tag=tag, title="Track 4: Signal Thing (Sisters of Mercy / Vision Thing Celebration Anthem)",
        wav=f"wavs/{tag}.wav", mp3=f"mp3s/{tag}.mp3", bpm=bpm, dur_s=dur_s,
        desc="40 bars @ 124 BPM, E Minor: Thunderous Doktor Avalanche gated-snare drum machine, driving 8th-note "
             "post-punk bass, shimmering Boss-CE2 chorus goth arpeggios, heavy stomping Vision-Thing power riff, "
             "cathedral strings & organ, and GuitarSet-calibrated arena lead guitar!",
    )


# ==============================================================================
# TRACK 5: "VISION DUG" — SISTERS OF MERCY x DIG DUG CELEBRATION ENCORE!
# ==============================================================================
def render_track_5_vision_dug_encore(models: dict, gtr, doktor: DoktorAvalancheDrums, bass: RealGrowlyBass) -> dict:
    print("\n================ [TRACK 5] VISION DUG (SISTERS OF MERCY x DIG DUG CELEBRATION ENCORE, 36 BARS @ 126 BPM) ================", flush=True)
    bpm = 126.0
    dd_blocks = build_digdug_authentic_joint_blocks()
    Dm = (38, [50, 53, 57]); C = (36, [48, 52, 55]); Bb = (34, [46, 50, 53])
    A7 = (45, [45, 49, 52]); Gm = (43, [55, 58, 62])

    chords = (
        [Dm, Dm, C, Bb] +                        # 0-3:   Doktor Avalanche + 8th Bass + C64 SID Dig Dug Darkwave Intro!
        [Dm, C, Bb, A7] * 2 +                    # 4-11:  Goth Chorus Arpeggios + Stomping Riff + C64 SID Dig Dug Hook!
        [Dm, Gm, Bb, A7] + [Dm, C, Bb, A7] +     # 12-19: Q-A Duel: GuitarSet Goth-Moore (12-15) <-> Yngwie 16-nps + Harpsichord (16-19)!
        [Dm, C, Bb, A7] +                        # 20-23: Tribal Tom Gothic Breakdown + Shimmering Chorus & C64 SID Echo!
        [Dm, Bb, C, A7] * 2 +                    # 24-31: GRAND ENCORE: Doktor Avalanche + Power Riff + C64 SID + Twin Guitars + Strings!
        [Dm, Bb, C, Dm]                          # 32-35: Massive Cathedral Finale & Ringing D5 3f Feedback!
    )
    sections = (
        ["intro"] * 4 + ["verse"] * 8 + ["chorus"] * 8 +
        ["bridge_toms"] * 4 + ["encore"] * 8 + ["outro"] * 4
    )
    ns = int((len(chords) * 4.0 + 5.5) * (60.0 / bpm) * SR)
    rng = np.random.default_rng(199082)

    dr_st = doktor.render_doktor_avalanche(sections, bpm, ns, seed=1992)
    bs_mo = render_postpunk_8th_bass(chords, sections, bpm, ns, bass)

    # C64 SID Dig Dug woven as darkwave synth hook on Intro (0-3), Verse (4-7, 10-11), Breakdown (20-23), Encore (24-35)!
    sid_ev = []
    for bi in list(range(0, 8)) + [10, 11] + list(range(20, 35)):
        b0 = bi * 4.0
        blk = dd_blocks[bi % len(dd_blocks)]
        for t, d, rel_p, v in blk["lead_rel"]:
            sid_ev.append((b0 + t, d, snap_to_scale(62 + rel_p, 2, D_NAT_MIN, 62, 84), 110, 1))
        for p_a in chords[bi][1]:
            sid_ev.append((b0, 3.8, int(p_a), 80, 3))
    sid_44k = render_sid_44k_padded(sid_ev, ns, bpm, "tr5", add_drums=False)

    # Goth Chorus Arpeggios (Bars 4-35)
    arp_ev = []
    for bi in range(4, len(chords)):
        b0 = bi * 4.0
        _, triad = chords[bi]
        if bi == len(chords) - 1:
            for p in triad:
                arp_ev.append((b0, 4.0, p + 12, 92, 1))
            continue
        pat = [triad[0] + 12, triad[2] + 12, triad[1] + 12, triad[0] + 24,
               triad[2] + 12, triad[1] + 12, triad[2] + 12, triad[0] + 12]
        for k, ap in enumerate(pat):
            arp_ev.append((b0 + k * 0.5, 0.70, int(ap), 90 if k % 2 == 0 else 76, 1))
    arp_st = process_goth_chorus_arpeggio(
        render_sf_events_to_stereo_44k(arp_ev, ns, bpm, "electric_guitar_clean", "electric_guitar_clean", reverb_wet=0.12, seed=5001),
        bpm,
    )

    # Stomping D-minor Vision-Thing Power Riff (Bars 4-19, 24-35)
    riff_ev = []
    for bi in range(4, len(chords)):
        if sections[bi] == "bridge_toms":
            continue
        b0 = bi * 4.0
        r = chords[bi][0] + 12
        if bi == len(chords) - 1:
            for p in (50, 57, 62):
                riff_ev.append((b0, 4.2, p, 122, 1))
            continue
        for qb_o, dur_o in [(0.0, 0.9), (1.0, 0.45), (1.5, 0.45), (2.0, 0.9), (3.0, 0.85)]:
            riff_ev.append((b0 + qb_o, dur_o, r, 118, 1))
            riff_ev.append((b0 + qb_o, dur_o, r + 7, 106, 1))
    riff_st = process_vision_thing_rhythm_wall(
        render_sf_events_to_stereo_44k(riff_ev, ns, bpm, "distortion_guitar", "distortion_guitar", reverb_wet=0.06, seed=5002).mean(axis=1)
    )

    # Cathedral Strings & Harpsichord Cameo (Bars 16-19 Baroque Shred Q-A + Grand Encore 24-35!)
    pad_ev = []
    for bi in list(range(12, 20)) + list(range(24, len(chords))):
        b0 = bi * 4.0
        _, triad = chords[bi]
        dur_p = 4.2 if bi == len(chords) - 1 else 3.9
        for p in triad:
            pad_ev.append((b0, dur_p, p + 12, 84, 1))
        pad_ev.append((b0, dur_p, triad[0], 78, 2))
    strings_st = render_sf_events_to_stereo_44k(pad_ev, ns, bpm, "string_ensemble_1", "rock_organ", reverb_wet=0.40, seed=5003)

    # Lead Guitars: Moore Goth-Blues (12-15), Yngwie 16-nps Hypersphere-ADM Shred (16-19), Twin-Guitar Dig Dug Anthem (24-35)!
    ev_m = [
        (12*4 + 0.0, 0.45, 74, 106, 0.0,  0.0, "auto",  -2.0, True,  "up",      "none",      False),
        (12*4 + 0.5, 0.45, 77, 108, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),
        (12*4 + 1.0, 2.75, 79, 118, 2.0, 28.0, "hard",   0.0, False, "up",      "octave_2f", False), # G5->A5
        (13*4 + 0.0, 0.45, 81, 112, 0.0,  0.0, "auto",   0.0, False, "up",      "none",      False),
        (13*4 + 0.5, 0.45, 79, 108, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),
        (13*4 + 1.0, 2.70, 77, 114, 0.28,28.0, "auto",   0.0, False, "curl",    "none",      False),
        (14*4 + 0.0, 2.40, 79, 118, 2.0, 28.0, "hard",   0.0, True,  "release", "none",      False),
        (14*4 + 2.5, 0.45, 77, 106, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),
        (14*4 + 3.0, 0.45, 76, 104, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),
        (15*4 + 0.0, 3.70, 72, 120, 2.0, 28.0, "hard",   0.0, True,  "up",      "fifth_3f",  False), # C5->D5!
    ]
    ev_y = []
    y_pal = models["yngwie"]["gen_adms"][:2]
    cp = 74
    step_y = 0.145
    for ph, sb in enumerate([16, 18]):
        b0 = sb * 4.0
        t = 0.0
        run_ivs = []
        while len(run_ivs) < 46:
            run_ivs.extend(sample_semitones_hs_adm2(y_pal[ph % len(y_pal)], rng, temp=0.82))
        for ki, iv in enumerate(run_ivs):
            if t >= 6.3:
                break
            nxt = snap_to_scale(cp + iv, 2, D_HARM_MIN, 62, 88)
            if nxt == cp:
                nxt = snap_to_scale(cp + (2 if cp < 84 else -2), 2, D_HARM_MIN, 62, 88)
            cp = nxt
            ev_y.append((b0 + t, step_y * 0.96, cp, 110 if ki % 4 == 0 else 99,
                         0.0, 0.0, "auto" if ki % 3 == 0 else "legato", 0.0, False, "up", "none", False))
            t += step_y
        ev_y.append((b0 + t, 1.55, 84 if ph == 1 else 79, 120, 2.0, 26.0, "hard", 0.0, False, "up", "fifth_3f" if ph == 1 else "octave_2f", False))
        cp = (86 if ph == 1 else 81)

    # Grand Encore Twin-Guitar Anthem (Bars 24-35)
    for bi in range(24, 35):
        b0 = bi * 4.0
        for t, d, rel_p, v in dd_blocks[bi % len(dd_blocks)]["lead_rel"]:
            p = snap_to_scale(62 + rel_p, 2, D_HARM_MIN, 62, 84)
            ev_m.append((b0 + t, min(0.45, d), p, 114, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
            ev_y.append((b0 + t, min(0.45, d), snap_to_scale(p + 3, 2, D_HARM_MIN, 65, 87), 110, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
    ev_m.append((35 * 4.0, 4.4, 72, 122, 2.0, 28.0, "hard", 0.0, True, "up", "fifth_3f", False))
    ev_y.append((35 * 4.0, 4.4, 79, 120, 2.0, 28.0, "hard", 0.0, True, "up", "octave_2f", False))

    s_m = process_world_rig(gtr.render_guitarset_human_voice(ev_m, ns, bpm, "moore",  seed=5101), "santana_boogie")
    s_y = process_world_rig(gtr.render_guitarset_human_voice(ev_y, ns, bpm, "yngwie", seed=5102), "yngwie_fast_shred")

    mix = np.zeros((ns, 2), dtype=np.float32)
    mix += dr_st * 0.54
    mix[:, 0] += bs_mo * 0.42
    mix[:, 1] += bs_mo * 0.42
    mix += arp_st * 0.42
    mix += riff_st * 0.48
    mix += strings_st * 0.30
    place_stereo(mix, s_m.mean(axis=1), 0, gain=0.88, pan=-0.55)
    place_stereo(mix, s_y.mean(axis=1), 0, gain=0.86, pan=+0.55)
    mix += 0.12 * (s_m + s_y)
    mix[:, 0] += sid_44k * 0.44
    mix[:, 1] += sid_44k * 0.44

    tag = "05_vision_dug_sisters_x_digdug_celebration_encore"
    wav_p = os.path.join(WAV_DIR, f"{tag}.wav")
    mp3_p = os.path.join(MP3_DIR, f"{tag}.mp3")
    mastered = master_save(mix, wav_p)
    wav_file_to_mp3(wav_p, mp3_p)
    rms = float(np.sqrt(np.mean(mastered ** 2)))
    peak = float(np.max(np.abs(mastered)))
    dur_s = round(len(mastered) / float(SR), 2)
    print(f"  Rendered Track 5: {dur_s:.1f}s | rms={rms:.3f} peak={peak:.3f}", flush=True)
    return dict(
        tag=tag, title="Track 5: Vision Dug (Sisters of Mercy x Dig Dug Celebration Encore)",
        wav=f"wavs/{tag}.wav", mp3=f"mp3s/{tag}.mp3", bpm=bpm, dur_s=dur_s,
        desc="36 bars @ 126 BPM, D Minor: Doktor Avalanche + goth chorus shimmer + heavy power riff + "
             "1982 C64 6581 SID Dig Dug hook + GuitarSet-calibrated blues & 16-nps shred grand encore!",
    )


def update_jukebox_and_summary(new_tracks: list):
    sum_p = os.path.join(OUT_DIR, "digdug_v3_summary.json")
    data = json.load(open(sum_p)) if os.path.exists(sum_p) else {"tracks": []}
    existing = [t for t in data["tracks"] if t["tag"] not in {nt["tag"] for nt in new_tracks}]
    all_tracks = existing + new_tracks
    data["band"] = "Autoseed & Hierarchical Self-Abstractors (feat. Splintered Hyperspheres)"
    data["tracks"] = all_tracks
    with open(sum_p, "w") as f:
        json.dump(data, f, indent=2)

    html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Autoseed &amp; Hierarchical Self-Abstractors (feat. Splintered Hyperspheres)</title>
<style>
  body { background:#090d18; color:#e2e8f0; font-family:system-ui,sans-serif; max-width:880px; margin:2rem auto; padding:0 1rem; }
  .band { color:#c084fc; font-size:0.86rem; text-transform:uppercase; letter-spacing:0.12em; font-weight:700; margin-bottom:0.25rem; }
  h1 { color:#7dd3fc; font-size:1.55rem; margin:0 0 0.45rem 0; }
  .sub { color:#94a3b8; font-size:0.92rem; margin-bottom:1.4rem; line-height:1.45; }
  .card { background:#131c31; border:1px solid #334155; border-radius:12px; padding:1.1rem 1.3rem; margin:1.05rem 0; }
  .card.goth { border-color:#7e22ce; background:linear-gradient(135deg, #16132b 0%, #111827 100%); }
  .title { font-weight:700; color:#38bdf8; font-size:1.06rem; margin-bottom:0.35rem; }
  .card.goth .title { color:#d8b4fe; }
  .meta { color:#94a3b8; font-size:0.84rem; margin-bottom:0.45rem; }
  .desc { color:#cbd5e1; font-size:0.91rem; line-height:1.45; margin-bottom:0.75rem; }
  audio { width:100%; }
</style></head>
<body>
  <div class="band">Autoseed &amp; Hierarchical Self-Abstractors (feat. Splintered Hyperspheres)</div>
  <h1>Debut EP: Dig Dug v3 &amp; Signal Thing (Goth Celebration Encore)</h1>
  <div class="sub">Count-Space Hypersphere-ADM-2 &bull; Fixed Layer-Cake v0.1.8 &bull; HASA Wave-0 Chord-Locked Harmony &bull; GuitarSet-Calibrated Human Guitar Physics (4.45 Hz vibrato, 273 ms clean-ring onset, &plusmn;31&cent; bloom) &bull; Doktor Avalanche Gated-Snare Drum Machine &bull; 1982 C64 6581 SID &amp; Concert Harpsichord/Piano.</div>
"""
    for tr in all_tracks:
        cls = "card goth" if ("signal_thing" in tr["tag"] or "vision_dug" in tr["tag"]) else "card"
        html += f"""  <div class="{cls}">
    <div class="title">{tr['title']}</div>
    <div class="meta">{tr['bpm']} BPM &bull; {tr['dur_s']}s</div>
    <div class="desc">{tr['desc']}</div>
    <audio controls preload="metadata">
      <source src="{tr['mp3']}" type="audio/mpeg">
      <source src="{tr['wav']}" type="audio/wav">
    </audio>
  </div>\n"""
    html += "</body></html>\n"
    jp = os.path.join(OUT_DIR, "jukebox.html")
    with open(jp, "w") as f:
        f.write(html)
    print(f"  Updated branded 5-track jukebox -> {jp}", flush=True)


def main():
    t0 = time.time()
    models, _ = build_all_hypersphere_adm_models()
    gtr    = GuitarSetCalibratedBluesEngine()
    doktor = DoktorAvalancheDrums()
    bass   = RealGrowlyBass()

    t4 = render_track_4_signal_thing_goth_anthem(gtr, doktor, bass)
    t5 = render_track_5_vision_dug_encore(models, gtr, doktor, bass)
    update_jukebox_and_summary([t4, t5])
    print(f"\nGOTH CELEBRATION ENCORE COMPLETE ({round(time.time() - t0, 1)}s)!", flush=True)


if __name__ == "__main__":
    main()
