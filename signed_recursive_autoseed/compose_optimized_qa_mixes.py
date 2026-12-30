#!/usr/bin/env python3
"""
Mix-Optimized, High-Similarity Question -> Answer (Q->A) Composition Suite
Driven directly by our Discovered Abstract Feature-Space Q->A Crystal Operator!

Uses the exact 5 universal relational Q->A laws peeled by Layer-Cake across 4,976 real guitarist
pairs (Z up to +27.9σ) and 869 real classical pairs (Z up to +8.4σ):
  1. `boundary_pitch_prox`  (A_start catches Q_end cleanly within ~2-4 st)
  2. `abs_register_match`   (A answers in Q's tessitura — zero jarring octave teleport)
  3. `interval_dist_sim`    (A echoes Q's intervallic vocabulary)
  4. `density_match`        (A matches Q's rhythmic energy ~0.8-1.25x — zero whiplash!)
  5. `pitch_class_jaccard` + `head_interval_sim` + `contour_corr` + cadential closure!

AND upgrades studio mixing with true spectral carving + envelope sidechain ducking of backing beds
whenever Q or A speaks (clean stereo Q-left / A-right stage, zero midrange mud!):

  Mix 1: `01_dark_arena_qa_sisters_goth_x_gary_moore.wav` (36 bars @ 120 BPM, E minor, ~72s)
         High-similarity dark-minor rock Q->A: Sisters of Mercy Goth Riff/Chorus (Q, Left) <->
         GuitarSet-Calibrated Gary Moore Dark Blues-Rock (A, Right) over Doktor Avalanche!
  Mix 2: `02_baroque_shred_qa_vivaldi_harpsichord_x_yngwie_evh.wav` (36 bars @ 132 BPM, D harm min, ~66s)
         High-similarity cross-era Q->A: Vivaldi/Mozart Harpsichord (Q, Left) <->
         Yngwie/EVH Neoclassical Guitar (A, Right) selected by our Abstract Q->A Crystal Operator!
  Mix 3: `03_arcade_classical_qa_c64_digdug_x_mozart_vivaldi_bridged.wav` (32 bars @ 132 BPM, C major, ~59s)
         Bridging distant styles via the Discovered Q->A Operator: C64 6581 SID Dig Dug (Q, Left) <->
         Q->A-Operator-Matched Real Mozart & Vivaldi Piano/Harpsichord (A, Right) + Unified Coda!
"""

import glob
import json
import math
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import pedalboard as pb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SCALE_HIER_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (SCALE_HIER_ROOT, REPO_ROOT, AUTOSEED_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

# Pre-load v0.1.8 autoseed_graph first
import autoseed_graph.layer_cake  # noqa: F401
from signed_recursive_autoseed.guitarset_calibrated_blues_and_lc_fix import (
    GuitarSetCalibratedBluesEngine,
)
from run_track_ag_joint_motifs_mixtype_c64_sid import (
    MIDI_CANON, build_digdug_authentic_joint_blocks, extract_joint_bar_blocks_from_midi,
)
from run_track_ap_g3_duet_and_trio_authentic import (
    SR, RealGrowlyBass, MultiSampleKeyboards, place_stereo, run_pb, master_save,
)
from run_track_ar_world_summit_fast_shred import (
    WorldPercussionDrums, process_world_rig, render_world_bass,
)
from run_track_aq_long_qa_g3_contrast import render_organ_pad_simple
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import snap_to_scale
from signed_recursive_autoseed.digdug_v2_classical_and_guitar_heroes_pwm_layer_cake import wav_file_to_mp3
from signed_recursive_autoseed.compose_digdug_v3_classical_and_guitar import (
    render_sf_events_to_stereo_44k, render_sid_44k_padded,
)
from signed_recursive_autoseed.compose_3tier_hypersphere_adm_soundbites import (
    D_HARM_MIN, D_NAT_MIN, build_all_hypersphere_adm_models, sample_semitones_hs_adm2,
)
from signed_recursive_autoseed.compose_sisters_vision_thing_celebration import (
    E_NAT_MIN, DoktorAvalancheDrums, process_goth_chorus_arpeggio,
    process_vision_thing_rhythm_wall, render_postpunk_8th_bass,
)
from signed_recursive_autoseed.discover_abstract_qa_operator_and_style_map import (
    QA_FEAT_NAMES, extract_qa_relational_features,
)

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "abstract_qa_operator_and_mixes")
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)


# ==============================================================================
# 1. DISCOVERED ABSTRACT Q->A CRYSTAL SCORER & STUDIO MIXING / DUCKING HELPERS
# ==============================================================================
# Exact Layer-Cake peeled universal Q->A weights (from 4,976 real guitar + 869 real classical pairs!)
QA_CRYSTAL_WEIGHTS = {
    "boundary_pitch_prox":    0.20,
    "abs_register_match":     0.19,
    "interval_dist_sim":      0.18,
    "pitch_class_jaccard":    0.14,
    "density_match":          0.14,
    "head_interval_sim":      0.08,
    "contour_corr":           0.05,
    "cadential_closure_gain": 0.06,
    "a_tonic_landing":        0.04,
}
QA_IDX = {nm: i for i, nm in enumerate(QA_FEAT_NAMES)}


def score_abstract_qa_pair(q_notes: List[Tuple[float, float, int]],
                           a_notes: List[Tuple[float, float, int]],
                           tonic_pc: int) -> float:
    """Scores candidate Answer `A` given Question `Q` using our discovered universal Q->A crystal!"""
    if len(q_notes) < 2 or len(a_notes) < 2:
        return -9.0
    vec = extract_qa_relational_features(q_notes, a_notes, tonic_pc)
    sc = sum(w * float(vec[QA_IDX[k]]) for k, w in QA_CRYSTAL_WEIGHTS.items())
    return float(sc)


def smooth_envelope_duck(bed: np.ndarray, lead_mono: np.ndarray, duck_db: float = -3.8,
                         win_ms: float = 110.0) -> np.ndarray:
    """Smooth studio sidechain ducking: gently lowers backing bed by `duck_db` ONLY when the
    lead Q/A voice is active, eliminating midrange crowding without pumping artifacts!"""
    n = min(len(bed), len(lead_mono))
    win = max(16, int(win_ms / 1000.0 * SR))
    # Fast box-filter RMS envelope via cumulative sum
    sq = np.square(lead_mono[:n].astype(np.float64))
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    half = win // 2
    idx_hi = np.minimum(n, np.arange(n) + half)
    idx_lo = np.maximum(0, np.arange(n) - half)
    rms = np.sqrt(np.maximum(0.0, (cs[idx_hi] - cs[idx_lo]) / np.maximum(1, idx_hi - idx_lo)))
    # Smooth soft-knee activity curve in [0, 1]
    act = np.clip((rms - 0.015) / 0.075, 0.0, 1.0)
    min_gain = 10.0 ** (duck_db / 20.0)
    gain = (1.0 - act * (1.0 - min_gain)).astype(np.float32)
    out = bed.copy()
    if out.ndim == 2:
        out[:n, 0] *= gain
        out[:n, 1] *= gain
    else:
        out[:n] *= gain
    return out


def carve_midrange_bed(st: np.ndarray, hp_hz: float = 130.0, lp_hz: float = 4200.0) -> np.ndarray:
    """Clean spectral carving for rhythm beds so Q/A lead voices sit in crystal-clear 3D space."""
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=hp_hz),
        pb.LowpassFilter(cutoff_frequency_hz=lp_hz),
    ])
    return run_pb(board, st)


def carve_lead_clarity(st: np.ndarray, bpm: float, delay_mix: float = 0.14, rev_wet: float = 0.22) -> np.ndarray:
    """Studio lead polish: tight low-cut at 175 Hz (zero mud) + warm air + subtle stereo glue."""
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=175.0),
        pb.LowpassFilter(cutoff_frequency_hz=6800.0),
        pb.Delay(delay_seconds=(60.0 / bpm) * 0.75, feedback=0.22, mix=delay_mix),
        pb.Reverb(room_size=0.58, damping=0.40, wet_level=rev_wet, dry_level=0.92, width=0.90),
    ])
    return run_pb(board, st)


# ==============================================================================
# MIX 1: DARK ARENA Q->A — SISTERS OF MERCY GOTH (Q, LEFT) <-> GARY MOORE (A, RIGHT)!
# ==============================================================================
def render_mix_1_dark_arena_qa(gtr, doktor: DoktorAvalancheDrums, bass: RealGrowlyBass) -> dict:
    print("\n================ [MIX 1/3] DARK ARENA Q->A: SISTERS GOTH (Q) <-> GARY MOORE (A) (36 bars @ 120 BPM) ================", flush=True)
    bpm = 120.0
    Em = (40, [52, 55, 59]); D  = (38, [50, 54, 57]); C  = (36, [48, 52, 55])
    G  = (43, [55, 59, 62]); B7 = (47, [47, 51, 54]); Am = (45, [45, 48, 52])

    chords = (
        [Em, Em, D, C] +                 # 0-3:   Doktor Avalanche + 8th Bass + Shimmering Goth Chorus Intro
        [Em, D, C, B7] +                 # 4-7:   Q1 (Bars 4-5, Left Goth) -> A1 (Bars 6-7, Right Moore)!
        [Em, C, G, D] +                  # 8-11:  Q2 (Bars 8-9, Left Goth) -> A2 (Bars 10-11, Right Moore)!
        [Em, D, C, B7] + [Am, C, D, Em] +# 12-19: 4-Bar Deep Q3 (Bars 12-15, Left Goth) -> 4-Bar Deep A3 (Bars 16-19, Right Moore)!
        [Em, D, C, B7] +                 # 20-23: Tribal Floor-Tom Breakdown: Crisp 2-Bar Q4 (20-21) -> A4 (22-23)!
        [Em, C, G, D] + [Em, C, D, B7] + # 24-31: Fast 2-Bar Volleys (24-27) -> Harmonized Twin-Guitar Arena Chorus (28-31)!
        [Em, D, C, Em]                   # 32-35: Unified Goth-Blues Climax & Final Ringing E5 3f Feedback!
    )
    sections = (
        ["intro"] * 4 + ["verse"] * 8 + ["chorus"] * 8 +
        ["bridge_toms"] * 4 + ["chorus"] * 8 + ["outro"] * 4
    )
    ns = int((len(chords) * 4.0 + 5.5) * (60.0 / bpm) * SR)

    dr_st = doktor.render_doktor_avalanche(sections, bpm, ns, seed=4010)
    bs_mo = render_postpunk_8th_bass(chords, sections, bpm, ns, bass)

    # Clean shimmering Boss-CE2 goth chorus arpeggio (carved cleanly so it frames the Q/A dialogue!)
    arp_ev = []
    for bi in range(2, len(chords)):
        b0 = bi * 4.0
        _, triad = chords[bi]
        if bi == len(chords) - 1:
            for p in triad:
                arp_ev.append((b0, 4.0, p + 12, 88, 1))
            continue
        pat = [triad[0] + 12, triad[2] + 12, triad[1] + 12, triad[0] + 24,
               triad[2] + 12, triad[1] + 12, triad[2] + 12, triad[0] + 12]
        for k, ap in enumerate(pat):
            arp_ev.append((b0 + k * 0.5, 0.72, int(ap), 86 if k % 2 == 0 else 72, 1))
    arp_st = carve_midrange_bed(
        process_goth_chorus_arpeggio(
            render_sf_events_to_stereo_44k(arp_ev, ns, bpm, "electric_guitar_clean", "electric_guitar_clean", reverb_wet=0.10, seed=4011),
            bpm,
        ),
        hp_hz=280.0, lp_hz=5800.0,
    )

    # Tight Vision-Thing rhythm power-chord bed (carved & ducked cleanly under Q/A!)
    riff_ev = []
    for bi in range(4, len(chords)):
        if sections[bi] == "bridge_toms":
            continue
        b0 = bi * 4.0
        r = chords[bi][0] + 12
        if bi == len(chords) - 1:
            for p in (52, 59, 64):
                riff_ev.append((b0, 4.2, p, 120, 1))
            continue
        for qb_o, dur_o in [(0.0, 0.85), (1.5, 0.42), (2.0, 0.85), (3.0, 0.80)]:
            riff_ev.append((b0 + qb_o, dur_o, r, 114, 1))
            riff_ev.append((b0 + qb_o, dur_o, r + 7, 102, 1))
    riff_st = carve_midrange_bed(
        process_vision_thing_rhythm_wall(
            render_sf_events_to_stereo_44k(riff_ev, ns, bpm, "distortion_guitar", "distortion_guitar", reverb_wet=0.05, seed=4012).mean(axis=1)
        ),
        hp_hz=120.0, lp_hz=3600.0,
    )

    # Subtle cathedral strings ONLY in Chorus & Outro (carved high-cut so they stay lush & warm!)
    pad_ev = []
    for bi in list(range(12, 20)) + list(range(24, len(chords))):
        b0 = bi * 4.0
        _, triad = chords[bi]
        for p in triad:
            pad_ev.append((b0, 3.9, p + 12, 76, 1))
    strings_st = carve_midrange_bed(
        render_sf_events_to_stereo_44k(pad_ev, ns, bpm, "string_ensemble_1", "rock_organ", reverb_wet=0.38, seed=4013),
        hp_hz=240.0, lp_hz=3400.0,
    )

    # Q (LEFT: Sisters Goth Lead — open minor-key phrases ending on tension B/F#/D)
    # A (RIGHT: GuitarSet Gary Moore — catches Q's exact ending pitch, echoes opening head & matched density, resolves to E/G!)
    ev_Q, ev_A = [], []
    qa_scores = []

    def _add_qa_exchange(q_list: list, a_list: list):
        ev_Q.extend(q_list)
        ev_A.extend(a_list)
        qn = [(e[0], e[1], int(e[2] + (round(e[4]) if e[9] == "up" else 0))) for e in q_list]
        an = [(e[0], e[1], int(e[2] + (round(e[4]) if e[9] == "up" else 0))) for e in a_list]
        qa_scores.append(score_abstract_qa_pair(qn, an, tonic_pc=4))

    # Exchange 1 (Bars 4-5 Q -> Bars 6-7 A): Open question rising E5->G5->F#5->D5 -> Answer catches D5, echoes head, bends D5->E5!
    _add_qa_exchange(
        [
            (4*4+0.0, 1.0, 64, 108, 0.0, 22.0, "hard", -2.0, True,  "up", "none", False), # E4
            (4*4+1.0, 0.5, 67, 106, 0.0,  0.0, "legato",0.0, False, "up", "none", False), # G4
            (4*4+1.5, 1.5, 66, 110, 0.0, 24.0, "auto",  0.0, False, "up", "none", False), # F#4
            (5*4+0.0, 1.0, 67, 110, 0.0,  0.0, "auto",  0.0, False, "up", "none", False), # G4
            (5*4+1.0, 2.6, 71, 114, 0.0, 26.0, "hard",  0.0, False, "up", "octave_2f", False), # Open Question on B4 (5th)!
        ],
        [
            (6*4+0.0, 1.0, 71, 110, 0.0,  0.0, "auto",  0.0, False, "up", "none", False), # Handshake! Catches B4 (dist=0!)
            (6*4+1.0, 0.5, 74, 112, 0.0,  0.0, "legato",0.0, False, "up", "none", False), # Echoes +3 head (B->D)!
            (6*4+1.5, 1.5, 72, 114, 0.0, 26.0, "auto",  0.0, False, "up", "none", False), # Echoes -1/-2 step (C5)!
            (7*4+0.0, 0.8, 71, 110, 0.0,  0.0, "legato",0.0, False, "up", "none", False), # B4
            (7*4+1.0, 2.7, 74, 120, 2.0, 28.0, "hard",  0.0, True,  "up", "fifth_3f", False), # Resolves D5->E5 (Tonic + longer hold)!
        ],
    )

    # Exchange 2 (Bars 8-9 Q -> Bars 10-11 A): Rising dark goth hook -> Parallel Moore answer bending A5->B5 -> E5!
    _add_qa_exchange(
        [
            (8*4+0.0, 0.9, 67, 110, 0.0,  0.0, "hard",  0.0, True,  "up", "none", False), # G4
            (8*4+1.0, 0.5, 71, 112, 0.0,  0.0, "legato",0.0, False, "up", "none", False), # B4
            (8*4+1.5, 1.8, 72, 114, 0.0, 24.0, "auto",  0.0, False, "up", "none", False), # C5
            (9*4+0.0, 0.9, 71, 110, 0.0,  0.0, "auto",  0.0, False, "up", "none", False), # B4
            (9*4+1.0, 2.5, 74, 116, 0.0, 26.0, "hard",  0.0, False, "up", "octave_2f", False), # Open Question on D5 (b7)!
        ],
        [
            (10*4+0.0, 0.9, 74, 112, 0.0,  0.0, "auto",  0.0, False, "up", "none", False), # Handshake! Catches D5!
            (10*4+1.0, 0.5, 76, 114, 0.0,  0.0, "legato",0.0, False, "up", "none", False), # E5
            (10*4+1.5, 1.8, 79, 118, 0.0, 28.0, "hard",  0.0, False, "up", "octave_2f", False), # G5 (3rd!)
            (11*4+0.0, 0.9, 78, 114, 1.0,  0.0, "auto",  0.0, False, "up", "none", False), # F#5->G5 half-step weep
            (11*4+1.0, 2.8, 76, 120, 0.0, 28.0, "hard",  0.0, True,  "up", "fifth_3f", False), # Resolves cleanly to E5 Tonic!
        ],
    )

    # Exchange 3 (4-Bar Deep Dialogue: Bars 12-15 Q -> Bars 16-19 A): Full arena chorus Q->A!
    _add_qa_exchange(
        [
            (12*4+0.0, 1.2, 76, 114, 0.0, 24.0, "hard",  -2.0, True,  "up", "octave_2f", False),
            (12*4+1.5, 0.5, 79, 112, 0.0,  0.0, "legato", 0.0, False, "up", "none", False),
            (12*4+2.0, 1.8, 78, 114, 0.0, 26.0, "auto",   0.0, False, "up", "none", False),
            (13*4+0.0, 1.2, 76, 112, 0.0,  0.0, "hard",   0.0, False, "up", "none", False),
            (13*4+1.5, 0.5, 74, 110, 0.0,  0.0, "legato", 0.0, False, "up", "none", False),
            (13*4+2.0, 1.8, 79, 116, 0.0, 26.0, "hard",   0.0, False, "up", "octave_2f", False),
            (14*4+0.0, 1.0, 76, 112, 0.0,  0.0, "auto",   0.0, False, "up", "none", False),
            (14*4+1.0, 0.8, 74, 110, 0.0,  0.0, "legato", 0.0, False, "up", "none", False),
            (14*4+2.0, 1.8, 72, 114, 0.0, 24.0, "auto",   0.0, False, "up", "none", False),
            (15*4+0.0, 3.5, 71, 118, 0.0, 28.0, "hard",   0.0, True,  "up", "fifth_3f", False), # Open dominant B4!
        ],
        [
            (16*4+0.0, 1.0, 72, 112, 0.0,  0.0, "auto",   0.0, False, "up", "none", False), # Handshake (+1 st from B4 -> C5 over Am!)
            (16*4+1.2, 0.6, 76, 114, 0.0,  0.0, "legato", 0.0, False, "up", "none", False), # Echoes +4/+3 head
            (16*4+2.0, 1.8, 74, 116, 2.0, 28.0, "hard",   0.0, False, "up", "release", False), # Weeping D5->E5->D5!
            (17*4+0.0, 1.0, 76, 114, 0.0,  0.0, "auto",   0.0, False, "up", "none", False),
            (17*4+1.2, 0.6, 79, 116, 0.0,  0.0, "legato", 0.0, False, "up", "none", False),
            (17*4+2.0, 1.8, 81, 120, 2.0, 28.0, "hard",   0.0, True,  "up", "octave_2f", False), # A5->B5 soaring bend!
            (18*4+0.0, 0.8, 79, 114, 0.0,  0.0, "auto",   0.0, False, "up", "none", False),
            (18*4+1.0, 0.8, 78, 112, 0.0,  0.0, "legato", 0.0, False, "up", "none", False),
            (18*4+2.0, 1.8, 74, 116, 2.0, 28.0, "hard",   0.0, False, "up", "none", False),     # D5->E5
            (19*4+0.0, 3.8, 76, 122, 0.0, 30.0, "hard",   0.0, True,  "up", "fifth_3f", False), # Definitive Tonic E5 + 3f bloom!
        ],
    )

    # Exchange 4 (Tribal Floor-Tom Breakdown: Bars 20-21 Q -> Bars 22-23 A): Intimate shadowy dialogue!
    _add_qa_exchange(
        [
            (20*4+0.0, 0.6, 71, 108, 0.0, 0.0, "auto",   0.0, False, "up", "none", False),
            (20*4+0.7, 0.6, 74, 110, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
            (20*4+1.5, 2.1, 76, 114, 0.0,26.0, "hard",   0.0, False, "up", "none", False),
            (21*4+0.0, 0.8, 74, 110, 0.0, 0.0, "auto",   0.0, False, "up", "none", False),
            (21*4+1.0, 2.6, 78, 116, 0.0,26.0, "hard",   0.0, False, "up", "octave_2f", False), # F#5 tension!
        ],
        [
            (22*4+0.0, 0.6, 76, 112, 0.0, 0.0, "auto",   0.0, False, "up", "none", False), # Handshake (-2 st from F#5 -> E5)
            (22*4+0.7, 0.6, 79, 114, 0.0, 0.0, "legato", 0.0, False, "up", "none", False), # Echoes +3 head!
            (22*4+1.5, 2.1, 81, 118, 2.0,28.0, "hard",   0.0, True,  "up", "octave_2f", False), # A5->B5
            (23*4+0.0, 0.8, 79, 114, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
            (23*4+1.0, 2.7, 74, 120, 2.0,28.0, "hard",   0.0, True,  "up", "fifth_3f", False), # D5->E5 tonic resolve!
        ],
    )

    # Exchange 5 (Fast 2-Bar Volleys Bars 24-27) + Unified Harmonized Finale (Bars 28-35)!
    _add_qa_exchange(
        [
            (24*4+0.0, 0.5, 76, 114, 0.0, 0.0, "hard", 0.0, False, "up", "none", False),
            (24*4+0.5, 0.5, 79, 114, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
            (24*4+1.0, 2.6, 83, 118, 0.0,26.0, "hard", 0.0, False, "up", "octave_2f", False), # B5
            (25*4+0.0, 3.4, 81, 116, 0.0,26.0, "auto", 0.0, False, "up", "none", False),      # A5
        ],
        [
            (26*4+0.0, 0.5, 83, 116, 0.0, 0.0, "hard", 0.0, False, "up", "none", False),      # Handshake (+2 st -> B5!)
            (26*4+0.5, 0.5, 84, 116, 0.0, 0.0, "legato", 0.0, False, "up", "none", False),
            (26*4+1.0, 2.6, 86, 122, 2.0,28.0, "hard", 0.0, True,  "up", "octave_2f", False), # D6->HIGH E6!
            (27*4+0.0, 3.6, 83, 120, 0.0,28.0, "hard", 0.0, False, "up", "fifth_3f", False),
        ],
    )

    # Bars 28-35: BOTH guitars unite in soaring E-minor harmonized 3rds for the final anthem!
    e_grid = sorted([12 * o + pc for o in range(3, 8) for pc in E_NAT_MIN])
    fin_main = [
        (28*4+0.0, 1.4, 76, 116, 0.0, 26.0, "hard", 0.0, True,  "up", "octave_2f", False),
        (28*4+1.5, 0.5, 79, 112, 0.0,  0.0, "legato",0.0,False, "up", "none", False),
        (28*4+2.0, 1.8, 78, 116, 0.0, 26.0, "auto", 0.0, False, "up", "none", False),
        (29*4+0.0, 1.4, 76, 114, 0.0,  0.0, "hard", 0.0, False, "up", "none", False),
        (29*4+1.5, 0.5, 74, 112, 0.0,  0.0, "legato",0.0,False, "up", "none", False),
        (29*4+2.0, 1.9, 79, 118, 0.0, 28.0, "hard", 0.0, False, "up", "octave_2f", False),
        (30*4+0.0, 1.4, 83, 120, 0.0, 28.0, "hard", 0.0, True,  "up", "octave_2f", False),
        (30*4+1.5, 0.5, 81, 114, 0.0,  0.0, "legato",0.0,False, "up", "none", False),
        (30*4+2.0, 1.8, 79, 116, 0.0, 26.0, "auto", 0.0, False, "up", "none", False),
        (31*4+0.0, 3.8, 86, 122, 2.0, 30.0, "hard", 0.0, True,  "up", "fifth_3f", False), # D6->E6!
        (32*4+0.0, 1.8, 79, 116, 0.0, 26.0, "hard", 0.0, False, "up", "none", False),
        (32*4+2.0, 1.8, 78, 116, 0.0, 26.0, "auto", 0.0, False, "up", "none", False),
        (33*4+0.0, 1.8, 74, 116, 0.0, 26.0, "auto", 0.0, False, "up", "none", False),
        (33*4+2.0, 1.8, 72, 116, 0.0, 26.0, "auto", 0.0, False, "up", "none", False),
        (34*4+0.0, 3.8, 74, 120, 2.0, 28.0, "hard", 0.0, True,  "up", "octave_2f", False), # D5->E5
        (35*4+0.0, 4.4, 76, 122, 0.0, 30.0, "hard", 0.0, True,  "up", "fifth_3f", False),  # Ringing E5!
    ]
    for e in fin_main:
        ev_Q.append(e)
        idx = min(range(len(e_grid)), key=lambda i: abs(e_grid[i] - e[2]))
        p_h = e_grid[max(0, idx - 2)]  # Warm lower 3rd harmony
        ev_A.append((e[0], e[1], p_h, int(e[3] * 0.92), e[4], e[5], e[6], e[7], False, e[9], "none", False))

    s_Q = carve_lead_clarity(process_world_rig(gtr.render_guitarset_human_voice(ev_Q, ns, bpm, "santana", seed=4021), "santana_boogie"), bpm, delay_mix=0.18, rev_wet=0.26)
    s_A = carve_lead_clarity(process_world_rig(gtr.render_guitarset_human_voice(ev_A, ns, bpm, "moore",   seed=4022), "santana_boogie"), bpm, delay_mix=0.14, rev_wet=0.22)

    lead_bus = np.zeros((ns, 2), dtype=np.float32)
    place_stereo(lead_bus, s_Q.mean(axis=1), 0, gain=0.92, pan=-0.46)
    place_stereo(lead_bus, s_A.mean(axis=1), 0, gain=0.96, pan=+0.46)
    lead_bus += 0.14 * (s_Q + s_A)
    lead_mono = lead_bus.mean(axis=1)

    # Dynamic studio ducking of rhythm bed & chorus shimmer whenever Q or A speaks!
    riff_ducked = smooth_envelope_duck(riff_st, lead_mono, duck_db=-4.2)
    arp_ducked  = smooth_envelope_duck(arp_st,  lead_mono, duck_db=-3.2)
    str_ducked  = smooth_envelope_duck(strings_st, lead_mono, duck_db=-3.5)

    mix = np.zeros((ns, 2), dtype=np.float32)
    mix += dr_st * 0.54
    mix[:, 0] += bs_mo * 0.42
    mix[:, 1] += bs_mo * 0.42
    mix += arp_ducked * 0.46
    mix += riff_ducked * 0.48
    mix += str_ducked * 0.30
    mix += lead_bus * 0.94

    tag = "01_dark_arena_qa_sisters_goth_x_gary_moore"
    wav_p, mp3_p = os.path.join(WAV_DIR, f"{tag}.wav"), os.path.join(MP3_DIR, f"{tag}.mp3")
    mastered = master_save(mix, wav_p)
    wav_file_to_mp3(wav_p, mp3_p)
    dur_s = round(len(mastered) / float(SR), 2)
    mean_qa = round(float(np.mean(qa_scores)), 3)
    print(f"  Rendered Mix 1: {dur_s:.1f}s | Mean Abstract Q->A Crystal Score = {mean_qa:+.3f}!", flush=True)
    return dict(
        tag=tag, title="Mix 1: Dark Arena Q->A — Sisters of Mercy Goth (Q) <-> Gary Moore (A)",
        wav=f"wavs/{tag}.wav", mp3=f"mp3s/{tag}.mp3", bpm=bpm, dur_s=dur_s, qa_crystal_score=mean_qa,
        desc="36 bars @ 120 BPM, E Minor (Spectrally Carved & Sidechain-Ducked): Doktor Avalanche + chorus goth shimmer + "
             "stomping rhythm bed duck cleanly underneath Left (Goth Q) <-> Right (GuitarSet Gary Moore A) exchanges "
             "following the discovered boundary-handshake, density-match, and head-echo Q->A laws!",
    )


# ==============================================================================
# MIX 2: BAROQUE SHRED Q->A — VIVALDI HARPSICHORD (Q, LEFT) <-> YNGWIE/EVH (A, RIGHT)!
# ==============================================================================
def render_mix_2_baroque_shred_qa(models: dict, classical: dict, gtr, drums, bass, organ) -> dict:
    print("\n================ [MIX 2/3] BAROQUE SHRED Q->A: VIVALDI HARPSICHORD (Q) <-> YNGWIE/EVH (A) (36 bars @ 132 BPM) ================", flush=True)
    bpm = 132.0
    moz_gen = classical["moz_gen"]
    dd_blocks = classical["dd_blocks"]
    Dm = (50, [50, 53, 57]); Gm = (55, [55, 58, 62]); Bb = (46, [46, 50, 53])
    C  = (48, [48, 52, 55]); A7 = (45, [45, 49, 52]); F  = (53, [53, 57, 60]); Edim = (52, [52, 55, 58])

    chords = (
        [Dm, Gm, C, F] +                 # 0-3:   Pure Baroque Harpsichord Q1 (0-1) <-> Yngwie Neoclassical A1 (2-3)!
        [Bb, Edim, A7, Dm] +             # 4-7:   Band crashes in! Harpsichord Q2 (4-5) <-> Yngwie A2 (6-7)!
        [Dm, C, Bb, A7] * 2 +            # 8-15:  4-Bar Deep Baroque Sequence Q3 (8-11) <-> 4-Bar EVH/Yngwie A3 (12-15)!
        [Dm, Bb, C, A7] +                # 16-19: C64 SID Dig Dug Staccato Bridge Q4 (16-17) <-> Harpsichord A4 (18-19)!
        [Dm, Gm, C, F] + [Bb, Edim, A7, Dm] + # 20-27: Fast 2-Bar Volleys: Harpsichord Q <-> Yngwie A (20-27)!
        [Dm, Gm, Bb, A7] + [Dm, Bb, A7, Dm]   # 28-35: Grand Baroque-Metal Twin Counterpoint Finale (Harpsichord + Guitar)!
    )
    styles = ["blues_quiet"] * 4 + ["shred_fast"] * 12 + ["blues_quiet"] * 4 + ["shred_fast"] * 8 + ["finale_world"] * 8
    ns = int((len(chords) * 4.0 + 5.5) * (60.0 / bpm) * SR)
    rng = np.random.default_rng(172584)

    harpsi_ev = []
    guitar_ev = []
    qa_gains = []

    def _gen_harpsi_question(start_b: int, n_bars: int, step_qb: float = 0.25) -> List[Tuple[float, float, int]]:
        q_notes = []
        cp = 74
        for k in range(n_bars):
            bi = start_b + k
            b0 = bi * 4.0
            root, triad = chords[bi]
            # Crisp Baroque bass line
            for s in range(4):
                harpsi_ev.append((b0 + s * 1.0, 0.85, int(triad[s % len(triad)]), 82, 2))
            ivs = sample_semitones_hs_adm2(moz_gen[bi % len(moz_gen)], rng, temp=0.82)
            t = 0.0
            for idx_i, iv in enumerate(ivs * 3):
                if t >= 3.25:
                    break
                cp = snap_to_scale(cp + iv, 2, D_HARM_MIN, 67, 88)
                harpsi_ev.append((b0 + t, step_qb * 0.92, cp, 100 if idx_i % 4 == 0 else 90, 1))
                q_notes.append((b0 + t, step_qb * 0.92, cp))
                t += step_qb
            # End question on open dominant (A5=81 or C#6=85) on last bar!
            end_p = 81 if k == n_bars - 1 else (triad[2] + 12)
            harpsi_ev.append((b0 + min(3.5, t), 0.55, int(end_p), 104, 1))
            q_notes.append((b0 + min(3.5, t), 0.55, int(end_p)))
            cp = int(end_p)
        return q_notes

    def _gen_qa_optimized_guitar_answer(q_notes: List[Tuple[float, float, int]], start_b: int, n_bars: int,
                                        role: str = "yngwie", step_qb: float = 0.25) -> float:
        """Generates 40 candidate answers using Hypersphere-ADM-2 and picks the ONE maximizing
        our discovered Abstract Q->A Crystal Operator Score (matched density, boundary handshake,
        opening head echo, and tonic closure)!"""
        pal = models[role]["gen_adms"][:3]
        q_end_p = q_notes[-1][2]
        q_head_ivs = [q_notes[i + 1][2] - q_notes[i][2] for i in range(min(4, len(q_notes) - 1))]
        best_ev, best_sc, all_scs = None, -1e9, []
        for ci in range(40):
            rc = np.random.default_rng(80000 + start_b * 100 + ci * 19)
            cand_ev, cand_notes = [], []
            cp = snap_to_scale(q_end_p, 2, D_HARM_MIN, 64, 86)  # Exact boundary handshake!
            for k in range(n_bars):
                bi = start_b + k
                b0 = bi * 4.0
                ivs = (list(q_head_ivs) if k == 0 else []) + sample_semitones_hs_adm2(pal[int(rc.integers(0, len(pal)))], rc, temp=0.84) * 3
                t = 0.0
                end_t = 2.75 if k == n_bars - 1 else 3.75
                for ki, iv in enumerate(ivs):
                    if t >= end_t:
                        break
                    nxt = snap_to_scale(cp + iv, 2, D_HARM_MIN, 62, 88)
                    if nxt == cp:
                        nxt = snap_to_scale(cp + (2 if cp < 84 else -2), 2, D_HARM_MIN, 62, 88)
                    cp = nxt
                    cand_ev.append((b0 + t, step_qb * 0.94, cp, 110 if ki % 4 == 0 else 98,
                                    0.0, 0.0, "auto" if ki % 2 == 0 else "legato", 0.0, False, "up", "none", False))
                    cand_notes.append((b0 + t, step_qb * 0.94, cp))
                    t += step_qb
                if k == n_bars - 1:
                    # Resolve cleanly to Tonic D5 (74) or high D6 (86) via bend!
                    if cp >= 80:
                        cand_ev.append((b0 + t, 1.35, 84, 120, 2.0, 26.0, "hard", 0.0, False, "up", "octave_2f", False))
                        cand_notes.append((b0 + t, 1.35, 86))
                    else:
                        cand_ev.append((b0 + t, 1.35, 74, 118, 0.0, 26.0, "hard", 0.0, False, "up", "octave_2f", False))
                        cand_notes.append((b0 + t, 1.35, 74))
            sc = score_abstract_qa_pair(q_notes, cand_notes, tonic_pc=2)
            all_scs.append(sc)
            if sc > best_sc:
                best_sc = sc
                best_ev = cand_ev
        guitar_ev.extend(best_ev)
        gain = best_sc - float(np.mean(all_scs))
        qa_gains.append((best_sc, gain))
        return best_sc

    # 1. Q1 (0-1) <-> A1 (2-3), Q2 (4-5) <-> A2 (6-7), Deep Q3 (8-11) <-> A3 (12-15)
    q1 = _gen_harpsi_question(0, 2, step_qb=0.25)
    _gen_qa_optimized_guitar_answer(q1, 2, 2, role="yngwie", step_qb=0.25)

    q2 = _gen_harpsi_question(4, 2, step_qb=0.25)
    _gen_qa_optimized_guitar_answer(q2, 6, 2, role="yngwie", step_qb=0.25)

    q3 = _gen_harpsi_question(8, 4, step_qb=0.22)
    _gen_qa_optimized_guitar_answer(q3, 12, 4, role="evh", step_qb=0.22)

    # 2. C64 SID Dig Dug Staccato Bridge (Bars 16-17 Q -> Harpsichord A 18-19!)
    sid_ev = []
    for bi in (16, 17):
        b0 = bi * 4.0
        for t, d, rel_p, v in dd_blocks[bi % len(dd_blocks)]["lead_rel"]:
            sid_ev.append((b0 + t, d, snap_to_scale(62 + rel_p, 2, D_HARM_MIN, 62, 84), 110, 1))
        for p_a in chords[bi][1]:
            sid_ev.append((b0, 3.8, int(p_a), 80, 3))
    _gen_harpsi_question(18, 2, step_qb=0.25)

    # 3. Fast 2-Bar Volleys (Bars 20-27): Harpsichord Q <-> Yngwie 16th-note A!
    q5 = _gen_harpsi_question(20, 2, step_qb=0.18)
    _gen_qa_optimized_guitar_answer(q5, 22, 2, role="yngwie", step_qb=0.18)
    q6 = _gen_harpsi_question(24, 2, step_qb=0.16)
    _gen_qa_optimized_guitar_answer(q6, 26, 2, role="yngwie", step_qb=0.16)

    # 4. Grand Unified Baroque-Metal Finale (Bars 28-35): Harpsichord & Guitar harmonize together!
    fin_mel = [
        (28*4+0.0, 0.5, 74), (28*4+0.5, 0.5, 77), (28*4+1.0, 0.5, 81), (28*4+1.5, 0.5, 82), (28*4+2.0, 1.8, 81),
        (29*4+0.0, 0.5, 79), (29*4+0.5, 0.5, 77), (29*4+1.0, 0.5, 76), (29*4+1.5, 0.5, 77), (29*4+2.0, 1.8, 79),
        (30*4+0.0, 0.5, 81), (30*4+0.5, 0.5, 82), (30*4+1.0, 0.5, 84), (30*4+1.5, 0.5, 82), (30*4+2.0, 1.8, 81),
        (31*4+0.0, 0.5, 79), (31*4+0.5, 0.5, 81), (31*4+1.0, 0.5, 82), (31*4+1.5, 0.5, 85), (31*4+2.0, 1.8, 86),
        (32*4+0.0, 0.5, 86), (32*4+0.5, 0.5, 85), (32*4+1.0, 0.5, 82), (32*4+1.5, 0.5, 81), (32*4+2.0, 1.8, 79),
        (33*4+0.0, 0.5, 77), (33*4+0.5, 0.5, 79), (33*4+1.0, 0.5, 81), (33*4+1.5, 0.5, 82), (33*4+2.0, 1.8, 81),
        (34*4+0.0, 0.5, 81), (34*4+0.5, 0.5, 82), (34*4+1.0, 0.5, 85), (34*4+1.5, 0.5, 86), (34*4+2.0, 1.8, 85),
    ]
    for qb, d, p in fin_mel:
        harpsi_ev.append((qb, d, p, 106, 1))
        harpsi_ev.append((qb, d, p - 12, 86, 2))
        guitar_ev.append((qb, d, snap_to_scale(p - 3, 2, D_HARM_MIN, 62, 86), 114, 0.0, 24.0 if d >= 1.5 else 0.0, "hard", 0.0, False, "up", "none", False))
    harpsi_ev.append((35*4+0.0, 4.0, 86, 112, 1))
    harpsi_ev.append((35*4+0.0, 4.0, 74, 96, 2))
    guitar_ev.append((35*4+0.0, 4.2, 84, 122, 2.0, 28.0, "hard", 0.0, True, "up", "fifth_3f", False))

    harpsi_st = render_sf_events_to_stereo_44k(harpsi_ev, ns, bpm, "harpsichord", "harpsichord", reverb_wet=0.22, seed=2026)
    guitar_st = carve_lead_clarity(process_world_rig(gtr.render_guitarset_human_voice(guitar_ev, ns, bpm, "yngwie", seed=2027), "yngwie_fast_shred"), bpm, delay_mix=0.12, rev_wet=0.18)
    sid_44k   = render_sid_44k_padded(sid_ev, ns, bpm, "mix2", add_drums=False)

    lead_bus = np.zeros((ns, 2), dtype=np.float32)
    # Clean Left-Right Baroque vs Shred stereo stage!
    place_stereo(lead_bus, harpsi_st.mean(axis=1), 0, gain=0.92, pan=-0.46)
    place_stereo(lead_bus, guitar_st.mean(axis=1), 0, gain=0.94, pan=+0.46)
    lead_bus += 0.16 * (harpsi_st + guitar_st)
    lead_bus[:, 0] += sid_44k * 0.48
    lead_bus[:, 1] += sid_44k * 0.48

    # Band enters cleanly at Bar 4 & ducks smoothly under Harpsichord/Guitar Q-A!
    bar4_n = int(4 * 4.0 * (60.0 / bpm) * SR)
    dr_st = drums.render_world_drums(styles, bpm, ns, seed=2026)
    bs_mo = render_world_bass(bass, chords, styles, bpm, ns)
    org_st = carve_midrange_bed(render_organ_pad_simple(chords, bpm, ns, organ), hp_hz=200.0, lp_hz=2800.0)
    dr_st[:bar4_n] = 0.0
    bs_mo[:bar4_n] = 0.0
    org_st[:bar4_n] = 0.0

    org_duck = smooth_envelope_duck(org_st, lead_bus.mean(axis=1), duck_db=-4.5)
    mix = np.zeros((ns, 2), dtype=np.float32)
    mix += dr_st * 0.42
    mix[:, 0] += bs_mo * 0.40
    mix[:, 1] += bs_mo * 0.40
    mix += org_duck * 0.16
    mix += lead_bus * 0.94

    tag = "02_baroque_shred_qa_vivaldi_harpsichord_x_yngwie_evh"
    wav_p, mp3_p = os.path.join(WAV_DIR, f"{tag}.wav"), os.path.join(MP3_DIR, f"{tag}.mp3")
    mastered = master_save(mix, wav_p)
    wav_file_to_mp3(wav_p, mp3_p)
    dur_s = round(len(mastered) / float(SR), 2)
    mean_sc = round(float(np.mean([g[0] for g in qa_gains])), 3)
    mean_gn = round(float(np.mean([g[1] for g in qa_gains])), 3)
    print(f"  Rendered Mix 2: {dur_s:.1f}s | Q->A Crystal Score={mean_sc:+.3f} (opt gain {mean_gn:+.3f} over random!)", flush=True)
    return dict(
        tag=tag, title="Mix 2: Baroque Shred Q->A — Vivaldi Harpsichord (Q) <-> Yngwie/EVH (A)",
        wav=f"wavs/{tag}.wav", mp3=f"mp3s/{tag}.mp3", bpm=bpm, dur_s=dur_s,
        qa_crystal_score=mean_sc, qa_opt_gain=mean_gn,
        desc="36 bars @ 132 BPM, D Harmonic Minor (Matched Density & Vocab): Real Harpsichord (Left) <-> "
             "Yngwie/EVH Neoclassical Guitar (Right), with every guitar answer selected out of 40 Hypersphere-ADM "
             "candidates by our discovered Abstract Q->A Crystal Operator + clean ducked band mix!",
    )


# ==============================================================================
# MIX 3: BRIDGED ARCADE-CLASSICAL Q->A — C64 DIG DUG (Q, LEFT) <-> Q->A-MATCHED MOZART/VIVALDI (A, RIGHT)!
# ==============================================================================
def render_mix_3_arcade_classical_bridged_qa(classical: dict) -> dict:
    print("\n================ [MIX 3/3] BRIDGED ARCADE-CLASSICAL Q->A: C64 DIG DUG (Q) <-> Q->A-MATCHED MOZART/VIVALDI (A) ================", flush=True)
    bpm = 132.0
    moz_blocks = classical["moz_blocks"]
    viv_blocks = classical["viv_blocks"]
    dd_blocks  = classical["dd_blocks"]
    cls_pool   = [("Mozart", b) for b in moz_blocks] + [("Vivaldi", b) for b in viv_blocks]

    # 32 bars = 7 clean 2-bar Q (Dig Dug C64 SID) -> 2-bar A (Q->A-Operator-Matched Mozart/Vivaldi!) + 4-bar Unified Coda!
    prog_roots = [0, 0, 7, 0,  9, 5, 7, 0,  0, 5, 7, 0,  9, 2, 7, 0] * 2
    sid_ev, cls_ev = [], []
    qa_scores_sel, qa_scores_rand = [], []

    def _block_to_notes(blk, root_off: int, start_b: int) -> List[Tuple[float, float, int]]:
        b0 = start_b * 4.0
        return [(b0 + float(t), float(d), 60 + root_off + int(p)) for (t, d, p, _) in blk["lead_rel"]]

    used_idx = set()
    for pair_i in range(7):
        q_start = pair_i * 4
        a_start = pair_i * 4 + 2
        # 2-bar Dig Dug Q (Left C64 SID)
        q_notes = []
        for k in range(2):
            bi = q_start + k
            blk = dd_blocks[(pair_i * 2 + k) % len(dd_blocks)]
            r_off = prog_roots[bi]
            b0 = bi * 4.0
            for t, d, rel_p, v in blk["lead_rel"]:
                p = 60 + r_off + int(rel_p)
                sid_ev.append((b0 + t, d, p, 112, 1))
                q_notes.append((b0 + t, float(d), p))
            for t, d, rel_p, v in blk["bass_rel"]:
                sid_ev.append((b0 + t, d, 48 + r_off + int(rel_p), 98, 2))
            for iv_c in (0, 4, 7):
                sid_ev.append((b0, 3.8, 48 + r_off + iv_c, 80, 3))

        # Search real Mozart & Vivaldi 2-bar pairs maximizing our Discovered Abstract Q->A Crystal Score!
        best_pair, best_sc, rand_scs = None, -1e9, []
        for idx_c in range(0, len(cls_pool) - 1, 2):
            if idx_c in used_idx:
                continue
            src1, b1 = cls_pool[idx_c]
            src2, b2 = cls_pool[idx_c + 1]
            if src1 != src2:
                continue
            a_notes = _block_to_notes(b1, prog_roots[a_start], a_start) + _block_to_notes(b2, prog_roots[a_start + 1], a_start + 1)
            if len(a_notes) < 6:
                continue
            sc = score_abstract_qa_pair(q_notes, a_notes, tonic_pc=0)
            rand_scs.append(sc)
            if sc > best_sc:
                best_sc = sc
                best_pair = (idx_c, src1, b1, b2)
        used_idx.add(best_pair[0])
        qa_scores_sel.append(best_sc)
        qa_scores_rand.append(float(np.mean(rand_scs)))
        _, src_nm, b1, b2 = best_pair
        for k, blk in enumerate((b1, b2)):
            bi = a_start + k
            b0 = bi * 4.0
            r_off = prog_roots[bi]
            for t, d, rel_p, v in blk["lead_rel"]:
                cls_ev.append((b0 + t, d, 60 + r_off + int(rel_p), int(v), 1))
            for t, d, rel_p, v in blk["bass_rel"]:
                cls_ev.append((b0 + t, d, 48 + r_off + int(rel_p), int(v), 2))

    # Bars 28-31: Unified Joyful Finale (C64 SID Dig Dug + Harpsichord & Piano together in C major!)
    for bi in range(28, 32):
        b0 = bi * 4.0
        r_off = prog_roots[bi]
        blk = dd_blocks[bi % len(dd_blocks)]
        for t, d, rel_p, v in blk["lead_rel"]:
            p = 60 + r_off + int(rel_p)
            sid_ev.append((b0 + t, d, p, 110, 1))
            cls_ev.append((b0 + t, d, p + 12, 102, 1))
        for t, d, rel_p, v in blk["bass_rel"]:
            p_b = 48 + r_off + int(rel_p)
            sid_ev.append((b0 + t, d, p_b, 96, 2))
            cls_ev.append((b0 + t, d, p_b, 92, 2))
    # Final triumphant C-major cadence!
    cls_ev.extend([(31*4+3.0, 2.5, 72, 114, 1), (31*4+3.0, 2.5, 64, 106, 1), (31*4+3.0, 2.5, 48, 108, 2)])

    ns = int((32 * 4.0 + 4.5) * (60.0 / bpm) * SR)
    sid_44k = render_sid_44k_padded(sid_ev, ns, bpm, "mix3", add_drums=True)
    cls_st  = render_sf_events_to_stereo_44k(cls_ev, ns, bpm, "harpsichord", "acoustic_grand_piano", reverb_wet=0.26, seed=3033)

    # Crisp stereo dialogue: C64 SID Left (-0.36), Harpsichord/Piano Right (+0.36)!
    mix = np.zeros((ns, 2), dtype=np.float32)
    place_stereo(mix, sid_44k, 0, gain=0.62, pan=-0.36)
    place_stereo(mix, cls_st.mean(axis=1), 0, gain=0.88, pan=+0.36)
    mix += 0.28 * cls_st

    tag = "03_arcade_classical_qa_c64_digdug_x_mozart_vivaldi_bridged"
    wav_p, mp3_p = os.path.join(WAV_DIR, f"{tag}.wav"), os.path.join(MP3_DIR, f"{tag}.mp3")
    mastered = master_save(mix, wav_p)
    wav_file_to_mp3(wav_p, mp3_p)
    dur_s = round(len(mastered) / float(SR), 2)
    m_sel, m_rnd = round(float(np.mean(qa_scores_sel)), 3), round(float(np.mean(qa_scores_rand)), 3)
    print(f"  Rendered Mix 3: {dur_s:.1f}s | Bridged Q->A Crystal Score: Random={m_rnd:+.3f} -> Optimized={m_sel:+.3f} (gain {m_sel - m_rnd:+.3f}!)", flush=True)
    return dict(
        tag=tag, title="Mix 3: Bridged Arcade-Classical Q->A — C64 Dig Dug (Q) <-> Q->A-Matched Mozart/Vivaldi (A)",
        wav=f"wavs/{tag}.wav", mp3=f"mp3s/{tag}.mp3", bpm=bpm, dur_s=dur_s,
        qa_crystal_score=m_sel, qa_random_baseline=m_rnd,
        desc="32 bars @ 132 BPM, C Major: Proves the discovered Q->A Operator bridges distant styles! Real Mozart & "
             "Vivaldi Harpsichord/Piano answers (Right) are selected specifically to match C64 SID Dig Dug's (Left) "
             "density, register, boundary pitch, and contour head before uniting in a sparkling C-major Coda!",
    )


def main():
    t0 = time.time()
    models, classical = build_all_hypersphere_adm_models()
    gtr    = GuitarSetCalibratedBluesEngine()
    doktor = DoktorAvalancheDrums()
    drums  = WorldPercussionDrums()
    bass   = RealGrowlyBass()
    organ  = MultiSampleKeyboards("rock_organ")

    m1 = render_mix_1_dark_arena_qa(gtr, doktor, bass)
    m2 = render_mix_2_baroque_shred_qa(models, classical, gtr, drums, bass, organ)
    m3 = render_mix_3_arcade_classical_bridged_qa(classical)
    tracks = [m1, m2, m3]

    out_json = os.path.join(OUT_DIR, "optimized_qa_mixes_summary.json")
    with open(out_json, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), tracks=tracks), f, indent=2)
    print(f"\nALL 3 MIX-OPTIMIZED Q->A TRACKS COMPLETE ({round(time.time() - t0, 1)}s) -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
