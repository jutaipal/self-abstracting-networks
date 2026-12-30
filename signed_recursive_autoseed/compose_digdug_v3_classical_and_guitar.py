#!/usr/bin/env python3
"""
Dig Dug v3 — Classical & Guitar Heroes Editions
Combines ALL verified upgrades from our research arc:
  1. GuitarSet-Calibrated Real Human Guitar Physics (`4.45 / 4.65 Hz` singing vibrato,
     `273 ms` clean-ring onset delay, `+/-31c` zero-mean bloom, `143 ms` expressive bends,
     dead-on diatonic bend lock, and pre-amp 2f/3f harmonic feedback).
  2. HASA Wave-0 #2 Chord-Locked Harmony (strong-beat chord-tone landing scorer).
  3. Count-Space Hypersphere-ADM-2 + Fixed Layer-Cake v0.1.8 (`val_mode='loo'`, zero
     hypersphere wipeout!) + Level-3 Cross-Section Theme Return.
  4. High-Contrast Zero-Mush Arrangements (crisp handoffs between 1982 C64 MOS 6581 SID,
     real SoundFont Harpsichord & Concert Grand Piano, and Guitar Heroes):

  Track 1: `01_digdug_v3_baroque_concertino_x_guitar_heroes.wav` (48 bars @ 136 BPM, ~86s)
           C64 SID Intro -> Harpsichord + Twin Guitar Dig Dug & Mozart -> GuitarSet Moore Blues ->
           EVH Eruption ADM-2 Tapping -> L3 Mid-Song Theme Return -> Yngwie 16-nps + Harpsichord ->
           3-Guitar Harmonized + Harpsichord + C64 SID Stadium Finale!
  Track 2: `02_digdug_v3_classical_hybrid_2moz_4viv_4digdug_piano_harpsi_sid.wav` (32 bars @ 132 BPM, ~59s)
           Crisp 2 Mozart : 4 Vivaldi : 4 Dig Dug hybrid where Concert Harpsichord + Grand Piano
           trade clean passages directly with authentic 1982 C64 6581 SID Dig Dug bursts & unite in the Coda!
  Track 3: `03_digdug_v3_underground_blues_shred_duel_moore_santana_evh_yngwie.wav` (36 bars @ 122 BPM, ~72s)
           C64 SID Groove -> Left (GuitarSet Moore & Santana) <-> Right (EVH & Yngwie 16-nps)
           4-Bar Q-A Duels -> L3 C64 SID Breakdown -> 2-Bar Volleys & Harmonized Dig Dug Anthem!
"""

import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler
import pedalboard as pb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SCALE_HIER_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (REPO_ROOT, AUTOSEED_ROOT, SCALE_HIER_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from autoseed_graph.layer_cake import layer_cake_fit_binary

from run_track_af_concert_instruments_and_8bit_vgm import StudioSoundFontPlayer, render_concert_wav
from run_track_ag_joint_motifs_mixtype_c64_sid import (
    MIDI_CANON,
    SR as SR_SID,
    build_digdug_authentic_joint_blocks,
    extract_joint_bar_blocks_from_midi,
    stitch_joint_mixtype,
    render_c64_sid_6581_wav,
)
from run_track_ap_g3_duet_and_trio_authentic import (
    SR, RealGrowlyBass, MultiSampleKeyboards, place_stereo, master_save, audit_wav,
)
from run_track_ar_world_summit_fast_shred import (
    WorldPercussionDrums, process_world_rig, render_world_bass,
)
from run_track_aq_long_qa_g3_contrast import render_organ_pad_simple

from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import snap_to_scale
from signed_recursive_autoseed.music_autoseed_pwm_and_shards import ivs_to_alph
from signed_recursive_autoseed.g4_world_summit_v2_intune_and_layer_cake import (
    DIATONIC_BENDS_DM, DIATONIC_BENDS_DORIAN,
)
from signed_recursive_autoseed.g4_world_summit_v3_pwm_shards_layer_cake import harmonize_12tuple
from signed_recursive_autoseed.digdug_v2_classical_and_guitar_heroes_pwm_layer_cake import (
    wav_file_to_mp3, _blocks_to_phrase_seqs,
)
from signed_recursive_autoseed.benchmark_layer_cake_hypersphere_and_next_designs import scan_seq_hs
from signed_recursive_autoseed.compose_3tier_hypersphere_adm_soundbites import (
    D_BLUES, D_DORIAN, D_HARM_MIN, D_NAT_MIN,
    build_all_hypersphere_adm_models,
    sample_semitones_hs_adm2,
    score_hs_adm_layer_cake,
)
from signed_recursive_autoseed.guitarset_calibrated_blues_and_lc_fix import (
    GuitarSetCalibratedBluesEngine,
)

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "digdug_v3_guitarset_hasa_classical")
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)


def chord_alignment_bonus(events_12: list, chords: list) -> float:
    """HASA Wave-0 #2 chord-tone landing score: rewards strong-beat notes (beat 0 & 2)
    landing cleanly on the active bar's chord tones (mod 12)."""
    hits, tot = 0, 0
    for e in events_12:
        qb = float(e[0])
        bi = min(len(chords) - 1, max(0, int(qb // 4.0)))
        in_bar = qb - 4.0 * bi
        # Check strong beats (near 0.0, 2.0) or sustained notes (>= 0.8 beats)
        if abs(in_bar - round(in_bar)) < 0.12 and (int(round(in_bar)) in (0, 2) or float(e[1]) >= 0.8):
            tot += 1
            p_eff = int(e[2] + (round(e[4]) if e[9] == "up" else 0))
            chord_pcs = {int(c) % 12 for c in chords[bi][1]}
            if (p_eff % 12) in chord_pcs:
                hits += 1
    return float(hits) / max(1, tot)


def render_sf_events_to_stereo_44k(events_5: list, n_samples: int, bpm: float,
                                   rh_name: str = "harpsichord", lh_name: str = "acoustic_grand_piano",
                                   reverb_wet: float = 0.24, seed: int = 1982) -> np.ndarray:
    """Renders 5-tuple (qb, dur, pitch, vel, staff) events via StudioSoundFontPlayer -> 44.1kHz stereo."""
    if not events_5:
        return np.zeros((n_samples, 2), dtype=np.float32)
    tmp_w = os.path.join(WAV_DIR, f"_tmp_sf_{rh_name}_{seed}.wav")
    p_rh = StudioSoundFontPlayer(rh_name)
    p_lh = StudioSoundFontPlayer(lh_name) if lh_name else p_rh
    arr_22k = render_concert_wav(
        events_5, tmp_w, player_rh=p_rh, player_lh=p_lh,
        bpm=bpm, n_cycles=1, reverb_wet=reverb_wet, seed=seed,
    )
    if os.path.exists(tmp_w):
        os.remove(tmp_w)
    # Resample 22050 -> 44100 cleanly (2x)
    if arr_22k.ndim == 1:
        up = resample_poly(arr_22k.astype(np.float64), 2, 1).astype(np.float32)
        st = np.stack([up, up], axis=1)
    else:
        L = resample_poly(arr_22k[:, 0].astype(np.float64), 2, 1).astype(np.float32)
        R = resample_poly(arr_22k[:, 1].astype(np.float64), 2, 1).astype(np.float32)
        st = np.stack([L, R], axis=1)
    out = np.zeros((n_samples, 2), dtype=np.float32)
    n_cp = min(n_samples, len(st))
    out[:n_cp] = st[:n_cp]
    return out


def render_sid_44k_padded(sid_events: list, n_samples: int, bpm: float, tag: str, add_drums: bool = True) -> np.ndarray:
    tmp_sid = os.path.join(WAV_DIR, f"_tmp_sid_{tag}.wav")
    raw_22k = render_c64_sid_6581_wav(sid_events, tmp_sid, bpm=bpm, add_sid_drums=add_drums)
    if os.path.exists(tmp_sid):
        os.remove(tmp_sid)
    up = resample_poly(raw_22k.astype(np.float64), 2, 1).astype(np.float32)
    out = np.zeros(n_samples, dtype=np.float32)
    n_cp = min(n_samples, len(up))
    out[:n_cp] = up[:n_cp]
    return out


# ==============================================================================
# TRACK 1: DIG DUG BAROQUE CONCERTINO x GUITAR HEROES v3 (48 BARS @ 136 BPM!)
# ==============================================================================
def render_track_1_baroque_concertino_guitar_heroes(models: dict, classical: dict, gtr, drums, bass, organ) -> dict:
    print("\n================ [TRACK 1/3] DIG DUG BAROQUE CONCERTINO x GUITAR HEROES v3 (48 bars @ 136 BPM) ================", flush=True)
    bpm = 136.0
    dd_blocks = classical["dd_blocks"]
    moz_gen = classical["moz_gen"]

    Dm = (50, [50, 53, 57]); Gm = (55, [55, 58, 62]); Bb = (46, [46, 50, 53])
    C  = (48, [48, 52, 55]); A7 = (45, [45, 49, 52]); F  = (53, [53, 57, 60]); Edim = (52, [52, 55, 58])

    chords = (
        [Dm, C, Bb, A7] +                                      # 0-3:   C64 SID Dig Dug Intro
        [Dm, Bb, C, A7] * 2 +                                  # 4-11:  Baroque Harpsichord x Twin Guitar Dig Dug & Mozart!
        [Dm, Gm, Bb, A7] * 2 +                                 # 12-19: GuitarSet-Calibrated Gary Moore Blues Solo!
        [Dm, C, Bb, A7] * 2 +                                  # 20-27: EVH Eruption ADM-2 Tapping x C64 SID volleys!
        [Dm, Bb, C, A7] +                                      # 28-31: LEVEL-3 MID-SONG THEME RETURN (SID + Harpsichord + Guitars!)
        [Dm, Gm, C, F, Bb, Edim, A7, Dm] +                     # 32-39: Yngwie 16-nps Shred + Baroque Harpsichord Q-A!
        [Dm, Bb, C, A7, Dm, Gm, Bb, Dm]                        # 40-47: 8-Bar All-Star 3-Guitar + Harpsichord + C64 SID Finale!
    )
    styles = (
        ["blues_quiet"] * 4 + ["shred_fast"] * 8 + ["blues_quiet"] * 8 +
        ["shred_fast"] * 8 + ["shred_fast"] * 4 + ["shred_fast"] * 8 + ["finale_world"] * 8
    )
    ns = int((len(chords) * 4.0 + 6.0) * (60.0 / bpm) * SR)

    # 1. C64 6581 SID: Intro (0-3), Theme (4-7), EVH Q-A answers (22-23, 26-27), L3 Return (28-31), Finale (40-47)
    sid_events = []
    for bi in list(range(0, 8)) + [22, 23, 26, 27] + list(range(28, 32)) + list(range(40, 48)):
        b0 = bi * 4.0
        blk = dd_blocks[bi % len(dd_blocks)]
        for t, d, rel_p, v in blk["lead_rel"]:
            sid_events.append((b0 + t, d, snap_to_scale(62 + rel_p, 2, D_NAT_MIN, 62, 86), 112, 1))
        for t, d, rel_p, v in blk["bass_rel"]:
            sid_events.append((b0 + t, d, snap_to_scale(50 + rel_p, 2, D_NAT_MIN, 38, 62), 100, 2))
        for p_a in chords[bi][1]:
            sid_events.append((b0, 3.8, int(p_a), 84, 3))
    sid_44k = render_sid_44k_padded(sid_events, ns, bpm, "tr1", add_drums=True)

    # 2. Real Baroque Harpsichord (Mozart/Vivaldi counterpoint in Bars 4-11, L3 Return 28-31, Yngwie Q-A 34-35 & 38-39, Finale 40-47!)
    rng = np.random.default_rng(202603)
    l3_moz_hook = sample_semitones_hs_adm2(moz_gen[0], rng, temp=0.80)
    harpsi_events = []

    def _add_baroque_harpsi_bar(bi: int, hook_mode: bool = False):
        b0 = bi * 4.0
        root, triad = chords[bi]
        # Crisp Baroque Alberti / broken-chord left hand
        lh_pat = [triad[0], triad[2], triad[1], triad[2], triad[0], triad[2], triad[1], triad[2]]
        for k, lp in enumerate(lh_pat):
            harpsi_events.append((b0 + k * 0.5, 0.44, int(lp), 84, 2))
        # Right hand: Mozart/Vivaldi Hypersphere-ADM 16th/8th-note flourish landing on chord tone!
        fresh = sample_semitones_hs_adm2(moz_gen[bi % len(moz_gen)], rng, temp=0.82)
        ivs = (l3_moz_hook[:4] + fresh[4:]) if hook_mode else fresh
        cp = int(triad[2]) + 12  # Start cleanly on 5th an octave up
        harpsi_events.append((b0, 0.45, cp, 102, 1))
        t = 0.50
        for ki, iv in enumerate(ivs):
            if t >= 3.45:
                break
            cp = snap_to_scale(cp + iv, 2, D_HARM_MIN, 65, 88)
            harpsi_events.append((b0 + t, 0.34, cp, 96 + (ki % 2) * 6, 1))
            t += 0.375
        # Cadential landing on chord tone
        end_p = min(triad, key=lambda c: abs((c + 12) - cp)) + 12
        harpsi_events.append((b0 + min(3.5, t), 0.48, int(end_p), 104, 1))

    # Harpsichord takes spotlight on Mozart/Baroque bars 8-11, echoes Dig Dug on 4-7 & 28-31, trades with Yngwie on 34-35 & 38-39, joins Finale 40-47!
    for bi in [4, 5, 6, 7]:
        # Harpsichord doubles Dig Dug theme an octave up on off-bars 5, 7 + Baroque bass
        b0 = bi * 4.0
        root, triad = chords[bi]
        for k in range(4):
            harpsi_events.append((b0 + k * 1.0, 0.85, int(triad[k % len(triad)]), 82, 2))
        if bi in (5, 7):
            for t, d, rel_p, v in dd_blocks[bi % len(dd_blocks)]["lead_rel"]:
                harpsi_events.append((b0 + t, min(0.45, d), snap_to_scale(74 + rel_p, 2, D_HARM_MIN, 69, 91), 104, 1))
    for bi in [8, 9, 10, 11, 28, 29, 30, 31, 34, 35, 38, 39]:
        _add_baroque_harpsi_bar(bi, hook_mode=(bi % 2 == 0 or bi in (28, 30)))
    for bi in range(40, 48):
        _add_baroque_harpsi_bar(bi, hook_mode=(bi in (40, 44)))

    harpsi_st = render_sf_events_to_stereo_44k(harpsi_events, ns, bpm, "harpsichord", "harpsichord", reverb_wet=0.22, seed=1982)

    # 3. Twin Dig Dug & Mozart Riff Guitars (Bars 4-11 & L3 Return 28-31)
    ev_riff_l, ev_riff_r = [], []
    def _add_dd_twin_bars(start_b, n_b):
        for k in range(n_b):
            b0 = (start_b + k) * 4.0
            blk = dd_blocks[k % len(dd_blocks)]
            for t, d, rel_p, v in blk["lead_rel"]:
                p = snap_to_scale(62 + rel_p, 2, D_HARM_MIN, 57, 79)
                ev_riff_l.append((b0 + t, min(0.45, d), p, 110, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
                ev_riff_r.append((b0 + t, min(0.45, d), snap_to_scale(p + 3, 2, D_HARM_MIN, 60, 82), 104, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))

    _add_dd_twin_bars(4, 4)
    _add_dd_twin_bars(28, 2)
    # Bars 8-11 & 30-31: Guitar answers Harpsichord's Mozart hook on bars 9, 11, 31!
    for bi in [9, 11, 30, 31]:
        b0 = bi * 4.0
        fresh = sample_semitones_hs_adm2(moz_gen[bi % len(moz_gen)], rng, temp=0.80)
        ivs = l3_moz_hook[:4] + fresh[4:]
        cp = 74
        t = 0.0
        for ki, iv in enumerate(ivs):
            if t >= 3.0:
                break
            cp = snap_to_scale(cp + iv, 2, D_HARM_MIN, 62, 84)
            ev_riff_l.append((b0 + t, 0.44, cp, 108, 0.0, 0.0, "auto" if ki % 2 == 0 else "legato", 0.0, False, "up", "none", False))
            ev_riff_r.append((b0 + t, 0.44, snap_to_scale(cp + 3, 2, D_HARM_MIN, 65, 86), 102, 0.0, 0.0, "auto", 0.0, False, "up", "none", False))
            t += 0.46
        ev_riff_l.append((b0 + t, max(0.7, 3.85 - t), 74 if bi in (11, 31) else 69, 115, 0.0, 26.0, "hard", 0.0, False, "up", "octave_2f" if bi in (11, 31) else "none", False))

    # 4. GuitarSet-Calibrated Gary Moore Blues Solo (Bars 12-19, chord-locked + singing 4.45 Hz vibrato!)
    ev_moore = []
    m_pal = models["moore"]["gen_adms"][:2]
    m_hook = sample_semitones_hs_adm2(m_pal[0], rng, temp=0.82)
    cur_p = 74
    # Chord-locked diatonic bend targets for Dm(A5=81) -> Gm(G5=79/D6) -> Bb(F5=77->G5 or A5) -> A7->Dm(C5->D5)
    bend_srcs = [79, 79, 77, 72]
    for ph in range(4):
        b0 = 12 * 4.0 + ph * 8.0
        t = 0.35
        ph_end = 7.45
        fresh = sample_semitones_hs_adm2(m_pal[ph % 2], rng, temp=0.84)
        ivs = (m_hook[:3] + fresh[3:]) if ph in (0, 2) else fresh
        if ph == 0:
            ev_moore.append((b0 + t, 0.48, cur_p, 102, 0.0, 0.0, "auto", -2.0, True, "up", "none", False))
            t += 0.48
        for ki, iv in enumerate(ivs[:5]):
            if t >= ph_end - 2.85:
                break
            cur_p = snap_to_scale(cur_p + iv, 2, D_BLUES, 62, 84)
            st = 0.46 if ki % 2 == 0 else 0.38
            ev_moore.append((b0 + t, st * 0.95, cur_p, 100 + ki * 3, 0.0, 0.0, "legato" if ki > 0 else "auto", 0.0, False, "up", "none", False))
            t += st
        src_p = bend_srcs[ph]
        b_amt, b_mode = DIATONIC_BENDS_DM[src_p]
        if ph == 1:
            b_mode = "release"
        hold_d = min(2.65, max(1.6, ph_end - t))
        ev_moore.append((b0 + t, hold_d, src_p, 118, b_amt, 26.0, "hard", 0.0, ph in (0, 3), b_mode,
                         "fifth_3f" if ph in (1, 3) else "octave_2f", False))
        cur_p = src_p + (int(round(b_amt)) if b_mode == "up" else 0)
        t += hold_d + 0.45
        if t < ph_end - 0.6:
            p_end = snap_to_scale(cur_p - 2, 2, D_BLUES, 62, 84)
            ev_moore.append((b0 + t, min(0.95, ph_end - t), p_end, 102, 0.0, 24.0, "legato", 0.0, False, "up", "none", False))
            cur_p = p_end
    moore_out = cur_p

    # 5. EVH Eruption ADM-2 Tapping (Bars 20-21, 24-25 -> C64 SID answers on 22-23, 26-27!)
    ev_evh = []
    evh_pal = models["evh"]["gen_adms"][:2]
    evh_hook = sample_semitones_hs_adm2(evh_pal[0], rng, temp=0.78)
    cur_p = snap_to_scale(moore_out, 2, D_NAT_MIN, 67, 86)
    step_evh = 0.162
    for wi, start_b in enumerate([20, 24]):
        b0 = start_b * 4.0
        t = 0.0
        w_end = 6.35
        run_ivs = list(evh_hook)
        while len(run_ivs) < 42:
            run_ivs.extend(sample_semitones_hs_adm2(evh_pal[wi % len(evh_pal)], rng, temp=0.80))
        for ki, iv in enumerate(run_ivs):
            if t >= w_end:
                break
            nxt = snap_to_scale(cur_p + iv, 2, D_NAT_MIN, 64, 88)
            if nxt == cur_p:
                nxt = snap_to_scale(cur_p + 3, 2, D_NAT_MIN, 64, 88)
            cur_p = nxt
            ev_evh.append((b0 + t, step_evh * 0.96, cur_p, 110 if ki % 3 == 0 else 98,
                           0.0, 0.0, "legato" if ki % 3 != 0 else "hard", 0.0, False, "up", "none", False))
            t += step_evh
        src_p = 84 if wi == 1 else 79
        ev_evh.append((b0 + t, 1.55, src_p, 118, 2.0, 26.0, "hard", 0.0, False, "up",
                       "fifth_3f" if wi == 1 else "octave_2f", False))
        cur_p = src_p + 2

    # 6. Yngwie Hypersphere-ADM + HASA Wave-0 Chord-Locked 16-nps Shred (Bars 32-33, 36-37 -> Harpsichord answers on 34-35, 38-39!)
    best_y, best_sc, all_scs = None, -1e9, []
    step_y = 0.140
    y_pal = models["yngwie"]["gen_adms"][:3]
    for ci in range(36):
        rng_y = np.random.default_rng(93001 + ci * 47)
        y_hook = sample_semitones_hs_adm2(y_pal[0], rng_y, temp=0.82)
        cand = []
        cp = 74
        for wi, start_b in enumerate([32, 36]):
            b0 = start_b * 4.0
            t = 0.0
            w_end = 6.25
            run_ivs = list(y_hook) if wi == 0 else []
            while len(run_ivs) < 48:
                run_ivs.extend(sample_semitones_hs_adm2(y_pal[int(rng_y.integers(0, len(y_pal)))], rng_y, temp=0.84))
            for ki, iv in enumerate(run_ivs):
                if t >= w_end:
                    break
                nxt = snap_to_scale(cp + iv, 2, D_HARM_MIN, 62, 89)
                if nxt == cp:
                    nxt = snap_to_scale(cp + (2 if cp < 84 else -2), 2, D_HARM_MIN, 62, 89)
                cp = nxt
                cand.append((b0 + t, step_y * 0.96, cp, 110 if ki % 4 == 0 else 99,
                             0.0, 0.0, "auto" if ki % 3 == 0 else "legato", 0.0, False, "up", "none", False))
                t += step_y
            if wi == 1:
                cand.append((b0 + t, 1.70, 84, 120, 2.0, 26.0, "hard", 0.0, False, "up", "fifth_3f", False))
                cp = 86
            else:
                tgt = snap_to_scale(cp, 2, (0, 7, 3), 74, 86)
                cand.append((b0 + t, 1.45, tgt, 116, 0.0, 25.0, "auto", 0.0, False, "up", "octave_2f", False))
                cp = tgt
        lg = score_hs_adm_layer_cake(cand, "yngwie", models)
        ch_b = chord_alignment_bonus(cand, chords)
        tot_sc = lg + 1.5 * ch_b
        all_scs.append(tot_sc)
        if tot_sc > best_sc:
            best_sc = tot_sc
            best_y = cand
    print(f"  [Track 1 Yngwie Hypersphere-ADM + HASA Chord Score] Mean={np.mean(all_scs):+.2f} -> Winner={best_sc:+.2f}", flush=True)

    # 7. 8-Bar All-Star 3-Guitar Harmonized + Harpsichord + C64 SID Stadium Finale (Bars 40-47)
    fin_lead = []
    f_seq = [
        (0.0, 0.5, 74), (0.5, 0.5, 76), (1.0, 0.5, 77), (1.5, 0.5, 79), (2.0, 1.9, 81),
        (4.0, 0.5, 81), (4.5, 0.5, 79), (5.0, 0.5, 77), (5.5, 0.5, 76), (6.0, 1.9, 77),
        (8.0, 0.5, 79), (8.5, 0.5, 81), (9.0, 0.5, 82), (9.5, 0.5, 81), (10.0, 1.9, 79),
        (12.0, 0.5, 77), (12.5, 0.5, 79), (13.0, 0.5, 81), (13.5, 0.5, 82), (14.0, 1.9, 81),
        (16.0, 0.5, 74), (16.5, 0.5, 77), (17.0, 0.5, 81), (17.5, 0.5, 82), (18.0, 1.9, 84),
        (20.0, 0.5, 84), (20.5, 0.5, 82), (21.0, 0.5, 81), (21.5, 0.5, 79), (22.0, 1.9, 81),
        (24.0, 0.5, 81), (24.5, 0.5, 82), (25.0, 0.5, 84), (25.5, 0.5, 82), (26.0, 1.9, 81),
    ]
    for qb, d, p in f_seq:
        fin_lead.append((qb, d, p, 112, 0.0, 24.0 if d >= 1.5 else 0.0, "hard", 0.0, False, "up",
                         "octave_2f" if d >= 1.5 else "none", False))
    fin_lead.append((28.0, 4.0, 84, 122, 2.0, 26.0, "hard", 0.0, False, "up", "fifth_3f", False))

    ev_m_all = ev_riff_l + ev_moore + harmonize_12tuple(fin_lead, -2, bar_offset=40)
    ev_e_all = ev_riff_r + ev_evh   + harmonize_12tuple(fin_lead,  0, bar_offset=40)
    ev_y_all = best_y               + harmonize_12tuple(fin_lead, +2, bar_offset=40)

    # Render guitars with NEW GuitarSet-Calibrated Human Physics!
    s_m = process_world_rig(gtr.render_guitarset_human_voice(ev_m_all, ns, bpm, "moore",  seed=2101), "santana_boogie")
    s_e = process_world_rig(gtr.render_guitarset_human_voice(ev_e_all, ns, bpm, "yngwie", seed=2102), "yngwie_fast_shred")
    s_y = process_world_rig(gtr.render_guitarset_human_voice(ev_y_all, ns, bpm, "yngwie", seed=2103), "yngwie_fast_shred")

    g_mix = np.zeros((ns, 2), dtype=np.float32)
    place_stereo(g_mix, s_m.mean(axis=1), 0, gain=0.96, pan=-0.65)
    place_stereo(g_mix, s_e.mean(axis=1), 0, gain=0.92, pan=+0.05)
    place_stereo(g_mix, s_y.mean(axis=1), 0, gain=0.94, pan=+0.68)
    g_mix += 0.16 * (s_m + s_e + s_y)

    # Backing band enters cleanly at Bar 4 (after pure C64 SID intro!)
    bar4_n = int(4 * 4.0 * (60.0 / bpm) * SR)
    dr_st = drums.render_world_drums(styles, bpm, ns, seed=2101)
    bs_mo = render_world_bass(bass, chords, styles, bpm, ns)
    org_st = render_organ_pad_simple(chords, bpm, ns, organ)
    dr_st[:bar4_n] = 0.0
    bs_mo[:bar4_n] = 0.0
    org_st[:bar4_n] = 0.0

    mix = np.zeros((ns, 2), dtype=np.float32)
    mix += dr_st * 0.44
    mix[:, 0] += bs_mo * 0.40
    mix[:, 1] += bs_mo * 0.40
    mix += org_st * 0.13
    mix += harpsi_st * 0.56
    mix += g_mix * 0.88
    mix[:, 0] += sid_44k * 0.44
    mix[:, 1] += sid_44k * 0.44

    tag = "01_digdug_v3_baroque_concertino_x_guitar_heroes"
    wav_p = os.path.join(WAV_DIR, f"{tag}.wav")
    mp3_p = os.path.join(MP3_DIR, f"{tag}.mp3")
    mastered = master_save(mix, wav_p)
    wav_file_to_mp3(wav_p, mp3_p)
    rms = float(np.sqrt(np.mean(mastered ** 2)))
    peak = float(np.max(np.abs(mastered)))
    dur_s = round(len(mastered) / float(SR), 2)
    print(f"  Rendered Track 1: {dur_s:.1f}s | rms={rms:.3f} peak={peak:.3f}", flush=True)
    return dict(
        tag=tag, title="Track 1: Dig Dug v3 Baroque Concertino x Guitar Heroes",
        wav=f"wavs/{tag}.wav", mp3=f"mp3s/{tag}.mp3", bpm=bpm, dur_s=dur_s,
        desc="48 bars @ 136 BPM: C64 SID Intro -> Baroque Harpsichord & Twin Guitar Dig Dug/Mozart -> "
             "GuitarSet-Calibrated Gary Moore Blues (4.45 Hz vibrato, 273 ms clean ring) -> "
             "EVH Eruption ADM-2 Tapping vs C64 SID -> L3 Mid-Song Theme Return -> "
             "Yngwie 16-nps Shred vs Harpsichord -> All-Star 3-Guitar + Harpsichord + C64 SID Finale!",
    )


# ==============================================================================
# TRACK 2: CLASSICAL HYBRID SUITE (2 MOZART : 4 VIVALDI : 4 DIG DUG — PIANO/HARPSI + C64 SID!)
# ==============================================================================
def render_track_2_classical_hybrid_2moz_4viv_4digdug(classical: dict) -> dict:
    print("\n================ [TRACK 2/3] CLASSICAL HYBRID SUITE (2 MOZ : 4 VIV : 4 DIG DUG — PIANO + HARPSICHORD + C64 SID!) ================", flush=True)
    bpm = 132.0
    moz_blocks = classical["moz_blocks"]
    viv_blocks = classical["viv_blocks"]
    dd_blocks  = classical["dd_blocks"]
    mv_adms    = classical["mv_adms"]
    sc_mv      = classical["sc_mv"]
    lc_mv      = classical["lc_mv"]

    def _block_hs_logit(blk):
        ps = np.array([60 + x[2] for x in blk["lead_rel"]], dtype=np.int32)
        if len(ps) < 5 or not lc_mv["active_ids"]:
            return 0.0
        xz = sc_mv.transform(scan_seq_hs(ivs_to_alph(np.diff(ps)), mv_adms, "adm_hs")[None])[0]
        return float(xz[lc_mv["active_ids"]] @ lc_mv["weights"] + lc_mv["bias"])

    w_moz = np.array([math.exp(np.clip(0.35 * _block_hs_logit(b), -1.2, 1.2)) for b in moz_blocks])
    w_moz /= w_moz.sum()
    w_viv = np.array([math.exp(np.clip(-0.35 * _block_hs_logit(b), -1.2, 1.2)) for b in viv_blocks])
    w_viv /= w_viv.sum()
    w_dd  = np.ones(len(dd_blocks)) / len(dd_blocks)

    block_pools = {"Mozart": moz_blocks, "Vivaldi": viv_blocks, "DigDug": dd_blocks}
    block_weights = {"Mozart": w_moz, "Vivaldi": w_viv, "DigDug": w_dd}

    # Exact 2 Mozart (6 bars) : 4 Vivaldi (13 bars) : 4 DigDug (13 bars) in crisp 2-bar blocks (ZERO mush!)
    prog_roots = [0, 0, 7, 0,  9, 5, 7, 0,  0, 5, 7, 0,  9, 2, 7, 0] * 2
    srcs_32 = [
        # A (Bars 0-7): Crisp 2-bar C64 Dig Dug -> 2-bar Vivaldi Harpsichord -> 2-bar Mozart Piano -> 2-bar Dig Dug!
        "DigDug", "DigDug", "Vivaldi", "Vivaldi",
        "Mozart", "Mozart", "DigDug", "DigDug",
        # B (Bars 8-15): 4-bar Vivaldi Storm -> 2-bar Dig Dug Escape -> 2-bar Mozart Cadence!
        "Vivaldi", "Vivaldi", "Vivaldi", "Vivaldi",
        "DigDug", "DigDug", "Mozart", "Mozart",
        # A' (Bars 16-23): Level-3 Return! Dig Dug -> Vivaldi -> Dig Dug -> Vivaldi!
        "DigDug", "DigDug", "Vivaldi", "Vivaldi",
        "DigDug", "DigDug", "Vivaldi", "Vivaldi",
        # Coda (Bars 24-31): Mozart -> Vivaldi -> Grand Combined Dig Dug Finale (Harpsichord + Piano + C64 SID TOGETHER!)
        "Mozart", "Mozart", "Vivaldi", "Vivaldi",
        "DigDug", "DigDug", "DigDug", "Vivaldi",
    ]
    bar_schedule = [(s, prog_roots[i], s == "DigDug") for i, s in enumerate(srcs_32)]

    # Select best of 48 fresh candidates on Hypersphere-ADM Mozart vs Vivaldi separation!
    best_ev, best_sep = None, -1e9
    for ci in range(48):
        ev, _, _ = stitch_joint_mixtype(block_pools, bar_schedule, block_weights=block_weights, seed=20260 + ci * 29, repeat_theme=True)
        mp, vp = [], []
        for qb, dur, p, vel, st in sorted(ev):
            if st != 1:
                continue
            bi = min(31, max(0, int(qb // 4.0)))
            if srcs_32[bi] == "Mozart":
                mp.append(p)
            elif srcs_32[bi] == "Vivaldi":
                vp.append(p)
        sep = 0.0
        if len(mp) >= 8 and len(vp) >= 8 and lc_mv["active_ids"]:
            xm = sc_mv.transform(scan_seq_hs(ivs_to_alph(np.diff(mp)), mv_adms, "adm_hs")[None])[0]
            xv = sc_mv.transform(scan_seq_hs(ivs_to_alph(np.diff(vp)), mv_adms, "adm_hs")[None])[0]
            sep = float(xm[lc_mv["active_ids"]] @ lc_mv["weights"] - xv[lc_mv["active_ids"]] @ lc_mv["weights"])
        if sep > best_sep:
            best_sep = sep
            best_ev = ev
    print(f"  [Track 2 Classical Hybrid 2:4:4] Winner Mozart-vs-Vivaldi Hypersphere-ADM Sep = {best_sep:+.2f}", flush=True)

    # Split events cleanly by voice so EVERY style gets its own unmistakable instrument (ZERO elevator mush!):
    #   - Mozart bars:  Concert Grand Piano (both hands)
    #   - Vivaldi bars: Concert Harpsichord (RH) + Piano/Harpsi continuo (LH)
    #   - DigDug bars:  Authentic 1982 C64 MOS 6581 SID Chip! (And in Coda bars 28-31, Harpsichord + Piano JOIN the SID!)
    moz_ev, viv_ev, sid_ev = [], [], []
    for (qb, dur, p, vel, st) in best_ev:
        bi = min(31, max(0, int(qb // 4.0)))
        src = srcs_32[bi]
        if src == "Mozart" and st in (1, 2):
            moz_ev.append((qb, dur, p, vel, st))
        elif src == "Vivaldi" and st in (1, 2):
            viv_ev.append((qb, dur, p, vel, st))
        elif src == "DigDug":
            sid_ev.append((qb, dur, p, vel, st))
            if bi >= 28 and st in (1, 2):  # Grand Coda unites Harpsichord + Piano + C64 SID!
                viv_ev.append((qb, dur, p, int(vel * 0.92), st))

    ns = int((32 * 4.0 + 4.5) * (60.0 / bpm) * SR)
    piano_st  = render_sf_events_to_stereo_44k(moz_ev, ns, bpm, "acoustic_grand_piano", "acoustic_grand_piano", reverb_wet=0.28, seed=2201)
    harpsi_st = render_sf_events_to_stereo_44k(viv_ev, ns, bpm, "harpsichord", "acoustic_grand_piano", reverb_wet=0.24, seed=2202)
    sid_44k   = render_sid_44k_padded(sid_ev, ns, bpm, "tr2", add_drums=True)

    mix = np.zeros((ns, 2), dtype=np.float32)
    mix += piano_st * 0.95
    mix += harpsi_st * 0.88
    mix[:, 0] += sid_44k * 0.56
    mix[:, 1] += sid_44k * 0.56

    tag = "02_digdug_v3_classical_hybrid_2moz_4viv_4digdug_piano_harpsi_sid"
    wav_p = os.path.join(WAV_DIR, f"{tag}.wav")
    mp3_p = os.path.join(MP3_DIR, f"{tag}.mp3")
    mastered = master_save(mix, wav_p)
    wav_file_to_mp3(wav_p, mp3_p)
    rms = float(np.sqrt(np.mean(mastered ** 2)))
    peak = float(np.max(np.abs(mastered)))
    dur_s = round(len(mastered) / float(SR), 2)
    print(f"  Rendered Track 2: {dur_s:.1f}s | rms={rms:.3f} peak={peak:.3f}", flush=True)
    return dict(
        tag=tag, title="Track 2: Dig Dug v3 Classical Hybrid Suite (2 Mozart : 4 Vivaldi : 4 Dig Dug)",
        wav=f"wavs/{tag}.wav", mp3=f"mp3s/{tag}.mp3", bpm=bpm, dur_s=dur_s,
        desc="32 bars @ 132 BPM (Zero-Mush Crisp Contrast): Mozart on Concert Grand Piano, Vivaldi on "
             "Harpsichord, and Dig Dug on authentic 1982 C64 6581 SID — uniting all three in the Level-3 Coda!",
    )


# ==============================================================================
# TRACK 3: DIG DUG UNDERGROUND BLUES-SHRED DUEL (MOORE/SANTANA vs EVH/YNGWIE, 36 BARS @ 122 BPM)
# ==============================================================================
def render_track_3_underground_blues_shred_duel(models: dict, classical: dict, gtr, drums, bass, organ) -> dict:
    print("\n================ [TRACK 3/3] DIG DUG UNDERGROUND BLUES-SHRED DUEL (36 bars @ 122 BPM) ================", flush=True)
    bpm = 122.0
    dd_blocks = classical["dd_blocks"]
    Dm = (50, [50, 53, 57]); Gm = (55, [55, 58, 62]); Bb = (46, [46, 50, 53])
    C  = (48, [48, 52, 55]); A7 = (45, [45, 49, 52]); G7 = (55, [55, 59, 62])

    chords = (
        [Dm, C, Bb, A7] +            # 0-3:   C64 SID Dig Dug Underground Hook
        [Dm, Gm, Bb, A7] +           # 4-7:   LEFT  Gary Moore 4-Bar GuitarSet Blues Question
        [Dm, C, Bb, A7] +            # 8-11:  RIGHT Yngwie 16-nps 4-Bar Harmonic-Minor Answer!
        [Dm, G7, Dm, G7] +           # 12-15: LEFT  Santana 4-Bar GuitarSet Dorian Singing Question!
        [Dm, C, Bb, A7] +            # 16-19: RIGHT EVH Eruption ADM-2 Tapping 4-Bar Answer!
        [Dm, Bb, C, A7] +            # 20-23: LEVEL-3 C64 SID DIG DUG BREAKDOWN (SID + Drums/Bass!)
        [Dm, Gm, Bb, A7] +           # 24-27: 2-Bar Fast Q-A Volley (Moore 24-25 <-> Yngwie 26-27!)
        [Dm, G7, Bb, A7] +           # 28-31: 2-Bar Fast Q-A Volley (Santana 28-29 <-> EVH 30-31!)
        [Dm, Bb, C, Dm]              # 32-35: 4-Bar Twin-Guitar + C64 SID Dig Dug Stadium Anthem!
    )
    styles = (
        ["blues_quiet"] * 4 + ["blues_quiet"] * 4 + ["shred_fast"] * 4 +
        ["santana_latin"] * 4 + ["shred_fast"] * 4 + ["blues_quiet"] * 4 +
        ["shred_fast"] * 8 + ["finale_world"] * 4
    )
    ns = int((len(chords) * 4.0 + 5.5) * (60.0 / bpm) * SR)
    rng = np.random.default_rng(771982)

    # C64 SID in Intro (0-3), L3 Underground Breakdown (20-23), and Finale (32-35)
    sid_events = []
    for bi in list(range(0, 4)) + list(range(20, 24)) + list(range(32, 36)):
        b0 = bi * 4.0
        blk = dd_blocks[bi % len(dd_blocks)]
        for t, d, rel_p, v in blk["lead_rel"]:
            sid_events.append((b0 + t, d, snap_to_scale(62 + rel_p, 2, D_NAT_MIN, 62, 86), 112, 1))
        for t, d, rel_p, v in blk["bass_rel"]:
            sid_events.append((b0 + t, d, snap_to_scale(50 + rel_p, 2, D_NAT_MIN, 38, 62), 100, 2))
        for p_a in chords[bi][1]:
            sid_events.append((b0, 3.8, int(p_a), 86, 3))
    sid_44k = render_sid_44k_padded(sid_events, ns, bpm, "tr3", add_drums=True)

    # Helper: GuitarSet-Calibrated Blues/Santana Phrase (strictly chord-locked & vocal!)
    def _make_blues_phrase(role: str, start_bar: int, n_bars: int, start_pitch: int, bend_seq: list, scale: tuple) -> Tuple[list, int]:
        evs = []
        pal = models[role]["gen_adms"][:2]
        cp = start_pitch
        for ph in range(n_bars // 2):
            b0 = (start_bar + ph * 2) * 4.0
            t = 0.30
            ph_end = 7.45
            ivs = sample_semitones_hs_adm2(pal[ph % len(pal)], rng, temp=0.82)
            if ph == 0:
                evs.append((b0 + t, 0.48, cp, 102, 0.0, 0.0, "auto", -2.0, True, "up", "none", False))
                t += 0.48
            for ki, iv in enumerate(ivs[:5]):
                if t >= ph_end - 2.9:
                    break
                cp = snap_to_scale(cp + iv, 2, scale, 62, 84)
                st = 0.44 if ki % 2 == 0 else 0.36
                evs.append((b0 + t, st * 0.94, cp, 100 + ki * 3, 0.0, 0.0, "legato" if ki > 0 else "auto", 0.0, False, "up", "none", False))
                t += st
            src_p = bend_seq[ph % len(bend_seq)]
            tbl = DIATONIC_BENDS_DORIAN if role == "santana" else DIATONIC_BENDS_DM
            b_amt, b_mode = tbl.get(src_p, (2.0, "up"))
            hold_d = min(2.70, max(1.6, ph_end - t))
            evs.append((b0 + t, hold_d, src_p, 118, b_amt, 26.0, "hard", 0.0, ph == 0, b_mode,
                        "fifth_3f" if ph == (n_bars // 2 - 1) else "octave_2f", False))
            cp = src_p + (int(round(b_amt)) if b_mode == "up" else 0)
        return evs, cp

    # Helper: Shredder 16-nps Answer Phrase (catches blues ending pitch cleanly!)
    def _make_shred_phrase(role: str, start_bar: int, n_bars: int, start_pitch: int, step_qb: float, scale: tuple) -> Tuple[list, int]:
        evs = []
        pal = models[role]["gen_adms"][:2]
        cp = snap_to_scale(start_pitch, 2, scale, 64, 86)
        for ph in range(n_bars // 2):
            b0 = (start_bar + ph * 2) * 4.0
            t = 0.0
            w_end = 6.30
            run_ivs = []
            while len(run_ivs) < 46:
                run_ivs.extend(sample_semitones_hs_adm2(pal[ph % len(pal)], rng, temp=0.80))
            for ki, iv in enumerate(run_ivs):
                if t >= w_end:
                    break
                nxt = snap_to_scale(cp + iv, 2, scale, 62, 88)
                if nxt == cp:
                    nxt = snap_to_scale(cp + (3 if cp < 84 else -3), 2, scale, 62, 88)
                cp = nxt
                evs.append((b0 + t, step_qb * 0.96, cp, 110 if ki % 4 == 0 else 99,
                            0.0, 0.0, "auto" if ki % 3 == 0 else "legato", 0.0, False, "up", "none", False))
                t += step_qb
            src_p = 84 if ph == (n_bars // 2 - 1) else 79
            evs.append((b0 + t, 1.55, src_p, 119, 2.0, 26.0, "hard", 0.0, False, "up",
                        "fifth_3f" if ph == (n_bars // 2 - 1) else "octave_2f", False))
            cp = src_p + 2
        return evs, cp

    # Left Channel (GuitarSet Human Blues & Latin): Moore (4-7, 24-25) & Santana (12-15, 28-29)
    ev_moore_1, p1 = _make_blues_phrase("moore",   4, 4, 74, [79, 72], D_BLUES)
    ev_yng_1,   p2 = _make_shred_phrase("yngwie",  8, 4, p1, 0.145, D_HARM_MIN)
    ev_sant_1,  p3 = _make_blues_phrase("santana", 12, 4, 74, [79, 81], D_DORIAN)
    ev_evh_1,   p4 = _make_shred_phrase("evh",     16, 4, p3, 0.165, D_NAT_MIN)

    # Fast 2-Bar Q-A Volleys (Bars 24-31)!
    ev_moore_2, p5 = _make_blues_phrase("moore",   24, 2, 74, [79], D_BLUES)
    ev_yng_2,   p6 = _make_shred_phrase("yngwie",  26, 2, p5, 0.145, D_HARM_MIN)
    ev_sant_2,  p7 = _make_blues_phrase("santana", 28, 2, 77, [81], D_DORIAN)
    ev_evh_2,   p8 = _make_shred_phrase("evh",     30, 2, p7, 0.165, D_NAT_MIN)

    # 4-Bar Dig Dug Twin-Guitar Anthem Finale (Bars 32-35)
    fin_l, fin_r = [], []
    for k in range(3):
        b0 = (32 + k) * 4.0
        for t, d, rel_p, v in dd_blocks[k % len(dd_blocks)]["lead_rel"]:
            p = snap_to_scale(62 + rel_p, 2, D_HARM_MIN, 62, 84)
            fin_l.append((b0 + t, min(0.45, d), p, 114, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
            fin_r.append((b0 + t, min(0.45, d), snap_to_scale(p + 3, 2, D_HARM_MIN, 65, 87), 110, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
    # Final triumphant harmonized bend & 3f feedback!
    fin_l.append((35 * 4.0, 4.2, 72, 122, 2.0, 26.0, "hard", 0.0, True, "up", "fifth_3f", False))  # C5->D5
    fin_r.append((35 * 4.0, 4.2, 79, 120, 2.0, 26.0, "hard", 0.0, True, "up", "octave_2f", False)) # G5->A5

    s_moore = process_world_rig(gtr.render_guitarset_human_voice(ev_moore_1 + ev_moore_2 + fin_l, ns, bpm, "moore",   seed=3101), "santana_boogie")
    s_sant  = process_world_rig(gtr.render_guitarset_human_voice(ev_sant_1 + ev_sant_2,           ns, bpm, "santana", seed=3102), "santana_boogie")
    s_shred = process_world_rig(gtr.render_guitarset_human_voice(ev_yng_1 + ev_evh_1 + ev_yng_2 + ev_evh_2 + fin_r, ns, bpm, "yngwie", seed=3103), "yngwie_fast_shred")

    g_mix = np.zeros((ns, 2), dtype=np.float32)
    # Wide stereo Q-A separation: Vocal Blues/Santana LEFT, Shredders RIGHT!
    place_stereo(g_mix, (s_moore + s_sant).mean(axis=1), 0, gain=0.98, pan=-0.68)
    place_stereo(g_mix, s_shred.mean(axis=1),            0, gain=0.94, pan=+0.68)
    g_mix += 0.14 * (s_moore + s_sant + s_shred)

    bar4_n = int(4 * 4.0 * (60.0 / bpm) * SR)
    dr_st = drums.render_world_drums(styles, bpm, ns, seed=3101)
    bs_mo = render_world_bass(bass, chords, styles, bpm, ns)
    org_st = render_organ_pad_simple(chords, bpm, ns, organ)
    dr_st[:bar4_n] = 0.0
    bs_mo[:bar4_n] = 0.0
    org_st[:bar4_n] = 0.0

    mix = np.zeros((ns, 2), dtype=np.float32)
    mix += dr_st * 0.45
    mix[:, 0] += bs_mo * 0.42
    mix[:, 1] += bs_mo * 0.42
    mix += org_st * 0.14
    mix += g_mix * 0.90
    mix[:, 0] += sid_44k * 0.48
    mix[:, 1] += sid_44k * 0.48

    tag = "03_digdug_v3_underground_blues_shred_duel_moore_santana_evh_yngwie"
    wav_p = os.path.join(WAV_DIR, f"{tag}.wav")
    mp3_p = os.path.join(MP3_DIR, f"{tag}.mp3")
    mastered = master_save(mix, wav_p)
    wav_file_to_mp3(wav_p, mp3_p)
    rms = float(np.sqrt(np.mean(mastered ** 2)))
    peak = float(np.max(np.abs(mastered)))
    dur_s = round(len(mastered) / float(SR), 2)
    print(f"  Rendered Track 3: {dur_s:.1f}s | rms={rms:.3f} peak={peak:.3f}", flush=True)
    return dict(
        tag=tag, title="Track 3: Dig Dug v3 Underground Blues-Shred Duel",
        wav=f"wavs/{tag}.wav", mp3=f"mp3s/{tag}.mp3", bpm=bpm, dur_s=dur_s,
        desc="36 bars @ 122 BPM: C64 SID Groove -> Left (GuitarSet-Calibrated Moore & Santana) <-> "
             "Right (Yngwie 16-nps & EVH Eruption ADM-2) 4-Bar & 2-Bar Q-A Duels -> L3 C64 SID Breakdown -> "
             "Twin-Guitar Harmonized Dig Dug Finale!",
    )


def write_jukebox(tracks: list):
    html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Dig Dug v3 — Classical &amp; Guitar Heroes Jukebox</title>
<style>
  body { background:#0b1120; color:#e2e8f0; font-family:system-ui,sans-serif; max-width:860px; margin:2rem auto; padding:0 1rem; }
  h1 { color:#7dd3fc; font-size:1.45rem; margin-bottom:0.4rem; }
  .sub { color:#94a3b8; font-size:0.92rem; margin-bottom:1.4rem; }
  .card { background:#131c31; border:1px solid #334155; border-radius:12px; padding:1.1rem 1.3rem; margin:1.05rem 0; }
  .title { font-weight:700; color:#38bdf8; font-size:1.06rem; margin-bottom:0.35rem; }
  .meta { color:#94a3b8; font-size:0.84rem; margin-bottom:0.45rem; }
  .desc { color:#cbd5e1; font-size:0.91rem; line-height:1.45; margin-bottom:0.75rem; }
  audio { width:100%; }
</style></head>
<body>
  <h1>Dig Dug v3 &mdash; Classical &amp; Guitar Heroes Jukebox</h1>
  <div class="sub">Powered by Count-Space Hypersphere-ADM-2 + Fixed Layer-Cake v0.1.8 + HASA Wave-0 Chord-Locked Harmony + GuitarSet-Calibrated Human Guitar Physics (4.45 Hz vibrato, 273 ms clean-ring onset, &plusmn;31&cent; bloom) + 1982 C64 MOS 6581 SID &amp; Real Concert Harpsichord/Piano.</div>
"""
    for tr in tracks:
        html += f"""  <div class="card">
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
    print(f"  Wrote jukebox -> {jp}", flush=True)


def main():
    t0 = time.time()
    models, classical = build_all_hypersphere_adm_models()
    gtr   = GuitarSetCalibratedBluesEngine()
    drums = WorldPercussionDrums()
    bass  = RealGrowlyBass()
    organ = MultiSampleKeyboards("rock_organ")

    t1 = render_track_1_baroque_concertino_guitar_heroes(models, classical, gtr, drums, bass, organ)
    t2 = render_track_2_classical_hybrid_2moz_4viv_4digdug(classical)
    t3 = render_track_3_underground_blues_shred_duel(models, classical, gtr, drums, bass, organ)
    tracks = [t1, t2, t3]
    write_jukebox(tracks)

    out_json = os.path.join(OUT_DIR, "digdug_v3_summary.json")
    with open(out_json, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), tracks=tracks), f, indent=2)
    print(f"\nALL 3 DIG DUG v3 TRACKS COMPLETE ({round(time.time() - t0, 1)}s) -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
