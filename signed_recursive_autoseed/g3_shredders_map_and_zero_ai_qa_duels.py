"""19-Guitarist Shred-Expanded Signed Ur-Autoseed v3 Map (Adding Alexi Laiho / Children of Bodom,
Eddie Van Halen [incl. Eruption!], Randy Rhoads, Emppu Vuorinen / Nightwish, Helloween, B.B. King)
+ ZERO-AI Algorithmic Q-A Call-and-Response G3 Shred Engine!

Directly answers TWO core questions:
  1. EXPANDED SHREDDER GUITARIST MAP (~195 Real Lead-Guitar Tracks, 19 Legends):
     Adds real shredders (Alexi Laiho, Eddie Van Halen, Randy Rhoads, Emppu Vuorinen, Helloween)
     + B.B. King onto our Signed Ur-Autoseed v3 Relatedness Map, measuring how fast shredders
     shift the tempo, 16th-note burst density, and dyadic 2-hop/4-hop gapped motif topology!
  2. ZERO-AI ALGORITHMIC Q-A CALL-AND-RESPONSE ENGINE (100% Symbolic Math, Zero Neural Nets!):
     Engineers genuine musical dialogue between contrasting guitarists via 4 transparent rules:
       (a) Tension Question Ending: Q ends on an unresolved non-tonic tone (5th, b7, or maj7)
           followed by a clean handoff breath!
       (b) Exact Pitch-Handoff Catch: Responder B starts within +/-2 semitones (or exact octave)
           of Question A's hanging final pitch!
       (c) Rhythmic Diminution / Augmentation Echo: Responder B literally replays Q's exact final
           4-note interval contour transformed into B's own speed & grammar (shredders fire it
           back at 3x-4x diminution; blues/Latin players stretch it out at 3x-4x vocal augmentation!)
           paired with dynamic half-time <-> double-time drum gear shifts!
       (d) Escalating Live G3 Structure: Trading 4s -> Trading 2s -> Trading 1s -> Harmonized Finale!
     Verified via exact 500-permutation Matched-vs-Exchanged Answer statistical control!
"""

import glob
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import MDS
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import pedalboard as pb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from run_track_ap_g3_duet_and_trio_authentic import (
    SR, RealGrowlyBass, MultiSampleKeyboards, master_save, audit_wav,
)
from run_track_ar_world_summit_fast_shred import (
    WorldGuitarEngine, WorldPercussionDrums, process_world_rig, render_world_bass,
)
from run_track_aq_long_qa_g3_contrast import render_organ_pad_simple

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR,
    extract_lead_guitar_from_midi,
    load_wjazzd_metheny,
    tokenize_guitar_solo,
    discover_signed_guitarist_autoseed,
    doc_ur_v3_vector,
    extract_artist_motif_bank,
    snap_to_scale,
    harmonize_in_scale,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/g3_shredders_qa_duels"
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)


# ==============================================================================
# 1. ZERO-AI ALGORITHMIC Q-A CALL-AND-RESPONSE ENGINE (~75 LINES OF PURE MATH!)
# ==============================================================================
GUITARIST_PROFILES = {
    "Alexi_Laiho_COB":   dict(step=0.125,  is_shred=True,  hold=0.65, bend=1.0, vib=24.0, reg=(64, 88), leg="legato", rake=False, rig="yngwie_fast_shred", vcfg="yngwie",  drum="shred_fast"),
    "Yngwie_Malmsteen":  dict(step=0.125,  is_shred=True,  hold=0.75, bend=0.0, vib=28.0, reg=(65, 88), leg="auto",   rake=False, rig="yngwie_fast_shred", vcfg="yngwie",  drum="shred_fast"),
    "Eddie_Van_Halen":   dict(step=0.1667, is_shred=True,  hold=0.70, bend=2.0, vib=26.0, reg=(62, 86), leg="legato", rake=True,  rig="yngwie_fast_shred", vcfg="yngwie",  drum="shred_fast"),
    "Randy_Rhoads_Ozzy": dict(step=0.1667, is_shred=True,  hold=0.80, bend=1.0, vib=22.0, reg=(63, 86), leg="auto",   rake=False, rig="yngwie_fast_shred", vcfg="yngwie",  drum="shred_fast"),
    "Gary_Moore":        dict(step=0.50,   is_shred=False, hold=1.85, bend=2.0, vib=32.0, reg=(60, 80), leg="auto",   rake=True,  rig="moore_blues",       vcfg="moore",   drum="blues_quiet"),
    "Carlos_Santana":    dict(step=0.375,  is_shred=False, hold=2.00, bend=1.0, vib=30.0, reg=(64, 82), leg="legato", rake=False, rig="santana_boogie",    vcfg="santana", drum="santana_latin"),
    "Bob_Marley":        dict(step=0.50,   is_shred=False, hold=1.00, bend=0.0, vib=16.0, reg=(60, 77), leg="auto",   rake=False, rig="reggae_clean_dub",  vcfg="reggae",  drum="reggae"),
}


def generate_question_phrase(
    artist: str,
    motif_bank: List[Tuple[int, int, int]],
    start_bar: int,
    n_bars: int,
    root_pc: int,
    scale_pcs: Tuple[int, ...],
    seed: int = 42,
) -> Tuple[list, dict]:
    """Generates a Question (Q) phrase of length `n_bars` (4, 2, or 1 bar!) that intentionally
    leaves an UNRESOLVED tension pitch hanging at the end (5th, b7, or maj7 -> '?') with a clean
    handoff breath, and returns its exact tail contour `(end_pitch, tail_ivs)` for the Responder!"""
    rng = np.random.default_rng(seed)
    pr = GUITARIST_PROFILES[artist]
    lo, hi = pr["reg"]
    b0 = start_bar * 4.0
    total_q = n_bars * 4.0
    # Leave a crisp 0.75-beat handoff breath at the end of Q so the listener hears the baton pass!
    end_limit = total_q - (0.55 if n_bars == 1 else 0.90)

    # Pick a strong opening pitch (tonic or b3)
    cur_p = snap_to_scale(60 + root_pc + (12 if pr["is_shred"] else 3), root_pc, scale_pcs, lo, hi)
    t = 0.50 if artist == "Bob_Marley" else (0.25 if not pr["is_shred"] else 0.0)
    events = []

    while t < end_limit - 0.95:
        motif = motif_bank[int(rng.integers(0, len(motif_bank)))]
        n_chain = (3 if n_bars >= 2 else 2) if pr["is_shred"] else 1
        ivs = list(motif)
        for _ in range(n_chain - 1):
            ivs += list(motif_bank[int(rng.integers(0, len(motif_bank)))])
        for ki, iv in enumerate(ivs):
            if t >= end_limit - 0.85:
                break
            cur_p = snap_to_scale(cur_p + iv, root_pc, scale_pcs, lo, hi)
            st = pr["step"]
            vel = int(np.clip(98 + (9 if ki % 4 == 0 else -3), 82, 120))
            rake = (len(events) == 0 and pr["rake"])
            sl = -2.0 if (len(events) == 0 and artist in ("Carlos_Santana", "Gary_Moore")) else 0.0
            events.append((b0 + t, st * 0.95, cur_p, vel, 0.0, 0.0, "auto" if ki % 3 == 0 else pr["leg"], sl, rake))
            t += st
        # Short breath inside 4-bar Q
        if n_bars >= 4 and t < end_limit - 2.2:
            t += 0.35 if pr["is_shred"] else 0.60

    # QUESTION MARK ENDING ('?'): land strictly on an UNRESOLVED TENSION DEGREE (5th=7, b7=10, or leading maj7=11!)
    tension_pcs = [pc for pc in (7, 10, 11) if pc in scale_pcs] or [7]
    tgt_pc = tension_pcs[int(rng.integers(0, len(tension_pcs)))]
    # Pick tension note near cur_p with slight upward rising inflection (like a spoken question!)
    cands = [p for p in range(lo, hi + 1) if (p - root_pc) % 12 == tgt_pc]
    end_p = min(cands, key=lambda p: abs(p - (cur_p + 2)))
    # Add 2-note rising lead-in into the hanging tension tone
    pre_p = snap_to_scale(end_p - 2, root_pc, scale_pcs, lo, hi)
    if t < end_limit - 0.45:
        events.append((b0 + t, min(0.30, pr["step"] * 1.5), pre_p, 102, 0.0, 0.0, "auto", 0.0, False))
        t += min(0.30, pr["step"] * 1.5)
    hold_d = max(0.35, min(pr["hold"], end_limit - t))
    use_bnd = pr["bend"] if (not pr["is_shred"] and pr["bend"] > 0) else 0.0
    start_p = max(lo, end_p - int(use_bnd))
    events.append((b0 + t, hold_d, start_p, 114, use_bnd, pr["vib"], "auto", 0.0, pr["rake"]))

    # Extract exact sounded pitches of Q's tail for the Responder to CATCH & TRANSFORM!
    sounded = [e[2] + int(round(e[4])) for e in events]
    tail_pitches = sounded[-5:] if len(sounded) >= 5 else sounded
    tail_ivs = [tail_pitches[i + 1] - tail_pitches[i] for i in range(len(tail_pitches) - 1)]
    if len(tail_ivs) < 3:
        tail_ivs = [2, 1, 2]
    q_meta = dict(artist=artist, end_pitch=int(sounded[-1]), tail_ivs=[int(x) for x in tail_ivs[-4:]], is_tension=True)
    return events, q_meta


def generate_answer_phrase(
    q_meta: dict,
    responder: str,
    motif_bank: List[Tuple[int, int, int]],
    start_bar: int,
    n_bars: int,
    root_pc: int,
    scale_pcs: Tuple[int, ...],
    seed: int = 100,
) -> Tuple[list, dict]:
    """ZERO-AI Algorithmic Responder! Directly transforms Q's exact hanging pitch & tail contour:
      1. CATCHES `q_meta['end_pitch']` (within +/-2 semitones or exact octave!) right on beat 1!
      2. ECHOES `q_meta['tail_ivs']` via Rhythmic Diminution (if Shredder answering Blues: 3-4x faster!)
         or Rhythmic Augmentation (if Blues/Latin answering Shredder: stretched vocal bends!)
      3. DEVELOPS with responder's own real Signed Ur-Autoseed v3 solo motifs!
      4. RESOLVES cleanly onto Tonic `I` ('.') for true Antecedent (?) -> Consequent (.) closure!"""
    rng = np.random.default_rng(seed)
    pr = GUITARIST_PROFILES[responder]
    lo, hi = pr["reg"]
    b0 = start_bar * 4.0
    total_q = n_bars * 4.0
    end_limit = total_q - (0.35 if n_bars == 1 else 0.65)

    # RULE 1: EXACT PITCH-HANDOFF CATCH (same pitch class within responder's register!)
    q_end = q_meta["end_pitch"]
    best_start = q_end
    while best_start < lo: best_start += 12
    while best_start > hi: best_start -= 12
    cur_p = snap_to_scale(best_start, root_pc, scale_pcs, lo, hi)

    t = 0.0 if pr["is_shred"] else (0.50 if responder == "Bob_Marley" else 0.125)
    events = []
    echo_ivs = q_meta["tail_ivs"]

    # RULE 2: DIRECT CONTOUR ECHO (Diminution for Shredders, Vocal Augmentation for Blues/Latin!)
    # First note = exact pitch catch!
    echo_step = pr["step"] if pr["is_shred"] else max(0.45, pr["step"] * 1.15)
    events.append((b0 + t, echo_step * 0.96, cur_p, 110, 0.0, pr["vib"] if not pr["is_shred"] else 0.0,
                   "auto", -2.0 if responder in ("Carlos_Santana", "Gary_Moore") else 0.0, pr["rake"]))
    t += echo_step

    for ki, iv in enumerate(echo_ivs):
        if t >= end_limit - 0.8:
            break
        # Apply exact same interval contour (snapped cleanly into responder's scale — e.g. Blues -> Harmonic Minor!)
        cur_p = snap_to_scale(cur_p + iv, root_pc, scale_pcs, lo, hi)
        is_echo_peak = (ki == len(echo_ivs) - 1)
        dur = echo_step * (2.0 if (is_echo_peak and not pr["is_shred"]) else 0.96)
        bnd = pr["bend"] if (is_echo_peak and not pr["is_shred"] and pr["bend"] > 0) else 0.0
        st_p = max(lo, cur_p - int(bnd))
        events.append((b0 + t, dur, st_p, 112 if is_echo_peak else 102, bnd,
                       pr["vib"] if is_echo_peak else 0.0, pr["leg"], 0.0, False))
        t += dur

    # If shredder is answering, immediately DOUBLE-ECHO the contour a diatonic 3rd higher at blazing speed!
    if pr["is_shred"] and t < end_limit - 1.2:
        cur_p = snap_to_scale(cur_p + 3, root_pc, scale_pcs, lo, hi)
        for iv in echo_ivs:
            if t >= end_limit - 0.9:
                break
            cur_p = snap_to_scale(cur_p + iv, root_pc, scale_pcs, lo, hi)
            events.append((b0 + t, pr["step"] * 0.95, cur_p, 106, 0.0, 0.0, pr["leg"], 0.0, False))
            t += pr["step"]

    # RULE 3: RESPONDER'S OWN REAL SIGNED UR-AUTOSEED v3 MOTIF SIGNATURE!
    while t < end_limit - 0.95:
        motif = motif_bank[int(rng.integers(0, len(motif_bank)))]
        n_chain = (3 if n_bars >= 2 else 1) if pr["is_shred"] else 1
        ivs = list(motif)
        for _ in range(n_chain - 1):
            ivs += list(motif_bank[int(rng.integers(0, len(motif_bank)))])
        for ki, iv in enumerate(ivs):
            if t >= end_limit - 0.85:
                break
            cur_p = snap_to_scale(cur_p + iv, root_pc, scale_pcs, lo, hi)
            events.append((b0 + t, pr["step"] * 0.95, cur_p, 104 if ki % 4 == 0 else 96, 0.0, 0.0,
                           "auto" if ki % 3 == 0 else pr["leg"], 0.0, False))
            t += pr["step"]
        if n_bars >= 4 and t < end_limit - 2.0:
            t += 0.25 if pr["is_shred"] else 0.55

    # RULE 4: CONSEQUENT RESOLUTION ('.') — land cleanly on TONIC (pc == 0)!
    tonic_cands = [p for p in range(lo, hi + 1) if (p - root_pc) % 12 == 0]
    res_p = min(tonic_cands, key=lambda p: abs(p - cur_p))
    hold_d = max(0.45, min(pr["hold"] * 1.1, end_limit - t))
    use_bnd = pr["bend"] if (not pr["is_shred"] and pr["bend"] > 0 and hold_d >= 0.8) else 0.0
    st_p = max(lo, res_p - int(use_bnd))
    events.append((b0 + t, hold_d, st_p, 116, use_bnd, pr["vib"], "auto", 0.0, pr["rake"]))

    sounded = [e[2] + int(round(e[4])) for e in events]
    head_ivs = [sounded[i + 1] - sounded[i] for i in range(min(4, len(sounded) - 1))]
    a_meta = dict(artist=responder, start_pitch=int(sounded[0]), end_pitch=int(sounded[-1]),
                  head_ivs=[int(x) for x in head_ivs], resolved_tonic=((sounded[-1] - root_pc) % 12 == 0))
    return events, a_meta


def verify_qa_dependence_permutation_test(qa_pairs: List[Tuple[dict, dict]], n_perm: int = 500, seed: int = 42) -> dict:
    """Astra's Exact Q->A Dependence Test: compares Genuine Matched (Q_i, A_i) against
    500 Exchanged/Shuffled (Q_i, A_pi(i)) controls on BOTH Pitch-Handoff Continuity and
    Opening Contour-Echo Cosine Similarity!"""
    def pair_score(q, a):
        # 1. Circular pitch-class continuity (1.0 = exact pitch-class catch, 0.0 = tritone!)
        pc_d = min((a["start_pitch"] - q["end_pitch"]) % 12, (q["end_pitch"] - a["start_pitch"]) % 12)
        pitch_sim = 1.0 - pc_d / 6.0
        # 2. Interval contour cosine similarity between Q's tail & A's opening echo
        v1 = np.array(q["tail_ivs"][:3], dtype=np.float64)
        v2 = np.array(a["head_ivs"][:3], dtype=np.float64)
        L = min(len(v1), len(v2))
        if L >= 2 and np.linalg.norm(v1[:L]) > 1e-6 and np.linalg.norm(v2[:L]) > 1e-6:
            cont_sim = float(np.dot(v1[:L], v2[:L]) / (np.linalg.norm(v1[:L]) * np.linalg.norm(v2[:L])))
        else:
            cont_sim = 0.0
        return 0.5 * pitch_sim + 0.5 * cont_sim, pitch_sim, cont_sim

    obs_tot, obs_p, obs_c = zip(*[pair_score(q, a) for q, a in qa_pairs])
    obs_mean = float(np.mean(obs_tot))

    rng = np.random.default_rng(seed)
    n = len(qa_pairs)
    null_means = []
    for _ in range(n_perm):
        perm = rng.permutation(n)
        # Ensure genuine exchange (avoid identity where possible)
        if n > 1 and np.all(perm == np.arange(n)):
            perm = np.roll(perm, 1)
        null_means.append(float(np.mean([pair_score(qa_pairs[i][0], qa_pairs[perm[i]][1])[0] for i in range(n)])))
    null_arr = np.array(null_means)
    z = (obs_mean - float(null_arr.mean())) / (float(null_arr.std()) + 1e-8)
    pval = float(np.mean(null_arr >= obs_mean))
    return dict(
        n_qa_pairs=n,
        matched_score=round(obs_mean, 4),
        matched_pitch_handoff=round(float(np.mean(obs_p)), 4),
        matched_contour_echo=round(float(np.mean(obs_c)), 4),
        exchanged_null_mean=round(float(null_arr.mean()), 4),
        z_score=round(float(z), 2),
        perm_p_value=round(pval, 4),
        tonic_resolution_rate=round(float(np.mean([a["resolved_tonic"] for _, a in qa_pairs])), 3),
    )


def render_qa_duel_track(
    filename: str,
    bpm: float,
    root_pc: int,
    chords_4bar: list,
    artist_L: str,
    scale_L: Tuple[int, ...],
    artist_R: str,
    scale_R: Tuple[int, ...],
    motif_banks: dict,
    guitar: WorldGuitarEngine,
    drums: WorldPercussionDrums,
    bass: RealGrowlyBass,
    organ: MultiSampleKeyboards,
    third_guest: Tuple[str, Tuple[int, ...]] = None,
    seed: int = 800,
) -> Tuple[dict, list]:
    """Renders an escalating 36-bar Zero-AI Q-A G3 Stage Duel:
      - Bars  0..7:  Trading 4s (Round 1: Left asks 4-bar Q -> Right catches & answers 4-bar A!)
      - Bars  8..15: Trading 4s (Round 2: Right/Guest asks 4-bar Q -> Left catches & answers 4-bar A!)
      - Bars 16..23: Trading 2s (2-bar Q <-> 2-bar A x 2 rounds!)
      - Bars 24..27: Trading 1s (Blistering 1-bar Left <-> Right rapid-fire echo banter!)
      - Bars 28..35: 8-bar Twin-Guitar Harmonized 3rds G3 Climax Finale!"""
    total_bars = 36
    spb = 60.0 / bpm
    n_samples = int((total_bars * 4.0 + 5.0) * spb * SR)
    chords = [chords_4bar[b % len(chords_4bar)] for b in range(total_bars)]

    bar_styles = []
    voice_events = defaultdict(list)  # (artist, pan) -> events
    qa_pairs = []

    pL = GUITARIST_PROFILES[artist_L]
    pR = GUITARIST_PROFILES[artist_R]

    def _add_qa(b_start, nb, q_art, q_sc, q_pan, a_art, a_sc, a_pan, s_off):
        evQ, qm = generate_question_phrase(q_art, motif_banks[q_art], b_start, nb, root_pc, q_sc, seed=seed + s_off)
        evA, am = generate_answer_phrase(qm, a_art, motif_banks[a_art], b_start + nb, nb, root_pc, a_sc, seed=seed + s_off + 50)
        voice_events[(q_art, q_pan)].extend(evQ)
        voice_events[(a_art, a_pan)].extend(evA)
        bar_styles.extend([GUITARIST_PROFILES[q_art]["drum"]] * nb)
        bar_styles.extend([GUITARIST_PROFILES[a_art]["drum"]] * nb)
        qa_pairs.append((qm, am))

    # Round 1: Trading 4s (Left asks -> Right answers!)
    _add_qa(0, 4, artist_L, scale_L, -0.78, artist_R, scale_R, +0.78, 10)
    # Round 2: Trading 4s (Right or 3rd Guest asks -> Left answers!)
    if third_guest is not None:
        g3_art, g3_sc = third_guest
        _add_qa(8, 4, g3_art, g3_sc, 0.0, artist_R, scale_R, +0.78, 110)
    else:
        _add_qa(8, 4, artist_R, scale_R, +0.78, artist_L, scale_L, -0.78, 110)
    # Round 3 & 4: Trading 2s!
    _add_qa(16, 2, artist_L, scale_L, -0.78, artist_R, scale_R, +0.78, 210)
    if third_guest is not None:
        _add_qa(20, 2, third_guest[0], third_guest[1], 0.0, artist_L, scale_L, -0.78, 310)
    else:
        _add_qa(20, 2, artist_R, scale_R, +0.78, artist_L, scale_L, -0.78, 310)
    # Round 5 & 6: Blistering Trading 1s!
    _add_qa(24, 1, artist_L, scale_L, -0.78, artist_R, scale_R, +0.78, 410)
    _add_qa(26, 1, artist_R, scale_R, +0.78, artist_L, scale_L, -0.78, 510)

    # Bars 28..35: 8-bar Twin-Guitar Harmonized 3rds Finale (Left & Right locked in harmony!)
    evF_lead, _ = generate_question_phrase(artist_R, motif_banks[artist_R], 28, 4, root_pc, scale_R, seed=seed + 610)
    evF_end, _  = generate_answer_phrase(
        dict(end_pitch=evF_lead[-1][2], tail_ivs=[2, 1, 2]),
        artist_R, motif_banks[artist_R], 32, 4, root_pc, scale_R, seed=seed + 660
    )
    fin_all = evF_lead + evF_end
    fin_harm = harmonize_in_scale(fin_all, root_pc, scale_R, step_offset=-2)
    voice_events[(artist_R, +0.78)].extend(fin_all)
    voice_events[(artist_L, -0.78)].extend(fin_harm)
    bar_styles.extend(["finale_world"] * 8)

    # Render dynamic multi-genre rhythm section (shifts smoothly between half-time blues / Latin / reggae / double-time shred!)
    dr_st = drums.render_world_drums(bar_styles, bpm, n_samples, seed=seed)
    bs_mo = render_world_bass(bass, chords, bar_styles, bpm, n_samples)
    sk_st = guitar.render_reggae_skank(chords, bar_styles, bpm, n_samples, seed=seed + 11)
    org_st = render_organ_pad_simple(chords, bpm, n_samples, organ)

    mix = np.zeros((n_samples, 2), dtype=np.float32)
    mix += dr_st * 0.48
    mix[:, 0] += bs_mo * 0.43
    mix[:, 1] += bs_mo * 0.43
    mix += org_st * 0.13
    mix += sk_st * 0.34

    nps_report = {}
    for (art, pan), evs in voice_events.items():
        pr = GUITARIST_PROFILES[art]
        di = guitar.render_solo_voice_pro(evs, n_samples, bpm, guitarist=pr["vcfg"], seed=seed + len(evs))
        wet = process_world_rig(di, pr["rig"])
        gL = math.sqrt(0.5 * (1.0 - pan))
        gR = math.sqrt(0.5 * (1.0 + pan))
        mix[:, 0] += wet[:, 0] * gL * 0.88
        mix[:, 1] += wet[:, 1] * gR * 0.88
        # Measure peak 1-second burst speed (shows true 12-17 nps shred velocity!)
        ts_sec = sorted([e[0] * spb for e in evs])
        peak_1s = max((sum(1 for x in ts_sec[i_t:] if x <= t0 + 1.0) for i_t, t0 in enumerate(ts_sec)), default=0)
        nps_report[art] = dict(n_notes=len(evs), peak_1s_nps=int(peak_1s))

    out_wav = os.path.join(WAV_DIR, filename)
    mastered = master_save(mix, out_wav)
    # Also save compact MP3 for instant CDN playback!
    mp3_name = filename.replace(".wav", ".mp3")
    with pb.io.AudioFile(os.path.join(MP3_DIR, mp3_name), "w", SR, 2) as mf:
        mf.write(mastered.T.astype(np.float32))

    aud = audit_wav(mastered)
    aud["dur_s"] = round(len(mastered) / float(SR), 2)
    aud["lead_voices"] = nps_report
    aud["bpm"] = bpm
    aud["bars"] = total_bars
    print(f"  Rendered {filename:56s} | {aud['dur_s']:.1f}s | peak_1s_nps={ {k: v['peak_1s_nps'] for k, v in nps_report.items()} }", flush=True)
    return aud, qa_pairs


def write_shred_jukebox_html(html_path: str, track_meta: list, qa_stats: dict, cdn_base: str):
    cards = ""
    for tr in track_meta:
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
  <title>19-Guitarist Shred Map &amp; Zero-AI Algorithmic Q–A G3 Jukebox</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b1120; color: #f8fafc; padding: 26px 18px 64px; }}
    .wrap {{ max-width: 1140px; margin: 0 auto; }}
    h1 {{ text-align: center; color: #f59e0b; margin: 0 0 8px; }}
    .sub {{ text-align: center; color: #94a3b8; margin: 0 0 18px; font-size: 0.94rem; line-height: 1.5; }}
    .statbar {{ display: flex; justify-content: center; gap: 14px; flex-wrap: wrap; margin-bottom: 20px; }}
    .pill {{ background: #1e293b; border: 1px solid #38bdf8; border-radius: 999px; padding: 6px 14px; font-size: 0.84rem; color: #e2e8f0; }}
    .mapwrap {{ background: #131c31; border: 1px solid #334155; border-radius: 14px; padding: 14px; margin-bottom: 24px; }}
    .mapwrap img {{ width: 100%; border-radius: 8px; display: block; }}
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
    <h1>19-Guitarist Shred-Expanded Map &amp; Zero-AI Algorithmic Q–A G3 Jukebox</h1>
    <p class="sub">
      Expanded with real shredders (<strong>Alexi Laiho / Children of Bodom, Eddie Van Halen [incl. Eruption], Randy Rhoads, Helloween, Nightwish</strong> + <strong>B.B. King</strong>).<br/>
      All 3 stereo G3 duels below use our <strong>Zero-AI Algorithmic Q–A Engine</strong>: Hard-Left asks an unresolved tension Question (<code>?</code>), Hard-Right catches the exact pitch and echoes the interval contour via <strong>3–4× rhythmic diminution/augmentation</strong> (<code>Trading 4s &rarr; 2s &rarr; 1s &rarr; Harmonized Finale</code>)!
    </p>
    <div class="statbar">
      <span class="pill">Zero-AI Q&rarr;A Permutation Proof: <strong>z = {qa_stats['z_score']:+.2f}&sigma;</strong> (p = {qa_stats['perm_p_value']:.4f})</span>
      <span class="pill">Pitch-Handoff Continuity: <strong>{qa_stats['matched_pitch_handoff']:.2f}</strong></span>
      <span class="pill">Contour-Echo Similarity: <strong>{qa_stats['matched_contour_echo']:+.2f}</strong></span>
      <span class="pill">Tonic Resolution: <strong>{qa_stats['tonic_resolution_rate']*100:.0f}%</strong></span>
    </div>
    <div class="mapwrap">
      <img src="g3_19guitarist_shred_map.png" onerror="this.onerror=null;this.src='{cdn_base}/g3_19guitarist_shred_map.png';" alt="19-Guitarist Shred Map" />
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
    print("\n================ 19-GUITARIST SHRED MAP + ZERO-AI Q-A G3 CALL-AND-RESPONSE ENGINE ================", flush=True)

    # 1. Load ALL 19 Guitarists (strictly >= 4 real verified solo tracks each!)
    raw_corpus = {}
    for artist in sorted(os.listdir(BITMIDI_DIR)):
        adir = os.path.join(BITMIDI_DIR, artist)
        if not os.path.isdir(adir):
            continue
        docs = []
        for mp in sorted(glob.glob(os.path.join(adir, "*.mid"))):
            rec = extract_lead_guitar_from_midi(mp)
            if rec is not None:
                docs.append(tokenize_guitar_solo(rec))
        if len(docs) >= 4:
            raw_corpus[artist] = docs
            mean_fast = float(np.mean([d["stats"]["fast_frac"] for d in docs]))
            print(f"  Loaded {artist:20s}: {len(docs):2d} real tracks (notes={sum(d['n_notes'] for d in docs):5d}, fast16th={mean_fast*100:4.1f}%)", flush=True)

    meth = [tokenize_guitar_solo(r) for r in load_wjazzd_metheny()]
    if len(meth) >= 4:
        raw_corpus["Pat_Metheny"] = meth
        print(f"  Loaded {'Pat_Metheny':20s}: {len(meth):2d} WJazzD solos (notes={sum(d['n_notes'] for d in meth):5d}, fast16th={np.mean([d['stats']['fast_frac'] for d in meth])*100:4.1f}%)", flush=True)

    artists = sorted(raw_corpus.keys())
    n_art = len(artists)
    print(f"\n[1/4] Expanded Corpus: {n_art} Guitarists, {sum(len(v) for v in raw_corpus.values())} Real Solo Tracks!", flush=True)

    # 2. Signed Ur-Autoseed v3 Discovery & Song-Split Classification
    vocab, q_null, z_profiles, top_peaks, top_craters = discover_signed_guitarist_autoseed(raw_corpus, top_k_vocab=180)
    X_list, y_list = [], []
    for gi, g in enumerate(artists):
        for doc in raw_corpus[g]:
            X_list.append(doc_ur_v3_vector(doc, vocab))
            y_list.append(gi)
    X_all = np.stack(X_list, axis=0)
    y_all = np.array(y_list, dtype=int)

    n_splits = min(5, min(Counter(y_all).values()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(y_all), n_art), dtype=np.float64)
    for tr, te in skf.split(X_all, y_all):
        sc = StandardScaler().fit(X_all[tr])
        clf = LogisticRegression(C=0.4, max_iter=1000).fit(sc.transform(X_all[tr]), y_all[tr])
        oof_probs[te] = clf.predict_proba(sc.transform(X_all[te]))

    top1 = float(np.mean(np.argmax(oof_probs, axis=1) == y_all))
    top3 = float(np.mean([y_all[i] in np.argsort(-oof_probs[i])[:3] for i in range(len(y_all))]))
    macro_auc = float(roc_auc_score(y_all, oof_probs, multi_class="ovr", average="macro"))
    chance = 1.0 / n_art
    print(f"\n[2/4] Strict Song-Split {n_art}-Guitarist CV: Top-1={top1*100:.1f}% ({top1/chance:.1f}x chance {chance*100:.1f}%) | Top-3={top3*100:.1f}% | Macro AUC={macro_auc:.4f}!", flush=True)

    # Print shredder peaks & craters
    for sh in ("Alexi_Laiho_COB", "Eddie_Van_Halen", "Randy_Rhoads_Ozzy", "Helloween_Shred", "Emppu_Nightwish", "BB_King"):
        if sh in top_peaks:
            print(f"  {sh:18s} | PEAKS: {top_peaks[sh][:2]} | CRATERS: {top_craters[sh][:2]}", flush=True)

    # Build 19-Guitarist Relatedness Matrix & 4-Panel Map!
    sc_full = StandardScaler().fit(X_all)
    X_z = sc_full.transform(X_all)
    centroids = np.stack([X_z[y_all == gi].mean(axis=0) for gi in range(n_art)], axis=0)
    z_mat = np.stack([np.clip(z_profiles[g], -6.0, 6.0) for g in artists], axis=0)
    z_mat /= (np.linalg.norm(z_mat, axis=1, keepdims=True) + 1e-8)
    c_norm = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8)
    joint_emb = np.concatenate([0.65 * z_mat, 0.75 * c_norm], axis=1)
    joint_emb /= (np.linalg.norm(joint_emb, axis=1, keepdims=True) + 1e-8)

    sim_mat = joint_emb @ joint_emb.T
    dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)
    np.fill_diagonal(dist_mat, 0.0)
    Z_link = linkage(squareform(dist_mat), method="ward")
    mst = minimum_spanning_tree(dist_mat).toarray()
    mds_xy = MDS(n_components=2, dissimilarity="precomputed", random_state=42, normalized_stress="auto").fit_transform(dist_mat)

    pairs = sorted([(sim_mat[i, j], artists[i], artists[j]) for i in range(n_art) for j in range(i + 1, n_art)], reverse=True)
    print("  Closest Shred/Rock Pairs:", [(a, b, round(float(s), 3)) for s, a, b in pairs[:5]], flush=True)
    print("  Furthest Map Poles:      ", [(a, b, round(float(s), 3)) for s, a, b in pairs[-4:]], flush=True)

    pretty = {
        "Alexi_Laiho_COB": "Alexi Laiho (COB)", "Eddie_Van_Halen": "Eddie Van Halen",
        "Randy_Rhoads_Ozzy": "Randy Rhoads", "Emppu_Nightwish": "Emppu (Nightwish)",
        "Helloween_Shred": "Helloween", "BB_King": "B.B. King",
    }
    lbls = [pretty.get(g, g.replace("_", " ")) for g in artists]
    shred_set = {"Alexi_Laiho_COB", "Eddie_Van_Halen", "Randy_Rhoads_Ozzy", "Kirk_Hammett", "Ritchie_Blackmore", "Helloween_Shred", "Emppu_Nightwish"}

    fig = plt.figure(figsize=(17.5, 13.8), dpi=170, facecolor="#0b1120")
    fig.suptitle(f"Shred-Expanded {n_art}-Guitarist Autoseed v3 Map ({len(y_all)} Real Solos | Song-Split Macro AUC={macro_auc:.3f}, Top-1={top1*100:.1f}% = {top1/chance:.1f}× Chance)",
                 fontsize=13.5, fontweight="bold", color="#f8fafc", y=0.975)

    ax1 = fig.add_subplot(2, 2, 1)
    leaf_ord = dendrogram(Z_link, no_plot=True)["leaves"]
    sim_ord = sim_mat[np.ix_(leaf_ord, leaf_ord)]
    lbl_ord = [lbls[i] for i in leaf_ord]
    ax1.imshow(sim_ord, cmap="coolwarm", vmin=-0.45, vmax=1.0)
    ax1.set_xticks(range(n_art)); ax1.set_xticklabels(lbl_ord, rotation=48, ha="right", color="#e2e8f0", fontsize=7.6, fontweight="bold")
    ax1.set_yticks(range(n_art)); ax1.set_yticklabels(lbl_ord, color="#e2e8f0", fontsize=7.6, fontweight="bold")
    ax1.set_title("1. 19-Guitarist Cosine Similarity Matrix (Ward Clustered)", color="#7dd3fc", fontsize=11, fontweight="bold", pad=8)

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_facecolor("#131c31")
    for i in range(n_art):
        for j in range(n_art):
            if mst[i, j] > 0:
                ax2.plot([mds_xy[i, 0], mds_xy[j, 0]], [mds_xy[i, 1], mds_xy[j, 1]], color="#38bdf8", lw=1.8, alpha=0.68, zorder=1)
    for i, g in enumerate(artists):
        is_sh = g in shred_set
        col = "#ef4444" if is_sh else ("#e879f9" if g == "Pat_Metheny" else ("#22c55e" if g in ("Bob_Marley", "Carlos_Santana") else "#38bdf8"))
        ax2.scatter(mds_xy[i, 0], mds_xy[i, 1], s=200 if is_sh else 155, marker="*" if is_sh else "o",
                    color=col, edgecolors="#ffffff", linewidth=1.3, zorder=3)
        ax2.text(mds_xy[i, 0], mds_xy[i, 1] + 0.042, lbls[i], ha="center", va="bottom",
                 color="#fde047" if is_sh else "#f8fafc", fontsize=7.8, fontweight="bold", zorder=4)
    ax2.set_title("2. 2D Style Map + MST (★ Red/Gold = Metal & Neoclassical Shredders)", color="#7dd3fc", fontsize=10.6, fontweight="bold", pad=8)
    ax2.tick_params(colors="#94a3b8", labelsize=8); ax2.grid(alpha=0.18, color="#64748b")
    for sp in ax2.spines.values(): sp.set_edgecolor("#334155")

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.set_facecolor("#131c31")
    dendrogram(Z_link, labels=lbls, ax=ax3, orientation="right", color_threshold=0.95, above_threshold_color="#64748b")
    ax3.tick_params(axis="y", colors="#f8fafc", labelsize=8.3); ax3.tick_params(axis="x", colors="#94a3b8", labelsize=8.0)
    ax3.set_xlabel("Autoseed v3 Stylistic Distance (Ward)", color="#e2e8f0", fontweight="bold")
    ax3.set_title("3. Unsupervised Phylogenetic Tree of 19 Guitarists", color="#7dd3fc", fontsize=11, fontweight="bold", pad=8)
    for sp in ax3.spines.values(): sp.set_edgecolor("#334155")

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.set_facecolor("#131c31")
    y_pos = np.arange(n_art)
    fast_v = [float(np.mean([d["stats"]["fast_frac"] for d in raw_corpus[artists[i]]])) for i in leaf_ord]
    shrd_v = [float(np.mean([d["stats"]["shred_burst"] for d in raw_corpus[artists[i]]])) for i in leaf_ord]
    min3_v = [float(np.mean([d["stats"]["min3_frac"] for d in raw_corpus[artists[i]]])) for i in leaf_ord]
    h_b = 0.26
    ax4.barh(y_pos - h_b, fast_v, h_b, color="#ef4444", label="Fast 16th-Note Rate")
    ax4.barh(y_pos,       shrd_v, h_b, color="#f59e0b", label="Sustained 4-Note Shred Bursts")
    ax4.barh(y_pos + h_b, min3_v, h_b, color="#38bdf8", label="Blues Minor-3rd Leaps")
    ax4.set_yticks(y_pos); ax4.set_yticklabels(lbl_ord, color="#f8fafc", fontsize=7.8, fontweight="bold")
    ax4.set_xlabel("Empirical Solo Note Proportion (Real MIDI)", color="#e2e8f0", fontweight="bold")
    ax4.set_title("4. Shred Velocity & Burst DNA Across All 19 Guitarists", color="#7dd3fc", fontsize=11, fontweight="bold", pad=8)
    ax4.legend(fontsize=7.8, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower right")
    ax4.tick_params(colors="#94a3b8", labelsize=8); ax4.grid(axis="x", alpha=0.2, color="#64748b")
    for sp in ax4.spines.values(): sp.set_edgecolor("#334155")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.955])
    map_png = os.path.join(OUT_DIR, "g3_19guitarist_shred_map.png")
    fig.savefig(map_png, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. RENDER 3 ZERO-AI ALGORITHMIC Q-A CALL-AND-RESPONSE SHRED DUELS!
    print("\n[3/4] Rendering 3 Zero-AI Algorithmic Q-A G3 Shred Duels (Trading 4s -> 2s -> 1s -> Harmonized Finale)...", flush=True)
    motif_banks = {g: extract_artist_motif_bank(raw_corpus[g], top_n=18) for g in artists}
    # Yngwie Neoclassical motif bank seeded from Harmonic Minor / Blackmore + Laiho neoclassical shred motifs!
    motif_banks["Yngwie_Malmsteen"] = [
        (3, 1, -1), (2, 1, 2), (-2, -1, -2), (3, 3, -3), (1, 3, -3),
        (-1, -3, -1), (2, 1, 3), (-3, -1, -2), (3, 2, 1), (-2, -2, -1),
        (4, 3, -3), (-3, 3, 1), (1, 2, 2), (-1, -2, -2),
    ] + motif_banks.get("Alexi_Laiho_COB", [])[:6]

    guitar = WorldGuitarEngine()
    drums  = WorldPercussionDrums()
    bass   = RealGrowlyBass()
    organ  = MultiSampleKeyboards("rock_organ")

    D_HARM_MIN = (0, 2, 3, 5, 7, 8, 11)
    D_BLUES    = (0, 3, 5, 6, 7, 10)
    D_DORIAN   = (0, 2, 3, 5, 7, 9, 10)
    A_HARM_MIN = (0, 2, 3, 5, 7, 8, 11)
    A_BLUES    = (0, 3, 5, 6, 7, 10)

    dm_chords = [(50, [50, 53, 57, 60]), (55, [55, 59, 62, 65]), (46, [46, 50, 53, 57]), (45, [45, 49, 52, 55])]
    am_chords = [(45, [45, 48, 52, 55]), (50, [50, 54, 57, 60]), (41, [41, 45, 48, 52]), (52, [52, 56, 59, 62])]

    duel_specs = [
        dict(
            file="01_QA_Duel_GaryMoore_vs_AlexiLaiho_COB_4s_2s_1s.wav",
            title="Duel 1: Gary Moore (Left, Half-Time Blues) ↔ Alexi Laiho / COB (Right, 16-nps Melodic-Death Shred)",
            desc="36 bars @ 132 BPM (D minor). True Zero-AI Call-and-Response (4s → 2s → 1s → Twin-Guitar Finale): Moore plays smoky unresolved PAF blues questions on Left; Alexi Laiho catches Moore's exact hanging pitch on Right and fires the contour back at 4× rhythmic diminution over double-time drums — then Moore catches Laiho's shrieking climax and stretches it back into slow half-time weeping bends!",
            bpm=132.0, root_pc=2, chords=dm_chords,
            artL="Gary_Moore", scL=D_BLUES, artR="Alexi_Laiho_COB", scR=D_HARM_MIN, guest=None, seed=811,
        ),
        dict(
            file="02_QA_Duel_Santana_vs_Yngwie_Neoclassical_4s_2s_1s.wav",
            title="Duel 2: Carlos Santana (Left, Latin Dorian) ↔ Yngwie Malmsteen (Right, Neoclassical Shred)",
            desc="36 bars @ 126 BPM (D Dorian / Harmonic Minor). Santana asks singing Mesa/Boogie questions over Afro-Cuban cowbell & timbales (Left); Yngwie catches the exact note on Right and explodes into 15-nps Marshall Plexi harmonic-minor cascades — escalating through Trading 4s, 2s, rapid-fire 1s, and a harmonized neoclassical 3rds climax!",
            bpm=126.0, root_pc=2, chords=dm_chords,
            artL="Carlos_Santana", scL=D_DORIAN, artR="Yngwie_Malmsteen", scR=D_HARM_MIN, guest=None, seed=822,
        ),
        dict(
            file="03_QA_Duel_VanHalen_vs_BobMarley_vs_RandyRhoads.wav",
            title="Duel 3: Eddie Van Halen (Left) ↔ Bob Marley One-Drop Dub (Center) ↔ Randy Rhoads (Right)",
            desc="36 bars @ 128 BPM (A minor). 3-Way Tempo-Gear-Shifting Q–A Summit: Eddie Van Halen's Eruption-seeded high-velocity leaps & bends (Left) trade exact pitch-handoff echoes with Bob Marley's One-Drop Reggae off-beat skank & dub echo (Center) and Randy Rhoads' classical-metal runs (Right)!",
            bpm=128.0, root_pc=9, chords=am_chords,
            artL="Eddie_Van_Halen", scL=A_BLUES, artR="Randy_Rhoads_Ozzy", scR=A_HARM_MIN,
            guest=("Bob_Marley", A_BLUES), seed=833,
        ),
    ]

    track_audits = []
    all_qa_pairs = []
    for sp in duel_specs:
        aud, pairs_t = render_qa_duel_track(
            sp["file"], sp["bpm"], sp["root_pc"], sp["chords"],
            sp["artL"], sp["scL"], sp["artR"], sp["scR"],
            motif_banks, guitar, drums, bass, organ, third_guest=sp["guest"], seed=sp["seed"],
        )
        all_qa_pairs.extend(pairs_t)
        track_audits.append(dict(file=sp["file"], title=sp["title"], desc=sp["desc"], **aud))

    # 4. QUANTITATIVE PERMUTATION PROOF OF ZERO-AI Q->A DEPENDENCE!
    qa_proof = verify_qa_dependence_permutation_test(all_qa_pairs, n_perm=500, seed=42)
    print(f"\n[4/4] ZERO-AI Q->A DEPENDENCE PERMUTATION PROOF ({qa_proof['n_qa_pairs']} Q-A pairs vs 500 shuffled controls):", flush=True)
    print(f"  Matched Score={qa_proof['matched_score']:.4f} (PitchHandoff={qa_proof['matched_pitch_handoff']:.3f}, ContourEcho={qa_proof['matched_contour_echo']:+.3f}) "
          f"vs Shuffled Null={qa_proof['exchanged_null_mean']:.4f} -> z = {qa_proof['z_score']:+.2f} sigma (p = {qa_proof['perm_p_value']:.4f})! "
          f"Tonic Resolution = {qa_proof['tonic_resolution_rate']*100:.0f}%!", flush=True)

    cdn_base = "https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@signed-recursive-autoseed/signed_recursive_autoseed/results/g3_shredders_qa_duels"
    write_shred_jukebox_html(os.path.join(OUT_DIR, "g3_shredders_qa_jukebox.html"), track_audits, qa_proof, cdn_base)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        n_guitarists=n_art,
        total_real_songs=int(len(y_all)),
        songs_per_guitarist={g: len(raw_corpus[g]) for g in artists},
        song_split_cv=dict(n_folds=n_splits, top1_acc=round(top1, 4), chance=round(chance, 4),
                           lift=round(top1 / chance, 2), top3_acc=round(top3, 4), macro_roc_auc=round(macro_auc, 4)),
        closest_pairs=[(a, b, round(float(s), 3)) for s, a, b in pairs[:6]],
        furthest_pairs=[(a, b, round(float(s), 3)) for s, a, b in pairs[-5:]],
        zero_ai_qa_dependence_proof=qa_proof,
        tracks=track_audits,
    )
    with open(os.path.join(OUT_DIR, "g3_shredders_qa_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE 19-Guitarist Shred Map + Zero-AI Q-A Duels in {summary['runtime_sec']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
