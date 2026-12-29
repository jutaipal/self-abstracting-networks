"""3-Tier Residual-Preserving Sound Bites — Count-Space Hypersphere-ADM-2 + Level-2 Varied Q-A Recall
+ Level-3 Piece-Specific Motif Palette & Cross-Section Theme Unity!

Implements Design B powered by Design A's Count-Space Hypersphere-ADM (`83%` sparse noise-pushed
transitions, AUC 0.737) and our fixed In-Tune Diatonic Bends + +/-25c Vibrato + Pre-Amp 2f/3f Feedback:

  Sound Bite 1 (`01_digdug_guitar_heroes_3Tier_HypersphereADM_L3Theme_16nps.wav`, 48 bars @ 132 BPM, ~91s):
    C64 SID Dig Dug Intro -> Dig Dug x Mozart Hypersphere-ADM Riff -> Gary Moore Blues ->
    EVH Eruption ADM-2 Tapping (14 nps) -> LEVEL-3 MID-SONG THEME RETURN (C64 SID + Twin Guitars!) ->
    Hypersphere-ADM Yngwie 16-nps Shred -> 8-Bar 3-Guitar Harmonized + C64 SID Stadium Finale!

  Sound Bite 2 (`02_g4_world_summit_v4_3Tier_HypersphereADM_L3Palette_16nps.wav`, 40 bars @ 106 BPM, ~95s):
    G4 World Summit v4 with a SHARED LEVEL-3 PIECE-WIDE HEAD THEME echoed & varied across all 4
    styles (Moore Blues -> Santana Latin Dorian -> Reggae One-Drop Dub -> Yngwie 16-nps Shred ->
    All-Star 3-Guitar Harmonized Finale), driven by Count-Space Hypersphere-ADM-2 + Layer-Cake!

  Sound Bite 3 (`03_mozart_vivaldi_digdug_3Tier_HypersphereADM_C64_SID.wav`, 32 bars @ 134 BPM, ~59s):
    Classic 2 Mozart : 4 Vivaldi : 4 Dig Dug on 1982 C64 MOS 6581 SID Chip upgraded with
    Count-Space Hypersphere-ADM Layer-Cake separation + explicit A-B-A'-Coda Level-3 return!
"""

import glob
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler
import pedalboard as pb

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-ur-autoseed")
from autoseed_graph import kmer_nd
from autoseed_graph.layer_cake import layer_cake_fit_binary

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from run_track_ag_joint_motifs_mixtype_c64_sid import (
    MIDI_CANON, SR as SR_SID,
    build_digdug_authentic_joint_blocks, extract_joint_bar_blocks_from_midi,
    stitch_joint_mixtype, render_c64_sid_6581_wav,
)
from run_track_ap_g3_duet_and_trio_authentic import (
    SR, RealGrowlyBass, MultiSampleKeyboards, place_stereo, master_save, audit_wav,
)
from run_track_ar_world_summit_fast_shred import (
    WorldPercussionDrums, process_world_rig, render_world_bass,
    CHORDS_BLUES, CHORDS_SANTANA, CHORDS_REGGAE, CHORDS_SHRED,
)
from run_track_aq_long_qa_g3_contrast import render_organ_pad_simple

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR, extract_lead_guitar_from_midi, load_wjazzd_metheny, snap_to_scale,
)
from signed_recursive_autoseed.layer_cake_guitarists_and_intune_blues import (
    InTuneExpressiveBluesEngine,
)
from signed_recursive_autoseed.music_autoseed_pwm_and_shards import (
    A, ALPH_LABELS, ivs_to_alph, markov1_model, discover_autoseed_pwms,
)
from signed_recursive_autoseed.g4_world_summit_v2_intune_and_layer_cake import (
    DIATONIC_BENDS_DM, DIATONIC_BENDS_DORIAN,
)
from signed_recursive_autoseed.g4_world_summit_v3_pwm_shards_layer_cake import (
    ALPH_TO_SEMITONES, is_homotypic_zero_pwm, harmonize_12tuple,
)
from signed_recursive_autoseed.music_pwm_damage_self_abstractor import (
    extract_motif_cloud_instances, sample_from_model,
)
from signed_recursive_autoseed.digdug_v2_classical_and_guitar_heroes_pwm_layer_cake import (
    wav_file_to_mp3, _blocks_to_phrase_seqs,
)
from signed_recursive_autoseed.benchmark_layer_cake_hypersphere_and_next_designs import (
    fit_hypersphere_musical_adm, scan_seq_hs,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/soundbites_3tier_hypersphere_adm"
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)

D_BLUES    = (0, 3, 5, 6, 7, 10)
D_DORIAN   = (0, 2, 3, 5, 7, 9, 10)
D_HARM_MIN = (0, 2, 3, 5, 7, 8, 11)
D_NAT_MIN  = (0, 2, 3, 5, 7, 8, 10)


def sample_semitones_hs_adm2(adm_obj: dict, rng: np.random.Generator, temp: float = 0.86) -> List[int]:
    """Draws a coherent W-interval phrase from ADM-2 + Exact Matched Closure (keeping single-note
    transitions, 3-note cycles, and exact pitch-closure intact!)."""
    row = sample_from_model(adm_obj, "adm2_matched", 1, rng, temp=temp)[0]
    return [int(ALPH_TO_SEMITONES[int(sym)][int(rng.integers(0, len(ALPH_TO_SEMITONES[int(sym)])))]) for sym in row]


def build_all_hypersphere_adm_models():
    """Fits Count-Space Hypersphere-Denoised Musical ADM-2 + Layer-Cake models for ALL 5 guitar
    voices (Moore, Santana, Reggae, EVH, Yngwie) + Mozart vs Vivaldi!"""
    print("\n================ FITTING COUNT-SPACE HYPERSPHERE-ADM-2 + LAYER-CAKE MODELS ================", flush=True)
    all_seqs, all_art = [], []
    for a in sorted(os.listdir(BITMIDI_DIR)):
        p = os.path.join(BITMIDI_DIR, a)
        if os.path.isdir(p):
            seqs_a = []
            for mp in sorted(glob.glob(os.path.join(p, "*.mid"))):
                r = extract_lead_guitar_from_midi(mp)
                if r is not None:
                    seqs_a.append(ivs_to_alph(np.diff(np.array([n[2] for n in r["notes"]], dtype=np.int32))))
            if len(seqs_a) >= 4:
                for s in seqs_a:
                    all_seqs.append(s); all_art.append(a)
    for r in load_wjazzd_metheny():
        all_seqs.append(ivs_to_alph(np.diff(np.array([n[2] for n in r["notes"]], dtype=np.int32))))
        all_art.append("Pat_Metheny")

    song_c4 = [kmer_nd.count_patches([s], (4,)) if len(s) >= 4 else Counter() for s in all_seqs]
    tot_c4 = Counter()
    for c in song_c4:
        tot_c4.update(c)
    bg_u, bg_t = markov1_model(all_seqs)
    bg_rt = markov1_model([s[::-1] for s in all_seqs])[1]
    full_bg = (bg_u, bg_t, bg_rt)

    fams = {
        "moore":   {"Gary_Moore", "BB_King", "Eric_Clapton", "David_Gilmour", "Jimi_Hendrix"},
        "santana": {"Carlos_Santana", "Slash", "Pat_Metheny"},
        "reggae":  {"Bob_Marley", "Mark_Knopfler"},
        "evh":     {"Eddie_Van_Halen"},
        "yngwie":  {"Alexi_Laiho_COB", "Helloween_Shred", "Emppu_Nightwish", "Kirk_Hammett",
                    "Randy_Rhoads_Ozzy", "Eddie_Van_Halen", "Ritchie_Blackmore"},
    }
    models = {}
    for role, aset in fams.items():
        y = np.array([1.0 if a in aset else 0.0 for a in all_art], dtype=np.float64)
        pos_s = [all_seqs[i] for i in range(len(all_seqs)) if y[i] == 1.0]
        neg_s = [all_seqs[i] for i in range(len(all_seqs)) if y[i] == 0.0]
        pos_c = Counter()
        for i in range(len(all_seqs)):
            if y[i] == 1.0:
                pos_c.update(song_c4[i])
        neg_c = tot_c4 - pos_c
        pw_p = discover_autoseed_pwms(pos_s, neg_s, k_core=4, max_pwms=12, extend_shards=True, max_flank=2,
                                      shard_min_ic_gain=0.18, min_pos_count=3, precomp_pos_c=pos_c, precomp_neg_c=neg_c, precomp_bg=full_bg)
        pw_n = discover_autoseed_pwms(neg_s, pos_s, k_core=4, max_pwms=10, extend_shards=True, max_flank=2,
                                      shard_min_ic_gain=0.18, min_pos_count=4, precomp_pos_c=neg_c, precomp_neg_c=pos_c, precomp_bg=full_bg)

        gen_adms, score_adms = [], []
        for m in pw_p:
            pi = extract_motif_cloud_instances(pos_s, m, max_mism=2, min_instances=4)
            if len(pi) >= 4:
                ni = extract_motif_cloud_instances(neg_s[:50], m, max_mism=2, min_instances=1)
                ao = fit_hypersphere_musical_adm(pi, ni, bg_u, bg_t, z_shell=1.50)
                score_adms.append(ao)
                if not is_homotypic_zero_pwm(m):
                    gen_adms.append(ao)
        for m in pw_n[:8]:
            pi = extract_motif_cloud_instances(neg_s, m, max_mism=2, min_instances=4)
            if len(pi) >= 4:
                ni = extract_motif_cloud_instances(pos_s[:50], m, max_mism=2, min_instances=1)
                score_adms.append(fit_hypersphere_musical_adm(pi, ni, bg_u, bg_t, z_shell=1.50))

        # Fit Layer-Cake directly on Count-Space Hypersphere-ADM features (`83%` sparse!)
        X_hs = np.stack([scan_seq_hs(s, score_adms, "adm_hs") for s in all_seqs])
        sc = StandardScaler().fit(X_hs)
        fit = layer_cake_fit_binary(sc.transform(X_hs), y, max_layers=6, per_layer_k=4, joint_solve=True,
                                    prune_tol=0.02, max_corr=0.80, l2_reg=0.08, n_null=32, alpha=0.05, seed=303 + len(role))
        z_pct = round(100.0 * float(np.mean([a["adm_zero_frac"] for a in score_adms])), 1)
        models[role] = dict(fit=fit, sc=sc, score_adms=score_adms, gen_adms=gen_adms[:6] or score_adms[:4], adm_zero_pct=z_pct)
        print(f"  [Hypersphere-ADM {role:7s}] L={fit['n_layers']} k={len(fit['active_ids']):2d} | ADM zeroed={z_pct:4.1f}% | top={''.join(models[role]['gen_adms'][0]['consensus'])}", flush=True)

    # Also load Mozart, Vivaldi & DigDug blocks + Mozart Hypersphere-ADMs!
    moz_blocks, viv_blocks = [], []
    for p in sorted(glob.glob(os.path.join(MIDI_CANON, "Mozart", "*.mid"))):
        moz_blocks.extend(extract_joint_bar_blocks_from_midi(p, "Mozart", max_blocks=20))
    for p in sorted(glob.glob(os.path.join(MIDI_CANON, "Vivaldi", "*.mid"))):
        viv_blocks.extend(extract_joint_bar_blocks_from_midi(p, "Vivaldi", max_blocks=20))
    dd_blocks = build_digdug_authentic_joint_blocks()
    moz_seqs = _blocks_to_phrase_seqs(moz_blocks, bars_per_chunk=4)
    viv_seqs = _blocks_to_phrase_seqs(viv_blocks, bars_per_chunk=4)
    bg_um, bg_tm = markov1_model(moz_seqs + viv_seqs)
    pw_m = discover_autoseed_pwms(moz_seqs, viv_seqs, k_core=4, max_pwms=10, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=4)
    pw_v = discover_autoseed_pwms(viv_seqs, moz_seqs, k_core=4, max_pwms=10, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=4)
    mv_adms, moz_gen = [], []
    for m in pw_m:
        pi = extract_motif_cloud_instances(moz_seqs, m, max_mism=2, min_instances=4)
        if len(pi) >= 4:
            ni = extract_motif_cloud_instances(viv_seqs, m, max_mism=2, min_instances=1)
            ao = fit_hypersphere_musical_adm(pi, ni, bg_um, bg_tm, z_shell=1.50)
            mv_adms.append(ao)
            if not is_homotypic_zero_pwm(m):
                moz_gen.append(ao)
    for m in pw_v:
        pi = extract_motif_cloud_instances(viv_seqs, m, max_mism=2, min_instances=4)
        if len(pi) >= 4:
            ni = extract_motif_cloud_instances(moz_seqs, m, max_mism=2, min_instances=1)
            mv_adms.append(fit_hypersphere_musical_adm(pi, ni, bg_um, bg_tm, z_shell=1.50))

    X_mv = np.stack([scan_seq_hs(s, mv_adms, "adm_hs") for s in (moz_seqs + viv_seqs)])
    y_mv = np.array([1.0] * len(moz_seqs) + [0.0] * len(viv_seqs), dtype=np.float64)
    sc_mv = StandardScaler().fit(X_mv)
    lc_mv = layer_cake_fit_binary(sc_mv.transform(X_mv), y_mv, max_layers=6, per_layer_k=4, joint_solve=True,
                                  prune_tol=0.02, max_corr=0.80, l2_reg=0.08, n_null=32, alpha=0.05, seed=1982)
    print(f"  [Hypersphere-ADM Moz/Viv ] L={lc_mv['n_layers']} k={len(lc_mv['active_ids']):2d} | ADM zeroed={100*np.mean([a['adm_zero_frac'] for a in mv_adms]):.1f}%", flush=True)
    classical = dict(moz_blocks=moz_blocks, viv_blocks=viv_blocks, dd_blocks=dd_blocks,
                     mv_adms=mv_adms, moz_gen=moz_gen[:5], sc_mv=sc_mv, lc_mv=lc_mv)
    return models, classical


def score_hs_adm_layer_cake(events_12: list, role: str, models: dict) -> float:
    pitches = np.array([int(e[2] + (round(e[4]) if e[9] == "up" else 0)) for e in events_12], dtype=np.int32)
    if len(pitches) < 6:
        return -10.0
    m = models[role]
    xz = m["sc"].transform(scan_seq_hs(ivs_to_alph(np.diff(pitches)), m["score_adms"], "adm_hs")[None])[0]
    aids = m["fit"]["active_ids"]
    return float(xz[aids] @ m["fit"]["weights"] + m["fit"]["bias"]) if aids else float(m["fit"]["bias"])


# ==============================================================================
# SOUND BITE 1: 48-BAR DIG DUG x MOZART x GUITAR HEROES WITH LEVEL-3 THEME RETURN!
# ==============================================================================
def render_soundbite_1_digdug_3tier(models: dict, classical: dict, gtr, drums, bass, organ) -> dict:
    print("\n================ [SOUND BITE 1/3] 48-BAR DIG DUG x GUITAR HEROES (3-TIER HYPERSPHERE-ADM + L3 RETURN!) ================", flush=True)
    bpm = 132.0
    dd_blocks = classical["dd_blocks"]
    moz_gen = classical["moz_gen"]
    Dm = (50, [50, 53, 57]); Gm = (55, [55, 58, 62]); Bb = (46, [46, 50, 53])
    C  = (48, [48, 52, 55]); A7 = (45, [45, 49, 52]); F  = (53, [53, 57, 60]); Edim = (52, [52, 55, 58])

    # 48-bar epic arc with explicit Level-3 Mid-Song Theme Return at bars 28-31 + 8-bar Finale 40-47!
    chords = (
        [Dm, C, Bb, A7] +                                      # 0-3:   C64 SID Dig Dug Intro
        [Dm, Bb, C, A7] * 2 +                                  # 4-11:  Dig Dug x Mozart L3 Theme A
        [Dm, Gm, Bb, A7] * 2 +                                 # 12-19: Gary Moore Blues (L3 Palette)
        [Dm, C, Bb, A7] * 2 +                                  # 20-27: EVH Eruption ADM-2 Tapping
        [Dm, Bb, C, A7] +                                      # 28-31: LEVEL-3 MID-SONG THEME RETURN!
        [Dm, Gm, C, F, Bb, Edim, A7, Dm] +                     # 32-39: Yngwie Hypersphere-ADM 16-nps Shred!
        [Dm, Bb, C, A7, Dm, Gm, Bb, Dm]                        # 40-47: 8-Bar All-Star + C64 SID Finale!
    )
    styles = (
        ["blues_quiet"] * 4 + ["shred_fast"] * 8 + ["blues_quiet"] * 8 +
        ["shred_fast"] * 8 + ["shred_fast"] * 4 + ["shred_fast"] * 8 + ["finale_world"] * 8
    )

    # C64 6581 SID appears in Intro (0-3), Theme A (4-7), LEVEL-3 MID-SONG RETURN (28-31), & Finale (40-47)!
    sid_events = []
    for bi in list(range(0, 8)) + list(range(28, 32)) + list(range(40, 48)):
        b0 = bi * 4.0
        blk = dd_blocks[bi % len(dd_blocks)]
        for t, d, rel_p, v in blk["lead_rel"]:
            sid_events.append((b0 + t, d, snap_to_scale(62 + rel_p, 2, D_NAT_MIN, 62, 86), 112, 1))
        for t, d, rel_p, v in blk["bass_rel"]:
            sid_events.append((b0 + t, d, snap_to_scale(50 + rel_p, 2, D_NAT_MIN, 38, 62), 100, 2))
        for p_a in chords[bi][1]:
            sid_events.append((b0, 3.8, int(p_a), 86, 3))
    tmp_sid = os.path.join(WAV_DIR, "_tmp_sb1_sid.wav")
    sid_44k = resample_poly(render_c64_sid_6581_wav(sid_events, tmp_sid, bpm=bpm, add_sid_drums=True).astype(np.float64), 2, 1).astype(np.float32)
    if os.path.exists(tmp_sid):
        os.remove(tmp_sid)

    rng = np.random.default_rng(314159)
    # Build Level-3 Piece-Specific Mozart Hook (pinned for Bars 8-11 AND varied recall in Bars 30-31!)
    l3_moz_hook = sample_semitones_hs_adm2(moz_gen[0], rng, temp=0.80)

    ev_riff_l, ev_riff_r = [], []
    def _add_dd_twin_bars(start_b, n_b):
        for k in range(n_b):
            b0 = (start_b + k) * 4.0
            blk = dd_blocks[k % len(dd_blocks)]
            for t, d, rel_p, v in blk["lead_rel"]:
                p = snap_to_scale(62 + rel_p, 2, D_HARM_MIN, 57, 79)
                ev_riff_l.append((b0 + t, min(0.45, d), p, 110, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
                ev_riff_r.append((b0 + t, min(0.45, d), snap_to_scale(p + 3, 2, D_HARM_MIN, 60, 82), 104, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))

    _add_dd_twin_bars(4, 4)   # Bars 4-7: Dig Dug twin riff
    _add_dd_twin_bars(28, 2)  # Bars 28-29: LEVEL-3 MID-SONG DIG DUG RETURN!

    # Bars 8-11 & Bars 30-31 (Varied L3 Mozart Hook Return!)
    for span in [(8, 4, False), (30, 2, True)]:
        sb, nb, is_ret = span
        cur_p = 74
        for k in range(nb):
            b0 = (sb + k) * 4.0
            # Same Level-3 hook head on even bars, fresh ADM-2 tail variation!
            fresh = sample_semitones_hs_adm2(moz_gen[k % len(moz_gen)], rng, temp=0.82)
            ivs = (l3_moz_hook[:4] + fresh[4:]) if (k % 2 == 0 or is_ret) else fresh
            t = 0.0
            for ki, iv in enumerate(ivs):
                if t >= 3.2:
                    break
                cur_p = snap_to_scale(cur_p + iv, 2, D_HARM_MIN, 62, 84)
                ev_riff_l.append((b0 + t, 0.44, cur_p, 109, 0.0, 0.0, "auto" if ki % 2 == 0 else "legato", 0.0, False, "up", "none", False))
                ev_riff_r.append((b0 + t, 0.44, snap_to_scale(cur_p + 3, 2, D_HARM_MIN, 65, 86), 103, 0.0, 0.0, "auto", 0.0, False, "up", "none", False))
                t += 0.48
            ev_riff_l.append((b0 + t, max(0.6, 3.85 - t), 74 if k == nb - 1 else 69, 115, 0.0, 22.0, "hard", 0.0, False, "up", "octave_2f" if k == nb - 1 else "none", False))

    # Gary Moore Blues Solo (Bars 12-19: Sparse 2-motif L3 Blues Palette + Varied Q-A Head Recall!)
    ev_moore = []
    m_pal = models["moore"]["gen_adms"][:2]
    m_hook = sample_semitones_hs_adm2(m_pal[0], rng, temp=0.82)
    cur_p = 74
    for ph in range(4):
        b0 = 12 * 4.0 + ph * 8.0; t = 0.35; ph_end = 7.45
        fresh = sample_semitones_hs_adm2(m_pal[ph % 2], rng, temp=0.84)
        # Level-2/3 varied head recall on phrases 0 & 2!
        ivs = (m_hook[:3] + fresh[3:]) if ph in (0, 2) else fresh
        if ph == 0:
            ev_moore.append((b0 + t, 0.48, cur_p, 102, 0.0, 0.0, "auto", -2.0, True, "up", "none", False))
            t += 0.48
        for ki, iv in enumerate(ivs[:5]):
            if t >= ph_end - 2.6:
                break
            cur_p = snap_to_scale(cur_p + iv, 2, D_BLUES, 62, 84)
            st = 0.44 if ki % 2 == 0 else 0.36
            ev_moore.append((b0 + t, st * 0.95, cur_p, 100 + ki * 3, 0.0, 0.0, "legato" if ki > 0 else "auto", 0.0, False, "up", "none", False))
            t += st
        src_p = [79, 79, 77, 72][ph]
        b_amt, b_mode = DIATONIC_BENDS_DM[src_p]
        if ph == 1:
            b_mode = "release"
        hold_d = min(2.35, max(1.3, ph_end - t))
        ev_moore.append((b0 + t, hold_d, src_p, 118, b_amt, 25.0, "hard", 0.0, ph in (0, 3), b_mode,
                         "fifth_3f" if ph in (1, 3) else "octave_2f", False))
        cur_p = src_p + (int(round(b_amt)) if b_mode == "up" else 0)
        t += hold_d + 0.45
        if t < ph_end - 0.6:
            p_end = snap_to_scale(cur_p - 2, 2, D_BLUES, 62, 84)
            ev_moore.append((b0 + t, min(0.95, ph_end - t), p_end, 102, 0.0, 22.0, "legato", 0.0, False, "up", "none", False))
            cur_p = p_end
    moore_out = cur_p

    # EVH Eruption ADM-2 Tapping (Bars 20-27: 14 nps zero-drift triads + L2 Q-A head recall!)
    ev_evh = []
    evh_pal = models["evh"]["gen_adms"][:2]
    evh_hook = sample_semitones_hs_adm2(evh_pal[0], rng, temp=0.78)
    cur_p = snap_to_scale(moore_out, 2, D_NAT_MIN, 67, 86)
    step_evh = 0.165
    for wave in range(4):
        b0 = 20 * 4.0 + wave * 8.0; t = 0.0; w_end = 6.35
        run_ivs = list(evh_hook) if wave in (0, 2) else []
        while len(run_ivs) < 42:
            run_ivs.extend(sample_semitones_hs_adm2(evh_pal[0 if wave != 1 else min(1, len(evh_pal) - 1)], rng, temp=0.80))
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
        src_p = 84 if wave in (1, 3) else 79
        ev_evh.append((b0 + t, 1.55, src_p, 118, 2.0, 25.0, "hard", 0.0, False, "up",
                       "fifth_3f" if wave in (1, 3) else "octave_2f", False))
        cur_p = src_p + 2

    # Yngwie Hypersphere-ADM Layer-Cake 16-nps Shred (Bars 32-39, bursting right out of the L3 Theme Return!)
    best_y, best_lg, all_lgs = None, -1e9, []
    step_y = 0.140
    y_pal = models["yngwie"]["gen_adms"][:3]
    for ci in range(32):
        rng_y = np.random.default_rng(91001 + ci * 43)
        y_hook = sample_semitones_hs_adm2(y_pal[0], rng_y, temp=0.82)
        cand = []
        cp = 74  # Catches L3 Theme Return tonic D5 cleanly!
        for wave in range(4):
            b0 = 32 * 4.0 + wave * 8.0; t = 0.0; w_end = 6.25
            run_ivs = list(y_hook) if wave in (0, 2) else []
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
            if wave in (1, 3):
                cand.append((b0 + t, 1.70, 84, 120, 2.0, 26.0, "hard", 0.0, False, "up", "fifth_3f", False))
                cp = 86
            else:
                tgt = snap_to_scale(cp, 2, (0, 7, 3), 74, 86)
                cand.append((b0 + t, 1.45, tgt, 116, 0.0, 25.0, "auto", 0.0, False, "up", "octave_2f", False))
                cp = tgt
        lg = score_hs_adm_layer_cake(cand, "yngwie", models)
        all_lgs.append(lg)
        if lg > best_lg:
            best_lg = lg; best_y = cand
    print(f"  [SB1 Yngwie Hypersphere-ADM Gain] Mean={np.mean(all_lgs):+.2f} -> Winner={best_lg:+.2f} ({best_lg-np.mean(all_lgs):+.2f})", flush=True)

    # 8-Bar All-Star 3-Guitar Harmonized Stadium Finale (Bars 40-47, A-A' soaring anthem + C64 SID!)
    fin_lead = []
    # Half 1 (Bars 40-43): Statement; Half 2 (Bars 44-47): Climactic Octave Lift & Bent 3f Sustain!
    f_seq = [
        (0.0, 0.5, 74), (0.5, 0.5, 76), (1.0, 0.5, 77), (1.5, 0.5, 79), (2.0, 1.9, 81),
        (4.0, 0.5, 81), (4.5, 0.5, 79), (5.0, 0.5, 77), (5.5, 0.5, 76), (6.0, 1.9, 77),
        (8.0, 0.5, 79), (8.5, 0.5, 81), (9.0, 0.5, 82), (9.5, 0.5, 81), (10.0, 1.9, 79),
        (12.0, 0.5, 77), (12.5, 0.5, 79), (13.0, 0.5, 81), (13.5, 0.5, 82), (14.0, 1.9, 81),
        # Bars 44-47: Soaring varied return lifting into high C6->D6 climax!
        (16.0, 0.5, 74), (16.5, 0.5, 77), (17.0, 0.5, 81), (17.5, 0.5, 82), (18.0, 1.9, 84),
        (20.0, 0.5, 84), (20.5, 0.5, 82), (21.0, 0.5, 81), (21.5, 0.5, 79), (22.0, 1.9, 81),
        (24.0, 0.5, 81), (24.5, 0.5, 82), (25.0, 0.5, 84), (25.5, 0.5, 82), (26.0, 1.9, 81),
    ]
    for qb, d, p in f_seq:
        fin_lead.append((qb, d, p, 112, 0.0, 22.0 if d >= 1.5 else 0.0, "hard", 0.0, False, "up",
                         "octave_2f" if d >= 1.5 else "none", False))
    fin_lead.append((28.0, 3.8, 84, 122, 2.0, 26.0, "hard", 0.0, False, "up", "fifth_3f", False))

    ev_m_all = ev_riff_l + ev_moore + harmonize_12tuple(fin_lead, -2, bar_offset=40)
    ev_e_all = ev_riff_r + ev_evh   + harmonize_12tuple(fin_lead,  0, bar_offset=40)
    ev_y_all = best_y               + harmonize_12tuple(fin_lead, +2, bar_offset=40)

    ns = int((len(chords) * 4.0 + 6.0) * (60.0 / bpm) * SR)
    s_m = process_world_rig(gtr.render_intune_voice(ev_m_all, ns, bpm, "moore",  seed=1101), "santana_boogie")
    s_e = process_world_rig(gtr.render_intune_voice(ev_e_all, ns, bpm, "yngwie", seed=1102), "yngwie_fast_shred")
    s_y = process_world_rig(gtr.render_intune_voice(ev_y_all, ns, bpm, "yngwie", seed=1103), "yngwie_fast_shred")

    g_mix = np.zeros((ns, 2), dtype=np.float32)
    place_stereo(g_mix, s_m.mean(axis=1), 0, gain=0.95, pan=-0.65)
    place_stereo(g_mix, s_e.mean(axis=1), 0, gain=0.94, pan=+0.05)
    place_stereo(g_mix, s_y.mean(axis=1), 0, gain=0.94, pan=+0.68)
    g_mix += 0.16 * (s_m + s_e + s_y)

    b_samp = int(4.0 * (60.0 / bpm) * SR)
    sid_st = np.zeros((ns, 2), dtype=np.float32)
    n_sid = min(ns, len(sid_44k))
    sid_st[:n_sid, 0] = sid_44k[:n_sid]; sid_st[:n_sid, 1] = sid_44k[:n_sid]
    env_sid = np.zeros(ns, dtype=np.float32)
    env_sid[:4 * b_samp] = 0.92
    env_sid[4 * b_samp:8 * b_samp] = 0.36
    env_sid[28 * b_samp:32 * b_samp] = 0.44   # Level-3 Mid-Song C64 SID Return!
    env_sid[40 * b_samp:] = 0.38
    sid_st *= env_sid[:, None]

    dr = drums.render_world_drums(styles, bpm, ns, seed=1110)
    bs = render_world_bass(bass, chords, styles, bpm, ns); st_bs = np.stack([bs, bs], axis=1)
    org = render_organ_pad_simple(chords, bpm, ns, organ)
    dr[:4 * b_samp] = 0.0; st_bs[:4 * b_samp] = 0.0; org[:4 * b_samp] = 0.0

    fn = "01_digdug_guitar_heroes_3Tier_HypersphereADM_L3Theme_16nps.wav"
    mastered = master_save(0.84 * g_mix + 0.52 * sid_st + 0.54 * dr + 0.44 * st_bs + 0.18 * org, os.path.join(WAV_DIR, fn))
    with pb.io.AudioFile(os.path.join(MP3_DIR, fn.replace(".wav", ".mp3")), "w", SR, 2) as mf:
        mf.write(mastered.T.astype(np.float32))
    aud = audit_wav(mastered); aud["dur_s"] = round(len(mastered) / float(SR), 2)
    spb = 60.0 / bpm
    ts_y = sorted([e[0] * spb for e in best_y])
    aud["yngwie_peak_1s_nps"] = int(max((sum(1 for x in ts_y[i:] if x <= t0 + 1.0) for i, t0 in enumerate(ts_y)), default=0))
    ts_e = sorted([e[0] * spb for e in ev_evh])
    aud["evh_peak_1s_nps"] = int(max((sum(1 for x in ts_e[i:] if x <= t0 + 1.0) for i, t0 in enumerate(ts_e)), default=0))
    print(f"  Rendered SB1: {aud['dur_s']:.1f}s | EVH={aud['evh_peak_1s_nps']} nps, Yngwie={aud['yngwie_peak_1s_nps']} nps!", flush=True)
    return dict(filename=fn, audit=aud, yngwie_gain=round(float(best_lg - np.mean(all_lgs)), 2))


# ==============================================================================
# SOUND BITE 2: G4 WORLD SUMMIT v4 — SHARED LEVEL-3 PIECE THEME ACROSS ALL 4 GENRES!
# ==============================================================================
def render_soundbite_2_g4_3tier(models: dict, gtr, drums, bass, organ) -> dict:
    print("\n================ [SOUND BITE 2/3] G4 WORLD SUMMIT v4 (SHARED LEVEL-3 THEME + HYPERSPHERE-ADM-2!) ================", flush=True)
    bpm = 106.0
    ch1 = CHORDS_BLUES + CHORDS_SANTANA + CHORDS_REGGAE + CHORDS_SHRED + CHORDS_SHRED
    st1 = ["blues_quiet"] * 8 + ["santana_latin"] * 8 + ["reggae"] * 8 + ["shred_fast"] * 8 + ["finale_world"] * 8

    # Level-3 Shared Piece Head Motif (4-interval rising-calling signature quoted by ALL 4 guitarists
    # in their own scale, rhythm & tone, then harmonized together in the Finale!)
    l3_shared_head = [+3, +2, +2, -2]  # Iconic rising D-minor vocal call!

    def _gen_g4_voice(role: str, start_bar: int, handoff_p: int, seed: int) -> Tuple[list, dict]:
        scale_map = {"moore": D_BLUES, "santana": D_DORIAN, "reggae": D_BLUES, "yngwie": D_HARM_MIN}
        bend_tbl  = DIATONIC_BENDS_DORIAN if role == "santana" else DIATONIC_BENDS_DM
        sc_pcs = scale_map[role]
        # Level-3 Sparse 3-Motif Palette per voice!
        pal = models[role]["gen_adms"][:3]
        b0 = start_bar * 4.0
        best_evs, best_lg, all_lgs = None, -1e9, []

        for ci in range(32):
            rng = np.random.default_rng(seed + ci * 59)
            evs = []
            if role == "yngwie":
                step_q = 0.115
                cur_p = snap_to_scale(handoff_p, 2, D_HARM_MIN, 64, 86)
                for wave in range(4):
                    t = wave * 8.0; w_end = (wave + 1) * 8.0 - (1.75 if wave in (1, 3) else 1.25)
                    # Wave 0 & Wave 2 open with the SHARED LEVEL-3 HEAD at blazing 16 nps!
                    run_ivs = (l3_shared_head * 2) if wave in (0, 2) else []
                    while len(run_ivs) < 56:
                        run_ivs.extend(sample_semitones_hs_adm2(pal[int(rng.integers(0, len(pal)))], rng, temp=0.82))
                    for ki, iv in enumerate(run_ivs):
                        if t >= w_end:
                            break
                        nxt = snap_to_scale(cur_p + iv, 2, D_HARM_MIN, 62, 88)
                        if nxt == cur_p:
                            nxt = snap_to_scale(cur_p + (2 if cur_p < 82 else -2), 2, D_HARM_MIN, 62, 88)
                        cur_p = nxt
                        evs.append((b0 + t, step_q * 0.96, cur_p, 110 if ki % 4 == 0 else 99,
                                    0.0, 0.0, "auto" if ki % 3 == 0 else "legato", 0.0, False, "up", "none", False))
                        t += step_q
                    if wave in (1, 3):
                        evs.append((b0 + t, 1.70 if wave == 1 else 2.25, 84, 120, 2.0, 26.0, "hard", 0.0, False, "up", "fifth_3f", False))
                        cur_p = 86
                    else:
                        tgt = snap_to_scale(cur_p, 2, (0, 7, 3), 74, 86)
                        evs.append((b0 + t, 1.20, tgt, 116, 0.0, 25.0, "auto", 0.0, False, "up", "octave_2f", False))
                        cur_p = tgt
            elif role == "reggae":
                cur_p = snap_to_scale(handoff_p, 2, D_BLUES, 64, 82)
                for ph in range(4):
                    t = ph * 8.0 + 0.50; ph_end = (ph + 1) * 8.0 - 1.35
                    fresh = sample_semitones_hs_adm2(pal[ph % len(pal)], rng, temp=0.84)
                    # Quote the shared Level-3 Head in clean dub space on phrase 0 & phrase 2!
                    ivs = (l3_shared_head + fresh[4:]) if ph in (0, 2) else fresh
                    for seg, chunk in enumerate([ivs[:4], ivs[4:]]):
                        if not chunk or t >= ph_end - 0.8:
                            break
                        for ki, iv in enumerate(chunk):
                            if t >= ph_end - 0.9:
                                break
                            cur_p = snap_to_scale(cur_p + iv, 2, D_BLUES, 62, 83)
                            st = 0.50 if rng.random() < 0.65 else 0.25
                            evs.append((b0 + t, st * 0.90, cur_p, 98 if ki == 0 else 90,
                                        0.0, 0.0, "auto" if ki == 0 else "legato",
                                        -2.0 if (ph == 0 and seg == 0 and ki == 0) else 0.0, False, "up", "none", False))
                            t += st
                        if cur_p in (77, 79) and rng.random() < 0.45:
                            evs.append((b0 + t, 1.15, cur_p, 102, 2.0, 15.0, "auto", 0.0, False, "up", "none", False))
                            cur_p += 2
                        else:
                            evs.append((b0 + t, 1.05, cur_p, 100, 0.0, 14.0, "auto", 0.0, False, "up", "none", False))
                        t += 2.25
            else:
                lo, hi = (62, 84) if role == "moore" else (65, 86)
                cur_p = snap_to_scale(handoff_p, 2, sc_pcs, lo, hi)
                for ph in range(4):
                    t = ph * 8.0 + (0.45 if ph > 0 else 0.25); ph_end = (ph + 1) * 8.0 - 0.55
                    if ph == 0:
                        evs.append((b0 + t, 0.42, cur_p, 100, 0.0, 0.0, "auto", -2.0, role == "moore", "up", "none", False))
                        t += 0.42
                    fresh = sample_semitones_hs_adm2(pal[ph % len(pal)], rng, temp=0.84)
                    # Level-3 Shared Head on phrase 0 & varied return on phrase 2!
                    ivs = (l3_shared_head + fresh[4:]) if ph in (0, 2) else fresh
                    for ki, iv in enumerate(ivs[:5]):
                        if t >= ph_end - 2.6:
                            break
                        cur_p = snap_to_scale(cur_p + iv, 2, sc_pcs, lo, hi)
                        st = (0.42 if ki % 2 == 0 else 0.34) if role == "moore" else (0.34 if ki % 2 == 0 else 0.28)
                        evs.append((b0 + t, st * 0.96, cur_p, 98 + min(14, ki * 3), 0.0, 0.0,
                                    "legato" if ki > 0 else "auto", 0.0, False, "up", "none", False))
                        t += st
                    src_p = min(bend_tbl.keys(), key=lambda bp: abs(bp - cur_p))
                    if role == "santana" and ph == 1: src_p = 81
                    elif role == "santana" and ph == 3: src_p = 84
                    elif role == "moore" and ph == 0: src_p = 79
                    elif role == "moore" and ph == 3: src_p = 72
                    b_amt, b_mode = bend_tbl[src_p]
                    if role == "moore" and ph == 1 and src_p == 79:
                        b_mode = "release"
                    hold_d = min(2.40 if ph in (0, 3) else 1.85, max(1.15, ph_end - t))
                    fb_m = "fifth_3f" if (ph in (1, 3) and hold_d >= 1.45) else ("octave_2f" if hold_d >= 1.35 else "none")
                    evs.append((b0 + t, hold_d, src_p, 118, b_amt, 25.0, "hard", 0.0,
                                role == "moore" and ph in (0, 3), b_mode, fb_m, False))
                    cur_p = src_p + (int(round(b_amt)) if b_mode == "up" else 0)
                    t += hold_d + 0.42
                    for ti, iv in enumerate((ivs[5:] or [-2, -2])[:2]):
                        if t >= ph_end - 0.55:
                            break
                        cur_p = snap_to_scale(cur_p + (iv if iv != 0 else -2), 2, sc_pcs, lo, hi)
                        is_last = (ti == 1)
                        dur_t = min(1.05, ph_end - t) if is_last else 0.36
                        is_b3 = is_last and ((cur_p - 2) % 12 == 3)
                        evs.append((b0 + t, dur_t, cur_p, 102 if is_last else 96,
                                    0.25 if is_b3 else 0.0, 22.0 if is_last else 0.0,
                                    "legato" if ti > 0 else "auto", 0.0, False,
                                    "curl" if is_b3 else "up", "none", False))
                        t += dur_t

            lg = score_hs_adm_layer_cake(evs, role, models)
            all_lgs.append(lg)
            if lg > best_lg:
                best_lg = lg; best_evs = evs

        le = best_evs[-1]
        out_p = int(le[2] + (round(le[4]) if le[9] == "up" else 0))
        return best_evs, dict(role=role, gain=round(float(best_lg - np.mean(all_lgs)), 2), out_p=out_p)

    ev_m, mm = _gen_g4_voice("moore",   0,  74,       seed=50101)
    ev_s, ms = _gen_g4_voice("santana", 8,  mm["out_p"], seed=50202)
    ev_r, mr = _gen_g4_voice("reggae",  16, ms["out_p"], seed=50303)
    ev_y, my = _gen_g4_voice("yngwie",  24, mr["out_p"], seed=50404)
    print(f"  [SB2 Hypersphere-ADM Gains] Moore={mm['gain']:+.2f}, Santana={ms['gain']:+.2f}, Reggae={mr['gain']:+.2f}, Yngwie={my['gain']:+.2f}", flush=True)

    # All-Star Finale built directly by harmonizing the SHARED LEVEL-3 HEAD into a soaring 8-bar anthem!
    rng_f = np.random.default_rng(50505)
    fin_lead = []
    cur_p = 74
    for ph in range(4):
        b_ph = ph * 8.0; t = 0.0
        tail = sample_semitones_hs_adm2(models["santana"]["gen_adms"][0], rng_f, temp=0.80)
        ivs = (l3_shared_head + tail[:2]) if ph in (0, 2) else ([-2, +2] + l3_shared_head)
        for ki, iv in enumerate(ivs[:5]):
            cur_p = snap_to_scale(cur_p + iv, 2, D_NAT_MIN, 69, 84)
            st = 0.50 if ki < 3 else 0.75
            fin_lead.append((b_ph + t, st * 0.94, cur_p, 110, 0.0, 0.0, "auto" if ki in (0, 3) else "legato", 0.0, False, "up", "none", False))
            t += st
        src_p = 79 if ph in (0, 2) else (72 if ph == 1 else 84)
        b_amt, b_mode = DIATONIC_BENDS_DM[src_p]
        hold_d = 3.20 if ph == 3 else 2.25
        fin_lead.append((b_ph + t, hold_d, src_p, 120, b_amt, 25.0, "hard", 0.0, False, b_mode,
                         "fifth_3f" if ph in (1, 3) else "octave_2f", False))
        cur_p = src_p + int(round(b_amt))
        t += hold_d
        if ph < 3 and t < 7.2:
            p_res = snap_to_scale(cur_p - 2, 2, D_NAT_MIN, 69, 84)
            fin_lead.append((b_ph + t, 0.75, p_res, 108, 0.0, 22.0, "legato", 0.0, False, "up", "none", False))
            cur_p = p_res

    ev_m_all = ev_m + harmonize_12tuple(fin_lead, -2, bar_offset=32)
    ev_s_all = ev_s + harmonize_12tuple(fin_lead,  0, bar_offset=32)
    ev_r_all = ev_r
    ev_y_all = ev_y + harmonize_12tuple(fin_lead, +2, bar_offset=32)

    ns = int((len(ch1) * 4.0 + 7.0) * (60.0 / bpm) * SR)
    s_m = process_world_rig(gtr.render_intune_voice(ev_m_all, ns, bpm, "moore",   seed=1201), "santana_boogie")
    s_s = process_world_rig(gtr.render_intune_voice(ev_s_all, ns, bpm, "santana", seed=1202), "santana_boogie")
    s_r = process_world_rig(gtr.render_intune_voice(ev_r_all, ns, bpm, "moore",   seed=1203), "reggae_clean_dub")
    s_y = process_world_rig(gtr.render_intune_voice(ev_y_all, ns, bpm, "yngwie",  seed=1204), "yngwie_fast_shred")
    s_sk = gtr.render_reggae_skank(ch1, st1, bpm, ns, seed=1205)

    g_mix = np.zeros((ns, 2), dtype=np.float32)
    place_stereo(g_mix, s_m.mean(axis=1), 0, gain=0.95, pan=-0.72)
    place_stereo(g_mix, s_s.mean(axis=1), 0, gain=0.96, pan=-0.28)
    place_stereo(g_mix, s_r.mean(axis=1), 0, gain=0.94, pan=+0.28)
    place_stereo(g_mix, s_y.mean(axis=1), 0, gain=0.92, pan=+0.74)
    g_mix += 0.16 * s_m + 0.18 * s_s + 0.24 * s_r + 0.16 * s_y + 0.48 * s_sk

    dr = drums.render_world_drums(st1, bpm, ns, seed=1210)
    bs = render_world_bass(bass, ch1, st1, bpm, ns); st_bs = np.stack([bs, bs], axis=1)
    org = render_organ_pad_simple(ch1, bpm, ns, organ)

    fn = "02_g4_world_summit_v4_3Tier_HypersphereADM_L3Palette_16nps.wav"
    mastered = master_save(0.86 * g_mix + 0.56 * dr + 0.45 * st_bs + 0.20 * org, os.path.join(WAV_DIR, fn))
    with pb.io.AudioFile(os.path.join(MP3_DIR, fn.replace(".wav", ".mp3")), "w", SR, 2) as mf:
        mf.write(mastered.T.astype(np.float32))
    aud = audit_wav(mastered); aud["dur_s"] = round(len(mastered) / float(SR), 2)
    spb = 60.0 / bpm
    ts_y = sorted([e[0] * spb for e in ev_y])
    aud["yngwie_peak_1s_nps"] = int(max((sum(1 for x in ts_y[i:] if x <= t0 + 1.0) for i, t0 in enumerate(ts_y)), default=0))
    print(f"  Rendered SB2: {aud['dur_s']:.1f}s | Yngwie={aud['yngwie_peak_1s_nps']} nps!", flush=True)
    return dict(filename=fn, audit=aud, gains=dict(moore=mm["gain"], santana=ms["gain"], reggae=mr["gain"], yngwie=my["gain"]))


# ==============================================================================
# SOUND BITE 3: 2 MOZART : 4 VIVALDI : 4 DIG DUG (HYPERSPHERE-ADM + L3 A-B-A' C64 SID!)
# ==============================================================================
def render_soundbite_3_classical_c64_3tier(classical: dict) -> dict:
    print("\n================ [SOUND BITE 3/3] 2 MOZART : 4 VIVALDI : 4 DIG DUG (HYPERSPHERE-ADM + L3 A-B-A' C64 SID!) ================", flush=True)
    moz_b, viv_b, dd_b = classical["moz_blocks"], classical["viv_blocks"], classical["dd_blocks"]
    mv_adms, sc_mv, lc_mv = classical["mv_adms"], classical["sc_mv"], classical["lc_mv"]
    aids = lc_mv["active_ids"]

    def _blk_logit(blk):
        ps = np.array([60 + x[2] for x in blk["lead_rel"]], dtype=np.int32)
        if len(ps) < 5 or not aids:
            return 0.0
        xz = sc_mv.transform(scan_seq_hs(ivs_to_alph(np.diff(ps)), mv_adms, "adm_hs")[None])[0]
        return float(xz[aids] @ lc_mv["weights"] + lc_mv["bias"])

    wm = np.array([math.exp(np.clip(0.35 * _blk_logit(b), -1.2, 1.2)) for b in moz_b]); wm /= wm.sum()
    wv = np.array([math.exp(np.clip(-0.35 * _blk_logit(b), -1.2, 1.2)) for b in viv_b]); wv /= wv.sum()
    wd = np.ones(len(dd_b)) / len(dd_b)

    # Explicit A - B - A' - Coda Level-3 32-bar architecture (same 2:4:4 ratio!)
    prog_roots = [0, 0, 7, 0,  9, 5, 7, 0,  0, 5, 7, 0,  9, 2, 7, 0] * 2
    srcs = [
        "DigDug", "DigDug", "Vivaldi", "Vivaldi", "Mozart", "Vivaldi", "DigDug", "DigDug",  # A (0-7)
        "Vivaldi", "Vivaldi", "Mozart", "Vivaldi", "DigDug", "DigDug", "Vivaldi", "Mozart", # B (8-15)
        "DigDug", "DigDug", "Vivaldi", "Vivaldi", "Mozart", "Vivaldi", "DigDug", "DigDug",  # A' EXACT L3 RETURN (16-23)!
        "Vivaldi", "Mozart", "DigDug", "DigDug", "Vivaldi", "Mozart", "DigDug", "DigDug",   # Coda (24-31)
    ]
    sched = [(s, prog_roots[i], s == "DigDug") for i, s in enumerate(srcs)]
    pools = {"Mozart": moz_b, "Vivaldi": viv_b, "DigDug": dd_b}
    weights = {"Mozart": wm, "Vivaldi": wv, "DigDug": wd}

    best_ev, best_sep, all_seps = None, -1e9, []
    for ci in range(48):
        ev, _, _ = stitch_joint_mixtype(pools, sched, block_weights=weights, seed=65810 + ci * 19, repeat_theme=True)
        # Enforce true Level-3 A' thematic return on bars 16-21 (copying bars 0-5 intact, then varying bars 22-23!)
        a_theme = [(qb + 64.0, d, p, v, st) for (qb, d, p, v, st) in ev if qb < 24.0]
        ev_l3 = [e for e in ev if not (64.0 <= e[0] < 88.0)] + a_theme
        mp = [p for qb, _, p, _, st in sorted(ev_l3) if st == 1 and srcs[min(31, int(qb // 4.0))] == "Mozart"]
        vp = [p for qb, _, p, _, st in sorted(ev_l3) if st == 1 and srcs[min(31, int(qb // 4.0))] == "Vivaldi"]
        sep = 0.0
        if len(mp) >= 8 and len(vp) >= 8 and aids:
            xzm = sc_mv.transform(scan_seq_hs(ivs_to_alph(np.diff(mp)), mv_adms, "adm_hs")[None])[0]
            xzv = sc_mv.transform(scan_seq_hs(ivs_to_alph(np.diff(vp)), mv_adms, "adm_hs")[None])[0]
            sep = float((xzm[aids] - xzv[aids]) @ lc_mv["weights"])
        all_seps.append(sep)
        if sep > best_sep:
            best_sep = sep; best_ev = ev_l3

    fn = "03_mozart_vivaldi_digdug_3Tier_HypersphereADM_C64_SID.wav"
    wav_p = os.path.join(WAV_DIR, fn)
    mix = render_c64_sid_6581_wav(best_ev, wav_p, bpm=134.0, add_sid_drums=True)
    wav_file_to_mp3(wav_p, os.path.join(MP3_DIR, fn.replace(".wav", ".mp3")))
    dur = round(len(mix) / float(SR_SID), 2)
    gain = round(float(best_sep - np.mean(all_seps)), 2)
    print(f"  Rendered SB3 (C64 SID A-B-A'): {dur:.1f}s | Hypersphere-ADM Sep Gain={gain:+.2f}", flush=True)
    return dict(filename=fn, dur_s=dur, sep_gain=gain)


def main():
    t0 = time.time()
    models, classical = build_all_hypersphere_adm_models()
    gtr   = InTuneExpressiveBluesEngine()
    drums = WorldPercussionDrums()
    bass  = RealGrowlyBass()
    organ = MultiSampleKeyboards("rock_organ")

    sb1 = render_soundbite_1_digdug_3tier(models, classical, gtr, drums, bass, organ)
    sb2 = render_soundbite_2_g4_3tier(models, gtr, drums, bass, organ)
    sb3 = render_soundbite_3_classical_c64_3tier(classical)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>3-Tier Hypersphere-ADM Sound Bites — Dig Dug, G4 World Summit v4 &amp; C64 Classical</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b1120; color: #f8fafc; padding: 26px 18px 64px; }}
    .wrap {{ max-width: 1040px; margin: 0 auto; }}
    h1 {{ text-align: center; color: #f59e0b; margin: 0 0 8px; }}
    .sub {{ text-align: center; color: #94a3b8; margin: 0 0 22px; font-size: 0.94rem; line-height: 1.5; }}
    .tracks {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
    .tcard {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }}
    .thead {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 6px; flex-wrap: wrap; }}
    .ttitle {{ font-weight: 700; font-size: 1.06rem; color: #38bdf8; }}
    .tbadge {{ font-size: 0.82rem; font-weight: 700; padding: 3px 9px; border-radius: 999px; background: #0f172a; color: #34d399; }}
    .tdesc {{ color: #cbd5e1; font-size: 0.89rem; margin: 0 0 12px; line-height: 1.48; }}
    audio {{ width: 100%; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>3-Tier Hypersphere-ADM Sound Bites (L1 ADM-2 + L2 Q&ndash;A + L3 Piece Theme)</h1>
    <p class="sub">
      Built with our improved <strong>Count-Space Conformal Hypersphere-ADM</strong> (zeroes ~83% of transition noise before <code>log</code>), <strong>ADM-2 + Exact Closure</strong> (unbroken single-note &amp; arpeggio paths), <strong>Level-2 Varied Q&ndash;A Recall</strong>, and a <strong>Level-3 Piece-Specific Theme Palette</strong> that carries a recognizable hook across the entire composition!
    </p>
    <div class="tracks">
      <div class="tcard" style="border-color:#34d399;">
        <div class="thead"><span class="ttitle" style="color:#34d399;">1. 48-Bar Dig Dug &times; Mozart &times; Guitar Heroes — 3-Tier Hypersphere-ADM + Mid-Song Theme Return</span><span class="tbadge">132 BPM · {sb1['audit']['dur_s']:.0f}s · EVH {sb1['audit']['evh_peak_1s_nps']} nps / Yngwie {sb1['audit']['yngwie_peak_1s_nps']} nps</span></div>
        <p class="tdesc"><strong>C64 SID Intro (0:00) &rarr; Dig Dug &times; Mozart Riff (0:07) &rarr; Gary Moore Blues (0:22) &rarr; EVH Eruption ADM-2 Tapping (0:36) &rarr; LEVEL-3 MID-SONG THEME RETURN (0:51) &rarr; Hypersphere-ADM Yngwie 16-nps Shred (0:58, gain {sb1['yngwie_gain']:+.2f}) &rarr; 8-Bar 3-Guitar + C64 SID Encore Finale (1:12)!</strong></p>
        <audio controls preload="none">
          <source src="wavs/{sb1['filename']}" type="audio/wav" />
          <source src="CDN_BASE/mp3s/{sb1['filename'].replace('.wav', '.mp3')}" type="audio/mpeg" />
        </audio>
      </div>
      <div class="tcard">
        <div class="thead"><span class="ttitle">2. G4 World Summit v4 — Shared Level-3 Piece Theme Across All 4 Genres (Moore, Santana, Reggae, Yngwie)</span><span class="tbadge">106 BPM · {sb2['audit']['dur_s']:.0f}s · Yngwie {sb2['audit']['yngwie_peak_1s_nps']} nps</span></div>
        <p class="tdesc">All 4 guitarists inherit &amp; vary ONE shared Level-3 rising head motif in their own scale, rhythm, and tone (Blues &rarr; Latin Dorian &rarr; Reggae Dub &rarr; 16-nps Harmonic Minor &rarr; 3-Guitar Harmonized Finale), steered by Hypersphere-ADM Layer-Cake (Santana {sb2['gains']['santana']:+.2f}, Reggae {sb2['gains']['reggae']:+.2f}, Yngwie {sb2['gains']['yngwie']:+.2f})!</p>
        <audio controls preload="none">
          <source src="wavs/{sb2['filename']}" type="audio/wav" />
          <source src="CDN_BASE/mp3s/{sb2['filename'].replace('.wav', '.mp3')}" type="audio/mpeg" />
        </audio>
      </div>
      <div class="tcard">
        <div class="thead"><span class="ttitle">3. 2 Mozart : 4 Vivaldi : 4 Dig Dug — Hypersphere-ADM + Level-3 A&ndash;B&ndash;A&#39;&ndash;Coda on 1982 C64 SID</span><span class="tbadge">134 BPM · {sb3['dur_s']:.0f}s · Sep Gain {sb3['sep_gain']:+.2f}</span></div>
        <p class="tdesc">Intact 1-bar joint blocks weighted by Count-Space Hypersphere-ADM Mozart-vs-Vivaldi Layer-Cake with explicit A&ndash;B&ndash;A&#39;&ndash;Coda thematic return at Bar 16 on the 1982 Commodore 64 MOS 6581 SID chip!</p>
        <audio controls preload="none">
          <source src="wavs/{sb3['filename']}" type="audio/wav" />
          <source src="CDN_BASE/mp3s/{sb3['filename'].replace('.wav', '.mp3')}" type="audio/mpeg" />
        </audio>
      </div>
    </div>
  </div>
</body>
</html>"""
    with open(os.path.join(OUT_DIR, "soundbites_3tier_jukebox.html"), "w") as f:
        f.write(html)

    with open(os.path.join(OUT_DIR, "soundbites_3tier_summary.json"), "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), sb1=sb1, sb2=sb2, sb3=sb3), f, indent=2)
    print(f"\nDONE all 3 Sound Bites in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
