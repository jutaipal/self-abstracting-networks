"""Dig Dug Revived v2 — Classical Mixtype (2 Mozart : 4 Vivaldi : 4 Dig Dug on C64 SID & Concert
Harpsichord/Piano) + Dig Dug x Mozart x Guitar Heroes (Moore, EVH Eruption PWM & 16-nps Yngwie)
Powered by Autoseed Multinomial-1 Shard-Extended Musical PWMs + `autoseed_graph.layer_cake` CMI
+ Fixed In-Tune Bends & Pre-Amp 2f/3f Harmonic Feedback!

Preserves the exact beloved formats of Track AG (`2moz:4viv:4digdug` on 1982 C64 MOS 6581 SID &
Concert Harpsichord/Piano) and Track AM (`Dig Dug Requiem`), upgraded end-to-end with our new models:
  Track 1: `01_digdug_2moz_4viv_4digdug_PWM_LayerCake_C64_SID.wav` (32 bars @ 134 BPM, C64 6581 SID)
  Track 2: `02_digdug_2moz_4viv_4digdug_PWM_LayerCake_Harpsichord_Piano.wav` (Concert Harpsichord + Piano)
  Track 3: `03_digdug_guitar_heroes_moore_evh_yngwie_mozart_PWM_LayerCake_16nps.wav` (40 bars @ 132 BPM,
            44.1 kHz Stereo: C64 SID Intro -> Dig Dug x Mozart Riff -> Moore Blues -> EVH Eruption
            Shard-PWM Tapping -> 16-nps Yngwie Shred -> 3-Guitar + C64 SID All-Star Finale!)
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
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler
import pedalboard as pb

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-ur-autoseed")
from autoseed_graph import kmer_nd
from autoseed_graph.layer_cake import layer_cake_fit_binary

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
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

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR, extract_lead_guitar_from_midi, load_wjazzd_metheny, snap_to_scale,
)
from signed_recursive_autoseed.layer_cake_guitarists_and_intune_blues import (
    InTuneExpressiveBluesEngine,
)
from signed_recursive_autoseed.music_autoseed_pwm_and_shards import (
    A, ALPH_LABELS, ivs_to_alph, markov1_model, discover_autoseed_pwms, scan_seq_with_pwms,
)
from signed_recursive_autoseed.g4_world_summit_v2_intune_and_layer_cake import (
    DIATONIC_BENDS_DM,
)
from signed_recursive_autoseed.g4_world_summit_v3_pwm_shards_layer_cake import (
    ALPH_TO_SEMITONES,
    is_homotypic_zero_pwm,
    sample_intervals_from_pwm,
    harmonize_12tuple,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/digdug_v2_pwm_layer_cake"
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)


def wav_file_to_mp3(wav_path: str, mp3_path: str):
    """Encodes any mono/stereo WAV file cleanly into stereo MP3 for fast CDN playback."""
    sr_in, data = wavfile.read(wav_path)
    if data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    else:
        arr = data.astype(np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    with pb.io.AudioFile(mp3_path, "w", int(sr_in), 2) as mf:
        mf.write(arr.T.astype(np.float32))


# ==============================================================================
# PART 1: CLASSICAL DIG DUG MIXTYPE (2 MOZART : 4 VIVALDI : 4 DIG DUG)
#         POWERED BY SHARD-EXTENDED MUSICAL PWMs + `autoseed_graph.layer_cake`!
# ==============================================================================
def _blocks_to_phrase_seqs(blocks: List[dict], bars_per_chunk: int = 4) -> List[np.ndarray]:
    """Groups consecutive intact bars from the same piece into non-overlapping 4-bar musical
    phrases (~25-45 notes each) so Layer-Cake has strong statistical power on Mozart vs Vivaldi!"""
    by_file = {}
    for b in blocks:
        by_file.setdefault(b["file"], []).append(b)
    seqs = []
    for fn, blks in sorted(by_file.items()):
        for i in range(0, len(blks), bars_per_chunk):
            chunk = blks[i:i + bars_per_chunk]
            pitches = []
            for b in chunk:
                pitches.extend([60 + x[2] for x in b["lead_rel"]])
            if len(pitches) >= 14:
                seqs.append(ivs_to_alph(np.diff(np.array(pitches, dtype=np.int32))))
    return seqs


def build_classical_digdug_pwm_mixtype():
    print("\n================ [1/2] CLASSICAL DIG DUG (2 MOZART : 4 VIVALDI : 4 DIG DUG) — PWM + LAYER-CAKE ================", flush=True)
    moz_blocks, viv_blocks = [], []
    for p in sorted(glob.glob(os.path.join(MIDI_CANON, "Mozart", "*.mid"))):
        moz_blocks.extend(extract_joint_bar_blocks_from_midi(p, "Mozart", max_blocks=20))
    for p in sorted(glob.glob(os.path.join(MIDI_CANON, "Vivaldi", "*.mid"))):
        viv_blocks.extend(extract_joint_bar_blocks_from_midi(p, "Vivaldi", max_blocks=20))
    dd_blocks = build_digdug_authentic_joint_blocks()
    print(f"  Loaded intact joint 1-bar blocks: Mozart={len(moz_blocks)}, Vivaldi={len(viv_blocks)}, DigDug={len(dd_blocks)}", flush=True)

    # 1. Discover Shard-Extended Musical PWMs (Mozart vs Vivaldi) & fit Layer-Cake CMI classifier!
    moz_seqs = _blocks_to_phrase_seqs(moz_blocks, bars_per_chunk=4)
    viv_seqs = _blocks_to_phrase_seqs(viv_blocks, bars_per_chunk=4)
    print(f"  Mozart/Vivaldi 4-bar phrase corpus for Layer-Cake PWM peeling: Mozart={len(moz_seqs)}, Vivaldi={len(viv_seqs)}", flush=True)
    pw_moz = discover_autoseed_pwms(moz_seqs, viv_seqs, k_core=4, max_pwms=10, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=4)
    pw_viv = discover_autoseed_pwms(viv_seqs, moz_seqs, k_core=4, max_pwms=10, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=4)
    mv_bank = pw_moz + pw_viv
    mv_names = ([f"MozPWM({''.join(m['consensus'])},W={m['width']})" for m in pw_moz] +
                [f"VivPWM({''.join(m['consensus'])},W={m['width']})" for m in pw_viv])
    mv_fnames = [f"{nm}_{t}" for nm in mv_names for t in ("max", "occ")]

    X_mv = np.stack([scan_seq_with_pwms(s, mv_bank) for s in (moz_seqs + viv_seqs)])
    y_mv = np.array([1.0] * len(moz_seqs) + [0.0] * len(viv_seqs), dtype=np.float64)
    sc_mv = StandardScaler().fit(X_mv)
    lc_mv = layer_cake_fit_binary(
        sc_mv.transform(X_mv), y_mv, max_layers=6, per_layer_k=4, joint_solve=True,
        prune_tol=0.02, max_corr=0.80, l2_reg=0.08, n_null=32, alpha=0.05, seed=1982,
    )
    mv_rules = [(mv_fnames[i], round(float(w), 3))
                for i, w in sorted(zip(lc_mv["active_ids"], lc_mv["weights"]), key=lambda kv: -abs(kv[1]))]
    print(f"  [Layer-Cake Mozart vs Vivaldi PWMs] L={lc_mv['n_layers']} k={len(lc_mv['active_ids'])} | top rules: {mv_rules[:4]}", flush=True)

    # 2. Compute smooth per-block PWM Layer-Cake log-odds weights (WITHOUT extreme caricature overdoing!)
    #    Mozart bars get gently upweighted toward Mozart PWMs; Vivaldi bars toward Vivaldi PWMs!
    def _block_pwm_logit(blk):
        ps = np.array([60 + x[2] for x in blk["lead_rel"]], dtype=np.int32)
        if len(ps) < 5 or not lc_mv["active_ids"]:
            return 0.0
        seq = ivs_to_alph(np.diff(ps))
        xz = sc_mv.transform(scan_seq_with_pwms(seq, mv_bank)[None])[0]
        return float(xz[lc_mv["active_ids"]] @ lc_mv["weights"] + lc_mv["bias"])

    w_moz = np.array([math.exp(np.clip(0.35 * _block_pwm_logit(b), -1.2, 1.2)) for b in moz_blocks], dtype=np.float64)
    w_moz /= w_moz.sum()
    w_viv = np.array([math.exp(np.clip(-0.35 * _block_pwm_logit(b), -1.2, 1.2)) for b in viv_blocks], dtype=np.float64)
    w_viv /= w_viv.sum()
    w_dd  = np.ones(len(dd_blocks), dtype=np.float64) / max(1, len(dd_blocks))

    block_pools = {"Mozart": moz_blocks, "Vivaldi": viv_blocks, "DigDug": dd_blocks}
    block_weights = {"Mozart": w_moz, "Vivaldi": w_viv, "DigDug": w_dd}

    # Exact beloved 2:4:4 ratio (32 bars = 6 Mozart [19%] + 13 Vivaldi [41%] + 13 DigDug [41%] -> ~2:4:4!)
    # Clean C-major -> Am -> F -> G -> C harmonic arc with genuine thematic return in bars 10-13 & 26-29!
    prog_roots = [0, 0, 7, 0,  9, 5, 7, 0,  0, 5, 7, 0,  9, 2, 7, 0] * 2
    srcs_32 = [
        # A-Section (Dig Dug hook -> Vivaldi baroque drive -> Mozart cantabile -> Dig Dug bounce!)
        "DigDug", "DigDug", "Vivaldi", "Vivaldi",
        "Mozart", "Vivaldi", "DigDug", "DigDug",
        # B-Section (Vivaldi sequence -> Mozart turnaround -> Dig Dug arcade sprint -> Vivaldi climax!)
        "Vivaldi", "Vivaldi", "DigDug", "DigDug",
        "Vivaldi", "Mozart", "DigDug", "Vivaldi",
        # A'-Section (PWM-developed Mozart + Vivaldi counterpoint answered by Dig Dug!)
        "DigDug", "DigDug", "Mozart", "Mozart",
        "Vivaldi", "Vivaldi", "DigDug", "Vivaldi",
        # Coda Finale (All 3 dancing into triumphant C-major cadence!)
        "Vivaldi", "Mozart", "DigDug", "DigDug",
        "Vivaldi", "Mozart", "DigDug", "DigDug",
    ]
    bar_schedule = [(s, prog_roots[i], s == "DigDug") for i, s in enumerate(srcs_32)]

    # Generate 48 fresh candidates & score each candidate's Mozart passages vs Vivaldi passages under
    # our peeled Layer-Cake PWM Crystal model (picking the candidate with highest clean separation!)
    best_ev, best_score, all_scores = None, -1e9, []
    for ci in range(48):
        ev, _, _ = stitch_joint_mixtype(block_pools, bar_schedule, block_weights=block_weights, seed=19820 + ci * 17, repeat_theme=True)
        # Extract Mozart-bar lead pitches & Vivaldi-bar lead pitches separately
        moz_p, viv_p = [], []
        for qb, dur, p, vel, st in sorted(ev):
            if st != 1:
                continue
            bi = min(31, max(0, int(qb // 4.0)))
            if srcs_32[bi] == "Mozart":
                moz_p.append(p)
            elif srcs_32[bi] == "Vivaldi":
                viv_p.append(p)
        sc_tot = 0.0
        if len(moz_p) >= 8 and len(viv_p) >= 8 and lc_mv["active_ids"]:
            xz_m = sc_mv.transform(scan_seq_with_pwms(ivs_to_alph(np.diff(moz_p)), mv_bank)[None])[0]
            xz_v = sc_mv.transform(scan_seq_with_pwms(ivs_to_alph(np.diff(viv_p)), mv_bank)[None])[0]
            lm = float(xz_m[lc_mv["active_ids"]] @ lc_mv["weights"] + lc_mv["bias"])
            lv = float(xz_v[lc_mv["active_ids"]] @ lc_mv["weights"] + lc_mv["bias"])
            # Maximize Mozart-ness on Mozart bars AND Vivaldi-ness (-logit) on Vivaldi bars!
            sc_tot = lm - lv
        all_scores.append(sc_tot)
        if sc_tot > best_score:
            best_score = sc_tot
            best_ev = ev

    print(f"  [Mixtype 2Moz:4Viv:4DigDug] Selected winner of 48 candidates: MeanSep={np.mean(all_scores):+.2f} -> Winner={best_score:+.2f} (gain {best_score - np.mean(all_scores):+.2f})", flush=True)

    # Render Track 1: Authentic 1982 Commodore 64 MOS 6581 SID Chip!
    wav1 = os.path.join(WAV_DIR, "01_digdug_2moz_4viv_4digdug_PWM_LayerCake_C64_SID.wav")
    mp31 = os.path.join(MP3_DIR, "01_digdug_2moz_4viv_4digdug_PWM_LayerCake_C64_SID.mp3")
    mix1 = render_c64_sid_6581_wav(best_ev, wav1, bpm=134.0, add_sid_drums=True)
    wav_file_to_mp3(wav1, mp31)
    dur1 = round(len(mix1) / float(SR_SID), 2)
    print(f"  Rendered Track 1 (C64 6581 SID): {dur1:.1f}s -> {os.path.basename(wav1)}", flush=True)

    # Render Track 2: Concert Harpsichord + Studio Grand Piano!
    wav2 = os.path.join(WAV_DIR, "02_digdug_2moz_4viv_4digdug_PWM_LayerCake_Harpsichord_Piano.wav")
    mp32 = os.path.join(MP3_DIR, "02_digdug_2moz_4viv_4digdug_PWM_LayerCake_Harpsichord_Piano.mp3")
    harpsi = StudioSoundFontPlayer("harpsichord")
    piano  = StudioSoundFontPlayer("acoustic_grand_piano")
    # Convert 5-tuple SID events (drop st==3 rapid SID arps for clean harpsichord/piano voice-leading)
    concert_ev = [(qb, dur, p, vel, st) for (qb, dur, p, vel, st) in best_ev if st in (1, 2)]
    mix2 = render_concert_wav(concert_ev, wav2, player_rh=harpsi, player_lh=piano, bpm=132.0, n_cycles=1, reverb_wet=0.28, seed=1982)
    wav_file_to_mp3(wav2, mp32)
    dur2 = round(len(mix2) / float(SR_SID), 2)
    print(f"  Rendered Track 2 (Harpsichord & Piano): {dur2:.1f}s -> {os.path.basename(wav2)}", flush=True)

    moz_gen_pwms = [m for m in pw_moz if not is_homotypic_zero_pwm(m)][:5]
    return dict(
        moz_vs_viv_layer_cake_rules=mv_rules,
        mixtype_mean_sep=round(float(np.mean(all_scores)), 3),
        mixtype_winner_sep=round(float(best_score), 3),
        mixtype_gain=round(float(best_score - np.mean(all_scores)), 3),
        track1_dur_s=dur1,
        track2_dur_s=dur2,
    ), dd_blocks, moz_gen_pwms


# ==============================================================================
# PART 2: DIG DUG x MOZART x GUITAR HEROES (MOORE, EVH ERUPTION PWM & 16-NPS YNGWIE!)
# ==============================================================================
def build_digdug_guitar_heroes_pwm(dd_blocks: List[dict], moz_gen_pwms: List[dict]):
    print("\n================ [2/2] DIG DUG x MOZART x GUITAR HEROES (MOORE, EVH ERUPTION PWM, YNGWIE 16 NPS) ================", flush=True)

    # 1. Load 206-song guitarist corpus & discover Shard-Extended PWMs for Moore, EVH, and Yngwie/Shred!
    all_seqs, all_art = [], []
    for a in sorted(os.listdir(BITMIDI_DIR)):
        p = os.path.join(BITMIDI_DIR, a)
        if os.path.isdir(p):
            seqs_a = []
            for mp in sorted(glob.glob(os.path.join(p, "*.mid"))):
                r = extract_lead_guitar_from_midi(mp)
                if r is not None:
                    pitches = np.array([n[2] for n in r["notes"]], dtype=np.int32)
                    seqs_a.append(ivs_to_alph(np.diff(pitches)))
            if len(seqs_a) >= 4:
                for s in seqs_a:
                    all_seqs.append(s)
                    all_art.append(a)
    for r in load_wjazzd_metheny():
        pitches = np.array([n[2] for n in r["notes"]], dtype=np.int32)
        all_seqs.append(ivs_to_alph(np.diff(pitches)))
        all_art.append("Pat_Metheny")

    song_c4 = [kmer_nd.count_patches([s], (4,)) if len(s) >= 4 else Counter() for s in all_seqs]
    tot_c4 = Counter()
    for c in song_c4:
        tot_c4.update(c)
    bg_u, bg_t = markov1_model(all_seqs)
    bg_rt = markov1_model([s[::-1] for s in all_seqs])[1]
    full_bg = (bg_u, bg_t, bg_rt)

    hero_sets = {
        "moore":  {"Gary_Moore", "BB_King", "Eric_Clapton", "David_Gilmour", "Jimi_Hendrix"},
        "evh":    {"Eddie_Van_Halen"},
        "yngwie": {"Alexi_Laiho_COB", "Helloween_Shred", "Emppu_Nightwish", "Kirk_Hammett",
                   "Randy_Rhoads_Ozzy", "Eddie_Van_Halen", "Ritchie_Blackmore"},
    }
    hero_models = {}
    for role, aset in hero_sets.items():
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
        gen_pwms = [m for m in pw_p if not is_homotypic_zero_pwm(m)][:6] or pw_p[:4]
        score_bank = pw_p[:8] + pw_n[:8]
        X_pw = np.stack([scan_seq_with_pwms(s, score_bank) for s in all_seqs])
        sc = StandardScaler().fit(X_pw)
        fit = layer_cake_fit_binary(sc.transform(X_pw), y, max_layers=6, per_layer_k=4, joint_solve=True,
                                    prune_tol=0.02, max_corr=0.80, l2_reg=0.08, n_null=32, alpha=0.05, seed=808 + len(role))
        hero_models[role] = dict(fit=fit, sc=sc, score_bank=score_bank, gen_pwms=gen_pwms)
        print(f"  [Hero PWM {role:6s}] L={fit['n_layers']} k={len(fit['active_ids']):2d} | top gen PWM: {''.join(gen_pwms[0]['consensus'])} (W={gen_pwms[0]['width']}, Z={gen_pwms[0]['z_seed']})", flush=True)

    # 2. Arrange 40-bar @ 132 BPM epic "Dig Dug x Mozart x Guitar Heroes" in D Minor!
    bpm = 132.0
    D_BLUES    = (0, 3, 5, 6, 7, 10)
    D_HARM_MIN = (0, 2, 3, 5, 7, 8, 11)
    D_NAT_MIN  = (0, 2, 3, 5, 7, 8, 10)
    # 40-bar D-minor dramatic progression as (root_midi, [triad_pitches]) matching CHORDS_SHRED:
    Dm = (50, [50, 53, 57]); Gm = (55, [55, 58, 62]); Bb = (46, [46, 50, 53])
    C  = (48, [48, 52, 55]); A7 = (45, [45, 49, 52]); F  = (53, [53, 57, 60]); Edim = (52, [52, 55, 58])
    chords = (
        [Dm, C, Bb, A7] +
        [Dm, Bb, C, A7] * 2 +
        [Dm, Gm, Bb, A7] * 2 +
        [Dm, C, Bb, A7] * 2 +
        [Dm, Gm, C, F, Bb, Edim, A7, Dm] +
        [Dm, Bb, C, Dm]
    )
    styles = (
        ["blues_quiet"] * 4 +          # muted drums in intro (handled cleanly below)
        ["shred_fast"] * 8 +           # driving neoclassical metal riff!
        ["blues_quiet"] * 8 +          # soulful half-time Gary Moore blues space!
        ["shred_fast"] * 8 +           # EVH arena tapping drive!
        ["shred_fast"] * 8 +           # Yngwie 16-nps double-kick!
        ["finale_world"] * 4           # stadium all-star finale!
    )

    # --- A. Authentic 1982 C64 6581 SID Track (Intro Bars 0-3, Riff Sparkle Bars 4-7, Finale Bars 36-39!) ---
    sid_events = []
    def _add_digdug_sid_bar(bar_idx, transposed_root=62):
        b0 = bar_idx * 4.0
        blk = dd_blocks[bar_idx % len(dd_blocks)]
        for t, d, rel_p, v in blk["lead_rel"]:
            p = snap_to_scale(transposed_root + rel_p, 2, D_NAT_MIN, 62, 86)
            sid_events.append((b0 + t, d, p, 112, 1))
        for t, d, rel_p, v in blk["bass_rel"]:
            p = snap_to_scale(transposed_root - 12 + rel_p, 2, D_NAT_MIN, 38, 62)
            sid_events.append((b0 + t, d, p, 100, 2))
        # Authentic 50 Hz PAL SID Chord Arpeggiator!
        for p_a in chords[bar_idx][1]:
            sid_events.append((b0, 3.8, int(p_a), 86, 3))

    for bi in (0, 1, 2, 3, 4, 5, 6, 7, 36, 37, 38, 39):
        _add_digdug_sid_bar(bi, transposed_root=62)

    tmp_sid_wav = os.path.join(WAV_DIR, "_tmp_digdug_sid_22k.wav")
    sid_22k = render_c64_sid_6581_wav(sid_events, tmp_sid_wav, bpm=bpm, add_sid_drums=True)
    if os.path.exists(tmp_sid_wav):
        os.remove(tmp_sid_wav)
    # Upsample C64 SID cleanly from 22050 -> 44100 Hz!
    sid_44k = resample_poly(sid_22k.astype(np.float64), 2, 1).astype(np.float32)

    # --- B. Dig Dug x Mozart Neoclassical Riff Guitar (Bars 4-11: Dig Dug bounce + Mozart PWM answer!) ---
    rng = np.random.default_rng(19827)
    ev_riff_l, ev_riff_r = [], []
    # Bars 4-7: Crunchy twin-guitar Dig Dug arcade melody in D harmonic minor!
    for bi in range(4, 8):
        b0 = bi * 4.0
        blk = dd_blocks[(bi - 4) % len(dd_blocks)]
        for t, d, rel_p, v in blk["lead_rel"]:
            p = snap_to_scale(62 + rel_p, 2, D_HARM_MIN, 57, 79)
            ev_riff_l.append((b0 + t, min(0.45, d), p, 110, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
            ev_riff_r.append((b0 + t, min(0.45, d), snap_to_scale(p + 3, 2, D_HARM_MIN, 60, 82), 104, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
    # Bars 8-11: Mozart Shard-PWM neoclassical counter-theme answering Dig Dug!
    cur_p = 74
    for bi in range(8, 12):
        b0 = bi * 4.0
        pwm = moz_gen_pwms[(bi - 8) % len(moz_gen_pwms)]
        ivs = sample_intervals_from_pwm(pwm, rng, temperature=0.75)
        t = 0.0
        for ki, iv in enumerate(ivs):
            if t >= 3.2:
                break
            cur_p = snap_to_scale(cur_p + iv, 2, D_HARM_MIN, 62, 84)
            ev_riff_l.append((b0 + t, 0.44, cur_p, 108, 0.0, 0.0, "auto" if ki % 2 == 0 else "legato", 0.0, False, "up", "none", False))
            ev_riff_r.append((b0 + t, 0.44, snap_to_scale(cur_p + 3, 2, D_HARM_MIN, 65, 86), 102, 0.0, 0.0, "auto", 0.0, False, "up", "none", False))
            t += 0.48
        # Cadential Mozart/Metal hold
        tgt = 69 if bi < 11 else 74
        ev_riff_l.append((b0 + t, max(0.6, 3.85 - t), tgt, 114, 0.0, 22.0, "hard", 0.0, False, "up", "octave_2f" if bi == 11 else "none", False))

    # --- C. Gary Moore Expressive Blues Solo (Bars 12-19: Moore Shard-PWMs + In-Tune Bends & 2f/3f Feedback!) ---
    ev_moore = []
    cur_p = 74
    for ph in range(4):
        b0 = 12 * 4.0 + ph * 8.0
        t = 0.35
        ph_end = 7.45
        pwm = hero_models["moore"]["gen_pwms"][ph % len(hero_models["moore"]["gen_pwms"])]
        ivs = sample_intervals_from_pwm(pwm, rng, temperature=0.80)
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
        # Strictly diatonic crying blues bend + +/-25c vibrato + 2f/3f harmonic feedback!
        src_p = [79, 79, 77, 72][ph]
        b_amt, b_mode = DIATONIC_BENDS_DM[src_p]
        if ph == 1:
            b_mode = "release"  # Iconic crying G5 -> A5 -> G5 bend-release!
        hold_d = min(2.35, max(1.3, ph_end - t))
        ev_moore.append((b0 + t, hold_d, src_p, 118, b_amt, 25.0, "hard", 0.0, ph in (0, 3), b_mode,
                         "fifth_3f" if ph in (1, 3) else "octave_2f", False))
        cur_p = src_p + (int(round(b_amt)) if b_mode == "up" else 0)
        t += hold_d + 0.45
        if t < ph_end - 0.6:
            p_end = snap_to_scale(cur_p - 2, 2, D_BLUES, 62, 84)
            ev_moore.append((b0 + t, min(0.95, ph_end - t), p_end, 102, 0.0, 22.0, "legato", 0.0, False, "up", "none", False))
            cur_p = p_end
    moore_out_p = cur_p

    # --- D. Eddie Van Halen Tapping Solo (Bars 20-27: EVH's Discovered Eruption `W=8, Z=35.4` Shard-PWM!) ---
    ev_evh = []
    evh_pwms = hero_models["evh"]["gen_pwms"]  # #0 is LITERALLY `+3,+3,<-4,+3,+3,<-4,+3,+3` (Eruption!)
    cur_p = snap_to_scale(moore_out_p, 2, D_NAT_MIN, 67, 86)
    step_evh = 0.165  # ~13.3 nps sizzling 16th-triplet tapping cascade @ 132 BPM!
    for wave in range(4):
        b0 = 20 * 4.0 + wave * 8.0
        t = 0.0
        w_end = 6.35
        # Sample directly from EVH's Eruption tapping PWM #0 (waves 0, 2, 3) and #1 (wave 1)!
        run_ivs = []
        for _ in range(6):
            pwm = evh_pwms[0 if wave in (0, 2, 3) else min(1, len(evh_pwms) - 1)]
            run_ivs.extend(sample_intervals_from_pwm(pwm, rng, temperature=0.72))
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
        # Screaming EVH harmonic tap hold + 3f feedback!
        src_p = 84 if wave in (1, 3) else 79
        ev_evh.append((b0 + t, 1.55, src_p, 118, 2.0, 25.0, "hard", 0.0, False, "up",
                       "fifth_3f" if wave in (1, 3) else "octave_2f", False))
        cur_p = src_p + 2
    evh_out_p = cur_p

    # --- E. Yngwie / Laiho 16-nps Neoclassical Shred Solo (Bars 28-35, Steered by Layer-Cake PWM!) ---
    best_y, best_y_lg, all_y_lg = None, -1e9, []
    step_y = 0.140  # 15.7 nps @ 132 BPM!
    y_m = hero_models["yngwie"]
    for ci in range(32):
        rng_y = np.random.default_rng(19829 + ci * 41)
        cand = []
        cp = snap_to_scale(evh_out_p, 2, D_HARM_MIN, 62, 88)
        for wave in range(4):
            b0 = 28 * 4.0 + wave * 8.0
            t = 0.0
            w_end = 6.25
            run_ivs = []
            for _ in range(7):
                pwm = y_m["gen_pwms"][int(rng_y.integers(0, len(y_m["gen_pwms"])))]
                run_ivs.extend(sample_intervals_from_pwm(pwm, rng_y, temperature=0.80))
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
        p_arr = np.array([int(e[2] + (round(e[4]) if e[9] == "up" else 0)) for e in cand], dtype=np.int32)
        xz = y_m["sc"].transform(scan_seq_with_pwms(ivs_to_alph(np.diff(p_arr)), y_m["score_bank"])[None])[0]
        lg = float(xz[y_m["fit"]["active_ids"]] @ y_m["fit"]["weights"] + y_m["fit"]["bias"]) if y_m["fit"]["active_ids"] else 0.0
        all_y_lg.append(lg)
        if lg > best_y_lg:
            best_y_lg = lg
            best_y = cand
    print(f"  [Yngwie Layer-Cake PWM Shred] Mean={np.mean(all_y_lg):+.2f} -> Winner={best_y_lg:+.2f} (gain {best_y_lg - np.mean(all_y_lg):+.2f})", flush=True)

    # --- F. Grand Finale (Bars 36-39): 3-Guitar Harmonized Anthem riding WITH 1982 C64 SID Dig Dug! ---
    fin_lead = []
    # 4 heroic 1-bar phrases resolving onto a soaring D6 bent sustain + 3f feedback!
    fin_notes = [
        (0.0, 0.5, 74), (0.5, 0.5, 76), (1.0, 0.5, 77), (1.5, 0.5, 79), (2.0, 1.9, 81),
        (4.0, 0.5, 81), (4.5, 0.5, 79), (5.0, 0.5, 77), (5.5, 0.5, 76), (6.0, 1.9, 77),
        (8.0, 0.5, 79), (8.5, 0.5, 81), (9.0, 0.5, 82), (9.5, 0.5, 81), (10.0, 1.9, 79),
    ]
    for qb, d, p in fin_notes:
        fin_lead.append((qb, d, p, 112, 0.0, 22.0 if d >= 1.5 else 0.0, "hard", 0.0, False, "up",
                         "octave_2f" if d >= 1.5 else "none", False))
    # Final triumphant stadium climax bend C6(84)->D6(86) with 3f harmonic feedback!
    fin_lead.append((12.0, 3.8, 84, 122, 2.0, 26.0, "hard", 0.0, False, "up", "fifth_3f", False))

    ev_moore_all  = ev_riff_l + ev_moore + harmonize_12tuple(fin_lead, -2, bar_offset=36)
    ev_evh_all    = ev_riff_r + ev_evh   + harmonize_12tuple(fin_lead,  0, bar_offset=36)
    ev_yngwie_all = best_y               + harmonize_12tuple(fin_lead, +2, bar_offset=36)

    # --- MIX & MASTER AT 44.1 kHz STUDIO STEREO! ---
    gtr   = InTuneExpressiveBluesEngine()
    drums = WorldPercussionDrums()
    bass  = RealGrowlyBass()
    organ = MultiSampleKeyboards("rock_organ")

    nb = len(chords)
    ns = int((nb * 4.0 + 6.0) * (60.0 / bpm) * SR)

    s_moore  = process_world_rig(gtr.render_intune_voice(ev_moore_all,  ns, bpm, "moore",  seed=901), "santana_boogie")
    s_evh    = process_world_rig(gtr.render_intune_voice(ev_evh_all,    ns, bpm, "yngwie", seed=902), "yngwie_fast_shred")
    s_yngwie = process_world_rig(gtr.render_intune_voice(ev_yngwie_all, ns, bpm, "yngwie", seed=903), "yngwie_fast_shred")

    g_mix = np.zeros((ns, 2), dtype=np.float32)
    place_stereo(g_mix, s_moore.mean(axis=1),  0, gain=0.95, pan=-0.65)
    place_stereo(g_mix, s_evh.mean(axis=1),    0, gain=0.94, pan=+0.05)
    place_stereo(g_mix, s_yngwie.mean(axis=1), 0, gain=0.94, pan=+0.68)
    g_mix += 0.16 * s_moore + 0.16 * s_evh + 0.16 * s_yngwie

    # Place authentic 1982 C64 SID Dig Dug stereo layer (full volume in Intro bars 0-3, sparkling in Riff & Finale!)
    sid_st = np.zeros((ns, 2), dtype=np.float32)
    n_sid = min(ns, len(sid_44k))
    sid_st[:n_sid, 0] = sid_44k[:n_sid]
    sid_st[:n_sid, 1] = sid_44k[:n_sid]
    # Smoothly duck SID slightly under guitars during bars 4-7 & 36-39 while keeping it crisp & front in intro 0-3!
    b_samp = int(4.0 * (60.0 / bpm) * SR)
    env_sid = np.ones(ns, dtype=np.float32) * 0.55
    env_sid[:4 * b_samp] = 0.92
    env_sid[4 * b_samp:8 * b_samp] = 0.36
    env_sid[8 * b_samp:36 * b_samp] = 0.0
    env_sid[36 * b_samp:] = 0.38
    sid_st *= env_sid[:, None]

    # Drums, bass & rock organ enter explosively on Bar 4 (leaving Bars 0-3 pure 1982 C64 SID Intro!)
    dr = drums.render_world_drums(styles, bpm, ns, seed=910)
    bs = render_world_bass(bass, chords, styles, bpm, ns); st_bs = np.stack([bs, bs], axis=1)
    org = render_organ_pad_simple(chords, bpm, ns, organ)
    # Mute band during pure C64 SID intro bars 0-3 (fade in cleanly at bar 4!)
    dr[:4 * b_samp] = 0.0
    st_bs[:4 * b_samp] = 0.0
    org[:4 * b_samp] = 0.0

    wav3 = os.path.join(WAV_DIR, "03_digdug_guitar_heroes_moore_evh_yngwie_mozart_PWM_LayerCake_16nps.wav")
    mp33 = os.path.join(MP3_DIR, "03_digdug_guitar_heroes_moore_evh_yngwie_mozart_PWM_LayerCake_16nps.mp3")
    mastered = master_save(0.84 * g_mix + 0.52 * sid_st + 0.54 * dr + 0.44 * st_bs + 0.18 * org, wav3)
    with pb.io.AudioFile(mp33, "w", SR, 2) as mf:
        mf.write(mastered.T.astype(np.float32))

    aud3 = audit_wav(mastered)
    aud3["dur_s"] = round(len(mastered) / float(SR), 2)
    spb = 60.0 / bpm
    ts_y = sorted([e[0] * spb for e in best_y])
    aud3["yngwie_peak_1s_nps"] = int(max((sum(1 for x in ts_y[i:] if x <= t0 + 1.0) for i, t0 in enumerate(ts_y)), default=0))
    ts_e = sorted([e[0] * spb for e in ev_evh])
    aud3["evh_peak_1s_nps"] = int(max((sum(1 for x in ts_e[i:] if x <= t0 + 1.0) for i, t0 in enumerate(ts_e)), default=0))
    print(f"  Rendered Track 3 (Dig Dug x Guitar Heroes): {aud3['dur_s']:.1f}s | EVH={aud3['evh_peak_1s_nps']} nps, Yngwie={aud3['yngwie_peak_1s_nps']} nps!", flush=True)

    return dict(
        audit=aud3,
        evh_top_pwm="".join(evh_pwms[0]["consensus"]) + f" (W={evh_pwms[0]['width']}, Z={evh_pwms[0]['z_seed']})",
        yngwie_layer_cake_gain=round(float(best_y_lg - np.mean(all_y_lg)), 3),
        handoffs=dict(moore_to_evh=int(moore_out_p), evh_to_yngwie=int(evh_out_p)),
    )


def main():
    t0 = time.time()
    cls_meta, dd_blocks, moz_gen_pwms = build_classical_digdug_pwm_mixtype()
    hero_meta = build_digdug_guitar_heroes_pwm(dd_blocks, moz_gen_pwms)

    # Interactive Jukebox HTML
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Dig Dug Revived v2 — Classical Mixtype &amp; Guitar Heroes (Autoseed PWM + Layer-Cake)</title>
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
    <h1>Dig Dug Revived v2 — Classical Mixtypes &amp; Guitar Heroes</h1>
    <p class="sub">
      The classic <strong>2 Mozart : 4 Vivaldi : 4 Dig Dug</strong> mixtype (on authentic 1982 C64 MOS 6581 SID &amp; Concert Harpsichord/Piano) + <strong>Dig Dug &times; Mozart &times; Guitar Heroes</strong> (Moore, EVH <em>Eruption</em> Shard-PWM &amp; Yngwie 16 nps) — rebuilt with <strong>Autoseed Multinomial-1 Shard-Extended Musical PWMs</strong>, <code>autoseed_graph.layer_cake</code> CMI, and our fixed <strong>In-Tune Bends &amp; 2f/3f Feedback</strong> engine!
    </p>
    <div class="tracks">
      <div class="tcard">
        <div class="thead"><span class="ttitle">Track 1: 2 Mozart : 4 Vivaldi : 4 Dig Dug — 1982 C64 MOS 6581 SID Chip (PWM + Layer-Cake)</span><span class="tbadge">134 BPM · {cls_meta['track1_dur_s']:.0f}s · Sep Gain {cls_meta['mixtype_gain']:+.2f}</span></div>
        <p class="tdesc">Intact 1-bar joint (lead+rhythm+bass) blocks from real Mozart, real Vivaldi, and real 1982 <code>digdug.mid</code>, weighted &amp; selected out of 48 candidates by our peeled Mozart-vs-Vivaldi Shard-Extended PWM Layer-Cake model, played on a 3-voice C64 6581 SID (PWM lead, 50 Hz PAL chord arpeggiator, resonant 6581 LPF bass &amp; SID noise drums)!</p>
        <audio controls preload="none">
          <source src="wavs/01_digdug_2moz_4viv_4digdug_PWM_LayerCake_C64_SID.wav" type="audio/wav" />
          <source src="CDN_BASE/mp3s/01_digdug_2moz_4viv_4digdug_PWM_LayerCake_C64_SID.mp3" type="audio/mpeg" />
        </audio>
      </div>
      <div class="tcard">
        <div class="thead"><span class="ttitle">Track 2: 2 Mozart : 4 Vivaldi : 4 Dig Dug — Concert Harpsichord &amp; Studio Grand Piano</span><span class="tbadge">132 BPM · {cls_meta['track2_dur_s']:.0f}s · FluidR3_GM Concert</span></div>
        <p class="tdesc">The exact same newly composed PWM + Layer-Cake <code>2 Mozart : 4 Vivaldi : 4 Dig Dug</code> score rendered on real studio Harpsichord + Grand Piano samples so you hear the classical/arcade counterpoint in concert acoustics!</p>
        <audio controls preload="none">
          <source src="wavs/02_digdug_2moz_4viv_4digdug_PWM_LayerCake_Harpsichord_Piano.wav" type="audio/wav" />
          <source src="CDN_BASE/mp3s/02_digdug_2moz_4viv_4digdug_PWM_LayerCake_Harpsichord_Piano.mp3" type="audio/mpeg" />
        </audio>
      </div>
      <div class="tcard">
        <div class="thead"><span class="ttitle">Track 3: Dig Dug &times; Mozart &times; Guitar Heroes (Moore Blues, EVH Eruption PWM &amp; Yngwie Shred)</span><span class="tbadge">132 BPM · {hero_meta['audit']['dur_s']:.0f}s · EVH {hero_meta['audit']['evh_peak_1s_nps']} nps / Yngwie {hero_meta['audit']['yngwie_peak_1s_nps']} nps</span></div>
        <p class="tdesc"><strong>C64 SID Dig Dug Intro (0:00) &rarr; Dig Dug &times; Mozart Twin-Guitar Riff (0:07) &rarr; Gary Moore In-Tune Blues &amp; 2f/3f Feedback (0:22) &rarr; Eddie Van Halen <em>Eruption</em> Shard-PWM Tapping (0:36, <code>{hero_meta['evh_top_pwm']}</code>) &rarr; Layer-Cake Yngwie Shred (0:51, gain {hero_meta['yngwie_layer_cake_gain']:+.2f}) &rarr; 3-Guitar + C64 SID All-Star Finale (1:05)!</strong></p>
        <audio controls preload="none">
          <source src="wavs/03_digdug_guitar_heroes_moore_evh_yngwie_mozart_PWM_LayerCake_16nps.wav" type="audio/wav" />
          <source src="CDN_BASE/mp3s/03_digdug_guitar_heroes_moore_evh_yngwie_mozart_PWM_LayerCake_16nps.mp3" type="audio/mpeg" />
        </audio>
      </div>
    </div>
  </div>
</body>
</html>"""
    with open(os.path.join(OUT_DIR, "digdug_v2_jukebox.html"), "w") as f:
        f.write(html)

    summary = dict(runtime_sec=round(time.time() - t0, 1), classical_mixtype=cls_meta, guitar_heroes=hero_meta)
    with open(os.path.join(OUT_DIR, "digdug_v2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE Dig Dug Revived v2 in {summary['runtime_sec']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
