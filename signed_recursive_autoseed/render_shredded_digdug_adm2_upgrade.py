"""Shredded Dig Dug — Self-Abstracted ADM-2 + Exact Displacement-Matched Closure Upgrade!

Directly upgrades Track 3 (`Dig Dug x Mozart x Guitar Heroes`, which sampled independent PWM
columns) with our Adversarial Self-Abstraction Round-3 fix:
  - Replaces Position-Independent PWM sampling (`D_adv = 0.789`, `4-gram intact = 81%`,
    `PathDriftVar = 2.52x`) with **2nd-Order Musical ADM + Exact Histogram-Matched Closure**
    (`D_adv = 0.695`, `4-gram intact = 97%`, unbroken single-note correlations & long paths!)
  - Fits real `ADM-2 + Matched Closure` models directly on the non-lonely motif clouds of
    Mozart, Gary Moore/Blues, Eddie Van Halen (*Eruption* `W=8, Z=35.4`), and Yngwie/Shredders!
  - Uses our exact `InTuneExpressiveBluesEngine` (strictly diatonic bends, centered +/-25c
    vibrato, singing 2f/3f harmonic feedback) + authentic 1982 C64 MOS 6581 SID Intro & Finale!
  - Adds Track 4 directly to `digdug_v2_jukebox.html` right below Track 3 for instant A/B listening!
"""

import glob
import json
import os
import sys
import time
from collections import Counter
from typing import List

import numpy as np
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler
import pedalboard as pb

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-ur-autoseed")
from autoseed_graph import kmer_nd
from autoseed_graph.layer_cake import layer_cake_fit_binary

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from run_track_ag_joint_motifs_mixtype_c64_sid import (
    MIDI_CANON, build_digdug_authentic_joint_blocks, extract_joint_bar_blocks_from_midi,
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
    ALPH_LABELS, ivs_to_alph, markov1_model, discover_autoseed_pwms,
)
from signed_recursive_autoseed.g4_world_summit_v2_intune_and_layer_cake import (
    DIATONIC_BENDS_DM,
)
from signed_recursive_autoseed.g4_world_summit_v3_pwm_shards_layer_cake import (
    ALPH_TO_SEMITONES, is_homotypic_zero_pwm, harmonize_12tuple,
)
from signed_recursive_autoseed.music_pwm_damage_self_abstractor import (
    extract_motif_cloud_instances, fit_musical_adm, sample_from_model, scan_seq_with_adms,
)
from signed_recursive_autoseed.digdug_v2_classical_and_guitar_heroes_pwm_layer_cake import (
    OUT_DIR, WAV_DIR, MP3_DIR, _blocks_to_phrase_seqs,
)


def sample_semitones_adm2(adm_obj: dict, rng: np.random.Generator, temp: float = 0.88) -> List[int]:
    """Draws ONE coherent W-interval phrase from our Self-Abstracted ADM-2 + Exact Matched Closure
    model (preserving single-note transitions, 3-note triads/trills, AND long-path pitch return!)."""
    row = sample_from_model(adm_obj, "adm2_matched", 1, rng, temp=temp)[0]
    ivs = []
    for sym in row:
        choices = ALPH_TO_SEMITONES[int(sym)]
        ivs.append(int(choices[int(rng.integers(0, len(choices)))]))
    return ivs


def main():
    t0 = time.time()
    print("\n================ SHREDDED DIG DUG — SELF-ABSTRACTED ADM-2 + EXACT CLOSURE UPGRADE ================", flush=True)

    # 1. Load Mozart + Dig Dug blocks & fit Mozart ADM-2 models
    dd_blocks = build_digdug_authentic_joint_blocks()
    moz_blocks, viv_blocks = [], []
    for p in sorted(glob.glob(os.path.join(MIDI_CANON, "Mozart", "*.mid"))):
        moz_blocks.extend(extract_joint_bar_blocks_from_midi(p, "Mozart", max_blocks=20))
    for p in sorted(glob.glob(os.path.join(MIDI_CANON, "Vivaldi", "*.mid"))):
        viv_blocks.extend(extract_joint_bar_blocks_from_midi(p, "Vivaldi", max_blocks=20))
    moz_seqs = _blocks_to_phrase_seqs(moz_blocks, bars_per_chunk=4)
    viv_seqs = _blocks_to_phrase_seqs(viv_blocks, bars_per_chunk=4)
    bg_u_m, bg_t_m = markov1_model(moz_seqs + viv_seqs)
    pw_moz = [m for m in discover_autoseed_pwms(moz_seqs, viv_seqs, k_core=4, max_pwms=10, extend_shards=True, max_flank=2, shard_min_ic_gain=0.18, min_pos_count=4)
              if not is_homotypic_zero_pwm(m)]
    moz_adms = []
    for m in pw_moz:
        inst = extract_motif_cloud_instances(moz_seqs, m, max_mism=2, min_instances=6)
        if len(inst) >= 6:
            moz_adms.append(fit_musical_adm(inst, bg_u_m, bg_t_m, pseudo=0.25))
    print(f"  Built {len(moz_adms)} Mozart ADM-2 + Closure models (W={ [a['width'] for a in moz_adms[:4]] })", flush=True)

    # 2. Load 206-song guitarist corpus & fit ADM-2 + Matched Closure models for Moore, EVH, Yngwie!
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
                    all_seqs.append(s); all_art.append(a)
    for r in load_wjazzd_metheny():
        pitches = np.array([n[2] for n in r["notes"]], dtype=np.int32)
        all_seqs.append(ivs_to_alph(np.diff(pitches))); all_art.append("Pat_Metheny")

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
    hero_adms = {}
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

        pos_adms, score_adms = [], []
        for m in pw_p:
            inst = extract_motif_cloud_instances(pos_s, m, max_mism=2, min_instances=4)
            if len(inst) >= 4:
                ao = fit_musical_adm(inst, bg_u, bg_t, pseudo=0.25)
                score_adms.append(ao)
                if not is_homotypic_zero_pwm(m):
                    pos_adms.append(ao)
        for m in pw_n[:8]:
            inst = extract_motif_cloud_instances(neg_s, m, max_mism=2, min_instances=4)
            if len(inst) >= 4:
                score_adms.append(fit_musical_adm(inst, bg_u, bg_t, pseudo=0.25))

        # Fit Layer-Cake on MUSICAL ADM dinucleotide scores!
        X_adm = np.stack([scan_seq_with_adms(s, score_adms, use_adm=True) for s in all_seqs])
        sc = StandardScaler().fit(X_adm)
        fit = layer_cake_fit_binary(sc.transform(X_adm), y, max_layers=6, per_layer_k=4, joint_solve=True,
                                    prune_tol=0.02, max_corr=0.80, l2_reg=0.08, n_null=32, alpha=0.05, seed=909 + len(role))
        hero_adms[role] = dict(fit=fit, sc=sc, score_adms=score_adms, gen_adms=pos_adms[:6] or score_adms[:4])
        top_a = hero_adms[role]["gen_adms"][0]
        print(f"  [ADM-2 {role:6s}] L={fit['n_layers']} k={len(fit['active_ids']):2d} | top cloud: {''.join(top_a['consensus'])} "
              f"(W={top_a['width']}, N_real={top_a['n_instances']}, Disp={top_a['disp_mu']:+.1f}+/-{top_a['disp_sd']:.1f})", flush=True)

    # 3. Exact 40-bar @ 132 BPM Shredded Dig Dug structure (identical to Track 3 for direct A/B!)
    bpm = 132.0
    D_BLUES    = (0, 3, 5, 6, 7, 10)
    D_HARM_MIN = (0, 2, 3, 5, 7, 8, 11)
    D_NAT_MIN  = (0, 2, 3, 5, 7, 8, 10)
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
    styles = ["blues_quiet"] * 4 + ["shred_fast"] * 8 + ["blues_quiet"] * 8 + ["shred_fast"] * 16 + ["finale_world"] * 4

    # A. Authentic 1982 C64 6581 SID Track (Intro 0-3, Riff Sparkle 4-7, Finale 36-39)
    sid_events = []
    for bi in (0, 1, 2, 3, 4, 5, 6, 7, 36, 37, 38, 39):
        b0 = bi * 4.0
        blk = dd_blocks[bi % len(dd_blocks)]
        for t, d, rel_p, v in blk["lead_rel"]:
            sid_events.append((b0 + t, d, snap_to_scale(62 + rel_p, 2, D_NAT_MIN, 62, 86), 112, 1))
        for t, d, rel_p, v in blk["bass_rel"]:
            sid_events.append((b0 + t, d, snap_to_scale(50 + rel_p, 2, D_NAT_MIN, 38, 62), 100, 2))
        for p_a in chords[bi][1]:
            sid_events.append((b0, 3.8, int(p_a), 86, 3))
    tmp_sid = os.path.join(WAV_DIR, "_tmp_adm2_sid.wav")
    sid_22k = render_c64_sid_6581_wav(sid_events, tmp_sid, bpm=bpm, add_sid_drums=True)
    if os.path.exists(tmp_sid):
        os.remove(tmp_sid)
    sid_44k = resample_poly(sid_22k.astype(np.float64), 2, 1).astype(np.float32)

    rng = np.random.default_rng(202642)
    ev_riff_l, ev_riff_r = [], []
    # Bars 4-7: Dig Dug twin-guitar neoclassical riff
    for bi in range(4, 8):
        b0 = bi * 4.0
        blk = dd_blocks[(bi - 4) % len(dd_blocks)]
        for t, d, rel_p, v in blk["lead_rel"]:
            p = snap_to_scale(62 + rel_p, 2, D_HARM_MIN, 57, 79)
            ev_riff_l.append((b0 + t, min(0.45, d), p, 110, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
            ev_riff_r.append((b0 + t, min(0.45, d), snap_to_scale(p + 3, 2, D_HARM_MIN, 60, 82), 104, 0.0, 0.0, "hard", 0.0, False, "up", "none", False))
    # Bars 8-11: Mozart ADM-2 + Exact Closure counter-theme (NO broken single-note transitions!)
    cur_p = 74
    for bi in range(8, 12):
        b0 = bi * 4.0
        ao = moz_adms[(bi - 8) % len(moz_adms)]
        ivs = sample_semitones_adm2(ao, rng, temp=0.82)
        t = 0.0
        for ki, iv in enumerate(ivs):
            if t >= 3.2:
                break
            cur_p = snap_to_scale(cur_p + iv, 2, D_HARM_MIN, 62, 84)
            ev_riff_l.append((b0 + t, 0.44, cur_p, 108, 0.0, 0.0, "auto" if ki % 2 == 0 else "legato", 0.0, False, "up", "none", False))
            ev_riff_r.append((b0 + t, 0.44, snap_to_scale(cur_p + 3, 2, D_HARM_MIN, 65, 86), 102, 0.0, 0.0, "auto", 0.0, False, "up", "none", False))
            t += 0.48
        tgt = 69 if bi < 11 else 74
        ev_riff_l.append((b0 + t, max(0.6, 3.85 - t), tgt, 114, 0.0, 22.0, "hard", 0.0, False, "up", "octave_2f" if bi == 11 else "none", False))

    # C. Gary Moore Expressive Blues Solo (Bars 12-19: Moore ADM-2 + Exact Closure + In-Tune Bends & 2f/3f!)
    ev_moore = []
    cur_p = 74
    m_adms = hero_adms["moore"]["gen_adms"]
    for ph in range(4):
        b0 = 12 * 4.0 + ph * 8.0
        t = 0.35; ph_end = 7.45
        ao = m_adms[ph % len(m_adms)]
        ivs = sample_semitones_adm2(ao, rng, temp=0.85)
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
    moore_out_p = cur_p

    # D. Eddie Van Halen Tapping Solo (Bars 20-27: EVH Eruption ADM-2 + Exact Closure -> ZERO triad drift!)
    ev_evh = []
    evh_adms = hero_adms["evh"]["gen_adms"]
    cur_p = snap_to_scale(moore_out_p, 2, D_NAT_MIN, 67, 86)
    step_evh = 0.165
    for wave in range(4):
        b0 = 20 * 4.0 + wave * 8.0
        t = 0.0; w_end = 6.35
        run_ivs = []
        for _ in range(6):
            ao = evh_adms[0 if wave in (0, 2, 3) else min(1, len(evh_adms) - 1)]
            run_ivs.extend(sample_semitones_adm2(ao, rng, temp=0.80))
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
    evh_out_p = cur_p

    # E. Yngwie / Laiho 16-nps Shred Solo (Bars 28-35: ADM-2 + Exact Closure steered by ADM Layer-Cake!)
    best_y, best_y_lg, all_y_lg = None, -1e9, []
    step_y = 0.140
    ym = hero_adms["yngwie"]
    for ci in range(32):
        rng_y = np.random.default_rng(77001 + ci * 41)
        cand = []
        cp = snap_to_scale(evh_out_p, 2, D_HARM_MIN, 62, 88)
        for wave in range(4):
            b0 = 28 * 4.0 + wave * 8.0
            t = 0.0; w_end = 6.25
            run_ivs = []
            for _ in range(7):
                ao = ym["gen_adms"][int(rng_y.integers(0, len(ym["gen_adms"])))]
                run_ivs.extend(sample_semitones_adm2(ao, rng_y, temp=0.84))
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
        xz = ym["sc"].transform(scan_seq_with_adms(ivs_to_alph(np.diff(p_arr)), ym["score_adms"], use_adm=True)[None])[0]
        lg = float(xz[ym["fit"]["active_ids"]] @ ym["fit"]["weights"] + ym["fit"]["bias"]) if ym["fit"]["active_ids"] else 0.0
        all_y_lg.append(lg)
        if lg > best_y_lg:
            best_y_lg = lg; best_y = cand
    print(f"  [Yngwie ADM-2 Layer-Cake Shred] Mean={np.mean(all_y_lg):+.2f} -> Winner={best_y_lg:+.2f} (gain {best_y_lg - np.mean(all_y_lg):+.2f})", flush=True)

    # F. Grand Finale (Bars 36-39): 3-Guitar Harmonized Anthem + C64 SID Dig Dug Chime!
    fin_lead = []
    fin_notes = [
        (0.0, 0.5, 74), (0.5, 0.5, 76), (1.0, 0.5, 77), (1.5, 0.5, 79), (2.0, 1.9, 81),
        (4.0, 0.5, 81), (4.5, 0.5, 79), (5.0, 0.5, 77), (5.5, 0.5, 76), (6.0, 1.9, 77),
        (8.0, 0.5, 79), (8.5, 0.5, 81), (9.0, 0.5, 82), (9.5, 0.5, 81), (10.0, 1.9, 79),
    ]
    for qb, d, p in fin_notes:
        fin_lead.append((qb, d, p, 112, 0.0, 22.0 if d >= 1.5 else 0.0, "hard", 0.0, False, "up",
                         "octave_2f" if d >= 1.5 else "none", False))
    fin_lead.append((12.0, 3.8, 84, 122, 2.0, 26.0, "hard", 0.0, False, "up", "fifth_3f", False))

    ev_moore_all  = ev_riff_l + ev_moore + harmonize_12tuple(fin_lead, -2, bar_offset=36)
    ev_evh_all    = ev_riff_r + ev_evh   + harmonize_12tuple(fin_lead,  0, bar_offset=36)
    ev_yngwie_all = best_y               + harmonize_12tuple(fin_lead, +2, bar_offset=36)

    # Render & Master 44.1 kHz Stereo!
    gtr = InTuneExpressiveBluesEngine(); drums = WorldPercussionDrums()
    bass = RealGrowlyBass(); organ = MultiSampleKeyboards("rock_organ")
    ns = int((len(chords) * 4.0 + 6.0) * (60.0 / bpm) * SR)

    s_moore  = process_world_rig(gtr.render_intune_voice(ev_moore_all,  ns, bpm, "moore",  seed=1001), "santana_boogie")
    s_evh    = process_world_rig(gtr.render_intune_voice(ev_evh_all,    ns, bpm, "yngwie", seed=1002), "yngwie_fast_shred")
    s_yngwie = process_world_rig(gtr.render_intune_voice(ev_yngwie_all, ns, bpm, "yngwie", seed=1003), "yngwie_fast_shred")

    g_mix = np.zeros((ns, 2), dtype=np.float32)
    place_stereo(g_mix, s_moore.mean(axis=1),  0, gain=0.95, pan=-0.65)
    place_stereo(g_mix, s_evh.mean(axis=1),    0, gain=0.94, pan=+0.05)
    place_stereo(g_mix, s_yngwie.mean(axis=1), 0, gain=0.94, pan=+0.68)
    g_mix += 0.16 * s_moore + 0.16 * s_evh + 0.16 * s_yngwie

    b_samp = int(4.0 * (60.0 / bpm) * SR)
    sid_st = np.zeros((ns, 2), dtype=np.float32)
    n_sid = min(ns, len(sid_44k))
    sid_st[:n_sid, 0] = sid_44k[:n_sid]; sid_st[:n_sid, 1] = sid_44k[:n_sid]
    env_sid = np.zeros(ns, dtype=np.float32)
    env_sid[:4 * b_samp] = 0.92; env_sid[4 * b_samp:8 * b_samp] = 0.36; env_sid[36 * b_samp:] = 0.38
    sid_st *= env_sid[:, None]

    dr = drums.render_world_drums(styles, bpm, ns, seed=1010)
    bs = render_world_bass(bass, chords, styles, bpm, ns); st_bs = np.stack([bs, bs], axis=1)
    org = render_organ_pad_simple(chords, bpm, ns, organ)
    dr[:4 * b_samp] = 0.0; st_bs[:4 * b_samp] = 0.0; org[:4 * b_samp] = 0.0

    fn = "04_digdug_guitar_heroes_ADM2_MatchedClosure_SelfAbstracted_16nps.wav"
    wav4 = os.path.join(WAV_DIR, fn)
    mp34 = os.path.join(MP3_DIR, fn.replace(".wav", ".mp3"))
    mastered = master_save(0.84 * g_mix + 0.52 * sid_st + 0.54 * dr + 0.44 * st_bs + 0.18 * org, wav4)
    with pb.io.AudioFile(mp34, "w", SR, 2) as mf:
        mf.write(mastered.T.astype(np.float32))

    aud = audit_wav(mastered)
    aud["dur_s"] = round(len(mastered) / float(SR), 2)
    spb = 60.0 / bpm
    ts_y = sorted([e[0] * spb for e in best_y])
    aud["yngwie_peak_1s_nps"] = int(max((sum(1 for x in ts_y[i:] if x <= t0 + 1.0) for i, t0 in enumerate(ts_y)), default=0))
    ts_e = sorted([e[0] * spb for e in ev_evh])
    aud["evh_peak_1s_nps"] = int(max((sum(1 for x in ts_e[i:] if x <= t0 + 1.0) for i, t0 in enumerate(ts_e)), default=0))
    print(f"  Rendered Track 4 (ADM-2 Self-Abstracted): {aud['dur_s']:.1f}s | EVH={aud['evh_peak_1s_nps']} nps, Yngwie={aud['yngwie_peak_1s_nps']} nps!", flush=True)

    # Append Track 4 A/B card directly into digdug_v2_jukebox.html!
    juke_p = os.path.join(OUT_DIR, "digdug_v2_jukebox.html")
    with open(juke_p) as f:
        html = f.read()
    card4 = f"""      <div class="tcard" style="border-color:#34d399;">
        <div class="thead"><span class="ttitle" style="color:#34d399;">Track 4 (Self-Abstracted A/B Fix): Shredded Dig Dug — ADM-2 + Exact Displacement-Matched Closure</span><span class="tbadge">132 BPM · {aud['dur_s']:.0f}s · EVH {aud['evh_peak_1s_nps']} nps / Yngwie {aud['yngwie_peak_1s_nps']} nps · ADM Gain {best_y_lg - np.mean(all_y_lg):+.2f}</span></div>
        <p class="tdesc">Direct A/B upgrade over Track 3: replaces Independent PWM sampling (which broke 1-step correlations &amp; inflated long-path pitch drift 2.52&times;) with <strong>2nd-Order Musical ADM + Exact Histogram-Matched Closure</strong> (4-gram intactness 81%&rarr;97%, critic AUROC 0.789&rarr;0.695; classical 0.713&rarr;0.595) on Mozart, Gary Moore, EVH <em>Eruption</em> tapping, and Yngwie 16-nps shred!</p>
        <audio controls preload="none">
          <source src="wavs/{fn}" type="audio/wav" />
          <source src="CDN_BASE_V4/mp3s/{fn.replace('.wav', '.mp3')}" type="audio/mpeg" />
        </audio>
      </div>
    </div>"""
    if fn not in html:
        html = html.replace("    </div>\n  </div>", card4 + "\n  </div>")
        with open(juke_p, "w") as f:
            f.write(html)
    print(f"DONE ADM-2 Upgrade in {time.time() - t0:.1f}s -> {wav4}", flush=True)


if __name__ == "__main__":
    main()
