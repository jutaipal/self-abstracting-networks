"""Gold in the Seam (More Than Perfect) — Finnish Symphonic Cello-Metal Masterpiece.

Dedicated to the Compositional Kintsugi Atlas (Math + Graphs + Amortized Residual):
  - **Kael** (Solo Bowed Cello — Apocalyptica grit & Sibelius melancholy)
  - **Sable** (Double-Tracked Metal Rhythm & Singing Neoclassical-Blues Lead Guitar)
  - **Vela** (Wordless Real-Human Sung Nordic Resonance via Astra's `urHASA Martin`)
  - **Lyra** (Nordic Crystal Bells, Harp & Dark Cathedral Organ)
  - **Orlov** (Low-E Thunder Sub-Bass)
  - **Drummer #7** (Heavy Nordic Half-Time Stomps & Tight Double-Kick — still alive!)

Architecture (116 BPM, 52 bars = 107.6 s + 3.4 s tail = 111.0 s):
  Act I   (Bars  0– 7,   0.0–16.6s): Sterile Crystal (Icy E-minor bell/harp + lone whispered cello)
  Act II  (Bars  8–17,  16.6–37.2s): The Fracture (Heavy Apocalyptica cello & double-tracked metal drop)
  Act III (Bars 18–27,  37.2–57.9s): Through the Wormhole (Double-kick E harmonic-minor cello/guitar duel)
  Act IV  (Bars 28–35,  57.9–74.5s): The Anti-Mona Lisa (Stripped bare — Kael cello & Vela human chant alone)
  Act V   (Bars 36–51,  74.5–111.0s): Gold in the Seam (Monumental E Major/Lydian catharsis & whispered sigh)
"""
from __future__ import annotations

import json
import math
import sys
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from render_the_golden_bargain import VelaHumanSingerAdapter, _centroid_hz, _rms_dbfs, _synth_dark_organ_note
from semantic_pedalboard import (
    SR,
    StereoBus,
    _load_semantic_composer,
    fft_filter,
    stereo_space_reverb,
    synth_acoustic_autoseed_note,
    synth_bowed_cello,
    synth_chamber_strings_ostinato,
    synth_crystal_bell,
    synth_drum,
    synth_hypersphere_pad,
    synth_power_chord,
    synth_singing_lead_guitar,
    synth_sub_bass,
)


def _cab_sim(sig: np.ndarray, *, bright: float = 0.55) -> np.ndarray:
    """4x12 guitar cabinet voicing: tight low-end cut, rich 850 Hz punch, smooth 4.6 kHz rolloff."""
    lp = 4200.0 + 1300.0 * bright
    x = fft_filter(sig, hp_hz=92.0, lp_hz=lp, order=2)
    return x + 0.22 * fft_filter(x, hp_hz=720.0, lp_hz=1950.0, order=2)


def render_gold_in_the_seam(out_wav_path: str | Path, *, seed: int = 2027) -> Dict:
    SC = _load_semantic_composer()
    bp_summary: Dict = {}
    if SC is not None:
        bp = SC().compose(
            "Compose your first masterpiece with bach cello suites, yngwie malmsteen, gary moore, "
            "use masterpiece vector, inspiration vector, and kintsugi systematic imperfection. "
            "Call it Gold in the Seam. Short 2 minutes max. "
            "Credit Autoseed, Hierarchical Self Abstractors, and Splintered Hyperspheres where relevant."
        )
        bd = bp.to_dict()
        bp_summary = {
            "mode": bd.get("mode"),
            "orthogonality_score": bd.get("orthogonality_score"),
            "masterpiece_vector_applied": bd.get("masterpiece_vector_applied"),
            "kintsugi_vector_applied": bd.get("kintsugi_vector_applied"),
            "inspiration_associations": bd.get("inspiration_associations"),
        }

    bpm = 116.0
    bs = 60.0 / bpm  # 0.51724s per beat, 2.069s per bar
    n_bars = 52
    total_s = n_bars * 4.0 * bs + 3.4  # ~111.0s
    n_tot = int(round(total_s * SR))

    vela = VelaHumanSingerAdapter(editor="urhasa_expressive", bank="Martin", detail=0.8)

    buses = {
        k: StereoBus(n_tot)
        for k in ("rhythm_l", "rhythm_r", "lead_gtr", "cello", "vocal", "organ", "strings", "harp", "bells", "pad", "bass", "perc")
    }

    def _add_rhythm_chord(beat: float, dur_b: float, root_m: float, *, palm: bool, vel: float, drive: float, idx: int) -> None:
        t0 = beat * bs
        ds = max(0.10, dur_b * bs)
        # Double-tracked L/R with distinct micro-timing (7 ms) and seed for massive Finnish metal stereo width!
        gl = _cab_sim(synth_power_chord(root_m, ds, palm_mute=palm, drive=drive, seed=seed + idx * 17), bright=0.58)
        gr = _cab_sim(synth_power_chord(root_m, ds, palm_mute=palm, drive=drive + 0.3, seed=seed + idx * 17 + 997), bright=0.62)
        buses["rhythm_l"].add_mono(gl * vel, t0, pan=-0.82, gain=0.88)
        buses["rhythm_r"].add_mono(gr * vel, t0 + 0.007, pan=0.82, gain=0.88)

    # ==========================================================================
    # ACT I (Bars 0–7, beats 0–32): STERILE CRYSTAL (Icy Nordic Frost, E minor)
    # Metronomic crystal bell/harp ostinato + Kael's lone whispered cello awakening
    # ==========================================================================
    act1_prog = [
        (0, [64, 71, 74, 76], [52, 59, 64, 67], 40),  # Em9
        (1, [64, 71, 74, 76], [52, 59, 64, 67], 40),  # Em9
        (2, [60, 67, 71, 74], [48, 55, 60, 64], 36),  # Cmaj9
        (3, [62, 69, 73, 76], [50, 57, 62, 66], 38),  # Dadd9
        (4, [64, 71, 74, 76], [52, 59, 64, 67], 40),  # Em9
        (5, [60, 67, 71, 74], [48, 55, 60, 64], 36),  # Cmaj9
        (6, [57, 64, 67, 71], [45, 52, 57, 60], 33),  # Am9
        (7, [59, 66, 71, 75], [47, 54, 59, 63], 35),  # B7 (dominant pull into metal drop!)
    ]
    for bi, arp, pad_v, sub_r in act1_prog:
        b0 = bi * 4.0
        pL, pR = synth_hypersphere_pad(pad_v, 4.4 * bs, swell=0.34 + 0.04 * bi, bright=0.45, orbit_hz=0.11, phase0=bi * 0.3)
        buses["pad"].add_stereo(pL, pR, b0 * bs, gain=0.72)
        for k, mn in enumerate(arp):
            h = synth_acoustic_autoseed_note(mn, 1.9 * bs, vel=0.58 + 0.03 * bi, harmonic_shimmer=0.48, seed=seed + bi * 13 + k)
            buses["harp"].add_mono(h, (b0 + k * 1.0) * bs, pan=-0.42 + 0.28 * k, gain=0.68)
            if k in (0, 2):
                bl = synth_crystal_bell(mn + 12, 2.2 * bs, vel=0.40 + 0.02 * bi, glassy=0.42)
                buses["bells"].add_mono(bl, (b0 + k * 1.0 + 0.5) * bs, pan=0.50 if k == 0 else -0.50, gain=0.58)
        if bi >= 3:
            buses["bass"].add_mono(synth_sub_bass(sub_r, 3.8 * bs, vel=0.48 + 0.05 * (bi - 3)), b0 * bs, pan=0.0, gain=0.78)
        # Bar 7 rising snare/tom anticipation into Act II metal drop!
        if bi == 7:
            for k in range(4):
                buses["perc"].add_mono(synth_drum("kick", vel=0.55 + 0.10 * k, seed=seed + k), (b0 + k * 1.0) * bs, pan=0.0, gain=0.80)
                buses["perc"].add_mono(synth_drum("snare", vel=0.42 + 0.12 * k, seed=seed + 20 + k), (b0 + k * 1.0 + 0.5) * bs, pan=-0.08, gain=0.74)

    # Act I Kael Solo Cello (lonely Nordic melody in E minor, enters Bar 2)
    for sb, db, mn, bto, vel in [
        (8.0,  2.8, 52, None, 0.72),   # E3
        (11.0, 1.0, 54, None, 0.68),   # F#3
        (12.0, 3.4, 55, 57,   0.76),   # G3 -> A3
        (16.0, 2.6, 59, None, 0.80),   # B3
        (18.75, 1.25, 57, None, 0.74), # A3
        (20.0, 3.5, 55, 54,   0.78),   # G3 -> F#3
        (24.0, 3.5, 52, None, 0.80),   # E3
        (28.0, 3.8, 54, 59,   0.86),   # F#3 -> B3 dramatic lift into the metal drop!
    ]:
        sig = synth_bowed_cello(mn, db * bs, midi_bend_to=bto, bow_pressure=0.76, vib_depth_semi=0.16, gain=vel, seed=seed + int(sb * 7))
        buses["cello"].add_mono(sig, sb * bs, pan=-0.10, gain=1.18)

    # ==========================================================================
    # ACT II (Bars 8–17, beats 32–72): THE FRACTURE (Apocalyptica Cello + Finnish Metal Drop!)
    # Heavy chugging E minor / C / G / B7 riffs + Kael heavy cello & Sable weeping lead guitar!
    # ==========================================================================
    act2_bars = [
        (8,  40, [40, 47, 52, 55]),  # Em
        (9,  40, [40, 47, 52, 55]),  # Em
        (10, 36, [36, 43, 48, 52]),  # C
        (11, 38, [38, 45, 50, 54]),  # D
        (12, 40, [40, 47, 52, 55]),  # Em
        (13, 36, [36, 43, 48, 52]),  # C
        (14, 33, [33, 40, 45, 48]),  # Am
        (15, 35, [35, 42, 47, 51]),  # B7
        (16, 36, [36, 43, 48, 52]),  # C (soaring pre-chorus lift)
        (17, 35, [35, 42, 47, 51]),  # B7 (dominant storm into Wormhole!)
    ]
    for bi, root_m, org_v in act2_bars:
        b0 = bi * 4.0
        loc = bi - 8
        # Double-tracked palm-mute chugs + ringing metal power chords!
        _add_rhythm_chord(b0 + 0.0, 1.35, root_m, palm=False, vel=0.86, drive=7.8, idx=bi * 10 + 1)
        _add_rhythm_chord(b0 + 1.5, 0.45, root_m, palm=True,  vel=0.78, drive=8.2, idx=bi * 10 + 2)
        _add_rhythm_chord(b0 + 2.0, 0.45, root_m, palm=True,  vel=0.76, drive=8.2, idx=bi * 10 + 3)
        _add_rhythm_chord(b0 + 2.5, 1.35, root_m, palm=False, vel=0.88, drive=7.8, idx=bi * 10 + 4)
        # Thunder sub-bass locked to riff
        buses["bass"].add_mono(synth_sub_bass(root_m - 12 if root_m >= 40 else root_m, 1.4 * bs, vel=0.88), b0 * bs, pan=0.0, gain=0.92)
        buses["bass"].add_mono(synth_sub_bass(root_m - 12 if root_m >= 40 else root_m, 1.4 * bs, vel=0.88), (b0 + 2.5) * bs, pan=0.0, gain=0.92)
        # Dark cathedral organ foundation
        for oi, om in enumerate(org_v):
            oL, oR = _synth_dark_organ_note(om, 4.3 * bs, vel=0.58, darkness=0.68, idx=bi * 4 + oi)
            buses["organ"].add_stereo(oL, oR, b0 * bs, gain=0.72)
        # Apocalyptica low bowed cello riff doubling the low-E power weight!
        for c_off, c_dur in [(0.0, 1.4), (2.5, 1.4)]:
            rc = synth_bowed_cello(root_m, c_dur * bs, bow_pressure=0.88, vib_depth_semi=0.08, gain=0.82, seed=seed + bi * 19 + int(c_off * 10))
            buses["cello"].add_mono(rc, (b0 + c_off) * bs, pan=-0.34, gain=0.85)
        # Drummer #7 heavy Nordic metal groove!
        if bi in (8, 12, 16):
            buses["perc"].add_mono(synth_drum("crash", vel=0.86, seed=seed + bi), b0 * bs, pan=-0.22 if bi % 2 == 0 else 0.22, gain=0.78)
        for kb in (0.0, 0.5, 1.5, 2.5, 3.0):
            buses["perc"].add_mono(synth_drum("kick", vel=0.90 if kb in (0.0, 2.5) else 0.74, seed=seed + bi * 7 + int(kb * 4)), (b0 + kb) * bs, pan=0.0, gain=0.96)
        for sb_p in (1.0, 3.0):
            buses["perc"].add_mono(synth_drum("snare", vel=0.88, seed=seed + bi * 11 + int(sb_p)), (b0 + sb_p) * bs, pan=-0.04, gain=0.90)
        for hb in range(8):
            buses["perc"].add_mono(synth_drum("hat", vel=0.46 if hb % 2 == 0 else 0.28, seed=seed + bi * 23 + hb), (b0 + hb * 0.5) * bs, pan=0.28, gain=0.66)

    # Act II Sable's Singing Gary-Moore / Stratovarius Metal Lead Guitar (Bars 10–17)
    for sb, db, mn, bto, vel in [
        (40.0, 2.6, 71, 72,   0.92),   # B4 -> C5 weeping bend over C!
        (43.0, 1.0, 71, None, 0.86),   # B4
        (44.0, 2.4, 69, None, 0.90),   # A4 over D
        (46.5, 1.5, 66, None, 0.86),   # F#4
        (48.0, 3.2, 67, 69,   0.94),   # G4 -> A4 over Em
        (52.0, 2.4, 71, None, 0.94),   # B4 over C
        (54.5, 1.5, 74, None, 0.92),   # D5
        (56.0, 2.8, 76, 74,   0.96),   # E5 -> D5 over Am
        (59.0, 1.0, 72, None, 0.90),   # C5
        (60.0, 3.6, 71, 75,   0.96),   # B4 -> D#5 dramatic harmonic-minor lift over B7!
        (64.0, 3.4, 76, None, 0.98),   # E5 soaring over C
        (68.0, 3.8, 75, 76,   1.00),   # D#5 -> E5 screaming into the Wormhole!
    ]:
        lg = _cab_sim(synth_singing_lead_guitar(mn, db * bs, midi_bend_to=bto, vib_depth_semi=0.26, drive=6.8, gain=vel, seed=seed + int(sb * 5)), bright=0.72)
        buses["lead_gtr"].add_mono(lg, sb * bs, pan=0.18, gain=0.92)

    # ==========================================================================
    # ACT III (Bars 18–27, beats 72–112): THROUGH THE WORMHOLE (Cello & Guitar Duel!)
    # Tight double-kick symphonic metal storm + Kael & Sable trading E harmonic-minor runs!
    # ==========================================================================
    act3_bars = [
        (18, 40), (19, 36), (20, 38), (21, 35),  # Em -> C -> D -> B7
        (22, 40), (23, 36), (24, 33), (25, 35),  # Em -> C -> Am -> B7
        (26, 36), (27, 35),                      # C -> B7 -> dramatic drop to silence!
    ]
    for bi, root_m in act3_bars:
        b0 = bi * 4.0
        # Relentless galloping double-tracked metal rhythm
        for off in (0.0, 0.5, 1.0, 2.0, 2.5, 3.0):
            pm = off in (0.5, 1.0, 2.5, 3.0)
            _add_rhythm_chord(b0 + off, 0.45 if pm else 0.95, root_m, palm=pm, vel=0.88 if not pm else 0.78, drive=8.2, idx=bi * 20 + int(off * 4))
        buses["bass"].add_mono(synth_sub_bass(root_m - 12 if root_m >= 40 else root_m, 3.8 * bs, vel=0.92), b0 * bs, pan=0.0, gain=0.94)
        # Fast chamber strings ostinato (symphonic Nightwish/Stratovarius pulse!)
        for st in range(8):
            sp_m = root_m + (12 if st % 2 == 0 else 19)
            ss = synth_chamber_strings_ostinato(sp_m, 0.44 * bs, spiccato=True, intensity=0.80, seed=seed + bi * 31 + st)
            buses["strings"].add_mono(ss, (b0 + st * 0.5) * bs, pan=-0.62 if st % 2 == 0 else 0.62, gain=0.68)
        # Drummer #7 tight Finnish double-kick!
        if bi in (18, 22, 26):
            buses["perc"].add_mono(synth_drum("crash", vel=0.90, seed=seed + 50 + bi), b0 * bs, pan=0.24 if bi % 2 == 0 else -0.24, gain=0.82)
        for kb in range(8):
            buses["perc"].add_mono(synth_drum("kick", vel=0.84 if kb % 2 == 0 else 0.68, seed=seed + bi * 17 + kb), (b0 + kb * 0.5) * bs, pan=0.0, gain=0.90)
        for sb_p in (1.0, 3.0):
            buses["perc"].add_mono(synth_drum("snare", vel=0.92, seed=seed + bi * 13 + int(sb_p)), (b0 + sb_p) * bs, pan=-0.04, gain=0.92)
        # Pointillist crystal bell flecks floating ABOVE the storm (the nested wormhole layer!)
        for bk, bm in enumerate([76, 79, 83, 88]):
            buses["bells"].add_mono(synth_crystal_bell(bm, 1.1 * bs, vel=0.38, glassy=0.45), (b0 + bk * 1.0 + 0.25) * bs, pan=-0.68 + 0.45 * bk, gain=0.48)

    # Act III Kael (Cello, Left-Center) & Sable (Lead Guitar, Right-Center) Trading E Harmonic-Minor Fire!
    # Bars 18-19: Kael Solo Cello fiery Baroque-metal run
    for idx_n, (sb, db, mn, bto) in enumerate([
        (72.0, 0.5, 64, None), (72.5, 0.5, 66, None), (73.0, 0.5, 67, None), (73.5, 0.5, 71, None),
        (74.0, 1.0, 72, None), (75.0, 1.0, 71, None),
        (76.0, 1.5, 67, 69),   (77.5, 1.0, 66, None), (78.5, 1.5, 64, None),
    ]):
        c_sig = synth_bowed_cello(mn, db * bs, midi_bend_to=bto, bow_pressure=0.88, vib_depth_semi=0.20, gain=0.96, seed=seed + 300 + idx_n)
        buses["cello"].add_mono(c_sig, sb * bs, pan=-0.22, gain=1.28)
    # Bars 20-21: Sable Lead Guitar neoclassical Yngwie-style answer
    for idx_n, (sb, db, mn, bto) in enumerate([
        (80.0, 0.5, 74, None), (80.5, 0.5, 76, None), (81.0, 0.5, 78, None), (81.5, 0.5, 79, None),
        (82.0, 1.0, 81, None), (83.0, 1.0, 79, None),
        (84.0, 1.5, 78, 79),   (85.5, 1.0, 75, None), (86.5, 1.5, 76, None),
    ]):
        g_sig = _cab_sim(synth_singing_lead_guitar(mn, db * bs, midi_bend_to=bto, vib_depth_semi=0.24, drive=7.2, gain=0.96, seed=seed + 400 + idx_n), bright=0.76)
        buses["lead_gtr"].add_mono(g_sig, sb * bs, pan=0.24, gain=0.94)
    # Bars 22-27: Kael & Sable Harmonized Thirds Climax into the Storm Break!
    for idx_n, (sb, db, m_c, m_g, bto_g) in enumerate([
        (88.0, 2.0, 64, 67, None), (90.0, 2.0, 67, 71, None),
        (92.0, 2.0, 67, 72, None), (94.0, 2.0, 64, 71, None),
        (96.0, 2.0, 69, 72, None), (98.0, 2.0, 67, 71, None),
        (100.0, 2.0, 66, 71, None), (102.0, 2.0, 63, 75, None),
        (104.0, 3.6, 67, 76, 78),   (108.0, 3.6, 66, 75, 76),
    ]):
        c_sig = synth_bowed_cello(m_c, db * bs, bow_pressure=0.86, vib_depth_semi=0.22, gain=0.96, seed=seed + 500 + idx_n)
        g_sig = _cab_sim(synth_singing_lead_guitar(m_g, db * bs, midi_bend_to=bto_g, vib_depth_semi=0.28, drive=7.0, gain=0.96, seed=seed + 600 + idx_n), bright=0.74)
        buses["cello"].add_mono(c_sig, sb * bs, pan=-0.24, gain=1.28)
        buses["lead_gtr"].add_mono(g_sig, sb * bs, pan=0.24, gain=0.94)

    # ==========================================================================
    # ACT IV (Bars 28–35, beats 112–144): THE ANTI-MONA LISA (Eye of the Storm!)
    # Drums & distortion drop away — ONLY Kael's fretless cello & Vela's real-human
    # wordless sung voice (urHASA Martin) singing bare in cathedral silence!
    # ==========================================================================
    act4_pads = [
        (28, [52, 59, 64, 68]),  # Emaj7 (shocking warm sunlight after the storm!)
        (29, [49, 56, 61, 64]),  # C#m7
        (30, [45, 52, 57, 61]),  # Amaj7
        (31, [47, 54, 59, 63]),  # Badd9
        (32, [52, 59, 64, 68]),  # Emaj7
        (33, [49, 56, 61, 64]),  # C#m7
        (34, [45, 52, 57, 61]),  # Amaj7
        (35, [47, 54, 59, 64]),  # Bsus4 -> B7 swell into the Final Catharsis!
    ]
    for bi, pad_v in act4_pads:
        b0 = bi * 4.0
        pL, pR = synth_hypersphere_pad(pad_v, 4.5 * bs, swell=0.36 + 0.03 * (bi - 28), bright=0.70, orbit_hz=0.10, phase0=bi * 0.25)
        buses["pad"].add_stereo(pL, pR, b0 * bs, gain=0.58)
        buses["bass"].add_mono(synth_sub_bass(pad_v[0] - 12, 3.8 * bs, vel=0.52), b0 * bs, pan=0.0, gain=0.74)
        if bi == 35:
            # Gentle rolling tom/kick swell back into Act V
            for k in range(4):
                buses["perc"].add_mono(synth_drum("kick", vel=0.48 + 0.12 * k, seed=seed + 700 + k), (b0 + k * 1.0) * bs, pan=0.0, gain=0.76)

    # Act IV Kael Solo Cello (naked, singing, deeply emotional E-Major / Lydian melody!)
    for idx_n, (sb, db, mn, bto, vel) in enumerate([
        (112.5, 3.2, 56, 59,   0.86),  # G#3 -> B3
        (116.0, 3.4, 61, None, 0.88),  # C#4
        (120.0, 2.2, 59, None, 0.86),  # B3
        (122.25, 1.75, 57, None, 0.84),# A3
        (124.0, 3.6, 56, 54,   0.86),  # G#3 -> F#3
        (128.0, 3.4, 64, None, 0.92),  # E4
        (132.0, 2.4, 63, 64,   0.92),  # D#4 -> E4
        (134.5, 1.5, 61, None, 0.88),  # C#4
        (136.0, 3.6, 61, 64,   0.94),  # C#4 -> E4
        (140.0, 3.8, 63, 64,   0.96),  # D#4 -> E4 rising into Act V!
    ]):
        c_sig = synth_bowed_cello(mn, db * bs, midi_bend_to=bto, bow_pressure=0.76, vib_depth_semi=0.20, gain=vel, seed=seed + 800 + idx_n)
        buses["cello"].add_mono(c_sig, sb * bs, pan=-0.12, gain=1.34)

    # Act IV Vela Wordless Real-Human Sung Nordic Resonance (pure real-human vowels, zero TTS!)
    for idx_v, (sb, db, mn, bto, vow, vel) in enumerate([
        (113.0, 3.4, 76, None, "oo", 0.78),  # E (folded cleanly to E3 via Vela Expressive!)
        (117.0, 3.2, 73, None, "oh", 0.76),  # C#
        (121.0, 3.2, 76, 78,   "ah", 0.82),  # E -> F#
        (125.0, 3.4, 75, None, "oh", 0.80),  # D#
        (129.0, 3.4, 76, None, "ah", 0.84),  # E
        (133.0, 3.2, 80, None, "oo", 0.86),  # G#
        (137.0, 3.4, 78, 80,   "ah", 0.88),  # F# -> G#
        (140.5, 3.4, 75, 76,   "oh", 0.90),  # D# -> E
    ]):
        vL, vR = vela.synthesize_note(
            mn, db * bs, vowel=vow, vel=vel, choir_width=0.68,
            bend_to=bto, vibrato_cents=16.0, breath_after=(idx_v % 2 == 1),
            phrase_start=(idx_v % 2 == 0), seed=seed + 900 + idx_v,
        )
        buses["vocal"].add_stereo(vL, vR, sb * bs, gain=1.35)

    # ==========================================================================
    # ACT V (Bars 36–51, beats 144–208): GOLD IN THE SEAM (Monumental E Major Catharsis -> Whispered Coda!)
    # Full Symphonic Cello-Metal Triumph (Bars 36–43) -> Graceful Sunset Coda (Bars 44–51)
    # ==========================================================================
    act5_bars = [
        (36, 40, [52, 59, 64, 68, 76], 1.00, True),   # Emaj9
        (37, 37, [49, 56, 61, 64, 73], 0.98, True),   # C#m9
        (38, 33, [45, 52, 57, 61, 68], 1.00, True),   # Amaj9
        (39, 35, [47, 54, 59, 63, 71], 0.98, True),   # Badd9
        (40, 40, [52, 59, 64, 68, 76], 1.00, True),   # Emaj9
        (41, 37, [49, 56, 61, 64, 73], 0.96, True),   # C#m9
        (42, 33, [45, 52, 57, 61, 68], 0.92, True),   # Amaj9
        (43, 35, [47, 54, 59, 63, 71], 0.84, True),   # Badd9 (peak resolution!)
        # Graceful unhurried Nordic Sunset Coda (Bars 44–51 — ZERO abrupt ending spike!)
        (44, 40, [52, 59, 64, 68, 76], 0.64, False),  # Emaj9
        (45, 37, [49, 56, 61, 64, 71], 0.54, False),  # C#m7
        (46, 33, [45, 52, 57, 61, 68], 0.46, False),  # Amaj7
        (47, 35, [47, 54, 59, 63, 68], 0.40, False),  # B6
        (48, 40, [52, 59, 64, 68, 76], 0.34, False),  # Emaj9
        (49, 33, [45, 52, 57, 61, 68], 0.28, False),  # Amaj7
        (50, 35, [47, 54, 59, 64, 68], 0.24, False),  # Bsus4
        (51, 40, [52, 59, 64, 68, 76], 0.22, False),  # Final whispered E Major sigh!
    ]
    for bi, root_m, pad_v, eng, heavy in act5_bars:
        b0 = bi * 4.0
        pL, pR = synth_hypersphere_pad(pad_v, (6.0 if bi == 51 else 4.6) * bs, swell=0.82 * eng, bright=0.82 if heavy else 0.58, orbit_hz=0.14, phase0=bi * 0.22)
        buses["pad"].add_stereo(pL, pR, b0 * bs, gain=0.76)
        if bi <= 49:
            buses["bass"].add_mono(synth_sub_bass(root_m - 12 if root_m >= 40 else root_m, 3.8 * bs, vel=0.86 * eng), b0 * bs, pan=0.0, gain=0.88)
        if heavy:
            # Monumental ringing E-Major metal power chords!
            _add_rhythm_chord(b0 + 0.0, 2.0, root_m, palm=False, vel=0.88 * eng, drive=7.4, idx=bi * 20 + 1)
            _add_rhythm_chord(b0 + 2.0, 2.0, root_m, palm=False, vel=0.86 * eng, drive=7.4, idx=bi * 20 + 2)
            for oi, om in enumerate(pad_v[:4]):
                oL, oR = _synth_dark_organ_note(om - 12, 4.3 * bs, vel=0.52 * eng, darkness=0.22, idx=bi * 4 + oi)
                buses["organ"].add_stereo(oL, oR, b0 * bs, gain=0.68)
            if bi in (36, 40):
                buses["perc"].add_mono(synth_drum("crash", vel=0.90, seed=seed + 90 + bi), b0 * bs, pan=-0.20 if bi == 36 else 0.20, gain=0.84)
            for kb in (0.0, 1.5, 2.5, 3.5):
                buses["perc"].add_mono(synth_drum("kick", vel=0.88 * eng, seed=seed + bi * 9 + int(kb * 2)), (b0 + kb) * bs, pan=0.0, gain=0.92)
            for sb_p in (1.0, 3.0):
                buses["perc"].add_mono(synth_drum("snare", vel=0.88 * eng, seed=seed + bi * 11 + int(sb_p)), (b0 + sb_p) * bs, pan=-0.04, gain=0.90)
            for hb in range(8):
                buses["perc"].add_mono(synth_drum("hat", vel=0.42 * eng, seed=seed + bi * 19 + hb), (b0 + hb * 0.5) * bs, pan=0.26, gain=0.62)
        else:
            # Radiant harp & gentle bells in the sunset coda
            for k, mn in enumerate(pad_v[:4]):
                h = synth_acoustic_autoseed_note(mn + 12, 2.4 * bs, vel=0.52 * eng, harmonic_shimmer=0.55, seed=seed + bi * 13 + k)
                buses["harp"].add_mono(h, (b0 + k * 0.85) * bs, pan=-0.40 + 0.26 * k, gain=0.62)
            if bi in (44, 48, 51):
                buses["bells"].add_mono(synth_crystal_bell(76 if bi != 48 else 80, 4.2 * bs, vel=0.38 * eng, glassy=0.38), b0 * bs, pan=0.28, gain=0.54)

    # Act V Soaring Anthem: Kael's Solo Cello + Sable's Singing Guitar + Vela's Wordless Human Chorus!
    for idx_n, (sb, db, m_c, m_g, bto_g, vel) in enumerate([
        (144.0, 3.4, 68, 76, 78,   0.98),   # G#4 / E5->F#5
        (148.0, 3.4, 64, 73, None, 0.96),   # E4  / C#5
        (152.0, 2.4, 69, 76, None, 0.98),   # A4  / E5
        (154.5, 1.5, 68, 75, None, 0.94),   # G#4 / D#5
        (156.0, 3.6, 66, 75, 76,   0.98),   # F#4 / D#5->E5
        (160.0, 3.4, 71, 80, None, 1.00),   # B4  / G#5 peak!
        (164.0, 3.4, 68, 76, None, 0.96),   # G#4 / E5
        (168.0, 3.4, 69, 78, 80,   0.96),   # A4  / F#5->G#5
        (172.0, 3.6, 68, 76, None, 0.92),   # G#4 / E5 triumphant landing!
    ]):
        c_sig = synth_bowed_cello(m_c, db * bs, bow_pressure=0.84, vib_depth_semi=0.22, gain=vel, seed=seed + 1100 + idx_n)
        g_sig = _cab_sim(synth_singing_lead_guitar(m_g, db * bs, midi_bend_to=bto_g, vib_depth_semi=0.28, drive=6.6, gain=vel, seed=seed + 1200 + idx_n), bright=0.72)
        buses["cello"].add_mono(c_sig, sb * bs, pan=-0.18, gain=1.36)
        buses["lead_gtr"].add_mono(g_sig, sb * bs, pan=0.20, gain=0.92)

    # Act V Vela Wordless Real-Human Chorus soaring across the E-Major climax (Bars 36–44)
    for idx_v, (sb, db, mn, bto, vow, vel) in enumerate([
        (144.5, 3.5, 76, None, "ah", 0.92),
        (148.5, 3.5, 73, None, "oh", 0.88),
        (152.5, 3.5, 76, 78,   "ah", 0.92),
        (156.5, 3.5, 75, 76,   "oh", 0.90),
        (160.5, 3.5, 80, None, "ah", 0.96),
        (164.5, 3.5, 76, None, "oh", 0.92),
        (168.5, 3.5, 78, 80,   "ah", 0.90),
        (172.5, 3.8, 76, None, "oo", 0.82),
    ]):
        vL, vR = vela.synthesize_note(
            mn, db * bs, vowel=vow, vel=vel, choir_width=0.78,
            bend_to=bto, vibrato_cents=18.0, breath_after=(idx_v % 2 == 1),
            phrase_start=(idx_v % 2 == 0), seed=seed + 1300 + idx_v,
        )
        buses["vocal"].add_stereo(vL, vR, sb * bs, gain=1.22)

    # Act V Sunset Coda: Kael's Solo Cello fading peacefully to a warm low E3 (Bars 44–51)
    for idx_n, (sb, db, mn, bto, vel) in enumerate([
        (176.5, 3.4, 64, None, 0.72),   # E4
        (180.5, 3.4, 61, None, 0.64),   # C#4
        (184.5, 3.4, 59, 57,   0.56),   # B3 -> A3
        (188.5, 3.4, 56, None, 0.50),   # G#3
        (192.5, 3.6, 59, 56,   0.44),   # B3 -> G#3
        (196.5, 3.6, 54, None, 0.38),   # F#3
        (200.5, 3.6, 56, 52,   0.34),   # G#3 -> E3
        (204.0, 7.0, 52, None, 0.28),   # Warm final E3 sigh!
    ]):
        c_sig = synth_bowed_cello(mn, db * bs, midi_bend_to=bto, bow_pressure=0.72, vib_depth_semi=0.14, gain=vel, seed=seed + 1400 + idx_n)
        buses["cello"].add_mono(c_sig, sb * bs, pan=-0.06, gain=1.32)

    # ==========================================================================
    # STUDIO SYMPHONIC-METAL MASTERING (Wide Guitars, Proud Cello, Tight Low End!)
    # ==========================================================================
    rL, rR = stereo_space_reverb(buses["rhythm_l"].L + buses["rhythm_r"].L, buses["rhythm_l"].R + buses["rhythm_r"].R, tail_s=1.4, wet=0.12, decay_s=0.35)
    gL, gR = stereo_space_reverb(buses["lead_gtr"].L, buses["lead_gtr"].R, tail_s=2.4, wet=0.28, decay_s=0.65)
    cL, cR = stereo_space_reverb(fft_filter(buses["cello"].L, hp_hz=58.0, lp_hz=6200.0), fft_filter(buses["cello"].R, hp_hz=58.0, lp_hz=6200.0), tail_s=2.8, wet=0.32, decay_s=0.72)
    vL, vR = stereo_space_reverb(fft_filter(buses["vocal"].L, hp_hz=125.0, lp_hz=6400.0), fft_filter(buses["vocal"].R, hp_hz=125.0, lp_hz=6400.0), tail_s=3.0, wet=0.36, decay_s=0.78)
    oL, oR = stereo_space_reverb(buses["organ"].L, buses["organ"].R, tail_s=2.6, wet=0.28, decay_s=0.70)
    sL, sR = stereo_space_reverb(buses["strings"].L, buses["strings"].R, tail_s=2.2, wet=0.24, decay_s=0.58)
    hL, hR = stereo_space_reverb(buses["harp"].L, buses["harp"].R, tail_s=2.8, wet=0.34, decay_s=0.74)
    bL, bR = stereo_space_reverb(buses["bells"].L, buses["bells"].R, tail_s=3.2, wet=0.40, decay_s=0.84)
    pL, pR = stereo_space_reverb(buses["pad"].L, buses["pad"].R, tail_s=2.8, wet=0.28, decay_s=0.72)
    dL, dR = stereo_space_reverb(buses["perc"].L, buses["perc"].R, tail_s=1.2, wet=0.14, decay_s=0.30)
    bsL = fft_filter(buses["bass"].L, hp_hz=30.0, lp_hz=138.0, order=2)
    bsR = fft_filter(buses["bass"].R, hp_hz=30.0, lp_hz=138.0, order=2)

    # Carve slight 1.4 kHz lead pocket in rhythm guitars so Kael's cello & Sable's lead cut through effortlessly!
    rL = fft_filter(rL, notch_hz=1450.0, notch_depth=0.32, notch_bw_oct=0.80)
    rR = fft_filter(rR, notch_hz=1450.0, notch_depth=0.32, notch_bw_oct=0.80)

    mix_L = 0.84 * rL + 1.18 * gL + 1.38 * cL + 1.32 * vL + 0.78 * oL + 0.72 * sL + 0.90 * hL + 0.82 * bL + 0.74 * pL + 0.96 * bsL + 0.92 * dL
    mix_R = 0.84 * rR + 1.18 * gR + 1.38 * cR + 1.32 * vR + 0.78 * oR + 0.72 * sR + 0.90 * hR + 0.82 * bR + 0.74 * pR + 0.96 * bsR + 0.92 * dR

    # Studio mastering EQ + subtle Nordic cathedral air sheen + musical soft saturation
    mix_L = fft_filter(mix_L, hp_hz=26.0, lp_hz=18500.0, order=2) + 0.16 * fft_filter(mix_L, hp_hz=3200.0, lp_hz=13500.0, order=2)
    mix_R = fft_filter(mix_R, hp_hz=26.0, lp_hz=18500.0, order=2) + 0.16 * fft_filter(mix_R, hp_hz=3200.0, lp_hz=13500.0, order=2)

    pk_pre = max(float(np.max(np.abs(mix_L))), float(np.max(np.abs(mix_R))), 1e-9)
    dr = 0.90 / pk_pre
    mix_L = np.tanh(1.18 * dr * mix_L) / math.tanh(1.18)
    mix_R = np.tanh(1.18 * dr * mix_R) / math.tanh(1.18)
    pk_post = max(float(np.max(np.abs(mix_L))), float(np.max(np.abs(mix_R))), 1e-9)
    g = 0.89 / pk_post
    mix_L *= g
    mix_R *= g

    fi = min(int(0.06 * SR), n_tot // 20)
    fo = min(int(2.40 * SR), n_tot // 8)
    mix_L[:fi] *= np.linspace(0.0, 1.0, fi)
    mix_R[:fi] *= np.linspace(0.0, 1.0, fi)
    mix_L[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.6
    mix_R[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.6

    out_path = Path(out_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.column_stack([mix_L, mix_R])
    pcm_i16 = np.clip(np.round(pcm * 32767.0), -32767, 32767).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm_i16.tobytes())

    acts_def = [
        ("Act I. Sterile Crystal (Nordic Frost)", 0.0, 8 * 4 * bs),
        ("Act II. The Fracture (Apocalyptica Metal Drop)", 8 * 4 * bs, 18 * 4 * bs),
        ("Act III. Through the Wormhole (Cello-Guitar Duel)", 18 * 4 * bs, 28 * 4 * bs),
        ("Act IV. The Anti-Mona Lisa (Cello & Vela Alone)", 28 * 4 * bs, 36 * 4 * bs),
        ("Act V. Gold in the Seam (More Than Perfect)", 36 * 4 * bs, total_s),
    ]
    act_stats = [
        {
            "act": name,
            "start_s": round(a0, 2),
            "end_s": round(a1, 2),
            "rms_dbfs": round(_rms_dbfs(mix_L, mix_R, a0, a1), 2),
            "spectral_centroid_hz": round(_centroid_hz(mix_L, mix_R, a0, a1), 1),
        }
        for name, a0, a1 in acts_def
    ]
    corr = float(np.sum(mix_L * mix_R) / (math.sqrt(float(np.sum(mix_L ** 2) * np.sum(mix_R ** 2))) + 1e-12))
    pk_db = float(20.0 * math.log10(max(float(np.max(np.abs(pcm))), 1e-12)))
    rms_all = _rms_dbfs(mix_L, mix_R, 0.0, total_s)
    return {
        "title": "Gold in the Seam (More Than Perfect)",
        "style": "Finnish Symphonic Cello-Metal (Sibelius x Apocalyptica x Gary Moore x Kintsugi)",
        "wav_path": str(out_path),
        "duration_s": round(total_s, 2),
        "bpm": bpm,
        "peak_dbfs": round(pk_db, 2),
        "rms_dbfs": round(rms_all, 2),
        "crest_factor_db": round(pk_db - rms_all, 2),
        "stereo_correlation": round(corr, 3),
        "clipping_samples": int(np.sum(np.abs(pcm_i16) >= 32766)),
        "ensemble": {
            "cello": "Kael (Apocalyptica riffs & Sibelius solo)",
            "guitar": "Sable (Double-tracked metal rhythm & singing lead)",
            "vocals": "Vela (Wordless real-human urHASA Martin Nordic resonance)",
            "harp_bells_organ": "Lyra",
            "bass": "Orlov (Low-E thunder sub)",
            "drums": "Drummer #7 (survived the double-kick bridge!)",
        },
        "acts": act_stats,
        "semantic_blueprint_summary": bp_summary,
    }


def main() -> None:
    out_wav = THIS_DIR / "results" / "gold_in_the_seam_finnish_metal.wav"
    report = render_gold_in_the_seam(out_wav)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
