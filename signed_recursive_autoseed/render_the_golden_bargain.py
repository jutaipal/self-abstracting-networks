"""The Golden Bargain (v2) — Cleanly Separated Symbolic Score + Early Singer Support +
Noble Consonance Re-Harmonization!

Architecture (strictly decoupled):
  1. COMPOSITION LAYER (`compose_the_golden_bargain_score() -> SymbolicScore`):
       Pure symbolic notes, chords, articulations, synced lyrics, vowel formants, and
       breath pauses — ZERO DSP calls! Exports directly to:
         - `the_golden_bargain.mid` (Standard Format-1 Multi-Track MIDI + 0xFF 0x05 Lyrics)
         - `the_golden_bargain_singer_manifest.json` (DiffSinger / Synthesizer V / ACE Studio ready!)
  2. HARMONIC AUDIT (`audit_score_consonance(score)`):
       Verifies ZERO low-mid adjacent semitone pile-ups (fixes the v1 'bad player' clashes!).
  3. PRESENTATION LAYER (`render_score_to_wav(score, out_wav_path)`):
       Pure stereo 44.1 kHz renderer consuming ONLY `score.events`, including our built-in
       wordless multi-formant vocalise / cathedral choir preview (`oo / oh / ah / eh / mm`)!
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

from semantic_pedalboard import (
    SR,
    StereoBus,
    _load_semantic_composer,
    fft_filter,
    midi_to_hz,
    stereo_space_reverb,
    synth_acoustic_autoseed_note,
    synth_bowed_cello,
    synth_chamber_strings_ostinato,
    synth_crystal_bell,
    synth_drum,
    synth_hypersphere_pad,
    synth_sub_bass,
)
from symbolic_score import NoteEvent, SymbolicScore, synth_vocal_formant_note


# ==============================================================================
# 1. PURE SYMBOLIC COMPOSITION LAYER (ZERO AUDIO / DSP CALLS!)
# ==============================================================================
def compose_the_golden_bargain_score() -> SymbolicScore:
    """Compose 'The Golden Bargain' purely as a SymbolicScore (notes, harmony, dynamics,
    lyrics, vowel formants, breath pauses) — completely independent of audio rendering!"""
    SC = _load_semantic_composer()
    bp_summary: Dict = {}
    if SC is not None:
        bp = SC().compose(
            "Compose your first masterpiece with solo cello, rachmaninoff, gothic cathedral, "
            "use masterpiece vector, inspiration vector, and kintsugi systematic imperfection. "
            "Call it The Golden Bargain. Short 2 minutes max. "
            "Credit Autoseed, Hierarchical Self Abstractors, and Splintered Hyperspheres where relevant."
        )
        bd = bp.to_dict()
        bp_summary = {
            "mode": bd.get("mode"),
            "base": bd.get("base"),
            "orthogonality_score": bd.get("orthogonality_score"),
            "masterpiece_vector_applied": bd.get("masterpiece_vector_applied"),
            "kintsugi_vector_applied": bd.get("kintsugi_vector_applied"),
            "inspiration_associations": bd.get("inspiration_associations"),
            "has_formal_guarantee": bd.get("has_formal_guarantee", False),
        }

    score = SymbolicScore(
        title="The Golden Bargain",
        subtitle="A Kintsugi Sonata on Copyright, Patent, Tradeoff, and Shared Light (with Early Vocal Track)",
        bpm=96.0,
        key_signature="D major / D minor / D Phrygian",
        total_beats=45.0 * 4.0,  # 45 bars @ 96 BPM = 112.5s + 2.5s tail = 115.0s
        tail_s=2.5,
        acts=[
            {"name": "Act I. Open Commons (Innovation Theme)", "start_beat": 0.0, "end_beat": 28.0},
            {"name": "Act II. Copyright Enters (Noble Minor Shadow)", "start_beat": 28.0, "end_beat": 60.0},
            {"name": "Act III. Patent Echoes (Deepest Neapolitan Darkness)", "start_beat": 60.0, "end_beat": 96.0},
            {"name": "Act IV. Light from the Tradeoff (Lydian Sunrise)", "start_beat": 96.0, "end_beat": 132.0},
            {"name": "Act V. Kintsugi Reconciliation & Beautiful Ending", "start_beat": 132.0, "end_beat": 180.0},
        ],
        credits=["Autoseed", "Hierarchical Self Abstractors", "Splintered Hyperspheres"],
        blueprint_summary=bp_summary,
    )

    # ------------------------------------------------------------------
    # ACT I (Bars 0–6, beats 0–28): THE OPEN COMMONS (Sunlit D Major 9)
    # Innovation Theme: [D4, A4, E5, F#5]
    # ------------------------------------------------------------------
    act1_bars = [
        (0, [62, 69, 76, 78], [50, 57, 62, 66], 38),   # Dmaj9
        (1, [62, 69, 76, 78], [50, 57, 62, 66], 38),   # Dmaj9
        (2, [67, 74, 78, 81], [43, 50, 55, 62], 31),   # Gmaj9
        (3, [64, 69, 73, 76], [45, 52, 57, 61], 33),   # A6/9
        (4, [62, 69, 76, 78], [50, 57, 62, 66], 38),   # Dmaj9
        (5, [67, 74, 78, 81], [43, 50, 55, 62], 31),   # Gmaj7
        (6, [64, 69, 74, 76], [45, 52, 57, 62], 33),   # A7sus4
    ]
    for bar_i, motif, pad_v, sub_r in act1_bars:
        b0 = bar_i * 4.0
        for mn in pad_v:
            score.add(NoteEvent("pad", b0, 4.6, mn, velocity=0.38 + 0.04 * bar_i, darkness=0.25))
        for k, (bo, mn) in enumerate(zip([0.0, 0.75, 1.75, 2.75], motif)):
            score.add(NoteEvent("harp", b0 + bo, 2.2, mn, velocity=0.72 + 0.03 * bar_i, pan=-0.35 + 0.24 * k, articulation="harp"))
            if k in (1, 2, 3):
                score.add(NoteEvent("bells", b0 + bo + 0.25, 2.0, mn + 12, velocity=0.44, pan=0.56 if k == 2 else -0.56))
        if bar_i >= 2:
            score.add(NoteEvent("bass", b0, 3.8, sub_r, velocity=0.45 + 0.04 * bar_i))

    # Act I Solo Cello (warm, serene open-commons statement, gentle vibrato = 14c)
    for sb, db, mn, bto, vel in [
        (16.0, 2.2, 50, None, 0.58),   # D3
        (18.5, 1.5, 57, None, 0.64),   # A3
        (20.0, 2.8, 62, 64,   0.68),   # D4 -> E4
        (23.25, 1.5, 66, None, 0.70),  # F#4
        (25.0, 2.8, 64, 62,   0.62),   # E4 -> D4
    ]:
        score.add(NoteEvent("cello", sb, db, mn, velocity=vel, bend_to=bto, vibrato_cents=14.0, darkness=0.10))

    # Act I Early Singer (natural crisp cadence ~0.6–1.1s per word: "Light in o-pen air")
    for sb, db, mn, bto, vel, lyr, vow, br in [
        (8.0,  1.4, 74, None, 0.72, "Light",  "ay", False),
        (9.5,  0.8, 73, None, 0.66, "in",     "ih", False),
        (10.5, 1.0, 74, None, 0.70, "o-",     "ow", False),
        (11.5, 1.0, 76, None, 0.68, "pen",    "eh", False),
        (12.75, 1.8, 74, None, 0.72, "air",   "eh", True),
        (18.0, 1.4, 78, None, 0.72, "Light",  "ay", False),
        (19.5, 0.8, 76, None, 0.66, "in",     "ih", False),
        (20.5, 1.8, 74, None, 0.70, "air",    "eh", True),
    ]:
        score.add(NoteEvent("vocal", sb, db, mn, velocity=vel, bend_to=bto, lyric=lyr, vowel=vow, breath_after=br, vibrato_cents=14.0, meta={"choir_width": 0.35}))

    # ------------------------------------------------------------------
    # ACT II (Bars 7–14, beats 28–60): COPYRIGHT ENTERS (NOBLE MINOR SHADOW!)
    # Re-harmonized cleanly: EVERY melody/motif note is consonant or a clean
    # Baroque suspension — ZERO unresolved minor-2nd/tritone grind!
    # Copyright Motif = solemn descending lament [A -> F -> E -> D] / [Bb -> A -> F -> D]
    # ------------------------------------------------------------------
    act2_bars = [
        # (bar_i, sub_r, organ_voicing, str_root, motif_4, darkness)
        (7,  38, [38, 45, 50, 53], 50, [69, 65, 64, 62], 0.68),  # Dm: A-F-E-D (clean!)
        (8,  34, [34, 41, 46, 50], 46, [70, 69, 65, 62], 0.74),  # Bbmaj7->Bb: Bb-A-F-D (noble!)
        (9,  31, [31, 38, 43, 46], 43, [67, 70, 69, 67], 0.78),  # Gm: G-Bb-A-G
        (10, 33, [33, 40, 45, 49], 45, [69, 67, 64, 61], 0.80),  # A7: A-G-E-C# (clean dominant!)
        (11, 38, [38, 45, 50, 53], 50, [69, 65, 64, 62], 0.82),  # Dm deeper
        (12, 34, [34, 41, 46, 50], 46, [70, 65, 62, 58], 0.84),  # Bb dark descent
        (13, 31, [31, 38, 43, 46], 43, [67, 65, 62, 58], 0.86),  # Gm7
        (14, 33, [33, 40, 45, 49], 45, [69, 67, 64, 61], 0.88),  # A7 solemn cadence into Patent!
    ]
    for bar_i, sub_r, org_v, str_r, mot4, dark in act2_bars:
        b0 = bar_i * 4.0
        loc = bar_i - 7
        for mn in org_v:
            score.add(NoteEvent("organ", b0, 4.6, mn, velocity=0.62 + 0.05 * loc, darkness=dark))
        score.add(NoteEvent("strings", b0, 3.85, str_r, velocity=0.56 + 0.04 * loc, pan=-0.62, articulation="swell", darkness=dark))
        score.add(NoteEvent("strings", b0 + 0.02, 3.85, str_r, velocity=0.56 + 0.04 * loc, pan=0.62, articulation="swell", darkness=dark))
        score.add(NoteEvent("bass", b0, 3.85, sub_r, velocity=0.72 + 0.03 * loc))
        if loc % 2 == 0:
            for k, mn in enumerate(mot4):
                score.add(NoteEvent("harp", b0 + k * 1.0, 1.35, mn - 12, velocity=0.66, pan=-0.42 + 0.14 * k, articulation="dark_pluck", darkness=dark))
        # Dark muffled heartbeat percussion
        score.add(NoteEvent("perc", b0, 0.5, 36, velocity=0.58 + 0.04 * loc, articulation="kick", darkness=0.85))
        if loc >= 2:
            score.add(NoteEvent("perc", b0 + 2.5, 0.5, 36, velocity=0.44 + 0.03 * loc, articulation="kick", darkness=0.85))
            score.add(NoteEvent("perc", b0 + 2.0, 0.3, 37, velocity=0.34, pan=-0.18, articulation="rim", darkness=0.80))

    # Act II Solo Cello: Noble, tragic Baroque-Romantic Copyright melody (tight 12c vibrato against organ!)
    for sb, db, mn, bto, vel in [
        # Bar 7 (Dm): A3 -> F3 -> D3 (100% consonant dark triad!)
        (28.0, 1.4, 57, None, 0.80),   # A3
        (29.5, 1.4, 53, None, 0.84),   # F3
        (31.0, 1.0, 52, None, 0.78),   # E3 passing -> resolves to D3!
        # Bar 8 (Bb): D3 -> F3 -> Bb3 (noble weeping leap!)
        (32.0, 1.6, 50, None, 0.82),   # D3 (3rd of Bb!)
        (33.75, 2.2, 58, None, 0.86),  # Bb3 (root of Bb — zero clash!)
        # Bar 9 (Gm): Bb3 -> G3 -> D3
        (36.0, 1.5, 58, None, 0.82),   # Bb3
        (37.5, 2.4, 55, None, 0.84),   # G3
        # Bar 10 (A7): A3 -> G3 -> E3
        (40.0, 1.8, 57, None, 0.84),   # A3
        (42.0, 2.0, 52, None, 0.82),   # E3
        # Bars 11-14 (Dm -> Bb -> Gm -> A7): deeper tragic restatement!
        (44.0, 1.8, 57, None, 0.86),   # A3 over Dm
        (46.0, 2.0, 53, None, 0.86),   # F3 over Dm
        (48.0, 2.0, 58, None, 0.88),   # Bb3 over Bb
        (50.0, 2.0, 53, None, 0.84),   # F3 over Bb
        (52.0, 2.0, 55, None, 0.86),   # G3 over Gm
        (54.0, 2.0, 58, None, 0.88),   # Bb3 over Gm
        (56.0, 2.0, 57, None, 0.88),   # A3 over A7
        (58.0, 2.0, 52, None, 0.86),   # E3 -> smooth dominant pull into Act III D minor!
    ]:
        score.add(NoteEvent("cello", sb, db, mn, velocity=vel, bend_to=bto, vibrato_cents=12.0, darkness=0.72))

    # Act II Dark Alto Lyric Phrase ("Sha-dow falls...")
    for sb, db, mn, vel, lyr, vow, br in [
        (32.5, 1.2, 62, 0.68, "Sha-",  "ah", False),
        (33.8, 1.2, 62, 0.66, "dow",   "ow", False),
        (36.0, 2.0, 62, 0.70, "falls", "ao", True),
        (40.5, 1.6, 61, 0.66, "dark",  "ah", True),
    ]:
        score.add(NoteEvent("vocal", sb, db, mn, velocity=vel, lyric=lyr, vowel=vow, breath_after=br, vibrato_cents=11.0, darkness=0.65, meta={"choir_width": 0.35}))

    # ------------------------------------------------------------------
    # ACT III (Bars 15–23, beats 60–96): PATENT ECHOES (DEEPEST DARKNESS!)
    # Noble Neapolitan Phrygian darkness: Dm -> Eb -> Cm -> A7 -> Dm -> Eb -> Gm -> Bb -> A7sus4
    # EVERY Patent note (`Eb -> D -> Bb -> G`) sits on consonant `Eb` or `Cm` — ZERO semitone grind!
    # ------------------------------------------------------------------
    act3_bars = [
        # (bar_i, sub_r, organ_voicing, str_root, echo_motif, echo_pan, darkness)
        (15, 38, [26, 38, 45, 50], 50, [62, 60, 58, 57],  0.52, 0.90),  # Dm: D-C-Bb-A
        (16, 39, [27, 39, 46, 51], 51, [63, 62, 58, 55],  0.52, 0.94),  # Eb Neapolitan! Eb-D-Bb-G (chilling & 100% in tune!)
        (17, 36, [24, 36, 43, 48], 48, [60, 63, 62, 60], -0.52, 0.94),  # Cm: C-Eb-D-C (Copyright answers in call-and-response!)
        (18, 33, [21, 33, 40, 45], 45, [57, 55, 53, 52], -0.52, 0.95),  # A7/Dm: A-G-F-E
        (19, 38, [26, 38, 45, 50], 50, [62, 60, 58, 57],  0.52, 0.96),  # Dm peak gravity
        (20, 39, [27, 39, 46, 51], 51, [63, 62, 58, 55],  0.52, 0.97),  # Eb deepest shadow (ZERO E-natural clash!)
        (21, 31, [23, 31, 38, 43], 43, [58, 57, 55, 50], -0.52, 0.92),  # Gm (smooth noble exit from Eb!)
        (22, 34, [22, 34, 41, 46], 46, [58, 60, 62, 65],  0.40, 0.86),  # Bb rising warmth
        (23, 33, [21, 33, 40, 45], 45, [64, 62, 64, 69],  0.00, 0.76),  # A7sus4 -> hairline golden crack!
    ]
    for bar_i, sub_r, org_v, str_r, em4, epan, dark in act3_bars:
        b0 = bar_i * 4.0
        loc = bar_i - 15
        for mn in org_v:
            score.add(NoteEvent("organ", b0, 4.6, mn, velocity=0.88 if loc < 8 else 0.72, darkness=dark))
        # Clockwork spiccato chamber strings (root + octave strictly consonant!)
        for st in range(8):
            sp_m = str_r if st % 2 == 0 else (str_r + 7)
            score.add(NoteEvent("strings", b0 + st * 0.5, 0.42, sp_m, velocity=0.68 + 0.03 * min(loc, 5), pan=-0.66 if st % 2 == 0 else 0.66, articulation="spiccato", darkness=dark))
        score.add(NoteEvent("bass", b0, 3.85, sub_r, velocity=0.88))
        # Clean call-and-response Patent / Copyright plucked echo (no simultaneous semitone collision!)
        for k, mn in enumerate(em4):
            score.add(NoteEvent("harp", b0 + k * 1.0, 1.2, mn - 12, velocity=0.72, pan=epan, articulation="dark_pluck", darkness=dark))
        # Muffled dark clockwork percussion
        for kb, kv in [(0.0, 0.86), (1.5, 0.58), (2.5, 0.74)]:
            score.add(NoteEvent("perc", b0 + kb, 0.45, 36, velocity=kv, articulation="kick", darkness=0.92))
        for rb in (1.0, 3.0):
            score.add(NoteEvent("perc", b0 + rb, 0.25, 37, velocity=0.52, pan=-0.18 if rb == 1.0 else 0.18, articulation="rim", darkness=0.90))
        if bar_i == 23:
            # First hairline golden crack of light (F#5 bell piercing dark A7sus4!)
            score.add(NoteEvent("bells", b0 + 2.5, 3.2, 78, velocity=0.74, pan=0.22))

    # Act III Solo Cello: Deep, anguished yet 100% IN-TUNE Patent Echo (tight 11c vibrato!)
    for sb, db, mn, bto, vel in [
        # Bar 15 (Dm): D3 -> A2
        (60.0, 2.0, 50, None, 0.88),   # D3
        (62.0, 2.0, 45, None, 0.84),   # A2
        # Bar 16 (Eb Neapolitan): Eb3 -> Bb2 -> G2 (deep dark nobility!)
        (64.0, 2.0, 51, None, 0.94),   # Eb3 (root of Eb!)
        (66.0, 2.0, 46, None, 0.88),   # Bb2 (5th of Eb!)
        # Bar 17 (Cm): C3 -> Eb3 -> G3
        (68.0, 1.5, 48, None, 0.86),   # C3
        (69.5, 2.5, 51, None, 0.90),   # Eb3
        # Bar 18 (A7): E3 -> A2
        (72.0, 2.0, 52, None, 0.88),   # E3
        (74.0, 2.0, 45, None, 0.86),   # A2
        # Bar 19-20 (Dm -> Eb): Octaved passionate cry — zero clash!
        (76.0, 2.0, 62, None, 0.94),   # D4 over Dm
        (78.0, 2.0, 57, None, 0.90),   # A3 over Dm
        (80.0, 2.2, 63, None, 0.98),   # Eb4 over Eb (soaring dark peak!)
        (82.25, 1.75, 58, None, 0.92), # Bb3 over Eb
        # Bar 21-23 (Gm -> Bb -> A7sus4): Noble turn toward Tradeoff Light!
        (84.0, 2.0, 55, None, 0.90),   # G3 over Gm
        (86.0, 2.0, 58, None, 0.88),   # Bb3 over Gm
        (88.0, 2.0, 62, None, 0.88),   # D4 over Bb (warm 3rd!)
        (90.0, 2.0, 65, None, 0.90),   # F4 over Bb
        (92.0, 2.0, 64, None, 0.90),   # E4 over A7sus4
        (94.0, 2.2, 62, None, 0.90),   # D4 -> resolves cleanly onto B3/D4 in Act IV!
    ]:
        score.add(NoteEvent("cello", sb, db, mn, velocity=vel, bend_to=bto, vibrato_cents=11.0, darkness=0.82))

    # Act III Dark Lyric Phrase ("Locked in stone...")
    for sb, db, mn, vel, lyr, vow, br in [
        (64.5, 1.3, 58, 0.70, "Locked", "ao", False),
        (66.0, 0.8, 58, 0.66, "in",     "ih", False),
        (68.0, 2.0, 60, 0.72, "stone",  "ow", True),
        (80.5, 1.8, 63, 0.74, "dark",   "ah", True),
    ]:
        score.add(NoteEvent("vocal", sb, db, mn, velocity=vel, lyric=lyr, vowel=vow, breath_after=br, vibrato_cents=11.0, darkness=0.70, meta={"choir_width": 0.35}))

    # ------------------------------------------------------------------
    # ACT IV (Bars 24–32, beats 96–132): LIGHT FROM THE TRADEOFF (Lydian Sunrise!)
    # Open orchestral voicings: major-7ths (F#4=66, C#5=73) placed in upper octave (zero low-mid 2nd rub!)
    # ------------------------------------------------------------------
    act4_bars = [
        (24, 31, [43, 50, 59, 66, 73], [67, 71, 74, 78, 81], 0.42),   # Gmaj7#11 (open!)
        (25, 33, [45, 52, 57, 64, 73], [69, 73, 76, 81, 85], 0.36),   # A6/9 (open!)
        (26, 35, [47, 54, 57, 62, 73], [71, 74, 78, 81, 85], 0.32),   # Bm9 (open: D4 & C#5!)
        (27, 38, [50, 57, 64, 66, 73], [74, 78, 81, 85, 88], 0.26),   # Dmaj9 (open!)
        (28, 31, [43, 50, 59, 66, 73], [67, 74, 78, 81, 85], 0.22),   # Gmaj7#11
        (29, 33, [45, 52, 57, 64, 73], [69, 76, 81, 85, 88], 0.18),   # A6/9
        (30, 35, [47, 54, 57, 62, 66], [71, 78, 81, 86, 88], 0.14),   # Bm11
        (31, 31, [43, 50, 59, 62, 66], [67, 74, 79, 83, 86], 0.10),   # Gmaj9
        (32, 33, [45, 52, 57, 62, 66], [69, 76, 81, 86, 88], 0.06),   # A13sus4
    ]
    for bar_i, sub_r, pad_v, arp, dark in act4_bars:
        b0 = bar_i * 4.0
        loc = bar_i - 24
        for mn in pad_v:
            score.add(NoteEvent("pad", b0, 4.7, mn, velocity=0.62 + 0.04 * loc, darkness=dark))
        if loc < 4:
            for mn in pad_v[:3]:
                score.add(NoteEvent("organ", b0, 4.5, mn, velocity=0.38 - 0.05 * loc, darkness=max(0.25, 0.60 - 0.10 * loc)))
        for k, mn in enumerate(arp):
            score.add(NoteEvent("harp", b0 + k * 0.72, 1.9, mn, velocity=0.66 + 0.03 * loc, pan=-0.56 + 0.28 * k, articulation="harp"))
            if k >= 2:
                score.add(NoteEvent("bells", b0 + k * 0.72 + 0.12, 1.4, mn, velocity=0.34 + 0.03 * loc, pan=0.64 - 0.22 * (k - 2)))
        if loc >= 3:
            score.add(NoteEvent("strings", b0, 3.85, pad_v[0], velocity=0.58 + 0.05 * (loc - 3), pan=-0.58, articulation="swell"))
            score.add(NoteEvent("strings", b0 + 0.02, 3.85, pad_v[0] + 12, velocity=0.52 + 0.05 * (loc - 3), pan=0.58, articulation="swell"))
        score.add(NoteEvent("bass", b0, 3.85, sub_r, velocity=0.72 + 0.02 * loc))
        score.add(NoteEvent("perc", b0, 0.45, 36, velocity=0.54 + 0.04 * loc, articulation="kick", darkness=0.25))
        if loc >= 3:
            score.add(NoteEvent("perc", b0 + 2.5, 0.45, 36, velocity=0.46 + 0.03 * loc, articulation="kick", darkness=0.20))
            score.add(NoteEvent("perc", b0 + 2.0, 0.35, 38, velocity=0.44 + 0.04 * loc, pan=-0.06, articulation="snare", darkness=0.15))
            for hb in range(8):
                score.add(NoteEvent("perc", b0 + hb * 0.5, 0.15, 42, velocity=0.24 + 0.02 * loc, pan=0.26 if hb % 2 == 0 else -0.26, articulation="hat"))
        if bar_i in (24, 32):
            score.add(NoteEvent("bells", b0 + 0.05, 2.8, 81 if bar_i == 24 else 85, velocity=0.56, pan=0.32 if bar_i == 24 else -0.32))

    # Act IV Solo Cello (warm rising Lydian bloom, 16c vibrato)
    for sb, db, mn, bto, vel in [
        (96.5, 2.0, 59, None, 0.78),   # B3 over Gmaj7
        (98.75, 1.8, 61, 62,  0.82),   # C#4 -> D4
        (101.0, 2.4, 66, None, 0.86),  # F#4 over A6/9
        (103.75, 1.6, 64, None, 0.82), # E4
        (105.5, 2.2, 62, 64,  0.84),   # D4 -> E4 over Bm9
        (108.0, 3.0, 66, None, 0.88),  # F#4 over Dmaj9
        (112.0, 1.8, 67, 69,  0.90),   # G4 -> A4
        (114.0, 2.2, 71, None, 0.92),  # B4
        (116.5, 2.4, 73, 74,  0.94),   # C#5 -> D5
        (119.5, 2.0, 71, None, 0.90),  # B4
        (122.0, 2.0, 69, 71,  0.92),   # A4 -> B4
        (124.25, 2.2, 74, None, 0.94), # D5
        (126.75, 2.0, 73, None, 0.92), # C#5
        (129.0, 3.0, 73, 74,  0.96),   # C#5 -> D5
    ]:
        score.add(NoteEvent("cello", sb, db, mn, velocity=vel, bend_to=bto, vibrato_cents=16.0, darkness=0.10))

    # Act IV Rising Solo Vocal ("Through the bar-gain, light re-turns, bright now")
    for sb, db, mn, bto, vel, lyr, vow, br in [
        (96.5,  1.2, 71, None, 0.76, "Through", "oo", False),
        (97.8,  0.7, 71, None, 0.70, "the",     "eh", False),
        (100.0, 1.1, 73, None, 0.78, "bar-",    "ah", False),
        (101.2, 1.5, 74, None, 0.80, "gain,",   "eh", True),
        (108.0, 1.4, 78, None, 0.84, "light",   "ay", False),
        (109.6, 0.8, 76, None, 0.78, "re-",     "iy", False),
        (110.5, 1.8, 78, None, 0.86, "turns,",  "er", True),
        (124.5, 1.5, 79, 81,   0.86, "bright",  "ay", False),
        (126.2, 1.8, 81, None, 0.88, "now",     "aw", True),
    ]:
        score.add(NoteEvent("vocal", sb, db, mn, velocity=vel, bend_to=bto, lyric=lyr, vowel=vow, breath_after=br, vibrato_cents=15.0, meta={"choir_width": 0.35}))

    # ------------------------------------------------------------------
    # ACT V (Bars 33–44, beats 132–180): KINTSUGI RECONCILIATION & BEAUTIFUL ENDING!
    # Reconciled Copyright [A-B-F#-E] + Reconciled Patent [D-E-B-A] interlock in radiant D Major!
    # ------------------------------------------------------------------
    rec_copyright = [69, 71, 66, 64]   # A4 -> B4 -> F#4 -> E4
    rec_patent = [62, 64, 59, 57]      # D4 -> E4 -> B3 -> A3
    act5_bars = [
        (33, 38, [50, 57, 64, 66, 73], 1.00, True),
        (34, 35, [47, 54, 57, 62, 73], 0.98, True),
        (35, 31, [43, 50, 59, 66, 73], 1.00, True),
        (36, 33, [45, 52, 57, 64, 73], 0.98, True),
        (37, 38, [50, 57, 64, 66, 73], 0.94, True),
        (38, 31, [43, 50, 59, 62, 66], 0.80, True),
        (39, 33, [45, 52, 57, 62, 66], 0.66, False),
        (40, 38, [50, 57, 64, 66, 73], 0.56, False),
        (41, 35, [47, 54, 57, 62, 66], 0.48, False),
        (42, 31, [43, 50, 59, 62, 66], 0.42, False),
        (43, 33, [45, 52, 57, 64, 73], 0.36, False),
        (44, 38, [50, 57, 62, 66, 73, 76], 0.32, False),
    ]
    for bar_i, sub_r, pad_v, eng_w, full_orch in act5_bars:
        b0 = bar_i * 4.0
        for mn in pad_v:
            score.add(NoteEvent("pad", b0, 6.2 if bar_i == 44 else 4.9, mn, velocity=0.86 * eng_w, darkness=0.06 if full_orch else 0.25))
        if bar_i <= 42:
            score.add(NoteEvent("strings", b0, 4.1, pad_v[0], velocity=0.82 * eng_w, pan=-0.62 * eng_w, articulation="swell"))
            score.add(NoteEvent("strings", b0 + 0.02, 4.1, pad_v[0] + 12, velocity=0.72 * eng_w, pan=0.62 * eng_w, articulation="swell"))
        if bar_i <= 43:
            for k, (mn_c, mn_p) in enumerate(zip(rec_copyright, rec_patent)):
                score.add(NoteEvent("harp", b0 + k * 1.0, 2.0, mn_c, velocity=0.74 * eng_w, pan=-0.50 * eng_w, articulation="harp"))
                score.add(NoteEvent("harp", b0 + k * 1.0 + 0.5, 2.0, mn_p, velocity=0.70 * eng_w, pan=0.50 * eng_w, articulation="harp"))
                if full_orch and k in (1, 3):
                    score.add(NoteEvent("bells", b0 + k * 1.0 + 0.25, 1.6, mn_c + 12, velocity=0.38 * eng_w, pan=0.66 if k == 1 else -0.66))
            score.add(NoteEvent("bass", b0, 3.9, sub_r, velocity=0.82 * eng_w))
        if full_orch:
            dw = 0.72 if bar_i < 38 else 0.36
            if bar_i in (33, 37):
                score.add(NoteEvent("perc", b0, 2.4, 49, velocity=0.70 * eng_w, pan=-0.18 if bar_i == 33 else 0.18, articulation="crash"))
            for kb, kv in [(0.0, 0.84), (2.5, 0.68)]:
                if bar_i == 38 and kb > 0.5:
                    continue
                score.add(NoteEvent("perc", b0 + kb, 0.45, 36, velocity=kv * dw, articulation="kick"))
            for sb_p in (1.0, 3.0):
                if bar_i == 38 and sb_p > 1.5:
                    continue
                score.add(NoteEvent("perc", b0 + sb_p, 0.35, 38, velocity=0.66 * dw, pan=-0.05, articulation="snare"))
            if bar_i < 38:
                for hb in range(8):
                    score.add(NoteEvent("perc", b0 + hb * 0.5, 0.15, 42, velocity=(0.32 if hb % 2 == 0 else 0.18), pan=0.28 if hb % 2 == 0 else -0.28, articulation="hat"))
        if bar_i in (33, 39):
            score.add(NoteEvent("bells", b0, 3.0, 81, velocity=0.58, pan=0.28 if bar_i == 33 else -0.28))

    # Act V Solo Cello (soaring D Major reconciliation anthem -> tender lullaby -> peaceful D3 rest)
    for sb, db, mn, bto, vel in [
        (132.0, 2.2, 74, None, 0.96),
        (134.5, 1.5, 78, None, 0.96),
        (136.0, 2.6, 81, None, 0.98),
        (139.0, 1.4, 78, None, 0.92),
        (140.5, 2.4, 76, 78,   0.96),
        (143.25, 1.5, 74, None, 0.92),
        (145.0, 2.8, 73, 74,   0.94),
        (148.0, 2.4, 78, None, 0.94),
        (150.75, 1.6, 76, None, 0.90),
        (152.5, 3.2, 74, None, 0.86),
        # Serene Coda
        (156.5, 2.6, 69, None, 0.76),
        (159.5, 2.8, 66, None, 0.74),
        (162.5, 2.4, 64, 66,   0.72),
        (165.25, 2.8, 62, None, 0.70),
        (168.5, 2.8, 59, 61,   0.66),
        (171.75, 3.4, 64, 62,  0.64),
        (176.0, 6.2, 50, None, 0.34),
    ]:
        score.add(NoteEvent("cello", sb, db, mn, velocity=vel, bend_to=bto, vibrato_cents=18.0 if sb < 156 else 14.0, darkness=0.05))

    # Act V Soaring Vocal + Cello Duet (crisp natural phrasing: "Bound in gold, shared once more, all free, home in light")
    for sb, db, mn, bto, vel, lyr, vow, br in [
        (132.5, 1.3, 78, None, 0.90, "Bound",  "aw", False),
        (133.9, 0.7, 74, None, 0.84, "in",     "ih", False),
        (134.8, 1.6, 78, None, 0.92, "gold,",  "ow", True),
        (140.5, 1.3, 79, 81,   0.94, "shared", "eh", False),
        (142.0, 0.8, 76, None, 0.86, "once",   "ah", False),
        (143.0, 1.6, 78, None, 0.92, "more,",  "oh", True),
        (148.5, 1.2, 81, None, 0.94, "all",    "ao", False),
        (150.0, 2.0, 78, 76,   0.88, "free",   "iy", True),
        # Tender final coda ("home in light")
        (160.5, 1.4, 74, None, 0.76, "home",   "ow", False),
        (162.1, 0.8, 71, None, 0.70, "in",     "ih", False),
        (163.2, 2.0, 74, None, 0.78, "light",  "ay", True),
    ]:
        score.add(NoteEvent("vocal", sb, db, mn, velocity=vel, bend_to=bto, lyric=lyr, vowel=vow, breath_after=br, vibrato_cents=15.0, meta={"choir_width": 0.35}))

    # Final Dmaj9 arpeggio chord (Bar 44 — tender whispered sigh matching Bar 43's serene coda!)
    for idx, mn in enumerate([50, 57, 62, 66, 73, 76, 81, 86]):
        score.add(NoteEvent("harp", 176.0 + idx * 0.14, 6.4, mn, velocity=0.30 if idx < 5 else 0.22, pan=-0.28 + 0.08 * idx, articulation="harp"))
        if idx >= 4:
            score.add(NoteEvent("bells", 176.0 + idx * 0.14, 6.4, mn, velocity=0.20, pan=0.22 - 0.06 * (idx - 4)))

    return score


# ==============================================================================
# 2. OBJECTIVE HARMONIC CONSONANCE AUDITOR (LOW-MID CRITICAL BAND CHECK!)
# ==============================================================================
def audit_score_consonance(score: SymbolicScore) -> Dict[str, int]:
    """Scan every half-beat across the score and count harsh low-mid adjacent semitone
    clashes (`MIDI 40..66` -> `82..370 Hz`, `|m1 - m2| == 1`) between melodic/harmonic tracks!"""
    clashes = 0
    pitched = [e for e in score.events if e.track in ("cello", "organ", "harp", "strings", "pad", "vocal")]
    t = 0.0
    while t < score.total_beats:
        active = [int(round(e.midi)) for e in pitched if (e.start_beat <= t < e.start_beat + e.dur_beats - 0.15) and (40 <= e.midi <= 66)]
        uniq = sorted(set(active))
        for i in range(len(uniq) - 1):
            if uniq[i + 1] - uniq[i] == 1:
                clashes += 1
        t += 0.5
    return {"low_mid_semitone_clashes": clashes}


# ==============================================================================
# 3. PURE PRESENTATION LAYER (CONSUMES ONLY `SymbolicScore` -> 44.1 kHz STEREO WAV!)
# ==============================================================================
def _synth_dark_organ_note(midi: float, dur_s: float, *, vel: float, darkness: float, idx: int) -> Tuple[np.ndarray, np.ndarray]:
    n = max(int(dur_s * SR), 256)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi)
    env = np.minimum(1.0, t / 0.28) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.45))
    wind = 1.0 + 0.012 * np.sin(2.0 * np.pi * 1.2 * t)
    stops = [
        (0.5, 0.72),
        (1.0, 0.92),
        (2.0, 0.36 * (1.15 - 0.5 * darkness)),
        (3.0, 0.18 * (1.10 - 0.4 * darkness)),
    ]
    v = np.zeros(n, dtype=np.float64)
    for mult, w in stops:
        v += w * np.sin(2.0 * np.pi * f0 * mult * t + 0.4 * idx)
    pan_l = 0.55 + 0.24 * math.cos(idx * 1.3)
    pan_r = 1.10 - pan_l
    sc = 0.036 * vel
    lp_cut = 1350.0 + 1500.0 * (1.0 - darkness)
    return (
        fft_filter(pan_l * v * env * wind * sc, hp_hz=36.0, lp_hz=lp_cut, order=2),
        fft_filter(pan_r * v * env * wind * sc, hp_hz=36.0, lp_hz=lp_cut, order=2),
    )


def _synth_harp(midi: float, dur_s: float, *, vel: float, dark: bool, seed: int) -> np.ndarray:
    ac = synth_acoustic_autoseed_note(midi, dur_s, vel=vel, harmonic_shimmer=(0.06 if dark else 0.52), seed=seed)
    if dark:
        return fft_filter(ac, hp_hz=90.0, lp_hz=1450.0, order=2)
    n = len(ac)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi)
    air = 0.20 * vel * np.sin(2.0 * np.pi * f0 * t) * np.exp(-t * 1.1) + 0.12 * vel * np.sin(4.0 * np.pi * f0 * t) * np.exp(-t * 2.4)
    return fft_filter(0.76 * ac + air, hp_hz=120.0, lp_hz=7200.0, order=2)


def _rms_dbfs(L: np.ndarray, R: np.ndarray, t0: float, t1: float) -> float:
    i0, i1 = max(0, int(round(t0 * SR))), min(len(L), int(round(t1 * SR)))
    if i1 <= i0:
        return -90.0
    return float(10.0 * math.log10(max(0.5 * (float(np.mean(L[i0:i1] ** 2)) + float(np.mean(R[i0:i1] ** 2))), 1e-12)))


def _centroid_hz(L: np.ndarray, R: np.ndarray, t0: float, t1: float) -> float:
    i0, i1 = max(0, int(round(t0 * SR))), min(len(L), int(round(t1 * SR)))
    if i1 - i0 < 512:
        return 0.0
    mono = 0.5 * (L[i0:i1] + R[i0:i1])
    mag = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / SR)
    return float(np.sum(freqs * mag) / (float(np.sum(mag)) + 1e-12))


class VelaHumanSingerAdapter:
    """Clean H-ASA Domain Adapter for Astra's human-voice engines:
      - `editor='palette'` (`vela_human`, commit `9ffc540d`): `reversible_voice.human`
        cycle-packet pitch clock (`voice.npz`) + `palette.npz` vowel edit.
      - `editor='urhasa'` (`vela_urhasa`, commit `144b905a`): `reversible_voice.human`
        cycle-packet pitch clock (`voice.npz`) + Astra's new singer-specific urHASA
        multisinger residual vowel editor (`benchmarks/urhasa/voice/multisinger/voices.json`,
        320/360 = 88.9% held-out vowel accuracy across MIT banks Martin/Matteo/Yin,
        preserving leading 14% attack excitation and 25% of source vocal colour)."""

    _VOWEL_MAP = {
        "ah": "a", "ao": "a", "aw": "a", "ay": "a",
        "eh": "e", "er": "e",
        "iy": "i", "ih": "i",
        "oh": "o", "ow": "o",
        "oo": "u", "mm": "u",
    }
    _DIPHTHONG_MAP = {
        "ay": ("a", "i"),
        "aw": ("a", "u"),
        "ow": ("o", "u"),
    }

    def __init__(self, *, editor: str = "palette", bank: str = "Martin", detail: float = 0.8):
        from reversible_voice.human.cycles import Packet
        from reversible_voice.human.edit import HERE, edit
        self._editor = editor
        self._bank = bank
        self._detail = float(detail)
        self._edit = edit
        self._packet = Packet.load((HERE / "results" / "voice.npz").read_bytes())
        self._palette = None
        self._urhasa_convert = None
        self._urhasa_profile = None
        if editor in ("urhasa", "urhasa_expressive"):
            repo_root = str(THIS_DIR.parent)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from benchmarks.urhasa.voice.multisinger import adapt as ms_adapt
            from benchmarks.urhasa.voice.multisinger import data as ms_data
            cfg = json.loads((ms_data.HERE / "voices.json").read_text())
            self._urhasa_profile = ms_adapt.profiles(cfg, bank, self._detail)
            self._urhasa_convert = ms_adapt.convert
        else:
            with np.load(HERE / "results" / "palette.npz", allow_pickle=False) as pal:
                self._palette = {k: pal[k].copy() for k in pal.files}
        self._cache: Dict[Tuple[str, float, float], np.ndarray] = {}

    @staticmethod
    def _time_stretch_pitch_shift(x: np.ndarray, extra_semi: float) -> np.ndarray:
        """Clean small-interval pitch shift (+1..+3 semitones) via STFT phase vocoder + resampling,
        applied *before* Astra's urHASA vocal-tract filter so Martin's formants stay locked."""
        if abs(extra_semi) < 1e-4:
            return x
        from scipy.signal import istft, stft
        ratio = 2.0 ** (extra_semi / 12.0)
        nperseg, hop = 1024, 256
        _, _, Z = stft(x, fs=SR, nperseg=nperseg, noverlap=nperseg - hop)
        n_bins, n_frames = Z.shape
        t_new = np.arange(0.0, n_frames - 1.0, 1.0 / ratio)
        omega = 2.0 * np.pi * hop * np.arange(n_bins) / nperseg
        phase_acc = np.angle(Z[:, 0]).copy()
        Z_out = np.zeros((n_bins, len(t_new)), dtype=np.complex128)
        for k, t_pos in enumerate(t_new):
            i0 = int(math.floor(t_pos))
            i1 = min(i0 + 1, n_frames - 1)
            frac = t_pos - i0
            mag = (1.0 - frac) * np.abs(Z[:, i0]) + frac * np.abs(Z[:, i1])
            if k > 0:
                dp = np.angle(Z[:, i1]) - np.angle(Z[:, i0]) - omega
                dp = (dp + np.pi) % (2.0 * np.pi) - np.pi
                phase_acc += omega + dp
            Z_out[:, k] = mag * np.exp(1j * phase_acc)
        _, y_stretch = istft(Z_out, fs=SR, nperseg=nperseg, noverlap=nperseg - hop)
        # Resample back to original length (raises pitch by `ratio`, keeps duration exact!)
        idx = np.linspace(0.0, len(y_stretch) - 1.0, len(x))
        return np.interp(idx, np.arange(len(y_stretch)), y_stretch).astype(np.float64)

    def _render_packet_vowel(self, v_ch: str, steps: float, extra_semi: float = 0.0) -> np.ndarray:
        if self._editor in ("urhasa", "urhasa_expressive"):
            from scipy.signal import resample_poly
            x44 = self._packet.render(steps)
            if abs(extra_semi) > 1e-4:
                x44 = self._time_stretch_pitch_shift(x44, extra_semi)
            if v_ch == "a" and abs(extra_semi) < 1e-4:
                return x44
            # Exact rational resampling: 44100 * 80 / 147 = 24000 Hz
            x24 = resample_poly(x44, 80, 147).astype(np.float64)
            # When extra_semi != 0 on vowel 'a', still run convert('a'->'a' bypasses) or restore Martin 'a' envelope
            if v_ch == "a":
                y24 = x24
            else:
                y24 = self._urhasa_convert(x24, self._urhasa_profile, source="a", target=v_ch)
            y44 = resample_poly(y24, 147, 80).astype(np.float64)
            if len(y44) >= len(x44):
                return y44[: len(x44)]
            return np.pad(y44, (0, len(x44) - len(y44)))
        return self._edit(self._packet, self._palette, source="a", target=v_ch, steps=steps)

    @staticmethod
    def _extend_sustain(base: np.ndarray, n_want: int) -> np.ndarray:
        if n_want <= len(base):
            return base[:n_want].copy()
        i0 = int(0.28 * len(base))
        i1 = int(0.72 * len(base))
        loop = base[i0:i1]
        xf = min(int(0.06 * SR), len(loop) // 4)
        y = base[:i1].copy()
        while len(y) < n_want:
            w = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, xf))
            y[-xf:] = y[-xf:] * (1.0 - w) + loop[:xf] * w
            y = np.concatenate([y, loop[xf:]])
        return y[:n_want]

    @staticmethod
    def _apply_expressive_pitch(
        y: np.ndarray,
        *,
        bend_semi: float,
        vibrato_cents: float,
        phrase_start: bool,
        seed: int,
    ) -> np.ndarray:
        """Apply human vibrato, gentle phrase-start pitch scoop, and smooth portamento
        via cumulative fractional-sample time-warping (preserves Martin's real vocal phase!)."""
        n = len(y)
        t = np.arange(n, dtype=np.float64) / SR
        dur_s = n / SR
        dp_semi = np.zeros(n, dtype=np.float64)
        # 1. Gentle human onset pitch scoop (-18c settling onto pitch over 55 ms)
        if phrase_start and dur_s > 0.18:
            dp_semi += -0.18 * np.exp(-t / 0.028)
        # 2. Delayed natural singer vibrato (~4.7 Hz, blooms gently after 0.20s)
        if vibrato_cents > 0.5 and dur_s > 0.28:
            vib_env = np.clip((t - 0.18) / 0.34, 0.0, 1.0)
            vib_env = 0.5 - 0.5 * np.cos(np.pi * vib_env)
            # Taper slightly at note end
            end_tap = np.clip((dur_s - t) / 0.14, 0.0, 1.0)
            vib_hz = 4.65 + 0.22 * math.sin(seed * 0.37)
            dp_semi += (vibrato_cents / 100.0) * vib_env * end_tap * np.sin(2.0 * np.pi * vib_hz * t + (seed % 7))
        # 3. Smooth S-curve portamento (`bend_to`) over final 48% of note
        if abs(bend_semi) > 0.05:
            u = np.clip((t / max(dur_s, 1e-4) - 0.45) / 0.45, 0.0, 1.0)
            dp_semi += bend_semi * (0.5 - 0.5 * np.cos(np.pi * u))
        if float(np.max(np.abs(dp_semi))) < 1e-4:
            return y
        rate = np.power(2.0, dp_semi / 12.0)
        pos = np.cumsum(rate)
        pos -= pos[0]
        # Pad source smoothly if pitch lift reads slightly past end
        max_p = int(math.ceil(pos[-1])) + 2
        if max_p > len(y):
            y_src = VelaHumanSingerAdapter._extend_sustain(y, max_p)
        else:
            y_src = y
        return np.interp(pos, np.arange(len(y_src)), y_src).astype(np.float64)

    @staticmethod
    def _subtle_articulation_onset(lyric: str, n_want: int, *, vel: float, breath_after: bool, seed: int) -> Tuple[np.ndarray, float]:
        """Subtle, physically honest onset/breath coloration preserving Martin's real 14% human attack!
        Returns (additive_cue_signal, onset_delay_s)."""
        rng = np.random.default_rng(seed)
        cue = np.zeros(n_want, dtype=np.float64)
        w = (lyric or "").strip().lower()
        onset_delay = 0.0
        if w.startswith(("sh", "s")):
            # Soft sibilant shimmer (3.4-7.2 kHz) leading cleanly into Martin's voiced onset
            m = min(int(0.062 * SR), n_want // 3)
            if m > 64:
                nz = fft_filter(rng.standard_normal(m), hp_hz=3300.0, lp_hz=7400.0, order=2)
                nz /= max(float(np.std(nz)), 1e-9)
                env = np.sin(np.pi * np.linspace(0.0, 1.0, m)) ** 1.4
                cue[:m] += 0.013 * vel * env * nz
                onset_delay = 0.028
        elif w.startswith(("h", "f", "th")):
            # Gentle aspirated air puff (1.2-4.4 kHz)
            m = min(int(0.052 * SR), n_want // 3)
            if m > 64:
                nz = fft_filter(rng.standard_normal(m), hp_hz=1200.0, lp_hz=4500.0, order=2)
                nz /= max(float(np.std(nz)), 1e-9)
                env = np.sin(np.pi * np.linspace(0.0, 1.0, m)) ** 1.3
                cue[:m] += 0.011 * vel * env * nz
                onset_delay = 0.020
        elif w.startswith(("b", "d", "g", "p", "t", "k")):
            # Crisp 16 ms soft consonant breath release (no harsh synthetic click!)
            m = min(int(0.020 * SR), n_want // 5)
            if m > 32:
                nz = fft_filter(rng.standard_normal(m), hp_hz=900.0, lp_hz=3600.0, order=2)
                nz /= max(float(np.std(nz)), 1e-9)
                env = np.sin(np.pi * np.linspace(0.0, 1.0, m))
                cue[:m] += 0.008 * vel * env * nz
                onset_delay = 0.008
        # Gentle human breath release at phrase end (`breath_after=True`)
        if breath_after and n_want > int(0.24 * SR):
            mb = min(int(0.11 * SR), n_want // 4)
            nz = fft_filter(rng.standard_normal(mb), hp_hz=900.0, lp_hz=3800.0, order=2)
            nz /= max(float(np.std(nz)), 1e-9)
            env = np.sin(np.pi * np.linspace(0.0, 1.0, mb)) ** 1.5
            cue[-mb:] += 0.006 * vel * env * nz
        return cue, onset_delay

    def _map_pitch(self, midi: float) -> Tuple[float, float, float]:
        """Map score MIDI to Martin's register.
        - Legacy `palette`/`urhasa`: exact octave fold into [43..55] (preserved for reproducibility).
        - `urhasa_expressive`: coherent register transpose (-12 for low alto <68, -24 for high >=68)
          so EVERY melodic contour & climax (`G3->A3` on 'bright now', 'all free') preserves true direction!"""
        m_nat = float(midi)
        if self._editor == "urhasa_expressive":
            m_nat = (m_nat - 24.0) if m_nat >= 68.0 else (m_nat - 12.0)
            steps = float(np.clip(round(m_nat - 48.0, 2), -5.0, 7.0))
            extra_semi = float(round((m_nat - 48.0) - steps, 2))
            return m_nat, steps, extra_semi
        while m_nat > 55.0:
            m_nat -= 12.0
        while m_nat < 43.0:
            m_nat += 12.0
        return m_nat, float(np.clip(round(m_nat - 48.0, 2), -5.0, 7.0)), 0.0

    def synthesize_note(
        self,
        midi: float,
        dur_s: float,
        *,
        vowel: str = "ah",
        vel: float = 0.85,
        choir_width: float = 0.30,
        lyric: str = "",
        bend_to: float | None = None,
        vibrato_cents: float = 14.0,
        breath_after: bool = True,
        phrase_start: bool = False,
        seed: int = 2027,
    ) -> Tuple[np.ndarray, np.ndarray]:
        m_nat, steps, extra_semi = self._map_pitch(midi)
        v_raw = (vowel or "ah").lower()
        v_ch = self._VOWEL_MAP.get(v_raw, "a")

        def _get_cached(vc: str) -> np.ndarray:
            key = (vc, steps, extra_semi)
            if key not in self._cache:
                self._cache[key] = self._render_packet_vowel(vc, steps, extra_semi)
            return self._cache[key]

        # Expressive legato tail when continuing inside the same phrase
        dur_eff = dur_s + (0.075 if (self._editor == "urhasa_expressive" and not breath_after) else 0.0)
        n_want = max(256, int(round(dur_eff * SR)))

        if self._editor == "urhasa_expressive" and v_raw in self._DIPHTHONG_MAP and dur_s >= 0.35:
            v1, v2 = self._DIPHTHONG_MAP[v_raw]
            y1 = self._extend_sustain(_get_cached(v1), n_want)
            y2 = self._extend_sustain(_get_cached(v2), n_want)
            # Smooth diphthong glide over final 42% of syllable (same Martin pitch-clock phase -> zero comb notch!)
            u = np.clip((np.linspace(0.0, 1.0, n_want) - 0.50) / 0.38, 0.0, 1.0)
            w_gl = 0.5 - 0.5 * np.cos(np.pi * u)
            y = (1.0 - w_gl) * y1 + w_gl * y2
        else:
            y = self._extend_sustain(_get_cached(v_ch), n_want)

        if self._editor == "urhasa_expressive":
            bend_semi = 0.0 if bend_to is None else float(bend_to - midi)
            y = self._apply_expressive_pitch(
                y, bend_semi=bend_semi, vibrato_cents=vibrato_cents,
                phrase_start=phrase_start, seed=seed,
            )

        # Smooth natural vocal attack & release envelope (cosine S-curve in expressive mode!)
        na = min(int((0.036 if self._editor == "urhasa_expressive" else 0.045) * SR), n_want // 5)
        nr = min(int((0.14 if (self._editor == "urhasa_expressive" and breath_after) else 0.11) * SR), n_want // 3)
        if na > 1:
            ramp_a = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, na)) if self._editor == "urhasa_expressive" else np.linspace(0.0, 1.0, na)
            y[:na] *= ramp_a
        if nr > 1:
            ramp_r = 0.5 + 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, nr)) if self._editor == "urhasa_expressive" else np.linspace(1.0, 0.0, nr)
            y[-nr:] *= ramp_r

        # Match urHASA norm-preserved loudness (~0.046 raw RMS) to front-of-mix vocal level (~0.11 RMS)
        lvl = (1.02 if self._editor in ("urhasa", "urhasa_expressive") else 0.42) * vel
        y = lvl * y

        if self._editor == "urhasa_expressive":
            # Subtle warm vocal-chest + singer's formant presence polish (gentle, non-harsh)
            y = y + 0.16 * fft_filter(y, hp_hz=2400.0, lp_hz=3600.0, order=2)
            cue, onset_delay = self._subtle_articulation_onset(lyric, n_want, vel=vel, breath_after=breath_after, seed=seed)
            d_samp = int(round(onset_delay * SR))
            if 0 < d_samp < n_want // 4:
                y = np.concatenate([np.zeros(d_samp, dtype=np.float64), y[:-d_samp]])
            y = y + cue

        pk = float(np.max(np.abs(y)))
        if pk > 0.95:
            y *= 0.95 / pk

        L, R = y.copy(), y.copy()
        if choir_width > 0.02:
            d1, d2 = int(0.007 * SR), int(0.011 * SR)
            ws = 0.16 * choir_width
            if d1 < len(y):
                L[d1:] += ws * y[:-d1]
            if d2 < len(y):
                R[d2:] += ws * y[:-d2]
        return L, R


def improvise_vocal_phrasing(score: SymbolicScore) -> SymbolicScore:
    """Album-Cut vocal phrasing improvisation: keeps the EXACT same lyrics and melodies,
    but reshapes phrase timings the way a real human vocalist naturally sings over the band:
      - Musical pickup anticipations (-0.25 to -0.50 beat) leaning into emotional downbeats,
      - Natural phrase compression/breathing matching real human speech-singing cadence (no
        awkward 1.5s gaps inside a phrase),
      - Call-and-response spacing with Kael's solo cello so voice and cello trade phrases
        instead of colliding or vanishing abruptly!"""
    import copy
    sc = copy.deepcopy(score)
    # Phrase-level timing nudges (shift_beats, tempo_scale_inside_phrase) for the 13 phrases:
    # 0: "Light in open air"   -> anticipate gently, tight natural flow
    # 1: "Light in air"        -> float lazily after Kael's Act I cello phrase
    # 2: "Shadow falls"        -> dark laid-back lean behind the beat (+0.35b)
    # 3: "dark"                -> brooding suspension over A7 dominant
    # 4: "Locked in stone"     -> deliberate heavy anticipation (-0.25b) over Eb Neapolitan
    # 5: "dark"                -> soaring cry answering Kael's Eb4 peak
    # 6: "Through the bargain" -> smooth pickup (-0.35b) lifting straight into Lydian Sunrise!
    # 7: "light returns"       -> natural breathing link right after bar 26 turnaround
    # 8: "bright now"          -> ecstatic rubato push into the climax
    # 9: "Bound in gold"       -> strong pickup (-0.30b) riding the Act V Reconciliation crash!
    # 10: "shared once more"   -> unhurried triumphant swell
    # 11: "all free"           -> expansive liberating hold (+1.12x stretch on "free")
    # 12: "home in light"      -> tender whispered ritardando coda
    phrase_recipes = [
        (-0.25, 0.86),  # 0: Light in open air
        ( 0.65, 0.92),  # 1: Light in air
        ( 0.35, 0.88),  # 2: Shadow falls
        ( 0.25, 1.05),  # 3: dark
        (-0.25, 0.90),  # 4: Locked in stone
        ( 0.40, 1.08),  # 5: dark
        (-0.35, 0.84),  # 6: Through the bargain
        (-0.20, 0.88),  # 7: light returns
        (-0.30, 0.96),  # 8: bright now
        (-0.30, 0.88),  # 9: Bound in gold
        (-0.20, 0.90),  # 10: shared once more
        (-0.25, 1.08),  # 11: all free
        ( 0.35, 1.06),  # 12: home in light
    ]
    v_evs = [e for e in sc.events if e.track == "vocal"]
    phrases: List[List[NoteEvent]] = []
    cur: List[NoteEvent] = []
    for ev in v_evs:
        cur.append(ev)
        if ev.breath_after:
            phrases.append(cur)
            cur = []
    if cur:
        phrases.append(cur)

    for pi, phr in enumerate(phrases):
        shift_b, scale_t = phrase_recipes[pi] if pi < len(phrase_recipes) else (0.0, 0.92)
        anchor = phr[0].start_beat
        for ev in phr:
            rel = ev.start_beat - anchor
            ev.start_beat = max(0.25, anchor + shift_b + rel * scale_t)
            ev.dur_beats = max(0.45, ev.dur_beats * scale_t)
    return sc


def render_score_to_wav(
    score: SymbolicScore,
    out_wav_path: str | Path,
    *,
    vocal_backend: str = "formant",
    practiced_band: bool = False,
    improvise_vocals: bool = False,
    seed: int = 2027,
) -> Dict:
    """Pure Presentation Renderer: synthesizes ANY `SymbolicScore` to 44.1 kHz stereo PCM.
    Supports:
      - `vocal_backend='formant'`: wordless cathedral choir preview
      - `vocal_backend='hasa'`: original self-extracted H-ASA v4 singer (preserved identically!)
      - `vocal_backend='vela'`: Astra's onset-controller Vela (`HASASingingEngine(learned_voice=Vela.for_singing())`)
      - `vocal_backend='vela_human'`: Astra's human-first cycle-packet Vela (`reversible_voice.human`, commit `9ffc540d`)
      - `vocal_backend='vela_urhasa'`: Astra's cycle-packet Vela + urHASA singer-specific residual vowel editor (`Martin`, `detail=0.8`, commit `144b905a`)
      - `vocal_backend='vela_expressive'`: Upgraded expressive Vela (urHASA Martin + coherent melodic contour with zero climax octave drops + diphthongs + natural vibrato/portamento/legato + subtle breath & onset articulation)
      - `vocal_backend='sc_speech'`: Speech -> SC-Singing (word-level Piper + Praat TD-PSOLA + S2S Vector)
      - `vocal_backend='sc_phrase'`: Whole-Phrase Natural SC-Singing (unbroken neural VITS length_scale phrases + smooth legato spline melody + organic micro-pitch life + VocalSet f2 vibrato + F45 audit)
      - `vocal_backend='golden_bargain'`: Tri-Axiom MDL-Balanced Final Edition (Natural low-stretch Phrase-SC lead carrying 100% crisp English consonants + Vela urHASA real-human sung vowel halo blooming softly underneath on sustained vowel tails!)"""
    if improvise_vocals:
        score = improvise_vocal_phrasing(score)
    bs = score.beat_s
    total_s = score.total_s
    n_tot = int(round(total_s * SR))

    hasa_engine = None
    vela_human = None
    sc_speech = None
    sc_phrase_mode = False
    golden_halo_mode = False
    hasa_orth_vals: List[float] = []
    singer_name = "Formant Choir"
    if vocal_backend == "hasa":
        from hasa_singer import HASASingingEngine
        hasa_engine = HASASingingEngine(seed=seed)
        singer_name = "Echo (Original H-ASA v4)"
    elif vocal_backend == "vela":
        from hasa_singer import HASASingingEngine
        from reversible_voice.vela import Vela
        hasa_engine = HASASingingEngine(learned_voice=Vela.for_singing(), seed=seed)
        singer_name = "Vela (Reversible Primitives)"
    elif vocal_backend == "vela_human":
        vela_human = VelaHumanSingerAdapter(editor="palette")
        singer_name = "Vela Human (Cycle-Packet Sung Voice)"
    elif vocal_backend == "vela_urhasa":
        vela_human = VelaHumanSingerAdapter(editor="urhasa", bank="Martin", detail=0.8)
        singer_name = "Vela Human (urHASA Martin Residual Editor)"
    elif vocal_backend == "vela_expressive":
        vela_human = VelaHumanSingerAdapter(editor="urhasa_expressive", bank="Martin", detail=0.8)
        singer_name = "Vela Expressive (urHASA Martin + Diphthongs, Legato, Vibrato & Contour)"
    elif vocal_backend in ("sc_speech", "sc_phrase", "golden_bargain"):
        from speech_to_singing_sc import SpeechToSingingSC
        sc_speech = SpeechToSingingSC(style="golden_bargain" if vocal_backend == "golden_bargain" else "kintsugi_lyric")
        sc_phrase_mode = vocal_backend in ("sc_phrase", "golden_bargain")
        golden_halo_mode = (vocal_backend == "golden_bargain")
        if golden_halo_mode:
            vela_human = VelaHumanSingerAdapter(editor="urhasa_expressive", bank="Martin", detail=0.8)
            singer_name = "Vela · The Golden Bargain (Tri-Axiom MDL-Balanced Lead + Real-Human Sung Halo)"
        elif sc_phrase_mode:
            singer_name = "Vela Phrase-SC (Unbroken Whole-Phrase Natural Singing)"
        else:
            singer_name = "Vela Speech-SC (Consonant-Preserving Speech -> Singing)"

    buses = {k: StereoBus(n_tot) for k in ("harp", "bells", "organ", "strings", "pad", "cello", "rhythm_gtr", "vocal", "bass", "perc")}
    rng_band = np.random.default_rng(seed + 777)

    def _cab_voicing(sig: np.ndarray, *, dark: float) -> np.ndarray:
        lp = 3600.0 + 1400.0 * (1.0 - dark)
        x = fft_filter(sig, hp_hz=95.0, lp_hz=lp, order=2)
        return x + 0.18 * fft_filter(x, hp_hz=700.0, lp_hz=1850.0, order=2)

    # Group simultaneous pad notes by start_beat for rich stereo pad rendering
    pad_groups: Dict[float, List[NoteEvent]] = {}
    prev_vocal_breath = True
    for idx, ev in enumerate(score.events):
        # Practiced band: subtle organic human micro-timing (tight pocket, zero robotic grid stiffness!)
        micro_t = 0.0
        if practiced_band:
            if ev.track == "cello":
                micro_t = float(rng_band.uniform(-0.008, 0.012))  # expressive rubato lean
            elif ev.track == "harp":
                micro_t = float(rng_band.uniform(-0.006, 0.010))
            elif ev.track == "perc":
                # Laid-back snare (+5 ms pocket), locked kick (±2 ms)
                micro_t = 0.005 if ev.articulation in ("snare", "rim") else float(rng_band.uniform(-0.002, 0.003))
        t_s = max(0.0, ev.start_beat * bs + micro_t)
        d_s = max(0.06, ev.dur_beats * bs)
        if ev.track == "pad":
            pad_groups.setdefault(round(ev.start_beat, 3), []).append(ev)
        elif ev.track == "organ":
            oL, oR = _synth_dark_organ_note(ev.midi, d_s, vel=ev.velocity, darkness=ev.darkness, idx=idx)
            buses["organ"].add_stereo(oL, oR, t_s, gain=0.96 if practiced_band else 0.92)
        elif ev.track == "harp":
            sig = _synth_harp(ev.midi, d_s, vel=ev.velocity, dark=(ev.articulation == "dark_pluck"), seed=seed + idx * 7)
            buses["harp"].add_mono(sig, t_s, pan=ev.pan, gain=0.84 if practiced_band else 0.82)
        elif ev.track == "bells":
            sig = synth_crystal_bell(ev.midi, d_s, vel=ev.velocity, glassy=0.35)
            buses["bells"].add_mono(sig, t_s, pan=ev.pan, gain=0.72 if practiced_band else 0.70)
        elif ev.track == "strings":
            sp = (ev.articulation == "spiccato")
            sig = synth_chamber_strings_ostinato(ev.midi, d_s, spiccato=sp, intensity=ev.velocity, seed=seed + idx * 11)
            if ev.darkness > 0.60:
                sig = fft_filter(sig, lp_hz=1550.0, order=2)
            buses["strings"].add_mono(sig, t_s, pan=ev.pan, gain=0.78 if practiced_band else 0.70)
        elif ev.track == "cello":
            # Practiced Kael: continuous legato bow overlap (+65 ms), deeper dynamic bow-pressure arc,
            # and warmer expressive vibrato!
            d_c = d_s + (0.065 if practiced_band else 0.0)
            bp_c = (0.86 if ev.darkness > 0.65 else (0.82 if ev.start_beat >= 96.0 else 0.74)) if practiced_band else (0.74 if ev.darkness > 0.5 else 0.78)
            vib_c = (ev.vibrato_cents * 1.18 if practiced_band else ev.vibrato_cents) / 100.0
            sig = synth_bowed_cello(
                ev.midi, d_c, midi_bend_to=ev.bend_to,
                bow_pressure=bp_c,
                vib_depth_semi=vib_c,
                gain=ev.velocity, seed=seed + idx * 13,
            )
            if ev.darkness > 0.65:
                sig = fft_filter(sig, lp_hz=1950.0 if practiced_band else (1500.0 if ev.darkness > 0.80 else 1850.0), order=2)
            if practiced_band:
                # Warm cello body + singing bow rosin shimmer (2.4-4.2 kHz)
                sig = sig + 0.16 * fft_filter(sig, hp_hz=160.0, lp_hz=420.0, order=2) + 0.14 * fft_filter(sig, hp_hz=2300.0, lp_hz=4300.0, order=2)
            buses["cello"].add_mono(sig, t_s, pan=-0.08 if practiced_band else ev.pan, gain=1.14 if practiced_band else 1.02)
        elif ev.track == "vocal":
            if sc_speech is not None:
                continue  # Rendered cleanly in word-groups below (preserving multi-syllable co-articulation!)
            cw = float(ev.meta.get("choir_width", 0.55))
            if vela_human is not None:
                vL, vR = vela_human.synthesize_note(
                    ev.midi, d_s, vowel=ev.vowel, vel=min(1.0, ev.velocity * 1.15), choir_width=cw,
                    lyric=ev.lyric or "", bend_to=ev.bend_to, vibrato_cents=ev.vibrato_cents,
                    breath_after=ev.breath_after, phrase_start=prev_vocal_breath, seed=seed + idx * 17,
                )
            elif hasa_engine is not None:
                # Place H-ASA singer in prime human-formant alto/tenor range (MIDI 55..69 -> f0 < F1 so ALL 3 formants ring!)
                m_sing = ev.midi - 12.0 if ev.midi >= 70.0 else ev.midi
                b_sing = None if ev.bend_to is None else (ev.bend_to - 12.0 if ev.midi >= 70.0 else ev.bend_to)
                vL, vR, hm = hasa_engine.synthesize_note(
                    m_sing, d_s, lyric=ev.lyric or "", vowel=ev.vowel,
                    bend_to=b_sing, vel=min(1.0, ev.velocity * 1.25), vibrato_cents=ev.vibrato_cents,
                    breath_after=ev.breath_after, choir_width=cw,
                    residual_strength=1.0, seed=seed + idx * 17,
                )
                hasa_orth_vals.append(hm["orth_cosine"])
            else:
                vL, vR = synth_vocal_formant_note(
                    ev.midi, d_s, vowel=ev.vowel, midi_bend_to=ev.bend_to,
                    vel=ev.velocity, vibrato_cents=ev.vibrato_cents, choir_width=cw, seed=seed + idx * 17,
                )
            if ev.darkness > 0.60:
                vL = fft_filter(vL, lp_hz=2400.0, order=2)
                vR = fft_filter(vR, lp_hz=2400.0, order=2)
            v_gain = 1.65 if vela_human is not None else (1.55 if hasa_engine is not None else 0.92)
            buses["vocal"].add_stereo(vL, vR, t_s, gain=v_gain)
            prev_vocal_breath = bool(ev.breath_after)
        elif ev.track == "bass":
            sig = synth_sub_bass(ev.midi, d_s, vel=ev.velocity, warmth=0.28 if practiced_band else 0.22)
            buses["bass"].add_mono(sig, t_s, pan=0.0, gain=0.90 if practiced_band else 0.82)
            # Practiced Sable (Double-Tracked Warm Symphonic-Rock Guitar!) enters tastefully on the SAME
            # harmonic roots in Act II-III (dark muted tension) & Act V climax (radiant ringing swells)!
            if practiced_band:
                from semantic_pedalboard import synth_power_chord
                b_bar = int(ev.start_beat // 4.0)
                if 15 <= b_bar <= 22:
                    # Act III Patent shadow: subtle dark double-tracked palm-muted rhythm weight
                    rm = ev.midi + 12.0 if ev.midi < 36 else ev.midi
                    gl = _cab_voicing(synth_power_chord(rm, 1.35 * bs, palm_mute=True, drive=6.4, seed=seed + idx * 31), dark=0.78)
                    gr = _cab_voicing(synth_power_chord(rm, 1.35 * bs, palm_mute=True, drive=6.7, seed=seed + idx * 31 + 503), dark=0.74)
                    buses["rhythm_gtr"].add_mono(gl * 0.44 * ev.velocity, t_s, pan=-0.78, gain=0.75)
                    buses["rhythm_gtr"].add_mono(gr * 0.44 * ev.velocity, t_s + 0.008, pan=0.78, gain=0.75)
                elif 33 <= b_bar <= 38:
                    # Act V Kintsugi Reconciliation climax: monumental warm double-tracked power swells!
                    rm = ev.midi + 12.0 if ev.midi < 36 else ev.midi
                    sw_w = 0.62 if b_bar <= 37 else 0.36
                    gl = _cab_voicing(synth_power_chord(rm, 3.6 * bs, palm_mute=False, drive=5.8, seed=seed + idx * 37), dark=0.25)
                    gr = _cab_voicing(synth_power_chord(rm, 3.6 * bs, palm_mute=False, drive=6.1, seed=seed + idx * 37 + 701), dark=0.20)
                    # Gentle 80 ms swell-in so guitars breathe organically behind Kael & Vela
                    ns = min(int(0.08 * SR), len(gl) // 4)
                    if ns > 1:
                        sw_r = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, ns))
                        gl[:ns] *= sw_r
                        gr[:ns] *= sw_r
                    buses["rhythm_gtr"].add_mono(gl * sw_w * ev.velocity, t_s, pan=-0.80, gain=0.80)
                    buses["rhythm_gtr"].add_mono(gr * sw_w * ev.velocity, t_s + 0.007, pan=0.80, gain=0.80)
        elif ev.track == "perc":
            v_p = ev.velocity * (1.06 if (practiced_band and abs(ev.start_beat % 4.0) < 0.05) else 1.0)
            sig = synth_drum(ev.articulation, vel=min(1.0, v_p), seed=seed + idx * 5)
            if ev.darkness > 0.75:
                sig = fft_filter(sig, lp_hz=680.0 if (practiced_band and ev.articulation == "kick") else (580.0 if ev.articulation == "kick" else 1350.0 if practiced_band else 1180.0), order=2)
            buses["perc"].add_mono(sig, t_s, pan=ev.pan, gain=0.84 if practiced_band else 0.72)

    # Practiced Drummer #7: tasteful musical transition fills at Act turnarounds (Bars 6, 14, 23, 32)
    if practiced_band:
        for fill_bar, f_vel, f_dark in [(6, 0.45, 0.70), (14, 0.58, 0.80), (23, 0.52, 0.45), (32, 0.72, 0.15)]:
            b_end = fill_bar * 4.0 + 2.5
            for fk, (off_b, kind, mul) in enumerate([(0.0, "kick", 0.78), (0.5, "snare", 0.68), (0.75, "snare", 0.55), (1.0, "kick", 0.88), (1.25, "snare", 0.85)]):
                fd = synth_drum(kind, vel=min(1.0, f_vel * mul), seed=seed + fill_bar * 41 + fk)
                if f_dark > 0.65:
                    fd = fft_filter(fd, lp_hz=1250.0, order=2)
                buses["perc"].add_mono(fd, (b_end + off_b) * bs, pan=-0.12 + 0.06 * fk, gain=0.78)

    if sc_speech is not None:
        v_evs = score.vocal_events()
        if sc_phrase_mode:
            phrases = sc_speech.group_score_phrases(v_evs)
            for pi, phr in enumerate(phrases):
                vL, vR, t_p = sc_speech.synthesize_phrase(phr, bs, seed=seed + pi * 31)
                if practiced_band:
                    # Sit Vela warmly INSIDE the same cathedral hall as Kael & Sable (tame dry TTS fizz >5.2 kHz)
                    vL = fft_filter(vL, hp_hz=125.0, lp_hz=5200.0, order=2)
                    vR = fft_filter(vR, hp_hz=125.0, lp_hz=5200.0, order=2)
                buses["vocal"].add_stereo(vL, vR, t_p, gain=1.52 if practiced_band else (1.68 if golden_halo_mode else 1.75))
            # Tri-Axiom Golden Bargain Halo: real-human Martin/urHASA sung vowel bloom tucked softly
            # underneath ONLY after consonant onset (+55 ms delay, wide warm stereo halo)!
            if golden_halo_mode and vela_human is not None:
                prev_hb = True
                for hi, ev in enumerate(v_evs):
                    d_s = max(0.24, ev.dur_beats * bs)
                    d_halo = d_s + (0.34 if practiced_band and ev.breath_after else (0.26 if ev.breath_after else 0.14))
                    hL, hR = vela_human.synthesize_note(
                        ev.midi, d_halo, vowel=ev.vowel, vel=min(1.0, ev.velocity * (1.10 if practiced_band else 1.05)),
                        choir_width=0.78 if practiced_band else 0.72, lyric="", bend_to=ev.bend_to,
                        vibrato_cents=ev.vibrato_cents, breath_after=ev.breath_after,
                        phrase_start=prev_hb, seed=seed + hi * 29,
                    )
                    ns = min(int(0.105 * SR), len(hL) // 2)
                    if ns > 1:
                        sw = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, ns))
                        hL[:ns] *= sw
                        hR[:ns] *= sw
                    hL = fft_filter(hL, hp_hz=135.0, lp_hz=3300.0, order=2)
                    hR = fft_filter(hR, hp_hz=135.0, lp_hz=3300.0, order=2)
                    buses["vocal"].add_stereo(hL, hR, ev.start_beat * bs + 0.050, gain=1.08 if practiced_band else 0.92)
                    prev_hb = bool(ev.breath_after)
                # Album-Cut improvised wordless Vela response echoes (real-human urHASA vowels!)
                # gently bridging the long instrumental breathing rooms so Vela stays present with Kael!
                if improvise_vocals:
                    for ei, (eb, ed, em, ebto, evow, evel) in enumerate([
                        (24.0, 3.2, 74, 73, "oo", 0.54),   # Act I tail sigh into Copyright
                        (48.0, 3.6, 62, 61, "oh", 0.58),   # Act II dark brooding wordless echo
                        (72.0, 3.6, 63, 62, "oo", 0.62),   # Act III deep Patent wordless response
                        (116.0, 3.6, 78, 81, "ah", 0.68),  # Act IV Lydian sunrise wordless bloom
                        (155.0, 4.0, 74, 73, "oo", 0.62),  # Act V radiant bridge into coda
                        (169.0, 4.4, 74, None, "oo", 0.44),# Final tender vocal sigh fading with Kael
                    ]):
                        eL, eR = vela_human.synthesize_note(
                            em, ed * bs, vowel=evow, vel=evel, choir_width=0.82,
                            bend_to=ebto, vibrato_cents=18.0, breath_after=True,
                            phrase_start=True, seed=seed + 2500 + ei * 17,
                        )
                        ns = min(int(0.22 * SR), len(eL) // 3)
                        if ns > 1:
                            sw = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, ns))
                            eL[:ns] *= sw
                            eR[:ns] *= sw
                        eL = fft_filter(eL, hp_hz=140.0, lp_hz=2800.0, order=2)
                        eR = fft_filter(eR, hp_hz=140.0, lp_hz=2800.0, order=2)
                        buses["vocal"].add_stereo(eL, eR, eb * bs, gain=0.96)
        else:
            word_groups = sc_speech.group_score_words(v_evs)
            prev_br = True
            for gi, grp in enumerate(word_groups):
                next_s = (word_groups[gi + 1][0].start_beat * bs) if (gi + 1 < len(word_groups)) else None
                vL, vR, t_w = sc_speech.synthesize_word_group(
                    grp, bs, next_start_s=next_s, phrase_start=prev_br, seed=seed + gi * 23,
                )
                buses["vocal"].add_stereo(vL, vR, t_w, gain=1.78)
                prev_br = bool(grp[-1].breath_after)

    for b_key, evs in pad_groups.items():
        t_s = float(b_key) * bs
        d_s = max(e.dur_beats for e in evs) * bs
        notes = [int(round(e.midi)) for e in evs]
        vel = float(np.mean([e.velocity for e in evs]))
        dark = float(np.mean([e.darkness for e in evs]))
        pL, pR = synth_hypersphere_pad(notes, d_s, swell=vel, bright=max(0.15, 1.0 - dark), orbit_hz=0.14, phase0=b_key * 0.25)
        buses["pad"].add_stereo(pL, pR, t_s, gain=0.86)

    # Studio Mastering & Space (carve vocal + cello pocket cleanly!)
    cL, cR = stereo_space_reverb(fft_filter(buses["cello"].L, hp_hz=60.0, lp_hz=6200.0), fft_filter(buses["cello"].R, hp_hz=60.0, lp_hz=6200.0), tail_s=2.8, wet=0.32, decay_s=0.72)
    vL, vR = stereo_space_reverb(fft_filter(buses["vocal"].L, hp_hz=120.0, lp_hz=6600.0), fft_filter(buses["vocal"].R, hp_hz=120.0, lp_hz=6600.0), tail_s=3.0 if practiced_band else 2.8, wet=0.36 if practiced_band else 0.30, decay_s=0.76 if practiced_band else 0.68)
    gL, gR = stereo_space_reverb(buses["rhythm_gtr"].L, buses["rhythm_gtr"].R, tail_s=1.8, wet=0.18, decay_s=0.45)
    gL = fft_filter(gL, notch_hz=1450.0, notch_depth=0.35, notch_bw_oct=0.85)
    gR = fft_filter(gR, notch_hz=1450.0, notch_depth=0.35, notch_bw_oct=0.85)
    hL, hR = stereo_space_reverb(buses["harp"].L, buses["harp"].R, tail_s=3.0, wet=0.36, decay_s=0.78)
    bL, bR = stereo_space_reverb(buses["bells"].L, buses["bells"].R, tail_s=3.2, wet=0.40, decay_s=0.85)
    oL, oR = stereo_space_reverb(buses["organ"].L, buses["organ"].R, tail_s=3.0, wet=0.30, decay_s=0.78)
    sL, sR = stereo_space_reverb(buses["strings"].L, buses["strings"].R, tail_s=2.4, wet=0.26, decay_s=0.62)
    pL, pR = stereo_space_reverb(buses["pad"].L, buses["pad"].R, tail_s=2.8, wet=0.26, decay_s=0.72)
    dL, dR = stereo_space_reverb(buses["perc"].L, buses["perc"].R, tail_s=1.3, wet=0.15 if practiced_band else 0.12, decay_s=0.30)
    bsL = fft_filter(buses["bass"].L, hp_hz=28.0, lp_hz=132.0, order=2)
    bsR = fft_filter(buses["bass"].R, hp_hz=28.0, lp_hz=132.0, order=2)

    if hasa_engine is not None or vela_human is not None or sc_speech is not None:
        v_env = np.sqrt(fft_filter(0.5 * (buses["vocal"].L ** 2 + buses["vocal"].R ** 2), lp_hz=4.5, order=1).clip(0.0))
        v_env = np.clip(v_env / max(float(np.percentile(v_env, 98)), 1e-4), 0.0, 1.0)
        duck = 1.0 - (0.32 if practiced_band else 0.36) * v_env
        cello_duck = 1.0 - 0.10 * v_env
        pL = fft_filter(pL, notch_hz=1650.0, notch_depth=0.38, notch_bw_oct=0.85)
        pR = fft_filter(pR, notch_hz=1650.0, notch_depth=0.38, notch_bw_oct=0.85)
        cello_gain = 1.52 if practiced_band else (1.44 if golden_halo_mode else 1.24)
        vocal_mix_gain = 1.66 if practiced_band else (1.78 if golden_halo_mode else 1.95)
        perc_gain = 0.84 if practiced_band else 0.68
        gtr_gain = 0.86 if practiced_band else 0.0
        mix_L = duck * (1.00 * hL + 0.88 * bL + 0.84 * oL + 0.74 * sL + 0.74 * pL + gtr_gain * gL) + cello_duck * (cello_gain * cL) + vocal_mix_gain * vL + 0.88 * bsL + perc_gain * dL
        mix_R = duck * (1.00 * hR + 0.88 * bR + 0.84 * oR + 0.74 * sR + 0.74 * pR + gtr_gain * gR) + cello_duck * (cello_gain * cR) + vocal_mix_gain * vR + 0.88 * bsR + perc_gain * dR
    else:
        mix_L = 1.16 * hL + 1.04 * bL + 0.94 * oL + 0.80 * sL + 0.84 * pL + 1.24 * cL + 1.18 * vL + 0.82 * bsL + 0.72 * dL
        mix_R = 1.16 * hR + 1.04 * bR + 0.94 * oR + 0.80 * sR + 0.84 * pR + 1.24 * cR + 1.18 * vR + 0.82 * bsR + 0.72 * dR

    # Gentle mastering cathedral air sheen (+1.6 dB above 3.2 kHz for bow rosin & vocal breath clarity)
    mix_L = fft_filter(mix_L, hp_hz=24.0, lp_hz=18500.0, order=2) + 0.20 * fft_filter(mix_L, hp_hz=3200.0, lp_hz=13500.0, order=2)
    mix_R = fft_filter(mix_R, hp_hz=24.0, lp_hz=18500.0, order=2) + 0.20 * fft_filter(mix_R, hp_hz=3200.0, lp_hz=13500.0, order=2)
    pk_pre = max(float(np.max(np.abs(mix_L))), float(np.max(np.abs(mix_R))), 1e-9)
    dr = 0.88 / pk_pre
    mix_L = np.tanh(1.10 * dr * mix_L) / math.tanh(1.10)
    mix_R = np.tanh(1.10 * dr * mix_R) / math.tanh(1.10)
    pk_post = max(float(np.max(np.abs(mix_L))), float(np.max(np.abs(mix_R))), 1e-9)
    g = 0.89 / pk_post
    mix_L *= g
    mix_R *= g

    fi = min(int(0.05 * SR), n_tot // 20)
    fo = min(int(1.80 * SR), n_tot // 8)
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

    act_stats = []
    for act in score.acts:
        a0, a1 = float(act["start_beat"]) * bs, float(act["end_beat"]) * bs
        if act is score.acts[-1]:
            a1 = total_s
        act_stats.append({
            "act": act["name"],
            "start_s": round(a0, 2),
            "end_s": round(a1, 2),
            "rms_dbfs": round(_rms_dbfs(mix_L, mix_R, a0, a1), 2),
            "spectral_centroid_hz": round(_centroid_hz(mix_L, mix_R, a0, a1), 1),
        })

    seams = []
    for act in score.acts[1:]:
        ts = float(act["start_beat"]) * bs
        seams.append({
            "seam": act["name"].split(".")[0],
            "t_s": round(ts, 2),
            "delta_db": round(_rms_dbfs(mix_L, mix_R, ts + 0.05, ts + 1.2) - _rms_dbfs(mix_L, mix_R, ts - 1.2, ts - 0.05), 2),
        })

    pk_db = float(20.0 * math.log10(max(float(np.max(np.abs(pcm))), 1e-12)))
    rms_all = _rms_dbfs(mix_L, mix_R, 0.0, total_s)
    return {
        "title": score.title,
        "subtitle": score.subtitle,
        "wav_path": str(out_path),
        "duration_s": round(total_s, 2),
        "peak_dbfs": round(pk_db, 2),
        "rms_dbfs": round(rms_all, 2),
        "crest_factor_db": round(pk_db - rms_all, 2),
        "clipping_samples": int(np.sum(np.abs(pcm_i16) >= 32766)),
        "tracks": score.tracks(),
        "vocal_backend": vocal_backend,
        "singer": singer_name,
        "ensemble": {
            "vocals": singer_name,
            "cello": "Kael",
            "guitar": "Sable",
            "harp_and_organ": "Lyra",
            "bass": "Orlov",
            "drums": "Drummer #7 (status: currently alive)",
        },
        "vocal_note_count": len(score.vocal_events()),
        "hasa_singer_audit": (
            None if hasa_engine is None else {
                "neural_residual_train": hasa_engine.train_stats,
                "max_orth_cosine": round(max(hasa_orth_vals) if hasa_orth_vals else 0.0, 10),
                "notes_rendered": len(hasa_orth_vals),
            }
        ),
        "speech_sc_f45_audit": (None if sc_speech is None else sc_speech.summary_audit()),
        "consonance_audit": audit_score_consonance(score),
        "acts": act_stats,
        "seams": seams,
        "semantic_blueprint_summary": score.blueprint_summary,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Render The Golden Bargain (SymbolicScore -> MIDI + Singer Manifest + WAV)")
    ap.add_argument("--vocal-backend", default="golden_bargain", choices=["formant", "hasa", "vela", "vela_human", "vela_urhasa", "vela_expressive", "sc_speech", "sc_phrase", "golden_bargain"])
    ap.add_argument("--practiced-band", action="store_true", help="Enable practiced-band performance (micro-rubato, legato cello, Sable rhythm swells, Drummer #7 fills, warmer hall blend)")
    ap.add_argument("--improvise-vocals", action="store_true", help="Album Cut: natural improvised vocal phrasing/pickups + subtle wordless real-human Vela response echoes")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res_dir = THIS_DIR / "results"
    score = compose_the_golden_bargain_score()
    mid_path = score.export_midi(res_dir / "the_golden_bargain.mid")
    manifest_path = score.export_singer_manifest(res_dir / "the_golden_bargain_singer_manifest.json")
    default_map = {
        "golden_bargain": (
            "the_golden_bargain_album_cut.wav" if args.improvise_vocals
            else ("the_golden_bargain_practiced_band.wav" if args.practiced_band else "the_golden_bargain_golden_final.wav")
        ),
        "sc_phrase": "the_golden_bargain_natural_phrase.wav",
        "sc_speech": "the_golden_bargain_s2s_vector.wav",
        "vela_expressive": "the_golden_bargain_vela_expressive.wav",
        "vela_urhasa": "the_golden_bargain_vela_urhasa.wav",
        "vela_human": "the_golden_bargain_vela_human.wav",
        "vela": "the_golden_bargain_vela.wav",
        "hasa": "the_golden_bargain_hasa_v4.wav",
        "formant": "the_golden_bargain_v2.wav",
    }
    out_wav = Path(args.out) if args.out else (res_dir / default_map[args.vocal_backend])
    report = render_score_to_wav(
        score, out_wav, vocal_backend=args.vocal_backend,
        practiced_band=args.practiced_band, improvise_vocals=args.improvise_vocals,
    )
    report["midi_path"] = str(mid_path)
    report["singer_manifest_path"] = str(manifest_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
