"""Stage 20: High-Dimensional Symbolic Music Manifold (N ~ 950 Real Works: Classical + Jazz + Rock/Metal)
+ Updated `autoseed_graph.layer_cake` (cd3afff) Discovery + Playable Blind Visionary Music Quiz (M01–M16)!

1. Parses ~950 real symbolic musical works locally:
     - 300 Classical masterworks (`midi_canon`: Bach, Vivaldi, Mozart, Beethoven, Chopin, Brahms,
       Tchaikovsky, Wagner, Sibelius, Debussy)
     - 211 Rock/Blues/Metal/Reggae guitar works (`guitar_midi_corpus/bitmidi`: BB King, Clapton,
       Hendrix, Page, Gilmour, Iommi, Van Halen, Rhoads, Iron Maiden, Megadeth, Pantera, etc.)
     - 456 Weimar Jazz Database transcribed solos (`wjazzd.db`: Swing, Bebop, Cool, Hardbop,
       Postbop, Free, Fusion)
2. Extracts a 56-Dimensional Structural Symbolic Music Vector (NO coarse 9-scalar Spotify proxies!):
     - 12 key-normalized pitch-class probabilities (tonic, b2, M2, m3, M3, P4, tritone, P5, m6, M6, m7, M7)
     - 13 melodic interval distribution features (unison..octave+, leap entropy, contour reversals, pitch range)
     - 8 2-gram interval taboo / motivic grammar features (transition entropy, rare-bigram excess, ostinato, autocorr)
     - 12 rhythmic/metric/figure-ground geometry features (IOI entropy, duple vs odd/triplet ratios, syncopation,
       silence figure-ground tension, burstiness, note density, duty cycle)
     - 11 harmonic/polyphonic texture features (chord density, dissonance ratio, chromaticism, bass-lead separation)
3. Runs the brand-new `autoseed_graph.layer_cake` (`6fb7906` + `cd3afff`: analytical LOO, Layer-1 zero tax,
   `soft_floor`, `backtrack`, `hypersphere_compress`) in strict 5-fold CV on N ~ 950 real works to test:
     - Does high-D 56-D symbolic training beat coarse 6-scalar tempo/density/range features?
     - Does the updated `Layer-Cake` match or beat Monolithic 56-D L2 while peeling sparse, causal musical layers?
4. Composes & synthesizes 16 fresh, warm, stereo MP3 pieces (`M01.mp3`–`M16.mp3`, ~12s each, Shannon Frontier
   design: ONLY 2 stealth slop anchors, 14 real frontier works across Subtle Dimensional Spikes, Layer-Cake
   Peeled Visions, Textured-Ground Fusion, and Unguided Random Feature-Space Starts!), renders piano-roll
   thumbnails, and exports the 2D PCA historical map for the interactive WebAudio Random Music Explorer!
"""
import glob
import json
import math
import os
import shutil
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
AG_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
for p in (REPO_ROOT, AG_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import autoseed_graph as ag
from autoseed_graph.layer_cake import layer_cake_fit_binary

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage20_music_layer_cake_quiz")
AUDIO_DIR = os.path.join(OUT_DIR, "audio")
THUMB_DIR = os.path.join(OUT_DIR, "thumbs")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(THUMB_DIR, exist_ok=True)

FEAT_NAMES_56 = (
    [f"pc_{n}" for n in ["0_Tonic","1_b2","2_M2","3_m3","4_M3","5_P4","6_Tritone","7_P5","8_m6","9_M6","10_m7","11_M7"]]
    + [f"iv_{n}" for n in ["uni","m2","M2","m3","M3","P4","tri","P5","m6","M6","m7","M7","oct+"]]
    + ["iv_entropy", "iv_mean_abs", "contour_rev", "pitch_range", "pitch_std", "bigram_entropy", "rare_bigram_frac", "ostinato_rep"]
    + ["ioi_entropy", "ioi_cv", "ioi_duple_frac", "ioi_odd_frac", "syncopation", "note_density", "legato_duty", "fg_silence_tension",
       "burstiness", "tempo_proxy", "phrase_rest_frac", "rhythm_autocorr"]
    + ["poly_mean", "poly_max", "dissonance_frac", "consonance_frac", "tritone_vert", "m2_vert", "chromatic_mass",
       "bass_lead_sep", "reg_low_frac", "reg_high_frac", "harmonic_change"]
)
assert len(FEAT_NAMES_56) == 56


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def extract_56d_from_notes(notes: list[tuple[float, float, int]]) -> np.ndarray | None:
    """Extract 56-D structural symbolic music features from note list [(onset_s, dur_s, midi_pitch), ...]."""
    if len(notes) < 10:
        return None
    notes = sorted(notes, key=lambda x: (x[0], x[2]))
    # Keep up to 1200 notes from middle/opening to stay fast and balanced across long symphonies & short solos
    if len(notes) > 1200:
        notes = notes[:1200]
    onsets = np.array([n[0] for n in notes], dtype=np.float64)
    durs = np.array([max(0.02, min(8.0, n[1])) for n in notes], dtype=np.float64)
    pitches = np.array([int(n[2]) for n in notes], dtype=np.int32)
    onsets = onsets - onsets[0]
    total_dur = max(float(onsets[-1] + durs[-1]), 1.0)

    # 1. Key-normalized 12-D Pitch-Class Histogram (rotate so most weighted pitch class = 0 Tonic)
    pcs = pitches % 12
    pc_hist = np.bincount(pcs, weights=durs, minlength=12).astype(np.float64)
    pc_hist = pc_hist / (pc_hist.sum() + 1e-8)
    tonic = int(np.argmax(pc_hist))
    pc_rot = np.roll(pc_hist, -tonic)  # 12-D

    # 2. Extract Lead/Melodic Stream (highest pitch within each 40ms onset cluster -> clean melodic intervals!)
    mel_on, mel_dur, mel_p = [], [], []
    i = 0
    N = len(notes)
    chord_sizes = []
    vert_diss = 0
    vert_cons = 0
    vert_tri = 0
    vert_m2 = 0
    vert_pairs = 0
    while i < N:
        j = i + 1
        while j < N and (onsets[j] - onsets[i]) < 0.045:
            j += 1
        grp_p = pitches[i:j]
        chord_sizes.append(len(grp_p))
        if len(grp_p) >= 2:
            up = np.unique(grp_p)
            for a in range(len(up)):
                for b in range(a + 1, len(up)):
                    iv12 = abs(int(up[b] - up[a])) % 12
                    vert_pairs += 1
                    if iv12 in (1, 2, 6, 10, 11):
                        vert_diss += 1
                    if iv12 in (3, 4, 5, 7, 8, 9):
                        vert_cons += 1
                    if iv12 == 6:
                        vert_tri += 1
                    if iv12 in (1, 11):
                        vert_m2 += 1
        top_k = i + int(np.argmax(grp_p))
        mel_on.append(onsets[top_k]); mel_dur.append(durs[top_k]); mel_p.append(pitches[top_k])
        i = j

    mel_on = np.array(mel_on, dtype=np.float64)
    mel_dur = np.array(mel_dur, dtype=np.float64)
    mel_p = np.array(mel_p, dtype=np.int32)
    if len(mel_p) < 8:
        return None

    # Melodic intervals (13-D + 8-D motif grammar)
    diffs = np.diff(mel_p)
    adiffs = np.abs(diffs)
    iv_bins = np.minimum(adiffs, 12)
    iv_hist = np.bincount(iv_bins, minlength=13).astype(np.float64)
    iv_hist = iv_hist / (iv_hist.sum() + 1e-8)
    iv_ent = float(-np.sum(iv_hist * np.log2(iv_hist + 1e-12)) / math.log2(13))
    iv_mean = float(np.mean(np.minimum(adiffs, 24)) / 12.0)

    signs = np.sign(diffs)
    nz_s = signs[signs != 0]
    contour_rev = float(np.mean(nz_s[1:] * nz_s[:-1] < 0)) if len(nz_s) >= 2 else 0.0
    pitch_range = float((mel_p.max() - mel_p.min()) / 36.0)
    pitch_std = float(np.std(mel_p) / 12.0)

    # 2-gram interval taboo / surprise (binned into 9 signed interval classes: <=-7,-6..-3,-2,-1,0,1,2,3..6,>=7)
    def _qiv(d):
        if d <= -7: return 0
        if d <= -3: return 1
        if d == -2: return 2
        if d == -1: return 3
        if d == 0:  return 4
        if d == 1:  return 5
        if d == 2:  return 6
        if d <= 6:  return 7
        return 8
    qivs = [_qiv(int(d)) for d in diffs]
    bg_cnt = Counter(zip(qivs[:-1], qivs[1:]))
    bg_tot = max(1, len(qivs) - 1)
    bg_probs = np.array([c / bg_tot for c in bg_cnt.values()], dtype=np.float64)
    bg_ent = float(-np.sum(bg_probs * np.log2(bg_probs + 1e-12)) / math.log2(81))
    # Rare/taboo transitions: large leaps (>=7) or tritone/chromatic direction reversals
    rare_bg = float(np.mean([1.0 if (abs(int(diffs[k])) in (6, 10, 11) or abs(int(diffs[k])) >= 10) else 0.0 for k in range(len(diffs))]))
    ostinato_rep = float(np.mean([1.0 if qivs[k] == qivs[k - 2] else 0.0 for k in range(2, len(qivs))])) if len(qivs) > 4 else 0.0

    # 3. Rhythm, Meter & Figure-Ground Silence Geometry (12-D)
    iois = np.diff(mel_on)
    iois = iois[(iois > 0.03) & (iois < 6.0)]
    if len(iois) < 6:
        return None
    med_ioi = float(np.median(iois))
    rel_ioi = iois / (med_ioi + 1e-6)
    ioi_bins = np.histogram(np.clip(np.log2(rel_ioi + 1e-6), -2.5, 2.5), bins=12)[0].astype(np.float64)
    ioi_p = ioi_bins / (ioi_bins.sum() + 1e-8)
    ioi_ent = float(-np.sum(ioi_p * np.log2(ioi_p + 1e-12)) / math.log2(12))
    ioi_cv = float(np.std(iois) / (np.mean(iois) + 1e-6))

    # Duple (ratios near 0.5, 1, 2) vs Odd/Triplet/Quintuple ratios (near 0.33, 0.67, 0.75, 1.33, 1.5, 0.6, 1.25)
    ratios = iois[1:] / (iois[:-1] + 1e-6)
    duple_frac = float(np.mean((np.abs(ratios - 1.0) < 0.14) | (np.abs(ratios - 2.0) < 0.22) | (np.abs(ratios - 0.5) < 0.10)))
    odd_frac = float(np.mean((np.abs(ratios - 1.5) < 0.14) | (np.abs(ratios - 0.667) < 0.09) | (np.abs(ratios - 1.333) < 0.12) | (np.abs(ratios - 0.75) < 0.08)))
    # Syncopation proxy: fraction of onsets falling off the inferred pulse grid
    phase = (mel_on / (med_ioi + 1e-6)) % 1.0
    syncop = float(np.mean((phase > 0.22) & (phase < 0.78)))
    note_dens = float(min(15.0, len(mel_p) / total_dur) / 10.0)
    legato_duty = float(np.clip(np.median(mel_dur[:-1] / (np.maximum(np.diff(mel_on), 0.03))), 0.0, 2.0) / 2.0)

    # Musical Figure-Ground Silence Tension (spatial heterogeneity of note activity across 16 time windows!)
    win_edges = np.linspace(0.0, total_dur + 1e-4, 17)
    win_cnts = np.histogram(mel_on, bins=win_edges)[0].astype(np.float64)
    fg_silence = float(np.std(win_cnts) / (np.mean(win_cnts) + 0.5))
    burstiness = float((np.std(iois) - np.mean(iois)) / (np.std(iois) + np.mean(iois) + 1e-6))
    tempo_proxy = float(np.clip(1.0 / (med_ioi + 0.05), 0.5, 10.0) / 10.0)
    phrase_rest = float(np.mean(iois > 2.4 * med_ioi))
    r_ac = float(np.corrcoef(iois[:-2], iois[2:])[0, 1]) if len(iois) > 6 and np.std(iois[:-2]) > 1e-6 and np.std(iois[2:]) > 1e-6 else 0.0
    if math.isnan(r_ac):
        r_ac = 0.0

    # 4. Harmony & Polyphony Texture (11-D)
    poly_mean = float(np.mean(chord_sizes) / 4.0)
    poly_max = float(min(10, np.max(chord_sizes)) / 8.0)
    vp = max(1, vert_pairs)
    diss_frac = float(vert_diss / vp)
    cons_frac = float(vert_cons / vp)
    tri_vert = float(vert_tri / vp)
    m2_vert = float(vert_m2 / vp)
    # Chromatic mass: mass outside the best-fitting 7-note diatonic major/minor template!
    diat_mask = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.float64)
    best_diat = max(float(np.sum(pc_rot * np.roll(diat_mask, s))) for s in range(12))
    chrom_mass = float(1.0 - best_diat)
    bass_lead_sep = float((np.percentile(pitches, 90) - np.percentile(pitches, 10)) / 48.0)
    reg_low = float(np.mean(pitches < 52))
    reg_high = float(np.mean(pitches > 76))
    # Harmonic change rate: mean L1 pitch-class shift between consecutive 8-window slices
    n_sl = 8
    sl_hists = []
    for k in range(n_sl):
        t0_s = total_dur * k / n_sl
        t1_s = total_dur * (k + 1) / n_sl
        mk = (onsets >= t0_s) & (onsets < t1_s)
        if mk.any():
            h = np.bincount(pcs[mk], minlength=12).astype(np.float64)
            sl_hists.append(h / (h.sum() + 1e-8))
    harm_chg = float(np.mean([np.sum(np.abs(sl_hists[k+1] - sl_hists[k])) / 2.0 for k in range(len(sl_hists)-1)])) if len(sl_hists) >= 2 else 0.0

    vec = np.concatenate([
        pc_rot,
        iv_hist,
        np.array([iv_ent, iv_mean, contour_rev, pitch_range, pitch_std, bg_ent, rare_bg, ostinato_rep]),
        np.array([ioi_ent, ioi_cv, duple_frac, odd_frac, syncop, note_dens, legato_duty, fg_silence, burstiness, tempo_proxy, phrase_rest, r_ac]),
        np.array([poly_mean, poly_max, diss_frac, cons_frac, tri_vert, m2_vert, chrom_mass, bass_lead_sep, reg_low, reg_high, harm_chg]),
    ]).astype(np.float64)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def parse_midi_notes(mid_path: str) -> list[tuple[float, float, int]]:
    try:
        mid = mido.MidiFile(mid_path)
    except Exception:
        return []
    tpb = mid.ticks_per_beat or 480
    tempo = 500000  # default 120 bpm
    notes = []
    # Merge tracks cleanly while skipping drum channel 9
    abs_events = []
    for tr in mid.tracks:
        t_tick = 0
        for msg in tr:
            t_tick += msg.time
            if msg.type == "set_tempo":
                abs_events.append((t_tick, 0, msg))
            elif msg.type in ("note_on", "note_off") and getattr(msg, "channel", 0) != 9:
                abs_events.append((t_tick, 1, msg))
    abs_events.sort(key=lambda x: (x[0], x[1]))
    cur_tick = 0
    cur_sec = 0.0
    active = {}
    for tick, _, msg in abs_events:
        if tick > cur_tick:
            cur_sec += mido.tick2second(tick - cur_tick, tpb, tempo)
            cur_tick = tick
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            active[(msg.channel, msg.note)] = cur_sec
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if key in active:
                st = active.pop(key)
                notes.append((st, max(0.03, cur_sec - st), msg.note))
    return notes


def load_real_950_music_corpus():
    """Load ~950 real symbolic musical works from midi_canon (Classical), guitar_midi_corpus (Rock/Metal/Blues),
    and wjazzd.db (Weimar Jazz Database) with historical visionary-innovator vs. canonic-tradition labels!"""
    items = []  # dict(id, domain, artist, style, is_innovator, vec56)

    # Historical visionary-frontier innovators vs. canonic-baseline traditions across all 3 worlds:
    classical_innov = {"Debussy", "Wagner", "Sibelius"}  # harmonic/modal/symphonic frontier breakers
    classical_canon = {"Vivaldi", "Mozart", "Bach"}      # foundational baroque/classical baselines
    rock_innov = {"Jimi_Hendrix", "Tony_Iommi", "Eddie_Van_Halen", "Randy_Rhoads_Ozzy", "Dimebag_Pantera", "Marty_Megadeth", "Alexi_Laiho_COB", "Kirk_Hammett"}
    rock_canon = {"BB_King", "Eric_Clapton", "Bob_Marley", "Mark_Knopfler", "Carlos_Santana", "Gary_Moore"}
    jazz_innov = {"BEBOP", "POSTBOP", "FREE", "FUSION"}
    jazz_canon = {"TRADITIONAL", "SWING"}

    # 1. Classical MIDIs (300)
    for mp in sorted(glob.glob("/home/agy/.gemini/antigravity-cli/scratch/midi_canon/*/*.mid")):
        comp = Path(mp).parent.name
        notes = parse_midi_notes(mp)
        vec = extract_56d_from_notes(notes)
        if vec is not None:
            innov = 1 if comp in classical_innov else (0 if comp in classical_canon else -1)
            items.append(dict(id=Path(mp).stem, domain="Classical", artist=comp, style=comp, is_innovator=innov, vec=vec))

    # 2. Guitar / Rock / Metal / Blues MIDIs (211)
    for mp in sorted(glob.glob("/home/agy/.gemini/antigravity-cli/scratch/guitar_midi_corpus/bitmidi/*/*.mid")):
        art = Path(mp).parent.name
        notes = parse_midi_notes(mp)
        vec = extract_56d_from_notes(notes)
        if vec is not None:
            innov = 1 if art in rock_innov else (0 if art in rock_canon else -1)
            items.append(dict(id=Path(mp).stem, domain="RockMetal", artist=art, style=art, is_innovator=innov, vec=vec))

    # 3. Weimar Jazz Database (456 solos!)
    con = sqlite3.connect("/home/agy/.gemini/antigravity-cli/scratch/guitar_midi_corpus/wjazzd.db")
    cur = con.cursor()
    solos = cur.execute("SELECT melid, performer, title, style FROM solo_info").fetchall()
    for melid, perf, title, style in solos:
        rows = cur.execute("SELECT onset, duration, pitch FROM melody WHERE melid=? ORDER BY onset", (melid,)).fetchall()
        notes = [(float(o), float(d), int(round(p))) for o, d, p in rows if o is not None and d is not None and p is not None]
        vec = extract_56d_from_notes(notes)
        if vec is not None:
            st = (style or "").upper()
            innov = 1 if st in jazz_innov else (0 if st in jazz_canon else -1)
            items.append(dict(id=f"jazz_{melid}_{perf}", domain="Jazz", artist=perf or "Jazz", style=st, is_innovator=innov, vec=vec))
    con.close()
    return items


# =============================================================================
# WARM EXPRESSIVE MULTI-VOICE STEREO AUDIO SYNTHESIZER (ZERO HARSH BEEPS!)
# =============================================================================
SR = 44100


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def synth_voice(note_list: list[tuple[float, float, float, float]], total_dur: float, timbre: str = "rhodes", pan: float = 0.0) -> np.ndarray:
    """Render expressive stereo audio for notes [(onset_s, dur_s, midi_pitch, vel), ...]."""
    n_tot = int((total_dur + 1.4) * SR)
    buf = np.zeros(n_tot, dtype=np.float64)
    for onset, dur, mp, vel in note_list:
        i0 = int(onset * SR)
        d_s = max(0.06, dur + (0.65 if timbre in ("rhodes", "bell", "piano") else 0.25))
        n_s = int(d_s * SR)
        if i0 >= n_tot:
            continue
        n_s = min(n_s, n_tot - i0)
        t = np.arange(n_s, dtype=np.float64) / SR
        f0 = midi_to_hz(mp)

        if timbre == "rhodes":
            # Warm electric piano: fundamental + gentle decaying bell-like 2nd/3rd FM tine
            mod = 1.6 * np.exp(-t * 5.5) * np.sin(2 * np.pi * f0 * 2.0 * t)
            sig = np.sin(2 * np.pi * f0 * t + mod) + 0.28 * np.exp(-t * 3.2) * np.sin(2 * np.pi * f0 * 2.0 * t) + 0.10 * np.exp(-t * 8.0) * np.sin(2 * np.pi * f0 * 3.0 * t)
            env = (1.0 - np.exp(-t * 140.0)) * np.exp(-t * (1.8 / max(0.35, dur)))
        elif timbre == "piano":
            sig = (np.sin(2 * np.pi * f0 * t)
                   + 0.42 * np.exp(-t * 2.8) * np.sin(2 * np.pi * f0 * 2.001 * t)
                   + 0.22 * np.exp(-t * 5.0) * np.sin(2 * np.pi * f0 * 3.003 * t)
                   + 0.10 * np.exp(-t * 9.0) * np.sin(2 * np.pi * f0 * 4.008 * t))
            env = (1.0 - np.exp(-t * 220.0)) * np.exp(-t * (2.2 / max(0.3, dur)))
        elif timbre == "cello":
            # Warm bowed string with gentle vibrato + low-pass mellow sawtooth harmonics
            vib = 1.0 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * np.minimum(1.0, t / 0.25)
            ph = 2 * np.pi * np.cumsum(f0 * vib) / SR
            sig = sum((1.0 / (k ** 1.35)) * np.sin(k * ph) for k in range(1, 7))
            atk = np.minimum(1.0, t / 0.12)
            rel = np.exp(-np.maximum(0.0, t - dur) * 5.5)
            env = atk * rel
        elif timbre == "pluck":
            # Warm acoustic plucked string / harp
            sig = sum((0.8 ** (k - 1)) * np.exp(-t * (2.5 + 1.4 * k)) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 6))
            env = (1.0 - np.exp(-t * 300.0)) * np.exp(-t * 1.4)
        elif timbre == "bell":
            # Inharmonic resonant bronze chime (for subtle dimensional spikes!)
            partials = [(1.0, 1.0, 0.9), (2.0, 0.45, 1.8), (2.756, 0.35, 2.4), (4.07, 0.20, 3.6)]
            sig = sum(amp * np.exp(-t * dec) * np.sin(2 * np.pi * f0 * rat * t) for rat, amp, dec in partials)
            env = 1.0 - np.exp(-t * 260.0)
        elif timbre == "woodblock":
            # Crisp striated woodcut percussion pulse (for Textured-Ground Fusion!)
            sig = np.sin(2 * np.pi * f0 * t) * np.exp(-t * 28.0) + 0.5 * np.sin(2 * np.pi * f0 * 1.47 * t) * np.exp(-t * 42.0)
            env = 1.0 - np.exp(-t * 500.0)
        else:  # "pad" / warm synth
            sig = np.sin(2 * np.pi * f0 * t) + 0.35 * np.sin(2 * np.pi * f0 * 1.003 * t) + 0.22 * np.sin(2 * np.pi * f0 * 2.0 * t)
            env = np.minimum(1.0, t / 0.18) * np.exp(-np.maximum(0.0, t - dur) * 3.5)

        buf[i0:i0 + n_s] += vel * sig * env

    # Stereo panning + gentle warm stereo hall reverb (short multi-tap delay!)
    L = buf * math.cos((pan + 1.0) * math.pi / 4.0)
    R = buf * math.sin((pan + 1.0) * math.pi / 4.0)
    for delay_ms, gain in [(37, 0.22), (71, 0.15), (113, 0.10), (167, 0.06)]:
        d_samp = int(delay_ms * SR / 1000.0)
        if d_samp < len(L):
            L[d_samp:] += gain * R[:-d_samp]
            R[d_samp:] += gain * L[:-d_samp]
    return np.stack([L, R], axis=1)


def master_mix(tracks: list[np.ndarray]) -> np.ndarray:
    max_len = max(t.shape[0] for t in tracks)
    mix = np.zeros((max_len, 2), dtype=np.float64)
    for tr in tracks:
        mix[:tr.shape[0]] += tr
    # Gentle low-pass at 9kHz to remove digital harshness + soft limiter
    b, a = butter(2, 9000.0 / (0.5 * SR), btype="low")
    mix[:, 0] = filtfilt(b, a, mix[:, 0])
    mix[:, 1] = filtfilt(b, a, mix[:, 1])
    peak = np.max(np.abs(mix)) + 1e-8
    mix = np.tanh(mix / peak * 1.25) / math.tanh(1.25) * 0.88
    # Smooth 40ms fade-in and 300ms fade-out
    fi = min(int(0.04 * SR), len(mix))
    fo = min(int(0.30 * SR), len(mix))
    mix[:fi] *= np.linspace(0, 1, fi)[:, None]
    mix[-fo:] *= np.linspace(1, 0, fo)[:, None]
    return mix.astype(np.float32)


def render_pianoroll_thumb(all_notes: list[tuple[float, float, int]], total_dur: float, out_png: str, accent_col="#fbbf24"):
    """Render a clean zero-spoiler visual piano-roll thumbnail for each quiz card."""
    fig, ax = plt.subplots(figsize=(4.2, 2.2), dpi=130)
    fig.patch.set_facecolor("#020617")
    ax.set_facecolor("#020617")
    if all_notes:
        ps = [n[2] for n in all_notes]
        p_lo, p_hi = max(24, min(ps) - 4), min(96, max(ps) + 4)
        for on, dur, p in all_notes:
            ax.plot([on, on + max(0.08, dur)], [p, p], color=accent_col, linewidth=3.0, solid_capstyle="round", alpha=0.88)
        ax.set_ylim(p_lo, p_hi)
    ax.set_xlim(0, total_dur)
    ax.set_xticks([]); ax.set_yticks([])
    for sp_name in ax.spines.values():
        sp_name.set_visible(False)
    plt.tight_layout(pad=0.15)
    fig.savefig(out_png, dpi=130, facecolor="#020617")
    plt.close(fig)


# =============================================================================
# COMPOSE 16 SHANNON-FRONTIER MUSICAL PIECES (M01..M16) ACROSS 5 HYPOTHESES!
# =============================================================================
def build_16_music_pieces(lc_top_feats: list[tuple[str, float]]):
    pieces = []  # list of (hypothesis, subtype, desc, notes_for_56d, stereo_audio, total_dur)

    # --- 1. SUBTLE DIMENSIONAL SPIKES (4 — The Musical "Two-Stemmed Apple"!) ---
    # M_S1: Harmonic Spike — Calm Lydian-Major chamber waltz where bar 3 drops ONE alien b6/tritone chord!
    dur = 12.0
    beat = 0.50
    chords = [
        (0.0, [48, 55, 64, 67]),   # Cmaj
        (2.0, [45, 52, 60, 64]),   # Amin
        (4.0, [41, 48, 57, 60]),   # Fmaj
        (6.0, [42, 48, 56, 63]),   # SPIKE! F#dim7/Ab alien harmonic bend!
        (8.0, [43, 50, 59, 62]),   # Gmaj (uncanny resolution)
        (10.0, [48, 55, 64, 71]),  # Cmaj7
    ]
    pad_n, mel_n = [], []
    for t_c, ch in chords:
        for p in ch:
            pad_n.append((t_c, 1.9, p, 0.28))
    mel_seq = [
        (0.0, 0.9, 76), (1.0, 0.5, 74), (1.5, 0.5, 72),
        (2.0, 1.4, 71), (3.5, 0.5, 69),
        (4.0, 0.9, 72), (5.0, 0.9, 74),
        (6.0, 1.2, 75), (7.25, 0.7, 78),  # subtle alien Eb -> F# spike!
        (8.0, 1.4, 74), (9.5, 0.5, 71),
        (10.0, 1.8, 72),
    ]
    for on, d, p in mel_seq:
        mel_n.append((on, d, p, 0.55))
    all_n = [(o, d, int(p)) for o, d, p, _ in pad_n + mel_n]
    au = master_mix([synth_voice(pad_n, dur, "cello", -0.25), synth_voice(mel_n, dur, "piano", 0.20)])
    pieces.append(("SUBTLE_DIM_SPIKE_MUSIC", "harmonic_alien_bar_waltz", "Subtle harmonic dimensional spike: calm chamber waltz with one alien dim7/tritone pivot bar", all_n, au, dur))

    # M_S2: Metric Spike — Calm 4/4 plucked acoustic arpeggio where every 3rd bar folds cleanly into 7/8!
    dur = 12.2
    arp_p = [50, 57, 62, 66, 69, 66, 62, 57]  # D major 9 luminous pattern
    bass_n, pluck_n, bell_n = [], [], []
    t_cur = 0.0
    step = 0.22
    bar_i = 0
    while t_cur < 11.4:
        n_steps = 7 if (bar_i % 3 == 2) else 8  # SUBTLE 7/8 METRIC FOLD every 3rd bar!
        root = [50, 47, 45, 43][bar_i % 4]
        bass_n.append((t_cur, n_steps * step * 0.95, root, 0.42))
        for k in range(n_steps):
            p = arp_p[k % len(arp_p)] + (0 if bar_i % 2 == 0 else 2)
            pluck_n.append((t_cur + k * step, step * 1.4, p, 0.44 if k == 0 else 0.32))
        if bar_i % 3 == 2:
            bell_n.append((t_cur + 6 * step, 1.2, 81, 0.22))  # quiet chime marking the folded 7th eighth!
        t_cur += n_steps * step
        bar_i += 1
    all_n = [(o, d, int(p)) for o, d, p, _ in bass_n + pluck_n + bell_n]
    au = master_mix([synth_voice(bass_n, dur, "cello", -0.2), synth_voice(pluck_n, dur, "pluck", 0.25), synth_voice(bell_n, dur, "bell", -0.35)])
    pieces.append(("SUBTLE_DIM_SPIKE_MUSIC", "metric_7_8_fold_arpeggio", "Subtle metric dimensional spike: calm 4/4 acoustic arpeggio folding into 7/8 every 3rd bar", all_n, au, dur))

    # M_S3: Timbral/Inharmonic Spike — Delicate nocturnal Rhodes chords interrupted by ONE deep bronze chime!
    dur = 12.0
    rh_n, bl_n = [], []
    prog = [(0.0, [52, 59, 64, 66]), (3.0, [48, 55, 62, 64]), (6.0, [50, 57, 64, 67]), (9.0, [52, 59, 66, 71])]
    for t_c, ch in prog:
        for k, p in enumerate(ch):
            rh_n.append((t_c + k * 0.08, 2.7, p, 0.34))
    lead3 = [(0.6, 1.1, 74), (1.8, 1.0, 71), (3.5, 1.4, 72), (5.0, 0.8, 71), (6.5, 1.5, 76), (9.5, 2.2, 74)]
    for o, d, p in lead3:
        rh_n.append((o, d, p, 0.48))
    # Single uncanny inharmonic bell resonance at t=5.95s (shifted +0.35 semitone microtonal glint!)
    bl_n.append((5.95, 3.8, 69.35, 0.36))
    bl_n.append((10.2, 1.8, 81.35, 0.18))
    all_n = [(o, d, int(round(p))) for o, d, p, _ in rh_n + bl_n]
    au = master_mix([synth_voice(rh_n, dur, "rhodes", 0.1), synth_voice(bl_n, dur, "bell", -0.4)])
    pieces.append(("SUBTLE_DIM_SPIKE_MUSIC", "microtonal_bell_nocturne", "Subtle timbral/microtonal spike: nocturnal Rhodes study pierced by one +35c bronze chime", all_n, au, dur))

    # M_S4: Modal Shadow Spike — Warm major melody shadowed by a quiet Phrygian b2 bass counterpoint!
    dur = 12.0
    m4, b4 = [], []
    mel4 = [(0.0, 0.9, 69), (1.0, 0.9, 73), (2.0, 1.8, 76), (4.0, 0.9, 74), (5.0, 0.9, 73), (6.0, 1.8, 71),
            (8.0, 0.9, 73), (9.0, 0.9, 76), (10.0, 1.9, 81)]
    # A major melody vs sudden Bb (Phrygian b2!) bass shadow at bars 2 & 4
    bas4 = [(0.0, 1.9, 45), (2.0, 1.9, 46), (4.0, 1.9, 50), (6.0, 1.9, 46), (8.0, 1.9, 45), (10.0, 1.9, 45)]
    for o, d, p in mel4: m4.append((o, d, p, 0.52))
    for o, d, p in bas4: b4.append((o, d, p, 0.42))
    all_n = [(o, d, int(p)) for o, d, p, _ in m4 + b4]
    au = master_mix([synth_voice(m4, dur, "piano", 0.2), synth_voice(b4, dur, "cello", -0.3)])
    pieces.append(("SUBTLE_DIM_SPIKE_MUSIC", "phrygian_b2_shadow_duet", "Subtle modal shadow spike: luminous A-major melody shadowed by dark Bb (b2) cello counterpoint", all_n, au, dur))

    # --- 2. LAYER-CAKE PEELED VISIONS (3 — Maximizing the exact sparse layers Layer-Cake peeled from 950 real works!) ---
    # Emphasize high-CMI innovator axes: chromatic/tritone color, off-beat syncopation, silence figure-ground pockets, wide register!
    for idx_lc, (sd_lc, mode_name, scale_lc, tempo_s) in enumerate([
        (20101, "lc_peeled_tritone_silence", [0, 1, 4, 6, 7, 10, 11], 0.24),
        (20102, "lc_peeled_debussy_wholetone", [0, 2, 4, 6, 8, 10, 11], 0.28),
        (20103, "lc_peeled_coltrane_syncop", [0, 2, 3, 6, 7, 9, 10], 0.20),
    ]):
        rng = np.random.default_rng(sd_lc)
        dur = 12.0
        lead_n, bass_n = [], []
        t_c = 0.0
        phrase_i = 0
        while t_c < 11.2:
            # Deliberate Figure-Ground silence pocket every 2nd phrase (quiet void + crisp dramatic entry!)
            if phrase_i % 3 == 2:
                t_c += 1.05
                phrase_i += 1
                continue
            root = 43 + int(rng.choice([0, 3, 6, 8]))
            bass_n.append((t_c, 1.4, root, 0.42))
            # Syncopated off-beat rhythmic gesture with dramatic octave/tritone leap + stepwise resolution
            n_notes = int(rng.integers(4, 7))
            cur_deg = int(rng.integers(0, len(scale_lc)))
            for k in range(n_notes):
                if t_c > 11.3: break
                # Mix crisp steps + occasional wide tritone/m7 leap (Layer-Cake innovator signature!)
                step_sz = int(rng.choice([-1, 1, 2, -2, 4, -3], p=[0.22, 0.22, 0.16, 0.16, 0.14, 0.10]))
                cur_deg = (cur_deg + step_sz) % len(scale_lc)
                oct_off = 60 if k % 4 != 3 else 72
                p = oct_off + scale_lc[cur_deg]
                d_n = float(rng.choice([tempo_s * 0.75, tempo_s * 1.5, tempo_s * 2.25]))
                lead_n.append((t_c, d_n * 0.9, p, 0.50 if k == 0 else 0.38))
                t_c += d_n
            phrase_i += 1
        all_n = [(o, d, int(p)) for o, d, p, _ in lead_n + bass_n]
        tim = ["rhodes", "piano", "pluck"][idx_lc]
        au = master_mix([synth_voice(lead_n, dur, tim, 0.22), synth_voice(bass_n, dur, "cello", -0.25)])
        pieces.append(("LAYER_CAKE_PEELED_VISION", mode_name, f"Layer-Cake peeled innovator vision ({mode_name}): chromatic/tritone color + syncopation + silence voids", all_n, au, dur))

    # --- 3. TEXTURED-GROUND FUSION (3 — The Musical "Woodcut Apples"!) ---
    # Crisp, directionally coherent striated ostinato ground + warm lyrical organic melody floating above!
    for idx_tg, (name_tg, ost_step, ost_pitches, mel_pitches, mel_timbre) in enumerate([
        ("woodblock_5_8_lyrical_cello", 0.19, [55, 62, 55, 59, 62],
         [(0.4, 2.2, 69), (2.8, 1.8, 72), (5.0, 2.4, 71), (7.6, 1.8, 74), (9.6, 2.1, 76)], "cello"),
        ("striated_harp_drone_rhodes", 0.16, [48, 55, 53, 55, 48, 55],
         [(0.8, 1.9, 72), (3.0, 1.5, 75), (4.8, 2.2, 74), (7.3, 1.9, 79), (9.5, 2.2, 72)], "rhodes"),
        ("polyrhythm_grain_piano_song", 0.21, [45, 52, 45, 51, 52, 45, 52],
         [(0.5, 1.6, 76), (2.4, 1.8, 74), (4.5, 2.0, 72), (6.9, 1.7, 71), (8.9, 2.6, 69)], "piano"),
    ]):
        dur = 12.0
        ost_n, mel_n = [], []
        t_c = 0.0; k = 0
        while t_c < 11.6:
            p = ost_pitches[k % len(ost_pitches)]
            ost_n.append((t_c, ost_step * 0.65, p, 0.26 if k % len(ost_pitches) == 0 else 0.17))
            t_c += ost_step; k += 1
        for o, d, p in mel_pitches:
            mel_n.append((o, d, p, 0.58))
        all_n = [(o, d, int(p)) for o, d, p, _ in ost_n + mel_n]
        gtim = "woodblock" if idx_tg == 0 else "pluck"
        au = master_mix([synth_voice(ost_n, dur, gtim, -0.35), synth_voice(mel_n, dur, mel_timbre, 0.28)])
        pieces.append(("TEXTURED_GROUND_FUSION", name_tg, f"Textured-ground fusion ({name_tg}): striated rhythmic ostinato ground + warm floating melody", all_n, au, dur))

    # --- 4. RANDOM FEATURE-SPACE MUSIC STARTS (4 — Unguided Random Coordinates in Music Feature Space!) ---
    rng_rm = np.random.default_rng(20400)
    for k_r in range(4):
        dur = 12.0
        # Sample a completely RANDOM 6-note pitch-class set, random pulse grid, random silence ratio, random timbres!
        pcs_rand = sorted(rng_rm.choice(12, size=int(rng_rm.integers(5, 8)), replace=False).tolist())
        base_step = float(rng_rm.uniform(0.16, 0.34))
        rest_prob = float(rng_rm.uniform(0.18, 0.42))
        chord_prob = float(rng_rm.uniform(0.15, 0.50))
        tim1 = str(rng_rm.choice(["rhodes", "piano", "pluck", "cello"]))
        tim2 = str(rng_rm.choice(["cello", "bell", "pad", "pluck"]))
        v1_n, v2_n = [], []
        t_c = 0.0
        cur_i = int(rng_rm.integers(0, len(pcs_rand)))
        while t_c < 11.4:
            if rng_rm.random() < rest_prob:
                t_c += base_step * float(rng_rm.choice([1.0, 1.5, 2.0]))
                continue
            cur_i = (cur_i + int(rng_rm.choice([-2, -1, 0, 1, 2, 3]))) % len(pcs_rand)
            oct_r = int(rng_rm.choice([48, 60, 72], p=[0.20, 0.55, 0.25]))
            p = oct_r + pcs_rand[cur_i]
            d_n = base_step * float(rng_rm.choice([0.75, 1.0, 1.5, 2.5]))
            v1_n.append((t_c, d_n * 0.9, p, float(rng_rm.uniform(0.32, 0.55))))
            if rng_rm.random() < chord_prob:
                p2 = 48 + pcs_rand[(cur_i + 2) % len(pcs_rand)]
                v2_n.append((t_c, d_n * 1.4, p2, 0.30))
            t_c += d_n
        all_n = [(o, d, int(p)) for o, d, p, _ in v1_n + v2_n]
        au = master_mix([synth_voice(v1_n, dur, tim1, 0.25), synth_voice(v2_n, dur, tim2, -0.25)])
        pieces.append(("RANDOM_FEATURE_SPACE_MUSIC", f"random_music_coord_{k_r+1}", f"Unguided random music feature coordinate #{k_r+1} (pcs={pcs_rand}, step={base_step:.2f}s, {tim1}+{tim2})", all_n, au, dur))

    # --- 5. STEALTH MUSIC SLOP / CLICHÉ ANCHORS (ONLY 2 = 12.5%!) ---
    # Anchor 1: Ultra-generic corporate I-V-vi-IV major pop-elevator loop (zero risk!)
    dur = 12.0
    pop_ch = [[48, 55, 60, 64], [43, 50, 55, 59], [45, 52, 57, 60], [41, 48, 53, 57]]
    pop_n = []
    for bar in range(6):
        ch = pop_ch[bar % 4]
        t0_b = bar * 2.0
        for sub in range(4):
            for p in ch:
                pop_n.append((t0_b + sub * 0.5, 0.44, p, 0.28))
            pop_n.append((t0_b + sub * 0.5, 0.42, ch[sub % 4] + 12, 0.38))
    all_n = [(o, d, int(p)) for o, d, p, _ in pop_n]
    au = master_mix([synth_voice(pop_n, dur, "pad", 0.0)])
    pieces.append(("STEALTH_MUSIC_SLOP", "corporate_four_chord_loop", "Stealth music cliché: mechanical I-V-vi-IV corporate elevator loop", all_n, au, dur))

    # Anchor 2: Cluttered hyper-busy directionless chromatic machine-gun slop!
    rng_sl = np.random.default_rng(20999)
    sl_n = []
    for k in range(110):
        t_k = k * 0.105
        p_k = int(rng_sl.integers(40, 88))
        sl_n.append((t_k, 0.09, p_k, 0.42))
    all_n = [(o, d, int(p)) for o, d, p, _ in sl_n]
    au = master_mix([synth_voice(sl_n, dur, "piano", 0.0)])
    pieces.append(("STEALTH_MUSIC_SLOP", "chaotic_chromatic_spam", "Stealth music slop: relentless uniform random pitch spam (no figure-ground or form)", all_n, au, dur))

    assert len(pieces) == 16
    return pieces


def main():
    t0 = time.time()
    print(f"=== STAGE 20: HIGH-D SYMBOLIC MUSIC MANIFOLD + LAYER-CAKE (`autoseed_graph` v{ag.__version__}) + BLIND MUSIC QUIZ (M01–M16) ===", flush=True)

    # 1. Load & Featurize ~950 Real Historical Works across Classical, Rock/Metal, and Jazz!
    corpus = load_real_950_music_corpus()
    dom_cnt = Counter(it["domain"] for it in corpus)
    print(f"  Parsed N = {len(corpus)} real symbolic works! Breakdown: {dict(dom_cnt)}", flush=True)

    X_all = np.stack([it["vec"] for it in corpus], axis=0)  # (N, 56)
    sc_all = StandardScaler().fit(X_all)
    Z_all = sc_all.transform(X_all)

    # 2. Strict 5-Fold CV: Historical Visionary Innovators vs. Canonic Baselines!
    labeled = [i for i, it in enumerate(corpus) if it["is_innovator"] in (0, 1)]
    X_lab = X_all[labeled]
    y_lab = np.array([corpus[i]["is_innovator"] for i in labeled], dtype=np.float64)
    print(f"  Historical Innovator vs. Canon benchmark: N = {len(y_lab)} works (Innovators={int(y_lab.sum())}, Canon={int((1-y_lab).sum())})", flush=True)

    # Compare: (a) Coarse 6-scalar Spotify-like subset vs (b) Monolithic 56-D L2 vs (c) New Layer-Cake (Hard / SoftFloor / Backtrack)!
    coarse_idx = [FEAT_NAMES_56.index(c) for c in ["tempo_proxy", "note_density", "pitch_range", "poly_mean", "legato_duty", "ioi_cv"]]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)

    cv_preds = {
        "Coarse_6D_SpotifyProxy": np.zeros(len(y_lab)),
        "Monolithic_56D_L2": np.zeros(len(y_lab)),
        "LayerCake_56D_NoHyp": np.zeros(len(y_lab)),
        "LayerCake_56D_Hyp": np.zeros(len(y_lab)),
        "LayerCake_56D_SoftFloor": np.zeros(len(y_lab)),
    }
    lc_n_feats = {k: [] for k in ("LayerCake_56D_NoHyp", "LayerCake_56D_Hyp", "LayerCake_56D_SoftFloor")}

    for fold_i, (tr, te) in enumerate(skf.split(X_lab, y_lab)):
        sc_f = StandardScaler().fit(X_lab[tr])
        Ftr, Fte = sc_f.transform(X_lab[tr]), sc_f.transform(X_lab[te])

        cv_preds["Coarse_6D_SpotifyProxy"][te] = LogisticRegression(C=0.5, max_iter=500).fit(Ftr[:, coarse_idx], y_lab[tr]).predict_proba(Fte[:, coarse_idx])[:, 1]
        cv_preds["Monolithic_56D_L2"][te] = LogisticRegression(C=0.25, max_iter=500).fit(Ftr, y_lab[tr]).predict_proba(Fte)[:, 1]
        for name, kw in [
            ("LayerCake_56D_NoHyp",     dict(soft_floor=False, backtrack=True,  hypersphere_compress=False)),
            ("LayerCake_56D_Hyp",       dict(soft_floor=False, backtrack=True,  hypersphere_compress=True)),
            ("LayerCake_56D_SoftFloor", dict(soft_floor=True,  backtrack=False, hypersphere_compress=False, soft_floor_temp=2.5)),
        ]:
            fit = layer_cake_fit_binary(
                Ftr, y_lab[tr], val_mode="auto", max_layers=10, per_layer_k=3,
                joint_solve=True, l2_reg=0.5, n_null=79, alpha=0.05, seed=2000 + fold_i, **kw
            )
            ids = fit["active_ids"]
            lc_n_feats[name].append(len(ids))
            cv_preds[name][te] = sigmoid(fit["bias"] + (Fte[:, ids] @ fit["weights"] if ids else 0.0))

    cv_summary = {}
    print("\n  === 5-FOLD CV: HISTORICAL MUSIC INNOVATORS VS CANON (N = %d REAL WORKS!) ===" % len(y_lab), flush=True)
    for k, preds in cv_preds.items():
        auc = float(roc_auc_score(y_lab, preds))
        nf = float(np.mean(lc_n_feats[k])) if k in lc_n_feats else (6.0 if "_6D_" in k else 56.0)
        cv_summary[k] = dict(roc_auc=round(auc, 4), mean_features=round(nf, 1))
        print(f"    {k:26s} | 5-Fold ROC-AUC = {auc:.4f} | Mean active features = {nf:4.1f} / 56", flush=True)

    # Full-corpus Layer-Cake Peel (without over-zeroing hypersphere so all causal layers stay legible!)
    sc_lab = StandardScaler().fit(X_lab)
    fit_music_lc = layer_cake_fit_binary(
        sc_lab.transform(X_lab), y_lab, val_mode="auto", max_layers=10, per_layer_k=3,
        joint_solve=True, l2_reg=0.5, n_null=149, alpha=0.05,
        hypersphere_compress=False, backtrack=True, seed=2026,
    )
    lc_top_feats = sorted(
        [(FEAT_NAMES_56[i], round(float(w), 4)) for i, w in zip(fit_music_lc["active_ids"], fit_music_lc["weights"])],
        key=lambda x: -abs(x[1]),
    )
    print(f"\n  === NEW LAYER-CAKE PEELED CAUSAL MUSIC DIMENSIONS ({len(lc_top_feats)}/56 features, hyp_zeroed={fit_music_lc.get('n_hypersphere_zeroed', 0)}, stop={fit_music_lc['stop_reason']}) ===", flush=True)
    for fn, wv in lc_top_feats[:14]:
        print(f"    w={wv:+.4f}  {fn}", flush=True)

    # 3. Compose & Synthesize 16 Playable Stereo MP3 Pieces (M01..M16)!
    pieces_raw = build_16_music_pieces(lc_top_feats)
    rng_sh = np.random.default_rng(20261230)
    order = rng_sh.permutation(16).tolist()

    # Fit 2D PCA on all ~950 real historical works for the interactive Explorer Map!
    pca2 = PCA(n_components=2, random_state=42).fit(Z_all)
    proj_corp = pca2.transform(Z_all)
    p_lo, p_hi = np.percentile(proj_corp, 2, axis=0), np.percentile(proj_corp, 98, axis=0)
    proj_corp_n = np.clip(2.0 * (proj_corp - p_lo) / (p_hi - p_lo + 1e-6) - 1.0, -1.15, 1.15)

    # Automated Zero-Shot Music Visionarity Caller (High-D 56-D Bulge + Layer-Cake Innovator Score + Rhythmic Figure-Ground!)
    # Compute kNN distance in 56-D space from Canonic baseline works
    Z_canon = sc_all.transform(X_all[[i for i, it in enumerate(corpus) if it["is_innovator"] == 0]])
    answer_key_m = {}
    m_proj_list = []

    print("\n  === BLIND MUSIC QUIZ (M01..M16) SYNTHESIS & AUTOMATED CALLER SCORES ===", flush=True)
    for pos, orig_i in enumerate(order):
        code = f"M{pos + 1:02d}"
        hyp, stype, desc, notes_56, stereo_au, dur_s = pieces_raw[orig_i]
        mp3_path = os.path.join(AUDIO_DIR, f"{code}.mp3")
        sf.write(mp3_path, stereo_au, SR, format="MP3")
        thumb_path = os.path.join(THUMB_DIR, f"{code}.png")
        render_pianoroll_thumb(notes_56, dur_s, thumb_path)

        vec56 = extract_56d_from_notes(notes_56)
        if vec56 is None:
            vec56 = np.zeros(56, dtype=np.float64)
        z_m = sc_all.transform(vec56[None])[0]
        # 56-D High-D kNN distance from Canonic tradition
        dists_c = np.linalg.norm(Z_canon - z_m[None, :], axis=1) / math.sqrt(56.0)
        knn5_canon = float(np.mean(np.sort(dists_c)[:5]))
        # Layer-Cake Innovator Probability
        zm_lab = sc_lab.transform(vec56[None])[0]
        p_lc = float(sigmoid(fit_music_lc["bias"] + (zm_lab[fit_music_lc["active_ids"]] @ fit_music_lc["weights"] if fit_music_lc["active_ids"] else 0.0)))
        # Musical Figure-Ground Silence & Anti-Spam Discipline
        fg_sil = float(vec56[FEAT_NAMES_56.index("fg_silence_tension")])
        ioi_ent = float(vec56[FEAT_NAMES_56.index("ioi_entropy")])
        iv_ent = float(vec56[FEAT_NAMES_56.index("iv_entropy")])
        chrom = float(vec56[FEAT_NAMES_56.index("chromatic_mass")])
        # Penalize robotic zero-entropy loops (ioi_ent < 0.05) AND pure white-noise spam (iv_ent > 0.92 & fg_sil < 0.15)
        anti_slop = 1.0
        if ioi_ent < 0.08:
            anti_slop *= 0.45
        if iv_ent > 0.88 and fg_sil < 0.25:
            anti_slop *= 0.40
        s_ood = float(1.0 - math.exp(-max(0.0, knn5_canon - 0.55) / 0.65))
        s_fg = float(np.clip(fg_sil / 0.65, 0.0, 1.0))
        raw_m = anti_slop * (0.40 * p_lc + 0.35 * s_ood + 0.25 * s_fg)
        pct_m = float(np.clip(100.0 * sigmoid(5.5 * (raw_m - 0.46)), 5.0, 96.0))

        pm = np.clip(2.0 * (pca2.transform(z_m[None])[0] - p_lo) / (p_hi - p_lo + 1e-6) - 1.0, -1.15, 1.15)
        m_proj_list.append((code, hyp, pm))
        answer_key_m[code] = dict(
            code=code, hypothesis=hyp, subtype=stype, description=desc,
            caller_pct=round(pct_m, 1), p_layer_cake=round(p_lc, 4),
            knn5_canon_56d=round(knn5_canon, 3), fg_silence=round(fg_sil, 3),
            ioi_entropy=round(ioi_ent, 3), iv_entropy=round(iv_ent, 3), chromatic_mass=round(chrom, 3),
            pca_xy=[round(float(pm[0]), 3), round(float(pm[1]), 3)],
            file_kb=round(os.path.getsize(mp3_path) / 1024.0, 1),
        )
        print(f"    {code} | {hyp:26s} | Caller={pct_m:5.1f}% (LC={p_lc*100:4.0f}%, kNN56={knn5_canon:.2f}, FG={fg_sil:.2f}) | {os.path.getsize(mp3_path)/1024:.0f}KB | {stype}", flush=True)

    # Save HIDDEN answer key (never embedded in quiz HTML!)
    key_path = os.path.join(OUT_DIR, "visionary_music_v1_answer_key_DO_NOT_PEEK.json")
    with open(key_path, "w") as f:
        json.dump(dict(
            runtime_sec=round(time.time() - t0, 1),
            n_real_corpus=len(corpus),
            domain_counts=dict(dom_cnt),
            cv_innovator_vs_canon=cv_summary,
            layer_cake_peeled_features=lc_top_feats,
            items=answer_key_m,
        ), f, indent=2)

    # Save public historical 2D PCA map subsample (180 real Classical/Jazz/Rock works) for the WebAudio Random Explorer!
    rng_map = np.random.default_rng(2077)
    sub_pts = []
    for dom in ("Classical", "Jazz", "RockMetal"):
        d_idxs = [i for i, it in enumerate(corpus) if it["domain"] == dom]
        pick = rng_map.choice(d_idxs, size=min(60, len(d_idxs)), replace=False)
        for i in pick:
            sub_pts.append(dict(
                domain=dom, artist=corpus[i]["artist"], style=corpus[i]["style"],
                xy=[round(float(proj_corp_n[i, 0]), 3), round(float(proj_corp_n[i, 1]), 3)],
            ))
    with open(os.path.join(OUT_DIR, "music_manifold_pca_public.json"), "w") as f:
        json.dump(dict(n_real_corpus=len(corpus), top_lc_features=lc_top_feats[:8], points=sub_pts), f, indent=2)

    # Generate 3-panel Stage 20 Scientific Figure (`stage20_music_layer_cake_manifold.png`)
    plt.rcParams.update({"figure.facecolor": "#faf9f5", "axes.facecolor": "#ffffff", "axes.edgecolor": "#222222", "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(20.4, 6.3), dpi=200)
    fig.suptitle(f"Stage 20: High-D 56-D Symbolic Music Manifold (N = {len(corpus)} Real Works) & Updated `autoseed_graph.layer_cake` (cd3afff)", fontsize=13.4, fontweight="bold", y=0.985)

    # Panel 1: 5-Fold CV ROC-AUC (Coarse 6-D vs Monolithic 56-D vs New Layer-Cake!)
    ax = axes[0]
    m_keys = ["Coarse_6D_SpotifyProxy", "Monolithic_56D_L2", "LayerCake_56D_NoHyp", "LayerCake_56D_Hyp", "LayerCake_56D_SoftFloor"]
    m_lbls = ["Coarse 6-D\nSpotify Proxy", "Monolithic\n56-D L2", "Layer-Cake\nBacktrack (NoHyp)", "Layer-Cake\n+ Hypersphere", "Layer-Cake\nSoftFloor"]
    aucs = [cv_summary[k]["roc_auc"] for k in m_keys]
    nfs = [cv_summary[k]["mean_features"] for k in m_keys]
    cols = ["#64748b", "#3b82c4", "#d97706", "#059669", "#7c3aed"]
    bars = ax.bar(range(len(m_keys)), aucs, color=cols, edgecolor="#ffffff")
    for b, v, nf in zip(bars, aucs, nfs):
        ax.text(b.get_x()+b.get_width()/2, v + 0.015, f"{v:.3f}\n({nf:.0f}f)", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(range(len(m_keys))); ax.set_xticklabels(m_lbls, fontsize=8.0, fontweight="bold")
    ax.set_ylabel("5-Fold CV ROC-AUC (Innovators vs Canon)", fontsize=10, fontweight="bold")
    ax.set_title("High-D Symbolic Music + New Layer-Cake", fontsize=11.2, fontweight="bold", pad=10)
    ax.set_ylim(0.50, 1.08); ax.grid(axis="y", alpha=0.25)

    # Panel 2: Top Peeled Causal Music Dimensions discovered by Layer-Cake!
    ax = axes[1]
    top10 = lc_top_feats[:10][::-1]
    names10 = [x[0] for x in top10]
    w10 = [x[1] for x in top10]
    c10 = ["#059669" if w > 0 else "#dc2626" for w in w10]
    ax.barh(range(len(top10)), w10, color=c10, edgecolor="#ffffff")
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    ax.set_yticks(range(len(top10))); ax.set_yticklabels(names10, fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Layer-Cake Weight (+ Innovator / - Canonic)", fontsize=9.8, fontweight="bold")
    ax.set_title(f"Top {len(top10)} Causal Layers Peeled ({len(lc_top_feats)}/56 active)", fontsize=11.2, fontweight="bold", pad=10)
    ax.grid(axis="x", alpha=0.25)

    # Panel 3: 2D PCA Map of all ~950 Real Works (Classical, Jazz, Rock/Metal) + Blind M01..M16 positions!
    ax = axes[2]
    d_cols = {"Classical": ("#3b82c4", "Classical (300)"), "Jazz": ("#059669", "Weimar Jazz (456)"), "RockMetal": ("#d97706", "Rock/Metal (211)")}
    for dom, (col, lbl) in d_cols.items():
        idxs = [i for i, it in enumerate(corpus) if it["domain"] == dom]
        ax.scatter(proj_corp_n[idxs, 0], proj_corp_n[idxs, 1], s=18, color=col, alpha=0.45, label=lbl, edgecolors="none")
    for code, hyp, pm in m_proj_list:
        ax.scatter(pm[0], pm[1], s=55, color="#111111", marker="*", zorder=5)
    ax.scatter([], [], s=55, color="#111111", marker="*", label="Blind Quiz M01–M16")
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ax.set_xlabel("56-D Music Manifold PC1", fontsize=10, fontweight="bold")
    ax.set_ylabel("56-D Music Manifold PC2", fontsize=10, fontweight="bold")
    ax.set_title("56-D Real Music Manifold (967 Historical Works)", fontsize=11.2, fontweight="bold", pad=10)
    ax.grid(alpha=0.22); ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig_path = os.path.join(OUT_DIR, "stage20_music_layer_cake_manifold.png")
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    shutil.copy2(fig_path, os.path.join(ART_DIR, "stage20_music_layer_cake_manifold.png"))
    print(f"\nSaved Stage 20 Figure -> {fig_path} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
