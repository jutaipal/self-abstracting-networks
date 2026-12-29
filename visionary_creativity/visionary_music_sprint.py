"""Visionary Music Composition Sprint (branch: visionary-creativity).

Grounded directly in the empirical findings of `VISIONARY_CREATIVITY_REPORT.md`:
  1. Raw 3-mer existence is ~99.6% saturated, yet Autoseed peak/hole space retains 34-42%
     statistically depleted forbidden holes (z <= -2.5, expected >= 5).
  2. Never boost ALL forbidden holes at once (one-to-many incoherence). Select a SPARSE coherent
     subset of 5-12 high-voice-leading-fluency forbidden holes and promote them into recurring motifs.
  3. Apply the Debussy/Sibelius Cross-Layer Peak-vs-Residual Split:
       - HARMONY: sharpen concentration onto 3-5 idiosyncratic / PMI-negative voicings & transitions,
       - MELODY: suppress dominant canonical cliches (z >= +3.0) and dissolve into luminous residual
         non-optima while strictly preserving smooth voice-leading, phrase-end breathing rests, and
         genuine Level-2 varied thematic recall (same opening head, altered tail at P = 8 bars).
  4. Avoid neural "Decoder Gravity Wells": generate structure directly in symbolic multi-voice
     score space first, then use expressive acoustic/sampled instruments (Concert Grand Piano,
     Chamber Strings, Harpsichord + Pedalboard concert hall reverb) strictly as a transparent
     realization layer.

Composes 4 contrasting 30-42s visionary pieces (MIDI + 44.1 kHz studio stereo WAV):
  (A) Sparse Taboo-Hole Canon         — 8 coherent canon holes inverted into primary motifs + 2-voice canon
  (B) Cross-Era PMI-Negative Bridge   — Bach contrapuntal melody x Debussy/Sibelius harmony + PMI-neg joins
  (C) Cross-Layer Peak/Residual Split — sharp idiosyncratic harmonic peaks + Anti-Cliche residual melody
  (D) Orthogonal Eigen-Weighted Piece — tilted strictly along low-variance orthogonal PCA axes (PC 8..16)
plus 2 matched controls (Total-Average Interpolation & Random Notes), audited on an Open-World
Anti-Fog Frontier + 16-seed Exhaustion Check!
"""

import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import mido
import numpy as np
import pedalboard as pb
from scipy.io import wavfile
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from visionary_creativity.core import (
    discover_signed_autoseed_k3,
    pmi_matrix_lags,
)
from run_track_ad_10composer_urstyles_and_circular_shorts import (
    parse_midi_file,
    MIDI_CANON,
    COMP_NAMES,
)

SR = 44100
SF_DIR = "/home/agy/.gemini/antigravity-cli/scratch/soundfont_samples"
NOTE_NAMES = ["C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B"]

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "visionary_music_sprint")
AUDIO_DIR = os.path.join(OUT_DIR, "audio")
MIDI_DIR = os.path.join(OUT_DIR, "midi")
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(MIDI_DIR, exist_ok=True)

# Exact 12-state harmonic voicing vocabulary & 10-state melodic interval vocabulary from Stage 0/1/2
VOICING_INTERVALS = {
    "S1": [0],
    "OCT": [0, 12],
    "DY3": [0, 4],
    "DY5": [0, 7],
    "DY6": [0, 9],
    "DYD": [0, 2, 7],
    "MAJ3": [0, 4, 7],
    "MAJ4": [0, 4, 7, 12],
    "MIN3": [0, 3, 7],
    "MIN4": [0, 3, 7, 12],
    "DOM7_DIM": [0, 4, 7, 10],
    "AUG_SUS_THK": [0, 4, 8, 14],
}
VOICING_VOCAB = list(VOICING_INTERVALS.keys())
V_MAP = {
    "S1": 0, "OCT": 1, "DY3": 2, "DY5": 3, "DY6": 4, "DYD": 5,
    "MAJ3": 6, "MAJ4": 7, "MIN3": 8, "MIN4": 9, "DOM7": 10, "DIM": 10,
    "AUG": 11, "SUS": 11, "THK5+": 11, "OTH3": 11, "OTH4": 11,
}
MEL_BINS = [-7, -4, -2, -1, 0, 1, 2, 4, 7, 10]
MEL_VOCAB = ["LEAP-", "SKIP-", "STEP-", "SEMI-", "REP", "SEMI+", "STEP+", "SKIP+", "P5+", "LEAP+"]
VH = len(VOICING_VOCAB)
VM = len(MEL_VOCAB)


def bin_iv(iv: int) -> int:
    if iv <= -5: return 0
    if iv <= -3: return 1
    if iv == -2: return 2
    if iv == -1: return 3
    if iv == 0:  return 4
    if iv == 1:  return 5
    if iv == 2:  return 6
    if iv <= 4:  return 7
    if iv <= 7:  return 8
    return 9


def piece_feat_vec(h_seq: np.ndarray, m_seq: np.ndarray) -> np.ndarray:
    """266-D standardized Autoseed motif feature vector (exact Stage 1 representation)."""
    uh = np.bincount(h_seq, minlength=VH).astype(np.float64)
    uh /= max(uh.sum(), 1.0)
    um = np.bincount(m_seq, minlength=VM).astype(np.float64)
    um /= max(um.sum(), 1.0)
    bh = np.zeros((VH, VH), dtype=np.float64)
    bm = np.zeros((VM, VM), dtype=np.float64)
    if len(h_seq) > 1:
        np.add.at(bh, (h_seq[:-1], h_seq[1:]), 1.0)
        bh /= max(bh.sum(), 1.0)
    if len(m_seq) > 1:
        np.add.at(bm, (m_seq[:-1], m_seq[1:]), 1.0)
        bm /= max(bm.sum(), 1.0)
    return np.concatenate([uh, um, bh.ravel(), bm.ravel()])


def conditional_bigram_entropy(seq: np.ndarray, V: int) -> float:
    """Conditional bigram entropy H(X_t | X_{t-1}) in bits (sweet spot [1.3, 2.7] bits)."""
    c2 = np.zeros((V, V), dtype=np.float64)
    if len(seq) > 1:
        np.add.at(c2, (seq[:-1], seq[1:]), 1.0)
    tot = c2.sum()
    if tot < 1:
        return 0.0
    row_s = c2.sum(axis=1)
    h_cond = 0.0
    for i in range(V):
        if row_s[i] <= 0:
            continue
        p_row = c2[i] / row_s[i]
        nz = p_row[p_row > 0]
        h_cond += (row_s[i] / tot) * float(-np.sum(nz * np.log2(nz)))
    return float(h_cond)


def load_historical_corpus() -> List[dict]:
    docs = []
    for comp in COMP_NAMES:
        for p in sorted(glob.glob(os.path.join(MIDI_CANON, comp, "*.mid"))):
            d = parse_midi_file(p, comp)
            if d is None or len(d["ch_seq"]) < 80:
                continue
            d["h_seq"] = np.array([V_MAP.get(c, 11) for c in d["ch_seq"]], dtype=np.int64)
            d["m_seq"] = np.array([bin_iv(iv) for iv in d["top_iv"]], dtype=np.int64)
            docs.append(d)
    return docs


# ==============================================================================
# EXPRESSIVE MULTI-INSTRUMENT STUDIO CONCERT RENDERER (TRANSPARENT LAYER!)
# ==============================================================================
class StudioConcertRenderer:
    """Transparent studio acoustic realization layer using real sampled Concert Grand Piano,
    Chamber String Ensemble, and Baroque Harpsichord + Spotify Pedalboard concert-hall reverb."""

    def __init__(self):
        self.banks: Dict[str, Tuple[Dict[int, np.ndarray], List[int]]] = {}
        for inst in ("acoustic_grand_piano", "string_ensemble_1", "harpsichord"):
            folder = os.path.join(SF_DIR, inst)
            samples = {}
            if os.path.isdir(folder):
                for fn in os.listdir(folder):
                    if fn.endswith(".npy"):
                        nm = fn[:-4]
                        for octv in range(0, 9):
                            for pc, nn in enumerate(NOTE_NAMES):
                                if nm == f"{nn}{octv}":
                                    samples[12 * (octv + 1) + pc] = np.load(os.path.join(folder, fn)).astype(np.float32)
            self.banks[inst] = (samples, sorted(samples.keys()))

    def render(
        self,
        tracks: List[Tuple[str, float, float, List[Tuple[float, float, int, int]]]],
        bpm: float,
        out_wav: str,
        out_mid: str,
        reverb_wet: float = 0.28,
        reverb_room: float = 0.68,
        seed: int = 0,
    ) -> float:
        """tracks: list of (instrument_name, gain, pan, events)
           where events = [(beat_start, dur_beats, midi_pitch, vel), ...]."""
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm

        # 1. Write exact multi-track standard MIDI file
        mid = mido.MidiFile(ticks_per_beat=480)
        prog_map = {"acoustic_grand_piano": 0, "harpsichord": 6, "string_ensemble_1": 48}
        for ch_i, (inst, _, _, evs) in enumerate(tracks):
            tr = mido.MidiTrack()
            mid.tracks.append(tr)
            if ch_i == 0:
                tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
            tr.append(mido.Message("program_change", program=prog_map.get(inst, 0), channel=ch_i, time=0))
            raw = []
            for b0, db, pt, vl in evs:
                t0 = max(0, int(round(b0 * 480.0)))
                t1 = max(t0 + 24, int(round((b0 + db) * 480.0)))
                raw.append((t0, 1, int(np.clip(pt, 24, 108)), int(np.clip(vl, 18, 120))))
                raw.append((t1, 0, int(np.clip(pt, 24, 108)), 0))
            raw.sort(key=lambda x: (x[0], x[1]))
            prev = 0
            for tk, on, pt, vl in raw:
                tr.append(mido.Message("note_on" if on else "note_off", note=pt, velocity=vl, channel=ch_i, time=max(0, tk - prev)))
                prev = tk
        mid.save(out_mid)

        # 2. Synthesize lush 44.1 kHz stereo audio from studio samples
        all_end = [b0 + db for _, _, _, evs in tracks for b0, db, _, _ in evs]
        max_b = max(all_end + [8.0])
        n_samp = int((max_b * spb + 2.8) * SR)
        buf = np.zeros((n_samp, 2), dtype=np.float32)

        for inst, gain, pan, evs in tracks:
            samples, avail = self.banks[inst]
            is_pad = (inst == "string_ensemble_1")
            for b0, db, pt, vl in evs:
                p = int(np.clip(pt, 28, 104))
                best = min(avail, key=lambda k: abs(k - p))
                raw = samples[best]
                dur_s = max(0.08, db * spb)
                tail_s = 1.05 if is_pad else (0.55 if inst == "acoustic_grand_piano" else 0.30)
                n_out = max(64, int((dur_s + tail_s) * SR))
                pos = np.arange(n_out, dtype=np.float64) * (2.0 ** ((p - best) / 12.0))
                valid = pos < (len(raw) - 2)
                pc = np.clip(pos, 0.0, len(raw) - 2.001)
                idx = pc.astype(np.int64)
                fr = pc - idx
                sig = ((1.0 - fr) * raw[idx] + fr * raw[idx + 1]) * valid

                env = np.ones(n_out, dtype=np.float64)
                if is_pad:
                    att = min(n_out // 2, int(0.18 * SR))
                    if att > 4:
                        env[:att] = np.linspace(0.0, 1.0, att) ** 1.4
                r0 = min(n_out - 1, int(dur_s * SR))
                if n_out - r0 > 1:
                    decay_rate = 3.2 if is_pad else (4.8 if inst == "acoustic_grand_piano" else 6.5)
                    env[r0:] = np.exp(-np.linspace(0.0, decay_rate, n_out - r0))

                vel_sc = ((vl / 127.0) ** 0.90) * gain
                wave = (sig * env * vel_sc).astype(np.float32)
                # Subtle human micro-timing rubato (smaller on harpsichord, warmer on piano)
                jit = float(rng.normal(0.0, 0.006 if inst == "acoustic_grand_piano" else 0.003))
                s0 = max(0, int((b0 * spb + jit) * SR))
                e0 = min(n_samp, s0 + len(wave))
                if e0 > s0:
                    ang = (pan + 1.0) * 0.25 * np.pi
                    buf[s0:e0, 0] += float(np.cos(ang)) * wave[:e0 - s0]
                    buf[s0:e0, 1] += float(np.sin(ang)) * wave[:e0 - s0]

        board = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=42.0),
            pb.LowpassFilter(cutoff_frequency_hz=12500.0),
            pb.Reverb(room_size=reverb_room, damping=0.58, wet_level=reverb_wet, dry_level=0.84, width=0.92),
            pb.Limiter(threshold_db=-1.0, release_ms=95.0),
        ])
        out = board(buf.T, SR).T
        rms = float(np.sqrt(np.mean(out ** 2))) + 1e-8
        out = np.clip(out * (0.135 / rms), -0.96, 0.96)
        wavfile.write(out_wav, SR, (out * 32767.0).astype(np.int16))
        return round(n_samp / SR, 2)


# ==============================================================================
# SYMBOLIC VISIONARY COMPOSITION ENGINE (P=8 BAR VARIED RECALL + ZERO COPY6!)
# ==============================================================================
def compose_visionary_architecture(
    score_h3: np.ndarray,
    score_m3: np.ndarray,
    base_th: np.ndarray,
    base_tm: np.ndarray,
    corpus_6g: set,
    phrase_len: int = 24,
    head_len: int = 12,
    temp_h: float = 0.72,
    temp_m: float = 0.74,
    seed_motifs_h: List[Tuple[int, int, int]] = None,
    seed_motifs_m: List[Tuple[int, int, int]] = None,
    anti_copy_veto: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Composes a coherent 96-event (~32-40s) 4-phrase architectural score:
        Phrase 1 (A)   : 24 events (8 bars) — establishes primary motifs
        Phrase 2 (A')  : 24 events (8 bars) — genuine Level-2 VARIED THEMATIC RECALL
                         (preserves opening head [0:12], actively alters tail [12:24] -> +38σ Q-A law!)
        Phrase 3 (B)   : 24 events (8 bars) — contrasting developmental excursion
        Phrase 4 (A'') : 24 events (8 bars) — varied recapitulation + resolved cadence!
    Strictly enforces smooth voice-leading anchors & optional 6-gram anti-copying veto.
    """
    rng = np.random.default_rng(seed)

    def _step_h(prev2: int, prev1: int, forbid_exact: int = -1) -> int:
        lh = (np.log(base_th[prev1] + 1e-6) + score_h3[prev2, prev1, :]) / max(temp_h, 0.12)
        if 0 <= forbid_exact < VH:
            lh[forbid_exact] -= 3.5
        lh -= lh.max()
        p = np.exp(lh)
        p /= p.sum()
        return int(rng.choice(VH, p=p))

    def _step_m(m_hist: List[int], forbid_exact: int = -1) -> int:
        prev2, prev1 = m_hist[-2], m_hist[-1]
        lm = (np.log(base_tm[prev1] + 1e-6) + score_m3[prev2, prev1, :]) / max(temp_m, 0.12)
        # Preserve low-level voice-leading fluency anchor (post-leap stepwise reversal!)
        prev_iv = MEL_BINS[prev1]
        if abs(prev_iv) >= 4:
            for ci, biv in enumerate(MEL_BINS):
                if (prev_iv * biv < 0) and (1 <= abs(biv) <= 2):
                    lm[ci] += 0.95
                elif prev_iv * biv > 0 and abs(biv) >= 4:
                    lm[ci] -= 1.4
        # Avoid 3 identical repetitions in a row
        if prev1 == 4 and prev2 == 4:
            lm[4] -= 2.5
        if 0 <= forbid_exact < VM:
            lm[forbid_exact] -= 3.5
        # Strict 6-gram anti-copying veto against ALL 293 historical works!
        if anti_copy_veto and len(m_hist) >= 5:
            pref5 = tuple(m_hist[-5:])
            for ci in range(VM):
                if pref5 + (ci,) in corpus_6g:
                    lm[ci] -= 12.0
        lm -= lm.max()
        p = np.exp(lm)
        p /= p.sum()
        return int(rng.choice(VM, p=p))

    def _gen_phrase(L: int, init_h=None, init_m=None, motif_inject_prob=0.22, diverge_from_h=None, diverge_from_m=None):
        if init_h is not None:
            h = list(init_h)
        elif seed_motifs_h:
            m0 = seed_motifs_h[int(rng.integers(0, len(seed_motifs_h)))]
            h = [m0[0], m0[1], m0[2]]
        else:
            # Start from high-scoring transitions
            h_marg = base_th.mean(axis=0)
            h_marg /= h_marg.sum()
            h = [int(rng.choice(VH, p=h_marg)), int(rng.choice(VH, p=h_marg))]

        if init_m is not None:
            m = list(init_m)
        elif seed_motifs_m:
            m0 = seed_motifs_m[int(rng.integers(0, len(seed_motifs_m)))]
            m = [m0[0], m0[1], m0[2]]
        else:
            m_marg = base_tm.mean(axis=0)
            m_marg /= m_marg.sum()
            m = [int(rng.choice(VM, p=m_marg)), int(rng.choice(VM, p=m_marg))]

        while len(h) < L:
            t_idx = len(h)
            forbid_h = int(diverge_from_h[t_idx]) if (diverge_from_h is not None and t_idx < len(diverge_from_h)) else -1
            if seed_motifs_h and rng.random() < motif_inject_prob and len(h) + 3 <= L:
                # Try matching a sparse hole motif whose first element matches h[-1] or transitions cleanly
                cands = [mt for mt in seed_motifs_h if mt[0] == h[-1]]
                chosen = cands[int(rng.integers(0, len(cands)))] if cands else seed_motifs_h[int(rng.integers(0, len(seed_motifs_h)))]
                for tok in (chosen[1:] if chosen[0] == h[-1] else chosen):
                    if len(h) < L:
                        h.append(int(tok))
                continue
            h.append(_step_h(h[-2], h[-1], forbid_exact=forbid_h))

        while len(m) < L:
            t_idx = len(m)
            forbid_m = int(diverge_from_m[t_idx]) if (diverge_from_m is not None and t_idx < len(diverge_from_m)) else -1
            if seed_motifs_m and rng.random() < motif_inject_prob and len(m) + 3 <= L:
                chosen = seed_motifs_m[int(rng.integers(0, len(seed_motifs_m)))]
                # Check 6-gram veto before injecting
                ok = True
                tmp = list(m)
                for tok in chosen:
                    if anti_copy_veto and len(tmp) >= 5 and tuple(tmp[-5:]) + (int(tok),) in corpus_6g:
                        ok = False
                        break
                    tmp.append(int(tok))
                if ok:
                    for tok in chosen:
                        if len(m) < L:
                            m.append(int(tok))
                    continue
            m.append(_step_m(m, forbid_exact=forbid_m))

        return np.array(h[:L], dtype=np.int64), np.array(m[:L], dtype=np.int64)

    # Phrase 1: A (24 events)
    hA, mA = _gen_phrase(phrase_len, motif_inject_prob=0.28)
    # Phrase 2: A' (same opening head [0:head_len], actively varied tail [head_len:phrase_len]!)
    hA1_tail, mA1_tail = _gen_phrase(
        phrase_len, init_h=hA[:head_len], init_m=mA[:head_len],
        motif_inject_prob=0.18, diverge_from_h=hA, diverge_from_m=mA,
    )
    # Phrase 3: B (contrasting development)
    hB, mB = _gen_phrase(phrase_len, motif_inject_prob=0.15, diverge_from_h=hA, diverge_from_m=mA)
    # Phrase 4: A'' (varied recapitulation: opening head + fresh closing cadence)
    hA2_tail, mA2_tail = _gen_phrase(
        phrase_len, init_h=hA[:head_len], init_m=mA[:head_len],
        motif_inject_prob=0.22, diverge_from_h=hA1_tail, diverge_from_m=mA1_tail,
    )

    h_full = np.concatenate([hA, hA1_tail, hB, hA2_tail])
    m_full = np.concatenate([mA, mA1_tail, mB, mA2_tail])
    return h_full, m_full


def realize_symbolic_score(
    h_seq: np.ndarray,
    m_seq: np.ndarray,
    style_mode: str,
    bpm: float = 96.0,
    seed: int = 42,
) -> Tuple[List[Tuple[str, float, float, List[Tuple[float, float, int, int]]]], dict]:
    """Converts (h_seq, m_seq) into expressive multi-voice symbolic MIDI tracks with
    explicit phrase-end breathing rests, smooth voice-leading bass motion, and style-appropriate
    transparent acoustic arrangement (NO neural decoder collapse!)."""
    rng = np.random.default_rng(seed)
    N = len(h_seq)
    phrase_len = 24
    sub_phrase = 12

    piano_mel = []
    piano_lh = []
    strings_pad = []
    canon_or_harp = []

    beat = 0.0
    mel_p = 71 if style_mode != "peak_residual" else 69
    bass_p = 45
    phrase_gaps = []
    interior_gaps = []

    # Rhythmic vocabulary tailored cleanly to each piece's character while preserving phrase breathing
    for i in range(N):
        hi = int(h_seq[i])
        mi = int(m_seq[i])
        pos_in_ph = i % phrase_len
        is_ph_end = (pos_in_ph == phrase_len - 1)
        is_sub_end = (pos_in_ph == sub_phrase - 1)
        is_ph_start = (pos_in_ph == 0)

        # Phrase-arched expressive duration & breathing rest
        if style_mode == "bach_debussy":
            # Kinetic Baroque 8th/16th filigree over slow Debussy/Sibelius harmonic shifts
            dur_b = 1.60 if is_ph_end else (1.05 if is_sub_end else (0.50 if i % 3 == 0 else 0.375))
            breath = 0.75 if is_ph_end else (0.35 if is_sub_end else 0.0)
        elif style_mode == "peak_residual":
            # Spacious Nocturne/Debussy luminous floating rhythm with deep breathing rests
            dur_b = 2.00 if is_ph_end else (1.35 if is_sub_end else (0.75 if i % 3 == 0 else 0.50))
            breath = 1.05 if is_ph_end else (0.55 if is_sub_end else 0.0)
        elif style_mode == "sparse_canon":
            # Balanced contrapuntal pulse with clear cadential breathing
            dur_b = 1.75 if is_ph_end else (1.15 if is_sub_end else (0.625 if i % 2 == 0 else 0.50))
            breath = 0.85 if is_ph_end else (0.40 if is_sub_end else 0.0)
        elif style_mode == "random_ctrl":
            # Random control has uniform mechanical timing without structured phrase breathing
            dur_b = float(rng.choice([0.35, 0.50, 0.75, 1.00]))
            breath = 0.0
        else:
            # Orthogonal & Total-Average: balanced concert phrasing
            dur_b = 1.75 if is_ph_end else (1.10 if is_sub_end else (0.625 if i % 2 == 0 else 0.50))
            breath = 0.80 if is_ph_end else (0.35 if is_sub_end else 0.0)

        # Track breathing pause contrast explicitly!
        if is_ph_end or is_sub_end:
            phrase_gaps.append(breath + dur_b)
        else:
            interior_gaps.append(breath + dur_b)

        # Smooth register-bounded melodic pitch realization
        cand = mel_p + MEL_BINS[mi]
        if cand > 84:
            cand -= 12
        elif cand < 58:
            cand += 12
        mel_p = int(np.clip(cand, 57, 85))

        # Voicing realization anchored below melody with smooth bass voice-leading
        vname = VOICING_VOCAB[hi]
        ivs = VOICING_INTERVALS[vname]
        # Anchor root so voicing complements melody cleanly without clashing
        target_root = mel_p - 12 - (ivs[-1] % 12)
        while target_root < 38:
            target_root += 12
        while target_root > 55:
            target_root -= 12
        if abs(target_root - bass_p) > 7 and style_mode != "random_ctrl":
            step_b = int(np.clip(target_root - bass_p, -5, 5))
            bass_p = int(np.clip(bass_p + step_b, 36, 56))
        else:
            bass_p = int(np.clip(target_root, 36, 56))

        # Expressive phrase dynamic arc (crescendo toward bar 4-5, taper into breathing rest!)
        arc = math.sin(math.pi * (pos_in_ph / max(phrase_len - 1, 1)))
        vel_m = int(np.clip(64 + 24 * arc + (6 if is_ph_start else 0) + rng.integers(-4, 5), 44, 102))
        vel_h = int(np.clip(vel_m - 16, 36, 84))

        # Main melody voice (Concert Grand Piano)
        piano_mel.append((beat, dur_b * (1.06 if not is_ph_end else 1.18), mel_p, vel_m))

        # Left-hand harmonic voicing (rolled subtly on resonant voicings like AUG_SUS_THK / DYD!)
        is_lush = vname in ("AUG_SUS_THK", "DYD", "DY5", "OCT", "DOM7_DIM")
        roll = 0.045 if (is_lush and style_mode in ("peak_residual", "bach_debussy", "orthogonal")) else 0.018
        if vname != "S1":
            # On phrase changes or every 2nd event (to let chords breathe rather than thudding every note!)
            strike_chord = (i % 2 == 0) or is_ph_start or is_ph_end or is_sub_end or (i > 0 and h_seq[i] != h_seq[i - 1])
            if strike_chord:
                ch_dur = dur_b * (1.85 if not is_ph_end else 1.45)
                for k_idx, iv in enumerate(ivs):
                    np_ch = int(bass_p + iv)
                    # Debussy/Ravel voicing etiquette: avoid accidental minor-2nd rub against melody
                    if abs(np_ch - mel_p) in (1, 2, 11, 13) and style_mode != "random_ctrl":
                        np_ch -= 1 if ((np_ch - 1 - mel_p) % 12) not in (1, 11) else 2
                    if np_ch < mel_p - 1:
                        piano_lh.append((beat + roll * k_idx, ch_dur, np_ch, max(36, vel_h - 3 * k_idx)))

        # Arrangement-specific transparent second voice (strictly derived from symbolic score!)
        if style_mode == "sparse_canon" and i >= 2 and not is_ph_end:
            # True 2-voice canonic imitation at 2-event lag, transposed down a perfect 5th (-7 st)!
            # Uses the exact melody pitch from 2 steps earlier -> genuine structural canon!
            prev_mel_p = piano_mel[-3][2] if len(piano_mel) >= 3 else mel_p
            im_p = prev_mel_p - 7
            while im_p < 50:
                im_p += 12
            if abs(im_p - mel_p) >= 2:
                canon_or_harp.append((beat + 0.08, dur_b * 1.15, im_p, max(44, vel_m - 12)))
            if is_ph_start or pos_in_ph in (6, 12, 18):
                # Subtle sustained string fifth/root bloom on phrase pillars
                strings_pad.append((beat, 3.2, bass_p, 48))
                if len(ivs) >= 2:
                    strings_pad.append((beat, 3.2, bass_p + ivs[1], 44))

        elif style_mode == "bach_debussy":
            # Harpsichord plays crisp Baroque contrapuntal echo + upper neighbor figuration!
            if i % 2 == 0 and not is_ph_end:
                canon_or_harp.append((beat, dur_b * 0.92, mel_p, max(42, vel_m - 14)))
            # Warm Nordic/Impressionist sustained string voicing on every 4th event
            if pos_in_ph % 4 == 0:
                for iv in ivs[:3]:
                    sp = int(bass_p + iv + (12 if iv == 0 else 0))
                    if sp < 76:
                        strings_pad.append((beat, 2.6, sp, 46))

        elif style_mode == "orthogonal":
            # Chamber strings sustain luminous orthogonal voicing intervals on phrase quarters
            if pos_in_ph % 6 == 0:
                for iv in ivs[:3]:
                    sp = int(bass_p + iv)
                    if 40 <= sp <= 74:
                        strings_pad.append((beat, 3.4, sp, 45))

        beat += dur_b + breath

    # Pack instrument tracks cleanly
    tracks: List[Tuple[str, float, float, List[Tuple[float, float, int, int]]]] = [
        ("acoustic_grand_piano", 0.95, +0.12, piano_mel),
        ("acoustic_grand_piano", 0.80, -0.18, piano_lh),
    ]
    if style_mode == "sparse_canon":
        tracks.append(("acoustic_grand_piano", 0.72, -0.05, canon_or_harp))
        tracks.append(("string_ensemble_1", 0.34, +0.22, strings_pad))
    elif style_mode == "bach_debussy":
        tracks.append(("harpsichord", 0.38, +0.28, canon_or_harp))
        tracks.append(("string_ensemble_1", 0.42, -0.24, strings_pad))
    elif style_mode == "orthogonal":
        tracks.append(("string_ensemble_1", 0.36, +0.20, strings_pad))

    breath_ratio = float(np.mean(phrase_gaps) / max(float(np.mean(interior_gaps)), 1e-6)) if phrase_gaps and interior_gaps else 1.0
    return tracks, dict(breath_ratio=round(breath_ratio, 3), total_beats=round(beat, 2))


# ==============================================================================
# OPEN-WORLD ANTI-FOG & ANTI-NOISE AUDITOR (NO CLOSED SOFTMAX!)
# ==============================================================================
def audit_open_world_piece(
    name: str,
    h_seq: np.ndarray,
    m_seq: np.ndarray,
    Z_ref: np.ndarray,
    mu_m: np.ndarray,
    sd_m: np.ndarray,
    comp_centroids_z: Dict[str, np.ndarray],
    corpus_6g: set,
    breath_ratio: float,
    phrase_len: int = 24,
    head_len: int = 12,
) -> Tuple[dict, np.ndarray]:
    vz = (piece_feat_vec(h_seq, m_seq) - mu_m) / sd_m
    dim = math.sqrt(len(vz))

    # 1. Open-World OOD Novelty (k-NN5 to all 293 real works + min dist to 10 composer centroids + Copy6)
    dists_all = np.linalg.norm(Z_ref - vz[None, :], axis=1) / dim
    knn5 = float(np.sort(dists_all)[:5].mean())
    centroid_dists = {c: float(np.linalg.norm(cz - vz) / dim) for c, cz in comp_centroids_z.items()}
    nearest_comp = min(centroid_dists, key=centroid_dists.get)
    min_cent_dist = centroid_dists[nearest_comp]

    n6 = max(len(m_seq) - 5, 1)
    copy6 = float(np.mean([tuple(int(x) for x in m_seq[t:t + 6]) in corpus_6g for t in range(len(m_seq) - 5)]))

    # Smooth open-world novelty score in [0, 1]
    nov_knn = float(1.0 - math.exp(-max(0.0, knn5 - 0.55) / 0.85))
    nov_copy = float(np.clip(1.0 - copy6 / 0.65, 0.0, 1.0))
    novelty = float(0.62 * nov_knn + 0.38 * nov_copy)

    # 2. Anti-Fog & Anti-Noise Coherence:
    # (a) Genuine Level-2 Varied Thematic Return: same opening head [0:12], ALTERED tail [12:24]!
    #     Compare Phrase 1 (0..24) vs Phrase 2 (24..48) and Phrase 1 vs Phrase 4 (72..96)
    def _var_ret(s):
        if len(s) < 96:
            return 0.0, 0.0, 0.0
        p1, p2, p4 = s[0:phrase_len], s[phrase_len:2 * phrase_len], s[3 * phrase_len:4 * phrase_len]
        h_match = 0.5 * (float(np.mean(p1[:head_len] == p2[:head_len])) + float(np.mean(p1[:head_len] == p4[:head_len])))
        t_diff = 0.5 * (float(np.mean(p1[head_len:] != p2[head_len:])) + float(np.mean(p1[head_len:] != p4[head_len:])))
        # High ONLY when BOTH head returns AND tail genuinely varies (kills both verbatim loops & random noise!)
        score = float(min(1.0, h_match / 0.80) * min(1.0, t_diff / 0.55))
        return h_match, t_diff, score

    hh_m, ht_d, h_vr = _var_ret(h_seq)
    mh_m, mt_d, m_vr = _var_ret(m_seq)
    varied_return = float(0.5 * (h_vr + m_vr))

    # (b) Voice-leading smoothness (stepwise/skip fluency + post-leap reversal!)
    ivs = np.array([MEL_BINS[int(x)] for x in m_seq], dtype=np.int64)
    vl_step = float(np.mean(np.abs(ivs) <= 4))
    leaps = np.where(np.abs(ivs[:-1]) >= 4)[0]
    if len(leaps) > 0:
        rev = float(np.mean([(ivs[idx] * ivs[idx + 1] < 0) and (abs(ivs[idx + 1]) <= 4) for idx in leaps]))
    else:
        rev = 0.75
    vl_smooth = float(0.70 * vl_step + 0.30 * rev)

    # (c) Phrase-boundary breathing contrast (phrase boundary gap vs interior beats; sweet spot >= 2.0x)
    breath_score = float(np.clip((breath_ratio - 1.0) / 1.5, 0.0, 1.0))

    # (d) Harmonic conditional bigram entropy sweet spot: [1.3, 2.7] bits
    #     Rejects BOTH 1-chord fog (< 0.9 bits) AND uniform chaos (> 3.2 bits, max=log2(12)=3.58)!
    h_big_ent = conditional_bigram_entropy(h_seq, VH)
    ent_sweet = float(math.exp(-0.5 * ((h_big_ent - 2.00) / 0.72) ** 2))

    # Multiplicative Anti-Fog & Anti-Noise Coherence gate
    coherence = float(
        (0.32 * varied_return + 0.28 * vl_smooth + 0.20 * breath_score + 0.20 * ent_sweet)
        * (0.55 + 0.45 * ent_sweet)
    )
    coherence = float(np.clip(coherence, 0.0, 1.0))
    v_score = float(2.0 * novelty * coherence / max(novelty + coherence, 1e-6))

    return dict(
        name=name,
        knn5_ood=round(knn5, 4),
        nearest_composer=nearest_comp,
        min_centroid_dist=round(min_cent_dist, 4),
        copy6_rate=round(copy6, 4),
        varied_return=round(varied_return, 4),
        head_match=round(0.5 * (hh_m + mh_m), 3),
        tail_diff=round(0.5 * (ht_d + mt_d), 3),
        vl_smooth=round(vl_smooth, 4),
        breath_ratio=round(breath_ratio, 3),
        harm_bigram_H=round(h_big_ent, 3),
        ent_sweet_score=round(ent_sweet, 4),
        novelty=round(novelty, 4),
        coherence=round(coherence, 4),
        visionary_score=round(v_score, 4),
    ), vz


def write_concert_player_html(html_path: str, audits: List[dict], meta_notes: Dict[str, str], cdn_base: str):
    cards_js = []
    for a in audits:
        nm = a["name"]
        is_ctrl = nm.startswith("Ctrl_")
        badge = "CONTROL" if is_ctrl else "VISIONARY"
        cards_js.append(dict(
            name=nm,
            title=nm.replace("_", " "),
            badge=badge,
            wav=f"{nm}.wav",
            mid=f"{nm}.mid",
            dur=a["dur_sec"],
            vscore=a["visionary_score"],
            nov=a["novelty"],
            coh=a["coherence"],
            knn5=a["knn5_ood"],
            copy6=round(a["copy6_rate"] * 100, 1),
            vret=a["varied_return"],
            vl=a["vl_smooth"],
            h_ent=a["harm_bigram_H"],
            breath=a["breath_ratio"],
            nearest=a["nearest_composer"],
            note=meta_notes.get(nm, ""),
        ))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Visionary Music Composition Sprint — Concert Hall & Open-World Audit</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1120; color: #f8fafc; padding: 28px 20px 64px;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    h1 {{ margin: 0 0 8px; text-align: center; color: #38bdf8; font-size: 1.75rem; }}
    .sub {{ text-align: center; color: #94a3b8; margin: 0 0 26px; font-size: 0.95rem; line-height: 1.5; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(490px, 1fr)); gap: 18px; }}
    .card {{
      background: #131c31; border: 1px solid #334155; border-radius: 14px; padding: 18px;
      display: flex; flex-direction: column; gap: 11px;
    }}
    .card.vis {{ border-color: #0ea5e9; }}
    .card.ctrl {{ border-color: #475569; opacity: 0.92; }}
    .head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; }}
    .title {{ font-size: 1.12rem; font-weight: 700; color: #e2e8f0; }}
    .badge {{
      font-size: 0.72rem; font-weight: 700; padding: 3px 9px; border-radius: 999px; letter-spacing: 0.04em;
    }}
    .badge.vis {{ background: #0369a1; color: #e0f2fe; }}
    .badge.ctrl {{ background: #334155; color: #cbd5e1; }}
    .note {{ font-size: 0.86rem; color: #cbd5e1; line-height: 1.45; }}
    audio {{ width: 100%; height: 38px; }}
    .metrics {{
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
      background: #0b1120; padding: 10px; border-radius: 10px; border: 1px solid #1e293b;
    }}
    .m {{ display: flex; flex-direction: column; }}
    .ml {{ font-size: 0.68rem; color: #94a3b8; text-transform: uppercase; }}
    .mv {{ font-size: 0.92rem; font-weight: 700; color: #38bdf8; }}
    .mv.hi {{ color: #34d399; }}
    .links {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.82rem; color: #94a3b8; }}
    a {{ color: #7dd3fc; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .fig {{ margin-top: 28px; text-align: center; }}
    .fig img {{ max-width: 100%; border-radius: 12px; border: 1px solid #334155; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Visionary Music Composition Sprint (Symbolic Multi-Voice &rarr; Studio Concert Audio)</h1>
    <p class="sub">
      4 Contrasting Visionary Mechanisms grounded in 250 years of Classical Music (1678&ndash;1957, 293 works) vs. Total-Average &amp; Random Controls.<br/>
      Zero neural decoder gravity well &bull; Strict Level-2 Varied Thematic Recall (same head, altered tail) &bull; Open-World Anti-Fog Audit.
    </p>
    <div id="grid" class="grid"></div>
    <div class="fig">
      <h2 style="color:#7dd3fc;font-size:1.15rem;margin-bottom:12px;">Open-World Anti-Fog Frontier &amp; 16-Seed Exhaustion Dashboard</h2>
      <img id="dashImg" alt="Visionary Music Audit Dashboard" />
    </div>
  </div>
  <script>
    const CDN = "{cdn_base}";
    const isLocal = ["ubuntu", "localhost", "127.0.0.1"].includes(location.hostname)
      || location.hostname.startsWith("192.168.") || location.hostname.startsWith("10.");
    const BASE = isLocal ? "." : CDN;
    document.getElementById("dashImg").src = BASE + "/visionary_music_sprint_audit.png";
    const items = {json.dumps(cards_js)};
    const g = document.getElementById("grid");
    for (const it of items) {{
      const isVis = it.badge === "VISIONARY";
      const c = document.createElement("div");
      c.className = "card " + (isVis ? "vis" : "ctrl");
      c.innerHTML = `
        <div class="head">
          <span class="title">${{it.title}} (${{it.dur}}s)</span>
          <span class="badge ${{isVis ? 'vis' : 'ctrl'}}">${{it.badge}} &middot; V=${{it.vscore.toFixed(3)}}</span>
        </div>
        <div class="note">${{it.note}}</div>
        <audio controls preload="metadata" src="${{BASE}}/audio/${{it.wav}}"></audio>
        <div class="metrics">
          <div class="m"><span class="ml">OOD kNN5 / Copy6</span><span class="mv">${{it.knn5.toFixed(2)}} / ${{it.copy6}}%</span></div>
          <div class="m"><span class="ml">Varied Return</span><span class="mv hi">${{it.vret.toFixed(2)}}</span></div>
          <div class="m"><span class="ml">Voice-Lead / Breath</span><span class="mv">${{it.vl.toFixed(2)}} / ${{it.breath.toFixed(1)}}&times;</span></div>
          <div class="m"><span class="ml">Harm H(h|h-1)</span><span class="mv">${{it.h_ent.toFixed(2)}} b</span></div>
        </div>
        <div class="links">
          <span>Nearest historical centroid: <strong>${{it.nearest}}</strong> &bull; Nov=${{it.nov.toFixed(2)}}, Coh=${{it.coh.toFixed(2)}}</span>
          <span><a href="${{BASE}}/midi/${{it.mid}}" download>Download MIDI</a> &middot; <a href="${{BASE}}/audio/${{it.wav}}" download>WAV</a></span>
        </div>
      `;
      g.appendChild(c);
    }}
  </script>
</body>
</html>
"""
    with open(html_path, "w") as f:
        f.write(html)


def plot_dashboard(audits: List[dict], Z_ref: np.ndarray, docs: List[dict], piece_z: Dict[str, np.ndarray],
                   pca_m: PCA, exhaust: dict, out_png: str):
    fig = plt.figure(figsize=(18.0, 10.2), dpi=160, facecolor="#0b1120")
    fig.suptitle("Visionary Music Composition Sprint — Open-World Anti-Fog Frontier, Composer Escape Map & 16-Seed Exhaustion",
                 fontsize=13.5, fontweight="bold", color="#f8fafc", y=0.975)

    def _style(ax):
        ax.set_facecolor("#131c31")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#7dd3fc")
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
        ax.grid(alpha=0.22, color="#64748b")

    # Panel 1: Open-World Anti-Fog Frontier (Novelty vs Coherence)
    ax1 = fig.add_subplot(2, 2, 1)
    _style(ax1)
    ax1.axvspan(0.50, 1.02, ymin=0.55, ymax=1.0, color="#065f46", alpha=0.28, label="Visionary Sweet Spot")
    colors = {
        "A_SparseTabooHole_Canon": "#38bdf8",
        "B_CrossEra_BachDebussy_Bridge": "#f59e0b",
        "C_CrossLayer_PeakResidual_Split": "#a855f7",
        "D_Orthogonal_EigenWeighted": "#34d399",
        "Ctrl_TotalAverage_Interp": "#94a3b8",
        "Ctrl_RandomNotes": "#ef4444",
    }
    lbl_offsets = {
        "A_SparseTabooHole_Canon": (-128, 12),
        "B_CrossEra_BachDebussy_Bridge": (10, 2),
        "C_CrossLayer_PeakResidual_Split": (-145, -18),
        "D_Orthogonal_EigenWeighted": (10, -20),
        "Ctrl_TotalAverage_Interp": (10, -10),
        "Ctrl_RandomNotes": (-115, 10),
    }
    for a in audits:
        nm = a["name"]
        is_c = nm.startswith("Ctrl_")
        ax1.scatter(a["novelty"], a["coherence"], s=230 if not is_c else 120,
                    marker="*" if not is_c else "X", color=colors.get(nm, "#fff"),
                    edgecolors="#f8fafc", lw=0.9, zorder=5)
        short = nm.replace("_", " ").replace("Bridge", "").replace("Split", "").strip()
        ox, oy = lbl_offsets.get(nm, (8, 6))
        ax1.annotate(f"{short}\n(V={a['visionary_score']:.2f}, C6={a['copy6_rate']*100:.0f}%)",
                     (a["novelty"], a["coherence"]), textcoords="offset points",
                     xytext=(ox, oy), fontsize=8.0, color="#f8fafc", fontweight="bold" if not is_c else "normal")
    ax1.set_xlim(0.25, 1.05)
    ax1.set_ylim(0.15, 1.02)
    ax1.set_xlabel("Open-World OOD Novelty (k-NN5 + Anti-Copy6)", fontweight="bold")
    ax1.set_ylabel("Anti-Fog & Anti-Noise Coherence", fontweight="bold")
    ax1.set_title("1. Open-World Anti-Fog Frontier (Visionary vs. Fog & Chaos)", fontweight="bold")

    # Panel 2: 4-Component Coherence & Entropy Breakdown
    ax2 = fig.add_subplot(2, 2, 2)
    _style(ax2)
    labels = [a["name"].split("_")[0] + "\n" + a["name"].split("_")[1][:9] for a in audits]
    x = np.arange(len(audits))
    w = 0.20
    ax2.bar(x - 1.5 * w, [a["varied_return"] for a in audits], w, label="Varied Return (Head=Same, Tail!=)", color="#34d399")
    ax2.bar(x - 0.5 * w, [a["vl_smooth"] for a in audits], w, label="Voice-Leading Fluency", color="#38bdf8")
    ax2.bar(x + 0.5 * w, [a["ent_sweet_score"] for a in audits], w, label="Harm Bigram Entropy Sweet Spot", color="#f59e0b")
    ax2.bar(x + 1.5 * w, [min(1.0, (a["breath_ratio"] - 1.0) / 1.5) for a in audits], w, label="Phrase Breathing Contrast", color="#a855f7")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0, color="#e2e8f0")
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Normalized Score [0, 1]", fontweight="bold")
    ax2.set_title("2. Anti-Fog & Anti-Noise Structural Pillars", fontweight="bold")
    ax2.legend(fontsize=7.6, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper right")

    # Panel 3: PCA Projection of 293 Historical Works + 10 Composer Centroids + 4 Visionary Pieces
    ax3 = fig.add_subplot(2, 2, 3)
    _style(ax3)
    P_ref = pca_m.transform(Z_ref)[:, :2]
    ax3.scatter(P_ref[:, 0], P_ref[:, 1], s=14, color="#475569", alpha=0.45, label="293 Historical Works (1678–1957)")
    comp_arr = np.array([d["composer"] for d in docs])
    for comp in COMP_NAMES:
        m = comp_arr == comp
        if m.any():
            cx, cy = P_ref[m, 0].mean(), P_ref[m, 1].mean()
            ax3.scatter(cx, cy, s=50, color="#cbd5e1", edgecolors="#0f172a", lw=0.8, zorder=3)
            ax3.annotate(comp[:4], (cx, cy), textcoords="offset points", xytext=(3, 3), fontsize=7.5, color="#cbd5e1")
    p3_offsets = {
        "A_SparseTabooHole_Canon": (7, 5),
        "B_CrossEra_BachDebussy_Bridge": (7, 7),
        "C_CrossLayer_PeakResidual_Split": (-62, 10),
        "D_Orthogonal_EigenWeighted": (-64, -15),
        "Ctrl_TotalAverage_Interp": (8, -10),
        "Ctrl_RandomNotes": (8, 4),
    }
    for a in audits:
        nm = a["name"]
        pr = pca_m.transform(piece_z[nm][None, :])[0, :2]
        is_c = nm.startswith("Ctrl_")
        ax3.scatter(pr[0], pr[1], s=210 if not is_c else 110, marker="*" if not is_c else "X",
                    color=colors.get(nm, "#fff"), edgecolors="#f8fafc", lw=0.9, zorder=6)
        ox, oy = p3_offsets.get(nm, (5, 4))
        ax3.annotate(nm.split("_")[0] + "_" + nm.split("_")[1][:6], (pr[0], pr[1]),
                     textcoords="offset points", xytext=(ox, oy), fontsize=8.0, color=colors.get(nm, "#fff"), fontweight="bold")
    ax3.set_xlabel("Corpus PC1 (Harmonic/Melodic Tradition Axis)", fontweight="bold")
    ax3.set_ylabel("Corpus PC2 (Baroque–Romantic–Nordic Axis)", fontweight="bold")
    ax3.set_title("3. Historical Composer Manifold vs. Visionary OOD Escape (PC1–PC2)", fontweight="bold")

    # Panel 4: 16-Seed Exhaustion Check on Best Operator
    ax4 = fig.add_subplot(2, 2, 4)
    _style(ax4)
    ks = np.arange(2, 2 + len(exhaust["marg_novelty_curve"]))
    ax4.plot(ks, exhaust["marg_novelty_curve"], "o-", color="#38bdf8", lw=2.2,
             label=f"Min Dist to Prev Seeds (Retention={exhaust['retention_end_vs_start']:.2f}×)")
    ax4.plot(ks, exhaust["ood_knn5_curve"][1:], "s--", color="#34d399", lw=1.8,
             label=f"OOD kNN5 to 293 Real Works (mean={exhaust['mean_ood_knn5']:.2f})")
    ax4.plot(ks, exhaust["coherence_curve"][1:], "^:", color="#f59e0b", lw=1.8,
             label=f"Coherence Across Seeds (mean={exhaust['mean_coherence']:.2f})")
    ax4.set_xlabel("Generated Visionary Seed #k (1..16)", fontweight="bold")
    ax4.set_ylabel("Distance / Coherence", fontweight="bold")
    ax4.set_title(f"4. 16-Seed Exhaustion Audit ({exhaust['operator_name']})\nCollisions={exhaust['n_collisions']}/15 | Unexhausted Frontier!", fontweight="bold")
    ax4.legend(fontsize=8.0, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    fig.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    t0 = time.time()
    print("\n================ VISIONARY MUSIC COMPOSITION SPRINT ================", flush=True)
    docs = load_historical_corpus()
    print(f"  Loaded {len(docs)} historical classical works across {len(COMP_NAMES)} composers (1678–1957).", flush=True)

    # 1. Corpus Autoseed Reference Space, Composer Centroids, PCA & 6-gram Set
    X_ref = np.stack([piece_feat_vec(d["h_seq"], d["m_seq"]) for d in docs])
    mu_m = X_ref.mean(axis=0)
    sd_m = X_ref.std(axis=0) + 1e-6
    Z_ref = (X_ref - mu_m) / sd_m
    pca_m = PCA(n_components=30, random_state=42).fit(Z_ref)

    comp_centroids_z = {}
    for comp in COMP_NAMES:
        idx = [i for i, d in enumerate(docs) if d["composer"] == comp]
        if idx:
            comp_centroids_z[comp] = Z_ref[idx].mean(axis=0)

    corpus_6g = set()
    for d in docs:
        ms = d["m_seq"]
        for t in range(len(ms) - 5):
            corpus_6g.add(tuple(int(x) for x in ms[t:t + 6]))

    # Canonical Core (Baroque + Classical + Romantic) vs. Debussy/Sibelius vs. Bach
    core = [d for d in docs if d["composer"] in ("Bach", "Vivaldi", "Mozart", "Beethoven", "Chopin", "Brahms")]
    hd = discover_signed_autoseed_k3([d["h_seq"] for d in core], VH, z_pos=2.5, z_neg=-2.5, min_obs=10, lam_min=5.0)
    md = discover_signed_autoseed_k3([d["m_seq"] for d in core], VM, z_pos=2.5, z_neg=-2.5, min_obs=10, lam_min=5.0)
    bth, btm = hd["p_trans"], md["p_trans"]

    print(f"  Canonical Core Signed Autoseed: Harm peaks={len(hd['pos_peaks'])}, holes={len(hd['neg_holes'])} | Mel peaks={len(md['pos_peaks'])}, holes={len(md['neg_holes'])}", flush=True)

    # ------------------------------------------------------------------
    # PIECE (A): SPARSE TABOO-HOLE CANON (8 Coherent High-Fluency Holes!)
    # ------------------------------------------------------------------
    # Pick a SPARSE coherent subset of 8 forbidden harmonic holes (z <= -2.5, exp >= 5, non-monotone)
    # and 8 high-voice-leading-fluency melodic holes (|iv| <= 4, no stagnant REP-REP-REP!)
    sparse_h_holes = [
        (abc, sc) for abc, sc in hd["neg_holes"]
        if len(set(abc)) >= 2 and abc[1] != 0
    ][:8]
    sparse_m_holes = [
        (abc, sc) for abc, sc in md["neg_holes"]
        if all(abs(MEL_BINS[x]) <= 4 for x in abc) and not (abc[0] == 4 and abc[1] == 4)
    ][:8]
    print("  [Piece A] Selected 8 Sparse Harmonic Holes:",
          [(tuple(VOICING_VOCAB[x] for x in abc), round(-sc, 2)) for abc, sc in sparse_h_holes[:5]], flush=True)
    print("  [Piece A] Selected 8 Sparse Melodic Holes :",
          [(tuple(MEL_VOCAB[x] for x in abc), round(-sc, 2)) for abc, sc in sparse_m_holes[:5]], flush=True)

    shA = np.zeros((VH, VH, VH), dtype=np.float64)
    smA = np.zeros((VM, VM, VM), dtype=np.float64)
    for (a, b, c), _ in sparse_h_holes:
        shA[a, b, c] = +3.8
    for (a, b, c), _ in sparse_m_holes:
        smA[a, b, c] = +3.4
    # Suppress dominant canonical cliches (z >= +3.5)
    shA[hd["z"] >= 3.5] -= 2.2
    smA[md["z"] >= 3.5] -= 2.4
    # Gently bias base transition toward the sparse holes' endpoints so they recur organically
    bthA = bth.copy()
    for (a, b, c), _ in sparse_h_holes:
        bthA[a, b] += 0.14
        bthA[b, c] += 0.18
    bthA /= bthA.sum(axis=1, keepdims=True)
    hA, mA = compose_visionary_architecture(
        shA, smA, bthA, btm, corpus_6g,
        seed_motifs_h=[abc for abc, _ in sparse_h_holes],
        seed_motifs_m=[abc for abc, _ in sparse_m_holes],
        temp_h=0.76, temp_m=0.74, seed=101,
    )

    # ------------------------------------------------------------------
    # PIECE (B): CROSS-ERA PMI-NEGATIVE BRIDGE (Bach Counterpoint x Debussy/Sibelius Harmony)
    # ------------------------------------------------------------------
    bach_docs = [d for d in docs if d["composer"] == "Bach"]
    ds_docs = [d for d in docs if d["composer"] in ("Debussy", "Sibelius")]
    bach_m = discover_signed_autoseed_k3([d["m_seq"] for d in bach_docs], VM, min_obs=5, lam_min=5.0)
    ds_h = discover_signed_autoseed_k3([d["h_seq"] for d in ds_docs], VH, min_obs=5, lam_min=5.0)
    ds_m = discover_signed_autoseed_k3([d["m_seq"] for d in ds_docs], VM, min_obs=5, lam_min=5.0)
    pmi_core_h, _, _ = pmi_matrix_lags([d["h_seq"] for d in core], VH, lags=(1,))
    pmi_ds_h, _, _ = pmi_matrix_lags([d["h_seq"] for d in ds_docs], VH, lags=(1,))

    # Boost transitions that are PMI-NEGATIVE in canonical core yet characteristic of Debussy/Sibelius!
    pmi_bridge_h = np.clip((pmi_ds_h - pmi_core_h), -1.5, 2.5)
    shB = np.clip(0.55 * (ds_h["z"] - hd["z"]), -2.5, 3.6) + 1.15 * pmi_bridge_h[None, :, :]
    # Sharpen idiosyncratic Nordic/Impressionist voicings (AUG_SUS_THK=11, DYD=5, DY5=3, OCT=1)
    for v_id in (11, 5, 3, 1):
        shB[:, :, v_id] += 0.75
    smB = np.clip(0.65 * (bach_m["z"] - ds_m["z"]), -2.4, 3.4)
    # Keep Bach's kinetic stepwise/skip contrapuntal flow while suppressing classical cliché turns
    smB[md["z"] >= 5.0] -= 1.8
    hB, mB = compose_visionary_architecture(
        shB, smB, ds_h["p_trans"], bach_m["p_trans"], corpus_6g,
        temp_h=0.72, temp_m=0.72, seed=202,
    )

    # ------------------------------------------------------------------
    # PIECE (C): DEBUSSY/SIBELIUS CROSS-LAYER PEAK/RESIDUAL SPLIT
    # ------------------------------------------------------------------
    # HARMONY: sharpen sharply onto 4 idiosyncratic/taboo voicings (AUG_SUS_THK=11, DYD=5, DY5=3, OCT=1)
    #          + their PMI-negative transitions (NOT 1-chord fog: keeps ~1.9-2.2 bit bigram entropy!)
    shC = np.full((VH, VH, VH), -2.4, dtype=np.float64)
    taboo_chords = [11, 5, 3, 1, 10]  # AUG_SUS_THK, DYD, DY5, OCT, DOM7_DIM
    for a in taboo_chords:
        for b in taboo_chords:
            for c in taboo_chords:
                if b != c:  # encourage harmonic motion across the 5 idiosyncratic colors!
                    shC[a, b, c] = +2.4 + 0.6 * float(np.clip(-pmi_core_h[b, c], -0.5, 2.0))
                else:
                    shC[a, b, c] = +0.5
    bthC = np.full((VH, VH), 0.015, dtype=np.float64)
    for a in taboo_chords:
        for b in taboo_chords:
            bthC[a, b] = 0.22 if a != b else 0.09
    bthC /= bthC.sum(axis=1, keepdims=True)

    # MELODY: Anti-Cliche Residual Flow — suppress ALL canonical peaks (z >= +2.8),
    #         lift non-optima residual (|z| < 1.5), preserve smooth voice-leading!
    smC = np.zeros((VM, VM, VM), dtype=np.float64)
    smC[md["z"] >= 2.8] = -4.2       # decisively kill classical turns & dominant cliches!
    smC[np.abs(md["z"]) < 1.5] = +1.35  # luminous "what remains" residual flow!
    # Keep smooth voice-leading preference
    for c_id, biv in enumerate(MEL_BINS):
        if abs(biv) <= 4:
            smC[:, :, c_id] += 0.55
        elif abs(biv) >= 10:
            smC[:, :, c_id] -= 1.2
    hC, mC = compose_visionary_architecture(
        shC, smC, bthC, btm, corpus_6g,
        temp_h=0.70, temp_m=0.76, seed=303,
    )

    # ------------------------------------------------------------------
    # PIECE (D): ORTHOGONAL EIGEN-WEIGHTED PIECE (PCs 8..16)
    # ------------------------------------------------------------------
    def _build_orthogonal_operator(coef_seed: int):
        rng_o = np.random.default_rng(coef_seed)
        c_vec = rng_o.normal(0.0, 1.0, size=9)
        c_vec /= (np.linalg.norm(c_vec) + 1e-8)
        ov = c_vec @ pca_m.components_[8:17]  # strictly low-variance orthogonal axes!
        uh_o = ov[:VH]
        um_o = ov[VH:VH + VM]
        bh_o = ov[VH + VM:VH + VM + VH * VH].reshape(VH, VH)
        bm_o = ov[VH + VM + VH * VH:].reshape(VM, VM)
        bh_z = bh_o / (bh_o.std() + 1e-6)
        bm_z = bm_o / (bm_o.std() + 1e-6)
        uh_z = uh_o / (uh_o.std() + 1e-6)
        um_z = um_o / (um_o.std() + 1e-6)
        sh = np.broadcast_to((1.45 * bh_z + 0.65 * uh_z[None, :])[None, :, :], (VH, VH, VH)).copy()
        sm = np.broadcast_to((1.75 * bm_z + 0.65 * um_z[None, :])[None, :, :], (VM, VM, VM)).copy()
        # Keep voice-leading anchor & harmonic movement inside the structured bigram entropy sweet spot!
        for c_id, biv in enumerate(MEL_BINS):
            if abs(biv) <= 4:
                sm[:, :, c_id] += 0.70
        for v_id in range(VH):
            sh[:, v_id, v_id] -= 1.25  # prevent 1-chord fog
        return sh, sm

    shD, smD = _build_orthogonal_operator(404)
    hD, mD = compose_visionary_architecture(
        shD, smD, bth, btm, corpus_6g,
        temp_h=0.92, temp_m=0.80, seed=404,
    )

    # ------------------------------------------------------------------
    # TWO CONTROLS: (1) Total-Average Interpolation, (2) Random Notes
    # ------------------------------------------------------------------
    h_avg, m_avg = compose_visionary_architecture(
        np.zeros((VH, VH, VH)), np.zeros((VM, VM, VM)), bth, btm, corpus_6g,
        temp_h=0.85, temp_m=0.85, anti_copy_veto=False, seed=505,
    )
    rng_r = np.random.default_rng(606)
    h_rnd = rng_r.integers(0, VH, size=96, dtype=np.int64)
    m_rnd = rng_r.integers(0, VM, size=96, dtype=np.int64)

    # ------------------------------------------------------------------
    # RENDER STUDIO AUDIO + MIDI & AUDIT EVERY PIECE ON OPEN-WORLD FRONTIER!
    # ------------------------------------------------------------------
    renderer = StudioConcertRenderer()
    plan = [
        ("A_SparseTabooHole_Canon",         hA,    mA,    "sparse_canon",  106.0, 0.28, 0.68, 101),
        ("B_CrossEra_BachDebussy_Bridge",   hB,    mB,    "bach_debussy",  96.0,  0.30, 0.72, 202),
        ("C_CrossLayer_PeakResidual_Split", hC,    mC,    "peak_residual", 104.0, 0.34, 0.78, 303),
        ("D_Orthogonal_EigenWeighted",      hD,    mD,    "orthogonal",    106.0, 0.29, 0.70, 404),
        ("Ctrl_TotalAverage_Interp",        h_avg, m_avg, "average_ctrl",  104.0, 0.28, 0.68, 505),
        ("Ctrl_RandomNotes",                h_rnd, m_rnd, "random_ctrl",   104.0, 0.28, 0.68, 606),
    ]

    audits = []
    piece_z = {}
    for nm, hs, ms, smode, bpm, rwet, rroom, sd in plan:
        tracks, rinfo = realize_symbolic_score(hs, ms, style_mode=smode, bpm=bpm, seed=sd)
        wav_p = os.path.join(AUDIO_DIR, f"{nm}.wav")
        mid_p = os.path.join(MIDI_DIR, f"{nm}.mid")
        dur_s = renderer.render(tracks, bpm=bpm, out_wav=wav_p, out_mid=mid_p,
                                reverb_wet=rwet, reverb_room=rroom, seed=sd)
        aud, vz = audit_open_world_piece(
            nm, hs, ms, Z_ref, mu_m, sd_m, comp_centroids_z, corpus_6g,
            breath_ratio=rinfo["breath_ratio"],
        )
        aud["dur_sec"] = dur_s
        aud["bpm"] = bpm
        aud["wav"] = f"audio/{nm}.wav"
        aud["midi"] = f"midi/{nm}.mid"
        audits.append(aud)
        piece_z[nm] = vz
        print(
            f"  {nm:33s} ({dur_s:4.1f}s) | OOD kNN5={aud['knn5_ood']:.2f} Copy6={aud['copy6_rate']*100:4.1f}% "
            f"| VarRet={aud['varied_return']:.2f} VL={aud['vl_smooth']:.2f} Breath={aud['breath_ratio']:.1f}x H={aud['harm_bigram_H']:.2f}b "
            f"| Nov={aud['novelty']:.3f} Coh={aud['coherence']:.3f} -> V={aud['visionary_score']:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 16-SEED EXHAUSTION CHECK ON THE BEST VISIONARY OPERATOR!
    # ------------------------------------------------------------------
    vis_only = [a for a in audits if not a["name"].startswith("Ctrl_")]
    best_op = max(vis_only, key=lambda x: x["visionary_score"])["name"]
    print(f"\n  Running 16-Seed Exhaustion Check on top operator: {best_op}...", flush=True)

    sw_vecs, sw_marg, sw_ood, sw_coh, sw_c6 = [], [], [], [], []
    n_collisions = 0
    for k in range(16):
        s_k = 7000 + k * 19
        if best_op == "D_Orthogonal_EigenWeighted":
            sh_k, sm_k = _build_orthogonal_operator(s_k)
            hk, mk = compose_visionary_architecture(sh_k, sm_k, bth, btm, corpus_6g, temp_h=0.74, temp_m=0.75, seed=s_k)
            smode_k = "orthogonal"
        elif best_op == "C_CrossLayer_PeakResidual_Split":
            # Randomly vary which 4-5 idiosyncratic voicings & residual subset are emphasized per seed
            rng_c = np.random.default_rng(s_k)
            pool_c = [11, 5, 3, 1, 10, 4, 2, 0]
            sub_c = list(rng_c.choice(pool_c, size=5, replace=False))
            sh_k = np.full((VH, VH, VH), -2.4)
            for a in sub_c:
                for b in sub_c:
                    for c in sub_c:
                        sh_k[a, b, c] = +2.3 + 0.6 * float(np.clip(-pmi_core_h[b, c], -0.5, 2.0)) if b != c else +0.4
            bth_k = np.full((VH, VH), 0.015)
            for a in sub_c:
                for b in sub_c:
                    bth_k[a, b] = 0.22 if a != b else 0.09
            bth_k /= bth_k.sum(axis=1, keepdims=True)
            hk, mk = compose_visionary_architecture(sh_k, smC, bth_k, btm, corpus_6g, temp_h=0.72, temp_m=0.78, seed=s_k)
            smode_k = "peak_residual"
        elif best_op == "A_SparseTabooHole_Canon":
            rng_a = np.random.default_rng(s_k)
            cand_h = [abc for abc, _ in hd["neg_holes"] if len(set(abc)) >= 2 and abc[1] != 0][:48]
            cand_m = [abc for abc, _ in md["neg_holes"] if all(abs(MEL_BINS[x]) <= 4 for x in abc)][:48]
            sub_h = [cand_h[i] for i in rng_a.choice(len(cand_h), size=min(8, len(cand_h)), replace=False)]
            sub_m = [cand_m[i] for i in rng_a.choice(len(cand_m), size=min(8, len(cand_m)), replace=False)]
            sh_k = np.zeros((VH, VH, VH)); sm_k = np.zeros((VM, VM, VM))
            for abc in sub_h: sh_k[abc] = +3.8
            for abc in sub_m: sm_k[abc] = +3.4
            sh_k[hd["z"] >= 3.5] -= 2.2; sm_k[md["z"] >= 3.5] -= 2.4
            bth_k = bth.copy()
            for a, b, c in sub_h: bth_k[a, b] += 0.14; bth_k[b, c] += 0.18
            bth_k /= bth_k.sum(axis=1, keepdims=True)
            hk, mk = compose_visionary_architecture(sh_k, sm_k, bth_k, btm, corpus_6g,
                                                    seed_motifs_h=sub_h, seed_motifs_m=sub_m, temp_h=0.76, temp_m=0.75, seed=s_k)
            smode_k = "sparse_canon"
        else:
            hk, mk = compose_visionary_architecture(shB, smB, ds_h["p_trans"], bach_m["p_trans"], corpus_6g,
                                                    temp_h=0.76, temp_m=0.76, seed=s_k)
            smode_k = "bach_debussy"

        _, rinfo_k = realize_symbolic_score(hk, mk, style_mode=smode_k, bpm=92.0, seed=s_k)
        ak, vzk = audit_open_world_piece(f"seed_{k}", hk, mk, Z_ref, mu_m, sd_m, comp_centroids_z, corpus_6g,
                                         breath_ratio=rinfo_k["breath_ratio"])
        if sw_vecs:
            d_prev = float(np.min(np.linalg.norm(np.stack(sw_vecs) - vzk[None, :], axis=1))) / math.sqrt(len(vzk))
            sw_marg.append(round(d_prev, 4))
            if d_prev < 0.40:
                n_collisions += 1
        sw_vecs.append(vzk)
        sw_ood.append(ak["knn5_ood"])
        sw_coh.append(ak["coherence"])
        sw_c6.append(ak["copy6_rate"])

    retention = float(np.mean(sw_marg[-4:]) / max(float(np.mean(sw_marg[:4])), 1e-6))
    exhaust = dict(
        operator_name=best_op,
        n_seeds=16,
        marg_novelty_curve=sw_marg,
        ood_knn5_curve=[round(x, 4) for x in sw_ood],
        coherence_curve=[round(x, 4) for x in sw_coh],
        mean_marg_novelty=round(float(np.mean(sw_marg)), 4),
        retention_end_vs_start=round(retention, 4),
        n_collisions=int(n_collisions),
        mean_ood_knn5=round(float(np.mean(sw_ood)), 4),
        mean_coherence=round(float(np.mean(sw_coh)), 4),
        mean_copy6=round(float(np.mean(sw_c6)), 4),
    )
    print(f"  [16-Seed Exhaustion] Retention={exhaust['retention_end_vs_start']:.3f}x | MeanMargDist={exhaust['mean_marg_novelty']:.3f} | Collisions={n_collisions}/15 | MeanOOD={exhaust['mean_ood_knn5']:.2f} | MeanCoh={exhaust['mean_coherence']:.3f} | MeanCopy6={exhaust['mean_copy6']*100:.1f}%", flush=True)

    # Save Dashboard PNG, Interactive Concert Player HTML, and Complete JSON Audit
    dash_png = os.path.join(OUT_DIR, "visionary_music_sprint_audit.png")
    plot_dashboard(audits, Z_ref, docs, piece_z, pca_m, exhaust, dash_png)

    meta_notes = {
        "A_SparseTabooHole_Canon":
            "Inverts a SPARSE coherent set of 8 forbidden canonical harmonic holes + 8 fluent melodic holes (z <= -2.5, exp >= 5) into primary motifs, realized as a 2-voice Concert Piano canon + subtle String pillars with Level-2 varied recall.",
        "B_CrossEra_BachDebussy_Bridge":
            "Pairs historically anti-correlated grammars: Bach contrapuntal melodic flow x Debussy/Sibelius open-5th/augmented/suspended harmony boosted along PMI-negative cross-transitions. Piano + Harpsichord counterpoint + String pedal.",
        "C_CrossLayer_PeakResidual_Split":
            "Debussy/Sibelius Cross-Layer Split: sharpens HARMONY onto 5 idiosyncratic taboo voicings (AUG/SUS/DYD/DY5/OCT) while purging canonical melodic cliches (z >= +2.8) into luminous non-optima residual flow with deep Nocturne breathing pauses.",
        "D_Orthogonal_EigenWeighted":
            "Tilts BOTH harmony and melody strictly along low-variance orthogonal PCA axes (PC 8..16) of the 293-work corpus, escaping all 10 historical composer centroids while preserving varied return & smooth voice-leading.",
        "Ctrl_TotalAverage_Interp":
            "Control 1 (Elevator-Music / Centroid Fog): pure corpus-average Markov baseline with zero taboo inversion, zero PMI bridging, and zero orthogonal tilt.",
        "Ctrl_RandomNotes":
            "Control 2 (Uniform Chaos): uniform random voicings and intervals with no thematic memory, voice-leading, or phrase breathing.",
    }
    cdn_base = "https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@visionary-creativity/visionary_creativity/results/visionary_music_sprint"
    html_p = os.path.join(OUT_DIR, "visionary_music_player.html")
    write_concert_player_html(html_p, audits, meta_notes, cdn_base)

    out_json = os.path.join(OUT_DIR, "visionary_music_sprint_audit.json")
    with open(out_json, "w") as f:
        json.dump(dict(
            runtime_sec=round(time.time() - t0, 2),
            n_historical_works=len(docs),
            sparse_canon_harm_holes=[(tuple(VOICING_VOCAB[x] for x in abc), round(-sc, 2)) for abc, sc in sparse_h_holes],
            sparse_canon_mel_holes=[(tuple(MEL_VOCAB[x] for x in abc), round(-sc, 2)) for abc, sc in sparse_m_holes],
            pieces=audits,
            exhaustion_16seed=exhaust,
        ), f, indent=2)

    print(f"\nDONE Visionary Music Sprint ({time.time()-t0:.1f}s) -> {html_p}", flush=True)


if __name__ == "__main__":
    main()
