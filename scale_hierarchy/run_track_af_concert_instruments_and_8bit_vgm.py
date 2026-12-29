r"""Track AF — Real Studio Acoustic Instruments (FluidR3_GM Concert Grand Piano, Harpsichord,
Symphony Strings) + 8-Bit Video Game Music Autoseed (VGMIDI) & Authentic NES 2A03 APU Synth

1. Upgrades classical rendering from synthetic additive waves to real studio-recorded
   `FluidR3_GM` multi-samples (Concert Grand Piano, Baroque Harpsichord, Symphony String
   Ensemble) with expressive micro-timing, velocity shading, and warm stereo concert-hall reverb:
     - Stitched Mozart & Beethoven + Total Average on Real Concert Grand Piano
     - Thematic Ur-Bach Fugue on Real Baroque Harpsichord
     - Thematic Ur-Wagner Leitmotif & Ur-Sibelius Nordic on Real Symphony Strings

2. Adds 60 real Video Game MIDIs (`lucasnfe/vgmidi`: Castlevania, Metroid, Final Fantasy,
   Zelda, Mario, Sonic, Mega Man, Chrono Trigger, etc.) to our 10-composer Classical Canon:
     - Runs 11-way piece-level Autoseed attribution + discovers `Ur-VideoGame` note/chord motifs
     - Computes the 11-node Relatedness Graph (which classical master is VGM closest to?!)

3. Builds an authentic hardware-accurate **1985 NES 2A03 APU Chiptune Synthesizer**:
     - Pulse 1 (25% duty lead), Pulse 2 (50%/12.5% arpeggio/harmony),
     - 4-bit quantized 16-step Triangle Bass, and 15-bit LFSR Noise Percussion!
   Composes & audits 4 playable 8-bit tracks:
     - `01_autoseed_8bit_adventure_theme.{mid,wav}` (Level-2 A-A'-B-A thematic NES loop)
     - `02_autoseed_8bit_boss_battle.{mid,wav}`     (High-tempo minor NES boss theme)
     - `03_autoseed_8bit_anti_vgm.{mid,wav}`        (Anti-VGM forbidden-motif ghost level!)
     - `04_thematic_ur_bach_on_nes_8bit.wav`        (Ur-Bach Fugue on 1985 NES 2A03 chip!)
"""
import glob
import json
import math
import os
import time
from collections import Counter, defaultdict
import numpy as np
from scipy.io import wavfile
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import mido
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_track_ac_symbolic_midi_mozart_beethoven import (
    write_midi_file,
    intervals_to_notes,
)
from run_track_ad_10composer_urstyles_and_circular_shorts import (
    COMP_NAMES as CLASSICAL_10,
    COMP_YEARS,
    load_10composer_canon,
    parse_midi_file,
    doc_motif_vec,
    stitch_circular_short,
    repeat_circular_events,
)
from run_track_ae_relatedness_graph_and_theme_adversary import (
    compose_level2_thematic_circular_short,
)

SF_DIR    = "/home/agy/.gemini/antigravity-cli/scratch/soundfont_samples"
VGM_DIR   = "/home/agy/.gemini/antigravity-cli/scratch/midi_data/vgmidi"
TRACK_AC  = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_ac_midi_results/composed_midi_wav"
TRACK_AD  = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_ad_canon_results/circular_shorts"
TRACK_AE  = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_ae_theme_results/thematic_piano"
OUT_DIR   = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_af_instruments_vgm_results"
CONCERT_D = os.path.join(OUT_DIR, "concert_classical")
NES_D     = os.path.join(OUT_DIR, "nes_8bit_vgm")
os.makedirs(CONCERT_D, exist_ok=True)
os.makedirs(NES_D, exist_ok=True)

SR = 22050
NOTE_MAP = {"C": 0, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "Gb": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}


# ==============================================================================
# 1. REAL STUDIO INSTRUMENT MULTI-SAMPLE ENGINE (FluidR3_GM + CONCERT HALL REVERB)
# ==============================================================================
class StudioSoundFontPlayer:
    """Loads real studio-recorded FluidR3_GM note samples (every minor 3rd across 6 octaves),
    resamples at most +/-1 semitone via high-precision interpolation, and renders lush stereo
    concert-hall audio from any MIDI file or event list!"""
    def __init__(self, inst_name):
        self.inst_name = inst_name
        self.samples = {}  # midi_num -> float32 array @ 22050 Hz
        idir = os.path.join(SF_DIR, inst_name)
        for p in sorted(glob.glob(os.path.join(idir, "*.npy"))):
            stem = os.path.basename(p).replace(".npy", "")
            # e.g. "Eb3" -> note="Eb", oct=3
            octv = int(stem[-1])
            nm = stem[:-1]
            mnum = (octv + 1) * 12 + NOTE_MAP[nm]
            arr = np.load(p).astype(np.float32)
            # Trim tiny leading zero silence so attack is tight & responsive
            nz = np.where(np.abs(arr) > 0.004)[0]
            if len(nz) > 0 and nz[0] > 40:
                arr = arr[max(0, nz[0] - 25):]
            self.samples[mnum] = arr
        self.avail = sorted(self.samples.keys())

    def get_note_wave(self, midi_pitch, dur_sec, release_sec=0.35):
        # Find nearest real recorded sample (<= 1-2 semitones away!)
        base_m = min(self.avail, key=lambda m: abs(m - midi_pitch))
        ratio = 2.0 ** ((midi_pitch - base_m) / 12.0)
        src = self.samples[base_m]
        want_n = int((dur_sec + release_sec) * SR)
        # Pitch-shift cleanly via linear/cubic interpolation
        src_idx = np.arange(want_n, dtype=np.float64) * ratio
        valid_n = int(np.searchsorted(src_idx, len(src) - 2))
        if valid_n <= 10:
            return np.zeros(16, dtype=np.float32)
        src_idx = src_idx[:valid_n]
        i0 = src_idx.astype(np.int64)
        frac = (src_idx - i0).astype(np.float32)
        wav = src[i0] * (1.0 - frac) + src[i0 + 1] * frac

        # Smooth natural note-off damper release after dur_sec
        rel_start = int(dur_sec * SR)
        if rel_start < len(wav):
            t_rel = np.arange(len(wav) - rel_start, dtype=np.float32) / SR
            tau = 0.14 if self.inst_name != "string_ensemble_1" else 0.28
            wav[rel_start:] *= np.exp(-t_rel / tau)
        # For strings, gentle 55ms bow attack so chords bloom naturally without clicks
        if self.inst_name == "string_ensemble_1":
            atk_n = min(int(0.055 * SR), len(wav) // 3)
            wav[:atk_n] *= np.linspace(0.0, 1.0, atk_n, dtype=np.float32)
        else:
            atk_n = min(int(0.003 * SR), len(wav))
            wav[:atk_n] *= np.linspace(0.0, 1.0, atk_n, dtype=np.float32)
        return wav


def load_events_from_midi(mid_path):
    """Parse any 2-track MIDI into `(onset_qb, dur_qb, pitch, vel, staff)` + native BPM."""
    mid = mido.MidiFile(mid_path)
    tpb = max(1, mid.ticks_per_beat)
    bpm = 112.0
    events = []
    for t_i, tr in enumerate(mid.tracks):
        tick = 0
        active = {}
        staff = 1 if t_i == 0 else 2
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                bpm = mido.tempo2bpm(msg.tempo)
            elif msg.type == "note_on" and msg.velocity > 0:
                active[(msg.channel, msg.note)] = (tick, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                k = (msg.channel, msg.note)
                if k in active:
                    t0, vel = active.pop(k)
                    dur_qb = max(0.12, (tick - t0) / float(tpb))
                    events.append((t0 / float(tpb), dur_qb, int(msg.note), int(vel), staff))
    return sorted(events, key=lambda x: (x[0], x[4])), float(bpm)


def apply_stereo_concert_reverb(mono_L, mono_R, wet_mix=0.26):
    """Lush, spacious stereo concert-hall reverberator (asymmetric prime-ms early reflections +
    exponentially decaying diffuse tail) -> realistic acoustic room warmth!"""
    out_L = mono_L.copy()
    out_R = mono_R.copy()
    taps_L = [(23, 0.22), (41, 0.17), (67, 0.13), (103, 0.09), (149, 0.065), (211, 0.045), (283, 0.03)]
    taps_R = [(29, 0.22), (47, 0.17), (73, 0.13), (109, 0.09), (157, 0.065), (223, 0.045), (293, 0.03)]
    for d_ms, g in taps_L:
        d = int(d_ms * 0.001 * SR)
        if d < len(out_L):
            out_L[d:] += wet_mix * g * mono_L[:-d] + wet_mix * 0.35 * g * mono_R[:-d]
    for d_ms, g in taps_R:
        d = int(d_ms * 0.001 * SR)
        if d < len(out_R):
            out_R[d:] += wet_mix * g * mono_R[:-d] + wet_mix * 0.35 * g * mono_L[:-d]
    stereo = np.stack([out_L, out_R], axis=1)
    pk = float(np.max(np.abs(stereo))) + 1e-6
    stereo = np.tanh(stereo / (pk * 0.96))
    stereo = stereo / (np.max(np.abs(stereo)) + 1e-6) * 0.90
    return stereo.astype(np.float32)


def render_concert_wav(events, out_path, player_rh, player_lh=None, bpm=112.0, n_cycles=1, cycle_beats=None, reverb_wet=0.30, seed=42):
    """Render MIDI events on real studio FluidR3_GM instruments with subtle human micro-timing
    and stereo piano/orchestra panning!"""
    rng = np.random.default_rng(seed)
    if n_cycles > 1 and cycle_beats is not None:
        events = repeat_circular_events(events, cycle_beats=cycle_beats, n_cycles=n_cycles)
    elif cycle_beats is not None:
        # Add clean final tonic resolution on wrap beat
        events = repeat_circular_events(events, cycle_beats=cycle_beats, n_cycles=1)

    if player_lh is None:
        player_lh = player_rh
    sec_per_qb = 60.0 / bpm
    total_sec = max(qb + dur for qb, dur, _, _, _ in events) * sec_per_qb + 2.4
    n_tot = int(total_sec * SR)
    buf_L = np.zeros(n_tot, dtype=np.float64)
    buf_R = np.zeros(n_tot, dtype=np.float64)

    for qb, dur, pitch, vel, st in events:
        pl = player_rh if st == 1 else player_lh
        # Subtle organic humanization (+/- 6 ms micro-timing, gentle velocity warmth)
        jitter = float(rng.normal(0.0, 0.005)) if qb > 0 else 0.0
        t0 = max(0, int((qb * sec_per_qb + jitter) * SR))
        # Slight legato overlap for grand piano & strings
        legato = 1.15 if pl.inst_name != "harpsichord" else 0.96
        w = pl.get_note_wave(pitch, dur * sec_per_qb * legato, release_sec=(0.55 if pl.inst_name == "string_ensemble_1" else 0.42))
        n_s = min(len(w), n_tot - t0)
        if n_s <= 0:
            continue
        gain = ((vel / 127.0) ** 1.25) * (0.52 if st == 1 else 0.42)
        # Realistic stereo keyboard/stage panning (low notes slightly left, high notes slightly right!)
        pan = float(np.clip((pitch - 36) / 52.0, 0.18, 0.82))
        gL = gain * math.cos(pan * 0.5 * math.pi)
        gR = gain * math.sin(pan * 0.5 * math.pi)
        buf_L[t0:t0 + n_s] += gL * w[:n_s]
        buf_R[t0:t0 + n_s] += gR * w[:n_s]

    stereo = apply_stereo_concert_reverb(buf_L, buf_R, wet_mix=reverb_wet)
    wavfile.write(out_path, SR, np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16))
    return stereo


# ==============================================================================
# 2. AUTHENTIC HARDWARE-ACCURATE 1985 NES 2A03 APU 8-BIT CHIPTUNE SYNTHESIZER!
# ==============================================================================
def _nes_pulse_wave(freq, n_s, duty=0.25, vibrato_hz=5.5, vibrato_cents=12.0):
    t = np.arange(n_s, dtype=np.float64) / SR
    # Classic NES 60Hz vibrato kicking in after 80ms on sustained notes!
    vib_env = np.clip((t - 0.08) / 0.10, 0.0, 1.0)
    f_inst = freq * (2.0 ** ((vib_env * vibrato_cents * np.sin(2.0 * math.pi * vibrato_hz * t)) / 1200.0))
    phase = np.cumsum(f_inst / SR) % 1.0
    return np.where(phase < duty, 1.0, -1.0)


def _nes_triangle_4bit(freq, n_s):
    """Exact 1985 Nintendo 2A03 4-bit 16-level quantized staircase triangle bass wave!"""
    t = np.arange(n_s, dtype=np.float64) / SR
    phase = (freq * t) % 1.0
    # 32-step NES triangle LUT: 15,14,...,0,0,1,...,15 -> normalized to [-1, +1]
    step = (phase * 32.0).astype(np.int64) % 32
    val = np.where(step < 16, 15 - step, step - 16)
    return (val / 7.5) - 1.0


def _nes_lfsr_noise(n_s, period_samples=4, seed=1):
    """Authentic 15-bit LFSR shift-register noise channel for 8-bit hi-hats & snares!"""
    n_steps = max(1, n_s // period_samples + 2)
    reg = 1 ^ (seed & 0x7FFF)
    bits = np.empty(n_steps, dtype=np.float64)
    for i in range(n_steps):
        fb = (reg ^ (reg >> 1)) & 1
        reg = (reg >> 1) | (fb << 14)
        bits[i] = 1.0 if (reg & 1) else -1.0
    return np.repeat(bits, period_samples)[:n_s]


def render_nes_8bit_wav(events, out_path, bpm=138.0, add_drums=True, n_cycles=1, cycle_beats=None):
    """Authentic 4-channel Nintendo 2A03 APU 8-bit chiptune renderer!
      - Staff 1 (Lead) : Pulse Ch 1 (25% duty cycle, crisp envelope + classic NES vibrato)
      - Staff 2 (Bass) : 4-bit quantized Triangle Bass + Pulse Ch 2 (12.5% duty harmony/arpeggio!)
      - Drums          : 15-bit LFSR Noise snare/hi-hat + pitched-drop NES triangle kick!
    """
    if n_cycles > 1 and cycle_beats is not None:
        events = repeat_circular_events(events, cycle_beats=cycle_beats, n_cycles=n_cycles)
    elif cycle_beats is not None:
        events = repeat_circular_events(events, cycle_beats=cycle_beats, n_cycles=1)

    sec_per_qb = 60.0 / bpm
    total_qb = max(qb + dur for qb, dur, _, _, _ in events)
    total_sec = total_qb * sec_per_qb + 0.6
    n_tot = int(total_sec * SR)
    buf = np.zeros(n_tot, dtype=np.float64)

    for qb, dur, pitch, vel, st in events:
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        t0 = int(qb * sec_per_qb * SR)
        n_s = min(int(dur * sec_per_qb * SR), n_tot - t0)
        if n_s <= 16:
            continue
        t = np.arange(n_s, dtype=np.float64) / SR
        amp = (vel / 127.0)
        if st == 1:
            # Pulse 1 Lead (25% duty + crisp plucky NES volume decay!)
            w = _nes_pulse_wave(f0, n_s, duty=0.25, vibrato_hz=5.8, vibrato_cents=14.0)
            env = 0.55 + 0.45 * np.exp(-t / 0.11)
            rel = min(int(0.012 * SR), n_s // 4)
            if rel > 0:
                env[-rel:] *= np.linspace(1.0, 0.0, rel)
            buf[t0:t0 + n_s] += 0.30 * amp * env * w
        elif st == 2:
            if pitch < 55:
                # 4-bit NES Triangle Bass!
                w = _nes_triangle_4bit(f0, n_s)
                buf[t0:t0 + n_s] += 0.34 * w
            else:
                # Pulse 2 Harmony (12.5% bright nasal chiptune duty!)
                w = _nes_pulse_wave(f0, n_s, duty=0.125, vibrato_hz=0.0, vibrato_cents=0.0)
                env = np.exp(-t / 0.16)
                buf[t0:t0 + n_s] += 0.18 * amp * env * w

    # Authentic 8-Bit NES Percussion Track (Triangle Kick + LFSR Snare & Hi-Hat!)
    if add_drums:
        n_steps_8 = int(total_qb * 2)  # eighth-note drum grid
        for step in range(n_steps_8):
            t0 = int((step * 0.5) * sec_per_qb * SR)
            beat_pos = step % 8
            if beat_pos in (0, 4):  # Punchy NES pitch-sweep Triangle Kick!
                nk = min(int(0.075 * SR), n_tot - t0)
                if nk > 20:
                    tk = np.arange(nk, dtype=np.float64) / SR
                    fk = 155.0 * np.exp(-tk / 0.022) + 42.0
                    ph = np.cumsum(fk / SR) % 1.0
                    st_k = (ph * 32.0).astype(np.int64) % 32
                    tri = (np.where(st_k < 16, 15 - st_k, st_k - 16) / 7.5) - 1.0
                    buf[t0:t0 + nk] += 0.38 * np.exp(-tk / 0.045) * tri
            if beat_pos in (2, 6):  # Crisp NES LFSR Snare!
                ns = min(int(0.085 * SR), n_tot - t0)
                if ns > 20:
                    ts = np.arange(ns, dtype=np.float64) / SR
                    nz = _nes_lfsr_noise(ns, period_samples=5, seed=step + 7)
                    buf[t0:t0 + ns] += 0.24 * np.exp(-ts / 0.028) * nz
            else:  # Fast 8-bit Hi-Hat tick!
                nh = min(int(0.028 * SR), n_tot - t0)
                if nh > 10:
                    th = np.arange(nh, dtype=np.float64) / SR
                    nz = _nes_lfsr_noise(nh, period_samples=2, seed=step + 99)
                    buf[t0:t0 + nh] += 0.10 * np.exp(-th / 0.010) * nz

    # Subtle 8-bit hardware DAC crunch + peak normalize
    pk = float(np.max(np.abs(buf))) + 1e-6
    buf = np.clip(buf / pk * 0.88, -0.98, 0.98)
    wavfile.write(out_path, SR, (buf * 32767.0).astype(np.int16))
    return buf.astype(np.float32)


# ==============================================================================
# 3. 11-CLASS RELATEDNESS (10 CLASSICAL COMPOSERS + VIDEO GAME MUSIC!)
# ==============================================================================
def load_vgm_corpus(max_files=65):
    """Load diverse real Video Game MIDIs from VGMIDI (prioritizing classic NES/GB/SNES/Arcade!)."""
    all_v = sorted(glob.glob(os.path.join(VGM_DIR, "**", "*.mid"), recursive=True))
    # Prioritize iconic 8-bit/16-bit console & arcade titles first!
    retro_kw = ("NES", "_GB_", "SNES", "ARCADE", "GENESIS", "Castlevania", "Metroid", "Zelda", "Mario", "Mega Man", "Final Fantasy", "Sonic", "Chrono")
    retro = [p for p in all_v if any(k.lower() in os.path.basename(p).lower() for k in retro_kw)]
    other = [p for p in all_v if p not in retro]
    ordered = retro + other
    docs = []
    for p in ordered:
        d = parse_midi_file(p, "Mozart")  # temp composer tag, overwritten below
        if d is not None:
            d["composer"] = "VideoGame"
            d["y"] = 10
            docs.append(d)
            if len(docs) >= max_files:
                break
    print(f"  VideoGame    (1985): {len(docs):2d} real VGMIDI tracks | median onsets={int(np.median([d['n_onsets'] for d in docs]))}", flush=True)
    return docs


def discover_11class_urstyles(docs, names_11, stream_key, k_list=(3, 4), top_per=14, min_count=6):
    by_c = defaultdict(list)
    for d in docs:
        by_c[d["composer"]].append(d)
    c_comp = {c: Counter() for c in names_11}
    df_comp = {c: Counter() for c in names_11}
    tot_c = {c: 0 for c in names_11}
    c_all = Counter(); tot_all = 0
    for c in names_11:
        for d in by_c[c]:
            s = d[stream_key]; seen = set()
            for k in k_list:
                for i in range(max(0, len(s) - k + 1)):
                    g = (k,) + tuple(s[i:i + k])
                    c_comp[c][g] += 1; tot_c[c] += 1
                    c_all[g] += 1; tot_all += 1; seen.add(g)
            for g in seen:
                df_comp[c][g] += 1

    ur_pos, ur_neg = {}, {}
    for c in names_11:
        tc = max(tot_c[c], 1); to = max(tot_all - tot_c[c], 1)
        min_df = 2 if len(by_c[c]) >= 4 else 1
        pl, nl = [], []
        for g, ca in c_all.items():
            if ca < min_count:
                continue
            cc = c_comp[c][g]; co = ca - cc
            pc = (cc + 1.5) / (tc + 3.0); po = (co + 1.5) / (to + 3.0)
            lrr = math.log2(pc / po)
            z = lrr / math.sqrt(1.0 / (cc + 1.5) + 1.0 / (co + 1.5))
            if z > 1.6 and df_comp[c][g] >= min_df:
                pl.append(dict(key=g, k=g[0], motif=g[1:], log2_fold=round(lrr, 2), z=round(z, 2)))
            elif z < -1.6 and co >= 15:
                nl.append(dict(key=g, k=g[0], motif=g[1:], log2_fold=round(lrr, 2), z=round(z, 2)))
        pl.sort(key=lambda x: x["z"], reverse=True)
        nl.sort(key=lambda x: x["z"])
        ur_pos[c] = pl[:top_per]; ur_neg[c] = nl[:top_per]

    bank, seen_k = [], set()
    for c in names_11:
        for m in ur_pos[c]:
            if m["key"] not in seen_k:
                seen_k.add(m["key"]); bank.append(m)
    return ur_pos, ur_neg, bank


# ==============================================================================
# 4. MAIN PIPELINE: STUDIO RE-RENDERS + 11-CLASS VGM GRAPH + 8-BIT COMPOSITIONS!
# ==============================================================================
def main():
    t0 = time.time()
    print("\n================ TRACK AF: REAL STUDIO INSTRUMENTS & 8-BIT VIDEO GAME AUTOSEED ================", flush=True)

    # 1. Load real FluidR3_GM Studio Multi-Sample Players!
    print("  Loading FluidR3_GM studio instruments (Concert Grand Piano, Harpsichord, Symphony Strings)...", flush=True)
    pl_piano  = StudioSoundFontPlayer("acoustic_grand_piano")
    pl_harpsi = StudioSoundFontPlayer("harpsichord")
    pl_string = StudioSoundFontPlayer("string_ensemble_1")

    # Re-render our best Classical & Thematic pieces on REAL acoustic studio instruments!
    print("\n--- 1. RE-RENDERING CLASSICAL COMPOSITIONS ON REAL STUDIO INSTRUMENTS ---", flush=True)
    concert_jobs = [
        (os.path.join(TRACK_AC, "01_autoseed_mozart_stitched.mid"),         "01_mozart_concert_grand.wav",        pl_piano,  pl_piano,  1, None, 0.30),
        (os.path.join(TRACK_AC, "02_autoseed_beethoven_stitched.mid"),      "02_beethoven_concert_grand.wav",     pl_piano,  pl_piano,  1, None, 0.32),
        (os.path.join(TRACK_AD, "00_total_average_classical.mid"),          "03_total_average_concert_grand.wav", pl_piano,  pl_piano,  2, 32.0, 0.30),
        (os.path.join(TRACK_AE, "01_thematic_ur_bach_fugue.mid"),           "04_thematic_ur_bach_harpsichord.wav",pl_harpsi, pl_harpsi, 1, 64.0, 0.24),
        (os.path.join(TRACK_AE, "03_thematic_ur_wagner_leitmotif.mid"),     "05_thematic_ur_wagner_strings.wav",  pl_string, pl_string, 1, 64.0, 0.40),
        (os.path.join(TRACK_AE, "04_thematic_ur_sibelius_nordic.mid"),      "06_thematic_ur_sibelius_strings.wav",pl_string, pl_string, 1, 64.0, 0.42),
    ]
    concert_paths = {}
    for src_mid, out_name, prh, plh, ncyc, cbeats, wet in concert_jobs:
        evs, bpm = load_events_from_midi(src_mid)
        out_w = os.path.join(CONCERT_D, out_name)
        render_concert_wav(evs, out_w, prh, plh, bpm=bpm, n_cycles=ncyc, cycle_beats=cbeats, reverb_wet=wet, seed=42)
        concert_paths[out_name] = out_w
        print(f"  Rendered {out_name:38s} ({prh.inst_name}, bpm={bpm:.0f})", flush=True)

    # 2. Load 10 Classical Composers + 65 Real Video Game MIDIs -> 11-Class Autoseed & Relatedness Graph!
    print("\n--- 2. 11-CLASS RELATEDNESS: WHERE DOES VIDEO GAME MUSIC LAND AMONG CLASSICAL MASTERS? ---", flush=True)
    docs_10 = load_10composer_canon()
    docs_vgm = load_vgm_corpus(max_files=65)
    docs_11 = docs_10 + docs_vgm
    names_11 = CLASSICAL_10 + ["VideoGame"]
    years_11 = dict(COMP_YEARS); years_11["VideoGame"] = 1985
    y_11 = np.array([d["y"] for d in docs_11])

    # Strict 5-fold 11-class attribution audit
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_11 = np.zeros((len(docs_11), len(names_11)))
    for tr, te in skf.split(docs_11, y_11):
        tr_d = [docs_11[i] for i in tr]; te_d = [docs_11[i] for i in te]
        _, _, bt = discover_11class_urstyles(tr_d, names_11, "top_iv", (3, 4), 12, 6)
        _, _, bb = discover_11class_urstyles(tr_d, names_11, "bas_iv", (3, 4), 12, 6)
        _, _, bc = discover_11class_urstyles(tr_d, names_11, "ch_seq", (2, 3), 10, 6)
        Xtr = np.hstack([np.stack([doc_motif_vec(d, "top_iv", bt) for d in tr_d]),
                         np.stack([doc_motif_vec(d, "bas_iv", bb) for d in tr_d]),
                         np.stack([doc_motif_vec(d, "ch_seq", bc) for d in tr_d])])
        Xte = np.hstack([np.stack([doc_motif_vec(d, "top_iv", bt) for d in te_d]),
                         np.stack([doc_motif_vec(d, "bas_iv", bb) for d in te_d]),
                         np.stack([doc_motif_vec(d, "ch_seq", bc) for d in te_d])])
        sc = StandardScaler()
        clf = LogisticRegression(C=0.20, max_iter=800, class_weight="balanced").fit(sc.fit_transform(Xtr), y_11[tr])
        oof_11[te] = clf.predict_proba(sc.transform(Xte))

    macro_auc_11 = float(roc_auc_score(y_11, oof_11, multi_class="ovr", average="macro"))
    vgm_ovr_auc  = float(roc_auc_score((y_11 == 10).astype(int), oof_11[:, 10]))
    bacc_11      = float(balanced_accuracy_score(y_11, oof_11.argmax(axis=1)))
    print(f"  11-Class Attribution (10 Classical + VGM): Macro AUC={macro_auc_11:.4f} | Balanced Acc={bacc_11:.3f} | VGM OvR AUC={vgm_ovr_auc:.4f}!", flush=True)

    # Full-corpus 11-way Urstyle discovery & Relatedness Graph!
    ur_top_pos, ur_top_neg, bank_t = discover_11class_urstyles(docs_11, names_11, "top_iv", (3, 4), 16, 6)
    ur_bas_pos, ur_bas_neg, bank_b = discover_11class_urstyles(docs_11, names_11, "bas_iv", (3, 4), 16, 6)
    ur_ch_pos,  ur_ch_neg,  bank_c = discover_11class_urstyles(docs_11, names_11, "ch_seq", (2, 3), 12, 6)

    print("\n  Top Discovered 8-Bit / Video Game Music (`Ur-VideoGame`) Signatures:", flush=True)
    for m in ur_top_pos["VideoGame"][:5]:
        print(f"    [VGM Melody +] {str(list(m['motif'])):18s} ({intervals_to_notes(m['motif'], 72):18s}) | {2**m['log2_fold']:.2f}x (z={m['z']:+.1f})", flush=True)
    for m in ur_ch_pos["VideoGame"][:4]:
        print(f"    [VGM Chord  +] {' -> '.join(m['motif']):24s} | {2**m['log2_fold']:.2f}x (z={m['z']:+.1f})", flush=True)

    X11 = np.hstack([np.stack([doc_motif_vec(d, "top_iv", bank_t) for d in docs_11]),
                     np.stack([doc_motif_vec(d, "bas_iv", bank_b) for d in docs_11]),
                     np.stack([doc_motif_vec(d, "ch_seq", bank_c) for d in docs_11])])
    X11s = StandardScaler().fit_transform(X11)
    C11 = np.stack([X11s[y_11 == i].mean(axis=0) for i in range(len(names_11))])
    C11n = C11 / (np.linalg.norm(C11, axis=1, keepdims=True) + 1e-8)
    sim11 = C11n @ C11n.T
    dist11 = np.clip(1.0 - sim11, 0.0, 2.0); np.fill_diagonal(dist11, 0.0)
    mst11 = minimum_spanning_tree(dist11).toarray()

    vgm_sims = sorted([(names_11[i], round(float(sim11[10, i]), 3)) for i in range(10)], key=lambda x: x[1], reverse=True)
    print("\n  VideoGame Music Closest Classical Relatives (Cosine Sim in Urstyle Space):", flush=True)
    print("   ", vgm_sims, flush=True)

    # 3. COMPOSE 4 AUTHENTIC 1985 NES 2A03 8-BIT CHIPTUNE TRACKS!
    print("\n--- 3. COMPOSING AUTHENTIC 1985 NES 2A03 8-BIT VIDEO GAME TRACKS ---", flush=True)
    vgm_adventure_prof = dict(
        bpm=142, key_mode="major",
        prog=[(0,[0,4,7]), (7,[7,11,2]), (9,[9,0,4]), (4,[4,7,11]),
              (5,[5,9,0]), (0,[0,4,7]), (5,[5,9,0]), (7,[7,11,2,5])],
        rhythms=[[0.5, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5], [1.0, 0.5, 0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5]],
        lh_mode="baroque_counterpoint", start_p=72,
    )
    vgm_boss_prof = dict(
        bpm=156, key_mode="minor",
        prog=[(0,[0,3,7]), (10,[10,2,5]), (8,[8,0,3]), (7,[7,11,2]),
              (5,[5,8,0]), (6,[6,9,0,3]), (7,[7,11,2,5]), (7,[7,11,2])],
        rhythms=[[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 1.0, 0.5, 0.5, 1.0]],
        lh_mode="stormy", start_p=72,
    )
    vgm_anti_prof = dict(
        bpm=118, key_mode="chromatic_romantic",
        prog=[(0,[0,6,11]), (1,[1,7,10]), (6,[6,0,5]), (11,[11,5,10]),
              (4,[4,10,3]), (9,[9,3,8]), (2,[2,8,1]), (7,[7,1,6])],
        rhythms=[[1.5, 0.5, 1.0, 1.0], [0.5, 1.5, 1.0, 1.0], [1.0, 1.0, 2.0]],
        lh_mode="nordic_open5", start_p=71,
    )

    ev_vgm_adv  = compose_level2_thematic_circular_short(ur_top_pos["VideoGame"], ur_top_neg["VideoGame"], vgm_adventure_prof, "Mozart", seed=1985)
    ev_vgm_boss = compose_level2_thematic_circular_short(ur_top_pos["VideoGame"], ur_top_neg["VideoGame"], vgm_boss_prof, "Beethoven", seed=1987)
    ev_vgm_anti = compose_level2_thematic_circular_short(ur_top_neg["VideoGame"], ur_top_pos["VideoGame"], vgm_anti_prof, "Wagner", seed=1989)
    ev_bach_nes, _ = load_events_from_midi(os.path.join(TRACK_AE, "01_thematic_ur_bach_fugue.mid"))

    nes_tracks = [
        ("01_autoseed_8bit_adventure_theme", ev_vgm_adv,  142, True,  64.0),
        ("02_autoseed_8bit_boss_battle",     ev_vgm_boss, 156, True,  64.0),
        ("03_autoseed_8bit_anti_vgm_ghost",  ev_vgm_anti, 118, False, 64.0),
        ("04_thematic_ur_bach_on_nes_8bit",  ev_bach_nes, 132, True,  64.0),
    ]
    nes_paths = {}
    for stem, evs, bpm, drums, cb in nes_tracks:
        mp = os.path.join(NES_D, f"{stem}.mid")
        wp = os.path.join(NES_D, f"{stem}.wav")
        write_midi_file(evs, mp, bpm=bpm)
        render_nes_8bit_wav(evs, wp, bpm=bpm, add_drums=drums, n_cycles=1, cycle_beats=cb)
        nes_paths[stem] = dict(midi=mp, wav=wp)
        print(f"  Rendered NES 2A03 8-bit -> {wp}", flush=True)

    # 4. FIGURE: 11-NODE CLASSICAL + VIDEO GAME RELATEDNESS GRAPH + NES 8-BIT SPECTROGRAMS!
    fig = plt.figure(figsize=(16.2, 8.2), facecolor="white")
    gs = fig.add_gridspec(1, 2, wspace=0.22, top=0.86, bottom=0.09, left=0.04, right=0.97)
    fig.suptitle(
        "Track AF — 11-Style Relatedness Graph (10 Classical Masters + Real Video Game Music) & NES 2A03 8-Bit Chiptune Synthesis",
        fontsize=13.2, fontweight="bold", y=0.95
    )

    # Panel A: 11-Node MDS + MST Relatedness Graph
    ax_a = fig.add_subplot(gs[0, 0])
    n11 = len(names_11)
    H = np.eye(n11) - np.ones((n11, n11)) / n11
    eigvals, eigvecs = np.linalg.eigh(-0.5 * H @ (dist11 ** 2) @ H)
    idx2 = np.argsort(eigvals)[::-1][:2]
    coords = eigvecs[:, idx2] * np.sqrt(np.maximum(eigvals[idx2], 1e-6))

    for i in range(n11):
        for j in range(i + 1, n11):
            if mst11[i, j] > 0 or mst11[j, i] > 0:
                is_v = (i == 10 or j == 10)
                ax_a.plot([coords[i, 0], coords[j, 0]], [coords[i, 1], coords[j, 1]],
                          color=("#dc2626" if is_v else "#0f766e"), lw=(3.0 if is_v else 2.2), zorder=2)
                mx, my = 0.5*(coords[i,0]+coords[j,0]), 0.5*(coords[i,1]+coords[j,1])
                ax_a.text(mx, my, f"{sim11[i,j]:+.2f}", fontsize=7.0, color=("#b91c1c" if is_v else "#0f766e"),
                          bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85), ha="center", va="center", zorder=3)
            elif sim11[i, j] > 0.04:
                ax_a.plot([coords[i, 0], coords[j, 0]], [coords[i, 1], coords[j, 1]], color="#cbd5e1", lw=1.0, ls="--", zorder=1)

    cols = ["#0f766e"] * 10 + ["#dc2626"]
    yrs_arr = np.array([years_11[c] for c in names_11])
    ax_a.scatter(coords[:10, 0], coords[:10, 1], c=yrs_arr[:10], cmap="viridis", s=230, edgecolors="#0f172a", lw=1.3, zorder=4)
    ax_a.scatter([coords[10, 0]], [coords[10, 1]], color="#dc2626", marker="s", s=290, edgecolors="#0f172a", lw=1.6, zorder=5, label="Video Game Music (VGMIDI)")
    xmin, xmax = coords[:, 0].min(), coords[:, 0].max()
    ymin, ymax = coords[:, 1].min(), coords[:, 1].max()
    ax_a.set_xlim(xmin - 0.25*(xmax-xmin), xmax + 0.25*(xmax-xmin))
    ax_a.set_ylim(ymin - 0.22*(ymax-ymin), ymax + 0.22*(ymax-ymin))
    for i, c in enumerate(names_11):
        dy = -0.09 if coords[i, 1] > ymax - 0.12*(ymax-ymin) else 0.08
        ax_a.text(coords[i, 0], coords[i, 1] + dy, f"{c}\n({years_11[c]})", fontsize=7.8,
                  fontweight="bold", ha="center", va=("top" if dy < 0 else "bottom"),
                  color=("#b91c1c" if c == "VideoGame" else "#0f172a"), zorder=6)
    ax_a.set_title(f"A. 11-Style Relatedness Graph (11-Class Macro AUC={macro_auc_11:.3f}, VGM OvR={vgm_ovr_auc:.3f})", fontsize=9.8, fontweight="bold")
    ax_a.set_xticks([]); ax_a.set_yticks([])

    # Panel B: Video Game Music Stylistic Similarity to Every Classical Master
    ax_b = fig.add_subplot(gs[0, 1])
    v_names = [x[0] for x in vgm_sims][::-1]
    v_vals  = [x[1] for x in vgm_sims][::-1]
    v_cols  = ["#0284c7" if v >= 0 else "#94a3b8" for v in v_vals]
    yb = np.arange(len(v_names))
    ax_b.barh(yb, v_vals, color=v_cols, height=0.68)
    ax_b.axvline(0.0, color="#334155", lw=0.9)
    for i, v in enumerate(v_vals):
        ax_b.text(v + (0.012 if v >= 0 else -0.012), i, f"{v:+.2f}", va="center", ha=("left" if v >= 0 else "right"), fontsize=8.2, fontweight="bold")
    ax_b.set_yticks(yb); ax_b.set_yticklabels([f"{c} ({COMP_YEARS[c]})" for c in v_names], fontsize=8.8)
    ax_b.set_xlabel("Cosine Similarity to Video Game Music (VGMIDI) in Autoseed Urstyle Space", fontsize=8.6)
    ax_b.set_title("B. Which Classical Masters Are Closest to Video Game Music?", fontsize=10.0, fontweight="bold")
    ax_b.set_xlim(min(v_vals) - 0.12, max(v_vals) + 0.12); ax_b.grid(axis="x", alpha=0.25)

    fig_png = os.path.join(OUT_DIR, "track_af_vgm_relatedness_and_instruments.png")
    fig_pdf = os.path.join(OUT_DIR, "track_af_vgm_relatedness_and_instruments.pdf")
    fig.savefig(fig_png, dpi=180); fig.savefig(fig_pdf)
    plt.close(fig)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        n_vgm_tracks=len(docs_vgm),
        macro_auc_11class=round(macro_auc_11, 4),
        balanced_acc_11class=round(bacc_11, 4),
        vgm_ovr_auc=round(vgm_ovr_auc, 4),
        vgm_closest_classical=vgm_sims,
        top_vgm_melody=[dict(intervals=list(m["motif"]), notes=intervals_to_notes(m["motif"], 72), fold=round(2**m["log2_fold"], 2), z=m["z"]) for m in ur_top_pos["VideoGame"][:5]],
        concert_classical_wavs=concert_paths,
        nes_8bit_tracks=nes_paths,
    )
    with open(os.path.join(OUT_DIR, "track_af_vgm_relatedness_and_instruments.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE Track AF in {time.time() - t0:.1f}s -> {fig_png}", flush=True)


if __name__ == "__main__":
    main()
