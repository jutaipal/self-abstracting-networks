"""Direct Verification of HASA Weitzman #1 (`guitarset_audio_f0_bends_vibrato`) on 360 Real Human
Guitar Performances (GuitarSet, Zenodo doi:10.5281/zenodo.3371780, 6 Real Guitarists x 5 Styles):

  1. Parses exact 5.8-ms string-by-string continuous F0 `pitch_contour`, `note_midi`, `chord`,
     `beat_position`, `tempo`, and `key_mode` from all 180 solo (and 180 comp) JAMS files.
  2. Runs strict ZERO-LEAKAGE progression-grouped 5-fold CV on:
       - Task A: 6-Guitarist Player Identification (`00..05`) on 180 real solos
       - Task B: 5-Style Classification (`Rock, Funk, Jazz, BN, SS`) on 180 real solos (player-grouped CV!)
     comparing `[1] Quantized MIDI Notes Only` vs `[2] + Aligned Chords (HASA Wave-0 #2)` vs
     `[3] + Continuous F0 Bends, Vibrato & String Articulation (HASA Weitzman #1)` vs `[4] Full`
     using BOTH Layer-Cake v0.1.8 Pooled Multiclass (`model_score` + `hypersphere_compress`) & Dense LR!
  3. Measures exact real-human bend depth/rise-time, vibrato width (cents), vibrato rate (Hz),
     vibrato onset delay (ms), and held-note intonation accuracy (cents) across all 180 real guitar
     solos — directly comparing against our `InTuneExpressiveBluesEngine` DSP parameters!
"""

import glob
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
from autoseed_graph.layer_cake import layer_cake_fit_multiclass

JAMS_DIR = "/home/agy/.gemini/antigravity-cli/scratch/guitar_midi_corpus/guitarset_jams/jams"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/guitarset_hasa_weitzman1_f0"
os.makedirs(OUT_DIR, exist_ok=True)

NOTE_PC_MAP = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
               "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def _softmax(lg):
    m = np.max(lg, axis=1, keepdims=True)
    e = np.exp(lg - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _parse_chord_root_qual(val: str):
    if not val or val in ("N", "X"):
        return 0, 0
    parts = val.split(":")
    r = NOTE_PC_MAP.get(parts[0], 0)
    qstr = parts[1] if len(parts) > 1 else "maj"
    if "min" in qstr:
        q = 1
    elif "7" in qstr and "maj7" not in qstr:
        q = 2
    elif "dim" in qstr:
        q = 4
    else:
        q = 0
    return r, q


def parse_guitarset_jams(path: str):
    """Extracts (meta, midi_vec, chord_vec, f0_expr_vec, human_physics_dict) from one GuitarSet JAMS file."""
    fn = os.path.basename(path)
    # Example: 03_Rock2-142-D_solo.jams -> player='03', style='Rock', prog='Rock2-142-D', role='solo'
    m = re.match(r"^(\d+)_([A-Za-z]+)(\d+)-(\d+)-([A-G][#b]?)_(solo|comp)\.jams$", fn)
    if not m:
        return None
    player, style, prog_num, tempo_s, key_s, role = m.groups()
    prog_id = f"{style}{prog_num}-{tempo_s}-{key_s}"

    with open(path) as f:
        d = json.load(f)

    # Collect per-string note_midi and pitch_contour, plus chords, beats, tempo
    notes_all = []  # (time, dur, midi_float, string_idx)
    contours_by_str = {}  # s_idx -> (t_arr, hz_arr)
    chords = []     # (time, dur, root_pc, qual)
    beats = []      # (time, beat_pos)
    tempo = float(tempo_s)

    for ann in d["annotations"]:
        ns = ann["namespace"]
        src = str(ann.get("annotation_metadata", {}).get("data_source", ""))
        dat = ann["data"]
        if ns == "note_midi" and src.isdigit():
            si = int(src)
            for ev in dat:
                notes_all.append((float(ev["time"]), float(ev["duration"]), float(ev["value"]), si))
        elif ns == "pitch_contour" and src.isdigit():
            si = int(src)
            if isinstance(dat, dict) and dat.get("time"):
                t_a = np.asarray(dat["time"], dtype=np.float64)
                v_a = dat.get("value", [])
                hz = np.array([float(x["frequency"]) if isinstance(x, dict) else float(x) for x in v_a], dtype=np.float64)
                contours_by_str[si] = (t_a, hz)
            elif isinstance(dat, list) and dat:
                t_a = np.array([float(x["time"]) for x in dat], dtype=np.float64)
                hz = np.array([float(x["value"]["frequency"]) if isinstance(x["value"], dict) else float(x["value"]) for x in dat], dtype=np.float64)
                contours_by_str[si] = (t_a, hz)
        elif ns == "chord" and not chords:
            for ev in dat:
                r, q = _parse_chord_root_qual(str(ev["value"]))
                chords.append((float(ev["time"]), float(ev["duration"]), r, q))
        elif ns == "beat_position":
            for ev in dat:
                bp = int(ev["value"].get("position", 1)) if isinstance(ev["value"], dict) else 1
                beats.append((float(ev["time"]), bp))
        elif ns == "tempo" and dat:
            tempo = float(dat[0]["value"])

    if len(notes_all) < 15:
        return None
    notes_all.sort(key=lambda x: x[0])
    spb = 60.0 / max(40.0, tempo)

    on = np.array([n[0] for n in notes_all], dtype=np.float64)
    du = np.array([n[1] for n in notes_all], dtype=np.float64)
    mf = np.array([n[2] for n in notes_all], dtype=np.float64)
    mi = np.round(mf).astype(np.int32)
    st = np.array([n[3] for n in notes_all], dtype=np.int32)

    ioi_b = np.maximum(0.04, np.diff(on) / spb)
    du_b = du / spb
    ivs = np.diff(mi)

    # ------------------------------------------------------------------
    # [1] QUANTIZED MIDI NOTES ONLY (32 features: pitch/interval/rhythm!)
    # ------------------------------------------------------------------
    iv_h = np.bincount(np.clip(ivs, -7, 7) + 7, minlength=15).astype(np.float64)
    iv_h /= (iv_h.sum() + 1e-8)
    key_pc = NOTE_PC_MAP.get(key_s, 0)
    rel_pc = (mi - key_pc) % 12
    pc_h = np.bincount(rel_pc, minlength=12).astype(np.float64)
    pc_h /= (pc_h.sum() + 1e-8)
    midi_vec = np.concatenate([
        iv_h, pc_h,
        np.array([
            np.mean(ioi_b), np.std(ioi_b), np.mean(du_b), np.std(du_b),
            float(np.mean(ioi_b <= 0.30)), float(np.mean(du_b >= 1.2)),
            float(np.mean(np.abs(ivs) == 1)), float(np.mean(np.abs(ivs) == 2)),
            float(np.mean(np.abs(ivs) == 3)), float(np.mean(np.abs(ivs) >= 5)),
            float(np.mean(ivs == 0)), float(np.mean(mi)) / 72.0, float(np.std(mi)) / 12.0,
            float(len(notes_all) / max(1.0, (on[-1] - on[0]) / spb)),  # note density per beat
        ], dtype=np.float64),
    ])

    # ------------------------------------------------------------------
    # [2] ALIGNED CHORDS & BEAT PHASE (HASA Wave-0 #2: 20 features!)
    # ------------------------------------------------------------------
    CT_SETS = [{0, 4, 7}, {0, 3, 7}, {0, 4, 7, 10}, {0, 7}, {0, 3, 6, 9}]
    c_on = np.array([c[0] for c in chords]) if chords else np.array([0.0])
    b_on = np.array([b[0] for b in beats]) if beats else np.array([0.0])
    deg_h = np.zeros(12, dtype=np.float64)
    is_ct = np.zeros(len(mi), dtype=np.int32)
    beat_devs = []
    on_strong = np.zeros(len(mi), dtype=bool)
    offbeat = np.zeros(len(mi), dtype=bool)

    for i, (t_i, d_i, p_i) in enumerate(zip(on, du, mi)):
        if chords:
            ci = max(0, min(len(chords) - 1, int(np.searchsorted(c_on, t_i, side="right") - 1)))
            r_c, q_c = chords[ci][2], chords[ci][3]
            rel_c = (int(p_i) - r_c) % 12
            deg_h[rel_c] += min(d_i, 1.5)
            is_ct[i] = 1 if rel_c in CT_SETS[q_c] else 0
        if beats:
            bi = max(0, min(len(beats) - 1, int(np.searchsorted(b_on, t_i, side="right") - 1)))
            b_frac = (t_i - beats[bi][0]) / spb
            beat_devs.append(b_frac - round(b_frac * 2.0) / 2.0)  # micro-timing deviation from 8th grid!
            if beats[bi][1] in (1, 3) and abs(b_frac) < 0.18:
                on_strong[i] = True
            if abs((b_frac % 1.0) - 0.5) < 0.16:
                offbeat[i] = True
    deg_h /= (deg_h.sum() + 1e-8)
    ct_ct = float(np.mean((is_ct[:-1] == 1) & (is_ct[1:] == 1)))
    nct_ct = float(np.mean((is_ct[:-1] == 0) & (is_ct[1:] == 1) & (np.abs(ivs) <= 2)))
    chord_vec = np.concatenate([
        deg_h,
        np.array([
            float(np.mean(is_ct)), ct_ct, nct_ct,
            float(np.mean(is_ct[on_strong])) if np.any(on_strong) else float(np.mean(is_ct)),
            float(np.mean(offbeat)),
            float(np.mean(beat_devs)) if beat_devs else 0.0,         # laid-back vs rushing micro-timing!
            float(np.std(beat_devs)) if beat_devs else 0.0,          # groove rubato/swing!
            float(tempo / 120.0),
        ], dtype=np.float64),
    ])

    # ------------------------------------------------------------------
    # [3] REAL CONTINUOUS 5.8-ms F0 BENDS, VIBRATO & STRING ARTICULATION
    #     (HASA Weitzman #1: 24 features + human physics measurements!)
    # ------------------------------------------------------------------
    str_h = np.bincount(np.clip(st, 0, 5), minlength=6).astype(np.float64)
    str_h /= (str_h.sum() + 1e-8)
    same_str_frac = float(np.mean(st[1:] == st[:-1]))
    # Micro-intonation offset from equal temperament (cents)
    micro_cents = (mf - mi) * 100.0

    bend_depths_c = []       # Positive pitch rise >= 45 cents inside a single note!
    bend_rise_ms = []
    vib_widths_c = []        # Peak-to-peak/2 (half-amplitude +/- cents) on sustained notes >= 0.30s!
    vib_rates_hz = []
    vib_delays_ms = []
    held_inton_errs = []     # Median |cents| deviation on steady held notes!
    note_f0_ranges = []
    note_f0_slopes = []
    n_bends, n_vibs, n_slides, n_held = 0, 0, 0, 0

    for t_i, d_i, p_f, si in notes_all:
        if si not in contours_by_str or d_i < 0.08:
            continue
        ta, hza = contours_by_str[si]
        i0 = int(np.searchsorted(ta, t_i))
        i1 = int(np.searchsorted(ta, t_i + d_i))
        if i1 - i0 < 6:
            continue
        hz_seg = hza[i0:i1]
        t_seg = ta[i0:i1] - t_i
        ok = hz_seg > 40.0
        if np.sum(ok) < 6:
            continue
        hz_seg = hz_seg[ok]; t_seg = t_seg[ok]
        midi_c = 69.0 + 12.0 * np.log2(hz_seg / 440.0)
        # Convert to cents relative to starting pitch (first 3 frames median)
        start_m = float(np.median(midi_c[:min(4, len(midi_c))]))
        rel_c = (midi_c - start_m) * 100.0
        rng_c = float(np.percentile(rel_c, 95) - np.percentile(rel_c, 5))
        note_f0_ranges.append(rng_c)
        # Linear pitch slope (cents / sec)
        if t_seg[-1] > 0.05:
            slope = float((np.median(rel_c[-4:]) - np.median(rel_c[:4])) / max(0.05, t_seg[-1]))
            note_f0_slopes.append(slope)

        # Detect string bend (clear monotonic rise >= 55 cents & <= 320 cents!)
        peak_up = float(np.percentile(rel_c, 95))
        if 55.0 <= peak_up <= 320.0:
            n_bends += 1
            bend_depths_c.append(peak_up)
            # Time to reach 80% of peak bend
            hit_idx = np.flatnonzero(rel_c >= 0.80 * peak_up)
            if len(hit_idx):
                bend_rise_ms.append(float(t_seg[hit_idx[0]] * 1000.0))
        elif rng_c >= 140.0 and abs(float(np.median(rel_c[-3:]) - np.median(rel_c[:3]))) >= 120.0:
            n_slides += 1

        # Measure vibrato & held-note intonation on sustained notes >= 0.30s!
        if d_i >= 0.30 and len(midi_c) >= 40:
            n_held += 1
            # Steady-state second half for intonation accuracy
            tail_m = midi_c[len(midi_c) // 3:]
            held_inton_errs.append(abs(float(np.median(tail_m) - round(float(np.median(tail_m))))) * 100.0)
            # Detrend linearly to isolate pure vibrato oscillation!
            t_u = np.linspace(t_seg[0], t_seg[-1], len(t_seg))
            dt_u = float((t_u[-1] - t_u[0]) / max(1, len(t_u) - 1))
            if dt_u > 0.001:
                y_u = np.interp(t_u, t_seg, rel_c)
                poly = np.polyfit(t_u, y_u, 1)
                detr = y_u - np.polyval(poly, t_u)
                # FFT in musical vibrato band [3.0 .. 9.5 Hz]
                spec = np.abs(np.fft.rfft(detr * np.hanning(len(detr))))
                freqs = np.fft.rfftfreq(len(detr), d=dt_u)
                band = (freqs >= 3.0) & (freqs <= 9.5)
                if np.any(band):
                    b_spec = spec[band]; b_freqs = freqs[band]
                    pk_i = int(np.argmax(b_spec))
                    # Half-amplitude (+/- cents) estimated from RMS * sqrt(2)
                    half_amp = float(np.std(detr[len(detr) // 4:]) * math.sqrt(2.0))
                    if half_amp >= 8.0 and b_spec[pk_i] > 1.8 * float(np.median(spec[freqs >= 1.5])):
                        n_vibs += 1
                        vib_widths_c.append(min(85.0, half_amp))
                        vib_rates_hz.append(float(b_freqs[pk_i]))
                        # Onset delay: first time |detr| exceeds 60% of half_amp
                        vi = np.flatnonzero(np.abs(detr) >= 0.60 * half_amp)
                        if len(vi):
                            vib_delays_ms.append(float(t_u[vi[0]] * 1000.0))

    n_tot = max(1, len(notes_all))
    f0_vec = np.concatenate([
        str_h,                                                                                 # 6
        np.array([
            same_str_frac,
            float(np.mean(micro_cents)), float(np.std(micro_cents)),
            float(np.mean(np.abs(micro_cents))),
            n_bends / n_tot,
            n_vibs / max(1, n_held),
            n_slides / n_tot,
            float(np.mean(bend_depths_c)) / 100.0 if bend_depths_c else 0.0,
            float(np.percentile(bend_depths_c, 90)) / 100.0 if bend_depths_c else 0.0,
            float(np.mean(bend_rise_ms)) / 200.0 if bend_rise_ms else 0.0,
            float(np.mean(vib_widths_c)) / 30.0 if vib_widths_c else 0.0,
            float(np.mean(vib_rates_hz)) / 6.0 if vib_rates_hz else 0.0,
            float(np.mean(note_f0_ranges)) / 100.0 if note_f0_ranges else 0.0,
            float(np.std(note_f0_ranges)) / 100.0 if note_f0_ranges else 0.0,
            float(np.percentile(note_f0_ranges, 90)) / 100.0 if note_f0_ranges else 0.0,
            float(np.mean(note_f0_slopes)) / 100.0 if note_f0_slopes else 0.0,
            float(np.std(note_f0_slopes)) / 200.0 if note_f0_slopes else 0.0,
            float(np.mean(held_inton_errs)) / 30.0 if held_inton_errs else 0.0,
        ], dtype=np.float64),                                                                  # 18 -> total 24!
    ])

    phys = dict(
        bend_depths_c=bend_depths_c, bend_rise_ms=bend_rise_ms,
        vib_widths_c=vib_widths_c, vib_rates_hz=vib_rates_hz, vib_delays_ms=vib_delays_ms,
        held_inton_errs=held_inton_errs, n_bends=n_bends, n_vibs=n_vibs, n_held=n_held, n_notes=len(notes_all),
    )
    meta = dict(file=fn, player=player, style=style, prog_id=prog_id, role=role)
    return meta, midi_vec, chord_vec, f0_vec, phys


def eval_modality_stack(name: str, X_dict: dict, y: np.ndarray, groups: np.ndarray, n_cls: int) -> dict:
    print(f"\n================ {name} (N={len(y)}, C={n_cls}, strict GroupKFold!) ================", flush=True)
    gkf = GroupKFold(n_splits=min(5, len(set(groups))))
    out = {}
    for m_name, X_mat in X_dict.items():
        P_lr = np.zeros((len(y), n_cls))
        P_lc = np.zeros((len(y), n_cls))
        ks = []
        for fi, (tr, te) in enumerate(gkf.split(X_mat, y, groups)):
            sc = StandardScaler().fit(X_mat[tr])
            Xtr_z, Xte_z = sc.transform(X_mat[tr]), sc.transform(X_mat[te])
            clf = LogisticRegression(C=0.35, max_iter=1500, class_weight="balanced").fit(Xtr_z, y[tr])
            P_lr[te] = clf.predict_proba(Xte_z)

            fit = layer_cake_fit_multiclass(
                Xtr_z, y[tr], n_classes=n_cls, max_layers=8, per_layer_k=4,
                joint_solve=True, prune_tol=0.015, max_corr=0.85, l2_reg=0.10,
                n_null=29, alpha=0.05, null_mode="model_score", val_mode="none",
                hypersphere_compress=True, seed=100 + fi,
            )
            aids = fit["active_ids"]; ks.append(len(aids))
            W = np.asarray(fit["weights"]); b = np.asarray(fit["bias"])
            P_lc[te] = _softmax((Xte_z[:, aids] @ W + b[None, :]) if aids else np.broadcast_to(b[None, :], (len(te), n_cls)))

        auc_lr = float(np.mean([roc_auc_score((y == c).astype(int), P_lr[:, c]) for c in range(n_cls)]))
        t1_lr  = float(np.mean(np.argmax(P_lr, axis=1) == y))
        auc_lc = float(np.mean([roc_auc_score((y == c).astype(int), P_lc[:, c]) for c in range(n_cls)]))
        t1_lc  = float(np.mean(np.argmax(P_lc, axis=1) == y))
        out[m_name] = dict(
            lr_auc=round(auc_lr, 4), lr_top1=round(t1_lr, 4),
            lc_v018_auc=round(auc_lc, 4), lc_v018_top1=round(t1_lc, 4),
            lc_mean_k=round(float(np.mean(ks)), 1),
        )
        print(f"  [{m_name:28s}] LR: AUC={auc_lr:.4f} Top-1={100*t1_lr:5.1f}% | "
              f"LC-v0.1.8: AUC={auc_lc:.4f} Top-1={100*t1_lc:5.1f}% (k={np.mean(ks):.1f})", flush=True)
    return out


def main():
    t0 = time.time()
    print("\n================ PARSING ALL 360 GUITARSET REAL HUMAN PERFORMANCES (5.8-ms F0 CONTOURS!) ================", flush=True)
    files = sorted(glob.glob(os.path.join(JAMS_DIR, "*.jams")))
    solos, all_perf = [], []
    for fp in files:
        res = parse_guitarset_jams(fp)
        if res is not None:
            all_perf.append(res)
            if res[0]["role"] == "solo":
                solos.append(res)
    print(f"  Parsed {len(all_perf)} performances ({len(solos)} solos + {len(all_perf)-len(solos)} comping tracks)", flush=True)

    # --- A. 6-Player Real Human Guitarist ID on 180 Solos (grouped by chord progression -> ZERO song leakage!) ---
    players = sorted({r[0]["player"] for r in solos})
    p2i = {p: i for i, p in enumerate(players)}
    styles = sorted({r[0]["style"] for r in solos})
    s2i = {s: i for i, s in enumerate(styles)}

    Xm = np.stack([r[1] for r in solos])
    Xc = np.stack([r[2] for r in solos])
    Xf = np.stack([r[3] for r in solos])
    y_player = np.array([p2i[r[0]["player"]] for r in solos], dtype=np.int64)
    y_style  = np.array([s2i[r[0]["style"]] for r in solos], dtype=np.int64)
    g_prog   = np.array([r[0]["prog_id"] for r in solos])
    g_player = np.array([r[0]["player"] for r in solos])

    X_stack = {
        "1_midi_notes_only":           Xm,
        "2_plus_chords_wave0":         np.hstack([Xm, Xc]),
        "3_plus_f0_bends_weitzman1":   np.hstack([Xm, Xf]),
        "4_full_midi_chords_f0":       np.hstack([Xm, Xc, Xf]),
    }

    res_player = eval_modality_stack("TASK A: 6 REAL HUMAN GUITARISTS (180 Solos, Progression-Split CV)", X_stack, y_player, g_prog, len(players))
    res_style  = eval_modality_stack("TASK B: 5 MUSICAL STYLES (180 Solos, Player-Split CV — Unseen Guitarists!)", X_stack, y_style, g_player, len(styles))

    # --- B. REAL HUMAN GUITAR BEND & VIBRATO PHYSICS vs OUR DSP ENGINE! ---
    all_bd = [x for r in solos for x in r[4]["bend_depths_c"]]
    all_br = [x for r in solos for x in r[4]["bend_rise_ms"]]
    all_vw = [x for r in solos for x in r[4]["vib_widths_c"]]
    all_vr = [x for r in solos for x in r[4]["vib_rates_hz"]]
    all_vd = [x for r in solos for x in r[4]["vib_delays_ms"]]
    all_ie = [x for r in solos for x in r[4]["held_inton_errs"]]
    tot_b  = sum(r[4]["n_bends"] for r in solos)
    tot_v  = sum(r[4]["n_vibs"] for r in solos)
    tot_h  = sum(r[4]["n_held"] for r in solos)
    tot_n  = sum(r[4]["n_notes"] for r in solos)

    human_phys = dict(
        n_solos=len(solos), total_notes=tot_n, total_bends_detected=tot_b,
        bend_rate_pct=round(100.0 * tot_b / max(1, tot_n), 2),
        bend_depth_median_cents=round(float(np.median(all_bd)), 1) if all_bd else 0.0,
        bend_depth_iqr_cents=[round(float(np.percentile(all_bd, 25)), 1), round(float(np.percentile(all_bd, 75)), 1)] if all_bd else [0, 0],
        bend_rise_median_ms=round(float(np.median(all_br)), 1) if all_br else 0.0,
        vibrato_rate_on_held_pct=round(100.0 * tot_v / max(1, tot_h), 1),
        vibrato_half_amp_median_cents=round(float(np.median(all_vw)), 1) if all_vw else 0.0,
        vibrato_half_amp_iqr_cents=[round(float(np.percentile(all_vw, 25)), 1), round(float(np.percentile(all_vw, 75)), 1)] if all_vw else [0, 0],
        vibrato_freq_median_hz=round(float(np.median(all_vr)), 2) if all_vr else 0.0,
        vibrato_delay_median_ms=round(float(np.median(all_vd)), 1) if all_vd else 0.0,
        held_note_intonation_median_err_cents=round(float(np.median(all_ie)), 1) if all_ie else 0.0,
        our_dsp_params=dict(vib_half_amp_cents=25.0, vib_freq_hz=5.8, vib_delay_ms=160.0, bend_rise_ms=140.0),
    )
    print("\n================ REAL HUMAN GUITAR BEND & VIBRATO PHYSICS (180 GUITARSET SOLOS) ================", flush=True)
    print(f"  Total notes={tot_n:,} | Bends (>=55c)={tot_b} ({human_phys['bend_rate_pct']:.1f}%) | "
          f"Median bend depth={human_phys['bend_depth_median_cents']:.0f}c (IQR {human_phys['bend_depth_iqr_cents']}) | "
          f"Rise time={human_phys['bend_rise_median_ms']:.0f}ms (Our DSP: 140ms!)", flush=True)
    print(f"  Vibrato on held notes (>=0.3s)={tot_v}/{tot_h} ({human_phys['vibrato_rate_on_held_pct']:.1f}%) | "
          f"Half-amp=+/-{human_phys['vibrato_half_amp_median_cents']:.1f}c (IQR {human_phys['vibrato_half_amp_iqr_cents']}, Our DSP: +/-25c!) | "
          f"Freq={human_phys['vibrato_freq_median_hz']:.2f} Hz (Our DSP: 5.8 Hz!) | Delay={human_phys['vibrato_delay_median_ms']:.0f}ms (Our DSP: 160ms!)", flush=True)
    print(f"  Held-note intonation accuracy: median |err| = {human_phys['held_note_intonation_median_err_cents']:.1f} cents!", flush=True)

    # Save summary plot
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), facecolor="#0f172a")
    def _st(ax, title):
        ax.set_facecolor("#1e293b"); ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values(): sp.set_color("#334155")

    keys = ["1_midi_notes_only", "2_plus_chords_wave0", "3_plus_f0_bends_weitzman1", "4_full_midi_chords_f0"]
    lbls = ["MIDI Notes\nOnly", "+Chords\n(Wave-0 #2)", "+Audio F0\n(Weitzman #1)", "Full Stack\n(MIDI+Ch+F0)"]
    x = np.arange(4); w = 0.34
    for ax, res, ttl in [
        (axes[0], res_player, "A. 6 Real Human Guitarists (Progression-Split CV)"),
        (axes[1], res_style,  "B. 5 Musical Styles (Unseen-Player CV)"),
    ]:
        lrv = [res[k]["lr_auc"] for k in keys]
        lcv = [res[k]["lc_v018_auc"] for k in keys]
        ax.bar(x - w/2, lrv, w, color="#38bdf8", label="Dense LR (Macro AUC)")
        ax.bar(x + w/2, lcv, w, color="#34d399", label="Layer-Cake v0.1.8 Pooled MC")
        for xi, a_v, b_v in zip(x, lrv, lcv):
            ax.text(xi - w/2, a_v + 0.012, f"{a_v:.3f}", ha="center", color="#f8fafc", fontsize=8.0, fontweight="bold")
            ax.text(xi + w/2, b_v + 0.012, f"{b_v:.3f}", ha="center", color="#a7f3d0", fontsize=8.0, fontweight="bold")
        ax.set_ylim(0.50, 1.02); ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.2)
        ax.set_ylabel("5-Fold Group-Split Macro ROC-AUC", color="#cbd5e1", fontsize=9)
        ax.legend(fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower right")
        _st(ax, ttl)

    fig.suptitle("GuitarSet (180 Real Human Guitar Solos, 5.8-ms F0 Contours): Direct Test of HASA Weitzman #1 Prediction",
                 color="#f59e0b", fontsize=12.0, fontweight="bold", y=1.01)
    out_p = os.path.join(OUT_DIR, "guitarset_hasa_weitzman1_f0.png")
    plt.savefig(out_p, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    out_j = os.path.join(OUT_DIR, "guitarset_hasa_weitzman1_summary.json")
    with open(out_j, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), task_a_6players=res_player, task_b_5styles=res_style, human_physics=human_phys), f, indent=2)
    print(f"\nDONE GuitarSet Audit in {time.time() - t0:.1f}s -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
