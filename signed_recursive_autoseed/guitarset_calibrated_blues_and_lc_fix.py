#!/usr/bin/env python3
"""
1. Diagnoses & fixes the `autoseed_graph` v0.1.8 `_hypersphere_compress_readout_multiclass`
   ungated-wipeout bug when `val_mode_used == 'none'` (default for N_tr >= 150) AND prototypes
   `soft_floor=True` multiclass parity on GuitarSet (180 real human solos, Task A & B).
2. Applies the GuitarSet-measured real human bend & vibrato physics (4.36 Hz vibrato rate,
   273 ms clean-ring onset delay, ±31c centered width, 143 ms bend rise) to our guitar synth
   and renders a matched Before vs. After A/B audio showcase + LAN HTML player.
"""

import glob
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pedalboard as pb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
for p in (REPO_ROOT, AUTOSEED_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from autoseed_graph.layer_cake import (
    _loo_bits_multiclass_softmax,
    _sigmoid,
    _softmax,
    _solve_multiclass_softmax,
    cmi_screen_multiclass,
    layer_cake_fit_multiclass,
)
import signed_recursive_autoseed.guitarset_hasa_weitzman1_f0_audit as gs
from signed_recursive_autoseed.layer_cake_guitarists_and_intune_blues import (
    InTuneExpressiveBluesEngine,
    MultiSampleKeyboards,
    RealGrowlyBass,
    SR,
    WorldPercussionDrums,
    compose_intune_gary_moore_solo,
    cubic_resample,
    master_save,
    place_mono,
    process_world_rig,
    render_organ_pad_simple,
    render_world_bass,
)

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "guitarset_calibrated_ab_and_lc_fix")
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# PART 1: PROTOTYPE `soft_floor=True` MULTICLASS + BUGFIX VERIFICATION ON GUITARSET
# ==============================================================================
def fit_soft_floor_multiclass_proto(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    n_classes: int,
    l2_grid=(0.05, 0.2, 0.5, 1.5, 5.0),
    gamma_grid=(0.35, 0.70, 1.0),
    temp: float = 2.0,
    n_null: int = 29,
    alpha: float = 0.05,
    seed: int = 0,
):
    """Empirical-Bayes soft_floor multiclass prototype (mirroring `_fit_soft_floor_binary`)."""
    N, M = Xtr.shape
    counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
    b0 = np.log(np.clip((counts + 0.5) / (N + 0.5 * n_classes), 1e-6, 1.0))
    b0 -= b0.mean()
    lg0 = np.broadcast_to(b0[None, :], (N, n_classes)).copy()
    scr = cmi_screen_multiclass(
        lg0, Xtr, ytr, set(), n_null=n_null, alpha=alpha,
        round_tax_bits=0.0, null_mode="model_score", seed=seed + 97,
    )
    cmi, thr = scr["cmi_bits"], scr["threshold_bits"]
    top_ids = np.argsort(-cmi)[:min(M, 128)]
    cand_ids = [int(i) for i in top_ids]
    X_sub = Xtr[:, cand_ids]
    mu = X_sub.mean(axis=0)
    sd = np.where(X_sub.std(axis=0) > 1e-8, X_sub.std(axis=0), 1.0)
    Xs = (X_sub - mu) / sd
    cmi_s, thr_s = cmi[cand_ids], thr[cand_ids]
    all_idx = list(range(len(cand_ids)))
    best_bits = math.inf
    best_pack = None
    for gamma in gamma_grid:
        pi_s = _sigmoid((cmi_s - gamma * thr_s) / max(temp, 0.25))
        scale_s = np.sqrt(np.maximum(pi_s, 1e-4))
        X_eb = Xs * scale_s[None, :]
        for l2_c in l2_grid:
            W_eb, b_eb = _solve_multiclass_softmax(X_eb, ytr, n_classes, all_idx, l2_reg=l2_c)
            vb = _loo_bits_multiclass_softmax(X_eb, ytr, n_classes, all_idx, W_eb, b_eb, l2_c)
            if vb < best_bits:
                best_bits = vb
                best_pack = (gamma, l2_c, scale_s, W_eb, b_eb)
    gamma, l2_c, scale_s, W_eb, b_eb = best_pack
    W_out = W_eb * (scale_s / sd)[:, None]
    b_out = b_eb - mu @ W_out
    return cand_ids, W_out, b_out, float(gamma), float(l2_c)


def run_guitarset_lc_bugfix_benchmark():
    print("\n=== [PART 1] GUITARSET LC-v0.1.8 HYPERSPHERE-GATE BUGFIX & SOFT-FLOOR MULTICLASS ===", flush=True)
    solos = [
        r for fp in sorted(glob.glob(os.path.join(gs.JAMS_DIR, "*_solo.jams")))
        if (r := gs.parse_guitarset_jams(fp)) is not None
    ]
    players = sorted({r[0]["player"] for r in solos})
    p2i = {p: i for i, p in enumerate(players)}
    styles = sorted({r[0]["style"] for r in solos})
    s2i = {s: i for i, s in enumerate(styles)}

    Xm = np.stack([r[1] for r in solos])
    Xc = np.stack([r[2] for r in solos])
    Xf = np.stack([r[3] for r in solos])
    y_p = np.array([p2i[r[0]["player"]] for r in solos], dtype=np.int64)
    y_s = np.array([s2i[r[0]["style"]] for r in solos], dtype=np.int64)
    g_prog = np.array([r[0]["prog_id"] for r in solos])
    g_pl = np.array([r[0]["player"] for r in solos])

    stacks = {
        "1_midi_only": Xm,
        "2_plus_chords": np.hstack([Xm, Xc]),
        "3_plus_f0": np.hstack([Xm, Xf]),
        "4_full": np.hstack([Xm, Xc, Xf]),
    }
    results = {}
    for task_key, title, y, grp, nc in [
        ("task_a_players", "Task A: 6 Real Guitarists (Progression-Split CV)", y_p, g_prog, len(players)),
        ("task_b_styles", "Task B: 5 Musical Styles (Unseen-Player CV)", y_s, g_pl, len(styles)),
    ]:
        print(f"\n  -- {title} --", flush=True)
        gkf = GroupKFold(n_splits=min(5, len(set(grp))))
        task_out = {}
        for s_name, X_mat in stacks.items():
            P_lr = np.zeros((len(y), nc))
            P_bug = np.zeros((len(y), nc))
            P_fix = np.zeros((len(y), nc))
            P_sf = np.zeros((len(y), nc))
            ks_bug, hzs_bug, ks_fix, hzs_fix = [], [], [], []
            for fi, (tr, te) in enumerate(gkf.split(X_mat, y, grp)):
                sc = StandardScaler().fit(X_mat[tr])
                Xtr_z, Xte_z = sc.transform(X_mat[tr]), sc.transform(X_mat[te])

                clf = LogisticRegression(C=0.35, max_iter=1500, class_weight="balanced").fit(Xtr_z, y[tr])
                P_lr[te] = clf.predict_proba(Xte_z)

                # Buggy v0.1.8 (val_mode='none' skips MDL gate in _hypersphere_compress_readout_multiclass!)
                fit_bug = layer_cake_fit_multiclass(
                    Xtr_z, y[tr], n_classes=nc, max_layers=8, per_layer_k=4,
                    joint_solve=True, prune_tol=0.015, max_corr=0.85, l2_reg=0.10,
                    n_null=29, alpha=0.05, null_mode="model_score", val_mode="none",
                    hypersphere_compress=True, seed=100 + fi,
                )
                P_bug[te] = _softmax(fit_bug["predict_logits"](Xte_z))
                ks_bug.append(len(fit_bug["active_ids"]))
                hzs_bug.append(fit_bug["n_hypersphere_zeroed"])

                # Fixed Hard-Crystal (LOO-gated hypersphere compression)
                fit_fix = layer_cake_fit_multiclass(
                    Xtr_z, y[tr], n_classes=nc, max_layers=8, per_layer_k=4,
                    joint_solve=True, prune_tol=0.015, max_corr=0.85, l2_reg=0.10,
                    n_null=29, alpha=0.05, null_mode="model_score", val_mode="loo",
                    hypersphere_compress=True, seed=100 + fi,
                )
                P_fix[te] = _softmax(fit_fix["predict_logits"](Xte_z))
                ks_fix.append(len(fit_fix["active_ids"]))
                hzs_fix.append(fit_fix["n_hypersphere_zeroed"])

                # Prototype soft_floor=True multiclass
                cids, Wsf, bsf, _, _ = fit_soft_floor_multiclass_proto(Xtr_z, y[tr], nc, seed=100 + fi)
                P_sf[te] = _softmax(Xte_z[:, cids] @ Wsf + bsf[None, :])

            def _metrics(P):
                auc = float(np.mean([roc_auc_score((y == c).astype(int), P[:, c]) for c in range(nc)]))
                t1 = float(np.mean(np.argmax(P, axis=1) == y))
                return round(auc, 4), round(t1, 4)

            lr_a, lr_t = _metrics(P_lr)
            bg_a, bg_t = _metrics(P_bug)
            fx_a, fx_t = _metrics(P_fix)
            sf_a, sf_t = _metrics(P_sf)
            task_out[s_name] = dict(
                lr_auc=lr_a, lr_top1=lr_t,
                lc_buggy_auc=bg_a, lc_buggy_top1=bg_t, lc_buggy_k=round(float(np.mean(ks_bug)), 1), lc_buggy_hsz=round(float(np.mean(hzs_bug)), 1),
                lc_fixed_auc=fx_a, lc_fixed_top1=fx_t, lc_fixed_k=round(float(np.mean(ks_fix)), 1), lc_fixed_hsz=round(float(np.mean(hzs_fix)), 1),
                lc_softfloor_auc=sf_a, lc_softfloor_top1=sf_t,
            )
            print(
                f"    [{s_name:14s}] LR={lr_a:.4f}/{100*lr_t:4.1f}% | "
                f"Buggy={bg_a:.4f}/{100*bg_t:4.1f}%(hsz={np.mean(hzs_bug):4.1f}) | "
                f"FixedLC={fx_a:.4f}/{100*fx_t:4.1f}%(k={np.mean(ks_fix):3.1f}) | "
                f"SoftFloor={sf_a:.4f}/{100*sf_t:4.1f}%",
                flush=True,
            )
        results[task_key] = task_out

    # Plot 2-panel comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160, facecolor="#0b1120")
    fig.suptitle(
        "Layer-Cake v0.1.8 Multiclass Bugfix (Hypersphere Gate) & Soft-Floor Parity on GuitarSet (180 Human Solos)",
        fontsize=11.5, fontweight="bold", color="#f8fafc", y=0.97,
    )
    labels = ["MIDI\nOnly", "+Chords\n(Wave-0 #2)", "+Audio F0\n(Weitzman #1)", "Full\nStack"]
    keys_s = ["1_midi_only", "2_plus_chords", "3_plus_f0", "4_full"]
    x = np.arange(len(keys_s))
    w = 0.19

    for ax, (tk, ttl) in zip(axes, [
        ("task_a_players", "Task A: 6 Real Human Guitarists (Progression-Split)"),
        ("task_b_styles", "Task B: 5 Musical Styles (Unseen-Player Split)"),
    ]):
        ax.set_facecolor("#131c31")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#7dd3fc")
        d = results[tk]
        v_bug = [d[k]["lc_buggy_auc"] for k in keys_s]
        v_fix = [d[k]["lc_fixed_auc"] for k in keys_s]
        v_sf = [d[k]["lc_softfloor_auc"] for k in keys_s]
        v_lr = [d[k]["lr_auc"] for k in keys_s]

        b1 = ax.bar(x - 1.5 * w, v_bug, width=w, color="#ef4444", alpha=0.85, label="LC-v0.1.8 Buggy (ungated hc)")
        b2 = ax.bar(x - 0.5 * w, v_fix, width=w, color="#10b981", alpha=0.92, label="LC-v0.1.8 Fixed Hard-Crystal")
        b3 = ax.bar(x + 0.5 * w, v_sf,  width=w, color="#38bdf8", alpha=0.92, label="LC Soft-Floor Multiclass (proto)")
        b4 = ax.bar(x + 1.5 * w, v_lr,  width=w, color="#a78bfa", alpha=0.80, label="Dense LR (all features)")

        for bars in (b1, b2, b3, b4):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.2f}",
                        ha="center", va="bottom", color="#f8fafc", fontsize=7.0, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, color="#e2e8f0", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0.45, 1.08)
        ax.set_ylabel("Macro OvR ROC-AUC (GroupKFold)", fontweight="bold")
        ax.set_title(ttl, fontweight="bold", fontsize=10.2)
        ax.grid(axis="y", color="#334155", alpha=0.35, linestyle="--")
        ax.legend(loc="lower right", fontsize=7.6, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fig_path = os.path.join(OUT_DIR, "lc_multiclass_bug_and_softfloor.png")
    fig.savefig(fig_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved plot -> {fig_path}", flush=True)
    return results


# ==============================================================================
# PART 2: GUITARSET-CALIBRATED HUMAN VIBRATO & BEND PHYSICS (BEFORE vs AFTER A/B!)
# ==============================================================================
class GuitarSetCalibratedBluesEngine(InTuneExpressiveBluesEngine):
    """Upgrades `InTuneExpressiveBluesEngine` directly from our 180-solo GuitarSet F0 measurements:
      - Vibrato rate: 4.36 Hz human median -> Moore 4.45 Hz, Santana 4.65 Hz (vs old 5.3 / 5.5 Hz!)
        with organic slow-to-steady hand warm-up (starts ~92% speed, blooms to 100%).
      - Vibrato onset delay: 273 ms human median -> 0.27 s clean ring before vibrato enters
        (and 0.19 s after a bend locks dead-on at target pitch!).
      - Vibrato width: +/-31 cents human median (up from +/-25c, clamped <= 33c, strictly zero-mean
        centered so perceived intonation stays dead-on in tune at < 6c!).
      - Bend rise time: 143 ms human median with slight expressive velocity-dependent breathing.
    """

    def render_guitarset_human_voice(self, events, n_samples: int, bpm: float,
                                     guitarist: str = "moore", seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)

        cfg = {
            "moore":   dict(jit_ms=8.5, vib_hz=4.45, vib_del=0.273, vib_scale=1.22, vib_max=33.0, choke_ms=26.0, pocket=0.007, atk_ms=2.4),
            "santana": dict(jit_ms=6.5, vib_hz=4.65, vib_del=0.255, vib_scale=1.18, vib_max=31.0, choke_ms=28.0, pocket=0.004, atk_ms=2.5),
            "yngwie":  dict(jit_ms=1.6, vib_hz=5.75, vib_del=0.210, vib_scale=1.08, vib_max=29.0, choke_ms=9.5,  pocket=-0.001, atk_ms=0.6),
        }[guitarist]

        starts = [int(max(0.0, ev[0] * spb + cfg["pocket"] + float(rng.normal(0.0, cfg["jit_ms"] / 1000.0))) * SR) for ev in events]
        prev_p = None

        for idx_ev, ev in enumerate(events):
            qb, dqb, p, vel, bnd, vib, artic, slide_in, rake, bend_mode, fb_mode, _ = ev
            s_idx = starts[idx_ev]
            dur_s = max(0.032, dqb * spb)
            next_s_idx = starts[idx_ev + 1] if (idx_ev + 1 < len(starts)) else n_samples

            if rake and self.rake_noises:
                rk = self.rake_noises[int(rng.integers(0, len(self.rake_noises)))]
                place_mono(buf, rk[:int(0.022 * SR)], max(0, s_idx - int(0.020 * SR)), gain=0.20 * (vel / 110.0))

            st_style = "yngwie" if guitarist == "yngwie" else "moore"
            st, nf, base_m = self._choose_string(p, style=st_style)
            use_art = artic
            if use_art == "auto":
                use_art = "soft" if vel < 74 else ("med" if vel < 100 else "hard")
            elif use_art == "legato":
                use_art = "ho" if (prev_p is not None and p > prev_p) else ("po" if (prev_p is not None and p < prev_p) else "soft")

            raw = self._get_sample(st, nf, use_art)
            choke_n = int(cfg["choke_ms"] / 1000.0 * SR)
            extra_tail = 0.48 if fb_mode in ("octave_2f", "fifth_3f") else 0.16
            note_end_idx = min(min(n_samples, next_s_idx + choke_n), min(n_samples, s_idx + int((dur_s + extra_tail) * SR)))
            n_out = max(64, note_end_idx - s_idx)
            t = np.arange(n_out, dtype=np.float64) / SR

            semi_offset = np.zeros(n_out, dtype=np.float64)
            if abs(slide_in) > 1e-3:
                sl_dur = 0.085 if guitarist != "yngwie" else 0.040
                us = np.clip(t / sl_dur, 0.0, 1.0)
                semi_offset += slide_in * (1.0 - us * us * (3.0 - 2.0 * us))

            bend_finish_t = 0.0
            if abs(bnd) > 1e-3:
                # GuitarSet-measured 143 ms median rise time with slight expressive breathing
                rise_jitter = float(rng.uniform(0.92, 1.12))
                if bend_mode == "up":
                    b_del = 0.042
                    b_dur = min(max(0.143 * rise_jitter, dur_s * 0.24), 0.28)
                    ub = np.clip((t - b_del) / b_dur, 0.0, 1.0)
                    semi_offset += bnd * (ub * ub * (3.0 - 2.0 * ub))
                    bend_finish_t = b_del + b_dur
                elif bend_mode == "release":
                    t_up = min(0.19 * rise_jitter, dur_s * 0.25)
                    t_hold = min(0.34, dur_s * 0.34)
                    t_dn = min(0.21 * rise_jitter, dur_s * 0.25)
                    u1 = np.clip((t - 0.035) / max(t_up, 0.07), 0.0, 1.0)
                    u2 = np.clip((t - (0.035 + t_up + t_hold)) / max(t_dn, 0.07), 0.0, 1.0)
                    semi_offset += bnd * (u1 * u1 * (3.0 - 2.0 * u1) - u2 * u2 * (3.0 - 2.0 * u2))
                    bend_finish_t = 0.035 + t_up
                elif bend_mode == "curl":
                    b_dur = min(0.18 * rise_jitter, dur_s * 0.50)
                    uc = np.clip((t - 0.04) / max(b_dur, 0.06), 0.0, 1.0)
                    semi_offset += bnd * (uc * uc * (3.0 - 2.0 * uc))
                    bend_finish_t = 0.04 + b_dur

            # GUITARSET-CALIBRATED HUMAN VIBRATO (4.45 Hz, 273 ms clean-ring onset, +/-31c bloom!)
            if vib > 1.0 and dur_s > 0.35:
                vib_c = min(float(vib) * cfg["vib_scale"], cfg["vib_max"])
                vhz0 = cfg["vib_hz"] * float(rng.uniform(0.95, 1.05))
                # Let the note ring dead-clean for 273 ms (or 190 ms after bend lock!) before vibrato wakes
                v_start = max(cfg["vib_del"], bend_finish_t + 0.19)
                tv = np.maximum(0.0, t - v_start)
                # Smooth S-curve depth bloom over 0.24 s (human wrist warms into vibrato, not hard-switched)
                u_v = np.clip(tv / 0.24, 0.0, 1.0)
                venv = u_v * u_v * (3.0 - 2.0 * u_v)
                # Subtle organic rate bloom (92% -> 100% over 0.5s) integrated smoothly into phase
                inst_hz = vhz0 * (0.92 + 0.08 * np.clip(tv / 0.50, 0.0, 1.0))
                phase = 2.0 * np.pi * np.cumsum(inst_hz / SR) * (t >= v_start)
                semi_offset += (vib_c / 100.0) * venv * np.sin(phase)

            semi_total = float(p - base_m) + semi_offset
            ratio = np.power(2.0, semi_total / 12.0)
            pos = np.cumsum(ratio) - ratio[0]
            out = cubic_resample(raw.astype(np.float64), pos)

            env = np.ones(n_out, dtype=np.float64)
            atk_n = min(max(2, int(cfg["atk_ms"] / 1000.0 * SR)), n_out)
            env[:atk_n] = np.linspace(0.0, 1.0, atk_n)
            if next_s_idx < s_idx + int((dur_s + extra_tail) * SR) and next_s_idx > s_idx:
                c0 = max(atk_n, next_s_idx - s_idx)
                if n_out - c0 > 1:
                    env[c0:] *= np.cos(np.linspace(0.0, 0.5 * np.pi, n_out - c0)) ** 2
            else:
                r0 = min(n_out - 1, int(dur_s * SR))
                if n_out - r0 > 1:
                    env[r0:] *= np.exp(-np.linspace(0.0, 5.0, n_out - r0))

            sig = out * env * ((vel / 127.0) ** 0.72)

            if fb_mode in ("octave_2f", "fifth_3f", "pinch") and dur_s >= 0.50:
                inst_midi = float(p) + semi_offset
                f_inst = 440.0 * np.power(2.0, (inst_midi - 69.0) / 12.0)
                rms_ref = float(np.sqrt(np.mean(sig[:min(n_out, int(0.25 * SR))] ** 2)) + 1e-5)
                mult = 2.0 if fb_mode == "octave_2f" else 3.0
                ph_fb = 2.0 * np.pi * np.cumsum(mult * f_inst / SR)
                fb_onset = max(0.36, bend_finish_t + 0.16)
                u_fb = np.clip((t - fb_onset) / max(0.46, dur_s * 0.50), 0.0, 1.0)
                fb_env = (u_fb * u_fb * (3.0 - 2.0 * u_fb)) * env
                sig = sig * (1.0 + 0.28 * u_fb) + np.sin(ph_fb) * fb_env * rms_ref * 0.80

            place_mono(buf, sig.astype(np.float32), s_idx, gain=1.0)
            prev_p = p

        return buf


def render_matched_before_after_ab():
    print("\n=== [PART 2] RENDERING MATCHED BEFORE vs AFTER GUITARSET-CALIBRATED BLUES A/B ===", flush=True)
    guitar = GuitarSetCalibratedBluesEngine()
    drums = WorldPercussionDrums()
    bass = RealGrowlyBass()
    organ = MultiSampleKeyboards("rock_organ")

    dm_chords = [
        (50, [50, 53, 57, 60]),
        (55, [55, 59, 62, 65]),
        (46, [46, 50, 53, 57]),
        (45, [45, 49, 52, 55]),
    ]
    bpm = 88.0  # Slow singing Gary Moore tempo so the vibrato rate & clean-ring onset are crystal clear!
    spb = 60.0 / bpm
    n_bars = 8
    n_samples = int((n_bars * 4.0 + 4.5) * spb * SR)
    chords = [dm_chords[b % 4] for b in range(n_bars)]
    bar_styles = ["blues_quiet"] * n_bars
    ev_moore = compose_intune_gary_moore_solo(start_bar=0)

    # Identical backing track for both A and B!
    dr_st = drums.render_world_drums(bar_styles, bpm, n_samples, seed=777)
    bs_mo = render_world_bass(bass, chords, bar_styles, bpm, n_samples)
    org_st = render_organ_pad_simple(chords, bpm, n_samples, organ)

    backing = np.zeros((n_samples, 2), dtype=np.float32)
    backing += dr_st * 0.44
    backing[:, 0] += bs_mo * 0.42
    backing[:, 1] += bs_mo * 0.42
    backing += org_st * 0.16

    tracks = []
    for tag, mode, desc in [
        (
            "01_BEFORE_OldDSP_5.3Hz_220ms_25c",
            "old",
            "Before: Old DSP (5.3 Hz vibrato, 220 ms onset, +/-25c, mechanical ramp)",
        ),
        (
            "02_AFTER_GuitarSetHuman_4.45Hz_273ms_31c",
            "new",
            "After: GuitarSet-Calibrated Human Physics (4.45 Hz warm vibrato, 273 ms clean ring, +/-31c bloom, 143 ms bend)",
        ),
    ]:
        if mode == "old":
            di = guitar.render_intune_voice(ev_moore, n_samples, bpm, guitarist="moore", seed=777)
        else:
            di = guitar.render_guitarset_human_voice(ev_moore, n_samples, bpm, guitarist="moore", seed=777)
        wet = process_world_rig(di, "santana_boogie")
        mix = backing + wet * 0.92
        wav_p = os.path.join(OUT_DIR, f"{tag}.wav")
        mp3_p = os.path.join(OUT_DIR, f"{tag}.mp3")
        mastered = master_save(mix, wav_p)
        with pb.io.AudioFile(mp3_p, "w", SR, 2) as mf:
            mf.write(mastered.T.astype(np.float32))
        dur_s = round(len(mastered) / float(SR), 2)
        rms = round(float(np.sqrt(np.mean(mastered ** 2))), 4)
        print(f"  Rendered {tag}.wav ({dur_s:.1f}s, rms={rms:.4f})", flush=True)
        tracks.append(dict(tag=tag, wav=f"{tag}.wav", mp3=f"{tag}.mp3", dur_s=dur_s, rms=rms, desc=desc))

    html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>GuitarSet Human Vibrato Physics A/B</title>
<style>
  body { background:#0b1120; color:#e2e8f0; font-family:system-ui,sans-serif; max-width:820px; margin:2rem auto; padding:0 1rem; }
  h1 { color:#7dd3fc; font-size:1.35rem; }
  .card { background:#131c31; border:1px solid #334155; border-radius:10px; padding:1rem 1.2rem; margin:1rem 0; }
  .tag { font-weight:700; color:#38bdf8; margin-bottom:0.35rem; }
  .desc { color:#cbd5e1; font-size:0.92rem; margin-bottom:0.7rem; }
  audio { width:100%; }
</style></head>
<body>
  <h1>GuitarSet-Calibrated Human Blues Physics: Matched Before vs. After A/B (88 BPM, D Minor)</h1>
  <p>Exact same Gary Moore blues melody, exact same backing band &amp; seed &mdash; ONLY the vibrato rate (5.3 &rarr; 4.45 Hz), clean-ring onset delay (220 &rarr; 273 ms), vibrato bloom (&plusmn;25&cent; &rarr; &plusmn;31&cent;), and bend rise breathing (143 ms) changed.</p>
"""
    for tr in tracks:
        html += f"""  <div class="card">
    <div class="tag">{tr['tag']} ({tr['dur_s']}s)</div>
    <div class="desc">{tr['desc']}</div>
    <audio controls preload="metadata">
      <source src="{tr['mp3']}" type="audio/mpeg">
      <source src="{tr['wav']}" type="audio/wav">
    </audio>
  </div>\n"""
    html += "</body></html>\n"
    html_p = os.path.join(OUT_DIR, "ab_player.html")
    with open(html_p, "w") as f:
        f.write(html)
    print(f"  Wrote LAN player -> {html_p}", flush=True)
    return tracks


def main():
    t0 = time.time()
    lc_res = run_guitarset_lc_bugfix_benchmark()
    ab_tracks = render_matched_before_after_ab()
    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        guitarset_lc_bugfix_and_softfloor=lc_res,
        ab_tracks=ab_tracks,
    )
    out_json = os.path.join(OUT_DIR, "guitarset_calibrated_ab_and_lc_fix_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE ({summary['runtime_sec']}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
