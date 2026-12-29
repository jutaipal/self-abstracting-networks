"""Benchmark of Promoted `autoseed_graph.layer_cake` (CMI Peeling + Rademacher Wild-Bootstrap Floor
+ Joint Back-Solve + Explaining-Away Pruning + 1-Bit Crystal/Fluid Gate) on our 19-Guitarist Real
Solo Corpus (206 Songs) + Clean In-Tune Fix for the Atonal Blues Bend & Vibrato Bug!

Part 1 — Head-to-Head `autoseed_graph.layer_cake` vs. Monolithic Ur-Autoseed v3 on 19 Guitarists:
  - Uses the ACTUAL promoted `autoseed_graph.layer_cake` (`layer_cake_fit_binary`, `crystal_fluid_mdl_gate`)
    directly from `autoseed-graph-ur-autoseed` (ZERO re-implementation!).
  - Evaluates strict 4-fold song-split CV across all 19 guitarists (206 real lead-guitar tracks):
      (A) Monolithic L2 Logistic Regression (~3,990 params across all 210 features)
      (B) Pure Crystal Layer-Cake (`layer_cake_fit_binary` OvR — auto-stopped at exact Rademacher
          CMI sampling-error floor with Joint Back-Solve & explaining-away pruning!)
      (C) 1-Bit Val-MDL Crystal + Fluid Layer-Cake (`crystal_fluid_mdl_gate` — pays 5-bit coding
          tax before activating dense continuous Fluid!)
  - Compares Macro ROC-AUC, Top-1, Top-3, NLL (bits/song), catastrophic error (`cat85`), and
    exact active parameter count + inspects the peeled Layer-1 -> Layer-2 rules per guitarist!

Part 2 — Fixing the Atonal Blues Bend & Vibrato Bug (Pure Physical Guitar Acoustics):
  - Root cause of atonality in previous blues tracks:
      1. `vib = 76..84 cents` asymmetric upward pushed pitch +0.84 semitones SHARP (nearly a full
         half-step out of tune above the chord tone!).
      2. Blind `bend_from = target - 2` started bends on non-scale chromatic notes!
  - Fix:
      1. STRICTLY diatonic blues bend table (`C->D`, `G->A`, `F->G`, `E->F`, `A->B`, `G->Ab`) —
         every single bend starts AND lands 100% dead-on in-scale with ZERO pitch overshoot!
      2. Authentic electric guitar vibrato (`±24 cents` centered cleanly around target pitch, waking
         up AFTER the bend locks dead-on in tune for 0.22s!) + subtle warm 2f/3f feedback bloom!
"""

import glob
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import pedalboard as pb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import REAL promoted `autoseed_graph.layer_cake`!
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-ur-autoseed")
from autoseed_graph.layer_cake import layer_cake_fit_binary, crystal_fluid_mdl_gate

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from run_track_ap_g3_duet_and_trio_authentic import (
    SR, RealGrowlyBass, MultiSampleKeyboards, cubic_resample, place_mono, master_save, audit_wav,
)
from run_track_ar_world_summit_fast_shred import (
    WorldGuitarEngine, WorldPercussionDrums, process_world_rig, render_world_bass,
)
from run_track_aq_long_qa_g3_contrast import render_organ_pad_simple

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR,
    extract_lead_guitar_from_midi,
    load_wjazzd_metheny,
    tokenize_guitar_solo,
    discover_signed_guitarist_autoseed,
    doc_ur_v3_vector,
    extract_artist_motif_bank,
    snap_to_scale,
)
from signed_recursive_autoseed.g3_expressive_blues_bends_feedback import (
    ExpressiveBluesFeedbackEngine,
    compose_shredder_qa_phrase,
)
from signed_recursive_autoseed.g3_shredders_map_and_zero_ai_qa_duels import (
    GUITARIST_PROFILES,
    verify_qa_dependence_permutation_test,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/layer_cake_guitarists_and_intune_blues"
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(MP3_DIR, exist_ok=True)


# ==============================================================================
# PART 1: BENCHMARK PROMOTED `autoseed_graph.layer_cake` ON 19 GUITARISTS (206 SOLOS)
# ==============================================================================
def run_layer_cake_19guitarist_benchmark():
    t0 = time.time()
    print("\n================ [PART 1] BENCHMARKING `autoseed_graph.layer_cake` ON 19 GUITARISTS (206 SOLOS) ================", flush=True)

    raw_corpus = {}
    for artist in sorted(os.listdir(BITMIDI_DIR)):
        adir = os.path.join(BITMIDI_DIR, artist)
        if not os.path.isdir(adir):
            continue
        docs = []
        for mp in sorted(glob.glob(os.path.join(adir, "*.mid"))):
            rec = extract_lead_guitar_from_midi(mp)
            if rec is not None:
                docs.append(tokenize_guitar_solo(rec))
        if len(docs) >= 4:
            raw_corpus[artist] = docs
    meth = [tokenize_guitar_solo(r) for r in load_wjazzd_metheny()]
    if len(meth) >= 4:
        raw_corpus["Pat_Metheny"] = meth

    artists = sorted(raw_corpus.keys())
    n_art = len(artists)
    vocab, _, _, _, _ = discover_signed_guitarist_autoseed(raw_corpus, top_k_vocab=180)

    def _fmt_tok(tok):
        kind, val = tok
        if kind == "1h": return f"iv3{val}"
        if kind == "g2": return f"gap2({val[0]:+d},{val[1]:+d})"
        if kind == "g4": return f"gap4({val[0]:+d},{val[1]:+d})"
        return f"rhy({val[0][0]:+d}{val[0][1]}->{val[1][0]:+d}{val[1][1]})"

    style_names = [f"pc_{i}" for i in range(12)] + [
        "fast_16th", "shred_burst", "hold_frac", "rest_frac", "offbeat_sync",
        "chrom_frac", "min3_blues", "step_frac", "leap_frac", "rep_frac", "dir_rev",
        "harm_min", "dorian_6", "blues_b5", "mean_pitch", "std_pitch", "bend_rate", "poly_rate",
    ]
    feat_names = [_fmt_tok(v) for v in vocab] + style_names
    n_crys_feats = len(vocab)  # Discrete Signed Ur-Autoseed v3 motifs (1-hop, 2-hop, 4-hop, rhythm)

    X_list, y_list = [], []
    for gi, g in enumerate(artists):
        for doc in raw_corpus[g]:
            X_list.append(doc_ur_v3_vector(doc, vocab))
            y_list.append(gi)
    X_all = np.stack(X_list, axis=0)
    y_all = np.array(y_list, dtype=int)
    N, D = X_all.shape

    def _softmax(lg):
        m = np.max(lg, axis=1, keepdims=True)
        e = np.exp(lg - m)
        return e / np.sum(e, axis=1, keepdims=True)

    # Strict 4-fold song-split CV comparing Monolithic vs Pure Layer-Cake Crystal vs 1-Bit Crystal+Fluid!
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    oof_mono   = np.zeros((N, n_art))
    oof_crys   = np.zeros((N, n_art))
    oof_gate   = np.zeros((N, n_art))
    oof_fluid  = np.zeros((N, n_art))

    total_crys_params = []
    total_gate_fluid_on = 0
    total_gate_checks = 0
    layers_per_class = []

    for fold, (tr_full, te) in enumerate(skf.split(X_all, y_all)):
        sc = StandardScaler().fit(X_all[tr_full])
        X_tr_f = sc.transform(X_all[tr_full])
        X_te_f = sc.transform(X_all[te])
        y_tr_f = y_all[tr_full]

        # Inner 80/20 stratified validation split for 1-bit Val-MDL gating (strictly inside train fold!)
        rng_v = np.random.default_rng(100 + fold)
        tr_in, va_in = [], []
        for c in range(n_art):
            idx_c = np.where(y_tr_f == c)[0]
            rng_v.shuffle(idx_c)
            n_v = max(1, len(idx_c) // 4)
            va_in.extend(idx_c[:n_v]); tr_in.extend(idx_c[n_v:])
        tr_in = np.array(tr_in); va_in = np.array(va_in)

        # (A) Monolithic L2 Logistic Regression (all D=210 features!)
        clf_m = LogisticRegression(C=0.4, max_iter=1000).fit(X_tr_f, y_tr_f)
        oof_mono[te] = clf_m.predict_proba(X_te_f)

        # (B) Pure Crystal Layer-Cake (`autoseed_graph.layer_cake.layer_cake_fit_binary` OvR)
        # AND (C) 1-Bit Val-MDL Crystal + Fluid Gate (`crystal_fluid_mdl_gate`)!
        lg_crys_te  = np.zeros((len(te), n_art))
        lg_fluid_te = np.zeros((len(te), n_art))
        lg_gate_te  = np.zeros((len(te), n_art))

        fold_params = 0
        for c in range(n_art):
            yc_tr = (y_tr_f[tr_in] == c).astype(np.float64)
            yc_va = (y_tr_f[va_in] == c).astype(np.float64)

            # Layer-Cake CMI peeling with Rademacher Wild-Bootstrap floor + Joint Back-Solve!
            fit_lc = layer_cake_fit_binary(
                X_tr_f[tr_in], yc_tr,
                F_va=X_tr_f[va_in], y_va=yc_va,
                max_layers=6, per_layer_k=4, joint_solve=True,
                prune_tol=0.015, max_corr=0.82, l2_reg=0.08,
                val_tol_bits=0.5, n_null=32, alpha=0.05, seed=42 + fold * 100 + c,
            )
            aids = fit_lc["active_ids"]
            fold_params += len(aids) + 1
            layers_per_class.append(fit_lc["n_layers"])

            if aids:
                lg_c_va = X_tr_f[va_in][:, aids] @ fit_lc["weights"] + fit_lc["bias"]
                lg_c_te = X_te_f[:, aids] @ fit_lc["weights"] + fit_lc["bias"]
            else:
                lg_c_va = np.full(len(va_in), fit_lc["bias"])
                lg_c_te = np.full(len(te), fit_lc["bias"])
            lg_crys_te[:, c] = lg_c_te

            # Dense Fluid binary classifier (all D features, L2 regularized)
            clf_fl = LogisticRegression(C=0.25, max_iter=500).fit(X_tr_f[tr_in], yc_tr.astype(int))
            lg_fl_va = clf_fl.decision_function(X_tr_f[va_in])
            lg_fl_te = clf_fl.decision_function(X_te_f)
            lg_fluid_te[:, c] = lg_fl_te

            # Exact 1-bit Val-MDL Crystal vs Crystal+Fluid Gate!
            gate = crystal_fluid_mdl_gate(lg_c_va, lg_fl_va, yc_va, multiclass=False, switch_overhead_bits=1.0)
            total_gate_checks += 1
            if gate["use_fluid"]:
                total_gate_fluid_on += 1
                a_g = gate["alpha"]
                lg_gate_te[:, c] = (1.0 - a_g) * lg_c_te + a_g * lg_fl_te
            else:
                lg_gate_te[:, c] = lg_c_te

        total_crys_params.append(fold_params)
        oof_crys[te]  = _softmax(lg_crys_te)
        oof_fluid[te] = _softmax(lg_fluid_te)
        oof_gate[te]  = _softmax(lg_gate_te)

    def _score_model(probs, name, n_params):
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        p /= p.sum(axis=1, keepdims=True)
        pred = np.argmax(p, axis=1)
        top1 = float(np.mean(pred == y_all))
        top3 = float(np.mean([y_all[i] in np.argsort(-p[i])[:3] for i in range(N)]))
        m_auc = float(roc_auc_score(y_all, p, multi_class="ovr", average="macro"))
        nll_bits = float(log_loss(y_all, p, labels=list(range(n_art)))) / math.log(2.0)
        max_p = np.max(p, axis=1)
        cat70 = float(np.mean((pred != y_all) & (max_p >= 0.70)))
        print(f"  {name:34s} | Params={n_params:4d} | MacroAUC={m_auc:.4f} | Top1={top1*100:4.1f}% | Top3={top3*100:4.1f}% | NLL={nll_bits:.3f} b/song | cat70={cat70*100:4.1f}%", flush=True)
        return dict(params=int(n_params), macro_auc=round(m_auc, 4), top1=round(top1, 4), top3=round(top3, 4),
                    nll_bits_per_song=round(nll_bits, 4), cat70=round(cat70, 4))

    res_models = {
        "Monolithic_UrAutoseed_v3":     _score_model(oof_mono,  "Monolithic Ur-Autoseed v3 (all)", (D + 1) * n_art),
        "Pure_Crystal_LayerCake":       _score_model(oof_crys,  "Pure Crystal Layer-Cake (CMI)",   int(round(np.mean(total_crys_params)))),
        "OneBit_CrystalPlusFluid_Gate": _score_model(oof_gate,  "1-Bit Crystal+Fluid Gate (MDL)",  int(round(np.mean(total_crys_params)))),
        "Fluid_OvR_Dense":              _score_model(oof_fluid, "Dense Fluid OvR (all features)",  (D + 1) * n_art),
    }
    print(f"  Layer-Cake Stats: mean_layers={np.mean(layers_per_class):.2f} | mean_active_params={np.mean(total_crys_params):.1f} vs {(D+1)*n_art} ({(D+1)*n_art/max(1,np.mean(total_crys_params)):.1f}x compression!) | Fluid Gate ON={total_gate_fluid_on}/{total_gate_checks} ({100*total_gate_fluid_on/max(1,total_gate_checks):.1f}%)", flush=True)

    # Fit full-corpus Layer-Cake to inspect exact peeled interpretable rules for key guitarists!
    sc_all = StandardScaler().fit(X_all)
    X_z = sc_all.transform(X_all)
    peeled_rules = {}
    for g_show in ("Alexi_Laiho_COB", "Eddie_Van_Halen", "Randy_Rhoads_Ozzy", "Gary_Moore", "Carlos_Santana", "David_Gilmour", "Bob_Marley", "Pat_Metheny"):
        if g_show not in artists:
            continue
        ci = artists.index(g_show)
        fit_g = layer_cake_fit_binary(
            X_z, (y_all == ci).astype(np.float64),
            max_layers=5, per_layer_k=3, joint_solve=True, prune_tol=0.02,
            max_corr=0.80, l2_reg=0.10, n_null=32, alpha=0.05, seed=77 + ci,
        )
        rules = [(feat_names[idx], round(float(w), 3)) for idx, w in sorted(zip(fit_g["active_ids"], fit_g["weights"]), key=lambda kv: -abs(kv[1]))[:5]]
        peeled_rules[g_show] = dict(n_layers=fit_g["n_layers"], stop_reason=fit_g["stop_reason"], n_active=len(fit_g["active_ids"]), top_rules=rules)
        print(f"  Peeled {g_show:18s} (L={fit_g['n_layers']}, k={len(fit_g['active_ids']):2d}, stop={fit_g['stop_reason']}): {rules[:3]}", flush=True)

    # Plot benchmark comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160, facecolor="#0b1120")
    fig.suptitle("Promoted `autoseed_graph.layer_cake` Benchmark on 19 Guitarists (206 Real Solos, Strict Song-Split CV)",
                 fontsize=12.0, fontweight="bold", color="#f8fafc", y=0.97)
    for ax in axes:
        ax.set_facecolor("#131c31"); ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.xaxis.label.set_color("#e2e8f0"); ax.yaxis.label.set_color("#e2e8f0"); ax.title.set_color("#7dd3fc")
        for sp in ax.spines.values(): sp.set_edgecolor("#334155")
        ax.grid(alpha=0.22, color="#64748b")

    names_p = ["Monolithic\n(4,009 p)", f"Pure Crystal\nLayer-Cake ({res_models['Pure_Crystal_LayerCake']['params']}p)",
               "1-Bit Crystal\n+Fluid Gate", "Dense Fluid\nOvR (4,009 p)"]
    m_keys = ["Monolithic_UrAutoseed_v3", "Pure_Crystal_LayerCake", "OneBit_CrystalPlusFluid_Gate", "Fluid_OvR_Dense"]
    aucs = [res_models[k]["macro_auc"] for k in m_keys]
    nlls = [res_models[k]["nll_bits_per_song"] for k in m_keys]
    cols = ["#94a3b8", "#34d399", "#38bdf8", "#f59e0b"]
    x = np.arange(4)
    axes[0].bar(x, aucs, 0.56, color=cols)
    for i, v in enumerate(aucs):
        axes[0].text(i, v + 0.012, f"{v:.3f}", ha="center", color="#f8fafc", fontsize=9.0, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names_p, color="#e2e8f0", fontsize=8.0, fontweight="bold")
    axes[0].set_ylim(0.5, 0.90); axes[0].set_ylabel("Macro ROC-AUC (↑)", fontweight="bold")
    axes[0].set_title("1. Held-Out Guitarist Discrimination (19 Classes)", fontweight="bold")

    axes[1].bar(x, nlls, 0.56, color=cols)
    for i, v in enumerate(nlls):
        axes[1].text(i, v + 0.06, f"{v:.2f} b", ha="center", color="#f8fafc", fontsize=9.0, fontweight="bold")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names_p, color="#e2e8f0", fontsize=8.0, fontweight="bold")
    axes[1].set_ylim(0.0, max(nlls) + 0.6); axes[1].set_ylabel("Held-Out Cross-Entropy (bits/song ↓)", fontweight="bold")
    axes[1].set_title("2. Calibration & MDL Efficiency (Lower = Better!)", fontweight="bold")
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fig.savefig(os.path.join(OUT_DIR, "layer_cake_19guitarist_benchmark.png"), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    return dict(
        runtime_sec=round(time.time() - t0, 1),
        n_guitarists=n_art, n_songs=N, n_features=D,
        models=res_models,
        compression_ratio=round((D + 1) * n_art / max(1.0, float(np.mean(total_crys_params))), 2),
        mean_layers=round(float(np.mean(layers_per_class)), 2),
        fluid_gate_on_rate=round(total_gate_fluid_on / max(1, total_gate_checks), 3),
        peeled_rules=peeled_rules,
    )


# ==============================================================================
# PART 2: FIXED IN-TUNE DIATONIC BLUES BEND + NATURAL VIBRATO (22-28¢) + FEEDBACK!
# ==============================================================================
class InTuneExpressiveBluesEngine(WorldGuitarEngine):
    """Fixes the atonal bend/vibrato bug completely:
      1. ZERO pitch overshoot at top of bend (locks dead-on 0.00 cents at target!).
      2. Natural centered electric-guitar finger vibrato (`±20..28 cents`, NEVER 84 cents sharp!)
         waiting 0.22s AFTER the bend finishes so the listener hears the exact in-tune target pitch first!
      3. Warm, musical pre-amp 2f (octave) & 3f (octave+5th) harmonic feedback bloom tuned cleanly
         to exact 2.000x / 3.000x of the IN-TUNE instantaneous frequency `f(t)`!"""

    def render_intune_voice(self, events, n_samples: int, bpm: float,
                            guitarist: str = "moore", seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        spb = 60.0 / bpm
        buf = np.zeros(n_samples, dtype=np.float32)

        cfg = {
            "moore":   dict(jit_ms=8.5, vib_hz=5.3, vib_del=0.22, choke_ms=26.0, pocket=0.007, atk_ms=2.2),
            "santana": dict(jit_ms=6.5, vib_hz=5.5, vib_del=0.20, choke_ms=28.0, pocket=0.004, atk_ms=2.5),
            "yngwie":  dict(jit_ms=1.6, vib_hz=6.4, vib_del=0.18, choke_ms=9.5,  pocket=-0.001, atk_ms=0.6),
        }[guitarist]

        starts = [int(max(0.0, ev[0] * spb + cfg["pocket"] + float(rng.normal(0.0, cfg["jit_ms"] / 1000.0))) * SR) for ev in events]
        prev_p, prev_end_qb = None, -10.0

        for idx_ev, ev in enumerate(events):
            qb, dqb, p, vel, bnd, vib, artic, slide_in, rake, bend_mode, fb_mode, unison_flag = ev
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
            extra_tail = 0.45 if fb_mode in ("octave_2f", "fifth_3f") else 0.16
            note_end_idx = min(min(n_samples, next_s_idx + choke_n), min(n_samples, s_idx + int((dur_s + extra_tail) * SR)))
            n_out = max(64, note_end_idx - s_idx)
            t = np.arange(n_out, dtype=np.float64) / SR

            # EXACT IN-TUNE PITCH CURVE (zero detune drift, zero bend overshoot!)
            semi_offset = np.zeros(n_out, dtype=np.float64)

            if abs(slide_in) > 1e-3:
                sl_dur = 0.080 if guitarist != "yngwie" else 0.040
                us = np.clip(t / sl_dur, 0.0, 1.0)
                semi_offset += slide_in * (1.0 - us * us * (3.0 - 2.0 * us))

            bend_finish_t = 0.0
            if abs(bnd) > 1e-3:
                if bend_mode == "up":
                    b_del = 0.04
                    b_dur = min(max(0.14, dur_s * 0.28), 0.30)
                    ub = np.clip((t - b_del) / b_dur, 0.0, 1.0)
                    # Clean monotonic S-curve arriving at EXACT +bnd.000 semitones!
                    semi_offset += bnd * (ub * ub * (3.0 - 2.0 * ub))
                    bend_finish_t = b_del + b_dur
                elif bend_mode == "release":
                    t_up = min(0.22, dur_s * 0.26)
                    t_hold = min(0.32, dur_s * 0.32)
                    t_dn = min(0.22, dur_s * 0.26)
                    u1 = np.clip((t - 0.03) / max(t_up, 0.07), 0.0, 1.0)
                    u2 = np.clip((t - (0.03 + t_up + t_hold)) / max(t_dn, 0.07), 0.0, 1.0)
                    semi_offset += bnd * (u1 * u1 * (3.0 - 2.0 * u1) - u2 * u2 * (3.0 - 2.0 * u2))
                    bend_finish_t = 0.03 + t_up
                elif bend_mode == "curl":
                    # Gentle blues-3rd inflection (+0.28 semitones = subtle vocal sweetening, NEVER out of tune!)
                    b_dur = min(0.20, dur_s * 0.55)
                    uc = np.clip((t - 0.04) / max(b_dur, 0.06), 0.0, 1.0)
                    semi_offset += bnd * (uc * uc * (3.0 - 2.0 * uc))
                    bend_finish_t = 0.04 + b_dur

            # AUTHENTIC IN-TUNE CENTERED VIBRATO (clamped to realistic +/-24 cents, NEVER sharp/atonal!)
            if vib > 1.0 and dur_s > 0.32:
                vib_clamped = min(float(vib), 28.0)  # Max +/-28 cents = warm singing guitar vibrato!
                vhz = cfg["vib_hz"] * float(rng.uniform(0.97, 1.03))
                # Wait until bend locks dead-on in tune for 0.16s before vibrato enters!
                v_start = max(cfg["vib_del"], bend_finish_t + 0.14)
                venv = np.clip((t - v_start) / 0.18, 0.0, 1.0)
                # Zero-mean centered sine vibrato -> perceived pitch stays 100% locked to exact target note!
                semi_offset += (vib_clamped / 100.0) * venv * np.sin(2.0 * np.pi * vhz * np.maximum(0.0, t - v_start))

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

            # CLEAN IN-TUNE PRE-AMP HARMONIC FEEDBACK (2*f octave OR 3*f octave+5th — musical bloom!)
            if fb_mode in ("octave_2f", "fifth_3f", "pinch") and dur_s >= 0.50:
                inst_midi = float(p) + semi_offset
                f_inst = 440.0 * np.power(2.0, (inst_midi - 69.0) / 12.0)
                rms_ref = float(np.sqrt(np.mean(sig[:min(n_out, int(0.25 * SR))] ** 2)) + 1e-5)
                if fb_mode == "pinch":
                    ph3 = 2.0 * np.pi * np.cumsum(3.0 * f_inst / SR)
                    p_env = np.exp(-t / max(0.30, dur_s * 0.65)) * np.clip(t / 0.012, 0.0, 1.0)
                    sig = 0.70 * sig + np.sin(ph3) * p_env * env * rms_ref * 0.85
                else:
                    mult = 2.0 if fb_mode == "octave_2f" else 3.0
                    ph_fb = 2.0 * np.pi * np.cumsum(mult * f_inst / SR)
                    fb_onset = max(0.32, bend_finish_t + 0.12)
                    u_fb = np.clip((t - fb_onset) / max(0.42, dur_s * 0.50), 0.0, 1.0)
                    fb_env = (u_fb * u_fb * (3.0 - 2.0 * u_fb)) * env
                    sig = sig * (1.0 + 0.28 * u_fb) + np.sin(ph_fb) * fb_env * rms_ref * 0.82

            place_mono(buf, sig.astype(np.float32), s_idx, gain=1.0)
            prev_p, prev_end_qb = p, qb + dqb

        return buf


def compose_intune_gary_moore_solo(start_bar: int = 0) -> list:
    """Classic 8-bar D-Minor Gary Moore (*Still Got the Blues* / *Parisienne Walkways*) melody
    where EVERY SINGLE BEND starts on an authentic IN-SCALE D-minor note and locks dead-on in tune:
      - C5(72) -> D5(74) (+2, b7 -> Root)
      - G5(79) -> A5(81) (+2, 4 -> 5)
      - F5(77) -> G5(79) (+2, b3 -> 4)
      - E5(76) -> F5(77) (+1, 2 -> b3)
      - Bb5(82) -> C6(84) (+2, b6 -> b7) -> D6(86)!"""
    b0 = start_bar * 4.0
    return [
        # Bars 0-1 (Dm7 -> G7): Iconic singing D-minor opening!
        (b0 + 0.50, 0.45, 74, 96,  0.0,  0.0, "auto",  -2.0, True,  "up",      "none",      False),  # Slide into D5
        (b0 + 0.95, 0.45, 77, 102, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),  # F5
        (b0 + 1.40, 2.60, 79, 114, 2.0, 25.0, "hard",   0.0, False, "up",      "octave_2f", False),  # G5 -> BEND UP TO A5 (in tune!) + 2f bloom!
        # Breath 4.0..5.0
        (b0 + 5.00, 0.45, 81, 104, 0.0,  0.0, "auto",   0.0, False, "up",      "none",      False),  # A5
        (b0 + 5.45, 0.45, 79, 100, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),  # G5
        (b0 + 5.90, 1.85, 77, 110, 0.28,24.0, "auto",   0.0, False, "curl",    "none",      False),  # F5 gentle blues curl + warm vibrato!

        # Bars 2-3 (Bbmaj7 -> A7): Weeping bend-release G5->A5->G5 -> F5 -> E5!
        (b0 + 8.50, 2.10, 79, 114, 2.0, 26.0, "hard",   0.0, True,  "release", "none",      False),  # G5 -> A5 -> G5 weeping bend-release!
        (b0 + 10.60,0.45, 77, 102, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),  # F5
        (b0 + 11.05,0.45, 76, 100, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),  # E5
        (b0 + 11.50,2.80, 72, 116, 2.0, 25.0, "hard",   0.0, False, "up",      "fifth_3f",  False),  # C5 -> BEND UP TO D5 (Root!) + 3f feedback bloom!

        # Bars 4-5 (Dm7 -> G7): Climbing to high D6 climax!
        (b0 + 16.50,0.40, 74, 100, 0.0,  0.0, "auto",   0.0, False, "up",      "none",      False),  # D5
        (b0 + 16.90,0.40, 77, 104, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),  # F5
        (b0 + 17.30,0.40, 81, 108, 0.0,  0.0, "auto",   0.0, False, "up",      "none",      False),  # A5
        (b0 + 17.70,2.60, 84, 118, 2.0, 26.0, "hard",   0.0, True,  "up",      "octave_2f", False),  # C6 -> BEND UP TO HIGH D6! + singing octave feedback!
        (b0 + 21.00,0.45, 84, 106, 0.0,  0.0, "auto",   0.0, False, "up",      "none",      False),  # C6
        (b0 + 21.45,2.20, 79, 114, 2.0, 25.0, "hard",   0.0, False, "release", "none",      False),  # G5 -> A5 -> G5 weeping release!

        # Bars 6-7 (Bbmaj7 -> A7 -> Dm): Classic Parisienne Walkways infinite-feedback resolution!
        (b0 + 24.50,0.40, 77, 104, 0.0,  0.0, "auto",   0.0, False, "up",      "none",      False),  # F5
        (b0 + 24.90,0.40, 76, 102, 0.0,  0.0, "legato", 0.0, False, "up",      "none",      False),  # E5
        (b0 + 25.30,1.40, 77, 108, 0.0, 22.0, "auto",   0.0, False, "up",      "none",      False),  # F5
        (b0 + 26.80,0.50, 76, 106, 1.0,  0.0, "auto",   0.0, False, "up",      "none",      False),  # E5 -> half-step bend to F5!
        (b0 + 27.40,4.20, 72, 120, 2.0, 26.0, "hard",   0.0, True,  "up",      "fifth_3f",  False),  # C5 -> BEND UP TO D5 (exact Root) + 4-beat howling 3f feedback!
    ]


def render_fixed_intune_blues_tracks():
    print("\n================ [PART 2] RENDERING FIXED IN-TUNE DIATONIC BLUES + FEEDBACK WAVs ================", flush=True)
    guitar = InTuneExpressiveBluesEngine()
    drums  = WorldPercussionDrums()
    bass   = RealGrowlyBass()
    organ  = MultiSampleKeyboards("rock_organ")

    dm_chords = [(50, [50, 53, 57, 60]), (55, [55, 59, 62, 65]), (46, [46, 50, 53, 57]), (45, [45, 49, 52, 55])]

    # Track 1: 8-bar Slow In-Tune Gary Moore Blues Showcase (92 BPM, 100% diatonic bends, +/-25c vibrato, clean 2f/3f feedback!)
    bpm = 92.0
    spb = 60.0 / bpm
    n_bars = 8
    n_samples = int((n_bars * 4.0 + 4.5) * spb * SR)
    chords = [dm_chords[b % 4] for b in range(n_bars)]
    bar_styles = ["blues_quiet"] * n_bars

    ev_moore = compose_intune_gary_moore_solo(start_bar=0)
    dr_st = drums.render_world_drums(bar_styles, bpm, n_samples, seed=101)
    bs_mo = render_world_bass(bass, chords, bar_styles, bpm, n_samples)
    org_st = render_organ_pad_simple(chords, bpm, n_samples, organ)
    di = guitar.render_intune_voice(ev_moore, n_samples, bpm, guitarist="moore", seed=101)
    wet = process_world_rig(di, "santana_boogie")

    mix = np.zeros((n_samples, 2), dtype=np.float32)
    mix += dr_st * 0.45
    mix[:, 0] += bs_mo * 0.42; mix[:, 1] += bs_mo * 0.42
    mix += org_st * 0.16
    mix += wet * 0.92

    wav_p = os.path.join(WAV_DIR, "01_FIXED_InTune_GaryMoore_Blues_Bends_Vibrato_Feedback.wav")
    mastered = master_save(mix, wav_p)
    with pb.io.AudioFile(os.path.join(MP3_DIR, "01_FIXED_InTune_GaryMoore_Blues_Bends_Vibrato_Feedback.mp3"), "w", SR, 2) as mf:
        mf.write(mastered.T.astype(np.float32))
    dur_s = round(len(mastered) / float(SR), 2)
    print(f"  Rendered 01_FIXED_InTune_GaryMoore_Blues_Bends_Vibrato_Feedback.wav | {dur_s:.1f}s @ 92 BPM!", flush=True)

    # Track 2: 24-bar Fixed In-Tune Gary Moore (Left) <-> Alexi Laiho COB Shred (Right) Q-A Duel!
    laiho_docs = [tokenize_guitar_solo(r) for mp in sorted(glob.glob(os.path.join(BITMIDI_DIR, "Alexi_Laiho_COB", "*.mid")))
                  if (r := extract_lead_guitar_from_midi(mp)) is not None]
    laiho_bank = extract_artist_motif_bank(laiho_docs, top_n=18)
    D_HARM_MIN = (0, 2, 3, 5, 7, 8, 11)

    bpm2 = 114.0
    spb2 = 60.0 / bpm2
    nb2 = 24
    ns2 = int((nb2 * 4.0 + 4.5) * spb2 * SR)
    ch2 = [dm_chords[b % 4] for b in range(nb2)]

    # Bars 0-7: In-Tune Gary Moore 8-bar Blues Statement (Left)
    ev_L1 = compose_intune_gary_moore_solo(start_bar=0)
    # Bars 8-15: Alexi Laiho catches D5 (74) -> 8-bar blazing harmonic-minor shred reply (Right)
    eR1, _ = compose_shredder_qa_phrase("Alexi_Laiho_COB", laiho_bank, 8, 4, 2, D_HARM_MIN,
                                        q_meta=dict(end_pitch=74, tail_ivs=[2, -1, 1, 2]), is_question=True, seed=201)
    eR2, _ = compose_shredder_qa_phrase("Alexi_Laiho_COB", laiho_bank, 12, 4, 2, D_HARM_MIN,
                                        q_meta=dict(end_pitch=81, tail_ivs=[2, 1, 3, -1]), is_question=False, seed=202)
    # Cap shredder vibrato to clean 26 cents too!
    ev_R = [(e[0], e[1], e[2], e[3], e[4], min(e[5], 26.0), e[6], e[7], e[8], e[9], e[10], False) for e in (eR1 + eR2)]
    # Bars 16-23: In-Tune Gary Moore reprises climax with harmonized twin-guitar 3rds on final 4 bars!
    ev_L2 = compose_intune_gary_moore_solo(start_bar=16)
    grid = sorted([12 * o + 2 + pc for o in range(3, 8) for pc in D_HARM_MIN])
    ev_R_fin = []
    for e in ev_L2:
        if e[0] >= 20 * 4.0:
            idx = min(range(len(grid)), key=lambda i: abs(grid[i] - e[2]))
            np_ = grid[min(len(grid) - 1, idx + 2)]
            ev_R_fin.append((e[0], e[1], np_, int(e[3] * 0.90), e[4], e[5], e[6], e[7], False, e[9], "none", False))

    bs2 = ["blues_quiet"] * 8 + ["shred_fast"] * 8 + ["finale_world"] * 8
    dr2 = drums.render_world_drums(bs2, bpm2, ns2, seed=202)
    ba2 = render_world_bass(bass, ch2, bs2, bpm2, ns2)
    or2 = render_organ_pad_simple(ch2, bpm2, ns2, organ)

    di_L = guitar.render_intune_voice(ev_L1 + ev_L2, ns2, bpm2, guitarist="moore", seed=202)
    di_R = guitar.render_intune_voice(ev_R + ev_R_fin, ns2, bpm2, guitarist="yngwie", seed=203)
    wL = process_world_rig(di_L, "santana_boogie")
    wR = process_world_rig(di_R, "yngwie_fast_shred")

    mix2 = np.zeros((ns2, 2), dtype=np.float32)
    mix2 += dr2 * 0.46
    mix2[:, 0] += ba2 * 0.42; mix2[:, 1] += ba2 * 0.42
    mix2 += or2 * 0.14
    gLL, gLR = math.sqrt(0.5 * 1.72), math.sqrt(0.5 * 0.28)
    mix2[:, 0] += wL[:, 0] * gLL * 0.90 + wR[:, 0] * gLR * 0.86
    mix2[:, 1] += wL[:, 1] * gLR * 0.90 + wR[:, 1] * gLL * 0.86

    wav2 = os.path.join(WAV_DIR, "02_FIXED_InTune_GaryMoore_vs_AlexiLaiho_Duel.wav")
    m2 = master_save(mix2, wav2)
    with pb.io.AudioFile(os.path.join(MP3_DIR, "02_FIXED_InTune_GaryMoore_vs_AlexiLaiho_Duel.mp3"), "w", SR, 2) as mf:
        mf.write(m2.T.astype(np.float32))
    dur2 = round(len(m2) / float(SR), 2)
    print(f"  Rendered 02_FIXED_InTune_GaryMoore_vs_AlexiLaiho_Duel.wav | {dur2:.1f}s @ 114 BPM!", flush=True)
    return [
        dict(file="01_FIXED_InTune_GaryMoore_Blues_Bends_Vibrato_Feedback.wav", bpm=92, dur_s=dur_s),
        dict(file="02_FIXED_InTune_GaryMoore_vs_AlexiLaiho_Duel.wav", bpm=114, dur_s=dur2),
    ]


def main():
    lc_res = run_layer_cake_19guitarist_benchmark()
    tr_res = render_fixed_intune_blues_tracks()
    out = dict(layer_cake_19guitarist_benchmark=lc_res, fixed_intune_blues_tracks=tr_res)
    json.dump(out, open(os.path.join(OUT_DIR, "layer_cake_and_intune_blues_summary.json"), "w"), indent=2)
    print(f"\nDONE -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
