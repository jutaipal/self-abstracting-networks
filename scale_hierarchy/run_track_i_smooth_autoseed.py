"""Track I — Continuous Smooth Probabilistic Autoseed Benchmark (`run_track_i_smooth_autoseed`):
Directly answers: 'Are we limited because Autoseed is still discrete? Does generalizing Autoseed
to smooth continuous excess-density mode-finding on S^{d-1} dramatically improve real image
classification, fog resilience, rotation invariance, and adaptive SimBA resistance?'

Strict apples-to-apples test on the EXACT SAME 3-way split as Track E/F (128x128 grayscale
Oxford-IIIT Pets: 480 Train / 160 Val / 240 Locked Test):
  1. Null Calibration Check: Run `discover_smooth_autoseed` on 60 phase-scrambled cat photos
     (must yield ~0 false continuous modes!) vs. 80 unlabelled real training photos (ZERO labels!).
  2. Standalone Unsupervised Autoseed Comparison (NO Gabor/Blob crutches!):
     - Discrete SIM(2) Autoseed (Track D/E `M0`): 0.614 Val / 0.638 Test AUC
     - Continuous Smooth Autoseed (`Smooth-AS` L1 only & L1+L2, unsupervised modes -> L2 linear + MDL pruned!)
  3. Robustness Gauntlet on Locked Test (n=240):
     Clean, Dense Fog (f=0.30..0.88), Unseen Rotation (45..180 deg), Gaussian Noise (sigma=0.05..0.22),
     CNN-PGD-10 Transfer (eps=0.02..0.12), Checkerboard Jamming, AND Direct Adaptive SimBA against
     Smooth-AS itself (testing whether removing the hard 20% quantile cliff improves adaptive resistance!).
  4. Visual Audit: Displays the top 16 discovered Continuous Smooth Autoseed visual modes alongside
     the Discrete vs. Smooth vs. CNN comparison curves!
"""
import json
import math
import os
import sys
import time
import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from scale_autoseed import phase_scramble_image
from run_track_d_sim2_robustness import (
    SmallPetCNN,
    predict_cnn,
    craft_pgd_attacks,
    apply_fog,
    apply_rotation,
    apply_noise,
    apply_checkerboard_jam,
    direct_simba_attack_autoseed,
)
from run_track_e_vision_asa import load_oxford_3way, train_cnn_earlystop, fit_tuned_whitebox, mdl_prune_features
from smooth_autoseed import (
    discover_smooth_autoseed,
    build_smooth_filter_bank,
    extract_smooth_autoseed_features,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_i_results"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n================ TRACK I: CONTINUOUS SMOOTH PROBABILISTIC AUTOSEED ================", flush=True)
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_oxford_3way(n_tr=240, n_val=80, n_te=120, size=128)
    unlab = X_tr[:40] + X_tr[240:280]

    # 1. Negative Control: Phase-Scrambled Cats (must find ~0 false continuous modes!)
    t1 = time.time()
    rng_n = np.random.default_rng(777)
    scr_ctrl = [phase_scramble_image(im, rng_n) for im in unlab]
    res_null = discover_smooth_autoseed(
        scr_ctrl, patch_px=12, stride=6, scales=(1.0, 1.5, 2.25),
        bandwidths=(0.42, 0.24), n_null_reps=19, n_init_seeds=240, ascent_steps=16,
        merge_cos=0.68, max_modes=16, alpha=0.05, max_patches_per_img=120, seed=11,
    )
    print(f"  [Phase-Scrambled Negative Control] continuous_modes={res_null['n_modes']} (null_sup_95={res_null['null_sup_95']}) [{time.time()-t1:.1f}s]", flush=True)

    # 2. Blind Unsupervised Multi-Bandwidth Continuous Smooth Autoseed Discovery on 80 Unlabelled Photos!
    t2 = time.time()
    res_real = discover_smooth_autoseed(
        unlab, patch_px=12, stride=6, scales=(1.0, 1.5, 2.25),
        bandwidths=(0.42, 0.24), n_null_reps=19, n_init_seeds=480, ascent_steps=16,
        merge_cos=0.68, max_modes=14, alpha=0.05, max_patches_per_img=140, seed=42,
    )
    modes = res_real["modes"]
    print(f"  [Unsupervised Smooth Autoseed (n=80 unlabelled)] discovered {len(modes)} continuous modes [{time.time()-t2:.1f}s]", flush=True)
    for i, m in enumerate(modes[:14]):
        print(f"    Mode#{i:02d} (bw={m['bandwidth']:.2f}): excess={m['excess_density']:.5f} enrich={m['enrichment']:.2f}x p={m['p_emp']} eff_n={m['eff_support']}", flush=True)

    # 3. Extract Continuous Smooth SIM(2) Features on GPU (blazing fast!) & Fit Linear + MDL-Pruned Heads!
    t3 = time.time()
    W_bank, n_m, n_p, psz = build_smooth_filter_bank(modes, n_angles=8, device=device)
    Xtr_l1, Xtr_full = extract_smooth_autoseed_features(X_tr, W_bank, n_m, n_p, psz, device=device)
    Xval_l1, Xval_full = extract_smooth_autoseed_features(X_val, W_bank, n_m, n_p, psz, device=device)
    fit_l1 = fit_tuned_whitebox(Xtr_l1, y_tr, Xval_l1, y_val)
    fit_full = fit_tuned_whitebox(Xtr_full, y_tr, Xval_full, y_val)
    sel_mdl, fit_mdl, mdl_info = mdl_prune_features(Xtr_full, y_tr, Xval_full, y_val)
    print(f"  [Smooth Autoseed on Val] L1 ({Xtr_l1.shape[1]}d): AUC={fit_l1['auc']:.4f} NLL={fit_l1['nll']:.4f} | "
          f"L1+L2 ({Xtr_full.shape[1]}d): AUC={fit_full['auc']:.4f} NLL={fit_full['nll']:.4f} | "
          f"MDL-Pruned ({len(sel_mdl)+1}p): AUC={fit_mdl['auc']:.4f} NLL={fit_mdl['nll']:.4f} [{time.time()-t3:.1f}s]", flush=True)

    # Train identical CNN-Std baseline on the exact same split for head-to-head + Gray-Box Helper!
    cnn_std, _, n_p_cnn = train_cnn_earlystop(SmallPetCNN, X_tr, y_tr, X_val, y_val, epochs=40, seed=42)
    pv_cnn = predict_cnn(cnn_std, device, X_val)
    lt_c_val = np.log(np.clip(pv_cnn, 1e-6, 1 - 1e-6) / np.clip(1 - pv_cnn, 1e-6, 1 - 1e-6))
    # Calibrate Gray-Box blend & 90%-tile Disagreement Alarm on Val
    best_w, best_nl = 0.7, 999.0
    for wc in np.linspace(0.2, 0.85, 14):
        ph = 1.0 / (1.0 + np.exp(-np.clip(wc * lt_c_val + (1 - wc) * fit_full["lt_val"], -20, 20)))
        nl = float(log_loss(y_val, np.clip(ph, 1e-6, 1 - 1e-6)))
        if nl < best_nl:
            best_nl, best_w = nl, float(wc)
    ps_val = 1.0 / (1.0 + np.exp(-np.clip(fit_full["lt_val"], -20, 20)))
    tau_dis = float(np.quantile(np.abs(pv_cnn - ps_val), 0.90))
    print(f"  [Val CNN-Std={roc_auc_score(y_val, pv_cnn):.4f} | Gray w={best_w:.2f} val_NLL={best_nl:.4f} | Alarm tau={tau_dis:.3f}]", flush=True)

    # 4. Locked Test Evaluation (n=240) across ALL 6 Stress Gauntlets!
    print("\n================ LOCKED TEST EVALUATION (n=240) ================", flush=True)
    clean_dis = None

    def eval_te(imgs, tag, is_clean=False):
        nonlocal clean_dis
        X1, Xf = extract_smooth_autoseed_features(imgs, W_bank, n_m, n_p, psz, device=device)
        lt1 = fit_l1["clf"].decision_function(fit_l1["sc"].transform(X1))
        ltf = fit_full["clf"].decision_function(fit_full["sc"].transform(Xf))
        ltm = fit_mdl["clf"].decision_function(fit_mdl["sc"].transform(Xf[:, sel_mdl]))
        p1 = 1.0 / (1.0 + np.exp(-np.clip(lt1, -20, 20)))
        pf = 1.0 / (1.0 + np.exp(-np.clip(ltf, -20, 20)))
        pm = 1.0 / (1.0 + np.exp(-np.clip(ltm, -20, 20)))

        pc = predict_cnn(cnn_std, device, imgs)
        ltc = np.log(np.clip(pc, 1e-6, 1 - 1e-6) / np.clip(1 - pc, 1e-6, 1 - 1e-6))
        pg = 1.0 / (1.0 + np.exp(-np.clip(best_w * ltc + (1 - best_w) * ltf, -20, 20)))
        dis = np.abs(pc - pf)
        if is_clean:
            clean_dis = dis.copy()
        p_gate = np.where(dis > tau_dis, pf, pg)
        al_auc = float(roc_auc_score(
            np.concatenate([np.zeros(len(clean_dis)), np.ones(len(dis))]),
            np.concatenate([clean_dis, dis]),
        )) if (not is_clean and clean_dis is not None) else 0.5

        rec = dict(
            cnn_std=round(float(roc_auc_score(y_te, pc)), 3),
            smooth_l1=round(float(roc_auc_score(y_te, p1)), 3),
            smooth_l12=round(float(roc_auc_score(y_te, pf)), 3),
            smooth_l12_acc=round(float(accuracy_score(y_te, pf >= 0.5)), 3),
            smooth_mdl=round(float(roc_auc_score(y_te, pm)), 3),
            gray_hybrid=round(float(roc_auc_score(y_te, pg)), 3),
            gate_acc=round(float(accuracy_score(y_te, p_gate >= 0.5)), 3),
            alarm_auc=round(al_auc, 3),
        )
        print(f"  [{tag:20s}] CNN={rec['cnn_std']:.3f} | Smooth-L1={rec['smooth_l1']:.3f} | "
              f"Smooth-L1+L2={rec['smooth_l12']:.3f} ({rec['smooth_l12_acc']:.3f}) | MDL={rec['smooth_mdl']:.3f} | "
              f"Gray={rec['gray_hybrid']:.3f} | Alarm={rec['alarm_auc']:.3f}", flush=True)
        return rec

    locked = {}
    locked["clean"] = eval_te(X_te, "Clean Upright", is_clean=True)
    locked["fog"] = {str(s): eval_te(apply_fog(X_te, s, seed=101 + int(s * 100)), f"Fog sev={s:.2f}") for s in [0.30, 0.55, 0.75, 0.88]}
    locked["rotation"] = {str(d): eval_te(apply_rotation(X_te, d), f"Rotation {d:3d} deg") for d in [45, 90, 135, 180]}
    locked["noise"] = {str(s): eval_te(apply_noise(X_te, s, seed=202 + int(s * 100)), f"Gauss Noise s={s:.2f}") for s in [0.05, 0.10, 0.15, 0.22]}
    locked["checker_jam"] = {str(e): eval_te(apply_checkerboard_jam(X_te, e), f"Checker Jam e={e:.2f}") for e in [0.02, 0.04, 0.08, 0.12]}
    locked["pgd_cnn"] = {str(e): eval_te(craft_pgd_attacks(cnn_std, device, X_te, y_te, eps=e, steps=10), f"CNN PGD-10 e={e:.2f}") for e in [0.02, 0.04, 0.08, 0.12]}

    # 5. Honest Direct Adaptive SimBA Attack against Smooth Autoseed itself (50 images, 60 queries/img on GPU — blazing fast!)
    sub_idx = list(range(25)) + list(range(120, 145))
    sub_imgs = [X_te[i] for i in sub_idx]
    sub_labs = y_te[sub_idx]

    def predict_smooth_one(im):
        _, xf = extract_smooth_autoseed_features([im], W_bank, n_m, n_p, psz, device=device)
        return float(fit_full["clf"].predict_proba(fit_full["sc"].transform(xf))[0, 1])

    locked["direct_simba_smooth"] = {}
    for eps in [0.04, 0.08, 0.12]:
        ts = time.time()
        ca, aa, aacc = direct_simba_attack_autoseed(sub_imgs, sub_labs, predict_smooth_one, eps=eps, n_queries=60, seed=800 + int(eps * 100))
        locked["direct_simba_smooth"][str(eps)] = dict(clean_sub_auc=round(ca, 3), adv_auc=round(aa, 3), adv_acc=round(aacc, 3))
        print(f"  [Direct SimBA vs Smooth-AS eps={eps:.2f}] clean={ca:.3f} -> adv_AUC={aa:.3f} (Acc={aacc:.3f}) [{time.time()-ts:.1f}s]", flush=True)

    summary = dict(
        null_control_modes=res_null["n_modes"],
        n_discovered_modes=len(modes),
        feat_dims=dict(l1=int(Xtr_l1.shape[1]), full=int(Xtr_full.shape[1]), mdl_params=int(len(sel_mdl) + 1)),
        val_metrics=dict(
            cnn_std=round(float(roc_auc_score(y_val, pv_cnn)), 4),
            smooth_l1=round(fit_l1["auc"], 4),
            smooth_l12=round(fit_full["auc"], 4),
            smooth_mdl=round(fit_mdl["auc"], 4),
        ),
        locked_test=locked,
    )
    out_json = os.path.join(OUT_DIR, "track_i_smooth_autoseed.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}", flush=True)

    make_track_i_figure(summary, modes)


def make_track_i_figure(summary, modes):
    lt = summary["locked_test"]
    fig = plt.figure(figsize=(14.6, 9.6), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track I: Continuous Smooth Probabilistic Autoseed on S^(d-1) — Escaping Discrete 5-Symbol Quantization",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.976,
    )
    fig.text(
        0.5, 0.948,
        f"Excess-Density Mean-Shift vs. 2D FFT Phase-Scrambled Null (Null Control: {summary['null_control_modes']} false modes; Discovered: {summary['n_discovered_modes']} Continuous Modes, Zero Labels)",
        ha="center", va="center", fontsize=8.4, color="#475569",
    )

    # Row 1: Top 12 Discovered Continuous Smooth Autoseed Visual Modes (actual continuous 12x12 templates!)
    gs1 = fig.add_gridspec(1, 12, left=0.03, right=0.98, top=0.89, bottom=0.73, wspace=0.14)
    for i in range(12):
        ax = fig.add_subplot(gs1[0, i])
        if i < len(modes):
            m = modes[i]
            ax.imshow(m["template"], cmap="RdBu_r")
            ax.set_title(f"M#{i+1}\n{m['enrichment']:.1f}×", fontsize=7.0, fontweight="bold", color="#1e3a8a", pad=2)
        else:
            ax.axis("off")
        ax.set_xticks([]); ax.set_yticks([])

    # Row 2: 3 Stress-Test Curves comparing Discrete SIM(2) Autoseed (Track D), Smooth Autoseed (Track I), Gray-Box Helper & CNN-Std!
    gs2 = fig.add_gridspec(1, 3, left=0.055, right=0.975, top=0.63, bottom=0.10, wspace=0.26)

    # Discrete SIM(2) Autoseed reference points from Track D (same Oxford-IIIT task!)
    disc_fog = [0.638, 0.639, 0.646, 0.527, 0.474]
    disc_rot = [0.638, 0.621, 0.611, 0.629, 0.623]
    disc_simba = [0.634, 0.088, 0.003, 0.005]

    # Panel B: Dense Fog
    ax1 = fig.add_subplot(gs2[0, 0])
    xs = [0.0, 0.30, 0.55, 0.75, 0.88]
    ax1.plot(xs, [lt["clean"]["cnn_std"]] + [lt["fog"][str(v)]["cnn_std"] for v in xs[1:]], "o-", color="#dc2626", lw=2.2, label="CNN-Std (241k p)")
    ax1.plot(xs, [lt["clean"]["smooth_l12"]] + [lt["fog"][str(v)]["smooth_l12"] for v in xs[1:]], "s-", color="#1d4ed8", lw=2.4, label="Smooth Autoseed L1+L2")
    ax1.plot(xs, [lt["clean"]["smooth_mdl"]] + [lt["fog"][str(v)]["smooth_mdl"] for v in xs[1:]], "^--", color="#60a5fa", lw=2.0, label=f"Smooth AS MDL ({summary['feat_dims']['mdl_params']}p)")
    ax1.plot(xs, [lt["clean"]["gray_hybrid"]] + [lt["fog"][str(v)]["gray_hybrid"] for v in xs[1:]], "D-", color="#059669", lw=2.2, label="Gray-Box Helper")
    ax1.plot(xs, disc_fog, "x:", color="#64748b", lw=1.9, label="Discrete SIM(2) AS (Track D)")
    ax1.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax1.set_title("B. Dense Fog + Cloud Veil + Grain", fontsize=9.2, fontweight="bold", pad=6)
    ax1.set_xlabel("Fog Opacity Severity (f)", fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Locked-Test ROC-AUC (n=240)", fontsize=8.4, fontweight="bold")
    ax1.set_ylim(0.35, 1.02)
    ax1.grid(True, ls="--", alpha=0.3)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel C: Unseen Test Rotation OOD
    ax2 = fig.add_subplot(gs2[0, 1])
    xr = [0, 45, 90, 135, 180]
    ax2.plot(xr, [lt["clean"]["cnn_std"]] + [lt["rotation"][str(v)]["cnn_std"] for v in xr[1:]], "o-", color="#dc2626", lw=2.2)
    ax2.plot(xr, [lt["clean"]["smooth_l12"]] + [lt["rotation"][str(v)]["smooth_l12"] for v in xr[1:]], "s-", color="#1d4ed8", lw=2.4)
    ax2.plot(xr, [lt["clean"]["smooth_mdl"]] + [lt["rotation"][str(v)]["smooth_mdl"] for v in xr[1:]], "^--", color="#60a5fa", lw=2.0)
    ax2.plot(xr, [lt["clean"]["gray_hybrid"]] + [lt["rotation"][str(v)]["gray_hybrid"] for v in xr[1:]], "D-", color="#059669", lw=2.2)
    ax2.plot(xr, disc_rot, "x:", color="#64748b", lw=1.9)
    ax2.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax2.set_title("C. Unseen Test Rotation OOD (0°–180°)", fontsize=9.2, fontweight="bold", pad=6)
    ax2.set_xlabel("Test Rotation Angle (deg)", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_ylim(0.35, 1.02)
    ax2.grid(True, ls="--", alpha=0.3)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Panel D: Adversarial Attacks (CNN-PGD Transfer + Direct Adaptive SimBA: Smooth vs Discrete!)
    ax3 = fig.add_subplot(gs2[0, 2])
    xe = [0.0, 0.02, 0.04, 0.08, 0.12]
    ax3.plot(xe, [lt["clean"]["cnn_std"]] + [lt["pgd_cnn"][str(v)]["cnn_std"] for v in xe[1:]], "o-", color="#dc2626", lw=2.2, label="CNN under PGD-10")
    ax3.plot(xe, [lt["clean"]["smooth_l12"]] + [lt["pgd_cnn"][str(v)]["smooth_l12"] for v in xe[1:]], "s-", color="#1d4ed8", lw=2.4, label="Smooth-AS under CNN-PGD")
    xsb = [0.0, 0.04, 0.08, 0.12]
    ax3.plot(xsb, [lt["direct_simba_smooth"]["0.04"]["clean_sub_auc"]] + [lt["direct_simba_smooth"][str(v)]["adv_auc"] for v in xsb[1:]],
             "*-.", color="#7c3aed", lw=2.3, markersize=8, label="Smooth-AS under Direct SimBA")
    ax3.plot(xsb, disc_simba, "x:", color="#9333ea", lw=1.8, label="Discrete-AS under Direct SimBA")
    ax3.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax3.set_title("D. Adversarial Transfer & Direct Adaptive SimBA", fontsize=9.2, fontweight="bold", pad=6)
    ax3.set_xlabel("L∞ Perturbation Budget ε", fontsize=8.3, fontweight="bold")
    ax3.set_ylim(0.0, 1.02)
    ax3.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax3.grid(True, ls="--", alpha=0.3)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 0.692), ncol=5, fontsize=8.0, frameon=True, framealpha=0.95)
    fig.text(0.03, 0.910, "A. Top 12 Unsupervised Continuous Smooth Autoseed Modes (12×12 Locally Normalized Templates, Enriched Over 2D FFT Phase-Scrambled Null)",
             fontsize=9.0, fontweight="bold", color="#1e3a8a")

    pdf_p = os.path.join(OUT_DIR, "track_i_smooth_autoseed.pdf")
    png_p = os.path.join(OUT_DIR, "track_i_smooth_autoseed.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
