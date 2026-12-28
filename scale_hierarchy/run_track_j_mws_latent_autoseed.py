"""Track J — Continuous Smooth Autoseed in Mallat Wavelet Scattering (MWS) & Unsupervised AE Latent Space:
Directly tests whether lifting Smooth Autoseed out of fragile 144-D raw pixel space into:
  1. Pure mathematical Rotation-Invariant 2nd-Order Mallat Wavelet Scattering (`RI-MWS`, 28-D, ZERO learned weights!)
  2. Unsupervised Denoising Autoencoder Latent Space (`AE-Latent`, 32-D, trained strictly unlabelled!)
breaks Track I's 2-mode raw-pixel curse of dimensionality and lifts real image classification
AND robustness across Clean, Dense Fog, Unseen Rotation OOD, Gaussian Noise, Checkerboard Jamming,
CNN-PGD Transfer, and Direct Adaptive SimBA!
"""
import json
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
from mws_smooth_autoseed import (
    RotationInvariantMWS2D,
    train_unsupervised_ae,
    discover_embedding_smooth_autoseed,
    extract_embedding_mode_features,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_j_results"
os.makedirs(OUT_DIR, exist_ok=True)


def run_space_pipeline(name, encoder_fn, X_tr, y_tr, X_val, y_val, X_te, y_te, unlab, scr_ctrl, device):
    print(f"\n--- SPACE: {name} ---", flush=True)
    t0 = time.time()
    # 1. Negative Control: Phase-Scrambled images passed through IDENTICAL encoder!
    res_null = discover_embedding_smooth_autoseed(
        scr_ctrl, encoder_fn, bandwidths=(0.35, 0.22), n_null_reps=19,
        n_init_seeds=300, ascent_steps=16, merge_cos=0.80, max_modes=18, alpha=0.05, device=device, seed=11,
    )
    print(f"  [{name} Null Control] false_modes={res_null['n_modes']} (null_sup_95={res_null['null_sup_95']})", flush=True)

    # 2. Blind Unsupervised Smooth Autoseed Discovery on 80 Unlabelled Real Photos!
    res_real = discover_embedding_smooth_autoseed(
        unlab, encoder_fn, bandwidths=(0.35, 0.22), n_null_reps=19,
        n_init_seeds=500, ascent_steps=18, merge_cos=0.80, max_modes=16, alpha=0.05, device=device, seed=42,
    )
    print(f"  [{name} Discovery] discovered {res_real['n_modes']} continuous modes [{time.time()-t0:.1f}s]", flush=True)
    for i, m in enumerate(res_real["modes"][:10]):
        print(f"    M#{i:02d} (bw={m['bandwidth']:.2f}): excess={m['excess_density']:.5f} enrich={m['enrichment']:.2f}x "
              f"p={m['p_emp']} top_match={m['top_match']}", flush=True)

    # 3. Extract Smooth Mode L1, L1+L2, and Raw-Encoder Pooled features on Train & Val!
    Xtr1, Xtr12, Xtr_raw = extract_embedding_mode_features(X_tr, encoder_fn, res_real, device=device)
    Xva1, Xva12, Xva_raw = extract_embedding_mode_features(X_val, encoder_fn, res_real, device=device)
    fit_l1 = fit_tuned_whitebox(Xtr1, y_tr, Xva1, y_val)
    fit_l12 = fit_tuned_whitebox(Xtr12, y_tr, Xva12, y_val)
    sel_mdl, fit_mdl, _ = mdl_prune_features(Xtr12, y_tr, Xva12, y_val)
    fit_raw = fit_tuned_whitebox(Xtr_raw, y_tr, Xva_raw, y_val)
    print(f"  [{name} Val] Modes-L1 ({Xtr1.shape[1]}d)={fit_l1['auc']:.4f} | Modes-L1+L2 ({Xtr12.shape[1]}d)={fit_l12['auc']:.4f} | "
          f"MDL ({len(sel_mdl)+1}p)={fit_mdl['auc']:.4f} | Raw-Pool ({Xtr_raw.shape[1]}d)={fit_raw['auc']:.4f}", flush=True)

    return dict(
        name=name, encoder_fn=encoder_fn,
        null_modes=res_null["n_modes"], disc=res_real,
        fit_l1=fit_l1, fit_l12=fit_l12, sel_mdl=sel_mdl, fit_mdl=fit_mdl, fit_raw=fit_raw,
        dims=dict(l1=int(Xtr1.shape[1]), l12=int(Xtr12.shape[1]), mdl=int(len(sel_mdl) + 1), raw=int(Xtr_raw.shape[1])),
    )


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n================ TRACK J: SMOOTH AUTOSEED IN MWS & UNSUPERVISED LATENT SPACE ================", flush=True)
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_oxford_3way(n_tr=240, n_val=80, n_te=120, size=128)
    unlab = X_tr[:40] + X_tr[240:280]
    rng_n = np.random.default_rng(777)
    scr_ctrl = [phase_scramble_image(im, rng_n) for im in unlab]

    # 1. Pure Mathematical Rotation-Invariant 2nd-Order Mallat Wavelet Scattering (0 learned weights!)
    mws = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    sp_mws = run_space_pipeline("RI-MWS (0 NN weights)", mws, X_tr, y_tr, X_val, y_val, X_te, y_te, unlab, scr_ctrl, device)

    # 2. Unsupervised Denoising Autoencoder Latent Space (trained strictly on 480 unlabelled training images!)
    t_ae = time.time()
    ae = train_unsupervised_ae(X_tr, latent_ch=32, epochs=45, bs=32, device=device, seed=42)
    print(f"\n  [Unsupervised Denoising AE trained on 480 unlabelled images] [{time.time()-t_ae:.1f}s]", flush=True)
    sp_ae = run_space_pipeline("AE-Latent (Unsup 32ch)", ae.encode, X_tr, y_tr, X_val, y_val, X_te, y_te, unlab, scr_ctrl, device)

    # 3. Supervised CNN-Std Baseline & Gray-Box Helper Calibration on Val!
    cnn_std, _, n_p_cnn = train_cnn_earlystop(SmallPetCNN, X_tr, y_tr, X_val, y_val, epochs=40, seed=42)
    pv_cnn = predict_cnn(cnn_std, device, X_val)
    lt_c_val = np.log(np.clip(pv_cnn, 1e-6, 1 - 1e-6) / np.clip(1 - pv_cnn, 1e-6, 1 - 1e-6))

    # Calibrate Gray-Box blend (CNN + MWS-Autoseed!) & 90%-tile Disagreement Alarm on Val
    best_w, best_nl = 0.7, 999.0
    for wc in np.linspace(0.2, 0.85, 14):
        ph = 1.0 / (1.0 + np.exp(-np.clip(wc * lt_c_val + (1 - wc) * sp_mws["fit_l12"]["lt_val"], -20, 20)))
        nl = float(log_loss(y_val, np.clip(ph, 1e-6, 1 - 1e-6)))
        if nl < best_nl:
            best_nl, best_w = nl, float(wc)
    pm_val = 1.0 / (1.0 + np.exp(-np.clip(sp_mws["fit_l12"]["lt_val"], -20, 20)))
    tau_dis = float(np.quantile(np.abs(pv_cnn - pm_val), 0.90))
    print(f"\n  [Helper Calib on Val] CNN-Std={roc_auc_score(y_val, pv_cnn):.4f} | Gray(CNN+MWS-AS) w={best_w:.2f} val_NLL={best_nl:.4f}", flush=True)

    # 4. Locked Test Gauntlet (n=240)!
    print("\n================ LOCKED TEST EVALUATION (n=240) ================", flush=True)
    clean_dis = None

    def eval_all(imgs, tag, is_clean=False):
        nonlocal clean_dis
        # MWS-AS
        _, Xm12, Xm_raw = extract_embedding_mode_features(imgs, mws, sp_mws["disc"], device=device)
        lt_m12 = sp_mws["fit_l12"]["clf"].decision_function(sp_mws["fit_l12"]["sc"].transform(Xm12))
        lt_mmdl = sp_mws["fit_mdl"]["clf"].decision_function(sp_mws["fit_mdl"]["sc"].transform(Xm12[:, sp_mws["sel_mdl"]]))
        lt_mraw = sp_mws["fit_raw"]["clf"].decision_function(sp_mws["fit_raw"]["sc"].transform(Xm_raw))
        pm12 = 1.0 / (1.0 + np.exp(-np.clip(lt_m12, -20, 20)))
        pmmdl = 1.0 / (1.0 + np.exp(-np.clip(lt_mmdl, -20, 20)))
        pmraw = 1.0 / (1.0 + np.exp(-np.clip(lt_mraw, -20, 20)))

        # AE-Latent-AS
        _, Xa12, Xa_raw = extract_embedding_mode_features(imgs, ae.encode, sp_ae["disc"], device=device)
        lt_a12 = sp_ae["fit_l12"]["clf"].decision_function(sp_ae["fit_l12"]["sc"].transform(Xa12))
        pa12 = 1.0 / (1.0 + np.exp(-np.clip(lt_a12, -20, 20)))

        # CNN & Gray-Box Helper (CNN + MWS-AS)
        pc = predict_cnn(cnn_std, device, imgs)
        lt_c = np.log(np.clip(pc, 1e-6, 1 - 1e-6) / np.clip(1 - pc, 1e-6, 1 - 1e-6))
        p_gray = 1.0 / (1.0 + np.exp(-np.clip(best_w * lt_c + (1 - best_w) * lt_m12, -20, 20)))

        dis = np.abs(pc - pm12)
        if is_clean:
            clean_dis = dis.copy()
        p_gate = np.where(dis > tau_dis, pm12, p_gray)
        al_auc = float(roc_auc_score(
            np.concatenate([np.zeros(len(clean_dis)), np.ones(len(dis))]),
            np.concatenate([clean_dis, dis]),
        )) if (not is_clean and clean_dis is not None) else 0.5

        rec = dict(
            cnn_std=round(float(roc_auc_score(y_te, pc)), 3),
            mws_as=round(float(roc_auc_score(y_te, pm12)), 3),
            mws_as_acc=round(float(accuracy_score(y_te, pm12 >= 0.5)), 3),
            mws_mdl=round(float(roc_auc_score(y_te, pmmdl)), 3),
            mws_raw=round(float(roc_auc_score(y_te, pmraw)), 3),
            ae_as=round(float(roc_auc_score(y_te, pa12)), 3),
            gray_mws=round(float(roc_auc_score(y_te, p_gray)), 3),
            gate_acc=round(float(accuracy_score(y_te, p_gate >= 0.5)), 3),
            alarm_auc=round(al_auc, 3),
        )
        print(f"  [{tag:20s}] CNN={rec['cnn_std']:.3f} | MWS-AS={rec['mws_as']:.3f} ({rec['mws_as_acc']:.3f}) | "
              f"MWS-MDL={rec['mws_mdl']:.3f} | MWS-Raw={rec['mws_raw']:.3f} | AE-AS={rec['ae_as']:.3f} | "
              f"Gray={rec['gray_mws']:.3f} | Alarm={rec['alarm_auc']:.3f}", flush=True)
        return rec

    locked = {}
    locked["clean"] = eval_all(X_te, "Clean Upright", is_clean=True)
    locked["fog"] = {str(s): eval_all(apply_fog(X_te, s, seed=101 + int(s * 100)), f"Fog sev={s:.2f}") for s in [0.30, 0.55, 0.75, 0.88]}
    locked["rotation"] = {str(d): eval_all(apply_rotation(X_te, d), f"Rotation {d:3d} deg") for d in [45, 90, 135, 180]}
    locked["noise"] = {str(s): eval_all(apply_noise(X_te, s, seed=202 + int(s * 100)), f"Gauss Noise s={s:.2f}") for s in [0.05, 0.10, 0.15, 0.22]}
    locked["checker_jam"] = {str(e): eval_all(apply_checkerboard_jam(X_te, e), f"Checker Jam e={e:.2f}") for e in [0.02, 0.04, 0.08, 0.12]}
    locked["pgd_cnn"] = {str(e): eval_all(craft_pgd_attacks(cnn_std, device, X_te, y_te, eps=e, steps=10), f"CNN PGD-10 e={e:.2f}") for e in [0.02, 0.04, 0.08, 0.12]}

    # 5. Honest Direct Adaptive SimBA Attack against MWS-Autoseed itself (50 images, 60 queries/img)!
    sub_idx = list(range(25)) + list(range(120, 145))
    sub_imgs = [X_te[i] for i in sub_idx]
    sub_labs = y_te[sub_idx]

    def predict_mws_one(im):
        _, xm12, _ = extract_embedding_mode_features([im], mws, sp_mws["disc"], device=device)
        return float(sp_mws["fit_l12"]["clf"].predict_proba(sp_mws["fit_l12"]["sc"].transform(xm12))[0, 1])

    locked["direct_simba_mws"] = {}
    for eps in [0.04, 0.08]:
        ts = time.time()
        ca, aa, aacc = direct_simba_attack_autoseed(sub_imgs, sub_labs, predict_mws_one, eps=eps, n_queries=60, seed=900 + int(eps * 100))
        locked["direct_simba_mws"][str(eps)] = dict(clean_sub_auc=round(ca, 3), adv_auc=round(aa, 3), adv_acc=round(aacc, 3))
        print(f"  [Direct SimBA vs MWS-AS eps={eps:.2f}] clean={ca:.3f} -> adv_AUC={aa:.3f} (Acc={aacc:.3f}) [{time.time()-ts:.1f}s]", flush=True)

    # Collect visual top-matching 24x24 real image patches for the top 8 discovered MWS-Autoseed modes!
    mode_crops = []
    for m in sp_mws["disc"]["modes"][:8]:
        im_i, cy_c, cx_c, sim_v = m["top_match"]
        im = unlab[im_i]
        cy, cx = cy_c * 8 + 4, cx_c * 8 + 4
        y0, x0 = max(0, cy - 16), max(0, cx - 16)
        crop = im[y0:min(128, y0 + 32), x0:min(128, x0 + 32)]
        mode_crops.append((crop, m["enrichment"], m["bandwidth"], sim_v))

    summary = dict(
        mws=dict(null_modes=sp_mws["null_modes"], n_modes=sp_mws["disc"]["n_modes"], dims=sp_mws["dims"],
                 val_auc_l12=round(sp_mws["fit_l12"]["auc"], 4), val_auc_mdl=round(sp_mws["fit_mdl"]["auc"], 4),
                 val_auc_raw=round(sp_mws["fit_raw"]["auc"], 4)),
        ae=dict(null_modes=sp_ae["null_modes"], n_modes=sp_ae["disc"]["n_modes"], dims=sp_ae["dims"],
                val_auc_l12=round(sp_ae["fit_l12"]["auc"], 4), val_auc_raw=round(sp_ae["fit_raw"]["auc"], 4)),
        cnn_val_auc=round(float(roc_auc_score(y_val, pv_cnn)), 4),
        locked_test=locked,
    )
    out_json = os.path.join(OUT_DIR, "track_j_mws_latent_autoseed.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}", flush=True)

    make_track_j_figure(summary, mode_crops)


def make_track_j_figure(summary, mode_crops):
    lt = summary["locked_test"]
    fig = plt.figure(figsize=(14.6, 9.8), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track J: Smooth Autoseed in Mallat Wavelet Scattering (RI-MWS, 0 NN Weights) & Unsupervised AE Latent Space",
        fontsize=12.2, fontweight="bold", color="#0f172a", y=0.976,
    )
    fig.text(
        0.5, 0.948,
        f"RI-MWS Smooth-AS: {summary['mws']['n_modes']} modes (Null: {summary['mws']['null_modes']} false)  |  "
        f"AE-Latent Smooth-AS: {summary['ae']['n_modes']} modes (Null: {summary['ae']['null_modes']} false)  |  240 Locked Test Photos",
        ha="center", va="center", fontsize=8.4, color="#475569",
    )

    # Row 1: Top 8 Discovered RI-MWS Smooth Autoseed Modes (real top-matching 32x32 image patches!)
    gs1 = fig.add_gridspec(1, 8, left=0.04, right=0.97, top=0.89, bottom=0.73, wspace=0.14)
    for i in range(8):
        ax = fig.add_subplot(gs1[0, i])
        if i < len(mode_crops):
            crop, enr, bw, sv = mode_crops[i]
            ax.imshow(crop, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"MWS Mode #{i+1}\n{enr:.1f}× (cos={sv:.2f})", fontsize=7.5, fontweight="bold", color="#1e3a8a", pad=3)
        else:
            ax.axis("off")
        ax.set_xticks([]); ax.set_yticks([])

    # Row 2: 4 Curves — Dense Fog, Rotation OOD, Heavy Noise, CNN-PGD + Direct SimBA!
    gs2 = fig.add_gridspec(1, 4, left=0.055, right=0.975, top=0.61, bottom=0.10, wspace=0.26)
    styles = [
        ("cnn_std",  "CNN-Std (241k p)",       "#dc2626", "o", "-"),
        ("mws_as",   "RI-MWS Smooth-AS (0 NN)","#1d4ed8", "s", "-"),
        ("mws_mdl",  f"RI-MWS MDL ({summary['mws']['dims']['mdl']}p)", "#60a5fa", "^", "--"),
        ("ae_as",    "AE-Latent Smooth-AS",    "#d97706", "v", "-."),
        ("gray_mws", "Helper: CNN+MWS-AS",     "#059669", "D", "-"),
    ]

    # Panel B: Dense Fog
    ax = fig.add_subplot(gs2[0, 0])
    xs = [0.0, 0.30, 0.55, 0.75, 0.88]
    for k, l, c, mk, ls in styles:
        ax.plot(xs, [lt["clean"][k]] + [lt["fog"][str(v)][k] for v in xs[1:]], marker=mk, color=c, ls=ls, lw=2.1, markersize=5, label=l)
    ax.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("B. Dense Fog + Grain", fontsize=9.0, fontweight="bold", pad=5)
    ax.set_xlabel("Fog Severity (f)", fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Locked-Test ROC-AUC", fontsize=8.2, fontweight="bold")
    ax.set_ylim(0.35, 1.02); ax.grid(True, ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel C: Rotation OOD
    ax2 = fig.add_subplot(gs2[0, 1])
    xr = [0, 45, 90, 135, 180]
    for k, l, c, mk, ls in styles:
        ax2.plot(xr, [lt["clean"][k]] + [lt["rotation"][str(v)][k] for v in xr[1:]], marker=mk, color=c, ls=ls, lw=2.1, markersize=5)
    ax2.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax2.set_title("C. Unseen Rotation OOD", fontsize=9.0, fontweight="bold", pad=5)
    ax2.set_xlabel("Rotation Angle (deg)", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xr); ax2.set_ylim(0.35, 1.02); ax2.grid(True, ls="--", alpha=0.3)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Panel D: Gaussian Noise
    ax3 = fig.add_subplot(gs2[0, 2])
    xn = [0.0, 0.05, 0.10, 0.15, 0.22]
    for k, l, c, mk, ls in styles:
        ax3.plot(xn, [lt["clean"][k]] + [lt["noise"][str(v)][k] for v in xn[1:]], marker=mk, color=c, ls=ls, lw=2.1, markersize=5)
    ax3.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax3.set_title("D. Heavy Gaussian Noise", fontsize=9.0, fontweight="bold", pad=5)
    ax3.set_xlabel("Noise Std Dev (σ)", fontsize=8.0, fontweight="bold")
    ax3.set_ylim(0.35, 1.02); ax3.grid(True, ls="--", alpha=0.3)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    # Panel E: CNN-PGD Transfer + Direct SimBA vs MWS-AS
    ax4 = fig.add_subplot(gs2[0, 3])
    xe = [0.0, 0.02, 0.04, 0.08, 0.12]
    for k, l, c, mk, ls in styles:
        if k == "gray_mws":
            continue
        ax4.plot(xe, [lt["clean"][k]] + [lt["pgd_cnn"][str(v)][k] for v in xe[1:]], marker=mk, color=c, ls=ls, lw=2.1, markersize=5)
    xsb = [0.0, 0.04, 0.08]
    ax4.plot(xsb, [lt["direct_simba_mws"]["0.04"]["clean_sub_auc"], lt["direct_simba_mws"]["0.04"]["adv_auc"], lt["direct_simba_mws"]["0.08"]["adv_auc"]],
             "*-.", color="#7c3aed", lw=2.2, markersize=8, label="MWS-AS Direct SimBA")
    ax4.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax4.set_title("E. CNN-PGD & Direct SimBA", fontsize=9.0, fontweight="bold", pad=5)
    ax4.set_xlabel("L∞ Perturbation ε", fontsize=8.0, fontweight="bold")
    ax4.set_ylim(0.0, 1.02); ax4.grid(True, ls="--", alpha=0.3)
    ax4.legend(loc="upper right", fontsize=6.9, frameon=True)
    ax4.spines["top"].set_visible(False); ax4.spines["right"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 0.680), ncol=5, fontsize=8.0, frameon=True, framealpha=0.95)
    fig.text(0.04, 0.910, "A. Top Unsupervised RI-MWS Smooth Autoseed Modes (Real Top-Matching 32×32 Patches from 80 Unlabelled Photos; Zero Learned Weights)",
             fontsize=8.9, fontweight="bold", color="#1e3a8a")

    pdf_p = os.path.join(OUT_DIR, "track_j_mws_latent_autoseed.pdf")
    png_p = os.path.join(OUT_DIR, "track_j_mws_latent_autoseed.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
