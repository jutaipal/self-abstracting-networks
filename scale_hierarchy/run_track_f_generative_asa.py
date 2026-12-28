"""Track F — Generative Vision Adversarial Self-Abstractor (`run_track_f_generative_asa`):
Runs the FULL generative + predictive whitening loop on 128x128 grayscale Oxford-IIIT Pets
(exact same strict 3-way split as Track E: 480 Train / 160 Val / 240 Locked Test):
  1. Fit Track E's 17-param `f_white` (M0+M2+M3 MDL-pruned) and `CNN-Std` on Train/Val.
  2. Explicitly view & mine the **`CNN_right & f_white_wrong`** training images using CNN
     input-gradient saliency to extract explicit Cat & Dog generative visual part templates!
  3. Fit the pure-mechanistic Generative Image Models `G_cat` & `G_dog` (ZERO neural generator
     weights!) at three levels:
       - G0: Class-conditional 2D FFT Power Spectrum + Pixel CDF
       - G1: G0 + Spatial Foreground Envelope + Multi-Scale Gabor MaxEnt Texture (Portilla-Simoncelli)
       - G2: G1 + Explicit Low-Rank Eigen-Silhouette (K=12) + Residual-Extracted Generative Parts!
  4. Audit **Generative Emptiness (Criterion 1)** at G0 -> G1 -> G2 using BOTH:
       - `D_AI(Real vs G_k)` (GPU-trained CNN critic evaluated on held-out Real vs. G_k)
       - `D_patch(Real vs G_k)` (2D contour-patch critic = visual analogue of `D_kmer`)
  5. Evaluate **Generative Bayes Classification** (`log P(X | Cat) - log P(X | Dog)`),
     **Generative-Augmented White-Box (`f_white + G2`)**, and **Gray-Box Helper + Disagreement Alarm**
     on the locked 240-image test set across Clean, Dense Fog, Rotation OOD, and CNN-PGD!
  6. Generate a 3-row publication visual audit (`track_f_generative_asa.pdf/.png`) showing:
       - Row 1: Real photos vs. G0, G1, G2 synthesized cats & dogs (complete visual honesty!)
       - Row 2: Actual `CNN_right & f_white_wrong` training images + CNN saliency + extracted parts
       - Row 3: Generative Emptiness (`D_AI` & `D_patch` AUROC drop) + Locked-Test Predictive Gains!
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from sim2_autoseed import discover_sim2_autoseed, precompute_rotated_pwm_bank, calibrate_sim2_thresholds
from run_track_d_sim2_robustness import (
    SmallPetCNN,
    batch_extract_sim2,
    predict_cnn,
    craft_pgd_attacks,
    apply_fog,
    apply_rotation,
    apply_checkerboard_jam,
)
from vision_asa import batch_extract_m234, train_residual_hunter, predict_residual_logits
from run_track_e_vision_asa import load_oxford_3way, train_cnn_earlystop, fit_tuned_whitebox, mdl_prune_features
from gen_vision_asa import (
    MechanisticImageGenerator,
    extract_residual_generative_parts,
    eval_contour_patch_critic,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_f_results"
os.makedirs(OUT_DIR, exist_ok=True)


def _sample_batch(gen, level, n, seed):
    rng = np.random.default_rng(seed)
    return [gen.sample(level=level, rng=rng) for _ in range(n)]


def extract_gen_ll_matrix(images, g_cat, g_dog):
    """Extract compact 10-dim generative log-likelihood feature vector per image:
      [ll_cat(5), ll_dog(5), ll_cat - ll_dog(5)] -> 15 dims purely from generative model!"""
    rows = []
    for im in images:
        lc = g_cat.log_likelihood_components(im)
        ld = g_dog.log_likelihood_components(im)
        rows.append(np.concatenate([lc, ld, lc - ld]))
    return np.stack(rows, axis=0)


def main():
    t0 = time.time()
    scales = (1.0, 1.414, 2.0, 2.828)
    print("\n================ TRACK F: GENERATIVE VISION ADVERSARIAL SELF-ABSTRACTOR ================", flush=True)
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_oxford_3way(n_tr=240, n_val=80, n_te=120, size=128)
    cats_tr = [X_tr[i] for i in range(len(X_tr)) if y_tr[i] == 1]
    dogs_tr = [X_tr[i] for i in range(len(X_tr)) if y_tr[i] == 0]
    cats_te = [X_te[i] for i in range(len(X_te)) if y_te[i] == 1]
    dogs_te = [X_te[i] for i in range(len(X_te)) if y_te[i] == 0]

    # 1. Train CNN-Std & Track E's 17-param f_white strictly on Train/Val
    cnn_std, device, n_p_cnn = train_cnn_earlystop(SmallPetCNN, X_tr, y_tr, X_val, y_val, epochs=40, seed=42)
    p_cnn_tr = predict_cnn(cnn_std, device, X_tr)
    p_cnn_val = predict_cnn(cnn_std, device, X_val)

    unlab = X_tr[:40] + X_tr[240:280]
    disc0 = discover_sim2_autoseed(unlab, scales=scales, k=3, pwm_size=5, cell_px=3, edge_quantile=0.80,
                                   n_null=39, min_support=8, alpha=0.05, top_k_pwms=20, max_diverse_pwms=10, seed=42)
    bank0 = precompute_rotated_pwm_bank(disc0["visual_pwms"], n_angles=8)
    calib0 = calibrate_sim2_thresholds(unlab[:24], bank0, scales=scales, edge_quantile=0.80, null_quantile=0.75, seed=51)

    def get_track_e_blocks(imgs):
        _, x0 = batch_extract_sim2(imgs, bank0, calib0, scales=scales)
        x2, x3, _ = batch_extract_m234(imgs)
        return np.hstack([x0, x2, x3])

    Xtr_e = get_track_e_blocks(X_tr)
    Xval_e = get_track_e_blocks(X_val)
    sel_e, fit_e, _ = mdl_prune_features(Xtr_e, y_tr, Xval_e, y_val)
    p_w_tr = 1.0 / (1.0 + np.exp(-np.clip(fit_e["lt_tr"], -20, 20)))
    p_w_val = 1.0 / (1.0 + np.exp(-np.clip(fit_e["lt_val"], -20, 20)))
    print(f"  [Baselines on Val] CNN-Std={roc_auc_score(y_val, p_cnn_val):.3f} | Track-E f_white ({len(sel_e)+1}p)={fit_e['auc']:.3f} [{time.time()-t0:.1f}s]", flush=True)

    # 2. EXPLICIT RESIDUAL DIAGNOSIS: Inspect `CNN_right & f_white_wrong` training images!
    t1 = time.time()
    res_parts = extract_residual_generative_parts(
        cnn_std, device, X_tr, y_tr, p_cnn_tr, p_w_tr, patch_sizes=(24, 36), n_templates_per_cls=8
    )
    print(f"  [CNN_right & f_white_wrong Mining] missed_cats={len(res_parts['cat_missed_idx'])}, "
          f"missed_dogs={len(res_parts['dog_missed_idx'])} -> extracted {len(res_parts['cat_templates'])} cat & "
          f"{len(res_parts['dog_templates'])} dog generative part templates [{time.time()-t1:.1f}s]", flush=True)

    # 3. Fit Pure-Mechanistic Generative Image Models G_cat & G_dog (ZERO NN generator weights!)
    t2 = time.time()
    g_cat = MechanisticImageGenerator(n_eigen_modes=12).fit(cats_tr, residual_templates=res_parts["cat_templates"])
    g_dog = MechanisticImageGenerator(n_eigen_modes=12).fit(dogs_tr, residual_templates=res_parts["dog_templates"])
    print(f"  [Fitted G_cat & G_dog (K=12 eigen-silhouettes + MaxEnt Gabor + residual parts)] [{time.time()-t2:.1f}s]", flush=True)

    # 4. GENERATIVE EMPTINESS CRITICS (Criterion 1: Real vs G0 -> G1 -> G2)!
    print("\n--- Criterion 1: Generative Emptiness Audit (Real vs. G_mech; target AUROC -> 0.50) ---", flush=True)
    gen_audit = {}
    sample_gallery = {}
    for lvl in [0, 1, 2]:
        tl = time.time()
        syn_c_tr = _sample_batch(g_cat, lvl, 160, seed=100 + lvl * 10)
        syn_d_tr = _sample_batch(g_dog, lvl, 160, seed=200 + lvl * 10)
        syn_c_val = _sample_batch(g_cat, lvl, 40, seed=300 + lvl * 10)
        syn_d_val = _sample_batch(g_dog, lvl, 40, seed=400 + lvl * 10)
        syn_c_te = _sample_batch(g_cat, lvl, 80, seed=500 + lvl * 10)
        syn_d_te = _sample_batch(g_dog, lvl, 80, seed=600 + lvl * 10)

        syn_tr = syn_c_tr + syn_d_tr
        syn_val = syn_c_val + syn_d_val
        syn_te = syn_c_te + syn_d_te
        real_tr = cats_tr[:160] + dogs_tr[:160]
        real_val = [X_val[i] for i in range(40)] + [X_val[i] for i in range(80, 120)]
        real_te = cats_te[:80] + dogs_te[:80]

        # Critic 1: D_patch (2D contour-patch critic = visual analogue of D_kmer!)
        d_patch_auc = eval_contour_patch_critic(real_tr, syn_tr, real_te, syn_te)

        # Critic 2: D_AI (CNN critic trained strictly on Real_tr vs Syn_tr, early-stopped on Val, evaluated on Held-Out Test!)
        X_d_tr = real_tr + syn_tr
        y_d_tr = np.array([1] * len(real_tr) + [0] * len(syn_tr), dtype=np.int64)
        X_d_val = real_val + syn_val
        y_d_val = np.array([1] * len(real_val) + [0] * len(syn_val), dtype=np.int64)
        X_d_te = real_te + syn_te
        y_d_te = np.array([1] * len(real_te) + [0] * len(syn_te), dtype=np.int64)

        d_ai, _, _ = train_cnn_earlystop(SmallPetCNN, X_d_tr, y_d_tr, X_d_val, y_d_val, epochs=25, seed=70 + lvl)
        p_d_te = predict_cnn(d_ai, device, X_d_te)
        d_ai_auc = float(roc_auc_score(y_d_te, p_d_te))

        gen_audit[f"G{lvl}"] = dict(
            level=lvl, d_ai_cnn_auc=round(d_ai_auc, 4), d_patch_auc=round(d_patch_auc, 4),
            elapsed_sec=round(time.time() - tl, 1),
        )
        sample_gallery[f"G{lvl}_cat"] = syn_c_te[:2]
        sample_gallery[f"G{lvl}_dog"] = syn_d_te[:2]
        print(f"  [G{lvl}] Real vs G{lvl}: D_AI (CNN) AUROC={d_ai_auc:.4f} | D_patch (2D kmer) AUROC={d_patch_auc:.4f} [{time.time()-tl:.1f}s]", flush=True)

    # 5. GENERATIVE BAYES CLASSIFIER + RESIDUAL-UPGRADED WHITE-BOX (`f_white + G2`)!
    print("\n--- Criterion 2: Generative Bayes Likelihood & Residual-Upgraded White-Box ---", flush=True)
    Gtr = extract_gen_ll_matrix(X_tr, g_cat, g_dog)
    Gval = extract_gen_ll_matrix(X_val, g_cat, g_dog)

    # Pure zero-parameter Generative Bayes LLR (just sum of standardized log-likelihood differences!)
    llr_val_pure = Gval[:, 10] + Gval[:, 11] + Gval[:, 12]  # ll_struct_diff + ll_freq_diff + ll_parts_diff
    fit_gen = fit_tuned_whitebox(Gtr, y_tr, Gval, y_val)

    # Composed White-Box: Track-E f_white (17p) + G2 Generative Likelihood (15p) -> MDL prune!
    Xtr_comb = np.hstack([Xtr_e[:, sel_e], Gtr])
    Xval_comb = np.hstack([Xval_e[:, sel_e], Gval])
    fit_comb = fit_tuned_whitebox(Xtr_comb, y_tr, Xval_comb, y_val)
    sel_f, fit_f, mdl_f = mdl_prune_features(Xtr_comb, y_tr, Xval_comb, y_val)

    # Train Residual Black-Box Hunter r_BB on the upgraded Generative White-Box!
    rbb_f, _ = train_residual_hunter(X_tr, y_tr, fit_f["lt_tr"], X_val, y_val, fit_f["lt_val"], epochs=28, seed=77)
    rv_f_val = predict_residual_logits(rbb_f, device, X_val)
    p_rbb_f = 1.0 / (1.0 + np.exp(-np.clip(fit_f["lt_val"] + rv_f_val, -20, 20)))
    rbb_delta = float(roc_auc_score(y_val, p_rbb_f) - fit_f["auc"])
    print(f"  [Val] Pure G2 Bayes LLR={roc_auc_score(y_val, llr_val_pure):.3f} | Tuned G2 Gen ({Gtr.shape[1]+1}p)={fit_gen['auc']:.3f} | "
          f"Track-E f_white ({len(sel_e)+1}p)={fit_e['auc']:.3f} -> Upgraded Gen+White ({len(sel_f)+1}p)={fit_f['auc']:.3f} "
          f"(r_BB delta={rbb_delta:+.3f}, MDL={mdl_f[0]:.1f}b)", flush=True)

    # Calibrate Gray-Box Helper & Disagreement Alarm on Val
    lt_cnn_val = np.log(np.clip(p_cnn_val, 1e-6, 1 - 1e-6) / np.clip(1 - p_cnn_val, 1e-6, 1 - 1e-6))
    best_w, best_nl = 0.7, 999.0
    for wc in np.linspace(0.2, 0.85, 14):
        ph = 1.0 / (1.0 + np.exp(-np.clip(wc * lt_cnn_val + (1 - wc) * fit_f["lt_val"], -20, 20)))
        nl = float(log_loss(y_val, np.clip(ph, 1e-6, 1 - 1e-6)))
        if nl < best_nl:
            best_nl, best_w = nl, float(wc)
    pf_val = 1.0 / (1.0 + np.exp(-np.clip(fit_f["lt_val"], -20, 20)))
    tau_dis = float(np.quantile(np.abs(p_cnn_val - pf_val), 0.90))

    # 6. LOCKED TEST EVALUATION (n=240) across Clean, Dense Fog, Rotation OOD, Checkerboard, CNN-PGD!
    print("\n================ LOCKED TEST EVALUATION (n=240) ================", flush=True)
    clean_dis = None

    def eval_te(images, tag, is_clean=False):
        nonlocal clean_dis
        Xe_b = get_track_e_blocks(images)
        Ge_b = extract_gen_ll_matrix(images, g_cat, g_dog)
        # Track-E baseline f_white
        lt_e = fit_e["clf"].decision_function(fit_e["sc"].transform(Xe_b[:, sel_e]))
        pe = 1.0 / (1.0 + np.exp(-np.clip(lt_e, -20, 20)))
        # Pure G2 Generative model
        lt_g = fit_gen["clf"].decision_function(fit_gen["sc"].transform(Ge_b))
        pg = 1.0 / (1.0 + np.exp(-np.clip(lt_g, -20, 20)))
        # Upgraded Generative + White-Box (Track F)
        Xf = np.hstack([Xe_b[:, sel_e], Ge_b])[:, sel_f]
        lt_f = fit_f["clf"].decision_function(fit_f["sc"].transform(Xf))
        pf = 1.0 / (1.0 + np.exp(-np.clip(lt_f, -20, 20)))
        # CNN-Std & Helpers
        pc = predict_cnn(cnn_std, device, images)
        lt_c = np.log(np.clip(pc, 1e-6, 1 - 1e-6) / np.clip(1 - pc, 1e-6, 1 - 1e-6))
        p_gray = 1.0 / (1.0 + np.exp(-np.clip(best_w * lt_c + (1 - best_w) * lt_f, -20, 20)))
        dis = np.abs(pc - pf)
        if is_clean:
            clean_dis = dis.copy()
        p_gate = np.where(dis > tau_dis, pf, p_gray)
        alarm_auc = float(roc_auc_score(
            np.concatenate([np.zeros(len(clean_dis)), np.ones(len(dis))]),
            np.concatenate([clean_dis, dis]),
        )) if (not is_clean and clean_dis is not None) else 0.5

        rec = dict(
            cnn_std=round(float(roc_auc_score(y_te, pc)), 3),
            f_white_e=round(float(roc_auc_score(y_te, pe)), 3),
            g2_gen_only=round(float(roc_auc_score(y_te, pg)), 3),
            f_gen_white=round(float(roc_auc_score(y_te, pf)), 3),
            f_gen_white_acc=round(float(accuracy_score(y_te, pf >= 0.5)), 3),
            gray_hybrid=round(float(roc_auc_score(y_te, p_gray)), 3),
            gate_acc=round(float(accuracy_score(y_te, p_gate >= 0.5)), 3),
            alarm_det_auc=round(alarm_auc, 3),
        )
        print(f"  [{tag:20s}] CNN={rec['cnn_std']:.3f} | f_E={rec['f_white_e']:.3f} | G2_only={rec['g2_gen_only']:.3f} | "
              f"G2+White={rec['f_gen_white']:.3f} ({rec['f_gen_white_acc']:.3f}) | Gray={rec['gray_hybrid']:.3f} | "
              f"GateAcc={rec['gate_acc']:.3f} | Alarm={rec['alarm_det_auc']:.3f}", flush=True)
        return rec

    locked = {}
    locked["clean"] = eval_te(X_te, "Clean Upright", is_clean=True)
    locked["fog_55"] = eval_te(apply_fog(X_te, 0.55, seed=156), "Fog sev=0.55")
    locked["fog_88"] = eval_te(apply_fog(X_te, 0.88, seed=189), "Fog sev=0.88")
    locked["rot_90"] = eval_te(apply_rotation(X_te, 90), "Rotation 90 deg")
    locked["rot_180"] = eval_te(apply_rotation(X_te, 180), "Rotation 180 deg")
    locked["checker_08"] = eval_te(apply_checkerboard_jam(X_te, 0.08), "Checker Jam 0.08")
    locked["pgd_02"] = eval_te(craft_pgd_attacks(cnn_std, device, X_te, y_te, eps=0.02, steps=10), "CNN PGD eps=0.02")
    locked["pgd_04"] = eval_te(craft_pgd_attacks(cnn_std, device, X_te, y_te, eps=0.04, steps=10), "CNN PGD eps=0.04")

    summary = dict(
        params=dict(cnn_std=n_p_cnn, f_white_e=int(len(sel_e) + 1), g2_gen_readout=int(Gtr.shape[1] + 1), f_gen_white=int(len(sel_f) + 1)),
        residual_mining=dict(n_missed_cats=len(res_parts["cat_missed_idx"]), n_missed_dogs=len(res_parts["dog_missed_idx"]),
                             n_cat_templates=len(res_parts["cat_templates"]), n_dog_templates=len(res_parts["dog_templates"])),
        generative_emptiness=gen_audit,
        val_metrics=dict(
            cnn_std=round(float(roc_auc_score(y_val, p_cnn_val)), 4),
            f_white_e=round(fit_e["auc"], 4),
            g2_pure_llr=round(float(roc_auc_score(y_val, llr_val_pure)), 4),
            g2_gen_only=round(fit_gen["auc"], 4),
            f_gen_white=round(fit_f["auc"], 4),
            rbb_delta_after_g2=round(rbb_delta, 4),
            mdl_bits=round(mdl_f[0], 1),
        ),
        locked_test=locked,
    )
    out_json = os.path.join(OUT_DIR, "track_f_generative_asa.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}", flush=True)

    make_track_f_figure(summary, cats_te[:2], dogs_te[:2], sample_gallery, X_tr, res_parts)


def make_track_f_figure(summary, real_cats, real_dogs, gallery, X_tr, res_parts):
    fig = plt.figure(figsize=(14.4, 10.2), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track F: Generative Vision Adversarial Self-Abstractor — Mechanistic Synthesis (G0→G1→G2) & Residual Extraction",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.978,
    )
    fig.text(
        0.5, 0.952,
        "Zero Neural Generator Weights · Explicit `CNN_right & f_white_wrong` Residual Mining · Generative Emptiness Critics (D_AI & D_patch) · Generative Bayes + Helper",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    # Row 1: Visual Generation Progression (Real Cat, G0 Cat, G1 Cat, G2 Cat | Real Dog, G0 Dog, G1 Dog, G2 Dog)
    gs1 = fig.add_gridspec(1, 8, left=0.03, right=0.98, top=0.90, bottom=0.69, wspace=0.14)
    row1_imgs = [
        ("Real Cat", real_cats[0]),
        ("G0 Cat\n(2D FFT)", gallery["G0_cat"][0]),
        ("G1 Cat\n(+Gabor/Env)", gallery["G1_cat"][0]),
        ("G2 Cat\n(+Struct/Parts)", gallery["G2_cat"][0]),
        ("Real Dog", real_dogs[0]),
        ("G0 Dog\n(2D FFT)", gallery["G0_dog"][0]),
        ("G1 Dog\n(+Gabor/Env)", gallery["G1_dog"][0]),
        ("G2 Dog\n(+Struct/Parts)", gallery["G2_dog"][0]),
    ]
    for i, (ttl, im) in enumerate(row1_imgs):
        ax = fig.add_subplot(gs1[0, i])
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(ttl, fontsize=7.8, fontweight="bold", color="#1e3a8a" if i < 4 else "#065f46", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 2: Explicit `CNN_right & f_white_wrong` Residual Images + CNN Saliency + Extracted Residual Generative Templates!
    gs2 = fig.add_gridspec(1, 8, left=0.03, right=0.98, top=0.60, bottom=0.40, wspace=0.14)
    # 2 missed cats with CNN saliency overlay + 2 top extracted cat templates
    for j in range(2):
        ax = fig.add_subplot(gs2[0, j])
        if j < len(res_parts["cat_sals"]):
            idx, sal = res_parts["cat_sals"][j]
            ax.imshow(X_tr[idx], cmap="gray", vmin=0, vmax=1)
            ax.imshow(sal, cmap="jet", alpha=0.38, vmin=0, vmax=1)
            ax.set_title(f"Missed Cat #{j+1}\n(CNN Saliency)", fontsize=7.5, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])
    for j in range(2):
        ax = fig.add_subplot(gs2[0, 2 + j])
        if j < len(res_parts["cat_templates"]):
            tpl = res_parts["cat_templates"][j]
            ax.imshow(tpl["patch"], cmap="RdBu_r")
            ax.set_title(f"Cat Part #{j+1}\n(n={tpl['support']}, y={tpl['cy_mean']:.2f})", fontsize=7.4, fontweight="bold", color="#1e3a8a", pad=3)
        ax.set_xticks([]); ax.set_yticks([])
    # 2 missed dogs with CNN saliency overlay + 2 top extracted dog templates
    for j in range(2):
        ax = fig.add_subplot(gs2[0, 4 + j])
        if j < len(res_parts["dog_sals"]):
            idx, sal = res_parts["dog_sals"][j]
            ax.imshow(X_tr[idx], cmap="gray", vmin=0, vmax=1)
            ax.imshow(sal, cmap="jet", alpha=0.38, vmin=0, vmax=1)
            ax.set_title(f"Missed Dog #{j+1}\n(CNN Saliency)", fontsize=7.5, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])
    for j in range(2):
        ax = fig.add_subplot(gs2[0, 6 + j])
        if j < len(res_parts["dog_templates"]):
            tpl = res_parts["dog_templates"][j]
            ax.imshow(tpl["patch"], cmap="RdBu_r")
            ax.set_title(f"Dog Part #{j+1}\n(n={tpl['support']}, y={tpl['cy_mean']:.2f})", fontsize=7.4, fontweight="bold", color="#065f46", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 3: Panel C (Generative Emptiness Critics G0->G1->G2) + Panel D (Locked-Test Predictive & Robustness Bars!)
    gs3 = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.45], left=0.055, right=0.975, top=0.32, bottom=0.06, wspace=0.25)

    ax_c = fig.add_subplot(gs3[0, 0])
    ga = summary["generative_emptiness"]
    lvls = ["G0\n(2D FFT)", "G1\n(+Gabor/Env)", "G2\n(+Struct/Parts)"]
    x = np.arange(3)
    w = 0.34
    dai = [ga["G0"]["d_ai_cnn_auc"], ga["G1"]["d_ai_cnn_auc"], ga["G2"]["d_ai_cnn_auc"]]
    dpt = [ga["G0"]["d_patch_auc"], ga["G1"]["d_patch_auc"], ga["G2"]["d_patch_auc"]]
    b1 = ax_c.bar(x - w / 2, dai, w, color="#dc2626", edgecolor="#0f172a", lw=0.65, label="D_AI (CNN Critic)")
    b2 = ax_c.bar(x + w / 2, dpt, w, color="#2563eb", edgecolor="#0f172a", lw=0.65, label="D_patch (2D Contour Critic)")
    ax_c.axhline(0.5, color="#059669", ls="--", lw=1.2, label="Emptiness Target (0.50)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax_c.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_c.set_xticks(x); ax_c.set_xticklabels(lvls, fontsize=8.0)
    ax_c.set_ylim(0.4, 1.09)
    ax_c.set_ylabel("Real vs. G_mech Critic AUROC\n(Lower = More Realistic)", fontsize=8.2, fontweight="bold")
    ax_c.set_title("C. Generative Emptiness Ladder (Criterion 1)", fontsize=9.2, fontweight="bold", pad=6)
    ax_c.legend(loc="lower left", fontsize=7.3, frameon=True)
    ax_c.grid(axis="y", ls="--", alpha=0.3)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    ax_d = fig.add_subplot(gs3[0, 1])
    lt = summary["locked_test"]
    conds = ["Clean\nUpright", "Fog\n(f=0.55)", "Fog\n(f=0.88)", "Rot\n90°", "Checker\n(ε=0.08)", "CNN PGD\n(ε=0.02)"]
    keys_c = ["clean", "fog_55", "fog_88", "rot_90", "checker_08", "pgd_02"]
    x2 = np.arange(len(conds))
    w2 = 0.19
    series = [
        ("cnn_std",     "CNN-Std (241k p)",   "#dc2626"),
        ("f_white_e",   f"Track-E f_white ({summary['params']['f_white_e']}p)", "#60a5fa"),
        ("f_gen_white", f"Track-F G2+White ({summary['params']['f_gen_white']}p)", "#1d4ed8"),
        ("gray_hybrid", "Gray-Box Helper",    "#059669"),
    ]
    for si, (sk, slbl, scol) in enumerate(series):
        vals = [lt[ck][sk] for ck in keys_c]
        bs = ax_d.bar(x2 + (si - 1.5) * w2, vals, w2, color=scol, edgecolor="#0f172a", lw=0.55, label=slbl)
        for b in bs:
            h = b.get_height()
            if h >= 0.05:
                ax_d.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax_d.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax_d.set_xticks(x2); ax_d.set_xticklabels(conds, fontsize=7.8)
    ax_d.set_ylim(0.0, 1.08)
    ax_d.set_ylabel("Locked-Test ROC-AUC (n=240)", fontsize=8.3, fontweight="bold")
    ax_d.set_title("D. Generative G2 + Residual Extraction vs. CNN & Track E", fontsize=9.2, fontweight="bold", pad=6)
    ax_d.legend(loc="upper right", ncol=2, fontsize=7.1, frameon=True)
    ax_d.grid(axis="y", ls="--", alpha=0.3)
    ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    # Section banners
    fig.text(0.03, 0.922, "A. Pure-Mechanistic Generative Image Progression (Zero Neural Generator Weights: Real vs. G0 → G1 → G2)",
             fontsize=9.1, fontweight="bold", color="#0f172a")
    fig.text(0.03, 0.630, f"B. Explicit Residual Diagnosis (`CNN_right & f_white_wrong`: {summary['residual_mining']['n_missed_cats']} Cats, {summary['residual_mining']['n_missed_dogs']} Dogs) → Extracted Generative Parts",
             fontsize=9.1, fontweight="bold", color="#0f172a")

    pdf_p = os.path.join(OUT_DIR, "track_f_generative_asa.pdf")
    png_p = os.path.join(OUT_DIR, "track_f_generative_asa.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
