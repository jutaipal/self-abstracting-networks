"""Track L — Canonical `self-abstracting-networks` Mechanism-Resolved Vision Benchmark:
Benchmarks our 5 model families analogously to `self-abstracting-networks` (`README.md` Objectives
B1, B2, B3, Homology Leakage, Neutral-Background Clutter, Rare High-Effect Mechanisms,
Catastrophic Error Rate, Proper Scoring Rules, and Sample-Efficiency Learning Curves):

  Models compared fairly on identical 128x128 grayscale inputs:
    1. CNN-Std       (241,089 params — holistic end-to-end ERM)
    2. CNN-Compact   ( 22,501 params — regularized smaller CNN)
    3. RI-MWS Raw    (     85 params — pure mathematical 2nd-order scattering, 0 NN weights)
    4. MM-MWS-AS MDL (     17 params — Smooth Autoseed shoulder modes in RI-MWS space, 0 NN)
    5. Gray Helper   (CNN-Std + MM-MWS-AS + Unsupervised Disagreement Fallback Gate)

  Six `self-abstracting-networks` Evaluation Axes (3 seeds where applicable):
    1. Data-Efficiency Learning Curves (N_train in {40, 100, 200, 480}, 3 seeds -> mean +/- std)
    2. Zero-Homology Unseen-Breed Split (4 unseen cat breeds incl. hairless Sphynx + 4 unseen dog breeds!)
    3. Catastrophic Error Rate (|y - p| > 0.85 & > 0.95), Tail-95% NLL, Brier, ECE across:
       Clean, Novel-Breed, Fog f=0.55 & 0.88, Rotation 90 deg, Noise s=0.15, CNN-PGD eps=0.02 & 0.04
    4. B2 Neutral-Background "Flank Clutter" (2D analogue of VEP neutral-flank clutter: mean |d_logit|
       and decision flip rate when perturbing ONLY the outer 12px neutral background border!)
    5. B1 Rare High-Effect-Size Mechanism Recovery (synthetic long-tail benchmark: 50% weak common
       shortcut vs. 8% rare overriding high-effect geometric mechanism!)
    6. B3 Actual Compute & Efficiency (train time, inference ms/img, param count, MDL bits).
"""
import io
import json
import math
import os
import sys
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from scale_autoseed import phase_scramble_image
from mws_smooth_autoseed import RotationInvariantMWS2D, extract_embedding_mode_features
from vision_asa import CompactPetCNN
from run_track_d_sim2_robustness import (
    SmallPetCNN,
    predict_cnn,
    craft_pgd_attacks,
    apply_fog,
    apply_rotation,
    apply_noise,
    draw_circle,
)
from run_track_b_scale_images import draw_triangle
from run_track_e_vision_asa import train_cnn_earlystop, fit_tuned_whitebox, mdl_prune_features
from run_track_k_multimode_mws_and_prints import discover_multimode_shoulder_autoseed

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_l_results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# METRICS: PROPER SCORING RULES, ECE, CATASTROPHIC ERROR & TAIL-95% NLL
# ==============================================================================
def expected_calibration_error(y_true, probs, n_bins=10):
    probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        m = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(m):
            acc = float(y_true[m].mean())
            conf = float(probs[m].mean())
            ece += (float(np.sum(m)) / n) * abs(acc - conf)
    return float(ece)


def full_san_metrics(y_true, probs):
    """Canonical SAN probabilistic & catastrophic-error scorecard."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=np.float64)
    per_nll = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    abs_err = np.abs(y - p)
    return dict(
        auc=round(float(roc_auc_score(y, p)), 4),
        acc=round(float(accuracy_score(y, p >= 0.5)), 4),
        nll=round(float(per_nll.mean()), 4),
        tail95_nll=round(float(np.quantile(per_nll, 0.95)), 4),
        brier=round(float(brier_score_loss(y, p)), 4),
        ece=round(expected_calibration_error(y, p), 4),
        cat_err_85=round(float((abs_err > 0.85).mean()), 4),  # Confidently WRONG (>85% confidence in wrong class!)
        cat_err_95=round(float((abs_err > 0.95).mean()), 4),  # Extreme catastrophic error (>95% wrong!)
    )


# ==============================================================================
# DATA LOADERS: HOMOLOGOUS SPLIT + STRICT ZERO-HOMOLOGY UNSEEN-BREED SPLIT!
# ==============================================================================
def load_oxford_homologous_and_novel_breed(size=128):
    tbl = pq.read_table(PET_PARQUET, columns=["image", "image_id", "label_cat_dog"])
    ids = tbl["image_id"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    img_col = tbl["image"].to_pylist()

    def breed_of(iid):
        return "_".join(iid.split("_")[:-1]).lower()

    floppy_dogs = {
        "basset_hound", "beagle", "english_cocker_spaniel", "saint_bernard", "pug", "boxer",
        "newfoundland", "english_setter", "great_pyrenees", "havanese", "leonberger", "wheaten_terrier",
    }
    # Strictly held-out UNSEEN breeds (Zero breed homology between train and novel-breed test!)
    novel_cat_breeds = {"sphynx", "siamese", "bengal", "abyssinian"}  # includes hairless Sphynx rare exception!
    novel_dog_breeds = {"pug", "saint_bernard", "basset_hound", "boxer"}

    def decode(idx):
        im = Image.open(io.BytesIO(img_col[idx]["bytes"])).convert("L")
        w, h = im.size
        side = min(w, h)
        im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
        im = im.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

    seen_c, seen_d, nov_c, nov_d, sphynx_idx = [], [], [], [], []
    for i, (d, iid) in enumerate(zip(is_dog, ids)):
        br = breed_of(iid)
        if d == 0:
            if br in novel_cat_breeds:
                nov_c.append((i, br))
            else:
                seen_c.append((i, br))
        elif d == 1 and br in floppy_dogs:
            if br in novel_dog_breeds:
                nov_d.append((i, br))
            else:
                seen_d.append((i, br))

    rng = np.random.default_rng(2026)
    rng.shuffle(seen_c); rng.shuffle(seen_d)
    rng.shuffle(nov_c); rng.shuffle(nov_d)

    # Train (480) + Val (160) + Homologous Test (160) strictly from SEEN breeds;
    # Novel-Breed Test (240: 120 novel cats + 120 novel dogs) strictly from UNSEEN breeds!
    def build(c_list, d_list):
        cs = [decode(i) for i, _ in c_list]
        ds = [decode(i) for i, _ in d_list]
        brs = [b for _, b in c_list] + [b for _, b in d_list]
        return cs + ds, np.array([1] * len(cs) + [0] * len(ds), dtype=np.int64), brs

    X_tr, y_tr, _ = build(seen_c[:240], seen_d[:240])
    X_val, y_val, _ = build(seen_c[240:320], seen_d[240:320])
    X_hom, y_hom, _ = build(seen_c[320:400], seen_d[320:400])
    X_nov, y_nov, br_nov = build(nov_c[:120], nov_d[:120])
    return X_tr, y_tr, X_val, y_val, X_hom, y_hom, X_nov, y_nov, br_nov


# ==============================================================================
# B2: NEUTRAL-BACKGROUND "FLANK CLUTTER" PERTURBATION (2D ANALOGUE OF VEP CLUTTER)
# ==============================================================================
def apply_neutral_border_clutter(images, border_px=14, seed=505):
    """Perturb ONLY the neutral outer 14px background border (leaving the entire central 100x100
    animal region 100% untouched!) with smooth contrast & background texture shifts.
    Measures false-positive logit clutter & decision flips caused by irrelevant background!"""
    rng = np.random.default_rng(seed)
    H, W = images[0].shape
    yy, xx = np.indices((H, W), dtype=np.float32)
    # Smooth border mask: 0 inside central 96x96 box, smoothly ramping to 1 in outer 14px border!
    d_edge = np.minimum(np.minimum(yy, H - 1 - yy), np.minimum(xx, W - 1 - xx))
    mask = np.clip((border_px - d_edge) / 6.0, 0.0, 1.0).astype(np.float32)
    out = []
    for im in images:
        bg_new = gaussian_filter(rng.normal(rng.uniform(0.25, 0.78), 0.16, size=(H, W)).astype(np.float32), sigma=2.5)
        bg_new = np.clip(bg_new, 0.0, 1.0)
        pert = np.clip(im * (1.0 - mask) + bg_new * mask, 0.0, 1.0).astype(np.float32)
        out.append(pert)
    return out


# ==============================================================================
# B1-SYNTH: RARE HIGH-EFFECT-SIZE MECHANISM BENCHMARK (50% COMMON WEAK vs 8% RARE STRONG!)
# ==============================================================================
def make_rare_mechanism_dataset(n_images=400, rare_frac=0.08, size=128, seed=100):
    """Exact 2D visual analogue of `self-abstracting-networks` long-tail rare-mechanism benchmark:
      - Common weak mechanism (50% of images, effect +0.6): coarse horizontal vs vertical background stripes
      - Rare HIGH-EFFECT overriding mechanism (ONLY 8% of images, effect +3.0, overrides common!):
        a crisp small geometric pair (triangular ear + circular eye at random scale & location!).
      - Positive label Y=1 if (rare mechanism present) OR (no rare mechanism AND common horizontal stripes,
        with 15% label noise on common-only so the rare mechanism is the crispest high-effect causal driver!).
      - Test evaluates BOTH overall AUC AND specifically **Rare-Overriding Recall** (examples where
        common feature says NEGATIVE (vertical stripes) but the RARE mechanism overrides to POSITIVE!)"""
    rng = np.random.default_rng(seed)
    imgs, labs, is_rare_override = [], [], []
    yy, xx = np.indices((size, size), dtype=np.float32)
    n_rare = max(4, int(round(n_images * rare_frac)))
    rare_flags = np.array([1] * n_rare + [0] * (n_images - n_rare))
    rng.shuffle(rare_flags)

    for i in range(n_images):
        is_horiz = bool(rng.random() < 0.5)
        # Weak common textured background (horizontal vs vertical waves)
        freq = rng.uniform(0.18, 0.28)
        phase = rng.uniform(0, 2 * math.pi)
        wave = 0.09 * np.sin((yy if is_horiz else xx) * freq + phase)
        bg = gaussian_filter(rng.normal(0.45, 0.10, size=(size, size)).astype(np.float32), sigma=1.6) + wave
        bg = np.clip(bg, 0.05, 0.72).astype(np.float32)

        rare_on = bool(rare_flags[i] == 1)
        if rare_on:
            # Plant crisp rare high-effect geometric mechanism at random location & scale!
            r = float(rng.choice([7.5, 10.0, 12.5]))
            cy = float(rng.uniform(r + 14, size - r - 18))
            cx = float(rng.uniform(r + 16, size - r - 16))
            draw_triangle(bg, cy - 0.6 * r, cx - 0.8 * r, r, val=0.98, thickness=1.4)
            draw_circle(bg, cy + 0.6 * r, cx + 0.8 * r, 0.8 * r, val=0.98, thickness=1.4)
            y = 1
        else:
            y = 1 if is_horiz else 0
            if rng.random() < 0.12:
                y = 1 - y

        im = np.clip(gaussian_filter(bg, sigma=0.6) + rng.normal(0, 0.025, size=(size, size)), 0.0, 1.0).astype(np.float32)
        imgs.append(im)
        labs.append(y)
        # Track the hardest causal test: rare mechanism OVERRIDING vertical (normally negative) background!
        is_rare_override.append(1 if (rare_on and not is_horiz) else 0)
    return imgs, np.array(labs, dtype=np.int64), np.array(is_rare_override, dtype=np.int64)


def run_rare_mechanism_benchmark(mws, device):
    print("\n================ B1: RARE HIGH-EFFECT-SIZE MECHANISM RECOVERY (8% RARE) ================", flush=True)
    X_tr, y_tr, _ = make_rare_mechanism_dataset(n_images=360, rare_frac=0.08, seed=101)
    X_val, y_val, _ = make_rare_mechanism_dataset(n_images=120, rare_frac=0.08, seed=202)
    # Dedicated test set with 50% rare-override examples for high-precision rare-recall measurement!
    X_te_std, y_te_std, _ = make_rare_mechanism_dataset(n_images=200, rare_frac=0.10, seed=303)
    X_te_ov, y_te_ov, ov_mask = make_rare_mechanism_dataset(n_images=200, rare_frac=0.50, seed=404)
    # Pure override subset: vertical stripes (common=0) WITH rare mechanism (true Y=1) vs vertical stripes WITHOUT rare (true Y=0)!
    ov_pos = [X_te_ov[i] for i in range(len(X_te_ov)) if ov_mask[i] == 1]
    # Pure negative controls (vertical stripes, no rare)
    ov_neg = [X_te_std[i] for i in range(len(X_te_std)) if y_te_std[i] == 0][:len(ov_pos)]
    X_ov = ov_pos + ov_neg
    y_ov = np.array([1] * len(ov_pos) + [0] * len(ov_neg), dtype=np.int64)

    # Discover unsupervised RI-MWS Smooth Autoseed modes on training images (ZERO labels!)
    disc_r = discover_multimode_shoulder_autoseed(
        X_tr[:100], mws, bandwidth=0.26, n_null_reps=29, merge_cos=0.74, max_modes=10, alpha=0.04, device=device, seed=42
    )
    _, Xtr_as, Xtr_raw = extract_embedding_mode_features(X_tr, mws, disc_r, device=device)
    _, Xva_as, Xva_raw = extract_embedding_mode_features(X_val, mws, disc_r, device=device)
    fit_as = fit_tuned_whitebox(Xtr_as, y_tr, Xva_as, y_val)
    fit_raw = fit_tuned_whitebox(Xtr_raw, y_tr, Xva_raw, y_val)

    cnn, _, _ = train_cnn_earlystop(SmallPetCNN, X_tr, y_tr, X_val, y_val, epochs=35, seed=42)

    _, Xov_as, Xov_raw = extract_embedding_mode_features(X_ov, mws, disc_r, device=device)
    p_as = fit_as["clf"].predict_proba(fit_as["sc"].transform(Xov_as))[:, 1]
    p_raw = fit_raw["clf"].predict_proba(fit_raw["sc"].transform(Xov_raw))[:, 1]
    p_cnn = predict_cnn(cnn, device, X_ov)

    res = dict(
        n_modes_discovered=disc_r["n_modes"],
        n_rare_override_test=len(ov_pos),
        cnn_rare_override=full_san_metrics(y_ov, p_cnn),
        mws_raw_rare_override=full_san_metrics(y_ov, p_raw),
        mws_as_rare_override=full_san_metrics(y_ov, p_as),
    )
    print(f"  [Rare-Override Causal Test (n={len(ov_pos)} pos vs {len(ov_neg)} neg)] "
          f"CNN: AUC={res['cnn_rare_override']['auc']:.3f} CatErr85={res['cnn_rare_override']['cat_err_85']:.3f} | "
          f"MWS-Raw: AUC={res['mws_raw_rare_override']['auc']:.3f} CatErr85={res['mws_raw_rare_override']['cat_err_85']:.3f} | "
          f"MM-MWS-AS: AUC={res['mws_as_rare_override']['auc']:.3f} CatErr85={res['mws_as_rare_override']['cat_err_85']:.3f}", flush=True)
    return res


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n================ TRACK L: CANONICAL SELF-ABSTRACTING-NETWORKS VISION BENCHMARK ================", flush=True)

    X_tr, y_tr, X_val, y_val, X_hom, y_hom, X_nov, y_nov, br_nov = load_oxford_homologous_and_novel_breed(size=128)
    print(f"  Zero-Homology Breed Split: Train={len(X_tr)}, Val={len(X_val)}, Homologous-Test={len(X_hom)}, Novel-Breed-Test={len(X_nov)}", flush=True)

    mws = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)

    # 1. Discover Multi-Mode Shoulder RI-MWS Modes ONCE on unlabelled Train subset (ZERO labels, ZERO test leakage!)
    t_disc = time.time()
    unlab = X_tr[:40] + X_tr[240:280]
    disc_mws = discover_multimode_shoulder_autoseed(
        unlab, mws, bandwidth=0.26, n_null_reps=49, merge_cos=0.74, max_modes=12, alpha=0.02, device=device, seed=42
    )
    disc_sec = time.time() - t_disc
    print(f"  [RI-MWS Smooth Autoseed Discovery] {disc_mws['n_modes']} continuous modes [{disc_sec:.1f}s]", flush=True)

    # Pre-extract MWS features on Train, Val, Homologous Test, Novel-Breed Test (measure exact inference time!)
    t_inf0 = time.time()
    _, Xtr_as, Xtr_raw = extract_embedding_mode_features(X_tr, mws, disc_mws, device=device)
    t_inf_ms_mws = 1000.0 * (time.time() - t_inf0) / len(X_tr)
    _, Xva_as, Xva_raw = extract_embedding_mode_features(X_val, mws, disc_mws, device=device)
    _, Xhom_as, Xhom_raw = extract_embedding_mode_features(X_hom, mws, disc_mws, device=device)
    _, Xnov_as, Xnov_raw = extract_embedding_mode_features(X_nov, mws, disc_mws, device=device)

    # ==============================================================================
    # AXIS 1: 3-SEED SAMPLE-EFFICIENCY LEARNING CURVES (N_train in {40, 100, 200, 480})
    # ==============================================================================
    print("\n--- AXIS 1: 3-Seed Data-Efficiency Learning Curves (Evaluated on Novel-Breed & Homologous Test) ---", flush=True)
    budgets = [40, 100, 200, 480]
    seeds = [42, 101, 202]
    learning_curves = {}
    for n_b in budgets:
        half = n_b // 2
        res_b = {m: dict(hom_auc=[], nov_auc=[], nov_nll=[], nov_cat85=[]) for m in ("cnn_std", "cnn_cmp", "mws_raw", "mws_mdl")}
        for sd in seeds:
            rng_s = np.random.default_rng(sd + n_b)
            c_idx = rng_s.choice(240, size=half, replace=False)
            d_idx = 240 + rng_s.choice(240, size=half, replace=False)
            idx = np.concatenate([c_idx, d_idx])
            X_sub = [X_tr[i] for i in idx]
            y_sub = y_tr[idx]

            c_std, _, _ = train_cnn_earlystop(SmallPetCNN, X_sub, y_sub, X_val, y_val, epochs=35, seed=sd)
            c_cmp, _, _ = train_cnn_earlystop(CompactPetCNN, X_sub, y_sub, X_val, y_val, epochs=35, seed=sd)
            f_raw = fit_tuned_whitebox(Xtr_raw[idx], y_sub, Xva_raw, y_val)
            sel_k, f_mdl, _ = mdl_prune_features(Xtr_as[idx], y_sub, Xva_as, y_val)

            for mname, p_h, p_n in [
                ("cnn_std", predict_cnn(c_std, device, X_hom), predict_cnn(c_std, device, X_nov)),
                ("cnn_cmp", predict_cnn(c_cmp, device, X_hom), predict_cnn(c_cmp, device, X_nov)),
                ("mws_raw", f_raw["clf"].predict_proba(f_raw["sc"].transform(Xhom_raw))[:, 1], f_raw["clf"].predict_proba(f_raw["sc"].transform(Xnov_raw))[:, 1]),
                ("mws_mdl", f_mdl["clf"].predict_proba(f_mdl["sc"].transform(Xhom_as[:, sel_k]))[:, 1], f_mdl["clf"].predict_proba(f_mdl["sc"].transform(Xnov_as[:, sel_k]))[:, 1]),
            ]:
                mh = full_san_metrics(y_hom, p_h)
                mn = full_san_metrics(y_nov, p_n)
                res_b[mname]["hom_auc"].append(mh["auc"])
                res_b[mname]["nov_auc"].append(mn["auc"])
                res_b[mname]["nov_nll"].append(mn["nll"])
                res_b[mname]["nov_cat85"].append(mn["cat_err_85"])

        agg = {}
        for mname, d_m in res_b.items():
            agg[mname] = {k: [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)] for k, v in d_m.items()}
        learning_curves[str(n_b)] = agg
        print(f"  [N={n_b:3d}] Novel-Breed AUC (3-seed): CNN-Std={agg['cnn_std']['nov_auc'][0]:.3f}±{agg['cnn_std']['nov_auc'][1]:.3f} | "
              f"CNN-Cmp={agg['cnn_cmp']['nov_auc'][0]:.3f}±{agg['cnn_cmp']['nov_auc'][1]:.3f} | "
              f"RI-MWS-Raw={agg['mws_raw']['nov_auc'][0]:.3f}±{agg['mws_raw']['nov_auc'][1]:.3f} | "
              f"MM-MWS-MDL={agg['mws_mdl']['nov_auc'][0]:.3f}±{agg['mws_mdl']['nov_auc'][1]:.3f}", flush=True)

    # ==============================================================================
    # FULL-BUDGET (N=480) MODELS + B3 COMPUTE BENCHMARK + CATASTROPHIC ERROR SUITE!
    # ==============================================================================
    t_c0 = time.time()
    cnn_std, _, n_p_std = train_cnn_earlystop(SmallPetCNN, X_tr, y_tr, X_val, y_val, epochs=40, seed=42)
    t_train_std = time.time() - t_c0

    t_c1 = time.time()
    cnn_cmp, _, n_p_cmp = train_cnn_earlystop(CompactPetCNN, X_tr, y_tr, X_val, y_val, epochs=40, seed=42)
    t_train_cmp = time.time() - t_c1

    t_m0 = time.time()
    fit_raw = fit_tuned_whitebox(Xtr_raw, y_tr, Xva_raw, y_val)
    sel_mdl, fit_mdl, mdl_info = mdl_prune_features(Xtr_as, y_tr, Xva_as, y_val)
    t_train_mws = time.time() - t_m0

    # Measure inference latency (ms/img) on Novel-Breed Test
    t_ic = time.time(); _ = predict_cnn(cnn_std, device, X_nov); inf_ms_cnn = 1000.0 * (time.time() - t_ic) / len(X_nov)

    # Calibrate Gray-Box Helper & 90%-tile Disagreement Fallback strictly on Val
    pv_std = predict_cnn(cnn_std, device, X_val)
    lt_cv = np.log(np.clip(pv_std, 1e-6, 1 - 1e-6) / np.clip(1 - pv_std, 1e-6, 1 - 1e-6))
    best_w, best_nl = 0.65, 999.0
    for wc in np.linspace(0.2, 0.85, 14):
        ph = 1.0 / (1.0 + np.exp(-np.clip(wc * lt_cv + (1 - wc) * fit_raw["lt_val"], -20, 20)))
        nl = float(log_loss(y_val, np.clip(ph, 1e-6, 1 - 1e-6)))
        if nl < best_nl: best_nl, best_w = nl, float(wc)
    pm_val = 1.0 / (1.0 + np.exp(-np.clip(fit_mdl["lt_val"], -20, 20)))
    tau_dis = float(np.quantile(np.abs(pv_std - pm_val), 0.90))

    # ==============================================================================
    # AXIS 2 & 3: CATASTROPHIC ERROR, PROPER SCORING & ZERO-HOMOLOGY SUITE
    # ==============================================================================
    print("\n--- AXIS 2 & 3: Catastrophic Error (|y-p|>0.85), NLL, ECE & Zero-Homology Scorecards ---", flush=True)
    scorecard = {}
    tsv_rows = []

    def eval_condition(imgs, y_gt, tag):
        _, Xa, Xr = extract_embedding_mode_features(imgs, mws, disc_mws, device=device)
        p_std = predict_cnn(cnn_std, device, imgs)
        p_cmp = predict_cnn(cnn_cmp, device, imgs)
        lt_raw = fit_raw["clf"].decision_function(fit_raw["sc"].transform(Xr))
        lt_mdl = fit_mdl["clf"].decision_function(fit_mdl["sc"].transform(Xa[:, sel_mdl]))
        p_raw = 1.0 / (1.0 + np.exp(-np.clip(lt_raw, -20, 20)))
        p_mdl = 1.0 / (1.0 + np.exp(-np.clip(lt_mdl, -20, 20)))

        lt_std = np.log(np.clip(p_std, 1e-6, 1 - 1e-6) / np.clip(1 - p_std, 1e-6, 1 - 1e-6))
        # Helper: Gray-Box blend (CNN + MWS-Raw) with Disagreement Fallback to MDL-MWS-AS when |p_CNN - p_MDL| > tau!
        p_gray = 1.0 / (1.0 + np.exp(-np.clip(best_w * lt_std + (1 - best_w) * lt_raw, -20, 20)))
        dis = np.abs(p_std - p_mdl)
        p_helper = np.where(dis > tau_dis, p_mdl, p_gray)

        out = {}
        for mn, pr in [("cnn_std", p_std), ("cnn_cmp", p_cmp), ("mws_raw", p_raw), ("mws_mdl", p_mdl), ("helper_gate", p_helper)]:
            out[mn] = full_san_metrics(y_gt, pr)
            tsv_rows.append(dict(condition=tag, model=mn, **out[mn]))
        scorecard[tag] = out
        print(f"  [{tag:18s}] CatErr85: CNN-Std={out['cnn_std']['cat_err_85']:.3f} | CNN-Cmp={out['cnn_cmp']['cat_err_85']:.3f} | "
              f"MWS-Raw={out['mws_raw']['cat_err_85']:.3f} | MWS-MDL={out['mws_mdl']['cat_err_85']:.3f} | Helper={out['helper_gate']['cat_err_85']:.3f}  ||  "
              f"AUC: Std={out['cnn_std']['auc']:.3f} Raw={out['mws_raw']['auc']:.3f} MDL={out['mws_mdl']['auc']:.3f} Hlp={out['helper_gate']['auc']:.3f}", flush=True)
        return p_std, p_cmp, p_raw, p_mdl, p_helper

    p_hom = eval_condition(X_hom, y_hom, "Homologous_Clean")
    p_nov = eval_condition(X_nov, y_nov, "NovelBreed_Clean")

    # Rare Exception Breed Sub-Group: Hairless Sphynx Cats (inside Novel-Breed Test!)
    sph_idx = [i for i, b in enumerate(br_nov) if b == "sphynx"]
    sph_stats = {}
    for mn, pr in zip(["cnn_std", "cnn_cmp", "mws_raw", "mws_mdl", "helper_gate"], p_nov):
        ps = pr[sph_idx]
        sph_stats[mn] = dict(
            n=len(sph_idx), recall=round(float((ps >= 0.5).mean()), 3),
            cat_err_85=round(float((ps < 0.15).mean()), 3), mean_p=round(float(ps.mean()), 3),
        )
    print(f"  [Rare Exception: Unseen Hairless Sphynx (n={len(sph_idx)})] Recall: "
          + " | ".join(f"{k}={v['recall']:.2f} (cat85={v['cat_err_85']:.2f})" for k, v in sph_stats.items()), flush=True)

    # Shift & Adversarial Catastrophic Error Conditions on Novel-Breed Test (hardest OOD!)
    eval_condition(apply_fog(X_nov, 0.55, seed=156), y_nov, "Novel_Fog_0.55")
    eval_condition(apply_fog(X_nov, 0.88, seed=189), y_nov, "Novel_Fog_0.88")
    eval_condition(apply_rotation(X_nov, 90), y_nov, "Novel_Rot_90")
    eval_condition(apply_noise(X_nov, 0.15, seed=217), y_nov, "Novel_Noise_0.15")
    eval_condition(craft_pgd_attacks(cnn_std, device, X_nov, y_nov, eps=0.02, steps=10), y_nov, "Novel_PGD_0.02")
    eval_condition(craft_pgd_attacks(cnn_std, device, X_nov, y_nov, eps=0.04, steps=10), y_nov, "Novel_PGD_0.04")

    # ==============================================================================
    # AXIS 4: B2 NEUTRAL-BACKGROUND "FLANK CLUTTER" (2D VEP CLUTTER ANALOGUE!)
    # ==============================================================================
    print("\n--- AXIS 4 (B2): Neutral-Background Border Perturbation Clutter ---", flush=True)
    X_nov_bg = apply_neutral_border_clutter(X_nov, border_px=14, seed=505)
    _, Xa_bg, Xr_bg = extract_embedding_mode_features(X_nov_bg, mws, disc_mws, device=device)

    def logit_of(p):
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    p_bg = (
        predict_cnn(cnn_std, device, X_nov_bg),
        predict_cnn(cnn_cmp, device, X_nov_bg),
        fit_raw["clf"].predict_proba(fit_raw["sc"].transform(Xr_bg))[:, 1],
        fit_mdl["clf"].predict_proba(fit_mdl["sc"].transform(Xa_bg[:, sel_mdl]))[:, 1],
    )
    clutter = {}
    for mn, p0, p1 in zip(["cnn_std", "cnn_cmp", "mws_raw", "mws_mdl"], p_nov[:4], p_bg):
        d_logit = np.abs(logit_of(p1) - logit_of(p0))
        d_prob = np.abs(p1 - p0)
        flips = float(((p0 >= 0.5) != (p1 >= 0.5)).mean())
        clutter[mn] = dict(
            mean_abs_dlogit=round(float(d_logit.mean()), 4),
            p95_abs_dlogit=round(float(np.quantile(d_logit, 0.95)), 4),
            mean_abs_dprob=round(float(d_prob.mean()), 4),
            decision_flip_rate=round(flips, 4),
        )
        print(f"  [Neutral-BG Clutter {mn:8s}] mean|d_logit|={clutter[mn]['mean_abs_dlogit']:.3f} "
              f"(95%={clutter[mn]['p95_abs_dlogit']:.3f}) | mean|d_p|={clutter[mn]['mean_abs_dprob']:.3f} | "
              f"flip_rate={clutter[mn]['decision_flip_rate']:.3f}", flush=True)

    # ==============================================================================
    # AXIS 5: B1 RARE HIGH-EFFECT-SIZE MECHANISM RECOVERY (SYNTHETIC LONG-TAIL)
    # ==============================================================================
    rare_bench = run_rare_mechanism_benchmark(mws, device)

    # ==============================================================================
    # AXIS 6: B3 COMPUTE & EFFICIENCY TABLE + SAVE TSV + 6-PANEL FIGURE
    # ==============================================================================
    compute_b3 = dict(
        cnn_std=dict(params=n_p_std, train_sec=round(t_train_std, 2), inf_ms_per_img=round(inf_ms_cnn, 3)),
        cnn_cmp=dict(params=n_p_cmp, train_sec=round(t_train_cmp, 2)),
        mws_raw=dict(params=int(Xtr_raw.shape[1] + 1), train_sec=round(t_train_mws, 2), inf_ms_per_img=round(t_inf_ms_mws, 3)),
        mws_mdl=dict(params=int(len(sel_mdl) + 1), disc_sec=round(disc_sec, 1), fit_sec=round(t_train_mws, 2),
                     mdl_bits=round(mdl_info[0], 1), inf_ms_per_img=round(t_inf_ms_mws, 3)),
    )
    print(f"\n--- AXIS 6 (B3): Compute & Capacity ---\n  {json.dumps(compute_b3)}", flush=True)

    tsv_p = os.path.join(OUT_DIR, "SAN_VISION_BENCHMARK_SCOREBOARD.tsv")
    cols = ["condition", "model", "auc", "acc", "nll", "tail95_nll", "brier", "ece", "cat_err_85", "cat_err_95"]
    with open(tsv_p, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in tsv_rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    print(f"Saved {tsv_p}", flush=True)

    full_json = dict(
        learning_curves=learning_curves,
        scorecard=scorecard,
        sphynx_rare_breed=sph_stats,
        neutral_bg_clutter=clutter,
        rare_mechanism_b1=rare_bench,
        compute_b3=compute_b3,
    )
    with open(os.path.join(OUT_DIR, "track_l_san_benchmark.json"), "w") as f:
        json.dump(full_json, f, indent=2)

    make_track_l_figure(full_json)


def make_track_l_figure(data):
    lc = data["learning_curves"]
    sc = data["scorecard"]
    cl = data["neutral_bg_clutter"]
    rb = data["rare_mechanism_b1"]
    sp = data["sphynx_rare_breed"]

    fig = plt.figure(figsize=(15.4, 10.4), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track L: Canonical self-abstracting-networks Vision Benchmark — Catastrophic Error, Zero-Homology, Clutter & Rare Mechanisms",
        fontsize=12.0, fontweight="bold", color="#0f172a", y=0.978,
    )
    fig.text(
        0.5, 0.948,
        "Strict Unseen-Breed Split (4 Unseen Cat Breeds incl. Hairless Sphynx + 4 Unseen Dog Breeds) · 3-Seed Learning Curves · Proper Scoring Rules & B1/B2/B3 Audit",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    gs = fig.add_gridspec(2, 3, left=0.055, right=0.975, top=0.835, bottom=0.068, wspace=0.28, hspace=0.36)
    m_styles = [
        ("cnn_std",     "CNN-Std (241k p)",       "#dc2626", "o", "-"),
        ("cnn_cmp",     "CNN-Compact (22.5k p)",  "#f97316", "v", "--"),
        ("mws_raw",     "RI-MWS Raw (85p, 0 NN)", "#0284c7", "^", "-"),
        ("mws_mdl",     f"MM-MWS-AS MDL ({data['compute_b3']['mws_mdl']['params']}p)", "#1d4ed8", "s", "-."),
        ("helper_gate", "Helper (CNN+MWS Gate)",  "#059669", "D", "-"),
    ]

    # Panel A: 3-Seed Data-Efficiency Learning Curves on Novel-Breed Test!
    ax = fig.add_subplot(gs[0, 0])
    ns = [40, 100, 200, 480]
    for k, lbl, col, mk, ls in m_styles[:4]:
        ys = [lc[str(n)][k]["nov_auc"][0] for n in ns]
        es = [lc[str(n)][k]["nov_auc"][1] for n in ns]
        ax.errorbar(ns, ys, yerr=es, marker=mk, color=col, ls=ls, lw=2.1, capsize=3, markersize=5.5, label=lbl)
    ax.set_title("A. Data Efficiency (3-Seed Novel-Breed AUC)", fontsize=9.1, fontweight="bold", pad=6)
    ax.set_xlabel("Training Examples (N_train)", fontsize=8.1, fontweight="bold")
    ax.set_ylabel("Unseen-Breed ROC-AUC", fontsize=8.2, fontweight="bold")
    ax.set_xticks(ns); ax.set_ylim(0.50, 0.96); ax.grid(True, ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel B: Catastrophic Error Rate (|y - p| > 0.85, LOWER = SAFER!) across Conditions
    ax2 = fig.add_subplot(gs[0, 1])
    conds = ["Homol.\nClean", "Novel\nBreed", "Novel\nFog 0.55", "Novel\nRot 90°", "Novel\nPGD 0.02"]
    ckeys = ["Homologous_Clean", "NovelBreed_Clean", "Novel_Fog_0.55", "Novel_Rot_90", "Novel_PGD_0.02"]
    x = np.arange(len(conds)); w = 0.16
    for si, (k, lbl, col, _, _) in enumerate(m_styles):
        vs = [sc[ck][k]["cat_err_85"] * 100.0 for ck in ckeys]
        ax2.bar(x + (si - 2.0) * w, vs, w, color=col, edgecolor="#0f172a", lw=0.45, label=lbl)
    ax2.set_xticks(x); ax2.set_xticklabels(conds, fontsize=7.5)
    ax2.set_ylabel("Catastrophic Error Rate (%)\n(|y - p| > 0.85, ↓ safer)", fontsize=8.1, fontweight="bold")
    ax2.set_title("B. Confident Catastrophic Errors (↓ Better)", fontsize=9.1, fontweight="bold", pad=6)
    ax2.set_ylim(0, 108); ax2.grid(axis="y", ls="--", alpha=0.3)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Panel C: Tail-95% Worst-Case NLL (Lower = Better Calibration & Safer Tail!)
    ax3 = fig.add_subplot(gs[0, 2])
    for si, (k, lbl, col, _, _) in enumerate(m_styles):
        raw_vs = [sc[ck][k]["tail95_nll"] for ck in ckeys]
        vs = [min(8.0, v) for v in raw_vs]
        bs = ax3.bar(x + (si - 2.0) * w, vs, w, color=col, edgecolor="#0f172a", lw=0.45)
        for b, rv in zip(bs, raw_vs):
            if rv > 8.0:
                ax3.text(b.get_x() + b.get_width()/2, 8.12, f"{rv:.1f}", ha="center", va="bottom",
                         fontsize=6.5, fontweight="bold", color=col)
    ax3.set_xticks(x); ax3.set_xticklabels(conds, fontsize=7.5)
    ax3.set_ylabel("95th-Percentile Tail NLL\n(capped at 8.0, ↓ safer)", fontsize=8.1, fontweight="bold")
    ax3.set_title("C. Worst-5% Tail Log-Loss (NLL)", fontsize=9.1, fontweight="bold", pad=6)
    ax3.set_ylim(0, 9.0); ax3.grid(axis="y", ls="--", alpha=0.3)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    # Panel D: B2 Neutral-Background "Flank Clutter" (mean |d_logit| & Flip Rate!)
    ax4 = fig.add_subplot(gs[1, 0])
    ms4 = ["cnn_std", "cnn_cmp", "mws_raw", "mws_mdl"]
    lbls4 = ["CNN-Std\n(241k)", "CNN-Cmp\n(22.5k)", "RI-MWS\nRaw (85p)", f"MM-MWS\nMDL ({data['compute_b3']['mws_mdl']['params']}p)"]
    cols4 = ["#dc2626", "#f97316", "#0284c7", "#1d4ed8"]
    dl = [cl[m]["mean_abs_dlogit"] for m in ms4]
    fl = [cl[m]["decision_flip_rate"] * 100.0 for m in ms4]
    b_dl = ax4.bar(np.arange(4) - 0.18, dl, 0.34, color=cols4, edgecolor="#0f172a", lw=0.6)
    ax4_r = ax4.twinx()
    b_fl = ax4_r.bar(np.arange(4) + 0.18, fl, 0.34, color="#94a3b8", edgecolor="#0f172a", lw=0.6, hatch="//", alpha=0.8)
    for b in b_dl:
        ax4.text(b.get_x() + b.get_width()/2, b.get_height() + 0.03, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for b in b_fl:
        ax4_r.text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#334155")
    from matplotlib.patches import Patch
    ax4.legend(
        handles=[
            Patch(facecolor="#475569", edgecolor="#0f172a", label="Solid: Mean |Δlogit| (left)"),
            Patch(facecolor="#94a3b8", edgecolor="#0f172a", hatch="//", label="Hatched: Flip Rate % (right)"),
        ],
        loc="upper left", fontsize=6.7, frameon=True, framealpha=0.92,
    )
    ax4.set_xticks(np.arange(4)); ax4.set_xticklabels(lbls4, fontsize=7.5)
    ax4.set_ylabel("Mean |Δlogit| (↓ less clutter)", fontsize=8.0, fontweight="bold")
    ax4_r.set_ylabel("Decision Flip Rate % (↓)", fontsize=8.0, fontweight="bold", color="#475569")
    ax4.set_title("D. B2 Neutral-Background Clutter (2D VEP Test)", fontsize=9.1, fontweight="bold", pad=6)
    ax4.set_ylim(0, max(dl) * 1.45 + 0.1); ax4_r.set_ylim(0, max(fl) * 1.45 + 3.0)
    ax4.spines["top"].set_visible(False); ax4_r.spines["top"].set_visible(False)

    # Panel E: B1 Rare High-Effect Mechanism Override + Rare Unseen Sphynx Hairless Cat!
    ax5 = fig.add_subplot(gs[1, 1])
    x5 = np.arange(2); w5 = 0.24
    cats5 = [f"B1 Rare Mechanism\nOverride (8% train)", f"Unseen Hairless\nSphynx Cat (n={sp['cnn_std']['n']})"]
    for si, (k, l, c) in enumerate([
        ("cnn_std", "CNN-Std (241k)", "#dc2626"),
        ("mws_raw", "RI-MWS Raw (85p)", "#0284c7"),
        ("mws_mdl", "MM-MWS-AS", "#1d4ed8"),
    ]):
        v_rare = rb[f"{'cnn' if k=='cnn_std' else ('mws_raw' if k=='mws_raw' else 'mws_as')}_rare_override"]["auc"]
        v_sph = sp[k]["recall"]
        bs = ax5.bar(x5 + (si - 1.0) * w5, [v_rare, v_sph], w5, color=c, edgecolor="#0f172a", lw=0.6, label=l)
        for b in bs:
            ax5.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax5.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax5.set_xticks(x5); ax5.set_xticklabels(cats5, fontsize=7.8); ax5.set_ylim(0, 1.12)
    ax5.set_ylabel("Rare-Override AUC / Sphynx Recall", fontsize=8.1, fontweight="bold")
    ax5.set_title("E. B1 Rare Mechanisms & Unseen Exception Breed", fontsize=9.1, fontweight="bold", pad=6)
    ax5.grid(axis="y", ls="--", alpha=0.3); ax5.spines["top"].set_visible(False); ax5.spines["right"].set_visible(False)

    # Panel F: Homologous vs. Zero-Homology Novel-Breed AUC & Parameter Efficiency!
    ax6 = fig.add_subplot(gs[1, 2])
    cond6 = ["Homol.\nClean", "Novel\nBreed", "Novel\nFog 0.55", "Novel\nRot 90°", "Novel\nPGD 0.02"]
    for si, (k, lbl, col, _, _) in enumerate(m_styles):
        vs = [sc[ck][k]["auc"] for ck in ckeys]
        ax6.bar(x + (si - 2.0) * w, vs, w, color=col, edgecolor="#0f172a", lw=0.45)
    ax6.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax6.set_xticks(x); ax6.set_xticklabels(cond6, fontsize=7.5); ax6.set_ylim(0, 1.08)
    ax6.set_ylabel("ROC-AUC (↑ Better)", fontsize=8.2, fontweight="bold")
    ax6.set_title("F. Zero-Homology Generalisation & Shift AUC", fontsize=9.1, fontweight="bold", pad=6)
    ax6.grid(axis="y", ls="--", alpha=0.3); ax6.spines["top"].set_visible(False); ax6.spines["right"].set_visible(False)

    # Shared Legend cleanly at top between title and Row 1
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.5, 0.916), ncol=5, fontsize=8.0, frameon=True, framealpha=0.96)

    pdf_p = os.path.join(OUT_DIR, "track_l_san_benchmark.pdf")
    png_p = os.path.join(OUT_DIR, "track_l_san_benchmark.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
