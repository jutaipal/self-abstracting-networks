"""Track E — Fair Comparison & Gray-Box "Helper" Vision Adversarial Self-Abstractor:
  - Strict 3-way split on 128x128 grayscale Oxford-IIIT Pets:
      Train = 480 (240 cats + 240 dogs)
      Val   = 160 ( 80 cats +  80 dogs)   [ALL selection, C tuning, MDL pruning, alarm threshold]
      Test  = 240 (120 cats + 120 dogs)   [LOCKED — touched once for final evaluation]
  - Fair baselines (same grayscale input, early-stopped on Val):
      CNN-Standard (~241k params) & CNN-Compact (~19k params)
  - Iterative Whitening Loop (`Portfolio -> Falsify -> Compose -> MDL Prune`):
      iter_00: M0 (Unsupervised SIM(2) Autoseed) + Residual Hunter r_BB_0
      Audit:   M1 (Residual-Guided SIM(2) Autoseed on r_BB_0 saliency crops),
               M2 (Signed Radial Blobs / DoG), M3 (SO(2) Gabor Harmonics),
               M4 (Coarse Denoised Structure Tensor)
      iter_01: Composed surviving white-box mechanisms + Residual Hunter r_BB_1
      iter_02: Downward MDL-pruned compact white-box `f_white` + Residual Hunter r_BB_2
  - Evaluates BOTH standalone `f_white` AND two "Helper" architectures alongside `CNN-Standard`:
      Helper 1: Gray-Box Hybrid (calibrated logit blend of CNN + f_white)
      Helper 2: Unsupervised Disagreement Alarm `|p_CNN - p_white|` (OOD/Adversarial Detection AUROC
                + Fallback accuracy under Clean, Fog, Rotation OOD, Noise, CNN-PGD, Checker Jam, SimBA!)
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from sim2_autoseed import (
    discover_sim2_autoseed,
    precompute_rotated_pwm_bank,
    calibrate_sim2_thresholds,
    extract_sim2_features,
)
from run_track_d_sim2_robustness import (
    SmallPetCNN,
    batch_extract_sim2,
    predict_cnn,
    craft_pgd_attacks,
    apply_fog,
    apply_rotation,
    apply_noise,
    apply_checkerboard_jam,
    direct_simba_attack_autoseed,
)
from vision_asa import (
    CompactPetCNN,
    batch_extract_m234,
    discover_residual_guided_sim2_pwms,
    extract_m2_radial_blobs,
    extract_m3_gabor_texture,
    extract_m4_denoised_radial_structure,
    train_residual_hunter,
    predict_residual_logits,
)

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_e_results"
os.makedirs(OUT_DIR, exist_ok=True)


def load_oxford_3way(n_tr=240, n_val=80, n_te=120, size=128):
    tbl = pq.read_table(PET_PARQUET, columns=["image", "image_id", "label_cat_dog"])
    ids = tbl["image_id"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    img_col = tbl["image"].to_pylist()
    floppy = ("basset_hound", "beagle", "english_cocker_spaniel", "saint_bernard", "pug", "boxer",
              "newfoundland", "english_setter", "great_pyrenees", "havanese", "leonberger", "wheaten_terrier")
    cat_idxs = [i for i, d in enumerate(is_dog) if d == 0]
    dog_idxs = [i for i, (d, iid) in enumerate(zip(is_dog, ids)) if d == 1 and iid.lower().startswith(floppy)]
    rng = np.random.default_rng(2026)
    rng.shuffle(cat_idxs)
    rng.shuffle(dog_idxs)

    def decode(idx):
        im = Image.open(io.BytesIO(img_col[idx]["bytes"])).convert("L")
        w, h = im.size
        side = min(w, h)
        im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
        im = im.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

    def split_range(a, b):
        cs = [decode(i) for i in cat_idxs[a:b]]
        ds = [decode(i) for i in dog_idxs[a:b]]
        return cs + ds, np.array([1] * len(cs) + [0] * len(ds), dtype=np.int64)

    X_tr, y_tr = split_range(0, n_tr)
    X_val, y_val = split_range(n_tr, n_tr + n_val)
    X_te, y_te = split_range(n_tr + n_val, n_tr + n_val + n_te)
    return X_tr, y_tr, X_val, y_val, X_te, y_te


def train_cnn_earlystop(model_cls, X_tr, y_tr, X_val, y_val, epochs=40, bs=32, lr=1.2e-3, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_cls().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_t = torch.from_numpy(np.stack(X_tr)[:, None, :, :]).float()
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    Xv_t = torch.from_numpy(np.stack(X_val)[:, None, :, :]).float().to(device)
    yv_t = torch.from_numpy(y_val.astype(np.float32)).to(device)

    best_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    n = len(X_tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = X_t[idx].to(device), y_t[idx].to(device)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = float(F.binary_cross_entropy_with_logits(model(Xv_t), yv_t).item())
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return model, device, n_params


def fit_tuned_whitebox(X_tr, y_tr, X_val, y_val, Cs=(0.01, 0.03, 0.08, 0.2, 0.5, 1.0)):
    """Fit L2-regularized linear white-box head selecting C strictly by Validation NLL (proper scoring rule!)."""
    sc = StandardScaler().fit(X_tr)
    Ztr, Zval = sc.transform(X_tr), sc.transform(X_val)
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=1500).fit(Ztr, y_tr)
        pv = clf.predict_proba(Zval)[:, 1]
        nll = float(log_loss(y_val, np.clip(pv, 1e-6, 1 - 1e-6)))
        if best is None or nll < best[0]:
            best = (nll, C, sc, clf)
    nll, C, sc, clf = best
    lt_tr = clf.decision_function(sc.transform(X_tr))
    lt_val = clf.decision_function(sc.transform(X_val))
    pv = 1.0 / (1.0 + np.exp(-np.clip(lt_val, -20, 20)))
    auc = float(roc_auc_score(y_val, pv))
    acc = float(accuracy_score(y_val, pv >= 0.5))
    return dict(nll=nll, C=C, auc=auc, acc=acc, sc=sc, clf=clf, lt_tr=lt_tr, lt_val=lt_val, n_params=X_tr.shape[1] + 1)


def mdl_bits(n_params, n_val, val_nll):
    """Two-part BIC/MDL code length in bits: L(M) + L(D_val | M)."""
    L_M = 0.5 * n_params * math.log2(max(2, n_val))
    L_D = n_val * val_nll / math.log(2.0)
    return L_M + L_D, L_M, L_D


def mdl_prune_features(X_tr, y_tr, X_val, y_val):
    """Downward MDL compression pass: rank features via L1-regularized path on Train, then pick
    the smallest subset K minimizing two-part MDL bit-cost L(M) + L(D_val | M) on Validation!"""
    sc0 = StandardScaler().fit(X_tr)
    Ztr0 = sc0.transform(X_tr)
    # Use L1 logistic regression on Train only to get sparse importance ranking
    l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.25, max_iter=2000).fit(Ztr0, y_tr)
    w_abs = np.abs(l1.coef_[0])
    # Fallback tie-breaker with L2 weights
    l2 = LogisticRegression(C=0.1, max_iter=1000).fit(Ztr0, y_tr)
    score_f = w_abs + 0.05 * np.abs(l2.coef_[0])
    order = np.argsort(-score_f)

    d_tot = X_tr.shape[1]
    cands_k = sorted({k for k in [16, 24, 32, 48, 64, 80, 96, 128, 160, d_tot] if k <= d_tot})
    best_mdl = None
    best_sel = None
    best_fit = None
    for k in cands_k:
        idx = np.sort(order[:k])
        fit = fit_tuned_whitebox(X_tr[:, idx], y_tr, X_val[:, idx], y_val)
        tot_b, lm, ld = mdl_bits(k + 1, len(y_val), fit["nll"])
        if best_mdl is None or tot_b < best_mdl[0]:
            best_mdl = (tot_b, lm, ld, k)
            best_sel = idx
            best_fit = fit
    return best_sel, best_fit, best_mdl


def main():
    t0 = time.time()
    scales = (1.0, 1.414, 2.0, 2.828)
    print("\n================ TRACK E: FAIR VISION ADVERSARIAL SELF-ABSTRACTOR ================", flush=True)
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_oxford_3way(n_tr=240, n_val=80, n_te=120, size=128)
    print(f"  3-way split (128x128 grayscale): Train={len(X_tr)}, Val={len(X_val)}, Locked Test={len(X_te)} [{time.time()-t0:.1f}s]", flush=True)

    # 1. Train fair black-box baselines strictly on Train (early-stopped on Val)
    t1 = time.time()
    cnn_std, device, n_p_std = train_cnn_earlystop(SmallPetCNN, X_tr, y_tr, X_val, y_val, epochs=40, seed=42)
    cnn_cmp, _, n_p_cmp = train_cnn_earlystop(CompactPetCNN, X_tr, y_tr, X_val, y_val, epochs=40, seed=42)
    pv_std = predict_cnn(cnn_std, device, X_val)
    pv_cmp = predict_cnn(cnn_cmp, device, X_val)
    print(f"  [Black-Box Baselines on Val] CNN-Standard ({n_p_std:,}p): AUC={roc_auc_score(y_val, pv_std):.3f} NLL={log_loss(y_val, pv_std):.3f} | "
          f"CNN-Compact ({n_p_cmp:,}p): AUC={roc_auc_score(y_val, pv_cmp):.3f} NLL={log_loss(y_val, pv_cmp):.3f} [{time.time()-t1:.1f}s]", flush=True)

    scoreboard = []

    def eval_rbb(tag, fit_w, n_params_eff, active_mechs):
        rbb, _ = train_residual_hunter(X_tr, y_tr, fit_w["lt_tr"], X_val, y_val, fit_w["lt_val"], epochs=28, seed=77)
        rv_val = predict_residual_logits(rbb, device, X_val)
        p_comb = 1.0 / (1.0 + np.exp(-np.clip(fit_w["lt_val"] + rv_val, -20, 20)))
        auc_comb = float(roc_auc_score(y_val, p_comb))
        nll_comb = float(log_loss(y_val, np.clip(p_comb, 1e-6, 1 - 1e-6)))
        d_auc = auc_comb - fit_w["auc"]
        d_nll = fit_w["nll"] - nll_comb
        tot_b, lm, ld = mdl_bits(n_params_eff, len(y_val), fit_w["nll"])
        row = dict(
            iter_tag=tag, mechanisms=active_mechs, n_params=int(n_params_eff),
            val_auc=round(fit_w["auc"], 4), val_acc=round(fit_w["acc"], 4), val_nll=round(fit_w["nll"], 4),
            rbb_comb_auc=round(auc_comb, 4), rbb_delta_auc=round(d_auc, 4), rbb_delta_nll=round(d_nll, 4),
            mdl_total_bits=round(tot_b, 1), mdl_model_bits=round(lm, 1), mdl_data_bits=round(ld, 1),
        )
        scoreboard.append(row)
        print(f"  [{tag:20s}] params={n_params_eff:4d} | val_AUC={row['val_auc']:.4f} val_NLL={row['val_nll']:.4f} | "
              f"r_BB_delta_AUC={row['rbb_delta_auc']:+.4f} (comb={row['rbb_comb_auc']:.4f}) | MDL={row['mdl_total_bits']:.1f}b", flush=True)
        return rbb, row

    # ---------------- ITER 0: M0 (Unsupervised SIM(2) Autoseed baseline) ----------------
    t2 = time.time()
    unlab = X_tr[:40] + X_tr[240:280]
    disc0 = discover_sim2_autoseed(unlab, scales=scales, k=3, pwm_size=5, cell_px=3, edge_quantile=0.80,
                                   n_null=39, min_support=8, alpha=0.05, top_k_pwms=20, max_diverse_pwms=10, seed=42)
    pwms0 = disc0["visual_pwms"]
    bank0 = precompute_rotated_pwm_bank(pwms0, n_angles=8)
    calib0 = calibrate_sim2_thresholds(unlab[:24], bank0, scales=scales, edge_quantile=0.80, null_quantile=0.75, seed=51)
    _, Xtr_m0 = batch_extract_sim2(X_tr, bank0, calib0, scales=scales)
    _, Xval_m0 = batch_extract_sim2(X_val, bank0, calib0, scales=scales)
    fit0 = fit_tuned_whitebox(Xtr_m0, y_tr, Xval_m0, y_val)
    rbb0, _ = eval_rbb("iter_00_M0_AS", fit0, Xtr_m0.shape[1] + 1, "M0(SIM2_AS)")

    # ---------------- PORTFOLIO AUDIT ON VAL (M1, M2, M3, M4) ----------------
    print("\n--- Portfolio -> Falsify on Validation (using r_BB_0 saliency for M1!) ---", flush=True)
    # M1: Residual-Guided SIM(2) Autoseed using r_BB_0's spatial gradient saliency on TRAIN ONLY!
    pwms1, m1_info = discover_residual_guided_sim2_pwms(rbb0, device, X_tr, y_tr, fit0["lt_tr"], scales=(1.0, 1.414, 2.0), seed=99)
    print(f"  [M1 Residual-Guided Autoseed] cat_peaks={m1_info['cat_peaks']} dog_peaks={m1_info['dog_peaks']} -> {m1_info['n_pwms']} D4 PWMs", flush=True)
    bank1 = precompute_rotated_pwm_bank(pwms1, n_angles=8) if pwms1 else []
    calib1 = calibrate_sim2_thresholds(unlab[:24], bank1, scales=scales, edge_quantile=0.80, null_quantile=0.75, seed=61) if bank1 else []
    if bank1:
        _, Xtr_m1 = batch_extract_sim2(X_tr, bank1, calib1, scales=scales)
        _, Xval_m1 = batch_extract_sim2(X_val, bank1, calib1, scales=scales)
    else:
        Xtr_m1 = np.zeros((len(X_tr), 1), dtype=np.float32)
        Xval_m1 = np.zeros((len(X_val), 1), dtype=np.float32)

    Xtr_m2, Xtr_m3, Xtr_m4 = batch_extract_m234(X_tr)
    Xval_m2, Xval_m3, Xval_m4 = batch_extract_m234(X_val)

    portfolio = [
        ("M1_ResAutoseed", Xtr_m1, Xval_m1),
        ("M2_RadialBlobs", Xtr_m2, Xval_m2),
        ("M3_GaborSO2",    Xtr_m3, Xval_m3),
        ("M4_DenoisedStr", Xtr_m4, Xval_m4),
    ]
    surviving = [("M0_SIM2_AS", Xtr_m0, Xval_m0)]
    portfolio_log = []
    for name, Xtr_k, Xval_k in portfolio:
        fit_k = fit_tuned_whitebox(np.hstack([Xtr_m0, Xtr_k]), y_tr, np.hstack([Xval_m0, Xval_k]), y_val)
        d_nll = fit0["nll"] - fit_k["nll"]
        d_auc = fit_k["auc"] - fit0["auc"]
        passed = d_nll > 0.005  # Strict reversible validation gate!
        portfolio_log.append(dict(
            mechanism=name, dim=int(Xtr_k.shape[1]), val_auc=round(fit_k["auc"], 4),
            val_nll=round(fit_k["nll"], 4), delta_auc=round(d_auc, 4), delta_nll=round(d_nll, 4), accepted=bool(passed),
        ))
        print(f"  [Audit M0+{name:14s}] dim=+{Xtr_k.shape[1]:3d} | val_AUC={fit_k['auc']:.4f} ({d_auc:+.4f}) | "
              f"val_NLL={fit_k['nll']:.4f} (gain={d_nll:+.4f}) -> {'ACCEPT' if passed else 'DISCARD'}", flush=True)
        if passed:
            surviving.append((name, Xtr_k, Xval_k))

    # ---------------- ITER 1: COMPOSE SURVIVING MECHANISMS ----------------
    surv_names = [s[0] for s in surviving]
    Xtr_comp = np.hstack([s[1] for s in surviving])
    Xval_comp = np.hstack([s[2] for s in surviving])
    fit1 = fit_tuned_whitebox(Xtr_comp, y_tr, Xval_comp, y_val)
    rbb1, _ = eval_rbb("iter_01_composed", fit1, Xtr_comp.shape[1] + 1, "+".join(surv_names))

    # ---------------- ITER 2: DOWNWARD MDL PRUNING PASS ----------------
    sel_idx, fit2, mdl2 = mdl_prune_features(Xtr_comp, y_tr, Xval_comp, y_val)
    rbb2, _ = eval_rbb("iter_02_MDL_pruned", fit2, len(sel_idx) + 1, f"MDL({len(sel_idx)}/{Xtr_comp.shape[1]})")

    # Save WHITENING_SCOREBOARD_VISION.tsv
    tsv_p = os.path.join(OUT_DIR, "WHITENING_SCOREBOARD_VISION.tsv")
    cols = ["iter_tag", "mechanisms", "n_params", "val_auc", "val_acc", "val_nll",
            "rbb_comb_auc", "rbb_delta_auc", "rbb_delta_nll", "mdl_total_bits", "mdl_model_bits", "mdl_data_bits"]
    with open(tsv_p, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in scoreboard:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    print(f"  Saved {tsv_p}", flush=True)

    # ---------------- CALIBRATE HELPER MODES STRICTLY ON CLEAN VAL! ----------------
    # Helper 1: Gray-Box Hybrid (optimal convex blend weight w on clean Val NLL)
    lt_cnn_val = np.log(np.clip(pv_std, 1e-6, 1 - 1e-6) / np.clip(1 - pv_std, 1e-6, 1 - 1e-6))
    best_w, best_hnll = 0.5, 999.0
    for w_c in np.linspace(0.2, 0.8, 13):
        p_h = 1.0 / (1.0 + np.exp(-np.clip(w_c * lt_cnn_val + (1.0 - w_c) * fit2["lt_val"], -20, 20)))
        nl = float(log_loss(y_val, np.clip(p_h, 1e-6, 1 - 1e-6)))
        if nl < best_hnll:
            best_hnll = nl
            best_w = float(w_c)
    # Helper 2: Disagreement threshold tau_val = 90th percentile of |p_CNN - p_white| on clean Val!
    pw_val = 1.0 / (1.0 + np.exp(-np.clip(fit2["lt_val"], -20, 20)))
    disagree_val = np.abs(pv_std - pw_val)
    tau_dis = float(np.quantile(disagree_val, 0.90))
    print(f"  [Helper Calibration on Val] Gray-Box CNN weight={best_w:.2f} (val_NLL={best_hnll:.4f}) | "
          f"Disagreement alarm 90%-tile tau={tau_dis:.3f}", flush=True)

    # Helper to extract the exact surviving feature vector on any batch of images
    use_m1 = "M1_ResAutoseed" in surv_names
    use_m2 = "M2_RadialBlobs" in surv_names
    use_m3 = "M3_GaborSO2" in surv_names
    use_m4 = "M4_DenoisedStr" in surv_names

    def extract_white_batch(images):
        blocks = [batch_extract_sim2(images, bank0, calib0, scales=scales)[1]]
        if use_m1 and bank1:
            blocks.append(batch_extract_sim2(images, bank1, calib1, scales=scales)[1])
        if use_m2 or use_m3 or use_m4:
            x2, x3, x4 = batch_extract_m234(images)
            if use_m2: blocks.append(x2)
            if use_m3: blocks.append(x3)
            if use_m4: blocks.append(x4)
        X_full = np.hstack(blocks)
        return X_full[:, sel_idx]

    def predict_white_single(im):
        blocks = [extract_sim2_features(im, bank0, calib0, scales=scales)[1]]
        if use_m1 and bank1:
            blocks.append(extract_sim2_features(im, bank1, calib1, scales=scales)[1])
        if use_m2: blocks.append(extract_m2_radial_blobs(im))
        if use_m3: blocks.append(extract_m3_gabor_texture(im))
        if use_m4: blocks.append(extract_m4_denoised_radial_structure(im))
        x = np.concatenate(blocks)[sel_idx]
        return float(fit2["clf"].predict_proba(fit2["sc"].transform(x[None, :]))[0, 1])

    # ==============================================================================
    # LOCKED TEST EVALUATION (240 UNSEEN IMAGES ACROSS ALL 6 GAUNTLETS!)
    # ==============================================================================
    print("\n================ LOCKED TEST EVALUATION (n=240) ================", flush=True)
    clean_disagree = None

    def eval_locked(images, tag, is_clean=False):
        nonlocal clean_disagree
        Xw = extract_white_batch(images)
        lt_w = fit2["clf"].decision_function(fit2["sc"].transform(Xw))
        pw = 1.0 / (1.0 + np.exp(-np.clip(lt_w, -20, 20)))

        pc_std = predict_cnn(cnn_std, device, images)
        pc_cmp = predict_cnn(cnn_cmp, device, images)
        lt_std = np.log(np.clip(pc_std, 1e-6, 1 - 1e-6) / np.clip(1 - pc_std, 1e-6, 1 - 1e-6))

        # Helper 1: Gray-Box Hybrid (calibrated blend)
        p_gray = 1.0 / (1.0 + np.exp(-np.clip(best_w * lt_std + (1.0 - best_w) * lt_w, -20, 20)))
        # Helper 2: Disagreement-Gated Fallback (if |p_CNN - p_white| > tau_dis, fall back to f_white!)
        dis = np.abs(pc_std - pw)
        if is_clean:
            clean_disagree = dis.copy()
        p_gate = np.where(dis > tau_dis, pw, p_gray)
        flag_rate = float((dis > tau_dis).mean())
        ood_det_auc = float(roc_auc_score(
            np.concatenate([np.zeros(len(clean_disagree)), np.ones(len(dis))]),
            np.concatenate([clean_disagree, dis]),
        )) if (not is_clean and clean_disagree is not None) else 0.5

        out = dict(
            cnn_std=dict(auc=round(float(roc_auc_score(y_te, pc_std)), 3), acc=round(float(accuracy_score(y_te, pc_std >= 0.5)), 3)),
            cnn_cmp=dict(auc=round(float(roc_auc_score(y_te, pc_cmp)), 3), acc=round(float(accuracy_score(y_te, pc_cmp >= 0.5)), 3)),
            f_white=dict(auc=round(float(roc_auc_score(y_te, pw)), 3), acc=round(float(accuracy_score(y_te, pw >= 0.5)), 3)),
            gray_hybrid=dict(auc=round(float(roc_auc_score(y_te, p_gray)), 3), acc=round(float(accuracy_score(y_te, p_gray >= 0.5)), 3)),
            disagree_fallback=dict(auc=round(float(roc_auc_score(y_te, p_gate)), 3), acc=round(float(accuracy_score(y_te, p_gate >= 0.5)), 3)),
            alarm_flag_rate=round(flag_rate, 3),
            alarm_ood_det_auc=round(ood_det_auc, 3),
        )
        print(f"  [{tag:22s}] CNN-Std={out['cnn_std']['auc']:.3f} | CNN-Cmp={out['cnn_cmp']['auc']:.3f} | "
              f"f_white={out['f_white']['auc']:.3f} | Gray={out['gray_hybrid']['auc']:.3f} | "
              f"Gate={out['disagree_fallback']['auc']:.3f} | Alarm_Det={out['alarm_ood_det_auc']:.3f} (flag={flag_rate:.0%})", flush=True)
        return out

    locked = {}
    locked["clean"] = eval_locked(X_te, "Clean Upright", is_clean=True)

    locked["fog"] = {}
    for sev in [0.30, 0.55, 0.75, 0.88]:
        locked["fog"][str(sev)] = eval_locked(apply_fog(X_te, sev, seed=101 + int(sev * 100)), f"Fog sev={sev:.2f}")

    locked["rotation"] = {}
    for deg in [45, 90, 135, 180]:
        locked["rotation"][str(deg)] = eval_locked(apply_rotation(X_te, deg), f"Rotation {deg:3d} deg")

    locked["noise"] = {}
    for sig in [0.05, 0.10, 0.15, 0.22]:
        locked["noise"][str(sig)] = eval_locked(apply_noise(X_te, sig, seed=202 + int(sig * 100)), f"Gauss Noise s={sig:.2f}")

    locked["pgd_cnn"] = {}
    for eps in [0.02, 0.04, 0.08, 0.12]:
        locked["pgd_cnn"][str(eps)] = eval_locked(craft_pgd_attacks(cnn_std, device, X_te, y_te, eps=eps, steps=10), f"CNN PGD-10 eps={eps:.2f}")

    locked["checker_jam"] = {}
    for eps in [0.02, 0.04, 0.08, 0.12]:
        locked["checker_jam"][str(eps)] = eval_locked(apply_checkerboard_jam(X_te, eps=eps), f"Checker Jam eps={eps:.2f}")

    # Direct adaptive SimBA attack against f_white itself (40 balanced test images, 50 queries/img)
    sub_idx = list(range(20)) + list(range(120, 140))
    sub_imgs = [X_te[i] for i in sub_idx]
    sub_labs = y_te[sub_idx]
    locked["direct_simba_fwhite"] = {}
    for eps in [0.04, 0.08]:
        ts = time.time()
        c_a, adv_a, adv_acc = direct_simba_attack_autoseed(sub_imgs, sub_labs, predict_white_single, eps=eps, n_queries=50, seed=700 + int(eps * 100))
        locked["direct_simba_fwhite"][str(eps)] = dict(clean_sub_auc=round(c_a, 3), adv_auc=round(adv_a, 3), adv_acc=round(adv_acc, 3))
        print(f"  [Direct SimBA vs f_white eps={eps:.2f}] clean={c_a:.3f} -> adv_AUC={adv_a:.3f} (Acc={adv_acc:.3f}) [{time.time()-ts:.1f}s]", flush=True)

    full_out = dict(
        split=dict(train=len(X_tr), val=len(X_val), test=len(X_te)),
        params=dict(cnn_std=n_p_std, cnn_cmp=n_p_cmp, f_white=int(len(sel_idx) + 1)),
        helper_calib=dict(gray_cnn_weight=round(best_w, 3), disagree_tau_90=round(tau_dis, 3)),
        m1_info=m1_info,
        portfolio_audit=portfolio_log,
        scoreboard=scoreboard,
        locked_test=locked,
    )
    out_json = os.path.join(OUT_DIR, "track_e_vision_asa.json")
    with open(out_json, "w") as f:
        json.dump(full_out, f, indent=2)
    print(f"Saved {out_json}", flush=True)

    make_track_e_figure(full_out)


def make_track_e_figure(data):
    sb = data["scoreboard"]
    lt = data["locked_test"]
    fig = plt.figure(figsize=(14.6, 8.8), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track E: Fair Vision Adversarial Self-Abstractor — Whitening Trajectory & Gray-Box 'Helper' Robustness",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.975,
    )
    fig.text(
        0.5, 0.944,
        f"Oxford-IIIT Grayscale (480 Train / 160 Val / 240 Locked Test) · f_white ({data['params']['f_white']} params) vs. CNN-Compact ({data['params']['cnn_cmp']:,}p) & CNN-Std ({data['params']['cnn_std']:,}p)",
        ha="center", va="center", fontsize=8.4, color="#475569",
    )

    gs1 = fig.add_gridspec(1, 3, left=0.055, right=0.975, top=0.88, bottom=0.52, wspace=0.26)

    # Panel A: Whitening Ladder (Validation AUC & Residual r_BB Gap across Iterations!)
    ax = fig.add_subplot(gs1[0, 0])
    tags = ["Iter 0\n(SIM(2) AS)", "Iter 1\n(Composed)", "Iter 2\n(MDL Pruned)"]
    w_aucs = [r["val_auc"] for r in sb]
    rbb_aucs = [r["rbb_comb_auc"] for r in sb]
    x = np.arange(len(tags))
    w = 0.34
    b1 = ax.bar(x - w / 2, w_aucs, w, color="#1d4ed8", edgecolor="#0f172a", lw=0.7, label="White-Box f_white")
    b2 = ax.bar(x + w / 2, rbb_aucs, w, color="#f97316", edgecolor="#0f172a", lw=0.7, label="f_white + r_BB Hunter")
    for i, (bw, br) in enumerate(zip(b1, b2)):
        ax.text(bw.get_x() + bw.get_width() / 2, bw.get_height() + 0.015, f"{bw.get_height():.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1e3a8a")
        ax.text(br.get_x() + br.get_width() / 2, br.get_height() + 0.015, f"+{sb[i]['rbb_delta_auc']:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#9a3412")
    ax.set_xticks(x); ax.set_xticklabels(tags, fontsize=8.0)
    ax.set_ylim(0.45, 1.05)
    ax.set_ylabel("Validation ROC-AUC", fontsize=8.5, fontweight="bold")
    ax.set_title("A. Whitening Ladder (Shrinking r_BB Gap)", fontsize=9.3, fontweight="bold", pad=6)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel B: Dense Fog Curve (CNN-Std vs CNN-Cmp vs f_white vs Gray Hybrid vs Disagreement Fallback)
    styles = [
        ("cnn_std",           "CNN-Std (241k p)",       "#dc2626", "o", "-"),
        ("cnn_cmp",           f"CNN-Compact ({data['params']['cnn_cmp']/1000:.1f}k p)",    "#f97316", "v", "--"),
        ("f_white",           f"f_white ({data['params']['f_white']} p)", "#1d4ed8", "s", "-"),
        ("gray_hybrid",       "Helper: Gray Hybrid",    "#059669", "D", "-"),
        ("disagree_fallback", "Helper: Alarm Fallback", "#7c3aed", "*", "-."),
    ]
    ax2 = fig.add_subplot(gs1[0, 1])
    xs = [0.0, 0.30, 0.55, 0.75, 0.88]
    for key, lbl, col, mk, ls in styles:
        ys = [lt["clean"][key]["auc"]] + [lt["fog"][str(v)][key]["auc"] for v in xs[1:]]
        ax2.plot(xs, ys, marker=mk, color=col, ls=ls, lw=2.1, markersize=5.5, label=lbl)
    ax2.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax2.set_title("B. Dense Fog + Cloud Veil + Grain", fontsize=9.3, fontweight="bold", pad=6)
    ax2.set_xlabel("Fog Opacity Severity (f)", fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("Locked-Test ROC-AUC", fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0.35, 1.02)
    ax2.grid(True, ls="--", alpha=0.3)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Panel C: Unseen Rotation OOD
    ax3 = fig.add_subplot(gs1[0, 2])
    xs = [0, 45, 90, 135, 180]
    for key, lbl, col, mk, ls in styles:
        ys = [lt["clean"][key]["auc"]] + [lt["rotation"][str(v)][key]["auc"] for v in xs[1:]]
        ax3.plot(xs, ys, marker=mk, color=col, ls=ls, lw=2.1, markersize=5.5, label=lbl)
    ax3.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax3.set_title("C. Unseen Test Rotation (OOD)", fontsize=9.3, fontweight="bold", pad=6)
    ax3.set_xlabel("Test Rotation Angle (deg)", fontsize=8.2, fontweight="bold")
    ax3.set_xticks(xs)
    ax3.set_ylim(0.35, 1.02)
    ax3.grid(True, ls="--", alpha=0.3)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    # Shared Legend cleanly between rows
    hnd, lbls = ax2.get_legend_handles_labels()
    fig.legend(hnd, lbls, loc="upper center", bbox_to_anchor=(0.5, 0.455), ncol=5, fontsize=8.0, frameon=True, framealpha=0.95)

    # Bottom row: Panel D (CNN PGD-10 + Alarm Detection), Panel E (Checkerboard + Noise), Panel F (Overall Scorecard Bars)
    gs2 = fig.add_gridspec(1, 3, left=0.055, right=0.975, top=0.37, bottom=0.08, wspace=0.26)

    ax4 = fig.add_subplot(gs2[0, 0])
    xs = [0.0, 0.02, 0.04, 0.08, 0.12]
    for key, lbl, col, mk, ls in styles:
        ys = [lt["clean"][key]["auc"]] + [lt["pgd_cnn"][str(v)][key]["auc"] for v in xs[1:]]
        ax4.plot(xs, ys, marker=mk, color=col, ls=ls, lw=2.1, markersize=5.5)
    ax4.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax4.set_title("D. CNN White-Box PGD-10 (Helper Rescue!)", fontsize=9.3, fontweight="bold", pad=6)
    ax4.set_xlabel("Perturbation Budget ε (L∞)", fontsize=8.2, fontweight="bold")
    ax4.set_ylabel("Locked-Test ROC-AUC", fontsize=8.4, fontweight="bold")
    ax4.set_ylim(0.0, 1.02)
    ax4.grid(True, ls="--", alpha=0.3)
    ax4.spines["top"].set_visible(False); ax4.spines["right"].set_visible(False)

    ax5 = fig.add_subplot(gs2[0, 1])
    xs = [0.0, 0.02, 0.04, 0.08, 0.12]
    for key, lbl, col, mk, ls in styles:
        ys = [lt["clean"][key]["auc"]] + [lt["checker_jam"][str(v)][key]["auc"] for v in xs[1:]]
        ax5.plot(xs, ys, marker=mk, color=col, ls=ls, lw=2.1, markersize=5.5)
    ax5.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax5.set_title("E. Checkerboard High-Freq Jamming", fontsize=9.3, fontweight="bold", pad=6)
    ax5.set_xlabel("Perturbation Budget ε (L∞)", fontsize=8.2, fontweight="bold")
    ax5.set_ylim(0.35, 1.02)
    ax5.grid(True, ls="--", alpha=0.3)
    ax5.spines["top"].set_visible(False); ax5.spines["right"].set_visible(False)

    # Panel F: Unsupervised Disagreement Alarm |p_CNN - p_white| Detection AUROC!
    ax6 = fig.add_subplot(gs2[0, 2])
    alarm_cats = ["PGD\nε=0.02", "PGD\nε=0.04", "PGD\nε=0.08", "Checker\nε=0.08", "Fog\nf=0.88", "Rot\n90°"]
    alarm_vals = [
        lt["pgd_cnn"]["0.02"]["alarm_ood_det_auc"],
        lt["pgd_cnn"]["0.04"]["alarm_ood_det_auc"],
        lt["pgd_cnn"]["0.08"]["alarm_ood_det_auc"],
        lt["checker_jam"]["0.08"]["alarm_ood_det_auc"],
        lt["fog"]["0.88"]["alarm_ood_det_auc"],
        lt["rotation"]["90"]["alarm_ood_det_auc"],
    ]
    bs = ax6.bar(alarm_cats, alarm_vals, color="#7c3aed", edgecolor="#0f172a", lw=0.65, width=0.58)
    ax6.axhline(0.5, color="#dc2626", ls="--", lw=1.0)
    for b in bs:
        h = b.get_height()
        ax6.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax6.set_ylim(0.0, 1.12)
    ax6.set_ylabel("Alarm Detection AUROC", fontsize=8.4, fontweight="bold")
    ax6.set_title("F. Unsupervised |p_CNN - p_white| Alarm", fontsize=9.3, fontweight="bold", pad=6)
    ax6.tick_params(axis="x", labelsize=7.4)
    ax6.grid(axis="y", ls="--", alpha=0.3)
    ax6.spines["top"].set_visible(False); ax6.spines["right"].set_visible(False)

    pdf_p = os.path.join(OUT_DIR, "track_e_vision_asa.pdf")
    png_p = os.path.join(OUT_DIR, "track_e_vision_asa.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
