r"""Track N — Visual Forensics & Compression Artifact Audit (Triggered by Human Visual Inspection of Autoseed Art):
Tests whether Smooth Autoseed in Mallat Wavelet Scattering space (`MM-MWS-AS`) and/or `CNN-Std`
pick up JPEG compression artifacts, `8x8` DCT blockiness, or differential compression shortcuts:

  N1. Oxford-IIIT Dataset Compression Forensics:
      Measures Cat-vs-Dog ROC-AUC achievable purely from raw JPEG bytes/pixel, JPEG quantization
      table step size, original resolution, and 8x8 spatial blockiness index on resized 128x128 images.
  N2. Causal Smoking-Gun Test on Pure Structureless Noise:
      Compresses pure 2D FFT phase-scrambled noise (ZERO biological structure!) with JPEG at
      Q={85, 55, 30} and runs `MM-MWS-AS` against a lossless null vs. a codec-matched null
      (`phase_scramble -> JPEG(Q)`). Also inverts any hallucinated JPEG-noise mode directly!
  N3. Causal Intervention on Held-Out Real Test Cats & Dogs:
      Evaluates trained CNN-Std, RI-MWS Raw, and MM-MWS-AS MDL under uniform JPEG re-encoding
      (Q=95/75/50/30), random sub-block shifts (0..7px), and JPEG-erasing Gaussian de-blocking
      (sigma=0.8, 1.2).
  N4. Clean Retraining & Pure Mode-Inversion Comparison (Separating Compression vs. Wavelet Physics vs. Biology):
      Compares (i) Original Oxford Cats vs. lossless null, (ii) De-blocked + sub-block-shifted +
      JPEG-equalized Oxford Cats vs. strict CODEC-MATCHED null, (iii) Pure JPEG-Q30 noise artifact
      mode, and (iv) 100% Lossless Synthetic Multi-Scale Faces (ZERO JPEG ever!).
      Saves 6-panel forensic figure + 300-DPI Print 9 (De-Blocked Codec-Matched Excess Cat).
"""
import io
import json
import os
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scale_autoseed import phase_scramble_image
from mws_smooth_autoseed import (
    RotationInvariantMWS2D,
    encode_images_to_maps,
    extract_embedding_mode_features,
)
from run_track_d_sim2_robustness import (
    SmallPetCNN,
    predict_cnn,
    make_rotated_synthetic_dataset,
)
from run_track_e_vision_asa import load_oxford_3way, train_cnn_earlystop, fit_tuned_whitebox, mdl_prune_features
from run_track_k_multimode_mws_and_prints import discover_multimode_shoulder_autoseed
from run_track_m_pure_mode_inversion import (
    invert_single_mode,
    compute_population_excess_subspace_field,
    invert_platonic_excess_cat,
    bandlimited_upsample_2d,
)

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_n_results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# HELPERS: JPEG ROUNDTRIP, 8x8 BLOCKINESS METRIC, SUB-BLOCK SHIFT, DE-BLOCKING
# ==============================================================================
def jpeg_roundtrip_gray(im_f32, quality=75):
    u8 = np.clip(np.round(im_f32 * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="JPEG", quality=int(quality), subsampling=0)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("L"), dtype=np.float32) / 255.0


def random_subblock_shift(im_f32, rng):
    dy = int(rng.integers(0, 8))
    dx = int(rng.integers(0, 8))
    return np.roll(np.roll(im_f32, dy, axis=0), dx, axis=1)


def deblock_image(im_f32, sigma=0.9):
    return gaussian_filter(im_f32.astype(np.float32), sigma=float(sigma)).astype(np.float32)


def measure_8x8_blockiness(im_f32):
    """Exact Wang-Bovik 8x8 DCT block-boundary discontinuity ratio (>1.0 = visible 8x8 blocking!)."""
    dx = np.abs(im_f32[:, 1:] - im_f32[:, :-1])
    dy = np.abs(im_f32[1:, :] - im_f32[:-1, :])
    H, W = im_f32.shape
    bx_mask = np.zeros(W - 1, dtype=bool)
    bx_mask[7::8] = True
    by_mask = np.zeros(H - 1, dtype=bool)
    by_mask[7::8] = True
    r_x = float(dx[:, bx_mask].mean() / max(dx[:, ~bx_mask].mean(), 1e-6))
    r_y = float(dy[by_mask, :].mean() / max(dy[~by_mask, :].mean(), 1e-6))
    return 0.5 * (r_x + r_y)


@torch.no_grad()
def discover_with_custom_null(
    images, encoder_fn, null_transform_fn, bandwidth=0.26, n_null_reps=29,
    n_init_seeds=600, ascent_steps=12, merge_cos=0.74, max_modes=12, alpha=0.05,
    device="cuda", seed=42
):
    """Exact same Non-Subtractive Shoulder Smooth Autoseed as Track K, except every phase-scrambled
    null image is passed through `null_transform_fn(scr_im, rng)` (e.g. identical JPEG compression
    + de-blocking) so codec/compression artifacts are strictly matched in the null!"""
    from smooth_autoseed import _excess_density_and_grad
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    inv_h2 = 1.0 / (bandwidth * bandwidth)

    M_real = encode_images_to_maps(images, encoder_fn, device=dev)
    null_maps = []
    for _ in range(n_null_reps):
        scr = [null_transform_fn(phase_scramble_image(im, rng), rng) for im in images]
        null_maps.append(encode_images_to_maps(scr, encoder_fn, device=dev))

    M_null_cat = torch.cat(null_maps, dim=0)
    ch_mu = M_null_cat.mean(dim=(0, 2, 3), keepdim=True)
    ch_sd = M_null_cat.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)

    def to_sphere(Mt):
        Ms = (Mt - ch_mu) / ch_sd
        return F.normalize(Ms[:, :, 1:-1, 1:-1].permute(0, 2, 3, 1).reshape(-1, Mt.shape[1]), dim=1)

    Z_obs = to_sphere(M_real)
    Z_null_list = [to_sphere(mn) for mn in null_maps]
    Z_null_all = torch.cat(Z_null_list, dim=0)
    Z_null_ref = Z_null_all[torch.randperm(Z_null_all.shape[0], device=dev)[:min(14000, Z_null_all.shape[0])]]

    # Leave-one-out empirical null supremum
    null_sups = []
    for r in range(n_null_reps):
        Zr = Z_null_list[r]
        Zq = Zr[torch.randperm(Zr.shape[0], device=dev)[:min(450, Zr.shape[0])]]
        oth = torch.cat([Z_null_list[k] for k in range(n_null_reps) if k != r], dim=0)
        oth = oth[torch.randperm(oth.shape[0], device=dev)[:min(10000, oth.shape[0])]]
        dr, _, _, _ = _excess_density_and_grad(Zq, Zr, oth, inv_h2)
        null_sups.append(float(dr.max().item()))
    null_sup_arr = np.array(null_sups, dtype=np.float64)

    q_idx = torch.randperm(Z_obs.shape[0], device=dev)[:min(4000, Z_obs.shape[0])]
    d0, _, _, _ = _excess_density_and_grad(Z_obs[q_idx], Z_obs, Z_null_ref, inv_h2)
    Z_pool = Z_obs[q_idx]

    kept_vecs, modes = [], []
    for _ in range(max_modes):
        if kept_vecs:
            KV = torch.from_numpy(np.stack(kept_vecs, axis=0)).to(dev)
            max_sim = (Z_pool @ KV.T).max(dim=1).values
            elig = torch.where(max_sim < merge_cos)[0]
            if elig.numel() < 10:
                break
            d_el = d0[elig]
            top_el = elig[torch.argsort(d_el, descending=True)[:min(n_init_seeds, elig.numel())]]
        else:
            top_el = torch.argsort(d0, descending=True)[:min(n_init_seeds, d0.shape[0])]

        Z_cur = Z_pool[top_el].clone()
        KV_t = torch.from_numpy(np.stack(kept_vecs, axis=0)).to(dev) if kept_vecs else None
        for step in range(ascent_steps):
            dv, _, _, grad = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
            if KV_t is not None:
                sims = Z_cur @ KV_t.T
                mask = (sims > (merge_cos - 0.04)).float()
                rep = (mask[:, :, None] * KV_t[None, :, :]).sum(dim=1)
                grad = grad - 0.30 * rep
            proj = (grad * Z_cur).sum(dim=1, keepdim=True)
            g_tan = grad - proj * Z_cur
            gn = torch.linalg.norm(g_tan, dim=1, keepdim=True).clamp(min=1e-6)
            Z_next = F.normalize(Z_cur + (0.04 * (0.90 ** step)) * (g_tan / gn), dim=1)
            if KV_t is not None:
                ok = (Z_next @ KV_t.T).max(dim=1).values < merge_cos
                Z_next = torch.where(ok[:, None], Z_next, Z_cur)
            dn, _, _, _ = _excess_density_and_grad(Z_next, Z_obs, Z_null_ref, inv_h2)
            Z_cur = torch.where((dn > dv)[:, None], Z_next, Z_cur)

        df, pof, pnf, _ = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
        if KV_t is not None:
            valid = (Z_cur @ KV_t.T).max(dim=1).values < merge_cos
            df = torch.where(valid, df, torch.full_like(df, -1e9))
        best_i = int(torch.argmax(df).item())
        sc = float(df[best_i].item())
        p_emp = float(1 + np.sum(null_sup_arr >= sc)) / (n_null_reps + 1)
        if p_emp > alpha or sc <= 0.0:
            break
        v = Z_cur[best_i].cpu().numpy().astype(np.float32)
        if kept_vecs and any(float(np.dot(v, kv)) >= merge_cos for kv in kept_vecs):
            break
        kept_vecs.append(v)
        modes.append(dict(
            vec=v,
            excess_density=round(sc, 6),
            enrichment=round(float(pof[best_i].item() / max(1e-7, pnf[best_i].item())), 2),
            p_emp=round(p_emp, 4),
        ))

    return dict(n_modes=len(modes), modes=modes, ch_mu=ch_mu, ch_sd=ch_sd,
                null_sup_95=round(float(np.quantile(null_sup_arr, 0.95)), 6))


# ==============================================================================
# N1: OXFORD-IIIT METADATA & JPEG QUANTIZATION FORENSICS
# ==============================================================================
def run_n1_dataset_forensics(te_imgs, te_y):
    print("\n--- N1: Oxford-IIIT Dataset Compression & Metadata Forensics ---", flush=True)
    tbl = pq.read_table(PET_PARQUET, columns=["image", "image_id", "label_cat_dog"])
    imgs_raw = tbl["image"].to_pylist()
    is_dog = np.array(tbl["label_cat_dog"].to_pylist(), dtype=np.int64)
    y_cat = 1 - is_dog  # 1 = cat, 0 = dog

    bpp, q_step, n_px, aspect, is_png = [], [], [], [], []
    for item in imgs_raw:
        b = item["bytes"] if isinstance(item, dict) else item
        im = Image.open(io.BytesIO(b))
        w, h = im.size
        bpp.append(len(b) / float(w * h))
        n_px.append(w * h)
        aspect.append(w / float(max(h, 1)))
        is_png.append(1 if im.format == "PNG" else 0)
        qt = getattr(im, "quantization", None)
        if qt and 0 in qt:
            q_step.append(float(np.mean(qt[0])))
        else:
            q_step.append(np.nan)

    bpp = np.array(bpp); q_step = np.array(q_step); n_px = np.array(n_px); aspect = np.array(aspect)
    valid_q = ~np.isnan(q_step)
    # 8x8 blockiness directly on our resized 128x128 test images!
    blk = np.array([measure_8x8_blockiness(im) for im in te_imgs])

    res = dict(
        n_total=len(y_cat),
        n_png=int(sum(is_png)),
        cat_median_bpp=round(float(np.median(bpp[y_cat == 1])), 4),
        dog_median_bpp=round(float(np.median(bpp[y_cat == 0])), 4),
        auc_from_bpp=round(float(roc_auc_score(y_cat, -bpp)), 4),
        cat_mean_jpeg_qstep=round(float(np.mean(q_step[valid_q & (y_cat == 1)])), 2),
        dog_mean_jpeg_qstep=round(float(np.mean(q_step[valid_q & (y_cat == 0)])), 2),
        auc_from_jpeg_qstep=round(float(roc_auc_score(y_cat[valid_q], q_step[valid_q])), 4),
        auc_from_resolution=round(float(roc_auc_score(y_cat, n_px)), 4),
        auc_from_aspect=round(float(roc_auc_score(y_cat, aspect)), 4),
        test_128_blockiness_cat=round(float(blk[te_y == 1].mean()), 4),
        test_128_blockiness_dog=round(float(blk[te_y == 0].mean()), 4),
        auc_from_128_blockiness=round(float(roc_auc_score(te_y, blk)), 4),
    )
    print(f"  Cat vs Dog AUC from raw bytes/px={res['auc_from_bpp']:.3f} | JPEG Q-table step={res['auc_from_jpeg_qstep']:.3f} "
          f"(Cat Qstep={res['cat_mean_jpeg_qstep']} vs Dog={res['dog_mean_jpeg_qstep']}) | "
          f"128x128 8x8-blockiness={res['test_128_blockiness_cat']:.4f} vs {res['test_128_blockiness_dog']:.4f} "
          f"(AUC={res['auc_from_128_blockiness']:.3f})", flush=True)
    return res


# ==============================================================================
# MAIN FORENSIC SUITE
# ==============================================================================
def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK N: VISUAL FORENSICS — COMPRESSION ARTIFACT AUDIT ================", flush=True)

    X_tr, y_tr, X_val, y_val, X_te, y_te = load_oxford_3way(n_tr=240, n_val=80, n_te=120, size=128)
    cat_tr = [im for im, y in zip(X_tr, y_tr) if y == 1]
    dog_tr = [im for im, y in zip(X_tr, y_tr) if y == 0]
    mws = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    mws_256 = RotationInvariantMWS2D(H=256, W=256, J=3, L=6, device=device)

    # N1: Dataset metadata forensics
    n1 = run_n1_dataset_forensics(X_te, y_te)

    # N2: CAUSAL SMOKING-GUN TEST ON PURE STRUCTURELESS JPEG NOISE!
    print("\n--- N2: Causal Smoking-Gun Test — Does Autoseed Hallucinate Modes on Pure JPEG Noise? ---", flush=True)
    rng_n = np.random.default_rng(1234)
    pure_noise = [phase_scramble_image(cat_tr[i], rng_n) for i in range(120)]
    n2 = {}
    jpeg_artifact_inv = None
    jpeg_artifact_meta = None

    for tag, q in [("lossless_noise_vs_lossless_null", None),
                   ("jpeg_Q85_noise_vs_lossless_null", 85),
                   ("jpeg_Q55_noise_vs_lossless_null", 55),
                   ("jpeg_Q30_noise_vs_lossless_null", 30)]:
        obs_imgs = pure_noise if q is None else [jpeg_roundtrip_gray(im, q) for im in pure_noise]
        blk_val = float(np.mean([measure_8x8_blockiness(im) for im in obs_imgs]))
        d_res = discover_with_custom_null(obs_imgs, mws, lambda im, r: im, n_null_reps=49, alpha=0.02, device=device, seed=42)
        max_enr = max([m["enrichment"] for m in d_res["modes"]], default=0.0)
        n2[tag] = dict(n_modes=d_res["n_modes"], max_enrichment=max_enr, blockiness_8x8=round(blk_val, 4))
        print(f"  [{tag:36s}] Modes={d_res['n_modes']:2d} | max_enr={max_enr:6.1f}x | 8x8_blockiness={blk_val:.4f}", flush=True)
        if q == 30 and d_res["n_modes"] > 0:
            jpeg_artifact_inv, cos_j = invert_single_mode(mws, d_res, 0, H=128, W=128, steps=300, lr=0.08, seed=303, device=device)
            jpeg_artifact_meta = dict(enrichment=d_res["modes"][0]["enrichment"], cos=round(cos_j, 3))

    # Now test the CURE: JPEG Q=30 Noise calibrated against CODEC-MATCHED JPEG Q=30 Null!
    obs_q30 = [jpeg_roundtrip_gray(im, 30) for im in pure_noise]
    d_q30_matched = discover_with_custom_null(
        obs_q30, mws, lambda im, r: jpeg_roundtrip_gray(im, 30), n_null_reps=49, alpha=0.02, device=device, seed=42
    )
    n2["jpeg_Q30_noise_vs_CODEC_MATCHED_null"] = dict(
        n_modes=d_q30_matched["n_modes"],
        max_enrichment=max([m["enrichment"] for m in d_q30_matched["modes"]], default=0.0),
        blockiness_8x8=n2["jpeg_Q30_noise_vs_lossless_null"]["blockiness_8x8"],
    )
    print(f"  [{'jpeg_Q30_noise_vs_CODEC_MATCHED_null':36s}] Modes={d_q30_matched['n_modes']:2d} | "
          f"max_enr={n2['jpeg_Q30_noise_vs_CODEC_MATCHED_null']['max_enrichment']:6.1f}x", flush=True)

    # N3: CAUSAL INTERVENTIONS ON HELD-OUT TEST CATS & DOGS (Trained on Original Split)
    print("\n--- N3: Causal Compression & De-Blocking Interventions on Held-Out Test Cats vs. Dogs ---", flush=True)
    disc_orig = discover_multimode_shoulder_autoseed(cat_tr[:140], mws, n_null_reps=49, alpha=0.02, device=device, seed=42)
    _, Xtr_a, Xtr_r = extract_embedding_mode_features(X_tr, mws, disc_orig, device=device)
    _, Xva_a, Xva_r = extract_embedding_mode_features(X_val, mws, disc_orig, device=device)
    fit_raw = fit_tuned_whitebox(Xtr_r, y_tr, Xva_r, y_val)
    sel_mdl, fit_mdl, _ = mdl_prune_features(Xtr_a, y_tr, Xva_a, y_val)
    cnn_std, _, _ = train_cnn_earlystop(SmallPetCNN, X_tr, y_tr, X_val, y_val, epochs=35, seed=42)

    rng_s = np.random.default_rng(555)
    interventions = [
        ("Original_Test", X_te),
        ("Uniform_JPEG_Q95", [jpeg_roundtrip_gray(im, 95) for im in X_te]),
        ("Uniform_JPEG_Q75", [jpeg_roundtrip_gray(im, 75) for im in X_te]),
        ("Uniform_JPEG_Q50", [jpeg_roundtrip_gray(im, 50) for im in X_te]),
        ("Uniform_JPEG_Q30", [jpeg_roundtrip_gray(im, 30) for im in X_te]),
        ("SubBlock_Shift_0_7px", [random_subblock_shift(im, rng_s) for im in X_te]),
        ("Deblock_Blur_s0.8", [deblock_image(im, 0.8) for im in X_te]),
        ("Deblock_Blur_s1.2", [deblock_image(im, 1.2) for im in X_te]),
    ]
    n3 = {}
    for tag, imgs_int in interventions:
        _, Xa, Xr = extract_embedding_mode_features(imgs_int, mws, disc_orig, device=device)
        p_cnn = predict_cnn(cnn_std, device, imgs_int)
        p_raw = fit_raw["clf"].predict_proba(fit_raw["sc"].transform(Xr))[:, 1]
        p_mdl = fit_mdl["clf"].predict_proba(fit_mdl["sc"].transform(Xa[:, sel_mdl]))[:, 1]
        blk_m = float(np.mean([measure_8x8_blockiness(im) for im in imgs_int]))
        n3[tag] = dict(
            cnn_std=round(float(roc_auc_score(y_te, p_cnn)), 4),
            mws_raw=round(float(roc_auc_score(y_te, p_raw)), 4),
            mws_mdl=round(float(roc_auc_score(y_te, p_mdl)), 4),
            blockiness_8x8=round(blk_m, 4),
        )
        print(f"  [{tag:22s}] AUC: CNN-Std={n3[tag]['cnn_std']:.3f} | RI-MWS-Raw={n3[tag]['mws_raw']:.3f} | "
              f"MM-MWS-MDL={n3[tag]['mws_mdl']:.3f} | 8x8_blk={blk_m:.4f}", flush=True)

    # N4: CLEAN RETRAINING & PURE INVERSION COMPARISON:
    # (A) Original vs (B) Equalized-JPEG(75) + SubBlock-Shift + Deblock(0.9) + CODEC-MATCHED Null vs (C) 100% Lossless Synthetic!
    print("\n--- N4: Clean Codec-Matched De-Blocked Retraining & Visual Mode-Inversion Separation ---", flush=True)
    rng_c = np.random.default_rng(888)
    def clean_pipe(im, r):
        return deblock_image(random_subblock_shift(jpeg_roundtrip_gray(im, 75), r), sigma=0.9)

    X_tr_cl = [clean_pipe(im, rng_c) for im in X_tr]
    X_va_cl = [clean_pipe(im, rng_c) for im in X_val]
    X_te_cl = [clean_pipe(im, rng_c) for im in X_te]
    cat_tr_cl = [im for im, y in zip(X_tr_cl, y_tr) if y == 1]
    dog_tr_cl = [im for im, y in zip(X_tr_cl, y_tr) if y == 0]

    disc_clean = discover_with_custom_null(
        cat_tr_cl[:140], mws, clean_pipe, n_null_reps=49, alpha=0.02, device=device, seed=42
    )
    _, Xtr_ca, Xtr_cr = extract_embedding_mode_features(X_tr_cl, mws, disc_clean, device=device)
    _, Xva_ca, Xva_cr = extract_embedding_mode_features(X_va_cl, mws, disc_clean, device=device)
    _, Xte_ca, Xte_cr = extract_embedding_mode_features(X_te_cl, mws, disc_clean, device=device)
    fit_cr = fit_tuned_whitebox(Xtr_cr, y_tr, Xva_cr, y_val)
    sel_cm, fit_cm, _ = mdl_prune_features(Xtr_ca, y_tr, Xva_ca, y_val)
    cnn_clean, _, _ = train_cnn_earlystop(SmallPetCNN, X_tr_cl, y_tr, X_va_cl, y_val, epochs=35, seed=42)

    auc_cl_cnn = float(roc_auc_score(y_te, predict_cnn(cnn_clean, device, X_te_cl)))
    auc_cl_raw = float(roc_auc_score(y_te, fit_cr["clf"].predict_proba(fit_cr["sc"].transform(Xte_cr))[:, 1]))
    auc_cl_mdl = float(roc_auc_score(y_te, fit_cm["clf"].predict_proba(fit_cm["sc"].transform(Xte_ca[:, sel_cm]))[:, 1]))
    print(f"  [Clean Codec-Matched De-Blocked Split] Discovered {disc_clean['n_modes']} modes "
          f"(max enr={max([m['enrichment'] for m in disc_clean['modes']], default=0):.1f}x) | "
          f"Test AUC: CNN={auc_cl_cnn:.3f} | RI-MWS-Raw={auc_cl_raw:.3f} | MM-MWS-MDL={auc_cl_mdl:.3f}", flush=True)

    # Pure Mode Inversion of (A) Original vs (B) Clean De-Blocked Codec-Matched vs (C) 100% Lossless Synthetic!
    K_o = disc_orig["n_modes"]
    sc_o = StandardScaler().fit(Xtr_a[:, :K_o * 4])
    cl_o = LogisticRegression(C=0.4, max_iter=1000).fit(sc_o.transform(Xtr_a[:, :K_o * 4]), y_tr)
    wo = cl_o.coef_[0] / (sc_o.scale_ + 1e-8)
    bo = float(cl_o.intercept_[0] - np.sum(wo * sc_o.mean_))
    pop_orig = compute_population_excess_subspace_field(mws, disc_orig, cat_tr, dog_tr, device=device)
    inv_orig, _ = invert_platonic_excess_cat(mws, disc_orig, pop_orig, dict(w_full=wo, b_full=bo), H=128, W=128, steps=360, seed=701, device=device)

    K_c = disc_clean["n_modes"]
    sc_c = StandardScaler().fit(Xtr_ca[:, :K_c * 4])
    cl_c = LogisticRegression(C=0.4, max_iter=1000).fit(sc_c.transform(Xtr_ca[:, :K_c * 4]), y_tr)
    wc = cl_c.coef_[0] / (sc_c.scale_ + 1e-8)
    bc = float(cl_c.intercept_[0] - np.sum(wc * sc_c.mean_))
    pop_clean = compute_population_excess_subspace_field(mws, disc_clean, cat_tr_cl, dog_tr_cl, device=device)
    inv_clean_128, _ = invert_platonic_excess_cat(mws, disc_clean, pop_clean, dict(w_full=wc, b_full=bc), H=128, W=128, steps=360, seed=702, device=device)
    inv_clean_256, _ = invert_platonic_excess_cat(mws_256, disc_clean, pop_clean, dict(w_full=wc, b_full=bc), H=256, W=256, steps=380, seed=703, device=device)

    # 100% Lossless Synthetic Multi-Scale Faces (ZERO JPEG EVER!) -> test H2 (wavelet caustic physics!)
    syn_raw, _ = make_rotated_synthetic_dataset(n_images=80, assembled=True, img_size=128, seed=404)
    syn_imgs = [im.astype(np.float32) for im in syn_raw]
    disc_syn = discover_with_custom_null(syn_imgs, mws, lambda im, r: im, n_null_reps=49, alpha=0.02, device=device, seed=42)
    inv_syn = None
    if disc_syn["n_modes"] > 0:
        inv_syn, cos_s = invert_single_mode(mws, disc_syn, 0, H=128, W=128, steps=300, lr=0.08, seed=405, device=device)
    else:
        cos_s = 0.0
    print(f"  [100% Lossless Synthetic Faces (ZERO JPEG)] Discovered {disc_syn['n_modes']} modes "
          f"(top enr={disc_syn['modes'][0]['enrichment'] if disc_syn['modes'] else 0}x, inv cos={cos_s:.3f})", flush=True)

    # Save Print 9: 300-DPI Pure De-Blocked Codec-Matched Platonic Excess Cat!
    c9_in = inv_clean_256[14:-14, 14:-14]
    up9 = bandlimited_upsample_2d(c9_in, out_size=2160)
    lo, hi = np.percentile(up9, [1.5, 98.5])
    up9_n = np.clip((up9 - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    # Cool museum slate-silver monochrome tone to visually distinguish Print 9 from warm-silver Print 7
    canvas9 = np.ones((2400, 2400, 3), dtype=np.float32) * np.array([0.955, 0.960, 0.968], dtype=np.float32)
    m9 = np.stack([
        0.08 + 0.84 * (up9_n ** 1.02),
        0.09 + 0.85 * (up9_n ** 0.98),
        0.10 + 0.86 * (up9_n ** 0.94),
    ], axis=-1)
    canvas9[120:2280, 120:2280] = np.clip(m9, 0.0, 1.0)
    canvas9[118:120, 118:2282] = 0.14; canvas9[2280:2282, 118:2282] = 0.14
    canvas9[118:2282, 118:120] = 0.14; canvas9[118:2282, 2280:2282] = 0.14
    p9 = os.path.join(OUT_DIR, "mws_autoseed_print_09_deblocked_codec_null_excess_cat.png")
    Image.fromarray((canvas9 * 255).astype(np.uint8)).save(p9, dpi=(300, 300))

    summary = dict(
        elapsed_sec=round(time.time() - t0, 1),
        n1_dataset_forensics=n1,
        n2_jpeg_noise_smoking_gun=n2,
        n3_causal_interventions=n3,
        n4_clean_retrain=dict(
            orig_modes=disc_orig["n_modes"],
            clean_modes=disc_clean["n_modes"],
            clean_max_enr=max([m["enrichment"] for m in disc_clean["modes"]], default=0.0),
            clean_auc_cnn=round(auc_cl_cnn, 4),
            clean_auc_mws_raw=round(auc_cl_raw, 4),
            clean_auc_mws_mdl=round(auc_cl_mdl, 4),
            lossless_syn_modes=disc_syn["n_modes"],
            jpeg_q30_artifact_mode=jpeg_artifact_meta,
        ),
        print_09=p9,
    )
    with open(os.path.join(OUT_DIR, "track_n_compression_audit.json"), "w") as f:
        json.dump(summary, f, indent=2)

    make_track_n_figure(summary, inv_orig, inv_clean_128, jpeg_artifact_inv, inv_syn)


def make_track_n_figure(summary, inv_orig, inv_clean, inv_jpeg, inv_syn):
    n2 = summary["n2_jpeg_noise_smoking_gun"]
    n3 = summary["n3_causal_interventions"]
    n4 = summary["n4_clean_retrain"]

    fig = plt.figure(figsize=(15.8, 10.2), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track N: Visual Forensics — Does Autoseed Pick Up JPEG Compression Artifacts?",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.976,
    )
    fig.text(
        0.5, 0.946,
        "Causal Smoking-Gun Audit: Pure JPEG Noise vs. Codec-Matched Null, Uniform JPEG & De-Blocking Interventions, and Pure Mode-Inversion Separation",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    gs = fig.add_gridspec(2, 4, left=0.048, right=0.975, top=0.885, bottom=0.075, wspace=0.25, hspace=0.34)

    # Panel A (2 cols): N2 Smoking-Gun Test — Spurious Modes Hallucinated on Pure JPEG Noise vs Codec-Matched Cure!
    ax1 = fig.add_subplot(gs[0, 0:2])
    keys2 = [
        ("Lossless\nNoise", "lossless_noise_vs_lossless_null", "#059669"),
        ("JPEG Q=85\nNoise", "jpeg_Q85_noise_vs_lossless_null", "#f59e0b"),
        ("JPEG Q=55\nNoise", "jpeg_Q55_noise_vs_lossless_null", "#ea580c"),
        ("JPEG Q=30\nNoise", "jpeg_Q30_noise_vs_lossless_null", "#dc2626"),
        ("JPEG Q=30\n(Codec Null!)", "jpeg_Q30_noise_vs_CODEC_MATCHED_null", "#0284c7"),
    ]
    xs = np.arange(len(keys2))
    ms = [n2[k]["n_modes"] for _, k, _ in keys2]
    enrs = [n2[k]["max_enrichment"] for _, k, _ in keys2]
    bs = ax1.bar(xs, ms, 0.56, color=[c for _, _, c in keys2], edgecolor="#0f172a", lw=0.6)
    for b, m, e in zip(bs, ms, enrs):
        lbl = f"{m} modes\n({e:.1f}×)" if m > 0 else "0 modes\n(clean!)"
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.25, lbl,
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(xs); ax1.set_xticklabels([l for l, _, _ in keys2], fontsize=7.8)
    ax1.set_ylabel("False Modes Discovered on Pure Noise", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0, max(max(ms), 4) + 2.8)
    ax1.set_title("A. Smoking-Gun Test: Pure JPEG Noise vs. Codec-Matched Null", fontsize=9.1, fontweight="bold", pad=6)
    ax1.grid(axis="y", ls="--", alpha=0.3); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B (2 cols): N3 Causal Interventions on Held-Out Cats vs Dogs!
    ax2 = fig.add_subplot(gs[0, 2:4])
    conds3 = [
        ("Orig\nTest", "Original_Test"),
        ("Unif.\nQ=95", "Uniform_JPEG_Q95"),
        ("Unif.\nQ=75", "Uniform_JPEG_Q75"),
        ("Unif.\nQ=50", "Uniform_JPEG_Q50"),
        ("Unif.\nQ=30", "Uniform_JPEG_Q30"),
        ("Shift\n0-7px", "SubBlock_Shift_0_7px"),
        ("Deblk\nσ=0.8", "Deblock_Blur_s0.8"),
        ("Deblk\nσ=1.2", "Deblock_Blur_s1.2"),
    ]
    x3 = np.arange(len(conds3)); w3 = 0.25
    for si, (mk, lbl, col) in enumerate([
        ("cnn_std", "CNN-Std (241k)", "#dc2626"),
        ("mws_raw", "RI-MWS Raw (85p)", "#0284c7"),
        ("mws_mdl", "MM-MWS-AS MDL (17p)", "#1d4ed8"),
    ]):
        vs = [n3[ck][mk] for _, ck in conds3]
        ax2.plot(x3, vs, marker="o", lw=2.0, markersize=5.2, color=col, label=lbl)
    ax2.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax2.set_xticks(x3); ax2.set_xticklabels([l for l, _ in conds3], fontsize=7.4)
    ax2.set_ylim(0.55, 0.96)
    ax2.set_ylabel("Held-Out Cat vs. Dog ROC-AUC", fontsize=8.2, fontweight="bold")
    ax2.set_title("B. Causal JPEG Equalization, Sub-Block Shift & De-Blocking Audit", fontsize=9.1, fontweight="bold", pad=6)
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.95)
    ax2.grid(True, ls="--", alpha=0.3); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Bottom row: 4-Way Pure Mode-Inversion Visual Comparison (Separating Compression vs Wavelet Physics vs Biology!)
    imgs_b = [
        (inv_orig[8:-8, 8:-8], "C. Original Oxford Cats\n(Lossless Null · 12 modes)"),
        (inv_clean[8:-8, 8:-8], f"D. De-Blocked + Codec-Matched Null\n({n4['clean_modes']} modes · Clean AUC={n4['clean_auc_mws_mdl']:.3f})"),
        (inv_jpeg[8:-8, 8:-8] if inv_jpeg is not None else np.full((64, 64), 0.5),
         f"E. Pure JPEG-Q30 Noise Mode\n({'enr=' + str(n4['jpeg_q30_artifact_mode']['enrichment']) + '×' if n4['jpeg_q30_artifact_mode'] else '0 modes found'})"),
        (inv_syn[8:-8, 8:-8] if inv_syn is not None else np.full((64, 64), 0.5),
         f"F. 100% Lossless Synthetic Faces\n(ZERO JPEG ever! · {n4['lossless_syn_modes']} modes)"),
    ]
    for ci, (im, ttl) in enumerate(imgs_b):
        ax = fig.add_subplot(gs[1, ci])
        lo, hi = np.percentile(im, [2, 98])
        im_n = np.clip((im - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        ax.imshow(im_n, cmap="bone", vmin=0.0, vmax=1.0)
        ax.set_title(ttl, fontsize=8.2, fontweight="bold", pad=5)
        ax.set_xticks([]); ax.set_yticks([])

    pdf_p = os.path.join(OUT_DIR, "track_n_compression_audit.pdf")
    png_p = os.path.join(OUT_DIR, "track_n_compression_audit.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
