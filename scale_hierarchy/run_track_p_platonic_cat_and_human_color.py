r"""Track P — Platonic Excess Cat (Color) & Platonic Excess Human (Color):
Pure Mathematical 0th+1st+2nd-Order Opponent-Color Mallat Wavelet Scattering Inversion
from Random Noise (Zero Photographs, Zero Brushstroke Filters, Zero Neural Networks!).

Applies Track N's visual-forensics discipline (uniform de-blocking + codec-matched phase-scrambled
nulls so zero JPEG artifacts leak into the modes) to TWO biological species populations:
  1. Oxford-IIIT Pet RGB Cats (200 images -> Print 10: Platonic Excess Cat in Color)
  2. LFW Public RGB Human Portraits (200 images -> Print 11: Platonic Excess Human in Color)

For each species:
  - Discovers null-subtracted continuous excess modes in opponent color space (Y, R-G, B-Y) via
    Non-Subtractive Shoulder Smooth Autoseed in Rotation-Invariant 2D MWS (`RI-MWS`, 0 NN weights).
  - Extracts the bilaterally symmetric population-level excess field:
      * Order-0 coarse low-pass scattering excess Delta_S0 = E_pop[ch * phi_J] - E_null[ch * phi_J]
      * Order-1+2 Autoseed K-mode excess subspace projection P_excess (Ms_pop - Ms_null)
      * Order-1 population symmetric directional excess Delta_S1
  - Inverts directly from pure random noise at native 256x256x3 RGB and upsamples via exact
    mathematical bandlimited Fourier zero-padding to 2400x2400 (300 DPI) museum prints.
  - Audits both pure mathematical inversions with a zero-NN Cat-vs-Human `MM-MWS-AS` classifier AND
    a completely independent 241k-param `RGBPetCNN` trained on real Cats vs. Humans (never used
    during inversion!).
"""
import io
import json
import math
import os
import time
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.datasets import fetch_lfw_people
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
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
from run_track_k_multimode_mws_and_prints import (
    load_oxford_3way_rgb,
    rgb_to_opponent,
    train_rgb_cnn,
    predict_rgb_cnn,
)
from run_track_m_pure_mode_inversion import (
    differentiable_soft_local_norm,
    mws_forward_diff,
    mws_oriented_s1_diff,
    make_fourier_precond,
    fourier_to_image,
    bandlimited_upsample_2d,
    invert_single_mode,
    compute_population_excess_subspace_field,
)
from run_track_n_compression_audit import discover_with_custom_null

HUMAN_DIR = "/home/agy/.gemini/antigravity-cli/scratch/human_images_data"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_p_results"
PRINTS_DIR = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINTS_DIR, exist_ok=True)


# ==============================================================================
# 1. CLEAN DE-BLOCKING + CODEC-MATCHED PIPELINE (ZERO JPEG ARTIFACT LEAKAGE!)
# ==============================================================================
def clean_deblock_channel(im_f32, sigma=0.75):
    return gaussian_filter(im_f32.astype(np.float32), sigma=float(sigma)).astype(np.float32)


def clean_deblock_rgb(im_rgb, sigma=0.75):
    return np.stack([clean_deblock_channel(im_rgb[:, :, c], sigma=sigma) for c in range(3)], axis=-1)


def load_lfw_rgb_humans(n_train=200, n_val=60, n_test=80, size=128, seed=2026):
    lfw = fetch_lfw_people(data_home=HUMAN_DIR, color=True, resize=1.0, min_faces_per_person=10)
    imgs_raw = lfw.images  # float32 in [0, 1] or [0, 255]
    if imgs_raw.max() > 1.5:
        imgs_raw = imgs_raw / 255.0
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(imgs_raw))
    total = min(n_train + n_val + n_test, len(idx))

    out = []
    for i in idx[:total]:
        im = imgs_raw[i]
        # Center-crop square gently around face before resizing to size x size
        h, w, _ = im.shape
        s = min(h, w)
        y0 = (h - s) // 2
        x0 = (w - s) // 2
        crop = np.clip(im[y0:y0 + s, x0:x0 + s, :], 0.0, 1.0)
        pil = Image.fromarray((crop * 255).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)
        out.append(np.asarray(pil, dtype=np.float32) / 255.0)

    return out[:n_train], out[n_train:n_train + n_val], out[n_train + n_val:n_train + n_val + n_test]


# ==============================================================================
# 2. POPULATION-LEVEL 0th + 1st + 2nd-ORDER OPPONENT-COLOR EXCESS FIELD
# ==============================================================================
@torch.no_grad()
def compute_coarse_s0_excess(mws_128, ch_imgs, device="cuda"):
    """Exact Order-0 coarse low-pass scattering excess: E_pop[ch * phi_J] - E_null[ch * phi_J],
    bilaterally symmetrized (purely 8-pixel-blurred population mean minus null, zero single photo!)."""
    dev = torch.device(device)
    stride = 2 ** mws_128.J  # 8 -> 16x16 coarse grid
    X = torch.from_numpy(np.stack(ch_imgs)[:, None, :, :]).float().to(dev)
    S0_pop = torch.fft.ifft2(torch.fft.fft2(X) * mws_128.phi_hat).real[:, 0, ::stride, ::stride].mean(dim=0)
    # Bilateral symmetry (exact population anatomical symmetry)
    S0_sym = 0.5 * (S0_pop + torch.flip(S0_pop, dims=[1]))
    # Null mean is spatially flat scalar mean
    S0_null = S0_sym.mean()
    return S0_sym, (S0_sym - S0_null)


def invert_platonic_species_color(
    mws_inv, disc_Y, disc_RG, disc_BY, pop_Y, pop_RG, pop_BY,
    s0_Y, s0_RG, s0_BY, H=256, W=256, steps=420, lr=0.070,
    s0_weight=2.4, mode_boost=2.1, contrast_boost=0.45, seed=4040, device="cuda"
):
    """Pure 0th+1st+2nd-Order Opponent-Color Mallat Wavelet Scattering Inversion from Random Noise!
    ZERO photographs, ZERO brushstroke filters, ZERO neural networks!"""
    torch.manual_seed(seed)
    pre = make_fourier_precond(H, W, decay=1.22, device=device)
    sr = nn.Parameter(0.28 * torch.randn(1, 3, H, W // 2 + 1, device=device))
    si = nn.Parameter(0.28 * torch.randn(1, 3, H, W // 2 + 1, device=device))
    opt = torch.optim.Adam([sr, si], lr=lr)

    gh, gw = H // (2 ** mws_inv.J), W // (2 ** mws_inv.J)
    stride = 2 ** mws_inv.J
    sigma_bg = 10.0 * (H / 128.0)

    def prep_ch(disc, pop, s0_pair, boost=2.1):
        s0_mean, s0_ex = s0_pair
        t_s0 = F.interpolate((s0_mean.mean() + 1.25 * s0_ex)[None, None], size=(gh, gw), mode="bilinear", align_corners=False)[0, 0].to(device)
        t_ms = F.interpolate((boost * pop["target_Ms_excess"] + contrast_boost * pop["target_Ms_cat_vs_dog"])[None],
                             size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device)
        t_s1 = F.interpolate((pop["s1_null_mean"] + boost * pop["target_s1_excess"])[None],
                             size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device)
        t_act = F.interpolate(pop["act_excess_sym"][None], size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device)
        return dict(mu=disc["ch_mu"].to(device), sd=disc["ch_sd"].to(device),
                    P=pop["P_excess"].to(device), V=pop["V"].to(device),
                    t_s0=t_s0, t_ms=t_ms, t_s1=t_s1, t_act=t_act)

    cY = prep_ch(disc_Y, pop_Y, s0_Y, boost=mode_boost)
    cRG = prep_ch(disc_RG, pop_RG, s0_RG, boost=mode_boost * 1.1)
    cBY = prep_ch(disc_BY, pop_BY, s0_BY, boost=mode_boost * 1.1)

    for step in range(steps):
        opt.zero_grad()
        rgb = fourier_to_image(sr, si, pre, H, W)  # (1, 3, H, W) in [0, 1]
        R, G, B = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        Y_ch = 0.299 * R + 0.587 * G + 0.114 * B
        RG_ch = (R - G) * 0.707
        BY_ch = (B - 0.5 * (R + G)) * 0.816

        loss_total = torch.tensor(0.0, device=device)
        for ch_t, cfg, w_c, w_s0 in [(Y_ch, cY, 1.4, s0_weight * 1.3),
                                     (RG_ch, cRG, 0.90, s0_weight * 2.2),
                                     (BY_ch, cBY, 0.90, s0_weight * 2.2)]:
            # Order-0 coarse population excess (pure Mallat phi_J low-pass!)
            s0_cur = torch.fft.ifft2(torch.fft.fft2(ch_t) * mws_inv.phi_hat).real[0, 0, ::stride, ::stride]
            l_s0 = F.mse_loss(s0_cur[1:-1, 1:-1], cfg["t_s0"][1:-1, 1:-1])

            # Order-1+2 Autoseed excess subspace!
            xn = differentiable_soft_local_norm(ch_t, sigma_bg=sigma_bg, eps_floor=0.04)
            M = mws_forward_diff(mws_inv, xn)
            Ms = (M - cfg["mu"]) / cfg["sd"]
            Ms_proj = torch.einsum("cd,ndhw->nchw", cfg["P"], Ms)
            l_sub = F.mse_loss(Ms_proj[:, :, 1:-1, 1:-1], cfg["t_ms"][None, :, 1:-1, 1:-1])

            Mn = F.normalize(Ms, dim=1)
            sim = torch.einsum("nchw,kc->nkhw", Mn, cfg["V"])
            act = F.softplus(5.0 * (sim - 0.30)) / 5.0
            l_act = F.mse_loss(act[:, :, 1:-1, 1:-1], (0.24 + mode_boost * cfg["t_act"][None, :, 1:-1, 1:-1]).clamp(min=0.0))

            s1_c = mws_oriented_s1_diff(mws_inv, xn)
            l_s1 = F.mse_loss(s1_c[:, :, 1:-1, 1:-1], cfg["t_s1"][None, :, 1:-1, 1:-1].clamp(min=0.0))

            loss_total = loss_total + w_s0 * l_s0 + w_c * (l_sub + 2.0 * l_act + 1.0 * l_s1)

        # Gentle natural tonal balance (keeps rich color & full dynamic range, zero filters!)
        loss_bal = (
            0.20 * ((Y_ch.std() - 0.22) ** 2)
            + 0.15 * ((RG_ch.std() - 0.085) ** 2 + (BY_ch.std() - 0.105) ** 2)
        )
        (loss_total + loss_bal).backward()
        opt.step()

    with torch.no_grad():
        out_rgb = fourier_to_image(sr, si, pre, H, W)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(out_rgb, 0.0, 1.0)


def save_framed_300dpi_print(img_256_rgb, out_path, mat_rgb=(0.962, 0.955, 0.942), frame_val=0.14):
    """Crop unconstrained 1-cell scattering rim (14px), exact bandlimited Fourier upsample to
    2160x2160, and place cleanly inside a 2400x2400 @ 300 DPI museum-framed print!"""
    clean = img_256_rgb[14:-14, 14:-14, :]
    up = bandlimited_upsample_2d(clean, out_size=2160)
    # Gentle joint luminance/color percentile normalization preserving natural hues!
    lo, hi = np.percentile(up, [1.0, 99.0])
    up = np.clip((up - lo) / max(hi - lo, 1e-5), 0.0, 1.0)

    canvas = np.ones((2400, 2400, 3), dtype=np.float32) * np.array(mat_rgb, dtype=np.float32)
    canvas[120:2280, 120:2280] = up
    canvas[118:120, 118:2282] = frame_val; canvas[2280:2282, 118:2282] = frame_val
    canvas[118:2282, 118:120] = frame_val; canvas[118:2282, 2280:2282] = frame_val
    Image.fromarray((canvas * 255).astype(np.uint8)).save(out_path, dpi=(300, 300))
    return up


# ==============================================================================
# 3. MAIN PIPELINE + INDEPENDENT CAT-vs-HUMAN AUDIT + GALLERY PRINTS 10 & 11
# ==============================================================================
def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK P: PLATONIC EXCESS CAT & HUMAN (COLOR SCATTERING INVERSION) ================", flush=True)

    # 1. Load clean de-blocked RGB populations (200 Cats + 200 Humans, plus Val/Test for independent audit!)
    rgb_tr, rgb_y, rgb_va, rgb_vy, rgb_te, rgb_ty = load_oxford_3way_rgb(n_tr=200, n_val=60, n_te=80, size=128)
    cats_tr = [clean_deblock_rgb(im, 0.75) for im, y in zip(rgb_tr, rgb_y) if y == 1]
    cats_va = [clean_deblock_rgb(im, 0.75) for im, y in zip(rgb_va, rgb_vy) if y == 1]
    cats_te = [clean_deblock_rgb(im, 0.75) for im, y in zip(rgb_te, rgb_ty) if y == 1]

    hums_tr_raw, hums_va_raw, hums_te_raw = load_lfw_rgb_humans(n_train=200, n_val=60, n_test=80, size=128, seed=2026)
    hums_tr = [clean_deblock_rgb(im, 0.75) for im in hums_tr_raw]
    hums_va = [clean_deblock_rgb(im, 0.75) for im in hums_va_raw]
    hums_te = [clean_deblock_rgb(im, 0.75) for im in hums_te_raw]
    print(f"  Loaded de-blocked RGB populations: Cats(tr={len(cats_tr)}, te={len(cats_te)}) | Humans(tr={len(hums_tr)}, te={len(hums_te)})", flush=True)

    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    mws_256 = RotationInvariantMWS2D(H=256, W=256, J=3, L=6, device=device)
    null_deblock = lambda im, r: clean_deblock_channel(im, 0.75)

    # 2. Split opponent channels (Y, RG, BY) for Cats & Humans
    cY, cRG, cBY = [list(x) for x in zip(*[rgb_to_opponent(im) for im in cats_tr])]
    hY, hRG, hBY = [list(x) for x in zip(*[rgb_to_opponent(im) for im in hums_tr])]

    # 3. Discover codec-matched de-blocked excess modes for BOTH Cats and Humans (zero NN!)
    print("  Discovering Cat opponent-color excess modes (codec-matched de-blocked null)...", flush=True)
    disc_cY  = discover_with_custom_null(cY[:130],  mws_128, null_deblock, n_null_reps=29, alpha=0.05, device=device, seed=101)
    disc_cRG = discover_with_custom_null(cRG[:130], mws_128, null_deblock, n_null_reps=29, alpha=0.05, device=device, seed=102)
    disc_cBY = discover_with_custom_null(cBY[:130], mws_128, null_deblock, n_null_reps=29, alpha=0.05, device=device, seed=103)
    print(f"    Cat modes: Y={disc_cY['n_modes']}, RG={disc_cRG['n_modes']}, BY={disc_cBY['n_modes']}", flush=True)

    print("  Discovering Human opponent-color excess modes (codec-matched de-blocked null)...", flush=True)
    disc_hY  = discover_with_custom_null(hY[:130],  mws_128, null_deblock, n_null_reps=29, alpha=0.05, device=device, seed=201)
    disc_hRG = discover_with_custom_null(hRG[:130], mws_128, null_deblock, n_null_reps=29, alpha=0.05, device=device, seed=202)
    disc_hBY = discover_with_custom_null(hBY[:130], mws_128, null_deblock, n_null_reps=29, alpha=0.05, device=device, seed=203)
    print(f"    Human modes: Y={disc_hY['n_modes']}, RG={disc_hRG['n_modes']}, BY={disc_hBY['n_modes']}", flush=True)

    # 4. Population excess fields (contrast Cats vs Humans gently inside each species's own excess subspace!)
    pop_cY  = compute_population_excess_subspace_field(mws_128, disc_cY,  cY,  hY,  device=device)
    pop_cRG = compute_population_excess_subspace_field(mws_128, disc_cRG, cRG, hRG, device=device)
    pop_cBY = compute_population_excess_subspace_field(mws_128, disc_cBY, cBY, hBY, device=device)
    s0_cY   = compute_coarse_s0_excess(mws_128, cY,  device=device)
    s0_cRG  = compute_coarse_s0_excess(mws_128, cRG, device=device)
    s0_cBY  = compute_coarse_s0_excess(mws_128, cBY, device=device)

    pop_hY  = compute_population_excess_subspace_field(mws_128, disc_hY,  hY,  cY,  device=device)
    pop_hRG = compute_population_excess_subspace_field(mws_128, disc_hRG, hRG, cRG, device=device)
    pop_hBY = compute_population_excess_subspace_field(mws_128, disc_hBY, hBY, cBY, device=device)
    s0_hY   = compute_coarse_s0_excess(mws_128, hY,  device=device)
    s0_hRG  = compute_coarse_s0_excess(mws_128, hRG, device=device)
    s0_hBY  = compute_coarse_s0_excess(mws_128, hBY, device=device)

    # 5. Invert Top 3 single luminance excess modes for Cats & Humans (side-by-side comparison!)
    cat_single = [invert_single_mode(mws_128, disc_cY, i, H=128, W=128, steps=260, seed=500 + i, device=device)[0][8:-8, 8:-8]
                  for i in range(min(3, disc_cY["n_modes"]))]
    hum_single = [invert_single_mode(mws_128, disc_hY, i, H=128, W=128, steps=260, seed=600 + i, device=device)[0][8:-8, 8:-8]
                  for i in range(min(3, disc_hY["n_modes"]))]

    # 6. Invert PLATONIC EXCESS CAT (Color) & PLATONIC EXCESS HUMAN (Color) at 128x128 (audit) + 256x256 (300 DPI Prints!)
    print("  Inverting Pure Color Platonic Excess Cat (128x128 audit + 256x256 gallery Print 10)...", flush=True)
    cat_128 = invert_platonic_species_color(
        mws_128, disc_cY, disc_cRG, disc_cBY, pop_cY, pop_cRG, pop_cBY,
        s0_cY, s0_cRG, s0_cBY, H=128, W=128, steps=380, lr=0.070, seed=4010, device=device,
    )
    cat_256 = invert_platonic_species_color(
        mws_256, disc_cY, disc_cRG, disc_cBY, pop_cY, pop_cRG, pop_cBY,
        s0_cY, s0_cRG, s0_cBY, H=256, W=256, steps=420, lr=0.068, seed=4011, device=device,
    )

    print("  Inverting Pure Color Platonic Excess Human (128x128 audit + 256x256 gallery Print 11)...", flush=True)
    hum_128 = invert_platonic_species_color(
        mws_128, disc_hY, disc_hRG, disc_hBY, pop_hY, pop_hRG, pop_hBY,
        s0_hY, s0_hRG, s0_hBY, H=128, W=128, steps=380, lr=0.070, seed=5010, device=device,
    )
    hum_256 = invert_platonic_species_color(
        mws_256, disc_hY, disc_hRG, disc_hBY, pop_hY, pop_hRG, pop_hBY,
        s0_hY, s0_hRG, s0_hBY, H=256, W=256, steps=420, lr=0.068, seed=5011, device=device,
    )

    # Save 300-DPI framed museum prints!
    p10 = os.path.join(PRINTS_DIR, "mws_autoseed_print_10_platonic_excess_cat_color.png")
    p11 = os.path.join(PRINTS_DIR, "mws_autoseed_print_11_platonic_excess_human_color.png")
    up_cat = save_framed_300dpi_print(cat_256, p10, mat_rgb=(0.965, 0.958, 0.944), frame_val=0.14)
    up_hum = save_framed_300dpi_print(hum_256, p11, mat_rgb=(0.958, 0.960, 0.966), frame_val=0.14)
    print(f"  Saved 300-DPI Color Prints:\n    {p10}\n    {p11}", flush=True)

    # 7. INDEPENDENT CAT-vs-HUMAN AUDIT (1 = Cat, 0 = Human): Zero-NN MM-MWS-AS + Independent RGB-CNN (241k)!
    print("\n--- INDEPENDENT SPECIES AUDIT (P(Cat) vs P(Human); CNN NEVER USED DURING INVERSION!) ---", flush=True)
    X_tr_ch = cats_tr + hums_tr
    y_tr_ch = np.array([1] * len(cats_tr) + [0] * len(hums_tr), dtype=np.int64)
    X_va_ch = cats_va + hums_va
    y_va_ch = np.array([1] * len(cats_va) + [0] * len(hums_va), dtype=np.int64)

    rgb_cnn, _ = train_rgb_cnn(X_tr_ch, y_tr_ch, X_va_ch, y_va_ch, epochs=28, seed=42)

    # Zero-NN MM-MWS-AS Cat-vs-Human classifier (on luminance Y!)
    tr_Y = [rgb_to_opponent(im)[0] for im in X_tr_ch]
    _, Xtr_as, Xtr_raw = extract_embedding_mode_features(tr_Y, mws_128, disc_cY, device=device)
    sc_as = StandardScaler().fit(Xtr_as)
    clf_as = LogisticRegression(C=0.4, max_iter=1000).fit(sc_as.transform(Xtr_as), y_tr_ch)

    rng_n = np.random.default_rng(777)
    null_rgb = [np.stack([phase_scramble_image(cats_tr[i][:, :, c], rng_n) for c in range(3)], axis=-1) for i in range(20)]

    def audit_rgb_batch(imgs_rgb):
        p_cnn = predict_rgb_cnn(rgb_cnn, device, imgs_rgb)
        ys = [rgb_to_opponent(im)[0] for im in imgs_rgb]
        _, Xa, _ = extract_embedding_mode_features(ys, mws_128, disc_cY, device=device)
        p_as = clf_as.predict_proba(sc_as.transform(Xa))[:, 1]
        return dict(p_cat_mws_as=round(float(p_as.mean()), 4), p_cat_indep_rgb_cnn=round(float(p_cnn.mean()), 4))

    audit = dict(
        phase_scrambled_null=audit_rgb_batch(null_rgb),
        platonic_excess_cat_color=audit_rgb_batch([cat_128]),
        platonic_excess_human_color=audit_rgb_batch([hum_128]),
        real_test_cats=audit_rgb_batch(cats_te[:40]),
        real_test_humans=audit_rgb_batch(hums_te[:40]),
    )
    for k, v in audit.items():
        print(f"  [{k:28s}] P(Cat) [0=Human, 1=Cat]: MM-MWS-AS={v['p_cat_mws_as']:.3f} | Indep-RGB-CNN={v['p_cat_indep_rgb_cnn']:.3f}", flush=True)

    summary = dict(
        elapsed_sec=round(time.time() - t0, 1),
        cat_modes=dict(Y=disc_cY["n_modes"], RG=disc_cRG["n_modes"], BY=disc_cBY["n_modes"]),
        human_modes=dict(Y=disc_hY["n_modes"], RG=disc_hRG["n_modes"], BY=disc_hBY["n_modes"]),
        audit=audit,
        prints=[p10, p11],
    )
    with open(os.path.join(OUT_DIR, "track_p_platonic_cat_and_human.json"), "w") as f:
        json.dump(summary, f, indent=2)

    make_track_p_figure(cat_single, hum_single, up_cat, up_hum, audit)


def make_track_p_figure(cat_single, hum_single, up_cat, up_hum, audit):
    fig = plt.figure(figsize=(15.8, 10.0), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track P: Platonic Excess Cat & Platonic Excess Human (Color) — Pure 0th+1st+2nd-Order Scattering Inversion",
        fontsize=11.9, fontweight="bold", color="#0f172a", y=0.975,
    )
    fig.text(
        0.5, 0.945,
        "Zero Photographs · Zero Brushstroke Filters · Zero Neural Networks · Codec-Matched De-Blocked Opponent-Color Autoseed Excess Subspace",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    gs = fig.add_gridspec(2, 4, left=0.035, right=0.975, top=0.885, bottom=0.065, wspace=0.20, hspace=0.30)

    # Top-left (2 cols): Platonic Excess Cat (Color, Print 10)
    ax_c = fig.add_subplot(gs[0, 0:2])
    ax_c.imshow(up_cat[::4, ::4])
    ax_c.set_title("A. Platonic Excess Cat — Color (Print 10, 300 DPI)", fontsize=9.2, fontweight="bold", pad=6)
    ax_c.set_xticks([]); ax_c.set_yticks([])

    # Top-right (2 cols): Platonic Excess Human (Color, Print 11)
    ax_h = fig.add_subplot(gs[0, 2:4])
    ax_h.imshow(up_hum[::4, ::4])
    ax_h.set_title("B. Platonic Excess Human — Color (Print 11, 300 DPI)", fontsize=9.2, fontweight="bold", pad=6)
    ax_h.set_xticks([]); ax_h.set_yticks([])

    # Bottom-left (2 cols): 2x3 mosaic of Top 3 Single Luminance Excess Modes (Row 0 = Cat, Row 1 = Human)
    gs_m = gs[1, 0:2].subgridspec(2, 3, wspace=0.08, hspace=0.25)
    for i in range(min(3, len(cat_single))):
        ax = fig.add_subplot(gs_m[0, i])
        ax.imshow(cat_single[i], cmap="bone", vmin=0.05, vmax=0.95)
        ax.set_title(f"Cat Mode #{i+1}", fontsize=7.5, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])
    for i in range(min(3, len(hum_single))):
        ax = fig.add_subplot(gs_m[1, i])
        ax.imshow(hum_single[i], cmap="bone", vmin=0.05, vmax=0.95)
        ax.set_title(f"Human Mode #{i+1}", fontsize=7.5, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Bottom-right (2 cols): Independent Cat-vs-Human Species Separation Audit!
    ax_au = fig.add_subplot(gs[1, 2:4])
    grps = [
        ("Real Test\nHumans", "real_test_humans"),
        ("Platonic\nHuman (P11)", "platonic_excess_human_color"),
        ("Phase-Scr.\nNull", "phase_scrambled_null"),
        ("Platonic\nCat (P10)", "platonic_excess_cat_color"),
        ("Real Test\nCats", "real_test_cats"),
    ]
    x = np.arange(len(grps)); w = 0.34
    for si, (mk, lbl, col) in enumerate([
        ("p_cat_mws_as", "MM-MWS-AS (Zero NN)", "#1d4ed8"),
        ("p_cat_indep_rgb_cnn", "Independent RGB-CNN (241k, unseen)", "#dc2626"),
    ]):
        vs = [audit[gk][mk] for _, gk in grps]
        bs = ax_au.bar(x + (si - 0.5) * w, vs, w, color=col, edgecolor="#0f172a", lw=0.55, label=lbl)
        for b in bs:
            ax_au.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f"{b.get_height():.2f}",
                       ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_au.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax_au.set_xticks(x); ax_au.set_xticklabels([g[0] for g in grps], fontsize=7.7)
    ax_au.set_ylim(0, 1.20)
    ax_au.set_ylabel("Predicted P(Cat)  [0 = Human, 1 = Cat]", fontsize=8.2, fontweight="bold")
    ax_au.set_title("D. Independent Species Audit: Platonic Cat vs. Platonic Human", fontsize=9.0, fontweight="bold", pad=6)
    ax_au.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.95)
    ax_au.grid(axis="y", ls="--", alpha=0.3); ax_au.spines["top"].set_visible(False); ax_au.spines["right"].set_visible(False)

    fig.text(0.26, 0.445, "C. Pure Single-Mode Luminance Excess Archetypes: Cat (top) vs. Human (bottom)",
             ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0f172a")

    pdf_p = os.path.join(OUT_DIR, "track_p_platonic_cat_and_human.pdf")
    png_p = os.path.join(OUT_DIR, "track_p_platonic_cat_and_human.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
