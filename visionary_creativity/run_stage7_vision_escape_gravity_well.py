"""Stage 7: Escaping the EvoFlow128 Decoder Gravity Well — Decoder-Free Multi-Scale
Visionary Autoseed Visual Synthesis (Zero Learned Decoder Weights).

Diagnosed in Stage 1:
  - In S^27 (20-mode RI-MWS Smooth Autoseed space), the 4-domain training anthology
    (Cats, Dogs, Humans, Flowers) has `EffRank95 = 2 / 20`, leaving 18 orthogonal
    dimensions of visual form virtually unoccupied.
  - Yet when 20 distinct orthogonal blueprints (`PCs 4..18`) were passed into the
    trained `EvoFlow128` U-Net decoder, its learned manifold gravity crushed 63.6% of
    their pairwise novelty (`Decoder Novelty Retention = 0.364x`).

Stage 7 Solution & Experiments:
  1. Direct Differentiable Zero-NN Multi-Scale Synthesis:
     Optimizes a 1/f-preconditioned Fourier RGB canvas directly through the exact
     differentiable 27-channel Oriented Autoseed operator (`20` RI-MWS smooth autoseed
     modes + `4` oriented S1 angle-flow channels `cos 2theta, sin 2theta` at fine j=0 &
     coarse j=1 + `3` coarse opponent-color channels `Y, R-G, B-Y`) plus optional S^27
     forbidden-hole interference and explicit Anti-Fog / 1/f physics terms — with ZERO
     neural network weights.
  2. Apples-to-Apples 20-Artwork Gravity-Well Escape Sweep (128x128):
     Uses the EXACT same 20 orthogonal blueprints (`PCs 4..18`) as Stage 1 and compares:
       - `EvoFlow128` (Stage 1 learned decoder) vs.
       - `Decoder-Free Autoseed` (Zero-NN direct inversion)
     measuring:
       (a) Marginal Novelty Retention (`rendered / blueprint`),
       (b) Orthogonal Subspace Fidelity (`r(Z_req, Z_gen)` on PCs 4..18),
       (c) Open-World k-NN5 OOD Novelty, Anti-Fog Contrast, 1/f Slope, Spatial Coherence,
           and Visionary Score `V`.
  3. Six Native 256x256 Gallery-Grade Visionary Artworks (bandlimited upsampled to
     2400x2400 @ 300 DPI prints):
       - V1_Debussy_CrossLayer_Split   (macro peak architecture + micro residual/hole dissolution)
       - V2_Ortho18_Cathedral          (deep 18-D orthogonal eigen-sculpture)
       - V3_PMI_Negative_Graft         (3 maximally anti-correlated Autoseed modes + counter-flows)
       - V4_WhatRemains_Vermeer        (Vermeer with top-8 natural modes stripped, 12 weak amplified)
       - V5_ForbiddenHole_Nautilus     (selective ~40% S^27 hole pockets in logarithmic ribs)
       - V6_AntiCat_Botanical_Rupture  (botanical radial flow x Anti-Cat forbidden-hole core)
"""
import json
import math
import os
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps
from run_track_k_multimode_mws_and_prints import rgb_to_opponent
from run_track_m_pure_mode_inversion import (
    mws_forward_diff,
    mws_oriented_s1_diff,
    differentiable_soft_local_norm,
    make_fourier_precond,
    fourier_to_image,
    bandlimited_upsample_2d,
)
from run_track_s_iconic_excess_portraits import load_painting_face_crop
from run_track_aa_dual_evoflow_and_anti_art import (
    EvoFlow128UNet,
    load_4domain_anthology_128,
    extract_oriented_blueprint_128,
    sample_dual_evoflow_ode,
    discover_depleted_holes_on_sphere,
    OUT_DIR as TRACK_AA_DIR,
    HUMAN_DIR,
)
from visionary_creativity.run_stage1_art_music_and_exhaustion import visual_open_world_audit

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage7_vision_escape_gravity_well")
PRINTS_DIR = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINTS_DIR, exist_ok=True)


# ==============================================================================
# 1. EXACT DIFFERENTIABLE 27-CHANNEL ORIENTED AUTOSEED OPERATOR (ZERO NN!)
# ==============================================================================
def differentiable_phi27(img_bchw, mws, V_modes, ch_mu, ch_sd, out_grid=16):
    """Differentiably maps RGB image `(B, 3, H, W)` -> `(B, 27, out_grid, out_grid)`:
      - 0..19 : 20 Smooth Autoseed excess-mode activations on luminance Y
      - 20..23: 4 exact Oriented S1 angle-flow channels (cos 2theta, sin 2theta at j=0, j=1)
      - 24..26: 3 coarse opponent-color channels (Y, R-G, B-Y)
    Also returns normalized RI-MWS maps `Mn` on `(Y, RG, BY)` for forbidden-hole terms."""
    R, G, B = img_bchw[:, 0:1], img_bchw[:, 1:2], img_bchw[:, 2:3]
    Y  = 0.299 * R + 0.587 * G + 0.114 * B
    RG = (R - G) * 0.707
    BY = (B - 0.5 * (R + G)) * 0.816

    yn = differentiable_soft_local_norm(Y, sigma_bg=8.0, eps_floor=0.04)
    M = mws_forward_diff(mws, yn)  # (B, 28, H/8, W/8)
    Mn_Y = F.normalize((M - ch_mu) / ch_sd, dim=1)
    act = F.softplus(5.0 * (torch.einsum("nchw,kc->nkhw", Mn_Y, V_modes) - 0.25)) / 5.0
    if act.shape[-1] != out_grid:
        act = F.interpolate(act, size=(out_grid, out_grid), mode="bilinear", align_corners=False)

    # Oriented S1 flow vectors at j=0 (fine) and j=1 (coarse)
    L = mws.L
    s1 = mws_oriented_s1_diff(mws, yn)  # (B, J*L, H/8, W/8)
    s1_jl = s1.view(img_bchw.shape[0], mws.J, L, s1.shape[2], s1.shape[3])
    thetas = torch.tensor([l * (math.pi / L) for l in range(L)], device=img_bchw.device, dtype=img_bchw.dtype)
    c2 = torch.cos(2.0 * thetas)[None, :, None, None]
    s2 = torch.sin(2.0 * thetas)[None, :, None, None]
    ori_list = []
    for j in (0, 1):
        ej = s1_jl[:, j]
        denom = ej.mean(dim=1, keepdim=True) + 0.15
        ori_list.append((ej * c2).mean(dim=1, keepdim=True) / denom)
        ori_list.append((ej * s2).mean(dim=1, keepdim=True) / denom)
    ori = torch.cat(ori_list, dim=1)
    if ori.shape[-1] != out_grid:
        ori = F.interpolate(ori, size=(out_grid, out_grid), mode="bilinear", align_corners=False)

    col = F.adaptive_avg_pool2d(torch.cat([Y, RG, BY], dim=1), (out_grid, out_grid))
    phi = torch.cat([act, ori, col], dim=1)
    return phi, (Y, RG, BY), Mn_Y


def spectral_1f_loss(Y_bchw, target_slope=2.1):
    """Differentiable radial 1/f^alpha spectral regularizer (prevents high-freq noise & mush)."""
    B, _, H, W = Y_bchw.shape
    y0 = Y_bchw - Y_bchw.mean(dim=(2, 3), keepdim=True)
    F2 = torch.abs(torch.fft.rfft2(y0, norm="ortho")) ** 2 + 1e-8
    fy = torch.fft.fftfreq(H, d=1.0, device=Y_bchw.device) * H
    fx = torch.fft.rfftfreq(W, d=1.0, device=Y_bchw.device) * W
    wy, wx = torch.meshgrid(fy, fx, indexing="ij")
    rad = torch.sqrt(wx * wx + wy * wy)
    # Compare log power in 4 octave bands [3..6], [6..12], [12..24], [24..48]
    bands = [(3.0, 6.0), (6.0, 12.0), (12.0, 24.0), (24.0, min(48.0, H * 0.42))]
    log_p = []
    log_r = []
    for r0, r1 in bands:
        m = (rad >= r0) & (rad < r1)
        if m.any():
            log_p.append(torch.log(F2[:, :, m].mean(dim=(1, 2)) + 1e-8))
            log_r.append(math.log(0.5 * (r0 + r1)))
    lp = torch.stack(log_p, dim=1)  # (B, nb)
    lr = torch.tensor(log_r, device=Y_bchw.device, dtype=Y_bchw.dtype)
    lr_c = lr - lr.mean()
    lp_c = lp - lp.mean(dim=1, keepdim=True)
    slope = -(lp_c * lr_c[None, :]).sum(dim=1) / (lr_c.pow(2).sum() + 1e-8)
    return ((slope - target_slope) ** 2).mean()


def synthesize_decoder_free_batch(
    phi_targets, mws, disc, mu_tr_t, sd_tr_t,
    H=128, W=128, steps=200, lr=0.085, decay=1.22,
    w_mode=4.5, w_z_global=2.5, w_ori=5.0, w_col=30.0, w_1f=0.45,
    hole_cfg_tuple=None, hole_mask_fn=None, w_hole=0.0,
    extra_repel_z=None, w_repel=0.0,
    seed=1000, device="cuda",
):
    """Batched Decoder-Free Zero-NN Multi-Scale Visionary Autoseed Synthesizer.
    Directly optimizes `B` Fourier-preconditioned RGB canvases to match `phi_targets`
    (with crisp macro chiaroscuro & opponent-color decoupling via `w_col`, optional
    forbidden-hole injection, and manifold repulsion)."""
    dev = torch.device(device)
    B = phi_targets.shape[0]
    K = disc["n_modes"]
    V_modes = torch.from_numpy(np.stack([m["vec"] for m in disc["modes"]], axis=0)).float().to(dev)
    ch_mu = disc["ch_mu"].float().to(dev)
    ch_sd = disc["ch_sd"].float().to(dev)

    phi_tgt = phi_targets.to(dev)
    z_tgt = (phi_tgt[:, :K].mean(dim=(2, 3)) - mu_tr_t[None, :]) / sd_tr_t[None, :]
    out_grid = phi_tgt.shape[-1]

    torch.manual_seed(seed)
    pre = make_fourier_precond(H, W, decay=decay, device=dev)
    # Explicit 2-scale Zero-NN parameterization (fixes Adam's 1/sqrt(H*W) low-freq step bottleneck!):
    #   (1) `macro_logits` (16x16 bicubic canvas) -> bold chiaroscuro & jewel opponent-color planes
    #   (2) `sr, si` (1/f-preconditioned Fourier canvas, DC-zeroed) -> crisp multi-scale Autoseed texture
    macro_logits = nn.Parameter(torch.zeros(B, 3, 16, 16, device=dev))
    sr = nn.Parameter(torch.randn(B, 3, H, W // 2 + 1, device=dev) * 0.35)
    si = nn.Parameter(torch.randn(B, 3, H, W // 2 + 1, device=dev) * 0.35)
    # High-pass mask on Fourier detail so macro_logits owns the DC / ultra-low bands cleanly
    fy = torch.fft.fftfreq(H, d=1.0, device=dev)
    fx = torch.fft.rfftfreq(W, d=1.0, device=dev)
    wy, wx = torch.meshgrid(fy, fx, indexing="ij")
    hp_mask = (1.0 - torch.exp(-((torch.sqrt(wx * wx + wy * wy) / 0.025) ** 2)))[None, None, :, :]
    pre_detail = pre * hp_mask
    opt = torch.optim.Adam([
        {"params": [macro_logits], "lr": lr * 1.4},
        {"params": [sr, si], "lr": lr},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.10)

    def _render():
        c = torch.complex(sr, si) * pre_detail
        det = torch.fft.irfft2(c, s=(H, W), norm="ortho")
        mac = F.interpolate(macro_logits, size=(H, W), mode="bicubic", align_corners=False)
        return torch.sigmoid(mac + 1.35 * det)

    hole_mask = hole_mask_fn(H // (2 ** mws.J), dev) if (hole_mask_fn is not None and w_hole > 0.0) else None
    if hole_cfg_tuple is not None:
        hole_Y, hole_RG, hole_BY = hole_cfg_tuple
        Vneg_Y = hole_Y["V_neg"].to(dev); Vpos_Y = hole_Y["V_pos"].to(dev)
        mu_Y = hole_Y["ch_mu"].to(dev); sd_Y = hole_Y["ch_sd"].to(dev)
        Vneg_RG = hole_RG["V_neg"].to(dev); mu_RG = hole_RG["ch_mu"].to(dev); sd_RG = hole_RG["ch_sd"].to(dev)
        Vneg_BY = hole_BY["V_neg"].to(dev); mu_BY = hole_BY["ch_mu"].to(dev); sd_BY = hole_BY["ch_sd"].to(dev)

    # Coarse 8x8 macro color target for crisp Anti-Fog chiaroscuro lock
    col_tgt_8 = F.adaptive_avg_pool2d(phi_tgt[:, K + 4:K + 7], (8, 8))

    for step in range(steps):
        opt.zero_grad()
        img = _render()
        phi, (Y, RG, BY), Mn_Y = differentiable_phi27(img, mws, V_modes, ch_mu, ch_sd, out_grid=out_grid)

        # 1. Spatial 20-mode Autoseed map fidelity + global standardized Z-vector lock!
        l_mode = F.mse_loss(phi[:, :K], phi_tgt[:, :K])
        z_cur = (phi[:, :K].mean(dim=(2, 3)) - mu_tr_t[None, :]) / sd_tr_t[None, :]
        l_z = F.mse_loss(z_cur, z_tgt)

        # 2. Exact Oriented S1 vector flow fidelity (cos 2theta, sin 2theta)
        l_ori = F.mse_loss(phi[:, K:K + 4], phi_tgt[:, K:K + 4])

        # 3. Multi-scale Macro Opponent-Color Chiaroscuro fidelity (out_grid AND 8x8 -> bold Anti-Fog!)
        col_cur_8 = F.adaptive_avg_pool2d(torch.cat([Y, RG, BY], dim=1), (8, 8))
        l_col = 0.55 * F.mse_loss(phi[:, K + 4:K + 7], phi_tgt[:, K + 4:K + 7]) + 0.45 * F.mse_loss(col_cur_8, col_tgt_8)

        # 4. Natural 1/f spectral physics + rich gallery dynamic range (kills gray washout!)
        l_1f = spectral_1f_loss(Y, target_slope=2.18)
        l_dyn = (
            F.relu(0.26 - Y.std(dim=(1, 2, 3))).pow(2).mean()
            + F.relu(0.15 - RG.std(dim=(1, 2, 3))).pow(2).mean()
            + F.relu(0.15 - BY.std(dim=(1, 2, 3))).pow(2).mean()
            + 0.3 * F.relu(0.82 - (Y.amax(dim=(1, 2, 3)) - Y.amin(dim=(1, 2, 3)))).pow(2).mean()
        )

        loss = w_mode * l_mode + w_z_global * l_z + w_ori * l_ori + w_col * l_col + w_1f * l_1f + 3.5 * l_dyn

        # 5. Optional selective S^27 forbidden-hole interference (never uniform wallpaper!)
        if w_hole > 0.0 and hole_cfg_tuple is not None:
            S = Mn_Y.shape[-1]
            hm = hole_mask if hole_mask is not None else torch.full((1, 1, S, S), 0.45, device=dev)
            sim_neg_Y = torch.einsum("nchw,kc->nkhw", Mn_Y, Vneg_Y).max(dim=1, keepdim=True).values
            sim_pos_Y = torch.einsum("nchw,kc->nkhw", Mn_Y, Vpos_Y).max(dim=1, keepdim=True).values
            Mn_RG = F.normalize((mws_forward_diff(mws, differentiable_soft_local_norm(RG, 8.0, 0.04)) - mu_RG) / sd_RG, dim=1)
            Mn_BY = F.normalize((mws_forward_diff(mws, differentiable_soft_local_norm(BY, 8.0, 0.04)) - mu_BY) / sd_BY, dim=1)
            sim_neg_RG = torch.einsum("nchw,kc->nkhw", Mn_RG, Vneg_RG).max(dim=1, keepdim=True).values
            sim_neg_BY = torch.einsum("nchw,kc->nkhw", Mn_BY, Vneg_BY).max(dim=1, keepdim=True).values
            l_hole = -(
                (sim_neg_Y * hm + 0.45 * sim_pos_Y * (1.0 - hm))[:, :, 1:-1, 1:-1].mean()
                + 0.35 * (sim_neg_RG * hm)[:, :, 1:-1, 1:-1].mean()
                + 0.35 * (sim_neg_BY * hm)[:, :, 1:-1, 1:-1].mean()
            )
            loss = loss + w_hole * l_hole

        # 6. Optional manifold repulsion in Z-space (pushes clean OOD distance > 1.05!)
        if w_repel > 0.0 and extra_repel_z is not None:
            d_mat = torch.cdist(z_cur, extra_repel_z) / math.sqrt(K)
            l_rep = F.relu(1.25 - d_mat.min(dim=1).values).pow(2).mean()
            loss = loss + w_repel * l_rep

        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        imgs = _render().clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
    return [imgs[b].astype(np.float32) for b in range(B)]


def save_framed_300dpi_print(img_rgb, out_path, title_text="", sub_text=""):
    """Bandlimited sinc-upsample native 256x256 RGB art to 2400x2400 @ 300 DPI gallery print."""
    up = np.stack([bandlimited_upsample_2d(img_rgb[:, :, c], out_size=2160) for c in range(3)], axis=2)
    up = np.clip(up, 0.0, 1.0)
    canvas = np.ones((2400, 2400, 3), dtype=np.float32) * 0.97
    # Crisp 2px dark hairline border around the 2160x2160 artwork
    canvas[88:2252, 118:2282] = 0.14
    canvas[90:2250, 120:2280] = up
    Image.fromarray((canvas * 255).astype(np.uint8)).save(out_path, dpi=(300, 300))


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 7: ESCAPING THE EVOFLOW128 DECODER GRAVITY WELL (device={device}) ===", flush=True)

    # Load 4-domain reference anthology + MWS + Stage 1 bundle
    sp = load_4domain_anthology_128(n_per_domain=150, n_test_per=40, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    mws_256 = RotationInvariantMWS2D(H=256, W=256, J=3, L=6, device=device)

    bundle = torch.load(os.path.join(TRACK_AA_DIR, "evoflow128_bundle.pt"), map_location="cpu", weights_only=False)
    disc = bundle["disc"]
    K = disc["n_modes"]
    evoflow = EvoFlow128UNet(cond_ch=K + 7, base=32).to(device)
    evoflow.load_state_dict(bundle["model_state"])
    evoflow.eval()

    Phi_tr = extract_oriented_blueprint_128(all_tr, mws_128, disc, device=device, bs=32).cpu()
    X_modes = Phi_tr.numpy()[:, :K].mean(axis=(2, 3))  # (600, 20)
    mu_tr = X_modes.mean(axis=0).astype(np.float32)
    sd_tr = (X_modes.std(axis=0) + 1e-6).astype(np.float32)
    ref_vecs_z = (X_modes - mu_tr) / sd_tr
    mu_tr_t = torch.from_numpy(mu_tr).to(device)
    sd_tr_t = torch.from_numpy(sd_tr).to(device)
    ref_vecs_z_t = torch.from_numpy(ref_vecs_z).float().to(device)

    pca = PCA(n_components=K).fit(ref_vecs_z)
    c_glob = Phi_tr.mean(dim=0, keepdim=True)
    corr_m = np.corrcoef(X_modes.T); np.fill_diagonal(corr_m, 1.0)
    mode_e = X_modes.mean(axis=0)

    # Discover forbidden holes on Cats (Y, RG, BY) for selective hole injection
    cats_y, cats_rg, cats_by = [list(x) for x in zip(*[rgb_to_opponent(im) for im in sp["cats"][0][:80]])]
    hole_cY  = discover_depleted_holes_on_sphere(cats_y,  mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=801)
    hole_cRG = discover_depleted_holes_on_sphere(cats_rg, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=802)
    hole_cBY = discover_depleted_holes_on_sphere(cats_by, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=803)

    # =========================================================================
    # PART 1: EXACT APPLES-TO-APPLES 20-ARTWORK GRAVITY-WELL ESCAPE SWEEP (128x128)
    # =========================================================================
    print("\n[1/2] Running exact 20-Artwork Gravity-Well Escape Sweep (EvoFlow128 vs. Decoder-Free)...", flush=True)
    rng = np.random.default_rng(42)
    yy, xx = np.meshgrid(np.linspace(-1, 1, 16), np.linspace(-1, 1, 16), indexing="ij")
    rr = np.sqrt(xx**2 + yy**2); ang = np.arctan2(yy, xx)

    # Construct 20 distinct orthogonal blueprints in PCs 4..18 with rich oriented S1 flow + chiaroscuro!
    sweep_phis = []
    for k in range(20):
        coef = rng.normal(0, 1, size=14)
        coef /= (np.linalg.norm(coef) + 1e-8)
        dvec = coef @ pca.components_[4:18]
        dvec /= (np.linalg.norm(dvec) + 1e-8)
        ph = c_glob.clone()
        freq = 1.2 + 0.25 * (k % 5)
        phase = k * 0.7
        wm = torch.from_numpy(np.cos(freq * xx + phase) * np.sin(freq * yy - phase)).float()[None, None]
        # Pure positive mode activations targeting a bold orthogonal subspace excursion + anti-centroid shift!
        ph[:, :K] = F.relu(0.35 * ph[:, :K] + 4.8 * torch.from_numpy(sd_tr * dvec).float()[None, :, None, None] * (0.75 + 0.85 * wm))
        # Distinct oriented S1 flow fields (vortices / hyperbolic / diagonal waves)
        th_flow = (1.5 + 0.5 * (k % 4)) * ang + phase + 1.2 * rr * (1 if k % 2 == 0 else -1)
        ph[:, K + 0] = 0.34 * torch.from_numpy(np.cos(2.0 * th_flow)).float()
        ph[:, K + 1] = 0.34 * torch.from_numpy(np.sin(2.0 * th_flow)).float()
        ph[:, K + 2] = 0.36 * torch.from_numpy(np.cos(2.0 * (th_flow + 0.4))).float()
        ph[:, K + 3] = 0.36 * torch.from_numpy(np.sin(2.0 * (th_flow + 0.4))).float()
        # Bold chiaroscuro macro color planes (high contrast -> strong Anti-Fog!)
        ph[:, K + 4] = torch.clamp(0.50 + 0.42 * wm[0, 0], 0.06, 0.94)
        ph[:, K + 5] = 0.30 * torch.from_numpy(np.sin(freq * ang + phase)).float()
        ph[:, K + 6] = 0.30 * torch.from_numpy(np.cos(freq * ang - phase)).float()
        sweep_phis.append(ph)

    # 1A. Render the 20 blueprints with EvoFlow128 (Stage 1 learned decoder baseline)
    evo_imgs = []
    for i0 in range(0, 20, 5):
        bp = torch.cat(sweep_phis[i0:i0 + 5], dim=0)
        evo_imgs.extend(sample_dual_evoflow_ode(
            evoflow, phi_pos=bp, phi_neg=c_glob.repeat(5, 1, 1, 1),
            s_pos=2.6, s_neg=1.1, steps=36, neg_t_end=0.75, apg_eta=0.06, seed=8100 + i0, device=device,
        ))
    evoflow.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 1B. Render the EXACT SAME 20 blueprints with Decoder-Free Multi-Scale Autoseed (Zero NN!)
    df_imgs = []
    for i0 in range(0, 20, 5):
        bp = torch.cat(sweep_phis[i0:i0 + 5], dim=0)
        df_imgs.extend(synthesize_decoder_free_batch(
            bp, mws_128, disc, mu_tr_t, sd_tr_t,
            H=128, W=128, steps=200, lr=0.09, decay=1.22,
            w_mode=4.8, w_z_global=2.8, w_ori=4.8, w_col=32.0, w_1f=0.45,
            extra_repel_z=ref_vecs_z_t, w_repel=3.2,
            seed=9100 + i0, device=device,
        ))

    # Measure EXACT Gravity-Well Retention & Orthogonal Subspace Fidelity!
    Phi_in = torch.cat(sweep_phis, dim=0)[:, :K].mean(dim=(2, 3)).numpy()
    Phi_evo = extract_oriented_blueprint_128(evo_imgs, mws_128, disc, device=device, bs=10).cpu().numpy()[:, :K].mean(axis=(2, 3))
    Phi_df  = extract_oriented_blueprint_128(df_imgs,  mws_128, disc, device=device, bs=10).cpu().numpy()[:, :K].mean(axis=(2, 3))

    Z_in  = (Phi_in  - mu_tr) / sd_tr
    Z_evo = (Phi_evo - mu_tr) / sd_tr
    Z_df  = (Phi_df  - mu_tr) / sd_tr

    marg_in, marg_evo, marg_df = [], [], []
    for k in range(1, 20):
        marg_in.append(round(float(np.min(np.linalg.norm(Z_in[:k]  - Z_in[k:k+1],  axis=1))) / math.sqrt(K), 4))
        marg_evo.append(round(float(np.min(np.linalg.norm(Z_evo[:k] - Z_evo[k:k+1], axis=1))) / math.sqrt(K), 4))
        marg_df.append(round(float(np.min(np.linalg.norm(Z_df[:k]  - Z_df[k:k+1],  axis=1))) / math.sqrt(K), 4))

    ret_evo = float(np.mean(marg_evo) / max(float(np.mean(marg_in)), 1e-6))
    ret_df  = float(np.mean(marg_df)  / max(float(np.mean(marg_in)), 1e-6))

    # Orthogonal subspace (PCs 4..18) projection fidelity & energy!
    P_ortho = pca.components_[4:18].T  # (20, 14)
    O_in  = Z_in  @ P_ortho
    O_evo = Z_evo @ P_ortho
    O_df  = Z_df  @ P_ortho
    r_ortho_evo = float(np.corrcoef(O_in.ravel(), O_evo.ravel())[0, 1])
    r_ortho_df  = float(np.corrcoef(O_in.ravel(), O_df.ravel())[0, 1])
    r_all_evo   = float(np.corrcoef(Z_in.ravel(), Z_evo.ravel())[0, 1])
    r_all_df    = float(np.corrcoef(Z_in.ravel(), Z_df.ravel())[0, 1])
    # Effective rank of the 20 rendered artworks in Z-space!
    ev_evo_rank90 = int(np.searchsorted(np.cumsum(PCA(n_components=20).fit(Z_evo).explained_variance_ratio_), 0.90) + 1)
    ev_df_rank90  = int(np.searchsorted(np.cumsum(PCA(n_components=20).fit(Z_df).explained_variance_ratio_),  0.90) + 1)

    # Audit ALL 20 EvoFlow vs 20 Decoder-Free images under the exact Stage 1 Open-World Anti-Fog Auditor!
    evo_dict = {f"Evo_{k:02d}": evo_imgs[k] for k in range(20)}
    df_dict  = {f"DF_{k:02d}":  df_imgs[k]  for k in range(20)}
    aud_evo, _ = visual_open_world_audit(evo_dict, mws_128, disc, ref_vecs_z, mu_tr, sd_tr, hole_cY, device=device)
    aud_df,  _ = visual_open_world_audit(df_dict,  mws_128, disc, ref_vecs_z, mu_tr, sd_tr, hole_cY, device=device)

    def _agg(aud):
        keys = ["knn5_ood_dist", "novelty", "anti_fog_contrast", "spectral_slope", "natural_1f", "spatial_coherence", "coherence", "visionary_score"]
        return {k: round(float(np.mean([v[k] for v in aud.values()])), 4) for k in keys}

    agg_evo = _agg(aud_evo)
    agg_df  = _agg(aud_df)
    print(f"  EvoFlow128   (20-sweep): Retention={ret_evo:.3f}x | Ortho-r={r_ortho_evo:+.3f} | Rank90={ev_evo_rank90:2d} | kNN5={agg_evo['knn5_ood_dist']:.3f} | Coh={agg_evo['coherence']:.3f} | V={agg_evo['visionary_score']:.3f}", flush=True)
    print(f"  Decoder-Free (20-sweep): Retention={ret_df:.3f}x | Ortho-r={r_ortho_df:+.3f} | Rank90={ev_df_rank90:2d} | kNN5={agg_df['knn5_ood_dist']:.3f} | Coh={agg_df['coherence']:.3f} | V={agg_df['visionary_score']:.3f}", flush=True)

    # =========================================================================
    # PART 2: 6 NATIVE 256x256 GALLERY-GRADE VISIONARY ARTWORKS (ZERO NN!)
    # =========================================================================
    print("\n[2/2] Synthesizing 6 Native 256x256 Gallery-Grade Visionary Artworks (Zero-NN + 300-DPI prints)...", flush=True)
    yy32, xx32 = np.meshgrid(np.linspace(-1, 1, 32), np.linspace(-1, 1, 32), indexing="ij")
    rr32 = np.sqrt(xx32**2 + yy32**2); ang32 = np.arctan2(yy32, xx32)
    c_glob_32 = F.interpolate(c_glob, size=(32, 32), mode="bilinear", align_corners=False)

    # Reference iconic painting & flower at 256x256 for V4 (What Remains) and V6 (Botanical Flow)
    verm_256 = load_painting_face_crop(os.path.join(HUMAN_DIR, "pearl_earring.jpg"), (200, 155, 740, 695), size=256)
    flw_128 = sp["flowers"][1][7]
    flw_256 = np.asarray(Image.fromarray((flw_128 * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0

    with torch.no_grad():
        V_m_d = torch.from_numpy(np.stack([m["vec"] for m in disc["modes"]], axis=0)).float().to(device)
        ch_mu_d = disc["ch_mu"].float().to(device)
        ch_sd_d = disc["ch_sd"].float().to(device)
        t_verm = torch.from_numpy(verm_256).permute(2, 0, 1)[None].to(device)
        t_flw  = torch.from_numpy(flw_256).permute(2, 0, 1)[None].to(device)
        phi_verm_32, _, _ = differentiable_phi27(t_verm, mws_256, V_m_d, ch_mu_d, ch_sd_d, out_grid=32)
        phi_flw_32,  _, _ = differentiable_phi27(t_flw,  mws_256, V_m_d, ch_mu_d, ch_sd_d, out_grid=32)
        phi_verm_32 = phi_verm_32.cpu()
        phi_flw_32  = phi_flw_32.cpu()

    gallery_specs = []

    # --- V1: Debussy Cross-Layer Split (Sharp Macro Architecture + Dissolved Orthogonal/Hole Micro-Filigree) ---
    d_v1 = 0.55 * pca.components_[5] - 0.50 * pca.components_[8] + 0.45 * pca.components_[11] - 0.45 * pca.components_[14]
    d_v1 /= np.linalg.norm(d_v1) + 1e-8
    ph_v1 = c_glob_32.clone()
    arch_wave = np.cos(2.6 * xx32 + 1.4 * np.sin(2.0 * yy32)) * np.cos(1.8 * rr32)
    ph_v1[:, :K] = F.relu(ph_v1[:, :K] + 3.4 * torch.from_numpy(sd_tr * d_v1).float()[None, :, None, None] * (0.75 + 0.70 * torch.from_numpy(arch_wave).float()[None, None]))
    th1 = 1.5 * ang32 + 2.2 * rr32
    ph_v1[:, K + 0] = 0.30 * torch.from_numpy(np.cos(2.0 * th1)).float()
    ph_v1[:, K + 1] = 0.30 * torch.from_numpy(np.sin(2.0 * th1)).float()
    ph_v1[:, K + 2] = 0.36 * torch.from_numpy(np.cos(2.0 * (ang32 - 1.2 * rr32))).float()
    ph_v1[:, K + 3] = 0.36 * torch.from_numpy(np.sin(2.0 * (ang32 - 1.2 * rr32))).float()
    # Nocturne cobalt / gilded amber chiaroscuro
    ph_v1[:, K + 4] = torch.from_numpy(0.48 + 0.36 * arch_wave).float()
    ph_v1[:, K + 5] = torch.from_numpy(0.24 * np.sin(2.2 * xx32 - 1.5 * yy32)).float()
    ph_v1[:, K + 6] = torch.from_numpy(-0.26 * np.cos(1.8 * xx32 + 2.2 * yy32)).float()
    gallery_specs.append((
        "V1_Debussy_CrossLayer",
        ph_v1,
        lambda S, dv: torch.sigmoid(4.0 * torch.cos(2.4 * torch.linspace(-1, 1, S, device=dv)[None, :] + 1.8 * torch.linspace(-1, 1, S, device=dv)[:, None]))[None, None] * 0.65,
        0.55, 7101,
    ))

    # --- V2: True 18-D Orthogonal Cathedral (Pure Deep Orthogonal Subspace PCs 6, 9, 12, 15, 17) ---
    d_v2 = 0.45 * pca.components_[6] + 0.45 * pca.components_[9] - 0.45 * pca.components_[12] + 0.45 * pca.components_[15] - 0.42 * pca.components_[17]
    d_v2 /= np.linalg.norm(d_v2) + 1e-8
    ph_v2 = c_glob_32.clone()
    cath = np.cos(3.0 * ang32 + 2.8 * rr32) * np.exp(-0.45 * rr32**2) + 0.5 * np.sin(3.2 * xx32)
    ph_v2[:, :K] = F.relu(ph_v2[:, :K] + 3.8 * torch.from_numpy(sd_tr * d_v2).float()[None, :, None, None] * (0.85 + 0.65 * torch.from_numpy(cath).float()[None, None]))
    th2 = 2.0 * ang32 + 0.5 * math.pi
    ph_v2[:, K + 0] = 0.34 * torch.from_numpy(np.cos(2.0 * th2)).float()
    ph_v2[:, K + 1] = 0.34 * torch.from_numpy(np.sin(2.0 * th2)).float()
    ph_v2[:, K + 2] = 0.34 * torch.from_numpy(np.cos(2.0 * (ang32 + 1.8 * rr32))).float()
    ph_v2[:, K + 3] = 0.34 * torch.from_numpy(np.sin(2.0 * (ang32 + 1.8 * rr32))).float()
    ph_v2[:, K + 4] = torch.from_numpy(np.clip(0.50 + 0.32 * cath, 0.10, 0.90)).float()
    ph_v2[:, K + 5] = torch.from_numpy(0.25 * np.cos(3.0 * ang32 - 2.0 * rr32)).float()
    ph_v2[:, K + 6] = torch.from_numpy(0.25 * np.sin(3.0 * ang32 + 1.6 * rr32)).float()
    gallery_specs.append(("V2_Ortho18_Cathedral", ph_v2, None, 0.0, 7102))

    # --- V3: Multi-Scale PMI-Negative Graft (3 Maximally Anti-Correlated Modes in Hyperbolic Planes) ---
    i1, i2 = np.unravel_index(np.argmin(corr_m), corr_m.shape)
    i3 = int(np.argmin(corr_m[i1] + corr_m[i2]))
    ph_v3 = torch.zeros_like(c_glob_32)
    z1 = 1.0 / (1.0 + np.exp(-6.0 * (0.55 - rr32 + 0.18 * np.cos(3.0 * ang32))))
    z2 = (1.0 - z1) * (1.0 / (1.0 + np.exp(-5.0 * (xx32 + 0.35 * np.sin(2.5 * yy32)))))
    z3 = np.clip(1.0 - z1 - z2, 0.0, 1.0)
    for zm, idx in zip([z1, z2, z3], [int(i1), int(i2), int(i3)]):
        ph_v3[:, idx:idx + 1] = 3.2 * float(mode_e[idx] + 0.28) * torch.from_numpy(zm).float()[None, None]
    # Counter-rotating oriented S1 flows in the 3 territories!
    th3 = z1 * (ang32 + 0.78) + z2 * (0.35) + z3 * (-0.95)
    ph_v3[:, K + 0] = 0.34 * torch.from_numpy(np.cos(2.0 * th3)).float()
    ph_v3[:, K + 1] = 0.34 * torch.from_numpy(np.sin(2.0 * th3)).float()
    ph_v3[:, K + 2] = 0.34 * torch.from_numpy(np.cos(2.0 * (th3 + 0.6))).float()
    ph_v3[:, K + 3] = 0.34 * torch.from_numpy(np.sin(2.0 * (th3 + 0.6))).float()
    ph_v3[:, K + 4] = torch.from_numpy(0.84 * z1 + 0.16 * z2 + 0.50 * z3).float()
    ph_v3[:, K + 5] = torch.from_numpy(0.26 * z1 - 0.24 * z3 + 0.08 * z2).float()
    ph_v3[:, K + 6] = torch.from_numpy(-0.26 * z2 + 0.26 * z3 - 0.08 * z1).float()
    gallery_specs.append(("V3_PMI_Negative_Graft", ph_v3, None, 0.0, 7103))

    # --- V4: "What Remains" Vermeer (Top-8 Dominant Natural Modes Stripped, 12 Weak Amplified, Zero-NN!) ---
    top8 = np.argsort(-mode_e)[:8]
    weak12 = np.argsort(-mode_e)[8:]
    ph_v4 = phi_verm_32.clone()
    ph_v4[:, top8] = 0.02 * ph_v4[:, top8]
    ph_v4[:, weak12] = 3.40 * ph_v4[:, weak12]
    # Keep Vermeer's dramatic chiaroscuro luminance & oriented silhouette, shift chroma into cerulean/gold complementarity
    ph_v4[:, K + 5] = -0.85 * phi_verm_32[:, K + 6]
    ph_v4[:, K + 6] = +0.85 * phi_verm_32[:, K + 5]
    gallery_specs.append(("V4_WhatRemains_Vermeer", ph_v4, None, 0.0, 7104))

    # --- V5: Forbidden-Hole Nautilus (Selective ~42% S^27 Depleted Hole Pockets inside Logarithmic Ribs) ---
    d_v5 = -0.50 * pca.components_[4] + 0.50 * pca.components_[7] - 0.50 * pca.components_[10] + 0.50 * pca.components_[13]
    d_v5 /= np.linalg.norm(d_v5) + 1e-8
    ph_v5 = c_glob_32.clone()
    spiral = np.cos(2.0 * ang32 + 4.2 * np.log(rr32 + 0.22))
    ph_v5[:, :K] = F.relu(ph_v5[:, :K] + 3.0 * torch.from_numpy(sd_tr * d_v5).float()[None, :, None, None] * (0.7 + 0.6 * torch.from_numpy(spiral).float()[None, None]))
    th5 = ang32 + 1.15
    ph_v5[:, K + 0] = 0.34 * torch.from_numpy(np.cos(2.0 * th5)).float()
    ph_v5[:, K + 1] = 0.34 * torch.from_numpy(np.sin(2.0 * th5)).float()
    ph_v5[:, K + 2] = 0.34 * torch.from_numpy(np.cos(2.0 * (ang32 + 0.4))).float()
    ph_v5[:, K + 3] = 0.34 * torch.from_numpy(np.sin(2.0 * (ang32 + 0.4))).float()
    ph_v5[:, K + 4] = torch.from_numpy(0.50 + 0.34 * spiral).float()
    ph_v5[:, K + 5] = torch.from_numpy(0.24 * np.sin(2.0 * ang32 + 3.5 * np.log(rr32 + 0.22))).float()
    ph_v5[:, K + 6] = torch.from_numpy(-0.24 * np.cos(1.0 * ang32 - 3.0 * np.log(rr32 + 0.22))).float()
    def _nautilus_mask(S, dv):
        y, x = torch.meshgrid(torch.linspace(-1, 1, S, device=dv), torch.linspace(-1, 1, S, device=dv), indexing="ij")
        r = torch.sqrt(x * x + y * y); a = torch.atan2(y, x)
        return torch.sigmoid(4.5 * torch.cos(2.0 * a + 4.2 * torch.log(r + 0.22)))[None, None] * 0.85
    gallery_specs.append(("V5_ForbiddenHole_Nautilus", ph_v5, _nautilus_mask, 0.85, 7105))

    # --- V6: Anti-Cat x Botanical Rupture (Flower Oriented Radial Flow + Forbidden-Hole Core) ---
    d_v6 = 0.50 * pca.components_[5] + 0.50 * pca.components_[10] - 0.50 * pca.components_[14] + 0.50 * pca.components_[16]
    d_v6 /= np.linalg.norm(d_v6) + 1e-8
    ph_v6 = phi_flw_32.clone()
    ph_v6[:, :K] = F.relu(0.25 * c_glob_32[:, :K] + 3.3 * torch.from_numpy(sd_tr * d_v6).float()[None, :, None, None] * (0.8 + 0.5 * torch.from_numpy(np.cos(5.0 * ang32) * (1.0 - rr32 * 0.4)).float()[None, None]))
    # Keep vivid flower oriented radial geometry, intensify chiaroscuro & jewel palette
    ph_v6[:, K + 4] = torch.clamp(0.50 + 1.35 * (phi_flw_32[:, K + 4] - phi_flw_32[:, K + 4].mean()), 0.08, 0.92)
    ph_v6[:, K + 5] = -0.90 * phi_flw_32[:, K + 5] + 0.14 * torch.from_numpy(np.cos(5.0 * ang32)).float()
    ph_v6[:, K + 6] = +0.90 * phi_flw_32[:, K + 6] + 0.14 * torch.from_numpy(np.sin(5.0 * ang32)).float()
    def _core_mask(S, dv):
        y, x = torch.meshgrid(torch.linspace(-1, 1, S, device=dv), torch.linspace(-1, 1, S, device=dv), indexing="ij")
        r = torch.sqrt(x * x + y * y)
        return torch.sigmoid(5.0 * (0.68 - r))[None, None] * 0.85
    gallery_specs.append(("V6_AntiCat_Botanical", ph_v6, _core_mask, 0.75, 7106))

    gallery_256 = {}
    gallery_128 = {}
    for nm, ph, mfn, wh, sd in gallery_specs:
        t1 = time.time()
        # Boost macro contrast & jewel chroma directly on the target opponent planes
        ph_hi = ph.clone()
        y_t = ph_hi[:, K + 4]
        y_t = torch.clamp(0.50 + 1.35 * (y_t - y_t.mean()), 0.05, 0.95)
        ph_hi[:, K + 4] = y_t
        ph_hi[:, K + 5] = torch.clamp(ph_hi[:, K + 5] * 1.35, -0.45, 0.45)
        ph_hi[:, K + 6] = torch.clamp(ph_hi[:, K + 6] * 1.35, -0.45, 0.45)
        im256 = synthesize_decoder_free_batch(
            ph_hi, mws_256, disc, mu_tr_t, sd_tr_t,
            H=256, W=256, steps=220, lr=0.085, decay=1.24,
            w_mode=4.4, w_z_global=2.4, w_ori=5.5, w_col=36.0, w_1f=0.45,
            hole_cfg_tuple=(hole_cY, hole_cRG, hole_cBY), hole_mask_fn=mfn, w_hole=wh,
            extra_repel_z=ref_vecs_z_t, w_repel=2.8,
            seed=sd, device=device,
        )[0]
        gallery_256[nm] = im256
        im128 = np.asarray(Image.fromarray((im256 * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        gallery_128[nm] = im128
        save_framed_300dpi_print(im256, os.path.join(PRINTS_DIR, f"{nm}_2400px_300dpi.png"))
        print(f"  Rendered {nm:26s} @ 256x256 -> 2400px 300-DPI print ({time.time() - t1:.1f}s)", flush=True)

    # Audit all 6 Gallery artworks + Controls + Stage 1 EvoFlow exemplar on the exact Open-World Anti-Fog Auditor!
    im_noise = np.random.default_rng(7002).uniform(0.0, 1.0, size=(128, 128, 3)).astype(np.float32)
    # Create uniform centroid fog control
    im_fog = np.full((128, 128, 3), 0.48, dtype=np.float32) + np.random.default_rng(7003).normal(0, 0.015, (128, 128, 3)).astype(np.float32)
    im_fog = np.clip(im_fog, 0.0, 1.0)
    audit_pool = {
        "Real_Cat": sp["cats"][1][0],
        "Real_Human": sp["humans"][1][0],
        "Real_Flower": sp["flowers"][1][7],
        "Control_MuddyFog": im_fog,
        "Control_WhiteNoise": im_noise,
        "EvoFlow_OrthoBest": evo_imgs[int(np.argmax([aud_evo[f"Evo_{k:02d}"]["visionary_score"] for k in range(20)]))],
        **gallery_128,
    }
    gal_audit, _ = visual_open_world_audit(audit_pool, mws_128, disc, ref_vecs_z, mu_tr, sd_tr, hole_cY, device=device)

    print("\n  === STAGE 7 OPEN-WORLD ANTI-FOG GALLERY AUDIT ===")
    print(f"  {'Piece':26s} | {'kNN5':>6s} | {'Nov':>5s} | {'AntiFog':>7s} | {'1/f':>5s} | {'Coh':>5s} | {'Hole':>6s} | {'V-Score':>7s}")
    for nm, r in gal_audit.items():
        print(f"  {nm:26s} | {r['knn5_ood_dist']:6.3f} | {r['novelty']:5.3f} | {r['anti_fog_contrast']:7.3f} | {r['spectral_slope']:5.2f} | {r['coherence']:5.3f} | {r['hole_align']:+6.3f} | {r['visionary_score']:7.3f}", flush=True)

    # Save JSON report
    out_json = dict(
        runtime_sec=round(time.time() - t0, 1),
        sweep20_gravity_well_test=dict(
            evoflow128_novelty_retention=round(ret_evo, 4),
            decoder_free_novelty_retention=round(ret_df, 4),
            retention_gain_ratio=round(ret_df / max(ret_evo, 1e-6), 3),
            evoflow128_ortho18_r=round(r_ortho_evo, 4),
            decoder_free_ortho18_r=round(r_ortho_df, 4),
            evoflow128_all20_r=round(r_all_evo, 4),
            decoder_free_all20_r=round(r_all_df, 4),
            evoflow128_eff_rank90=ev_evo_rank90,
            decoder_free_eff_rank90=ev_df_rank90,
            marg_novelty_blueprint=marg_in,
            marg_novelty_evoflow128=marg_evo,
            marg_novelty_decoder_free=marg_df,
            evoflow128_mean_audit=agg_evo,
            decoder_free_mean_audit=agg_df,
        ),
        gallery256_audit=gal_audit,
    )
    json_path = os.path.join(OUT_DIR, "stage7_vision_escape_gravity_well.json")
    with open(json_path, "w") as f:
        json.dump(out_json, f, indent=2)

    # =========================================================================
    # FIGURE 1: SCIENTIFIC GRAVITY-WELL ESCAPE & FRONTIER PLOT
    # =========================================================================
    fig = plt.figure(figsize=(16.0, 10.5), dpi=160)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.15, 0.85, 1.05], hspace=0.36, wspace=0.20)
    fig.suptitle(
        f"Stage 7: Escaping the EvoFlow128 Decoder Gravity Well — Zero-NN Multi-Scale Autoseed Art "
        f"(Retention: {ret_evo:.2f}x -> {ret_df:.2f}x, Ortho-18 r: {r_ortho_evo:+.2f} -> {r_ortho_df:+.2f})",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # Row 0: 6 Native 256x256 Gallery Masterpieces!
    gal_names = list(gallery_256.keys())
    for i, nm in enumerate(gal_names):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(gallery_256[nm])
        r = gal_audit[nm]
        ax.set_title(f"{nm.replace('_', ' ')}\nV={r['visionary_score']:.2f} | kNN={r['knn5_ood_dist']:.2f} | Coh={r['coherence']:.2f}",
                     fontsize=7.6, fontweight="bold")
        ax.axis("off")

    # Row 1: Visual Side-by-Side Comparison of 3 Identical Orthogonal Blueprints (EvoFlow128 vs. Decoder-Free!)
    pick_ks = [0, 5, 12]
    for j, k in enumerate(pick_ks):
        ax_e = fig.add_subplot(gs[1, 2 * j])
        ax_e.imshow(evo_imgs[k])
        ae = aud_evo[f"Evo_{k:02d}"]
        ax_e.set_title(f"EvoFlow128 #{k+1}\nkNN={ae['knn5_ood_dist']:.2f}, V={ae['visionary_score']:.2f}", fontsize=7.5, color="#b22222")
        ax_e.axis("off")

        ax_d = fig.add_subplot(gs[1, 2 * j + 1])
        ax_d.imshow(df_imgs[k])
        ad = aud_df[f"DF_{k:02d}"]
        ax_d.set_title(f"Decoder-Free #{k+1}\nkNN={ad['knn5_ood_dist']:.2f}, V={ad['visionary_score']:.2f}", fontsize=7.5, color="#1b7837")
        ax_d.axis("off")

    # Row 2 Left (cols 0..1): Marginal Novelty Decay Curve across 20 Sequential Artworks
    ax_m = fig.add_subplot(gs[2, 0:2])
    ks = np.arange(2, 21)
    ax_m.plot(ks, marg_in,  "k--", lw=1.8, label=f"Target Orthogonal Blueprints (1.00x)")
    ax_m.plot(ks, marg_df,  "-o", color="#1b7837", lw=2.2, ms=4.5, label=f"Decoder-Free Zero-NN ({ret_df:.2f}x retained)")
    ax_m.plot(ks, marg_evo, "-s", color="#d62728", lw=2.0, ms=4.5, label=f"EvoFlow128 Learned Decoder ({ret_evo:.2f}x retained)")
    ax_m.set_xlabel("Sequential Artwork #k (distinct PC 4..18 blueprints)", fontsize=8.8)
    ax_m.set_ylabel("Marginal Novelty (min dist to #1..k-1)", fontsize=8.8)
    ax_m.set_title("A. Breaking Decoder Exhaustion (20-Artwork Sweep)", fontweight="bold", fontsize=9.8)
    ax_m.legend(fontsize=7.6, loc="upper right")
    ax_m.grid(alpha=0.25)

    # Row 2 Mid (cols 2..3): Orthogonal 18-D Subspace Fidelity Scatter (Blueprint vs Rendered)
    ax_o = fig.add_subplot(gs[2, 2:4])
    ax_o.scatter(O_in.ravel(), O_evo.ravel(), s=16, alpha=0.45, color="#d62728", label=f"EvoFlow128 (r={r_ortho_evo:+.3f}, Rank90={ev_evo_rank90})")
    ax_o.scatter(O_in.ravel(), O_df.ravel(),  s=18, alpha=0.55, color="#1b7837", label=f"Decoder-Free (r={r_ortho_df:+.3f}, Rank90={ev_df_rank90})")
    lim = max(float(np.abs(O_in).max()), float(np.abs(O_df).max())) * 1.08
    ax_o.plot([-lim, lim], [-lim, lim], "k:", lw=1.2)
    ax_o.set_xlim(-lim, lim); ax_o.set_ylim(-lim, lim)
    ax_o.set_xlabel("Requested Orthogonal Subspace Coord (PCs 4..18)", fontsize=8.8)
    ax_o.set_ylabel("Rendered Image Coord (PCs 4..18)", fontsize=8.8)
    ax_o.set_title("B. 18-D Orthogonal Blueprint Fidelity", fontweight="bold", fontsize=9.8)
    ax_o.legend(fontsize=7.6, loc="upper left")
    ax_o.grid(alpha=0.25)

    # Row 2 Right (cols 4..5): Open-World Anti-Fog Frontier (Novelty vs Coherence)
    ax_f = fig.add_subplot(gs[2, 4:6])
    # Plot 20 EvoFlow + 20 Decoder-Free sweep clouds
    ax_f.scatter([v["novelty"] for v in aud_evo.values()], [v["coherence"] for v in aud_evo.values()],
                 s=26, color="#d62728", alpha=0.35, label="EvoFlow128 20-sweep")
    ax_f.scatter([v["novelty"] for v in aud_df.values()], [v["coherence"] for v in aud_df.values()],
                 s=28, color="#1b7837", alpha=0.45, label="Decoder-Free 20-sweep")
    # Plot Gallery 256x256 + Controls
    for nm, r in gal_audit.items():
        if nm.startswith("Real_"):
            c, mk, sz = "#1f77b4", "o", 70
        elif nm.startswith("Control_"):
            c, mk, sz = "#555555", "X", 85
        elif nm.startswith("EvoFlow"):
            c, mk, sz = "#d62728", "s", 80
        else:
            c, mk, sz = "#006d2c", "*", 150
        ax_f.scatter(r["novelty"], r["coherence"], color=c, marker=mk, s=sz, edgecolors="black", linewidths=0.5, zorder=5)
        short_nm = nm.replace("Control_", "").replace("V", "V").split("_")[0] if nm.startswith("V") else nm.replace("Control_", "").replace("Real_", "")
        ax_f.annotate(short_nm, (r["novelty"], r["coherence"]), xytext=(4, 3), textcoords="offset points", fontsize=7.3, fontweight="bold")
    ax_f.set_xlim(-0.02, 1.02); ax_f.set_ylim(-0.02, 1.02)
    ax_f.set_xlabel("Open-World OOD Novelty (k-NN5 to 4 Domains)", fontsize=8.8)
    ax_f.set_ylabel("Anti-Fog & 1/f Structural Coherence", fontsize=8.8)
    ax_f.set_title("C. Open-World Anti-Fog Visionary Frontier", fontweight="bold", fontsize=9.8)
    ax_f.legend(fontsize=7.3, loc="lower left")
    ax_f.grid(alpha=0.25)

    fig_path = os.path.join(OUT_DIR, "stage7_vision_escape_gravity_well.png")
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved Stage 7 JSON -> {json_path}", flush=True)
    print(f"Saved Stage 7 Figure -> {fig_path}", flush=True)
    print(f"Total runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
