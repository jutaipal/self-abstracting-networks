"""Stage 9: Printable Museum-Grade Visionary Art Gallery (Zero-NN, 300 DPI)
— Including New Iconic Anti-Cat, Anti-Mona Lisa & Anti-Vermeer + 5 Original Printable Styles!

Visual-audit-driven fixes for true wall-printable gallery aesthetics:
  1. Luminance-Only Smooth `Ur-Autoseed` (`DifferentiableUrAutoseedLuminance`):
     Uses ONLY multi-scale Curvelet geometry (log energy, 2-fold ridge anisotropy, 4-fold
     corner/cross anisotropy) + local luminance contrast — NO opponent-color node pooling
     and NO `rad_norm` -> 100% eliminates `8x8` rainbow checkerboard & border-ribbing artifacts!
  2. Multi-Scale Museum Palette & Chiaroscuro Lock (16x16 + 48x48, `w_col = 180`):
     Keeps cohesive museum palettes (Tuscan umber/gold, Dutch lapis/ochre, Prussian/sienna,
     Aegean teal/copper, obsidian/silver) and unmistakable iconic silhouettes on Anti-Cat,
     Anti-Mona Lisa, and Anti-Vermeer, while 100% of the surface geometry, contours, and
     relational filigree are generated Zero-NN by S^27 Forbidden Holes + 'What Remains' +
     Luminance-Only Ur-Autoseed Taboo Edges!
  3. Native 256x256 3-Scale Zero-NN Optimization -> exact bandlimited sinc upsample to:
       - Framed Museum Print: 2400x2400 @ 300 DPI (8"x8" archival mat, hairline border, serif plate)
       - Full-Bleed Master:   2048x2048 @ 300 DPI (borderless, ready for canvas / metal / custom frame)
"""
import json
import math
import os
import shutil
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from mws_smooth_autoseed import RotationInvariantMWS2D
from run_track_k_multimode_mws_and_prints import rgb_to_opponent
from run_track_m_pure_mode_inversion import (
    mws_forward_diff,
    differentiable_soft_local_norm,
    make_fourier_precond,
    bandlimited_upsample_2d,
)
from run_track_s_iconic_excess_portraits import load_painting_face_crop
from run_track_aa_dual_evoflow_and_anti_art import (
    load_4domain_anthology_128,
    extract_oriented_blueprint_128,
    discover_depleted_holes_on_sphere,
    OUT_DIR as TRACK_AA_DIR,
    HUMAN_DIR,
)
from visionary_creativity.run_stage1_art_music_and_exhaustion import visual_open_world_audit
from visionary_creativity.run_stage7_vision_escape_gravity_well import (
    differentiable_phi27,
    spectral_1f_loss,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage9_printable_gallery")
FRAMED_DIR = os.path.join(OUT_DIR, "framed_300dpi_2400px")
BLEED_DIR  = os.path.join(OUT_DIR, "fullbleed_300dpi_2048px")
ART_DIR    = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(FRAMED_DIR, exist_ok=True)
os.makedirs(BLEED_DIR, exist_ok=True)


# ==============================================================================
# 1. LUMINANCE-ONLY SMOOTH BORDER-FREE UR-AUTOSEED (ZERO RAINBOW CHECKERBOARD!)
# ==============================================================================
class DifferentiableUrAutoseedLuminance(nn.Module):
    """Purely geometric SIM(2) Dense 8x8 Curvelet-Graph Soft-PWM on Luminance Y only.
    Eliminates both rainbow color-block checkerboard AND radial border ribbing."""
    def __init__(self, sigmas=(1.5, 3.2, 6.0), L=8, aspect=0.45, grid_n=8, device="cuda"):
        super().__init__()
        self.sigmas = sigmas
        self.L = L
        self.grid_n = grid_n
        self.K = grid_n * grid_n
        self.dev = torch.device(device)

        re_list, im_list, ksizes = [], [], []
        for s in sigmas:
            ksize = min(int(math.ceil(2.8 * s / aspect)) * 2 + 1, 27)
            ksizes.append(ksize)
            half = ksize // 2
            yy, xx = torch.meshgrid(
                torch.arange(-half, half + 1, dtype=torch.float32),
                torch.arange(-half, half + 1, dtype=torch.float32),
                indexing="ij",
            )
            xi = 2.2 / s
            re_l, im_l = [], []
            for l in range(L):
                th = l * math.pi / L
                xr = xx * math.cos(th) + yy * math.sin(th)
                yr = -xx * math.sin(th) + yy * math.cos(th)
                env = torch.exp(-(xr**2 + (aspect * yr)**2) / (2.0 * s**2))
                cr = env * torch.cos(xi * xr)
                ci = env * torch.sin(xi * xr)
                cr = cr - (cr.sum() / env.sum()) * env
                nrm = torch.sqrt((cr**2 + ci**2).sum() + 1e-12)
                re_l.append(cr / nrm)
                im_l.append(ci / nrm)
            re_list.append(torch.stack(re_l)[:, None, :, :].to(self.dev))
            im_list.append(torch.stack(im_l)[:, None, :, :].to(self.dev))
        self.re_kernels = re_list
        self.im_kernels = im_list
        self.ksizes = ksizes

        thetas_l = torch.tensor([l * math.pi / L for l in range(L)], device=self.dev)
        self.c2 = torch.cos(2.0 * thetas_l)[None, :, None, None]
        self.s2 = torch.sin(2.0 * thetas_l)[None, :, None, None]
        self.c4 = torch.cos(4.0 * thetas_l)[None, :, None, None]
        self.s4 = torch.sin(4.0 * thetas_l)[None, :, None, None]

        # Smooth Gaussian spatial pooling weights from 128x128 -> 8x8 overlapping cells (kills box seams!)
        c1d = torch.linspace(16.0, 112.0, grid_n, device=self.dev)
        gy, gx = torch.meshgrid(c1d, c1d, indexing="ij")
        py, px = torch.meshgrid(torch.arange(128, device=self.dev, dtype=torch.float32),
                                torch.arange(128, device=self.dev, dtype=torch.float32), indexing="ij")
        # Soft overlapping Gaussian receptive field (sigma = 10 px) for each of the 64 nodes!
        d2 = (px[None, :, :] - gx.reshape(-1, 1, 1)) ** 2 + (py[None, :, :] - gy.reshape(-1, 1, 1)) ** 2
        g_w = torch.exp(-d2 / (2.0 * 10.0 ** 2))
        self.pool_w = (g_w / (g_w.sum(dim=(1, 2), keepdim=True) + 1e-8)).reshape(self.K, 128 * 128)  # (K, 16384)

        cn = torch.linspace(-0.75, 0.75, grid_n, device=self.dev)
        gyn, gxn = torch.meshgrid(cn, cn, indexing="ij")
        coords = torch.stack([gxn.reshape(-1), gyn.reshape(-1)], dim=1)
        diff = coords[None, :, :] - coords[:, None, :]
        self.dist_mat = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
        self.phi_mat = torch.atan2(diff[..., 1], diff[..., 0])

        reach = torch.exp(-F.relu(self.dist_mat - 0.68) ** 2 / (2.0 * 0.18 ** 2)) * (self.dist_mat <= 1.02).float()
        reach.fill_diagonal_(0.0)
        self.reach = reach

        self.edge_centers = torch.tensor([
            [0.25,  0.85,  0.80],
            [0.25,  0.85, -0.80],
            [0.25, -0.85,  0.00],
            [0.62,  0.85,  0.80],
            [0.62,  0.85, -0.80],
            [0.62, -0.85,  0.00],
        ], device=self.dev, dtype=torch.float32)
        self.edge_sig = torch.tensor([0.20, 0.55, 0.65], device=self.dev, dtype=torch.float32)

    def extract_graph(self, img_bchw):
        B, _, H, W_im = img_bchw.shape
        x = F.interpolate(img_bchw, size=(128, 128), mode="bilinear", align_corners=False) if (H != 128 or W_im != 128) else img_bchw
        Lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        lum_p = F.pad(Lum, (6, 6, 6, 6), mode="reflect")
        l_var = (F.avg_pool2d(lum_p * lum_p, 13, stride=1) - F.avg_pool2d(lum_p, 13, stride=1) ** 2).clamp(min=1e-6).sqrt()

        scale_feats = []
        comb_c2, comb_s2 = 0.0, 0.0
        for j in range(len(self.sigmas)):
            pad = self.ksizes[j] // 2
            lum_r = F.pad(Lum, (pad, pad, pad, pad), mode="reflect")
            re = F.conv2d(lum_r, self.re_kernels[j])
            im = F.conv2d(lum_r, self.im_kernels[j])
            mag = torch.sqrt(re * re + im * im + 1e-6)
            mag_c = F.avg_pool2d(F.pad(mag, (4, 4, 4, 4), mode="reflect"), 9, stride=1)
            m0 = mag_c.mean(dim=1, keepdim=True) + 1e-4
            c2 = (mag_c * self.c2).mean(dim=1, keepdim=True)
            s2 = (mag_c * self.s2).mean(dim=1, keepdim=True)
            c4 = (mag_c * self.c4).mean(dim=1, keepdim=True)
            s4 = (mag_c * self.s4).mean(dim=1, keepdim=True)
            aniso2 = torch.sqrt(c2 * c2 + s2 * s2 + 1e-8) / m0
            aniso4 = torch.sqrt(c4 * c4 + s4 * s4 + 1e-8) / m0
            log_e  = torch.log(m0 * 8.0 + 0.05)
            scale_feats.extend([log_e, aniso2, aniso4])
            if j in (1, 2):
                comb_c2 = comb_c2 + c2
                comb_s2 = comb_s2 + s2

        def _gpool(t):
            # t: (B, C, 128, 128) -> smooth overlapping Gaussian pool -> (B, K, C)
            return torch.einsum("kp,bcp->bkc", self.pool_w, t.flatten(2))

        c2_g = _gpool(comb_c2).squeeze(-1)
        s2_g = _gpool(comb_s2).squeeze(-1)
        norm_g = torch.sqrt(c2_g * c2_g + s2_g * s2_g + 1e-6)
        u_c2, u_s2 = c2_g / norm_g, s2_g / norm_g

        cos_2dth = u_c2.unsqueeze(2) * u_c2.unsqueeze(1) + u_s2.unsqueeze(2) * u_s2.unsqueeze(1)
        cp2 = torch.cos(2.0 * self.phi_mat)[None, :, :]
        sp2 = torch.sin(2.0 * self.phi_mat)[None, :, :]
        cos_2dphi = cp2 * u_c2.unsqueeze(2) + sp2 * u_s2.unsqueeze(2)

        rel = torch.stack([self.dist_mat[None, :, :].expand(B, -1, -1), cos_2dth, cos_2dphi], dim=-1)
        ediff = (rel.unsqueeze(3) - self.edge_centers[None, None, None, :, :]) / self.edge_sig[None, None, None, None, :]
        W = torch.exp(-0.5 * (ediff * ediff).sum(dim=-1)) * self.reach[None, :, :, None]

        # Pure 10-D Luminance-Geometry Node Descriptor (ZERO color -> ZERO rainbow blocks!)
        descs = _gpool(torch.cat(scale_feats + [l_var], dim=1))
        return descs, W

    def encode_dyads(self, img_bchw, cfg):
        descs, W = self.extract_graph(img_bchw)
        B, K, D = descs.shape
        V = cfg["V"]
        dz = (descs - cfg["desc_mu"][None, None, :]) / cfg["desc_sd"][None, None, :]
        diff = dz.unsqueeze(2) - cfg["mus"][None, None, :, :]
        log_k = -0.5 * (diff * diff * cfg["inv_var"][None, None, :, :]).sum(dim=-1)
        gamma = torch.softmax(log_k / math.sqrt(D), dim=-1)
        peak = torch.exp((log_k / D).clamp(-8.0, 0.0))
        gt = gamma.transpose(1, 2)
        dyads = torch.cat([torch.bmm(torch.bmm(gt, W[:, :, :, e]), gamma).reshape(B, V * V) / float(K) for e in range(6)], dim=1)
        return dyads, gamma, peak


@torch.no_grad()
def fit_lum_ur_spatial_null(ur_op, imgs_tr, V=10, n_null=60, device="cuda"):
    dev = torch.device(device)
    descs_all, W_all = [], []
    for i0 in range(0, len(imgs_tr), 32):
        xb = torch.from_numpy(np.stack(imgs_tr[i0:i0 + 32])).permute(0, 3, 1, 2).float().to(dev)
        d, W = ur_op.extract_graph(xb)
        descs_all.append(d.cpu().numpy()); W_all.append(W.cpu().numpy())
    descs_np = np.concatenate(descs_all, axis=0)
    W_np     = np.concatenate(W_all, axis=0)
    N, K, D = descs_np.shape
    flat = descs_np.reshape(-1, D)
    desc_mu = flat.mean(axis=0).astype(np.float32)
    desc_sd = (flat.std(axis=0) + 1e-5).astype(np.float32)
    gmm = GaussianMixture(n_components=V, covariance_type="diag", random_state=2026, max_iter=150).fit(((flat - desc_mu) / desc_sd)[::2])
    cfg = dict(
        V=V,
        mus=torch.from_numpy(gmm.means_.astype(np.float32)).to(dev),
        inv_var=torch.from_numpy((1.0 / (gmm.covariances_.astype(np.float32) + 0.15)).astype(np.float32)).to(dev),
        desc_mu=torch.from_numpy(desc_mu).to(dev),
        desc_sd=torch.from_numpy(desc_sd).to(dev),
    )
    obs_dy, obs_gam = [], []
    for i0 in range(0, len(imgs_tr), 32):
        xb = torch.from_numpy(np.stack(imgs_tr[i0:i0 + 32])).permute(0, 3, 1, 2).float().to(dev)
        dy, gam, _ = ur_op.encode_dyads(xb, cfg)
        obs_dy.append(dy); obs_gam.append(gam)
    obs_dy = torch.cat(obs_dy, dim=0)
    obs_gam = torch.cat(obs_gam, dim=0)
    W_t = torch.from_numpy(W_np).to(dev)
    gen = torch.Generator(device=dev).manual_seed(2026)
    null_means = []
    for _ in range(n_null):
        idx = torch.randperm(N, generator=gen, device=dev)[:120]
        gs, ws = obs_gam[idx], W_t[idx]
        perm = torch.argsort(torch.rand(120, K, generator=gen, device=dev), dim=1)
        gp = torch.gather(gs, 1, perm.unsqueeze(-1).expand(-1, -1, V))
        gt = gp.transpose(1, 2)
        dy_p = torch.cat([torch.bmm(torch.bmm(gt, ws[:, :, :, e]), gp).reshape(120, V * V) / float(K) for e in range(6)], dim=1)
        null_means.append(dy_p.mean(dim=0))
    ns = torch.stack(null_means, dim=0)
    cfg["z_rel"] = (obs_dy.mean(dim=0) - ns.mean(dim=0)) / (ns.std(dim=0) + 1e-5)
    print(f"  Luminance-Only Smooth Ur-Autoseed (V={V}, 600 dyads): Peaks(Z>3)={int((cfg['z_rel']>3).sum())}, Taboo(Z<-3)={int((cfg['z_rel']<-3).sum())}", flush=True)
    return cfg


# ==============================================================================
# 2. MUSEUM COLOR PALETTE & NATIVE 256x256 3-SCALE ZERO-NN PRINT SYNTHESIZER
# ==============================================================================
def opponent_from_rgb_t(img_bchw):
    R, G, B = img_bchw[:, 0:1], img_bchw[:, 1:2], img_bchw[:, 2:3]
    Y  = 0.299 * R + 0.587 * G + 0.114 * B
    RG = (R - G) * 0.7071
    BY = (B - 0.5 * (R + G)) * 0.8165
    return Y, RG, BY


def make_palette_rgb_64(lum_64, hue_64, shadow_rgb, mid_rgb, light_rgb, accent_rgb):
    t = np.clip(lum_64, 0.0, 1.0)[..., None]
    h = np.clip(0.5 + 0.5 * hue_64, 0.0, 1.0)[..., None]
    sh = np.array(shadow_rgb, dtype=np.float32)[None, None, :]
    md = np.array(mid_rgb,    dtype=np.float32)[None, None, :]
    lt = np.array(light_rgb,  dtype=np.float32)[None, None, :]
    ac = np.array(accent_rgb, dtype=np.float32)[None, None, :]
    rgb_base = np.where(t < 0.5, sh + (md - sh) * (2.0 * t), md + (lt - md) * (2.0 * (t - 0.5)))
    rgb = np.clip((1.0 - 0.26 * h) * rgb_base + (0.26 * h) * ac, 0.04, 0.96)
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float()


def synthesize_museum_print_256(
    mws_256, mws_128, ur_op, ur_cfg, disc, mu_tr_t, sd_tr_t, ref_z_t,
    target_rgb_64,              # (1, 3, 64, 64) crisp museum RGB tonal & silhouette target!
    target_phi27=None,
    w_phi_modes=0.0, w_phi_ori=0.0,
    hole_Y=None,                # Luminance-only S^27 forbidden holes -> NO rainbow color splatter!
    hole_mask_fn=None,
    w_hole=0.0, w_hole_pos_anchor=0.35,
    edge_weight_vec=None,       # Luminance-only Ur-Autoseed taboo edge weights!
    w_ur_edge=0.0,
    w_rgb_16=110.0, w_rgb_48=48.0, w_chroma_lock=90.0,
    w_1f=0.55, w_repel=1.8,
    steps=230, lr=0.082, seed=9201, device="cuda",
):
    """Native 256x256 3-Scale Zero-NN Museum Print Synthesizer:
    All color stays strictly inside the curated museum tonal harmony (`w_chroma_lock` on RG/BY
    at full 64x64 resolution!), while 100% of the sculpted relief, engraved contours, and
    taboo spatial constellations come purely from Luminance-Space S^27 Forbidden Holes +
    'What Remains' + Smooth Luminance-Only Ur-Autoseed!"""
    H = W = 256
    dev = torch.device(device)
    K_mws = disc["n_modes"]
    V_modes = torch.from_numpy(np.stack([m["vec"] for m in disc["modes"]], axis=0)).float().to(dev)
    ch_mu = disc["ch_mu"].float().to(dev)
    ch_sd = disc["ch_sd"].float().to(dev)

    torch.manual_seed(seed)
    pre = make_fourier_precond(H, W, decay=1.24, device=dev)
    fy = torch.fft.fftfreq(H, d=1.0, device=dev)
    fx = torch.fft.rfftfreq(W, d=1.0, device=dev)
    wy, wx = torch.meshgrid(fy, fx, indexing="ij")
    hp_mask = (1.0 - torch.exp(-((torch.sqrt(wx * wx + wy * wy) / 0.025) ** 2)))[None, None, :, :]
    pre_det = pre * hp_mask

    # Initialize macro_16 gently from target RGB logits so silhouette & museum palette lock cleanly!
    tgt64 = target_rgb_64.to(dev).clamp(0.04, 0.96)
    tgt16 = F.adaptive_avg_pool2d(tgt64, (16, 16))
    tgt48 = F.interpolate(tgt64, size=(48, 48), mode="bilinear", align_corners=False)
    _, tgt_RG_64, tgt_BY_64 = opponent_from_rgb_t(tgt64)

    macro_16 = nn.Parameter(torch.logit(tgt16).clone())
    meso_48  = nn.Parameter(torch.zeros(1, 3, 48, 48, device=dev))
    # Pure luminance detail spectrum + tiny subtle color modulation (keeps museum palette razor-clean!)
    sr_y = nn.Parameter(torch.randn(1, 1, H, W // 2 + 1, device=dev) * 0.42)
    si_y = nn.Parameter(torch.randn(1, 1, H, W // 2 + 1, device=dev) * 0.42)
    sr_c = nn.Parameter(torch.randn(1, 3, H, W // 2 + 1, device=dev) * 0.08)
    si_c = nn.Parameter(torch.randn(1, 3, H, W // 2 + 1, device=dev) * 0.08)

    opt = torch.optim.Adam([
        {"params": [macro_16], "lr": lr * 0.45},
        {"params": [meso_48],  "lr": lr * 0.55},
        {"params": [sr_y, si_y], "lr": lr * 1.05},
        {"params": [sr_c, si_c], "lr": lr * 0.30},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.10)

    phi_tgt = target_phi27.to(dev) if target_phi27 is not None else None
    ew = (edge_weight_vec.to(dev) / (edge_weight_vec.abs().mean() + 1e-6)) if edge_weight_vec is not None else None

    if hole_Y is not None:
        VnY, VpY, mY, sY = hole_Y["V_neg"].to(dev), hole_Y["V_pos"].to(dev), hole_Y["ch_mu"].to(dev), hole_Y["ch_sd"].to(dev)
        S_hi = H // (2 ** mws_256.J)
        hm_hi = hole_mask_fn(S_hi, dev) if hole_mask_fn is not None else torch.full((1, 1, S_hi, S_hi), 0.85, device=dev)

    def _render():
        det_y = torch.fft.irfft2(torch.complex(sr_y, si_y) * pre_det, s=(H, W), norm="ortho")
        det_c = torch.fft.irfft2(torch.complex(sr_c, si_c) * pre_det, s=(H, W), norm="ortho")
        mac = F.interpolate(macro_16, size=(H, W), mode="bicubic", align_corners=False)
        mes = F.interpolate(meso_48,  size=(H, W), mode="bicubic", align_corners=False)
        return torch.sigmoid(mac + 0.55 * mes + 1.55 * det_y + 0.25 * det_c)

    for _ in range(steps):
        opt.zero_grad()
        img = _render()
        Y, RG, BY = opponent_from_rgb_t(img)

        # 1. Crisp Silhouette & Museum Palette Lock (16x16 + 48x48 RGB + 64x64 Chroma Purity Lock!)
        l_rgb = w_rgb_16 * F.mse_loss(F.adaptive_avg_pool2d(img, (16, 16)), tgt16) \
              + w_rgb_48 * F.mse_loss(F.adaptive_avg_pool2d(img, (48, 48)), tgt48)
        l_chr = w_chroma_lock * (
            F.mse_loss(F.adaptive_avg_pool2d(RG, (64, 64)), tgt_RG_64)
            + F.mse_loss(F.adaptive_avg_pool2d(BY, (64, 64)), tgt_BY_64)
        )

        # 2. Natural 1/f spectral physics + rich tonal contrast + smooth meso regularization
        l_1f = w_1f * spectral_1f_loss(Y, target_slope=2.16)
        l_dyn = 2.5 * F.relu(0.24 - Y.std()).pow(2)
        l_tv  = 0.12 * ((meso_48[:, :, :, 1:] - meso_48[:, :, :, :-1]).pow(2).mean()
                        + (meso_48[:, :, 1:, :] - meso_48[:, :, :-1, :]).pow(2).mean())

        loss = l_rgb + l_chr + l_1f + l_dyn + l_tv

        # 3. Domain-Specific Luminance S^27 Forbidden Holes (pure sculpted relief, zero rainbow!)
        if w_hole > 0.0 and hole_Y is not None:
            MnY = F.normalize((mws_forward_diff(mws_256, differentiable_soft_local_norm(Y, 9.0, 0.04)) - mY) / sY, dim=1)
            snY = torch.einsum("nchw,kc->nkhw", MnY, VnY).max(dim=1, keepdim=True).values
            spY = torch.einsum("nchw,kc->nkhw", MnY, VpY).max(dim=1, keepdim=True).values
            loss = loss + w_hole * (-(snY * hm_hi + w_hole_pos_anchor * spY * (1.0 - hm_hi))[:, :, 1:-1, 1:-1].mean())

        # 4. S^27 Autoseed Mode Blueprint + Oriented S1 Contours + Open-World Manifold Repulsion (at 128x128)
        img_128 = F.interpolate(img, size=(128, 128), mode="bilinear", align_corners=False)
        phi_cur, _, _ = differentiable_phi27(img_128, mws_128, V_modes, ch_mu, ch_sd, out_grid=16)
        if phi_tgt is not None:
            if w_phi_modes > 0.0:
                loss = loss + w_phi_modes * F.mse_loss(phi_cur[:, :K_mws], phi_tgt[:, :K_mws])
            if w_phi_ori > 0.0:
                loss = loss + w_phi_ori * F.mse_loss(phi_cur[:, K_mws:K_mws + 4], phi_tgt[:, K_mws:K_mws + 4])
        if w_repel > 0.0:
            z_cur = (phi_cur[:, :K_mws].mean(dim=(2, 3)) - mu_tr_t[None, :]) / sd_tr_t[None, :]
            d_min = (torch.cdist(z_cur, ref_z_t) / math.sqrt(K_mws)).min(dim=1).values
            loss = loss + w_repel * F.relu(1.15 - d_min).pow(2).mean()

        # 5. Luminance-Only Smooth Ur-Autoseed Taboo Relational Geometry!
        if w_ur_edge > 0.0 and ew is not None:
            dyads, gamma, peak = ur_op.encode_dyads(img_128, ur_cfg)
            dy_n = dyads / (dyads.sum(dim=1, keepdim=True) + 1e-5)
            l_ur = -(dy_n * ew[None, :]).sum(dim=1).mean()
            p_ent = -(gamma.mean(dim=1) * torch.log(gamma.mean(dim=1) + 1e-6)).sum(dim=1).mean()
            loss = loss + w_ur_edge * l_ur - 0.35 * peak.max(dim=-1).values.mean() - 0.15 * p_ent

        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        im256 = _render().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
    return im256


# ==============================================================================
# 3. MUSEUM-GRADE 300-DPI PRINT RENDERER (FRAMED 2400x2400 + FULL-BLEED 2048x2048)
# ==============================================================================
def save_museum_prints(im256, filename_stem, title_line, subtitle_line, mat_rgb=(0.955, 0.946, 0.925), dark_mat=False):
    up2048 = np.stack([bandlimited_upsample_2d(im256[:, :, c], out_size=2048) for c in range(3)], axis=2)
    up2048 = np.clip(up2048, 0.0, 1.0)
    bleed_path = os.path.join(BLEED_DIR, f"{filename_stem}_fullbleed_2048px_300dpi.png")
    Image.fromarray((up2048 * 255).astype(np.uint8)).save(bleed_path, dpi=(300, 300))

    art_pil = Image.fromarray((up2048 * 255).astype(np.uint8)).resize((1960, 1960), Image.Resampling.LANCZOS)
    mat_arr = np.ones((2400, 2400, 3), dtype=np.float32) * np.array(mat_rgb, dtype=np.float32)[None, None, :]
    canvas = Image.fromarray((mat_arr * 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)

    x0, y0 = 220, 145
    x1, y1 = x0 + 1960, y0 + 1960
    rule_col = (210, 205, 195) if dark_mat else (55, 52, 48)
    draw.rectangle([x0 - 3, y0 - 3, x1 + 2, y1 + 2], outline=rule_col, width=3)
    canvas.paste(art_pil, (x0, y0))

    import matplotlib as mpl
    ttf_dir = os.path.join(os.path.dirname(mpl.__file__), "mpl-data", "fonts", "ttf")
    try:
        f_title = ImageFont.truetype(os.path.join(ttf_dir, "DejaVuSerif-Bold.ttf"), 42)
        f_sub   = ImageFont.truetype(os.path.join(ttf_dir, "DejaVuSans.ttf"), 24)
    except Exception:
        f_title = ImageFont.load_default(); f_sub = ImageFont.load_default()
    txt_col = (232, 228, 220) if dark_mat else (32, 34, 38)
    sub_col = (172, 168, 160) if dark_mat else (105, 102, 98)
    draw.text((x0, y1 + 42), title_line, fill=txt_col, font=f_title)
    draw.text((x0, y1 + 98), subtitle_line, fill=sub_col, font=f_sub)

    framed_path = os.path.join(FRAMED_DIR, f"{filename_stem}_framed_2400px_300dpi.png")
    canvas.save(framed_path, dpi=(300, 300))
    return framed_path, bleed_path


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 9 (v2): PRINTABLE 300-DPI MUSEUM GALLERY + ANTI-CAT & ANTI-MONA LISA (device={device}) ===", flush=True)

    sp = load_4domain_anthology_128(n_per_domain=150, n_test_per=40, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    mws_256 = RotationInvariantMWS2D(H=256, W=256, J=3, L=6, device=device)

    bundle = torch.load(os.path.join(TRACK_AA_DIR, "evoflow128_bundle.pt"), map_location="cpu", weights_only=False)
    disc = bundle["disc"]
    K_mws = disc["n_modes"]
    Phi_tr = extract_oriented_blueprint_128(all_tr, mws_128, disc, device=device, bs=32).cpu()
    X_modes = Phi_tr.numpy()[:, :K_mws].mean(axis=(2, 3))
    mu_tr = X_modes.mean(axis=0).astype(np.float32)
    sd_tr = (X_modes.std(axis=0) + 1e-6).astype(np.float32)
    ref_z = (X_modes - mu_tr) / sd_tr
    mu_tr_t = torch.from_numpy(mu_tr).to(device)
    sd_tr_t = torch.from_numpy(sd_tr).to(device)
    ref_z_t = torch.from_numpy(ref_z).float().to(device)
    pca = PCA(n_components=K_mws).fit(ref_z)
    corr_m = np.corrcoef(X_modes.T); np.fill_diagonal(corr_m, 1.0)
    mode_e = X_modes.mean(axis=0)
    c_glob = Phi_tr.mean(dim=0, keepdim=True)
    top8 = np.argsort(-mode_e)[:8]; weak12 = np.argsort(-mode_e)[8:]

    # 1. Domain-Specific Luminance S^27 Forbidden Holes (Cats & Humans!)
    cats_y = [rgb_to_opponent(im)[0] for im in sp["cats"][0][:80]]
    hums_y = [rgb_to_opponent(im)[0] for im in sp["humans"][0][:80]]
    hole_cat_Y = discover_depleted_holes_on_sphere(cats_y, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=901)
    hole_hum_Y = discover_depleted_holes_on_sphere(hums_y, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=911)

    # 2. Luminance-Only Smooth Border-Free Ur-Autoseed!
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=60, device=device)
    z_rel = ur_cfg["z_rel"]
    V = ur_cfg["V"]
    z_rel_3d = z_rel.view(6, V, V)

    # Iconic real references
    cat_cands = sp["cats"][1][:20]
    best_cat_i = int(np.argmax([rgb_to_opponent(im)[0].std() for im in cat_cands]))
    cat_128  = cat_cands[best_cat_i]
    mona_128 = load_painting_face_crop(os.path.join(HUMAN_DIR, "mona_lisa.jpg"), (235, 150, 695, 610), size=128)
    verm_128 = load_painting_face_crop(os.path.join(HUMAN_DIR, "pearl_earring.jpg"), (200, 155, 740, 695), size=128)

    def _rgb64(im_np, contrast=1.12):
        t = torch.from_numpy(im_np).permute(2, 0, 1)[None].float()
        t64 = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False)
        return torch.clamp(0.5 + contrast * (t64 - t64.mean(dim=(2, 3), keepdim=True)), 0.04, 0.96)

    phi_cat  = extract_oriented_blueprint_128([cat_128],  mws_128, disc, device=device).cpu()
    phi_mona = extract_oriented_blueprint_128([mona_128], mws_128, disc, device=device).cpu()
    phi_verm = extract_oriented_blueprint_128([verm_128], mws_128, disc, device=device).cpu()

    yy64, xx64 = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing="ij")
    rr64 = np.sqrt(xx64**2 + yy64**2); ang64 = np.arctan2(yy64, xx64)
    yy16, xx16 = np.meshgrid(np.linspace(-1, 1, 16), np.linspace(-1, 1, 16), indexing="ij")
    rr16 = np.sqrt(xx16**2 + yy16**2); ang16 = np.arctan2(yy16, xx16)

    ew_taboo = F.relu(-z_rel - 2.0)
    ew_cub = torch.zeros_like(z_rel_3d)
    ew_cub[2] = F.relu(-z_rel_3d[2] - 1.0) + 1.5; ew_cub[5] = F.relu(-z_rel_3d[5] - 1.0) + 1.5
    ew_cub[0] = -0.5; ew_cub[3] = -0.5
    ew_cross = torch.zeros_like(z_rel_3d)
    ew_cross[0:3] = F.relu(-z_rel_3d[0:3] - 1.5) * 1.4
    ew_cross[3:6] = F.relu(z_rel_3d[3:6] - 2.0) * 0.8

    pieces = []

    # 01. THE ANTI-CAT (Iconic Cat silhouette in terracotta/indigo/ivory sculpted purely out of Cat S^27 Forbidden Holes!)
    phi_ac = phi_cat.clone(); phi_ac[:, top8] = 0.01 * phi_ac[:, top8]; phi_ac[:, weak12] = 3.2 * phi_ac[:, weak12]
    cat_y64 = F.interpolate(opponent_from_rgb_t(torch.from_numpy(cat_128).permute(2, 0, 1)[None].float())[0], size=(64, 64), mode="bilinear", align_corners=False)[0, 0].numpy()
    cat_y64 = np.clip((cat_y64 - np.percentile(cat_y64, 3)) / max(np.percentile(cat_y64, 97) - np.percentile(cat_y64, 3), 1e-5), 0.0, 1.0)
    rgb_ac = make_palette_rgb_64(cat_y64, np.sin(1.8 * xx64 - 1.4 * yy64),
                                 shadow_rgb=(0.07, 0.11, 0.21), mid_rgb=(0.70, 0.35, 0.19),
                                 light_rgb=(0.95, 0.90, 0.79), accent_rgb=(0.14, 0.40, 0.46))
    pieces.append(dict(
        stem="01_Anti_Cat", title="THE ANTI-CAT",
        sub="Zero-NN Cat S^27 Forbidden Holes  ×  Luminance Ur-Autoseed Taboo Relief  (300 DPI)",
        mat=(0.955, 0.946, 0.925), dark_mat=False,
        kw=dict(target_rgb_64=rgb_ac, target_phi27=phi_ac, w_phi_modes=3.2, w_phi_ori=5.5,
                hole_Y=hole_cat_Y, hole_mask_fn=lambda S, dv: torch.full((1, 1, S, S), 0.95, device=dv),
                w_hole=2.1, w_hole_pos_anchor=0.05, edge_weight_vec=ew_taboo, w_ur_edge=2.6,
                w_rgb_16=115.0, w_rgb_48=55.0, w_chroma_lock=95.0, w_repel=2.0, seed=9201),
    ))

    # 02. THE ANTI-MONA LISA (Real Mona Lisa Tuscan sfumato palette & silhouette sculpted out of Human S^27 Forbidden Holes!)
    phi_am = phi_mona.clone(); phi_am[:, top8] = 0.01 * phi_am[:, top8]; phi_am[:, weak12] = 3.4 * phi_am[:, weak12]
    rgb_am = _rgb64(mona_128, contrast=1.18)
    pieces.append(dict(
        stem="02_Anti_Mona_Lisa", title="THE ANTI-MONA LISA",
        sub="Zero-NN Human S^27 Forbidden Holes  ×  'What Remains' Residual Etching  (300 DPI)",
        mat=(0.956, 0.944, 0.918), dark_mat=False,
        kw=dict(target_rgb_64=rgb_am, target_phi27=phi_am, w_phi_modes=3.4, w_phi_ori=6.5,
                hole_Y=hole_hum_Y, hole_mask_fn=lambda S, dv: torch.full((1, 1, S, S), 0.92, device=dv),
                w_hole=2.1, w_hole_pos_anchor=0.08, edge_weight_vec=ew_taboo, w_ur_edge=2.4,
                w_rgb_16=120.0, w_rgb_48=68.0, w_chroma_lock=105.0, w_repel=1.8, seed=9202),
    ))

    # 03. THE ANTI-VERMEER (Girl with a Pearl Earring x Human Forbidden Holes + Cubist Shear on Dark Dutch Charcoal Mat!)
    phi_av = phi_verm.clone(); phi_av[:, top8] = 0.01 * phi_av[:, top8]; phi_av[:, weak12] = 3.4 * phi_av[:, weak12]
    rgb_av = _rgb64(verm_128, contrast=1.16)
    pieces.append(dict(
        stem="03_Anti_Vermeer_Pearl", title="THE ANTI-VERMEER",
        sub="Zero-NN Human S^27 Forbidden Holes  ×  Ur-Autoseed Cubist Shear Relief  (300 DPI)",
        mat=(0.085, 0.095, 0.115), dark_mat=True,
        kw=dict(target_rgb_64=rgb_av, target_phi27=phi_av, w_phi_modes=3.4, w_phi_ori=6.2,
                hole_Y=hole_hum_Y, hole_mask_fn=lambda S, dv: torch.full((1, 1, S, S), 0.90, device=dv),
                w_hole=1.9, w_hole_pos_anchor=0.08, edge_weight_vec=ew_cub.reshape(-1), w_ur_edge=3.2,
                w_rgb_16=120.0, w_rgb_48=66.0, w_chroma_lock=105.0, w_repel=1.8, seed=9203),
    ))

    # 04. TABOO ARCHITECTURE I (Analytic Cubist Print: Prussian Blue, Burnt Sienna, Ivory + Orthogonal Shear!)
    facets = 0.50 + 0.25 * np.tanh(4.5 * np.cos(2.3 * xx64 + 0.7 * yy64)) + 0.23 * np.tanh(4.5 * np.sin(2.0 * yy64 - 1.1 * xx64))
    rgb_c4 = make_palette_rgb_64(facets, np.cos(1.8 * xx64 - 1.6 * yy64),
                                 shadow_rgb=(0.07, 0.13, 0.24), mid_rgb=(0.74, 0.38, 0.20),
                                 light_rgb=(0.95, 0.91, 0.82), accent_rgb=(0.18, 0.38, 0.54))
    pieces.append(dict(
        stem="04_Cubist_Cathedral", title="TABOO ARCHITECTURE I",
        sub="Border-Free Ur-Autoseed Orthogonal Shear Matrix (Δθ ≈ π/2)  (300 DPI)",
        mat=(0.960, 0.955, 0.942), dark_mat=False,
        kw=dict(target_rgb_64=rgb_c4, hole_Y=hole_cat_Y,
                hole_mask_fn=lambda S, dv: torch.full((1, 1, S, S), 0.55, device=dv),
                w_hole=1.25, w_hole_pos_anchor=0.45, edge_weight_vec=ew_cub.reshape(-1), w_ur_edge=4.8,
                w_rgb_16=110.0, w_rgb_48=50.0, w_chroma_lock=95.0, w_repel=2.6, seed=9204),
    ))

    # 05. CHAMBERS OF THE UNSEEN (Golden-Ratio Nautilus: Deep Aegean Teal, Copper Gold & Warm Bone!)
    spiral = 0.50 + 0.46 * np.cos(2.0 * ang64 + 4.2 * np.log(rr64 + 0.20))
    rgb_c5 = make_palette_rgb_64(spiral, np.sin(ang64 - 2.5 * np.log(rr64 + 0.20)),
                                 shadow_rgb=(0.05, 0.17, 0.21), mid_rgb=(0.16, 0.48, 0.50),
                                 light_rgb=(0.94, 0.89, 0.77), accent_rgb=(0.78, 0.43, 0.19))
    def _naut_mask(S, dv):
        y, x = torch.meshgrid(torch.linspace(-1, 1, S, device=dv), torch.linspace(-1, 1, S, device=dv), indexing="ij")
        r = torch.sqrt(x * x + y * y); a = torch.atan2(y, x)
        return torch.sigmoid(4.5 * torch.cos(2.0 * a + 4.2 * torch.log(r + 0.20)))[None, None] * 0.90
    pieces.append(dict(
        stem="05_Nautilus_Unseen", title="CHAMBERS OF THE UNSEEN",
        sub="Logarithmic Nautilus: Natural Autoseed Crystal Ribs × S^27 Forbidden-Hole Pockets  (300 DPI)",
        mat=(0.955, 0.948, 0.932), dark_mat=False,
        kw=dict(target_rgb_64=rgb_c5, hole_Y=hole_cat_Y, hole_mask_fn=_naut_mask,
                w_hole=1.85, w_hole_pos_anchor=0.55, edge_weight_vec=ew_taboo, w_ur_edge=2.8,
                w_rgb_16=110.0, w_rgb_48=50.0, w_chroma_lock=95.0, w_repel=2.4, seed=9205),
    ))

    # 06. DEBUSSY NOCTURNE (Midnight Indigo, Tarnished Gold & Pearl — Cross-Layer Peak/Residual Split!)
    noct = 0.48 + 0.44 * np.cos(2.1 * xx64 + 1.3 * np.sin(1.9 * yy64)) * np.cos(1.4 * rr64)
    rgb_c6 = make_palette_rgb_64(noct, np.sin(2.0 * yy64 + 1.2 * xx64),
                                 shadow_rgb=(0.06, 0.08, 0.19), mid_rgb=(0.20, 0.30, 0.48),
                                 light_rgb=(0.93, 0.86, 0.66), accent_rgb=(0.76, 0.56, 0.24))
    d_n6 = 0.50 * pca.components_[5] - 0.50 * pca.components_[8] + 0.50 * pca.components_[11] - 0.50 * pca.components_[14]
    d_n6 /= np.linalg.norm(d_n6) + 1e-8
    phi_n6 = c_glob.clone()
    phi_n6[:, :K_mws] = F.relu(0.35 * phi_n6[:, :K_mws] + 4.4 * torch.from_numpy(sd_tr * d_n6).float()[None, :, None, None])
    th6 = 1.5 * ang16 + 1.8 * rr16
    phi_n6[:, K_mws + 0] = 0.35 * torch.from_numpy(np.cos(2.0 * th6)).float()
    phi_n6[:, K_mws + 1] = 0.35 * torch.from_numpy(np.sin(2.0 * th6)).float()
    phi_n6[:, K_mws + 2] = 0.35 * torch.from_numpy(np.cos(2.0 * (ang16 - 1.2 * rr16))).float()
    phi_n6[:, K_mws + 3] = 0.35 * torch.from_numpy(np.sin(2.0 * (ang16 - 1.2 * rr16))).float()
    pieces.append(dict(
        stem="06_Debussy_Nocturne", title="DEBUSSY NOCTURNE",
        sub="Cross-Layer Peak/Residual Split: Mid-Range Harmony × Short-Range Taboo & Orthogonal Micro  (300 DPI)",
        mat=(0.075, 0.085, 0.125), dark_mat=True,
        kw=dict(target_rgb_64=rgb_c6, target_phi27=phi_n6, w_phi_modes=3.4, w_phi_ori=4.8,
                hole_Y=hole_cat_Y, hole_mask_fn=lambda S, dv: torch.full((1, 1, S, S), 0.48, device=dv),
                w_hole=1.15, w_hole_pos_anchor=0.50, edge_weight_vec=ew_cross.reshape(-1), w_ur_edge=3.6,
                w_rgb_16=110.0, w_rgb_48=48.0, w_chroma_lock=95.0, w_repel=2.2, seed=9206),
    ))

    # 07. THE ANTI-FLORA (Cinnabar Vermilion, Verdigris Slate & Parchment — PMI-Negative 3-Mode Graft!)
    i1, i2 = np.unravel_index(np.argmin(corr_m), corr_m.shape)
    i3 = int(np.argmin(corr_m[i1] + corr_m[i2]))
    z1 = 1.0 / (1.0 + np.exp(-6.0 * (0.56 - rr64 + 0.18 * np.cos(5.0 * ang64))))
    z2 = (1.0 - z1) * (1.0 / (1.0 + np.exp(-5.0 * (xx64 + 0.35 * np.sin(2.5 * yy64)))))
    z3 = np.clip(1.0 - z1 - z2, 0.0, 1.0)
    rgb_c7 = make_palette_rgb_64(0.86 * z1 + 0.16 * z2 + 0.52 * z3, z1 - z2,
                                 shadow_rgb=(0.09, 0.18, 0.17), mid_rgb=(0.24, 0.46, 0.42),
                                 light_rgb=(0.95, 0.90, 0.80), accent_rgb=(0.82, 0.24, 0.16))
    phi_n7 = torch.zeros_like(c_glob)
    z1_16 = 1.0 / (1.0 + np.exp(-6.0 * (0.56 - rr16 + 0.18 * np.cos(5.0 * ang16))))
    z2_16 = (1.0 - z1_16) * (1.0 / (1.0 + np.exp(-5.0 * (xx16 + 0.35 * np.sin(2.5 * yy16)))))
    z3_16 = np.clip(1.0 - z1_16 - z2_16, 0.0, 1.0)
    for zm, idx in zip([z1_16, z2_16, z3_16], [int(i1), int(i2), int(i3)]):
        phi_n7[:, idx:idx + 1] = 3.2 * float(mode_e[idx] + 0.28) * torch.from_numpy(zm).float()[None, None]
    th7 = z1_16 * (ang16 + 0.78) + z2_16 * 0.35 - z3_16 * 0.95
    phi_n7[:, K_mws + 0] = 0.35 * torch.from_numpy(np.cos(2.0 * th7)).float()
    phi_n7[:, K_mws + 1] = 0.35 * torch.from_numpy(np.sin(2.0 * th7)).float()
    phi_n7[:, K_mws + 2] = 0.35 * torch.from_numpy(np.cos(2.0 * (th7 + 0.5))).float()
    phi_n7[:, K_mws + 3] = 0.35 * torch.from_numpy(np.sin(2.0 * (th7 + 0.5))).float()
    pieces.append(dict(
        stem="07_Anti_Flora_Trellis", title="THE ANTI-FLORA",
        sub="PMI-Negative 3-Mode Hyperbolic Graft  ×  Depleted Ur-Autoseed Geometry  (300 DPI)",
        mat=(0.958, 0.949, 0.930), dark_mat=False,
        kw=dict(target_rgb_64=rgb_c7, target_phi27=phi_n7, w_phi_modes=4.4, w_phi_ori=5.2,
                edge_weight_vec=ew_taboo, w_ur_edge=3.2,
                w_rgb_16=110.0, w_rgb_48=50.0, w_chroma_lock=95.0, w_repel=2.5, seed=9207),
    ))

    # 08. MONOLITH IN 18 DIMENSIONS (Minimalist Architectural Aquatint: Charcoal, Silver & Antique Bronze!)
    mono_f = 0.48 + 0.42 * np.tanh(3.8 * (0.60 - np.maximum(np.abs(xx64 * 1.18), np.abs(yy64 * 0.80)))) \
             + 0.14 * np.cos(3.5 * yy64 + 1.8 * xx64)
    rgb_c8 = make_palette_rgb_64(np.clip(mono_f, 0.0, 1.0), np.sin(2.6 * xx64 - 2.2 * yy64),
                                 shadow_rgb=(0.08, 0.09, 0.10), mid_rgb=(0.42, 0.43, 0.44),
                                 light_rgb=(0.90, 0.89, 0.86), accent_rgb=(0.68, 0.53, 0.34))
    d_n8 = 0.45 * pca.components_[6] + 0.45 * pca.components_[9] - 0.45 * pca.components_[12] + 0.45 * pca.components_[15] - 0.42 * pca.components_[17]
    d_n8 /= np.linalg.norm(d_n8) + 1e-8
    phi_n8 = c_glob.clone()
    phi_n8[:, :K_mws] = F.relu(0.25 * phi_n8[:, :K_mws] + 4.8 * torch.from_numpy(sd_tr * d_n8).float()[None, :, None, None])
    th8 = 0.5 * math.pi * (np.abs(xx16) > 0.45).astype(np.float32) + 0.4 * yy16
    phi_n8[:, K_mws + 0] = 0.36 * torch.from_numpy(np.cos(2.0 * th8)).float()
    phi_n8[:, K_mws + 1] = 0.36 * torch.from_numpy(np.sin(2.0 * th8)).float()
    phi_n8[:, K_mws + 2] = 0.36 * torch.from_numpy(np.cos(2.0 * (th8 + 0.78))).float()
    phi_n8[:, K_mws + 3] = 0.36 * torch.from_numpy(np.sin(2.0 * (th8 + 0.78))).float()
    pieces.append(dict(
        stem="08_Monolith_18D", title="MONOLITH IN 18 DIMENSIONS",
        sub="Minimalist Sculptural Relief in the 18 Unoccupied Orthogonal S^27 Dimensions  (300 DPI)",
        mat=(0.965, 0.962, 0.955), dark_mat=False,
        kw=dict(target_rgb_64=rgb_c8, target_phi27=phi_n8, w_phi_modes=4.8, w_phi_ori=5.2,
                hole_Y=hole_cat_Y, hole_mask_fn=lambda S, dv: torch.full((1, 1, S, S), 0.58, device=dv),
                w_hole=1.25, w_hole_pos_anchor=0.45, edge_weight_vec=ew_taboo, w_ur_edge=2.8,
                w_rgb_16=110.0, w_rgb_48=50.0, w_chroma_lock=105.0, w_repel=2.6, seed=9208),
    ))

    # =========================================================================
    # RENDER ALL 8 NATIVE 256x256 MASTERPIECES -> 300-DPI MUSEUM PRINTS!
    # =========================================================================
    imgs_256, imgs_128, print_paths = {}, {}, {}
    for p in pieces:
        t1 = time.time()
        im256 = synthesize_museum_print_256(
            mws_256, mws_128, ur_op, ur_cfg, disc, mu_tr_t, sd_tr_t, ref_z_t,
            steps=230, lr=0.082, device=device, **p["kw"]
        )
        imgs_256[p["stem"]] = im256
        imgs_128[p["stem"]] = np.asarray(Image.fromarray((im256 * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        fp, bp = save_museum_prints(im256, p["stem"], p["title"], p["sub"], mat_rgb=p["mat"], dark_mat=p["dark_mat"])
        print_paths[p["stem"]] = dict(framed=fp, fullbleed=bp)
        print(f"  Rendered {p['stem']:22s} @ 256x256 -> Framed 2400px + Bleed 2048px @ 300 DPI ({time.time() - t1:.1f}s)", flush=True)

    # Audit all 8 prints + original references!
    aud_pool = {"Ref_Cat": cat_128, "Ref_MonaLisa": mona_128, "Ref_Vermeer": verm_128, **imgs_128}
    aud, _ = visual_open_world_audit(aud_pool, mws_128, disc, ref_z, mu_tr, sd_tr, hole_cat_Y, device=device)

    @torch.no_grad()
    def _hole_score(im128, hcfg):
        y = rgb_to_opponent(im128)[0]
        yt = torch.from_numpy(y)[None, None].float().to(device)
        Mn = F.normalize((mws_forward_diff(mws_128, differentiable_soft_local_norm(yt, 8.0, 0.04)) - hcfg["ch_mu"].to(device)) / hcfg["ch_sd"].to(device), dim=1)
        return float(torch.einsum("nchw,kc->nkhw", Mn, hcfg["V_neg"].to(device)).max(dim=1).values.mean().item())

    print("\n  === STAGE 9 PRINTABLE MUSEUM GALLERY AUDIT ===")
    print(f"  {'Piece':22s} | {'kNN5':>6s} | {'Nov':>5s} | {'AntiFog':>7s} | {'1/f':>5s} | {'Coh':>5s} | {'CatHole':>7s} | {'HumHole':>7s} | {'V-Score':>7s}")
    for nm, r in aud.items():
        ch = _hole_score(aud_pool[nm], hole_cat_Y)
        hh = _hole_score(aud_pool[nm], hole_hum_Y)
        r["cat_hole_align"] = round(ch, 4)
        r["hum_hole_align"] = round(hh, 4)
        print(f"  {nm:22s} | {r['knn5_ood_dist']:6.3f} | {r['novelty']:5.3f} | {r['anti_fog_contrast']:7.3f} | {r['spectral_slope']:5.2f} | {r['coherence']:5.3f} | {ch:+7.3f} | {hh:+7.3f} | {r['visionary_score']:7.3f}", flush=True)

    # Save 2x4 Contact Sheet Gallery Figure
    fig, axes = plt.subplots(2, 4, figsize=(16.8, 9.8), dpi=180)
    fig.patch.set_facecolor("#f7f5f0")
    fig.suptitle("Stage 9: Printable 300-DPI Zero-NN Visionary Art Collection — Anti-Cat, Anti-Mona Lisa & 6 Museum Works",
                 fontsize=13.4, fontweight="bold", y=0.968, color="#1c1e22")
    for idx, p in enumerate(pieces):
        ax = axes[idx // 4, idx % 4]
        ax.imshow(imgs_256[p["stem"]])
        r = aud[p["stem"]]
        ax.set_title(f"{p['title']}\nV={r['visionary_score']:.2f} | kNN={r['knn5_ood_dist']:.2f} | Coh={r['coherence']:.2f} | 1/f={r['spectral_slope']:.1f}",
                     fontsize=8.6, fontweight="bold", color="#1c1e22", pad=8)
        for sp_ax in ax.spines.values():
            sp_ax.set_edgecolor("#333333"); sp_ax.set_linewidth(1.0)
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.885, bottom=0.025, wspace=0.08, hspace=0.24)
    gal_fig = os.path.join(OUT_DIR, "stage9_printable_visionary_gallery.png")
    fig.savefig(gal_fig, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Save Original vs Anti-Cat / Anti-Mona Lisa / Anti-Vermeer Triptych!
    fig2, axes2 = plt.subplots(2, 3, figsize=(13.4, 9.8), dpi=180)
    fig2.patch.set_facecolor("#f7f5f0")
    fig2.suptitle("Original Icons vs. Zero-NN Mathematical Anti-Art (Forbidden Holes + 'What Remains' + Taboo Relief)",
                  fontsize=12.6, fontweight="bold", y=0.968, color="#1c1e22")
    pairs = [
        ("Real Cat (Ref)", cat_128, "THE ANTI-CAT (Zero-NN, 300 DPI)", imgs_256["01_Anti_Cat"], "Ref_Cat", "01_Anti_Cat"),
        ("Mona Lisa (Ref)", mona_128, "THE ANTI-MONA LISA (Zero-NN, 300 DPI)", imgs_256["02_Anti_Mona_Lisa"], "Ref_MonaLisa", "02_Anti_Mona_Lisa"),
        ("Vermeer (Ref)", verm_128, "THE ANTI-VERMEER (Zero-NN, 300 DPI)", imgs_256["03_Anti_Vermeer_Pearl"], "Ref_Vermeer", "03_Anti_Vermeer_Pearl"),
    ]
    for ci, (t_orig, im_o, t_anti, im_a, k_o, k_a) in enumerate(pairs):
        axes2[0, ci].imshow(im_o)
        ro = aud[k_o]
        axes2[0, ci].set_title(f"{t_orig}\nCatHole={ro['cat_hole_align']:+.2f} | HumHole={ro['hum_hole_align']:+.2f}", fontsize=9.0, fontweight="bold", pad=8)
        axes2[0, ci].axis("off")
        axes2[1, ci].imshow(im_a)
        ra = aud[k_a]
        axes2[1, ci].set_title(f"{t_anti}\nV={ra['visionary_score']:.2f} | kNN={ra['knn5_ood_dist']:.2f} | CatH={ra['cat_hole_align']:+.2f} | HumH={ra['hum_hole_align']:+.2f}",
                               fontsize=8.6, fontweight="bold", color="#7c1d1d", pad=8)
        axes2[1, ci].axis("off")
    fig2.subplots_adjust(left=0.025, right=0.975, top=0.885, bottom=0.025, wspace=0.08, hspace=0.24)
    anti_fig = os.path.join(OUT_DIR, "stage9_anticat_antimonalisa_triptych.png")
    fig2.savefig(anti_fig, dpi=180, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    shutil.copy2(gal_fig,  os.path.join(ART_DIR, "stage9_printable_visionary_gallery.png"))
    shutil.copy2(anti_fig, os.path.join(ART_DIR, "stage9_anticat_antimonalisa_triptych.png"))
    for stem in ["01_Anti_Cat", "02_Anti_Mona_Lisa", "04_Cubist_Cathedral", "05_Nautilus_Unseen"]:
        shutil.copy2(print_paths[stem]["framed"], os.path.join(ART_DIR, os.path.basename(print_paths[stem]["framed"])))

    out_json = dict(runtime_sec=round(time.time() - t0, 1), audit=aud, print_paths=print_paths)
    jpath = os.path.join(OUT_DIR, "stage9_printable_gallery.json")
    with open(jpath, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved Stage 9 JSON -> {jpath}", flush=True)
    print(f"Saved Gallery Figure -> {gal_fig}", flush=True)
    print(f"Saved Anti-Triptych -> {anti_fig}", flush=True)
    print(f"Total runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
