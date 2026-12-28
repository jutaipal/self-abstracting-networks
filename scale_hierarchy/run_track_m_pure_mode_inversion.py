r"""Track M — Pure Mathematical Scattering-Mode Inversion ("The Platonic Excess Cat"):
Answers whether Autoseed can become an unmistakable art medium of its own by removing ALL
photograph overlays, ALL hand-coded brushstroke filters, and ALL neural networks:

  1. Discovers continuous excess modes in Rotation-Invariant 2nd-Order 2D Mallat Wavelet
     Scattering (`RI-MWS`, zero NN weights) strictly in excess of 2D FFT phase-scrambled nulls.
  2. Inverts the discovered mathematical excess modes DIRECTLY from pure random noise via
     differentiable PyTorch gradient descent through exact Morlet Wavelet Scattering
     (Bruna & Mallat 2013 / Angles & Mallat 2018), restricted strictly to the Autoseed excess
     subspace:
       - 6 Single-Mode Pure Excess Archetypes (mu_1 .. mu_6 inverted from pure noise)
       - Global Excess-Cat Inversion (maximizing the 17-param MM-MWS-AS MDL cat axis + excess modes)
       - Spatial-Constellation "Platonic Excess Cat" (Monochrome + Fair RGB): matches the
         population-average 12-mode Autoseed excess-subspace spatial field (zero individual photo!)
  3. Runs a strict independent audit: evaluates every pure mathematical inversion with
     `MM-MWS-AS MDL (17p)`, `RI-MWS Raw (85p)`, AND a completely independent `241k`-param
     `CNN-Std` trained on real Oxford-IIIT pets (never used in inversion!).
  4. Saves 2 native-256x256 bandlimited Fourier-upsampled 2400x2400 (300 DPI) prints with
     ZERO brushstroke overlays, ZERO photos, and ZERO neural networks!
"""
import json
import math
import os
import time
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_track_d_sim2_robustness import SmallPetCNN, predict_cnn
from run_track_e_vision_asa import load_oxford_3way, train_cnn_earlystop
from run_track_k_multimode_mws_and_prints import (
    load_oxford_3way_rgb,
    discover_multimode_shoulder_autoseed,
    rgb_to_opponent,
)
from mws_smooth_autoseed import (
    RotationInvariantMWS2D,
    encode_images_to_maps,
    extract_embedding_mode_features,
)
from scale_autoseed import phase_scramble_image

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_m_results"
PRINTS_DIR = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINTS_DIR, exist_ok=True)


# ==============================================================================
# 1. EXACT DIFFERENTIABLE 2ND-ORDER MORLET WAVELET SCATTERING (ZERO NN WEIGHTS!)
# ==============================================================================
def differentiable_soft_local_norm(x_bchw, sigma_bg=10.0, eps_floor=0.04):
    """Exact differentiable PyTorch analogue of soft_local_normalize via 2D FFT Gaussian."""
    B, C, H, W = x_bchw.shape
    fy = torch.fft.fftfreq(H, d=1.0, device=x_bchw.device) * (2.0 * math.pi)
    fx = torch.fft.fftfreq(W, d=1.0, device=x_bchw.device) * (2.0 * math.pi)
    wy, wx = torch.meshgrid(fy, fx, indexing="ij")
    g_hat = torch.exp(-0.5 * (sigma_bg ** 2) * (wx * wx + wy * wy))[None, None, :, :]

    mu = torch.fft.ifft2(torch.fft.fft2(x_bchw) * g_hat).real
    diff = x_bchw - mu
    var = torch.fft.ifft2(torch.fft.fft2(diff * diff) * g_hat).real.clamp(min=0.0)
    rms = torch.sqrt(var + 1e-8) + eps_floor
    # Smooth soft clip to [-3.5, 3.5] so gradients stay alive everywhere
    return 3.5 * torch.tanh((diff / rms) / 3.5)


def mws_forward_diff(mws: RotationInvariantMWS2D, x_bchw, eps_mod=1e-6):
    """Exact differentiable version of RotationInvariantMWS2D.forward (zero learned weights!).
    Uses smooth complex modulus sqrt(r^2 + i^2 + eps_mod) so pixel gradients are C-infinity smooth."""
    B, _, H, W = x_bchw.shape
    J, L = mws.J, mws.L
    stride = 2 ** J

    Fx = torch.fft.fft2(x_bchw)
    S0 = torch.fft.ifft2(Fx * mws.phi_hat).real[:, :, ::stride, ::stride]

    U1_list = []
    S1_inv_list = []
    for j in range(J):
        c1 = torch.fft.ifft2(Fx * mws.psi_hat[j][None, :, :, :])
        U1_j = torch.sqrt(c1.real * c1.real + c1.imag * c1.imag + eps_mod)
        U1_list.append(U1_j)
        S1_j = torch.fft.ifft2(torch.fft.fft2(U1_j) * mws.phi_hat).real[:, :, ::stride, ::stride]
        ang_c = torch.fft.rfft(S1_j, dim=1)
        ang_f = torch.sqrt(ang_c.real * ang_c.real + ang_c.imag * ang_c.imag + eps_mod) / float(L)
        S1_inv_list.append(ang_f[:, :3, :, :])

    S2_inv_list = []
    for j1 in range(J):
        FU1 = torch.fft.fft2(U1_list[j1])
        for j2 in range(j1 + 1, J):
            rel_maps = []
            for d_th in range(L):
                idx2 = [(l1 + d_th) % L for l1 in range(L)]
                psi2 = mws.psi_hat[j2][idx2][None, :, :, :]
                c2 = torch.fft.ifft2(FU1 * psi2)
                U2 = torch.sqrt(c2.real * c2.real + c2.imag * c2.imag + eps_mod)
                S2 = torch.fft.ifft2(torch.fft.fft2(U2) * mws.phi_hat).real[:, :, ::stride, ::stride]
                rel_maps.append(S2.mean(dim=1, keepdim=True))
            S2_inv_list.append(torch.cat(rel_maps, dim=1))

    return torch.cat([S0] + S1_inv_list + S2_inv_list, dim=1)  # (B, 28, H/8, W/8)


def mws_oriented_s1_diff(mws: RotationInvariantMWS2D, x_bchw, eps_mod=1e-6):
    """Also return coarse oriented S1 energy (B, J*L, H/8, W/8) for population-level spatial
    orientation excess matching (purely mathematical Morlet wavelets, zero NN!)."""
    J, L = mws.J, mws.L
    stride = 2 ** J
    Fx = torch.fft.fft2(x_bchw)
    S1_all = []
    for j in range(J):
        c1 = torch.fft.ifft2(Fx * mws.psi_hat[j][None, :, :, :])
        U1 = torch.sqrt(c1.real * c1.real + c1.imag * c1.imag + eps_mod)
        S1 = torch.fft.ifft2(torch.fft.fft2(U1) * mws.phi_hat).real[:, :, ::stride, ::stride]
        S1_all.append(S1)
    return torch.cat(S1_all, dim=1)  # (B, 18, H/8, W/8)


# ==============================================================================
# 2. FOURIER-PRECONDITIONED NOISE PARAMETERIZATION (NO BRUSHSTROKES, PURE FFT)
# ==============================================================================
def make_fourier_precond(H, W, decay=1.15, device="cuda"):
    """1/f^decay Fourier preconditioner for clean gradient flow across dyadic scales
    (standard mathematical preconditioning — zero learned weights, zero brushstroke filter!)."""
    fy = torch.fft.fftfreq(H, d=1.0, device=device)
    fx = torch.fft.rfftfreq(W, d=1.0, device=device)
    wy, wx = torch.meshgrid(fy, fx, indexing="ij")
    r = torch.sqrt(wx * wx + wy * wy)
    pre = 1.0 / ((1.0 + (r / 0.035) ** 2) ** (0.5 * decay))
    # Suppress Nyquist checkerboard ring gently
    pre = pre * torch.exp(-((r / 0.44) ** 6))
    return pre[None, None, :, :]


def fourier_to_image(spec_re, spec_im, precond, H, W):
    c = torch.complex(spec_re, spec_im) * precond
    im_raw = torch.fft.irfft2(c, s=(H, W), norm="ortho")
    return torch.sigmoid(im_raw)


def bandlimited_upsample_2d(img_hw_or_hwc, out_size=2400):
    """Exact mathematical bandlimited sinc/Fourier upsampling (zero brushstrokes, zero ML!)."""
    arr = np.asarray(img_hw_or_hwc, dtype=np.float64)
    if arr.ndim == 2:
        H, W = arr.shape
        F0 = np.fft.fftshift(np.fft.fft2(arr))
        F1 = np.zeros((out_size, out_size), dtype=np.complex128)
        cy0, cx0 = H // 2, W // 2
        cy1, cx1 = out_size // 2, out_size // 2
        F1[cy1 - cy0:cy1 - cy0 + H, cx1 - cx0:cx1 - cx0 + W] = F0
        up = np.fft.ifft2(np.fft.ifftshift(F1)).real * ((out_size * out_size) / float(H * W))
        return np.clip(up, 0.0, 1.0).astype(np.float32)
    else:
        chs = [bandlimited_upsample_2d(arr[:, :, c], out_size=out_size) for c in range(arr.shape[2])]
        return np.stack(chs, axis=-1)


# ==============================================================================
# 3. PURE SINGLE-MODE & POPULATION-SUBSPACE EXCESS INVERSION
# ==============================================================================
def invert_single_mode(mws, disc, mode_idx, H=128, W=128, steps=320, lr=0.08, seed=100, device="cuda"):
    """Invert a SINGLE discovered Autoseed excess mode mu_k strictly from random noise!
    Zero photos, zero neural nets, zero brushstroke filters."""
    torch.manual_seed(seed)
    pre = make_fourier_precond(H, W, decay=1.10, device=device)
    sr = nn.Parameter(0.35 * torch.randn(1, 1, H, W // 2 + 1, device=device))
    si = nn.Parameter(0.35 * torch.randn(1, 1, H, W // 2 + 1, device=device))
    opt = torch.optim.Adam([sr, si], lr=lr)

    v_target = torch.from_numpy(disc["modes"][mode_idx]["vec"]).to(device)  # (28,)
    ch_mu = disc["ch_mu"].to(device)
    ch_sd = disc["ch_sd"].to(device)
    sigma_bg = 10.0 * (H / 128.0)

    for step in range(steps):
        opt.zero_grad()
        x = fourier_to_image(sr, si, pre, H, W)
        xn = differentiable_soft_local_norm(x, sigma_bg=sigma_bg, eps_floor=0.04)
        M = mws_forward_diff(mws, xn)  # (1, 28, h, w)
        Ms = (M - ch_mu) / ch_sd
        Mn = F.normalize(Ms[:, :, 1:-1, 1:-1], dim=1)
        # Cosine similarity with discovered excess mode mu_k at every interior cell!
        cos_map = torch.einsum("nchw,c->nhw", Mn, v_target)
        # Maximize cosine alignment + maintain healthy natural scattering norm (avoid near-zero collapse)
        mag = torch.sqrt((Ms[:, :, 1:-1, 1:-1] ** 2).sum(dim=1) + 1e-6)
        loss_mode = -cos_map.mean()
        loss_norm = 0.04 * ((mag - 5.2) ** 2).mean()
        # Mild contrast target so image fills dynamic range cleanly
        loss_dyn = 0.15 * ((x.mean() - 0.5) ** 2) + 0.15 * ((x.std() - 0.22) ** 2)
        loss = loss_mode + loss_norm + loss_dyn
        loss.backward()
        opt.step()

    with torch.no_grad():
        x_fin = fourier_to_image(sr, si, pre, H, W)[0, 0].cpu().numpy()
        cos_fin = float(cos_map.mean().item())
    return x_fin, cos_fin


@torch.no_grad()
def compute_population_excess_subspace_field(mws, disc, cat_imgs, dog_imgs, device="cuda"):
    """Compute the PURE POPULATION-LEVEL Autoseed Excess-Subspace Spatial Field (ZERO single photo!):
      - Projects every cat's standardized scattering map strictly onto the K-dimensional linear
        span of the discovered MM-MWS-AS excess modes V (K x 28).
      - Averages over the entire cat population and subtracts the 2D FFT phase-scrambled null mean
        (and records the oriented S1 population-average excess over null for geometric ear/eye symmetry!).
      - Also extracts the population-average low-frequency S0 excess silhouette (purely 8-pixel-blurred
        population average minus null, carrying ZERO individual texture!).
    """
    dev = torch.device(device)
    M_cat = encode_images_to_maps(cat_imgs, mws, device=dev)  # (N_c, 28, 16, 16)
    rng = np.random.default_rng(777)
    scr_cats = [phase_scramble_image(im, rng) for im in cat_imgs]
    M_null = encode_images_to_maps(scr_cats, mws, device=dev)

    ch_mu = disc["ch_mu"].to(dev)
    ch_sd = disc["ch_sd"].to(dev)

    # Orthonormal basis Q (28 x r) spanning the discovered Autoseed excess modes V!
    V = torch.from_numpy(np.stack([m["vec"] for m in disc["modes"]], axis=0)).to(dev)  # (K, 28)
    Q, _ = torch.linalg.qr(V.T)  # (28, K) orthonormal columns spanning ONLY discovered excess modes!
    P_excess = Q @ Q.T  # (28, 28) exact orthogonal projector onto Autoseed excess subspace!

    # Population mean standardized scattering map of cats, projected strictly onto P_excess!
    Ms_cat = (M_cat - ch_mu) / ch_sd
    Ms_null = (M_null - ch_mu) / ch_sd
    # Excess difference: Cat population minus Phase-Scrambled Null, projected onto Autoseed modes!
    diff_pop = (Ms_cat.mean(dim=0) - Ms_null.mean(dim=0))  # (28, 16, 16)
    # Enforce exact left-right bilateral symmetry (pure population symmetry prior, zero photo asymmetry!)
    diff_sym = 0.5 * (diff_pop + torch.flip(diff_pop, dims=[2]))
    target_Ms_excess = torch.einsum("cd,dhw->chw", P_excess, diff_sym)  # (28, 16, 16)

    # Also compute the population-average cat-vs-null directional S1 excess (symmetric!)
    from vision_asa import soft_local_normalize
    def pop_s1(imgs):
        norms = [soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04) for im in imgs]
        xb = torch.from_numpy(np.stack(norms)[:, None, :, :]).float().to(dev)
        return mws_oriented_s1_diff(mws, xb).mean(dim=0)  # (18, 16, 16)

    s1_cat = pop_s1(cat_imgs)
    s1_null = pop_s1(scr_cats)
    s1_excess = s1_cat - s1_null
    # Mirror-symmetrize oriented S1 across vertical axis (angle l -> (L - l) % L)
    J, L = mws.J, mws.L
    s1_ex_jl = s1_excess.view(J, L, 16, 16)
    mirror_idx = [0] + [L - l for l in range(1, L)]
    s1_sym = 0.5 * (s1_ex_jl + torch.flip(s1_ex_jl[:, mirror_idx, :, :], dims=[3])).view(J * L, 16, 16)

    # Also compute the 12-mode excess activation map to identify the top constellation peaks!
    Mn_cat = F.normalize(Ms_cat, dim=1)
    Mn_null = F.normalize(Ms_null, dim=1)
    act_cat = F.softplus(5.0 * (torch.einsum("nchw,kc->nkhw", Mn_cat, V) - 0.30)) / 5.0
    act_null = F.softplus(5.0 * (torch.einsum("nchw,kc->nkhw", Mn_null, V) - 0.30)) / 5.0
    act_excess = (act_cat.mean(dim=0) - act_null.mean(dim=0))  # (K, 16, 16)
    act_excess_sym = 0.5 * (act_excess + torch.flip(act_excess, dims=[2]))

    # Dog population excess for Cat-minus-Dog contrast target
    M_dog = encode_images_to_maps(dog_imgs, mws, device=dev)
    Ms_dog = (M_dog - ch_mu) / ch_sd
    cd_diff = Ms_cat.mean(dim=0) - Ms_dog.mean(dim=0)
    cd_sym = 0.5 * (cd_diff + torch.flip(cd_diff, dims=[2]))
    target_Ms_cat_vs_dog = torch.einsum("cd,dhw->chw", P_excess, cd_sym)

    return dict(
        target_Ms_excess=target_Ms_excess,
        target_Ms_cat_vs_dog=target_Ms_cat_vs_dog,
        target_s1_excess=s1_sym,
        s1_null_mean=s1_null,
        act_excess_sym=act_excess_sym,
        V=V,
        P_excess=P_excess,
    )


def invert_platonic_excess_cat(
    mws, disc, pop_field, clf_bundle, H=128, W=128, steps=420, lr=0.075,
    mode_boost=1.8, contrast_weight=0.35, use_s1_excess=True, seed=2026, device="cuda"
):
    """Invert the PURE POPULATION-LEVEL "Platonic Excess Cat" directly from random noise!
    Optimizes ONLY through exact Morlet Wavelet Scattering to match:
      1. The 12-mode Autoseed excess-subspace spatial map (amplified by mode_boost so excess
         structure dominates over neutral background — zero single photo!),
      2. Optional bilateral-symmetric population S1 excess orientation field (zero photo!),
      3. Positive alignment along the 17-param MM-MWS-AS MDL Cat logit (zero NN!).
    Tracks full optimization trajectory for scientific verification!"""
    torch.manual_seed(seed)
    pre = make_fourier_precond(H, W, decay=1.18, device=device)
    sr = nn.Parameter(0.30 * torch.randn(1, 1, H, W // 2 + 1, device=device))
    si = nn.Parameter(0.30 * torch.randn(1, 1, H, W // 2 + 1, device=device))
    opt = torch.optim.Adam([sr, si], lr=lr)

    ch_mu = disc["ch_mu"].to(device)
    ch_sd = disc["ch_sd"].to(device)
    P_ex = pop_field["P_excess"].to(device)
    V = pop_field["V"].to(device)

    # Interpolate 16x16 population excess maps cleanly if H != 128 (e.g. H=256 -> 32x32 grid!)
    grid_h, grid_w = H // (2 ** mws.J), W // (2 ** mws.J)
    tgt_Ms = F.interpolate(pop_field["target_Ms_excess"][None], size=(grid_h, grid_w), mode="bilinear", align_corners=False)[0]
    tgt_cd = F.interpolate(pop_field["target_Ms_cat_vs_dog"][None], size=(grid_h, grid_w), mode="bilinear", align_corners=False)[0]
    tgt_s1 = F.interpolate((pop_field["s1_null_mean"] + mode_boost * pop_field["target_s1_excess"])[None],
                           size=(grid_h, grid_w), mode="bilinear", align_corners=False)[0]
    tgt_act = F.interpolate(pop_field["act_excess_sym"][None], size=(grid_h, grid_w), mode="bilinear", align_corners=False)[0]
    tgt_full = mode_boost * tgt_Ms + contrast_weight * tgt_cd

    # Unpack 17-param MM-MWS-AS linear classifier weights for differentiable cat-excess guidance
    w_vec = torch.from_numpy(clf_bundle["w_full"]).float().to(device)  # (K*4,)
    b_val = float(clf_bundle["b_full"])
    sigma_bg = 10.0 * (H / 128.0)

    # Radial masks for exact Level-1 mode readout
    yy = torch.linspace(-1.0, 1.0, grid_h, device=device)[:, None]
    xx = torch.linspace(-1.0, 1.0, grid_w, device=device)[None, :]
    rr = torch.sqrt(yy * yy + xx * xx)
    m_c = (rr <= 0.55).float()[None, None, :, :]
    m_o = (rr > 0.55).float()[None, None, :, :]

    traj = []
    for step in range(steps):
        opt.zero_grad()
        x = fourier_to_image(sr, si, pre, H, W)
        xn = differentiable_soft_local_norm(x, sigma_bg=sigma_bg, eps_floor=0.04)
        M = mws_forward_diff(mws, xn)  # (1, 28, gh, gw)
        Ms = (M - ch_mu) / ch_sd

        # Project current scattering strictly into the 12-mode Autoseed excess subspace
        Ms_proj = torch.einsum("cd,ndhw->nchw", P_ex, Ms)
        # 1. Match population Autoseed excess subspace map (interior cells)
        loss_sub = F.mse_loss(Ms_proj[:, :, 1:-1, 1:-1], tgt_full[None, :, 1:-1, 1:-1])

        # 2. Match spatial excess activation of the 12 continuous Autoseed modes
        Mn = F.normalize(Ms, dim=1)
        sim = torch.einsum("nchw,kc->nkhw", Mn, V)
        act = F.softplus(5.0 * (sim - 0.30)) / 5.0
        # Correlation / cosine alignment of spatial excess activation pattern
        loss_act = F.mse_loss(act[:, :, 1:-1, 1:-1], (0.25 + mode_boost * tgt_act[None, :, 1:-1, 1:-1]).clamp(min=0.0))

        # 3. Optional population-level bilateral oriented S1 excess field (purely population mean minus null!)
        loss_s1 = torch.tensor(0.0, device=device)
        if use_s1_excess:
            s1_cur = mws_oriented_s1_diff(mws, xn)
            loss_s1 = F.mse_loss(s1_cur[:, :, 1:-1, 1:-1], tgt_s1[None, :, 1:-1, 1:-1].clamp(min=0.0))

        # 4. Linear MM-MWS-AS cat excess axis (pure 17-param zero-NN classifier!)
        K = V.shape[0]
        flat = sim.view(1, K, -1)
        lse = torch.logsumexp(6.0 * flat, dim=2) / 6.0 - math.log(grid_h * grid_w) / 6.0
        g_m = act.mean(dim=(2, 3))
        c_m = (act * m_c).sum(dim=(2, 3)) / (m_c.sum() + 1e-5)
        o_m = (act * m_o).sum(dim=(2, 3)) / (m_o.sum() + 1e-5)
        f_l1 = torch.cat([lse, g_m, c_m, o_m], dim=1)[0]
        logit_as = (f_l1 * w_vec).sum() + b_val
        loss_cls = F.softplus(2.2 - logit_as)  # gently push into high-confidence excess cat region

        # 5. Clean natural dynamic range (no dead flat grey, no hard clipping)
        loss_dyn = 0.25 * ((x.mean() - 0.50) ** 2) + 0.25 * ((x.std() - 0.23) ** 2)

        loss = 1.0 * loss_sub + 2.2 * loss_act + (1.2 * loss_s1 if use_s1_excess else 0.0) + 0.18 * loss_cls + loss_dyn
        loss.backward()
        opt.step()

        if step in (0, 20, 50, 100, 180, 280, steps - 1):
            with torch.no_grad():
                p_as = float(torch.sigmoid(logit_as).item())
                traj.append(dict(step=step, loss=round(float(loss.item()), 4),
                                 loss_sub=round(float(loss_sub.item()), 4), p_mws_as=round(p_as, 4)))

    with torch.no_grad():
        x_fin = fourier_to_image(sr, si, pre, H, W)[0, 0].cpu().numpy()
    return x_fin, traj


def invert_pure_rgb_excess_cat(
    mws_256, disc_L, disc_RG, disc_BY, pop_L, pop_RG, pop_BY,
    H=256, W=256, steps=380, lr=0.075, seed=3033, device="cuda"
):
    """Pure 3-channel RGB Mathematical Scattering-Mode Inversion (ZERO photo, ZERO brushstrokes,
    ZERO neural network!): optimizes an RGB image directly from random noise so that its
    Luminance (L), Red-Green (RG), and Blue-Yellow (BY) Morlet Wavelet Scattering maps match
    the population-level Autoseed excess-mode subspaces discovered across RGB cats minus null!"""
    torch.manual_seed(seed)
    pre = make_fourier_precond(H, W, decay=1.20, device=device)
    sr = nn.Parameter(0.28 * torch.randn(1, 3, H, W // 2 + 1, device=device))
    si = nn.Parameter(0.28 * torch.randn(1, 3, H, W // 2 + 1, device=device))
    opt = torch.optim.Adam([sr, si], lr=lr)

    gh, gw = H // (2 ** mws_256.J), W // (2 ** mws_256.J)
    sigma_bg = 10.0 * (H / 128.0)

    def prep_ch(disc, pop, boost=2.0):
        t_ms = F.interpolate((boost * pop["target_Ms_excess"] + 0.4 * pop["target_Ms_cat_vs_dog"])[None],
                             size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device)
        t_s1 = F.interpolate((pop["s1_null_mean"] + boost * pop["target_s1_excess"])[None],
                             size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device)
        return dict(mu=disc["ch_mu"].to(device), sd=disc["ch_sd"].to(device),
                    P=pop["P_excess"].to(device), V=pop["V"].to(device),
                    t_ms=t_ms, t_s1=t_s1,
                    t_act=F.interpolate(pop["act_excess_sym"][None], size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device))

    cL = prep_ch(disc_L, pop_L, boost=2.1)
    cRG = prep_ch(disc_RG, pop_RG, boost=2.3)
    cBY = prep_ch(disc_BY, pop_BY, boost=2.3)

    for step in range(steps):
        opt.zero_grad()
        rgb = fourier_to_image(sr, si, pre, H, W)  # (1, 3, H, W) in [0, 1]
        R, G, B = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        L_ch = 0.299 * R + 0.587 * G + 0.114 * B
        RG_ch = (R - G) * 0.707
        BY_ch = (B - 0.5 * (R + G)) * 0.816

        loss_total = torch.tensor(0.0, device=device)
        for ch_t, cfg, w_c in [(L_ch, cL, 1.3), (RG_ch, cRG, 0.85), (BY_ch, cBY, 0.85)]:
            xn = differentiable_soft_local_norm(ch_t, sigma_bg=sigma_bg, eps_floor=0.04)
            M = mws_forward_diff(mws_256, xn)
            Ms = (M - cfg["mu"]) / cfg["sd"]
            Ms_proj = torch.einsum("cd,ndhw->nchw", cfg["P"], Ms)
            l_sub = F.mse_loss(Ms_proj[:, :, 1:-1, 1:-1], cfg["t_ms"][None, :, 1:-1, 1:-1])
            Mn = F.normalize(Ms, dim=1)
            sim = torch.einsum("nchw,kc->nkhw", Mn, cfg["V"])
            act = F.softplus(5.0 * (sim - 0.30)) / 5.0
            l_act = F.mse_loss(act[:, :, 1:-1, 1:-1], (0.25 + 2.0 * cfg["t_act"][None, :, 1:-1, 1:-1]).clamp(min=0.0))
            s1_c = mws_oriented_s1_diff(mws_256, xn)
            l_s1 = F.mse_loss(s1_c[:, :, 1:-1, 1:-1], cfg["t_s1"][None, :, 1:-1, 1:-1].clamp(min=0.0))
            loss_total = loss_total + w_c * (l_sub + 2.0 * l_act + 1.1 * l_s1)

        # Keep pleasant natural chromatic saturation & balanced luminance (pure statistics, zero filter!)
        loss_col = (
            0.25 * ((L_ch.mean() - 0.48) ** 2)
            + 0.25 * ((L_ch.std() - 0.22) ** 2)
            + 0.12 * (((R - G).std() - 0.14) ** 2 + ((0.5 * (R + G) - B).std() - 0.16) ** 2)
        )
        (loss_total + loss_col).backward()
        opt.step()

    with torch.no_grad():
        out_rgb = fourier_to_image(sr, si, pre, H, W)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(out_rgb, 0.0, 1.0)


# ==============================================================================
# 4. MAIN PIPELINE + INDEPENDENT CNN AUDIT + 300-DPI PURE INVERSION PRINTS
# ==============================================================================
def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK M: PURE MATHEMATICAL SCATTERING-MODE INVERSION ================", flush=True)

    # 1. Load dataset & discover MM-MWS-AS continuous excess modes (zero NN!)
    X_tr, y_tr, X_val, y_val, te_imgs, te_y = load_oxford_3way(n_tr=240, n_val=80, n_te=120, size=128)
    cat_tr = [im for im, y in zip(X_tr, y_tr) if y == 1]
    dog_tr = [im for im, y in zip(X_tr, y_tr) if y == 0]

    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    mws_256 = RotationInvariantMWS2D(H=256, W=256, J=3, L=6, device=device)

    disc = discover_multimode_shoulder_autoseed(cat_tr[:140], mws_128, n_null_reps=49, alpha=0.02, device=device, seed=42)
    print(f"  Discovered {disc['n_modes']} continuous RI-MWS Autoseed excess modes (zero NN!)", flush=True)

    # 2. Fit MM-MWS-AS linear classifier, RI-MWS Raw classifier, AND independent 241k CNN-Std!
    _, Xtr_as, Xtr_raw = extract_embedding_mode_features(X_tr, mws_128, disc, device=device)
    K = disc["n_modes"]
    sc_l1 = StandardScaler().fit(Xtr_as[:, :K * 4])
    clf_l1 = LogisticRegression(C=0.4, max_iter=1000).fit(sc_l1.transform(Xtr_as[:, :K * 4]), y_tr)
    # Collapse standardized linear model back to raw Level-1 features for exact differentiable guidance
    w_full = clf_l1.coef_[0] / (sc_l1.scale_ + 1e-8)
    b_full = float(clf_l1.intercept_[0] - np.sum(w_full * sc_l1.mean_))
    clf_bundle = dict(w_full=w_full, b_full=b_full, sc_l1=sc_l1, clf_l1=clf_l1)

    sc_raw = StandardScaler().fit(Xtr_raw)
    clf_raw = LogisticRegression(C=0.35, max_iter=1000).fit(sc_raw.transform(Xtr_raw), y_tr)

    print("  Training completely independent 241k-param CNN-Std (NEVER used during inversion)...", flush=True)
    cnn_indep, _, _ = train_cnn_earlystop(SmallPetCNN, X_tr, y_tr, X_val, y_val, epochs=35, seed=42)

    # 3. Compute PURE population-level excess-subspace target field (zero individual photo!)
    pop_field = compute_population_excess_subspace_field(mws_128, disc, cat_tr, dog_tr, device=device)

    # 4. Invert TOP 6 individual discovered excess modes strictly from pure random noise!
    print("  Inverting Top 6 pure single-mode Autoseed archetypes directly from noise...", flush=True)
    single_modes_imgs = []
    single_modes_meta = []
    for mi in range(min(6, disc["n_modes"])):
        im_m, cos_m = invert_single_mode(mws_128, disc, mi, H=128, W=128, steps=300, lr=0.08, seed=100 + mi, device=device)
        single_modes_imgs.append(im_m)
        single_modes_meta.append(dict(mode_idx=mi, enrichment=disc["modes"][mi]["enrichment"], cos_achieved=round(cos_m, 4)))
        print(f"    Mode #{mi+1} (enr={disc['modes'][mi]['enrichment']:.1f}x): achieved mean cosine={cos_m:.3f}", flush=True)

    # 5. Invert PURE Monochrome "Platonic Excess Cat" at 128x128 (for exact audit) AND native 256x256 (for print!)
    print("  Inverting Pure Monochrome Platonic Excess Cat (128x128 audit + 256x256 gallery)...", flush=True)
    plat_128_nos1, traj_nos1 = invert_platonic_excess_cat(
        mws_128, disc, pop_field, clf_bundle, H=128, W=128, steps=420, lr=0.075,
        mode_boost=1.9, use_s1_excess=False, seed=2025, device=device,
    )
    plat_128_full, traj_full = invert_platonic_excess_cat(
        mws_128, disc, pop_field, clf_bundle, H=128, W=128, steps=440, lr=0.075,
        mode_boost=2.0, use_s1_excess=True, seed=2026, device=device,
    )
    plat_256_mono, _ = invert_platonic_excess_cat(
        mws_256, disc, pop_field, clf_bundle, H=256, W=256, steps=420, lr=0.070,
        mode_boost=2.0, use_s1_excess=True, seed=2027, device=device,
    )

    # 6. Invert PURE 3-Channel RGB "Platonic Excess Cat" at native 256x256 (zero photo, zero brushstrokes, zero NN!)
    print("  Discovering RGB opponent Autoseed modes & inverting Pure RGB Platonic Excess Cat (256x256)...", flush=True)
    rgb_tr, rgb_y, _, _, _, _ = load_oxford_3way_rgb(n_tr=180, n_val=40, n_te=40, size=128)
    cats_rgb = [im for im, y in zip(rgb_tr, rgb_y) if y == 1]
    dogs_rgb = [im for im, y in zip(rgb_tr, rgb_y) if y == 0]
    cats_L, cats_RG, cats_BY = zip(*[rgb_to_opponent(im) for im in cats_rgb])
    dogs_L, dogs_RG, dogs_BY = zip(*[rgb_to_opponent(im) for im in dogs_rgb])

    disc_L = discover_multimode_shoulder_autoseed(list(cats_L)[:120], mws_128, n_null_reps=19, alpha=0.05, device=device, seed=11)
    disc_RG = discover_multimode_shoulder_autoseed(list(cats_RG)[:120], mws_128, n_null_reps=19, alpha=0.05, device=device, seed=12)
    disc_BY = discover_multimode_shoulder_autoseed(list(cats_BY)[:120], mws_128, n_null_reps=19, alpha=0.05, device=device, seed=13)
    pop_L = compute_population_excess_subspace_field(mws_128, disc_L, list(cats_L), list(dogs_L), device=device)
    pop_RG = compute_population_excess_subspace_field(mws_128, disc_RG, list(cats_RG), list(dogs_RG), device=device)
    pop_BY = compute_population_excess_subspace_field(mws_128, disc_BY, list(cats_BY), list(dogs_BY), device=device)

    plat_128_rgb = invert_pure_rgb_excess_cat(
        mws_128, disc_L, disc_RG, disc_BY, pop_L, pop_RG, pop_BY,
        H=128, W=128, steps=320, lr=0.075, seed=3032, device=device,
    )
    plat_256_rgb = invert_pure_rgb_excess_cat(
        mws_256, disc_L, disc_RG, disc_BY, pop_L, pop_RG, pop_BY,
        H=256, W=256, steps=340, lr=0.075, seed=3033, device=device,
    )
    # Audit RGB luminance at native 128x128 octave (no cross-octave downsampling shift!)
    plat_rgb_l128 = np.clip(
        0.299 * plat_128_rgb[:, :, 0] + 0.587 * plat_128_rgb[:, :, 1] + 0.114 * plat_128_rgb[:, :, 2],
        0.0, 1.0,
    ).astype(np.float32)

    # 7. STRICT INDEPENDENT AUDIT: Noise Null vs Single Modes vs Platonic Excess Cats vs Real Held-Out Cats!
    print("\n--- INDEPENDENT CLASSIFIER AUDIT ON PURE MATHEMATICAL INVERSIONS (ZERO PHOTO / ZERO NN) ---", flush=True)
    rng_n = np.random.default_rng(999)
    noise_nulls = [phase_scramble_image(cat_tr[i], rng_n) for i in range(20)]
    real_test_cats = [im for im, y in zip(te_imgs, te_y) if y == 1][:40]
    real_test_dogs = [im for im, y in zip(te_imgs, te_y) if y == 0][:40]

    def score_batch(imgs_list):
        _, Xa, Xr = extract_embedding_mode_features(imgs_list, mws_128, disc, device=device)
        p_as = clf_l1.predict_proba(sc_l1.transform(Xa[:, :K * 4]))[:, 1]
        p_raw = clf_raw.predict_proba(sc_raw.transform(Xr))[:, 1]
        p_cnn = predict_cnn(cnn_indep, device, imgs_list)
        return dict(
            p_mws_as=round(float(p_as.mean()), 4),
            p_mws_raw=round(float(p_raw.mean()), 4),
            p_indep_cnn=round(float(p_cnn.mean()), 4),
        )

    audit = dict(
        phase_scrambled_null=score_batch(noise_nulls),
        single_modes_avg=score_batch(single_modes_imgs),
        platonic_excess_ri_only=score_batch([plat_128_nos1]),
        platonic_excess_constellation=score_batch([plat_128_full]),
        platonic_excess_rgb_lum=score_batch([plat_rgb_l128]),
        real_test_cats=score_batch(real_test_cats),
        real_test_dogs=score_batch(real_test_dogs),
    )
    for k, v in audit.items():
        print(f"  [{k:30s}] P(Cat): MM-MWS-AS={v['p_mws_as']:.3f} | RI-MWS-Raw={v['p_mws_raw']:.3f} | Indep-CNN(241k)={v['p_indep_cnn']:.3f}", flush=True)

    # 8. Save 2 High-Resolution 2400x2400 (300 DPI) Gallery Prints (PURE BANDLIMITED FOURIER UPSAMPLE!)
    # Crop the unconstrained 1-cell (14px) outer scattering rim so prints are edge-to-edge museum-clean!
    mono_clean = plat_256_mono[14:-14, 14:-14]
    rgb_clean = plat_256_rgb[14:-14, 14:-14, :]

    # Print 7: Pure Monochrome Archival Platonic Excess Cat (subtle warm archival silver-gelatin tone, ZERO brushstrokes!)
    up_mono = bandlimited_upsample_2d(mono_clean, out_size=2160)
    lo, hi = np.percentile(up_mono, [1.5, 98.5])
    up_mono_n = np.clip((up_mono - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    canvas7 = np.ones((2400, 2400, 3), dtype=np.float32) * np.array([0.965, 0.957, 0.941], dtype=np.float32)
    m7 = np.stack([
        0.09 + 0.87 * (up_mono_n ** 0.95),
        0.085 + 0.85 * (up_mono_n ** 0.98),
        0.08 + 0.82 * (up_mono_n ** 1.03),
    ], axis=-1)
    canvas7[120:2280, 120:2280] = np.clip(m7, 0.0, 1.0)
    canvas7[118:120, 118:2282] = 0.14; canvas7[2280:2282, 118:2282] = 0.14
    canvas7[118:2282, 118:120] = 0.14; canvas7[118:2282, 2280:2282] = 0.14
    p7 = os.path.join(PRINTS_DIR, "mws_autoseed_print_07_platonic_excess_cat_monochrome.png")
    Image.fromarray((canvas7 * 255).astype(np.uint8)).save(p7, dpi=(300, 300))

    # Print 8: Pure RGB Scattering-Mode Inversion (ZERO photo, ZERO brushstrokes, ZERO neural network!)
    up_rgb = bandlimited_upsample_2d(rgb_clean, out_size=2160)
    for c in range(3):
        lo_c, hi_c = np.percentile(up_rgb[:, :, c], [1.5, 98.5])
        up_rgb[:, :, c] = np.clip((up_rgb[:, :, c] - lo_c) / max(hi_c - lo_c, 1e-5), 0.0, 1.0)
    canvas8 = np.ones((2400, 2400, 3), dtype=np.float32) * np.array([0.075, 0.085, 0.105], dtype=np.float32)
    canvas8[120:2280, 120:2280] = up_rgb
    canvas8[118:120, 118:2282] = 0.88; canvas8[2280:2282, 118:2282] = 0.88
    canvas8[118:2282, 118:120] = 0.88; canvas8[118:2282, 2280:2282] = 0.88
    p8 = os.path.join(PRINTS_DIR, "mws_autoseed_print_08_platonic_excess_cat_rgb.png")
    Image.fromarray((canvas8 * 255).astype(np.uint8)).save(p8, dpi=(300, 300))
    print(f"  Saved 300-DPI pure inversion prints:\n    {p7}\n    {p8}", flush=True)

    # 9. Save Summary JSON & Publication Figure
    summary = dict(
        elapsed_sec=round(time.time() - t0, 1),
        n_modes_gray=disc["n_modes"],
        n_modes_rgb=dict(L=disc_L["n_modes"], RG=disc_RG["n_modes"], BY=disc_BY["n_modes"]),
        single_modes_meta=single_modes_meta,
        traj_ri_only=traj_nos1,
        traj_constellation=traj_full,
        independent_audit=audit,
        prints=[p7, p8],
    )
    with open(os.path.join(OUT_DIR, "track_m_pure_mode_inversion.json"), "w") as f:
        json.dump(summary, f, indent=2)

    make_track_m_figure(single_modes_imgs, single_modes_meta, plat_128_nos1[8:-8, 8:-8], mono_clean, rgb_clean, audit, traj_full)


def make_track_m_figure(single_imgs, single_meta, plat_nos1, plat_mono, plat_rgb, audit, traj):
    fig = plt.figure(figsize=(15.5, 9.8), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track M: Pure Mathematical Scattering-Mode Inversion — Zero Photos, Zero Brushstrokes, Zero Neural Networks",
        fontsize=12.0, fontweight="bold", color="#0f172a", y=0.975,
    )
    fig.text(
        0.5, 0.945,
        "Direct Differentiable Morlet Wavelet Scattering Inversion from Random Noise Strictly Inside the Null-Subtracted Autoseed Excess Subspace",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    gs = fig.add_gridspec(2, 4, left=0.04, right=0.975, top=0.862, bottom=0.065, wspace=0.22, hspace=0.32)

    # Top row left (2 cols): 2x3 mosaic of the 6 Pure Single-Mode Excess Archetypes!
    gs_sub = gs[0, 0:2].subgridspec(2, 3, wspace=0.08, hspace=0.28)
    for i in range(min(6, len(single_imgs))):
        ax = fig.add_subplot(gs_sub[i // 3, i % 3])
        ax.imshow(single_imgs[i][8:-8, 8:-8], cmap="bone", vmin=0.05, vmax=0.95)
        ax.set_title(f"Mode #{i+1} ({single_meta[i]['enrichment']:.1f}×, cos={single_meta[i]['cos_achieved']:.2f})",
                     fontsize=7.3, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Top row col 2: Pure RI-Only Excess Subspace Inversion (no orientation map!)
    ax_ri = fig.add_subplot(gs[0, 2])
    ax_ri.imshow(plat_nos1, cmap="bone", vmin=0.05, vmax=0.95)
    ax_ri.set_title("B. Pure RI-MWS Excess Subspace\n(Zero S1, Zero Photo, Zero NN)", fontsize=8.6, fontweight="bold", pad=6)
    ax_ri.set_xticks([]); ax_ri.set_yticks([])

    # Top row col 3: Pure Monochrome "Platonic Excess Cat" (256x256 native!)
    ax_mo = fig.add_subplot(gs[0, 3])
    ax_mo.imshow(plat_mono, cmap="bone", vmin=0.05, vmax=0.95)
    ax_mo.set_title("C. Pure Platonic Excess Cat (Mono)\n(256×256 Scattering Inversion)", fontsize=8.6, fontweight="bold", pad=6)
    ax_mo.set_xticks([]); ax_mo.set_yticks([])

    # Bottom row col 0-1: Pure RGB "Platonic Excess Cat" (256x256 native!)
    ax_rgb = fig.add_subplot(gs[1, 0:2])
    # Display with archival contrast stretch matching Print 8
    rgb_d = plat_rgb.copy()
    for c in range(3):
        lo, hi = np.percentile(rgb_d[:, :, c], [1.5, 98.5])
        rgb_d[:, :, c] = np.clip((rgb_d[:, :, c] - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    ax_rgb.imshow(rgb_d)
    ax_rgb.set_title("D. Pure RGB Scattering-Mode Inversion (Print 8 — Zero Photo, Zero Brushstroke, Zero NN)",
                     fontsize=8.6, fontweight="bold", pad=6)
    ax_rgb.set_xticks([]); ax_rgb.set_yticks([])

    # Bottom row col 2-3: Independent Classifier Audit (MM-MWS-AS vs RI-MWS-Raw vs Independent 241k CNN!)
    ax_au = fig.add_subplot(gs[1, 2:4])
    groups = [
        ("Phase-Scrambled\nNull", "phase_scrambled_null"),
        ("6 Single\nModes", "single_modes_avg"),
        ("Platonic\nRI-Only", "platonic_excess_ri_only"),
        ("Platonic\nMono Cat", "platonic_excess_constellation"),
        ("Platonic\nRGB Lum", "platonic_excess_rgb_lum"),
        ("Real Test\nCats", "real_test_cats"),
        ("Real Test\nDogs", "real_test_dogs"),
    ]
    x = np.arange(len(groups)); w = 0.25
    for si, (mk, lbl, col) in enumerate([
        ("p_mws_as", "MM-MWS-AS (17p, 0 NN)", "#1d4ed8"),
        ("p_mws_raw", "RI-MWS Raw (85p, 0 NN)", "#0284c7"),
        ("p_indep_cnn", "Independent CNN (241k, unseen)", "#dc2626"),
    ]):
        vs = [audit[gk][mk] for _, gk in groups]
        bs = ax_au.bar(x + (si - 1.0) * w, vs, w, color=col, edgecolor="#0f172a", lw=0.5, label=lbl)
        for b in bs:
            ax_au.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.2f}",
                       ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax_au.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax_au.set_xticks(x); ax_au.set_xticklabels([g[0] for g in groups], fontsize=7.4)
    ax_au.set_ylim(0, 1.24)
    ax_au.set_ylabel("Predicted P(Cat)", fontsize=8.3, fontweight="bold")
    ax_au.set_title("E. Independent Audit: Do Classifiers Recognize Pure Excess Inversions as Cats?",
                    fontsize=8.7, fontweight="bold", pad=6)
    ax_au.legend(loc="upper center", fontsize=7.2, frameon=True, framealpha=0.95, ncol=3)
    ax_au.grid(axis="y", ls="--", alpha=0.3)
    ax_au.spines["top"].set_visible(False); ax_au.spines["right"].set_visible(False)

    # Label Panel A clearly above the 2x3 mosaic
    fig.text(0.255, 0.904, "A. Top 6 Individual Autoseed Excess Modes Inverted Strictly from Random Noise",
             ha="center", va="center", fontsize=8.7, fontweight="bold", color="#0f172a")

    pdf_p = os.path.join(OUT_DIR, "track_m_pure_mode_inversion.pdf")
    png_p = os.path.join(OUT_DIR, "track_m_pure_mode_inversion.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
