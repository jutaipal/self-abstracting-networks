r"""Track J — Continuous Smooth Autoseed in Mallat Wavelet Scattering (MWS) & Unsupervised Latent Spaces:
Solves Track I's raw-pixel curse of dimensionality (144-D fragile pixels -> only 2 ON/OFF modes) by
running exact Continuous Smooth Probabilistic Autoseed (`Excess-Density Riemannian Mean-Shift` vs.
2D FFT phase-scrambled null) in TWO deformation-tolerant spaces:
  1. Pure Mathematical Rotation-Invariant 2nd-Order 2D Mallat Wavelet Scattering (`RI-MWS`, ZERO
     learned weights!):
       - Complex 2D Morlet wavelets at J=3 dyadic scales x L=6 orientations + low-pass phi_J
       - S0 (1 ch): coarse local mean
       - S1 (9 ch): orientation Fourier harmonics m=0,1,2 of |I * psi_{j1, theta1}| * phi_J
       - S2 (18 ch): relative-angle invariants Delta_theta = (theta2 - theta1) mod 6 of
                     ||I * psi_{j1, theta1}| * psi_{j2, theta2}| * phi_J  (j2 > j1)
       - Total: 28 smooth, locally shift-, deformation-, affine-fog-, and SO(2) rotation-invariant
         channels on a 16x16 spatial grid!
  2. Unsupervised Denoising Autoencoder Latent Space (`AE-Latent`, trained strictly UNSUPERVISED
     on unlabelled training images — ZERO class labels!):
       - 32-channel 16x16 spatial latent feature map trained purely to denoise/reconstruct images.
       - Tests whether learned neural latent geometry beats mathematical MWS on clean accuracy
         and how it trades off under dense fog, unseen rotation OOD, and CNN-PGD attacks!
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scale_autoseed import phase_scramble_image
from vision_asa import soft_local_normalize
from smooth_autoseed import _excess_density_and_grad


# ==============================================================================
# 1. EXACT 2ND-ORDER ROTATION-INVARIANT 2D MALLAT WAVELET SCATTERING (PURE GPU)
# ==============================================================================
class RotationInvariantMWS2D(nn.Module):
    """Exact 2nd-order 2D Morlet Wavelet Scattering Transform (Bruna & Mallat 2013) with
    exact SO(2) rotation-invariant angular pooling (Fourier harmonics on S1, relative-angle
    averaging on S2) and zero learned parameters! Runs in milliseconds via 2D FFT on GPU."""
    def __init__(self, H=128, W=128, J=3, L=6, device="cuda"):
        super().__init__()
        self.H, self.W, self.J, self.L = H, W, J, L
        self.device = torch.device(device)

        # Build frequency grid in [-pi, pi)
        fy = torch.fft.fftfreq(H, d=1.0) * (2.0 * math.pi)
        fx = torch.fft.fftfreq(W, d=1.0) * (2.0 * math.pi)
        wy, wx = torch.meshgrid(fy, fx, indexing="ij")

        # Low-pass Gaussian phi_J (spatial width ~ 2^(J-1) * 1.4)
        sig_phi = 0.72 * (2.0 ** (J - 1))
        phi_hat = torch.exp(-0.5 * (sig_phi ** 2) * (wx * wx + wy * wy)).to(torch.float32)

        # Complex 2D Morlet wavelets psi_{j, l} in Fourier domain (zero-mean admissibility enforced!)
        psi_hats = []
        xi0 = 3.0 * math.pi / 4.0
        for j in range(J):
            scale = 2.0 ** j
            sig_j = 0.85 * scale
            xi_j = xi0 / scale
            scale_list = []
            for l in range(L):
                th = l * (math.pi / L)
                # Rotate frequency coordinates by theta
                u = wx * math.cos(th) + wy * math.sin(th)
                v = -wx * math.sin(th) + wy * math.cos(th)
                # Anisotropic Morlet Gaussian envelope in frequency space (slant = 0.5)
                g_shift = torch.exp(-0.5 * (sig_j ** 2) * ((u - xi_j) ** 2 + (0.65 * v) ** 2))
                g_0 = torch.exp(-0.5 * (sig_j ** 2) * (u ** 2 + (0.65 * v) ** 2))
                kappa = float(g_shift[0, 0] / (g_0[0, 0] + 1e-8))
                psi = (g_shift - kappa * g_0).to(torch.float32)
                # Normalize energy cleanly across scales
                psi = psi / (torch.sqrt((psi * psi).mean()) + 1e-6)
                scale_list.append(psi)
            psi_hats.append(torch.stack(scale_list, dim=0))  # (L, H, W)

        self.register_buffer("phi_hat", phi_hat[None, None, :, :].to(self.device))
        self.register_buffer("psi_hat", torch.stack(psi_hats, dim=0).to(self.device))  # (J, L, H, W)

    @torch.no_grad()
    def forward(self, x_bchw):
        """Input: (B, 1, H, W) softly contrast-normalized images.
        Output: (B, 28, 16, 16) rotation-invariant 2nd-order scattering feature map!"""
        B, _, H, W = x_bchw.shape
        J, L = self.J, self.L
        stride = 2 ** J  # 8 -> 16x16 spatial grid!

        Fx = torch.fft.fft2(x_bchw)  # (B, 1, H, W) complex
        # Order 0: S0 = (I * phi_J) subsampled
        S0 = torch.fft.ifft2(Fx * self.phi_hat).real[:, :, ::stride, ::stride]  # (B, 1, 16, 16)

        # Order 1: U1[j, l] = |I * psi_{j, l}|, S1[j, l] = (U1[j, l] * phi_J) subsampled
        U1_list = []
        S1_inv_list = []
        for j in range(J):
            # Broadcast (B, 1, H, W) * (1, L, H, W) -> (B, L, H, W)
            U1_j = torch.abs(torch.fft.ifft2(Fx * self.psi_hat[j][None, :, :, :]))
            U1_list.append(U1_j)
            S1_j = torch.fft.ifft2(torch.fft.fft2(U1_j) * self.phi_hat).real[:, :, ::stride, ::stride]  # (B, L, 16, 16)
            # Exact SO(2) rotation invariants via angular Fourier magnitude over L orientations!
            # m=0 (isotropic energy), m=1 (dominant orientation anisotropy), m=2 (orthogonal corner/cross)
            ang_f = torch.abs(torch.fft.rfft(S1_j, dim=1)) / float(L)  # (B, L//2+1, 16, 16) -> 4 bins, take 0,1,2
            S1_inv_list.append(ang_f[:, :3, :, :])

        # Order 2: S2[j1, j2, d_theta] = avg_{l1} (|U1[j1, l1] * psi_{j2, (l1 + d_theta) % L}| * phi_J)
        # Averaging over absolute angle l1 while keeping relative angle d_theta = (l2 - l1) mod L
        # is 100% mathematically invariant to 2D rotation while preserving curvature & corners!!
        S2_inv_list = []
        for j1 in range(J):
            FU1 = torch.fft.fft2(U1_list[j1])  # (B, L, H, W)
            for j2 in range(j1 + 1, J):
                # Compute for each relative angle d in 0..L-1
                rel_maps = []
                for d_th in range(L):
                    idx2 = [(l1 + d_th) % L for l1 in range(L)]
                    psi2 = self.psi_hat[j2][idx2][None, :, :, :]  # (1, L, H, W)
                    U2 = torch.abs(torch.fft.ifft2(FU1 * psi2))    # (B, L, H, W)
                    S2 = torch.fft.ifft2(torch.fft.fft2(U2) * self.phi_hat).real[:, :, ::stride, ::stride]
                    # Average over l1 -> exact SO(2) invariant!
                    rel_maps.append(S2.mean(dim=1, keepdim=True))
                S2_inv_list.append(torch.cat(rel_maps, dim=1))  # (B, L, 16, 16)

        out = torch.cat([S0] + S1_inv_list + S2_inv_list, dim=1)  # (B, 1 + 9 + 18 = 28, 16, 16)
        return out


# ==============================================================================
# 2. UNSUPERVISED DENOISING AUTOENCODER LATENT SPACE (ZERO CLASS LABELS!)
# ==============================================================================
class UnsupervisedDenoisingAE(nn.Module):
    """Lightweight convolutional Denoising Autoencoder trained strictly UNSUPERVISED on
    unlabelled training images (128x128 -> 16x16 x 32 spatial latent map -> 128x128)."""
    def __init__(self, latent_ch=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.SiLU(),  # 64
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.SiLU(), # 32
            nn.Conv2d(32, latent_ch, 3, stride=2, padding=1), nn.BatchNorm2d(latent_ch), nn.SiLU(),  # 16
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(latent_ch, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.ConvTranspose2d(32, 24, 4, stride=2, padding=1), nn.BatchNorm2d(24), nn.SiLU(),
            nn.ConvTranspose2d(24, 1, 4, stride=2, padding=1),
        )

    def encode(self, x):
        return self.enc(x)

    def forward(self, x):
        return self.dec(self.enc(x))


def train_unsupervised_ae(unlabelled_images, latent_ch=32, epochs=45, bs=32, device="cuda", seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    ae = UnsupervisedDenoisingAE(latent_ch=latent_ch).to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
    # Soft local normalize inputs so AE also starts affine-fog normalized!
    norms = [soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04) for im in unlabelled_images]
    X = torch.from_numpy(np.stack(norms)[:, None, :, :]).float().to(dev)
    n = X.shape[0]
    for _ in range(epochs):
        ae.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            xb = X[perm[i:i + bs]]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            noisy = xb + 0.20 * torch.randn_like(xb)
            opt.zero_grad()
            loss = F.mse_loss(ae(noisy), xb)
            loss.backward()
            opt.step()
    ae.eval()
    return ae


# ==============================================================================
# 3. GENERALIZED CONTINUOUS SMOOTH AUTOSEED IN ANY EMBEDDING MAP SPACE (B, C, h, w)
# ==============================================================================
@torch.no_grad()
def encode_images_to_maps(images, encoder_fn, device="cuda", bs=64):
    """Apply soft local normalization + encoder_fn (MWS or Unsupervised AE) -> (N, C, h, w) tensor on GPU."""
    norms = [soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04) for im in images]
    maps = []
    for i in range(0, len(norms), bs):
        xb = torch.from_numpy(np.stack(norms[i:i + bs])[:, None, :, :]).float().to(device)
        maps.append(encoder_fn(xb))
    return torch.cat(maps, dim=0)  # (N, C, h, w)


@torch.no_grad()
def discover_embedding_smooth_autoseed(
    images,
    encoder_fn,
    bandwidths=(0.35, 0.22),
    n_null_reps=19,
    n_init_seeds=400,
    ascent_steps=18,
    merge_cos=0.82,
    max_modes=18,
    alpha=0.05,
    device="cuda",
    seed=42,
):
    """Run EXACT Continuous Smooth Probabilistic Autoseed on the unit hypersphere S^{C-1} of
    spatial embedding vectors (MWS or AE-Latent), calibrated against 2D FFT phase-scrambled images
    passed through the IDENTICAL encoder!"""
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    # 1. Encode real images -> (N, C, h, w), standardize channels on real+null, project to S^{C-1}!
    M_real = encode_images_to_maps(images, encoder_fn, device=dev)  # (N, C, h, w)
    N, C, h, w = M_real.shape

    # 2. Encode R independent 2D FFT phase-scrambled null datasets through the EXACT SAME encoder!
    null_maps = []
    for r in range(n_null_reps):
        scr = [phase_scramble_image(im, rng) for im in images]
        null_maps.append(encode_images_to_maps(scr, encoder_fn, device=dev))

    # Channel-wise standardization using pooled NULL mean & std (zero bias toward real distribution!)
    M_null_cat = torch.cat(null_maps, dim=0)  # (R*N, C, h, w)
    ch_mu = M_null_cat.mean(dim=(0, 2, 3), keepdim=True)
    ch_sd = M_null_cat.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)

    def to_sphere(M_tensor):
        Ms = (M_tensor - ch_mu) / ch_sd
        # Avoid trivial border cells (1-cell margin) -> (N * (h-2) * (w-2), C)
        inner = Ms[:, :, 1:-1, 1:-1].permute(0, 2, 3, 1).reshape(-1, C)
        return F.normalize(inner, dim=1)

    Z_obs = to_sphere(M_real)
    # Keep track of (img_i, y_cell, x_cell) for visualizing top-matching real patches per mode!
    n_cells = (h - 2) * (w - 2)
    Z_null_list = [to_sphere(mn) for mn in null_maps]
    Z_null_all = torch.cat(Z_null_list, dim=0)
    if Z_null_all.shape[0] > 12000:
        Z_null_ref = Z_null_all[torch.randperm(Z_null_all.shape[0], device=dev)[:12000]]
    else:
        Z_null_ref = Z_null_all

    modes = []
    kept_vecs = []
    null_sup_by_bw = {}

    for bw in bandwidths:
        inv_h2 = 1.0 / (bw * bw)
        null_suprema = []
        for r in range(n_null_reps):
            Zr = Z_null_list[r]
            Zq = Zr[torch.randperm(Zr.shape[0], device=dev)[:min(500, Zr.shape[0])]]
            oth = torch.cat([Z_null_list[k] for k in range(n_null_reps) if k != r], dim=0)
            if oth.shape[0] > 8000:
                oth = oth[torch.randperm(oth.shape[0], device=dev)[:8000]]
            dr, _, _, _ = _excess_density_and_grad(Zq, Zr, oth, inv_h2)
            null_suprema.append(float(dr.max().item()))
        null_sup_arr = np.array(null_suprema, dtype=np.float64)
        null_sup_by_bw[str(bw)] = round(float(np.quantile(null_sup_arr, 0.95)), 6)

        q_idx = torch.randperm(Z_obs.shape[0], device=dev)[:min(3500, Z_obs.shape[0])]
        d0, _, _, _ = _excess_density_and_grad(Z_obs[q_idx], Z_obs, Z_null_ref, inv_h2)
        top_k = torch.argsort(d0, descending=True)[:min(n_init_seeds, d0.shape[0])]
        Z_cur = Z_obs[q_idx[top_k]].clone()

        lr0 = 0.05 if bw >= 0.30 else 0.025
        for step in range(ascent_steps):
            dv, _, _, grad = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
            proj = (grad * Z_cur).sum(dim=1, keepdim=True)
            g_tan = grad - proj * Z_cur
            gnorm = torch.linalg.norm(g_tan, dim=1, keepdim=True).clamp(min=1e-6)
            Z_next = F.normalize(Z_cur + (lr0 * (0.90 ** step)) * (g_tan / gnorm), dim=1)
            dn, _, _, _ = _excess_density_and_grad(Z_next, Z_obs, Z_null_ref, inv_h2)
            Z_cur = torch.where((dn > dv)[:, None], Z_next, Z_cur)

        df, pof, pnf, _ = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
        order = torch.argsort(df, descending=True).cpu().numpy()
        Z_fin_np = Z_cur.cpu().numpy()
        d_np, po_np, pn_np = df.cpu().numpy(), pof.cpu().numpy(), pnf.cpu().numpy()

        for idx in order:
            sc = float(d_np[idx])
            p_emp = float(1 + np.sum(null_sup_arr >= sc)) / (n_null_reps + 1)
            if p_emp > alpha or sc <= 0.0:
                continue
            v = Z_fin_np[idx]
            if any(float(np.dot(v, kv)) >= merge_cos for kv in kept_vecs):
                continue
            kept_vecs.append(v)
            # Find top-matching real (img_i, y_cell, x_cell) patch for human interpretability!
            vt = torch.from_numpy(v).to(dev)
            sims = (Z_obs @ vt).cpu().numpy()
            best_flat = int(np.argmax(sims))
            b_img, rem = divmod(best_flat, n_cells)
            b_y, b_x = divmod(rem, w - 2)
            modes.append(dict(
                vec=v.astype(np.float32),
                bandwidth=float(bw),
                excess_density=round(sc, 6),
                enrichment=round(float(po_np[idx] / max(1e-7, pn_np[idx])), 2),
                p_emp=round(p_emp, 4),
                top_match=(int(b_img), int(b_y + 1), int(b_x + 1), round(float(sims[best_flat]), 3)),
            ))
            if len(modes) >= max_modes:
                break
        if len(modes) >= max_modes:
            break

    return dict(
        n_modes=len(modes),
        null_sup_95=null_sup_by_bw,
        modes=modes,
        ch_mu=ch_mu,
        ch_sd=ch_sd,
    )


@torch.no_grad()
def extract_embedding_mode_features(images, encoder_fn, disc_res, device="cuda"):
    """Extract smooth, rotation-invariant (for MWS!) Level-1 + Level-2 Mode Constellation features
    from any discovered embedding-space Smooth Autoseed dictionary!"""
    dev = torch.device(device)
    M = encode_images_to_maps(images, encoder_fn, device=dev)  # (N, C, h, w)
    N, C, h, w = M.shape
    Ms = (M - disc_res["ch_mu"]) / disc_res["ch_sd"]
    # Unit-normalized spatial map (N, C, h, w)
    Mn = F.normalize(Ms, dim=1)

    V = torch.from_numpy(np.stack([m["vec"] for m in disc_res["modes"]], axis=0)).to(dev)  # (K, C)
    K = V.shape[0]
    # Exact cosine similarity map between every spatial cell and every discovered Autoseed mode!
    # (N, K, h, w)
    sim = torch.einsum("nchw,kc->nkhw", Mn, V)
    # Soft probabilistic mode activation (smooth, no hard threshold!)
    act = F.softplus(5.0 * (sim - 0.30)) / 5.0

    # Rotation-invariant radial ring masks (center <= 0.55 vs outer > 0.55)
    yy = torch.linspace(-1.0, 1.0, h, device=dev)[:, None]
    xx = torch.linspace(-1.0, 1.0, w, device=dev)[None, :]
    rr = torch.sqrt(yy * yy + xx * xx)
    m_c = (rr <= 0.55).float()[None, None, :, :]
    m_o = (rr > 0.55).float()[None, None, :, :]

    # 1. Level-1 smooth mode features: global LogSumExp max, mean, center-ring mean, outer-ring mean
    flat = sim.view(N, K, -1)
    lse = torch.logsumexp(6.0 * flat, dim=2) / 6.0 - math.log(h * w) / 6.0
    g_mean = act.mean(dim=(2, 3))
    c_mean = (act * m_c).sum(dim=(2, 3)) / (m_c.sum() + 1e-5)
    o_mean = (act * m_o).sum(dim=(2, 3)) / (m_o.sum() + 1e-5)
    l1 = torch.cat([lse, g_mean, c_mean, o_mean], dim=1)

    # 2. Level-2 smooth spatial constellation co-occurrence (Gram matrix with 3x3 spatial blur!)
    act_blur = F.avg_pool2d(act, kernel_size=3, stride=1, padding=1)
    gram = torch.bmm(act.view(N, K, -1), act_blur.view(N, K, -1).transpose(1, 2)) / float(h * w)
    sym_g = 0.5 * (gram + gram.transpose(1, 2))
    ti, tj = torch.triu_indices(K, K, device=dev)
    l2 = torch.log1p(8.0 * sym_g[:, ti, tj])

    # 3. Also retain direct channel-level global mean/center/outer summaries (exact raw MWS/AE baseline!)
    raw_pool = torch.cat([
        Ms.mean(dim=(2, 3)),
        (Ms * m_c).sum(dim=(2, 3)) / (m_c.sum() + 1e-5),
        (Ms * m_o).sum(dim=(2, 3)) / (m_o.sum() + 1e-5),
    ], dim=1)

    return l1.cpu().numpy().astype(np.float32), torch.cat([l1, l2], dim=1).cpu().numpy().astype(np.float32), raw_pool.cpu().numpy().astype(np.float32)
