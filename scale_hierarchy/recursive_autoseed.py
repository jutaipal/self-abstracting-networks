r"""Track V — Universal Recursive Multi-Level Continuous Autoseed (`RM-Autoseed`) with Null-Falsified `FG_MASK`.

Mathematical Unification:
At EVERY hierarchy level l = 1, 2, ..., L, the EXACT SAME domain-agnostic Autoseed operator:

    A_l : (Field F^(l) on (Omega_l, G_l), Structural Null N_l)
            ---> (Excess Modes M_l, Calibrated Activation Map A^(l), Coarsened Field F^(l+1), FG_MASK W^(l))

is applied recursively:
  - Level 1 (V1 -> V2): Local group-equivariant scattering field vs. Phase-Scrambled Null N_1
                        -> discovers local continuous primitives (V2 modes).
  - Level 2 (V2 -> V4): Equivariant spatial-constellation lifting (1D asymmetric/surround rings or
                        2D exact SO(2) angular-harmonic rings m=0,1,2 + outer ring + relative dipole)
                        vs. Spatially-Shuffled Null N_2 (exact same marginal V2 activations, zero geometry!)
                        -> discovers mid-level multi-part constellations (V4 modes).
  - Level 3 (V4 -> IT): Second recursive constellation lifting vs. Spatially-Shuffled Null N_3
                        -> discovers object-level super-constellations (IT modes).
  - Null-Falsified Foreground Mask (`FG_MASK`, ZERO bounding-box labels!):
                        Top-down + bottom-up smoothed multi-level constellation excess score
                        W_FG(u) = softmax(tau * Smooth(E_V4(u) + E_IT(u))) combined with
                        biologically-inspired competitive LogSumExp (`LSE_beta`) readout!

Runs UNCHANGED across BOTH:
  1. 1D continuous cluttered streams (continuous extension of Taipale & Ukkonen's 1D DNA AutoSeed), AND
  2. 2D continuous vision (grayscale & RGB, exact SO(2) rotation-invariant at EVERY level, ZERO NN weights!).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scale_autoseed import phase_scramble_image
from vision_asa import soft_local_normalize
from smooth_autoseed import _excess_density_and_grad
from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps


# ==============================================================================
# 1. DOMAIN-AGNOSTIC SPHERICAL SHOULDER AUTOSEED OPERATOR (ANY FIELD N x C x S)
# ==============================================================================
@torch.no_grad()
def discover_field_shoulder_modes(
    F_real,          # (N, C, S) float tensor on GPU (any 1D/2D/graph site layout!)
    F_null_list,     # list of R tensors each (N, C, S) from structural null N_l
    pca_dim=32,      # optional unsupervised SVD/PCA projection to avoid high-D sphere curse (0 = off)
    bandwidths=(0.35, 0.22),
    n_init_seeds=400,
    ascent_steps=18,
    merge_cos=0.80,
    max_modes=18,
    alpha=0.04,
    min_enrich=1.18,
    null_thresh_q=0.72,
    device="cuda",
    seed=42,
):
    """Universal non-subtractive Riemannian shoulder discovery on the unit hypersphere S^{D-1}
    for ANY continuous spatial/sequence/graph feature field F: (N, C, S) vs. R structural null
    replicates. Strictly UNSUPERVISED (zero class labels, zero neural network weights)."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    F_real = F_real.to(dev).float()
    N, C, S = F_real.shape
    R = len(F_null_list)

    # 1. Unsupervised channel standardization across pooled real + null (zero leakage!)
    F_null_cat = torch.cat([fn.to(dev).float() for fn in F_null_list], dim=0)  # (R*N, C, S)
    pool = torch.cat([F_real, F_null_cat[:N]], dim=0)
    ch_mu = pool.mean(dim=(0, 2), keepdim=True)
    ch_sd = pool.std(dim=(0, 2), keepdim=True).clamp(min=1e-4)

    Xr = ((F_real - ch_mu) / ch_sd).permute(0, 2, 1).reshape(-1, C)  # (N*S, C)
    Xns = [((fn.to(dev).float() - ch_mu) / ch_sd).permute(0, 2, 1).reshape(-1, C) for fn in F_null_list]

    # 2. Optional unsupervised orthogonal PCA projection (exact SO(2) invariant if input is SO(2) invariant!)
    if pca_dim and C > pca_dim:
        X_pca_fit = torch.cat([Xr, Xns[0]], dim=0)
        if X_pca_fit.shape[0] > 16000:
            idx = torch.randperm(X_pca_fit.shape[0], device=dev)[:16000]
            X_pca_fit = X_pca_fit[idx]
        X_pca_fit = X_pca_fit - X_pca_fit.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(X_pca_fit, full_matrices=False)
        proj = Vh[:pca_dim].T.contiguous()  # (C, pca_dim)
        D = pca_dim
        Xr = Xr @ proj
        Xns = [xn @ proj for xn in Xns]
    else:
        proj = None
        D = C

    # Project onto unit hypersphere S^{D-1}
    Zr = F.normalize(Xr, dim=1)
    Zns = [F.normalize(xn, dim=1) for xn in Xns]

    # Subsample clouds for fast, stable Riemannian kernel density ascent
    M_cloud = min(Zr.shape[0], 6000)
    idx_r = torch.randperm(Zr.shape[0], device=dev)[:M_cloud]
    Xr_sub = Zr[idx_r]
    Xn_pool = torch.cat(Zns[:min(R, 4)], dim=0)
    idx_n = torch.randperm(Xn_pool.shape[0], device=dev)[:min(Xn_pool.shape[0], 10000)]
    Xn_sub = Xn_pool[idx_n]

    # Non-subtractive multi-bandwidth Riemannian mean-shift ascent from BOTH real samples AND
    # diverse far-from-mean seeds so rare shoulder modes are recovered alongside dominant modes!
    cand_vecs = []
    cand_scores = []
    cand_sig = []

    for sigma in bandwidths:
        inv_h2 = 1.0 / (sigma ** 2)
        n_s = min(n_init_seeds, Xr_sub.shape[0])
        perm_s = torch.randperm(Xr_sub.shape[0], device=dev)[:n_s]
        U = Xr_sub[perm_s].clone()
        lr_step = 0.45 * (sigma ** 2)
        for _ in range(ascent_steps):
            ex, _, _, g = _excess_density_and_grad(U, Xr_sub, Xn_sub, inv_h2)
            g = g - (g * U).sum(dim=1, keepdim=True) * U  # exact Riemannian tangent projection on S^{D-1}
            gn = g.norm(dim=1, keepdim=True).clamp(min=1e-6)
            U = F.normalize(U + lr_step * (g / gn) * torch.tanh(gn), dim=1)
        ex_f, _, _, _ = _excess_density_and_grad(U, Xr_sub, Xn_sub, inv_h2)
        pos = ex_f > 0.0
        if pos.any():
            cand_vecs.append(U[pos])
            cand_scores.append(ex_f[pos])
            cand_sig.append(torch.full((int(pos.sum()),), float(sigma), device=dev))

    if not cand_vecs:
        # Fallback: take top principal directions if excess is weak
        V_fb = F.normalize(torch.eye(D, device=dev)[:min(4, D)], dim=1)
        return dict(
            modes=[dict(vec=v.cpu().numpy(), sigma=0.30, enrich=1.0, p_emp=1.0, tau=0.20) for v in V_fb],
            V=V_fb,
            taus=torch.full((V_fb.shape[0],), 0.20, device=dev),
            ch_mu=ch_mu,
            ch_sd=ch_sd,
            proj=proj,
            n_modes=int(V_fb.shape[0]),
            in_ch=C,
            sub_dim=D,
        )

    all_U = torch.cat(cand_vecs, dim=0)
    all_S = torch.cat(cand_scores, dim=0)
    all_sig = torch.cat(cand_sig, dim=0)

    # Deduplicate candidates via cosine similarity (greedy by excess density)
    order = torch.argsort(all_S, descending=True)
    kept_u, kept_sig = [], []
    for idx in order.tolist():
        u = all_U[idx]
        if kept_u:
            dots = torch.stack(kept_u, dim=0) @ u
            if float(dots.max().item()) > merge_cos:
                continue
        kept_u.append(u)
        kept_sig.append(float(all_sig[idx].item()))
        if len(kept_u) >= max_modes * 3:
            break

    # Calibrate EVERY candidate against ALL R structural null replicates!
    # Also compute per-mode self-calibrated null threshold tau_k (q-th quantile on null)!
    V_cand = torch.stack(kept_u, dim=0)  # (M_c, D)
    real_dots = Zr @ V_cand.T  # (N*S, M_c)

    # Evaluate smooth kernel mass at each candidate sigma
    sig_t = torch.tensor(kept_sig, device=dev)[None, :]  # (1, M_c)
    real_mass = torch.exp(-(1.0 - real_dots).clamp(min=0.0) / (sig_t ** 2)).mean(dim=0)  # (M_c,)

    null_masses = []
    null_dots_sample = []
    for r_i, zn in enumerate(Zns):
        nd = zn @ V_cand.T
        nm = torch.exp(-(1.0 - nd).clamp(min=0.0) / (sig_t ** 2)).mean(dim=0)
        null_masses.append(nm)
        if r_i < min(R, 4):
            null_dots_sample.append(nd)
    null_masses = torch.stack(null_masses, dim=0)  # (R, M_c)
    null_dots_cat = torch.cat(null_dots_sample, dim=0)  # (~4*N*S, M_c)

    # Empirical p-value & enrichment ratio
    n_ge = (null_masses >= real_mass[None, :]).sum(dim=0)
    p_emps = (1.0 + n_ge.float()) / float(1 + R)
    mean_null = null_masses.mean(dim=0).clamp(min=1e-8)
    enriches = real_mass / mean_null

    # Select statistically falsified modes sorted by enrichment (up to max_modes)
    valid = []
    for m_i in range(V_cand.shape[0]):
        pe = float(p_emps[m_i].item())
        en = float(enriches[m_i].item())
        if pe <= alpha and en >= min_enrich:
            tau_k = float(torch.quantile(null_dots_cat[:, m_i], null_thresh_q).item())
            tau_k = max(0.12, min(0.65, tau_k))
            valid.append(dict(
                vec=V_cand[m_i].cpu().numpy(),
                sigma=kept_sig[m_i],
                enrich=round(en, 3),
                p_emp=round(pe, 4),
                tau=round(tau_k, 4),
            ))
    valid.sort(key=lambda d: d["enrich"], reverse=True)
    valid = valid[:max_modes]

    # Safety fallback if strict threshold leaves < 3 modes (keep top-4 by enrichment with recorded p_emp)
    if len(valid) < 3:
        top_ord = torch.argsort(enriches, descending=True)[:min(4, V_cand.shape[0])]
        valid = []
        for m_i in top_ord.tolist():
            tau_k = float(torch.quantile(null_dots_cat[:, m_i], null_thresh_q).item())
            valid.append(dict(
                vec=V_cand[m_i].cpu().numpy(),
                sigma=kept_sig[m_i],
                enrich=round(float(enriches[m_i].item()), 3),
                p_emp=round(float(p_emps[m_i].item()), 4),
                tau=round(max(0.12, min(0.65, tau_k)), 4),
            ))

    V_out = torch.from_numpy(np.stack([m["vec"] for m in valid], axis=0)).to(dev).float()
    taus_out = torch.tensor([m["tau"] for m in valid], device=dev, dtype=torch.float32)

    return dict(
        modes=valid,
        V=V_out,
        taus=taus_out,
        ch_mu=ch_mu,
        ch_sd=ch_sd,
        proj=proj,
        n_modes=len(valid),
        in_ch=C,
        sub_dim=D,
    )


def apply_field_modes(F_in, level_dict, sharp=6.0):
    """Differentiable zero-NN mode activation map for ANY field F_in: (N, C, S).
    Returns A: (N, K, S) non-negative self-calibrated excess activations."""
    dev = F_in.device
    ch_mu = level_dict["ch_mu"].to(dev)
    ch_sd = level_dict["ch_sd"].to(dev)
    V = level_dict["V"].to(dev)          # (K, D)
    taus = level_dict["taus"].to(dev)    # (K,)
    proj = level_dict["proj"]

    Fs = (F_in - ch_mu) / ch_sd          # (N, C, S)
    if proj is not None:
        proj = proj.to(dev)
        # (N, S, C) @ (C, D) -> (N, S, D) -> (N, D, S)
        Fs = torch.matmul(Fs.transpose(1, 2), proj).transpose(1, 2)
    Fn = F.normalize(Fs, dim=1)          # (N, D, S)
    dots = torch.einsum("nds,kd->nks", Fn, V)  # (N, K, S)
    act = F.softplus(sharp * (dots - taus[None, :, None])) / sharp
    return act


# ==============================================================================
# 2. EXACT SO(2)-EQUIVARIANT 2D CONSTELLATION LIFTING (ZERO LEARNED WEIGHTS!)
# ==============================================================================
class SO2RingLifter2D(nn.Module):
    """Lifts a 2D mode activation map M: (N, K, H, W) -> coarsened (N, 6*K, H//2, W//2)
    using strictly circularly-symmetric angular-harmonic rings (m=0, m=1 dipole, m=2 quadrupole,
    outer r=2 ring, and cross-mode relative dipole alignment).
    100% MATHEMATICALLY SO(2) ROTATION-EQUIVARIANT (exact for 90-deg rotations) & ZERO LEARNED WEIGHTS!"""
    def __init__(self, device="cuda"):
        super().__init__()
        dev = torch.device(device)
        # Build exact 3x3 circular ring harmonics (8 perimeter points at angles q*pi/4)
        k_r0 = torch.zeros(3, 3, dtype=torch.float32)
        k_c1 = torch.zeros(3, 3, dtype=torch.float32)
        k_s1 = torch.zeros(3, 3, dtype=torch.float32)
        k_c2 = torch.zeros(3, 3, dtype=torch.float32)
        k_s2 = torch.zeros(3, 3, dtype=torch.float32)
        ring_coords = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
        for dy, dx in ring_coords:
            th = math.atan2(float(dy), float(dx))
            k_r0[dy + 1, dx + 1] = 1.0 / 8.0
            k_c1[dy + 1, dx + 1] = math.cos(th) / 4.0
            k_s1[dy + 1, dx + 1] = math.sin(th) / 4.0
            k_c2[dy + 1, dx + 1] = math.cos(2.0 * th) / 4.0
            k_s2[dy + 1, dx + 1] = math.sin(2.0 * th) / 4.0

        # Build exact 5x5 outer ring (r ~ 2, isotropic m=0)
        k_outer = torch.zeros(5, 5, dtype=torch.float32)
        cnt = 0
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                r2 = dy * dy + dx * dx
                if 3 <= r2 <= 5:
                    k_outer[dy + 2, dx + 2] = 1.0
                    cnt += 1
        k_outer = k_outer / float(cnt)

        # Stack 3x3 kernels: (5, 1, 3, 3)
        self.register_buffer("k3", torch.stack([k_r0, k_c1, k_s1, k_c2, k_s2], dim=0)[:, None, :, :].to(dev))
        self.register_buffer("k5", k_outer[None, None, :, :].to(dev))

    def forward(self, M_nkhw, stride=2, shuffle_after_pool_rng=None):
        """M_nkhw: (N, K, H, W) -> lifted (N, 6*K, H//stride, W//stride).
        If `shuffle_after_pool_rng` is given, permutes spatial super-tiles AFTER stride pooling
        so real and null have 100% IDENTICAL local smoothness & marginal distributions, isolating
        pure multi-part spatial constellation geometry!"""
        N, K, H, W = M_nkhw.shape
        if stride > 1:
            center = F.avg_pool2d(M_nkhw, kernel_size=stride, stride=stride)  # (N, K, h, w)
        else:
            center = M_nkhw
        if shuffle_after_pool_rng is not None:
            center = permute_spatial_null(center, shuffle_after_pool_rng)

        X = center
        X_flat = X.reshape(N * K, 1, X.shape[2], X.shape[3])
        h3 = F.conv2d(F.pad(X_flat, (1, 1, 1, 1), mode="reflect"), self.k3)  # (N*K, 5, h, w)
        h3 = h3.view(N, K, 5, X.shape[2], X.shape[3])

        R0 = h3[:, :, 0]  # (N, K, h, w) isotropic ring mean
        c1, s1 = h3[:, :, 1], h3[:, :, 2]
        c2, s2 = h3[:, :, 3], h3[:, :, 4]
        R1 = torch.sqrt(c1 * c1 + s1 * s1 + 1e-6)  # exact SO(2) invariant dipole magnitude!
        R2 = torch.sqrt(c2 * c2 + s2 * s2 + 1e-6)  # exact SO(2) invariant quadrupole magnitude!

        # Relative dipole phase alignment against total local structural dipole (100% SO(2) invariant!)
        tot_c1 = c1.sum(dim=1, keepdim=True)
        tot_s1 = s1.sum(dim=1, keepdim=True)
        tot_mag = torch.sqrt(tot_c1 * tot_c1 + tot_s1 * tot_s1 + 1e-4)
        rel_dip = (c1 * tot_c1 + s1 * tot_s1) / tot_mag  # (N, K, h, w)

        # Outer ring r=2 isotropic context
        R_out = F.conv2d(F.pad(X_flat, (2, 2, 2, 2), mode="reflect"), self.k5).view(N, K, X.shape[2], X.shape[3])

        return torch.cat([center, R0, R1, R2, rel_dip, R_out], dim=1)  # (N, 6*K, h, w)


# ==============================================================================
# 3. EXACT TRANSLATION-EQUIVARIANT 1D CONSTELLATION LIFTING (FOR 1D SIGNALS!)
# ==============================================================================
def lift_1d_constellations(M_nkt, stride=2, shuffle_after_pool_rng=None):
    """Lifts a 1D mode activation sequence M: (N, K, T) -> (N, 5*K, T//stride) capturing:
    center, left-right surround sum (r=1), directed order dipole (M[t+1] - M[t-1]),
    wider context (r=2), and local center-surround co-occurrence! Zero learned weights."""
    X = F.avg_pool1d(M_nkt, kernel_size=stride, stride=stride) if stride > 1 else M_nkt
    if shuffle_after_pool_rng is not None:
        X = permute_spatial_null(X, shuffle_after_pool_rng)
    Xp1 = F.pad(X, (1, 1), mode="reflect")
    left1 = Xp1[:, :, :-2]
    right1 = Xp1[:, :, 2:]
    sur1 = 0.5 * (left1 + right1)
    dip1 = right1 - left1  # Directed order: A before B vs B before A!

    Xp2 = F.pad(X, (2, 2), mode="reflect")
    sur2 = 0.5 * (Xp2[:, :, :-4] + Xp2[:, :, 4:])
    # Cross-channel co-occurrence summary: X * total_surround_activity
    cooc = X * sur1.mean(dim=1, keepdim=True)
    return torch.cat([X, sur1, dip1, sur2, cooc], dim=1)


def permute_spatial_null(M_tensor, rng):
    """Exact Level-(l+1) Structural Null N_{l+1}: independently permutes spatial/sequence sites
    per sample, preserving 100% of marginal mode activations while destroying all constellation geometry."""
    if M_tensor.ndim == 4:
        N, K, H, W = M_tensor.shape
        S = H * W
        flat = M_tensor.reshape(N, K, S)
        out = torch.empty_like(flat)
        for i in range(N):
            perm = torch.from_numpy(rng.permutation(S)).to(M_tensor.device)
            out[i] = flat[i, :, perm]
        return out.reshape(N, K, H, W)
    else:
        N, K, T = M_tensor.shape
        out = torch.empty_like(M_tensor)
        for i in range(N):
            perm = torch.from_numpy(rng.permutation(T)).to(M_tensor.device)
            out[i] = M_tensor[i, :, perm]
        return out


# ==============================================================================
# 4. DIFFERENTIABLE ZERO-NN 2D SCATTERING ENCODER (GRAYSCALE OR RGB OPPONENT)
# ==============================================================================
class DifferentiableV1Scattering(nn.Module):
    """Exact zero-NN 2nd-order Rotation-Invariant Morlet Wavelet Scattering (V1) PLUS exact
    SO(2)-invariant Gauge-Covariant Curvature (radial-vs-tangential winding Re/Mag of
    sum_q z_ori(u + r e^{i phi_q}) e^{-2i phi_q} at J=3 scales -> distinguishes concentric round
    eyes/faces from radial whiskers/pointed ear apices with ZERO learned weights!).
    Supports grayscale (28 + 6 = 34 ch) and RGB opponent-color (34 + 10 = 44 ch)."""
    def __init__(self, H=128, W=128, J=3, L=6, rgb=False, device="cuda"):
        super().__init__()
        self.H, self.W, self.J, self.L, self.rgb = H, W, J, L, rgb
        self.mws = RotationInvariantMWS2D(H=H, W=W, J=J, L=L, device=device)
        # Differentiable Gaussian blur kernel for soft local normalization
        sig = 10.0 if H >= 128 else 6.0
        ks = int(2 * round(2.5 * sig) + 1)
        ax = torch.arange(ks, dtype=torch.float32, device=device) - ks // 2
        g1 = torch.exp(-0.5 * (ax / sig) ** 2)
        g2 = torch.outer(g1, g1)
        g2 = g2 / g2.sum()
        self.register_buffer("g_blur", g2[None, None, :, :])
        self.pad = ks // 2

        # Exact 2*theta orientation phasors + 3x3 ring e^{-2i phi} kernels for gauge-invariant curvature!
        thetas = torch.tensor([l * (math.pi / L) for l in range(L)], dtype=torch.float32, device=device)
        self.register_buffer("c2_th", torch.cos(2.0 * thetas)[None, :, None, None])
        self.register_buffer("s2_th", torch.sin(2.0 * thetas)[None, :, None, None])
        kc2 = torch.zeros(3, 3, dtype=torch.float32, device=device)
        ks2 = torch.zeros(3, 3, dtype=torch.float32, device=device)
        for dy, dx in [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]:
            phi = math.atan2(float(dy), float(dx))
            kc2[dy + 1, dx + 1] = math.cos(2.0 * phi) / 4.0
            ks2[dy + 1, dx + 1] = math.sin(2.0 * phi) / 4.0
        self.register_buffer("ring_c2", kc2[None, None, :, :])
        self.register_buffer("ring_s2", ks2[None, None, :, :])

    def _soft_norm_diff(self, x_b1hw):
        mu = F.conv2d(F.pad(x_b1hw, (self.pad,) * 4, mode="reflect"), self.g_blur)
        diff = x_b1hw - mu
        var = F.conv2d(F.pad(diff * diff, (self.pad,) * 4, mode="reflect"), self.g_blur)
        return diff / torch.sqrt(var + 0.04 ** 2)

    def _ri_mws_diff(self, x_b1hw):
        """Differentiable forward of RotationInvariantMWS2D (no @torch.no_grad!)."""
        J, L = self.J, self.L
        stride = 2 ** J
        Fx = torch.fft.fft2(x_b1hw)
        S0 = torch.fft.ifft2(Fx * self.mws.phi_hat).real[:, :, ::stride, ::stride]
        U1_list, S1_inv_list, curv_list = [], [], []
        for j in range(J):
            c_u1 = torch.fft.ifft2(Fx * self.mws.psi_hat[j][None, :, :, :])
            U1_j = torch.sqrt(c_u1.real ** 2 + c_u1.imag ** 2 + 1e-8)
            U1_list.append(U1_j)
            S1_j = torch.fft.ifft2(torch.fft.fft2(U1_j) * self.mws.phi_hat).real[:, :, ::stride, ::stride]
            ang_f = torch.abs(torch.fft.rfft(S1_j, dim=1)) / float(L)
            S1_inv_list.append(ang_f[:, :3, :, :])
            # Exact SO(2)-invariant Gauge-Covariant Radial-vs-Tangential Curvature!
            # z_ori = zr + i*zi transforms as e^{i 2 alpha}; ring kernel e^{-i 2 phi} cancels phase identically!
            zr = (S1_j * self.c2_th).mean(dim=1, keepdim=True)
            zi = (S1_j * self.s2_th).mean(dim=1, keepdim=True)
            zr_p = F.pad(zr, (1, 1, 1, 1), mode="reflect")
            zi_p = F.pad(zi, (1, 1, 1, 1), mode="reflect")
            # Re[(zr + i*zi) * (cos2phi - i*sin2phi)] = zr*cos2phi + zi*sin2phi
            w_re = F.conv2d(zr_p, self.ring_c2) + F.conv2d(zi_p, self.ring_s2)
            # Im[(zr + i*zi) * (cos2phi - i*sin2phi)] = zi*cos2phi - zr*sin2phi
            w_im = F.conv2d(zi_p, self.ring_c2) - F.conv2d(zr_p, self.ring_s2)
            w_mag = torch.sqrt(w_re * w_re + w_im * w_im + 1e-6)
            curv_list.append(torch.cat([w_re, w_mag], dim=1))
        S2_inv_list = []
        for j1 in range(J):
            FU1 = torch.fft.fft2(U1_list[j1])
            for j2 in range(j1 + 1, J):
                rel_maps = []
                for d_th in range(L):
                    idx2 = [(l1 + d_th) % L for l1 in range(L)]
                    c_u2 = torch.fft.ifft2(FU1 * self.mws.psi_hat[j2][idx2][None, :, :, :])
                    U2 = torch.sqrt(c_u2.real ** 2 + c_u2.imag ** 2 + 1e-8)
                    S2 = torch.fft.ifft2(torch.fft.fft2(U2) * self.mws.phi_hat).real[:, :, ::stride, ::stride]
                    rel_maps.append(S2.mean(dim=1, keepdim=True))
                S2_inv_list.append(torch.cat(rel_maps, dim=1))
        return torch.cat([S0] + S1_inv_list + curv_list + S2_inv_list, dim=1)  # (B, 34, h, w)

    def _chroma_s01_diff(self, c_b1hw):
        """Compact 5-ch SO(2)-invariant chromatic scattering (S0 + S1 isotropic/anisotropy for j=0,1)."""
        stride = 2 ** self.J
        Fx = torch.fft.fft2(c_b1hw)
        S0 = torch.fft.ifft2(Fx * self.mws.phi_hat).real[:, :, ::stride, ::stride]
        feats = [S0]
        for j in (0, 1):
            c_u1 = torch.fft.ifft2(Fx * self.mws.psi_hat[j][None, :, :, :])
            U1_j = torch.sqrt(c_u1.real ** 2 + c_u1.imag ** 2 + 1e-8)
            S1_j = torch.fft.ifft2(torch.fft.fft2(U1_j) * self.mws.phi_hat).real[:, :, ::stride, ::stride]
            ang_f = torch.abs(torch.fft.rfft(S1_j, dim=1)) / float(self.L)
            feats.append(ang_f[:, :2, :, :])  # m=0, m=1
        return torch.cat(feats, dim=1)  # (B, 5, h, w)

    def forward(self, x_bchw):
        if not self.rgb:
            y = x_bchw if x_bchw.shape[1] == 1 else (0.299 * x_bchw[:, 0:1] + 0.587 * x_bchw[:, 1:2] + 0.114 * x_bchw[:, 2:3])
            return self._ri_mws_diff(self._soft_norm_diff(y))  # (B, 28, h, w)
        R, G, B = x_bchw[:, 0:1], x_bchw[:, 1:2], x_bchw[:, 2:3]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        RG = (R - G) * 0.7071
        BY = (B - 0.5 * (R + G)) * 0.8165
        f_y = self._ri_mws_diff(self._soft_norm_diff(Y))      # (B, 28, h, w)
        f_rg = self._chroma_s01_diff(RG)                      # (B, 5, h, w)
        f_by = self._chroma_s01_diff(BY)                      # (B, 5, h, w)
        return torch.cat([f_y, f_rg, f_by], dim=1)            # (B, 38, h, w)


# ==============================================================================
# 5. FULL 3-LEVEL RECURSIVE CONTINUOUS AUTOSEED HIERARCHY (V1->V2->V4->IT + FG_MASK)
# ==============================================================================
class RecursiveAutoseed2D(nn.Module):
    """Full 3-level Recursive Multi-Level Continuous Autoseed (V1 -> V2 -> V4 -> IT) with
    zero-box Null-Falsified Foreground Masking (`FG_MASK`) and Competitive LogSumExp Readout!
    100% unsupervised feature discovery (ZERO class labels, ZERO bounding boxes, ZERO NN weights),
    exact SO(2) rotation invariance at every level, and fully differentiable end-to-end."""
    def __init__(self, H=128, W=128, J=3, L=6, rgb=False, device="cuda"):
        super().__init__()
        self.H, self.W, self.J, self.L, self.rgb = H, W, J, L, rgb
        self.device = torch.device(device)
        self.v1 = DifferentiableV1Scattering(H=H, W=W, J=J, L=L, rgb=rgb, device=device)
        self.lifter = SO2RingLifter2D(device=device)
        self.levels = {}  # "v2", "v4", "it"

        # 3x3 Gaussian smoothing kernel for coherent figure-ground FG_MASK
        k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=self.device) / 16.0
        self.register_buffer("fg_smooth", k[None, None, :, :])

    def _to_tensor(self, imgs):
        arr = np.stack(imgs)
        if self.rgb:
            if arr.ndim == 4 and arr.shape[-1] == 3:
                arr = np.transpose(arr, (0, 3, 1, 2))
            return torch.from_numpy(arr).float()
        else:
            if arr.ndim == 3:
                arr = arr[:, None, :, :]
            return torch.from_numpy(arr).float()

    @torch.no_grad()
    def _encode_v1_batched(self, imgs, bs=48):
        X = self._to_tensor(imgs)
        outs = []
        for i in range(0, X.shape[0], bs):
            outs.append(self.v1(X[i:i + bs].to(self.device)))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def fit_unsupervised(
        self,
        unlabelled_imgs,
        n_null_v2=15,
        n_null_v4=19,
        n_null_it=19,
        max_modes_v2=16,
        max_modes_v4=16,
        max_modes_it=12,
        seed=42,
    ):
        """Strictly UNSUPERVISED recursive discovery across V2 -> V4 -> IT on unlabelled images!
        Uses exact level-matched structural nulls:
          N_1 = 2D FFT phase-scrambled images (same power spectrum, zero phase structure)
          N_2 = spatially tile-shuffled V2 maps (same marginal V2 parts, zero V4 geometry)
          N_3 = spatially tile-shuffled V4 maps (same marginal V4 constellations, zero IT layout)"""
        rng = np.random.default_rng(seed)
        N = len(unlabelled_imgs)

        # ---- LEVEL 1: V1 -> V2 (Local Primitives vs Phase-Scrambled Null N_1) ----
        F1_real = self._encode_v1_batched(unlabelled_imgs)  # (N, C1, h1, w1)
        _, C1, h1, w1 = F1_real.shape
        F1_nulls = []
        for _ in range(n_null_v2):
            if self.rgb:
                # Phase-scramble each RGB channel with shared random phases to preserve cross-channel spectrum!
                scr = []
                for im in unlabelled_imgs:
                    ph = rng.uniform(0, 2 * np.pi, size=im.shape[:2])
                    ph_sym = np.fft.fft2(np.fft.ifft2(np.exp(1j * ph)).real)
                    unit = ph_sym / (np.abs(ph_sym) + 1e-8)
                    chs = [np.clip(np.fft.ifft2(np.abs(np.fft.fft2(im[:, :, c])) * unit).real, 0.0, 1.0) for c in range(3)]
                    scr.append(np.stack(chs, axis=-1).astype(np.float32))
            else:
                scr = [phase_scramble_image(im, rng) for im in unlabelled_imgs]
            F1_nulls.append(self._encode_v1_batched(scr).reshape(N, C1, h1 * w1))

        self.levels["v2"] = discover_field_shoulder_modes(
            F1_real.reshape(N, C1, h1 * w1),
            F1_nulls,
            pca_dim=0,
            max_modes=max_modes_v2,
            alpha=0.07,
            min_enrich=1.15,
            null_thresh_q=0.70,
            device=self.device,
            seed=seed,
        )
        M_v2 = apply_field_modes(F1_real.reshape(N, C1, h1 * w1), self.levels["v2"]).reshape(N, -1, h1, w1)

        # ---- LEVEL 2: V2 -> V4 (Mid-Level Constellations vs Tile-Shuffled V2 Null N_2) ----
        stride_v4 = 2 if h1 >= 12 else 1  # 16->8 for 128px, 8->8 for 64px!
        F2_real = self.lifter(M_v2, stride=stride_v4)  # (N, 6*K2, h2, w2)
        _, C2, h2, w2 = F2_real.shape
        self.stride_v4 = stride_v4

        F2_nulls = []
        for _ in range(n_null_v4):
            F2_nulls.append(self.lifter(M_v2, stride=stride_v4, shuffle_after_pool_rng=rng).reshape(N, C2, h2 * w2))

        self.levels["v4"] = discover_field_shoulder_modes(
            F2_real.reshape(N, C2, h2 * w2),
            F2_nulls,
            pca_dim=32,
            max_modes=max_modes_v4,
            alpha=0.06,
            min_enrich=1.12,
            null_thresh_q=0.72,
            device=self.device,
            seed=seed + 100,
        )
        M_v4 = apply_field_modes(F2_real.reshape(N, C2, h2 * w2), self.levels["v4"]).reshape(N, -1, h2, w2)

        # ---- LEVEL 3: V4 -> IT (Object Super-Constellations vs Tile-Shuffled V4 Null N_3) ----
        stride_it = 2 if h2 >= 6 else 1  # 8->4!
        self.stride_it = stride_it
        F3_real = self.lifter(M_v4, stride=stride_it)  # (N, 6*K4, h3, w3)
        _, C3, h3, w3 = F3_real.shape

        F3_nulls = []
        for _ in range(n_null_it):
            F3_nulls.append(self.lifter(M_v4, stride=stride_it, shuffle_after_pool_rng=rng).reshape(N, C3, h3 * w3))

        self.levels["it"] = discover_field_shoulder_modes(
            F3_real.reshape(N, C3, h3 * w3),
            F3_nulls,
            pca_dim=28,
            max_modes=max_modes_it,
            alpha=0.06,
            min_enrich=1.08,
            null_thresh_q=0.72,
            device=self.device,
            seed=seed + 200,
        )
        return self.summary_stats()

    def summary_stats(self):
        out = {}
        tot_unsup = 0
        for name in ("v2", "v4", "it"):
            lv = self.levels[name]
            en = [m["enrich"] for m in lv["modes"]]
            # Honest unsupervised parameter count: modes + standardization + optional PCA basis
            p_u = lv["n_modes"] * lv["sub_dim"] + 2 * lv["in_ch"] + (lv["in_ch"] * lv["sub_dim"] if lv["proj"] is not None else 0)
            tot_unsup += p_u
            out[name] = dict(
                n_modes=lv["n_modes"],
                in_ch=lv["in_ch"],
                sub_dim=lv["sub_dim"],
                mean_enrich=round(float(np.mean(en)), 3),
                max_enrich=round(float(np.max(en)), 3),
                unsup_params=int(p_u),
            )
        out["total_unsup_params"] = int(tot_unsup)
        return out

    def forward_maps(self, x_bchw, fg_tau=2.2, masked_lse=False, topdown_v2=None, topdown_v4=None, td_strength=0.0):
        """Differentiable forward pass producing:
          - F_v1, M_v2, M_v4, M_it spatial activation maps
          - W_fg_v4 (N, 1, h2, w2) and W_fg_v2 (N, 1, h1, w1): Null-falsified zero-box FG_MASK!
          - feat_vec: Low-bandwidth FG_MASK-gated + Competitive LSE_beta multi-level readout vector!
        When `masked_lse=True`, computes LogSumExp strictly under the FG_MASK measure
        LSE_FG(M, W) = (1/beta) * log(sum_u W(u) * exp(beta * M(u))) so outer clutter cannot
        hijack spatial max! When `topdown_v2/v4` are provided (from training-set |w_m| importance),
        applies biological IT->V4 top-down biased competition with ZERO extra parameters."""
        F1 = self.v1(x_bchw)
        N, C1, h1, w1 = F1.shape
        M_v2 = apply_field_modes(F1.reshape(N, C1, h1 * w1), self.levels["v2"]).reshape(N, -1, h1, w1)

        F2 = self.lifter(M_v2, stride=self.stride_v4)
        _, C2, h2, w2 = F2.shape
        M_v4 = apply_field_modes(F2.reshape(N, C2, h2 * w2), self.levels["v4"]).reshape(N, -1, h2, w2)

        F3 = self.lifter(M_v4, stride=self.stride_it)
        _, C3, h3, w3 = F3.shape
        M_it = apply_field_modes(F3.reshape(N, C3, h3 * w3), self.levels["it"]).reshape(N, -1, h3, w3)

        # ---- NULL-FALSIFIED FOREGROUND MASK (FG_MASK, ZERO BOUNDING BOXES!) ----
        E_v4 = torch.logsumexp(4.0 * M_v4, dim=1, keepdim=True) / 4.0  # (N, 1, h2, w2)
        E_it_up = F.interpolate(
            torch.logsumexp(4.0 * M_it, dim=1, keepdim=True) / 4.0,
            size=(h2, w2),
            mode="bilinear",
            align_corners=False,
        )
        E_v4_z = (E_v4 - E_v4.mean(dim=(2, 3), keepdim=True)) / (E_v4.std(dim=(2, 3), keepdim=True) + 1e-4)
        E_it_z = (E_it_up - E_it_up.mean(dim=(2, 3), keepdim=True)) / (E_it_up.std(dim=(2, 3), keepdim=True) + 1e-4)
        S_raw = 0.55 * E_v4_z + 0.45 * E_it_z

        # Optional Top-Down IT -> V4 Biased Competition (Desimone & Duncan 1995):
        # Amplifies patches carrying task-discriminative V2/V4 constellation evidence (zero extra params, SO(2)-equivariant!)
        if td_strength > 0.0 and (topdown_v2 is not None or topdown_v4 is not None):
            S_td = torch.zeros_like(S_raw)
            if topdown_v4 is not None:
                wv4 = topdown_v4.to(x_bchw.device)[None, :, None, None]
                ev4_td = (M_v4 * wv4).sum(dim=1, keepdim=True)
                ev4_td = (ev4_td - ev4_td.mean(dim=(2, 3), keepdim=True)) / (ev4_td.std(dim=(2, 3), keepdim=True) + 1e-4)
                S_td = S_td + 0.60 * ev4_td
            if topdown_v2 is not None:
                wv2 = topdown_v2.to(x_bchw.device)[None, :, None, None]
                ev2_td = (M_v2 * wv2).sum(dim=1, keepdim=True)
                if ev2_td.shape[2:] != (h2, w2):
                    ev2_td = F.avg_pool2d(ev2_td, kernel_size=self.stride_v4, stride=self.stride_v4)
                ev2_td = (ev2_td - ev2_td.mean(dim=(2, 3), keepdim=True)) / (ev2_td.std(dim=(2, 3), keepdim=True) + 1e-4)
                S_td = S_td + 0.40 * ev2_td
            S_raw = S_raw + td_strength * S_td

        S_fg = F.conv2d(F.pad(S_raw, (1, 1, 1, 1), mode="reflect"), self.fg_smooth)

        W_fg_v4 = torch.softmax(fg_tau * S_fg.reshape(N, 1, h2 * w2), dim=-1).reshape(N, 1, h2, w2)
        W_fg_v2 = F.interpolate(W_fg_v4, size=(h1, w1), mode="bilinear", align_corners=False)
        W_fg_v2 = W_fg_v2 / (W_fg_v2.sum(dim=(2, 3), keepdim=True) + 1e-8)
        W_fg_it = F.avg_pool2d(W_fg_v4, kernel_size=self.stride_it, stride=self.stride_it) if self.stride_it > 1 else W_fg_v4
        W_fg_it = W_fg_it / (W_fg_it.sum(dim=(2, 3), keepdim=True) + 1e-8)

        # ---- FG_MASK-GATED + (MASKED) COMPETITIVE LOGSUMEXP READOUT ----
        def pool_fg_and_lse(M, W, beta=6.0):
            fg_mean = (M * W).sum(dim=(2, 3))  # (N, K)
            flat = M.reshape(N, M.shape[1], -1)
            if masked_lse:
                log_w = torch.log(W.reshape(N, 1, -1).clamp(min=1e-7))
                lse = torch.logsumexp(beta * flat + log_w, dim=-1) / beta
            else:
                lse = (torch.logsumexp(beta * flat, dim=-1) - math.log(flat.shape[-1])) / beta
            return torch.cat([fg_mean, lse], dim=1)

        f_v1_mu = (F1 * W_fg_v2).sum(dim=(2, 3))
        f_v1_sd = torch.sqrt(((F1 - f_v1_mu[:, :, None, None]) ** 2 * W_fg_v2).sum(dim=(2, 3)) + 1e-6)
        f1_flat = F1.reshape(N, F1.shape[1], -1)
        if masked_lse:
            log_w2 = torch.log(W_fg_v2.reshape(N, 1, -1).clamp(min=1e-7))
            f_v1_lse = torch.logsumexp(4.0 * f1_flat + log_w2, dim=-1) / 4.0
        else:
            f_v1_lse = (torch.logsumexp(4.0 * f1_flat, dim=-1) - math.log(f1_flat.shape[-1])) / 4.0
        f_v1_fg = torch.cat([f_v1_mu, f_v1_sd, f_v1_lse], dim=1)
        f_v2 = pool_fg_and_lse(M_v2, W_fg_v2, beta=6.0)
        f_v4 = pool_fg_and_lse(M_v4, W_fg_v4, beta=5.0)
        f_it = pool_fg_and_lse(M_it, W_fg_it, beta=4.0)

        feat_full = torch.cat([f_v1_fg, f_v2, f_v4, f_it], dim=1)
        feat_nofg = torch.cat([
            F1.mean(dim=(2, 3)), F1.std(dim=(2, 3)), F1.amax(dim=(2, 3)),
            M_v2.mean(dim=(2, 3)), M_v2.amax(dim=(2, 3)),
            M_v4.mean(dim=(2, 3)), M_v4.amax(dim=(2, 3)),
            M_it.mean(dim=(2, 3)), M_it.amax(dim=(2, 3)),
        ], dim=1)

        return dict(
            M_v2=M_v2, M_v4=M_v4, M_it=M_it,
            W_fg_v4=W_fg_v4, W_fg_v2=W_fg_v2,
            feat_full=feat_full,
            feat_nofg=feat_nofg,
        )

    @torch.no_grad()
    def extract_features(self, imgs, bs=48, fg_tau=2.2, masked_lse=False, topdown_v2=None, topdown_v4=None, td_strength=0.0):
        X = self._to_tensor(imgs)
        fulls, nofgs, masks = [], [], []
        for i in range(0, X.shape[0], bs):
            out = self.forward_maps(
                X[i:i + bs].to(self.device),
                fg_tau=fg_tau,
                masked_lse=masked_lse,
                topdown_v2=topdown_v2,
                topdown_v4=topdown_v4,
                td_strength=td_strength,
            )
            fulls.append(out["feat_full"].cpu().numpy())
            nofgs.append(out["feat_nofg"].cpu().numpy())
            masks.append(out["W_fg_v4"][:, 0].cpu().numpy())
        return np.vstack(fulls), np.vstack(nofgs), np.concatenate(masks, axis=0)


# ==============================================================================
# 6. 1D CONTINUOUS RECURSIVE AUTOSEED (EXACT SAME ENGINE ON 1D CLUTTERED STREAMS!)
# ==============================================================================
class RecursiveAutoseed1D(nn.Module):
    """Exact same universal Recursive Autoseed operator applied to 1D continuous signals
    (continuous generalization of Taipale & Ukkonen's 1D DNA AutoSeed!):
      - V1: Exact 1D multi-scale complex Morlet wavelet filterbank (zero NN!)
      - L1: Continuous Smooth Autoseed vs. 1D FFT phase-scrambled null N_1
      - L2: Directed 1D constellation lifting vs. position-shuffled L1 null N_2
      - FG_MASK_1D: Null-falsified motif localization mask in 80% cluttered streams!"""
    def __init__(self, T=256, J=4, device="cuda"):
        super().__init__()
        self.T, self.J = T, J
        self.device = torch.device(device)
        freqs = torch.fft.fftfreq(T, d=1.0) * (2.0 * math.pi)
        sig_phi = 0.75 * (2.0 ** (J - 2))
        phi_hat = torch.exp(-0.5 * (sig_phi ** 2) * (freqs ** 2)).to(torch.float32)
        psis = []
        xi0 = 3.0 * math.pi / 4.0
        for j in range(J):
            sc = 2.0 ** j
            sig_j = 0.9 * sc
            xi_j = xi0 / sc
            g_s = torch.exp(-0.5 * (sig_j ** 2) * ((freqs - xi_j) ** 2))
            g_0 = torch.exp(-0.5 * (sig_j ** 2) * (freqs ** 2))
            psi = (g_s - (g_s[0] / (g_0[0] + 1e-8)) * g_0).to(torch.float32)
            psi = psi / (torch.sqrt((psi * psi).mean()) + 1e-6)
            psis.append(psi)
        self.register_buffer("phi_hat", phi_hat[None, None, :].to(self.device))
        self.register_buffer("psi_hat", torch.stack(psis, dim=0).to(self.device))  # (J, T)
        self.levels = {}

    def encode_v1(self, x_bt):
        """x_bt: (N, T) -> (N, 1 + J + J*(J-1)//2, T//4) 1D 2nd-order wavelet scattering!"""
        stride = 4
        x = x_bt[:, None, :]
        Fx = torch.fft.fft(x, dim=-1)
        S0 = torch.fft.ifft(Fx * self.phi_hat, dim=-1).real[:, :, ::stride]
        U1s, S1s = [], []
        for j in range(self.J):
            u1 = torch.abs(torch.fft.ifft(Fx * self.psi_hat[j][None, None, :], dim=-1))
            U1s.append(u1)
            s1 = torch.fft.ifft(torch.fft.fft(u1, dim=-1) * self.phi_hat, dim=-1).real[:, :, ::stride]
            S1s.append(s1)
        S2s = []
        for j1 in range(self.J):
            fu1 = torch.fft.fft(U1s[j1], dim=-1)
            for j2 in range(j1 + 1, self.J):
                u2 = torch.abs(torch.fft.ifft(fu1 * self.psi_hat[j2][None, None, :], dim=-1))
                s2 = torch.fft.ifft(torch.fft.fft(u2, dim=-1) * self.phi_hat, dim=-1).real[:, :, ::stride]
                S2s.append(s2)
        return torch.cat([S0] + S1s + S2s, dim=1)  # (N, 11, T//4)

    @torch.no_grad()
    def fit_unsupervised(self, X_signals_np, n_null=19, seed=42):
        rng = np.random.default_rng(seed)
        X = torch.from_numpy(X_signals_np).float().to(self.device)
        N = X.shape[0]
        F1 = self.encode_v1(X)  # (N, 11, 64)

        # Level 1 Null: 1D FFT phase-scrambled signals
        F1_nulls = []
        for _ in range(n_null):
            Fx = np.fft.rfft(X_signals_np, axis=-1)
            ph = rng.uniform(0, 2 * np.pi, size=Fx.shape)
            ph[:, 0] = 0.0
            if X_signals_np.shape[-1] % 2 == 0:
                ph[:, -1] = 0.0
            X_scr = np.fft.irfft(np.abs(Fx) * np.exp(1j * ph), n=X_signals_np.shape[-1], axis=-1).astype(np.float32)
            F1_nulls.append(self.encode_v1(torch.from_numpy(X_scr).to(self.device)))

        self.levels["l1"] = discover_field_shoulder_modes(
            F1, F1_nulls, pca_dim=0, max_modes=10, alpha=0.06, min_enrich=1.15, device=self.device, seed=seed
        )
        M1 = apply_field_modes(F1, self.levels["l1"])  # (N, K1, 64)

        # Level 2: Directed 1D Constellation Lifting vs. exact pooled-position-shuffled L1 null!
        F2 = lift_1d_constellations(M1, stride=2)  # (N, 5*K1, 32)
        F2_nulls = [lift_1d_constellations(M1, stride=2, shuffle_after_pool_rng=rng) for _ in range(n_null)]
        self.levels["l2"] = discover_field_shoulder_modes(
            F2, F2_nulls, pca_dim=24, max_modes=12, alpha=0.06, min_enrich=1.12, device=self.device, seed=seed + 100
        )
        return dict(l1_modes=self.levels["l1"]["n_modes"], l2_modes=self.levels["l2"]["n_modes"])

    @torch.no_grad()
    def extract_features(self, X_signals_np):
        X = torch.from_numpy(X_signals_np).float().to(self.device)
        F1 = self.encode_v1(X)
        M1 = apply_field_modes(F1, self.levels["l1"])
        F2 = lift_1d_constellations(M1, stride=2)
        M2 = apply_field_modes(F2, self.levels["l2"])  # (N, K2, 32)

        # 1D Null-falsified FG_MASK from L2 constellation excess!
        E2 = torch.logsumexp(4.0 * M2, dim=1, keepdim=True) / 4.0
        E2_z = (E2 - E2.mean(dim=-1, keepdim=True)) / (E2.std(dim=-1, keepdim=True) + 1e-4)
        W_fg = torch.softmax(2.5 * E2_z, dim=-1)  # (N, 1, 32)

        # Flat L1 baseline (mean + max) vs Recursive L1+L2+FG_MASK (FG-mean + LSE)
        f_flat_l1 = torch.cat([M1.mean(dim=-1), M1.amax(dim=-1)], dim=1).cpu().numpy()
        l2_fg = (M2 * W_fg).sum(dim=-1)
        l2_lse = (torch.logsumexp(6.0 * M2, dim=-1) - math.log(M2.shape[-1])) / 6.0
        f_rec = torch.cat([M1.mean(dim=-1), l2_fg, l2_lse], dim=1).cpu().numpy()
        return f_flat_l1, f_rec, W_fg[:, 0].cpu().numpy()


# ==============================================================================
# 7. MODALITY 3 — ARBITRARY CONTINUOUS-ATTRIBUTED GRAPHS & MANIFOLDS
#    (CONNECTOMES, CPU NETLISTS, GRNs, SPATIAL TRANSCRIPTOMICS, MOLECULES!)
# ==============================================================================
def lift_graph_diffusion_constellations(M_nkv, A_norm_nvv):
    """Exact permutation-equivariant multi-hop graph/manifold constellation lifting (ZERO NN weights!):
      Given node activation field M: (N, K, V) and row-normalized adjacency A: (N, V, V),
      returns (N, 5*K, V):
        1) center M
        2) 1-hop neighborhood mean: A M
        3) 1-hop Laplacian contrast / dipole: |M - A M|
        4) 1-hop neighborhood dispersion (quadrupole analog): sqrt(max(0, A(M^2) - (A M)^2))
        5) 2-hop outer surround: A (A M)
    Exact graph/manifold generalization of SO2RingLifter2D!"""
    # (N, V, V) @ (N, V, K) -> (N, V, K) -> transpose -> (N, K, V)
    Mt = M_nkv.transpose(1, 2)
    h1 = torch.bmm(A_norm_nvv, Mt)
    h2 = torch.bmm(A_norm_nvv, h1)
    h1_sq = torch.bmm(A_norm_nvv, Mt * Mt)
    disp = torch.sqrt((h1_sq - h1 * h1).clamp(min=0.0) + 1e-6)
    contrast = torch.abs(Mt - h1)
    return torch.cat([
        M_nkv,
        h1.transpose(1, 2),
        contrast.transpose(1, 2),
        disp.transpose(1, 2),
        h2.transpose(1, 2),
    ], dim=1)


class RecursiveAutoseedGraph(nn.Module):
    """Exact same universal Recursive Autoseed engine applied to arbitrary continuous-attributed
    graphs / manifolds (G = (V, E), X in R^{V x C0}):
      - Level 1 (L1): 1-hop continuous neighborhood field vs. Node-Feature Permuted Null N_1
                      (same node attributes, random wiring!)
      - Level 2 (L2): 2-hop permutation-equivariant diffusion constellation lifting vs.
                      Node-Permuted L1 Null N_2 (exact same marginal L1 nodes, zero multi-hop niche!)
      - FG_MASK_graph: Zero-label graph-diffused Level-2 excess mask pinpointing functional
                       cellular niches / regulatory circuits / hardware modules inside cluttered graphs!"""
    def __init__(self, device="cuda"):
        super().__init__()
        self.device = torch.device(device)
        self.levels = {}

    @staticmethod
    def _row_normalize(A_nvv):
        deg = A_norm = A_nvv.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return A_nvv / deg

    @torch.no_grad()
    def fit_unsupervised(self, X_nvc_np, A_nvv_np, n_null=19, max_l1=12, max_l2=14, seed=42):
        rng = np.random.default_rng(seed)
        X = torch.from_numpy(X_nvc_np).float().to(self.device).transpose(1, 2)  # (N, C0, V)
        A = self._row_normalize(torch.from_numpy(A_nvv_np).float().to(self.device))  # (N, V, V)
        N, C0, V = X.shape

        # Level 1: local 1-hop attributed neighborhood vs. node-permuted null N_1 (exact same nodes, broken wiring!)
        F1 = lift_graph_diffusion_constellations(X, A)[:, :3 * C0, :]  # center + 1-hop mean + 1-hop contrast
        F1_nulls = []
        for _ in range(n_null):
            X_sh = permute_spatial_null(X, rng)
            F1_nulls.append(lift_graph_diffusion_constellations(X_sh, A)[:, :3 * C0, :])

        self.levels["l1"] = discover_field_shoulder_modes(
            F1, F1_nulls, pca_dim=min(24, 3 * C0), max_modes=max_l1, alpha=0.06, min_enrich=1.08, device=self.device, seed=seed
        )
        M1 = apply_field_modes(F1, self.levels["l1"])  # (N, K1, V)

        # Level 2: multi-hop diffusion constellation lifting vs. node-permuted L1 null N_2!
        F2 = lift_graph_diffusion_constellations(M1, A)  # (N, 5*K1, V)
        F2_nulls = []
        for _ in range(n_null):
            M1_sh = permute_spatial_null(M1, rng)
            F2_nulls.append(lift_graph_diffusion_constellations(M1_sh, A))

        self.levels["l2"] = discover_field_shoulder_modes(
            F2, F2_nulls, pca_dim=28, max_modes=max_l2, alpha=0.06, min_enrich=1.06, device=self.device, seed=seed + 100
        )
        return dict(
            l1_modes=self.levels["l1"]["n_modes"],
            l1_enrich=round(float(np.mean([m["enrich"] for m in self.levels["l1"]["modes"]])), 3),
            l2_modes=self.levels["l2"]["n_modes"],
            l2_enrich=round(float(np.mean([m["enrich"] for m in self.levels["l2"]["modes"]])), 3),
        )

    @torch.no_grad()
    def extract_features(self, X_nvc_np, A_nvv_np, fg_tau=2.8):
        X = torch.from_numpy(X_nvc_np).float().to(self.device).transpose(1, 2)  # (N, C0, V)
        A = self._row_normalize(torch.from_numpy(A_nvv_np).float().to(self.device))
        C0 = X.shape[1]

        F1 = lift_graph_diffusion_constellations(X, A)[:, :3 * C0, :]
        M1 = apply_field_modes(F1, self.levels["l1"])  # (N, K1, V)
        F2 = lift_graph_diffusion_constellations(M1, A)
        M2 = apply_field_modes(F2, self.levels["l2"])  # (N, K2, V)

        # Zero-box Graph FG_MASK: graph-diffused Level-2 constellation excess!
        E2 = torch.logsumexp(4.0 * M2, dim=1, keepdim=True) / 4.0  # (N, 1, V)
        # Smooth 1-hop on the graph so coherent multi-node niches stand out from isolated nodes!
        E2_sm = 0.5 * E2 + 0.5 * torch.bmm(A, E2.transpose(1, 2)).transpose(1, 2)
        E2_z = (E2_sm - E2_sm.mean(dim=-1, keepdim=True)) / (E2_sm.std(dim=-1, keepdim=True) + 1e-4)
        W_fg = torch.softmax(fg_tau * E2_z, dim=-1)  # (N, 1, V)
        log_w = torch.log(W_fg.clamp(min=1e-7))

        # Flat baseline (node features mean/max + L1 mean/max) vs Recursive L1+L2+Masked-LSE+FG_MASK!
        f_flat = torch.cat([X.mean(dim=-1), X.amax(dim=-1), M1.mean(dim=-1), M1.amax(dim=-1)], dim=1).cpu().numpy()
        l1_fg = (M1 * W_fg).sum(dim=-1)
        l2_fg = (M2 * W_fg).sum(dim=-1)
        l2_mlse = torch.logsumexp(5.0 * M2 + log_w, dim=-1) / 5.0
        f_rec = torch.cat([
            (X * W_fg).sum(dim=-1),
            l1_fg,
            l2_fg,
            l2_mlse,
        ], dim=1).cpu().numpy()
        return f_flat, f_rec, W_fg[:, 0].cpu().numpy()


# ==============================================================================
# 8. MODALITY 4 — SPATIOTEMPORAL 2D+t VIDEO / MOTION STREAMS (`MT/V4` + `FG_MASK_2Dt`)
# ==============================================================================
class RecursiveAutoseedVideo(nn.Module):
    """Exact same universal Recursive Autoseed engine applied to 2D+t spatiotemporal video clips
    (N, T, H, W):
      - V1: Per-frame exact SO(2)-invariant 2D Morlet Scattering (J=2 -> H/4 x W/4) +
            temporal motion energy |I(t+1) - I(t)| & signed brightness change (I(t+1) - I(t))
      - L1 (V2 spatial-motion primitives): vs. space-time phase-scrambled null N_1
      - L2 (MT/V4 spatiotemporal trajectory constellations): spatial SO(2) ring + DIRECTED
            temporal motion dipole (M(t+1) - M(t-1)) + temporal surround + spatial-temporal
            co-occurrence vs. FRAME-SHUFFLED & SPATIALLY-SHUFFLED null N_2!
            (Destroys coherent motion trajectory while preserving identical static frames!)
      - Dynamic Zero-Box FG_MASK_2Dt(t, y, x): automatically tracks the coherent moving gesture
            across space AND time while rejecting 75% static + flickering background clutter!"""
    def __init__(self, T=12, H=48, W=48, device="cuda"):
        super().__init__()
        self.T, self.H, self.W = T, H, W
        self.device = torch.device(device)
        self.mws = RotationInvariantMWS2D(H=H, W=W, J=2, L=6, device=device)  # stride=4 -> 12x12 grid!
        self.lifter2d = SO2RingLifter2D(device=device)
        self.levels = {}
        k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=self.device) / 16.0
        self.register_buffer("fg_smooth", k[None, None, :, :])

    @torch.no_grad()
    def _encode_v1_video(self, clips_nthw, bs=24):
        """clips_nthw: (N, T, H, W) tensor -> (N, C1, T, h, w) where h=H//4, w=W//4."""
        N, T, H, W = clips_nthw.shape
        h, w = H // 4, W // 4
        # Temporal frame differences (motion energy & signed temporal gradient, pooled to h x w)
        d_fwd = torch.zeros_like(clips_nthw)
        d_fwd[:, :-1] = clips_nthw[:, 1:] - clips_nthw[:, :-1]
        d_fwd[:, -1] = d_fwd[:, -2]
        d_abs = F.avg_pool2d(torch.abs(d_fwd).reshape(N * T, 1, H, W), 4, 4).view(N, T, 1, h, w)
        d_sgn = F.avg_pool2d(d_fwd.reshape(N * T, 1, H, W), 4, 4).view(N, T, 1, h, w)

        # Spatial 2nd-order RI-MWS per frame (zero NN!)
        flat = clips_nthw.reshape(N * T, 1, H, W)
        sc_chunks = []
        for i in range(0, flat.shape[0], bs * T):
            xb = flat[i:i + bs * T].to(self.device)
            # Mild local normalization per frame
            mu = xb.mean(dim=(2, 3), keepdim=True)
            sd = xb.std(dim=(2, 3), keepdim=True).clamp(min=0.05)
            sc_chunks.append(self.mws((xb - mu) / sd))
        sc = torch.cat(sc_chunks, dim=0).view(N, T, -1, h, w)  # (N, T, 13, h, w) for J=2!
        mot = torch.cat([d_abs.to(self.device), d_sgn.to(self.device)], dim=2)  # (N, T, 2, h, w)
        out = torch.cat([sc, mot], dim=2).permute(0, 2, 1, 3, 4).contiguous()  # (N, 15, T, h, w)
        return out

    def _lift_2dt(self, M_nkthw, shuffle_time_space_rng=None):
        """Lifts M: (N, K, T, h, w) -> (N, 9*K, T, h//2, w//2):
        6*K spatial SO(2) ring features + temporal surround + DIRECTED temporal motion dipole
        (M(t+1) - M(t-1)) + spatial-temporal flux (center_t * |M(t+1) - M(t-1)|)!"""
        N, K, T, h, w = M_nkthw.shape
        # First downsample spatial grid 12x12 -> 6x6
        M_p = F.avg_pool2d(M_nkthw.permute(0, 2, 1, 3, 4).reshape(N * T, K, h, w), 2, 2)
        h2, w2 = M_p.shape[2], M_p.shape[3]
        M_p = M_p.view(N, T, K, h2, w2).permute(0, 2, 1, 3, 4).contiguous()  # (N, K, T, h2, w2)

        if shuffle_time_space_rng is not None:
            # Exact Level-2 spatiotemporal null N_2: permute BOTH time frames AND spatial tiles!
            out_sh = torch.empty_like(M_p)
            for i in range(N):
                t_perm = torch.from_numpy(shuffle_time_space_rng.permutation(T)).to(M_p.device)
                m_i = M_p[i, :, t_perm, :, :]  # frame-shuffled!
                s_perm = torch.from_numpy(shuffle_time_space_rng.permutation(h2 * w2)).to(M_p.device)
                out_sh[i] = m_i.reshape(K, T, h2 * w2)[:, :, s_perm].reshape(K, T, h2, w2)
            M_p = out_sh

        # Spatial SO(2) ring lifting per frame (stride=1 since already pooled to 6x6)
        sp_in = M_p.permute(0, 2, 1, 3, 4).reshape(N * T, K, h2, w2)
        sp_lift = self.lifter2d(sp_in, stride=1).view(N, T, 6 * K, h2, w2).permute(0, 2, 1, 3, 4)  # (N, 6K, T, h2, w2)

        # Temporal neighborhood lifting along T (pad replicate on ends)
        M_tp = F.pad(M_p.reshape(N * K, T, h2 * w2).transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2).reshape(N, K, T + 2, h2, w2)
        t_prev = M_tp[:, :, :-2]
        t_next = M_tp[:, :, 2:]
        t_sur = 0.5 * (t_prev + t_next)
        t_dip = t_next - t_prev                      # Directed temporal motion (expanding vs contracting / forward vs reverse!)
        t_flux = M_p * torch.abs(t_dip)              # Active motion co-occurrence!
        return torch.cat([sp_lift, t_sur, t_dip, t_flux], dim=1)  # (N, 9*K, T, h2, w2)

    @torch.no_grad()
    def fit_unsupervised(self, clips_np, n_null=15, seed=42):
        rng = np.random.default_rng(seed)
        clips = torch.from_numpy(clips_np).float()  # (N, T, H, W)
        N, T, H, W = clips.shape
        F1 = self._encode_v1_video(clips)  # (N, C1, T, h, w)
        _, C1, _, h1, w1 = F1.shape

        # Level 1 Null: 3D FFT space-time phase-scrambled clips!
        F1_nulls = []
        for _ in range(n_null):
            Fc = np.fft.rfftn(clips_np, axes=(1, 2, 3))
            ph = rng.uniform(0, 2 * np.pi, size=Fc.shape)
            scr = np.fft.irfftn(np.abs(Fc) * np.exp(1j * ph), s=(T, H, W), axes=(1, 2, 3)).astype(np.float32)
            scr = np.clip(scr, 0.0, 1.0)
            F1_nulls.append(self._encode_v1_video(torch.from_numpy(scr)).reshape(N, C1, T * h1 * w1))

        self.levels["v2"] = discover_field_shoulder_modes(
            F1.reshape(N, C1, T * h1 * w1), F1_nulls, pca_dim=0, max_modes=12, alpha=0.07, min_enrich=1.12, device=self.device, seed=seed
        )
        M1 = apply_field_modes(F1.reshape(N, C1, T * h1 * w1), self.levels["v2"]).reshape(N, -1, T, h1, w1)

        # Level 2 (MT/V4): Spatiotemporal trajectory constellations vs. frame+space-shuffled null N_2!
        F2 = self._lift_2dt(M1)  # (N, 9*K1, T, h2, w2)
        _, C2, _, h2, w2 = F2.shape
        F2_nulls = [self._lift_2dt(M1, shuffle_time_space_rng=rng).reshape(N, C2, T * h2 * w2) for _ in range(n_null)]
        self.levels["mt"] = discover_field_shoulder_modes(
            F2.reshape(N, C2, T * h2 * w2), F2_nulls, pca_dim=28, max_modes=14, alpha=0.07, min_enrich=1.08, device=self.device, seed=seed + 100
        )
        return dict(
            v2_modes=self.levels["v2"]["n_modes"],
            mt_modes=self.levels["mt"]["n_modes"],
            mt_enrich=round(float(np.mean([m["enrich"] for m in self.levels["mt"]["modes"]])), 3),
        )

    @torch.no_grad()
    def extract_features(self, clips_np, fg_tau=2.6):
        clips = torch.from_numpy(clips_np).float()
        N, T, H, W = clips.shape
        F1 = self._encode_v1_video(clips)
        _, C1, _, h1, w1 = F1.shape
        M1 = apply_field_modes(F1.reshape(N, C1, T * h1 * w1), self.levels["v2"]).reshape(N, -1, T, h1, w1)
        F2 = self._lift_2dt(M1)
        _, C2, _, h2, w2 = F2.shape
        M2 = apply_field_modes(F2.reshape(N, C2, T * h2 * w2), self.levels["mt"]).reshape(N, -1, T, h2, w2)

        # Dynamic 2D+t Zero-Box FG_MASK(t, y, x): smoothed MT/V4 constellation excess per frame!
        E2 = torch.logsumexp(4.0 * M2, dim=1, keepdim=True) / 4.0  # (N, 1, T, h2, w2)
        E2_sp = F.conv2d(
            F.pad(E2.permute(0, 2, 1, 3, 4).reshape(N * T, 1, h2, w2), (1, 1, 1, 1), mode="reflect"),
            self.fg_smooth,
        ).view(N, T, 1, h2, w2).permute(0, 2, 1, 3, 4)
        E2_z = (E2_sp - E2_sp.mean(dim=(3, 4), keepdim=True)) / (E2_sp.std(dim=(3, 4), keepdim=True) + 1e-4)
        W_fg = torch.softmax(fg_tau * E2_z.reshape(N, 1, T, h2 * w2), dim=-1).reshape(N, 1, T, h2, w2)  # per-frame spatial mask!
        # Also global space-time mask
        W_st = W_fg / float(T)
        log_wst = torch.log(W_st.reshape(N, 1, -1).clamp(min=1e-7))

        # True static per-frame baseline (STRICTLY static spatial scattering F1[:, :-2], zero motion channels!)
        f_static = torch.cat([
            F1[:, :-2].mean(dim=(2, 3, 4)),
            F1[:, :-2].std(dim=(2, 3, 4)),
            F1[:, :-2].amax(dim=(2, 3, 4)),
        ], dim=1).cpu().numpy()

        m2_fg = (M2 * W_st).sum(dim=(2, 3, 4))
        m2_mlse = torch.logsumexp(5.0 * M2.reshape(N, M2.shape[1], -1) + log_wst, dim=-1) / 5.0
        # Temporal early-vs-late asymmetry under FG_MASK (captures arrow of time cleanly!)
        m2_early = (M2[:, :, :T // 2] * W_fg[:, :, :T // 2]).sum(dim=(3, 4)).mean(dim=2)
        m2_late  = (M2[:, :, T // 2:] * W_fg[:, :, T // 2:]).sum(dim=(3, 4)).mean(dim=2)
        f_rec = torch.cat([m2_fg, m2_mlse, m2_late - m2_early], dim=1).cpu().numpy()
        return f_static, f_rec, W_fg[:, 0].cpu().numpy()
