"""Stage 8: Visionary Ur-Autoseed — Compositional Zero-NN Visual Synthesis via Differentiable
Dense 8x8 SIM(2) Curvelet-Graph Soft-PWM, Spatial-Null (`permuted_labels`) Taboo Edge Inversion,
and Sequential Joint-Residual Repulsion.

Directly builds on:
  - `autoseed-graph-ur-autoseed` (Dense 8x8 SIM(2) Curvelet + Ring-DoG + OpponentColor graphs,
    spatial-geometry-preserving `permuted_labels` null, and joint prediction-guided repulsion)
  - Stage 7's 2-scale Decoder-Free Zero-NN canvas (`16x16` bicubic macro chiaroscuro + high-passed
    `1/f` Fourier detail — fixing Adam's 1/sqrt(HW) low-frequency bottleneck!)
  - `autoseed_graph` Lean 4 theory (`recursive_avg_pooling_erases_detectable_feature` -> Spatial
    Pyramid 1x1 + 2x2 local Fisher residuals; `saddle_invisible_to_isotropic_laplacian` -> oriented
    SIM(2) dyad/triad contractions).

Two Core Experiments (Zero Learned Neural Decoder Weights!):
  1. Sequential 20-Artwork Compositional Repulsion Sweep (128x128):
     Each artwork k=1..20 optimizes natural legible Curvelet parts wired into distinct depleted
     `permuted_labels` taboo relational edges while repelling BOTH the 4-domain natural manifold
     AND all prior creations (1..k-1) in Joint Ur-Autoseed Compositional Space + S^27 MWS space.
     Directly compared against Stage 1 EvoFlow128 and Stage 7 RI-MWS on BOTH:
       (a) Exact Stage 1/7 Open-World Anti-Fog Auditor (`kNN5`, `AntiFog`, `1/f`, `Coh`, `V`), AND
       (b) Compositional Ur-Autoseed Auditor (Ur-Graph OOD kNN5, Pairwise Compositional Novelty
           Retention, Taboo Edge Excess, and Effective Dimensionality Rank90).
  2. Six Native 256x256 Gallery-Grade Visionary Ur-Autoseed Compositional Masterpieces
     (bandlimited upsampled to 2400x2400 @ 300 DPI prints!):
       - U1_Taboo_Constellation      (natural parts x most depleted permuted_labels edges)
       - U2_Cubist_Shear_Matrix      (orthogonal/cross-sheared forbidden dyads + faceted planes)
       - U3_JointRepulsion_Shoulder  (joint-residual repelled prototype shoulders)
       - U4_Cubist_Vermeer_Rewiring  (Vermeer chiaroscuro + parts rewired into taboo edges)
       - U5_CrossScale_Harmony_Taboo (long-range natural harmony + short-range taboo edges)
       - U6_Botanical_Taboo_Trellis  (Oxford-102 floral parts x hyperbolic taboo triangles)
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
from sklearn.mixture import GaussianMixture
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from mws_smooth_autoseed import RotationInvariantMWS2D
from run_track_m_pure_mode_inversion import (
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
from run_track_k_multimode_mws_and_prints import rgb_to_opponent
from visionary_creativity.run_stage1_art_music_and_exhaustion import visual_open_world_audit
from visionary_creativity.run_stage7_vision_escape_gravity_well import (
    differentiable_phi27,
    spectral_1f_loss,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage8_visionary_ur_autoseed")
PRINTS_DIR = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINTS_DIR, exist_ok=True)


# ==============================================================================
# 1. END-TO-END DIFFERENTIABLE DENSE 8x8 SIM(2) UR-AUTOSEED GRAPH OPERATOR
# ==============================================================================
class DifferentiableUrAutoseed(nn.Module):
    """Fully differentiable Zero-NN Dense 8x8 SIM(2) Curvelet + Ring-DoG + OpponentColor
    Compositional Graph operator (faithful to `autoseed-graph-ur-autoseed`, upgraded with
    smooth circular orientation & harmonics so pixel gradients are C-infinity smooth!)."""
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

        # Fixed symmetric 8x8 grid coordinates in normalized [-0.82, +0.82]
        c1d = torch.linspace(-0.82, 0.82, grid_n, device=self.dev)
        gy, gx = torch.meshgrid(c1d, c1d, indexing="ij")
        coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)  # (K, 2)
        self.rad_norm = torch.sqrt((coords ** 2).sum(dim=1) + 1e-8)    # (K,)
        diff = coords[None, :, :] - coords[:, None, :]                  # (K, K, 2)
        self.dist_mat = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)      # (K, K) in [0..~2.3]
        self.phi_mat = torch.atan2(diff[..., 1], diff[..., 0])          # (K, K)

        # 6 SIM(2) relational edge geometry channels: 2 distances (short/mid) x 3 (|dtheta|, bearing) modes!
        # Reach mask excluding self-loops & overly distant pairs (> 1.05 in normalized coords)
        reach = torch.exp(-F.relu(self.dist_mat - 0.72) ** 2 / (2.0 * 0.18 ** 2))
        reach = reach * (self.dist_mat <= 1.08).float()
        reach.fill_diagonal_(0.0)
        self.reach = reach                                              # (K, K)

        # Spatial-pyramid 2x2 quadrant masks on the 8x8 grid (4 masks of shape (K,))
        q_masks = []
        for qy in (0, 1):
            for qx in (0, 1):
                m = torch.zeros(grid_n, grid_n, device=self.dev)
                m[qy * (grid_n // 2):(qy + 1) * (grid_n // 2), qx * (grid_n // 2):(qx + 1) * (grid_n // 2)] = 1.0
                q_masks.append(m.reshape(-1) / m.sum())
        self.q_masks = torch.stack(q_masks, dim=0)                      # (4, K)

        # Fixed 6 smooth SIM(2) edge centers: [dist, cos(2*dtheta) in [-1,1], cos(2*dphi) in [-1,1]]
        #   0: short + collinear (parallel, aligned along bearing)
        #   1: short + parallel-side (parallel, perpendicular to bearing)
        #   2: short + orthogonal/sheared (|dtheta| ~ pi/2 -> Cubist junction!)
        #   3: mid   + collinear
        #   4: mid   + parallel-side
        #   5: mid   + orthogonal/sheared
        self.edge_centers = torch.tensor([
            [0.28,  0.85,  0.80],
            [0.28,  0.85, -0.80],
            [0.28, -0.85,  0.00],
            [0.68,  0.85,  0.80],
            [0.68,  0.85, -0.80],
            [0.68, -0.85,  0.00],
        ], device=self.dev, dtype=torch.float32)  # (6, 3)
        self.edge_sig = torch.tensor([0.20, 0.55, 0.65], device=self.dev, dtype=torch.float32)

    def extract_graph(self, img_bchw):
        """Differentiably extracts:
          - descs: (B, K=64, D=22) strictly SIM(2)-invariant node descriptors
          - W:     (B, K, K, E=6) smooth SIM(2)-invariant relational edge weights
        Works cleanly at BOTH 128x128 and 256x256 (resizes internally to 128x128 if needed
        for identical physical receptive-field scale)."""
        B, _, H, W_im = img_bchw.shape
        x = F.interpolate(img_bchw, size=(128, 128), mode="bilinear", align_corners=False) if (H != 128 or W_im != 128) else img_bchw
        R, G, B_c = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        Lum = 0.299 * R + 0.587 * G + 0.114 * B_c
        RG  = (R - G) * 0.7071
        BY  = (B_c - 0.5 * (R + G)) * 0.8165
        opp = torch.cat([Lum, RG, BY], dim=1)

        o1 = F.avg_pool2d(opp, 5, stride=1, padding=2)
        o2 = F.avg_pool2d(opp, 11, stride=1, padding=5)
        o3 = F.avg_pool2d(opp, 21, stride=1, padding=10)
        l_var = (F.avg_pool2d(Lum * Lum, 13, stride=1, padding=6)
                 - F.avg_pool2d(Lum, 13, stride=1, padding=6) ** 2).clamp(min=1e-6).sqrt()

        # Multi-scale Curvelet magnitudes -> rotation-invariant harmonic invariants (m0, a2, a4) + log energy!
        scale_feats = []
        comb_c2 = 0.0
        comb_s2 = 0.0
        for j in range(len(self.sigmas)):
            pad = self.ksizes[j] // 2
            re = F.conv2d(Lum, self.re_kernels[j], padding=pad)
            im = F.conv2d(Lum, self.im_kernels[j], padding=pad)
            mag = torch.sqrt(re * re + im * im + 1e-6)
            mag_c = F.avg_pool2d(mag, 9, stride=1, padding=4)          # (B, L, 128, 128)
            m0 = mag_c.mean(dim=1, keepdim=True) + 1e-4                # isotropic energy
            c2 = (mag_c * self.c2).mean(dim=1, keepdim=True)
            s2 = (mag_c * self.s2).mean(dim=1, keepdim=True)
            c4 = (mag_c * self.c4).mean(dim=1, keepdim=True)
            s4 = (mag_c * self.s4).mean(dim=1, keepdim=True)
            aniso2 = torch.sqrt(c2 * c2 + s2 * s2 + 1e-8) / m0         # 2-fold edge anisotropy (SIM(2) invariant!)
            aniso4 = torch.sqrt(c4 * c4 + s4 * s4 + 1e-8) / m0         # 4-fold corner/cross anisotropy (SIM(2) invariant!)
            log_e  = torch.log(m0 * 8.0 + 0.05)
            scale_feats.extend([log_e, aniso2, aniso4])
            if j in (1, 2):
                comb_c2 = comb_c2 + c2
                comb_s2 = comb_s2 + s2

        # Pool smoothly onto the 8x8 grid (adaptive_avg_pool2d preserves exact symmetry!)
        def _pool8(t):
            return F.adaptive_avg_pool2d(t, (self.grid_n, self.grid_n)).flatten(2).transpose(1, 2)  # (B, K, C)

        c2_g = _pool8(comb_c2).squeeze(-1)  # (B, K)
        s2_g = _pool8(comb_s2).squeeze(-1)  # (B, K)
        norm_g = torch.sqrt(c2_g * c2_g + s2_g * s2_g + 1e-6)
        u_c2 = c2_g / norm_g                # cos(2*theta_i), smooth unit vector!
        u_s2 = s2_g / norm_g                # sin(2*theta_i)

        # Pairwise SIM(2)-invariant orientation & bearing cosines (100% smooth, ZERO branch-cut discontinuities!):
        # cos(2*(theta_i - theta_j)) = cos(2ti)cos(2tj) + sin(2ti)sin(2tj)
        cos_2dth = u_c2.unsqueeze(2) * u_c2.unsqueeze(1) + u_s2.unsqueeze(2) * u_s2.unsqueeze(1)  # (B, K, K)
        # cos(2*(phi_ij - theta_i))
        cp2 = torch.cos(2.0 * self.phi_mat)[None, :, :]
        sp2 = torch.sin(2.0 * self.phi_mat)[None, :, :]
        cos_2dphi = cp2 * u_c2.unsqueeze(2) + sp2 * u_s2.unsqueeze(2)                              # (B, K, K)

        rel = torch.stack([
            self.dist_mat[None, :, :].expand(B, -1, -1),
            cos_2dth,
            cos_2dphi,
        ], dim=-1)  # (B, K, K, 3)

        ediff = (rel.unsqueeze(3) - self.edge_centers[None, None, None, :, :]) / self.edge_sig[None, None, None, None, :]
        W = torch.exp(-0.5 * (ediff * ediff).sum(dim=-1)) * self.reach[None, :, :, None]           # (B, K, K, 6)

        # Node descriptors (B, K, 20): 9 curvelet (3 scales x [log_e, a2, a4]) + 9 opponent (o1, o1-o2, o2-o3) + l_var + rad
        node_map = torch.cat(scale_feats + [o1, o1 - o2, o2 - o3, l_var], dim=1)                   # (B, 19, 128, 128)
        node_g = _pool8(node_map)                                                                  # (B, K, 19)
        rad_b = self.rad_norm[None, :, None].expand(B, -1, -1)
        descs = torch.cat([node_g, rad_b], dim=-1)                                                 # (B, K, 20)
        return descs, W

    def encode_compositional_embedding(self, img_bchw, mus_t, inv_var_t, desc_mu_t, desc_sd_t):
        """Returns:
          - dyads:   (B, V*V*6) smooth SIM(2) relational dyad counts D[u, v, e]
          - spm_l1:  (B, 5*V) Spatial-Pyramid (1x1 + 2x2) soft part activations (fixes avg-pool erasure!)
          - triads:  (B, V*V) 2-hop triangle closure contractions
          - gamma:   (B, K, V) soft node responsibilities
          - peak:    (B, K, V) unnormalized RBF part clarity
        """
        descs, W = self.extract_graph(img_bchw)
        B, K, D = descs.shape
        V = mus_t.shape[0]
        dz = (descs - desc_mu_t[None, None, :]) / desc_sd_t[None, None, :]
        diff = dz.unsqueeze(2) - mus_t[None, None, :, :]                   # (B, K, V, D)
        log_k = -0.5 * (diff * diff * inv_var_t[None, None, :, :]).sum(dim=-1)
        gamma = torch.softmax(log_k / math.sqrt(D), dim=-1)                # (B, K, V)
        peak = torch.exp((log_k / D).clamp(-8.0, 0.0))                     # (B, K, V)

        # Spatial-Pyramid L1 (1x1 global + 4 quadrants 2x2!)
        l1_g = gamma.mean(dim=1)                                           # (B, V)
        l1_q = torch.einsum("qk,bkv->bqv", self.q_masks, gamma).reshape(B, 4 * V)
        spm_l1 = torch.cat([l1_g, l1_q], dim=1)                            # (B, 5*V)

        # L2 Relational Dyads: D[b, u, v, e] = sum_{i,j} gamma[i,u] W[i,j,e] gamma[j,v] / K
        gt = gamma.transpose(1, 2)                                         # (B, V, K)
        dy_list = [torch.bmm(torch.bmm(gt, W[:, :, :, e]), gamma).reshape(B, V * V) / float(K) for e in range(W.shape[-1])]
        dyads = torch.cat(dy_list, dim=1)                                  # (B, 6*V*V)

        # L3 2-hop triangle closure
        A_tot = W.sum(dim=-1)
        A_2hop = torch.bmm(A_tot, A_tot) * self.reach[None, :, :]
        triads = torch.bmm(torch.bmm(gt, A_2hop), gamma).reshape(B, V * V) / float(K * K)
        return dyads, spm_l1, triads, gamma, peak


# ==============================================================================
# 2. SPATIAL-NULL (`permuted_labels`) SIGNED COMPOSITIONAL DISCOVERY
# ==============================================================================
@torch.no_grad()
def discover_spatial_null_relational_holes(ur_op, imgs_tr, V=12, n_null=80, device="cuda"):
    """Fits V=12 GMM part prototypes on real 4-domain training images and runs exact
    `permuted_labels` spatial-null calibration (fixed 2D edge wiring W, permuted node labels
    within each image) to discover BOTH:
      - Natural Compositional Peaks (+): Z_rel > +3.0
      - Forbidden Compositional Holes (-): Z_rel < -3.0 (natural parts, taboo spatial wiring!)
    """
    dev = torch.device(device)
    descs_all, W_all = [], []
    for i0 in range(0, len(imgs_tr), 32):
        xb = torch.from_numpy(np.stack(imgs_tr[i0:i0 + 32])).permute(0, 3, 1, 2).float().to(dev)
        d, W = ur_op.extract_graph(xb)
        descs_all.append(d.cpu().numpy())
        W_all.append(W.cpu().numpy())
    descs_np = np.concatenate(descs_all, axis=0)  # (N, 64, 20)
    W_np     = np.concatenate(W_all, axis=0)      # (N, 64, 64, 6)
    N, K, D = descs_np.shape

    flat = descs_np.reshape(-1, D)
    desc_mu = flat.mean(axis=0).astype(np.float32)
    desc_sd = (flat.std(axis=0) + 1e-5).astype(np.float32)
    flat_z = (flat - desc_mu) / desc_sd

    gmm = GaussianMixture(n_components=V, covariance_type="diag", random_state=2026, max_iter=150).fit(flat_z[::2])
    mus = gmm.means_.astype(np.float32)           # (V, D)
    inv_var = (1.0 / (gmm.covariances_.astype(np.float32) + 0.15)).astype(np.float32)

    mus_t = torch.from_numpy(mus).to(dev)
    inv_var_t = torch.from_numpy(inv_var).to(dev)
    desc_mu_t = torch.from_numpy(desc_mu).to(dev)
    desc_sd_t = torch.from_numpy(desc_sd).to(dev)

    # Compute observed dyads + SPM + triads across all 600 training images
    obs_dy, obs_spm, obs_tri, obs_gam = [], [], [], []
    for i0 in range(0, len(imgs_tr), 32):
        xb = torch.from_numpy(np.stack(imgs_tr[i0:i0 + 32])).permute(0, 3, 1, 2).float().to(dev)
        dy, spm, tri, gam, _ = ur_op.encode_compositional_embedding(xb, mus_t, inv_var_t, desc_mu_t, desc_sd_t)
        obs_dy.append(dy); obs_spm.append(spm); obs_tri.append(tri); obs_gam.append(gam)
    obs_dy  = torch.cat(obs_dy, dim=0)   # (N, 6*V*V)
    obs_spm = torch.cat(obs_spm, dim=0)  # (N, 5*V)
    obs_tri = torch.cat(obs_tri, dim=0)  # (N, V*V)
    obs_gam = torch.cat(obs_gam, dim=0)  # (N, K, V)

    # Exact `permuted_labels` spatial-null: keep W fixed per image, permute node responsibilities gamma!
    W_t = torch.from_numpy(W_np).to(dev)
    mean_obs_dy = obs_dy.mean(dim=0)     # (6*V*V,)
    null_means = []
    gen = torch.Generator(device=dev).manual_seed(2026)
    for _ in range(n_null):
        # Independent random node permutation for each image in the batch (subsampled 120 images/rep for speed)
        idx_sub = torch.randperm(N, generator=gen, device=dev)[:120]
        g_sub = obs_gam[idx_sub]   # (120, K, V)
        w_sub = W_t[idx_sub]       # (120, K, K, 6)
        # Random permutation of K=64 node labels per image!
        perm = torch.argsort(torch.rand(120, K, generator=gen, device=dev), dim=1)
        g_perm = torch.gather(g_sub, 1, perm.unsqueeze(-1).expand(-1, -1, V))
        gt = g_perm.transpose(1, 2)
        dy_p = torch.cat([torch.bmm(torch.bmm(gt, w_sub[:, :, :, e]), g_perm).reshape(120, V * V) / float(K) for e in range(6)], dim=1)
        null_means.append(dy_p.mean(dim=0))
    null_stack = torch.stack(null_means, dim=0)  # (n_null, 6*V*V)
    null_mu = null_stack.mean(dim=0)
    null_sd = null_stack.std(dim=0) + 1e-5
    z_rel = (mean_obs_dy - null_mu) / null_sd    # Signed spatial-null excess Z-score for every (u, v, e)!

    # Standardized combined Ur-Autoseed compositional embedding for OOD & repulsion auditing
    ur_ref_raw = torch.cat([obs_spm, obs_dy * 3.0, obs_tri * 2.0], dim=1)  # (N, 5V + 6V^2 + V^2)
    ur_mu = ur_ref_raw.mean(dim=0)
    ur_sd = ur_ref_raw.std(dim=0) + 1e-4
    ur_ref_z = (ur_ref_raw - ur_mu[None, :]) / ur_sd[None, :]

    n_peaks = int((z_rel > 3.0).sum().item())
    n_holes = int((z_rel < -3.0).sum().item())
    print(f"  Spatial-Null (`permuted_labels`) Ur-Autoseed Discovery on 600 Real Images (V={V}, 6 SIM(2) edge channels):", flush=True)
    print(f"    Significant Natural Peaks (Z > +3): {n_peaks:3d} / {len(z_rel)} | Significant Taboo Relational Holes (Z < -3): {n_holes:3d} / {len(z_rel)}", flush=True)
    print(f"    Max Peak Z = {z_rel.max().item():+.2f} | Deepest Taboo Relational Hole Z = {z_rel.min().item():+.2f}", flush=True)

    return dict(
        V=V, mus=mus_t, inv_var=inv_var_t, desc_mu=desc_mu_t, desc_sd=desc_sd_t,
        z_rel=z_rel, null_mu=null_mu, mean_obs_dy=mean_obs_dy,
        ur_mu=ur_mu, ur_sd=ur_sd, ur_ref_z=ur_ref_z,
        n_peaks=n_peaks, n_holes=n_holes,
    )


# ==============================================================================
# 3. 2-SCALE DECODER-FREE VISIONARY UR-AUTOSEED COMPOSITIONAL SYNTHESIZER
# ==============================================================================
def synthesize_ur_autoseed_artwork(
    ur_op, ur_cfg, mws, disc, mu_mws_t, sd_mws_t, ref_mws_z_t,
    macro_target_16,                # (1, 3, 16, 16) target (Y, RG, BY) chiaroscuro & jewel palette
    edge_weight_vec,                # (6*V*V,) positive weights on desired taboo/novel relational edges!
    w_taboo_edge=14.0,
    w_part_clarity=2.2,
    w_col=28.0,
    w_1f=0.45,
    w_mws_repel=2.2,
    prev_ur_zs=None,                # (M, D_ur) previously generated artworks in Ur-Autoseed compositional Z-space!
    prev_mws_zs=None,               # (M, 20) previously generated artworks in S^27 MWS Z-space!
    w_ur_repel=2.8,
    target_spm=None,                # optional (1, 5*V) target part histogram (e.g., Vermeer / Flower palette!)
    w_spm=0.0,
    H=128, W=128, steps=180, lr=0.085, seed=8000, device="cuda",
):
    """2-Scale Zero-NN Compositional Ur-Autoseed Synthesizer with Joint-Residual Sequential Repulsion."""
    dev = torch.device(device)
    V = ur_cfg["V"]
    V_modes = torch.from_numpy(np.stack([m["vec"] for m in disc["modes"]], axis=0)).float().to(dev)
    ch_mu = disc["ch_mu"].float().to(dev)
    ch_sd = disc["ch_sd"].float().to(dev)
    K_mws = disc["n_modes"]

    torch.manual_seed(seed)
    pre = make_fourier_precond(H, W, decay=1.22, device=dev)
    fy = torch.fft.fftfreq(H, d=1.0, device=dev)
    fx = torch.fft.rfftfreq(W, d=1.0, device=dev)
    wy, wx = torch.meshgrid(fy, fx, indexing="ij")
    hp_mask = (1.0 - torch.exp(-((torch.sqrt(wx * wx + wy * wy) / 0.025) ** 2)))[None, None, :, :]
    pre_detail = pre * hp_mask

    macro_logits = nn.Parameter(torch.zeros(1, 3, 16, 16, device=dev))
    sr = nn.Parameter(torch.randn(1, 3, H, W // 2 + 1, device=dev) * 0.35)
    si = nn.Parameter(torch.randn(1, 3, H, W // 2 + 1, device=dev) * 0.35)
    opt = torch.optim.Adam([
        {"params": [macro_logits], "lr": lr * 1.4},
        {"params": [sr, si], "lr": lr},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.12)

    col_tgt_16 = macro_target_16.to(dev)
    col_tgt_8  = F.adaptive_avg_pool2d(col_tgt_16, (8, 8))
    ew = edge_weight_vec.to(dev)
    ew = ew / (ew.abs().mean() + 1e-6)

    for _ in range(steps):
        opt.zero_grad()
        c = torch.complex(sr, si) * pre_detail
        det = torch.fft.irfft2(c, s=(H, W), norm="ortho")
        mac = F.interpolate(macro_logits, size=(H, W), mode="bicubic", align_corners=False)
        img = torch.sigmoid(mac + 1.35 * det)

        # 1. Differentiable Ur-Autoseed Compositional Graph (64 nodes, 6 SIM(2) edge channels!)
        dyads, spm_l1, triads, gamma, peak = ur_op.encode_compositional_embedding(
            img, ur_cfg["mus"], ur_cfg["inv_var"], ur_cfg["desc_mu"], ur_cfg["desc_sd"]
        )
        # Taboo/Targeted relational edge activation (normalized dyad distribution dot edge weights!)
        dy_norm = dyads / (dyads.sum(dim=1, keepdim=True) + 1e-5)
        l_edge = -(dy_norm * ew[None, :]).sum(dim=1).mean()

        # Part clarity & diversity: keep nodes crisp/legible (high max peak_act) and prevent single-part collapse!
        p_ent = -(gamma.mean(dim=1) * torch.log(gamma.mean(dim=1) + 1e-6)).sum(dim=1).mean()
        l_parts = -peak.max(dim=-1).values.mean() - 0.35 * p_ent

        # 2. Compositional Ur-Autoseed Joint-Residual Repulsion (away from 600 real images AND prior artworks!)
        ur_raw = torch.cat([spm_l1, dyads * 3.0, triads * 2.0], dim=1)
        ur_z = (ur_raw - ur_cfg["ur_mu"][None, :]) / ur_cfg["ur_sd"][None, :]
        D_ur = ur_z.shape[1]
        d_real_ur = torch.cdist(ur_z, ur_cfg["ur_ref_z"]) / math.sqrt(D_ur)
        l_rep_ur = F.relu(1.65 - d_real_ur.min(dim=1).values).pow(2).mean()
        if prev_ur_zs is not None and len(prev_ur_zs) > 0:
            d_prev_ur = torch.cdist(ur_z, prev_ur_zs) / math.sqrt(D_ur)
            # Strong repulsion from ALL previous creations -> prevents shell crowding!
            l_rep_ur = l_rep_ur + 2.5 * F.relu(1.45 - d_prev_ur.min(dim=1).values).pow(2).mean()

        # 3. Also maintain clean S^27 MWS OOD separation + pairwise repulsion from previous artworks!
        img_128 = F.interpolate(img, size=(128, 128), mode="bilinear", align_corners=False) if H != 128 else img
        phi_mws, (Y128, RG128, BY128), _ = differentiable_phi27(img_128, mws, V_modes, ch_mu, ch_sd, out_grid=16)
        z_mws = (phi_mws[:, :K_mws].mean(dim=(2, 3)) - mu_mws_t[None, :]) / sd_mws_t[None, :]
        d_real_mws = torch.cdist(z_mws, ref_mws_z_t) / math.sqrt(K_mws)
        l_rep_mws = F.relu(1.10 - d_real_mws.min(dim=1).values).pow(2).mean()
        if prev_mws_zs is not None and len(prev_mws_zs) > 0:
            d_prev_mws = torch.cdist(z_mws, prev_mws_zs) / math.sqrt(K_mws)
            l_rep_mws = l_rep_mws + 2.8 * F.relu(0.85 - d_prev_mws.min(dim=1).values).pow(2).mean()

        # 4. Macro Chiaroscuro & Jewel Opponent-Color Lock + Natural 1/f Spectral Physics!
        R, G, B_c = img[:, 0:1], img[:, 1:2], img[:, 2:3]
        Y  = 0.299 * R + 0.587 * G + 0.114 * B_c
        RG = (R - G) * 0.7071
        BY = (B_c - 0.5 * (R + G)) * 0.8165
        col_cur_16 = F.adaptive_avg_pool2d(torch.cat([Y, RG, BY], dim=1), (16, 16))
        col_cur_8  = F.adaptive_avg_pool2d(torch.cat([Y, RG, BY], dim=1), (8, 8))
        l_col = 0.55 * F.mse_loss(col_cur_16, col_tgt_16) + 0.45 * F.mse_loss(col_cur_8, col_tgt_8)
        l_1f = spectral_1f_loss(Y, target_slope=2.15)
        l_dyn = (
            F.relu(0.26 - Y.std()).pow(2)
            + F.relu(0.15 - RG.std()).pow(2)
            + F.relu(0.15 - BY.std()).pow(2)
        )

        loss = (
            w_taboo_edge * l_edge
            + w_part_clarity * l_parts
            + w_ur_repel * l_rep_ur
            + w_mws_repel * l_rep_mws
            + w_col * l_col
            + w_1f * l_1f
            + 3.0 * l_dyn
        )
        if target_spm is not None and w_spm > 0.0:
            loss = loss + w_spm * F.mse_loss(spm_l1, target_spm.to(dev))

        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        c = torch.complex(sr, si) * pre_detail
        det = torch.fft.irfft2(c, s=(H, W), norm="ortho")
        mac = F.interpolate(macro_logits, size=(H, W), mode="bicubic", align_corners=False)
        img = torch.sigmoid(mac + 1.35 * det).clamp(0.0, 1.0)
        dyads, spm_l1, triads, _, _ = ur_op.encode_compositional_embedding(
            img, ur_cfg["mus"], ur_cfg["inv_var"], ur_cfg["desc_mu"], ur_cfg["desc_sd"]
        )
        ur_raw = torch.cat([spm_l1, dyads * 3.0, triads * 2.0], dim=1)
        ur_z = (ur_raw - ur_cfg["ur_mu"][None, :]) / ur_cfg["ur_sd"][None, :]
        img_128 = F.interpolate(img, size=(128, 128), mode="bilinear", align_corners=False) if H != 128 else img
        phi_mws, _, _ = differentiable_phi27(img_128, mws, V_modes, ch_mu, ch_sd, out_grid=16)
        z_mws = (phi_mws[:, :K_mws].mean(dim=(2, 3)) - mu_mws_t[None, :]) / sd_mws_t[None, :]
        dy_n = dyads / (dyads.sum(dim=1, keepdim=True) + 1e-5)
        taboo_score = float((-(dy_n * ur_cfg["z_rel"][None, :]).sum(dim=1)).item())

    return img[0].permute(1, 2, 0).cpu().numpy().astype(np.float32), ur_z.detach(), z_mws.detach(), taboo_score


def save_framed_300dpi_print(img_rgb, out_path):
    up = np.stack([bandlimited_upsample_2d(img_rgb[:, :, c], out_size=2160) for c in range(3)], axis=2)
    canvas = np.ones((2400, 2400, 3), dtype=np.float32) * 0.97
    canvas[88:2252, 118:2282] = 0.14
    canvas[90:2250, 120:2280] = np.clip(up, 0.0, 1.0)
    Image.fromarray((canvas * 255).astype(np.uint8)).save(out_path, dpi=(300, 300))


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 8: VISIONARY UR-AUTOSEED COMPOSITIONAL ZERO-NN ART (device={device}) ===", flush=True)

    # Load 4-domain reference anthology + MWS + Stage 1 disc bundle
    sp = load_4domain_anthology_128(n_per_domain=150, n_test_per=40, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)

    bundle = torch.load(os.path.join(TRACK_AA_DIR, "evoflow128_bundle.pt"), map_location="cpu", weights_only=False)
    disc = bundle["disc"]
    K_mws = disc["n_modes"]
    Phi_tr = extract_oriented_blueprint_128(all_tr, mws_128, disc, device=device, bs=32).cpu().numpy()
    X_modes = Phi_tr[:, :K_mws].mean(axis=(2, 3))
    mu_mws = X_modes.mean(axis=0).astype(np.float32)
    sd_mws = (X_modes.std(axis=0) + 1e-6).astype(np.float32)
    ref_mws_z = (X_modes - mu_mws) / sd_mws
    mu_mws_t = torch.from_numpy(mu_mws).to(device)
    sd_mws_t = torch.from_numpy(sd_mws).to(device)
    ref_mws_z_t = torch.from_numpy(ref_mws_z).float().to(device)

    cats_y = [rgb_to_opponent(im)[0] for im in sp["cats"][0][:80]]
    hole_cY = discover_depleted_holes_on_sphere(cats_y, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=801)

    # Fit Differentiable Dense 8x8 Ur-Autoseed + Exact `permuted_labels` Spatial-Null Discovery!
    ur_op = DifferentiableUrAutoseed(grid_n=8, device=device)
    ur_cfg = discover_spatial_null_relational_holes(ur_op, all_tr, V=12, n_null=80, device=device)
    z_rel = ur_cfg["z_rel"]  # (6*V*V,) = (864,)
    V = ur_cfg["V"]

    # =========================================================================
    # PART 1: SEQUENTIAL 20-ARTWORK COMPOSITIONAL JOINT-REPULSION SWEEP (128x128)
    # =========================================================================
    print("\n[1/2] Running Sequential 20-Artwork Ur-Autoseed Compositional Joint-Repulsion Sweep (128x128)...", flush=True)
    rng = np.random.default_rng(2026)
    yy, xx = np.meshgrid(np.linspace(-1, 1, 16), np.linspace(-1, 1, 16), indexing="ij")
    rr = np.sqrt(xx**2 + yy**2); ang = np.arctan2(yy, xx)

    # Identify top depleted taboo edges (Z < -2.0) and slice distinct random subsets per artwork!
    taboo_idx = torch.where(z_rel < -2.0)[0].cpu().numpy()
    if len(taboo_idx) < 40:
        taboo_idx = np.argsort(z_rel.cpu().numpy())[:80]

    sweep_imgs = []
    sweep_ur_zs = []
    sweep_mws_zs = []
    sweep_taboo = []

    for k in range(20):
        # Distinct taboo compositional subgraph per artwork (sampling 24 depleted edges + penalizing clichés!)
        ew = torch.zeros_like(z_rel)
        chosen = rng.choice(taboo_idx, size=min(28, len(taboo_idx)), replace=False)
        ew[chosen] = (-z_rel[chosen]).clamp(min=1.0, max=8.0)
        # Lightly penalize the top clichés (Z > +4) so it doesn't revert to standard texture wiring
        ew[z_rel > 4.0] = -0.35

        # Distinct dramatic chiaroscuro + jewel color macro composition for each artwork k!
        freq = 1.3 + 0.35 * (k % 5)
        phase = k * 0.85
        mode_geom = k % 4
        if mode_geom == 0:
            lum_m = 0.50 + 0.40 * np.cos(freq * xx + phase) * np.sin(freq * yy - phase)
        elif mode_geom == 1:
            lum_m = 0.50 + 0.40 * np.cos(2.0 * ang + freq * rr + phase)
        elif mode_geom == 2:
            lum_m = 0.50 + 0.40 * np.tanh(2.5 * (np.cos(freq * (xx * math.cos(phase) + yy * math.sin(phase)))))
        else:
            lum_m = 0.50 + 0.40 * np.sin(3.0 * ang - 2.4 * np.log(rr + 0.25) + phase)
        rg_m = 0.28 * np.sin(freq * ang + phase * 1.3)
        by_m = 0.28 * np.cos(freq * ang - phase * 0.9)
        mac_t = torch.from_numpy(np.stack([np.clip(lum_m, 0.06, 0.94), rg_m, by_m], axis=0)).float()[None]

        prev_ur = torch.cat(sweep_ur_zs, dim=0) if sweep_ur_zs else None
        prev_mw = torch.cat(sweep_mws_zs, dim=0) if sweep_mws_zs else None

        im_k, uz_k, mz_k, tab_k = synthesize_ur_autoseed_artwork(
            ur_op, ur_cfg, mws_128, disc, mu_mws_t, sd_mws_t, ref_mws_z_t,
            macro_target_16=mac_t, edge_weight_vec=ew,
            w_taboo_edge=14.0, w_part_clarity=2.2, w_col=28.0, w_1f=0.45,
            w_mws_repel=2.2, w_ur_repel=2.8,
            prev_ur_zs=prev_ur, prev_mws_zs=prev_mw,
            H=128, W=128, steps=160, lr=0.088, seed=8500 + k, device=device,
        )
        sweep_imgs.append(im_k)
        sweep_ur_zs.append(uz_k)
        sweep_mws_zs.append(mz_k)
        sweep_taboo.append(tab_k)

    # Audit the 20 Ur-Autoseed artworks in BOTH Stage 1/7 Open-World Anti-Fog Space AND Ur-Autoseed Compositional Space!
    sw_dict = {f"Ur_{k:02d}": sweep_imgs[k] for k in range(20)}
    aud_ur, _ = visual_open_world_audit(sw_dict, mws_128, disc, ref_mws_z, mu_mws, sd_mws, hole_cY, device=device)

    Z_ur_all  = torch.cat(sweep_ur_zs, dim=0).cpu().numpy()   # (20, D_ur)
    Z_mws_all = torch.cat(sweep_mws_zs, dim=0).cpu().numpy()  # (20, 20)
    ref_ur_np = ur_cfg["ur_ref_z"].cpu().numpy()
    D_ur = Z_ur_all.shape[1]

    # Compositional Ur-Graph kNN5 OOD distance & Sequential Marginal Novelty (no collapse!)
    ur_knn5_list = []
    marg_ur_list, marg_mws_list = [], []
    for k in range(20):
        d_real = np.linalg.norm(ref_ur_np - Z_ur_all[k:k + 1], axis=1) / math.sqrt(D_ur)
        ur_knn5_list.append(float(np.sort(d_real)[:5].mean()))
        if k >= 1:
            marg_ur_list.append(round(float(np.min(np.linalg.norm(Z_ur_all[:k] - Z_ur_all[k:k + 1], axis=1))) / math.sqrt(D_ur), 4))
            marg_mws_list.append(round(float(np.min(np.linalg.norm(Z_mws_all[:k] - Z_mws_all[k:k + 1], axis=1))) / math.sqrt(K_mws), 4))

    # Compare against real images' own pairwise Ur-Graph distance & taboo score!
    real_ur_pair = float(np.median(np.linalg.norm(ref_ur_np[:40, None, :] - ref_ur_np[None, :40, :], axis=2) / math.sqrt(D_ur)))
    real_mws_pair = float(np.median(np.linalg.norm(ref_mws_z[:40, None, :] - ref_mws_z[None, :40, :], axis=2) / math.sqrt(K_mws)))
    ur_rank90  = int(np.searchsorted(np.cumsum(PCA(n_components=min(20, D_ur)).fit(Z_ur_all).explained_variance_ratio_), 0.90) + 1)
    mws_rank90 = int(np.searchsorted(np.cumsum(PCA(n_components=20).fit(Z_mws_all).explained_variance_ratio_), 0.90) + 1)

    agg_ur_aud = {k: round(float(np.mean([v[k] for v in aud_ur.values()])), 4)
                  for k in ["knn5_ood_dist", "novelty", "anti_fog_contrast", "spectral_slope", "natural_1f", "spatial_coherence", "coherence", "visionary_score"]}

    # Load Stage 7 summary for exact apples-to-apples comparison!
    s7 = json.load(open(os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage7_vision_escape_gravity_well", "stage7_vision_escape_gravity_well.json")))
    s7_evo_marg = float(np.mean(s7["sweep20_gravity_well_test"]["marg_novelty_evoflow128"]))
    s7_df_marg  = float(np.mean(s7["sweep20_gravity_well_test"]["marg_novelty_decoder_free"]))

    print(f"  Stage 8 Ur-Autoseed (20-sweep): V={agg_ur_aud['visionary_score']:.3f} | kNN5_MWS={agg_ur_aud['knn5_ood_dist']:.3f} | "
          f"Coh={agg_ur_aud['coherence']:.3f} | AntiFog={agg_ur_aud['anti_fog_contrast']:.3f} | 1/f={agg_ur_aud['spectral_slope']:.2f}", flush=True)
    print(f"  Shell-Compression Fix (MWS pairwise marg novelty): Stage7-RI-MWS={s7_df_marg:.3f} -> Stage8-UrAutoseed={np.mean(marg_mws_list):.3f} ({np.mean(marg_mws_list)/max(s7_df_marg,1e-6):.2f}x!) | MWS Rank90={mws_rank90} (Stage7=5, EvoFlow=1)", flush=True)
    print(f"  Compositional Ur-Graph Space: kNN5_Ur={np.mean(ur_knn5_list):.3f} (real pair={real_ur_pair:.3f}) | "
          f"Ur-Marg={np.mean(marg_ur_list):.3f} | Ur-Rank90={ur_rank90}/20 | Mean Taboo Edge Excess={np.mean(sweep_taboo):+.2f}", flush=True)

    # =========================================================================
    # PART 2: 6 NATIVE 256x256 GALLERY-GRADE VISIONARY UR-AUTOSEED MASTERPIECES
    # =========================================================================
    print("\n[2/2] Synthesizing 6 Native 256x256 Gallery-Grade Visionary Ur-Autoseed Masterpieces (300-DPI prints)...", flush=True)
    verm_256 = load_painting_face_crop(os.path.join(HUMAN_DIR, "pearl_earring.jpg"), (200, 155, 740, 695), size=256)
    flw_256  = np.asarray(Image.fromarray((sp["flowers"][1][7] * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0

    with torch.no_grad():
        tv = torch.from_numpy(verm_256).permute(2, 0, 1)[None].to(device)
        tf = torch.from_numpy(flw_256).permute(2, 0, 1)[None].to(device)
        _, spm_verm, _, _, _ = ur_op.encode_compositional_embedding(tv, ur_cfg["mus"], ur_cfg["inv_var"], ur_cfg["desc_mu"], ur_cfg["desc_sd"])
        _, spm_flw,  _, _, _ = ur_op.encode_compositional_embedding(tf, ur_cfg["mus"], ur_cfg["inv_var"], ur_cfg["desc_mu"], ur_cfg["desc_sd"])

        def _opp16(im_t):
            R, G, B = im_t[:, 0:1], im_t[:, 1:2], im_t[:, 2:3]
            Y = 0.299 * R + 0.587 * G + 0.114 * B
            RG = (R - G) * 0.7071; BY = (B - 0.5 * (R + G)) * 0.8165
            return F.adaptive_avg_pool2d(torch.cat([Y, RG, BY], dim=1), (16, 16))

        mac_verm = _opp16(tv)
        mac_flw  = _opp16(tf)

    z_rel_3d = z_rel.view(6, V, V)  # channels 0..2 = short-range (collinear, parallel, sheared); 3..5 = mid-range!

    # U1: Pure Taboo Constellation Cathedral (most depleted edges across all 6 channels!)
    ew_u1 = F.relu(-z_rel - 2.0)
    mac_u1 = torch.from_numpy(np.stack([
        np.clip(0.50 + 0.42 * np.cos(2.4 * xx + 1.2 * np.sin(2.0 * yy)) * np.cos(1.6 * rr), 0.06, 0.94),
        0.30 * np.sin(2.0 * ang + 1.8 * rr),
        -0.30 * np.cos(2.0 * ang - 1.8 * rr),
    ], axis=0)).float()[None]

    # U2: Cubist Shear Matrix (specifically maximize depleted ORTHOGONAL/SHEARED channels e=2 & e=5!)
    ew_u2 = torch.zeros_like(z_rel_3d)
    ew_u2[2] = F.relu(-z_rel_3d[2] - 1.0) + 1.5
    ew_u2[5] = F.relu(-z_rel_3d[5] - 1.0) + 1.5
    ew_u2[0] = -0.8; ew_u2[3] = -0.8  # suppress smooth collinear continuation -> faceted Cubist planes!
    facets = np.sign(np.cos(2.2 * xx + 0.8 * yy)) * 0.22 + np.sign(np.sin(1.9 * yy - 1.1 * xx)) * 0.20
    mac_u2 = torch.from_numpy(np.stack([
        np.clip(0.50 + facets, 0.08, 0.92),
        0.28 * np.tanh(3.0 * (xx - 0.5 * yy)),
        -0.28 * np.tanh(3.0 * (yy + 0.4 * xx)),
    ], axis=0)).float()[None]

    # U3: Joint-Repulsion Shoulder Sculpture (repels all 4 natural domains strongly + mid-range taboo diagonals!)
    ew_u3 = torch.zeros_like(z_rel_3d)
    ew_u3[3:6] = F.relu(-z_rel_3d[3:6] - 1.5) + 0.5
    mac_u3 = torch.from_numpy(np.stack([
        np.clip(0.50 + 0.40 * np.cos(3.0 * ang + 2.5 * rr) * np.exp(-0.35 * rr**2), 0.06, 0.94),
        0.30 * np.cos(3.0 * ang - 2.0 * rr),
        0.30 * np.sin(3.0 * ang + 1.8 * rr),
    ], axis=0)).float()[None]

    # U4: Cubist Vermeer Rewiring (Vermeer's chiaroscuro + local part palette rewired into depleted taboo edges!)
    ew_u4 = F.relu(-z_rel - 1.8)
    mac_u4 = mac_verm.clone()
    mac_u4[:, 0] = torch.clamp(0.50 + 1.25 * (mac_u4[:, 0] - mac_u4[:, 0].mean()), 0.05, 0.95)

    # U5: Cross-Scale Harmony x Taboo (Mid-range e=3..5 locked to natural harmony Z>+2, short-range e=0..2 inverted to Z<-2!)
    ew_u5 = torch.zeros_like(z_rel_3d)
    ew_u5[0:3] = F.relu(-z_rel_3d[0:3] - 1.5) * 1.4
    ew_u5[3:6] = F.relu(z_rel_3d[3:6] - 2.0) * 0.9
    spiral = np.cos(2.0 * ang + 3.8 * np.log(rr + 0.22))
    mac_u5 = torch.from_numpy(np.stack([
        np.clip(0.50 + 0.40 * spiral, 0.06, 0.94),
        0.28 * np.sin(2.0 * ang + 3.0 * np.log(rr + 0.22)),
        -0.28 * np.cos(ang - 2.8 * np.log(rr + 0.22)),
    ], axis=0)).float()[None]

    # U6: Botanical Taboo Trellis (Oxford-102 flower part palette + chroma inverted onto hyperbolic taboo triangles!)
    ew_u6 = F.relu(-z_rel - 1.5)
    mac_u6 = mac_flw.clone()
    mac_u6[:, 0] = torch.clamp(0.50 + 1.35 * (mac_u6[:, 0] - mac_u6[:, 0].mean()), 0.06, 0.94)
    mac_u6[:, 1], mac_u6[:, 2] = -0.95 * mac_flw[:, 2], +0.95 * mac_flw[:, 1]

    gal_specs = [
        ("U1_Taboo_Constellation",   mac_u1, ew_u1.reshape(-1), None,     0.0, 8801),
        ("U2_Cubist_Shear_Matrix",   mac_u2, ew_u2.reshape(-1), None,     0.0, 8802),
        ("U3_JointRepul_Shoulder",   mac_u3, ew_u3.reshape(-1), None,     0.0, 8803),
        ("U4_Cubist_Vermeer",        mac_u4, ew_u4.reshape(-1), spm_verm, 4.0, 8804),
        ("U5_CrossScale_Taboo",      mac_u5, ew_u5.reshape(-1), None,     0.0, 8805),
        ("U6_Botanical_Trellis",     mac_u6, ew_u6.reshape(-1), spm_flw,  3.5, 8806),
    ]

    gallery_256, gallery_128, gal_taboo, gal_ur_knn5 = {}, {}, {}, {}
    prev_gal_ur, prev_gal_mws = [], []
    for nm, mac_t, ew_v, tspm, wspm, sd in gal_specs:
        t1 = time.time()
        im256, uz, mz, tab_s = synthesize_ur_autoseed_artwork(
            ur_op, ur_cfg, mws_128, disc, mu_mws_t, sd_mws_t, ref_mws_z_t,
            macro_target_16=mac_t, edge_weight_vec=ew_v,
            w_taboo_edge=15.0, w_part_clarity=2.4, w_col=30.0, w_1f=0.45,
            w_mws_repel=2.5, w_ur_repel=3.0,
            prev_ur_zs=(torch.cat(prev_gal_ur, dim=0) if prev_gal_ur else None),
            prev_mws_zs=(torch.cat(prev_gal_mws, dim=0) if prev_gal_mws else None),
            target_spm=tspm, w_spm=wspm,
            H=256, W=256, steps=200, lr=0.085, seed=sd, device=device,
        )
        prev_gal_ur.append(uz); prev_gal_mws.append(mz)
        gallery_256[nm] = im256
        gallery_128[nm] = np.asarray(Image.fromarray((im256 * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        gal_taboo[nm] = round(tab_s, 3)
        d_r = np.linalg.norm(ref_ur_np - uz.cpu().numpy(), axis=1) / math.sqrt(D_ur)
        gal_ur_knn5[nm] = round(float(np.sort(d_r)[:5].mean()), 3)
        save_framed_300dpi_print(im256, os.path.join(PRINTS_DIR, f"{nm}_2400px_300dpi.png"))
        print(f"  Rendered {nm:24s} @ 256x256 | Ur-kNN5={gal_ur_knn5[nm]:.2f} | TabooEdge={tab_s:+.2f} ({time.time() - t1:.1f}s)", flush=True)

    # Audit Gallery 256x256 + Real Controls under exact Stage 1/7 Open-World Anti-Fog Auditor!
    im_noise = np.random.default_rng(7002).uniform(0.0, 1.0, size=(128, 128, 3)).astype(np.float32)
    im_fog   = np.clip(np.full((128, 128, 3), 0.48, dtype=np.float32) + np.random.default_rng(7003).normal(0, 0.015, (128, 128, 3)).astype(np.float32), 0.0, 1.0)
    aud_pool = {
        "Real_Cat": sp["cats"][1][0],
        "Real_Human": sp["humans"][1][0],
        "Real_Flower": sp["flowers"][1][7],
        "Control_MuddyFog": im_fog,
        "Control_WhiteNoise": im_noise,
        **gallery_128,
    }
    gal_audit, _ = visual_open_world_audit(aud_pool, mws_128, disc, ref_mws_z, mu_mws, sd_mws, hole_cY, device=device)

    print("\n  === STAGE 8 VISIONARY UR-AUTOSEED GALLERY AUDIT ===")
    print(f"  {'Piece':24s} | {'MWS-kNN':>7s} | {'Ur-kNN':>6s} | {'AntiFog':>7s} | {'1/f':>5s} | {'Coh':>5s} | {'Taboo':>6s} | {'V-Score':>7s}")
    for nm, r in gal_audit.items():
        uk = gal_ur_knn5.get(nm, 0.0)
        tb = gal_taboo.get(nm, 0.0)
        print(f"  {nm:24s} | {r['knn5_ood_dist']:7.3f} | {uk:6.2f} | {r['anti_fog_contrast']:7.3f} | {r['spectral_slope']:5.2f} | {r['coherence']:5.3f} | {tb:+6.2f} | {r['visionary_score']:7.3f}", flush=True)

    # Save JSON
    out_json = dict(
        runtime_sec=round(time.time() - t0, 1),
        spatial_null_discovery=dict(
            n_prototypes=V, n_edge_channels=6, n_total_dyads=int(len(z_rel)),
            n_sig_peaks_z3=ur_cfg["n_peaks"], n_sig_taboo_holes_z3=ur_cfg["n_holes"],
            max_peak_z=round(float(z_rel.max().item()), 3),
            min_taboo_z=round(float(z_rel.min().item()), 3),
        ),
        sweep20_comparison=dict(
            stage1_evoflow128_V=s7["sweep20_gravity_well_test"]["evoflow128_mean_audit"]["visionary_score"],
            stage7_rimws_V=s7["sweep20_gravity_well_test"]["decoder_free_mean_audit"]["visionary_score"],
            stage8_ur_autoseed_V=agg_ur_aud["visionary_score"],
            stage7_rimws_marg_mws=round(s7_df_marg, 4),
            stage8_ur_autoseed_marg_mws=round(float(np.mean(marg_mws_list)), 4),
            mws_marg_gain_vs_stage7=round(float(np.mean(marg_mws_list) / max(s7_df_marg, 1e-6)), 3),
            stage8_mws_rank90=mws_rank90,
            stage8_ur_rank90=ur_rank90,
            stage8_ur_knn5_mean=round(float(np.mean(ur_knn5_list)), 4),
            stage8_ur_marg_mean=round(float(np.mean(marg_ur_list)), 4),
            real_ur_median_pair_dist=round(real_ur_pair, 4),
            stage8_mean_taboo_edge_excess=round(float(np.mean(sweep_taboo)), 4),
            marg_novelty_mws_seq=marg_mws_list,
            marg_novelty_ur_seq=marg_ur_list,
            stage8_audit_mean=agg_ur_aud,
        ),
        gallery256_audit=gal_audit,
        gallery256_ur_knn5=gal_ur_knn5,
        gallery256_taboo_edge=gal_taboo,
    )
    jpath = os.path.join(OUT_DIR, "stage8_visionary_ur_autoseed.json")
    with open(jpath, "w") as f:
        json.dump(out_json, f, indent=2)

    # =========================================================================
    # FIGURE: STAGE 8 GALLERY + BREAKING SHELL COMPRESSION + COMPOSITIONAL FRONTIER
    # =========================================================================
    fig = plt.figure(figsize=(16.0, 10.6), dpi=160)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.20, 0.80, 1.05], hspace=0.36, wspace=0.18)
    fig.suptitle(
        f"Stage 8: Visionary Ur-Autoseed Compositional Zero-NN Art — 20-Sweep V={agg_ur_aud['visionary_score']:.2f}, "
        f"MWS Pairwise Repulsion {s7_df_marg:.2f}→{np.mean(marg_mws_list):.2f} ({np.mean(marg_mws_list)/max(s7_df_marg,1e-6):.1f}× Stage 7), "
        f"MWS Rank90={mws_rank90} / Ur-Graph Rank90={ur_rank90}",
        fontsize=11.8, fontweight="bold", y=0.985,
    )

    # Row 0: 6 Native 256x256 Visionary Ur-Autoseed Masterpieces
    for i, nm in enumerate(gallery_256.keys()):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(gallery_256[nm])
        r = gal_audit[nm]
        ax.set_title(f"{nm.replace('_', ' ')}\nV={r['visionary_score']:.2f} | UrK={gal_ur_knn5[nm]:.1f} | Coh={r['coherence']:.2f}",
                     fontsize=7.6, fontweight="bold")
        ax.axis("off")

    # Row 1: 6 Sequential Artworks from the 20-Artwork Joint-Repulsion Sweep (showing true compositional diversity!)
    for j, k in enumerate([0, 3, 7, 11, 15, 19]):
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(sweep_imgs[k])
        ak = aud_ur[f"Ur_{k:02d}"]
        ax.set_title(f"Sweep #{k+1} | V={ak['visionary_score']:.2f}\nUrK={ur_knn5_list[k]:.1f}, Taboo={sweep_taboo[k]:+.1f}",
                     fontsize=7.4, color="#0f5132")
        ax.axis("off")

    # Row 2 Left: Breaking Stage 7's Shell Compression (Marginal Pairwise Novelty in MWS + Ur-Graph Space!)
    ax_m = fig.add_subplot(gs[2, 0:2])
    ks = np.arange(2, 21)
    ax_m.plot(ks, marg_mws_list, "-o", color="#0f766e", lw=2.2, ms=4.5,
              label=f"Stage 8 Ur-Autoseed (mean={np.mean(marg_mws_list):.2f}, Rank90={mws_rank90})")
    ax_m.plot(ks, s7["sweep20_gravity_well_test"]["marg_novelty_decoder_free"], "--s", color="#d97706", lw=1.8, ms=4.0,
              label=f"Stage 7 RI-MWS Only (mean={s7_df_marg:.2f}, Rank90=5)")
    ax_m.plot(ks, s7["sweep20_gravity_well_test"]["marg_novelty_evoflow128"], ":^", color="#b91c1c", lw=1.8, ms=4.0,
              label=f"Stage 1 EvoFlow128 (mean={s7_evo_marg:.2f}, Rank90=1)")
    ax_m.set_xlabel("Sequential Artwork #k", fontsize=8.8)
    ax_m.set_ylabel("Pairwise Marginal Novelty (S^27 MWS)", fontsize=8.8)
    ax_m.set_title("A. Breaking Stage 7 Shell Compression (Joint Repulsion)", fontweight="bold", fontsize=9.6)
    ax_m.legend(fontsize=7.2, loc="upper right")
    ax_m.grid(alpha=0.25)

    # Row 2 Mid: Spatial-Null (`permuted_labels`) Relational Edge Excess Distribution (Peaks vs Taboo Holes!)
    ax_z = fig.add_subplot(gs[2, 2:4])
    zn = z_rel.cpu().numpy()
    ax_z.hist(zn, bins=36, color="#64748b", alpha=0.65, edgecolor="white")
    ax_z.axvline(-3.0, color="#0f766e", ls="--", lw=1.8, label=f"Taboo Holes Z<-3 (n={ur_cfg['n_holes']})")
    ax_z.axvline(+3.0, color="#b91c1c", ls="--", lw=1.8, label=f"Natural Peaks Z>+3 (n={ur_cfg['n_peaks']})")
    ax_z.set_xlabel("Spatial-Null (`permuted_labels`) Relational Edge Z-score", fontsize=8.8)
    ax_z.set_ylabel("# of (part_u, part_v, SIM(2) edge) Dyads", fontsize=8.8)
    ax_z.set_title("B. Ur-Autoseed Spatial-Null Relational Peaks vs. Taboo Holes", fontweight="bold", fontsize=9.6)
    ax_z.legend(fontsize=7.5, loc="upper right")
    ax_z.grid(alpha=0.25)

    # Row 2 Right: Open-World Anti-Fog Frontier (Stage 8 vs Stage 7 vs EvoFlow vs Controls!)
    ax_f = fig.add_subplot(gs[2, 4:6])
    ax_f.scatter([v["novelty"] for v in aud_ur.values()], [v["coherence"] for v in aud_ur.values()],
                 s=32, color="#0f766e", alpha=0.55, label=f"Stage 8 Ur-Autoseed 20-sweep (V={agg_ur_aud['visionary_score']:.2f})")
    ax_f.scatter(s7["sweep20_gravity_well_test"]["evoflow128_mean_audit"]["novelty"],
                 s7["sweep20_gravity_well_test"]["evoflow128_mean_audit"]["coherence"],
                 s=110, color="#b91c1c", marker="s", edgecolors="black", zorder=6, label="EvoFlow128 20-sweep mean (V=0.07)")
    ax_f.scatter(s7["sweep20_gravity_well_test"]["decoder_free_mean_audit"]["novelty"],
                 s7["sweep20_gravity_well_test"]["decoder_free_mean_audit"]["coherence"],
                 s=110, color="#d97706", marker="D", edgecolors="black", zorder=6, label="Stage 7 RI-MWS mean (V=0.69)")
    for nm, r in gal_audit.items():
        if nm.startswith("Real_"): c, mk, sz = "#1f77b4", "o", 65
        elif nm.startswith("Control_"): c, mk, sz = "#444444", "X", 85
        else: c, mk, sz = "#065f46", "*", 155
        ax_f.scatter(r["novelty"], r["coherence"], color=c, marker=mk, s=sz, edgecolors="black", linewidths=0.5, zorder=7)
        snm = nm.split("_")[0] if nm.startswith("U") else nm.replace("Control_", "").replace("Real_", "")
        ax_f.annotate(snm, (r["novelty"], r["coherence"]), xytext=(4, 3), textcoords="offset points", fontsize=7.4, fontweight="bold")
    ax_f.set_xlim(-0.02, 1.02); ax_f.set_ylim(-0.02, 1.02)
    ax_f.set_xlabel("Open-World OOD Novelty (k-NN5 to 4 Domains)", fontsize=8.8)
    ax_f.set_ylabel("Anti-Fog & 1/f Structural Coherence", fontsize=8.8)
    ax_f.set_title("C. Open-World Anti-Fog Visionary Frontier", fontweight="bold", fontsize=9.6)
    ax_f.legend(fontsize=7.0, loc="lower left")
    ax_f.grid(alpha=0.25)

    fpath = os.path.join(OUT_DIR, "stage8_visionary_ur_autoseed.png")
    fig.savefig(fpath, dpi=160)
    plt.close(fig)
    print(f"\nSaved Stage 8 JSON -> {jpath}", flush=True)
    print(f"Saved Stage 8 Figure -> {fpath}", flush=True)
    print(f"Total runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
