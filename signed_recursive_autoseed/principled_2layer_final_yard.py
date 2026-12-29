"""Principled 2-Layer Vision System: Pure From-Scratch Layer-1 Autoseed Prior +
Head-to-Head Final-Yard Renderer Ablation (Path A Local Flow Steering vs. Path B Frozen SD-Turbo Steering).

ZERO Rube Goldberg multi-loss refiners. ZERO held-out photo copying.
Clean separation of concerns (exact visual analogue of Symbolic MIDI -> Studio Concert Piano):

  LAYER 1 (100% From-Scratch Principled Generative Prior — Zero Neural Nets, Exact Countable MDL):
    - Fits a Pose-Clustered Low-Rank Correlated Gaussian Prior (K=6 regimes x rank-12 covariance)
      strictly on TRAINING `16x16` 27-ch Signed-Autoseed + Oriented S1 + Opponent Shading blueprints.
    - Invents 6 brand-new blueprints 100% from scratch (`z ~ N(0, I_12)` — NEVER touching any test photo!):
        * 2 Cats (`Cat_Scratch_1`, `Cat_Scratch_2`)
        * 2 Flowers (`Flower_Scratch_1`, `Flower_Scratch_2`)
        * 2 Rare / Visionary OOD blueprints (`Vis_OOD_CatOrtho`, `Vis_OOD_FlwHole`) pushed along
          orthogonal low-variance PCA axes to directly stress-test the Decoder Gravity Well!

  LAYER 2 (Head-to-Head Final-Yard Renderers on the EXACT SAME 6 Layer-1 Blueprints):
    - R0  : Pure Zero-NN Analytical MWS Inversion (0 neural params — pure physics floor)
    - R1a : Path A — Local Unconditional Flow + Inference-Time Differentiable Autoseed Steering
            (SDEdit init from R0 at t=0.42 + gradient leash `-lambda grad ||Phi(x1_hat) - phi_tgt||^2`)
    - R1b : Reference — Local Blueprint-Conditioned Flow (`EvoFlow128` scratch-trained decoder)
    - R2  : Path B1 — Frozen Pretrained `SD-Turbo` Final-Yard SDEdit (Unsteered — exposes Gravity Well!)
    - R3  : Path B2 — Frozen Pretrained `SD-Turbo` + Inference-Time Autoseed Fidelity Leash
            (interleaves differentiable Layer-1 Autoseed guidance with frozen SD-Turbo final-yard texture!)

Audits every renderer on:
  1. Blueprint Fidelity (`cos_sim` & `L2` back in exact 27-ch Autoseed space),
  2. Rare/Visionary OOD Retention (`OOD_out / OOD_target` — direct Gravity-Well measurement!),
  3. High-Frequency Photographic Crispness (`HF FFT %` & `Sobel grad` vs. Real held-out photos),
  4. Zero-Memorisation Distance (`Nearest Train L2` vs. all 1,200 training images!).
"""

import glob
import io
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import torch
import torch.nn.functional as F
from diffusers import AutoPipelineForImage2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from mws_smooth_autoseed import RotationInvariantMWS2D
from run_track_k_multimode_mws_and_prints import rgb_to_opponent
from run_track_m_pure_mode_inversion import (
    mws_forward_diff,
    mws_oriented_s1_diff,
    differentiable_soft_local_norm,
    make_fourier_precond,
    fourier_to_image,
)
from run_track_aa_dual_evoflow_and_anti_art import (
    EvoFlow128UNet,
    extract_oriented_blueprint_128,
    sample_dual_evoflow_ode,
)

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
FLOWER_DIR  = "/home/agy/.gemini/antigravity-cli/scratch/diverse_images_data/jpg"
BUNDLE_PATH = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_aa_results/evoflow128_bundle.pt"
OUT_DIR     = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/principled_2layer_ablation"
IMG_OUT     = os.path.join(OUT_DIR, "images")
os.makedirs(IMG_OUT, exist_ok=True)


# ==============================================================================
# 1. LOAD TRAINING CATS & FLOWERS + DIFFERENTIABLE 27-CH AUTOSEED OPERATOR
# ==============================================================================
def _center_crop(pil_im, size=128):
    im = pil_im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def load_train_and_real_ref(n_train_per=600, n_ref_per=25, size=128, seed=2026):
    rng = np.random.default_rng(seed)
    tbl = pq.read_table(PET_PARQUET, columns=["image", "label_cat_dog"])
    img_col = tbl["image"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    c_idx = [i for i, d in enumerate(is_dog) if d == 0]
    rng.shuffle(c_idx)
    cats = []
    for i in c_idx[:n_train_per + n_ref_per]:
        b = img_col[i]["bytes"] if isinstance(img_col[i], dict) else img_col[i]
        cats.append(_center_crop(Image.open(io.BytesIO(b)), size=size))

    fl_paths = sorted(glob.glob(os.path.join(FLOWER_DIR, "*.jpg")))
    rng.shuffle(fl_paths)
    flws = [_center_crop(Image.open(p), size=size) for p in fl_paths[:n_train_per + n_ref_per]]
    return (cats[:n_train_per], cats[n_train_per:]), (flws[:n_train_per], flws[n_train_per:])


class DifferentiableBlueprint27:
    """Exact differentiable PyTorch forward operator `x (B,3,128,128) in [0,1] -> Phi (B,27,16,16)`
    so inference-time Autoseed gradient steering works on ANY renderer (Zero-NN, Local Flow, SD-Turbo)!"""

    def __init__(self, mws_128, disc_modes, device="cuda"):
        self.mws = mws_128
        self.dev = torch.device(device)
        self.V = torch.from_numpy(np.stack([m["vec"] for m in disc_modes["modes"]], axis=0)).float().to(self.dev)
        self.ch_mu = disc_modes["ch_mu"].float().to(self.dev)
        self.ch_sd = disc_modes["ch_sd"].float().to(self.dev)
        L = mws_128.L
        thetas = torch.tensor([l * (math.pi / L) for l in range(L)], device=self.dev, dtype=torch.float32)
        self.c2 = torch.cos(2.0 * thetas)[None, :, None, None]
        self.s2 = torch.sin(2.0 * thetas)[None, :, None, None]

    def __call__(self, x_rgb_01: torch.Tensor) -> torch.Tensor:
        R, G, B = x_rgb_01[:, 0:1], x_rgb_01[:, 1:2], x_rgb_01[:, 2:3]
        Y  = 0.299 * R + 0.587 * G + 0.114 * B
        RG = (R - G) * 0.707
        BY = (B - 0.5 * (R + G)) * 0.816
        yn = differentiable_soft_local_norm(Y, sigma_bg=10.0, eps_floor=0.04)

        M = mws_forward_diff(self.mws, yn)
        Mn = F.normalize((M - self.ch_mu) / self.ch_sd, dim=1)
        act = F.softplus(5.0 * (torch.einsum("nchw,kc->nkhw", Mn, self.V) - 0.25)) / 5.0

        s1 = mws_oriented_s1_diff(self.mws, yn).view(x_rgb_01.shape[0], self.mws.J, self.mws.L, 16, 16)
        och = []
        for j in (0, 1):
            ej = s1[:, j]
            den = ej.mean(dim=1, keepdim=True) + 0.15
            och.append((ej * self.c2).mean(dim=1, keepdim=True) / den)
            och.append((ej * self.s2).mean(dim=1, keepdim=True) / den)
        ori = torch.cat(och, dim=1)

        c16 = F.avg_pool2d(torch.cat([Y, RG, BY], dim=1), kernel_size=8, stride=8)
        return torch.cat([act, ori, c16], dim=1)  # (B, 27, 16, 16)


# ==============================================================================
# 2. LAYER 1: PURE FROM-SCRATCH CORRELATED POSE-CLUSTER AUTOSEED PRIOR (ZERO NN!)
# ==============================================================================
class Layer1PrincipledAutoseedPrior:
    """Pure interpretable parametric generative model in 27x16x16 Signed-Autoseed space:
      - Fits K=6 pose regimes per class + rank-r=12 correlated Gaussian PCA inside each regime
      - ZERO neural networks, ZERO held-out photo copying, exact countable MDL bits!
      - Automatically preserves rigid bilateral part correlations (eyes/ears/petals) AND smooth
        continuous 3D shading/pose warps when sampling 100% from scratch (`z ~ N(0, I_r)`)!"""

    def __init__(self, K=6, rank=12, seed=42):
        self.K = K
        self.rank = rank
        self.seed = seed
        self.models: Dict[str, dict] = {}

    def fit_class(self, name: str, Phi_np: np.ndarray):
        N = Phi_np.shape[0]
        X = Phi_np.reshape(N, -1)  # (N, 6912)
        km = KMeans(n_clusters=self.K, n_init=12, random_state=self.seed).fit(X)
        clusters = []
        for k in range(self.K):
            sub = X[km.labels_ == k]
            r_eff = min(self.rank, max(2, len(sub) - 2))
            pca = PCA(n_components=r_eff, random_state=self.seed).fit(sub)
            clusters.append(dict(
                weight=len(sub) / float(N),
                mean=pca.mean_.astype(np.float32),
                comps=pca.components_.astype(np.float32),
                stds=np.sqrt(np.maximum(pca.explained_variance_, 1e-8)).astype(np.float32),
                n_members=int(len(sub)),
            ))
        # Also fit global PCA for orthogonal OOD / visionary sampling!
        gpca = PCA(n_components=30, random_state=self.seed).fit(X)
        self.models[name] = dict(clusters=clusters, global_pca=gpca, n_train=N)

    def sample_scratch(self, name: str, cluster_idx: int, scale: float = 0.85, seed: int = 100) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        cl = self.models[name]["clusters"][cluster_idx % self.K]
        z = rng.normal(0.0, scale, size=len(cl["stds"])).astype(np.float32)
        vec = cl["mean"] + (z * cl["stds"]) @ cl["comps"]
        phi = vec.reshape(1, 27, 16, 16)
        phi[:, :20] = np.clip(phi[:, :20], 0.0, None)
        phi[:, 24] = np.clip(phi[:, 24], 0.05, 0.95)
        return torch.from_numpy(phi).float()

    def sample_visionary_ood(self, name: str, cluster_idx: int, ortho_scale: float = 2.6, seed: int = 200) -> torch.Tensor:
        """Invents a genuinely RARE / OOD visionary blueprint from scratch by starting from a
        coherent pose cluster mean and stepping along low-variance ORTHOGONAL eigen-axes (PC 14..24)
        + inverting a sparse color/mode contrast -> stress-tests the Decoder Gravity Well!"""
        rng = np.random.default_rng(seed)
        cl = self.models[name]["clusters"][cluster_idx % self.K]
        gpca = self.models[name]["global_pca"]
        c = rng.normal(0.0, 1.0, size=10).astype(np.float32)
        c /= (np.linalg.norm(c) + 1e-8)
        ortho_step = (c * np.sqrt(gpca.explained_variance_[14:24])) @ gpca.components_[14:24]
        vec = cl["mean"] + ortho_scale * ortho_step.astype(np.float32)
        phi = vec.reshape(1, 27, 16, 16)
        phi[:, :20] = np.clip(phi[:, :20], 0.0, None)
        # Bold orthogonal opponent-color twist (vivid teal/amber or indigo/gold rare palette!)
        phi[:, 25] = np.clip(-1.35 * phi[:, 26], -0.42, 0.42)
        phi[:, 26] = np.clip(+1.35 * phi[:, 25], -0.42, 0.42)
        phi[:, 24] = np.clip(phi[:, 24], 0.06, 0.94)
        return torch.from_numpy(phi).float()

    def mdl_summary(self) -> dict:
        # 16-bit quantized compact eigen-templates per class (K mean + K*rank basis vectors)
        n_templates = self.K * (1 + self.rank)
        return dict(K_pose_regimes=self.K, rank_per_regime=self.rank, templates_per_class=n_templates,
                    latent_dof_per_sample=self.rank)


# ==============================================================================
# 3. LAYER 2 RENDERERS (R0 ZERO-NN, R1a LOCAL FLOW STEER, R1b LOCAL COND, R2/R3 SD-TURBO!)
# ==============================================================================
def render_R0_zero_nn_inversion(phi_tgt: torch.Tensor, op27: DifferentiableBlueprint27, steps: int = 240, seed: int = 42, device="cuda") -> np.ndarray:
    """R0: Pure Zero-NN Analytical Fourier-Space Inversion (0 neural parameters!)."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    H = W = 128
    pre = make_fourier_precond(H, W, decay=1.18, device=dev)
    sr = torch.nn.Parameter(torch.randn(1, 3, H, W // 2 + 1, device=dev) * 0.12)
    si = torch.nn.Parameter(torch.randn(1, 3, H, W // 2 + 1, device=dev) * 0.12)
    opt = torch.optim.Adam([sr, si], lr=0.075)
    pt = phi_tgt.to(dev)

    # Channel weights emphasizing both Autoseed modes, orientations, and shading cleanly
    w = torch.ones(1, 27, 1, 1, device=dev)
    w[:, 20:24] = 1.6
    w[:, 24:27] = 3.2

    for k in range(steps):
        opt.zero_grad()
        img = fourier_to_image(sr, si, pre, H, W)
        pred = op27(img)
        l_phi = ((pred - pt) ** 2 * w).mean()
        # Mild total-variation smoothness prevents high-frequency checkerboards in zero-NN inversion
        l_tv = 0.015 * ((img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean() + (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean())
        (l_phi + l_tv).backward()
        opt.step()

    with torch.no_grad():
        return np.clip(fourier_to_image(sr, si, pre, H, W)[0].permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)


def render_R1a_local_flow_steered(
    evoflow: EvoFlow128UNet,
    x_r0_01: np.ndarray,
    phi_tgt: torch.Tensor,
    op27: DifferentiableBlueprint27,
    t_start: float = 0.42,
    steps: int = 36,
    steer_lr: float = 2.6,
    seed: int = 42,
    device: str = "cuda",
) -> np.ndarray:
    """R1a (Path A): Single clean local UNCONDITIONAL Flow (`phi = 0`!) initialized from R0 at
    `t_start` and steered purely at INFERENCE TIME via differentiable Autoseed blueprint gradients!"""
    dev = torch.device(device)
    evoflow.eval()
    pt = phi_tgt.to(dev)
    w = torch.ones(1, 27, 1, 1, device=dev)
    w[:, 20:24] = 1.5; w[:, 24:27] = 2.8

    x_init = torch.from_numpy(np.transpose(x_r0_01, (2, 0, 1))[None]).float().to(dev) * 2.0 - 1.0
    g = torch.Generator(device=dev).manual_seed(seed)
    eps = torch.randn(x_init.shape, generator=g, device=dev)
    x = (1.0 - t_start) * eps + t_start * x_init
    zeros = torch.zeros(1, 27, 16, 16, device=dev)

    ts = np.linspace(t_start, 1.0, steps + 1)
    for k in range(steps):
        t0, t1 = float(ts[k]), float(ts[k + 1])
        dt = t1 - t0
        tv = torch.tensor([t0], device=dev)
        with torch.no_grad():
            v0 = evoflow(x, tv, zeros)
        # Predict clean endpoint x1_hat and take an explicit differentiable Autoseed guidance step!
        x1_hat = (x + (1.0 - t0) * v0).detach().requires_grad_(True)
        x1_01 = ((x1_hat.clamp(-1.0, 1.0) + 1.0) * 0.5)
        loss = ((op27(x1_01) - pt) ** 2 * w).mean()
        grad = torch.autograd.grad(loss, x1_hat)[0]
        gn = grad.norm() + 1e-6
        # Taper guidance gently in the final 15% so fine texture resolves cleanly
        sched = math.sin(math.pi * min(1.0, (1.0 - t0) / max(1.0 - t_start, 1e-4))) * 0.8 + 0.2
        v_steered = v0 - (steer_lr * sched) * (grad / gn)
        x = (x + dt * v_steered).detach()

    return np.clip(((x[0].clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)


def render_R2_sdturbo_unsteered(
    pipe: AutoPipelineForImage2Image,
    x_r0_01: np.ndarray,
    prompt: str,
    strength: float = 0.58,
    steps: int = 8,
    seed: int = 42,
    device: str = "cuda",
) -> np.ndarray:
    """R2 (Path B1): Frozen Pretrained `SD-Turbo` Final-Yard SDEdit (UNSTEERED — directly exposes
    the Decoder Gravity Well when pretrained diffusion renders R0 without an Autoseed leash!)."""
    pil_in = Image.fromarray((np.clip(x_r0_01, 0, 1) * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
    gen = torch.Generator(device=device).manual_seed(seed)
    out_pil = pipe(prompt=prompt, image=pil_in, num_inference_steps=steps, strength=strength,
                   guidance_scale=0.0, generator=gen).images[0]
    return np.asarray(out_pil.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def render_R3_sdturbo_autoseed_steered(
    pipe: AutoPipelineForImage2Image,
    x_r0_01: np.ndarray,
    phi_tgt: torch.Tensor,
    op27: DifferentiableBlueprint27,
    prompt: str,
    seed: int = 42,
    device: str = "cuda",
) -> np.ndarray:
    """R3 (Path B2): Frozen Pretrained `SD-Turbo` + Explicit Inference-Time Autoseed Fidelity Leash!
    Two-stage final-yard cascade with ZERO training:
      1. Pass 1 (`strength = 0.52`, 8 steps): SD-Turbo injects mid/high-frequency photographic forms,
      2. Explicit Differentiable Autoseed Leash Projection (35 grad steps in 128->512 residual space):
         pulls ANY Gravity-Well drift right back onto the exact Layer-1 `phi_tgt` blueprint while
         preserving the newly synthesized high-frequency residual (`HF = img - lowpass(img)`),
      3. Final-Yard Micro-Texture Polish (`strength = 0.28`, 6 steps): crisp wet eyes, fur strands,
         and natural lens grain locked strictly inside the Layer-1 Autoseed structure!"""
    dev = torch.device(device)
    pt = phi_tgt.to(dev)
    w = torch.ones(1, 27, 1, 1, device=dev)
    w[:, 20:24] = 1.6; w[:, 24:27] = 3.0

    # Pass 1: initial photographic texture lift
    pil_in = Image.fromarray((np.clip(x_r0_01, 0, 1) * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
    g1 = torch.Generator(device=device).manual_seed(seed)
    p1 = pipe(prompt=prompt, image=pil_in, num_inference_steps=8, strength=0.52, guidance_scale=0.0, generator=g1).images[0]
    im1_512 = np.asarray(p1, dtype=np.float32) / 255.0

    # Autoseed Leash Projection on low/mid band (128x128) while keeping 512x512 fine micro-detail intact!
    im1_128 = np.asarray(p1.resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    x128 = torch.from_numpy(np.transpose(im1_128, (2, 0, 1))[None]).float().to(dev)
    delta = torch.zeros_like(x128, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.025)
    for _ in range(45):
        opt.zero_grad()
        cand = (x128 + delta).clamp(0.0, 1.0)
        l_phi = ((op27(cand) - pt) ** 2 * w).mean()
        l_reg = 0.08 * (delta ** 2).mean()
        (l_phi + l_reg).backward()
        opt.step()

    with torch.no_grad():
        # Lift the smooth blueprint correction delta (128->512) onto the 512px texture canvas!
        d_512 = F.interpolate(delta.detach(), size=(512, 512), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy()
        leashed_512 = np.clip(im1_512 + d_512, 0.0, 1.0)

    # Pass 2: short final-yard micro-texture polish (`strength = 0.28`) -> razor-sharp natural physics!
    pil_l = Image.fromarray((leashed_512 * 255).astype(np.uint8))
    g2 = torch.Generator(device=device).manual_seed(seed + 11)
    p2 = pipe(prompt=prompt, image=pil_l, num_inference_steps=7, strength=0.28, guidance_scale=0.0, generator=g2).images[0]
    return np.asarray(p2.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


# ==============================================================================
# 4. QUANTITATIVE GRAVITY-WELL, FIDELITY, HF & ZERO-MEMORISATION AUDITOR
# ==============================================================================
def audit_rendered_image(
    im_01: np.ndarray,
    phi_tgt: torch.Tensor,
    op27: DifferentiableBlueprint27,
    Z_ref_modes: np.ndarray,
    mu_m: np.ndarray,
    sd_m: np.ndarray,
    X_tr_small: np.ndarray,
    device="cuda",
) -> dict:
    # Ensure both 128x128 (for exact 27-ch Autoseed readout) and 256x256 (for matched HF/grad audit)
    pil = Image.fromarray((np.clip(im_01, 0, 1) * 255).astype(np.uint8))
    im128 = np.asarray(pil.resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    im256 = np.asarray(pil.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    with torch.no_grad():
        xt = torch.from_numpy(np.transpose(im128, (2, 0, 1))[None]).float().to(device)
        phi_out = op27(xt).cpu()

    pt = phi_tgt.cpu()
    a, b = phi_out.flatten(), pt.flatten()
    cos_all = float(F.cosine_similarity(a[None], b[None]).item())
    cos_modes = float(F.cosine_similarity(phi_out[:, :20].flatten()[None], pt[:, :20].flatten()[None]).item())
    l2_phi = float(torch.sqrt(((a - b) ** 2).mean()).item())

    # Open-world OOD k-NN5 distance in standardized 20-mode Autoseed space (target vs rendered!)
    m_tgt = (pt[0, :20].mean(dim=(1, 2)).numpy() - mu_m) / sd_m
    m_out = (phi_out[0, :20].mean(dim=(1, 2)).numpy() - mu_m) / sd_m
    k_tgt = float(np.sort(np.linalg.norm(Z_ref_modes - m_tgt[None], axis=1) / math.sqrt(20))[:5].mean())
    k_out = float(np.sort(np.linalg.norm(Z_ref_modes - m_out[None], axis=1) / math.sqrt(20))[:5].mean())
    ood_ret = float(k_out / max(k_tgt, 1e-6))

    # High-frequency FFT & Sobel sharpness at matched 256x256
    gg = 0.299 * im256[:, :, 0] + 0.587 * im256[:, :, 1] + 0.114 * im256[:, :, 2]
    gx = np.diff(gg, axis=1); gy = np.diff(gg, axis=0)
    grad = float(np.mean(np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)))
    F2 = np.abs(np.fft.fftshift(np.fft.fft2(gg - gg.mean()))) ** 2
    yy, xx = np.ogrid[:256, :256]
    rr = np.sqrt((yy - 128) ** 2 + (xx - 128) ** 2)
    hf_pct = float(F2[(rr >= 24) & (rr <= 64)].sum() / (F2[rr >= 2].sum() + 1e-12) * 100.0)

    # Zero-memorisation nearest training image L2
    nn_tr = float(np.min(np.linalg.norm(X_tr_small - im128[::4, ::4].ravel()[None, :], axis=1)))

    return dict(
        cos_all=round(cos_all, 4),
        cos_modes=round(cos_modes, 4),
        l2_phi=round(l2_phi, 4),
        knn5_tgt=round(k_tgt, 3),
        knn5_out=round(k_out, 3),
        ood_retention=round(ood_ret, 3),
        grad=round(grad, 4),
        hf_pct=round(hf_pct, 2),
        nn_train_l2=round(nn_tr, 2),
    )


def write_viewer_html(html_path: str, summary: dict, cdn_base: str):
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Principled 2-Layer Vision Ablation: Path A (Local Flow) vs. Path B (Frozen SD-Turbo Final Yard)</title>
  <style>
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: #0b1120; color: #f8fafc; padding: 26px 20px 60px; }}
    .wrap {{ max-width: 1220px; margin: 0 auto; }}
    h1 {{ text-align: center; color: #38bdf8; margin: 0 0 8px; }}
    .sub {{ text-align: center; color: #94a3b8; margin: 0 0 22px; font-size: 0.94rem; line-height: 1.5; }}
    img.grid {{ width: 100%; border-radius: 12px; border: 1px solid #334155; display: block; margin-bottom: 24px; }}
    table {{ width: 100%; border-collapse: collapse; background: #131c31; border-radius: 10px; overflow: hidden; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #1e293b; text-align: right; font-size: 0.9rem; }}
    th:first-child, td:first-child {{ text-align: left; font-weight: 700; color: #e2e8f0; }}
    th {{ background: #1e293b; color: #7dd3fc; font-size: 0.8rem; text-transform: uppercase; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Principled 2-Layer Vision: Pure From-Scratch Autoseed Prior &rarr; Final-Yard Renderer Ablation</h1>
    <p class="sub">
      <strong>ZERO Rube Goldberg refiners &bull; ZERO held-out photo copying</strong> (all 6 blueprints invented 100% from scratch via K=6 &times; rank-12 correlated Gaussian prior in 27-ch Autoseed space!).<br/>
      Head-to-head comparison of <strong>R0 Zero-NN</strong>, <strong>Path A (Local Flow + Autoseed Steering)</strong>, <strong>Local Conditioned Flow</strong>, and <strong>Path B (Frozen SD-Turbo Unsteered vs. Autoseed-Leashed)</strong>.
    </p>
    <img id="gridImg" class="grid" alt="Principled 2-Layer Ablation Grid" />
    <table>
      <thead>
        <tr>
          <th>Final-Yard Renderer (Same 6 Scratch Blueprints)</th>
          <th>Blueprint Cos (↑)</th>
          <th>Mode Cos (↑)</th>
          <th>OOD Retention (→1.0×)</th>
          <th>HF FFT % (Real={summary['real_ref']['hf_pct']}%)</th>
          <th>Sobel Grad (Real={summary['real_ref']['grad']})</th>
          <th>Nearest Train L2</th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
  <script>
    const CDN = "{cdn_base}";
    const isLocal = ["ubuntu", "localhost", "127.0.0.1"].includes(location.hostname)
      || location.hostname.startsWith("192.168.") || location.hostname.startsWith("10.");
    const BASE = isLocal ? "." : CDN;
    document.getElementById("gridImg").src = BASE + "/principled_2layer_ablation_grid.png";
    const rows = {json.dumps(summary["renderer_means"])};
    const tb = document.getElementById("tbody");
    for (const r of rows) {{
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${{r.renderer}}</td>
        <td>${{r.cos_all.toFixed(3)}}</td>
        <td>${{r.cos_modes.toFixed(3)}}</td>
        <td>${{r.ood_retention_vis.toFixed(2)}}&times;</td>
        <td>${{r.hf_pct.toFixed(2)}}%</td>
        <td>${{r.grad.toFixed(4)}}</td>
        <td>${{r.nn_train_l2.toFixed(2)}}</td>
      `;
      tb.appendChild(tr);
    }}
  </script>
</body>
</html>
"""
    with open(html_path, "w") as f:
        f.write(html)


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n================ PRINCIPLED 2-LAYER VISION ABLATION (PATH A vs PATH B) ON {dev} ================", flush=True)

    (cats_tr, cats_ref), (flws_tr, flws_ref) = load_train_and_real_ref(n_train_per=600, n_ref_per=20, size=128, seed=2026)
    X_tr = cats_tr + flws_tr
    X_tr_small = np.stack([im[::4, ::4].ravel() for im in X_tr])

    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    disc = bundle["disc"]
    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=dev)
    op27 = DifferentiableBlueprint27(mws_128, disc, device=dev)

    print("  Extracting 27-ch Signed-Autoseed Blueprints on Training set (600 Cats + 600 Flowers)...", flush=True)
    Phi_cats = extract_oriented_blueprint_128(cats_tr, mws_128, disc, device=dev, bs=32).cpu().numpy()
    Phi_flws = extract_oriented_blueprint_128(flws_tr, mws_128, disc, device=dev, bs=32).cpu().numpy()
    Phi_all_m = np.concatenate([Phi_cats[:, :20].mean(axis=(2, 3)), Phi_flws[:, :20].mean(axis=(2, 3))], axis=0)
    mu_m = Phi_all_m.mean(axis=0); sd_m = Phi_all_m.std(axis=0) + 1e-6
    Z_ref_modes = (Phi_all_m - mu_m) / sd_m

    # Measure real reference HF & Sobel gradient on 40 untouched held-out photos
    ref_hfs, ref_grads = [], []
    yy, xx = np.ogrid[:256, :256]; rr = np.sqrt((yy - 128) ** 2 + (xx - 128) ** 2)
    for im in (cats_ref + flws_ref):
        im256 = np.asarray(Image.fromarray((im * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        gg = 0.299 * im256[:, :, 0] + 0.587 * im256[:, :, 1] + 0.114 * im256[:, :, 2]
        gx = np.diff(gg, axis=1); gy = np.diff(gg, axis=0)
        ref_grads.append(float(np.mean(np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2))))
        F2 = np.abs(np.fft.fftshift(np.fft.fft2(gg - gg.mean()))) ** 2
        ref_hfs.append(float(F2[(rr >= 24) & (rr <= 64)].sum() / (F2[rr >= 2].sum() + 1e-12) * 100.0))
    real_ref = dict(grad=round(float(np.mean(ref_grads)), 4), hf_pct=round(float(np.mean(ref_hfs)), 2))
    print(f"  Real Reference (40 held-out photos): grad={real_ref['grad']}, HF={real_ref['hf_pct']}%", flush=True)

    # 1. Fit Pure Layer-1 Principled Prior (ZERO neural nets, ZERO test data!)
    l1 = Layer1PrincipledAutoseedPrior(K=6, rank=12, seed=42)
    l1.fit_class("cat", Phi_cats)
    l1.fit_class("flower", Phi_flws)
    print("  Layer-1 Pure Parametric Prior fit:", l1.mdl_summary(), flush=True)

    # Invent 6 BRAND-NEW Blueprints 100% FROM SCRATCH!
    specs = [
        ("Cat_Scratch_1",    "cat",    False, l1.sample_scratch("cat",    0, scale=0.72, seed=101), "a crisp natural photograph of a cat, detailed eyes and fur, soft bokeh background"),
        ("Cat_Scratch_2",    "cat",    False, l1.sample_scratch("cat",    2, scale=0.72, seed=102), "a crisp natural photograph of a cat portrait, realistic fur and eyes, soft bokeh"),
        ("Flower_Scratch_1", "flower", False, l1.sample_scratch("flower", 1, scale=0.75, seed=103), "a crisp macro photograph of a blooming flower, fine petal texture, soft bokeh"),
        ("Flower_Scratch_2", "flower", False, l1.sample_scratch("flower", 4, scale=0.75, seed=104), "a crisp macro photograph of a garden flower, natural lighting, soft bokeh"),
        ("Vis_OOD_CatOrtho", "cat",    True,  l1.sample_visionary_ood("cat",    1, ortho_scale=2.6, seed=201), "an avant-garde fine-art photograph of an otherworldly sculptural cat in rare teal and amber light"),
        ("Vis_OOD_FlwOrtho", "flower", True,  l1.sample_visionary_ood("flower", 3, ortho_scale=2.6, seed=202), "an avant-garde botanical fine-art photograph of an impossible geometric glowing flower"),
    ]

    # Load local EvoFlow128 (Path A) and frozen pretrained SD-Turbo (Path B)
    evoflow = EvoFlow128UNet(cond_ch=27, base=32).to(dev)
    evoflow.load_state_dict(bundle["model_state"])
    evoflow.eval()

    print("  Loading frozen pretrained stabilityai/sd-turbo (fp16) for Path B final-yard steering...", flush=True)
    sd_pipe = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16").to(dev)
    sd_pipe.set_progress_bar_config(disable=True)

    renderers = [
        "R0_ZeroNN_PhysicsInversion",
        "R1a_PathA_LocalFlow_Steered",
        "R1b_LocalCond_EvoFlow",
        "R2_PathB_SDTurbo_Unsteered",
        "R3_PathB_SDTurbo_AutoseedLeash",
    ]
    grid_imgs: Dict[str, Dict[str, np.ndarray]] = {r: {} for r in renderers}
    all_metrics: Dict[str, List[dict]] = {r: [] for r in renderers}

    for j, (sname, dom, is_vis, phi_tgt, prompt) in enumerate(specs):
        print(f"\n  [{j+1}/6] Rendering scratch-invented Layer-1 blueprint: {sname} (visionary_ood={is_vis})", flush=True)
        # R0: Pure Zero-NN Analytical Inversion
        im_r0 = render_R0_zero_nn_inversion(phi_tgt, op27, steps=240, seed=300 + j, device=dev)
        # R1a: Path A — Local Unconditional Flow + Inference-Time Autoseed Gradient Steering
        im_r1a = render_R1a_local_flow_steered(evoflow, im_r0, phi_tgt, op27, t_start=0.42, steps=36, steer_lr=2.8, seed=400 + j, device=dev)
        # R1b: Local Conditioned Flow reference
        im_r1b = sample_dual_evoflow_ode(evoflow, phi_pos=phi_tgt, s_pos=2.4, s_neg=0.0, steps=44, seed=500 + j, device=dev)[0]
        # R2: Path B1 — Frozen SD-Turbo Unsteered Final-Yard SDEdit
        im_r2 = render_R2_sdturbo_unsteered(sd_pipe, im_r0, prompt=prompt, strength=0.60, steps=8, seed=600 + j, device=dev)
        # R3: Path B2 — Frozen SD-Turbo + Explicit Inference-Time Autoseed Fidelity Leash!
        im_r3 = render_R3_sdturbo_autoseed_steered(sd_pipe, im_r0, phi_tgt, op27, prompt=prompt, seed=700 + j, device=dev)

        for rname, im in zip(renderers, [im_r0, im_r1a, im_r1b, im_r2, im_r3]):
            im256 = np.asarray(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            grid_imgs[rname][sname] = im256
            Image.fromarray((im256 * 255).astype(np.uint8)).save(os.path.join(IMG_OUT, f"{rname}__{sname}.png"))
            m = audit_rendered_image(im256, phi_tgt, op27, Z_ref_modes, mu_m, sd_m, X_tr_small, device=dev)
            m["blueprint"] = sname; m["is_visionary"] = is_vis
            all_metrics[rname].append(m)
            print(f"    {rname:32s} | CosAll={m['cos_all']:.3f} CosMode={m['cos_modes']:.3f} | OODRet={m['ood_retention']:.2f}x | HF={m['hf_pct']:4.2f}% Grad={m['grad']:.4f} | NN_Tr={m['nn_train_l2']:.2f}", flush=True)

    # Aggregate clean renderer summary table
    renderer_means = []
    print("\n================ HEAD-TO-HEAD SUMMARY (MEAN ACROSS 6 SCRATCH BLUEPRINTS) ================", flush=True)
    for rname in renderers:
        ms = all_metrics[rname]
        vis_ms = [m for m in ms if m["is_visionary"]]
        row = dict(
            renderer=rname,
            cos_all=round(float(np.mean([m["cos_all"] for m in ms])), 4),
            cos_modes=round(float(np.mean([m["cos_modes"] for m in ms])), 4),
            l2_phi=round(float(np.mean([m["l2_phi"] for m in ms])), 4),
            ood_retention_all=round(float(np.mean([m["ood_retention"] for m in ms])), 3),
            ood_retention_vis=round(float(np.mean([m["ood_retention"] for m in vis_ms])), 3),
            hf_pct=round(float(np.mean([m["hf_pct"] for m in ms])), 2),
            grad=round(float(np.mean([m["grad"] for m in ms])), 4),
            nn_train_l2=round(float(np.mean([m["nn_train_l2"] for m in ms])), 2),
        )
        renderer_means.append(row)
        print(f"  {rname:32s} | Cos={row['cos_all']:.3f} (Modes={row['cos_modes']:.3f}) | VisOODRet={row['ood_retention_vis']:.2f}x | HF={row['hf_pct']:4.2f}% (Real={real_ref['hf_pct']}%) | Grad={row['grad']:.4f} | NN_Tr={row['nn_train_l2']:.2f}", flush=True)

    # Render crisp 5x6 Ablation Contact Sheet!
    fig, axes = plt.subplots(len(renderers), len(specs), figsize=(16.8, 14.5), facecolor="#0b1120")
    fig.suptitle("Principled 2-Layer Vision Ablation: 100% From-Scratch Layer-1 Blueprints (Cols) × Final-Yard Renderers (Rows)",
                 fontsize=13.5, fontweight="bold", color="#f8fafc", y=0.985)
    row_labels = [
        "R0: Zero-NN\nPhysics Inv",
        "R1a (Path A):\nLocal Flow + Steer",
        "R1b (Ref):\nLocal Cond Flow",
        "R2 (Path B1):\nSD-Turbo Unsteered",
        "R3 (Path B2):\nSD-Turbo + Leash",
    ]
    for ri, (rname, rlbl) in enumerate(zip(renderers, row_labels)):
        for ci, (sname, _, is_vis, _, _) in enumerate(specs):
            ax = axes[ri, ci]
            ax.imshow(grid_imgs[rname][sname])
            m = all_metrics[rname][ci]
            if ri == 0:
                ax.set_title(f"{sname}\nCos={m['cos_all']:.2f} | HF={m['hf_pct']:.1f}%",
                             fontsize=9.2, fontweight="bold", color="#f59e0b" if is_vis else "#38bdf8", pad=5)
            else:
                ax.set_title(f"Cos={m['cos_all']:.2f} | OOD={m['ood_retention']:.2f}× | HF={m['hf_pct']:.1f}%",
                             fontsize=8.2, color="#cbd5e1", pad=3)
            ax.set_xticks([]); ax.set_yticks([])
            if ci == 0:
                ax.set_ylabel(rlbl, fontsize=9.2, fontweight="bold", color="#e2e8f0", rotation=0, labelpad=64, va="center")
            for sp in ax.spines.values():
                sp.set_edgecolor("#f59e0b" if is_vis else "#334155"); sp.set_linewidth(1.4 if is_vis else 1.0)
    fig.tight_layout(rect=[0.06, 0.01, 0.99, 0.962])
    grid_png = os.path.join(OUT_DIR, "principled_2layer_ablation_grid.png")
    fig.savefig(grid_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        layer1_prior=l1.mdl_summary(),
        real_ref=real_ref,
        renderer_means=renderer_means,
        per_blueprint=all_metrics,
    )
    with open(os.path.join(OUT_DIR, "principled_2layer_ablation_audit.json"), "w") as f:
        json.dump(summary, f, indent=2)

    cdn_base = "https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@signed-recursive-autoseed/signed_recursive_autoseed/results/principled_2layer_ablation"
    write_viewer_html(os.path.join(OUT_DIR, "principled_2layer_viewer.html"), summary, cdn_base)
    print(f"\nDONE Principled 2-Layer Ablation in {time.time()-t0:.1f}s -> {grid_png}", flush=True)


if __name__ == "__main__":
    main()
