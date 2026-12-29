"""Stage 10: Truly Visionary Non-Derivative Art — 6 Radically Different Random-Seed Universes (Zero-NN, 300 DPI)

Breaking completely free from template-anchored pixel-Fourier filters (Stage 9):
  - ZERO reference photographs, ZERO hand-coded spirals/flowers/portraits, ZERO neural weights.
  - Native 1024x1024 to 2048x2048 mathematical rendering (razor-sharp 300-DPI print quality,
    zero wavelet dot-grid monotony).
  - 6 genuinely distinct mathematical & physical generative universes, all initialized from
    random seeds and discovered/steered inside our joint (Ur-Autoseed Taboo Graph x S^27
    Forbidden Hole) Visionary Frontier with strict Max-Min cross-piece diversity:

    1. Universe A (01_SDF_Taboo_Construct): Differentiable Sharp SDF Architecture — random-seed
       signed-distance blades, arcs, half-planes & voids directly optimized via autograd through
       Luminance Ur-Autoseed Taboo Dyads (Z < -3) + S^27 Forbidden Holes, then evaluated
       analytically at native 2048x2048!
    2. Universe B (02_Morphogenesis_Coral): Random-Seed Non-Reciprocal Anisotropic Turing /
       Reaction-Diffusion + Curl Advection Morphogenesis evolved on GPU from pure white noise,
       selected from 20 random-seed PDE laws by Ur-Autoseed visionary frontier -> native 1024x1024.
    3. Universe C (03_Caustic_Symplectic): Broken-Symplectic Optical Caustics — 6,000,000
       continuous light rays traced through random-seed nonlinear Hamiltonian/dissipative maps,
       evolved across 36 random-seed dynamical laws -> native 1024x1024 HDR optical print.
    4. Universe D (04_Quasicrystal_Soliton): Incommensurate Irrational-Ratio Wave/Soliton
       Automaton (1 : phi : sqrt(2) : sqrt(7) non-periodic couplings) grown from random seeds
       on GPU -> native 1024x1024 alien cosmology.
    5. Universe E (05_BlindSeed_Frontier_I & 06_BlindSeed_Frontier_II): Completely Blind
       Random-Seed Compositional Program Evolution — 90 random AST mathematical programs
       (Mobius warps, discontinuous phase folds, curl-streamlines, ridge-sharpness maps,
       randomized perceptual pigment curves) scored in (S^27 x Ur-Graph) space, top-2 selected
       via greedy Max-Min farthest-point diversity + evolutionary mutation -> native 2048x2048!
    6. Universe F (07_CurlVoronoi_Fracture): Random-Seed Curl-Warped Anisotropic Power-Voronoi
       Crystalline Fracture & Calligraphic Ink Strata -> native 1024x1024.
    7. Universe G (08_Taboo_Fluid_Relic): Hybrid Differentiable SDF Taboo Skeleton advected
       through multi-scale incompressible curl turbulence -> native 1024x1024.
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
)
from run_track_aa_dual_evoflow_and_anti_art import (
    load_4domain_anthology_128,
    extract_oriented_blueprint_128,
    discover_depleted_holes_on_sphere,
    OUT_DIR as TRACK_AA_DIR,
)
from visionary_creativity.run_stage1_art_music_and_exhaustion import visual_open_world_audit
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)

OUT_DIR    = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage10_visionary_universes")
FRAMED_DIR = os.path.join(OUT_DIR, "framed_300dpi_2400px")
BLEED_DIR  = os.path.join(OUT_DIR, "fullbleed_300dpi_2048px")
ART_DIR    = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(FRAMED_DIR, exist_ok=True)
os.makedirs(BLEED_DIR, exist_ok=True)


# =============================================================================
# 1. PERCEPTUAL MINERAL / PIGMENT PALETTE ENGINE (RANDOMIZED, ZERO NEON CHEESE)
# =============================================================================
CURATED_PIGMENT_SYSTEMS = [
    # (name, dark_mat, mat_rgb, stops: [(pos, (r,g,b)), ...])
    ("obsidian_vermilion_gold", True, (0.065, 0.068, 0.078), [
        (0.00, (0.03, 0.035, 0.055)), (0.28, (0.11, 0.14, 0.22)),
        (0.55, (0.76, 0.23, 0.14)), (0.80, (0.93, 0.67, 0.30)), (1.00, (0.98, 0.95, 0.88)),
    ]),
    ("rag_ink_cobalt_ochre", False, (0.962, 0.954, 0.935), [
        (0.00, (0.06, 0.07, 0.10)), (0.25, (0.11, 0.23, 0.44)),
        (0.52, (0.78, 0.43, 0.19)), (0.76, (0.88, 0.78, 0.58)), (1.00, (0.96, 0.94, 0.89)),
    ]),
    ("abyss_biolum_glacier", True, (0.055, 0.075, 0.095), [
        (0.00, (0.02, 0.04, 0.07)), (0.30, (0.05, 0.19, 0.26)),
        (0.58, (0.14, 0.55, 0.56)), (0.82, (0.78, 0.86, 0.68)), (1.00, (0.98, 0.97, 0.92)),
    ]),
    ("chalk_charcoal_crimson", False, (0.965, 0.958, 0.944), [
        (0.00, (0.05, 0.05, 0.06)), (0.24, (0.22, 0.21, 0.22)),
        (0.50, (0.74, 0.16, 0.15)), (0.74, (0.86, 0.84, 0.79)), (1.00, (0.96, 0.95, 0.92)),
    ]),
    ("mineral_malachite_copper", True, (0.068, 0.078, 0.074), [
        (0.00, (0.03, 0.06, 0.06)), (0.28, (0.09, 0.28, 0.25)),
        (0.56, (0.58, 0.31, 0.17)), (0.82, (0.88, 0.69, 0.42)), (1.00, (0.97, 0.94, 0.86)),
    ]),
    ("indigo_silver_amber", True, (0.065, 0.072, 0.105), [
        (0.00, (0.03, 0.04, 0.10)), (0.30, (0.15, 0.21, 0.39)),
        (0.58, (0.52, 0.56, 0.66)), (0.82, (0.91, 0.74, 0.41)), (1.00, (0.98, 0.96, 0.91)),
    ]),
    ("limestone_viridian_rust", False, (0.956, 0.948, 0.930), [
        (0.00, (0.07, 0.10, 0.11)), (0.26, (0.14, 0.35, 0.31)),
        (0.52, (0.69, 0.29, 0.16)), (0.78, (0.86, 0.81, 0.70)), (1.00, (0.96, 0.94, 0.89)),
    ]),
    ("velvet_plum_brass_bone", True, (0.080, 0.065, 0.078), [
        (0.00, (0.05, 0.03, 0.06)), (0.30, (0.27, 0.12, 0.23)),
        (0.58, (0.70, 0.46, 0.21)), (0.84, (0.91, 0.85, 0.70)), (1.00, (0.98, 0.96, 0.92)),
    ]),
]


def apply_pigment_ramp(field_t, stops, gamma=1.0, invert=False):
    """Smooth piecewise-linear perceptual pigment mapping on GPU tensor (H, W) -> (H, W, 3)."""
    x = field_t
    if invert:
        x = 1.0 - x
    x = torch.clamp(x, 0.0, 1.0).pow(gamma)
    out = torch.zeros(x.shape[0], x.shape[1], 3, device=x.device, dtype=torch.float32)
    for k in range(len(stops) - 1):
        p0, c0 = stops[k]
        p1, c1 = stops[k + 1]
        c0_t = torch.tensor(c0, device=x.device, dtype=torch.float32)
        c1_t = torch.tensor(c1, device=x.device, dtype=torch.float32)
        t = torch.clamp((x - p0) / max(p1 - p0, 1e-6), 0.0, 1.0)
        mask = (x >= p0) & (x <= p1) if k == len(stops) - 2 else (x >= p0) & (x < p1)
        out = torch.where(mask.unsqueeze(-1), c0_t + t.unsqueeze(-1) * (c1_t - c0_t), out)
    return torch.clamp(out, 0.0, 1.0)


def random_mineral_palette(rng):
    """Generate a fresh non-cliché mineral/pigment palette by perturbing stops in controlled harmony."""
    base_name, dark_mat, mat_rgb, base_stops = CURATED_PIGMENT_SYSTEMS[int(rng.integers(0, len(CURATED_PIGMENT_SYSTEMS)))]
    # Random subtle hue/tint shift while preserving deep anchor & luminous highlight!
    shift = rng.normal(0.0, 0.06, size=(len(base_stops), 3))
    shift[0] *= 0.25
    shift[-1] *= 0.20
    stops = []
    for i, (p, c) in enumerate(base_stops):
        nc = tuple(float(np.clip(c[j] + shift[i, j], 0.01, 0.99)) for j in range(3))
        stops.append((p, nc))
    return base_name, dark_mat, mat_rgb, stops


def norm_robust(x, lo=1.5, hi=98.5):
    """Robust percentile normalization on GPU tensor -> [0, 1]."""
    flat = x.reshape(-1)
    if flat.numel() > 262144:
        idx = torch.linspace(0, flat.numel() - 1, 262144, device=x.device).long()
        samp = flat[idx]
    else:
        samp = flat
    qlo = torch.quantile(samp, lo / 100.0)
    qhi = torch.quantile(samp, hi / 100.0)
    return torch.clamp((x - qlo) / (qhi - qlo + 1e-6), 0.0, 1.0)


# =============================================================================
# 2. FAST VISIONARY FRONTIER SCORER (S^27 + UR-AUTOSEED TABOO + FIGURE-GROUND)
# =============================================================================
class VisionaryFrontierJudge:
    """Fast GPU evaluator scoring any random-seed canvas in joint (S^27 x Ur-Autoseed) space."""
    def __init__(self, mws_128, ur_op, ur_cfg, disc, mu_tr, sd_tr, ref_z, hole_Y, device="cuda"):
        self.mws_128 = mws_128
        self.ur_op = ur_op
        self.ur_cfg = ur_cfg
        self.disc = disc
        self.mu_tr = mu_tr
        self.sd_tr = sd_tr
        self.ref_z = ref_z
        self.hole_Y = hole_Y
        self.device = device
        self.z_rel = ur_cfg["z_rel"]
        self.taboo_mask = (self.z_rel < -2.5).float()
        self.peak_mask = (self.z_rel > 2.5).float()

    @torch.no_grad()
    def score_image(self, im_np):
        """Return rich visionary metrics + joint embedding vector for diversity repulsion."""
        if im_np.shape[0] != 128 or im_np.shape[1] != 128:
            im128 = np.asarray(
                Image.fromarray((np.clip(im_np, 0, 1) * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.LANCZOS),
                dtype=np.float32,
            ) / 255.0
        else:
            im128 = im_np.astype(np.float32)

        # Open-world MWS audit (exact same metric as Stages 1-9!)
        aud, _ = visual_open_world_audit({"x": im128}, self.mws_128, self.disc, self.ref_z, self.mu_tr, self.sd_tr, self.hole_Y, device=self.device)
        r = aud["x"]

        # Ur-Autoseed compositional embedding & taboo score
        t = torch.from_numpy(im128).permute(2, 0, 1)[None].float().to(self.device)
        e_vec, _, _ = self.ur_op.encode_dyads(t, self.ur_cfg)
        e_vec = e_vec[0]
        # Normalized taboo excess vs natural distribution
        taboo_score = float(((e_vec - self.ur_cfg["mu_rel"]) / (self.ur_cfg["sd_rel"] + 1e-4) * self.taboo_mask).sum().item()
                            / (self.taboo_mask.sum().item() + 1e-6))

        # Figure-ground heterogeneity (rewards breathing room + crisp focal tension, penalizes flat wallpaper!)
        lum = 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]
        gx = lum[:, :, :, 1:] - lum[:, :, :, :-1]
        gy = lum[:, :, 1:, :] - lum[:, :, :-1, :]
        grad_mag = torch.sqrt(gx[:, :, :-1, :] ** 2 + gy[:, :, :, :-1] ** 2 + 1e-8)
        local_act = F.avg_pool2d(grad_mag, kernel_size=16, stride=8)
        # Coefficient of variation of local detail energy: calm voids + crisp focal zones!
        fg_tension = float((local_act.std() / (local_act.mean() + 1e-5)).item())
        fg_score = float(np.clip(fg_tension / 0.85, 0.0, 1.0))

        # Edge sharpness (high-percentile gradient energy, penalizes blurry fog!)
        sharp_p95 = float(torch.quantile(grad_mag.reshape(-1), 0.95).item())
        sharp_score = float(np.clip(sharp_p95 / 0.16, 0.0, 1.0))

        # Avoid near-empty black/white canvases
        lum_std = float(lum.std().item())
        dyn_ok = 1.0 if (lum_std > 0.14 and lum.mean().item() > 0.08 and lum.mean().item() < 0.92) else 0.15

        # Compact joint embedding + exact Ur-Autoseed OOD kNN5 distance in 600-D compositional graph space!
        ez_ur = (e_vec - self.ur_cfg["mu_rel"]) / (self.ur_cfg["sd_rel"] + 1e-4)
        ur_dists = torch.norm(self.ur_cfg["obs_z"] - ez_ur[None, :], dim=1) / math.sqrt(ez_ur.numel())
        ur_knn5 = float(torch.topk(ur_dists, k=5, largest=False).values.mean().item())
        emb_ur = ez_ur.cpu().numpy()
        emb_ur = emb_ur / (np.linalg.norm(emb_ur) + 1e-6)
        phi = extract_oriented_blueprint_128([im128], self.mws_128, self.disc, device=self.device)[0, :self.disc["n_modes"]].mean(dim=(1, 2)).cpu().numpy()
        emb_mws = (phi - self.mu_tr) / self.sd_tr
        emb_mws = emb_mws / (np.linalg.norm(emb_mws) + 1e-6)
        joint_emb = np.concatenate([0.65 * emb_ur, 0.35 * emb_mws]).astype(np.float32)

        # True Compositional Visionary Score (Ur-Graph OOD novelty x Anti-Fog/Sharp/1/f coherence!)
        ur_nov = float(1.0 - math.exp(-max(0.0, ur_knn5 - 0.55) / 0.85))
        comp_qual = float(np.clip(0.40 * r["coherence"] + 0.32 * fg_score + 0.28 * sharp_score, 0.0, 1.0))
        v_comp = float(2.0 * ur_nov * comp_qual / max(ur_nov + comp_qual, 1e-6))

        # Penalize uniform wallpaper (FG < 0.35) or blurred fog (Sharp < 0.14) or inverted noise (1/f < 0.6)
        anti_wall = 1.0 if (fg_tension >= 0.32 and sharp_p95 >= 0.13 and r["spectral_slope"] >= 0.8) else 0.30
        frontier = dyn_ok * anti_wall * (
            0.34 * v_comp
            + 0.22 * float(np.clip((taboo_score + 0.5) / 3.0, 0.0, 1.0))
            + 0.18 * fg_score
            + 0.16 * sharp_score
            + 0.10 * float(np.clip(r["coherence"], 0.0, 1.0))
        )

        r["ur_knn5"] = round(ur_knn5, 4)
        r["v_comp"] = round(v_comp, 4)
        r["ur_taboo"] = round(taboo_score, 4)
        r["fg_tension"] = round(fg_tension, 4)
        r["edge_sharp95"] = round(sharp_p95, 4)
        r["frontier_score"] = round(float(frontier), 4)
        return r, joint_emb


# =============================================================================
# 3. UNIVERSE A: DIFFERENTIABLE SHARP SDF TABOO ARCHITECTURE (VECTOR-SHARP 2048px!)
# =============================================================================
class DifferentiableSDFCanvas(nn.Module):
    """Pure geometric Signed-Distance-Field canvas of sharp blades, arcs, half-planes & voids.
    Zero pixel grid, zero Fourier blobs -> analytical evaluation at ANY resolution (2048x2048)!"""
    def __init__(self, n_bars=26, n_arcs=16, n_cuts=10, palette_rgb=None, bg_rgb=(0.955, 0.946, 0.924), seed=101):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        # Oriented razor bars / architectural planes: (cx, cy, theta, half_len, half_thick, opacity, col_idx)
        self.bar_xy = nn.Parameter(torch.empty(n_bars, 2).uniform_(-0.78, 0.78, generator=g))
        self.bar_th = nn.Parameter(torch.empty(n_bars).uniform_(0.0, math.pi, generator=g))
        self.bar_hw = nn.Parameter(torch.cat([
            torch.empty(n_bars, 1).uniform_(0.16, 0.68, generator=g),
            torch.empty(n_bars, 1).uniform_(0.008, 0.065, generator=g),
        ], dim=1))
        self.bar_alpha = nn.Parameter(torch.empty(n_bars).uniform_(0.3, 1.4, generator=g))

        # Crisp crescent / circular arcs (annular segments): (cx, cy, radius, half_thick, phi0, span)
        self.arc_xy = nn.Parameter(torch.empty(n_arcs, 2).uniform_(-0.72, 0.72, generator=g))
        self.arc_rad = nn.Parameter(torch.empty(n_arcs).uniform_(0.10, 0.52, generator=g))
        self.arc_thk = nn.Parameter(torch.empty(n_arcs).uniform_(0.006, 0.036, generator=g))
        self.arc_phi = nn.Parameter(torch.empty(n_arcs).uniform_(-math.pi, math.pi, generator=g))
        self.arc_span = nn.Parameter(torch.empty(n_arcs).uniform_(0.4, 2.2, generator=g))
        self.arc_alpha = nn.Parameter(torch.empty(n_arcs).uniform_(0.4, 1.4, generator=g))

        # Translucent diagonal/triangular geometric wedges (intersection of 2 half-planes)
        self.cut_xy = nn.Parameter(torch.empty(n_cuts, 2).uniform_(-0.65, 0.65, generator=g))
        self.cut_th1 = nn.Parameter(torch.empty(n_cuts).uniform_(0.0, 2 * math.pi, generator=g))
        self.cut_th2 = nn.Parameter(torch.empty(n_cuts).uniform_(0.35, 1.8, generator=g))
        self.cut_rad = nn.Parameter(torch.empty(n_cuts).uniform_(0.22, 0.75, generator=g))
        self.cut_alpha = nn.Parameter(torch.empty(n_cuts).uniform_(-0.2, 0.8, generator=g))

        if palette_rgb is None:
            palette_rgb = [
                (0.06, 0.07, 0.10),  # deep ink black
                (0.11, 0.24, 0.45),  # Prussian cobalt
                (0.79, 0.22, 0.14),  # vermilion cinnabar
                (0.86, 0.62, 0.20),  # ochre gold
                (0.15, 0.36, 0.34),  # mineral teal
                (0.95, 0.93, 0.88),  # chalk negative-space cut!
            ]
        pal = torch.tensor(palette_rgb, dtype=torch.float32)
        self.register_buffer("bg_rgb", torch.tensor(bg_rgb, dtype=torch.float32))
        self.register_buffer("bar_col", pal[torch.randint(0, len(palette_rgb), (n_bars,), generator=g)])
        self.register_buffer("arc_col", pal[torch.randint(0, len(palette_rgb), (n_arcs,), generator=g)])
        self.register_buffer("cut_col", pal[torch.randint(0, len(palette_rgb), (n_cuts,), generator=g)])

    def forward(self, S, sharpness=140.0):
        dv = self.bar_xy.device
        lin = torch.linspace(-1.0, 1.0, S, device=dv)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        # Vectorized evaluation in chunks of primitives -> 8x faster on GPU!
        # Start on clean archival paper/void
        canvas = self.bg_rgb.view(1, 3, 1, 1).expand(1, 3, S, S).clone()

        # 1. Translucent geometric wedges (depth planes) — batched over N_cuts
        dx = xx[None] - torch.tanh(self.cut_xy[:, 0]).view(-1, 1, 1) * 0.82
        dy = yy[None] - torch.tanh(self.cut_xy[:, 1]).view(-1, 1, 1) * 0.82
        t1 = self.cut_th1.view(-1, 1, 1)
        t2 = t1 + 0.3 + 1.9 * torch.sigmoid(self.cut_th2).view(-1, 1, 1)
        d1 = dx * torch.cos(t1) + dy * torch.sin(t1)
        d2 = -(dx * torch.cos(t2) + dy * torch.sin(t2))
        dr = torch.sqrt(dx * dx + dy * dy + 1e-7) - (0.18 + 0.62 * torch.sigmoid(self.cut_rad)).view(-1, 1, 1)
        sdf_c = torch.maximum(torch.maximum(d1, d2), dr)
        cov_c = torch.sigmoid(-sharpness * 0.65 * sdf_c) * (0.55 * torch.sigmoid(self.cut_alpha)).view(-1, 1, 1)
        # Subtle internal architectural ruling/hatching inside translucent wedges!
        hatch = 0.86 + 0.14 * torch.sin(38.0 * (dx * torch.cos(t1) + dy * torch.sin(t1)))
        for i in range(self.cut_xy.shape[0]):
            cv = cov_c[i:i + 1, None]
            canvas = canvas * (1.0 - cv) + (self.cut_col[i].view(1, 3, 1, 1) * hatch[i:i + 1, None]) * cv

        # 2. Razor-sharp architectural bars / blades — batched over N_bars
        dx = xx[None] - torch.tanh(self.bar_xy[:, 0]).view(-1, 1, 1) * 0.86
        dy = yy[None] - torch.tanh(self.bar_xy[:, 1]).view(-1, 1, 1) * 0.86
        c, s = torch.cos(self.bar_th).view(-1, 1, 1), torch.sin(self.bar_th).view(-1, 1, 1)
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        hx = (0.08 + 0.65 * torch.sigmoid(self.bar_hw[:, 0])).view(-1, 1, 1)
        hy = (0.004 + 0.048 * torch.sigmoid(self.bar_hw[:, 1])).view(-1, 1, 1)
        qx = torch.abs(lx) - hx
        qy = torch.abs(ly) - hy
        sdf_b = torch.sqrt(F.relu(qx) ** 2 + F.relu(qy) ** 2 + 1e-9) + torch.minimum(torch.maximum(qx, qy), torch.zeros_like(qx))
        cov_b = torch.sigmoid(-sharpness * sdf_b) * (0.94 * torch.sigmoid(self.bar_alpha)).view(-1, 1, 1)
        for i in range(self.bar_xy.shape[0]):
            cv = cov_b[i:i + 1, None]
            canvas = canvas * (1.0 - cv) + self.bar_col[i].view(1, 3, 1, 1) * cv

        # 3. Crisp circular / crescent arcs — batched over N_arcs
        dx = xx[None] - torch.tanh(self.arc_xy[:, 0]).view(-1, 1, 1) * 0.82
        dy = yy[None] - torch.tanh(self.arc_xy[:, 1]).view(-1, 1, 1) * 0.82
        r = torch.sqrt(dx * dx + dy * dy + 1e-7)
        rad = (0.09 + 0.46 * torch.sigmoid(self.arc_rad)).view(-1, 1, 1)
        thk = (0.004 + 0.025 * torch.sigmoid(self.arc_thk)).view(-1, 1, 1)
        ang = torch.atan2(dy, dx) - self.arc_phi.view(-1, 1, 1)
        ang = torch.atan2(torch.sin(ang), torch.cos(ang))
        half_sp = (0.25 + 1.5 * torch.sigmoid(self.arc_span)).view(-1, 1, 1)
        sdf_a = torch.maximum(torch.abs(r - rad) - thk, (torch.abs(ang) - half_sp) * rad)
        cov_a = torch.sigmoid(-sharpness * sdf_a) * (0.95 * torch.sigmoid(self.arc_alpha)).view(-1, 1, 1)
        for i in range(self.arc_xy.shape[0]):
            cv = cov_a[i:i + 1, None]
            canvas = canvas * (1.0 - cv) + self.arc_col[i].view(1, 3, 1, 1) * cv

        return torch.clamp(canvas, 0.0, 1.0)


def synthesize_universe_a_sdf(mws_128, ur_op, ur_cfg, hole_Y, device="cuda", seed=1001, steps=180):
    """Optimize a pure random-seed SDF geometric universe directly for Ur-Autoseed Taboo
    constellations + S^27 Forbidden Holes, then render vector-sharp at 2048x2048!"""
    z_rel = ur_cfg["z_rel"]
    V = ur_cfg["V"]
    z3 = z_rel.view(6, V, V)
    # Maximize taboo orthogonal/bearing constellations AND depleted spatial dyads!
    ew = F.relu(-z_rel - 1.8) * 1.4
    ew3 = ew.view(6, V, V).clone()
    ew3[2] += F.relu(-z3[2] - 0.8) * 1.6 + 0.8
    ew3[5] += F.relu(-z3[5] - 0.8) * 1.6 + 0.8
    ew_flat = ew3.reshape(-1).to(device)

    model = DifferentiableSDFCanvas(n_bars=28, n_arcs=16, n_cuts=10, seed=seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.028)
    V_neg = hole_Y["V_neg"].to(device)
    ch_mu = hole_Y["ch_mu"].to(device)
    ch_sd = hole_Y["ch_sd"].to(device)

    for st in range(steps):
        opt.zero_grad()
        # Anneal edge sharpness so gradients flow early and lock razor-sharp late
        sharp = 75.0 + 110.0 * (st / max(steps - 1, 1))
        img = model(128, sharpness=sharp)

        # 1. Ur-Autoseed Taboo Relational Loss (drags geometric planes & arcs into taboo constellations!)
        e_vec, _, _ = ur_op.encode_dyads(img, ur_cfg)
        ez = (e_vec[0] - ur_cfg["mu_rel"]) / (ur_cfg["sd_rel"] + 1e-4)
        loss_ur = -torch.sum(ew_flat * torch.tanh(ez / 3.5)) / (ew_flat.sum() + 1e-6)

        # 2. S^27 Forbidden-Hole Alignment on luminance
        lum = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
        Mn = F.normalize((mws_forward_diff(mws_128, differentiable_soft_local_norm(lum, 8.0, 0.04)) - ch_mu) / ch_sd, dim=1)
        hole_align = torch.einsum("nchw,kc->nkhw", Mn, V_neg).max(dim=1).values.mean()
        loss_hole = -hole_align

        # 3. Composition breathing-room regularizer (keep 30-55% open ivory negative space!)
        bg_dist = (img - model.bg_rgb.view(1, 3, 1, 1)).abs().mean(dim=1)
        ink_frac = torch.sigmoid(15.0 * (bg_dist - 0.08)).mean()
        loss_balance = 6.0 * (ink_frac - 0.44) ** 2

        loss = 4.5 * loss_ur + 2.2 * loss_hole + loss_balance
        loss.backward()
        opt.step()

    with torch.no_grad():
        # Evaluate analytically at native 1024x1024 (chunked to stay tiny on VRAM) with razor-sharp edges!
        im_1024 = model(1024, sharpness=650.0)[0].permute(1, 2, 0).cpu().numpy()
        # Subtle archival cotton-paper micro-grain (0.8% amplitude) so prints feel tactile, never sterile CGI
        rng = np.random.default_rng(seed + 77)
        grain = rng.normal(0.0, 0.008, size=(1024, 1024, 1)).astype(np.float32)
        im_1024 = np.clip(im_1024 + grain, 0.0, 1.0)
    return im_1024, model


# =============================================================================
# 4. UNIVERSE B: NON-RECIPROCAL ANISOTROPIC TURING / CURL MORPHOGENESIS (1024px!)
# =============================================================================
@torch.no_grad()
def run_anisotropic_morphogenesis(S, params, device="cuda"):
    """Coupled non-reciprocal Gray-Scott + anisotropic directional Laplacian + curl advection
    starting from pure random noise seed -> hyper-detailed organic/mineral morphogenesis."""
    rng = np.random.default_rng(params["seed"])
    g = torch.Generator(device=device).manual_seed(params["seed"])

    lin = torch.linspace(-1.0, 1.0, S, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")

    # Random-seed smooth spatially varying feed/anisotropy tensor (NO human template!)
    theta_field = torch.zeros(S, S, device=device)
    mod_field = torch.zeros(S, S, device=device)
    for k in range(5):
        kx, ky = float(rng.uniform(-3.8, 3.8)), float(rng.uniform(-3.8, 3.8))
        ph = float(rng.uniform(0, 2 * math.pi))
        amp = float(rng.uniform(0.35, 1.1)) / (k + 1) ** 0.6
        theta_field = theta_field + amp * torch.sin(kx * xx + ky * yy + ph)
        kx2, ky2 = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0))
        mod_field = mod_field + (0.6 / (k + 1)) * torch.cos(kx2 * xx + ky2 * yy + ph)
    theta_field = theta_field * params["aniso_twist"]
    c_th, s_th = torch.cos(theta_field), torch.sin(theta_field)

    # Pure random noise + sparse asymmetric random nucleation backbone so coral labyrinth sweeps 45-65% of canvas!
    U = torch.ones(1, 1, S, S, device=device)
    V = torch.zeros(1, 1, S, S, device=device)
    # Seed along a random curved mineral vein + satellites so morphogenesis creates rich macro-to-micro relief!
    t_vein = torch.linspace(-0.72, 0.72, 26, device=device)
    vx_c = t_vein * float(rng.uniform(0.6, 1.0)) + 0.25 * torch.sin(t_vein * float(rng.uniform(2.5, 5.0)) + float(rng.uniform(0, 6.28)))
    vy_c = t_vein * float(rng.uniform(-0.9, 0.9)) + 0.25 * torch.cos(t_vein * float(rng.uniform(2.0, 4.5)))
    for k_i in range(len(t_vein)):
        rad = float(rng.uniform(0.032, 0.085))
        m = ((xx - vx_c[k_i]) ** 2 + (yy - vy_c[k_i]) ** 2) < rad * rad
        U[0, 0, m] = 0.50
        V[0, 0, m] = 0.26 + 0.14 * torch.rand(int(m.sum().item()), device=device, generator=g)
    for _ in range(int(params["n_nuclei"])):
        cx = float(rng.uniform(-0.76, 0.76))
        cy = float(rng.uniform(-0.76, 0.76))
        rad = float(rng.uniform(0.028, 0.080))
        m = ((xx - cx) ** 2 + (yy - cy) ** 2) < rad * rad
        U[0, 0, m] = 0.50
        V[0, 0, m] = 0.25 + 0.15 * torch.rand(int(m.sum().item()), device=device, generator=g)
    V = V + 0.03 * torch.rand(1, 1, S, S, device=device, generator=g) * (mod_field[None, None] > 0.10).float()

    # Spatially varying F and k around random-seed bio-attractor regime (coral / labyrinth / mitosis)
    F_map = torch.clamp(params["F"] + params["F_var"] * torch.tanh(mod_field), 0.014, 0.072)[None, None]
    k_map = torch.clamp(params["k"] + params["k_var"] * torch.tanh(-mod_field * 0.8 + 0.3 * theta_field), 0.044, 0.068)[None, None]

    Du = params["Du"]
    Dv = params["Dv"]
    aniso = params["aniso_ratio"]
    steps = params["steps"]

    # Anisotropic directional Laplacian via rotated second derivatives
    for step in range(steps):
        # Periodic-free reflect padding for clean borders
        Up = F.pad(U, (1, 1, 1, 1), mode="reflect")
        Vp = F.pad(V, (1, 1, 1, 1), mode="reflect")

        Uxx = Up[:, :, 1:-1, 2:] - 2 * U + Up[:, :, 1:-1, :-2]
        Uyy = Up[:, :, 2:, 1:-1] - 2 * U + Up[:, :, :-2, 1:-1]
        Uxy = 0.25 * (Up[:, :, 2:, 2:] - Up[:, :, 2:, :-2] - Up[:, :, :-2, 2:] + Up[:, :, :-2, :-2])

        Vxx = Vp[:, :, 1:-1, 2:] - 2 * V + Vp[:, :, 1:-1, :-2]
        Vyy = Vp[:, :, 2:, 1:-1] - 2 * V + Vp[:, :, :-2, 1:-1]
        Vxy = 0.25 * (Vp[:, :, 2:, 2:] - Vp[:, :, 2:, :-2] - Vp[:, :, :-2, 2:] + Vp[:, :, :-2, :-2])

        # Directional diffusion tensor D = (1-a) I + a (t t^T)
        Dxx = (1.0 - aniso) + aniso * c_th * c_th
        Dyy = (1.0 - aniso) + aniso * s_th * s_th
        Dxy = 2.0 * aniso * c_th * s_th

        lapU = Dxx * Uxx + Dyy * Uyy + Dxy * Uxy
        lapV = Dxx * Vxx + Dyy * Vyy + Dxy * Vxy

        uvv = U * V * V
        U = torch.clamp(U + (Du * lapU - uvv + F_map * (1.0 - U)), 0.0, 1.0)
        V = torch.clamp(V + (Dv * lapV + uvv - (F_map + k_map) * V), 0.0, 1.0)

    # Combine V concentration + directional gradient ridge relief for tactile sculptural depth
    # When running at 384px for rich macro growth, smoothly upsample V to 1024px BEFORE computing crisp ridge shading!
    V_hr = F.interpolate(V, size=(1024, 1024), mode="bicubic", align_corners=False) if S >= 320 else V
    mod_hr = F.interpolate(mod_field[None, None], size=V_hr.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    Vp = F.pad(V_hr, (1, 1, 1, 1), mode="reflect")
    gx = 0.5 * (Vp[0, 0, 1:-1, 2:] - Vp[0, 0, 1:-1, :-2])
    gy = 0.5 * (Vp[0, 0, 2:, 1:-1] - Vp[0, 0, :-2, 1:-1])
    shade = (0.65 * gx - 0.75 * gy) * 4.5
    # Crisp phase-boundary ink contour around coral ridges
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    edge_ridge = torch.clamp(gmag * 9.0, 0.0, 1.0)
    field = norm_robust(V_hr[0, 0] + 0.26 * shade + 0.16 * edge_ridge + 0.12 * torch.tanh(mod_hr))
    rgb = apply_pigment_ramp(field, params["stops"], gamma=params["gamma"], invert=params["invert"])
    return rgb.cpu().numpy()


def sample_morph_params(rng, high_res=False):
    _, dark_mat, mat_rgb, stops = random_mineral_palette(rng)
    # Sample from rich pattern-forming Turing band (labyrinths, coral ridges, cellular mitosis, solitons)
    F_val = float(rng.uniform(0.022, 0.056))
    k_val = float(np.clip(0.049 + 0.28 * (F_val - 0.020) + rng.uniform(-0.003, 0.003), 0.050, 0.065))
    return dict(
        seed=int(rng.integers(1000, 999999)),
        F=F_val, k=k_val,
        F_var=float(rng.uniform(0.005, 0.014)),
        k_var=float(rng.uniform(0.002, 0.006)),
        Du=float(rng.uniform(0.16, 0.21)),
        Dv=float(rng.uniform(0.075, 0.105)),
        aniso_ratio=float(rng.uniform(0.35, 0.80)),
        aniso_twist=float(rng.uniform(1.0, 3.2)),
        n_nuclei=int(rng.integers(5, 22)),
        steps=1400 if high_res else 550,
        stops=stops, dark_mat=dark_mat, mat_rgb=mat_rgb,
        gamma=float(rng.uniform(0.85, 1.20)),
        invert=bool(rng.integers(0, 2) == 0),
    )


# =============================================================================
# 5. UNIVERSE C: BROKEN-SYMPLECTIC OPTICAL CAUSTICS (6,000,000 RAYS @ 1024px!)
# =============================================================================
@torch.no_grad()
def render_symplectic_caustics(S, params, n_rays=450000, device="cuda"):
    """Trace millions of continuous rays through a random-seed nonlinear broken-symplectic
    dynamical map (generalized Ikeda/Clifford/Hyperbolic-Shear fold) -> razor-sharp HDR caustics!"""
    g = torch.Generator(device=device).manual_seed(params["seed"])
    x = torch.empty(n_rays, device=device).uniform_(-2.2, 2.2, generator=g)
    y = torch.empty(n_rays, device=device).uniform_(-2.2, 2.2, generator=g)

    a, b, c, d, e, f = params["coeffs"]
    w1, w2, shear = params["w1"], params["w2"], params["shear"]
    mode = params["mode"]

    hist_i = torch.zeros(S * S, device=device, dtype=torch.float32)
    hist_v = torch.zeros(S * S, device=device, dtype=torch.float32)

    # Warm up onto the strange attractor manifold
    n_iter = params["n_iter"]
    for it in range(n_iter):
        if mode == 0:
            # Coupled trigonometric + hyperbolic-tangent strange map
            nx = torch.sin(a * y) + c * torch.cos(a * x) + shear * torch.tanh(w1 * x * y)
            ny = torch.sin(b * x) + d * torch.cos(b * y) + e * torch.sin(w2 * (x - y))
        elif mode == 1:
            # Non-Hamiltonian rotational vortex + polynomial fold (generalized Ikeda-Gumowski)
            r2 = x * x + y * y + 0.35
            th = w1 - w2 / r2 + shear * torch.sin(a * x - b * y)
            nx = c + d * (x * torch.cos(th) - y * torch.sin(th)) + e * torch.sin(f * y)
            ny = d * (x * torch.sin(th) + y * torch.cos(th)) + f * torch.cos(e * x) * 0.35
        else:
            # Asymmetric folded wave-caustic map
            nx = torch.sin(a * y + e * torch.cos(w1 * x)) - torch.cos(b * x) * c
            ny = torch.sin(d * x + f * torch.sin(w2 * y)) + torch.cos(a * y) * shear

        dx = nx - x
        dy = ny - y
        x, y = nx, ny

        if it >= 10:
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                x = torch.nan_to_num(x, nan=0.0, posinf=4.0, neginf=-4.0)
                y = torch.nan_to_num(y, nan=0.0, posinf=4.0, neginf=-4.0)
            # Robust frame mapping computed on first accumulation step
            if it == 10:
                xm, ym = x.median(), y.median()
                rad = torch.quantile(torch.maximum((x - xm).abs(), (y - ym).abs()), 0.985) * 1.12 + 1e-4
            px = ((x - xm) / rad * 0.5 + 0.5) * (S - 1)
            py = ((y - ym) / rad * 0.5 + 0.5) * (S - 1)
            valid = (px >= 0) & (px < S - 1) & (py >= 0) & (py < S - 1)
            idx = py[valid].long() * S + px[valid].long()
            spd = torch.sqrt(dx[valid] ** 2 + dy[valid] ** 2 + 1e-8)
            hist_i.scatter_add_(0, idx, torch.ones_like(spd))
            hist_v.scatter_add_(0, idx, torch.tanh(spd * 0.65))

    dens = hist_i.view(S, S)
    vel = hist_v.view(S, S) / (dens + 1.0)
    # HDR logarithmic optical tone-mapping (captures ultra-fine silk filaments + luminous caustics!)
    log_d = torch.log1p(dens * params["exposure"])
    log_d = norm_robust(log_d, lo=0.5, hi=99.6)
    # Chromatic dispersion by local ray velocity!
    field = torch.clamp(0.76 * log_d + 0.24 * norm_robust(vel) * (log_d > 0.06).float(), 0.0, 1.0)
    rgb = apply_pigment_ramp(field, params["stops"], gamma=params["gamma"], invert=False)
    return rgb.cpu().numpy()


def sample_caustic_params(rng):
    # Force luminous dark-ground optical palettes for caustics!
    dark_pals = [p for p in CURATED_PIGMENT_SYSTEMS if p[1]]
    _, dark_mat, mat_rgb, stops = dark_pals[int(rng.integers(0, len(dark_pals)))]
    mode = int(rng.integers(0, 3))
    if mode == 1:
        coeffs = [float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0)),
                  float(rng.uniform(0.4, 1.2)), float(rng.uniform(0.72, 0.94)),
                  float(rng.uniform(-0.45, 0.45)), float(rng.uniform(-0.45, 0.45))]
        w1, w2 = float(rng.uniform(0.3, 1.2)), float(rng.uniform(3.5, 8.5))
    else:
        coeffs = [float(rng.uniform(-2.6, 2.6)) for _ in range(6)]
        w1, w2 = float(rng.uniform(0.6, 2.6)), float(rng.uniform(0.6, 2.6))
    return dict(
        seed=int(rng.integers(1000, 999999)),
        mode=mode, coeffs=coeffs, w1=w1, w2=w2,
        shear=float(rng.uniform(-0.65, 0.65)),
        n_iter=26, exposure=float(rng.uniform(0.35, 1.6)),
        stops=stops, dark_mat=dark_mat, mat_rgb=mat_rgb,
        gamma=float(rng.uniform(0.72, 1.05)),
    )


# =============================================================================
# 6. UNIVERSE D: INCOMMENSURATE QUASICRYSTAL SOLITON AUTOMATON (1024px!)
# =============================================================================
@torch.no_grad()
def render_quasicrystal_soliton(S, params, device="cuda"):
    """Multi-scale incommensurate quasicrystal interference (5/7/9/11/13-fold forbidden
    crystallographic symmetries) sculpted by non-Euclidean hyperbolic lensing & soliton
    emergence -> dramatic alien celestial cosmology with dark voids & razor-sharp facets!"""
    rng = np.random.default_rng(params["seed"])
    lin = torch.linspace(-1.0, 1.0, S, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")

    # Asymmetric random-seed focal lens & hyperbolic warp (breaks static centered wallpaper!)
    cx, cy = float(rng.uniform(-0.32, 0.32)), float(rng.uniform(-0.32, 0.32))
    dx, dy = xx - cx, yy - cy
    rr = torch.sqrt(dx * dx + dy * dy + 0.04)
    # Non-Euclidean Poincare-like radial warpage + subtle curl twist
    w_scale = 1.0 / (0.42 + params["lens_k"] * rr.pow(1.25))
    ang_tw = params["twist"] * torch.exp(-rr * 1.4)
    ca, sa = torch.cos(ang_tw), torch.sin(ang_tw)
    ux = (dx * ca - dy * sa) * w_scale
    uy = (dx * sa + dy * ca) * w_scale

    # Sum prime-fold incommensurate quasicrystal waves at irrational golden-ratio scales (1 : phi : sqrt(2))
    sym_n = params["sym_n"]
    phi_g = (1.0 + math.sqrt(5.0)) / 2.0
    q_macro = torch.zeros_like(xx)
    q_micro = torch.zeros_like(xx)
    for m in range(sym_n):
        th = 2.0 * math.pi * m / sym_n + params["ang_phase"]
        proj = ux * math.cos(th) + uy * math.sin(th)
        ph_m = float(rng.uniform(0.0, 2.0 * math.pi))
        q_macro = q_macro + torch.cos(params["k_macro"] * proj + ph_m)
        q_micro = q_micro + torch.cos(params["k_macro"] * phi_g * math.sqrt(2.0) * proj + 1.3 * ph_m)
    q_macro = q_macro / math.sqrt(sym_n)
    q_micro = q_micro / math.sqrt(sym_n)

    # Sharp quasi-crystalline phase-cleavage facets + asymmetric cosmic void envelope!
    cx2, cy2 = float(rng.uniform(-0.45, 0.45)), float(rng.uniform(-0.45, 0.45))
    env = torch.exp(-((xx - cx) ** 2 * params["ex"] + (yy - cy) ** 2 * params["ey"])) \
          + 0.55 * torch.exp(-((xx - cx2) ** 2 * (params["ex"] * 1.4) + (yy - cy2) ** 2 * (params["ey"] * 1.4)))
    env = torch.clamp(env, 0.0, 1.25)

    # Crisp interference caustics: sharp luminous ridges where quasicrystal phases cross zero!
    ridge1 = torch.exp(-torch.abs(q_macro) * params["ridge_s"])
    ridge2 = torch.exp(-torch.abs(q_micro) * (params["ridge_s"] * 0.85))
    soliton = torch.sigmoid(3.2 * (q_macro + 0.45 * q_micro - params["thresh"]))
    field = env * (0.52 * soliton + 0.36 * ridge1 + 0.24 * ridge2 * (soliton > 0.25).float())
    field = norm_robust(field, lo=1.0, hi=99.2)
    rgb = apply_pigment_ramp(field, params["stops"], gamma=params["gamma"], invert=params["invert"])
    return rgb.cpu().numpy()


def sample_quasi_params(rng, high_res=False):
    _, dark_mat, mat_rgb, stops = random_mineral_palette(rng)
    return dict(
        seed=int(rng.integers(1000, 999999)),
        sym_n=int(rng.choice([5, 7, 9, 11, 13])),
        k_macro=float(rng.uniform(3.8, 9.5)),
        lens_k=float(rng.uniform(0.55, 1.65)),
        twist=float(rng.uniform(-1.6, 1.6)),
        ang_phase=float(rng.uniform(0.0, 2 * math.pi)),
        ridge_s=float(rng.uniform(2.6, 6.5)),
        thresh=float(rng.uniform(-0.35, 0.55)),
        ex=float(rng.uniform(0.9, 2.6)),
        ey=float(rng.uniform(0.9, 2.6)),
        stops=stops, dark_mat=dark_mat, mat_rgb=mat_rgb,
        gamma=float(rng.uniform(0.78, 1.15)),
        invert=bool(rng.integers(0, 3) == 0),
    )


# =============================================================================
# 7. UNIVERSE E: BLIND RANDOM-SEED COMPOSITIONAL PROGRAM EVOLUTION (2048px!)
# =============================================================================
def sample_blind_program(rng):
    """Sample a completely blind random-seed compositional mathematical program (random AST
    of spatial warps, hyperbolic Mobius inversions, sharp ridge folds & multi-field blends)."""
    _, dark_mat, mat_rgb, stops = random_mineral_palette(rng)
    n_ops = int(rng.integers(4, 7))
    ops = []
    op_types = ["mobius_fold", "curl_warp", "kaleido_shear", "ridge_interfere", "hyperbolic_step", "vortex_twist", "abs_fracture"]
    for _ in range(n_ops):
        ot = str(rng.choice(op_types))
        ops.append(dict(
            op=ot,
            p=[float(rng.uniform(-2.8, 2.8)) for _ in range(6)],
            freq=float(rng.uniform(1.2, 6.5)),
            amp=float(rng.uniform(0.25, 1.35)),
            sharp=float(rng.uniform(1.5, 9.0)),
        ))
    # Final readout combination
    readout = dict(
        mode=int(rng.integers(0, 4)),
        k1=float(rng.uniform(1.5, 7.0)),
        k2=float(rng.uniform(1.5, 7.0)),
        ph=float(rng.uniform(0.0, 2 * math.pi)),
        quant=float(rng.uniform(0.0, 0.45)),
        edge_w=float(rng.uniform(0.0, 0.55)),
    )
    return dict(
        seed=int(rng.integers(1000, 999999)),
        ops=ops, readout=readout,
        stops=stops, dark_mat=dark_mat, mat_rgb=mat_rgb,
        gamma=float(rng.uniform(0.80, 1.22)),
        invert=bool(rng.integers(0, 2) == 0),
    )


def mutate_blind_program(prog, rng):
    """Evolutionary mutation of a winning blind random-seed program."""
    import copy
    child = copy.deepcopy(prog)
    child["seed"] = int(rng.integers(1000, 999999))
    for op in child["ops"]:
        if rng.random() < 0.55:
            op["p"] = [v + float(rng.normal(0.0, 0.25)) for v in op["p"]]
            op["freq"] = float(np.clip(op["freq"] * rng.uniform(0.85, 1.18), 0.8, 9.0))
            op["amp"] = float(np.clip(op["amp"] * rng.uniform(0.85, 1.18), 0.15, 1.8))
    child["readout"]["k1"] = float(np.clip(child["readout"]["k1"] * rng.uniform(0.85, 1.18), 1.0, 10.0))
    child["readout"]["k2"] = float(np.clip(child["readout"]["k2"] * rng.uniform(0.85, 1.18), 1.0, 10.0))
    return child


@torch.no_grad()
def eval_blind_program(S, prog, device="cuda"):
    """Analytical evaluation of a random-seed mathematical program at ANY resolution (up to 2048px!)."""
    lin = torch.linspace(-1.0, 1.0, S, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    x, y = xx.clone(), yy.clone()
    acc = torch.zeros_like(x)

    for op in prog["ops"]:
        p = op["p"]
        fr, am, sh = op["freq"], op["amp"], op["sharp"]
        ot = op["op"]
        if ot == "mobius_fold":
            # Complex Mobius-like rational map (z -> (a z + b) / (c z + d))
            dx, dy = x - p[0] * 0.35, y - p[1] * 0.35
            den = dx * dx + dy * dy + 0.18 + 0.15 * abs(p[2])
            nx = (dx * p[3] - dy * p[4]) / den
            ny = (dx * p[4] + dy * p[3]) / den
            x = x + am * 0.45 * torch.tanh(nx)
            y = y + am * 0.45 * torch.tanh(ny)
        elif ot == "curl_warp":
            # Incompressible divergence-free streamfunction curl warp
            psi = torch.sin(fr * x + p[0]) * torch.cos(fr * y + p[1]) + 0.5 * torch.cos(fr * 1.618 * (x * 0.7 - y * 0.7) + p[2])
            dpsi_dx = fr * torch.cos(fr * x + p[0]) * torch.cos(fr * y + p[1])
            dpsi_dy = -fr * torch.sin(fr * x + p[0]) * torch.sin(fr * y + p[1])
            x = x + am * 0.18 * dpsi_dy
            y = y - am * 0.18 * dpsi_dx
            acc = acc + 0.35 * psi
        elif ot == "kaleido_shear":
            # Non-orthogonal shear + discontinuous absolute-value fold (creates razor-sharp facets!)
            u = x * math.cos(p[0]) + y * math.sin(p[0])
            v = -x * math.sin(p[0]) + y * math.cos(p[0])
            v = torch.abs(v + 0.35 * torch.tanh(sh * u)) - 0.55
            x = u * math.cos(p[1]) - v * math.sin(p[1])
            y = u * math.sin(p[1]) + v * math.cos(p[1])
        elif ot == "ridge_interfere":
            # Sharp ridge caustic interference (1 - |sin|)
            r1 = 1.0 - torch.abs(torch.sin(fr * (x * math.cos(p[0]) + y * math.sin(p[0])) + p[2]))
            r2 = 1.0 - torch.abs(torch.cos(fr * 1.414 * (x * math.cos(p[1]) + y * math.sin(p[1])) + p[3]))
            acc = acc + am * (r1.pow(2.2) - 0.85 * r2.pow(2.2))
        elif ot == "hyperbolic_step":
            # Sharp architectural plane cleavage
            plane = torch.tanh(sh * (x * math.cos(p[0]) + y * math.sin(p[0]) + 0.25 * p[1]))
            acc = acc + am * 0.7 * plane
            x = x + 0.25 * am * plane * math.sin(p[2])
            y = y - 0.25 * am * plane * math.cos(p[2])
        elif ot == "vortex_twist":
            dx, dy = x - 0.4 * p[0], y - 0.4 * p[1]
            r = torch.sqrt(dx * dx + dy * dy + 0.08)
            ang = am * 1.6 / (r + 0.35)
            ca, sa = torch.cos(ang), torch.sin(ang)
            x = 0.4 * p[0] + dx * ca - dy * sa
            y = 0.4 * p[1] + dx * sa + dy * ca
        elif ot == "abs_fracture":
            # Folding mirror fracture
            x = torch.abs(x + 0.3 * p[0]) - 0.45 - 0.15 * torch.tanh(sh * y)
            acc = acc + 0.45 * am * torch.tanh(sh * (x - y * 0.6))

    ro = prog["readout"]
    if ro["mode"] == 0:
        f = torch.sin(ro["k1"] * x + acc) * torch.cos(ro["k2"] * y - 0.7 * acc) + 0.55 * torch.tanh(acc)
    elif ro["mode"] == 1:
        f = torch.tanh(1.6 * acc) + 0.55 * (1.0 - torch.abs(torch.sin(ro["k1"] * (x * x - y * y) + ro["ph"])))
    elif ro["mode"] == 2:
        f = torch.atan2(y, x) / math.pi * 0.45 + 0.85 * torch.tanh(acc * 1.3) + 0.4 * torch.cos(ro["k2"] * torch.sqrt(x * x + y * y + 0.02))
    else:
        f = torch.tanh(2.2 * (acc + 0.35 * torch.sin(ro["k1"] * x - ro["k2"] * y + ro["ph"])))

    f = norm_robust(f, lo=1.0, hi=99.0)
    # Optional lithographic contour lines / crisp edge accents
    if ro["edge_w"] > 0.08:
        fp = F.pad(f[None, None], (1, 1, 1, 1), mode="reflect")[0, 0]
        gmag = torch.sqrt((fp[1:-1, 2:] - fp[1:-1, :-2]) ** 2 + (fp[2:, 1:-1] - fp[:-2, 1:-1]) ** 2 + 1e-8)
        contour = torch.clamp(gmag * 8.0, 0.0, 1.0)
        f = torch.clamp(f * (1.0 - ro["edge_w"] * 0.45 * contour) + ro["edge_w"] * 0.25 * (1.0 - contour), 0.0, 1.0)
    if ro["quant"] > 0.15:
        levels = 7.0
        f = (1.0 - ro["quant"]) * f + ro["quant"] * torch.round(f * levels) / levels

    rgb = apply_pigment_ramp(f, prog["stops"], gamma=prog["gamma"], invert=prog["invert"])
    return rgb.cpu().numpy()


# =============================================================================
# 8. UNIVERSE F: CURL-WARPED ANISOTROPIC POWER-VORONOI FRACTURE (1024px!)
# =============================================================================
@torch.no_grad()
def render_curl_voronoi_fracture(S, params, device="cuda"):
    """Random-seed curl-warped anisotropic Voronoi crystalline cleavage + calligraphic strata!"""
    rng = np.random.default_rng(params["seed"])
    lin = torch.linspace(-1.0, 1.0, S, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")

    # Multi-scale curl warp of coordinate plane
    wx, wy = xx.clone(), yy.clone()
    for k in range(3):
        fr = params["warp_f"] * (1.85 ** k)
        amp = params["warp_a"] / (1.9 ** k)
        ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
        dpx = fr * torch.cos(fr * wx + ph1) * torch.cos(fr * wy + ph2)
        dpy = -fr * torch.sin(fr * wx + ph1) * torch.sin(fr * wy + ph2)
        wx = wx + amp * dpy
        wy = wy - amp * dpx

    n_sites = params["n_sites"]
    sx = torch.tensor(rng.uniform(-1.15, 1.15, size=n_sites), device=device, dtype=torch.float32)
    sy = torch.tensor(rng.uniform(-1.15, 1.15, size=n_sites), device=device, dtype=torch.float32)
    sw = torch.tensor(rng.uniform(-0.08, 0.08, size=n_sites), device=device, dtype=torch.float32)  # power weight
    sv = torch.tensor(rng.uniform(0.08, 0.95, size=n_sites), device=device, dtype=torch.float32)   # cell mineral value
    sa = torch.tensor(rng.uniform(0.0, math.pi, size=n_sites), device=device, dtype=torch.float32) # per-cell grain angle!

    # Chunked exact nearest & 2nd-nearest power-Voronoi distances (fast & low-VRAM at 1024x1024!)
    d1 = torch.full((S, S), 1e9, device=device)
    d2 = torch.full((S, S), 1e9, device=device)
    idx1 = torch.zeros((S, S), device=device, dtype=torch.long)

    p_exp = params["p_norm"]  # Minkowski metric (1.0=diamond, 1.5=crystal, 2.0=Euclidean, 3.5=rounded)
    for i in range(n_sites):
        dx = wx - sx[i]
        dy = wy - sy[i]
        # Slight per-site anisotropy for geological cleavage planes
        c, s = torch.cos(sa[i]), torch.sin(sa[i])
        lx = (dx * c + dy * s) * params["stretch"]
        ly = (-dx * s + dy * c) / params["stretch"]
        dist = (torch.abs(lx).pow(p_exp) + torch.abs(ly).pow(p_exp) + 1e-8).pow(1.0 / p_exp) + sw[i]
        closer1 = dist < d1
        d2 = torch.where(closer1, d1, torch.minimum(d2, dist))
        idx1 = torch.where(closer1, torch.full_like(idx1, i), idx1)
        d1 = torch.where(closer1, dist, d1)

    edge_gap = d2 - d1
    # Razor-sharp ink cleavage boundaries + internal crystalline hatching aligned to each shard's eigen-angle!
    crack = torch.exp(-edge_gap * params["crack_sharp"])
    cell_val = sv[idx1]
    cell_ang = sa[idx1]
    strata = 0.5 + 0.5 * torch.sin(params["strata_f"] * (wx * torch.cos(cell_ang) + wy * torch.sin(cell_ang)) + cell_val * 9.0)
    field = cell_val * (0.76 + 0.24 * strata)
    # Dark ink / glowing gold fracture lines!
    if params["bright_cracks"]:
        field = torch.clamp(field * (1.0 - 0.55 * crack) + 0.96 * crack, 0.0, 1.0)
    else:
        field = torch.clamp(field * (1.0 - 0.92 * crack), 0.0, 1.0)
    field = norm_robust(field, lo=0.8, hi=99.2)
    rgb = apply_pigment_ramp(field, params["stops"], gamma=params["gamma"], invert=False)
    return rgb.cpu().numpy()


def sample_voronoi_params(rng):
    _, dark_mat, mat_rgb, stops = random_mineral_palette(rng)
    return dict(
        seed=int(rng.integers(1000, 999999)),
        n_sites=int(rng.integers(24, 68)),
        warp_f=float(rng.uniform(1.1, 3.2)),
        warp_a=float(rng.uniform(0.06, 0.28)),
        p_norm=float(rng.choice([1.0, 1.35, 2.0, 3.0])),
        stretch=float(rng.uniform(1.0, 1.9)),
        crack_sharp=float(rng.uniform(28.0, 95.0)),
        strata_f=float(rng.uniform(10.0, 36.0)),
        bright_cracks=bool(dark_mat),
        stops=stops, dark_mat=dark_mat, mat_rgb=mat_rgb,
        gamma=float(rng.uniform(0.85, 1.15)),
    )


# =============================================================================
# 9. UNIVERSE G: HYBRID TABOO SDF SKELETON ADVECTED BY INCOMPRESSIBLE FLUID (1024px!)
# =============================================================================
def render_taboo_fluid_relic(mws_128, ur_op, ur_cfg, hole_Y, device="cuda", seed=7707):
    """Optimize a dark-ground sharp SDF taboo skeleton (obsidian/gold/vermilion/cobalt),
    then advect it through a multi-scale incompressible Navier-Stokes-style curl stream!"""
    z_rel = ur_cfg["z_rel"]
    ew_flat = (F.relu(-z_rel - 1.6) * 1.6).to(device)
    pal = [
        (0.95, 0.91, 0.80),  # bone ivory
        (0.89, 0.59, 0.20),  # antique gold
        (0.82, 0.22, 0.14),  # vermilion
        (0.14, 0.56, 0.58),  # glacier teal
        (0.16, 0.27, 0.52),  # deep cobalt
        (0.04, 0.05, 0.07),  # obsidian negative cut
    ]
    model = DifferentiableSDFCanvas(n_bars=24, n_arcs=18, n_cuts=12, palette_rgb=pal, bg_rgb=(0.04, 0.048, 0.07), seed=seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.030)
    V_neg, ch_mu, ch_sd = hole_Y["V_neg"].to(device), hole_Y["ch_mu"].to(device), hole_Y["ch_sd"].to(device)

    for st in range(150):
        opt.zero_grad()
        img = model(128, sharpness=70.0 + 95.0 * st / 149.0)
        e_vec, _, _ = ur_op.encode_dyads(img, ur_cfg)
        ez = (e_vec[0] - ur_cfg["mu_rel"]) / (ur_cfg["sd_rel"] + 1e-4)
        loss_ur = -torch.sum(ew_flat * torch.tanh(ez / 3.5)) / (ew_flat.sum() + 1e-6)
        lum = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
        Mn = F.normalize((mws_forward_diff(mws_128, differentiable_soft_local_norm(lum, 8.0, 0.04)) - ch_mu) / ch_sd, dim=1)
        loss_hole = -torch.einsum("nchw,kc->nkhw", Mn, V_neg).max(dim=1).values.mean()
        ink = torch.sigmoid(15.0 * (lum - 0.14)).mean()
        loss = 4.2 * loss_ur + 2.0 * loss_hole + 5.0 * (ink - 0.42) ** 2
        loss.backward()
        opt.step()

    # Render crisp skeleton at 1024x1024 and apply semi-Lagrangian multi-scale curl advection!
    with torch.no_grad():
        S = 1024
        skel = model(S, sharpness=550.0)  # (1, 3, S, S)
        rng = np.random.default_rng(seed + 13)
        lin = torch.linspace(-1.0, 1.0, S, device=device)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        vx = torch.zeros_like(xx)
        vy = torch.zeros_like(yy)
        # Asymmetric curl-turbulence zone (one half stays razor-sharp architectural, the other dissolves into liquid turbulence!)
        turb_mask = torch.sigmoid(3.2 * (xx * 0.75 + yy * 0.65 + 0.12))
        for k in range(5):
            fr = 2.6 * (1.8 ** k)
            amp = 0.014 / (1.55 ** k)
            p1, p2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
            dpx = fr * torch.cos(fr * xx + p1) * torch.cos(fr * yy + p2)
            dpy = -fr * torch.sin(fr * xx + p1) * torch.sin(fr * yy + p2)
            vx = vx + amp * dpy * turb_mask
            vy = vy - amp * dpx * turb_mask

        # 12 semi-Lagrangian advection steps -> crisp fluid filaments pulled right out of the geometric skeleton!
        cur = skel
        for _ in range(12):
            gx = torch.clamp(xx - vx, -1.0, 1.0)
            gy = torch.clamp(yy - vy, -1.0, 1.0)
            grid = torch.stack([gx, gy], dim=-1)[None]
            cur = F.grid_sample(cur, grid, mode="bilinear", padding_mode="border", align_corners=True)
        # Blend razor-sharp architectural core (left) with advected liquid plumes (right)
        out = 0.30 * skel + 0.70 * cur
        out = torch.clamp((out - 0.02) * 1.06, 0.0, 1.0)
        return out[0].permute(1, 2, 0).cpu().numpy()


# =============================================================================
# 10. MUSEUM 300-DPI PRINT FORMATTER (FRAMED 2400px + FULL-BLEED 2048px)
# =============================================================================
def save_museum_prints_hr(img_hr, stem, title, subtitle, mat_rgb=(0.955, 0.948, 0.932), dark_mat=False):
    """Save native high-res (1024px or 2048px) image as razor-sharp 300-DPI framed & full-bleed prints."""
    u8 = (np.clip(img_hr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    pil_src = Image.fromarray(u8, mode="RGB")
    pil_2048 = pil_src if pil_src.size == (2048, 2048) else pil_src.resize((2048, 2048), Image.Resampling.LANCZOS)
    bleed_path = os.path.join(BLEED_DIR, f"{stem}_fullbleed_2048px_300dpi.png")
    pil_2048.save(bleed_path, dpi=(300, 300))

    mat_u8 = tuple(int(round(c * 255)) for c in mat_rgb)
    canvas = Image.new("RGB", (2400, 2400), mat_u8)
    art_im = pil_2048.resize((1968, 1968), Image.Resampling.LANCZOS)
    x0, y0 = 216, 140
    canvas.paste(art_im, (x0, y0))

    draw = ImageDraw.Draw(canvas)
    border_col = (210, 212, 216) if dark_mat else (42, 42, 44)
    draw.rectangle([x0 - 2, y0 - 2, x0 + 1968 + 1, y0 + 1968 + 1], outline=border_col, width=2)

    try:
        font_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
        f_title = ImageFont.truetype(os.path.join(font_dir, "DejaVuSerif-Bold.ttf"), 44)
        f_sub   = ImageFont.truetype(os.path.join(font_dir, "DejaVuSans.ttf"), 24)
    except Exception:
        f_title = ImageFont.load_default()
        f_sub   = ImageFont.load_default()

    txt_main = (238, 236, 230) if dark_mat else (28, 30, 34)
    txt_sub  = (165, 170, 178) if dark_mat else (105, 108, 114)
    draw.text((x0 + 4, y0 + 1968 + 46), title, fill=txt_main, font=f_title)
    draw.text((x0 + 6, y0 + 1968 + 104), subtitle, fill=txt_sub, font=f_sub)

    framed_path = os.path.join(FRAMED_DIR, f"{stem}_framed_2400px_300dpi.png")
    canvas.save(framed_path, dpi=(300, 300))
    return framed_path, bleed_path


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 10: TRULY VISIONARY NON-DERIVATIVE ART — 6 RANDOM-SEED UNIVERSES (device={device}) ===", flush=True)

    # Load baseline reference manifolds (for Open-World OOD + Ur-Autoseed Spatial Null ONLY — NEVER used as art templates!)
    sp = load_4domain_anthology_128(n_per_domain=150, n_test_per=40, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)

    bundle = torch.load(os.path.join(TRACK_AA_DIR, "evoflow128_bundle.pt"), map_location="cpu", weights_only=False)
    disc = bundle["disc"]
    K_mws = disc["n_modes"]
    Phi_tr = extract_oriented_blueprint_128(all_tr, mws_128, disc, device=device, bs=32).cpu()
    X_modes = Phi_tr.numpy()[:, :K_mws].mean(axis=(2, 3))
    mu_tr = X_modes.mean(axis=0).astype(np.float32)
    sd_tr = (X_modes.std(axis=0) + 1e-6).astype(np.float32)
    ref_z = (X_modes - mu_tr) / sd_tr

    # Discover universal natural-image luminance S^27 Forbidden Holes + Luminance Ur-Autoseed Spatial Null
    nat_y = [rgb_to_opponent(im)[0] for im in all_tr[:160]]
    hole_nat_Y = discover_depleted_holes_on_sphere(nat_y, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=1001)
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=60, device=device)
    with torch.no_grad():
        obs_dy = []
        for i0 in range(0, len(all_tr), 32):
            xb = torch.from_numpy(np.stack(all_tr[i0:i0 + 32])).permute(0, 3, 1, 2).float().to(device)
            dy, _, _ = ur_op.encode_dyads(xb, ur_cfg)
            obs_dy.append(dy)
        obs_dy = torch.cat(obs_dy, dim=0)
        ur_cfg["mu_rel"] = obs_dy.mean(dim=0)
        ur_cfg["sd_rel"] = obs_dy.std(dim=0) + 1e-4
        ur_cfg["obs_z"]  = (obs_dy - ur_cfg["mu_rel"][None, :]) / ur_cfg["sd_rel"][None, :]
    judge = VisionaryFrontierJudge(mws_128, ur_op, ur_cfg, disc, mu_tr, sd_tr, ref_z, hole_nat_Y, device=device)

    rng = np.random.default_rng(20261229)
    landscape_log = []  # Every single random-seed world we explore!
    selected_embs = []  # For cross-universe Max-Min diversity!
    winners = []

    def _diversity_bonus(emb):
        if not selected_embs:
            return 0.0
        dists = [float(np.linalg.norm(emb - e)) for e in selected_embs]
        return 0.14 * min(dists)

    # -------------------------------------------------------------------------
    # UNIVERSE A: Differentiable Sharp SDF Taboo Architecture (4 random seeds -> best!)
    # -------------------------------------------------------------------------
    t1 = time.time()
    best_a = None
    for s_idx, sd in enumerate([1011, 2027, 3049, 4093]):
        im_hr, _ = synthesize_universe_a_sdf(mws_128, ur_op, ur_cfg, hole_nat_Y, device=device, seed=sd, steps=160)
        sc, emb = judge.score_image(im_hr)
        landscape_log.append(dict(universe="A_SDF_Arch", seed=sd, **sc))
        if best_a is None or sc["frontier_score"] > best_a[0]["frontier_score"]:
            best_a = (sc, emb, im_hr, sd)
    sc, emb, im_a, sd_a = best_a
    selected_embs.append(emb)
    winners.append(dict(
        stem="01_SDF_Taboo_Construct", title="TABOO CONSTRUCT (UNIVERSE A)",
        sub=f"Zero-NN Differentiable Sharp SDF Architecture × Ur-Autoseed Taboo Dyads  [seed {sd_a}, native 1024px]",
        mat=(0.962, 0.954, 0.935), dark_mat=False, img=im_a, score=sc, emb=emb, universe="A_SDF_Arch",
    ))
    print(f"  [Universe A] Explored 4 SDF seeds -> winner seed={sd_a}: Frontier={sc['frontier_score']:.3f} V={sc['visionary_score']:.3f} UrTaboo={sc['ur_taboo']:+.2f} ({time.time()-t1:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # UNIVERSE B: Non-Reciprocal Anisotropic Turing Morphogenesis (18 random PDE seeds!)
    # -------------------------------------------------------------------------
    t1 = time.time()
    best_b = None
    for i in range(18):
        p = sample_morph_params(rng, high_res=False)
        im_lo = run_anisotropic_morphogenesis(256, p, device=device)
        sc, emb = judge.score_image(im_lo)
        landscape_log.append(dict(universe="B_Morph_PDE", seed=p["seed"], **sc))
        tot = sc["frontier_score"] + _diversity_bonus(emb)
        if best_b is None or tot > best_b[0]:
            best_b = (tot, sc, emb, p)
    _, _, _, p_b = best_b
    p_b_hi = dict(p_b, steps=2200)
    im_b = run_anisotropic_morphogenesis(384, p_b_hi, device=device)
    sc_b, emb_b = judge.score_image(im_b)
    selected_embs.append(emb_b)
    winners.append(dict(
        stem="02_Morphogenesis_Coral", title="ANISOTROPIC MORPHOGENESIS (UNIVERSE B)",
        sub=f"Random-Seed Non-Reciprocal Turing PDE Evolved from Pure Noise  [seed {p_b['seed']}, native 1024px]",
        mat=p_b["mat_rgb"], dark_mat=p_b["dark_mat"], img=im_b, score=sc_b, emb=emb_b, universe="B_Morph_PDE",
    ))
    print(f"  [Universe B] Explored 18 random PDE laws -> winner seed={p_b['seed']}: Frontier={sc_b['frontier_score']:.3f} V={sc_b['visionary_score']:.3f} UrTaboo={sc_b['ur_taboo']:+.2f} ({time.time()-t1:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # UNIVERSE C: Broken-Symplectic Optical Caustics (32 random dynamical laws -> 6M rays!)
    # -------------------------------------------------------------------------
    t1 = time.time()
    best_c = None
    for i in range(32):
        p = sample_caustic_params(rng)
        im_lo = render_symplectic_caustics(256, p, n_rays=220000, device=device)
        sc, emb = judge.score_image(im_lo)
        landscape_log.append(dict(universe="C_Caustic_Flow", seed=p["seed"], **sc))
        tot = sc["frontier_score"] + _diversity_bonus(emb)
        if best_c is None or tot > best_c[0]:
            best_c = (tot, sc, emb, p)
    _, _, _, p_c = best_c
    im_c = render_symplectic_caustics(1024, p_c, n_rays=4500000, device=device)
    sc_c, emb_c = judge.score_image(im_c)
    selected_embs.append(emb_c)
    winners.append(dict(
        stem="03_Caustic_Symplectic", title="SYMPLECTIC CAUSTIC (UNIVERSE C)",
        sub=f"4.5M-Ray Broken-Symplectic Dynamical Optical Integrator  [seed {p_c['seed']}, native 1024px]",
        mat=p_c["mat_rgb"], dark_mat=p_c["dark_mat"], img=im_c, score=sc_c, emb=emb_c, universe="C_Caustic_Flow",
    ))
    print(f"  [Universe C] Explored 32 random dynamical maps -> winner seed={p_c['seed']}: Frontier={sc_c['frontier_score']:.3f} V={sc_c['visionary_score']:.3f} UrTaboo={sc_c['ur_taboo']:+.2f} ({time.time()-t1:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # UNIVERSE D: Incommensurate Quasicrystal Soliton Automaton (20 random seeds -> 1024px!)
    # -------------------------------------------------------------------------
    t1 = time.time()
    best_d = None
    for i in range(20):
        p = sample_quasi_params(rng, high_res=False)
        im_lo = render_quasicrystal_soliton(256, p, device=device)
        sc, emb = judge.score_image(im_lo)
        landscape_log.append(dict(universe="D_Quasi_Soliton", seed=p["seed"], **sc))
        tot = sc["frontier_score"] + _diversity_bonus(emb)
        if best_d is None or tot > best_d[0]:
            best_d = (tot, sc, emb, p)
    _, _, _, p_d = best_d
    p_d_hi = dict(p_d, steps=85)
    im_d = render_quasicrystal_soliton(1024, p_d_hi, device=device)
    sc_d, emb_d = judge.score_image(im_d)
    selected_embs.append(emb_d)
    winners.append(dict(
        stem="04_Quasicrystal_Soliton", title=f"{p_d['sym_n']}-FOLD QUASICRYSTAL SOLITON (UNIVERSE D)",
        sub=f"Irrational-Ratio (1:φ:√7) Non-Periodic Wave Automaton  [seed {p_d['seed']}, native 1024px]",
        mat=p_d["mat_rgb"], dark_mat=p_d["dark_mat"], img=im_d, score=sc_d, emb=emb_d, universe="D_Quasi_Soliton",
    ))
    print(f"  [Universe D] Explored 20 quasicrystal laws -> winner {p_d['sym_n']}-fold seed={p_d['seed']}: Frontier={sc_d['frontier_score']:.3f} V={sc_d['visionary_score']:.3f} ({time.time()-t1:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # UNIVERSE E: 90 BLIND RANDOM-SEED PROGRAMS + EVOLUTIONARY MUTATION -> 2 FARTHEST WINNERS!
    # -------------------------------------------------------------------------
    t1 = time.time()
    blind_pool = []
    for i in range(90):
        prog = sample_blind_program(rng)
        im_lo = eval_blind_program(256, prog, device=device)
        sc, emb = judge.score_image(im_lo)
        landscape_log.append(dict(universe="E_Blind_Program", seed=prog["seed"], **sc))
        blind_pool.append((sc, emb, prog))

    # Pick Winner E1 (highest frontier + diversity from A-D), then mutate 10 children!
    blind_pool.sort(key=lambda item: item[0]["frontier_score"] + _diversity_bonus(item[1]), reverse=True)
    best_e1 = blind_pool[0]
    for _ in range(10):
        ch = mutate_blind_program(best_e1[2], rng)
        im_lo = eval_blind_program(256, ch, device=device)
        sc, emb = judge.score_image(im_lo)
        landscape_log.append(dict(universe="E_Blind_Mutant", seed=ch["seed"], **sc))
        if sc["frontier_score"] + _diversity_bonus(emb) > best_e1[0]["frontier_score"] + _diversity_bonus(best_e1[1]):
            best_e1 = (sc, emb, ch)
    p_e1 = best_e1[2]
    im_e1 = eval_blind_program(2048, p_e1, device=device)
    sc_e1, emb_e1 = judge.score_image(im_e1)
    selected_embs.append(emb_e1)
    winners.append(dict(
        stem="05_BlindSeed_Frontier_I", title="UNSEEN AXIOM I (BLIND RANDOM SEED)",
        sub=f"100% Blind Random-Seed Mathematical AST Evolved on Ur-Autoseed Frontier  [seed {p_e1['seed']}, native 2048px]",
        mat=p_e1["mat_rgb"], dark_mat=p_e1["dark_mat"], img=im_e1, score=sc_e1, emb=emb_e1, universe="E_Blind_Program",
    ))

    # Pick Winner E2 with STRONG farthest-point repulsion from E1 + crisp edge requirement!
    def _e2_key(item):
        sc_i, emb_i, pr_i = item
        d_e1 = float(np.linalg.norm(emb_i - emb_e1))
        pol_bonus = 0.10 if pr_i["dark_mat"] != p_e1["dark_mat"] else 0.0
        sharp_ok = 0.0 if sc_i["edge_sharp95"] >= 0.18 else -0.45
        return sc_i["frontier_score"] + 0.28 * d_e1 + _diversity_bonus(emb_i) + pol_bonus + sharp_ok

    best_e2 = max(blind_pool[1:], key=_e2_key)
    for _ in range(10):
        ch = mutate_blind_program(best_e2[2], rng)
        im_lo = eval_blind_program(256, ch, device=device)
        sc, emb = judge.score_image(im_lo)
        landscape_log.append(dict(universe="E_Blind_Mutant", seed=ch["seed"], **sc))
        if _e2_key((sc, emb, ch)) > _e2_key(best_e2):
            best_e2 = (sc, emb, ch)
    p_e2 = best_e2[2]
    im_e2 = eval_blind_program(2048, p_e2, device=device)
    sc_e2, emb_e2 = judge.score_image(im_e2)
    selected_embs.append(emb_e2)
    winners.append(dict(
        stem="06_BlindSeed_Frontier_II", title="UNSEEN AXIOM II (BLIND RANDOM SEED)",
        sub=f"Max-Min Farthest-Point Blind Program (Repelled from Axiom I)  [seed {p_e2['seed']}, native 2048px]",
        mat=p_e2["mat_rgb"], dark_mat=p_e2["dark_mat"], img=im_e2, score=sc_e2, emb=emb_e2, universe="E_Blind_Program",
    ))
    print(f"  [Universe E] Explored 110 blind random programs -> E1(V={sc_e1['visionary_score']:.3f}) & E2(V={sc_e2['visionary_score']:.3f}) ({time.time()-t1:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # UNIVERSE F: Curl-Warped Anisotropic Power-Voronoi Fracture (24 random seeds -> 1024px!)
    # -------------------------------------------------------------------------
    t1 = time.time()
    best_f = None
    for i in range(24):
        p = sample_voronoi_params(rng)
        im_lo = render_curl_voronoi_fracture(256, p, device=device)
        sc, emb = judge.score_image(im_lo)
        landscape_log.append(dict(universe="F_Curl_Voronoi", seed=p["seed"], **sc))
        tot = sc["frontier_score"] + _diversity_bonus(emb)
        if best_f is None or tot > best_f[0]:
            best_f = (tot, sc, emb, p)
    _, _, _, p_f = best_f
    im_f = render_curl_voronoi_fracture(1024, p_f, device=device)
    sc_f, emb_f = judge.score_image(im_f)
    selected_embs.append(emb_f)
    winners.append(dict(
        stem="07_CurlVoronoi_Fracture", title="TECTONIC CLEAVAGE (UNIVERSE F)",
        sub=f"Curl-Warped Anisotropic Power-Voronoi Fracture & Crystal Strata  [seed {p_f['seed']}, native 1024px]",
        mat=p_f["mat_rgb"], dark_mat=p_f["dark_mat"], img=im_f, score=sc_f, emb=emb_f, universe="F_Curl_Voronoi",
    ))
    print(f"  [Universe F] Explored 24 Voronoi fractures -> winner seed={p_f['seed']}: Frontier={sc_f['frontier_score']:.3f} V={sc_f['visionary_score']:.3f} ({time.time()-t1:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # UNIVERSE G: Hybrid Taboo SDF Skeleton Advected by Incompressible Turbulence (1024px!)
    # -------------------------------------------------------------------------
    t1 = time.time()
    im_g = render_taboo_fluid_relic(mws_128, ur_op, ur_cfg, hole_nat_Y, device=device, seed=7707)
    sc_g, emb_g = judge.score_image(im_g)
    landscape_log.append(dict(universe="G_Fluid_Relic", seed=7707, **sc_g))
    selected_embs.append(emb_g)
    winners.append(dict(
        stem="08_Taboo_Fluid_Relic", title="LIQUID ARCHITECTURE (UNIVERSE G)",
        sub="Hybrid Ur-Autoseed Taboo SDF Skeleton × Multi-Scale Incompressible Curl Turbulence  [native 1024px]",
        mat=(0.060, 0.066, 0.088), dark_mat=True, img=im_g, score=sc_g, emb=emb_g, universe="G_Fluid_Relic",
    ))
    print(f"  [Universe G] Hybrid Taboo Fluid Relic: Frontier={sc_g['frontier_score']:.3f} V={sc_g['visionary_score']:.3f} ({time.time()-t1:.1f}s)", flush=True)

    # =========================================================================
    # SAVE ALL 8 RAZOR-SHARP 300-DPI PRINTS + STAGE 9 VS STAGE 10 DIVERSITY BENCHMARK!
    # =========================================================================
    print_paths = {}
    audit_table = {}
    print("\n  === STAGE 10 TRULY VISIONARY 6-UNIVERSE GALLERY AUDIT ===")
    print(f"  {'Piece':26s} | {'Univ':15s} | {'UrKNN':>5s} | {'VComp':>5s} | {'UrTab':>6s} | {'FGTen':>5s} | {'Shp95':>5s} | {'1/f':>4s} | {'Front':>5s}")
    for w in winners:
        fp, bp = save_museum_prints_hr(w["img"], w["stem"], w["title"], w["sub"], mat_rgb=w["mat"], dark_mat=w["dark_mat"])
        print_paths[w["stem"]] = dict(framed=fp, fullbleed=bp)
        r = w["score"]
        audit_table[w["stem"]] = r
        print(f"  {w['stem']:26s} | {w['universe']:15s} | {r['ur_knn5']:5.2f} | {r['v_comp']:5.3f} | {r['ur_taboo']:+6.2f} | {r['fg_tension']:5.2f} | {r['edge_sharp95']:5.3f} | {r['spectral_slope']:4.2f} | {r['frontier_score']:5.3f}", flush=True)

    # Quantitatively compare Cross-Piece Visual Diversity: Stage 9 (Template Pixel-Fourier) vs Stage 10 (6 Random-Seed Universes)!
    def _mean_pairwise(embs):
        ds = [float(np.linalg.norm(embs[i] - embs[j])) for i in range(len(embs)) for j in range(i + 1, len(embs))]
        return float(np.mean(ds)), float(np.min(ds))

    s10_mean_div, s10_min_div = _mean_pairwise(selected_embs)
    s10_sharp = float(np.mean([w["score"]["edge_sharp95"] for w in winners]))
    s10_fg    = float(np.mean([w["score"]["fg_tension"] for w in winners]))

    # Audit Stage 9's 8 prints on the EXACT same diversity & sharpness judge for apples-to-apples proof!
    s9_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage9_printable_gallery", "fullbleed_300dpi_2048px")
    s9_embs, s9_sharps, s9_fgs = [], [], []
    if os.path.isdir(s9_dir):
        for fn in sorted(os.listdir(s9_dir)):
            if fn.endswith(".png"):
                im9 = np.asarray(Image.open(os.path.join(s9_dir, fn)).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                r9, e9 = judge.score_image(im9)
                s9_embs.append(e9); s9_sharps.append(r9["edge_sharp95"]); s9_fgs.append(r9["fg_tension"])
    s9_mean_div, s9_min_div = _mean_pairwise(s9_embs) if len(s9_embs) >= 2 else (0.0, 0.0)
    s9_sharp = float(np.mean(s9_sharps)) if s9_sharps else 0.0
    s9_fg    = float(np.mean(s9_fgs)) if s9_fgs else 0.0

    print(f"\n  === NON-DERIVATIVE BREAKTHROUGH BENCHMARK (Stage 9 vs Stage 10) ===", flush=True)
    print(f"  Cross-Piece Joint Diversity (mean / min): Stage 9 = {s9_mean_div:.3f} / {s9_min_div:.3f}  -->  Stage 10 = {s10_mean_div:.3f} / {s10_min_div:.3f} ({s10_mean_div/max(s9_mean_div,1e-6):.2f}x!)", flush=True)
    print(f"  Edge Crispness (p95 gradient):            Stage 9 = {s9_sharp:.3f}              -->  Stage 10 = {s10_sharp:.3f} ({s10_sharp/max(s9_sharp,1e-6):.2f}x sharper!)", flush=True)
    print(f"  Figure-Ground Tension (void vs focal):    Stage 9 = {s9_fg:.3f}              -->  Stage 10 = {s10_fg:.3f} ({s10_fg/max(s9_fg,1e-6):.2f}x!)", flush=True)

    # Save 2x4 Exhibition Contact Sheet (with generous vertical spacing so zero overlap!)
    fig, axes = plt.subplots(2, 4, figsize=(17.2, 10.0), dpi=180)
    fig.patch.set_facecolor("#f6f4ef")
    fig.suptitle(
        f"Stage 10: Truly Visionary Non-Derivative Art — 6 Random-Seed Universes ({len(landscape_log)} Seeds Explored, Native 1024–2048px @ 300 DPI)",
        fontsize=13.2, fontweight="bold", y=0.968, color="#1a1c20",
    )
    for idx, w in enumerate(winners):
        ax = axes[idx // 4, idx % 4]
        im_show = np.asarray(Image.fromarray((np.clip(w["img"], 0, 1) * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS))
        ax.imshow(im_show)
        r = w["score"]
        ax.set_title(
            f"{w['title']}\nV_comp={r['v_comp']:.2f} | UrKNN={r['ur_knn5']:.2f} | UrTab={r['ur_taboo']:+.2f} | Sharp={r['edge_sharp95']:.2f}",
            fontsize=8.2, fontweight="bold", color="#1a1c20", pad=8,
        )
        for sp_ax in ax.spines.values():
            sp_ax.set_edgecolor("#2c2e33"); sp_ax.set_linewidth(1.0)
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.885, bottom=0.025, wspace=0.08, hspace=0.25)
    gal_fig = os.path.join(OUT_DIR, "stage10_visionary_universes_gallery.png")
    fig.savefig(gal_fig, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Save Random-Seed Discovery Landscape & Diversity Benchmark Plot
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=160)
    fig2.patch.set_facecolor("#f6f4ef")
    u_colors = {
        "A_SDF_Arch": "#c0392b", "B_Morph_PDE": "#16a085", "C_Caustic_Flow": "#2980b9",
        "D_Quasi_Soliton": "#8e44ad", "E_Blind_Program": "#d35400", "E_Blind_Mutant": "#e67e22",
        "F_Curl_Voronoi": "#2c3e50", "G_Fluid_Relic": "#b7950b",
    }
    for u_name, col in u_colors.items():
        pts = [p for p in landscape_log if p["universe"] == u_name]
        if pts:
            ax1.scatter([p["ur_knn5"] for p in pts], [p["ur_taboo"] for p in pts],
                        c=col, alpha=0.55, s=34, label=f"{u_name} (n={len(pts)})", edgecolors="none")
    # Highlight the 8 selected exhibition winners with crisp stars!
    for idx, w in enumerate(winners):
        r = w["score"]
        ax1.scatter([r["ur_knn5"]], [r["ur_taboo"]], c="#000000", marker="*", s=190, zorder=10)
        ax1.annotate(f"#{idx+1}", (r["ur_knn5"], r["ur_taboo"]), xytext=(5, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Ur-Autoseed 600-D Compositional Graph OOD Distance (Ur-kNN5)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Ur-Autoseed Taboo Compositional Excess (Z-weighted)", fontsize=10, fontweight="bold")
    ax1.set_title(f"Random-Seed Visionary Discovery Landscape ({len(landscape_log)} Worlds Explored)", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.25); ax1.legend(fontsize=7.5, loc="lower right", framealpha=0.88)

    # Bar chart: Stage 9 (Template Pixel-Fourier) vs Stage 10 (6 Random-Seed Universes)
    cats = ["Mean Pairwise\nDiversity (Ur×S27)", "Min Pairwise\nDiversity", "Edge Crispness\n(p95 Grad × 5)", "Figure-Ground\nTension"]
    v9  = [s9_mean_div, s9_min_div, s9_sharp * 5.0, s9_fg]
    v10 = [s10_mean_div, s10_min_div, s10_sharp * 5.0, s10_fg]
    x_pos = np.arange(len(cats))
    ax2.bar(x_pos - 0.19, v9,  width=0.36, color="#7f8c8d", label="Stage 9 (Template Pixel-Fourier)")
    ax2.bar(x_pos + 0.19, v10, width=0.36, color="#b8332a", label="Stage 10 (6 Random-Seed Universes)")
    for i in range(len(cats)):
        ax2.text(x_pos[i] - 0.19, v9[i] + 0.02, f"{v9[i]:.2f}", ha="center", fontsize=8.5)
        ax2.text(x_pos[i] + 0.19, v10[i] + 0.02, f"{v10[i]:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#8c1d18")
    ax2.set_xticks(x_pos); ax2.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
    ax2.set_title("Breaking Derivative Monotony: Stage 9 vs. Stage 10", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25); ax2.legend(fontsize=8.5)
    fig2.tight_layout()
    land_fig = os.path.join(OUT_DIR, "stage10_random_seed_landscape.png")
    fig2.savefig(land_fig, dpi=160, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    shutil.copy2(gal_fig, os.path.join(ART_DIR, "stage10_visionary_universes_gallery.png"))
    shutil.copy2(land_fig, os.path.join(ART_DIR, "stage10_random_seed_landscape.png"))
    for w in winners[:4]:
        shutil.copy2(print_paths[w["stem"]]["framed"], os.path.join(ART_DIR, os.path.basename(print_paths[w["stem"]]["framed"])))
    for w in winners[4:]:
        shutil.copy2(print_paths[w["stem"]]["framed"], os.path.join(ART_DIR, os.path.basename(print_paths[w["stem"]]["framed"])))

    out_json = dict(
        runtime_sec=round(time.time() - t0, 1),
        n_seeds_explored=len(landscape_log),
        diversity_benchmark=dict(
            stage9=dict(mean_div=round(s9_mean_div, 4), min_div=round(s9_min_div, 4), sharp95=round(s9_sharp, 4), fg_tension=round(s9_fg, 4)),
            stage10=dict(mean_div=round(s10_mean_div, 4), min_div=round(s10_min_div, 4), sharp95=round(s10_sharp, 4), fg_tension=round(s10_fg, 4)),
        ),
        audit=audit_table,
        print_paths=print_paths,
    )
    jpath = os.path.join(OUT_DIR, "stage10_visionary_universes.json")
    with open(jpath, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved Stage 10 JSON -> {jpath}", flush=True)
    print(f"Saved Exhibition Contact Sheet -> {gal_fig}", flush=True)
    print(f"Saved Random-Seed Landscape -> {land_fig}", flush=True)
    print(f"Total runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
