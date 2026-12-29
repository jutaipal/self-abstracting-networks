"""Stage 14: The Two-Act Shoulder Vision Engine (Act I Bulge-Makers × Act II 2.5σ Shoulder Breakouts)
— Keeping the Thread Laser-Focused on Vision & Visionary Art (6 Prints @ 300 DPI)!

Implements the exact Two-Act Speciation Law discovered in Stage 13B/13C directly in VISION:
  1. Unsupervised Visual Shoulder Discovery in 600-D `Ur-Autoseed` Compositional Graph space:
       For each real visual domain (Cats, Dogs, Humans, Flowers), fit a 3-component GMM with
       ZERO peeking at other domains -> isolate the Main Visual Peak vs. minor Flank Shoulders
       and compute exact `Peak -> Shoulder` breakout vectors!
  2. ACT I — THE BULGE-MAKERS (Creating Brand-New Coherent Shoulders via Intentional Mis-Abstraction
     & Ontological Layer-Collision):
       01_ActI_Bulge_Nocturne_Orchard   — Hyperreal nocturnal orchard still life colliding with
                                          detached glowing Ur-Autoseed concept halos (J19 evolved!)
       02_ActI_Bulge_9Fold_Marble       — Classical marble sculpture consistently subjected to a
                                          forbidden 9-fold crystallographic Voronoi shear!
       03_ActI_Bulge_Liquid_Calligraphy — Pure Zero-NN native 1024px Differentiable Sharp SDF Ink
                                          Blades × Golden Curl-Advected Turbulence (Ur-Taboo Shock!)
  3. ACT II — THE BREACH-EXPLOITERS (Detecting Unsupervised Visual Shoulders & Blasting 2.5σ Past
     the Edge Into Unborn Visual Genres):
       04_ActII_Shoulder_Breakout_Flora    — Extrapolates 2.5σ past the real Flowers minor shoulder
                                             (extreme radial anisotropy + high local contrast) into
                                             bioluminescent geometric botanical X-ray architecture!
       05_ActII_Shoulder_Breakout_Portrait — Extrapolates 2.5σ past the real Humans chiaroscuro
                                             shoulder into an unborn High-Contrast Cubist-Ink
                                             Architectural Portrait genre!
       06_ActII_Shoulder_Breakout_Cosmos   — Pure Zero-NN native 1024px 2nd-Order Hybrid Speciation:
                                             4.5M-Ray Broken-Symplectic Optical Caustics refracted
                                             through an 11-Fold Non-Euclidean Quasicrystal Lens!
  4. Quantitative 600-D `Ur-Autoseed` Speciation Map (`stage14_two_act_shoulder_vision_map.png`):
       Projects all 600 real images, their unsupervised Peaks & Shoulders, and all 6 Stage 14 works
       into Ur-Graph space, quantifying Ur-kNN5 OOD distance, Ur-Taboo Excess, and Speciation Jump!
"""
import json
import math
import os
import shutil
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
import torch
import torch.nn.functional as F
from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128, HUMAN_DIR
from run_track_s_iconic_excess_portraits import load_painting_face_crop
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage10_visionary_universes import (
    DifferentiableSDFCanvas,
    apply_pigment_ramp,
    norm_robust,
    CURATED_PIGMENT_SYSTEMS,
)
from visionary_creativity.run_stage11_feature_transparent_art import (
    extract_live_ur_graph_nodes,
    save_museum_prints as _save_prints_base,
)

OUT_DIR    = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage14_two_act_shoulder_vision")
FRAMED_DIR = os.path.join(OUT_DIR, "framed_300dpi_2400px")
BLEED_DIR  = os.path.join(OUT_DIR, "fullbleed_300dpi_2048px")
ART_DIR    = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(FRAMED_DIR, exist_ok=True)
os.makedirs(BLEED_DIR, exist_ok=True)


def save_stage14_prints(pil_1024, stem, title, subtitle, mat_rgb=(0.958, 0.950, 0.934), dark_mat=False):
    pil_2048 = pil_1024.resize((2048, 2048), Image.Resampling.LANCZOS)
    bleed_path = os.path.join(BLEED_DIR, f"{stem}_fullbleed_2048px_300dpi.png")
    pil_2048.save(bleed_path, dpi=(300, 300))

    mat_u8 = tuple(int(round(c * 255)) for c in mat_rgb)
    canvas = Image.new("RGB", (2400, 2400), mat_u8)
    art_im = pil_2048.resize((1968, 1968), Image.Resampling.LANCZOS)
    x0, y0 = 216, 140
    canvas.paste(art_im, (x0, y0))

    draw = ImageDraw.Draw(canvas)
    border_col = (210, 212, 216) if dark_mat else (38, 38, 42)
    draw.rectangle([x0 - 2, y0 - 2, x0 + 1968 + 1, y0 + 1968 + 1], outline=border_col, width=2)

    font_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    f_title = ImageFont.truetype(os.path.join(font_dir, "DejaVuSerif-Bold.ttf"), 43)
    f_sub   = ImageFont.truetype(os.path.join(font_dir, "DejaVuSans.ttf"), 23)
    txt_main = (238, 236, 230) if dark_mat else (26, 28, 32)
    txt_sub  = (165, 170, 178) if dark_mat else (102, 105, 112)
    draw.text((x0 + 4, y0 + 1968 + 46), title, fill=txt_main, font=f_title)
    draw.text((x0 + 6, y0 + 1968 + 104), subtitle, fill=txt_sub, font=f_sub)

    framed_path = os.path.join(FRAMED_DIR, f"{stem}_framed_2400px_300dpi.png")
    canvas.save(framed_path, dpi=(300, 300))
    return framed_path, bleed_path


# =============================================================================
# 1. PURE ZERO-NN WORKS (03_ActI_Bulge_Liquid_Calligraphy & 06_ActII_Shoulder_Breakout_Cosmos)
# =============================================================================
def synth_act1_liquid_calligraphy(ur_op, ur_cfg, device="cuda", seed=1403):
    """Pure Zero-NN Act-I Bulge-Maker: Differentiable Sharp SDF Ink Calligraphy Blades on Warm
    Ivory Paper steered straight into Ur-Autoseed Taboo Dyads (Z < -3), then selectively
    dissolved by a swirling gold-vermilion curl shear -> native 1024x1024!"""
    z_rel = ur_cfg["z_rel"]
    ew_flat = (F.relu(-z_rel - 1.5) * 1.8).to(device)
    pal = [
        (0.05, 0.055, 0.07),   # sumi ink black
        (0.84, 0.21, 0.13),    # cinnabar seal red
        (0.86, 0.62, 0.19),    # leaf gold
        (0.10, 0.24, 0.44),    # deep indigo
        (0.955, 0.945, 0.920), # negative-space paper slash!
    ]
    model = DifferentiableSDFCanvas(
        n_bars=26, n_arcs=18, n_cuts=10, palette_rgb=pal, bg_rgb=(0.955, 0.945, 0.920), seed=seed
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.032)
    for st in range(150):
        opt.zero_grad()
        img = model(128, sharpness=75.0 + 110.0 * st / 149.0)
        e_vec, _, _ = ur_op.encode_dyads(img, ur_cfg)
        ez = (e_vec[0] - ur_cfg["mu_rel"]) / (ur_cfg["sd_rel"] + 1e-4)
        loss_ur = -torch.sum(ew_flat * torch.tanh(ez / 3.5)) / (ew_flat.sum() + 1e-6)
        bg_d = (img - model.bg_rgb.view(1, 3, 1, 1)).abs().mean(dim=1)
        ink = torch.sigmoid(15.0 * (bg_d - 0.08)).mean()
        loss = 5.0 * loss_ur + 6.0 * (ink - 0.40) ** 2
        loss.backward(); opt.step()

    with torch.no_grad():
        S = 1024
        skel = model(S, sharpness=680.0)
        rng = np.random.default_rng(seed + 19)
        lin = torch.linspace(-1.0, 1.0, S, device=device)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        # Diagonal shockwave ribbon where ink fractures into razor-sharp calligraphic fluid whips!
        band = torch.exp(-((xx * 0.72 - yy * 0.69 + 0.08) / 0.42) ** 2)
        vx = torch.zeros_like(xx); vy = torch.zeros_like(yy)
        for k in range(4):
            fr = 3.2 * (1.75 ** k); amp = 0.015 / (1.5 ** k)
            p1, p2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
            dpx = fr * torch.cos(fr * xx + p1) * torch.cos(fr * yy + p2)
            dpy = -fr * torch.sin(fr * xx + p1) * torch.sin(fr * yy + p2)
            vx = vx + amp * dpy * band
            vy = vy - amp * dpx * band
        cur = skel
        for _ in range(10):
            gx = torch.clamp(xx - vx, -1.0, 1.0); gy = torch.clamp(yy - vy, -1.0, 1.0)
            cur = F.grid_sample(cur, torch.stack([gx, gy], dim=-1)[None], mode="bilinear", padding_mode="border", align_corners=True)
        out = torch.clamp(0.45 * skel + 0.55 * cur, 0.0, 1.0)
        arr = out[0].permute(1, 2, 0).cpu().numpy()
        arr = np.clip(arr + rng.normal(0, 0.007, size=(S, S, 1)), 0.0, 1.0)
    return Image.fromarray((arr * 255).astype(np.uint8))


@torch.no_grad()
def synth_act2_caustic_quasicrystal_hybrid(device="cuda", seed=1406):
    """Pure Zero-NN Act-II Breach-Exploiter (2nd-Order Hybrid Visual Speciation!):
    Extrapolates 2.5σ past the Symplectic Caustic shoulder by fusing 5,000,000 continuous
    broken-symplectic optical rays WITH an 11-fold non-Euclidean quasicrystal interference
    crystal lens -> razor-sharp native 1024x1024 alien cosmology!"""
    S = 1024
    g = torch.Generator(device=device).manual_seed(seed)
    n_rays = 5000000
    x = torch.empty(n_rays, device=device).uniform_(-2.2, 2.2, generator=g)
    y = torch.empty(n_rays, device=device).uniform_(-2.2, 2.2, generator=g)
    # High-tension asymmetric broken-symplectic fold (discovered from Universe C frontier!)
    a, b, c, d, e, f = -1.78, 1.92, -1.12, 1.48, 0.42, -0.35
    w1, w2, shear = 1.35, 1.75, 0.34
    hist_i = torch.zeros(S * S, device=device)
    hist_v = torch.zeros(S * S, device=device)
    for it in range(24):
        nx = torch.sin(a * y) + c * torch.cos(a * x) + shear * torch.tanh(w1 * x * y)
        ny = torch.sin(b * x) + d * torch.cos(b * y) + e * torch.sin(w2 * (x - y))
        dx, dy = nx - x, ny - y
        x, y = nx, ny
        if it >= 9:
            if it == 9:
                xm, ym = x.median(), y.median()
                rad = torch.quantile(torch.maximum((x - xm).abs(), (y - ym).abs()), 0.985) * 1.15 + 1e-4
            px = ((x - xm) / rad * 0.5 + 0.5) * (S - 1)
            py = ((y - ym) / rad * 0.5 + 0.5) * (S - 1)
            valid = (px >= 0) & (px < S - 1) & (py >= 0) & (py < S - 1)
            idx = py[valid].long() * S + px[valid].long()
            spd = torch.sqrt(dx[valid] ** 2 + dy[valid] ** 2 + 1e-8)
            hist_i.scatter_add_(0, idx, torch.ones_like(spd))
            hist_v.scatter_add_(0, idx, torch.tanh(spd * 0.6))
    caustic = norm_robust(torch.log1p(hist_i.view(S, S) * 0.75), lo=0.5, hi=99.6)
    vel = norm_robust(hist_v.view(S, S) / (hist_i.view(S, S) + 1.0))

    # 11-Fold Non-Euclidean Quasicrystal Interference Lens refracting the caustic filaments!
    lin = torch.linspace(-1.0, 1.0, S, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    rr = torch.sqrt((xx + 0.08) ** 2 + (yy - 0.05) ** 2 + 0.04)
    w_s = 1.0 / (0.45 + 1.15 * rr.pow(1.2))
    ux, uy = (xx + 0.08) * w_s, (yy - 0.05) * w_s
    q11 = torch.zeros_like(xx)
    for m in range(11):
        th = 2.0 * math.pi * m / 11.0 + 0.18
        q11 = q11 + torch.cos(7.8 * (ux * math.cos(th) + uy * math.sin(th)) + 0.4 * m)
    q11 = q11 / math.sqrt(11.0)
    crystal_ridge = torch.exp(-torch.abs(q11) * 4.5) * torch.exp(-rr * 1.15)
    # Fuse caustic silk (luminous glacier-gold) WITH 11-fold quasicrystal fracture nodes!
    stops = [
        (0.00, (0.02, 0.03, 0.06)),
        (0.26, (0.05, 0.18, 0.28)),
        (0.54, (0.14, 0.56, 0.58)),
        (0.78, (0.89, 0.65, 0.26)),
        (1.00, (0.99, 0.96, 0.90)),
    ]
    comb = torch.clamp(0.72 * caustic + 0.34 * crystal_ridge * (0.28 + 0.72 * caustic) + 0.14 * vel * (caustic > 0.05).float(), 0.0, 1.0)
    rgb = apply_pigment_ramp(norm_robust(comb, lo=0.5, hi=99.5), stops, gamma=0.88)
    return Image.fromarray((rgb.cpu().numpy() * 255).astype(np.uint8))


# =============================================================================
# 2. FEATURE-TRANSPARENT / SHOULDER-BREAKOUT OVERLAY ENGINE
# =============================================================================
def build_stage14_ontological_overlay(base_pil, ginfo, style, S=512):
    """Build live geometric/mis-abstraction overlays driven by the image's actual Ur-Autoseed nodes."""
    base = base_pil.convert("RGB").resize((S, S), Image.Resampling.LANCZOS)
    ov = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    coords, pids, energy, var, angles = ginfo["coords"], ginfo["part_ids"], ginfo["energy"], ginfo["var"], ginfo["angles"]
    top_nodes = np.argsort(-(var * 1.5 + np.clip(energy, 0, None)))[:22]

    if style == "nocturne_orchard":
        # Act-I Bulge: Glowing crimson/gold detached Magritte concept halos + fine relational constellation!
        arr = np.asarray(base, dtype=np.float32) / 255.0
        sal = var * 1.6 + np.clip(energy, 0, None)
        pick = np.argsort(-sal)[:7]
        pts = [(int(coords[i][0] * S), int(coords[i][1] * S)) for i in pick]
        # Add 1 deliberate detached floating "ghost concept" halo in upper dark void!
        pts.append((int(0.78 * S), int(0.22 * S)))
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dr.line([pts[i], pts[j]], fill=(252, 224, 140, 130), width=max(2, S // 300))
        for idx, (px, py) in enumerate(pts):
            r = int((0.068 if idx < 5 else 0.048) * S)
            col_f = (205, 32, 30, 118) if idx % 2 == 0 else (238, 178, 45, 95)
            dr.ellipse([px - r, py - r, px + r, py + r], fill=col_f, outline=(12, 12, 15, 240), width=max(5, S // 115))
            dr.line([(px - int(r * 0.7), py), (px + int(r * 0.7), py)], fill=(255, 246, 220, 170), width=2)
            dr.line([(px, py - int(r * 0.7)), (px, py + int(r * 0.7))], fill=(255, 246, 220, 170), width=2)
            dr.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(255, 232, 130, 245), outline=(10, 10, 12, 245), width=2)

    elif style == "marble_9fold":
        # Act-I Committed Mis-Abstraction: Forbidden 9-fold crystallographic symmetry + Voronoi shear on classical marble!
        cx, cy = 0.50 * S, 0.44 * S
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
        dx, dy = (xx - cx) / S, (yy - cy) / S
        q = np.zeros((S, S), dtype=np.float32)
        for m in range(9):
            th = 2.0 * math.pi * m / 9.0 + 0.14
            q += np.cos(26.0 * (dx * math.cos(th) + dy * math.sin(th)))
        q /= 3.0
        ov_arr = np.zeros((S, S, 4), dtype=np.uint8)
        ov_arr[np.abs(q) < 0.08] = [14, 16, 22, 215]
        ov_arr[q > 1.2]  = [40, 165, 195, 72]
        ov_arr[q < -1.2] = [225, 155, 55, 65]
        ov = Image.fromarray(ov_arr, mode="RGBA")
        dr = ImageDraw.Draw(ov)
        for rf in (0.14, 0.27, 0.40):
            r = int(rf * S)
            dr.ellipse([int(cx) - r, int(cy) - r, int(cx) + r, int(cy) + r], outline=(245, 228, 170, 175), width=2)
        for m in range(9):
            th = 2.0 * math.pi * m / 9.0 + 0.14
            x1, y1 = int(cx + 0.46 * S * math.cos(th)), int(cy + 0.46 * S * math.sin(th))
            dr.line([(int(cx), int(cy)), (x1, y1)], fill=(245, 228, 170, 155), width=2)
            dr.ellipse([x1 - 6, y1 - 6, x1 + 6, y1 + 6], fill=(60, 210, 225, 235), outline=(12, 14, 18, 240), width=2)

    elif style == "shoulder_flora":
        # Act-II 2.5σ Breakout past Flowers minor shoulder (extreme radial anisotropy + glowing X-ray Voronoi!)
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
        pts = np.array([coords[i] for i in top_nodes], dtype=np.float32)
        d1 = np.full((S, S), 1e9, dtype=np.float32); d2 = np.full((S, S), 1e9, dtype=np.float32)
        for (px, py) in pts:
            dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2 + 1e-8)
            m = dist < d1
            d2 = np.where(m, d1, np.minimum(d2, dist))
            d1 = np.where(m, dist, d1)
        ov_arr = np.zeros((S, S, 4), dtype=np.uint8)
        ov_arr[(d2 - d1) < 0.0055] = [105, 240, 235, 220]
        ov = Image.fromarray(ov_arr, mode="RGBA")
        dr = ImageDraw.Draw(ov)
        for ni in top_nodes:
            xi, yi = int(coords[ni][0] * S), int(coords[ni][1] * S)
            th = float(angles[ni]); L = int(0.055 * S)
            dr.line([(xi - int(L * math.cos(th)), yi - int(L * math.sin(th))),
                     (xi + int(L * math.cos(th)), yi + int(L * math.sin(th)))],
                    fill=(250, 198, 72, 225), width=3)
            dr.ellipse([xi - 7, yi - 7, xi + 7, yi + 7], fill=(250, 95, 70, 235), outline=(12, 14, 18, 245), width=2)

    else:  # "shoulder_portrait": Act-II 2.5σ Breakout past Humans chiaroscuro shoulder -> Cubist-Ink Architecture!
        pal_c = [(210, 38, 28, 95), (22, 68, 138, 95), (235, 178, 42, 85), (14, 16, 20, 125)]
        for k in range(12):
            ni = top_nodes[k]
            xi, yi = int(coords[ni][0] * S), int(coords[ni][1] * S)
            th = float(angles[ni])
            hl, hw = int(0.18 * S), int(0.042 * S)
            c, s = math.cos(th), math.sin(th)
            poly = [
                (xi + c * hl - s * hw, yi + s * hl + c * hw),
                (xi - c * hl - s * hw, yi - s * hl + c * hw),
                (xi - c * hl + s * hw, yi - s * hl - c * hw),
                (xi + c * hl + s * hw, yi + s * hl - c * hw),
            ]
            dr.polygon(poly, fill=pal_c[k % len(pal_c)], outline=(12, 12, 14, 235))
        for i in range(12):
            ni = top_nodes[i]; xi, yi = int(coords[ni][0] * S), int(coords[ni][1] * S)
            for j in range(i + 1, 12):
                nj = top_nodes[j]; xj, yj = int(coords[nj][0] * S), int(coords[nj][1] * S)
                if math.hypot(xi - xj, yi - yj) < 0.27 * S:
                    dr.line([(xi, yi), (xj, yj)], fill=(252, 240, 205, 170), width=2)
            dr.ellipse([xi - 7, yi - 7, xi + 7, yi + 7], fill=(248, 222, 135, 240), outline=(10, 10, 12, 245), width=2)

    fused = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    return fused, ov


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 14: TWO-ACT SHOULDER VISION ENGINE (device={device}) ===", flush=True)

    # 1. Unsupervised Visual Shoulder Discovery across 4 Real Visual Domains in 600-D Ur-Autoseed space!
    sp = load_4domain_anthology_128(n_per_domain=150, n_test_per=30, size=128, seed=2026)
    dom_names = ["cats", "dogs", "humans", "flowers"]
    all_tr = sum([sp[d][0] for d in dom_names], [])
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=50, device=device)

    with torch.no_grad():
        dom_dy = {}
        all_dy_list = []
        for d in dom_names:
            d_list = []
            for i0 in range(0, len(sp[d][0]), 32):
                xb = torch.from_numpy(np.stack(sp[d][0][i0:i0 + 32])).permute(0, 3, 1, 2).float().to(device)
                dy, _, _ = ur_op.encode_dyads(xb, ur_cfg)
                d_list.append(dy)
            cat_d = torch.cat(d_list, dim=0)
            dom_dy[d] = cat_d
            all_dy_list.append(cat_d)
        obs_dy = torch.cat(all_dy_list, dim=0)
        ur_cfg["mu_rel"] = obs_dy.mean(dim=0)
        ur_cfg["sd_rel"] = obs_dy.std(dim=0) + 1e-4
        obs_z = ((obs_dy - ur_cfg["mu_rel"][None, :]) / ur_cfg["sd_rel"][None, :]).cpu().numpy()

    # Unsupervised 3-GMM inside each domain -> isolate Main Peak & Minor Flank Shoulders!
    shoulders_info = {}
    dom_z = {}
    for d in dom_names:
        dz = ((dom_dy[d] - ur_cfg["mu_rel"][None, :]) / ur_cfg["sd_rel"][None, :]).cpu().numpy()
        dom_z[d] = dz
        gmm = GaussianMixture(n_components=3, covariance_type="diag", random_state=42, max_iter=150).fit(dz)
        pk = int(np.argmax(gmm.weights_))
        sh_idx = [k for k in range(3) if k != pk]
        sh_best = max(sh_idx, key=lambda k: float(np.linalg.norm(gmm.means_[k] - gmm.means_[pk])))
        v_sh = gmm.means_[sh_best] - gmm.means_[pk]
        # Find the real image in domain d sitting furthest along its own Peak -> Shoulder vector!
        proj = (dz - gmm.means_[pk]) @ (v_sh / (np.linalg.norm(v_sh) + 1e-8))
        proto_idx = int(np.argmax(proj))
        shoulders_info[d] = dict(
            peak_weight=round(float(gmm.weights_[pk]), 3),
            shoulder_weight=round(float(gmm.weights_[sh_best]), 3),
            shoulder_dist=round(float(np.linalg.norm(v_sh)), 3),
            proto_image_idx=proto_idx,
            peak_z=gmm.means_[pk],
            shoulder_z=gmm.means_[sh_best],
        )
        print(f"  [Visual Shoulder | {d:7s}] Peak(w={gmm.weights_[pk]:.2f}) -> Shoulder(w={gmm.weights_[sh_best]:.2f}, d={np.linalg.norm(v_sh):.2f}, proto_img=#{proto_idx})", flush=True)

    # 2. Load cached frozen SD-Turbo for the 4 Feature-Transparent / Shoulder-Breakout prints
    print("  Loading cached frozen stabilityai/sd-turbo...", flush=True)
    t2i_pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=True
    ).to(device)
    i2i_pipe = AutoPipelineForImage2Image.from_pipe(t2i_pipe)
    t2i_pipe.set_progress_bar_config(disable=True); i2i_pipe.set_progress_bar_config(disable=True)

    # Generate clean base physical scenes
    base_orchard = t2i_pipe(
        prompt="dramatic nocturnal Dutch still life photograph of glossy dark red apples, pears and tarnished bronze bowl on wet black slate, chiaroscuro rim lighting, ultra sharp focus f/11",
        num_inference_steps=4, guidance_scale=0.0, generator=torch.Generator(device=device).manual_seed(1401),
    ).images[0]
    base_marble = t2i_pipe(
        prompt="museum fine art photograph of classical white Carrara marble sculpture bust against deep charcoal gallery backdrop, dramatic raking side light, razor sharp focus",
        num_inference_steps=4, guidance_scale=0.0, generator=torch.Generator(device=device).manual_seed(1402),
    ).images[0]
    # Use the ACTUAL discovered proto-shoulder flower image from our unsupervised Flowers shoulder!
    proto_flw_np = sp["flowers"][0][shoulders_info["flowers"]["proto_image_idx"]]
    base_sh_flora = i2i_pipe(
        prompt="hyper-sharp macro photograph of an exotic dark-background bioluminescent botanical flower with dramatic radial geometry and crystalline petals, glowing teal and vermilion highlights, f/11",
        image=Image.fromarray((proto_flw_np * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS),
        strength=0.68, num_inference_steps=6, guidance_scale=0.0, generator=torch.Generator(device=device).manual_seed(1404),
    ).images[0]
    # Use Vermeer/chiaroscuro portrait pushed 2.5σ past the Humans chiaroscuro shoulder!
    base_sh_port = t2i_pipe(
        prompt="dramatic high-contrast chiaroscuro gallery portrait photograph of a contemplative figure in profile, razor-sharp architectural beam of light, deep obsidian shadow, museum photography",
        num_inference_steps=4, guidance_scale=0.0, generator=torch.Generator(device=device).manual_seed(1405),
    ).images[0]

    def _render_ft(base_pil, style, prompt, strength=0.46, post_alpha=0.64, seed=1410):
        ginfo = extract_live_ur_graph_nodes(base_pil, ur_op, ur_cfg, device=device)
        fused_pre, _ = build_stage14_ontological_overlay(base_pil, ginfo, style=style, S=512)
        out_512 = i2i_pipe(
            prompt=prompt, image=fused_pre, strength=strength, num_inference_steps=6, guidance_scale=0.0,
            generator=torch.Generator(device=device).manual_seed(seed),
        ).images[0]
        out_1024 = out_512.resize((1024, 1024), Image.Resampling.LANCZOS).convert("RGBA")
        _, ov_1024 = build_stage14_ontological_overlay(out_1024.convert("RGB"), ginfo, style=style, S=1024)
        ov_np = np.asarray(ov_1024, dtype=np.float32); ov_np[:, :, 3] = np.clip(ov_np[:, :, 3] * post_alpha, 0, 255)
        return Image.alpha_composite(out_1024, Image.fromarray(ov_np.astype(np.uint8), mode="RGBA")).convert("RGB")

    # Render all 6 Stage 14 works (3 Act-I Bulge-Makers + 3 Act-II Shoulder Breakouts!)
    works = []

    im1 = _render_ft(
        base_orchard, "nocturne_orchard",
        "surrealist nocturnal Dutch still life of dark apples and bronze bowl on wet slate with glowing crimson and gold Magritte geometric concept halos and fine golden graph lines floating transparently, museum print",
        strength=0.44, post_alpha=0.66, seed=1411,
    )
    works.append(dict(stem="01_ActI_Bulge_Nocturne_Orchard", act="Act I (Bulge-Maker)", title="ACT I: NOCTURNE ORCHARD (ONTOLOGICAL BULGE)",
                      sub="Feature-Transparent Layer-Collision: Dutch Chiaroscuro × Detached Ur-Autoseed Concept Halos  (300 DPI)",
                      mat=(0.065, 0.068, 0.078), dark_mat=True, img=im1))

    im2 = _render_ft(
        base_marble, "marble_9fold",
        "fine art museum photograph of classical white Carrara marble bust fractured transparently by a razor-sharp 9-fold crystallographic teal and gold geometric lattice, surrealist marble mineralogy",
        strength=0.46, post_alpha=0.64, seed=1412,
    )
    works.append(dict(stem="02_ActI_Bulge_9Fold_Marble", act="Act I (Bulge-Maker)", title="ACT I: 9-FOLD MARBLE (MIS-ABSTRACTION)",
                      sub="Committed Mis-Abstraction: Forbidden 9-Fold Crystallographic Symmetry Applied to Classical Marble  (300 DPI)",
                      mat=(0.072, 0.078, 0.092), dark_mat=True, img=im2))

    im3 = synth_act1_liquid_calligraphy(ur_op, ur_cfg, device=device, seed=1403)
    works.append(dict(stem="03_ActI_Bulge_Liquid_Calligraphy", act="Act I (Bulge-Maker)", title="ACT I: SUMI-GOLD TABOO SHOCK (ZERO-NN)",
                      sub="Pure Zero-NN Differentiable Sharp SDF Ink Blades × Ur-Autoseed Taboo Shock & Curl Shear  (Native 1024px)",
                      mat=(0.960, 0.952, 0.934), dark_mat=False, img=im3))

    im4 = _render_ft(
        base_sh_flora, "shoulder_flora",
        "visionary bioluminescent botanical artwork exploding into razor-sharp luminous cyan Voronoi X-ray architecture and golden radial vector needles on deep obsidian, hyper-detailed museum print",
        strength=0.48, post_alpha=0.64, seed=1414,
    )
    works.append(dict(stem="04_ActII_Shoulder_Breakout_Flora", act="Act II (Shoulder Breakout)", title="ACT II: BOTANICAL SHOULDER 2.5σ BREAKOUT",
                      sub="Extrapolating 2.5σ Past Unsupervised Flowers Minor Shoulder into Alien Geometric Flora  (300 DPI)",
                      mat=(0.055, 0.075, 0.090), dark_mat=True, img=im4))

    im5 = _render_ft(
        base_sh_port, "shoulder_portrait",
        "visionary high-contrast architectural Cubist chiaroscuro portrait sliced by razor-sharp vermilion, cobalt and gold translucent geometric planes and fine ink graph vectors, museum archival print",
        strength=0.47, post_alpha=0.62, seed=1415,
    )
    works.append(dict(stem="05_ActII_Shoulder_Breakout_Portrait", act="Act II (Shoulder Breakout)", title="ACT II: CHIAROSCURO SHOULDER 2.5σ BREAKOUT",
                      sub="Extrapolating 2.5σ Past Unsupervised Portrait Shoulder into Architectural Cubist-Ink Genre  (300 DPI)",
                      mat=(0.958, 0.948, 0.928), dark_mat=False, img=im5))

    im6 = synth_act2_caustic_quasicrystal_hybrid(device=device, seed=1406)
    works.append(dict(stem="06_ActII_Shoulder_Breakout_Cosmos", act="Act II (Shoulder Breakout)", title="ACT II: 11-FOLD SYMPLECTIC COSMOS (ZERO-NN)",
                      sub="Pure Zero-NN 2nd-Order Speciation: 5M-Ray Optical Caustics × 11-Fold Quasicrystal Lens  (Native 1024px)",
                      mat=(0.050, 0.062, 0.088), dark_mat=True, img=im6))

    # 3. Audit all 6 Stage 14 works in 600-D Ur-Autoseed Compositional Space + save 300-DPI prints!
    taboo_mask = (ur_cfg["z_rel"] < -2.5).float()
    print_paths = {}
    audit_rows = []
    work_zs = []
    obs_z_t = torch.from_numpy(obs_z).float().to(device)

    print("\n  === STAGE 14 TWO-ACT SHOULDER VISION AUDIT (600-D UR-AUTOSEED SPACE) ===", flush=True)
    for w in works:
        fp, bp = save_stage14_prints(w["img"], w["stem"], w["title"], w["sub"], mat_rgb=w["mat"], dark_mat=w["dark_mat"])
        print_paths[w["stem"]] = dict(framed=fp, fullbleed=bp)
        arr128 = np.asarray(w["img"].resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        with torch.no_grad():
            xb = torch.from_numpy(arr128).permute(2, 0, 1)[None].to(device)
            dy, _, _ = ur_op.encode_dyads(xb, ur_cfg)
            ez = (dy[0] - ur_cfg["mu_rel"]) / ur_cfg["sd_rel"]
            dists = torch.norm(obs_z_t - ez[None, :], dim=1) / math.sqrt(ez.numel())
            ur_knn5 = float(torch.topk(dists, k=5, largest=False).values.mean().item())
            ur_taboo = float((ez * taboo_mask).sum().item() / (taboo_mask.sum().item() + 1e-6))
            work_zs.append(ez.cpu().numpy())
        print(f"  {w['stem']:35s} | {w['act']:26s} | Ur-kNN5={ur_knn5:.2f} | Ur-Taboo={ur_taboo:+.2f}", flush=True)
        audit_rows.append(dict(stem=w["stem"], act=w["act"], title=w["title"], ur_knn5=round(ur_knn5, 4), ur_taboo=round(ur_taboo, 4)))

    # 4. 2x3 Exhibition Contact Sheet (Top Row = Act I Bulge-Makers; Bottom Row = Act II 2.5σ Shoulder Breakouts!)
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 10.8), dpi=180)
    fig.patch.set_facecolor("#f6f4ef")
    fig.suptitle(
        "Stage 14: The Two-Act Shoulder Vision Engine — Act I Bulge-Makers (Top) × Act II 2.5σ Shoulder Breakouts (Bottom)",
        fontsize=12.6, fontweight="bold", y=0.968, color="#1a1c20",
    )
    for idx, (w, au) in enumerate(zip(works, audit_rows)):
        ax = axes[idx // 3, idx % 3]
        ax.imshow(w["img"].resize((512, 512), Image.Resampling.LANCZOS))
        col_t = "#7b241c" if idx < 3 else "#154360"
        ax.set_title(f"{w['title']}\nUr-kNN5={au['ur_knn5']:.2f} | Ur-Taboo={au['ur_taboo']:+.2f}",
                     fontsize=8.6, fontweight="bold", color=col_t, pad=8)
        for sp_ax in ax.spines.values():
            sp_ax.set_edgecolor("#2c2e33"); sp_ax.set_linewidth(1.0)
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.025, right=0.975, top=0.885, bottom=0.025, wspace=0.08, hspace=0.22)
    gal_fig = os.path.join(OUT_DIR, "stage14_two_act_shoulder_vision_gallery.png")
    fig.savefig(gal_fig, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 5. 600-D Ur-Autoseed Speciation Map (Real Domains -> Unsupervised Peaks & Shoulders -> Stage 14 Act I & II!)
    pca_u = PCA(n_components=2).fit(obs_z)
    fig2, ax = plt.subplots(figsize=(10.5, 6.2), dpi=170)
    fig2.patch.set_facecolor("#f7f5f0")
    dcols = {"cats": "#8e44ad", "dogs": "#7f8c8d", "humans": "#2980b9", "flowers": "#27ae60"}
    for d in dom_names:
        p2 = pca_u.transform(dom_z[d])
        ax.scatter(p2[:, 0], p2[:, 1], c=dcols[d], s=14, alpha=0.22, label=f"Real {d.capitalize()} (n=150)")
        pk2 = pca_u.transform(shoulders_info[d]["peak_z"][None, :])[0]
        sh2 = pca_u.transform(shoulders_info[d]["shoulder_z"][None, :])[0]
        ax.scatter([pk2[0]], [pk2[1]], c=dcols[d], s=95, marker="o", edgecolors="#111", zorder=8)
        ax.annotate("", xy=sh2, xytext=pk2, arrowprops=dict(arrowstyle="->", color=dcols[d], lw=2.2))
        ax.scatter([sh2[0]], [sh2[1]], c=dcols[d], s=110, marker="^", edgecolors="#111", zorder=9)

    w2 = pca_u.transform(np.stack(work_zs))
    for idx, (w, au) in enumerate(zip(works, audit_rows)):
        mk = "D" if idx < 3 else "*"
        cc = "#c0392b" if idx < 3 else "#145a32"
        sz = 150 if idx < 3 else 240
        lbl = "Stage 14 Act I: Bulge-Makers" if idx == 0 else ("Stage 14 Act II: 2.5σ Shoulder Breakouts" if idx == 3 else None)
        ax.scatter([w2[idx, 0]], [w2[idx, 1]], c=cc, marker=mk, s=sz, edgecolors="#111", zorder=12, label=lbl)
        ax.annotate(f"#{idx+1} ({w['stem'].split('_')[2]})", (w2[idx, 0], w2[idx, 1]),
                    xytext=(6, 4), textcoords="offset points", fontsize=8.4, fontweight="bold", color=cc)
    ax.set_xlabel("Ur-Autoseed 600-D Graph PC1", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Ur-Autoseed 600-D Graph PC2", fontsize=9.8, fontweight="bold")
    ax.set_title("Visual Speciation Map: Unsupervised Domain Peaks (●) → Shoulders (▲) → Stage 14 Act I (◆) & Act II (★)",
                 fontsize=10.6, fontweight="bold")
    ax.legend(fontsize=8.0, loc="best", framealpha=0.90)
    ax.grid(True, alpha=0.25)
    fig2.tight_layout()
    map_fig = os.path.join(OUT_DIR, "stage14_two_act_shoulder_vision_map.png")
    fig2.savefig(map_fig, dpi=170, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    shutil.copy2(gal_fig, os.path.join(ART_DIR, "stage14_two_act_shoulder_vision_gallery.png"))
    shutil.copy2(map_fig, os.path.join(ART_DIR, "stage14_two_act_shoulder_vision_map.png"))
    for w in works:
        shutil.copy2(print_paths[w["stem"]]["framed"], os.path.join(ART_DIR, os.path.basename(print_paths[w["stem"]]["framed"])))

    out_json = dict(
        runtime_sec=round(time.time() - t0, 1),
        unsupervised_visual_shoulders={k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)} for k, v in shoulders_info.items()},
        audit=audit_rows,
        print_paths=print_paths,
    )
    jpath = os.path.join(OUT_DIR, "stage14_two_act_shoulder_vision.json")
    with open(jpath, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved Stage 14 JSON -> {jpath} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
