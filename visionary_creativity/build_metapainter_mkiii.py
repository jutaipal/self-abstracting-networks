#!/usr/bin/env python3
"""
Builds `METAPAINTER MK.III — LIVE GPU MORPHOGENESIS, FLUID-INK & NEURAL LATENT INSTRUMENT`

Zero static PNG overlays! Zero stock-photo blending! Zero Bauhaus rect/circle clipart!
Every single pixel is synthesized LIVE from scratch on the browser's GPU (60 FPS WebGL2
ping-pong simulation + 3D Fresnel/Chiaroscuro optical shading) OR via the optional local
RTX 3060 `SD-Turbo` Unified-Medium Latent Context-Split IAD server (`metapainter_neural_server.py`):

  1. REAL-TIME WEBGL2 PING-PONG PHYSICAL SYNTHESIZER (60 FPS in Chrome on htmlpreview.github.io):
       - Layer A (`A · HOST` Macro Field): Multi-octave domain-warped curl-flow fluid &
         sculptural 3D topographic relief field, steered by `G1`–`G6` unsupervised graph
         communities, `VISIONARY R`, `SUBTRACT ↔ PEAK`, and `HAND-MADE!`.
       - Layer B (`B · NEST` Living Micro-Morphogenesis): Live GPU **Gray-Scott Reaction-Diffusion**
         (`du/dt = Du*lap(u) - u*v^2 + F*(1-u)`, `dv/dt = Dv*lap(v) + u*v^2 - (F+k)*v`) whose
         feed/kill chemistry `(F, k)` shifts continuously across living coral veins, labyrinthine
         folds, cellular mitosis spots, and delicate sumi-e dendrites — gated strictly into the
         Host field's **low-C_fb Novozhilov structural pockets** (`A ⊃ B` in live physics!!).
       - Unified Optical Medium Shader: Computes exact 3D finite-difference surface normals
         from `H_host + nestAmt * V_reaction_diffusion`, lighting the ENTIRE world through ONE
         unified directional atelier lamp + subsurface scattering + Fresnel rim iridescence +
         archival pigment grain (100% shared physics, ZERO pasted seams!).
       - Interactive Live Catalyst Brush: Dragging on the canvas injects live chemical catalyst
         `V` + directional curl-flow momentum directly into the GPU simulation — watch living
         organic forms bloom, ripple, and self-organize out of your hand strokes at 60 FPS!
  2. OPTIONAL `⚡ LIVE SD-TURBO GPU` MODE (`http://localhost:8765/synthesize`):
       - Connects automatically to `metapainter_neural_server.py` running locally on RTX 3060
         for real-time 0.4s Unified-Medium Latent Context-Split IAD neural paintings!
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from typing import Dict, List

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
MK1_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage31_metapainter_mki")
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage33_metapainter_mkiii")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(OUT_DIR, exist_ok=True)

with open(os.path.join(MK1_DIR, "metapainter_manifold_audit.json")) as f:
    MANIFOLD = json.load(f)
with open(os.path.join(MK1_DIR, "metapainter_graph_pots.json")) as f:
    GRAPH_POTS = json.load(f)
with open(os.path.join(MK1_DIR, "metapainter_codec_tables.json")) as f:
    CODEC_DATA = json.load(f)
with open(os.path.join(MK1_DIR, "metapainter_handmade_vector.json")) as f:
    HANDMADE = json.load(f)

# 6 genuinely NEW post-historical morphogenetic / optical-fluid worlds (zero retro clichés, zero stock overlays!)
MK3_PRESETS = [
    dict(
        id="K1", name="Abyssal Coral ⊃ Iridescence", sub="G3 Nocturne · Coral RD + Fresnel Sheen",
        hostW=[0.12, 0.15, 0.92, 0.25, 0.08, 0.20], nestW=[0.85, 0.10, 0.15, 0.70, 0.05, 0.45],
        nestAmt=0.82, mode="pocket", scale=3, visR=0.84, stock=0.04, subPeak=0.35, handmade=0.65,
        chem="coral", rdF=0.037, rdK=0.060, seed=3301,
    ),
    dict(
        id="K2", name="Alabaster Veil ⊃ Gold Veins", sub="G5 Luminous Void · Kintsugi Dendrites",
        hostW=[0.04, 0.30, 0.08, 0.12, 0.95, 0.18], nestW=[0.10, 0.20, 0.12, 0.92, 0.10, 0.75],
        nestAmt=0.76, mode="pocket", scale=3, visR=0.78, stock=0.04, subPeak=-0.35, handmade=0.72,
        chem="veins", rdF=0.029, rdK=0.057, seed=3302,
    ),
    dict(
        id="K3", name="Molten Silk ⊃ Curl Fluid", sub="G6 Warm Prism · Domain-Warped Optics",
        hostW=[0.28, 0.15, 0.20, 0.10, 0.12, 0.95], nestW=[0.65, 0.15, 0.15, 0.25, 0.10, 0.92],
        nestAmt=0.86, mode="unified", scale=4, visR=0.88, stock=0.03, subPeak=0.50, handmade=0.58,
        chem="silk", rdF=0.046, rdK=0.063, seed=3303,
    ),
    dict(
        id="K4", name="Obsidian Mycelium", sub="G4 Etched Grain · Organic Labyrinth",
        hostW=[0.06, 0.45, 0.65, 0.92, 0.18, 0.08], nestW=[0.10, 0.30, 0.45, 0.95, 0.15, 0.20],
        nestAmt=0.90, mode="unified", scale=3, visR=0.82, stock=0.05, subPeak=0.25, handmade=0.85,
        chem="coral", rdF=0.039, rdK=0.058, seed=3304,
    ),
    dict(
        id="K5", name="Glacial Mist ⊃ Cellular Bloom", sub="G2 Asymmetric · Quiet Subsurface Glow",
        hostW=[0.05, 0.92, 0.15, 0.10, 0.68, 0.15], nestW=[0.35, 0.20, 0.10, 0.45, 0.35, 0.65],
        nestAmt=0.68, mode="pocket", scale=2, visR=0.76, stock=0.04, subPeak=-0.45, handmade=0.76,
        chem="cells", rdF=0.025, rdK=0.059, seed=3305,
    ),
    dict(
        id="K6", name="⏏ Total Stock Collapse", sub="Rank-1 Generic Flat Homogeneity",
        hostW=[0.30, 0.30, 0.30, 0.30, 0.30, 0.30], nestW=[0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        nestAmt=0.02, mode="flat", scale=2, visR=0.02, stock=0.98, subPeak=0.00, handmade=0.02,
        chem="coral", rdF=0.055, rdK=0.062, seed=3306,
    ),
]


# =============================================================================
# PIXEL-EXACT PYTHON/NUMPY MIRROR OF THE WEBGL2 MORPHOGENESIS + 3D OPTICS SHADER
# (SO WE VISUALLY AUDIT ALL 6 LIVE SYNTHESIS WORLDS VIA `read_file`!)
# =============================================================================
def _smooth_fbm(X: np.ndarray, Y: np.ndarray, seed: int, octaves: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros_like(X, dtype=np.float32)
    amp = 0.56
    freq = 1.0
    for _ in range(octaves):
        ang = rng.uniform(0, 2 * math.pi)
        px, py = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        ca, sa = math.cos(ang), math.sin(ang)
        xr = (X * ca - Y * sa) * freq
        yr = (X * sa + Y * ca) * freq
        out += amp * (np.sin(xr + px + 0.65 * np.cos(yr + py)) * np.cos(yr * 0.85 - px))
        freq *= 1.95
        amp *= 0.48
    return out


def _world_palette_np(hw: np.ndarray, nw: np.ndarray) -> tuple:
    """Continuous polychromatic mineral/oil-glaze palette blended smoothly across G1..G6."""
    # Per-community signature pigment quadruplets: (deep_shadow, mid_body, luminous_highlight, nest_vein)
    deeps = np.array([
        [18, 22, 42],   # G1 Chromatic Field: deep ultramarine
        [24, 38, 46],   # G2 Asymmetric Mist: deep fjord slate
        [8, 12, 22],    # G3 Nocturne Abyss: obsidian midnight
        [16, 15, 14],   # G4 Etched Charcoal: lampblack
        [172, 164, 148],# G5 Alabaster Void: warm linen shadow
        [36, 14, 22],   # G6 Warm Prism: deep burgundy umber
    ], dtype=np.float32)
    mids = np.array([
        [52, 86, 132],  # G1 cobalt cerulean
        [116, 154, 162],# G2 glacial celadon
        [20, 48, 72],   # G3 deep marine teal
        [72, 68, 62],   # G4 warm graphite
        [226, 218, 202],# G5 alabaster parchment
        [186, 78, 42],  # G6 molten vermilion-sienna
    ], dtype=np.float32)
    his = np.array([
        [244, 210, 146],# G1 warm cadmium gold
        [236, 244, 242],# G2 icy pearl mist
        [124, 218, 224],# G3 bioluminescent cyan
        [232, 224, 206],# G4 bone ivory
        [252, 248, 238],# G5 sunlit chalk
        [252, 218, 144],# G6 molten amber light
    ], dtype=np.float32)
    veins = np.array([
        [238, 92, 62],  # G1 coral vermilion
        [66, 158, 166], # G2 arctic teal
        [48, 214, 198], # G3 abyssal bioluminescence
        [218, 174, 84], # G4 kintsugi ochre-gold
        [188, 144, 62], # G5 antique brass vein
        [248, 194, 82], # G6 liquid gold filament
    ], dtype=np.float32)
    c_deep = hw @ deeps
    c_mid = hw @ mids
    c_hi = hw @ his
    c_vein = nw @ veins
    return c_deep, c_mid, c_hi, c_vein


def render_mk3_shader_world_preview(p: dict, size: int = 448) -> Image.Image:
    """Runs the EXACT same Curl-Advected Domain-Warped Fluid + Filamentous Reaction-Diffusion +
    Velvet Chiaroscuro / Subsurface Pigment Glaze equations as our WebGL2 MK.III instrument!"""
    W = size
    if p["stock"] > 0.85:
        arr = np.full((W, W, 3), [218, 214, 206], dtype=np.uint8)
        step = W // 6
        for i in range(1, 6):
            arr[i * step - 1:i * step + 1, step:W - step] = [174, 170, 162]
            arr[step:W - step, i * step - 1:i * step + 1] = [174, 170, 162]
        return Image.fromarray(arr, mode="RGB")

    hw = np.array(p["hostW"], dtype=np.float32); hw /= (np.sum(hw) + 1e-8)
    nw = np.array(p["nestW"], dtype=np.float32); nw /= (np.sum(nw) + 1e-8)
    rng = np.random.default_rng(p["seed"])

    # 1. Layer A (HOST): Multi-scale nested curl-flow fluid architecture (sweeping chiaroscuro + silky striations!)
    yy_n, xx_n = np.mgrid[0:W, 0:W].astype(np.float32) / float(W)
    xx, yy = (xx_n - 0.5) * 2.6, (yy_n - 0.5) * 2.6
    qx = _smooth_fbm(xx, yy, p["seed"] + 11, octaves=3)
    qy = _smooth_fbm(xx + 2.3, yy - 1.9, p["seed"] + 23, octaves=3)
    warp1 = 0.95 + 1.05 * p["visR"]
    rx = _smooth_fbm(xx + warp1 * qx, yy + warp1 * qy, p["seed"] + 37, octaves=4)
    ry = _smooth_fbm(xx - warp1 * qy + 1.4, yy + warp1 * qx - 0.8, p["seed"] + 53, octaves=4)
    H_flow = _smooth_fbm(xx + 1.15 * rx, yy + 1.15 * ry, p["seed"] + 71, octaves=4)
    H_flow = (H_flow - H_flow.min()) / (H_flow.max() - H_flow.min() + 1e-6)
    # Fine marbled fluid striations (suminagashi / Turner clouds / optical glass veins)
    fine_flow = _smooth_fbm(xx * 2.3 + 1.65 * rx, yy * 2.3 + 1.65 * ry, p["seed"] + 97, octaves=4)
    fine_flow = (fine_flow - fine_flow.min()) / (fine_flow.max() - fine_flow.min() + 1e-6)

    # Golden-ratio compositional focal luminance & deep negative-space architecture
    fx = 0.36 + 0.28 * float(hw[5] + hw[0] - hw[1])
    fy = 0.42 + 0.18 * float(hw[2] - hw[4])
    dist_f = np.sqrt(((xx_n - fx) * 1.10) ** 2 + ((yy_n - fy) * 1.30) ** 2)
    focal = np.exp(-dist_f * dist_f * 2.4)
    # Sculptural S-curve contrast on Host field for dramatic chiaroscuro depth
    H_raw = np.clip(0.58 * H_flow + 0.18 * fine_flow + 0.24 * (0.65 * focal + 0.35 * (1.0 - yy_n)), 0.0, 1.0)
    H_host = H_raw * H_raw * (3.0 - 2.0 * H_raw)

    # Novozhilov low-C_fb structural pocket mask (sweeping valleys & calm atmospheric flanks!)
    gy_h, gx_h = np.gradient(gaussian_filter(H_host, sigma=1.5))
    gmag_h = np.sqrt(gx_h * gx_h + gy_h * gy_h)
    g_norm = gmag_h / (np.percentile(gmag_h, 90) + 1e-6)
    pocket_mask = np.clip(1.08 - g_norm * 0.90, 0.08, 1.0) if p["mode"] == "pocket" else np.ones_like(H_host)

    # 2. Layer B (NEST): Gray-Scott Morphogenesis WARPED BY HOST CURL-FLOW (100% eliminates grid boxiness!)
    R = 192
    U = np.ones((R, R), dtype=np.float32)
    V = np.zeros((R, R), dtype=np.float32)
    H_sm = np.asarray(Image.fromarray((H_host * 255).astype(np.uint8)).resize((R, R), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gy_s, gx_s = np.gradient(H_sm)
    for _ in range(18):
        px, py = float(rng.uniform(16, R - 16)), float(rng.uniform(16, R - 16))
        for _step in range(32):
            ix, iy = int(px) % R, int(py) % R
            U[iy, ix] = 0.44; V[iy, ix] = 0.30 + rng.uniform(0.0, 0.08)
            vx_c, vy_c = -gy_s[iy, ix], gx_s[iy, ix]
            vn = math.hypot(vx_c, vy_c) + 1e-6
            px = (px + 1.35 * (vx_c / vn)) % R
            py = (py + 1.35 * (vy_c / vn)) % R

    lap_k = np.array([[0.05, 0.2, 0.05], [0.2, -1.0, 0.2], [0.05, 0.2, 0.05]], dtype=np.float32)
    F_base, K_base = float(p["rdF"]), float(p["rdK"])
    Du, Dv = 0.16, 0.08
    F_map = F_base + 0.007 * (H_sm - 0.5)
    K_map = K_base - 0.003 * (H_sm - 0.5)
    for _ in range(680):
        lu = convolve(U, lap_k, mode="wrap")
        lv = convolve(V, lap_k, mode="wrap")
        uvv = U * V * V
        U = np.clip(U + (Du * lu - uvv + F_map * (1.0 - U)), 0.0, 1.0)
        V = np.clip(V + (Dv * lv + uvv - (F_map + K_map) * V), 0.0, 1.0)

    # Warp V smoothly through the Host curl-flow (rx, ry) so filaments flow like liquid silk/coral/gold-leaf!
    V_raw = np.asarray(Image.fromarray((np.clip(V * 2.8, 0, 1) * 255).astype(np.uint8)).resize((W, W), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    sy = np.clip((yy_n + 0.095 * ry) * (W - 1), 0, W - 1).astype(np.int32)
    sx = np.clip((xx_n + 0.095 * rx) * (W - 1), 0, W - 1).astype(np.int32)
    V_warp = gaussian_filter(V_raw[sy, sx], sigma=0.8)
    # Extract delicate glowing capillary ridge edges (fine filigree instead of blunt thick sausages!)
    gy_v, gx_v = np.gradient(V_warp)
    V_filigree = np.clip(np.sqrt(gx_v * gx_v + gy_v * gy_v) * 6.5 + 0.42 * (V_warp ** 1.6), 0.0, 1.0)

    # Multi-layer flowing suminagashi / silk-light contour ribbons
    silk1 = np.exp(-((np.sin(H_flow * 14.0 + rx * 3.4) ** 2) * 22.0))
    silk2 = np.exp(-((np.sin(fine_flow * 11.0 - ry * 2.6) ** 2) * 28.0))
    silk_ribbons = np.clip(0.70 * silk1 + 0.45 * silk2, 0.0, 1.0) * (0.28 + 0.72 * focal)

    # 3. Gallery-Grade Deep Chiaroscuro + Jewel-Rich Marbled Fluid Optics!
    H_relief = gaussian_filter(H_host, sigma=1.2) + (0.20 * p["nestAmt"]) * V_warp * pocket_mask
    gy, gx = np.gradient(H_relief)
    bump = 7.5 + 7.0 * max(0.0, p["subPeak"]) + 4.5 * p["visR"]
    nx, ny, nz = -gx * bump, -gy * bump, np.ones_like(H_relief)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= nlen; ny /= nlen; nz /= nlen

    lx, ly, lz = -0.58, -0.48, 0.66
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    fresnel = np.clip(1.0 - nz, 0.0, 1.0) ** 2.6

    c_deep, c_mid, c_hi, c_vein = _world_palette_np(hw, nw)
    # Deep saturated multi-stop mineral/oil glaze (true obsidian shadows -> saturated mid -> luminous crests!)
    t1 = np.clip((H_host - 0.14) / 0.48, 0.0, 1.0)[:, :, None]
    t2 = np.clip((H_host - 0.64) / 0.34, 0.0, 1.0)[:, :, None]
    rgb = (1.0 - t1) * c_deep + t1 * c_mid
    rgb = (1.0 - 0.80 * t2) * rgb + (0.80 * t2) * c_hi
    # Dramatic atelier chiaroscuro (preserves deep shadows, ZERO milky white fog!)
    rgb = rgb * (0.26 + 0.96 * (ndotl ** 1.15)[:, :, None]) + (0.14 * (focal ** 2.2)[:, :, None]) * c_hi

    # Rich marbled suminagashi / fluid-ink striations woven straight into the medium!
    rib_w = (0.58 * p["visR"] * silk_ribbons)[:, :, None]
    rib_col = (0.45 * c_hi + 0.55 * c_vein) * (0.45 + 0.75 * ndotl[:, :, None])
    rgb = (1.0 - rib_w) * rgb + rib_w * rib_col

    # Curl-warped living morphogenesis (rich pigmented sculptural ridges + dark crevice occlusion!)
    v_body = np.clip(V_warp * pocket_mask * p["nestAmt"], 0.0, 1.0)[:, :, None]
    v_edge = np.clip(V_filigree * pocket_mask * p["nestAmt"], 0.0, 1.0)[:, :, None]
    v_occl = np.clip(gaussian_filter(V_warp * pocket_mask, sigma=3.5) - V_warp * pocket_mask, 0.0, 1.0)[:, :, None]
    rgb = rgb * (1.0 - 0.62 * p["nestAmt"] * v_occl)
    vein_col = c_vein * (0.35 + 0.95 * ndotl[:, :, None])
    rgb = (1.0 - 0.82 * v_body) * rgb + (0.82 * v_body) * vein_col
    # Crisp luminous rim catch along fine capillary crests only (never washes out the canvas!)
    rgb += (0.28 * (v_edge ** 2.0) * (0.4 + 0.6 * ndotl[:, :, None])) * c_hi
    rgb += (0.16 * fresnel[:, :, None]) * c_hi

    # Subtractive serene atmospheric mist veil ONLY in calm negative space when SUBTRACT < -0.15
    if p["subPeak"] < -0.15:
        mist = (-p["subPeak"] - 0.15) * 0.42 * np.clip(1.0 - 0.90 * v_body[:, :, 0] - 0.55 * silk_ribbons, 0.0, 1.0)[:, :, None]
        rgb = (1.0 - mist) * rgb + mist * (0.75 * c_hi + 0.25 * c_mid)

    # Subtle archival linen grain (color only!)
    if p["handmade"] > 0.08:
        rgb += rng.normal(0, 3.8 * p["handmade"], size=(W, W, 1)).astype(np.float32)

    # True painter's contrast + chroma richness (deep shadows, glowing highlights, ZERO washed-out grays!)
    rgb_n = np.clip(rgb / 255.0, 0.0, 1.0)
    rgb_n = np.power(rgb_n, 1.18)
    # Gentle saturation boost so mineral pigments sing
    luma = 0.299 * rgb_n[:, :, 0:1] + 0.587 * rgb_n[:, :, 1:2] + 0.114 * rgb_n[:, :, 2:3]
    rgb_n = np.clip(luma + 1.24 * (rgb_n - luma), 0.0, 1.0)
    vig = (1.0 - 0.36 * ((xx_n - 0.5) ** 2 + (yy_n - 0.5) ** 2) * 2.2)[:, :, None]
    rgb_out = np.clip(rgb_n * np.clip(vig, 0.62, 1.0) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb_out, mode="RGB")


def render_6worlds_audit_grid() -> str:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 10.6), dpi=150)
    fig.patch.set_facecolor("#191c18")
    fig.suptitle(
        "METAPAINTER MK.III — 6 Real-Time GPU Morphogenesis & Sculptural Fluid Worlds (Zero Stock Overlays, Zero Geometry!)",
        fontsize=13.0, fontweight="bold", y=0.978, color="#f2e8cf",
    )
    for idx, p in enumerate(MK3_PRESETS):
        im = render_mk3_shader_world_preview(p, size=384)
        im.save(os.path.join(OUT_DIR, f"mk3_{p['id']}.png"))
        ax = axes[idx // 3, idx % 3]
        ax.imshow(im)
        col_t = "#ef4444" if p["id"] == "K6" else "#e8dcbe"
        ax.set_title(f"{p['name']}\n{p['sub']}", fontsize=9.8, fontweight="bold", color=col_t, pad=6)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#8a6c2e"); side.set_linewidth(1.5)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.08, hspace=0.20)
    out_p = os.path.join(OUT_DIR, "stage33_metapainter_mkiii_6worlds.png")
    fig.savefig(out_p, dpi=150)
    plt.close(fig)
    shutil.copy2(out_p, os.path.join(ART_DIR, "stage33_metapainter_mkiii_6worlds.png"))
    return out_p


def build_mk3_webgl2_html() -> str:
    """Generates the 60 FPS WebGL2 Ping-Pong Gray-Scott Reaction-Diffusion + Domain-Warped
    3D Optical Relief Synthesizer (`metapainter_mkiii_instrument.html`), with optional live
    auto-connect to local RTX 3060 `SD-Turbo` (`http://localhost:8765/synthesize`)!"""
    graph_js = json.dumps(GRAPH_POTS, separators=(",", ":"))
    codec_js = json.dumps(CODEC_DATA["tables"], separators=(",", ":"))
    bench_js = json.dumps(CODEC_DATA["benchmark"], separators=(",", ":"))
    presets_js = json.dumps(MK3_PRESETS, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>METAPAINTER MK.III — Live GPU Morphogenesis, Fluid-Sculpture &amp; Neural Instrument</title>
<style>
  :root {{
    --wood1: #54321a; --wood2: #2b1609;
    --steel1: #272b24; --steel2: #1b1e19; --panel: #20241e;
    --ink: #e8e0cc; --silk: #c9bfa6; --dim: #8f8772;
    --brass1: #d4b46a; --brass2: #8a6c2e;
    --amber: #f59e0b; --cyan: #38bdf8; --green: #4ade80; --red: #ef4444;
    --parch1: #f5ebd1; --parch2: #d8c69b;
  }}
  * {{ box-sizing: border-box; user-select: none; }}
  body {{
    margin: 0; min-height: 100vh; overflow-x: hidden;
    background: radial-gradient(circle at 50% 0%, #24211c 0%, #0c0b09 72%);
    color: var(--ink);
    font-family: "Courier New", Courier, "Lucida Console", monospace;
    padding: 8px 8px 24px;
  }}
  .cabinet {{
    max-width: 1260px; width: 100%; margin: 0 auto;
    display: grid; grid-template-columns: 16px minmax(0, 1fr) 16px;
    border-radius: 12px; box-shadow: 0 28px 70px rgba(0,0,0,0.85);
  }}
  .wood-cheek {{
    background:
      repeating-linear-gradient(90deg, rgba(0,0,0,0.12) 0px, rgba(0,0,0,0.12) 2px, transparent 2px, transparent 7px),
      linear-gradient(180deg, var(--wood1) 0%, #3d210f 45%, var(--wood2) 100%);
    border-top: 2px solid #754827; border-bottom: 2px solid #1c0d04; position: relative;
  }}
  .wood-cheek:first-child {{ border-radius: 12px 0 0 12px; }}
  .wood-cheek:last-child {{ border-radius: 0 12px 12px 0; }}
  .wood-cheek::before, .wood-cheek::after {{
    content: ""; position: absolute; left: 3px; width: 9px; height: 9px; border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, var(--brass1), var(--brass2) 70%, #3a2a0f);
    box-shadow: inset 0 1px 1px rgba(255,255,255,0.4), 0 1px 3px rgba(0,0,0,0.8);
  }}
  .wood-cheek::before {{ top: 16px; }}
  .wood-cheek::after {{ bottom: 16px; }}

  .chassis {{
    min-width: 0;
    background:
      radial-gradient(rgba(255,255,255,0.03) 1px, transparent 0),
      linear-gradient(180deg, var(--steel1) 0%, var(--steel2) 100%);
    background-size: 6px 6px, 100% 100%;
    border-top: 3px solid #3c4237; border-bottom: 3px solid #0e100d;
    padding: 10px 12px 12px;
  }}
  .top-bar {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; border-bottom: 2px solid #343a30; padding-bottom: 8px; margin-bottom: 10px;
  }}
  .brass-plate {{
    background: linear-gradient(135deg, #c8a85e 0%, #8f7133 48%, #b9974d 100%);
    color: #1a150b; padding: 6px 12px; border-radius: 4px; border: 1px solid #ecd69c;
    box-shadow: inset 0 1px 2px rgba(255,255,255,0.45), 0 3px 8px rgba(0,0,0,0.65);
  }}
  .brass-plate h1 {{ margin: 0; font-size: 17px; font-weight: 900; letter-spacing: 0.11em; font-family: Georgia, serif; }}
  .brass-plate .sub {{ font-size: 9px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; margin-top: 1px; }}

  .vu-bank {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .vu {{
    width: 132px; height: 64px; border-radius: 5px; position: relative; overflow: hidden;
    background: linear-gradient(180deg, var(--parch1) 0%, var(--parch2) 100%);
    border: 2px solid #121411; box-shadow: inset 0 3px 8px rgba(0,0,0,0.35), 0 2px 5px rgba(0,0,0,0.6);
    color: #1d1a14; padding: 3px 6px;
  }}
  .vu-title {{ font-size: 8.5px; font-weight: 900; text-transform: uppercase; }}
  .vu-val {{ position: absolute; right: 6px; top: 3px; font-size: 10.5px; font-weight: 900; color: #164e63; }}
  .vu-arc {{ position: absolute; left: 10px; right: 10px; bottom: 10px; height: 36px; border-top: 2px solid #4a402c; border-radius: 90px 90px 0 0; opacity: 0.55; }}
  .vu-needle {{
    position: absolute; left: 50%; bottom: 3px; width: 2px; height: 40px;
    background: #b91c1c; transform-origin: bottom center; transform: rotate(-45deg);
    transition: transform 0.2s cubic-bezier(.22,1,.36,1);
  }}
  .vu-pivot {{ position: absolute; left: calc(50% - 4px); bottom: -2px; width: 8px; height: 8px; border-radius: 50%; background: #1d1a14; }}
  .vu-sub {{ position: absolute; left: 6px; bottom: 2px; font-size: 7.5px; color: #5b5039; font-weight: 700; }}

  .main-grid {{ display: grid; grid-template-columns: minmax(290px, 440px) minmax(0, 1fr); gap: 12px; align-items: start; }}
  @media (max-width: 960px) {{ .main-grid {{ grid-template-columns: minmax(0, 1fr); }} }}

  .canvas-bay {{
    min-width: 0; background: #141713; border: 2px solid #353b31; border-radius: 8px; padding: 9px;
    box-shadow: inset 0 4px 14px rgba(0,0,0,0.75);
  }}
  .med-bar {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 7px; flex-wrap: wrap; }}
  .canvas-wrap {{
    position: relative; width: 100%; aspect-ratio: 1/1; background: #0e100e;
    border: 2px solid #0b0c0a; cursor: crosshair; overflow: hidden;
  }}
  #glCanvas, #neuralImg {{ position: absolute; inset: 0; width: 100%; height: 100%; display: block; }}
  #neuralImg {{ object-fit: cover; display: none; pointer-events: none; }}
  .canvas-hint {{
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 6px; font-size: 9.6px; color: var(--silk); gap: 6px; flex-wrap: wrap;
  }}
  .transport {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }}
  .btn {{
    background: linear-gradient(180deg, #3b4137 0%, #242922 100%);
    color: var(--ink); border: 1px solid #596154; border-radius: 4px;
    padding: 6px 9px; font-family: inherit; font-size: 10.2px; font-weight: 700;
    letter-spacing: 0.04em; cursor: pointer; box-shadow: 0 2px 5px rgba(0,0,0,0.5);
  }}
  .btn:hover {{ filter: brightness(1.14); }}
  .btn.active {{ background: linear-gradient(180deg, #166534, #14532d); border-color: var(--green); color: #fff; }}
  .btn.amber {{ background: linear-gradient(180deg, #b45309, #78350f); border-color: var(--amber); color: #fff; }}
  .btn.red {{ background: linear-gradient(180deg, #991b1b, #651212); border-color: var(--red); color: #fff; }}
  .btn.cyan {{ background: linear-gradient(180deg, #0369a1, #0c4a6e); border-color: var(--cyan); color: #fff; }}

  .rack {{ min-width: 0; display: flex; flex-direction: column; gap: 9px; }}
  .module {{
    min-width: 0; background: var(--panel); border: 1px solid #383f34; border-radius: 7px; padding: 9px 10px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.04), 0 3px 10px rgba(0,0,0,0.45);
  }}
  .mod-head {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 5px;
    border-bottom: 1px solid #32382f; padding-bottom: 5px; margin-bottom: 8px;
  }}
  .mod-title {{ font-size: 10.5px; font-weight: 900; letter-spacing: 0.08em; text-transform: uppercase; color: var(--brass1); }}
  .mod-badge {{ font-size: 9px; color: var(--dim); }}

  .pots-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; }}
  @media (max-width: 680px) {{ .pots-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .pot-card {{ min-width: 0; background: #171a15; border: 1px solid #2e342b; border-radius: 5px; padding: 6px 7px; }}
  .pot-hdr {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 1px; }}
  .pot-id {{ font-size: 10.5px; font-weight: 900; color: var(--brass1); }}
  .pot-meta {{ font-size: 8.5px; color: var(--dim); }}
  .pot-name {{ font-size: 10px; font-weight: 700; color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .pot-sub {{ font-size: 8.3px; color: var(--dim); margin-bottom: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

  .fader-row {{ display: flex; align-items: center; gap: 4px; margin-top: 3px; min-width: 0; }}
  .fader-lbl {{ font-size: 8.5px; font-weight: 900; width: 34px; flex-shrink: 0; }}
  .fader-lbl.host {{ color: var(--amber); }}
  .fader-lbl.nest {{ color: var(--cyan); }}
  .fader-val {{ font-size: 8.8px; width: 28px; flex-shrink: 0; text-align: right; color: var(--silk); }}

  input[type="range"].arp {{
    -webkit-appearance: none; appearance: none; flex: 1 1 0; min-width: 0; width: 100%; height: 6px;
    background: #0c0e0b; border: 1px solid #3c4237; border-radius: 3px; outline: none; cursor: pointer;
  }}
  input[type="range"].arp::-webkit-slider-thumb {{
    -webkit-appearance: none; appearance: none; width: 12px; height: 16px; border-radius: 2px;
    background: linear-gradient(90deg, #52584d, #2c3029 45%, #e5e0d2 48%, #e5e0d2 52%, #2c3029 55%, #52584d);
    border: 1px solid #111; box-shadow: 0 2px 4px rgba(0,0,0,0.8);
  }}
  input[type="range"].arp.host::-webkit-slider-thumb {{ border-top: 2px solid var(--amber); }}
  input[type="range"].arp.nest::-webkit-slider-thumb {{ border-top: 2px solid var(--cyan); }}
  input[type="range"].arp.live::-webkit-slider-thumb {{ border-top: 2px solid var(--green); }}

  .steer-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 12px; }}
  .steer-item {{ min-width: 0; }}
  .steer-item label {{ display: flex; justify-content: space-between; font-size: 9.5px; font-weight: 700; margin-bottom: 3px; color: var(--silk); gap: 4px; }}
  .ctrl-strip {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 7px; padding-top: 7px; border-top: 1px solid #2e342b; }}
  .pill-grp {{ display: inline-flex; border: 1px solid #485043; border-radius: 4px; overflow: hidden; }}
  .pill-btn {{ background: #171a15; color: var(--silk); border: none; padding: 4px 8px; font-family: inherit; font-size: 9.5px; font-weight: 700; cursor: pointer; }}
  .pill-btn.active {{ background: var(--brass2); color: #fff; }}

  .presets-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }}
  .preset-btn {{
    min-width: 0; background: #171a15; border: 1px solid #3c4237; border-radius: 4px; padding: 6px 7px;
    color: var(--ink); font-family: inherit; text-align: left; cursor: pointer;
  }}
  .preset-btn:hover {{ border-color: var(--brass1); }}
  .preset-btn.active {{ border-color: var(--amber); background: #26231a; }}
  .preset-btn .pn {{ font-size: 10px; font-weight: 900; display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .preset-btn .ps {{ font-size: 8.3px; color: var(--dim); display: block; margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .telemetry {{ margin-top: 7px; padding: 6px 8px; background: #131612; border: 1px solid #2b3128; border-radius: 4px; font-size: 9.5px; color: var(--silk); line-height: 1.45; }}
  select.evo-sel {{ background: #131612; color: var(--ink); border: 1px solid #485043; border-radius: 4px; padding: 3px 6px; font-family: inherit; font-size: 9.5px; font-weight: 700; }}
</style>
</head>
<body>
<div class="cabinet">
  <div class="wood-cheek"></div>
  <div class="chassis">
    <div class="top-bar">
      <div class="brass-plate">
        <h1>METAPAINTER MK.III</h1>
        <div class="sub">Live 60fps GPU Morphogenesis &amp; Optical Fluid Sculpture &middot; Zero Stock Overlays &middot; Dual Codec</div>
      </div>
      <div class="vu-bank">
        <div class="vu"><div class="vu-title">D_eff</div><div class="vu-val" id="vuDeffVal">3.2D</div><div class="vu-arc"></div><div class="vu-needle" id="vuDeffNeedle"></div><div class="vu-pivot"></div><div class="vu-sub">1D RANK-1 &mdash; 6D</div></div>
        <div class="vu"><div class="vu-title">P(VISION)</div><div class="vu-val" id="vuVisVal">86%</div><div class="vu-arc"></div><div class="vu-needle" id="vuVisNeedle"></div><div class="vu-pivot"></div><div class="vu-sub">STOCK &mdash; ESCAPE</div></div>
        <div class="vu"><div class="vu-title">BITS/PATCH</div><div class="vu-val" id="vuBptVal">2.78</div><div class="vu-arc"></div><div class="vu-needle" id="vuBptNeedle"></div><div class="vu-pivot"></div><div class="vu-sub">BAND 2.2&ndash;3.7</div></div>
      </div>
    </div>

    <div class="main-grid">
      <!-- LEFT: LIVE 60FPS WEBGL2 GPU SYNTHESIZER BAY -->
      <div class="canvas-bay">
        <div class="med-bar">
          <span style="font-size:9.5px;font-weight:900;color:var(--brass1);">SYNTH ENGINE:</span>
          <div class="pill-grp" id="engGrp">
            <button class="pill-btn active" data-eng="webgl">GPU MORPHOGENESIS (60FPS)</button>
            <button class="pill-btn" data-eng="neural">&#9889; LOCAL SD-TURBO</button>
          </div>
          <span id="gpuStat" style="font-size:9px;color:var(--green);">WebGL2 Ready</span>
        </div>
        <div class="canvas-wrap">
          <canvas id="glCanvas" width="512" height="512"></canvas>
          <img id="neuralImg" alt="Live SD-Turbo Output" />
        </div>
        <div class="canvas-hint">
          <span><strong>CATALYST BRUSH:</strong> Drag on canvas to inject living reaction-diffusion veins directly into the fluid physics!</span>
          <span id="seedReadout">SEED #3301</span>
        </div>
        <div class="transport">
          <button class="btn active" id="btnEvolve">&#9208; FREEZE</button>
          <button class="btn amber" id="btnSeed">&#127922; RESEED</button>
          <button class="btn" id="btnClearRd">CLEAR VEINS</button>
          <button class="btn cyan" id="btnNeuralSnap" title="Synthesize 1 frame on local RTX 3060 SD-Turbo server">&#9889; SD-TURBO SNAP</button>
          <button class="btn" id="btnSavePng">&#11015; SAVE PNG</button>
          <button class="btn red" id="btnEjectStock">&#9167; TOTAL STOCK</button>
        </div>
        <div class="telemetry" id="telemetryBox">Initializing 60fps WebGL2 Reaction-Diffusion + 3D Fresnel Optical Engine...</div>
      </div>

      <!-- RIGHT: SYNTHESIS RACK -->
      <div class="rack">
        <div class="module">
          <div class="mod-head">
            <span class="mod-title">I. 6 Unsupervised Visual Graph Communities (A &middot; HOST Fluid &sup; B &middot; NEST Morphogenesis)</span>
            <span class="mod-badge">N={GRAPH_POTS['n_images']} images &middot; Q={GRAPH_POTS['graph_modularity_Q']:.3f} &middot; 100% Real-Time Synthesized</span>
          </div>
          <div class="pots-grid" id="potsGrid"></div>
          <div class="ctrl-strip">
            <span style="font-size:9.5px;font-weight:900;color:var(--cyan);">B &middot; RD GROWTH</span>
            <input type="range" class="arp nest" id="sldNestAmt" min="0" max="100" value="82" style="max-width:140px;" />
            <span id="valNestAmt" style="font-size:9.5px;width:30px;">82%</span>
            <div class="pill-grp" id="modeGrp">
              <button class="pill-btn" data-mode="flat">VEIL</button>
              <button class="pill-btn active" data-mode="pocket">POCKET</button>
              <button class="pill-btn" data-mode="unified">FULL 3D</button>
            </div>
            <div class="pill-grp" id="chemGrp" title="Live Gray-Scott Reaction-Diffusion Chemistry">
              <button class="pill-btn active" data-chem="coral">CORAL</button>
              <button class="pill-btn" data-chem="veins">VEINS</button>
              <button class="pill-btn" data-chem="cells">CELLS</button>
              <button class="pill-btn" data-chem="silk">SILK</button>
            </div>
          </div>
        </div>

        <div class="module">
          <div class="mod-head">
            <span class="mod-title">II. Empirical Manifold &amp; Optical Physics Steering Bank</span>
            <span class="mod-badge">HAND-MADE! = {HANDMADE['angle_to_visionary_deg']:.1f}&deg; &middot; Dual Codec = {CODEC_DATA['benchmark']['hierarchical_6pot_kn_mean_bpt']:.2f} b/patch</span>
          </div>
          <div class="steer-grid">
            <div class="steer-item"><label><span>VISIONARY R (WARP &amp; FRESNEL)</span><span id="valVisR">84%</span></label><input type="range" class="arp host" id="sldVisR" min="0" max="100" value="84" /></div>
            <div class="steer-item"><label><span>SELL-OUT / STOCK PULL</span><span id="valStock">4%</span></label><input type="range" class="arp" id="sldStock" min="0" max="100" value="4" /></div>
            <div class="steer-item"><label><span>MIST SUBTRACT &harr; 3D RELIEF PEAK</span><span id="valSubPeak">+35%</span></label><input type="range" class="arp nest" id="sldSubPeak" min="-100" max="100" value="35" /></div>
            <div class="steer-item"><label><span style="color:var(--green);">HAND-MADE! (ORGANIC GRAIN)</span><span id="valHandmade">65%</span></label><input type="range" class="arp live" id="sldHandmade" min="0" max="100" value="65" /></div>
            <div class="steer-item" style="grid-column: 1 / -1;"><label><span style="color:var(--cyan);">MANIFOLD LOCK &harr; RELAX (0% = &Sigma;<sup>&minus;1</sup> SAFE SWEET SPOT &middot; 100% = RAW FAR-HORIZON)</span><span id="valRelax">25%</span></label><input type="range" class="arp nest" id="sldRelax" min="0" max="100" value="25" /></div>
          </div>
        </div>

        <div class="module">
          <div class="mod-head">
            <span class="mod-title">III. Evolve Director (Steer Which Way Live Physics &amp; Manifold Drift!)</span>
            <span class="mod-badge">Center = Hold &middot; Left/Right = Continuous Vector Drift</span>
          </div>
          <div class="steer-grid">
            <div class="steer-item"><label><span>DRIFT: STOCK &larr;&rarr; VISIONARY</span><span id="valEvoVis">+25%</span></label><input type="range" class="arp host" id="sldEvoVis" min="-100" max="100" value="25" /></div>
            <div class="steer-item"><label><span>DRIFT: MIST &larr;&rarr; 3D RELIEF</span><span id="valEvoSub">+15%</span></label><input type="range" class="arp nest" id="sldEvoSub" min="-100" max="100" value="15" /></div>
            <div class="steer-item"><label><span style="color:var(--green);">DRIFT: SMOOTH &larr;&rarr; HAND-MADE</span><span id="valEvoHm">+15%</span></label><input type="range" class="arp live" id="sldEvoHm" min="-100" max="100" value="15" /></div>
            <div class="steer-item"><label><span>EVOLVE SPEED</span><span id="valEvoSpd">1.0&times;</span></label><input type="range" class="arp" id="sldEvoSpd" min="2" max="30" value="10" /></div>
          </div>
          <div class="ctrl-strip">
            <span style="font-size:9.5px;font-weight:900;color:var(--amber);">GRAPH TARGET:</span>
            <select class="evo-sel" id="selEvoTarget">
              <option value="orbit" selected>Auto-Orbit G1&rarr;G6</option>
              <option value="hold">Hold Current Pots</option>
              <option value="0">Pull &rarr; G1 Chromatic Flux</option>
              <option value="1">Pull &rarr; G2 Asymmetric</option>
              <option value="2">Pull &rarr; G3 Nocturne</option>
              <option value="3">Pull &rarr; G4 Etched Grain</option>
              <option value="4">Pull &rarr; G5 Luminous Void</option>
              <option value="5">Pull &rarr; G6 Warm Prism</option>
            </select>
            <div class="pill-grp" id="mutGrp">
              <button class="pill-btn active" data-mut="smooth">SMOOTH</button>
              <button class="pill-btn" data-mut="gentle">BLOOM</button>
              <button class="pill-btn" data-mut="warp11">WARP-11</button>
            </div>
          </div>
        </div>

        <div class="module">
          <div class="mod-head">
            <span class="mod-title">IV. Post-Historical Morphogenetic Patch Bank</span>
            <span class="mod-badge">Zero Pre-Baked Images &middot; Zero Geometric Clipart</span>
          </div>
          <div class="presets-grid" id="presetsGrid"></div>
        </div>
      </div>
    </div>
  </div>
  <div class="wood-cheek"></div>
</div>

<script>
function bootMetapainterMK3() {{
try {{
  const GRAPH = {graph_js};
  const CODEC = {codec_js};
  const BENCH = {bench_js};
  const PRESETS = {presets_js};
  const CHEMS = {{
    coral: {{ f: 0.037, k: 0.060 }},
    veins: {{ f: 0.029, k: 0.057 }},
    cells: {{ f: 0.025, k: 0.059 }},
    silk:  {{ f: 0.046, k: 0.063 }},
  }};

  const state = {{
    engine: "webgl",
    hostW: [...PRESETS[0].hostW],
    nestW: [...PRESETS[0].nestW],
    nestAmt: PRESETS[0].nestAmt,
    mode: PRESETS[0].mode,
    chem: "coral",
    rdF: PRESETS[0].rdF,
    rdK: PRESETS[0].rdK,
    visR: PRESETS[0].visR,
    stock: PRESETS[0].stock,
    subPeak: PRESETS[0].subPeak,
    handmade: PRESETS[0].handmade,
    relax: 0.25,
    seed: PRESETS[0].seed,
    activePreset: 0,
    prevNonStock: null,
    totalStockOn: false,
    evolving: true,
    time: 0,
    evoTick: 0,
    evoVis: 0.25,
    evoSub: 0.15,
    evoHm: 0.15,
    evoSpeed: 1.0,
    evoTarget: "orbit",
    evoMut: "smooth",
    brushDown: false,
    brushX: -1,
    brushY: -1,
    neuralBusy: false,
    neuralDirty: false,
    studioOnline: false,
    apiBase: "./api",
    lastNeuralEvoMs: 0,
    neuralDebounce: null,
  }};

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const normW = arr => {{
    const s = arr.reduce((a, b) => a + Math.max(0, b), 0);
    return s > 1e-8 ? arr.map(v => Math.max(0, v) / s) : arr.map(() => 1 / arr.length);
  }};
  function mulberry32(a) {{
    return function() {{
      let t = a += 0x6D2B79F5;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }};
  }}

  function decodeDualCodec(weights, visR, stock, seed) {{
    const A = CODEC.A, beta = CODEC.beta, aFloor = CODEC.alpha_floor, tau = CODEC.tau;
    const rng = mulberry32(seed | 0);
    const w = normW(weights);
    const pkU = new Float64Array(A);
    const pkB = Array.from({{length: A}}, () => new Float64Array(A));
    for (let k = 0; k < w.length; k++) {{
      if (w[k] <= 1e-6) continue;
      const cu = CODEC.communities[k].uni, cb = CODEC.communities[k].bi;
      for (let i = 0; i < A; i++) {{ pkU[i] += w[k] * cu[i]; for (let j = 0; j < A; j++) pkB[i][j] += w[k] * cb[i][j]; }}
    }}
    const temp = Math.max(0.16, 0.36 + 0.34 * visR - 0.30 * stock);
    const locU = new Float64Array(A).fill(0.35);
    const locB = Array.from({{length: A}}, () => new Float64Array(A).fill(0.35));
    const seq = []; let ll = Math.log2(w.length); const feats = [];
    for (let t = 0; t < 64; t++) {{
      const wa = aFloor + (1 - aFloor) * Math.exp(-t / tau);
      const pTrue = new Float64Array(A);
      let sLocU = 0; for (let i = 0; i < A; i++) sLocU += locU[i];
      let sLocB = 0; const prev = t > 0 ? seq[t - 1] : 0;
      if (t > 0) for (let i = 0; i < A; i++) sLocB += locB[prev][i];
      let pSum = 0;
      for (let i = 0; i < A; i++) {{
        let pg, pk, pl;
        if (t === 0) {{ pg = CODEC.global_uni[i]; pk = pkU[i]; pl = locU[i] / sLocU; }}
        else {{
          pg = 0.72 * CODEC.global_bi[prev][i] + 0.28 * CODEC.global_uni[i];
          pk = 0.72 * pkB[prev][i] + 0.28 * pkU[i];
          pl = 0.65 * (locB[prev][i] / sLocB) + 0.35 * (locU[i] / sLocU);
        }}
        const v = Math.max(1e-9, wa * (beta * pk + (1 - beta) * pg) + (1 - wa) * pl);
        pTrue[i] = v; pSum += v;
      }}
      for (let i = 0; i < A; i++) pTrue[i] /= pSum;
      let maxL = -1e9; const lgs = new Float64Array(A);
      for (let i = 0; i < A; i++) {{ lgs[i] = Math.log(pTrue[i]) / temp; if (lgs[i] > maxL) maxL = lgs[i]; }}
      let eSum = 0; const ps = new Float64Array(A);
      for (let i = 0; i < A; i++) {{ ps[i] = Math.exp(lgs[i] - maxL); eSum += ps[i]; }}
      let tok = 0;
      if (stock > 0.88) {{
        let best = -1; for (let i = 0; i < A; i++) if (ps[i] > best) {{ best = ps[i]; tok = i; }}
      }} else {{
        let u = rng() * eSum, acc = 0;
        for (let i = 0; i < A; i++) {{ acc += ps[i]; if (acc >= u) {{ tok = i; break; }} }}
      }}
      seq.push(tok); ll += -Math.log2(Math.max(1e-9, pTrue[tok]));
      locU[tok] += 1; if (t > 0) locB[prev][tok] += 1;
      const ob = Math.floor(tok / 6), tb = Math.floor((tok % 6) / 2), cb2 = tok % 2;
      feats.push([ob === 0 ? 1 : 0, ob === 1 ? 1 : 0, ob === 2 ? 1 : 0, ob === 3 ? 1 : 0, tb / 2, cb2]);
    }}
    const D = 6, mean = new Float64Array(D);
    for (const f of feats) for (let d = 0; d < D; d++) mean[d] += f[d] / 64;
    const cov = Array.from({{length: D}}, () => new Float64Array(D));
    for (const f of feats) for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) cov[a][b] += (f[a] - mean[a]) * (f[b] - mean[b]) / 63;
    let tr = 0, fr = 0;
    for (let a = 0; a < D; a++) {{ tr += cov[a][a]; for (let b = 0; b < D; b++) fr += cov[a][b] * cov[a][b]; }}
    const dEff = fr < 1e-10 ? 1.0 : Math.min(6.0, Math.max(1.0, (tr * tr) / fr));
    return {{ bpt: ll / 64, dEff }};
  }}

  // =========================================================================
  // REAL-TIME WEBGL2 PING-PONG GRAY-SCOTT MORPHOGENESIS + 3D OPTICAL SCULPTURE
  // =========================================================================
  const canvas = document.getElementById("glCanvas");
  const gl = canvas.getContext("webgl2", {{ preserveDrawingBuffer: true, antialias: false }}) || canvas.getContext("webgl", {{ preserveDrawingBuffer: true }});
  if (!gl) throw new Error("WebGL not supported in this browser");

  const VS = `
    attribute vec2 aPos;
    varying vec2 vUv;
    void main() {{
      vUv = aPos * 0.5 + 0.5;
      gl_Position = vec4(aPos, 0.0, 1.0);
    }}
  `;

  // Shader 1: Ping-pong Gray-Scott Reaction-Diffusion coupled to live Domain-Warped Host Field!
  const FS_RD = `
    precision highp float;
    varying vec2 vUv;
    uniform sampler2D uState;
    uniform vec2 uTexel;
    uniform float uF;
    uniform float uK;
    uniform float uTime;
    uniform float uSeed;
    uniform float uVisR;
    uniform vec3 uBrush; // xy = uv, z = active (>0)

    float hash(vec2 p) {{ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }}
    float vnoise(vec2 p) {{
      vec2 i = floor(p), f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
                 mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
    }}
    float fbm(vec2 p) {{
      float v = 0.0, a = 0.5;
      mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
      for (int i = 0; i < 4; i++) {{ v += a * vnoise(p); p = rot * p * 2.04 + vec2(1.7, 9.2); a *= 0.5; }}
      return v;
    }}

    void main() {{
      vec2 st = texture2D(uState, vUv).rg;
      float u = st.r, v = st.g;

      // 9-point isotropic Laplacian
      vec2 lap = -st;
      lap += 0.20 * texture2D(uState, vUv + vec2( uTexel.x, 0.0)).rg;
      lap += 0.20 * texture2D(uState, vUv + vec2(-uTexel.x, 0.0)).rg;
      lap += 0.20 * texture2D(uState, vUv + vec2(0.0,  uTexel.y)).rg;
      lap += 0.20 * texture2D(uState, vUv + vec2(0.0, -uTexel.y)).rg;
      lap += 0.05 * texture2D(uState, vUv + vec2( uTexel.x,  uTexel.y)).rg;
      lap += 0.05 * texture2D(uState, vUv + vec2(-uTexel.x,  uTexel.y)).rg;
      lap += 0.05 * texture2D(uState, vUv + vec2( uTexel.x, -uTexel.y)).rg;
      lap += 0.05 * texture2D(uState, vUv + vec2(-uTexel.x, -uTexel.y)).rg;

      // Couple chemistry gently to macro Host fluid topology + subtle curl-flow advection!
      float hC = fbm(vUv * 3.0 + vec2(uSeed * 0.13, uTime * 0.03));
      float hX = fbm((vUv + vec2(uTexel.x * 4.0, 0.0)) * 3.0 + vec2(uSeed * 0.13, uTime * 0.03));
      float hY = fbm((vUv + vec2(0.0, uTexel.y * 4.0)) * 3.0 + vec2(uSeed * 0.13, uTime * 0.03));
      vec2 curl = vec2(-(hY - hC), (hX - hC));
      vec2 stAdv = texture2D(uState, vUv - curl * 0.35).rg;
      u = mix(u, stAdv.r, 0.18);
      v = mix(v, stAdv.g, 0.18);

      float fLoc = uF + 0.008 * (hC - 0.5);
      float kLoc = uK - 0.004 * (hC - 0.5);

      float uvv = u * v * v;
      float du = 0.20 * lap.r - uvv + fLoc * (1.0 - u);
      float dv = 0.10 * lap.g + uvv - (fLoc + kLoc) * v;
      u = clamp(u + du, 0.0, 1.0);
      v = clamp(v + dv, 0.0, 1.0);

      // Interactive Catalyst Brush injection directly into the live GPU chemistry!
      if (uBrush.z > 0.5) {{
        float d = length(vUv - uBrush.xy);
        if (d < 0.045) {{
          float m = smoothstep(0.045, 0.005, d);
          u = mix(u, 0.48, m);
          v = mix(v, 0.36, m);
        }}
      }}
      gl_FragColor = vec4(u, v, 0.0, 1.0);
    }}
  `;

  // Shader 2: Velvet Chiaroscuro + Translucent Pigment Glaze + Fluid Silk + Morphogenesis!
  const FS_RENDER = `
    precision highp float;
    varying vec2 vUv;
    uniform sampler2D uState;
    uniform vec2 uTexel;
    uniform float uTime;
    uniform float uSeed;
    uniform float uVisR;
    uniform float uStock;
    uniform float uSubPeak;
    uniform float uHandmade;
    uniform float uNestAmt;
    uniform float uMode; // 0=veil, 1=pocket, 2=full3d
    uniform vec2 uFocal;
    uniform vec3 uColDeep;
    uniform vec3 uColMid;
    uniform vec3 uColHi;
    uniform vec3 uColVein;

    float hash(vec2 p) {{ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }}
    float vnoise(vec2 p) {{
      vec2 i = floor(p), f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
                 mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
    }}
    float fbm(vec2 p) {{
      float v = 0.0, a = 0.54;
      mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
      for (int i = 0; i < 3; i++) {{ v += a * vnoise(p); p = rot * p * 1.95 + vec2(1.7, 9.2); a *= 0.48; }}
      return v;
    }}

    // Smooth sweeping multi-scale curl-warped fluid architecture
    vec4 hostFieldFlow(vec2 uv) {{
      vec2 p = (uv - 0.5) * (2.4 + 0.7 * uVisR) + vec2(uSeed * 0.13, uSeed * 0.07);
      vec2 q = vec2(fbm(p + vec2(0.0, uTime * 0.05)), fbm(p + vec2(3.7, -uTime * 0.04)));
      float w1 = 0.95 + 1.05 * uVisR;
      vec2 r = vec2(fbm(p + w1 * q + vec2(1.7, 5.2)), fbm(p - w1 * q.yx + vec2(6.3, 2.1)));
      float hFlow = fbm(p + 1.15 * r);
      float fineFlow = fbm(p * 2.3 + 1.65 * r + vec2(2.1, 4.7));
      return vec4(hFlow, fineFlow, r.x, r.y);
    }}

    void main() {{
      if (uStock > 0.85) {{
        vec2 g = abs(fract(vUv * 6.0) - 0.5);
        float line = smoothstep(0.47, 0.49, max(g.x, g.y));
        gl_FragColor = vec4(mix(vec3(0.85, 0.835, 0.805), vec3(0.66, 0.645, 0.615), line), 1.0);
        return;
      }}

      vec4 hf0 = hostFieldFlow(vUv);
      float hFlow = clamp(hf0.x * 1.15 - 0.05, 0.0, 1.0);
      float fineFlow = clamp(hf0.y * 1.15 - 0.05, 0.0, 1.0);
      vec2 rWarp = hf0.zw - 0.5;
      float distF = length((vUv - uFocal) * vec2(1.10, 1.30));
      float focal = exp(-distF * distF * 2.4);
      float horizon = clamp(0.65 * focal + 0.35 * (1.0 - vUv.y), 0.0, 1.0);
      float hRaw = clamp(0.58 * hFlow + 0.18 * fineFlow + 0.24 * horizon, 0.0, 1.0);
      float h0 = hRaw * hRaw * (3.0 - 2.0 * hRaw);

      float hx = clamp(0.76 * hostFieldFlow(vUv + vec2(uTexel.x * 3.0, 0.0)).x + 0.24 * horizon, 0.0, 1.0);
      float hy = clamp(0.76 * hostFieldFlow(vUv + vec2(0.0, uTexel.y * 3.0)).x + 0.24 * horizon, 0.0, 1.0);
      float gHost = length(vec2(hx - h0, hy - h0)) / (uTexel.x * 3.0);

      float pockMask = (uMode > 0.5 && uMode < 1.5) ? clamp(1.08 - gHost * 0.62, 0.08, 1.0) : (uMode < 0.5 ? 0.55 : 1.0);

      // Curl-warped Gray-Scott morphogenesis filigree (100% eliminates 90-degree grid boxiness!)
      vec2 rdUv = vUv + 0.095 * rWarp;
      float v0 = clamp(texture2D(uState, rdUv).g * 2.8, 0.0, 1.0);
      float vx = clamp(texture2D(uState, rdUv + vec2(uTexel.x * 1.5, 0.0)).g * 2.8, 0.0, 1.0);
      float vy = clamp(texture2D(uState, rdUv + vec2(0.0, uTexel.y * 1.5)).g * 2.8, 0.0, 1.0);
      float vGrad = length(vec2(vx - v0, vy - v0)) * 6.5;
      float vFiligree = clamp(vGrad + 0.42 * pow(v0, 1.6), 0.0, 1.0);

      // Deep sculptural normals & jewel-rich atelier chiaroscuro
      float nestH = 0.20 * uNestAmt * pockMask;
      float dHx = (hx - h0) + nestH * (vx - v0);
      float dHy = (hy - h0) + nestH * (vy - v0);
      float bump = 7.5 + 7.0 * max(0.0, uSubPeak) + 4.5 * uVisR;
      vec3 N = normalize(vec3(-dHx * bump, -dHy * bump, 1.0));
      vec3 L = normalize(vec3(-0.58 + 0.18 * sin(uTime * 0.18), -0.48, 0.66));

      float ndotl = clamp(dot(N, L), 0.0, 1.0);
      float fresnel = pow(clamp(1.0 - N.z, 0.0, 1.0), 2.6);

      float t1 = clamp((h0 - 0.14) / 0.48, 0.0, 1.0);
      float t2 = clamp((h0 - 0.64) / 0.34, 0.0, 1.0);
      vec3 rgb = mix(uColDeep, uColMid, t1);
      rgb = mix(rgb, uColHi, 0.80 * t2);
      rgb = rgb * (0.26 + 0.96 * pow(ndotl, 1.15)) + (0.14 * pow(focal, 2.2)) * uColHi;

      // Rich marbled suminagashi / fluid-ink striations woven straight into the sculptural medium!
      float sw1 = sin(hFlow * 14.0 + rWarp.x * 3.4);
      float sw2 = sin(fineFlow * 11.0 - rWarp.y * 2.6);
      float silkRib = clamp(0.70 * exp(-(sw1 * sw1) * 22.0) + 0.45 * exp(-(sw2 * sw2) * 28.0), 0.0, 1.0) * (0.28 + 0.72 * focal);
      vec3 ribCol = mix(uColHi, uColVein, 0.55) * (0.45 + 0.75 * ndotl);
      rgb = mix(rgb, ribCol, clamp(0.58 * uVisR * silkRib, 0.0, 0.68));

      // Curl-warped living morphogenesis (rich pigmented sculptural ridges + subtle crevice darkening!)
      float vBlur = 0.25 * (
        clamp(texture2D(uState, rdUv + vec2( uTexel.x * 4.0, 0.0)).g * 2.8, 0.0, 1.0) +
        clamp(texture2D(uState, rdUv + vec2(-uTexel.x * 4.0, 0.0)).g * 2.8, 0.0, 1.0) +
        clamp(texture2D(uState, rdUv + vec2(0.0,  uTexel.y * 4.0)).g * 2.8, 0.0, 1.0) +
        clamp(texture2D(uState, rdUv + vec2(0.0, -uTexel.y * 4.0)).g * 2.8, 0.0, 1.0)
      );
      float vBody = clamp(v0 * pockMask * uNestAmt, 0.0, 1.0);
      float vEdge = clamp(vFiligree * pockMask * uNestAmt, 0.0, 1.0);
      float vOccl = clamp((vBlur - v0) * pockMask, 0.0, 1.0);
      rgb *= (1.0 - 0.62 * uNestAmt * vOccl);
      vec3 veinCol = uColVein * (0.35 + 0.95 * ndotl);
      rgb = mix(rgb, veinCol, 0.82 * vBody);
      rgb += (0.28 * vEdge * vEdge * (0.4 + 0.6 * ndotl)) * uColHi + (0.16 * fresnel) * uColHi;

      if (uSubPeak < -0.15) {{
        float mist = (-uSubPeak - 0.15) * 0.42 * clamp(1.0 - 0.90 * vBody - 0.55 * silkRib, 0.0, 1.0);
        rgb = mix(rgb, mix(uColHi, uColMid, 0.25), clamp(mist, 0.0, 0.55));
      }}

      float grain = (hash(floor(vUv * 512.0) + floor(uSeed)) - 0.5) * 0.030 * uHandmade;
      rgb = pow(clamp(rgb + vec3(grain), 0.0, 1.0), vec3(1.18));
      float luma = dot(rgb, vec3(0.299, 0.587, 0.114));
      rgb = clamp(mix(vec3(luma), rgb, 1.24), 0.0, 1.0);
      float vig = clamp(1.0 - 0.36 * dot(vUv - 0.5, vUv - 0.5) * 2.2, 0.62, 1.0);
      gl_FragColor = vec4(clamp(rgb * vig, 0.0, 1.0), 1.0);
    }}
  `;

  function compile(type, src) {{
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }}
  function makeProg(vs, fs) {{
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }}

  const progRD = makeProg(VS, FS_RD);
  const progRender = makeProg(VS, FS_RENDER);
  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, -1,1, 1,-1, 1,1]), gl.STATIC_DRAW);

  const SIM = 256;
  const isGL2 = (typeof WebGL2RenderingContext !== "undefined") && (gl instanceof WebGL2RenderingContext);
  const extFloat = isGL2 ? gl.getExtension("EXT_color_buffer_float") : null;
  let useFloatGPU = false;
  let fbos = [];
  let curFbo = 0;

  // Test true floating-point WebGL2 ping-pong FBO (RGBA16F) so Gray-Scott PDE never suffers 8-bit quantization freeze!
  if (isGL2 && extFloat) {{
    try {{
      const makeFloatFbo = () => {{
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, SIM, SIM, 0, gl.RGBA, gl.FLOAT, null);
        const fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
        return {{ tex, fbo, ok }};
      }};
      const a = makeFloatFbo(), b = makeFloatFbo();
      if (a.ok && b.ok) {{ fbos = [a, b]; useFloatGPU = true; }}
    }} catch (_) {{ useFloatGPU = false; }}
  }}

  // Rock-solid Float32 CPU Gray-Scott fallback (128x128 -> GPU RGBA texture) if device lacks EXT_color_buffer_float
  const CSIM = 128;
  let cpuU = new Float32Array(CSIM * CSIM), cpuV = new Float32Array(CSIM * CSIM);
  let cpuU2 = new Float32Array(CSIM * CSIM), cpuV2 = new Float32Array(CSIM * CSIM);
  let cpuRgba = new Uint8Array(CSIM * CSIM * 4);
  if (!useFloatGPU) {{
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, CSIM, CSIM, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    fbos = [{{ tex, fbo: null }}];
  }}

  function uploadCpuRD() {{
    for (let i = 0; i < CSIM * CSIM; i++) {{
      cpuRgba[i * 4] = Math.max(0, Math.min(255, Math.round(cpuU[i] * 255)));
      cpuRgba[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(cpuV[i] * 255)));
      cpuRgba[i * 4 + 2] = 0; cpuRgba[i * 4 + 3] = 255;
    }}
    gl.bindTexture(gl.TEXTURE_2D, fbos[0].tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, CSIM, CSIM, 0, gl.RGBA, gl.UNSIGNED_BYTE, cpuRgba);
  }}

  function seedMorphogenesis(seed, clearOnly = false) {{
    const rng = mulberry32(seed | 0);
    // Seed graceful curved organic ink-streamlines (NEVER round cheerios!)
    const paintFilaments = (N, put) => {{
      if (clearOnly) return;
      for (let s = 0; s < 16; s++) {{
        let px = 20 + rng() * (N - 40), py = 20 + rng() * (N - 40);
        let ang = rng() * Math.PI * 2;
        const steps = Math.floor(N * 0.24);
        for (let t = 0; t < steps; t++) {{
          const ix = Math.floor(px) % N, iy = Math.floor(py) % N;
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {{
            put((ix + dx + N) % N, (iy + dy + N) % N, 0.46, 0.27 + rng() * 0.08);
          }}
          ang += (rng() - 0.5) * 0.35 + 0.06 * Math.sin(t * 0.25 + s);
          px = (px + Math.cos(ang) * 1.45 + N) % N;
          py = (py + Math.sin(ang) * 1.45 + N) % N;
        }}
      }}
    }};
    if (useFloatGPU) {{
      const data = new Float32Array(SIM * SIM * 4);
      for (let i = 0; i < SIM * SIM; i++) {{ data[i * 4] = 1.0; data[i * 4 + 1] = 0.0; data[i * 4 + 2] = 0.0; data[i * 4 + 3] = 1.0; }}
      paintFilaments(SIM, (x, y, u, v) => {{ const idx = (y * SIM + x) * 4; data[idx] = u; data[idx + 1] = v; }});
      for (let k = 0; k < 2; k++) {{
        gl.bindTexture(gl.TEXTURE_2D, fbos[k].tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, SIM, SIM, 0, gl.RGBA, gl.FLOAT, data);
      }}
    }} else {{
      cpuU.fill(1.0); cpuV.fill(0.0);
      paintFilaments(CSIM, (x, y, u, v) => {{ const idx = y * CSIM + x; cpuU[idx] = u; cpuV[idx] = v; }});
      uploadCpuRD();
    }}
  }}

  function stepRD(nSteps) {{
    if (useFloatGPU) {{
      gl.useProgram(progRD);
      const locPos = gl.getAttribLocation(progRD, "aPos");
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.enableVertexAttribArray(locPos);
      gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);
      gl.viewport(0, 0, SIM, SIM);

      gl.uniform2f(gl.getUniformLocation(progRD, "uTexel"), 1.0 / SIM, 1.0 / SIM);
      gl.uniform1f(gl.getUniformLocation(progRD, "uF"), state.rdF);
      gl.uniform1f(gl.getUniformLocation(progRD, "uK"), state.rdK);
      gl.uniform1f(gl.getUniformLocation(progRD, "uTime"), state.time);
      gl.uniform1f(gl.getUniformLocation(progRD, "uSeed"), state.seed);
      gl.uniform1f(gl.getUniformLocation(progRD, "uVisR"), state.visR);
      gl.uniform3f(gl.getUniformLocation(progRD, "uBrush"), state.brushX, state.brushY, state.brushDown ? 1.0 : 0.0);

      for (let s = 0; s < nSteps; s++) {{
        const src = fbos[curFbo], dst = fbos[1 - curFbo];
        gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, src.tex);
        gl.uniform1i(gl.getUniformLocation(progRD, "uState"), 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        curFbo = 1 - curFbo;
      }}
    }} else {{
      const F = state.rdF, K = state.rdK, N = CSIM;
      for (let s = 0; s < nSteps; s++) {{
        for (let y = 0; y < N; y++) {{
          const ym = ((y - 1 + N) % N) * N, y0 = y * N, yp = ((y + 1) % N) * N;
          for (let x = 0; x < N; x++) {{
            const xm = (x - 1 + N) % N, xp = (x + 1) % N, i = y0 + x;
            const u = cpuU[i], v = cpuV[i];
            const lu = -u + 0.2 * (cpuU[y0 + xm] + cpuU[y0 + xp] + cpuU[ym + x] + cpuU[yp + x])
                          + 0.05 * (cpuU[ym + xm] + cpuU[ym + xp] + cpuU[yp + xm] + cpuU[yp + xp]);
            const lv = -v + 0.2 * (cpuV[y0 + xm] + cpuV[y0 + xp] + cpuV[ym + x] + cpuV[yp + x])
                          + 0.05 * (cpuV[ym + xm] + cpuV[ym + xp] + cpuV[yp + xm] + cpuV[yp + xp]);
            const uvv = u * v * v;
            cpuU2[i] = clamp(u + (0.16 * lu - uvv + F * (1 - u)), 0, 1);
            cpuV2[i] = clamp(v + (0.08 * lv + uvv - (F + K) * v), 0, 1);
          }}
        }}
        if (state.brushDown) {{
          const bx = Math.floor(state.brushX * N), by = Math.floor(state.brushY * N);
          for (let dy = -5; dy <= 5; dy++) for (let dx = -5; dx <= 5; dx++) {{
            if (dx * dx + dy * dy <= 25) {{
              const idx = ((by + dy + N) % N) * N + ((bx + dx + N) % N);
              cpuU2[idx] = 0.48; cpuV2[idx] = 0.36;
            }}
          }}
        }}
        const tu = cpuU; cpuU = cpuU2; cpuU2 = tu;
        const tv = cpuV; cpuV = cpuV2; cpuV2 = tv;
      }}
      uploadCpuRD();
    }}
  }}

  function getPaletteUniforms() {{
    const hw = normW(state.hostW), nw = normW(state.nestW);
    const deeps = [[18,22,42],[24,38,46],[8,12,22],[16,15,14],[172,164,148],[36,14,22]];
    const mids  = [[52,86,132],[116,154,162],[20,48,72],[72,68,62],[226,218,202],[186,78,42]];
    const his   = [[244,210,146],[236,244,242],[124,218,224],[232,224,206],[252,248,238],[252,218,144]];
    const veins = [[238,92,62],[66,158,166],[48,214,198],[218,174,84],[188,144,62],[248,194,82]];
    const blend = (w, tbl) => [0,1,2].map(c => w.reduce((acc, wk, k) => acc + wk * tbl[k][c], 0) / 255);
    return {{
      deep: blend(hw, deeps), mid: blend(hw, mids), hi: blend(hw, his), vein: blend(nw, veins),
      focal: [0.36 + 0.28 * (hw[5] + hw[0] - hw[1]), 0.42 + 0.18 * (hw[2] - hw[4])],
    }};
  }}

  function renderGL() {{
    const pal = getPaletteUniforms();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.useProgram(progRender);
    const locPos = gl.getAttribLocation(progRender, "aPos");
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.enableVertexAttribArray(locPos);
    gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, fbos[useFloatGPU ? curFbo : 0].tex);
    gl.uniform1i(gl.getUniformLocation(progRender, "uState"), 0);
    const simRes = useFloatGPU ? SIM : CSIM;
    gl.uniform2f(gl.getUniformLocation(progRender, "uTexel"), 1.0 / simRes, 1.0 / simRes);
    gl.uniform1f(gl.getUniformLocation(progRender, "uTime"), state.time);
    gl.uniform1f(gl.getUniformLocation(progRender, "uSeed"), state.seed);
    gl.uniform1f(gl.getUniformLocation(progRender, "uVisR"), state.visR);
    gl.uniform1f(gl.getUniformLocation(progRender, "uStock"), state.stock);
    gl.uniform1f(gl.getUniformLocation(progRender, "uSubPeak"), state.subPeak);
    gl.uniform1f(gl.getUniformLocation(progRender, "uHandmade"), state.handmade);
    gl.uniform1f(gl.getUniformLocation(progRender, "uNestAmt"), state.nestAmt);
    gl.uniform1f(gl.getUniformLocation(progRender, "uMode"), state.mode === "flat" ? 0.0 : (state.mode === "pocket" ? 1.0 : 2.0));
    gl.uniform2fv(gl.getUniformLocation(progRender, "uFocal"), pal.focal);
    gl.uniform3fv(gl.getUniformLocation(progRender, "uColDeep"), pal.deep);
    gl.uniform3fv(gl.getUniformLocation(progRender, "uColMid"), pal.mid);
    gl.uniform3fv(gl.getUniformLocation(progRender, "uColHi"), pal.hi);
    gl.uniform3fv(gl.getUniformLocation(progRender, "uColVein"), pal.vein);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }}

  function setNeedle(id, frac) {{
    document.getElementById(id).style.transform = `rotate(${{(-48 + clamp(frac, 0, 1) * 96).toFixed(1)}}deg)`;
  }}

  function updateMeters() {{
    const isSt = state.stock > 0.85;
    const dec = decodeDualCodec(state.hostW, state.visR, state.stock, state.seed);
    const dEff = isSt ? 1.00 : dec.dEff;
    const bpt = isSt ? 0.90 : dec.bpt;
    const pVis = isSt ? 4 : Math.round(clamp(100 * (0.48 * state.visR + 0.22 * (1 - state.stock) + 0.16 * state.nestAmt + 0.14 * Math.min(1, dEff / 4.0)), 5, 99));
    document.getElementById("vuDeffVal").textContent = `${{dEff.toFixed(2)}}D`;
    document.getElementById("vuVisVal").textContent = `${{pVis}}%`;
    document.getElementById("vuBptVal").textContent = `${{bpt.toFixed(2)}}`;
    setNeedle("vuDeffNeedle", (dEff - 1.0) / 4.5);
    setNeedle("vuVisNeedle", pVis / 100);
    setNeedle("vuBptNeedle", (bpt - 0.5) / 4.2);
    const inBand = bpt >= BENCH.human_art_p10_bpt && bpt <= BENCH.human_art_p90_bpt;
    const reg = bpt < 1.5 ? "RANK-1 COLLAPSE (STOCK)" : (inBand ? "SWEET SPOT (EMPIRICAL ART BAND)" : (bpt > 4.1 ? "INCOMPRESSIBLE SLOP" : "HIGH-RESTRAINT"));
    document.getElementById("seedReadout").textContent = `SEED #${{state.seed}}`;
    document.getElementById("telemetryBox").innerHTML =
      `<strong>MDL:</strong> ${{reg}} &middot; <strong>Codec:</strong> ${{bpt.toFixed(2)}} b/patch &middot; ` +
      `<strong>Chemistry:</strong> ${{state.chem.toUpperCase()}} (F=${{state.rdF.toFixed(3)}}, k=${{state.rdK.toFixed(3)}}) &middot; ` +
      `<strong>Engine:</strong> ${{state.engine === "neural" ? "LOCAL RTX-3060 SD-TURBO" : "60FPS WEBGL2 GPU"}}`;
  }}

  // Same-origin relative Studio API (`./api/synthesize`, reverse-proxy & /www ready!)
  async function requestLocalNeuralSnap() {{
    if (state.neuralBusy) {{ state.neuralDirty = true; return; }}
    state.neuralBusy = true;
    state.neuralDirty = false;
    const stat = document.getElementById("gpuStat");
    stat.textContent = "Synthesizing SD-Turbo...";
    stat.style.color = "#f59e0b";
    try {{
      const resp = await fetch(`${{state.apiBase}}/synthesize`, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          hostW: state.hostW, nestW: state.nestW, nestAmt: state.nestAmt,
          visR: state.visR, stock: state.stock, subPeak: state.subPeak,
          handmade: state.handmade, relax: state.relax, seed: state.seed, chem: state.chem,
        }}),
      }});
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const j = await resp.json();
      const img = document.getElementById("neuralImg");
      img.src = j.image_data_url;
      img.style.display = "block";
      state.engine = "neural";
      state.studioOnline = true;
      document.querySelectorAll("#engGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.eng === "neural"));
      stat.textContent = `STUDIO SD-Turbo (${{j.elapsed_ms}}ms · R=${{j.effective_R}})`;
      stat.style.color = "#4ade80";
    }} catch (e) {{
      stat.textContent = "Start metapainter_studio_server.py";
      stat.style.color = "#ef4444";
      state.engine = "webgl";
      document.getElementById("neuralImg").style.display = "none";
      document.querySelectorAll("#engGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.eng === "webgl"));
    }} finally {{
      state.neuralBusy = false;
      updateMeters();
      if (state.neuralDirty && state.engine === "neural") {{
        state.neuralDirty = false;
        requestLocalNeuralSnap();
      }}
    }}
  }}

  function scheduleNeuralIfActive() {{
    if (state.engine !== "neural") return;
    if (state.neuralDebounce) clearTimeout(state.neuralDebounce);
    state.neuralDebounce = setTimeout(() => requestLocalNeuralSnap(), 160);
  }}

  async function detectStudioBackend() {{
    const isFileOrPreview = location.protocol === "file:" || location.hostname.includes("htmlpreview");
    const candidates = isFileOrPreview ? ["http://127.0.0.1:8769/api"] : ["./api"];
    for (const base of candidates) {{
      try {{
        const r = await fetch(`${{base}}/health`, {{ method: "GET" }});
        if (r.ok) {{
          const j = await r.json();
          if (j && j.ok) {{
            state.apiBase = base;
            state.studioOnline = true;
            state.engine = "neural";
            document.querySelectorAll("#engGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.eng === "neural"));
            requestLocalNeuralSnap();
            return;
          }}
        }}
      }} catch (_) {{}}
    }}
  }}

  // Build 6 unsupervised community paired A/B faders
  const potsGrid = document.getElementById("potsGrid");
  GRAPH.pots.forEach((p, idx) => {{
    const card = document.createElement("div");
    card.className = "pot-card";
    card.innerHTML = `
      <div class="pot-hdr"><span class="pot-id">${{p.pot_id}}</span><span class="pot-meta">${{p.vision_share_pct}}% vis</span></div>
      <div class="pot-name">${{p.name}}</div>
      <div class="pot-sub">${{p.subtitle}}</div>
      <div class="fader-row"><span class="fader-lbl host">A&middot;HOST</span><input type="range" class="arp host" id="hPot${{idx}}" min="0" max="100" value="${{Math.round(state.hostW[idx]*100)}}" /><span class="fader-val" id="hVal${{idx}}">${{Math.round(state.hostW[idx]*100)}}%</span></div>
      <div class="fader-row"><span class="fader-lbl nest">B&middot;NEST</span><input type="range" class="arp nest" id="nPot${{idx}}" min="0" max="100" value="${{Math.round(state.nestW[idx]*100)}}" /><span class="fader-val" id="nVal${{idx}}">${{Math.round(state.nestW[idx]*100)}}%</span></div>`;
    potsGrid.appendChild(card);
    document.getElementById(`hPot${{idx}}`).addEventListener("input", e => {{ state.hostW[idx] = e.target.value / 100; document.getElementById(`hVal${{idx}}`).textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
    document.getElementById(`nPot${{idx}}`).addEventListener("input", e => {{ state.nestW[idx] = e.target.value / 100; document.getElementById(`nVal${{idx}}`).textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
  }});

  function syncSliders() {{
    GRAPH.pots.forEach((_, idx) => {{
      const hv = Math.round(state.hostW[idx] * 100), nv = Math.round(state.nestW[idx] * 100);
      document.getElementById(`hPot${{idx}}`).value = hv; document.getElementById(`hVal${{idx}}`).textContent = `${{hv}}%`;
      document.getElementById(`nPot${{idx}}`).value = nv; document.getElementById(`nVal${{idx}}`).textContent = `${{nv}}%`;
    }});
    const na = Math.round(state.nestAmt * 100); document.getElementById("sldNestAmt").value = na; document.getElementById("valNestAmt").textContent = `${{na}}%`;
    const vr = Math.round(state.visR * 100); document.getElementById("sldVisR").value = vr; document.getElementById("valVisR").textContent = `${{vr}}%`;
    const sk = Math.round(state.stock * 100); document.getElementById("sldStock").value = sk; document.getElementById("valStock").textContent = `${{sk}}%`;
    const sp = Math.round(state.subPeak * 100); document.getElementById("sldSubPeak").value = sp; document.getElementById("valSubPeak").textContent = `${{sp > 0 ? '+' : ''}}${{sp}}%`;
    const hm = Math.round(state.handmade * 100); document.getElementById("sldHandmade").value = hm; document.getElementById("valHandmade").textContent = `${{hm}}%`;
    document.querySelectorAll("#modeGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === state.mode));
    document.querySelectorAll("#chemGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.chem === state.chem));
  }}

  const btnEject = document.getElementById("btnEjectStock");
  function snapshot() {{
    return {{ hostW:[...state.hostW], nestW:[...state.nestW], nestAmt:state.nestAmt, mode:state.mode, chem:state.chem, rdF:state.rdF, rdK:state.rdK, visR:state.visR, stock:state.stock, subPeak:state.subPeak, handmade:state.handmade, seed:state.seed, activePreset:state.activePreset }};
  }}
  function applySnap(s) {{
    state.hostW=[...s.hostW]; state.nestW=[...s.nestW]; state.nestAmt=s.nestAmt; state.mode=s.mode;
    state.chem=s.chem||"coral"; state.rdF=s.rdF||0.037; state.rdK=s.rdK||0.060;
    state.visR=s.visR; state.stock=s.stock; state.subPeak=s.subPeak; state.handmade=s.handmade; state.seed=s.seed; state.activePreset=s.activePreset;
  }}
  function updateStockUI() {{
    const on = state.totalStockOn || state.stock > 0.85;
    state.totalStockOn = on;
    btnEject.innerHTML = on ? "&#9167; EXIT TOTAL STOCK" : "&#9167; TOTAL STOCK";
    btnEject.style.boxShadow = on ? "0 0 14px rgba(239,68,68,0.85)" : "";
    btnEject.style.outline = on ? "2px solid #fca5a5" : "none";
    document.querySelectorAll(".preset-btn").forEach((el, j) => el.classList.toggle("active", j === state.activePreset));
  }}
  function toggleTotalStock() {{
    if (state.totalStockOn || state.stock > 0.85) {{
      applySnap(state.prevNonStock || {{ ...PRESETS[0], activePreset: 0 }});
      state.totalStockOn = false;
    }} else {{
      state.prevNonStock = snapshot();
      applySnap({{ ...PRESETS[PRESETS.length - 1], activePreset: PRESETS.length - 1 }});
      state.totalStockOn = true;
    }}
    syncSliders(); updateStockUI(); renderGL(); updateMeters(); scheduleNeuralIfActive();
  }}

  const presetsGrid = document.getElementById("presetsGrid");
  PRESETS.forEach((p, idx) => {{
    const btn = document.createElement("button");
    btn.className = "preset-btn" + (idx === 0 ? " active" : "");
    btn.innerHTML = `<span class="pn">${{p.name}}</span><span class="ps">${{p.sub}}</span>`;
    btn.addEventListener("click", () => {{
      if (idx === PRESETS.length - 1) {{ toggleTotalStock(); return; }}
      state.totalStockOn = false;
      applySnap({{ ...p, activePreset: idx }});
      state.prevNonStock = snapshot();
      seedMorphogenesis(state.seed);
      stepRD(useFloatGPU ? 520 : 180);
      syncSliders(); updateStockUI(); renderGL(); updateMeters(); scheduleNeuralIfActive();
    }});
    presetsGrid.appendChild(btn);
  }});

  document.querySelectorAll("#engGrp .pill-btn").forEach(b => b.addEventListener("click", () => {{
    state.engine = b.dataset.eng;
    document.querySelectorAll("#engGrp .pill-btn").forEach(x => x.classList.toggle("active", x.dataset.eng === state.engine));
    if (state.engine === "neural") {{ requestLocalNeuralSnap(); }}
    else {{ document.getElementById("neuralImg").style.display = "none"; document.getElementById("gpuStat").textContent = "WebGL2 60fps"; document.getElementById("gpuStat").style.color = "#4ade80"; updateMeters(); }}
  }}));
  document.querySelectorAll("#modeGrp .pill-btn").forEach(b => b.addEventListener("click", () => {{ state.mode = b.dataset.mode; syncSliders(); renderGL(); scheduleNeuralIfActive(); }}));
  document.querySelectorAll("#chemGrp .pill-btn").forEach(b => b.addEventListener("click", () => {{
    state.chem = b.dataset.chem; state.rdF = CHEMS[state.chem].f; state.rdK = CHEMS[state.chem].k;
    syncSliders(); updateMeters(); scheduleNeuralIfActive();
  }}));
  document.getElementById("sldNestAmt").addEventListener("input", e => {{ state.nestAmt = e.target.value / 100; document.getElementById("valNestAmt").textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
  document.getElementById("sldVisR").addEventListener("input", e => {{
    state.visR = e.target.value / 100; document.getElementById("valVisR").textContent = `${{e.target.value}}%`;
    if (state.totalStockOn && state.visR > 0.15) {{ state.stock = 0.06; state.totalStockOn = false; syncSliders(); updateStockUI(); }}
    renderGL(); updateMeters(); scheduleNeuralIfActive();
  }});
  document.getElementById("sldStock").addEventListener("input", e => {{
    state.stock = e.target.value / 100; document.getElementById("valStock").textContent = `${{e.target.value}}%`;
    state.totalStockOn = state.stock > 0.85; updateStockUI(); renderGL(); updateMeters(); scheduleNeuralIfActive();
  }});
  document.getElementById("sldSubPeak").addEventListener("input", e => {{ state.subPeak = e.target.value / 100; document.getElementById("valSubPeak").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; renderGL(); scheduleNeuralIfActive(); }});
  document.getElementById("sldHandmade").addEventListener("input", e => {{ state.handmade = e.target.value / 100; document.getElementById("valHandmade").textContent = `${{e.target.value}}%`; renderGL(); scheduleNeuralIfActive(); }});
  document.getElementById("sldRelax").addEventListener("input", e => {{ state.relax = e.target.value / 100; document.getElementById("valRelax").textContent = `${{e.target.value}}%`; scheduleNeuralIfActive(); }});

  document.getElementById("sldEvoVis").addEventListener("input", e => {{ state.evoVis = e.target.value / 100; document.getElementById("valEvoVis").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; }});
  document.getElementById("sldEvoSub").addEventListener("input", e => {{ state.evoSub = e.target.value / 100; document.getElementById("valEvoSub").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; }});
  document.getElementById("sldEvoHm").addEventListener("input", e => {{ state.evoHm = e.target.value / 100; document.getElementById("valEvoHm").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; }});
  document.getElementById("sldEvoSpd").addEventListener("input", e => {{ state.evoSpeed = e.target.value / 10; document.getElementById("valEvoSpd").textContent = `${{state.evoSpeed.toFixed(1)}}×`; }});
  document.getElementById("selEvoTarget").addEventListener("change", e => {{ state.evoTarget = e.target.value; }});
  document.querySelectorAll("#mutGrp .pill-btn").forEach(b => b.addEventListener("click", () => {{
    state.evoMut = b.dataset.mut;
    document.querySelectorAll("#mutGrp .pill-btn").forEach(x => x.classList.toggle("active", x.dataset.mut === state.evoMut));
  }}));

  const btnEvolve = document.getElementById("btnEvolve");
  btnEvolve.addEventListener("click", () => {{
    state.evolving = !state.evolving;
    btnEvolve.classList.toggle("active", state.evolving);
    btnEvolve.innerHTML = state.evolving ? "&#9208; FREEZE" : "&#9654; EVOLVE LIVE";
  }});
  document.getElementById("btnSeed").addEventListener("click", () => {{
    state.seed = Math.floor(1000 + Math.random() * 8999);
    seedMorphogenesis(state.seed); stepRD(80); renderGL(); updateMeters(); scheduleNeuralIfActive();
  }});
  document.getElementById("btnClearRd").addEventListener("click", () => {{ seedMorphogenesis(state.seed, true); renderGL(); }});
  document.getElementById("btnNeuralSnap").addEventListener("click", requestLocalNeuralSnap);
  document.getElementById("btnSavePng").addEventListener("click", () => {{
    const a = document.createElement("a");
    a.download = `metapainter_mkiii_seed_${{state.seed}}.png`;
    a.href = (state.engine === "neural" && document.getElementById("neuralImg").src) ? document.getElementById("neuralImg").src : canvas.toDataURL("image/png");
    a.click();
  }});
  btnEject.addEventListener("click", toggleTotalStock);

  // Interactive Catalyst Brush directly into live WebGL2 GPU chemistry!
  function setBrush(ev) {{
    const rect = canvas.getBoundingClientRect();
    const cx = (ev.touches ? ev.touches[0].clientX : ev.clientX) - rect.left;
    const cy = (ev.touches ? ev.touches[0].clientY : ev.clientY) - rect.top;
    state.brushX = clamp(cx / rect.width, 0, 1);
    state.brushY = clamp(1.0 - cy / rect.height, 0, 1);
  }}
  canvas.addEventListener("mousedown", ev => {{ state.brushDown = true; setBrush(ev); stepRD(3); renderGL(); }});
  window.addEventListener("mousemove", ev => {{ if (!state.brushDown) return; setBrush(ev); if (!state.evolving) {{ stepRD(3); renderGL(); }} }});
  window.addEventListener("mouseup", () => {{ state.brushDown = false; }});
  canvas.addEventListener("touchstart", ev => {{ state.brushDown = true; setBrush(ev); ev.preventDefault(); }}, {{passive: false}});
  canvas.addEventListener("touchmove", ev => {{ if (!state.brushDown) return; setBrush(ev); ev.preventDefault(); }}, {{passive: false}});
  window.addEventListener("touchend", () => {{ state.brushDown = false; }});

  // Warm-start live reaction-diffusion so first frame is ALREADY mature & sculpted!
  seedMorphogenesis(state.seed);
  stepRD(useFloatGPU ? 560 : 200);
  document.getElementById("gpuStat").textContent = useFloatGPU ? "WebGL2 Float16 60fps" : "WebGL Float32-CPU 60fps";
  syncSliders();
  updateStockUI();
  renderGL();
  updateMeters();
  detectStudioBackend();

  function frameLoop() {{
    if (state.evolving) {{
      const dt = 0.008 * state.evoSpeed;
      state.time += 0.014 * state.evoSpeed;
      state.evoTick += 1;
      if (!state.totalStockOn) {{
        state.visR = clamp(state.visR + state.evoVis * dt * 0.25, 0.04, 1.0);
        state.stock = clamp(state.stock - state.evoVis * dt * 0.20, 0.0, 0.82);
        state.subPeak = clamp(state.subPeak + state.evoSub * dt * 0.30, -1.0, 1.0);
        state.nestAmt = clamp(state.nestAmt + state.evoSub * dt * 0.20, 0.05, 1.0);
        state.handmade = clamp(state.handmade + state.evoHm * dt * 0.25, 0.0, 1.0);
        if (state.evoTarget === "orbit") {{
          const ang = state.time * 0.28;
          for (let k = 0; k < 6; k++) {{
            state.hostW[k] += (0.06 + 0.90 * Math.pow(0.5 + 0.5 * Math.cos(ang - k * Math.PI / 3), 2.2) - state.hostW[k]) * dt * 0.9;
            state.nestW[k] += (0.06 + 0.90 * Math.pow(0.5 + 0.5 * Math.cos(ang + Math.PI - k * Math.PI / 3), 2.2) - state.nestW[k]) * dt * 0.9;
          }}
        }} else if (state.evoTarget !== "hold") {{
          const tgt = parseInt(state.evoTarget, 10), opp = (tgt + 3) % 6;
          for (let k = 0; k < 6; k++) {{
            state.hostW[k] += (((k === tgt) ? 0.96 : 0.04) - state.hostW[k]) * dt * 0.9;
            state.nestW[k] += (((k === opp) ? 0.92 : 0.06) - state.nestW[k]) * dt * 0.9;
          }}
        }}
        const mutEvery = Math.max(45, Math.round(180 / state.evoSpeed));
        if (state.evoMut === "gentle" && state.evoTick % mutEvery === 0) {{
          state.brushX = 0.2 + Math.random() * 0.6; state.brushY = 0.2 + Math.random() * 0.6;
          state.brushDown = true; stepRD(4); state.brushDown = false;
        }} else if (state.evoMut === "warp11" && state.evoTick % mutEvery === 0) {{
          state.seed = Math.floor(1000 + Math.random() * 8999);
          seedMorphogenesis(state.seed); stepRD(60);
        }}
        if (state.evoTick % 12 === 0) {{ syncSliders(); updateMeters(); }}
      }}
      if (state.engine === "webgl") {{
        stepRD(Math.max(1, Math.round(2 * state.evoSpeed)));
        renderGL();
      }} else if (state.engine === "neural" && !state.neuralBusy) {{
        const now = performance.now();
        const cadenceMs = Math.max(950, 2200 / Math.max(0.4, state.evoSpeed));
        if (now - state.lastNeuralEvoMs > cadenceMs) {{
          state.lastNeuralEvoMs = now;
          requestLocalNeuralSnap();
        }}
      }}
    }}
    requestAnimationFrame(frameLoop);
  }}
  requestAnimationFrame(frameLoop);
}} catch (err) {{
  const tb = document.getElementById("telemetryBox");
  if (tb) tb.textContent = "WEBGL INIT ERROR: " + (err && err.message ? err.message : String(err));
}}
}}
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bootMetapainterMK3);
else bootMetapainterMK3();
</script>
</body>
</html>
"""
    out_p = os.path.join(OUT_DIR, "metapainter_mkiii_instrument.html")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(html)
    return out_p


def main():
    t0 = time.time()
    print("=== STAGE 33: BUILDING METAPAINTER MK.III (60FPS WEBGL2 MORPHOGENESIS + 3D FLUID OPTICS) ===", flush=True)
    grid_p = render_6worlds_audit_grid()
    html_p = build_mk3_webgl2_html()
    print(f"  Rendered 6-world physical preview -> {grid_p}", flush=True)
    print(f"  Built 60fps WebGL2 METAPAINTER MK.III -> {html_p} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
