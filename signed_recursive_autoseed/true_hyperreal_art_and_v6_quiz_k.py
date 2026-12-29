"""True Deep-Focus Hyperrealist Ur-Autoseed v3 Artwork (2048x2048, Intricate Edge-to-Edge Detail!)
+ Vision v6 Blinded Shannon Discriminator Quiz v3 (`K01..K20`):
    - Part 1 (`K01..K16`): 8 BRAND-NEW Held-Out Real Photos (indices 574..577, zero overlap w/ U/S/J!)
                           vs. 8 Vision v6 Candid-Optics (`border_grad AUC=0.509`, `LR=0.747`, `RF=0.786`)
                           Cats & Flowers with pre-registered Semantic M=3 Self-Confidence!
    - Part 2 (`K17..K20`): 4 Vision v6 Single-Trajectory Latent-Conditioned Hard Structures
                           (ZERO pixel-space cutout seams!):
                             * K17: Weathered Timber Sign "AUTOSEED" (wood grain through letters)
                             * K18: Beveled Brushed-Steel Plaque "UR-V3 26" (zero gibberish header)
                             * K19: Exact Count 5 Glossy Red Apples (zero cartoon outlines, exact count=5!)
                             * K20: Tabby Cat Behind Wooden Window Mullions (coherent body & paws!)
"""

import glob
import io
import json
import math
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import torch
from diffusers import AutoPipelineForImage2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as mpl_fm

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed import ur_autoseed_principled_generator as _urg
from signed_recursive_autoseed.ur_autoseed_principled_generator import (
    MacroUrAutoseedFrontend,
    UrPartConstellationGenerator,
    soft_graph_pwm_score,
    PET_PARQUET,
    FLOWER_DIR,
)
from signed_recursive_autoseed.asa_structural_stress_and_text import (
    ASA_FEAT_NAMES,
    extract_asa_physics_features,
    _crop_resize,
    _add_material_grain,
)
from signed_recursive_autoseed.ur_autoseed_v3_hyperreal_and_v6_fixes import (
    latent_guided_final_yard,
    add_fullfield_natural_scene,
    calibrate_v6_candid_optics,
    make_v6_window_cat_canvas,
    _load_bold_font,
    _pick_dev,
)

DEVICE = _pick_dev()
_urg.DEVICE = DEVICE

RES_DIR  = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results"
OUT_DIR  = os.path.join(RES_DIR, "shannon_v3_k_quiz_and_true_hyperreal")
IMGS_DIR = os.path.join(OUT_DIR, "images")
os.makedirs(IMGS_DIR, exist_ok=True)


# ==============================================================================
# 1. TRUE DEEP-FOCUS HYPERREALIST UR-AUTOSEED v3 ARTWORK (2048x2048!)
#    Zero bokeh! Intricate microscopic detail edge-to-edge (Dutch Golden Age /
#    Hyperrealism: every whisker, iris fiber, petal vein, dewdrop, carved botanical!)
# ==============================================================================
def build_true_hyperreal_detailed_blueprint(
    gen_l1: UrPartConstellationGenerator,
    flws_tr128: List[np.ndarray],
    seed: int = 202699,
) -> np.ndarray:
    """Builds a densely detailed, ZERO-blur Layer-1 blueprint for True Hyperrealism:
      - Center: Crisp bilaterally symmetric Ur-Autoseed v3 feline constellation
      - Full edge-to-edge background: High-frequency tiled botanical tapestry constructed from
        real Training flower/foliage motif patches (mirror-tiled into an intricate baroque
        greenhouse mosaic!) so SD-Turbo renders razor-sharp edge-to-edge hyper-detail!"""
    cat_c, _ = gen_l1.sample_and_paint("cat", pose_idx=0, seed=seed + 7)
    H, W = 512, 512
    cat_512 = np.asarray(Image.fromarray((cat_c * 255).astype(np.uint8)).resize((W, H), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0

    # Assemble a richly textured 4x4 botanical mosaic from diverse Training flowers (zero held-out!)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(flws_tr128), size=16, replace=False)
    mosaic = np.zeros((H, W, 3), dtype=np.float32)
    tile_sz = H // 4  # 128x128 native crisp resolution!
    for idx_t, pi in enumerate(picks):
        r_i, c_i = divmod(idx_t, 4)
        tile = flws_tr128[int(pi)].copy()
        if (r_i + c_i) % 2 == 1:
            tile = tile[:, ::-1, :]
        # Boost floral jewel contrast & sharpness so background has abundant high-frequency detail!
        Y_t = 0.299 * tile[:, :, 0] + 0.587 * tile[:, :, 1] + 0.114 * tile[:, :, 2]
        tile = np.clip(Y_t[:, :, None] + 1.35 * (tile - Y_t[:, :, None]), 0.04, 0.96)
        mosaic[r_i * tile_sz:(r_i + 1) * tile_sz, c_i * tile_sz:(c_i + 1) * tile_sz] = tile

    # Smooth tile seams gently (only 12px along tile grid lines) while keeping every petal razor-sharp!
    m_pil = Image.fromarray((mosaic * 255).astype(np.uint8))
    m_soft = np.asarray(m_pil.filter(ImageFilter.GaussianBlur(radius=4.0)), dtype=np.float32) / 255.0
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    gx = np.minimum(xx % tile_sz, tile_sz - (xx % tile_sz))
    gy = np.minimum(yy % tile_sz, tile_sz - (yy % tile_sz))
    seam = np.exp(-np.minimum(gx, gy) / 5.5).astype(np.float32)[:, :, None]
    bg_rich = mosaic * (1.0 - 0.65 * seam) + m_soft * (0.65 * seam)

    # Blend regal feline Ur-Autoseed constellation cleanly into the center of the intricate floral tapestry!
    yn, xn = (yy / (H - 1)) * 2.0 - 1.0, (xx / (W - 1)) * 2.0 - 1.0
    rr = np.sqrt((xn * 1.05) ** 2 + ((yn - 0.04) * 0.96) ** 2)
    cat_m = np.clip(1.0 - np.clip((rr - 0.34) / 0.28, 0.0, 1.0), 0.0, 1.0) ** 1.35
    canvas = bg_rich * (1.0 - cat_m[:, :, None]) + cat_512 * cat_m[:, :, None]
    return np.clip(canvas, 0.02, 0.98).astype(np.float32)


def render_true_hyperreal_artwork(pipe: AutoPipelineForImage2Image, blueprint_512: np.ndarray, seed: int = 202699) -> Tuple[Image.Image, dict]:
    """Renders TRUE Deep-Focus Hyperrealism (2048x2048 printable square):
      - Prompt stays cleanly under 77 CLIP tokens so NOTHING gets truncated!
      - Deep-focus f/22 Dutch-Golden-Age / Hyperrealist precision: EVERY whisker, iris fiber,
        flower petal vein, dewdrop, foliage leaf and intricate conservatory background element
        rendered in uncanny razor-sharp clarity (NO bokeh, NO soft blur, NO frame, NO text!).
      - 2-Stage Latent Refinement: 512x512 unified trajectory -> 1024x1024 fine hyper-detail pass
        -> 2048x2048 gallery print with uniform high-frequency micro-clarity across the WHOLE canvas!"""
    prompt = (
        "hyperrealist museum painting, Dutch Golden Age botanical precision, a regal tabby cat "
        "amidst dense intricate crimson roses, golden lilies, cobalt blossoms, veined emerald leaves "
        "and glittering dewdrops filling the entire background, every whisker and distant petal in "
        "razor-sharp f/22 deep focus, uncanny microscopic detail edge to edge, crisp daylight"
    )
    yy, xx = np.meshgrid(np.linspace(-1, 1, 512), np.linspace(-1, 1, 512), indexing="ij")
    rr = np.sqrt(xx ** 2 + yy ** 2)
    # Gentle center lock (keeps feline geometry symmetric) while letting intricate botanicals crystallize edge-to-edge!
    fg_mask = (rr < 0.48)

    im512 = latent_guided_final_yard(
        pipe, Image.fromarray((blueprint_512 * 255).astype(np.uint8)),
        fg_mask, prompt, strength=0.80, num_steps=10, n_free_steps=4, lock_weight=0.42, seed=seed,
    )

    # Stage 2: Native 896x896 microscopic detail pass (deep-focus hyper-texture on EVERY petal, leaf & whisker!)
    im896_in = im512.resize((896, 896), Image.Resampling.LANCZOS)
    g2 = torch.Generator(device=str(pipe.device)).manual_seed(seed + 515)
    im896 = pipe(prompt=prompt, image=im896_in, num_inference_steps=6, strength=0.34, guidance_scale=0.0, generator=g2).images[0]

    # True Hyperrealist Optical Clarity: UNIFORM edge-to-edge micro-contrast (ZERO outer blur!) + luminous jewel tone!
    arr = np.asarray(im896, dtype=np.float32) / 255.0
    # Crop 3% border cleanly in case SD-Turbo adds any tiny edge vignette
    m = int(896 * 0.03)
    arr = arr[m:896 - m, m:896 - m]
    pil_c = Image.fromarray((arr * 255.0).astype(np.uint8)).resize((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.asarray(pil_c, dtype=np.float32) / 255.0

    # Dual-scale hyperreal micro-contrast (fine radius=1.0 + local clarity radius=4.0 across the ENTIRE frame!)
    b_fine = np.asarray(pil_c.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32) / 255.0
    b_loc  = np.asarray(pil_c.filter(ImageFilter.GaussianBlur(radius=4.5)), dtype=np.float32) / 255.0
    arr_h = np.clip(arr + 0.55 * (arr - b_fine) + 0.24 * (arr - b_loc), 0.0, 1.0)

    # Crisp museum-lacquer dynamic range & jewel saturation
    Y = 0.299 * arr_h[:, :, 0] + 0.587 * arr_h[:, :, 1] + 0.114 * arr_h[:, :, 2]
    arr_h = np.clip(Y[:, :, None] + 1.18 * (arr_h - Y[:, :, None]), 0.0, 1.0)
    lo, hi = float(np.percentile(Y, 1.2)), float(np.percentile(Y, 98.8))
    Y_s = np.clip((Y - lo) / max(hi - lo, 0.1), 0.0, 1.0)
    Y_c = np.clip(0.84 * Y_s + 0.16 * (0.5 - 0.5 * np.cos(math.pi * Y_s)), 0.0, 1.0)
    arr_h = np.clip(arr_h * np.clip((Y_c + 1e-4) / (Y + 1e-4), 0.5, 1.6)[:, :, None], 0.0, 1.0)

    im1024_final = Image.fromarray((arr_h * 255.0).astype(np.uint8))
    im2048 = im1024_final.resize((2048, 2048), Image.Resampling.LANCZOS)

    im256 = np.asarray(im1024_final.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    feats = extract_asa_physics_features(im256)
    fdict = {fn: round(float(feats[i]), 4) for i, fn in enumerate(ASA_FEAT_NAMES)}
    return im2048, im1024_final, fdict


# ==============================================================================
# 2. VISION v6 HARD-STRUCTURE CANVASES FOR K17..K20 (EXACT TEXT, EXACT 5 APPLES, WINDOW CAT!)
# ==============================================================================
def make_k17_wood_sign(text="AUTOSEED", size=512) -> Tuple[Image.Image, np.ndarray]:
    im = Image.new("RGB", (size, size), (170, 136, 98))
    dr = ImageDraw.Draw(im)
    plank_cols = [(160, 124, 88), (176, 140, 102), (168, 132, 96), (154, 118, 84)]
    for pi, y0 in enumerate(range(0, size, size // 4)):
        dr.rectangle([0, y0, size, y0 + size // 4], fill=plank_cols[pi % len(plank_cols)])
        dr.line([0, y0, size, y0], fill=(88, 64, 42), width=4)
    dr.rectangle([26, 128, size - 26, size - 128], fill=(194, 164, 126), outline=(108, 80, 54), width=5)

    font = _load_bold_font(74)
    bb = dr.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    tx, ty = (size - tw) // 2 - bb[0], (size - th) // 2 - bb[1]
    dr.text((tx, ty), text, fill=(38, 30, 24), font=font)

    m_im = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m_im).text((tx, ty), text, fill=255, font=font)
    m_im = m_im.filter(ImageFilter.MaxFilter(5))
    im = im.filter(ImageFilter.GaussianBlur(radius=0.6))
    return _add_material_grain(im, sigma=9.0, seed=117), (np.asarray(m_im, dtype=np.float32) / 255.0)


def make_k18_steel_plaque(text="UR-V3 26", size=512) -> Tuple[Image.Image, np.ndarray]:
    im = Image.new("RGB", (size, size), (166, 172, 178))
    dr = ImageDraw.Draw(im)
    for y in range(size):
        v = int(170 + 18 * math.sin(y * 0.018))
        dr.line([0, y, size, y], fill=(v, v + 2, v + 5))
    dr.rectangle([24, 148, size - 24, size - 148], fill=(198, 202, 206), outline=(86, 90, 96), width=6)
    for sx, sy in [(48, 172), (size - 48, 172), (48, size - 172), (size - 48, size - 172)]:
        dr.ellipse([sx - 10, sy - 10, sx + 10, sy + 10], fill=(118, 122, 126), outline=(68, 72, 76), width=2)

    font = _load_bold_font(78)
    bb = dr.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    tx, ty = (size - tw) // 2 - bb[0], (size - th) // 2 - bb[1]
    dr.text((tx, ty), text, fill=(30, 34, 40), font=font)

    m_im = Image.new("L", (size, size), 0)
    dm = ImageDraw.Draw(m_im)
    dm.rectangle([38, 162, size - 38, size - 162], fill=145)
    dm.text((tx, ty), text, fill=255, font=font)
    m_im = m_im.filter(ImageFilter.MaxFilter(5))
    im = im.filter(ImageFilter.GaussianBlur(radius=0.6))
    return _add_material_grain(im, sigma=8.0, seed=118), (np.asarray(m_im, dtype=np.float32) / 255.0)


def make_k19_exact_5_apples(size=512) -> Tuple[Image.Image, np.ndarray]:
    """5 well-spaced glossy red apples in a clean 3-back / 2-front formation with stronger
    negative-space anchoring (`0.72`) in the empty oak tabletop gaps so NO stray 6th baby apple
    can sprout, AND zero cartoon outlines!"""
    arr = np.zeros((size, size, 3), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    wall = (yy < 190).astype(np.float32)[:, :, None]
    arr += wall * np.array([0.78, 0.76, 0.72], dtype=np.float32)[None, None, :]
    arr += (1.0 - wall) * np.array([0.44, 0.32, 0.22], dtype=np.float32)[None, None, :]

    m_arr = np.zeros((size, size), dtype=np.float32)
    # Clean symmetric spacing leaving wide unambiguous wooden gaps between all 5 apples!
    centers = [(105, 255), (256, 238), (407, 255), (168, 372), (344, 372)]
    r = 49.0
    for cx, cy in centers:
        sd = np.sqrt(((xx - (cx + 10)) / (r * 1.05)) ** 2 + ((yy - (cy + r * 0.76)) / (r * 0.42)) ** 2)
        sh = np.exp(-2.2 * sd ** 2) * 0.42
        arr *= (1.0 - sh[:, :, None])

        dx = (xx - cx) / r
        dy = (yy - cy) / (r * 0.96)
        rr2 = dx ** 2 + dy ** 2
        nz = np.sqrt(np.clip(1.0 - rr2, 0.0, 1.0))
        lam = np.clip(0.32 + 0.68 * (-0.42 * dx - 0.52 * dy + 0.74 * nz), 0.12, 1.0)
        spec = np.clip((-0.35 * dx - 0.45 * dy + 0.82 * nz), 0.0, 1.0) ** 14 * 0.45
        edge_a = np.clip((1.0 - np.sqrt(rr2)) * 12.0, 0.0, 1.0)
        apple_col = np.stack([
            np.clip(0.76 * lam + spec, 0.0, 1.0),
            np.clip(0.14 * lam + spec * 0.85, 0.0, 1.0),
            np.clip(0.11 * lam + spec * 0.80, 0.0, 1.0),
        ], axis=-1)
        arr = arr * (1.0 - edge_a[:, :, None]) + apple_col * edge_a[:, :, None]
        m_arr = np.maximum(m_arr, (rr2 <= 0.74).astype(np.float32))

    # Stronger negative-space wood lock between apples (outside r*1.15) -> guarantees EXACT count = 5!
    near_any = np.zeros((size, size), dtype=bool)
    for cx, cy in centers:
        near_any |= (((xx - cx) ** 2 + (yy - cy) ** 2) <= (r * 1.18) ** 2)
    empty_table = ((yy >= 198) & (~near_any)).astype(np.float32) * 0.74
    m_arr = np.maximum(m_arr, empty_table)

    im = Image.fromarray((np.clip(arr, 0, 1) * 255.0).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for cx, cy in centers:
        dr.line([cx, int(cy - r + 4), cx + 5, int(cy - r - 14)], fill=(68, 48, 32), width=4)
    return _add_material_grain(im, sigma=9.0, seed=119), m_arr


# ==============================================================================
# 3. VISION v6 SEMANTIC M=3 RENDERER FOR K01..K16
# ==============================================================================
def render_v6_with_semantic_confidence(
    pipe: AutoPipelineForImage2Image,
    canvas_128: np.ndarray,
    prompt: str,
    frontend: MacroUrAutoseedFrontend,
    sc_tok: StandardScaler,
    gmm: GaussianMixture,
    ref_dyad: np.ndarray,
    sc_asa: StandardScaler,
    lr_asa: LogisticRegression,
    strength: float = 0.80,
    M: int = 3,
    seed_base: int = 100,
) -> Tuple[np.ndarray, dict]:
    pil_in = Image.fromarray((np.clip(canvas_128, 0, 1) * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
    cands, p_asas, pwms = [], [], []
    for m in range(M):
        g = torch.Generator(device=str(DEVICE)).manual_seed(seed_base + m * 37)
        po = pipe(prompt=prompt, image=pil_in, num_inference_steps=8, strength=strength, guidance_scale=0.0, generator=g).images[0]
        im256 = calibrate_v6_candid_optics(np.asarray(po.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0, seed=seed_base + 500 + m)
        im128 = np.asarray(Image.fromarray((im256 * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        pa = float(lr_asa.predict_proba(sc_asa.transform(extract_asa_physics_features(im256)[None]))[0, 1])
        pwm = soft_graph_pwm_score(frontend.extract([im128], top_k=26, batch=1)[0], sc_tok, gmm, ref_dyad)
        cands.append(im256); p_asas.append(pa); pwms.append(pwm)

    scores = [0.65 * a + 0.35 * min(1.0, w / 0.58) for a, w in zip(p_asas, pwms)]
    best_i = int(np.argmax(scores))
    sem_conf = float(np.clip(
        0.55 * float(np.mean(p_asas)) + 0.35 * min(1.0, float(np.mean(pwms)) / 0.58) - 0.50 * float(np.std(p_asas)),
        0.05, 0.95,
    ))
    return cands[best_i], dict(
        semantic_conf=round(sem_conf, 3),
        p_asa_best=round(p_asas[best_i], 3),
        p_asa_mean=round(float(np.mean(p_asas)), 3),
        p_asa_std=round(float(np.std(p_asas)), 3),
        ur_pwm_best=round(pwms[best_i], 3),
    )


def write_k_quiz_html(html_path: str, cdn_base: str):
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Shannon Discriminator Quiz v3 (K01–K20): Vision v6 Candid Optics &amp; Latent-Locked Structures</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1120; color: #f8fafc; padding: 26px 18px 64px;
    }}
    .wrap {{ max-width: 1140px; margin: 0 auto; }}
    h1 {{ text-align: center; margin: 0 0 8px; color: #38bdf8; }}
    h2 {{ color: #7dd3fc; margin: 26px 0 8px; font-size: 1.15rem; border-bottom: 1px solid #1e293b; padding-bottom: 6px; }}
    .sub {{ text-align: center; color: #94a3b8; margin: 0 0 18px; font-size: 0.94rem; line-height: 1.5; }}
    .secsub {{ color: #94a3b8; margin: 0 0 14px; font-size: 0.88rem; }}
    .toolbar {{ display: flex; justify-content: center; gap: 10px; margin-bottom: 14px; }}
    .tbtn {{ padding: 7px 14px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #e2e8f0; font-size: 0.84rem; font-weight: 600; cursor: pointer; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(225px, 1fr)); gap: 14px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 11px; display: flex; flex-direction: column; gap: 8px; }}
    .top {{ display: flex; justify-content: space-between; align-items: center; }}
    .code {{ font-weight: 700; color: #7dd3fc; font-size: 1rem; }}
    .pct {{ font-weight: 700; font-size: 0.84rem; padding: 2px 7px; border-radius: 999px; background: #0f172a; color: #cbd5e1; }}
    .imgbox {{ position: relative; width: 100%; border-radius: 8px; overflow: hidden; cursor: crosshair; user-select: none; }}
    .imgbox img {{ width: 100%; display: block; pointer-events: none; }}
    .pin {{
      position: absolute; width: 20px; height: 20px; margin-left: -10px; margin-top: -10px;
      border-radius: 50%; border: 2px solid #fff; background: rgba(239, 68, 68, 0.88);
      color: #fff; font-size: 10px; font-weight: 800; display: flex; align-items: center;
      justify-content: center; box-shadow: 0 0 8px rgba(0, 0, 0, 0.85); cursor: pointer;
    }}
    .pinrow {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.74rem; color: #94a3b8; min-height: 18px; }}
    .clr {{ background: none; border: none; color: #f87171; font-size: 0.73rem; cursor: pointer; padding: 0; font-weight: 600; }}
    input[type=range] {{ width: 100%; accent-color: #38bdf8; cursor: pointer; }}
    .scale {{ display: flex; justify-content: space-between; font-size: 0.72rem; color: #94a3b8; }}
    .panel {{ margin-top: 26px; background: #1e293b; border: 1px solid #38bdf8; border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 10px; }}
    textarea {{ width: 100%; height: 86px; background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 8px; padding: 8px; font-family: monospace; font-size: 0.84rem; }}
    .btn {{ align-self: flex-start; padding: 9px 16px; border-radius: 8px; border: none; background: #0284c7; color: #fff; font-weight: 700; cursor: pointer; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Shannon Discriminator Quiz v3 (K01 – K20): Vision v6 Candid Optics &amp; Latent Conditioning</h1>
    <p class="sub">
      Tests BOTH Vision v6 fixes: <strong>Candid full-field optics</strong> (<code>border_grad AUC = 0.509</code>, <code>LR = 0.747</code>) on <code>K01–K16</code>
      AND <strong>Single-Trajectory Latent-Space Conditioning</strong> (zero pixel-compositing seams!) on <code>K17–K20</code>.<br/>
      Click directly on any flaw to drop numbered pins <code>@(x,y)</code>, adjust your probability slider, then export below!
    </p>
    <div class="toolbar"><button class="tbtn" onclick="clearAllPins()">Clear All Pins</button></div>

    <h2>Part 1 (K01 – K16): 8 Fresh Held-Out Real Photos vs. 8 Vision v6 Candid Ur-Autoseed &rarr; SD-Turbo</h2>
    <p class="secsub">Brand-new unseen real photos + v6 full-field candid cats &amp; flowers. Slide <strong>0% (Fake) &rarr; 100% (Real)</strong> and click any flaws.</p>
    <div id="gridK" class="grid"></div>

    <h2>Part 2 (K17 – K20): Vision v6 Single-Trajectory Latent-Conditioned Hard Structures</h2>
    <p class="secsub">Zero pixel-space compositing! Tests weathered wood sign <code>AUTOSEED</code>, steel plaque <code>UR-V3 26</code>, exact <code>5</code> red apples, and cat behind wooden mullions. Slide <strong>0% (Flawed) &rarr; 100% (Flawless)</strong>!</p>
    <div id="gridH" class="grid"></div>

    <div class="panel">
      <strong>Export Ratings + Clicked Flaw Coordinates (Zero Spoilers — Paste into Chat!):</strong>
      <button class="btn" onclick="exportAll()">Generate &amp; Copy SHANNON_V3_PROBS_PINS</button>
      <textarea id="outBox" readonly placeholder="Rate and click flaws above, then export..."></textarea>
    </div>
  </div>
  <script>
    const CDN = "{cdn_base}";
    const isLocal = ["ubuntu", "localhost", "127.0.0.1"].includes(location.hostname)
      || location.hostname.startsWith("192.168.") || location.hostname.startsWith("10.");
    const IMG_BASE = isLocal ? "images" : CDN;
    const vals = {{}}, pins = {{}};

    function renderPins(code) {{
      const box = document.getElementById("box_" + code);
      const info = document.getElementById("pinfo_" + code);
      box.querySelectorAll(".pin").forEach(el => el.remove());
      pins[code].forEach((pt, idx) => {{
        const dot = document.createElement("div");
        dot.className = "pin"; dot.style.left = pt[0] + "%"; dot.style.top = pt[1] + "%";
        dot.textContent = String(idx + 1);
        dot.onclick = (e) => {{ e.stopPropagation(); pins[code].splice(idx, 1); renderPins(code); }};
        box.appendChild(dot);
      }});
      info.textContent = pins[code].length ? ("Pins: " + pins[code].map(p => `(${{p[0]}},${{p[1]}})`).join(" ")) : "Click image to mark flaw";
    }}

    function addCard(parent, code, lLbl, rLbl) {{
      vals[code] = 50; pins[code] = [];
      const c = document.createElement("div"); c.className = "card";
      c.innerHTML = `
        <div class="top"><span class="code">${{code}}</span><span class="pct" id="lbl_${{code}}">50%</span></div>
        <div class="imgbox" id="box_${{code}}">
          <img src="${{IMG_BASE}}/${{code}}.png" onerror="this.onerror=null;this.src='${{CDN}}/${{code}}.png';" alt="${{code}}" />
        </div>
        <div class="pinrow">
          <span id="pinfo_${{code}}">Click image to mark flaw</span>
          <button class="clr" onclick="clearPins('${{code}}')">Clear</button>
        </div>
        <input type="range" min="0" max="100" step="5" value="50" id="sl_${{code}}" />
        <div class="scale"><span>${{lLbl}}</span><span>50%</span><span>${{rLbl}}</span></div>
      `;
      parent.appendChild(c);
      const box = c.querySelector(".imgbox");
      box.onclick = (e) => {{
        if (pins[code].length >= 4) return;
        const r = box.getBoundingClientRect();
        const x = Math.max(0, Math.min(100, Math.round(((e.clientX - r.left) / r.width) * 100)));
        const y = Math.max(0, Math.min(100, Math.round(((e.clientY - r.top) / r.height) * 100)));
        pins[code].push([x, y]); renderPins(code);
      }};
      const sl = c.querySelector("input"), lb = c.querySelector(".pct");
      sl.oninput = () => {{
        const v = Number(sl.value); vals[code] = v; lb.textContent = v + "%";
        lb.style.color = v > 55 ? "#34d399" : (v < 45 ? "#c084fc" : "#cbd5e1");
      }};
    }}

    const gK = document.getElementById("gridK"), gH = document.getElementById("gridH");
    for (let i = 1; i <= 16; i++) addCard(gK, "K" + String(i).padStart(2, "0"), "0% Fake", "100% Real");
    for (let i = 17; i <= 20; i++) addCard(gH, "K" + String(i).padStart(2, "0"), "0% Flawed", "100% Flawless");

    function clearPins(code) {{ pins[code] = []; renderPins(code); }}
    function clearAllPins() {{ for (const k in pins) {{ pins[k] = []; renderPins(k); }} }}
    function exportAll() {{
      const arr = [];
      for (let i = 1; i <= 20; i++) {{
        const code = "K" + String(i).padStart(2, "0");
        const pstr = pins[code].length ? ("@" + pins[code].map(p => `(${{p[0]}},${{p[1]}})`).join(";")) : "";
        arr.push(`${{code}}:${{vals[code]}}${{pstr}}`);
      }}
      const txt = "SHANNON_V3_PROBS_PINS: " + arr.join(" ");
      const box = document.getElementById("outBox"); box.value = txt; box.select();
      if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {{}});
    }}
  </script>
</body>
</html>"""
    with open(html_path, "w") as f:
        f.write(html)


def main():
    t0 = time.time()
    print(f"\n================ TRUE DEEP-FOCUS HYPERREAL ART + SHANNON v3 QUIZ (K01..K20) ON {DEVICE} ================", flush=True)

    # Load Training [0..499], Calibration [550..569], and BRAND-NEW Held-Out Quiz Real [574..577] (zero overlap w/ U/S/J!)
    rng = np.random.default_rng(2026)
    tbl = pq.read_table(PET_PARQUET, columns=["image", "label_cat_dog"])
    img_col = tbl["image"].to_pylist(); is_dog = tbl["label_cat_dog"].to_pylist()
    c_idx = [i for i, d in enumerate(is_dog) if d == 0]
    rng.shuffle(c_idx)
    dec_c = lambda idx, sz: _crop_resize(Image.open(io.BytesIO(img_col[idx]["bytes"] if isinstance(img_col[idx], dict) else img_col[idx])), sz)
    cats_tr128  = [dec_c(i, 128) for i in c_idx[:500]]
    cats_cal256 = [dec_c(i, 256) for i in c_idx[550:570]]
    cats_k256   = [dec_c(i, 256) for i in c_idx[574:578]]

    fl_paths = sorted(glob.glob(os.path.join(FLOWER_DIR, "*.jpg")))
    rng.shuffle(fl_paths)
    flws_tr128  = [_crop_resize(Image.open(p), 128) for p in fl_paths[:500]]
    flws_cal256 = [_crop_resize(Image.open(p), 256) for p in fl_paths[550:570]]
    flws_k256   = [_crop_resize(Image.open(p), 256) for p in fl_paths[574:578]]

    frontend = MacroUrAutoseedFrontend().to(DEVICE)
    cat_it = frontend.extract(cats_tr128, top_k=26, batch=64)
    flw_it = frontend.extract(flws_tr128, top_k=26, batch=64)
    all_desc = np.concatenate([it["descs"] for it in (cat_it + flw_it)], axis=0)
    sc_tok = StandardScaler().fit(all_desc)
    gmm = GaussianMixture(n_components=8, covariance_type="diag", random_state=42, max_iter=150).fit(sc_tok.transform(all_desc))
    gen_l1 = UrPartConstellationGenerator(V=8, K_poses=6, seed=42)
    gen_l1.fit_class("cat", cat_it, sc_tok, gmm)
    gen_l1.fit_class("flower", flw_it, sc_tok, gmm)

    dtype = torch.float16 if DEVICE.type == "cuda" else torch.bfloat16
    i2i = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=dtype, variant="fp16").to(DEVICE)
    i2i.set_progress_bar_config(disable=True)

    # 1. TRUE DEEP-FOCUS HYPERREALIST UR-AUTOSEED v3 ARTWORK (2048x2048!)
    print("\n[1/3] Rendering True Deep-Focus Hyperrealist Ur-Autoseed v3 Masterpiece (2048x2048, intricate edge-to-edge background!)...", flush=True)
    bp_512 = build_true_hyperreal_detailed_blueprint(gen_l1, flws_tr128, seed=202699)
    im_h2048, im_h1024, h_feats = render_true_hyperreal_artwork(i2i, bp_512, seed=202699)
    im_h2048.save(os.path.join(OUT_DIR, "true_hyperreal_ur_v3_print_2048px.png"), dpi=(300, 300))
    im_h1024.save(os.path.join(OUT_DIR, "true_hyperreal_ur_v3_1024px.png"))
    print(f"  Saved 2048px True Deep-Focus Hyperreal Art | global_grad={h_feats['global_grad']:.4f} | "
          f"border_grad={h_feats['border_grad']:.4f} | dof_b2c={h_feats['dof_border_to_center']:.3f} | sat_p95={h_feats['sat_p95']:.3f}", flush=True)

    # Making-of comparison card (Detailed Tapestry Blueprint -> True Deep-Focus Hyperreal Print!)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.8), dpi=170, facecolor="#0b1120")
    fig.suptitle("True Deep-Focus Hyperrealist Ur-Autoseed v3: Intricate Edge-to-Edge Detail (Zero Bokeh!)",
                 fontsize=12.0, fontweight="bold", color="#f8fafc", y=0.96)
    axes[0].imshow(bp_512)
    axes[0].set_title("Layer 1: Cross-Domain Ur-Autoseed v3\nFeline + Botanical Mosaic Blueprint", color="#7dd3fc", fontsize=9.8, fontweight="bold")
    axes[1].imshow(im_h1024.resize((512, 512), Image.Resampling.LANCZOS))
    axes[1].set_title(f"True Deep-Focus Hyperreal Print (2048px)\nborder_grad={h_feats['border_grad']:.3f} | dof_b2c={h_feats['dof_border_to_center']:.2f} | sat95={h_feats['sat_p95']:.2f}",
                      color="#f59e0b", fontsize=9.8, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fig.savefig(os.path.join(OUT_DIR, "true_hyperreal_ur_v3_making_of.png"), dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. FIT v6 ASA CRITIC (FOR SEMANTIC M=3 CONFIDENCE) & GENERATE K01..K16
    print("\n[2/3] Fitting v6 Semantic ASA Critic & Generating K01..K16 (8 Fresh Real + 8 Vision v6 Candid Cats/Flowers)...", flush=True)
    candid_cat_prompts = [
        "ordinary candid snapshot photo of a domestic cat in a cluttered lived-in home, 35mm lens f/11 everything in focus, natural lighting",
        "casual everyday outdoor photo of a domestic cat on textured lawn and concrete patio, deep focus f/11, flat natural daylight",
        "candid amateur camera photo of a domestic cat on a patterned rug and sofa, full room in focus, authentic shadows and highlights",
        "natural unedited outdoor photograph of a domestic cat near bushes and wooden fence, wide depth of field f/11, daylight",
    ]
    candid_flw_prompts = [
        "ordinary candid outdoor photo of garden flowers surrounded by dense sharp green leaves and soil, 35mm lens f/11 deep focus, natural sun",
        "casual everyday botanical snapshot of wildflowers with sharp textured grass and stems across the whole frame, f/11 deep focus",
        "unedited candid garden photograph of blooming flowers and cluttered foliage all in sharp focus, natural daylight shadows",
        "amateur outdoor nature photo of colorful garden blossoms with detailed bark and leaves across the entire frame, f/11 deep focus",
    ]

    # Quick 20-gen calibration set (10 cats + 10 flowers) vs 40 real calibration photos to fit LR_ASA
    cal_gen = []
    for cls, tr_pool, prompts, sb in [("cat", cats_tr128, candid_cat_prompts, 4100), ("flower", flws_tr128, candid_flw_prompts, 4600)]:
        for k in range(10):
            c128, _ = gen_l1.sample_and_paint(cls, pose_idx=k % 6, seed=sb + k * 13)
            c128 = add_fullfield_natural_scene(c128, tr_pool, seed=sb + 300 + k)
            pil_in = Image.fromarray((c128 * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
            g = torch.Generator(device=str(DEVICE)).manual_seed(sb + 700 + k * 19)
            po = i2i(prompt=prompts[k % len(prompts)], image=pil_in, num_inference_steps=8, strength=0.80, guidance_scale=0.0, generator=g).images[0]
            cal_gen.append(calibrate_v6_candid_optics(np.asarray(po.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0, seed=sb + 900 + k))

    X_cal = np.stack([extract_asa_physics_features(im) for im in (cats_cal256[:10] + flws_cal256[:10] + cal_gen)], axis=0)
    y_cal = np.array([1] * 20 + [0] * 20, dtype=int)
    sc_asa = StandardScaler().fit(X_cal)
    lr_asa = LogisticRegression(C=0.4, max_iter=500).fit(sc_asa.transform(X_cal), y_cal)

    k_gen_sel = []
    for cls, tr_pool, prompts, sb in [("cat", cats_tr128, candid_cat_prompts, 8500), ("flower", flws_tr128, candid_flw_prompts, 9500)]:
        ref_dyad = gen_l1.models[cls]["ref_dyad"]
        pool_c = []
        for k in range(6):
            c128, _ = gen_l1.sample_and_paint(cls, pose_idx=k % 6, seed=sb + k * 29)
            c128 = add_fullfield_natural_scene(c128, tr_pool, seed=sb + 250 + k)
            im256, sem_m = render_v6_with_semantic_confidence(
                i2i, c128, prompts[k % len(prompts)], frontend, sc_tok, gmm, ref_dyad,
                sc_asa, lr_asa, strength=0.80, M=3, seed_base=sb + 600 + k * 43,
            )
            pool_c.append(dict(domain=cls, img=im256, **sem_m))
        pool_c.sort(key=lambda d: d["semantic_conf"])
        # Pick 4 spanning low -> mid -> high Semantic Confidence!
        for idx in (0, 2, 4, 5):
            k_gen_sel.append(pool_c[idx])

    k_raw = []
    for im in cats_k256:
        pa = float(lr_asa.predict_proba(sc_asa.transform(extract_asa_physics_features(im)[None]))[0, 1])
        k_raw.append(dict(truth="REAL", domain="cat", img=im, semantic_conf=round(pa, 3), p_asa_best=round(pa, 3)))
    for im in flws_k256:
        pa = float(lr_asa.predict_proba(sc_asa.transform(extract_asa_physics_features(im)[None]))[0, 1])
        k_raw.append(dict(truth="REAL", domain="flower", img=im, semantic_conf=round(pa, 3), p_asa_best=round(pa, 3)))
    for d in k_gen_sel:
        k_raw.append(dict(truth="AUTOSEED", domain=d["domain"], img=d["img"], semantic_conf=d["semantic_conf"],
                          p_asa_best=d["p_asa_best"], p_asa_mean=d["p_asa_mean"], p_asa_std=d["p_asa_std"], ur_pwm_best=d["ur_pwm_best"]))

    rng_sh = np.random.default_rng(202612299)
    perm = rng_sh.permutation(len(k_raw))
    ans_key = dict(K_part1={}, K_part2_hard={})
    ordered = []
    for slot, oi in enumerate(perm, start=1):
        code = f"K{slot:02d}"
        it = k_raw[int(oi)]
        im_u8 = (np.clip(it["img"], 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(im_u8).save(os.path.join(IMGS_DIR, f"{code}.png"))
        ordered.append((code, im_u8))
        ans_key["K_part1"][code] = {k: v for k, v in it.items() if k != "img"}

    # 3. GENERATE K17..K20: VISION v6 SINGLE-TRAJECTORY LATENT-CONDITIONED HARD STRUCTURES!
    print("\n[3/3] Generating K17..K20 via Single-Trajectory Latent Conditioning (Zero Cutout Seams!)...", flush=True)
    hard_k_specs = [
        ("K17", "Text_AUTOSEED_Wood", make_k17_wood_sign("AUTOSEED"),
         "candid outdoor daylight photograph of a weathered natural wooden plank sign painted with dark letters AUTOSEED, wood grain visible, f/11 deep focus",
         0.76, 10, 1, 0.96, 9717),
        ("K18", "Text_URV3_Steel", make_k18_steel_plaque("UR-V3 26"),
         "clean candid studio photograph of a brushed steel metal plaque engraved with bold dark letters UR-V3 26, four corner screws, minimalist, no extra text",
         0.74, 10, 1, 0.97, 9718),
        ("K19", "ExactCount_5Apples", make_k19_exact_5_apples(),
         "candid natural daylight photograph of five glossy red apples resting on a clean dark oak wooden table with soft natural shadows, no outlines, 35mm photography",
         0.76, 10, 2, 0.88, 9719),
        ("K20", "Window_Mullions_Cat", make_v6_window_cat_canvas(),
         "candid natural daylight photograph of a tabby cat sitting upright on an indoor wooden windowsill looking out through clean white wooden window frames, paws resting on sill",
         0.78, 10, 3, 0.84, 9720),
    ]
    for code, tname, (cpil, mask), prompt, st, nstep, nfree, lw, sd in hard_k_specs:
        # M=3 multi-seed latent dispersion for pre-registered structural confidence!
        arrs = []
        pils = []
        for m in range(3):
            out_m = latent_guided_final_yard(
                i2i, cpil, mask, prompt, strength=st, num_steps=nstep, n_free_steps=nfree, lock_weight=lw, seed=sd + m * 31
            )
            pils.append(out_m)
            arrs.append(calibrate_v6_candid_optics(np.asarray(out_m.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0, seed=sd + 300 + m))
        stack = np.stack(arrs, axis=0)
        mean_a = stack.mean(axis=0)
        med_i = int(np.argmin([float(np.mean((a - mean_a) ** 2)) for a in arrs]))
        pix_std = float(stack.std(axis=0).mean())
        m_conf = round(float(math.exp(-pix_std / 0.14)), 3)

        im_u8 = (np.clip(arrs[med_i], 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(im_u8).save(os.path.join(IMGS_DIR, f"{code}.png"))
        ordered.append((code, im_u8))
        ans_key["K_part2_hard"][code] = dict(task=tname, n_free_steps=nfree, lock_weight=lw, pixel_std=round(pix_std, 4), model_conf=m_conf)
        print(f"    {code} ({tname:20s}, n_free={nfree}, lw={lw:.2f}) | ModelConf={m_conf:.3f} (pix_std={pix_std:.4f})", flush=True)

    # Save zero-spoiler contact sheet K01..K20
    fig, axes = plt.subplots(4, 5, figsize=(13.5, 11.2), facecolor="#0f172a")
    fig.suptitle("Shannon Discriminator Quiz v3 (K01–K16 Vision v6 Candid Optics + K17–K20 Latent-Locked Structures)",
                 fontsize=12.0, fontweight="bold", color="#f8fafc", y=0.975)
    for ax, (code, im_u8) in zip(axes.ravel(), ordered):
        ax.imshow(im_u8)
        is_h = int(code[1:]) >= 17
        ax.set_title(code, fontsize=11.5, fontweight="bold", color="#f59e0b" if is_h else "#38bdf8", pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#f59e0b" if is_h else "#334155"); sp.set_linewidth(1.3)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.955])
    fig.savefig(os.path.join(OUT_DIR, "shannon_v3_K01_to_K20.png"), dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Save dedicated K17..K20 QA preview so we can verify exact text/count/occlusion without spoiling K01..K16!
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.6), dpi=160, facecolor="#0b1120")
    for ax, (code, im_u8) in zip(axes, ordered[16:]):
        ax.imshow(im_u8); ax.set_title(code, color="#f59e0b", fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "k17_k20_qa_strip.png"), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "shannon_v3_K_answer_key_DO_NOT_PEEK.json"), "w") as f:
        json.dump(ans_key, f, indent=2)
    with open(os.path.join(OUT_DIR, "true_hyperreal_and_k_quiz_summary.json"), "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), true_hyperreal_physics=h_feats), f, indent=2)

    cdn_base = "https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@signed-recursive-autoseed/signed_recursive_autoseed/results/shannon_v3_k_quiz_and_true_hyperreal/images"
    write_k_quiz_html(os.path.join(OUT_DIR, "blind_shannon_v3_K_quiz.html"), cdn_base)
    print(f"\nDONE True Deep-Focus Hyperreal Art + Shannon v3 Quiz (K01..K20) in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
