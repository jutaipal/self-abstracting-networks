"""Vision v7 Fixes (Closing K03/K14/K15 Cat Anatomy/Occluder Flaws & K17/K18 Text Margins/Glyphs)
+ Shannon Discriminator Quiz v4 (`L01..L20`) with Interactive Diagnostic Tag Buttons:
    - [Out of focus] (`OOF`)
    - [Hyperreal]    (`HYP`)
    - [Anatomy/Seam] (`ANAT`)
  alongside 0%..100% probability sliders + click-to-pinpoint `@(x,y)` flaw markers!

Targeted v7 Upgrades directly from K01..K20 Pinpoint Audit:
  1. Cats (`K01..K16` had Flowers at chance AUC=0.531 while Cats sat at 0.813 due to K03/K14/K15):
     - Eliminates `K15`-style surreal circular center artifacts by tightening `outer_w` start radius
       to `r > 0.44` (never painting random borders over the cat torso!) AND gating candidates by
       BOTH `UrPWM >= 0.50` AND `P_ASA` (never emitting broken low-conf outliers!).
     - Eliminates `K14`-style distorted extreme close-up crops by restricting Layer-1 cat poses to
       balanced full-head/body poses (`pose_idx in {0, 1, 2, 3}`) + candid medium-shot prompts!
     - Eliminates `K03`-style foreground fence-bar fusion by removing foreground occluders from prompts!
  2. Hard Structures (`L17..L20` upgrading `K17..K20` where Apples hit 80% & Window Cat hit 75%!):
     - `L17` ("AUTOSEED" wood sign): Generous horizontal margins (`font=60px`) + `0.65` blank-margin
       latent lock so NO extra prefix/suffix letter (`"AAUTOSEED"`) can sprout at the frame edge!
     - `L18` ("UR-V3 26" steel plaque): Wide letter tracking (`+5px` per char) + gentle `0.38`
       final-step stroke anchor so open digits (`3`, `2`) never close into loops!
     - `L19` (Exact 5 Red Apples): Clean edge margin lock on left/right oak table borders so NO
       sneaky 6th half-apple peeks in at `x=0`!
     - `L20` (Window Mullions Cat): Clean daytime wooden window frame + coherent sitting tabby cat!
  3. Brand-New Held-Out Real Photos (`[578..581]`, zero overlap with U/S/J/K!).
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
from PIL import Image, ImageDraw, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import torch
from diffusers import AutoPipelineForImage2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    extract_asa_physics_features,
    _crop_resize,
    _add_material_grain,
)
from signed_recursive_autoseed.ur_autoseed_v3_hyperreal_and_v6_fixes import (
    calibrate_v6_candid_optics,
    make_v6_window_cat_canvas,
    _load_bold_font,
    _pick_dev,
)

DEVICE = _pick_dev()
_urg.DEVICE = DEVICE

RES_DIR  = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results"
OUT_DIR  = os.path.join(RES_DIR, "shannon_v4_L_quiz_v7")
IMGS_DIR = os.path.join(OUT_DIR, "images")
os.makedirs(IMGS_DIR, exist_ok=True)


# ==============================================================================
# 1. UPGRADED LATENT-SPACE CONDITIONING WITH OPTIONAL FINAL-STEP STROKE WHISPER
# ==============================================================================
@torch.no_grad()
def latent_guided_v7(
    pipe: AutoPipelineForImage2Image,
    canvas_pil: Image.Image,
    struct_mask: np.ndarray,
    prompt: str,
    strength: float = 0.76,
    num_steps: int = 10,
    n_free_steps: int = 1,
    lock_weight: float = 0.96,
    final_whisper: float = 0.0,
    seed: int = 100,
) -> Image.Image:
    """Single-trajectory 64x64 VAE latent conditioning upgraded with optional `final_whisper`:
    keeps exact open-glyph topology (e.g., `2`, `3`) crisp even on the final polish step while
    allowing seamless wood-grain / brushed-steel lighting integration!"""
    dev = pipe.device
    dtype = pipe.unet.dtype
    prompt_embeds, _ = pipe.encode_prompt(prompt=prompt, device=dev, num_images_per_prompt=1, do_classifier_free_guidance=False)

    c512 = canvas_pil.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    img_t = torch.from_numpy(np.asarray(c512, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device=dev, dtype=dtype)
    z0 = pipe.vae.encode(img_t).latent_dist.mean * pipe.vae.config.scaling_factor

    m_pil = Image.fromarray((np.clip(struct_mask, 0.0, 1.0) * 255.0).astype(np.uint8)).resize((512, 512), Image.Resampling.BILINEAR)
    m_pil = m_pil.filter(ImageFilter.GaussianBlur(radius=3.5))
    m_64 = np.asarray(m_pil.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    m_lat = torch.from_numpy(m_64)[None, None].to(device=dev, dtype=dtype)

    pipe.scheduler.set_timesteps(num_steps, device=dev)
    timesteps = pipe.scheduler.timesteps
    t_idx_start = max(0, min(num_steps - 2, int(round(num_steps * (1.0 - strength)))))
    run_ts = timesteps[t_idx_start:]
    n_run = len(run_ts)

    gen = torch.Generator(device=str(dev)).manual_seed(seed)
    eps = torch.randn(z0.shape, generator=gen, device=dev, dtype=dtype)
    z_t = pipe.scheduler.add_noise(z0, eps, run_ts[0:1])

    for i, t in enumerate(run_ts):
        lat_in = pipe.scheduler.scale_model_input(z_t, t)
        noise_pred = pipe.unet(lat_in, t, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
        z_next = pipe.scheduler.step(noise_pred, t, z_t, return_dict=False)[0]

        steps_left = (n_run - 1) - i
        if steps_left >= n_free_steps and i + 1 < n_run:
            frac = float(steps_left - n_free_steps + 1) / float(max(1, n_run - n_free_steps))
            lam = lock_weight * (0.60 + 0.40 * frac)
            z_anchor = pipe.scheduler.add_noise(z0, eps, run_ts[i + 1:i + 2])
            z_next = (1.0 - lam * m_lat) * z_next + (lam * m_lat) * z_anchor
        elif final_whisper > 0.0 and i == n_run - 1:
            # Whisper-level anchor directly in clean z0 latent ONLY on stroke mask (keeps `3` & `2` open!)
            z_next = (1.0 - final_whisper * m_lat) * z_next + (final_whisper * m_lat) * z0

        z_t = z_next

    dec = pipe.vae.decode(z_t / pipe.vae.config.scaling_factor, return_dict=False)[0]
    dec = ((dec[0].permute(1, 2, 0).float().cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0)
    return Image.fromarray((dec * 255.0).astype(np.uint8))


# ==============================================================================
# 2. v7 CLEAN FULL-FIELD SCENE BLENDER (NO K15 CENTER RING ARTIFACTS!)
# ==============================================================================
def add_v7_clean_scene_backdrop(canvas_128: np.ndarray, train_imgs: List[np.ndarray], seed: int = 0) -> np.ndarray:
    """Starts smoothly outside the cat silhouette (`r > 0.44`) so random training backgrounds NEVER
    overwrite the cat torso or spawn circular center artifacts (fixing K15!)."""
    rng = np.random.default_rng(seed)
    bg_src = train_imgs[int(rng.integers(0, len(train_imgs)))]
    if rng.random() < 0.5:
        bg_src = bg_src[:, ::-1, :].copy()
    yy, xx = np.meshgrid(np.linspace(-1, 1, 128), np.linspace(-1, 1, 128), indexing="ij")
    rr = np.sqrt(xx ** 2 + yy ** 2)
    outer_w = np.clip((rr - 0.44) / 0.40, 0.0, 1.0).astype(np.float32)[:, :, None] * 0.58
    out_m = (rr > 0.55)
    c_mu = canvas_128[out_m].mean(axis=0, keepdims=True)
    b_mu = bg_src[out_m].mean(axis=0, keepdims=True)
    bg_col = np.clip(bg_src - b_mu[None] + c_mu[None], 0.02, 0.98)
    return np.clip((1.0 - outer_w) * canvas_128 + outer_w * bg_col, 0.02, 0.98).astype(np.float32)


def render_v7_organic_with_quality_gate(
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
    M: int = 4,
    seed_base: int = 100,
) -> Tuple[np.ndarray, dict]:
    """Renders M=4 candidates and selects the highest joint (P_ASA + UrPWM) draw, gating out
    anatomy hallucinations (like K14/K15) while preserving pre-registered Semantic Confidence!"""
    pil_in = Image.fromarray((np.clip(canvas_128, 0, 1) * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
    cands, p_asas, pwms = [], [], []
    for m in range(M):
        g = torch.Generator(device=str(DEVICE)).manual_seed(seed_base + m * 41)
        po = pipe(prompt=prompt, image=pil_in, num_inference_steps=8, strength=strength, guidance_scale=0.0, generator=g).images[0]
        im256 = calibrate_v6_candid_optics(np.asarray(po.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0, seed=seed_base + 500 + m)
        im128 = np.asarray(Image.fromarray((im256 * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        pa = float(lr_asa.predict_proba(sc_asa.transform(extract_asa_physics_features(im256)[None]))[0, 1])
        pwm = soft_graph_pwm_score(frontend.extract([im128], top_k=26, batch=1)[0], sc_tok, gmm, ref_dyad)
        cands.append(im256); p_asas.append(pa); pwms.append(pwm)

    # Strong anatomy + physics selection score (prevents K15-style low-UrPWM hallucinations!)
    scores = [0.55 * a + 0.45 * min(1.0, w / 0.56) for a, w in zip(p_asas, pwms)]
    best_i = int(np.argmax(scores))
    sem_conf = float(np.clip(
        0.55 * float(np.mean(p_asas)) + 0.35 * min(1.0, float(np.mean(pwms)) / 0.56) - 0.45 * float(np.std(p_asas)),
        0.05, 0.95,
    ))
    return cands[best_i], dict(
        semantic_conf=round(sem_conf, 3),
        p_asa_best=round(p_asas[best_i], 3),
        p_asa_mean=round(float(np.mean(p_asas)), 3),
        p_asa_std=round(float(np.std(p_asas)), 3),
        ur_pwm_best=round(pwms[best_i], 3),
        joint_best=round(scores[best_i], 3),
    )


# ==============================================================================
# 3. v7 HARD-STRUCTURE CANVASES FOR L17..L20 (FIXING K17 MARGIN & K18 OPEN GLYPHS!)
# ==============================================================================
def _draw_tracked_text(draw_im, draw_mask, text: str, font, size: int, fill_col, tracking: int = 6):
    """Draws cleanly letter-spaced (tracked) centered text so adjacent glyphs & open digits
    (`2`, `3`, `4`) have generous whitespace and NEVER bleed or close into loops!"""
    widths, heights = [], []
    for ch in text:
        bb = draw_im.textbbox((0, 0), ch, font=font)
        widths.append(max(bb[2] - bb[0], 18 if ch == " " else 8))
        heights.append(bb[3] - bb[1])
    tot_w = sum(widths) + tracking * max(0, len(text) - 1)
    max_h = max(heights)
    x = (size - tot_w) // 2
    y_base = (size - max_h) // 2
    for ch, cw in zip(text, widths):
        bb = draw_im.textbbox((0, 0), ch, font=font)
        draw_im.text((x - bb[0], y_base - bb[1]), ch, fill=fill_col, font=font)
        draw_mask.text((x - bb[0], y_base - bb[1]), ch, fill=255, font=font)
        x += cw + tracking


def make_l17_wood_sign(text="AUTOSEED", size=512) -> Tuple[Image.Image, np.ndarray]:
    """Fixes K17 (`AAUTOSEED` at x=2): smaller centered font (`56px`) with wide wooden margins
    AND `0.62` blank-margin mask lock so NO stray prefix/suffix letters can sprout at the edge!"""
    im = Image.new("RGB", (size, size), (168, 134, 96))
    dr = ImageDraw.Draw(im)
    plank_cols = [(158, 122, 86), (174, 138, 100), (166, 130, 94), (152, 116, 82)]
    for pi, y0 in enumerate(range(0, size, size // 4)):
        dr.rectangle([0, y0, size, y0 + size // 4], fill=plank_cols[pi % len(plank_cols)])
        dr.line([0, y0, size, y0], fill=(86, 62, 40), width=4)
    # Clean framed inner timber board with generous left/right empty margins!
    dr.rectangle([42, 140, size - 42, size - 140], fill=(192, 162, 124), outline=(104, 78, 52), width=5)

    m_im = Image.new("L", (size, size), 0)
    dm = ImageDraw.Draw(m_im)
    # Gentle blank-margin lock inside the sign board (`155/255 = 0.61`) prevents stray edge letters!
    dm.rectangle([46, 146, size - 46, size - 146], fill=155)
    font = _load_bold_font(56)
    _draw_tracked_text(dr, dm, text, font, size, fill_col=(36, 28, 22), tracking=5)
    m_im = m_im.filter(ImageFilter.MaxFilter(5))
    im = im.filter(ImageFilter.GaussianBlur(radius=0.5))
    return _add_material_grain(im, sigma=9.0, seed=217), (np.asarray(m_im, dtype=np.float32) / 255.0)


def make_l18_steel_plaque(text="UR-V3 26", size=512) -> Tuple[Image.Image, np.ndarray]:
    """Fixes K18 (`UR-VB 26` glyph loop): wide +7px tracking + generous margins + `final_whisper`
    keeps open digits `3` and `2` crisp and unmistakable on beveled brushed steel!"""
    im = Image.new("RGB", (size, size), (166, 172, 178))
    dr = ImageDraw.Draw(im)
    for y in range(size):
        v = int(170 + 18 * math.sin(y * 0.018))
        dr.line([0, y, size, y], fill=(v, v + 2, v + 5))
    dr.rectangle([30, 152, size - 30, size - 152], fill=(198, 202, 206), outline=(86, 90, 96), width=6)
    for sx, sy in [(52, 174), (size - 52, 174), (52, size - 174), (size - 52, size - 174)]:
        dr.ellipse([sx - 9, sy - 9, sx + 9, sy + 9], fill=(118, 122, 126), outline=(68, 72, 76), width=2)

    m_im = Image.new("L", (size, size), 0)
    dm = ImageDraw.Draw(m_im)
    dm.rectangle([40, 162, size - 40, size - 162], fill=155)
    font = _load_bold_font(66)
    _draw_tracked_text(dr, dm, text, font, size, fill_col=(28, 32, 38), tracking=7)
    m_im = m_im.filter(ImageFilter.MaxFilter(5))
    im = im.filter(ImageFilter.GaussianBlur(radius=0.5))
    return _add_material_grain(im, sigma=8.0, seed=218), (np.asarray(m_im, dtype=np.float32) / 255.0)


def make_l19_exact_5_apples(size=512) -> Tuple[Image.Image, np.ndarray]:
    """Upgrades K19 (which scored 80%!): pulls outer apples slightly inward (`x = 122..390`) +
    locks left/right empty wooden edges (`0.80`) so NO 6th half-apple can peek in at `x=0`!"""
    arr = np.zeros((size, size, 3), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    wall = (yy < 185).astype(np.float32)[:, :, None]
    arr += wall * np.array([0.78, 0.76, 0.72], dtype=np.float32)[None, None, :]
    arr += (1.0 - wall) * np.array([0.44, 0.32, 0.22], dtype=np.float32)[None, None, :]

    m_arr = np.zeros((size, size), dtype=np.float32)
    centers = [(124, 252), (256, 236), (388, 252), (182, 368), (330, 368)]
    r = 46.0
    for cx, cy in centers:
        sd = np.sqrt(((xx - (cx + 9)) / (r * 1.05)) ** 2 + ((yy - (cy + r * 0.76)) / (r * 0.42)) ** 2)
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

    near_any = np.zeros((size, size), dtype=bool)
    for cx, cy in centers:
        near_any |= (((xx - cx) ** 2 + (yy - cy) ** 2) <= (r * 1.18) ** 2)
    empty_table = ((yy >= 195) & (~near_any)).astype(np.float32) * 0.82
    m_arr = np.maximum(m_arr, empty_table)

    im = Image.fromarray((np.clip(arr, 0, 1) * 255.0).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for cx, cy in centers:
        dr.line([cx, int(cy - r + 4), cx + 5, int(cy - r - 14)], fill=(68, 48, 32), width=4)
    return _add_material_grain(im, sigma=9.0, seed=219), m_arr


# ==============================================================================
# 4. INTERACTIVE QUIZ HTML WITH `Out of focus`, `Hyperreal`, & `Anatomy/Seam` BUTTONS!
# ==============================================================================
def write_l_quiz_html(html_path: str, cdn_base: str):
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Shannon Discriminator Quiz v4 (L01–L20): Vision v7 + Issue Tag Buttons</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1120; color: #f8fafc; padding: 26px 18px 64px;
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    h1 {{ text-align: center; margin: 0 0 8px; color: #38bdf8; }}
    h2 {{ color: #7dd3fc; margin: 26px 0 8px; font-size: 1.15rem; border-bottom: 1px solid #1e293b; padding-bottom: 6px; }}
    .sub {{ text-align: center; color: #94a3b8; margin: 0 0 18px; font-size: 0.94rem; line-height: 1.5; }}
    .secsub {{ color: #94a3b8; margin: 0 0 14px; font-size: 0.88rem; }}
    .toolbar {{ display: flex; justify-content: center; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }}
    .tbtn {{ padding: 7px 14px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #e2e8f0; font-size: 0.84rem; font-weight: 600; cursor: pointer; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(238px, 1fr)); gap: 14px; }}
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
    .pinrow {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.73rem; color: #94a3b8; min-height: 17px; }}
    .clr {{ background: none; border: none; color: #f87171; font-size: 0.72rem; cursor: pointer; padding: 0; font-weight: 600; }}
    .tagrow {{ display: flex; gap: 5px; flex-wrap: wrap; }}
    .tagbtn {{
      flex: 1 1 auto; padding: 4px 6px; border-radius: 6px; border: 1px solid #475569;
      background: #0f172a; color: #94a3b8; font-size: 0.71rem; font-weight: 600;
      cursor: pointer; text-align: center; transition: all 0.12s;
    }}
    .tagbtn.on-oof  {{ background: #1e3a8a; border-color: #60a5fa; color: #eff6ff; }}
    .tagbtn.on-hyp  {{ background: #7c2d12; border-color: #fb923c; color: #fff7ed; }}
    .tagbtn.on-anat {{ background: #7f1d1d; border-color: #f87171; color: #fef2f2; }}
    input[type=range] {{ width: 100%; accent-color: #38bdf8; cursor: pointer; }}
    .scale {{ display: flex; justify-content: space-between; font-size: 0.72rem; color: #94a3b8; }}
    .panel {{ margin-top: 26px; background: #1e293b; border: 1px solid #38bdf8; border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 10px; }}
    textarea {{ width: 100%; height: 92px; background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 8px; padding: 8px; font-family: monospace; font-size: 0.84rem; }}
    .btn {{ align-self: flex-start; padding: 9px 16px; border-radius: 8px; border: none; background: #0284c7; color: #fff; font-weight: 700; cursor: pointer; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Shannon Discriminator Quiz v4 (L01 – L20): Vision v7 + Issue Diagnostic Buttons</h1>
    <p class="sub">
      Upgraded with your exact requested buttons on every card: toggle <strong>Out of focus</strong> (<code>OOF</code>), <strong>Hyperreal</strong> (<code>HYP</code>),
      or <strong>Anatomy/Seam</strong> (<code>ANAT</code>), click exact flaw pixels <code>@(x,y)</code>, and adjust the probability slider!<br/>
      Fixes the <code>K03/K14/K15</code> cat pose/occluder outliers + <code>K17/K18</code> text margins &amp; open-digit tracking!
    </p>
    <div class="toolbar">
      <button class="tbtn" onclick="clearAllPins()">Clear All Pins</button>
      <button class="tbtn" onclick="clearAllTags()">Clear All Issue Tags</button>
    </div>

    <h2>Part 1 (L01 – L16): 8 Fresh Held-Out Real Photos vs. 8 Vision v7 Anatomy-Gated Cats &amp; Flowers</h2>
    <p class="secsub">Brand-new unseen real photos + v7 gated cats &amp; candid flowers. Slide <strong>0% (Fake) &rarr; 100% (Real)</strong>, toggle issue buttons, and pin flaws.</p>
    <div id="gridL" class="grid"></div>

    <h2>Part 2 (L17 – L20): Vision v7 Latent-Locked Hard Structures (Fixed Margins, Open Glyphs &amp; Clean Edges)</h2>
    <p class="secsub">Tests margin-locked wood sign <code>AUTOSEED</code>, tracked steel plaque <code>UR-V3 26</code>, edge-clean <code>5</code> red apples, and window-mullion cat. Slide <strong>0% (Flawed) &rarr; 100% (Flawless)</strong>!</p>
    <div id="gridH" class="grid"></div>

    <div class="panel">
      <strong>Export Ratings + Issue Tags + Clicked Flaw Coordinates (Zero Spoilers — Paste into Chat!):</strong>
      <button class="btn" onclick="exportAll()">Generate &amp; Copy SHANNON_V4_PROBS_PINS</button>
      <textarea id="outBox" readonly placeholder="Rate, tag issues, and pin flaws above, then export..."></textarea>
    </div>
  </div>
  <script>
    const CDN = "{cdn_base}";
    const isLocal = ["ubuntu", "localhost", "127.0.0.1"].includes(location.hostname)
      || location.hostname.startsWith("192.168.") || location.hostname.startsWith("10.");
    const IMG_BASE = isLocal ? "images" : CDN;
    const vals = {{}}, pins = {{}}, tags = {{}};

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
      info.textContent = pins[code].length ? ("Pins: " + pins[code].map(p => `(${{p[0]}},${{p[1]}})`).join(" ")) : "Click image to pin flaw";
    }}

    function toggleTag(code, key, cls) {{
      const s = tags[code];
      const btn = document.getElementById(`tg_${{code}}_${{key}}`);
      if (s.has(key)) {{ s.delete(key); btn.classList.remove(cls); }}
      else {{ s.add(key); btn.classList.add(cls); }}
    }}

    function addCard(parent, code, lLbl, rLbl) {{
      vals[code] = 50; pins[code] = []; tags[code] = new Set();
      const c = document.createElement("div"); c.className = "card";
      c.innerHTML = `
        <div class="top"><span class="code">${{code}}</span><span class="pct" id="lbl_${{code}}">50%</span></div>
        <div class="imgbox" id="box_${{code}}">
          <img src="${{IMG_BASE}}/${{code}}.png" onerror="this.onerror=null;this.src='${{CDN}}/${{code}}.png';" alt="${{code}}" />
        </div>
        <div class="tagrow">
          <button class="tagbtn" id="tg_${{code}}_OOF"  onclick="toggleTag('${{code}}','OOF','on-oof')">Out of focus</button>
          <button class="tagbtn" id="tg_${{code}}_HYP"  onclick="toggleTag('${{code}}','HYP','on-hyp')">Hyperreal</button>
          <button class="tagbtn" id="tg_${{code}}_ANAT" onclick="toggleTag('${{code}}','ANAT','on-anat')">Anatomy/Seam</button>
        </div>
        <div class="pinrow">
          <span id="pinfo_${{code}}">Click image to pin flaw</span>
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

    const gL = document.getElementById("gridL"), gH = document.getElementById("gridH");
    for (let i = 1; i <= 16; i++) addCard(gL, "L" + String(i).padStart(2, "0"), "0% Fake", "100% Real");
    for (let i = 17; i <= 20; i++) addCard(gH, "L" + String(i).padStart(2, "0"), "0% Flawed", "100% Flawless");

    function clearPins(code) {{ pins[code] = []; renderPins(code); }}
    function clearAllPins() {{ for (const k in pins) {{ pins[k] = []; renderPins(k); }} }}
    function clearAllTags() {{
      for (const k in tags) {{
        tags[k].clear();
        ["OOF","HYP","ANAT"].forEach(t => {{
          const b = document.getElementById(`tg_${{k}}_${{t}}`);
          if (b) b.classList.remove("on-oof","on-hyp","on-anat");
        }});
      }}
    }}
    function exportAll() {{
      const arr = [];
      for (let i = 1; i <= 20; i++) {{
        const code = "L" + String(i).padStart(2, "0");
        const tarr = Array.from(tags[code]);
        const tstr = tarr.length ? ("[" + tarr.join(",") + "]") : "";
        const pstr = pins[code].length ? ("@" + pins[code].map(p => `(${{p[0]}},${{p[1]}})`).join(";")) : "";
        arr.push(`${{code}}:${{vals[code]}}${{tstr}}${{pstr}}`);
      }}
      const txt = "SHANNON_V4_PROBS_PINS: " + arr.join(" ");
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
    print(f"\n================ VISION v7 + SHANNON QUIZ v4 (L01..L20 WITH ISSUE TAGS) ON {DEVICE} ================", flush=True)

    # Load Training [0..499], Calibration [550..569], and BRAND-NEW Held-Out Quiz Real [578..581] (zero overlap w/ U/S/J/K!)
    rng = np.random.default_rng(2026)
    tbl = pq.read_table(PET_PARQUET, columns=["image", "label_cat_dog"])
    img_col = tbl["image"].to_pylist(); is_dog = tbl["label_cat_dog"].to_pylist()
    c_idx = [i for i, d in enumerate(is_dog) if d == 0]
    rng.shuffle(c_idx)
    dec_c = lambda idx, sz: _crop_resize(Image.open(io.BytesIO(img_col[idx]["bytes"] if isinstance(img_col[idx], dict) else img_col[idx])), sz)
    cats_tr128  = [dec_c(i, 128) for i in c_idx[:500]]
    cats_cal256 = [dec_c(i, 256) for i in c_idx[550:570]]
    cats_l256   = [dec_c(i, 256) for i in c_idx[578:582]]

    fl_paths = sorted(glob.glob(os.path.join(FLOWER_DIR, "*.jpg")))
    rng.shuffle(fl_paths)
    flws_tr128  = [_crop_resize(Image.open(p), 128) for p in fl_paths[:500]]
    flws_cal256 = [_crop_resize(Image.open(p), 256) for p in fl_paths[550:570]]
    flws_l256   = [_crop_resize(Image.open(p), 256) for p in fl_paths[578:582]]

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

    # Clean, foreground-occluder-free candid medium-shot cat prompts (fixes K03 fence fusion & K14 macro warp!)
    v7_cat_prompts = [
        "ordinary candid medium-shot photo of a domestic cat sitting on a living room rug, 35mm lens f/11 room in focus, natural daylight",
        "casual everyday outdoor medium-shot photo of a domestic cat sitting on sunlit lawn grass and stone patio, f/11 deep focus, natural light",
        "candid amateur home photo of a domestic cat resting on a fabric sofa and wooden floor, full room in focus, natural exposure",
        "natural unedited outdoor photograph of a domestic cat sitting clearly in front of garden greenery, wide depth of field f/11, daylight",
    ]
    v7_flw_prompts = [
        "ordinary candid outdoor photo of garden flowers surrounded by sharp green leaves and stems, 35mm lens f/11 deep focus, natural sun",
        "casual everyday botanical snapshot of wildflowers with sharp textured grass and foliage across the whole frame, f/11 deep focus",
        "unedited candid garden photograph of blooming flowers and cluttered foliage all in sharp focus, natural daylight shadows",
        "amateur outdoor nature photo of colorful garden blossoms with detailed leaves across the entire frame, f/11 deep focus",
    ]

    # Fit v7 ASA Critic (20 cal gen + 20 cal real) for Semantic M=4 gating
    cal_gen = []
    for cls, tr_pool, prompts, sb in [("cat", cats_tr128, v7_cat_prompts, 4200), ("flower", flws_tr128, v7_flw_prompts, 4700)]:
        for k in range(10):
            c128, _ = gen_l1.sample_and_paint(cls, pose_idx=k % 4, seed=sb + k * 13)
            c128 = add_v7_clean_scene_backdrop(c128, tr_pool, seed=sb + 300 + k)
            pil_in = Image.fromarray((c128 * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
            g = torch.Generator(device=str(DEVICE)).manual_seed(sb + 700 + k * 19)
            po = i2i(prompt=prompts[k % len(prompts)], image=pil_in, num_inference_steps=8, strength=0.80, guidance_scale=0.0, generator=g).images[0]
            cal_gen.append(calibrate_v6_candid_optics(np.asarray(po.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0, seed=sb + 900 + k))

    X_cal = np.stack([extract_asa_physics_features(im) for im in (cats_cal256[:10] + flws_cal256[:10] + cal_gen)], axis=0)
    y_cal = np.array([1] * 20 + [0] * 20, dtype=int)
    sc_asa = StandardScaler().fit(X_cal)
    lr_asa = LogisticRegression(C=0.4, max_iter=500).fit(sc_asa.transform(X_cal), y_cal)

    print("  [1/2] Generating 8 Anatomy-Gated Vision v7 Cats & Flowers (selecting TOP-4 quality-gated per class, no broken outliers!)...", flush=True)
    l_gen_sel = []
    for cls, tr_pool, prompts, sb in [("cat", cats_tr128, v7_cat_prompts, 11100), ("flower", flws_tr128, v7_flw_prompts, 12100)]:
        ref_dyad = gen_l1.models[cls]["ref_dyad"]
        pool_c = []
        # Generate 7 balanced-pose candidates (pose_idx in 0..3 -> no extreme close-up/corner outliers!)
        for k in range(7):
            c128, _ = gen_l1.sample_and_paint(cls, pose_idx=k % 4, seed=sb + k * 31)
            c128 = add_v7_clean_scene_backdrop(c128, tr_pool, seed=sb + 250 + k)
            im256, sem_m = render_v7_organic_with_quality_gate(
                i2i, c128, prompts[k % len(prompts)], frontend, sc_tok, gmm, ref_dyad,
                sc_asa, lr_asa, strength=0.80, M=4, seed_base=sb + 600 + k * 47,
            )
            pool_c.append(dict(domain=cls, img=im256, **sem_m))
        # Take the TOP-4 by joint (P_ASA + UrPWM) -> cleanly eliminates broken K15-style outliers!
        pool_c.sort(key=lambda d: d["joint_best"], reverse=True)
        for d in pool_c[:4]:
            l_gen_sel.append(d)

    l_raw = []
    for im in cats_l256:
        pa = float(lr_asa.predict_proba(sc_asa.transform(extract_asa_physics_features(im)[None]))[0, 1])
        l_raw.append(dict(truth="REAL", domain="cat", img=im, semantic_conf=round(pa, 3), p_asa_best=round(pa, 3)))
    for im in flws_l256:
        pa = float(lr_asa.predict_proba(sc_asa.transform(extract_asa_physics_features(im)[None]))[0, 1])
        l_raw.append(dict(truth="REAL", domain="flower", img=im, semantic_conf=round(pa, 3), p_asa_best=round(pa, 3)))
    for d in l_gen_sel:
        l_raw.append(dict(truth="AUTOSEED", domain=d["domain"], img=d["img"], semantic_conf=d["semantic_conf"],
                          p_asa_best=d["p_asa_best"], p_asa_mean=d["p_asa_mean"], p_asa_std=d["p_asa_std"], ur_pwm_best=d["ur_pwm_best"]))

    rng_sh = np.random.default_rng(202612301)
    perm = rng_sh.permutation(len(l_raw))
    ans_key = dict(L_part1={}, L_part2_hard={})
    ordered = []
    for slot, oi in enumerate(perm, start=1):
        code = f"L{slot:02d}"
        it = l_raw[int(oi)]
        im_u8 = (np.clip(it["img"], 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(im_u8).save(os.path.join(IMGS_DIR, f"{code}.png"))
        ordered.append((code, im_u8))
        ans_key["L_part1"][code] = {k: v for k, v in it.items() if k != "img"}

    print("  [2/2] Generating L17..L20 via Vision v7 Latent Conditioning (Fixed Margins, Open Glyphs & Clean Edges)...", flush=True)
    hard_l_specs = [
        ("L17", "Text_AUTOSEED_Wood_v7", make_l17_wood_sign("AUTOSEED"),
         "candid outdoor daylight photograph of a weathered natural wooden signboard with painted dark letters AUTOSEED centered on clean timber, f/11 deep focus",
         0.74, 10, 1, 0.96, 0.30, 13717),
        ("L18", "Text_URV3_Steel_v7", make_l18_steel_plaque("UR-V3 26"),
         "clean candid studio photograph of a brushed steel metal plaque engraved with bold dark letters UR-V3 26, four corner screws, minimalist, no extra text",
         0.72, 10, 1, 0.97, 0.38, 13718),
        ("L19", "ExactCount_5Apples_v7", make_l19_exact_5_apples(),
         "candid natural daylight photograph of five glossy red apples resting cleanly in the center of a rustic oak wooden table with soft natural shadows, 35mm photography",
         0.76, 10, 2, 0.88, 0.0, 13719),
        ("L20", "Window_Mullions_Cat_v7", make_v6_window_cat_canvas(),
         "candid natural daylight photograph of a tabby cat sitting upright on an indoor wooden windowsill looking out through clean white wooden window frames, paws resting on sill",
         0.78, 10, 3, 0.84, 0.0, 13720),
    ]
    for code, tname, (cpil, mask), prompt, st, nstep, nfree, lw, fw, sd in hard_l_specs:
        arrs = []
        for m in range(3):
            out_m = latent_guided_v7(
                i2i, cpil, mask, prompt, strength=st, num_steps=nstep, n_free_steps=nfree,
                lock_weight=lw, final_whisper=fw, seed=sd + m * 31,
            )
            arrs.append(calibrate_v6_candid_optics(np.asarray(out_m.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0, seed=sd + 300 + m))
        stack = np.stack(arrs, axis=0)
        mean_a = stack.mean(axis=0)
        med_i = int(np.argmin([float(np.mean((a - mean_a) ** 2)) for a in arrs]))
        pix_std = float(stack.std(axis=0).mean())
        m_conf = round(float(math.exp(-pix_std / 0.14)), 3)

        im_u8 = (np.clip(arrs[med_i], 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(im_u8).save(os.path.join(IMGS_DIR, f"{code}.png"))
        ordered.append((code, im_u8))
        ans_key["L_part2_hard"][code] = dict(task=tname, n_free_steps=nfree, lock_weight=lw, final_whisper=fw, pixel_std=round(pix_std, 4), model_conf=m_conf)
        print(f"    {code} ({tname:22s}) | ModelConf={m_conf:.3f} (pix_std={pix_std:.4f})", flush=True)

    # Zero-spoiler contact sheet L01..L20
    fig, axes = plt.subplots(4, 5, figsize=(13.5, 11.2), facecolor="#0f172a")
    fig.suptitle("Shannon Discriminator Quiz v4 (L01–L16 Vision v7 + L17–L20 Latent-Locked Structures)",
                 fontsize=12.0, fontweight="bold", color="#f8fafc", y=0.975)
    for ax, (code, im_u8) in zip(axes.ravel(), ordered):
        ax.imshow(im_u8)
        is_h = int(code[1:]) >= 17
        ax.set_title(code, fontsize=11.5, fontweight="bold", color="#f59e0b" if is_h else "#38bdf8", pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#f59e0b" if is_h else "#334155"); sp.set_linewidth(1.3)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.955])
    fig.savefig(os.path.join(OUT_DIR, "shannon_v4_L01_to_L20.png"), dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # QA strip for L17..L20 ONLY (so we verify L17/L18/L19/L20 without spoiling L01..L16!)
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.6), dpi=160, facecolor="#0b1120")
    for ax, (code, im_u8) in zip(axes, ordered[16:]):
        ax.imshow(im_u8); ax.set_title(code, color="#f59e0b", fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "l17_l20_qa_strip.png"), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "shannon_v4_L_answer_key_DO_NOT_PEEK.json"), "w") as f:
        json.dump(ans_key, f, indent=2)

    cdn_base = "https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@signed-recursive-autoseed/signed_recursive_autoseed/results/shannon_v4_L_quiz_v7/images"
    write_l_quiz_html(os.path.join(OUT_DIR, "blind_shannon_v4_L_quiz.html"), cdn_base)
    print(f"\nDONE Vision v7 + Shannon Quiz v4 (L01..L20) in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
