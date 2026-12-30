"""Stage 27: Blind Visionary Test V4 — Strictly 3 Visions : 1 Stock Type (`Y01`–`Y16`).

Generates 16 completely fresh, unseen 512x512 artworks in an exact 3:1 ratio:
  - 4 x SUBTRACTIVE (Bauhaus / Clean Scandi — pure architectural subtraction & negative space)
  - 4 x STEREOTYPIC (Archetypal Peak-Shift — 100% background clutter zeroed, top defining essence sharpened)
  - 4 x NESTED_INJECTION (Red Plenty Theorem-3 Macro-Locked Micro-Injection — serene macro + 1 razor-sharp micro burst)
  - 4 x STOCK_TYPE (Clean, ordinary, unsteered commercial stock photos — zero surreal glitches)

Shuffles all 16 items blindly into `Y01`–`Y16`, saves secret ground-truth key in `v4_ground_truth_secret.json`
(strictly omitted from the webpage!), renders a 4x4 blind contact sheet for mandatory visual audit, and
generates the zero-spoiler `blind_visionary_v4_quiz.html` interactive test page.
"""
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
from diffusers import AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
UAPI_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-unified-api"
for p in (UAPI_ROOT, REPO_ROOT, SH_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from san.visionary import (
    NestedMacroInvariantOperator,
    StereotypicVisionOperator,
    SubtractiveVisionOperator,
)
from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.visionary_caller import VisionaryCaller
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage18_shannon_series_v3 import HighDSemanticBulgeJudge
from visionary_creativity.run_stage25_subtractive_and_stereotypic_visions import (
    encode_prompt_embeds,
    generate_subtractive_or_stereotypic_sd,
    score_subtractive_quality,
)


def apply_asa_visual_forensic_polish(im: Image.Image) -> Image.Image:
    """ASA-prescribed anti-diffusion finishing: damps micro-scale diffusion mottle in flat planes
    while keeping architectural edges razor-sharp."""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    sm = np.asarray(im.convert("RGB").filter(ImageFilter.MedianFilter(size=3)), dtype=np.float32)
    gy, gx = np.gradient(arr.mean(axis=2))
    edge = np.clip(np.sqrt(gx * gx + gy * gy) / 14.0, 0.0, 1.0)[:, :, None]
    out = edge * arr + (1.0 - edge) * (0.55 * arr + 0.45 * sm)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage27_blind_v4_3visions_1stock")
IMG_DIR = os.path.join(OUT_DIR, "images")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(IMG_DIR, exist_ok=True)


# =============================================================================
# PURE ZERO-NN ARCHITECTURAL RENDERS (BRAND NEW FOR STAGE 27)
# =============================================================================
def render_pure_bauhaus_stepped_relief(size: int = 512) -> Image.Image:
    """Fresh Pure Zero-NN Subtractive Bauhaus Stepped Limestone Relief (NOT B01!)."""
    ss = 2
    W = size * ss
    rng = np.random.default_rng(2704)
    # Warm Nordic off-white gallery paper ground with subtle archival tooth
    base = np.full((W, W, 3), [242.0, 238.0, 230.0], dtype=np.float32)
    base += rng.normal(0.0, 1.5, size=(W, W, 1)).astype(np.float32)
    # Soft directional upper-left daylight wash
    yy, xx = np.mgrid[0:W, 0:W].astype(np.float32) / float(W)
    base += (8.0 * (1.0 - 0.65 * xx - 0.55 * yy))[:, :, None]
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(im)

    # Stepped warm limestone relief planes (clean Bauhaus golden-ratio cadence)
    dr.rectangle([int(W * 0.12), int(W * 0.16), int(W * 0.62), int(W * 0.84)], fill=(224, 217, 205))
    dr.rectangle([int(W * 0.22), int(W * 0.26), int(W * 0.72), int(W * 0.76)], fill=(236, 231, 222))
    # Crisp cast architectural shadow under inner relief step
    dr.rectangle([int(W * 0.72), int(W * 0.29), int(W * 0.75), int(W * 0.79)], fill=(182, 176, 166))
    dr.rectangle([int(W * 0.25), int(W * 0.76), int(W * 0.75), int(W * 0.79)], fill=(182, 176, 166))

    # Single bold cobalt architectural void column
    dr.rectangle([int(W * 0.68), int(W * 0.14), int(W * 0.80), int(W * 0.86)], fill=(28, 72, 134))
    # Single muted terracotta geometric disk anchoring the lower-left balance
    cx, cy, r = int(W * 0.36), int(W * 0.56), int(W * 0.145)
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(196, 78, 52))
    # Razor-thin matte charcoal structural horizon & plumb tie
    dr.rectangle([int(W * 0.12), int(W * 0.405), int(W * 0.88), int(W * 0.422)], fill=(28, 30, 33))
    dr.rectangle([int(W * 0.354), int(W * 0.16), int(W * 0.366), int(W * 0.76)], fill=(28, 30, 33))
    return im.resize((size, size), Image.Resampling.LANCZOS)


def render_pure_nested_scandi_quasicrystal_arch(size: int = 512) -> Image.Image:
    """Fresh Pure Zero-NN Theorem-3 Nested Scandi Birch Arch x 5-Fold Quasicrystal Fjord."""
    ss = 2
    W = size * ss
    rng = np.random.default_rng(2709)
    # Calm Scandinavian matte limestone plaster macro-wall
    arr = np.full((W, W, 3), [239.0, 236.0, 229.0], dtype=np.float32)
    arr += rng.normal(0.0, 1.4, size=(W, W, 1)).astype(np.float32)
    yy, xx = np.mgrid[0:W, 0:W].astype(np.float32)
    # Subtle pale birch timber plinth along lower 18% (locked macro ground)
    plinth_y = int(W * 0.81)
    grain = np.sin(yy * 0.11 + 1.4 * np.sin(xx * 0.015)) * 3.5
    birch = np.array([218.0, 198.0, 168.0], dtype=np.float32) + grain[:, :, None]
    arr[plinth_y:, :] = birch[plinth_y:, :]
    # Crisp shadow hairline separating wall from birch plinth
    arr[plinth_y - 4:plinth_y, :] = [148.0, 142.0, 134.0]

    # Centered Scandi architectural semicircular arch opening (MACRO SKELETON)
    ax0, ax1 = int(W * 0.30), int(W * 0.70)
    ay_spring = int(W * 0.41)
    acx = 0.5 * (ax0 + ax1)
    arad = 0.5 * (ax1 - ax0)
    in_rect = (xx >= ax0) & (xx <= ax1) & (yy >= ay_spring) & (yy <= plinth_y)
    in_semi = ((xx - acx) ** 2 + (yy - ay_spring) ** 2 <= arad ** 2) & (yy <= ay_spring)
    in_arch = in_rect | in_semi

    # Recessed limestone arch reveal (subtle warm shadow band along inner rim)
    in_reveal_r = (xx >= ax0 - 18) & (xx <= ax1 + 18) & (yy >= ay_spring) & (yy <= plinth_y)
    in_reveal_s = ((xx - acx) ** 2 + (yy - ay_spring) ** 2 <= (arad + 18) ** 2) & (yy <= ay_spring)
    reveal_mask = (in_reveal_r | in_reveal_s) & (~in_arch)
    arr[reveal_mask] = [212.0, 207.0, 198.0]

    # NESTED MICRO-INJECTION strictly inside the arch opening:
    # Crisp 5-fold Penrose/quasicrystal tidal interference lattice in deep Nordic slate-indigo & luminous chalk!
    q = np.zeros((W, W), dtype=np.float32)
    for k in range(5):
        ang = 2.0 * math.pi * k / 5.0 + 0.18
        q += np.cos(((xx - acx) * math.cos(ang) + (yy - ay_spring) * math.sin(ang)) * 0.24)
    qn = np.clip((q + 5.0) / 10.0, 0.0, 1.0)
    ridge = np.clip((qn - 0.58) / 0.14, 0.0, 1.0)
    deep_fjord = np.array([26.0, 44.0, 68.0], dtype=np.float32)
    lumen_gold = np.array([234.0, 214.0, 168.0], dtype=np.float32)
    # Soft vertical Nordic dusk gradient inside the arch
    vgrad = np.clip((yy - (ay_spring - arad)) / float(plinth_y - (ay_spring - arad)), 0.0, 1.0)
    base_arch = deep_fjord * (1.0 - 0.28 * vgrad[:, :, None]) + np.array([18.0, 32.0, 44.0]) * (0.28 * vgrad[:, :, None])
    micro_rgb = (1.0 - ridge[:, :, None]) * base_arch + ridge[:, :, None] * lumen_gold
    arr[in_arch] = micro_rgb[in_arch]

    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(im)
    # Crisp thin charcoal architectural frame line hugging the arch geometry
    dr.arc([ax0, ay_spring - int(arad), ax1, ay_spring + int(arad)], start=180, end=360, fill=(32, 35, 40), width=4)
    dr.line([(ax0, ay_spring), (ax0, plinth_y)], fill=(32, 35, 40), width=4)
    dr.line([(ax1, ay_spring), (ax1, plinth_y)], fill=(32, 35, 40), width=4)
    return im.resize((size, size), Image.Resampling.LANCZOS)


def generate_plain_stock_sd(t2i, prompt: str, seed: int, steps: int = 4) -> Image.Image:
    """Plain, unsteered SD-Turbo generation for clean everyday commercial stock controls."""
    gen = torch.Generator(device=t2i.device).manual_seed(int(seed))
    with torch.no_grad():
        im = t2i(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=0.0,
            generator=gen,
            width=512,
            height=512,
        ).images[0]
    return im.convert("RGB")


# =============================================================================
# 16 COMPLETELY FRESH SPECS: EXACTLY 12 VISIONS (4 SUB + 4 STEREO + 4 NESTED) : 4 STOCK
# =============================================================================
V4_SPECS = [
    # --- 4 x SUBTRACTIVE (Bauhaus / Clean Scandi) ---
    dict(
        code="SUB_01", category="SUBTRACTIVE",
        title="Pale Ash Archway & Winter Shadow",
        prompt="minimalist Scandinavian architecture, empty matte chalk-white plaster corridor with ONE clean pale Nordic ash wood archway casting a crisp sharp diagonal winter sunlight shadow across a smooth pale limestone floor, vast quiet negative space, architectural daylight photography, zero clutter",
        sub=0.84, alpha=1.18, lf=0.28, seeds=[2711, 2712, 2713, 2714],
    ),
    dict(
        code="SUB_02", category="SUBTRACTIVE",
        title="Bauhaus Ochre & Obsidian Spiral Stair",
        prompt="minimalist Bauhaus architectural photography looking straight down a clean geometric spiral staircase of smooth matte white plaster walls, one crisp curved matte black iron handrail, and a single warm muted ochre stair plane, razor-sharp geometric shadow, zero clutter",
        sub=0.82, alpha=1.20, lf=0.26, seeds=[2721, 2722, 2723, 2724],
    ),
    dict(
        code="SUB_03", category="SUBTRACTIVE",
        title="Nordic Clear Glass Carafe on Raw Slate",
        prompt="ultra-minimalist Scandinavian still life photography, ONE simple hand-blown clear cylindrical glass water carafe standing alone on a smooth flat dark charcoal Nordic slate slab against a vast empty soft frosted white daylight wall, serene calm negative space, crisp glass shadow, zero clutter",
        sub=0.80, alpha=1.16, lf=0.25, seeds=[2731, 2732, 2733, 2734],
    ),
    dict(
        code="SUB_04", category="SUBTRACTIVE",
        title="Bauhaus Stepped Limestone Relief (Zero-NN)",
        mode="pure_subtractive",
    ),

    # --- 4 x STEREOTYPIC (Archetypal Peak-Shift, 100% Background Clutter Omitted) ---
    dict(
        code="STE_01", category="STEREOTYPIC",
        title="Platonic Sailboat Silhouette",
        prompt="iconic minimalist modernist fine art poster of ONE pure crisp white triangular sailboat sail and sleek cobalt blue hull distilled to razor-sharp essential geometry on calm flat matte silver-blue sea under vast empty pale sky, zero clutter, pure archetypal form",
        sub=0.86, alpha=1.38, lf=0.30, seeds=[2741, 2742, 2743, 2744],
    ),
    dict(
        code="STE_02", category="STEREOTYPIC",
        title="Platonic Italian Espresso Pot (Moka)",
        prompt="stark Dieter Rams Bauhaus minimalist studio photograph of ONE iconic faceted matte aluminum octagonal Moka espresso pot distilled to pure clean geometric planes and a single crisp black handle casting one razor-sharp shadow on a spotless warm off-white surface, 85 percent empty negative space, zero clutter",
        sub=0.84, alpha=1.32, lf=0.28, seeds=[2751, 2752, 2753, 2754],
    ),
    dict(
        code="STE_03", category="STEREOTYPIC",
        title="Platonic Nordic Lighthouse",
        prompt="minimalist fine art architectural photograph of ONE solitary stark white and vermilion red cylindrical Nordic lighthouse rising straight from a clean dark basalt horizon against a vast flat overcast pale grey sky, extreme archetypal simplicity, zero clutter",
        sub=0.84, alpha=1.35, lf=0.28, seeds=[2761, 2762, 2763, 2764],
    ),
    dict(
        code="STE_04", category="STEREOTYPIC",
        title="Platonic Swan Curve",
        prompt="minimalist fine art photography of ONE pure luminous white swan distilled to a single graceful S-curve neck silhouette gliding alone across calm dark matte ink-blue mirror water with vast quiet empty water around it, high-contrast archetypal simplicity, zero clutter",
        sub=0.85, alpha=1.34, lf=0.28, seeds=[2771, 2772, 2773, 2774],
    ),

    # --- 4 x NESTED_INJECTION (Theorem-3 Macro-Locked Micro-Injection) ---
    dict(
        code="NES_01", category="NESTED_INJECTION",
        title="Theorem-3 Scandi Arch × Quasicrystal Fjord (Zero-NN)",
        mode="pure_nested",
    ),
    dict(
        code="NES_02", category="NESTED_INJECTION",
        title="Crimson Origami Crane in Raw Concrete Niche",
        prompt="vast empty minimalist Tadao Ando smooth matte grey architectural concrete gallery wall with ONE clean recessed square alcove holding a single razor-sharp vermilion red folded origami paper crane illuminated by a crisp shaft of side daylight, 90 percent calm empty wall, zero clutter",
        sub=0.82, alpha=1.22, lf=0.25, seeds=[2781, 2782, 2783, 2784],
    ),
    dict(
        code="NES_03", category="NESTED_INJECTION",
        title="Golden Kintsugi Vein in Black Basalt Monolith",
        prompt="minimalist Bauhaus museum still life of ONE clean rectangular matte black basalt stone monolith standing upright on a bare pale limestone plinth against an empty chalk-white gallery wall, cleft cleanly by ONE razor-sharp luminous thin gold kintsugi line, vast quiet space, zero clutter",
        sub=0.82, alpha=1.24, lf=0.26, seeds=[2791, 2792, 2793, 2794],
    ),
    dict(
        code="NES_04", category="NESTED_INJECTION",
        title="Indigo Woodcut Waves Inside Clean Porcelain Bowl",
        prompt="minimalist Scandinavian overhead studio photograph of ONE pure smooth matte white porcelain ceramic bowl resting on a bare pale birch wood table, with crisp dark indigo blue Japanese woodcut wave lines painted strictly inside the bowl interior, vast empty pale table around it, soft daylight, zero clutter",
        sub=0.78, alpha=1.18, lf=0.24, seeds=[2801, 2802, 2803, 2804],
    ),

    # --- 4 x STOCK_TYPE (Clean Ordinary Commercial Stock Photos — Unsteered) ---
    dict(
        code="STK_01", category="STOCK_TYPE",
        title="Ordinary Office Desk & Coffee Mug",
        prompt="ordinary commercial stock photo of a neat everyday workspace desk with an open silver laptop, spiral notebook, ballpoint pen, and plain white ceramic coffee mug on a light wooden office desk, standard natural indoor office lighting, realistic stock photography",
        mode="stock", seeds=[2811, 2812, 2813, 2814],
    ),
    dict(
        code="STK_02", category="STOCK_TYPE",
        title="Plain Grey Living Room Sofa",
        prompt="standard everyday commercial real estate stock photo of a normal grey fabric three-seater sofa with beige throw pillows, wooden coffee table, woven rug, and potted green houseplant in a bright ordinary modern apartment living room, realistic interior stock photography",
        mode="stock", seeds=[2821, 2822, 2823, 2824],
    ),
    dict(
        code="STK_03", category="STOCK_TYPE",
        title="Generic White Running Sneaker E-Commerce",
        prompt="plain commercial e-commerce product stock photograph of a single ordinary white athletic running sneaker shown in side profile on a clean standard light grey studio background, even softbox catalog lighting, realistic product photo",
        mode="stock", seeds=[2831, 2832, 2833, 2834],
    ),
    dict(
        code="STK_04", category="STOCK_TYPE",
        title="Fresh Garden Salad Bowl Stock Photo",
        prompt="ordinary commercial food stock photograph of a fresh green garden salad with lettuce leaves, sliced red cherry tomatoes, cucumber rounds, and black olives in a plain clear glass bowl on a bright kitchen countertop, realistic culinary stock photo",
        mode="stock", seeds=[2841, 2842, 2843, 2844],
    ),
]


def build_blind_v4_html(blind_ids, out_html_path: str, asset_base_cdn: str = "") -> None:
    """Build sleek, fast, ZERO-SPOILER Bauhaus/Scandi Blind Visionary Quiz V4 HTML."""
    cards_js = json.dumps([{"id": bid, "img": f"images/{bid}.png"} for bid in blind_ids])
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Blind Visionary Test V4 (3 Visions : 1 Stock)</title>
<style>
  :root {{
    --bg: #f6f4ef;
    --surface: #ffffff;
    --ink: #1a1c20;
    --muted: #626872;
    --line: #e2dfd7;
    --accent: #1d4e89;
    --vis: #1f6f50;
    --bud: #b87a14;
    --stk: #a63429;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 18px 80px;
    background: var(--bg); color: var(--ink);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  header {{
    border-bottom: 2px solid var(--ink);
    padding-bottom: 18px; margin-bottom: 24px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 14px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 0.95rem; max-width: 780px; }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  .pill {{
    font-size: 0.78rem; font-weight: 600; letter-spacing: 0.03em; text-transform: uppercase;
    padding: 4px 10px; border: 1px solid var(--line); background: var(--surface); border-radius: 3px;
  }}
  .status-box {{
    background: var(--surface); border: 1px solid var(--line); padding: 10px 14px;
    font-size: 0.88rem; min-width: 220px; text-align: right;
  }}
  .status-box strong {{ font-size: 1.05rem; color: var(--accent); }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(275px, 1fr));
    gap: 20px;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--line);
    display: flex; flex-direction: column; transition: border-color 0.15s ease;
  }}
  .card.rated {{ border-color: var(--ink); }}
  .card-head {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 9px 12px; border-bottom: 1px solid var(--line);
    font-weight: 700; font-size: 0.92rem; letter-spacing: 0.04em;
  }}
  .badge-val {{ font-variant-numeric: tabular-nums; color: var(--accent); }}
  .img-wrap {{
    aspect-ratio: 1 / 1; background: #eae7df; overflow: hidden; cursor: zoom-in;
    display: flex; align-items: center; justify-content: center;
  }}
  .img-wrap img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .controls {{ padding: 12px; display: flex; flex-direction: column; gap: 10px; }}
  input[type="range"] {{ width: 100%; accent-color: var(--ink); cursor: pointer; }}
  .btn-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
  .tag-btn {{
    padding: 6px 4px; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.03em;
    border: 1px solid var(--line); background: #faf9f6; color: var(--ink); cursor: pointer;
    border-radius: 2px;
  }}
  .tag-btn.active-VIS {{ background: var(--vis); color: #fff; border-color: var(--vis); }}
  .tag-btn.active-BUD {{ background: var(--bud); color: #fff; border-color: var(--bud); }}
  .tag-btn.active-STOCK {{ background: var(--stk); color: #fff; border-color: var(--stk); }}
  .type-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; }}
  .type-btn {{
    padding: 4px 2px; font-size: 0.68rem; font-weight: 600;
    border: 1px solid var(--line); background: #fff; color: var(--muted); cursor: pointer;
    border-radius: 2px;
  }}
  .type-btn.active {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .export-bar {{
    position: sticky; bottom: 14px; margin-top: 28px;
    background: var(--ink); color: #fff; padding: 14px 18px;
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
    box-shadow: 0 8px 24px rgba(0,0,0,0.16);
  }}
  .export-str {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem;
    background: #2b2f36; color: #e8eaed; padding: 8px 10px; flex: 1 1 520px;
    overflow-x: auto; white-space: nowrap; border-radius: 2px;
  }}
  .copy-btn {{
    background: #ffffff; color: var(--ink); border: none; padding: 9px 16px;
    font-weight: 700; font-size: 0.85rem; cursor: pointer; border-radius: 2px;
  }}
  .copy-btn:hover {{ background: #e8e5dc; }}
  .modal {{
    display: none; position: fixed; inset: 0; background: rgba(15,17,20,0.88);
    z-index: 999; align-items: center; justify-content: center; padding: 24px; cursor: zoom-out;
  }}
  .modal.open {{ display: flex; }}
  .modal img {{ max-width: 92vw; max-height: 92vh; box-shadow: 0 14px 48px rgba(0,0,0,0.5); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Blind Visionary Test V4 &mdash; 3 Visions : 1 Stock</h1>
      <p class="subtitle">
        16 completely unseen artworks shuffled blindly as <strong>Y01&ndash;Y16</strong>.
        Exactly <strong>12 are visions</strong> (4 Subtractive Bauhaus/Scandi, 4 Stereotypic Peak-Shift, 4 Nested Macro-Invariant)
        and <strong>4 are ordinary Stock-type controls</strong>. Rate Visionarity (0&ndash;100%), tag <code>[VIS]</code>/<code>[BUD]</code>/<code>[STOCK]</code>,
        and optionally guess the 4-way type, then paste the copyable rating string back in chat to reveal the blind scorecard!
      </p>
      <div class="pill-row">
        <span class="pill">Zero Spoilers</span>
        <span class="pill">12 Visions : 4 Stock (3:1)</span>
        <span class="pill">Click Any Image to Zoom</span>
      </div>
    </div>
    <div class="status-box">
      Rated: <strong id="ratedCount">0 / 16</strong><br />
      <span style="color:var(--muted);font-size:0.78rem;">Auto-saved locally</span>
    </div>
  </header>

  <main class="grid" id="cardGrid"></main>

  <div class="export-bar">
    <div class="export-str" id="exportOut">VISIONARY_V4_RATINGS: (rate cards above)</div>
    <button class="copy-btn" id="copyBtn" onclick="copyRatings()">Copy V4 Ratings</button>
  </div>
</div>

<div class="modal" id="zoomModal" onclick="this.classList.remove('open')">
  <img id="zoomImg" src="" alt="Zoomed artwork" />
</div>

<script>
const ASSET_BASE = (location.hostname.includes('htmlpreview') || location.protocol === 'https:')
  ? {json.dumps(asset_base_cdn)}
  : '';
const CARDS = {cards_js};
const STORAGE_KEY = 'visionary_v4_blind_ratings_v1';
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{}}'); }} catch (e) {{ state = {{}}; }}

function defaultItem() {{ return {{ pct: 50, tag: '', guess: '', touched: false }}; }}
function getItem(id) {{ if (!state[id]) state[id] = defaultItem(); return state[id]; }}
function saveState() {{ try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (e) {{}} }}

function openZoom(src) {{
  document.getElementById('zoomImg').src = src;
  document.getElementById('zoomModal').classList.add('open');
}}

function setPct(id, val) {{
  const it = getItem(id);
  it.pct = parseInt(val, 10);
  it.touched = true;
  if (!it.tag) {{
    it.tag = it.pct >= 65 ? 'VIS' : (it.pct <= 30 ? 'STOCK' : 'BUD');
  }}
  saveState(); render();
}}
function setTag(id, tag) {{
  const it = getItem(id);
  it.tag = tag;
  it.touched = true;
  if (tag === 'VIS' && it.pct < 60) it.pct = 75;
  if (tag === 'BUD' && (it.pct < 35 || it.pct > 65)) it.pct = 50;
  if (tag === 'STOCK' && it.pct > 35) it.pct = 15;
  saveState(); render();
}}
function setGuess(id, g) {{
  const it = getItem(id);
  it.guess = (it.guess === g) ? '' : g;
  it.touched = true;
  saveState(); render();
}}

function buildExportString() {{
  const parts = CARDS.map(c => {{
    const it = getItem(c.id);
    const t = it.tag ? `[${{it.tag}}]` : '';
    const g = it.guess ? `(${{it.guess}})` : '';
    return `${{c.id}}:${{it.pct}}%${{t}}${{g}}`;
  }});
  return 'VISIONARY_V4_RATINGS: ' + parts.join(' ');
}}

function copyRatings() {{
  const txt = buildExportString();
  navigator.clipboard.writeText(txt).then(() => {{
    const btn = document.getElementById('copyBtn');
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = 'Copy V4 Ratings', 1600);
  }});
}}

function render() {{
  const grid = document.getElementById('cardGrid');
  grid.innerHTML = '';
  let ratedN = 0;
  CARDS.forEach(c => {{
    const it = getItem(c.id);
    if (it.touched) ratedN++;
    const src = ASSET_BASE + c.img;
    const card = document.createElement('div');
    card.className = 'card' + (it.touched ? ' rated' : '');
    card.innerHTML = `
      <div class="card-head">
        <span>${{c.id}}</span>
        <span class="badge-val">${{it.pct}}% ${{it.tag ? '['+it.tag+']' : ''}}</span>
      </div>
      <div class="img-wrap" onclick="openZoom('${{src}}')">
        <img src="${{src}}" alt="${{c.id}}" loading="lazy" />
      </div>
      <div class="controls">
        <input type="range" min="0" max="100" step="5" value="${{it.pct}}"
               oninput="setPct('${{c.id}}', this.value)" />
        <div class="btn-row">
          <button class="tag-btn ${{it.tag==='VIS'?'active-VIS':''}}" onclick="setTag('${{c.id}}','VIS')">VIS</button>
          <button class="tag-btn ${{it.tag==='BUD'?'active-BUD':''}}" onclick="setTag('${{c.id}}','BUD')">BUD</button>
          <button class="tag-btn ${{it.tag==='STOCK'?'active-STOCK':''}}" onclick="setTag('${{c.id}}','STOCK')">STOCK</button>
        </div>
        <div class="type-row" title="Optional 4-way type guess">
          <button class="type-btn ${{it.guess==='SUB'?'active':''}}" onclick="setGuess('${{c.id}}','SUB')">Sub</button>
          <button class="type-btn ${{it.guess==='STE'?'active':''}}" onclick="setGuess('${{c.id}}','STE')">Stereo</button>
          <button class="type-btn ${{it.guess==='NES'?'active':''}}" onclick="setGuess('${{c.id}}','NES')">Nested</button>
          <button class="type-btn ${{it.guess==='STK'?'active':''}}" onclick="setGuess('${{c.id}}','STK')">Stock</button>
        </div>
      </div>
    `;
    grid.appendChild(card);
  }});
  document.getElementById('ratedCount').textContent = `${{ratedN}} / ${{CARDS.length}}`;
  document.getElementById('exportOut').textContent = buildExportString();
}}
render();
</script>
</body>
</html>
"""
    with open(out_html_path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 27: BLIND VISIONARY QUIZ V4 (3 VISIONS : 1 STOCK, Y01-Y16) on {device} ===", flush=True)

    # 1. Initialize perceptual & semantic scorers (J1 Ur-Autoseed + J2 High-D Semantic + Subtractive Clarity)
    sp = load_4domain_anthology_128(n_per_domain=100, n_test_per=20, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=40, device=device)
    with torch.no_grad():
        obs_dy = torch.cat([
            ur_op.encode_dyads(
                torch.from_numpy(np.stack(all_tr[i:i + 32])).permute(0, 3, 1, 2).float().to(device), ur_cfg
            )[0]
            for i in range(0, len(all_tr), 32)
        ], dim=0)
        ur_cfg["mu_rel"] = obs_dy.mean(0)
        ur_cfg["sd_rel"] = obs_dy.std(0) + 1e-4
        obs_z_t = (obs_dy - ur_cfg["mu_rel"][None]) / ur_cfg["sd_rel"][None]
    caller_v2 = VisionaryCaller(ur_op, ur_cfg, obs_z_t, device=device)

    # 2. Load local SD-Turbo pipeline + HighDSemanticBulgeJudge stock bank
    t2i = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=(torch.float16 if device == "cuda" else torch.float32),
        variant=("fp16" if device == "cuda" else None),
        local_files_only=True,
    ).to(device)
    t2i.set_progress_bar_config(disable=True)
    hj = HighDSemanticBulgeJudge(t2i, device=device)
    mu_stock = hj.stock_bank.mean(axis=0, keepdims=True)
    bank_c = hj.stock_bank - mu_stock
    bank_c /= (np.linalg.norm(bank_c, axis=1, keepdims=True) + 1e-8)
    loo_sims = [float(np.mean(np.sort(np.delete(bank_c @ bank_c[i], i))[-3:])) for i in range(len(bank_c))]
    stock_med, stock_sd = float(np.median(loo_sims)), float(np.std(loo_sims) + 1e-4)

    clutter_prompts = [
        "ornate baroque rococo Victorian room crowded with cluttered busy intricate decorative trinkets wallpaper collage",
        "chaotic maximalist busy cluttered messy scene packed with tiny ornamental details and neon visual noise",
    ]
    clean_prompts = [
        "empty minimalist matte white plaster gallery wall with vast quiet negative space and clean architectural daylight",
        "pure clean Scandinavian minimalist surface with zero clutter, calm negative space, crisp geometric shadow",
    ]
    e_clut_np = np.mean([encode_prompt_embeds(t2i, p)[0].float().cpu().numpy() for p in clutter_prompts], axis=0)
    e_clean_np = np.mean([encode_prompt_embeds(t2i, p)[0].float().cpu().numpy() for p in clean_prompts], axis=0)

    # 3. Generate & screen all 16 fresh items (12 Visions + 4 Clean Stock Controls)
    generated = []
    for sp_it in V4_SPECS:
        code = sp_it["code"]
        cat = sp_it["category"]
        mode = sp_it.get("mode", "vision_sd")
        if mode == "pure_subtractive":
            best_im = render_pure_bauhaus_stepped_relief(512)
            best_sc = score_subtractive_quality(best_im, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
            chosen_seed = 2704
        elif mode == "pure_nested":
            best_im = render_pure_nested_scandi_quasicrystal_arch(512)
            best_sc = score_subtractive_quality(best_im, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
            chosen_seed = 2709
        elif mode == "stock":
            # Pick cleanest, most normal everyday stock candidate (lowest j12 anomaly + lowest neon_slop)
            best_im, best_sc, chosen_seed, best_obj = None, None, None, 1e9
            for sd_val in sp_it["seeds"]:
                im_c = generate_plain_stock_sd(t2i, sp_it["prompt"], seed=sd_val, steps=4)
                sc_c = score_subtractive_quality(im_c, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
                # Prefer ordinary stock: low anomaly score, low neon slop, realistic detail
                obj = sc_c["j12_pct"] + 25.0 * sc_c["neon_slop"]
                if obj < best_obj:
                    best_im, best_sc, chosen_seed, best_obj = im_c, sc_c, sd_val, obj
        else:
            best_im, best_sc, chosen_seed, best_obj = None, None, None, -1e9
            for sd_val in sp_it["seeds"]:
                im_raw = generate_subtractive_or_stereotypic_sd(
                    t2i, sp_it["prompt"], e_clut_np, e_clean_np,
                    subtract_strength=sp_it["sub"], sharpen_alpha=sp_it["alpha"],
                    low_freq_latent_blend=sp_it["lf"], seed=sd_val, steps=4,
                )
                im_c = apply_asa_visual_forensic_polish(im_raw)
                sc_c = score_subtractive_quality(im_c, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
                obj = 0.65 * sc_c["subtractive_clarity_pct"] + 0.35 * sc_c["j12_pct"] - 20.0 * sc_c["neon_slop"]
                if obj > best_obj:
                    best_im, best_sc, chosen_seed, best_obj = im_c, sc_c, sd_val, obj

        generated.append(dict(
            code=code, category=cat, title=sp_it["title"], seed=chosen_seed,
            image=best_im, metrics=best_sc,
        ))
        print(
            f"  [{code:6s} | {cat:16s}] {sp_it['title'][:36]:36s} | "
            f"Omit={best_sc['clutter_omission_pct']:5.1f}% | Clarity={best_sc['subtractive_clarity_pct']:5.1f}% | "
            f"J1+J2={best_sc['j12_pct']:5.1f}%",
            flush=True,
        )

    # 4. Deterministic Blind Shuffle into Y01–Y16!
    rng_shuf = np.random.default_rng(20261231)
    perm = rng_shuf.permutation(len(generated))
    blind_records = []
    blind_ids = []
    for idx, p_i in enumerate(perm):
        bid = f"Y{idx + 1:02d}"
        blind_ids.append(bid)
        rec = generated[int(p_i)]
        out_p = os.path.join(IMG_DIR, f"{bid}.png")
        rec["image"].save(out_p)
        blind_records.append(dict(
            blind_id=bid,
            code=rec["code"],
            category=rec["category"],
            is_vision=(rec["category"] != "STOCK_TYPE"),
            title=rec["title"],
            seed=rec["seed"],
            img_rel=f"images/{bid}.png",
            metrics=rec["metrics"],
        ))

    # 5. Compute aggregate (non-spoiler!) CLIP operator verification using `san.visionary`
    Z_all = np.stack([hj.embed(Image.open(os.path.join(IMG_DIR, f"{r['blind_id']}.png")).convert("RGB")) for r in blind_records])
    Z_vis = Z_all[[i for i, r in enumerate(blind_records) if r["is_vision"]]]
    Z_stk = Z_all[[i for i, r in enumerate(blind_records) if not r["is_vision"]]]
    sub_op = SubtractiveVisionOperator(keep_k=2, clutter_shrink=0.0).fit(Z_all, Z_clutter=Z_stk, Z_clean=Z_vis)
    st_op = StereotypicVisionOperator(main_k=2, sharpen_alpha=1.65).fit(Z_vis, Z_background=Z_stk)
    _, sub_m = sub_op.transform(Z_stk[0])
    _, st_m = st_op.transform(Z_vis[0])
    nest_op = NestedMacroInvariantOperator(macro_dims=(0, 1, 2, 3), micro_k=2, inject_scale=1.5)
    _, nest_m = nest_op.inject(Z_vis[0], Z_vis[-1])

    vis_clar = float(np.mean([r["metrics"]["subtractive_clarity_pct"] for r in blind_records if r["is_vision"]]))
    stk_clar = float(np.mean([r["metrics"]["subtractive_clarity_pct"] for r in blind_records if not r["is_vision"]]))
    vis_omit = float(np.mean([r["metrics"]["clutter_omission_pct"] for r in blind_records if r["is_vision"]]))
    stk_omit = float(np.mean([r["metrics"]["clutter_omission_pct"] for r in blind_records if not r["is_vision"]]))

    secret_payload = dict(
        stage="stage27_blind_v4_3visions_1stock",
        ratio="12 Visions (4 Subtractive + 4 Stereotypic + 4 Nested) : 4 Stock Type",
        aggregate_summary=dict(
            vision_mean_clarity_pct=round(vis_clar, 2),
            stock_mean_clarity_pct=round(stk_clar, 2),
            vision_mean_clutter_omission_pct=round(vis_omit, 2),
            stock_mean_clutter_omission_pct=round(stk_omit, 2),
            san_visionary_clip_check=dict(subtractive=sub_m, stereotypic=st_m, nested=nest_m),
        ),
        items=blind_records,
    )
    with open(os.path.join(OUT_DIR, "v4_ground_truth_secret.json"), "w", encoding="utf-8") as f:
        json.dump(secret_payload, f, indent=2)

    # 6. Render ZERO-SPOILER 4x4 Blind Contact Sheet (`Y01`–`Y16`) for visual audit!
    fig, axes = plt.subplots(4, 4, figsize=(15.2, 15.6), dpi=150)
    fig.patch.set_facecolor("#f6f4ef")
    fig.suptitle(
        "Blind Visionary Test V4 (Y01–Y16) — Shuffled 3 Visions : 1 Stock Type",
        fontsize=15.0, fontweight="bold", y=0.985, color="#1a1c20",
    )
    for idx, r in enumerate(blind_records):
        ax = axes[idx // 4, idx % 4]
        im = Image.open(os.path.join(IMG_DIR, f"{r['blind_id']}.png")).convert("RGB")
        ax.imshow(im)
        ax.set_title(r["blind_id"], fontsize=12.0, fontweight="bold", color="#1a1c20", pad=6)
        ax.set_xticks([]); ax.set_yticks([])
        for sp_side in ax.spines.values():
            sp_side.set_color("#c9c5bc")
            sp_side.set_linewidth(1.0)
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.965])
    grid_path = os.path.join(OUT_DIR, "stage27_v4_Y01_to_Y16_blind_grid.png")
    fig.savefig(grid_path, dpi=150)
    plt.close(fig)

    # 7. Build Zero-Spoiler Blind Quiz V4 HTML (CDN base will be pinned after pushing images!)
    html_path = os.path.join(OUT_DIR, "blind_visionary_v4_quiz.html")
    build_blind_v4_html(blind_ids, html_path, asset_base_cdn="")

    print(
        f"\n[DONE in {time.time() - t0:.1f}s] Visions Mean Clarity={vis_clar:.1f}% (Omit={vis_omit:.1f}%) "
        f"vs Stock Mean Clarity={stk_clar:.1f}% (Omit={stk_omit:.1f}%)",
        flush=True,
    )
    print(f"Blind grid saved to: {grid_path}", flush=True)
    print(f"Blind quiz HTML saved to: {html_path}", flush=True)

    del t2i
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
