"""Stage 30: Blind Visionary Test V5 — All 4 Visionary Vectors at Bold Beyond-Horizon `R = 2.6–3.3`
(`Z01`–`Z16`, Exact 3 Visions : 1 Stock Ratio, Zero Spoilers).

Directly implements the two Stage 29 breakthroughs:
  1. Norm-Preserving Anti-Stock Spherical Extrapolation (`R = 2.6–3.3` fleeing `e_stock`),
  2. True Unified-Medium Latent Context-Split IAD inside SD-Turbo's 4-step UNet denoising loop
     (zero pasted stickers; verified by `audit_cross_style_coherence` & `audit_band_continuity_seam`).

Exact 3 : 1 Composition (16 completely fresh, unseen 512x512 artworks shuffled blindly as `Z01`–`Z16`):
  - 3 x EXPANSIVE  (Beyond-Horizon Road-Less-Travelled leap, R = 2.9–3.1)
  - 3 x SUBTRACTIVE (Bold Bauhaus / Scandi Anti-Stock Reduction, R = 2.8–2.9 + 1 Zero-NN Constructivist print)
  - 3 x STEREOTYPIC (Long-R Archetypal Peak-Shift Distillation, R = 2.9–3.0)
  - 3 x NESTED      (True Unified-Medium Latent Context-Split IAD, R = 2.8–2.9, zero pasted stickers)
  - 4 x STOCK_TYPE  (Clean, ordinary, unsteered everyday commercial stock photos, R = 0.0)
"""
from __future__ import annotations

import gc
import json
import math
import os
import shutil
import sys
import time
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw
import torch
from diffusers import AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (REPO_ROOT, SH_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.visionary_caller import VisionaryCaller
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage18_shannon_series_v3 import HighDSemanticBulgeJudge
from visionary_creativity.run_stage25_subtractive_and_stereotypic_visions import (
    encode_prompt_embeds,
    score_subtractive_quality,
)
from visionary_creativity.run_stage29_true_latent_iad_and_long_vector import (
    build_anti_stock_visionary_embed,
    generate_unified_latent_iad_vision,
    run_sd_turbo_denoising,
)
from visionary_creativity.visual_perceptual_audits import (
    apply_novozhilov_context_split_polish,
    audit_band_continuity_seam,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage30_blind_v5_4vectors_long_R")
IMG_DIR = os.path.join(OUT_DIR, "images")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(IMG_DIR, exist_ok=True)


def render_pure_constructivist_wedge_study(size: int = 512) -> Image.Image:
    """Fresh Pure Zero-NN Subtractive Constructivist Architectural Relief Print (NOT B01 or Y15!)."""
    ss = 2
    W = size * ss
    rng = np.random.default_rng(3003)
    # Archival warm bone lithograph paper ground
    base = np.full((W, W, 3), [241.0, 236.0, 224.0], dtype=np.float32)
    base += rng.normal(0.0, 1.9, size=(W, W, 1)).astype(np.float32)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(im)

    # Large calm muted ochre semicircular acoustic vault on upper right
    dr.pieslice([int(W * 0.34), int(W * 0.10), int(W * 0.90), int(W * 0.66)], 180, 360, fill=(214, 166, 62))
    # Crisp oblique deep cobalt structural wedge anchoring left-to-bottom diagonal
    dr.polygon([
        (int(W * 0.10), int(W * 0.86)),
        (int(W * 0.44), int(W * 0.18)),
        (int(W * 0.56), int(W * 0.24)),
        (int(W * 0.28), int(W * 0.86)),
    ], fill=(24, 62, 122))
    # Bold matte obsidian counterbalance cantilever bar
    dr.polygon([
        (int(W * 0.16), int(W * 0.58)),
        (int(W * 0.86), int(W * 0.47)),
        (int(W * 0.87), int(W * 0.515)),
        (int(W * 0.17), int(W * 0.625)),
    ], fill=(26, 28, 32))
    # Single small vermilion structural fulcrum disk
    fx, fy, fr = int(W * 0.66), int(W * 0.69), int(W * 0.082)
    dr.ellipse([fx - fr, fy - fr, fx + fr, fy + fr], fill=(198, 46, 36))
    # Razor-thin vertical charcoal tension wire
    dr.rectangle([int(W * 0.656), int(W * 0.10), int(W * 0.664), int(W * 0.86)], fill=(26, 28, 32))
    return im.resize((size, size), Image.Resampling.LANCZOS)


# =============================================================================
# 16 COMPLETELY FRESH SPECS: 12 BOLD LONG-R VISIONS (4 VECTORS x 3) : 4 STOCK
# =============================================================================
V5_SPECS = [
    # --- 3 x EXPANSIVE (Beyond-Horizon Anti-Stock Leap, R = 2.9–3.1) ---
    dict(
        code="EXP_01", category="EXPANSIVE", mode="long_vector",
        title="Metaphysical Vermilion Stairway to Cobalt Void",
        host="an outdoor stone staircase next to a plaster wall, realistic photograph",
        vision="visionary Giorgio de Chirico and James Turrell metaphysical fine art painting of a stark vermilion red architectural stairway rising into an impossible luminous cobalt sky void with razor-sharp obsidian geometric shadows, museum oil and lithograph, zero photography",
        R=3.1, seeds=[3011, 3012, 3013],
    ),
    dict(
        code="EXP_02", category="EXPANSIVE", mode="long_vector",
        title="Cubist Prismatic Crystal Violin",
        host="a wooden violin resting on a dark table, realistic photograph",
        vision="visionary Lyonel Feininger and Purist Cubist fine art painting of a transparent faceted cobalt, amber, and ivory crystal violin fracturing beams of geometric prism light across stark architectural planes, museum canvas, zero photography",
        R=3.0, seeds=[3021, 3022, 3023],
    ),
    dict(
        code="EXP_03", category="EXPANSIVE", mode="long_vector",
        title="Feature-Transparent Botanical Ink Lantern",
        host="a glowing paper lantern hanging near dark leaves, realistic photograph",
        vision="visionary architectural woodcut and gold-leaf fine art illustration of a translucent X-ray botanical lantern revealing crisp geometric Fibonacci ribs and glowing amber interior chambers against deep matte charcoal paper, museum printmaking",
        R=2.9, seeds=[3031, 3032, 3033],
    ),

    # --- 3 x SUBTRACTIVE (Bold Bauhaus / Scandi Anti-Stock Reduction, R = 2.8–2.9 + Zero-NN) ---
    dict(
        code="SUB_01", category="SUBTRACTIVE", mode="long_vector",
        title="Bauhaus Monolith & Obsidian Diagonal Shadow",
        host="a plain concrete block on a white gallery floor, realistic photograph",
        vision="radical minimalist Bauhaus fine art lithograph of a single stark chalk-white architectural monolith casting one razor-sharp obsidian diagonal shadow across warm bone-ochre paper, 80 percent quiet negative space, extreme subtraction, museum print",
        R=2.9, seeds=[3041, 3042, 3043],
    ),
    dict(
        code="SUB_02", category="SUBTRACTIVE", mode="long_vector",
        title="Nordic Ink-and-Chalk Bridge Arc Woodcut",
        host="a concrete bridge arching over calm grey water, realistic photograph",
        vision="ultra-minimalist Nordic modernist woodcut print of a single soaring matte black semicircular bridge arc spanning across flat silver-bone fog and calm obsidian ink water, pure structural line and negative space, zero clutter, museum print",
        R=2.8, seeds=[3051, 3052, 3053],
    ),
    dict(
        code="SUB_03", category="SUBTRACTIVE", mode="pure_subtractive",
        title="Constructivist Cobalt Wedge Relief (Zero-NN)",
    ),

    # --- 3 x STEREOTYPIC (Long-R Archetypal Peak-Shift Distillation, R = 2.9–3.0) ---
    dict(
        code="STE_01", category="STEREOTYPIC", mode="long_vector",
        title="Suprematist Vermilion Windmill Archetype",
        host="a traditional windmill standing in an open field under clouds, realistic photograph",
        vision="bold Malevich Suprematist and Russian Constructivist fine art poster distilling a windmill to three razor-sharp geometric blades and a stark tower in vermilion red, matte obsidian black, and warm chalk paper, pure archetypal form, museum lithograph",
        R=3.0, seeds=[3061, 3062, 3063],
    ),
    dict(
        code="STE_02", category="STEREOTYPIC", mode="long_vector",
        title="Distilled Chalk-White Heron Silhouette",
        host="a white heron standing still in shallow dark water, realistic photograph",
        vision="iconic minimalist Japanese-Nordic modernist woodblock print distilling a standing heron to one razor-clean sweeping chalk-white S-curve silhouette against vast flat deep indigo-black planes and a thin gold horizon, pure peak-shift archetype",
        R=2.9, seeds=[3071, 3072, 3073],
    ),
    dict(
        code="STE_03", category="STEREOTYPIC", mode="long_vector",
        title="Cassandre Geometric Locomotive Wedge",
        host="a vintage black steam train engine on railway tracks, realistic photograph",
        vision="iconic Art Deco and A.M. Cassandre modernist fine art lithograph poster distilling a steam locomotive to bold monumental aerodynamic obsidian, crimson, and burnished silver geometric planes with crisp diagonal steam arcs, museum print",
        R=3.0, seeds=[3081, 3082, 3083],
    ),

    # --- 3 x NESTED (True Unified-Medium Latent Context-Split IAD, R = 2.8–2.9, Zero Pasted Stickers!) ---
    dict(
        code="NES_01", category="NESTED", mode="unified_latent_iad",
        title="Sailboat in Ukiyo-e Quasicrystal Sea (Unified IAD)",
        host="a single white sailboat sailing across calm dark blue ocean under wide sky",
        vstyle="Japanese Ukiyo-e and Nordic modernist woodblock print of a sharp crisp white geometric sailboat slicing cleanly across dark indigo sea, unified woodblock grain, museum print",
        pstyle="Japanese Ukiyo-e and Nordic modernist woodblock print of bold golden-ochre and deep indigo 5-fold geometric wave interference arcs filling the ocean and sky, unified print grain",
        R=2.9, seeds=[3091, 3092, 3093],
    ),
    dict(
        code="NES_02", category="NESTED", mode="unified_latent_iad",
        title="Stone Arch Under Suprematist Sun Vault (Unified IAD)",
        host="a clean pale limestone archway standing against a quiet open sky",
        vstyle="bold Bauhaus and Constructivist architectural lithograph of a crisp sculptural pale limestone archway standing straight on a dark basalt base, unified matte lithograph texture",
        pstyle="bold Bauhaus and Suprematist lithograph sky composed of luminous warm ochre sun arcs, diagonal cobalt atmospheric planes, and minimalist geometric clouds, unified lithograph texture",
        R=2.9, seeds=[3101, 3102, 3103],
    ),
    dict(
        code="NES_03", category="NESTED", mode="unified_latent_iad",
        title="Sculpted Vessel in Cubist Shadow Atelier (Unified IAD)",
        host="a minimalist ceramic vase standing on a stone pedestal in a quiet sunlit room",
        vstyle="Purist Cubist and modernist fine art studio painting of a sleek matte ivory sculptural vessel standing on a pale limestone cube with crisp directional light, unified canvas paint",
        pstyle="Purist Cubist and architectural fine art painting of stark fractured terracotta, deep obsidian charcoal, and sunlit ochre geometric shadow planes sweeping across the background atelier wall",
        R=2.8, seeds=[3111, 3112, 3113],
    ),

    # --- 4 x STOCK_TYPE (Clean Ordinary Everyday Commercial Stock Photos — Unsteered R = 0.0) ---
    dict(
        code="STK_01", category="STOCK_TYPE", mode="stock",
        title="Ordinary Potted Houseplant on Windowsill",
        prompt="ordinary everyday home interior commercial stock photograph of a healthy green potted houseplant in a plain terracotta pot sitting on a clean white windowsill, natural soft daylight, realistic stock photo",
        seeds=[3121, 3122, 3123, 3124],
    ),
    dict(
        code="STK_02", category="STOCK_TYPE", mode="stock",
        title="Stack of Folded White Cotton Towels",
        prompt="standard commercial hotel spa stock photograph of a neat stack of clean folded white and light beige cotton bath towels resting on a simple light wooden shelf, soft bright indoor lighting, realistic stock photo",
        seeds=[3131, 3132, 3133, 3134],
    ),
    dict(
        code="STK_03", category="STOCK_TYPE", mode="stock",
        title="Fresh Red Apples in Wooden Crate",
        prompt="ordinary commercial grocery food stock photograph of fresh glossy red apples piled neatly inside a simple slatted wooden farm crate on a market table, natural daylight, realistic culinary stock photo",
        seeds=[3141, 3142, 3143, 3144],
    ),
    dict(
        code="STK_04", category="STOCK_TYPE", mode="stock",
        title="Wooden Park Bench on Paved Walkway",
        prompt="standard everyday outdoor municipal commercial stock photograph of a plain wooden park bench with dark metal armrests beside green lawn and a paved footpath under daytime sky, realistic stock photo",
        seeds=[3151, 3152, 3153, 3154],
    ),
]


def build_blind_v5_html(blind_ids: List[str], out_html_path: str, asset_base_cdn: str = "") -> None:
    """Zero-spoiler Bauhaus/Scandi Blind Visionary Test V5 HTML (`Z01`–`Z16`, 4 vectors + Stock)."""
    cards_js = json.dumps([{"id": bid, "img": f"images/{bid}.png"} for bid in blind_ids])
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Blind Visionary Test V5 (4 Bold Vectors : 1 Stock)</title>
<style>
  :root {{
    --bg: #f6f4ef; --surface: #ffffff; --ink: #1a1c20; --muted: #5e646f;
    --line: #e2dfd7; --accent: #1d4e89; --vis: #1f6f50; --bud: #b87a14; --stk: #a63429;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 18px 84px; background: var(--bg); color: var(--ink);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  header {{
    border-bottom: 2px solid var(--ink); padding-bottom: 18px; margin-bottom: 24px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 14px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 0.94rem; max-width: 820px; }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  .pill {{
    font-size: 0.76rem; font-weight: 600; letter-spacing: 0.03em; text-transform: uppercase;
    padding: 4px 10px; border: 1px solid var(--line); background: var(--surface); border-radius: 3px;
  }}
  .status-box {{
    background: var(--surface); border: 1px solid var(--line); padding: 10px 14px;
    font-size: 0.88rem; min-width: 220px; text-align: right;
  }}
  .status-box strong {{ font-size: 1.05rem; color: var(--accent); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(275px, 1fr)); gap: 20px; }}
  .card {{ background: var(--surface); border: 1px solid var(--line); display: flex; flex-direction: column; }}
  .card.rated {{ border-color: var(--ink); }}
  .card-head {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 9px 12px; border-bottom: 1px solid var(--line); font-weight: 700; font-size: 0.92rem;
  }}
  .badge-val {{ font-variant-numeric: tabular-nums; color: var(--accent); }}
  .img-wrap {{ aspect-ratio: 1/1; background: #eae7df; overflow: hidden; cursor: zoom-in; }}
  .img-wrap img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .controls {{ padding: 12px; display: flex; flex-direction: column; gap: 9px; }}
  input[type="range"] {{ width: 100%; accent-color: var(--ink); cursor: pointer; }}
  .btn-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
  .tag-btn {{
    padding: 6px 4px; font-size: 0.78rem; font-weight: 700;
    border: 1px solid var(--line); background: #faf9f6; color: var(--ink); cursor: pointer; border-radius: 2px;
  }}
  .tag-btn.active-VIS {{ background: var(--vis); color: #fff; border-color: var(--vis); }}
  .tag-btn.active-BUD {{ background: var(--bud); color: #fff; border-color: var(--bud); }}
  .tag-btn.active-STOCK {{ background: var(--stk); color: #fff; border-color: var(--stk); }}
  .type-row {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 3px; }}
  .type-btn {{
    padding: 4px 1px; font-size: 0.65rem; font-weight: 600;
    border: 1px solid var(--line); background: #fff; color: var(--muted); cursor: pointer; border-radius: 2px;
  }}
  .type-btn.active {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .export-bar {{
    position: sticky; bottom: 14px; margin-top: 28px; background: var(--ink); color: #fff;
    padding: 14px 18px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
    box-shadow: 0 8px 24px rgba(0,0,0,0.16);
  }}
  .export-str {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem;
    background: #2b2f36; color: #e8eaed; padding: 8px 10px; flex: 1 1 520px;
    overflow-x: auto; white-space: nowrap; border-radius: 2px;
  }}
  .copy-btn {{
    background: #fff; color: var(--ink); border: none; padding: 9px 16px;
    font-weight: 700; font-size: 0.85rem; cursor: pointer; border-radius: 2px;
  }}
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
      <h1>Blind Visionary Test V5 &mdash; Bold Beyond-Horizon (R=2.8&ndash;3.1) &amp; Unified Latent IAD</h1>
      <p class="subtitle">
        16 completely unseen artworks shuffled blindly as <strong>Z01&ndash;Z16</strong> in an exact <strong>3 Visions : 1 Stock</strong> ratio:
        <strong>12 bold visions</strong> spanning all <strong>4 geometric vectors</strong> in <code>san.visionary</code>
        (3 Expansive, 3 Subtractive, 3 Stereotypic, 3 Unified-Medium Latent IAD Nested) + <strong>4 clean Stock controls</strong>.
        Rate Visionarity (0&ndash;100%), tag <code>[VIS]</code>/<code>[BUD]</code>/<code>[STOCK]</code>, optionally guess the vector type, and paste back the rating string!
      </p>
      <div class="pill-row">
        <span class="pill">Zero Spoilers</span>
        <span class="pill">All 4 Vectors (3 Each) + 4 Stock</span>
        <span class="pill">Long Anti-Stock R = 2.8&ndash;3.1</span>
        <span class="pill">Unified Latent IAD (Zero Stickers)</span>
      </div>
    </div>
    <div class="status-box">
      Rated: <strong id="ratedCount">0 / 16</strong><br />
      <span style="color:var(--muted);font-size:0.78rem;">Auto-saved locally</span>
    </div>
  </header>

  <main class="grid" id="cardGrid"></main>

  <div class="export-bar">
    <div class="export-str" id="exportOut">VISIONARY_V5_RATINGS: (rate cards above)</div>
    <button class="copy-btn" id="copyBtn" onclick="copyRatings()">Copy V5 Ratings</button>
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
const STORAGE_KEY = 'visionary_v5_blind_ratings_v1';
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
  if (!it.tag) it.tag = it.pct >= 65 ? 'VIS' : (it.pct <= 30 ? 'STOCK' : 'BUD');
  saveState(); render();
}}
function setTag(id, tag) {{
  const it = getItem(id);
  it.tag = tag; it.touched = true;
  if (tag === 'VIS' && it.pct < 65) it.pct = 80;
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
  return 'VISIONARY_V5_RATINGS: ' + CARDS.map(c => {{
    const it = getItem(c.id);
    const t = it.tag ? `[${{it.tag}}]` : '';
    const g = it.guess ? `(${{it.guess}})` : '';
    return `${{c.id}}:${{it.pct}}%${{t}}${{g}}`;
  }}).join(' ');
}}
function copyRatings() {{
  navigator.clipboard.writeText(buildExportString()).then(() => {{
    const btn = document.getElementById('copyBtn');
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = 'Copy V5 Ratings', 1600);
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
        <input type="range" min="0" max="100" step="5" value="${{it.pct}}" oninput="setPct('${{c.id}}', this.value)" />
        <div class="btn-row">
          <button class="tag-btn ${{it.tag==='VIS'?'active-VIS':''}}" onclick="setTag('${{c.id}}','VIS')">VIS</button>
          <button class="tag-btn ${{it.tag==='BUD'?'active-BUD':''}}" onclick="setTag('${{c.id}}','BUD')">BUD</button>
          <button class="tag-btn ${{it.tag==='STOCK'?'active-STOCK':''}}" onclick="setTag('${{c.id}}','STOCK')">STOCK</button>
        </div>
        <div class="type-row" title="Optional 5-way vector guess">
          <button class="type-btn ${{it.guess==='EXP'?'active':''}}" onclick="setGuess('${{c.id}}','EXP')">Exp</button>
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
    print(f"=== STAGE 30: BLIND VISIONARY QUIZ V5 (4 LONG-R VECTORS : 1 STOCK, Z01-Z16) on {device} ===", flush=True)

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

    stock_prompts = [
        "ordinary generic commercial stock photograph, everyday realistic DSLR snapshot, neutral plain catalog photography",
        "standard shutterstock editorial photo, ordinary everyday scene, natural realistic commercial stock photography",
        "plain realistic everyday product and nature stock photo, standard camera lighting, typical commercial photography",
        "ordinary modern interior or wildlife stock photograph, standard magazine photo, realistic everyday snapshot",
    ]
    e_stock = np.mean([encode_prompt_embeds(t2i, p)[0].float().cpu().numpy() for p in stock_prompts], axis=0)

    generated = []
    for sp_it in V5_SPECS:
        code, cat, mode = sp_it["code"], sp_it["category"], sp_it["mode"]
        if mode == "pure_subtractive":
            best_im = render_pure_constructivist_wedge_study(512)
            best_sc = score_subtractive_quality(best_im, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
            chosen_seed = 3003
            c_seam = 0.0
        elif mode == "stock":
            best_im, best_sc, chosen_seed, best_obj = None, None, None, 1e9
            for sd_val in sp_it["seeds"]:
                gen = torch.Generator(device=device).manual_seed(sd_val)
                with torch.no_grad():
                    im_c = t2i(
                        prompt=sp_it["prompt"], num_inference_steps=4, guidance_scale=0.0,
                        generator=gen, width=512, height=512,
                    ).images[0].convert("RGB")
                sc_c = score_subtractive_quality(im_c, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
                obj = sc_c["j12_pct"] + 25.0 * sc_c["neon_slop"]
                if obj < best_obj:
                    best_im, best_sc, chosen_seed, best_obj = im_c, sc_c, sd_val, obj
            c_seam = 0.0
        elif mode == "unified_latent_iad":
            best_im, best_sc, chosen_seed, best_obj, c_seam = None, None, None, -1e9, 0.0
            for sd_val in sp_it["seeds"]:
                _, im_c, met = generate_unified_latent_iad_vision(
                    t2i, sp_it["host"], sp_it["vstyle"], sp_it["pstyle"], e_stock,
                    vector_length_R=sp_it["R"], seed=sd_val, num_steps=4,
                )
                sc_c = score_subtractive_quality(im_c, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
                cs = met["coherence"]["c_seam"]
                # Favor strong J1+J2 visionary escape + crisp clarity + low boundary seam clash!
                obj = 0.55 * sc_c["j12_pct"] + 0.45 * sc_c["subtractive_clarity_pct"] - 25.0 * cs - 20.0 * sc_c["neon_slop"]
                if obj > best_obj:
                    best_im, best_sc, chosen_seed, best_obj, c_seam = im_c, sc_c, sd_val, obj, cs
        else:  # "long_vector"
            e_h = encode_prompt_embeds(t2i, sp_it["host"])[0].float().cpu().numpy()
            e_v = encode_prompt_embeds(t2i, sp_it["vision"])[0].float().cpu().numpy()
            e_cur = build_anti_stock_visionary_embed(e_h, e_v, e_stock, vector_length_R=sp_it["R"], anti_stock_push=0.88)
            pe = torch.from_numpy(e_cur).unsqueeze(0).to(device=device, dtype=t2i.unet.dtype)
            best_im, best_sc, chosen_seed, best_obj = None, None, None, -1e9
            for sd_val in sp_it["seeds"]:
                gen = torch.Generator(device=device).manual_seed(sd_val)
                z_T = torch.randn((1, 4, 64, 64), generator=gen, device=device, dtype=t2i.unet.dtype)
                im_raw = run_sd_turbo_denoising(t2i, [pe] * 4, z_T, num_steps=4)
                im_c = apply_novozhilov_context_split_polish(im_raw)
                sc_c = score_subtractive_quality(im_c, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
                bc = audit_band_continuity_seam(im_c, size=256)
                obj = 0.55 * sc_c["j12_pct"] + 0.45 * sc_c["subtractive_clarity_pct"] - 20.0 * sc_c["neon_slop"] - (6.0 if bc["cutout_flagged"] else 0.0)
                if obj > best_obj:
                    best_im, best_sc, chosen_seed, best_obj = im_c, sc_c, sd_val, obj
            c_seam = 0.0

        generated.append(dict(
            code=code, category=cat, title=sp_it["title"], seed=chosen_seed,
            R=sp_it.get("R", 0.0), c_seam=round(float(c_seam), 3),
            image=best_im, metrics=best_sc,
        ))
        print(
            f"  [{code:6s} | {cat:11s} | R={sp_it.get('R', 0.0):.1f}] {sp_it['title'][:38]:38s} | "
            f"Clarity={best_sc['subtractive_clarity_pct']:5.1f}% | J1+J2={best_sc['j12_pct']:5.1f}%",
            flush=True,
        )

    # Deterministic blind shuffle into Z01–Z16
    rng_shuf = np.random.default_rng(202612305)
    perm = rng_shuf.permutation(len(generated))
    blind_records, blind_ids = [], []
    for idx, p_i in enumerate(perm):
        bid = f"Z{idx + 1:02d}"
        blind_ids.append(bid)
        rec = generated[int(p_i)]
        rec["image"].save(os.path.join(IMG_DIR, f"{bid}.png"))
        blind_records.append(dict(
            blind_id=bid, code=rec["code"], category=rec["category"],
            is_vision=(rec["category"] != "STOCK_TYPE"),
            title=rec["title"], seed=rec["seed"], R=rec["R"], c_seam=rec["c_seam"],
            img_rel=f"images/{bid}.png", metrics=rec["metrics"],
        ))

    vis_j12 = float(np.mean([r["metrics"]["j12_pct"] for r in blind_records if r["is_vision"]]))
    stk_j12 = float(np.mean([r["metrics"]["j12_pct"] for r in blind_records if not r["is_vision"]]))
    vis_cl = float(np.mean([r["metrics"]["subtractive_clarity_pct"] for r in blind_records if r["is_vision"]]))
    stk_cl = float(np.mean([r["metrics"]["subtractive_clarity_pct"] for r in blind_records if not r["is_vision"]]))

    with open(os.path.join(OUT_DIR, "v5_ground_truth_secret.json"), "w", encoding="utf-8") as f:
        json.dump(dict(
            stage="stage30_blind_v5_4vectors_long_R",
            ratio="12 Visions (3 Expansive + 3 Subtractive + 3 Stereotypic + 3 Nested Unified-IAD) : 4 Stock",
            aggregate_summary=dict(
                vision_mean_j12_pct=round(vis_j12, 2),
                stock_mean_j12_pct=round(stk_j12, 2),
                vision_mean_clarity_pct=round(vis_cl, 2),
                stock_mean_clarity_pct=round(stk_cl, 2),
            ),
            items=blind_records,
        ), f, indent=2)

    # Zero-spoiler 4x4 blind contact sheet for mandatory visual audit!
    fig, axes = plt.subplots(4, 4, figsize=(15.2, 15.8), dpi=150)
    fig.patch.set_facecolor("#f6f4ef")
    fig.suptitle(
        "Blind Visionary Test V5 (Z01–Z16) — 4 Bold Long-R Vectors (12 Visions) : 4 Clean Stock",
        fontsize=14.5, fontweight="bold", y=0.985, color="#1a1c20",
    )
    for idx, r in enumerate(blind_records):
        ax = axes[idx // 4, idx % 4]
        im = Image.open(os.path.join(IMG_DIR, f"{r['blind_id']}.png")).convert("RGB")
        ax.imshow(im)
        ax.set_title(r["blind_id"], fontsize=12.0, fontweight="bold", color="#1a1c20", pad=5)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#c9c5bc"); side.set_linewidth(1.0)
    plt.subplots_adjust(left=0.015, right=0.985, top=0.945, bottom=0.015, wspace=0.08, hspace=0.14)
    grid_p = os.path.join(OUT_DIR, "stage30_v5_Z01_to_Z16_blind_grid.png")
    fig.savefig(grid_p, dpi=150)
    plt.close(fig)
    shutil.copy2(grid_p, os.path.join(ART_DIR, "stage30_v5_Z01_to_Z16_blind_grid.png"))

    html_p = os.path.join(OUT_DIR, "blind_visionary_v5_quiz.html")
    build_blind_v5_html(blind_ids, html_p, asset_base_cdn="")
    print(
        f"\n[DONE in {time.time() - t0:.1f}s] Visions J1+J2={vis_j12:.1f}% (Clarity={vis_cl:.1f}%) "
        f"vs Stock J1+J2={stk_j12:.1f}% (Clarity={stk_cl:.1f}%)",
        flush=True,
    )
    del t2i
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
