#!/usr/bin/env python3
"""
Builds `METAPAINTER MK.II — ORGANIC PAINTERLY & NEURAL FUSION INSTRUMENT (REF. NITTA ET AL.)`

Upgrades `METAPAINTER MK.I` to eliminate pure geometric rectangles/circles completely:
  1. 6 Visually Audited Non-Geometric Organic Painterly Neural Worlds (`W1`–`W6`) mapped 1-to-1
     onto our 6 unsupervised visual graph communities (`G1`–`G6`, Q=0.466, N=156):
       - W1 (G1): Bioluminescent Ink Flora (seed 3213)
       - W2 (G2): Morandi Botanical Chiaroscuro (seed 3221)
       - W3 (G3): Turner Tempest Nocturne (seed 3231)
       - W4 (G4): Sumi-e Ink Crane in Rain (seed 3243)
       - W5 (G5): Nordic Silver Mist Fjord (seed 3251)
       - W6 (G6): Amber Cloud Archipelago (seed 3262)
  2. 3-Way Live Medium Switch:
       - `NEURAL × BRUSH` (default): Real-time cross-world neural synthesis driven by `A · HOST`
         faders + live multi-bristle impasto / sumi-e / watercolor `B · NEST` strokes placed
         strictly inside each world's precomputed Novozhilov low-`C_fb` structural pockets!
       - `PAINTERLY PURE`: 100% procedural non-geometric organic painting physics (fBm mist/sky,
         wet watercolor blooms, wind-bent botanical stems/horizons, 3D multi-bristle oil impasto —
         ZERO rectangles or circles!)
       - `NEURAL PURE`: Pure multi-world neural morphing + live chiaroscuro/mist/peak-shift grading.
  3. Chrome-safe responsive layout (`min-width: 0` everywhere), toggleable `⏏ TOTAL STOCK`
     (restores previous state on unclick), Module III `EVOLVE DIRECTOR` directional drift dials,
     and live multi-bristle artist brush agency + CORS-clean `⬇ SAVE PNG`.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from visionary_creativity.visual_perceptual_audits import segment_visual_contexts

MK1_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage31_metapainter_mki")
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage32_metapainter_mkii")
W_DIR = os.path.join(OUT_DIR, "worlds")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(W_DIR, exist_ok=True)

with open(os.path.join(MK1_DIR, "metapainter_manifold_audit.json")) as f:
    MANIFOLD = json.load(f)
with open(os.path.join(MK1_DIR, "metapainter_graph_pots.json")) as f:
    GRAPH_POTS = json.load(f)
with open(os.path.join(MK1_DIR, "metapainter_codec_tables.json")) as f:
    CODEC_DATA = json.load(f)
with open(os.path.join(MK1_DIR, "metapainter_handmade_vector.json")) as f:
    HANDMADE = json.load(f)

# Promote visually audited winning seeds -> worlds/W1.png..W6.png & prune unused seed drafts!
WINNERS = [
    ("W1", "G1", "Bioluminescent Flora", "Luminous Tendrils · Deep Ink", 3213),
    ("W2", "G2", "Morandi Chiaroscuro", "Wild Poppies · Quiet Umber", 3221),
    ("W3", "G3", "Turner Tempest Sea", "Impasto Swells · Molten Sky", 3231),
    ("W4", "G4", "Sumi-e Ink Crane", "Wet Mulberry · Gold Rain", 3243),
    ("W5", "G5", "Nordic Silver Fjord", "Luminous Mist · Mirror Pine", 3251),
    ("W6", "G6", "Amber Cloud Coast", "Warm Cumulus · Twilight Sea", 3262),
]


def finalize_winning_worlds() -> List[Dict[str, object]]:
    worlds_meta = []
    keep_files = set()
    for wid, pot, name, sub, sd in WINNERS:
        src = os.path.join(W_DIR, f"{wid}_s{sd}.png")
        dst = os.path.join(W_DIR, f"{wid}.png")
        if os.path.exists(src):
            shutil.copy2(src, dst)
        keep_files.add(f"{wid}.png")
        im = Image.open(dst).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        im.save(dst, optimize=True)

        seg = segment_visual_contexts(im, size=128)
        p16 = np.asarray(
            Image.fromarray((seg["pocket_cost_map"] * 255).astype(np.uint8)).resize((16, 16), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        arr = np.asarray(im.resize((128, 128)), dtype=np.float32)
        mean_rgb = [int(round(v)) for v in arr.mean(axis=(0, 1))]
        hi_rgb = [int(round(v)) for v in np.percentile(arr.reshape(-1, 3), 88, axis=0)]
        lo_rgb = [int(round(v)) for v in np.percentile(arr.reshape(-1, 3), 14, axis=0)]
        worlds_meta.append(dict(
            id=wid, pot=pot, name=name, subtitle=sub, chosen_seed=sd,
            img_rel=f"worlds/{wid}.png",
            mean_rgb=mean_rgb, hi_rgb=hi_rgb, lo_rgb=lo_rgb,
            pocket_cost_16=[[round(float(x), 2) for x in row] for row in p16],
        ))
    # Prune extra candidate PNGs so repo stays lean!
    for fn in list(os.listdir(W_DIR)):
        if fn not in keep_files and fn.endswith(".png"):
            os.remove(os.path.join(W_DIR, fn))
    with open(os.path.join(OUT_DIR, "worlds_meta.json"), "w") as f:
        json.dump(worlds_meta, f, indent=2)
    return worlds_meta


MK2_PRESETS = [
    dict(
        id="M1", name="Fjord ⊃ Sumi-e Rain", sub="W5 Mist Host · W4 Wet Ink Nested",
        medium="fusion", hostW=[0.04, 0.12, 0.10, 0.08, 0.96, 0.08],
        nestW=[0.08, 0.10, 0.08, 0.95, 0.10, 0.25],
        nestAmt=0.72, mode="pocket", scale=3, visR=0.80, stock=0.05, subPeak=-0.20, handmade=0.75, seed=3201,
    ),
    dict(
        id="M2", name="Tempest ⊃ Amber Glow", sub="W3 Turner Sea · W6 Warm Impasto",
        medium="fusion", hostW=[0.05, 0.08, 0.95, 0.06, 0.10, 0.35],
        nestW=[0.18, 0.10, 0.08, 0.22, 0.08, 0.96],
        nestAmt=0.78, mode="unified", scale=3, visR=0.85, stock=0.04, subPeak=0.35, handmade=0.82, seed=3202,
    ),
    dict(
        id="M3", name="Poppies ⊃ Bioluminescence", sub="W2 Morandi Still Life · W1 Flora",
        medium="fusion", hostW=[0.15, 0.95, 0.10, 0.12, 0.15, 0.08],
        nestW=[0.95, 0.10, 0.10, 0.40, 0.05, 0.30],
        nestAmt=0.74, mode="pocket", scale=3, visR=0.82, stock=0.05, subPeak=0.25, handmade=0.78, seed=3203,
    ),
    dict(
        id="M4", name="Organic Oil Pure (No Neural)", sub="100% Procedural Multi-Bristle Landscape",
        medium="painterly", hostW=[0.10, 0.45, 0.72, 0.35, 0.85, 0.55],
        nestW=[0.20, 0.30, 0.25, 0.80, 0.20, 0.85],
        nestAmt=0.80, mode="unified", scale=3, visR=0.78, stock=0.04, subPeak=0.20, handmade=0.88, seed=3204,
    ),
    dict(
        id="M5", name="Crane ⊃ Twilight Archipelago", sub="W4 Sumi-e Host · W6 Sunset Glaze",
        medium="fusion", hostW=[0.05, 0.15, 0.12, 0.92, 0.22, 0.42],
        nestW=[0.10, 0.15, 0.20, 0.30, 0.15, 0.92],
        nestAmt=0.68, mode="pocket", scale=2, visR=0.76, stock=0.06, subPeak=-0.10, handmade=0.85, seed=3205,
    ),
    dict(
        id="M6", name="⏏ Total Stock Collapse", sub="Rank-1 Generic Beige Homogeneity",
        medium="fusion", hostW=[0.30, 0.30, 0.30, 0.30, 0.30, 0.30],
        nestW=[0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        nestAmt=0.05, mode="flat", scale=2, visR=0.02, stock=0.98, subPeak=0.00, handmade=0.02, seed=3206,
    ),
]


def render_mk2_6patches_preview(worlds_meta: List[Dict[str, object]]) -> str:
    """Renders a 2x3 visual audit preview of the 6 MK.II signature patches (showing genuine
    non-geometric Neural × Multi-Bristle Impasto fusion + 100% procedural Organic Oil Pure!)."""
    w_imgs = [np.asarray(Image.open(os.path.join(OUT_DIR, w["img_rel"])).convert("RGB").resize((512, 512)), dtype=np.float32) for w in worlds_meta]
    w_pocks = [np.array(w["pocket_cost_16"], dtype=np.float32) for w in worlds_meta]

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 10.6), dpi=150)
    fig.patch.set_facecolor("#1c1f1a")
    fig.suptitle(
        "METAPAINTER MK.II — 6 Organic Painterly & Neural Fusion Patches (Zero Geometric Bars/Circles!)",
        fontsize=13.5, fontweight="bold", y=0.978, color="#f2e8cf",
    )

    for idx, p in enumerate(MK2_PRESETS):
        rng = np.random.default_rng(p["seed"])
        W = 512
        hw = np.array(p["hostW"], dtype=np.float32); hw /= (np.sum(hw) + 1e-8)
        nw = np.array(p["nestW"], dtype=np.float32); nw /= (np.sum(nw) + 1e-8)

        if p["stock"] > 0.85:
            # Rank-1 Total Stock Collapse preview
            im = Image.new("RGB", (W, W), (218, 214, 206))
            dr = ImageDraw.Draw(im)
            step = W // 6
            for i in range(1, 6):
                dr.line([(step, i * step), (W - step, i * step)], fill=(172, 168, 160), width=2)
                dr.line([(i * step, step), (i * step, W - step)], fill=(172, 168, 160), width=2)
            for r in range(1, 5):
                for c in range(1, 5):
                    dr.rectangle([c * step + 12, r * step + 12, (c + 1) * step - 12, (r + 1) * step - 12],
                                 fill=(204, 200, 192), outline=(168, 164, 156))
        elif p["medium"] == "painterly":
            # Pure procedural multi-bristle organic twilight landscape (zero rectangles/circles!)
            yy, xx = np.mgrid[0:W, 0:W].astype(np.float32) / float(W)
            # Atmospheric fBm-like sky + water reflection
            sky = (
                (1.0 - yy)[:, :, None] * np.array([44.0, 62.0, 88.0])
                + yy[:, :, None] * np.array([228.0, 178.0, 118.0])
            )
            mist = (0.5 + 0.5 * np.sin(xx * 8.0 + 1.8 * np.cos(yy * 6.5)) * np.cos(yy * 5.0))[:, :, None]
            arr = np.clip(0.75 * sky + 0.25 * mist * np.array([242.0, 212.0, 166.0]), 0, 255)
            # Water horizon reflection below y=0.60
            hor = int(W * 0.60)
            arr[hor:, :] = arr[hor:0:-1, :][:(W - hor)] * 0.72 + np.array([18.0, 26.0, 38.0]) * 0.28
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
            dr = ImageDraw.Draw(im, "RGBA")
            # Organic distant mountain ridges
            for layer, (ybase, amp, col) in enumerate([
                (0.56, 0.14, (58, 72, 92, 165)),
                (0.60, 0.09, (36, 46, 60, 210)),
            ]):
                pts = [(0, W)]
                for x in range(0, W + 4, 4):
                    xn = x / float(W)
                    yn = ybase - amp * (0.55 * math.sin(xn * 5.2 + layer * 1.4) + 0.30 * math.cos(xn * 12.5 + layer) + 0.15 * math.sin(xn * 24.0))
                    pts.append((x, int(yn * W)))
                pts.append((W, W))
                dr.polygon(pts, fill=col)
            # Sweeping multi-bristle impasto cloud & water reflections
            for _ in range(220):
                bx = rng.uniform(0, W)
                by = rng.uniform(0, W)
                bl = rng.uniform(28, 86)
                ang = 0.18 * math.sin(by * 0.018) + rng.normal(0, 0.12)
                c_b = (242, 198, 134, 42) if by < hor else (228, 186, 126, 36)
                for br in range(-3, 4):
                    ox, oy = -math.sin(ang) * br * 1.8, math.cos(ang) * br * 1.8
                    dr.line([(bx + ox, by + oy), (bx + ox + math.cos(ang) * bl, by + oy + math.sin(ang) * bl)], fill=c_b, width=2)
        else:
            # NEURAL × BRUSH FUSION: weighted blend across our 6 real SD-Turbo organic worlds + pocket impasto!
            base = np.zeros((W, W, 3), dtype=np.float32)
            pock_map = np.zeros((16, 16), dtype=np.float32)
            for k in range(6):
                base += hw[k] * w_imgs[k]
                pock_map += hw[k] * w_pocks[k]
            # Subtle peak-shift contrast / subtractive mist veil
            im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
            im = ImageEnhance.Contrast(im).enhance(1.0 + 0.28 * p["subPeak"])
            im = ImageEnhance.Color(im).enhance(1.0 + 0.22 * p["visR"] - 0.35 * p["stock"])
            dr = ImageDraw.Draw(im, "RGBA")

            # Harmonized multi-bristle B·NEST strokes strictly inside low-C_fb structural pockets!
            nest_hi = np.sum([nw[k] * np.array(worlds_meta[k]["hi_rgb"], dtype=np.float32) for k in range(6)], axis=0)
            nest_lo = np.sum([nw[k] * np.array(worlds_meta[k]["lo_rgb"], dtype=np.float32) for k in range(6)], axis=0)
            n_strokes = int(160 * p["nestAmt"] * (0.7 + 0.3 * p["scale"] / 3.0))
            for _ in range(n_strokes):
                gx = int(rng.integers(0, 16))
                gy = int(rng.integers(0, 16))
                # Respect Novozhilov pocket_cost_16 in pocket mode!
                if p["mode"] == "pocket" and pock_map[gy, gx] > 0.56:
                    continue
                bx = (gx + rng.uniform(0.0, 1.0)) * (W / 16.0)
                by = (gy + rng.uniform(0.0, 1.0)) * (W / 16.0)
                bl = rng.uniform(22, 68) * (0.7 + 0.5 * p["handmade"])
                ang = (0.45 * math.sin(bx * 0.014 + by * 0.011)) + rng.normal(0, 0.22 * p["handmade"])
                col_rgb = nest_hi if rng.random() < 0.62 else nest_lo
                alpha_s = int(np.clip(38 + 46 * p["nestAmt"], 24, 92))
                for br in range(-2, 3):
                    ox, oy = -math.sin(ang) * br * 1.7, math.cos(ang) * br * 1.7
                    dr.line([(bx + ox, by + oy), (bx + ox + math.cos(ang) * bl, by + oy + math.sin(ang) * bl)],
                            fill=(int(col_rgb[0]), int(col_rgb[1]), int(col_rgb[2]), alpha_s), width=2)

        ax = axes[idx // 3, idx % 3]
        ax.imshow(im)
        col_t = "#ef4444" if p["id"] == "M6" else "#e8dcbe"
        ax.set_title(f"{p['name']}\n{p['sub']}", fontsize=10.0, fontweight="bold", color=col_t, pad=6)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#8a6c2e"); side.set_linewidth(1.5)

    plt.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.09, hspace=0.20)
    out_p = os.path.join(OUT_DIR, "stage32_metapainter_mkii_6patches.png")
    fig.savefig(out_p, dpi=150)
    plt.close(fig)
    shutil.copy2(out_p, os.path.join(ART_DIR, "stage32_metapainter_mkii_6patches.png"))
    return out_p


def build_mk2_html(worlds_meta: List[Dict[str, object]], asset_base_cdn: str = "") -> str:
    # Update pot subtitles in embedded graph JSON to show paired neural world cleanly!
    graph_mk2 = json.loads(json.dumps(GRAPH_POTS))
    for k, w in enumerate(worlds_meta):
        graph_mk2["pots"][k]["world_name"] = w["name"]
        graph_mk2["pots"][k]["world_sub"] = w["subtitle"]

    graph_js = json.dumps(graph_mk2, separators=(",", ":"))
    worlds_js = json.dumps(worlds_meta, separators=(",", ":"))
    codec_js = json.dumps(CODEC_DATA["tables"], separators=(",", ":"))
    bench_js = json.dumps(CODEC_DATA["benchmark"], separators=(",", ":"))
    presets_js = json.dumps(MK2_PRESETS, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>METAPAINTER MK.II — Organic Painterly &amp; Neural Fusion Instrument</title>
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
    background: radial-gradient(circle at 50% 0%, #24211c 0%, #0d0c0a 72%);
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
  .brass-plate h1 {{
    margin: 0; font-size: 17px; font-weight: 900; letter-spacing: 0.11em;
    font-family: Georgia, "Times New Roman", serif;
  }}
  .brass-plate .sub {{ font-size: 9px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; margin-top: 1px; }}

  .vu-bank {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .vu {{
    width: 132px; height: 64px; border-radius: 5px; position: relative; overflow: hidden;
    background: linear-gradient(180deg, var(--parch1) 0%, var(--parch2) 100%);
    border: 2px solid #121411; box-shadow: inset 0 3px 8px rgba(0,0,0,0.35), 0 2px 5px rgba(0,0,0,0.6);
    color: #1d1a14; padding: 3px 6px;
  }}
  .vu-title {{ font-size: 8.5px; font-weight: 900; letter-spacing: 0.05em; text-transform: uppercase; }}
  .vu-val {{ position: absolute; right: 6px; top: 3px; font-size: 10.5px; font-weight: 900; color: #164e63; }}
  .vu-arc {{
    position: absolute; left: 10px; right: 10px; bottom: 10px; height: 36px;
    border-top: 2px solid #4a402c; border-radius: 90px 90px 0 0; opacity: 0.55;
  }}
  .vu-needle {{
    position: absolute; left: 50%; bottom: 3px; width: 2px; height: 40px;
    background: #b91c1c; transform-origin: bottom center;
    transform: rotate(-45deg); transition: transform 0.22s cubic-bezier(.22,1,.36,1);
  }}
  .vu-pivot {{
    position: absolute; left: calc(50% - 4px); bottom: -2px; width: 8px; height: 8px;
    border-radius: 50%; background: #1d1a14;
  }}
  .vu-sub {{ position: absolute; left: 6px; bottom: 2px; font-size: 7.5px; color: #5b5039; font-weight: 700; }}

  .main-grid {{ display: grid; grid-template-columns: minmax(290px, 430px) minmax(0, 1fr); gap: 12px; align-items: start; }}
  @media (max-width: 960px) {{ .main-grid {{ grid-template-columns: minmax(0, 1fr); }} }}

  .canvas-bay {{
    min-width: 0;
    background: #141713; border: 2px solid #353b31; border-radius: 8px; padding: 9px;
    box-shadow: inset 0 4px 14px rgba(0,0,0,0.75);
  }}
  .med-bar {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 7px; flex-wrap: wrap; }}
  .canvas-wrap {{
    position: relative; width: 100%; aspect-ratio: 1/1; background: #1c1f1a;
    border: 2px solid #0b0c0a; cursor: crosshair; overflow: hidden;
  }}
  #paintCanvas {{ width: 100%; height: 100%; display: block; }}
  .canvas-hint {{
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 6px; font-size: 9.8px; color: var(--silk); gap: 6px; flex-wrap: wrap;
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

  .rack {{ min-width: 0; display: flex; flex-direction: column; gap: 9px; }}
  .module {{
    min-width: 0;
    background: var(--panel); border: 1px solid #383f34; border-radius: 7px; padding: 9px 10px;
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
  .pot-card {{
    min-width: 0; background: #171a15; border: 1px solid #2e342b; border-radius: 5px; padding: 6px 7px;
  }}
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
  .steer-item label {{
    display: flex; justify-content: space-between; font-size: 9.5px; font-weight: 700;
    letter-spacing: 0.04em; margin-bottom: 3px; color: var(--silk); gap: 4px;
  }}
  .ctrl-strip {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 7px; padding-top: 7px; border-top: 1px solid #2e342b; }}
  .pill-grp {{ display: inline-flex; border: 1px solid #485043; border-radius: 4px; overflow: hidden; }}
  .pill-btn {{
    background: #171a15; color: var(--silk); border: none; padding: 4px 8px;
    font-family: inherit; font-size: 9.5px; font-weight: 700; cursor: pointer;
  }}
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
  .telemetry {{
    margin-top: 7px; padding: 6px 8px; background: #131612; border: 1px solid #2b3128;
    border-radius: 4px; font-size: 9.5px; color: var(--silk); line-height: 1.45;
  }}
  select.evo-sel {{
    background: #131612; color: var(--ink); border: 1px solid #485043; border-radius: 4px;
    padding: 3px 6px; font-family: inherit; font-size: 9.5px; font-weight: 700;
  }}
</style>
</head>
<body>
<div class="cabinet">
  <div class="wood-cheek"></div>
  <div class="chassis">
    <div class="top-bar">
      <div class="brass-plate">
        <h1>METAPAINTER MK.II</h1>
        <div class="sub">Organic Painterly Physics &amp; Neural World Fusion &middot; Dual Autoseed Codec &middot; Host &sup; Guest</div>
      </div>
      <div class="vu-bank">
        <div class="vu">
          <div class="vu-title">D_eff</div>
          <div class="vu-val" id="vuDeffVal">3.1D</div>
          <div class="vu-arc"></div>
          <div class="vu-needle" id="vuDeffNeedle"></div>
          <div class="vu-pivot"></div>
          <div class="vu-sub">1D RANK-1 &mdash; 6D</div>
        </div>
        <div class="vu">
          <div class="vu-title">P(VISION)</div>
          <div class="vu-val" id="vuVisVal">84%</div>
          <div class="vu-arc"></div>
          <div class="vu-needle" id="vuVisNeedle"></div>
          <div class="vu-pivot"></div>
          <div class="vu-sub">STOCK &mdash; ESCAPE</div>
        </div>
        <div class="vu">
          <div class="vu-title">BITS/PATCH</div>
          <div class="vu-val" id="vuBptVal">2.84</div>
          <div class="vu-arc"></div>
          <div class="vu-needle" id="vuBptNeedle"></div>
          <div class="vu-pivot"></div>
          <div class="vu-sub">BAND 2.2&ndash;3.7</div>
        </div>
      </div>
    </div>

    <div class="main-grid">
      <!-- LEFT: LIVE 512x512 ORGANIC PAINTERLY + NEURAL FUSION CANVAS -->
      <div class="canvas-bay">
        <div class="med-bar">
          <span style="font-size:9.5px;font-weight:900;color:var(--brass1);">MEDIUM:</span>
          <div class="pill-grp" id="medGrp">
            <button class="pill-btn active" data-med="fusion">NEURAL &times; BRUSH</button>
            <button class="pill-btn" data-med="painterly">PAINTERLY PURE</button>
            <button class="pill-btn" data-med="neural">NEURAL PURE</button>
          </div>
          <span id="loadStat" style="font-size:9px;color:var(--green);">Loading 6 worlds...</span>
        </div>
        <div class="canvas-wrap">
          <canvas id="paintCanvas" width="512" height="512"></canvas>
        </div>
        <div class="canvas-hint">
          <span><strong>IMPASTO BRUSH:</strong> Drag on canvas to paint real multi-bristle oil/ink strokes!</span>
          <span id="seedReadout">SEED #3201</span>
        </div>
        <div class="transport">
          <button class="btn" id="btnEvolve">&#9654; EVOLVE LIVE</button>
          <button class="btn amber" id="btnSeed">&#127922; NEW SEED</button>
          <button class="btn active" id="btnBrushMode">&#9998; BRUSH: ON</button>
          <button class="btn" id="btnClearBrush">CLEAR STROKES</button>
          <button class="btn" id="btnSavePng">&#11015; SAVE PNG</button>
          <button class="btn red" id="btnEjectStock">&#9167; TOTAL STOCK</button>
        </div>
        <div class="telemetry" id="telemetryBox">Initializing METAPAINTER MK.II...</div>
      </div>

      <!-- RIGHT: SYNTHESIS RACK -->
      <div class="rack">
        <div class="module">
          <div class="mod-head">
            <span class="mod-title">I. 6 Organic Worlds &amp; Graph Communities (A &middot; HOST &sup; B &middot; NEST)</span>
            <span class="mod-badge">N={GRAPH_POTS['n_images']} images &middot; Q={GRAPH_POTS['graph_modularity_Q']:.3f} &middot; Zero Geometric Bars</span>
          </div>
          <div class="pots-grid" id="potsGrid"></div>
          <div class="ctrl-strip">
            <span style="font-size:9.5px;font-weight:900;color:var(--cyan);">B &middot; BRUSH NEST</span>
            <input type="range" class="arp nest" id="sldNestAmt" min="0" max="100" value="72" style="max-width:155px;" />
            <span id="valNestAmt" style="font-size:9.5px;width:32px;">72%</span>
            <div class="pill-grp" id="modeGrp">
              <button class="pill-btn" data-mode="flat">GLAZE</button>
              <button class="pill-btn active" data-mode="pocket">POCKET</button>
              <button class="pill-btn" data-mode="unified">FULL IMPASTO</button>
            </div>
            <div class="pill-grp" id="scaleGrp">
              <button class="pill-btn" data-scale="2">FINE</button>
              <button class="pill-btn active" data-scale="3">MED</button>
              <button class="pill-btn" data-scale="4">RICH</button>
            </div>
          </div>
        </div>

        <div class="module">
          <div class="mod-head">
            <span class="mod-title">II. Empirical Manifold &amp; Atelier Steering Bank</span>
            <span class="mod-badge">HAND-MADE! = {HANDMADE['angle_to_visionary_deg']:.1f}&deg; &middot; Dual Codec = {CODEC_DATA['benchmark']['hierarchical_6pot_kn_mean_bpt']:.2f} b/patch</span>
          </div>
          <div class="steer-grid">
            <div class="steer-item">
              <label><span>VISIONARY R (ESCAPE / CHROMA)</span><span id="valVisR">80%</span></label>
              <input type="range" class="arp host" id="sldVisR" min="0" max="100" value="80" />
            </div>
            <div class="steer-item">
              <label><span>SELL-OUT / STOCK PULL</span><span id="valStock">5%</span></label>
              <input type="range" class="arp" id="sldStock" min="0" max="100" value="5" />
            </div>
            <div class="steer-item">
              <label><span>MIST SUBTRACT &harr; CHIAROSCURO PEAK</span><span id="valSubPeak">-20%</span></label>
              <input type="range" class="arp nest" id="sldSubPeak" min="-100" max="100" value="-20" />
            </div>
            <div class="steer-item">
              <label><span style="color:var(--green);">HAND-MADE! (BRISTLE &amp; TOOTH)</span><span id="valHandmade">75%</span></label>
              <input type="range" class="arp live" id="sldHandmade" min="0" max="100" value="75" />
            </div>
          </div>
        </div>

        <div class="module">
          <div class="mod-head">
            <span class="mod-title">III. Evolve Director (Steer Which Way &#9654; EVOLVE LIVE Moves!)</span>
            <span class="mod-badge">Center = Hold &middot; Left/Right = Continuous Vector Drift</span>
          </div>
          <div class="steer-grid">
            <div class="steer-item">
              <label><span>DRIFT: STOCK &larr;&rarr; VISIONARY</span><span id="valEvoVis">+30%</span></label>
              <input type="range" class="arp host" id="sldEvoVis" min="-100" max="100" value="30" />
            </div>
            <div class="steer-item">
              <label><span>DRIFT: MIST &larr;&rarr; IMPASTO PEAK</span><span id="valEvoSub">+20%</span></label>
              <input type="range" class="arp nest" id="sldEvoSub" min="-100" max="100" value="20" />
            </div>
            <div class="steer-item">
              <label><span style="color:var(--green);">DRIFT: SMOOTH &larr;&rarr; HAND-MADE</span><span id="valEvoHm">+25%</span></label>
              <input type="range" class="arp live" id="sldEvoHm" min="-100" max="100" value="25" />
            </div>
            <div class="steer-item">
              <label><span>EVOLVE SPEED</span><span id="valEvoSpd">1.0&times;</span></label>
              <input type="range" class="arp" id="sldEvoSpd" min="2" max="30" value="10" />
            </div>
          </div>
          <div class="ctrl-strip">
            <span style="font-size:9.5px;font-weight:900;color:var(--amber);">WORLD TARGET:</span>
            <select class="evo-sel" id="selEvoTarget">
              <option value="orbit" selected>Auto-Orbit W1&rarr;W6 Worlds</option>
              <option value="hold">Hold Current Worlds</option>
              <option value="0">Morph &rarr; W1 Bioluminescent Flora</option>
              <option value="1">Morph &rarr; W2 Morandi Chiaroscuro</option>
              <option value="2">Morph &rarr; W3 Turner Tempest Sea</option>
              <option value="3">Morph &rarr; W4 Sumi-e Ink Crane</option>
              <option value="4">Morph &rarr; W5 Nordic Silver Fjord</option>
              <option value="5">Morph &rarr; W6 Amber Cloud Coast</option>
            </select>
            <div class="pill-grp" id="mutGrp">
              <button class="pill-btn active" data-mut="smooth">SMOOTH</button>
              <button class="pill-btn" data-mut="gentle">MUTATE</button>
              <button class="pill-btn" data-mut="warp11">WARP-11</button>
            </div>
          </div>
        </div>

        <div class="module">
          <div class="mod-head">
            <span class="mod-title">IV. Organic Signature Patch Bank</span>
            <span class="mod-badge">Unified Neural Worlds + Multi-Bristle Oil/Ink (Zero Clipart)</span>
          </div>
          <div class="presets-grid" id="presetsGrid"></div>
        </div>
      </div>
    </div>
  </div>
  <div class="wood-cheek"></div>
</div>

<script>
function bootMetapainterMK2() {{
try {{
  const ASSET_BASE = (location.hostname.includes('htmlpreview') || location.protocol === 'https:')
    ? {json.dumps(asset_base_cdn)}
    : '';
  const GRAPH = {graph_js};
  const WORLDS = {worlds_js};
  const CODEC = {codec_js};
  const BENCH = {bench_js};
  const PRESETS = {presets_js};

  const state = {{
    medium: PRESETS[0].medium,
    hostW: [...PRESETS[0].hostW],
    nestW: [...PRESETS[0].nestW],
    nestAmt: PRESETS[0].nestAmt,
    mode: PRESETS[0].mode,
    scale: PRESETS[0].scale,
    visR: PRESETS[0].visR,
    stock: PRESETS[0].stock,
    subPeak: PRESETS[0].subPeak,
    handmade: PRESETS[0].handmade,
    seed: PRESETS[0].seed,
    activePreset: 0,
    prevNonStock: null,
    totalStockOn: false,
    evolving: false,
    phase: 0,
    evoTick: 0,
    evoVis: 0.30,
    evoSub: 0.20,
    evoHm: 0.25,
    evoSpeed: 1.0,
    evoTarget: "orbit",
    evoMut: "smooth",
    brushEnabled: true,
    userStrokes: [],
  }};

  // Preload 6 neural worlds cleanly with CORS for SAVE PNG!
  const worldImgs = new Array(6).fill(null);
  let loadedCount = 0;
  WORLDS.forEach((w, k) => {{
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {{
      worldImgs[k] = img;
      loadedCount++;
      document.getElementById("loadStat").textContent = loadedCount === 6 ? "6/6 Neural Worlds Ready" : `Loaded ${{loadedCount}}/6 worlds...`;
      renderCanvas();
    }};
    img.onerror = () => {{
      document.getElementById("loadStat").textContent = "Offline — Painterly Engine Active";
    }};
    img.src = ASSET_BASE + w.img_rel;
  }});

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
    let wsum = weights.reduce((a, b) => a + Math.max(0, b), 0);
    const w = wsum > 1e-8 ? weights.map(v => Math.max(0, v) / wsum) : weights.map(() => 1 / weights.length);

    const pkU = new Float64Array(A);
    const pkB = Array.from({{length: A}}, () => new Float64Array(A));
    for (let k = 0; k < w.length; k++) {{
      if (w[k] <= 1e-6) continue;
      const cu = CODEC.communities[k].uni, cb = CODEC.communities[k].bi;
      for (let i = 0; i < A; i++) {{
        pkU[i] += w[k] * cu[i];
        for (let j = 0; j < A; j++) pkB[i][j] += w[k] * cb[i][j];
      }}
    }}

    const temp = Math.max(0.16, 0.36 + 0.34 * visR - 0.30 * stock);
    const locU = new Float64Array(A).fill(0.35);
    const locB = Array.from({{length: A}}, () => new Float64Array(A).fill(0.35));
    const seq = [];
    let ll = Math.log2(w.length);
    const feats = [];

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
      seq.push(tok);
      ll += -Math.log2(Math.max(1e-9, pTrue[tok]));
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
    return {{ seq, bpt: ll / 64, dEff }};
  }}

  const canvas = document.getElementById("paintCanvas");
  const ctx = canvas.getContext("2d");
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const normW = arr => {{
    const s = arr.reduce((a, b) => a + Math.max(0, b), 0);
    return s > 1e-8 ? arr.map(v => Math.max(0, v) / s) : arr.map(() => 1 / arr.length);
  }};
  const blendRGB = (weights, key) => {{
    const out = [0, 0, 0];
    for (let k = 0; k < 6; k++) for (let c = 0; c < 3; c++) out[c] += weights[k] * WORLDS[k][key][c];
    return out.map(v => Math.round(clamp(v, 0, 255)));
  }};
  const rgba = (c, a) => `rgba(${{c[0]}},${{c[1]}},${{c[2]}},${{clamp(a, 0, 1).toFixed(3)}})`;

  // True tapered multi-bristle impasto oil / wet ink curved brushstroke (zero blunt square ends!)
  function paintBristleStroke(x0, y0, len, ang, curv, width, col, alpha, bristles, dryTooth, rng) {{
    ctx.lineCap = "round";
    for (let b = 0; b < bristles; b++) {{
      const f = (b / Math.max(1, bristles - 1)) - 0.5;
      const taper = 1.0 - 1.65 * Math.abs(f); // feathered outer bristles!
      const lenB = len * (0.72 + 0.36 * (1.0 - Math.abs(f)) + (rng() - 0.5) * 0.22);
      const startOff = (rng() - 0.5) * len * 0.14;
      const sx = x0 + Math.cos(ang) * startOff, sy = y0 + Math.sin(ang) * startOff;
      const mx = sx + Math.cos(ang) * lenB * 0.5 - Math.sin(ang) * curv;
      const my = sy + Math.sin(ang) * lenB * 0.5 + Math.cos(ang) * curv;
      const ex = sx + Math.cos(ang) * lenB;
      const ey = sy + Math.sin(ang) * lenB;
      const off = f * width;
      const nx = -Math.sin(ang) * off, ny = Math.cos(ang) * off;
      const shade = 1.0 + f * 0.24;
      const bc = col.map(v => Math.round(clamp(v * shade, 0, 255)));
      const aB = alpha * Math.max(0.15, taper) * (1.0 - dryTooth * 0.40 * rng());
      ctx.strokeStyle = rgba(bc, aB);
      ctx.lineWidth = Math.max(0.7, (width / bristles) * (1.15 - 0.35 * dryTooth));
      ctx.beginPath();
      ctx.moveTo(sx + nx, sy + ny);
      ctx.quadraticCurveTo(mx + nx * 1.15, my + ny * 1.15, ex + nx * (1.0 + 0.28 * dryTooth), ey + ny * (1.0 + 0.28 * dryTooth));
      ctx.stroke();
    }}
  }}

  // Pure organic non-geometric painterly landscape & botanical engine (ZERO rectangles/circles!)
  function renderOrganicPainterlyBase(hw, rng, decH) {{
    const W = canvas.width, H = canvas.height;
    const hiC = blendRGB(hw, "hi_rgb");
    const midC = blendRGB(hw, "mean_rgb");
    const loC = blendRGB(hw, "lo_rgb");

    // 1. Atmospheric twilight/mist sky & reflection wash
    const g = ctx.createLinearGradient(0, 0, W * 0.25, H);
    g.addColorStop(0.0, rgba(loC, 1));
    g.addColorStop(0.46, rgba(hiC, 1));
    g.addColorStop(0.62, rgba(midC, 1));
    g.addColorStop(1.0, rgba(loC.map(v => Math.round(v * 0.78)), 1));
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);

    // 2. Wet-on-wet watercolor / atmospheric cloud blooms (soft radial translucent washes)
    const nBlooms = Math.round(28 + 36 * state.visR);
    for (let i = 0; i < nBlooms; i++) {{
      const bx = rng() * W + Math.sin(state.phase * 0.4 + i) * 16;
      const by = rng() * H * 0.75;
      const br = 45 + rng() * 125;
      const col = i % 2 === 0 ? hiC : midC;
      const rg = ctx.createRadialGradient(bx, by, 4, bx, by, br);
      rg.addColorStop(0, rgba(col, 0.22 + 0.14 * state.visR));
      rg.addColorStop(1, rgba(col, 0));
      ctx.fillStyle = rg;
      ctx.beginPath(); ctx.arc(bx, by, br, 0, Math.PI * 2); ctx.fill();
    }}

    // 3. Organic layered mountain/coastal silhouettes & mirror reflection (zero straight boxes!)
    const hor = H * (0.56 + 0.06 * Math.sin(state.phase * 0.25));
    for (let layer = 0; layer < 3; layer++) {{
      const baseY = hor - (2 - layer) * 28;
      const amp = 26 + (2 - layer) * 22 * (0.7 + 0.5 * state.visR);
      const col = layer === 2 ? loC : midC.map((v, c) => Math.round(0.55 * loC[c] + 0.45 * v));
      ctx.fillStyle = rgba(col, 0.42 + layer * 0.22);
      ctx.beginPath();
      ctx.moveTo(0, H);
      for (let x = 0; x <= W; x += 6) {{
        const xn = x / W;
        const tok = decH.seq[Math.floor(xn * 15) % 64];
        const y = baseY - amp * (
          0.50 * Math.sin(xn * (4.2 + layer * 1.3) + state.seed * 0.01 + layer)
          + 0.32 * Math.cos(xn * (9.5 + layer * 2.1) + (tok % 6) * 0.2)
          + 0.18 * Math.sin(xn * 21.0 + state.phase * 0.18)
        );
        ctx.lineTo(x, y);
      }}
      ctx.lineTo(W, H); ctx.closePath(); ctx.fill();
    }}

    // 4. Organic wind-bent botanical / reed branches rising from foreground edge
    const nStems = Math.round(5 + 10 * (hw[1] + hw[3] + 0.3 * state.visR));
    for (let s = 0; s < nStems; s++) {{
      let sx = W * (0.06 + 0.88 * rng());
      let sy = H + 8;
      let ang = -Math.PI / 2 + (rng() - 0.5) * 0.42 + 0.15 * Math.sin(state.phase * 0.6 + s);
      let segLen = 28 + rng() * 30;
      let lw = 3.5 + rng() * 3.5;
      for (let step = 0; step < 7; step++) {{
        const nx = sx + Math.cos(ang) * segLen;
        const ny = sy + Math.sin(ang) * segLen;
        ctx.strokeStyle = rgba(loC, 0.68 - step * 0.06);
        ctx.lineWidth = Math.max(0.8, lw);
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(nx, ny); ctx.stroke();
        // Delicate blossom/leaf dab on upper twigs
        if (step >= 3 && rng() < 0.65) {{
          paintBristleStroke(nx, ny, 14 + rng() * 14, ang + (rng() - 0.5) * 1.1, (rng() - 0.5) * 8, 7, hiC, 0.45, 5, state.handmade, rng);
        }}
        sx = nx; sy = ny;
        ang += (rng() - 0.46) * (0.28 + 0.18 * state.handmade);
        segLen *= 0.84; lw *= 0.78;
      }}
    }}

    // 5. Shimmering water reflection strokes below horizon
    for (let i = 0; i < 85; i++) {{
      const rx = rng() * W, ry = hor + rng() * (H - hor);
      paintBristleStroke(rx, ry, 28 + rng() * 68, (rng() - 0.5) * 0.08, (rng() - 0.5) * 4, 4 + rng() * 5, i % 3 === 0 ? hiC : midC, 0.24, 5, state.handmade, rng);
    }}
  }}

  function setNeedle(id, frac) {{
    const deg = -48 + clamp(frac, 0, 1) * 96;
    document.getElementById(id).style.transform = `rotate(${{deg.toFixed(1)}}deg)`;
  }}

  function renderCanvas() {{
    const W = canvas.width, H = canvas.height;
    const decH = decodeDualCodec(state.hostW, state.visR, state.stock, state.seed);
    const decN = decodeDualCodec(state.nestW, state.visR, state.stock, state.seed + 77);
    const rng = mulberry32(state.seed + 19);
    const hw = normW(state.hostW);
    const nw = normW(state.nestW);

    // Rank-1 Total Stock Collapse!
    if (state.stock > 0.85) {{
      ctx.fillStyle = "#dad6ce"; ctx.fillRect(0, 0, W, H);
      const step = W / 6;
      ctx.strokeStyle = "rgba(160,156,148,0.65)"; ctx.lineWidth = 2;
      for (let i = 1; i < 6; i++) {{
        ctx.beginPath(); ctx.moveTo(step, i * step); ctx.lineTo(W - step, i * step); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(i * step, step); ctx.lineTo(i * step, W - step); ctx.stroke();
      }}
      ctx.fillStyle = "rgba(202,198,190,0.85)";
      for (let r = 1; r < 5; r++) for (let c = 1; c < 5; c++) ctx.fillRect(c * step + 10, r * step + 10, step - 20, step - 20);
      updateMeters(decH, true);
      return;
    }}

    // 1. RENDER A · HOST BASE MEDIUM (Neural Worlds Fusion OR Pure Organic Painterly!)
    const useNeural = (state.medium !== "painterly") && (loadedCount > 0);
    if (useNeural) {{
      ctx.save();
      // Live atmospheric contrast / saturation / warm-cool filter from steering dials!
      const satPct = Math.round(clamp(70 + 75 * state.visR - 55 * state.stock, 25, 175));
      const conPct = Math.round(clamp(100 + 34 * state.subPeak, 72, 145));
      const briPct = Math.round(clamp(100 - 10 * state.subPeak + 8 * hw[4], 80, 118));
      ctx.filter = `saturate(${{satPct}}%) contrast(${{conPct}}%) brightness(${{briPct}}%)`;
      ctx.fillStyle = "#181a17"; ctx.fillRect(0, 0, W, H);

      // Composite all active neural worlds seamlessly (subtle slow breath pan when Evolving!)
      const panX = Math.sin(state.phase * 0.45) * 10 * state.visR;
      const panY = Math.cos(state.phase * 0.35) * 8 * state.visR;
      const zoom = 1.04 + 0.03 * Math.sin(state.phase * 0.3);
      let drawnAny = false;
      // Sort worlds by weight descending so dominant Host sets ground, secondary glazes cleanly over it!
      const order = [0, 1, 2, 3, 4, 5].sort((a, b) => hw[b] - hw[a]);
      for (const k of order) {{
        if (!worldImgs[k] || hw[k] < 0.025) continue;
        ctx.globalAlpha = drawnAny ? clamp(hw[k] * 1.15, 0.04, 0.85) : 1.0;
        ctx.globalCompositeOperation = drawnAny ? (k === 0 || k === 5 ? "screen" : "source-over") : "source-over";
        if (ctx.globalCompositeOperation === "screen") ctx.globalAlpha *= 0.52;
        const dw = W * zoom, dh = H * zoom;
        const dx = (W - dw) / 2 + panX * (k % 2 === 0 ? 1 : -1);
        const dy = (H - dh) / 2 + panY * (k % 3 === 0 ? 1 : -1);
        ctx.drawImage(worldImgs[k], dx, dy, dw, dh);
        drawnAny = true;
      }}
      ctx.restore();

      // Subtractive atmospheric mist veil when SUBTRACT dial is pushed negative!
      if (state.subPeak < -0.15) {{
        const mistA = (-state.subPeak - 0.15) * 0.42;
        const mg = ctx.createRadialGradient(W * 0.5, H * 0.45, W * 0.12, W * 0.5, H * 0.5, W * 0.72);
        mg.addColorStop(0, `rgba(240,236,226,${{(mistA * 0.35).toFixed(3)}})`);
        mg.addColorStop(1, `rgba(235,230,220,${{mistA.toFixed(3)}})`);
        ctx.fillStyle = mg; ctx.fillRect(0, 0, W, H);
      }}
    }} else {{
      renderOrganicPainterlyBase(hw, rng, decH);
    }}

    // 2. RENDER B · NEST ORGANIC MULTI-BRISTLE IMPASTO / WET INK INSIDE NOVOZHILOV STRUCTURAL POCKETS!
    if (state.medium !== "neural" && state.nestAmt > 0.04) {{
      // Compute blended 16x16 Novozhilov pocket feedback-cost map of active Host worlds!
      const pock16 = Array.from({{length: 16}}, () => new Float32Array(16));
      for (let k = 0; k < 6; k++) {{
        const pk = WORLDS[k].pocket_cost_16;
        for (let r = 0; r < 16; r++) for (let c = 0; c < 16; c++) pock16[r][c] += hw[k] * pk[r][c];
      }}
      const nestHi = blendRGB(nw, "hi_rgb");
      const nestMid = blendRGB(nw, "mean_rgb");
      const nestLo = blendRGB(nw, "lo_rgb");

      const nStrokes = Math.round((state.mode === "flat" ? 75 : 165) * state.nestAmt * (0.65 + 0.35 * (state.scale / 3)));
      const bristles = Math.round(5 + 9 * state.handmade);
      for (let i = 0; i < nStrokes; i++) {{
        const tok = decN.seq[i % 64];
        const gx = Math.floor(rng() * 16), gy = Math.floor(rng() * 16);
        const cfb = pock16[gy][gx];
        // Respect Novozhilov structural pockets in POCKET mode (skip high-salience subject core!)
        if (state.mode === "pocket" && cfb > 0.54) continue;
        const bx = (gx + rng()) * (W / 16);
        const by = (gy + rng()) * (H / 16);
        // Smooth curl flow field modulated by Dual Codec orientation + phase!
        const ob = Math.floor(tok / 6);
        const baseAng = ob === 2 ? Math.PI * 0.48 : (ob === 1 ? 0.05 : 0.42 * Math.sin(bx * 0.012 + by * 0.011 + state.phase * 0.4));
        const ang = baseAng + (rng() - 0.5) * (0.35 + 0.45 * state.handmade);
        const len = (24 + rng() * 54) * (0.7 + 0.5 * state.visR) * (state.scale === 2 ? 0.72 : (state.scale === 4 ? 1.25 : 1.0));
        const curv = (rng() - 0.5) * (14 + 26 * state.handmade);
        const width = (5 + rng() * 10) * (0.65 + 0.55 * state.handmade);
        const col = (i % 5 === 0) ? nestLo : ((i % 2 === 0) ? nestHi : nestMid);
        const aBase = state.mode === "flat" ? 0.14 : (state.mode === "pocket" ? 0.26 : 0.32);
        ctx.save();
        if (useNeural && i % 2 === 0) ctx.globalCompositeOperation = "soft-light";
        paintBristleStroke(bx, by, len, ang, curv, width, col, aBase * state.nestAmt, bristles, state.handmade, rng);
        ctx.restore();
      }}
    }}

    // 3. USER LIVE MULTI-BRISTLE IMPASTO BRUSH STROKES (plus reactive pocket blossoms!)
    if (state.userStrokes.length > 0) {{
      const brushCol = blendRGB(nw, "hi_rgb");
      const accentCol = blendRGB(hw, "lo_rgb");
      for (const st of state.userStrokes) {{
        for (let k = 1; k < st.pts.length; k++) {{
          const p0 = st.pts[k - 1], p1 = st.pts[k];
          const dx = p1.x - p0.x, dy = p1.y - p0.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 1.5) continue;
          const ang = Math.atan2(dy, dx);
          paintBristleStroke(p0.x, p0.y, Math.max(10, dist * 1.3), ang, (rng() - 0.5) * 6, 11 + 8 * state.handmade, brushCol, 0.72, 9, state.handmade, rng);
          if (k % 3 === 0 && state.nestAmt > 0.15) {{
            paintBristleStroke(p1.x + (rng() - 0.5) * 24, p1.y + (rng() - 0.5) * 24, 18 + rng() * 22, ang + 0.5, 8, 6, accentCol, 0.36 * state.nestAmt, 5, state.handmade, rng);
          }}
        }}
      }}
    }}

    // Subtle archival canvas tooth overlay from HAND-MADE!
    if (state.handmade > 0.10) {{
      ctx.save();
      const nT = Math.round(180 + 700 * state.handmade);
      for (let i = 0; i < nT; i++) {{
        ctx.fillStyle = i % 2 === 0 ? `rgba(255,250,240,${{(0.03 * state.handmade).toFixed(3)}})` : `rgba(15,12,8,${{(0.03 * state.handmade).toFixed(3)}})`;
        ctx.fillRect(rng() * W, rng() * H, 2 + rng() * 8, 1);
      }}
      ctx.restore();
    }}

    updateMeters(decH, false);
  }}

  function updateMeters(decH, isStockCollapse) {{
    const dEff = isStockCollapse ? 1.00 : decH.dEff;
    const bpt = isStockCollapse ? 0.90 : decH.bpt;
    const pVis = isStockCollapse ? 4 : Math.round(
      clamp(100 * (0.46 * state.visR + 0.22 * (1 - state.stock) + 0.18 * state.nestAmt + 0.14 * Math.min(1, dEff / 4.0)), 5, 99)
    );
    document.getElementById("vuDeffVal").textContent = `${{dEff.toFixed(2)}}D`;
    document.getElementById("vuVisVal").textContent = `${{pVis}}%`;
    document.getElementById("vuBptVal").textContent = `${{bpt.toFixed(2)}}`;
    setNeedle("vuDeffNeedle", (dEff - 1.0) / 4.5);
    setNeedle("vuVisNeedle", pVis / 100);
    setNeedle("vuBptNeedle", (bpt - 0.5) / 4.2);

    const inBand = bpt >= BENCH.human_art_p10_bpt && bpt <= BENCH.human_art_p90_bpt;
    const regime = bpt < 1.5 ? "RANK-1 COLLAPSE (STOCK)" : (inBand ? "SWEET SPOT (EMPIRICAL ART BAND)" : (bpt > 4.1 ? "INCOMPRESSIBLE SLOP" : "HIGH-RESTRAINT"));
    document.getElementById("seedReadout").textContent = `SEED #${{state.seed}}`;
    document.getElementById("telemetryBox").innerHTML =
      `<strong>MDL:</strong> ${{regime}} &middot; <strong>Codec:</strong> ${{bpt.toFixed(2)}} b/patch &middot; ` +
      `<strong>Medium:</strong> ${{state.medium.toUpperCase()}} &middot; <strong>Nest:</strong> ${{state.mode.toUpperCase()}}`;
  }}

  // Populate 6 paired A/B Organic World + Graph Community faders
  const potsGrid = document.getElementById("potsGrid");
  GRAPH.pots.forEach((p, idx) => {{
    const card = document.createElement("div");
    card.className = "pot-card";
    card.innerHTML = `
      <div class="pot-hdr"><span class="pot-id">${{WORLDS[idx].id}} &middot; ${{p.pot_id}}</span><span class="pot-meta">${{p.vision_share_pct}}% vis</span></div>
      <div class="pot-name">${{WORLDS[idx].name}}</div>
      <div class="pot-sub">${{WORLDS[idx].subtitle}}</div>
      <div class="fader-row">
        <span class="fader-lbl host">A&middot;HOST</span>
        <input type="range" class="arp host" id="hPot${{idx}}" min="0" max="100" value="${{Math.round(state.hostW[idx]*100)}}" />
        <span class="fader-val" id="hVal${{idx}}">${{Math.round(state.hostW[idx]*100)}}%</span>
      </div>
      <div class="fader-row">
        <span class="fader-lbl nest">B&middot;NEST</span>
        <input type="range" class="arp nest" id="nPot${{idx}}" min="0" max="100" value="${{Math.round(state.nestW[idx]*100)}}" />
        <span class="fader-val" id="nVal${{idx}}">${{Math.round(state.nestW[idx]*100)}}%</span>
      </div>`;
    potsGrid.appendChild(card);
    document.getElementById(`hPot${{idx}}`).addEventListener("input", e => {{
      state.hostW[idx] = e.target.value / 100;
      document.getElementById(`hVal${{idx}}`).textContent = `${{e.target.value}}%`;
      renderCanvas();
    }});
    document.getElementById(`nPot${{idx}}`).addEventListener("input", e => {{
      state.nestW[idx] = e.target.value / 100;
      document.getElementById(`nVal${{idx}}`).textContent = `${{e.target.value}}%`;
      renderCanvas();
    }});
  }});

  function syncSlidersFromState() {{
    GRAPH.pots.forEach((_, idx) => {{
      const hv = Math.round(state.hostW[idx] * 100), nv = Math.round(state.nestW[idx] * 100);
      document.getElementById(`hPot${{idx}}`).value = hv; document.getElementById(`hVal${{idx}}`).textContent = `${{hv}}%`;
      document.getElementById(`nPot${{idx}}`).value = nv; document.getElementById(`nVal${{idx}}`).textContent = `${{nv}}%`;
    }});
    const na = Math.round(state.nestAmt * 100);
    document.getElementById("sldNestAmt").value = na; document.getElementById("valNestAmt").textContent = `${{na}}%`;
    const vr = Math.round(state.visR * 100);
    document.getElementById("sldVisR").value = vr; document.getElementById("valVisR").textContent = `${{vr}}%`;
    const sk = Math.round(state.stock * 100);
    document.getElementById("sldStock").value = sk; document.getElementById("valStock").textContent = `${{sk}}%`;
    const sp = Math.round(state.subPeak * 100);
    document.getElementById("sldSubPeak").value = sp; document.getElementById("valSubPeak").textContent = `${{sp > 0 ? '+' : ''}}${{sp}}%`;
    const hm = Math.round(state.handmade * 100);
    document.getElementById("sldHandmade").value = hm; document.getElementById("valHandmade").textContent = `${{hm}}%`;
    document.querySelectorAll("#medGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.med === state.medium));
    document.querySelectorAll("#modeGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === state.mode));
    document.querySelectorAll("#scaleGrp .pill-btn").forEach(b => b.classList.toggle("active", parseInt(b.dataset.scale, 10) === state.scale));
  }}

  const btnEject = document.getElementById("btnEjectStock");
  function snapshotState() {{
    return {{
      medium: state.medium, hostW: [...state.hostW], nestW: [...state.nestW],
      nestAmt: state.nestAmt, mode: state.mode, scale: state.scale,
      visR: state.visR, stock: state.stock, subPeak: state.subPeak,
      handmade: state.handmade, seed: state.seed, activePreset: state.activePreset,
    }};
  }}
  function applySnap(s) {{
    state.medium = s.medium; state.hostW = [...s.hostW]; state.nestW = [...s.nestW];
    state.nestAmt = s.nestAmt; state.mode = s.mode; state.scale = s.scale;
    state.visR = s.visR; state.stock = s.stock; state.subPeak = s.subPeak;
    state.handmade = s.handmade; state.seed = s.seed; state.activePreset = s.activePreset;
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
      const restore = state.prevNonStock || {{ ...PRESETS[0], activePreset: 0 }};
      state.totalStockOn = false;
      applySnap(restore);
    }} else {{
      state.prevNonStock = snapshotState();
      applySnap({{ ...PRESETS[PRESETS.length - 1], activePreset: PRESETS.length - 1 }});
      state.totalStockOn = true;
    }}
    syncSlidersFromState(); updateStockUI(); renderCanvas();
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
      state.prevNonStock = snapshotState();
      syncSlidersFromState(); updateStockUI(); renderCanvas();
    }});
    presetsGrid.appendChild(btn);
  }});

  document.querySelectorAll("#medGrp .pill-btn").forEach(b => b.addEventListener("click", () => {{ state.medium = b.dataset.med; syncSlidersFromState(); renderCanvas(); }}));
  document.querySelectorAll("#modeGrp .pill-btn").forEach(b => b.addEventListener("click", () => {{ state.mode = b.dataset.mode; syncSlidersFromState(); renderCanvas(); }}));
  document.querySelectorAll("#scaleGrp .pill-btn").forEach(b => b.addEventListener("click", () => {{ state.scale = parseInt(b.dataset.scale, 10); syncSlidersFromState(); renderCanvas(); }}));

  document.getElementById("sldNestAmt").addEventListener("input", e => {{ state.nestAmt = e.target.value / 100; document.getElementById("valNestAmt").textContent = `${{e.target.value}}%`; renderCanvas(); }});
  document.getElementById("sldVisR").addEventListener("input", e => {{
    state.visR = e.target.value / 100; document.getElementById("valVisR").textContent = `${{e.target.value}}%`;
    if (state.totalStockOn && state.visR > 0.15) {{ state.stock = 0.08; state.totalStockOn = false; syncSlidersFromState(); updateStockUI(); }}
    renderCanvas();
  }});
  document.getElementById("sldStock").addEventListener("input", e => {{
    state.stock = e.target.value / 100; document.getElementById("valStock").textContent = `${{e.target.value}}%`;
    state.totalStockOn = state.stock > 0.85; updateStockUI(); renderCanvas();
  }});
  document.getElementById("sldSubPeak").addEventListener("input", e => {{ state.subPeak = e.target.value / 100; document.getElementById("valSubPeak").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; renderCanvas(); }});
  document.getElementById("sldHandmade").addEventListener("input", e => {{ state.handmade = e.target.value / 100; document.getElementById("valHandmade").textContent = `${{e.target.value}}%`; renderCanvas(); }});

  document.getElementById("sldEvoVis").addEventListener("input", e => {{ state.evoVis = e.target.value / 100; document.getElementById("valEvoVis").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; }});
  document.getElementById("sldEvoSub").addEventListener("input", e => {{ state.evoSub = e.target.value / 100; document.getElementById("valEvoSub").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; }});
  document.getElementById("sldEvoHm").addEventListener("input", e => {{ state.evoHm = e.target.value / 100; document.getElementById("valEvoHm").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; }});
  document.getElementById("sldEvoSpd").addEventListener("input", e => {{ state.evoSpeed = e.target.value / 10; document.getElementById("valEvoSpd").textContent = `${{state.evoSpeed.toFixed(1)}}×`; }});
  document.getElementById("selEvoTarget").addEventListener("change", e => {{ state.evoTarget = e.target.value; }});
  document.querySelectorAll("#mutGrp .pill-btn").forEach(b => b.addEventListener("click", () => {{
    state.evoMut = b.dataset.mut;
    document.querySelectorAll("#mutGrp .pill-btn").forEach(x => x.classList.toggle("active", x.dataset.mut === state.evoMut));
  }}));

  let animId = null;
  function animLoop() {{
    if (!state.evolving) return;
    const dt = 0.008 * state.evoSpeed;
    state.phase += 0.028 * state.evoSpeed;
    state.evoTick += 1;
    if (!state.totalStockOn) {{
      state.visR = clamp(state.visR + state.evoVis * dt * 0.42, 0.04, 1.0);
      state.stock = clamp(state.stock - state.evoVis * dt * 0.28, 0.0, 0.82);
      state.subPeak = clamp(state.subPeak + state.evoSub * dt * 0.50, -1.0, 1.0);
      state.nestAmt = clamp(state.nestAmt + state.evoSub * dt * 0.28, 0.05, 1.0);
      state.handmade = clamp(state.handmade + state.evoHm * dt * 0.42, 0.0, 1.0);

      if (state.evoTarget === "orbit") {{
        const ang = state.phase * 0.32;
        for (let k = 0; k < 6; k++) {{
          const th = 0.06 + 0.90 * Math.pow(0.5 + 0.5 * Math.cos(ang - k * Math.PI / 3), 2.2);
          const tn = 0.06 + 0.90 * Math.pow(0.5 + 0.5 * Math.cos(ang + Math.PI - k * Math.PI / 3), 2.2);
          state.hostW[k] += (th - state.hostW[k]) * dt * 1.4;
          state.nestW[k] += (tn - state.nestW[k]) * dt * 1.4;
        }}
      }} else if (state.evoTarget !== "hold") {{
        const tgt = parseInt(state.evoTarget, 10), opp = (tgt + 3) % 6;
        for (let k = 0; k < 6; k++) {{
          state.hostW[k] += (((k === tgt) ? 0.96 : 0.04) - state.hostW[k]) * dt * 1.1;
          state.nestW[k] += (((k === opp) ? 0.92 : 0.06) - state.nestW[k]) * dt * 1.1;
        }}
      }}

      const mutEvery = Math.max(24, Math.round(120 / state.evoSpeed));
      if (state.evoMut === "gentle" && state.evoTick % mutEvery === 0) {{
        state.seed = ((state.seed + 1) % 9000) + 1000;
      }} else if (state.evoMut === "warp11" && state.evoTick % mutEvery === 0) {{
        state.seed = Math.floor(1000 + Math.random() * 8999);
        const rA = Math.floor(Math.random() * 6), rB = (rA + 2 + Math.floor(Math.random() * 3)) % 6;
        state.hostW = state.hostW.map((_, k) => k === rA ? 0.95 : 0.04);
        state.nestW = state.nestW.map((_, k) => k === rB ? 0.95 : 0.06);
      }}
      if (state.evoTick % 4 === 0) syncSlidersFromState();
    }}
    renderCanvas();
    animId = requestAnimationFrame(animLoop);
  }}

  const btnEvolve = document.getElementById("btnEvolve");
  btnEvolve.addEventListener("click", () => {{
    state.evolving = !state.evolving;
    btnEvolve.classList.toggle("active", state.evolving);
    btnEvolve.innerHTML = state.evolving ? "&#9208; FREEZE" : "&#9654; EVOLVE LIVE";
    if (state.evolving) animLoop(); else if (animId) cancelAnimationFrame(animId);
  }});
  document.getElementById("btnSeed").addEventListener("click", () => {{ state.seed = Math.floor(1000 + Math.random() * 8999); renderCanvas(); }});
  const btnBrush = document.getElementById("btnBrushMode");
  btnBrush.addEventListener("click", () => {{
    state.brushEnabled = !state.brushEnabled;
    btnBrush.classList.toggle("active", state.brushEnabled);
    btnBrush.innerHTML = state.brushEnabled ? "&#9998; BRUSH: ON" : "&#9998; BRUSH: OFF";
  }});
  document.getElementById("btnClearBrush").addEventListener("click", () => {{ state.userStrokes = []; renderCanvas(); }});
  document.getElementById("btnSavePng").addEventListener("click", () => {{
    const a = document.createElement("a");
    a.download = `metapainter_mkii_seed_${{state.seed}}.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
  }});
  btnEject.addEventListener("click", toggleTotalStock);

  let drawing = false;
  function getPos(ev) {{
    const rect = canvas.getBoundingClientRect();
    const cx = (ev.touches ? ev.touches[0].clientX : ev.clientX) - rect.left;
    const cy = (ev.touches ? ev.touches[0].clientY : ev.clientY) - rect.top;
    return {{ x: (cx / rect.width) * canvas.width, y: (cy / rect.height) * canvas.height }};
  }}
  function startDraw(ev) {{ if (!state.brushEnabled) return; drawing = true; state.userStrokes.push({{ pts: [getPos(ev)] }}); renderCanvas(); }}
  function moveDraw(ev) {{ if (!drawing || !state.brushEnabled) return; ev.preventDefault(); state.userStrokes[state.userStrokes.length - 1].pts.push(getPos(ev)); renderCanvas(); }}
  function endDraw() {{ drawing = false; }}
  canvas.addEventListener("mousedown", startDraw);
  window.addEventListener("mousemove", moveDraw);
  window.addEventListener("mouseup", endDraw);
  canvas.addEventListener("touchstart", startDraw, {{passive: false}});
  canvas.addEventListener("touchmove", moveDraw, {{passive: false}});
  window.addEventListener("touchend", endDraw);

  syncSlidersFromState();
  updateStockUI();
  renderCanvas();
}} catch (err) {{
  const tb = document.getElementById("telemetryBox");
  if (tb) tb.textContent = "INIT ERROR: " + (err && err.message ? err.message : String(err));
}}
}}
if (document.readyState === "loading") {{
  document.addEventListener("DOMContentLoaded", bootMetapainterMK2);
}} else {{
  bootMetapainterMK2();
}}
</script>
</body>
</html>
"""
    out_p = os.path.join(OUT_DIR, "metapainter_mkii_instrument.html")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(html)
    return out_p


def main():
    t0 = time.time()
    print("=== STAGE 32B: BUILDING METAPAINTER MK.II (ORGANIC PAINTERLY + NEURAL WORLD FUSION) ===", flush=True)
    worlds_meta = finalize_winning_worlds()
    prev_p = render_mk2_6patches_preview(worlds_meta)
    html_p = build_mk2_html(worlds_meta, asset_base_cdn="")
    print(f"  Finalized 6 worlds -> {W_DIR}", flush=True)
    print(f"  Rendered 6-patch organic preview -> {prev_p}", flush=True)
    print(f"  Built METAPAINTER MK.II HTML -> {html_p} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
