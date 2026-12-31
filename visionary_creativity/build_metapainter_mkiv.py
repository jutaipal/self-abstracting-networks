#!/usr/bin/env python3
"""
Builds `METAPAINTER STUDIO MK.IV` (Stage 34):
  - 60 FPS WebGL2 Ping-Pong Morphogenesis + 3D Chiaroscuro Fluid Optics + Optional Local Studio Server
  - Live User-Artwork Ingestion (`LOAD IMAGE` / `MERGE POOL`) -> Dynamic `U1..Un` paired `A·HOST / B·NEST` sliders
    with exact Dual-Visual-Codec MDL Novelty Gate (`Delta L_MDL < 0`) in BOTH Studio-Server & Offline Browser modes!
  - Real Empirical Riemannian `Sigma^-1` Orthogonal Control Projection + Working `RELAX` Dial (`0% -> 100%`)
  - 8 Higher-Order Visual Counterpoint & Live Steering Operators (`Value Invert`, `Symmetry`, `Macro/Micro`,
    `Q<->A Figure-Ground`, `Palette Rotate`, `Lock Host`, `Reseed`) wired into GLSL + Studio Backend!
  - Live Bit-Level Attribution Certificate (`mean |Delta b| = 0.30 bits`, `max 1.32%`)
  - 1-Click `HYPERTONE STUDIO` Audio-Visual Sync Bridge (`:8768` <-> `:8769`)

Also renders a 6-panel visual audit PNG (`stage34_metapainter_mkiv_operators_audit.png`) showcasing
the live counterpoint operators & user-image ingestion on real artworks!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from visionary_creativity.metapainter_studio_server import MetapainterStudioEngine

MK1_DIR = os.path.join(SCRIPT_DIR, "results", "stage31_metapainter_mki")
OUT_DIR = os.path.join(SCRIPT_DIR, "results", "stage34_metapainter_mkiv")
os.makedirs(OUT_DIR, exist_ok=True)

with open(os.path.join(MK1_DIR, "metapainter_manifold_audit.json")) as f:
    MANIFOLD = json.load(f)
with open(os.path.join(MK1_DIR, "metapainter_graph_pots.json")) as f:
    GRAPH_POTS = json.load(f)
with open(os.path.join(MK1_DIR, "metapainter_codec_tables.json")) as f:
    CODEC_DATA = json.load(f)
with open(os.path.join(MK1_DIR, "metapainter_handmade_vector.json")) as f:
    HANDMADE = json.load(f)
with open(os.path.join(OUT_DIR, "stage34_sigma_inv_calibration.json")) as f:
    SIGMA_CAL = json.load(f)
with open(os.path.join(OUT_DIR, "stage34_hierarchy_mdl_and_attribution.json")) as f:
    S34_AUDIT = json.load(f)

MK4_PRESETS = [
    dict(
        id="K1", name="Abyssal Coral ⊃ Iridescence", sub="G3 Nocturne · Coral RD + Fresnel Sheen",
        hostW=[0.12, 0.15, 0.92, 0.25, 0.08, 0.20], nestW=[0.85, 0.10, 0.15, 0.70, 0.05, 0.45],
        nestAmt=0.82, mode="pocket", visR=0.84, stock=0.04, subPeak=0.35, handmade=0.65, relax=0.20,
        chem="coral", rdF=0.037, rdK=0.060, seed=3401,
    ),
    dict(
        id="K2", name="Alabaster Veil ⊃ Gold Veins", sub="G5 Luminous Void · Kintsugi Dendrites",
        hostW=[0.04, 0.30, 0.08, 0.12, 0.95, 0.18], nestW=[0.10, 0.20, 0.12, 0.92, 0.10, 0.75],
        nestAmt=0.76, mode="pocket", visR=0.78, stock=0.04, subPeak=-0.35, handmade=0.72, relax=0.15,
        chem="veins", rdF=0.029, rdK=0.057, seed=3402,
    ),
    dict(
        id="K3", name="Molten Silk ⊃ Curl Fluid", sub="G6 Warm Prism · Domain-Warped Optics",
        hostW=[0.28, 0.15, 0.20, 0.10, 0.12, 0.95], nestW=[0.65, 0.15, 0.15, 0.25, 0.10, 0.92],
        nestAmt=0.86, mode="unified", visR=0.88, stock=0.03, subPeak=0.50, handmade=0.58, relax=0.30,
        chem="silk", rdF=0.046, rdK=0.063, seed=3403,
    ),
    dict(
        id="K4", name="Obsidian Mycelium", sub="G4 Etched Grain · Organic Labyrinth",
        hostW=[0.06, 0.45, 0.65, 0.92, 0.18, 0.08], nestW=[0.10, 0.30, 0.45, 0.95, 0.15, 0.20],
        nestAmt=0.90, mode="unified", visR=0.82, stock=0.05, subPeak=0.25, handmade=0.85, relax=0.25,
        chem="coral", rdF=0.039, rdK=0.058, seed=3404,
    ),
    dict(
        id="K5", name="Glacial Mist ⊃ Cellular Bloom", sub="G2 Asymmetric · Quiet Subsurface Glow",
        hostW=[0.05, 0.92, 0.15, 0.10, 0.68, 0.15], nestW=[0.35, 0.20, 0.10, 0.45, 0.35, 0.65],
        nestAmt=0.68, mode="pocket", visR=0.76, stock=0.04, subPeak=-0.45, handmade=0.76, relax=0.10,
        chem="cells", rdF=0.025, rdK=0.059, seed=3405,
    ),
    dict(
        id="K6", name="⏏ Total Stock Collapse", sub="Rank-1 Generic Flat Homogeneity",
        hostW=[0.30, 0.30, 0.30, 0.30, 0.30, 0.30], nestW=[0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        nestAmt=0.02, mode="flat", visR=0.02, stock=0.98, subPeak=0.00, handmade=0.02, relax=1.00,
        chem="coral", rdF=0.055, rdK=0.062, seed=3406,
    ),
]


def render_mk4_operators_audit_grid() -> str:
    """Renders a 6-panel visual audit showing MK.IV's Σ⁻¹ projection, counterpoint operators,
    and real user-artwork ingestion (`U1`) using `MetapainterStudioEngine(use_gpu=False)`."""
    eng = MetapainterStudioEngine(use_gpu=False)
    # Ingest a real Stage 30 visionary artwork as User Node U1!
    sample_img_p = os.path.join(SCRIPT_DIR, "results", "stage30_blind_v5_4vectors_long_R", "images", "Z04.png")
    with open(sample_img_p, "rb") as f:
        ing = eng.ingest_image(f.read(), filename="User_Z04.png", mode="node")

    cases = [
        ("1. Base Atelier (Σ⁻¹ RELAX=0%)", dict(hostW=[0.12, 0.15, 0.92, 0.25, 0.08, 0.20], nestW=[0.85, 0.10, 0.15, 0.70, 0.05, 0.45], nestAmt=0.82, visR=0.84, stock=0.04, subPeak=0.35, handmade=0.65, relax=0.0, seed=3401)),
        ("2. Q ↔ A Figure-Ground Dialogue", dict(hostW=[0.04, 0.30, 0.08, 0.12, 0.95, 0.18], nestW=[0.10, 0.20, 0.12, 0.92, 0.10, 0.75], nestAmt=0.86, visR=0.82, stock=0.04, subPeak=-0.20, handmade=0.72, relax=0.15, qaMode=True, seed=3402)),
        ("3. ⇄ Counter-Balance Symmetry", dict(hostW=[0.28, 0.15, 0.20, 0.10, 0.12, 0.95], nestW=[0.65, 0.15, 0.15, 0.25, 0.10, 0.92], nestAmt=0.88, visR=0.86, stock=0.03, subPeak=0.45, handmade=0.55, relax=0.20, symMode=2, seed=3403)),
        ("4. ↕ Chiaroscuro Value Invert", dict(hostW=[0.12, 0.15, 0.92, 0.25, 0.08, 0.20], nestW=[0.85, 0.10, 0.15, 0.70, 0.05, 0.45], nestAmt=0.82, visR=0.84, stock=0.04, subPeak=0.35, handmade=0.65, relax=0.15, invert=True, seed=3401)),
        ("5. ⟳ Palette +90° + 2× Micro", dict(hostW=[0.28, 0.15, 0.20, 0.10, 0.12, 0.95], nestW=[0.65, 0.15, 0.15, 0.25, 0.10, 0.92], nestAmt=0.85, visR=0.85, stock=0.04, subPeak=0.30, handmade=0.62, relax=0.20, hueRot=90.0, scaleMul=1.75, seed=3405)),
        (f"6. User Upload U1 (ΔMDL {ing['mdl_novelty']['delta_mdl_bpt']:+.2f}b)", dict(hostW=[0.05, 0.10, 0.15, 0.05, 0.10, 0.05], nestW=[0.10, 0.05, 0.10, 0.25, 0.05, 0.10], userHostW=[0.95], userNestW=[0.85], nestAmt=0.84, visR=0.82, stock=0.04, subPeak=0.15, handmade=0.70, relax=0.15, seed=3409)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.2), dpi=140)
    fig.patch.set_facecolor("#111310")
    for ax, (title, payload) in zip(axes.flat, cases):
        out = eng.synthesize(payload)
        b64 = out["image_data_url"].split(",", 1)[1]
        import base64, io
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        ax.imshow(im)
        proj = out["sigma_inv_projection"]
        ax.set_title(f"{title}\nStress {proj['stress_raw']:.2f}→{proj['stress_eff']:.2f} | {out['elapsed_ms']}ms", color="#e5e0d2", fontsize=9.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        "METAPAINTER STUDIO MK.IV — Stage 34 Visual Audit: Σ⁻¹ Projection, Counterpoint Operators & Live User Node U1",
        color="#e0be78", fontsize=12.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = os.path.join(OUT_DIR, "stage34_metapainter_mkiv_operators_audit.png")
    fig.savefig(out_p, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_p


def build_mk4_html() -> str:
    graph_js = json.dumps(GRAPH_POTS)
    codec_js = json.dumps(CODEC_DATA["tables"])
    bench_js = json.dumps(CODEC_DATA["benchmark"])
    presets_js = json.dumps(MK4_PRESETS)
    sigma_js = json.dumps(SIGMA_CAL["sigma_inv_projection"])
    attrib_js = json.dumps(S34_AUDIT["bit_attribution_and_novelty"])
    hier_js = json.dumps(dict(
        mdl_optimal_K=S34_AUDIT["hierarchy_audit"]["mdl_optimal_K"],
        mdl_optimal_bpt=S34_AUDIT["hierarchy_audit"]["mdl_optimal_bpt"],
        nested_3_to_6_bpt=S34_AUDIT["hierarchy_audit"]["nested_3_to_6_loio_bpt"],
    ))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
<meta name="theme-color" content="#1b1f1a" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="MetaPainter" />
<link rel="manifest" href="./manifest.webmanifest" />
<link rel="apple-touch-icon" href="./icon-192.png" />
<title>METAPAINTER STUDIO MK.IV — Self-Abstracted Morphogenesis, User-Style &amp; Σ⁻¹ Visual Instrument</title>
<style>
  :root {{
    --bg: #111310; --chassis: #242922; --panel: #1b1f1a;
    --brass1: #e0be78; --brass2: #9b7a38; --ink: #e5e0d2; --silk: #c6c0b0; --dim: #8a8578;
    --amber: #f59e0b; --cyan: #38bdf8; --green: #4ade80; --red: #ef4444; --violet: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 12px; background: radial-gradient(circle at 50% 0%, #20251e 0%, #0d0f0c 72%);
    color: var(--ink); font-family: "Courier New", Courier, monospace;
    display: flex; justify-content: center; overflow-x: hidden;
  }}
  .cabinet {{
    width: 100%; max-width: 1400px; display: grid; grid-template-columns: 18px minmax(0, 1fr) 18px;
    border-radius: 10px; overflow: hidden; box-shadow: 0 24px 64px rgba(0,0,0,0.88);
    border: 1px solid #3c3a32;
  }}
  .wood-cheek {{ background: repeating-linear-gradient(180deg, #4b2b14 0px, #3b200d 7px, #58341b 13px, #321a09 21px); }}
  .chassis {{ background: linear-gradient(180deg, #2b3129 0%, #1d211c 100%); padding: 12px 14px 14px; min-width: 0; }}
  .top-bar {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    border-bottom: 2px solid #3b4238; padding-bottom: 9px; margin-bottom: 11px;
  }}
  .brass-plate {{
    background: linear-gradient(135deg, #d7b670 0%, #9b7a38 50%, #e7ca88 100%);
    color: #16140f; padding: 6px 14px; border-radius: 4px; border: 1px solid #6b5322;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.45), 0 2px 6px rgba(0,0,0,0.5);
  }}
  .brass-plate h1 {{ margin: 0; font-size: 16px; letter-spacing: 0.10em; font-weight: 900; }}
  .brass-plate .sub {{ font-size: 9.5px; font-weight: 700; opacity: 0.88; margin-top: 2px; }}

  .vu-bank {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .vu {{
    width: 118px; height: 64px; background: linear-gradient(180deg, #f3e4b4 0%, #dec480 100%);
    border: 2px solid #484232; border-radius: 5px; position: relative; overflow: hidden;
    box-shadow: inset 0 0 14px rgba(170,115,20,0.42), 0 2px 6px rgba(0,0,0,0.6); color: #1f1b13;
  }}
  .vu-title {{ position: absolute; top: 3px; left: 6px; font-size: 8.5px; font-weight: 900; }}
  .vu-val {{ position: absolute; top: 3px; right: 6px; font-size: 10px; font-weight: 900; color: #7c2d12; }}
  .vu-arc {{ position: absolute; left: 12px; right: 12px; bottom: 8px; height: 32px; border-top: 2px solid #3c3424; border-radius: 50% 50% 0 0; opacity: 0.65; }}
  .vu-needle {{ position: absolute; bottom: 4px; left: 50%; width: 2px; height: 40px; background: #991b1b; transform-origin: bottom center; transform: rotate(0deg); transition: transform 0.12s ease-out; }}
  .vu-pivot {{ position: absolute; bottom: -4px; left: calc(50% - 5px); width: 10px; height: 10px; border-radius: 50%; background: #1e1b16; }}
  .vu-sub {{ position: absolute; bottom: 2px; width: 100%; text-align: center; font-size: 7px; font-weight: 700; opacity: 0.72; }}

  .main-grid {{ display: grid; grid-template-columns: minmax(320px, 470px) minmax(0, 1fr); gap: 12px; align-items: start; }}
  @media (max-width: 980px) {{ .main-grid {{ grid-template-columns: minmax(0, 1fr); }} }}

  .canvas-bay {{ min-width: 0; background: #141712; border: 2px solid #3b4238; border-radius: 7px; padding: 9px; }}
  .med-bar {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 7px; flex-wrap: wrap; }}
  .canvas-wrap {{ position: relative; width: 100%; aspect-ratio: 1 / 1; background: #0c0e0b; border: 1px solid #484f44; border-radius: 4px; overflow: hidden; }}
  #glCanvas {{ width: 100%; height: 100%; display: block; cursor: crosshair; touch-action: none; }}
  #neuralImg {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: none; pointer-events: none; }}
  .gpu-bar {{ display: flex; align-items: center; gap: 5px; margin-bottom: 7px; }}
  .gpu-bar input {{
    flex: 1 1 0; min-width: 0; background: #0e110d; color: var(--ink);
    border: 1px solid #3c4237; border-radius: 4px; padding: 4px 7px;
    font-family: inherit; font-size: 9.5px; user-select: text; -webkit-user-select: text;
  }}
  .gpu-bar button {{ padding: 4px 8px; font-size: 9px; white-space: nowrap; }}
  @media (max-width: 680px) {{
    body {{ padding: 4px 4px 18px; }}
    .cabinet {{ grid-template-columns: 6px minmax(0, 1fr) 6px; }}
    .chassis {{ padding: 7px 8px 10px; }}
    .brass-plate h1 {{ font-size: 14px; }}
    .vu {{ width: 102px; height: 56px; }}
    .steer-grid {{ grid-template-columns: minmax(0, 1fr); }}
    .presets-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  @media (pointer: coarse) {{
    input[type="range"].arp {{ height: 10px; }}
    input[type="range"].arp::-webkit-slider-thumb {{ width: 20px; height: 24px; }}
    .btn {{ padding: 8px 11px; font-size: 11px; }}
    .pill-btn {{ padding: 6px 10px; font-size: 10px; }}
    .op-btn {{ padding: 8px 6px; font-size: 10px; }}
  }}
  .canvas-hint {{ display: flex; justify-content: space-between; gap: 6px; font-size: 9px; color: var(--dim); margin-top: 5px; flex-wrap: wrap; }}

  .transport {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }}
  .btn {{
    background: linear-gradient(180deg, #3a4136, #252a23); color: var(--ink);
    border: 1px solid #596354; border-radius: 4px; padding: 5px 8px;
    font-family: inherit; font-size: 10px; font-weight: 800; cursor: pointer;
  }}
  .btn:hover {{ filter: brightness(1.14); }}
  .btn.active {{ background: linear-gradient(180deg, #166534, #14532d); border-color: var(--green); color: #fff; }}
  .btn.amber {{ background: linear-gradient(180deg, #b45309, #78350f); border-color: var(--amber); color: #fff; }}
  .btn.red {{ background: linear-gradient(180deg, #991b1b, #651212); border-color: var(--red); color: #fff; }}
  .btn.cyan {{ background: linear-gradient(180deg, #0369a1, #0c4a6e); border-color: var(--cyan); color: #fff; }}
  .btn.violet {{ background: linear-gradient(180deg, #6d28d9, #4c1d95); border-color: var(--violet); color: #fff; }}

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
  .pot-card.user-card {{ border-color: var(--violet); background: #1c1824; }}
  .pot-hdr {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 1px; gap: 4px; }}
  .pot-id {{ font-size: 10.5px; font-weight: 900; color: var(--brass1); }}
  .pot-card.user-card .pot-id {{ color: var(--violet); }}
  .pot-meta {{ font-size: 8.5px; color: var(--dim); }}
  .pot-name {{ font-size: 10px; font-weight: 700; color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .pot-sub {{ font-size: 8.3px; color: var(--dim); margin-bottom: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .swatch-bar {{ display: flex; height: 4px; border-radius: 2px; overflow: hidden; margin-bottom: 4px; }}
  .swatch-bar span {{ flex: 1; }}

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

  .op-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 5px; margin-top: 6px; }}
  @media (max-width: 680px) {{ .op-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .op-btn {{
    background: #171a15; border: 1px solid #3c4237; border-radius: 4px; padding: 5px 6px;
    color: var(--ink); font-family: inherit; font-size: 9.2px; font-weight: 800; cursor: pointer; text-align: center;
  }}
  .op-btn:hover {{ border-color: var(--brass1); }}
  .op-btn.active {{ background: #1e3a4c; border-color: var(--cyan); color: #fff; }}

  .presets-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }}
  .preset-btn {{
    min-width: 0; background: #171a15; border: 1px solid #3c4237; border-radius: 4px; padding: 6px 7px;
    color: var(--ink); font-family: inherit; text-align: left; cursor: pointer;
  }}
  .preset-btn:hover {{ border-color: var(--brass1); }}
  .preset-btn.active {{ border-color: var(--amber); background: #26231a; }}
  .preset-btn .pn {{ font-size: 10px; font-weight: 900; display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .preset-btn .ps {{ font-size: 8.3px; color: var(--dim); display: block; margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .telemetry {{ margin-top: 7px; padding: 6px 8px; background: #131612; border: 1px solid #2b3128; border-radius: 4px; font-size: 9.3px; color: var(--silk); line-height: 1.48; }}
  select.evo-sel, input.sync-url {{ background: #131612; color: var(--ink); border: 1px solid #485043; border-radius: 4px; padding: 3px 6px; font-family: inherit; font-size: 9.5px; font-weight: 700; }}

  /* Phone-First 4-Tab Mobile Console (live canvas stays visible above tabs!) */
  .mp-mob-dock {{ display: none; }}
  @media (max-width: 860px) {{
    body {{ padding: calc(6px + env(safe-area-inset-top)) 6px calc(72px + env(safe-area-inset-bottom)) !important; }}
    .wood-cheek {{ display: none; }}
    .cabinet {{ grid-template-columns: minmax(0, 1fr); border-radius: 6px; }}
    .chassis {{ padding: 8px; }}
    .top-bar {{ gap: 6px; padding-bottom: 6px; margin-bottom: 7px; }}
    .brass-plate {{ padding: 5px 9px; }}
    .brass-plate h1 {{ font-size: 13.5px; }}
    .vu {{ width: 96px; height: 52px; }}
    .canvas-wrap {{ max-width: 340px; margin: 0 auto; }}
    .canvas-hint, #attribBox {{ display: none; }}
    .steer-grid {{ grid-template-columns: minmax(0, 1fr); }}
    .presets-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    input[type="range"].arp {{ height: 10px; }}
    input[type="range"].arp::-webkit-slider-thumb {{ width: 18px; height: 24px; }}
    .btn, .op-btn, .pill-btn {{ min-height: 34px; font-size: 10.5px; }}
    .mp-mob-dock {{
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
      position: fixed; bottom: 0; left: 0; right: 0; z-index: 9999;
      padding: 6px 6px calc(8px + env(safe-area-inset-bottom));
      background: #141813; border-top: 2px solid #485042; gap: 5px;
      font-family: "Courier New", monospace;
    }}
    .mp-tab-btn {{
      background: #1e231c; color: #b6b09f; border: 1px solid #353d31; border-radius: 6px;
      padding: 8px 4px; font-family: inherit; font-size: 10px; font-weight: 900; cursor: pointer;
    }}
    .mp-tab-btn.active {{ background: #9b7a38; border-color: #e7ca88; color: #14120d; }}
    body.mp-tab-1 .rack > .module:not(:nth-child(1)) {{ display: none; }}
    body.mp-tab-2 .rack > .module:not(:nth-child(2)) {{ display: none; }}
    body.mp-tab-3 .rack > .module:not(:nth-child(3)) {{ display: none; }}
    body.mp-tab-4 .rack > .module:not(:nth-child(4)) {{ display: none; }}
  }}
</style>
</head>
<body>
<div class="cabinet">
  <div class="wood-cheek"></div>
  <div class="chassis">
    <div class="top-bar">
      <div class="brass-plate">
        <h1>METAPAINTER STUDIO MK.IV</h1>
        <div class="sub">User-Artwork MDL Ingestion &middot; &Sigma;<sup>&minus;1</sup> Manifold Lock &middot; 8 Visual Counterpoint Ops &middot; Hypertone AV-Sync</div>
      </div>
      <div class="vu-bank">
        <div class="vu"><div class="vu-title">D_eff</div><div class="vu-val" id="vuDeffVal">3.2D</div><div class="vu-arc"></div><div class="vu-needle" id="vuDeffNeedle"></div><div class="vu-pivot"></div><div class="vu-sub">1D RANK-1 &mdash; 6D</div></div>
        <div class="vu"><div class="vu-title">P(VISION)</div><div class="vu-val" id="vuVisVal">86%</div><div class="vu-arc"></div><div class="vu-needle" id="vuVisNeedle"></div><div class="vu-pivot"></div><div class="vu-sub">STOCK &mdash; ESCAPE</div></div>
        <div class="vu"><div class="vu-title">BITS/PATCH</div><div class="vu-val" id="vuBptVal">2.78</div><div class="vu-arc"></div><div class="vu-needle" id="vuBptNeedle"></div><div class="vu-pivot"></div><div class="vu-sub">BAND 2.2&ndash;3.7</div></div>
      </div>
    </div>

    <div class="main-grid">
      <div class="canvas-bay">
        <div class="med-bar">
          <span style="font-size:9.5px;font-weight:900;color:var(--brass1);">SYNTH ENGINE:</span>
          <div class="pill-grp" id="engGrp">
            <button class="pill-btn active" data-eng="webgl">GPU MORPHOGENESIS (60FPS)</button>
            <button class="pill-btn" data-eng="neural">&#9889; STUDIO SERVER</button>
          </div>
          <span id="gpuStat" style="font-size:9px;color:var(--green);">WebGL2 Ready</span>
        </div>
        <div class="gpu-bar" title="Optional: point iPhone/Android PWA at your Mac, Windows PC, or Linux GPU server">
          <span style="font-size:8.5px;font-weight:900;color:var(--dim);white-space:nowrap;">GPU HOST:</span>
          <input id="inpGpuUrl" type="url" placeholder="./api (same host) or http://192.168.x.x:8769/api" />
          <button class="btn cyan" id="btnGpuConnect">LINK</button>
        </div>
        <div class="canvas-wrap">
          <canvas id="glCanvas" width="512" height="512"></canvas>
          <img id="neuralImg" alt="Live Studio Output" />
        </div>
        <div class="canvas-hint">
          <span><strong>CATALYST BRUSH:</strong> Drag on canvas to inject living veins directly into fluid physics!</span>
          <span id="seedReadout">SEED #3401</span>
        </div>
        <div class="transport">
          <button class="btn active" id="btnEvolve">&#9208; FREEZE</button>
          <button class="btn amber" id="btnSeed">&#127922; RESEED</button>
          <button class="btn" id="btnClearRd">CLEAR VEINS</button>
          <button class="btn cyan" id="btnNeuralSnap">&#9889; STUDIO SNAP</button>
          <button class="btn" id="btnSavePng">&#11015; SAVE PNG</button>
          <button class="btn red" id="btnEjectStock">&#9167; TOTAL STOCK</button>
        </div>
        <div class="telemetry" id="telemetryBox">Initializing METAPAINTER STUDIO MK.IV...</div>
        <div class="telemetry" id="attribBox" style="margin-top:5px;border-color:#3a3548;color:#d6d0e4;">
          <strong>Attribution Certificate (Stage 34A):</strong> Mean single-artwork |&Delta;b| = {S34_AUDIT['bit_attribution_and_novelty']['single_artwork_mean_abs_delta_bits']:.2f}b (max {S34_AUDIT['bit_attribution_and_novelty']['single_artwork_max_share_of_total_pct']:.2f}%) &middot; Hierarchy MDL opt: K={S34_AUDIT['hierarchy_audit']['mdl_optimal_K']} ({S34_AUDIT['hierarchy_audit']['mdl_optimal_bpt']:.3f} b/p) &middot; Nested 3&rarr;6: {S34_AUDIT['hierarchy_audit']['nested_3_to_6_loio_bpt']:.3f} b/p
        </div>
      </div>

      <div class="rack">
        <div class="module">
          <div class="mod-head">
            <span class="mod-title">I. 6 Unsupervised Visual Communities + Live User-Artwork Nodes (U1..Un)</span>
            <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
              <input type="file" id="imgUpload" accept="image/*" style="display:none;" />
              <button class="btn violet" id="btnLoadImg">&#128194; + LOAD IMAGE</button>
              <button class="btn" id="btnMergeImg" title="Merge uploaded image into your active U-pool">&#8853; MERGE POOL</button>
            </div>
          </div>
          <div class="pots-grid" id="potsGrid"></div>
          <div id="ingestStatus" style="font-size:9px;color:var(--violet);margin-top:5px;">
            Drop or click <strong>+ LOAD IMAGE</strong> to extract palette, 64-patch visual grammar &amp; exact MDL Novelty (&Delta;L<sub>MDL</sub> &lt; 0) &rarr; spawns live paired A&middot;HOST / B&middot;NEST faders!
          </div>
          <div class="ctrl-strip">
            <span style="font-size:9.5px;font-weight:900;color:var(--cyan);">B &middot; RD GROWTH</span>
            <input type="range" class="arp nest" id="sldNestAmt" min="0" max="100" value="82" style="max-width:130px;" />
            <span id="valNestAmt" style="font-size:9.5px;width:30px;">82%</span>
            <div class="pill-grp" id="modeGrp">
              <button class="pill-btn" data-mode="flat">VEIL</button>
              <button class="pill-btn active" data-mode="pocket">POCKET</button>
              <button class="pill-btn" data-mode="unified">FULL 3D</button>
            </div>
            <div class="pill-grp" id="chemGrp">
              <button class="pill-btn active" data-chem="coral">CORAL</button>
              <button class="pill-btn" data-chem="veins">VEINS</button>
              <button class="pill-btn" data-chem="cells">CELLS</button>
              <button class="pill-btn" data-chem="silk">SILK</button>
            </div>
          </div>
        </div>

        <div class="module">
          <div class="mod-head">
            <span class="mod-title">II. &Sigma;<sup>&minus;1</sup> Orthogonal Manifold Bank &amp; 8 Visual Counterpoint Operators</span>
            <span class="mod-badge" id="sigmaBadge">&Sigma;&minus;1 Stress Cut Active</span>
          </div>
          <div class="steer-grid">
            <div class="steer-item"><label><span>VISIONARY R (WARP &amp; FRESNEL)</span><span id="valVisR">84%</span></label><input type="range" class="arp host" id="sldVisR" min="0" max="100" value="84" /></div>
            <div class="steer-item"><label><span>SELL-OUT / STOCK PULL</span><span id="valStock">4%</span></label><input type="range" class="arp" id="sldStock" min="0" max="100" value="4" /></div>
            <div class="steer-item"><label><span>MIST SUBTRACT &harr; 3D RELIEF PEAK</span><span id="valSubPeak">+35%</span></label><input type="range" class="arp nest" id="sldSubPeak" min="-100" max="100" value="35" /></div>
            <div class="steer-item"><label><span style="color:var(--green);">HAND-MADE! ({HANDMADE['angle_to_visionary_deg']:.1f}&deg; ORTHO)</span><span id="valHandmade">65%</span></label><input type="range" class="arp live" id="sldHandmade" min="0" max="100" value="65" /></div>
            <div class="steer-item" style="grid-column: 1 / -1;"><label><span style="color:var(--cyan);">MANIFOLD LOCK &harr; RELAX (0% = &Sigma;<sup>&minus;1</sup> ORTHOGONAL VIABLE &middot; 100% = RAW UNPROJECTED)</span><span id="valRelax">20%</span></label><input type="range" class="arp nest" id="sldRelax" min="0" max="100" value="20" /></div>
          </div>
          <div class="op-grid">
            <button class="op-btn" id="opInvert">&#8597; VALUE INVERT</button>
            <button class="op-btn" id="opSym">&#8644; SYM: ASYM</button>
            <button class="op-btn" id="opMacro">&frac12; MACRO SCALE</button>
            <button class="op-btn" id="opMicro">2&times; MICRO FRACTAL</button>
            <button class="op-btn" id="opQA">Q &harr; A DIALOGUE</button>
            <button class="op-btn" id="opHue">&#10227; PALETTE +45&deg;</button>
            <button class="op-btn" id="opLockHost">&#9733; LOCK HOST</button>
            <button class="op-btn" id="opResetOps">&#8634; RESET OPS</button>
          </div>
        </div>

        <div class="module">
          <div class="mod-head">
            <span class="mod-title">III. Evolve Director &amp; Live HYPERTONE Audio-Visual Sync</span>
            <span class="mod-badge">Steer Continuous Drift or Sync Live with HYPERTONE :8768</span>
          </div>
          <div class="steer-grid">
            <div class="steer-item"><label><span>DRIFT: STOCK &larr;&rarr; VISIONARY</span><span id="valEvoVis">+20%</span></label><input type="range" class="arp host" id="sldEvoVis" min="-100" max="100" value="20" /></div>
            <div class="steer-item"><label><span>DRIFT: MIST &larr;&rarr; 3D RELIEF</span><span id="valEvoSub">+10%</span></label><input type="range" class="arp nest" id="sldEvoSub" min="-100" max="100" value="10" /></div>
            <div class="steer-item"><label><span style="color:var(--green);">DRIFT: SMOOTH &larr;&rarr; HAND-MADE</span><span id="valEvoHm">+10%</span></label><input type="range" class="arp live" id="sldEvoHm" min="-100" max="100" value="10" /></div>
            <div class="steer-item"><label><span>EVOLVE SPEED</span><span id="valEvoSpd">1.0&times;</span></label><input type="range" class="arp" id="sldEvoSpd" min="2" max="30" value="10" /></div>
          </div>
          <div class="ctrl-strip">
            <span style="font-size:9.5px;font-weight:900;color:var(--amber);">TARGET:</span>
            <select class="evo-sel" id="selEvoTarget">
              <option value="orbit" selected>Auto-Orbit G1&rarr;G6</option>
              <option value="hold">Hold Current Pots</option>
              <option value="0">Pull &rarr; G1 Chromatic</option>
              <option value="1">Pull &rarr; G2 Asymmetric</option>
              <option value="2">Pull &rarr; G3 Nocturne</option>
              <option value="3">Pull &rarr; G4 Etched</option>
              <option value="4">Pull &rarr; G5 Luminous Void</option>
              <option value="5">Pull &rarr; G6 Warm Prism</option>
            </select>
            <button class="btn cyan" id="btnAudioSync">&#127925; HYPERTONE SYNC: OFF</button>
            <input class="sync-url" id="inpHypertoneUrl" value="http://127.0.0.1:8768/api/state" style="width:195px;" title="HYPERTONE STUDIO /api/state endpoint (or ../hypertone/api/state)" />
            <span id="syncStat" style="font-size:8.8px;color:var(--dim);">Idle</span>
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
<div class="mp-mob-dock" id="mpMobDock">
  <button type="button" class="mp-tab-btn active" data-mp-tab="1">WORLDS</button>
  <button type="button" class="mp-tab-btn" data-mp-tab="2">&Sigma;&minus;1 &amp; OPS</button>
  <button type="button" class="mp-tab-btn" data-mp-tab="3">EVOLVE</button>
  <button type="button" class="mp-tab-btn" data-mp-tab="4">PATCHES</button>
</div>
<script>
(function initMetaPainterMobileTabs() {{
  document.body.classList.add("mp-tab-1");
  const btns = document.querySelectorAll(".mp-tab-btn");
  btns.forEach(b => b.addEventListener("click", () => {{
    document.body.classList.remove("mp-tab-1", "mp-tab-2", "mp-tab-3", "mp-tab-4");
    document.body.classList.add("mp-tab-" + b.dataset.mpTab);
    btns.forEach(x => x.classList.toggle("active", x === b));
  }}));
}})();
</script>

<script>
function bootMetapainterMK4() {{
try {{
  const GRAPH = {graph_js};
  const CODEC = {codec_js};
  const BENCH = {bench_js};
  const PRESETS = {presets_js};
  const SIGMA_CAL = {sigma_js};
  const ATTRIB = {attrib_js};
  const HIER = {hier_js};
  const CHEMS = {{
    coral: {{ f: 0.037, k: 0.060 }},
    veins: {{ f: 0.029, k: 0.057 }},
    cells: {{ f: 0.025, k: 0.059 }},
    silk:  {{ f: 0.046, k: 0.063 }},
  }};

  const BASE_PAL = {{
    deeps: [[18,22,42],[24,38,46],[8,12,22],[16,15,14],[172,164,148],[36,14,22]],
    mids:  [[52,86,132],[116,154,162],[20,48,72],[72,68,62],[226,218,202],[186,78,42]],
    his:   [[244,210,146],[236,244,242],[124,218,224],[232,224,206],[252,248,238],[252,218,144]],
    veins: [[238,92,62],[66,158,166],[48,214,198],[218,174,84],[188,144,62],[248,194,82]],
  }};

  const state = {{
    engine: "webgl",
    hostW: [...PRESETS[0].hostW],
    nestW: [...PRESETS[0].nestW],
    userNodes: [], // {{ pot_id, name, subtitle, vision_share_pct, palette, uni, bi, mdl_novelty, hostW, nestW }}
    nestAmt: PRESETS[0].nestAmt,
    mode: PRESETS[0].mode,
    chem: "coral",
    rdF: PRESETS[0].rdF,
    rdK: PRESETS[0].rdK,
    visR: PRESETS[0].visR,
    stock: PRESETS[0].stock,
    subPeak: PRESETS[0].subPeak,
    handmade: PRESETS[0].handmade,
    relax: PRESETS[0].relax,
    seed: PRESETS[0].seed,
    // 8 Visual Counterpoint Operators
    invert: false,
    symMode: 0, // 0=asym, 1=mirror, 2=counter-balance diagonal
    scaleMul: 1.0,
    qaMode: false,
    hueRot: 0.0,
    lockHost: false,
    hostTime: 0.0,
    activePreset: 0,
    prevNonStock: null,
    totalStockOn: false,
    evolving: true,
    time: 0,
    evoTick: 0,
    evoVis: 0.20,
    evoSub: 0.10,
    evoHm: 0.10,
    evoSpeed: 1.0,
    evoTarget: "orbit",
    brushDown: false,
    brushX: -1,
    brushY: -1,
    neuralBusy: false,
    neuralDirty: false,
    studioOnline: false,
    apiBase: "./api",
    lastNeuralEvoMs: 0,
    neuralDebounce: null,
    uploadMode: "node",
    audioSyncOn: false,
    audioSyncTimer: null,
  }};

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const escHtml = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({{ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }}[c]));
  const normW = arr => {{
    const s = arr.reduce((a, b) => a + Math.max(0, b), 0);
    return s > 1e-8 ? arr.map(v => Math.max(0, v) / s) : arr.map(() => 1 / Math.max(1, arr.length));
  }};
  function mulberry32(a) {{
    return function() {{
      let t = a += 0x6D2B79F5;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }};
  }}

  // =========================================================================
  // REAL EMPIRICAL RIEMANNIAN SIGMA^-1 ORTHOGONAL CONTROL PROJECTION
  // =========================================================================
  function projectControlsJS() {{
    const uRaw = [state.visR, state.subPeak, state.nestAmt, state.handmade];
    const c = SIGMA_CAL.center;
    const P = SIGMA_CAL.P_orth_4x4;
    const G = SIGMA_CAL.riemannian_gram_4x4;
    const du = [0,1,2,3].map(i => uRaw[i] - c[i]);
    const quad = v => {{
      let s = 0;
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) s += v[i] * G[i][j] * v[j];
      return Math.max(0, s);
    }};
    const stressRaw = quad(du);
    let duOrth = [0,1,2,3].map(i => P[i][0]*du[0] + P[i][1]*du[1] + P[i][2]*du[2] + P[i][3]*du[3]);
    const sOrth = quad(duOrth);
    const cap2 = Math.pow(SIGMA_CAL.mahalanobis_radius_cap || 2.2, 2);
    if (sOrth > cap2) {{
      const sc = Math.sqrt(cap2 / sOrth);
      duOrth = duOrth.map(v => v * sc);
    }}
    const lo = [0.05, -0.85, 0.08, 0.04], hi = [0.98, 0.85, 0.96, 0.96];
    const uLock = [0,1,2,3].map(i => clamp(c[i] + duOrth[i], lo[i], hi[i]));
    const rlx = clamp(state.relax, 0, 1);
    const uEff = [0,1,2,3].map(i => (1 - rlx) * uLock[i] + rlx * uRaw[i]);
    const duEff = [0,1,2,3].map(i => uEff[i] - c[i]);
    const stressEff = quad(duEff);
    const cutPct = stressRaw > 1e-6 ? Math.max(0, 100 * (1 - stressEff / stressRaw)) : 0;
    return {{ visR: uEff[0], subPeak: uEff[1], nestAmt: uEff[2], handmade: uEff[3], stressRaw, stressEff, cutPct }};
  }}

  function decodeDualCodec(visR, stock, seed) {{
    const A = CODEC.A, beta = CODEC.beta, aFloor = CODEC.alpha_floor, tau = CODEC.tau;
    const rng = mulberry32(seed | 0);
    const rawW = [...state.hostW, ...state.userNodes.map(u => u.hostW)];
    const w = normW(rawW);
    const pkU = new Float64Array(A);
    const pkB = Array.from({{length: A}}, () => new Float64Array(A));
    for (let k = 0; k < w.length; k++) {{
      if (w[k] <= 1e-6) continue;
      const src = k < 6 ? CODEC.communities[k] : state.userNodes[k - 6];
      if (!src || !src.uni) continue;
      const cu = src.uni, cb = src.bi;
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
  // PURE-CLIENT CANVAS IMAGE INGESTION + MDL NOVELTY GATE (OFFLINE FALLBACK!)
  // =========================================================================
  function scoreTokensJS(seq, pkU, pkB, hdrBits) {{
    const A = 24, locU = new Float64Array(A).fill(0.35);
    const locB = Array.from({{length: A}}, () => new Float64Array(A).fill(0.35));
    let ll = hdrBits;
    for (let t = 0; t < seq.length; t++) {{
      const tok = seq[t], wa = 0.35 + 0.65 * Math.exp(-t / 14.0);
      let sU = 0; for (let i = 0; i < A; i++) sU += locU[i];
      let pMix = 1e-9;
      if (t === 0) {{
        pMix = wa * (0.55 * pkU[tok] + 0.45 * CODEC.global_uni[tok]) + (1 - wa) * (locU[tok] / sU);
      }} else {{
        const prev = seq[t - 1];
        let sB = 0; for (let i = 0; i < A; i++) sB += locB[prev][i];
        const pg = 0.72 * CODEC.global_bi[prev][tok] + 0.28 * CODEC.global_uni[tok];
        const pk = 0.72 * pkB[prev][tok] + 0.28 * pkU[tok];
        const pl = 0.65 * (locB[prev][tok] / sB) + 0.35 * (locU[tok] / sU);
        pMix = wa * (0.55 * pk + 0.45 * pg) + (1 - wa) * pl;
      }}
      ll += -Math.log2(Math.max(1e-9, pMix));
      locU[tok] += 1; if (t > 0) locB[seq[t - 1]][tok] += 1;
    }}
    return ll / Math.max(1, seq.length);
  }}

  function fitUniBiJS(seqs) {{
    const A = 24, uni = new Float64Array(A).fill(0.25);
    const bi = Array.from({{length: A}}, () => new Float64Array(A).fill(0.25));
    for (const s of seqs) for (let t = 0; t < s.length; t++) {{
      uni[s[t]] += 1; if (t > 0) bi[s[t - 1]][s[t]] += 1;
    }}
    let su = 0; for (let i = 0; i < A; i++) su += uni[i];
    const pU = Array.from(uni, v => v / su);
    const pB = bi.map(row => {{ let sr = 0; for (let j = 0; j < A; j++) sr += row[j]; return Array.from(row, v => v / sr); }});
    return {{ uni: pU, bi: pB }};
  }}

  function ingestImageClientFallback(imgEl, filename, mode) {{
    const S = 96;
    const c = document.createElement("canvas"); c.width = S; c.height = S;
    const ctx = c.getContext("2d"); ctx.drawImage(imgEl, 0, 0, S, S);
    const d = ctx.getImageData(0, 0, S, S).data;
    const lum = new Float32Array(S * S), sat = new Float32Array(S * S);
    const pix = [];
    for (let i = 0; i < S * S; i++) {{
      const r = d[i*4]/255, g = d[i*4+1]/255, b = d[i*4+2]/255;
      const l = 0.299*r + 0.587*g + 0.114*b;
      const mx = Math.max(r,g,b), mn = Math.min(r,g,b);
      lum[i] = l; sat[i] = (mx - mn) / (mx + 1e-5);
      pix.push([d[i*4], d[i*4+1], d[i*4+2], l, sat[i]]);
    }}
    const avgOf = arr => arr.length ? [0,1,2].map(k => Math.round(arr.reduce((a,p) => a + p[k], 0) / arr.length)) : [128,128,128];
    const byL = [...pix].sort((a,b) => a[3] - b[3]);
    const byS = [...pix].sort((a,b) => b[4] - a[4]);
    const palette = {{
      deep: avgOf(byL.slice(0, Math.floor(byL.length * 0.18))),
      mid:  avgOf(byL.slice(Math.floor(byL.length * 0.35), Math.floor(byL.length * 0.65))),
      hi:   avgOf(byL.slice(Math.floor(byL.length * 0.84))),
      vein: avgOf(byS.slice(0, Math.floor(byS.length * 0.16))),
    }};
    const toks = []; const ps = S / 8;
    for (let r = 0; r < 8; r++) {{
      for (let ci = 0; ci < 8; ci++) {{
        const col = (r % 2 === 0) ? ci : (7 - ci);
        let gSum = 0, jxx = 0, jyy = 0, jxy = 0, lSum = 0, sSum = 0, n = 0;
        for (let y = r*ps + 1; y < (r+1)*ps - 1; y++) for (let x = col*ps + 1; x < (col+1)*ps - 1; x++) {{
          const gx = 0.5 * (lum[y*S + x + 1] - lum[y*S + x - 1]);
          const gy = 0.5 * (lum[(y+1)*S + x] - lum[(y-1)*S + x]);
          gSum += Math.hypot(gx, gy); jxx += gx*gx; jyy += gy*gy; jxy += gx*gy;
          lSum += lum[y*S + x]; sSum += sat[y*S + x]; n++;
        }}
        const gm = gSum / Math.max(1, n);
        let ob = 0;
        if (gm >= 0.025) {{
          const ang = (0.5 * Math.atan2(2*jxy, jxx - jyy) + Math.PI) % Math.PI;
          ob = (ang < Math.PI/6 || ang >= 5*Math.PI/6) ? 2 : (Math.abs(ang - Math.PI/2) < Math.PI/6 ? 1 : 3);
        }}
        const lm = lSum / Math.max(1, n), sm = sSum / Math.max(1, n);
        const tb = lm < 0.33 ? 0 : (lm < 0.67 ? 1 : 2);
        const cb = sm >= 0.22 ? 1 : 0;
        toks.push(ob * 6 + tb * 2 + cb);
      }}
    }}
    const s1 = toks.slice(0, 32), s2 = toks.slice(32);
    const KNow = 6 + state.userNodes.length;
    let bestK = 0, bestBpt = 1e9;
    for (let k = 0; k < 6; k++) {{
      const b = scoreTokensJS(s2, CODEC.communities[k].uni, CODEC.communities[k].bi, 0.5 * Math.log2(KNow));
      if (b < bestBpt) {{ bestBpt = b; bestK = k; }}
    }}
    const fit1 = fitUniBiJS([s1]);
    const newBpt = scoreTokensJS(s2, fit1.uni, fit1.bi, 0.5 * Math.log2(KNow + 1));
    const deltaMdl = newBpt - bestBpt;
    const fitFull = fitUniBiJS([toks]);
    const cleanName = (filename || "artwork").replace(/\\.[^.]+$/, "").slice(0, 16);
    if (mode === "merge" && state.userNodes.length > 0) {{
      const tgt = state.userNodes[state.userNodes.length - 1];
      tgt.n_images = (tgt.n_images || 1) + 1;
      tgt._seqs.push(toks);
      const fm = fitUniBiJS(tgt._seqs);
      tgt.uni = fm.uni; tgt.bi = fm.bi;
      for (const k of ["deep","mid","hi","vein"]) {{
        tgt.palette[k] = [0,1,2].map(i => Math.round((tgt.palette[k][i]*(tgt.n_images-1) + palette[k][i]) / tgt.n_images));
      }}
      tgt.subtitle = `Pool (${{tgt.n_images}} works) · Δ${{deltaMdl >= 0 ? '+' : ''}}${{deltaMdl.toFixed(2)}}b`;
      return {{ node: tgt, deltaMdl, nearest: `G${{bestK+1}}`, passed: deltaMdl < 0 }};
    }}
    const uid = `U${{state.userNodes.length + 1}}`;
    const node = {{
      pot_id: uid, name: cleanName || uid,
      subtitle: `${{deltaMdl < 0 ? 'NEW MDL' : 'NEAR G'+(bestK+1)}} · Δ${{deltaMdl >= 0 ? '+' : ''}}${{deltaMdl.toFixed(2)}}b`,
      n_images: 1, vision_share_pct: 74.0, palette, uni: fitFull.uni, bi: fitFull.bi, _seqs: [toks],
      hostW: 0.72, nestW: 0.65,
      mdl_novelty: {{ delta_mdl_bpt: deltaMdl, passed_mdl_gate: deltaMdl < 0, nearest_community: `G${{bestK+1}}` }},
    }};
    state.userNodes.push(node);
    return {{ node, deltaMdl, nearest: `G${{bestK+1}}`, passed: deltaMdl < 0 }};
  }}

  // =========================================================================
  // REAL-TIME WEBGL2 PING-PONG GRAY-SCOTT MORPHOGENESIS + 8 COUNTERPOINT OPS
  // =========================================================================
  const canvas = document.getElementById("glCanvas");
  const gl = canvas.getContext("webgl2", {{ preserveDrawingBuffer: true, antialias: false }}) || canvas.getContext("webgl", {{ preserveDrawingBuffer: true }});
  if (!gl) throw new Error("WebGL not supported");

  const VS = `
    attribute vec2 aPos;
    varying vec2 vUv;
    void main() {{ vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }}
  `;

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
    uniform vec3 uBrush;

    float hash(vec2 p) {{ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }}
    float vnoise(vec2 p) {{
      vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
      return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
                 mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
    }}
    float fbm(vec2 p) {{
      float v = 0.0, a = 0.5; mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
      for (int i = 0; i < 4; i++) {{ v += a * vnoise(p); p = rot * p * 2.04 + vec2(1.7, 9.2); a *= 0.5; }}
      return v;
    }}

    void main() {{
      vec2 st = texture2D(uState, vUv).rg;
      float u = st.r, v = st.g;
      vec2 lap = -st;
      lap += 0.20 * texture2D(uState, vUv + vec2( uTexel.x, 0.0)).rg;
      lap += 0.20 * texture2D(uState, vUv + vec2(-uTexel.x, 0.0)).rg;
      lap += 0.20 * texture2D(uState, vUv + vec2(0.0,  uTexel.y)).rg;
      lap += 0.20 * texture2D(uState, vUv + vec2(0.0, -uTexel.y)).rg;
      lap += 0.05 * texture2D(uState, vUv + vec2( uTexel.x,  uTexel.y)).rg;
      lap += 0.05 * texture2D(uState, vUv + vec2(-uTexel.x,  uTexel.y)).rg;
      lap += 0.05 * texture2D(uState, vUv + vec2( uTexel.x, -uTexel.y)).rg;
      lap += 0.05 * texture2D(uState, vUv + vec2(-uTexel.x, -uTexel.y)).rg;

      float hC = fbm(vUv * 3.0 + vec2(uSeed * 0.13, uTime * 0.03));
      float hX = fbm((vUv + vec2(uTexel.x * 4.0, 0.0)) * 3.0 + vec2(uSeed * 0.13, uTime * 0.03));
      float hY = fbm((vUv + vec2(0.0, uTexel.y * 4.0)) * 3.0 + vec2(uSeed * 0.13, uTime * 0.03));
      vec2 curl = vec2(-(hY - hC), (hX - hC));
      vec2 stAdv = texture2D(uState, vUv - curl * 0.35).rg;
      u = mix(u, stAdv.r, 0.18); v = mix(v, stAdv.g, 0.18);

      float fLoc = uF + 0.008 * (hC - 0.5);
      float kLoc = uK - 0.004 * (hC - 0.5);
      float uvv = u * v * v;
      u = clamp(u + 0.20 * lap.r - uvv + fLoc * (1.0 - u), 0.0, 1.0);
      v = clamp(v + 0.10 * lap.g + uvv - (fLoc + kLoc) * v, 0.0, 1.0);

      if (uBrush.z > 0.5) {{
        float d = length(vUv - uBrush.xy);
        if (d < 0.045) {{
          float m = smoothstep(0.045, 0.005, d);
          u = mix(u, 0.48, m); v = mix(v, 0.36, m);
        }}
      }}
      gl_FragColor = vec4(u, v, 0.0, 1.0);
    }}
  `;

  const FS_RENDER = `
    precision highp float;
    varying vec2 vUv;
    uniform sampler2D uState;
    uniform vec2 uTexel;
    uniform float uTime;
    uniform float uHostTime;
    uniform float uSeed;
    uniform float uVisR;
    uniform float uStock;
    uniform float uSubPeak;
    uniform float uHandmade;
    uniform float uNestAmt;
    uniform float uMode;
    uniform float uInvert;
    uniform float uSymMode;
    uniform float uScaleMul;
    uniform float uQAMode;
    uniform float uHueRot;
    uniform vec2 uFocal;
    uniform vec3 uColDeep;
    uniform vec3 uColMid;
    uniform vec3 uColHi;
    uniform vec3 uColVein;

    float hash(vec2 p) {{ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }}
    float vnoise(vec2 p) {{
      vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
      return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
                 mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
    }}
    float fbm(vec2 p) {{
      float v = 0.0, a = 0.54; mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
      for (int i = 0; i < 3; i++) {{ v += a * vnoise(p); p = rot * p * 1.95 + vec2(1.7, 9.2); a *= 0.48; }}
      return v;
    }}
    vec3 hueRotateYIQ(vec3 c, float deg) {{
      float rad = deg * 0.0174532925;
      float cs = cos(rad), sn = sin(rad);
      float y = dot(c, vec3(0.299, 0.587, 0.114));
      float i = dot(c, vec3(0.596, -0.274, -0.322));
      float q = dot(c, vec3(0.211, -0.523, 0.312));
      float i2 = i * cs - q * sn;
      float q2 = i * sn + q * cs;
      return clamp(vec3(y + 0.956*i2 + 0.621*q2, y - 0.272*i2 - 0.647*q2, y - 1.106*i2 + 1.703*q2), 0.0, 1.0);
    }}

    vec4 hostFieldFlow(vec2 uv) {{
      vec2 p = (uv - 0.5) * (2.4 + 0.7 * uVisR) * uScaleMul + vec2(uSeed * 0.13, uSeed * 0.07);
      vec2 q = vec2(fbm(p + vec2(0.0, uHostTime * 0.05)), fbm(p + vec2(3.7, -uHostTime * 0.04)));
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

      vec2 uv = vUv;
      if (uSymMode > 0.5 && uSymMode < 1.5) {{
        uv.x = abs(uv.x - 0.5) * 2.0;
      }} else if (uSymMode > 1.5) {{
        if (uv.x + uv.y > 1.0) uv = vec2(1.0 - uv.y, 1.0 - uv.x);
      }}

      vec4 hf0 = hostFieldFlow(uv);
      float hFlow = clamp(hf0.x * 1.15 - 0.05, 0.0, 1.0);
      float fineFlow = clamp(hf0.y * 1.15 - 0.05, 0.0, 1.0);
      vec2 rWarp = hf0.zw - 0.5;
      float distF = length((uv - uFocal) * vec2(1.10, 1.30));
      float focal = exp(-distF * distF * 2.4);
      float horizon = clamp(0.65 * focal + 0.35 * (1.0 - uv.y), 0.0, 1.0);
      float hRaw = clamp(0.58 * hFlow + 0.18 * fineFlow + 0.24 * horizon, 0.0, 1.0);
      float h0 = hRaw * hRaw * (3.0 - 2.0 * hRaw);

      float hx = clamp(0.76 * hostFieldFlow(uv + vec2(uTexel.x * 3.0, 0.0)).x + 0.24 * horizon, 0.0, 1.0);
      float hy = clamp(0.76 * hostFieldFlow(uv + vec2(0.0, uTexel.y * 3.0)).x + 0.24 * horizon, 0.0, 1.0);
      float gHost = length(vec2(hx - h0, hy - h0)) / (uTexel.x * 3.0);

      float pockMask = (uMode > 0.5 && uMode < 1.5) ? clamp(1.08 - gHost * 0.62, 0.08, 1.0) : (uMode < 0.5 ? 0.55 : 1.0);
      if (uQAMode > 0.5) {{
        float qaGate = 1.0 / (1.0 + exp(-9.0 * (vUv.x * 0.82 + vUv.y * 0.18 - 0.50)));
        pockMask = clamp(pockMask * (0.14 + 1.15 * qaGate), 0.04, 1.0);
      }}

      vec2 rdUv = uv + 0.095 * rWarp;
      float v0 = clamp(texture2D(uState, rdUv).g * 2.8, 0.0, 1.0);
      float vx = clamp(texture2D(uState, rdUv + vec2(uTexel.x * 1.5, 0.0)).g * 2.8, 0.0, 1.0);
      float vy = clamp(texture2D(uState, rdUv + vec2(0.0, uTexel.y * 1.5)).g * 2.8, 0.0, 1.0);
      float vGrad = length(vec2(vx - v0, vy - v0)) * 6.5;
      float vFiligree = clamp(vGrad + 0.42 * pow(v0, 1.6), 0.0, 1.0);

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

      float sw1 = sin(hFlow * 14.0 + rWarp.x * 3.4);
      float sw2 = sin(fineFlow * 11.0 - rWarp.y * 2.6);
      float silkRib = clamp(0.70 * exp(-(sw1 * sw1) * 22.0) + 0.45 * exp(-(sw2 * sw2) * 28.0), 0.0, 1.0) * (0.28 + 0.72 * focal);
      vec3 ribCol = mix(uColHi, uColVein, 0.55) * (0.45 + 0.75 * ndotl);
      rgb = mix(rgb, ribCol, clamp(0.58 * uVisR * silkRib, 0.0, 0.68));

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
      if (uInvert > 0.5) rgb = 1.0 - rgb;
      if (abs(uHueRot) > 0.5) rgb = hueRotateYIQ(rgb, uHueRot);
      float vig = clamp(1.0 - 0.36 * dot(vUv - 0.5, vUv - 0.5) * 2.2, 0.62, 1.0);
      gl_FragColor = vec4(clamp(rgb * vig, 0.0, 1.0), 1.0);
    }}
  `;

  function compile(type, src) {{
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }}
  function makeProg(vs, fs) {{
    const p = gl.createProgram(); gl.attachShader(p, compile(gl.VERTEX_SHADER, vs)); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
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
  let useFloatGPU = false, fbos = [], curFbo = 0;

  if (isGL2 && extFloat) {{
    try {{
      const makeFloatFbo = () => {{
        const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, SIM, SIM, 0, gl.RGBA, gl.FLOAT, null);
        const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        return {{ tex, fbo, ok: gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE }};
      }};
      const a = makeFloatFbo(), b = makeFloatFbo();
      if (a.ok && b.ok) {{ fbos = [a, b]; useFloatGPU = true; }}
    }} catch (_) {{ useFloatGPU = false; }}
  }}

  const CSIM = 128;
  let cpuU = new Float32Array(CSIM * CSIM), cpuV = new Float32Array(CSIM * CSIM);
  let cpuU2 = new Float32Array(CSIM * CSIM), cpuV2 = new Float32Array(CSIM * CSIM);
  let cpuRgba = new Uint8Array(CSIM * CSIM * 4);
  if (!useFloatGPU) {{
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, CSIM, CSIM, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    fbos = [{{ tex, fbo: null }}];
  }}

  function uploadCpuRD() {{
    for (let i = 0; i < CSIM * CSIM; i++) {{
      cpuRgba[i*4] = clamp(Math.round(cpuU[i]*255), 0, 255);
      cpuRgba[i*4+1] = clamp(Math.round(cpuV[i]*255), 0, 255);
      cpuRgba[i*4+2] = 0; cpuRgba[i*4+3] = 255;
    }}
    gl.bindTexture(gl.TEXTURE_2D, fbos[0].tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, CSIM, CSIM, 0, gl.RGBA, gl.UNSIGNED_BYTE, cpuRgba);
  }}

  function seedMorphogenesis(seed, clearOnly = false) {{
    const rng = mulberry32(seed | 0);
    const paintFilaments = (N, put) => {{
      if (clearOnly) return;
      for (let s = 0; s < 16; s++) {{
        let px = 20 + rng() * (N - 40), py = 20 + rng() * (N - 40), ang = rng() * Math.PI * 2;
        const steps = Math.floor(N * 0.24);
        for (let t = 0; t < steps; t++) {{
          const ix = Math.floor(px) % N, iy = Math.floor(py) % N;
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++)
            put((ix + dx + N) % N, (iy + dy + N) % N, 0.46, 0.27 + rng() * 0.08);
          ang += (rng() - 0.5) * 0.35 + 0.06 * Math.sin(t * 0.25 + s);
          px = (px + Math.cos(ang) * 1.45 + N) % N; py = (py + Math.sin(ang) * 1.45 + N) % N;
        }}
      }}
    }};
    if (useFloatGPU) {{
      const data = new Float32Array(SIM * SIM * 4);
      for (let i = 0; i < SIM * SIM; i++) {{ data[i*4] = 1.0; data[i*4+3] = 1.0; }}
      paintFilaments(SIM, (x, y, u, v) => {{ const idx = (y*SIM + x)*4; data[idx] = u; data[idx+1] = v; }});
      for (let k = 0; k < 2; k++) {{
        gl.bindTexture(gl.TEXTURE_2D, fbos[k].tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, SIM, SIM, 0, gl.RGBA, gl.FLOAT, data);
      }}
    }} else {{
      cpuU.fill(1.0); cpuV.fill(0.0);
      paintFilaments(CSIM, (x, y, u, v) => {{ const idx = y*CSIM + x; cpuU[idx] = u; cpuV[idx] = v; }});
      uploadCpuRD();
    }}
  }}

  function stepRD(nSteps) {{
    const eff = projectControlsJS();
    if (useFloatGPU) {{
      gl.useProgram(progRD);
      const locPos = gl.getAttribLocation(progRD, "aPos");
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf); gl.enableVertexAttribArray(locPos); gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);
      gl.viewport(0, 0, SIM, SIM);
      gl.uniform2f(gl.getUniformLocation(progRD, "uTexel"), 1.0 / SIM, 1.0 / SIM);
      gl.uniform1f(gl.getUniformLocation(progRD, "uF"), state.rdF);
      gl.uniform1f(gl.getUniformLocation(progRD, "uK"), state.rdK);
      gl.uniform1f(gl.getUniformLocation(progRD, "uTime"), state.time);
      gl.uniform1f(gl.getUniformLocation(progRD, "uSeed"), state.seed);
      gl.uniform1f(gl.getUniformLocation(progRD, "uVisR"), eff.visR);
      gl.uniform3f(gl.getUniformLocation(progRD, "uBrush"), state.brushX, state.brushY, state.brushDown ? 1.0 : 0.0);
      for (let s = 0; s < nSteps; s++) {{
        const src = fbos[curFbo], dst = fbos[1 - curFbo];
        gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src.tex);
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
            const lu = -u + 0.2*(cpuU[y0+xm]+cpuU[y0+xp]+cpuU[ym+x]+cpuU[yp+x]) + 0.05*(cpuU[ym+xm]+cpuU[ym+xp]+cpuU[yp+xm]+cpuU[yp+xp]);
            const lv = -v + 0.2*(cpuV[y0+xm]+cpuV[y0+xp]+cpuV[ym+x]+cpuV[yp+x]) + 0.05*(cpuV[ym+xm]+cpuV[ym+xp]+cpuV[yp+xm]+cpuV[yp+xp]);
            const uvv = u * v * v;
            cpuU2[i] = clamp(u + (0.16*lu - uvv + F*(1 - u)), 0, 1);
            cpuV2[i] = clamp(v + (0.08*lv + uvv - (F + K)*v), 0, 1);
          }}
        }}
        if (state.brushDown) {{
          const bx = Math.floor(state.brushX * N), by = Math.floor(state.brushY * N);
          for (let dy = -5; dy <= 5; dy++) for (let dx = -5; dx <= 5; dx++)
            if (dx*dx + dy*dy <= 25) {{ const idx = ((by+dy+N)%N)*N + ((bx+dx+N)%N); cpuU2[idx] = 0.48; cpuV2[idx] = 0.36; }}
        }}
        const tu = cpuU; cpuU = cpuU2; cpuU2 = tu; const tv = cpuV; cpuV = cpuV2; cpuV2 = tv;
      }}
      uploadCpuRD();
    }}
  }}

  function getPaletteUniforms() {{
    const hwAll = normW([...state.hostW, ...state.userNodes.map(u => u.hostW)]);
    const nwAll = normW([...state.nestW, ...state.userNodes.map(u => u.nestW)]);
    const deeps = [...BASE_PAL.deeps, ...state.userNodes.map(u => u.palette.deep)];
    const mids  = [...BASE_PAL.mids,  ...state.userNodes.map(u => u.palette.mid)];
    const his   = [...BASE_PAL.his,   ...state.userNodes.map(u => u.palette.hi)];
    const veins = [...BASE_PAL.veins, ...state.userNodes.map(u => u.palette.vein)];
    const blend = (w, tbl) => [0,1,2].map(c => w.reduce((acc, wk, k) => acc + wk * tbl[k][c], 0) / 255);
    const hw6 = normW(state.hostW);
    return {{
      deep: blend(hwAll, deeps), mid: blend(hwAll, mids), hi: blend(hwAll, his), vein: blend(nwAll, veins),
      focal: [0.36 + 0.28 * (hw6[5] + hw6[0] - hw6[1]), 0.42 + 0.18 * (hw6[2] - hw6[4])],
    }};
  }}

  function renderGL() {{
    const eff = projectControlsJS();
    const pal = getPaletteUniforms();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.useProgram(progRender);
    const locPos = gl.getAttribLocation(progRender, "aPos");
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf); gl.enableVertexAttribArray(locPos); gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, fbos[useFloatGPU ? curFbo : 0].tex);
    gl.uniform1i(gl.getUniformLocation(progRender, "uState"), 0);
    const simRes = useFloatGPU ? SIM : CSIM;
    gl.uniform2f(gl.getUniformLocation(progRender, "uTexel"), 1.0 / simRes, 1.0 / simRes);
    gl.uniform1f(gl.getUniformLocation(progRender, "uTime"), state.time);
    gl.uniform1f(gl.getUniformLocation(progRender, "uHostTime"), state.hostTime);
    gl.uniform1f(gl.getUniformLocation(progRender, "uSeed"), state.seed);
    gl.uniform1f(gl.getUniformLocation(progRender, "uVisR"), eff.visR);
    gl.uniform1f(gl.getUniformLocation(progRender, "uStock"), state.stock);
    gl.uniform1f(gl.getUniformLocation(progRender, "uSubPeak"), eff.subPeak);
    gl.uniform1f(gl.getUniformLocation(progRender, "uHandmade"), eff.handmade);
    gl.uniform1f(gl.getUniformLocation(progRender, "uNestAmt"), eff.nestAmt);
    gl.uniform1f(gl.getUniformLocation(progRender, "uMode"), state.mode === "flat" ? 0.0 : (state.mode === "pocket" ? 1.0 : 2.0));
    gl.uniform1f(gl.getUniformLocation(progRender, "uInvert"), state.invert ? 1.0 : 0.0);
    gl.uniform1f(gl.getUniformLocation(progRender, "uSymMode"), state.symMode);
    gl.uniform1f(gl.getUniformLocation(progRender, "uScaleMul"), state.scaleMul);
    gl.uniform1f(gl.getUniformLocation(progRender, "uQAMode"), state.qaMode ? 1.0 : 0.0);
    gl.uniform1f(gl.getUniformLocation(progRender, "uHueRot"), state.hueRot);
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
    const eff = projectControlsJS();
    const isSt = state.stock > 0.85;
    const dec = decodeDualCodec(eff.visR, state.stock, state.seed);
    const dEff = isSt ? 1.00 : dec.dEff;
    const bpt = isSt ? 0.90 : dec.bpt;
    const pVis = isSt ? 4 : Math.round(clamp(100 * (0.48 * eff.visR + 0.22 * (1 - state.stock) + 0.16 * eff.nestAmt + 0.14 * Math.min(1, dEff / 4.0)), 5, 99));
    document.getElementById("vuDeffVal").textContent = `${{dEff.toFixed(2)}}D`;
    document.getElementById("vuVisVal").textContent = `${{pVis}}%`;
    document.getElementById("vuBptVal").textContent = `${{bpt.toFixed(2)}}`;
    setNeedle("vuDeffNeedle", (dEff - 1.0) / 4.5);
    setNeedle("vuVisNeedle", pVis / 100);
    setNeedle("vuBptNeedle", (bpt - 0.5) / 4.2);
    const inBand = bpt >= BENCH.human_art_p10_bpt && bpt <= BENCH.human_art_p90_bpt;
    const reg = bpt < 1.5 ? "RANK-1 COLLAPSE" : (inBand ? "VIABLE ART BAND" : (bpt > 4.1 ? "HIGH ENTROPY" : "RESTRAINT"));
    document.getElementById("seedReadout").textContent = `SEED #${{state.seed}}`;
    document.getElementById("sigmaBadge").textContent = `Σ⁻¹ Stress: ${{eff.stressRaw.toFixed(2)}} → ${{eff.stressEff.toFixed(2)}} (-${{eff.cutPct.toFixed(0)}}%)`;
    document.getElementById("telemetryBox").innerHTML =
      `<strong>MDL:</strong> ${{reg}} (${{bpt.toFixed(2)}} b/p) &middot; <strong>&Sigma;<sup>&minus;1</sup> Eff:</strong> R=${{Math.round(eff.visR*100)}}% Sub=${{Math.round(eff.subPeak*100)}}% Nest=${{Math.round(eff.nestAmt*100)}}% &middot; ` +
      `<strong>Nodes:</strong> 6 Graph + ${{state.userNodes.length}} User &middot; <strong>Engine:</strong> ${{state.engine === "neural" ? "STUDIO SERVER" : "60FPS WEBGL2"}}`;
  }}

  async function requestLocalNeuralSnap() {{
    if (state.neuralBusy) {{ state.neuralDirty = true; return; }}
    state.neuralBusy = true; state.neuralDirty = false;
    const stat = document.getElementById("gpuStat");
    stat.textContent = "Synthesizing..."; stat.style.color = "#f59e0b";
    try {{
      const resp = await fetch(`${{state.apiBase}}/synthesize`, {{
        method: "POST", headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          hostW: state.hostW, nestW: state.nestW,
          userHostW: state.userNodes.map(u => u.hostW), userNestW: state.userNodes.map(u => u.nestW),
          nestAmt: state.nestAmt, visR: state.visR, stock: state.stock, subPeak: state.subPeak,
          handmade: state.handmade, relax: state.relax, seed: state.seed, chem: state.chem,
          invert: state.invert, symMode: state.symMode, scaleMul: state.scaleMul,
          qaMode: state.qaMode, hueRot: state.hueRot, lockHost: state.lockHost,
        }}),
      }});
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const j = await resp.json();
      const img = document.getElementById("neuralImg");
      img.src = j.image_data_url; img.style.display = "block";
      state.engine = "neural"; state.studioOnline = true;
      document.querySelectorAll("#engGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.eng === "neural"));
      stat.textContent = `STUDIO (${{j.device}} · ${{j.elapsed_ms}}ms · R=${{j.effective_R}})`;
      stat.style.color = "#4ade80";
    }} catch (e) {{
      stat.textContent = "Start metapainter_studio_server.py"; stat.style.color = "#ef4444";
      state.engine = "webgl"; document.getElementById("neuralImg").style.display = "none";
      document.querySelectorAll("#engGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.eng === "webgl"));
    }} finally {{
      state.neuralBusy = false; updateMeters();
      if (state.neuralDirty && state.engine === "neural") {{ state.neuralDirty = false; requestLocalNeuralSnap(); }}
    }}
  }}
  function scheduleNeuralIfActive() {{
    if (state.engine !== "neural") return;
    if (state.neuralDebounce) clearTimeout(state.neuralDebounce);
    state.neuralDebounce = setTimeout(() => requestLocalNeuralSnap(), 160);
  }}

  function normalizeApiBase(raw) {{
    const s = (raw || "").trim().replace(/[/]+$/, "");
    if (!s) return "./api";
    return s.endsWith("/api") ? s : `${{s}}/api`;
  }}

  async function detectStudioBackend(customBase = null) {{
    const saved = localStorage.getItem("metapainter_gpu_api") || "";
    const inp = document.getElementById("inpGpuUrl");
    if (inp && !customBase && saved) inp.value = saved;
    const isFileOrPreview = location.protocol === "file:" || location.hostname.includes("htmlpreview");
    const candidates = [];
    if (customBase) {{
      candidates.push(normalizeApiBase(customBase));
    }} else {{
      if (saved) candidates.push(normalizeApiBase(saved));
      const fallback = isFileOrPreview ? "http://127.0.0.1:8769/api" : "./api";
      if (!candidates.includes(fallback)) candidates.push(fallback);
    }}
    const stat = document.getElementById("gpuStat");
    for (const base of candidates) {{
      try {{
        const r = await fetch(`${{base}}/health`, {{ method: "GET" }});
        if (r.ok) {{
          const j = await r.json();
          if (j && j.ok) {{
            state.apiBase = base; state.studioOnline = true;
            if (inp && !inp.value) inp.value = base;
            stat.textContent = `Studio Ready (${{j.device}})`;
            stat.style.color = "#4ade80";
            // Hydrate existing server user nodes so page refreshes & mobile PWA stay synced!
            try {{
              const sr = await fetch(`${{base}}/state`, {{ method: "GET" }});
              if (sr.ok) {{
                const sj = await sr.json();
                if (Array.isArray(sj.user_nodes) && sj.user_nodes.length > 0 && state.userNodes.length === 0) {{
                  state.userNodes = sj.user_nodes.map(n => ({{ ...n, hostW: 0.65, nestW: 0.60 }}));
                  renderPotsGrid(); renderGL(); updateMeters();
                }}
              }}
            }} catch (_) {{}}
            if (customBase) requestLocalNeuralSnap();
            return true;
          }}
        }}
      }} catch (_) {{}}
    }}
    if (customBase) {{
      stat.textContent = "Host unreachable — 60fps WebGL2";
      stat.style.color = "#ef4444";
    }}
    return false;
  }}

  const btnGpuConnect = document.getElementById("btnGpuConnect");
  if (btnGpuConnect) {{
    btnGpuConnect.addEventListener("click", () => {{
      const val = (document.getElementById("inpGpuUrl").value || "").trim();
      if (val) localStorage.setItem("metapainter_gpu_api", val);
      else localStorage.removeItem("metapainter_gpu_api");
      detectStudioBackend(val || "./api");
    }});
  }}
  if ("serviceWorker" in navigator && (location.protocol === "https:" || location.protocol === "http:") && !location.hostname.includes("htmlpreview")) {{
    navigator.serviceWorker.register("./sw.js").catch(() => {{}});
  }}

  function renderPotsGrid() {{
    const potsGrid = document.getElementById("potsGrid");
    potsGrid.innerHTML = "";
    GRAPH.pots.forEach((p, idx) => {{
      const card = document.createElement("div"); card.className = "pot-card";
      const sw = [BASE_PAL.deeps[idx], BASE_PAL.mids[idx], BASE_PAL.his[idx], BASE_PAL.veins[idx]];
      card.innerHTML = `
        <div class="pot-hdr"><span class="pot-id">${{p.pot_id}}</span><span class="pot-meta">${{p.vision_share_pct}}% vis</span></div>
        <div class="pot-name">${{p.name}}</div>
        <div class="pot-sub">${{p.subtitle}}</div>
        <div class="swatch-bar">${{sw.map(c => `<span style="background:rgb(${{c.join(',')}})"></span>`).join('')}}</div>
        <div class="fader-row"><span class="fader-lbl host">A&middot;HOST</span><input type="range" class="arp host" id="hPot${{idx}}" min="0" max="100" value="${{Math.round(state.hostW[idx]*100)}}" /><span class="fader-val" id="hVal${{idx}}">${{Math.round(state.hostW[idx]*100)}}%</span></div>
        <div class="fader-row"><span class="fader-lbl nest">B&middot;NEST</span><input type="range" class="arp nest" id="nPot${{idx}}" min="0" max="100" value="${{Math.round(state.nestW[idx]*100)}}" /><span class="fader-val" id="nVal${{idx}}">${{Math.round(state.nestW[idx]*100)}}%</span></div>`;
      potsGrid.appendChild(card);
      document.getElementById(`hPot${{idx}}`).addEventListener("input", e => {{ state.hostW[idx] = e.target.value / 100; document.getElementById(`hVal${{idx}}`).textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
      document.getElementById(`nPot${{idx}}`).addEventListener("input", e => {{ state.nestW[idx] = e.target.value / 100; document.getElementById(`nVal${{idx}}`).textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
    }});
    state.userNodes.forEach((u, ui) => {{
      const card = document.createElement("div"); card.className = "pot-card user-card";
      const sw = [u.palette.deep, u.palette.mid, u.palette.hi, u.palette.vein];
      card.innerHTML = `
        <div class="pot-hdr"><span class="pot-id">${{escHtml(u.pot_id)}}</span><button class="btn" style="padding:1px 5px;font-size:8px;" data-rm="${{ui}}">&times;</button></div>
        <div class="pot-name">${{escHtml(u.name)}}</div>
        <div class="pot-sub">${{escHtml(u.subtitle)}}</div>
        <div class="swatch-bar">${{sw.map(c => `<span style="background:rgb(${{c.join(',')}})"></span>`).join('')}}</div>
        <div class="fader-row"><span class="fader-lbl host">A&middot;HOST</span><input type="range" class="arp host" id="uhPot${{ui}}" min="0" max="100" value="${{Math.round(u.hostW*100)}}" /><span class="fader-val" id="uhVal${{ui}}">${{Math.round(u.hostW*100)}}%</span></div>
        <div class="fader-row"><span class="fader-lbl nest">B&middot;NEST</span><input type="range" class="arp nest" id="unPot${{ui}}" min="0" max="100" value="${{Math.round(u.nestW*100)}}" /><span class="fader-val" id="unVal${{ui}}">${{Math.round(u.nestW*100)}}%</span></div>`;
      potsGrid.appendChild(card);
      document.getElementById(`uhPot${{ui}}`).addEventListener("input", e => {{ u.hostW = e.target.value / 100; document.getElementById(`uhVal${{ui}}`).textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
      document.getElementById(`unPot${{ui}}`).addEventListener("input", e => {{ u.nestW = e.target.value / 100; document.getElementById(`unVal${{ui}}`).textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
      card.querySelector("[data-rm]").addEventListener("click", async () => {{
        const pid = u.pot_id;
        state.userNodes.splice(ui, 1);
        renderPotsGrid(); renderGL(); updateMeters();
        if (state.studioOnline) {{
          try {{
            await fetch(`${{state.apiBase}}/remove_node`, {{
              method: "POST", headers: {{ "Content-Type": "application/json" }},
              body: JSON.stringify({{ pot_id: pid }}),
            }});
          }} catch (_) {{}}
        }}
        scheduleNeuralIfActive();
      }});
    }});
  }}
  renderPotsGrid();

  // Live User-Artwork Ingestion (Studio API + Offline Canvas Fallback!)
  const imgInput = document.getElementById("imgUpload");
  document.getElementById("btnLoadImg").addEventListener("click", () => {{ state.uploadMode = "node"; imgInput.click(); }});
  document.getElementById("btnMergeImg").addEventListener("click", () => {{ state.uploadMode = "merge"; imgInput.click(); }});
  imgInput.addEventListener("change", async ev => {{
    const file = ev.target.files && ev.target.files[0]; if (!file) return;
    const statusEl = document.getElementById("ingestStatus");
    statusEl.textContent = `Analyzing ${{file.name}} via Dual Visual Codec...`;
    const reader = new FileReader();
    reader.onload = async () => {{
      const dataUrl = reader.result;
      if (state.studioOnline) {{
        try {{
          const r = await fetch(`${{state.apiBase}}/ingest_image`, {{
            method: "POST", headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ filename: file.name, image_base64: dataUrl, mode: state.uploadMode }}),
          }});
          if (r.ok) {{
            const j = await r.json();
            const n = j.node;
            if (state.uploadMode === "merge" && state.userNodes.length > 0) {{
              Object.assign(state.userNodes[state.userNodes.length - 1], n);
            }} else {{
              state.userNodes.push({{ ...n, hostW: 0.72, nestW: 0.65 }});
            }}
            const m = j.mdl_novelty;
            statusEl.innerHTML = `<strong>${{escHtml(n.pot_id)}} (${{escHtml(n.name)}})</strong> ingested via Studio! &Delta;MDL = <strong>${{m.delta_mdl_bpt >= 0 ? '+' : ''}}${{m.delta_mdl_bpt.toFixed(3)}} b/p</strong> (${{m.passed_mdl_gate ? 'PASSED NOVELTY GATE' : 'NEAR ' + escHtml(m.nearest_community)}})`;
            renderPotsGrid(); renderGL(); updateMeters(); scheduleNeuralIfActive();
            imgInput.value = ""; return;
          }}
        }} catch (_) {{}}
      }}
      const im = new Image();
      im.onload = () => {{
        const res = ingestImageClientFallback(im, file.name, state.uploadMode);
        statusEl.innerHTML = `<strong>${{escHtml(res.node.pot_id)}} (${{escHtml(res.node.name)}})</strong> ingested in browser! &Delta;MDL = <strong>${{res.deltaMdl >= 0 ? '+' : ''}}${{res.deltaMdl.toFixed(3)}} b/p</strong> (${{res.passed ? 'PASSED NOVELTY GATE' : 'NEAR ' + escHtml(res.nearest)}})`;
        renderPotsGrid(); renderGL(); updateMeters();
        imgInput.value = "";
      }};
      im.onerror = () => {{ statusEl.textContent = "Could not decode image file."; imgInput.value = ""; }};
      im.src = dataUrl;
    }};
    reader.onerror = () => {{ statusEl.textContent = "Could not read file."; imgInput.value = ""; }};
    reader.readAsDataURL(file);
  }});

  function syncSliders() {{
    GRAPH.pots.forEach((_, idx) => {{
      const hv = Math.round(state.hostW[idx] * 100), nv = Math.round(state.nestW[idx] * 100);
      const hp = document.getElementById(`hPot${{idx}}`), np = document.getElementById(`nPot${{idx}}`);
      if (hp) {{ hp.value = hv; document.getElementById(`hVal${{idx}}`).textContent = `${{hv}}%`; }}
      if (np) {{ np.value = nv; document.getElementById(`nVal${{idx}}`).textContent = `${{nv}}%`; }}
    }});
    const na = Math.round(state.nestAmt * 100); document.getElementById("sldNestAmt").value = na; document.getElementById("valNestAmt").textContent = `${{na}}%`;
    const vr = Math.round(state.visR * 100); document.getElementById("sldVisR").value = vr; document.getElementById("valVisR").textContent = `${{vr}}%`;
    const sk = Math.round(state.stock * 100); document.getElementById("sldStock").value = sk; document.getElementById("valStock").textContent = `${{sk}}%`;
    const sp = Math.round(state.subPeak * 100); document.getElementById("sldSubPeak").value = sp; document.getElementById("valSubPeak").textContent = `${{sp > 0 ? '+' : ''}}${{sp}}%`;
    const hm = Math.round(state.handmade * 100); document.getElementById("sldHandmade").value = hm; document.getElementById("valHandmade").textContent = `${{hm}}%`;
    const rx = Math.round(state.relax * 100); document.getElementById("sldRelax").value = rx; document.getElementById("valRelax").textContent = `${{rx}}%`;
    document.querySelectorAll("#modeGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === state.mode));
    document.querySelectorAll("#chemGrp .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.chem === state.chem));
    syncOpButtons();
  }}

  function syncOpButtons() {{
    document.getElementById("opInvert").classList.toggle("active", state.invert);
    const symLabels = ["⇄ SYM: ASYM", "⇄ SYM: MIRROR", "⇄ SYM: DIAG"];
    const symBtn = document.getElementById("opSym"); symBtn.textContent = symLabels[state.symMode]; symBtn.classList.toggle("active", state.symMode > 0);
    document.getElementById("opMacro").classList.toggle("active", state.scaleMul < 0.8);
    document.getElementById("opMicro").classList.toggle("active", state.scaleMul > 1.3);
    document.getElementById("opQA").classList.toggle("active", state.qaMode);
    const hueBtn = document.getElementById("opHue"); hueBtn.textContent = `⟳ PALETTE +${{Math.round(state.hueRot)}}°`; hueBtn.classList.toggle("active", Math.abs(state.hueRot) > 0.5);
    document.getElementById("opLockHost").classList.toggle("active", state.lockHost);
  }}

  // Wire all 8 Visual Counterpoint Operators!
  document.getElementById("opInvert").addEventListener("click", () => {{ state.invert = !state.invert; syncOpButtons(); renderGL(); scheduleNeuralIfActive(); }});
  document.getElementById("opSym").addEventListener("click", () => {{ state.symMode = (state.symMode + 1) % 3; syncOpButtons(); renderGL(); scheduleNeuralIfActive(); }});
  document.getElementById("opMacro").addEventListener("click", () => {{ state.scaleMul = state.scaleMul < 0.8 ? 1.0 : 0.58; syncOpButtons(); renderGL(); scheduleNeuralIfActive(); }});
  document.getElementById("opMicro").addEventListener("click", () => {{ state.scaleMul = state.scaleMul > 1.3 ? 1.0 : 1.75; syncOpButtons(); renderGL(); scheduleNeuralIfActive(); }});
  document.getElementById("opQA").addEventListener("click", () => {{ state.qaMode = !state.qaMode; syncOpButtons(); renderGL(); scheduleNeuralIfActive(); }});
  document.getElementById("opHue").addEventListener("click", () => {{ state.hueRot = (state.hueRot + 45) % 360; syncOpButtons(); renderGL(); scheduleNeuralIfActive(); }});
  document.getElementById("opLockHost").addEventListener("click", () => {{ state.lockHost = !state.lockHost; syncOpButtons(); }});
  document.getElementById("opResetOps").addEventListener("click", () => {{
    state.invert = false; state.symMode = 0; state.scaleMul = 1.0; state.qaMode = false; state.hueRot = 0.0; state.lockHost = false;
    syncOpButtons(); renderGL(); scheduleNeuralIfActive();
  }});

  // 1-Click HYPERTONE STUDIO Audio-Visual Sync Bridge!
  const btnAudioSync = document.getElementById("btnAudioSync");
  async function pollHypertoneOnce() {{
    const url = document.getElementById("inpHypertoneUrl").value.trim();
    const stat = document.getElementById("syncStat");
    try {{
      const r = await fetch(url, {{ method: "GET" }});
      if (!r.ok) throw new Error("HTTP " + r.status);
      const j = await r.json();
      const s = j.state || j;
      if (Array.isArray(s.hostW) && s.hostW.length >= 6) state.hostW = s.hostW.slice(0, 6);
      if (Array.isArray(s.nestW) && s.nestW.length >= 6) state.nestW = s.nestW.slice(0, 6);
      if (typeof s.nestAmt === "number") state.nestAmt = clamp(s.nestAmt, 0, 1);
      if (typeof s.hit === "number" || typeof s.edgy === "number") {{
        const hit = s.hit || 0.1, edgy = s.edgy || 0.75;
        state.visR = clamp(0.35 + 0.65 * edgy - 0.55 * hit, 0.05, 1.0);
        state.stock = clamp(0.92 * hit * (1 - 0.5 * edgy), 0, 0.96);
      }}
      if (typeof s.live === "number") state.handmade = clamp(s.live, 0, 1);
      if (typeof s.relax === "number") state.relax = clamp(s.relax, 0, 1);
      if (typeof s.bpm === "number") state.evoSpeed = clamp(s.bpm / 110, 0.4, 2.5);
      stat.textContent = `HYPERTONE LIVE (${{Math.round(s.bpm || 112)}} BPM)`;
      stat.style.color = "#4ade80";
      syncSliders(); renderGL(); updateMeters();
    }} catch (_) {{
      stat.textContent = "Waiting for HYPERTONE...";
      stat.style.color = "#f59e0b";
    }}
  }}
  btnAudioSync.addEventListener("click", () => {{
    state.audioSyncOn = !state.audioSyncOn;
    btnAudioSync.classList.toggle("active", state.audioSyncOn);
    btnAudioSync.innerHTML = state.audioSyncOn ? "&#127925; HYPERTONE SYNC: ON" : "&#127925; HYPERTONE SYNC: OFF";
    if (state.audioSyncTimer) {{ clearInterval(state.audioSyncTimer); state.audioSyncTimer = null; }}
    if (state.audioSyncOn) {{
      pollHypertoneOnce();
      state.audioSyncTimer = setInterval(pollHypertoneOnce, 300);
    }} else {{
      document.getElementById("syncStat").textContent = "Idle";
      document.getElementById("syncStat").style.color = "#8a8578";
    }}
  }});

  const btnEject = document.getElementById("btnEjectStock");
  function snapshot() {{
    return {{ hostW:[...state.hostW], nestW:[...state.nestW], nestAmt:state.nestAmt, mode:state.mode, chem:state.chem, rdF:state.rdF, rdK:state.rdK, visR:state.visR, stock:state.stock, subPeak:state.subPeak, handmade:state.handmade, relax:state.relax, seed:state.seed, activePreset:state.activePreset }};
  }}
  function applySnap(s) {{
    state.hostW=[...s.hostW]; state.nestW=[...s.nestW]; state.nestAmt=s.nestAmt; state.mode=s.mode;
    state.chem=s.chem||"coral"; state.rdF=s.rdF||0.037; state.rdK=s.rdK||0.060;
    state.visR=s.visR; state.stock=s.stock; state.subPeak=s.subPeak; state.handmade=s.handmade; state.relax=s.relax!==undefined?s.relax:0.20; state.seed=s.seed; state.activePreset=s.activePreset;
  }}
  function updateStockUI() {{
    const on = state.totalStockOn || state.stock > 0.85;
    state.totalStockOn = on;
    btnEject.innerHTML = on ? "&#9167; EXIT TOTAL STOCK" : "&#9167; TOTAL STOCK";
    btnEject.style.boxShadow = on ? "0 0 14px rgba(239,68,68,0.85)" : "";
    document.querySelectorAll(".preset-btn").forEach((el, j) => el.classList.toggle("active", j === state.activePreset));
  }}
  function toggleTotalStock() {{
    if (state.totalStockOn || state.stock > 0.85) {{ applySnap(state.prevNonStock || {{ ...PRESETS[0], activePreset: 0 }}); state.totalStockOn = false; }}
    else {{ state.prevNonStock = snapshot(); applySnap({{ ...PRESETS[PRESETS.length - 1], activePreset: PRESETS.length - 1 }}); state.totalStockOn = true; }}
    syncSliders(); updateStockUI(); renderGL(); updateMeters(); scheduleNeuralIfActive();
  }}

  const presetsGrid = document.getElementById("presetsGrid");
  PRESETS.forEach((p, idx) => {{
    const btn = document.createElement("button");
    btn.className = "preset-btn" + (idx === 0 ? " active" : "");
    btn.innerHTML = `<span class="pn">${{p.name}}</span><span class="ps">${{p.sub}}</span>`;
    btn.addEventListener("click", () => {{
      if (idx === PRESETS.length - 1) {{ toggleTotalStock(); return; }}
      state.totalStockOn = false; applySnap({{ ...p, activePreset: idx }}); state.prevNonStock = snapshot();
      seedMorphogenesis(state.seed); stepRD(useFloatGPU ? 520 : 180);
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
  document.querySelectorAll("#chemGrp .pill-btn").forEach(b => b.addEventListener("click", () => {{ state.chem = b.dataset.chem; state.rdF = CHEMS[state.chem].f; state.rdK = CHEMS[state.chem].k; syncSliders(); updateMeters(); scheduleNeuralIfActive(); }}));
  document.getElementById("sldNestAmt").addEventListener("input", e => {{ state.nestAmt = e.target.value / 100; document.getElementById("valNestAmt").textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
  document.getElementById("sldVisR").addEventListener("input", e => {{ state.visR = e.target.value / 100; document.getElementById("valVisR").textContent = `${{e.target.value}}%`; if (state.totalStockOn && state.visR > 0.15) {{ state.stock = 0.06; state.totalStockOn = false; syncSliders(); updateStockUI(); }} renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
  document.getElementById("sldStock").addEventListener("input", e => {{ state.stock = e.target.value / 100; document.getElementById("valStock").textContent = `${{e.target.value}}%`; state.totalStockOn = state.stock > 0.85; updateStockUI(); renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
  document.getElementById("sldSubPeak").addEventListener("input", e => {{ state.subPeak = e.target.value / 100; document.getElementById("valSubPeak").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
  document.getElementById("sldHandmade").addEventListener("input", e => {{ state.handmade = e.target.value / 100; document.getElementById("valHandmade").textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
  // RELAX NOW ACTIVELY PROJECTS BOTH WEBGL2 & STUDIO SERVER LIVE!
  document.getElementById("sldRelax").addEventListener("input", e => {{ state.relax = e.target.value / 100; document.getElementById("valRelax").textContent = `${{e.target.value}}%`; renderGL(); updateMeters(); scheduleNeuralIfActive(); }});

  document.getElementById("sldEvoVis").addEventListener("input", e => {{ state.evoVis = e.target.value / 100; document.getElementById("valEvoVis").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; }});
  document.getElementById("sldEvoSub").addEventListener("input", e => {{ state.evoSub = e.target.value / 100; document.getElementById("valEvoSub").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; }});
  document.getElementById("sldEvoHm").addEventListener("input", e => {{ state.evoHm = e.target.value / 100; document.getElementById("valEvoHm").textContent = `${{e.target.value > 0 ? '+' : ''}}${{e.target.value}}%`; }});
  document.getElementById("sldEvoSpd").addEventListener("input", e => {{ state.evoSpeed = e.target.value / 10; document.getElementById("valEvoSpd").textContent = `${{state.evoSpeed.toFixed(1)}}×`; }});
  document.getElementById("selEvoTarget").addEventListener("change", e => {{ state.evoTarget = e.target.value; }});

  const btnEvolve = document.getElementById("btnEvolve");
  btnEvolve.addEventListener("click", () => {{ state.evolving = !state.evolving; btnEvolve.classList.toggle("active", state.evolving); btnEvolve.innerHTML = state.evolving ? "&#9208; FREEZE" : "&#9654; EVOLVE LIVE"; }});
  document.getElementById("btnSeed").addEventListener("click", () => {{ state.seed = Math.floor(1000 + Math.random() * 8999); seedMorphogenesis(state.seed); stepRD(80); renderGL(); updateMeters(); scheduleNeuralIfActive(); }});
  document.getElementById("btnClearRd").addEventListener("click", () => {{ seedMorphogenesis(state.seed, true); renderGL(); }});
  document.getElementById("btnNeuralSnap").addEventListener("click", requestLocalNeuralSnap);
  document.getElementById("btnSavePng").addEventListener("click", () => {{
    const a = document.createElement("a"); a.download = `metapainter_mkiv_seed_${{state.seed}}.png`;
    a.href = (state.engine === "neural" && document.getElementById("neuralImg").src) ? document.getElementById("neuralImg").src : canvas.toDataURL("image/png");
    a.click();
  }});
  btnEject.addEventListener("click", toggleTotalStock);

  function setBrush(ev) {{
    const rect = canvas.getBoundingClientRect();
    const cx = (ev.touches ? ev.touches[0].clientX : ev.clientX) - rect.left;
    const cy = (ev.touches ? ev.touches[0].clientY : ev.clientY) - rect.top;
    state.brushX = clamp(cx / rect.width, 0, 1); state.brushY = clamp(1.0 - cy / rect.height, 0, 1);
  }}
  canvas.addEventListener("mousedown", ev => {{ state.brushDown = true; setBrush(ev); stepRD(3); renderGL(); }});
  window.addEventListener("mousemove", ev => {{ if (!state.brushDown) return; setBrush(ev); if (!state.evolving) {{ stepRD(3); renderGL(); }} }});
  window.addEventListener("mouseup", () => {{ state.brushDown = false; }});
  canvas.addEventListener("touchstart", ev => {{ state.brushDown = true; setBrush(ev); stepRD(3); renderGL(); ev.preventDefault(); }}, {{passive: false}});
  canvas.addEventListener("touchmove", ev => {{ if (!state.brushDown) return; setBrush(ev); if (!state.evolving) {{ stepRD(3); renderGL(); }} ev.preventDefault(); }}, {{passive: false}});
  window.addEventListener("touchend", () => {{ state.brushDown = false; }});
  // iOS/Android PWA backgrounding resilience: recover gracefully if OS reclaims WebGL context
  canvas.addEventListener("webglcontextlost", ev => {{
    ev.preventDefault();
    state.evolving = false;
    document.getElementById("gpuStat").textContent = "WebGL paused — tap reload if blank";
  }}, false);
  canvas.addEventListener("webglcontextrestored", () => {{ location.reload(); }}, false);

  seedMorphogenesis(state.seed);
  stepRD(useFloatGPU ? 560 : 200);
  document.getElementById("gpuStat").textContent = useFloatGPU ? "WebGL2 Float16 60fps" : "WebGL Float32-CPU 60fps";
  syncSliders(); updateStockUI(); renderGL(); updateMeters(); detectStudioBackend();

  function frameLoop() {{
    if (state.evolving) {{
      const dt = 0.008 * state.evoSpeed;
      state.time += 0.014 * state.evoSpeed;
      if (!state.lockHost) state.hostTime += 0.014 * state.evoSpeed;
      state.evoTick += 1;
      if (!state.totalStockOn && !state.audioSyncOn) {{
        state.visR = clamp(state.visR + state.evoVis * dt * 0.22, 0.04, 1.0);
        state.stock = clamp(state.stock - state.evoVis * dt * 0.18, 0.0, 0.82);
        state.subPeak = clamp(state.subPeak + state.evoSub * dt * 0.25, -1.0, 1.0);
        state.handmade = clamp(state.handmade + state.evoHm * dt * 0.22, 0.0, 1.0);
        if (state.evoTarget === "orbit") {{
          const ang = state.time * 0.28;
          for (let k = 0; k < 6; k++) {{
            if (!state.lockHost) state.hostW[k] += (0.06 + 0.90 * Math.pow(0.5 + 0.5 * Math.cos(ang - k * Math.PI / 3), 2.2) - state.hostW[k]) * dt * 0.9;
            state.nestW[k] += (0.06 + 0.90 * Math.pow(0.5 + 0.5 * Math.cos(ang + Math.PI - k * Math.PI / 3), 2.2) - state.nestW[k]) * dt * 0.9;
          }}
        }} else if (state.evoTarget !== "hold") {{
          const tgt = parseInt(state.evoTarget, 10), opp = (tgt + 3) % 6;
          for (let k = 0; k < 6; k++) {{
            if (!state.lockHost) state.hostW[k] += (((k === tgt) ? 0.96 : 0.04) - state.hostW[k]) * dt * 0.9;
            state.nestW[k] += (((k === opp) ? 0.92 : 0.06) - state.nestW[k]) * dt * 0.9;
          }}
        }}
        if (state.evoTick % 12 === 0) {{ syncSliders(); updateMeters(); }}
      }}
      if (state.engine === "webgl") {{ stepRD(Math.max(1, Math.round(2 * state.evoSpeed))); renderGL(); }}
      else if (state.engine === "neural" && !state.neuralBusy) {{
        const now = performance.now();
        if (now - state.lastNeuralEvoMs > Math.max(950, 2200 / Math.max(0.4, state.evoSpeed))) {{
          state.lastNeuralEvoMs = now; requestLocalNeuralSnap();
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
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bootMetapainterMK4);
else bootMetapainterMK4();
</script>
</body>
</html>
"""
    out_p = os.path.join(OUT_DIR, "metapainter_mkiv_instrument.html")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(html)
    return out_p


def build_pwa_assets() -> None:
    """Generates installable iOS/Android PWA manifest, offline Service Worker, and bespoke atelier icons."""
    manifest = {
        "name": "METAPAINTER STUDIO MK.IV",
        "short_name": "MetaPainter",
        "description": "Live 60fps WebGL2 Morphogenesis, User-Artwork MDL Ingestion & Neural Latent Visual Synthesizer",
        "start_url": "./",
        "display": "standalone",
        "background_color": "#141712",
        "theme_color": "#1b1f1a",
        "orientation": "any",
        "icons": [
            {"src": "./icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
            {"src": "./icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
        ],
    }
    with open(os.path.join(OUT_DIR, "manifest.webmanifest"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    sw_js = """const CACHE = "metapainter-mkiv-v1";
const ASSETS = ["./", "./index.html", "./manifest.webmanifest", "./icon-192.png", "./icon-512.png"];
self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(ASSETS)).catch(() => {}));
  self.skipWaiting();
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  if (url.origin !== self.location.origin || url.pathname.includes("/api/") || e.request.method !== "GET") return;
  e.respondWith(
    fetch(e.request).then(resp => {
      const copy = resp.clone();
      caches.open(CACHE).then(c => c.put(e.request, copy)).catch(() => {});
      return resp;
    }).catch(() => caches.match(e.request).then(r => r || caches.match("./")))
  );
});
"""
    with open(os.path.join(OUT_DIR, "sw.js"), "w", encoding="utf-8") as f:
        f.write(sw_js)

    k1_src = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage33_metapainter_mkiii", "mk3_K1.png")
    base = Image.open(k1_src).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    arr = np.asarray(base, dtype=np.float32)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    dx, dy = (xx - 255.5) / 256.0, (yy - 255.5) / 256.0
    r = np.sqrt(dx * dx + dy * dy)
    brass = np.array([216.0, 184.0, 110.0], dtype=np.float32)
    outer_ring = np.exp(-(((r - 0.78) / 0.032) ** 2))[:, :, None]
    inner_ring = np.exp(-(((r - 0.28) / 0.018) ** 2))[:, :, None]
    edge_dark = np.clip((r - 0.82) * 5.0, 0.0, 0.78)[:, :, None]
    arr = arr * (1.0 - edge_dark) + np.array([20.0, 23.0, 19.0]) * edge_dark
    arr = arr * (1.0 - 0.88 * outer_ring) + brass * (0.88 * outer_ring)
    arr = arr * (1.0 - 0.70 * inner_ring) + brass * (0.70 * inner_ring)
    icon512 = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    icon512.save(os.path.join(OUT_DIR, "icon-512.png"))
    icon512.resize((192, 192), Image.Resampling.LANCZOS).save(os.path.join(OUT_DIR, "icon-192.png"))


def main():
    t0 = time.time()
    print("=== STAGE 34B: BUILDING METAPAINTER STUDIO MK.IV + MOBILE PWA ===", flush=True)
    html_p = build_mk4_html()
    build_pwa_assets()
    grid_p = render_mk4_operators_audit_grid()
    print(f"  Built METAPAINTER STUDIO MK.IV + PWA -> {html_p}", flush=True)
    print(f"  Rendered 6-panel operator & U1 audit -> {grid_p} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
