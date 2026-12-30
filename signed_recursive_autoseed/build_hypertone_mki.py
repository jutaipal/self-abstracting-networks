#!/usr/bin/env python3
"""
Builds the Vintage 1970s/80s Laboratory-Aesthetic Playable Instrument:
  `HYPERTONE MK.I — SELF-ABSTRACTED SYNTHESIZER (REF: NITTA ET AL.)`

Key Features:
  - 100% trademark-clean vintage hammered-enamel chassis + walnut cheeks + brass rivets
    + backlit parchment analog VU needles (`D_eff`, `P(Hit)`, live Dual-Codec `BITS/NOTE`)
    + ARP-2600-style grooved vintage fader SLIDERS everywhere!
  - PAIRED A / B SLIDERS BELOW EACH OTHER ON EVERY GRAPH COMMUNITY (`G1..G6`, Q=0.501):
      * Top Slider (`A · HOST`): Macro style skeleton, chords, groove & phrase anchors
      * Bottom Slider (`B · NEST`): Micro Guest grammar nested inside Host notes (`A ⊃ B`)!
      * Master `A ⊃ B NESTING` Slider (`0% -> 100%`) + `Mode (Flat / Pocket / Full)` + `Subdiv (×2 / ×3 / ×4)`
      * 1-Click `Lewis ⊃ Church` and `Moore ⊃ Yngwie` presets!
  - EMPIRICAL `LIVE!` FADER (88.3° orthogonal to Hit): ±24ms human rubato, bar-burst swell,
    spontaneous turnaround fills, wider stage range, and concert-hall space!
  - 100% BULLETPROOF WEBAUDIO & BUTTON WIRING:
      * Zero inline `onclick` quirks (`addEventListener` wired directly on DOM ready)
      * Crash-proof `initAudio()` (safe `MediaStreamDestination` + safe `StereoPanner` fallback)
      * Upgraded loud, singing `Blues Guitar` voice (`detune` vibrato, monotonic gain ramps,
        dual strings, resonant Plexi mid-boost — zero silent-ramp bugs on Safari or Chrome!)
"""

import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument")
ATLAS_PATH = os.path.join(OUT_DIR, "manifold_nonorthogonality_and_sfx_audit.json")
GRAPH_POTS_PATH = os.path.join(OUT_DIR, "graph_discovered_style_pots.json")
CODEC_PATH = os.path.join(OUT_DIR, "autoseed_codec_tables.json")
LIVE_VEC_PATH = os.path.join(OUT_DIR, "live_vector_audit.json")
HTML_PATH = os.path.join(OUT_DIR, "hypertone_mki_synthesizer.html")

with open(ATLAS_PATH) as f:
    atlas = json.load(f)
with open(GRAPH_POTS_PATH) as f:
    graph_pots = json.load(f)
with open(CODEC_PATH) as f:
    codec_tables = json.load(f)
with open(LIVE_VEC_PATH) as f:
    live_vec = json.load(f)

atlas_mini = json.dumps({
    "stress_euc": atlas["mahalanobis_stress_euc"],
    "stress_riem": atlas["mahalanobis_stress_riem"],
    "eff_rank": atlas["eff_rank_16d"],
    "live_angle_deg": live_vec["angle_to_hit_deg"],
}, separators=(",", ":"))
graph_mini = json.dumps(graph_pots, separators=(",", ":"))
codec_mini = json.dumps(codec_tables, separators=(",", ":"))
graph_q_str = f"{graph_pots['graph_modularity_Q']:.3f}"
graph_n_str = str(graph_pots["n_songs"])

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HYPERTONE MK.I — Self-Abstracted Synthesizer (Ref. Nitta et al.)</title>
<style>
  :root {{
    --wood1: #54321a;
    --wood2: #2b1609;
    --steel1: #272b24;
    --steel2: #1b1e19;
    --panel: #21251f;
    --ink: #e8e0cc;
    --silk: #c9bfa6;
    --dim: #8c8470;
    --brass1: #d4b46a;
    --brass2: #8a6c2e;
    --amber: #f59e0b;
    --cyan: #38bdf8;
    --green: #4ade80;
    --red: #dc2626;
    --parch1: #f5ebd1;
    --parch2: #d9c89e;
  }}
  * {{ box-sizing: border-box; user-select: none; }}
  body {{
    margin: 0;
    min-height: 100vh;
    background: radial-gradient(circle at 50% 0%, #24211c 0%, #0e0d0b 70%);
    color: var(--ink);
    font-family: "Courier New", Courier, "Lucida Console", monospace;
    padding: 14px 10px 44px;
  }}

  .cabinet {{
    max-width: 1280px;
    margin: 0 auto;
    display: grid;
    grid-template-columns: 22px 1fr 22px;
    border-radius: 14px;
    box-shadow: 0 32px 80px rgba(0,0,0,0.85);
    overflow: hidden;
  }}
  .wood-cheek {{
    background:
      repeating-linear-gradient(90deg, rgba(0,0,0,0.12) 0px, rgba(0,0,0,0.12) 2px, transparent 2px, transparent 7px),
      linear-gradient(180deg, var(--wood1) 0%, #3d210f 45%, var(--wood2) 100%);
    border-top: 2px solid #754827;
    border-bottom: 2px solid #1c0d04;
    position: relative;
  }}
  .wood-cheek::before, .wood-cheek::after {{
    content: "";
    position: absolute;
    left: 5px;
    width: 11px; height: 11px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, var(--brass1), var(--brass2) 70%, #3a2a0f);
    box-shadow: inset 0 1px 1px rgba(255,255,255,0.4), 0 1px 3px rgba(0,0,0,0.8);
  }}
  .wood-cheek::before {{ top: 18px; }}
  .wood-cheek::after {{ bottom: 18px; }}

  .chassis {{
    background:
      radial-gradient(rgba(255,255,255,0.03) 1px, transparent 0),
      linear-gradient(180deg, var(--steel1) 0%, var(--steel2) 100%);
    background-size: 6px 6px, 100% 100%;
    border-top: 3px solid #3c4237;
    border-bottom: 3px solid #0e100d;
    padding: 13px 15px 15px;
  }}

  .top-bar {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    border-bottom: 2px solid #343a30;
    padding-bottom: 11px;
    margin-bottom: 12px;
  }}
  .brass-plate {{
    background: linear-gradient(135deg, #c8a85e 0%, #8f7133 48%, #b9974d 100%);
    color: #1a150b;
    padding: 7px 13px;
    border-radius: 4px;
    border: 1px solid #ecd69c;
    box-shadow: inset 0 1px 2px rgba(255,255,255,0.45), 0 3px 8px rgba(0,0,0,0.65);
  }}
  .brass-plate h1 {{
    margin: 0;
    font-size: 19px;
    font-weight: 900;
    letter-spacing: 0.12em;
    font-family: Georgia, "Times New Roman", serif;
  }}
  .brass-plate .sub {{
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    margin-top: 1px;
  }}
  .transport-bar {{ display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }}

  .vbtn {{
    background: linear-gradient(180deg, #3a3e35 0%, #242720 100%);
    color: var(--ink);
    border: 1px solid #575e50;
    border-bottom: 3px solid #121410;
    border-radius: 4px;
    padding: 7px 10px;
    font-family: inherit;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    cursor: pointer;
    box-shadow: 0 2px 5px rgba(0,0,0,0.5);
    transition: all 0.08s;
  }}
  .vbtn:hover {{ border-color: var(--brass1); color: #fff; }}
  .vbtn:active {{ transform: translateY(1px); border-bottom-width: 1px; }}
  .vbtn.lit {{
    background: linear-gradient(180deg, #d97706 0%, #92400e 100%);
    color: #fffbeb;
    border-color: #fcd34d;
    box-shadow: 0 0 12px rgba(245,158,11,0.5), inset 0 1px 2px rgba(255,255,255,0.4);
  }}
  .vbtn.lit-green {{
    background: linear-gradient(180deg, #15803d 0%, #14532d 100%);
    color: #dcfce7;
    border-color: #4ade80;
    box-shadow: 0 0 12px rgba(74,222,128,0.45);
  }}
  .vbtn.lit-cyan {{
    background: linear-gradient(180deg, #0369a1 0%, #0c4a6e 100%);
    color: #e0f2fe;
    border-color: #38bdf8;
    box-shadow: 0 0 12px rgba(56,189,248,0.45);
  }}

  .sellout-housing {{
    background: repeating-linear-gradient(-45deg, #eab308, #eab308 7px, #141414 7px, #141414 14px);
    padding: 4px;
    border-radius: 7px;
    border: 2px solid #0b0b0b;
    box-shadow: 0 4px 12px rgba(0,0,0,0.75);
  }}
  .eject-btn {{
    background: linear-gradient(180deg, #b91c1c 0%, #7f1d1d 100%);
    color: #fee2e2;
    border: 2px solid #ef4444;
    border-bottom: 4px solid #450a0a;
    border-radius: 4px;
    padding: 7px 12px;
    font-family: inherit;
    font-size: 11.5px;
    font-weight: 900;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    cursor: pointer;
    text-shadow: 0 1px 2px rgba(0,0,0,0.8);
  }}
  .eject-btn.engaged {{
    background: linear-gradient(180deg, #ef4444 0%, #b91c1c 100%);
    color: #fff;
    animation: sellPulse 0.85s infinite alternate;
  }}
  @keyframes sellPulse {{
    from {{ box-shadow: 0 0 12px rgba(239,68,68,0.7); }}
    to   {{ box-shadow: 0 0 28px rgba(255,80,80,1.0); }}
  }}

  .grid-upper {{
    display: grid;
    grid-template-columns: 1.95fr 1.05fr 1.05fr;
    gap: 11px;
    margin-bottom: 11px;
  }}
  @media (max-width: 1060px) {{ .grid-upper {{ grid-template-columns: 1fr; }} }}

  .bay {{
    background: var(--panel);
    border: 1px solid #3f463a;
    border-radius: 6px;
    padding: 10px 11px 11px;
    box-shadow: inset 0 2px 8px rgba(0,0,0,0.5);
  }}
  .bay-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    border-bottom: 1px solid #3b4236;
    padding-bottom: 5px;
    margin-bottom: 9px;
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--silk);
  }}
  .bay-hdr .mark {{ font-size: 9.5px; color: var(--brass1); letter-spacing: 0.05em; }}

  /* PAIRED A (HOST) / B (NESTED GUEST) STYLE CARDS — TWO SLIDERS BELOW EACH OTHER! */
  .ab-grid-6 {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px 10px;
    margin-bottom: 9px;
  }}
  @media (max-width: 680px) {{ .ab-grid-6 {{ grid-template-columns: 1fr; }} }}

  .ab-card {{
    background: #171a15;
    border: 1px solid #343b2f;
    border-radius: 5px;
    padding: 6px 8px 6px;
    box-shadow: inset 0 1px 4px rgba(0,0,0,0.45);
  }}
  .ab-title {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 6px;
    margin-bottom: 4px;
  }}
  .ab-name {{ font-size: 10.5px; font-weight: 800; color: var(--ink); text-transform: uppercase; }}
  .ab-sub {{ font-size: 8.5px; color: var(--dim); }}

  .slider-row {{
    display: grid;
    grid-template-columns: 52px 1fr 38px;
    align-items: center;
    gap: 6px;
    margin: 3px 0;
  }}
  .tag-a {{ font-size: 9px; font-weight: 900; color: #fbbf24; letter-spacing: 0.04em; }}
  .tag-b {{ font-size: 9px; font-weight: 900; color: #38bdf8; letter-spacing: 0.04em; }}
  .pot-val {{
    font-size: 10px;
    font-weight: 800;
    color: var(--brass1);
    background: #10120e;
    border: 1px solid #353b30;
    padding: 1px 4px;
    border-radius: 3px;
    text-align: center;
  }}
  .pot-val.cyan {{ color: #7dd3fc; border-color: #164e63; }}

  /* MASTER A ⊃ B NESTING BAR DIRECTLY BELOW THE PAIRED A/B SLIDERS! */
  .nest-strip {{
    background: #151914;
    border: 1px solid #495342;
    border-radius: 5px;
    padding: 8px 10px;
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 10px;
    align-items: center;
  }}
  @media (max-width: 720px) {{ .nest-strip {{ grid-template-columns: 1fr; }} }}

  .pots-grid-meta {{
    display: flex;
    flex-direction: column;
    gap: 7px;
    margin-bottom: 9px;
  }}
  .meta-card {{
    background: #181b16;
    border: 1px solid #33392f;
    border-radius: 5px;
    padding: 5px 8px 5px;
  }}
  .meta-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 2px;
  }}
  .meta-lbl {{ font-size: 10px; font-weight: 800; color: var(--ink); text-transform: uppercase; }}
  .meta-sub {{ font-size: 8.5px; color: var(--dim); margin-left: 5px; }}

  /* GROOVED VINTAGE LABORATORY SLIDER */
  input.vslider {{
    -webkit-appearance: none;
    appearance: none;
    width: 100%;
    height: 9px;
    background: linear-gradient(180deg, #090a08 0%, #151713 100%);
    border: 1px solid #444a3e;
    border-radius: 3px;
    box-shadow: inset 0 2px 5px rgba(0,0,0,0.9);
    outline: none;
    cursor: pointer;
    margin: 2px 0;
  }}
  input.vslider::-webkit-slider-thumb {{
    -webkit-appearance: none;
    appearance: none;
    width: 22px;
    height: 17px;
    border-radius: 3px;
    background:
      linear-gradient(90deg, transparent 43%, var(--parch1) 43%, var(--parch1) 57%, transparent 57%),
      linear-gradient(180deg, #4b4d46 0%, #1d1f1b 50%, #10110f 100%);
    border: 1px solid #707466;
    box-shadow: 0 2px 5px rgba(0,0,0,0.85), inset 0 1px 1px rgba(255,255,255,0.28);
    cursor: ew-resize;
  }}
  input.vslider.amber::-webkit-slider-thumb {{
    background:
      linear-gradient(90deg, transparent 43%, #fbbf24 43%, #fbbf24 57%, transparent 57%),
      linear-gradient(180deg, #524732 0%, #241e14 50%, #120f0a 100%);
    border-color: #d97706;
  }}
  input.vslider.cyan::-webkit-slider-thumb {{
    background:
      linear-gradient(90deg, transparent 43%, #38bdf8 43%, #38bdf8 57%, transparent 57%),
      linear-gradient(180deg, #354b54 0%, #162228 50%, #0b1114 100%);
    border-color: #0284c7;
  }}
  input.vslider::-moz-range-thumb {{
    width: 22px; height: 17px; border-radius: 3px;
    background:
      linear-gradient(90deg, transparent 43%, var(--parch1) 43%, var(--parch1) 57%, transparent 57%),
      linear-gradient(180deg, #4b4d46 0%, #1d1f1b 50%, #10110f 100%);
    border: 1px solid #707466; cursor: ew-resize;
  }}
  input.vslider.amber::-moz-range-thumb {{
    background:
      linear-gradient(90deg, transparent 43%, #fbbf24 43%, #fbbf24 57%, transparent 57%),
      linear-gradient(180deg, #524732 0%, #241e14 50%, #120f0a 100%);
    border-color: #d97706;
  }}
  input.vslider.cyan::-moz-range-thumb {{
    background:
      linear-gradient(90deg, transparent 43%, #38bdf8 43%, #38bdf8 57%, transparent 57%),
      linear-gradient(180deg, #354b54 0%, #162228 50%, #0b1114 100%);
    border-color: #0284c7;
  }}
  input.vslider:hover {{ border-color: var(--brass1); }}

  /* BACKLIT ANALOG VU METERS */
  .meters-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 7px;
    margin-bottom: 9px;
  }}
  .vu-meter {{
    background: linear-gradient(180deg, var(--parch1) 0%, var(--parch2) 100%);
    border: 3px solid #121411;
    border-radius: 5px;
    padding: 5px 4px 3px;
    box-shadow: inset 0 2px 8px rgba(80,50,10,0.35), 0 0 12px rgba(245,180,70,0.16);
    text-align: center;
    position: relative;
    height: 74px;
    overflow: hidden;
  }}
  .vu-title {{ font-size: 8.5px; font-weight: 900; color: #2b2113; letter-spacing: 0.05em; text-transform: uppercase; }}
  .vu-num {{ font-size: 11px; font-weight: 900; color: #7c2d12; margin-top: 1px; }}
  .vu-arc {{
    position: absolute; bottom: -18px; left: 50%; transform: translateX(-50%);
    width: 76px; height: 76px; border-radius: 50%; border: 1.5px solid rgba(40,30,15,0.45); pointer-events: none;
  }}
  .vu-needle {{
    position: absolute; bottom: 2px; left: 50%; width: 2px; height: 42px;
    background: #b91c1c; transform-origin: bottom center;
    transform: translateX(-50%) rotate(-38deg); transition: transform 0.2s ease-out;
  }}
  .vu-pin {{
    position: absolute; bottom: -4px; left: 50%; transform: translateX(-50%);
    width: 10px; height: 10px; border-radius: 50%; background: #1a1814;
  }}

  .led-row {{ display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 7px; }}
  .sub-lbl {{ font-size: 9px; color: var(--silk); letter-spacing: 0.07em; text-transform: uppercase; margin: 6px 0 4px; font-weight: 700; }}
  .led-lamp {{
    display: inline-block; width: 8px; height: 8px; border-radius: 50%;
    background: #2f2a22; border: 1px solid #111; margin-right: 4px; vertical-align: middle;
  }}
  .vbtn.lit .led-lamp {{ background: #fef08a; box-shadow: 0 0 8px #fde047; }}
  .vbtn.lit-green .led-lamp {{ background: #86efac; box-shadow: 0 0 8px #4ade80; }}
  .vbtn.lit-cyan .led-lamp {{ background: #7dd3fc; box-shadow: 0 0 8px #38bdf8; }}

  .status-strip {{
    font-size: 10px; color: #86efac; background: #111611; border: 1px solid #2b3a2b;
    border-radius: 4px; padding: 4px 8px; margin-top: 6px;
  }}

  /* SEPARATE SOLO SYNTH KEYBOARD DECK */
  .solo-deck {{
    background: #191c17;
    border: 1px solid #3f463a;
    border-radius: 6px;
    padding: 9px 11px 11px;
    box-shadow: inset 0 2px 8px rgba(0,0,0,0.55);
  }}
  .solo-top {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-bottom: 8px;
  }}
  .kbd-wrap {{
    background: #0d0f0c; border: 2px solid #2b2f28; border-radius: 5px;
    padding: 7px 7px 9px; overflow-x: auto;
  }}
  .kbd-keys {{ position: relative; display: flex; height: 128px; min-width: 680px; }}
  .wkey {{
    flex: 1; background: linear-gradient(180deg, #ede4cc 0%, #d4c7a5 100%);
    border: 1px solid #6b614b; border-radius: 0 0 5px 5px; cursor: pointer;
    display: flex; flex-direction: column; justify-content: flex-end; align-items: center;
    padding-bottom: 5px; color: #4a4233; font-size: 9.5px; font-weight: 800;
  }}
  .wkey:hover {{ background: #f8f0dc; }}
  .wkey.active {{ background: linear-gradient(180deg, #fbbf24 0%, #d97706 100%); color: #1a0f02; }}
  .wkey.band-lit {{ background: linear-gradient(180deg, #86efac 0%, #22c55e 100%); color: #052e16; }}
  .wkey.nest-lit {{ background: linear-gradient(180deg, #38bdf8 0%, #0284c7 100%); color: #082f49; }}
  .bkey {{
    position: absolute; top: 0; width: 3.9%; height: 60%;
    background: linear-gradient(180deg, #2a2824 0%, #0d0c0b 100%);
    border: 1px solid #000; border-radius: 0 0 4px 4px; z-index: 4; cursor: pointer;
    box-shadow: 0 4px 6px rgba(0,0,0,0.75);
    display: flex; align-items: flex-end; justify-content: center; padding-bottom: 4px;
    color: #9c927d; font-size: 8.5px; font-weight: 700;
  }}
  .bkey.active {{ background: linear-gradient(180deg, #f59e0b 0%, #92400e 100%); color: #fff; }}
  .bkey.band-lit {{ background: linear-gradient(180deg, #4ade80 0%, #15803d 100%); color: #fff; }}
  .bkey.nest-lit {{ background: linear-gradient(180deg, #0ea5e9 0%, #0369a1 100%); color: #fff; }}

  .vintage-foot {{
    margin-top: 9px; display: flex; justify-content: space-between; flex-wrap: wrap;
    gap: 8px; font-size: 9.5px; color: var(--dim); letter-spacing: 0.05em; text-transform: uppercase;
  }}
  .vintage-foot a {{ color: var(--brass1); text-decoration: none; }}
</style>
</head>
<body>

<div class="cabinet">
  <div class="wood-cheek"></div>

  <div class="chassis">
    <!-- TOP RIVETED SERIAL PLATE + TRANSPORT + 1-CLICK NESTING SCENES + EJECT SELLOUT -->
    <div class="top-bar">
      <div class="brass-plate">
        <h1>HYPERTONE MK.I</h1>
        <div class="sub">SELF-ABSTRACTED SYNTHESIZER · AUTOSEED &amp; SPLINTERED HYPERSPHERES · REF: NITTA ET AL. · SER. 0247-KN</div>
      </div>

      <div class="transport-bar">
        <button type="button" class="vbtn" id="btn-play"><span class="led-lamp"></span>▶ AUTO BAND: OFF</button>
        <button type="button" class="vbtn" id="sc-lewis">Lewis ⊃ Church</button>
        <button type="button" class="vbtn" id="sc-moore">Moore ⊃ Yngwie</button>
        <button type="button" class="vbtn" id="sc-sid">Class. ⊃ SID</button>
        <button type="button" class="vbtn" id="sc-ji">Pure JI Crystal</button>
        <button type="button" class="vbtn" id="btn-rec">● TAPE REC</button>
        <div class="sellout-housing">
          <button type="button" class="eject-btn" id="btn-sellout">⏏ TOTAL SELLOUT</button>
        </div>
      </div>
    </div>

    <!-- UPPER 3 LABORATORY BAYS -->
    <div class="grid-upper">
      <!-- BAY I: PAIRED A (HOST) / B (NESTED GUEST) SLIDERS BELOW EACH OTHER + MASTER NESTING SLIDER -->
      <div class="bay">
        <div class="bay-hdr">
          <span>I. Graph Style Matrix: A (Host) ⊃ B (Nested) · {graph_n_str} Songs · Q={graph_q_str}</span>
          <span class="mark" id="nest-readout">A ⊃ B NESTING</span>
        </div>

        <div class="ab-grid-6" id="abStyleGrid"></div>

        <!-- MASTER A ⊃ B NESTING SLIDER + MODE + SUBDIVISION -->
        <div class="nest-strip">
          <div>
            <div class="meta-head">
              <div><span class="meta-lbl" style="color:#7dd3fc;">A ⊃ B Nesting Depth</span><span class="meta-sub">(0% Pure A → 100% Full B Inside A)</span></div>
              <div class="pot-val cyan" id="val-nestDepth">65%</div>
            </div>
            <input type="range" class="vslider cyan" id="sl-nestDepth" min="0" max="1" step="0.01" value="0.65" />
          </div>
          <div>
            <div class="led-row" style="margin-bottom:4px;">
              <button type="button" class="vbtn" id="nm-off">Flat A+B</button>
              <button type="button" class="vbtn lit-cyan" id="nm-pocket">Pocket A⊃B</button>
              <button type="button" class="vbtn" id="nm-full">Full A⊃B</button>
            </div>
            <div class="led-row" style="margin-bottom:0;">
              <button type="button" class="vbtn" id="ns-2">×2 (16th)</button>
              <button type="button" class="vbtn lit-cyan" id="ns-3">×3 (Trip)</button>
              <button type="button" class="vbtn" id="ns-4">×4 (32nd)</button>
            </div>
          </div>
        </div>
      </div>

      <!-- BAY II: META FADERS (HIT / EDGY / LIVE! / BPM) + BAND INSTRUMENTS -->
      <div class="bay">
        <div class="bay-hdr">
          <span>II. Meta Faders &amp; Band</span>
          <span class="mark">HIT · EDGY · LIVE! (88.3°)</span>
        </div>
        <div class="pots-grid-meta" id="metaPots"></div>

        <div class="sub-lbl">Active Band Instruments (Click To Mute/Unmute)</div>
        <div class="led-row">
          <button type="button" class="vbtn lit" id="inst-drums"><span class="led-lamp"></span>Drums</button>
          <button type="button" class="vbtn lit" id="inst-bass"><span class="led-lamp"></span>Bass</button>
          <button type="button" class="vbtn lit" id="inst-chords"><span class="led-lamp"></span>Chords</button>
          <button type="button" class="vbtn lit-green" id="inst-lead"><span class="led-lamp"></span>Lead: FULL AUTO</button>
        </div>
        <div class="sub-lbl">User Keys → Auto Sequence Steering</div>
        <div class="led-row">
          <button type="button" class="vbtn" id="ks-off">Keys: Solo Only</button>
          <button type="button" class="vbtn" id="ks-motif">Steer Motif</button>
          <button type="button" class="vbtn lit-cyan" id="ks-both">Steer Chord+Motif</button>
        </div>
        <div class="sub-lbl">Auto-Lead Voice Override</div>
        <div class="led-row" style="margin-bottom:0;">
          <button type="button" class="vbtn lit" id="av-auto">Auto-Graph</button>
          <button type="button" class="vbtn" id="av-blues">Force Guitar</button>
          <button type="button" class="vbtn" id="av-sid">Force SID</button>
          <button type="button" class="vbtn" id="av-organ">Force Organ</button>
        </div>
      </div>

      <!-- BAY III: BACKLIT VU METERS + SHARDS + RED PLENTY + STATUS -->
      <div class="bay">
        <div class="bay-hdr">
          <span>III. Kantorovich–Novozhilov</span>
          <span class="mark" id="chord-readout">Em · IDLE</span>
        </div>

        <div class="meters-row">
          <div class="vu-meter">
            <div class="vu-title">D_eff DIM</div>
            <div class="vu-num" id="vu-deff">2.45D</div>
            <div class="vu-arc"></div>
            <div class="vu-needle" id="ndl-deff"></div>
            <div class="vu-pin"></div>
          </div>
          <div class="vu-meter">
            <div class="vu-title">P(HIT)</div>
            <div class="vu-num" id="vu-phit">0.82</div>
            <div class="vu-arc"></div>
            <div class="vu-needle" id="ndl-phit"></div>
            <div class="vu-pin"></div>
          </div>
          <div class="vu-meter" title="Real-time Causal Autoseed Compression Rate (Human Band: 1.66–3.49 b/note)">
            <div class="vu-title">BITS/NOTE</div>
            <div class="vu-num" id="vu-bpn">2.58b</div>
            <div class="vu-arc"></div>
            <div class="vu-needle" id="ndl-bpn"></div>
            <div class="vu-pin"></div>
          </div>
        </div>

        <div class="sub-lbl">Hypersphere Shard Bank</div>
        <div class="led-row">
          <button type="button" class="vbtn" id="sh-kmer">K-mer</button>
          <button type="button" class="vbtn" id="sh-pwm">PWM-ADM</button>
          <button type="button" class="vbtn lit" id="sh-lc">Layer Cake</button>
        </div>

        <div class="sub-lbl">Red Plenty α · Guard · Metric · Pure JI</div>
        <div class="led-row">
          <button type="button" class="vbtn" id="rp-0">α=0 Loc</button>
          <button type="button" class="vbtn lit" id="rp-1">α=.5</button>
          <button type="button" class="vbtn" id="rp-2">α=1 Atl</button>
          <button type="button" class="vbtn lit-green" id="ng-btn">Guard ON</button>
          <button type="button" class="vbtn lit" id="mt-btn">Σ⁻¹</button>
          <button type="button" class="vbtn" id="am-btn">JI Pure</button>
        </div>

        <div class="status-strip" id="status-strip">READY · Click ▶ AUTO BAND, Lewis ⊃ Church, or play keys below!</div>
      </div>
    </div>

    <!-- LOWER DECK: SEPARATE SOLO SYNTH KEYBOARD -->
    <div class="solo-deck">
      <div class="solo-top">
        <div>
          <span style="font-size:11px;font-weight:800;letter-spacing:0.09em;text-transform:uppercase;color:var(--silk);">
            IV. Separate Solo Synth Keyboard (Play Live — Also Triggers Live B-Nesting!)
          </span>
          <span style="font-size:9.5px;color:var(--dim);margin-left:8px;">Keys A–K / W–P · Space = Start/Stop</span>
        </div>
        <div class="led-row" style="margin:0;">
          <span style="font-size:9.5px;color:var(--brass1);align-self:center;margin-right:3px;">SOLO VOICE:</span>
          <button type="button" class="vbtn" id="si-ladder">24dB Ladder</button>
          <button type="button" class="vbtn lit" id="si-blues">Blues Guitar</button>
          <button type="button" class="vbtn" id="si-sid">Warm 6581 SID</button>
          <button type="button" class="vbtn" id="si-harp">Harpsichord</button>
          <button type="button" class="vbtn" id="si-organ">Church Organ</button>
          <button type="button" class="vbtn" id="si-bell">JI Crystal Bell</button>
          <button type="button" class="vbtn" id="si-piano">Debussy Glass</button>
        </div>
      </div>
      <div class="kbd-wrap">
        <div class="kbd-keys" id="kbdKeys"></div>
      </div>
    </div>

    <div class="vintage-foot">
      <span>MARKINGS: HYPERTONE MK.I · AUTOSEED 3-MER · GRAPH Q={graph_q_str} · A ⊃ B NESTING · LIVE! (88.3°) · SPLINTERED HYPERSPHERES · SHARDS · KANTOROVICH–NOVOZHILOV · NO 8.888=9</span>
      <span><a href="../ribbons_cross_mixes/ribbons_cross_mixes_website.html">Ribbons Mixes</a> · <a href="../anti_merzbow/anti_merzbow_website.html">Anti-Merzbow Lab</a></span>
    </div>
  </div>

  <div class="wood-cheek"></div>
</div>

<script>
(function() {{
"use strict";

const ATLAS = {atlas_mini};
const GRAPH_DATA = {graph_mini};
const GRAPH_POTS = GRAPH_DATA.pots;
const CODEC = {codec_mini};

const statusEl = document.getElementById("status-strip");
function setStatus(msg, isErr) {{
  if (!statusEl) return;
  statusEl.textContent = msg;
  statusEl.style.color = isErr ? "#fca5a5" : "#86efac";
}}
window.addEventListener("error", e => setStatus("JS ERR: " + (e.message || e), true));

// ============================================================================
// INSTRUMENT STATE: PAIRED A (HOST) & B (NESTED GUEST) + DUAL CODEC + LIVE!
// ============================================================================
const ST = {{
  // Row A: Macro Host weights G1..G6 (default: Classical Church Host + subtle Rock/Blues)
  a: [0.15, 0.25, 0.05, 0.10, 0.20, 0.85],
  // Row B: Micro Nested Guest weights G1..G6 (default: Rock×Reggae + Metal/Shred -> Lewis ⊃ Church!)
  b: [0.75, 0.20, 0.80, 0.15, 0.05, 0.00],
  nestMode: 'pocket',   // 'off' (Flat A+B) | 'pocket' (Pocket A⊃B) | 'full' (Full A⊃B)
  nestDepth: 0.65,      // 0..1 nesting prominence
  nestSubdiv: 3,        // 2 | 3 | 4
  // Meta Faders
  hit: 0.74,
  edgy: 0.42,
  live: 0.62,
  bpm: 112,
  sellout: false,
  jiPure: false,
  // Band Controls
  inst: {{ drums: true, bass: true, chords: true, lead: true }},
  keySteer: 'both',          // 'off' (Solo Only) | 'motif' (Steer Motif) | 'both' (Steer Chord + Motif!)
  userChord: null,           // Dynamic chord built from user's played key!
  userChordBarsLeft: 0,      // Holds user-steered harmony for 2 bars (or until next user key!)
  userPhrase: [],            // Recent intervals played by user for immediate Auto-Band motif development!
  userPhraseCursor: 0,
  userPhraseFresh: 0,        // Countdown of steps where band actively echoes/develops user's motif!
  autoVoiceOverride: 'auto', // 'auto' | 'blues' | 'sid' | 'organ'
  soloInst: 'blues',         // Default Blues Guitar so user can test guitar on 1st keypress!
  // Journey Controls
  shard: 'layercake',
  alpha: 0.5,
  guard: true,
  metric: 'riemannian',
  // Runtime + Causal Dual Codec State
  playing: false,
  recording: false,
  barIdx: 0,
  stepIdx: 0,
  lastMidi: 64,
  userMotif: [64, 67, 71, 69, 64, 71],
  ivHist: [],
  locUni: new Int32Array(25),
  locTot: 0,
  locBi: {{}},
  locTri: {{}},
  themeSeed: [],
  emaBpn: 2.58,
}};

function resetCodecHistory() {{
  ST.ivHist = [];
  ST.locUni = new Int32Array(25);
  ST.locTot = 0;
  ST.locBi = {{}};
  ST.locTri = {{}};
  ST.themeSeed = [];
  ST.emaBpn = 2.58;
}}

function tableProb(tbl, x, prev1, prev2) {{
  let p = tbl.uni[x] || (1.0 / 25.0);
  if (prev1 >= 0) {{
    const biArr = tbl.bi[String(prev1)];
    if (biArr) {{
      let hitP = 0.0;
      for (let i = 0; i < biArr.length; i++) if (biArr[i][0] === x) {{ hitP = biArr[i][1]; break; }}
      p = 0.65 * hitP + 0.35 * p;
    }}
  }}
  if (prev1 >= 0 && prev2 >= 0) {{
    const triArr = tbl.tri[`${{prev2}},${{prev1}}`];
    if (triArr) {{
      let hitP = 0.0;
      for (let i = 0; i < triArr.length; i++) if (triArr[i][0] === x) {{ hitP = triArr[i][1]; break; }}
      p = 0.72 * hitP + 0.28 * p;
    }}
  }}
  return Math.max(p, 1e-6);
}}

function localOnlineProb(x, prev1, prev2) {{
  const p1 = (ST.locUni[x] + 0.35) / (ST.locTot + 0.35 * 25);
  let p2 = p1;
  if (prev1 >= 0 && ST.locBi[prev1]) {{
    const m = ST.locBi[prev1];
    p2 = ((m[x] || 0) + 0.8 * p1) / (m._t + 0.8);
  }}
  let p3 = p2;
  if (prev1 >= 0 && prev2 >= 0) {{
    const k = `${{prev2}},${{prev1}}`;
    if (ST.locTri[k]) {{
      const m = ST.locTri[k];
      p3 = ((m[x] || 0) + 0.8 * p2) / (m._t + 0.8);
    }}
  }}
  return Math.max(p3, 1e-6);
}}

function dualCodecDistribution(weights, curMidi) {{
  const L = ST.ivHist.length;
  const prev1 = L >= 1 ? ST.ivHist[L - 1] : -1;
  const prev2 = L >= 2 ? ST.ivHist[L - 2] : -1;
  const wA = ST.alpha + (1.0 - ST.alpha) * Math.exp(-L / 18.0);
  const probs = new Float64Array(25);
  let sum = 0;
  for (let x = 0; x < 25; x++) {{
    const pGlob = tableProb(CODEC.global, x, prev1, prev2);
    let pPot = 0;
    for (let k = 0; k < weights.length; k++) {{
      if (weights[k] > 0.01) pPot += weights[k] * tableProb(CODEC.pots[k], x, prev1, prev2);
    }}
    const pAtlas = 0.55 * pPot + 0.45 * pGlob;
    const pLoc = localOnlineProb(x, prev1, prev2);
    let p = (ST.alpha <= 0.0) ? pLoc : ((ST.alpha >= 1.0) ? pAtlas : (wA * pAtlas + (1.0 - wA) * pLoc));
    if (curMidi !== null) {{
      const cand = curMidi + (x - 12);
      if (cand < 54 || cand > 86) p *= 0.01;
    }}
    probs[x] = Math.max(p, 1e-7);
    sum += probs[x];
  }}
  for (let x = 0; x < 25; x++) probs[x] /= sum;
  return probs;
}}

function observeNoteAndCompress(newMidi, weights) {{
  const iv = Math.max(-12, Math.min(12, newMidi - ST.lastMidi)) + 12;
  const probs = dualCodecDistribution(weights, null);
  const bits = -Math.log2(Math.max(probs[iv], 1e-7));
  ST.emaBpn = 0.88 * ST.emaBpn + 0.12 * bits;

  const L = ST.ivHist.length;
  const prev1 = L >= 1 ? ST.ivHist[L - 1] : -1;
  const prev2 = L >= 2 ? ST.ivHist[L - 2] : -1;
  ST.locUni[iv]++; ST.locTot++;
  if (prev1 >= 0) {{
    if (!ST.locBi[prev1]) ST.locBi[prev1] = {{ _t: 0 }};
    ST.locBi[prev1][iv] = (ST.locBi[prev1][iv] || 0) + 1;
    ST.locBi[prev1]._t++;
  }}
  if (prev1 >= 0 && prev2 >= 0) {{
    const k = `${{prev2}},${{prev1}}`;
    if (!ST.locTri[k]) ST.locTri[k] = {{ _t: 0 }};
    ST.locTri[k][iv] = (ST.locTri[k][iv] || 0) + 1;
    ST.locTri[k]._t++;
  }}
  ST.ivHist.push(iv);
  if (ST.ivHist.length === 8 && ST.themeSeed.length === 0) ST.themeSeed = ST.ivHist.slice(0, 8);
  if (ST.ivHist.length > 256) ST.ivHist.shift();
  ST.lastMidi = newMidi;
  updateMeters();
}}

// Progressions (Church / Sober-Edgy / Altered / Total Sellout!)
const PROG_SOBER = [
  {{ name: "Em",    root: 40, chord: [64, 67, 71] }},
  {{ name: "Em",    root: 40, chord: [64, 67, 71] }},
  {{ name: "C",     root: 36, chord: [60, 64, 67] }},
  {{ name: "D",     root: 38, chord: [62, 66, 69] }},
  {{ name: "Em",    root: 40, chord: [64, 67, 71] }},
  {{ name: "G",     root: 43, chord: [67, 71, 74] }},
  {{ name: "Fmaj7", root: 41, chord: [65, 69, 72, 76] }},
  {{ name: "B7",    root: 35, chord: [63, 66, 71] }},
];
const PROG_CHURCH = [
  {{ name: "C [Hymn]",  root: 36, chord: [60, 64, 67, 72] }},
  {{ name: "G [Hymn]",  root: 43, chord: [59, 62, 67, 71] }},
  {{ name: "Am [Hymn]", root: 45, chord: [60, 64, 69, 72] }},
  {{ name: "Em [Hymn]", root: 40, chord: [59, 64, 67, 71] }},
  {{ name: "F [Hymn]",  root: 41, chord: [60, 65, 69, 72] }},
  {{ name: "C [Hymn]",  root: 36, chord: [60, 64, 67, 72] }},
  {{ name: "Dm [Hymn]", root: 38, chord: [62, 65, 69, 74] }},
  {{ name: "G7 [Hymn]", root: 43, chord: [59, 62, 65, 67] }},
];
const PROG_EDGY = [
  {{ name: "Em9",       root: 40, chord: [64, 67, 71, 74] }},
  {{ name: "Fmaj7#11",  root: 41, chord: [65, 69, 71, 76] }},
  {{ name: "Bbmaj7#11", root: 46, chord: [70, 74, 76, 81] }},
  {{ name: "C#m7b5",    root: 37, chord: [61, 64, 67, 71] }},
];
const PROG_SELLOUT = [
  {{ name: "Em [SELL]", root: 40, chord: [64, 67, 71] }},
  {{ name: "G  [SELL]", root: 43, chord: [67, 71, 74] }},
  {{ name: "C  [SELL]", root: 36, chord: [60, 64, 67] }},
  {{ name: "D  [SELL]", root: 38, chord: [62, 66, 69] }},
];

// ============================================================================
// BUILD PAIRED A (HOST) / B (NESTED) SLIDERS DIRECTLY BELOW EACH OTHER!
// ============================================================================
const SL_REFS = {{}};
const pctFmt = v => Math.round(v * 100) + "%";

const abGrid = document.getElementById("abStyleGrid");
GRAPH_POTS.forEach((pot, idx) => {{
  const card = document.createElement("div");
  card.className = "ab-card";
  card.title = `${{pot.pot_id}} (${{pot.name}}) | Exemplar: ${{pot.centroid_exemplar}} | Top 3-mer: [${{pot.real_top_3mers[0].join(', ')}}]`;
  card.innerHTML = `
    <div class="ab-title">
      <span class="ab-name">${{pot.pot_id}} · ${{pot.name}}</span>
      <span class="ab-sub">${{pot.sub}}</span>
    </div>
    <div class="slider-row">
      <span class="tag-a">A·HOST</span>
      <input type="range" class="vslider amber" id="sl-a${{idx}}" min="0" max="1" step="0.01" value="${{ST.a[idx]}}" />
      <span class="pot-val" id="vl-a${{idx}}">${{pctFmt(ST.a[idx])}}</span>
    </div>
    <div class="slider-row">
      <span class="tag-b">B·NEST</span>
      <input type="range" class="vslider cyan" id="sl-b${{idx}}" min="0" max="1" step="0.01" value="${{ST.b[idx]}}" />
      <span class="pot-val cyan" id="vl-b${{idx}}">${{pctFmt(ST.b[idx])}}</span>
    </div>
  `;
  abGrid.appendChild(card);

  const slA = card.querySelector(`#sl-a${{idx}}`);
  const vlA = card.querySelector(`#vl-a${{idx}}`);
  const slB = card.querySelector(`#sl-b${{idx}}`);
  const vlB = card.querySelector(`#vl-b${{idx}}`);

  const setA = (v, trig) => {{
    ST.a[idx] = Math.max(0, Math.min(1, Number(v)));
    slA.value = ST.a[idx]; vlA.textContent = pctFmt(ST.a[idx]);
    if (trig) updateMeters();
  }};
  const setB = (v, trig) => {{
    ST.b[idx] = Math.max(0, Math.min(1, Number(v)));
    slB.value = ST.b[idx]; vlB.textContent = pctFmt(ST.b[idx]);
    if (trig) updateMeters();
  }};
  slA.addEventListener("input", () => {{ initAudio(); setA(slA.value, true); }});
  slB.addEventListener("input", () => {{ initAudio(); setB(slB.value, true); }});
  SL_REFS["a" + idx] = setA;
  SL_REFS["b" + idx] = setB;
}});

// Master A ⊃ B Nesting Depth Slider
const slNest = document.getElementById("sl-nestDepth");
const vlNest = document.getElementById("val-nestDepth");
function setNestDepth(v, trig) {{
  ST.nestDepth = Math.max(0, Math.min(1, Number(v)));
  slNest.value = ST.nestDepth;
  vlNest.textContent = pctFmt(ST.nestDepth);
  if (trig) updateMeters();
}}
slNest.addEventListener("input", () => {{ initAudio(); setNestDepth(slNest.value, true); }});
SL_REFS.nestDepth = setNestDepth;

// Meta Faders (Hit / Edgy / LIVE! / Tempo)
const metaBox = document.getElementById("metaPots");
function addMetaSlider(id, label, sub, minV, maxV, initV, cls, fmtFn, onChg, tip) {{
  const c = document.createElement("div");
  c.className = "meta-card";
  if (tip) c.title = tip;
  const stepV = (maxV - minV) <= 2 ? 0.01 : 1;
  c.innerHTML = `
    <div class="meta-head">
      <div><span class="meta-lbl">${{label}}</span><span class="meta-sub">${{sub}}</span></div>
      <div class="pot-val" id="vl-${{id}}">${{fmtFn(initV)}}</div>
    </div>
    <input type="range" class="vslider ${{cls}}" id="sl-${{id}}" min="${{minV}}" max="${{maxV}}" step="${{stepV}}" value="${{initV}}" />
  `;
  metaBox.appendChild(c);
  const sl = c.querySelector(`#sl-${{id}}`);
  const vl = c.querySelector(`#vl-${{id}}`);
  const setV = (v, trig) => {{
    const val = Math.max(minV, Math.min(maxV, Number(v)));
    sl.value = val; vl.textContent = fmtFn(val);
    if (trig) onChg(val);
  }};
  sl.addEventListener("input", () => {{ initAudio(); setV(sl.value, true); }});
  SL_REFS[id] = setV;
}}

addMetaSlider("hit",  "Hit Fader",  "λ_hit Hook",         0, 1, ST.hit,  "amber", pctFmt, v => {{ ST.hit = v; updateMeters(); }});
addMetaSlider("edgy", "Edgy Fader", "Σ⁻¹ Escape",         0, 1, ST.edgy, "cyan",  v => (v * 2.8).toFixed(1) + "σ", v => {{ ST.edgy = v; updateMeters(); }});
addMetaSlider("live", "LIVE! Fader","88.3° Stage/Rubato", 0, 1, ST.live, "amber", pctFmt, v => {{ ST.live = v; updateMeters(); }},
              "Empirical LIVE! vector (88.3° orthogonal to Hit): +bar_burst_cv, -literal_repeat, +chorus_lift, ±24ms human rubato!");
addMetaSlider("bpm",  "Tempo",      "BPM Clock",         74, 138, ST.bpm, "",     v => Math.round(v), v => {{ ST.bpm = Math.round(v); restartBand(); }});

// ============================================================================
// BULLETPROOF WEBAUDIO ENGINE (SAFARI/CHROME/HTMLPREVIEW SAFE + LOUD GUITAR!)
// ============================================================================
let ctx = null, comp = null, master = null, revNode = null, revWet = null, driveCurve = null;
let bandTimer = null, mediaDest = null, mediaRec = null, recChunks = [];

function midiToHz(m) {{ return 440.0 * Math.pow(2.0, (m - 69.0) / 12.0); }}

function makeDrive(a) {{
  const n = 512, c = new Float32Array(n);
  for (let i = 0; i < n; i++) {{ const x = (i * 2) / n - 1; c[i] = Math.tanh(x * a) / Math.tanh(a); }}
  return c;
}}

function makeHall(ac) {{
  const sr = ac.sampleRate, len = Math.floor(sr * 2.0), b = ac.createBuffer(2, len, sr);
  for (let ch = 0; ch < 2; ch++) {{
    const d = b.getChannelData(ch); let lp = 0;
    for (let i = 0; i < len; i++) {{ lp = 0.76 * lp + 0.24 * (Math.random() * 2 - 1); d[i] = lp * Math.pow(1 - i / len, 2.7); }}
  }}
  return b;
}}

function safePanner(panVal) {{
  if (typeof ctx.createStereoPanner === "function") {{
    const p = ctx.createStereoPanner();
    p.pan.value = Math.max(-1, Math.min(1, panVal));
    return p;
  }}
  return ctx.createGain();
}}

function initAudio() {{
  try {{
    if (ctx) {{
      if (ctx.state === "suspended") ctx.resume();
      return true;
    }}
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) {{ setStatus("WebAudio not supported in this browser", true); return false; }}
    ctx = new AC();
    driveCurve = makeDrive(2.6);
    comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -10; comp.ratio.value = 3.0;
    master = ctx.createGain(); master.gain.value = 0.88;
    revNode = ctx.createConvolver(); revNode.buffer = makeHall(ctx);
    revWet = ctx.createGain(); revWet.gain.value = 0.22;
    revNode.connect(revWet); revWet.connect(comp);
    comp.connect(master); master.connect(ctx.destination);
    try {{
      if (typeof ctx.createMediaStreamDestination === "function") {{
        mediaDest = ctx.createMediaStreamDestination();
        master.connect(mediaDest);
      }}
    }} catch (e) {{ mediaDest = null; }}
    if (ctx.state === "suspended") ctx.resume();
    return true;
  }} catch (err) {{
    setStatus("AUDIO INIT ERR: " + err.message, true);
    return false;
  }}
}}

function safeNow(startTime) {{
  const floorT = ctx.currentTime + 0.004;
  return (startTime !== null && startTime > floorT) ? startTime : floorT;
}}

// --- DRUMS ---
function hitKick(vel, startTime = null) {{
  const now = safeNow(startTime);
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.type = 'sine';
  o.frequency.setValueAtTime(135, now);
  o.frequency.exponentialRampToValueAtTime(44, now + 0.11);
  g.gain.setValueAtTime(Math.max(0.01, vel), now);
  g.gain.exponentialRampToValueAtTime(0.0005, now + 0.24);
  o.connect(g); g.connect(comp); o.start(now); o.stop(now + 0.26);
}}
function hitSnare(vel, isRim, startTime = null) {{
  const now = safeNow(startTime);
  const dur = isRim ? 0.06 : 0.16;
  const len = Math.floor(ctx.sampleRate * dur);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * 0.28));
  const src = ctx.createBufferSource(); src.buffer = buf;
  const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = isRim ? 1650 : 1150; f.Q.value = isRim ? 3.5 : 1.1;
  const g = ctx.createGain(); g.gain.value = Math.max(0.01, vel);
  src.connect(f); f.connect(g); g.connect(comp); g.connect(revNode);
  src.start(now);
}}
function hitHat(vel, startTime = null) {{
  const now = safeNow(startTime);
  const len = Math.floor(ctx.sampleRate * 0.045);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * 0.22));
  const src = ctx.createBufferSource(); src.buffer = buf;
  const f = ctx.createBiquadFilter(); f.type = 'highpass'; f.frequency.value = 6800;
  const g = ctx.createGain(); g.gain.value = Math.max(0.01, vel);
  src.connect(f); f.connect(g); g.connect(comp); src.start(now);
}}

// --- MULTI-INSTRUMENT SYNTH VOICES (CRASH-PROOF MONOTONIC ENVELOPES + SINGING GUITAR + CHURCH ORGAN!) ---
function playSynthVoice(instName, midi, durSec, vel, panVal, bendSemi = 0, startTime = null) {{
  if (!initAudio()) return;
  const now = safeNow(startTime);
  const dur = Math.max(0.06, durSec);
  const v = Math.max(0.02, vel);
  const hz = midiToHz(midi);
  const pan = safePanner(panVal);
  const amp = ctx.createGain();

  if (instName === 'organ') {{
    // Warm Pipe / Church Organ (Drawbars 16' + 8' + 4' + 2-2/3'!) — perfect Host for Lewis ⊃ Church!
    const bars = [[0.5, 0.30], [1.0, 0.50], [2.0, 0.28], [3.0, 0.14], [4.0, 0.08]];
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 3200;
    amp.gain.setValueAtTime(0.0005, now);
    amp.gain.linearRampToValueAtTime(v * 0.62, now + 0.030);
    amp.gain.setValueAtTime(v * 0.58, now + dur * 0.85);
    amp.gain.exponentialRampToValueAtTime(0.0005, now + dur + 0.25);
    bars.forEach(([mul, wt]) => {{
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine'; o.frequency.value = hz * mul;
      g.gain.value = wt;
      o.connect(g); g.connect(f);
      o.start(now); o.stop(now + dur + 0.28);
    }});
    f.connect(amp); amp.connect(pan); pan.connect(comp); pan.connect(revNode);
    return;
  }}

  if (instName === 'bell' || instName === 'piano') {{
    const partials = (instName === 'bell') ? [[1, 0.72, 1.0], [2, 0.22, 0.5], [3, 0.07, 0.28]] : [[1, 0.65, 1.0], [2, 0.28, 0.65], [3, 0.10, 0.4]];
    partials.forEach(([mul, wt, decF]) => {{
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine'; o.frequency.value = hz * mul;
      g.gain.setValueAtTime(0.0005, now);
      g.gain.linearRampToValueAtTime(v * wt, now + 0.010);
      g.gain.exponentialRampToValueAtTime(0.0005, now + dur * decF + 0.42);
      o.connect(g); g.connect(pan);
      o.start(now); o.stop(now + dur * decF + 0.46);
    }});
    pan.connect(comp); pan.connect(revNode);
    return;
  }}

  if (instName === 'harp') {{
    const o = ctx.createOscillator(); o.type = 'sawtooth'; o.frequency.value = hz;
    const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = Math.min(4800, hz * 3.6); f.Q.value = 1.4;
    amp.gain.setValueAtTime(0.0005, now);
    amp.gain.linearRampToValueAtTime(v * 0.92, now + 0.004);
    amp.gain.exponentialRampToValueAtTime(0.0005, now + dur * 0.85 + 0.18);
    o.connect(f); f.connect(amp); amp.connect(pan); pan.connect(comp); pan.connect(revNode);
    o.start(now); o.stop(now + dur + 0.22);
    return;
  }}

  if (instName === 'sid') {{
    const o1 = ctx.createOscillator(); o1.type = 'square'; o1.frequency.value = hz;
    const o2 = ctx.createOscillator(); o2.type = 'triangle'; o2.frequency.value = hz * 1.0025;
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 2600 + 1100 * ST.edgy; f.Q.value = 2.2;
    amp.gain.setValueAtTime(0.0005, now);
    amp.gain.linearRampToValueAtTime(v * 0.62, now + 0.008);
    amp.gain.exponentialRampToValueAtTime(0.0005, now + dur + 0.14);
    o1.connect(f); o2.connect(f); f.connect(amp); amp.connect(pan); pan.connect(comp); pan.connect(revNode);
    o1.start(now); o2.start(now); o1.stop(now + dur + 0.18); o2.stop(now + dur + 0.18);
    return;
  }}

  if (instName === 'blues') {{
    // UPGRADED LOUD, SINGING, 100% CRASH-PROOF ELECTRIC GUITAR!
    // Uses detune for 4.45 Hz vibrato (zero conflict with frequency bend!) + strictly monotonic ramps!
    const o1 = ctx.createOscillator(); o1.type = 'sawtooth';
    const o2 = ctx.createOscillator(); o2.type = 'triangle';
    const startHz = Math.max(40, midiToHz(midi + bendSemi));
    const bendT = now + Math.min(0.16, dur * 0.42);
    o1.frequency.setValueAtTime(startHz, now);
    o2.frequency.setValueAtTime(startHz * 2.002, now);
    if (Math.abs(bendSemi) > 0.05) {{
      o1.frequency.exponentialRampToValueAtTime(hz, bendT);
      o2.frequency.exponentialRampToValueAtTime(hz * 2.002, bendT);
    }}
    const vib = ctx.createOscillator(), vg = ctx.createGain();
    vib.frequency.value = 4.45;
    vg.gain.value = 22.0; // ±22 cents human vibrato cleanly on detune!
    vib.connect(vg); vg.connect(o1.detune); vg.connect(o2.detune);

    const g1 = ctx.createGain(); g1.gain.value = 0.78;
    const g2 = ctx.createGain(); g2.gain.value = 0.28;
    const sh = ctx.createWaveShaper(); sh.curve = driveCurve;
    const midBoost = ctx.createBiquadFilter(); midBoost.type = 'peaking'; midBoost.frequency.value = 1150; midBoost.Q.value = 1.6; midBoost.gain.value = 5.5;
    const cab = ctx.createBiquadFilter(); cab.type = 'lowpass'; cab.frequency.value = 3200; cab.Q.value = 1.8;

    const tAtk = now + 0.012;
    const tSus = Math.max(tAtk + 0.030, now + dur * 0.78);
    const tEnd = tSus + 0.24;
    amp.gain.setValueAtTime(0.0005, now);
    amp.gain.linearRampToValueAtTime(v * 1.08, tAtk);
    amp.gain.exponentialRampToValueAtTime(Math.max(0.001, v * 0.72), tSus);
    amp.gain.exponentialRampToValueAtTime(0.0005, tEnd);

    o1.connect(g1); o2.connect(g2); g1.connect(sh); g2.connect(sh);
    sh.connect(midBoost); midBoost.connect(cab); cab.connect(amp);
    amp.connect(pan); pan.connect(comp); pan.connect(revNode);
    o1.start(now); o2.start(now); vib.start(now);
    o1.stop(tEnd + 0.04); o2.stop(tEnd + 0.04); vib.stop(tEnd + 0.04);
    return;
  }}

  // Default: 24 dB/oct Analog Ladder Synth!
  const o1 = ctx.createOscillator(); o1.type = 'sawtooth'; o1.frequency.value = hz;
  const o2 = ctx.createOscillator(); o2.type = 'triangle'; o2.frequency.value = hz * 0.5015;
  const sh = ctx.createWaveShaper(); sh.curve = driveCurve;
  const f1 = ctx.createBiquadFilter(); f1.type = 'lowpass'; f1.Q.value = 2.2;
  const f2 = ctx.createBiquadFilter(); f2.type = 'lowpass'; f2.Q.value = 2.8;
  const fc = 950 + 1800 * ST.edgy;
  [f1, f2].forEach(fl => {{
    fl.frequency.setValueAtTime(fc * 0.7, now);
    fl.frequency.exponentialRampToValueAtTime(Math.min(7200, fc * 3.1), now + 0.018);
    fl.frequency.exponentialRampToValueAtTime(fc, now + dur * 0.7 + 0.14);
  }});
  amp.gain.setValueAtTime(0.0005, now);
  amp.gain.linearRampToValueAtTime(v * 0.65, now + 0.010);
  amp.gain.exponentialRampToValueAtTime(0.0005, now + dur + 0.22);
  o1.connect(sh); o2.connect(sh); sh.connect(f1); f1.connect(f2); f2.connect(amp); amp.connect(pan);
  pan.connect(comp); pan.connect(revNode);
  o1.start(now); o2.start(now); o1.stop(now + dur + 0.26); o2.stop(now + dur + 0.26);
}}

function mixProfileFromVec(vec) {{
  let sumW = 0;
  for (let i = 0; i < GRAPH_POTS.length; i++) sumW += vec[i];
  const weights = GRAPH_POTS.map((_, i) => sumW > 1e-4 ? vec[i] / sumW : (1.0 / GRAPH_POTS.length));
  let domIdx = 0;
  for (let i = 1; i < weights.length; i++) if (weights[i] > weights[domIdx]) domIdx = i;
  const avg = key => GRAPH_POTS.reduce((acc, p, i) => acc + weights[i] * p.profile[key], 0);
  let r = Math.random(), acc = 0, pickIdx = domIdx;
  for (let i = 0; i < weights.length; i++) {{ acc += weights[i]; if (r <= acc) {{ pickIdx = i; break; }} }}
  return {{
    weights, sumW, domIdx, domPot: GRAPH_POTS[domIdx], pickIdx, pickPot: GRAPH_POTS[pickIdx],
    offbeat: avg("offbeat_rate"), breath: avg("breath_ratio"), chrom: avg("chromatic_rate"),
    leap: avg("wide_leap_rate"), density: avg("density_nps"), medianMidi: avg("median_midi"), repRate: avg("rep_rate"),
  }};
}}

const NOTE_NAMES_12 = ["C","C#","D","Eb","E","F","F#","G","Ab","A","Bb","B"];
function chordFromUserMidi(m, isChurch) {{
  const pc = ((m % 12) + 12) % 12;
  let rootBass = 36 + pc;
  if (rootBass > 47) rootBass -= 12;
  const baseMid = 60 + pc;
  // Build rich diatonic triad/7th matching minor/major vibe (Church uses warm major/minor hymn voicing!)
  const minorPcs = new Set([4, 9, 2, 11, 1, 6]); // E, A, D, B, C#, F# -> minor; C, G, F, Bb, Eb, Ab -> major!
  const isMin = isChurch ? (pc === 9 || pc === 4 || pc === 2) : minorPcs.has(pc);
  const third = isMin ? 3 : 4;
  const sev = (ST.edgy > 0.55) ? 10 : 12;
  return {{
    name: `${{NOTE_NAMES_12[pc]}}${{isMin ? 'm' : ''}} [KEYS]`,
    root: rootBass,
    chord: [baseMid, baseMid + third, baseMid + 7, baseMid + sev],
  }};
}}

function activeChord(hostProf) {{
  if (ST.sellout) return PROG_SELLOUT[ST.barIdx % 4];
  if (ST.keySteer === 'both' && ST.userChord && ST.userChordBarsLeft > 0) return ST.userChord;
  if (ST.edgy > 0.72) return PROG_EDGY[ST.barIdx % PROG_EDGY.length];
  // Use solemn 4-part Church Hymn harmony when G6 Classical leads Row A!
  if (hostProf && hostProf.domIdx === 5 && ST.a[5] >= 0.65) return PROG_CHURCH[ST.barIdx % PROG_CHURCH.length];
  return PROG_SOBER[ST.barIdx % PROG_SOBER.length];
}}

function mapVoice(v) {{
  if (ST.jiPure) return 'bell';
  if (ST.autoVoiceOverride !== 'auto') return ST.autoVoiceOverride;
  return (v === 'moog') ? 'ladder' : v;
}}

// ============================================================================
// AUTO-BAND ENGINE (ROW A = MACRO HOST ⊃ ROW B = MICRO NESTED GUEST!)
// ============================================================================
function bandTick() {{
  if (!ctx || !ST.playing) return;
  const stepSec = (60.0 / ST.bpm) * 0.5;
  const s = ST.stepIdx % 8;

  // In Flat A+B mode, blend A and B horizontally; in Pocket/Full A⊃B mode, A is pure Host & B is pure Nested Guest!
  const effectiveHostVec = (ST.nestMode === 'off')
    ? ST.a.map((av, i) => av * (1.0 - 0.5 * ST.nestDepth) + ST.b[i] * (0.5 * ST.nestDepth))
    : ST.a;
  const gmA = mixProfileFromVec(effectiveHostVec);
  const gmB = mixProfileFromVec(ST.b);
  const ch = activeChord(gmA);
  const dom = gmA.domPot;

  document.getElementById("chord-readout").textContent = `${{ch.name}} · A:${{dom.pot_id}}`;
  const liveAmt = ST.sellout ? 0.0 : ST.live;
  const isBurstBar = (ST.barIdx % 4 === 3) || (ST.barIdx % 8 >= 4);
  const dynSwell = 1.0 + liveAmt * (isBurstBar ? 0.26 : -0.16);
  const jitter = (sc = 1.0) => ctx.currentTime + 0.005 + Math.random() * 0.022 * liveAmt * sc;
  const laidBack = () => ctx.currentTime + 0.005 + (0.008 + Math.random() * 0.014) * liveAmt;
  revWet.gain.setTargetAtTime(0.12 + 0.22 * liveAmt + 0.26 * (ST.jiPure ? 1.0 : gmA.breath * 2.0) + 0.10 * ST.edgy, ctx.currentTime, 0.08);

  const syncopation = Math.max(0, Math.min(1, (gmA.offbeat - 0.28) / 0.065));
  const rockDrive   = Math.max(0, Math.min(1, (0.20 - gmA.chrom) / 0.14));
  const classicality = Math.max(0, Math.min(1, (gmA.chrom - 0.12) / 0.13));

  // 1. DRUMS
  if (ST.inst.drums && !ST.jiPure && (classicality < 0.85 || ST.nestMode !== 'off')) {{
    const dScale = Math.max(0.22, 1.0 - classicality * 0.65) * dynSwell;
    if (ST.sellout) {{
      if (s % 2 === 0) hitKick(0.32 * dScale);
      if (s === 2 || s === 6) hitSnare(0.26 * dScale, false);
      hitHat(0.10 * dScale);
    }} else if (syncopation > 0.72 && ST.a[0] >= ST.a[2]) {{
      if (s === 0 && ST.a[1] > 0.3) hitKick(0.26 * dScale, jitter(0.6));
      if (s === 4) {{ hitKick(0.34 * dScale, jitter(0.5)); hitSnare(0.22 * dScale, true, laidBack()); }}
      if (s % 2 === 1) hitHat(0.12 * dScale, jitter(1.1));
    }} else {{
      if (s === 0 || s === 4 || (gmA.repRate > 0.30 && s === 3)) hitKick(0.30 * dScale, jitter(0.5));
      if (s === 2 || s === 6) hitSnare(0.24 * dScale, gmA.repRate > 0.30, laidBack());
      if (liveAmt > 0.45 && ST.barIdx % 4 === 3 && (s === 5 || s === 7) && Math.random() < liveAmt * 0.75) {{
        hitSnare(0.19 * dScale, false, jitter(0.8));
      }}
      hitHat((s % 2 === 1 ? 0.11 : 0.06) * dScale, jitter(1.0));
    }}
  }}

  // 2. BASS
  if (ST.inst.bass) {{
    const playBass = ST.sellout ? true
      : (gmA.repRate > 0.30 ? true
      : (syncopation > 0.65 ? (s === 0 || s === 3 || s === 5) : (s === 0 || s === 4)));
    if (playBass) {{
      const now = jitter(0.5);
      const o = ctx.createOscillator(), f = ctx.createBiquadFilter(), g = ctx.createGain();
      o.type = (ST.jiPure || classicality > 0.55 || syncopation > 0.75) ? 'sine' : 'sawtooth';
      o.frequency.value = midiToHz(ch.root + ((ST.sellout || gmA.leap > 0.45) && s % 2 === 1 ? 12 : 0));
      f.type = 'lowpass'; f.frequency.value = (ST.jiPure ? 230 : 340 + 320 * rockDrive);
      g.gain.setValueAtTime(0.0005, now); g.gain.linearRampToValueAtTime(0.22, now + 0.01);
      g.gain.exponentialRampToValueAtTime(0.0005, now + stepSec * (gmA.repRate > 0.30 || ST.sellout ? 0.92 : 1.7));
      o.connect(f); f.connect(g); g.connect(comp); o.start(now); o.stop(now + stepSec * 1.85);
    }}
  }}

  // 3. CHORDS (Church Organ when G6 Classical Host dominates Row A -> authentic Lewis ⊃ Church!)
  if (ST.inst.chords) {{
    if (syncopation > 0.68 && !ST.jiPure && (s === 1 || s === 3 || s === 5 || s === 7)) {{
      ch.chord.forEach((cn, i) => playSynthVoice(dom.voice === 'harp' ? 'harp' : 'piano', cn, 0.14, 0.14, -0.35 + i * 0.25));
    }} else if (s === 0 || (gmA.density > 0.26 && s === 4)) {{
      const isChurch = (gmA.domIdx === 5 && ST.a[5] >= 0.65);
      const cInst = ST.jiPure ? 'piano' : (isChurch ? 'organ' : (ST.edgy > 0.58 ? 'piano' : (classicality > 0.45 ? 'piano' : 'ladder')));
      ch.chord.forEach((cn, i) => playSynthVoice(cInst, cn - (cInst === 'ladder' ? 12 : 0), stepSec * 4.2, isChurch ? 0.13 : 0.095, -0.35 + i * 0.24));
    }}
  }}

  // 4. AUTO LEAD (ROW A MACRO HOST + ROW B MICRO NESTING A ⊃ B!)
  if (ST.inst.lead) {{
    const activeSteps = ST.sellout ? [0, 1, 2, 4, 5, 6]
      : (ST.jiPure ? [0, 3, 6] : (ST.nestMode !== 'off' ? [0, 2, 4, 6] : [0, 1, 2, 4, 5, 7]));
    const fireProb = ST.sellout ? 1.0 : Math.max(0.60, Math.min(0.95, 0.68 + gmA.density * 0.9 - (ST.jiPure ? 0.22 : 0)));
    if (activeSteps.includes(s) && Math.random() < fireProb) {{
      let nm = ST.lastMidi;
      if (ST.sellout) {{
        const sellHook = [0, 0, 7, -2, -5, 3, -3, 0];
        nm = (s === 0) ? (ch.chord[0] + 12) : (ST.lastMidi + sellHook[s]);
      }} else if (ST.keySteer !== 'off' && ST.userPhraseFresh > 0 && ST.userPhrase.length >= 2) {{
        // USER KEYS DIRECTLY STEER & TRANSFORM THE AUTO SEQUENCE (Call-and-Response + Transposed Development!)
        const uIv = ST.userPhrase[ST.userPhraseCursor % ST.userPhrase.length];
        ST.userPhraseCursor++;
        ST.userPhraseFresh--;
        // Alternate exact motif echo with slight Autoseed variation so it evolves instead of looping statically!
        const jitterIv = (ST.barIdx % 2 === 1 && Math.random() < 0.35) ? (Math.random() < 0.5 ? 2 : -2) : 0;
        nm = ST.lastMidi + uIv + jitterIv;
      }} else if (s === 0 && ST.barIdx % 4 === 0) {{
        nm = ch.chord[0] + (gmA.medianMidi > 70 ? 12 : 0);
      }} else if (ST.themeSeed.length >= 6 && ST.barIdx % 2 === 1 && Math.random() < Math.max(0.05, 0.20 + 0.45 * ST.hit - 0.18 * ST.edgy - 0.25 * liveAmt)) {{
        nm = ST.lastMidi + (ST.themeSeed[s % ST.themeSeed.length] - 12);
      }} else {{
        const probs = dualCodecDistribution(gmA.weights, ST.lastMidi);
        const metricBoost = (ST.metric === 'euclidean') ? 0.22 : 0.0;
        const temp = Math.max(0.75, Math.min(1.50, 0.90 + 0.42 * ST.edgy + 0.16 * liveAmt + metricBoost - 0.22 * ST.hit));
        const effTemp = (ST.shard === 'pwm') ? (temp * 1.15) : ((ST.shard === 'kmer') ? (temp * 0.92) : temp);
        let zSum = 0;
        const wP = new Float64Array(25);
        for (let x = 0; x < 25; x++) {{ wP[x] = Math.pow(probs[x], 1.0 / effTemp); zSum += wP[x]; }}
        let r = Math.random() * zSum, acc = 0, pickX = 12;
        for (let x = 0; x < 25; x++) {{ acc += wP[x]; if (r <= acc) {{ pickX = x; break; }} }}
        let iv = pickX - 12;
        if (ST.shard === 'layercake') iv = Math.max(-7, Math.min(7, iv));
        const liveLift = (liveAmt > 0.5 && ST.barIdx % 8 >= 4 && s === 0) ? 12 : 0;
        nm = ST.lastMidi + iv + liveLift;
      }}

      const topCeil = Math.round(84 + 4 * liveAmt);
      while (nm < 55) nm += 12;
      while (nm > topCeil) nm -= 12;

      if (ST.guard) {{
        const pc = ((nm % 12) + 12) % 12;
        const clash = ch.chord.some(cn => {{ const d = ((pc - (cn % 12)) + 12) % 12; return d === 1 || d === 11; }});
        if (clash) {{
          let best = nm, bestD = 99;
          for (let off = -2; off <= 2; off++) {{
            const cPc = (((nm + off) % 12) + 12) % 12;
            if (ch.chord.some(cn => (cn % 12) === cPc) && Math.abs(off) < bestD) {{ best = nm + off; bestD = Math.abs(off); }}
          }}
          nm = best;
        }}
      }}

      const lInst = (gmA.domIdx === 5 && ST.a[5] >= 0.65 && ST.autoVoiceOverride === 'auto' && !ST.jiPure)
        ? 'organ' : mapVoice(gmA.pickPot.voice);
      const bend = (lInst === 'blues' && (s === 0 || s === 2 || s === 4)) ? (-2 * (0.7 + 0.3 * liveAmt)) : 0;
      const hostDur = stepSec * (ST.nestMode !== 'off' ? 1.85 : 1.08);
      const leadVel = Math.min(0.36, 0.25 * dynSwell);
      playSynthVoice(lInst, nm, hostDur, leadVel, (s % 2 === 0 ? 0.16 : -0.16), bend, jitter(0.8));
      observeNoteAndCompress(nm, gmA.weights);
      flashKey(nm, 'band');

      // ROW B NESTED INSIDE ROW A (A ⊃ B — THE JERRY LEE LEWIS ON CHURCH ENGINE!)
      if (!ST.sellout && ST.nestMode !== 'off' && ST.nestDepth > 0.04 && gmB.sumW > 0.02) {{
        const isPocket = (s === 2 || s === 6) || (ST.barIdx % 2 === 1 && s >= 4);
        const trig = (ST.nestMode === 'full')
          ? (Math.random() < ST.nestDepth * 0.96)
          : (isPocket && Math.random() < ST.nestDepth * 0.92);
        if (trig) scheduleNestedBurstB(nm, hostDur, ch, gmB, ST.nestSubdiv, ST.nestDepth);
      }}
    }}
  }}

  ST.stepIdx++;
  if (ST.stepIdx % 8 === 0) {{
    ST.barIdx++;
    if (ST.userChordBarsLeft > 0) ST.userChordBarsLeft--;
  }}
}}

function scheduleNestedBurstB(hostMidi, hostDurSec, ch, gmB, subdiv, depth) {{
  if (!initAudio()) return;
  const subSec = Math.max(0.065, hostDurSec / subdiv);
  const baseT = ctx.currentTime + 0.008;
  const gVoice = mapVoice(gmB.pickPot.voice);

  let curM = hostMidi;
  let prev1 = 12, prev2 = 12;
  for (let k = 1; k < subdiv; k++) {{
    let sum = 0;
    const pArr = new Float64Array(25);
    for (let x = 0; x < 25; x++) {{
      const iv = x - 12;
      if (Math.abs(iv) > 7 || iv === 0) {{ pArr[x] = 1e-5; continue; }}
      const cand = curM + iv;
      if (cand < 55 || cand > 88) {{ pArr[x] = 1e-6; continue; }}
      let pMix = 0;
      for (let j = 0; j < gmB.weights.length; j++) {{
        if (gmB.weights[j] > 0.01) pMix += gmB.weights[j] * tableProb(CODEC.pots[j], x, prev1, prev2);
      }}
      pArr[x] = Math.max(pMix, 1e-6);
      sum += pArr[x];
    }}
    let r = Math.random() * sum, acc = 0, pickX = 14;
    for (let x = 0; x < 25; x++) {{ acc += pArr[x]; if (r <= acc) {{ pickX = x; break; }} }}
    let nextM = curM + (pickX - 12);

    if (ST.guard) {{
      const pc = ((nextM % 12) + 12) % 12;
      const clash = ch.chord.some(cn => {{ const d = ((pc - (cn % 12)) + 12) % 12; return d === 1 || d === 11; }});
      if (clash) {{
        let best = nextM, bestD = 99;
        for (let off = -2; off <= 2; off++) {{
          const cPc = (((nextM + off) % 12) + 12) % 12;
          if (ch.chord.some(cn => (cn % 12) === cPc) && Math.abs(off) < bestD) {{ best = nextM + off; bestD = Math.abs(off); }}
        }}
        nextM = best;
      }}
    }}
    if (k === subdiv - 1 && Math.abs(nextM - hostMidi) > 9) {{
      nextM = hostMidi + Math.sign(nextM - hostMidi) * 5;
    }}
    const realIv = Math.max(-12, Math.min(12, nextM - curM)) + 12;
    prev2 = prev1; prev1 = realIv; curM = nextM;

    const vel = (0.18 + 0.14 * depth) * (1.0 - 0.08 * k);
    const pan = (k % 2 === 1 ? -0.36 : 0.36);
    const startT = baseT + k * subSec;
    playSynthVoice(gVoice, curM, subSec * 1.15, vel, pan, 0, startT);
    setTimeout(() => flashKey(curM, 'nest'), Math.max(0, Math.round(k * subSec * 1000)));
    observeNoteAndCompress(curM, gmB.weights);
  }}
}}

function restartBand() {{
  if (bandTimer) clearInterval(bandTimer);
  if (ST.playing) bandTimer = setInterval(bandTick, ((60.0 / ST.bpm) * 0.5) * 1000);
}}

// ============================================================================
// WIRE EVERY BUTTON CLEANLY VIA addEventListener (ZERO INLINE ONCLICK QUIRKS!)
// ============================================================================
function toggleBand() {{
  if (!initAudio()) return;
  ST.playing = !ST.playing;
  const b = document.getElementById("btn-play");
  b.innerHTML = `<span class="led-lamp"></span>${{ST.playing ? '■ AUTO BAND: ON' : '▶ AUTO BAND: OFF'}}`;
  b.classList.toggle("lit-green", ST.playing);
  setStatus(ST.playing ? `PLAYING · BPM ${{ST.bpm}} · Mode: ${{ST.nestMode.toUpperCase()}}` : "STOPPED · Click ▶ AUTO BAND or play solo keys");
  restartBand();
  if (ST.playing) bandTick(); // immediate first beat so zero lag on click!
}}

function toggleSellout() {{
  if (!initAudio()) return;
  ST.sellout = !ST.sellout;
  const b = document.getElementById("btn-sellout");
  b.classList.toggle("engaged", ST.sellout);
  b.textContent = ST.sellout ? "⏏ SELLOUT ENGAGED!" : "⏏ TOTAL SELLOUT";
  if (ST.sellout && !ST.playing) toggleBand();
  setStatus(ST.sellout ? "⏏ TOTAL SELLOUT ENGAGED · Rank-1 Commercial Collapse (~1.0 b/note)!" : "SELLOUT DISENGAGED · Dual Autoseed Codec Restored");
  updateMeters();
}}

function toggleInst(k) {{
  initAudio();
  ST.inst[k] = !ST.inst[k];
  const b = document.getElementById("inst-" + k);
  if (k === 'lead') {{
    b.innerHTML = `<span class="led-lamp"></span>${{ST.inst.lead ? 'Lead: FULL AUTO' : 'Lead: LEAVE FOR KEYS'}}`;
    b.classList.toggle("lit-green", ST.inst.lead);
    b.classList.toggle("lit", !ST.inst.lead);
    setStatus(ST.inst.lead ? "LEAD: FULL AUTO BAND" : "LEAD: LEAVE FOR KEYS — Play solo keyboard below!");
  }} else {{
    b.classList.toggle("lit", ST.inst[k]);
    setStatus(`${{k.toUpperCase()}}: ${{ST.inst[k] ? 'ON' : 'MUTED'}}`);
  }}
}}

function setKeySteer(mode) {{
  initAudio();
  ST.keySteer = mode;
  ['off','motif','both'].forEach(k => document.getElementById("ks-" + k).classList.toggle("lit-cyan", k === mode));
  if (mode === 'off') {{ ST.userChordBarsLeft = 0; ST.userPhraseFresh = 0; }}
  setStatus(mode === 'off' ? "KEYS: Solo Only (band stays on auto progression)"
    : (mode === 'motif' ? "KEYS STEER MOTIF: Your played notes reshape the Auto-Band melody!"
    : "KEYS STEER CHORD+MOTIF: Your keys pivot BOTH the band's chords AND melody!"));
}}

function setAutoVoice(v) {{
  initAudio();
  ST.autoVoiceOverride = v;
  ['auto','blues','sid','organ'].forEach(k => document.getElementById("av-" + k).classList.toggle("lit", k === v));
  setStatus("AUTO-LEAD VOICE: " + v.toUpperCase());
}}

function setSoloInst(name) {{
  initAudio();
  ST.soloInst = name;
  ['ladder','blues','sid','harp','organ','bell','piano'].forEach(k => document.getElementById("si-" + k).classList.toggle("lit", k === name));
  // Audible 1-note preview chirp on the chosen solo instrument so you immediately hear it switch!
  playSynthVoice(name, 64, 0.35, 0.30, 0.0, name === 'blues' ? -2 : 0);
  setStatus("SOLO VOICE: " + name.toUpperCase() + " (preview played — press keys A–K!)");
}}

function setNestMode(mode) {{
  initAudio();
  ST.nestMode = mode;
  ['off','pocket','full'].forEach(k => document.getElementById("nm-" + k).classList.toggle("lit-cyan", k === mode));
  updateMeters();
  setStatus("NESTING MODE: " + mode.toUpperCase());
}}

function setNestSubdiv(sd) {{
  initAudio();
  ST.nestSubdiv = sd;
  [2, 3, 4].forEach(v => document.getElementById("ns-" + v).classList.toggle("lit-cyan", v === sd));
  updateMeters();
  setStatus("NESTING SUBDIVISION: ×" + sd);
}}

function setShard(sh) {{
  initAudio();
  ST.shard = sh;
  ['kmer','pwm','lc'].forEach((k, i) => document.getElementById("sh-" + k).classList.toggle("lit", ['kmer','pwm','layercake'][i] === sh));
  setStatus("SHARD BANK: " + sh.toUpperCase());
}}

function setAlpha(a) {{
  initAudio();
  ST.alpha = a;
  [0, 0.5, 1].forEach((v, i) => document.getElementById("rp-" + i).classList.toggle("lit", v === a));
  updateMeters();
  setStatus("RED PLENTY α = " + a);
}}

function toggleGuard() {{
  initAudio();
  ST.guard = !ST.guard;
  const b = document.getElementById("ng-btn");
  b.textContent = ST.guard ? "Guard ON" : "Guard OFF";
  b.classList.toggle("lit-green", ST.guard);
  updateMeters();
  setStatus("NOVOZHILOV GUARD: " + (ST.guard ? "ON (0 clashes)" : "OFF (raw intervals)"));
}}

function toggleMetric() {{
  initAudio();
  ST.metric = (ST.metric === 'riemannian') ? 'euclidean' : 'riemannian';
  const b = document.getElementById("mt-btn");
  b.textContent = (ST.metric === 'riemannian') ? "Σ⁻¹" : "EUC";
  b.classList.toggle("lit", ST.metric === 'riemannian');
  setStatus("MANIFOLD METRIC: " + (ST.metric === 'riemannian' ? "Σ⁻¹ Riemannian (on-manifold)" : "Euclidean (raw wider dispersion)"));
}}

function toggleAntiMerz() {{
  initAudio();
  ST.jiPure = !ST.jiPure;
  document.getElementById("am-btn").classList.toggle("lit-green", ST.jiPure);
  updateMeters();
  setStatus("PURE JI CRYSTAL MODE: " + (ST.jiPure ? "ON (Zero Noise)" : "OFF"));
}}

function loadScene(name) {{
  if (!initAudio()) return;
  if (ST.sellout) toggleSellout();
  const S = {{
    lewis: {{ a:[0.05,0.05,0.00,0.05,0.15,0.95], b:[0.85,0.20,0.80,0.15,0.05,0.00], nestMode:'full',   nestDepth:0.82, nestSubdiv:3, hit:0.78, edgy:0.44, live:0.78, bpm:114, ji:false, autoV:'auto',  solo:'piano', msg:"LEWIS ⊃ CHURCH: Church Organ Host (A:G6) ⊃ Rock/Shred Triplets (B:G1+G3)!" }},
    moore: {{ a:[0.10,0.95,0.10,0.05,0.05,0.00], b:[0.05,0.10,0.95,0.15,0.05,0.05], nestMode:'pocket', nestDepth:0.80, nestSubdiv:4, hit:0.74, edgy:0.48, live:0.84, bpm:84,  ji:false, autoV:'blues', solo:'blues', msg:"MOORE ⊃ YNGWIE: Singing Blues Guitar Host (A:G2) ⊃ Shred 32nds (B:G3)!" }},
    sid:   {{ a:[0.00,0.05,0.00,0.05,0.25,0.92], b:[0.05,0.00,0.05,0.95,0.10,0.00], nestMode:'full',   nestDepth:0.74, nestSubdiv:2, hit:0.76, edgy:0.45, live:0.35, bpm:118, ji:false, autoV:'auto',  solo:'sid',   msg:"CLASSICAL ⊃ SID: Harpsichord/Organ Host (A:G6) ⊃ C64 Arcade 16ths (B:G4)!" }},
    ji:    {{ a:[0.00,0.05,0.00,0.05,0.85,0.90], b:[0.00,0.00,0.00,0.10,0.30,0.85], nestMode:'pocket', nestDepth:0.55, nestSubdiv:3, hit:0.72, edgy:0.40, live:0.25, bpm:92,  ji:true,  autoV:'auto',  solo:'bell',  msg:"PURE JI CRYSTAL: Zero-Noise Just-Intonation Cathedral Mode!" }},
  }}[name];
  S.a.forEach((v, i) => SL_REFS["a" + i](v, false));
  S.b.forEach((v, i) => SL_REFS["b" + i](v, false));
  SL_REFS.nestDepth(S.nestDepth, false);
  SL_REFS.hit(S.hit, false);
  SL_REFS.edgy(S.edgy, false);
  SL_REFS.live(S.live, false);
  SL_REFS.bpm(S.bpm, false);
  ST.hit = S.hit; ST.edgy = S.edgy; ST.live = S.live; ST.bpm = S.bpm;
  if (ST.jiPure !== S.ji) toggleAntiMerz();
  setAutoVoice(S.autoV);
  setNestMode(S.nestMode);
  setNestSubdiv(S.nestSubdiv);
  ST.soloInst = S.solo;
  ['ladder','blues','sid','harp','organ','bell','piano'].forEach(k => document.getElementById("si-" + k).classList.toggle("lit", k === S.solo));
  resetCodecHistory();
  if (!ST.playing) toggleBand(); else restartBand();
  setStatus(S.msg);
  updateMeters();
}}

function toggleRecord() {{
  if (!initAudio()) return;
  if (!mediaDest || typeof MediaRecorder === "undefined") {{
    setStatus("TAPE REC unavailable in this browser context", true);
    return;
  }}
  const b = document.getElementById("btn-rec");
  if (!ST.recording) {{
    recChunks = []; mediaRec = new MediaRecorder(mediaDest.stream);
    mediaRec.ondataavailable = e => {{ if (e.data.size > 0) recChunks.push(e.data); }};
    mediaRec.onstop = () => {{
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob(recChunks, {{ type: 'audio/webm' }}));
      a.download = 'hypertone_mki_tape.webm'; a.click();
    }};
    mediaRec.start(); ST.recording = true; b.textContent = "■ SAVE TAPE"; b.classList.add("lit");
    setStatus("RECORDING LIVE TAPE...");
  }} else {{
    mediaRec.stop(); ST.recording = false; b.textContent = "● TAPE REC"; b.classList.remove("lit");
    setStatus("SAVED hypertone_mki_tape.webm");
  }}
}}

// Attach ALL click handlers explicitly!
document.getElementById("btn-play").addEventListener("click", toggleBand);
document.getElementById("btn-sellout").addEventListener("click", toggleSellout);
document.getElementById("btn-rec").addEventListener("click", toggleRecord);
document.getElementById("sc-lewis").addEventListener("click", () => loadScene("lewis"));
document.getElementById("sc-moore").addEventListener("click", () => loadScene("moore"));
document.getElementById("sc-sid").addEventListener("click", () => loadScene("sid"));
document.getElementById("sc-ji").addEventListener("click", () => loadScene("ji"));

['drums','bass','chords','lead'].forEach(k => document.getElementById("inst-" + k).addEventListener("click", () => toggleInst(k)));
['off','motif','both'].forEach(k => document.getElementById("ks-" + k).addEventListener("click", () => setKeySteer(k)));
['auto','blues','sid','organ'].forEach(k => document.getElementById("av-" + k).addEventListener("click", () => setAutoVoice(k)));
['ladder','blues','sid','harp','organ','bell','piano'].forEach(k => document.getElementById("si-" + k).addEventListener("click", () => setSoloInst(k)));
['off','pocket','full'].forEach(k => document.getElementById("nm-" + k).addEventListener("click", () => setNestMode(k)));
[2, 3, 4].forEach(v => document.getElementById("ns-" + v).addEventListener("click", () => setNestSubdiv(v)));
document.getElementById("sh-kmer").addEventListener("click", () => setShard("kmer"));
document.getElementById("sh-pwm").addEventListener("click", () => setShard("pwm"));
document.getElementById("sh-lc").addEventListener("click", () => setShard("layercake"));
document.getElementById("rp-0").addEventListener("click", () => setAlpha(0));
document.getElementById("rp-1").addEventListener("click", () => setAlpha(0.5));
document.getElementById("rp-2").addEventListener("click", () => setAlpha(1));
document.getElementById("ng-btn").addEventListener("click", toggleGuard);
document.getElementById("mt-btn").addEventListener("click", toggleMetric);
document.getElementById("am-btn").addEventListener("click", toggleAntiMerz);

function setNeedle(id, norm01) {{
  const deg = -48 + Math.max(0, Math.min(1, norm01)) * 96;
  document.getElementById(id).style.transform = `translateX(-50%) rotate(${{deg.toFixed(1)}}deg)`;
}}

function updateMeters() {{
  const gmA = mixProfileFromVec(ST.a);
  const gmB = mixProfileFromVec(ST.b);
  const nr = document.getElementById("nest-readout");
  if (nr) {{
    nr.textContent = (ST.nestMode === 'off')
      ? `FLAT MIX: A:${{gmA.domPot.pot_id}} + B:${{gmB.domPot.pot_id}}`
      : `A:${{gmA.domPot.pot_id}} (${{gmA.domPot.name}}) ⊃ B:${{gmB.domPot.pot_id}} (${{gmB.domPot.name}}) [×${{ST.nestSubdiv}}]`;
  }}
  let ent = 0;
  gmA.weights.forEach(p => {{ if (p > 1e-4) ent -= p * Math.log2(p); }});
  const mixRich = ent / Math.log2(GRAPH_POTS.length);
  const nestBonus = (ST.nestMode === 'off') ? 0 : (ST.nestMode === 'full' ? 0.45 : 0.25) * ST.nestDepth;
  const dEff = ST.sellout ? 1.02 : Math.min(3.9, Math.max(1.2, 1.75 + 0.80 * mixRich + nestBonus + 0.55 * ST.edgy + 0.25 * ST.live - 0.22 * ST.hit));
  const pHit = ST.sellout ? 0.99 : Math.min(0.98, Math.max(0.10, 0.24 + 0.68 * ST.hit - (ST.guard ? 0 : 0.28) - (ST.edgy > 0.75 ? 0.14 : 0)));
  const bpn = ST.emaBpn;
  document.getElementById("vu-deff").textContent = dEff.toFixed(2) + "D";
  document.getElementById("vu-phit").textContent = pHit.toFixed(2);
  document.getElementById("vu-bpn").textContent = bpn.toFixed(2) + "b";
  setNeedle("ndl-deff", (dEff - 0.8) / 3.0);
  setNeedle("ndl-phit", pHit);
  setNeedle("ndl-bpn", (bpn - 0.8) / 4.2);
}}

// ============================================================================
// SEPARATE 25-KEY SOLO SYNTH KEYBOARD (WITH LIVE B-NESTING!)
// ============================================================================
const KBD_EL = document.getElementById("kbdKeys");
const KEY_DOM = {{}};
const QWERTY = {{ a:52, w:53, s:54, e:55, d:56, f:57, t:58, g:59, y:60, h:61, u:62, j:63, k:64, o:65, l:66, p:67, ';':68 }};
const WHITE_PCS = new Set([0,2,4,5,7,9,11]);
const NAMES = ["C","C#","D","Eb","E","F","F#","G","Ab","A","Bb","B"];
const START_M = 52, END_M = 76;
const whites = [];
for (let m = START_M; m <= END_M; m++) if (WHITE_PCS.has(m % 12)) whites.push(m);

function playSoloKey(m) {{
  if (!initAudio()) return;
  const bend = (ST.soloInst === 'blues') ? -2 : 0;
  const hostDur = (60.0 / ST.bpm) * 1.10;
  playSynthVoice(ST.soloInst, m, hostDur, 0.36, 0.0, bend);

  const prevUserM = ST.userMotif.length > 0 ? ST.userMotif[ST.userMotif.length - 1] : m;
  ST.userMotif.push(m); if (ST.userMotif.length > 16) ST.userMotif.shift();
  const gmA = mixProfileFromVec(ST.a);
  const gmB = mixProfileFromVec(ST.b);

  // USER KEYS STEER THE LIVE SEQUENCE & HARMONY WHEN ENABLED!
  if (ST.keySteer !== 'off') {{
    const uIv = Math.max(-7, Math.min(7, m - prevUserM));
    ST.userPhrase.push(uIv);
    if (ST.userPhrase.length > 8) ST.userPhrase.shift();
    ST.userPhraseCursor = 0;
    ST.userPhraseFresh = 12; // Next 12 band lead steps actively echo & develop your phrase!
    ST.lastMidi = m;         // Anchor auto-lead immediately at your played pitch!
    if (ST.keySteer === 'both') {{
      const isChurch = (gmA.domIdx === 5 && ST.a[5] >= 0.65);
      ST.userChord = chordFromUserMidi(m, isChurch);
      ST.userChordBarsLeft = 2; // Hold your steered chord for 2 bars (or until your next key!)
      document.getElementById("chord-readout").textContent = `${{ST.userChord.name}} · STEERED`;
      setStatus(`KEYS STEERING -> ${{ST.userChord.name}} + Developing your ${{ST.userPhrase.length}}-note motif!`);
    }} else {{
      setStatus(`KEYS STEERING MOTIF -> Developing your ${{ST.userPhrase.length}}-note phrase from ${{NAMES[m%12]}}${{Math.floor(m/12)-1}}!`);
    }}
  }}

  observeNoteAndCompress(m, gmA.weights);
  flashKey(m, 'solo');
  if (ST.nestMode !== 'off' && ST.nestDepth > 0.05 && gmB.sumW > 0.02) {{
    scheduleNestedBurstB(m, hostDur, activeChord(gmA), gmB, ST.nestSubdiv, ST.nestDepth);
  }}
}}

whites.forEach(m => {{
  const el = document.createElement("div"); el.className = "wkey";
  const qk = Object.keys(QWERTY).find(k => QWERTY[k] === m) || "";
  el.innerHTML = `<span style="font-size:8.5px;color:#786c54;">${{qk.toUpperCase()}}</span><span>${{NAMES[m%12]}}${{Math.floor(m/12)-1}}</span>`;
  el.addEventListener("pointerdown", () => playSoloKey(m));
  KBD_EL.appendChild(el); KEY_DOM[m] = el;
}});
const wPct = 100.0 / whites.length;
for (let m = START_M; m <= END_M; m++) {{
  if (!WHITE_PCS.has(m % 12)) {{
    const leftW = whites.filter(w => w < m).length;
    const el = document.createElement("div"); el.className = "bkey";
    el.style.left = `${{(leftW * wPct) - 1.95}}%`;
    el.textContent = (Object.keys(QWERTY).find(k => QWERTY[k] === m) || "").toUpperCase();
    el.addEventListener("pointerdown", e => {{ e.stopPropagation(); playSoloKey(m); }});
    KBD_EL.appendChild(el); KEY_DOM[m] = el;
  }}
}}

function flashKey(midi, kind) {{
  let m = midi; while (m < START_M) m += 12; while (m > END_M) m -= 12;
  const el = KEY_DOM[m]; if (!el) return;
  const cls = (kind === 'nest') ? "nest-lit" : ((kind === 'band') ? "band-lit" : "active");
  el.classList.add(cls); setTimeout(() => el.classList.remove(cls), kind === 'nest' ? 130 : 210);
}}

window.addEventListener("keydown", e => {{
  if (e.repeat) return;
  if (e.code === "Space") {{ e.preventDefault(); toggleBand(); return; }}
  const k = e.key.toLowerCase();
  if (k in QWERTY) playSoloKey(QWERTY[k]);
}});

updateMeters();
}})();
</script>
</body>
</html>
"""

with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(HTML)
print(f"BUILT HYPERTONE MK.I v2 (PAIRED A⊃B + BULLETPROOF BUTTONS & GUITAR) ({len(HTML):,} bytes) -> {HTML_PATH}", flush=True)
