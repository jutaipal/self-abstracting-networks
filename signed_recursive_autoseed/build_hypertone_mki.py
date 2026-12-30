#!/usr/bin/env python3
"""
Builds the Vintage 1970s/80s Laboratory-Aesthetic Playable Instrument:
  `HYPERTONE MK.I — SELF-ABSTRACTED SYNTHESIZER (REF: NITTA ET AL.)`

Design & Features:
  - 100% trademark-clean vintage hammered-enamel steel chassis + weathered walnut side cheeks,
    brass corner rivets, riveted brass serial plate, warm parchment backlit analog VU meters
    (`D_eff`, `P(Hit)`, live Dual-Codec `BITS/NOTE`), and ARP-2600-style vintage fader SLIDERS!
  - 6 UNSUPERVISED GRAPH-DISCOVERED STYLE SLIDERS (`G1..G6`, Q=0.501, zero human style presets!)
    wired to the 3-Level Hierarchical Dual Autoseed Compressor <-> Generator (`autoseed_codec_tables.json`)!
  - DEDICATED MULTI-TIMESCALE NESTING MATRIX (`HOST ⊃ GUEST`):
      Mode (`OFF / POCKET / FULL`), Guest Selector (`G1..G6`), Subdivision (`×2 / ×3 / ×4`),
      and `Nest Depth` slider — schedules sample-accurate nested Guest micro-runs inside BOTH
      Auto-Band Host phrases AND live Solo-Keyboard key presses, locked by Novozhilov Shadow Guard!
  - INSTRUMENT MATRIX (`Drums`, `Bass`, `Chords`, `Lead: FULL AUTO / LEAVE FOR KEYS`)
    + Separate 25-Key Solo Synth Keyboard (`24dB Ladder`, `Blues Guitar`, `Warm 6581 SID`,
      `Harpsichord`, `JI Crystal Bell`, `Debussy Glass`) + hazard-bezel `[ ⏏ TOTAL SELLOUT ]`!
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
    --bezel: #141713;
    --ink: #e8e0cc;
    --silk: #c9bfa6;
    --dim: #8c8470;
    --brass1: #d4b46a;
    --brass2: #8a6c2e;
    --amber: #f59e0b;
    --glow: #ffb74d;
    --green: #4ade80;
    --red: #dc2626;
    --parch1: #f5ebd1;
    --parch2: #d9c89e;
  }}
  * {{ box-sizing: border-box; user-select: none; }}
  body {{
    margin: 0;
    min-height: 100vh;
    background:
      radial-gradient(circle at 50% 0%, #24211c 0%, #0e0d0b 70%);
    color: var(--ink);
    font-family: "Courier New", Courier, "Lucida Console", monospace;
    padding: 16px 12px 48px;
  }}

  /* WEATHERED WALNUT SIDE CHEEKS + HAMMERED ENAMEL LAB CHASSIS */
  .cabinet {{
    max-width: 1240px;
    margin: 0 auto;
    display: grid;
    grid-template-columns: 24px 1fr 24px;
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
    left: 6px;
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
    padding: 14px 16px 16px;
    position: relative;
  }}

  /* RIVETED BRASS SERIAL PLATE + MASTER POWER / TRANSPORT */
  .top-bar {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    border-bottom: 2px solid #343a30;
    padding-bottom: 12px;
    margin-bottom: 14px;
  }}
  .brass-plate {{
    background: linear-gradient(135deg, #c8a85e 0%, #8f7133 48%, #b9974d 100%);
    color: #1a150b;
    padding: 7px 14px;
    border-radius: 4px;
    border: 1px solid #ecd69c;
    box-shadow: inset 0 1px 2px rgba(255,255,255,0.45), 0 3px 8px rgba(0,0,0,0.65);
    position: relative;
  }}
  .brass-plate h1 {{
    margin: 0;
    font-size: 19px;
    font-weight: 900;
    letter-spacing: 0.12em;
    font-family: Georgia, "Times New Roman", serif;
  }}
  .brass-plate .sub {{
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 1px;
  }}

  .transport-bar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}

  /* VINTAGE MECHANICAL SWITCHES & BUTTONS */
  .vbtn {{
    background: linear-gradient(180deg, #3a3e35 0%, #242720 100%);
    color: var(--ink);
    border: 1px solid #575e50;
    border-bottom: 3px solid #121410;
    border-radius: 4px;
    padding: 7px 11px;
    font-family: inherit;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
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
    box-shadow: 0 0 14px rgba(245,158,11,0.55), inset 0 1px 2px rgba(255,255,255,0.4);
  }}
  .vbtn.lit-green {{
    background: linear-gradient(180deg, #15803d 0%, #14532d 100%);
    color: #dcfce7;
    border-color: #4ade80;
    box-shadow: 0 0 12px rgba(74,222,128,0.45);
  }}

  /* BIG RED HAZARD-STRIPE EJECT-STYLE TOTAL SELLOUT BUTTON! */
  .sellout-housing {{
    background: repeating-linear-gradient(
      -45deg,
      #eab308, #eab308 7px,
      #141414 7px, #141414 14px
    );
    padding: 5px;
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
    padding: 8px 14px;
    font-family: inherit;
    font-size: 12px;
    font-weight: 900;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 7px;
    text-shadow: 0 1px 2px rgba(0,0,0,0.8);
  }}
  .eject-btn.engaged {{
    background: linear-gradient(180deg, #ef4444 0%, #b91c1c 100%);
    color: #ffffff;
    box-shadow: 0 0 24px rgba(239,68,68,0.9), inset 0 0 10px rgba(255,220,220,0.4);
    animation: sellPulse 0.85s infinite alternate;
  }}
  @keyframes sellPulse {{
    from {{ box-shadow: 0 0 14px rgba(239,68,68,0.7); }}
    to   {{ box-shadow: 0 0 30px rgba(255,80,80,1.0); }}
  }}

  /* SECTION BOXES WITH SILKSCREENED LAB BORDERS */
  .grid-upper {{
    display: grid;
    grid-template-columns: 1.75fr 1.15fr 1.1fr;
    gap: 12px;
    margin-bottom: 12px;
  }}
  @media (max-width: 1020px) {{ .grid-upper {{ grid-template-columns: 1fr; }} }}

  .bay {{
    background: var(--panel);
    border: 1px solid #3f463a;
    border-radius: 6px;
    padding: 10px 12px 12px;
    box-shadow: inset 0 2px 8px rgba(0,0,0,0.5);
  }}
  .bay-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #3b4236;
    padding-bottom: 5px;
    margin-bottom: 10px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--silk);
  }}
  .bay-hdr .mark {{
    font-size: 9.5px;
    color: var(--brass1);
    letter-spacing: 0.06em;
  }}

  /* AUTHENTIC VINTAGE LABORATORY FADER SLIDERS (ARP 2600 / CONSOLE STYLE!) */
  .pots-grid-6 {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px 14px;
  }}
  @media (max-width: 720px) {{ .pots-grid-6 {{ grid-template-columns: 1fr; }} }}
  .pots-grid-3 {{
    display: flex;
    flex-direction: column;
    gap: 9px;
    margin-bottom: 10px;
  }}
  .pot-unit {{
    display: flex;
    flex-direction: column;
    gap: 4px;
    width: 100%;
    background: #181b16;
    border: 1px solid #33392f;
    border-radius: 5px;
    padding: 7px 9px 6px;
    box-shadow: inset 0 1px 4px rgba(0,0,0,0.45);
  }}
  .pot-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 6px;
  }}
  .pot-label {{
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--ink);
    line-height: 1.2;
  }}
  .pot-sub {{ font-size: 9px; color: var(--dim); }}
  .pot-val {{
    font-size: 10.5px;
    font-weight: 800;
    color: var(--brass1);
    background: #10120e;
    border: 1px solid #353b30;
    padding: 1px 6px;
    border-radius: 3px;
    min-width: 44px;
    text-align: center;
    flex-shrink: 0;
  }}
  .fader-wrap {{
    position: relative;
    padding: 4px 0 2px;
  }}
  .fader-ticks {{
    display: flex;
    justify-content: space-between;
    font-size: 7.5px;
    color: #6b6454;
    padding: 0 3px;
    margin-top: -1px;
    pointer-events: none;
  }}
  input.vslider {{
    -webkit-appearance: none;
    appearance: none;
    width: 100%;
    height: 10px;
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
    width: 24px;
    height: 19px;
    border-radius: 3px;
    background:
      linear-gradient(90deg, transparent 43%, var(--parch1) 43%, var(--parch1) 57%, transparent 57%),
      linear-gradient(180deg, #4b4d46 0%, #1d1f1b 50%, #10110f 100%);
    border: 1px solid #707466;
    box-shadow: 0 2px 6px rgba(0,0,0,0.85), inset 0 1px 1px rgba(255,255,255,0.28);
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
    width: 24px;
    height: 19px;
    border-radius: 3px;
    background:
      linear-gradient(90deg, transparent 43%, var(--parch1) 43%, var(--parch1) 57%, transparent 57%),
      linear-gradient(180deg, #4b4d46 0%, #1d1f1b 50%, #10110f 100%);
    border: 1px solid #707466;
    box-shadow: 0 2px 6px rgba(0,0,0,0.85);
    cursor: ew-resize;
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

  /* WARM BACKLIT ANALOG NEEDLE VU METERS! */
  .meters-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }}
  .vu-meter {{
    background: linear-gradient(180deg, var(--parch1) 0%, var(--parch2) 100%);
    border: 3px solid #121411;
    border-radius: 5px;
    padding: 5px 4px 3px;
    box-shadow: inset 0 2px 8px rgba(80,50,10,0.35), 0 0 12px rgba(245,180,70,0.16);
    text-align: center;
    position: relative;
    height: 76px;
    overflow: hidden;
  }}
  .vu-title {{ font-size: 9px; font-weight: 900; color: #2b2113; letter-spacing: 0.05em; text-transform: uppercase; }}
  .vu-num {{ font-size: 11px; font-weight: 900; color: #7c2d12; margin-top: 1px; }}
  .vu-arc {{
    position: absolute;
    bottom: -18px;
    left: 50%;
    transform: translateX(-50%);
    width: 78px; height: 78px;
    border-radius: 50%;
    border: 1.5px solid rgba(40,30,15,0.45);
    pointer-events: none;
  }}
  .vu-needle {{
    position: absolute;
    bottom: 2px;
    left: 50%;
    width: 2px;
    height: 44px;
    background: #b91c1c;
    transform-origin: bottom center;
    transform: translateX(-50%) rotate(-38deg);
    transition: transform 0.25s ease-out;
  }}
  .vu-pin {{
    position: absolute;
    bottom: -4px;
    left: 50%;
    transform: translateX(-50%);
    width: 10px; height: 10px;
    border-radius: 50%;
    background: #1a1814;
  }}

  .led-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }}
  .sub-lbl {{ font-size: 9.5px; color: var(--silk); letter-spacing: 0.07em; text-transform: uppercase; margin: 7px 0 4px; font-weight: 700; }}
  .led-lamp {{
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #2f2a22;
    border: 1px solid #111;
    margin-right: 4px;
    vertical-align: middle;
  }}
  .vbtn.lit .led-lamp {{ background: #fef08a; box-shadow: 0 0 8px #fde047; }}
  .vbtn.lit-green .led-lamp {{ background: #86efac; box-shadow: 0 0 8px #4ade80; }}

  /* NESTING MATRIX BAY (HOST ⊃ GUEST MULTI-TIMESCALE HIERARCHY!) */
  .nest-bay {{
    background: var(--panel);
    border: 1px solid #4d5645;
    border-radius: 6px;
    padding: 10px 12px 10px;
    margin-bottom: 12px;
    box-shadow: inset 0 2px 8px rgba(0,0,0,0.5);
  }}
  .nest-grid {{
    display: grid;
    grid-template-columns: 1.05fr 1.85fr 0.85fr 1.05fr;
    gap: 12px;
    align-items: center;
  }}
  @media (max-width: 980px) {{ .nest-grid {{ grid-template-columns: 1fr; }} }}
  .wkey.nest-lit {{ background: linear-gradient(180deg, #38bdf8 0%, #0284c7 100%); color: #082f49; }}
  .bkey.nest-lit {{ background: linear-gradient(180deg, #0ea5e9 0%, #0369a1 100%); color: #fff; }}

  /* SEPARATE TOP-LAYER SOLO SYNTH KEYBOARD DECK */
  .solo-deck {{
    background: #191c17;
    border: 1px solid #3f463a;
    border-radius: 6px;
    padding: 10px 12px 12px;
    box-shadow: inset 0 2px 8px rgba(0,0,0,0.55);
  }}
  .solo-top {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 9px;
  }}
  .kbd-wrap {{
    background: #0d0f0c;
    border: 2px solid #2b2f28;
    border-radius: 5px;
    padding: 7px 7px 9px;
    overflow-x: auto;
  }}
  .kbd-keys {{
    position: relative;
    display: flex;
    height: 132px;
    min-width: 680px;
  }}
  .wkey {{
    flex: 1;
    background: linear-gradient(180deg, #ede4cc 0%, #d4c7a5 100%);
    border: 1px solid #6b614b;
    border-radius: 0 0 5px 5px;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    align-items: center;
    padding-bottom: 5px;
    color: #4a4233;
    font-size: 9.5px;
    font-weight: 800;
  }}
  .wkey:hover {{ background: #f8f0dc; }}
  .wkey.active {{ background: linear-gradient(180deg, #fbbf24 0%, #d97706 100%); color: #1a0f02; }}
  .wkey.band-lit {{ background: linear-gradient(180deg, #86efac 0%, #22c55e 100%); color: #052e16; }}
  .bkey {{
    position: absolute;
    top: 0;
    width: 3.9%;
    height: 60%;
    background: linear-gradient(180deg, #2a2824 0%, #0d0c0b 100%);
    border: 1px solid #000;
    border-radius: 0 0 4px 4px;
    z-index: 4;
    cursor: pointer;
    box-shadow: 0 4px 6px rgba(0,0,0,0.75);
    display: flex;
    align-items: flex-end;
    justify-content: center;
    padding-bottom: 4px;
    color: #9c927d;
    font-size: 8.5px;
    font-weight: 700;
  }}
  .bkey.active {{ background: linear-gradient(180deg, #f59e0b 0%, #92400e 100%); color: #fff; }}
  .bkey.band-lit {{ background: linear-gradient(180deg, #4ade80 0%, #15803d 100%); color: #fff; }}

  .vintage-foot {{
    margin-top: 10px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 10px;
    color: var(--dim);
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }}
  .vintage-foot a {{ color: var(--brass1); text-decoration: none; }}
</style>
</head>
<body>

<div class="cabinet">
  <div class="wood-cheek"></div>

  <div class="chassis">
    <!-- TOP RIVETED SERIAL PLATE + MASTER TRANSPORT + EJECT TOTAL SELLOUT! -->
    <div class="top-bar">
      <div class="brass-plate">
        <h1>HYPERTONE MK.I</h1>
        <div class="sub">SELF-ABSTRACTED SYNTHESIZER · AUTOSEED &amp; SPLINTERED HYPERSPHERES · REF: NITTA ET AL. · SER. 0247-KN</div>
      </div>

      <div class="transport-bar">
        <button class="vbtn lit-green" id="btn-play" onclick="toggleBand()"><span class="led-lamp"></span>▶ AUTO BAND: OFF</button>
        <button class="vbtn" onclick="loadScene('g2_nest_g3')">G2 ⊃ G3 Shred</button>
        <button class="vbtn" onclick="loadScene('g6_nest_g4')">G6 ⊃ G4 SID</button>
        <button class="vbtn" onclick="loadScene('g1_g4')">G1×G4 Groove</button>
        <button class="vbtn" onclick="loadScene('g5_g6_ji')">G5×G6 Pure JI</button>
        <button class="vbtn" id="btn-rec" onclick="toggleRecord()">● TAPE REC</button>
        <div class="sellout-housing">
          <button class="eject-btn" id="btn-sellout" onclick="toggleSellout()">⏏ TOTAL SELLOUT</button>
        </div>
      </div>
    </div>

    <!-- UPPER 3 LABORATORY BAYS -->
    <div class="grid-upper">
      <!-- BAY 1: 6 UNSUPERVISED GRAPH-DISCOVERED STYLE FADERS (HOST MIX) -->
      <div class="bay">
        <div class="bay-hdr">
          <span>I. Host Style Faders ({graph_n_str}-Song Laplacian · Q={graph_q_str})</span>
          <span class="mark">UNSUPERVISED · HOVER FOR EXEMPLAR</span>
        </div>
        <div class="pots-grid-6" id="stylePots"></div>
      </div>

      <!-- BAY 2: META FADERS + INSTRUMENT SELECTION MATRIX -->
      <div class="bay">
        <div class="bay-hdr">
          <span>II. Meta Faders &amp; Band Matrix</span>
          <span class="mark">HIT · EDGY · LIVE! (88.3°) · BPM</span>
        </div>
        <div class="pots-grid-3" id="metaPots"></div>

        <div class="sub-lbl">Active Band Instruments (Toggle Any On/Off)</div>
        <div class="led-row">
          <button class="vbtn lit" id="inst-drums" onclick="toggleInst('drums')"><span class="led-lamp"></span>Drums</button>
          <button class="vbtn lit" id="inst-bass" onclick="toggleInst('bass')"><span class="led-lamp"></span>Bass</button>
          <button class="vbtn lit" id="inst-chords" onclick="toggleInst('chords')"><span class="led-lamp"></span>Chords</button>
          <button class="vbtn lit-green" id="inst-lead" onclick="toggleInst('lead')"><span class="led-lamp"></span>Lead: FULL AUTO</button>
        </div>
        <div style="font-size:10px;color:var(--dim);">
          Click <strong>Lead</strong> to switch between <strong>FULL AUTO</strong> and <strong>LEAVE FOR KEYS</strong> (mutes auto-lead so you solo on the bottom synth!).
        </div>
      </div>

      <!-- BAY 3: ANALOG METERS + AUTOSEED / HYPERSPHERE / SHARD / RED PLENTY MARKINGS -->
      <div class="bay">
        <div class="bay-hdr">
          <span>III. Kantorovich–Novozhilov Telemetry</span>
          <span class="mark" id="chord-readout">Em · COF 2.4</span>
        </div>

        <div class="meters-row">
          <div class="vu-meter">
            <div class="vu-title">D_eff DIM</div>
            <div class="vu-num" id="vu-deff">2.42D</div>
            <div class="vu-arc"></div>
            <div class="vu-needle" id="ndl-deff"></div>
            <div class="vu-pin"></div>
          </div>
          <div class="vu-meter">
            <div class="vu-title">P(HIT)</div>
            <div class="vu-num" id="vu-phit">0.84</div>
            <div class="vu-arc"></div>
            <div class="vu-needle" id="ndl-phit"></div>
            <div class="vu-pin"></div>
          </div>
          <div class="vu-meter" title="Real-time Causal Autoseed Compression Rate (Real Human Band: 1.66–3.49 bits/note)">
            <div class="vu-title">BITS/NOTE</div>
            <div class="vu-num" id="vu-bpn">2.58b</div>
            <div class="vu-arc"></div>
            <div class="vu-needle" id="ndl-bpn"></div>
            <div class="vu-pin"></div>
          </div>
        </div>

        <div class="sub-lbl">Hypersphere Shard Bank (Autoseed Extraction Layer)</div>
        <div class="led-row">
          <button class="vbtn" id="sh-kmer" onclick="setShard('kmer')">K-mer</button>
          <button class="vbtn" id="sh-pwm" onclick="setShard('pwm')">PWM-ADM</button>
          <button class="vbtn lit" id="sh-lc" onclick="setShard('layercake')">Layer Cake</button>
        </div>

        <div class="sub-lbl">Red Plenty Pool α · Guard · Metric · Anti-Merzbow JI</div>
        <div class="led-row">
          <button class="vbtn" id="rp-0" onclick="setAlpha(0)">α=0 Loc</button>
          <button class="vbtn lit" id="rp-1" onclick="setAlpha(0.5)">α=.5</button>
          <button class="vbtn" id="rp-2" onclick="setAlpha(1)">α=1 Atl</button>
          <button class="vbtn lit-green" id="ng-btn" onclick="toggleGuard()">Guard ON</button>
          <button class="vbtn lit" id="mt-btn" onclick="toggleMetric()">Σ⁻¹</button>
          <button class="vbtn" id="am-btn" onclick="toggleAntiMerz()">JI Pure</button>
        </div>
      </div>
    </div>

    <!-- BAY IV: HIERARCHICAL NESTING MATRIX (HOST ⊃ GUEST MULTI-TIMESCALE CONTROL!) -->
    <div class="nest-bay">
      <div class="bay-hdr">
        <span>IV. Hierarchical Nesting Matrix (Host ⊃ Guest Sub-Timescale Engine)</span>
        <span class="mark" id="nest-readout">HOST ⊃ GUEST: POCKET · G3 Metal/Shred [×3]</span>
      </div>
      <div class="nest-grid">
        <div>
          <div class="sub-lbl" style="margin-top:0;">Nesting Mode (Auto-Band &amp; Live Keys!)</div>
          <div class="led-row" style="margin-bottom:0;">
            <button class="vbtn" id="nm-off" onclick="setNestMode('off')">Off (Flat)</button>
            <button class="vbtn lit" id="nm-pocket" onclick="setNestMode('pocket')">Pocket</button>
            <button class="vbtn" id="nm-full" onclick="setNestMode('full')">Full Subdiv</button>
          </div>
        </div>
        <div>
          <div class="sub-lbl" style="margin-top:0;">Nested Guest Grammar (Inside Host Notes)</div>
          <div class="led-row" id="nestGuestBtns" style="margin-bottom:0;"></div>
        </div>
        <div>
          <div class="sub-lbl" style="margin-top:0;">Timescale Ratio</div>
          <div class="led-row" style="margin-bottom:0;">
            <button class="vbtn" id="ns-2" onclick="setNestSubdiv(2)">×2 (16th)</button>
            <button class="vbtn lit" id="ns-3" onclick="setNestSubdiv(3)">×3 (Trip)</button>
            <button class="vbtn" id="ns-4" onclick="setNestSubdiv(4)">×4 (32nd)</button>
          </div>
        </div>
        <div id="nestDepthSlot"></div>
      </div>
    </div>

    <!-- LOWER DECK: SEPARATE SOLO SYNTH KEYBOARD ON TOP OF THE META BAND! -->
    <div class="solo-deck">
      <div class="solo-top">
        <div>
          <span style="font-size:11.5px;font-weight:800;letter-spacing:0.1em;text-transform:uppercase;color:var(--silk);">
            V. Separate Solo Synth Keyboard (Also Triggers Live Host ⊃ Guest Nesting!)
          </span>
          <span style="font-size:10px;color:var(--dim);margin-left:8px;">Keys A–K / W-P · Space = Start/Stop Band</span>
        </div>
        <div class="led-row" style="margin:0;">
          <span style="font-size:10px;color:var(--brass1);align-self:center;margin-right:4px;">SOLO INSTRUMENT:</span>
          <button class="vbtn lit" id="si-ladder" onclick="setSoloInst('ladder')">24dB Ladder</button>
          <button class="vbtn" id="si-blues" onclick="setSoloInst('blues')">Blues Guitar</button>
          <button class="vbtn" id="si-sid" onclick="setSoloInst('sid')">Warm 6581 SID</button>
          <button class="vbtn" id="si-harp" onclick="setSoloInst('harp')">Harpsichord</button>
          <button class="vbtn" id="si-bell" onclick="setSoloInst('bell')">JI Crystal Bell</button>
          <button class="vbtn" id="si-piano" onclick="setSoloInst('piano')">Debussy Glass</button>
        </div>
      </div>
      <div class="kbd-wrap">
        <div class="kbd-keys" id="kbdKeys"></div>
      </div>
    </div>

    <div class="vintage-foot">
      <span>MARKINGS: HYPERTONE MK.I · AUTOSEED 3-MER · GRAPH LAPLACIAN Q={graph_q_str} · HOST ⊃ GUEST NESTING · SPLINTERED HYPERSPHERES · SHARDS · KANTOROVICH–NOVOZHILOV · NO 8.888=9 · Σ⁻¹</span>
      <span><a href="../ribbons_cross_mixes/ribbons_cross_mixes_website.html">Ribbons Mixes</a> · <a href="../anti_merzbow/anti_merzbow_website.html">Anti-Merzbow Lab</a></span>
    </div>
  </div>

  <div class="wood-cheek"></div>
</div>

<script>
const ATLAS = {atlas_mini};
const GRAPH_DATA = {graph_mini};
const GRAPH_POTS = GRAPH_DATA.pots;
const CODEC = {codec_mini};

// ============================================================================
// INSTRUMENT STATE (6 UNSUPERVISED GRAPH POTS + DUAL AUTOSEED CODEC + BAND + SOLO)
// ============================================================================
const ST = {{
  // 6 Unsupervised Graph-Discovered Community Pots G1..G6 (0..1)
  g: [0.65, 0.20, 0.15, 0.70, 0.25, 0.15],
  // Meta Dials
  hit:     0.74,
  edgy:    0.42,
  live:    0.55,        // Data-derived LIVE! vector (88.3° orthogonal to Hit: rubato, bar-burst, improv, stage room!)
  bpm:     116,
  sellout: false,
  jiPure:  false,
  // Band Instruments (Leave Lead for Keys OR Full Auto!)
  inst: {{ drums: true, bass: true, chords: true, lead: true }},
  // Separate Solo Keyboard Instrument
  soloInst: 'ladder',
  // Hierarchical Host ⊃ Guest Nesting Controls!
  nestMode: 'pocket',   // 'off' | 'pocket' | 'full'
  nestGuest: 2,         // 0..5 -> default G3 Metal/Shred!
  nestSubdiv: 3,        // 2 (16th) | 3 (Triplet) | 4 (32nd)
  nestDepth: 0.62,      // 0..1 probability & prominence of nested Guest bursts!
  // Journey Controls (Autoseed / Hypersphere / Shard / Red Plenty / Guard / Metric)
  shard: 'layercake',
  alpha: 0.5,
  guard: true,
  metric: 'riemannian',
  // Runtime + Online Causal Autoseed Compressor/Generator State!
  playing: false,
  recording: false,
  barIdx: 0,
  stepIdx: 0,
  lastMidi: 64,
  userMotif: [64, 67, 71, 69, 64, 71],
  ivHist: [],          // Live sequence of realized pitch intervals (0..24, offset 12)
  locUni: new Int32Array(25),
  locTot: 0,
  locBi: {{}},
  locTri: {{}},
  themeSeed: [],       // Captured recurring motif for Hit-Dial A-A-B-A thematic compression
  emaBpn: 2.58,        // Exponential moving average of live causal bits/note!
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

// Lookup conditional probability in a compact packed table (uni + bi + tri)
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

// Strictly causal online local self-abstractor probability P_local(x | prev2, prev1)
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

// 3-Level Hierarchical KN Dual Codec Distribution: P(x_t | ctx, G1..G6, Local Online)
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
    // Softly mask extreme range excursions during generation while keeping valid codec probability
    if (curMidi !== null) {{
      const cand = curMidi + (x - 12);
      if (cand < 54 || cand > 84) p *= 0.01;
    }}
    probs[x] = Math.max(p, 1e-7);
    sum += probs[x];
  }}
  for (let x = 0; x < 25; x++) probs[x] /= sum;
  return probs;
}}

// Observe any newly played note (band OR user solo keyboard!) -> update causal compressor & live bits/note!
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

// Progressions: Sober Edgy (1 sparse borrow Fmaj7), Altered Debussy (Edgy > 0.72), & Total Sellout (4-chord lock!)
const PROG_SOBER = [
  {{ name: "Em",    root: 40, chord: [64, 67, 71],     cof: "2.4" }},
  {{ name: "Em",    root: 40, chord: [64, 67, 71],     cof: "2.4" }},
  {{ name: "C",     root: 36, chord: [60, 64, 67],     cof: "2.4" }},
  {{ name: "D",     root: 38, chord: [62, 66, 69],     cof: "2.4" }},
  {{ name: "Em",    root: 40, chord: [64, 67, 71],     cof: "2.4" }},
  {{ name: "G",     root: 43, chord: [67, 71, 74],     cof: "2.4" }},
  {{ name: "Fmaj7", root: 41, chord: [65, 69, 72, 76], cof: "2.4*" }},
  {{ name: "B7",    root: 35, chord: [63, 66, 71],     cof: "2.4" }},
];
const PROG_EDGY = [
  {{ name: "Em9",       root: 40, chord: [64, 67, 71, 74], cof: "3.6" }},
  {{ name: "Fmaj7#11",  root: 41, chord: [65, 69, 71, 76], cof: "3.6" }},
  {{ name: "Bbmaj7#11", root: 46, chord: [70, 74, 76, 81], cof: "3.6" }},
  {{ name: "C#m7b5",    root: 37, chord: [61, 64, 67, 71], cof: "3.6" }},
];
const PROG_SELLOUT = [
  {{ name: "Em [SELL]", root: 40, chord: [64, 67, 71], cof: "1.5" }},
  {{ name: "G  [SELL]", root: 43, chord: [67, 71, 74], cof: "1.5" }},
  {{ name: "C  [SELL]", root: 36, chord: [60, 64, 67], cof: "1.5" }},
  {{ name: "D  [SELL]", root: 38, chord: [62, 66, 69], cof: "1.5" }},
];

const SHARD_MOTIFS = {{
  kmer:      [[0, 7, -2], [0, 5, 2], [7, -2, -5], [0, 3, 4]],
  pwm:       [[0, 4, 3],  [3, 4, -2], [5, -2, 4], [2, 3, -5]],
  layercake: [[0, 7, -2], [0, 3, 4],  [5, 2, -4], [7, -3, -4]],
}};

// ============================================================================
// BUILD VINTAGE LABORATORY FADER SLIDERS (CLICK, DRAG, WHEEL, ARROW KEYS!)
// ============================================================================
const POT_REFS = {{}};
function createPot(container, id, label, sub, minV, maxV, initV, colorClass, fmtFn, onChange, tooltip) {{
  const unit = document.createElement("div");
  unit.className = "pot-unit";
  if (tooltip) unit.title = tooltip;
  const stepV = (maxV - minV) <= 2 ? 0.01 : 1;
  unit.innerHTML = `
    <div class="pot-head">
      <div>
        <div class="pot-label">${{label}}</div>
        <div class="pot-sub">${{sub}}</div>
      </div>
      <div class="pot-val"></div>
    </div>
    <div class="fader-wrap">
      <input type="range" class="vslider ${{colorClass}}" min="${{minV}}" max="${{maxV}}" step="${{stepV}}" value="${{initV}}" aria-label="${{label}}" />
      <div class="fader-ticks"><span>|</span><span>·</span><span>|</span><span>·</span><span>|</span></div>
    </div>
  `;
  container.appendChild(unit);
  const slider = unit.querySelector("input.vslider");
  const valEl = unit.querySelector(".pot-val");
  let cur = initV;

  function setVal(v, trigger) {{
    cur = Math.max(minV, Math.min(maxV, Number(v)));
    slider.value = cur;
    valEl.textContent = fmtFn(cur);
    if (trigger) onChange(cur);
  }}
  setVal(initV, false);

  slider.addEventListener("input", () => {{ initAudio(); setVal(slider.value, true); }});
  slider.addEventListener("dblclick", () => {{ initAudio(); setVal(initV, true); }});
  slider.addEventListener("wheel", e => {{
    e.preventDefault();
    initAudio();
    const step = (maxV - minV) * 0.04;
    setVal(cur + (e.deltaY < 0 ? step : -step), true);
  }}, {{ passive: false }});

  POT_REFS[id] = {{ setVal }};
}}

const styleBox = document.getElementById("stylePots");
const pctFmt = v => Math.round(v * 100) + "%";
GRAPH_POTS.forEach((pot, idx) => {{
  const tip = `${{pot.pot_id}} (${{pot.name}}) | Exemplar: ${{pot.centroid_exemplar}} | Groups: ${{JSON.stringify(pot.top_groups)}} | Top 3-mer: [${{pot.real_top_3mers[0].join(', ')}}]`;
  const colorCls = (pot.voice === 'harp' || pot.voice === 'piano') ? 'cyan' : (pot.voice === 'blues' ? 'amber' : '');
  createPot(
    styleBox,
    "g" + idx,
    `${{pot.pot_id}} · ${{pot.name}}`,
    pot.sub,
    0, 1, ST.g[idx],
    colorCls,
    pctFmt,
    v => {{ ST.g[idx] = v; updateMeters(); }},
    tip
  );
}});

const metaBox = document.getElementById("metaPots");
createPot(metaBox, "hit",  "Hit Fader",  "λ_hit Hook",        0, 1, ST.hit,  "amber", pctFmt, v => {{ ST.hit = v; updateMeters(); }});
createPot(metaBox, "edgy", "Edgy Fader", "Σ⁻¹ Escape",        0, 1, ST.edgy, "cyan",  v => (v * 2.8).toFixed(1) + "σ", v => {{ ST.edgy = v; updateMeters(); }});
createPot(metaBox, "live", "LIVE! Fader","88.3° Stage/Rubato",0, 1, ST.live, "amber", pctFmt, v => {{ ST.live = v; updateMeters(); }},
          "Empirical LIVE! vector (88.3° orthogonal to Hit): +bar_burst_cv (+0.58), -literal_repeat (-0.41), +chorus_lift (+0.30), ±24ms human rubato & stage hall!");
createPot(metaBox, "bpm",  "Tempo",      "BPM Clock",        74, 136, ST.bpm, "",     v => Math.round(v), v => {{ ST.bpm = Math.round(v); restartBand(); }});

// Build Nesting Guest Buttons (G1..G6) + Nest Depth Fader!
const guestBox = document.getElementById("nestGuestBtns");
GRAPH_POTS.forEach((pot, idx) => {{
  const b = document.createElement("button");
  b.className = "vbtn" + (idx === ST.nestGuest ? " lit-green" : "");
  b.id = "ng-g" + idx;
  b.title = `Nest ${{pot.pot_id}} (${{pot.name}}) inside active Host notes`;
  b.textContent = `${{pot.pot_id}} ${{pot.name.split('/')[0].split('×')[0].trim()}}`;
  b.onclick = () => setNestGuest(idx);
  guestBox.appendChild(b);
}});
createPot(
  document.getElementById("nestDepthSlot"),
  "nestDepth",
  "Nest Depth",
  "Guest Density",
  0, 1, ST.nestDepth,
  "cyan",
  pctFmt,
  v => {{ ST.nestDepth = v; updateNestReadout(); updateMeters(); }},
  "Controls how often & prominently the Guest community subdivides the Host anchor notes"
);

// ============================================================================
// WEBAUDIO ENGINE (MULTI-STYLE AUTO BAND + SEPARATE SOLO SYNTH INSTRUMENTS!)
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
  const sr = ac.sampleRate, len = Math.floor(sr * 2.3), b = ac.createBuffer(2, len, sr);
  for (let ch = 0; ch < 2; ch++) {{
    const d = b.getChannelData(ch); let lp = 0;
    for (let i = 0; i < len; i++) {{ lp = 0.76 * lp + 0.24 * (Math.random() * 2 - 1); d[i] = lp * Math.pow(1 - i / len, 2.7); }}
  }}
  return b;
}}

function initAudio() {{
  if (ctx) {{ if (ctx.state === 'suspended') ctx.resume(); return; }}
  const AC = window.AudioContext || window.webkitAudioContext;
  ctx = new AC();
  driveCurve = makeDrive(2.1);
  comp = ctx.createDynamicsCompressor(); comp.threshold.value = -10; comp.ratio.value = 3.2;
  master = ctx.createGain(); master.gain.value = 0.84;
  revNode = ctx.createConvolver(); revNode.buffer = makeHall(ctx);
  revWet = ctx.createGain(); revWet.gain.value = 0.24;
  revNode.connect(revWet); revWet.connect(comp);
  comp.connect(master); master.connect(ctx.destination);
  mediaDest = ctx.createMediaStreamDestination(); master.connect(mediaDest);
}}

// --- DRUMS (SUPPORTS SAMPLE-ACCURATE LIVE! MICRO-TIMING RUBATO & STAGE FILLS!) ---
function hitKick(vel, startTime = null) {{
  const now = (startTime !== null) ? startTime : ctx.currentTime;
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.type = 'sine';
  o.frequency.setValueAtTime(135, now); o.frequency.exponentialRampToValueAtTime(44, now + 0.11);
  g.gain.setValueAtTime(vel, now); g.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);
  o.connect(g); g.connect(comp); o.start(now); o.stop(now + 0.26);
}}
function hitSnare(vel, isRim, startTime = null) {{
  const now = (startTime !== null) ? startTime : ctx.currentTime;
  const dur = isRim ? 0.06 : 0.16;
  const len = Math.floor(ctx.sampleRate * dur);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * 0.28));
  const src = ctx.createBufferSource(); src.buffer = buf;
  const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = isRim ? 1650 : 1150; f.Q.value = isRim ? 3.5 : 1.1;
  const g = ctx.createGain(); g.gain.value = vel;
  src.connect(f); f.connect(g); g.connect(comp); g.connect(revNode);
  src.start(now);
}}
function hitHat(vel, startTime = null) {{
  const now = (startTime !== null) ? startTime : ctx.currentTime;
  const len = Math.floor(ctx.sampleRate * 0.045);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * 0.22));
  const src = ctx.createBufferSource(); src.buffer = buf;
  const f = ctx.createBiquadFilter(); f.type = 'highpass'; f.frequency.value = 6800;
  const g = ctx.createGain(); g.gain.value = vel;
  src.connect(f); f.connect(g); g.connect(comp); src.start(now);
}}

// --- MULTI-INSTRUMENT SYNTH VOICES (SAMPLE-ACCURATE startTime FOR HOST ⊃ GUEST NESTING!) ---
function playSynthVoice(instName, midi, durSec, vel, panVal, bendSemi = 0, startTime = null) {{
  initAudio();
  const now = (startTime !== null) ? startTime : ctx.currentTime;
  const hz = midiToHz(midi);
  const pan = ctx.createStereoPanner(); pan.pan.value = panVal;
  const amp = ctx.createGain();

  if (instName === 'bell' || instName === 'piano') {{
    // Pure Integer-Harmonic Anti-Merzbow Crystal Bell / Debussy Glass Piano!
    const partials = (instName === 'bell') ? [[1, 0.72, 1.0], [2, 0.22, 0.5], [3, 0.07, 0.28]] : [[1, 0.65, 1.0], [2, 0.28, 0.65], [3, 0.10, 0.4]];
    partials.forEach(([mul, wt, decF]) => {{
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine'; o.frequency.value = hz * mul;
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(vel * wt, now + 0.010);
      g.gain.exponentialRampToValueAtTime(0.0001, now + durSec * decF + 0.45);
      o.connect(g); g.connect(pan);
      o.start(now); o.stop(now + durSec * decF + 0.50);
    }});
    pan.connect(comp); pan.connect(revNode);
    return;
  }}

  if (instName === 'harp') {{
    // Crisp Plucked Baroque Harpsichord!
    const o = ctx.createOscillator(); o.type = 'sawtooth'; o.frequency.value = hz;
    const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = Math.min(4800, hz * 3.8); f.Q.value = 1.4;
    amp.gain.setValueAtTime(0.0001, now); amp.gain.linearRampToValueAtTime(vel * 0.9, now + 0.004);
    amp.gain.exponentialRampToValueAtTime(0.0001, now + durSec * 0.85 + 0.18);
    o.connect(f); f.connect(amp); amp.connect(pan); pan.connect(comp); pan.connect(revNode);
    o.start(now); o.stop(now + durSec + 0.22);
    return;
  }}

  if (instName === 'sid') {{
    // Warm Filtered C64 6581 Square/Triangle Lead (ZERO harsh 50 Hz monster blurbs!)
    const o1 = ctx.createOscillator(); o1.type = 'square'; o1.frequency.value = hz;
    const o2 = ctx.createOscillator(); o2.type = 'triangle'; o2.frequency.value = hz * 1.002;
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 2600 + 1100 * ST.edgy; f.Q.value = 2.2;
    amp.gain.setValueAtTime(0.0001, now); amp.gain.linearRampToValueAtTime(vel * 0.58, now + 0.008);
    amp.gain.exponentialRampToValueAtTime(0.0001, now + durSec + 0.12);
    o1.connect(f); o2.connect(f); f.connect(amp); amp.connect(pan); pan.connect(comp); pan.connect(revNode);
    o1.start(now); o2.start(now); o1.stop(now + durSec + 0.15); o2.stop(now + durSec + 0.15);
    return;
  }}

  if (instName === 'blues') {{
    // Singing Gary Moore / Yngwie Guitar with expressive pitch bend & 4.45 Hz human vibrato!
    const o1 = ctx.createOscillator(); o1.type = 'sawtooth';
    const startHz = midiToHz(midi + bendSemi);
    o1.frequency.setValueAtTime(startHz, now);
    if (bendSemi !== 0) o1.frequency.exponentialRampToValueAtTime(hz, now + Math.min(0.18, durSec * 0.45));
    const vib = ctx.createOscillator(), vg = ctx.createGain();
    vib.frequency.value = 4.45; vg.gain.value = hz * 0.011;
    vib.connect(vg); vg.connect(o1.frequency);
    const sh = ctx.createWaveShaper(); sh.curve = driveCurve;
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 2350; f.Q.value = 2.6;
    amp.gain.setValueAtTime(0.0001, now); amp.gain.linearRampToValueAtTime(vel * 0.65, now + 0.016);
    amp.gain.exponentialRampToValueAtTime(vel * 0.45, now + durSec * 0.75);
    amp.gain.exponentialRampToValueAtTime(0.0001, now + durSec + 0.25);
    o1.connect(sh); sh.connect(f); f.connect(amp); amp.connect(pan); pan.connect(comp); pan.connect(revNode);
    o1.start(now); vib.start(now); o1.stop(now + durSec + 0.28); vib.stop(now + durSec + 0.28);
    return;
  }}

  // Default: Creamy 3-Oscillator 24 dB/oct Analog Ladder Voice!
  const o1 = ctx.createOscillator(); o1.type = 'sawtooth'; o1.frequency.value = hz;
  const o2 = ctx.createOscillator(); o2.type = 'triangle'; o2.frequency.value = hz * 0.5015;
  const sh = ctx.createWaveShaper(); sh.curve = driveCurve;
  const f1 = ctx.createBiquadFilter(); f1.type = 'lowpass'; f1.Q.value = 2.4;
  const f2 = ctx.createBiquadFilter(); f2.type = 'lowpass'; f2.Q.value = 3.2;
  const fc = 950 + 1800 * ST.edgy;
  [f1, f2].forEach(fl => {{
    fl.frequency.setValueAtTime(fc * 0.7, now);
    fl.frequency.exponentialRampToValueAtTime(Math.min(7200, fc * 3.1), now + 0.018);
    fl.frequency.exponentialRampToValueAtTime(fc, now + durSec * 0.7 + 0.15);
  }});
  amp.gain.setValueAtTime(0.0001, now); amp.gain.linearRampToValueAtTime(vel * 0.62, now + 0.010);
  amp.gain.exponentialRampToValueAtTime(0.0001, now + durSec + 0.22);
  o1.connect(sh); o2.connect(sh); sh.connect(f1); f1.connect(f2); f2.connect(amp); amp.connect(pan);
  pan.connect(comp); pan.connect(revNode);
  o1.start(now); o2.start(now); o1.stop(now + durSec + 0.26); o2.stop(now + durSec + 0.26);
}}

function activeChord() {{
  if (ST.sellout) return PROG_SELLOUT[ST.barIdx % 4];
  if (ST.edgy > 0.72) return PROG_EDGY[ST.barIdx % PROG_EDGY.length];
  return PROG_SOBER[ST.barIdx % PROG_SOBER.length];
}}

function graphMixProfile() {{
  let sumW = 0;
  for (let i = 0; i < GRAPH_POTS.length; i++) sumW += ST.g[i];
  const weights = GRAPH_POTS.map((_, i) => sumW > 1e-4 ? ST.g[i] / sumW : (1.0 / GRAPH_POTS.length));
  let domIdx = 0;
  for (let i = 1; i < weights.length; i++) if (weights[i] > weights[domIdx]) domIdx = i;

  const avg = key => GRAPH_POTS.reduce((acc, p, i) => acc + weights[i] * p.profile[key], 0);
  // Sample a community proportionally to its pot weight for real 3-mer motif draw
  let r = Math.random(), acc = 0, pickIdx = domIdx;
  for (let i = 0; i < weights.length; i++) {{ acc += weights[i]; if (r <= acc) {{ pickIdx = i; break; }} }}

  return {{
    weights,
    domIdx,
    domPot: GRAPH_POTS[domIdx],
    pickPot: GRAPH_POTS[pickIdx],
    offbeat: avg("offbeat_rate"),
    breath: avg("breath_ratio"),
    chrom: avg("chromatic_rate"),
    stepwise: avg("stepwise_rate"),
    leap: avg("wide_leap_rate"),
    density: avg("density_nps"),
    medianMidi: avg("median_midi"),
    repRate: avg("rep_rate"),
  }};
}}

// ============================================================================
// AUTO-META BAND ENGINE (100% DRIVEN BY UNSUPERVISED GRAPH COMMUNITIES G1..G6!)
// ============================================================================
function bandTick() {{
  if (!ctx || !ST.playing) return;
  const stepSec = (60.0 / ST.bpm) * 0.5; // 8th-note clock
  const ch = activeChord();
  const s = ST.stepIdx % 8;
  const gm = graphMixProfile();
  const dom = gm.domPot;
  document.getElementById("chord-readout").textContent = `${{ch.name}} · ${{dom.pot_id}} ${{dom.name}}`;
  // LIVE! Vector Stage Ambience + Dynamic Bar-Burst Swell (+0.581 loading!) + Human Rubato (±24ms!)
  const liveAmt = ST.sellout ? 0.0 : ST.live;
  const isBurstBar = (ST.barIdx % 4 === 3) || (ST.barIdx % 8 >= 4);
  const dynSwell = 1.0 + liveAmt * (isBurstBar ? 0.26 : -0.16); // real bar_burst_cv contrast!
  const jitter = (scale = 1.0) => ctx.currentTime + Math.max(0.0, (Math.random() * 0.024 * liveAmt * scale));
  const laidBack = () => ctx.currentTime + (0.008 + Math.random() * 0.014) * liveAmt; // laid-back human snare pocket!
  revWet.gain.setTargetAtTime(0.12 + 0.24 * liveAmt + 0.30 * (ST.jiPure ? 1.0 : gm.breath * 2.0) + 0.12 * ST.edgy, ctx.currentTime, 0.08);

  // Syncopation & groove intensity derived strictly from empirical cluster offbeat_rate & chromatic_rate!
  const syncopation = Math.max(0, Math.min(1, (gm.offbeat - 0.28) / 0.065)); // High in G1/G2, low in G5/G6
  const rockDrive   = Math.max(0, Math.min(1, (0.20 - gm.chrom) / 0.14));    // High in G1/G2/G3, low in G5/G6
  const classicality = Math.max(0, Math.min(1, (gm.chrom - 0.12) / 0.13));   // High in G4/G5/G6

  // 1. DRUMS (suppressed gracefully in Pure JI Anti-Merzbow or pure Classical G6; LIVE! adds bar-4/8 fills & push-pull!)
  if (ST.inst.drums && !ST.jiPure && classicality < 0.85) {{
    const dScale = Math.max(0.15, 1.0 - classicality * 0.72) * dynSwell;
    if (ST.sellout) {{
      if (s % 2 === 0) hitKick(0.32 * dScale);
      if (s === 2 || s === 6) hitSnare(0.26 * dScale, false);
      hitHat(0.10 * dScale);
    }} else if (syncopation > 0.72 && ST.g[0] >= ST.g[2]) {{
      if (s === 0 && ST.g[1] > 0.3) hitKick(0.26 * dScale, jitter(0.6));
      if (s === 4) {{ hitKick(0.34 * dScale, jitter(0.5)); hitSnare(0.22 * dScale, true, laidBack()); }}
      if (s % 2 === 1) hitHat(0.12 * dScale, jitter(1.1));
    }} else {{
      if (s === 0 || s === 4 || (gm.repRate > 0.30 && s === 3)) hitKick(0.30 * dScale, jitter(0.5));
      if (s === 2 || s === 6) hitSnare(0.24 * dScale, gm.repRate > 0.30, laidBack());
      // LIVE! spontaneous Bar-4/8 turnaround snare/ghost fill!
      if (liveAmt > 0.45 && ST.barIdx % 4 === 3 && (s === 5 || s === 7) && Math.random() < liveAmt * 0.75) {{
        hitSnare(0.19 * dScale, false, jitter(0.8));
      }}
      hitHat((s % 2 === 1 ? 0.11 : 0.06) * dScale, jitter(1.0));
    }}
  }}

  // 2. BASS (adapts smoothly to Graph community offbeat/density/chromaticism!)
  if (ST.inst.bass) {{
    const playBass = ST.sellout ? true
      : (gm.repRate > 0.30 ? true
      : (syncopation > 0.65 ? (s === 0 || s === 3 || s === 5)
      : (s === 0 || s === 4)));
    if (playBass) {{
      const o = ctx.createOscillator(), f = ctx.createBiquadFilter(), g = ctx.createGain();
      o.type = (ST.jiPure || classicality > 0.55 || syncopation > 0.75) ? 'sine' : 'sawtooth';
      o.frequency.value = midiToHz(ch.root + ((ST.sellout || gm.leap > 0.45) && s % 2 === 1 ? 12 : 0));
      f.type = 'lowpass'; f.frequency.value = (ST.jiPure ? 230 : 340 + 320 * rockDrive);
      const now = ctx.currentTime;
      g.gain.setValueAtTime(0.0001, now); g.gain.linearRampToValueAtTime(0.21, now + 0.01);
      g.gain.exponentialRampToValueAtTime(0.0001, now + stepSec * (gm.repRate > 0.30 || ST.sellout ? 0.92 : 1.7));
      o.connect(f); f.connect(g); g.connect(comp); o.start(now); o.stop(now + stepSec * 1.8);
    }}
  }}

  // 3. CHORDS / HARMONY (adapts to Graph offbeat skank vs. Classical harpsichord/piano vs. Rock pad!)
  if (ST.inst.chords) {{
    if (syncopation > 0.68 && !ST.jiPure && (s === 1 || s === 3 || s === 5 || s === 7)) {{
      ch.chord.forEach((cn, i) => playSynthVoice(dom.voice === 'harp' ? 'harp' : 'piano', cn, 0.14, 0.13, -0.35 + i * 0.25));
    }} else if (s === 0 || (gm.density > 0.26 && s === 4)) {{
      const cInst = (ST.jiPure || ST.edgy > 0.58) ? 'piano' : (dom.voice === 'harp' ? 'harp' : (classicality > 0.45 ? 'piano' : 'ladder'));
      ch.chord.forEach((cn, i) => playSynthVoice(cInst, cn - (cInst === 'ladder' ? 12 : 0), stepSec * 4.5, 0.095, -0.35 + i * 0.24));
    }}
  }}

  // 4. AUTO LEAD (TRUE DUAL AUTOSEED CODEC: SEQUENTIAL SAMPLING FROM SAME 3-LEVEL COMPRESSOR!)
  if (ST.inst.lead) {{
    const activeSteps = ST.sellout ? [0, 1, 2, 4, 5, 6]
      : (ST.jiPure ? [0, 3, 6] : (gm.density > 0.24 ? [0, 1, 2, 3, 4, 5, 7] : [0, 1, 2, 4, 5, 7]));
    const fireProb = ST.sellout ? 1.0 : Math.max(0.55, Math.min(0.95, 0.62 + gm.density * 1.1 - (ST.jiPure ? 0.22 : 0)));
    if (activeSteps.includes(s) && Math.random() < fireProb) {{
      let nm = ST.lastMidi;
      if (ST.sellout) {{
        // Rank-1 commercial 1-bar hook stamp -> watch live BITS/NOTE plummet to ~1.0 b/note!
        const sellHook = [0, 0, 7, -2, -5, 3, -3, 0];
        nm = (s === 0) ? (ch.chord[0] + 12) : (ST.lastMidi + sellHook[s]);
      }} else if (s === 0 && ST.barIdx % 4 === 0) {{
        // Phrase-boundary anchor on chord tone near weighted corpus median register
        const regOff = (gm.medianMidi > 70) ? 12 : 0;
        nm = ch.chord[0] + regOff;
      }} else if (ST.themeSeed.length >= 6 && ST.barIdx % 2 === 1 && Math.random() < Math.max(0.05, 0.20 + 0.45 * ST.hit - 0.18 * ST.edgy - 0.25 * liveAmt)) {{
        // Thematic A-A-B-A motif callback (LIVE! reduces verbatim 4-bar copy-paste -> -0.409 empirical loading!)
        const iv = ST.themeSeed[s % ST.themeSeed.length] - 12;
        nm = ST.lastMidi + iv;
      }} else {{
        // Sample next interval sequentially from the EXACT 3-Level Hierarchical Dual Codec!
        const probs = dualCodecDistribution(gm.weights, ST.lastMidi);
        const temp = Math.max(0.75, Math.min(1.42, 0.90 + 0.42 * ST.edgy + 0.16 * liveAmt - 0.22 * ST.hit));
        // Shard Bank layer mode modulates sampling sharpness/smoothing:
        const effTemp = (ST.shard === 'pwm') ? (temp * 1.15) : ((ST.shard === 'kmer') ? (temp * 0.92) : temp);
        let zSum = 0;
        const wP = new Float64Array(25);
        for (let x = 0; x < 25; x++) {{ wP[x] = Math.pow(probs[x], 1.0 / effTemp); zSum += wP[x]; }}
        let r = Math.random() * zSum, acc = 0, pickX = 12;
        for (let x = 0; x < 25; x++) {{ acc += wP[x]; if (r <= acc) {{ pickX = x; break; }} }}
        let iv = pickX - 12;
        if (ST.shard === 'layercake') iv = Math.max(-7, Math.min(7, iv));
        // LIVE! stage chorus lift (+0.303 loading) & wider stage range (-0.376 compactness)!
        const liveLift = (liveAmt > 0.5 && ST.barIdx % 8 >= 4 && s === 0) ? 12 : 0;
        nm = ST.lastMidi + iv + liveLift;
      }}

      // Keep comfortable musical range (LIVE! opens top ceiling from 84 -> 88!)
      const topCeil = Math.round(84 + 4 * liveAmt);
      while (nm < 55) nm += 12;
      while (nm > topCeil) nm -= 12;

      // Novozhilov Shadow Guard (snaps only minor-2nd harmonic clashes to nearest chord tone!)
      if (ST.guard) {{
        const pc = ((nm % 12) + 12) % 12;
        const clash = ch.chord.some(cn => {{ const d = ((pc - (cn % 12)) + 12) % 12; return d === 1 || d === 11; }});
        if (clash) {{
          // Pick nearest chord-tone pitch within ±2 semitones to preserve melodic continuity!
          let best = nm, bestD = 99;
          for (let off = -2; off <= 2; off++) {{
            const cPc = (((nm + off) % 12) + 12) % 12;
            if (ch.chord.some(cn => (cn % 12) === cPc) && Math.abs(off) < bestD) {{ best = nm + off; bestD = Math.abs(off); }}
          }}
          nm = best;
        }}
      }}

      const lInst = ST.jiPure ? 'bell' : (gm.pickPot.voice === 'moog' ? 'ladder' : gm.pickPot.voice);
      // LIVE! expressive human pitch-bend scoop & dynamic phrasing swell + micro-timing rubato!
      const bend = (lInst === 'blues' && (s === 2 || s === 5 || (liveAmt > 0.5 && s === 0))) ? (-2 * (0.7 + 0.3 * liveAmt)) : ((liveAmt > 0.65 && s === 0) ? -0.35 : 0);
      const leadVel = Math.min(0.34, 0.23 * dynSwell * (0.85 + 0.30 * Math.random() * liveAmt + (1 - liveAmt) * 0.15));
      const leadDur = stepSec * (ST.jiPure ? 2.2 : (1.02 + 0.32 * liveAmt * (s === 6 ? 1.4 : 0.6)));
      playSynthVoice(lInst, nm, leadDur, leadVel, (s % 2 === 0 ? 0.18 : -0.18), bend, jitter(0.9));
      observeNoteAndCompress(nm, gm.weights);
      flashKey(nm, true);

      // HOST ⊃ GUEST NESTING ENGINE (Auto-Band micro-ornament burst locked to Host chord!)
      if (!ST.sellout && ST.nestMode !== 'off' && ST.nestDepth > 0.04) {{
        const isPocket = (s === 2 || s === 5 || s === 6) || (ST.barIdx % 2 === 1 && s >= 4);
        const trig = (ST.nestMode === 'full')
          ? (Math.random() < ST.nestDepth * 0.92)
          : (isPocket && Math.random() < ST.nestDepth * 0.85);
        if (trig) scheduleNestedBurst(nm, stepSec, ch, ST.nestGuest, ST.nestSubdiv, ST.nestDepth);
      }}
    }}
  }}

  ST.stepIdx++;
  if (ST.stepIdx % 8 === 0) ST.barIdx++;
}}

// ============================================================================
// SAMPLE-ACCURATE HIERARCHICAL NESTING ENGINE (HOST ANCHOR ⊃ GUEST MICRO-RUN!)
// ============================================================================
function scheduleNestedBurst(hostMidi, hostDurSec, ch, guestIdx, subdiv, depth) {{
  initAudio();
  const gPot = GRAPH_POTS[guestIdx];
  const gTbl = CODEC.pots[guestIdx];
  const gVoice = ST.jiPure ? 'bell' : (gPot.voice === 'moog' ? 'ladder' : gPot.voice);
  const subSec = hostDurSec / subdiv;
  const baseT = ctx.currentTime;
  const gWeights = GRAPH_POTS.map((_, i) => i === guestIdx ? 1.0 : 0.0);

  let curM = hostMidi;
  let prev1 = 12, prev2 = 12;
  for (let k = 1; k < subdiv; k++) {{
    // Sample micro-step strictly from the Guest community's Autoseed 3-mer table!
    let sum = 0;
    const pArr = new Float64Array(25);
    for (let x = 0; x < 25; x++) {{
      const iv = x - 12;
      if (Math.abs(iv) > 7 || iv === 0) {{ pArr[x] = 1e-5; continue; }} // keep nested run agile & moving!
      const cand = curM + iv;
      if (cand < 55 || cand > 88) {{ pArr[x] = 1e-6; continue; }}
      pArr[x] = tableProb(gTbl, x, prev1, prev2);
      sum += pArr[x];
    }}
    let r = Math.random() * sum, acc = 0, pickX = 14;
    for (let x = 0; x < 25; x++) {{ acc += pArr[x]; if (r <= acc) {{ pickX = x; break; }} }}
    let nextM = curM + (pickX - 12);

    // Novozhilov Shadow Guard keeps the nested Guest run glued to the Host's chord & harmonic argument!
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
    // On final micro-step of a ×3/×4 run, gently pull back toward Host anchor register so argument stays intact!
    if (k === subdiv - 1 && Math.abs(nextM - hostMidi) > 9) {{
      nextM = hostMidi + Math.sign(nextM - hostMidi) * 5;
    }}
    const realIv = Math.max(-12, Math.min(12, nextM - curM)) + 12;
    prev2 = prev1; prev1 = realIv; curM = nextM;

    const vel = (0.14 + 0.12 * depth) * (1.0 - 0.10 * k);
    const pan = (k % 2 === 1 ? -0.34 : 0.34);
    const startT = baseT + k * subSec;
    playSynthVoice(gVoice, curM, subSec * 1.15, vel, pan, 0, startT);
    setTimeout(() => flashKey(curM, 'nest'), Math.max(0, Math.round(k * subSec * 1000)));
    observeNoteAndCompress(curM, gWeights);
  }}
}}

function restartBand() {{
  if (bandTimer) clearInterval(bandTimer);
  if (ST.playing) bandTimer = setInterval(bandTick, ((60.0 / ST.bpm) * 0.5) * 1000);
}}

// ============================================================================
// CONTROLS, SCENES, TOTAL SELLOUT EJECT, & ANALOG NEEDLE METERS
// ============================================================================
function toggleBand() {{
  initAudio();
  ST.playing = !ST.playing;
  const b = document.getElementById("btn-play");
  b.innerHTML = `<span class="led-lamp"></span>${{ST.playing ? '■ AUTO BAND: ON' : '▶ AUTO BAND: OFF'}}`;
  b.classList.toggle("lit-green", ST.playing);
  restartBand();
}}

function toggleSellout() {{
  initAudio();
  ST.sellout = !ST.sellout;
  const b = document.getElementById("btn-sellout");
  b.classList.toggle("engaged", ST.sellout);
  b.textContent = ST.sellout ? "⏏ SELLOUT ENGAGED!" : "⏏ TOTAL SELLOUT";
  if (ST.sellout && !ST.playing) toggleBand();
  updateMeters();
}}

function toggleInst(k) {{
  ST.inst[k] = !ST.inst[k];
  const b = document.getElementById("inst-" + k);
  if (k === 'lead') {{
    b.innerHTML = `<span class="led-lamp"></span>${{ST.inst.lead ? 'Lead: FULL AUTO' : 'Lead: LEAVE FOR KEYS'}}`;
    b.classList.toggle("lit-green", ST.inst.lead);
    b.classList.toggle("lit", !ST.inst.lead);
  }} else {{
    b.classList.toggle("lit", ST.inst[k]);
  }}
}}

function setSoloInst(name) {{
  ST.soloInst = name;
  ['ladder','blues','sid','harp','bell','piano'].forEach(k => document.getElementById("si-" + k).classList.toggle("lit", k === name));
}}

function setNestMode(mode) {{
  ST.nestMode = mode;
  ['off','pocket','full'].forEach(k => document.getElementById("nm-" + k).classList.toggle("lit", k === mode));
  updateNestReadout(); updateMeters();
}}
function setNestGuest(idx) {{
  ST.nestGuest = idx;
  GRAPH_POTS.forEach((_, i) => document.getElementById("ng-g" + i).classList.toggle("lit-green", i === idx));
  updateNestReadout(); updateMeters();
}}
function setNestSubdiv(sd) {{
  ST.nestSubdiv = sd;
  [2, 3, 4].forEach(v => document.getElementById("ns-" + v).classList.toggle("lit", v === sd));
  updateNestReadout();
}}
function updateNestReadout() {{
  const gm = graphMixProfile();
  const gp = GRAPH_POTS[ST.nestGuest];
  const el = document.getElementById("nest-readout");
  if (!el) return;
  el.textContent = (ST.nestMode === 'off')
    ? `FLAT HORIZONTAL MIX (NESTING OFF)`
    : `${{gm.domPot.pot_id}} ${{gm.domPot.name}} ⊃ ${{gp.pot_id}} ${{gp.name}} [${{ST.nestMode.toUpperCase()}} · ×${{ST.nestSubdiv}} · ${{Math.round(ST.nestDepth*100)}}%]`;
}}

function setShard(sh) {{
  ST.shard = sh;
  ['kmer','pwm','lc'].forEach((k, i) => document.getElementById("sh-" + k).classList.toggle("lit", ['kmer','pwm','layercake'][i] === sh));
}}
function setAlpha(a) {{
  ST.alpha = a;
  [0, 0.5, 1].forEach((v, i) => document.getElementById("rp-" + i).classList.toggle("lit", v === a));
  updateMeters();
}}
function toggleGuard() {{
  ST.guard = !ST.guard;
  const b = document.getElementById("ng-btn");
  b.textContent = ST.guard ? "Guard ON" : "Guard OFF";
  b.classList.toggle("lit-green", ST.guard);
  updateMeters();
}}
function toggleMetric() {{
  ST.metric = (ST.metric === 'riemannian') ? 'euclidean' : 'riemannian';
  const b = document.getElementById("mt-btn");
  b.textContent = (ST.metric === 'riemannian') ? "Σ⁻¹" : "EUC";
  b.classList.toggle("lit", ST.metric === 'riemannian');
  updateMeters();
}}

function toggleAntiMerz() {{
  ST.jiPure = !ST.jiPure;
  const b = document.getElementById("am-btn");
  b.classList.toggle("lit-green", ST.jiPure);
  updateMeters();
}}

function loadScene(name) {{
  initAudio();
  if (ST.sellout) toggleSellout();
  const S = {{
    g2_nest_g3: {{ g:[0.15, 0.90, 0.15, 0.05, 0.10, 0.05], hit:0.74, edgy:0.48, live:0.82, bpm:86,  ji:false, solo:'blues', nestMode:'pocket', nestGuest:2, nestSubdiv:3, nestDepth:0.78 }},
    g6_nest_g4: {{ g:[0.05, 0.05, 0.05, 0.15, 0.25, 0.90], hit:0.76, edgy:0.45, live:0.35, bpm:114, ji:false, solo:'harp',  nestMode:'full',   nestGuest:3, nestSubdiv:2, nestDepth:0.68 }},
    g1_g4:      {{ g:[0.85, 0.10, 0.05, 0.82, 0.10, 0.05], hit:0.78, edgy:0.38, live:0.60, bpm:114, ji:false, solo:'sid',   nestMode:'off',    nestGuest:3, nestSubdiv:2, nestDepth:0.40 }},
    g5_g6_ji:   {{ g:[0.00, 0.05, 0.00, 0.10, 0.85, 0.88], hit:0.72, edgy:0.42, live:0.25, bpm:92,  ji:true,  solo:'bell',  nestMode:'pocket', nestGuest:5, nestSubdiv:3, nestDepth:0.55 }},
  }}[name];
  S.g.forEach((v, i) => {{ ST.g[i] = v; POT_REFS["g" + i].setVal(v, false); }});
  ST.hit = S.hit; POT_REFS.hit.setVal(S.hit, false);
  ST.edgy = S.edgy; POT_REFS.edgy.setVal(S.edgy, false);
  ST.live = S.live; POT_REFS.live.setVal(S.live, false);
  ST.bpm = S.bpm; POT_REFS.bpm.setVal(S.bpm, false);
  if (ST.jiPure !== S.ji) toggleAntiMerz();
  setSoloInst(S.solo);
  setNestMode(S.nestMode);
  setNestGuest(S.nestGuest);
  setNestSubdiv(S.nestSubdiv);
  ST.nestDepth = S.nestDepth; POT_REFS.nestDepth.setVal(S.nestDepth, false);
  resetCodecHistory();
  if (!ST.playing) toggleBand();
  restartBand(); updateNestReadout(); updateMeters();
}}

function toggleRecord() {{
  initAudio();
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
  }} else {{
    mediaRec.stop(); ST.recording = false; b.textContent = "● TAPE REC"; b.classList.remove("lit");
  }}
}}

function setNeedle(id, norm01) {{
  const deg = -48 + Math.max(0, Math.min(1, norm01)) * 96;
  document.getElementById(id).style.transform = `translateX(-50%) rotate(${{deg.toFixed(1)}}deg)`;
}}

function updateMeters() {{
  // Effective diversity (Shannon entropy over active graph communities!)
  const sumW = ST.g.reduce((a, b) => a + b, 0);
  let ent = 0;
  if (sumW > 1e-4) {{
    ST.g.forEach(v => {{ const p = v / sumW; if (p > 1e-4) ent -= p * Math.log2(p); }});
  }}
  const mixRich = ent / Math.log2(GRAPH_POTS.length); // 0..1 graph mix diversity
  const nestBonus = (ST.nestMode === 'off') ? 0 : (ST.nestMode === 'full' ? 0.42 : 0.24) * ST.nestDepth;
  const dEff = ST.sellout ? 1.02 : Math.min(3.9, Math.max(1.2, 1.75 + 0.85 * mixRich + nestBonus + 0.65 * ST.edgy - 0.25 * ST.hit));
  const pHit = ST.sellout ? 0.99 : Math.min(0.98, Math.max(0.10, 0.24 + 0.68 * ST.hit - (ST.guard ? 0 : 0.28) - (ST.edgy > 0.75 ? 0.14 : 0)));
  const bpn = ST.emaBpn;
  document.getElementById("vu-deff").textContent = dEff.toFixed(2) + "D";
  document.getElementById("vu-phit").textContent = pHit.toFixed(2);
  document.getElementById("vu-bpn").textContent = bpn.toFixed(2) + "b";
  setNeedle("ndl-deff", (dEff - 0.8) / 3.0);
  setNeedle("ndl-phit", pHit);
  setNeedle("ndl-bpn", (bpn - 0.8) / 4.2);
  updateNestReadout();
}}

// ============================================================================
// SEPARATE 25-KEY SOLO SYNTH KEYBOARD (PLAY ON TOP OF THE META BAND ANYTIME!)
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
  const bend = (ST.soloInst === 'blues') ? -2 : 0;
  const hostDur = (60.0 / ST.bpm) * 0.95;
  playSynthVoice(ST.soloInst, m, hostDur, 0.34, 0.0, bend);
  ST.userMotif.push(m); if (ST.userMotif.length > 16) ST.userMotif.shift();
  observeNoteAndCompress(m, graphMixProfile().weights);
  flashKey(m, false);
  // LIVE KEYBOARD HOST ⊃ GUEST NESTING! Your pressed key becomes the Host anchor!
  if (ST.nestMode !== 'off' && ST.nestDepth > 0.05) {{
    scheduleNestedBurst(m, hostDur, activeChord(), ST.nestGuest, ST.nestSubdiv, ST.nestDepth);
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
  const cls = (kind === 'nest') ? "nest-lit" : (kind ? "band-lit" : "active");
  el.classList.add(cls); setTimeout(() => el.classList.remove(cls), kind === 'nest' ? 130 : 200);
}}

window.addEventListener("keydown", e => {{
  if (e.repeat) return;
  if (e.code === "Space") {{ e.preventDefault(); toggleBand(); return; }}
  const k = e.key.toLowerCase();
  if (k in QWERTY) playSoloKey(QWERTY[k]);
}});

updateMeters();
</script>
</body>
</html>
"""

with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(HTML)
print(f"BUILT HYPERTONE MK.I ({len(HTML):,} bytes) -> {HTML_PATH}", flush=True)
"""
"""
