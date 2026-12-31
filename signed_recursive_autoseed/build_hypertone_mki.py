#!/usr/bin/env python3
"""
Builds `HYPERTONE MK.I — SELF-ABSTRACTED SYNTHESIZER`:
  - 100% trademark-clean & artist-name-free UI (zero artist/brand names in panels or presets;
    6 unsupervised 247-song graph communities G1..G6 labeled strictly by their empirical
    structural profiles, plus 4 clean musical Examples!)
  - DEFAULT SOUND: Smoky, slightly-edgy `Lounge / Big-Band Easy Listening` (104 BPM):
      * Extended noir-lounge chords (Dm9 -> G13 -> Cmaj9 -> A7#5 -> Ab13 tritone sub -> Cmaj9#11)
      * Warm Rhodes electric piano + soft muted big-band brass swells + walking upright bass
      * Brushed swing ride & rim-click + REAL Karplus-Strong Hollowbody Guitar (`AudioBufferSourceNode`
        — 100% crash-proof on Chrome/Safari/Firefox, physically impossible to mute!)
  - PAIRED A (HOST) / B (NESTED) SLIDERS BELOW EACH OTHER on all 6 graph communities + Master A⊃B
    Nesting slider + LIVE! fader (88.3° orthogonal to Hit) + User-Keys Sequence Steering + Live
    Dual-Autoseed `BITS/NOTE` VU meter!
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
    graph_pots_raw = json.load(f)
with open(CODEC_PATH) as f:
    codec_tables = json.load(f)
with open(LIVE_VEC_PATH) as f:
    live_vec = json.load(f)

# Strip all artist/franchise names and label each of the 6 unsupervised graph communities purely
# by its empirical acoustic/structural signature!
STRUCTURAL_NAMES = [
    ("Syncopated Groove",     "High offbeat · wide leaps"),
    ("Expressive Leap",       "Broad contour · low chrom."),
    ("Driving Riff",          "High repetition · pedal motif"),
    ("Chromatic Turn",        "Stepwise · crisp arcade turns"),
    ("Symphonic Minor",       "High breath · stepwise runs"),
    ("Dense Counterpoint",    "High chrom. · upper register"),
]
clean_pots = []
for i, p in enumerate(graph_pots_raw["pots"]):
    sname, sdesc = STRUCTURAL_NAMES[i]
    v = p["voice"]
    v_clean = "guitar" if v == "blues" else ("rhodes" if v == "moog" else v)
    clean_pots.append({
        "pot_id": p["pot_id"],
        "name": sname,
        "sub": f"{sdesc} (n={p['n_songs']})",
        "n_songs": p["n_songs"],
        "real_top_3mers": p["real_top_3mers"],
        "voice": v_clean,
        "profile": p["profile"],
    })

graph_clean = {
    "n_songs": graph_pots_raw["n_songs"],
    "k_nn": graph_pots_raw["k_nn"],
    "graph_modularity_Q": graph_pots_raw["graph_modularity_Q"],
    "pots": clean_pots,
}

atlas_mini = json.dumps({
    "stress_euc": atlas["mahalanobis_stress_euc"],
    "stress_riem": atlas["mahalanobis_stress_riem"],
    "eff_rank": atlas["eff_rank_16d"],
    "live_angle_deg": live_vec["angle_to_hit_deg"],
}, separators=(",", ":"))
graph_mini = json.dumps(graph_clean, separators=(",", ":"))
codec_mini = json.dumps(codec_tables, separators=(",", ":"))
graph_q_str = f"{graph_clean['graph_modularity_Q']:.3f}"
graph_n_str = str(graph_clean["n_songs"])

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HYPERTONE MK.I — Self-Abstracted Synthesizer (Ref. Nitta et al.)</title>
<script src="https://cdn.jsdelivr.net/npm/soundfont-player@0.12.0/dist/soundfont-player.min.js"></script>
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
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; border-bottom: 2px solid #343a30; padding-bottom: 11px; margin-bottom: 12px;
  }}
  .brass-plate {{
    background: linear-gradient(135deg, #c8a85e 0%, #8f7133 48%, #b9974d 100%);
    color: #1a150b; padding: 7px 13px; border-radius: 4px; border: 1px solid #ecd69c;
    box-shadow: inset 0 1px 2px rgba(255,255,255,0.45), 0 3px 8px rgba(0,0,0,0.65);
  }}
  .brass-plate h1 {{
    margin: 0; font-size: 19px; font-weight: 900; letter-spacing: 0.12em;
    font-family: Georgia, "Times New Roman", serif;
  }}
  .brass-plate .sub {{
    font-size: 9.5px; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; margin-top: 1px;
  }}
  .transport-bar {{ display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }}

  .vbtn {{
    background: linear-gradient(180deg, #3a3e35 0%, #242720 100%);
    color: var(--ink); border: 1px solid #575e50; border-bottom: 3px solid #121410;
    border-radius: 4px; padding: 7px 10px; font-family: inherit; font-size: 11px;
    font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; cursor: pointer;
    box-shadow: 0 2px 5px rgba(0,0,0,0.5); transition: all 0.08s;
  }}
  .vbtn:hover {{ border-color: var(--brass1); color: #fff; }}
  .vbtn:active {{ transform: translateY(1px); border-bottom-width: 1px; }}
  .vbtn.lit {{
    background: linear-gradient(180deg, #d97706 0%, #92400e 100%);
    color: #fffbeb; border-color: #fcd34d;
    box-shadow: 0 0 12px rgba(245,158,11,0.5), inset 0 1px 2px rgba(255,255,255,0.4);
  }}
  .vbtn.lit-green {{
    background: linear-gradient(180deg, #15803d 0%, #14532d 100%);
    color: #dcfce7; border-color: #4ade80; box-shadow: 0 0 12px rgba(74,222,128,0.45);
  }}
  .vbtn.lit-cyan {{
    background: linear-gradient(180deg, #0369a1 0%, #0c4a6e 100%);
    color: #e0f2fe; border-color: #38bdf8; box-shadow: 0 0 12px rgba(56,189,248,0.45);
  }}

  .sellout-housing {{
    background: repeating-linear-gradient(-45deg, #eab308, #eab308 7px, #141414 7px, #141414 14px);
    padding: 4px; border-radius: 7px; border: 2px solid #0b0b0b; box-shadow: 0 4px 12px rgba(0,0,0,0.75);
  }}
  .eject-btn {{
    background: linear-gradient(180deg, #b91c1c 0%, #7f1d1d 100%);
    color: #fee2e2; border: 2px solid #ef4444; border-bottom: 4px solid #450a0a;
    border-radius: 4px; padding: 7px 12px; font-family: inherit; font-size: 11.5px;
    font-weight: 900; letter-spacing: 0.08em; text-transform: uppercase; cursor: pointer;
    text-shadow: 0 1px 2px rgba(0,0,0,0.8);
  }}
  .eject-btn.engaged {{
    background: linear-gradient(180deg, #ef4444 0%, #b91c1c 100%); color: #fff;
    animation: sellPulse 0.85s infinite alternate;
  }}
  @keyframes sellPulse {{
    from {{ box-shadow: 0 0 12px rgba(239,68,68,0.7); }}
    to   {{ box-shadow: 0 0 28px rgba(255,80,80,1.0); }}
  }}

  .grid-upper {{
    display: grid; grid-template-columns: 1.95fr 1.05fr 1.05fr; gap: 11px; margin-bottom: 11px;
  }}
  @media (max-width: 1060px) {{ .grid-upper {{ grid-template-columns: 1fr; }} }}

  .bay {{
    background: var(--panel); border: 1px solid #3f463a; border-radius: 6px;
    padding: 10px 11px 11px; box-shadow: inset 0 2px 8px rgba(0,0,0,0.5);
  }}
  .bay-hdr {{
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    border-bottom: 1px solid #3b4236; padding-bottom: 5px; margin-bottom: 9px;
    font-size: 10.5px; font-weight: 800; letter-spacing: 0.09em; text-transform: uppercase; color: var(--silk);
  }}
  .bay-hdr .mark {{ font-size: 9.5px; color: var(--brass1); letter-spacing: 0.05em; }}

  .ab-preset-bar {{
    background: #141713; border: 1px solid #384033; border-radius: 5px; padding: 6px 8px;
    margin-bottom: 8px; display: flex; flex-direction: column; gap: 5px;
  }}
  .ab-preset-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px; }}
  .ab-preset-lbl {{ font-size: 9px; font-weight: 900; min-width: 78px; letter-spacing: 0.05em; }}
  .vbtn.sm {{ padding: 4px 7px; font-size: 9.5px; border-bottom-width: 2px; }}

  .mixer-grid {{
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px 8px; margin-bottom: 7px;
  }}
  .mix-cell {{
    background: #161914; border: 1px solid #31372c; border-radius: 4px; padding: 4px 6px;
  }}
  .mix-cell .meta-head {{ margin-bottom: 1px; }}

  .ab-grid-6 {{
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px 10px; margin-bottom: 9px;
  }}
  @media (max-width: 680px) {{ .ab-grid-6 {{ grid-template-columns: 1fr; }} }}

  .ab-card {{
    background: #171a15; border: 1px solid #343b2f; border-radius: 5px;
    padding: 6px 8px 6px; box-shadow: inset 0 1px 4px rgba(0,0,0,0.45);
  }}
  .ab-title {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; margin-bottom: 4px; }}
  .ab-name {{ font-size: 10.5px; font-weight: 800; color: var(--ink); text-transform: uppercase; }}
  .ab-sub {{ font-size: 8.5px; color: var(--dim); }}

  .slider-row {{ display: grid; grid-template-columns: 52px 1fr 38px; align-items: center; gap: 6px; margin: 3px 0; }}
  .tag-a {{ font-size: 9px; font-weight: 900; color: #fbbf24; letter-spacing: 0.04em; }}
  .tag-b {{ font-size: 9px; font-weight: 900; color: #38bdf8; letter-spacing: 0.04em; }}
  .pot-val {{
    font-size: 10px; font-weight: 800; color: var(--brass1); background: #10120e;
    border: 1px solid #353b30; padding: 1px 4px; border-radius: 3px; text-align: center;
  }}
  .pot-val.cyan {{ color: #7dd3fc; border-color: #164e63; }}

  .nest-strip {{
    background: #151914; border: 1px solid #495342; border-radius: 5px; padding: 8px 10px;
    display: grid; grid-template-columns: 1.35fr 1fr; gap: 10px; align-items: center;
  }}
  @media (max-width: 720px) {{ .nest-strip {{ grid-template-columns: 1fr; }} }}

  .pots-grid-meta {{ display: flex; flex-direction: column; gap: 7px; margin-bottom: 9px; }}
  .meta-card {{ background: #181b16; border: 1px solid #33392f; border-radius: 5px; padding: 5px 8px 5px; }}
  .meta-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 2px; }}
  .meta-lbl {{ font-size: 10px; font-weight: 800; color: var(--ink); text-transform: uppercase; }}
  .meta-sub {{ font-size: 8.5px; color: var(--dim); margin-left: 5px; }}

  input.vslider {{
    -webkit-appearance: none; appearance: none; width: 100%; height: 9px;
    background: linear-gradient(180deg, #090a08 0%, #151713 100%);
    border: 1px solid #444a3e; border-radius: 3px; box-shadow: inset 0 2px 5px rgba(0,0,0,0.9);
    outline: none; cursor: pointer; margin: 2px 0;
  }}
  input.vslider::-webkit-slider-thumb {{
    -webkit-appearance: none; appearance: none; width: 22px; height: 17px; border-radius: 3px;
    background:
      linear-gradient(90deg, transparent 43%, var(--parch1) 43%, var(--parch1) 57%, transparent 57%),
      linear-gradient(180deg, #4b4d46 0%, #1d1f1b 50%, #10110f 100%);
    border: 1px solid #707466; box-shadow: 0 2px 5px rgba(0,0,0,0.85), inset 0 1px 1px rgba(255,255,255,0.28);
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

  .meters-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; margin-bottom: 9px; }}
  .vu-meter {{
    background: linear-gradient(180deg, var(--parch1) 0%, var(--parch2) 100%);
    border: 3px solid #121411; border-radius: 5px; padding: 5px 4px 3px;
    box-shadow: inset 0 2px 8px rgba(80,50,10,0.35), 0 0 12px rgba(245,180,70,0.16);
    text-align: center; position: relative; height: 74px; overflow: hidden;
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

  .theory-bay {{
    background: var(--panel); border: 1px solid #485141; border-radius: 6px;
    padding: 8px 11px 9px; margin-bottom: 11px; box-shadow: inset 0 2px 8px rgba(0,0,0,0.5);
  }}
  .theory-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 10px; align-items: center;
  }}
  @media (max-width: 920px) {{ .theory-grid {{ grid-template-columns: 1fr; }} }}
  .midi-sel {{
    background: #141713; color: var(--brass1); border: 1px solid #575e50; border-radius: 4px;
    padding: 6px 8px; font-family: inherit; font-size: 10.5px; font-weight: 700; max-width: 165px;
  }}

  .solo-deck {{
    background: #191c17; border: 1px solid #3f463a; border-radius: 6px;
    padding: 9px 11px 11px; box-shadow: inset 0 2px 8px rgba(0,0,0,0.55);
  }}
  .solo-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .kbd-wrap {{ background: #0d0f0c; border: 2px solid #2b2f28; border-radius: 5px; padding: 7px 7px 9px; overflow-x: auto; }}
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
    <!-- TOP BRASS PLATE + TRANSPORT + 4 CLEAN EXAMPLES + TOTAL SELLOUT -->
    <div class="top-bar">
      <div class="brass-plate">
        <h1>HYPERTONE MK.I</h1>
        <div class="sub">SELF-ABSTRACTED SYNTHESIZER · AUTOSEED &amp; SPLINTERED HYPERSPHERES · REF: NITTA ET AL. · SER. 0247-KN</div>
      </div>

      <div class="transport-bar">
        <button type="button" class="vbtn" id="btn-play"><span class="led-lamp"></span>▶ AUTO BAND: OFF</button>
        <button type="button" class="vbtn" id="btn-reseed" title="Clear current motif seed and launch a fresh Autoseed melodic trajectory immediately">↻ RESEED</button>
        <button type="button" class="vbtn lit-green" id="btn-sf" title="Toggle real studio-sampled instruments (MusyngKite SoundFonts) vs. built-in synth">🎻 SAMPLES: ON</button>
        <button type="button" class="vbtn" id="btn-midi" title="Connect WebMIDI Out to send multi-channel MIDI to Logic/GarageBand/Ableton/hardware synths">🎹 MIDI OUT</button>
        <select class="midi-sel" id="midi-port" title="Select WebMIDI Output Port"><option value="">MIDI: Off</option></select>
        <button type="button" class="vbtn lit-cyan" id="sc-lounge">Ex.1: Lounge</button>
        <button type="button" class="vbtn" id="sc-organ">Ex.2: Organ⊃Boogie</button>
        <button type="button" class="vbtn" id="sc-shred">Ex.3: Guitar⊃Run</button>
        <button type="button" class="vbtn" id="sc-crystal">Ex.4: Crystal</button>
        <button type="button" class="vbtn" id="btn-rec">● REC</button>
        <div class="sellout-housing">
          <button type="button" class="eject-btn" id="btn-sellout">⏏ TOTAL SELLOUT</button>
        </div>
      </div>
    </div>

    <!-- UPPER 3 LABORATORY BAYS -->
    <div class="grid-upper">
      <!-- BAY I: SEPARATE A & B FAMILIAR GENRE PRESETS + PAIRED A/B SLIDERS + MASTER NESTING -->
      <div class="bay">
        <div class="bay-hdr">
          <span>I. Style Matrix: A (Host) ⊃ B (Nested) · {graph_n_str} Songs · Q={graph_q_str}</span>
          <span class="mark" id="nest-readout">A ⊃ B NESTING</span>
        </div>

        <!-- SEPARATE FAMILIAR STARTING POINTS FOR A (HOST) AND B (NESTED) -->
        <div class="ab-preset-bar">
          <div class="ab-preset-row">
            <span class="ab-preset-lbl tag-a">SET A (HOST):</span>
            <button type="button" class="vbtn sm lit" id="pa-jazz">Jazz/Lounge</button>
            <button type="button" class="vbtn sm" id="pa-rock">Rock</button>
            <button type="button" class="vbtn sm" id="pa-metal">Metal</button>
            <button type="button" class="vbtn sm" id="pa-classical">Classical</button>
            <button type="button" class="vbtn sm" id="pa-arcade">Arcade</button>
            <button type="button" class="vbtn sm" id="pa-reggae">Reggae</button>
          </div>
          <div class="ab-preset-row">
            <span class="ab-preset-lbl tag-b">SET B (NEST):</span>
            <button type="button" class="vbtn sm lit-cyan" id="pb-jazz">Jazz/Lounge</button>
            <button type="button" class="vbtn sm" id="pb-rock">Rock</button>
            <button type="button" class="vbtn sm" id="pb-metal">Metal</button>
            <button type="button" class="vbtn sm" id="pb-classical">Classical</button>
            <button type="button" class="vbtn sm" id="pb-arcade">Arcade</button>
            <button type="button" class="vbtn sm" id="pb-reggae">Reggae</button>
          </div>
        </div>

        <div class="ab-grid-6" id="abStyleGrid"></div>

        <div class="nest-strip">
          <div>
            <div class="meta-head">
              <div><span class="meta-lbl" style="color:#7dd3fc;">A ⊃ B Nesting Depth</span><span class="meta-sub">(0% Pure A → 100% Full B Inside A)</span></div>
              <div class="pot-val cyan" id="val-nestDepth">52%</div>
            </div>
            <input type="range" class="vslider cyan" id="sl-nestDepth" min="0" max="1" step="0.01" value="0.52" />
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

      <!-- BAY II: STANDARD MIXER + META FADERS + BAND INSTRUMENTS + USER KEY STEERING -->
      <div class="bay">
        <div class="bay-hdr">
          <span>II. Mix Console &amp; Meta Faders</span>
          <span class="mark">MIX · HIT · EDGY · LIVE!</span>
        </div>
        <div class="sub-lbl" style="margin-top:0;">Standard Mix Faders (Live Audio Buses)</div>
        <div class="mixer-grid" id="stdMixer"></div>

        <div class="sub-lbl">Meta Faders (Hit · Edgy · LIVE! 88.3° · Tempo)</div>
        <div class="pots-grid-meta" id="metaPots"></div>

        <div class="sub-lbl">Mute / Solo Mode &amp; User Keys → Sequence</div>
        <div class="led-row">
          <button type="button" class="vbtn lit" id="inst-drums"><span class="led-lamp"></span>Drums</button>
          <button type="button" class="vbtn lit" id="inst-bass"><span class="led-lamp"></span>Bass</button>
          <button type="button" class="vbtn lit" id="inst-chords"><span class="led-lamp"></span>Chords</button>
          <button type="button" class="vbtn lit-green" id="inst-lead"><span class="led-lamp"></span>Lead: FULL AUTO</button>
        </div>
        <div class="led-row">
          <button type="button" class="vbtn" id="ks-off">Solo Only</button>
          <button type="button" class="vbtn" id="ks-motif">Steer Motif</button>
          <button type="button" class="vbtn lit-cyan" id="ks-both">Steer Chord+Motif</button>
        </div>
        <div class="led-row" style="margin-bottom:0;">
          <button type="button" class="vbtn lit" id="av-auto">Auto Lead</button>
          <button type="button" class="vbtn" id="av-guitar">Guitar</button>
          <button type="button" class="vbtn" id="av-brass">Brass</button>
          <button type="button" class="vbtn" id="av-organ">Organ</button>
        </div>
      </div>

      <!-- BAY III: BACKLIT VU METERS + SHARDS + RED PLENTY + STATUS -->
      <div class="bay">
        <div class="bay-hdr">
          <span>III. Kantorovich–Novozhilov</span>
          <span class="mark" id="chord-readout">Dm9 · LOUNGE</span>
        </div>

        <div class="meters-row">
          <div class="vu-meter">
            <div class="vu-title">D_eff DIM</div>
            <div class="vu-num" id="vu-deff">2.65D</div>
            <div class="vu-arc"></div>
            <div class="vu-needle" id="ndl-deff"></div>
            <div class="vu-pin"></div>
          </div>
          <div class="vu-meter">
            <div class="vu-title">P(HIT)</div>
            <div class="vu-num" id="vu-phit">0.80</div>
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

        <div class="sub-lbl">Abstract Live Steering (Form &amp; Arc)</div>
        <div class="led-row">
          <button type="button" class="vbtn" id="st-qa" title="Alternate odd-bar Question (Row A) and even-bar Answer (Row B) stereo phrases">Q ↔ A</button>
          <button type="button" class="vbtn" id="st-theme" title="Lock/unlock current 8-note motif as the recurring thematic anchor">★ Lock Theme</button>
          <button type="button" class="vbtn" id="st-build" title="4-bar rising climax: lifts register, brass swell &amp; groove energy">↗ Build</button>
          <button type="button" class="vbtn" id="st-breathe" title="4-bar intimate breakdown: sparse phrasing &amp; space">↘ Breathe</button>
          <button type="button" class="vbtn" id="st-mod" title="Modulate entire band harmony up to a fresh tonal center (+2/+3/+5 semi)">⟳ Modulate</button>
        </div>

        <div class="sub-lbl">The 3 Visions (Escape Geometries)</div>
        <div class="led-row">
          <button type="button" class="vbtn lit-cyan" id="vis-1">V1: Sober-Edgy</button>
          <button type="button" class="vbtn" id="vis-2">V2: Cross-Layer</button>
          <button type="button" class="vbtn" id="vis-3">V3: Pure Crystal</button>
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

        <div class="status-strip" id="status-strip">READY (Edgy Lounge Default) · Click ▶ AUTO BAND or play Guitar keys below!</div>
      </div>
    </div>

    <!-- BAY IV: MUSIC THEORY & HIGHER-ORDER MOTIF OPERATORS (ANTI-LOOP COMPOSITIONAL ENGINE!) -->
    <div class="theory-bay">
      <div class="bay-hdr" style="margin-bottom:7px;">
        <span>IV. Music Theory &amp; Higher-Order Motif Operators (Anti-Loop Markov Harmony + Counterpoint)</span>
        <span class="mark" id="theory-readout">HARMONIC GRAPH: MARKOV · MOTIF: DIRECT</span>
      </div>
      <div class="theory-grid">
        <div>
          <div class="sub-lbl" style="margin-top:0;">Higher-Order Motif Transforms (Real-Time Counterpoint)</div>
          <div class="led-row" style="margin-bottom:0;">
            <button type="button" class="vbtn sm" id="mt-invert" title="Melodic Inversion: flips every melodic interval upside-down (iv -> -iv)">↕ Invert</button>
            <button type="button" class="vbtn sm" id="mt-retro" title="Retrograde: plays the recent 8-note motif backwards">⇄ Retrograde</button>
            <button type="button" class="vbtn sm" id="mt-aug" title="Rhythmic Augmentation: stretches phrasing to 2x half-time durations">½ Augment</button>
            <button type="button" class="vbtn sm" id="mt-dim" title="Rhythmic Diminution: compresses phrasing into double-time runs">2× Diminish</button>
            <button type="button" class="vbtn sm" id="mt-seq" title="Melodic Sequence: steps a 4-note cell sequentially across scale degrees (+2/+2/-2)">⛓ Sequence</button>
          </div>
        </div>
        <div>
          <div class="sub-lbl" style="margin-top:0;">Harmonic Theory Operators (Non-Circular Chord Graph)</div>
          <div class="led-row" style="margin-bottom:0;">
            <button type="button" class="vbtn sm" id="ht-251" title="Inject a falling-fifths ii -> V -> I chain">↻ ii–V–I</button>
            <button type="button" class="vbtn sm" id="ht-tritone" title="Tritone Substitution: swaps V7 for smoky bII13">⚡ Tritone Sub</button>
            <button type="button" class="vbtn sm" id="ht-decept" title="Deceptive Cadence: dodges I into dramatic vi or bVI">🎭 Deceptive</button>
            <button type="button" class="vbtn sm" id="ht-borrow" title="Modal Interchange: borrows parallel minor/Lydian chords (iv, bVI, bVII)">♭ Modal Borrow</button>
            <button type="button" class="vbtn sm" id="ht-pedal" title="Pedal Point: locks bass on a hypnotic drone while upper chords move">⚓ Pedal Point</button>
          </div>
        </div>
      </div>
    </div>

    <!-- LOWER DECK: SEPARATE SOLO SYNTH KEYBOARD -->
    <div class="solo-deck">
      <div class="solo-top">
        <div>
          <span style="font-size:11px;font-weight:800;letter-spacing:0.09em;text-transform:uppercase;color:var(--silk);">
            V. Separate Solo Synth Keyboard (Play Live — Steers Band &amp; Triggers B-Nesting!)
          </span>
          <span style="font-size:9.5px;color:var(--dim);margin-left:8px;">Keys A–K / W–P · Space = Start/Stop</span>
        </div>
        <div class="led-row" style="margin:0;">
          <span style="font-size:9.5px;color:var(--brass1);align-self:center;margin-right:3px;">SOLO VOICE:</span>
          <button type="button" class="vbtn lit" id="si-guitar">Guitar</button>
          <button type="button" class="vbtn" id="si-brass">Muted Brass</button>
          <button type="button" class="vbtn" id="si-rhodes">Electric Piano</button>
          <button type="button" class="vbtn" id="si-organ">Pipe Organ</button>
          <button type="button" class="vbtn" id="si-sid">Warm 6581 SID</button>
          <button type="button" class="vbtn" id="si-harp">Harpsichord</button>
          <button type="button" class="vbtn" id="si-bell">Crystal Bell</button>
        </div>
      </div>
      <div class="kbd-wrap">
        <div class="kbd-keys" id="kbdKeys"></div>
      </div>
    </div>

    <div class="vintage-foot">
      <span>MARKINGS: HYPERTONE MK.I · AUTOSEED 3-MER · GRAPH Q={graph_q_str} · A ⊃ B NESTING · LIVE! (88.3°) · SPLINTERED HYPERSPHERES · SHARDS · KANTOROVICH–NOVOZHILOV · NO 8.888=9</span>
      <span><a href="../ribbons_cross_mixes/ribbons_cross_mixes_website.html">Cross-Mix Studio</a></span>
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
// DEFAULT STATE: SMOKY EDGY LOUNGE / BIG-BAND EASY LISTENING (104 BPM!)
// ============================================================================
const ST = {{
  scene: 'lounge',
  genreA: 'jazz',           // 'jazz' | 'rock' | 'metal' | 'classical' | 'arcade' | 'reggae'
  genreB: 'jazz',           // Separate familiar preset for nested Row B!
  vision: 1,
  a: [0.72, 0.55, 0.10, 0.25, 0.45, 0.30],
  b: [0.20, 0.30, 0.15, 0.65, 0.55, 0.40],
  mix: {{ drums: 0.78, bass: 0.82, chords: 0.76, lead: 0.88, reverb: 0.34, tone: 0.72 }},
  nestMode: 'pocket',
  nestDepth: 0.52,
  nestSubdiv: 3,
  hit: 0.68,
  edgy: 0.54,               // Bit edgy easy listening!
  live: 0.68,               // Warm swinging human rubato!
  randomness: 0.32,         // Escapes overly circular chord & motif loops!
  bpm: 104,                 // Smooth lounge swing tempo!
  qaMode: false,            // Odd bar = Question (A), Even bar = Answer (B)
  themeLocked: false,       // Locks captured themeSeed for strong thematic return
  arcMode: 'normal',
  arcBarsLeft: 0,
  transposeSemi: 0,
  chordStep: 0,
  // Real Sampled SoundFont + WebMIDI + Anti-Loop Markov Harmony + Higher-Order Theory Operators!
  useSamples: true,
  sfLoadedCount: 0,
  motifInvert: false,
  motifRetro: false,
  motifAug: false,
  motifDim: false,
  motifSeq: false,
  seqStepShift: 0,
  harmMode: 'markov',       // 'markov' | '251' | 'tritone' | 'deceptive' | 'borrow'
  pedalPoint: false,
  harmState: 'ii',          // Current Markov functional chord state!
  recentPitches: [],        // Anti-repeat sliding window (breaks circular melodic loops!)
  sellout: false,
  jiPure: false,
  inst: {{ drums: true, bass: true, chords: true, lead: true }},
  keySteer: 'both',
  userChord: null,
  userChordBarsLeft: 0,
  userPhrase: [],
  userPhraseCursor: 0,
  userPhraseFresh: 0,
  autoVoiceOverride: 'auto',
  soloInst: 'guitar',       // Real Karplus-Strong Plucked/Singing Guitar by default!
  shard: 'layercake',
  alpha: 0.5,
  guard: true,
  metric: 'riemannian',
  playing: false,
  recording: false,
  barIdx: 0,
  stepIdx: 0,
  lastMidi: 64,
  userMotif: [62, 65, 69, 72, 71, 69],
  ivHist: [],
  locUni: new Int32Array(25),
  locTot: 0,
  locBi: {{}},
  locTri: {{}},
  themeSeed: [],
  emaBpn: 2.58,
}};

function resetCodecHistory() {{
  ST.ivHist = []; ST.locUni = new Int32Array(25); ST.locTot = 0;
  ST.locBi = {{}}; ST.locTri = {{}}; ST.themeSeed = []; ST.emaBpn = 2.58;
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
    const m = ST.locBi[prev1]; p2 = ((m[x] || 0) + 0.8 * p1) / (m._t + 0.8);
  }}
  let p3 = p2;
  if (prev1 >= 0 && prev2 >= 0) {{
    const k = `${{prev2}},${{prev1}}`;
    if (ST.locTri[k]) {{ const m = ST.locTri[k]; p3 = ((m[x] || 0) + 0.8 * p2) / (m._t + 0.8); }}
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
    probs[x] = Math.max(p, 1e-7); sum += probs[x];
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
    ST.locBi[prev1][iv] = (ST.locBi[prev1][iv] || 0) + 1; ST.locBi[prev1]._t++;
  }}
  if (prev1 >= 0 && prev2 >= 0) {{
    const k = `${{prev2}},${{prev1}}`;
    if (!ST.locTri[k]) ST.locTri[k] = {{ _t: 0 }};
    ST.locTri[k][iv] = (ST.locTri[k][iv] || 0) + 1; ST.locTri[k]._t++;
  }}
  ST.ivHist.push(iv);
  if (ST.ivHist.length === 8 && ST.themeSeed.length === 0) ST.themeSeed = ST.ivHist.slice(0, 8);
  if (ST.ivHist.length > 256) ST.ivHist.shift();
  ST.lastMidi = newMidi;
  updateMeters();
}}

// SMOKY EDGY LOUNGE BIG-BAND PROGRESSION (DEFAULT!) + ORGAN HYMN + EDGY + SELLOUT!
// FAMILIAR GENRE STARTING POINTS -> MAP DIRECTLY ONTO THE 6 UNSUPERVISED GRAPH SLIDERS (G1..G6)!
const GENRE_PRESETS = {{
  jazz:      {{ w:[0.72, 0.55, 0.10, 0.25, 0.45, 0.30], bpm:104, voiceA:'guitar', voiceB:'rhodes', label:"Jazz/Lounge" }},
  rock:      {{ w:[0.90, 0.65, 0.35, 0.20, 0.10, 0.05], bpm:118, voiceA:'guitar', voiceB:'guitar', label:"Rock" }},
  metal:     {{ w:[0.15, 0.45, 0.96, 0.15, 0.20, 0.10], bpm:128, voiceA:'guitar', voiceB:'guitar', label:"Metal" }},
  classical: {{ w:[0.05, 0.05, 0.05, 0.15, 0.60, 0.96], bpm:110, voiceA:'organ',  voiceB:'harp',   label:"Classical" }},
  arcade:    {{ w:[0.20, 0.10, 0.15, 0.96, 0.35, 0.15], bpm:124, voiceA:'sid',    voiceB:'sid',    label:"Arcade" }},
  reggae:    {{ w:[0.92, 0.35, 0.05, 0.10, 0.15, 0.05], bpm:86,  voiceA:'rhodes', voiceB:'organ',  label:"Reggae" }},
}};

const PROG_ROCK = [
  {{ name: "Em [Rock]", root: 40, walk: [40, 40, 47, 43], chord: [64, 67, 71, 76] }},
  {{ name: "C [Rock]",  root: 36, walk: [36, 36, 43, 40], chord: [60, 64, 67, 72] }},
  {{ name: "G [Rock]",  root: 43, walk: [43, 43, 38, 43], chord: [62, 67, 71, 74] }},
  {{ name: "D [Rock]",  root: 38, walk: [38, 38, 45, 42], chord: [62, 66, 69, 74] }},
];
const PROG_METAL = [
  {{ name: "E5 [Metal]",  root: 40, walk: [40, 40, 40, 40], chord: [52, 59, 64, 67] }},
  {{ name: "C5 [Metal]",  root: 36, walk: [36, 36, 36, 38], chord: [48, 55, 60, 64] }},
  {{ name: "D5 [Metal]",  root: 38, walk: [38, 38, 38, 40], chord: [50, 57, 62, 66] }},
  {{ name: "B7#9[Metal]", root: 35, walk: [35, 35, 38, 39], chord: [59, 63, 66, 71] }},
];
const PROG_LOUNGE = [
  {{ name: "Dm9",       root: 38, walk: [38, 41, 45, 44], chord: [60, 64, 65, 69] }},
  {{ name: "G13",       root: 43, walk: [43, 47, 45, 41], chord: [59, 64, 65, 69] }},
  {{ name: "Cmaj9",     root: 36, walk: [36, 40, 43, 47], chord: [59, 62, 64, 67] }},
  {{ name: "A7#5",      root: 45, walk: [45, 43, 41, 40], chord: [61, 65, 67, 72] }}, // Smoky noir tension!
  {{ name: "Dm9",       root: 38, walk: [38, 41, 45, 43], chord: [60, 64, 65, 69] }},
  {{ name: "Ab13",      root: 44, walk: [44, 42, 41, 44], chord: [60, 65, 66, 70] }}, // Edgy lounge tritone sub!
  {{ name: "G13b9",     root: 43, walk: [43, 41, 40, 38], chord: [59, 64, 65, 68] }},
  {{ name: "Cmaj9#11",  root: 36, walk: [36, 40, 42, 43], chord: [59, 62, 66, 67] }}, // Shimmering Lydian easy-listening resolve!
];
const PROG_HYMN = [
  {{ name: "C [Organ]",  root: 36, walk: [36, 36, 43, 43], chord: [60, 64, 67, 72] }},
  {{ name: "G [Organ]",  root: 43, walk: [43, 43, 38, 38], chord: [59, 62, 67, 71] }},
  {{ name: "Am [Organ]", root: 45, walk: [45, 45, 40, 40], chord: [60, 64, 69, 72] }},
  {{ name: "Em [Organ]", root: 40, walk: [40, 40, 47, 47], chord: [59, 64, 67, 71] }},
  {{ name: "F [Organ]",  root: 41, walk: [41, 41, 36, 36], chord: [60, 65, 69, 72] }},
  {{ name: "C [Organ]",  root: 36, walk: [36, 36, 43, 43], chord: [60, 64, 67, 72] }},
  {{ name: "Dm [Organ]", root: 38, walk: [38, 38, 45, 45], chord: [62, 65, 69, 74] }},
  {{ name: "G7 [Organ]", root: 43, walk: [43, 43, 38, 41], chord: [59, 62, 65, 67] }},
];
const PROG_BLUES_MINOR = [
  {{ name: "Em7",   root: 40, walk: [40, 43, 45, 47], chord: [62, 64, 67, 71] }},
  {{ name: "Am7",   root: 45, walk: [45, 48, 47, 45], chord: [60, 64, 67, 69] }},
  {{ name: "Em7",   root: 40, walk: [40, 43, 42, 40], chord: [62, 64, 67, 71] }},
  {{ name: "B7#9",  root: 35, walk: [35, 38, 39, 42], chord: [62, 63, 66, 69] }},
];
const PROG_CROSS_LAYER = [
  {{ name: "Em9 [V2]",       root: 40, walk: [40, 43, 47, 46], chord: [64, 67, 71, 74] }},
  {{ name: "Fmaj7#11 [V2]",  root: 41, walk: [41, 45, 47, 46], chord: [65, 69, 71, 76] }},
  {{ name: "Bbmaj7#11 [V2]", root: 46, walk: [46, 44, 42, 40], chord: [70, 74, 76, 81] }},
  {{ name: "C#m7b5 [V2]",    root: 37, walk: [37, 40, 43, 39], chord: [61, 64, 67, 71] }},
];
const PROG_SELLOUT = [
  {{ name: "C [SELL]", root: 36, walk: [36, 48, 36, 48], chord: [60, 64, 67] }},
  {{ name: "G [SELL]", root: 43, walk: [43, 55, 43, 55], chord: [67, 71, 74] }},
  {{ name: "Am[SELL]", root: 45, walk: [45, 57, 45, 57], chord: [69, 72, 76] }},
  {{ name: "F [SELL]", root: 41, walk: [41, 53, 41, 53], chord: [65, 69, 72] }},
];

// ============================================================================
// BUILD PAIRED A (HOST) / B (NESTED) SLIDERS DIRECTLY BELOW EACH OTHER
// ============================================================================
const SL_REFS = {{}};
const pctFmt = v => Math.round(v * 100) + "%";
const abGrid = document.getElementById("abStyleGrid");
GRAPH_POTS.forEach((pot, idx) => {{
  const card = document.createElement("div");
  card.className = "ab-card";
  card.title = `${{pot.pot_id}} (${{pot.name}}) | Top 3-mer: [${{pot.real_top_3mers[0].join(', ')}}]`;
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
  const slA = card.querySelector(`#sl-a${{idx}}`), vlA = card.querySelector(`#vl-a${{idx}}`);
  const slB = card.querySelector(`#sl-b${{idx}}`), vlB = card.querySelector(`#vl-b${{idx}}`);
  const setA = (v, trig) => {{ ST.a[idx] = Math.max(0, Math.min(1, Number(v))); slA.value = ST.a[idx]; vlA.textContent = pctFmt(ST.a[idx]); if (trig) updateMeters(); }};
  const setB = (v, trig) => {{ ST.b[idx] = Math.max(0, Math.min(1, Number(v))); slB.value = ST.b[idx]; vlB.textContent = pctFmt(ST.b[idx]); if (trig) updateMeters(); }};
  slA.addEventListener("input", () => {{ initAudio(); setA(slA.value, true); }});
  slB.addEventListener("input", () => {{ initAudio(); setB(slB.value, true); }});
  SL_REFS["a" + idx] = setA; SL_REFS["b" + idx] = setB;
}});

const slNest = document.getElementById("sl-nestDepth"), vlNest = document.getElementById("val-nestDepth");
function setNestDepth(v, trig) {{ ST.nestDepth = Math.max(0, Math.min(1, Number(v))); slNest.value = ST.nestDepth; vlNest.textContent = pctFmt(ST.nestDepth); if (trig) updateMeters(); }}
slNest.addEventListener("input", () => {{ initAudio(); setNestDepth(slNest.value, true); }});
SL_REFS.nestDepth = setNestDepth;

// Build Standard Mix Console Faders (Drums / Bass / Chords / Lead / Reverb / Tone)
const mixBox = document.getElementById("stdMixer");
[
  ["drums",  "Drums",  ""],
  ["bass",   "Bass",   ""],
  ["chords", "Chords", ""],
  ["lead",   "Lead",   "amber"],
  ["reverb", "Reverb", "cyan"],
  ["tone",   "Tone",   "cyan"],
].forEach(([key, lbl, cls]) => {{
  const c = document.createElement("div"); c.className = "mix-cell";
  c.innerHTML = `<div class="meta-head"><span class="meta-lbl">${{lbl}}</span><div class="pot-val" id="vl-mx-${{key}}">${{pctFmt(ST.mix[key])}}</div></div><input type="range" class="vslider ${{cls}}" id="sl-mx-${{key}}" min="0" max="1" step="0.01" value="${{ST.mix[key]}}" />`;
  mixBox.appendChild(c);
  const sl = c.querySelector(`#sl-mx-${{key}}`), vl = c.querySelector(`#vl-mx-${{key}}`);
  const setM = (v) => {{
    ST.mix[key] = Math.max(0, Math.min(1, Number(v)));
    sl.value = ST.mix[key]; vl.textContent = pctFmt(ST.mix[key]);
    applyMixBuses();
  }};
  sl.addEventListener("input", () => {{ initAudio(); setM(sl.value); }});
  SL_REFS["mx_" + key] = setM;
}});

const metaBox = document.getElementById("metaPots");
function addMetaSlider(id, label, sub, minV, maxV, initV, cls, fmtFn, onChg, tip) {{
  const c = document.createElement("div"); c.className = "meta-card"; if (tip) c.title = tip;
  const stepV = (maxV - minV) <= 2 ? 0.01 : 1;
  c.innerHTML = `<div class="meta-head"><div><span class="meta-lbl">${{label}}</span><span class="meta-sub">${{sub}}</span></div><div class="pot-val" id="vl-${{id}}">${{fmtFn(initV)}}</div></div><input type="range" class="vslider ${{cls}}" id="sl-${{id}}" min="${{minV}}" max="${{maxV}}" step="${{stepV}}" value="${{initV}}" />`;
  metaBox.appendChild(c);
  const sl = c.querySelector(`#sl-${{id}}`), vl = c.querySelector(`#vl-${{id}}`);
  const setV = (v, trig) => {{ const val = Math.max(minV, Math.min(maxV, Number(v))); sl.value = val; vl.textContent = fmtFn(val); if (trig) onChg(val); }};
  sl.addEventListener("input", () => {{ initAudio(); setV(sl.value, true); }});
  SL_REFS[id] = setV;
}}
addMetaSlider("hit",  "Hit Fader",    "λ_hit Hook",         0, 1, ST.hit,        "amber", pctFmt, v => {{ ST.hit = v; updateMeters(); }});
addMetaSlider("edgy", "Edgy Fader",   "Σ⁻¹ Escape",         0, 1, ST.edgy,       "cyan",  v => (v * 2.8).toFixed(1) + "σ", v => {{ ST.edgy = v; updateMeters(); }});
addMetaSlider("live", "LIVE! Fader",  "88.3° Stage/Rubato", 0, 1, ST.live,       "amber", pctFmt, v => {{ ST.live = v; updateMeters(); }});
addMetaSlider("rand", "Random/Escape","Break Circular Loop",0, 1, ST.randomness, "cyan",  pctFmt, v => {{ ST.randomness = v; updateMeters(); }});
addMetaSlider("bpm",  "Tempo",        "BPM Clock",         74, 138, ST.bpm,      "",      v => Math.round(v), v => {{ ST.bpm = Math.round(v); restartBand(); }});

// ============================================================================
// 100% BULLETPROOF WEBAUDIO ENGINE + REAL KARPLUS-STRONG PLUCKED GUITAR!
// ============================================================================
let ctx = null, comp = null, master = null, masterTone = null, revNode = null, revWet = null;
let drumsBus = null, bassBus = null, chordsBus = null, leadBus = null;
let schedTimer = null, nextStepTime = 0.0, mediaDest = null, mediaRec = null, recChunks = [];
const GUITAR_BUF_CACHE = {{}};
const SF_BANKS = {{}};
let sfLoadingStarted = false;
let midiAccess = null, midiOutPort = null;

// --- WEBMIDI OUT (DIRECTLY DRIVES LOGIC / GARAGEBAND / ABLETON / HARDWARE SYNTHS!) ---
function sendMidiNote(channel1to16, midi, vel01, durSec, schedTimeSec) {{
  if (!midiOutPort) return;
  try {{
    const ch = Math.max(0, Math.min(15, channel1to16 - 1));
    const n = Math.max(24, Math.min(108, Math.round(midi)));
    const v = Math.max(1, Math.min(127, Math.round(vel01 * 127)));
    const deltaMs = ctx ? Math.max(0, (schedTimeSec - ctx.currentTime) * 1000.0) : 0;
    const tOn = performance.now() + deltaMs;
    const tOff = tOn + Math.max(45, durSec * 1000.0);
    midiOutPort.send([0x90 | ch, n, v], tOn);
    midiOutPort.send([0x80 | ch, n, 0], tOff);
  }} catch (e) {{}}
}}

async function connectWebMIDI() {{
  if (!navigator.requestMIDIAccess) {{
    setStatus("WebMIDI unavailable in this browser (try Chrome/Edge on macOS)", true);
    return;
  }}
  try {{
    midiAccess = await navigator.requestMIDIAccess();
    const sel = document.getElementById("midi-port");
    sel.innerHTML = '<option value="">MIDI: Off</option>';
    const outs = Array.from(midiAccess.outputs.values());
    outs.forEach(o => {{
      const opt = document.createElement("option");
      opt.value = o.id; opt.textContent = "MIDI: " + o.name;
      sel.appendChild(opt);
    }});
    if (outs.length > 0) {{
      midiOutPort = outs[0]; sel.value = outs[0].id;
      document.getElementById("btn-midi").classList.add("lit-cyan");
      setStatus(`🎹 MIDI OUT CONNECTED -> ${{outs[0].name}} (Ch1 Lead, Ch2 Chords, Ch3 Bass, Ch4 Nest, Ch10 Drums)`);
    }} else {{
      setStatus("WebMIDI ready — no MIDI ports found (enable macOS IAC Driver in Audio MIDI Setup!)", true);
    }}
  }} catch (err) {{
    setStatus("WebMIDI permission error: " + err.message, true);
  }}
}}

// --- ASYNC REAL STUDIO SOUNDFONT LOADER (MUSYNGKITE REAL RECORDED INSTRUMENTS!) ---
function loadStudioSoundFonts() {{
  if (sfLoadingStarted || !ctx || typeof Soundfont === "undefined") return;
  sfLoadingStarted = true;
  const manifest = [
    ["guitar_jazz", "electric_guitar_jazz", leadBus],
    ["guitar_drive","overdriven_guitar",    leadBus],
    ["brass",       "brass_section",        chordsBus],
    ["bass",        "acoustic_bass",        bassBus],
    ["rhodes",      "electric_piano_1",     chordsBus],
    ["organ",       "church_organ",         chordsBus],
    ["harp",        "harpsichord",          leadBus],
    ["bell",        "vibraphone",           leadBus],
  ];
  setStatus("🎻 Loading 8 real studio SoundFont instruments (built-in synth plays meanwhile)...");
  manifest.forEach(([key, gmName, destBus]) => {{
    Soundfont.instrument(ctx, gmName, {{
      soundfont: "MusyngKite",
      destination: destBus,
      gain: 1.35,
    }}).then(inst => {{
      SF_BANKS[key] = inst;
      ST.sfLoadedCount++;
      if (ST.sfLoadedCount === manifest.length) {{
        setStatus("🎻 ALL 8 REAL STUDIO SAMPLED INSTRUMENTS READY (Jazz Guitar, Brass, Upright Bass, Rhodes, Organ, Vibes)!");
      }} else {{
        setStatus(`🎻 Loaded ${{ST.sfLoadedCount}}/${{manifest.length}} real studio instruments (${{gmName}})...`);
      }}
    }}).catch(() => {{}});
  }});
}}

function applyMixBuses() {{
  if (!ctx || !drumsBus) return;
  const t = ctx.currentTime;
  drumsBus.gain.setTargetAtTime(ST.mix.drums * 1.15, t, 0.03);
  bassBus.gain.setTargetAtTime(ST.mix.bass * 1.15, t, 0.03);
  chordsBus.gain.setTargetAtTime(ST.mix.chords * 1.15, t, 0.03);
  leadBus.gain.setTargetAtTime(ST.mix.lead * 1.18, t, 0.03);
  revWet.gain.setTargetAtTime(ST.mix.reverb * 0.85, t, 0.05);
  // Master Tone filter: 0% = warm dark 900 Hz -> 100% = crisp open 14,000 Hz!
  const fc = 900 * Math.pow(15.5, ST.mix.tone);
  masterTone.frequency.setTargetAtTime(fc, t, 0.04);
}}

function midiToHz(m) {{ return 440.0 * Math.pow(2.0, (m - 69.0) / 12.0); }}

function makeHall(ac) {{
  const sr = ac.sampleRate, len = Math.floor(sr * 1.9), b = ac.createBuffer(2, len, sr);
  for (let ch = 0; ch < 2; ch++) {{
    const d = b.getChannelData(ch); let lp = 0;
    for (let i = 0; i < len; i++) {{ lp = 0.78 * lp + 0.22 * (Math.random() * 2 - 1); d[i] = lp * Math.pow(1 - i / len, 2.8); }}
  }}
  return b;
}}

function safePanner(panVal) {{
  if (typeof ctx.createStereoPanner === "function") {{
    const p = ctx.createStereoPanner(); p.pan.value = Math.max(-1, Math.min(1, panVal)); return p;
  }}
  return ctx.createGain();
}}

function initAudio() {{
  try {{
    if (ctx) {{ if (ctx.state === "suspended") ctx.resume(); return true; }}
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) {{ setStatus("WebAudio not supported", true); return false; }}
    ctx = new AC();
    comp = ctx.createDynamicsCompressor(); comp.threshold.value = -10; comp.ratio.value = 3.0;
    masterTone = ctx.createBiquadFilter(); masterTone.type = 'lowpass'; masterTone.frequency.value = 8500; masterTone.Q.value = 0.7;
    master = ctx.createGain(); master.gain.value = 0.90;
    drumsBus = ctx.createGain(); bassBus = ctx.createGain(); chordsBus = ctx.createGain(); leadBus = ctx.createGain();
    [drumsBus, bassBus, chordsBus, leadBus].forEach(b => b.connect(comp));
    revNode = ctx.createConvolver(); revNode.buffer = makeHall(ctx);
    revWet = ctx.createGain(); revWet.gain.value = 0.28;
    revNode.connect(revWet); revWet.connect(comp);
    comp.connect(masterTone); masterTone.connect(master); master.connect(ctx.destination);
    applyMixBuses();
    loadStudioSoundFonts();
    try {{
      if (typeof ctx.createMediaStreamDestination === "function") {{
        mediaDest = ctx.createMediaStreamDestination(); master.connect(mediaDest);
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
  const floorT = ctx.currentTime + 0.005;
  return (startTime !== null && startTime > floorT) ? startTime : floorT;
}}

// REAL KARPLUS-STRONG PLUCKED / SINGING GUITAR BUFFER (100% BufferSource — IMPOSSIBLE TO MUTE!)
function getGuitarBuffer(midi, isOverdrive) {{
  const key = `${{midi}}_${{isOverdrive ? 1 : 0}}`;
  if (GUITAR_BUF_CACHE[key]) return GUITAR_BUF_CACHE[key];
  const sr = ctx.sampleRate;
  const dur = 1.65;
  const len = Math.floor(sr * dur);
  const buf = ctx.createBuffer(1, len, sr);
  const out = buf.getChannelData(0);
  const hz = midiToHz(midi);
  const period = Math.max(8, Math.round(sr / hz));
  const ring = new Float32Array(period);
  // Warm filtered pick-pluck excitation (mix of soft noise + body fundamental!)
  let lp = 0;
  for (let i = 0; i < period; i++) {{
    const rnd = (Math.random() * 2 - 1);
    lp = 0.45 * lp + 0.55 * rnd;
    ring[i] = 0.72 * lp + 0.28 * Math.sin(2 * Math.PI * i / period);
  }}
  const decay = isOverdrive ? 0.9968 : 0.9942;
  let ptr = 0, bodyLp = 0;
  for (let i = 0; i < len; i++) {{
    const s0 = ring[ptr];
    const s1 = ring[(ptr + 1) % period];
    const next = decay * (0.54 * s0 + 0.46 * s1);
    ring[ptr] = next;
    ptr = (ptr + 1) % period;
    // Warm hollowbody resonance + optional silky tube saturation!
    let y = isOverdrive ? Math.tanh(s0 * 3.4) * 0.72 : Math.tanh(s0 * 1.45) * 0.92;
    bodyLp = 0.72 * bodyLp + 0.28 * y;
    const env = Math.min(1.0, i / (sr * 0.004)) * Math.exp(-i / (sr * (isOverdrive ? 1.15 : 0.78)));
    out[i] = (0.65 * y + 0.35 * bodyLp) * env;
  }}
  GUITAR_BUF_CACHE[key] = buf;
  return buf;
}}

// --- DRUMS (LOUNGE SWING BRUSH RIDE + SOFT RIM + KICK!) ---
function hitKick(vel, startTime = null) {{
  const now = safeNow(startTime);
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.type = 'sine';
  o.frequency.setValueAtTime(118, now); o.frequency.exponentialRampToValueAtTime(44, now + 0.11);
  g.gain.setValueAtTime(Math.max(0.01, vel), now); g.gain.exponentialRampToValueAtTime(0.0005, now + 0.22);
  o.connect(g); g.connect(drumsBus); o.start(now); o.stop(now + 0.25);
}}
function hitSnare(vel, isBrush, startTime = null) {{
  const now = safeNow(startTime);
  const dur = isBrush ? 0.11 : 0.16;
  const len = Math.floor(ctx.sampleRate * dur);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * (isBrush ? 0.45 : 0.28)));
  const src = ctx.createBufferSource(); src.buffer = buf;
  const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = isBrush ? 2400 : 1200; f.Q.value = isBrush ? 1.8 : 1.1;
  const g = ctx.createGain(); g.gain.value = Math.max(0.01, vel);
  src.connect(f); f.connect(g); g.connect(drumsBus); g.connect(revNode); src.start(now);
}}
function hitRide(vel, open, startTime = null) {{
  const now = safeNow(startTime);
  const dur = open ? 0.18 : 0.065;
  const len = Math.floor(ctx.sampleRate * dur);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * 0.35));
  const src = ctx.createBufferSource(); src.buffer = buf;
  const f = ctx.createBiquadFilter(); f.type = 'highpass'; f.frequency.value = 5400;
  const g = ctx.createGain(); g.gain.value = Math.max(0.01, vel);
  src.connect(f); f.connect(g); g.connect(drumsBus); g.connect(revNode); src.start(now);
}}

// --- MULTI-INSTRUMENT ENGINE: REAL SAMPLED SOUNDFONTS + INSTANT SYNTH FALLBACK + WEBMIDI OUT! ---
function playSynthVoice(instName, midi, durSec, vel, panVal, bendSemi = 0, startTime = null, bus = null, midiCh = 1) {{
  if (!initAudio()) return;
  const outBus = bus || leadBus;
  const now = safeNow(startTime);
  const dur = Math.max(0.07, durSec);
  const v = Math.max(0.02, vel);

  // Transmit sample-accurate WebMIDI Out if connected!
  sendMidiNote(midiCh, midi, Math.min(1.0, v * 2.2), dur, now);

  // Prefer REAL studio-sampled SoundFont instrument whenever loaded & Samples ON (except V3 Pure Crystal JI & 6581 SID!)
  if (ST.useSamples && !ST.jiPure && instName !== 'sid') {{
    const isDrive = (ST.genreA === 'metal' || ST.genreB === 'metal' || ST.scene === 'shred' || ST.a[2] > 0.65 || ST.b[2] > 0.65);
    const sfKey = (instName === 'guitar') ? (isDrive ? 'guitar_drive' : 'guitar_jazz')
      : (instName === 'piano' ? 'rhodes' : instName);
    const sfInst = SF_BANKS[sfKey];
    if (sfInst) {{
      try {{
        sfInst.play(Math.round(midi), now, {{ duration: dur + 0.18, gain: Math.min(2.2, v * 2.8) }});
        return;
      }} catch (e) {{}}
    }}
  }}

  const hz = midiToHz(midi);
  const pan = safePanner(panVal);
  const amp = ctx.createGain();

  if (instName === 'guitar') {{
    const isDrive = (ST.genreA === 'metal' || ST.genreB === 'metal' || ST.scene === 'shred' || ST.a[2] > 0.65 || ST.b[2] > 0.65);
    const src = ctx.createBufferSource();
    src.buffer = getGuitarBuffer(Math.round(midi), isDrive);
    if (Math.abs(bendSemi) > 0.05) {{
      const startRate = Math.pow(2.0, bendSemi / 12.0);
      src.playbackRate.setValueAtTime(startRate, now);
      src.playbackRate.linearRampToValueAtTime(1.0, now + Math.min(0.14, dur * 0.4));
    }}
    amp.gain.setValueAtTime(v * 1.35, now);
    amp.gain.setValueAtTime(v * 1.25, now + Math.max(0.06, dur * 0.85));
    amp.gain.linearRampToValueAtTime(0.0005, now + dur + 0.35);
    src.connect(amp); amp.connect(pan); pan.connect(outBus); pan.connect(revNode);
    src.start(now);
    src.stop(now + dur + 0.38);
    return;
  }}

  if (instName === 'brass') {{
    const o1 = ctx.createOscillator(), o2 = ctx.createOscillator();
    o1.type = 'sawtooth'; o1.frequency.value = hz;
    o2.type = 'sawtooth'; o2.frequency.value = hz * 1.0045;
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.Q.value = 1.6;
    f.frequency.setValueAtTime(520, now);
    f.frequency.linearRampToValueAtTime(1550 + 600 * ST.edgy, now + Math.min(0.16, dur * 0.45));
    f.frequency.linearRampToValueAtTime(880, now + dur + 0.12);
    amp.gain.setValueAtTime(0.0005, now);
    amp.gain.linearRampToValueAtTime(v * 0.48, now + 0.055);
    amp.gain.setValueAtTime(v * 0.42, now + dur * 0.80);
    amp.gain.linearRampToValueAtTime(0.0005, now + dur + 0.18);
    o1.connect(f); o2.connect(f); f.connect(amp); amp.connect(pan); pan.connect(outBus); pan.connect(revNode);
    o1.start(now); o2.start(now); o1.stop(now + dur + 0.22); o2.stop(now + dur + 0.22);
    return;
  }}

  if (instName === 'rhodes' || instName === 'piano') {{
    const partials = [[1, 0.72, 1.0], [2, 0.22, 0.55], [4, 0.09, 0.20]];
    partials.forEach(([mul, wt, decF]) => {{
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine'; o.frequency.value = hz * mul;
      g.gain.setValueAtTime(0.0005, now);
      g.gain.linearRampToValueAtTime(v * wt * 0.85, now + 0.008);
      g.gain.exponentialRampToValueAtTime(0.0005, now + dur * decF + 0.50);
      o.connect(g); g.connect(pan); o.start(now); o.stop(now + dur * decF + 0.55);
    }});
    pan.connect(outBus); pan.connect(revNode);
    return;
  }}

  if (instName === 'organ') {{
    const bars = [[0.5, 0.30], [1.0, 0.50], [2.0, 0.26], [3.0, 0.14], [4.0, 0.08]];
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 3000;
    amp.gain.setValueAtTime(0.0005, now);
    amp.gain.linearRampToValueAtTime(v * 0.58, now + 0.030);
    amp.gain.setValueAtTime(v * 0.54, now + dur * 0.85);
    amp.gain.linearRampToValueAtTime(0.0005, now + dur + 0.24);
    bars.forEach(([mul, wt]) => {{
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine'; o.frequency.value = hz * mul; g.gain.value = wt;
      o.connect(g); g.connect(f); o.start(now); o.stop(now + dur + 0.28);
    }});
    f.connect(amp); amp.connect(pan); pan.connect(outBus); pan.connect(revNode);
    return;
  }}

  if (instName === 'bell') {{
    [[1, 0.72, 1.0], [2, 0.22, 0.5], [3, 0.07, 0.28]].forEach(([mul, wt, decF]) => {{
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine'; o.frequency.value = hz * mul;
      g.gain.setValueAtTime(0.0005, now); g.gain.linearRampToValueAtTime(v * wt, now + 0.008);
      g.gain.exponentialRampToValueAtTime(0.0005, now + dur * decF + 0.48);
      o.connect(g); g.connect(pan); o.start(now); o.stop(now + dur * decF + 0.52);
    }});
    pan.connect(outBus); pan.connect(revNode);
    return;
  }}

  if (instName === 'harp') {{
    const o = ctx.createOscillator(); o.type = 'sawtooth'; o.frequency.value = hz;
    const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = Math.min(4600, hz * 3.5); f.Q.value = 1.4;
    amp.gain.setValueAtTime(0.0005, now); amp.gain.linearRampToValueAtTime(v * 0.85, now + 0.004);
    amp.gain.exponentialRampToValueAtTime(0.0005, now + dur * 0.85 + 0.18);
    o.connect(f); f.connect(amp); amp.connect(pan); pan.connect(outBus); pan.connect(revNode);
    o.start(now); o.stop(now + dur + 0.22);
    return;
  }}

  const o1 = ctx.createOscillator(), o2 = ctx.createOscillator();
  o1.type = 'square'; o1.frequency.value = hz;
  o2.type = 'triangle'; o2.frequency.value = hz * 1.0025;
  const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 2500 + 1000 * ST.edgy; f.Q.value = 2.0;
  amp.gain.setValueAtTime(0.0005, now); amp.gain.linearRampToValueAtTime(v * 0.58, now + 0.008);
  amp.gain.exponentialRampToValueAtTime(0.0005, now + dur + 0.14);
  o1.connect(f); o2.connect(f); f.connect(amp); amp.connect(pan); pan.connect(outBus); pan.connect(revNode);
  o1.start(now); o2.start(now); o1.stop(now + dur + 0.18); o2.stop(now + dur + 0.18);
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
function chordFromUserMidi(m) {{
  const pc = ((m % 12) + 12) % 12;
  let rb = 36 + pc; if (rb > 47) rb -= 12;
  const bm = 60 + pc;
  const minorPcs = new Set([2, 4, 9, 11, 6]);
  const isMin = minorPcs.has(pc);
  // Edgy Lounge 9th voicing when in lounge mode!
  const chord = (ST.scene === 'lounge')
    ? [bm + (isMin ? 3 : 4), bm + 7, bm + (isMin ? 10 : 11), bm + 14]
    : [bm, bm + (isMin ? 3 : 4), bm + 7, bm + 12];
  return {{
    name: `${{NOTE_NAMES_12[pc]}}${{isMin ? 'm9' : 'maj9'}} [KEYS]`,
    root: rb,
    walk: [rb, rb + (isMin ? 3 : 4), rb + 7, rb + 5],
    chord,
  }};
}}

function transposeChordObj(base, semi) {{
  if (!semi) return base;
  const s = ((semi % 12) + 12) % 12;
  const rb = base.root + s;
  const rootAdj = (rb > 47) ? rb - 12 : rb;
  return {{
    name: `${{base.name}} +${{s}}st`,
    root: rootAdj,
    walk: base.walk.map(n => (n + s > 50 ? n + s - 12 : n + s)),
    chord: base.chord.map(n => (n + s > 78 ? n + s - 12 : n + s)),
  }};
}}

// ============================================================================
// NON-CIRCULAR MUSIC-THEORY MARKOV HARMONIC GRAPH (CURES REPETITIVE LOOPS!)
// ============================================================================
const HARMONIC_STATES = {{
  I:     {{ name:"Cmaj9",    root:36, walk:[36,40,43,47], chord:[59,62,64,67], next:[["vi",0.26],["ii",0.26],["IV",0.20],["bVI",0.14],["V",0.14]] }},
  ii:    {{ name:"Dm9",      root:38, walk:[38,41,45,44], chord:[60,64,65,69], next:[["V",0.48],["bII7",0.24],["iv",0.14],["IV",0.14]] }},
  iii:   {{ name:"Em9",      root:40, walk:[40,43,47,45], chord:[62,64,67,71], next:[["vi",0.42],["IV",0.26],["ii",0.18],["bVI",0.14]] }},
  IV:    {{ name:"Fmaj9#11", root:41, walk:[41,45,48,47], chord:[60,64,67,69], next:[["V",0.32],["ii",0.26],["iv",0.22],["#IVdim",0.20]] }},
  V:     {{ name:"G13",      root:43, walk:[43,47,45,41], chord:[59,64,65,69], next:[["I",0.40],["vi",0.26],["iii",0.18],["bVI",0.16]] }},
  vi:    {{ name:"Am9",      root:45, walk:[45,48,47,43], chord:[60,64,67,71], next:[["ii",0.38],["IV",0.28],["bVII",0.18],["V",0.16]] }},
  bII7:  {{ name:"Db13 [Sub]",root:37,walk:[37,41,44,43], chord:[59,61,65,68], next:[["I",0.58],["vi",0.22],["ii",0.20]] }},
  bVI:   {{ name:"Abmaj9#11",root:44, walk:[44,48,46,43], chord:[60,63,67,70], next:[["bVII",0.42],["V",0.32],["ii",0.26]] }},
  bVII:  {{ name:"Bb13",     root:46, walk:[46,45,43,41], chord:[60,62,65,68], next:[["I",0.46],["V",0.28],["iii",0.26]] }},
  iv:    {{ name:"Fm9 [Bor]",root:41, walk:[41,44,48,46], chord:[60,63,67,68], next:[["I",0.44],["bVII",0.32],["V",0.24]] }},
  "#IVdim":{{ name:"F#m7b5", root:42, walk:[42,45,48,47], chord:[60,64,66,69], next:[["V",0.48],["bII7",0.28],["iv",0.24]] }},
}};

function advanceMarkovHarmony() {{
  const cur = HARMONIC_STATES[ST.harmState] || HARMONIC_STATES.ii;
  if (ST.harmMode === '251') {{
    const map251 = {{ ii:'V', V:'I', I:'vi', vi:'ii', iii:'vi', IV:'ii' }};
    ST.harmState = map251[ST.harmState] || 'ii';
    return;
  }}
  if (ST.harmMode === 'tritone') {{
    const mapT = {{ ii:'bII7', bII7:'I', I:'vi', vi:'ii', V:'bII7' }};
    ST.harmState = mapT[ST.harmState] || 'bII7';
    return;
  }}
  if (ST.harmMode === 'deceptive') {{
    const mapD = {{ ii:'V', V:(Math.random()<0.55?'vi':'bVI'), vi:'IV', bVI:'bVII', bVII:'ii', IV:'V', I:'ii' }};
    ST.harmState = mapD[ST.harmState] || 'V';
    return;
  }}
  if (ST.harmMode === 'borrow') {{
    const pool = ['iv', 'bVI', 'bVII', '#IVdim', 'I', 'ii'];
    ST.harmState = pool[Math.floor(Math.random() * pool.length)];
    return;
  }}
  // Default Markov graph with randomness-weighted flattening (never trapped in a 4-bar circle!)
  const edges = cur.next;
  let sum = 0;
  const ws = edges.map(([_, p]) => {{ const w = Math.pow(p, 1.0 - 0.65 * ST.randomness); sum += w; return w; }});
  let r = Math.random() * sum, acc = 0, pick = edges[0][0];
  for (let i = 0; i < edges.length; i++) {{ acc += ws[i]; if (r <= acc) {{ pick = edges[i][0]; break; }} }}
  // Extra edgy escape jump when Edgy or Randomness is high!
  if ((ST.edgy > 0.68 || ST.randomness > 0.65) && Math.random() < 0.28) {{
    const edgyPool = ['bII7', 'bVI', 'iv', '#IVdim', 'bVII'];
    pick = edgyPool[Math.floor(Math.random() * edgyPool.length)];
  }}
  ST.harmState = pick;
}}

function activeChord(hostProf) {{
  if (ST.sellout) return PROG_SELLOUT[ST.barIdx % 4];
  if (ST.keySteer === 'both' && ST.userChord && ST.userChordBarsLeft > 0) return ST.userChord;
  let rawCh;
  if (ST.vision === 2) {{
    rawCh = PROG_CROSS_LAYER[ST.chordStep % PROG_CROSS_LAYER.length];
  }} else if (ST.genreA === 'jazz' || ST.harmMode !== 'markov' || ST.randomness > 0.28) {{
    // Use the non-circular Music-Theory Markov Harmonic Graph!
    rawCh = HARMONIC_STATES[ST.harmState] || HARMONIC_STATES.ii;
  }} else if (ST.genreA === 'classical') {{
    rawCh = PROG_HYMN[ST.chordStep % PROG_HYMN.length];
  }} else if (ST.genreA === 'metal') {{
    rawCh = PROG_METAL[ST.chordStep % PROG_METAL.length];
  }} else if (ST.genreA === 'rock' || ST.genreA === 'arcade') {{
    rawCh = PROG_ROCK[ST.chordStep % PROG_ROCK.length];
  }} else {{
    rawCh = PROG_BLUES_MINOR[ST.chordStep % PROG_BLUES_MINOR.length];
  }}
  const tr = transposeChordObj(rawCh, ST.transposeSemi);
  if (ST.pedalPoint) {{
    const ped = 36 + ST.transposeSemi;
    return {{ name: tr.name + " [PED]", root: ped, walk: [ped, ped, ped, ped], chord: tr.chord }};
  }}
  return tr;
}}

function mapVoice(v) {{
  if (ST.jiPure) return 'bell';
  if (ST.autoVoiceOverride !== 'auto') return ST.autoVoiceOverride;
  return v;
}}

// ============================================================================
// SAMPLE-ACCURATE LOOKAHEAD SCHEDULER (ZERO setInterval JITTER!)
// ============================================================================
function scheduleStep(schedTime) {{
  if (!ctx || !ST.playing) return;
  const stepSec = (60.0 / ST.bpm) * 0.5;
  const s = ST.stepIdx % 8;

  const effectiveHostVec = (ST.nestMode === 'off')
    ? ST.a.map((av, i) => av * (1.0 - 0.5 * ST.nestDepth) + ST.b[i] * (0.5 * ST.nestDepth))
    : ST.a;
  const gmA = mixProfileFromVec(effectiveHostVec);
  const gmB = mixProfileFromVec(ST.b);
  const ch = activeChord(gmA);

  document.getElementById("chord-readout").textContent = `${{ch.name}} · A:${{ST.genreA.toUpperCase()}}`;
  const liveAmt = ST.sellout ? 0.0 : ST.live;
  const isBurstBar = (ST.barIdx % 4 === 3) || (ST.barIdx % 8 >= 4);
  const arcGain = (ST.arcMode === 'build') ? 1.26 : ((ST.arcMode === 'breathe') ? 0.62 : 1.0);
  const dynSwell = (1.0 + liveAmt * (isBurstBar ? 0.24 : -0.14)) * arcGain;
  const swingOff = (ST.genreA === 'jazz' && s % 2 === 1) ? (stepSec * 0.16) : 0.0;
  const atT = (sc = 1.0) => schedTime + swingOff + Math.random() * 0.016 * liveAmt * sc;

  // 1. DRUMS (Sample-accurate + WebMIDI Ch 10!)
  if (ST.inst.drums && !ST.jiPure) {{
    const dScale = dynSwell;
    if (ST.sellout) {{
      if (s % 2 === 0) {{ hitKick(0.32, atT(0)); sendMidiNote(10, 36, 0.8, 0.1, atT(0)); }}
      if (s === 2 || s === 6) {{ hitSnare(0.26, false, atT(0)); sendMidiNote(10, 38, 0.75, 0.1, atT(0)); }}
      hitRide(0.12, false, atT(0));
    }} else if (ST.genreA === 'jazz') {{
      if (s === 0 || s === 4) {{ const t = atT(0.4); hitKick(0.22 * dScale, t); sendMidiNote(10, 36, 0.55, 0.1, t); }}
      if (s === 2 || s === 6) {{ const t = atT(0.8); hitSnare(0.18 * dScale, true, t); sendMidiNote(10, 38, 0.50, 0.1, t); }}
      if (s === 0 || s === 2 || s === 3 || s === 4 || s === 6 || s === 7) {{
        const t = atT(0.9); hitRide((s % 2 === 0 ? 0.15 : 0.10) * dScale, s === 3 || s === 7, t); sendMidiNote(10, 51, 0.45, 0.1, t);
      }}
    }} else if (ST.genreA === 'reggae') {{
      if (s === 4) {{ const t = atT(0.5); hitKick(0.34 * dScale, t); hitSnare(0.22 * dScale, true, t); sendMidiNote(10, 36, 0.8, 0.1, t); }}
      if (s % 2 === 1) hitRide(0.12 * dScale, false, atT(0.9));
    }} else if (ST.genreA === 'metal') {{
      if (s === 0 || s === 3 || s === 4 || s === 7) {{ const t = atT(0.3); hitKick(0.34 * dScale, t); sendMidiNote(10, 36, 0.85, 0.1, t); }}
      if (s === 2 || s === 6) {{ const t = atT(0.6); hitSnare(0.28 * dScale, false, t); sendMidiNote(10, 38, 0.80, 0.1, t); }}
      hitRide(0.12 * dScale, s === 7, atT(0.7));
    }} else {{
      if (s === 0 || s === 4) {{ const t = atT(0.5); hitKick(0.30 * dScale, t); sendMidiNote(10, 36, 0.75, 0.1, t); }}
      if (s === 2 || s === 6) {{ const t = atT(0.8); hitSnare(0.24 * dScale, false, t); sendMidiNote(10, 38, 0.70, 0.1, t); }}
      hitRide((s % 2 === 1 ? 0.12 : 0.07) * dScale, false, atT(0.9));
    }}
  }}

  // 2. BASS (REAL SAMPLED ACOUSTIC UPRIGHT BASS WHEN LOADED + WEBMIDI CH 3!)
  if (ST.inst.bass) {{
    const playBass = ST.sellout ? true : (ST.genreA === 'metal' ? true : (ST.genreA === 'reggae' ? (s === 0 || s === 3 || s === 5) : (s % 2 === 0)));
    if (playBass) {{
      const now = atT(0.35);
      const bNote = ch.walk[Math.floor(s / 2) % ch.walk.length];
      sendMidiNote(3, bNote, 0.78, stepSec * 1.6, now);
      if (ST.useSamples && !ST.jiPure && SF_BANKS.bass) {{
        try {{ SF_BANKS.bass.play(Math.round(bNote), now, {{ duration: stepSec * 1.75, gain: 1.55 }}); }} catch (e) {{}}
      }} else {{
        const o = ctx.createOscillator(), f = ctx.createBiquadFilter(), g = ctx.createGain();
        o.type = (ST.genreA === 'jazz' || ST.genreA === 'reggae' || ST.jiPure) ? 'triangle' : 'sawtooth';
        o.frequency.value = midiToHz(bNote);
        f.type = 'lowpass'; f.frequency.value = (ST.genreA === 'jazz' || ST.genreA === 'reggae' ? 320 : 540);
        g.gain.setValueAtTime(0.0005, now); g.gain.linearRampToValueAtTime(0.30, now + 0.012);
        g.gain.exponentialRampToValueAtTime(0.0005, now + stepSec * (ST.genreA === 'metal' ? 0.92 : 1.85));
        o.connect(f); f.connect(g); g.connect(bassBus); o.start(now); o.stop(now + stepSec * 1.95);
      }}
    }}
  }}

  // 3. CHORDS / BIG-BAND BRASS / RHODES / ORGAN (WEBMIDI CH 2!)
  if (ST.inst.chords) {{
    if (ST.genreA === 'jazz' && !ST.jiPure) {{
      if (s === 0) {{
        ch.chord.forEach((cn, i) => playSynthVoice('rhodes', cn, stepSec * 3.8, 0.14, -0.35 + i * 0.22, 0, atT(0.4), chordsBus, 2));
        if (ST.barIdx % 2 === 0 || isBurstBar) {{
          ch.chord.slice(0, 3).forEach((cn, i) => playSynthVoice('brass', cn, stepSec * 4.2, 0.11 * dynSwell, 0.28 - i * 0.24, 0, atT(0.5), chordsBus, 2));
        }}
      }} else if (s === 5) {{
        ch.chord.forEach((cn, i) => playSynthVoice('rhodes', cn, stepSec * 1.6, 0.10, -0.30 + i * 0.20, 0, atT(0.7), chordsBus, 2));
      }}
    }} else if (ST.genreA === 'reggae' && !ST.jiPure && (s === 1 || s === 3 || s === 5 || s === 7)) {{
      ch.chord.forEach((cn, i) => playSynthVoice('rhodes', cn, 0.14, 0.14, -0.35 + i * 0.22, 0, atT(0.6), chordsBus, 2));
    }} else if (s === 0 || s === 4) {{
      const cInst = ST.jiPure ? 'bell' : (ST.genreA === 'classical' ? 'organ' : (ST.genreA === 'arcade' ? 'sid' : 'rhodes'));
      ch.chord.forEach((cn, i) => playSynthVoice(cInst, cn, stepSec * 4.0, cInst === 'organ' ? 0.14 : 0.11, -0.35 + i * 0.22, 0, atT(0.4), chordsBus, 2));
    }}
  }}

  // 4. AUTO LEAD (ANTI-LOOP DUAL CODEC + HIGHER-ORDER MOTIF TRANSFORMS + WEBMIDI CH 1!)
  if (ST.inst.lead) {{
    const isAnswerBar = ST.qaMode && (ST.barIdx % 2 === 1);
    const activeLeadProf = isAnswerBar ? gmB : gmA;
    let activeSteps = ST.sellout ? [0, 1, 2, 4, 5, 6]
      : (ST.motifAug || ST.jiPure || ST.arcMode === 'breathe' ? [0, 4]
      : (ST.motifDim || ST.arcMode === 'build' ? [0, 1, 2, 3, 4, 5, 6, 7]
      : (ST.nestMode !== 'off' ? [0, 2, 4, 6] : [0, 2, 3, 5, 6])));
    if (!ST.sellout && ST.randomness > 0.35 && !activeSteps.includes(s) && Math.random() < ST.randomness * 0.35) {{
      activeSteps = activeSteps.concat([s]);
    }}
    const fireProb = ST.sellout ? 1.0 : Math.max(0.45, Math.min(0.98, (ST.arcMode === 'breathe' ? 0.52 : 0.74) + activeLeadProf.density * 0.55 + (ST.arcMode === 'build' || ST.motifDim ? 0.22 : 0)));
    if (activeSteps.includes(s) && Math.random() < fireProb) {{
      let nm = ST.lastMidi;
      let iv = 0;
      const themeProb = ST.themeLocked ? 0.78 : Math.max(0.02, (0.18 + 0.38 * ST.hit - 0.18 * ST.edgy - 0.20 * liveAmt) * (1.0 - 0.85 * ST.randomness));
      if (ST.sellout) {{
        const sellHook = [0, 0, 7, -2, -5, 3, -3, 0];
        nm = (s === 0) ? (ch.chord[0] + 12) : (ST.lastMidi + sellHook[s]);
      }} else if (ST.keySteer !== 'off' && ST.userPhraseFresh > 0 && ST.userPhrase.length >= 2) {{
        iv = ST.userPhrase[ST.userPhraseCursor % ST.userPhrase.length];
        ST.userPhraseCursor++; ST.userPhraseFresh--;
        nm = ST.lastMidi + (ST.motifInvert ? -iv : iv);
      }} else if (ST.motifRetro && ST.ivHist.length >= 6) {{
        // RETROGRADE higher-order transform: read recent motif backwards!
        const revIdx = ST.ivHist.length - 1 - (ST.stepIdx % Math.min(8, ST.ivHist.length));
        iv = -(ST.ivHist[revIdx] - 12);
        nm = ST.lastMidi + (ST.motifInvert ? -iv : iv);
      }} else if (ST.motifSeq && ST.themeSeed.length >= 4) {{
        // MELODIC SEQUENCE higher-order transform: 4-note cell stepping sequentially (+2/+2/-2)!
        iv = ST.themeSeed[s % 4] - 12;
        if (ST.motifInvert) iv = -iv;
        nm = ST.lastMidi + iv + (s === 0 ? ST.seqStepShift : 0);
      }} else if (ST.themeSeed.length >= 6 && (ST.themeLocked || ST.barIdx % 2 === 1) && Math.random() < themeProb) {{
        iv = ST.themeSeed[s % ST.themeSeed.length] - 12;
        nm = ST.lastMidi + (ST.motifInvert ? -iv : iv);
      }} else {{
        const probs = dualCodecDistribution(activeLeadProf.weights, ST.lastMidi);
        const metricBoost = (ST.metric === 'euclidean') ? 0.22 : 0.0;
        const temp = Math.max(0.75, Math.min(2.15, 0.90 + 0.40 * ST.edgy + 0.14 * liveAmt + 0.78 * ST.randomness + metricBoost - 0.18 * ST.hit));
        const effTemp = (ST.shard === 'pwm') ? (temp * 1.15) : ((ST.shard === 'kmer') ? (temp * 0.92) : temp);
        let zSum = 0; const wP = new Float64Array(25);
        for (let x = 0; x < 25; x++) {{
          let px = Math.pow(probs[x], 1.0 / effTemp);
          // ANTI-LOOP PENALTY: downweight pitches that just repeated in the last 3 notes!
          const candM = ST.lastMidi + (x - 12);
          if (!ST.themeLocked && ST.recentPitches.slice(-3).includes(candM)) px *= (0.28 - 0.18 * ST.randomness);
          wP[x] = Math.max(px, 1e-7); zSum += wP[x];
        }}
        let r = Math.random() * zSum, acc = 0, pickX = 12;
        for (let x = 0; x < 25; x++) {{ acc += wP[x]; if (r <= acc) {{ pickX = x; break; }} }}
        iv = pickX - 12;
        if (ST.shard === 'layercake' && ST.randomness < 0.75) iv = Math.max(-7, Math.min(7, iv));
        if (ST.motifInvert) iv = -iv;
        if (ST.qaMode && s >= 4) iv += (isAnswerBar ? -2 : 2);
        nm = ST.lastMidi + iv;
      }}

      if (ST.arcMode === 'build' && ST.arcBarsLeft <= 2 && s === 0) nm += 12;
      const topCeil = Math.round(82 + 4 * liveAmt + (ST.arcMode === 'build' ? 4 : 0));
      while (nm < 57) nm += 12;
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

      ST.recentPitches.push(nm);
      if (ST.recentPitches.length > 10) ST.recentPitches.shift();

      let defaultVoice = (ST.genreA === 'jazz') ? ((ST.barIdx % 4 < 2) ? 'guitar' : 'brass')
        : (GENRE_PRESETS[ST.genreA] ? GENRE_PRESETS[ST.genreA].voiceA : mapVoice(gmA.pickPot.voice));
      if (isAnswerBar) defaultVoice = GENRE_PRESETS[ST.genreB] ? GENRE_PRESETS[ST.genreB].voiceB : 'rhodes';
      const lInst = ST.jiPure ? 'bell' : (ST.autoVoiceOverride !== 'auto' ? ST.autoVoiceOverride : defaultVoice);
      const bend = (lInst === 'guitar' && (s === 0 || s === 4)) ? -1.5 : 0;
      const durMult = ST.motifAug ? 2.4 : (ST.motifDim ? 0.65 : (ST.arcMode === 'breathe' ? 2.1 : (ST.nestMode !== 'off' ? 1.85 : 1.25)));
      const hostDur = stepSec * durMult;
      const panLead = ST.qaMode ? (isAnswerBar ? 0.42 : -0.42) : (s % 2 === 0 ? 0.16 : -0.16);
      const noteT = atT(0.7);
      playSynthVoice(lInst, nm, hostDur, Math.min(0.40, 0.28 * dynSwell), panLead, bend, noteT, leadBus, 1);
      observeNoteAndCompress(nm, activeLeadProf.weights);
      setTimeout(() => flashKey(nm, isAnswerBar ? 'nest' : 'band'), Math.max(0, Math.round((noteT - ctx.currentTime) * 1000)));

      // ROW B NESTED INSIDE ROW A (WEBMIDI CH 4!)
      const effNestDepth = Math.min(1.0, ST.nestDepth * (ST.arcMode === 'build' ? 1.25 : (ST.arcMode === 'breathe' ? 0.45 : 1.0)));
      if (!ST.sellout && ST.nestMode !== 'off' && effNestDepth > 0.04 && gmB.sumW > 0.02) {{
        const isPocket = (s === 2 || s === 6) || (ST.barIdx % 2 === 1 && s >= 4);
        const trig = (ST.nestMode === 'full')
          ? (Math.random() < effNestDepth * 0.96)
          : (isPocket && Math.random() < effNestDepth * 0.90);
        if (trig) scheduleNestedBurstB(nm, hostDur, ch, gmB, ST.nestSubdiv, effNestDepth, noteT);
      }}
    }}
  }}

  ST.stepIdx++;
  if (ST.stepIdx % 8 === 0) {{
    ST.barIdx++;
    advanceMarkovHarmony();
    if (ST.motifSeq) ST.seqStepShift = [2, 2, -2, -2][ST.barIdx % 4];
    if (ST.randomness > 0.20 && Math.random() < ST.randomness * 0.72) {{
      ST.chordStep += (1 + Math.floor(Math.random() * 3));
    }} else {{
      ST.chordStep += 1;
    }}
    if (ST.userChordBarsLeft > 0) ST.userChordBarsLeft--;
    if (ST.arcBarsLeft > 0) {{
      ST.arcBarsLeft--;
      if (ST.arcBarsLeft === 0) {{
        ST.arcMode = 'normal';
        document.getElementById("st-build").classList.remove("lit");
        document.getElementById("st-breathe").classList.remove("lit-cyan");
      }}
    }}
  }}
}}

function schedulerTick() {{
  if (!ctx || !ST.playing) return;
  const stepSec = (60.0 / ST.bpm) * 0.5;
  while (nextStepTime < ctx.currentTime + 0.11) {{
    scheduleStep(nextStepTime);
    nextStepTime += stepSec;
  }}
}}

function scheduleNestedBurstB(hostMidi, hostDurSec, ch, gmB, subdiv, depth, anchorTime = null) {{
  if (!initAudio()) return;
  const subSec = Math.max(0.075, hostDurSec / subdiv);
  const baseT = (anchorTime !== null ? anchorTime : ctx.currentTime) + 0.004;
  const gVoice = ST.jiPure ? 'bell' : (GENRE_PRESETS[ST.genreB] ? GENRE_PRESETS[ST.genreB].voiceB : mapVoice(gmB.pickPot.voice));

  let curM = hostMidi, prev1 = 12, prev2 = 12;
  for (let k = 1; k < subdiv; k++) {{
    let sum = 0; const pArr = new Float64Array(25);
    for (let x = 0; x < 25; x++) {{
      const iv = x - 12;
      if (Math.abs(iv) > 7 || iv === 0) {{ pArr[x] = 1e-5; continue; }}
      const cand = curM + iv;
      if (cand < 55 || cand > 86) {{ pArr[x] = 1e-6; continue; }}
      let pMix = 0;
      for (let j = 0; j < gmB.weights.length; j++) if (gmB.weights[j] > 0.01) pMix += gmB.weights[j] * tableProb(CODEC.pots[j], x, prev1, prev2);
      pArr[x] = Math.max(pMix, 1e-6); sum += pArr[x];
    }}
    let r = Math.random() * sum, acc = 0, pickX = 14;
    for (let x = 0; x < 25; x++) {{ acc += pArr[x]; if (r <= acc) {{ pickX = x; break; }} }}
    let iv = pickX - 12;
    if (ST.motifInvert) iv = -iv;
    let nextM = curM + iv;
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
    if (k === subdiv - 1 && Math.abs(nextM - hostMidi) > 9) nextM = hostMidi + Math.sign(nextM - hostMidi) * 5;
    prev2 = prev1; prev1 = Math.max(-12, Math.min(12, nextM - curM)) + 12; curM = nextM;

    const vel = (0.18 + 0.14 * depth) * (1.0 - 0.08 * k);
    const startT = baseT + k * subSec;
    playSynthVoice(gVoice, curM, subSec * 1.15, vel, (k % 2 === 1 ? -0.34 : 0.34), 0, startT, leadBus, 4);
    setTimeout(() => flashKey(curM, 'nest'), Math.max(0, Math.round((startT - ctx.currentTime) * 1000)));
    observeNoteAndCompress(curM, gmB.weights);
  }}
}}

function restartBand() {{
  if (schedTimer) {{ clearInterval(schedTimer); schedTimer = null; }}
  if (ST.playing && ctx) {{
    nextStepTime = ctx.currentTime + 0.03;
    schedTimer = setInterval(schedulerTick, 25);
  }}
}}

function reseedTrajectory() {{
  if (!initAudio()) return;
  resetCodecHistory();
  ST.userPhrase = [];
  ST.userPhraseFresh = 0;
  ST.userChordBarsLeft = 0;
  const ch = activeChord(mixProfileFromVec(ST.a));
  const pickTone = ch.chord[Math.floor(Math.random() * ch.chord.length)];
  ST.lastMidi = pickTone + (Math.random() < 0.45 ? 12 : 0);
  ST.barIdx = (ST.barIdx + 1 + Math.floor(Math.random() * 3)) % 8;
  ST.stepIdx = 0;
  // Seed a fresh 2-interval kick so the next bar launches in a brand-new melodic direction!
  const seedJump = [2, -2, 3, -3, 5, -5, 7, -4][Math.floor(Math.random() * 8)];
  ST.ivHist.push(seedJump + 12);
  playSynthVoice(ST.soloInst, ST.lastMidi, 0.35, 0.28, 0.0, 0);
  flashKey(ST.lastMidi, 'solo');
  setStatus(`↻ RESEEDED -> New Autoseed anchor ${{NAMES[ST.lastMidi % 12]}}${{Math.floor(ST.lastMidi/12)-1}} (fresh motif trajectory!)`);
  updateMeters();
}}

function setVision(vNum) {{
  if (!initAudio()) return;
  if (ST.sellout) toggleSellout();
  ST.vision = vNum;
  [1, 2, 3].forEach(n => document.getElementById("vis-" + n).classList.toggle("lit-cyan", n === vNum));
  if (vNum === 1) {{
    // Vision 1: Sober-Edgy (sparse borrowed chord, CoF ~2.4, warm lounge/guitar balance)
    ST.jiPure = false;
    document.getElementById("am-btn").classList.remove("lit-green");
    SL_REFS.edgy(0.54, true); SL_REFS.hit(0.70, true);
    setStatus("VISION 1 (SOBER-EDGY): Sparse borrowed chord · CoF ~2.4 · Σ⁻¹ balanced");
  }} else if (vNum === 2) {{
    // Vision 2: Cross-Layer Split (alien extended harmony + singable leaping upper hook!)
    ST.jiPure = false;
    document.getElementById("am-btn").classList.remove("lit-green");
    SL_REFS.edgy(0.86, true); SL_REFS.hit(0.78, true);
    setStatus("VISION 2 (CROSS-LAYER SPLIT): Alien #11/m7b5 harmony + singable leaping hook!");
  }} else {{
    // Vision 3: Pure Crystal (zero-noise Just-Intonation integer harmonics!)
    ST.jiPure = true;
    document.getElementById("am-btn").classList.add("lit-green");
    SL_REFS.edgy(0.45, true); SL_REFS.hit(0.72, true);
    setStatus("VISION 3 (PURE CRYSTAL): Zero-noise Just-Intonation harmonics & space!");
  }}
  updateMeters();
}}

function toggleBand() {{
  if (!initAudio()) return;
  ST.playing = !ST.playing;
  const b = document.getElementById("btn-play");
  b.innerHTML = `<span class="led-lamp"></span>${{ST.playing ? '■ AUTO BAND: ON' : '▶ AUTO BAND: OFF'}}`;
  b.classList.toggle("lit-green", ST.playing);
  setStatus(ST.playing ? `PLAYING [${{ST.genreA.toUpperCase()}} ⊃ ${{ST.genreB.toUpperCase()}}] · BPM ${{ST.bpm}} · Lookahead Clock + Anti-Loop Markov!` : "STOPPED · Click ▶ AUTO BAND or play Guitar keys below");
  restartBand();
  if (ST.playing) schedulerTick();
}}

function toggleSellout() {{
  if (!initAudio()) return;
  ST.sellout = !ST.sellout;
  const b = document.getElementById("btn-sellout");
  b.classList.toggle("engaged", ST.sellout);
  b.textContent = ST.sellout ? "⏏ SELLOUT ENGAGED!" : "⏏ TOTAL SELLOUT";
  if (ST.sellout && !ST.playing) toggleBand();
  setStatus(ST.sellout ? "⏏ TOTAL SELLOUT ENGAGED · Rank-1 Collapse (~1.0 b/note)!" : "SELLOUT DISENGAGED");
  updateMeters();
}}

function toggleInst(k) {{
  initAudio();
  ST.inst[k] = !ST.inst[k];
  const b = document.getElementById("inst-" + k);
  if (k === 'lead') {{
    b.innerHTML = `<span class="led-lamp"></span>${{ST.inst.lead ? 'Lead: FULL AUTO' : 'Lead: LEAVE FOR KEYS'}}`;
    b.classList.toggle("lit-green", ST.inst.lead); b.classList.toggle("lit", !ST.inst.lead);
  }} else {{ b.classList.toggle("lit", ST.inst[k]); }}
  setStatus(`${{k.toUpperCase()}}: ${{ST.inst[k] ? 'ON' : 'MUTED'}}`);
}}

function setKeySteer(mode) {{
  initAudio(); ST.keySteer = mode;
  ['off','motif','both'].forEach(k => document.getElementById("ks-" + k).classList.toggle("lit-cyan", k === mode));
  if (mode === 'off') {{ ST.userChordBarsLeft = 0; ST.userPhraseFresh = 0; }}
  setStatus("KEY STEERING: " + mode.toUpperCase());
}}

function setAutoVoice(v) {{
  initAudio(); ST.autoVoiceOverride = v;
  ['auto','guitar','brass','organ'].forEach(k => document.getElementById("av-" + k).classList.toggle("lit", k === v));
  setStatus("AUTO-LEAD VOICE: " + v.toUpperCase());
}}

function setSoloInst(name) {{
  initAudio(); ST.soloInst = name;
  ['guitar','brass','rhodes','organ','sid','harp','bell'].forEach(k => document.getElementById("si-" + k).classList.toggle("lit", k === name));
  playSynthVoice(name, 64, 0.50, 0.36, 0.0, name === 'guitar' ? -1.5 : 0);
  setStatus("SOLO VOICE: " + name.toUpperCase() + " (preview played — press keys A–K!)");
}}

function setNestMode(mode) {{ initAudio(); ST.nestMode = mode; ['off','pocket','full'].forEach(k => document.getElementById("nm-" + k).classList.toggle("lit-cyan", k === mode)); updateMeters(); }}
function setNestSubdiv(sd) {{ initAudio(); ST.nestSubdiv = sd; [2, 3, 4].forEach(v => document.getElementById("ns-" + v).classList.toggle("lit-cyan", v === sd)); updateMeters(); }}
function setShard(sh) {{ initAudio(); ST.shard = sh; ['kmer','pwm','lc'].forEach((k, i) => document.getElementById("sh-" + k).classList.toggle("lit", ['kmer','pwm','layercake'][i] === sh)); }}
function setAlpha(a) {{ initAudio(); ST.alpha = a; [0, 0.5, 1].forEach((v, i) => document.getElementById("rp-" + i).classList.toggle("lit", v === a)); updateMeters(); }}
function toggleGuard() {{ initAudio(); ST.guard = !ST.guard; const b = document.getElementById("ng-btn"); b.textContent = ST.guard ? "Guard ON" : "Guard OFF"; b.classList.toggle("lit-green", ST.guard); updateMeters(); }}
function toggleMetric() {{ initAudio(); ST.metric = (ST.metric === 'riemannian') ? 'euclidean' : 'riemannian'; const b = document.getElementById("mt-btn"); b.textContent = (ST.metric === 'riemannian') ? "Σ⁻¹" : "EUC"; b.classList.toggle("lit", ST.metric === 'riemannian'); }}
function togglePureJI() {{ initAudio(); ST.jiPure = !ST.jiPure; document.getElementById("am-btn").classList.toggle("lit-green", ST.jiPure); updateMeters(); }}

function setGenreA(gName) {{
  if (!initAudio()) return;
  ST.genreA = gName;
  const gp = GENRE_PRESETS[gName];
  ['jazz','rock','metal','classical','arcade','reggae'].forEach(k => document.getElementById("pa-" + k).classList.toggle("lit", k === gName));
  gp.w.forEach((v, i) => SL_REFS["a" + i](v, false));
  SL_REFS.bpm(gp.bpm, false); ST.bpm = gp.bpm;
  if (ST.playing) restartBand();
  setStatus(`ROW A (HOST) -> ${{gp.label.toUpperCase()}} (${{gp.bpm}} BPM) · Nested B stays ${{GENRE_PRESETS[ST.genreB].label.toUpperCase()}}!`);
  updateMeters();
}}

function setGenreB(gName) {{
  if (!initAudio()) return;
  ST.genreB = gName;
  const gp = GENRE_PRESETS[gName];
  ['jazz','rock','metal','classical','arcade','reggae'].forEach(k => document.getElementById("pb-" + k).classList.toggle("lit-cyan", k === gName));
  gp.w.forEach((v, i) => SL_REFS["b" + i](v, false));
  if (ST.nestMode === 'off') setNestMode('pocket');
  setStatus(`ROW B (NESTED) -> ${{gp.label.toUpperCase()}} inside Host ${{GENRE_PRESETS[ST.genreA].label.toUpperCase()}}!`);
  updateMeters();
}}

function loadScene(name) {{
  if (!initAudio()) return;
  if (ST.sellout) toggleSellout();
  ST.scene = name;
  ['lounge','organ','shred','crystal'].forEach(k => document.getElementById("sc-" + k).classList.toggle("lit-cyan", k === name));
  const S = {{
    lounge:  {{ gA:'jazz',      gB:'jazz',      nestMode:'pocket', nestDepth:0.52, nestSubdiv:3, hit:0.68, edgy:0.54, live:0.68, bpm:104, ji:false, autoV:'auto',   solo:'guitar', msg:"EX.1 EDGY LOUNGE: Big-Band Brass, Rhodes, Walking Bass & Hollowbody Guitar!" }},
    organ:   {{ gA:'classical', gB:'rock',      nestMode:'full',   nestDepth:0.82, nestSubdiv:3, hit:0.78, edgy:0.44, live:0.78, bpm:114, ji:false, autoV:'auto',   solo:'rhodes', msg:"EX.2 ORGAN ⊃ BOOGIE: Classical Pipe Organ Host (A) ⊃ Rock Triplet Runs (B)!" }},
    shred:   {{ gA:'rock',      gB:'metal',     nestMode:'pocket', nestDepth:0.80, nestSubdiv:4, hit:0.74, edgy:0.48, live:0.84, bpm:92,  ji:false, autoV:'guitar', solo:'guitar', msg:"EX.3 GUITAR ⊃ RUN: Rock Guitar Host (A) ⊃ Metal 32nd Runs (B)!" }},
    crystal: {{ gA:'classical', gB:'classical', nestMode:'pocket', nestDepth:0.55, nestSubdiv:3, hit:0.72, edgy:0.40, live:0.25, bpm:92,  ji:true,  autoV:'auto',   solo:'bell',   msg:"EX.4 PURE CRYSTAL: Zero-Noise Just-Intonation Cathedral Mode!" }},
  }}[name];
  setGenreA(S.gA); setGenreB(S.gB);
  SL_REFS.nestDepth(S.nestDepth, false);
  SL_REFS.hit(S.hit, false); SL_REFS.edgy(S.edgy, false); SL_REFS.live(S.live, false); SL_REFS.bpm(S.bpm, false);
  ST.hit = S.hit; ST.edgy = S.edgy; ST.live = S.live; ST.bpm = S.bpm;
  if (ST.jiPure !== S.ji) togglePureJI();
  setAutoVoice(S.autoV); setNestMode(S.nestMode); setNestSubdiv(S.nestSubdiv);
  ST.soloInst = S.solo;
  ['guitar','brass','rhodes','organ','sid','harp','bell'].forEach(k => document.getElementById("si-" + k).classList.toggle("lit", k === S.solo));
  resetCodecHistory();
  if (!ST.playing) toggleBand(); else restartBand();
  setStatus(S.msg); updateMeters();
}}

function toggleRecord() {{
  if (!initAudio()) return;
  if (!mediaDest || typeof MediaRecorder === "undefined") {{ setStatus("TAPE REC unavailable in this browser", true); return; }}
  const b = document.getElementById("btn-rec");
  if (!ST.recording) {{
    recChunks = []; mediaRec = new MediaRecorder(mediaDest.stream);
    mediaRec.ondataavailable = e => {{ if (e.data.size > 0) recChunks.push(e.data); }};
    mediaRec.onstop = () => {{ const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(recChunks, {{ type: 'audio/webm' }})); a.download = 'hypertone_mki_tape.webm'; a.click(); }};
    mediaRec.start(); ST.recording = true; b.textContent = "■ SAVE TAPE"; b.classList.add("lit");
  }} else {{ mediaRec.stop(); ST.recording = false; b.textContent = "● TAPE REC"; b.classList.remove("lit"); }}
}}

function toggleQA() {{
  initAudio();
  ST.qaMode = !ST.qaMode;
  document.getElementById("st-qa").classList.toggle("lit-cyan", ST.qaMode);
  setStatus(ST.qaMode ? "Q ↔ A CALL & RESPONSE ON: Odd bars = Question (Row A, Left) · Even bars = Answer (Row B, Right)!" : "Q ↔ A OFF");
}}
function toggleThemeLock() {{
  initAudio();
  ST.themeLocked = !ST.themeLocked;
  if (ST.themeLocked && ST.ivHist.length >= 6) ST.themeSeed = ST.ivHist.slice(-8);
  const b = document.getElementById("st-theme");
  b.classList.toggle("lit", ST.themeLocked);
  b.textContent = ST.themeLocked ? "★ Theme Locked" : "★ Lock Theme";
  setStatus(ST.themeLocked ? `★ THEME LOCKED (${{ST.themeSeed.length}}-step motif anchored!)` : "THEME UNLOCKED (free Autoseed evolution)");
}}
function triggerBuild() {{
  initAudio();
  ST.arcMode = 'build'; ST.arcBarsLeft = 4;
  document.getElementById("st-build").classList.add("lit");
  document.getElementById("st-breathe").classList.remove("lit-cyan");
  setStatus("↗ 4-BAR BUILD CLIMAX: Lifting energy, brass swell, density & upper register!");
}}
function triggerBreathe() {{
  initAudio();
  ST.arcMode = 'breathe'; ST.arcBarsLeft = 4;
  document.getElementById("st-breathe").classList.add("lit-cyan");
  document.getElementById("st-build").classList.remove("lit");
  setStatus("↘ 4-BAR BREATHE BREAKDOWN: Sparse phrasing & open hall space!");
}}
function triggerModulate() {{
  initAudio();
  const jumps = [2, 3, 5, 7];
  const j = jumps[Math.floor(Math.random() * jumps.length)];
  ST.transposeSemi = (ST.transposeSemi + j) % 12;
  ST.chordStep += 1;
  setStatus(`⟳ MODULATED +${{j}} semitones -> New key center (+${{ST.transposeSemi}}st from base)!`);
}}

function updateTheoryReadout() {{
  const el = document.getElementById("theory-readout");
  if (!el) return;
  const mTags = [];
  if (ST.motifInvert) mTags.push("INVERT");
  if (ST.motifRetro) mTags.push("RETRO");
  if (ST.motifAug) mTags.push("AUG 1/2");
  if (ST.motifDim) mTags.push("DIM 2x");
  if (ST.motifSeq) mTags.push("SEQ");
  const hTag = ST.harmMode.toUpperCase() + (ST.pedalPoint ? "+PEDAL" : "");
  el.textContent = `HARMONY: ${{hTag}} · MOTIF: ${{mTags.length ? mTags.join("+") : "DIRECT"}}`;
}}

function setHarmMode(m) {{
  initAudio();
  ST.harmMode = (ST.harmMode === m) ? 'markov' : m;
  [['251','ht-251'],['tritone','ht-tritone'],['deceptive','ht-decept'],['borrow','ht-borrow']].forEach(([k, id]) => {{
    document.getElementById(id).classList.toggle("lit-cyan", ST.harmMode === k);
  }});
  advanceMarkovHarmony();
  updateTheoryReadout();
  setStatus("HARMONIC GRAMMAR: " + ST.harmMode.toUpperCase());
}}

document.getElementById("btn-sf").addEventListener("click", () => {{
  initAudio();
  ST.useSamples = !ST.useSamples;
  const b = document.getElementById("btn-sf");
  b.textContent = ST.useSamples ? "🎻 SAMPLES: ON" : "🎛 SYNTH ONLY";
  b.classList.toggle("lit-green", ST.useSamples);
  if (ST.useSamples) loadStudioSoundFonts();
  setStatus(ST.useSamples ? "ENGINE: REAL STUDIO SOUNDFONT SAMPLES" : "ENGINE: BUILT-IN KARPLUS-STRONG & ANALOG SYNTH");
}});
document.getElementById("btn-midi").addEventListener("click", connectWebMIDI);
document.getElementById("midi-port").addEventListener("change", e => {{
  if (!midiAccess) return;
  midiOutPort = e.target.value ? midiAccess.outputs.get(e.target.value) : null;
  document.getElementById("btn-midi").classList.toggle("lit-cyan", !!midiOutPort);
  setStatus(midiOutPort ? `🎹 MIDI OUT -> ${{midiOutPort.name}}` : "MIDI OUT: OFF");
}});

// Wire all 10 Music Theory & Higher-Order Motif buttons!
document.getElementById("mt-invert").addEventListener("click", () => {{ initAudio(); ST.motifInvert = !ST.motifInvert; document.getElementById("mt-invert").classList.toggle("lit", ST.motifInvert); updateTheoryReadout(); setStatus("MOTIF INVERSION (iv -> -iv): " + (ST.motifInvert ? "ON" : "OFF")); }});
document.getElementById("mt-retro").addEventListener("click", () => {{ initAudio(); ST.motifRetro = !ST.motifRetro; document.getElementById("mt-retro").classList.toggle("lit", ST.motifRetro); updateTheoryReadout(); setStatus("MOTIF RETROGRADE (backwards): " + (ST.motifRetro ? "ON" : "OFF")); }});
document.getElementById("mt-aug").addEventListener("click", () => {{ initAudio(); ST.motifAug = !ST.motifAug; if (ST.motifAug) {{ ST.motifDim = false; document.getElementById("mt-dim").classList.remove("lit"); }} document.getElementById("mt-aug").classList.toggle("lit", ST.motifAug); updateTheoryReadout(); setStatus("RHYTHMIC AUGMENTATION (1/2 time): " + (ST.motifAug ? "ON" : "OFF")); }});
document.getElementById("mt-dim").addEventListener("click", () => {{ initAudio(); ST.motifDim = !ST.motifDim; if (ST.motifDim) {{ ST.motifAug = false; document.getElementById("mt-aug").classList.remove("lit"); }} document.getElementById("mt-dim").classList.toggle("lit", ST.motifDim); updateTheoryReadout(); setStatus("RHYTHMIC DIMINUTION (2x double-time): " + (ST.motifDim ? "ON" : "OFF")); }});
document.getElementById("mt-seq").addEventListener("click", () => {{ initAudio(); ST.motifSeq = !ST.motifSeq; document.getElementById("mt-seq").classList.toggle("lit", ST.motifSeq); updateTheoryReadout(); setStatus("MELODIC SEQUENCE (+2/+2/-2 cell steps): " + (ST.motifSeq ? "ON" : "OFF")); }});
document.getElementById("ht-251").addEventListener("click", () => setHarmMode('251'));
document.getElementById("ht-tritone").addEventListener("click", () => setHarmMode('tritone'));
document.getElementById("ht-decept").addEventListener("click", () => setHarmMode('deceptive'));
document.getElementById("ht-borrow").addEventListener("click", () => setHarmMode('borrow'));
document.getElementById("ht-pedal").addEventListener("click", () => {{ initAudio(); ST.pedalPoint = !ST.pedalPoint; document.getElementById("ht-pedal").classList.toggle("lit-cyan", ST.pedalPoint); updateTheoryReadout(); setStatus("PEDAL POINT BASS DRONE: " + (ST.pedalPoint ? "ON" : "OFF")); }});

document.getElementById("st-qa").addEventListener("click", toggleQA);
document.getElementById("st-theme").addEventListener("click", toggleThemeLock);
document.getElementById("st-build").addEventListener("click", triggerBuild);
document.getElementById("st-breathe").addEventListener("click", triggerBreathe);
document.getElementById("st-mod").addEventListener("click", triggerModulate);

document.getElementById("btn-play").addEventListener("click", toggleBand);
document.getElementById("btn-reseed").addEventListener("click", reseedTrajectory);
document.getElementById("btn-sellout").addEventListener("click", toggleSellout);
document.getElementById("btn-rec").addEventListener("click", toggleRecord);
[1, 2, 3].forEach(n => document.getElementById("vis-" + n).addEventListener("click", () => setVision(n)));
['jazz','rock','metal','classical','arcade','reggae'].forEach(g => {{
  document.getElementById("pa-" + g).addEventListener("click", () => setGenreA(g));
  document.getElementById("pb-" + g).addEventListener("click", () => setGenreB(g));
}});
['lounge','organ','shred','crystal'].forEach(k => document.getElementById("sc-" + k).addEventListener("click", () => loadScene(k)));
['drums','bass','chords','lead'].forEach(k => document.getElementById("inst-" + k).addEventListener("click", () => toggleInst(k)));
['off','motif','both'].forEach(k => document.getElementById("ks-" + k).addEventListener("click", () => setKeySteer(k)));
['auto','guitar','brass','organ'].forEach(k => document.getElementById("av-" + k).addEventListener("click", () => setAutoVoice(k)));
['guitar','brass','rhodes','organ','sid','harp','bell'].forEach(k => document.getElementById("si-" + k).addEventListener("click", () => setSoloInst(k)));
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
document.getElementById("am-btn").addEventListener("click", togglePureJI);

function setNeedle(id, norm01) {{
  const deg = -48 + Math.max(0, Math.min(1, norm01)) * 96;
  document.getElementById(id).style.transform = `translateX(-50%) rotate(${{deg.toFixed(1)}}deg)`;
}}

function updateMeters() {{
  const gmA = mixProfileFromVec(ST.a), gmB = mixProfileFromVec(ST.b);
  const nr = document.getElementById("nest-readout");
  if (nr) nr.textContent = (ST.nestMode === 'off') ? `FLAT: A:${{gmA.domPot.pot_id}} + B:${{gmB.domPot.pot_id}}` : `A:${{gmA.domPot.pot_id}} ⊃ B:${{gmB.domPot.pot_id}} [×${{ST.nestSubdiv}}]`;
  let ent = 0; gmA.weights.forEach(p => {{ if (p > 1e-4) ent -= p * Math.log2(p); }});
  const mixRich = ent / Math.log2(GRAPH_POTS.length);
  const nestBonus = (ST.nestMode === 'off') ? 0 : (ST.nestMode === 'full' ? 0.45 : 0.25) * ST.nestDepth;
  const dEff = ST.sellout ? 1.02 : Math.min(3.9, Math.max(1.2, 1.75 + 0.80 * mixRich + nestBonus + 0.55 * ST.edgy + 0.25 * ST.live - 0.22 * ST.hit));
  const pHit = ST.sellout ? 0.99 : Math.min(0.98, Math.max(0.10, 0.24 + 0.68 * ST.hit - (ST.guard ? 0 : 0.28) - (ST.edgy > 0.75 ? 0.14 : 0)));
  document.getElementById("vu-deff").textContent = dEff.toFixed(2) + "D";
  document.getElementById("vu-phit").textContent = pHit.toFixed(2);
  document.getElementById("vu-bpn").textContent = ST.emaBpn.toFixed(2) + "b";
  setNeedle("ndl-deff", (dEff - 0.8) / 3.0); setNeedle("ndl-phit", pHit); setNeedle("ndl-bpn", (ST.emaBpn - 0.8) / 4.2);
}}

// ============================================================================
// SEPARATE 25-KEY SOLO SYNTH KEYBOARD (PLAYS REAL KARPLUS-STRONG GUITAR!)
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
  const bend = (ST.soloInst === 'guitar') ? -1.0 : 0;
  const hostDur = (60.0 / ST.bpm) * 1.15;
  playSynthVoice(ST.soloInst, m, hostDur, 0.42, 0.0, bend);

  const prevUserM = ST.userMotif.length > 0 ? ST.userMotif[ST.userMotif.length - 1] : m;
  ST.userMotif.push(m); if (ST.userMotif.length > 16) ST.userMotif.shift();
  const gmA = mixProfileFromVec(ST.a), gmB = mixProfileFromVec(ST.b);

  if (ST.keySteer !== 'off') {{
    const uIv = Math.max(-7, Math.min(7, m - prevUserM));
    ST.userPhrase.push(uIv); if (ST.userPhrase.length > 8) ST.userPhrase.shift();
    ST.userPhraseCursor = 0; ST.userPhraseFresh = 12; ST.lastMidi = m;
    if (ST.keySteer === 'both') {{
      ST.userChord = chordFromUserMidi(m);
      ST.userChordBarsLeft = 2;
      document.getElementById("chord-readout").textContent = `${{ST.userChord.name}} · STEERED`;
      setStatus(`KEYS STEERING -> ${{ST.userChord.name}} + Developing your ${{ST.userPhrase.length}}-note motif!`);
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
print(f"BUILT HYPERTONE MK.I v3 (KARPLUS-STRONG GUITAR + EDGY LOUNGE + ZERO NAMES) ({len(HTML):,} bytes) -> {HTML_PATH}", flush=True)
