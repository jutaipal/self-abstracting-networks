#!/usr/bin/env python3
"""
Builds the Compact Walnut-Chassis Playable WebAudio Instrument:
  `METAMOOG — Compact Self-Abstraction Synthesizer`
  (The "Minimoog" compression of the RCA-sized Autoseed + Kantorovich–Novozhilov engine!)

Features:
  - Authentic 3-oscillator detuned Moog-style voice + cascaded 24 dB/oct resonant ladder filter
    with soft-clipping analog drive + dedicated Filter Contour & Loudness Contour ADSR!
  - Left-hand Meta Wheels: Pareto Compression Wheel & Riemannian Σ⁻¹ Visionary Escape Wheel!
  - Kantorovich 3-Source Mixer: SRC 1 (Your Live Motif), SRC 2 (247-Song Atlas α), SRC 3 (Visionary Tangent)!
  - Novozhilov Shadow-Price Filter: Circle-of-Fifths Tonal Gravity, Shadow Guard Resonance,
    Scope Switch (L1 Particular / L2 Sober Edgy 1-Borrow / L3 Altered-State Debussy), Σ⁻¹ vs Euclidean!
  - Playable 25-key Keyboard (Mouse/Touch + QWERTY) + [META-CONDUCT] hands-free live mode + WAV Recorder!
"""

import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument")
ATLAS_PATH = os.path.join(OUT_DIR, "manifold_nonorthogonality_and_sfx_audit.json")
HTML_PATH = os.path.join(OUT_DIR, "metamoog_synthesizer.html")

with open(ATLAS_PATH) as f:
    atlas = json.load(f)

atlas_compact = json.dumps({
    "points": atlas["instrument_2d_atlas"],
    "stress_euc": atlas["mahalanobis_stress_euc"],
    "stress_riem": atlas["mahalanobis_stress_riem"],
    "angle_deg": atlas["euc_vs_riem_angle_deg"],
}, separators=(",", ":"))

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MetaMoog — Compact Autoseed &amp; Red Plenty Synthesizer</title>
<style>
  :root {{
    --walnut1: #4a2c18;
    --walnut2: #2d180b;
    --chassis: #111317;
    --panel: #181b21;
    --panel2: #20242c;
    --line: #323846;
    --cream: #f4efe6;
    --muted: #9aa3b2;
    --blue: #38bdf8;
    --orange: #f97316;
    --amber: #f59e0b;
    --green: #10b981;
    --red: #ef4444;
  }}
  * {{ box-sizing: border-box; user-select: none; }}
  body {{
    margin: 0;
    min-height: 100vh;
    background: radial-gradient(circle at top, #1b1f2a 0%, #090b10 65%);
    color: var(--cream);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    padding: 18px 14px 48px;
  }}
  .moog-shell {{
    max-width: 1180px;
    margin: 0 auto;
    background: linear-gradient(145deg, var(--walnut1), var(--walnut2));
    padding: 14px 16px 18px;
    border-radius: 18px;
    box-shadow: 0 28px 70px rgba(0,0,0,0.72), inset 0 1px 1px rgba(255,220,180,0.22);
    border: 1px solid #693f22;
  }}
  .faceplate {{
    background: linear-gradient(180deg, #1b1e24 0%, #111317 100%);
    border-radius: 11px;
    border: 2px solid #2b2f38;
    padding: 14px 16px 16px;
    box-shadow: inset 0 2px 10px rgba(0,0,0,0.6);
  }}
  .top-strip {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    border-bottom: 1px solid var(--line);
    padding-bottom: 10px;
    margin-bottom: 14px;
  }}
  .brand {{
    display: flex;
    align-items: baseline;
    gap: 10px;
  }}
  .brand .logo {{
    font-size: 24px;
    font-weight: 900;
    letter-spacing: 0.09em;
    color: var(--cream);
    text-transform: uppercase;
  }}
  .brand .logo span {{ color: var(--orange); }}
  .brand .model {{
    font-size: 11.5px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--amber);
    border: 1px solid rgba(245,158,11,0.45);
    padding: 2px 7px;
    border-radius: 4px;
  }}
  .patch-bar {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .rbtn {{
    background: #101217;
    color: #d4dae4;
    border: 1px solid #394050;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 11.8px;
    font-weight: 700;
    cursor: pointer;
    letter-spacing: 0.03em;
    transition: all 0.12s;
  }}
  .rbtn:hover {{ border-color: var(--amber); color: #fff; }}
  .rbtn.blue.on {{ background: var(--blue); color: #05131f; border-color: var(--blue); box-shadow: 0 0 12px rgba(56,189,248,0.45); }}
  .rbtn.orange.on {{ background: var(--orange); color: #190902; border-color: var(--orange); box-shadow: 0 0 12px rgba(249,115,22,0.45); }}
  .rbtn.green.on {{ background: var(--green); color: #03150e; border-color: var(--green); box-shadow: 0 0 12px rgba(16,185,129,0.45); }}
  .rbtn.red.on {{ background: var(--red); color: #fff; border-color: var(--red); }}

  /* 4 CLASSIC MINIMOOG PANEL SECTIONS */
  .modules-row {{
    display: grid;
    grid-template-columns: 1.12fr 1.02fr 1.16fr 1.12fr;
    gap: 10px;
    margin-bottom: 14px;
  }}
  @media (max-width: 980px) {{ .modules-row {{ grid-template-columns: repeat(2, 1fr); }} }}
  @media (max-width: 600px) {{ .modules-row {{ grid-template-columns: 1fr; }} }}

  .sec {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 10px 11px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .sec-hdr {{
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--cream);
    border-bottom: 1px solid #2b303c;
    padding-bottom: 5px;
    display: flex;
    justify-content: space-between;
  }}
  .sec-hdr .tag {{ color: var(--amber); font-size: 9.8px; }}

  .knob-row {{
    display: grid;
    grid-template-columns: 118px 1fr 40px;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
  }}
  .knob-row label {{ color: #d1d6e0; font-weight: 600; }}
  .knob-row input[type=range] {{ width: 100%; accent-color: var(--amber); cursor: pointer; }}
  .knob-row .val {{ text-align: right; font-family: monospace; color: #fcd34d; font-size: 11.5px; font-weight: 700; }}

  .rockers {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .rocker-lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin-top: 2px; }}

  /* COMPACT MINI-SCOPE INSIDE FACEPLATE */
  .scope-box {{
    background: #070b14;
    border: 1px solid #2d3b56;
    border-radius: 7px;
    overflow: hidden;
    position: relative;
    height: 122px;
  }}
  #scopeCanvas {{ width: 100%; height: 100%; display: block; }}
  .tele-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 5px;
  }}
  .tele {{
    background: #0b0e14;
    border: 1px solid #272c36;
    border-radius: 5px;
    padding: 4px 7px;
    display: flex;
    justify-content: space-between;
    font-size: 11px;
  }}
  .tele .k {{ color: var(--muted); }}
  .tele .v {{ font-family: monospace; font-weight: 700; color: #6ee7b7; }}

  /* LOWER DECK: LEFT-HAND META WHEELS + 25-KEY WALNUT KEYBOARD */
  .lower-deck {{
    display: grid;
    grid-template-columns: 245px 1fr;
    gap: 12px;
    align-items: stretch;
  }}
  @media (max-width: 820px) {{ .lower-deck {{ grid-template-columns: 1fr; }} }}

  .wheel-panel {{
    background: #14171d;
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8px;
  }}
  .wheels-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 6px;
    align-items: center;
    justify-items: center;
  }}
  .wheel-col {{ display: flex; flex-direction: column; align-items: center; gap: 4px; }}
  .wheel-col .wlbl {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--amber); font-weight: 800; text-align: center; }}
  .wheel-col .wval {{ font-family: monospace; font-size: 11px; color: #e2e8f0; }}
  input[type=range].vert-wheel {{
    writing-mode: vertical-lr;
    direction: rtl;
    height: 98px;
    width: 28px;
    accent-color: var(--orange);
    cursor: ns-resize;
  }}

  /* 25-KEY PLAYABLE KEYBOARD */
  .kbd-wrap {{
    background: #0c0e12;
    border: 1px solid #2b303a;
    border-radius: 8px;
    padding: 8px 8px 10px;
    position: relative;
    overflow-x: auto;
  }}
  .kbd-keys {{
    position: relative;
    display: flex;
    height: 158px;
    min-width: 620px;
  }}
  .wkey {{
    flex: 1;
    background: linear-gradient(180deg, #faf7f0 0%, #e5dfd3 100%);
    border: 1px solid #6b675e;
    border-radius: 0 0 6px 6px;
    position: relative;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    align-items: center;
    padding-bottom: 6px;
    color: #555;
    font-size: 10px;
    font-weight: 700;
    transition: background 0.05s;
  }}
  .wkey:hover {{ background: #fffdf7; }}
  .wkey.active {{ background: linear-gradient(180deg, #fde68a 0%, #f59e0b 100%); color: #1f1103; }}
  .wkey.auto-lit {{ background: linear-gradient(180deg, #bae6fd 0%, #38bdf8 100%); color: #051624; }}
  .bkey {{
    position: absolute;
    top: 0;
    width: 4.1%;
    height: 60%;
    background: linear-gradient(180deg, #2b2e35 0%, #0d0f13 100%);
    border: 1px solid #000;
    border-radius: 0 0 4px 4px;
    z-index: 4;
    cursor: pointer;
    box-shadow: 0 4px 7px rgba(0,0,0,0.65);
    display: flex;
    align-items: flex-end;
    justify-content: center;
    padding-bottom: 5px;
    color: #9ca3af;
    font-size: 9px;
    font-weight: 700;
  }}
  .bkey.active {{ background: linear-gradient(180deg, #f97316 0%, #b45309 100%); color: #fff; }}
  .bkey.auto-lit {{ background: linear-gradient(180deg, #38bdf8 0%, #0284c7 100%); color: #fff; }}

  .footer-note {{
    margin-top: 10px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 11.5px;
    color: #d6c3b3;
    padding: 0 4px;
  }}
  .footer-note a {{ color: #fcd34d; text-decoration: none; }}
</style>
</head>
<body>

<div class="moog-shell">
  <div class="faceplate">
    <!-- TOP NAMEPLATE & PATCH CARDS -->
    <div class="top-strip">
      <div class="brand">
        <div class="logo">META<span>MOOG</span></div>
        <div class="model">Model KN-247 · Compact Self-Abstraction Synth</div>
      </div>
      <div class="patch-bar">
        <button class="rbtn green" id="btn-conduct" onclick="toggleConduct()">▶ META-CONDUCT: OFF</button>
        <button class="rbtn" onclick="loadPatch('sober_edgy')">Sober Edgy</button>
        <button class="rbtn" onclick="loadPatch('switched_baroque')">Switched-On Baroque</button>
        <button class="rbtn" onclick="loadPatch('floyd_lead')">Floyd / Moog Lead</button>
        <button class="rbtn" onclick="loadPatch('altered_debussy')">Altered Debussy</button>
        <button class="rbtn" onclick="loadPatch('raw_acid')">Raw Acid</button>
        <button class="rbtn" onclick="loadPatch('total_sellout')">Total Sell-Out</button>
        <button class="rbtn blue" onclick="loadPatch('anti_merzbow')">Anti-Merzbow</button>
        <button class="rbtn red" id="btn-rec" onclick="toggleRecord()">● REC</button>
        <button class="rbtn" onclick="allNotesOff()">PANIC</button>
      </div>
    </div>

    <!-- 4 COMPACT MINIMOOG MODULES -->
    <div class="modules-row">
      <!-- MODULE 1: OSCILLATOR BANK (3 ANALOG + AUTOSEED VOICE ARCHITECTURE) -->
      <div class="sec">
        <div class="sec-hdr"><span>1. Oscillator Bank</span><span class="tag">3-OSC ANALOG</span></div>
        <div class="knob-row"><label>OSC 1 · Warm Saw</label><input type="range" id="k-o1" min="0" max="100" value="82" oninput="syncKnob('o1',this.value)" /><span class="val" id="v-o1">82</span></div>
        <div class="knob-row"><label>OSC 2 · Sub/Detune</label><input type="range" id="k-o2" min="0" max="100" value="65" oninput="syncKnob('o2',this.value)" /><span class="val" id="v-o2">65</span></div>
        <div class="knob-row"><label>OSC 3 · Halo / 5th</label><input type="range" id="k-o3" min="0" max="100" value="35" oninput="syncKnob('o3',this.value)" /><span class="val" id="v-o3">35</span></div>
        <div class="knob-row"><label>Glide (Portamento)</label><input type="range" id="k-glide" min="0" max="100" value="22" oninput="syncKnob('glide',this.value)" /><span class="val" id="v-glide">22</span></div>
        <div class="rocker-lbl">OSC 2 Range (Classic Minimoog)</div>
        <div class="rockers">
          <button class="rbtn orange on" id="rng-16" onclick="setSubOct(-12)">16' Sub</button>
          <button class="rbtn orange" id="rng-8" onclick="setSubOct(0)">8' Unison</button>
          <button class="rbtn orange" id="rng-4" onclick="setSubOct(12)">4' High</button>
        </div>
      </div>

      <!-- MODULE 2: KANTOROVICH "RED PLENTY" MIXER -->
      <div class="sec">
        <div class="sec-hdr"><span>2. Kantorovich Mixer</span><span class="tag">RED PLENTY</span></div>
        <div class="knob-row"><label>Atlas Pool (α)</label><input type="range" id="k-alpha" min="0" max="100" value="50" oninput="syncKnob('alpha',this.value)" /><span class="val" id="v-alpha">0.50</span></div>
        <div class="knob-row"><label>Hook Lock (λ_hit)</label><input type="range" id="k-hit" min="0" max="100" value="72" oninput="syncKnob('hit',this.value)" /><span class="val" id="v-hit">72%</span></div>
        <div class="knob-row"><label>Breath / IOI_CV</label><input type="range" id="k-breath" min="0" max="100" value="38" oninput="syncKnob('breath',this.value)" /><span class="val" id="v-breath">38%</span></div>
        <div class="knob-row"><label>Tempo (BPM)</label><input type="range" id="k-bpm" min="72" max="138" value="116" oninput="syncKnob('bpm',this.value)" /><span class="val" id="v-bpm">116</span></div>
        <div class="rocker-lbl">Scope Ceiling ("No 8.888 = 9")</div>
        <div class="rockers">
          <button class="rbtn blue" id="sc-1" onclick="setScope(1)">L1 Lock</button>
          <button class="rbtn blue on" id="sc-2" onclick="setScope(2)">L2 Sober Edgy</button>
          <button class="rbtn orange" id="sc-3" onclick="setScope(3)">L3 Altered</button>
        </div>
      </div>

      <!-- MODULE 3: NOVOZHILOV 24 dB LADDER FILTER & METRIC -->
      <div class="sec">
        <div class="sec-hdr"><span>3. Novozhilov Ladder</span><span class="tag">24 dB/OCT</span></div>
        <div class="knob-row"><label>Cutoff Frequency</label><input type="range" id="k-cut" min="0" max="100" value="56" oninput="syncKnob('cut',this.value)" /><span class="val" id="v-cut">1.9k</span></div>
        <div class="knob-row"><label>Emphasis (Res Q)</label><input type="range" id="k-res" min="0" max="100" value="38" oninput="syncKnob('res',this.value)" /><span class="val" id="v-res">38%</span></div>
        <div class="knob-row"><label>Filter Contour</label><input type="range" id="k-env" min="0" max="100" value="62" oninput="syncKnob('env',this.value)" /><span class="val" id="v-env">62%</span></div>
        <div class="knob-row"><label>Decay / Hall</label><input type="range" id="k-dec" min="0" max="100" value="54" oninput="syncKnob('dec',this.value)" /><span class="val" id="v-dec">54%</span></div>
        <div class="rocker-lbl">Shadow Guard &amp; Manifold Metric</div>
        <div class="rockers">
          <button class="rbtn blue on" id="grd-1" onclick="setGuard(true)">Guard ON</button>
          <button class="rbtn red" id="grd-0" onclick="setGuard(false)">OFF</button>
          <button class="rbtn green on" id="met-r" onclick="setMetric('riemannian')">Σ⁻¹ Riem</button>
          <button class="rbtn orange" id="met-e" onclick="setMetric('euclidean')">Euc</button>
        </div>
      </div>

      <!-- MODULE 4: LIVE MANIFOLD OSCILLOSCOPE & TELEMETRY -->
      <div class="sec">
        <div class="sec-hdr"><span>4. Manifold Scope</span><span class="tag" id="chord-tag">Em · CoF 2.4</span></div>
        <div class="scope-box"><canvas id="scopeCanvas"></canvas></div>
        <div class="tele-grid">
          <div class="tele"><span class="k">D_eff</span><span class="v" id="t-deff">2.34D</span></div>
          <div class="tele"><span class="k">P(Hit)</span><span class="v" id="t-phit">0.84</span></div>
          <div class="tele"><span class="k">Σ⁻¹ Stress</span><span class="v" id="t-stress">0.63</span></div>
          <div class="tele"><span class="k">3-mer</span><span class="v" id="t-tri" style="color:#fcd34d;">0,+7,-2</span></div>
        </div>
      </div>
    </div>

    <!-- LOWER DECK: LEFT-HAND 3-DIAL BANK (HIT / SELL-OUT / EDGY) + 25-KEY KEYBOARD -->
    <div class="lower-deck">
      <div class="wheel-panel">
        <div class="sec-hdr" style="margin:0;"><span>Meta Dials (Hit · Sell-Out · Edgy)</span></div>
        <div class="wheels-pair">
          <div class="wheel-col">
            <div class="wlbl" style="color:#10b981;">Hit<br/>Dial</div>
            <input type="range" class="vert-wheel" style="accent-color:#10b981;" id="w-hit" min="0" max="100" value="72" oninput="syncWheel('hit',this.value)" />
            <div class="wval" id="vw-hit">72%</div>
          </div>
          <div class="wheel-col">
            <div class="wlbl" style="color:#f43f5e;">Sell-Out<br/>Dial</div>
            <input type="range" class="vert-wheel" style="accent-color:#f43f5e;" id="w-sellout" min="0" max="100" value="15" oninput="syncWheel('sellout',this.value)" />
            <div class="wval" id="vw-sellout">15%</div>
          </div>
          <div class="wheel-col">
            <div class="wlbl" style="color:#38bdf8;">Edgy<br/>Dial</div>
            <input type="range" class="vert-wheel" style="accent-color:#38bdf8;" id="w-edgy" min="0" max="100" value="42" oninput="syncWheel('edgy',this.value)" />
            <div class="wval" id="vw-edgy">1.2σ</div>
          </div>
        </div>
        <div style="font-size:10px;color:#9aa3b2;text-align:center;">
          Keys <strong style="color:#f4efe6;">A–K</strong> or click · <strong style="color:#10b981;">Space</strong> = Meta-Conduct
        </div>
      </div>

      <div class="kbd-wrap">
        <div class="kbd-keys" id="kbdKeys"></div>
      </div>
    </div>
  </div>

  <div class="footer-note">
    <span><strong>MetaMoog KN-247</strong> — 3-Oscillator 24 dB Ladder Synth driven by 247 Real-MIDI Songs &amp; Kantorovich–Novozhilov Reversible Self-Abstraction</span>
    <span>Also available: <a href="autoseed_manifold_instrument.html">Meta-Theremin Pad</a> · <a href="mp3s/04_SOBER_EDGY_HIT_sparse_borrowed_chord.mp3">Sober Edgy Hit MP3</a></span>
  </div>
</div>

<script>
const ATLAS = {atlas_compact};

// ============================================================================
// METAMOOG STATE
// ============================================================================
const M = {{
  o1: 0.82, o2: 0.65, o3: 0.35, glide: 0.22, subOct: -12,
  alpha: 0.50, hit: 0.72, breath: 0.38, bpm: 116, scope: 2,
  cut: 0.56, res: 0.38, env: 0.62, dec: 0.54, guard: true, metric: 'riemannian',
  sellout: 0.15, edgy: 0.42,
  conduct: false, recording: false,
  lastMidi: 64, userNotes: [64, 67, 71, 69, 64, 71],
  barIdx: 0, stepIdx: 0,
}};

// 3 Scope Ceilings: L1 (1-chord lock), L2 (Sober Edgy 1-borrowed-chord Depeche/Radiohead!), L3 (Altered-State Debussy!)
const SCOPES = {{
  1: [ {{ name: "Em", root: 40, chord: [64, 67, 71], scale: [4, 6, 7, 9, 11, 0, 2], cof: "0.0" }} ],
  2: [
    {{ name: "Em",    root: 40, chord: [64, 67, 71],     scale: [4, 6, 7, 9, 11, 0, 2], cof: "2.4" }},
    {{ name: "C",     root: 36, chord: [60, 64, 67],     scale: [4, 6, 7, 9, 11, 0, 2], cof: "2.4" }},
    {{ name: "D",     root: 38, chord: [62, 66, 69],     scale: [4, 6, 7, 9, 11, 0, 2], cof: "2.4" }},
    {{ name: "Em",    root: 40, chord: [64, 67, 71],     scale: [4, 6, 7, 9, 11, 0, 2], cof: "2.4" }},
    {{ name: "G",     root: 43, chord: [67, 71, 74],     scale: [4, 6, 7, 9, 11, 0, 2], cof: "2.4" }},
    {{ name: "Fmaj7", root: 41, chord: [65, 69, 72, 76], scale: [4, 5, 7, 9, 11, 0, 2], cof: "2.4*" }}, // 1 sparse borrow!
    {{ name: "B7",    root: 35, chord: [63, 66, 71],     scale: [4, 6, 7, 9, 11, 0, 3], cof: "2.4" }},
    {{ name: "Em",    root: 40, chord: [64, 67, 71],     scale: [4, 6, 7, 9, 11, 0, 2], cof: "2.4" }},
  ],
  3: [
    {{ name: "Em9",       root: 40, chord: [64, 67, 71, 74], scale: [4, 5, 7, 9, 11, 0, 2], cof: "3.6" }},
    {{ name: "Fmaj7#11",  root: 41, chord: [65, 69, 71, 76], scale: [4, 5, 7, 9, 11, 0, 2], cof: "3.6" }},
    {{ name: "Bbmaj7#11", root: 46, chord: [70, 74, 76, 81], scale: [10, 0, 2, 4, 5, 7, 9], cof: "3.6" }},
    {{ name: "C#m7b5",    root: 37, chord: [61, 64, 67, 71], scale: [1, 4, 6, 7, 9, 11, 2], cof: "3.6" }},
  ],
}};
const ATLAS_MOTIFS = [[0, 7, -2], [0, 5, 2], [3, 4, -2], [7, -2, -3], [5, -2, 4], [0, 3, 4]];

// ============================================================================
// AUTHENTIC MOOG 24 dB/OCT CASCADED LADDER WEBAUDIO ENGINE
// ============================================================================
let ctx = null, comp = null, master = null, analyser = null, revNode = null, revWet = null;
let driveCurve = null, conductTimer = null, mediaDest = null, mediaRec = null, recChunks = [];
let monoLead = null;

function midiToHz(m) {{ return 440.0 * Math.pow(2.0, (m - 69.0) / 12.0); }}

function makeWarmDriveCurve(amount) {{
  const n = 1024, curve = new Float32Array(n);
  for (let i = 0; i < n; i++) {{
    const x = (i * 2) / n - 1;
    curve[i] = Math.tanh(x * amount) / Math.tanh(amount);
  }}
  return curve;
}}

function makeHallIR(ac, dur, decay) {{
  const sr = ac.sampleRate, len = Math.floor(sr * dur);
  const b = ac.createBuffer(2, len, sr);
  for (let c = 0; c < 2; c++) {{
    const d = b.getChannelData(c);
    let lp = 0;
    for (let i = 0; i < len; i++) {{
      lp = 0.74 * lp + 0.26 * (Math.random() * 2 - 1);
      d[i] = lp * Math.pow(1 - i / len, decay) * (i < 350 ? i / 350 : 1);
    }}
  }}
  return b;
}}

function initAudio() {{
  if (ctx) {{ if (ctx.state === 'suspended') ctx.resume(); return; }}
  const AC = window.AudioContext || window.webkitAudioContext;
  ctx = new AC();
  driveCurve = makeWarmDriveCurve(2.2);

  comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -10; comp.ratio.value = 3.2;
  master = ctx.createGain(); master.gain.value = 0.84;
  analyser = ctx.createAnalyser(); analyser.fftSize = 512;

  revNode = ctx.createConvolver(); revNode.buffer = makeHallIR(ctx, 2.2, 2.7);
  revWet = ctx.createGain(); revWet.gain.value = 0.26;
  revNode.connect(revWet); revWet.connect(comp);
  comp.connect(master); master.connect(analyser); analyser.connect(ctx.destination);
  mediaDest = ctx.createMediaStreamDestination();
  master.connect(mediaDest);
}}

function baseCutoffHz() {{ return 180 * Math.pow(36, M.cut); }}

// Play one creamy Minimoog 3-oscillator + 24 dB cascaded ladder note!
function triggerMoogNote(midi, durSec, vel, isAuto) {{
  initAudio();
  const now = ctx.currentTime;
  const ch = activeChord();

  // Optional Novozhilov Shadow Guard on auto notes (blocks minor-2nd clashes!)
  let playM = midi;
  if (isAuto && M.guard) {{
    const pc = ((playM % 12) + 12) % 12;
    const clashes = ch.chord.some(cn => {{ const d = ((pc - (cn % 12)) + 12) % 12; return d === 1 || d === 11; }});
    if (clashes) playM = ch.chord[Math.abs(playM) % ch.chord.length];
  }}

  const hz = midiToHz(playM);
  const prevHz = midiToHz(M.lastMidi);
  const glideSec = 0.005 + 0.14 * M.glide;
  M.lastMidi = playM;

  // 3 Moog Oscillators: Saw + Sub/Detuned Triangle/Saw + Harmonic Halo (5th/Oct/#11)
  const o1 = ctx.createOscillator(); o1.type = 'sawtooth';
  const o2 = ctx.createOscillator(); o2.type = (M.subOct < 0 ? 'triangle' : 'sawtooth');
  const o3 = ctx.createOscillator(); o3.type = 'triangle';

  o1.frequency.setValueAtTime(prevHz, now); o1.frequency.exponentialRampToValueAtTime(hz, now + glideSec);
  const subRatio = Math.pow(2, M.subOct / 12.0) * 1.003; // Classic warm Moog analog detune!
  o2.frequency.setValueAtTime(prevHz * subRatio, now); o2.frequency.exponentialRampToValueAtTime(hz * subRatio, now + glideSec);

  const haloSemi = (!M.guard && M.edgy > 0.50) ? 6 : (M.edgy > 0.58 ? 7 : 12);
  const haloRatio = Math.pow(2, haloSemi / 12.0);
  o3.frequency.setValueAtTime(prevHz * haloRatio, now); o3.frequency.exponentialRampToValueAtTime(hz * haloRatio, now + glideSec);

  const g1 = ctx.createGain(); g1.gain.value = 0.42 * M.o1;
  const g2 = ctx.createGain(); g2.gain.value = 0.42 * M.o2;
  const g3 = ctx.createGain(); g3.gain.value = 0.24 * M.o3 * (0.5 + M.edgy);

  // Soft Moog mixer saturation -> TWO 12 dB/oct LPFs in series = 24 dB/oct Moog Ladder!
  const drive = ctx.createWaveShaper(); drive.curve = driveCurve;
  const f1 = ctx.createBiquadFilter(); f1.type = 'lowpass';
  const f2 = ctx.createBiquadFilter(); f2.type = 'lowpass';
  const qVal = 0.8 + 11.5 * Math.pow(M.res, 1.4);
  f1.Q.value = qVal * 0.65; f2.Q.value = qVal;

  const fcBase = baseCutoffHz();
  const fcPeak = Math.min(11500, fcBase * (1.2 + 5.2 * M.env));
  const fDec = 0.08 + 0.65 * M.dec;
  [f1, f2].forEach(fl => {{
    fl.frequency.setValueAtTime(fcBase, now);
    fl.frequency.exponentialRampToValueAtTime(fcPeak, now + 0.014);
    fl.frequency.exponentialRampToValueAtTime(Math.max(120, fcBase * 1.15), now + fDec);
  }});

  const amp = ctx.createGain();
  const rel = 0.08 + 0.45 * M.dec;
  amp.gain.setValueAtTime(0.0001, now);
  amp.gain.linearRampToValueAtTime(vel, now + 0.010);
  amp.gain.exponentialRampToValueAtTime(Math.max(0.0001, vel * 0.55), now + Math.max(0.05, durSec * 0.7));
  amp.gain.exponentialRampToValueAtTime(0.0001, now + durSec + rel);

  const pan = ctx.createStereoPanner();
  pan.pan.value = isAuto ? ((M.stepIdx % 2 === 0) ? 0.22 : -0.22) : ((playM - 64) / 24.0) * 0.35;

  o1.connect(g1); g1.connect(drive);
  o2.connect(g2); g2.connect(drive);
  o3.connect(g3); g3.connect(drive);
  drive.connect(f1); f1.connect(f2); f2.connect(amp); amp.connect(pan);
  pan.connect(comp); pan.connect(revNode);

  revWet.gain.setTargetAtTime(0.10 + 0.44 * M.dec, now, 0.05);

  const stopAt = now + durSec + rel + 0.06;
  o1.start(now); o2.start(now); o3.start(now);
  o1.stop(stopAt); o2.stop(stopAt); o3.stop(stopAt);

  if (!isAuto) {{
    M.userNotes.push(playM);
    if (M.userNotes.length > 16) M.userNotes.shift();
    updateTelemetry();
  }}
  flashKey(playM, isAuto);
}}

function triggerBassAndPad(ch, stepSec) {{
  if (!ctx) return;
  const now = ctx.currentTime;
  const sInBar = M.stepIdx % 8;
  // Fat Moog Bass pulse (Sell-Out > 0.65 locks to commercial 4-on-the-floor 8th-note pump; high Edgy + Breath -> 3+3+2!)
  const hits = (M.sellout > 0.65) ? [0, 1, 2, 3, 4, 5, 6, 7] : ((M.breath > 0.55 || M.edgy > 0.72) ? [0, 3, 6] : [0, 2, 4, 6]);
  if (hits.includes(sInBar)) {{
    const ob = ctx.createOscillator(); ob.type = 'sawtooth'; ob.frequency.value = midiToHz(ch.root);
    const fb = ctx.createBiquadFilter(); fb.type = 'lowpass'; fb.frequency.value = 340 + 420 * M.cut + 220 * M.sellout; fb.Q.value = 2.5;
    const gb = ctx.createGain();
    gb.gain.setValueAtTime(0.0001, now); gb.gain.linearRampToValueAtTime(0.20, now + 0.01);
    gb.gain.exponentialRampToValueAtTime(0.0001, now + stepSec * (M.sellout > 0.65 ? 0.85 : 1.45));
    ob.connect(fb); fb.connect(gb); gb.connect(comp);
    ob.start(now); ob.stop(now + stepSec * 1.5);
  }}
  if (sInBar === 0) {{
    ch.chord.forEach((cn, idx) => {{
      const op = ctx.createOscillator(); op.type = 'triangle'; op.frequency.value = midiToHz(cn - 12);
      const fp = ctx.createBiquadFilter(); fp.type = 'lowpass'; fp.frequency.value = 1200 + 1400 * M.edgy;
      const gp = ctx.createGain();
      gp.gain.setValueAtTime(0.0001, now); gp.gain.linearRampToValueAtTime(0.055, now + 0.08);
      gp.gain.exponentialRampToValueAtTime(0.0001, now + stepSec * 7.6);
      const pp = ctx.createStereoPanner(); pp.pan.value = -0.35 + idx * 0.24;
      op.connect(fp); fp.connect(gp); gp.connect(pp); pp.connect(comp); pp.connect(revNode);
      op.start(now); op.stop(now + stepSec * 7.8);
    }});
  }}
}}

const SELLOUT_4CHORD = [
  {{ name: "Em (Pop)", root: 40, chord: [64, 67, 71], scale: [4, 6, 7, 9, 11, 0, 2], cof: "1.5" }},
  {{ name: "G (Pop)",  root: 43, chord: [67, 71, 74], scale: [4, 6, 7, 9, 11, 0, 2], cof: "1.5" }},
  {{ name: "C (Pop)",  root: 36, chord: [60, 64, 67], scale: [4, 6, 7, 9, 11, 0, 2], cof: "1.5" }},
  {{ name: "D (Pop)",  root: 38, chord: [62, 66, 69], scale: [4, 6, 7, 9, 11, 0, 2], cof: "1.5" }},
];

function activeChord() {{
  // Sell-Out Dial > 0.65 pulls harmony straight into the 4-chord commercial centroid!
  if (M.sellout > 0.65) return SELLOUT_4CHORD[M.barIdx % 4];
  // Edgy Dial > 0.72 opens Scope into L3 Altered Debussy even if Scope was L2!
  const scEff = (M.scope === 3 || (M.scope === 2 && M.edgy > 0.75)) ? 3 : M.scope;
  const sc = SCOPES[scEff];
  return sc[M.barIdx % sc.length];
}}

function conductTick() {{
  if (!ctx || !M.conduct) return;
  const stepSec = (60.0 / M.bpm) * 0.5;
  const ch = activeChord();
  const sInBar = M.stepIdx % 8;
  document.getElementById("chord-tag").textContent = `${{ch.name}} · CoF ${{ch.cof}}`;
  triggerBassAndPad(ch, stepSec);

  // Meta-Conduct Note Generation driven by Hit Dial, Sell-Out Dial (1-bar stamp collapse!), and Edgy Dial (Σ⁻¹ escape!)
  const densityGate = (M.sellout > 0.55) ? [0, 1, 2, 4, 5, 6] : [0, 2, 3, 5, 7];
  if (densityGate.includes(sInBar) && (M.sellout > 0.65 || Math.random() > M.breath * 0.42)) {{
    const useAtlas = Math.random() < Math.min(1, M.alpha + 0.5 * M.sellout);
    let iv = 0;
    if (M.sellout > 0.68) {{
      // Rank-1 Commercial Sell-Out Stamp: exact same 1-bar pop hook every single bar!
      const popHook = [0, 0, 7, 0, 5, 3, 0, 0];
      iv = popHook[sInBar];
    }} else if (useAtlas) {{
      const motifIdx = (M.hit > 0.60) ? (M.barIdx % 2) : (M.barIdx % ATLAS_MOTIFS.length);
      iv = ATLAS_MOTIFS[motifIdx][sInBar % 3];
    }} else if (M.userNotes.length >= 4) {{
      const L = M.userNotes.length;
      iv = M.userNotes[L - 1 - (sInBar % 3)] - M.userNotes[L - 2 - (sInBar % 3)];
      iv = Math.max(-7, Math.min(7, iv));
    }}
    const octLift = (M.barIdx % 8 >= 4 && M.hit > 0.45) ? 12 : 0;
    let noteM = ch.chord[sInBar % ch.chord.length] + iv + octLift;
    if (M.edgy > 0.58 && M.sellout < 0.55 && sInBar === 5) noteM += (M.guard ? 5 : 6);
    while (noteM < 52) noteM += 12;
    while (noteM > 84) noteM -= 12;
    triggerMoogNote(noteM, stepSec * (M.sellout > 0.65 ? 0.65 : (0.85 + 0.9 * M.breath)), 0.22, true);
  }}
  M.stepIdx++;
  if (M.stepIdx % 8 === 0) M.barIdx++;
}}

function restartConduct() {{
  if (conductTimer) clearInterval(conductTimer);
  if (M.conduct) conductTimer = setInterval(conductTick, ((60.0 / M.bpm) * 0.5) * 1000);
}}

// ============================================================================
// UI CONTROLS & COVARIANT Σ⁻¹ COUPLING
// ============================================================================
function syncKnob(k, raw) {{
  const v = Number(raw);
  if (k === 'bpm') {{ M.bpm = v; document.getElementById("v-bpm").textContent = v; restartConduct(); return; }}
  const f = v / 100.0;
  M[k] = f;
  // Σ⁻¹ Riemannian coupling between Hit Lock & Breath / Pareto!
  if (M.metric === 'riemannian' && k === 'hit') {{
    M.breath = Math.max(0.10, Math.min(0.85, 0.72 - 0.48 * f));
    document.getElementById("k-breath").value = Math.round(M.breath * 100);
    document.getElementById("w-hit").value = Math.round(M.hit * 100);
  }}
  renderReadouts();
}}

function syncWheel(w, raw) {{
  const f = Number(raw) / 100.0;
  M[w] = f;
  if (w === 'hit') {{
    document.getElementById("k-hit").value = Math.round(f * 100);
    if (M.metric === 'riemannian') {{
      M.breath = Math.max(0.10, Math.min(0.85, 0.72 - 0.48 * f));
      document.getElementById("k-breath").value = Math.round(M.breath * 100);
    }}
  }} else if (w === 'sellout') {{
    // Cranking Sell-Out pulls toward commercial centroid (tighter alpha, higher hit, lower edgy/breath!)
    if (M.metric === 'riemannian') {{
      M.edgy = Math.max(0.0, Math.min(1.0, M.edgy * (1.0 - 0.25 * f)));
      M.alpha = Math.min(1.0, Math.max(M.alpha, 0.4 + 0.55 * f));
      document.getElementById("w-edgy").value = Math.round(M.edgy * 100);
      document.getElementById("k-alpha").value = Math.round(M.alpha * 100);
    }}
  }} else if (w === 'edgy') {{
    if (M.metric === 'riemannian') {{
      M.cut = Math.max(0.25, Math.min(0.92, 0.40 + 0.48 * f));
      M.dec = Math.max(0.25, Math.min(0.90, 0.38 + 0.45 * f));
      document.getElementById("k-cut").value = Math.round(M.cut * 100);
      document.getElementById("k-dec").value = Math.round(M.dec * 100);
    }}
  }}
  renderReadouts();
}}

function renderReadouts() {{
  document.getElementById("v-o1").textContent = Math.round(M.o1 * 100);
  document.getElementById("v-o2").textContent = Math.round(M.o2 * 100);
  document.getElementById("v-o3").textContent = Math.round(M.o3 * 100);
  document.getElementById("v-glide").textContent = Math.round(M.glide * 100);
  document.getElementById("v-alpha").textContent = M.alpha.toFixed(2);
  document.getElementById("v-hit").textContent = Math.round(M.hit * 100) + "%";
  document.getElementById("v-breath").textContent = Math.round(M.breath * 100) + "%";
  document.getElementById("v-bpm").textContent = M.bpm;
  const khz = baseCutoffHz() / 1000.0;
  document.getElementById("v-cut").textContent = khz >= 1 ? khz.toFixed(1) + "k" : Math.round(khz * 1000);
  document.getElementById("v-res").textContent = Math.round(M.res * 100) + "%";
  document.getElementById("v-env").textContent = Math.round(M.env * 100) + "%";
  document.getElementById("v-dec").textContent = Math.round(M.dec * 100) + "%";
  document.getElementById("vw-hit").textContent = Math.round(M.hit * 100) + "%";
  document.getElementById("vw-sellout").textContent = Math.round(M.sellout * 100) + "%";
  document.getElementById("vw-edgy").textContent = (M.edgy * 2.8).toFixed(1) + "σ";
  updateTelemetry();
}}

function setSubOct(semi) {{
  M.subOct = semi;
  document.getElementById("rng-16").classList.toggle("on", semi === -12);
  document.getElementById("rng-8").classList.toggle("on", semi === 0);
  document.getElementById("rng-4").classList.toggle("on", semi === 12);
}}
function setScope(sc) {{
  M.scope = sc;
  [1, 2, 3].forEach(i => document.getElementById("sc-" + i).classList.toggle("on", i === sc));
  updateTelemetry();
}}
function setGuard(g) {{
  M.guard = g;
  document.getElementById("grd-1").classList.toggle("on", g);
  document.getElementById("grd-0").classList.toggle("on", !g);
  updateTelemetry();
}}
function setMetric(met) {{
  M.metric = met;
  document.getElementById("met-r").classList.toggle("on", met === 'riemannian');
  document.getElementById("met-e").classList.toggle("on", met === 'euclidean');
  updateTelemetry();
}}

function toggleConduct() {{
  initAudio();
  M.conduct = !M.conduct;
  const b = document.getElementById("btn-conduct");
  b.textContent = M.conduct ? "■ META-CONDUCT: ON" : "▶ META-CONDUCT: OFF";
  b.classList.toggle("on", M.conduct);
  restartConduct();
}}

function allNotesOff() {{
  M.conduct = false;
  document.getElementById("btn-conduct").textContent = "▶ META-CONDUCT: OFF";
  document.getElementById("btn-conduct").classList.remove("on");
  restartConduct();
}}

function loadPatch(name) {{
  initAudio();
  const P = {{
    sober_edgy:       {{ o1:0.86, o2:0.68, o3:0.30, glide:0.18, sub:-12, alpha:0.55, hit:0.78, breath:0.36, bpm:122, scope:2, cut:0.58, res:0.36, env:0.64, dec:0.50, guard:true,  met:'riemannian', sellout:0.15, edgy:0.45 }},
    switched_baroque: {{ o1:0.78, o2:0.45, o3:0.55, glide:0.04, sub:12,  alpha:0.90, hit:0.62, breath:0.22, bpm:114, scope:2, cut:0.72, res:0.28, env:0.74, dec:0.34, guard:true,  met:'riemannian', sellout:0.08, edgy:0.25 }},
    floyd_lead:       {{ o1:0.85, o2:0.75, o3:0.42, glide:0.48, sub:-12, alpha:0.30, hit:0.68, breath:0.66, bpm:84,  scope:2, cut:0.46, res:0.52, env:0.58, dec:0.78, guard:true,  met:'riemannian', sellout:0.10, edgy:0.55 }},
    altered_debussy:  {{ o1:0.62, o2:0.50, o3:0.72, glide:0.35, sub:0,   alpha:0.50, hit:0.60, breath:0.64, bpm:108, scope:3, cut:0.64, res:0.44, env:0.52, dec:0.82, guard:true,  met:'riemannian', sellout:0.00, edgy:0.92 }},
    raw_acid:         {{ o1:0.95, o2:0.80, o3:0.60, glide:0.28, sub:-12, alpha:0.75, hit:0.85, breath:0.28, bpm:128, scope:3, cut:0.40, res:0.84, env:0.88, dec:0.38, guard:false, met:'euclidean',  sellout:0.12, edgy:0.95 }},
    total_sellout:    {{ o1:0.90, o2:0.82, o3:0.15, glide:0.08, sub:-12, alpha:1.00, hit:0.95, breath:0.10, bpm:124, scope:2, cut:0.74, res:0.24, env:0.70, dec:0.28, guard:true,  met:'riemannian', sellout:0.96, edgy:0.02 }},
    anti_merzbow:     {{ o1:0.22, o2:0.78, o3:0.62, glide:0.16, sub:0,   alpha:0.45, hit:0.72, breath:0.76, bpm:92,  scope:2, cut:0.44, res:0.10, env:0.26, dec:0.88, guard:true,  met:'riemannian', sellout:0.00, edgy:0.32 }},
  }}[name];
  Object.assign(M, {{ o1:P.o1, o2:P.o2, o3:P.o3, glide:P.glide, alpha:P.alpha, hit:P.hit, breath:P.breath, bpm:P.bpm, cut:P.cut, res:P.res, env:P.env, dec:P.dec, sellout:P.sellout, edgy:P.edgy }});
  setSubOct(P.sub); setScope(P.scope); setGuard(P.guard); setMetric(P.met);
  ["o1","o2","o3","glide","alpha","hit","breath","cut","res","env","dec"].forEach(k => document.getElementById("k-"+k).value = Math.round(M[k]*100));
  document.getElementById("k-bpm").value = M.bpm;
  document.getElementById("w-hit").value = Math.round(M.hit*100);
  document.getElementById("w-sellout").value = Math.round(M.sellout*100);
  document.getElementById("w-edgy").value = Math.round(M.edgy*100);
  M.conduct = true;
  document.getElementById("btn-conduct").textContent = "■ META-CONDUCT: ON";
  document.getElementById("btn-conduct").classList.add("on");
  restartConduct(); renderReadouts();
}}

function toggleRecord() {{
  initAudio();
  const btn = document.getElementById("btn-rec");
  if (!M.recording) {{
    recChunks = [];
    mediaRec = new MediaRecorder(mediaDest.stream);
    mediaRec.ondataavailable = e => {{ if (e.data.size > 0) recChunks.push(e.data); }};
    mediaRec.onstop = () => {{
      const blob = new Blob(recChunks, {{ type: 'audio/webm' }});
      const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'metamoog_session.webm'; a.click();
    }};
    mediaRec.start(); M.recording = true; btn.textContent = "■ SAVE"; btn.classList.add("on");
  }} else {{
    mediaRec.stop(); M.recording = false; btn.textContent = "● REC"; btn.classList.remove("on");
  }}
}}

function updateTelemetry() {{
  const dEff = Math.max(1.00, 2.61 - 1.48 * M.sellout - 0.25 * M.hit + 0.78 * M.edgy + 0.22 * M.breath).toFixed(2);
  const pHit = Math.min(0.99, Math.max(0.08, 0.18 + 0.68 * M.hit + 0.22 * M.sellout - (M.guard ? 0 : 0.30) - (M.scope === 3 ? 0.12 : 0))).toFixed(2);
  const stress = (M.metric === 'riemannian' ? ATLAS.stress_riem : ATLAS.stress_euc) * (0.58 + 0.85 * M.edgy) * (M.guard ? 1.0 : 1.55);
  document.getElementById("t-deff").textContent = dEff + "D";
  document.getElementById("t-phit").textContent = pHit;
  document.getElementById("t-stress").textContent = stress.toFixed(2);
  const u = M.userNotes;
  if (u.length >= 4) {{
    const L = u.length;
    const ivs = [u[L-3]-u[L-4], u[L-2]-u[L-3], u[L-1]-u[L-2]].map(x => (x>=0?'+':'')+x);
    document.getElementById("t-tri").textContent = ivs.join(',');
  }}
}}

// ============================================================================
// BUILD 25-KEY PLAYABLE WALNUT KEYBOARD (E3 -> E5)
// ============================================================================
const KBD_EL = document.getElementById("kbdKeys");
const KEY_DOM = {{}};
const QWERTY_MAP = {{
  a:52, w:53, s:54, e:55, d:56, f:57, t:58, g:59, y:60, h:61, u:62, j:63, k:64, o:65, l:66, p:67, ';':68
}};
const WHITE_PCS = new Set([0,2,4,5,7,9,11]);
const NAMES = ["C","C#","D","Eb","E","F","F#","G","Ab","A","Bb","B"];
const START_M = 52, END_M = 76; // 25 keys: E3..E5
const whites = [];
for (let m = START_M; m <= END_M; m++) if (WHITE_PCS.has(m % 12)) whites.push(m);

whites.forEach((m, idx) => {{
  const el = document.createElement("div");
  el.className = "wkey";
  const qk = Object.keys(QWERTY_MAP).find(k => QWERTY_MAP[k] === m) || "";
  el.innerHTML = `<span style="font-size:9px;color:#999;">${{qk.toUpperCase()}}</span><span>${{NAMES[m%12]}}${{Math.floor(m/12)-1}}</span>`;
  el.addEventListener("pointerdown", () => triggerMoogNote(m, 0.55, 0.30, false));
  KBD_EL.appendChild(el);
  KEY_DOM[m] = el;
}});
// Overlay black keys accurately between white keys
const wPct = 100.0 / whites.length;
for (let m = START_M; m <= END_M; m++) {{
  if (!WHITE_PCS.has(m % 12)) {{
    const leftWhiteIdx = whites.filter(w => w < m).length;
    const el = document.createElement("div");
    el.className = "bkey";
    el.style.left = `${{(leftWhiteIdx * wPct) - 2.05}}%`;
    const qk = Object.keys(QWERTY_MAP).find(k => QWERTY_MAP[k] === m) || "";
    el.textContent = qk.toUpperCase();
    el.addEventListener("pointerdown", e => {{ e.stopPropagation(); triggerMoogNote(m, 0.55, 0.30, false); }});
    KBD_EL.appendChild(el);
    KEY_DOM[m] = el;
  }}
}}

function flashKey(midi, isAuto) {{
  let m = midi;
  while (m < START_M) m += 12;
  while (m > END_M) m -= 12;
  const el = KEY_DOM[m];
  if (!el) return;
  const cls = isAuto ? "auto-lit" : "active";
  el.classList.add(cls);
  setTimeout(() => el.classList.remove(cls), 220);
}}

window.addEventListener("keydown", e => {{
  if (e.repeat) return;
  if (e.code === "Space") {{ e.preventDefault(); toggleConduct(); return; }}
  const k = e.key.toLowerCase();
  if (k in QWERTY_MAP) triggerMoogNote(QWERTY_MAP[k], 0.55, 0.30, false);
}});

// ============================================================================
// MINI MANIFOLD + LADDER OSCILLOSCOPE CANVAS
// ============================================================================
const scCanvas = document.getElementById("scopeCanvas");
const sg = scCanvas.getContext("2d");
const DCOLS = {{ PopRock_Hits:"#10b981", ReggaeLatinBlues_Hits:"#f59e0b", Metal_Shred:"#a855f7", Classical_NonPop:"#38bdf8", Arcade_VGM:"#fb7185" }};
function resizeScope() {{
  const r = scCanvas.getBoundingClientRect();
  scCanvas.width = Math.max(200, Math.floor(r.width * window.devicePixelRatio));
  scCanvas.height = Math.max(100, Math.floor(r.height * window.devicePixelRatio));
}}
window.addEventListener("resize", resizeScope); resizeScope();

function drawScope() {{
  const W = scCanvas.width, H = scCanvas.height;
  sg.clearRect(0, 0, W, H);
  // Real 247-song manifold cloud
  for (const [dom, d] of Object.entries(ATLAS.points)) {{
    sg.fillStyle = DCOLS[dom] || "#94a3b8"; sg.globalAlpha = 0.25;
    for (let i = 0; i < d.x_hit.length; i += 2) {{
      const px = ((d.x_hit[i] + 2.2) / 7.2) * W;
      const py = H - ((d.y_vis[i] + 2.5) / 9.2) * H;
      sg.fillRect(px, py, 2.2, 2.2);
    }}
  }}
  sg.globalAlpha = 1.0;
  // Live MetaMoog Operating Point on the 247-song manifold!
  const mx = (0.16 + 0.56 * M.hit + 0.24 * M.sellout) * W;
  const my = H - (0.14 + 0.74 * M.edgy * (1.0 - 0.45 * M.sellout)) * H;
  sg.strokeStyle = M.guard ? "#38bdf8" : "#ef4444";
  sg.lineWidth = 2;
  sg.beginPath(); sg.arc(mx, my, 6 * window.devicePixelRatio, 0, Math.PI * 2); sg.stroke();
  // Live Waveform
  if (analyser) {{
    const buf = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteTimeDomainData(buf);
    sg.strokeStyle = "#f59e0b"; sg.lineWidth = 1.6 * window.devicePixelRatio;
    sg.beginPath();
    for (let i = 0; i < buf.length; i++) {{
      const x = (i / (buf.length - 1)) * W;
      const y = H * 0.5 + ((buf[i] - 128) / 128.0) * (H * 0.42);
      if (i === 0) sg.moveTo(x, y); else sg.lineTo(x, y);
    }}
    sg.stroke();
  }}
  requestAnimationFrame(drawScope);
}}
renderReadouts();
drawScope();
</script>
</body>
</html>
"""

with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(HTML)
print(f"BUILT METAMOOG MODEL KN-247 ({len(HTML):,} bytes) -> {HTML_PATH}", flush=True)
"""
"""
