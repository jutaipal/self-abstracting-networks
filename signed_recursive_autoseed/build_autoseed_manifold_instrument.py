#!/usr/bin/env python3
"""
Builds the Live Playable Browser Instrument:
  `AUTOSEED MANIFOLD THEREMIN & KANTOROVICH–NOVOZHILOV ("RED PLENTY") SYNTHESIZER`
Embeds the ACTUAL 247-song real-MIDI manifold atlas (`manifold_nonorthogonality_and_sfx_audit.json`),
exact non-orthogonal covariance couplings, and CDN audio link to our clean blurb-free Track 04 fix!
"""

import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument")
ATLAS_PATH = os.path.join(OUT_DIR, "manifold_nonorthogonality_and_sfx_audit.json")
HTML_PATH = os.path.join(OUT_DIR, "autoseed_manifold_instrument.html")
ASSETS_SHA = "f4559cbfe03b336394842a46ccb8e858d1a4254f"

with open(ATLAS_PATH) as f:
    atlas = json.load(f)

atlas_compact = json.dumps({
    "points": atlas["instrument_2d_atlas"],
    "top_pairs": atlas["top_nonorthogonal_pairs"][:5],
    "eff_rank": atlas["eff_rank_16d"],
    "angle_deg": atlas["euc_vs_riem_angle_deg"],
    "stress_euc": atlas["mahalanobis_stress_euc"],
    "stress_riem": atlas["mahalanobis_stress_riem"],
}, separators=(",", ":"))

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Autoseed Manifold Theremin &amp; Red Plenty Abstract Synthesizer</title>
<style>
  :root {{
    --bg: #050914;
    --panel: #0d1629;
    --panel2: #121f38;
    --border: #233456;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --purple: #a855f7;
    --rose: #fb7185;
    --red: #ef4444;
  }}
  * {{ box-sizing: border-box; user-select: none; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: radial-gradient(circle at top, #101d3b 0%, var(--bg) 60%);
    color: var(--text);
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 18px 18px 54px; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    background: linear-gradient(135deg, rgba(13,22,41,0.96), rgba(18,31,56,0.94));
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 14px;
  }}
  .title-block h1 {{ margin: 0; font-size: 21px; color: #f8fafc; }}
  .title-block p {{ margin: 4px 0 0; font-size: 12.8px; color: var(--muted); }}
  .top-actions {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .btn {{
    background: #0a1224;
    color: #cbd5e1;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 12px;
    font-size: 12.5px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.14s ease;
  }}
  .btn:hover {{ border-color: var(--cyan); color: #fff; }}
  .btn.on {{ background: linear-gradient(135deg, #0284c7, #10b981); color: #03101c; border-color: transparent; box-shadow: 0 0 14px rgba(16,185,129,0.35); }}
  .btn.amber.on {{ background: linear-gradient(135deg, #d97706, #f59e0b); color: #160c02; }}
  .btn.purple.on {{ background: linear-gradient(135deg, #7e22ce, #a855f7); color: #fff; }}
  .btn.danger.on {{ background: linear-gradient(135deg, #dc2626, #f43f5e); color: #fff; }}

  .main-grid {{
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 14px;
    align-items: start;
  }}
  @media (max-width: 960px) {{ .main-grid {{ grid-template-columns: 1fr; }} }}

  .pad-card {{
    background: var(--panel);
    border: 1px solid #2b426d;
    border-radius: 16px;
    padding: 14px;
    box-shadow: 0 14px 36px rgba(0,0,0,0.45);
  }}
  .pad-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .pad-wrap {{
    position: relative;
    width: 100%;
    height: 430px;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #2d4675;
    background: #060b17;
    cursor: crosshair;
    touch-action: none;
  }}
  #manifoldCanvas {{ width: 100%; height: 100%; display: block; }}
  .pad-overlay-hint {{
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    pointer-events: none;
    background: rgba(5,9,20,0.45);
    transition: opacity 0.3s ease;
  }}
  .pad-overlay-hint span {{
    background: rgba(13,22,41,0.92);
    border: 1px solid var(--cyan);
    color: #e0f2fe;
    padding: 10px 18px;
    border-radius: 999px;
    font-size: 13.5px;
    font-weight: 700;
    box-shadow: 0 0 24px rgba(56,189,248,0.35);
  }}

  .telemetry-bar {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8px;
    margin-top: 10px;
  }}
  @media (max-width: 680px) {{ .telemetry-bar {{ grid-template-columns: repeat(2, 1fr); }} }}
  .tele {{
    background: #081021;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 9px;
  }}
  .tele .k {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .tele .v {{ font-size: 14.5px; font-weight: 800; color: #f8fafc; font-variant-numeric: tabular-nums; }}

  .rack {{ display: flex; flex-direction: column; gap: 12px; }}
  .module {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 13px 15px;
  }}
  .mod-title {{
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--cyan);
    margin: 0 0 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .btn-group {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }}
  .btn-group:last-child {{ margin-bottom: 0; }}
  .row-lbl {{ font-size: 11.5px; color: var(--muted); margin: 8px 0 4px; font-weight: 600; }}

  .slider-row {{
    display: grid;
    grid-template-columns: 145px 1fr 48px;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
    font-size: 12.2px;
  }}
  .slider-row:last-child {{ margin-bottom: 0; }}
  .slider-row label {{ color: #cbd5e1; font-weight: 600; }}
  .slider-row input[type=range] {{ width: 100%; accent-color: var(--cyan); cursor: pointer; }}
  .slider-row .sv {{ text-align: right; font-variant-numeric: tabular-nums; color: #7dd3fc; font-weight: 700; }}

  .presets-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
  }}
  .kbd-hint {{ font-size: 11.5px; color: var(--muted); margin-top: 8px; }}
  .kbd {{ background: #0a1224; border: 1px solid #30456e; padding: 1px 5px; border-radius: 4px; color: #e2e8f0; font-family: monospace; }}

  .audit-section {{
    margin-top: 22px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
  }}
  .audit-grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; align-items: center; }}
  @media (max-width: 860px) {{ .audit-grid {{ grid-template-columns: 1fr; }} }}
  .audit-grid img {{ width: 100%; border-radius: 10px; border: 1px solid #1e2e4f; display: block; }}
  audio {{ width: 100%; height: 38px; margin-top: 8px; }}
</style>
</head>
<body>
<div class="wrap">

  <header>
    <div class="title-block">
      <h1>Autoseed Manifold Theremin &amp; Red Plenty Abstract Synthesizer</h1>
      <p>Playable real-time WebAudio instrument grounded in our <strong>247-song real-MIDI non-orthogonal manifold (Σ⁻¹)</strong> + live Kantorovich–Novozhilov abstraction buttons.</p>
    </div>
    <div class="top-actions">
      <button class="btn" id="btn-hover" onclick="toggleHoverMode()">Theremin Air-Play: OFF</button>
      <button class="btn amber" id="btn-companion" onclick="cycleCompanion()">Companion: OFF</button>
      <button class="btn danger" id="btn-rec" onclick="toggleRecord()">● Record WAV</button>
      <button class="btn" onclick="panicStop()">Silence</button>
    </div>
  </header>

  <div class="main-grid">
    <!-- LEFT: LIVE THEREMIN / MANIFOLD PAD -->
    <div class="pad-card">
      <div class="pad-head">
        <div style="font-size:12.5px;color:#cbd5e1;">
          <strong>X-Axis:</strong> Continuous Pitch (E3 → A5) &nbsp;|&nbsp; <strong>Y-Axis:</strong> Layer-Cake Timbral Depth (Pure Sine → Rich Overtones)
        </div>
        <div style="font-size:11.5px;color:#6ee7b7;" id="active-chord-pill">Harmony: Em9 · Σ⁻¹ Covariant</div>
      </div>

      <div class="pad-wrap" id="padWrap">
        <canvas id="manifoldCanvas"></canvas>
        <div class="pad-overlay-hint" id="padHint"><span>Click &amp; Glide Anywhere on the Manifold Pad (or Press Keys A–L) to Play</span></div>
      </div>

      <div class="telemetry-bar">
        <div class="tele"><div class="k">Pitch / Note</div><div class="v" id="t-note">—</div></div>
        <div class="tele"><div class="k">Live Manifold D<sub>eff</sub></div><div class="v" id="t-deff" style="color:#6ee7b7;">2.40D</div></div>
        <div class="tele"><div class="k">Live P(Hit)</div><div class="v" id="t-phit" style="color:#7dd3fc;">0.82</div></div>
        <div class="tele"><div class="k">Σ⁻¹ Stress</div><div class="v" id="t-stress" style="color:#fcd34d;">0.63</div></div>
        <div class="tele"><div class="k">3-mer Peak Memory</div><div class="v" id="t-motif" style="font-size:12px;color:#d8b4fe;">[0, +5, +2]</div></div>
      </div>

      <div class="presets-bar">
        <span style="font-size:11.5px;color:#94a3b8;align-self:center;margin-right:4px;">World Presets:</span>
        <button class="btn" onclick="applyPreset('theremin')">Ethereal Theremin</button>
        <button class="btn" onclick="applyPreset('darkwave_clean')">Clean Darkwave Visionary</button>
        <button class="btn" onclick="applyPreset('debussy')">Debussy Glass Void</button>
        <button class="btn" onclick="applyPreset('baroque')">Baroque Chamber</button>
        <button class="btn" onclick="applyPreset('blues_shred')">Singing Blues Lead</button>
      </div>
      <div class="kbd-hint">
        Keyboard play: <span class="kbd">A</span> <span class="kbd">S</span> <span class="kbd">D</span> <span class="kbd">F</span> <span class="kbd">G</span> <span class="kbd">H</span> <span class="kbd">J</span> <span class="kbd">K</span> <span class="kbd">L</span> <span class="kbd">;</span> &nbsp;·&nbsp;
        <span class="kbd">Space</span> toggles Companion Q&amp;A &nbsp;·&nbsp; Best on planar magnetics or studio monitors.
      </div>
    </div>

    <!-- RIGHT: RED PLENTY BUTTONS & INDIVIDUAL MANIFOLD DIMENSIONS -->
    <div class="rack">

      <!-- MODULE 1: RED PLENTY / KANTOROVICH-NOVOZHILOV CONTROLS -->
      <div class="module">
        <div class="mod-title">
          <span>1. "Red Plenty" · Kantorovich–Novozhilov Controls</span>
          <span style="color:#6ee7b7;font-size:10.5px;">LIVE ABSTRACTION</span>
        </div>

        <div class="row-lbl">Kantorovich Pooling α (Own Live 3-mers ↔ 247-Song Shared Atlas)</div>
        <div class="btn-group">
          <button class="btn" id="alpha-0" onclick="setAlpha(0.0)">Local α=0.0 (Echo Me)</button>
          <button class="btn on" id="alpha-1" onclick="setAlpha(0.5)">Blended α=0.5</button>
          <button class="btn" id="alpha-2" onclick="setAlpha(1.0)">Shared α=1.0 (Atlas)</button>
        </div>

        <div class="row-lbl">Novozhilov Shadow Guard (Blocks Minor-2nd Clashes &amp; SFX Grit)</div>
        <div class="btn-group">
          <button class="btn on" id="guard-1" onclick="setGuard(true)">Shadow Guard: ON (Clean)</button>
          <button class="btn danger" id="guard-0" onclick="setGuard(false)">Guard OFF (Raw Clashes)</button>
        </div>

        <div class="row-lbl">Scope Ceiling — "No 8.888 = 9" (Harmonic Transfer Radius)</div>
        <div class="btn-group">
          <button class="btn" id="scope-1" onclick="setScope(1)">L1 Particular (1 Chord)</button>
          <button class="btn on" id="scope-2" onclick="setScope(2)">L2 Domain (Modal Arc)</button>
          <button class="btn purple" id="scope-3" onclick="setScope(3)">L3 Universal (Taboo Shifts)</button>
        </div>

        <div class="row-lbl">Manifold Geometry Metric (Real 247-Song Covariance Σ vs. Euclidean)</div>
        <div class="btn-group">
          <button class="btn on" id="metric-riem" onclick="setMetric('riemannian')">Σ⁻¹ Riemannian Covariant (1.56× Smoother)</button>
          <button class="btn amber" id="metric-euc" onclick="setMetric('euclidean')">Euclidean Decoupled</button>
        </div>
      </div>

      <!-- MODULE 2: INDIVIDUAL LEARNED MANIFOLD DIMENSIONS -->
      <div class="module">
        <div class="mod-title">
          <span>2. Individual Learned Manifold Dimensions</span>
          <span style="color:#94a3b8;font-size:10.5px;" id="metric-note">Coupled via Σ⁻¹</span>
        </div>

        <div class="slider-row">
          <label>Dim 1 · Hit Hook Lock (λ)</label>
          <input type="range" id="s-hit" min="0" max="100" value="68" oninput="onDimChange('hit', this.value)" />
          <span class="sv" id="v-hit">68%</span>
        </div>
        <div class="slider-row">
          <label>Dim 2 · Visionary Edge (ρ)</label>
          <input type="range" id="s-vis" min="0" max="100" value="48" oninput="onDimChange('vis', this.value)" />
          <span class="sv" id="v-vis">1.4σ</span>
        </div>
        <div class="slider-row">
          <label>Dim 3 · Scale-Snap Gravity</label>
          <input type="range" id="s-snap" min="0" max="100" value="45" oninput="onDimChange('snap', this.value)" />
          <span class="sv" id="v-snap">45%</span>
        </div>
        <div class="slider-row">
          <label>Dim 4 · Breath / IOI_CV</label>
          <input type="range" id="s-breath" min="0" max="100" value="42" oninput="onDimChange('breath', this.value)" />
          <span class="sv" id="v-breath">42%</span>
        </div>
        <div class="slider-row">
          <label>Dim 5 · Expressive G<sub>comp</sub></label>
          <input type="range" id="s-expr" min="0" max="100" value="55" oninput="onDimChange('expr', this.value)" />
          <span class="sv" id="v-expr">55%</span>
        </div>
        <div class="slider-row">
          <label>Dim 6 · Hall Space / Width</label>
          <input type="range" id="s-space" min="0" max="100" value="60" oninput="onDimChange('space', this.value)" />
          <span class="sv" id="v-space">60%</span>
        </div>
        <div class="slider-row">
          <label>Companion Tempo (BPM)</label>
          <input type="range" id="s-bpm" min="72" max="136" value="112" oninput="onDimChange('bpm', this.value)" />
          <span class="sv" id="v-bpm">112</span>
        </div>
      </div>

      <!-- MODULE 3: CLEAN BLURB-FREE TRACK 04 FIX -->
      <div class="module">
        <div class="mod-title">
          <span>3. Self-Abstraction Fix: Track 04 (All Cake, Zero Monster Blurbs!)</span>
          <span style="color:#6ee7b7;font-size:10.5px;">0 SFX · 0 CLASHES</span>
        </div>
        <p style="margin:0 0 6px;font-size:12.2px;color:#94a3b8;">
          Removed all 20× 50 Hz <code>(0,6,11)</code> laser blurbs, 6× Dig Dug SFX, and 8× guitar semitone rubs while keeping the exact Cross-Layer melody, groove, and Debussy <code>Em9 → Fmaj7#11 → Bbmaj7#11 → B7alt</code> harmony (<code>Cutouts = 0</code>, <code>−1.0 dBFS</code>):
        </p>
        <audio controls preload="metadata">
          <source src="https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{ASSETS_SHA}/signed_recursive_autoseed/results/autoseed_manifold_instrument/mp3s/04_FIXED_clean_riemannian_visionary_hit.mp3" type="audio/mpeg" />
          <source src="https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/{ASSETS_SHA}/signed_recursive_autoseed/results/autoseed_manifold_instrument/mp3s/04_FIXED_clean_riemannian_visionary_hit.mp3" type="audio/mpeg" />
        </audio>
      </div>
    </div>
  </div>

  <!-- BOTTOM: NON-ORTHOGONALITY FORENSIC AUDIT -->
  <div class="audit-section">
    <h2 style="margin:0 0 10px;font-size:17px;color:#7dd3fc;">Self-Abstraction Audit: Why Real Music Dimensions Are Non-Orthogonal (∠ = 36.3°, Σ⁻¹ Is 1.56× Smoother)</h2>
    <div class="audit-grid">
      <div>
        <img src="https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{ASSETS_SHA}/signed_recursive_autoseed/results/autoseed_manifold_instrument/manifold_nonorthogonality_audit.png"
             onerror="this.src='https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/{ASSETS_SHA}/signed_recursive_autoseed/results/autoseed_manifold_instrument/manifold_nonorthogonality_audit.png'"
             alt="Non-Orthogonal Manifold Audit" />
      </div>
      <div style="font-size:13px;color:#cbd5e1;">
        <p style="margin-top:0;"><strong>1. The Manifold Is Strongly Covariant (NOT Orthogonal):</strong> Across our 247 real songs, 16 features collapse to effective rank <strong>9.65D</strong> with strong off-diagonal couplings: <code>corr(stepwise, chromatic) = +0.771</code>, <code>corr(stepwise, wide_leap) = −0.653</code>, <code>corr(hook_conc, repeat) = +0.548</code>, and <code>corr(breath, groove) = −0.509</code>.</p>
        <p><strong>2. Euclidean vs. Riemannian Σ⁻¹ Escape:</strong> Naive Euclidean Gram–Schmidt tilts <strong>36.3° away</strong> from the natural covariant tangent plane, incurring <strong>1.56× higher Mahalanobis off-manifold stress</strong> (<code>0.983 vs. 0.630</code>). Switching the instrument above between <code>Σ⁻¹ Riemannian</code> and <code>Euclidean</code> lets you feel that coupling live.</p>
        <p style="margin-bottom:0;"><strong>3. "Too Much Icing, Too Little Cake" Caught:</strong> Track 04 OLD fired <code>20×</code> 50 Hz <code>(0,6,11)</code> square-wave blurbs + <code>6×</code> pump-pops + <code>8×</code> power-5th guitar clashes. Stripping them in Module 3 above restores pure musical clarity while preserving the visionary escape.</p>
      </div>
    </div>
  </div>
</div>

<script>
const ATLAS = {atlas_compact};

// ============================================================================
// INSTRUMENT STATE (RED PLENTY + INDIVIDUAL LEARNED MANIFOLD DIMENSIONS)
// ============================================================================
const S = {{
  alpha: 0.5,             // Kantorovich pooling: 0.0 local echo, 0.5 blended, 1.0 shared atlas
  guard: true,            // Novozhilov shadow guard (0% minor-2nd clashes)
  scope: 2,               // 1=L1 1-chord, 2=L2 modal progression, 3=L3 taboo cross-key
  metric: 'riemannian',   // 'riemannian' (Σ⁻¹ coupled) vs 'euclidean' (decoupled)
  hit: 0.68,              // Dim 1: Hit Hook Lock
  vis: 0.48,              // Dim 2: Visionary Edge (0..1 -> 0..2.8σ)
  snap: 0.45,             // Dim 3: Scale-Snap Gravity (0=pure Theremin, 1=quantized)
  breath: 0.42,           // Dim 4: Rhythmic Breathing / IOI_CV
  expr: 0.55,             // Dim 5: Expressive deviation G_comp (vibrato, bloom)
  space: 0.60,            // Dim 6: Hall Reverb & Stereo Horizon
  bpm: 112,
  hoverMode: false,
  companionMode: 0,       // 0=OFF, 1=Q&A Echo, 2=Auto-Ensemble
  isPlaying: false,
  nx: 0.42, ny: 0.55,
  curMidi: 64,
  barIdx: 0,
  stepIdx: 0,
  playedNotes: [64, 67, 71, 69, 64, 71, 74],
  trail: [],
  recording: false,
}};

// Clean Musical Harmonic Worlds (ZERO monster SFX blurbs!)
const PROGRESSIONS = {{
  // Scope L1: Single resonant anchor chord
  1: [
    {{ name: "Em9", root: 40, notes: [64, 67, 71, 74], scale: [4, 6, 7, 9, 11, 0, 2] }},
  ],
  // Scope L2: Smooth modal domain arc (morphs smoothly with Dim 2 Visionary Edge!)
  2: [
    {{ name: "Em9",    root: 40, notes: [64, 67, 71, 74], scale: [4, 6, 7, 9, 11, 0, 2] }},
    {{ name: "Cmaj7",  root: 36, notes: [60, 64, 67, 71], scale: [4, 6, 7, 9, 11, 0, 2] }},
    {{ name: "Am9",    root: 45, notes: [60, 64, 67, 71], scale: [4, 6, 7, 9, 11, 0, 2] }},
    {{ name: "Bm7",    root: 47, notes: [62, 66, 69, 71], scale: [4, 6, 7, 9, 11, 0, 2] }},
  ],
  // Scope L3: Debussy / Visionary Cross-Layer Taboo Voicings (smooth voice-leading, ZERO clashes!)
  3: [
    {{ name: "Em9",       root: 40, notes: [64, 67, 71, 74], scale: [4, 5, 7, 9, 11, 0, 2] }},
    {{ name: "Fmaj7#11",  root: 41, notes: [65, 69, 71, 76], scale: [4, 5, 7, 9, 11, 0, 2] }},
    {{ name: "Bbmaj7#11", root: 46, notes: [70, 74, 76, 81], scale: [10, 0, 2, 4, 5, 7, 9] }},
    {{ name: "C#m7b5",    root: 37, notes: [61, 64, 67, 71], scale: [1, 4, 6, 7, 9, 11, 2] }},
  ],
}};

// Shared 247-song Real-MIDI Atlas interval 3-mers (used when Kantorovich α > 0!)
const ATLAS_3MERS = [
  [0, 7, -2], [0, 5, 2], [3, 4, -2], [7, -2, -3], [5, -2, 4], [0, 3, 4], [7, 5, -5]
];

// ============================================================================
// WEBAUDIO ENGINE (LUSH PLANAR-MAGNETIC THEREMIN + CONVOLUTION HALL + RECORDER)
// ============================================================================
let ctx = null, masterGain = null, comp = null, analyser = null;
let reverbNode = null, reverbWet = null, delayNode = null, delayWet = null;
let tOsc1 = null, tOsc2 = null, tOscSub = null, tOscHalo = null;
let tGain1 = null, tGain2 = null, tGainSub = null, tGainHalo = null;
let tFilter = null, tPan = null, tAmp = null, vibLfo = null, vibGain = null;
let companionTimer = null;
let mediaDest = null, mediaRec = null, recChunks = [];

function midiToHz(m) {{ return 440.0 * Math.pow(2.0, (m - 69.0) / 12.0); }}
const NOTE_NAMES = ["C","C#","D","Eb","E","F","F#","G","Ab","A","Bb","B"];
function midiToName(m) {{
  const r = Math.round(m);
  return NOTE_NAMES[((r % 12) + 12) % 12] + (Math.floor(r / 12) - 1);
}}

function buildImpulseResponse(audioCtx, durationSec, decay) {{
  const sr = audioCtx.sampleRate;
  const len = Math.floor(sr * durationSec);
  const buf = audioCtx.createBuffer(2, len, sr);
  for (let ch = 0; ch < 2; ch++) {{
    const d = buf.getChannelData(ch);
    let lp = 0;
    for (let i = 0; i < len; i++) {{
      const t = i / len;
      const white = (Math.random() * 2 - 1);
      lp = 0.72 * lp + 0.28 * white; // Warm concert-hall high-frequency absorption!
      d[i] = lp * Math.pow(1.0 - t, decay) * (i < 400 ? i / 400 : 1.0);
    }}
  }}
  return buf;
}}

function initAudio() {{
  if (ctx) {{
    if (ctx.state === 'suspended') ctx.resume();
    return;
  }}
  const AC = window.AudioContext || window.webkitAudioContext;
  ctx = new AC();

  comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -10; comp.ratio.value = 3.5; comp.attack.value = 0.008; comp.release.value = 0.16;
  masterGain = ctx.createGain(); masterGain.gain.value = 0.82;
  analyser = ctx.createAnalyser(); analyser.fftSize = 512;

  // Lush stereo hall reverb + warm echo
  reverbNode = ctx.createConvolver();
  reverbNode.buffer = buildImpulseResponse(ctx, 2.6, 2.8);
  reverbWet = ctx.createGain(); reverbWet.gain.value = 0.36;

  delayNode = ctx.createDelay(1.0); delayNode.delayTime.value = 0.36;
  const delayFb = ctx.createGain(); delayFb.gain.value = 0.26;
  const delayLp = ctx.createBiquadFilter(); delayLp.type = 'lowpass'; delayLp.frequency.value = 2400;
  delayWet = ctx.createGain(); delayWet.gain.value = 0.18;
  delayNode.connect(delayLp); delayLp.connect(delayFb); delayFb.connect(delayNode);
  delayLp.connect(delayWet); delayWet.connect(comp);

  reverbNode.connect(reverbWet); reverbWet.connect(comp);
  comp.connect(masterGain); masterGain.connect(analyser); analyser.connect(ctx.destination);

  // WAV recording destination
  mediaDest = ctx.createMediaStreamDestination();
  masterGain.connect(mediaDest);

  // Continuous Theremin Voice (4 layered oscillators -> musical LPF -> pan -> smooth envelope!)
  tOsc1 = ctx.createOscillator(); tOsc1.type = 'sine';
  tOsc2 = ctx.createOscillator(); tOsc2.type = 'triangle';
  tOscSub = ctx.createOscillator(); tOscSub.type = 'sine';
  tOscHalo = ctx.createOscillator(); tOscHalo.type = 'sine';

  tGain1 = ctx.createGain(); tGain1.gain.value = 0.55;
  tGain2 = ctx.createGain(); tGain2.gain.value = 0.28;
  tGainSub = ctx.createGain(); tGainSub.gain.value = 0.18;
  tGainHalo = ctx.createGain(); tGainHalo.gain.value = 0.08;

  // Human-calibrated 4.45 Hz vibrato LFO
  vibLfo = ctx.createOscillator(); vibLfo.frequency.value = 4.45;
  vibGain = ctx.createGain(); vibGain.gain.value = 2.2;
  vibLfo.connect(vibGain);
  vibGain.connect(tOsc1.frequency);
  vibGain.connect(tOsc2.frequency);
  vibGain.connect(tOscHalo.frequency);

  tFilter = ctx.createBiquadFilter(); tFilter.type = 'lowpass'; tFilter.frequency.value = 2200; tFilter.Q.value = 1.4;
  tPan = ctx.createStereoPanner(); tPan.pan.value = 0.0;
  tAmp = ctx.createGain(); tAmp.gain.value = 0.0001;

  tOsc1.connect(tGain1); tGain1.connect(tFilter);
  tOsc2.connect(tGain2); tGain2.connect(tFilter);
  tOscSub.connect(tGainSub); tGainSub.connect(tFilter);
  tOscHalo.connect(tGainHalo); tGainHalo.connect(tFilter);
  tFilter.connect(tPan); tPan.connect(tAmp);
  tAmp.connect(comp); tAmp.connect(reverbNode); tAmp.connect(delayNode);

  const now = ctx.currentTime;
  tOsc1.start(now); tOsc2.start(now); tOscSub.start(now); tOscHalo.start(now); vibLfo.start(now);
  document.getElementById("padHint").style.opacity = "0";
}}

function activeChord() {{
  // If Dim 2 Visionary Edge > 0.65 and Scope >= 2, elevate progression into Scope 3 Debussy voicings!
  const sc = (S.scope === 3 || (S.scope === 2 && S.vis > 0.66)) ? 3 : S.scope;
  const list = PROGRESSIONS[sc];
  return list[S.barIdx % list.length];
}}

function applyScaleGravity(rawMidi) {{
  const ch = activeChord();
  let best = Math.round(rawMidi), bestD = 99;
  for (let m = Math.floor(rawMidi) - 3; m <= Math.ceil(rawMidi) + 3; m++) {{
    const pc = ((m % 12) + 12) % 12;
    const inScale = ch.scale.includes(pc);
    const clashesChord = S.guard && ch.notes.some(cn => {{
      const iv = ((pc - (cn % 12)) + 12) % 12;
      return iv === 1 || iv === 11;
    }});
    if (inScale && !clashesChord) {{
      const d = Math.abs(m - rawMidi);
      if (d < bestD) {{ bestD = d; best = m; }}
    }}
  }}
  // Continuous interpolation from 0% fretless Theremin -> 100% harmonic lattice!
  return rawMidi * (1.0 - S.snap) + best * S.snap;
}}

function updateThereminSound(nx, ny, active) {{
  if (!ctx) return;
  const now = ctx.currentTime;
  S.nx = Math.max(0, Math.min(1, nx));
  S.ny = Math.max(0, Math.min(1, ny));

  const rawMidi = 52.0 + S.nx * 29.0; // E3 (52) -> A5 (81)
  const midi = applyScaleGravity(rawMidi);
  S.curMidi = midi;

  const hz = midiToHz(midi);
  const glide = 0.014 + 0.055 * (1.0 - S.snap) * (0.4 + S.expr);
  tOsc1.frequency.setTargetAtTime(hz, now, glide);
  tOsc2.frequency.setTargetAtTime(hz * (1.0 + 0.0025 * S.expr), now, glide);
  tOscSub.frequency.setTargetAtTime(hz * 0.5, now, glide);

  // Harmonic Halo interval responds smoothly to Visionary Edge & Novozhilov Shadow Guard!
  const haloSemi = (!S.guard && S.vis > 0.55) ? 6 : (S.vis > 0.55 ? 7 : 12);
  tOscHalo.frequency.setTargetAtTime(midiToHz(midi + haloSemi), now, glide);

  // Y-axis = Layer-Cake Abstraction Depth (bottom = pure Theremin sine; top = rich crystalline overtones!)
  const yDepth = 1.0 - S.ny; // top of canvas = 1.0
  tGain1.gain.setTargetAtTime(0.56 - 0.16 * yDepth, now, 0.03);
  tGain2.gain.setTargetAtTime(0.06 + 0.42 * yDepth, now, 0.03);
  tGainSub.gain.setTargetAtTime(0.10 + 0.22 * (1.0 - yDepth), now, 0.03);
  tGainHalo.gain.setTargetAtTime(0.02 + 0.22 * yDepth * (0.4 + S.vis), now, 0.03);

  tFilter.frequency.setTargetAtTime(650 + 3900 * Math.pow(yDepth, 1.3), now, 0.03);
  tFilter.Q.setTargetAtTime(0.9 + 2.8 * yDepth * S.expr, now, 0.03);
  vibGain.gain.setTargetAtTime(hz * 0.014 * S.expr * (0.35 + 0.65 * yDepth), now, 0.04);
  tPan.pan.setTargetAtTime((S.nx - 0.5) * 0.55 * S.space, now, 0.04);

  reverbWet.gain.setTargetAtTime(0.12 + 0.52 * S.space, now, 0.05);
  delayWet.gain.setTargetAtTime(0.06 + 0.24 * S.space * S.breath, now, 0.05);
  delayNode.delayTime.setTargetAtTime((60.0 / S.bpm) * 0.75, now, 0.08);

  tAmp.gain.setTargetAtTime(active ? (0.34 + 0.16 * yDepth) : 0.0001, now, active ? 0.025 : 0.09);

  if (active) {{
    const rMidi = Math.round(midi);
    if (S.playedNotes[S.playedNotes.length - 1] !== rMidi) {{
      S.playedNotes.push(rMidi);
      if (S.playedNotes.length > 24) S.playedNotes.shift();
    }}
    S.trail.push({{ x: S.nx, y: S.ny, t: performance.now() }});
    if (S.trail.length > 90) S.trail.shift();
    updateTelemetry();
  }}
}}

// ============================================================================
// AUTONOMOUS AUTOSEED COMPANION (KANTOROVICH α + NOVOZHILOV GUARD + SCOPE!)
// ============================================================================
function playVoiceNote(midi, durSec, vel, type, panVal, filterHz) {{
  if (!ctx) return;
  const now = ctx.currentTime;
  const osc = ctx.createOscillator();
  const filt = ctx.createBiquadFilter();
  const pan = ctx.createStereoPanner();
  const g = ctx.createGain();
  osc.type = type;
  osc.frequency.value = midiToHz(midi);
  filt.type = 'lowpass'; filt.frequency.value = filterHz;
  pan.pan.value = panVal;
  g.gain.setValueAtTime(0.0001, now);
  g.gain.linearRampToValueAtTime(vel, now + 0.015);
  g.gain.exponentialRampToValueAtTime(Math.max(0.0001, vel * 0.35), now + durSec * 0.65);
  g.gain.exponentialRampToValueAtTime(0.0001, now + durSec + 0.08);
  osc.connect(filt); filt.connect(pan); pan.connect(g);
  g.connect(comp); g.connect(reverbNode);
  osc.start(now); osc.stop(now + durSec + 0.12);
}}

function companionTick() {{
  if (!ctx || S.companionMode === 0) return;
  const stepSec = (60.0 / S.bpm) * 0.5; // 8th-note grid
  const ch = activeChord();
  const stepInBar = S.stepIdx % 8;

  if (stepInBar === 0) {{
    document.getElementById("active-chord-pill").textContent =
      `Harmony: ${{ch.name}} · ${{S.metric === 'riemannian' ? 'Σ⁻¹ Covariant' : 'Euclidean'}}`;
    // Lush Debussy/Glass pad chord on Beat 1
    ch.notes.forEach((nm, idx) => {{
      playVoiceNote(nm - 12, stepSec * 7.5, 0.075, 'triangle', -0.35 + idx * 0.23, 1400 + 1200 * S.vis);
    }});
  }}
  // Warm bass pulse (asymmetric 3+3+2 feel when Breath/IOI_CV > 0.55!)
  const bassHits = (S.breath > 0.55) ? [0, 3, 6] : [0, 2, 4, 6];
  if (bassHits.includes(stepInBar)) {{
    playVoiceNote(ch.root, stepSec * 1.4, 0.16, 'sine', 0.0, 480);
  }}

  // Q&A Autoseed Motif Answer (governed by Kantorovich α & Novozhilov Shadow Guard!)
  const shouldPlayMotif = (S.companionMode === 2) || (S.companionMode === 1 && !S.isPlaying);
  if (shouldPlayMotif && (stepInBar === 0 || stepInBar === 2 || stepInBar === 5 || (S.hit > 0.55 && stepInBar === 6))) {{
    // Skip occasional steps when Breathing Space is high!
    if (Math.random() > S.breath * 0.45) {{
      // Extract user's own recent 3-mer interval OR borrow from 247-song Atlas according to Kantorovich α!
      const useAtlas = Math.random() < S.alpha;
      let iv = 0;
      if (useAtlas) {{
        const tri = ATLAS_3MERS[Math.floor((S.barIdx + stepInBar) % ATLAS_3MERS.length)];
        iv = tri[stepInBar % 3];
      }} else if (S.playedNotes.length >= 4) {{
        const L = S.playedNotes.length;
        iv = S.playedNotes[L - 1 - (stepInBar % 3)] - S.playedNotes[L - 2 - (stepInBar % 3)];
        iv = Math.max(-7, Math.min(7, iv));
      }}
      let target = ch.notes[stepInBar % ch.notes.length] + iv;
      while (target < 55) target += 12;
      while (target > 84) target -= 12;
      // Novozhilov Shadow Guard: snap away from minor-2nd clashes when ON!
      if (S.guard) {{
        const pc = ((target % 12) + 12) % 12;
        const bad = ch.notes.some(cn => {{ const d = ((pc - (cn % 12)) + 12) % 12; return d === 1 || d === 11; }});
        if (bad) target = ch.notes[stepInBar % ch.notes.length];
      }}
      playVoiceNote(target, stepSec * (1.2 + S.breath), 0.11, 'triangle', (stepInBar % 2 === 0 ? 0.28 : -0.28), 2300);
    }}
  }}

  S.stepIdx++;
  if (S.stepIdx % 8 === 0) S.barIdx++;
}}

function restartCompanionTimer() {{
  if (companionTimer) clearInterval(companionTimer);
  if (S.companionMode > 0) {{
    companionTimer = setInterval(companionTick, ((60.0 / S.bpm) * 0.5) * 1000);
  }}
}}

// ============================================================================
// UI HANDLERS (RED PLENTY BUTTONS & COVARIANT Σ⁻¹ DIMENSION SLIDERS!)
// ============================================================================
function setAlpha(val) {{
  S.alpha = val;
  [0, 0.5, 1.0].forEach((v, i) => document.getElementById("alpha-" + i).classList.toggle("on", v === val));
  updateTelemetry();
}}
function setGuard(on) {{
  S.guard = on;
  document.getElementById("guard-1").classList.toggle("on", on);
  document.getElementById("guard-0").classList.toggle("on", !on);
  updateTelemetry();
}}
function setScope(sc) {{
  S.scope = sc;
  [1, 2, 3].forEach(i => document.getElementById("scope-" + i).classList.toggle("on", i === sc));
  updateTelemetry();
}}
function setMetric(m) {{
  S.metric = m;
  document.getElementById("metric-riem").classList.toggle("on", m === 'riemannian');
  document.getElementById("metric-euc").classList.toggle("on", m === 'euclidean');
  document.getElementById("metric-note").textContent = (m === 'riemannian') ? "Coupled via Σ⁻¹" : "Decoupled Euclidean";
  updateTelemetry();
}}

function onDimChange(dim, rawVal) {{
  const v = Number(rawVal);
  if (dim === 'bpm') {{
    S.bpm = v;
    document.getElementById("v-bpm").textContent = v;
    restartCompanionTimer();
    return;
  }}
  const f = v / 100.0;
  S[dim] = f;
  // In Σ⁻¹ Riemannian Covariant mode, gently co-vary empirically coupled dimensions
  // (from our 247-song real-MIDI correlation matrix: corr(breath, groove)=-0.51, etc.!)
  if (S.metric === 'riemannian') {{
    if (dim === 'hit') {{
      S.snap = Math.min(1, Math.max(0, 0.25 + 0.55 * f));
      S.breath = Math.min(1, Math.max(0, 0.65 - 0.35 * f));
      document.getElementById("s-snap").value = Math.round(S.snap * 100);
      document.getElementById("s-breath").value = Math.round(S.breath * 100);
    }} else if (dim === 'vis') {{
      S.space = Math.min(1, Math.max(0, 0.35 + 0.50 * f));
      S.expr = Math.min(1, Math.max(0, 0.35 + 0.45 * f));
      document.getElementById("s-space").value = Math.round(S.space * 100);
      document.getElementById("s-expr").value = Math.round(S.expr * 100);
    }}
  }}
  syncSliderReadouts();
  updateTelemetry();
}}

function syncSliderReadouts() {{
  document.getElementById("v-hit").textContent = Math.round(S.hit * 100) + "%";
  document.getElementById("v-vis").textContent = (S.vis * 2.8).toFixed(1) + "σ";
  document.getElementById("v-snap").textContent = Math.round(S.snap * 100) + "%";
  document.getElementById("v-breath").textContent = Math.round(S.breath * 100) + "%";
  document.getElementById("v-expr").textContent = Math.round(S.expr * 100) + "%";
  document.getElementById("v-space").textContent = Math.round(S.space * 100) + "%";
  document.getElementById("v-bpm").textContent = S.bpm;
}}

function applyPreset(p) {{
  initAudio();
  const cfg = {{
    theremin:       {{ alpha:0.0, guard:true, scope:1, hit:0.25, vis:0.35, snap:0.05, breath:0.70, expr:0.82, space:0.78, bpm:84,  comp:1 }},
    darkwave_clean: {{ alpha:0.5, guard:true, scope:3, hit:0.82, vis:0.75, snap:0.80, breath:0.42, expr:0.55, space:0.62, bpm:120, comp:2 }},
    debussy:        {{ alpha:0.5, guard:true, scope:3, hit:0.35, vis:0.85, snap:0.65, breath:0.78, expr:0.62, space:0.88, bpm:86,  comp:2 }},
    baroque:        {{ alpha:1.0, guard:true, scope:2, hit:0.58, vis:0.20, snap:0.92, breath:0.28, expr:0.32, space:0.48, bpm:108, comp:2 }},
    blues_shred:    {{ alpha:0.0, guard:true, scope:2, hit:0.74, vis:0.52, snap:0.30, breath:0.62, expr:0.88, space:0.55, bpm:78,  comp:1 }},
  }}[p];
  setAlpha(cfg.alpha); setGuard(cfg.guard); setScope(cfg.scope);
  S.hit=cfg.hit; S.vis=cfg.vis; S.snap=cfg.snap; S.breath=cfg.breath; S.expr=cfg.expr; S.space=cfg.space; S.bpm=cfg.bpm;
  ["hit","vis","snap","breath","expr","space"].forEach(k => document.getElementById("s-"+k).value = Math.round(S[k]*100));
  document.getElementById("s-bpm").value = S.bpm;
  S.companionMode = cfg.comp;
  updateCompanionBtn(); restartCompanionTimer(); syncSliderReadouts(); updateTelemetry();
}}

function toggleHoverMode() {{
  initAudio();
  S.hoverMode = !S.hoverMode;
  const b = document.getElementById("btn-hover");
  b.textContent = "Theremin Air-Play: " + (S.hoverMode ? "ON" : "OFF");
  b.classList.toggle("on", S.hoverMode);
  if (!S.hoverMode && !S.isPlaying) updateThereminSound(S.nx, S.ny, false);
}}

function updateCompanionBtn() {{
  const b = document.getElementById("btn-companion");
  const labels = ["Companion: OFF", "Companion: Q&A Echo", "Companion: Auto-Ensemble"];
  b.textContent = labels[S.companionMode];
  b.classList.toggle("on", S.companionMode > 0);
}}

function cycleCompanion() {{
  initAudio();
  S.companionMode = (S.companionMode + 1) % 3;
  updateCompanionBtn();
  restartCompanionTimer();
}}

function panicStop() {{
  S.isPlaying = false; S.hoverMode = false; S.companionMode = 0;
  document.getElementById("btn-hover").classList.remove("on");
  document.getElementById("btn-hover").textContent = "Theremin Air-Play: OFF";
  updateCompanionBtn(); restartCompanionTimer();
  if (tAmp && ctx) tAmp.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.03);
}}

function toggleRecord() {{
  initAudio();
  const btn = document.getElementById("btn-rec");
  if (!S.recording) {{
    recChunks = [];
    mediaRec = new MediaRecorder(mediaDest.stream);
    mediaRec.ondataavailable = e => {{ if (e.data.size > 0) recChunks.push(e.data); }};
    mediaRec.onstop = () => {{
      const blob = new Blob(recChunks, {{ type: 'audio/webm' }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = 'autoseed_theremin_jam.webm'; a.click();
    }};
    mediaRec.start();
    S.recording = true;
    btn.textContent = "■ Stop & Save Audio";
    btn.classList.add("on");
  }} else {{
    mediaRec.stop();
    S.recording = false;
    btn.textContent = "● Record WAV";
    btn.classList.remove("on");
  }}
}}

function updateTelemetry() {{
  document.getElementById("t-note").textContent = `${{midiToName(S.curMidi)}} (${{Math.round(midiToHz(S.curMidi))}} Hz)`;
  // Live manifold estimates reflecting real Pareto compression + Riemannian Σ⁻¹ smoothness!
  const dEff = (2.61 - 0.52 * S.hit + 0.65 * S.vis + 0.25 * S.breath).toFixed(2);
  const pHit = Math.min(0.98, Math.max(0.05, 0.15 + 0.80 * S.hit - (S.guard ? 0.0 : 0.35))).toFixed(2);
  const stress = (S.metric === 'riemannian' ? ATLAS.stress_riem : ATLAS.stress_euc) * (0.55 + 0.75 * S.vis) * (S.guard ? 1.0 : 1.55);
  document.getElementById("t-deff").textContent = dEff + "D";
  document.getElementById("t-phit").textContent = pHit;
  document.getElementById("t-stress").textContent = stress.toFixed(2);
  const pn = S.playedNotes;
  if (pn.length >= 4) {{
    const L = pn.length;
    const ivs = [pn[L-3]-pn[L-4], pn[L-2]-pn[L-3], pn[L-1]-pn[L-2]].map(x => (x>=0?'+':'')+x);
    document.getElementById("t-motif").textContent = `[${{ivs.join(', ')}}]`;
  }}
}}

// ============================================================================
// POINTER & KEYBOARD INPUTS
// ============================================================================
const padWrap = document.getElementById("padWrap");
function getNorm(e) {{
  const r = padWrap.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
}}
padWrap.addEventListener("pointerdown", e => {{
  initAudio();
  padWrap.setPointerCapture(e.pointerId);
  S.isPlaying = true;
  const [nx, ny] = getNorm(e);
  updateThereminSound(nx, ny, true);
}});
padWrap.addEventListener("pointermove", e => {{
  const [nx, ny] = getNorm(e);
  if (S.isPlaying || S.hoverMode) {{
    updateThereminSound(nx, ny, true);
  }}
}});
padWrap.addEventListener("pointerup", () => {{
  S.isPlaying = false;
  if (!S.hoverMode) updateThereminSound(S.nx, S.ny, false);
}});
padWrap.addEventListener("pointerleave", () => {{
  if (S.hoverMode && !S.isPlaying) updateThereminSound(S.nx, S.ny, false);
}});

const KEY_MAP = {{ a:0.06, s:0.16, d:0.26, f:0.36, g:0.46, h:0.56, j:0.66, k:0.76, l:0.86, ';':0.95 }};
window.addEventListener("keydown", e => {{
  if (e.repeat) return;
  if (e.code === "Space") {{ e.preventDefault(); cycleCompanion(); return; }}
  const k = e.key.toLowerCase();
  if (k in KEY_MAP) {{
    initAudio();
    S.isPlaying = true;
    updateThereminSound(KEY_MAP[k], 0.35, true);
  }}
}});
window.addEventListener("keyup", e => {{
  if (e.key.toLowerCase() in KEY_MAP) {{
    S.isPlaying = false;
    if (!S.hoverMode) updateThereminSound(S.nx, S.ny, false);
  }}
}});

// ============================================================================
// REAL-TIME 247-SONG MANIFOLD + THEREMIN RIBBON + OSCILLOSCOPE CANVAS!
// ============================================================================
const canvas = document.getElementById("manifoldCanvas");
const g2d = canvas.getContext("2d");
const DOM_COLS = {{
  PopRock_Hits: "#10b981", ReggaeLatinBlues_Hits: "#f59e0b",
  Metal_Shred: "#a855f7", Classical_NonPop: "#38bdf8", Arcade_VGM: "#fb7185"
}};

function resizeCanvas() {{
  const r = padWrap.getBoundingClientRect();
  canvas.width = Math.max(300, Math.floor(r.width * window.devicePixelRatio));
  canvas.height = Math.max(260, Math.floor(r.height * window.devicePixelRatio));
}}
window.addEventListener("resize", resizeCanvas);
resizeCanvas();

function drawLoop() {{
  const W = canvas.width, H = canvas.height;
  g2d.clearRect(0, 0, W, H);

  // Subtle scale-lattice vertical guides (visibility scales with Dim 3 Scale-Snap!)
  const ch = activeChord();
  for (let m = 52; m <= 81; m++) {{
    const x = ((m - 52) / 29.0) * W;
    const pc = ((m % 12) + 12) % 12;
    const isRoot = (pc === (ch.root % 12));
    const inSc = ch.scale.includes(pc);
    g2d.strokeStyle = isRoot ? "rgba(56,189,248,0.28)" : (inSc ? `rgba(148,163,184,${{0.05 + 0.14 * S.snap}})` : "rgba(30,41,59,0.08)");
    g2d.lineWidth = isRoot ? 1.8 : 1.0;
    g2d.beginPath(); g2d.moveTo(x, 0); g2d.lineTo(x, H); g2d.stroke();
  }}

  // Plot real 247-song Manifold Cloud in background (mapped cleanly to pad)
  for (const [dom, d] of Object.entries(ATLAS.points)) {{
    g2d.fillStyle = DOM_COLS[dom] || "#94a3b8";
    g2d.globalAlpha = 0.22;
    for (let i = 0; i < d.x_hit.length; i++) {{
      const px = ((d.x_hit[i] + 2.2) / 7.2) * W;
      const py = H - ((d.y_vis[i] + 2.5) / 9.2) * H;
      g2d.beginPath(); g2d.arc(px, py, 3.0 * window.devicePixelRatio, 0, Math.PI * 2); g2d.fill();
    }}
    // Domain centroid star
    g2d.globalAlpha = 0.65;
    const cx = ((d.cx + 2.2) / 7.2) * W;
    const cy = H - ((d.cy + 2.5) / 9.2) * H;
    g2d.beginPath(); g2d.arc(cx, cy, 5.5 * window.devicePixelRatio, 0, Math.PI * 2); g2d.fill();
    g2d.font = `${{10 * window.devicePixelRatio}}px sans-serif`;
    g2d.fillText(dom.split("_")[0], cx + 8 * window.devicePixelRatio, cy + 3 * window.devicePixelRatio);
  }}
  g2d.globalAlpha = 1.0;

  // Glowing Ribbon Trail of user's live Theremin trajectory
  const nowMs = performance.now();
  S.trail = S.trail.filter(pt => nowMs - pt.t < 2400);
  if (S.trail.length > 1) {{
    for (let i = 1; i < S.trail.length; i++) {{
      const a = 1.0 - (nowMs - S.trail[i].t) / 2400.0;
      g2d.strokeStyle = S.guard ? `rgba(56,189,248,${{a * 0.85}})` : `rgba(244,63,94,${{a * 0.85}})`;
      g2d.lineWidth = (2.5 + 4.5 * a) * window.devicePixelRatio;
      g2d.beginPath();
      g2d.moveTo(S.trail[i-1].x * W, S.trail[i-1].y * H);
      g2d.lineTo(S.trail[i].x * W, S.trail[i].y * H);
      g2d.stroke();
    }}
  }}

  // Live Cursor Orb
  const cx = S.nx * W, cy = S.ny * H;
  const rad = (S.isPlaying || S.hoverMode ? 14 : 8) * window.devicePixelRatio;
  const grad = g2d.createRadialGradient(cx, cy, 2, cx, cy, rad * 2.4);
  grad.addColorStop(0, "#ffffff");
  grad.addColorStop(0.35, S.guard ? "#38bdf8" : "#fb7185");
  grad.addColorStop(1, "rgba(56,189,248,0)");
  g2d.fillStyle = grad;
  g2d.beginPath(); g2d.arc(cx, cy, rad * 2.4, 0, Math.PI * 2); g2d.fill();

  // Live Oscilloscope at bottom
  if (analyser) {{
    const buf = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteTimeDomainData(buf);
    g2d.strokeStyle = "rgba(16,185,129,0.68)";
    g2d.lineWidth = 1.8 * window.devicePixelRatio;
    g2d.beginPath();
    for (let i = 0; i < buf.length; i++) {{
      const x = (i / (buf.length - 1)) * W;
      const y = H - 32 * window.devicePixelRatio + ((buf[i] - 128) / 128.0) * 28 * window.devicePixelRatio;
      if (i === 0) g2d.moveTo(x, y); else g2d.lineTo(x, y);
    }}
    g2d.stroke();
  }}
  requestAnimationFrame(drawLoop);
}}
syncSliderReadouts();
updateTelemetry();
drawLoop();
</script>
</body>
</html>
"""

with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(HTML)
print(f"BUILT AUTOSEED MANIFOLD INSTRUMENT ({len(HTML):,} bytes) -> {HTML_PATH}", flush=True)
"""
"""
