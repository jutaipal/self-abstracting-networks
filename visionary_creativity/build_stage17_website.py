"""Build Stage 17 Interactive Website:
  1. Blind Visionary vs. Slop Quiz — Series V2 (W01–W24, ZERO spoilers!)
  2. Interactive '🎲 Random Position in Feature Space' Explorer:
       - 24-point GPU Random Feature-Space Atlas (R01–R24) across CLIP-768D x Latent,
         600-D Ur-Autoseed Hypersphere, and 10-D Symplectic Physics, with live interactive
         2D PCA Feature-Space Map and toggleable VisionaryCaller v2 reveal!
       - Infinite Live In-Browser 12-D Procedural Random Feature-Space Generator with
         '🎲 Randomize 12-D Coords', '↗ Push Along Visionary Vector', and '💾 Save PNG'!
"""
import argparse
import json
import os

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage17_series_v2_random_space")


def build_html(cdn_ref: str = "visionary-creativity"):
    atlas_path = os.path.join(OUT_DIR, "random_feature_space_atlas_R01_R24.json")
    with open(atlas_path) as f:
        atlas_data = json.load(f)
    atlas_json_str = json.dumps(atlas_data)

    cdn_base = f"https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{cdn_ref}/visionary_creativity/results/stage17_series_v2_random_space"
    html_path = os.path.join(OUT_DIR, "blind_visionary_v2_quiz.html")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Visionary Series V2 (W01–W24) + Random Feature-Space Explorer</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1120; color: #f8fafc; padding: 24px 16px 72px;
    }}
    .wrap {{ max-width: 1260px; margin: 0 auto; }}
    h1 {{ text-align: center; margin: 0 0 8px; color: #f59e0b; letter-spacing: -0.01em; font-size: 1.75rem; }}
    .sub {{
      text-align: center; color: #94a3b8; margin: 0 auto 18px;
      font-size: 0.93rem; line-height: 1.55; max-width: 900px;
    }}
    .nav {{
      display: flex; justify-content: center; gap: 12px; margin-bottom: 22px; flex-wrap: wrap;
    }}
    .navbtn {{
      padding: 10px 18px; border-radius: 10px; border: 1px solid #334155;
      background: #1e293b; color: #e2e8f0; font-size: 0.92rem; font-weight: 700;
      cursor: pointer; transition: all 0.14s;
    }}
    .navbtn:hover {{ background: #334155; }}
    .navbtn.active {{ background: #d97706; border-color: #fbbf24; color: #ffffff; box-shadow: 0 0 18px rgba(245, 158, 11, 0.35); }}
    .navbtn.randbtn {{
      background: linear-gradient(135deg, #0284c7, #6366f1); border-color: #38bdf8; color: #ffffff;
      box-shadow: 0 0 18px rgba(56, 189, 248, 0.32);
    }}
    .navbtn.randbtn:hover {{ filter: brightness(1.12); }}
    .section {{ display: none; }}
    .section.active {{ display: block; }}

    /* Quiz Toolbar & Grid */
    .toolbar {{ display: flex; justify-content: center; gap: 10px; margin-bottom: 18px; flex-wrap: wrap; }}
    .tbtn {{
      padding: 7px 14px; border-radius: 8px; border: 1px solid #334155;
      background: #1e293b; color: #e2e8f0; font-size: 0.83rem; font-weight: 600; cursor: pointer;
    }}
    .tbtn:hover {{ background: #334155; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(236px, 1fr)); gap: 15px; }}
    .card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 11px;
      display: flex; flex-direction: column; gap: 8px;
    }}
    .top {{ display: flex; justify-content: space-between; align-items: center; }}
    .code {{ font-weight: 800; color: #fbbf24; font-size: 1.02rem; }}
    .pct {{ font-weight: 800; font-size: 0.86rem; padding: 2px 8px; border-radius: 999px; background: #0f172a; color: #cbd5e1; }}
    .imgbox {{
      position: relative; width: 100%; border-radius: 8px; overflow: hidden;
      cursor: crosshair; user-select: none; background: #020617; aspect-ratio: 1 / 1;
    }}
    .imgbox img {{ width: 100%; height: 100%; object-fit: cover; display: block; pointer-events: none; }}
    .pin {{
      position: absolute; width: 20px; height: 20px; margin-left: -10px; margin-top: -10px;
      border-radius: 50%; border: 2px solid #fff; background: rgba(245, 158, 11, 0.94);
      color: #0f172a; font-size: 10px; font-weight: 900; display: flex; align-items: center;
      justify-content: center; box-shadow: 0 0 8px rgba(0, 0, 0, 0.9); cursor: pointer;
    }}
    .pinrow {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.72rem; color: #94a3b8; min-height: 17px; }}
    .clr {{ background: none; border: none; color: #f87171; font-size: 0.72rem; cursor: pointer; padding: 0; font-weight: 600; }}
    .tagrow {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }}
    .tagbtn {{
      padding: 4px 3px; border-radius: 6px; border: 1px solid #475569;
      background: #0f172a; color: #94a3b8; font-size: 0.67rem; font-weight: 700;
      cursor: pointer; text-align: center; transition: all 0.12s;
    }}
    .tagbtn.on-slop  {{ background: #7f1d1d; border-color: #f87171; color: #fef2f2; }}
    .tagbtn.on-bud   {{ background: #78350f; border-color: #fbbf24; color: #fffbeb; }}
    .tagbtn.on-rand  {{ background: #1e3a8a; border-color: #60a5fa; color: #eff6ff; }}
    .tagbtn.on-spike {{ background: #581c87; border-color: #c084fc; color: #faf5ff; }}
    .tagbtn.on-vis   {{ background: #064e3b; border-color: #34d399; color: #ecfdf5; }}
    input[type=range] {{ width: 100%; accent-color: #f59e0b; cursor: pointer; }}
    .scale {{ display: flex; justify-content: space-between; font-size: 0.71rem; color: #94a3b8; }}

    /* Export Panel */
    .panel {{
      margin-top: 28px; background: #1e293b; border: 1px solid #f59e0b; border-radius: 12px;
      padding: 16px; display: flex; flex-direction: column; gap: 10px;
    }}
    textarea {{
      width: 100%; height: 112px; background: #0f172a; color: #e2e8f0;
      border: 1px solid #475569; border-radius: 8px; padding: 9px; font-family: monospace; font-size: 0.83rem;
    }}
    .btn {{
      align-self: flex-start; padding: 10px 18px; border-radius: 8px; border: none;
      background: #d97706; color: #fff; font-weight: 800; cursor: pointer; font-size: 0.9rem;
    }}
    .btn:hover {{ background: #b45309; }}
    .hint {{ font-size: 0.82rem; color: #94a3b8; }}

    /* Random Feature-Space Explorer */
    .exp-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; align-items: start; }}
    @media (max-width: 960px) {{ .exp-grid {{ grid-template-columns: 1fr; }} }}
    .exp-card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 16px;
      display: flex; flex-direction: column; gap: 12px;
    }}
    .exp-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .exp-title {{ font-size: 1.08rem; font-weight: 800; color: #38bdf8; margin: 0; }}
    .exp-controls {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
    .big-rand {{
      padding: 9px 16px; border-radius: 9px; border: none;
      background: linear-gradient(135deg, #0284c7, #6366f1); color: #fff;
      font-weight: 800; font-size: 0.88rem; cursor: pointer;
    }}
    .big-rand:hover {{ filter: brightness(1.12); }}
    .push-btn {{
      padding: 9px 14px; border-radius: 9px; border: 1px solid #10b981;
      background: #064e3b; color: #ecfdf5; font-weight: 800; font-size: 0.85rem; cursor: pointer;
    }}
    .push-btn:hover {{ background: #047857; }}
    select.fspace {{
      background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 8px;
      padding: 7px 10px; font-size: 0.83rem; font-weight: 600;
    }}
    .stage-box {{
      width: 100%; max-width: 512px; margin: 0 auto; border-radius: 10px; overflow: hidden;
      border: 1px solid #475569; background: #020617; aspect-ratio: 1 / 1;
    }}
    .stage-box img, .stage-box canvas {{ width: 100%; height: 100%; display: block; object-fit: cover; }}
    .coord-pill {{
      background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 8px 10px;
      font-family: monospace; font-size: 0.78rem; color: #cbd5e1; line-height: 1.45;
    }}
    .map-wrap {{
      background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 10px;
    }}
    .map-title {{ font-size: 0.79rem; color: #94a3b8; font-weight: 700; margin-bottom: 6px; display: flex; justify-content: space-between; }}
    .caller-box {{
      background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 10px 12px;
      display: flex; flex-direction: column; gap: 6px;
    }}
    .metrics-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; font-size: 0.76rem; }}
    .mbox {{ background: #1e293b; border-radius: 6px; padding: 5px 7px; text-align: center; }}
    .mbox b {{ display: block; color: #fbbf24; font-size: 0.88rem; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Visionary Series V2 (W01 – W24) &amp; Random Feature-Space Explorer</h1>
    <p class="sub">
      <strong>Series V2</strong> tests 24 completely fresh, unlabeled works across <strong>Subtle Dimensional-Spike &amp; Surviving Visions</strong>,
      <strong>Unguided Random Feature-Space Starts</strong>, <strong>Failed Buds</strong>, <strong>AI Slop</strong>, and <strong>Zero-Glitch Stock Clichés</strong>.<br/>
      Use the <strong>🎲 Random Position in Feature Space</strong> button anytime to drop into random coordinates in CLIP×Latent, 600-D Ur-Autoseed,
      10-D Symplectic Physics, or an infinite live 12-D browser feature space!
    </p>

    <div class="nav">
      <button class="navbtn active" id="tabQuizBtn" onclick="switchTab('quiz')">🎯 Series V2 Blind Quiz (W01–W24)</button>
      <button class="navbtn randbtn" id="tabRandBtn" onclick="switchTab('random'); jumpRandomAtlas(); randomizeLiveFeatureSpace();">🎲 Random Position in Feature Space</button>
    </div>

    <!-- ========================================================= -->
    <!-- SECTION 1: BLIND QUIZ W01..W24 (ZERO SPOILERS!)            -->
    <!-- ========================================================= -->
    <div id="sec_quiz" class="section active">
      <div class="toolbar">
        <button class="tbtn" onclick="resetSliders()">Reset Sliders to 50%</button>
        <button class="tbtn" onclick="clearAllPins()">Clear All Pins</button>
        <button class="tbtn" onclick="clearAllTags()">Clear All Tags</button>
        <button class="tbtn" style="border-color:#38bdf8;color:#7dd3fc;" onclick="switchTab('random'); jumpRandomAtlas();">🎲 Jump to Random Feature Space &rarr;</button>
      </div>

      <div id="gridW" class="grid"></div>

      <div class="panel">
        <strong>Export Your Series V2 Blind Ratings (Zero Spoilers — Paste Back into Chat for Human vs. VisionaryCaller v2 Scoring!):</strong>
        <button class="btn" onclick="exportAll()">Generate &amp; Copy VISIONARY_V2_RATINGS</button>
        <textarea id="outBox" readonly placeholder="Rate W01..W24 above, then click Generate &amp; Copy and paste into chat..."></textarea>
        <span class="hint" id="copyMsg">Answer key &amp; VisionaryCaller v2 scores for W01..W24 are kept hidden on disk until you submit your ratings.</span>
      </div>
    </div>

    <!-- ========================================================= -->
    <!-- SECTION 2: RANDOM FEATURE-SPACE EXPLORER                  -->
    <!-- ========================================================= -->
    <div id="sec_random" class="section">
      <div class="exp-grid">
        <!-- LEFT: 24-Point GPU Random Feature-Space Atlas + Interactive 2D PCA Map -->
        <div class="exp-card">
          <div class="exp-head">
            <h2 class="exp-title">1. Neural &amp; Zero-NN Random Feature-Space Atlas (R01–R24)</h2>
            <select id="spaceFilter" class="fspace" onchange="jumpRandomAtlas()">
              <option value="ALL">All 3 Feature Spaces (24 pts)</option>
              <option value="CLIP_LATENT">CLIP-768D × Latent (R01–R08)</option>
              <option value="UR_600D">600-D Ur-Autoseed Hypersphere (R09–R16)</option>
              <option value="SYMPLECTIC_10D">10-D Symplectic Physics (R17–R24)</option>
            </select>
          </div>
          <div class="exp-controls">
            <button class="big-rand" onclick="jumpRandomAtlas()">🎲 Random Feature-Space Jump</button>
            <button class="tbtn" id="revealBtn" onclick="toggleRevealAtlas()">👁 Reveal VisionaryCaller v2 %</button>
            <span id="atlasBadge" style="font-weight:800;color:#fbbf24;font-size:0.92rem;">R01</span>
          </div>

          <div class="stage-box">
            <img id="atlasImg" src="" alt="Random Feature-Space Artwork" />
          </div>

          <div class="coord-pill" id="atlasCoords">Click "🎲 Random Feature-Space Jump" to drop into a random coordinate...</div>

          <div class="caller-box" id="atlasCallerBox" style="display:none;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="color:#38bdf8;">VisionaryCaller v2 Readout</strong>
              <span id="atlasVerdict" style="font-weight:800;color:#34d399;font-size:0.96rem;"></span>
            </div>
            <div class="metrics-row" id="atlasMetrics"></div>
          </div>

          <div class="map-wrap">
            <div class="map-title">
              <span>2D PCA Map of 600-D Ur-Autoseed Feature Space (Click any dot to teleport!)</span>
              <span style="color:#64748b;">Gray = Natural Photos</span>
            </div>
            <svg id="pcaSvg" viewBox="-118 -118 236 236" style="width:100%;height:230px;display:block;"></svg>
          </div>
        </div>

        <!-- RIGHT: Infinite Live Browser 12-D Procedural Feature Space + Visionary Vector Push -->
        <div class="exp-card">
          <div class="exp-head">
            <h2 class="exp-title">2. Live Infinite 12-D Procedural Feature Space (In-Browser)</h2>
            <span id="pushStepsLbl" style="font-size:0.8rem;color:#94a3b8;font-weight:700;">Steps pushed: 0</span>
          </div>
          <div class="exp-controls">
            <button class="big-rand" onclick="randomizeLiveFeatureSpace()">🎲 Random 12-D Feature Position</button>
            <button class="push-btn" onclick="pushLiveAlongVisionaryVector()">↗ Push Visionary Vector</button>
            <button class="tbtn" onclick="downloadLiveCanvas()">💾 Save PNG</button>
          </div>

          <div class="stage-box">
            <canvas id="liveCanvas" width="512" height="512"></canvas>
          </div>

          <div class="coord-pill" id="liveCoords">z ∈ ℝ¹² = [...]</div>

          <div class="caller-box">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="color:#a78bfa;">Live Client-Side Feature Telemetry</strong>
              <span id="liveEst" style="font-weight:800;color:#fbbf24;font-size:0.92rem;">—</span>
            </div>
            <div class="metrics-row" id="liveMetrics"></div>
          </div>
          <p class="hint" style="margin:0;">
            Every click on <strong>🎲 Random 12-D Feature Position</strong> samples an unguided random coordinate vector
            <code>z = (sym_fold, freq1, freq2, warp, spike_amp, spike_x, spike_y, sdf_bars, void_bias, sharp_cut, palette, angle)</code>.
            Hit <strong>↗ Push Visionary Vector</strong> repeatedly to watch a random coordinate step outward toward crisper figure-ground voids, higher edge sharpness, and subtle dimensional spikes!
          </p>
        </div>
      </div>
    </div>
  </div>

  <script>
    const CDN_BASE = "{cdn_base}";
    const isLocal = ["ubuntu", "localhost", "127.0.0.1", ""].includes(location.hostname)
      || location.hostname.startsWith("192.168.") || location.hostname.startsWith("10.");
    const IMG_W_BASE = isLocal ? "images_w" : (CDN_BASE + "/images_w");
    const IMG_R_BASE = isLocal ? "images_r" : (CDN_BASE + "/images_r");
    const ATLAS = {atlas_json_str};

    function switchTab(name) {{
      document.getElementById("sec_quiz").classList.toggle("active", name === "quiz");
      document.getElementById("sec_random").classList.toggle("active", name === "random");
      document.getElementById("tabQuizBtn").classList.toggle("active", name === "quiz");
      document.getElementById("tabRandBtn").classList.toggle("active", name === "random");
    }}

    // =========================================================================
    // PART 1: SERIES V2 BLIND QUIZ (W01..W24)
    // =========================================================================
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
      info.textContent = pins[code].length ? ("Pins: " + pins[code].map(p => `(${{p[0]}},${{p[1]}})`).join(" ")) : "Click image to pin detail";
    }}

    function toggleTag(code, key, cls) {{
      const s = tags[code];
      const btn = document.getElementById(`tg_${{code}}_${{key}}`);
      if (s.has(key)) {{ s.delete(key); btn.classList.remove(cls); }}
      else {{ s.add(key); btn.classList.add(cls); }}
    }}

    function addCard(parent, code) {{
      vals[code] = 50; pins[code] = []; tags[code] = new Set();
      const c = document.createElement("div"); c.className = "card";
      c.innerHTML = `
        <div class="top"><span class="code">${{code}}</span><span class="pct" id="lbl_${{code}}">50%</span></div>
        <div class="imgbox" id="box_${{code}}">
          <img src="${{IMG_W_BASE}}/${{code}}.png" onerror="this.onerror=null;this.src='${{CDN_BASE}}/images_w/${{code}}.png';" alt="${{code}}" />
        </div>
        <div class="tagrow">
          <button class="tagbtn" id="tg_${{code}}_SLOP"  onclick="toggleTag('${{code}}','SLOP','on-slop')">Slop</button>
          <button class="tagbtn" id="tg_${{code}}_BUD"   onclick="toggleTag('${{code}}','BUD','on-bud')">Bud</button>
          <button class="tagbtn" id="tg_${{code}}_RAND"  onclick="toggleTag('${{code}}','RAND','on-rand')">Random</button>
          <button class="tagbtn" id="tg_${{code}}_SPIKE" onclick="toggleTag('${{code}}','SPIKE','on-spike')">Spike</button>
          <button class="tagbtn" id="tg_${{code}}_VIS"   onclick="toggleTag('${{code}}','VIS','on-vis')">Vision</button>
        </div>
        <div class="pinrow">
          <span id="pinfo_${{code}}">Click image to pin detail</span>
          <button class="clr" onclick="clearPins('${{code}}')">Clear</button>
        </div>
        <input type="range" min="0" max="100" step="5" value="50" id="sl_${{code}}" />
        <div class="scale"><span>0% Slop</span><span>50%</span><span>100% Visionary</span></div>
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
        lb.style.color = v >= 65 ? "#34d399" : (v <= 35 ? "#f87171" : "#fbbf24");
      }};
    }}

    const gW = document.getElementById("gridW");
    for (let i = 1; i <= 24; i++) addCard(gW, "W" + String(i).padStart(2, "0"));

    function clearPins(code) {{ pins[code] = []; renderPins(code); }}
    function clearAllPins() {{ for (const k in pins) {{ pins[k] = []; renderPins(k); }} }}
    function resetSliders() {{
      for (const k in vals) {{
        vals[k] = 50;
        const sl = document.getElementById("sl_" + k), lb = document.getElementById("lbl_" + k);
        if (sl) sl.value = 50;
        if (lb) {{ lb.textContent = "50%"; lb.style.color = "#cbd5e1"; }}
      }}
    }}
    function clearAllTags() {{
      for (const k in tags) {{
        tags[k].clear();
        ["SLOP","BUD","RAND","SPIKE","VIS"].forEach(t => {{
          const b = document.getElementById(`tg_${{k}}_${{t}}`);
          if (b) b.classList.remove("on-slop","on-bud","on-rand","on-spike","on-vis");
        }});
      }}
    }}
    function exportAll() {{
      const arr = [];
      for (let i = 1; i <= 24; i++) {{
        const code = "W" + String(i).padStart(2, "0");
        const tg = Array.from(tags[code]).sort().join("+");
        const pn = pins[code].map(p => `@(${{p[0]}},${{p[1]}})`).join("");
        arr.push(`${{code}}:${{vals[code]}}%${{tg ? "[" + tg + "]" : ""}}${{pn}}`);
      }}
      const txt = "VISIONARY_V2_RATINGS: " + arr.join(" ");
      const box = document.getElementById("outBox");
      box.value = txt; box.select();
      if (navigator.clipboard) {{
        navigator.clipboard.writeText(txt).then(() => {{
          document.getElementById("copyMsg").textContent = "Copied VISIONARY_V2_RATINGS to clipboard! Paste into chat for full scoring.";
        }});
      }}
    }}

    // =========================================================================
    // PART 2A: 24-POINT GPU RANDOM FEATURE-SPACE ATLAS + INTERACTIVE 2D PCA MAP
    // =========================================================================
    let currentAtlasIdx = 0;
    let atlasRevealed = false;
    const spaceColor = {{ "CLIP_LATENT": "#f472b6", "UR_600D": "#38bdf8", "SYMPLECTIC_10D": "#fbbf24" }};

    function renderPcaMap() {{
      const svg = document.getElementById("pcaSvg");
      let out = `<rect x="-118" y="-118" width="236" height="236" fill="#020617" rx="8"/>`;
      out += `<line x1="-110" y1="0" x2="110" y2="0" stroke="#1e293b" stroke-width="1"/>`;
      out += `<line x1="0" y1="-110" x2="0" y2="110" stroke="#1e293b" stroke-width="1"/>`;
      // Natural photo reference cloud (gray)
      for (const pt of ATLAS.natural_cloud_xy) {{
        const cx = (pt[0] * 98).toFixed(1), cy = (-pt[1] * 98).toFixed(1);
        out += `<circle cx="${{cx}}" cy="${{cy}}" r="2.7" fill="#64748b" opacity="0.45"/>`;
      }}
      // 24 Random feature-space points
      ATLAS.items.forEach((it, idx) => {{
        const cx = (it.pca_xy[0] * 98).toFixed(1), cy = (-it.pca_xy[1] * 98).toFixed(1);
        const col = spaceColor[it.space] || "#38bdf8";
        const isSel = idx === currentAtlasIdx;
        if (isSel) {{
          out += `<circle cx="${{cx}}" cy="${{cy}}" r="10.5" fill="none" stroke="#ffffff" stroke-width="1.6" stroke-dasharray="3,2"/>`;
        }}
        out += `<circle cx="${{cx}}" cy="${{cy}}" r="${{isSel ? 6.2 : 4.3}}" fill="${{col}}" stroke="#020617" stroke-width="1.2" style="cursor:pointer;" onclick="selectAtlasIdx(${{idx}})"><title>${{it.code}}: ${{it.label}}</title></circle>`;
      }});
      // Legend
      out += `<circle cx="-102" cy="106" r="3.2" fill="#f472b6"/><text x="-95" y="109" fill="#cbd5e1" font-size="7.5">CLIP×Latent</text>`;
      out += `<circle cx="-32" cy="106" r="3.2" fill="#38bdf8"/><text x="-25" y="109" fill="#cbd5e1" font-size="7.5">Ur-600D</text>`;
      out += `<circle cx="30" cy="106" r="3.2" fill="#fbbf24"/><text x="37" y="109" fill="#cbd5e1" font-size="7.5">Symplectic-10D</text>`;
      svg.innerHTML = out;
    }}

    function selectAtlasIdx(idx) {{
      currentAtlasIdx = idx;
      const it = ATLAS.items[idx];
      const img = document.getElementById("atlasImg");
      img.onerror = function() {{ this.onerror = null; this.src = CDN_BASE + "/images_r/" + it.code + ".jpg"; }};
      img.src = IMG_R_BASE + "/" + it.code + ".jpg";
      document.getElementById("atlasBadge").textContent = `${{it.code}} — ${{it.label}}`;
      document.getElementById("atlasCoords").innerHTML =
        `<strong>Feature Space:</strong> ${{it.space}} &nbsp;|&nbsp; <strong>PCA(x,y):</strong> (${{it.pca_xy[0]}}, ${{it.pca_xy[1]}})<br/>` +
        `<strong>Random Coordinate:</strong> ${{it.coords}}`;
      const c = it.caller_v2;
      document.getElementById("atlasVerdict").textContent = `${{c.visionarity_pct}}% [${{c.verdict}}]`;
      document.getElementById("atlasVerdict").style.color = c.visionarity_pct >= 62 ? "#34d399" : (c.visionarity_pct >= 38 ? "#fbbf24" : "#f87171");
      document.getElementById("atlasMetrics").innerHTML = `
        <div class="mbox"><span>Ur-kNN5</span><b>${{c.ur_knn5}}</b></div>
        <div class="mbox"><span>Ur-Taboo</span><b>${{c.ur_taboo}}</b></div>
        <div class="mbox"><span>FG Tension</span><b>${{c.fg_tension}}</b></div>
        <div class="mbox"><span>Sharp95</span><b>${{c.sharp95}}</b></div>
        <div class="mbox"><span>Coherence</span><b>${{c.orient_coh}}</b></div>
        <div class="mbox"><span>Chroma</span><b>${{c.chroma_discipline}}</b></div>
      `;
      renderPcaMap();
    }}

    function jumpRandomAtlas() {{
      const filt = document.getElementById("spaceFilter").value;
      const pool = [];
      ATLAS.items.forEach((it, idx) => {{
        if (filt === "ALL" || it.space === filt) pool.push(idx);
      }});
      if (!pool.length) return;
      let next = pool[Math.floor(Math.random() * pool.length)];
      if (pool.length > 1 && next === currentAtlasIdx) {{
        next = pool[(pool.indexOf(next) + 1 + Math.floor(Math.random() * (pool.length - 1))) % pool.length];
      }}
      selectAtlasIdx(next);
    }}

    function toggleRevealAtlas() {{
      atlasRevealed = !atlasRevealed;
      document.getElementById("atlasCallerBox").style.display = atlasRevealed ? "flex" : "none";
      document.getElementById("revealBtn").textContent = atlasRevealed ? "🙈 Hide VisionaryCaller v2 %" : "👁 Reveal VisionaryCaller v2 %";
    }}

    // =========================================================================
    // PART 2B: LIVE INFINITE 12-D PROCEDURAL RANDOM FEATURE SPACE (IN-BROWSER!)
    // =========================================================================
    const PALETTES = [
      {{ name: "Obsidian-Vermilion-Gold", stops: [[0,[8,9,14]],[0.32,[28,38,60]],[0.62,[194,58,36]],[0.84,[238,172,78]],[1,[250,244,225]]] }},
      {{ name: "Chalk-Charcoal-Crimson",  stops: [[0,[246,244,236]],[0.30,[216,210,198]],[0.58,[188,42,38]],[0.82,[52,50,55]],[1,[14,14,18]]] }},
      {{ name: "Abyss-Glacier-Bone",      stops: [[0,[6,12,20]],[0.32,[16,52,70]],[0.62,[38,142,145]],[0.84,[198,218,174]],[1,[248,246,236]]] }},
      {{ name: "Indigo-Silver-Amber",     stops: [[0,[8,10,26]],[0.32,[38,54,102]],[0.62,[132,142,168]],[0.84,[232,188,104]],[1,[250,245,232]]] }},
      {{ name: "Limestone-Viridian-Rust", stops: [[0,[244,240,232]],[0.30,[204,196,176]],[0.56,[176,74,42]],[0.80,[36,88,78]],[1,[16,24,28]]] }},
      {{ name: "Plum-Brass-Ivory",        stops: [[0,[12,8,16]],[0.32,[68,30,58]],[0.60,[178,118,54]],[0.85,[232,216,178]],[1,[250,246,236]]] }}
    ];

    let liveZ = null;
    let pushCount = 0;

    function sampleRamp(t, stops) {{
      t = Math.max(0, Math.min(1, t));
      for (let i = 0; i < stops.length - 1; i++) {{
        const [p0, c0] = stops[i], [p1, c1] = stops[i + 1];
        if (t >= p0 && t <= p1) {{
          const u = (t - p0) / Math.max(1e-6, p1 - p0);
          return [c0[0] + u * (c1[0] - c0[0]), c0[1] + u * (c1[1] - c0[1]), c0[2] + u * (c1[2] - c0[2])];
        }}
      }}
      return stops[stops.length - 1][1];
    }}

    function randomizeLiveFeatureSpace() {{
      pushCount = 0;
      liveZ = {{
        fold: [3, 5, 7, 9, 11][Math.floor(Math.random() * 5)],
        f1: 1.5 + Math.random() * 5.5,
        f2: 1.2 + Math.random() * 6.0,
        warp: 0.4 + Math.random() * 2.8,
        spikeAmp: 0.15 + Math.random() * 1.4,
        spikeX: (Math.random() - 0.5) * 1.15,
        spikeY: (Math.random() - 0.5) * 1.15,
        barCount: 2 + Math.floor(Math.random() * 7),
        voidBias: 0.25 + Math.random() * 0.95,
        sharpCut: 1.2 + Math.random() * 5.5,
        palIdx: Math.floor(Math.random() * PALETTES.length),
        angle: Math.random() * Math.PI * 2,
        seed: Math.floor(Math.random() * 99999),
      }};
      renderLiveFeatureSpace();
    }}

    function pushLiveAlongVisionaryVector() {{
      if (!liveZ) randomizeLiveFeatureSpace();
      pushCount += 1;
      // Push continuous feature coordinates toward higher figure-ground tension, crisper SDF edge cuts,
      // and a cleaner asymmetric dimensional spike (without becoming flat wallpaper or blurry fog!)
      liveZ.voidBias = Math.min(2.15, liveZ.voidBias + 0.24);
      liveZ.sharpCut = Math.min(11.0, liveZ.sharpCut + 1.35);
      liveZ.spikeAmp = Math.min(2.20, liveZ.spikeAmp + 0.22);
      liveZ.warp = Math.max(0.75, Math.min(3.1, liveZ.warp + (Math.random() - 0.35) * 0.35));
      liveZ.f1 = Math.max(2.0, Math.min(6.2, liveZ.f1 * 0.96 + 0.15));
      liveZ.angle += 0.18;
      renderLiveFeatureSpace();
    }}

    function renderLiveFeatureSpace() {{
      const cv = document.getElementById("liveCanvas");
      const ctx = cv.getContext("2d");
      const W = 512, H = 512;
      const imgData = ctx.createImageData(W, H);
      const d = imgData.data;
      const z = liveZ;
      const pal = PALETTES[z.palIdx];
      const ca = Math.cos(z.angle), sa = Math.sin(z.angle);

      // Deterministic pseudo-random SDF bars/arcs from z.seed
      let st = z.seed + 17;
      const rnd = () => {{ st = (st * 1664525 + 1013904223) >>> 0; return st / 4294967296; }};
      const bars = [];
      for (let b = 0; b < z.barCount; b++) {{
        bars.push({{
          cx: (rnd() - 0.5) * 1.35, cy: (rnd() - 0.5) * 1.35,
          th: rnd() * Math.PI, len: 0.28 + rnd() * 0.65, thk: 0.014 + rnd() * 0.042,
          pol: rnd() > 0.45 ? 1 : -1
        }});
      }}

      // Render field on 256x256 then upscale 2x cleanly (ultra-fast ~40ms!) + crisp SDF overlay at full 512!
      const lumBuf = new Float32Array(128 * 128);
      for (let py = 0; py < H; py++) {{
        const ny0 = (py / H) * 2.0 - 1.0;
        for (let px = 0; px < W; px++) {{
          const nx0 = (px / W) * 2.0 - 1.0;
          const rx = nx0 * ca - ny0 * sa;
          const ry = nx0 * sa + ny0 * ca;
          // Nonlinear symplectic warp
          const wx = rx + 0.28 * z.warp * Math.sin(z.f1 * ry + 0.7 * rx);
          const wy = ry + 0.28 * z.warp * Math.cos(z.f2 * rx - 0.7 * ry);
          // Quasicrystal interference field
          let q = 0.0;
          for (let m = 0; m < z.fold; m++) {{
            const th = (Math.PI * m) / z.fold;
            q += Math.cos((2.4 + 0.45 * z.f1) * (wx * Math.cos(th) + wy * Math.sin(th)));
          }}
          q /= z.fold;
          // Subtle asymmetric dimensional spike (localized radial pinch + sharp contour)
          const dx = nx0 - z.spikeX, dy = ny0 - z.spikeY;
          const r2 = dx * dx + dy * dy;
          const env = Math.exp(-z.voidBias * (nx0 * nx0 * 0.9 + ny0 * ny0 * 0.9));
          const spike = z.spikeAmp * Math.exp(-8.5 * r2) * Math.cos(9.0 * Math.sqrt(r2 + 0.002) - Math.atan2(dy, dx) * 2.0);
          let f = 0.5 + 0.48 * Math.tanh(z.sharpCut * (0.55 * q * env + 0.45 * spike));

          // Razor-sharp SDF architectural cuts
          for (let b = 0; b < bars.length; b++) {{
            const B = bars[b];
            const bx = nx0 - B.cx, by = ny0 - B.cy;
            const lx = bx * Math.cos(B.th) + by * Math.sin(B.th);
            const ly = -bx * Math.sin(B.th) + by * Math.cos(B.th);
            const qx = Math.abs(lx) - B.len, qy = Math.abs(ly) - B.thk;
            const sdf = Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
            if (sdf < 0.006) {{
              const cov = Math.max(0, Math.min(1, (0.006 - sdf) / 0.012));
              f = f * (1 - 0.85 * cov) + (B.pol > 0 ? 0.94 : 0.06) * (0.85 * cov);
            }}
          }}

          const rgb = sampleRamp(f, pal.stops);
          const idx = (py * W + px) * 4;
          d[idx] = rgb[0]; d[idx + 1] = rgb[1]; d[idx + 2] = rgb[2]; d[idx + 3] = 255;
          if ((px & 3) === 0 && (py & 3) === 0) {{
            lumBuf[(py >> 2) * 128 + (px >> 2)] = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0;
          }}
        }}
      }}
      ctx.putImageData(imgData, 0, 0);

      // Compute fast live client-side telemetry (FG Tension, Sharp95, Void Fraction)
      const gmags = new Float32Array(128 * 128);
      for (let y = 1; y < 127; y++) {{
        for (let x = 1; x < 127; x++) {{
          const gx = 0.5 * (lumBuf[y * 128 + x + 1] - lumBuf[y * 128 + x - 1]);
          const gy = 0.5 * (lumBuf[(y + 1) * 128 + x] - lumBuf[(y - 1) * 128 + x]);
          gmags[y * 128 + x] = Math.hypot(gx, gy);
        }}
      }}
      const blocks = [];
      for (let by = 0; by < 8; by++) {{
        for (let bx = 0; bx < 8; bx++) {{
          let s = 0;
          for (let y = by * 16; y < (by + 1) * 16; y++)
            for (let x = bx * 16; x < (bx + 1) * 16; x++) s += gmags[y * 128 + x];
          blocks.push(s / 256);
        }}
      }}
      const bm = blocks.reduce((a, b) => a + b, 0) / blocks.length;
      const bsd = Math.sqrt(blocks.reduce((a, b) => a + (b - bm) * (b - bm), 0) / blocks.length);
      const fg = bsd / (bm + 1e-5);
      const sortedG = Array.from(gmags).sort((a, b) => a - b);
      const sh95 = sortedG[Math.floor(sortedG.length * 0.95)];
      const clut = sortedG.filter(v => v > 0.075).length / sortedG.length;
      const est = Math.round(Math.max(8, Math.min(96, 100 / (1 + Math.exp(-4.5 * (0.42 * Math.min(fg / 0.9, 1) + 0.36 * Math.min(sh95 / 0.16, 1) + 0.22 * Math.max(0, 1 - 2.4 * Math.max(0, clut - 0.18)) - 0.45))))));

      document.getElementById("pushStepsLbl").textContent = `Visionary Vector Steps: ${{pushCount}}`;
      document.getElementById("liveCoords").innerHTML =
        `<strong>Palette:</strong> ${{pal.name}} &nbsp;|&nbsp; <strong>Symmetry Fold:</strong> ${{z.fold}}-fold &nbsp;|&nbsp; <strong>SDF Cuts:</strong> ${{z.barCount}}<br/>` +
        `<strong>z ∈ ℝ¹²:</strong> f=(${{z.f1.toFixed(2)}}, ${{z.f2.toFixed(2)}}), warp=${{z.warp.toFixed(2)}}, spike=${{z.spikeAmp.toFixed(2)}}@(${{z.spikeX.toFixed(2)}},${{z.spikeY.toFixed(2)}}), void=${{z.voidBias.toFixed(2)}}, sharp=${{z.sharpCut.toFixed(2)}}`;
      document.getElementById("liveEst").textContent = `Live Est: ${{est}}%`;
      document.getElementById("liveEst").style.color = est >= 62 ? "#34d399" : (est >= 38 ? "#fbbf24" : "#f87171");
      document.getElementById("liveMetrics").innerHTML = `
        <div class="mbox"><span>FG Tension</span><b>${{fg.toFixed(2)}}</b></div>
        <div class="mbox"><span>Sharp95</span><b>${{sh95.toFixed(3)}}</b></div>
        <div class="mbox"><span>Clutter</span><b>${{clut.toFixed(2)}}</b></div>
      `;
    }}

    function downloadLiveCanvas() {{
      const cv = document.getElementById("liveCanvas");
      const a = document.createElement("a");
      a.download = `random_feature_space_seed${{liveZ ? liveZ.seed : 0}}_step${{pushCount}}.png`;
      a.href = cv.toDataURL("image/png");
      a.click();
    }}

    // Initialize Explorer quietly on load
    selectAtlasIdx(0);
    randomizeLiveFeatureSpace();
  </script>
</body>
</html>
"""
    with open(html_path, "w") as f:
        f.write(html)
    print(f"Built Stage 17 Interactive Website -> {html_path} (cdn_ref={cdn_ref})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdn-ref", default="visionary-creativity")
    args = ap.parse_args()
    build_html(cdn_ref=args.cdn_ref)
