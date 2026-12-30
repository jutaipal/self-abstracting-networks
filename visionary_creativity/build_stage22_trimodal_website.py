"""Build Stage 22 Unified Tri-Modal Visionary Frontier Blind Quiz Website:
  - Tab 1: 🖼️ Blind Visionary Images (I01–I16) — sliders, tags, click-to-pin @(x,y)
  - Tab 2: 🎧 Blind Visionary Music (M01–M16) — piano-roll thumbs, stereo MP3 players, sliders, tags
  - Tab 3: 📜 Blind Visionary Text (T01–T16) — crisp serif literary cards, sliders, tags
  - Tab 4: 🎲 Tri-Modal Random Feature-Space Explorer (Live 12-D Image Canvas + Live 10-D WebAudio Music + 12-pt 1536-D Random Text Explorer!)
  - Zero spoilers: ALL answer keys stay strictly on disk; one-click export `TRIMODAL_V1_RATINGS`!
"""
import argparse
import json
import os

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage21_trimodal_visionary")
M20_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage20_music_layer_cake_quiz")


def build_html(cdn_ref: str = "visionary-creativity"):
    pub_txt = json.load(open(os.path.join(OUT_DIR, "visionary_text_v1_public_blind.json")))["texts"]
    rt_atlas = json.load(open(os.path.join(OUT_DIR, "random_text_feature_space_atlas_RT01_RT12.json")))
    m_pca = json.load(open(os.path.join(M20_DIR, "music_manifold_pca_public.json")))

    cdn_base = f"https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{cdn_ref}/visionary_creativity/results/stage21_trimodal_visionary"
    html_path = os.path.join(OUT_DIR, "blind_trimodal_visionary_quiz.html")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Tri-Modal Visionary Frontier Quiz — Image (I01–I16) · Music (M01–M16) · Text (T01–T16)</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1120; color: #f8fafc; padding: 22px 16px 76px;
    }}
    .wrap {{ max-width: 1280px; margin: 0 auto; }}
    h1 {{ text-align: center; margin: 0 0 8px; color: #f59e0b; letter-spacing: -0.01em; font-size: 1.75rem; }}
    .sub {{
      text-align: center; color: #94a3b8; margin: 0 auto 18px;
      font-size: 0.92rem; line-height: 1.55; max-width: 940px;
    }}
    .pill {{
      display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.77rem; font-weight: 700;
      background: #1e293b; border: 1px solid #38bdf8; color: #7dd3fc; margin: 2px 3px;
    }}
    .nav {{ display: flex; justify-content: center; gap: 10px; margin-bottom: 20px; flex-wrap: wrap; }}
    .navbtn {{
      padding: 10px 16px; border-radius: 10px; border: 1px solid #334155;
      background: #1e293b; color: #e2e8f0; font-size: 0.90rem; font-weight: 700;
      cursor: pointer; transition: all 0.14s;
    }}
    .navbtn:hover {{ background: #334155; }}
    .navbtn.active {{ background: #d97706; border-color: #fbbf24; color: #fff; box-shadow: 0 0 18px rgba(245, 158, 11, 0.35); }}
    .navbtn.randbtn {{
      background: linear-gradient(135deg, #0284c7, #6366f1); border-color: #38bdf8; color: #fff;
      box-shadow: 0 0 16px rgba(56, 189, 248, 0.30);
    }}
    .section {{ display: none; }}
    .section.active {{ display: block; }}

    .toolbar {{ display: flex; justify-content: center; gap: 9px; margin-bottom: 16px; flex-wrap: wrap; }}
    .tbtn {{
      padding: 7px 13px; border-radius: 8px; border: 1px solid #334155;
      background: #1e293b; color: #e2e8f0; font-size: 0.82rem; font-weight: 600; cursor: pointer;
    }}
    .tbtn:hover {{ background: #334155; }}

    /* Grids & Cards */
    .grid-i {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 15px; }}
    .grid-m {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(275px, 1fr)); gap: 15px; }}
    .grid-t {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px; }}
    .card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 12px;
      display: flex; flex-direction: column; gap: 8px;
    }}
    .card.playing {{ border-color: #38bdf8; box-shadow: 0 0 16px rgba(56, 189, 248, 0.32); }}
    .top {{ display: flex; justify-content: space-between; align-items: center; }}
    .code {{ font-weight: 800; color: #fbbf24; font-size: 1.03rem; }}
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

    .thumb {{ width: 100%; border-radius: 8px; overflow: hidden; border: 1px solid #334155; background: #020617; }}
    .thumb img {{ width: 100%; display: block; }}
    audio {{ width: 100%; height: 36px; border-radius: 8px; }}

    .prose {{
      font-family: Georgia, "Times New Roman", serif; font-size: 0.96rem; line-height: 1.62;
      color: #f1f5f9; background: #0f172a; border: 1px solid #334155; border-radius: 9px;
      padding: 13px 14px; min-height: 135px; flex: 1;
    }}

    .tagrow {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; }}
    .tagbtn {{
      padding: 4px 2px; border-radius: 6px; border: 1px solid #475569;
      background: #0f172a; color: #94a3b8; font-size: 0.66rem; font-weight: 700;
      cursor: pointer; text-align: center; transition: all 0.12s;
    }}
    .tagbtn.on-slop  {{ background: #7f1d1d; border-color: #f87171; color: #fef2f2; }}
    .tagbtn.on-bud   {{ background: #78350f; border-color: #fbbf24; color: #fffbeb; }}
    .tagbtn.on-craft {{ background: #1e3a8a; border-color: #60a5fa; color: #eff6ff; }}
    .tagbtn.on-spike {{ background: #581c87; border-color: #c084fc; color: #faf5ff; }}
    .tagbtn.on-vis   {{ background: #064e3b; border-color: #34d399; color: #ecfdf5; }}
    input[type=range] {{ width: 100%; accent-color: #f59e0b; cursor: pointer; }}
    .scale {{ display: flex; justify-content: space-between; font-size: 0.71rem; color: #94a3b8; }}

    .panel {{
      margin-top: 28px; background: #1e293b; border: 1px solid #f59e0b; border-radius: 12px;
      padding: 16px; display: flex; flex-direction: column; gap: 10px;
    }}
    textarea {{
      width: 100%; height: 120px; background: #0f172a; color: #e2e8f0;
      border: 1px solid #475569; border-radius: 8px; padding: 9px; font-family: monospace; font-size: 0.82rem;
    }}
    .btn {{
      padding: 10px 16px; border-radius: 8px; border: none;
      background: #d97706; color: #fff; font-weight: 800; cursor: pointer; font-size: 0.88rem;
    }}
    .btn:hover {{ background: #b45309; }}
    .btnrow {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
    .hint {{ font-size: 0.81rem; color: #94a3b8; }}

    /* Tri-Modal Random Explorer */
    .exp-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(370px, 1fr)); gap: 18px; align-items: start; }}
    .exp-card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 15px;
      display: flex; flex-direction: column; gap: 11px;
    }}
    .exp-title {{ font-size: 1.03rem; font-weight: 800; color: #38bdf8; margin: 0; }}
    .exp-controls {{ display: flex; gap: 7px; flex-wrap: wrap; align-items: center; }}
    .big-rand {{
      padding: 8px 14px; border-radius: 8px; border: none;
      background: linear-gradient(135deg, #0284c7, #6366f1); color: #fff;
      font-weight: 800; font-size: 0.84rem; cursor: pointer;
    }}
    .push-btn {{
      padding: 8px 12px; border-radius: 8px; border: 1px solid #10b981;
      background: #064e3b; color: #ecfdf5; font-weight: 800; font-size: 0.82rem; cursor: pointer;
    }}
    .stop-btn {{
      padding: 8px 11px; border-radius: 8px; border: 1px solid #f87171;
      background: #7f1d1d; color: #fef2f2; font-weight: 800; font-size: 0.82rem; cursor: pointer;
    }}
    .coord-pill {{
      background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 8px 10px;
      font-family: monospace; font-size: 0.75rem; color: #cbd5e1; line-height: 1.45;
    }}
    canvas#liveImgCanvas {{ width: 100%; max-width: 360px; margin: 0 auto; border-radius: 9px; border: 1px solid #334155; display: block; aspect-ratio: 1/1; }}
    canvas#rollCanvas {{ width: 100%; height: 155px; border-radius: 9px; border: 1px solid #334155; background: #020617; display: block; }}
    .map-wrap {{ background: #0f172a; border: 1px solid #334155; border-radius: 9px; padding: 8px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Tri-Modal Visionary Frontier Quiz — Image · Music · Text</h1>
    <p class="sub">
      48 completely fresh, blind works across <strong>3 modalities</strong> (16 Images <code>I01–I16</code>, 16 Stereo MP3s <code>M01–M16</code>,
      16 Literary Micro-Passages <code>T01–T16</code>).<br/>
      <span class="pill">87.5% Real Frontier</span>
      <span class="pill">Subtle Dimensional Spikes</span>
      <span class="pill">Layer-Cake Peeled Visions</span>
      <span class="pill">Text Visionary Vector (Hypersphere-CAA + FK + CollisionRouter)</span>
      <span class="pill">Only 12.5% Stealth Anchors</span>
    </p>

    <div class="nav">
      <button class="navbtn active" id="tab_img" onclick="switchTab('img')">🖼️ Images (I01–I16)</button>
      <button class="navbtn" id="tab_mus" onclick="switchTab('mus')">🎧 Music (M01–M16)</button>
      <button class="navbtn" id="tab_txt" onclick="switchTab('txt')">📜 Text (T01–T16)</button>
      <button class="navbtn randbtn" id="tab_rnd" onclick="switchTab('rnd'); initExplorers();">🎲 Random Feature-Space Explorer</button>
    </div>

    <!-- TAB 1: IMAGES -->
    <div id="sec_img" class="section active">
      <div class="toolbar">
        <button class="tbtn" onclick="resetGroup('I',16)">Reset Image Sliders</button>
        <button class="tbtn" onclick="clearAllPins()">Clear Image Pins</button>
      </div>
      <div id="gridI" class="grid-i"></div>
    </div>

    <!-- TAB 2: MUSIC -->
    <div id="sec_mus" class="section">
      <div class="toolbar">
        <button class="tbtn" onclick="stopAllAudio()">⏹ Stop All Audio</button>
        <button class="tbtn" onclick="resetGroup('M',16)">Reset Music Sliders</button>
      </div>
      <div id="gridM" class="grid-m"></div>
    </div>

    <!-- TAB 3: TEXT -->
    <div id="sec_txt" class="section">
      <div class="toolbar">
        <button class="tbtn" onclick="resetGroup('T',16)">Reset Text Sliders</button>
      </div>
      <div id="gridT" class="grid-t"></div>
    </div>

    <!-- TAB 4: TRI-MODAL RANDOM FEATURE-SPACE EXPLORER -->
    <div id="sec_rnd" class="section">
      <div class="exp-grid">
        <!-- Random Image Feature Space -->
        <div class="exp-card">
          <h2 class="exp-title">🖼️ Live 12-D Random Image Feature Space</h2>
          <div class="exp-controls">
            <button class="big-rand" onclick="randomizeLiveImg()">🎲 Random 12-D Coord</button>
            <button class="push-btn" onclick="pushLiveImg()">↗ Push Visionary Vector</button>
          </div>
          <canvas id="liveImgCanvas" width="384" height="384"></canvas>
          <div class="coord-pill" id="liveImgCoords">z ∈ ℝ¹²</div>
        </div>

        <!-- Random Music Feature Space -->
        <div class="exp-card">
          <h2 class="exp-title">🎧 Live 10-D Random Music Feature Space (WebAudio)</h2>
          <div class="exp-controls">
            <button class="big-rand" onclick="randomizeMusicSpace(true)">🎲 Random &amp; Play</button>
            <button class="push-btn" onclick="pushMusicVector()">↗ Push Layer-Cake</button>
            <button class="stop-btn" onclick="stopLiveSynth()">⏹</button>
          </div>
          <canvas id="rollCanvas" width="520" height="155"></canvas>
          <div class="coord-pill" id="mCoords">z ∈ ℝ¹⁰</div>
          <div class="map-wrap">
            <svg id="musicPcaSvg" viewBox="-122 -122 244 244" style="width:100%;height:185px;display:block;"></svg>
          </div>
        </div>

        <!-- Random Text 1536-D Feature Space -->
        <div class="exp-card">
          <h2 class="exp-title">📜 1536-D Random Text Feature Space (Qwen2.5-1.5B)</h2>
          <div class="exp-controls">
            <button class="big-rand" onclick="jumpRandomText()">🎲 Random 1536-D Text Coord</button>
            <button class="tbtn" id="rtRevBtn" onclick="toggleRevealRT()">👁 Reveal Score</button>
          </div>
          <div class="prose" id="rtProse" style="min-height:155px;">Click "🎲 Random 1536-D Text Coord" to jump to a random residual-stream vector...</div>
          <div class="coord-pill" id="rtCoords">RT01</div>
          <div class="coord-pill" id="rtScoreBox" style="display:none;border-color:#34d399;color:#a7f3d0;"></div>
          <div class="map-wrap">
            <svg id="txtPcaSvg" viewBox="-122 -122 244 244" style="width:100%;height:185px;display:block;"></svg>
          </div>
        </div>
      </div>
    </div>

    <!-- UNIFIED ZERO-SPOILER EXPORT PANEL -->
    <div class="panel">
      <strong>Export Your Tri-Modal Blind Ratings (Zero Spoilers — Paste Back into Chat!):</strong>
      <div class="btnrow">
        <button class="btn" onclick="exportBlock('ALL')">Generate &amp; Copy ALL (I + M + T)</button>
        <button class="tbtn" onclick="exportBlock('I')">Images Only (I01–I16)</button>
        <button class="tbtn" onclick="exportBlock('M')">Music Only (M01–M16)</button>
        <button class="tbtn" onclick="exportBlock('T')">Text Only (T01–T16)</button>
      </div>
      <textarea id="outBox" readonly placeholder="Rate any or all tabs above, then click Generate &amp; Copy and paste into chat for full tri-modal scoring!"></textarea>
      <span class="hint" id="copyMsg">All answer keys and automated callers (J1+J2 Image, 56-D Deconfounded Layer-Cake Music, 1536-D Layer-Cake Text) remain hidden on disk until you submit.</span>
    </div>
  </div>

  <script>
    const CDN_BASE = "{cdn_base}";
    const isLocal = ["ubuntu", "localhost", "127.0.0.1", ""].includes(location.hostname)
      || location.hostname.startsWith("192.168.") || location.hostname.startsWith("10.");
    const IMG_BASE   = isLocal ? "images_i" : (CDN_BASE + "/images_i");
    const AUDIO_BASE = isLocal ? "audio_m"  : (CDN_BASE + "/audio_m");
    const THUMB_BASE = isLocal ? "thumbs_m" : (CDN_BASE + "/thumbs_m");
    const TEXTS_T    = {json.dumps(pub_txt)};
    const RT_ATLAS   = {json.dumps(rt_atlas)};
    const M_PCA      = {json.dumps(m_pca)};

    function switchTab(t) {{
      ["img","mus","txt","rnd"].forEach(k => {{
        document.getElementById("sec_" + k).classList.toggle("active", k === t);
        document.getElementById("tab_" + k).classList.toggle("active", k === t);
      }});
      if (t !== "mus") stopAllAudio();
      if (t !== "rnd") stopLiveSynth();
    }}

    const vals = {{}}, tags = {{}}, pins = {{}}, audios = [];
    const TAG_SPEC = [
      ["SLOP", "Slop", "on-slop"],
      ["BUD", "Bud", "on-bud"],
      ["CRAFT", "Craft", "on-craft"],
      ["SPIKE", "Spike", "on-spike"],
      ["VIS", "Vision", "on-vis"],
    ];

    function stopAllAudio(exceptEl = null) {{
      audios.forEach(a => {{ if (a !== exceptEl) {{ a.pause(); a.closest(".card").classList.remove("playing"); }} }});
    }}

    function toggleTag(code, key, cls) {{
      const s = tags[code], b = document.getElementById(`tg_${{code}}_${{key}}`);
      if (s.has(key)) {{ s.delete(key); b.classList.remove(cls); }}
      else {{ s.add(key); b.classList.add(cls); }}
    }}

    function renderPins(code) {{
      const box = document.getElementById("box_" + code), info = document.getElementById("pinfo_" + code);
      box.querySelectorAll(".pin").forEach(e => e.remove());
      pins[code].forEach((pt, idx) => {{
        const d = document.createElement("div"); d.className = "pin";
        d.style.left = pt[0] + "%"; d.style.top = pt[1] + "%"; d.textContent = String(idx + 1);
        d.onclick = (e) => {{ e.stopPropagation(); pins[code].splice(idx, 1); renderPins(code); }};
        box.appendChild(d);
      }});
      info.textContent = pins[code].length ? ("Pins: " + pins[code].map(p => `(${{p[0]}},${{p[1]}})`).join(" ")) : "Click image to pin detail";
    }}
    function clearPins(code) {{ pins[code] = []; renderPins(code); }}
    function clearAllPins() {{ for (const k in pins) {{ pins[k] = []; renderPins(k); }} }}

    function makeTagAndSliderHTML(code) {{
      const tbtns = TAG_SPEC.map(([k, lbl, cls]) =>
        `<button class="tagbtn" id="tg_${{code}}_${{k}}" onclick="toggleTag('${{code}}','${{k}}','${{cls}}')">${{lbl}}</button>`
      ).join("");
      return `
        <div class="tagrow">${{tbtns}}</div>
        <input type="range" min="0" max="100" step="5" value="50" id="sl_${{code}}" />
        <div class="scale"><span>0% Slop/Clich&eacute;</span><span>50%</span><span>100% Visionary</span></div>
      `;
    }}

    function wireSlider(card, code) {{
      const sl = card.querySelector("input"), lb = card.querySelector(".pct");
      sl.oninput = () => {{
        const v = Number(sl.value); vals[code] = v; lb.textContent = v + "%";
        lb.style.color = v >= 65 ? "#34d399" : (v <= 35 ? "#f87171" : "#fbbf24");
      }};
    }}

    // Build I01..I16
    const gI = document.getElementById("gridI");
    for (let i = 1; i <= 16; i++) {{
      const code = "I" + String(i).padStart(2, "0");
      vals[code] = 50; tags[code] = new Set(); pins[code] = [];
      const c = document.createElement("div"); c.className = "card";
      c.innerHTML = `
        <div class="top"><span class="code">${{code}}</span><span class="pct" id="lbl_${{code}}">50%</span></div>
        <div class="imgbox" id="box_${{code}}">
          <img src="${{IMG_BASE}}/${{code}}.png" onerror="this.onerror=null;this.src='${{CDN_BASE}}/images_i/${{code}}.png';" alt="${{code}}" />
        </div>
        <div class="pinrow"><span id="pinfo_${{code}}">Click image to pin detail</span><button class="clr" onclick="clearPins('${{code}}')">Clear</button></div>
        ${{makeTagAndSliderHTML(code)}}
      `;
      gI.appendChild(c);
      const box = c.querySelector(".imgbox");
      box.onclick = (e) => {{
        if (pins[code].length >= 4) return;
        const r = box.getBoundingClientRect();
        pins[code].push([Math.max(0, Math.min(100, Math.round((e.clientX - r.left) / r.width * 100))),
                         Math.max(0, Math.min(100, Math.round((e.clientY - r.top) / r.height * 100)))]);
        renderPins(code);
      }};
      wireSlider(c, code);
    }}

    // Build M01..M16
    const gM = document.getElementById("gridM");
    for (let i = 1; i <= 16; i++) {{
      const code = "M" + String(i).padStart(2, "0");
      vals[code] = 50; tags[code] = new Set();
      const c = document.createElement("div"); c.className = "card";
      c.innerHTML = `
        <div class="top"><span class="code">${{code}}</span><span class="pct" id="lbl_${{code}}">50%</span></div>
        <div class="thumb"><img src="${{THUMB_BASE}}/${{code}}.png" onerror="this.onerror=null;this.src='${{CDN_BASE}}/thumbs_m/${{code}}.png';" alt="${{code}}" /></div>
        <audio controls preload="none">
          <source src="${{AUDIO_BASE}}/${{code}}.mp3" type="audio/mpeg" />
          <source src="${{CDN_BASE}}/audio_m/${{code}}.mp3" type="audio/mpeg" />
        </audio>
        ${{makeTagAndSliderHTML(code)}}
      `;
      gM.appendChild(c);
      const au = c.querySelector("audio"); audios.push(au);
      au.addEventListener("play", () => {{ stopAllAudio(au); c.classList.add("playing"); }});
      au.addEventListener("pause", () => c.classList.remove("playing"));
      au.addEventListener("ended", () => c.classList.remove("playing"));
      wireSlider(c, code);
    }}

    // Build T01..T16
    const gT = document.getElementById("gridT");
    for (let i = 1; i <= 16; i++) {{
      const code = "T" + String(i).padStart(2, "0");
      vals[code] = 50; tags[code] = new Set();
      const c = document.createElement("div"); c.className = "card";
      const safeTxt = (TEXTS_T[code] || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
      c.innerHTML = `
        <div class="top"><span class="code">${{code}}</span><span class="pct" id="lbl_${{code}}">50%</span></div>
        <div class="prose">${{safeTxt}}</div>
        ${{makeTagAndSliderHTML(code)}}
      `;
      gT.appendChild(c);
      wireSlider(c, code);
    }}

    function resetGroup(prefix, n) {{
      for (let i = 1; i <= n; i++) {{
        const code = prefix + String(i).padStart(2, "0");
        vals[code] = 50;
        const sl = document.getElementById("sl_" + code), lb = document.getElementById("lbl_" + code);
        if (sl) sl.value = 50;
        if (lb) {{ lb.textContent = "50%"; lb.style.color = "#cbd5e1"; }}
        tags[code].clear();
        TAG_SPEC.forEach(([k, _, cls]) => {{ const b = document.getElementById(`tg_${{code}}_${{k}}`); if (b) b.classList.remove(cls); }});
      }}
    }}

    function exportBlock(which) {{
      const groups = which === "ALL" ? [["I",16],["M",16],["T",16]] : [[which,16]];
      const parts = [];
      for (const [pref, n] of groups) {{
        const arr = [];
        for (let i = 1; i <= n; i++) {{
          const code = pref + String(i).padStart(2, "0");
          const tg = Array.from(tags[code]).sort().join("+");
          const pn = (pins[code] || []).map(p => `@(${{p[0]}},${{p[1]}})`).join("");
          arr.push(`${{code}}:${{vals[code]}}%${{tg ? "[" + tg + "]" : ""}}${{pn}}`);
        }}
        parts.push(arr.join(" "));
      }}
      const txt = "TRIMODAL_V1_RATINGS: " + parts.join(" | ");
      const box = document.getElementById("outBox");
      box.value = txt; box.select();
      if (navigator.clipboard) {{
        navigator.clipboard.writeText(txt).then(() => {{
          document.getElementById("copyMsg").textContent = "Copied TRIMODAL_V1_RATINGS to clipboard! Paste into chat for full tri-modal scoring.";
        }});
      }}
    }}

    // =========================================================================
    // TAB 4: TRI-MODAL RANDOM FEATURE-SPACE EXPLORER (IMAGE + MUSIC + TEXT!)
    // =========================================================================
    let explorersInited = false;
    function initExplorers() {{
      if (explorersInited) return;
      explorersInited = true;
      randomizeLiveImg();
      randomizeMusicSpace(false);
      jumpRandomText();
    }}

    // 4A: Live 12-D Image Explorer
    const PALETTES = [
      [[0,[8,9,14]],[0.32,[28,38,60]],[0.62,[194,58,36]],[0.84,[238,172,78]],[1,[250,244,225]]],
      [[0,[246,244,236]],[0.30,[216,210,198]],[0.58,[188,42,38]],[0.82,[52,50,55]],[1,[14,14,18]]],
      [[0,[6,12,20]],[0.32,[16,52,70]],[0.62,[38,142,145]],[0.84,[198,218,174]],[1,[248,246,236]]],
      [[0,[244,240,232]],[0.30,[204,196,176]],[0.56,[176,74,42]],[0.80,[36,88,78]],[1,[16,24,28]]]
    ];
    let liveZ = null, imgPush = 0;
    function sampleRamp(t, stops) {{
      t = Math.max(0, Math.min(1, t));
      for (let i = 0; i < stops.length - 1; i++) {{
        const [p0, c0] = stops[i], [p1, c1] = stops[i+1];
        if (t >= p0 && t <= p1) {{ const u = (t-p0)/Math.max(1e-6,p1-p0); return [c0[0]+u*(c1[0]-c0[0]),c0[1]+u*(c1[1]-c0[1]),c0[2]+u*(c1[2]-c0[2])]; }}
      }}
      return stops[stops.length-1][1];
    }}
    function randomizeLiveImg() {{
      imgPush = 0;
      liveZ = {{ fold:[3,5,7,9,11][Math.floor(Math.random()*5)], f1:1.6+Math.random()*5.0, f2:1.4+Math.random()*5.4,
        warp:0.5+Math.random()*2.5, spikeAmp:0.2+Math.random()*1.3, sx:(Math.random()-0.5)*1.1, sy:(Math.random()-0.5)*1.1,
        bars:3+Math.floor(Math.random()*6), voidB:0.3+Math.random()*0.9, sharp:1.4+Math.random()*5.0,
        pal:Math.floor(Math.random()*PALETTES.length), ang:Math.random()*6.28, seed:Math.floor(Math.random()*99999) }};
      drawLiveImg();
    }}
    function pushLiveImg() {{
      if (!liveZ) randomizeLiveImg();
      imgPush += 1;
      liveZ.voidB = Math.min(2.1, liveZ.voidB + 0.25); liveZ.sharp = Math.min(10.5, liveZ.sharp + 1.3);
      liveZ.spikeAmp = Math.min(2.1, liveZ.spikeAmp + 0.22); liveZ.ang += 0.16;
      drawLiveImg();
    }}
    function drawLiveImg() {{
      const cv = document.getElementById("liveImgCanvas"), ctx = cv.getContext("2d");
      const W = 384, H = 384, im = ctx.createImageData(W, H), d = im.data, z = liveZ, stops = PALETTES[z.pal];
      const ca = Math.cos(z.ang), sa = Math.sin(z.ang);
      let st = z.seed + 19; const rnd = () => {{ st = (st*1664525+1013904223)>>>0; return st/4294967296; }};
      const bs = []; for (let b=0; b<z.bars; b++) bs.push({{cx:(rnd()-0.5)*1.3,cy:(rnd()-0.5)*1.3,th:rnd()*3.14,len:0.25+rnd()*0.6,thk:0.014+rnd()*0.04,pol:rnd()>0.45?1:-1}});
      for (let py=0; py<H; py++) {{
        const ny=(py/H)*2-1;
        for (let px=0; px<W; px++) {{
          const nx=(px/W)*2-1, rx=nx*ca-ny*sa, ry=nx*sa+ny*ca;
          const wx=rx+0.26*z.warp*Math.sin(z.f1*ry+0.6*rx), wy=ry+0.26*z.warp*Math.cos(z.f2*rx-0.6*ry);
          let q=0; for (let m=0; m<z.fold; m++) {{ const th=Math.PI*m/z.fold; q+=Math.cos((2.4+0.4*z.f1)*(wx*Math.cos(th)+wy*Math.sin(th))); }}
          q/=z.fold;
          const dx=nx-z.sx, dy=ny-z.sy, r2=dx*dx+dy*dy, env=Math.exp(-z.voidB*(nx*nx+ny*ny)*0.85);
          const sp=z.spikeAmp*Math.exp(-8*r2)*Math.cos(8.5*Math.sqrt(r2+0.002)-Math.atan2(dy,dx)*2);
          let f=0.5+0.48*Math.tanh(z.sharp*(0.55*q*env+0.45*sp));
          for (let b=0; b<bs.length; b++) {{
            const B=bs[b], bx=nx-B.cx, by=ny-B.cy, lx=bx*Math.cos(B.th)+by*Math.sin(B.th), ly=-bx*Math.sin(B.th)+by*Math.cos(B.th);
            const qx=Math.abs(lx)-B.len, qy=Math.abs(ly)-B.thk, sdf=Math.hypot(Math.max(qx,0),Math.max(qy,0))+Math.min(Math.max(qx,qy),0);
            if (sdf<0.007) {{ const cvg=Math.max(0,Math.min(1,(0.007-sdf)/0.014)); f=f*(1-0.85*cvg)+(B.pol>0?0.94:0.06)*(0.85*cvg); }}
          }}
          const rgb=sampleRamp(f,stops), idx=(py*W+px)*4;
          d[idx]=rgb[0]; d[idx+1]=rgb[1]; d[idx+2]=rgb[2]; d[idx+3]=255;
        }}
      }}
      ctx.putImageData(im, 0, 0);
      document.getElementById("liveImgCoords").textContent = `steps=${{imgPush}} | fold=${{z.fold}}, f=(${{z.f1.toFixed(1)}},${{z.f2.toFixed(1)}}), warp=${{z.warp.toFixed(2)}}, spike=${{z.spikeAmp.toFixed(2)}}, void=${{z.voidB.toFixed(2)}}, sharp=${{z.sharp.toFixed(1)}}`;
    }}

    // 4B: Live 10-D WebAudio Music Explorer
    let actx = null, liveNodes = [], musicZ = null, mPush = 0;
    function stopLiveSynth() {{ liveNodes.forEach(n => {{ try{{n.stop();}}catch(e){{}} }}); liveNodes = []; }}
    function midiToHz(m) {{ return 440 * Math.pow(2, (m - 69) / 12); }}
    function buildNotesFromZ(z) {{
      let st = z.seed + 31; const rnd = () => {{ st=(st*1664525+1013904223)>>>0; return st/4294967296; }};
      const sc = [0,2,4,5,7,9,11], al = [1,3,6,8,10];
      for (let i=0; i<Math.round(z.chrom*3); i++) sc.push(al[(z.seed+i*2)%al.length]);
      sc.sort((a,b)=>a-b);
      const ns = [], step = 30.0 / z.bpm; let t=0, deg=Math.floor(rnd()*sc.length), bar=0;
      while (t < 8.0) {{
        const bs = (z.odd > 0.5 && bar % 3 === 2) ? 7 : 8, rt = 43 + sc[(bar*2)%sc.length];
        ns.push({{t, d:bs*step*0.9, p:rt, voice:"bass", v:0.26}});
        for (let k=0; k<bs; k++) {{
          const tk = t + k*step; if (tk > 8.1) break;
          if (z.ost > 0.45 && k%2===0) ns.push({{t:tk, d:step*0.6, p:rt+12+(k%4===2?7:0), voice:"ost", v:0.13}});
          if (rnd() < z.sil) continue;
          deg = (deg + (rnd()<z.leap ? (rnd()>0.5?4:-3) : (rnd()>0.5?1:-1)) + sc.length*4) % sc.length;
          let p = 60 + sc[deg] + (rnd()<0.2 ? 12 : 0), isSp = false;
          if (rnd() < z.spike && k === bs-1) {{ p += 6.30; isSp = true; }}
          ns.push({{t:tk+(rnd()<z.sync?step*0.5:0), d:step*(1.1+rnd()*1.3), p, voice:isSp?"spike":"lead", v:0.34}});
        }}
        t += bs*step; bar++;
      }}
      return ns;
    }}
    function renderMusicPca(lxy) {{
      const svg = document.getElementById("musicPcaSvg"), dc = {{"Classical":"#3b82c4","Jazz":"#10b981","RockMetal":"#f59e0b"}};
      let o = `<rect x="-122" y="-122" width="244" height="244" fill="#020617" rx="8"/>`;
      for (const p of M_PCA.points) o += `<circle cx="${{(p.xy[0]*96).toFixed(1)}}" cy="${{(-p.xy[1]*96).toFixed(1)}}" r="2.5" fill="${{dc[p.domain]||'#94a3b8'}}" opacity="0.5"/>`;
      if (lxy) o += `<circle cx="${{(lxy[0]*96).toFixed(1)}}" cy="${{(-lxy[1]*96).toFixed(1)}}" r="6" fill="#fbbf24" stroke="#fff" stroke-width="1.5"/>`;
      svg.innerHTML = o;
    }}
    function playMusicZ() {{
      stopLiveSynth();
      if (!actx) actx = new (window.AudioContext || window.webkitAudioContext)();
      if (actx.state === "suspended") actx.resume();
      const ns = buildNotesFromZ(musicZ), cv = document.getElementById("rollCanvas"), ctx = cv.getContext("2d");
      ctx.fillStyle = "#020617"; ctx.fillRect(0,0,cv.width,cv.height);
      const t0 = actx.currentTime + 0.05, mast = actx.createGain(); mast.gain.value = 0.5; mast.connect(actx.destination);
      for (const n of ns) {{
        const x=(n.t/8.6)*cv.width, w=Math.max(5,(n.d/8.6)*cv.width), y=cv.height-((n.p-36)/56)*(cv.height-16)-8;
        ctx.fillStyle = n.voice==="spike"?"#c084fc":(n.voice==="lead"?"#fbbf24":(n.voice==="ost"?"#38bdf8":"#475569"));
        ctx.fillRect(x,y-2.5,w,5);
        const osc = actx.createOscillator(), g = actx.createGain();
        osc.type = n.voice==="bass"?"triangle":"sine"; osc.frequency.setValueAtTime(midiToHz(n.p), t0+n.t);
        g.gain.setValueAtTime(0.0001, t0+n.t); g.gain.exponentialRampToValueAtTime(n.v, t0+n.t+0.02); g.gain.exponentialRampToValueAtTime(0.0001, t0+n.t+n.d+0.3);
        osc.connect(g); g.connect(mast); osc.start(t0+n.t); osc.stop(t0+n.t+n.d+0.35); liveNodes.push(osc);
      }}
    }}
    function randomizeMusicSpace(play) {{
      mPush = 0;
      musicZ = {{ seed:Math.floor(Math.random()*99999), bpm:80+Math.random()*64, chrom:Math.random(), spike:Math.random()*0.35,
        odd:Math.random(), sync:Math.random()*0.6, sil:0.16+Math.random()*0.46, leap:0.1+Math.random()*0.55, ost:Math.random() }};
      document.getElementById("mCoords").textContent = `steps=0 | bpm=${{Math.round(musicZ.bpm)}}, chrom=${{musicZ.chrom.toFixed(2)}}, spike=${{musicZ.spike.toFixed(2)}}, sync=${{musicZ.sync.toFixed(2)}}, silFG=${{musicZ.sil.toFixed(2)}}`;
      renderMusicPca([Math.max(-1,Math.min(1,(musicZ.chrom-0.4)*1.4)), Math.max(-1,Math.min(1,(musicZ.ost-0.5)*1.3))]);
      if (play) playMusicZ();
    }}
    function pushMusicVector() {{
      if (!musicZ) randomizeMusicSpace(false);
      mPush++; musicZ.chrom=Math.min(0.95,musicZ.chrom+0.16); musicZ.sync=Math.min(0.7,musicZ.sync+0.12); musicZ.spike=Math.min(0.45,musicZ.spike+0.08);
      document.getElementById("mCoords").textContent = `steps=${{mPush}} | bpm=${{Math.round(musicZ.bpm)}}, chrom=${{musicZ.chrom.toFixed(2)}}, spike=${{musicZ.spike.toFixed(2)}}, sync=${{musicZ.sync.toFixed(2)}}, silFG=${{musicZ.sil.toFixed(2)}}`;
      renderMusicPca([Math.max(-1,Math.min(1,(musicZ.chrom-0.4)*1.4)), Math.max(-1,Math.min(1,(musicZ.ost-0.5)*1.3))]);
      playMusicZ();
    }}

    // 4C: 1536-D Random Text Explorer (RT01..RT12)
    let curRT = 0, rtRev = false;
    function renderTxtPca() {{
      const svg = document.getElementById("txtPcaSvg");
      let o = `<rect x="-122" y="-122" width="244" height="244" fill="#020617" rx="8"/>`;
      for (const p of RT_ATLAS.ai_slop_cloud_xy) o += `<circle cx="${{(p[0]*96).toFixed(1)}}" cy="${{(-p[1]*96).toFixed(1)}}" r="2.7" fill="#ef4444" opacity="0.45"/>`;
      for (const p of RT_ATLAS.lit_cloud_xy) o += `<circle cx="${{(p[0]*96).toFixed(1)}}" cy="${{(-p[1]*96).toFixed(1)}}" r="2.7" fill="#10b981" opacity="0.45"/>`;
      RT_ATLAS.items.forEach((it, idx) => {{
        const x=(it.caller.pca_xy[0]*96).toFixed(1), y=(-it.caller.pca_xy[1]*96).toFixed(1), sel=idx===curRT;
        o += `<circle cx="${{x}}" cy="${{y}}" r="${{sel?6.2:3.8}}" fill="${{sel?'#fbbf24':'#38bdf8'}}" stroke="#020617" stroke-width="1.2" style="cursor:pointer" onclick="selectRT(${{idx}})"/>`;
      }});
      o += `<circle cx="-106" cy="111" r="3" fill="#10b981"/><text x="-99" y="114" fill="#cbd5e1" font-size="8">Literary</text>`;
      o += `<circle cx="-46" cy="111" r="3" fill="#ef4444"/><text x="-39" y="114" fill="#cbd5e1" font-size="8">AI Slop</text>`;
      o += `<circle cx="14" cy="111" r="3" fill="#fbbf24"/><text x="21" y="114" fill="#cbd5e1" font-size="8">Random 1536-D</text>`;
      svg.innerHTML = o;
    }}
    function selectRT(idx) {{
      curRT = idx; const it = RT_ATLAS.items[idx], c = it.caller;
      document.getElementById("rtProse").textContent = it.text;
      document.getElementById("rtCoords").textContent = `${{it.code}} | 1536-D Random Coord: ${{it.coords}}`;
      document.getElementById("rtScoreBox").textContent = `Text Caller: ${{c.caller_pct}}% | Layer-Cake LitProb: ${{(c.p_layer_cake*100).toFixed(0)}}% | 1536-D Bulge: ${{c.bulge_1536d}} | PPL: ${{c.ppl}} | Dist-2: ${{c.dist2}}`;
      renderTxtPca();
    }}
    function jumpRandomText() {{
      let nxt = Math.floor(Math.random() * RT_ATLAS.items.length);
      if (RT_ATLAS.items.length > 1 && nxt === curRT) nxt = (nxt + 1) % RT_ATLAS.items.length;
      selectRT(nxt);
    }}
    function toggleRevealRT() {{
      rtRev = !rtRev;
      document.getElementById("rtScoreBox").style.display = rtRev ? "block" : "none";
      document.getElementById("rtRevBtn").textContent = rtRev ? "🙈 Hide Score" : "👁 Reveal Score";
    }}
  </script>
</body>
</html>
"""
    with open(html_path, "w") as f:
        f.write(html)
    print(f"Built Unified Tri-Modal Visionary Website -> {html_path} (cdn_ref={cdn_ref})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdn-ref", default="visionary-creativity")
    args = ap.parse_args()
    build_html(cdn_ref=args.cdn_ref)
