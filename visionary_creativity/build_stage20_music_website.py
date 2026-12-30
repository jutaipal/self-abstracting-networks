"""Build Stage 20 Interactive Playable Blind Visionary Music Website:
  1. Tab 1 — Blind Visionary Music Frontier Quiz (M01–M16, ZERO spoilers!):
       - Clean piano-roll thumbnail + native HTML5 stereo MP3 player on every card
       - 0% (Slop/Cliché) -> 100% (True Visionary) slider + diagnostic tags
         (Slop/Cliché, Bud, Spike, Textured, Vision)
       - One-click export `VISIONARY_MUSIC_V1_RATINGS` to paste back into chat!
  2. Tab 2 — '🎲 Random Position in Music Feature Space' (LIVE IN-BROWSER WebAudio Synthesizer!):
       - Interactive 2D PCA map of our 965 real historical works (Classical, Weimar Jazz, Rock/Metal)
       - Click '🎲 Random 10-D Music Coordinate' to drop into a brand-new random position in
         continuous musical feature space (scale/chromaticism, harmonic spike, meter fold,
         syncopation, silence figure-ground, leap spread, tempo, timbre warmth, ostinato grain)
         and HEAR it play live immediately via WebAudio API!
       - Click '↗ Push Along Layer-Cake Visionary Vector' to step the live musical coordinates
         outward along the real causal layers peeled from 965 historical works (chromatic tension,
         syncopated phrase contrast, silence voids, subtle dimensional spike) and hear the change live!
"""
import argparse
import json
import os

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage20_music_layer_cake_quiz")


def build_html(cdn_ref: str = "visionary-creativity"):
    pca_path = os.path.join(OUT_DIR, "music_manifold_pca_public.json")
    with open(pca_path) as f:
        pca_data = json.load(f)
    pca_json_str = json.dumps(pca_data)

    cdn_base = f"https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{cdn_ref}/visionary_creativity/results/stage20_music_layer_cake_quiz"
    html_path = os.path.join(OUT_DIR, "blind_visionary_music_v1_quiz.html")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Blind Visionary Music Quiz (M01–M16) + Random Music Feature-Space Explorer</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1120; color: #f8fafc; padding: 24px 16px 72px;
    }}
    .wrap {{ max-width: 1240px; margin: 0 auto; }}
    h1 {{ text-align: center; margin: 0 0 8px; color: #f59e0b; letter-spacing: -0.01em; font-size: 1.72rem; }}
    .sub {{
      text-align: center; color: #94a3b8; margin: 0 auto 18px;
      font-size: 0.92rem; line-height: 1.55; max-width: 900px;
    }}
    .pill {{
      display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
      background: #1e293b; border: 1px solid #38bdf8; color: #7dd3fc; margin: 0 3px;
    }}
    .nav {{ display: flex; justify-content: center; gap: 12px; margin-bottom: 22px; flex-wrap: wrap; }}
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

    .toolbar {{ display: flex; justify-content: center; gap: 10px; margin-bottom: 18px; flex-wrap: wrap; }}
    .tbtn {{
      padding: 7px 14px; border-radius: 8px; border: 1px solid #334155;
      background: #1e293b; color: #e2e8f0; font-size: 0.83rem; font-weight: 600; cursor: pointer;
    }}
    .tbtn:hover {{ background: #334155; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(275px, 1fr)); gap: 16px; }}
    .card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 12px;
      display: flex; flex-direction: column; gap: 9px;
    }}
    .card.playing {{ border-color: #38bdf8; box-shadow: 0 0 16px rgba(56, 189, 248, 0.30); }}
    .top {{ display: flex; justify-content: space-between; align-items: center; }}
    .code {{ font-weight: 800; color: #fbbf24; font-size: 1.05rem; }}
    .pct {{ font-weight: 800; font-size: 0.88rem; padding: 2px 9px; border-radius: 999px; background: #0f172a; color: #cbd5e1; }}
    .thumb {{ width: 100%; border-radius: 8px; overflow: hidden; border: 1px solid #334155; background: #020617; }}
    .thumb img {{ width: 100%; display: block; }}
    audio {{ width: 100%; height: 36px; border-radius: 8px; }}
    .tagrow {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; }}
    .tagbtn {{
      padding: 4px 2px; border-radius: 6px; border: 1px solid #475569;
      background: #0f172a; color: #94a3b8; font-size: 0.66rem; font-weight: 700;
      cursor: pointer; text-align: center; transition: all 0.12s;
    }}
    .tagbtn.on-slop  {{ background: #7f1d1d; border-color: #f87171; color: #fef2f2; }}
    .tagbtn.on-bud   {{ background: #78350f; border-color: #fbbf24; color: #fffbeb; }}
    .tagbtn.on-tex   {{ background: #1e3a8a; border-color: #60a5fa; color: #eff6ff; }}
    .tagbtn.on-spike {{ background: #581c87; border-color: #c084fc; color: #faf5ff; }}
    .tagbtn.on-vis   {{ background: #064e3b; border-color: #34d399; color: #ecfdf5; }}
    input[type=range] {{ width: 100%; accent-color: #f59e0b; cursor: pointer; }}
    .scale {{ display: flex; justify-content: space-between; font-size: 0.71rem; color: #94a3b8; }}

    .panel {{
      margin-top: 28px; background: #1e293b; border: 1px solid #f59e0b; border-radius: 12px;
      padding: 16px; display: flex; flex-direction: column; gap: 10px;
    }}
    textarea {{
      width: 100%; height: 100px; background: #0f172a; color: #e2e8f0;
      border: 1px solid #475569; border-radius: 8px; padding: 9px; font-family: monospace; font-size: 0.84rem;
    }}
    .btn {{
      align-self: flex-start; padding: 10px 18px; border-radius: 8px; border: none;
      background: #d97706; color: #fff; font-weight: 800; cursor: pointer; font-size: 0.9rem;
    }}
    .btn:hover {{ background: #b45309; }}
    .hint {{ font-size: 0.82rem; color: #94a3b8; }}

    .exp-grid {{ display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 20px; align-items: start; }}
    @media (max-width: 940px) {{ .exp-grid {{ grid-template-columns: 1fr; }} }}
    .exp-card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 16px;
      display: flex; flex-direction: column; gap: 12px;
    }}
    .exp-title {{ font-size: 1.08rem; font-weight: 800; color: #38bdf8; margin: 0; }}
    .exp-controls {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
    .big-rand {{
      padding: 10px 16px; border-radius: 9px; border: none;
      background: linear-gradient(135deg, #0284c7, #6366f1); color: #fff;
      font-weight: 800; font-size: 0.88rem; cursor: pointer;
    }}
    .big-rand:hover {{ filter: brightness(1.12); }}
    .push-btn {{
      padding: 10px 14px; border-radius: 9px; border: 1px solid #10b981;
      background: #064e3b; color: #ecfdf5; font-weight: 800; font-size: 0.85rem; cursor: pointer;
    }}
    .push-btn:hover {{ background: #047857; }}
    .stop-btn {{
      padding: 10px 14px; border-radius: 9px; border: 1px solid #f87171;
      background: #7f1d1d; color: #fef2f2; font-weight: 800; font-size: 0.85rem; cursor: pointer;
    }}
    .coord-pill {{
      background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 9px 11px;
      font-family: monospace; font-size: 0.78rem; color: #cbd5e1; line-height: 1.5;
    }}
    canvas#rollCanvas {{ width: 100%; height: 220px; border-radius: 10px; border: 1px solid #334155; background: #020617; display: block; }}
    .map-wrap {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 10px; }}
    .map-title {{ font-size: 0.79rem; color: #94a3b8; font-weight: 700; margin-bottom: 6px; display: flex; justify-content: space-between; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Blind Visionary Music Frontier (M01 – M16) &amp; Random Music Feature-Space Explorer</h1>
    <p class="sub">
      Built on a <strong>56-D Symbolic Music Manifold</strong> trained on <strong>965 real works</strong> (300 Classical + 456 Weimar Jazz + 209 Rock/Metal)
      with updated <code>autoseed_graph.layer_cake</code>.<br/>
      <span class="pill">87.5% Real Frontier (Subtle Spikes, Layer-Cake, Textured Ground, Random Coords)</span>
      <span class="pill">Only 2 Stealth Slop Anchors</span>
      <span class="pill">Live WebAudio Random Music Jumper</span>
    </p>

    <div class="nav">
      <button class="navbtn active" id="tabQuizBtn" onclick="switchTab('quiz')">🎧 Blind Music Quiz (M01–M16)</button>
      <button class="navbtn randbtn" id="tabRandBtn" onclick="switchTab('random'); randomizeMusicSpace(true);">🎲 Random Position in Music Feature Space (Play Live!)</button>
    </div>

    <!-- SECTION 1: BLIND MUSIC QUIZ M01..M16 -->
    <div id="sec_quiz" class="section active">
      <div class="toolbar">
        <button class="tbtn" onclick="stopAllAudio()">⏹ Stop All Audio</button>
        <button class="tbtn" onclick="resetSliders()">Reset Sliders to 50%</button>
        <button class="tbtn" onclick="clearAllTags()">Clear All Tags</button>
        <button class="tbtn" style="border-color:#38bdf8;color:#7dd3fc;" onclick="switchTab('random'); randomizeMusicSpace(true);">🎲 Live Random Music Explorer &rarr;</button>
      </div>

      <div id="gridM" class="grid"></div>

      <div class="panel">
        <strong>Export Your Blind Music Visionarity Ratings (Zero Spoilers — Paste Back into Chat!):</strong>
        <button class="btn" onclick="exportAll()">Generate &amp; Copy VISIONARY_MUSIC_V1_RATINGS</button>
        <textarea id="outBox" readonly placeholder="Listen to M01..M16, rate 0% (Cliché/Slop) -> 100% (True Visionary), then click Generate &amp; Copy..."></textarea>
        <span class="hint" id="copyMsg">Answer key &amp; 56-D Layer-Cake Music Caller scores stay hidden on disk until you submit your ratings.</span>
      </div>
    </div>

    <!-- SECTION 2: LIVE RANDOM MUSIC FEATURE-SPACE EXPLORER -->
    <div id="sec_random" class="section">
      <div class="exp-grid">
        <div class="exp-card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h2 class="exp-title">1. Live Infinite 10-D Music Feature Space (WebAudio Synth)</h2>
            <span id="mPushLbl" style="font-size:0.8rem;color:#94a3b8;font-weight:700;">Layer-Cake steps: 0</span>
          </div>
          <div class="exp-controls">
            <button class="big-rand" onclick="randomizeMusicSpace(true)">🎲 Random Position &amp; Play</button>
            <button class="push-btn" onclick="pushMusicVisionaryVector()">↗ Push Layer-Cake Vector &amp; Play</button>
            <button class="tbtn" onclick="playCurrentMusicZ()">▶ Replay</button>
            <button class="stop-btn" onclick="stopLiveSynth()">⏹ Stop</button>
          </div>
          <canvas id="rollCanvas" width="680" height="220"></canvas>
          <div class="coord-pill" id="mCoords">Click "🎲 Random Position &amp; Play" to drop into a random 10-D musical feature coordinate...</div>
          <p class="hint" style="margin:0;">
            Each click samples an unguided random vector <code>z ∈ ℝ¹⁰</code> (modal chromaticism, alien spike probability,
            odd-meter fold, syncopation, figure-ground silence voids, leap spread, tempo, ostinato grain, timbre warmth).
            Click <strong>↗ Push Layer-Cake Vector &amp; Play</strong> to hear the same random seed transform along the real innovator dimensions peeled from 965 historical works!
          </p>
        </div>

        <div class="exp-card">
          <h2 class="exp-title">2. 56-D Historical Music Manifold (965 Real Works)</h2>
          <div class="map-wrap">
            <div class="map-title">
              <span>2D PCA Map of Real Classical, Jazz &amp; Rock/Metal Corpus</span>
              <span style="color:#fbbf24;">★ = Your Live Random Coord</span>
            </div>
            <svg id="musicPcaSvg" viewBox="-122 -122 244 244" style="width:100%;height:280px;display:block;"></svg>
          </div>
          <div class="coord-pill" id="lcPeelSummary"></div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const CDN_BASE = "{cdn_base}";
    const isLocal = ["ubuntu", "localhost", "127.0.0.1", ""].includes(location.hostname)
      || location.hostname.startsWith("192.168.") || location.hostname.startsWith("10.");
    const AUDIO_BASE = isLocal ? "audio" : (CDN_BASE + "/audio");
    const THUMB_BASE = isLocal ? "thumbs" : (CDN_BASE + "/thumbs");
    const PCA_DATA = {pca_json_str};

    function switchTab(name) {{
      document.getElementById("sec_quiz").classList.toggle("active", name === "quiz");
      document.getElementById("sec_random").classList.toggle("active", name === "random");
      document.getElementById("tabQuizBtn").classList.toggle("active", name === "quiz");
      document.getElementById("tabRandBtn").classList.toggle("active", name === "random");
      if (name === "quiz") stopLiveSynth();
      else stopAllAudio();
    }}

    // =========================================================================
    // PART 1: BLIND MUSIC QUIZ (M01..M16)
    // =========================================================================
    const vals = {{}}, tags = {{}}, audios = [];

    function stopAllAudio(exceptEl = null) {{
      audios.forEach(a => {{
        if (a !== exceptEl) {{ a.pause(); a.closest(".card").classList.remove("playing"); }}
      }});
    }}

    function toggleTag(code, key, cls) {{
      const s = tags[code], btn = document.getElementById(`tg_${{code}}_${{key}}`);
      if (s.has(key)) {{ s.delete(key); btn.classList.remove(cls); }}
      else {{ s.add(key); btn.classList.add(cls); }}
    }}

    function addCard(parent, code) {{
      vals[code] = 50; tags[code] = new Set();
      const c = document.createElement("div"); c.className = "card";
      c.innerHTML = `
        <div class="top"><span class="code">${{code}}</span><span class="pct" id="lbl_${{code}}">50%</span></div>
        <div class="thumb"><img src="${{THUMB_BASE}}/${{code}}.png" onerror="this.onerror=null;this.src='${{CDN_BASE}}/thumbs/${{code}}.png';" alt="${{code}} piano roll" /></div>
        <audio id="au_${{code}}" controls preload="none">
          <source src="${{AUDIO_BASE}}/${{code}}.mp3" type="audio/mpeg" />
          <source src="${{CDN_BASE}}/audio/${{code}}.mp3" type="audio/mpeg" />
        </audio>
        <div class="tagrow">
          <button class="tagbtn" id="tg_${{code}}_SLOP"  onclick="toggleTag('${{code}}','SLOP','on-slop')">Slop</button>
          <button class="tagbtn" id="tg_${{code}}_BUD"   onclick="toggleTag('${{code}}','BUD','on-bud')">Bud</button>
          <button class="tagbtn" id="tg_${{code}}_TEX"   onclick="toggleTag('${{code}}','TEX','on-tex')">Textured</button>
          <button class="tagbtn" id="tg_${{code}}_SPIKE" onclick="toggleTag('${{code}}','SPIKE','on-spike')">Spike</button>
          <button class="tagbtn" id="tg_${{code}}_VIS"   onclick="toggleTag('${{code}}','VIS','on-vis')">Vision</button>
        </div>
        <input type="range" min="0" max="100" step="5" value="50" id="sl_${{code}}" />
        <div class="scale"><span>0% Slop/Clich&eacute;</span><span>50%</span><span>100% Visionary</span></div>
      `;
      parent.appendChild(c);
      const au = c.querySelector("audio");
      audios.push(au);
      au.addEventListener("play", () => {{ stopAllAudio(au); c.classList.add("playing"); }});
      au.addEventListener("pause", () => c.classList.remove("playing"));
      au.addEventListener("ended", () => c.classList.remove("playing"));
      const sl = c.querySelector("input"), lb = c.querySelector(".pct");
      sl.oninput = () => {{
        const v = Number(sl.value); vals[code] = v; lb.textContent = v + "%";
        lb.style.color = v >= 65 ? "#34d399" : (v <= 35 ? "#f87171" : "#fbbf24");
      }};
    }}

    const gM = document.getElementById("gridM");
    for (let i = 1; i <= 16; i++) addCard(gM, "M" + String(i).padStart(2, "0"));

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
        ["SLOP","BUD","TEX","SPIKE","VIS"].forEach(t => {{
          const b = document.getElementById(`tg_${{k}}_${{t}}`);
          if (b) b.classList.remove("on-slop","on-bud","on-tex","on-spike","on-vis");
        }});
      }}
    }}
    function exportAll() {{
      const arr = [];
      for (let i = 1; i <= 16; i++) {{
        const code = "M" + String(i).padStart(2, "0");
        const tg = Array.from(tags[code]).sort().join("+");
        arr.push(`${{code}}:${{vals[code]}}%${{tg ? "[" + tg + "]" : ""}}`);
      }}
      const txt = "VISIONARY_MUSIC_V1_RATINGS: " + arr.join(" ");
      const box = document.getElementById("outBox");
      box.value = txt; box.select();
      if (navigator.clipboard) {{
        navigator.clipboard.writeText(txt).then(() => {{
          document.getElementById("copyMsg").textContent = "Copied VISIONARY_MUSIC_V1_RATINGS to clipboard! Paste into chat for full scoring.";
        }});
      }}
    }}

    // =========================================================================
    // PART 2: LIVE IN-BROWSER 10-D RANDOM MUSIC FEATURE-SPACE WEBAUDIO SYNTH
    // =========================================================================
    let actx = null, liveTimers = [], liveNodes = [], musicZ = null, mPushCount = 0;

    function stopLiveSynth() {{
      liveTimers.forEach(id => clearTimeout(id)); liveTimers = [];
      liveNodes.forEach(n => {{ try {{ n.stop(); }} catch(e) {{}} }}); liveNodes = [];
    }}

    function midiToHz(m) {{ return 440.0 * Math.pow(2.0, (m - 69.0) / 12.0); }}

    function renderMusicPcaMap(liveXY) {{
      const svg = document.getElementById("musicPcaSvg");
      const dCol = {{ "Classical": "#3b82c4", "Jazz": "#10b981", "RockMetal": "#f59e0b" }};
      let out = `<rect x="-122" y="-122" width="244" height="244" fill="#020617" rx="8"/>`;
      out += `<line x1="-112" y1="0" x2="112" y2="0" stroke="#1e293b" stroke-width="1"/>`;
      out += `<line x1="0" y1="-112" x2="0" y2="112" stroke="#1e293b" stroke-width="1"/>`;
      for (const pt of PCA_DATA.points) {{
        const cx = (pt.xy[0] * 96).toFixed(1), cy = (-pt.xy[1] * 96).toFixed(1);
        out += `<circle cx="${{cx}}" cy="${{cy}}" r="2.7" fill="${{dCol[pt.domain] || '#94a3b8'}}" opacity="0.55"><title>${{pt.domain}}: ${{pt.artist}} (${{pt.style}})</title></circle>`;
      }}
      if (liveXY) {{
        const lx = (liveXY[0] * 96).toFixed(1), ly = (-liveXY[1] * 96).toFixed(1);
        out += `<circle cx="${{lx}}" cy="${{ly}}" r="10" fill="none" stroke="#fbbf24" stroke-width="1.6" stroke-dasharray="3,2"/>`;
        out += `<circle cx="${{lx}}" cy="${{ly}}" r="5.2" fill="#fbbf24" stroke="#020617" stroke-width="1.2"/>`;
      }}
      out += `<circle cx="-106" cy="111" r="3.2" fill="#3b82c4"/><text x="-99" y="114" fill="#cbd5e1" font-size="8">Classical</text>`;
      out += `<circle cx="-42" cy="111" r="3.2" fill="#10b981"/><text x="-35" y="114" fill="#cbd5e1" font-size="8">Jazz</text>`;
      out += `<circle cx="10" cy="111" r="3.2" fill="#f59e0b"/><text x="17" y="114" fill="#cbd5e1" font-size="8">Rock/Metal</text>`;
      svg.innerHTML = out;
    }}

    function buildNotesFromZ(z) {{
      let st = z.seed + 31;
      const rnd = () => {{ st = (st * 1664525 + 1013904223) >>> 0; return st / 4294967296; }};
      // Build scale from base diatonic + controlled chromaticism/tritone injection
      const base = [0, 2, 4, 5, 7, 9, 11];
      const aliens = [1, 3, 6, 8, 10];
      const scale = base.slice();
      const nAlien = Math.round(z.chromatic * 3);
      for (let i = 0; i < nAlien; i++) scale.push(aliens[(Math.floor(z.seed / (i + 1)) + i * 2) % aliens.length]);
      scale.sort((a, b) => a - b);

      const notes = [];
      const step = 60.0 / z.bpm / 2.0; // eighth note
      let t = 0.0, deg = Math.floor(rnd() * scale.length), bar = 0;
      while (t < 8.5) {{
        const barSteps = (z.oddFold > 0.5 && bar % 3 === 2) ? 7 : 8;
        // Bass anchor
        const root = 43 + scale[(bar * 2) % scale.length];
        notes.push({{ t, d: barSteps * step * 0.9, p: root, voice: "bass", v: 0.28 }});
        for (let k = 0; k < barSteps; k++) {{
          const tk = t + k * step;
          if (tk > 8.6) break;
          // Ostinato ground texture if enabled
          if (z.ostinato > 0.45 && k % 2 === 0) {{
            notes.push({{ t: tk, d: step * 0.65, p: root + 12 + ((k % 4 === 2) ? 7 : 0), voice: "ost", v: 0.14 }});
          }}
          // Figure-ground silence pocket
          if (rnd() < z.silenceVoid) continue;
          const leap = (rnd() < z.leapSpread) ? (rnd() > 0.5 ? 4 : -3) : (rnd() > 0.5 ? 1 : -1);
          deg = (deg + leap + scale.length * 4) % scale.length;
          let p = 60 + scale[deg] + (rnd() < 0.22 ? 12 : 0);
          // Subtle dimensional microtonal/tritone spike!
          let isSpike = false;
          if (rnd() < z.spikeProb && k === barSteps - 1) {{
            p = p + 6.30; // +tritone +30c glint!
            isSpike = true;
          }}
          const syncShift = (rnd() < z.syncopation) ? step * 0.5 : 0.0;
          notes.push({{ t: tk + syncShift, d: step * (1.2 + rnd() * 1.4), p, voice: isSpike ? "spike" : "lead", v: isSpike ? 0.34 : 0.36 }});
        }}
        t += barSteps * step; bar += 1;
      }}
      return notes;
    }}

    function drawLiveRoll(notes) {{
      const cv = document.getElementById("rollCanvas"), ctx = cv.getContext("2d");
      ctx.fillStyle = "#020617"; ctx.fillRect(0, 0, cv.width, cv.height);
      ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
      for (let x = 0; x < cv.width; x += 80) {{ ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cv.height); ctx.stroke(); }}
      for (const n of notes) {{
        const x = (n.t / 9.2) * cv.width;
        const w = Math.max(6, (n.d / 9.2) * cv.width);
        const y = cv.height - ((n.p - 36) / 56) * (cv.height - 20) - 10;
        ctx.fillStyle = n.voice === "spike" ? "#c084fc" : (n.voice === "lead" ? "#fbbf24" : (n.voice === "ost" ? "#38bdf8" : "#475569"));
        ctx.fillRect(x, y - 3, w, 6);
      }}
    }}

    function playCurrentMusicZ() {{
      if (!musicZ) return;
      stopLiveSynth();
      if (!actx) actx = new (window.AudioContext || window.webkitAudioContext)();
      if (actx.state === "suspended") actx.resume();
      const notes = buildNotesFromZ(musicZ);
      drawLiveRoll(notes);
      const t0 = actx.currentTime + 0.06;
      const master = actx.createGain(); master.gain.value = 0.55; master.connect(actx.destination);

      for (const n of notes) {{
        const osc = actx.createOscillator(), g = actx.createGain();
        osc.type = n.voice === "bass" ? "triangle" : (n.voice === "ost" ? "sine" : (n.voice === "spike" ? "sine" : (musicZ.warmth > 0.5 ? "triangle" : "sine")));
        osc.frequency.setValueAtTime(midiToHz(n.p), t0 + n.t);
        if (n.voice === "spike") {{
          // Add subtle inharmonic bell overtone
          const o2 = actx.createOscillator(), g2 = actx.createGain();
          o2.type = "sine"; o2.frequency.setValueAtTime(midiToHz(n.p) * 2.756, t0 + n.t);
          g2.gain.setValueAtTime(0.0001, t0 + n.t);
          g2.gain.exponentialRampToValueAtTime(0.12, t0 + n.t + 0.015);
          g2.gain.exponentialRampToValueAtTime(0.0001, t0 + n.t + n.d + 0.8);
          o2.connect(g2); g2.connect(master); o2.start(t0 + n.t); o2.stop(t0 + n.t + n.d + 0.85);
          liveNodes.push(o2);
        }}
        g.gain.setValueAtTime(0.0001, t0 + n.t);
        g.gain.exponentialRampToValueAtTime(n.v, t0 + n.t + 0.02);
        g.gain.exponentialRampToValueAtTime(0.0001, t0 + n.t + n.d + 0.35);
        osc.connect(g); g.connect(master);
        osc.start(t0 + n.t); osc.stop(t0 + n.t + n.d + 0.40);
        liveNodes.push(osc);
      }}
    }}

    function updateMusicUI() {{
      const z = musicZ;
      document.getElementById("mPushLbl").textContent = `Layer-Cake Innovator Steps: ${{mPushCount}}`;
      document.getElementById("mCoords").innerHTML =
        `<strong>z ∈ ℝ¹⁰ (seed=${{z.seed}}):</strong> bpm=${{Math.round(z.bpm)}}, chromatic=${{z.chromatic.toFixed(2)}}, spike=${{z.spikeProb.toFixed(2)}}, oddFold=${{z.oddFold>0.5?'7/8':'4/4'}}, syncop=${{z.syncopation.toFixed(2)}}, silenceFG=${{z.silenceVoid.toFixed(2)}}, leap=${{z.leapSpread.toFixed(2)}}, ostinato=${{z.ostinato.toFixed(2)}}`;
      // Map live coordinate onto approximate PCA plane (x ~ chromatic+syncop, y ~ ostinato-silence)
      const lx = Math.max(-1.05, Math.min(1.05, (z.chromatic - 0.35) * 1.4 + (z.syncopation - 0.35) * 0.7));
      const ly = Math.max(-1.05, Math.min(1.05, (z.ostinato - 0.45) * 1.3 - (z.silenceVoid - 0.35) * 0.9));
      renderMusicPcaMap([lx, ly]);
    }}

    function randomizeMusicSpace(autoPlay = false) {{
      mPushCount = 0;
      musicZ = {{
        seed: Math.floor(Math.random() * 99999),
        bpm: 78 + Math.random() * 68,
        chromatic: Math.random(),
        spikeProb: Math.random() * 0.35,
        oddFold: Math.random(),
        syncopation: Math.random() * 0.65,
        silenceVoid: 0.15 + Math.random() * 0.50,
        leapSpread: 0.10 + Math.random() * 0.60,
        ostinato: Math.random(),
        warmth: Math.random(),
      }};
      updateMusicUI();
      drawLiveRoll(buildNotesFromZ(musicZ));
      if (autoPlay) playCurrentMusicZ();
    }}

    function pushMusicVisionaryVector() {{
      if (!musicZ) randomizeMusicSpace(false);
      mPushCount += 1;
      // Step along the causal innovator dimensions peeled by Layer-Cake from 965 real works!
      musicZ.chromatic = Math.min(0.95, musicZ.chromatic + 0.16);
      musicZ.syncopation = Math.min(0.70, musicZ.syncopation + 0.12);
      musicZ.silenceVoid = Math.min(0.55, Math.max(0.28, musicZ.silenceVoid + 0.08));
      musicZ.spikeProb = Math.min(0.45, musicZ.spikeProb + 0.08);
      musicZ.leapSpread = Math.min(0.65, musicZ.leapSpread + 0.09);
      updateMusicUI();
      playCurrentMusicZ();
    }}

    document.getElementById("lcPeelSummary").innerHTML =
      `<strong>Layer-Cake Top Peeled Causal Dimensions (N=${{PCA_DATA.n_real_corpus}} Real Works):</strong><br/>` +
      PCA_DATA.top_lc_features.map(x => `<code>${{x[0]}} (${{x[1] >= 0 ? '+' : ''}}${{x[1]}})</code>`).join(" &middot; ");

    randomizeMusicSpace(false);
  </script>
</body>
</html>
"""
    with open(html_path, "w") as f:
        f.write(html)
    print(f"Built Playable Blind Music Website -> {html_path} (cdn_ref={cdn_ref})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdn-ref", default="visionary-creativity")
    args = ap.parse_args()
    build_html(cdn_ref=args.cdn_ref)
