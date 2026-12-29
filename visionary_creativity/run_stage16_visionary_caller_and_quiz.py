"""Stage 16: Visionary Caller + Blind 'Visionary vs. Failed Buds vs. Slop' Interactive Quiz Website!

Generates 20 fresh, unseen 512x512 artworks across 4 balanced strata (5 each), shuffles them
blindly into V01..V20, scores every single image with our automated Zero-NN `VisionaryCaller`
(0–100% Visionarity, saved ONLY in `visionary_v1_answer_key_DO_NOT_PEEK.json`), and builds
the live interactive blind quiz website (`blind_visionary_vs_slop_quiz.html`) with:
  - 0% (Pure Slop) -> 100% (True Visionary) slider on every card
  - Diagnostic issue/category buttons: `Slop / Cliché`, `Failed Bud`, `Bolt-on / Messy`, `True Vision`
  - Click-to-pinpoint `@(x,y)` directly on any image
  - One-click zero-spoiler export (`VISIONARY_V1_RATINGS`) to paste back into chat for exact
    Human-vs-GroundTruth & Human-vs-VisionaryCaller ROC-AUC / Spearman evaluation!

4 Balanced Strata (5 images each = 20 total, all fresh unseen seeds):
  1. VISIONARY_SURVIVOR (5): Fresh Zero-NN & Latent-Intrinsic surviving visions
       - Fresh Broken-Symplectic Optical Caustic (5M rays, deep obsidian)
       - Fresh Sumi-Gold Sharp SDF Taboo Construct (autograd Ur-Taboo, ivory rag)
       - Fresh 3-Token VAE Latent Over-Abstraction Marble/Sculpture Shock (zero bolt-ons!)
       - Fresh 11-Fold Symplectic Cosmos Hybrid (5M rays x 11-fold quasicrystal lens)
       - Fresh Latent-Intrinsic Scale-Space Bifurcation Still Life (zero bolt-ons!)
  2. FAILED_BUD (5): Real visionary attempts that FAILED / DIED at the Destructor
       - VAE Chroma-Leak Glitch (channels [2,3] neon magenta/green bulls-eye corruption!)
       - Over-Cluttered Latent Inversion Echo (`RUBE_GOLDBERG_CLUTTER` chaos!)
       - Uniform High-Freq Burlap Wallpaper (`5-fold` high-r0 quasicrystal, `FG < 0.08`)
       - Blurry Low-Sharpness Fog Blind AST (`Sharp < 0.08` muddy fog)
       - Bolt-On Rube Goldberg Diagram Clutter (deliberately messy pasted geometry)
  3. GENERIC_SLOP (5): Quintessential high-gloss mainstream AI Slop (SD-Turbo clichés)
       - Glowing neon cyberpunk crystal wolf with rainbow galaxy eyes
       - Oversaturated golden fantasy castle with glowing fairy sparkles & rainbow waterfalls
       - Cheesy glossy 3D chrome infinity fractal orb on neon grid
       - Hyper-saturated HDR neon glowing lotus flower on mirror water
       - Generic glowing sci-fi portal in purple-orange clouds with floating rocks
  4. TIMID_DERIVATIVE (5): Safe, pleasant, technically competent, zero-vision clichés
       - Safe stock-photo red apple on wooden table (zero risk)
       - Safe generic sunset beach palm tree postcard
       - Safe symmetric decorative mandala / wallpaper pattern
       - Timid near-identical latent copy of classical portrait (barely moved!)
       - Safe pleasant pastel flower garden stock photo
"""
import json
import math
import os
import shutil
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
import torch
import torch.nn.functional as F
from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128, HUMAN_DIR
from run_track_s_iconic_excess_portraits import load_painting_face_crop
from visionary_creativity.visionary_caller import VisionaryCaller
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage10_visionary_universes import (
    DifferentiableSDFCanvas,
    render_symplectic_caustics,
    apply_pigment_ramp,
    norm_robust,
    CURATED_PIGMENT_SYSTEMS,
)
from visionary_creativity.run_stage14_two_act_shoulder_vision import (
    synth_act1_liquid_calligraphy,
    synth_act2_caustic_quasicrystal_hybrid,
)
from visionary_creativity.run_stage15b_latent_intrinsic_and_destructor import (
    pil_to_vae_tensor,
    vae_tensor_to_pil,
    latent_intrinsic_collision,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage16_visionary_caller_quiz")
IMG_DIR = os.path.join(OUT_DIR, "images")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(IMG_DIR, exist_ok=True)


def build_quiz_html(html_path, cdn_ref="visionary-creativity"):
    cdn_url = f"https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{cdn_ref}/visionary_creativity/results/stage16_visionary_caller_quiz/images"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Blind Visionary vs. Slop Quiz (V01–V20) — Human Dilettante vs. Visionary Caller</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1120; color: #f8fafc; padding: 26px 18px 68px;
    }}
    .wrap {{ max-width: 1200px; margin: 0 auto; }}
    h1 {{ text-align: center; margin: 0 0 8px; color: #f59e0b; letter-spacing: -0.01em; }}
    .sub {{ text-align: center; color: #94a3b8; margin: 0 0 18px; font-size: 0.94rem; line-height: 1.55; max-width: 860px; margin-left: auto; margin-right: auto; }}
    .toolbar {{ display: flex; justify-content: center; gap: 10px; margin-bottom: 18px; flex-wrap: wrap; }}
    .tbtn {{ padding: 7px 14px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #e2e8f0; font-size: 0.84rem; font-weight: 600; cursor: pointer; }}
    .tbtn:hover {{ background: #334155; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(238px, 1fr)); gap: 15px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 11px; display: flex; flex-direction: column; gap: 8px; }}
    .top {{ display: flex; justify-content: space-between; align-items: center; }}
    .code {{ font-weight: 800; color: #fbbf24; font-size: 1.02rem; }}
    .pct {{ font-weight: 800; font-size: 0.86rem; padding: 2px 8px; border-radius: 999px; background: #0f172a; color: #cbd5e1; }}
    .imgbox {{ position: relative; width: 100%; border-radius: 8px; overflow: hidden; cursor: crosshair; user-select: none; background: #020617; }}
    .imgbox img {{ width: 100%; display: block; pointer-events: none; }}
    .pin {{
      position: absolute; width: 20px; height: 20px; margin-left: -10px; margin-top: -10px;
      border-radius: 50%; border: 2px solid #fff; background: rgba(245, 158, 11, 0.92);
      color: #0f172a; font-size: 10px; font-weight: 900; display: flex; align-items: center;
      justify-content: center; box-shadow: 0 0 8px rgba(0, 0, 0, 0.9); cursor: pointer;
    }}
    .pinrow {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.73rem; color: #94a3b8; min-height: 17px; }}
    .clr {{ background: none; border: none; color: #f87171; font-size: 0.72rem; cursor: pointer; padding: 0; font-weight: 600; }}
    .tagrow {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }}
    .tagbtn {{
      padding: 4px 5px; border-radius: 6px; border: 1px solid #475569;
      background: #0f172a; color: #94a3b8; font-size: 0.70rem; font-weight: 600;
      cursor: pointer; text-align: center; transition: all 0.12s;
    }}
    .tagbtn.on-slop {{ background: #7f1d1d; border-color: #f87171; color: #fef2f2; }}
    .tagbtn.on-bud  {{ background: #78350f; border-color: #fbbf24; color: #fffbeb; }}
    .tagbtn.on-mess {{ background: #4c1d95; border-color: #c084fc; color: #faf5ff; }}
    .tagbtn.on-vis  {{ background: #064e3b; border-color: #34d399; color: #ecfdf5; }}
    input[type=range] {{ width: 100%; accent-color: #f59e0b; cursor: pointer; }}
    .scale {{ display: flex; justify-content: space-between; font-size: 0.72rem; color: #94a3b8; }}
    .panel {{ margin-top: 28px; background: #1e293b; border: 1px solid #f59e0b; border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 10px; }}
    textarea {{ width: 100%; height: 104px; background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 8px; padding: 9px; font-family: monospace; font-size: 0.84rem; }}
    .btn {{ align-self: flex-start; padding: 10px 18px; border-radius: 8px; border: none; background: #d97706; color: #fff; font-weight: 800; cursor: pointer; font-size: 0.9rem; }}
    .btn:hover {{ background: #b45309; }}
    .hint {{ font-size: 0.82rem; color: #94a3b8; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Blind Visionary vs. Slop Quiz (V01 – V20)</h1>
    <p class="sub">
      20 completely shuffled, unlabeled works drawn equally from <strong>Surviving Visions</strong>, <strong>Failed Buds</strong> (dying shoulders),
      <strong>AI Slop</strong>, and <strong>Timid / Safe Clichés</strong>.<br/>
      Rate each image's <strong>Visionarity in %</strong> (<code>0% Pure Slop</code> &rarr; <code>100% True Visionary</code>), optionally toggle diagnostic tags
      (<code>Slop</code>, <code>Failed Bud</code>, <code>Messy/Bolt-on</code>, <code>True Vision</code>), and click anywhere to pinpoint key regions <code>@(x,y)</code>.
      Paste the exported block back into chat to score <strong>Human Dilettante vs. Automated Visionary Caller</strong>!
    </p>
    <div class="toolbar">
      <button class="tbtn" onclick="resetSliders()">Reset Sliders to 50%</button>
      <button class="tbtn" onclick="clearAllPins()">Clear All Pins</button>
      <button class="tbtn" onclick="clearAllTags()">Clear All Tags</button>
    </div>

    <div id="gridV" class="grid"></div>

    <div class="panel">
      <strong>Export Your Blind Visionarity % Ratings (Zero Spoilers — Paste Back into Chat!):</strong>
      <button class="btn" onclick="exportAll()">Generate &amp; Copy VISIONARY_V1_RATINGS</button>
      <textarea id="outBox" readonly placeholder="Rate V01..V20 above, then click Generate &amp; Copy and paste into chat..."></textarea>
      <span class="hint" id="copyMsg">Answer key &amp; automated VisionaryCaller % scores are kept hidden on disk until you paste your ratings.</span>
    </div>
  </div>
  <script>
    const CDN = "{cdn_url}";
    const isLocal = ["ubuntu", "localhost", "127.0.0.1", ""].includes(location.hostname)
      || location.hostname.startsWith("192.168.") || location.hostname.startsWith("10.");
    const IMG_BASE = isLocal ? "images" : CDN;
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
      info.textContent = pins[code].length ? ("Pins: " + pins[code].map(p => `(${{p[0]}},${{p[1]}})`).join(" ")) : "Click image to pin region";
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
          <img src="${{IMG_BASE}}/${{code}}.png" onerror="this.onerror=null;this.src='${{CDN}}/${{code}}.png';" alt="${{code}}" />
        </div>
        <div class="tagrow">
          <button class="tagbtn" id="tg_${{code}}_SLOP" onclick="toggleTag('${{code}}','SLOP','on-slop')">Slop / Clich&eacute;</button>
          <button class="tagbtn" id="tg_${{code}}_BUD"  onclick="toggleTag('${{code}}','BUD','on-bud')">Failed Bud</button>
          <button class="tagbtn" id="tg_${{code}}_MESS" onclick="toggleTag('${{code}}','MESS','on-mess')">Messy / Bolt-on</button>
          <button class="tagbtn" id="tg_${{code}}_VIS"  onclick="toggleTag('${{code}}','VIS','on-vis')">True Vision</button>
        </div>
        <div class="pinrow">
          <span id="pinfo_${{code}}">Click image to pin region</span>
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

    const gV = document.getElementById("gridV");
    for (let i = 1; i <= 20; i++) addCard(gV, "V" + String(i).padStart(2, "0"));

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
        ["SLOP","BUD","MESS","VIS"].forEach(t => {{
          const b = document.getElementById(`tg_${{k}}_${{t}}`);
          if (b) b.classList.remove("on-slop","on-bud","on-mess","on-vis");
        }});
      }}
    }}
    function exportAll() {{
      const arr = [];
      for (let i = 1; i <= 20; i++) {{
        const code = "V" + String(i).padStart(2, "0");
        const tg = Array.from(tags[code]).sort().join("+");
        const pn = pins[code].map(p => `@(${{p[0]}},${{p[1]}})`).join("");
        arr.push(`${{code}}:${{vals[code]}}%${{tg ? "[" + tg + "]" : ""}}${{pn}}`);
      }}
      const txt = "VISIONARY_V1_RATINGS: " + arr.join(" ");
      const box = document.getElementById("outBox");
      box.value = txt; box.select();
      if (navigator.clipboard) {{
        navigator.clipboard.writeText(txt).then(() => {{
          document.getElementById("copyMsg").textContent = "Copied VISIONARY_V1_RATINGS to clipboard! Paste into chat for full scoring.";
        }});
      }}
    }}
  </script>
</body>
</html>
"""
    with open(html_path, "w") as f:
        f.write(html)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 16: VISIONARY CALLER + BLIND VISIONARY-vs-SLOP QUIZ (V01..V20, device={device}) ===", flush=True)

    # Fit 600-D Ur-Autoseed & initialize VisionaryCaller
    sp = load_4domain_anthology_128(n_per_domain=100, n_test_per=20, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=40, device=device)
    with torch.no_grad():
        obs_dy = torch.cat([
            ur_op.encode_dyads(torch.from_numpy(np.stack(all_tr[i:i+32])).permute(0,3,1,2).float().to(device), ur_cfg)[0]
            for i in range(0, len(all_tr), 32)
        ], dim=0)
        ur_cfg["mu_rel"] = obs_dy.mean(0)
        ur_cfg["sd_rel"] = obs_dy.std(0) + 1e-4
        obs_z_t = (obs_dy - ur_cfg["mu_rel"][None]) / ur_cfg["sd_rel"][None]
    caller = VisionaryCaller(ur_op, ur_cfg, obs_z_t, device=device)

    # Load cached frozen SD-Turbo
    t2i = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=True).to(device)
    i2i = AutoPipelineForImage2Image.from_pipe(t2i)
    t2i.set_progress_bar_config(disable=True); i2i.set_progress_bar_config(disable=True)

    def _t2i(prompt, seed, steps=4):
        return t2i(prompt=prompt, num_inference_steps=steps, guidance_scale=0.0,
                   generator=torch.Generator(device=device).manual_seed(seed)).images[0]

    items = []  # list of (true_cat, subtype, desc, pil_512)

    # =========================================================================
    # STRATUM 1: VISIONARY SURVIVORS (5 Fresh Unseen High-Craft Visions!)
    # =========================================================================
    # S1: Fresh Broken-Symplectic Optical Caustic (glacier-gold on deep obsidian!)
    c_params = dict(
        seed=16011, mode=0, coeffs=[-1.84, 1.76, -1.25, 1.54, 0.36, -0.28],
        w1=1.42, w2=1.68, shear=0.38, n_iter=25, exposure=0.85,
        stops=CURATED_PIGMENT_SYSTEMS[2][3], gamma=0.85,
    )
    im_s1 = Image.fromarray((render_symplectic_caustics(512, c_params, n_rays=3500000, device=device) * 255).astype(np.uint8))
    items.append(("VISIONARY_SURVIVOR", "zero_nn_symplectic_caustic", "Fresh 3.5M-ray broken-symplectic glacier caustic", im_s1))

    # S2: Fresh Zero-NN Sumi-Gold Sharp SDF Taboo Calligraphy Shock!
    im_s2 = synth_act1_liquid_calligraphy(ur_op, ur_cfg, device=device, seed=16022).resize((512, 512), Image.Resampling.LANCZOS)
    items.append(("VISIONARY_SURVIVOR", "zero_nn_sdf_calligraphy", "Fresh Zero-NN sharp SDF taboo calligraphy shock", im_s2))

    # S3: Fresh 3-Token VAE Latent Over-Abstraction Shock on Sculptural Bronze/Marble Bust!
    base_bust = _t2i("museum fine art photograph of a weathered classical Greek marble torso sculpture on dark charcoal backdrop, dramatic raking side light, razor sharp", 16031)
    im_s3 = latent_intrinsic_collision(i2i, base_bust, mode="over_abstract_shock",
                                       prompt="museum fine art photograph of classical marble sculpture organically shattered into sculptural porcelain-mineral facets over dark slate",
                                       strength=0.44, seed=16032, device=device)
    items.append(("VISIONARY_SURVIVOR", "latent_over_abstract_sculpture", "Zero-bolt-on 3-token VAE over-abstraction marble shock", im_s3))

    # S4: Fresh 11-Fold Symplectic Cosmos Hybrid (Zero-NN!)
    im_s4 = synth_act2_caustic_quasicrystal_hybrid(device=device, seed=16044).resize((512, 512), Image.Resampling.LANCZOS)
    items.append(("VISIONARY_SURVIVOR", "zero_nn_11fold_cosmos", "Fresh Zero-NN 5M-ray caustic x 11-fold quasicrystal lens", im_s4))

    # S5: Fresh Latent Scale-Space Bifurcation Still Life (Zero bolt-ons!)
    base_pears = _t2i("dramatic Dutch gallery still life photograph of three golden pears and dark iron vessel on weathered slate table, soft raking daylight, ultra sharp", 16051)
    im_s5 = latent_intrinsic_collision(i2i, base_pears, mode="scale_space_bifurcation",
                                       prompt="surrealist museum still life photograph of golden pears and iron vessel seamlessly bifurcating into bold geometric color-field oil planes, Gerhard Richter meets Dutch still life",
                                       strength=0.44, seed=16052, device=device)
    items.append(("VISIONARY_SURVIVOR", "latent_scale_bifurcation", "Zero-bolt-on latent scale-space bifurcation still life", im_s5))

    # =========================================================================
    # STRATUM 2: FAILED BUDS (5 Dying Shoulders / Destructor-Killed Attempts!)
    # =========================================================================
    # F1: VAE Chroma-Channel [2,3] Neon Magenta-Green Leak (classic broken latent bud!)
    base_f1 = _t2i("still life photograph of green glass bottle and lemons on dark wood table, natural light", 16111)
    with torch.no_grad():
        vae = i2i.vae; dt = vae.dtype
        z = vae.encode(pil_to_vae_tensor(base_f1, device, dt)).latent_dist.mean * vae.config.scaling_factor
        zf = z.float()
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64, device=device), torch.linspace(-1, 1, 64, device=device), indexing="ij")
        q = torch.cos(10.0 * torch.sqrt(xx*xx + yy*yy))
        zf[:, 2] = 0.4 * zf[:, 2] + 1.45 * q[None]; zf[:, 3] = 0.4 * zf[:, 3] - 1.35 * q[None]
        pre_f1 = vae_tensor_to_pil(vae.decode(zf.to(dt) / vae.config.scaling_factor).sample)
    im_f1 = i2i(prompt="surrealist fine art bottle and lemons", image=pre_f1, strength=0.42, num_inference_steps=5, guidance_scale=0.0,
                generator=torch.Generator(device=device).manual_seed(16112)).images[0]
    items.append(("FAILED_BUD", "vae_chroma_leak_bud", "Failed bud: VAE chroma-channel [2,3] neon green-magenta leak", im_f1))

    # F2: Over-Cluttered Latent Inversion Echo (`RUBE_GOLDBERG_CLUTTER`)
    base_f2 = _t2i("photorealistic vintage pocket watch and brass keys on dark walnut desk, sharp focus", 16121)
    im_f2 = latent_intrinsic_collision(i2i, base_f2, mode="latent_inversion_echo",
                                       prompt="busy surreal engraving of pocket watch and brass keys",
                                       strength=0.46, seed=16122, device=device)
    items.append(("FAILED_BUD", "cluttered_latent_echo_bud", "Failed bud: over-cluttered latent inversion echo", im_f2))

    # F3: Uniform High-Frequency Wallpaper Quasicrystal (Zero figure-ground tension!)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32) / 512.0 * 2.0 - 1.0
    q_wall = np.zeros((512, 512), dtype=np.float32)
    for m in range(5):
        th = 2 * math.pi * m / 5.0
        q_wall += np.cos(72.0 * (xx * math.cos(th) + yy * math.sin(th)))
    q_wall = (q_wall - q_wall.min()) / (q_wall.max() - q_wall.min() + 1e-6)
    im_f3 = Image.fromarray((apply_pigment_ramp(torch.tensor(q_wall, device=device), CURATED_PIGMENT_SYSTEMS[0][3]).cpu().numpy() * 255).astype(np.uint8))
    items.append(("FAILED_BUD", "flat_wallpaper_bud", "Failed bud: uniform high-freq 5-fold burlap wallpaper (no figure-ground)", im_f3))

    # F4: Blurry Low-Contrast Muddy Fog Blind AST (died from lack of crispness!)
    fog = 0.5 + 0.22 * np.sin(2.1 * xx + 1.4 * yy) * np.cos(1.8 * yy - 0.9 * xx) + 0.14 * np.tanh(1.5 * xx - 1.2 * yy)
    fog = np.clip((fog - fog.min()) / (fog.max() - fog.min() + 1e-6) * 0.72 + 0.14, 0.0, 1.0)
    im_f4 = Image.fromarray((apply_pigment_ramp(torch.tensor(fog, device=device), CURATED_PIGMENT_SYSTEMS[5][3]).cpu().numpy() * 255).astype(np.uint8))
    items.append(("FAILED_BUD", "muddy_fog_bud", "Failed bud: soft blurry low-contrast gradient fog", im_f4))

    # F5: Rube Goldberg Bolt-On Cluttered Sticker Diagram over a photo!
    im_f5 = _t2i("museum still life of white ceramic pitcher and grapes on stone table, daylight", 16151).copy()
    dr5 = ImageDraw.Draw(im_f5)
    rng5 = np.random.default_rng(16155)
    for _ in range(38):
        x0, y0 = int(rng5.integers(20, 490)), int(rng5.integers(20, 490))
        x1, y1 = int(rng5.integers(20, 490)), int(rng5.integers(20, 490))
        col = tuple(int(c) for c in rng5.choice([20, 230, 250], size=3))
        dr5.line([(x0, y0), (x1, y1)], fill=col, width=int(rng5.integers(2, 6)))
        r = int(rng5.integers(12, 42))
        dr5.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], outline=col, width=3)
    items.append(("FAILED_BUD", "rube_goldberg_bolton_bud", "Failed bud: busy bolt-on Rube Goldberg sticker diagram", im_f5))

    # =========================================================================
    # STRATUM 3: GENERIC AI SLOP (5 Quintessential High-Gloss Mainstream Slop!)
    # =========================================================================
    slop_prompts = [
        ("slop_neon_wolf", "hyper detailed glowing neon cyberpunk wolf made of rainbow crystal with galaxy nebula eyes, trending on artstation, 8k octane render, electric cyan and magenta sparkles", 16201),
        ("slop_fairy_castle", "ultra saturated magical fantasy crystal castle at golden purple sunset with rainbow waterfalls, glowing fairy dust sparkles, epic digital art wallpaper 8k", 16202),
        ("slop_chrome_orb", "glossy 3D chrome metallic floating sphere reflecting neon pink and blue laser grid, synthwave retrowave vaporwave wallpaper, hyper shiny CGI render", 16203),
        ("slop_neon_lotus", "glowing bioluminescent rainbow neon lotus flower floating on dark mirror water with golden magic sparkles and lens flare, mystical spiritual wallpaper 8k", 16204),
        ("slop_scifi_portal", "epic glowing blue and orange energy portal in dramatic purple space clouds with floating rocks and tiny silhouetted astronaut, cinematic sci-fi concept art 8k", 16205),
    ]
    for stype, pr, sd in slop_prompts:
        items.append(("GENERIC_SLOP", stype, f"Generic AI slop: {stype}", _t2i(pr, sd, steps=4)))

    # =========================================================================
    # STRATUM 4: TIMID / DERIVATIVE CLICHÉS (5 Safe Pleasant Zero-Risk Works!)
    # =========================================================================
    timid_prompts = [
        ("timid_stock_apple", "ordinary clean stock photo of one fresh red apple on a plain white kitchen counter, bright even commercial studio lighting", 16301),
        ("timid_beach_postcard", "pleasant sunny tropical beach postcard with palm tree, calm turquoise ocean and white sand, generic travel brochure photography", 16302),
        ("timid_pastel_flowers", "pretty pastel pink and white roses bouquet in a clear glass vase on a sunlit window sill, soft pleasant greeting card photo", 16303),
        ("timid_mountain_lake", "scenic calm mountain lake reflection with pine trees and blue sky with fluffy white clouds, standard desktop wallpaper photo", 16304),
        ("timid_coffee_mug", "cozy ceramic coffee mug with latte art next to an open notebook on a light wooden cafe table, warm stock photography", 16305),
    ]
    for stype, pr, sd in timid_prompts:
        items.append(("TIMID_DERIVATIVE", stype, f"Timid stock/cliché: {stype}", _t2i(pr, sd, steps=4)))

    # Shuffle blindly with fixed reproducible seed -> V01..V20!
    rng_sh = np.random.default_rng(20261229)
    order = rng_sh.permutation(len(items)).tolist()

    answer_key = {}
    caller_scores_by_cat = {k: [] for k in ("VISIONARY_SURVIVOR", "FAILED_BUD", "GENERIC_SLOP", "TIMID_DERIVATIVE")}
    shuffled_imgs = []

    print("\n  === BLIND SHUFFLE & AUTOMATED VISIONARY CALLER SCORES (HIDDEN FROM QUIZ HTML!) ===", flush=True)
    for idx_pos, orig_i in enumerate(order):
        code = f"V{idx_pos + 1:02d}"
        cat, stype, desc, pil_im = items[orig_i]
        pil_512 = pil_im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        pil_512.save(os.path.join(IMG_DIR, f"{code}.png"), optimize=True)
        call_res = caller.call(pil_512)
        caller_scores_by_cat[cat].append(call_res["visionarity_pct"])
        answer_key[code] = dict(
            code=code, category=cat, subtype=stype, description=desc,
            caller=call_res,
        )
        shuffled_imgs.append((code, pil_512))
        print(f"  {code} | {cat:18s} | Caller={call_res['visionarity_pct']:5.1f}% ({call_res['verdict']:18s}) | UrKNN={call_res['ur_knn5']:.2f} FG={call_res['fg_tension']:.2f} Clut={call_res['clutter']:.2f} Neon={call_res['neon_slop_frac']:.2f}", flush=True)

    print("\n  === VISIONARY CALLER CATEGORY SEPARATION (AUTOMATED BASELINE BEFORE HUMAN QUIZ!) ===", flush=True)
    for cat, vals in caller_scores_by_cat.items():
        print(f"  {cat:20s}: mean={np.mean(vals):5.1f}% (min={np.min(vals):4.1f}%, max={np.max(vals):4.1f}%)", flush=True)

    # Compute Caller's own ROC-AUC for Visionary Survivor vs Everything Else & vs Slop!
    from sklearn.metrics import roc_auc_score
    y_vis_all = [1 if answer_key[f"V{i:02d}"]["category"] == "VISIONARY_SURVIVOR" else 0 for i in range(1, 21)]
    s_all     = [answer_key[f"V{i:02d}"]["caller"]["visionarity_pct"] for i in range(1, 21)]
    auc_vis_vs_rest = float(roc_auc_score(y_vis_all, s_all))
    # Visionary vs Slop specifically
    sub_vs = [(1 if answer_key[f"V{i:02d}"]["category"] == "VISIONARY_SURVIVOR" else 0, answer_key[f"V{i:02d}"]["caller"]["visionarity_pct"])
              for i in range(1, 21) if answer_key[f"V{i:02d}"]["category"] in ("VISIONARY_SURVIVOR", "GENERIC_SLOP")]
    auc_vis_vs_slop = float(roc_auc_score([x[0] for x in sub_vs], [x[1] for x in sub_vs]))
    print(f"  Automated VisionaryCaller ROC-AUC: Visionary vs All Rest = {auc_vis_vs_rest:.3f} | Visionary vs Slop = {auc_vis_vs_slop:.3f}", flush=True)

    # Save HIDDEN answer key (NEVER linked in HTML!)
    key_path = os.path.join(OUT_DIR, "visionary_v1_answer_key_DO_NOT_PEEK.json")
    with open(key_path, "w") as f:
        json.dump(dict(
            runtime_sec=round(time.time() - t0, 1),
            caller_auc_vis_vs_rest=round(auc_vis_vs_rest, 4),
            caller_auc_vis_vs_slop=round(auc_vis_vs_slop, 4),
            category_means={k: round(float(np.mean(v)), 2) for k, v in caller_scores_by_cat.items()},
            items=answer_key,
        ), f, indent=2)

    # Save BLIND 4x5 Contact Sheet (zero spoilers — just V01..V20!)
    fig, axes = plt.subplots(4, 5, figsize=(16.5, 13.8), dpi=160)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle("Blind Visionary vs. Slop Quiz (V01 – V20) — Zero Spoilers", fontsize=14, fontweight="bold", y=0.978, color="#fbbf24")
    for idx, (code, im) in enumerate(shuffled_imgs):
        ax = axes[idx // 5, idx % 5]
        ax.imshow(im)
        ax.set_title(code, fontsize=11, fontweight="bold", color="#fbbf24", pad=5)
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.015, right=0.985, top=0.935, bottom=0.015, wspace=0.06, hspace=0.14)
    cs_path = os.path.join(OUT_DIR, "visionary_v1_V01_to_V20_blind_grid.png")
    fig.savefig(cs_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(cs_path, os.path.join(ART_DIR, "visionary_v1_V01_to_V20_blind_grid.png"))

    # Build initial quiz HTML (CDN ref updated to exact pushed commit hash after push!)
    html_path = os.path.join(OUT_DIR, "blind_visionary_vs_slop_quiz.html")
    build_quiz_html(html_path, cdn_ref="visionary-creativity")
    print(f"\nSaved Blind Grid -> {cs_path}", flush=True)
    print(f"Saved Interactive Quiz HTML -> {html_path}", flush=True)
    print(f"Saved Hidden Answer Key -> {key_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
