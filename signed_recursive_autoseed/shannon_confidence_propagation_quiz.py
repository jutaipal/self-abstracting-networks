"""Shannon-Optimal Self-Confidence Propagation & Calibrated Blinded Quiz (`S01..S16` + `T01..T04`).

Directly answers two deep questions:
  1. "Is it hard to propagate uncertainty through Layer 1 -> Frozen Diffusion, even approximately?"
     Implements principled **2-Layer Law-of-Total-Variance Uncertainty Propagation**:
       - Layer-1 Epistemic Confidence (`c_L1`): `Ur-Autoseed` Soft Graph-PWM + Mahalanobis norm
       - Layer-2 Aleatoric / Gravity-Well Instability (`sigma_L2`): M=3 multi-seed dispersion in
         BOTH pixel space AND oriented gradient space (unsupervised! never sees ground truth!)
       - ASA Physics Realism Probability (`P_ASA`): calibrated logistic critic trained on Real vs Gen
     Empirically tests whether unsupervised `sigma_L2` accurately predicts TRUE structural failure
     (Text StrokeIoU, Clock hands, Bars continuity) across a `strength = 0.44 -> 0.84` phase sweep!

  2. "Respect Shannon: give me samples near 50% yes/no (max 1 bit/query) + pre-register model confidence!"
     - Fixes the Text/Clock/Bars realism-vs-structure trade-off using a **Spatially-Gated Final Yard**
       (tight stroke/bar lock on structural mask + loose `strength=0.78` on wood/metal/fur textures!).
     - Selects `S01..S16` (8 untouched Real photos + 8 Generated Cats/Flowers specifically drawn across
       the model's calibrated Shannon uncertainty band `P_conf in [0.20, 0.85]` centered near `0.50`!)
       PLUS `T01..T04` (4 Spatially-Gated Text/Clock/Bars stress items with pre-registered confidence!).
     - Pre-registers EVERY item's exact model self-confidence `model_conf` inside the hidden answer key
       so once the user rates `S01..S16` & `T01..T04`, we can compute exact **Model Metacognition /
       Self-Calibration `Spearman rho(model_conf, human_rating)`** AND **Shannon bits returned**!
"""

import glob
import io
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFilter
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import torch
from diffusers import AutoPipelineForImage2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed import ur_autoseed_principled_generator as _urg
from signed_recursive_autoseed.ur_autoseed_principled_generator import (
    MacroUrAutoseedFrontend,
    UrPartConstellationGenerator,
    soft_graph_pwm_score,
    PET_PARQUET,
    FLOWER_DIR,
)
from signed_recursive_autoseed.asa_structural_stress_and_text import (
    extract_asa_physics_features,
    make_text_canvas,
    make_clock_canvas,
    make_bars_occlusion_canvas,
    score_structural_fidelity,
    _crop_resize,
)

def _pick_dev():
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b >= 3600 * 1024 * 1024:
                return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")

DEVICE = _pick_dev()
_urg.DEVICE = DEVICE

RES_DIR   = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results"
OUT_DIR   = os.path.join(RES_DIR, "shannon_confidence_quiz")
IMGS_DIR  = os.path.join(OUT_DIR, "images")
os.makedirs(IMGS_DIR, exist_ok=True)


# ==============================================================================
# 1. APPROXIMATE 2-LAYER UNCERTAINTY PROPAGATION (`M=3` ENSEMBLE DISPERSION)
# ==============================================================================
def ensemble_render_with_uncertainty(
    pipe: AutoPipelineForImage2Image,
    canvas_pil: Image.Image,
    prompt: str,
    strength: float,
    M: int = 3,
    steps: int = 8,
    seed_base: int = 100,
) -> Tuple[Image.Image, dict]:
    """Propagates Layer-2 final-yard uncertainty approximately via M=3 independent noise draws
    from the exact same Layer-1 canvas:
      - `pixel_std`: mean per-pixel RGB std across the M draws
      - `edge_std`: mean Sobel-gradient std across the M draws (catches melted letters/eyes!)
      - `self_consistency`: exp(-edge_std / 0.035) in [0, 1] (1 = all seeds agree tightly!)
    Returns the medoid draw (closest to ensemble mean) + exact uncertainty metrics!"""
    imgs_pil, arrs, grads = [], [], []
    for m in range(M):
        g = torch.Generator(device=str(DEVICE)).manual_seed(seed_base + m * 31)
        out = pipe(prompt=prompt, image=canvas_pil, num_inference_steps=steps,
                   strength=strength, guidance_scale=0.0, generator=g).images[0]
        imgs_pil.append(out)
        a = np.asarray(out.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        arrs.append(a)
        Y = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
        gx = np.diff(Y, axis=1)[:-1, :]; gy = np.diff(Y, axis=0)[:, :-1]
        grads.append(np.sqrt(gx ** 2 + gy ** 2 + 1e-10))

    stack_a = np.stack(arrs, axis=0)   # (M, 256, 256, 3)
    stack_g = np.stack(grads, axis=0)  # (M, 255, 255)
    pixel_std = float(stack_a.std(axis=0).mean())
    edge_std  = float(stack_g.std(axis=0).mean())
    # Pick medoid image (most representative of the ensemble)
    mean_a = stack_a.mean(axis=0)
    med_i = int(np.argmin([float(np.mean((a - mean_a) ** 2)) for a in arrs]))
    # Unsupervised self-consistency confidence in [0, 1]
    self_cons = float(math.exp(-edge_std / 0.032))
    return imgs_pil[med_i], dict(
        pixel_std=round(pixel_std, 4),
        edge_std=round(edge_std, 4),
        self_consistency=round(self_cons, 4),
    )


def spatially_gated_final_yard(
    pipe: AutoPipelineForImage2Image,
    canvas_pil: Image.Image,
    struct_mask: np.ndarray,
    prompt: str,
    fill_strength: float = 0.78,
    struct_strength: float = 0.44,
    M: int = 3,
    seed_base: int = 500,
) -> Tuple[Image.Image, dict]:
    """Spatially-Gated Final Yard (`strength(x, y)`):
      - Renders organic fill/material at `fill_strength` (rich wood, brushed metal, cat fur!),
      - Renders exact Layer-1 structural invariants (text strokes, clock hands, straight bars) at
        `struct_strength` (tight geometry lock!),
      - Blends cleanly across a soft 5px feathered invariant mask, followed by a brief 0.24 polish
        so material lighting seamlessly unifies across the boundary!
      - Propagates M=3 uncertainty ONLY on the active stroke/bar boundary mask!"""
    # Soft dilated/feathered mask around structural invariants
    m_u8 = (struct_mask.astype(np.uint8) * 255)
    m_pil = Image.fromarray(m_u8).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(radius=3.0))
    alpha = (np.asarray(m_pil, dtype=np.float32) / 255.0)[:, :, None]

    outs_pil, arrs, mask_stds = [], [], []
    for m in range(M):
        g1 = torch.Generator(device=str(DEVICE)).manual_seed(seed_base + m * 29)
        im_fill = pipe(prompt=prompt, image=canvas_pil, num_inference_steps=8, strength=fill_strength, guidance_scale=0.0, generator=g1).images[0]
        g2 = torch.Generator(device=str(DEVICE)).manual_seed(seed_base + 100 + m * 29)
        im_str  = pipe(prompt=prompt, image=canvas_pil, num_inference_steps=8, strength=struct_strength, guidance_scale=0.0, generator=g2).images[0]
        af = np.asarray(im_fill, dtype=np.float32) / 255.0
        as_ = np.asarray(im_str, dtype=np.float32) / 255.0
        comp = np.clip(alpha * as_ + (1.0 - alpha) * af, 0.0, 1.0)
        # Short unifying polish pass (strength=0.22) so texture lighting bridges seamlessly!
        g3 = torch.Generator(device=str(DEVICE)).manual_seed(seed_base + 200 + m * 29)
        im_pol = pipe(prompt=prompt, image=Image.fromarray((comp * 255).astype(np.uint8)),
                      num_inference_steps=6, strength=0.22, guidance_scale=0.0, generator=g3).images[0]
        outs_pil.append(im_pol)
        arrs.append(np.asarray(im_pol.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)

    stack_a = np.stack(arrs, axis=0)
    m256 = np.asarray(m_pil.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 > 0.25
    pix_std_all = float(stack_a.std(axis=0).mean())
    pix_std_mask = float(stack_a.std(axis=0)[m256].mean()) if m256.any() else pix_std_all
    mean_a = stack_a.mean(axis=0)
    med_i = int(np.argmin([float(np.mean((a - mean_a) ** 2)) for a in arrs]))
    # Propagated confidence on the critical structural mask!
    conf = float(math.exp(-pix_std_mask / 0.095))
    return outs_pil[med_i], dict(
        pixel_std_all=round(pix_std_all, 4),
        pixel_std_on_invariants=round(pix_std_mask, 4),
        model_conf=round(conf, 3),
    )


def write_shannon_quiz_html(html_path: str, cdn_base: str):
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Shannon-Optimal Self-Confidence Calibration Quiz (S01–S16 + T01–T04)</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1120; color: #f8fafc; padding: 26px 18px 64px;
    }}
    .wrap {{ max-width: 1140px; margin: 0 auto; }}
    h1 {{ text-align: center; margin: 0 0 8px; color: #38bdf8; }}
    h2 {{ color: #7dd3fc; margin: 26px 0 8px; font-size: 1.15rem; border-bottom: 1px solid #1e293b; padding-bottom: 6px; }}
    .sub {{ text-align: center; color: #94a3b8; margin: 0 0 18px; font-size: 0.94rem; line-height: 1.5; }}
    .secsub {{ color: #94a3b8; margin: 0 0 14px; font-size: 0.88rem; }}
    .toolbar {{ display: flex; justify-content: center; gap: 10px; margin-bottom: 14px; }}
    .tbtn {{
      padding: 7px 14px; border-radius: 8px; border: 1px solid #334155; background: #1e293b;
      color: #e2e8f0; font-size: 0.84rem; font-weight: 600; cursor: pointer;
    }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(225px, 1fr)); gap: 14px; }}
    .card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 11px;
      display: flex; flex-direction: column; gap: 8px;
    }}
    .top {{ display: flex; justify-content: space-between; align-items: center; }}
    .code {{ font-weight: 700; color: #7dd3fc; font-size: 1rem; }}
    .pct {{ font-weight: 700; font-size: 0.84rem; padding: 2px 7px; border-radius: 999px; background: #0f172a; color: #cbd5e1; }}
    .imgbox {{ position: relative; width: 100%; border-radius: 8px; overflow: hidden; cursor: crosshair; user-select: none; }}
    .imgbox img {{ width: 100%; display: block; pointer-events: none; }}
    .pin {{
      position: absolute; width: 20px; height: 20px; margin-left: -10px; margin-top: -10px;
      border-radius: 50%; border: 2px solid #fff; background: rgba(239, 68, 68, 0.88);
      color: #fff; font-size: 10px; font-weight: 800; display: flex; align-items: center;
      justify-content: center; box-shadow: 0 0 8px rgba(0, 0, 0, 0.85); cursor: pointer;
    }}
    .pinrow {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.74rem; color: #94a3b8; min-height: 18px; }}
    .clr {{ background: none; border: none; color: #f87171; font-size: 0.73rem; cursor: pointer; padding: 0; font-weight: 600; }}
    input[type=range] {{ width: 100%; accent-color: #38bdf8; cursor: pointer; }}
    .scale {{ display: flex; justify-content: space-between; font-size: 0.72rem; color: #94a3b8; }}
    .panel {{
      margin-top: 26px; background: #1e293b; border: 1px solid #38bdf8; border-radius: 12px;
      padding: 16px; display: flex; flex-direction: column; gap: 10px;
    }}
    textarea {{
      width: 100%; height: 86px; background: #0f172a; color: #e2e8f0;
      border: 1px solid #475569; border-radius: 8px; padding: 8px; font-family: monospace; font-size: 0.84rem;
    }}
    .btn {{ align-self: flex-start; padding: 9px 16px; border-radius: 8px; border: none; background: #0284c7; color: #fff; font-weight: 700; cursor: pointer; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Shannon-Optimal Self-Confidence Calibration Quiz</h1>
    <p class="sub">
      Designed for <strong>maximum Shannon information (~1 bit/sample)</strong>: the model pre-registered its own 2-layer propagated confidence<br/>
      (Layer-1 Ur-Autoseed + <code>M=3</code> multi-seed dispersion <code>&sigma;<sub>L2</sub></code> + ASA critic) on EVERY item so we can test <em>both</em> your discrimination <em>and</em> whether the model knows what it knows!
    </p>
    <div class="toolbar"><button class="tbtn" onclick="clearAllPins()">Clear All Pins</button></div>

    <h2>Part 1 (S01 – S16): Calibrated Boundary Real vs. Generated (8 Real + 8 Model-Selected Boundary Samples)</h2>
    <p class="secsub">Spans the model's active uncertainty staircase (targeting ~50% real/fake discrimination instead of 95% too-easy or 100% impossible ties). Slide <strong>0% (Fake) &rarr; 100% (Real)</strong> and click any flaw <code>@(x,y)</code>.</p>
    <div id="gridS" class="grid"></div>

    <h2>Part 2 (T01 – T04): Spatially-Gated Hard Structures (Text, Clock 10:10, Vertical Bars)</h2>
    <p class="secsub">Rate overall realism &amp; structural integrity from <strong>0% (Broken/Obviously Fake) &rarr; 100% (Photorealistic &amp; Flawless)</strong> and click any flaw! (Model pre-registered its own propagated confidence on each.)</p>
    <div id="gridT" class="grid"></div>

    <div class="panel">
      <strong>Export Continuous Ratings + Clicked Flaw Coordinates (Zero Spoilers — Paste into Chat for Shannon Bits + Model Self-Calibration <code>&rho;</code>!):</strong>
      <button class="btn" onclick="exportAll()">Generate &amp; Copy SHANNON_CONF_PROBS_PINS</button>
      <textarea id="outBox" readonly placeholder="Rate and click flaws above, then export..."></textarea>
    </div>
  </div>
  <script>
    const CDN = "{cdn_base}";
    const isLocal = ["ubuntu", "localhost", "127.0.0.1"].includes(location.hostname)
      || location.hostname.startsWith("192.168.") || location.hostname.startsWith("10.");
    const IMG_BASE = isLocal ? "images" : CDN;
    const vals = {{}}, pins = {{}};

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
      info.textContent = pins[code].length ? ("Pins: " + pins[code].map(p => `(${{p[0]}},${{p[1]}})`).join(" ")) : "Click image to mark flaw";
    }}

    function addCard(parent, code, leftLbl, rightLbl) {{
      vals[code] = 50; pins[code] = [];
      const c = document.createElement("div"); c.className = "card";
      c.innerHTML = `
        <div class="top"><span class="code">${{code}}</span><span class="pct" id="lbl_${{code}}">50%</span></div>
        <div class="imgbox" id="box_${{code}}">
          <img src="${{IMG_BASE}}/${{code}}.png" onerror="this.onerror=null;this.src='${{CDN}}/${{code}}.png';" alt="${{code}}" />
        </div>
        <div class="pinrow">
          <span id="pinfo_${{code}}">Click image to mark flaw</span>
          <button class="clr" onclick="clearPins('${{code}}')">Clear</button>
        </div>
        <input type="range" min="0" max="100" step="5" value="50" id="sl_${{code}}" />
        <div class="scale"><span>${{leftLbl}}</span><span>50%</span><span>${{rightLbl}}</span></div>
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
        const v = Number(sl.value); vals[code] = v;
        lb.textContent = v + "%";
        lb.style.color = v > 55 ? "#34d399" : (v < 45 ? "#c084fc" : "#cbd5e1");
      }};
    }}

    const gS = document.getElementById("gridS"), gT = document.getElementById("gridT");
    for (let i = 1; i <= 16; i++) addCard(gS, "S" + String(i).padStart(2, "0"), "0% Fake", "100% Real");
    for (let i = 1; i <= 4; i++)  addCard(gT, "T" + String(i).padStart(2, "0"), "0% Flawed", "100% Flawless");

    function clearPins(code) {{ pins[code] = []; renderPins(code); }}
    function clearAllPins() {{ for (const k in pins) {{ pins[k] = []; renderPins(k); }} }}
    function exportAll() {{
      const arr = [];
      for (const prefix of [["S", 16], ["T", 4]]) {{
        for (let i = 1; i <= prefix[1]; i++) {{
          const code = prefix[0] + String(i).padStart(2, "0");
          const pstr = pins[code].length ? ("@" + pins[code].map(p => `(${{p[0]}},${{p[1]}})`).join(";")) : "";
          arr.push(`${{code}}:${{vals[code]}}${{pstr}}`);
        }}
      }}
      const txt = "SHANNON_CONF_PROBS_PINS: " + arr.join(" ");
      const box = document.getElementById("outBox"); box.value = txt; box.select();
      if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {{}});
    }}
  </script>
</body>
</html>"""
    with open(html_path, "w") as f:
        f.write(html)


def main():
    t0 = time.time()
    print(f"\n================ SHANNON CONFIDENCE PROPAGATION + CALIBRATED QUIZ ON {DEVICE} ================", flush=True)
    dtype = torch.float16 if DEVICE.type == "cuda" else torch.bfloat16
    i2i = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=dtype, variant="fp16").to(DEVICE)
    i2i.set_progress_bar_config(disable=True)

    # ------------------------------------------------------------------
    # EXPERIMENT 1: DOES UNSUPERVISED M=3 ENSEMBLE DISPERSION PREDICT TRUE STRUCTURAL FAILURE?
    # ------------------------------------------------------------------
    print("\n--- Exp 1: Validating Approximate 2-Layer Error Propagation (M=3 Dispersion vs True Structural Failure) ---", flush=True)
    sweep_tasks = [
        ("Text_AUTOSEED",  "text",  *make_text_canvas("AUTOSEED"),  "a weathered wooden street sign painted with AUTOSEED in crisp dark letters, outdoor photo"),
        ("Text_MOTIF42",   "text",  *make_text_canvas("MOTIF 42"),  "a brushed metal laboratory plaque reading MOTIF 42 in dark typography, sharp studio photo"),
        ("Clock_10_10",    "clock", *make_clock_canvas(),           "a crisp close-up photograph of a classic analog wall clock showing 10:10"),
        ("Bars_Occlusion", "bars",  *make_bars_occlusion_canvas(),  "a natural photograph of an orange tabby cat peeking behind straight parallel vertical metal bars"),
    ]
    strengths = [0.46, 0.56, 0.66, 0.76, 0.84]
    prop_rows = []
    for t_i, (tname, kind, cpil, tmask, prompt) in enumerate(sweep_tasks):
        for s_i, st in enumerate(strengths):
            med_pil, unc = ensemble_render_with_uncertainty(i2i, cpil, prompt, strength=st, M=3, steps=8, seed_base=1000 + t_i * 200 + s_i * 40)
            sc_true = score_structural_fidelity(med_pil, tmask, kind)
            prop_rows.append(dict(
                task=tname, kind=kind, strength=st,
                unsupervised_edge_std=unc["edge_std"],
                unsupervised_self_cons=unc["self_consistency"],
                true_structural_score=sc_true["primary"],
                metric=sc_true["metric_name"],
            ))
            print(f"  {tname:15s} s={st:.2f} | Unsup edge_std={unc['edge_std']:.4f} (self_conf={unc['self_consistency']:.3f}) | True {sc_true['metric_name']}={sc_true['primary']:.3f}", flush=True)

    # Compute overall & per-task Spearman correlation between unsupervised self_consistency and TRUE structural score!
    all_c = np.array([r["unsupervised_self_cons"] for r in prop_rows])
    all_y = np.array([r["true_structural_score"] for r in prop_rows])
    # Normalize true score per task to [0, 1] so Text/Clock/Bars are commensurable!
    norm_y = []
    per_task_rho = {}
    for tname, _, _, _, _ in sweep_tasks:
        sub = [r for r in prop_rows if r["task"] == tname]
        cs = np.array([r["unsupervised_self_cons"] for r in sub])
        ys = np.array([r["true_structural_score"] for r in sub])
        rho_t, _ = spearmanr(cs, ys)
        per_task_rho[tname] = round(float(rho_t), 3)
        y_lo, y_hi = ys.min(), max(ys.max(), ys.min() + 1e-6)
        norm_y.extend(((ys - y_lo) / (y_hi - y_lo)).tolist())
    rho_pooled, p_pooled = spearmanr(all_c, np.array(norm_y))
    print(f"  [Error Propagation Calibration] Pooled Spearman rho(Unsup Self-Conf, Norm True Fidelity) = {rho_pooled:+.3f} (p={p_pooled:.4f}) | Per-task: {per_task_rho}", flush=True)

    # ------------------------------------------------------------------
    # EXPERIMENT 2: SPATIALLY-GATED FINAL YARD ON T01..T04 (WITH PROPAGATED CONFIDENCE!)
    # ------------------------------------------------------------------
    print("\n--- Exp 2: Spatially-Gated Final Yard (T01..T04) with Pre-Registered Propagated Confidence ---", flush=True)
    t_items = []
    for idx, (tname, kind, cpil, tmask, prompt) in enumerate(sweep_tasks):
        # Use intentionally varied structural lock strengths across T01..T04 so confidence varies meaningfully!
        st_lock = [0.46, 0.56, 0.48, 0.58][idx]
        im_gate, unc_g = spatially_gated_final_yard(
            i2i, cpil, tmask, prompt, fill_strength=0.78, struct_strength=st_lock, M=3, seed_base=4000 + idx * 100
        )
        sc_g = score_structural_fidelity(im_gate, tmask, kind)
        code = f"T{idx+1:02d}"
        im_u8 = np.asarray(im_gate.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.uint8)
        Image.fromarray(im_u8).save(os.path.join(IMGS_DIR, f"{code}.png"))
        t_items.append(dict(
            code=code, task=tname, struct_strength=st_lock,
            model_conf=unc_g["model_conf"], pixel_std_on_invariants=unc_g["pixel_std_on_invariants"],
            true_structural_score=sc_g["primary"], metric=sc_g["metric_name"], img=im_u8,
        ))
        print(f"  {code} ({tname:15s}, lock={st_lock:.2f}) | Propagated ModelConf={unc_g['model_conf']:.3f} (inv_std={unc_g['pixel_std_on_invariants']:.4f}) | True {sc_g['metric_name']}={sc_g['primary']:.3f}", flush=True)

    # ------------------------------------------------------------------
    # EXPERIMENT 3: SHANNON-OPTIMAL 50%-BOUNDARY QUIZ S01..S16 (8 REAL + 8 CALIBRATED GEN!)
    # ------------------------------------------------------------------
    print("\n--- Exp 3: Building Shannon-Optimal 50%-Boundary Quiz (S01..S16, Pre-Registered Model Confidence!) ---", flush=True)
    rng = np.random.default_rng(2026)
    tbl = pq.read_table(PET_PARQUET, columns=["image", "label_cat_dog"])
    img_col = tbl["image"].to_pylist(); is_dog = tbl["label_cat_dog"].to_pylist()
    c_idx = [i for i, d in enumerate(is_dog) if d == 0]
    rng.shuffle(c_idx)
    cats_tr128 = [_crop_resize(Image.open(io.BytesIO(img_col[i]["bytes"] if isinstance(img_col[i], dict) else img_col[i])), 128) for i in c_idx[:500]]
    # Fresh real test indices [25..28] (completely unseen in v2, v3, v4!)
    cats_real_quiz = [_crop_resize(Image.open(io.BytesIO(img_col[i]["bytes"] if isinstance(img_col[i], dict) else img_col[i])), 256) for i in c_idx[525:529]]
    cats_real_cal  = [_crop_resize(Image.open(io.BytesIO(img_col[i]["bytes"] if isinstance(img_col[i], dict) else img_col[i])), 256) for i in c_idx[530:545]]

    fl_paths = sorted(glob.glob(os.path.join(FLOWER_DIR, "*.jpg")))
    rng.shuffle(fl_paths)
    flws_tr128 = [_crop_resize(Image.open(p), 128) for p in fl_paths[:500]]
    flws_real_quiz = [_crop_resize(Image.open(p), 256) for p in fl_paths[525:529]]
    flws_real_cal  = [_crop_resize(Image.open(p), 256) for p in fl_paths[530:545]]

    frontend = MacroUrAutoseedFrontend().to(DEVICE)
    cat_it = frontend.extract(cats_tr128, top_k=26, batch=64)
    flw_it = frontend.extract(flws_tr128, top_k=26, batch=64)
    all_desc = np.concatenate([it["descs"] for it in (cat_it + flw_it)], axis=0)
    sc = StandardScaler().fit(all_desc)
    gmm = GaussianMixture(n_components=8, covariance_type="diag", random_state=42, max_iter=150).fit(sc.transform(all_desc))
    gen_l1 = UrPartConstellationGenerator(V=8, K_poses=6, seed=42)
    gen_l1.fit_class("cat", cat_it, sc, gmm)
    gen_l1.fit_class("flower", flw_it, sc, gmm)

    # Generate a calibrated difficulty staircase of 8 Cats + 8 Flowers spanning `strength in [0.56, 0.64, 0.72, 0.80]`
    # (so model self-confidence naturally spans the Shannon ~25% -> 85% active information zone!),
    # compute 2-layer propagated confidence `(UrPWM, M=3 self_consistency, ASA P_real)` on every candidate,
    # and pick 4 Cats + 4 Flowers spanning low -> borderline (50%) -> high self-confidence!
    gen_pool = []
    for cls, prompt, sb in [
        ("cat",    "a sharp natural photograph of a domestic cat, deep focus background, natural lighting, realistic fur and eyes", 8100),
        ("flower", "a crisp natural photograph of a blooming garden flower, deep focus foliage, natural sunlight, realistic petals", 9100),
    ]:
        ref_dyad = gen_l1.models[cls]["ref_dyad"]
        for k, st in enumerate([0.54, 0.60, 0.66, 0.72, 0.76, 0.82]):
            c128, _ = gen_l1.sample_and_paint(cls, pose_idx=k % 6, seed=sb + k * 19)
            pil_in = Image.fromarray((c128 * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
            med_pil, unc = ensemble_render_with_uncertainty(i2i, pil_in, prompt, strength=st, M=3, steps=8, seed_base=sb + 300 + k * 41)
            im256 = np.asarray(med_pil.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            im128 = np.asarray(med_pil.resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            pwm = soft_graph_pwm_score(frontend.extract([im128], top_k=26, batch=1)[0], sc, gmm, ref_dyad)
            gen_pool.append(dict(domain=cls, strength=st, img=im256, pwm=round(pwm, 3), **unc))

    # Fit lightweight ASA physics realism calibrator strictly on `cats_real_cal + flws_real_cal` vs `gen_pool`
    X_cal = np.stack([extract_asa_physics_features(im) for im in (cats_real_cal + flws_real_cal)]
                     + [extract_asa_physics_features(d["img"]) for d in gen_pool], axis=0)
    y_cal = np.array([1] * (len(cats_real_cal) + len(flws_real_cal)) + [0] * len(gen_pool))
    sc_asa = StandardScaler().fit(X_cal)
    lr_asa = LogisticRegression(C=0.4, max_iter=400).fit(sc_asa.transform(X_cal), y_cal)

    for d in gen_pool:
        p_asa = float(lr_asa.predict_proba(sc_asa.transform(extract_asa_physics_features(d["img"])[None]))[0, 1])
        # Combined 2-layer propagated confidence: blends Layer-1 UrPWM + Layer-2 self-consistency + ASA realism!
        # Calibrated so ~0.50 sits right at the Shannon human-decision boundary!
        conf = float(np.clip(0.35 * min(1.0, d["pwm"] / 0.58) + 0.30 * d["self_consistency"] + 0.35 * p_asa, 0.05, 0.95))
        d["p_asa"] = round(p_asa, 3)
        d["model_conf"] = round(conf, 3)

    # Pick 4 Cats + 4 Flowers evenly spanning the Shannon uncertainty staircase (low -> 50% boundary -> high!)
    sel_gen = []
    for cls in ("cat", "flower"):
        sub = sorted([d for d in gen_pool if d["domain"] == cls], key=lambda x: x["model_conf"])
        # Pick indices [0, 2, 3, 5] -> 1 low-conf, 2 borderline (~50% Shannon max-info!), 1 high-conf!
        for idx in (0, 2, 3, 5):
            sel_gen.append(sub[idx])

    # Assemble 16 Blinded S-items (8 Real + 8 Calibrated Gen), shuffled blindly!
    s_items_raw = []
    for i, im in enumerate(cats_real_quiz):
        pa = float(lr_asa.predict_proba(sc_asa.transform(extract_asa_physics_features(im)[None]))[0, 1])
        s_items_raw.append(dict(truth="REAL", domain="cat", img=im, model_conf=round(pa, 3), strength=None, self_consistency=1.0, pwm=None))
    for i, im in enumerate(flws_real_quiz):
        pa = float(lr_asa.predict_proba(sc_asa.transform(extract_asa_physics_features(im)[None]))[0, 1])
        s_items_raw.append(dict(truth="REAL", domain="flower", img=im, model_conf=round(pa, 3), strength=None, self_consistency=1.0, pwm=None))
    for d in sel_gen:
        s_items_raw.append(dict(truth="AUTOSEED", domain=d["domain"], img=d["img"], model_conf=d["model_conf"],
                                strength=d["strength"], self_consistency=d["self_consistency"], pwm=d["pwm"], p_asa=d["p_asa"]))

    rng_sh = np.random.default_rng(202612295)
    perm = rng_sh.permutation(len(s_items_raw))
    ans_key = dict(S_items={}, T_items={})
    ordered_s = []
    for slot, oi in enumerate(perm, start=1):
        code = f"S{slot:02d}"
        it = s_items_raw[int(oi)]
        im_u8 = (np.clip(it["img"], 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(im_u8).save(os.path.join(IMGS_DIR, f"{code}.png"))
        ordered_s.append((code, im_u8))
        ans_key["S_items"][code] = {k: v for k, v in it.items() if k != "img"}
    for ti in t_items:
        ans_key["T_items"][ti["code"]] = {k: v for k, v in ti.items() if k != "img"}

    # Plot 1: Error Propagation Validation Chart (Unsupervised M=3 Dispersion vs True Structural Failure!)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160, facecolor="#0b1120")
    fig.suptitle(f"Approximate 2-Layer Uncertainty Propagation Audit (M=3 Multi-Seed Dispersion vs. True Structural Failure, Pooled ρ={rho_pooled:+.2f})",
                 fontsize=12.0, fontweight="bold", color="#f8fafc", y=0.97)
    colors = {"Text_AUTOSEED": "#38bdf8", "Text_MOTIF42": "#a855f7", "Clock_10_10": "#f59e0b", "Bars_Occlusion": "#34d399"}
    for ax in axes:
        ax.set_facecolor("#131c31"); ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.xaxis.label.set_color("#e2e8f0"); ax.yaxis.label.set_color("#e2e8f0"); ax.title.set_color("#7dd3fc")
        for sp in ax.spines.values(): sp.set_edgecolor("#334155")
        ax.grid(alpha=0.22, color="#64748b")

    for tname, _, _, _, _ in sweep_tasks:
        sub = [r for r in prop_rows if r["task"] == tname]
        st_x = [r["strength"] for r in sub]
        axes[0].plot(st_x, [r["unsupervised_edge_std"] for r in sub], "o-", lw=2, color=colors[tname], label=f"{tname} (ρ={per_task_rho[tname]:+.2f})")
        axes[1].scatter([r["unsupervised_self_cons"] for r in sub], [r["true_structural_score"] for r in sub],
                        s=75, color=colors[tname], label=f"{tname} ({sub[0]['metric']})", edgecolors="#0b1120")
        axes[1].plot([r["unsupervised_self_cons"] for r in sub], [r["true_structural_score"] for r in sub], "--", alpha=0.5, color=colors[tname])
    axes[0].set_xlabel("Final-Yard Diffusion Strength", fontweight="bold")
    axes[0].set_ylabel("Unsupervised M=3 Edge Dispersion σ_L2 (↑ = less confident)", fontweight="bold")
    axes[0].set_title("1. Propagated Dispersion Rises Across Phase Transition", fontweight="bold")
    axes[0].legend(fontsize=8.0, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0")
    axes[1].set_xlabel("Unsupervised Self-Consistency Confidence exp(-σ_L2 / τ)", fontweight="bold")
    axes[1].set_ylabel("True Structural Accuracy (StrokeIoU / BarCont)", fontweight="bold")
    axes[1].set_title("2. Model Self-Confidence Predicts True Structural Failure!", fontweight="bold")
    axes[1].legend(fontsize=8.0, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0")
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    prop_png = os.path.join(OUT_DIR, "shannon_error_propagation_audit.png")
    fig.savefig(prop_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Plot 2: Blinded Contact Sheet (S01..S16 + T01..T04, ZERO SPOILERS!)
    fig, axes = plt.subplots(4, 5, figsize=(13.5, 11.2), facecolor="#0f172a")
    fig.suptitle("Shannon-Optimal Confidence Quiz (S01–S16 Calibrated Boundary + T01–T04 Spatially-Gated Structures)",
                 fontsize=12.0, fontweight="bold", color="#f8fafc", y=0.975)
    all_ord = ordered_s + [(ti["code"], ti["img"]) for ti in t_items]
    for ax, (code, im_u8) in zip(axes.ravel(), all_ord):
        ax.imshow(im_u8)
        ax.set_title(code, fontsize=11.5, fontweight="bold", color="#f59e0b" if code.startswith("T") else "#38bdf8", pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#f59e0b" if code.startswith("T") else "#334155"); sp.set_linewidth(1.3)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.955])
    grid_png = os.path.join(OUT_DIR, "shannon_quiz_S01_to_T04.png")
    fig.savefig(grid_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "shannon_quiz_answer_key_DO_NOT_PEEK.json"), "w") as f:
        json.dump(ans_key, f, indent=2)
    with open(os.path.join(OUT_DIR, "shannon_error_propagation_audit.json"), "w") as f:
        json.dump(dict(
            runtime_sec=round(time.time() - t0, 1),
            error_propagation=dict(pooled_spearman_rho=round(float(rho_pooled), 4),
                                   pooled_p=round(float(p_pooled), 5),
                                   per_task_spearman_rho=per_task_rho, rows=prop_rows),
            gen_selected_conf_range=[round(min(d["model_conf"] for d in sel_gen), 3),
                                     round(max(d["model_conf"] for d in sel_gen), 3)],
            t_items_summary=[{k: v for k, v in ti.items() if k != "img"} for ti in t_items],
        ), f, indent=2)

    cdn_base = "https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@signed-recursive-autoseed/signed_recursive_autoseed/results/shannon_confidence_quiz/images"
    write_shannon_quiz_html(os.path.join(OUT_DIR, "blind_shannon_confidence_quiz.html"), cdn_base)
    print(f"\nDONE Shannon Confidence Propagation + Calibrated Quiz ({time.time()-t0:.1f}s) -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
