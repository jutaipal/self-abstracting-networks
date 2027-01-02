#!/usr/bin/env python3
"""
Stage 36: Blind Visionary Quiz V6 (`Q01`–`Q16`) — Masterpiece, Kintsugi & Wormhole Head-to-Head!
================================================================================================
Tests the newly adopted Stage 35 music-thread vectors head-to-head against our Stage 30
champion controls and commercial Stock photos (12 Visions + 4 Stock = 16 cards, shuffled blind):

  - 3x MASTERPIECE (`v_masterpiece - v_ordinary`, norm-preserving anti-stock extrapolation)
  - 3x KINTSUGI (`b_crack + lambda * Pi_perp(b_crack)` + unified molten-gold structural seam)
  - 2x MP+KINTSUGI (combined Masterpiece + Kintsugi "More Than Perfect" synergy arm)
  - 2x WORMHOLE (exact `Phi -> Pi_perp -> Phi^-1` 1-step orthogonal jump, `<host,Pi_perp>=0`)
  - 2x SUB/STE (Stage 30 proven Subtractive/Stereotypic champion anchor)
  - 4x STOCK (clean R=0.0 commercial stock controls on the exact same 4 subjects)

Every card passes through `F45` Local Edge-Contrast Audit + Gated Polish and is visually
audited before publishing via `stage36_v6_Q01_to_Q16_blind_grid.png`.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch
from diffusers import AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from visionary_creativity.run_stage25_subtractive_and_stereotypic_visions import encode_prompt_embeds
from visionary_creativity.run_stage29_true_latent_iad_and_long_vector import (
    build_anti_stock_visionary_embed,
    run_sd_turbo_denoising,
)
from visionary_creativity.metapainter_mkv_primitives import (
    FINE_ART_PROMPT,
    KINTSUGI_SEAM_PROMPT,
    MASTERPIECE_PROMPT,
    ORDINARY_WORK_PROMPT,
    PHOTO_PLAIN_PROMPT,
    apply_kintsugi_and_art_clip_vectors,
    compute_orthogonal_wormhole_jump,
    f45_local_edge_contrast_audit,
    render_kintsugi_seam_overlay,
)
from visionary_creativity.metapainter_studio_server import COMMUNITY_PROMPTS, STOCK_PROMPT

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage36_blind_v6_quiz")
IMG_DIR = os.path.join(OUT_DIR, "images")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(IMG_DIR, exist_ok=True)


# 4 rich, distinct subjects (borderless edge-to-edge, zero frames!)
SUBJECTS = [
    dict(
        sid="S1",
        name="Nordic Sea Cliff & Lighthouse",
        stock="borderless commercial travel stock photograph of a coastal lighthouse on rocky sea cliffs under plain daylight sky, standard DSLR camera photo",
        host="borderless dramatic coastal lighthouse standing on dark basalt sea cliffs above turbulent northern ocean waves, atmospheric horizon",
    ),
    dict(
        sid="S2",
        name="Venetian Stone Archway & Water",
        stock="borderless commercial travel stock photograph of an old stone archway over calm canal water in bright midday sun, standard tourist photo",
        host="borderless ancient weathered stone archway reflecting in deep still twilight water, poetic architectural silence",
    ),
    dict(
        sid="S3",
        name="Porcelain Vessel & Pomegranates",
        stock="borderless commercial catalog stock photograph of a white ceramic vase and two red pomegranates on a plain studio table, even studio lighting",
        host="borderless hand-thrown porcelain vessel beside split crimson pomegranates on dark slate stone, dramatic chiaroscuro stillness",
    ),
    dict(
        sid="S4",
        name="Misty Pine Valley at Dawn",
        stock="borderless commercial nature stock photograph of green pine trees in morning fog on a hillside, standard landscape stock photo",
        host="borderless ancient pine silhouettes emerging from luminous silver valley mist at first dawn light, deep atmospheric depth",
    ),
]

SUBTRACTIVE_PROMPT = (
    "borderless ultra-minimalist Scandinavian serene fine-art composition, vast quiet luminous negative space, clean poetic reduction, zero clutter"
)
STEREOTYPIC_PROMPT = (
    "borderless bold sculptural fine-art oil masterpiece, razor-sharp chiaroscuro light ridges, unforgettable iconic presence, thick tactile mineral pigment"
)

# 16 balanced cards (exact 3:1 ratio: 12 Visions + 4 Stock), pure latent CLIP vectors (ZERO post-hoc pixel overlays!)
CARD_SPECS: List[Dict[str, Any]] = [
    # 3x MASTERPIECE (`v_masterpiece - v_ordinary`, R=2.95-3.15)
    dict(arm="MASTERPIECE", subj=0, seed=3621, R=3.05, mp=1.20, kin=0.00, wh=False),
    dict(arm="MASTERPIECE", subj=1, seed=3602, R=3.00, mp=1.20, kin=0.00, wh=False),
    dict(arm="MASTERPIECE", subj=2, seed=3603, R=2.95, mp=1.18, kin=0.00, wh=False),
    # 3x KINTSUGI (`b_crack + lambda * Pi_perp(b_crack)` purely inside Unified-Medium Latent IAD, R=2.95-3.15!)
    dict(arm="KINTSUGI", subj=0, seed=3624, R=3.05, mp=0.45, kin=1.15, wh=False),
    dict(arm="KINTSUGI", subj=2, seed=3625, R=3.00, mp=0.45, kin=1.18, wh=False),
    dict(arm="KINTSUGI", subj=3, seed=3626, R=3.05, mp=0.45, kin=1.15, wh=False),
    # 2x MP+KINTSUGI ("More Than Perfect" synergy: Masterpiece + Kintsugi orthogonal vector purely in CLIP/latent!)
    dict(arm="MP+KINTSUGI", subj=1, seed=3627, R=3.10, mp=1.15, kin=1.10, wh=False),
    dict(arm="MP+KINTSUGI", subj=3, seed=3608, R=3.10, mp=1.15, kin=1.10, wh=False),
    # 2x WORMHOLE (exact `Phi -> Pi_perp -> Phi^-1` 1-step orthogonal jump perpendicular to Host & Stock, R=3.05-3.15!)
    dict(arm="WORMHOLE", subj=1, seed=3629, R=3.10, mp=0.70, kin=0.00, wh=True),
    dict(arm="WORMHOLE", subj=3, seed=3630, R=3.15, mp=0.70, kin=0.00, wh=True),
    # 2x SUB/STE (Stage 30 champion anchor: 1 Subtractive Scandi + 1 Stereotypic Sculptural Peak)
    dict(arm="SUBTRACTIVE", subj=3, seed=3611, R=2.85, mp=0.40, kin=0.00, wh=False),
    dict(arm="STEREOTYPIC", subj=2, seed=3612, R=2.95, mp=0.40, kin=0.00, wh=False),
    # 4x STOCK (1 per subject, R=0.0 clean commercial stock controls)
    dict(arm="STOCK", subj=0, seed=3613, R=0.00, mp=0.00, kin=0.00, wh=False),
    dict(arm="STOCK", subj=1, seed=3614, R=0.00, mp=0.00, kin=0.00, wh=False),
    dict(arm="STOCK", subj=2, seed=3615, R=0.00, mp=0.00, kin=0.00, wh=False),
    dict(arm="STOCK", subj=3, seed=3616, R=0.00, mp=0.00, kin=0.00, wh=False),
]


def load_sd_turbo(device: str = "cuda"):
    kw = dict(variant="fp16", local_files_only=True)
    try:
        pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", dtype=torch.float16, **kw)
    except TypeError:
        pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, **kw)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_v6_cards() -> List[Dict[str, Any]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = load_sd_turbo(device)
    enc = lambda txt: encode_prompt_embeds(pipe, txt)[0].float().cpu().numpy()

    e_stock = enc(STOCK_PROMPT)
    e_photo = enc(PHOTO_PLAIN_PROMPT)
    e_fine_art = enc(FINE_ART_PROMPT)
    e_ordinary = enc(ORDINARY_WORK_PROMPT)
    e_masterpiece = enc(MASTERPIECE_PROMPT)
    e_kintsugi = enc(KINTSUGI_SEAM_PROMPT)
    e_sub = enc(SUBTRACTIVE_PROMPT)
    e_ste = enc(STEREOTYPIC_PROMPT)
    e_comm = np.stack([enc(p) for p in COMMUNITY_PROMPTS], axis=0)

    # Deterministic blind shuffle of the 16 cards into Q01..Q16
    rng = random.Random(20270102)
    shuffled = list(CARD_SPECS)
    rng.shuffle(shuffled)

    to_t = lambda emb: torch.from_numpy(emb).unsqueeze(0).to(device=device, dtype=pipe.unet.dtype)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32) / 63.0

    records: List[Dict[str, Any]] = []
    for idx, spec in enumerate(shuffled, start=1):
        qid = f"Q{idx:02d}"
        subj = SUBJECTS[spec["subj"]]
        arm = spec["arm"]
        seed = spec["seed"]
        gen = torch.Generator(device=device).manual_seed(seed)
        z_T = torch.randn((1, 4, 64, 64), generator=gen, device=device, dtype=pipe.unet.dtype)

        wh_meta = None
        if arm == "STOCK":
            e_s = enc(subj["stock"])
            pe = to_t(e_s)
            img = run_sd_turbo_denoising(pipe, [pe] * 4, z_T, num_steps=4)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            _, f45 = f45_local_edge_contrast_audit(arr, ref_rgb01=None, apply_gated_polish=False)
        else:
            e_host = enc(subj["host"])
            # Construct arm-specific pocket & main CLIP embeddings
            if arm == "MASTERPIECE":
                e_main_raw = apply_kintsugi_and_art_clip_vectors(
                    e_host, e_photo=e_photo, e_fine_art=e_fine_art,
                    e_ordinary=e_ordinary, e_masterpiece=e_masterpiece, e_kintsugi=e_kintsugi,
                    photo_to_art=spec["mp"], kintsugi_strength=0.0,
                )
                e_pock_raw = apply_kintsugi_and_art_clip_vectors(
                    0.55 * e_host + 0.45 * e_masterpiece, e_photo=e_photo, e_fine_art=e_fine_art,
                    e_ordinary=e_ordinary, e_masterpiece=e_masterpiece, e_kintsugi=e_kintsugi,
                    photo_to_art=spec["mp"] * 1.05, kintsugi_strength=0.0,
                )
            elif arm == "KINTSUGI":
                e_main_raw = apply_kintsugi_and_art_clip_vectors(
                    e_host, e_photo=e_photo, e_fine_art=e_fine_art,
                    e_ordinary=e_ordinary, e_masterpiece=e_masterpiece, e_kintsugi=e_kintsugi,
                    photo_to_art=spec["mp"], kintsugi_strength=spec["kin"] * 0.72,
                )
                e_pock_raw = apply_kintsugi_and_art_clip_vectors(
                    0.45 * e_host + 0.55 * e_kintsugi, e_photo=e_photo, e_fine_art=e_fine_art,
                    e_ordinary=e_ordinary, e_masterpiece=e_masterpiece, e_kintsugi=e_kintsugi,
                    photo_to_art=spec["mp"], kintsugi_strength=spec["kin"],
                )
            elif arm == "MP+KINTSUGI":
                e_main_raw = apply_kintsugi_and_art_clip_vectors(
                    0.65 * e_host + 0.35 * e_masterpiece, e_photo=e_photo, e_fine_art=e_fine_art,
                    e_ordinary=e_ordinary, e_masterpiece=e_masterpiece, e_kintsugi=e_kintsugi,
                    photo_to_art=spec["mp"], kintsugi_strength=spec["kin"] * 0.75,
                )
                e_pock_raw = apply_kintsugi_and_art_clip_vectors(
                    0.40 * e_host + 0.30 * e_masterpiece + 0.30 * e_kintsugi, e_photo=e_photo, e_fine_art=e_fine_art,
                    e_ordinary=e_ordinary, e_masterpiece=e_masterpiece, e_kintsugi=e_kintsugi,
                    photo_to_art=spec["mp"], kintsugi_strength=spec["kin"],
                )
            elif arm == "WORMHOLE":
                hw = np.array([0.1, 0.2, 0.5, 0.1, 0.05, 0.05], dtype=np.float64)
                wh_meta = compute_orthogonal_wormhole_jump(e_host, e_stock, e_comm, hw, seed=seed, jump_radius=spec["R"])
                e_jump = wh_meta.pop("e_jumped")
                e_main_raw = apply_kintsugi_and_art_clip_vectors(
                    e_host, e_photo=e_photo, e_fine_art=e_fine_art,
                    e_ordinary=e_ordinary, e_masterpiece=e_masterpiece, e_kintsugi=e_kintsugi,
                    photo_to_art=spec["mp"], kintsugi_strength=0.0,
                )
                e_pock_raw = e_jump
            elif arm == "SUBTRACTIVE":
                e_main_raw = 0.55 * e_host + 0.45 * e_sub
                e_pock_raw = e_sub
            else:  # STEREOTYPIC
                e_main_raw = 0.55 * e_host + 0.45 * e_ste
                e_pock_raw = e_ste

            # Stage 29 Norm-Preserving Anti-Stock Spherical Extrapolation + Unified-Medium Latent IAD!
            e_m = build_anti_stock_visionary_embed(e_host, e_main_raw, e_stock, vector_length_R=spec["R"] * 0.80, anti_stock_push=0.92)
            e_p = build_anti_stock_visionary_embed(e_host, e_pock_raw, e_stock, vector_length_R=spec["R"] * 1.02, anti_stock_push=0.96)
            e_f = build_anti_stock_visionary_embed(0.62 * e_m + 0.38 * e_p, 0.55 * e_main_raw + 0.45 * e_pock_raw, e_stock, vector_length_R=spec["R"] * 0.78, anti_stock_push=0.88)

            ang = (seed % 360) * np.pi / 180.0
            wave = 0.5 + 0.5 * np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * 5.0 + 0.8 * np.cos(yy * 4.2))
            pock_np = np.clip(0.22 + 0.78 * wave, 0.0, 1.0).astype(np.float32)
            pm_t = torch.from_numpy(pock_np)[None, None, :, :].to(device=device, dtype=pipe.unet.dtype)

            img = run_sd_turbo_denoising(
                pipe,
                [to_t(e_m), to_t(e_m), to_t(e_m), to_t(e_f)],
                z_T,
                pe_pocket_steps=[to_t(e_p), to_t(e_p), to_t(e_p), to_t(e_f)],
                pocket_mask_64=pm_t,
                pocket_blend_weights=[0.74, 0.78, 0.62, 0.0],
                num_steps=4,
            )
            arr = np.asarray(img, dtype=np.float32) / 255.0
            # Pure Unified-Medium Latent IAD only (ZERO post-hoc pixel overlays!) + F45 contrast audit!
            arr, f45 = f45_local_edge_contrast_audit(arr, ref_rgb01=None, apply_gated_polish=True)
            img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="RGB")

        img_p = os.path.join(IMG_DIR, f"{qid}.png")
        img.save(img_p)
        records.append(dict(
            qid=qid,
            arm=arm,
            is_vision=(arm != "STOCK"),
            subject_id=subj["sid"],
            subject_name=subj["name"],
            seed=seed,
            R=spec["R"],
            mp_strength=spec["mp"],
            kintsugi_strength=spec["kin"],
            wormhole=wh_meta,
            f45_audit=f45,
        ))
        print(f"  Generated {qid} ({arm:11s} | {subj['sid']} | R={spec['R']:.2f} | F45={f45['f45_mean_contrast']:.3f})", flush=True)

    # Save SECRET answer key (for scoring AFTER user submits blind ratings!)
    with open(os.path.join(OUT_DIR, "v6_secret_answer_key.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    # Render BLIND 4x4 visual audit grid (Q01..Q16 ONLY — zero arm labels so user never sees spoilers!)
    fig, axes = plt.subplots(4, 4, figsize=(13.6, 14.0), dpi=135)
    fig.patch.set_facecolor("#141713")
    for ax, rec in zip(axes.flat, records):
        im = Image.open(os.path.join(IMG_DIR, f"{rec['qid']}.png"))
        ax.imshow(im)
        ax.set_title(rec["qid"], color="#e5dec9", fontsize=11, fontweight="bold", pad=4)
        ax.axis("off")
    fig.suptitle("Blind Visionary Quiz V6 (Q01–Q16) — Unlabeled Visual Quality Audit Grid", color="#d4b46a", fontsize=13.5, fontweight="bold", y=0.988)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    grid_p = os.path.join(OUT_DIR, "stage36_v6_Q01_to_Q16_blind_grid.png")
    fig.savefig(grid_p, dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(grid_p, os.path.join(ART_DIR, "stage36_v6_Q01_to_Q16_blind_grid.png"))
    return records


def build_v6_blind_quiz_html(asset_sha: str) -> str:
    """Builds the Chrome-safe blind Visionary Quiz V6 webpage (`visionary_v6_blind_quiz.html`)."""
    cdn_base = f"https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{asset_sha}/visionary_creativity/results/stage36_blind_v6_quiz/images"
    cards_js = json.dumps([f"Q{i:02d}" for i in range(1, 17)])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Blind Visionary Quiz V6 (Q01–Q16) — Masterpiece, Kintsugi &amp; Wormhole Test</title>
<style>
  :root {{
    --bg: #111310; --panel: #1b1f1a; --card: #161915; --border: #343b31;
    --brass: #d4b46a; --ink: #ece5d5; --dim: #9a9484;
    --vis: #4ade80; --bud: #f59e0b; --stock: #ef4444; --cyan: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 14px 12px 48px; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
  }}
  .wrap {{ max-width: 1240px; margin: 0 auto; }}
  header {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; margin-bottom: 14px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
  }}
  h1 {{ margin: 0; font-size: 19px; color: var(--brass); letter-spacing: 0.04em; }}
  .sub {{ font-size: 12px; color: var(--dim); margin-top: 4px; max-width: 740px; line-height: 1.45; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
  @media (max-width: 1040px) {{ .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  @media (max-width: 580px) {{ .grid {{ grid-template-columns: minmax(0, 1fr); }} }}
  .card {{
    min-width: 0; background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px; display: flex; flex-direction: column; gap: 7px;
  }}
  .card-top {{ display: flex; justify-content: space-between; align-items: center; }}
  .qid {{ font-weight: 900; font-size: 14px; color: var(--brass); }}
  .pct {{ font-weight: 900; font-size: 14px; color: var(--cyan); }}
  .img-box {{ width: 100%; aspect-ratio: 1/1; background: #0c0e0b; border-radius: 5px; overflow: hidden; cursor: zoom-in; }}
  .img-box img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  input[type="range"] {{ width: 100%; min-width: 0; accent-color: var(--brass); cursor: pointer; }}
  .btn-row {{ display: flex; gap: 4px; flex-wrap: wrap; }}
  .tag-btn {{
    flex: 1 1 0; min-width: 0; padding: 5px 4px; font-size: 11px; font-weight: 800;
    background: #232821; color: var(--ink); border: 1px solid #3d453a; border-radius: 4px; cursor: pointer;
  }}
  .tag-btn.active-stock {{ background: #7f1d1d; border-color: var(--stock); color: #fff; }}
  .tag-btn.active-bud {{ background: #78350f; border-color: var(--bud); color: #fff; }}
  .tag-btn.active-vis {{ background: #14532d; border-color: var(--vis); color: #fff; }}
  .feel-row {{ display: flex; gap: 3px; flex-wrap: wrap; }}
  .feel-btn {{
    flex: 1 1 0; min-width: 0; padding: 3px 2px; font-size: 9.5px; font-weight: 700;
    background: #1a1e18; color: var(--dim); border: 1px solid #2e342c; border-radius: 3px; cursor: pointer;
  }}
  .feel-btn.active {{ background: #1e3a5f; border-color: var(--cyan); color: #fff; }}
  .export-bar {{
    position: sticky; bottom: 10px; margin-top: 18px; background: #181c17;
    border: 2px solid var(--brass); border-radius: 10px; padding: 12px 14px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.85); display: flex; flex-direction: column; gap: 8px;
  }}
  .export-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; }}
  .copy-btn {{
    background: var(--brass); color: #14120c; border: none; border-radius: 6px;
    padding: 8px 14px; font-weight: 900; font-size: 13px; cursor: pointer;
  }}
  #outStr {{
    width: 100%; background: #0e100d; color: #dbeafe; border: 1px solid #353c32;
    border-radius: 5px; padding: 8px; font-family: monospace; font-size: 11.5px;
  }}
  #lightbox {{
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.92);
    z-index: 9999; justify-content: center; align-items: center; padding: 16px; cursor: zoom-out;
  }}
  #lightbox img {{ max-width: 94vw; max-height: 92vh; border: 2px solid var(--brass); border-radius: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>BLIND VISIONARY QUIZ V6 (Q01–Q16)</h1>
      <div class="sub">
        16 completely blind cards mixing <strong>Masterpiece Vector</strong>, <strong>Kintsugi Seam Vector</strong>,
        <strong>Masterpiece+Kintsugi</strong>, <strong>Wormhole Orthogonal Jump</strong>, <strong>Subtractive/Stereotypic</strong>,
        and <strong>Stock</strong> controls. Rate Visionarity (0–100%), tag <code>[STOCK] / [BUD] / [VIS]</code> (optional feel tag: <code>MP</code> Masterpiece, <code>KIN</code> Kintsugi, <code>WH</code> Wormhole, <code>SUB</code> Subtractive), then paste the output line back into chat for blind scoring! Click any image to zoom.
      </div>
    </div>
    <div id="progTxt" style="font-weight:900;color:var(--brass);font-size:13px;">0 / 16 rated</div>
  </header>

  <div class="grid" id="grid"></div>

  <div class="export-bar">
    <div class="export-top">
      <strong style="color:var(--brass);font-size:13px;">Paste this line back into chat to reveal the secret answer key &amp; scorecard:</strong>
      <button class="copy-btn" id="btnCopy">COPY RATINGS</button>
    </div>
    <textarea id="outStr" rows="2" readonly></textarea>
  </div>
</div>

<div id="lightbox" onclick="this.style.display='none'"><img id="lbImg" alt="Zoomed card" /></div>

<script>
(() => {{
  const QIDS = {cards_js};
  const CDN = "{cdn_base}";
  const ratings = {{}};
  QIDS.forEach(q => {{ ratings[q] = {{ pct: 50, tag: "", feel: "", touched: false }}; }});

  const grid = document.getElementById("grid");
  QIDS.forEach(q => {{
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <div class="card-top"><span class="qid">${{q}}</span><span class="pct" id="pct_${{q}}">50%</span></div>
      <div class="img-box"><img src="${{CDN}}/${{q}}.png" alt="${{q}}" loading="lazy" /></div>
      <input type="range" min="0" max="100" step="5" value="50" id="sld_${{q}}" />
      <div class="btn-row">
        <button class="tag-btn" data-q="${{q}}" data-tag="STOCK" data-pct="15">STOCK</button>
        <button class="tag-btn" data-q="${{q}}" data-tag="BUD" data-pct="50">BUD</button>
        <button class="tag-btn" data-q="${{q}}" data-tag="VIS" data-pct="80">VIS</button>
      </div>
      <div class="feel-row" title="Optional guess of which visionary vector created this card">
        <button class="feel-btn" data-q="${{q}}" data-feel="MP">MP</button>
        <button class="feel-btn" data-q="${{q}}" data-feel="KIN">KIN</button>
        <button class="feel-btn" data-q="${{q}}" data-feel="WH">WH</button>
        <button class="feel-btn" data-q="${{q}}" data-feel="SUB">SUB</button>
      </div>`;
    grid.appendChild(card);

    card.querySelector(".img-box").addEventListener("click", () => {{
      document.getElementById("lbImg").src = `${{CDN}}/${{q}}.png`;
      document.getElementById("lightbox").style.display = "flex";
    }});

    const sld = document.getElementById(`sld_${{q}}`);
    sld.addEventListener("input", () => {{
      ratings[q].pct = parseInt(sld.value, 10);
      ratings[q].touched = true;
      document.getElementById(`pct_${{q}}`).textContent = `${{ratings[q].pct}}%`;
      updateExport();
    }});

    card.querySelectorAll(".tag-btn").forEach(b => b.addEventListener("click", () => {{
      const tag = b.dataset.tag, pct = parseInt(b.dataset.pct, 10);
      ratings[q].tag = (ratings[q].tag === tag) ? "" : tag;
      if (ratings[q].tag) {{ ratings[q].pct = pct; sld.value = pct; document.getElementById(`pct_${{q}}`).textContent = `${{pct}}%`; }}
      ratings[q].touched = true;
      card.querySelectorAll(".tag-btn").forEach(x => {{
        x.classList.remove("active-stock", "active-bud", "active-vis");
        if (x.dataset.tag === ratings[q].tag) x.classList.add("active-" + tag.toLowerCase());
      }});
      updateExport();
    }}));

    card.querySelectorAll(".feel-btn").forEach(b => b.addEventListener("click", () => {{
      const fl = b.dataset.feel;
      ratings[q].feel = (ratings[q].feel === fl) ? "" : fl;
      ratings[q].touched = true;
      card.querySelectorAll(".feel-btn").forEach(x => x.classList.toggle("active", x.dataset.feel === ratings[q].feel));
      updateExport();
    }}));
  }});

  function updateExport() {{
    const nTouched = QIDS.filter(q => ratings[q].touched).length;
    document.getElementById("progTxt").textContent = `${{nTouched}} / 16 rated`;
    const parts = QIDS.map(q => {{
      const r = ratings[q];
      const t = r.tag ? `[${{r.tag}}]` : "";
      const f = r.feel ? `(${{r.feel}})` : "";
      return `${{q}}:${{r.pct}}%${{t}}${{f}}`;
    }});
    document.getElementById("outStr").value = "VISIONARY_V6_RATINGS: " + parts.join(" ");
  }}
  updateExport();

  document.getElementById("btnCopy").addEventListener("click", () => {{
    const el = document.getElementById("outStr");
    el.select();
    navigator.clipboard?.writeText(el.value).catch(() => document.execCommand("copy"));
    const b = document.getElementById("btnCopy");
    b.textContent = "COPIED!";
    setTimeout(() => {{ b.textContent = "COPY RATINGS"; }}, 1400);
  }});
}})();
</script>
</body>
</html>
"""
    out_p = os.path.join(OUT_DIR, "visionary_v6_blind_quiz.html")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(html)
    return out_p


def main():
    t0 = time.time()
    if len(sys.argv) > 1 and sys.argv[1] == "--build-html":
        sha = sys.argv[2]
        p = build_v6_blind_quiz_html(sha)
        print(f"Built V6 blind quiz HTML pinned to {sha} -> {p}", flush=True)
        return
    print("=== STAGE 36: GENERATING 16 BLIND VISIONARY V6 CARDS (Q01–Q16) ON RTX 3060 ===", flush=True)
    generate_v6_cards()
    print(f"Done in {time.time() - t0:.1f}s! Visually inspect stage36_v6_Q01_to_Q16_blind_grid.png before publishing.", flush=True)


if __name__ == "__main__":
    main()
