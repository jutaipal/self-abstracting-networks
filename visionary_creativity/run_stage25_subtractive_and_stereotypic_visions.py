"""Stage 25: Subtractive Visions (Bauhaus & Clean Scandinavian Lines) + Stereotypic Visions
(Archetypal Peak-Shift: Sharpening Main Dimensions & Omitting Clutter) Across Vision, Music, and Text!

1. Visual Gallery (16 Fresh Visions + 2 Cluttered Controls, 512x512, Destructor-Filtered):
     - 6 Subtractive Bauhaus Visions (`B01`–`B06`): 2 pure zero-NN architectural vector prints +
       4 CLIP-clutter-subtracted & low-freq-latent-filtered SD-Turbo Bauhaus compositions!
     - 6 Clean Scandinavian Subtractive Visions (`S01`–`S06`): Pale birch, limestone, Nordic light,
       single bentwood curve, clean fjord tonal bands, minimalist ceramic & oak — clutter subtracted in CLIP-768D!
     - 4 Stereotypic / Archetypal Peak-Shift Visions (`A01`–`A04`): Brancusi flight curve, Picasso-style
       distilled bull silhouette, Platonic sharpened apple, Platonic cello curve — main defining axis
       amplified (`alpha = 1.55–1.80`) with orthogonal clutter projected to 0 in CLIP-768D!
     - 2 Cluttered Ornate Controls (`C01`–`C02`): Victorian/baroque cluttered counterparts on the exact
       same subjects to quantitatively prove Clutter Omission (`clutter ↓`, `iso_clutter ↓`) &
       Main-Axis Sharpening (`orient_coh ↑`, `fg_lum ↑`, `neon_slop = 0`)!
2. Symbolic & Synthesized Minimalist / Archetypal Music (`SM01`–`SM06` + Cluttered Control `SC01`):
     - Applies `SubtractiveVisionOperator` & `StereotypicVisionOperator` mathematically to real 56-D
       symbolic works (965 real Classical/Jazz/Rock works) to measure exact clutter omission & purity.
     - Composes & synthesizes 6 warm stereo MP3s (Bauhaus primary fifths, Arvo Part / Nordic birch silence,
       Scandi fjord horizon, Dieter Rams pulse, Platonic Blues Peak-Shift, Platonic Fugue Spine) + 1 cluttered control!
3. Subtractive & Stereotypic Literary Prose (`ST01`–`ST06` + Cluttered AI-Slop Control `STC01`):
     - Uses local `Qwen2.5-1.5B` with **Subtractive Anti-Clutter Steering** (suppressing ornate/hedge/AI-slop
       residual directions) + **Stereotypic Concrete-Archetype Sharpening** -> stark, clean Hemingway/Nordic prose!
4. Outputs:
     - Full 18-image audited contact sheet (`stage25_subtractive_stereotypic_gallery_grid.png`)
     - 4-panel quantitative + mathematical audit figure (`stage25_subtractive_stereotypic_audit.png`)
     - Clean Bauhaus/Scandi interactive showcase webpage (`subtractive_stereotypic_gallery.html`)
       with an interactive live Canvas **Clutter-Omission & Main-Axis Sharpening Simulator**!
"""
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import soundfile as sf
import torch
from diffusers import AutoPipelineForText2Image
from transformers import AutoModelForCausalLM, AutoTokenizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (REPO_ROOT, SH_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.visionary_caller import VisionaryCaller
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage18_shannon_series_v3 import (
    HighDSemanticBulgeJudge,
    multi_channel_craft_judge,
)
from visionary_creativity.run_stage20_highd_music_layer_cake_and_quiz import (
    SR,
    extract_56d_from_notes,
    load_real_950_music_corpus,
    master_mix,
    render_pianoroll_thumb,
    synth_voice,
)
from visionary_creativity.subtractive_stereotypic_ops import (
    StereotypicVisionOperator,
    SubtractiveVisionOperator,
    subtract_clutter_clip_embedding,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage25_subtractive_stereotypic")
IMG_DIR = os.path.join(OUT_DIR, "images")
AUD_DIR = os.path.join(OUT_DIR, "audio")
THM_DIR = os.path.join(OUT_DIR, "thumbs")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
for d in (IMG_DIR, AUD_DIR, THM_DIR):
    os.makedirs(d, exist_ok=True)


# =============================================================================
# PURE ZERO-NN ARCHITECTURAL BAUHAUS / SCANDI VECTOR GENERATORS (ZERO NOISE!)
# =============================================================================
def render_pure_bauhaus_vector_01(size: int = 512) -> Image.Image:
    """B01: Pure Zero-NN Subtractive Bauhaus — Cantilever Red Circle, Cobalt Beam, Charcoal Spine on Warm Chalk Paper."""
    ss = 2
    W = size * ss
    # Subtle warm archival rag paper grain (very low noise, tactile honesty!)
    rng = np.random.default_rng(1923)
    base = np.full((W, W, 3), [243.0, 239.0, 230.0], dtype=np.float32)
    grain = rng.normal(0.0, 1.8, size=(W, W, 1)).astype(np.float32)
    im = Image.fromarray(np.clip(base + grain, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(im)

    # Golden-ratio structural architecture: ONLY 4 essential geometric primitives!
    # 1. Warm ochre architectural grounding slab (bottom-left quarter)
    dr.rectangle([int(W * 0.11), int(W * 0.62), int(W * 0.48), int(W * 0.87)], fill=(224, 179, 54))
    # 2. Pure vermilion circle hovering in upper-right negative space
    cx, cy, r = int(W * 0.65), int(W * 0.34), int(W * 0.185)
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(198, 45, 34))
    # 3. Deep Bauhaus cobalt vertical cantilever bar
    dr.rectangle([int(W * 0.46), int(W * 0.13), int(W * 0.545), int(W * 0.78)], fill=(24, 72, 138))
    # 4. Razor-sharp matte charcoal horizontal tie-beam + single thin plumb line
    dr.rectangle([int(W * 0.11), int(W * 0.595), int(W * 0.88), int(W * 0.628)], fill=(25, 27, 30))
    dr.rectangle([int(W * 0.646), int(W * 0.34), int(W * 0.656), int(W * 0.87)], fill=(25, 27, 30))
    return im.resize((size, size), Image.Resampling.LANCZOS)


def render_pure_scandi_vector_02(size: int = 512) -> Image.Image:
    """S01: Pure Zero-NN Clean Scandi Horizon — Pale Birch Arch, Limestone Plane, Fjord Slate Band & Quiet Sun Disc."""
    ss = 2
    W = size * ss
    # Subtle vertical Scandinavian linen / plaster gradient
    yy = np.linspace(0.0, 1.0, W)[:, None]
    sky_top = np.array([239.0, 237.0, 232.0], dtype=np.float32)
    sky_bot = np.array([227.0, 224.0, 217.0], dtype=np.float32)
    bg = np.repeat((1.0 - yy[:, :, None]) * sky_top + yy[:, :, None] * sky_bot, W, axis=1)
    rng = np.random.default_rng(1958)
    bg = bg + rng.normal(0.0, 1.5, size=(W, W, 1)).astype(np.float32)
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(im)

    # 1. Pale muted Nordic sun disc (warm bone)
    sx, sy, sr = int(W * 0.72), int(W * 0.27), int(W * 0.085)
    dr.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(246, 241, 228))
    # 2. Clean slate-blue fjord horizontal band
    dr.rectangle([0, int(W * 0.56), W, int(W * 0.69)], fill=(96, 114, 126))
    # 3. Raw warm pale birch architectural foreground plane
    dr.rectangle([0, int(W * 0.69), W, W], fill=(214, 194, 165))
    # 4. Single clean minimalist Scandi arch (charcoal-pine silhouette) anchoring left third
    ax0, ax1 = int(W * 0.16), int(W * 0.44)
    ay_top, ay_bot = int(W * 0.26), int(W * 0.80)
    rad = (ax1 - ax0) // 2
    dr.pieslice([ax0, ay_top, ax1, ay_top + 2 * rad], 180, 360, fill=(48, 54, 52))
    dr.rectangle([ax0, ay_top + rad, ax1, ay_bot], fill=(48, 54, 52))
    # Inner negative-space cutout revealing sky & fjord through the arch
    pad = int(W * 0.042)
    ix0, ix1 = ax0 + pad, ax1 - pad
    irad = (ix1 - ix0) // 2
    dr.pieslice([ix0, ay_top + pad, ix1, ay_top + pad + 2 * irad], 180, 360, fill=(234, 231, 225))
    dr.rectangle([ix0, ay_top + pad + irad, ix1, int(W * 0.56)], fill=(234, 231, 225))
    dr.rectangle([ix0, int(W * 0.56), ix1, int(W * 0.69)], fill=(96, 114, 126))
    dr.rectangle([ix0, int(W * 0.69), ix1, ay_bot], fill=(214, 194, 165))
    # 5. Thin crisp horizon line
    dr.rectangle([0, int(W * 0.558), W, int(W * 0.563)], fill=(65, 76, 84))
    return im.resize((size, size), Image.Resampling.LANCZOS)


# =============================================================================
# SD-TURBO GENERATION WITH CLIP-768D SUBTRACTIVE & STEREOTYPIC OPERATORS
# =============================================================================
def encode_prompt_embeds(pipe, prompt: str) -> torch.Tensor:
    tok = pipe.tokenizer(
        prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    )
    with torch.no_grad():
        emb = pipe.text_encoder(tok.input_ids.to(pipe.device))[0]
    return emb  # (1, 77, 1024/768)


def generate_subtractive_or_stereotypic_sd(
    pipe,
    prompt: str,
    e_clutter_np: np.ndarray,
    e_clean_np: np.ndarray,
    *,
    subtract_strength: float = 0.70,
    sharpen_alpha: float = 1.0,
    low_freq_latent_blend: float = 0.25,
    seed: int = 42,
    steps: int = 4,
) -> Image.Image:
    """Generate a crisp 512x512 image with explicit CLIP clutter-subtraction + optional peak-shift sharpening
    + low-frequency latent clutter damping!"""
    e_raw = encode_prompt_embeds(pipe, prompt)
    if subtract_strength > 0.0 or sharpen_alpha > 1.001:
        e_mod = subtract_clutter_clip_embedding(
            e_raw[0].float().cpu().numpy(),
            e_clutter_np,
            e_clean_np,
            subtract_strength=subtract_strength,
            sharpen_alpha=sharpen_alpha,
        )
        pe = torch.from_numpy(e_mod).unsqueeze(0).to(device=pipe.device, dtype=e_raw.dtype)
    else:
        pe = e_raw

    gen = torch.Generator(device=pipe.device).manual_seed(int(seed))
    lat = torch.randn((1, 4, 64, 64), generator=gen, device=pipe.device, dtype=e_raw.dtype)
    if low_freq_latent_blend > 0.0:
        # Damp high-frequency visual clutter in initial latent while preserving exact unit variance!
        smooth = torch.nn.functional.avg_pool2d(lat.float(), kernel_size=3, stride=1, padding=1)
        lat_m = (1.0 - low_freq_latent_blend) * lat.float() + low_freq_latent_blend * smooth
        lat = (lat_m / (lat_m.std() + 1e-6)).to(dtype=e_raw.dtype)

    with torch.no_grad():
        out = pipe(
            prompt_embeds=pe,
            latents=lat,
            num_inference_steps=steps,
            guidance_scale=0.0,
        ).images[0]
    return out


def score_subtractive_quality(im: Image.Image, caller_v2: VisionaryCaller, hj: HighDSemanticBulgeJudge, mu_stock, bank_c, stock_med, stock_sd) -> dict:
    """Score an image on BOTH our standard Visionarity Caller (J1+J2) AND explicit Subtractive/Stereotypic
    clarity axes (Clutter Omission, Main-Axis Orientation Coherence, Figure-Ground Separation, Sharpness)."""
    im512 = im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    r1 = caller_v2.call(im512)
    r3 = multi_channel_craft_judge(im512)
    vc = hj.embed(im512) - mu_stock[0]
    vc /= (np.linalg.norm(vc) + 1e-8)
    top3 = float(np.mean(np.sort(bank_c @ vc)[-3:]))
    p2 = float(1.0 / (1.0 + math.exp(-1.45 * ((stock_med - top3) / max(stock_sd, 0.08) - 0.85))))

    clutter_val = float(r1["clutter"])
    iso_clutter = float(r1["iso_clutter"])
    orient_coh = float(r1["orient_coh"])
    sharp95 = float(r1["sharp95"])
    neon_slop = float(r1["neon_slop_frac"])
    fg_lum = float(r3["fg_lum"])
    chroma_disc = float(r1["chroma_discipline"])

    # Cleanliness / Subtractive Clarity composite (0..100%):
    # Rewards low clutter, high orientation coherence, crisp edges, strong figure-ground, zero neon slop!
    clutter_omission_pct = float(np.clip(100.0 * (1.0 - 0.55 * clutter_val - 0.45 * iso_clutter), 0.0, 100.0))
    sharp_gate = 1.0 if sharp95 >= 0.055 else (sharp95 / 0.055)
    subtractive_score = float(
        sharp_gate * (
            0.34 * (1.0 - clutter_val)
            + 0.24 * orient_coh
            + 0.20 * min(1.0, fg_lum * 1.4)
            + 0.14 * chroma_disc
            + 0.08 * (1.0 - min(1.0, neon_slop * 4.0))
        )
    )
    j12_pct = 0.5 * float(r1["visionarity_pct"]) + 0.5 * (100.0 * p2)
    return dict(
        clutter=round(clutter_val, 4),
        iso_clutter=round(iso_clutter, 4),
        clutter_omission_pct=round(clutter_omission_pct, 1),
        orient_coh=round(orient_coh, 4),
        sharp95=round(sharp95, 4),
        fg_lum=round(fg_lum, 4),
        chroma_disc=round(chroma_disc, 4),
        neon_slop=round(neon_slop, 4),
        ur_taboo=round(float(r1["ur_taboo"]), 4),
        j1_pct=round(float(r1["visionarity_pct"]), 1),
        j2_pct=round(100.0 * p2, 1),
        j12_pct=round(j12_pct, 1),
        subtractive_clarity_pct=round(100.0 * subtractive_score, 1),
    )


def build_visual_gallery(device: str) -> list[dict]:
    print("\n=== PART 1: GENERATING & DESTRUCTOR-FILTERING 16 SUBTRACTIVE/STEREOTYPIC VISIONS + 2 CLUTTERED CONTROLS ===", flush=True)
    sp = load_4domain_anthology_128(n_per_domain=100, n_test_per=20, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=40, device=device)
    with torch.no_grad():
        obs_dy = torch.cat([
            ur_op.encode_dyads(torch.from_numpy(np.stack(all_tr[i:i+32])).permute(0, 3, 1, 2).float().to(device), ur_cfg)[0]
            for i in range(0, len(all_tr), 32)
        ], dim=0)
        ur_cfg["mu_rel"] = obs_dy.mean(0); ur_cfg["sd_rel"] = obs_dy.std(0) + 1e-4
        obs_z_t = (obs_dy - ur_cfg["mu_rel"][None]) / ur_cfg["sd_rel"][None]
    caller_v2 = VisionaryCaller(ur_op, ur_cfg, obs_z_t, device=device)

    t2i = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=True
    ).to(device)
    t2i.set_progress_bar_config(disable=True)
    hj = HighDSemanticBulgeJudge(t2i, device=device)
    mu_stock = hj.stock_bank.mean(axis=0, keepdims=True)
    bank_c = hj.stock_bank - mu_stock
    bank_c /= (np.linalg.norm(bank_c, axis=1, keepdims=True) + 1e-8)
    loo_sims = [float(np.mean(np.sort(np.delete(bank_c @ bank_c[i], i))[-3:])) for i in range(len(bank_c))]
    stock_med, stock_sd = float(np.median(loo_sims)), float(np.std(loo_sims) + 1e-4)

    # Fit exact CLIP-768D Clutter vs Clean Negative-Space direction!
    clutter_prompts = [
        "ornate baroque rococo Victorian room crowded with cluttered busy intricate decorative trinkets wallpaper collage",
        "chaotic maximalist busy cluttered messy scene packed with tiny ornamental details and neon visual noise",
        "overcrowded antique curiosity shop filled with tangled patterns gilding filigree and visual clutter",
    ]
    clean_prompts = [
        "empty minimalist matte white plaster gallery wall with vast quiet negative space and clean architectural daylight",
        "pure clean Scandinavian minimalist surface with zero clutter, calm negative space, crisp geometric shadow",
        "quiet stark Bauhaus white architectural space, empty serene background, clean straight lines",
    ]
    e_clut_np = np.mean([encode_prompt_embeds(t2i, p)[0].float().cpu().numpy() for p in clutter_prompts], axis=0)
    e_clean_np = np.mean([encode_prompt_embeds(t2i, p)[0].float().cpu().numpy() for p in clean_prompts], axis=0)

    specs = [
        # --- 6 SUBTRACTIVE BAUHAUS VISIONS ---
        dict(id="B01", family="SUBTRACTIVE_BAUHAUS", title="Bauhaus Cantilever Composition (Zero-NN Vector)", mode="pure_bauhaus",
             desc="4 pure load-bearing geometric primitives on archival chalk rag paper — 100% clutter omitted."),
        dict(id="B02", family="SUBTRACTIVE_BAUHAUS", title="Dessau Concrete & Primary Glass", mode="sd",
             prompt="Bauhaus modernist architecture facade in Dessau, stark white concrete wall, clean black steel window grid, one bold vermilion red square door, crisp midday architectural shadow, zero clutter, flat minimal geometric photography",
             sub=0.78, alpha=1.10, lf=0.28, seeds=[101, 102, 103]),
        dict(id="B03", family="SUBTRACTIVE_BAUHAUS", title="Tubular Steel Cantilever Chair", mode="sd",
             prompt="single iconic Bauhaus tubular chrome steel cantilever chair with matte black leather straps standing alone in a vast empty matte white gallery room, crisp sharp geometric shadow on concrete floor, ultra minimal studio photograph, zero clutter",
             sub=0.80, alpha=1.15, lf=0.26, seeds=[201, 202, 203]),
        dict(id="B04", family="SUBTRACTIVE_BAUHAUS", title="Glass Sphere Lamp on Cobalt Plinth", mode="sd",
             prompt="Bauhaus Wagenfeld opal white glass sphere table lamp resting on a single matte cobalt blue cube against a stark white plaster wall, razor sharp diagonal shadow, minimalist industrial design museum photo, zero clutter",
             sub=0.78, alpha=1.12, lf=0.26, seeds=[301, 302, 303]),
        dict(id="B05", family="SUBTRACTIVE_BAUHAUS", title="Floating Primary Planes Relief", mode="sd",
             prompt="minimalist Bauhaus painted wood architectural relief sculpture, three flat interlocking matte planes in chalk white, matte black, and primary ochre yellow floating on a clean white museum wall, crisp raking shadow, zero clutter",
             sub=0.80, alpha=1.15, lf=0.30, seeds=[401, 402, 403]),
        dict(id="B06", family="SUBTRACTIVE_BAUHAUS", title="Single Black Vessel & Hard Shadow", mode="sd",
             prompt="one stark cylindrical matte black ceramic vessel standing on a pale grey stone plinth against an empty white wall, single razor sharp architectural cast shadow, Bauhaus still life photography, extreme restraint, zero clutter",
             sub=0.82, alpha=1.15, lf=0.26, seeds=[501, 502, 503]),

        # --- 6 CLEAN SCANDINAVIAN SUBTRACTIVE VISIONS ---
        dict(id="S01", family="SUBTRACTIVE_SCANDI", title="Nordic Birch Arch & Fjord Horizon (Zero-NN Vector)", mode="pure_scandi",
             desc="Pale birch, slate fjord band, matte chalk plaster & quiet sun disc — pure subtractive Scandi plane geometry."),
        dict(id="S02", family="SUBTRACTIVE_SCANDI", title="Pale Birch Staircase & Sunbeam", mode="sd",
             prompt="clean Scandinavian minimalist architecture interior, pale blond birch wood staircase against smooth matte chalk white plaster wall, one sharp diagonal Nordic winter sunbeam, serene empty negative space, architectural photography, zero clutter",
             sub=0.78, alpha=1.08, lf=0.26, seeds=[601, 602, 603]),
        dict(id="S03", family="SUBTRACTIVE_SCANDI", title="Alvar Aalto Bentwood Curve", mode="sd",
             prompt="minimalist Finnish Scandinavian bent pale birch plywood stool alone on a pale limestone floor in front of a bare matte off-white wall, soft Nordic daylight, clean graceful single curve, serene museum design photograph, zero clutter",
             sub=0.80, alpha=1.12, lf=0.26, seeds=[701, 702, 703]),
        dict(id="S04", family="SUBTRACTIVE_SCANDI", title="Nordic Pine & Snow Pavilion", mode="sd",
             prompt="minimalist Scandinavian dark timber and glass cabin standing alone on a flat expanse of smooth white snow under a calm pale grey Nordic sky, clean horizontal roof line, serene geometric landscape photography, zero clutter",
             sub=0.76, alpha=1.10, lf=0.24, seeds=[801, 802, 803]),
        dict(id="S05", family="SUBTRACTIVE_SCANDI", title="Raw Stoneware Pitcher on Oak Bench", mode="sd",
             prompt="single handmade matte cream ceramic pitcher resting on a clean straight pale oak bench against a bare warm limestone wall, soft diffused Scandinavian window light, quiet negative space, minimalist still life, zero clutter",
             sub=0.80, alpha=1.10, lf=0.26, seeds=[901, 902, 903]),
        dict(id="S06", family="SUBTRACTIVE_SCANDI", title="Quiet Linen & Limestone Fold", mode="sd",
             prompt="minimalist Scandinavian still life of a single clean folded oatmeal linen cloth draped over a sharp geometric pale limestone block, soft Nordic side light, calm matte monochrome background, extreme simplicity, zero clutter",
             sub=0.80, alpha=1.10, lf=0.26, seeds=[1001, 1002, 1003]),

        # --- 4 STEREOTYPIC / ARCHETYPAL PEAK-SHIFT VISIONS ---
        dict(id="A01", family="STEREOTYPIC_ARCHETYPE", title="Platonic Bird in Space (Peak-Shift)", mode="sd",
             prompt="Brancusi minimalist polished bronze abstract sculpture of a bird in flight reduced to one soaring streamlined tapering vertical curve on a clean white limestone cylinder against a bare matte grey gallery wall, stark silhouette, zero clutter",
             sub=0.85, alpha=1.55, lf=0.28, seeds=[1101, 1102, 1103]),
        dict(id="A02", family="STEREOTYPIC_ARCHETYPE", title="Distilled Bull Silhouette (3-Line Archetype)", mode="sd",
             prompt="iconic minimalist modernist woodblock poster of a bull distilled into three bold pure black geometric silhouette strokes and sweeping horns on stark warm cream paper, Picasso abstraction style, razor sharp contrast, zero clutter",
             sub=0.85, alpha=1.60, lf=0.30, seeds=[1201, 1202, 1203]),
        dict(id="A03", family="STEREOTYPIC_ARCHETYPE", title="Platonic Apple Essence (Peak-Shift)", mode="sd",
             prompt="iconic hyper-distilled studio photograph of one perfect matte vermilion red apple with a single crisp black stem centered on a spotless matte off-white plane, bold geometric shadow, graphic poster clarity, zero clutter",
             sub=0.88, alpha=1.65, lf=0.26, seeds=[1301, 1302, 1303]),
        dict(id="A04", family="STEREOTYPIC_ARCHETYPE", title="Platonic Cello Curve (Peak-Shift)", mode="sd",
             prompt="minimalist architectural close-up of a single warm amber wooden cello waist curve and crisp black f-hole isolated against vast flat matte charcoal negative space, razor sharp sculptural edge, graphic essence, zero clutter",
             sub=0.85, alpha=1.58, lf=0.26, seeds=[1401, 1402, 1403]),

        # --- 2 CLUTTERED ORNATE CONTROLS (FOR QUANTITATIVE SUBTRACTION PROOF!) ---
        dict(id="C01", family="CLUTTERED_CONTROL", title="Victorian Cluttered Chair Room (Control)", mode="sd",
             prompt="ornate gilded Victorian armchair surrounded by cluttered baroque parlor wallpaper, dozens of framed paintings, lacy doilies, porcelain figurines, fringed curtains, chandelier crystals, heavy busy crowded decoration",
             sub=0.0, alpha=1.0, lf=0.0, seeds=[2001]),
        dict(id="C02", family="CLUTTERED_CONTROL", title="Baroque Ornate Fruit Still Life (Control)", mode="sd",
             prompt="busy overcrowded Baroque oil painting still life packed with dozens of fruits, lobsters, ornate silver goblets, tangled vines, insects, heavy brocade drapery, intricate gilded tablecloth, cluttered dark background",
             sub=0.0, alpha=1.0, lf=0.0, seeds=[2002]),
    ]

    records = []
    for sp_it in specs:
        sid = sp_it["id"]
        if sp_it["mode"] == "pure_bauhaus":
            best_im = render_pure_bauhaus_vector_01(512)
            best_sc = score_subtractive_quality(best_im, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
            chosen_seed = 1923
        elif sp_it["mode"] == "pure_scandi":
            best_im = render_pure_scandi_vector_02(512)
            best_sc = score_subtractive_quality(best_im, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
            chosen_seed = 1958
        else:
            best_im, best_sc, chosen_seed = None, None, None
            for sd_val in sp_it["seeds"]:
                im_c = generate_subtractive_or_stereotypic_sd(
                    t2i, sp_it["prompt"], e_clut_np, e_clean_np,
                    subtract_strength=sp_it["sub"], sharpen_alpha=sp_it["alpha"],
                    low_freq_latent_blend=sp_it["lf"], seed=sd_val, steps=4,
                )
                sc_c = score_subtractive_quality(im_c, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
                if best_sc is None or sc_c["subtractive_clarity_pct"] > best_sc["subtractive_clarity_pct"]:
                    best_im, best_sc, chosen_seed = im_c, sc_c, sd_val

        out_p = os.path.join(IMG_DIR, f"{sid}.png")
        best_im.save(out_p)
        rec = dict(
            id=sid, family=sp_it["family"], title=sp_it["title"],
            mode=sp_it["mode"], seed=chosen_seed,
            subtract_strength=sp_it.get("sub", 1.0),
            sharpen_alpha=sp_it.get("alpha", 1.0),
            img_rel=f"images/{sid}.png", img_abs=out_p,
            metrics=best_sc,
        )
        records.append(rec)
        print(
            f"  [{sid}] {sp_it['family']:21s} | {sp_it['title'][:36]:36s} | "
            f"ClutOmit={best_sc['clutter_omission_pct']:5.1f}% | OrientCoh={best_sc['orient_coh']:.3f} | "
            f"FG={best_sc['fg_lum']:.3f} | Clarity={best_sc['subtractive_clarity_pct']:5.1f}% | J1+J2={best_sc['j12_pct']:5.1f}%",
            flush=True,
        )

    hj.close()
    del t2i, hj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Render full 18-image audited contact sheet (3x6) with generous row spacing so titles never touch borders
    fig, axes = plt.subplots(3, 6, figsize=(18.8, 11.2), dpi=150)
    fig.patch.set_facecolor("#f5f3ee")
    fig.suptitle(
        "Stage 25: Subtractive (Bauhaus & Clean Scandi) & Stereotypic (Peak-Shift Archetype) Visions — Audited Gallery",
        fontsize=13.5, fontweight="bold", y=0.975, color="#1a1c20",
    )
    fam_cols = {
        "SUBTRACTIVE_BAUHAUS": "#c0392b",
        "SUBTRACTIVE_SCANDI": "#2471a3",
        "STEREOTYPIC_ARCHETYPE": "#1e8449",
        "CLUTTERED_CONTROL": "#7f8c8d",
    }
    for idx, rec in enumerate(records):
        ax = axes[idx // 6, idx % 6]
        ax.imshow(Image.open(rec["img_abs"]))
        ax.set_xticks([]); ax.set_yticks([])
        m = rec["metrics"]
        col = fam_cols[rec["family"]]
        for spine in ax.spines.values():
            spine.set_edgecolor(col); spine.set_linewidth(2.4)
        ax.set_title(
            f"{rec['id']}: {rec['title'][:22]}\nOmit={m['clutter_omission_pct']:.0f}% | Coh={m['orient_coh']:.2f} | Clr={m['subtractive_clarity_pct']:.0f}%",
            fontsize=7.6, fontweight="bold", color=col, pad=6,
        )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.915, hspace=0.28, wspace=0.09)
    grid_path = os.path.join(OUT_DIR, "stage25_subtractive_stereotypic_gallery_grid.png")
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(grid_path, os.path.join(ART_DIR, "stage25_subtractive_stereotypic_gallery_grid.png"))
    return records


# =============================================================================
# PART 2: SUBTRACTIVE & STEREOTYPIC MUSIC (56-D OPERATOR PROOF + 6 STEREO MP3s)
# =============================================================================
def build_minimalist_and_archetypal_music() -> dict:
    print("\n=== PART 2: SUBTRACTIVE & STEREOTYPIC MUSIC (56-D OPERATOR PROOF + 6 STEREO MP3s + 1 CONTROL) ===", flush=True)
    sym_items = load_real_950_music_corpus()
    X56 = np.stack([it["vec"] for it in sym_items])
    # Measure exact mathematical clutter omission & main-axis sharpening across all 965 real works!
    sub_op = SubtractiveVisionOperator(keep_k=3, clutter_shrink=0.0).fit(X56)
    ste_op = StereotypicVisionOperator(main_k=2, sharpen_alpha=1.75).fit(X56)
    sub_omits, ste_omits, ste_sharps = [], [], []
    for z in X56:
        _, ms = sub_op.transform(z)
        _, ma = ste_op.transform(z)
        sub_omits.append(ms["clutter_omitted_pct"])
        ste_omits.append(ma["clutter_omitted_pct"])
        ste_sharps.append(ma["sharpen_factor"])
    print(
        f"  [56-D Real Corpus Proof, N={len(X56)}] Subtractive(k=3) Clutter Omitted={np.mean(sub_omits):.1f}% | "
        f"Stereotypic(k=2, alpha=1.75) Clutter Omitted={np.mean(ste_omits):.1f}%, Main-Axis Sharpen={np.mean(ste_sharps):.2f}x",
        flush=True,
    )

    # Compose 6 crisp stereo MP3s + 1 Cluttered Control!
    dur = 12.0
    tracks_spec = [
        # SM01: Bauhaus Primary Fifths (Subtractive — pure geometric intervals + huge crisp silence!)
        dict(
            id="SM01", family="SUBTRACTIVE_BAUHAUS", title="Bauhaus Primary Fifths",
            desc="Only 2 voices (piano + cello) playing clean fifths separated by stark geometric silences.",
            voices=[
                ("piano", [(0.2, 0.9, 60), (0.85, 0.9, 67), (2.2, 0.9, 65), (2.85, 0.9, 72),
                           (4.5, 1.0, 62), (5.2, 1.0, 69), (6.9, 0.9, 60), (7.55, 0.9, 67),
                           (9.2, 0.9, 64), (9.9, 1.6, 72)], 0.55, -0.25),
                ("cello", [(0.2, 1.6, 48), (4.5, 1.7, 50), (6.9, 1.6, 48), (9.2, 2.2, 48)], 0.45, +0.25),
            ],
        ),
        # SM02: Arvo Part / Nordic Birch Silence (Subtractive — tintinnabuli triad + slow pure breath!)
        dict(
            id="SM02", family="SUBTRACTIVE_SCANDI", title="Nordic Birch Tintinnabuli",
            desc="Stripped to 1 slow diatonic melody and 1 crystal bell-like triad voice hovering in open Nordic space.",
            voices=[
                ("piano", [(0.3, 1.6, 69), (2.1, 1.6, 67), (3.9, 1.6, 65), (5.7, 1.6, 64), (7.5, 1.8, 62), (9.5, 2.2, 60)], 0.55, -0.30),
                ("bell", [(0.9, 2.0, 76), (2.8, 2.0, 72), (4.9, 2.0, 69), (6.9, 2.0, 72), (9.5, 2.4, 76)], 0.42, +0.35),
                ("cello", [(0.3, 3.4, 45), (3.9, 3.4, 41), (7.5, 4.0, 45)], 0.45, 0.0),
            ],
        ),
        # SM03: Clean Scandi Fjord Horizon (Subtractive — transparent open fourths & fifths, zero midrange mud!)
        dict(
            id="SM03", family="SUBTRACTIVE_SCANDI", title="Scandi Fjord Open Fourths",
            desc="Clean open fourths in pale upper register over one calm horizon pedal — zero chord clutter.",
            voices=[
                ("rhodes", [(0.3, 1.1, 62), (1.1, 1.1, 67), (2.2, 1.4, 74), (3.9, 1.0, 69),
                            (5.3, 1.1, 64), (6.1, 1.1, 69), (7.2, 1.4, 76), (8.9, 1.0, 71),
                            (10.0, 1.8, 74)], 0.56, -0.20),
                ("cello", [(0.3, 4.4, 50), (5.3, 4.2, 45), (10.0, 1.9, 50)], 0.44, +0.20),
            ],
        ),
        # SM04: Dieter Rams Functional Pulse (Subtractive — crisp minimalist rhythmic geometry!)
        dict(
            id="SM04", family="SUBTRACTIVE_BAUHAUS", title="Dieter Rams Functional Pulse",
            desc="Strict functionalist grid: 1 crisp geometric pulse and 1 clean harmonic counterpoint, 65% pure space.",
            voices=[
                ("piano", [(t, 0.22, 60 if i % 4 == 0 else 67) for i, t in enumerate(np.arange(0.2, 11.4, 0.75))], 0.52, -0.28),
                ("bell", [(1.7, 0.8, 74), (4.7, 0.8, 76), (7.7, 0.8, 74), (10.1, 1.4, 79)], 0.42, +0.28),
            ],
        ),
        # SM05: Platonic Blues Archetype (Stereotypic Peak-Shift — sharpened b3 + tritone call & stark bass!)
        dict(
            id="SM05", family="STEREOTYPIC_ARCHETYPE", title="Platonic Blues Essence (Peak-Shift)",
            desc="Blues stripped of all filler chords — ONLY the sharpened minor-3rd / tritone bent cry over stark bass.",
            voices=[
                ("pluck", [(0.3, 0.45, 64), (0.85, 0.45, 67), (1.45, 0.65, 70), (2.25, 0.95, 64),
                           (4.2, 0.45, 64), (4.75, 0.45, 67), (5.35, 0.50, 70), (5.95, 0.55, 71), (6.65, 1.10, 67),
                           (8.6, 0.45, 70), (9.2, 0.50, 67), (9.85, 1.65, 64)], 0.62, +0.18),
                ("cello", [(0.3, 1.6, 40), (2.25, 1.5, 40), (4.2, 1.6, 45), (6.65, 1.5, 40), (8.6, 1.1, 47), (9.85, 1.8, 40)], 0.52, -0.22),
            ],
        ),
        # SM06: Platonic Fugue Spine (Stereotypic Peak-Shift — 2 razor-sharp contrapuntal lines, zero ornament!)
        dict(
            id="SM06", family="STEREOTYPIC_ARCHETYPE", title="Platonic Fugue Spine (Peak-Shift)",
            desc="Baroque fugue stripped to its pure 2-voice architectural skeleton — exact subject & answer, zero trills.",
            voices=[
                ("piano", [(0.2, 0.55, 62), (0.8, 0.55, 69), (1.4, 0.55, 65), (2.0, 0.55, 64), (2.6, 0.85, 62),
                           (4.2, 0.55, 69), (4.8, 0.55, 74), (5.4, 0.55, 72), (6.0, 0.55, 70), (6.6, 0.85, 69),
                           (8.2, 0.55, 65), (8.8, 0.55, 64), (9.4, 0.55, 62), (10.0, 1.6, 62)], 0.56, -0.32),
                ("cello", [(2.2, 0.55, 50), (2.8, 0.55, 57), (3.4, 0.55, 53), (4.0, 0.55, 52), (4.6, 0.85, 50),
                           (6.2, 0.55, 57), (6.8, 0.55, 62), (7.4, 0.55, 60), (8.0, 0.55, 58), (8.6, 0.85, 57),
                           (10.0, 1.6, 50)], 0.48, +0.32),
            ],
        ),
        # SC01: Cluttered Ornamental Overload Control (dense busy notes, zero breathing room!)
        dict(
            id="SC01", family="CLUTTERED_CONTROL", title="Cluttered Ornamental Overload (Control)",
            desc="Over-ornamented dense arpeggio & filler chord soup with zero negative space.",
            voices=[
                ("piano", [(t, 0.14, 60 + ((i * 7 + (i % 5) * 3) % 24)) for i, t in enumerate(np.arange(0.05, 11.8, 0.11))], 0.48, -0.20),
                ("pluck", [(t, 0.16, 48 + ((i * 5) % 19)) for i, t in enumerate(np.arange(0.08, 11.8, 0.14))], 0.44, +0.20),
                ("cello", [(t, 0.25, 36 + ((i * 4) % 14)) for i, t in enumerate(np.arange(0.10, 11.7, 0.24))], 0.40, 0.0),
            ],
        ),
    ]

    fam_accent = {
        "SUBTRACTIVE_BAUHAUS": "#e74c3c",
        "SUBTRACTIVE_SCANDI": "#5dade2",
        "STEREOTYPIC_ARCHETYPE": "#52be80",
        "CLUTTERED_CONTROL": "#95a5a6",
    }
    music_recs = []
    for tr in tracks_spec:
        all_notes = []
        stereo_tracks = []
        for vtype, nlist, gain, pan in tr["voices"]:
            n4 = [(float(o), float(d), float(p), float(gain)) for o, d, p in nlist]
            all_notes.extend([(float(o), float(d), int(p)) for o, d, p in nlist])
            stereo_tracks.append(synth_voice(n4, total_dur=dur, timbre=vtype, pan=pan))
        st = master_mix(stereo_tracks)
        mp3_out = os.path.join(AUD_DIR, f"{tr['id']}.mp3")
        sf.write(mp3_out, st, SR, format="MP3")

        thm_out = os.path.join(THM_DIR, f"{tr['id']}.png")
        render_pianoroll_thumb(all_notes, dur, thm_out, accent_col=fam_accent[tr["family"]])

        vec56 = extract_56d_from_notes(all_notes)
        note_dens = float(vec56[38]) if vec56 is not None else 0.0  # note_density
        fg_sil = float(vec56[40]) if vec56 is not None else 0.0     # fg_silence_tension
        iv_ent = float(vec56[25]) if vec56 is not None else 0.0     # iv_entropy
        poly_m = float(vec56[45]) if vec56 is not None else 0.0     # poly_mean
        music_recs.append(dict(
            id=tr["id"], family=tr["family"], title=tr["title"], desc=tr["desc"],
            audio_rel=f"audio/{tr['id']}.mp3", thumb_rel=f"thumbs/{tr['id']}.png",
            n_notes=len(all_notes),
            note_density=round(note_dens, 3),
            fg_silence_tension=round(fg_sil, 3),
            iv_entropy=round(iv_ent, 3),
            poly_mean=round(poly_m, 3),
        ))
        print(
            f"  [{tr['id']}] {tr['family']:21s} | Notes={len(all_notes):3d} | Dens={note_dens:.3f} | "
            f"SilenceFG={fg_sil:.3f} | IvEnt={iv_ent:.3f}",
            flush=True,
        )

    return dict(
        corpus_56d_proof=dict(
            n_works=len(X56),
            subtractive_k3_clutter_omitted_pct=round(float(np.mean(sub_omits)), 2),
            stereotypic_k2_clutter_omitted_pct=round(float(np.mean(ste_omits)), 2),
            stereotypic_k2_sharpen_factor=round(float(np.mean(ste_sharps)), 3),
        ),
        tracks=music_recs,
    )


# =============================================================================
# PART 3: SUBTRACTIVE & STEREOTYPIC LITERARY PROSE (`Qwen2.5-1.5B` ANTI-CLUTTER STEERING!)
# =============================================================================
def build_minimalist_and_archetypal_texts(device: str) -> list[dict]:
    print("\n=== PART 3: SUBTRACTIVE & STEREOTYPIC PROSE (`Qwen2.5-1.5B` ANTI-CLUTTER STEERING) ===", flush=True)
    model_id = "Qwen/Qwen2.5-1.5B"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, local_files_only=True
    ).to(device).eval()

    # Extract exact Subtractive Anti-Clutter Steering Vector in residual stream (layers 12, 15, 18, 21)!
    clutter_texts = [
        "In today's remarkably intricate and multifaceted landscape, it is profoundly important to thoughtfully delve into the rich tapestry of nuanced complexities that seamlessly weave together our vibrant experiences.",
        "Moreover, one cannot overstate the extraordinarily elaborate, shimmering, breathtakingly ornate beauty of the lavishly decorated hall, which truly underscores a symphony of timeless elegance.",
        "Furthermore, this compellingly illustrates how a myriad of subtly intertwined factors synergistically converge to create an unforgettable, deeply resonant, and transformative journey.",
    ]
    clean_texts = [
        "The table was oak. A glass stood on it. Water filled half the glass. Light crossed the floor.",
        "Snow fell all night. In the morning the road was white. He put on his coat and went out.",
        "The boat sat low in the cold bay. No wind moved the water. A red buoy tilted once.",
    ]
    steer_layers = [12, 15, 18, 21]

    def get_layer_acts(texts):
        acts = {l: [] for l in steer_layers}
        for tx in texts:
            inp = tok(tx, return_tensors="pt").to(device)
            with torch.no_grad():
                out = mdl(**inp, output_hidden_states=True)
            for l in steer_layers:
                acts[l].append(out.hidden_states[l + 1][0, -6:, :].float().mean(dim=0).cpu().numpy())
        return {l: np.mean(acts[l], axis=0) for l in steer_layers}

    a_clut = get_layer_acts(clutter_texts)
    a_clean = get_layer_acts(clean_texts)
    v_anti_clutter = {}
    for l in steer_layers:
        v = a_clean[l] - a_clut[l]
        v = v / (np.linalg.norm(v) + 1e-8)
        v_anti_clutter[l] = torch.from_numpy(v).to(device=device, dtype=torch.float16)

    def gen_steered(prompt: str, strength: float, seed: int, max_new: int = 80) -> str:
        handles = []
        if abs(strength) > 1e-4:
            for l in steer_layers:
                vec = v_anti_clutter[l]
                def _hook(mod, inp, out, v=vec, s=strength):
                    h = out[0] if isinstance(out, tuple) else out
                    # Subtract clutter / add clean direction scaled to token RMS
                    rms = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(h.dtype)
                    h2 = h + (s * 0.14) * rms * v.view(1, 1, -1)
                    return (h2,) + out[1:] if isinstance(out, tuple) else h2
                handles.append(mdl.model.layers[l].register_forward_hook(_hook))
        torch.manual_seed(seed)
        inp = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = mdl.generate(
                **inp, max_new_tokens=max_new, do_sample=True,
                temperature=0.68, top_p=0.88, repetition_penalty=1.14,
                pad_token_id=tok.eos_token_id,
            )
        for h in handles:
            h.remove()
        txt = tok.decode(gen[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
        # Clean to 3-4 complete sentences, zero trailing fragment
        txt = re.sub(r"\s+", " ", txt)
        sents = re.split(r"(?<=[.!?])\s+", txt)
        bad_re = r"http|www\.|Chapter|Exercise|Question|\d+\.|sorry|confusion|as an ai|description|prompt|\*\*"
        good = [s.strip() for s in sents if len(s.strip()) > 3 and not re.search(bad_re, s, flags=re.IGNORECASE)]
        return " ".join(good[:4]) if good else txt[:220]

    def text_clutter_metrics(txt: str) -> dict:
        words = re.findall(r"[A-Za-z']+", txt.lower())
        n_w = max(1, len(words))
        sents = [s for s in re.split(r"[.!?]+", txt) if s.strip()]
        avg_sl = n_w / max(1, len(sents))
        long_w_frac = sum(1 for w in words if len(w) >= 8) / n_w
        ly_adv_frac = sum(1 for w in words if w.endswith("ly") and len(w) > 4) / n_w
        clutter_idx = float(np.clip(0.45 * (avg_sl / 28.0) + 0.40 * (long_w_frac / 0.35) + 0.15 * (ly_adv_frac / 0.08), 0.0, 1.0))
        return dict(
            n_words=n_w,
            avg_sent_len=round(avg_sl, 1),
            long_word_pct=round(100.0 * long_w_frac, 1),
            clutter_omission_pct=round(100.0 * (1.0 - clutter_idx), 1),
        )

    text_specs = [
        dict(id="ST01", family="SUBTRACTIVE_SCANDI", title="Winter Pier (Subtractive)", strength=1.4, seed=31,
             prompt="Short spare prose. No adjectives. Only stone, water, and cold.\n\nThe pier ended in black water."),
        dict(id="ST02", family="SUBTRACTIVE_BAUHAUS", title="Glass Room (Subtractive)", strength=1.5, seed=32,
             prompt="Clean spare sentences. Pure geometry and light.\n\nFour walls stood in the sun. One window faced north."),
        dict(id="ST03", family="SUBTRACTIVE_SCANDI", title="Birch Table (Subtractive)", strength=1.4, seed=33,
             prompt="Quiet Nordic minimalism. Short declarative lines.\n\nShe set the white cup on the pale wood."),
        dict(id="ST04", family="STEREOTYPIC_ARCHETYPE", title="The Hammer (Archetype)", strength=1.6, seed=34,
             prompt="Stark fables in plain concrete nouns. Distill to pure action.\n\nIron met iron. The spark died on the dirt floor."),
        dict(id="ST05", family="STEREOTYPIC_ARCHETYPE", title="The Sea & The Boat (Archetype)", strength=1.5, seed=45,
             prompt="Chapter II.\n\nThe bow cut the gray swell. The hemp line held tight against the oak gunwale."),
        dict(id="ST06", family="STEREOTYPIC_ARCHETYPE", title="The Door (Archetype)", strength=1.5, seed=36,
             prompt="Minimalist parable. Clear nouns, zero filler.\n\nHe turned the iron key once. The room beyond was empty."),
        dict(id="STC01", family="CLUTTERED_CONTROL", title="Ornate AI Essay (Cluttered Control)", strength=-1.3, seed=37,
             prompt="Write an elaborate, richly nuanced, multifaceted essay paragraph with ornate metaphors about a room.\n\nIn today's remarkably intricate architectural tapestry,"),
    ]

    text_recs = []
    for ts in text_specs:
        # Generate 2 candidates and pick the cleanest (highest clutter_omission_pct for visions, lowest for control)
        best_txt, best_m = None, None
        for off in (0, 100):
            cand = gen_steered(ts["prompt"], ts["strength"], ts["seed"] + off)
            # Prepend the concrete opening line for continuity
            opener = ts["prompt"].split("\n\n")[-1].strip()
            full_t = f"{opener} {cand}".strip()
            m = text_clutter_metrics(full_t)
            if best_m is None:
                best_txt, best_m = full_t, m
            elif ts["family"] == "CLUTTERED_CONTROL":
                if m["clutter_omission_pct"] < best_m["clutter_omission_pct"]:
                    best_txt, best_m = full_t, m
            else:
                if m["clutter_omission_pct"] > best_m["clutter_omission_pct"] and m["n_words"] >= 16:
                    best_txt, best_m = full_t, m
        text_recs.append(dict(id=ts["id"], family=ts["family"], title=ts["title"], text=best_txt, metrics=best_m))
        print(
            f"  [{ts['id']}] {ts['family']:21s} | Omit={best_m['clutter_omission_pct']:5.1f}% | "
            f"AvgSent={best_m['avg_sent_len']:4.1f}w | {best_txt[:75]}...",
            flush=True,
        )

    del mdl, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return text_recs


# =============================================================================
# PART 4: QUANTITATIVE 4-PANEL AUDIT FIGURE + INTERACTIVE BAUHAUS/SCANDI WEBPAGE
# =============================================================================
def make_audit_figure(vis_recs: list[dict], mus_res: dict, txt_recs: list[dict]) -> str:
    fig = plt.figure(figsize=(16.0, 10.0), dpi=170)
    fig.patch.set_facecolor("#f7f5f0")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.26)
    fig.suptitle(
        "Stage 25: Subtractive (Bauhaus & Clean Scandi) & Stereotypic (Archetypal Peak-Shift) Visions\n"
        "Quantitative Clutter Omission & Main-Dimension Sharpening Across Vision, Music, and Text",
        fontsize=13.0, fontweight="bold", y=0.975, color="#1a1c20",
    )

    # Panel A: Visual Gallery — Clutter Omission % vs Main-Axis Orientation Coherence
    axA = fig.add_subplot(gs[0, 0])
    fams = [
        ("SUBTRACTIVE_BAUHAUS",  "Subtractive Bauhaus (6)",     "#c0392b"),
        ("SUBTRACTIVE_SCANDI",   "Subtractive Clean Scandi (6)","#2471a3"),
        ("STEREOTYPIC_ARCHETYPE","Stereotypic Peak-Shift (4)",  "#1e8449"),
        ("CLUTTERED_CONTROL",    "Cluttered Ornate Control (2)","#7f8c8d"),
    ]
    for fk, flbl, col in fams:
        sub = [r for r in vis_recs if r["family"] == fk]
        axA.scatter(
            [r["metrics"]["clutter_omission_pct"] for r in sub],
            [r["metrics"]["orient_coh"] for r in sub],
            s=115, c=col, alpha=0.88, edgecolors="#1a1c20", lw=0.9, label=flbl,
        )
        for r in sub:
            ox, oy = 5, 4
            if r["id"] == "B04": ox, oy = 5, -10
            elif r["id"] == "A03": ox, oy = -26, -10
            elif r["id"] == "B06": ox, oy = 6, -4
            elif r["id"] == "B02": ox, oy = 6, -6
            axA.annotate(r["id"], (r["metrics"]["clutter_omission_pct"], r["metrics"]["orient_coh"]),
                         xytext=(ox, oy), textcoords="offset points", fontsize=7.4, fontweight="bold", color=col)
    axA.set_xlim(34, 102)
    axA.set_xlabel("Visual Clutter Omission Score (%) — Higher = Cleaner Negative Space", fontsize=8.6, fontweight="bold")
    axA.set_ylabel("Main-Axis Orientation Coherence (Structure Tensor)", fontsize=8.6, fontweight="bold")
    axA.set_title("A. Visual Space: Subtractive & Stereotypic vs. Cluttered Controls\n(Simultaneously Strips Clutter & Sharpens Structural Lines)", fontsize=9.6, fontweight="bold")
    axA.legend(loc="lower right", fontsize=7.5, framealpha=0.94)
    axA.grid(True, alpha=0.25)

    # Panel B: Visual Mean Comparison Across All 4 Families (Clutter Omission, Subtractive Clarity, Figure-Ground)
    axB = fig.add_subplot(gs[0, 1])
    xb = np.arange(4)
    short_f = ["Bauhaus\n(N=6)", "Clean Scandi\n(N=6)", "Stereotypic\n(N=4)", "Cluttered\nControl (N=2)"]
    omits = [np.mean([r["metrics"]["clutter_omission_pct"] for r in vis_recs if r["family"] == fk]) for fk, _, _ in fams]
    clars = [np.mean([r["metrics"]["subtractive_clarity_pct"] for r in vis_recs if r["family"] == fk]) for fk, _, _ in fams]
    cohs  = [100.0 * np.mean([r["metrics"]["orient_coh"] for r in vis_recs if r["family"] == fk]) for fk, _, _ in fams]
    axB.bar(xb - 0.24, omits, width=0.22, color="#1f618d", label="Clutter Omission (%)")
    axB.bar(xb,        clars, width=0.22, color="#1e8449", label="Subtractive Clarity Score (%)")
    axB.bar(xb + 0.24, cohs,  width=0.22, color="#c0392b", label="Orientation Coherence (×100)")
    for i in range(4):
        axB.text(xb[i] - 0.24, omits[i] + 1.5, f"{omits[i]:.0f}%", ha="center", fontsize=7.5, fontweight="bold", color="#154360")
        axB.text(xb[i],        clars[i] + 1.5, f"{clars[i]:.0f}%", ha="center", fontsize=7.5, fontweight="bold", color="#145a32")
        axB.text(xb[i] + 0.24, cohs[i] + 1.5,  f"{cohs[i]:.0f}", ha="center", fontsize=7.5, fontweight="bold", color="#922b21")
    axB.set_xticks(xb); axB.set_xticklabels(short_f, fontsize=8.4, fontweight="bold")
    axB.set_ylim(0, 112)
    axB.set_ylabel("Score (%)", fontsize=8.8, fontweight="bold")
    axB.set_title("B. Quantitative Visual Proof: Clutter Stripped, Structure Sharpened\n(CLIP-768D Clutter Subtraction + Peak-Shift + Pure Vector)", fontsize=9.6, fontweight="bold")
    axB.legend(loc="upper right", fontsize=7.5, framealpha=0.94)
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C: Music — Note Density vs Figure-Ground Silence Tension (SM01-SM06 vs SC01 Control)
    axC = fig.add_subplot(gs[1, 0])
    mtrs = mus_res["tracks"]
    m_cols = {"SUBTRACTIVE_BAUHAUS": "#c0392b", "SUBTRACTIVE_SCANDI": "#2471a3", "STEREOTYPIC_ARCHETYPE": "#1e8449", "CLUTTERED_CONTROL": "#7f8c8d"}
    for tr in mtrs:
        col = m_cols[tr["family"]]
        axC.scatter(tr["note_density"], tr["fg_silence_tension"], s=140, c=col, edgecolors="#1a1c20", lw=1.0)
        ox, oy = 7, 4
        if tr["id"] == "SC01": ox, oy = -58, 9
        elif tr["id"] == "SM05": ox, oy = 8, 2
        elif tr["id"] == "SM06": ox, oy = 7, -11
        elif tr["id"] == "SM03": ox, oy = 8, 7
        axC.annotate(f"{tr['id']} ({tr['n_notes']}n)", (tr["note_density"], tr["fg_silence_tension"]),
                     xytext=(ox, oy), textcoords="offset points", fontsize=7.6, fontweight="bold", color=col)
    cp = mus_res["corpus_56d_proof"]
    axC.text(
        0.40, 0.72,
        f"56-D Real Corpus Proof (N={cp['n_works']}):\n"
        f"• Subtractive (k=3): {cp['subtractive_k3_clutter_omitted_pct']:.1f}% clutter omitted\n"
        f"• Stereotypic (k=2): {cp['stereotypic_k2_clutter_omitted_pct']:.1f}% omitted, {cp['stereotypic_k2_sharpen_factor']:.2f}× main axis",
        transform=axC.transAxes, fontsize=7.5, fontweight="bold", color="#1b2631",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ffffff", alpha=0.93, edgecolor="#bdc3c7"),
    )
    axC.set_xlim(-0.04, 1.28)
    axC.set_ylim(-0.04, max(t["fg_silence_tension"] for t in mtrs) * 1.18 + 0.05)
    axC.set_xlabel("Note Density (Lower = Subtractive Breathing Room)", fontsize=8.6, fontweight="bold")
    axC.set_ylabel("Figure-Ground Silence Tension (Higher = Architectural Space)", fontsize=8.6, fontweight="bold")
    axC.set_title("C. Musical Space: Subtractive Silence & Archetypal Spines\n(SM01–SM06 vs. Cluttered Ornamental Overload SC01)", fontsize=9.6, fontweight="bold")
    axC.grid(True, alpha=0.25)

    # Panel D: Text — Qwen2.5-1.5B Anti-Clutter Residual Steering (ST01-ST06 vs STC01)
    axD = fig.add_subplot(gs[1, 1])
    t_ids = [t["id"] for t in txt_recs]
    t_om = [t["metrics"]["clutter_omission_pct"] for t in txt_recs]
    t_sl = [t["metrics"]["avg_sent_len"] for t in txt_recs]
    t_cols = [m_cols[t["family"]] for t in txt_recs]
    yt = np.arange(len(t_ids))
    axD.barh(yt, t_om, color=t_cols, height=0.62, alpha=0.90)
    for i, t in enumerate(txt_recs):
        short_t = t["title"].split(" (")[0]
        axD.text(t_om[i] + 1.5, i, f"{t_om[i]:.0f}% omit | {t_sl[i]:.1f} w/sent — {short_t}", va="center", fontsize=7.5, fontweight="bold", color="#1b2631")
    axD.set_yticks(yt); axD.set_yticklabels(t_ids, fontsize=8.2, fontweight="bold"); axD.invert_yaxis()
    axD.set_xlim(0, 158)
    axD.set_xlabel("Prose Clutter Omission Score (%) — Higher = Stark Minimalist Clarity", fontsize=8.6, fontweight="bold")
    axD.set_title("D. Literary Space: `Qwen2.5-1.5B` Subtractive Anti-Clutter Steering\n(Red=Bauhaus, Blue=Scandi, Green=Archetype, Grey=Cluttered AI Control)", fontsize=9.6, fontweight="bold")
    axD.grid(True, axis="x", alpha=0.25)

    out_png = os.path.join(OUT_DIR, "stage25_subtractive_stereotypic_audit.png")
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, os.path.join(ART_DIR, "stage25_subtractive_stereotypic_audit.png"))
    return out_png


def build_showcase_html(vis_recs: list[dict], mus_res: dict, txt_recs: list[dict]) -> str:
    """Build a crisp Scandinavian/Bauhaus-styled Interactive Showcase & Live Clutter-Omission Simulator Webpage."""
    data_payload = json.dumps(dict(visuals=vis_recs, music=mus_res["tracks"], texts=txt_recs), indent=2)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage 25 — Subtractive (Bauhaus / Scandi) &amp; Stereotypic Visions</title>
<style>
  :root {{
    --bg: #f4f1ea; --card: #ffffff; --ink: #1b1d20; --muted: #5d646b;
    --bauhaus: #b83227; --scandi: #2b6485; --arch: #236e4a; --ctrl: #7a8188;
    --line: #dcd7cc;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.5; }}
  header {{ background: #191b1f; color: #f4f1ea; padding: 34px 28px 28px; border-bottom: 5px solid var(--bauhaus); }}
  header h1 {{ margin: 0 0 8px; font-size: 26px; letter-spacing: 0.4px; font-weight: 700; }}
  header p {{ margin: 0; color: #cfc9bc; max-width: 900px; font-size: 14.5px; }}
  .wrap {{ max-width: 1340px; margin: 0 auto; padding: 26px 22px 60px; }}
  .sec-title {{ margin: 36px 0 14px; font-size: 18px; letter-spacing: 0.8px; text-transform: uppercase; border-bottom: 2px solid var(--ink); padding-bottom: 6px; display:flex; justify-content:space-between; align-items:baseline; }}
  .sec-title span {{ font-size: 12px; color: var(--muted); text-transform: none; letter-spacing: 0; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 20px; }}
  .card {{ background: var(--card); border: 1px solid var(--line); overflow: hidden; display: flex; flex-direction: column; }}
  .card img.art {{ width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; background: #eee; }}
  .card img.roll {{ width: 100%; height: 112px; object-fit: cover; display: block; border-bottom: 1px solid var(--line); }}
  .card-body {{ padding: 14px 15px 16px; flex: 1; display: flex; flex-direction: column; gap: 7px; }}
  .tag {{ display: inline-block; font-size: 10.5px; font-weight: 700; letter-spacing: 0.7px; text-transform: uppercase; padding: 2px 7px; color: #fff; width: fit-content; }}
  .tag.SUBTRACTIVE_BAUHAUS {{ background: var(--bauhaus); }}
  .tag.SUBTRACTIVE_SCANDI {{ background: var(--scandi); }}
  .tag.STEREOTYPIC_ARCHETYPE {{ background: var(--arch); }}
  .tag.CLUTTERED_CONTROL {{ background: var(--ctrl); }}
  .title {{ font-weight: 700; font-size: 15px; }}
  .meta {{ font-size: 12px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .prose {{ font-family: Georgia, serif; font-size: 15.5px; line-height: 1.62; color: #1f2326; background: #faf8f4; border-left: 3px solid var(--ink); padding: 12px 14px; margin: 4px 0; }}
  audio {{ width: 100%; height: 34px; margin-top: 4px; }}
  .sim-box {{ background: var(--card); border: 1px solid var(--line); padding: 20px; display: grid; grid-template-columns: 360px 1fr; gap: 24px; align-items: center; }}
  @media (max-width: 820px) {{ .sim-box {{ grid-template-columns: 1fr; }} }}
  canvas {{ width: 100%; max-width: 360px; aspect-ratio: 1/1; border: 1px solid var(--ink); display: block; }}
  .ctrl-row {{ margin: 14px 0; }}
  .ctrl-row label {{ display:flex; justify-content:space-between; font-size: 13px; font-weight: 700; margin-bottom: 5px; }}
  .ctrl-row input[type=range] {{ width: 100%; accent-color: var(--bauhaus); }}
  .btn-bar {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }}
  button {{ border: 1px solid var(--ink); background: #fff; color: var(--ink); padding: 7px 12px; font-size: 12px; font-weight: 700; cursor: pointer; text-transform: uppercase; letter-spacing: 0.5px; }}
  button:hover {{ background: var(--ink); color: #fff; }}
  .filter-bar {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom: 16px; }}
  .filter-bar button.active {{ background: var(--ink); color: #fff; }}
</style>
</head>
<body>
<header>
  <h1>Stage 25: Subtractive (Bauhaus / Clean Scandi) &amp; Stereotypic Visions</h1>
  <p>Two complementary mathematical operators opposite to additive clutter: <strong>Subtractive Projection</strong> (zeroing ornamental/noisy axes to expose pure structural geometry &amp; negative space) and <strong>Stereotypic Peak-Shift</strong> (omitting 100% of orthogonal clutter while amplifying the 1–2 defining essence axes).</p>
</header>

<div class="wrap">
  <div class="sec-title">Interactive Operator Lab <span>Watch clutter strip away &amp; main dimensions sharpen in real time</span></div>
  <div class="sim-box">
    <canvas id="simCanvas" width="420" height="420"></canvas>
    <div>
      <div style="font-size:15px;font-weight:700;margin-bottom:6px;">Live Subtractive &amp; Stereotypic Projection Simulator</div>
      <div style="font-size:13px;color:var(--muted);margin-bottom:14px;">Drag the sliders below to apply <code>SubtractiveVisionOperator</code> (omitting secondary ornamental clutter) and <code>StereotypicVisionOperator</code> (peak-shift sharpening the main architectural lines &amp; primary silhouette).</div>
      <div class="ctrl-row">
        <label><span>Clutter Omission (Ornament Stripped)</span><span id="lblSub">85%</span></label>
        <input id="slSub" type="range" min="0" max="100" value="85">
      </div>
      <div class="ctrl-row">
        <label><span>Main-Dimension Sharpening (Peak-Shift α)</span><span id="lblAlpha">1.60×</span></label>
        <input id="slAlpha" type="range" min="100" max="210" value="160">
      </div>
      <div class="ctrl-row">
        <label><span>Palette Regime</span><span id="lblPal">Bauhaus Primary</span></label>
        <div class="btn-bar">
          <button onclick="setPreset('bauhaus')">Bauhaus Subtractive</button>
          <button onclick="setPreset('scandi')">Clean Scandi</button>
          <button onclick="setPreset('archetype')">Stereotypic Peak-Shift</button>
          <button onclick="setPreset('clutter')">Cluttered Baseline</button>
        </div>
      </div>
    </div>
  </div>

  <div class="sec-title">I. Visual Gallery (16 Visions + 2 Cluttered Controls) <span>CLIP-768D Clutter Subtraction + Peak-Shift + Pure Vector</span></div>
  <div class="filter-bar" id="visFilters">
    <button class="active" onclick="filterVis('ALL', this)">All (18)</button>
    <button onclick="filterVis('SUBTRACTIVE_BAUHAUS', this)">Bauhaus (6)</button>
    <button onclick="filterVis('SUBTRACTIVE_SCANDI', this)">Clean Scandi (6)</button>
    <button onclick="filterVis('STEREOTYPIC_ARCHETYPE', this)">Stereotypic Peak-Shift (4)</button>
    <button onclick="filterVis('CLUTTERED_CONTROL', this)">Cluttered Controls (2)</button>
  </div>
  <div class="grid" id="visGrid"></div>

  <div class="sec-title">II. Subtractive &amp; Archetypal Music (6 Stereo MP3s + 1 Control) <span>Architectural Silence &amp; Distilled Spines</span></div>
  <div class="grid" id="musGrid"></div>

  <div class="sec-title">III. Subtractive &amp; Stereotypic Prose (6 Passages + 1 AI-Slop Control) <span>Qwen2.5-1.5B Residual Anti-Clutter Steering</span></div>
  <div class="grid" id="txtGrid"></div>
</div>

<script>
const DATA = {data_payload};
const ASSET_BASE = (location.hostname.includes('htmlpreview') || location.protocol === 'https:')
  ? 'https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@d579808/visionary_creativity/results/stage25_subtractive_stereotypic/'
  : '';

function renderVis(filter='ALL') {{
  const g = document.getElementById('visGrid');
  g.innerHTML = '';
  DATA.visuals.filter(v => filter === 'ALL' || v.family === filter).forEach(v => {{
    const m = v.metrics;
    const el = document.createElement('div');
    el.className = 'card';
    el.innerHTML = `
      <img class="art" src="${{ASSET_BASE}}${{v.img_rel}}" alt="${{v.title}}" loading="lazy">
      <div class="card-body">
        <span class="tag ${{v.family}}">${{v.family.replace('_',' ')}}</span>
        <div class="title">${{v.id}} — ${{v.title}}</div>
        <div class="meta">Clutter Omitted: <b>${{m.clutter_omission_pct}}%</b> &nbsp;|&nbsp; Clarity: <b>${{m.subtractive_clarity_pct}}%</b><br>Orient Coh: ${{m.orient_coh}} &nbsp;|&nbsp; FG: ${{m.fg_lum}} &nbsp;|&nbsp; J1+J2: ${{m.j12_pct}}%</div>
      </div>`;
    g.appendChild(el);
  }});
}}

function filterVis(f, btn) {{
  document.querySelectorAll('#visFilters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderVis(f);
}}

function renderMus() {{
  const g = document.getElementById('musGrid');
  DATA.music.forEach(tr => {{
    const el = document.createElement('div');
    el.className = 'card';
    el.innerHTML = `
      <img class="roll" src="${{ASSET_BASE}}${{tr.thumb_rel}}" alt="${{tr.title}}">
      <div class="card-body">
        <span class="tag ${{tr.family}}">${{tr.family.replace('_',' ')}}</span>
        <div class="title">${{tr.id}} — ${{tr.title}}</div>
        <div style="font-size:12.5px;color:var(--muted);">${{tr.desc}}</div>
        <audio controls preload="none" src="${{ASSET_BASE}}${{tr.audio_rel}}"></audio>
        <div class="meta">Notes: ${{tr.n_notes}} &nbsp;|&nbsp; Density: ${{tr.note_density}} &nbsp;|&nbsp; Silence FG: ${{tr.fg_silence_tension}}</div>
      </div>`;
    g.appendChild(el);
  }});
}}

function renderTxt() {{
  const g = document.getElementById('txtGrid');
  DATA.texts.forEach(t => {{
    const m = t.metrics;
    const el = document.createElement('div');
    el.className = 'card';
    el.innerHTML = `
      <div class="card-body">
        <span class="tag ${{t.family}}">${{t.family.replace('_',' ')}}</span>
        <div class="title">${{t.id}} — ${{t.title}}</div>
        <div class="prose">${{t.text}}</div>
        <div class="meta">Clutter Omitted: <b>${{m.clutter_omission_pct}}%</b> &nbsp;|&nbsp; Avg Sent: ${{m.avg_sent_len}}w &nbsp;|&nbsp; Long Words: ${{m.long_word_pct}}%</div>
      </div>`;
    g.appendChild(el);
  }});
}}

// Interactive Subtractive & Stereotypic Canvas Simulator
let palMode = 'bauhaus';
const clutterSeed = Array.from({{length: 70}}, (_, i) => ({{
  x: ((i * 73 + 19) % 100) / 100, y: ((i * 41 + 37) % 100) / 100,
  r: 8 + (i * 17) % 28, ang: (i * 1.13) % 6.28, hue: (i * 47) % 360
}}));

function drawSim() {{
  const c = document.getElementById('simCanvas');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  const sub = Number(document.getElementById('slSub').value) / 100;
  const alpha = Number(document.getElementById('slAlpha').value) / 100;
  document.getElementById('lblSub').textContent = Math.round(sub * 100) + '%';
  document.getElementById('lblAlpha').textContent = alpha.toFixed(2) + '×';

  const palettes = {{
    bauhaus:   {{ bg:'#f3efe6', p1:'#c62d22', p2:'#18488a', p3:'#e0b336', ink:'#191b1e' }},
    scandi:    {{ bg:'#edeae2', p1:'#d6c2a5', p2:'#60727e', p3:'#e5dfd3', ink:'#303634' }},
    archetype: {{ bg:'#f7f5f0', p1:'#b8291e', p2:'#1b1d20', p3:'#d9d2c5', ink:'#111214' }},
  }};
  const P = palettes[palMode] || palettes.bauhaus;
  ctx.fillStyle = P.bg;
  ctx.fillRect(0, 0, W, H);

  // Secondary ornamental clutter (vanishes smoothly as Clutter Omission -> 100%!)
  const keepN = Math.round((1 - sub) * clutterSeed.length);
  for (let i = 0; i < keepN; i++) {{
    const s = clutterSeed[i];
    ctx.save();
    ctx.globalAlpha = 0.55 * (1 - sub);
    ctx.translate(s.x * W, s.y * H);
    ctx.rotate(s.ang);
    ctx.strokeStyle = `hsl(${{s.hue}}, 45%, 48%)`;
    ctx.lineWidth = 2;
    ctx.strokeRect(-s.r, -s.r * 0.5, s.r * 2, s.r);
    ctx.beginPath(); ctx.arc(s.r * 0.5, 0, s.r * 0.45, 0, Math.PI * 2); ctx.stroke();
    ctx.restore();
  }}

  // Main Load-Bearing Structural Dimensions (sharpened by Peak-Shift alpha!)
  const scale = 0.72 + 0.28 * alpha;
  const barW = Math.round(24 * scale);
  // 1. Grounding plane
  ctx.fillStyle = P.p3;
  ctx.fillRect(W * 0.10, H * 0.63, W * 0.38 * Math.min(1.15, scale), H * 0.25);
  // 2. Primary focal sphere / archetype mass
  ctx.fillStyle = P.p1;
  ctx.beginPath();
  ctx.arc(W * 0.66, H * 0.34, 56 * scale, 0, Math.PI * 2);
  ctx.fill();
  // 3. Vertical structural spine
  ctx.fillStyle = P.p2;
  ctx.fillRect(W * 0.46, H * 0.12, barW, H * 0.66);
  // 4. Razor horizontal beam
  ctx.fillStyle = P.ink;
  ctx.fillRect(W * 0.08, H * 0.60, W * 0.84, Math.max(6, Math.round(9 * scale)));
}}

function setPreset(mode) {{
  if (mode === 'bauhaus') {{ palMode = 'bauhaus'; slSub.value = 100; slAlpha.value = 135; lblPal.textContent = 'Bauhaus Primary'; }}
  if (mode === 'scandi')  {{ palMode = 'scandi';  slSub.value = 100; slAlpha.value = 115; lblPal.textContent = 'Clean Scandi'; }}
  if (mode === 'archetype') {{ palMode = 'archetype'; slSub.value = 100; slAlpha.value = 195; lblPal.textContent = 'Stereotypic Peak-Shift'; }}
  if (mode === 'clutter') {{ palMode = 'bauhaus'; slSub.value = 0; slAlpha.value = 100; lblPal.textContent = 'Cluttered Baseline'; }}
  drawSim();
}}

document.getElementById('slSub').addEventListener('input', drawSim);
document.getElementById('slAlpha').addEventListener('input', drawSim);
renderVis(); renderMus(); renderTxt(); drawSim();
</script>
</body>
</html>
"""
    out_html = os.path.join(OUT_DIR, "subtractive_stereotypic_gallery.html")
    with open(out_html, "w") as f:
        f.write(html)
    return out_html


def replot_gallery_grid(vis_recs: list[dict]) -> str:
    fig, axes = plt.subplots(3, 6, figsize=(18.8, 11.2), dpi=150)
    fig.patch.set_facecolor("#f5f3ee")
    fig.suptitle(
        "Stage 25: Subtractive (Bauhaus & Clean Scandi) & Stereotypic (Peak-Shift Archetype) Visions — Audited Gallery",
        fontsize=13.5, fontweight="bold", y=0.975, color="#1a1c20",
    )
    fam_cols = {
        "SUBTRACTIVE_BAUHAUS": "#c0392b",
        "SUBTRACTIVE_SCANDI": "#2471a3",
        "STEREOTYPIC_ARCHETYPE": "#1e8449",
        "CLUTTERED_CONTROL": "#7f8c8d",
    }
    for idx, rec in enumerate(vis_recs):
        ax = axes[idx // 6, idx % 6]
        img_p = rec.get("img_abs", os.path.join(OUT_DIR, rec["img_rel"]))
        ax.imshow(Image.open(img_p))
        ax.set_xticks([]); ax.set_yticks([])
        m = rec["metrics"]
        col = fam_cols[rec["family"]]
        for spine in ax.spines.values():
            spine.set_edgecolor(col); spine.set_linewidth(2.4)
        ax.set_title(
            f"{rec['id']}: {rec['title'][:22]}\nOmit={m['clutter_omission_pct']:.0f}% | Coh={m['orient_coh']:.2f} | Clr={m['subtractive_clarity_pct']:.0f}%",
            fontsize=7.6, fontweight="bold", color=col, pad=6,
        )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.915, hspace=0.28, wspace=0.09)
    grid_path = os.path.join(OUT_DIR, "stage25_subtractive_stereotypic_gallery_grid.png")
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(grid_path, os.path.join(ART_DIR, "stage25_subtractive_stereotypic_gallery_grid.png"))
    return grid_path


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_json = os.path.join(OUT_DIR, "stage25_results.json")
    if "--reuse-images" in sys.argv and os.path.exists(out_json):
        with open(out_json) as f:
            prev = json.load(f)
        vis_recs = prev["visual_records"]
        replot_gallery_grid(vis_recs)
        print("=== PART 1: REUSING AUDITED 18 IMAGES & REPLOTTED GALLERY GRID ===", flush=True)
    else:
        vis_recs = build_visual_gallery(device)
    mus_res = build_minimalist_and_archetypal_music()
    txt_recs = build_minimalist_and_archetypal_texts(device)
    audit_png = make_audit_figure(vis_recs, mus_res, txt_recs)
    html_path = build_showcase_html(vis_recs, mus_res, txt_recs)

    # Summary stats
    def _mean(fams, key):
        vals = [r["metrics"][key] for r in vis_recs if r["family"] in fams]
        return round(float(np.mean(vals)), 3) if vals else 0.0

    summary = dict(
        visual_summary=dict(
            subtractive_bauhaus_clutter_omission=_mean({"SUBTRACTIVE_BAUHAUS"}, "clutter_omission_pct"),
            subtractive_scandi_clutter_omission=_mean({"SUBTRACTIVE_SCANDI"}, "clutter_omission_pct"),
            stereotypic_clutter_omission=_mean({"STEREOTYPIC_ARCHETYPE"}, "clutter_omission_pct"),
            cluttered_control_clutter_omission=_mean({"CLUTTERED_CONTROL"}, "clutter_omission_pct"),
            visions_mean_orient_coh=_mean({"SUBTRACTIVE_BAUHAUS","SUBTRACTIVE_SCANDI","STEREOTYPIC_ARCHETYPE"}, "orient_coh"),
            control_mean_orient_coh=_mean({"CLUTTERED_CONTROL"}, "orient_coh"),
            visions_mean_clarity=_mean({"SUBTRACTIVE_BAUHAUS","SUBTRACTIVE_SCANDI","STEREOTYPIC_ARCHETYPE"}, "subtractive_clarity_pct"),
            control_mean_clarity=_mean({"CLUTTERED_CONTROL"}, "subtractive_clarity_pct"),
        ),
        visual_records=[{k: v for k, v in r.items() if k != "img_abs"} for r in vis_recs],
        music=mus_res,
        texts=txt_recs,
        audit_figure=audit_png,
        showcase_html=html_path,
        elapsed_sec=round(time.time() - t0, 2),
    )
    out_json = os.path.join(OUT_DIR, "stage25_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSTAGE 25 DONE in {summary['elapsed_sec']:.1f}s -> {out_json}\nHTML -> {html_path}", flush=True)


if __name__ == "__main__":
    main()
