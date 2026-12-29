"""Stage 17: VisionaryCaller v2 + Series V2 Blind Quiz (W01–W24) + Random Feature-Space Atlas (R01–R24).

Upgrades & new experiments building directly on Stage 16 human-calibrated feedback:
  1. Uses `VisionaryCaller v2` (with hard `sharp95` fog gate + structure-tensor orientation
     coherence `orient_coh` that boosted Stage 16 Human↔Machine Spearman from +0.531 -> +0.791).
  2. Generates 24 fresh, unseen Series V2 artworks (`W01`–`W24`) across 5 strata:
       - `DIMENSIONAL_SPIKE_VISION` (5): 2 subtle Magritte-like topological/dimensional-spike
         works inspired by V14's accidental two-stemmed apple + 3 fresh Zero-NN / Latent-Intrinsic
         surviving visions.
       - `RANDOM_FEATURE_SPACE` (5): Starting literally from RANDOM positions in continuous
         feature space (random VAE latent coordinates with empty prompt `""`, random 600-D
         `Ur-Autoseed` target vectors, random continuous symplectic physics coordinates, and
         random latent shoulder extrapolations).
       - `FAILED_BUD` (5): Fresh dying shoulders (blurry fog, flat 7-fold wallpaper, chroma leak,
         bolt-on Rube Goldberg clutter, white-noise collapse).
       - `GENERIC_SLOP` (5): Fresh high-gloss mainstream AI slop clichés.
       - `TIMID_DERIVATIVE` (4): Clean, ordinary zero-glitch commercial/stock photos.
  3. Generates a 24-point **Random Feature-Space Atlas (`R01`–`R24`)** (8 random VAE latent
     starts, 8 random 600-D Ur-Autoseed targets, 8 random continuous procedural physics starts),
     computes their 2D PCA coordinates relative to the natural-image cloud, and saves everything
     for the interactive Website + 🎲 Random Feature-Space Explorer!
"""
import json
import math
import os
import shutil
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F
from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.visionary_caller import VisionaryCaller
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage10_visionary_universes import (
    DifferentiableSDFCanvas,
    render_symplectic_caustics,
    apply_pigment_ramp,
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

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage17_series_v2_random_space")
IMG_W_DIR = os.path.join(OUT_DIR, "images_w")
IMG_R_DIR = os.path.join(OUT_DIR, "images_r")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(IMG_W_DIR, exist_ok=True)
os.makedirs(IMG_R_DIR, exist_ok=True)


def sample_pink_latent(rng: np.random.Generator, beta: float, scale: float, device: str) -> torch.Tensor:
    """Sample a truly random position z in SD-Turbo's 4x64x64 VAE latent feature space
    with spatial spectral decay 1 / f^beta (beta=0 white noise, beta=1.5 smooth coherent fields)."""
    raw = rng.standard_normal((1, 4, 64, 64)).astype(np.float32)
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.fftfreq(64)[None, :]
    rad = np.sqrt(fx * fx + fy * fy)
    filt = 1.0 / np.power(np.maximum(rad, 1.0 / 64.0), beta)
    filt[0, 0] = 0.0
    out = np.zeros_like(raw)
    for c in range(4):
        f2 = np.fft.fft2(raw[0, c]) * filt
        sp = np.fft.ifft2(f2).real.astype(np.float32)
        sp = (sp - sp.mean()) / (sp.std() + 1e-6) * scale
        out[0, c] = sp
    return torch.from_numpy(out).to(device)


def sample_random_clip_and_latent(t2i, rng: np.random.Generator, bank_embeds: torch.Tensor, device: str, alpha_extrap: float = 1.35):
    """Sample a truly RANDOM position in 768-D CLIP semantic feature space + random 4x64x64 latent start!
    Zero human prompt: forms a random signed sparse combination (including negative/extrapolated
    anti-directions) of random basis embeddings in CLIP space, matched to the empirical norm shell,
    and runs full SD-Turbo diffusion from a random initial latent tensor -> crisp emergent worlds!"""
    n_bank = bank_embeds.shape[0]
    k = int(rng.integers(3, 7))
    idxs = rng.choice(n_bank, size=k, replace=False)
    # Random signed weights (both positive pulls and negative anti-feature pushes!)
    w = rng.normal(0.0, 1.0, size=k).astype(np.float32)
    w = w / (np.linalg.norm(w) + 1e-6) * alpha_extrap
    # Preserve token-0 (BOS) from mean embedding, randomize all content tokens along the random direction!
    mean_emb = bank_embeds.mean(dim=0, keepdim=True)
    deltas = bank_embeds[idxs] - mean_emb
    w_t = torch.from_numpy(w).to(device=device, dtype=bank_embeds.dtype).view(k, 1, 1)
    emb = mean_emb + (deltas * w_t).sum(dim=0, keepdim=True)
    # Random initial latent tensor z0 in 4x64x64 latent space
    sd = int(rng.integers(1000, 999999))
    g = torch.Generator(device=device).manual_seed(sd)
    z0 = torch.randn((1, 4, 64, 64), generator=g, device=device, dtype=t2i.unet.dtype)
    im = t2i(
        prompt_embeds=emb,
        latents=z0,
        num_inference_steps=4,
        guidance_scale=0.0,
    ).images[0]
    coord_str = f"CLIP-768D x Latent-4x64x64 | k={k}, extrap={alpha_extrap:.2f}, seed={sd}"
    return im, coord_str


def synth_random_ur_feature_target(
    ur_op,
    ur_cfg,
    seed: int,
    palette_idx: int,
    n_steps: int = 55,
    device: str = "cuda",
) -> Image.Image:
    """Sample a completely RANDOM unit target direction u* in 600-D Ur-Autoseed feature space
    and optimize a DifferentiableSDFCanvas directly toward that random feature-space position!"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dim = ur_cfg["mu_rel"].numel()
    u_rand = torch.from_numpy(rng.standard_normal(dim).astype(np.float32)).to(device)
    u_rand = u_rand / (u_rand.norm() + 1e-6) * math.sqrt(dim) * 1.15

    _, dark_mat, bg_rgb, stops = CURATED_PIGMENT_SYSTEMS[palette_idx % len(CURATED_PIGMENT_SYSTEMS)]
    pal_rgb = [c for _, c in stops]
    canvas = DifferentiableSDFCanvas(
        n_bars=int(rng.integers(14, 28)),
        n_arcs=int(rng.integers(8, 18)),
        n_cuts=int(rng.integers(5, 12)),
        palette_rgb=pal_rgb,
        bg_rgb=bg_rgb,
        seed=seed,
    ).to(device)
    opt = torch.optim.Adam(canvas.parameters(), lr=0.055)

    for _ in range(n_steps):
        opt.zero_grad()
        rgb128 = canvas(128, sharpness=110.0)  # (1, 3, 128, 128) in [0, 1]
        dy, _, _ = ur_op.encode_dyads(rgb128, ur_cfg)
        ez = (dy[0] - ur_cfg["mu_rel"]) / ur_cfg["sd_rel"]
        # Cosine alignment toward the RANDOM 600-D feature-space vector + gentle contrast floor
        cos_sim = F.cosine_similarity(ez.unsqueeze(0), u_rand.unsqueeze(0)).mean()
        std_pen = F.relu(0.16 - rgb128.std()) * 4.0
        loss = -cos_sim + std_pen
        loss.backward()
        opt.step()

    with torch.no_grad():
        rgb512 = canvas(512, sharpness=160.0)[0].permute(1, 2, 0)
        arr = (rgb512.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def synth_random_symplectic_draw(seed: int, device: str = "cuda", size: int = 512) -> tuple[Image.Image, dict]:
    """Draw continuous symplectic-caustic physics parameters COMPLETELY AT RANDOM from a wide hypercube."""
    rng = np.random.default_rng(seed)
    coeffs = rng.uniform(-2.15, 2.15, size=6).tolist()
    pal_idx = int(rng.integers(0, len(CURATED_PIGMENT_SYSTEMS)))
    params = dict(
        seed=seed,
        mode=int(rng.integers(0, 3)),
        coeffs=coeffs,
        w1=float(rng.uniform(0.75, 2.45)),
        w2=float(rng.uniform(0.75, 2.45)),
        shear=float(rng.uniform(-0.65, 0.65)),
        n_iter=int(rng.integers(14, 30)),
        exposure=float(rng.uniform(0.70, 1.15)),
        stops=CURATED_PIGMENT_SYSTEMS[pal_idx][3],
        gamma=float(rng.uniform(0.72, 1.12)),
    )
    arr = (render_symplectic_caustics(size, params, n_rays=2200000, device=device) * 255).astype(np.uint8)
    meta = dict(
        mode=params["mode"],
        w1=round(params["w1"], 2),
        w2=round(params["w2"], 2),
        shear=round(params["shear"], 2),
        n_iter=params["n_iter"],
        palette=CURATED_PIGMENT_SYSTEMS[pal_idx][0],
    )
    return Image.fromarray(arr), meta


def encode_ur_z(ur_op, ur_cfg, pil_im: Image.Image, device: str) -> np.ndarray:
    im128 = np.asarray(pil_im.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    xb = torch.from_numpy(im128).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        dy, _, _ = ur_op.encode_dyads(xb, ur_cfg)
        ez = (dy[0] - ur_cfg["mu_rel"]) / ur_cfg["sd_rel"]
    return ez.cpu().numpy()


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 17: SERIES V2 (W01..W24) + RANDOM FEATURE-SPACE ATLAS (R01..R24) (device={device}) ===", flush=True)

    # Fit 600-D Ur-Autoseed & initialize VisionaryCaller v2
    sp = load_4domain_anthology_128(n_per_domain=100, n_test_per=20, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=40, device=device)
    with torch.no_grad():
        obs_dy = torch.cat([
            ur_op.encode_dyads(torch.from_numpy(np.stack(all_tr[i:i+32])).permute(0, 3, 1, 2).float().to(device), ur_cfg)[0]
            for i in range(0, len(all_tr), 32)
        ], dim=0)
        ur_cfg["mu_rel"] = obs_dy.mean(0)
        ur_cfg["sd_rel"] = obs_dy.std(0) + 1e-4
        obs_z_t = (obs_dy - ur_cfg["mu_rel"][None]) / ur_cfg["sd_rel"][None]
    caller = VisionaryCaller(ur_op, ur_cfg, obs_z_t, device=device)

    # Load cached frozen SD-Turbo
    t2i = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=True
    ).to(device)
    i2i = AutoPipelineForImage2Image.from_pipe(t2i)
    t2i.set_progress_bar_config(disable=True)
    i2i.set_progress_bar_config(disable=True)

    def _t2i(prompt, seed, steps=4):
        return t2i(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=0.0,
            generator=torch.Generator(device=device).manual_seed(seed),
        ).images[0]

    # Build a broad 32-concept orthogonal basis in CLIP 768-D feature space so we can jump to
    # TRULY RANDOM unprompted positions (including negative anti-feature extrapolations!)
    basis_words = [
        "basalt", "origami", "telescope", "glacier", "violin", "cathedral", "coral", "pendulum",
        "porcelain", "labyrinth", "eclipse", "mercury", "botanical", "monolith", "prism", "compass",
        "parchment", "obsidian", "fossil", "helix", "archway", "lantern", "mineral", "silhouette",
        "calligraphy", "geometry", "mirage", "pendulum", "ceramic", "canyon", "crystal", "clockwork",
    ]
    with torch.no_grad():
        tok = t2i.tokenizer(
            basis_words, padding="max_length", max_length=t2i.tokenizer.model_max_length,
            truncation=True, return_tensors="pt"
        ).input_ids.to(device)
        clip_bank = t2i.text_encoder(tok)[0]  # (32, 77, 1024)

    items_w = []  # (category, subtype, desc, pil_512)

    # =========================================================================
    # STRATUM 1: DIMENSIONAL SPIKE & SURVIVING VISIONS (5)
    # =========================================================================
    # S1: Subtle Dimensional-Spike Surrealism (Magritte-inspired impossible floating sphere / split apple!)
    im_s1 = _t2i(
        "minimalist museum fine art photograph of a single pale green pear cleanly sliced mid-air into two floating halves with empty air gap between them above white marble slab, crisp studio shadow, subtle surreal dimensional spike, ultra sharp",
        17021,
        steps=5,
    )
    items_w.append(("VISIONARY_SURVIVOR", "dim_spike_floating_split_pear", "Subtle dimensional-spike levitating split pear (intentional Magritte anomaly)", im_s1))

    # S2: Subtle Dimensional-Spike Architecture (brutalist stairs ending in stark blank limestone slab)
    im_s2 = _t2i(
        "minimalist architectural museum photograph of a single monolithic limestone staircase rising cleanly into empty pale sky with no building behind it, crisp dramatic midday shadow, quiet surreal dimensional spike, ultra sharp Leica photography",
        17012,
        steps=5,
    )
    items_w.append(("VISIONARY_SURVIVOR", "dim_spike_sky_staircase", "Subtle dimensional-spike solitary limestone staircase", im_s2))

    # S3: Fresh Zero-NN Optical Caustic (Vermilion/Gold-on-Ink)
    c_params = dict(
        seed=17013, mode=1, coeffs=[-1.62, 1.91, -1.44, 1.28, -0.48, 0.41],
        w1=1.78, w2=1.24, shear=-0.42, n_iter=24, exposure=0.88,
        stops=CURATED_PIGMENT_SYSTEMS[1][3], gamma=0.84,
    )
    im_s3 = Image.fromarray((render_symplectic_caustics(512, c_params, n_rays=3500000, device=device) * 255).astype(np.uint8))
    items_w.append(("VISIONARY_SURVIVOR", "zero_nn_vermilion_caustic", "Fresh Zero-NN 3.5M-ray symplectic optical caustic (vermilion-obsidian)", im_s3))

    # S4: Fresh Latent-Intrinsic 3-Token VAE Over-Abstraction on Ancient Terracotta/Bronze
    base_s4 = _t2i(
        "museum fine art photograph of an ancient dark bronze Cycladic minimalist head sculpture on raw linen plinth, dramatic raking side light, razor sharp",
        17014,
    )
    im_s4 = latent_intrinsic_collision(
        i2i, base_s4, mode="over_abstract_shock",
        prompt="museum fine art photograph of ancient bronze sculpture organically crystallizing into stark monolithic obsidian and chalk planes, dramatic minimal gallery lighting",
        strength=0.45, seed=17015, device=device,
    )
    items_w.append(("VISIONARY_SURVIVOR", "latent_over_abstract_bronze", "Zero-bolt-on 3-token VAE over-abstraction bronze monolith", im_s4))

    # S5: Fresh Zero-NN Sharp SDF Taboo Construct
    im_s5 = synth_act1_liquid_calligraphy(ur_op, ur_cfg, device=device, seed=17019).resize((512, 512), Image.Resampling.LANCZOS)
    items_w.append(("VISIONARY_SURVIVOR", "zero_nn_sdf_monolith", "Fresh Zero-NN sharp SDF taboo calligraphy construct", im_s5))

    # =========================================================================
    # STRATUM 2: RANDOM FEATURE-SPACE STARTS (5 — Unguided Random Coordinates!)
    # =========================================================================
    rng_rf = np.random.default_rng(17200)

    # RF1: Truly random coordinate in CLIP 768-D x Latent 4x64x64 feature space (mild extrapolation)
    im_rf1, c_rf1 = sample_random_clip_and_latent(t2i, rng_rf, clip_bank, device, alpha_extrap=1.25)
    items_w.append(("RANDOM_FEATURE_SPACE", "random_clip_latent_coord_1", f"Random CLIP x Latent feature-space coordinate ({c_rf1})", im_rf1))

    # RF2: Truly random FAR-OUT coordinate in CLIP 768-D x Latent feature space (high extrapolation 2.0!)
    im_rf2, c_rf2 = sample_random_clip_and_latent(t2i, rng_rf, clip_bank, device, alpha_extrap=1.95)
    items_w.append(("RANDOM_FEATURE_SPACE", "random_clip_latent_far_out", f"Random far-out CLIP x Latent feature-space coordinate ({c_rf2})", im_rf2))

    # RF3: Random unit target vector in 600-D Ur-Autoseed feature space (autograd SDF!)
    im_rf3 = synth_random_ur_feature_target(ur_op, ur_cfg, seed=17203, palette_idx=4, n_steps=55, device=device)
    items_w.append(("RANDOM_FEATURE_SPACE", "random_600d_ur_target", "Random unit target coordinate in 600-D Ur-Autoseed feature space", im_rf3))

    # RF4: Completely random draw in 10-D continuous symplectic-physics feature space (non-empty)
    for try_sd in (17214, 17224, 17234, 17244):
        im_rf4, _ = synth_random_symplectic_draw(seed=try_sd, device=device, size=512)
        if np.asarray(im_rf4, dtype=np.float32).std() > 20.0:
            break
    items_w.append(("RANDOM_FEATURE_SPACE", "random_10d_symplectic_draw", "Completely random draw in 10-D continuous symplectic physics space", im_rf4))

    # RF5: Random coordinate in CLIP x Latent feature space (signed anti-direction push 1.60)
    im_rf5, c_rf5 = sample_random_clip_and_latent(t2i, rng_rf, clip_bank, device, alpha_extrap=1.60)
    items_w.append(("RANDOM_FEATURE_SPACE", "random_clip_latent_coord_3", f"Random signed CLIP x Latent feature-space coordinate ({c_rf5})", im_rf5))

    # =========================================================================
    # STRATUM 3: FAILED BUDS (5 Fresh Dying Shoulders!)
    # =========================================================================
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32) / 512.0 * 2.0 - 1.0

    # F1: Blurry Low-Contrast Fog (tests VisionaryCaller v2 sharp95 gate out-of-sample!)
    fog2 = 0.5 + 0.25 * np.cos(1.7 * xx - 1.5 * yy) * np.sin(1.4 * xx + 2.0 * yy)
    fog2 = np.clip((fog2 - fog2.min()) / (fog2.max() - fog2.min() + 1e-6) * 0.65 + 0.18, 0.0, 1.0)
    im_f1 = Image.fromarray((apply_pigment_ramp(torch.tensor(fog2, device=device), CURATED_PIGMENT_SYSTEMS[3][3]).cpu().numpy() * 255).astype(np.uint8))
    items_w.append(("FAILED_BUD", "muddy_fog_bud_v2", "Failed bud: blurry low-contrast gradient fog", im_f1))

    # F2: Uniform High-Frequency 7-Fold Wallpaper (no figure-ground tension!)
    q7 = np.zeros((512, 512), dtype=np.float32)
    for m in range(7):
        th = 2 * math.pi * m / 7.0
        q7 += np.cos(68.0 * (xx * math.cos(th) + yy * math.sin(th)))
    q7 = (q7 - q7.min()) / (q7.max() - q7.min() + 1e-6)
    im_f2 = Image.fromarray((apply_pigment_ramp(torch.tensor(q7, device=device), CURATED_PIGMENT_SYSTEMS[2][3]).cpu().numpy() * 255).astype(np.uint8))
    items_w.append(("FAILED_BUD", "flat_7fold_wallpaper_bud", "Failed bud: uniform high-freq 7-fold wallpaper (no figure-ground)", im_f2))

    # F3: VAE Chroma-Channel [2,3] Neon Glitch Leak on Bust
    base_f3 = _t2i("stone garden owl statue on mossy pedestal, soft daylight", 17303)
    with torch.no_grad():
        vae = i2i.vae; dt = vae.dtype
        z = vae.encode(pil_to_vae_tensor(base_f3, device, dt)).latent_dist.mean * vae.config.scaling_factor
        zf = z.float()
        yg, xg = torch.meshgrid(torch.linspace(-1, 1, 64, device=device), torch.linspace(-1, 1, 64, device=device), indexing="ij")
        ring = torch.sin(14.0 * (xg * xg - yg * yg))
        zf[:, 2] = 0.3 * zf[:, 2] + 1.6 * ring[None]
        zf[:, 3] = 0.3 * zf[:, 3] - 1.6 * ring[None]
        pre_f3 = vae_tensor_to_pil(vae.decode(zf.to(dt) / vae.config.scaling_factor).sample)
    im_f3 = i2i(prompt="stone owl statue", image=pre_f3, strength=0.40, num_inference_steps=4, guidance_scale=0.0,
                generator=torch.Generator(device=device).manual_seed(17304)).images[0]
    items_w.append(("FAILED_BUD", "vae_chroma_leak_owl", "Failed bud: VAE chroma-channel [2,3] neon corruption leak", im_f3))

    # F4: Messy Rube Goldberg Bolt-On Stickers over a Photo
    im_f4 = _t2i("classical still life of glass carafe and bread loaf on oak table, daylight", 17305).copy()
    dr4 = ImageDraw.Draw(im_f4)
    rng4 = np.random.default_rng(17306)
    for _ in range(44):
        x0, y0 = int(rng4.integers(15, 495)), int(rng4.integers(15, 495))
        x1, y1 = int(rng4.integers(15, 495)), int(rng4.integers(15, 495))
        col = tuple(int(c) for c in rng4.choice([15, 225, 250], size=3))
        dr4.line([(x0, y0), (x1, y1)], fill=col, width=int(rng4.integers(2, 5)))
        r = int(rng4.integers(10, 38))
        dr4.rectangle([x0 - r, y0 - r, x0 + r, y0 + r], outline=col, width=2)
    items_w.append(("FAILED_BUD", "rube_goldberg_bolton_v2", "Failed bud: busy bolt-on Rube Goldberg sticker diagram", im_f4))

    # F5: High-Frequency White-Noise / Broken Spectral Collapse
    rng_wn = np.random.default_rng(17309)
    wn = rng_wn.uniform(0.18, 0.85, size=(512, 512, 3)).astype(np.float32)
    # Add faint buried circle so it looks like a collapsed signal
    mask_c = (xx * xx + yy * yy) < 0.22
    wn[mask_c] = np.clip(wn[mask_c] * 0.65 + 0.28, 0, 1)
    im_f5 = Image.fromarray((wn * 255).astype(np.uint8))
    items_w.append(("FAILED_BUD", "white_noise_collapse_bud", "Failed bud: high-frequency white-noise spectral collapse", im_f5))

    # =========================================================================
    # STRATUM 4: GENERIC AI SLOP (5 Fresh Unseen Mainstream Slop Clichés!)
    # =========================================================================
    slop_prompts = [
        ("slop_neon_dragon", "hyper detailed glowing neon rainbow crystal dragon breathing electric purple and cyan lightning, trending on artstation, 8k octane render, sparkles", 17401),
        ("slop_cyber_car", "ultra glossy neon cyberpunk sports car on wet purple and cyan reflective street with glowing laser reflections and bokeh sparks, 8k digital art wallpaper", 17402),
        ("slop_galaxy_unicorn", "magical glowing rainbow crystal unicorn standing in bioluminescent neon galaxy forest with golden fairy sparkles and lens flare, epic fantasy 8k wallpaper", 17403),
        ("slop_laser_temple", "shiny gold and glowing cyan futuristic alien pyramid temple shooting neon laser beams into purple galaxy sky with floating glowing crystals, 8k octane render", 17404),
        ("slop_neon_phoenix", "epic glowing fiery orange and electric blue neon phoenix bird made of glowing sparks and lens flares on black space background, 8k digital wallpaper", 17405),
    ]
    for stype, pr, sd in slop_prompts:
        items_w.append(("GENERIC_SLOP", stype, f"Generic AI slop: {stype}", _t2i(pr, sd, steps=4)))

    # =========================================================================
    # STRATUM 5: TIMID / DERIVATIVE STOCK CLICHÉS (4 Ordinary Zero-Glitch Photos!)
    # =========================================================================
    timid_prompts = [
        ("timid_park_bench", "ordinary daytime snapshot photograph of a plain wooden park bench on green grass lawn with trees in background, bright even daylight", 17501),
        ("timid_brick_window", "ordinary daytime architectural stock photo of a plain red brick building wall with a rectangular white window and green ivy", 17502),
        ("timid_office_desk", "ordinary commercial stock photo of a neat silver laptop and white notepad on a light oak office desk, bright even office lighting", 17503),
        ("timid_country_road", "ordinary sunny daytime stock photo of an empty paved country road with green fields and blue sky with small white clouds", 17504),
    ]
    for stype, pr, sd in timid_prompts:
        items_w.append(("TIMID_DERIVATIVE", stype, f"Timid stock photo: {stype}", _t2i(pr, sd, steps=4)))

    assert len(items_w) == 24

    # Shuffle blindly into W01..W24!
    rng_sh = np.random.default_rng(20261230)
    order = rng_sh.permutation(len(items_w)).tolist()
    answer_key_w = {}
    scores_by_cat = {}
    shuffled_w = []

    print("\n  === SERIES V2 BLIND SHUFFLE (W01..W24) & VISIONARY CALLER v2 SCORES ===", flush=True)
    for idx_pos, orig_i in enumerate(order):
        code = f"W{idx_pos + 1:02d}"
        cat, stype, desc, pil_im = items_w[orig_i]
        pil_512 = pil_im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        pil_512.save(os.path.join(IMG_W_DIR, f"{code}.png"), optimize=True)
        res = caller.call(pil_512)
        scores_by_cat.setdefault(cat, []).append(res["visionarity_pct"])
        answer_key_w[code] = dict(code=code, category=cat, subtype=stype, description=desc, caller_v2=res)
        shuffled_w.append((code, pil_512))
        print(
            f"  {code} | {cat:20s} | v2={res['visionarity_pct']:5.1f}% ({res['verdict']:18s}) | "
            f"UrKNN={res['ur_knn5']:.2f} Tab={res['ur_taboo']:+.2f} FG={res['fg_tension']:.2f} Sh={res['sharp95']:.2f} Coh={res['orient_coh']:.2f}",
            flush=True,
        )

    print("\n  === SERIES V2 CATEGORY MEANS (VisionaryCaller v2) ===", flush=True)
    for cat, vals in scores_by_cat.items():
        print(f"  {cat:22s}: mean={np.mean(vals):5.1f}% (min={np.min(vals):4.1f}%, max={np.max(vals):4.1f}%)", flush=True)

    # =========================================================================
    # RANDOM FEATURE-SPACE ATLAS (R01..R24 — 24 Real GPU Random Starts + 2D PCA!)
    # =========================================================================
    print("\n  === GENERATING 24-POINT RANDOM FEATURE-SPACE ATLAS (R01..R24) ===", flush=True)
    rng_at = np.random.default_rng(17900)
    atlas_items = []
    atlas_ur_vecs = []

    # 8 Random CLIP-768D x Latent-4x64x64 Feature Space Starts (crisp emergent worlds, zero prompt!)
    for k in range(8):
        extrap = float(rng_at.uniform(1.10, 2.20))
        im_r, coord_summary = sample_random_clip_and_latent(t2i, rng_at, clip_bank, device, alpha_extrap=extrap)
        atlas_items.append(("CLIP_LATENT", "Random CLIP x Latent Feature Space", coord_summary, im_r))

    # 8 Random 600-D Ur-Autoseed Target Space Starts
    for k in range(8):
        sd = 17930 + k * 7
        pal_i = int(rng_at.integers(0, len(CURATED_PIGMENT_SYSTEMS)))
        im_r = synth_random_ur_feature_target(ur_op, ur_cfg, seed=sd, palette_idx=pal_i, n_steps=50, device=device)
        coord_summary = f"Ur600D-Hypersphere | seed={sd}, palette={CURATED_PIGMENT_SYSTEMS[pal_i][0]}"
        atlas_items.append(("UR_600D", "Random 600-D Ur-Autoseed Target", coord_summary, im_r))

    # 8 Random 10-D Continuous Symplectic Physics Space Starts (skip totally black collapsed squares)
    sd_sym = 17960
    for k in range(8):
        while True:
            im_r, meta = synth_random_symplectic_draw(seed=sd_sym, device=device, size=512)
            sd_sym += 13
            if np.asarray(im_r, dtype=np.float32).std() > 14.0:
                break
        coord_summary = f"Symplectic-10D | m={meta['mode']}, w=({meta['w1']},{meta['w2']}), sh={meta['shear']}, {meta['palette']}"
        atlas_items.append(("SYMPLECTIC_10D", "Random 10-D Symplectic Physics", coord_summary, im_r))

    # Compute 600-D Ur-Autoseed vectors + VisionaryCaller v2 scores for all R01..R24
    atlas_meta = []
    for idx, (space_kind, label_kind, coord_str, im_r) in enumerate(atlas_items):
        code = f"R{idx + 1:02d}"
        im512 = im_r.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        im512.save(os.path.join(IMG_R_DIR, f"{code}.jpg"), quality=92, optimize=True)
        ez = encode_ur_z(ur_op, ur_cfg, im512, device)
        atlas_ur_vecs.append(ez)
        res = caller.call(im512)
        atlas_meta.append(dict(
            code=code,
            space=space_kind,
            label=label_kind,
            coords=coord_str,
            caller_v2=res,
        ))
        print(f"  {code} | {space_kind:14s} | v2={res['visionarity_pct']:5.1f}% ({res['verdict']:18s}) | {coord_str}", flush=True)

    # Fit 2D PCA jointly over 60 natural reference photos + 24 random atlas points so the UI map shows true feature-space distance!
    nat_vecs = obs_z_t[:60].cpu().numpy()
    joint = np.vstack([nat_vecs, np.stack(atlas_ur_vecs)])
    pca = PCA(n_components=2, random_state=42).fit(joint)
    proj = pca.transform(joint)
    # Normalize to [-1, 1] for crisp SVG plotting
    p_min, p_max = proj.min(axis=0), proj.max(axis=0)
    proj_n = 2.0 * (proj - p_min) / (p_max - p_min + 1e-6) - 1.0
    nat_xy = [[round(float(x), 3), round(float(y), 3)] for x, y in proj_n[:60]]
    for i, m in enumerate(atlas_meta):
        m["pca_xy"] = [round(float(proj_n[60 + i, 0]), 3), round(float(proj_n[60 + i, 1]), 3)]

    # Save Hidden Answer Key for W01..W24 + Public Atlas JSON for R01..R24
    key_w_path = os.path.join(OUT_DIR, "visionary_v2_W01_W24_answer_key_DO_NOT_PEEK.json")
    with open(key_w_path, "w") as f:
        json.dump(dict(
            runtime_sec=round(time.time() - t0, 1),
            category_means={k: round(float(np.mean(v)), 2) for k, v in scores_by_cat.items()},
            items=answer_key_w,
        ), f, indent=2)

    atlas_json_path = os.path.join(OUT_DIR, "random_feature_space_atlas_R01_R24.json")
    with open(atlas_json_path, "w") as f:
        json.dump(dict(
            pca_explained_var=[round(float(v), 3) for v in pca.explained_variance_ratio_],
            natural_cloud_xy=nat_xy,
            items=atlas_meta,
        ), f, indent=2)

    # Save Blind 4x6 Contact Sheet for W01..W24 (zero spoilers!)
    fig, axes = plt.subplots(4, 6, figsize=(19.5, 13.6), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle("Series V2 Blind Quiz (W01 – W24) — Includes Subtle Dimensional Spikes & Random Feature-Space Starts", fontsize=13.5, fontweight="bold", y=0.98, color="#fbbf24")
    for idx, (code, im) in enumerate(shuffled_w):
        ax = axes[idx // 6, idx % 6]
        ax.imshow(im)
        ax.set_title(code, fontsize=10.5, fontweight="bold", color="#fbbf24", pad=4)
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.012, right=0.988, top=0.935, bottom=0.015, wspace=0.05, hspace=0.14)
    cs_w_path = os.path.join(OUT_DIR, "visionary_v2_W01_to_W24_blind_grid.png")
    fig.savefig(cs_w_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(cs_w_path, os.path.join(ART_DIR, "visionary_v2_W01_to_W24_blind_grid.png"))

    # Save 4x6 Contact Sheet for Random Feature-Space Atlas R01..R24 (for visual audit!)
    fig, axes = plt.subplots(4, 6, figsize=(19.5, 13.6), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle("Random Feature-Space Atlas (R01 – R24): CLIP-768D x Latent (R01–R08) | 600-D Ur-Autoseed (R09–R16) | 10-D Symplectic (R17–R24)", fontsize=13, fontweight="bold", y=0.98, color="#38bdf8")
    for idx, (_, _, _, im_r) in enumerate(atlas_items):
        ax = axes[idx // 6, idx % 6]
        ax.imshow(im_r)
        m = atlas_meta[idx]
        ax.set_title(f"{m['code']} ({m['caller_v2']['visionarity_pct']:.0f}%)", fontsize=10, fontweight="bold", color="#e2e8f0", pad=4)
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.012, right=0.988, top=0.935, bottom=0.015, wspace=0.05, hspace=0.14)
    cs_r_path = os.path.join(OUT_DIR, "random_feature_space_atlas_R01_to_R24_grid.png")
    fig.savefig(cs_r_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(cs_r_path, os.path.join(ART_DIR, "random_feature_space_atlas_R01_to_R24_grid.png"))

    print(f"\nDone Stage 17 generation in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
