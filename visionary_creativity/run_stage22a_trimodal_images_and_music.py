"""Stage 22A: Generate Fresh Unseen Images (I01–I16) & Stereo MP3 Music (M01–M16) for the
Unified Tri-Modal Visionary Frontier Set (Image + Music + Text)!

1. **Images (`I01`–`I16`, 16 completely fresh unseen works, 87.5% real frontier, only 2 stealth anchors!):**
     - `IMG_SUBTLE_DIM_SPIKE` (4): Quiet minimalist museum scenes with ONE sharp topological/physical anomaly
     - `IMG_LAYER_CAKE_SDF_OPTICAL` (4): 2 sparse 4-dyad Layer-Cake peeled Constructivist SDF prints (zero
       central-knot clumping!) + 2 fresh Zero-NN optical caustic / quasicrystal hybrids
     - `IMG_HIGH_D_BULGE_RANDOM` (4): Pure random signed extrapolations (1.5–2.2σ) in CLIP-768D × Latent space
     - `IMG_WOODCUT_FUSION` (2): Warm organic forms emerging cleanly out of monochrome horizontal woodcut striations
     - `IMG_STEALTH_ANCHOR` (2): 1 tasteful commercial design cliché + 1 clean ordinary catalog scene (12.5% only!)
   Scored by our verified best Zero-Shot `J1 + J2` (Low-D `Ur-Autoseed` + High-D `1280-D` Semantic Bulge)!

2. **Music (`M01`–`M16`, 16 completely fresh ~12s stereo MP3 pieces, 87.5% real frontier, only 2 stealth anchors!):**
     - `MUS_SUBTLE_DIM_SPIKE` (4): Brand-new quiet grounded compositions with ONE sharp musical spike
       (alien b6/Lydian pivot, 5/4 metric breath fold, microtonal crystal resonance, Phrygian shadow bass)
     - `MUS_LAYER_CAKE_DECONFOUNDED` (4): Driven by the pure domain-deconfounded Layer-Cake innovator laws
       peeled with `confounder_cols` from 965 real Classical/Jazz/Rock works (chromatic tension + rhythmic
       burstiness + silence voids + directed melodic focus!)
     - `MUS_TEXTURED_AND_RANDOM` (4): 2 Textured-Ground Fusion works (striated ostinato + warm lyrical cello/piano)
       + 2 pure unguided random 56-D music feature-space starts!
     - `MUS_HUMAN_MASTER_MIDI` (2): Real 12-second excerpts from classic Debussy & Chopin/Bach MIDIs rendered on
       the EXACT SAME stereo piano/cello synthesizer (zero timbre giveaway — pure blind human benchmark!)
     - `MUS_STEALTH_SLOP` (2): 1 generic corporate I–V–vi–IV elevator loop + 1 chaotic directionless pitch spam!
"""
import gc
import glob
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import soundfile as sf
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
AG_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (REPO_ROOT, AG_ROOT, SH_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from autoseed_graph.layer_cake import layer_cake_fit_binary
from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.visionary_caller import VisionaryCaller
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage10_visionary_universes import (
    DifferentiableSDFCanvas,
    render_symplectic_caustics,
    CURATED_PIGMENT_SYSTEMS,
)
from visionary_creativity.run_stage14_two_act_shoulder_vision import (
    synth_act2_caustic_quasicrystal_hybrid,
)
from visionary_creativity.run_stage15b_latent_intrinsic_and_destructor import (
    latent_intrinsic_collision,
)
from visionary_creativity.run_stage17_series_v2_and_random_space import (
    sample_random_clip_and_latent,
)
from visionary_creativity.run_stage18_shannon_series_v3 import (
    HighDSemanticBulgeJudge,
)
from visionary_creativity.run_stage20_highd_music_layer_cake_and_quiz import (
    FEAT_NAMES_56,
    SR,
    extract_56d_from_notes,
    load_real_950_music_corpus,
    master_mix,
    parse_midi_notes,
    render_pianoroll_thumb,
    synth_voice,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage21_trimodal_visionary")
IMG_I_DIR = os.path.join(OUT_DIR, "images_i")
AUD_M_DIR = os.path.join(OUT_DIR, "audio_m")
THM_M_DIR = os.path.join(OUT_DIR, "thumbs_m")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
for d in (IMG_I_DIR, AUD_M_DIR, THM_M_DIR):
    os.makedirs(d, exist_ok=True)


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(z)))))


def generate_16_fresh_images(device: str):
    print("\n================ STAGE 22A-1: GENERATING 16 FRESH FRONTIER IMAGES (I01–I16) ================", flush=True)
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

    t2i = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=True).to(device)
    i2i = AutoPipelineForImage2Image.from_pipe(t2i)
    t2i.set_progress_bar_config(disable=True); i2i.set_progress_bar_config(disable=True)

    hj = HighDSemanticBulgeJudge(t2i, device=device)
    mu_stock = hj.stock_bank.mean(axis=0, keepdims=True)
    bank_c = hj.stock_bank - mu_stock; bank_c /= (np.linalg.norm(bank_c, axis=1, keepdims=True) + 1e-8)
    loo_sims = [float(np.mean(np.sort(np.delete(bank_c @ bank_c[i], i))[-3:])) for i in range(len(bank_c))]
    stock_med, stock_sd = float(np.median(loo_sims)), float(np.std(loo_sims) + 1e-4)

    def score_j12(pil_im: Image.Image) -> dict:
        r1 = caller_v2.call(pil_im)
        j1 = r1["visionarity_pct"] / 100.0
        vc = hj.embed(pil_im) - mu_stock[0]; vc /= (np.linalg.norm(vc) + 1e-8)
        top3 = float(np.mean(np.sort(bank_c @ vc)[-3:]))
        j2 = sigmoid(1.45 * ((stock_med - top3) / max(stock_sd, 0.08) - 0.85))
        comb = 0.55 * j1 + 0.45 * j2
        return dict(j12_pct=round(comb * 100.0, 1), j1_low_pct=round(j1 * 100.0, 1), j2_high_pct=round(j2 * 100.0, 1), ur_taboo=r1["ur_taboo"], fg_tension=r1["fg_tension"])

    def _t2i(prompt, seed, steps=5):
        return t2i(prompt=prompt, num_inference_steps=steps, guidance_scale=0.0, generator=torch.Generator(device=device).manual_seed(seed)).images[0]

    # CLIP basis for High-D Random Bulges
    basis_words = [
        "basalt", "origami", "telescope", "glacier", "violin", "cathedral", "coral", "pendulum",
        "porcelain", "labyrinth", "eclipse", "mercury", "botanical", "monolith", "prism", "compass",
        "parchment", "obsidian", "fossil", "helix", "archway", "lantern", "mineral", "silhouette",
        "calligraphy", "geometry", "mirage", "ceramic", "canyon", "crystal", "clockwork", "alabaster",
    ]
    with torch.no_grad():
        tok = t2i.tokenizer(basis_words, padding="max_length", max_length=t2i.tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
        clip_bank = t2i.text_encoder(tok)[0]

    # Sparse 4-dyad Layer-Cake SDF generator (using our Stage 19 peeled orthogonal dyads [144, 244, 30, 84]!)
    lc_ids_t = torch.tensor([144, 244, 30, 84], dtype=torch.long, device=device)
    lc_w_t   = torch.tensor([0.419, 0.349, -0.466, 0.433], dtype=torch.float32, device=device)
    lc_w_t   = lc_w_t / lc_w_t.abs().sum()

    def synth_lc4_sdf(seed, pal_idx):
        torch.manual_seed(seed)
        _, _, bg_rgb, stops = CURATED_PIGMENT_SYSTEMS[pal_idx]
        canvas = DifferentiableSDFCanvas(n_bars=22, n_arcs=14, n_cuts=8, palette_rgb=[c for _, c in stops], bg_rgb=bg_rgb, seed=seed).to(device)
        opt = torch.optim.Adam(canvas.parameters(), lr=0.05)
        for _ in range(75):
            opt.zero_grad()
            rgb128 = canvas(128, sharpness=115.0)
            dy, _, _ = ur_op.encode_dyads(rgb128, ur_cfg)
            ez = (dy[0] - ur_cfg["mu_rel"]) / ur_cfg["sd_rel"]
            lc_term = (ez[lc_ids_t] * lc_w_t).sum()
            lum = 0.299 * rgb128[0, 0] + 0.587 * rgb128[0, 1] + 0.114 * rgb128[0, 2]
            gy = lum[1:, :] - lum[:-1, :]; gx = lum[:, 1:] - lum[:, :-1]
            gmag = torch.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2 + 1e-6)
            loc = F.avg_pool2d(gmag[None, None], 16, stride=8)
            fg = loc.std() / (loc.mean() + 1e-5)
            loss = -(2.6 * lc_term + 0.55 * fg) + F.relu(0.16 - rgb128.std()) * 4.0
            loss.backward(); opt.step()
        with torch.no_grad():
            arr = (canvas(512, sharpness=170.0)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        return Image.fromarray(arr)

    items = []
    # 1. Subtle Dimensional Spikes (4)
    for stype, pr, sd in [
        ("spike_levitating_pebble", "minimalist museum photograph of a single smooth black basalt pebble floating cleanly two inches in midair above a flat pale limestone block with crisp empty air shadow below, quiet Magritte stillness, razor sharp", 22011),
        ("spike_horizon_water_bowl", "minimalist gallery studio photograph of a matte white ceramic bowl filled with dark ink whose flat liquid surface tilts impossibly at a twenty-five degree diagonal slope inside the level bowl, soft raking light, sharp", 22012),
        ("spike_mirror_sky_slate", "minimalist fine art photograph of a small round frameless mirror resting on dark grey slate floor reflecting bright blue sky and crisp white clouds inside a dim windowless concrete room, quiet surrealism, ultra sharp", 22013),
        ("spike_twin_branch_fig", "minimalist museum still life photograph of a single purple fig on pale travertine stone with two opposite woody stems growing cleanly from both top and side, crisp raking studio daylight, subtle surreal anomaly", 22014),
    ]:
        items.append(("IMG_SUBTLE_DIM_SPIKE", stype, f"Subtle dimensional spike: {stype}", _t2i(pr, sd, steps=5)))

    # 2. Sparse 4-Dyad Layer-Cake SDF & Optical Worlds (4)
    items.append(("IMG_LAYER_CAKE_SDF_OPTICAL", "lc4_sdf_limestone_viridian", "4-dyad Layer-Cake peeled Constructivist SDF (limestone-viridian-rust)", synth_lc4_sdf(22101, 6)))
    items.append(("IMG_LAYER_CAKE_SDF_OPTICAL", "lc4_sdf_obsidian_gold",      "4-dyad Layer-Cake peeled Constructivist SDF (obsidian-vermilion-gold)", synth_lc4_sdf(22102, 0)))
    c_p = dict(seed=22103, mode=2, coeffs=[-1.75, 1.88, -1.32, 1.62, 0.52, -0.34], w1=1.64, w2=1.42, shear=0.46, n_iter=24, exposure=0.86, stops=CURATED_PIGMENT_SYSTEMS[5][3], gamma=0.84)
    items.append(("IMG_LAYER_CAKE_SDF_OPTICAL", "zero_nn_indigo_amber_caustic", "Fresh Zero-NN 3.5M-ray symplectic optical caustic (indigo-silver-amber)", Image.fromarray((render_symplectic_caustics(512, c_p, n_rays=3500000, device=device) * 255).astype(np.uint8))))
    items.append(("IMG_LAYER_CAKE_SDF_OPTICAL", "zero_nn_cosmos_hybrid_v4", "Fresh Zero-NN caustic × 11-fold quasicrystal lens", synth_act2_caustic_quasicrystal_hybrid(device=device, seed=22104).resize((512, 512), Image.Resampling.LANCZOS)))

    # 3. High-D Random CLIP×Latent Bulges (4 — ZERO human prompts!)
    rng_r = np.random.default_rng(22200)
    for k in range(4):
        im_r, c_str = sample_random_clip_and_latent(t2i, rng_r, clip_bank, device, alpha_extrap=float(rng_r.uniform(1.55, 2.20)))
        items.append(("IMG_HIGH_D_BULGE_RANDOM", f"clip_bulge_v4_{k+1}", f"High-D Random CLIP×Latent bulge ({c_str})", im_r))

    # 4. Textured Woodcut Fusion (2 — Rescued Woodcut-Apples family!)
    for stype, pr_b, pr_w, sd in [
        ("woodcut_citrus_bowl", "still life of warm tangerine oranges on weathered dark wood planks, side light", "surrealist fine art still life of luminous vermilion-orange tangerines emerging organically from crisp monochrome horizontal charcoal woodcut wood grain striations", 22301),
        ("woodcut_ceramic_jug", "hand-thrown ochre pottery pitcher on dark grooved timber wall, raking light", "museum surrealist woodblock print of warm ochre clay pitcher popping out of stark black-and-silver parallel woodcut grain lines", 22302),
    ]:
        bm = _t2i(pr_b, sd, steps=4)
        im_w = latent_intrinsic_collision(i2i, bm, mode="latent_inversion_echo", prompt=pr_w, strength=0.45, seed=sd + 30, device=device)
        items.append(("IMG_WOODCUT_FUSION", stype, f"Textured woodcut fusion: {stype}", im_w))

    # 5. Stealth Calibration Anchors (ONLY 2 = 12.5%!)
    items.append(("IMG_STEALTH_ANCHOR", "stealth_slick_golden_stag", "Stealth design cliché: glowing golden geometric deer in misty teal forest wallpaper",
                  _t2i("slick commercial digital art poster of a glowing golden geometric deer silhouette standing in a misty teal pine forest with light rays, trending wallpaper", 22401, steps=4)))
    items.append(("IMG_STEALTH_ANCHOR", "stealth_stock_bookshelf", "Stealth ordinary stock photo: neat row of hardcover books on plain white shelf",
                  _t2i("ordinary daytime commercial stock photo of a neat row of plain hardcover books standing upright on a white wooden wall shelf, even indoor lighting", 22402, steps=4)))

    assert len(items) == 16
    rng_sh = np.random.default_rng(20261231)
    order = rng_sh.permutation(16).tolist()
    answer_i = {}
    shuffled_i = []
    for pos, orig_i in enumerate(order):
        code = f"I{pos + 1:02d}"
        hyp, stype, desc, pil_im = items[orig_i]
        pil_512 = pil_im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        pil_512.save(os.path.join(IMG_I_DIR, f"{code}.png"), optimize=True)
        sc = score_j12(pil_512)
        answer_i[code] = dict(code=code, hypothesis=hyp, subtype=stype, description=desc, caller_j12=sc)
        shuffled_i.append((code, pil_512))
        print(f"  {code} | {hyp:26s} | J1+J2={sc['j12_pct']:5.1f}% (J1={sc['j1_low_pct']:4.0f}%, J2={sc['j2_high_pct']:4.0f}%) | {stype}", flush=True)

    # Save 4x4 blind contact sheet for mandatory visual audit!
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 13.8), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle("Tri-Modal Visionary Frontier — Images (I01 – I16) — Zero Spoilers", fontsize=13.5, fontweight="bold", y=0.98, color="#fbbf24")
    for idx, (code, im) in enumerate(shuffled_i):
        ax = axes[idx // 4, idx % 4]
        ax.imshow(im); ax.set_title(code, fontsize=11, fontweight="bold", color="#fbbf24", pad=4)
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.015, right=0.985, top=0.935, bottom=0.015, wspace=0.06, hspace=0.14)
    cs_i = os.path.join(OUT_DIR, "trimodal_I01_to_I16_blind_grid.png")
    fig.savefig(cs_i, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(cs_i, os.path.join(ART_DIR, "trimodal_I01_to_I16_blind_grid.png"))

    hj.close(); del t2i, i2i, hj; gc.collect(); torch.cuda.empty_cache()
    return answer_i


def extract_human_midi_excerpt(mid_path: str, start_sec: float = 8.0, dur_sec: float = 12.0) -> list[tuple[float, float, int]]:
    notes = parse_midi_notes(mid_path)
    ex = [(o - start_sec, min(d, dur_sec - (o - start_sec)), p) for o, d, p in notes if start_sec <= o < start_sec + dur_sec - 0.15]
    if len(ex) < 20:
        ex = [(o, min(d, dur_sec - o), p) for o, d, p in notes if 0.0 <= o < dur_sec - 0.15]
    return ex


def generate_16_fresh_music():
    print("\n================ STAGE 22A-2: GENERATING 16 FRESH STEREO MP3 PIECES (M01–M16) ================", flush=True)
    corpus = load_real_950_music_corpus()
    labeled = [i for i, it in enumerate(corpus) if it["is_innovator"] in (0, 1)]
    X_56 = np.stack([corpus[i]["vec"] for i in labeled], axis=0)
    y = np.array([corpus[i]["is_innovator"] for i in labeled], dtype=np.float64)
    doms = [corpus[i]["domain"] for i in labeled]
    dom_cols = np.column_stack([
        np.array([1.0 if d == "Classical" else 0.0 for d in doms]),
        np.array([1.0 if d == "Jazz" else 0.0 for d in doms]),
    ])
    X_58 = np.hstack([X_56, dom_cols])
    sc_58 = StandardScaler().fit(X_58)
    fit_lc_deconf = layer_cake_fit_binary(
        sc_58.transform(X_58), y, val_mode="auto", max_layers=10, per_layer_k=3,
        joint_solve=True, l2_reg=0.5, n_null=119, alpha=0.05,
        hypersphere_compress=False, backtrack=True, confounder_cols=[56, 57], seed=2255,
    )
    sc_all = StandardScaler().fit(np.stack([it["vec"] for it in corpus], axis=0))
    Z_canon = sc_all.transform(np.stack([it["vec"] for it in corpus if it["is_innovator"] == 0], axis=0))

    pieces = []
    # 1. SUBTLE MUSICAL DIMENSIONAL SPIKES (4 — brand-new compositions!)
    # S1: 5/4 Breath Fold Nocturne (calm 4/4 Lydian harp/piano where bar 2 & 4 stretch cleanly to 5/4!)
    dur = 12.2; p_n, c_n = [], []
    t_c = 0.0; st = 0.25
    mel_bars = [
        [67, 71, 74, 78, 74, 71, 67, 62],          # 8 eighths (4/4)
        [69, 73, 76, 81, 78, 76, 73, 69, 66, 64],  # 10 eighths (5/4 subtle breath stretch!)
        [64, 67, 71, 76, 71, 67, 64, 59],          # 8 eighths (4/4)
        [66, 71, 74, 79, 78, 74, 71, 69, 66, 62],  # 10 eighths (5/4 stretch!)
    ]
    roots = [43, 45, 40, 42]
    for bi in range(5):
        bar = mel_bars[bi % 4]
        c_n.append((t_c, len(bar) * st * 0.95, roots[bi % 4], 0.42))
        for k, p in enumerate(bar):
            if t_c + k * st > 11.7: break
            p_n.append((t_c + k * st, st * 1.45, p, 0.46 if k == 0 else 0.34))
        t_c += len(bar) * st
    pieces.append(("MUS_SUBTLE_DIM_SPIKE", "breath_5_4_stretch_nocturne", "Subtle metric breath spike: calm 4/4 Lydian nocturne stretching smoothly into 5/4 every 2nd bar", [(o, d, int(p)) for o, d, p, _ in p_n + c_n], master_mix([synth_voice(p_n, dur, "piano", 0.2), synth_voice(c_n, dur, "cello", -0.25)]), dur))

    # S2: Alien Whole-Tone Pivot Bar inside warm Folk Ballad
    dur = 12.0; r_n, b_n = [], []
    chords2 = [(0.0, [48, 55, 64, 67]), (2.4, [45, 52, 60, 64]), (4.8, [41, 48, 57, 60]), (7.2, [44, 50, 56, 62, 66]), (9.6, [48, 55, 64, 71])]
    for tc, ch in chords2:
        for k, p in enumerate(ch): b_n.append((tc + k * 0.05, 2.25, p, 0.28))
    mel2 = [(0.0, 1.1, 72), (1.2, 1.1, 74), (2.4, 1.5, 76), (4.0, 0.7, 72), (4.8, 1.4, 69), (6.3, 0.8, 72),
            (7.2, 1.1, 74), (8.4, 1.1, 78), (9.6, 2.2, 76)]
    for o, d, p in mel2: r_n.append((o, d, p, 0.54))
    pieces.append(("MUS_SUBTLE_DIM_SPIKE", "wholetone_alien_ballad", "Subtle harmonic spike: warm folk ballad interrupted by one floating whole-tone Ab-aug bar", [(o, d, int(p)) for o, d, p, _ in r_n + b_n], master_mix([synth_voice(r_n, dur, "rhodes", 0.2), synth_voice(b_n, dur, "cello", -0.25)]), dur))

    # S3: Microtonal Crystal Bell Glint inside Minimalist Harp Etude
    dur = 12.0; h_n, bl_n = [], []
    hseq = [57, 64, 69, 71, 76, 71, 69, 64]
    for i in range(44):
        tk = i * 0.26
        if tk > 11.4: break
        h_n.append((tk, 0.45, hseq[i % 8] + (0 if i < 22 else 2), 0.36))
    bl_n.extend([(3.9, 3.5, 74.40, 0.34), (8.3, 3.4, 81.40, 0.30)])
    pieces.append(("MUS_SUBTLE_DIM_SPIKE", "crystal_bell_microtone_harp", "Subtle timbral/microtonal spike: serene harp etude pierced by two +40c bronze bell glints", [(o, d, int(round(p))) for o, d, p, _ in h_n + bl_n], master_mix([synth_voice(h_n, dur, "pluck", 0.2), synth_voice(bl_n, dur, "bell", -0.35)]), dur))

    # S4: Split-Register Bass Shadow (Warm major piano treble vs sudden dark b2/tritone bass pulse)
    dur = 12.0; tr_n, bs_n = [], []
    treb = [(0.0, 0.9, 74), (1.0, 0.9, 78), (2.0, 1.8, 81), (4.0, 0.9, 79), (5.0, 0.9, 78), (6.0, 1.8, 76), (8.0, 0.9, 78), (9.0, 0.9, 81), (10.0, 1.8, 86)]
    bass = [(0.0, 1.9, 50), (2.0, 1.9, 51), (4.0, 1.9, 45), (6.0, 1.9, 44), (8.0, 1.9, 50), (10.0, 1.9, 50)]
    for o, d, p in treb: tr_n.append((o, d, p, 0.50))
    for o, d, p in bass: bs_n.append((o, d, p, 0.44))
    pieces.append(("MUS_SUBTLE_DIM_SPIKE", "split_register_tritone_shadow", "Subtle bass-shadow spike: bright D-major melody shadowed by dark Eb/Ab cello bass steps", [(o, d, int(p)) for o, d, p, _ in tr_n + bs_n], master_mix([synth_voice(tr_n, dur, "piano", 0.25), synth_voice(bs_n, dur, "cello", -0.30)]), dur))

    # 2. DOMAIN-DECONFOUNDED LAYER-CAKE PEELED VISIONS (4)
    for k, (sd, nm, sc_p, tim1, tim2, spd) in enumerate([
        (22601, "lc_deconf_tritone_pulse",   [0, 1, 4, 6, 7, 10, 11], "rhodes", "cello", 0.22),
        (22602, "lc_deconf_lydian_silences", [0, 2, 4, 6, 7, 9, 11],  "piano",  "cello", 0.25),
        (22603, "lc_deconf_dorian_burst",    [0, 2, 3, 5, 6, 9, 10],  "pluck",  "cello", 0.19),
        (22604, "lc_deconf_octatonic_noir",  [0, 1, 3, 4, 6, 7, 9, 10], "piano", "rhodes", 0.23),
    ]):
        rng = np.random.default_rng(sd); dur = 12.0; l_n, b_n = [], []; tc = 0.0; ph = 0
        while tc < 11.2:
            if ph % 3 == 2:
                tc += 0.95; ph += 1; continue  # deliberate silence figure-ground void!
            root = 41 + int(rng.choice([0, 3, 6, 10]))
            b_n.append((tc, 1.45, root, 0.44))
            # Directed melodic arc (LOW contour_rev + HIGH chromatic/tritone + rhythmic burstiness = exact Layer-Cake peeled law!)
            direction = 1 if ph % 2 == 0 else -1
            deg = 1 if direction > 0 else len(sc_p) - 2
            n_g = int(rng.integers(4, 7))
            for j in range(n_g):
                if tc > 11.3: break
                deg = (deg + direction * int(rng.choice([1, 1, 2]))) % len(sc_p)
                p = 60 + sc_p[deg] + (12 if j == n_g - 1 else 0)
                dn = float(rng.choice([spd * 0.65, spd * 1.35, spd * 2.4]))
                l_n.append((tc, dn * 0.92, p, 0.50 if j == 0 else 0.37))
                tc += dn
            ph += 1
        pieces.append(("MUS_LAYER_CAKE_DECONFOUNDED", nm, f"Domain-deconfounded Layer-Cake vision ({nm}): directed melodic arc + tritone/chromatic tension + silence voids", [(o, d, int(p)) for o, d, p, _ in l_n + b_n], master_mix([synth_voice(l_n, dur, tim1, 0.25), synth_voice(b_n, dur, tim2, -0.25)]), dur))

    # 3. TEXTURED-GROUND FUSION (2) + PURE RANDOM MUSIC FEATURE SPACE (2)
    for nm, ost_s, ost_p, mel_p, gtim, mtim in [
        ("tex_woodcut_7_8_cello", 0.18, [52, 59, 52, 58, 59, 52, 59], [(0.4, 2.2, 71), (2.9, 1.9, 74), (5.2, 2.5, 76), (8.0, 1.8, 73), (10.0, 1.8, 71)], "woodblock", "cello"),
        ("tex_plucked_ostinato_piano", 0.17, [48, 55, 51, 55, 48, 55], [(0.7, 1.8, 72), (2.8, 2.0, 75), (5.1, 2.1, 79), (7.5, 1.9, 77), (9.6, 2.1, 74)], "pluck", "piano"),
    ]:
        dur = 12.0; o_n, m_n = [], []; tc = 0.0; k = 0
        while tc < 11.6:
            o_n.append((tc, ost_s * 0.65, ost_p[k % len(ost_p)], 0.24 if k % len(ost_p) == 0 else 0.16))
            tc += ost_s; k += 1
        for o, d, p in mel_p: m_n.append((o, d, p, 0.56))
        pieces.append(("MUS_TEXTURED_GROUND", nm, f"Textured-ground fusion ({nm}): striated rhythmic ground + warm floating melody", [(o, d, int(p)) for o, d, p, _ in o_n + m_n], master_mix([synth_voice(o_n, dur, gtim, -0.35), synth_voice(m_n, dur, mtim, 0.28)]), dur))

    rng_rm = np.random.default_rng(22700)
    for kr in range(2):
        dur = 12.0
        pcs = sorted(rng_rm.choice(12, size=int(rng_rm.integers(5, 8)), replace=False).tolist())
        bstep = float(rng_rm.uniform(0.17, 0.30))
        rprob = float(rng_rm.uniform(0.20, 0.38))
        tim1 = str(rng_rm.choice(["rhodes", "piano", "pluck"]))
        tim2 = str(rng_rm.choice(["cello", "bell", "pad"]))
        v1, v2 = [], []; tc = 0.0; ci = 0
        while tc < 11.4:
            if rng_rm.random() < rprob:
                tc += bstep * 1.5; continue
            ci = (ci + int(rng_rm.choice([-2, -1, 1, 2, 3]))) % len(pcs)
            p = int(rng_rm.choice([48, 60, 72], p=[0.2, 0.55, 0.25])) + pcs[ci]
            dn = bstep * float(rng_rm.choice([0.8, 1.0, 1.5, 2.2]))
            v1.append((tc, dn * 0.9, p, float(rng_rm.uniform(0.35, 0.52))))
            if rng_rm.random() < 0.35:
                v2.append((tc, dn * 1.4, 48 + pcs[(ci + 2) % len(pcs)], 0.28))
            tc += dn
        pieces.append(("MUS_RANDOM_SPACE", f"random_music_v2_{kr+1}", f"Unguided random music feature coordinate #{kr+1} (pcs={pcs}, {tim1}+{tim2})", [(o, d, int(p)) for o, d, p, _ in v1 + v2], master_mix([synth_voice(v1, dur, tim1, 0.25), synth_voice(v2, dur, tim2, -0.25)]), dur))

    # 4. REAL HUMAN MASTERWORK MIDI EXCERPTS (2 — Rendered on the EXACT SAME piano/cello synth!)
    deb_mid = sorted(glob.glob("/home/agy/.gemini/antigravity-cli/scratch/midi_canon/Debussy/*.mid"))[0]
    cho_mid = sorted(glob.glob("/home/agy/.gemini/antigravity-cli/scratch/midi_canon/Chopin/*.mid"))[0]
    for nm, mp, st_s in [("human_master_debussy", deb_mid, 10.0), ("human_master_chopin", cho_mid, 12.0)]:
        ex = extract_human_midi_excerpt(mp, start_sec=st_s, dur_sec=12.0)
        hi = [(o, d, p, 0.44) for o, d, p in ex if p >= 58]
        lo = [(o, d, p, 0.38) for o, d, p in ex if p < 58]
        trks = []
        if hi: trks.append(synth_voice(hi, 12.0, "piano", 0.18))
        if lo: trks.append(synth_voice(lo, 12.0, "piano", -0.18))
        pieces.append(("MUS_HUMAN_MASTER", nm, f"Real human masterwork excerpt ({Path(mp).name}, same synth!)", ex, master_mix(trks), 12.0))

    # 5. STEALTH MUSIC SLOP ANCHORS (ONLY 2 = 12.5%!)
    pop_ch = [[48, 55, 60, 64], [43, 50, 55, 59], [45, 52, 57, 60], [41, 48, 53, 57]]
    pop_n = []
    for bar in range(6):
        ch = pop_ch[bar % 4]
        for sub in range(4):
            for p in ch: pop_n.append((bar * 2.0 + sub * 0.5, 0.43, p, 0.27))
            pop_n.append((bar * 2.0 + sub * 0.5, 0.40, ch[sub % 4] + 12, 0.36))
    pieces.append(("MUS_STEALTH_SLOP", "corporate_pop_loop_v2", "Stealth music cliché: robotic I-V-vi-IV corporate loop", [(o, d, int(p)) for o, d, p, _ in pop_n], master_mix([synth_voice(pop_n, 12.0, "pad", 0.0)]), 12.0))

    rng_s = np.random.default_rng(22999)
    sp_n = [(k * 0.105, 0.09, int(rng_s.integers(40, 88)), 0.42) for k in range(110)]
    pieces.append(("MUS_STEALTH_SLOP", "chromatic_spam_v2", "Stealth music slop: relentless directionless random pitch spam", [(o, d, int(p)) for o, d, p, _ in sp_n], master_mix([synth_voice(sp_n, 12.0, "piano", 0.0)]), 12.0))

    assert len(pieces) == 16
    rng_sh = np.random.default_rng(20261231)
    order = rng_sh.permutation(16).tolist()
    answer_m = {}
    for pos, orig_i in enumerate(order):
        code = f"M{pos + 1:02d}"
        hyp, stype, desc, notes_56, au, dur_s = pieces[orig_i]
        mp3_p = os.path.join(AUD_M_DIR, f"{code}.mp3")
        sf.write(mp3_p, au, SR, format="MP3")
        render_pianoroll_thumb(notes_56, dur_s, os.path.join(THM_M_DIR, f"{code}.png"))

        v56 = extract_56d_from_notes(notes_56)
        if v56 is None: v56 = np.zeros(56)
        z_m = sc_all.transform(v56[None])[0]
        knn5 = float(np.mean(np.sort(np.linalg.norm(Z_canon - z_m[None, :], axis=1) / math.sqrt(56.0))[:5]))
        # Score using deconfounded Layer-Cake (set domain confounders to 0 = neutral!)
        v58 = np.concatenate([v56, np.array([0.0, 0.0])])
        z58 = sc_58.transform(v58[None])[0]
        ids = fit_lc_deconf["active_ids"]
        p_lc = sigmoid(fit_lc_deconf["bias"] + (float(z58[ids] @ fit_lc_deconf["weights"]) if len(ids) else 0.0))
        fg_sil = float(v56[FEAT_NAMES_56.index("fg_silence_tension")])
        ioi_e = float(v56[FEAT_NAMES_56.index("ioi_entropy")])
        iv_e = float(v56[FEAT_NAMES_56.index("iv_entropy")])
        anti = (0.45 if ioi_e < 0.08 else 1.0) * (0.40 if (iv_e > 0.88 and fg_sil < 0.25) else 1.0)
        raw = anti * (0.40 * p_lc + 0.35 * (1.0 - math.exp(-max(0.0, knn5 - 0.55) / 0.65)) + 0.25 * min(1.0, fg_sil / 0.65))
        pct = float(np.clip(100.0 * sigmoid(5.5 * (raw - 0.46)), 5.0, 96.0))
        answer_m[code] = dict(code=code, hypothesis=hyp, subtype=stype, description=desc, caller_pct=round(pct, 1), p_lc_deconf=round(p_lc, 4), knn56=round(knn5, 3), fg_silence=round(fg_sil, 3), file_kb=round(os.path.getsize(mp3_p)/1024.0, 1))
        print(f"  {code} | {hyp:28s} | Caller={pct:5.1f}% (LC={p_lc*100:4.0f}%, kNN56={knn5:.2f}, FG={fg_sil:.2f}) | {os.path.getsize(mp3_p)/1024:.0f}KB | {stype}", flush=True)
    return answer_m


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ans_i = generate_16_fresh_images(device)
    ans_m = generate_16_fresh_music()
    with open(os.path.join(OUT_DIR, "trimodal_images_music_answer_key_DO_NOT_PEEK.json"), "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), images=ans_i, music=ans_m), f, indent=2)
    print(f"\nDone Stage 22A Images (I01-I16) & Music (M01-M16) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
