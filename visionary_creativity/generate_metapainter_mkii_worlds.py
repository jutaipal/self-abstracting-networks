"""Stage 32A: Generate 6 Non-Geometric, Organic, Painterly 512x512 SD-Turbo Neural Worlds (`W1`–`W6`)
for `METAPAINTER MK.II` (1-to-1 mapped to the 6 unsupervised graph communities `G1`–`G6`!).

Uses Stage 29's Norm-Preserving Anti-Stock Spherical Extrapolation (`R = 2.6–3.0` fleeing `e_stock`)
+ Stage 28's Novozhilov Context-Split Polish (zero geometric Bauhaus bars/circles — pure organic,
painterly, atmospheric, botanical, and fluid-ink worlds!).
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch
from diffusers import AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (REPO_ROOT, SH_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from visionary_creativity.run_stage25_subtractive_and_stereotypic_visions import encode_prompt_embeds
from visionary_creativity.run_stage29_true_latent_iad_and_long_vector import (
    build_anti_stock_visionary_embed,
    run_sd_turbo_denoising,
)
from visionary_creativity.visual_perceptual_audits import (
    apply_novozhilov_context_split_polish,
    segment_visual_contexts,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage32_metapainter_mkii")
W_DIR = os.path.join(OUT_DIR, "worlds")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(W_DIR, exist_ok=True)

WORLD_SPECS = [
    dict(
        id="W1", pot="G1", name="Bioluminescent Ink Flora",
        host="underwater sea plants and drifting jellyfish in deep dark ocean water",
        vision="expressive fine art oil painting and luminous wet ink wash of swirling bioluminescent deep-sea botanical tendrils, crimson and cyan translucent blossoms floating in velvety abyssal indigo currents, rich painterly impasto brushwork, museum canvas, zero geometry",
        R=2.8, seeds=[3211, 3212, 3213],
    ),
    dict(
        id="W2", pot="G2", name="Morandi Botanical Chiaroscuro",
        host="wild poppy flowers and dried branches in an earthen clay jug on a dark wooden table",
        vision="poetic Giorgio Morandi and Dutch Golden Age painterly oil still life of asymmetrical wild scarlet poppies and organic wind-bent branches rising from matte stoneware against vast quiet warm umber plaster shadow, soft expressive brushwork, museum painting",
        R=2.7, seeds=[3221, 3222, 3223],
    ),
    dict(
        id="W3", pot="G3", name="Turner Tempest Nocturne",
        host="dramatic ocean waves crashing under dark storm clouds at twilight",
        vision="visionary J.M.W. Turner romantic oil painting of turbulent slate-indigo ocean swells breaking beneath swirling storm clouds pierced by a molten golden-amber shaft of twilight mist, thick expressive impasto palette knife brushstrokes, museum masterpiece",
        R=2.8, seeds=[3231, 3232, 3233],
    ),
    dict(
        id="W4", pot="G4", name="Sumi-e Ink Crane in Rain",
        host="a graceful heron wading in misty water among reeds during rain",
        vision="masterful East Asian sumi-e wet-on-wet ink wash painting on textured handmade mulberry paper of a windswept white crane among sweeping calligraphic reed stalks in misty diagonal rain with delicate shimmering gold-leaf flecks, organic brushwork",
        R=2.8, seeds=[3241, 3242, 3243],
    ),
    dict(
        id="W5", pot="G5", name="Nordic Silver Mist Fjord",
        host="calm mountain lake surrounded by soft white fog and distant pine silhouettes",
        vision="ethereal Scandinavian atmospheric oil and watercolor painting of vast luminous silver-pearl morning mist hovering over glass-still pale slate water with faint wind-softened pine ridges receding into calm negative space, poetic fine art canvas",
        R=2.6, seeds=[3251, 3252, 3253],
    ),
    dict(
        id="W6", pot="G6", name="Amber Cloud Archipelago",
        host="dramatic sunlit clouds floating above distant sunlit cliffs and warm sea",
        vision="luminous impressionist and symbolist oil painting of towering warm ochre, rose-gold, and cerulean cumulus clouds drifting over dreamy misty coastal cliffs and glowing golden water reflections, rich multi-bristle oil brushwork, museum canvas",
        R=2.8, seeds=[3261, 3262, 3263],
    ),
]


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 32A: GENERATING 6 ORGANIC NEURAL WORLDS FOR METAPAINTER MK.II on {device} ===", flush=True)

    t2i = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=(torch.float16 if device == "cuda" else torch.float32),
        variant=("fp16" if device == "cuda" else None),
        local_files_only=True,
    ).to(device)
    t2i.set_progress_bar_config(disable=True)

    stock_prompts = [
        "ordinary generic commercial stock photograph, everyday realistic DSLR snapshot, neutral plain catalog photography",
        "standard shutterstock editorial photo, ordinary everyday scene, natural realistic commercial stock photography",
        "plain realistic everyday product and nature stock photo, standard camera lighting, typical commercial photography",
    ]
    e_stock = np.mean([encode_prompt_embeds(t2i, p)[0].float().cpu().numpy() for p in stock_prompts], axis=0)

    # Generate 3 candidates per world so we can visually inspect and pick the absolute best 6!
    fig, axes = plt.subplots(6, 3, figsize=(12.6, 22.0), dpi=120)
    fig.patch.set_facecolor("#1d201b")
    fig.suptitle("Stage 32A: 6 Organic Painterly Neural Worlds (3 Seeds Each for Visual Audit)", fontsize=14, fontweight="bold", color="#f2e8cf", y=0.992)

    meta = []
    for r, sp in enumerate(WORLD_SPECS):
        e_h = encode_prompt_embeds(t2i, sp["host"])[0].float().cpu().numpy()
        e_v = encode_prompt_embeds(t2i, sp["vision"])[0].float().cpu().numpy()
        e_cur = build_anti_stock_visionary_embed(e_h, e_v, e_stock, vector_length_R=sp["R"], anti_stock_push=0.88)
        pe = torch.from_numpy(e_cur).unsqueeze(0).to(device=device, dtype=t2i.unet.dtype)
        for c, sd in enumerate(sp["seeds"]):
            gen = torch.Generator(device=device).manual_seed(sd)
            z_T = torch.randn((1, 4, 64, 64), generator=gen, device=device, dtype=t2i.unet.dtype)
            im_raw = run_sd_turbo_denoising(t2i, [pe] * 4, z_T, num_steps=4)
            im = apply_novozhilov_context_split_polish(im_raw)
            fname = f"{sp['id']}_s{sd}.png"
            im.save(os.path.join(W_DIR, fname))
            axes[r, c].imshow(im)
            axes[r, c].set_title(f"{sp['id']} ({sp['pot']}) {sp['name']} | seed={sd}", fontsize=9.2, fontweight="bold", color="#e8dcbe", pad=4)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if c == 0:
                # Default copy to Wx.png (will overwrite if another seed wins visual audit!)
                im.save(os.path.join(W_DIR, f"{sp['id']}.png"))
                seg = segment_visual_contexts(im, size=128)
                # Compute compact 16x16 pocket cost map so browser B·NEST knows exact structural pockets of each neural world!
                p16 = np.asarray(
                    Image.fromarray((seg["pocket_cost_map"] * 255).astype(np.uint8)).resize((16, 16), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                # Extract mean dominant RGB tones for unified bristle harmonization!
                arr = np.asarray(im.resize((128, 128)), dtype=np.float32)
                mean_rgb = [int(round(v)) for v in arr.mean(axis=(0, 1))]
                hi_rgb = [int(round(v)) for v in np.percentile(arr.reshape(-1, 3), 88, axis=0)]
                lo_rgb = [int(round(v)) for v in np.percentile(arr.reshape(-1, 3), 14, axis=0)]
                meta.append(dict(
                    id=sp["id"], pot=sp["pot"], name=sp["name"], chosen_seed=sd,
                    img_rel=f"worlds/{sp['id']}.png",
                    mean_rgb=mean_rgb, hi_rgb=hi_rgb, lo_rgb=lo_rgb,
                    pocket_cost_16=[[round(float(x), 2) for x in row] for row in p16],
                ))
        print(f"  Generated {sp['id']} ({sp['name']}) x3 seeds", flush=True)

    plt.subplots_adjust(left=0.02, right=0.98, top=0.972, bottom=0.01, wspace=0.06, hspace=0.18)
    cand_p = os.path.join(OUT_DIR, "stage32a_worlds_candidates.png")
    fig.savefig(cand_p, dpi=120)
    plt.close(fig)
    with open(os.path.join(OUT_DIR, "worlds_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"STAGE 32A DONE in {time.time() - t0:.1f}s -> {cand_p}", flush=True)

    del t2i
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
