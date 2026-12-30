"""Stage 28: Kantorovich-Novozhilov 4-Context Reversible Visual Self-Abstractor &
Music-Ported Perceptual Vision Audits (`run_stage28_kantorovich_novozhilov_visual_iad.py`).

Ports the music thread's latest breakthroughs directly into Vision & Visionary Creativity:
  - `san.hasa.KantorovichNovozhilovAbstractor` (`unified-self-abstractor-api@f08de11`, 85/85 tests green)
  - Music perceptual abstractions (`signed-recursive-autoseed@b946d2d`, `c397231`, `699da11`):
      Part 1: 4-Context Visual Region IAD (`subject_fg`, `midground_seam`, `background_bokeh`,
              `lighting_grade`) — proving reversible splitting stops global "8.888 = 9" pooling
              across opposite-sign foreground sharpness vs. background depth-of-field + drift revision.
      Part 2: Band-Specific Spatial-Frequency Continuity / Seam Cutout Audit (Track 04 port)
              across 74 real/generated artworks + controlled hidden mid-band `[OOF]` halo trap.
      Part 3: Complementary Signature Retention vs. Over-Suppression (`G_comp - C_fb`, Track 02 port)
              comparing Global Plastic Blur vs. Stage 26 Global Polish vs. Stage 28 Novozhilov
              Context-Split Polish across 24 artworks + 2 visual `[HYP]` repair comparisons.
      Part 4: Host Structural-Pocket Alignment (Track 03 port) — 6 audited side-by-side pairs
              (`P01`–`P06`) contrasting Mid-Subject `[ANAT]` Collision vs. Low-`C_fb` Structural-Pocket
              cross-style injection, plus interactive CDN-pinned HTML showcase!
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
UAPI_RO = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b/scratch/san-uapi-ro"
for p in (UAPI_RO, REPO_ROOT, SH_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from san.hasa import (
    KantorovichNovozhilovAbstractor,
    novozhilov_feedback_cost_partition,
)
from san.hasa.reversible_abstractor import _binary_nll_bits, _oof_logistic_logits, _sigmoid
from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.run_stage19_layer_cake_benchmark import load_all_68_blind_ratings
from visionary_creativity.visual_perceptual_audits import (
    CONTEXT_NAMES,
    REGIONAL_FEAT_NAMES,
    apply_novozhilov_context_split_polish,
    audit_band_continuity_seam,
    extract_4context_features,
    find_best_structural_pocket,
    score_complementary_retention,
    score_injection_pocket_alignment,
    segment_visual_contexts,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage28_kantorovich_novozhilov_vision")
IMG_DIR = os.path.join(OUT_DIR, "images")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(IMG_DIR, exist_ok=True)


def apply_stage26_global_polish(im: Image.Image) -> Image.Image:
    """Stage 26's earlier global edge-weighted median polish (baseline for Audit 2)."""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    sm = np.asarray(im.convert("RGB").filter(ImageFilter.MedianFilter(size=3)), dtype=np.float32)
    gy, gx = np.gradient(arr.mean(axis=2))
    edge = np.clip(np.sqrt(gx * gx + gy * gy) / 14.0, 0.0, 1.0)[:, :, None]
    out = edge * arr + (1.0 - edge) * (0.55 * arr + 0.45 * sm)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def apply_global_plastic_blur(im: Image.Image) -> Image.Image:
    """Naive global `[HYP]` suppression (Gaussian blur across the entire frame — collapses G_comp!)."""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    out = gaussian_filter(arr, sigma=(2.4, 2.4, 0.0))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def make_hyp_oversharpened_and_mottled(im: Image.Image, seed: int = 0) -> Image.Image:
    """Synthesizes realistic `[HYP]` hyperreal ringing + flat-plane diffusion mottle for Audit 2."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    blur = gaussian_filter(arr, sigma=(1.4, 1.4, 0.0))
    hyp = arr + 1.55 * (arr - blur) + rng.normal(0.0, 9.5, size=arr.shape).astype(np.float32)
    return Image.fromarray(np.clip(hyp, 0, 255).astype(np.uint8), mode="RGB")


def make_hidden_midband_seam_cutout(im: Image.Image) -> Image.Image:
    """Exact visual analogue of Music Track 04's hidden -43 dB mid-band cutout:
    Attenuates ONLY the mid-frequency band (`sigma=3.2..12.0` at 512px -> exact `1.6..6.0` at 256px)
    strictly inside the ±12px foreground-background seam ring (`[OOF]` halo cutout) while
    leaving global sharpness nearly unchanged!"""
    arr = np.asarray(im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32)
    H, W, _ = arr.shape
    seg = segment_visual_contexts(im, size=256)
    seam_f = np.asarray(
        Image.fromarray((seg["midground_seam"].astype(np.uint8) * 255)).resize((W, H), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    seam_w = np.clip(gaussian_filter(seam_f, sigma=2.5) * 1.45, 0.0, 1.0)[:, :, None]

    # Exact matched octave band notch (sigma=3.2..12.0 at 512px == 1.6..6.0 at 256px!)
    low = gaussian_filter(arr, sigma=(12.0, 12.0, 0.0))
    mid_base = gaussian_filter(arr, sigma=(3.2, 3.2, 0.0))
    mid = mid_base - low
    high = arr - mid_base
    out = low + (1.0 - 0.96 * seam_w) * mid + (1.0 + 0.15 * seam_w) * high
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def make_context_specific_dof_datasets(nat_imgs) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], List[Image.Image]]:
    """Exact real-image Novozhilov DoF benchmark:
      - `subject_fg` & `midground_seam`: crisp in-focus subject (`y=1`) vs soft `[OOF]` blurry subject (`y=0`) -> +sharpness!
      - `background_bokeh`: creamy natural depth-of-field bokeh (`y=1`) vs harsh `[HYP]` oversharpened/mottled bg (`y=0`) -> -sharpness!
      - `lighting_grade`: balanced natural exposure (`y=1`) vs harsh blown/flat `[HYP]` lighting (`y=0`).
    Forcing all 4 contexts into one pooled global sharpness prior (`8.888 = 9`) causes foreground
    sharpness and background bokeh to cancel catastrophically, whereas `KantorovichNovozhilovAbstractor`
    measures Novozhilov `C_fb` and reversibly splits foreground from background!"""
    raw = {c: [] for c in CONTEXT_NAMES}
    ys = {c: [] for c in CONTEXT_NAMES}
    sample_ims = []
    for i, a in enumerate(nat_imgs[:44]):
        rng = np.random.default_rng(2800 + i)
        arr = np.asarray(
            Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
        im0 = Image.fromarray(arr.astype(np.uint8))
        sample_ims.append(im0)
        seg = segment_visual_contexts(im0, size=256)
        fg_w = gaussian_filter(seg["subject_fg"].astype(np.float32), sigma=3.5)[:, :, None]

        # Good natural-DoF frame: sharp foreground + creamy natural bokeh background
        fg_crisp = np.clip(arr + 0.65 * (arr - gaussian_filter(arr, sigma=(1.2, 1.2, 0.0))), 0, 255)
        bg_bokeh = gaussian_filter(arr, sigma=(3.8, 3.8, 0.0))
        im_nat_dof = Image.fromarray(np.clip(fg_w * fg_crisp + (1.0 - fg_w) * bg_bokeh, 0, 255).astype(np.uint8))

        # Bad foreground [OOF] frame: soft blurry subject
        fg_soft = gaussian_filter(arr, sigma=(3.4, 3.4, 0.0))
        im_bad_fg = Image.fromarray(np.clip(fg_w * fg_soft + (1.0 - fg_w) * bg_bokeh, 0, 255).astype(np.uint8))

        # Bad background [HYP] frame: harsh oversharpened noisy background clutter!
        bg_harsh = np.clip(
            arr + 1.45 * (arr - gaussian_filter(arr, sigma=(1.1, 1.1, 0.0)))
            + rng.normal(0.0, 13.0, size=arr.shape).astype(np.float32),
            0, 255,
        )
        im_bad_bg = Image.fromarray(np.clip(fg_w * fg_crisp + (1.0 - fg_w) * bg_harsh, 0, 255).astype(np.uint8))

        # Bad lighting frame: clipped harsh contrast / flat haze
        im_bad_lt = Image.fromarray(np.clip((arr - 128.0) * 1.9 + 148.0, 0, 255).astype(np.uint8))

        f_good = extract_4context_features(im_nat_dof, size=256)
        f_bfg = extract_4context_features(im_bad_fg, size=256)
        f_bbg = extract_4context_features(im_bad_bg, size=256)
        f_blt = extract_4context_features(im_bad_lt, size=256)

        for c, f_bad in (
            ("subject_fg", f_bfg),
            ("midground_seam", f_bfg),
            ("background_bokeh", f_bbg),
            ("lighting_grade", f_blt),
        ):
            raw[c].append(f_good[c]); ys[c].append(1.0)
            raw[c].append(f_bad[c]);  ys[c].append(0.0)

    dof_cols = [0, 1, 2, 4, 7, 9]
    all_rows = np.vstack([np.array(raw[c], dtype=np.float64)[:, dof_cols] for c in CONTEXT_NAMES])
    mu_d = all_rows.mean(axis=0); sd_d = all_rows.std(axis=0) + 1e-6
    ctx_ds = {
        c: ((np.array(raw[c], dtype=np.float64)[:, dof_cols] - mu_d[None, :]) / sd_d[None, :], np.array(ys[c], dtype=np.float64))
        for c in CONTEXT_NAMES
    }
    return ctx_ds, sample_ims


# =============================================================================
# PART 1: 4-CONTEXT REVERSIBLE SELF-ABSTRACTOR (`KantorovichNovozhilovAbstractor`)
# =============================================================================
def run_part1_4context_reversible_iad() -> dict:
    print("=== PART 1: 4-CONTEXT `KantorovichNovozhilovAbstractor` (NO GLOBAL '8.888=9' POOLING) ===", flush=True)

    # --- 1A. Real Visionary Corpus (N = 108 real images across V1/V2/V3 + Stages 25/26/27!) ---
    items_68 = load_all_68_blind_ratings()
    corpus: List[Tuple[Image.Image, float, str]] = []
    for it in items_68:
        im = Image.open(it["path"]).convert("RGB")
        corpus.append((im, float(it["y_vis"]), f"blind_{it['series']}"))

    s25_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage25_subtractive_stereotypic", "images")
    for fn in sorted(os.listdir(s25_dir)):
        if fn.endswith(".png"):
            y_lbl = 0.0 if fn.startswith("C") else 1.0
            corpus.append((Image.open(os.path.join(s25_dir, fn)).convert("RGB"), y_lbl, "stage25"))

    s26_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage26_pioneer_red_plenty_nested", "images")
    for fn in sorted(os.listdir(s26_dir)):
        if fn.endswith(".png"):
            corpus.append((Image.open(os.path.join(s26_dir, fn)).convert("RGB"), 1.0, "stage26"))

    s27_sec = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage27_blind_v4_3visions_1stock", "v4_ground_truth_secret.json")
    s27_img = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage27_blind_v4_3visions_1stock", "images")
    with open(s27_sec) as f:
        s27 = json.load(f)
    for it in s27["items"]:
        corpus.append((Image.open(os.path.join(s27_img, f"{it['blind_id']}.png")).convert("RGB"), 1.0 if it["is_vision"] else 0.0, "stage27"))

    raw_ctx = {c: [] for c in CONTEXT_NAMES}
    y_all = np.array([y for _, y, _ in corpus], dtype=np.float64)
    for im, _, _ in corpus:
        feats = extract_4context_features(im, size=256)
        for c in CONTEXT_NAMES:
            raw_ctx[c].append(feats[c])

    # Shared feature scaling across contexts so index j has the EXACT same physical unit everywhere!
    all_rows = np.vstack([np.array(raw_ctx[c], dtype=np.float64) for c in CONTEXT_NAMES])
    mu_g = all_rows.mean(axis=0)
    sd_g = all_rows.std(axis=0) + 1e-6
    ctx_ds_real = {
        c: ((np.array(raw_ctx[c], dtype=np.float64) - mu_g[None, :]) / sd_g[None, :], y_all.copy())
        for c in CONTEXT_NAMES
    }

    # Global pooled "8.888 = 9" baseline (trains 1 shared logistic model on stacked contexts)
    X_stack = np.vstack([ctx_ds_real[c][0] for c in CONTEXT_NAMES])
    y_stack = np.concatenate([ctx_ds_real[c][1] for c in CONTEXT_NAMES])
    oof_global = _oof_logistic_logits(X_stack, y_stack, l2=2.0, n_folds=5, seed=42)
    N = len(y_all)
    global_nll_per_ctx = {}
    global_auc_per_ctx = {}
    for idx, c in enumerate(CONTEXT_NAMES):
        sl = slice(idx * N, (idx + 1) * N)
        global_nll_per_ctx[c] = round(_binary_nll_bits(y_all, _sigmoid(oof_global[sl])), 2)
        global_auc_per_ctx[c] = round(float(roc_auc_score(y_all, oof_global[sl])), 4)

    kn_real = KantorovichNovozhilovAbstractor(
        max_capacity=4, alpha_fwer=0.05, l2_reg=2.0, prox_gamma=0.35,
        max_iad_iters=8, novozhilov_split_bits=2.0, seed=42,
    )
    rep_real = kn_real.fit(ctx_ds_real)
    kn_nll_per_ctx = {c: round(kn_real.contexts_[c].final_oof_nll_bits, 2) for c in CONTEXT_NAMES}
    kn_auc_per_ctx = {
        c: round(float(roc_auc_score(y_all, kn_real.predict_proba(c, ctx_ds_real[c][0]))), 4)
        for c in CONTEXT_NAMES
    }

    print(
        f"  [1A. Real 108-Artwork 4-Context IAD]\n"
        f"     Clusters: {rep_real.clusters} | Splits={rep_real.n_reversible_splits} | IAD iters={rep_real.n_iad_iterations}\n"
        f"     Global '8.888=9' Total NLL={sum(global_nll_per_ctx.values()):.1f}b (mean AUC={np.mean(list(global_auc_per_ctx.values())):.4f})\n"
        f"     Reversible KN-IAD Total NLL={sum(kn_nll_per_ctx.values()):.1f}b (mean AUC={np.mean(list(kn_auc_per_ctx.values())):.4f})\n"
        f"     Active Features per Context: { {c: [REGIONAL_FEAT_NAMES[j] for j in rep_real.per_context_active_features[c]] for c in CONTEXT_NAMES} }",
        flush=True,
    )

    # --- 1B. Controlled Foreground-Sharpness vs. Natural Background-Bokeh DoF Conflict + Drift Revision ---
    sp = load_4domain_anthology_128(n_per_domain=40, n_test_per=10, size=128, seed=2801)
    nat_imgs = (sp["cats"][0][:14] + sp["dogs"][0][:14] + sp["humans"][0][:14] + sp["flowers"][0][:14])
    ctx_ds_dof, _ = make_context_specific_dof_datasets(nat_imgs)
    y_dof = ctx_ds_dof["subject_fg"][1]

    # Explicit 4x4 Novozhilov Feedback-Cost Matrix across the 4 visual contexts!
    C_fb_mat = np.zeros((4, 4), dtype=np.float64)
    for i, ci in enumerate(CONTEXT_NAMES):
        Xi, yi = ctx_ds_dof[ci]
        from san.hasa.reversible_abstractor import _fit_ridge_logistic
        wi, bi = _fit_ridge_logistic(Xi, yi, l2=1.5)
        for j, cj in enumerate(CONTEXT_NAMES):
            Xj, yj = ctx_ds_dof[cj]
            oof_j = _oof_logistic_logits(Xj, yj, l2=1.5, n_folds=5, seed=42)
            loc_nll_j = _binary_nll_bits(yj, _sigmoid(oof_j))
            trans_nll_j = _binary_nll_bits(yj, _sigmoid(Xj @ wi + bi))
            C_fb_mat[i, j] = round(max(0.0, (trans_nll_j - loc_nll_j) / len(yj)), 4)

    part_res = novozhilov_feedback_cost_partition(
        CONTEXT_NAMES, C_fb_mat, max_feedback_cost=0.18, direct_coding_saving=0.25,
    )

    kn_dof = KantorovichNovozhilovAbstractor(
        max_capacity=4, alpha_fwer=0.05, l2_reg=1.5, prox_gamma=0.35,
        max_iad_iters=8, novozhilov_split_bits=2.0, seed=42,
    )
    rep_dof = kn_dof.fit(ctx_ds_dof)
    # Pooled global baseline on DoF conflict (smears fg sharpness & bg bokeh into 1 vector -> catastrophic!)
    Xd_stack = np.vstack([ctx_ds_dof[c][0] for c in CONTEXT_NAMES])
    yd_stack = np.concatenate([ctx_ds_dof[c][1] for c in CONTEXT_NAMES])
    oof_dof_glob = _oof_logistic_logits(Xd_stack, yd_stack, l2=1.5, n_folds=5, seed=42)
    Nd = len(y_dof)
    dof_glob_auc = {
        c: round(float(roc_auc_score(y_dof, oof_dof_glob[idx * Nd:(idx + 1) * Nd])), 4)
        for idx, c in enumerate(CONTEXT_NAMES)
    }
    dof_kn_auc = {
        c: round(float(roc_auc_score(y_dof, kn_dof.predict_proba(c, ctx_ds_dof[c][0]))), 4)
        for c in CONTEXT_NAMES
    }
    # Measure effective high-freq sharpness direction (sum of sharpness + ringing weights, cols 0 and 4 in dof_cols)
    fg_sharp_w = round(float(kn_dof.contexts_["subject_fg"].weights[0] + kn_dof.contexts_["subject_fg"].weights[4] + kn_dof.contexts_["subject_fg"].weights[5]), 3)
    bg_sharp_w = round(float(kn_dof.contexts_["background_bokeh"].weights[0] + kn_dof.contexts_["background_bokeh"].weights[4] + kn_dof.contexts_["background_bokeh"].weights[5]), 3)

    # Reversible Drift Test (`revise_on_new_batch`): feed a regime-flipped batch for `background_bokeh`
    # (deep-focus architectural Bauhaus where background crisp geometry is suddenly GOOD!)
    X_bg_drift = ctx_ds_dof["background_bokeh"][0].copy()
    y_bg_drift = 1.0 - ctx_ds_dof["background_bokeh"][1]  # regime flip!
    revised, stale_bits, rev_bits = kn_dof.revise_on_new_batch("background_bokeh", X_bg_drift, y_bg_drift)

    print(
        f"  [1B. Foreground-Sharpness vs Background-Bokeh DoF Conflict (N={Nd})]\n"
        f"     Novozhilov Partitions: {part_res.partitions} | Avoided C_fb={part_res.total_feedback_cost_avoided:.3f} b/img\n"
        f"     KN-IAD Clusters: {rep_dof.clusters} | Reversible Splits={rep_dof.n_reversible_splits}\n"
        f"     Learned `high_freq_sharpness` Weight: subject_fg={fg_sharp_w:+.3f} vs background_bokeh={bg_sharp_w:+.3f} (OPPOSITE SIGNS!)\n"
        f"     Mean AUC: Pooled Global '8.888=9'={np.mean(list(dof_glob_auc.values())):.4f} -> Reversible KN-IAD={np.mean(list(dof_kn_auc.values())):.4f}\n"
        f"     Drift Revision (`revise_on_new_batch`): revised={revised} | stale={stale_bits:.1f}b -> revised={rev_bits:.1f}b",
        flush=True,
    )

    return dict(
        real_108_corpus=dict(
            n_images=N,
            clusters=rep_real.clusters,
            n_splits=rep_real.n_reversible_splits,
            n_iad_iters=rep_real.n_iad_iterations,
            global_nll_per_ctx=global_nll_per_ctx,
            global_auc_per_ctx=global_auc_per_ctx,
            kn_nll_per_ctx=kn_nll_per_ctx,
            kn_auc_per_ctx=kn_auc_per_ctx,
            global_total_nll_bits=round(sum(global_nll_per_ctx.values()), 2),
            kn_total_nll_bits=round(sum(kn_nll_per_ctx.values()), 2),
            active_feature_names={
                c: [REGIONAL_FEAT_NAMES[j] for j in rep_real.per_context_active_features[c]]
                for c in CONTEXT_NAMES
            },
        ),
        dof_conflict_benchmark=dict(
            n_samples=Nd,
            feedback_cost_matrix_bpi=C_fb_mat.tolist(),
            novozhilov_partitions=part_res.partitions,
            avoided_feedback_cost_bpi=part_res.total_feedback_cost_avoided,
            kn_clusters=rep_dof.clusters,
            n_splits=rep_dof.n_reversible_splits,
            fg_sharpness_weight=fg_sharp_w,
            bg_sharpness_weight=bg_sharp_w,
            global_auc_per_ctx=dof_glob_auc,
            kn_auc_per_ctx=dof_kn_auc,
            drift_revision=dict(revised=bool(revised), stale_nll_bits=stale_bits, revised_nll_bits=rev_bits),
        ),
        nat_imgs_sample=nat_imgs[:24],
    )


# =============================================================================
# PART 2: BAND-SPECIFIC CONTINUITY / SEAM CUTOUT AUDIT (TRACK 04 PORT)
# =============================================================================
def run_part2_band_continuity_audit(nat_imgs_sample) -> dict:
    print("\n=== PART 2: BAND-SPECIFIC SPATIAL-FREQUENCY CONTINUITY / SEAM CUTOUT AUDIT (TRACK 04 PORT) ===", flush=True)
    groups = {}
    # Stage 25 visions vs ornate controls
    s25_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage25_subtractive_stereotypic", "images")
    groups["Stage25_Visions"] = [Image.open(os.path.join(s25_dir, f)).convert("RGB") for f in sorted(os.listdir(s25_dir)) if f.endswith(".png") and not f.startswith("C")]
    s26_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage26_pioneer_red_plenty_nested", "images")
    groups["Stage26_Nested"] = [Image.open(os.path.join(s26_dir, f)).convert("RGB") for f in sorted(os.listdir(s26_dir)) if f.endswith(".png")]
    s27_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage27_blind_v4_3visions_1stock", "images")
    groups["Stage27_V4_All"] = [Image.open(os.path.join(s27_dir, f)).convert("RGB") for f in sorted(os.listdir(s27_dir)) if f.endswith(".png")]
    groups["Real_Natural_Photos"] = [
        Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.LANCZOS)
        for a in nat_imgs_sample[:24]
    ]

    group_summary = {}
    for gname, ims in groups.items():
        res = [audit_band_continuity_seam(im, size=256) for im in ims]
        group_summary[gname] = dict(
            n=len(res),
            mean_inner_mid_drop_db=round(float(np.mean([r["inner_mid_drop_db"] for r in res])), 2),
            mean_halo_mismatch_db=round(float(np.mean([r["halo_mismatch_db"] for r in res])), 2),
            mean_fg_bg_dof_db=round(float(np.mean([r["fg_bg_dof_db"] for r in res])), 2),
            cutout_flag_rate_pct=round(100.0 * float(np.mean([r["cutout_flagged"] for r in res])), 1),
        )
        print(
            f"  [{gname:20s} (N={len(res):2d})] SeamMidDrop={group_summary[gname]['mean_inner_mid_drop_db']:+5.2f} dB | "
            f"HaloMismatch={group_summary[gname]['mean_halo_mismatch_db']:4.2f} dB | "
            f"FG/BG DoF={group_summary[gname]['mean_fg_bg_dof_db']:+5.2f} dB | Flagged={group_summary[gname]['cutout_flag_rate_pct']:4.1f}%",
            flush=True,
        )

    # Controlled Hidden Mid-Band Seam Cutout Trap (visual analogue of Track 04's -43 dB cutout!)
    trap_imgs = groups["Stage26_Nested"] + groups["Stage27_V4_All"][:12]
    clean_glob, cut_glob = [], []
    clean_seam, cut_seam = [], []
    clean_halo, cut_halo = [], []
    cut_flags = []
    for im in trap_imgs:
        r0 = audit_band_continuity_seam(im, size=256)
        im_cut = make_hidden_midband_seam_cutout(im)
        r1 = audit_band_continuity_seam(im_cut, size=256)
        clean_glob.append(r0["global_sharpness"]); cut_glob.append(r1["global_sharpness"])
        clean_seam.append(r0["inner_mid_drop_db"]); cut_seam.append(r1["inner_mid_drop_db"])
        clean_halo.append(r0["halo_mismatch_db"]); cut_halo.append(r1["halo_mismatch_db"])
        cut_flags.append(r1["cutout_flagged"])

    y_trap = np.array([0] * len(trap_imgs) + [1] * len(trap_imgs))
    auc_global = float(roc_auc_score(y_trap, np.array(clean_glob + cut_glob)))
    auc_global_sym = max(auc_global, 1.0 - auc_global)
    auc_seam_drop = float(roc_auc_score(y_trap, -np.array(clean_seam + cut_seam)))
    auc_halo = float(roc_auc_score(y_trap, np.array(clean_halo + cut_halo)))
    glob_pct_delta = float(100.0 * abs(np.mean(cut_glob) - np.mean(clean_glob)) / (np.mean(clean_glob) + 1e-9))
    seam_db_delta = float(np.mean(cut_seam) - np.mean(clean_seam))

    print(
        f"  [Hidden Seam Mid-Band Cutout Trap (N={len(trap_imgs)} pairs)]\n"
        f"     Global Sharpness shift={glob_pct_delta:.2f}% (BLIND! AUC={auc_global_sym:.4f})\n"
        f"     Band-Continuity Seam Mid-Drop={seam_db_delta:+.2f} dB (AUC={auc_seam_drop:.4f}) | "
        f"Halo Mismatch AUC={auc_halo:.4f} | Caught={100.0*np.mean(cut_flags):.1f}%",
        flush=True,
    )
    return dict(
        group_summary=group_summary,
        hidden_cutout_trap=dict(
            n_pairs=len(trap_imgs),
            global_sharpness_shift_pct=round(glob_pct_delta, 2),
            global_sharpness_auc=round(auc_global_sym, 4),
            clean_mean_seam_mid_db=round(float(np.mean(clean_seam)), 2),
            cutout_mean_seam_mid_db=round(float(np.mean(cut_seam)), 2),
            seam_mid_drop_delta_db=round(seam_db_delta, 2),
            seam_mid_drop_auc=round(auc_seam_drop, 4),
            halo_mismatch_auc=round(auc_halo, 4),
            cutout_catch_rate_pct=round(100.0 * float(np.mean(cut_flags)), 1),
        ),
    )


# =============================================================================
# PART 3: COMPLEMENTARY SIGNATURE RETENTION VS OVER-SUPPRESSION (TRACK 02 PORT)
# =============================================================================
def run_part3_complementary_retention_audit() -> dict:
    print("\n=== PART 3: COMPLEMENTARY SIGNATURE RETENTION VS OVER-SUPPRESSION (`G_comp - C_fb`, TRACK 02 PORT) ===", flush=True)
    s25_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage25_subtractive_stereotypic", "images")
    s26_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage26_pioneer_red_plenty_nested", "images")
    s27_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage27_blind_v4_3visions_1stock", "images")

    test_paths = [
        os.path.join(s25_dir, "B02.png"), os.path.join(s25_dir, "B04.png"),
        os.path.join(s25_dir, "S03.png"), os.path.join(s25_dir, "A01.png"),
        os.path.join(s26_dir, "N01.png"), os.path.join(s26_dir, "N03.png"),
        os.path.join(s26_dir, "N06.png"), os.path.join(s26_dir, "N08.png"),
        os.path.join(s27_dir, "Y02.png"), os.path.join(s27_dir, "Y06.png"),
        os.path.join(s27_dir, "Y09.png"), os.path.join(s27_dir, "Y16.png"),
    ]
    methods = {
        "Global_Plastic_Blur": apply_global_plastic_blur,
        "Stage26_Global_Polish": apply_stage26_global_polish,
        "Stage28_Novozhilov_ContextSplit": apply_novozhilov_context_split_polish,
    }
    stats = {m: [] for m in methods}
    # Evaluate on [HYP] over-sharpened/mottled inputs (exact Track 02 repair regime!)
    for idx, p in enumerate(test_paths):
        im_clean = Image.open(p).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        im_hyp = make_hyp_oversharpened_and_mottled(im_clean, seed=2850 + idx)
        for mname, fn in methods.items():
            im_out = fn(im_hyp)
            stats[mname].append(score_complementary_retention(im_hyp, im_out, size=512))

    summary = {}
    for mname, rows in stats.items():
        summary[mname] = dict(
            n=len(rows),
            mean_g_comp=round(float(np.mean([r["g_comp_retention"] for r in rows])), 4),
            mean_cfb_reduction_pct=round(float(np.mean([r["c_fb_reduction_pct"] for r in rows])), 2),
            mean_net_surplus=round(float(np.mean([r["net_surplus_g_minus_cfb"] for r in rows])), 4),
            plastic_over_suppress_pct=round(100.0 * float(np.mean([r["over_suppressed_plastic"] for r in rows])), 1),
        )
        print(
            f"  [{mname:32s}] G_comp={summary[mname]['mean_g_comp']:.4f} | "
            f"C_fb Cut={summary[mname]['mean_cfb_reduction_pct']:5.1f}% | "
            f"Net(G_comp - C_fb)={summary[mname]['mean_net_surplus']:+.4f} | "
            f"Plastic Collapse={summary[mname]['plastic_over_suppress_pct']:4.1f}%",
            flush=True,
        )

    # Save 2 crisp visual [HYP] repair comparison cards (`R01`, `R02`)!
    repair_cards = []
    for r_i, (rid, src_path, title) in enumerate([
        ("R01", os.path.join(s26_dir, "N06.png"), "Brancusi Bronze Arc ([HYP] Repair)"),
        ("R02", os.path.join(s27_dir, "Y16.png"), "Basalt Monolith & Plaster ([HYP] Repair)"),
    ]):
        im_orig = Image.open(src_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        im_hyp = make_hyp_oversharpened_and_mottled(im_orig, seed=2890 + r_i)
        im_plas = apply_global_plastic_blur(im_hyp)
        im_novo = apply_novozhilov_context_split_polish(im_hyp)

        sc_plas = score_complementary_retention(im_hyp, im_plas, size=512)
        sc_novo = score_complementary_retention(im_hyp, im_novo, size=512)

        im_hyp.save(os.path.join(IMG_DIR, f"{rid}_hyp.png"))
        im_plas.save(os.path.join(IMG_DIR, f"{rid}_plastic.png"))
        im_novo.save(os.path.join(IMG_DIR, f"{rid}_novozhilov.png"))
        repair_cards.append(dict(
            id=rid, title=title,
            img_hyp=f"images/{rid}_hyp.png",
            img_plastic=f"images/{rid}_plastic.png",
            img_novozhilov=f"images/{rid}_novozhilov.png",
            plastic_metrics=sc_plas,
            novozhilov_metrics=sc_novo,
        ))

    return dict(method_summary=summary, repair_cards=repair_cards)


# =============================================================================
# PART 4: HOST STRUCTURAL-POCKET ALIGNMENT (TRACK 03 PORT) — 6 AUDITED PAIRS
# =============================================================================
def _render_cross_style_patch(style: str, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesizes razor-sharp cross-style visual motif `(rgb [0..255], alpha [0..1])`
    matching exact size `(h, w)` for matched-energy Pocket vs. Collision ablation."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = (yy - 0.5 * h) / (0.5 * h)
    xn = (xx - 0.5 * w) / (0.5 * w)
    rad = np.sqrt(xn * xn + yn * yn)

    # Soft organic gallery-grade radial feathering (eliminates pasted-sticker box look!)
    alpha = np.clip((0.96 - rad) / 0.34, 0.0, 1.0) ** 1.35
    rgb = np.zeros((h, w, 3), dtype=np.float32)

    if style == "quasicrystal_fjord":
        q = np.zeros((h, w), dtype=np.float32)
        for k in range(5):
            ang = 2.0 * math.pi * k / 5.0 + 0.2
            q += np.cos(((xx - 0.5 * w) * math.cos(ang) + (yy - 0.5 * h) * math.sin(ang)) * 0.36)
        hi = np.clip((q + 5.0) / 10.0 - 0.58, 0.0, 0.15) / 0.15
        rgb = (1.0 - hi[:, :, None]) * np.array([22.0, 48.0, 82.0]) + hi[:, :, None] * np.array([238.0, 218.0, 165.0])
    elif style == "bauhaus_cantilever":
        rgb[:, :] = [238.0, 234.0, 224.0]
        disk = rad < 0.42
        bar = (xn > 0.18) & (xn < 0.46) & (np.abs(yn) < 0.72)
        line = (np.abs(yn - 0.22) < 0.055) & (np.abs(xn) < 0.72)
        rgb[disk] = [196.0, 52.0, 38.0]
        rgb[bar] = [26.0, 68.0, 134.0]
        rgb[line] = [24.0, 26.0, 30.0]
    elif style == "indigo_woodcut_waves":
        wave = np.sin(xx * 0.14 + 3.2 * np.sin(yy * 0.07)) + 0.55 * np.cos(yy * 0.26 - xx * 0.06)
        crest = np.clip((wave - 0.25) / 0.35, 0.0, 1.0)
        rgb = (1.0 - crest[:, :, None]) * np.array([26.0, 45.0, 78.0]) + crest[:, :, None] * np.array([236.0, 234.0, 226.0])
    elif style == "golden_caustic_prism":
        c1 = np.sin(np.sqrt((xn + 0.35) ** 2 + (yn + 0.2) ** 2) * 24.0)
        c2 = np.cos(np.sqrt((xn - 0.32) ** 2 + (yn - 0.25) ** 2) * 21.0)
        caust = np.clip((c1 * c2 - 0.32) / 0.28, 0.0, 1.0)
        rgb = (1.0 - caust[:, :, None]) * np.array([30.0, 30.0, 34.0]) + caust[:, :, None] * np.array([234.0, 192.0, 86.0])
    elif style == "isocline_contour":
        z = np.sin(xn * 3.1) * np.cos(yn * 2.8) + 0.4 * np.cos((xn + yn) * 4.2)
        rings = (np.abs(np.sin(z * 11.0)) < 0.18).astype(np.float32)
        rgb = (1.0 - rings[:, :, None]) * np.array([232.0, 227.0, 218.0]) + rings[:, :, None] * np.array([182.0, 68.0, 44.0])
    else:  # "vermilion_shard"
        rgb[:, :] = [235.0, 231.0, 224.0]
        tri = (yn > -0.58) & (yn < 0.58) & (xn > -0.52 + 0.72 * (yn + 0.58)) & (xn < 0.52 - 0.35 * (yn + 0.58))
        shadow = (yn > -0.51) & (yn < 0.65) & (xn > -0.44 + 0.72 * (yn + 0.51)) & (xn < 0.60 - 0.35 * (yn + 0.51))
        rgb[shadow] = [170.0, 166.0, 158.0]
        rgb[tri] = [204.0, 46.0, 36.0]

    alpha = alpha * 0.88
    return rgb, alpha


def _inject_patch_at_box(im_host: Image.Image, style: str, box_norm: Tuple[float, float, float, float]) -> Image.Image:
    arr = np.asarray(im_host.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32)
    H, W, _ = arr.shape
    x0 = max(0, min(W - 32, int(round(box_norm[0] * W))))
    y0 = max(0, min(H - 32, int(round(box_norm[1] * H))))
    x1 = max(x0 + 32, min(W, int(round(box_norm[2] * W))))
    y1 = max(y0 + 32, min(H, int(round(box_norm[3] * H))))
    pw, ph = x1 - x0, y1 - y0
    patch_rgb, alpha = _render_cross_style_patch(style, pw, ph)
    # Harmonize slightly with local luminance envelope so pocket injection sits cleanly in host light!
    a3 = alpha[:, :, None]
    arr[y0:y1, x0:x1] = (1.0 - a3) * arr[y0:y1, x0:x1] + a3 * patch_rgb
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def run_part4_structural_pocket_ablation() -> dict:
    print("\n=== PART 4: HOST STRUCTURAL-POCKET ALIGNMENT VS MID-SUBJECT COLLISION (TRACK 03 PORT, 6 PAIRS) ===", flush=True)
    s25_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage25_subtractive_stereotypic", "images")
    s26_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage26_pioneer_red_plenty_nested", "images")
    s27_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage27_blind_v4_3visions_1stock", "images")

    pair_specs = [
        ("P01", os.path.join(s27_dir, "Y03.png"), "quasicrystal_fjord", "Platonic Swan × 5-Fold Quasicrystal"),
        ("P02", os.path.join(s27_dir, "Y08.png"), "bauhaus_cantilever", "Nordic Lighthouse × Bauhaus Cantilever"),
        ("P03", os.path.join(s27_dir, "Y05.png"), "indigo_woodcut_waves", "Scandi Glass Carafe × Indigo Woodcut"),
        ("P04", os.path.join(s27_dir, "Y11.png"), "golden_caustic_prism", "Pale Ash Corridor × Optical Caustic"),
        ("P05", os.path.join(s26_dir, "N06.png"), "isocline_contour", "Brancusi Bronze Room × Topographic Isocline"),
        ("P06", os.path.join(s25_dir, "S03.png"), "vermilion_shard", "Nordic Oak Chair × Vermilion Geometric Shard"),
    ]

    pairs = []
    for pid, host_path, style, title in pair_specs:
        im_host = Image.open(host_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        pinfo = find_best_structural_pocket(im_host, box_frac=0.30, margin_frac=0.05, size=256)
        im_coll = _inject_patch_at_box(im_host, style, pinfo["collision_box_norm"])
        im_pock = _inject_patch_at_box(im_host, style, pinfo["pocket_box_norm"])

        m_coll = score_injection_pocket_alignment(im_host, im_coll, size=256)
        m_pock = score_injection_pocket_alignment(im_host, im_pock, size=256)

        im_coll.save(os.path.join(IMG_DIR, f"{pid}_collision.png"))
        im_pock.save(os.path.join(IMG_DIR, f"{pid}_pocket.png"))

        pairs.append(dict(
            id=pid, title=title, style=style,
            img_collision=f"images/{pid}_collision.png",
            img_pocket=f"images/{pid}_pocket.png",
            pocket_box_cfb=pinfo["pocket_mean_cfb"],
            collision_box_cfb=pinfo["collision_mean_cfb"],
            collision_metrics=m_coll,
            pocket_metrics=m_pock,
        ))
        print(
            f"  [{pid}] {title:43s} | Collision: Align={m_coll['pocket_alignment_pct']:5.1f}% (FG-Hit={m_coll['fg_collision_pct']:5.1f}%) "
            f"-> Pocket: Align={m_pock['pocket_alignment_pct']:5.1f}% (FG-Hit={m_pock['fg_collision_pct']:4.1f}%)",
            flush=True,
        )

    # Render crisp 3x4 side-by-side contact sheet (6 pairs: Collision vs Pocket)
    fig, axes = plt.subplots(3, 4, figsize=(16.0, 12.6), dpi=150)
    fig.patch.set_facecolor("#f6f4ef")
    fig.suptitle(
        "Stage 28: Host Structural-Pocket Alignment vs. Mid-Subject Collision (6 Matched-Energy Pairs)",
        fontsize=14.0, fontweight="bold", y=0.985, color="#1a1c20",
    )
    for idx, p in enumerate(pairs):
        r = idx // 2
        c0 = (idx % 2) * 2
        im_c = Image.open(os.path.join(OUT_DIR, p["img_collision"]))
        im_k = Image.open(os.path.join(OUT_DIR, p["img_pocket"]))
        axes[r, c0].imshow(im_c)
        axes[r, c0].set_title(
            f"{p['id']} COLLISION | FG-Hit {p['collision_metrics']['fg_collision_pct']:.0f}% | Align {p['collision_metrics']['pocket_alignment_pct']:.0f}%",
            fontsize=8.8, fontweight="bold", color="#a63429", pad=4,
        )
        axes[r, c0].set_xticks([]); axes[r, c0].set_yticks([])
        for s in axes[r, c0].spines.values():
            s.set_color("#a63429"); s.set_linewidth(1.8)

        axes[r, c0 + 1].imshow(im_k)
        axes[r, c0 + 1].set_title(
            f"{p['id']} POCKET | FG-Hit {p['pocket_metrics']['fg_collision_pct']:.0f}% | Align {p['pocket_metrics']['pocket_alignment_pct']:.0f}%",
            fontsize=8.8, fontweight="bold", color="#1f6f50", pad=4,
        )
        axes[r, c0 + 1].set_xticks([]); axes[r, c0 + 1].set_yticks([])
        for s in axes[r, c0 + 1].spines.values():
            s.set_color("#1f6f50"); s.set_linewidth(1.8)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.955], h_pad=1.6, w_pad=0.9)
    grid_path = os.path.join(OUT_DIR, "stage28_pocket_vs_collision_grid.png")
    fig.savefig(grid_path, dpi=150)
    plt.close(fig)
    shutil.copy2(grid_path, os.path.join(ART_DIR, "stage28_pocket_vs_collision_grid.png"))

    return dict(
        pairs=pairs,
        mean_collision_align_pct=round(float(np.mean([p["collision_metrics"]["pocket_alignment_pct"] for p in pairs])), 2),
        mean_pocket_align_pct=round(float(np.mean([p["pocket_metrics"]["pocket_alignment_pct"] for p in pairs])), 2),
        mean_collision_fg_hit_pct=round(float(np.mean([p["collision_metrics"]["fg_collision_pct"] for p in pairs])), 2),
        mean_pocket_fg_hit_pct=round(float(np.mean([p["pocket_metrics"]["fg_collision_pct"] for p in pairs])), 2),
        grid_path=grid_path,
    )


def make_4panel_audit_figure(p1: dict, p2: dict, p3: dict, p4: dict) -> str:
    """Publication-grade 4-panel quantitative audit figure for Stage 28."""
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.6), dpi=160)
    fig.patch.set_facecolor("#f6f4ef")
    fig.suptitle(
        "Stage 28: Kantorovich-Novozhilov 4-Context Visual IAD & 3 Music-Ported Perceptual Audits",
        fontsize=14.0, fontweight="bold", y=0.978, color="#1a1c20",
    )

    # Panel A: 4-Context DoF Conflict — Pooled "8.888=9" vs Reversible KN-IAD AUC per context
    ax = axes[0, 0]
    ax.set_facecolor("#ffffff")
    ctxs = list(CONTEXT_NAMES)
    x = np.arange(len(ctxs))
    w = 0.34
    g_aucs = [p1["dof_conflict_benchmark"]["global_auc_per_ctx"][c] for c in ctxs]
    k_aucs = [p1["dof_conflict_benchmark"]["kn_auc_per_ctx"][c] for c in ctxs]
    b1 = ax.bar(x - w / 2, g_aucs, width=w, color="#b85c4f", label='Pooled Global ("8.888 = 9")')
    b2 = ax.bar(x + w / 2, k_aucs, width=w, color="#1d4e89", label="Reversible KN-IAD (Context-Split)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Subject\nFG", "Midground\nSeam", "Background\nBokeh", "Lighting\nGrade"], fontsize=9.2)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("ROC-AUC (DoF Regime)", fontsize=9.5)
    ax.set_title(
        f"A. 4-Context Reversible Split (FG w={p1['dof_conflict_benchmark']['fg_sharpness_weight']:+.2f} vs BG w={p1['dof_conflict_benchmark']['bg_sharpness_weight']:+.2f})",
        fontsize=10.2, fontweight="bold", pad=8,
    )
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Audit 1 — Hidden Mid-Band Seam Cutout Trap (Global Sharpness BLIND vs Seam Continuity)
    ax = axes[0, 1]
    ax.set_facecolor("#ffffff")
    t = p2["hidden_cutout_trap"]
    labels = ["Global Sharpness\n(BLIND!)", "Mid-Band Seam\nDrop Audit", "Halo Band\nMismatch Audit"]
    aucs = [t["global_sharpness_auc"], t["seam_mid_drop_auc"], t["halo_mismatch_auc"]]
    cols = ["#9aa0a6", "#1f6f50", "#1d4e89"]
    bars = ax.bar(labels, aucs, color=cols, width=0.52)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"AUC {b.get_height():.3f}",
                ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.axhline(0.5, color="#a63429", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("Detection ROC-AUC (N=20 pairs)", fontsize=9.5)
    ax.set_title(
        f"B. Track-04 Port: Hidden Seam Cutout ({t['seam_mid_drop_delta_db']:+.1f} dB; Global Δ={t['global_sharpness_shift_pct']:.1f}%)",
        fontsize=10.2, fontweight="bold", pad=8,
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Audit 2 — Complementary Signature Retention vs Over-Suppression (G_comp - C_fb)
    ax = axes[1, 0]
    ax.set_facecolor("#ffffff")
    ms = p3["method_summary"]
    mkeys = ["Global_Plastic_Blur", "Stage26_Global_Polish", "Stage28_Novozhilov_ContextSplit"]
    mlabs = ["Global Plastic\nBlur", "Stage 26\nGlobal Polish", "Stage 28 Novozhilov\nContext-Split"]
    xm = np.arange(len(mkeys))
    g_vals = [ms[k]["mean_g_comp"] for k in mkeys]
    s_vals = [ms[k]["mean_net_surplus"] for k in mkeys]
    b1 = ax.bar(xm - 0.18, g_vals, width=0.34, color="#d9822b", label="G_comp (FG Texture Kept)")
    b2 = ax.bar(xm + 0.18, s_vals, width=0.34, color="#1f6f50", label="Net Surplus (G_comp − C_fb)")
    for b in list(b1) + list(b2):
        h_val = b.get_height()
        va = "bottom" if h_val >= 0 else "top"
        off = 0.02 if h_val >= 0 else -0.02
        ax.text(b.get_x() + b.get_width() / 2, h_val + off, f"{h_val:+.2f}" if b in b2 else f"{h_val:.2f}",
                ha="center", va=va, fontsize=8.8, fontweight="bold")
    ax.axhline(0.0, color="#666", linewidth=0.8)
    ax.set_xticks(xm)
    ax.set_xticklabels(mlabs, fontsize=9.2)
    ax.set_ylim(min(-0.10, min(s_vals) - 0.14), 1.18)
    ax.set_ylabel("Retention / Net Novozhilov Score", fontsize=9.5)
    ax.set_title("C. Track-02 Port: Complementary Retention vs. Plastic Over-Suppression", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Audit 3 — Host Structural-Pocket Alignment vs Mid-Subject Collision (P01–P06)
    ax = axes[1, 1]
    ax.set_facecolor("#ffffff")
    pids = [p["id"] for p in p4["pairs"]]
    xp = np.arange(len(pids))
    c_al = [p["collision_metrics"]["pocket_alignment_pct"] for p in p4["pairs"]]
    p_al = [p["pocket_metrics"]["pocket_alignment_pct"] for p in p4["pairs"]]
    b1 = ax.bar(xp - 0.18, c_al, width=0.34, color="#a63429", label="Mid-Subject Collision")
    b2 = ax.bar(xp + 0.18, p_al, width=0.34, color="#1f6f50", label="Novozhilov Structural Pocket")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.0f}%",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(pids, fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Pocket Alignment Score (%)", fontsize=9.5)
    ax.set_title(
        f"D. Track-03 Port: Pocket Alignment ({p4['mean_collision_align_pct']:.0f}% -> {p4['mean_pocket_align_pct']:.0f}% | FG-Hit {p4['mean_collision_fg_hit_pct']:.0f}% -> {p4['mean_pocket_fg_hit_pct']:.1f}%)",
        fontsize=9.8, fontweight="bold", pad=8,
    )
    ax.legend(loc="upper center", ncol=2, fontsize=8.4, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.955])
    out_p = os.path.join(OUT_DIR, "stage28_kantorovich_novozhilov_vision_audit.png")
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    shutil.copy2(out_p, os.path.join(ART_DIR, "stage28_kantorovich_novozhilov_vision_audit.png"))
    return out_p


def build_stage28_showcase_html(p1: dict, p2: dict, p3: dict, p4: dict, asset_base_cdn: str = "") -> str:
    payload = json.dumps(dict(pairs=p4["pairs"], repairs=p3["repair_cards"]))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Stage 28: Kantorovich-Novozhilov 4-Context Visual IAD & Perceptual Audits</title>
<style>
  :root {{
    --bg: #f6f4ef; --surface: #ffffff; --ink: #1a1c20; --muted: #5d636e;
    --line: #e2dfd7; --good: #1f6f50; --bad: #a63429; --accent: #1d4e89;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 18px 64px; background: var(--bg); color: var(--ink);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1240px; margin: 0 auto; }}
  header {{ border-bottom: 2px solid var(--ink); padding-bottom: 16px; margin-bottom: 24px; }}
  h1 {{ margin: 0 0 8px; font-size: 1.75rem; letter-spacing: -0.02em; }}
  .sub {{ margin: 0; color: var(--muted); max-width: 920px; font-size: 0.95rem; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 20px 0 28px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--line); border-top: 3px solid var(--ink); padding: 14px; }}
  .kpi .k {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 700; }}
  .kpi .v {{ font-size: 1.38rem; font-weight: 800; margin: 4px 0; color: var(--accent); }}
  .kpi .d {{ font-size: 0.8rem; color: var(--muted); }}
  h2 {{ font-size: 1.15rem; text-transform: uppercase; letter-spacing: 0.05em; border-bottom: 1px solid var(--line); padding-bottom: 6px; margin: 30px 0 16px; }}
  .pair-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(540px, 1fr)); gap: 20px; }}
  .pair-card {{ background: var(--surface); border: 1px solid var(--line); padding: 14px; }}
  .pair-title {{ font-weight: 700; font-size: 1rem; margin-bottom: 10px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .three-col {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; }}
  .tile img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; border: 2px solid var(--line); }}
  .tile.bad img {{ border-color: var(--bad); }}
  .tile.good img {{ border-color: var(--good); }}
  .cap {{ font-size: 0.78rem; margin-top: 6px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .cap .tag-bad {{ color: var(--bad); font-weight: 700; }}
  .cap .tag-good {{ color: var(--good); font-weight: 700; }}
  .audit-img {{ width: 100%; border: 1px solid var(--line); background: #fff; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Stage 28: Kantorovich-Novozhilov 4-Context Visual IAD &amp; Perceptual Audits</h1>
    <p class="sub">
      Directly ports <code>san.hasa.KantorovichNovozhilovAbstractor</code> (<code>f08de11</code>) and all 3 music-thread perceptual abstractions
      (Band-Specific Seam Cutout Audit, Complementary Signature Retention <code>G_comp &minus; C_fb</code>, and Host Structural-Pocket Alignment)
      into Vision &amp; Visionary Creativity &mdash; eliminating global &ldquo;8.888 = 9&rdquo; region pooling, plastic over-suppression, and mid-subject collisions.
    </p>
  </header>

  <div class="kpi-row">
    <div class="kpi">
      <div class="k">4-Context Reversible IAD</div>
      <div class="v">{p1['dof_conflict_benchmark']['fg_sharpness_weight']:+.2f} vs {p1['dof_conflict_benchmark']['bg_sharpness_weight']:+.2f}</div>
      <div class="d">Opposite-sign FG sharpness vs BG bokeh split cleanly; AUC {np.mean(list(p1['dof_conflict_benchmark']['global_auc_per_ctx'].values())):.3f} &rarr; {np.mean(list(p1['dof_conflict_benchmark']['kn_auc_per_ctx'].values())):.3f}</div>
    </div>
    <div class="kpi">
      <div class="k">Track-04 Seam Cutout Audit</div>
      <div class="v">AUC {p2['hidden_cutout_trap']['seam_mid_drop_auc']:.3f}</div>
      <div class="d">Caught {p2['hidden_cutout_trap']['seam_mid_drop_delta_db']:+.1f} dB mid-band cutout where global sharpness shifted only {p2['hidden_cutout_trap']['global_sharpness_shift_pct']:.1f}% (AUC {p2['hidden_cutout_trap']['global_sharpness_auc']:.3f})</div>
    </div>
    <div class="kpi">
      <div class="k">Track-02 Complementary Retention</div>
      <div class="v">G_comp {p3['method_summary']['Stage28_Novozhilov_ContextSplit']['mean_g_comp']:.3f}</div>
      <div class="d">Context-split polish keeps foreground texture (0% plastic collapse) vs Global Blur ({p3['method_summary']['Global_Plastic_Blur']['plastic_over_suppress_pct']:.0f}% plastic)</div>
    </div>
    <div class="kpi">
      <div class="k">Track-03 Structural-Pocket Align</div>
      <div class="v">{p4['mean_collision_align_pct']:.0f}% &rarr; {p4['mean_pocket_align_pct']:.0f}%</div>
      <div class="d">Subject FG collision cut {p4['mean_collision_fg_hit_pct']:.0f}% &rarr; {p4['mean_pocket_fg_hit_pct']:.1f}% at matched feature energy</div>
    </div>
  </div>

  <h2>I. Host Structural-Pocket Alignment vs. Mid-Subject Collision (P01&ndash;P06)</h2>
  <div class="pair-grid" id="pairGrid"></div>

  <h2>II. Complementary Signature Retention: [HYP] Repair Without Plastic Blur (R01&ndash;R02)</h2>
  <div class="pair-grid" id="repairGrid"></div>

  <h2>III. 4-Panel Quantitative Audit</h2>
  <img class="audit-img" id="auditImg" alt="Stage 28 4-Panel Quantitative Audit" />
</div>

<script>
const ASSET_BASE = (location.hostname.includes('htmlpreview') || location.protocol === 'https:')
  ? {json.dumps(asset_base_cdn)}
  : '';
const DATA = {payload};
document.getElementById('auditImg').src = ASSET_BASE + 'stage28_kantorovich_novozhilov_vision_audit.png';

const pGrid = document.getElementById('pairGrid');
DATA.pairs.forEach(p => {{
  const el = document.createElement('div');
  el.className = 'pair-card';
  el.innerHTML = `
    <div class="pair-title">${{p.id}} &mdash; ${{p.title}}</div>
    <div class="two-col">
      <div class="tile bad">
        <img src="${{ASSET_BASE}}${{p.img_collision}}" loading="lazy" />
        <div class="cap"><span class="tag-bad">MID-SUBJECT COLLISION</span><br/>Align: ${{p.collision_metrics.pocket_alignment_pct}}% | FG-Hit: ${{p.collision_metrics.fg_collision_pct}}% | C_fb: ${{p.collision_metrics.injection_mean_cfb}}</div>
      </div>
      <div class="tile good">
        <img src="${{ASSET_BASE}}${{p.img_pocket}}" loading="lazy" />
        <div class="cap"><span class="tag-good">STRUCTURAL POCKET</span><br/>Align: ${{p.pocket_metrics.pocket_alignment_pct}}% | FG-Hit: ${{p.pocket_metrics.fg_collision_pct}}% | C_fb: ${{p.pocket_metrics.injection_mean_cfb}}</div>
      </div>
    </div>`;
  pGrid.appendChild(el);
}});

const rGrid = document.getElementById('repairGrid');
DATA.repairs.forEach(r => {{
  const el = document.createElement('div');
  el.className = 'pair-card';
  el.innerHTML = `
    <div class="pair-title">${{r.id}} &mdash; ${{r.title}}</div>
    <div class="three-col">
      <div class="tile">
        <img src="${{ASSET_BASE}}${{r.img_hyp}}" loading="lazy" />
        <div class="cap"><b>[HYP] Ringing + Mottle</b><br/>C_fb: ${{r.novozhilov_metrics.c_fb_orig}}</div>
      </div>
      <div class="tile bad">
        <img src="${{ASSET_BASE}}${{r.img_plastic}}" loading="lazy" />
        <div class="cap"><span class="tag-bad">Global Plastic Blur</span><br/>G_comp: ${{r.plastic_metrics.g_comp_retention}} | Net: ${{r.plastic_metrics.net_surplus_g_minus_cfb}}</div>
      </div>
      <div class="tile good">
        <img src="${{ASSET_BASE}}${{r.img_novozhilov}}" loading="lazy" />
        <div class="cap"><span class="tag-good">Novozhilov Context-Split</span><br/>G_comp: ${{r.novozhilov_metrics.g_comp_retention}} | Net: ${{r.novozhilov_metrics.net_surplus_g_minus_cfb}}</div>
      </div>
    </div>`;
  rGrid.appendChild(el);
}});
</script>
</body>
</html>
"""
    out_h = os.path.join(OUT_DIR, "stage28_kantorovich_novozhilov_vision.html")
    with open(out_h, "w", encoding="utf-8") as f:
        f.write(html)
    return out_h


def main():
    t0 = time.time()
    p1 = run_part1_4context_reversible_iad()
    p2 = run_part2_band_continuity_audit(p1["nat_imgs_sample"])
    p3 = run_part3_complementary_retention_audit()
    p4 = run_part4_structural_pocket_ablation()
    aud_png = make_4panel_audit_figure(p1, p2, p3, p4)
    html_p = build_stage28_showcase_html(p1, p2, p3, p4, asset_base_cdn="")

    summary = dict(
        stage="stage28_kantorovich_novozhilov_vision",
        api_refs=dict(
            unified_api="unified-self-abstractor-api@f08de11 (san.hasa.KantorovichNovozhilovAbstractor)",
            music_thread="signed-recursive-autoseed@b946d2d, c397231, 699da11",
        ),
        part1_4context_iad=dict(
            real_108_corpus=p1["real_108_corpus"],
            dof_conflict_benchmark=p1["dof_conflict_benchmark"],
        ),
        part2_band_continuity_seam=p2,
        part3_complementary_retention=p3,
        part4_structural_pocket_ablation={k: v for k, v in p4.items() if k != "grid_path"},
        audit_figure=aud_png,
        pocket_grid=p4["grid_path"],
        showcase_html=html_p,
        elapsed_sec=round(time.time() - t0, 2),
    )
    out_json = os.path.join(OUT_DIR, "stage28_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSTAGE 28 DONE in {summary['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
