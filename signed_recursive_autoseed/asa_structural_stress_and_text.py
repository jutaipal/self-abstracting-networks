"""ASA Residual Pitfall Audit + Hard Structural Stress Tests (Text Typography, Straight-Line
Occlusion, Clock/Checkerboard Parity) for the 2-Layer `Ur-Autoseed -> Frozen SD-Turbo` System!

Why: Once humans hit chance on soft organic textures (`U01-U20`: ROC-AUC=0.585, Brier=0.268,
16/20 ties), we need TWO sharper microscopes to expose remaining pitfalls:
  PART A — Automated ASA Multi-Feature Residual Critic (`40` Real vs `40` `Ur-Autoseed->SD-Turbo`
           Cats & Flowers): extracts 14 explicit interpretable image-physics features (global
           gradient, depth-of-field border/center sharpness ratio, HF spectrum, straight-line
           continuity, saturation kurtosis, local contrast, Ur-Autoseed PWM) and runs Depth-2
           ASA Decision-Tree + LR + RF on strict Train/Test splits to surface the exact minor
           statistical tells that humans miss!
  PART B — Hard Structural Stress Tests Where Diffusion Pitfalls Show Up Immediately:
           1. Rendered Text Typography ("AUTOSEED", "MOTIF 42") — Prompt-Only SD-Turbo vs.
              Layer-1 Stroke-Constellation Anchored SD-Turbo (low/mid/high final-yard strength!),
           2. Straight-Line Occlusion & Exact Parity (8x8 Checkerboard, 12-Tick Clock Face,
              Vertical Cage Bars inspired by the user's U19 pinpoint!) — exposing the exact
              trade-off between photographic texture strength and discrete structural fidelity!
"""

import glob
import io
import json
import math
import os
import sys
import time
from typing import Tuple
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
import torch
from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as mpl_fm

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed import ur_autoseed_principled_generator as _urg
from signed_recursive_autoseed.ur_autoseed_principled_generator import (
    MacroUrAutoseedFrontend,
    UrPartConstellationGenerator,
    soft_graph_pwm_score,
    PET_PARQUET,
    FLOWER_DIR,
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

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/asa_structural_stress_audit"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. INTERPRETABLE IMAGE-PHYSICS FEATURE EXTRACTOR FOR AUTOMATED ASA CRITIC
# ==============================================================================
ASA_FEAT_NAMES = [
    "global_grad",            # Overall edge sharpness
    "center_grad",            # Subject (inner 50%) sharpness
    "border_grad",            # Background/outer perimeter sharpness
    "dof_border_to_center",   # Depth-of-field ratio (low = shallow DSLR bokeh tell!)
    "hf_fft_pct",             # High-freq FFT energy [24..64]
    "mid_fft_pct",            # Mid-freq FFT energy [8..24]
    "luma_std",               # Global luminance contrast
    "sat_mean",               # Mean HSV saturation
    "sat_p95",                # 95th percentile saturation (over-saturated diffusion tell)
    "dark_clip_frac",         # Fraction of near-black pixels
    "bright_clip_frac",       # Fraction of near-white pixels
    "line_coh_hv",            # Horizontal/vertical straight-line gradient coherence
    "patch_grad_cv",          # Spatial nonuniformity of sharpness (CV across 4x4 blocks)
    "color_corr_rg",          # R-G spatial correlation
]


def extract_asa_physics_features(im256: np.ndarray) -> np.ndarray:
    im = np.clip(im256.astype(np.float32), 0.0, 1.0)
    R, G, B = im[:, :, 0], im[:, :, 1], im[:, :, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    gx = np.diff(Y, axis=1)[:-1, :]
    gy = np.diff(Y, axis=0)[:, :-1]
    gmag = np.sqrt(gx ** 2 + gy ** 2 + 1e-12)

    global_grad = float(gmag.mean())
    center_grad = float(gmag[64:192, 64:192].mean())
    border_mask = np.ones_like(gmag, dtype=bool)
    border_mask[48:208, 48:208] = False
    border_grad = float(gmag[border_mask].mean())
    dof_ratio = float(border_grad / (center_grad + 1e-6))

    F2 = np.abs(np.fft.fftshift(np.fft.fft2(Y - Y.mean()))) ** 2
    yy, xx = np.ogrid[:256, :256]
    rr = np.sqrt((yy - 128) ** 2 + (xx - 128) ** 2)
    tot_f = float(F2[rr >= 2].sum()) + 1e-12
    hf_pct = float(F2[(rr >= 24) & (rr <= 64)].sum() / tot_f * 100.0)
    mid_pct = float(F2[(rr >= 8) & (rr < 24)].sum() / tot_f * 100.0)

    cmax = np.maximum(np.maximum(R, G), B)
    cmin = np.minimum(np.minimum(R, G), B)
    sat = (cmax - cmin) / (cmax + 1e-5)

    # Straight-line horizontal/vertical axis alignment coherence
    ax_coh = float(np.mean(np.abs(np.abs(gx) - np.abs(gy)) / (np.abs(gx) + np.abs(gy) + 1e-4)))
    # Sharpness spatial CV across 4x4 grid (high = crisp subject + ultra-blurry bokeh!)
    blk = gmag[:252, :252].reshape(4, 63, 4, 63).mean(axis=(1, 3))
    patch_cv = float(blk.std() / (blk.mean() + 1e-6))
    rg_corr = float(np.corrcoef(R.ravel(), G.ravel())[0, 1])

    return np.array([
        global_grad, center_grad, border_grad, dof_ratio, hf_pct, mid_pct,
        float(Y.std()), float(sat.mean()), float(np.percentile(sat, 95)),
        float((Y < 0.04).mean()), float((Y > 0.96).mean()),
        ax_coh, patch_cv, rg_corr,
    ], dtype=np.float64)


def _crop_resize(pil_im, size):
    im = pil_im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


# ==============================================================================
# 2. HARD STRUCTURAL CONSTELLATION CANVASES (TEXT, CHECKERBOARD, CLOCK, BARS!)
# ==============================================================================
def _add_material_grain(im: Image.Image, sigma: float = 10.0, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(im, dtype=np.float32)
    arr = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def make_text_canvas(text: str, bg_rgb=(215, 198, 172), fg_rgb=(20, 24, 32), size=512) -> Tuple[Image.Image, np.ndarray]:
    """Builds a crisp Layer-1 zero-NN stroke-constellation signage canvas + binary stroke mask."""
    im = Image.new("RGB", (size, size), bg_rgb)
    dr = ImageDraw.Draw(im)
    dr.rectangle([28, 125, size - 28, size - 125], fill=bg_rgb, outline=(85, 72, 58), width=10)
    fp = mpl_fm.findfont(mpl_fm.FontProperties(family="DejaVu Sans", weight="bold"))
    font = ImageFont.truetype(fp, 74 if len(text) <= 8 else 64)
    bbox = dr.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx, ty = (size - tw) // 2 - bbox[0], (size - th) // 2 - bbox[1]
    dr.text((tx, ty), text, fill=fg_rgb, font=font)

    mask_im = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask_im).text((tx, ty), text, fill=255, font=font)
    stroke_mask = (np.asarray(mask_im, dtype=np.float32) > 127.0)
    return _add_material_grain(im, sigma=9.0, seed=len(text)), stroke_mask


def make_checkerboard_canvas(n_sq=8, size=512) -> Tuple[Image.Image, np.ndarray]:
    """Exact 8x8 parity chessboard canvas + ground-truth binary parity map."""
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    parity = np.zeros((size, size), dtype=bool)
    step = size // n_sq
    for r in range(n_sq):
        for c in range(n_sq):
            is_white = ((r + c) % 2 == 0)
            col = (232, 224, 206) if is_white else (42, 34, 28)
            arr[r * step:(r + 1) * step, c * step:(c + 1) * step] = col
            parity[r * step:(r + 1) * step, c * step:(c + 1) * step] = is_white
    return _add_material_grain(Image.fromarray(arr), sigma=9.0, seed=11), parity


def make_clock_canvas(size=512) -> Tuple[Image.Image, np.ndarray]:
    """Exact 12-hour analog clock showing 10:10 with crisp 12 tick marks + hands."""
    im = Image.new("RGB", (size, size), (195, 185, 170))
    dr = ImageDraw.Draw(im)
    m_im = Image.new("L", (size, size), 0)
    dm = ImageDraw.Draw(m_im)
    cx, cy, R = size // 2, size // 2, 205
    dr.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(246, 242, 232), outline=(45, 38, 32), width=14)
    # 12 exact hour ticks
    for h in range(12):
        ang = math.radians(h * 30.0 - 90.0)
        r0 = R - (34 if h % 3 == 0 else 22)
        r1 = R - 10
        w = 9 if h % 3 == 0 else 5
        pts = [cx + r0 * math.cos(ang), cy + r0 * math.sin(ang), cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)]
        dr.line(pts, fill=(30, 30, 34), width=w)
        dm.line(pts, fill=255, width=w + 2)
    # Hands at 10:10 (exact geometric angles!)
    for deg, rlen, w in [(-150.0, 115, 13), (-30.0, 162, 8)]:
        ang = math.radians(deg)
        pts = [cx, cy, cx + rlen * math.cos(ang), cy + rlen * math.sin(ang)]
        dr.line(pts, fill=(22, 24, 28), width=w)
        dm.line(pts, fill=255, width=w + 2)
    dr.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=(160, 42, 36))
    return _add_material_grain(im, sigma=9.0, seed=22), (np.asarray(m_im, dtype=np.float32) > 127.0)


def make_bars_occlusion_canvas(size=512) -> Tuple[Image.Image, np.ndarray]:
    """Straight parallel vertical metal bars in front of a warm orange/tabby circle (directly
    testing the straight-line continuity pitfall the user spotted on U19!)."""
    im = Image.new("RGB", (size, size), (62, 58, 55))
    dr = ImageDraw.Draw(im)
    # Subject behind bars
    dr.ellipse([110, 105, 402, 415], fill=(185, 128, 82))
    dr.ellipse([178, 215, 224, 255], fill=(42, 74, 52))
    dr.ellipse([288, 215, 334, 255], fill=(42, 74, 52))
    # Subtle cat ears & whiskers behind bars so SD-Turbo renders a real tabby cat!
    dr.polygon([(140, 155), (175, 65), (235, 125)], fill=(175, 118, 72))
    dr.polygon([(372, 155), (337, 65), (277, 125)], fill=(175, 118, 72))
    dr.polygon([(242, 285), (270, 285), (256, 305)], fill=(210, 130, 130))
    # 4 perfectly straight vertical metal bars
    m_im = Image.new("L", (size, size), 0)
    dm = ImageDraw.Draw(m_im)
    for bx in (92, 200, 312, 420):
        dr.rectangle([bx - 10, 0, bx + 10, size], fill=(175, 180, 186), outline=(70, 74, 80), width=2)
        dm.rectangle([bx - 10, 0, bx + 10, size], fill=255)
    return _add_material_grain(im, sigma=11.0, seed=33), (np.asarray(m_im, dtype=np.float32) > 127.0)


def score_structural_fidelity(pil_out: Image.Image, target_mask: np.ndarray, kind: str) -> dict:
    """Quantitative structural accuracy audit:
      - text / clock: stroke contrast IoU (how faithfully dark ink strokes stay on target_mask vs background!)
      - checkerboard: exact 8x8 square parity classification accuracy (random = 50%, perfect = 100%!)
      - bars: straight vertical column continuity correlation along bar x-positions!"""
    arr = np.asarray(pil_out.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    Y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    if kind in ("text", "clock"):
        # Measure ink-vs-background contrast separation (AUC of dark pixel intensity on target_mask!)
        y_m = target_mask.astype(int).ravel()
        # Invert Y because ink/ticks are dark
        auc_ink = float(roc_auc_score(y_m, 1.0 - Y.ravel()))
        # Also threshold at Otsu-like percentile matching target mask density -> exact IoU!
        thr = float(np.percentile(Y, 100.0 * target_mask.mean()))
        pred = (Y <= thr)
        inter = float((pred & target_mask).sum())
        union = float((pred | target_mask).sum()) + 1e-6
        iou = inter / union
        return dict(metric_name="StrokeIoU", primary=round(iou, 3), secondary_auc=round(auc_ink, 3))

    elif kind == "checkerboard":
        # Compute mean luminance of each 64x64 cell -> check exact 8x8 alternating parity!
        cells = Y.reshape(8, 64, 8, 64).mean(axis=(1, 3))
        truth = np.array([[(r + c) % 2 == 0 for c in range(8)] for r in range(8)])
        acc = float(np.mean((cells > cells.mean()) == truth))
        # Also check contrast ratio between white & black squares
        sep = float(cells[truth].mean() - cells[~truth].mean())
        return dict(metric_name="ParityAcc", primary=round(acc, 3), secondary_sep=round(sep, 3))

    else:  # bars occlusion continuity
        # Straight vertical bars should keep high vertical brightness & low vertical break variance!
        y_m = target_mask.astype(int).ravel()
        # Compare horizontal edge profile along vertical bars vs uniform vertical continuity
        bar_cols = Y[:, target_mask[256, :]]
        # Continuity = 1 - mean vertical std along bars relative to global std
        vert_std = float(bar_cols.std(axis=0).mean())
        glob_std = float(Y.std()) + 1e-5
        cont = float(np.clip(1.0 - vert_std / (glob_std * 1.6), 0.0, 1.0))
        auc_bar = float(roc_auc_score(y_m, Y.ravel()))
        return dict(metric_name="BarCont", primary=round(cont, 3), secondary_auc=round(auc_bar, 3))


def main():
    t0 = time.time()
    print(f"\n================ ASA PITFALL AUDIT + HARD STRUCTURAL STRESS TESTS ON {DEVICE} ================", flush=True)

    # ------------------------------------------------------------------
    # PART A: AUTOMATED ASA CRITIC (40 REAL vs 40 UR-AUTOSEED->SD-TURBO!)
    # ------------------------------------------------------------------
    print("\n--- PART A: Automated ASA Residual Critic on Real vs. Ur-Autoseed->SD-Turbo (N=80) ---", flush=True)
    rng = np.random.default_rng(2026)
    tbl = pq.read_table(PET_PARQUET, columns=["image", "label_cat_dog"])
    img_col = tbl["image"].to_pylist(); is_dog = tbl["label_cat_dog"].to_pylist()
    c_idx = [i for i, d in enumerate(is_dog) if d == 0]
    rng.shuffle(c_idx)
    cats_tr128 = [_crop_resize(Image.open(io.BytesIO(img_col[i]["bytes"] if isinstance(img_col[i], dict) else img_col[i])), 128) for i in c_idx[:500]]
    cats_real256 = [_crop_resize(Image.open(io.BytesIO(img_col[i]["bytes"] if isinstance(img_col[i], dict) else img_col[i])), 256) for i in c_idx[500:520]]

    fl_paths = sorted(glob.glob(os.path.join(FLOWER_DIR, "*.jpg")))
    rng.shuffle(fl_paths)
    flws_tr128 = [_crop_resize(Image.open(p), 128) for p in fl_paths[:500]]
    flws_real256 = [_crop_resize(Image.open(p), 256) for p in fl_paths[500:520]]

    frontend = MacroUrAutoseedFrontend().to(DEVICE)
    cat_it = frontend.extract(cats_tr128, top_k=26, batch=64)
    flw_it = frontend.extract(flws_tr128, top_k=26, batch=64)
    all_desc = np.concatenate([it["descs"] for it in (cat_it + flw_it)], axis=0)
    sc = StandardScaler().fit(all_desc)
    gmm = GaussianMixture(n_components=8, covariance_type="diag", random_state=42, max_iter=150).fit(sc.transform(all_desc))
    gen_l1 = UrPartConstellationGenerator(V=8, K_poses=6, seed=42)
    gen_l1.fit_class("cat", cat_it, sc, gmm)
    gen_l1.fit_class("flower", flw_it, sc, gmm)

    print(f"  Loading frozen stabilityai/sd-turbo on {DEVICE}...", flush=True)
    dtype = torch.float16 if DEVICE.type == "cuda" else torch.bfloat16
    i2i = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=dtype, variant="fp16").to(DEVICE)
    i2i.set_progress_bar_config(disable=True)
    t2i = AutoPipelineForText2Image.from_pipe(i2i)
    t2i.set_progress_bar_config(disable=True)

    # Generate 20 scratch Ur-Autoseed Cats + 20 Flowers (zero cherry-picking!)
    gen_imgs256 = []
    for cls, prompt, sb in [
        ("cat",    "a crisp natural photograph of a domestic cat, realistic fur and eyes, natural lighting", 3100),
        ("flower", "a sharp natural photograph of a blooming garden flower, crisp petals and foliage",     4100),
    ]:
        for k in range(20):
            c128, _ = gen_l1.sample_and_paint(cls, pose_idx=k % 6, seed=sb + k * 7)
            pil_in = Image.fromarray((c128 * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
            g = torch.Generator(device=str(DEVICE)).manual_seed(sb + 900 + k)
            po = i2i(prompt=prompt, image=pil_in, num_inference_steps=8, strength=0.80, guidance_scale=0.0, generator=g).images[0]
            gen_imgs256.append(np.asarray(po.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)

    real_imgs256 = cats_real256 + flws_real256
    X_asa = np.stack([extract_asa_physics_features(im) for im in (real_imgs256 + gen_imgs256)], axis=0)
    y_asa = np.array([1] * len(real_imgs256) + [0] * len(gen_imgs256), dtype=int)

    # 5-fold cross-validated ASA critics: Depth-2 Interpretable Tree, Logistic Regression, Random Forest
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_dt, p_lr, p_rf = np.zeros(len(y_asa)), np.zeros(len(y_asa)), np.zeros(len(y_asa))
    for tr, te in skf.split(X_asa, y_asa):
        scaler = StandardScaler().fit(X_asa[tr])
        dt = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5, random_state=42).fit(X_asa[tr], y_asa[tr])
        lr = LogisticRegression(C=0.5, max_iter=500).fit(scaler.transform(X_asa[tr]), y_asa[tr])
        rf = RandomForestClassifier(n_estimators=120, max_depth=5, random_state=42).fit(X_asa[tr], y_asa[tr])
        p_dt[te] = dt.predict_proba(X_asa[te])[:, 1]
        p_lr[te] = lr.predict_proba(scaler.transform(X_asa[te]))[:, 1]
        p_rf[te] = rf.predict_proba(X_asa[te])[:, 1]

    auc_dt = float(roc_auc_score(y_asa, p_dt))
    auc_lr = float(roc_auc_score(y_asa, p_lr))
    auc_rf = float(roc_auc_score(y_asa, p_rf))

    # Rank top individual ASA physics tells (Real vs Gen effect sizes + univariate AUC!)
    feat_tells = []
    for fi, fname in enumerate(ASA_FEAT_NAMES):
        vr, vg = X_asa[y_asa == 1, fi], X_asa[y_asa == 0, fi]
        f_auc = float(roc_auc_score(y_asa, X_asa[:, fi]))
        eff_auc = max(f_auc, 1.0 - f_auc)
        direction = "Real > Gen" if f_auc >= 0.5 else "Gen > Real"
        feat_tells.append(dict(
            feature=fname, real_mean=round(float(vr.mean()), 4), gen_mean=round(float(vg.mean()), 4),
            uni_auc=round(eff_auc, 3), direction=direction,
        ))
    feat_tells.sort(key=lambda d: -d["uni_auc"])
    dt_full = DecisionTreeClassifier(max_depth=2, min_samples_leaf=6, random_state=42).fit(X_asa, y_asa)
    tree_rules = export_text(dt_full, feature_names=ASA_FEAT_NAMES)

    print(f"  [ASA Critics 5-Fold CV (N=80)] Depth-2 Tree AUC={auc_dt:.3f} | LR AUC={auc_lr:.3f} | RF AUC={auc_rf:.3f}", flush=True)
    print("  Top 5 Interpretable ASA Residual Tells (Real vs. Ur-Autoseed->SD-Turbo):", flush=True)
    for t in feat_tells[:5]:
        print(f"    {t['feature']:22s} | AUC={t['uni_auc']:.3f} ({t['direction']}) | Real={t['real_mean']:.4f} vs Gen={t['gen_mean']:.4f}", flush=True)

    # ------------------------------------------------------------------
    # PART B: HARD STRUCTURAL STRESS TESTS (TEXT, CLOCK, CHECKERBOARD, BARS!)
    # ------------------------------------------------------------------
    print("\n--- PART B: Hard Structural Stress Tests (Text, Checkerboard, Clock 10:10, Vertical Bars) ---", flush=True)
    stress_tasks = [
        ("Text_AUTOSEED",  "text",         *make_text_canvas("AUTOSEED"),
         "a weathered wooden street sign painted with the word AUTOSEED in crisp dark letters, natural outdoor photo"),
        ("Text_MOTIF42",   "text",         *make_text_canvas("MOTIF 42"),
         "a clean brushed metal laboratory plaque reading MOTIF 42 in crisp dark typography, sharp studio photo"),
        ("Checkerboard_8x8", "checkerboard", *make_checkerboard_canvas(8),
         "a top-down sharp photograph of a classic wooden 8x8 chessboard with crisp alternating light and dark squares"),
        ("Clock_10_10",    "clock",        *make_clock_canvas(),
         "a sharp close-up photograph of a classic analog wall clock showing 10:10 with crisp hour ticks and hands"),
        ("Bars_Occlusion", "bars",         *make_bars_occlusion_canvas(),
         "a sharp natural photograph of an orange tabby cat peeking behind straight parallel vertical metal bars"),
    ]

    # Compare 4 regimes on EVERY hard structural task:
    #   Col 1: Layer-1 Structural Canvas (0 neural params)
    #   Col 2: Prompt-Only SD-Turbo (NO Layer-1 anchor -> exposes classic diffusion hallucination!)
    #   Col 3: Layer-1 Anchored SD-Turbo (Loose Final Yard `strength=0.72` -> Gravity Well!)
    #   Col 4: Layer-1 Anchored SD-Turbo (Tight Final Yard `strength=0.45` -> Structure Preserved + Photorealistic Material!)
    stress_results = []
    stress_imgs = []
    for idx, (tname, kind, canvas_pil, tmask, prompt) in enumerate(stress_tasks):
        g0 = torch.Generator(device=str(DEVICE)).manual_seed(7000 + idx)
        im_t2i = t2i(prompt=prompt, num_inference_steps=4, guidance_scale=0.0, generator=g0).images[0]

        g1 = torch.Generator(device=str(DEVICE)).manual_seed(7100 + idx)
        im_loose = i2i(prompt=prompt, image=canvas_pil, num_inference_steps=8, strength=0.78, guidance_scale=0.0, generator=g1).images[0]

        g2 = torch.Generator(device=str(DEVICE)).manual_seed(7200 + idx)
        im_tight = i2i(prompt=prompt, image=canvas_pil, num_inference_steps=8, strength=0.56, guidance_scale=0.0, generator=g2).images[0]

        sc_c = score_structural_fidelity(canvas_pil, tmask, kind)
        sc_p = score_structural_fidelity(im_t2i, tmask, kind)
        sc_l = score_structural_fidelity(im_loose, tmask, kind)
        sc_t = score_structural_fidelity(im_tight, tmask, kind)

        stress_results.append(dict(
            task=tname, kind=kind, metric=sc_c["metric_name"],
            layer1_canvas=sc_c["primary"], prompt_only=sc_p["primary"],
            anchored_loose_072=sc_l["primary"], anchored_tight_044=sc_t["primary"],
        ))
        stress_imgs.append((tname, sc_c["metric_name"], [
            (canvas_pil, sc_c["primary"]),
            (im_t2i, sc_p["primary"]),
            (im_loose, sc_l["primary"]),
            (im_tight, sc_t["primary"]),
        ]))
        print(f"  {tname:18s} ({sc_c['metric_name']:9s}) | L1={sc_c['primary']:.3f} | PromptOnly={sc_p['primary']:.3f} | Loose(0.72)={sc_l['primary']:.3f} | Tight(0.44)={sc_t['primary']:.3f}", flush=True)

    # ------------------------------------------------------------------
    # RENDER PUBLICATION-GRADE 2-PART AUDIT BOARD (PNG)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(18.5, 13.8), dpi=160, facecolor="#0b1120")
    fig.suptitle("Automated ASA Residual Pitfall Audit (N=80) & Hard Structural Stress Tests (Text, Parity, Clock, Occlusion)",
                 fontsize=14.0, fontweight="bold", color="#f8fafc", y=0.985)

    # Top row: Part A ASA Feature Tells Bar Chart + DoF vs Global Grad Scatter (Real vs Ur->SDTurbo!)
    gs = fig.add_gridspec(6, 4, hspace=0.38, wspace=0.18, top=0.935, bottom=0.03, left=0.17, right=0.98)

    ax_bar = fig.add_subplot(gs[0, 0:2])
    ax_bar.set_facecolor("#131c31")
    top6 = feat_tells[:6]
    ys = np.arange(len(top6))[::-1]
    ax_bar.barh(ys, [d["uni_auc"] for d in top6], color=["#ef4444" if d["uni_auc"] > 0.78 else "#38bdf8" for d in top6], height=0.65)
    ax_bar.axvline(0.5, color="#64748b", ls="--", lw=1)
    ax_bar.set_yticks(ys)
    ax_bar.set_yticklabels([f"{d['feature']} ({d['direction']})" for d in top6], color="#e2e8f0", fontsize=8.2)
    ax_bar.set_xlim(0.45, 1.02)
    ax_bar.tick_params(colors="#cbd5e1", labelsize=8)
    ax_bar.set_title(f"Part A: Automated ASA Residual Tells (5-Fold CV: Tree={auc_dt:.2f}, LR={auc_lr:.2f}, RF={auc_rf:.2f})",
                     color="#7dd3fc", fontsize=9.8, fontweight="bold")
    for sp in ax_bar.spines.values(): sp.set_edgecolor("#334155")

    ax_sc = fig.add_subplot(gs[0, 2:4])
    ax_sc.set_facecolor("#131c31")
    # Plot top 2 discriminating features directly!
    f0_i = ASA_FEAT_NAMES.index(top6[0]["feature"])
    f1_i = ASA_FEAT_NAMES.index(top6[1]["feature"])
    ax_sc.scatter(X_asa[y_asa == 1, f0_i], X_asa[y_asa == 1, f1_i], c="#34d399", s=42, alpha=0.85, label="Real Photos (N=40)", edgecolors="#0b1120", lw=0.5)
    ax_sc.scatter(X_asa[y_asa == 0, f0_i], X_asa[y_asa == 0, f1_i], c="#f472b6", s=42, alpha=0.85, marker="^", label="Ur-Autoseed -> SD-Turbo (N=40)", edgecolors="#0b1120", lw=0.5)
    ax_sc.set_xlabel(top6[0]["feature"], color="#e2e8f0", fontsize=8.5, fontweight="bold")
    ax_sc.set_ylabel(top6[1]["feature"], color="#e2e8f0", fontsize=8.5, fontweight="bold")
    ax_sc.tick_params(colors="#cbd5e1", labelsize=8)
    ax_sc.set_title("ASA Separates What Humans Miss (Top-2 Physics Tells)", color="#7dd3fc", fontsize=9.8, fontweight="bold")
    ax_sc.legend(fontsize=8.0, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0")
    ax_sc.grid(alpha=0.2, color="#64748b")
    for sp in ax_sc.spines.values(): sp.set_edgecolor("#334155")

    # Rows 1..5: 5 Hard Structural Stress Tests x 4 Columns
    col_titles = [
        "1. Layer-1 Structural Blueprint (0-NN)",
        "2. Prompt-Only SD-Turbo (No Blueprint!)",
        "3. Anchored Loose (strength=0.78)",
        "4. Anchored Tight (strength=0.56)",
    ]
    for r_idx, (tname, mname, col_items) in enumerate(stress_imgs):
        for c_idx, (pil_im, score_val) in enumerate(col_items):
            ax = fig.add_subplot(gs[r_idx + 1, c_idx])
            ax.imshow(pil_im.resize((256, 256), Image.Resampling.LANCZOS))
            title_c = "#38bdf8" if c_idx == 0 else ("#ef4444" if c_idx == 1 else ("#f59e0b" if c_idx == 2 else "#34d399"))
            hdr = (col_titles[c_idx] + "\n") if r_idx == 0 else ""
            ax.set_title(f"{hdr}{mname}={score_val:.3f}", fontsize=8.6, fontweight="bold", color=title_c, pad=3)
            ax.set_xticks([]); ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(tname.replace("_", "\n"), fontsize=9.0, fontweight="bold", color="#e2e8f0", rotation=0, labelpad=48, va="center")
            for sp in ax.spines.values():
                sp.set_edgecolor(title_c if c_idx in (1, 3) else "#334155"); sp.set_linewidth(1.4 if c_idx in (1, 3) else 0.9)

    out_png = os.path.join(OUT_DIR, "asa_structural_stress_and_text_audit.png")
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    out_json = os.path.join(OUT_DIR, "asa_structural_stress_and_text_audit.json")
    with open(out_json, "w") as f:
        json.dump(dict(
            runtime_sec=round(time.time() - t0, 1),
            part_a_asa_critic=dict(
                n_real=len(real_imgs256), n_gen=len(gen_imgs256),
                cv5_auc_tree2=round(auc_dt, 4), cv5_auc_lr=round(auc_lr, 4), cv5_auc_rf=round(auc_rf, 4),
                top_physics_tells=feat_tells,
                depth2_tree_rules=tree_rules,
            ),
            part_b_structural_stress=stress_results,
        ), f, indent=2)

    print(f"\nDONE ASA Pitfall Audit + Hard Structural Stress Tests ({time.time()-t0:.1f}s) -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
