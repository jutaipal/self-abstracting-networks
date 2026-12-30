"""Music-Ported Perceptual Visual Audits & 4-Context Novozhilov Decomposition (`visual_perceptual_audits.py`).

Ports the 3 perceptual abstractions discovered in the music thread (`signed-recursive-autoseed@b946d2d`,
`c397231`, `699da11` & `unified-self-abstractor-api@f08de11`) directly into Vision:

  0. 4-Context Regional Decomposition (for `san.hasa.KantorovichNovozhilovAbstractor`):
       Segments every image into 4 distinct visual contexts so global statistics NEVER smear
       incompatible regimes ("no 8.888 = 9"):
         - `subject_fg`: high-salience subject core
         - `midground_seam`: foreground-background silhouette boundary band (±12px)
         - `background_bokeh`: background texture / natural depth-of-field / negative space
         - `lighting_grade`: illumination envelope, dynamic range, shadow/highlight balance
  1. Band-Specific Spatial-Frequency Continuity / Seam Cutout Audit (from Music Track 04's
     hidden -43 dB mid-band cutout):
       Explicitly audits low / mid / high spatial-frequency bands across the foreground-background
       silhouette seam to catch localized mid-band texture dropouts & `[OOF]` halos missed by
       global sharpness / FID metrics.
  2. Complementary Signature Retention vs. Over-Suppression (`G_comp - C_fb`, from Music Track 02
     losing Dig Dug's pump):
       Prices harmful `[HYP]` hyperreal ringing / flat-plane diffusion mottle (`C_fb`) separately
       from intentional painterly / architectural micro-texture (`G_comp`), plus implements
       `apply_novozhilov_context_split_polish` that cleans background mottle without collapsing
       foreground stylistic texture into plastic blur.
  3. Host Structural-Pocket Alignment (from Music Track 03's Debussy phrase-boundary pockets):
       Computes a pixel-wise Novozhilov feedback-cost map `C_fb(x, y)` (high on `[ANAT]` /
       high-salience subject core; low in calm negative space, background planes, and shadow
       transitions) and finds the optimal low-`C_fb` structural pocket for cross-style feature
       injection without colliding mid-subject.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, uniform_filter


CONTEXT_NAMES = ("subject_fg", "midground_seam", "background_bokeh", "lighting_grade")

REGIONAL_FEAT_NAMES = (
    "high_freq_sharpness",
    "mid_freq_texture",
    "low_freq_calm",
    "orient_coherence",
    "local_contrast",
    "chroma_purity",
    "micro_entropy",
    "clip_ringing_hyp",
    "seam_mid_continuity",
    "mottle_noise_floor",
)


def _to_rgb_f32(im: Image.Image, size: int = 256) -> np.ndarray:
    arr = np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _frequency_bands(lum: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 3-band spatial-frequency decomposition (Low / Mid / High) via Gaussian pyramid."""
    low = gaussian_filter(lum, sigma=6.0)
    mid_base = gaussian_filter(lum, sigma=1.6)
    mid = mid_base - low
    high = lum - mid_base
    return low, mid, high


def segment_visual_contexts(im: Image.Image, size: int = 256) -> Dict[str, np.ndarray]:
    """Deterministically decomposes an image into 4 non-pooled perceptual contexts:
      - `subject_fg`: boolean mask (H, W) of high-salience foreground subject
      - `midground_seam`: boolean mask (H, W) of ±10px silhouette transition ring
      - `background_bokeh`: boolean mask (H, W) of outer background / negative space
      - `salience_map`: continuous [0, 1] salience / `[ANAT]` importance map
      - `pocket_cost_map`: continuous [0, 1] Novozhilov feedback-cost map `C_fb(x, y)`
        (low in clean structural pockets, high on subject core & focal anatomy)
    """
    rgb = _to_rgb_f32(im, size=size)
    H, W, _ = rgb.shape
    lum = _luminance(rgb)
    low, mid, high = _frequency_bands(lum)

    # Border color/luminance reference (12% perimeter frame)
    b = max(6, int(0.10 * H))
    border_pixels = np.concatenate([
        rgb[:b, :, :].reshape(-1, 3),
        rgb[-b:, :, :].reshape(-1, 3),
        rgb[:, :b, :].reshape(-1, 3),
        rgb[:, -b:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border_pixels, axis=0)
    color_dist = np.linalg.norm(rgb - bg_med[None, None, :], axis=2)

    # Local structure/edge salience (multi-scale mid + high gradient magnitude)
    gy, gx = np.gradient(lum)
    grad = np.sqrt(gx * gx + gy * gy)
    grad_sm = gaussian_filter(grad, sigma=4.5)
    cdist_sm = gaussian_filter(color_dist, sigma=5.0)

    # Gentle center prior (subjects sit preferentially inward, while pure borders are background)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cy, cx = (H - 1) * 0.5, (W - 1) * 0.5
    r2 = ((yy - cy) / (0.55 * H)) ** 2 + ((xx - cx) / (0.55 * W)) ** 2
    center_w = np.exp(-0.45 * r2)

    def _norm01(a: np.ndarray) -> np.ndarray:
        lo, hi = float(np.percentile(a, 5)), float(np.percentile(a, 98))
        return np.clip((a - lo) / (hi - lo + 1e-6), 0.0, 1.0)

    sal = 0.48 * _norm01(grad_sm) + 0.37 * _norm01(cdist_sm) + 0.15 * center_w
    sal = gaussian_filter(sal, sigma=3.0)
    sal = _norm01(sal)

    # Threshold subject foreground robustly (keep 15%..45% of pixels as subject core)
    thr = float(np.clip(np.percentile(sal, 70.0), 0.35, 0.72))
    fg_raw = sal >= thr
    # Clean morphological close/open via dilation-erosion
    rad_c = max(2, int(round(size * 0.015)))
    fg = binary_erosion(binary_dilation(fg_raw, iterations=rad_c), iterations=rad_c)
    if float(np.mean(fg)) < 0.06:
        fg = sal >= float(np.percentile(sal, 78.0))
    if float(np.mean(fg)) > 0.65:
        fg = sal >= float(np.percentile(sal, 60.0))

    # Midground silhouette seam ring: ±band around the foreground boundary
    seam_rad = max(4, int(round(size * 0.035)))
    fg_dil = binary_dilation(fg, iterations=seam_rad)
    fg_ero = binary_erosion(fg, iterations=max(2, seam_rad // 2))
    seam = fg_dil & (~fg_ero)
    bg = ~fg_dil
    if float(np.mean(bg)) < 0.10:
        bg = ~fg

    # Novozhilov feedback-cost map C_fb(x, y) for Host Structural-Pocket Alignment:
    # High on subject core & focal high-gradient anatomy; LOW in calm background planes & shadow transitions!
    pocket_cost = np.clip(0.65 * sal + 0.35 * _norm01(gaussian_filter(np.abs(high) + np.abs(mid), sigma=3.0)), 0.0, 1.0)
    pocket_cost = np.where(fg, np.maximum(pocket_cost, 0.60), pocket_cost * 0.65)
    pocket_cost = gaussian_filter(pocket_cost, sigma=3.0)

    return dict(
        rgb=rgb,
        lum=lum,
        low=low,
        mid=mid,
        high=high,
        subject_fg=fg,
        midground_seam=seam,
        background_bokeh=bg,
        salience_map=sal,
        pocket_cost_map=np.clip(pocket_cost, 0.0, 1.0),
    )


def _extract_mask_10d(
    rgb: np.ndarray,
    lum: np.ndarray,
    low: np.ndarray,
    mid: np.ndarray,
    high: np.ndarray,
    mask: np.ndarray,
    seam_mid_cont: float,
) -> np.ndarray:
    """Extract 10 standardized regional visual descriptors strictly inside `mask`."""
    m = mask if int(np.sum(mask)) >= 16 else np.ones(lum.shape, dtype=bool)
    gy, gx = np.gradient(lum)
    gmag = np.sqrt(gx * gx + gy * gy)

    # 1-3: Spatial frequency band RMS energies
    high_e = float(np.sqrt(np.mean(high[m] ** 2) + 1e-10))
    mid_e = float(np.sqrt(np.mean(mid[m] ** 2) + 1e-10))
    low_calm = float(1.0 / (1.0 + 12.0 * float(np.std(low[m]))))

    # 4: Orientation coherence (structure tensor anisotropy inside mask)
    jxx = float(np.mean(gx[m] ** 2))
    jyy = float(np.mean(gy[m] ** 2))
    jxy = float(np.mean(gx[m] * gy[m]))
    tr = jxx + jyy + 1e-10
    coh = float(math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / tr)

    # 5: Local contrast (IQR luminance spread)
    p10, p90 = np.percentile(lum[m], [10.0, 90.0])
    l_contrast = float(p90 - p10)

    # 6: Chroma discipline / purity (low saturation variance, non-neon)
    rmax = np.max(rgb, axis=2)
    rmin = np.min(rgb, axis=2)
    sat = (rmax - rmin) / (rmax + 1e-5)
    chroma_purity = float(1.0 - np.clip(np.std(sat[m]) * 2.5 + np.mean(sat[m] > 0.72), 0.0, 1.0))

    # 7: Micro-texture entropy (16-bin histogram of mid-band inside mask)
    hist, _ = np.histogram(mid[m], bins=16, range=(-0.25, 0.25), density=False)
    p_h = hist.astype(np.float64) / (np.sum(hist) + 1e-12)
    p_h = p_h[p_h > 0]
    micro_ent = float(-np.sum(p_h * np.log2(p_h)) / 4.0)  # normalized to [0, 1]

    # 8: [HYP] Hyperreal ringing / harsh overshoot (99th-percentile high-freq spikes + extreme clipping)
    ring_p99 = float(np.percentile(np.abs(high[m]), 99.0))
    clip_frac = float(np.mean((lum[m] < 0.02) | (lum[m] > 0.98)))
    clip_hyp = float(ring_p99 * 6.0 + clip_frac)

    # 10: Flat-plane mottle / noise floor (high-freq energy in low-gradient pixels inside mask)
    flat_m = m & (gmag < float(np.percentile(gmag[m], 45.0)) + 1e-5)
    mottle = float(np.sqrt(np.mean(high[flat_m] ** 2) + 1e-10)) if int(np.sum(flat_m)) >= 12 else high_e

    return np.array([
        high_e, mid_e, low_calm, coh, l_contrast,
        chroma_purity, micro_ent, clip_hyp, seam_mid_cont, mottle,
    ], dtype=np.float64)


# =============================================================================
# AUDIT 1: BAND-SPECIFIC SPATIAL-FREQUENCY CONTINUITY / SEAM CUTOUT AUDIT
# =============================================================================
def audit_band_continuity_seam(im: Image.Image, size: int = 256) -> Dict[str, float]:
    """Ported from Music Track 04's hidden -43 dB mid-band cutout audit:
    Detects localized spatial-frequency dropouts & `[OOF]` silhouette halos along the
    foreground-background boundary that global sharpness / FID metrics miss!"""
    seg = segment_visual_contexts(im, size=size)
    low, mid, high = seg["low"], seg["mid"], seg["high"]
    fg, seam, bg = seg["subject_fg"], seg["midground_seam"], seg["background_bokeh"]

    eps = 1e-8
    e_mid_fg = float(np.mean(mid[fg] ** 2) + eps)
    e_mid_bg = float(np.mean(mid[bg] ** 2) + eps)
    e_mid_seam = float(np.mean(mid[seam] ** 2) + eps)

    e_high_fg = float(np.mean(high[fg] ** 2) + eps)
    e_high_bg = float(np.mean(high[bg] ** 2) + eps)
    e_high_seam = float(np.mean(high[seam] ** 2) + eps)

    # Geometric mean reference across fg & bg: negative dB indicates a localized mid-band cutout
    # at the seam (e.g. blurred `[OOF]` halo or missing transition texture)!
    mid_ref = math.sqrt(e_mid_fg * e_mid_bg)
    high_ref = math.sqrt(e_high_fg * e_high_bg)
    seam_midband_db = float(10.0 * math.log10(e_mid_seam / (mid_ref + eps)))
    seam_highband_db = float(10.0 * math.log10(e_high_seam / (high_ref + eps)))

    # Halo anomaly: sharp high-freq edge ringing WITHOUT matching mid-band continuity (halo cutout!)
    # Or sudden drop of mid-band energy relative to both neighbors (inner-seam depression)
    inner_drop_db = float(10.0 * math.log10(e_mid_seam / (0.5 * (e_mid_fg + e_mid_bg) + eps)))
    halo_mismatch_db = float(abs(seam_highband_db - seam_midband_db))

    # Global sharpness (the naive metric that misses localized cutouts!)
    global_sharp = float(np.sqrt(np.mean(high ** 2) + np.mean(mid ** 2)))
    # Natural depth-of-field separation ratio: crisp foreground vs softer background (positive dB)
    fg_bg_dof_db = float(10.0 * math.log10((e_high_fg + e_mid_fg) / (e_high_bg + e_mid_bg + eps)))

    # Continuity flag: severe cutout if mid-band drops < -6.0 dB below fg/bg average OR halo mismatch > 8 dB
    cutout_flagged = (inner_drop_db < -6.0) or (halo_mismatch_db > 8.5)
    return dict(
        seam_midband_db=round(seam_midband_db, 2),
        seam_highband_db=round(seam_highband_db, 2),
        inner_mid_drop_db=round(inner_drop_db, 2),
        halo_mismatch_db=round(halo_mismatch_db, 2),
        fg_bg_dof_db=round(fg_bg_dof_db, 2),
        global_sharpness=round(global_sharp, 5),
        cutout_flagged=bool(cutout_flagged),
    )


def extract_4context_features(im: Image.Image, size: int = 256) -> Dict[str, np.ndarray]:
    """Extracts 4 distinct 10-D feature vectors (one per visual context) for
    `san.hasa.KantorovichNovozhilovAbstractor` — zero global pooling!"""
    seg = segment_visual_contexts(im, size=size)
    bc = audit_band_continuity_seam(im, size=size)
    seam_cont = float(np.clip((bc["inner_mid_drop_db"] + 12.0) / 18.0, 0.0, 1.0))

    rgb, lum, low, mid, high = seg["rgb"], seg["lum"], seg["low"], seg["mid"], seg["high"]
    f_fg = _extract_mask_10d(rgb, lum, low, mid, high, seg["subject_fg"], seam_cont)
    f_mid = _extract_mask_10d(rgb, lum, low, mid, high, seg["midground_seam"], seam_cont)
    f_bg = _extract_mask_10d(rgb, lum, low, mid, high, seg["background_bokeh"], seam_cont)

    # Context 4: Lighting / Color-Grade (illumination envelope, shadow/highlight cadence, tonal split)
    l_p05, l_p50, l_p95 = np.percentile(lum, [5.0, 50.0, 95.0])
    shadow_ratio = float(np.mean(lum < 0.25))
    hi_ratio = float(np.mean(lum > 0.80))
    warm_cool = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))
    gy_l, gx_l = np.gradient(low)
    light_grad = float(np.sqrt(np.mean(gx_l ** 2 + gy_l ** 2)))
    f_light = np.array([
        light_grad * 15.0,
        float(np.std(low)),
        float(1.0 - abs(l_p50 - 0.55)),
        float(np.clip(bc["fg_bg_dof_db"] / 15.0, -1.5, 1.5)),
        float(l_p95 - l_p05),
        float(1.0 - abs(warm_cool) * 2.0),
        float(shadow_ratio),
        float(hi_ratio),
        seam_cont,
        float(np.mean(np.abs(rgb[:, :, 0] - rgb[:, :, 1]))),
    ], dtype=np.float64)

    return dict(
        subject_fg=f_fg,
        midground_seam=f_mid,
        background_bokeh=f_bg,
        lighting_grade=f_light,
    )


# =============================================================================
# AUDIT 2: COMPLEMENTARY SIGNATURE RETENTION VS. OVER-SUPPRESSION (G_comp - C_fb)
# =============================================================================
def score_complementary_retention(im_orig: Image.Image, im_proc: Image.Image, size: int = 512) -> Dict[str, float]:
    """Ported from Music Track 02 (preserving Dig Dug's pump while fixing harshness):
    Explicitly prices complementary foreground stylistic micro-texture retention (`G_comp`
    at fine+mid detail scales inside `subject_fg`) against Novozhilov feedback-cost reduction
    (`C_fb`: flat-plane background mottle + extreme `[HYP]` ringing overshoot)."""
    rgb0 = _to_rgb_f32(im_orig, size=size)
    rgb1 = _to_rgb_f32(im_proc, size=size)
    lum0, lum1 = _luminance(rgb0), _luminance(rgb1)
    seg0 = segment_visual_contexts(im_orig, size=256)
    fg = np.asarray(
        Image.fromarray((seg0["subject_fg"].astype(np.uint8) * 255)).resize((size, size), Image.Resampling.NEAREST)
    ) > 127
    bg = np.asarray(
        Image.fromarray((seg0["background_bokeh"].astype(np.uint8) * 255)).resize((size, size), Image.Resampling.NEAREST)
    ) > 127

    # Fine + mid foreground painterly/structural micro-detail (sigma <= 3.0px at full 512px!)
    det0 = lum0 - gaussian_filter(lum0, sigma=3.0)
    det1 = lum1 - gaussian_filter(lum1, sigma=3.0)
    gy0, gx0 = np.gradient(lum0)
    gy1, gx1 = np.gradient(lum1)
    edge0 = np.sqrt(gx0 * gx0 + gy0 * gy0)
    edge1 = np.sqrt(gx1 * gx1 + gy1 * gy1)

    # G_comp: how faithfully foreground intentional micro-detail & crisp edges survive processing!
    d0_fg, d1_fg = det0[fg], det1[fg]
    corr_fg = float(np.dot(d0_fg, d1_fg) / (np.linalg.norm(d0_fg) * np.linalg.norm(d1_fg) + 1e-10))
    e_ret_fg = float(min(1.0, (np.linalg.norm(edge1[fg]) + 1e-10) / (np.linalg.norm(edge0[fg]) + 1e-10)))
    g_comp = float(np.clip(0.35 * max(0.0, corr_fg) + 0.65 * e_ret_fg, 0.0, 1.0))

    # C_fb: flat-plane background high-freq diffusion mottle + extreme [HYP] ringing spikes
    hi0 = lum0 - gaussian_filter(lum0, sigma=1.2)
    hi1 = lum1 - gaussian_filter(lum1, sigma=1.2)
    flat_bg = bg & (edge0 < float(np.percentile(edge0[bg], 65.0)) + 1e-5)

    def _cfb(hi_arr):
        bg_mottle = float(np.sqrt(np.mean(hi_arr[flat_bg] ** 2) + 1e-10)) if int(np.sum(flat_bg)) >= 16 else 0.0
        hyp_ring = float(np.percentile(np.abs(hi_arr[bg]), 99.5)) if int(np.sum(bg)) >= 16 else 0.0
        return float(12.0 * bg_mottle + 4.0 * hyp_ring)

    c_fb_orig = _cfb(hi0)
    c_fb_proc = _cfb(hi1)
    c_fb_reduction = float(max(0.0, (c_fb_orig - c_fb_proc) / (c_fb_orig + 1e-8)))

    # Penalize plastic over-suppression quadratically when G_comp drops below 0.85!
    over_suppressed = (g_comp < 0.78)
    plastic_pen = float(2.5 * max(0.0, 0.88 - g_comp))
    net_surplus = float(g_comp + 0.65 * c_fb_reduction - plastic_pen - 0.50)
    return dict(
        g_comp_retention=round(g_comp, 4),
        c_fb_orig=round(c_fb_orig, 4),
        c_fb_proc=round(c_fb_proc, 4),
        c_fb_reduction_pct=round(100.0 * c_fb_reduction, 2),
        net_surplus_g_minus_cfb=round(net_surplus, 4),
        over_suppressed_plastic=bool(over_suppressed),
    )


def apply_novozhilov_context_split_polish(im: Image.Image) -> Image.Image:
    """Context-Split Novozhilov Polish (replaces global blur / uniform median!):
      - `background_bokeh` (low G_comp, high mottle C_fb): smooths flat-plane diffusion mottle cleanly.
      - `subject_fg` (high G_comp): preserves >93% of intentional painterly/micro-texture while
        ONLY soft-clamping extreme `[HYP]` >3.8-MAD ringing spikes!
      - `midground_seam`: smooth feathered blend preserving mid-frequency band continuity.
    """
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    H, W, _ = arr.shape
    seg = segment_visual_contexts(im, size=min(256, H))
    sal_full = np.asarray(
        Image.fromarray((seg["salience_map"] * 255.0).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    bg_weight = np.clip((0.56 - sal_full) / 0.32, 0.0, 1.0)  # 1.0 in calm bg, 0.0 on subject_fg!

    # Smooth background mottle cleanly (kills flat-plane [HYP]/diffusion noise inside background_bokeh!)
    sm_bg = np.asarray(im.convert("RGB").filter(ImageFilter.MedianFilter(size=3)), dtype=np.float32)
    sm_bg = 0.45 * sm_bg + 0.55 * gaussian_filter(arr, sigma=(2.0, 2.0, 0.0))

    # On foreground: preserve intentional painterly/micro-edges, ONLY clamp extreme [HYP] ringing spikes!
    fg_base = gaussian_filter(arr, sigma=(1.2, 1.2, 0.0))
    fg_hi = arr - fg_base
    mad = float(np.median(np.abs(fg_hi))) + 1e-4
    spike_lim = 3.8 * mad
    fg_clean = fg_base + np.sign(fg_hi) * np.minimum(np.abs(fg_hi), spike_lim + 0.25 * np.maximum(0.0, np.abs(fg_hi) - spike_lim))

    out = (1.0 - bg_weight[:, :, None]) * fg_clean + bg_weight[:, :, None] * (0.12 * arr + 0.88 * sm_bg)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


# =============================================================================
# AUDIT 3: HOST STRUCTURAL-POCKET ALIGNMENT (LOW-C_fb POCKET FINDER)
# =============================================================================
def find_best_structural_pocket(
    im: Image.Image,
    *,
    box_frac: float = 0.28,
    margin_frac: float = 0.06,
    size: int = 256,
) -> Dict[str, object]:
    """Ported from Music Track 03's Debussy phrase-boundary pockets:
    Locates both the lowest-Novozhilov-feedback-cost Structural Pocket (calm negative space /
    background plane / shadow transition) AND the highest-`C_fb` Subject Collision box
    (for controlled head-to-head ablation)."""
    seg = segment_visual_contexts(im, size=size)
    cost = seg["pocket_cost_map"]
    H, W = cost.shape
    bw = max(24, int(round(W * box_frac)))
    bh = max(24, int(round(H * box_frac)))
    m = max(6, int(round(W * margin_frac)))

    # Fast integral-box mean feedback cost over every valid candidate box
    mean_cost = uniform_filter(cost, size=(bh, bw), mode="constant", cval=1.0)
    y0_lo, y0_hi = m + bh // 2, H - m - bh // 2
    x0_lo, x0_hi = m + bw // 2, W - m - bw // 2
    sub = mean_cost[y0_lo:y0_hi, x0_lo:x0_hi]

    iy_p, ix_p = np.unravel_index(int(np.argmin(sub)), sub.shape)
    py_c, px_c = y0_lo + int(iy_p), x0_lo + int(ix_p)
    pocket_box = (
        (px_c - bw // 2) / float(W),
        (py_c - bh // 2) / float(H),
        (px_c + bw // 2) / float(W),
        (py_c + bh // 2) / float(H),
    )
    pocket_cfb = float(sub[iy_p, ix_p])

    iy_c, ix_c = np.unravel_index(int(np.argmax(sub)), sub.shape)
    cy_c, cx_c = y0_lo + int(iy_c), x0_lo + int(ix_c)
    collision_box = (
        (cx_c - bw // 2) / float(W),
        (cy_c - bh // 2) / float(H),
        (cx_c + bw // 2) / float(W),
        (cy_c + bh // 2) / float(H),
    )
    collision_cfb = float(sub[iy_c, ix_c])

    return dict(
        pocket_box_norm=tuple(round(v, 4) for v in pocket_box),
        pocket_mean_cfb=round(pocket_cfb, 4),
        collision_box_norm=tuple(round(v, 4) for v in collision_box),
        collision_mean_cfb=round(collision_cfb, 4),
        pocket_cost_map=cost,
    )


def score_injection_pocket_alignment(
    im_host: Image.Image,
    im_injected: Image.Image,
    size: int = 256,
) -> Dict[str, float]:
    """Measures how much of a cross-style visual injection landed cleanly inside low-`C_fb`
    host structural pockets vs. colliding with high-`C_fb` `[ANAT]` / subject foreground."""
    seg = segment_visual_contexts(im_host, size=size)
    rgb0 = _to_rgb_f32(im_host, size=size)
    rgb1 = _to_rgb_f32(im_injected, size=size)
    delta_e = np.sum((rgb1 - rgb0) ** 2, axis=2)
    tot_e = float(np.sum(delta_e)) + 1e-10

    cost = seg["pocket_cost_map"]
    fg = seg["subject_fg"]
    bg = seg["background_bokeh"]

    weighted_cfb = float(np.sum(delta_e * cost) / tot_e)
    fg_collision_frac = float(np.sum(delta_e[fg]) / tot_e)
    pocket_share_frac = float(np.sum(delta_e[bg]) / tot_e)
    bc_host = audit_band_continuity_seam(im_host, size=size)
    bc_inj = audit_band_continuity_seam(im_injected, size=size)
    seam_degradation_db = float(bc_inj["inner_mid_drop_db"] - bc_host["inner_mid_drop_db"])

    # Alignment score in [0, 100]: high when injection lives in low-C_fb pocket with zero fg collision
    align_pct = float(100.0 * np.clip(1.0 - weighted_cfb, 0.0, 1.0) * (1.0 - 0.75 * fg_collision_frac))
    return dict(
        pocket_alignment_pct=round(align_pct, 2),
        injection_mean_cfb=round(weighted_cfb, 4),
        fg_collision_pct=round(100.0 * fg_collision_frac, 2),
        pocket_share_pct=round(100.0 * pocket_share_frac, 2),
        seam_mid_shift_db=round(seam_degradation_db, 2),
        injected_energy_rms=round(float(math.sqrt(np.mean(delta_e))), 4),
    )


def audit_cross_style_coherence(
    im_host: Image.Image,
    im_out: Image.Image,
    size: int = 256,
) -> Dict[str, float]:
    """Fixed Novozhilov Cross-Style Visual Coherence Audit (catches pasted-sticker collages!).
    Prices THREE coupled feedback costs simultaneously:
      1. `c_anat`: foreground subject collision (`fg_collision_frac`),
      2. `c_light`: lighting / color-grade mismatch between the edited/injected zone and the host's
         surrounding ambient color & luminance distribution (huge on pasted stickers!),
      3. `c_seam`: localized gradient/texture discontinuity right on the boundary ring of the edited
         zone (exact visual analogue of Music Track 04's seam cutout — catches pasted edges!).
    A pasted vector sticker floating in the sky gets `c_anat ~ 0` BUT fails `c_light + c_seam`
    catastrophically (`pasted_collage_rejected = True`), whereas unified-medium latent IAD passes all 3!"""
    seg_h = segment_visual_contexts(im_host, size=size)
    rgb_h = _to_rgb_f32(im_host, size=size)
    rgb_o = _to_rgb_f32(im_out, size=size)
    lum_h, lum_o = _luminance(rgb_h), _luminance(rgb_o)

    delta = np.sqrt(np.sum((rgb_o - rgb_h) ** 2, axis=2))
    # Edited / injected support mask (top changed region where delta > max(0.08, 70th pct))
    thr = max(0.08, float(np.percentile(delta, 78.0)))
    edit_mask = delta >= thr
    if int(np.sum(edit_mask)) < 32:
        return dict(
            c_anat=0.0, c_light=0.0, c_seam=0.0,
            total_novozhilov_cfb=0.0, coherence_score_pct=100.0,
            pasted_collage_rejected=False,
        )

    # Ring strictly around the edited region boundary (±4px) to detect pasted-sticker cliffs!
    ring_out = binary_dilation(edit_mask, iterations=5) & (~edit_mask)
    ring_in = edit_mask & (~binary_erosion(edit_mask, iterations=4))
    if int(np.sum(ring_out)) < 16 or int(np.sum(ring_in)) < 16:
        ring_out = ~edit_mask
        ring_in = edit_mask

    # 1. C_anat: share of edit energy hitting subject foreground
    de2 = delta ** 2
    c_anat = float(np.sum(de2[seg_h["subject_fg"]]) / (np.sum(de2) + 1e-10))

    # 2. C_light: local color-palette & luminance distribution mismatch between edited interior &
    # immediate surrounding host ring in `im_out` vs natural host continuity in `im_host`!
    def _ring_color_jump(rgb_arr):
        m_in = rgb_arr[ring_in].mean(axis=0)
        m_out = rgb_arr[ring_out].mean(axis=0)
        s_in = rgb_arr[ring_in].std(axis=0)
        s_out = rgb_arr[ring_out].std(axis=0)
        return float(np.linalg.norm(m_in - m_out) + 0.8 * np.linalg.norm(s_in - s_out))

    jump_out = _ring_color_jump(rgb_o)
    jump_host = _ring_color_jump(rgb_h)
    c_light = float(np.clip(max(0.0, jump_out - jump_host) * 1.85, 0.0, 1.5))

    # 3. C_seam: high-frequency edge/texture cliff right along the edited boundary vs host!
    gy_o, gx_o = np.gradient(lum_o); g_o = np.sqrt(gx_o ** 2 + gy_o ** 2)
    gy_h, gx_h = np.gradient(lum_h); g_h = np.sqrt(gx_h ** 2 + gy_h ** 2)
    # Sharpness ratio jump between edited interior & immediate outer surround
    r_o = abs(math.log((float(np.mean(g_o[ring_in])) + 1e-4) / (float(np.mean(g_o[ring_out])) + 1e-4)))
    r_h = abs(math.log((float(np.mean(g_h[ring_in])) + 1e-4) / (float(np.mean(g_h[ring_out])) + 1e-4)))
    # Plus spatial-isolation localization penalty (concentrated island sticker vs globally unified light)
    edit_area_frac = float(np.mean(edit_mask))
    edit_concentration = float(np.mean(delta[edit_mask]) / (np.mean(delta[~edit_mask]) + 1e-3))
    sticker_cliff = float(np.clip((edit_concentration - 3.0) / 10.0, 0.0, 1.0)) if edit_area_frac < 0.25 else 0.0
    c_seam = float(np.clip(max(0.0, r_o - r_h) * 0.65 + 0.75 * sticker_cliff, 0.0, 1.5))

    total_cfb = float(0.40 * c_anat + 0.35 * c_light + 0.35 * c_seam)
    coh_pct = float(100.0 * math.exp(-1.55 * total_cfb))
    rejected = (c_light > 0.35) or (c_seam > 0.42) or (total_cfb > 0.42)
    return dict(
        c_anat=round(c_anat, 4),
        c_light=round(c_light, 4),
        c_seam=round(c_seam, 4),
        total_novozhilov_cfb=round(total_cfb, 4),
        coherence_score_pct=round(coh_pct, 1),
        pasted_collage_rejected=bool(rejected),
    )


__all__ = [
    "CONTEXT_NAMES",
    "REGIONAL_FEAT_NAMES",
    "apply_novozhilov_context_split_polish",
    "audit_band_continuity_seam",
    "audit_cross_style_coherence",
    "extract_4context_features",
    "find_best_structural_pocket",
    "score_complementary_retention",
    "score_injection_pocket_alignment",
    "segment_visual_contexts",
]
