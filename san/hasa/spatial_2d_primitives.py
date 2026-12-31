"""Universal 2D Spatial, Morphological & Graph-Blob Primitives (`san.hasa.spatial_2d_primitives`).

Domain-agnostic, zero-torch, pure-NumPy extractor turning any 2D grayscale `(H, W)` or
multi-channel `(H, W, C)` field (radiology scans, histopathology tissue patches, galaxy
images, weather grids, fluid fields) into readable, physically meaningful features:
  - Intensity distribution moments (mean, std, q10/q50/q90, skew, dark/bright fractions)
  - Bilateral & radial symmetry (left-right asymmetry, top-bottom asymmetry, center-vs-border)
  - 2D gradient, Laplacian sharpness, and directional anisotropy
  - Thresholded 2D BFS connected-component blob topology (blob count, largest blob area,
    perimeter-to-area compactness for bright & dark structures — reusing `grid_to_graph`!)
  - 2D FFT radial frequency bands (low-frequency diffuse haze vs. high-frequency granularity)
  - Optional color-channel ratios & contrasts for RGB `(H, W, 3)` images (e.g. H&E pathology)
"""
from __future__ import annotations

from collections import deque
from typing import List, Tuple
import numpy as np


def _binary_blob_stats(mask: np.ndarray) -> Tuple[float, float, float]:
    """Fast 4-neighbor BFS connected-component stats on a `(H, W)` binary mask.
    Returns `(n_blobs, max_blob_area_frac, mean_perim_to_area)`."""
    H, W = mask.shape
    vis = np.zeros((H, W), dtype=bool)
    n_blobs = 0
    max_area = 0
    perim_ratios: List[float] = []
    for r in range(H):
        for c in range(W):
            if mask[r, c] and not vis[r, c]:
                n_blobs += 1
                area = 0
                perim = 0
                q = deque([(r, c)])
                vis[r, c] = True
                while q:
                    cr, cc = q.popleft()
                    area += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W:
                            if mask[nr, nc]:
                                if not vis[nr, nc]:
                                    vis[nr, nc] = True
                                    q.append((nr, nc))
                            else:
                                perim += 1
                        else:
                            perim += 1
                if area > max_area:
                    max_area = area
                if area >= 2:
                    perim_ratios.append(float(perim) / float(area))
    tot = float(H * W)
    mean_pa = float(np.mean(perim_ratios)) if perim_ratios else 0.0
    return float(n_blobs), float(max_area) / max(tot, 1.0), mean_pa


def extract_2d_field_features(img: np.ndarray) -> Tuple[np.ndarray, List[str], List[str]]:
    """Extract universal 2D spatial, symmetry, texture, FFT, and blob-graph features."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    is_rgb = (arr.ndim == 3 and arr.shape[-1] == 3)
    gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) if is_rgb else arr
    # Normalize intensity cleanly to [0, 1] if 8-bit [0, 255]
    if float(np.max(gray)) > 1.5:
        gray = gray / 255.0
        if is_rgb:
            arr = arr / 255.0

    H, W = gray.shape
    mu = float(np.mean(gray))
    sd = float(np.std(gray)) + 1e-8
    q10, q50, q90 = [float(v) for v in np.quantile(gray, [0.10, 0.50, 0.90])]
    skew = float(np.mean(((gray - mu) / sd) ** 3))
    bright_mask = gray > (mu + 0.75 * sd)
    dark_mask = gray < (mu - 0.75 * sd)
    bright_frac = float(np.mean(bright_mask))
    dark_frac = float(np.mean(dark_mask))

    # Bilateral & radial symmetry
    lr_asym = float(np.mean(np.abs(gray - gray[:, ::-1])))
    ud_asym = float(np.mean(np.abs(gray - gray[::-1, :])))
    r0, r1 = H // 4, max(H // 4 + 1, 3 * H // 4)
    c0, c1 = W // 4, max(W // 4 + 1, 3 * W // 4)
    center_mu = float(np.mean(gray[r0:r1, c0:c1]))
    center_sd = float(np.std(gray[r0:r1, c0:c1]))
    border_mask = np.ones((H, W), dtype=bool)
    border_mask[r0:r1, c0:c1] = False
    border_mu = float(np.mean(gray[border_mask])) if np.any(border_mask) else mu
    center_minus_border = center_mu - border_mu

    # 2D finite-difference gradients, sharpness (Laplacian), and directional anisotropy
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    gx_c = gx[:-1, :]
    gy_c = gy[:, :-1]
    gmag = np.sqrt(gx_c ** 2 + gy_c ** 2)
    grad_mean = float(np.mean(gmag))
    grad_std = float(np.std(gmag))
    aniso = float(np.mean(np.abs(gx_c)) - np.mean(np.abs(gy_c)))
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    lap_energy = float(np.mean(lap ** 2))

    # 2D Connected-component blob walks (bright & dark structures!)
    nb_b, max_b, pa_b = _binary_blob_stats(bright_mask)
    nb_d, max_d, pa_d = _binary_blob_stats(dark_mask)

    # 2D FFT radial power spectrum (low-freq diffuse haze vs. high-freq fine texture!)
    F = np.abs(np.fft.fftshift(np.fft.fft2(gray - mu))) ** 2
    yy, xx = np.ogrid[:H, :W]
    rad = np.sqrt(((yy - H / 2.0) / max(H / 2.0, 1.0)) ** 2 + ((xx - W / 2.0) / max(W / 2.0, 1.0)) ** 2)
    tot_p = float(np.sum(F)) + 1e-12
    fft_low = float(np.sum(F[rad <= 0.25])) / tot_p
    fft_high = float(np.sum(F[rad >= 0.55])) / tot_p

    vals = [
        mu, sd, q10, q50, q90, skew, bright_frac, dark_frac,
        lr_asym, ud_asym, center_mu, center_sd, center_minus_border,
        grad_mean, grad_std, aniso, lap_energy,
        nb_b, max_b, pa_b, nb_d, max_d, pa_d,
        fft_low, fft_high,
    ]
    names = [
        "img_mean", "img_std", "img_q10", "img_q50", "img_q90", "img_skew", "img_bright_frac", "img_dark_frac",
        "img_lr_asym", "img_ud_asym", "img_center_mu", "img_center_std", "img_center_minus_border",
        "img_grad_mean", "img_grad_std", "img_aniso", "img_lap_energy",
        "blob_bright_n", "blob_bright_max", "blob_bright_compact", "blob_dark_n", "blob_dark_max", "blob_dark_compact",
        "fft_low_share", "fft_high_share",
    ]
    units = [
        "lum", "lum", "lum", "lum", "lum", "dimless", "frac", "frac",
        "asym", "asym", "lum", "lum", "lum_diff",
        "grad", "grad", "grad", "lap",
        "count", "frac", "ratio", "count", "frac", "ratio",
        "frac", "frac",
    ]

    if is_rgb:
        r_m, g_m, b_m = float(np.mean(arr[:, :, 0])), float(np.mean(arr[:, :, 1])), float(np.mean(arr[:, :, 2]))
        r_s, g_s, b_s = float(np.std(arr[:, :, 0])), float(np.std(arr[:, :, 1])), float(np.std(arr[:, :, 2]))
        vals.extend([r_m, g_m, b_m, r_s, g_s, b_s, r_m - b_m, r_m - g_m, b_m - g_m])
        names.extend(["rgb_r_mu", "rgb_g_mu", "rgb_b_mu", "rgb_r_std", "rgb_g_std", "rgb_b_std", "rgb_r_minus_b", "rgb_r_minus_g", "rgb_b_minus_g"])
        units.extend(["col_mu", "col_mu", "col_mu", "col_sd", "col_sd", "col_sd", "col_diff", "col_diff", "col_diff"])

    return np.asarray(vals, dtype=np.float64), names, units


def extract_2d_dataset_features(images: np.ndarray) -> Tuple[np.ndarray, List[str], List[str]]:
    """Batch-extract 2D morphological/spatial features for `(N, H, W)` or `(N, H, W, C)` arrays."""
    imgs = np.asarray(images)
    rows = []
    names, units = [], []
    for i in range(len(imgs)):
        v, names, units = extract_2d_field_features(imgs[i])
        rows.append(v)
    return np.vstack(rows), names, units


__all__ = [
    "extract_2d_dataset_features",
    "extract_2d_field_features",
]
