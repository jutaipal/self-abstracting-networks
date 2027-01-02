#!/usr/bin/env python3
"""
METAPAINTER STUDIO MK.IV — Standalone Local & `/www` Self-Hosted Visual Studio Server

Drop-in sibling to `HYPERTONE STUDIO MK.I` (`hypertone_studio_server.py`):
  - Serves `METAPAINTER MK.IV` UI directly at `GET /` with relative `./api/...` endpoints
    (100% Nginx `/www/metapainter/` reverse-proxy ready, zero container/CORS headaches!)
  - Implements real **Riemannian Sigma^-1 Orthogonal Control Projection + `RELAX` Dial**
    calibrated on the 156-image visual manifold (`stage34_sigma_inv_calibration.json`)
  - Supports **Live User-Artwork Ingestion (`POST ./api/ingest_image`)** with exact
    3-Level Dual-Visual-Codec **MDL Novelty Gate (`Delta L_MDL < 0`)**, spawning dynamic
    paired `A·HOST / B·NEST` sliders (`U1..Un`) or merging into a personal style pool!
  - Wires all **8 Higher-Order Visual Counterpoint Operators** (`Value Invert`, `Symmetry`,
    `Macro/Micro Scale`, `Q<->A Dialogue`, `Palette Modulate`, `Lock Host`, `Reseed`)
  - Exposes **1-Click `HYPERTONE STUDIO` Audio-Visual Sync (`POST ./api/audio_sync`)**
  - Runs on RTX 3060 `stabilityai/sd-turbo` when CUDA + diffusers are available, OR runs
    instant zero-GPU curl-fluid + morphogenesis synthesis (`--no-gpu` or CPU fallback)!

Usage:
    python3 visionary_creativity/metapainter_studio_server.py --host 127.0.0.1 --port 8769
    python3 visionary_creativity/metapainter_studio_server.py --host 127.0.0.1 --port 8769 --no-gpu
"""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import io
import json
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

MAX_POST_BYTES = 25 * 1024 * 1024  # 25 MB safety cap against oversized/malformed uploads


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

MK1_DIR = os.path.join(SCRIPT_DIR, "results", "stage31_metapainter_mki")
MK4_DIR = os.path.join(SCRIPT_DIR, "results", "stage34_metapainter_mkiv")
MK5_DIR = os.path.join(SCRIPT_DIR, "results", "stage35_metapainter_mkv")
MK4_HTML_PATH = os.path.join(MK4_DIR, "metapainter_mkiv_instrument.html")
MK5_HTML_PATH = os.path.join(MK5_DIR, "metapainter_mkv_instrument.html")
PWA_FILES = {
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
    "/sw.js": ("sw.js", "application/javascript; charset=utf-8"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
}

from visionary_creativity.metapainter_mkv_primitives import (
    FINE_ART_PROMPT,
    KINTSUGI_SEAM_PROMPT,
    MASTERPIECE_PROMPT,
    ORDINARY_WORK_PROMPT,
    PHOTO_PLAIN_PROMPT,
    ReversibleImageResidualCanvas,
    apply_kintsugi_and_art_clip_vectors,
    compute_orthogonal_wormhole_jump,
    compute_procedural_wormhole_jump,
    f45_local_edge_contrast_audit,
    parse_semantic_visual_instruction,
    render_kintsugi_seam_overlay,
)


def _active_ui_dir_and_html() -> Tuple[str, str]:
    if os.path.exists(MK5_HTML_PATH):
        return MK5_DIR, MK5_HTML_PATH
    return MK4_DIR, MK4_HTML_PATH

COMMUNITY_PROMPTS = [
    "borderless macro close-up photography of luminous cobalt ultramarine and vermilion liquid pigment waves, deep atmospheric refraction, rich chiaroscuro depth",
    "borderless macro close-up photography of serene glacial celadon mist and sculptural translucent alabaster currents, calm Nordic negative space",
    "borderless macro close-up photography of deep obsidian indigo ocean abyss and glowing bioluminescent turquoise coral light, rich chiaroscuro depth",
    "borderless macro close-up photography of dramatic lampblack charcoal ink wash and carved ivory organic mycelium filaments, sculptural depth",
    "borderless macro close-up photography of quiet warm alabaster pearl veil and delicate sunlit molten gold mineral folds, extreme minimalism",
    "borderless macro close-up photography of radiant molten amber sienna and deep Prussian blue liquid silk vortices, luminous atmospheric depth",
]
CHEM_PROMPTS = {
    "coral": "full-bleed edge-to-edge borderless macro organic branching bioluminescent coral reef filigree and glowing translucent sculptural capillaries",
    "veins": "full-bleed edge-to-edge borderless macro delicate molten gold kintsugi mineral veins and fine sumi-e ink dendritic rivers in marble",
    "cells": "full-bleed edge-to-edge borderless macro translucent cellular botanical pearl blooms and luminous subsurface droplets in calm mist",
    "silk": "full-bleed edge-to-edge borderless macro sweeping marbled suminagashi liquid silk ribbons and optical glass fluid currents",
}
STOCK_PROMPT = "generic corporate stock photograph, flat commercial studio lighting, boring everyday object on plain white background, stock photo"
SUBTRACT_PROMPT = "full-bleed edge-to-edge borderless ultra-minimalist serene atmospheric mist, vast calm negative space, pure quiet tonal harmony"
PEAK_PROMPT = "full-bleed edge-to-edge borderless sculptural thick impasto mineral relief texture, dramatic chiaroscuro light ridges, rich tactile depth"
HANDMADE_PROMPT = "full-bleed edge-to-edge borderless organic hand-worked mineral pigment granulation, tactile raw linen tooth, subtle hand-crafted brushwork"

BASE_PALETTES = {
    "deeps": np.array([[18, 22, 42], [24, 38, 46], [8, 12, 22], [16, 15, 14], [172, 164, 148], [36, 14, 22]], dtype=np.float32),
    "mids":  np.array([[52, 86, 132], [116, 154, 162], [20, 48, 72], [72, 68, 62], [226, 218, 202], [186, 78, 42]], dtype=np.float32),
    "his":   np.array([[244, 210, 146], [236, 244, 242], [124, 218, 224], [232, 224, 206], [252, 248, 238], [252, 218, 144]], dtype=np.float32),
    "veins": np.array([[238, 92, 62], [66, 158, 166], [48, 214, 198], [218, 174, 84], [188, 144, 62], [248, 194, 82]], dtype=np.float32),
}


def _rotate_hue_preserve_luma(rgb01: np.ndarray, deg: float) -> np.ndarray:
    """Exact luminance-preserving YIQ hue rotation (degrees) on HxWx3 float array in [0, 1]."""
    if abs(deg) < 1e-3:
        return rgb01
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    # Rodrigues rotation around (1,1,1)/sqrt(3) scaled to preserve Rec.601 luminance approximately
    r, g, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    i = 0.596 * r - 0.274 * g - 0.322 * b
    q = 0.211 * r - 0.523 * g + 0.312 * b
    i2 = i * c - q * s
    q2 = i * s + q * c
    r2 = y + 0.956 * i2 + 0.621 * q2
    g2 = y - 0.272 * i2 - 0.647 * q2
    b2 = y - 1.106 * i2 + 1.703 * q2
    return np.clip(np.stack([r2, g2, b2], axis=-1), 0.0, 1.0)


def _extract_palette_and_grammar_fast(im: Image.Image) -> Dict[str, Any]:
    """Pure NumPy/SciPy feature, 4-pigment palette, and 64-patch serpentine visual grammar extractor."""
    im_sq = im.convert("RGB").resize((192, 192), Image.Resampling.LANCZOS)
    rgb = np.asarray(im_sq, dtype=np.float32) / 255.0
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # 1. Dominant 4-pigment oil-glaze palette from actual luminance/saturation quantiles
    flat_rgb = rgb.reshape(-1, 3)
    flat_lum = lum.reshape(-1)
    rmax = np.max(flat_rgb, axis=1)
    rmin = np.min(flat_rgb, axis=1)
    flat_sat = (rmax - rmin) / (rmax + 1e-5)

    p15, p50, p85 = np.percentile(flat_lum, [15, 50, 85])
    m_deep = flat_lum <= max(p15, 0.08)
    m_mid = (flat_lum > p15) & (flat_lum <= p85)
    m_hi = flat_lum >= min(p85, 0.92)
    sat_thr = float(np.percentile(flat_sat, 82))
    m_vein = flat_sat >= max(sat_thr, 0.15)

    c_deep = np.clip(flat_rgb[m_deep].mean(axis=0) * 255.0, 6, 240) if np.any(m_deep) else np.array([22, 24, 34])
    c_mid = np.clip(flat_rgb[m_mid].mean(axis=0) * 255.0, 20, 235) if np.any(m_mid) else np.array([96, 108, 120])
    c_hi = np.clip(flat_rgb[m_hi].mean(axis=0) * 255.0, 120, 254) if np.any(m_hi) else np.array([236, 230, 214])
    c_vein = np.clip(flat_rgb[m_vein].mean(axis=0) * 255.0, 40, 252) if np.any(m_vein) else c_hi * 0.85

    # 2. 64-patch causal serpentine visual grammar sequence (A=24 tokens, exact Stage 31 alphabet)
    gy, gx = np.gradient(lum)
    gmag = np.sqrt(gx * gx + gy * gy)
    sat2d = flat_sat.reshape(lum.shape)
    H, W = lum.shape
    ph, pw = H // 8, W // 8
    tokens: List[int] = []
    for r in range(8):
        cols = range(8) if (r % 2 == 0) else range(7, -1, -1)
        for c in cols:
            sy, sx = slice(r * ph, (r + 1) * ph), slice(c * pw, (c + 1) * pw)
            gm_p = float(np.mean(gmag[sy, sx]))
            if gm_p < 0.025:
                o_bin = 0
            else:
                jxx_p = float(np.mean(gx[sy, sx] ** 2))
                jyy_p = float(np.mean(gy[sy, sx] ** 2))
                jxy_p = float(np.mean(gx[sy, sx] * gy[sy, sx]))
                dom_ang = 0.5 * math.atan2(2.0 * jxy_p, jxx_p - jyy_p) % math.pi
                if dom_ang < math.pi / 6 or dom_ang >= 5 * math.pi / 6:
                    o_bin = 2
                elif abs(dom_ang - math.pi / 2) < math.pi / 6:
                    o_bin = 1
                else:
                    o_bin = 3
            lm_p = float(np.mean(lum[sy, sx]))
            t_bin = 0 if lm_p < 0.33 else (1 if lm_p < 0.67 else 2)
            st_p = float(np.mean(sat2d[sy, sx]))
            c_bin = 1 if st_p >= 0.22 else 0
            tokens.append(int(o_bin * 6 + t_bin * 2 + c_bin))

    # 3. Physical summary stats for CLIP prompt synthesis & community affinity
    low = gaussian_filter(lum, sigma=4.0)
    high = lum - gaussian_filter(lum, sigma=1.2)
    jxx, jyy, jxy = float(np.mean(gx * gx)), float(np.mean(gy * gy)), float(np.mean(gx * gy))
    orient_coh = float(math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / (jxx + jyy + 1e-10))
    sat_mean = float(np.mean(sat2d))
    warm_cool = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))
    shad_frac = float(np.mean(lum < 0.25))
    hi_frac = float(np.mean(lum > 0.78))
    grain = float(np.std(high))
    calm = float(1.0 / (1.0 + 10.0 * float(np.std(low))))

    tone_desc = "deep nocturnal chiaroscuro shadows" if shad_frac > 0.35 else ("luminous alabaster negative space" if hi_frac > 0.32 else "balanced sculptural mid-tones")
    chroma_desc = "vivid warm amber-vermilion mineral pigments" if (sat_mean > 0.32 and warm_cool > 0.04) else (
        "luminous cool cobalt-teal atmospheric glazes" if (sat_mean > 0.32 and warm_cool <= 0.04) else "restrained monochrome charcoal-linen tones"
    )
    tex_desc = "tactile etched impasto grain and fine organic filaments" if grain > 0.045 else "silky fluid wash and calm smooth gradients"
    prompt_desc = f"full-bleed edge-to-edge borderless macro fine art surface with {tone_desc}, {chroma_desc}, and {tex_desc}"

    return dict(
        palette=dict(
            deep=[round(float(x), 1) for x in c_deep],
            mid=[round(float(x), 1) for x in c_mid],
            hi=[round(float(x), 1) for x in c_hi],
            vein=[round(float(x), 1) for x in c_vein],
        ),
        tokens=tokens,
        stats=dict(
            orient_coh=round(orient_coh, 3),
            sat_mean=round(sat_mean, 3),
            warm_cool=round(warm_cool, 3),
            shadow_frac=round(shad_frac, 3),
            highlight_frac=round(hi_frac, 3),
            grain=round(grain, 4),
            calm=round(calm, 3),
        ),
        prompt_desc=prompt_desc,
    )


def _fit_uni_bi_tokens(seqs: List[List[int]], A: int = 24, lap: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
    uni = np.full(A, lap, dtype=np.float64)
    bi = np.full((A, A), lap, dtype=np.float64)
    for s in seqs:
        for idx, tok in enumerate(s):
            uni[tok] += 1.0
            if idx > 0:
                bi[s[idx - 1], tok] += 1.0
    return uni / np.sum(uni), bi / np.sum(bi, axis=1, keepdims=True)


def _score_tokens_bpt(seq: List[int], pg_u: np.ndarray, pg_b: np.ndarray, pk_u: np.ndarray, pk_b: np.ndarray, hdr_bits: float = 0.0) -> float:
    A = len(pg_u)
    loc_u = np.full(A, 0.35, dtype=np.float64)
    loc_b = np.full((A, A), 0.35, dtype=np.float64)
    ll = float(hdr_bits)
    for t, tok in enumerate(seq):
        wa = 0.35 + 0.65 * math.exp(-float(t) / 14.0)
        if t == 0:
            pg, pk, pl = pg_u, pk_u, loc_u / np.sum(loc_u)
        else:
            prev = seq[t - 1]
            pg = 0.72 * pg_b[prev] + 0.28 * pg_u
            pk = 0.72 * pk_b[prev] + 0.28 * pk_u
            pl = 0.65 * (loc_b[prev] / np.sum(loc_b[prev])) + 0.35 * (loc_u / np.sum(loc_u))
        pmix = wa * (0.55 * pk + 0.45 * pg) + (1.0 - wa) * pl
        ll += -math.log2(max(float(pmix[tok]), 1e-9))
        loc_u[tok] += 1.0
        if t > 0:
            loc_b[seq[t - 1], tok] += 1.0
    return ll / max(1, len(seq))


def _smooth_fbm_np(X: np.ndarray, Y: np.ndarray, seed: int, octaves: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros_like(X, dtype=np.float32)
    amp, freq = 0.56, 1.0
    for _ in range(octaves):
        ang = rng.uniform(0, 2 * math.pi)
        px, py = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        ca, sa = math.cos(ang), math.sin(ang)
        xr = (X * ca - Y * sa) * freq
        yr = (X * sa + Y * ca) * freq
        out += amp * (np.sin(xr + px + 0.65 * np.cos(yr + py)) * np.cos(yr * 0.85 - px))
        freq *= 1.95
        amp *= 0.48
    return out


class MetapainterStudioEngine:
    def __init__(self, use_gpu: bool = True, device: str = "auto", hypertone_url: Optional[str] = None, offline: bool = False):
        with open(os.path.join(MK1_DIR, "metapainter_graph_pots.json")) as f:
            self.graph_pots = json.load(f)
        with open(os.path.join(MK1_DIR, "metapainter_codec_tables.json")) as f:
            self.codec_data = json.load(f)
        cal_p = os.path.join(MK4_DIR, "stage34_sigma_inv_calibration.json")
        if os.path.exists(cal_p):
            with open(cal_p) as f:
                self.sigma_cal = json.load(f)
        else:
            self.sigma_cal = dict(
                sigma_inv_projection=dict(
                    center=[0.65, 0.0, 0.65, 0.55],
                    P_orth_4x4=np.eye(4).tolist(),
                    riemannian_gram_4x4=np.eye(4).tolist(),
                    mahalanobis_radius_cap=2.2,
                ),
                attribution_ceiling=dict(single_artwork_max_abs_delta_bits=0.35, single_artwork_max_share_pct=0.2),
            )

        self.pg_u = np.array(self.codec_data["tables"]["global_uni"], dtype=np.float64)
        self.pg_b = np.array(self.codec_data["tables"]["global_bi"], dtype=np.float64)
        self.comm_u = [np.array(c["uni"], dtype=np.float64) for c in self.codec_data["tables"]["communities"]]
        self.comm_b = [np.array(c["bi"], dtype=np.float64) for c in self.codec_data["tables"]["communities"]]

        proj_cfg = self.sigma_cal["sigma_inv_projection"]
        self.ctrl_center = np.array(proj_cfg["center"], dtype=np.float64)
        self.P_orth = np.array(proj_cfg["P_orth_4x4"], dtype=np.float64)
        self.G_riem = np.array(proj_cfg["riemannian_gram_4x4"], dtype=np.float64)
        self.rad_cap = float(proj_cfg.get("mahalanobis_radius_cap", 2.2))

        self.user_nodes: List[Dict[str, Any]] = []
        self.user_clip_embeds: Dict[str, np.ndarray] = {}
        self.base_canvas = ReversibleImageResidualCanvas()
        self._last_wormhole_embed: Optional[np.ndarray] = None
        self._last_wormhole_meta: Optional[Dict[str, Any]] = None
        self.hypertone_url = hypertone_url
        self.last_state: Dict[str, Any] = dict(
            hostW=[0.12, 0.15, 0.92, 0.25, 0.08, 0.20],
            nestW=[0.85, 0.10, 0.15, 0.70, 0.05, 0.45],
            nestAmt=0.82, visR=0.84, stock=0.04, subPeak=0.35, handmade=0.65, relax=0.25,
            chem="coral", seed=3401, invert=False, symMode=0, scaleMul=1.0, qaMode=False, hueRot=0.0, lockHost=False,
        )
        self.lock = threading.Lock()
        self.pipe = None
        self.device = "cpu-procedural"

        if use_gpu:
            try:
                import torch
                from diffusers import AutoPipelineForText2Image
                from visionary_creativity.run_stage25_subtractive_and_stereotypic_visions import encode_prompt_embeds
                from visionary_creativity.run_stage29_true_latent_iad_and_long_vector import (
                    build_anti_stock_visionary_embed,
                    run_sd_turbo_denoising,
                )
                self._torch = torch
                self._enc_fn = encode_prompt_embeds
                self._anti_stock_fn = build_anti_stock_visionary_embed
                self._denoise_fn = run_sd_turbo_denoising
                has_cuda = torch.cuda.is_available()
                has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
                if device == "cuda" and has_cuda:
                    dev = "cuda"
                elif device == "mps" and has_mps:
                    dev = "mps"
                elif device == "auto":
                    dev = "cuda" if has_cuda else ("mps" if has_mps else "cpu")
                else:
                    dev = "cpu"

                if dev in ("cuda", "mps"):
                    print(f"[METAPAINTER STUDIO] Loading SD-Turbo on {dev} (fp16)...", flush=True)
                    # Future-proof diffusers>=1.0 (`dtype=`) with automatic fallback to `torch_dtype=` on older diffusers
                    def _load_pipe(local_only: bool):
                        kw = dict(variant="fp16", local_files_only=local_only)
                        try:
                            return AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", dtype=torch.float16, **kw)
                        except TypeError:
                            return AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, **kw)

                    try:
                        self.pipe = _load_pipe(local_only=True).to(dev)
                    except Exception:
                        if offline:
                            raise
                        print("[METAPAINTER STUDIO] Downloading stabilityai/sd-turbo weights once...", flush=True)
                        self.pipe = _load_pipe(local_only=False).to(dev)
                    # Apple Silicon MPS NaN/black-frame guard: keep VAE decode in float32!
                    if dev == "mps":
                        self.pipe.vae.to(dtype=torch.float32)
                    self.pipe.set_progress_bar_config(disable=True)
                    self.device = dev
                    def _enc(txt: str) -> np.ndarray:
                        return encode_prompt_embeds(self.pipe, txt)[0].float().cpu().numpy()
                    self.e_comm = np.stack([_enc(p) for p in COMMUNITY_PROMPTS], axis=0)
                    self.e_chem = {k: _enc(v) for k, v in CHEM_PROMPTS.items()}
                    self.e_stock = _enc(STOCK_PROMPT)
                    self.e_sub = _enc(SUBTRACT_PROMPT)
                    self.e_peak = _enc(PEAK_PROMPT)
                    self.e_hm = _enc(HANDMADE_PROMPT)
                    # MK.V directional vectors: Photo->Fine Art, Ordinary->Masterpiece, Kintsugi Seam
                    self.e_photo = _enc(PHOTO_PLAIN_PROMPT)
                    self.e_fine_art = _enc(FINE_ART_PROMPT)
                    self.e_ordinary = _enc(ORDINARY_WORK_PROMPT)
                    self.e_masterpiece = _enc(MASTERPIECE_PROMPT)
                    self.e_kintsugi = _enc(KINTSUGI_SEAM_PROMPT)
                    print(f"[METAPAINTER STUDIO] {dev.upper()} SD-Turbo MK.V engine online!", flush=True)
                else:
                    print("[METAPAINTER STUDIO] GPU unavailable -> fast procedural Curl-Morphogenesis engine online.", flush=True)
            except Exception as exc:
                print(f"[METAPAINTER STUDIO] GPU init skipped ({exc}) -> fast procedural engine online.", flush=True)
                self.pipe = None
                self.device = "cpu-procedural"

    def project_orthogonal_controls(self, vis_r: float, sub_peak: float, nest_amt: float, handmade: float, relax: float) -> Dict[str, Any]:
        """Exact empirical Sigma^-1 Riemannian control projection interpolated by `relax` in [0, 1]."""
        u_raw = np.array([vis_r, sub_peak, nest_amt, handmade], dtype=np.float64)
        du_raw = u_raw - self.ctrl_center
        stress_raw = float(du_raw @ self.G_riem @ du_raw)

        du_orth = self.P_orth @ du_raw
        s_orth = float(du_orth @ self.G_riem @ du_orth)
        cap2 = self.rad_cap ** 2
        if s_orth > cap2:
            du_orth = du_orth * math.sqrt(cap2 / s_orth)
        u_locked = np.clip(self.ctrl_center + du_orth, [0.05, -0.85, 0.08, 0.04], [0.98, 0.85, 0.96, 0.96])

        rlx = float(np.clip(relax, 0.0, 1.0))
        u_eff = (1.0 - rlx) * u_locked + rlx * u_raw
        du_eff = u_eff - self.ctrl_center
        stress_eff = float(du_eff @ self.G_riem @ du_eff)
        return dict(
            visR=float(u_eff[0]),
            subPeak=float(u_eff[1]),
            nestAmt=float(u_eff[2]),
            handmade=float(u_eff[3]),
            stress_raw=round(stress_raw, 4),
            stress_eff=round(stress_eff, 4),
            stress_cut_pct=round(100.0 * max(0.0, 1.0 - stress_eff / max(stress_raw, 1e-8)), 1),
            locked_manifold=(rlx < 0.35),
        )

    def ingest_image(self, raw_bytes: bytes, filename: str, mode: str = "node", target_id: Optional[str] = None) -> Dict[str, Any]:
        """Ingests a user artwork (PNG/JPG/WEBP), extracts palette + 64-patch visual grammar,
        runs exact Dual-Codec MDL Novelty Gate (`Delta L_MDL < 0`), and registers/merges `U1..Un`."""
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        info = _extract_palette_and_grammar_fast(im)
        toks = info["tokens"]
        s1, s2 = toks[:32], toks[32:]
        K_now = 6 + len(self.user_nodes)

        # Evaluate OOS codelength of second half under best existing G1..G6 community vs new U node
        hdr_old = math.log2(float(K_now)) * 0.5
        hdr_new = math.log2(float(K_now + 1)) * 0.5
        comm_scores = [
            _score_tokens_bpt(s2, self.pg_u, self.pg_b, self.comm_u[k], self.comm_b[k], hdr_bits=hdr_old)
            for k in range(6)
        ]
        best_k = int(np.argmin(comm_scores))
        bpt_existing = float(comm_scores[best_k])

        u_new, b_new = _fit_uni_bi_tokens([s1], A=24, lap=0.25)
        bpt_new = float(_score_tokens_bpt(s2, self.pg_u, self.pg_b, u_new, b_new, hdr_bits=hdr_new))
        delta_mdl = bpt_new - bpt_existing
        passed_gate = bool(delta_mdl < 0.0)

        # Full-image codelength & token-table export
        u_full, b_full = _fit_uni_bi_tokens([toks], A=24, lap=0.25)
        clean_name = os.path.splitext(os.path.basename(filename or "artwork.png"))[0][:18]

        with self.lock:
            if mode == "merge" and self.user_nodes:
                tgt = next((n for n in self.user_nodes if n["pot_id"] == target_id), self.user_nodes[-1])
                tgt["n_images"] += 1
                tgt["seqs"].append(toks)
                uf, bf = _fit_uni_bi_tokens(tgt["seqs"], A=24, lap=0.25)
                tgt["uni"] = [round(float(x), 4) for x in uf]
                tgt["bi"] = [[round(float(v), 4) for v in row] for row in bf]
                # Blend pigment palettes smoothly
                w_old = (tgt["n_images"] - 1) / float(tgt["n_images"])
                w_new = 1.0 / float(tgt["n_images"])
                for key in ("deep", "mid", "hi", "vein"):
                    tgt["palette"][key] = [
                        round(w_old * tgt["palette"][key][c] + w_new * info["palette"][key][c], 1) for c in range(3)
                    ]
                tgt["subtitle"] = f"Pool ({tgt['n_images']} works) · Δ{delta_mdl:+.2f}b"
                if self.pipe is not None:
                    new_emb = self._enc_fn(self.pipe, info["prompt_desc"])[0].float().cpu().numpy()
                    uid = tgt["pot_id"]
                    if uid in self.user_clip_embeds:
                        self.user_clip_embeds[uid] = (w_old * self.user_clip_embeds[uid] + w_new * new_emb).astype(np.float32)
                    else:
                        self.user_clip_embeds[uid] = new_emb
                node_out = {k: v for k, v in tgt.items() if k != "seqs"}
            else:
                uid = f"U{len(self.user_nodes) + 1}"
                node = dict(
                    pot_id=uid,
                    name=clean_name or uid,
                    subtitle=f"{'NEW MDL' if passed_gate else 'NEAR G'+str(best_k+1)} · Δ{delta_mdl:+.2f}b",
                    n_images=1,
                    vision_share_pct=round(float(min(98.0, max(12.0, 50.0 + 35.0 * info["stats"]["calm"] - 25.0 * info["stats"]["sat_mean"] + 25.0 * info["stats"]["orient_coh"]))), 1),
                    palette=info["palette"],
                    stats=info["stats"],
                    prompt_desc=info["prompt_desc"],
                    uni=[round(float(x), 4) for x in u_full],
                    bi=[[round(float(v), 4) for v in row] for row in b_full],
                    seqs=[toks],
                    mdl_novelty=dict(
                        bpt_existing_best=round(bpt_existing, 4),
                        bpt_with_new_node=round(bpt_new, 4),
                        delta_mdl_bpt=round(delta_mdl, 4),
                        passed_mdl_gate=passed_gate,
                        nearest_community=f"G{best_k + 1}",
                    ),
                )
                self.user_nodes.append(node)
                if self.pipe is not None:
                    self.user_clip_embeds[uid] = self._enc_fn(self.pipe, info["prompt_desc"])[0].float().cpu().numpy()
                node_out = {k: v for k, v in node.items() if k != "seqs"}

        return dict(
            ok=True,
            mode=mode,
            node=node_out,
            mdl_novelty=dict(
                bpt_existing_best=round(bpt_existing, 4),
                bpt_with_new_node=round(bpt_new, 4),
                delta_mdl_bpt=round(delta_mdl, 4),
                passed_mdl_gate=passed_gate,
                nearest_community=f"G{best_k + 1}",
            ),
            attribution_ceiling=self.sigma_cal.get("attribution_ceiling", {}),
            total_user_nodes=len(self.user_nodes),
        )

    def _blended_palette(self, hw: np.ndarray, nw: np.ndarray, u_hw: List[float], u_nw: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        deeps = BASE_PALETTES["deeps"]
        mids = BASE_PALETTES["mids"]
        his = BASE_PALETTES["his"]
        veins = BASE_PALETTES["veins"]
        if self.user_nodes:
            n_u = len(self.user_nodes)
            u_d = np.array([n["palette"]["deep"] for n in self.user_nodes], dtype=np.float32)
            u_m = np.array([n["palette"]["mid"] for n in self.user_nodes], dtype=np.float32)
            u_h = np.array([n["palette"]["hi"] for n in self.user_nodes], dtype=np.float32)
            u_v = np.array([n["palette"]["vein"] for n in self.user_nodes], dtype=np.float32)
            deeps = np.vstack([deeps, u_d])
            mids = np.vstack([mids, u_m])
            his = np.vstack([his, u_h])
            veins = np.vstack([veins, u_v])
            uh_pad = list(u_hw[:n_u]) + [0.0] * max(0, n_u - len(u_hw))
            un_pad = list(u_nw[:n_u]) + [0.0] * max(0, n_u - len(u_nw))
            hw_all = np.concatenate([hw, np.array(uh_pad, dtype=np.float32)])
            nw_all = np.concatenate([nw, np.array(un_pad, dtype=np.float32)])
        else:
            hw_all, nw_all = hw, nw
        hw_all = np.maximum(hw_all, 0.0)
        nw_all = np.maximum(nw_all, 0.0)
        hw_all = hw_all / (np.sum(hw_all) + 1e-8)
        nw_all = nw_all / (np.sum(nw_all) + 1e-8)
        return hw_all @ deeps, hw_all @ mids, hw_all @ his, nw_all @ veins

    def _render_procedural_png(
        self,
        hw: np.ndarray,
        nw: np.ndarray,
        u_hw: List[float],
        u_nw: List[float],
        eff: Dict[str, Any],
        stock: float,
        seed: int,
        ops: Dict[str, Any],
        size: int = 384,
    ) -> Image.Image:
        W = size
        if stock > 0.85:
            arr = np.full((W, W, 3), [218, 214, 206], dtype=np.uint8)
            step = W // 6
            for i in range(1, 6):
                arr[i * step - 1:i * step + 1, step:W - step] = [174, 170, 162]
                arr[step:W - step, i * step - 1:i * step + 1] = [174, 170, 162]
            return Image.fromarray(arr, mode="RGB")

        vis_r = eff["visR"]
        sub_peak = eff["subPeak"]
        nest_amt = eff["nestAmt"]
        handmade = eff["handmade"]
        scale_mul = float(np.clip(ops.get("scaleMul", 1.0), 0.5, 2.2))
        sym_mode = int(ops.get("symMode", 0))
        qa_mode = bool(ops.get("qaMode", False))
        invert = bool(ops.get("invert", False))
        hue_rot = float(ops.get("hueRot", 0.0))

        yy_n, xx_n = np.mgrid[0:W, 0:W].astype(np.float32) / float(W)
        ux, uy = xx_n.copy(), yy_n.copy()
        if sym_mode == 1:
            ux = np.abs(ux - 0.5) * 2.0
        elif sym_mode == 2:
            # Counter-balance diagonal inversion symmetry
            m = (ux + uy) > 1.0
            ux2, uy2 = ux.copy(), uy.copy()
            ux2[m] = 1.0 - uy[m]
            uy2[m] = 1.0 - ux[m]
            ux, uy = ux2, uy2

        xx = (ux - 0.5) * 2.6 * scale_mul
        yy = (uy - 0.5) * 2.6 * scale_mul
        qx = _smooth_fbm_np(xx, yy, seed + 11, octaves=3)
        qy = _smooth_fbm_np(xx + 2.3, yy - 1.9, seed + 23, octaves=3)
        warp1 = 0.95 + 1.05 * vis_r
        rx = _smooth_fbm_np(xx + warp1 * qx, yy + warp1 * qy, seed + 37, octaves=4)
        ry = _smooth_fbm_np(xx - warp1 * qy + 1.4, yy + warp1 * qx - 0.8, seed + 53, octaves=4)
        H_flow = _smooth_fbm_np(xx + 1.15 * rx, yy + 1.15 * ry, seed + 71, octaves=4)
        H_flow = (H_flow - H_flow.min()) / (H_flow.max() - H_flow.min() + 1e-6)
        fine_flow = _smooth_fbm_np(xx * 2.3 + 1.65 * rx, yy * 2.3 + 1.65 * ry, seed + 97, octaves=3)
        fine_flow = (fine_flow - fine_flow.min()) / (fine_flow.max() - fine_flow.min() + 1e-6)

        fx = 0.36 + 0.28 * float(hw[5] + hw[0] - hw[1])
        fy = 0.42 + 0.18 * float(hw[2] - hw[4])
        dist_f = np.sqrt(((ux - fx) * 1.10) ** 2 + ((uy - fy) * 1.30) ** 2)
        focal = np.exp(-dist_f * dist_f * 2.4)
        H_raw = np.clip(0.58 * H_flow + 0.18 * fine_flow + 0.24 * (0.65 * focal + 0.35 * (1.0 - uy)), 0.0, 1.0)
        H_host = H_raw * H_raw * (3.0 - 2.0 * H_raw)

        gy_h, gx_h = np.gradient(gaussian_filter(H_host, sigma=1.4))
        gmag_h = np.sqrt(gx_h * gx_h + gy_h * gy_h)
        g_norm = gmag_h / (np.percentile(gmag_h, 90) + 1e-6)
        pock = np.clip(1.08 - g_norm * 0.88, 0.08, 1.0)
        if qa_mode:
            # Question (left calm Host expanse) <-> Answer (right sculptural Nest dialogue)
            qa_gate = 1.0 / (1.0 + np.exp(-9.0 * (xx_n * 0.82 + yy_n * 0.18 - 0.50)))
            pock = np.clip(pock * (0.14 + 1.15 * qa_gate), 0.04, 1.0)

        # Fast organic filigree ridge synthesis (zero wait!)
        silk1 = np.exp(-((np.sin(H_flow * 14.0 + rx * 3.4) ** 2) * 22.0))
        silk2 = np.exp(-((np.sin(fine_flow * 11.0 - ry * 2.6) ** 2) * 28.0))
        silk_ribbons = np.clip(0.70 * silk1 + 0.45 * silk2, 0.0, 1.0) * (0.28 + 0.72 * focal)
        V_fil = np.clip(np.exp(-((np.sin(fine_flow * 19.0 + rx * 4.2) ** 2) * 18.0)) * (0.4 + 0.6 * H_flow), 0.0, 1.0)

        dHx = gx_h * (7.5 + 6.5 * max(0.0, sub_peak) + 4.0 * vis_r)
        dHy = gy_h * (7.5 + 6.5 * max(0.0, sub_peak) + 4.0 * vis_r)
        nz = 1.0 / np.sqrt(dHx * dHx + dHy * dHy + 1.0)
        nx, ny = -dHx * nz, -dHy * nz
        ndotl = np.clip(nx * (-0.58) + ny * (-0.48) + nz * 0.66, 0.0, 1.0)
        fresnel = np.power(np.clip(1.0 - nz, 0.0, 1.0), 2.6)

        c_deep, c_mid, c_hi, c_vein = self._blended_palette(hw, nw, u_hw, u_nw)
        c_deep, c_mid, c_hi, c_vein = c_deep / 255.0, c_mid / 255.0, c_hi / 255.0, c_vein / 255.0
        t1 = np.clip((H_host - 0.14) / 0.48, 0.0, 1.0)[..., None]
        t2 = np.clip((H_host - 0.64) / 0.34, 0.0, 1.0)[..., None]
        rgb = (1.0 - t1) * c_deep + t1 * c_mid
        rgb = (1.0 - 0.80 * t2) * rgb + (0.80 * t2) * c_hi
        rgb = rgb * (0.26 + 0.96 * np.power(ndotl, 1.15))[..., None] + (0.14 * np.power(focal, 2.2))[..., None] * c_hi

        rib_col = (0.45 * c_hi + 0.55 * c_vein) * (0.45 + 0.75 * ndotl)[..., None]
        w_rib = np.clip(0.58 * vis_r * silk_ribbons, 0.0, 0.68)[..., None]
        rgb = (1.0 - w_rib) * rgb + w_rib * rib_col

        v_body = np.clip(V_fil * pock * nest_amt, 0.0, 1.0)[..., None]
        vein_col = c_vein * (0.35 + 0.95 * ndotl)[..., None]
        rgb = (1.0 - 0.78 * v_body) * rgb + 0.78 * v_body * vein_col
        rgb += (0.16 * fresnel)[..., None] * c_hi

        if sub_peak < -0.15:
            mist = np.clip((-sub_peak - 0.15) * 0.42 * np.clip(1.0 - 0.85 * v_body[..., 0] - 0.5 * silk_ribbons, 0.0, 1.0), 0.0, 0.55)[..., None]
            rgb = (1.0 - mist) * rgb + mist * (0.75 * c_hi + 0.25 * c_mid)

        rng = np.random.default_rng(seed + 555)
        grain = (rng.random((W, W, 1), dtype=np.float32) - 0.5) * 0.03 * handmade
        rgb = np.power(np.clip(rgb + grain, 0.0, 1.0), 1.16)
        if invert:
            rgb = 1.0 - rgb
        if abs(hue_rot) > 1e-2:
            rgb = _rotate_hue_preserve_luma(rgb, hue_rot)
        vig = np.clip(1.0 - 0.36 * ((xx_n - 0.5) ** 2 + (yy_n - 0.5) ** 2) * 2.2, 0.62, 1.0)[..., None]
        rgb = np.clip(rgb * vig, 0.0, 1.0)
        return Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB").resize((512, 512), Image.Resampling.LANCZOS)

    def synthesize(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        hw_raw = np.maximum(np.asarray(payload.get("hostW", [0.1, 0.1, 0.9, 0.2, 0.1, 0.2])[:6], dtype=np.float64), 0.0)
        nw_raw = np.maximum(np.asarray(payload.get("nestW", [0.8, 0.1, 0.1, 0.6, 0.1, 0.4])[:6], dtype=np.float64), 0.0)
        hw = hw_raw / (float(np.sum(hw_raw)) + 1e-8)
        nw = nw_raw / (float(np.sum(nw_raw)) + 1e-8)
        u_hw = [float(x) for x in payload.get("userHostW", [])]
        u_nw = [float(x) for x in payload.get("userNestW", [])]

        vis_r = float(np.clip(payload.get("visR", 0.84), 0.0, 1.0))
        stock = float(np.clip(payload.get("stock", 0.04), 0.0, 1.0))
        sub_peak = float(np.clip(payload.get("subPeak", 0.25), -1.0, 1.0))
        nest_amt = float(np.clip(payload.get("nestAmt", 0.80), 0.0, 1.0))
        handmade = float(np.clip(payload.get("handmade", 0.65), 0.0, 1.0))
        relax = float(np.clip(payload.get("relax", 0.25), 0.0, 1.0))
        seed = int(payload.get("seed", 3401)) & 0x7FFFFFFF
        chem = str(payload.get("chem", "coral"))
        if chem not in CHEM_PROMPTS:
            chem = "coral"
        ops = dict(
            invert=bool(payload.get("invert", False)),
            symMode=int(payload.get("symMode", 0)),
            scaleMul=float(np.clip(payload.get("scaleMul", 1.0), 0.5, 2.2)),
            qaMode=bool(payload.get("qaMode", False)),
            hueRot=float(payload.get("hueRot", 0.0)),
            lockHost=bool(payload.get("lockHost", False)),
            kintsugi=float(np.clip(payload.get("kintsugi", 0.0), 0.0, 1.0)),
            photoToArt=float(np.clip(payload.get("photoToArt", 0.0), 0.0, 1.2)),
            edgeLock=float(np.clip(payload.get("edgeLock", 0.80), 0.0, 1.0)),
            useBaseImage=bool(payload.get("useBaseImage", False)),
            useWormhole=bool(payload.get("useWormhole", False)),
        )

        # Apply empirical Sigma^-1 Orthogonal Projection!
        eff = self.project_orthogonal_controls(vis_r, sub_peak, nest_amt, handmade, relax)
        self.last_state = dict(
            hostW=hw.tolist(), nestW=nw.tolist(), userHostW=u_hw, userNestW=u_nw,
            nestAmt=eff["nestAmt"], visR=eff["visR"], stock=stock, subPeak=eff["subPeak"],
            handmade=eff["handmade"], relax=relax, chem=chem, seed=seed, **ops,
        )

        eff_r = 0.0 if stock > 0.85 else (0.25 + 2.35 * eff["visR"] * (1.0 - 0.85 * stock))
        ref_rgb01 = self.base_canvas.orig_rgb01 if (ops["useBaseImage"] and self.base_canvas.active) else None

        if self.pipe is not None:
            # RTX 3060 / Apple Silicon MPS SD-Turbo MK.V: Unified-Medium Latent IAD + Reversible Vela img2img + Kintsugi + Wormhole!
            e_host = np.tensordot(hw, self.e_comm, axes=(0, 0)).astype(np.float32)
            e_nest = (0.58 * np.tensordot(nw, self.e_comm, axes=(0, 0)) + 0.42 * self.e_chem[chem]).astype(np.float32)
            # Blend registered User-Artwork CLIP embeddings (U1..Un)
            if self.user_nodes and (any(w > 1e-3 for w in u_hw) or any(w > 1e-3 for w in u_nw)):
                uh_sum = sum(max(0.0, w) for w in u_hw[:len(self.user_nodes)])
                un_sum = sum(max(0.0, w) for w in u_nw[:len(self.user_nodes)])
                if uh_sum > 1e-3:
                    w_u = min(0.75, uh_sum / (1.0 + uh_sum))
                    e_u = sum((max(0.0, u_hw[i]) / uh_sum) * self.user_clip_embeds[self.user_nodes[i]["pot_id"]]
                              for i in range(min(len(u_hw), len(self.user_nodes)))
                              if self.user_nodes[i]["pot_id"] in self.user_clip_embeds)
                    if isinstance(e_u, np.ndarray):
                        e_host = (1.0 - w_u) * e_host + w_u * e_u.astype(np.float32)
                if un_sum > 1e-3:
                    w_u = min(0.75, un_sum / (1.0 + un_sum))
                    e_u = sum((max(0.0, u_nw[i]) / un_sum) * self.user_clip_embeds[self.user_nodes[i]["pot_id"]]
                              for i in range(min(len(u_nw), len(self.user_nodes)))
                              if self.user_nodes[i]["pot_id"] in self.user_clip_embeds)
                    if isinstance(e_u, np.ndarray):
                        e_nest = (1.0 - w_u) * e_nest + w_u * e_u.astype(np.float32)

            if eff["subPeak"] < 0.0:
                ws = min(0.45, -eff["subPeak"] * 0.45)
                e_host = (1.0 - ws) * e_host + ws * self.e_sub
            elif eff["subPeak"] > 0.0:
                wp = min(0.40, eff["subPeak"] * 0.40)
                e_host = (1.0 - wp) * e_host + wp * self.e_peak
            if eff["handmade"] > 0.1:
                wh = 0.22 * eff["handmade"]
                e_host = (1.0 - wh) * e_host + wh * self.e_hm

            # Apply MK.V Kintsugi Seam & Photo->Fine Art / Masterpiece directional CLIP vectors!
            if ops["photoToArt"] > 0.02 or ops["kintsugi"] > 0.02:
                e_host = apply_kintsugi_and_art_clip_vectors(
                    e_host,
                    e_photo=self.e_photo, e_fine_art=self.e_fine_art,
                    e_ordinary=self.e_ordinary, e_masterpiece=self.e_masterpiece,
                    e_kintsugi=self.e_kintsugi,
                    photo_to_art=ops["photoToArt"], kintsugi_strength=ops["kintsugi"] * 0.55,
                )
                e_nest = apply_kintsugi_and_art_clip_vectors(
                    e_nest,
                    e_photo=self.e_photo, e_fine_art=self.e_fine_art,
                    e_ordinary=self.e_ordinary, e_masterpiece=self.e_masterpiece,
                    e_kintsugi=self.e_kintsugi,
                    photo_to_art=ops["photoToArt"] * 0.65, kintsugi_strength=ops["kintsugi"],
                )
            if ops["useWormhole"] and self._last_wormhole_embed is not None:
                e_nest = (0.30 * e_nest + 0.70 * self._last_wormhole_embed).astype(np.float32)

            yy, xx = np.mgrid[0:64, 0:64].astype(np.float32) / 63.0
            ang = (seed % 360) * np.pi / 180.0
            wave = 0.5 + 0.5 * np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * (5.2 * ops["scaleMul"]) + 0.9 * np.cos(yy * 4.1))
            pocket_np = np.clip(0.25 + 0.75 * wave, 0.0, 1.0).astype(np.float32)
            if ops["qaMode"]:
                qa = 1.0 / (1.0 + np.exp(-8.0 * (xx * 0.85 + yy * 0.15 - 0.5)))
                pocket_np = np.clip(pocket_np * (0.12 + 1.15 * qa), 0.02, 1.0).astype(np.float32)
            if ops["symMode"] == 1:
                pocket_np = 0.5 * (pocket_np + pocket_np[:, ::-1])

            with self.lock:
                gen_dev = "cpu" if self.device == "mps" else self.device
                gen = self._torch.Generator(device=gen_dev).manual_seed(seed)
                z_noise = self._torch.randn((1, 4, 64, 64), generator=gen, device=gen_dev, dtype=self.pipe.unet.dtype).to(self.device)
                if ops["symMode"] == 1:
                    z_noise = 0.72 * z_noise + 0.28 * self._torch.flip(z_noise, dims=[3])
                to_t = lambda emb: self._torch.from_numpy(emb).unsqueeze(0).to(device=self.device, dtype=self.pipe.unet.dtype)

                if ref_rgb01 is not None and self.base_canvas.edge_mask_64 is not None:
                    # VISUAL `Vela` / `urHASA` REVERSIBLE IMG2IMG WITH EDGE-CONTOUR CONSONANT LOCK!
                    vae_dtype = next(self.pipe.vae.parameters()).dtype
                    img_in = self._torch.from_numpy(ref_rgb01 * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=vae_dtype)
                    with self._torch.no_grad():
                        z0 = (self.pipe.vae.encode(img_in).latent_dist.mean * self.pipe.vae.config.scaling_factor).to(dtype=self.pipe.unet.dtype)
                        strength = float(np.clip(0.26 + 0.46 * max(ops["photoToArt"], 0.35 * ops["kintsugi"]), 0.22, 0.84))
                        self.pipe.scheduler.set_timesteps(4, device=self.device)
                        t_all = self.pipe.scheduler.timesteps
                        # Visual Consonant Lock: when edgeLock >= 0.50, start at t_all[-2] (50% noise) so
                        # subject silhouettes/landmarks stay 100% intact while brushwork & lighting repaint freely!
                        if ops["edgeLock"] >= 0.50 and ops["photoToArt"] <= 0.95:
                            n_active = 2
                        else:
                            n_active = 2 if strength < 0.48 else (3 if strength < 0.78 else 4)
                        t_run = t_all[-n_active:]
                        lat = self.pipe.scheduler.add_noise(z0, z_noise, t_run[:1])
                        e_main = self._anti_stock_fn(e_host, e_host, self.e_stock, vector_length_R=max(0.6, eff_r * 0.72), anti_stock_push=0.80 * (1.0 - stock))
                        e_pock = self._anti_stock_fn(e_host, e_nest, self.e_stock, vector_length_R=max(0.8, eff_r * 0.90), anti_stock_push=0.85 * (1.0 - stock))
                        pe_m, pe_p = to_t(e_main), to_t(e_pock)
                        # Pocket mask gated AWAY from locked contours (`edgeLock` preserves visual consonants!)
                        e64 = self.base_canvas.edge_mask_64
                        pock_edge = np.clip(pocket_np * (1.0 - 0.82 * ops["edgeLock"] * e64), 0.04, 1.0).astype(np.float32)
                        pm_t = self._torch.from_numpy(pock_edge)[None, None, :, :].to(device=self.device, dtype=self.pipe.unet.dtype)
                        em_t = self._torch.from_numpy(e64)[None, None, :, :].to(device=self.device, dtype=self.pipe.unet.dtype)
                        for idx_s, t_step in enumerate(t_run):
                            lat_in = self.pipe.scheduler.scale_model_input(lat, t_step)
                            eps_m = self.pipe.unet(lat_in, t_step, encoder_hidden_states=pe_m).sample
                            if idx_s < n_active - 1:
                                eps_p = self.pipe.unet(lat_in, t_step, encoder_hidden_states=pe_p).sample
                                m = (0.72 * eff["nestAmt"] * pm_t).to(dtype=eps_m.dtype)
                                eps = (1.0 - m) * eps_m + m * eps_p
                            else:
                                eps = eps_m
                            lat = self.pipe.scheduler.step(eps, t_step, lat, return_dict=False)[0]
                            # Consonant-lock latent anchor strictly along crisp edge contours
                            if idx_s == 0 and ops["edgeLock"] > 0.15 and n_active >= 2:
                                next_t = t_run[1:2] if n_active >= 2 else t_run[-1:]
                                z_ref_step = self.pipe.scheduler.add_noise(z0, z_noise, next_t) if idx_s + 1 < n_active else z0
                                anchor_w = 0.52 * ops["edgeLock"] * em_t
                                lat = (1.0 - anchor_w) * lat + anchor_w * z_ref_step
                        lat_dec = (lat / self.pipe.vae.config.scaling_factor).to(dtype=vae_dtype)
                        img_t = self.pipe.vae.decode(lat_dec, return_dict=False)[0]
                        arr_np = ((img_t[0].float().clamp(-1, 1) + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy()
                    img = Image.fromarray(np.clip(arr_np * 255.0, 0, 255).astype(np.uint8), mode="RGB")
                else:
                    def _run_denoise(pe_steps, pe_pocket=None, pm=None, bw=None):
                        if self.device != "mps":
                            return self._denoise_fn(self.pipe, pe_steps, z_noise, pe_pocket_steps=pe_pocket, pocket_mask_64=pm, pocket_blend_weights=bw, num_steps=4)
                        self.pipe.scheduler.set_timesteps(4, device=self.device)
                        lat = z_noise.clone() * self.pipe.scheduler.init_noise_sigma
                        with self._torch.no_grad():
                            for i, t_step in enumerate(self.pipe.scheduler.timesteps):
                                lat_in = self.pipe.scheduler.scale_model_input(lat, t_step)
                                eps = self.pipe.unet(lat_in, t_step, encoder_hidden_states=pe_steps[i]).sample
                                if pe_pocket is not None and pm is not None and bw is not None and float(bw[i]) > 1e-4:
                                    eps_p = self.pipe.unet(lat_in, t_step, encoder_hidden_states=pe_pocket[i]).sample
                                    m = (float(bw[i]) * pm).to(dtype=eps.dtype, device=eps.device)
                                    eps = (1.0 - m) * eps + m * eps_p
                                lat = self.pipe.scheduler.step(eps, t_step, lat, return_dict=False)[0]
                            lat_dec = (lat / self.pipe.vae.config.scaling_factor).to(dtype=self._torch.float32)
                            img_t = self.pipe.vae.decode(lat_dec, return_dict=False)[0]
                            arr_np = ((img_t[0].float().clamp(-1, 1) + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy()
                        return Image.fromarray(np.clip(arr_np * 255.0, 0, 255).astype(np.uint8), mode="RGB")

                    if stock > 0.85:
                        pe_s = to_t(self.e_stock)
                        img = _run_denoise([pe_s] * 4)
                    else:
                        e_main = self._anti_stock_fn(e_host, e_host, self.e_stock, vector_length_R=eff_r * 0.78, anti_stock_push=0.90 * (1.0 - stock))
                        e_pock = self._anti_stock_fn(e_host, e_nest, self.e_stock, vector_length_R=eff_r * (0.85 + 0.35 * eff["nestAmt"]), anti_stock_push=0.95 * (1.0 - stock))
                        e_fin = self._anti_stock_fn(0.65 * e_main + 0.35 * e_pock, 0.60 * e_host + 0.40 * e_nest, self.e_stock, vector_length_R=eff_r * 0.72, anti_stock_push=0.85 * (1.0 - stock))
                        pm_t = self._torch.from_numpy(pocket_np)[None, None, :, :].to(device=self.device, dtype=self.pipe.unet.dtype)
                        img = _run_denoise(
                            [to_t(e_main), to_t(e_main), to_t(e_main), to_t(e_fin)],
                            pe_pocket=[to_t(e_pock), to_t(e_pock), to_t(e_pock), to_t(e_fin)],
                            pm=pm_t,
                            bw=[0.78 * eff["nestAmt"], 0.82 * eff["nestAmt"], 0.65 * eff["nestAmt"], 0.0],
                        )

            arr = np.asarray(img, dtype=np.float32) / 255.0
            if ops["kintsugi"] > 0.03 and stock <= 0.85:
                arr = render_kintsugi_seam_overlay(arr, ops["kintsugi"] * 0.75, seed=seed)
            if ops["invert"]:
                arr = 1.0 - arr
            if abs(ops["hueRot"]) > 1e-2:
                arr = _rotate_hue_preserve_luma(arr, ops["hueRot"])
            arr, f45_audit = f45_local_edge_contrast_audit(arr, ref_rgb01=ref_rgb01, apply_gated_polish=(stock <= 0.85))
            img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="RGB")
        else:
            if ref_rgb01 is not None:
                pal = self._blended_palette(hw.astype(np.float32), nw.astype(np.float32), u_hw, u_nw)
                img, f45_audit = self.base_canvas.edit_procedural(
                    palette=pal, photo_to_art=ops["photoToArt"], edge_lock=ops["edgeLock"],
                    kintsugi=ops["kintsugi"], sub_peak=eff["subPeak"], seed=seed,
                )
            else:
                img = self._render_procedural_png(hw.astype(np.float32), nw.astype(np.float32), u_hw, u_nw, eff, stock, seed, ops)
                arr = np.asarray(img, dtype=np.float32) / 255.0
                if ops["kintsugi"] > 0.03 and stock <= 0.85:
                    arr = render_kintsugi_seam_overlay(arr, ops["kintsugi"], seed=seed)
                arr, f45_audit = f45_local_edge_contrast_audit(arr, ref_rgb01=None, apply_gated_polish=(stock <= 0.85))
                img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="RGB")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return dict(
            image_data_url=f"data:image/png;base64,{b64}",
            elapsed_ms=int(round((time.time() - t0) * 1000)),
            device=self.device,
            effective_R=round(eff_r, 3),
            sigma_inv_projection=eff,
            f45_audit=f45_audit,
            base_image_active=bool(ref_rgb01 is not None),
            wormhole_meta=self._last_wormhole_meta if ops["useWormhole"] else None,
            seed=seed,
            chem=chem,
            operators=ops,
            user_nodes_active=len(self.user_nodes),
        )

    def wormhole_jump(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Executes a 1-step exact Graph-to-Vector Wormhole Jump (`Phi -> Pi_perp -> Phi^-1`)."""
        hw_raw = np.maximum(np.asarray(payload.get("hostW", self.last_state["hostW"])[:6], dtype=np.float64), 0.0)
        hw = hw_raw / (float(np.sum(hw_raw)) + 1e-8)
        seed = int(payload.get("seed", int(time.time() * 100) % 9000 + 1000)) & 0x7FFFFFFF
        jump_r = float(np.clip(payload.get("jumpRadius", 2.4), 0.6, 3.6))

        if self.pipe is not None:
            e_host = np.tensordot(hw, self.e_comm, axes=(0, 0)).astype(np.float32)
            wh = compute_orthogonal_wormhole_jump(e_host, self.e_stock, self.e_comm, hw, seed=seed, jump_radius=jump_r)
            self._last_wormhole_embed = wh.pop("e_jumped")
        else:
            wh = compute_procedural_wormhole_jump(hw, seed=seed)
            self._last_wormhole_embed = None
        self._last_wormhole_meta = wh

        syn_payload = dict(payload)
        syn_payload["nestW"] = wh["nest_w_suggested"]
        syn_payload["seed"] = seed
        syn_payload["useWormhole"] = True
        syn_out = self.synthesize(syn_payload)
        syn_out["wormhole"] = wh
        return syn_out

    def remove_user_node(self, pot_id: Optional[str] = None, index: Optional[int] = None) -> Dict[str, Any]:
        """Removes a user artwork node cleanly and keeps server + client node indices synchronized."""
        with self.lock:
            removed = None
            if pot_id:
                for i, n in enumerate(self.user_nodes):
                    if n["pot_id"] == pot_id:
                        removed = self.user_nodes.pop(i)
                        break
            elif index is not None and 0 <= int(index) < len(self.user_nodes):
                removed = self.user_nodes.pop(int(index))
            if removed is not None:
                self.user_clip_embeds.pop(removed["pot_id"], None)
            remaining = [{k: v for k, v in n.items() if k != "seqs"} for n in self.user_nodes]
        return dict(ok=True, removed=(removed["pot_id"] if removed else None), user_nodes=remaining)

    def map_hypertone_audio_sync(self, audio_state: Dict[str, Any]) -> Dict[str, Any]:
        """Maps a live HYPERTONE STUDIO state vector (`hostW`, `nestW`, `nestAmt`, `hit`, `live`, `relax`, `bpm`)
        onto METAPAINTER STUDIO's shared `A⊃B + Vision + HAND-MADE! + RELAX` manifold state."""
        hw = audio_state.get("hostW", self.last_state["hostW"])[:6]
        nw = audio_state.get("nestW", self.last_state["nestW"])[:6]
        if len(hw) < 6:
            hw = list(hw) + [0.1] * (6 - len(hw))
        if len(nw) < 6:
            nw = list(nw) + [0.1] * (6 - len(nw))
        hit = float(np.clip(audio_state.get("hit", 0.15), 0.0, 1.0))
        edgy = float(np.clip(audio_state.get("edgy", 0.72), 0.0, 1.0))
        live = float(np.clip(audio_state.get("live", 0.60), 0.0, 1.0))
        nest = float(np.clip(audio_state.get("nestAmt", 0.75), 0.0, 1.0))
        rlx = float(np.clip(audio_state.get("relax", 0.25), 0.0, 1.0))
        bpm = float(np.clip(audio_state.get("bpm", 112.0), 40.0, 220.0))
        mapped = dict(
            hostW=[round(float(x), 3) for x in hw],
            nestW=[round(float(x), 3) for x in nw],
            nestAmt=round(nest, 3),
            visR=round(float(np.clip(0.35 + 0.65 * edgy - 0.55 * hit, 0.05, 1.0)), 3),
            stock=round(float(np.clip(0.92 * hit * (1.0 - 0.5 * edgy), 0.0, 0.98)), 3),
            subPeak=round(float(np.clip((bpm - 110.0) / 70.0, -0.85, 0.85)), 3),
            handmade=round(live, 3),
            relax=round(rlx, 3),
            bpm=round(bpm, 1),
            qaMode=bool(audio_state.get("qaMode", False)),
            synced_at=round(time.time(), 3),
        )
        self.last_state.update(mapped)
        return dict(ok=True, mapped_visual_state=mapped)


def make_handler(engine: MetapainterStudioEngine):
    class Handler(BaseHTTPRequestHandler):
        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, obj: Dict[str, Any], code: int = 200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                _, html_p = _active_ui_dir_and_html()
                if not os.path.exists(html_p):
                    self._send_json({"error": f"UI not built yet: {html_p}"}, 500)
                    return
                with open(html_p, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path in PWA_FILES or any(path.endswith(k) for k in PWA_FILES):
                key = next(k for k in PWA_FILES if path == k or path.endswith(k))
                fname, ctype = PWA_FILES[key]
                ui_dir, _ = _active_ui_dir_and_html()
                fpath = os.path.join(ui_dir, fname)
                if not os.path.exists(fpath):
                    fpath = os.path.join(MK4_DIR, fname)
                if not os.path.exists(fpath):
                    self._send_json({"error": f"PWA asset missing: {fname}"}, 404)
                    return
                with open(fpath, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache" if fname in ("sw.js", "manifest.webmanifest") else "public, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                if fname == "sw.js":
                    self.send_header("Service-Worker-Allowed", "./")
                self.end_headers()
                self.wfile.write(body)
                return

            if path in ("/api/health", "/health") or path.endswith("/api/health"):
                self._send_json(dict(
                    ok=True,
                    version="METAPAINTER-STUDIO-MK.V",
                    device=engine.device,
                    gpu_neural=(engine.pipe is not None),
                    user_nodes=len(engine.user_nodes),
                    base_image_active=engine.base_canvas.active,
                    hypertone_url=engine.hypertone_url,
                    attribution_ceiling=engine.sigma_cal.get("attribution_ceiling", {}),
                ))
                return

            if path == "/api/state" or path.endswith("/api/state"):
                nodes = [{k: v for k, v in n.items() if k != "seqs"} for n in engine.user_nodes]
                self._send_json(dict(ok=True, state=engine.last_state, user_nodes=nodes))
                return

            if path == "/api/audio_sync" or path.endswith("/api/audio_sync"):
                if engine.hypertone_url:
                    try:
                        with urllib.request.urlopen(engine.hypertone_url, timeout=1.5) as resp:
                            adata = json.loads(resp.read().decode("utf-8"))
                        self._send_json(engine.map_hypertone_audio_sync(adata.get("state", adata)))
                        return
                    except Exception as exc:
                        self._send_json(dict(ok=False, error=f"Hypertone poll failed: {exc}"), 502)
                        return
                self._send_json(dict(ok=True, mapped_visual_state=engine.last_state))
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, 404)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"error": "Invalid Content-Length"}, 400)
                return
            if n < 0 or n > MAX_POST_BYTES:
                self._send_json({"error": f"Payload exceeds {MAX_POST_BYTES // (1024 * 1024)} MB limit"}, 413)
                return
            try:
                raw = self.rfile.read(n) if n > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON root must be an object")
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON payload: {exc}"}, 400)
                return

            try:
                if path in ("/api/synthesize", "/synthesize") or path.endswith("/api/synthesize"):
                    self._send_json(engine.synthesize(payload))
                    return
                if path == "/api/ingest_image" or path.endswith("/api/ingest_image"):
                    b64 = str(payload.get("image_base64", ""))
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    try:
                        raw_img = base64.b64decode(b64, validate=True)
                    except Exception as exc:
                        self._send_json({"error": f"Invalid base64 image data: {exc}"}, 400)
                        return
                    try:
                        out = engine.ingest_image(
                            raw_img,
                            filename=str(payload.get("filename", "upload.png")),
                            mode=str(payload.get("mode", "node")),
                            target_id=payload.get("target_id"),
                        )
                    except Exception as exc:
                        self._send_json({"error": f"Unreadable image file: {exc}"}, 400)
                        return
                    self._send_json(out)
                    return
                if path == "/api/remove_node" or path.endswith("/api/remove_node"):
                    self._send_json(engine.remove_user_node(pot_id=payload.get("pot_id"), index=payload.get("index")))
                    return
                if path == "/api/set_base_image" or path.endswith("/api/set_base_image"):
                    b64 = str(payload.get("image_base64", ""))
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    try:
                        raw_img = base64.b64decode(b64, validate=True)
                    except Exception as exc:
                        self._send_json({"error": f"Invalid base64 image data: {exc}"}, 400)
                        return
                    try:
                        out = engine.base_canvas.load(raw_img, filename=str(payload.get("filename", "base.png")))
                    except Exception as exc:
                        self._send_json({"error": f"Unreadable base image: {exc}"}, 400)
                        return
                    self._send_json(out)
                    return
                if path == "/api/rollback_base_image" or path.endswith("/api/rollback_base_image"):
                    self._send_json(engine.base_canvas.rollback(clear=bool(payload.get("clear", False))))
                    return
                if path == "/api/wormhole_jump" or path.endswith("/api/wormhole_jump"):
                    self._send_json(engine.wormhole_jump(payload))
                    return
                if path == "/api/semantic_compose" or path.endswith("/api/semantic_compose"):
                    self._send_json(parse_semantic_visual_instruction(str(payload.get("instruction", ""))))
                    return
                if path == "/api/audio_sync" or path.endswith("/api/audio_sync"):
                    self._send_json(engine.map_hypertone_audio_sync(payload))
                    return
                self._send_json({"error": f"Unknown POST endpoint: {path}"}, 404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

        def log_message(self, fmt, *args):
            print(f"[STUDIO HTTP] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="METAPAINTER STUDIO MK.IV Self-Hosted Visual Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8769)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--no-gpu", action="store_true", help="Run fast CPU procedural Curl-Morphogenesis engine without loading SD-Turbo")
    ap.add_argument("--offline", action="store_true", help="Require local HuggingFace cache only")
    ap.add_argument("--hypertone-url", default=None, help="Optional HYPERTONE STUDIO /api/state URL for live audio-visual sync")
    args = ap.parse_args()

    engine = MetapainterStudioEngine(use_gpu=(not args.no_gpu), device=args.device, hypertone_url=args.hypertone_url, offline=args.offline)
    srv = ReusableThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[METAPAINTER STUDIO MK.IV] Serving UI & API at http://{args.host}:{args.port}/ (device={engine.device})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[METAPAINTER STUDIO MK.IV] Shutting down cleanly.", flush=True)
        srv.server_close()


if __name__ == "__main__":
    main()
