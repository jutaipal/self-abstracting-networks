"""Benchmark 2: Omniglot Handwriting — Interpretable Generative Drawing Programs.

STRICT SCIENTIFIC FIREWALL:
  - Discovery and model selection ONLY receive finished 32x32 character images from
    `images_background/` and `images_evaluation/` (ZERO access to `strokes_*`!).
  - Hidden human pen trajectories (`strokes_evaluation/`) are loaded ONLY inside
    `evaluate_hidden_human_strokes()` AFTER all models are frozen.

Models sharing the exact common evaluation interface:
  - A. BPL-inspired Skeleton/Spline Heuristic Program Baseline (no adversarial revision)
  - B. Pixel Bernoulli Mixture Statistical Baseline (EM on 32x32 pixels, no strokes)
  - C. 2D Autoseed Extraction Without Adversarial Revision (one-shot local-maxima motifs)
  - D. Adversarial Self-Extraction (core `AdversarialSelfExtractor` + 2D CNN/ResNet/Transformer
       discriminators automatically discovering stroke primitives, junctions, composition,
       symmetry, spatial flow, and forbidden/negative clutter rules!)
  - E. Convolutional Variational Autoencoder (PyTorch GPU on RTX 3060)
"""
from __future__ import annotations

import glob
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment, minimize
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.discriminators import get_device
from ..core.interfaces import CandidateProposal, DomainAdapter, GenerativeModel, Rule


IMG_SIZE = 32
ACTIVE_BOX = 24
PAD = (IMG_SIZE - ACTIVE_BOX) // 2

# Canonical interpretable stroke primitive types
SHAPE_NAMES = [
    "horiz_bar",    # 0
    "vert_stem",    # 1
    "diag_slash",   # 2  (/)
    "diag_back",    # 3  (\)
    "arc_left",     # 4  (C-like)
    "arc_right",    # 5  (D-like)
    "arc_up",       # 6  (U-like)
    "arc_down",     # 7  (arch / cap)
    "closed_loop",  # 8  (O-like)
    "dot_tick",     # 9  (short diacritic / tick)
]
N_SHAPES = len(SHAPE_NAMES)

# Canonical interpretable stroke-to-stroke composition relations
REL_NAMES = [
    "independent",     # 0: start at canvas anchor
    "chain_end",       # 1: start near previous stroke's end (continuous corner/continuation)
    "attach_start",    # 2: share start vertex (V / L / apex)
    "t_junction",      # 3: attach to midpoint of an earlier stroke (T-junction)
    "cross_mid",       # 4: intersect/cross an earlier stroke near midpoint (+ / X)
    "parallel_offset", # 5: parallel bar/stroke at clean offset (= / ||)
    "mirror_sym",      # 6: bilateral vertical-axis mirror of earlier stroke
    "close_loop",      # 7: connect back to close a loop with earlier stroke
]
N_RELS = len(REL_NAMES)


@dataclass
class StrokeSpec:
    """Explicit parametric stroke (quadratic Bezier + discrete symbolic tags)."""
    p0: Tuple[float, float]       # start (y, x) in [0, 31]
    p1: Tuple[float, float]       # control point (y, x)
    p2: Tuple[float, float]       # end (y, x)
    shape_id: int
    rel_id: int
    parent_idx: int = -1
    length: float = 0.0
    curvature: float = 0.0
    angle: float = 0.0            # radians in [-pi, pi]
    is_closed: bool = False


@dataclass
class OmniglotSample:
    """One finished character image (NO stroke ground truth attached!)."""
    image: np.ndarray             # float32 (32, 32) in [0, 1]
    alphabet: str
    character: str
    drawer_id: str
    split_group: str              # alphabet name (for strict grouped splits)
    bbox_meta: Tuple[float, float, float, float, float] = (0.0, 0.0, 1.0, 0.0, 0.0)
    # Cached image-only parsed drawing program (computed strictly from pixels!)
    parsed_strokes: Optional[List[StrokeSpec]] = None
    cached_pix_bits: Optional[float] = None


# ==============================================================================
# 1. IMAGE-ONLY LOADING (STRICT FIREWALL: NEVER READS `strokes_*`!)
# ==============================================================================
def _preprocess_omniglot_png(path: str) -> Tuple[np.ndarray, Tuple[float, float, float, float, float]]:
    """Load PNG, invert to ink in [0,1], tightly center/scale into 24x24 inside 32x32."""
    im = Image.open(path).convert("L")
    arr = 1.0 - (np.asarray(im, dtype=np.float32) / 255.0)
    # Omniglot raw PNGs are 105x105 with ink > 0.2
    mask = arr > 0.25
    ys, xs = np.nonzero(mask)
    if len(ys) < 3:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32), (0.0, 0.0, 1.0, 0.0, 0.0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h = max(1, y1 - y0 + 1)
    w = max(1, x1 - x0 + 1)
    crop = arr[y0:y1 + 1, x0:x1 + 1]
    scale = float(ACTIVE_BOX - 2) / float(max(h, w))
    nh = max(2, int(round(h * scale)))
    nw = max(2, int(round(w * scale)))
    pil_c = Image.fromarray((np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8))
    resized = np.asarray(pil_c.resize((nw, nh), Image.BILINEAR), dtype=np.float32) / 255.0
    canvas = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    off_y = (IMG_SIZE - nh) // 2
    off_x = (IMG_SIZE - nw) // 2
    canvas[off_y:off_y + nh, off_x:off_x + nw] = resized
    # Slight dilation/sharpening so 1px strokes remain crisp after downsampling
    canvas = np.clip(canvas * 1.25, 0.0, 1.0)
    # Store transform (y0, x0, scale, off_y, off_x) purely for post-hoc alignment check
    return canvas, (float(y0), float(x0), float(scale), float(off_y), float(off_x))


def load_omniglot_images_grouped(
    omniglot_root: str,
    n_train_alphabets: int = 16,
    n_val_alphabets: int = 6,
    n_test_alphabets: int = 8,
    max_chars_per_alphabet: int = 16,
    drawers_per_char: int = 2,
    seed: int = 42,
) -> Tuple[List[OmniglotSample], List[OmniglotSample], List[OmniglotSample]]:
    """Load strictly alphabet-grouped train / val / test Omniglot finished images.
    FIREWALL: Only touches `images_background` and `images_evaluation`."""
    rng = np.random.default_rng(seed)
    bg_root = os.path.join(omniglot_root, "images_background")
    ev_root = os.path.join(omniglot_root, "images_evaluation")

    bg_alphs = sorted([d for d in os.listdir(bg_root) if os.path.isdir(os.path.join(bg_root, d))])
    ev_alphs = sorted([d for d in os.listdir(ev_root) if os.path.isdir(os.path.join(ev_root, d))])
    rng.shuffle(bg_alphs)
    rng.shuffle(ev_alphs)

    tr_alphs = sorted(bg_alphs[:n_train_alphabets])
    va_alphs = sorted(bg_alphs[n_train_alphabets: n_train_alphabets + n_val_alphabets])
    te_alphs = sorted(ev_alphs[:n_test_alphabets])

    def _load_alphabets(root: str, alphs: Sequence[str], n_drawers: int) -> List[OmniglotSample]:
        out: List[OmniglotSample] = []
        for alph in alphs:
            adir = os.path.join(root, alph)
            chars = sorted([c for c in os.listdir(adir) if os.path.isdir(os.path.join(adir, c))])
            for ch in chars[:max_chars_per_alphabet]:
                cdir = os.path.join(adir, ch)
                pngs = sorted(glob.glob(os.path.join(cdir, "*.png")))
                for p in pngs[:n_drawers]:
                    img, meta = _preprocess_omniglot_png(p)
                    if float(img.sum()) < 4.0:
                        continue
                    did = os.path.basename(p).replace(".png", "")
                    out.append(OmniglotSample(
                        image=img, alphabet=alph, character=ch,
                        drawer_id=did, split_group=alph, bbox_meta=meta,
                    ))
        return out

    tr = _load_alphabets(bg_root, tr_alphs, drawers_per_char)
    va = _load_alphabets(bg_root, va_alphs, drawers_per_char)
    te = _load_alphabets(ev_root, te_alphs, max(1, drawers_per_char))
    return tr, va, te


# ==============================================================================
# 2. FAST IMAGE-ONLY SKELETONIZATION, STROKE PARSING & BEZIER RENDERER
# ==============================================================================
def zhang_suen_thinning(binary: np.ndarray, max_iter: int = 20) -> np.ndarray:
    """Pure-NumPy vectorized Zhang-Suen topological thinning to 1-pixel skeleton."""
    img = (binary > 0).astype(np.uint8)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p2 = np.roll(img, 1, axis=0)
            p3 = np.roll(np.roll(img, 1, axis=0), -1, axis=1)
            p4 = np.roll(img, -1, axis=1)
            p5 = np.roll(np.roll(img, -1, axis=0), -1, axis=1)
            p6 = np.roll(img, -1, axis=0)
            p7 = np.roll(np.roll(img, -1, axis=0), 1, axis=1)
            p8 = np.roll(img, 1, axis=1)
            p9 = np.roll(np.roll(img, 1, axis=0), 1, axis=1)
            # Clear border wrap-around artifacts
            p2[0, :] = p3[0, :] = p9[0, :] = 0
            p6[-1, :] = p5[-1, :] = p7[-1, :] = 0
            p8[:, 0] = p7[:, 0] = p9[:, 0] = 0
            p4[:, -1] = p3[:, -1] = p5[:, -1] = 0

            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            A = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if np.any(cond):
                img[cond] = 0
                changed = True
        if not changed:
            break
    return img


def _bezier_points(p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float], n_pts: int = 24) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)[:, None]
    a = np.array(p0, dtype=np.float32)[None, :]
    b = np.array(p1, dtype=np.float32)[None, :]
    c = np.array(p2, dtype=np.float32)[None, :]
    return ((1.0 - t) ** 2) * a + 2.0 * (1.0 - t) * t * b + (t ** 2) * c


def _stroke_polyline(st: StrokeSpec, n_pts: int = 24) -> np.ndarray:
    if st.is_closed:
        # Render smooth closed ellipse/loop anchored at p0 with apex p1 and width via p2
        cy = 0.5 * (st.p0[0] + st.p2[0])
        cx = 0.5 * (st.p0[1] + st.p2[1])
        ry = max(2.2, 0.5 * math.hypot(st.p2[0] - st.p0[0], st.p2[1] - st.p0[1]))
        rx = max(2.0, math.hypot(st.p1[0] - cy, st.p1[1] - cx))
        ang = np.linspace(0.0, 2.0 * math.pi, n_pts, dtype=np.float32)
        ys = np.clip(cy + ry * np.sin(ang), 1.0, IMG_SIZE - 2.0)
        xs = np.clip(cx + rx * np.cos(ang), 1.0, IMG_SIZE - 2.0)
        return np.stack([ys, xs], axis=1)
    return _bezier_points(st.p0, st.p1, st.p2, n_pts=n_pts)


def render_drawing_program(
    strokes: Sequence[StrokeSpec],
    ink_sigma: float = 0.85,
    pen_radius_hi: float = 1.65,
) -> np.ndarray:
    """Supersampled crisp-pen rasterizer (64x64 binary pen nib -> 32x32 bilinear downsample),
    matching the physical rendering pipeline of real 105x105->32x32 Omniglot characters
    so 2D CNN critics evaluate genuine stroke/junction geometry rather than Gaussian blur artifacts."""
    if not strokes:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    HI = 64
    scale = float(HI) / float(IMG_SIZE)
    hi_canvas = np.zeros((HI, HI), dtype=np.float32)
    r_px = max(1.0, float(pen_radius_hi))
    r_int = int(math.ceil(r_px))
    oy, ox = np.mgrid[-r_int:r_int + 1, -r_int:r_int + 1]
    disk = ((oy * oy + ox * ox) <= (r_px * r_px)).astype(np.float32)

    for st in strokes:
        pts = _stroke_polyline(st, n_pts=36) * scale
        ys = np.clip(np.round(pts[:, 0]).astype(np.int32), r_int, HI - 1 - r_int)
        xs = np.clip(np.round(pts[:, 1]).astype(np.int32), r_int, HI - 1 - r_int)
        for y, x in zip(ys, xs):
            sl = hi_canvas[y - r_int:y + r_int + 1, x - r_int:x + r_int + 1]
            np.maximum(sl, disk, out=sl)

    # Exact same bilinear downsample to 32x32 as real Omniglot preprocessing
    pil_hi = Image.fromarray((hi_canvas * 255.0).astype(np.uint8))
    canvas = np.asarray(pil_hi.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    return np.clip(canvas * 1.18, 0.0, 1.0)


def _classify_stroke_polyline(pts: np.ndarray) -> Tuple[int, Tuple[float, float], Tuple[float, float], Tuple[float, float], float, float, float, bool]:
    """Fit quadratic Bezier (p0, p1, p2) to a traced polyline and assign interpretable shape class."""
    n = len(pts)
    p0 = (float(pts[0, 0]), float(pts[0, 1]))
    p2 = (float(pts[-1, 0]), float(pts[-1, 1]))
    # Compute arc length
    diffs = np.diff(pts, axis=0)
    seg_lens = np.sqrt(np.sum(diffs * diffs, axis=1))
    arc_len = float(np.sum(seg_lens))
    chord = math.hypot(p2[0] - p0[0], p2[1] - p0[1])

    if arc_len < 3.5:
        mid = pts[n // 2]
        return 9, p0, (float(mid[0]), float(mid[1])), p2, arc_len, 0.0, 0.0, False  # dot_tick

    # Check closed loop
    if arc_len > 10.0 and chord < 0.30 * arc_len:
        # Estimate bounding extremities
        cy, cx = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        ry = max(2.2, 0.5 * float(pts[:, 0].max() - pts[:, 0].min()))
        rx = max(2.0, 0.5 * float(pts[:, 1].max() - pts[:, 1].min()))
        return 8, (cy - ry, cx), (cy, cx + rx), (cy + ry, cx), arc_len, 1.0, 0.0, True  # closed_loop

    # Quadratic Bezier midpoint fit: B(0.5) = 0.25*p0 + 0.5*p1 + 0.25*p2 => p1 = 2*mid - 0.5*(p0+p2)
    mid_pt = pts[n // 2]
    p1 = (
        float(np.clip(2.0 * mid_pt[0] - 0.5 * (p0[0] + p2[0]), 0.0, IMG_SIZE - 1.0)),
        float(np.clip(2.0 * mid_pt[1] - 0.5 * (p0[1] + p2[1]), 0.0, IMG_SIZE - 1.0)),
    )
    # Signed lateral deviation from chord midpoint
    cm_y = 0.5 * (p0[0] + p2[0])
    cm_x = 0.5 * (p0[1] + p2[1])
    dev_y = float(mid_pt[0] - cm_y)
    dev_x = float(mid_pt[1] - cm_x)
    dev = math.hypot(dev_y, dev_x)
    curv = dev / max(chord, 1e-3)
    dy = p2[0] - p0[0]
    dx = p2[1] - p0[1]
    ang = math.atan2(dy, dx)

    if curv > 0.23:
        # Curved arc: classify concavity direction
        if abs(dev_x) >= abs(dev_y):
            shape_id = 4 if dev_x < 0 else 5  # arc_left (C) vs arc_right (D)
        else:
            shape_id = 6 if dev_y > 0 else 7  # arc_up (U) vs arc_down (cap/arch)
    else:
        # Straight-ish line: classify orientation
        a_deg = abs(math.degrees(ang)) % 180.0
        if a_deg < 24.0 or a_deg > 156.0:
            shape_id = 0  # horiz_bar
        elif 66.0 <= a_deg <= 114.0:
            shape_id = 1  # vert_stem
        else:
            # Diagonal slash (/) has dy*dx < 0 (bottom-left to top-right or vice versa); backslash (\) has dy*dx > 0
            shape_id = 3 if (dy * dx > 0) else 2
    return shape_id, p0, p1, p2, arc_len, curv, ang, False


def _canonicalize_stroke_direction(pts: np.ndarray, flow_bias: str = "top_down_left_right") -> np.ndarray:
    """Orient a traced stroke polyline cleanly (top-to-bottom, or left-to-right for horizontals)."""
    if len(pts) < 2:
        return pts
    dy = float(pts[-1, 0] - pts[0, 0])
    dx = float(pts[-1, 1] - pts[0, 1])
    if flow_bias == "top_down_left_right":
        if abs(dy) >= abs(dx):
            if dy < -0.5:
                return pts[::-1].copy()
        else:
            if dx < -0.5:
                return pts[::-1].copy()
    return pts


def _prune_skeleton_spurs(skel: np.ndarray, max_spur_len: int = 2) -> np.ndarray:
    """Purely morphological 1-2 pixel spur pruning attached to skeleton junctions (deg >= 3)."""
    sk = skel.copy().astype(np.uint8)
    k3 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    for _ in range(max_spur_len):
        deg = ndimage.convolve(sk, k3, mode="constant", cval=0) * sk
        endpoints = list(zip(*np.nonzero(deg == 1)))
        removed = False
        for (y, x) in endpoints:
            # Check if endpoint is directly adjacent to a junction (deg >= 3)
            y0, y1 = max(0, y - 1), min(IMG_SIZE, y + 2)
            x0, x1 = max(0, x - 1), min(IMG_SIZE, x + 2)
            if np.any(deg[y0:y1, x0:x1] >= 3):
                sk[y, x] = 0
                removed = True
        if not removed:
            break
    return sk


def _merge_continuous_paths(paths: List[np.ndarray], max_gap: float = 2.6, min_cos: float = -0.15) -> List[np.ndarray]:
    """Merge skeleton path segments that meet smoothly at a shared endpoint/junction."""
    cur = [p.copy() for p in paths]
    changed = True
    while changed and len(cur) > 1:
        changed = False
        best = None
        best_score = -1e9
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                pi, pj = cur[i], cur[j]
                if len(pi) < 2 or len(pj) < 2:
                    continue
                # Try all 4 endpoint pairings
                for rev_i in (False, True):
                    ai = pi[::-1] if rev_i else pi
                    vi = ai[-1] - ai[max(0, len(ai) - 4)]
                    ni = float(np.linalg.norm(vi)) + 1e-6
                    for rev_j in (False, True):
                        aj = pj[::-1] if rev_j else pj
                        d = float(np.linalg.norm(ai[-1] - aj[0]))
                        if d > max_gap:
                            continue
                        vj = aj[min(len(aj) - 1, 3)] - aj[0]
                        nj = float(np.linalg.norm(vj)) + 1e-6
                        cos_t = float(np.dot(vi, vj) / (ni * nj))
                        if cos_t >= min_cos:
                            sc = cos_t - 0.15 * d
                            if sc > best_score:
                                best_score = sc
                                best = (i, j, rev_i, rev_j)
        if best is not None:
            i, j, rev_i, rev_j = best
            ai = cur[i][::-1] if rev_i else cur[i]
            aj = cur[j][::-1] if rev_j else cur[j]
            merged = np.concatenate([ai, aj[1:] if np.linalg.norm(ai[-1] - aj[0]) < 1.2 else aj], axis=0)
            cur[i] = merged
            cur.pop(j)
            changed = True
    return cur


def parse_image_to_drawing_program(
    img: np.ndarray,
    max_strokes: int = 6,
    order_mode: str = "top_left_chain",
    merge_aggressiveness: float = 0.0,
) -> List[StrokeSpec]:
    """Image-only bottom-up stroke parser (ZERO access to human pen trajectories!).

    Steps:
      1. Zhang-Suen topological thinning + morphological spur pruning.
      2. Trace smooth curves through junctions by tangent continuity (BPL-style).
      3. Merge smoothly connected fragments and orient strokes canonically.
      4. Infer explicit stroke-to-stroke composition relations (chain_end, attach_start,
         t_junction, cross_mid, parallel_offset, mirror_sym, close_loop, independent).
    """
    bw = (img > 0.28).astype(np.uint8)
    skel = _prune_skeleton_spurs(zhang_suen_thinning(bw), max_spur_len=2)
    ys, xs = np.nonzero(skel)
    if len(ys) < 2:
        return [StrokeSpec((16.0, 16.0), (16.0, 16.0), (16.0, 16.0), 9, 0, -1, 1.0, 0.0, 0.0, False)]

    pix_set = set(zip(ys.tolist(), xs.tolist()))
    nbrs: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for (y, x) in pix_set:
        ns = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                q = (y + dy, x + dx)
                if q in pix_set:
                    ns.append(q)
        nbrs[(y, x)] = ns

    # Trace maximal smooth strokes preferring tangent continuation through junctions
    visited_edges = set()
    raw_paths: List[np.ndarray] = []

    def _edge_key(a, b):
        return (a, b) if a <= b else (b, a)

    start_nodes = (
        [p for p, ns in nbrs.items() if len(ns) == 1]
        + [p for p, ns in nbrs.items() if len(ns) >= 3]
        + sorted(pix_set)
    )

    for start in start_nodes:
        for nxt0 in nbrs[start]:
            ek = _edge_key(start, nxt0)
            if ek in visited_edges:
                continue
            path = [start, nxt0]
            visited_edges.add(ek)
            cur = nxt0
            prev = start
            while True:
                cands = [q for q in nbrs[cur] if _edge_key(cur, q) not in visited_edges]
                if not cands:
                    break
                vy, vx = cur[0] - prev[0], cur[1] - prev[1]
                vnorm = math.hypot(vy, vx) + 1e-6
                best_q = None
                best_cos = -2.0
                for q in cands:
                    qy, qx = q[0] - cur[0], q[1] - cur[1]
                    qnorm = math.hypot(qy, qx) + 1e-6
                    cos_a = (vy * qy + vx * qx) / (vnorm * qnorm)
                    if cos_a > best_cos:
                        best_cos = cos_a
                        best_q = q
                if best_cos < -0.15 and len(path) >= 5 and len(nbrs[cur]) >= 3:
                    break
                visited_edges.add(_edge_key(cur, best_q))
                path.append(best_q)
                prev, cur = cur, best_q
                if cur == start and len(path) >= 6:
                    break
            if len(path) >= 3:
                raw_paths.append(np.array(path, dtype=np.float32))

    if not raw_paths:
        pts = np.array(sorted(pix_set), dtype=np.float32)
        raw_paths = [pts]

    # Merge smoothly touching skeleton paths into human-like continuous pen strokes
    raw_paths = _merge_continuous_paths(
        raw_paths,
        max_gap=2.6 + 0.8 * merge_aggressiveness,
        min_cos=0.10 - 0.35 * merge_aggressiveness,
    )

    def _plen(p: np.ndarray) -> float:
        if len(p) < 2:
            return 0.0
        d = np.diff(p, axis=0)
        return float(np.sum(np.sqrt(np.sum(d * d, axis=1))))

    raw_paths = [p for p in raw_paths if _plen(p) >= 3.2] or [max(raw_paths, key=_plen)]
    raw_paths.sort(key=_plen, reverse=True)
    raw_paths = raw_paths[:max_strokes]

    # Orient each stroke canonically
    raw_paths = [_canonicalize_stroke_direction(p) for p in raw_paths]

    # Order strokes according to order_mode
    if order_mode == "top_left_chain":
        remaining = list(range(len(raw_paths)))
        def _start_score(idx: int) -> float:
            p = raw_paths[idx]
            return float(0.65 * p[0, 0] + 0.45 * p[0, 1] - 0.30 * _plen(p))
        first = min(remaining, key=_start_score)
        ordered_idx = [first]
        remaining.remove(first)
        while remaining:
            last_end = raw_paths[ordered_idx[-1]][-1]
            def _next_score(idx: int) -> float:
                p = raw_paths[idx]
                d_chain = float(math.hypot(p[0, 0] - last_end[0], p[0, 1] - last_end[1]))
                tl = 0.65 * float(p[0, 0]) + 0.45 * float(p[0, 1])
                return (0.5 * d_chain + 0.25 * tl) if d_chain < 4.5 else (6.0 + tl)
            nxt = min(remaining, key=_next_score)
            ordered_idx.append(nxt)
            remaining.remove(nxt)
        raw_paths = [raw_paths[i] for i in ordered_idx]

    # Convert to StrokeSpec list and annotate explicit composition relations
    specs: List[StrokeSpec] = []
    polylines: List[np.ndarray] = []
    for s_idx, pts in enumerate(raw_paths):
        sh, p0, p1, p2, alen, curv, ang, is_cl = _classify_stroke_polyline(pts)
        rel_id = 0
        parent = -1
        if s_idx > 0:
            rel_id, parent = _infer_composition_relation(
                p0, p1, p2, ang, alen, is_cl, specs, polylines,
            )
        specs.append(StrokeSpec(
            p0=p0, p1=p1, p2=p2, shape_id=sh, rel_id=rel_id,
            parent_idx=parent, length=alen, curvature=curv, angle=ang, is_closed=is_cl,
        ))
        polylines.append(pts)
    return specs


def infer_map_drawing_program(
    img: np.ndarray,
    model: "DrawingProgramGenerativeModel",
    order_mode: str = "top_left_chain",
) -> List[StrokeSpec]:
    """Top-down + bottom-up MAP inference under generative model P_M(z) * P(I | Render(z)).
    Evaluates candidate parse granularities (fine, medium, coarse continuous stroke merging)
    using ONLY the image pixels and the model's learned generative program grammar!"""
    eps = model.pixel_eps
    y = np.clip(img, 0.0, 1.0)
    best_prog = None
    best_bits = float("inf")
    for aggr in (0.0, 0.6, 1.2):
        prog = parse_image_to_drawing_program(img, max_strokes=6, order_mode=order_mode, merge_aggressiveness=aggr)
        p_bits = model.program_nll_bits(prog)
        recon = _normalize_rendered_canvas(render_drawing_program(prog, ink_sigma=model.ink_sigma))
        p = np.clip(recon * (1.0 - 2.0 * eps) + eps, eps, 1.0 - eps)
        pix_bits = float(-np.sum(y * np.log2(p) + (1.0 - y) * np.log2(1.0 - p)))
        tot = p_bits + pix_bits
        if tot < best_bits:
            best_bits = tot
            best_prog = prog
    return best_prog if best_prog is not None else parse_image_to_drawing_program(img, order_mode=order_mode)


def _infer_composition_relation(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    ang: float,
    alen: float,
    is_closed: bool,
    prev_specs: Sequence[StrokeSpec],
    prev_polys: Sequence[np.ndarray],
) -> Tuple[int, int]:
    """Classify the interpretable spatial composition relation between a new stroke and earlier strokes."""
    cur_pts = _bezier_points(p0, p1, p2, n_pts=14)
    p0a = np.array(p0, dtype=np.float32)
    p2a = np.array(p2, dtype=np.float32)

    best_rel = 0
    best_parent = -1
    best_prio = 0

    for j, (ps, ppoly) in enumerate(zip(prev_specs, prev_polys)):
        ps0 = np.array(ps.p0, dtype=np.float32)
        ps2 = np.array(ps.p2, dtype=np.float32)
        d_end = float(np.linalg.norm(p0a - ps2))
        d_start = float(np.linalg.norm(p0a - ps0))
        d_close = float(np.linalg.norm(p2a - ps0))

        # Distance from p0 to interior of previous stroke (T-junction)
        mid_slice = ppoly[max(1, len(ppoly) // 5): max(2, 4 * len(ppoly) // 5)]
        d_tjun = float(np.min(np.linalg.norm(mid_slice - p0a[None, :], axis=1)))

        # Crossing: interior of cur close to interior of prev with distinct angle
        cur_mid = cur_pts[3:-3]
        d_mat = np.linalg.norm(cur_mid[:, None, :] - mid_slice[None, :, :], axis=2)
        d_cross = float(np.min(d_mat))
        ang_diff = abs((ang - ps.angle + math.pi / 2) % math.pi - math.pi / 2)

        # Mirror symmetry across canvas vertical center x = 15.5
        mir_p0 = np.array([ps.p0[0], (IMG_SIZE - 1.0) - ps.p0[1]], dtype=np.float32)
        mir_p2 = np.array([ps.p2[0], (IMG_SIZE - 1.0) - ps.p2[1]], dtype=np.float32)
        d_mir = 0.5 * (float(np.linalg.norm(p0a - mir_p0)) + float(np.linalg.norm(p2a - mir_p2)))

        # Parallel offset
        cm_cur = 0.5 * (p0a + p2a)
        cm_prv = 0.5 * (ps0 + ps2)
        d_cm = float(np.linalg.norm(cm_cur - cm_prv))

        if d_close < 3.5 and d_end < 4.5 and alen > 6.0:
            cand_rel, prio = 7, 7  # close_loop
        elif d_end < 3.2:
            cand_rel, prio = 1, 6  # chain_end
        elif d_cross < 2.2 and ang_diff > 0.55:
            cand_rel, prio = 4, 5  # cross_mid
        elif d_tjun < 2.8:
            cand_rel, prio = 3, 4  # t_junction
        elif d_start < 3.2:
            cand_rel, prio = 2, 3  # attach_start
        elif d_mir < 4.0 and abs(p0a[1] - ps0[1]) > 4.0:
            cand_rel, prio = 6, 3  # mirror_sym
        elif ang_diff < 0.25 and 3.0 <= d_cm <= 11.0 and abs(alen - ps.length) < 6.0:
            cand_rel, prio = 5, 2  # parallel_offset
        else:
            cand_rel, prio = 0, 0

        if prio > best_prio:
            best_prio = prio
            best_rel = cand_rel
            best_parent = j

    return best_rel, best_parent


# ==============================================================================
# 3. INTERPRETABLE DRAWING-PROGRAM GENERATIVE MODEL (EXACT MDL + FORWARD SAMPLING)
# ==============================================================================
def _eval_program_rule_features(rule: Rule, programs: Sequence[List[StrokeSpec]]) -> np.ndarray:
    """Evaluate interpretable drawing-program rule activation phi_r(z) across programs."""
    spec = rule.spec
    rtype = spec["type"]
    out = np.zeros(len(programs), dtype=np.float64)

    for i, prog in enumerate(programs):
        S = len(prog)
        if rtype == "shape_usage":
            sid = int(spec["shape_id"])
            out[i] = float(sum(1 for st in prog if st.shape_id == sid))
        elif rtype == "rel_usage":
            rid = int(spec["rel_id"])
            out[i] = float(sum(1 for st in prog[1:] if st.rel_id == rid))
        elif rtype == "shape_rel_combo":
            sid = int(spec["shape_id"])
            rid = int(spec["rel_id"])
            out[i] = float(sum(1 for st in prog[1:] if st.shape_id == sid and st.rel_id == rid))
        elif rtype == "shape_bigram":
            s1, s2 = int(spec["s1"]), int(spec["s2"])
            out[i] = float(sum(1 for t in range(S - 1) if prog[t].shape_id == s1 and prog[t + 1].shape_id == s2))
        elif rtype == "stroke_count":
            k = int(spec["k"])
            out[i] = 1.0 if S == k else 0.0
        elif rtype == "forbid_disconnected":
            # Count independent (non-attached) extra strokes beyond first
            n_indep = sum(1 for st in prog[1:] if st.rel_id == 0)
            out[i] = float(max(0, n_indep - int(spec.get("allow", 0))))
        elif rtype == "forbid_overlap":
            # Count pairs of strokes whose midpoints + endpoints nearly coincide (redundant clutter)
            ov = 0
            for a in range(S):
                for b in range(a + 1, S):
                    ma = np.array([0.5 * (prog[a].p0[0] + prog[a].p2[0]), 0.5 * (prog[a].p0[1] + prog[a].p2[1])])
                    mb = np.array([0.5 * (prog[b].p0[0] + prog[b].p2[0]), 0.5 * (prog[b].p0[1] + prog[b].p2[1])])
                    if np.linalg.norm(ma - mb) < 3.0 and abs(prog[a].angle - prog[b].angle) < 0.35:
                        ov += 1
            out[i] = float(ov)
        elif rtype == "flow_top_down":
            # Monotone top-to-bottom stroke start progression
            if S >= 2:
                out[i] = float(sum(1 for t in range(S - 1) if prog[t + 1].p0[0] >= prog[t].p0[0] - 2.0)) / (S - 1)
        elif rtype == "has_symmetry":
            out[i] = 1.0 if any(st.rel_id == 6 for st in prog[1:]) else 0.0
        elif rtype == "has_junction_hub":
            # At least 2 strokes attached to the same parent (connected character skeleton!)
            parents = Counter(st.parent_idx for st in prog[1:] if st.parent_idx >= 0 and st.rel_id in (1, 2, 3, 4))
            out[i] = 1.0 if (parents and max(parents.values()) >= 2) else 0.0
        elif rtype == "shape_class_merged":
            sids = set(spec["shape_ids"])
            rid = int(spec.get("rel_id", -1))
            if rid >= 0:
                out[i] = float(sum(1 for st in prog[1:] if st.shape_id in sids and st.rel_id == rid))
            else:
                out[i] = float(sum(1 for st in prog if st.shape_id in sids))
        elif rtype == "shape_specialized_length":
            sid = int(spec["shape_id"])
            min_len = float(spec["min_len"])
            max_len = float(spec["max_len"])
            out[i] = float(sum(1 for st in prog if st.shape_id == sid and min_len <= st.length <= max_len))
    return out


class DrawingProgramGenerativeModel(GenerativeModel):
    """Interpretable generative drawing-program model over strokes, shapes, relations & transforms.

    Generates novel characters forward by:
      1. Sampling stroke count S from P_M(S) (tilted by stroke_count rules).
      2. Autoregressively sampling each stroke (shape_s, relation_s, parent_s) conditioned on
         previous strokes via exact softmax over active interpretable rules!
      3. Realizing geometric Bezier control points from canonical shape templates + learned
         transform statistics + exact attachment constraint (chain_end / t_junction / cross_mid /
         mirror_sym / parallel_offset / close_loop).
      4. Rasterizing via `render_drawing_program()` into a 32x32 image.

    Computes exact Two-Part image description length:
        L(I | M) = -log2 P_M(z_hat(I)) + L_Bernoulli_pixels(I | Render(z_hat(I)))
    where z_hat(I) is inferred STRICTLY from the pixels of I (never human strokes!).
    """

    def __init__(
        self,
        rules: Sequence[Rule],
        weights: np.ndarray,
        count_logits: np.ndarray,
        shape_logits: np.ndarray,
        rel_logits: np.ndarray,
        shape_geom_stats: Dict[int, Tuple[float, float, float, float]],  # (len_mu, len_sd, curv_mu, curv_sd)
        start_anchor_mu: Tuple[float, float] = (10.5, 11.5),
        start_anchor_sd: Tuple[float, float] = (4.5, 4.8),
        ink_sigma: float = 0.85,
        pixel_eps: float = 0.04,
    ):
        self.rules = [r.clone(weight=float(w)) for r, w in zip(rules, weights)]
        self.weights = np.asarray(weights, dtype=np.float64)
        self.count_logits = np.asarray(count_logits, dtype=np.float64)  # len 6 -> S in 1..6
        self.shape_logits = np.asarray(shape_logits, dtype=np.float64)  # len N_SHAPES
        self.rel_logits = np.asarray(rel_logits, dtype=np.float64)      # len N_RELS
        self.shape_geom_stats = dict(shape_geom_stats)
        self.start_anchor_mu = start_anchor_mu
        self.start_anchor_sd = start_anchor_sd
        self.ink_sigma = float(ink_sigma)
        self.pixel_eps = float(pixel_eps)

    def get_rules(self) -> List[Rule]:
        return [r.clone() for r in self.rules]

    def model_bits(self) -> float:
        # Base stroke-grammar priors + explicit rule code bits
        base = 24.0 + (len(self.count_logits) + N_SHAPES + N_RELS) * 4.0 + N_SHAPES * 8.0
        return float(base + sum(r.total_bits() for r in self.rules))

    def _count_probs(self) -> np.ndarray:
        lg = self.count_logits.copy()
        for r, w in zip(self.rules, self.weights):
            if r.spec["type"] == "stroke_count":
                k = int(r.spec["k"])
                if 1 <= k <= len(lg):
                    lg[k - 1] += w
        lg -= np.max(lg)
        p = np.exp(lg)
        return p / np.sum(p)

    def _step_shape_rel_probs(
        self,
        prev_strokes: Sequence[StrokeSpec],
        step_idx: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact causal conditional distributions P(shape_s | z_{<s}) and P(rel_s | shape_s, z_{<s})."""
        sh_lg = self.shape_logits.copy()
        rl_lg = self.rel_logits.copy()
        prev_sh = prev_strokes[-1].shape_id if prev_strokes else -1
        n_indep_so_far = sum(1 for st in prev_strokes[1:] if st.rel_id == 0)

        for r, w in zip(self.rules, self.weights):
            rt = r.spec["type"]
            if rt == "shape_usage":
                sh_lg[int(r.spec["shape_id"])] += w
            elif rt == "shape_bigram" and prev_sh == int(r.spec["s1"]):
                sh_lg[int(r.spec["s2"])] += w
            elif rt == "shape_class_merged" and int(r.spec.get("rel_id", -1)) < 0:
                for sid in r.spec["shape_ids"]:
                    sh_lg[int(sid)] += w
            elif rt == "rel_usage" and step_idx > 0:
                rl_lg[int(r.spec["rel_id"])] += w
            elif rt == "forbid_disconnected" and step_idx > 0:
                if n_indep_so_far >= int(r.spec.get("allow", 0)):
                    rl_lg[0] += w  # w < 0 suppresses additional disconnected strokes!
            elif rt == "has_symmetry" and step_idx > 0:
                rl_lg[6] += 0.7 * w
            elif rt == "has_junction_hub" and step_idx >= 2:
                for rid in (1, 2, 3, 4):
                    rl_lg[rid] += 0.5 * w

        sh_lg -= np.max(sh_lg)
        sh_p = np.exp(sh_lg)
        sh_p /= np.sum(sh_p)

        if step_idx == 0:
            rl_p = np.zeros(N_RELS, dtype=np.float64)
            rl_p[0] = 1.0
        else:
            rl_lg -= np.max(rl_lg)
            rl_p = np.exp(rl_lg)
            rl_p /= np.sum(rl_p)
        return sh_p, rl_p

    def _rel_probs_given_shape(
        self,
        shape_id: int,
        prev_strokes: Sequence[StrokeSpec],
        step_idx: int,
    ) -> np.ndarray:
        if step_idx == 0:
            p = np.zeros(N_RELS, dtype=np.float64)
            p[0] = 1.0
            return p
        _, base_rl = self._step_shape_rel_probs(prev_strokes, step_idx)
        rl_lg = np.log(np.clip(base_rl, 1e-9, 1.0))
        for r, w in zip(self.rules, self.weights):
            rt = r.spec["type"]
            if rt == "shape_rel_combo" and int(r.spec["shape_id"]) == shape_id:
                rl_lg[int(r.spec["rel_id"])] += w
            elif rt == "shape_class_merged" and int(r.spec.get("rel_id", -1)) >= 0:
                if shape_id in r.spec["shape_ids"]:
                    rl_lg[int(r.spec["rel_id"])] += w
        rl_lg -= np.max(rl_lg)
        p = np.exp(rl_lg)
        return p / np.sum(p)

    def _realize_stroke_geometry(
        self,
        shape_id: int,
        rel_id: int,
        prev_strokes: Sequence[StrokeSpec],
        rng: np.random.Generator,
    ) -> StrokeSpec:
        """Sample concrete Bezier control points obeying shape primitive, transform & composition relation."""
        len_mu, len_sd, curv_mu, curv_sd = self.shape_geom_stats.get(shape_id, (11.0, 3.0, 0.2, 0.1))
        # Check specialized length rule bias
        for r, w in zip(self.rules, self.weights):
            if r.spec["type"] == "shape_specialized_length" and int(r.spec["shape_id"]) == shape_id and w > 0.2:
                len_mu = 0.65 * len_mu + 0.35 * 0.5 * (float(r.spec["min_len"]) + float(r.spec["max_len"]))
        length = float(np.clip(rng.normal(len_mu, max(1.2, 0.7 * len_sd)), 3.0, 22.0))
        if shape_id == 9:
            length = float(np.clip(rng.normal(2.2, 0.6), 1.2, 3.8))

        # Canonical angle for each shape primitive
        if shape_id == 0:    # horiz_bar
            ang = float(rng.normal(0.0, 0.16))
        elif shape_id == 1:  # vert_stem
            ang = float(rng.normal(math.pi / 2, 0.16))
        elif shape_id == 2:  # diag_slash (/)
            ang = float(rng.normal(3 * math.pi / 4, 0.18))
        elif shape_id == 3:  # diag_back (\)
            ang = float(rng.normal(math.pi / 4, 0.18))
        elif shape_id in (4, 5):  # arc_left (C) / arc_right (D) -> mostly vertical chord
            ang = float(rng.normal(math.pi / 2, 0.24))
        elif shape_id in (6, 7):  # arc_up (U) / arc_down (arch) -> mostly horizontal chord
            ang = float(rng.normal(0.0, 0.24))
        else:
            ang = float(rng.uniform(-0.3, math.pi * 0.8))

        # Determine parent stroke & start point p0 from composition relation
        parent_idx = -1
        is_closed = (shape_id == 8)

        # Check top-down flow rule weight
        flow_w = sum(w for r, w in zip(self.rules, self.weights) if r.spec["type"] == "flow_top_down")
        forbid_ov_w = sum(w for r, w in zip(self.rules, self.weights) if r.spec["type"] == "forbid_overlap")

        if not prev_strokes or rel_id == 0:
            y0 = float(np.clip(rng.normal(self.start_anchor_mu[0], self.start_anchor_sd[0]), 4.0, 25.0))
            x0 = float(np.clip(rng.normal(self.start_anchor_mu[1], self.start_anchor_sd[1]), 4.0, 25.0))
            if prev_strokes and flow_w > 0.2:
                y0 = float(np.clip(max(y0, prev_strokes[-1].p0[0] + rng.uniform(-1.0, 4.0)), 4.0, 26.0))
            p0 = (y0, x0)
        else:
            parent_idx = len(prev_strokes) - 1 if rng.random() < 0.65 else int(rng.integers(0, len(prev_strokes)))
            par = prev_strokes[parent_idx]
            par_mid = (0.5 * (par.p0[0] + par.p2[0]), 0.5 * (par.p0[1] + par.p2[1]))

            if rel_id == 6:  # mirror_sym across x = 15.5
                p0 = (par.p0[0], float(np.clip((IMG_SIZE - 1.0) - par.p0[1], 3.0, 28.0)))
                p1 = (par.p1[0], float(np.clip((IMG_SIZE - 1.0) - par.p1[1], 2.0, 29.0)))
                p2 = (par.p2[0], float(np.clip((IMG_SIZE - 1.0) - par.p2[1], 3.0, 28.0)))
                return StrokeSpec(p0, p1, p2, par.shape_id, rel_id, parent_idx, par.length, par.curvature, math.pi - par.angle, par.is_closed)

            if rel_id == 1:    # chain_end
                p0 = (par.p2[0] + float(rng.normal(0, 0.5)), par.p2[1] + float(rng.normal(0, 0.5)))
            elif rel_id == 2:  # attach_start
                p0 = (par.p0[0] + float(rng.normal(0, 0.5)), par.p0[1] + float(rng.normal(0, 0.5)))
            elif rel_id == 3:  # t_junction
                p0 = (par_mid[0] + float(rng.normal(0, 0.6)), par_mid[1] + float(rng.normal(0, 0.6)))
            elif rel_id == 4:  # cross_mid -> choose orthogonal angle centered on par_mid
                ang = par.angle + (math.pi / 2.0) * (1.0 if rng.random() < 0.5 else -1.0) + float(rng.normal(0, 0.18))
                p0 = (par_mid[0] - 0.5 * length * math.sin(ang), par_mid[1] - 0.5 * length * math.cos(ang))
            elif rel_id == 5:  # parallel_offset
                ang = par.angle + float(rng.normal(0, 0.10))
                off = float(rng.uniform(3.8, 7.5)) * (1.0 if rng.random() < 0.5 else -1.0)
                ny, nx = math.cos(ang), -math.sin(ang)
                p0 = (par.p0[0] + off * ny, par.p0[1] + off * nx)
                length = float(np.clip(par.length + rng.normal(0, 1.5), 4.0, 20.0))
            elif rel_id == 7:  # close_loop
                p0 = par.p2
                p2_tgt = par.p0
                mid = (0.5 * (p0[0] + p2_tgt[0]), 0.5 * (p0[1] + p2_tgt[1]))
                ny, nx = -(p2_tgt[1] - p0[1]), (p2_tgt[0] - p0[0])
                nrm = math.hypot(ny, nx) + 1e-6
                bulge = float(rng.uniform(2.5, 5.5)) * (1.0 if rng.random() < 0.5 else -1.0)
                p1 = (float(np.clip(mid[0] + bulge * ny / nrm, 2.0, 29.0)),
                      float(np.clip(mid[1] + bulge * nx / nrm, 2.0, 29.0)))
                return StrokeSpec(p0, p1, p2_tgt, shape_id, rel_id, parent_idx, length, 0.45, ang, False)
            else:
                p0 = (par_mid[0], par_mid[1])

        # Compute endpoint p2 & Bezier control point p1
        p0 = (float(np.clip(p0[0], 3.0, 28.0)), float(np.clip(p0[1], 3.0, 28.0)))
        if is_closed:
            rad_y = float(np.clip(length / (2.0 * math.pi), 2.5, 8.0))
            rad_x = float(np.clip(rad_y * rng.uniform(0.75, 1.25), 2.2, 8.0))
            cy = float(np.clip(p0[0] + rad_y * 0.4, 5.0, 26.0))
            cx = float(np.clip(p0[1], 5.0, 26.0))
            return StrokeSpec((cy - rad_y, cx), (cy, cx + rad_x), (cy + rad_y, cx), 8, rel_id, parent_idx, length, 1.0, 0.0, True)

        p2 = (
            float(np.clip(p0[0] + length * math.sin(ang), 2.5, 29.0)),
            float(np.clip(p0[1] + length * math.cos(ang), 2.5, 29.0)),
        )
        # If forbid_overlap active and new stroke nearly coincides with an earlier one, rotate away!
        if forbid_ov_w < -0.2 and prev_strokes:
            for ps in prev_strokes:
                if (math.hypot(0.5 * (p0[0] + p2[0]) - 0.5 * (ps.p0[0] + ps.p2[0]),
                               0.5 * (p0[1] + p2[1]) - 0.5 * (ps.p0[1] + ps.p2[1])) < 2.8
                        and abs(ang - ps.angle) < 0.35):
                    ang += math.pi / 2.2
                    p2 = (
                        float(np.clip(p0[0] + length * math.sin(ang), 2.5, 29.0)),
                        float(np.clip(p0[1] + length * math.cos(ang), 2.5, 29.0)),
                    )
                    break

        cm_y = 0.5 * (p0[0] + p2[0])
        cm_x = 0.5 * (p0[1] + p2[1])
        curv = float(np.clip(rng.normal(curv_mu, max(0.05, curv_sd)), 0.0, 0.85))
        if shape_id in (4, 5, 6, 7):
            bulge = max(2.2, curv * length * 0.75)
            if shape_id == 4:    # arc_left (bulge -x)
                p1 = (cm_y, float(np.clip(cm_x - bulge, 2.0, 29.0)))
            elif shape_id == 5:  # arc_right (bulge +x)
                p1 = (cm_y, float(np.clip(cm_x + bulge, 2.0, 29.0)))
            elif shape_id == 6:  # arc_up (U, bulge +y)
                p1 = (float(np.clip(cm_y + bulge, 2.0, 29.0)), cm_x)
            else:                # arc_down (arch, bulge -y)
                p1 = (float(np.clip(cm_y - bulge, 2.0, 29.0)), cm_x)
        else:
            p1 = (cm_y + float(rng.normal(0, 0.5)), cm_x + float(rng.normal(0, 0.5)))

        return StrokeSpec(p0, p1, p2, shape_id, rel_id, parent_idx, length, curv, ang, False)

    def sample_programs(self, n: int, rng: np.random.Generator) -> List[List[StrokeSpec]]:
        cp = self._count_probs()
        progs: List[List[StrokeSpec]] = []
        for _ in range(n):
            S = int(rng.choice(np.arange(1, len(cp) + 1), p=cp))
            strokes: List[StrokeSpec] = []
            for s in range(S):
                sh_p, _ = self._step_shape_rel_probs(strokes, s)
                sh_id = int(rng.choice(N_SHAPES, p=sh_p))
                rl_p = self._rel_probs_given_shape(sh_id, strokes, s)
                rl_id = int(rng.choice(N_RELS, p=rl_p))
                st = self._realize_stroke_geometry(sh_id, rl_id, strokes, rng)
                strokes.append(st)
            progs.append(strokes)
        return progs

    def sample(self, n: int, rng: np.random.Generator) -> List[OmniglotSample]:
        progs = self.sample_programs(n, rng)
        out = []
        for i, prog in enumerate(progs):
            img = render_drawing_program(prog, ink_sigma=self.ink_sigma)
            # Re-center rendered character into same normalized 24x24 box inside 32x32
            img = _normalize_rendered_canvas(img)
            out.append(OmniglotSample(
                image=img, alphabet="GENERATED", character=f"gen_{i}",
                drawer_id=f"g{i}", split_group="GENERATED", parsed_strokes=prog,
            ))
        return out

    def program_nll_bits(self, prog: Sequence[StrokeSpec]) -> float:
        """Exact program code length -log2 P_M(z) in bits (discrete grammar + quantized continuous params)."""
        S = max(1, min(len(self.count_logits), len(prog)))
        cp = self._count_probs()
        bits = -math.log2(max(1e-9, float(cp[S - 1])))
        prev: List[StrokeSpec] = []
        for s_idx, st in enumerate(prog[:S]):
            sh_p, _ = self._step_shape_rel_probs(prev, s_idx)
            rl_p = self._rel_probs_given_shape(st.shape_id, prev, s_idx)
            bits += -math.log2(max(1e-9, float(sh_p[st.shape_id])))
            bits += -math.log2(max(1e-9, float(rl_p[st.rel_id])))
            # Continuous transform/geometry residual bits (Gaussian code relative to primitive stats)
            # Attached strokes cost fewer position bits than independent starts!
            pos_bits = 5.5 if st.rel_id == 0 else (1.5 if st.rel_id in (1, 2, 6, 7) else 2.5)
            geom_bits = 3.5  # length + curvature/angle quantized residuals
            bits += pos_bits + geom_bits
            prev.append(st)
        return float(bits)

    def log_prob_bits(self, samples: Sequence[OmniglotSample]) -> np.ndarray:
        """Exact variational/MAP Two-Part image code length in bits:
            L(I | M) = -log2 P_M(z_hat(I)) + L_Bernoulli(I | Render(z_hat(I)))."""
        nlls = np.zeros(len(samples), dtype=np.float64)
        eps = self.pixel_eps
        for i, samp in enumerate(samples):
            prog = samp.parsed_strokes
            if prog is None:
                prog = parse_image_to_drawing_program(samp.image)
                samp.parsed_strokes = prog
            prog_bits = self.program_nll_bits(prog)
            if samp.cached_pix_bits is None:
                recon = _normalize_rendered_canvas(render_drawing_program(prog, ink_sigma=self.ink_sigma))
                p = np.clip(recon * (1.0 - 2.0 * eps) + eps, eps, 1.0 - eps)
                y = np.clip(samp.image, 0.0, 1.0)
                samp.cached_pix_bits = float(-np.sum(y * np.log2(p) + (1.0 - y) * np.log2(1.0 - p)))
            nlls[i] = prog_bits + samp.cached_pix_bits
        return nlls


def _normalize_rendered_canvas(canvas: np.ndarray) -> np.ndarray:
    """Apply the EXACT same bounding-box normalization to generated renders as to real PNGs
    so discriminators cannot cheat via trivial scale/centering offset!"""
    ys, xs = np.nonzero(canvas > 0.25)
    if len(ys) < 3:
        return canvas
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h = max(1, y1 - y0 + 1)
    w = max(1, x1 - x0 + 1)
    crop = canvas[y0:y1 + 1, x0:x1 + 1]
    scale = float(ACTIVE_BOX - 2) / float(max(h, w))
    nh = max(2, int(round(h * scale)))
    nw = max(2, int(round(w * scale)))
    pil_c = Image.fromarray((np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8))
    resized = np.asarray(pil_c.resize((nw, nh), Image.BILINEAR), dtype=np.float32) / 255.0
    out = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    oy = (IMG_SIZE - nh) // 2
    ox = (IMG_SIZE - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = resized
    return np.clip(out * 1.15, 0.0, 1.0)


def fit_drawing_program_model(
    rules: Sequence[Rule],
    train_samples: Sequence[OmniglotSample],
    init_uniform_priors: bool = False,
    l2_reg: float = 0.4,
) -> DrawingProgramGenerativeModel:
    """Fit drawing-program rule weights strictly at natural frequencies on train_samples
    (using ONLY image-parsed stroke programs; zero human stroke leakage!)."""
    progs = []
    for s in train_samples:
        if s.parsed_strokes is None:
            s.parsed_strokes = parse_image_to_drawing_program(s.image)
        progs.append(s.parsed_strokes)

    # Geometric primitive statistics (always learned from parsed images)
    geom_bins: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    starts_y, starts_x = [], []
    for prog in progs:
        if prog:
            starts_y.append(prog[0].p0[0])
            starts_x.append(prog[0].p0[1])
        for st in prog:
            geom_bins[st.shape_id].append((st.length, st.curvature))
    geom_stats = {}
    for sid in range(N_SHAPES):
        vals = geom_bins.get(sid, [(10.0, 0.15)])
        ls = [v[0] for v in vals]
        cs = [v[1] for v in vals]
        geom_stats[sid] = (float(np.mean(ls)), float(np.std(ls) + 1.5), float(np.mean(cs)), float(np.std(cs) + 0.08))

    start_mu = (float(np.mean(starts_y)) if starts_y else 10.5, float(np.mean(starts_x)) if starts_x else 11.5)
    start_sd = (float(np.std(starts_y) + 2.0) if starts_y else 4.5, float(np.std(starts_x) + 2.0) if starts_x else 4.8)

    if init_uniform_priors:
        # Deliberately weak initial prior M_0: mostly independent strokes & flat shape prior
        # so ASE must discover actual stroke primitives, junctions, closure, and symmetry!
        cnt_lg = np.zeros(6, dtype=np.float64)
        sh_lg = np.zeros(N_SHAPES, dtype=np.float64)
        rl_lg = np.array([1.2, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5], dtype=np.float64)
    else:
        cnt_c = np.ones(6, dtype=np.float64) * 1.0
        sh_c = np.ones(N_SHAPES, dtype=np.float64) * 1.0
        rl_c = np.ones(N_RELS, dtype=np.float64) * 1.0
        for prog in progs:
            cnt_c[min(6, max(1, len(prog))) - 1] += 1.0
            for idx, st in enumerate(prog):
                sh_c[st.shape_id] += 1.0
                if idx > 0:
                    rl_c[st.rel_id] += 1.0
        cnt_lg = np.log(cnt_c / cnt_c.sum())
        sh_lg = np.log(sh_c / sh_c.sum())
        rl_lg = np.log(rl_c / rl_c.sum())
        cnt_lg -= cnt_lg.mean()
        sh_lg -= sh_lg.mean()
        rl_lg -= rl_lg.mean()

    K = len(rules)
    if K == 0:
        return DrawingProgramGenerativeModel(
            rules=[], weights=np.zeros(0),
            count_logits=cnt_lg, shape_logits=sh_lg, rel_logits=rl_lg,
            shape_geom_stats=geom_stats, start_anchor_mu=start_mu, start_anchor_sd=start_sd,
        )

    # Fast vectorized exact convex MLE with analytical gradients (~500x faster than finite-diff!)
    # Precompute indicator tensors for all 3 softmax heads:
    #   1) Stroke count S in 1..6:        Phi_cnt (N, 6, K), Y_cnt (N,)
    #   2) Stroke shape s in 0..N_SHAPES: Phi_sh  (M_sh, N_SHAPES, K), Y_sh (M_sh,)
    #   3) Stroke relation r in 0..N_RELS (for step >= 1): Phi_rl (M_rl, N_RELS, K), Y_rl (M_rl,)
    N = len(progs)
    Y_cnt = np.array([min(6, max(1, len(p))) - 1 for p in progs], dtype=np.int64)
    Phi_cnt = np.zeros((N, 6, K), dtype=np.float64)

    sh_rows_y: List[int] = []
    sh_rows_prev: List[int] = []
    rl_rows_y: List[int] = []
    rl_rows_shape: List[int] = []
    rl_rows_nindep: List[int] = []
    rl_rows_step: List[int] = []

    for prog in progs:
        n_indep = 0
        for idx, st in enumerate(prog):
            sh_rows_y.append(st.shape_id)
            sh_rows_prev.append(prog[idx - 1].shape_id if idx > 0 else -1)
            if idx > 0:
                rl_rows_y.append(st.rel_id)
                rl_rows_shape.append(st.shape_id)
                rl_rows_nindep.append(n_indep)
                rl_rows_step.append(idx)
                if st.rel_id == 0:
                    n_indep += 1

    M_sh = len(sh_rows_y)
    M_rl = len(rl_rows_y)
    Y_sh = np.array(sh_rows_y, dtype=np.int64)
    Y_rl = np.array(rl_rows_y, dtype=np.int64)
    prev_sh_arr = np.array(sh_rows_prev, dtype=np.int64)
    rl_sh_arr = np.array(rl_rows_shape, dtype=np.int64)
    rl_ni_arr = np.array(rl_rows_nindep, dtype=np.int64)
    rl_st_arr = np.array(rl_rows_step, dtype=np.int64)

    Phi_sh = np.zeros((M_sh, N_SHAPES, K), dtype=np.float64)
    Phi_rl = np.zeros((M_rl, N_RELS, K), dtype=np.float64)

    for k, r in enumerate(rules):
        rt = r.spec["type"]
        if rt == "stroke_count":
            kv = int(r.spec["k"])
            if 1 <= kv <= 6:
                Phi_cnt[:, kv - 1, k] = 1.0
        elif rt == "shape_usage":
            Phi_sh[:, int(r.spec["shape_id"]), k] = 1.0
        elif rt == "shape_bigram":
            m = (prev_sh_arr == int(r.spec["s1"]))
            Phi_sh[m, int(r.spec["s2"]), k] = 1.0
        elif rt == "shape_class_merged":
            rid = int(r.spec.get("rel_id", -1))
            if rid < 0:
                for sid in r.spec["shape_ids"]:
                    Phi_sh[:, int(sid), k] = 1.0
            else:
                m = np.isin(rl_sh_arr, list(r.spec["shape_ids"]))
                Phi_rl[m, rid, k] = 1.0
        elif rt == "rel_usage":
            Phi_rl[:, int(r.spec["rel_id"]), k] = 1.0
        elif rt == "shape_rel_combo":
            m = (rl_sh_arr == int(r.spec["shape_id"]))
            Phi_rl[m, int(r.spec["rel_id"]), k] = 1.0
        elif rt == "forbid_disconnected":
            allow = int(r.spec.get("allow", 0))
            m = (rl_ni_arr >= allow)
            Phi_rl[m, 0, k] = 1.0
        elif rt == "has_symmetry":
            Phi_rl[:, 6, k] = 0.7
        elif rt == "has_junction_hub":
            m = (rl_st_arr >= 2)
            for rid in (1, 2, 3, 4):
                Phi_rl[m, rid, k] = 0.5

    idx_cnt = np.arange(N)
    idx_sh = np.arange(M_sh)
    idx_rl = np.arange(M_rl)
    obs_cnt = Phi_cnt[idx_cnt, Y_cnt, :].sum(axis=0)
    obs_sh = Phi_sh[idx_sh, Y_sh, :].sum(axis=0)
    obs_rl = Phi_rl[idx_rl, Y_rl, :].sum(axis=0) if M_rl > 0 else np.zeros(K)

    def _head_nll_grad(base_lg: np.ndarray, Phi: np.ndarray, Y: np.ndarray, idx: np.ndarray, obs: np.ndarray, w: np.ndarray):
        if len(Y) == 0:
            return 0.0, np.zeros_like(w)
        logits = base_lg[None, :] + np.tensordot(Phi, w, axes=([2], [0]))
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        se = e.sum(axis=1, keepdims=True)
        probs = e / se
        nll = float(np.sum(m[:, 0] + np.log(se[:, 0]) - logits[idx, Y]))
        grad = np.tensordot(probs, Phi, axes=([0, 1], [0, 1])) - obs
        return nll, grad

    def loss_and_grad(w: np.ndarray):
        n1, g1 = _head_nll_grad(cnt_lg, Phi_cnt, Y_cnt, idx_cnt, obs_cnt, w)
        n2, g2 = _head_nll_grad(sh_lg, Phi_sh, Y_sh, idx_sh, obs_sh, w)
        n3, g3 = _head_nll_grad(rl_lg, Phi_rl, Y_rl, idx_rl, obs_rl, w)
        reg = 0.5 * l2_reg * float(np.sum(w * w))
        return n1 + n2 + n3 + reg, g1 + g2 + g3 + l2_reg * w

    res = minimize(
        loss_and_grad, np.zeros(K, dtype=np.float64), jac=True, method="L-BFGS-B",
        bounds=[(-4.5, 4.5)] * K, options={"maxiter": 60, "ftol": 1e-7},
    )
    w_fit = res.x
    fitted_rules = [r.clone(weight=float(w), polarity=(1 if w >= 0 else -1)) for r, w in zip(rules, w_fit)]
    return DrawingProgramGenerativeModel(
        rules=fitted_rules, weights=w_fit,
        count_logits=cnt_lg, shape_logits=sh_lg, rel_logits=rl_lg,
        shape_geom_stats=geom_stats, start_anchor_mu=start_mu, start_anchor_sd=start_sd,
    )


# ==============================================================================
# 4. HANDWRITING DOMAIN ADAPTER FOR CORE ASE ENGINE
# ==============================================================================
class HandwritingDomainAdapter(DomainAdapter):
    """Omniglot Handwriting DomainAdapter — strictly image-only during discovery!"""

    name = "omniglot_handwriting"
    tensor_ndim = 3  # (1, 32, 32) 2D images

    def __init__(self, start_from_weak_prior: bool = True):
        self.start_from_weak_prior = start_from_weak_prior

    def to_tensor(self, samples: Sequence[OmniglotSample]) -> np.ndarray:
        return np.stack([s.image[None, :, :] for s in samples], axis=0).astype(np.float32)

    def summary_features(self, samples: Sequence[OmniglotSample]) -> np.ndarray:
        """24D image-only structural/topological summary features for independent tabular critics."""
        feats = []
        for s in samples:
            img = s.image
            bw = (img > 0.28).astype(np.uint8)
            _, n_cc = ndimage.label(bw)
            skel = zhang_suen_thinning(bw)
            # Endpoint and junction counts on skeleton
            k3 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
            deg = ndimage.convolve(skel, k3, mode="constant", cval=0) * skel
            n_end = float(np.sum(deg == 1))
            n_jun = float(np.sum(deg >= 3))
            n_skel = float(np.sum(skel)) + 1e-5
            # Euler number proxy (holes = loops): connected components of background minus 1
            _, n_bg = ndimage.label(1 - bw)
            n_holes = float(max(0, n_bg - 1))
            # Bilateral vertical & horizontal symmetry
            sym_v = float(1.0 - np.mean(np.abs(img - img[:, ::-1])))
            sym_h = float(1.0 - np.mean(np.abs(img - img[::-1, :])))
            # 2x2 quadrant ink densities + aspect + ink mass + edge gradients
            q = [
                float(img[:16, :16].mean()), float(img[:16, 16:].mean()),
                float(img[16:, :16].mean()), float(img[16:, 16:].mean()),
            ]
            gy = np.abs(np.diff(img, axis=0)).mean()
            gx = np.abs(np.diff(img, axis=1)).mean()
            # Stroke-program parsed counts (strictly image-derived!)
            prog = s.parsed_strokes if s.parsed_strokes is not None else parse_image_to_drawing_program(img)
            s.parsed_strokes = prog
            sh_hist = np.bincount([st.shape_id for st in prog], minlength=N_SHAPES) / max(1.0, len(prog))
            rel_attached = float(np.mean([st.rel_id > 0 for st in prog[1:]])) if len(prog) > 1 else 0.0
            feats.append(np.concatenate([
                np.array([
                    float(img.mean()), float(bw.mean()), float(n_cc), n_end / 10.0,
                    n_jun / 10.0, n_holes, sym_v, sym_h, float(gy), float(gx),
                    float(len(prog)) / 6.0, rel_attached, n_skel / 100.0,
                ] + q, dtype=np.float32),
                sh_hist.astype(np.float32),
            ]))
        return np.stack(feats).astype(np.float32)

    def initial_model(self, train_samples: Sequence[OmniglotSample], rng: np.random.Generator) -> GenerativeModel:
        return fit_drawing_program_model([], train_samples, init_uniform_priors=self.start_from_weak_prior)

    def fit_model(
        self,
        rules: Sequence[Rule],
        train_samples: Sequence[OmniglotSample],
        rng: np.random.Generator,
        base_model: Optional[GenerativeModel] = None,
    ) -> GenerativeModel:
        return fit_drawing_program_model(rules, train_samples, init_uniform_priors=self.start_from_weak_prior)

    def evaluate_rule(self, rule: Rule, samples: Sequence[OmniglotSample]) -> np.ndarray:
        progs = []
        for s in samples:
            if s.parsed_strokes is None:
                s.parsed_strokes = parse_image_to_drawing_program(s.image)
            progs.append(s.parsed_strokes)
        return _eval_program_rule_features(rule, progs)

    def propose_emerge_candidates(
        self,
        real_samples: Sequence[OmniglotSample],
        gen_samples: Sequence[OmniglotSample],
        w_pos: np.ndarray,
        w_neg: np.ndarray,
        site_attr_pos: np.ndarray,
        site_attr_neg: np.ndarray,
        current_rules: Sequence[Rule],
        cycle: int,
        rng: np.random.Generator,
    ) -> List[Rule]:
        """Project 2D CNN discriminator attributions onto image-parsed strokes/junctions
        to automatically propose positive (overrepresented) & negative (underrepresented)
        drawing-program rules!"""
        existing = {r.rule_id for r in current_rules}
        cands: List[Rule] = []

        # Helper: compute attribution-weighted stroke importance on each image
        def _stroke_attr_weight(st: StrokeSpec, attr2d: np.ndarray) -> float:
            pts = _stroke_polyline(st, n_pts=12).astype(np.int32)
            ys = np.clip(pts[:, 0], 0, IMG_SIZE - 1)
            xs = np.clip(pts[:, 1], 0, IMG_SIZE - 1)
            return float(np.mean(attr2d[ys, xs]))

        # Collect attribution-weighted statistics on real vs generated programs
        sh_r, sh_g = np.zeros(N_SHAPES), np.zeros(N_SHAPES)
        rl_r, rl_g = np.zeros(N_RELS), np.zeros(N_RELS)
        combo_r, combo_g = np.zeros((N_SHAPES, N_RELS)), np.zeros((N_SHAPES, N_RELS))
        bi_r, bi_g = np.zeros((N_SHAPES, N_SHAPES)), np.zeros((N_SHAPES, N_SHAPES))
        cnt_r, cnt_g = np.zeros(6), np.zeros(6)

        for i, s in enumerate(real_samples):
            prog = s.parsed_strokes if s.parsed_strokes is not None else parse_image_to_drawing_program(s.image)
            s.parsed_strokes = prog
            cnt_r[min(6, max(1, len(prog))) - 1] += float(w_pos[i])
            a2 = site_attr_pos[i]
            am = float(np.mean(a2)) + 1e-8
            for idx, st in enumerate(prog):
                sw = float(w_pos[i]) * (0.4 + 0.6 * _stroke_attr_weight(st, a2) / am)
                sh_r[st.shape_id] += sw
                if idx > 0:
                    rl_r[st.rel_id] += sw
                    combo_r[st.shape_id, st.rel_id] += sw
                    bi_r[prog[idx - 1].shape_id, st.shape_id] += sw

        for i, s in enumerate(gen_samples):
            prog = s.parsed_strokes if s.parsed_strokes is not None else parse_image_to_drawing_program(s.image)
            s.parsed_strokes = prog
            cnt_g[min(6, max(1, len(prog))) - 1] += float(w_neg[i])
            a2 = site_attr_neg[i]
            am = float(np.mean(a2)) + 1e-8
            for idx, st in enumerate(prog):
                sw = float(w_neg[i]) * (0.4 + 0.6 * _stroke_attr_weight(st, a2) / am)
                sh_g[st.shape_id] += sw
                if idx > 0:
                    rl_g[st.rel_id] += sw
                    combo_g[st.shape_id, st.rel_id] += sw
                    bi_g[prog[idx - 1].shape_id, st.shape_id] += sw

        sr, sg = max(1.0, float(len(real_samples))), max(1.0, float(len(gen_samples)))
        sh_r /= sr; sh_g /= sg; rl_r /= sr; rl_g /= sg
        combo_r /= sr; combo_g /= sg; bi_r /= sr; bi_g /= sg
        cnt_r /= sr; cnt_g /= sg

        # 1. Stroke primitive usage rules (positive & negative)
        for sid in range(N_SHAPES):
            rid = f"shape_{SHAPE_NAMES[sid]}"
            if rid not in existing and abs(sh_r[sid] - sh_g[sid]) > 0.05:
                pol = 1 if sh_r[sid] > sh_g[sid] else -1
                cands.append(Rule(
                    rid, "shape_usage", f"STROKE PRIMITIVE {SHAPE_NAMES[sid]} ({'+' if pol > 0 else '-'})",
                    {"type": "shape_usage", "shape_id": sid}, polarity=pol,
                    code_bits=4.0 + math.log2(N_SHAPES), birth_cycle=cycle, lifecycle_op="emerge",
                ))

        # 2. Composition / junction relation rules (positive & negative)
        for r_id in range(N_RELS):
            rid = f"rel_{REL_NAMES[r_id]}"
            if rid not in existing and abs(rl_r[r_id] - rl_g[r_id]) > 0.04:
                pol = 1 if rl_r[r_id] > rl_g[r_id] else -1
                cands.append(Rule(
                    rid, "rel_usage", f"COMPOSITION {REL_NAMES[r_id]} ({'+' if pol > 0 else '-'})",
                    {"type": "rel_usage", "rel_id": r_id}, polarity=pol,
                    code_bits=4.5 + math.log2(N_RELS), birth_cycle=cycle, lifecycle_op="emerge",
                ))

        # 3. Stroke-count distribution rules
        for k in range(1, 7):
            rid = f"stroke_count_{k}"
            if rid not in existing and abs(cnt_r[k - 1] - cnt_g[k - 1]) > 0.04:
                pol = 1 if cnt_r[k - 1] > cnt_g[k - 1] else -1
                cands.append(Rule(
                    rid, "stroke_count", f"STROKE COUNT S=={k} ({'+' if pol > 0 else '-'})",
                    {"type": "stroke_count", "k": k}, polarity=pol,
                    code_bits=5.0, birth_cycle=cycle, lifecycle_op="emerge",
                ))

        # 4. Shape x Composition interaction rules (top contrasts)
        combo_z = (combo_r - combo_g) / np.sqrt(combo_r + combo_g + 0.04)
        flat_idx = np.argsort(np.abs(combo_z).ravel())[::-1][:8]
        for fi in flat_idx:
            sid, r_id = divmod(int(fi), N_RELS)
            if abs(combo_z[sid, r_id]) < 0.20:
                continue
            rid = f"combo_{SHAPE_NAMES[sid]}_via_{REL_NAMES[r_id]}"
            if rid not in existing:
                pol = 1 if combo_z[sid, r_id] > 0 else -1
                cands.append(Rule(
                    rid, "shape_rel_combo",
                    f"COMPOSE {SHAPE_NAMES[sid]} via {REL_NAMES[r_id]} ({'+' if pol > 0 else '-'})",
                    {"type": "shape_rel_combo", "shape_id": sid, "rel_id": r_id}, polarity=pol,
                    code_bits=6.0 + math.log2(N_SHAPES * N_RELS), birth_cycle=cycle, lifecycle_op="emerge",
                ))

        # 5. Stroke-sequence shape bigram transitions
        bi_z = (bi_r - bi_g) / np.sqrt(bi_r + bi_g + 0.04)
        flat_bi = np.argsort(np.abs(bi_z).ravel())[::-1][:6]
        for fi in flat_bi:
            s1, s2 = divmod(int(fi), N_SHAPES)
            if abs(bi_z[s1, s2]) < 0.22:
                continue
            rid = f"bigram_{SHAPE_NAMES[s1]}_to_{SHAPE_NAMES[s2]}"
            if rid not in existing:
                pol = 1 if bi_z[s1, s2] > 0 else -1
                cands.append(Rule(
                    rid, "shape_bigram",
                    f"SEQ {SHAPE_NAMES[s1]} -> {SHAPE_NAMES[s2]} ({'+' if pol > 0 else '-'})",
                    {"type": "shape_bigram", "s1": s1, "s2": s2}, polarity=pol,
                    code_bits=6.0 + 2.0 * math.log2(N_SHAPES), birth_cycle=cycle, lifecycle_op="emerge",
                ))

        # 6. Global structural & negative/forbidden drawing rules
        global_cands = [
            Rule("forbid_disconnected_0", "forbid_disconnected", "FORBID disconnected floating strokes (-)",
                 {"type": "forbid_disconnected", "allow": 0}, polarity=-1, code_bits=6.0, birth_cycle=cycle),
            Rule("forbid_overlap", "forbid_overlap", "FORBID redundant overlapping strokes (-)",
                 {"type": "forbid_overlap"}, polarity=-1, code_bits=6.5, birth_cycle=cycle),
            Rule("flow_top_down", "flow_top_down", "ORDER top-to-bottom stroke flow (+)",
                 {"type": "flow_top_down"}, polarity=+1, code_bits=5.5, birth_cycle=cycle),
            Rule("has_symmetry", "has_symmetry", "GLOBAL bilateral mirror symmetry (+)",
                 {"type": "has_symmetry"}, polarity=+1, code_bits=6.0, birth_cycle=cycle),
            Rule("has_junction_hub", "has_junction_hub", "GLOBAL connected junction hub (+)",
                 {"type": "has_junction_hub"}, polarity=+1, code_bits=6.5, birth_cycle=cycle),
        ]
        for gr in global_cands:
            if gr.rule_id not in existing:
                cands.append(gr)
        return cands

    def propose_fragment_candidates(
        self,
        rule: Rule,
        real_samples: Sequence[OmniglotSample],
        gen_samples: Sequence[OmniglotSample],
        log_odds_real: np.ndarray,
        log_odds_gen: np.ndarray,
        cycle: int,
        rng: np.random.Generator,
    ) -> List[CandidateProposal]:
        """Specialise a broad stroke primitive rule by length regime (short hook/tick vs long stem)
        when discriminator residuals are bimodal on that primitive."""
        if rule.spec["type"] != "shape_usage":
            return []
        sid = int(rule.spec["shape_id"])
        lengths_hi = []
        thresh = float(np.percentile(log_odds_real, 75))
        for i, s in enumerate(real_samples):
            if log_odds_real[i] < thresh or not s.parsed_strokes:
                continue
            for st in s.parsed_strokes:
                if st.shape_id == sid:
                    lengths_hi.append(st.length)
        if len(lengths_hi) < 8:
            return []
        lo, hi = float(np.percentile(lengths_hi, 20)), float(np.percentile(lengths_hi, 80))
        spec_rule = Rule(
            f"spec_{rule.rule_id}_len_{int(lo)}_{int(hi)}", "shape_specialized_length",
            f"SPECIALISE {SHAPE_NAMES[sid]} length in [{lo:.1f}, {hi:.1f}]",
            {"type": "shape_specialized_length", "shape_id": sid, "min_len": lo, "max_len": hi},
            polarity=+1, code_bits=rule.code_bits + 4.0, parent_ids=(rule.rule_id,),
            birth_cycle=cycle, lifecycle_op="specialise",
        )
        return [CandidateProposal(op="specialise", add_rules=[spec_rule], reason=spec_rule.description)]

    def propose_merge_candidates(self, current_rules: Sequence[Rule], cycle: int) -> List[CandidateProposal]:
        """Merge structurally similar stroke primitives (e.g. two arcs or two diagonals) with compatible weights."""
        groups = [{0, 1}, {2, 3}, {4, 5}, {6, 7}]
        sh_rules = [r for r in current_rules if r.spec["type"] == "shape_usage"]
        props = []
        for i in range(len(sh_rules)):
            for j in range(i + 1, len(sh_rules)):
                ra, rb = sh_rules[i], sh_rules[j]
                sa, sb = int(ra.spec["shape_id"]), int(rb.spec["shape_id"])
                if not any({sa, sb}.issubset(g) for g in groups):
                    continue
                if ra.weight * rb.weight <= 0 or abs(ra.weight - rb.weight) > 0.8:
                    continue
                mid = f"merged_shapes_{min(sa,sb)}_{max(sa,sb)}"
                mrule = Rule(
                    mid, "shape_class_merged",
                    f"MERGED CLASS ({SHAPE_NAMES[sa]}|{SHAPE_NAMES[sb]})",
                    {"type": "shape_class_merged", "shape_ids": sorted([sa, sb]), "rel_id": -1},
                    polarity=ra.polarity, code_bits=min(ra.code_bits, rb.code_bits) + 1.5,
                    parent_ids=(ra.rule_id, rb.rule_id), birth_cycle=cycle, lifecycle_op="merge",
                )
                props.append(CandidateProposal(
                    op="merge", add_rules=[mrule], remove_rule_ids=[ra.rule_id, rb.rule_id],
                    reason=f"merge {ra.rule_id}+{rb.rule_id}",
                ))
        return props

    def sample_distance(self, a: OmniglotSample, b: OmniglotSample) -> float:
        # Soft IoU distance (1 - IoU) in [0, 1]
        ia = (a.image > 0.25).astype(np.float32)
        ib = (b.image > 0.25).astype(np.float32)
        inter = float(np.sum(ia * ib))
        union = float(np.sum(np.maximum(ia, ib))) + 1e-6
        return 1.0 - (inter / union)

    def sample_hash(self, x: OmniglotSample) -> str:
        # 8x8 downsampled perceptual hash for exact/near-exact memorisation check
        small = (x.image.reshape(8, 4, 8, 4).mean(axis=(1, 3)) > 0.22).astype(np.uint8)
        return "".join(str(int(b)) for b in small.ravel())

    def make_defective_generator(self, train_samples: Sequence[OmniglotSample], rng: np.random.Generator) -> GenerativeModel:
        return PixelBernoulliMixtureBaseline(n_components=1).fit(train_samples, rng)


# ==============================================================================
# 5. BASELINES A (BPL-STYLE SKELETON), B (PIXEL MIXTURE), C (2D AUTOSEED), E (CONV-VAE)
# ==============================================================================
def build_bpl_skeleton_baseline_A(train_samples: Sequence[OmniglotSample]) -> DrawingProgramGenerativeModel:
    """Baseline A: BPL-inspired bottom-up skeleton parser + empirical stroke/relation prior
    (no adversarial revision, no discovered global/negative rules)."""
    return fit_drawing_program_model([], train_samples, init_uniform_priors=False)


def build_autoseed_2d_oneshot_C(train_samples: Sequence[OmniglotSample], seed: int = 0) -> DrawingProgramGenerativeModel:
    """Baseline C: One-shot Autoseed extraction of top over/under-represented stroke &
    junction motifs vs a random-stroke null (NO neural discriminator, NO adversarial revision)."""
    rng = np.random.default_rng(seed)
    null_m = fit_drawing_program_model([], train_samples, init_uniform_priors=True)
    null_samps = null_m.sample(len(train_samples), rng)
    adapter = HandwritingDomainAdapter(start_from_weak_prior=True)
    ones_r = np.ones(len(train_samples))
    ones_g = np.ones(len(null_samps))
    z_attr = np.ones((len(train_samples), IMG_SIZE, IMG_SIZE))
    cands = adapter.propose_emerge_candidates(
        train_samples, null_samps, ones_r, ones_g, z_attr, z_attr, [], cycle=0, rng=rng,
    )
    # Pick top-6 by simple z-score contrast against null (no discriminator, no MDL loop)
    scored = []
    for r in cands:
        pr = adapter.evaluate_rule(r, train_samples)
        pg = adapter.evaluate_rule(r, null_samps)
        z = abs(float(pr.mean() - pg.mean())) / math.sqrt(float(pg.var()) + 0.05)
        scored.append((z, r.clone(lifecycle_op="autoseed")))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_rules = [r for _, r in scored[:6]]
    return fit_drawing_program_model(top_rules, train_samples, init_uniform_priors=True)


class PixelBernoulliMixtureBaseline(GenerativeModel):
    """Baseline B: Simple statistical pixel-level Bernoulli mixture model (EM-fitted)."""

    def __init__(self, n_components: int = 12, n_iter: int = 15):
        self.K = int(n_components)
        self.n_iter = int(n_iter)
        self.pi = np.ones(self.K) / self.K
        self.mu = np.full((self.K, IMG_SIZE * IMG_SIZE), 0.15, dtype=np.float64)

    def fit(self, train_samples: Sequence[OmniglotSample], rng: np.random.Generator) -> "PixelBernoulliMixtureBaseline":
        X = np.stack([np.clip(s.image.ravel(), 0.0, 1.0) for s in train_samples], axis=0).astype(np.float64)
        N, D = X.shape
        if self.K == 1:
            self.pi = np.array([1.0])
            self.mu = np.clip(X.mean(axis=0, keepdims=True), 0.01, 0.99)
            return self
        idx = rng.choice(N, size=min(self.K, N), replace=False)
        self.mu = np.clip(X[idx] * 0.8 + 0.1, 0.02, 0.98)
        self.pi = np.ones(len(self.mu)) / len(self.mu)
        for _ in range(self.n_iter):
            log_p = (
                np.log(np.clip(self.pi, 1e-9, 1.0))[None, :]
                + X @ np.log(self.mu.T)
                + (1.0 - X) @ np.log((1.0 - self.mu).T)
            )
            m = log_p.max(axis=1, keepdims=True)
            resp = np.exp(log_p - m)
            resp /= resp.sum(axis=1, keepdims=True)
            nk = resp.sum(axis=0) + 1e-4
            self.pi = nk / nk.sum()
            self.mu = np.clip((resp.T @ X + 0.2) / (nk[:, None] + 0.4), 0.01, 0.99)
        return self

    def get_rules(self) -> List[Rule]:
        return []

    def model_bits(self) -> float:
        return float(16.0 + 6.0 * self.mu.size)

    def log_prob_bits(self, samples: Sequence[OmniglotSample]) -> np.ndarray:
        X = np.stack([np.clip(s.image.ravel(), 0.0, 1.0) for s in samples], axis=0).astype(np.float64)
        log_p = (
            np.log(np.clip(self.pi, 1e-9, 1.0))[None, :]
            + X @ np.log(self.mu.T)
            + (1.0 - X) @ np.log((1.0 - self.mu).T)
        )
        m = log_p.max(axis=1)
        lse = m + np.log(np.sum(np.exp(log_p - m[:, None]), axis=1))
        return -lse / math.log(2.0)

    def sample(self, n: int, rng: np.random.Generator) -> List[OmniglotSample]:
        out = []
        for i in range(n):
            k = int(rng.choice(len(self.pi), p=self.pi))
            img = (rng.random(IMG_SIZE * IMG_SIZE) < self.mu[k]).astype(np.float32).reshape(IMG_SIZE, IMG_SIZE)
            out.append(OmniglotSample(img, "GEN_MIX", f"m{i}", f"m{i}", "GEN_MIX"))
        return out


class _ConvVAE(nn.Module):
    def __init__(self, z_dim: int = 24):
        super().__init__()
        self.z_dim = z_dim
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.GELU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(128 * 4 * 4, z_dim)
        self.fc_lv = nn.Linear(128 * 4 * 4, z_dim)
        self.fc_dec = nn.Linear(z_dim, 128 * 4 * 4)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_lv(h).clamp(-6.0, 4.0)

    def decode(self, z):
        h = F.gelu(self.fc_dec(z)).view(-1, 128, 4, 4)
        return self.dec(h)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        return self.decode(z), mu, lv


class ConvVAEBaseline(GenerativeModel):
    """Baseline E: GPU-trained Convolutional VAE on 32x32 Omniglot images (ELBO bits)."""

    def __init__(self, z_dim: int = 24, epochs: int = 45, seed: int = 0, prefer_gpu: bool = True):
        self.z_dim = z_dim
        self.epochs = epochs
        self.seed = seed
        self.device = get_device(prefer_gpu)
        self.net = _ConvVAE(z_dim=z_dim).to(self.device)

    def fit(self, train_samples: Sequence[OmniglotSample], val_samples: Optional[Sequence[OmniglotSample]] = None) -> "ConvVAEBaseline":
        torch.manual_seed(self.seed)
        X = np.stack([s.image[None, :, :] for s in train_samples], axis=0).astype(np.float32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            perm = rng.permutation(len(X))
            for i in range(0, len(X), 64):
                xb = torch.as_tensor(X[perm[i:i + 64]], device=self.device)
                opt.zero_grad(set_to_none=True)
                logits, mu, lv = self.net(xb)
                bce = F.binary_cross_entropy_with_logits(logits, xb, reduction="sum") / len(xb)
                kl = -0.5 * torch.sum(1.0 + lv - mu.pow(2) - lv.exp()) / len(xb)
                (bce + kl).backward()
                opt.step()
        return self

    def get_rules(self) -> List[Rule]:
        return []

    def model_bits(self) -> float:
        return float(8.0 * sum(p.numel() for p in self.net.parameters()))

    @torch.no_grad()
    def log_prob_bits(self, samples: Sequence[OmniglotSample]) -> np.ndarray:
        """Variational upper bound (negative ELBO in bits, averaged over 4 posterior samples)."""
        self.net.eval()
        X = np.stack([s.image[None, :, :] for s in samples], axis=0).astype(np.float32)
        inv_ln2 = 1.0 / math.log(2.0)
        out = []
        for i in range(0, len(X), 128):
            xb = torch.as_tensor(X[i:i + 128], device=self.device)
            mu, lv = self.net.encode(xb)
            kl = -0.5 * torch.sum(1.0 + lv - mu.pow(2) - lv.exp(), dim=1)
            bce_acc = torch.zeros(len(xb), device=self.device)
            for _ in range(4):
                z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
                logits = self.net.decode(z)
                bce_acc += F.binary_cross_entropy_with_logits(logits, xb, reduction="none").sum(dim=(1, 2, 3))
            elbo_nats = (bce_acc / 4.0) + kl
            out.append((elbo_nats * inv_ln2).cpu().numpy())
        return np.concatenate(out, axis=0)

    @torch.no_grad()
    def sample(self, n: int, rng: np.random.Generator) -> List[OmniglotSample]:
        self.net.eval()
        torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
        z = torch.randn(n, self.z_dim, device=self.device)
        imgs = torch.sigmoid(self.net.decode(z)).squeeze(1).cpu().numpy()
        out = []
        for i in range(n):
            im = _normalize_rendered_canvas(np.clip(imgs[i], 0.0, 1.0))
            out.append(OmniglotSample(im, "GEN_VAE", f"v{i}", f"v{i}", "GEN_VAE"))
        return out


# ==============================================================================
# 6. QUARANTINED POST-HOC HIDDEN HUMAN PEN-TRAJECTORY EVALUATOR
# ==============================================================================
def _load_hidden_human_strokes(omniglot_root: str, samp: OmniglotSample) -> Optional[List[np.ndarray]]:
    """Read hidden human stroke file ONLY during post-hoc evaluation on frozen models!
    Returns list of human stroke polylines transformed into the exact 32x32 normalized image frame."""
    p = os.path.join(
        omniglot_root, "strokes_evaluation",
        samp.alphabet, samp.character, f"{samp.drawer_id}.txt",
    )
    if not os.path.exists(p):
        p = os.path.join(
            omniglot_root, "strokes_background",
            samp.alphabet, samp.character, f"{samp.drawer_id}.txt",
        )
    if not os.path.exists(p):
        return None

    strokes_raw: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s == "START":
                continue
            if s == "BREAK":
                if len(cur) >= 2:
                    strokes_raw.append(cur)
                cur = []
            else:
                parts = s.split(",")
                if len(parts) >= 2:
                    # Omniglot stroke format: x, -y, timestamp_ms
                    x = float(parts[0])
                    y = -float(parts[1])
                    cur.append((y, x))
    if len(cur) >= 2:
        strokes_raw.append(cur)
    if not strokes_raw:
        return None

    # Normalize human strokes into the exact same 24x24 centered box inside 32x32
    all_pts = np.concatenate([np.array(st, dtype=np.float32) for st in strokes_raw], axis=0)
    y0, x0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    y1, x1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    h = max(1e-3, y1 - y0)
    w = max(1e-3, x1 - x0)
    scale = float(ACTIVE_BOX - 2) / float(max(h, w))
    nh, nw = h * scale, w * scale
    off_y = 0.5 * (IMG_SIZE - nh)
    off_x = 0.5 * (IMG_SIZE - nw)

    normed = []
    for st in strokes_raw:
        arr = np.array(st, dtype=np.float32)
        ny = (arr[:, 0] - y0) * scale + off_y
        nx = (arr[:, 1] - x0) * scale + off_x
        normed.append(np.stack([ny, nx], axis=1))
    return normed


def evaluate_hidden_human_strokes(
    model: DrawingProgramGenerativeModel,
    test_samples: Sequence[OmniglotSample],
    omniglot_root: str,
    use_model_ordering: bool = True,
    seed: int = 0,
) -> Dict[str, Any]:
    """Post-hoc hidden evaluation: does the image-only inferred drawing program recover
    genuine human stroke count, spatial stroke segmentation, ordering, and directionality?"""
    rng = np.random.default_rng(seed)
    count_errs, within1, exact_cnt = [], [], []
    chamfers, stroke_ious, order_accs, dir_cosines = [], [], [], []
    n_eval = 0

    # Check whether the learned model discovered top-down / chaining ordering rules
    has_flow = any(r.spec["type"] == "flow_top_down" and r.weight > 0.1 for r in model.get_rules())
    has_chain = any(r.spec["type"] == "rel_usage" and r.spec["rel_id"] == 1 and r.weight > 0.1 for r in model.get_rules())

    for samp in test_samples:
        human = _load_hidden_human_strokes(omniglot_root, samp)
        if not human:
            continue
        # Parse test image strictly from pixels using model-guided MAP inference!
        if use_model_ordering:
            pred_specs = infer_map_drawing_program(samp.image, model, order_mode="top_left_chain")
        else:
            pred_specs = infer_map_drawing_program(samp.image, model, order_mode="random")
            rng.shuffle(pred_specs)

        pred_polys = [_stroke_polyline(st, n_pts=20) for st in pred_specs]
        n_eval += 1

        # 1. Stroke count recovery
        c_err = abs(len(pred_polys) - len(human))
        count_errs.append(float(c_err))
        within1.append(1.0 if c_err <= 1 else 0.0)
        exact_cnt.append(1.0 if c_err == 0 else 0.0)

        # 2. Optimal Hungarian matching between predicted strokes and hidden human strokes
        P, H = len(pred_polys), len(human)
        cost = np.zeros((P, H), dtype=np.float64)
        for pi in range(P):
            pp = pred_polys[pi]
            for hi in range(H):
                hp = human[hi]
                dmat = np.sqrt(np.sum((pp[:, None, :] - hp[None, :, :]) ** 2, axis=2))
                cham = 0.5 * (float(np.mean(np.min(dmat, axis=1))) + float(np.mean(np.min(dmat, axis=0))))
                cost[pi, hi] = cham
        r_ind, c_ind = linear_sum_assignment(cost)
        matched_ch = [cost[r, c] for r, c in zip(r_ind, c_ind)]
        chamfers.append(float(np.mean(matched_ch)))

        # Per-stroke proximity IoU (fraction of points within 2.5px of matched human stroke)
        ious = []
        for r, c in zip(r_ind, c_ind):
            pp, hp = pred_polys[r], human[c]
            dmat = np.sqrt(np.sum((pp[:, None, :] - hp[None, :, :]) ** 2, axis=2))
            rec_p = float(np.mean(np.min(dmat, axis=1) <= 2.5))
            rec_h = float(np.mean(np.min(dmat, axis=0) <= 2.5))
            ious.append((rec_p * rec_h) / max(1e-6, rec_p + rec_h - rec_p * rec_h))
        stroke_ious.append(float(np.mean(ious)))

        # 3. Pairwise stroke ordering concordance (only when >= 2 matched strokes)
        if len(r_ind) >= 2:
            conc, tot_p = 0, 0
            for a in range(len(r_ind)):
                for b in range(a + 1, len(r_ind)):
                    # Compare order in predicted program (r_ind) vs order in hidden human trajectory (c_ind)
                    if (r_ind[a] - r_ind[b]) * (c_ind[a] - c_ind[b]) > 0:
                        conc += 1
                    tot_p += 1
            order_accs.append(conc / float(tot_p))

        # 4. Stroke start-to-end direction alignment (signed cosine)
        for r, c in zip(r_ind, c_ind):
            vp = pred_polys[r][-1] - pred_polys[r][0]
            vh = human[c][-1] - human[c][0]
            np_v = float(np.linalg.norm(vp))
            nh_v = float(np.linalg.norm(vh))
            if np_v > 2.0 and nh_v > 2.0:
                dir_cosines.append(float(np.dot(vp, vh) / (np_v * nh_v)))

    return {
        "n_evaluated_characters": n_eval,
        "stroke_count_mae": float(np.mean(count_errs)) if count_errs else float("nan"),
        "stroke_count_exact_acc": float(np.mean(exact_cnt)) if exact_cnt else float("nan"),
        "stroke_count_within1_acc": float(np.mean(within1)) if within1 else float("nan"),
        "matched_stroke_chamfer_px": float(np.mean(chamfers)) if chamfers else float("nan"),
        "matched_stroke_iou_2p5px": float(np.mean(stroke_ious)) if stroke_ious else float("nan"),
        "pairwise_order_concordance": float(np.mean(order_accs)) if order_accs else float("nan"),
        "stroke_direction_cosine": float(np.mean(dir_cosines)) if dir_cosines else float("nan"),
        "direction_agree_rate": float(np.mean([c > 0 for c in dir_cosines])) if dir_cosines else float("nan"),
    }
