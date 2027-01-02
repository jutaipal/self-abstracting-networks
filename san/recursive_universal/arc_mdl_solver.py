"""
san/recursive_universal/arc_mdl_solver.py
=========================================
SANA v2.5: Recursive Two-Language Pure-MDL Grid-Graph Program Synthesizer for ARC-AGI
(Zero LLM, Zero Neural Network, Zero GPU, Strict Minimal-MDL Selection).

Architecture — Orthogonal Chart-Transfer (□ ⋈ ○):
  1. Gauge Canonicalization (bg <-> 0, global or per-grid modal gauge):
     Makes every Language 1 & Language 2 operator invariant to non-black backgrounds.
  2. Recursive Quotient-Grid Self-Abstraction (True Recursive SANA):
     Detects separator-line lattices, compresses each tile into an R x C macro-grid,
     recursively solves in macro-space, and lifts the solution back to pixel space
     (or outputs the quotient grid / panel algebra directly).
  3. Language 1 — Discrete Object Graph & Relational Physics (□):
     - 4/8-connected mono/multi-color components, canonical D_4 shape hashes,
       Euler/hole counts, symmetry & rectangle predicates.
     - Strict MDL-ordered object-attribute recoloring (1-bit predicates FIRST:
       has_hole, is_rect, is_unique_shape, is_largest, is_modal_color; then rank;
       then LOO-verified area/shape maps).
     - Rigid contact physics: learned constant translation (dr, dc), intact rigid-body
       gravity, obstacle gravity, attract-to-anchor, attract-to-same-color-bar,
       anchor-aligned object superposition, vertical/horizontal alignment to anchor.
     - Panel Boolean, priority-overlay, and anomaly-selector algebra.
  4. Language 2 — Global Symmetry, Bravais Lattice Waves & Scale Charts (○):
     - Full D_4 dihedral group, exact integer up/down-scaling, Kronecker fractals,
       mirror/rotational tiling, axis-line reflection, border extrusion, row/col
       broadcast & empty-line compaction.
     - General Bravais / diagonal wave periodicity: 2D (r%pr, c%pc), diagonal
       (r+c)%p and (r-c)%p, 1D row/col waves, minimal periodic unit extraction,
       and 1D/2D period extension.
  5. Color-Equivariant Local Morphology & Fixed-Point Cellular Physics (□ ⋈ ○):
     - Strict leave-one-pair-out MDL-gated 3x3 binary-neighborhood CA (color-equivariant),
       11 physical Moore morphology rules (1-step & fixed-point), exact 5-cell cross CA,
       and learned marker-to-stamp kernels.
  6. Constant-Shape Summary & Scalar/Histogram Projections + Uncapped Shape-Pruned
     Recolor & Depth-2 Composition.
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .relational_morphism import synthesize_relational_morphism


# =============================================================================
# BASIC GRID & GAUGE UTILITIES
# =============================================================================

def _detect_border_bg(g: np.ndarray) -> int:
    border = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]])
    vals, cnts = np.unique(border, return_counts=True)
    return int(vals[int(np.argmax(cnts))])


def _detect_modal_bg(g: np.ndarray) -> int:
    vals, cnts = np.unique(g, return_counts=True)
    return int(vals[int(np.argmax(cnts))])


def _swap_colors(g: np.ndarray, a: int, b: int) -> np.ndarray:
    if a == b:
        return g.copy()
    out = g.copy()
    ma = g == a
    mb = g == b
    out[ma] = b
    out[mb] = a
    return out


def _crop_bg(g: np.ndarray, bg: Optional[int] = None) -> np.ndarray:
    b = 0 if bg is None else bg
    ys, xs = np.where(g != b)
    if len(ys) == 0:
        return g.copy()
    return g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()


def _dedup_grid(g: np.ndarray) -> np.ndarray:
    """Collapse consecutive duplicate rows & columns (exact quotient compression)."""
    if g.size == 0:
        return g.copy()
    rows = [g[0]]
    for r in range(1, g.shape[0]):
        if not np.array_equal(g[r], rows[-1]):
            rows.append(g[r])
    g1 = np.stack(rows, axis=0)
    cols = [g1[:, 0]]
    for c in range(1, g1.shape[1]):
        if not np.array_equal(g1[:, c], cols[-1]):
            cols.append(g1[:, c])
    return np.stack(cols, axis=1)


def _remove_empty_lines(g: np.ndarray) -> np.ndarray:
    """Remove all all-zero rows and columns while preserving order."""
    nz_r = [r for r in range(g.shape[0]) if np.any(g[r, :] != 0)]
    nz_c = [c for c in range(g.shape[1]) if np.any(g[:, c] != 0)]
    if not nz_r or not nz_c:
        return g.copy()
    return g[np.ix_(nz_r, nz_c)].copy()


def _collapse_stripes(g: np.ndarray, axis: str) -> np.ndarray:
    """Collapse a grid of horizontal or vertical colored stripes into a 1D color vector."""
    if axis == "h":
        # Rows are constant -> vertical 1D column of unique consecutive row colors
        seq = []
        for r in range(g.shape[0]):
            nz = [int(v) for v in g[r, :] if v != 0]
            if not nz:
                continue
            mc = Counter(nz).most_common(1)[0][0]
            if not seq or seq[-1] != mc:
                seq.append(mc)
        return np.array([[c] for c in seq], dtype=int) if seq else g.copy()
    else:
        seq = []
        for c in range(g.shape[1]):
            nz = [int(v) for v in g[:, c] if v != 0]
            if not nz:
                continue
            mc = Counter(nz).most_common(1)[0][0]
            if not seq or seq[-1] != mc:
                seq.append(mc)
        return np.array([seq], dtype=int) if seq else g.copy()


def _broadcast_lines(g: np.ndarray, axis: str) -> np.ndarray:
    """Fill each row (or col) that contains a unique non-zero color entirely with that color."""
    H, W = g.shape
    out = g.copy()
    if axis == "row":
        for r in range(H):
            nz = {int(v) for v in g[r, :] if v != 0}
            if len(nz) == 1:
                out[r, :] = next(iter(nz))
    else:
        for c in range(W):
            nz = {int(v) for v in g[:, c] if v != 0}
            if len(nz) == 1:
                out[:, c] = next(iter(nz))
    return out


def _pad_extend_border(g: np.ndarray, corners: bool = False) -> np.ndarray:
    """Pad grid by 1 pixel on all 4 sides, extruding each edge pixel outward."""
    H, W = g.shape
    if H + 2 > 35 or W + 2 > 35:
        return g.copy()
    out = np.zeros((H + 2, W + 2), dtype=int)
    out[1:-1, 1:-1] = g
    out[0, 1:-1] = g[0, :]
    out[-1, 1:-1] = g[-1, :]
    out[1:-1, 0] = g[:, 0]
    out[1:-1, -1] = g[:, -1]
    if corners:
        out[0, 0] = g[0, 0]
        out[0, -1] = g[0, -1]
        out[-1, 0] = g[-1, 0]
        out[-1, -1] = g[-1, -1]
    return out


# =============================================================================
# LANGUAGE 1: DISCRETE OBJECT GRAPH, TOPOLOGY & RELATIONAL PHYSICS (□)
# =============================================================================

def _components(
    g: np.ndarray, bg: int = 0, diag: bool = False, multicolor: bool = False
) -> List[Tuple[int, List[Tuple[int, int]]]]:
    H, W = g.shape
    vis = np.zeros((H, W), dtype=bool)
    dirs = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if not diag
        else ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    )
    comps: List[Tuple[int, List[Tuple[int, int]]]] = []
    for r in range(H):
        for c in range(W):
            if vis[r, c] or g[r, c] == bg:
                continue
            col = int(g[r, c])
            stack = [(r, c)]
            vis[r, c] = True
            pts: List[Tuple[int, int]] = []
            while stack:
                cr, cc = stack.pop()
                pts.append((cr, cc))
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc]:
                        if (multicolor and g[nr, nc] != bg) or (not multicolor and g[nr, nc] == col):
                            vis[nr, nc] = True
                            stack.append((nr, nc))
            comps.append((col, pts))
    return comps


def _extract_patch(g: np.ndarray, pts: List[Tuple[int, int]], bg: int = 0) -> np.ndarray:
    rs = [p[0] for p in pts]
    cs = [p[1] for p in pts]
    r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
    out = np.full((r1 - r0 + 1, c1 - c0 + 1), bg, dtype=int)
    for r, c in pts:
        out[r - r0, c - c0] = int(g[r, c])
    return out


def _canon_shape_sig(
    g: np.ndarray, pts: List[Tuple[int, int]], color_blind: bool = True, d4_inv: bool = False
) -> bytes:
    p = _extract_patch(g, pts, 0)
    p = (p != 0).astype(np.int8) if color_blind else p.astype(np.int8)
    if not d4_inv:
        return p.shape.__repr__().encode() + p.tobytes()
    forms = []
    for k in range(4):
        r = np.rot90(p, k)
        forms.append(r.shape.__repr__().encode() + r.tobytes())
        rf = np.fliplr(r)
        forms.append(rf.shape.__repr__().encode() + rf.tobytes())
    return min(forms)


def _count_holes_patch(p: np.ndarray) -> int:
    H, W = p.shape
    if H < 3 or W < 3:
        return 0
    pad = np.zeros((H + 2, W + 2), dtype=bool)
    pad[1:-1, 1:-1] = p != 0
    vis = np.zeros_like(pad)
    stack = [(0, 0)]
    vis[0, 0] = True
    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H + 2 and 0 <= nc < W + 2 and not vis[nr, nc] and not pad[nr, nc]:
                vis[nr, nc] = True
                stack.append((nr, nc))
    holes = 0
    for r in range(1, H + 1):
        for c in range(1, W + 1):
            if not pad[r, c] and not vis[r, c]:
                holes += 1
                st = [(r, c)]
                vis[r, c] = True
                while st:
                    cr, cc = st.pop()
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H + 2 and 0 <= nc < W + 2 and not vis[nr, nc] and not pad[nr, nc]:
                            vis[nr, nc] = True
                            st.append((nr, nc))
    return holes


def _select_object(g: np.ndarray, mode: str, diag: bool = False, multicolor: bool = False) -> np.ndarray:
    comps = _components(g, bg=0, diag=diag, multicolor=multicolor)
    if not comps:
        return g.copy()
    if mode == "largest":
        _, pts = max(comps, key=lambda x: len(x[1]))
    elif mode == "smallest":
        _, pts = min(comps, key=lambda x: len(x[1]))
    elif mode == "largest_bbox":
        def bba(x):
            rs = [p[0] for p in x[1]]
            cs = [p[1] for p in x[1]]
            return (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1)
        _, pts = max(comps, key=bba)
    elif mode == "unique_color":
        cnts = Counter(c for c, _ in comps)
        uniqs = [x for x in comps if cnts[x[0]] == 1]
        if not uniqs:
            return g.copy()
        _, pts = uniqs[0]
    elif mode == "unique_shape":
        sigs = [_canon_shape_sig(g, pts, color_blind=True, d4_inv=False) for _, pts in comps]
        cnts = Counter(sigs)
        uniqs = [comps[i] for i, s in enumerate(sigs) if cnts[s] == 1]
        if not uniqs:
            return g.copy()
        _, pts = uniqs[0]
    elif mode == "unique_shape_d4":
        sigs = [_canon_shape_sig(g, pts, color_blind=True, d4_inv=True) for _, pts in comps]
        cnts = Counter(sigs)
        uniqs = [comps[i] for i, s in enumerate(sigs) if cnts[s] == 1]
        if not uniqs:
            return g.copy()
        _, pts = uniqs[0]
    elif mode == "most_frequent_shape":
        sigs = [_canon_shape_sig(g, pts, color_blind=False, d4_inv=False) for _, pts in comps]
        top_sig = Counter(sigs).most_common(1)[0][0]
        _, pts = comps[sigs.index(top_sig)]
    elif mode == "unique_colored_shape":
        sigs = [_canon_shape_sig(g, pts, color_blind=False, d4_inv=False) for _, pts in comps]
        cnts = Counter(sigs)
        uniqs = [comps[i] for i, s in enumerate(sigs) if cnts[s] == 1]
        if not uniqs:
            return g.copy()
        _, pts = uniqs[0]
    elif mode == "most_colors":
        _, pts = max(comps, key=lambda x: len({int(g[r, c]) for r, c in x[1]}))
    elif mode == "most_holes":
        _, pts = max(comps, key=lambda x: _count_holes_patch(_extract_patch(g, x[1], 0)))
    elif mode == "is_sym":
        cands = []
        for c, pts in comps:
            p = _extract_patch(g, pts, 0)
            if np.array_equal(p, np.fliplr(p)) and np.array_equal(p, np.flipud(p)):
                cands.append((c, pts))
        if not cands:
            return g.copy()
        _, pts = max(cands, key=lambda x: len(x[1]))
    else:
        return g.copy()
    return _extract_patch(g, pts, bg=0)


def _filter_objects_in_place(g: np.ndarray, mode: str, diag: bool = False, multicolor: bool = False) -> np.ndarray:
    comps = _components(g, bg=0, diag=diag, multicolor=multicolor)
    if not comps:
        return g.copy()
    out = np.zeros_like(g)
    if mode == "keep_largest":
        keep = [max(comps, key=lambda x: len(x[1]))[1]]
    elif mode == "keep_smallest":
        keep = [min(comps, key=lambda x: len(x[1]))[1]]
    elif mode == "remove_largest":
        m = max(len(x[1]) for x in comps)
        keep = [pts for _, pts in comps if len(pts) < m]
    elif mode == "remove_dots":
        keep = [pts for _, pts in comps if len(pts) > 1]
    elif mode == "keep_dots":
        keep = [pts for _, pts in comps if len(pts) == 1]
    elif mode == "remove_small2":
        keep = [pts for _, pts in comps if len(pts) > 2]
    elif mode == "keep_unique_shape":
        sigs = [_canon_shape_sig(g, pts, color_blind=True, d4_inv=True) for _, pts in comps]
        cnts = Counter(sigs)
        keep = [comps[i][1] for i, s in enumerate(sigs) if cnts[s] == 1]
    elif mode == "keep_with_holes":
        keep = [pts for _, pts in comps if _count_holes_patch(_extract_patch(g, pts, 0)) > 0]
    elif mode == "keep_no_holes":
        keep = [pts for _, pts in comps if _count_holes_patch(_extract_patch(g, pts, 0)) == 0]
    elif mode == "keep_rect":
        keep = []
        for _, pts in comps:
            rs = [p[0] for p in pts]
            cs = [p[1] for p in pts]
            if len(pts) == (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1):
                keep.append(pts)
    elif mode == "keep_sym_hv":
        keep = []
        for _, pts in comps:
            p = _extract_patch(g, pts, 0)
            if np.array_equal(p, np.fliplr(p)) and np.array_equal(p, np.flipud(p)):
                keep.append(pts)
    else:
        return g.copy()
    for pts in keep:
        for r, c in pts:
            out[r, c] = g[r, c]
    return out


def _recolor_non_modal_fg(g: np.ndarray, target_col: int) -> np.ndarray:
    """Keep the most-frequent foreground color unchanged; recolor all other foreground pixels to `target_col`."""
    nz = g[g != 0]
    if len(nz) == 0:
        return g.copy()
    top_c = Counter(int(v) for v in nz).most_common(1)[0][0]
    return np.where((g != 0) & (g != top_c), target_col, g)


def _swap_two_nz_colors(g: np.ndarray) -> np.ndarray:
    """Color-equivariant involution: when a grid has exactly 2 non-zero colors, swap them."""
    cols = sorted({int(v) for v in np.unique(g) if v != 0})
    if len(cols) != 2:
        return g.copy()
    return _swap_colors(g, cols[0], cols[1])


def _recolor_fg_to_dot_key(g: np.ndarray, erase_dot: bool = True) -> np.ndarray:
    """
    Color-key physics (e.g. aabf363d): if there is a unique single-pixel (or smallest)
    accent color and a main foreground object, paint the main object with the key dot's color!
    """
    nz = g[g != 0]
    if len(nz) < 2:
        return g.copy()
    cnts = Counter(int(v) for v in nz).most_common()
    if len(cnts) != 2:
        return g.copy()
    main_c, main_n = cnts[0]
    key_c, key_n = cnts[1]
    if key_n >= main_n:
        return g.copy()
    out = np.where(g == main_c, key_c, g)
    if erase_dot:
        out = np.where(g == key_c, 0, out)
    return out


def _shoot_directional_pair_rays(g: np.ndarray, mode: str = "orth_or_diag") -> np.ndarray:
    """
    2-pixel vector seed physics: if a pixel of minority color `B` is adjacent to a pixel
    of `A` (forming a 2-pixel directional pointer A -> B), shoot a ray in direction (B - A).
    """
    H, W = g.shape
    comps = _components(g, bg=0, diag=True, multicolor=True)
    if not comps:
        return g.copy()
    out = g.copy()
    changed = False
    for _, pts in comps:
        if len(pts) != 2:
            continue
        (r1, c1), (r2, c2) = pts[0], pts[1]
        v1, v2 = int(g[r1, c1]), int(g[r2, c2])
        if v1 == v2:
            continue
        dr, dc = r2 - r1, c2 - c1
        if mode == "orth" and dr != 0 and dc != 0:
            continue
        # Shoot from both ends? Use minority/higher color as tip or shoot from v2 away from v1
        # Canonicalize: smaller color = tail, larger = head (we try both directions via caller!)
        if mode == "tail_min":
            if v1 > v2:
                r1, c1, v1, r2, c2, v2 = r2, c2, v2, r1, c1, v1
                dr, dc = r2 - r1, c2 - c1
        elif mode == "tail_max":
            if v1 < v2:
                r1, c1, v1, r2, c2, v2 = r2, c2, v2, r1, c1, v1
                dr, dc = r2 - r1, c2 - c1
        nr, nc = r2 + dr, c2 + dc
        while 0 <= nr < H and 0 <= nc < W:
            if out[nr, nc] != 0:
                break
            out[nr, nc] = v2
            changed = True
            nr += dr
            nc += dc
    return out if changed else g.copy()


def _fill_holes(g: np.ndarray, fill_color: int, use_border_color: bool = False) -> np.ndarray:
    H, W = g.shape
    vis = np.zeros((H, W), dtype=bool)
    stack = []
    for r in range(H):
        for c in (0, W - 1):
            if g[r, c] == 0 and not vis[r, c]:
                vis[r, c] = True
                stack.append((r, c))
    for c in range(W):
        for r in (0, H - 1):
            if g[r, c] == 0 and not vis[r, c]:
                vis[r, c] = True
                stack.append((r, c))
    while stack:
        cr, cc = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc] and g[nr, nc] == 0:
                vis[nr, nc] = True
                stack.append((nr, nc))
    out = g.copy()
    if not use_border_color:
        out[(g == 0) & (~vis)] = fill_color
    else:
        hole_mask = (g == 0) & (~vis)
        hvis = np.zeros((H, W), dtype=bool)
        for r in range(H):
            for c in range(W):
                if not hole_mask[r, c] or hvis[r, c]:
                    continue
                st = [(r, c)]
                hvis[r, c] = True
                pts, bcols = [], []
                while st:
                    cr, cc = st.pop()
                    pts.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W:
                            if hole_mask[nr, nc] and not hvis[nr, nc]:
                                hvis[nr, nc] = True
                                st.append((nr, nc))
                            elif g[nr, nc] != 0:
                                bcols.append(int(g[nr, nc]))
                fc = Counter(bcols).most_common(1)[0][0] if bcols else fill_color
                for pr, pc in pts:
                    out[pr, pc] = fc
    return out


def _hollow_interior(g: np.ndarray, interior_color: int = 0, diag: bool = False) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    dirs = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if not diag
        else ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    )
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            v = g[r, c]
            if v != 0 and all(g[r + dr, c + dc] == v for dr, dc in dirs):
                out[r, c] = interior_color
    return out


def _outline(g: np.ndarray, halo_color: int, diag: bool = False) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    dirs = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if not diag
        else ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    )
    for r in range(H):
        for c in range(W):
            if g[r, c] == 0:
                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and g[nr, nc] != 0:
                        out[r, c] = halo_color
                        break
    return out


def _connect_aligned(
    g: np.ndarray, line_color: Optional[int] = None, allow_diag: bool = False, any_color: bool = False
) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    for r in range(H):
        if any_color:
            cols = [c for c in range(W) if g[r, c] != 0]
            if len(cols) >= 2:
                for a, b in zip(cols, cols[1:]):
                    if b - a > 1:
                        lc = int(g[r, a]) if line_color is None else line_color
                        out[r, a + 1 : b] = lc
        else:
            by_c: Dict[int, List[int]] = {}
            for c in range(W):
                v = int(g[r, c])
                if v != 0:
                    by_c.setdefault(v, []).append(c)
            for v, cols in by_c.items():
                if len(cols) >= 2:
                    lc = v if line_color is None else line_color
                    for a, b in zip(cols, cols[1:]):
                        if b - a > 1 and np.all(g[r, a + 1 : b] == 0):
                            out[r, a + 1 : b] = lc
    for c in range(W):
        if any_color:
            rows = [r for r in range(H) if g[r, c] != 0]
            if len(rows) >= 2:
                for a, b in zip(rows, rows[1:]):
                    if b - a > 1:
                        lc = int(g[a, c]) if line_color is None else line_color
                        out[a + 1 : b, c] = lc
        else:
            by_r: Dict[int, List[int]] = {}
            for r in range(H):
                v = int(g[r, c])
                if v != 0:
                    by_r.setdefault(v, []).append(r)
            for v, rows in by_r.items():
                if len(rows) >= 2:
                    lc = v if line_color is None else line_color
                    for a, b in zip(rows, rows[1:]):
                        if b - a > 1 and np.all(g[a + 1 : b, c] == 0):
                            out[a + 1 : b, c] = lc
    if allow_diag:
        pts_by_c: Dict[int, List[Tuple[int, int]]] = {}
        for r in range(H):
            for c in range(W):
                v = int(g[r, c])
                if v != 0:
                    pts_by_c.setdefault(v, []).append((r, c))
        for v, pts in pts_by_c.items():
            if len(pts) > 30:
                continue
            lc = v if line_color is None else line_color
            for i in range(len(pts)):
                r1, c1 = pts[i]
                for j in range(i + 1, len(pts)):
                    r2, c2 = pts[j]
                    dr, dc = r2 - r1, c2 - c1
                    if abs(dr) == abs(dc) and abs(dr) > 1:
                        sr = 1 if dr > 0 else -1
                        sc = 1 if dc > 0 else -1
                        ok = True
                        for k in range(1, abs(dr)):
                            if g[r1 + k * sr, c1 + k * sc] != 0:
                                ok = False
                                break
                        if ok:
                            for k in range(1, abs(dr)):
                                out[r1 + k * sr, c1 + k * sc] = lc
    return out


def _bbox_fill_per_color(g: np.ndarray, hollow: bool = False, override_col: Optional[int] = None) -> np.ndarray:
    out = g.copy()
    for c in range(1, 10):
        ys, xs = np.where(g == c)
        if len(ys) < 2:
            continue
        r0, r1, c0, c1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        fc = c if override_col is None else override_col
        if not hollow:
            sub = out[r0 : r1 + 1, c0 : c1 + 1]
            sub[sub == 0] = fc
        else:
            for col in range(c0, c1 + 1):
                if out[r0, col] == 0: out[r0, col] = fc
                if out[r1, col] == 0: out[r1, col] = fc
            for row in range(r0, r1 + 1):
                if out[row, c0] == 0: out[row, c0] = fc
                if out[row, c1] == 0: out[row, c1] = fc
    return out


def _extract_enclosed_box(g: np.ndarray, include_border: bool = False) -> np.ndarray:
    for c in range(1, 10):
        ys, xs = np.where(g == c)
        if len(ys) < 8:
            continue
        r0, r1, c0, c1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        if r1 - r0 >= 2 and c1 - c0 >= 2:
            if (
                np.all(g[r0, c0 : c1 + 1] == c)
                and np.all(g[r1, c0 : c1 + 1] == c)
                and np.all(g[r0 : r1 + 1, c0] == c)
                and np.all(g[r0 : r1 + 1, c1] == c)
            ):
                return g[r0 : r1 + 1, c0 : c1 + 1].copy() if include_border else g[r0 + 1 : r1, c0 + 1 : c1].copy()
    for c in range(1, 10):
        ys, xs = np.where(g == c)
        if len(ys) == 4:
            r0, r1, c0, c1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            if r1 - r0 >= 2 and c1 - c0 >= 2:
                corners = {(r0, c0), (r0, c1), (r1, c0), (r1, c1)}
                if set(zip(ys.tolist(), xs.tolist())) == corners:
                    return g[r0 : r1 + 1, c0 : c1 + 1].copy() if include_border else g[r0 + 1 : r1, c0 + 1 : c1].copy()
    return g.copy()


def _keep_or_crop_color(g: np.ndarray, mode: str) -> np.ndarray:
    nz = g[g != 0]
    if len(nz) == 0:
        return g.copy()
    cnts = Counter(int(v) for v in nz)
    if mode == "most_common_keep":
        c = cnts.most_common(1)[0][0]
        return np.where(g == c, g, 0)
    if mode == "most_common_crop":
        c = cnts.most_common(1)[0][0]
        ys, xs = np.where(g == c)
        return g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()
    if mode == "least_common_keep":
        c = cnts.most_common()[-1][0]
        return np.where(g == c, g, 0)
    if mode == "least_common_crop":
        c = cnts.most_common()[-1][0]
        ys, xs = np.where(g == c)
        return g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()
    if mode == "remove_most_common":
        c = cnts.most_common(1)[0][0]
        return np.where(g == c, 0, g)
    if mode == "remove_least_common":
        c = cnts.most_common()[-1][0]
        return np.where(g == c, 0, g)
    return g.copy()


def _draw_cross_or_rays(g: np.ndarray, src_col: int, dst_col: int, mode: str) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    ys, xs = np.where(g == src_col)
    if len(ys) == 0 or len(ys) > 16:
        return out
    for r, c in zip(ys, xs):
        ri, ci = int(r), int(c)
        if mode in ("cross", "row"):
            out[ri, :] = np.where(out[ri, :] == 0, dst_col, out[ri, :])
        if mode in ("cross", "col"):
            out[:, ci] = np.where(out[:, ci] == 0, dst_col, out[:, ci])
        if mode in ("diag", "star8"):
            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                nr, nc = ri + dr, ci + dc
                while 0 <= nr < H and 0 <= nc < W:
                    if out[nr, nc] == 0:
                        out[nr, nc] = dst_col
                    nr += dr
                    nc += dc
            if mode == "star8":
                out[ri, :] = np.where(out[ri, :] == 0, dst_col, out[ri, :])
                out[:, ci] = np.where(out[:, ci] == 0, dst_col, out[:, ci])
    return out


# =============================================================================
# ENGINE 2: SEPARATOR LATTICE, PANEL ALGEBRA & RECURSIVE QUOTIENT ABSTRACTION
# =============================================================================

def _extract_separator_grid_by_color(
    g: np.ndarray, c_sep: int, require_equal_shape: bool = True
) -> Optional[Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[List[np.ndarray]]]]:
    H, W = g.shape
    h_seps = [r for r in range(H) if np.all(g[r, :] == c_sep)]
    v_seps = [c for c in range(W) if np.all(g[:, c] == c_sep)]
    if not h_seps and not v_seps:
        return None
    r_bounds = [-1] + h_seps + [H]
    c_bounds = [-1] + v_seps + [W]
    r_segs = [(a + 1, b) for a, b in zip(r_bounds, r_bounds[1:]) if b > a + 1]
    c_segs = [(a + 1, b) for a, b in zip(c_bounds, c_bounds[1:]) if b > a + 1]
    if len(r_segs) * len(c_segs) < 2:
        return None
    grid_panels = [[g[r0:r1, c0:c1].copy() for c0, c1 in c_segs] for r0, r1 in r_segs]
    if require_equal_shape:
        sh0 = grid_panels[0][0].shape
        if not all(p.shape == sh0 for row in grid_panels for p in row):
            return None
    return r_segs, c_segs, grid_panels


def _select_var_panel(g: np.ndarray, c_sep: int, mode: str) -> np.ndarray:
    """Select one sub-panel from a separator-divided grid (works even with unequal panel shapes!)."""
    res = _extract_separator_grid_by_color(g, c_sep, require_equal_shape=False)
    if res is None:
        return g.copy()
    panels = [p for row in res[2] for p in row]
    if not panels:
        return g.copy()
    if mode == "most_colors":
        return max(panels, key=lambda p: len(set(int(v) for v in p.ravel()))).copy()
    if mode == "least_colors":
        return min(panels, key=lambda p: len(set(int(v) for v in p.ravel()))).copy()
    if mode == "most_nz":
        return max(panels, key=lambda p: int(np.sum(p != 0))).copy()
    if mode == "unique_color_set":
        sigs = [frozenset(int(v) for v in p.ravel()) for p in panels]
        cnts = Counter(sigs)
        uniqs = [panels[i] for i, s in enumerate(sigs) if cnts[s] == 1]
        return uniqs[0].copy() if uniqs else panels[0].copy()
    return g.copy()


def _extract_panels_general(g: np.ndarray, split_spec: Tuple) -> Optional[List[np.ndarray]]:
    kind = split_spec[0]
    H, W = g.shape
    if kind == "sep_color":
        res = _extract_separator_grid_by_color(g, split_spec[1], require_equal_shape=True)
        return None if res is None else [p for row in res[2] for p in row]
    if kind == "mid_h":
        return [g[:, : W // 2].copy(), g[:, W // 2 + 1 :].copy()] if (W % 2 == 1 and W >= 3) else None
    if kind == "mid_v":
        return [g[: H // 2, :].copy(), g[H // 2 + 1 :, :].copy()] if (H % 2 == 1 and H >= 3) else None
    if kind == "half_h":
        return [g[:, : W // 2].copy(), g[:, W // 2 :].copy()] if (W % 2 == 0 and W >= 2) else None
    if kind == "half_v":
        return [g[: H // 2, :].copy(), g[H // 2 :, :].copy()] if (H % 2 == 0 and H >= 2) else None
    if kind == "quad":
        if H % 2 == 0 and W % 2 == 0 and H >= 2 and W >= 2:
            mh, mw = H // 2, W // 2
            return [g[:mh, :mw].copy(), g[:mh, mw:].copy(), g[mh:, :mw].copy(), g[mh:, mw:].copy()]
        return None
    return None


def _reduce_panel_list(panels: List[np.ndarray], op: str, color: int = 1, order: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    if order is not None:
        panels = [panels[i] for i in order if i < len(panels)]
    if op == "unique_panel":
        sigs = [p.tobytes() for p in panels]
        cnts = Counter(sigs)
        uniqs = [panels[i] for i, s in enumerate(sigs) if cnts[s] == 1]
        return uniqs[0].copy() if uniqs else panels[0].copy()
    if op == "majority_panel":
        stack = np.stack(panels, axis=0)
        H, W = panels[0].shape
        out = np.zeros((H, W), dtype=int)
        for r in range(H):
            for c in range(W):
                out[r, c] = Counter(int(v) for v in stack[:, r, c]).most_common(1)[0][0]
        return out
    if op == "overlay":
        out = panels[0].copy()
        for p in panels[1:]:
            out = np.where(out == 0, p, out)
        return out
    masks = [p != 0 for p in panels]
    if op == "and":
        m = np.logical_and.reduce(masks)
    elif op == "or":
        m = np.logical_or.reduce(masks)
    elif op == "xor":
        m = np.logical_xor.reduce(masks)
    elif op == "nor":
        m = ~np.logical_or.reduce(masks)
    elif op == "nand":
        m = ~np.logical_and.reduce(masks)
    elif op == "diff01" and len(masks) == 2:
        m = masks[0] & (~masks[1])
    elif op == "diff10" and len(masks) == 2:
        m = masks[1] & (~masks[0])
    elif op == "exact_one":
        m = np.sum(np.stack(masks, axis=0), axis=0) == 1
    elif op == "eq_color" and len(panels) == 2:
        return np.where((panels[0] == panels[1]) & (panels[0] != 0), panels[0], 0)
    elif op == "and_keep0" and len(panels) >= 2:
        m = np.logical_and.reduce(masks)
        return np.where(m, panels[0], 0)
    else:
        return panels[0].copy()
    return np.where(m, color, 0)


def _grid_quotient_color(g: np.ndarray, c_sep: int, mode: str = "nz_mode") -> Optional[np.ndarray]:
    res = _extract_separator_grid_by_color(g, c_sep, require_equal_shape=False)
    if res is None:
        return None
    _, _, grid_panels = res
    R, C = len(grid_panels), len(grid_panels[0])
    Q = np.zeros((R, C), dtype=int)
    for r in range(R):
        for c in range(C):
            blk = grid_panels[r][c]
            if mode == "nz_mode":
                nz = [int(v) for v in blk.ravel() if v != 0]
                Q[r, c] = Counter(nz).most_common(1)[0][0] if nz else 0
            elif mode == "mode":
                Q[r, c] = Counter(int(v) for v in blk.ravel()).most_common(1)[0][0]
            elif mode == "has_nz":
                Q[r, c] = 1 if np.any(blk != 0) else 0
    return Q


def _lift_quotient_to_grid(g: np.ndarray, c_sep: int, Q_out: np.ndarray) -> np.ndarray:
    res = _extract_separator_grid_by_color(g, c_sep, require_equal_shape=False)
    if res is None:
        return g.copy()
    r_segs, c_segs, _ = res
    if Q_out.shape != (len(r_segs), len(c_segs)):
        return g.copy()
    out = g.copy()
    for ri, (r0, r1) in enumerate(r_segs):
        for ci, (c0, c1) in enumerate(c_segs):
            out[r0:r1, c0:c1] = int(Q_out[ri, ci])
    return out


# =============================================================================
# ENGINE 3: LANGUAGE 2 SYMMETRY GROUP, BRAVAIS LATTICE & PERIOD PHYSICS (○)
# =============================================================================

def _apply_d4(g: np.ndarray, k: int) -> np.ndarray:
    if k == 0: return g.copy()
    if k == 1: return np.rot90(g, 1)
    if k == 2: return np.rot90(g, 2)
    if k == 3: return np.rot90(g, 3)
    if k == 4: return np.fliplr(g)
    if k == 5: return np.flipud(g)
    if k == 6: return g.T.copy()
    return np.rot90(g, 2).T.copy()


def _upscale(g: np.ndarray, kr: int, kc: int) -> np.ndarray:
    if g.shape[0] * kr > 35 or g.shape[1] * kc > 35:
        return g.copy()
    return np.repeat(np.repeat(g, kr, axis=0), kc, axis=1)


def _downscale(g: np.ndarray, br: int, bc: int, mode: str) -> np.ndarray:
    H, W = g.shape
    if br <= 0 or bc <= 0 or H % br != 0 or W % bc != 0:
        return g.copy()
    nh, nw = H // br, W // bc
    out = np.zeros((nh, nw), dtype=int)
    for r in range(nh):
        for c in range(nw):
            blk = g[r * br : (r + 1) * br, c * bc : (c + 1) * bc]
            if mode == "sample":
                out[r, c] = int(blk[0, 0])
            elif mode == "mode":
                out[r, c] = Counter(int(v) for v in blk.ravel()).most_common(1)[0][0]
            elif mode == "nz_mode":
                nz = [int(v) for v in blk.ravel() if v != 0]
                out[r, c] = Counter(nz).most_common(1)[0][0] if nz else 0
            elif mode == "any_nz":
                out[r, c] = 1 if np.any(blk != 0) else 0
    return out


def _kronecker(g: np.ndarray, invert: bool = False, by_color: bool = False) -> np.ndarray:
    H, W = g.shape
    if H * H > 30 or W * W > 30:
        return g.copy()
    out = np.zeros((H * H, W * W), dtype=int)
    for r in range(H):
        for c in range(W):
            cond = (g[r, c] == 0) if invert else (g[r, c] != 0)
            if cond:
                if by_color:
                    out[r * H : (r + 1) * H, c * W : (c + 1) * W] = np.where(g != 0, g[r, c], 0)
                else:
                    out[r * H : (r + 1) * H, c * W : (c + 1) * W] = g
    return out


def _tile_mirror(g: np.ndarray, mode: str) -> np.ndarray:
    H, W = g.shape
    if H > 20 or W > 20:
        return g.copy()
    if mode == "h_mirror": return np.hstack([g, np.fliplr(g)])
    if mode == "v_mirror": return np.vstack([g, np.flipud(g)])
    if mode == "h_mirror_l": return np.hstack([np.fliplr(g), g])
    if mode == "v_mirror_t": return np.vstack([np.flipud(g), g])
    if mode == "quad_mirror":
        top = np.hstack([g, np.fliplr(g)])
        return np.vstack([top, np.flipud(top)])
    if mode == "quad_mirror_tl":
        top = np.hstack([np.fliplr(g), g])
        return np.vstack([np.flipud(top), top])
    if mode == "quad_rot":
        return np.block([[g, np.rot90(g, 3)], [np.rot90(g, 1), np.rot90(g, 2)]])
    if mode == "h_tile2": return np.hstack([g, g])
    if mode == "v_tile2": return np.vstack([g, g])
    if mode == "quad_tile": return np.block([[g, g], [g, g]])
    return g.copy()


def _tile_ratio(g: np.ndarray, kr: int, kc: int, alt_mirror: bool = False) -> np.ndarray:
    H, W = g.shape
    if H * kr > 35 or W * kc > 35:
        return g.copy()
    if not alt_mirror:
        return np.tile(g, (kr, kc))
    rows = []
    for r in range(kr):
        row_blks = []
        for c in range(kc):
            blk = g
            if r % 2 == 1:
                blk = np.flipud(blk)
            if c % 2 == 1:
                blk = np.fliplr(blk)
            row_blks.append(blk)
        rows.append(np.hstack(row_blks))
    return np.vstack(rows)


def _extract_subregion(g: np.ndarray, region: str) -> np.ndarray:
    H, W = g.shape
    if region == "top_half" and H >= 2: return g[: H // 2, :].copy()
    if region == "bottom_half" and H >= 2: return g[H - H // 2 :, :].copy()
    if region == "left_half" and W >= 2: return g[:, : W // 2].copy()
    if region == "right_half" and W >= 2: return g[:, W - W // 2 :].copy()
    if region == "quad_tl" and H >= 2 and W >= 2: return g[: H // 2, : W // 2].copy()
    if region == "quad_tr" and H >= 2 and W >= 2: return g[: H // 2, W - W // 2 :].copy()
    if region == "quad_bl" and H >= 2 and W >= 2: return g[H - H // 2 :, : W // 2].copy()
    if region == "quad_br" and H >= 2 and W >= 2: return g[H - H // 2 :, W - W // 2 :].copy()
    return g.copy()


# =============================================================================
# DISCRETE TOPOLOGICAL ONION PEELER & TEMPLATE MATCH-AND-STAMP (□ ⋈ ○)
# =============================================================================

def _topological_peel_depth(g: np.ndarray, diag: bool = False) -> np.ndarray:
    """
    Iterative Discrete Topological Peeler:
    Assigns every foreground cell its exact peeling layer depth `1, 2, 3, ...`
    (distance to nearest background/border cell under 4- or 8-connectivity).
    Layer 1 = outer boundary shell; Layer 2 = 2nd onion shell; etc.
    """
    H, W = g.shape
    fg = g != 0
    depth = np.zeros((H, W), dtype=int)
    cur = fg.copy()
    layer = 1
    while np.any(cur):
        # A cell in `cur` is peeled at this layer if any neighbor is NOT in `cur` (or it sits on grid border)
        p = np.pad(cur, 1, mode="constant", constant_values=False)
        if not diag:
            interior = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        else:
            interior = (
                p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
                & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:]
            )
        shell = cur & (~interior)
        if not np.any(shell):
            depth[cur] = layer
            break
        depth[shell] = layer
        cur = cur & (~shell)
        layer += 1
        if layer > max(H, W):
            break
    return depth


def _peel_strip_or_shell(g: np.ndarray, mode: str, diag: bool = False, shell_col: Optional[int] = None) -> np.ndarray:
    dmap = _topological_peel_depth(g, diag=diag)
    if mode == "strip_outer1":
        return np.where(dmap > 1, g, 0)
    if mode == "keep_outer1":
        return np.where(dmap == 1, g if shell_col is None else shell_col, 0)
    if mode == "recolor_interior":
        return np.where(dmap > 1, shell_col if shell_col is not None else 0, g)
    if mode == "recolor_outer1":
        return np.where(dmap == 1, shell_col if shell_col is not None else 0, g)
    return g.copy()


def _fit_peel_depth_recolor(
    pairs: List[Tuple[np.ndarray, np.ndarray]], diag: bool = False, grid_border: bool = False
) -> Optional[Dict[int, int]]:
    """
    Learn a strict topological-layer -> color map across >=2 training pairs!
    Either object onion peeling (`grid_border=False`) or concentric grid-frame peeling (`grid_border=True`).
    """
    if len(pairs) < 2 or not all(i.shape == o.shape for i, o in pairs):
        return None
    lmap: Dict[int, int] = {}
    for inp, out in pairs:
        H, W = inp.shape
        if grid_border:
            rr = np.minimum(np.arange(H), H - 1 - np.arange(H))[:, None]
            cc = np.minimum(np.arange(W), W - 1 - np.arange(W))[None, :]
            dmap = np.minimum(rr, cc)
            mask = np.ones((H, W), dtype=bool)
        else:
            if not np.array_equal(inp != 0, out != 0):
                return None
            dmap = _topological_peel_depth(inp, diag=diag)
            mask = inp != 0
        for r in range(H):
            for c in range(W):
                if not mask[r, c]:
                    continue
                lv = int(dmap[r, c])
                ov = int(out[r, c])
                if lv in lmap and lmap[lv] != ov:
                    return None
                lmap[lv] = ov
    if len(lmap) < 2 or len(set(lmap.values())) < 2:
        return None
    return lmap


def _apply_peel_depth_recolor(g: np.ndarray, lmap: Dict[int, int], diag: bool = False, grid_border: bool = False) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    if grid_border:
        rr = np.minimum(np.arange(H), H - 1 - np.arange(H))[:, None]
        cc = np.minimum(np.arange(W), W - 1 - np.arange(W))[None, :]
        dmap = np.minimum(rr, cc)
        for lv, col in lmap.items():
            out[dmap == lv] = col
        return out
    dmap = _topological_peel_depth(g, diag=diag)
    for lv, col in lmap.items():
        out[(g != 0) & (dmap == lv)] = col
    return out


def _template_stamp_multicolor(g: np.ndarray, d4_inv: bool = True) -> np.ndarray:
    """
    Find a unique multicolor 'key/template' component `T` on the grid, then locate every
    other monochrome component whose shape matches `T` (or a single color-subset of `T`,
    optionally up to D_4 rotation/reflection) and stamp the colored template `T` onto it!
    """
    H, W = g.shape
    comps = _components(g, bg=0, diag=True, multicolor=True)
    multi = []
    mono = []
    for _, pts in comps:
        cols = {int(g[r, c]) for r, c in pts}
        if len(cols) >= 2:
            multi.append(pts)
        else:
            mono.append(pts)
    if len(multi) != 1 or not mono:
        return g.copy()
    tpl = _extract_patch(g, multi[0], bg=0)
    tpl_forms = [_apply_d4(tpl, k) for k in (range(8) if d4_inv else (0,))]
    out = g.copy()
    changed = False

    # Mode A: exact whole-shape match (monochrome silhouette matches multicolor template up to D_4!)
    for pts in mono:
        rs = [p[0] for p in pts]
        cs = [p[1] for p in pts]
        r0, c0 = min(rs), min(cs)
        sub = _extract_patch(g, pts, bg=0)
        sub_bin = sub != 0
        for tf in tpl_forms:
            if tf.shape == sub.shape and np.array_equal(tf != 0, sub_bin):
                for dr in range(tf.shape[0]):
                    for dc in range(tf.shape[1]):
                        if tf[dr, dc] != 0:
                            out[r0 + dr, c0 + dc] = tf[dr, dc]
                changed = True
                break
    if changed:
        return out

    # Mode B: anchor-color sub-shape match (monochrome object of color `ac` matches the `ac` pixels of `tpl`!)
    for pts in mono:
        rs = [p[0] for p in pts]
        cs = [p[1] for p in pts]
        r0, c0 = min(rs), min(cs)
        ac = int(g[pts[0][0], pts[0][1]])
        sub = _extract_patch(g, pts, bg=0)
        sub_bin = sub != 0
        for tf in tpl_forms:
            ys, xs = np.where(tf == ac)
            if len(ys) == 0:
                continue
            tr0, tr1, tc0, tc1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            anchor_sub = tf[tr0 : tr1 + 1, tc0 : tc1 + 1] == ac
            if anchor_sub.shape == sub_bin.shape and np.array_equal(anchor_sub, sub_bin):
                base_r = r0 - tr0
                base_c = c0 - tc0
                if 0 <= base_r and base_r + tf.shape[0] <= H and 0 <= base_c and base_c + tf.shape[1] <= W:
                    for dr in range(tf.shape[0]):
                        for dc in range(tf.shape[1]):
                            if tf[dr, dc] != 0:
                                out[base_r + dr, base_c + dc] = tf[dr, dc]
                    changed = True
                    break
    return out if changed else g.copy()


def _sym_repair(g: np.ndarray, mode: str, mask_col: int = 0, crop_patch: bool = False) -> np.ndarray:
    out = g.copy()
    mask = g == mask_col
    if mode == "h":
        ref = np.fliplr(g)
    elif mode == "v":
        ref = np.flipud(g)
    elif mode == "rot180":
        ref = np.rot90(g, 2)
    elif mode == "transpose":
        if g.shape[0] != g.shape[1]:
            return g.copy()
        ref = g.T
    elif mode == "antitranspose":
        if g.shape[0] != g.shape[1]:
            return g.copy()
        ref = np.rot90(g, 2).T
    elif mode == "hv":
        out = np.where(out == mask_col, np.fliplr(out), out)
        out = np.where(out == mask_col, np.flipud(out), out)
        out = np.where(out == mask_col, np.rot90(out, 2), out)
        ref = out
    elif mode == "d4_full":
        if g.shape[0] != g.shape[1]:
            return g.copy()
        for k in range(1, 8):
            out = np.where(out == mask_col, _apply_d4(out, k), out)
        ref = out
    else:
        return g.copy()
    repaired = np.where(mask, ref, out)
    if crop_patch:
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return repaired
        return repaired[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()
    return repaired


def _axis_mirror_reflect(g: np.ndarray, axis_col: int) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    h_lines = [r for r in range(H) if np.all(g[r, :] == axis_col)]
    v_lines = [c for c in range(W) if np.all(g[:, c] == axis_col)]
    if len(h_lines) == 1:
        r0 = h_lines[0]
        for r in range(H):
            rr = 2 * r0 - r
            if 0 <= rr < H and r != r0:
                out[rr, :] = np.where(out[rr, :] == 0, g[r, :], out[rr, :])
        return out
    if len(v_lines) == 1:
        c0 = v_lines[0]
        for c in range(W):
            cc = 2 * c0 - c
            if 0 <= cc < W and c != c0:
                out[:, cc] = np.where(out[:, cc] == 0, g[:, c], out[:, cc])
        return out
    return g.copy()


def _lattice_wave_repair(g: np.ndarray, mode: str, mask_col: int = 0, crop_patch: bool = False) -> np.ndarray:
    H, W = g.shape
    mask = g == mask_col
    if not np.any(mask):
        return g.copy()
    unmasked_pts = np.argwhere(~mask)
    if len(unmasked_pts) == 0:
        return g.copy()

    if mode in ("diag_plus", "diag_minus", "row_wave", "col_wave"):
        for p in range(2, min(max(H, W), 12) + 1):
            table = np.full(p, -1, dtype=int)
            ok = True
            for r, c in unmasked_pts:
                idx = (
                    (int(r) + int(c)) % p if mode == "diag_plus"
                    else (int(r) - int(c)) % p if mode == "diag_minus"
                    else int(r) % p if mode == "row_wave"
                    else int(c) % p
                )
                v = int(g[r, c])
                if table[idx] == -1:
                    table[idx] = v
                elif table[idx] != v:
                    ok = False
                    break
            if ok and np.all(table != -1):
                repaired = g.copy()
                ys, xs = np.where(mask)
                for r, c in zip(ys, xs):
                    idx = (
                        (int(r) + int(c)) % p if mode == "diag_plus"
                        else (int(r) - int(c)) % p if mode == "diag_minus"
                        else int(r) % p if mode == "row_wave"
                        else int(c) % p
                    )
                    repaired[r, c] = table[idx]
                if crop_patch:
                    return repaired[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()
                return repaired
        return g.copy()

    best_p = None
    best_area = 10**9
    for pr in range(1, min(H, 10)):
        for pc in range(1, min(W, 10)):
            if (pr == 1 and pc == 1) or pr * pc >= best_area:
                continue
            ok = True
            tile = np.full((pr, pc), -1, dtype=int)
            for r, c in unmasked_pts:
                tr, tc = int(r) % pr, int(c) % pc
                v = int(g[r, c])
                if tile[tr, tc] == -1:
                    tile[tr, tc] = v
                elif tile[tr, tc] != v:
                    ok = False
                    break
            if ok and np.all(tile != -1):
                best_area = pr * pc
                best_p = (pr, pc, tile)
                if best_area <= 6:
                    break
        if best_p is not None and best_area <= 6:
            break
    if best_p is None:
        return g.copy()
    pr, pc, tile = best_p
    repaired = g.copy()
    ys, xs = np.where(mask)
    for r, c in zip(ys, xs):
        repaired[r, c] = tile[r % pr, c % pc]
    if crop_patch:
        return repaired[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()
    return repaired


def _periodic_extend_to_shape(g: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    H, W = g.shape
    pr = H
    for p in range(1, H):
        if np.all(g[p:, :] == g[:-p, :]):
            pr = p
            break
    pc = W
    for p in range(1, W):
        if np.all(g[:, p:] == g[:, :-p]):
            pc = p
            break
    tile = g[:pr, :pc]
    return tile[np.ix_(np.arange(target_h) % pr, np.arange(target_w) % pc)].copy()


def _extract_minimal_period_tile(g: np.ndarray) -> np.ndarray:
    H, W = g.shape
    pr = H
    for p in range(1, H):
        if np.all(g[p:, :] == g[:-p, :]):
            pr = p
            break
    pc = W
    for p in range(1, W):
        if np.all(g[:, p:] == g[:, :-p]):
            pc = p
            break
    return g[:pr, :pc].copy()


# =============================================================================
# ENGINE 4: RIGID CONTACT PHYSICS, TRANSLATION & OBJECT ALIGNMENT (□ ⋈ ○)
# =============================================================================

def _gravity(g: np.ndarray, direction: str, wall_col: Optional[int] = None) -> np.ndarray:
    H, W = g.shape
    if wall_col is None:
        out = np.zeros_like(g)
        if direction == "down":
            for c in range(W):
                nz = g[:, c][g[:, c] != 0]
                if len(nz): out[H - len(nz) :, c] = nz
        elif direction == "up":
            for c in range(W):
                nz = g[:, c][g[:, c] != 0]
                if len(nz): out[: len(nz), c] = nz
        elif direction == "left":
            for r in range(H):
                nz = g[r, :][g[r, :] != 0]
                if len(nz): out[r, : len(nz)] = nz
        elif direction == "right":
            for r in range(H):
                nz = g[r, :][g[r, :] != 0]
                if len(nz): out[r, W - len(nz) :] = nz
        return out
    out = np.where(g == wall_col, wall_col, 0)
    if direction in ("down", "up"):
        for c in range(W):
            walls = [-1] + [r for r in range(H) if g[r, c] == wall_col] + [H]
            for a, b in zip(walls, walls[1:]):
                seg = g[a + 1 : b, c]
                nz = seg[seg != 0]
                if len(nz):
                    if direction == "down": out[b - len(nz) : b, c] = nz
                    else: out[a + 1 : a + 1 + len(nz), c] = nz
    else:
        for r in range(H):
            walls = [-1] + [c for c in range(W) if g[r, c] == wall_col] + [W]
            for a, b in zip(walls, walls[1:]):
                seg = g[r, a + 1 : b]
                nz = seg[seg != 0]
                if len(nz):
                    if direction == "right": out[r, b - len(nz) : b] = nz
                    else: out[r, a + 1 : a + 1 + len(nz)] = nz
    return out


def _rigid_gravity(g: np.ndarray, direction: str, multicolor: bool = False) -> np.ndarray:
    """Drop intact connected components as rigid blocks until they hit border or another block."""
    H, W = g.shape
    dr, dc = {"down": (1, 0), "up": (-1, 0), "left": (0, -1), "right": (0, 1)}[direction]
    comps = _components(g, bg=0, diag=False, multicolor=multicolor)
    if not comps:
        return g.copy()
    # Sort so components closest to the destination wall move first
    if direction == "down":
        comps.sort(key=lambda x: -max(p[0] for p in x[1]))
    elif direction == "up":
        comps.sort(key=lambda x: min(p[0] for p in x[1]))
    elif direction == "right":
        comps.sort(key=lambda x: -max(p[1] for p in x[1]))
    else:
        comps.sort(key=lambda x: min(p[1] for p in x[1]))

    out = g.copy()
    for _, pts in comps:
        vals = [(r, c, int(g[r, c])) for r, c in pts]
        for r, c, _ in vals:
            out[r, c] = 0
        step = 0
        while True:
            nxt = [(r + (step + 1) * dr, c + (step + 1) * dc) for r, c, _ in vals]
            if any(nr < 0 or nr >= H or nc < 0 or nc >= W or out[nr, nc] != 0 for nr, nc in nxt):
                break
            step += 1
        for r, c, v in vals:
            out[r + step * dr, c + step * dc] = v
    return out


def _shift_grid(g: np.ndarray, dr: int, dc: int, wrap: bool = False, only_col: Optional[int] = None) -> np.ndarray:
    H, W = g.shape
    if only_col is None:
        if wrap:
            return np.roll(np.roll(g, dr, axis=0), dc, axis=1)
        out = np.zeros_like(g)
        ys, xs = np.where(g != 0)
        for r, c in zip(ys, xs):
            nr, nc = int(r) + dr, int(c) + dc
            if 0 <= nr < H and 0 <= nc < W:
                out[nr, nc] = g[r, c]
        return out
    out = g.copy()
    ys, xs = np.where(g == only_col)
    out[g == only_col] = 0
    for r, c in zip(ys, xs):
        nr = (int(r) + dr) % H if wrap else int(r) + dr
        nc = (int(c) + dc) % W if wrap else int(c) + dc
        if 0 <= nr < H and 0 <= nc < W:
            out[nr, nc] = only_col
    return out


def _fit_rigid_translation(pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional[Tuple[int, int, bool, Optional[int]]]:
    """Infer exact rigid translation (dr, dc) for whole foreground or a single color."""
    if len(pairs) < 2 or not all(i.shape == o.shape for i, o in pairs):
        return None
    i0, o0 = pairs[0]
    y0, x0 = np.where(i0 != 0)
    y1, x1 = np.where(o0 != 0)
    if len(y0) > 0 and len(y0) == len(y1):
        dr = int(round(float(np.mean(y1) - np.mean(y0))))
        dc = int(round(float(np.mean(x1) - np.mean(x0))))
        if (dr != 0 or dc != 0):
            for wrap in (False, True):
                if all(np.array_equal(_shift_grid(i, dr, dc, wrap, None), o) for i, o in pairs):
                    return (dr, dc, wrap, None)
    # Try single-color shift
    common = set.intersection(*[{int(c) for c in np.unique(i) if c != 0} for i, _ in pairs])
    for col in sorted(common):
        y0, x0 = np.where(i0 == col)
        y1, x1 = np.where(o0 == col)
        if len(y0) > 0 and len(y0) == len(y1):
            dr = int(round(float(np.mean(y1) - np.mean(y0))))
            dc = int(round(float(np.mean(x1) - np.mean(x0))))
            if dr != 0 or dc != 0:
                for wrap in (False, True):
                    if all(np.array_equal(_shift_grid(i, dr, dc, wrap, col), o) for i, o in pairs):
                        return (dr, dc, wrap, col)
    return None


def _shift_objects_by_own_size(g: np.ndarray, direction: str) -> np.ndarray:
    """Translate each connected component in `direction` by its own height/width (e.g. 5521c0d9)."""
    H, W = g.shape
    comps = _components(g, bg=0, diag=False, multicolor=False)
    out = np.zeros_like(g)
    for col, pts in comps:
        rs = [p[0] for p in pts]
        cs = [p[1] for p in pts]
        h = max(rs) - min(rs) + 1
        w = max(cs) - min(cs) + 1
        dr, dc = {"up": (-h, 0), "down": (h, 0), "left": (0, -w), "right": (0, w)}[direction]
        for r, c in pts:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W:
                out[nr, nc] = col
    return out


def _align_objects_to_anchor_axis(g: np.ndarray, anchor_col: int, axis: str) -> np.ndarray:
    """Align every other object to share the same top-row (axis='row') or left-col (axis='col') as `anchor_col`."""
    H, W = g.shape
    ay, ax = np.where(g == anchor_col)
    if len(ay) == 0:
        return g.copy()
    ar0, ac0 = int(ay.min()), int(ax.min())
    out = np.where(g == anchor_col, anchor_col, 0)
    for col, pts in _components(g, bg=0, diag=False, multicolor=False):
        if col == anchor_col:
            continue
        r0 = min(p[0] for p in pts)
        c0 = min(p[1] for p in pts)
        dr = (ar0 - r0) if axis == "row" else 0
        dc = (ac0 - c0) if axis == "col" else 0
        for r, c in pts:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W:
                out[nr, nc] = col
    return out


def _attract_object_to_anchor(g: np.ndarray, move_col: int, anchor_col: int) -> np.ndarray:
    H, W = g.shape
    my, mx = np.where(g == move_col)
    ay, ax = np.where(g == anchor_col)
    if len(my) == 0 or len(ay) == 0:
        return g.copy()
    mr0, mr1, mc0, mc1 = int(my.min()), int(my.max()), int(mx.min()), int(mx.max())
    ar0, ar1, ac0, ac1 = int(ay.min()), int(ay.max()), int(ax.min()), int(ax.max())
    dr, dc = 0, 0
    if not (mc1 < ac0 or ac1 < mc0):
        dr = 1 if mr1 < ar0 else (-1 if mr0 > ar1 else 0)
    elif not (mr1 < ar0 or ar1 < mr0):
        dc = 1 if mc1 < ac0 else (-1 if mc0 > ac1 else 0)
    else:
        vgap = max(ar0 - mr1, mr0 - ar1, 0)
        hgap = max(ac0 - mc1, mc0 - ac1, 0)
        if vgap >= hgap:
            dr = 1 if mr1 < ar0 else -1
        else:
            dc = 1 if mc1 < ac0 else -1
    if dr == 0 and dc == 0:
        return g.copy()
    pts = list(zip(my.tolist(), mx.tolist()))
    anchor_set = set(zip(ay.tolist(), ax.tolist()))
    step = 0
    while True:
        nxt = [(r + (step + 1) * dr, c + (step + 1) * dc) for r, c in pts]
        if any(r < 0 or r >= H or c < 0 or c >= W or (r, c) in anchor_set for r, c in nxt):
            break
        step += 1
        if step > max(H, W):
            break
    out = g.copy()
    out[g == move_col] = 0
    for r, c in pts:
        out[r + step * dr, c + step * dc] = move_col
    return out


def _attract_dots_to_same_color_bars(g: np.ndarray, drop_unmatched: bool = True) -> np.ndarray:
    H, W = g.shape
    h_bars: Dict[int, List[int]] = {}
    v_bars: Dict[int, List[int]] = {}
    bar_mask = np.zeros((H, W), dtype=bool)
    for r in range(H):
        if g[r, 0] != 0 and np.all(g[r, :] == g[r, 0]):
            h_bars.setdefault(int(g[r, 0]), []).append(r)
            bar_mask[r, :] = True
    for c in range(W):
        if g[0, c] != 0 and np.all(g[:, c] == g[0, c]):
            v_bars.setdefault(int(g[0, c]), []).append(c)
            bar_mask[:, c] = True
    if not h_bars and not v_bars:
        return g.copy()
    out = np.where(bar_mask, g, 0)
    for r in range(H):
        for c in range(W):
            if bar_mask[r, c] or g[r, c] == 0:
                continue
            col = int(g[r, c])
            if col in h_bars:
                br = min(h_bars[col], key=lambda x: abs(x - r))
                nr = br - 1 if r < br else br + 1
                if 0 <= nr < H:
                    out[nr, c] = col
            elif col in v_bars:
                bc = min(v_bars[col], key=lambda x: abs(x - c))
                nc = bc - 1 if c < bc else bc + 1
                if 0 <= nc < W:
                    out[r, nc] = col
            elif not drop_unmatched:
                out[r, c] = col
    return out


def _magnet_dots_to_largest_rect(g: np.ndarray) -> np.ndarray:
    """Pull isolated single-pixel dots straight onto the nearest exterior boundary pixel of the largest object."""
    H, W = g.shape
    comps = _components(g, bg=0, diag=False, multicolor=False)
    if len(comps) < 2:
        return g.copy()
    main_col, main_pts = max(comps, key=lambda x: len(x[1]))
    rs = [p[0] for p in main_pts]
    cs = [p[1] for p in main_pts]
    r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
    out = np.zeros_like(g)
    for r, c in main_pts:
        out[r, c] = main_col
    for col, pts in comps:
        if pts is main_pts:
            continue
        if len(pts) != 1:
            for r, c in pts:
                out[r, c] = col
            continue
        r, c = pts[0]
        if c0 <= c <= c1:
            nr = r0 - 1 if r < r0 else (r1 + 1 if r > r1 else r)
            nc = c
        elif r0 <= r <= r1:
            nr = r
            nc = c0 - 1 if c < c0 else (c1 + 1 if c > c1 else c)
        else:
            nr = r0 - 1 if r < r0 else r1 + 1
            nc = c0 - 1 if c < c0 else c1 + 1
        if 0 <= nr < H and 0 <= nc < W:
            out[nr, nc] = col
    return out


def _superpose_on_anchor(g: np.ndarray, anchor_col: int) -> np.ndarray:
    """Overlay all multi-color 8-connected components by aligning their `anchor_col` centroid/pixel."""
    comps = _components(g, bg=0, diag=True, multicolor=True)
    anchored = []
    for _, pts in comps:
        anc = [(r, c) for r, c in pts if g[r, c] == anchor_col]
        if not anc:
            continue
        ar = int(round(sum(p[0] for p in anc) / len(anc)))
        ac = int(round(sum(p[1] for p in anc) / len(anc)))
        rel = [(r - ar, c - ac, int(g[r, c])) for r, c in pts]
        anchored.append(rel)
    if len(anchored) < 2:
        return g.copy()
    all_dr = [dr for rel in anchored for dr, _, _ in rel]
    all_dc = [dc for rel in anchored for _, dc, _ in rel]
    rmin, rmax = min(all_dr), max(all_dr)
    cmin, cmax = min(all_dc), max(all_dc)
    H, W = rmax - rmin + 1, cmax - cmin + 1
    if H > 20 or W > 20:
        return g.copy()
    out = np.zeros((H, W), dtype=int)
    for rel in anchored:
        for dr, dc, v in rel:
            if out[dr - rmin, dc - cmin] == 0 or v == anchor_col:
                out[dr - rmin, dc - cmin] = v
    return out


def _periodic_stripes_from_seeds(g: np.ndarray) -> np.ndarray:
    H, W = g.shape
    ys, xs = np.where(g != 0)
    if len(ys) != 2:
        return g.copy()
    r1, c1 = int(ys[0]), int(xs[0])
    r2, c2 = int(ys[1]), int(xs[1])
    v1, v2 = int(g[r1, c1]), int(g[r2, c2])
    out = np.zeros_like(g)
    if W >= H:
        if c1 > c2:
            r1, c1, v1, r2, c2, v2 = r2, c2, v2, r1, c1, v1
        d = c2 - c1
        if d <= 0:
            return g.copy()
        c, toggle = c1, 0
        while c < W:
            out[:, c] = v1 if toggle % 2 == 0 else v2
            c += d
            toggle += 1
        return out
    else:
        if r1 > r2:
            r1, c1, v1, r2, c2, v2 = r2, c2, v2, r1, c1, v1
        d = r2 - r1
        if d <= 0:
            return g.copy()
        r, toggle = r1, 0
        while r < H:
            out[r, :] = v1 if toggle % 2 == 0 else v2
            r += d
            toggle += 1
        return out


# =============================================================================
# ENGINE 5: STRICT MDL FITTERS (COLOR, OBJECT-ATTRIBUTE, STAMPS, CA, SUMMARY)
# =============================================================================

def _fit_color_map(pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional[Dict[int, int]]:
    cmap: Dict[int, int] = {}
    for inp, out in pairs:
        if inp.shape != out.shape:
            return None
        for a, b in zip(inp.ravel(), out.ravel()):
            ai, bi = int(a), int(b)
            if ai in cmap and cmap[ai] != bi:
                return None
            cmap[ai] = bi
    return cmap


def _apply_cmap(g: np.ndarray, cmap: Dict[int, int]) -> np.ndarray:
    out = g.copy()
    for k, v in cmap.items():
        out[g == k] = v
    return out


def _obj_attr_key(g: np.ndarray, comps, idx: int, attr: str, caches: dict):
    _, pts = comps[idx]
    rs = [p[0] for p in pts]
    cs = [p[1] for p in pts]
    h = max(rs) - min(rs) + 1
    w = max(cs) - min(cs) + 1
    if attr == "has_hole":
        return int(_count_holes_patch(_extract_patch(g, pts, 0)) > 0)
    if attr == "is_rect":
        return int(len(pts) == h * w)
    if attr == "is_unique_shape":
        sigs = caches.setdefault("sigs_d4", [_canon_shape_sig(g, p, True, True) for _, p in comps])
        cnts = caches.setdefault("cnts_d4", Counter(sigs))
        return int(cnts[sigs[idx]] == 1)
    if attr == "is_largest":
        mx = caches.setdefault("max_area", max(len(p) for _, p in comps))
        return int(len(pts) == mx)
    if attr == "is_smallest":
        mn = caches.setdefault("min_area", min(len(p) for _, p in comps))
        return int(len(pts) == mn)
    if attr == "holes":
        return _count_holes_patch(_extract_patch(g, pts, 0))
    if attr == "area_rank_desc":
        sr = caches.setdefault("ad", sorted({len(p) for _, p in comps}, reverse=True))
        return sr.index(len(pts))
    if attr == "area_rank_asc":
        sr = caches.setdefault("aa", sorted({len(p) for _, p in comps}))
        return sr.index(len(pts))
    if attr == "area":
        return len(pts)
    if attr == "height":
        return h
    if attr == "width":
        return w
    if attr == "shape_d4":
        sigs = caches.setdefault("sigs_d4", [_canon_shape_sig(g, p, True, True) for _, p in comps])
        return sigs[idx]
    return None


def _fit_obj_attr_recolor(
    pairs: List[Tuple[np.ndarray, np.ndarray]], attr: str, diag: bool = False, require_loo: bool = False
) -> Optional[Dict]:
    if len(pairs) < 2:
        return None

    def extract_map(subset):
        amap: Dict = {}
        for inp, out in subset:
            if inp.shape != out.shape or not np.array_equal(inp != 0, out != 0):
                return None
            comps = _components(inp, bg=0, diag=diag, multicolor=False)
            if not comps:
                return None
            caches: dict = {}
            for idx, (_, pts) in enumerate(comps):
                out_cols = {int(out[r, c]) for r, c in pts}
                if len(out_cols) != 1:
                    return None
                oc = next(iter(out_cols))
                key = _obj_attr_key(inp, comps, idx, attr, caches)
                if key in amap and amap[key] != oc:
                    return None
                amap[key] = oc
        return amap

    full = extract_map(pairs)
    if full is None or len(full) < 2 or len(set(full.values())) < 2:
        return None
    if require_loo:
        # Strict leave-one-pair-out gate for high-cardinality attributes (prevents area/shape memorization!)
        for leave in range(len(pairs)):
            sub = [pairs[k] for k in range(len(pairs)) if k != leave]
            m_sub = extract_map(sub)
            if m_sub is None:
                return None
            pred = _apply_obj_attr_recolor(pairs[leave][0], m_sub, attr, diag=diag, strict=True)
            if pred is None or not np.array_equal(pred, pairs[leave][1]):
                return None
    return full


def _apply_obj_attr_recolor(
    g: np.ndarray, amap: Dict, attr: str, diag: bool = False, strict: bool = False
) -> Optional[np.ndarray]:
    out = g.copy()
    comps = _components(g, bg=0, diag=diag, multicolor=False)
    if not comps:
        return out
    caches: dict = {}
    for idx, (_, pts) in enumerate(comps):
        key = _obj_attr_key(g, comps, idx, attr, caches)
        if key in amap:
            oc = amap[key]
            for r, c in pts:
                out[r, c] = oc
        elif strict:
            return None
    return out


def _recolor_by_touching_marker(g: np.ndarray, base_col: int, diag: bool = True, erase_marker: bool = False) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    dirs = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if not diag
        else ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    )
    comps = [pts for col, pts in _components(g, bg=0, diag=False, multicolor=False) if col == base_col]
    markers_to_erase = []
    for pts in comps:
        found = []
        for r, c in pts:
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    v = int(g[nr, nc])
                    if v != 0 and v != base_col:
                        found.append((v, nr, nc))
        if found:
            mc = Counter(x[0] for x in found).most_common(1)[0][0]
            for r, c in pts:
                out[r, c] = mc
            if erase_marker:
                for _, nr, nc in found:
                    markers_to_erase.append((nr, nc))
    if erase_marker:
        for nr, nc in markers_to_erase:
            out[nr, nc] = 0
    return out


def _fit_marker_stamp_kernel(
    pairs: List[Tuple[np.ndarray, np.ndarray]], radius: int = 1
) -> Optional[Tuple[int, np.ndarray, bool]]:
    if len(pairs) < 2 or not all(i.shape == o.shape for i, o in pairs):
        return None
    ksize = 2 * radius + 1
    common_colors = set.intersection(*[{int(c) for c in np.unique(i) if c != 0} for i, _ in pairs])
    for sc in sorted(common_colors):
        ys, xs = np.where(pairs[0][0] == sc)
        if len(ys) == 0 or len(ys) > 20:
            continue
        H0, W0 = pairs[0][0].shape
        inside = [(int(r), int(c)) for r, c in zip(ys, xs) if radius <= r < H0 - radius and radius <= c < W0 - radius]
        if not inside:
            continue
        r0, c0 = inside[0]
        kernel = pairs[0][1][r0 - radius : r0 + radius + 1, c0 - radius : c0 + radius + 1].copy()
        if np.all(kernel == 0):
            continue
        if all(np.array_equal(_apply_marker_stamp(i, sc, kernel, False), o) for i, o in pairs):
            return sc, kernel, False

    ys, xs = np.where(pairs[0][0] != 0)
    if 1 <= len(ys) <= 20:
        H0, W0 = pairs[0][0].shape
        inside = [(int(r), int(c)) for r, c in zip(ys, xs) if radius <= r < H0 - radius and radius <= c < W0 - radius]
        if inside:
            r0, c0 = inside[0]
            col0 = int(pairs[0][0][r0, c0])
            patch = pairs[0][1][r0 - radius : r0 + radius + 1, c0 - radius : c0 + radius + 1]
            kernel = np.zeros((ksize, ksize), dtype=int)
            for dr in range(ksize):
                for dc in range(ksize):
                    v = int(patch[dr, dc])
                    if v == col0:
                        kernel[dr, dc] = -1
                    elif v != 0:
                        kernel[dr, dc] = v
            if np.any(kernel != 0):
                if all(np.array_equal(_apply_marker_stamp(i, -1, kernel, True), o) for i, o in pairs):
                    return -1, kernel, True
    return None


def _apply_marker_stamp(g: np.ndarray, src_col: int, kernel: np.ndarray, color_equiv: bool) -> np.ndarray:
    H, W = g.shape
    radius = kernel.shape[0] // 2
    out = g.copy()
    ys, xs = np.where(g != 0) if color_equiv else np.where(g == src_col)
    for r, c in zip(ys, xs):
        ri, ci = int(r), int(c)
        own = int(g[ri, ci])
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                kv = int(kernel[dr + radius, dc + radius])
                if kv == 0:
                    continue
                nr, nc = ri + dr, ci + dc
                if 0 <= nr < H and 0 <= nc < W:
                    out[nr, nc] = own if kv == -1 else kv
    return out


def _fit_local_cross5_ca(pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional[Dict[Tuple[int, int, int, int, int], int]]:
    if len(pairs) < 2 or not all(i.shape == o.shape for i, o in pairs):
        return None

    def extract_rules(subset):
        rules: Dict[Tuple[int, int, int, int, int], int] = {}
        for inp, out in subset:
            H, W = inp.shape
            for r in range(H):
                for c in range(W):
                    key = (
                        int(inp[r, c]),
                        int(inp[r - 1, c]) if r > 0 else -1,
                        int(inp[r + 1, c]) if r + 1 < H else -1,
                        int(inp[r, c - 1]) if c > 0 else -1,
                        int(inp[r, c + 1]) if c + 1 < W else -1,
                    )
                    ov = int(out[r, c])
                    if key in rules and rules[key] != ov:
                        return None
                    rules[key] = ov
                    if len(rules) > 28:
                        return None
        return rules

    def apply_rules(g: np.ndarray, rules):
        H, W = g.shape
        out = np.empty_like(g)
        for r in range(H):
            for c in range(W):
                key = (
                    int(g[r, c]),
                    int(g[r - 1, c]) if r > 0 else -1,
                    int(g[r + 1, c]) if r + 1 < H else -1,
                    int(g[r, c - 1]) if c > 0 else -1,
                    int(g[r, c + 1]) if c + 1 < W else -1,
                )
                if key not in rules:
                    return None
                out[r, c] = rules[key]
        return out

    for leave in range(len(pairs)):
        sub = [pairs[k] for k in range(len(pairs)) if k != leave]
        r_sub = extract_rules(sub)
        if r_sub is None:
            return None
        pred_l = apply_rules(pairs[leave][0], r_sub)
        if pred_l is None or not np.array_equal(pred_l, pairs[leave][1]):
            return None
    return extract_rules(pairs)


def _apply_local_cross5_ca(g: np.ndarray, rules: Dict[Tuple[int, int, int, int, int], int]) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    for r in range(H):
        for c in range(W):
            key = (
                int(g[r, c]),
                int(g[r - 1, c]) if r > 0 else -1,
                int(g[r + 1, c]) if r + 1 < H else -1,
                int(g[r, c - 1]) if c > 0 else -1,
                int(g[r, c + 1]) if c + 1 < W else -1,
            )
            if key in rules:
                out[r, c] = rules[key]
    return out


def _build_d4_moore_lut() -> np.ndarray:
    """Map every 9-bit 3x3 binary neighborhood (0..511) to its minimal D_4 orbit canonical code (102 orbits)."""
    lut = np.zeros(512, dtype=np.int32)
    for code in range(512):
        mat = np.array([[(code >> (3 * r + c)) & 1 for c in range(3)] for r in range(3)], dtype=np.int32)
        best = code
        for k in range(4):
            rm = np.rot90(mat, k)
            for m in (rm, np.fliplr(rm)):
                val = 0
                bit = 0
                for r in range(3):
                    for c in range(3):
                        val |= (int(m[r, c]) << bit)
                        bit += 1
                if val < best:
                    best = val
        lut[code] = best
    return lut


_D4_MOORE_LUT = _build_d4_moore_lut()


def _binary_moore_codes(g: np.ndarray, d4_inv: bool = False) -> np.ndarray:
    """Compute 9-bit binary 3x3 Moore neighborhood code (0..511) or D_4-canonical orbit code (102 orbits)."""
    nz = (g != 0).astype(np.int32)
    p = np.pad(nz, 1, mode="constant", constant_values=0)
    H, W = g.shape
    code = np.zeros((H, W), dtype=np.int32)
    bit = 0
    for dr in range(3):
        for dc in range(3):
            code |= (p[dr : dr + H, dc : dc + W] << bit)
            bit += 1
    return _D4_MOORE_LUT[code] if d4_inv else code


def _fit_equiv_moore3x3_ca(
    pairs: List[Tuple[np.ndarray, np.ndarray]], d4_inv: bool = False
) -> Optional[Dict[int, int]]:
    """
    Color-equivariant 3x3 binary-neighborhood CA (raw or D_4-isotropic!),
    strictly LOO-verified with <= 10 active change rules.
    Output encoding: -2 -> keep, -1 -> majority 8-neighbor color, 0..9 -> fixed color.
    """
    if len(pairs) < 2 or not all(i.shape == o.shape for i, o in pairs):
        return None
    max_active = 8 if d4_inv else 12

    def extract(subset):
        rules: Dict[int, int] = {}
        changed_keys = set()
        for inp, out in subset:
            codes = _binary_moore_codes(inp, d4_inv=d4_inv)
            maj = _majority_neighbor_color(inp, diag=True)
            H, W = inp.shape
            for r in range(H):
                for c in range(W):
                    k = int(codes[r, c])
                    iv, ov = int(inp[r, c]), int(out[r, c])
                    if iv == ov:
                        act = -2
                    elif ov == int(maj[r, c]) and ov != 0:
                        act = -1
                    else:
                        act = ov
                    if k in rules and rules[k] != act:
                        return None
                    rules[k] = act
                    if act != -2:
                        changed_keys.add(k)
                        if len(changed_keys) > max_active:
                            return None
        return rules if changed_keys else None

    def apply(g: np.ndarray, rules: Dict[int, int]) -> np.ndarray:
        codes = _binary_moore_codes(g, d4_inv=d4_inv)
        maj = _majority_neighbor_color(g, diag=True)
        out = g.copy()
        H, W = g.shape
        for r in range(H):
            for c in range(W):
                act = rules.get(int(codes[r, c]), -2)
                if act == -2:
                    continue
                elif act == -1:
                    out[r, c] = maj[r, c]
                else:
                    out[r, c] = act
        return out

    for leave in range(len(pairs)):
        sub = [pairs[k] for k in range(len(pairs)) if k != leave]
        r_sub = extract(sub)
        if r_sub is None:
            return None
        pred = apply(pairs[leave][0], r_sub)
        if not np.array_equal(pred, pairs[leave][1]):
            return None
    return extract(pairs)


def _apply_equiv_moore3x3_ca(g: np.ndarray, rules: Dict[int, int], d4_inv: bool = False) -> np.ndarray:
    codes = _binary_moore_codes(g, d4_inv=d4_inv)
    maj = _majority_neighbor_color(g, diag=True)
    out = g.copy()
    H, W = g.shape
    for r in range(H):
        for c in range(W):
            act = rules.get(int(codes[r, c]), -2)
            if act == -2:
                continue
            elif act == -1:
                out[r, c] = maj[r, c]
            else:
                out[r, c] = act
    return out


def _apply_panel_map(g: np.ndarray, c_sep: int, local_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply a recursively synthesized SANA operator independently to every panel of a separator grid."""
    res = _extract_separator_grid_by_color(g, c_sep, require_equal_shape=False)
    if res is None:
        return g.copy()
    r_segs, c_segs, grid_panels = res
    out = g.copy()
    for ri, (r0, r1) in enumerate(r_segs):
        for ci, (c0, c1) in enumerate(c_segs):
            p_in = grid_panels[ri][ci]
            p_out = local_fn(p_in)
            if p_out is None or p_out.shape != p_in.shape:
                return g.copy()
            out[r0:r1, c0:c1] = p_out
    return out


def _apply_color_layer_map(
    g: np.ndarray, local_fn: Callable[[np.ndarray], np.ndarray], target_col: Optional[int] = None
) -> np.ndarray:
    """
    Recursive Color-Layer Decomposition:
      - If target_col is set: apply `local_fn` ONLY to layer `g == target_col` while keeping
        all other colors fixed as obstacles/canvas!
      - If target_col is None: decompose every non-zero color into its own binary layer,
        apply `local_fn` to each layer independently, and overlay cleanly!
    """
    if target_col is not None:
        layer = np.where(g == target_col, target_col, 0)
        res = local_fn(layer)
        if res is None or res.shape != g.shape:
            return g.copy()
        other = np.where(g == target_col, 0, g)
        return np.where(other != 0, other, res)
    cols = sorted({int(v) for v in np.unique(g) if v != 0})
    if len(cols) < 2:
        return g.copy()
    out = np.zeros_like(g)
    for c in cols:
        layer = np.where(g == c, c, 0)
        res = local_fn(layer)
        if res is None or res.shape != g.shape:
            return g.copy()
        out = np.where(res != 0, res, out)
    return out


def _apply_fixpoint(g: np.ndarray, fn: Callable[[np.ndarray], np.ndarray], max_iters: int = 12) -> np.ndarray:
    """Iterate a minimal local operator until exact fixed point f(g*) = g*!"""
    cur = g.copy()
    for _ in range(max_iters):
        nxt = fn(cur)
        if nxt is None or nxt.shape != cur.shape or np.array_equal(nxt, cur):
            break
        cur = nxt
    return cur


def _apply_object_local_map(
    g: np.ndarray, local_fn: Callable[[np.ndarray], np.ndarray], diag: bool = False, multicolor: bool = False
) -> np.ndarray:
    """Apply a synthesized local transform independently to each connected component's bounding box."""
    out = g.copy()
    comps = _components(g, bg=0, diag=diag, multicolor=multicolor)
    for _, pts in comps:
        rs = [p[0] for p in pts]
        cs = [p[1] for p in pts]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        if (r1 - r0 + 1) < 2 and (c1 - c0 + 1) < 2:
            continue
        sub = _extract_patch(g, pts, bg=0)
        res = local_fn(sub)
        if res is None or res.shape != sub.shape:
            return g.copy()
        # Clear original pixels of component and write transformed patch
        for r, c in pts:
            out[r, c] = 0
        for dr in range(res.shape[0]):
            for dc in range(res.shape[1]):
                if res[dr, dc] != 0:
                    out[r0 + dr, c0 + dc] = res[dr, dc]
    return out


def _moore_binary_features(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nz = (g != 0).astype(np.int8)
    p = np.pad(nz, 1, mode="constant", constant_values=0)
    up, dn, lf, rt = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
    ul, ur, dl, dr = p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]
    nz_orth = up + dn + lf + rt
    nz_diag = ul + ur + dl + dr
    opp_orth = ((up & dn) | (lf & rt)).astype(np.int8)
    opp_diag = ((ul & dr) | (ur & dl)).astype(np.int8)
    return nz_orth, nz_diag, opp_orth, opp_diag


def _majority_neighbor_color(g: np.ndarray, diag: bool = True) -> np.ndarray:
    H, W = g.shape
    out = np.zeros_like(g)
    dirs = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if not diag
        else ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    )
    for r in range(H):
        for c in range(W):
            cols = []
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and g[nr, nc] != 0:
                    cols.append(int(g[nr, nc]))
            if cols:
                out[r, c] = Counter(cols).most_common(1)[0][0]
    return out


def _apply_moore_morphology(g: np.ndarray, rule: str, fill_col: int = -1, iterate: bool = False) -> np.ndarray:
    cur = g.copy()
    max_steps = 15 if iterate else 1
    for _ in range(max_steps):
        nz_orth, nz_diag, opp_orth, opp_diag = _moore_binary_features(cur)
        zero = cur == 0
        if rule == "fill_opp_orth":
            trig = zero & (opp_orth == 1)
        elif rule == "fill_opp_diag":
            trig = zero & (opp_diag == 1)
        elif rule == "fill_orth_eq4":
            trig = zero & (nz_orth == 4)
        elif rule == "fill_orth_ge3":
            trig = zero & (nz_orth >= 3)
        elif rule == "fill_orth_ge2":
            trig = zero & (nz_orth >= 2)
        elif rule == "fill_moore_ge4":
            trig = zero & ((nz_orth + nz_diag) >= 4)
        elif rule == "fill_moore_ge5":
            trig = zero & ((nz_orth + nz_diag) >= 5)
        elif rule == "fill_diag_only":
            trig = zero & (nz_orth == 0) & (nz_diag >= 1)
        elif rule == "erode_orth_lt2":
            nxt = np.where((cur != 0) & (nz_orth < 2), 0, cur)
            if np.array_equal(nxt, cur): break
            cur = nxt
            continue
        elif rule == "erode_orth_lt3":
            nxt = np.where((cur != 0) & (nz_orth < 3), 0, cur)
            if np.array_equal(nxt, cur): break
            cur = nxt
            continue
        elif rule == "erode_moore_lt2":
            nxt = np.where((cur != 0) & ((nz_orth + nz_diag) < 2), 0, cur)
            if np.array_equal(nxt, cur): break
            cur = nxt
            continue
        else:
            break
        if not np.any(trig):
            break
        if fill_col == -1:
            maj = _majority_neighbor_color(cur, diag=(rule not in ("fill_orth_ge2", "fill_orth_ge3", "fill_orth_eq4", "fill_opp_orth")))
            nxt = np.where(trig, maj, cur)
        else:
            nxt = np.where(trig, fill_col, cur)
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    return cur


def _const_summary_grid(g: np.ndarray, shape: Tuple[int, int], selector: str) -> np.ndarray:
    H, W = shape
    comps = _components(g, bg=0, diag=False, multicolor=False)
    nz = g[g != 0]
    if selector == "most_common_nz":
        col = Counter(int(v) for v in nz).most_common(1)[0][0] if len(nz) else 0
    elif selector == "least_common_nz":
        col = Counter(int(v) for v in nz).most_common()[-1][0] if len(nz) else 0
    elif selector == "largest_obj_col":
        col = max(comps, key=lambda x: len(x[1]))[0] if comps else 0
    elif selector == "largest_bbox_col":
        if not comps:
            col = 0
        else:
            def bba(x):
                rs = [p[0] for p in x[1]]
                cs = [p[1] for p in x[1]]
                return (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1)
            col = max(comps, key=bba)[0]
    elif selector == "smallest_obj_col":
        col = min(comps, key=lambda x: len(x[1]))[0] if comps else 0
    elif selector == "unique_shape_col":
        if not comps:
            col = 0
        else:
            sigs = [_canon_shape_sig(g, pts, True, True) for _, pts in comps]
            cnts = Counter(sigs)
            uniqs = [comps[i][0] for i, s in enumerate(sigs) if cnts[s] == 1]
            col = uniqs[0] if uniqs else 0
    elif selector == "sorted_colors_desc_row":
        cols = [c for c, _ in Counter(int(v) for v in nz).most_common()]
        return np.array([cols], dtype=int) if cols else g.copy()
    elif selector == "sorted_colors_desc_col":
        cols = [c for c, _ in Counter(int(v) for v in nz).most_common()]
        return np.array([[c] for c in cols], dtype=int) if cols else g.copy()
    elif selector == "sorted_colors_asc_row":
        cols = [c for c, _ in reversed(Counter(int(v) for v in nz).most_common())]
        return np.array([cols], dtype=int) if cols else g.copy()
    elif selector == "sorted_colors_asc_col":
        cols = [c for c, _ in reversed(Counter(int(v) for v in nz).most_common())]
        return np.array([[c] for c in cols], dtype=int) if cols else g.copy()
    else:
        return g.copy()
    return np.full((H, W), col, dtype=int)


# =============================================================================
# MASTER RECURSIVE TWO-LANGUAGE MDL SYNTHESIZER (STRICT BIT-COMPLEXITY ORDER!)
# =============================================================================

def _synthesize_core(
    train_pairs: List[Tuple[np.ndarray, np.ndarray]],
    depth: int = 0,
) -> Optional[Tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    def matches_all(fn: Callable[[np.ndarray], np.ndarray]) -> bool:
        for inp, out in train_pairs:
            try:
                pred = fn(inp)
            except Exception:
                return False
            if pred is None or pred.shape != out.shape or not np.array_equal(pred, out):
                return False
        return True

    same_shape = all(i.shape == o.shape for i, o in train_pairs)
    all_out_colors = sorted({int(c) for _, o in train_pairs for c in np.unique(o) if c != 0})
    all_inp_colors = sorted({int(c) for i, _ in train_pairs for c in np.unique(i)})
    common_inp_nz = sorted(set.intersection(*[{int(c) for c in np.unique(i) if c != 0} for i, _ in train_pairs]))
    out_shapes = {o.shape for _, o in train_pairs}

    # -------------------------------------------------------------------------
    # PASS 0: ZERO-PARAM COLOR-EQUIVARIANT INVARIANCES + TINY-MDL COLOR BIJECTION
    # -------------------------------------------------------------------------
    if same_shape:
        for ename, efn in (
            ("swap_two_nz_colors", _swap_two_nz_colors),
            ("recolor_fg_to_dot_key(erase)", lambda g: _recolor_fg_to_dot_key(g, True)),
            ("recolor_fg_to_dot_key(keep)", lambda g: _recolor_fg_to_dot_key(g, False)),
        ):
            if matches_all(efn):
                return ename, efn
        cmap0 = _fit_color_map(train_pairs)
        if cmap0 is not None:
            # Guard against 1-to-1 per-pair color memorization when test could have unseen colors:
            # only admit global recolor(id) if EVERY non-zero color in cmap0 is seen in >=2 pairs OR <=3 total non-zero colors!
            nz_keys = [k for k in cmap0 if k != 0 and cmap0[k] != k]
            if not nz_keys:
                return "id", (lambda g: g.copy())
            pair_counts = Counter(k for i, _ in train_pairs for k in set(int(v) for v in np.unique(i) if v != 0))
            if len(train_pairs) >= 2 and (any(pair_counts[k] >= 2 for k in nz_keys) or len(nz_keys) <= 2):
                fn0 = lambda g, cm=cmap0: _apply_cmap(g, cm)
                if matches_all(fn0):
                    return "recolor(id)", fn0

    # -------------------------------------------------------------------------
    # PASS 1: CORE DEPTH-1 TWO-LANGUAGE PRIMITIVES (STRICT MDL ORDER)
    # -------------------------------------------------------------------------
    d1: List[Tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
        ("id", lambda g: g.copy()),
        ("rot90", lambda g: _apply_d4(g, 1)),
        ("rot180", lambda g: _apply_d4(g, 2)),
        ("rot270", lambda g: _apply_d4(g, 3)),
        ("fliplr", lambda g: _apply_d4(g, 4)),
        ("flipud", lambda g: _apply_d4(g, 5)),
        ("transpose", lambda g: _apply_d4(g, 6)),
        ("antitranspose", lambda g: _apply_d4(g, 7)),
        ("crop_nz", lambda g: _crop_bg(g, 0)),
        ("crop_border_bg", lambda g: _crop_bg(g, _detect_border_bg(g))),
        ("crop_modal_bg", lambda g: _crop_bg(g, _detect_modal_bg(g))),
        ("remove_empty_lines", _remove_empty_lines),
        ("extract_enclosed_box", lambda g: _extract_enclosed_box(g, False)),
        ("extract_enclosed_box_incl", lambda g: _extract_enclosed_box(g, True)),
        ("dedup_grid", _dedup_grid),
        ("collapse_stripes_h", lambda g: _collapse_stripes(g, "h")),
        ("collapse_stripes_v", lambda g: _collapse_stripes(g, "v")),
        ("min_period_tile", _extract_minimal_period_tile),
        ("pad_extend_border", lambda g: _pad_extend_border(g, False)),
        ("pad_extend_border_corners", lambda g: _pad_extend_border(g, True)),
        ("kronecker_self", lambda g: _kronecker(g, False, False)),
        ("kronecker_inv", lambda g: _kronecker(g, True, False)),
        ("kronecker_by_color", lambda g: _kronecker(g, False, True)),
    ]

    if all(o.shape[0] % i.shape[0] == 0 and o.shape[1] % i.shape[1] == 0 for i, o in train_pairs):
        krs = {o.shape[0] // i.shape[0] for i, o in train_pairs}
        kcs = {o.shape[1] // i.shape[1] for i, o in train_pairs}
        if len(krs) == 1 and len(kcs) == 1:
            kr, kc = next(iter(krs)), next(iter(kcs))
            if kr > 1 or kc > 1:
                d1.insert(1, (f"upscale({kr},{kc})", lambda g, a=kr, b=kc: _upscale(g, a, b)))
    if all(i.shape[0] % o.shape[0] == 0 and i.shape[1] % o.shape[1] == 0 for i, o in train_pairs):
        brs = {i.shape[0] // o.shape[0] for i, o in train_pairs}
        bcs = {i.shape[1] // o.shape[1] for i, o in train_pairs}
        if len(brs) == 1 and len(bcs) == 1:
            br, bc = next(iter(brs)), next(iter(bcs))
            if br > 1 or bc > 1:
                for dm in ("sample", "mode", "nz_mode", "any_nz"):
                    d1.insert(1, (f"downscale_{dm}({br},{bc})", lambda g, a=br, b=bc, m=dm: _downscale(g, a, b, m)))

    if not same_shape and len(out_shapes) == 1:
        th, tw = next(iter(out_shapes))
        if all(th >= i.shape[0] and tw >= i.shape[1] for i, _ in train_pairs):
            d1.append((f"periodic_extend({th},{tw})", lambda g, a=th, b=tw: _periodic_extend_to_shape(g, a, b)))
        if th <= 4 and tw <= 4:
            # Strict: only allow 1x1 summary when >= 3 training pairs (prevents 2-pair 1x1 coincidence!)
            if (th * tw > 1) or len(train_pairs) >= 3:
                for sel in ("most_common_nz", "least_common_nz", "largest_obj_col", "largest_bbox_col", "smallest_obj_col", "unique_shape_col"):
                    d1.append((f"summary({th}x{tw},{sel})", lambda g, s=(th, tw), m=sel: _const_summary_grid(g, s, m)))
    if not same_shape:
        for sel in ("sorted_colors_desc_row", "sorted_colors_desc_col", "sorted_colors_asc_row", "sorted_colors_asc_col"):
            d1.append((f"palette({sel})", lambda g, m=sel: _const_summary_grid(g, (1, 1), m)))
        for ac in common_inp_nz:
            d1.append((f"superpose_anchor(c={ac})", lambda g, a=ac: _superpose_on_anchor(g, a)))

    for km in ("most_common_keep", "most_common_crop", "least_common_keep", "least_common_crop", "remove_most_common", "remove_least_common"):
        d1.append((f"color_stat({km})", lambda g, m=km: _keep_or_crop_color(g, m)))
    for mode in ("largest", "smallest", "largest_bbox", "unique_color", "unique_shape", "unique_shape_d4", "most_frequent_shape", "unique_colored_shape", "most_colors", "most_holes", "is_sym"):
        d1.append((f"obj4({mode})", lambda g, m=mode: _select_object(g, m, diag=False, multicolor=False)))
        d1.append((f"obj8({mode})", lambda g, m=mode: _select_object(g, m, diag=True, multicolor=False)))
        if mode in ("largest", "smallest", "largest_bbox", "unique_shape", "most_colors", "most_holes"):
            d1.append((f"mobj({mode})", lambda g, m=mode: _select_object(g, m, diag=False, multicolor=True)))
    for mode in ("h_mirror", "v_mirror", "h_mirror_l", "v_mirror_t", "quad_mirror", "quad_mirror_tl", "quad_rot", "h_tile2", "v_tile2", "quad_tile"):
        d1.append((f"tile({mode})", lambda g, m=mode: _tile_mirror(g, m)))
    if not same_shape:
        for reg in ("top_half", "bottom_half", "left_half", "right_half", "quad_tl", "quad_tr", "quad_bl", "quad_br"):
            d1.append((f"subregion({reg})", lambda g, r=reg: _extract_subregion(g, r)))
        if all(o.shape[0] % i.shape[0] == 0 and o.shape[1] % i.shape[1] == 0 for i, o in train_pairs):
            krs = {o.shape[0] // i.shape[0] for i, o in train_pairs}
            kcs = {o.shape[1] // i.shape[1] for i, o in train_pairs}
            if len(krs) == 1 and len(kcs) == 1:
                kr, kc = next(iter(krs)), next(iter(kcs))
                if (kr > 1 or kc > 1) and kr <= 6 and kc <= 6:
                    d1.append((f"tile_repeat({kr},{kc})", lambda g, a=kr, b=kc: _tile_ratio(g, a, b, False)))
                    d1.append((f"tile_alt_mirror({kr},{kc})", lambda g, a=kr, b=kc: _tile_ratio(g, a, b, True)))
    for dr in ("down", "up", "left", "right"):
        d1.append((f"gravity({dr})", lambda g, d=dr: _gravity(g, d, None)))
        if same_shape:
            d1.append((f"rigid_gravity({dr})", lambda g, d=dr: _rigid_gravity(g, d, False)))
            d1.append((f"rigid_mgravity({dr})", lambda g, d=dr: _rigid_gravity(g, d, True)))
            d1.append((f"shift_by_size({dr})", lambda g, d=dr: _shift_objects_by_own_size(g, d)))
            for wc in common_inp_nz[:3]:
                d1.append((f"gravity({dr},wall={wc})", lambda g, d=dr, w=wc: _gravity(g, d, w)))

    # Per-separator-color Quotient Grid, Variable-Panel Selection & Panel Algebra
    panel_specs: List[Tuple[str, Tuple]] = []
    for c_sep in common_inp_nz:
        i0 = train_pairs[0][0]
        if any(np.all(i0[r, :] == c_sep) for r in range(i0.shape[0])) or any(np.all(i0[:, c] == c_sep) for c in range(i0.shape[1])):
            panel_specs.append((f"sep{c_sep}", ("sep_color", c_sep)))
            if not same_shape:
                for qm in ("nz_mode", "mode", "has_nz"):
                    d1.append((f"quotient(sep={c_sep},{qm})", lambda g, cs=c_sep, m=qm: (_grid_quotient_color(g, cs, m) if _grid_quotient_color(g, cs, m) is not None else g.copy())))
                for vm in ("most_colors", "least_colors", "most_nz", "unique_color_set"):
                    d1.append((f"var_panel(sep={c_sep},{vm})", lambda g, cs=c_sep, m=vm: _select_var_panel(g, cs, m)))
    if not same_shape:
        panel_specs.extend([("mid_h", ("mid_h",)), ("mid_v", ("mid_v",)), ("half_h", ("half_h",)), ("half_v", ("half_v",)), ("quad", ("quad",))])

    for sname, sspec in panel_specs:
        p0 = _extract_panels_general(train_pairs[0][0], sspec)
        if p0 is None or p0[0].shape != train_pairs[0][1].shape:
            continue
        n_p = len(p0)
        for pop in ("unique_panel", "majority_panel", "eq_color", "and_keep0"):
            d1.append((f"panels[{sname}]({pop})", lambda g, sp=sspec, o=pop: (_reduce_panel_list(ps, o, 1) if (ps := _extract_panels_general(g, sp)) else g.copy())))
        if n_p <= 4:
            for perm in permutations(range(n_p)):
                d1.append((f"panels[{sname}](overlay{perm})", lambda g, sp=sspec, pm=perm: (_reduce_panel_list(ps, "overlay", 1, pm) if (ps := _extract_panels_general(g, sp)) else g.copy())))
        for col in all_out_colors[:3]:
            for pop in ("and", "or", "xor", "nor", "nand", "diff01", "diff10", "exact_one"):
                d1.append((f"panels[{sname}]_{pop}(c={col})", lambda g, sp=sspec, o=pop, c=col: (_reduce_panel_list(ps, o, c) if (ps := _extract_panels_general(g, sp)) else g.copy())))

    # Same-shape topological, drawing, contact-physics & local morphology seams
    if same_shape:
        d1.append(("broadcast_row", lambda g: _broadcast_lines(g, "row")))
        d1.append(("broadcast_col", lambda g: _broadcast_lines(g, "col")))
        for col in all_out_colors[:3]:
            d1.append((f"recolor_non_modal_fg(c={col})", lambda g, c=col: _recolor_non_modal_fg(g, c)))
        for fm in ("keep_largest", "keep_smallest", "remove_largest", "remove_dots", "keep_dots", "remove_small2", "keep_unique_shape", "keep_with_holes", "keep_no_holes", "keep_rect", "keep_sym_hv"):
            d1.append((f"filter4({fm})", lambda g, m=fm: _filter_objects_in_place(g, m, diag=False, multicolor=False)))
            d1.append((f"filter8({fm})", lambda g, m=fm: _filter_objects_in_place(g, m, diag=True, multicolor=False)))
            if fm in ("keep_largest", "keep_smallest", "keep_unique_shape", "keep_with_holes"):
                d1.append((f"mfilter({fm})", lambda g, m=fm: _filter_objects_in_place(g, m, diag=False, multicolor=True)))
        d1.append(("connect_aligned(self)", lambda g: _connect_aligned(g, None, False, False)))
        d1.append(("connect_aligned_diag(self)", lambda g: _connect_aligned(g, None, True, False)))
        d1.append(("connect_aligned_any(self)", lambda g: _connect_aligned(g, None, False, True)))
        d1.append(("bbox_fill(self)", lambda g: _bbox_fill_per_color(g, False, None)))
        d1.append(("bbox_frame(self)", lambda g: _bbox_fill_per_color(g, True, None)))
        d1.append(("fill_holes(border)", lambda g: _fill_holes(g, 0, True)))
        d1.append(("hollow_interior4(0)", lambda g: _hollow_interior(g, 0, False)))
        d1.append(("hollow_interior8(0)", lambda g: _hollow_interior(g, 0, True)))
        d1.append(("peel_strip_outer4", lambda g: _peel_strip_or_shell(g, "strip_outer1", False)))
        d1.append(("peel_strip_outer8", lambda g: _peel_strip_or_shell(g, "strip_outer1", True)))
        d1.append(("peel_keep_shell4", lambda g: _peel_strip_or_shell(g, "keep_outer1", False)))
        d1.append(("peel_keep_shell8", lambda g: _peel_strip_or_shell(g, "keep_outer1", True)))
        d1.append(("template_stamp_d4", lambda g: _template_stamp_multicolor(g, True)))
        d1.append(("template_stamp_rigid", lambda g: _template_stamp_multicolor(g, False)))
        d1.append(("attract_dots_bars(drop)", lambda g: _attract_dots_to_same_color_bars(g, True)))
        d1.append(("attract_dots_bars(keep)", lambda g: _attract_dots_to_same_color_bars(g, False)))
        d1.append(("magnet_dots_to_rect", _magnet_dots_to_largest_rect))
        d1.append(("periodic_stripes_seeds", _periodic_stripes_from_seeds))
        d1.append(("pair_rays(tail_min)", lambda g: _shoot_directional_pair_rays(g, "tail_min")))
        d1.append(("pair_rays(tail_max)", lambda g: _shoot_directional_pair_rays(g, "tail_max")))

        for axc in common_inp_nz:
            i0 = train_pairs[0][0]
            if any(np.all(i0[r, :] == axc) for r in range(i0.shape[0])) or any(np.all(i0[:, c] == axc) for c in range(i0.shape[1])):
                d1.append((f"axis_mirror(c={axc})", lambda g, c=axc: _axis_mirror_reflect(g, c)))

        for mc in common_inp_nz[:4]:
            d1.append((f"recolor_by_marker(base={mc},keep)", lambda g, b=mc: _recolor_by_touching_marker(g, b, True, False)))
            d1.append((f"recolor_by_marker(base={mc},erase)", lambda g, b=mc: _recolor_by_touching_marker(g, b, True, True)))
            d1.append((f"align_row(anchor={mc})", lambda g, a=mc: _align_objects_to_anchor_axis(g, a, "row")))
            d1.append((f"align_col(anchor={mc})", lambda g, a=mc: _align_objects_to_anchor_axis(g, a, "col")))
            for ac in common_inp_nz[:4]:
                if mc != ac:
                    d1.append((f"attract({mc}->{ac})", lambda g, m=mc, a=ac: _attract_object_to_anchor(g, m, a)))

        for col in all_out_colors[:4]:
            d1.append((f"fill_holes(c={col})", lambda g, c=col: _fill_holes(g, c, False)))
            d1.append((f"hollow_interior4(c={col})", lambda g, c=col: _hollow_interior(g, c, False)))
            d1.append((f"outline4(c={col})", lambda g, c=col: _outline(g, c, diag=False)))
            d1.append((f"outline8(c={col})", lambda g, c=col: _outline(g, c, diag=True)))
            d1.append((f"connect_aligned(c={col})", lambda g, c=col: _connect_aligned(g, c, False, False)))
            d1.append((f"connect_aligned_diag(c={col})", lambda g, c=col: _connect_aligned(g, c, True, False)))
            d1.append((f"bbox_fill(c={col})", lambda g, c=col: _bbox_fill_per_color(g, False, c)))
            for sc in [c for c in all_inp_colors if c != 0][:3]:
                for rmode in ("cross", "row", "col", "diag", "star8"):
                    d1.append((f"rays_{rmode}({sc}->{col})", lambda g, s=sc, d=col, m=rmode: _draw_cross_or_rays(g, s, d, m)))

        # Color-equivariant 3x3 Moore Morphology (STRICT specificity order: opp_orth BEFORE orth_ge2!)
        morph_rules = (
            "fill_opp_orth", "fill_opp_diag", "fill_orth_eq4", "fill_orth_ge3", "fill_orth_ge2",
            "fill_moore_ge5", "fill_moore_ge4", "fill_diag_only",
            "erode_orth_lt2", "erode_orth_lt3", "erode_moore_lt2",
        )
        for mr in morph_rules:
            for it in (False, True):
                d1.append((f"morph({mr},maj,it={it})", lambda g, r=mr, i=it: _apply_moore_morphology(g, r, -1, i)))
                if not mr.startswith("erode_"):
                    for col in all_out_colors[:2]:
                        d1.append((f"morph({mr},c={col},it={it})", lambda g, r=mr, c=col, i=it: _apply_moore_morphology(g, r, c, i)))

    cand_masks = [0] + [c for c in all_inp_colors if c != 0][:4]
    for mc in cand_masks:
        for sm in ("h", "v", "rot180", "transpose", "antitranspose", "hv", "d4_full"):
            d1.append((f"sym_repair({sm},m={mc})", lambda g, m=sm, c=mc: _sym_repair(g, m, c, False)))
            if not same_shape:
                d1.append((f"sym_crop_patch({sm},m={mc})", lambda g, m=sm, c=mc: _sym_repair(g, m, c, True)))
        for lm in ("rect", "diag_plus", "diag_minus", "row_wave", "col_wave"):
            d1.append((f"lattice_{lm}(m={mc})", lambda g, m=lm, c=mc: _lattice_wave_repair(g, m, c, False)))
            if not same_shape:
                d1.append((f"lattice_{lm}_crop(m={mc})", lambda g, m=lm, c=mc: _lattice_wave_repair(g, m, c, True)))

    # EXECUTE PASS 1 (caching p0 for O(1) reuse in Pass 4!)
    out0_shape = train_pairs[0][1].shape
    pass1_p0_cache: List[Tuple[str, Callable[[np.ndarray], np.ndarray], np.ndarray]] = []
    for name, fn in d1:
        try:
            p0 = fn(train_pairs[0][0])
        except Exception:
            continue
        if p0 is None or p0.shape != out0_shape:
            continue
        if np.array_equal(p0, train_pairs[0][1]):
            ok = True
            for inp, out in train_pairs[1:]:
                try:
                    pr = fn(inp)
                except Exception:
                    ok = False
                    break
                if pr is None or pr.shape != out.shape or not np.array_equal(pr, out):
                    ok = False
                    break
            if ok:
                return name, fn
        elif name != "id" and not name.startswith("summary(1x1"):
            pass1_p0_cache.append((name, fn, p0))

    # -------------------------------------------------------------------------
    # PASS 2: STRICT MDL LEARNERS (RIGID SHIFT, STAMPS, MDL-ORDERED OBJECT ATTR, LOO CA)
    # -------------------------------------------------------------------------
    if same_shape:
        # 2a. Learned rigid translation (dr, dc)
        tr_fit = _fit_rigid_translation(train_pairs)
        if tr_fit is not None:
            dr, dc, wrap, col = tr_fit
            fn_tr = lambda g, a=dr, b=dc, w=wrap, c=col: _shift_grid(g, a, b, w, c)
            if matches_all(fn_tr):
                return f"translate({dr},{dc},wrap={wrap},c={col})", fn_tr

        # 2b. Learned 3x3 & 5x5 marker-to-stamp kernels
        for rad in (1, 2):
            st = _fit_marker_stamp_kernel(train_pairs, radius=rad)
            if st is not None:
                sc, kern, ceq = st
                fn_st = lambda g, s=sc, k=kern, e=ceq: _apply_marker_stamp(g, s, k, e)
                if matches_all(fn_st):
                    return f"marker_stamp(r={rad},src={sc},eq={ceq})", fn_st

        # 2b2. Discrete Topological Onion Peeler Depth-Recolor (object layers + concentric grid frames!)
        for gb in (False, True):
            for diag in ((False,) if gb else (False, True)):
                lmap = _fit_peel_depth_recolor(train_pairs, diag=diag, grid_border=gb)
                if lmap is not None:
                    fn_pl = lambda g, m=lmap, dg=diag, gbf=gb: _apply_peel_depth_recolor(g, m, diag=dg, grid_border=gbf)
                    if matches_all(fn_pl):
                        return f"topo_peel_recolor(border={gb},diag={diag})", fn_pl

        # 2c. Strict MDL-Ordered Object-Attribute Recoloring!
        #     Tier 1: 1-bit binary topological invariants (LOWEST MDL, zero memorization!)
        #     Tier 2: Rank / hole-count invariants
        #     Tier 3: High-cardinality area/width/height/shape_d4 (STRICT LOO-VERIFIED!)
        attr_tiers = [
            ("has_hole", False),
            ("is_rect", False),
            ("is_unique_shape", False),
            ("is_largest", False),
            ("is_smallest", False),
            ("holes", False),
            ("area_rank_desc", False),
            ("area_rank_asc", False),
            ("area", True),
            ("height", True),
            ("width", True),
            ("shape_d4", True),
        ]
        for attr, need_loo in attr_tiers:
            for diag in (False, True):
                amap = _fit_obj_attr_recolor(train_pairs, attr=attr, diag=diag, require_loo=need_loo)
                if amap is not None:
                    fn = lambda g, m=amap, a=attr, dg=diag: _apply_obj_attr_recolor(g, m, a, diag=dg, strict=False)
                    if matches_all(fn):
                        return f"recolor_by_{attr}(diag={diag})", fn

        # 2d. Strict LOO-verified Color-Equivariant 3x3 Binary Moore CA (D_4-isotropic FIRST, then raw!)
        for d4_flag in (True, False):
            m_rules = _fit_equiv_moore3x3_ca(train_pairs, d4_inv=d4_flag)
            if m_rules is not None:
                fn_m = lambda g, r=m_rules, df=d4_flag: _apply_equiv_moore3x3_ca(g, r, d4_inv=df)
                if matches_all(fn_m):
                    tag = "d4_moore3x3_ca" if d4_flag else "equiv_moore3x3_ca"
                    return f"{tag}(rules={len(m_rules)})", fn_m

        # 2e. Strict LOO-verified Exact 5-cell Cross Cellular Automaton
        ca_rules = _fit_local_cross5_ca(train_pairs)
        if ca_rules is not None:
            fn_ca = lambda g, r=ca_rules: _apply_local_cross5_ca(g, r)
            if matches_all(fn_ca):
                return f"local_cross5_ca(rules={len(ca_rules)})", fn_ca

        # 2f. First-Order Typed Relational Object-Graph Morphisms (Lock-and-Key Docking,
        #     Shape-Key Painting, Axial Marker Correspondence, Pharmacophore Stamping!)
        rm_prog = synthesize_relational_morphism(train_pairs)
        if rm_prog is not None:
            return rm_prog

    # -------------------------------------------------------------------------
    # PASS 3: DUAL RECURSIVE SELF-ABSTRACTION (GRID-QUOTIENT + OBJECT-QUOTIENT!)
    # -------------------------------------------------------------------------
    if depth == 0 and same_shape:
        # 3a. Coarse Grid-Quotient Recursion (separator lattice -> macro-grid -> lift back!)
        for c_sep in common_inp_nz:
            q_pairs = []
            ok_sep = True
            for inp, out in train_pairs:
                if not np.array_equal(inp == c_sep, out == c_sep):
                    ok_sep = False
                    break
                qi = _grid_quotient_color(inp, c_sep, "nz_mode")
                qo = _grid_quotient_color(out, c_sep, "nz_mode")
                if qi is None or qo is None or qi.shape != qo.shape or qi.size < 4:
                    ok_sep = False
                    break
                if not np.array_equal(_lift_quotient_to_grid(inp, c_sep, qo), out):
                    ok_sep = False
                    break
                q_pairs.append((qi, qo))
            if ok_sep and q_pairs:
                sub_prog = _synthesize_core(q_pairs, depth=1)
                if sub_prog is not None:
                    sub_name, sub_fn = sub_prog
                    def lift_fn(g, cs=c_sep, sf=sub_fn):
                        q = _grid_quotient_color(g, cs, "nz_mode")
                        return g.copy() if q is None else _lift_quotient_to_grid(g, cs, sf(q))
                    if matches_all(lift_fn):
                        return f"quotient_lift(sep={c_sep})[{sub_name}]", lift_fn

        # 3a2. Panel-Map Recursion (apply same SANA operator independently to every separator-grid panel!)
        for c_sep in common_inp_nz:
            p_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
            ok_pm = True
            for inp, out in train_pairs:
                if not np.array_equal(inp == c_sep, out == c_sep):
                    ok_pm = False
                    break
                r_in = _extract_separator_grid_by_color(inp, c_sep, require_equal_shape=False)
                r_out = _extract_separator_grid_by_color(out, c_sep, require_equal_shape=False)
                if r_in is None or r_out is None or r_in[0] != r_out[0] or r_in[1] != r_out[1]:
                    ok_pm = False
                    break
                for row_i, row_o in zip(r_in[2], r_out[2]):
                    for pi, po in zip(row_i, row_o):
                        if pi.size >= 4:
                            p_pairs.append((pi, po))
            if ok_pm and len(p_pairs) >= 3 and any(not np.array_equal(a, b) for a, b in p_pairs):
                sub_prog = _synthesize_core(p_pairs[:16], depth=1)
                if sub_prog is not None:
                    sub_name, sub_fn = sub_prog
                    pm_fn = lambda g, cs=c_sep, sf=sub_fn: _apply_panel_map(g, cs, sf)
                    if matches_all(pm_fn):
                        return f"panel_map(sep={c_sep})[{sub_name}]", pm_fn

        # 3a3. Recursive Color-Layer Decomposition (single active color moving/transforming on static canvas,
        #      OR every non-zero color layer transformed independently by the same minimal operator!)
        for tc in common_inp_nz[:4]:
            # Check if ALL other colors are strictly preserved unchanged between inp and out!
            if all(np.array_equal(np.where(i == tc, 0, i), np.where(o == tc, 0, o)) for i, o in train_pairs):
                layer_pairs = [(np.where(i == tc, tc, 0), np.where(o == tc, tc, 0)) for i, o in train_pairs]
                if any(not np.array_equal(a, b) for a, b in layer_pairs):
                    sub_prog = _synthesize_core(layer_pairs, depth=1)
                    if sub_prog is not None:
                        sub_name, sub_fn = sub_prog
                        cl_fn = lambda g, c=tc, sf=sub_fn: _apply_color_layer_map(g, sf, c)
                        if matches_all(cl_fn):
                            return f"color_layer(c={tc})[{sub_name}]", cl_fn

        # Multi-color simultaneous independent layer recursion (each color transformed identically!)
        if all(len({int(v) for v in np.unique(i) if v != 0}) >= 2 for i, _ in train_pairs):
            all_layer_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
            ok_ml = True
            for inp, out in train_pairs:
                ci_set = {int(v) for v in np.unique(inp) if v != 0}
                co_set = {int(v) for v in np.unique(out) if v != 0}
                if ci_set != co_set or len(ci_set) > 5:
                    ok_ml = False
                    break
                for c in sorted(ci_set):
                    all_layer_pairs.append((np.where(inp == c, c, 0), np.where(out == c, c, 0)))
            if ok_ml and len(all_layer_pairs) >= 4 and any(not np.array_equal(a, b) for a, b in all_layer_pairs):
                sub_prog = _synthesize_core(all_layer_pairs[:12], depth=1)
                if sub_prog is not None:
                    sub_name, sub_fn = sub_prog
                    ml_fn = lambda g, sf=sub_fn: _apply_color_layer_map(g, sf, None)
                    if matches_all(ml_fn):
                        return f"all_color_layers[{sub_name}]", ml_fn

        # 3a4. Fixed-Point Recursive Iteration of key local operators (f(f(...f(g)...)) = g*!)
        fp_ops = [
            p for p in d1
            if any(p[0].startswith(k) for k in ("connect_aligned", "fill_holes", "bbox_fill", "attract_dots", "pair_rays", "sym_repair", "axis_mirror", "recolor_by_marker"))
        ][:28]
        for fname, ffn in fp_ops:
            fp_fn = lambda g, f=ffn: _apply_fixpoint(g, f, max_iters=10)
            if matches_all(fp_fn):
                return f"fixpoint({fname})", fp_fn

        # 3a5. Residual Overlay Synthesis for only_add tasks: out = where(inp != 0, inp, f(inp))
        if all(np.all((i == 0) | (i == o)) for i, o in train_pairs):
            for rname, rfn, _ in pass1_p0_cache[:60]:
                ov_fn = lambda g, f=rfn: np.where(g != 0, g, f(g))
                if matches_all(ov_fn):
                    return f"overlay_add({rname})", ov_fn

        # 3b. Fine Object-Quotient Recursion (map local SANA operator over each component's bbox!)
        for diag, mc in ((False, False), (False, True), (True, True)):
            obj_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
            ok_obj = True
            for inp, out in train_pairs:
                comps = _components(inp, bg=0, diag=diag, multicolor=mc)
                valid_c = []
                for _, pts in comps:
                    rs = [p[0] for p in pts]
                    cs = [p[1] for p in pts]
                    r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
                    if (r1 - r0 + 1) >= 2 or (c1 - c0 + 1) >= 2:
                        valid_c.append((r0, r1, c0, c1, pts))
                if len(valid_c) < 2 or len(valid_c) > 16:
                    ok_obj = False
                    break
                # Verify bounding boxes are disjoint and all diffs lie inside component bboxes
                covered = np.zeros_like(inp, dtype=bool)
                for r0, r1, c0, c1, pts in valid_c:
                    if np.any(covered[r0 : r1 + 1, c0 : c1 + 1]):
                        ok_obj = False
                        break
                    covered[r0 : r1 + 1, c0 : c1 + 1] = True
                    sub_in = _extract_patch(inp, pts, bg=0)
                    sub_out = out[r0 : r1 + 1, c0 : c1 + 1].copy()
                    obj_pairs.append((sub_in, sub_out))
                if not ok_obj or np.any((inp != out) & (~covered)):
                    ok_obj = False
                    break
            if ok_obj and len(obj_pairs) >= 3 and any(not np.array_equal(a, b) for a, b in obj_pairs):
                # Quick local D_4 + symmetry/topology check on object patches (depth=1)
                sub_prog = _synthesize_core(obj_pairs[:12], depth=1)
                if sub_prog is not None:
                    sub_name, sub_fn = sub_prog
                    map_fn = lambda g, sf=sub_fn, dg=diag, m=mc: _apply_object_local_map(g, sf, dg, m)
                    if matches_all(map_fn):
                        return f"object_map(d={int(diag)},mc={int(mc)})[{sub_name}]", map_fn

    # -------------------------------------------------------------------------
    # PASS 4: CACHED DEPTH-1 + EXACT COLOR BIJECTION (FAST O(1) SHAPE-PRUNED!)
    # -------------------------------------------------------------------------
    for name, fn, p0 in pass1_p0_cache:
        try:
            trans = [(p0, train_pairs[0][1])]
            ok_sh = True
            for inp, out in train_pairs[1:]:
                pr = fn(inp)
                if pr is None or pr.shape != out.shape:
                    ok_sh = False
                    break
                trans.append((pr, out))
            if not ok_sh:
                continue
        except Exception:
            continue
        cmap = _fit_color_map(trans)
        if cmap is not None:
            cand = lambda g, f=fn, cm=cmap: _apply_cmap(f(g), cm)
            if matches_all(cand):
                return f"recolor({name})", cand

    # -------------------------------------------------------------------------
    # PASS 5: DEPTH-2 COMPOSITION (+ OPTIONAL COLOR BIJECTION, SHAPE-PRUNED!)
    # -------------------------------------------------------------------------
    stage1_prefixes = (
        "crop_", "remove_empty_lines", "extract_enclosed", "obj4(", "obj8(", "mobj(",
        "panels[", "quotient(", "var_panel(", "subregion(", "rot", "flip", "trans", "antitrans",
        "gravity(", "rigid_gravity(", "filter4(", "filter8(", "color_stat(", "dedup_", "min_period_tile",
        "fill_holes", "peel_", "connect_aligned",
    )
    stage2_prefixes = (
        "rot", "flip", "trans", "antitrans", "tile(", "tile_repeat", "tile_alt_mirror", "upscale(", "downscale_",
        "crop_", "remove_empty_lines", "subregion(", "kronecker_", "gravity(", "fill_holes",
        "hollow_", "peel_", "outline", "connect_aligned", "periodic_extend", "sym_repair",
        "lattice_", "pad_extend", "collapse_stripes", "broadcast_", "morph(",
    )
    stage1 = [p for p in d1 if any(p[0].startswith(k) for k in stage1_prefixes)][:65]
    stage2 = [p for p in d1 if any(p[0].startswith(k) for k in stage2_prefixes)][:70]

    # Collect monotone-progress Depth-2 beam states for Pass 6 (Depth-3 Backward-Forward Beam!)
    beam_d2: List[Tuple[float, str, Callable[[np.ndarray], np.ndarray], List[np.ndarray]]] = []
    base_sim = float(np.mean([
        float(np.mean(i == o)) if i.shape == o.shape else 0.0 for i, o in train_pairs
    ]))

    for n1, f1 in stage1:
        try:
            inter = [f1(inp) for inp, _ in train_pairs]
        except Exception:
            continue
        if any(m is None or m.size == 0 for m in inter):
            continue
        if all(np.array_equal(m, inp) for m, (inp, _) in zip(inter, train_pairs)):
            continue
        for n2, f2 in stage2:
            if n1 == n2:
                continue
            try:
                p0 = f2(inter[0])
            except Exception:
                continue
            if p0 is None or p0.size == 0:
                continue
            if p0.shape != out0_shape:
                continue
            if np.array_equal(p0, train_pairs[0][1]):
                ok = True
                for mid, (_, out) in zip(inter[1:], train_pairs[1:]):
                    try:
                        pred = f2(mid)
                    except Exception:
                        ok = False
                        break
                    if pred is None or pred.shape != out.shape or not np.array_equal(pred, out):
                        ok = False
                        break
                if ok:
                    return f"{n2}({n1})", (lambda g, a=f1, b=f2: b(a(g)))
            else:
                try:
                    preds = [p0] + [f2(mid) for mid in inter[1:]]
                except Exception:
                    continue
                if all(pr is not None and pr.shape == out.shape for pr, (_, out) in zip(preds, train_pairs)):
                    cmap = _fit_color_map([(pr, out) for pr, (_, out) in zip(preds, train_pairs)])
                    if cmap is not None and not (out0_shape == (1, 1)):
                        cand = lambda g, a=f1, b=f2, cm=cmap: _apply_cmap(b(a(g)), cm)
                        if matches_all(cand):
                            return f"recolor({n2}({n1}))", cand
                    # Score monotone pixel agreement for Depth-3 beam expansion!
                    if depth == 0:
                        sim = float(np.mean([float(np.mean(pr == out)) for pr, (_, out) in zip(preds, train_pairs)]))
                        if sim > max(base_sim + 0.04, 0.72):
                            beam_d2.append((sim, f"{n2}({n1})", (lambda g, a=f1, b=f2: b(a(g))), preds))

    # -------------------------------------------------------------------------
    # PASS 6: MONOTONE DEPTH-3 BACKWARD-FORWARD BEAM COMPOSER (STRICT MDL!)
    # -------------------------------------------------------------------------
    if depth == 0 and beam_d2:
        beam_d2.sort(key=lambda x: x[0], reverse=True)
        # Keep top-10 distinct monotone-progress Depth-2 states
        seen_sigs = set()
        top_beam = []
        for sim, bname, bfn, bpreds in beam_d2:
            sig = bpreds[0].tobytes()
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            top_beam.append((bname, bfn, bpreds))
            if len(top_beam) >= 10:
                break
        stage3 = [p for p in stage2 if p[0].startswith(("rot", "flip", "trans", "fill_holes", "hollow_", "peel_", "outline", "connect_aligned", "gravity(", "sym_repair", "crop_", "tile("))][:35]
        for bname, bfn, bpreds in top_beam:
            for n3, f3 in stage3:
                try:
                    p0 = f3(bpreds[0])
                except Exception:
                    continue
                if p0 is None or p0.shape != out0_shape:
                    continue
                if np.array_equal(p0, train_pairs[0][1]):
                    ok = True
                    for mid, (_, out) in zip(bpreds[1:], train_pairs[1:]):
                        try:
                            pr = f3(mid)
                        except Exception:
                            ok = False
                            break
                        if pr is None or pr.shape != out.shape or not np.array_equal(pr, out):
                            ok = False
                            break
                    if ok:
                        return f"{n3}({bname})", (lambda g, a=bfn, b=f3: b(a(g)))

    return None


def synthesize_sana_arc_program(
    train_pairs: List[Tuple[np.ndarray, np.ndarray]],
) -> Optional[Tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """
    Top-level SANA v3 Pure-MDL Synthesizer with Gauge Canonicalization (`bg <-> 0`).
    ZERO access to test grids; returns shortest exact MDL program or None.
    """
    no_zeros_anywhere = all(np.all(inp != 0) for inp, _ in train_pairs)
    modal_bgs = [_detect_modal_bg(inp) for inp, _ in train_pairs]
    border_bgs = [_detect_border_bg(inp) for inp, _ in train_pairs]
    cand_global_bgs = []
    if len(set(modal_bgs)) == 1 and modal_bgs[0] != 0:
        cand_global_bgs.append(modal_bgs[0])
    if len(set(border_bgs)) == 1 and border_bgs[0] != 0 and border_bgs[0] not in cand_global_bgs:
        cand_global_bgs.append(border_bgs[0])

    # When 0 is absent from all inputs, canonicalize the true non-zero background gauge FIRST!
    if no_zeros_anywhere and cand_global_bgs:
        for bg in cand_global_bgs:
            canon_pairs = [(_swap_colors(inp, 0, bg), _swap_colors(out, 0, bg)) for inp, out in train_pairs]
            sub = _synthesize_core(canon_pairs, depth=0)
            if sub is not None:
                sname, sfn = sub
                return f"bg_gauge({bg})[{sname}]", (lambda g, b=bg, f=sfn: _swap_colors(f(_swap_colors(g, 0, b)), 0, b))

    res = _synthesize_core(train_pairs, depth=0)
    if res is not None:
        return res

    if not no_zeros_anywhere:
        for bg in cand_global_bgs:
            canon_pairs = [(_swap_colors(inp, 0, bg), _swap_colors(out, 0, bg)) for inp, out in train_pairs]
            sub = _synthesize_core(canon_pairs, depth=0)
            if sub is not None:
                sname, sfn = sub
                return f"bg_gauge({bg})[{sname}]", (lambda g, b=bg, f=sfn: _swap_colors(f(_swap_colors(g, 0, b)), 0, b))

    if any(b != 0 for b in modal_bgs) and len(set(modal_bgs)) > 1:
        canon_pairs = [
            (_swap_colors(inp, 0, b), _swap_colors(out, 0, b))
            for (inp, out), b in zip(train_pairs, modal_bgs)
        ]
        sub = _synthesize_core(canon_pairs, depth=0)
        if sub is not None:
            sname, sfn = sub
            def dyn_gauge(g, f=sfn):
                b = _detect_modal_bg(g)
                return _swap_colors(f(_swap_colors(g, 0, b)), 0, b)
            return f"local_bg_gauge[{sname}]", dyn_gauge

    return None
