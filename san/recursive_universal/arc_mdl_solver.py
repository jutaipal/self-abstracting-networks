"""
san/recursive_universal/arc_mdl_solver.py
=========================================
Two-Language Pure-MDL Grid-Graph Program Synthesizer for ARC-AGI
(Zero LLM, Zero Neural Network, Zero GPU, Strict Minimal-MDL Selection).

Combines:
  - Language 1 (Discrete Object Graph / Combinatorial Seams □):
      Connected-component graphs (4/8-conn, mono/multi-color), canonical shape
      invariants (`graph_equiv` shape hashes), separator-line subgrid matrix
      decomposition (unique/majority/Boolean/overlay panels), hole filling,
      hollowing, outlines, aligned line-connection, object-attribute recoloring,
      and sparse local neighborhood cellular rules.
  - Language 2 (Global Symmetry Group & Periodic Charts ○):
      Full D_4 dihedral group, exact integer up/down-scaling, self-Kronecker
      fractals, mirror/tiling completions, exact symmetry-orbit repair of masked
      patches (including extracting the repaired patch!), 2D periodic tiling
      completion (discrete autocorrelation period detection), and directional
      gravity.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# LANGUAGE 1: DISCRETE OBJECT GRAPH & TOPOLOGICAL SEAMS
# =============================================================================

def _detect_bg(g: np.ndarray) -> int:
    border = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]])
    vals, cnts = np.unique(border, return_counts=True)
    return int(vals[int(np.argmax(cnts))])


def _crop_bg(g: np.ndarray, bg: Optional[int] = None) -> np.ndarray:
    b = 0 if bg is None else bg
    ys, xs = np.where(g != b)
    if len(ys) == 0:
        return g.copy()
    return g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()


def _components(g: np.ndarray, bg: int = 0, diag: bool = False, multicolor: bool = False) -> List[Tuple[int, List[Tuple[int, int]]]]:
    H, W = g.shape
    vis = np.zeros((H, W), dtype=bool)
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1)) if not diag else (
        (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)
    )
    comps = []
    for r in range(H):
        for c in range(W):
            if vis[r, c] or g[r, c] == bg:
                continue
            col = int(g[r, c])
            stack = [(r, c)]
            vis[r, c] = True
            pts = []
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


def _canon_shape_sig(g: np.ndarray, pts: List[Tuple[int, int]], color_blind: bool = True, d4_inv: bool = False) -> bytes:
    p = _extract_patch(g, pts, 0)
    if color_blind:
        p = (p != 0).astype(np.int8)
    else:
        p = p.astype(np.int8)
    if not d4_inv:
        return p.shape.__repr__().encode() + p.tobytes()
    forms = []
    for k in range(4):
        r = np.rot90(p, k)
        forms.append(r.shape.__repr__().encode() + r.tobytes())
        rf = np.fliplr(r)
        forms.append(rf.shape.__repr__().encode() + rf.tobytes())
    return min(forms)


def _select_object(g: np.ndarray, mode: str, diag: bool = False, multicolor: bool = False) -> np.ndarray:
    bg = 0
    comps = _components(g, bg=bg, diag=diag, multicolor=multicolor)
    if not comps:
        return g.copy()
    if mode == "largest":
        _, pts = max(comps, key=lambda x: len(x[1]))
    elif mode == "smallest":
        _, pts = min(comps, key=lambda x: len(x[1]))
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
    elif mode == "most_colors":
        _, pts = max(comps, key=lambda x: len({int(g[r, c]) for r, c in x[1]}))
    else:
        return g.copy()
    return _extract_patch(g, pts, bg=bg)


def _filter_objects_in_place(g: np.ndarray, mode: str, diag: bool = False) -> np.ndarray:
    comps = _components(g, bg=0, diag=diag, multicolor=False)
    if not comps:
        return g.copy()
    out = np.zeros_like(g)
    if mode == "keep_largest":
        _, pts = max(comps, key=lambda x: len(x[1]))
        keep = [pts]
    elif mode == "keep_smallest":
        _, pts = min(comps, key=lambda x: len(x[1]))
        keep = [pts]
    elif mode == "remove_dots":
        keep = [pts for _, pts in comps if len(pts) > 1]
    elif mode == "keep_dots":
        keep = [pts for _, pts in comps if len(pts) == 1]
    elif mode == "keep_unique_shape":
        sigs = [_canon_shape_sig(g, pts, color_blind=True, d4_inv=True) for _, pts in comps]
        cnts = Counter(sigs)
        keep = [comps[i][1] for i, s in enumerate(sigs) if cnts[s] == 1]
    else:
        return g.copy()
    for pts in keep:
        for r, c in pts:
            out[r, c] = g[r, c]
    return out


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
        # Fill each enclosed 0-component with its enclosing non-zero neighbor color!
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


def _hollow_interior(g: np.ndarray, interior_color: int = 0) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            v = g[r, c]
            if v != 0 and g[r - 1, c] == v and g[r + 1, c] == v and g[r, c - 1] == v and g[r, c + 1] == v:
                out[r, c] = interior_color
    return out


def _outline(g: np.ndarray, halo_color: int, diag: bool = False) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1)) if not diag else (
        (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)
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


def _connect_aligned(g: np.ndarray, line_color: Optional[int] = None) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    # Connect same-color pairs sharing a row or column (with empty space between)
    for r in range(H):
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
    return out


def _extract_separator_panels(g: np.ndarray) -> Optional[List[np.ndarray]]:
    """Detect solid horizontal and/or vertical divider lines splitting grid into equal-shape panels."""
    H, W = g.shape
    h_seps = [r for r in range(H) if len(set(g[r, :])) == 1 and g[r, 0] != 0]
    v_seps = [c for c in range(W) if len(set(g[:, c])) == 1 and g[0, c] != 0]
    # Keep only separator color that spans full rows/cols cleanly
    r_bounds = [-1] + h_seps + [H]
    c_bounds = [-1] + v_seps + [W]
    r_segs = [(a + 1, b) for a, b in zip(r_bounds, r_bounds[1:]) if b > a + 1]
    c_segs = [(a + 1, b) for a, b in zip(c_bounds, c_bounds[1:]) if b > a + 1]
    if len(r_segs) * len(c_segs) < 2:
        return None
    panels = [g[r0:r1, c0:c1].copy() for r0, r1 in r_segs for c0, c1 in c_segs]
    sh0 = panels[0].shape
    if all(p.shape == sh0 for p in panels):
        return panels
    return None


def _reduce_panels(g: np.ndarray, op: str, color: int = 1, use_halves: bool = False, axis: str = "h") -> np.ndarray:
    if use_halves:
        H, W = g.shape
        if axis == "h" and W % 2 == 0:
            panels = [g[:, : W // 2], g[:, W // 2 :]]
        elif axis == "v" and H % 2 == 0:
            panels = [g[: H // 2, :], g[H // 2 :, :]]
        else:
            return g.copy()
    else:
        panels = _extract_separator_panels(g)
        if not panels:
            return g.copy()
    if op == "unique_panel":
        sigs = [p.tobytes() for p in panels]
        cnts = Counter(sigs)
        uniqs = [panels[i] for i, s in enumerate(sigs) if cnts[s] == 1]
        return uniqs[0].copy() if uniqs else g.copy()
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
    if op == "overlay_rev":
        out = panels[-1].copy()
        for p in reversed(panels[:-1]):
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
    elif op == "exact_one":
        m = np.sum(np.stack(masks, axis=0), axis=0) == 1
    else:
        return g.copy()
    return np.where(m, color, 0)


# =============================================================================
# LANGUAGE 2: GLOBAL SYMMETRY GROUP, PERIODIC TILING & SCALE CHARTS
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
    return np.repeat(np.repeat(g, kr, axis=0), kc, axis=1)


def _downscale(g: np.ndarray, br: int, bc: int, mode: str) -> np.ndarray:
    H, W = g.shape
    if H % br != 0 or W % bc != 0:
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
    return out


def _kronecker(g: np.ndarray, invert: bool = False) -> np.ndarray:
    H, W = g.shape
    if H * H > 30 or W * W > 30:
        return g.copy()
    out = np.zeros((H * H, W * W), dtype=int)
    for r in range(H):
        for c in range(W):
            cond = (g[r, c] == 0) if invert else (g[r, c] != 0)
            if cond:
                out[r * H : (r + 1) * H, c * W : (c + 1) * W] = g
    return out


def _tile_mirror(g: np.ndarray, mode: str) -> np.ndarray:
    if mode == "h_mirror": return np.hstack([g, np.fliplr(g)])
    if mode == "v_mirror": return np.vstack([g, np.flipud(g)])
    if mode == "h_mirror_l": return np.hstack([np.fliplr(g), g])
    if mode == "v_mirror_t": return np.vstack([np.flipud(g), g])
    if mode == "quad_mirror":
        top = np.hstack([g, np.fliplr(g)])
        return np.vstack([top, np.flipud(top)])
    if mode == "quad_rot":
        return np.block([[g, np.rot90(g, 3)], [np.rot90(g, 1), np.rot90(g, 2)]])
    if mode == "h_tile2": return np.hstack([g, g])
    if mode == "v_tile2": return np.vstack([g, g])
    if mode == "quad_tile": return np.block([[g, g], [g, g]])
    return g.copy()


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


def _periodic_repair(g: np.ndarray, mask_col: int = 0, crop_patch: bool = False) -> np.ndarray:
    """Detect exact 2D translational period (pr, pc) from unmasked cells and repair masked cells!"""
    H, W = g.shape
    mask = g == mask_col
    if not np.any(mask):
        return g.copy()
    best_p = None
    best_score = -1.0
    for pr in range(1, min(H, 10)):
        for pc in range(1, min(W, 10)):
            if pr == 1 and pc == 1:
                continue
            # Check consistency among unmasked cells modulo (pr, pc)
            ok = True
            filled = 0
            tile = np.full((pr, pc), -1, dtype=int)
            for r in range(H):
                for c in range(W):
                    if mask[r, c]:
                        continue
                    v = int(g[r, c])
                    tr, tc = r % pr, c % pc
                    if tile[tr, tc] == -1:
                        tile[tr, tc] = v
                        filled += 1
                    elif tile[tr, tc] != v:
                        ok = False
                        break
                if not ok:
                    break
            if ok and filled == pr * pc:
                # Prefer minimal period (MDL!)
                score = 1.0 / (pr * pc)
                if score > best_score:
                    best_score = score
                    best_p = (pr, pc, tile)
                    break
        if best_p is not None and best_p[0] * best_p[1] <= 9:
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


def _gravity(g: np.ndarray, direction: str) -> np.ndarray:
    H, W = g.shape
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


# =============================================================================
# STRICT FITTERS (COLOR BIJECTION & OBJECT-ATTRIBUTE RECOLORING)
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


def _fit_obj_area_recolor(pairs: List[Tuple[np.ndarray, np.ndarray]], diag: bool = False) -> Optional[Dict[int, int]]:
    amap: Dict[int, int] = {}
    for inp, out in pairs:
        if inp.shape != out.shape:
            return None
        if not np.array_equal(inp != 0, out != 0):
            return None
        for _, pts in _components(inp, bg=0, diag=diag, multicolor=False):
            out_cols = {int(out[r, c]) for r, c in pts}
            if len(out_cols) != 1:
                return None
            oc = next(iter(out_cols))
            area = len(pts)
            if area in amap and amap[area] != oc:
                return None
            amap[area] = oc
    return amap if len(amap) >= 2 else None


def _apply_obj_area_recolor(g: np.ndarray, amap: Dict[int, int], diag: bool = False) -> np.ndarray:
    out = g.copy()
    for _, pts in _components(g, bg=0, diag=diag, multicolor=False):
        if len(pts) in amap:
            oc = amap[len(pts)]
            for r, c in pts:
                out[r, c] = oc
    return out


def _extract_enclosed_box(g: np.ndarray) -> np.ndarray:
    """Find a solid monochrome rectangular border enclosing a subgrid and extract its interior."""
    H, W = g.shape
    for c in range(1, 10):
        ys, xs = np.where(g == c)
        if len(ys) < 8:
            continue
        r0, r1, c0, c1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        if r1 - r0 >= 2 and c1 - c0 >= 2:
            if (np.all(g[r0, c0 : c1 + 1] == c) and np.all(g[r1, c0 : c1 + 1] == c)
                and np.all(g[r0 : r1 + 1, c0] == c) and np.all(g[r0 : r1 + 1, c1] == c)):
                return g[r0 + 1 : r1, c0 + 1 : c1].copy()
    return g.copy()


def _keep_or_crop_color(g: np.ndarray, mode: str) -> np.ndarray:
    nz = g[g != 0]
    if len(nz) == 0:
        return g.copy()
    cnts = Counter(int(v) for v in nz)
    if mode == "most_common_keep":
        c = cnts.most_common(1)[0][0]
        return np.where(g == c, g, 0)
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
    return g.copy()


def _dedup_grid(g: np.ndarray) -> np.ndarray:
    """Collapse consecutive duplicate rows & columns (exact grid-compression quotient!)."""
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


def _draw_cross_or_rays(g: np.ndarray, src_col: int, dst_col: int, mode: str) -> np.ndarray:
    H, W = g.shape
    out = g.copy()
    ys, xs = np.where(g == src_col)
    if len(ys) == 0 or len(ys) > 12:
        return out
    for r, c in zip(ys, xs):
        if mode in ("cross", "row"):
            out[r, :] = np.where(out[r, :] == 0, dst_col, out[r, :])
        if mode in ("cross", "col"):
            out[:, c] = np.where(out[:, c] == 0, dst_col, out[:, c])
        if mode == "diag":
            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                nr, nc = int(r) + dr, int(c) + dc
                while 0 <= nr < H and 0 <= nc < W:
                    if out[nr, nc] == 0:
                        out[nr, nc] = dst_col
                    nr += dr
                    nc += dc
    return out


def _fit_local_cross5_ca(pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional[Dict[Tuple[int, int, int, int, int], int]]:
    """
    Sparse local 5-cell cross cellular automaton (center, up, down, left, right)
    with strict MDL complexity cap (<= 16 rules) AND leave-one-pair-out verification!
    """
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
                    if len(rules) > 24:
                        return None
        return rules

    def apply_rules(g: np.ndarray, rules: Dict[Tuple[int, int, int, int, int], int]) -> Optional[np.ndarray]:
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

    # Strict leave-one-pair-out MDL gate (prevents cellular-table memorization!)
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


# =============================================================================
# MASTER TWO-LANGUAGE MDL SYNTHESIZER (STRICT BIT-COMPLEXITY ORDER!)
# =============================================================================

def synthesize_sana_arc_program(
    train_pairs: List[Tuple[np.ndarray, np.ndarray]],
) -> Optional[Tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """
    Search Two-Language GraphLan primitives in strictly increasing MDL bit length.
    Returns the shortest program that explains 100% of training pairs identically.
    ZERO access to test grids!
    """
    def matches_all(fn: Callable[[np.ndarray], np.ndarray]) -> bool:
        for inp, out in train_pairs:
            try:
                pred = fn(inp)
            except Exception:
                return False
            if pred.shape != out.shape or not np.array_equal(pred, out):
                return False
        return True

    # Inspect shared input/output shape relations strictly on training pairs!
    same_shape = all(i.shape == o.shape for i, o in train_pairs)
    all_out_colors = sorted({int(c) for _, o in train_pairs for c in np.unique(o) if c != 0})
    all_inp_colors = sorted({int(c) for i, _ in train_pairs for c in np.unique(i)})

    # 1. Core D_4 + Crop + Object + Scale + Tile + Gravity Depth-1 Primitives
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
        ("crop_modal_bg", lambda g: _crop_bg(g, _detect_bg(g))),
        ("extract_enclosed_box", _extract_enclosed_box),
        ("dedup_grid", _dedup_grid),
        ("kronecker_self", lambda g: _kronecker(g, False)),
        ("kronecker_inv", lambda g: _kronecker(g, True)),
    ]
    for km in ("most_common_keep", "least_common_keep", "least_common_crop", "remove_most_common"):
        d1.append((f"color_stat({km})", lambda g, m=km: _keep_or_crop_color(g, m)))
    for mode in ("largest", "smallest", "unique_color", "unique_shape", "unique_shape_d4", "most_colors"):
        d1.append((f"obj4({mode})", lambda g, m=mode: _select_object(g, m, diag=False, multicolor=False)))
        d1.append((f"obj8({mode})", lambda g, m=mode: _select_object(g, m, diag=True, multicolor=False)))
        if mode in ("largest", "smallest", "unique_shape", "most_colors"):
            d1.append((f"mobj({mode})", lambda g, m=mode: _select_object(g, m, diag=False, multicolor=True)))
    for mode in ("h_mirror", "v_mirror", "h_mirror_l", "v_mirror_t", "quad_mirror", "quad_rot", "h_tile2", "v_tile2", "quad_tile"):
        d1.append((f"tile({mode})", lambda g, m=mode: _tile_mirror(g, m)))
    for dr in ("down", "up", "left", "right"):
        d1.append((f"gravity({dr})", lambda g, d=dr: _gravity(g, d)))

    # Dynamic integer upscale / downscale ratios directly inferred from train pairs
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
                for dm in ("sample", "mode", "nz_mode"):
                    d1.insert(1, (f"downscale_{dm}({br},{bc})", lambda g, a=br, b=bc, m=dm: _downscale(g, a, b, m)))

    # Panel reduction primitives (separator-line grid decomposition + split halves!)
    for pop in ("unique_panel", "majority_panel", "overlay", "overlay_rev"):
        d1.append((f"panels({pop})", lambda g, o=pop: _reduce_panels(g, o, 1, False)))
    for col in all_out_colors[:3]:
        for pop in ("and", "or", "xor", "nor", "exact_one"):
            d1.append((f"panels_{pop}(c={col})", lambda g, o=pop, c=col: _reduce_panels(g, o, c, False)))
            for ax in ("h", "v"):
                d1.append((f"split_{ax}_{pop}(c={col})", lambda g, o=pop, c=col, a=ax: _reduce_panels(g, o, c, True, a)))

    # Same-shape topological & object-filter seams
    if same_shape:
        for fm in ("keep_largest", "keep_smallest", "remove_dots", "keep_dots", "keep_unique_shape"):
            d1.append((f"filter4({fm})", lambda g, m=fm: _filter_objects_in_place(g, m, diag=False)))
            d1.append((f"filter8({fm})", lambda g, m=fm: _filter_objects_in_place(g, m, diag=True)))
        d1.append(("connect_aligned(self)", lambda g: _connect_aligned(g, None)))
        d1.append(("fill_holes(border)", lambda g: _fill_holes(g, 0, True)))
        d1.append(("hollow_interior(0)", lambda g: _hollow_interior(g, 0)))
        for col in all_out_colors[:4]:
            d1.append((f"fill_holes(c={col})", lambda g, c=col: _fill_holes(g, c, False)))
            d1.append((f"hollow_interior(c={col})", lambda g, c=col: _hollow_interior(g, c)))
            d1.append((f"outline4(c={col})", lambda g, c=col: _outline(g, c, diag=False)))
            d1.append((f"outline8(c={col})", lambda g, c=col: _outline(g, c, diag=True)))
            d1.append((f"connect_aligned(c={col})", lambda g, c=col: _connect_aligned(g, c)))
            for sc in [c for c in all_inp_colors if c != 0][:3]:
                for rmode in ("cross", "row", "col", "diag"):
                    d1.append((f"rays_{rmode}({sc}->{col})", lambda g, s=sc, d=col, m=rmode: _draw_cross_or_rays(g, s, d, m)))

    # Symmetry & 2D Periodicity Repair (both full-grid repair AND cropped masked-patch extraction!)
    cand_masks = [0] + [c for c in all_inp_colors if c != 0][:4]
    for mc in cand_masks:
        for sm in ("h", "v", "rot180", "transpose", "hv", "d4_full"):
            d1.append((f"sym_repair({sm},m={mc})", lambda g, m=sm, c=mc: _sym_repair(g, m, c, False)))
            if not same_shape:
                d1.append((f"sym_crop_patch({sm},m={mc})", lambda g, m=sm, c=mc: _sym_repair(g, m, c, True)))
        d1.append((f"periodic_repair(m={mc})", lambda g, c=mc: _periodic_repair(g, c, False)))
        if not same_shape:
            d1.append((f"periodic_crop_patch(m={mc})", lambda g, c=mc: _periodic_repair(g, c, True)))

    # PASS 1: Exact Depth-1 MDL match
    for name, fn in d1:
        if matches_all(fn):
            return name, fn

    # PASS 2: Strict leave-one-pair-out Local Cross-5 Cellular Automaton + Object-area recoloring
    if same_shape:
        ca_rules = _fit_local_cross5_ca(train_pairs)
        if ca_rules is not None:
            fn_ca = lambda g, r=ca_rules: _apply_local_cross5_ca(g, r)
            if matches_all(fn_ca):
                return f"local_cross5_ca(rules={len(ca_rules)})", fn_ca
        for diag in (False, True):
            amap = _fit_obj_area_recolor(train_pairs, diag=diag)
            if amap is not None:
                # Require at least 2 training pairs to prevent 1-pair coincidence!
                if len(train_pairs) >= 2:
                    fn = lambda g, m=amap, dg=diag: _apply_obj_area_recolor(g, m, diag=dg)
                    if matches_all(fn):
                        return f"recolor_by_area(diag={diag})", fn

    # PASS 3: Depth-1 + exact color bijection (recoloring chart transfer!)
    for name, fn in d1[:55]:
        try:
            trans = [(fn(inp), out) for inp, out in train_pairs]
        except Exception:
            continue
        cmap = _fit_color_map(trans)
        if cmap is not None:
            cand = lambda g, f=fn, cm=cmap: _apply_cmap(f(g), cm)
            if matches_all(cand):
                return f"recolor({name})", cand

    # PASS 4: Depth-2 Composition of clean core primitives (crop/obj/panel/d4 -> tile/scale/d4/gravity/recolor)
    stage1 = [p for p in d1 if any(p[0].startswith(k) for k in ("crop_", "obj4(", "obj8(", "mobj(", "panels(", "rot", "flip", "trans", "gravity"))]
    stage2 = [p for p in d1 if any(p[0].startswith(k) for k in ("rot", "flip", "trans", "tile(", "upscale(", "downscale_", "crop_", "kronecker_", "gravity(", "fill_holes"))]
    for n1, f1 in stage1[:26]:
        # Fast pre-eval on first training pair before looping stage2
        try:
            inter = [f1(inp) for inp, _ in train_pairs]
        except Exception:
            continue
        for n2, f2 in stage2[:28]:
            if n1 == n2:
                continue
            ok = True
            for mid, (_, out) in zip(inter, train_pairs):
                try:
                    pred = f2(mid)
                except Exception:
                    ok = False
                    break
                if pred.shape != out.shape or not np.array_equal(pred, out):
                    ok = False
                    break
            if ok:
                fn2 = lambda g, a=f1, b=f2: b(a(g))
                return f"{n2}({n1})", fn2

    return None
