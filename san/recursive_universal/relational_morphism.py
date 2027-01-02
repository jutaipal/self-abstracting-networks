"""
san/recursive_universal/relational_morphism.py
==============================================
First-Order Typed Relational Object-Graph Morphism & Lock-and-Key Docking Engine
for SANA / KAEL (`□ ⋈ ○`).

Unified abstraction serving BOTH:
  - Discrete visual/structural reasoning (`ARC-AGI`: shape-matched docking into
    cavities, key-to-target attribute transfer, axial marker-to-object coloring
    & attraction, multicolor pharmacophore/anchor stamping, legend-box matching), AND
  - Molecular & structural chemistry (typed contact/pocket-ligand lock-and-key
    complementarity matching under D_4/rigid congruence!).

Every morphism program has explicit first-order form:
    ∀ o_i ∈ Targets, ∃ o_j ∈ Keys : R(o_i, o_j)  ⇒  Action(o_i, o_j)
and is strictly audited across ALL training pairs (zero test-grid peeking!).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TypedObject:
    """First-order typed object node extracted from a discrete grid/graph."""
    oid: int
    color: int                          # dominant or single color (-1 if multicolor)
    pts: List[Tuple[int, int]]          # global (r, c) coordinates
    r0: int
    r1: int
    c0: int
    c1: int
    patch: np.ndarray                   # cropped bounding-box patch
    area: int
    holes: int
    is_multicolor: bool
    rigid_sig: bytes
    d4_sig: bytes
    palette: Tuple[int, ...]


def _d4(p: np.ndarray, k: int) -> np.ndarray:
    if k == 0: return p.copy()
    if k == 1: return np.rot90(p, 1)
    if k == 2: return np.rot90(p, 2)
    if k == 3: return np.rot90(p, 3)
    if k == 4: return np.fliplr(p)
    if k == 5: return np.flipud(p)
    if k == 6: return p.T.copy()
    return np.rot90(p, 2).T.copy()


def _count_holes(p: np.ndarray) -> int:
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


def extract_typed_objects(
    g: np.ndarray, bg: int = 0, diag: bool = False, multicolor: bool = False
) -> List[TypedObject]:
    """Lift a raw grid into a typed relational object graph."""
    H, W = g.shape
    vis = np.zeros((H, W), dtype=bool)
    dirs = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if not diag
        else ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    )
    objs: List[TypedObject] = []
    oid = 0
    for r in range(H):
        for c in range(W):
            if vis[r, c] or g[r, c] == bg:
                continue
            col0 = int(g[r, c])
            st = [(r, c)]
            vis[r, c] = True
            pts: List[Tuple[int, int]] = []
            while st:
                cr, cc = st.pop()
                pts.append((cr, cc))
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc]:
                        if (multicolor and g[nr, nc] != bg) or (not multicolor and g[nr, nc] == col0):
                            vis[nr, nc] = True
                            st.append((nr, nc))
            rs = [p[0] for p in pts]
            cs = [p[1] for p in pts]
            r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
            patch = np.full((r1 - r0 + 1, c1 - c0 + 1), bg, dtype=int)
            cols_seen = set()
            for pr, pc in pts:
                v = int(g[pr, pc])
                patch[pr - r0, pc - c0] = v
                cols_seen.add(v)
            pbin = (patch != bg).astype(np.int8)
            rsig = pbin.shape.__repr__().encode() + pbin.tobytes()
            d4_forms = [(_d4(pbin, k).shape.__repr__().encode() + _d4(pbin, k).tobytes()) for k in range(8)]
            objs.append(
                TypedObject(
                    oid=oid,
                    color=col0 if len(cols_seen) == 1 else -1,
                    pts=pts,
                    r0=r0, r1=r1, c0=c0, c1=c1,
                    patch=patch,
                    area=len(pts),
                    holes=_count_holes(pbin),
                    is_multicolor=(len(cols_seen) > 1),
                    rigid_sig=rsig,
                    d4_sig=min(d4_forms),
                    palette=tuple(sorted(cols_seen)),
                )
            )
            oid += 1
    return objs


# =============================================================================
# MORPHISM 1: LOCK-AND-KEY POCKET DOCKING (CAVITY COMPLEMENTARITY □ ⋈ ○)
# =============================================================================

def _extract_enclosed_cavities(g: np.ndarray, bg: int = 0) -> List[TypedObject]:
    """Find every enclosed background cavity (pocket) completely surrounded by foreground."""
    H, W = g.shape
    vis = np.zeros((H, W), dtype=bool)
    st = []
    for r in range(H):
        for c in (0, W - 1):
            if g[r, c] == bg and not vis[r, c]:
                vis[r, c] = True
                st.append((r, c))
    for c in range(W):
        for r in (0, H - 1):
            if g[r, c] == bg and not vis[r, c]:
                vis[r, c] = True
                st.append((r, c))
    while st:
        cr, cc = st.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc] and g[nr, nc] == bg:
                vis[nr, nc] = True
                st.append((nr, nc))

    # Connected components of enclosed bg cells = cavities/pockets!
    cav_mask = (g == bg) & (~vis)
    cvis = np.zeros((H, W), dtype=bool)
    cavs: List[TypedObject] = []
    cid = 0
    for r in range(H):
        for c in range(W):
            if not cav_mask[r, c] or cvis[r, c]:
                continue
            s = [(r, c)]
            cvis[r, c] = True
            pts = []
            while s:
                cr, cc = s.pop()
                pts.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < H and 0 <= nc < W and cav_mask[nr, nc] and not cvis[nr, nc]:
                        cvis[nr, nc] = True
                        s.append((nr, nc))
            rs = [p[0] for p in pts]
            cs = [p[1] for p in pts]
            r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
            patch = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=int)
            for pr, pc in pts:
                patch[pr - r0, pc - c0] = 1
            pbin = patch.astype(np.int8)
            rsig = pbin.shape.__repr__().encode() + pbin.tobytes()
            d4_forms = [(_d4(pbin, k).shape.__repr__().encode() + _d4(pbin, k).tobytes()) for k in range(8)]
            cavs.append(
                TypedObject(
                    oid=cid, color=bg, pts=pts, r0=r0, r1=r1, c0=c0, c1=c1,
                    patch=patch, area=len(pts), holes=0, is_multicolor=False,
                    rigid_sig=rsig, d4_sig=min(d4_forms), palette=(bg,),
                )
            )
            cid += 1
    return cavs


def morph_lock_and_key_dock(g: np.ndarray, d4_inv: bool = True, erase_source: bool = True) -> np.ndarray:
    """
    First-Order Lock-and-Key Docking:
      ∀ ligand o_i (no holes), ∃ pocket cavity h_j : congruent(o_i, h_j) ⇒ dock(o_i -> h_j)!
    Directly models shape-complementary pocket docking (both ARC jigsaw & molecular pockets!).
    """
    cavs = _extract_enclosed_cavities(g, bg=0)
    if not cavs:
        return g.copy()
    objs = extract_typed_objects(g, bg=0, diag=False, multicolor=False)
    ligands = [o for o in objs if o.holes == 0]
    if not ligands:
        return g.copy()

    out = g.copy()
    used_cavs = set()
    docked_any = False
    for lig in ligands:
        for cav in cavs:
            if cav.oid in used_cavs:
                continue
            if lig.area != cav.area:
                continue
            if (not d4_inv and lig.rigid_sig != cav.rigid_sig) or (d4_inv and lig.d4_sig != cav.d4_sig):
                continue
            # Find exact D_4 alignment mapping lig.patch onto cav.patch
            cav_bin = cav.patch != 0
            aligned = None
            for k in (range(8) if d4_inv else (0,)):
                tf = _d4(lig.patch, k)
                if tf.shape == cav_bin.shape and np.array_equal(tf != 0, cav_bin):
                    aligned = tf
                    break
            if aligned is not None:
                if erase_source:
                    for pr, pc in lig.pts:
                        out[pr, pc] = 0
                for dr in range(aligned.shape[0]):
                    for dc in range(aligned.shape[1]):
                        if aligned[dr, dc] != 0:
                            out[cav.r0 + dr, cav.c0 + dc] = aligned[dr, dc]
                used_cavs.add(cav.oid)
                docked_any = True
                break
    return out if docked_any else g.copy()


# =============================================================================
# MORPHISM 2: KEY-TO-TARGET SHAPE-CONGRUENCE RECOLORING & D_4 PAINTING
# =============================================================================

def morph_shape_key_recolor(g: np.ndarray, target_col: int, d4_inv: bool = True, erase_keys: bool = False) -> np.ndarray:
    """
    ∀ target o_i (color == target_col), ∃ key o_j (color != target_col) :
      congruent(o_i, o_j) ⇒ paint(o_i with aligned key o_j)!
    Handles both monochrome and multicolor keys!
    """
    objs = extract_typed_objects(g, bg=0, diag=False, multicolor=True)
    targets = [o for o in objs if (not o.is_multicolor) and o.color == target_col]
    keys = [o for o in objs if o.is_multicolor or o.color != target_col]
    if not targets or not keys:
        return g.copy()

    out = g.copy()
    matched = False
    for tgt in targets:
        tbin = tgt.patch != 0
        for key in keys:
            if tgt.area != key.area:
                continue
            if (not d4_inv and tgt.rigid_sig != key.rigid_sig) or (d4_inv and tgt.d4_sig != key.d4_sig):
                continue
            for k in (range(8) if d4_inv else (0,)):
                tf = _d4(key.patch, k)
                if tf.shape == tbin.shape and np.array_equal(tf != 0, tbin):
                    for dr in range(tf.shape[0]):
                        for dc in range(tf.shape[1]):
                            if tf[dr, dc] != 0:
                                out[tgt.r0 + dr, tgt.c0 + dc] = tf[dr, dc]
                    matched = True
                    break
            if matched:
                break
    if matched and erase_keys:
        for key in keys:
            for pr, pc in key.pts:
                out[pr, pc] = 0
    return out if matched else g.copy()


# =============================================================================
# MORPHISM 3: AXIAL MARKER-TO-OBJECT CORRESPONDENCE (ALIGNED RECOLOR & DOCK!)
# =============================================================================

def morph_axial_marker_paint_or_ray(g: np.ndarray, base_col: int, mode: str = "recolor_obj") -> np.ndarray:
    """
    ∀ object o_i (color == base_col), ∃ border/isolated marker dot m_j (color != base_col)
    sharing a row or column with o_i:
      - 'recolor_obj': paint entire object o_i with marker m_j's color
      - 'recolor_rowcol_slice': paint ONLY the intersecting row/col slice of o_i with m_j's color!
      - 'connect_to_obj': draw line from marker m_j straight into o_i's boundary!
    """
    H, W = g.shape
    objs = extract_typed_objects(g, bg=0, diag=False, multicolor=False)
    bases = [o for o in objs if o.color == base_col and o.area >= 2]
    markers = [o for o in objs if o.color != base_col and o.area == 1]
    if not bases or not markers:
        return g.copy()

    out = g.copy()
    changed = False
    for m in markers:
        mr, mc = m.pts[0]
        mcol = m.color
        if mode == "recolor_obj":
            for b in bases:
                if (b.r0 <= mr <= b.r1) or (b.c0 <= mc <= b.c1):
                    for pr, pc in b.pts:
                        out[pr, pc] = mcol
                    changed = True
        elif mode == "recolor_rowcol_slice":
            # Paint every pixel of base_col sharing row mr or col mc with marker m!
            for c in range(W):
                if g[mr, c] == base_col:
                    out[mr, c] = mcol
                    changed = True
            for r in range(H):
                if g[r, mc] == base_col:
                    out[r, mc] = mcol
                    changed = True
        elif mode == "connect_to_obj":
            # Shoot orthogonal ray from marker toward any base_col pixel on same row/col
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = mr + dr, mc + dc
                path = []
                hit = False
                while 0 <= nr < H and 0 <= nc < W:
                    if g[nr, nc] == base_col:
                        hit = True
                        break
                    if g[nr, nc] != 0:
                        break
                    path.append((nr, nc))
                    nr += dr
                    nc += dc
                if hit and path:
                    for pr, pc in path:
                        out[pr, pc] = mcol
                    changed = True
    return out if changed else g.copy()


# =============================================================================
# MORPHISM 4: MULTI-OBJECT CORRESPONDENCE BRIDGE & PROXIMITY ATTRACTION
# =============================================================================

def morph_nearest_border_recolor(g: np.ndarray, base_col: int) -> np.ndarray:
    """
    ∀ object o_i (color == base_col), find the nearest solid border edge (top/bottom/left/right)
    of a non-zero color and recolor o_i to that border's color (e.g. 2204b7a8-type proximity field!).
    """
    H, W = g.shape
    edges: List[Tuple[str, int]] = []
    if g[0, 0] != 0 and np.all(g[0, :] == g[0, 0]) and g[0, 0] != base_col:
        edges.append(("top", int(g[0, 0])))
    if g[-1, 0] != 0 and np.all(g[-1, :] == g[-1, 0]) and g[-1, 0] != base_col:
        edges.append(("bottom", int(g[-1, 0])))
    if g[0, 0] != 0 and np.all(g[:, 0] == g[0, 0]) and g[0, 0] != base_col:
        edges.append(("left", int(g[0, 0])))
    if g[0, -1] != 0 and np.all(g[:, -1] == g[0, -1]) and g[0, -1] != base_col:
        edges.append(("right", int(g[0, -1])))
    if len(edges) < 2:
        return g.copy()

    out = g.copy()
    objs = [o for o in extract_typed_objects(g, bg=0, diag=False, multicolor=False) if o.color == base_col]
    if not objs:
        return g.copy()
    for o in objs:
        cr = 0.5 * (o.r0 + o.r1)
        cc = 0.5 * (o.c0 + o.c1)
        best_col = base_col
        best_d = 1e9
        for side, col in edges:
            d = cr if side == "top" else (H - 1 - cr) if side == "bottom" else cc if side == "left" else (W - 1 - cc)
            if d < best_d:
                best_d = d
                best_col = col
        for pr, pc in o.pts:
            out[pr, pc] = best_col
    return out


def morph_subshape_pharmacophore_stamp(g: np.ndarray, d4_inv: bool = True) -> np.ndarray:
    """
    Generalized Pharmacophore / Anchor Stamping:
    Finds the unique multicolor template T (containing >= 2 colors). For each anchor color `ac`
    present in T, locates EVERY exact match of T's `ac`-mask anywhere on the grid (even inside
    noisy or overlapping regions, up to D_4!), and stamps T aligned onto every match!
    """
    H, W = g.shape
    objs = extract_typed_objects(g, bg=0, diag=True, multicolor=True)
    multis = [o for o in objs if o.is_multicolor]
    if len(multis) != 1:
        return g.copy()
    tpl = multis[0]
    if tpl.patch.shape[0] > 9 or tpl.patch.shape[1] > 9:
        return g.copy()

    out = g.copy()
    changed = False
    # Try each color in template as the pharmacophore anchor
    for ac in tpl.palette:
        # Check if `ac` appears outside the template!
        mask_all_ac = g == ac
        mask_tpl_box = np.zeros((H, W), dtype=bool)
        mask_tpl_box[tpl.r0 : tpl.r1 + 1, tpl.c0 : tpl.c1 + 1] = True
        outside_ac = mask_all_ac & (~mask_tpl_box)
        if not np.any(outside_ac):
            continue
        forms = [_d4(tpl.patch, k) for k in (range(8) if d4_inv else (0,))]
        # Deduplicate D_4 forms
        uniq_forms = []
        seen = set()
        for f in forms:
            sig = f.shape.__repr__().encode() + f.tobytes()
            if sig not in seen:
                seen.add(sig)
                uniq_forms.append(f)

        # Slide each form over grid checking exact match on `ac` positions outside template
        for tf in uniq_forms:
            th, tw = tf.shape
            ac_rel = np.argwhere(tf == ac)
            if len(ac_rel) < 2:
                continue
            for r0 in range(H - th + 1):
                for c0 in range(W - tw + 1):
                    # Skip template's own location
                    if r0 == tpl.r0 and c0 == tpl.c0 and th == tpl.patch.shape[0] and tw == tpl.patch.shape[1]:
                        continue
                    ok = True
                    for dr, dc in ac_rel:
                        if g[r0 + dr, c0 + dc] != ac:
                            ok = False
                            break
                    if ok:
                        # Ensure no non-zero collision on other template cells
                        coll = False
                        for dr in range(th):
                            for dc in range(tw):
                                tv = int(tf[dr, dc])
                                if tv != 0 and tv != ac and g[r0 + dr, c0 + dc] not in (0, tv):
                                    coll = True
                                    break
                            if coll:
                                break
                        if not coll:
                            for dr in range(th):
                                for dc in range(tw):
                                    if tf[dr, dc] != 0:
                                        out[r0 + dr, c0 + dc] = tf[dr, dc]
                            changed = True
        if changed:
            return out
    return g.copy()


def synthesize_relational_morphism(
    train_pairs: List[Tuple[np.ndarray, np.ndarray]],
) -> Optional[Tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """
    Search First-Order Typed Relational Object-Graph Morphisms strictly on `train_pairs`.
    Returns `(program_name, fn)` iff 100% exact on ALL training pairs!
    """
    if not all(i.shape == o.shape for i, o in train_pairs):
        return None
    common_nz = sorted(set.intersection(*[{int(c) for c in np.unique(i) if c != 0} for i, _ in train_pairs]))

    cands: List[Tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
        ("morph_dock(rigid,erase)", lambda g: morph_lock_and_key_dock(g, d4_inv=False, erase_source=True)),
        ("morph_dock(d4,erase)", lambda g: morph_lock_and_key_dock(g, d4_inv=True, erase_source=True)),
        ("morph_dock(rigid,keep)", lambda g: morph_lock_and_key_dock(g, d4_inv=False, erase_source=False)),
        ("morph_dock(d4,keep)", lambda g: morph_lock_and_key_dock(g, d4_inv=True, erase_source=False)),
        ("morph_pharmacophore(rigid)", lambda g: morph_subshape_pharmacophore_stamp(g, d4_inv=False)),
        ("morph_pharmacophore(d4)", lambda g: morph_subshape_pharmacophore_stamp(g, d4_inv=True)),
    ]
    for bc in common_nz[:4]:
        cands.extend([
            (f"morph_shape_key(tgt={bc},rigid)", lambda g, c=bc: morph_shape_key_recolor(g, c, False, False)),
            (f"morph_shape_key(tgt={bc},d4)", lambda g, c=bc: morph_shape_key_recolor(g, c, True, False)),
            (f"morph_shape_key(tgt={bc},d4,erase)", lambda g, c=bc: morph_shape_key_recolor(g, c, True, True)),
            (f"morph_axial_recolor(base={bc})", lambda g, c=bc: morph_axial_marker_paint_or_ray(g, c, "recolor_obj")),
            (f"morph_axial_slice(base={bc})", lambda g, c=bc: morph_axial_marker_paint_or_ray(g, c, "recolor_rowcol_slice")),
            (f"morph_axial_connect(base={bc})", lambda g, c=bc: morph_axial_marker_paint_or_ray(g, c, "connect_to_obj")),
            (f"morph_nearest_border(base={bc})", lambda g, c=bc: morph_nearest_border_recolor(g, c)),
        ])

    for name, fn in cands:
        ok = True
        for inp, out in train_pairs:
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
    return None
