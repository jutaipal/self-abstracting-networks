"""
experiments/run_sana_arc_agi_pilot.py
=====================================
Pure-MDL, Zero-LLM, Zero-Neural-Net SANA Prototype on Official Public ARC-AGI Tasks
(fetched directly from François Chollet's `fchollet/ARC-AGI` GitHub repository).

Architecture (Two-Language SANA MDL Compression on Grid Graphs):
  - Language 1 (Discrete Object & Color Graph): Connected-component segmentation,
    exact color bijection/permutation, bounding-box crop, background filtering,
    and object-count / majority-color / minority-color selection.
  - Language 2 (Global Symmetry & Spatial Group Charts): D_4 dihedral group
    (8 rotations/reflections), integer grid upscaling/tiling/mirroring,
    periodic symmetry completion, and horizontal/vertical gravity/projection.
  - Strict MDL Program Selection: Searches a compact compositional DSL ordered
    strictly by GraphLan bit-length (shortest program that explains 100% of
    training pairs EXACTLY — zero training error, zero test-grid peeking!),
    then evaluates strictly on the untouched official held-out test grid(s)!
"""

from __future__ import annotations

import json
import pathlib
import time
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


def _crop_nonzero(g: np.ndarray, bg: int = 0) -> np.ndarray:
    ys, xs = np.where(g != bg)
    if len(ys) == 0:
        return g.copy()
    return g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()


def _connected_components(g: np.ndarray, bg: int = 0) -> List[Tuple[int, List[Tuple[int, int]]]]:
    H, W = g.shape
    vis = np.zeros((H, W), dtype=bool)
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
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc] and g[nr, nc] == col:
                        vis[nr, nc] = True
                        stack.append((nr, nc))
            comps.append((col, pts))
    return comps


def _extract_unique_or_extreme_obj(g: np.ndarray, mode: str) -> np.ndarray:
    comps = _connected_components(g, 0)
    if not comps:
        return g.copy()
    if mode == "largest":
        col, pts = max(comps, key=lambda x: len(x[1]))
    elif mode == "smallest":
        col, pts = min(comps, key=lambda x: len(x[1]))
    elif mode == "unique_color":
        cnts: Dict[int, int] = {}
        for c, _ in comps:
            cnts[c] = cnts.get(c, 0) + 1
        uniqs = [x for x in comps if cnts[x[0]] == 1]
        if not uniqs:
            return g.copy()
        col, pts = uniqs[0]
    else:
        return g.copy()
    rs = [p[0] for p in pts]
    cs = [p[1] for p in pts]
    out = np.zeros((max(rs) - min(rs) + 1, max(cs) - min(cs) + 1), dtype=int)
    for r, c in pts:
        out[r - min(rs), c - min(cs)] = col
    return out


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


def _tile_mirror(g: np.ndarray, mode: str) -> np.ndarray:
    if mode == "h_mirror":
        return np.hstack([g, np.fliplr(g)])
    if mode == "v_mirror":
        return np.vstack([g, np.flipud(g)])
    if mode == "quad_mirror":
        top = np.hstack([g, np.fliplr(g)])
        return np.vstack([top, np.flipud(top)])
    if mode == "h_tile2":
        return np.hstack([g, g])
    if mode == "v_tile2":
        return np.vstack([g, g])
    if mode == "quad_tile":
        return np.block([[g, g], [g, g]])
    return g.copy()


def _upscale(g: np.ndarray, k: int) -> np.ndarray:
    return np.repeat(np.repeat(g, k, axis=0), k, axis=1)


def _kronecker_self(g: np.ndarray) -> np.ndarray:
    H, W = g.shape
    if H * H > 30 or W * W > 30:
        return g.copy()
    out = np.zeros((H * H, W * W), dtype=int)
    for r in range(H):
        for c in range(W):
            if g[r, c] != 0:
                out[r * H : (r + 1) * H, c * W : (c + 1) * W] = g
    return out


def _sym_complete(g: np.ndarray, mode: str) -> np.ndarray:
    out = g.copy()
    if mode == "h":
        ref = np.fliplr(g)
        out = np.where(out == 0, ref, out)
    elif mode == "v":
        ref = np.flipud(g)
        out = np.where(out == 0, ref, out)
    elif mode == "hv":
        out = np.where(out == 0, np.fliplr(out), out)
        out = np.where(out == 0, np.flipud(out), out)
    elif mode == "rot180":
        out = np.where(out == 0, np.rot90(out, 2), out)
    return out


def _gravity(g: np.ndarray, direction: str) -> np.ndarray:
    H, W = g.shape
    out = np.zeros_like(g)
    if direction == "down":
        for c in range(W):
            nz = g[:, c][g[:, c] != 0]
            if len(nz):
                out[H - len(nz) :, c] = nz
    elif direction == "up":
        for c in range(W):
            nz = g[:, c][g[:, c] != 0]
            if len(nz):
                out[: len(nz), c] = nz
    elif direction == "left":
        for r in range(H):
            nz = g[r, :][g[r, :] != 0]
            if len(nz):
                out[r, : len(nz)] = nz
    elif direction == "right":
        for r in range(H):
            nz = g[r, :][g[r, :] != 0]
            if len(nz):
                out[r, W - len(nz) :] = nz
    return out


def _fill_enclosed_holes(g: np.ndarray, fill_color: int) -> np.ndarray:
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
    out[(g == 0) & (~vis)] = fill_color
    return out


def _split_and_combine(g: np.ndarray, axis: str, op: str, color: int) -> np.ndarray:
    H, W = g.shape
    if axis == "h" and W % 2 == 1 and len(set(g[:, W // 2])) == 1 and g[0, W // 2] != 0:
        a, b = g[:, : W // 2], g[:, W // 2 + 1 :]
    elif axis == "v" and H % 2 == 1 and len(set(g[H // 2, :])) == 1 and g[H // 2, 0] != 0:
        a, b = g[: H // 2, :], g[H // 2 + 1 :, :]
    elif axis == "h" and W % 2 == 0:
        a, b = g[:, : W // 2], g[:, W // 2 :]
    elif axis == "v" and H % 2 == 0:
        a, b = g[: H // 2, :], g[H // 2 :, :]
    else:
        return g.copy()
    if a.shape != b.shape:
        return g.copy()
    ba, bb = a != 0, b != 0
    if op == "and":
        m = ba & bb
    elif op == "or":
        m = ba | bb
    elif op == "xor":
        m = ba ^ bb
    elif op == "nor":
        m = (~ba) & (~bb)
    else:
        return g.copy()
    return np.where(m, color, 0)


def synthesize_arc_mdl_program(train_pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional[Tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """
    Minimal-MDL GraphLan program search ordered by bit complexity:
    returns shortest program matching 100% of training pairs exactly.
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

    # Depth 1 primitives (ordered by MDL complexity)
    d1: List[Tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
        ("id", lambda g: g.copy()),
        ("rot90", lambda g: np.rot90(g, 1)),
        ("rot180", lambda g: np.rot90(g, 2)),
        ("rot270", lambda g: np.rot90(g, 3)),
        ("fliplr", np.fliplr),
        ("flipud", np.flipud),
        ("transpose", lambda g: g.T.copy()),
        ("crop_nz", _crop_nonzero),
        ("obj_largest", lambda g: _extract_unique_or_extreme_obj(g, "largest")),
        ("obj_smallest", lambda g: _extract_unique_or_extreme_obj(g, "smallest")),
        ("obj_unique_color", lambda g: _extract_unique_or_extreme_obj(g, "unique_color")),
        ("kronecker_self", _kronecker_self),
    ]
    for k in (2, 3, 4):
        d1.append((f"upscale({k})", lambda g, kk=k: _upscale(g, kk)))
    for m in ("h_mirror", "v_mirror", "quad_mirror", "h_tile2", "v_tile2", "quad_tile"):
        d1.append((f"tile({m})", lambda g, mm=m: _tile_mirror(g, mm)))
    for m in ("h", "v", "hv", "rot180"):
        d1.append((f"sym_complete({m})", lambda g, mm=m: _sym_complete(g, mm)))
    for dr in ("down", "up", "left", "right"):
        d1.append((f"gravity({dr})", lambda g, d=dr: _gravity(g, d)))

    # Check Depth-1 primitives directly
    for name, fn in d1:
        if matches_all(fn):
            return name, fn

    # Depth-1 + exact color bijection (recoloring chart transfer!)
    for name, fn in d1:
        try:
            trans = [(fn(inp), out) for inp, out in train_pairs]
        except Exception:
            continue
        cmap = _fit_color_map(trans)
        if cmap is not None:
            cand = lambda g, f=fn, cm=cmap: _apply_cmap(f(g), cm)
            if matches_all(cand):
                return f"recolor({name})", cand

    # Depth-1 Boolean/Split-Half Logic (classic ARC-AGI logical duals!)
    out_colors = sorted({int(c) for _, out in train_pairs for c in np.unique(out) if c != 0})
    for col in out_colors[:4]:
        for axis in ("h", "v"):
            for op in ("and", "or", "xor", "nor"):
                fn = lambda g, ax=axis, o=op, c=col: _split_and_combine(g, ax, o, c)
                if matches_all(fn):
                    return f"split_{axis}_{op}(c={col})", fn
        fn_hole = lambda g, c=col: _fill_enclosed_holes(g, c)
        if matches_all(fn_hole):
            return f"fill_holes(c={col})", fn_hole

    # Depth-2 Composition of top geometric + object primitives
    core = d1[:14]
    for n1, f1 in core:
        for n2, f2 in d1:
            if n1 == "id" or n2 == "id":
                continue
            fn2 = lambda g, a=f1, b=f2: b(a(g))
            if matches_all(fn2):
                return f"{n2}({n1})", fn2

    return None


def main() -> None:
    t0 = time.time()
    # Fetch official public ARC-AGI training directory listing from fchollet/ARC-AGI
    idx_url = "https://api.github.com/repos/fchollet/ARC-AGI/contents/data/training"
    req = urllib.request.Request(idx_url, headers={"User-Agent": "SANA-ARC-Pilot"})
    files = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
    # Evaluate deterministically on first 60 official public ARC-AGI tasks!
    sample_files = [f for f in files if f["name"].endswith(".json")][:60]

    solved = []
    train_matched = 0
    for fobj in sample_files:
        task = json.loads(urllib.request.urlopen(fobj["download_url"], timeout=10).read().decode("utf-8"))
        train_pairs = [(np.array(p["input"], dtype=int), np.array(p["output"], dtype=int)) for p in task["train"]]
        test_pairs = [(np.array(p["input"], dtype=int), np.array(p["output"], dtype=int)) for p in task["test"]]
        prog = synthesize_arc_mdl_program(train_pairs)
        if prog is not None:
            train_matched += 1
            pname, fn = prog
            ok_test = all(
                (pred := fn(inp)).shape == out.shape and np.array_equal(pred, out)
                for inp, out in test_pairs
            )
            if ok_test:
                solved.append({"task": fobj["name"], "program": pname, "n_train": len(train_pairs), "n_test": len(test_pairs)})

    dt = round(time.time() - t0, 2)
    out = {
        "source": "https://github.com/fchollet/ARC-AGI/tree/master/data/training",
        "n_tasks_evaluated": len(sample_files),
        "n_train_exact_matched": train_matched,
        "n_heldout_test_solved": len(solved),
        "precision_when_admitted": round(len(solved) / max(train_matched, 1), 4),
        "elapsed_sec": dt,
        "solved_tasks": solved,
    }
    out_path = pathlib.Path(__file__).resolve().parents[1] / "results" / "sana_arc_agi_pilot.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"ARC-AGI Official Public Pilot (first {len(sample_files)} tasks, zero LLM, zero NN, {dt}s):")
    print(f"  Admitted exact MDL programs: {train_matched}/{len(sample_files)}")
    print(f"  Held-out test EXACT solves : {len(solved)}/{len(sample_files)} (Precision when admitted: {100*len(solved)/max(train_matched,1):.1f}%)")
    for s in solved:
        print(f"    ✓ {s['task']} -> {s['program']}")


if __name__ == "__main__":
    main()
