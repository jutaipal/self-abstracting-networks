"""Shared corpus loading, strictly causal helpers, and Astra's exact landscape/barrier tools.

Directly implements the exact mathematical objects from Astra (Codex/GPT-6) on
self-abstracting-networks@particular-algorithm-objective:
  - Minimax edit barrier height H(a, b) = min_{P: a ~> b} max_{v in P} (L(v) - L(a))
    (particular/landscape/THEORY.md, barrier.py, Gates.lean)
  - Exact Hamming-k local minima and greedy basin analysis
    (particular/compression/SearchBarrier.lean)
  - Exact Pareto frontier & lower convex hull / linear-price skipped optima
    (particular/landscape/Cutoff.lean)
  - Exact Lower-Envelope Stopping Certificate E(x), H
    (particular/compression/CertifiedSearch.lean)
"""
from __future__ import annotations

import math
import os
import sys
from heapq import heappop, heappush
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

# Import verified pre-1931 PD Mozart & Haydn quartet loader without modifying sibling repo
MUSIC_ASA_PARENT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-music-asa"
if MUSIC_ASA_PARENT not in sys.path:
    sys.path.insert(0, MUSIC_ASA_PARENT)

from music_asa.corpus import DUR_BINS, MovementScore, load_curated_pd_corpus  # noqa: E402

N_IV = 25      # iv in [-12..+12] shifted by +12 -> [0..24]
N_DUR = 7      # quantized duration bin in [0..6]
N_HARM = 6     # vertical harmony class in [0..5]
N_PC = 12      # pitch class relative to tonic in [0..11]
N_BEAT = 4     # causal metric phase in [0..3]

DIATONIC_MAJOR = frozenset({0, 2, 4, 5, 7, 9, 11})
DIATONIC_MINOR = frozenset({0, 2, 3, 5, 7, 8, 10, 11})


def causal_beat_and_bar(dur_q: np.ndarray, meter_beats: float) -> Tuple[np.ndarray, np.ndarray]:
    """Computes strictly causal metric phase and bar index purely from PREVIOUSLY DECODED durations.

    At index t, only dur_q[0..t-1] and the 2-bit movement meter header have been observed.
    Zero lookahead and zero hidden rest/barline side-information.
    """
    L = len(dur_q)
    mb = max(float(meter_beats), 1.0)
    beat_q = np.zeros(L, dtype=np.int16)
    bar_idx = np.zeros(L, dtype=np.int32)
    cum = 0.0
    for t in range(L):
        b = int(cum // mb)
        frac = (cum - b * mb) / mb
        if frac < 0.08 or frac > 0.96:
            bq = 0  # downbeat
        elif abs(frac - 0.5) < 0.14:
            bq = 2  # mid-bar strong beat
        elif frac > 0.72:
            bq = 3  # pickup / anacrusis
        else:
            bq = 1  # weak subdivision
        beat_q[t] = bq
        bar_idx[t] = b
        cum += float(DUR_BINS[int(dur_q[t])])
    return beat_q, bar_idx


def hamming_neighbors(mask: int, n_bits: int, radius: int = 1) -> List[int]:
    """Returns all bitmasks within Hamming distance 1..radius of `mask`."""
    out = []
    if radius == 1:
        for i in range(n_bits):
            out.append(mask ^ (1 << i))
        return out
    # General small radius
    from itertools import combinations
    for r in range(1, radius + 1):
        for comb in combinations(range(n_bits), r):
            m = mask
            for i in comb:
                m ^= (1 << i)
            out.append(m)
    return out


def find_local_minima(
    costs: np.ndarray,
    n_bits: int,
    radius: int = 1,
    tol: float = 1e-12,
    allowed_mask: Optional[np.ndarray] = None,
) -> List[int]:
    """Finds all strict (within tol) Hamming-`radius` local minima in the 2^n_bits lattice."""
    N = 1 << n_bits
    assert len(costs) == N
    mins = []
    for a in range(N):
        if allowed_mask is not None and not allowed_mask[a]:
            continue
        ca = float(costs[a])
        is_min = True
        for b in hamming_neighbors(a, n_bits, radius=radius):
            if allowed_mask is not None and not allowed_mask[b]:
                continue
            if float(costs[b]) < ca - tol:
                is_min = False
                break
        if is_min:
            mins.append(a)
    return mins


def greedy_descent(
    costs: np.ndarray,
    n_bits: int,
    start: int = 0,
    radius: int = 1,
    tol: float = 1e-12,
    allowed_mask: Optional[np.ndarray] = None,
) -> Tuple[int, List[int]]:
    """Deterministic steepest-descent greedy search from `start` with move radius `radius` and h=0."""
    cur = int(start)
    trace = [cur]
    while True:
        best_nb = cur
        best_val = float(costs[cur]) - tol
        for nb in hamming_neighbors(cur, n_bits, radius=radius):
            if allowed_mask is not None and not allowed_mask[nb]:
                continue
            v = float(costs[nb])
            if v < best_val:
                best_val = v
                best_nb = nb
        if best_nb == cur:
            break
        cur = best_nb
        trace.append(cur)
    return cur, trace


def minimax_barrier_height(
    costs: np.ndarray,
    n_bits: int,
    start: int,
    target: Optional[int] = None,
    radius: int = 1,
    tol: float = 1e-12,
    allowed_mask: Optional[np.ndarray] = None,
) -> Tuple[float, int, List[int]]:
    """Exact Astra minimax barrier height H(start, target) on the Hamming-`radius` edit graph.

    If `target` is None, computes the smallest peak excess over `costs[start]` required to reach
    ANY state strictly better than `costs[start] - tol` (Astra's escape barrier).
    If `target` is specified, computes H(start, target) = min_{P: start ~> target} max_{v in P} (L(v) - L(start)).
    Returns (barrier_height, reached_node, path).
    """
    N = 1 << n_bits
    c0 = float(costs[start])
    best_peak = {start: c0}
    pq: List[Tuple[float, int, List[int]]] = [(c0, start, [start])]
    while pq:
        peak, a, trace = heappop(pq)
        if peak > best_peak.get(a, math.inf) + 1e-15:
            continue
        if target is not None:
            if a == target:
                return max(0.0, peak - c0), a, trace
        else:
            if a != start and float(costs[a]) < c0 - tol:
                return max(0.0, peak - c0), a, trace
        for b in hamming_neighbors(a, n_bits, radius=radius):
            if allowed_mask is not None and not allowed_mask[b]:
                continue
            sc = max(peak, float(costs[b]))
            if sc < best_peak.get(b, math.inf) - 1e-15:
                best_peak[b] = sc
                heappush(pq, (sc, b, trace + [b]))
    return math.inf, -1, []


def pareto_and_convex_hull(
    model_bits: np.ndarray,
    resid_bits: np.ndarray,
    tol: float = 1e-12,
) -> Dict[str, List[int]]:
    """Computes exact Pareto-nondominated (m, r) front and its lower convex hull (Astra Cutoff.lean).

    A point on the Pareto front that is NOT on the lower convex hull is strictly skipped by
    EVERY linear scalarization J_lambda(a) = r(a) + lambda * m(a) for ALL lambda >= 0!
    """
    N = len(model_bits)
    order = np.argsort(model_bits, kind="mergesort")

    # 1. Exact Pareto frontier: increasing m, strictly decreasing r (deduplicating equal m by min r)
    pareto: List[int] = []
    # Group by identical m within tol
    i = 0
    best_r = math.inf
    while i < N:
        j = i
        m_i = float(model_bits[order[i]])
        best_idx = int(order[i])
        best_local_r = float(resid_bits[best_idx])
        while j + 1 < N and abs(float(model_bits[order[j + 1]]) - m_i) <= tol:
            j += 1
            idx_j = int(order[j])
            rj = float(resid_bits[idx_j])
            if rj < best_local_r:
                best_local_r = rj
                best_idx = idx_j
        if best_local_r < best_r - tol:
            pareto.append(best_idx)
            best_r = best_local_r
        i = j + 1

    # 2. Lower convex hull of Pareto points via Andrew's monotone chain (strict left turns)
    hull: List[int] = []
    for idx in pareto:
        mx, rx = float(model_bits[idx]), float(resid_bits[idx])
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            ma, ra = float(model_bits[a]), float(resid_bits[a])
            mb, rb = float(model_bits[b]), float(resid_bits[b])
            # Cross product (b - a) x (x - a) <= 0 means b is on or above the segment a--x -> skipped!
            cross = (mb - ma) * (rx - ra) - (rb - ra) * (mx - ma)
            if cross <= tol * max(1.0, abs((mb - ma) * (rx - ra))):
                hull.pop()
            else:
                break
        hull.append(idx)

    hull_set = set(hull)
    skipped = [idx for idx in pareto if idx not in hull_set]

    # Independently verify skipped points cannot minimize r + lambda * m for any lambda >= 0
    for idx in skipped:
        mi, ri = float(model_bits[idx]), float(resid_bits[idx])
        # Find bracketing hull points a, b with ma < mi < mb
        pos = 0
        while pos + 1 < len(hull) and float(model_bits[hull[pos + 1]]) < mi:
            pos += 1
        a, b = hull[pos], hull[pos + 1]
        ma, ra = float(model_bits[a]), float(resid_bits[a])
        mb, rb = float(model_bits[b]), float(resid_bits[b])
        t = (mi - ma) / (mb - ma)
        interp_r = ra + t * (rb - ra)
        assert ri >= interp_r - 1e-6, f"Hull verification failed: {ri} < {interp_r}"

    return dict(pareto=pareto, hull=hull, skipped=skipped)


def certified_stopping_scan(
    model_bits: np.ndarray,
    resid_bits: np.ndarray,
    cap_fn: Callable[[int, int], float],
    scan_order: Sequence[int],
    tol_bits: float = 0.0,
) -> Dict[str, float]:
    """Astra's exact Lower-Envelope Certified Stopping Scan (particular/compression/CertifiedSearch.lean).

    Given a sound directed cap D(a, b) >= r(a) - r(b) (zero diagonal, triangle inequality),
    maintains exact readings at evaluated models and skips evaluating candidate x whenever
    m(x) + E(x) >= B - tol_bits, where E(x) = max(0, max_i (r(a_i) - D(a_i, x))).
    """
    N = len(model_bits)
    # Start from first candidate in scan_order
    first = int(scan_order[0])
    seen_idx = [first]
    seen_r = [float(resid_bits[first])]
    best_idx = first
    best_total = float(model_bits[first]) + seen_r[0]
    n_evals = 1

    for x in scan_order[1:]:
        x = int(x)
        # Compute lower envelope E(x) from all evaluated models
        e_x = 0.0
        for a, ra in zip(seen_idx, seen_r):
            lb = ra - float(cap_fn(a, x))
            if lb > e_x:
                e_x = lb
        # Can x beat incumbent by more than tol_bits?
        if float(model_bits[x]) + e_x < best_total - tol_bits - 1e-12:
            rx = float(resid_bits[x])
            n_evals += 1
            seen_idx.append(x)
            seen_r.append(rx)
            tot = float(model_bits[x]) + rx
            if tot < best_total:
                best_total = tot
                best_idx = x

    # Post-scan certificate H across ALL candidates
    H = 0.0
    for x in range(N):
        e_x = 0.0
        for a, ra in zip(seen_idx, seen_r):
            lb = ra - float(cap_fn(a, x))
            if lb > e_x:
                e_x = lb
        gap = best_total - (float(model_bits[x]) + e_x)
        if gap > H:
            H = gap

    true_min = float(np.min(model_bits + resid_bits))
    return dict(
        best_idx=int(best_idx),
        best_total=float(best_total),
        true_min=float(true_min),
        regret_bits=float(best_total - true_min),
        certificate_H=float(H),
        n_evals=int(n_evals),
        n_total=int(N),
        pruned_frac=float(1.0 - n_evals / N),
    )


def _run_unit_tests():
    # 1. Reproduce Astra Cutoff.lean exact nonconvex front: (6,4), (11,3), (17,0)
    m = np.array([6.0, 11.0, 17.0])
    r = np.array([4.0, 3.0, 0.0])
    pf = pareto_and_convex_hull(m, r)
    assert pf["pareto"] == [0, 1, 2], pf
    assert pf["hull"] == [0, 2], pf
    assert pf["skipped"] == [1], pf

    # 2. Reproduce Astra SearchBarrier.lean exact threshold on 3-bit coupled pair
    # States 0..7: bit 0 and bit 1 coupled (each costs +4, together save 14 -> net -6)
    m2 = np.array([4.0 * bin(x).count("1") for x in range(8)])
    r2 = np.array([14.0 if (x & 3) != 3 else 0.0 for x in range(8)])
    tot2 = m2 + r2
    mins = find_local_minima(tot2, 3, radius=1)
    assert 0 in mins and 3 in mins, mins
    h1, dst, path = minimax_barrier_height(tot2, 3, start=0, radius=1)
    assert abs(h1 - 4.0) < 1e-9 and dst == 3, (h1, dst, path)
    h2, dst2, path2 = minimax_barrier_height(tot2, 3, start=0, radius=2)
    assert abs(h2 - 0.0) < 1e-9 and dst2 == 3, (h2, dst2, path2)

    # 3. Reproduce CertifiedSearch.lean exact zero-regret pruning
    def cap_fn(a: int, b: int) -> float:
        # Turning on coupled bits can drop r by at most 14
        return 0.0 if (a & 3) == (b & 3) else (14.0 if (b & 3) == 3 else 0.0)
    res = certified_stopping_scan(m2, r2, cap_fn, list(range(8)), tol_bits=0.0)
    assert res["regret_bits"] == 0.0 and res["certificate_H"] <= 1e-9, res
    print("common.py unit tests passed (Astra Cutoff.lean, SearchBarrier.lean, CertifiedSearch.lean verified)!")


if __name__ == "__main__":
    _run_unit_tests()
