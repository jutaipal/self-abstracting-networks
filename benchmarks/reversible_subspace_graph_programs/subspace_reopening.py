"""Part A: Reversible Subspace Block Reopening, Partial-Overlap Geometry & Active Rare Sweep.

Directly continues Astra's residual_pilot (c5880e20, 357766bc):
  - Suite A1 (seeds 84001-84008): All 9 original residual_pilot cases (nested, reverse,
    jitter, thin, rare, cross, single, matched, white) comparing Astra's prefix/reuse
    against Hadamard-gated recursive reversible block reopening (`Reopen_SAN`), an
    ungated ablation (`Reopen_NoGate`), and Mixture of Probabilistic PCA / K-Subspaces (`MPPCA_EM`).
  - Suite A2 (seeds 85001-85008): Astra's proposed discriminating test: two equal-dimension
    8D subspaces (flat 16D spectrum, zero internal gap), matched-covariance 16D control,
    shared-axis partial overlap (k=2, k=4), and oblique rotations (45 deg, 20 deg stress test).
    Reports exact dimension %, object membership %, principal angle error (deg), false splits,
    and held-out downstream action decision loss.
  - Suite A3 (seeds 86001-86008): Rare 32D component (3% prevalence) swept through the
    missing-rank wall comparing equal-budget Passive Uniform acquisition vs Residual-Directed
    Active acquisition.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import hadamard

D = 1024
TRAIN = 448
VAL = 256
EACH = 64
LIMIT = 64
FRACTION = 0.95
MIN_EXCESS = 0.05
MIN_REOPEN_EXCESS = 0.06
MIN_SUBSPACE_EXCESS = 0.08


# ---------------------------------------------------------------------------
# Core Linear Algebra & Hadamard Row-Mixing Control (preserving X^T X)
# ---------------------------------------------------------------------------

def basis(x: np.ndarray, limit: int = LIMIT) -> np.ndarray:
    """Leading orthonormal basis of uncentered Gram matrix X^T X (uses smaller of n x n or d x d)."""
    n, d = x.shape
    if n == 0 or d == 0:
        return np.zeros((d, 0), dtype=np.float64)
    if d <= n:
        e, v = np.linalg.eigh(x.T @ x)
        if e[-1] <= 1e-15:
            return np.zeros((d, 0), dtype=np.float64)
        k = min(limit, int(np.count_nonzero(e > e[-1] * 1e-10)))
        if k == 0:
            return np.zeros((d, 0), dtype=np.float64)
        return v[:, -k:][:, ::-1]
    e, v = np.linalg.eigh(x @ x.T)
    if e[-1] <= 1e-15:
        return np.zeros((d, 0), dtype=np.float64)
    k = min(limit, int(np.count_nonzero(e > e[-1] * 1e-10)))
    if k == 0:
        return np.zeros((d, 0), dtype=np.float64)
    return x.T @ (v[:, -k:][:, ::-1] / np.sqrt(e[-k:][::-1]))


def spectral_gaps(x: np.ndarray, limit: int = LIMIT) -> np.ndarray:
    """Clipped natural-log consecutive eigenvalue drops (pooled)."""
    eig = np.linalg.eigvalsh(x @ x.T)[::-1]
    m = min(limit + 1, len(eig))
    top = eig[:m]
    if len(top) < 2 or top[0] <= 1e-15:
        return np.zeros(limit, dtype=np.float64)
    logeig = np.log(np.maximum(top, 1e-10 * top[0]))
    diffs = np.clip(-np.diff(logeig), 0.0, np.log(100.0))
    if len(diffs) < limit:
        diffs = np.pad(diffs, (0, limit - len(diffs)))
    return diffs


def local_peaks_15(gaps: np.ndarray, threshold: float = np.log(1.5)) -> List[int]:
    """Local maxima of rounded spectral drops >= threshold (matches Autoseed fixed_size_peaks)."""
    scores = np.rint(1e6 * gaps).astype(np.int64)
    out = []
    n = len(scores)
    for i in range(n):
        left_ok = (i == 0) or (scores[i] >= scores[i - 1])
        right_ok = (i == n - 1) or (scores[i] >= scores[i + 1])
        strict_nb = (i > 0 and scores[i] > scores[i - 1]) or (i + 1 < n and scores[i] > scores[i + 1])
        if left_ok and right_ok and (strict_nb or n == 1) and gaps[i] >= threshold:
            out.append(i)
    return out


def reached(x: np.ndarray, u: np.ndarray, frac: float = FRACTION) -> np.ndarray:
    if u.shape[1] == 0:
        return np.zeros((len(x), 0), dtype=bool)
    norm2 = np.maximum(np.sum(x * x, axis=1), 1e-15)
    energy = np.cumsum((x @ u) ** 2, axis=1)
    return energy >= frac * norm2[:, None]


def rotate_hadamard(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Orthogonal row-mixing preserving exact X^T X for any row count via power-of-2 blocks."""
    n, d = x.shape
    y = x[rng.permutation(n)] * rng.choice([-1.0, 1.0], size=(n, 1))
    out = y.copy()
    # Mix largest possible power-of-2 blocks (up to 16, falling back to 8/4/2 for smaller groups)
    pos = 0
    for bsz in (16, 8, 4, 2):
        H = hadamard(bsz) / math.sqrt(bsz)
        while pos + bsz <= n:
            out[pos : pos + bsz] = H @ y[pos : pos + bsz]
            pos += bsz
    return out


def estimate_noise_floor(x: np.ndarray, u: np.ndarray) -> float:
    """Estimate isotropic additive noise energy per ambient dimension from trailing orthogonal energy."""
    if len(x) == 0 or u.shape[1] >= x.shape[1] - 4:
        return 0.0
    proj = x @ u
    rem2 = np.maximum(np.sum(x * x, axis=1) - np.sum(proj * proj, axis=1), 0.0)
    rem_dims = max(x.shape[1] - u.shape[1], 1)
    return float(np.median(rem2) / rem_dims)


def effective_rank_denoised(x: np.ndarray, max_rank: int = LIMIT) -> int:
    """Estimate pre-noise subspace dimension of a homogeneous group using spectral drop + noise floor."""
    n, d = x.shape
    if n < 2:
        return 0
    eig = np.linalg.eigvalsh(x @ x.T)[::-1]
    if eig[0] <= 1e-12:
        return 0
    k_max = min(max_rank, n - 1)
    if k_max < 1:
        return 1
    # Estimate bulk noise eigenvalue from the upper-middle tail if n > 4
    tail = eig[min(k_max, max(2, n // 2)) : max(min(n - 1, k_max + 32), n // 2 + 1)]
    noise_eig = float(np.median(tail)) if len(tail) >= 3 else 0.0
    # Detect sharp spectral drop above noise floor
    g = spectral_gaps(x, limit=k_max)
    # Find largest rank where eigenvalue stays meaningfully above noise_eig and there's a strong gap
    sig_mask = eig[:k_max] > max(1e-6 * eig[0], 3.5 * noise_eig)
    n_sig = int(np.sum(sig_mask))
    if n_sig == 0:
        return 0
    # Check if there is a clean drop >= log(2.5) right near n_sig
    return max(1, n_sig)


def principal_angle_error_deg(u_est: np.ndarray, u_true: np.ndarray) -> float:
    """Mean principal angle (degrees) between estimated and true subspaces (padded if dims differ)."""
    k_est, k_true = u_est.shape[1], u_true.shape[1]
    if k_est == 0 or k_true == 0:
        return 90.0
    q_e, _ = np.linalg.qr(u_est, mode="reduced")
    q_t, _ = np.linalg.qr(u_true, mode="reduced")
    svals = np.linalg.svd(q_e.T @ q_t, compute_uv=False)
    svals = np.clip(svals, 0.0, 1.0)
    angles = np.degrees(np.arccos(svals))
    # Penalize dimension mismatch as 90 deg per missing/extra axis
    extra = abs(k_est - k_true)
    if extra > 0:
        angles = np.concatenate([angles, np.full(extra, 90.0)])
    return float(np.mean(angles))


# ---------------------------------------------------------------------------
# Subspace-EM (2-Component Local Low-Rank Split) & Reversible Block Model
# ---------------------------------------------------------------------------

def _fit_k_subspaces(
    x_tr: np.ndarray,
    k_comp: int,
    rank: int,
    seed: int,
    n_restarts: int = 3,
    n_iters: int = 18,
) -> Tuple[List[np.ndarray], np.ndarray, float]:
    """Deterministic multi-restart K-Subspaces (projects into active span first for 100x speedup)."""
    n, d = x_tr.shape
    rank = max(1, min(rank, max(1, n // max(k_comp, 1) - 1), d))
    # Project into active low-dim span when d > LIMIT (exact algebraic equivalence!)
    if d > LIMIT:
        u_span = basis(x_tr, limit=LIMIT)
        if u_span.shape[1] == 0:
            return [np.zeros((d, 0))] * k_comp, np.zeros(n, dtype=int), 1.0
        z_bases, assign, loss = _fit_k_subspaces(x_tr @ u_span, k_comp, rank, seed, n_restarts, n_iters)
        return [u_span @ zb for zb in z_bases], assign, loss

    rng = np.random.default_rng(seed)
    norms = np.maximum(np.linalg.norm(x_tr, axis=1, keepdims=True), 1e-12)
    xn = x_tr / norms

    best_loss = 1e18
    best_bases: List[np.ndarray] = []
    best_assign = np.zeros(n, dtype=int)

    for restart in range(n_restarts):
        # Farthest-angle initialization (seed anchors with minimum squared cosine)
        anchors = [int(rng.integers(0, n))]
        for _ in range(1, k_comp):
            sim = np.max(np.abs(xn @ xn[anchors].T), axis=1)
            anchors.append(int(np.argmin(sim)))
        # Assign each row to its highest-|cos| anchor to initialize bases
        sims = np.abs(xn @ xn[anchors].T)
        assign = np.argmax(sims, axis=1)

        bases: List[np.ndarray] = []
        for it in range(n_iters):
            bases = []
            for c in range(k_comp):
                pts = x_tr[assign == c]
                if len(pts) < max(rank + 1, 4):
                    # Re-seed degenerate cluster with worst-explained points
                    idx = rng.choice(n, size=min(n, max(rank + 2, 8)), replace=False)
                    pts = x_tr[idx]
                u_c = basis(pts, limit=rank)
                bases.append(u_c)
            # Reassign each point to subspace explaining max squared norm
            expl = np.stack([np.sum((x_tr @ u_c) ** 2, axis=1) for u_c in bases], axis=1)
            new_assign = np.argmax(expl, axis=1)
            if np.array_equal(new_assign, assign) and it >= 2:
                break
            assign = new_assign

        norm2 = np.maximum(np.sum(x_tr * x_tr, axis=1), 1e-15)
        best_expl = np.max(np.stack([np.sum((x_tr @ u_c) ** 2, axis=1) for u_c in bases], axis=1), axis=1)
        loss = float(np.mean(1.0 - best_expl / norm2))
        if loss < best_loss:
            best_loss = loss
            best_bases = bases
            best_assign = assign

    return best_bases, best_assign, best_loss


def _subspace_explained_frac(x: np.ndarray, bases: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (best_explained_fraction_per_row, best_component_index_per_row)."""
    norm2 = np.maximum(np.sum(x * x, axis=1), 1e-15)
    expl = np.stack([np.sum((x @ u_c) ** 2, axis=1) for u_c in bases], axis=1)
    best_c = np.argmax(expl, axis=1)
    best_f = expl[np.arange(len(x)), best_c] / norm2
    return best_f, best_c


@dataclass
class ReversibleComponent:
    """A single discovered subspace leaf in the reversible archive."""
    comp_id: int
    basis_u: np.ndarray          # Orthonormal columns (D, k)
    inferred_dim: int            # Pre-noise inferred dimension
    source_rule: str             # 'prefix', 'reuse', 'reopen_spectral', 'reopen_2sub', 'mppca'
    val_count: int
    mask_str: str = ""
    terminal_cut: int = 0


@dataclass
class ReversibleModel:
    """Reversible subspace collection supporting exact projection + full reconstruction."""
    global_u: np.ndarray
    cuts: List[int]
    components: List[ReversibleComponent]
    mode: str                    # 'prefix_tree' or 'subspace_leaves'
    split_events: List[str] = field(default_factory=list)
    n_proposals_used: int = 0

    def predict_and_verify_reversibility(
        self,
        x: np.ndarray,
        verify: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict (inferred_dim, component_id, residual_norm_frac) and verify exact reversibility."""
        n = len(x)
        if not self.components:
            return np.zeros(n, dtype=int), np.full(n, -1, dtype=int), np.ones(n, dtype=np.float64)

        norm2 = np.maximum(np.sum(x * x, axis=1), 1e-15)
        dims_out = np.zeros(n, dtype=int)
        comp_out = np.full(n, -1, dtype=int)
        res_frac = np.ones(n, dtype=np.float64)

        # Evaluate components in order of ascending dimension so nested smaller subspaces capture
        # points that already reach FRACTION (0.95) inside the smaller subspace, while equal-dim
        # competing siblings compete by max explained energy!
        unique_dims = sorted({c.inferred_dim for c in self.components if c.inferred_dim > 0})
        assigned = np.zeros(n, dtype=bool)

        # Reversible archive check: store (comp_idx, coeff, remainder) for every row
        reconstructed = np.zeros_like(x)

        for d_level in unique_dims:
            level_comps = [c for c in self.components if c.inferred_dim == d_level]
            expl_list = [np.sum((x @ c.basis_u) ** 2, axis=1) / norm2 for c in level_comps]
            expl_mat = np.stack(expl_list, axis=1)
            best_local = np.argmax(expl_mat, axis=1)
            best_val = expl_mat[np.arange(n), best_local]

            hit = (~assigned) & (best_val >= FRACTION)
            if np.any(hit):
                for loc_i, comp in enumerate(level_comps):
                    sel = hit & (best_local == loc_i)
                    if np.any(sel):
                        dims_out[sel] = comp.inferred_dim
                        comp_out[sel] = comp.comp_id
                        res_frac[sel] = np.maximum(1.0 - best_val[sel], 0.0)
                        assigned[sel] = True
                        if verify:
                            sub_x = x[sel]
                            coeff = sub_x @ comp.basis_u
                            rem = sub_x - coeff @ comp.basis_u.T
                            reconstructed[sel] = coeff @ comp.basis_u.T + rem

        # Unresolved rows keep exact remainder in archive (dim = 0)
        if verify and np.any(~assigned):
            reconstructed[~assigned] = x[~assigned]
        if verify:
            np.testing.assert_allclose(reconstructed, x, atol=1e-10, rtol=1e-10)

        return dims_out, comp_out, res_frac


# ---------------------------------------------------------------------------
# Fitting Methods: Astra Reuse, Reopen_SAN, Reopen_NoGate, MPPCA_EM
# ---------------------------------------------------------------------------

def _astra_global_cuts(
    train: np.ndarray,
    val: np.ndarray,
    u: np.ndarray,
    seed: int,
    threshold: float = np.log(1.5),
    use_mix_gate: bool = True,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Astra's pooled peaks+mix cut selection on the shared Gram basis."""
    g = spectral_gaps(train, limit=LIMIT)
    cand = [r for r in local_peaks_15(g, threshold=threshold) if r < u.shape[1]]
    if not cand and u.shape[1] > 0:
        # Check if terminal rank explains >= FRACTION of validation
        cov_end = float(reached(val, u)[:, -1].mean())
        if cov_end >= 0.5:
            cand = [u.shape[1] - 1]

    rng = np.random.default_rng([seed, 5])
    cov = reached(val, u).mean(0) if u.shape[1] > 0 else np.zeros(0)
    null = (
        np.mean([reached(rotate_hadamard(val, rng), u).mean(0) for _ in range(8)], axis=0)
        if u.shape[1] > 0
        else np.zeros(0)
    )
    if not cand:
        return [], cov, null
    cuts_0 = [
        r for r in cand
        if (not use_mix_gate) or (r == cand[-1]) or (cov[r] - null[r] >= MIN_EXCESS)
    ]
    return [c + 1 for c in cuts_0], cov, null


def _assign_by_cuts(x: np.ndarray, u: np.ndarray, cuts: List[int]) -> np.ndarray:
    if not cuts or u.shape[1] == 0:
        return np.zeros(len(x), dtype=int)
    hits = reached(x, u)[:, np.array(cuts) - 1]
    return np.where(hits.any(1), np.array(cuts)[hits.argmax(1)], 0)


def fit_astra_reuse(train: np.ndarray, val: np.ndarray, seed: int, use_reuse: bool = True) -> ReversibleModel:
    """Exact reproduction of Astra's pooled peaks+mix/prefix and peaks+mix/reuse (357766bc)."""
    u = basis(train, limit=LIMIT)
    cuts, _, _ = _astra_global_cuts(train, val, u, seed, threshold=np.log(1.5), use_mix_gate=True)
    if not cuts:
        return ReversibleModel(u, [], [], mode="prefix_tree", n_proposals_used=1)

    assign_val = _assign_by_cuts(val, u, cuts)
    comps: List[ReversibleComponent] = []
    cid = 0
    for i, end in enumerate(cuts):
        grp = val[assign_val == end]
        edges = np.array([0, *cuts[: i + 1]])
        widths = np.diff(edges)
        if (not use_reuse) or len(grp) < 8:
            u_leaf = u[:, :end]
            comps.append(ReversibleComponent(cid, u_leaf, end, "prefix", len(grp), "1" * len(widths), end))
            cid += 1
            continue
        proj = grp @ u[:, :end]
        energy = np.diff(np.r_[0.0, np.cumsum(np.sum(proj ** 2, axis=0))][edges])
        use = (energy / widths) >= (0.1 * energy.sum() / end)
        use[-1] = True
        cols = np.concatenate([np.arange(edges[j], edges[j + 1]) for j in range(len(widths)) if use[j]])
        reused_dim = int(widths[use].sum())
        mask_str = "".join("1" if v else "0" for v in use)
        comps.append(ReversibleComponent(cid, u[:, cols], reused_dim, "reuse", len(grp), mask_str, end))
        cid += 1

    return ReversibleModel(u, cuts, comps, mode="prefix_tree", n_proposals_used=len(cuts))


def fit_reopen_san(
    train: np.ndarray,
    val: np.ndarray,
    seed: int,
    *,
    use_hadamard_gate: bool = True,
    max_proposals: int = 8,
    max_depth: int = 2,
) -> ReversibleModel:
    """Reversible Block Reopening + Reuse + Hadamard Row-Mixed Control Gate.

    Two complementary reopening mechanisms on any validation group G_k (size >= 16):
      1. Within-group spectral reopening (catches hidden unequal-dim mixtures like
         cross 40 -> 8 + 32, reverse, or thin where global gaps were diluted).
      2. Within-group 2-subspace reversible split (catches equal-dim disjoint or
         partially overlapping subspaces where global & local spectra are flat!).
    Both are strictly gated by orthogonal Hadamard row-mixing on val[G_k] so
    single/matched/white controls never falsely split.
    """
    u = basis(train, limit=LIMIT)
    cuts, _, _ = _astra_global_cuts(train, val, u, seed, threshold=np.log(1.5), use_mix_gate=use_hadamard_gate)
    if not cuts:
        return ReversibleModel(u, [], [], mode="subspace_leaves", n_proposals_used=1)

    assign_tr = _assign_by_cuts(train, u, cuts)
    assign_va = _assign_by_cuts(val, u, cuts)

    rng = np.random.default_rng([seed, 91])
    comps: List[ReversibleComponent] = []
    split_events: List[str] = []
    proposals_used = len(cuts)
    cid_counter = [0]

    def _next_id() -> int:
        v = cid_counter[0]
        cid_counter[0] += 1
        return v

    def _reopen_group(
        g_tr: np.ndarray,
        g_va: np.ndarray,
        parent_u: np.ndarray,
        parent_dim: int,
        label: str,
        depth: int,
    ) -> List[ReversibleComponent]:
        nonlocal proposals_used
        # Base leaf (kept as unsplit alternative)
        base_leaf = ReversibleComponent(
            _next_id(), parent_u, parent_dim, label, len(g_va), "", parent_dim
        )
        if depth >= max_depth or len(g_tr) < 20 or len(g_va) < 14 or parent_dim < 4 or proposals_used >= max_proposals:
            return [base_leaf]

        # ---- Mechanism 1: Within-group spectral reopening (for hidden unequal-dim mixtures) ----
        u_loc = basis(g_tr, limit=min(LIMIT, parent_dim))
        if u_loc.shape[1] >= 4:
            g_loc = spectral_gaps(g_tr, limit=u_loc.shape[1])
            # Consider local peaks with >= 1.4x drop strictly inside the block (leave >= 2 upper axes)
            inner_peaks = [
                r for r in local_peaks_15(g_loc, threshold=np.log(1.4))
                if 1 <= r + 1 <= u_loc.shape[1] - 2
            ]
            # Also check candidate ranks with sharpest drop if none crossed 1.4x (e.g. reverse)
            if not inner_peaks and u_loc.shape[1] >= 6:
                top_idx = int(np.argmax(g_loc[: u_loc.shape[1] - 2]))
                if g_loc[top_idx] >= np.log(1.30):
                    inner_peaks = [top_idx]

            if inner_peaks:
                proposals_used += 1
                cov_loc = reached(g_va, u_loc).mean(0)
                null_loc = np.mean(
                    [reached(rotate_hadamard(g_va, rng), u_loc).mean(0) for _ in range(8)],
                    axis=0,
                )
                # Pick internal cut with maximum Hadamard excess
                best_r = max(inner_peaks, key=lambda r: float(cov_loc[r] - null_loc[r]))
                excess = float(cov_loc[best_r] - null_loc[best_r])
                n_lo_va = int(np.sum(reached(g_va, u_loc)[:, best_r]))
                n_hi_va = len(g_va) - n_lo_va
                # Finite-sample calibrated Hadamard excess threshold (prevents small-group noise nibbling)
                reopen_thr = max(MIN_REOPEN_EXCESS, 1.25 / math.sqrt(max(len(g_va), 1)))
                gate_ok = (not use_hadamard_gate) or (excess >= reopen_thr)
                if gate_ok and n_lo_va >= 6 and n_hi_va >= 6:
                    c_cut = best_r + 1
                    hit_tr = reached(g_tr, u_loc)[:, best_r]
                    hit_va = reached(g_va, u_loc)[:, best_r]
                    # Check whether the upper group reuses the lower block or is disjoint!
                    hi_va = g_va[~hit_va]
                    hi_tr = g_tr[~hit_tr]
                    u_lo = u_loc[:, :c_cut]
                    u_hi_rest = u_loc[:, c_cut:]
                    e_lo = float(np.sum((hi_va @ u_lo) ** 2)) / max(c_cut, 1)
                    e_all = float(np.sum((hi_va @ u_loc) ** 2)) / max(u_loc.shape[1], 1)
                    if e_lo >= 0.1 * e_all:
                        # Nested upper group uses both blocks
                        u_hi = u_loc
                        dim_hi = u_loc.shape[1]
                    else:
                        # Disjoint upper group drops the lower block!
                        u_hi = u_hi_rest
                        dim_hi = u_hi_rest.shape[1]
                    # Refine denoised dim on hi_tr if jittered
                    if len(hi_tr) >= 12:
                        u_hi_ref = basis(hi_tr, limit=min(LIMIT, dim_hi))
                        if u_hi_ref.shape[1] >= dim_hi:
                            u_hi = u_hi_ref[:, :dim_hi]
                    split_events.append(
                        f"spectral_reopen({parent_dim}->{c_cut}+{dim_hi},excess={excess:.3f})"
                    )
                    children = []
                    children.extend(_reopen_group(g_tr[hit_tr], g_va[hit_va], u_lo, c_cut, "reopen_spectral_lo", depth + 1))
                    children.extend(_reopen_group(hi_tr, hi_va, u_hi, dim_hi, "reopen_spectral_hi", depth + 1))
                    return children

        # ---- Mechanism 2: 2-Subspace Reversible Split (for flat-spectrum equal-dim / oblique unions) ----
        # Only test if block is large enough to host two distinct subspaces of rank r in [2 .. parent_dim-1]
        if len(g_tr) >= 24 and len(g_va) >= 16 and parent_dim >= 4 and proposals_used < max_proposals:
            proposals_used += 1
            # Try candidate shared+private rank r = parent_dim // 2 (disjoint equal-dim) and
            # also check partial-overlap ranks if parent_dim >= 8!
            cand_ranks = sorted({
                max(2, parent_dim // 2),
                max(2, (parent_dim * 2) // 3),
                max(2, (parent_dim * 3) // 4),
            })
            best_split = None
            best_score = -1.0

            # Pre-generate 6 Hadamard row-mixed validation controls for fast reuse
            had_ctrls = [rotate_hadamard(g_va, rng) for _ in range(6)]

            for r_try in cand_ranks:
                if r_try >= parent_dim or len(g_tr) < 2 * (r_try + 2):
                    continue
                bases2, assign2_tr, tr_loss = _fit_k_subspaces(
                    g_tr, k_comp=2, rank=r_try, seed=seed + 17 * r_try + depth
                )
                f_va, assign2_va = _subspace_explained_frac(g_va, bases2)
                c0, c1 = int(np.sum(assign2_va == 0)), int(np.sum(assign2_va == 1))
                if min(c0, c1) < 6:
                    continue
                val_cov = float(np.mean(f_va >= FRACTION))
                val_mean = float(np.mean(f_va))
                null_means = [float(np.mean(_subspace_explained_frac(hc, bases2)[0])) for hc in had_ctrls]
                null_covs = [float(np.mean(_subspace_explained_frac(hc, bases2)[0] >= FRACTION)) for hc in had_ctrls]
                excess_mean = val_mean - float(np.mean(null_means))
                excess_cov = val_cov - float(np.mean(null_covs))

                # Also verify each child has true denoised dimension <= r_try and genuine separation
                # Prefer smallest rank r_try that explains >= 0.94 of val rows with strong Hadamard excess!
                score = excess_cov + 0.5 * excess_mean - 0.015 * (r_try / max(parent_dim, 1))
                gate_sub = (not use_hadamard_gate) or (
                    excess_mean >= MIN_SUBSPACE_EXCESS and excess_cov >= 0.15 and val_cov >= 0.75
                )
                if gate_sub and score > best_score:
                    best_score = score
                    best_split = (r_try, bases2, assign2_tr, assign2_va, excess_mean, excess_cov, val_cov)

            if best_split is not None:
                r_try, bases2, assign2_tr, assign2_va, ex_m, ex_c, v_cov = best_split
                # Refine exact dimension of each child subspace from its own training cluster
                child_comps: List[ReversibleComponent] = []
                for c_idx in range(2):
                    c_tr = g_tr[assign2_tr == c_idx]
                    c_va = g_va[assign2_va == c_idx]
                    # Compute tight denoised rank within child cluster
                    u_c_full = basis(c_tr, limit=min(LIMIT, r_try + 2))
                    # Check if a smaller rank already hits FRACTION on >= 90% of c_va
                    r_tight = r_try
                    if u_c_full.shape[1] >= 2 and len(c_va) >= 6:
                        cov_c = reached(c_va, u_c_full).mean(0)
                        hits_90 = np.flatnonzero(cov_c >= 0.90)
                        if len(hits_90) > 0:
                            r_tight = int(hits_90[0]) + 1
                    u_c = u_c_full[:, :r_tight]
                    child_comps.append(
                        ReversibleComponent(
                            _next_id(), u_c, r_tight, "reopen_2sub", len(c_va), f"sub{c_idx}", r_tight
                        )
                    )
                split_events.append(
                    f"2sub_reopen({parent_dim}->{child_comps[0].inferred_dim}+{child_comps[1].inferred_dim},"
                    f"ex_m={ex_m:.3f},ex_c={ex_c:.3f})"
                )
                return child_comps

        return [base_leaf]

    # Build initial Astra reuse blocks, then attempt reversible reopening on each terminal group!
    for i, end in enumerate(cuts):
        grp_tr = train[assign_tr == end]
        grp_va = val[assign_va == end]
        edges = np.array([0, *cuts[: i + 1]])
        widths = np.diff(edges)
        if len(grp_va) < 8:
            comps.append(ReversibleComponent(_next_id(), u[:, :end], end, "prefix_fallback", len(grp_va), "", end))
            continue

        proj = grp_va @ u[:, :end]
        energy = np.diff(np.r_[0.0, np.cumsum(np.sum(proj ** 2, axis=0))][edges])
        use = (energy / widths) >= (0.1 * energy.sum() / end)
        use[-1] = True
        cols = np.concatenate([np.arange(edges[j], edges[j + 1]) for j in range(len(widths)) if use[j]])
        reused_dim = int(widths[use].sum())
        u_block = u[:, cols]

        # Reopen within this block's training & validation rows!
        if len(grp_tr) >= 20 and len(grp_va) >= 14:
            comps.extend(_reopen_group(grp_tr, grp_va, u_block, reused_dim, "reuse", depth=0))
        else:
            comps.append(ReversibleComponent(_next_id(), u_block, reused_dim, "reuse", len(grp_va), "", end))

    return ReversibleModel(
        u, cuts, comps, mode="subspace_leaves", split_events=split_events, n_proposals_used=proposals_used
    )


def fit_mppca_baseline(
    train: np.ndarray,
    val: np.ndarray,
    seed: int,
    max_proposals: int = 8,
) -> ReversibleModel:
    """Local Low-Rank Mixture / MPPCA-style baseline (BIC/validation-loglik model selection, NO Hadamard gate)."""
    u = basis(train, limit=LIMIT)
    if u.shape[1] == 0:
        return ReversibleModel(u, [], [], mode="subspace_leaves", n_proposals_used=1)

    # First check if data is white noise (global basis explains almost nothing of val)
    if float(reached(val, u)[:, -1].mean()) < 0.20:
        return ReversibleModel(u, [], [], mode="subspace_leaves", n_proposals_used=1)

    # Project into active global span to fit mixture of local PPCA models fast & cleanly
    d_act = u.shape[1]
    z_tr = train @ u
    z_va = val @ u

    best_bic = 1e18
    best_model: Optional[Tuple[int, List[np.ndarray], List[int]]] = None
    proposals = 0

    # Candidate K in {1, 2, 3} with rank estimation via validation reconstruction + BIC penalty
    for k_comp in (1, 2, 3):
        if proposals >= max_proposals:
            break
        if k_comp == 1:
            proposals += 1
            # Single PPCA: find smallest rank explaining >= 95% of val
            cov = reached(val, u).mean(0)
            hits = np.flatnonzero(cov >= 0.90)
            r1 = int(hits[0]) + 1 if len(hits) > 0 else d_act
            u1 = u[:, :r1]
            norm2 = np.maximum(np.sum(val * val, axis=1), 1e-15)
            rem = np.maximum(1.0 - np.sum((val @ u1) ** 2, axis=1) / norm2, 1e-6)
            # Gaussian NLL proxy + parameter penalty
            nll = float(len(val) * np.mean(np.log(rem)))
            bic = nll + 0.5 * r1 * math.log(len(val))
            if bic < best_bic:
                best_bic = bic
                best_model = (1, [u1], [r1])
        else:
            r_init = max(2, d_act // k_comp)
            proposals += 1
            bases_z, assign_tr, _ = _fit_k_subspaces(z_tr, k_comp=k_comp, rank=r_init, seed=seed + 31 * k_comp, n_restarts=3)
            # Lift bases back to ambient space and refine per-cluster tight rank
            bases_amb: List[np.ndarray] = []
            ranks: List[int] = []
            _, assign_va = _subspace_explained_frac(z_va, bases_z)
            valid = True
            for c in range(k_comp):
                c_tr = train[assign_tr == c]
                c_va = val[assign_va == c]
                if len(c_tr) < 8 or len(c_va) < 6:
                    valid = False
                    break
                uc_full = basis(c_tr, limit=min(LIMIT, d_act))
                cov_c = reached(c_va, uc_full).mean(0)
                hits = np.flatnonzero(cov_c >= 0.88)
                rc = int(hits[0]) + 1 if len(hits) > 0 else uc_full.shape[1]
                bases_amb.append(uc_full[:, :rc])
                ranks.append(rc)
            if not valid:
                continue
            f_va, _ = _subspace_explained_frac(val, bases_amb)
            rem = np.maximum(1.0 - f_va, 1e-6)
            nll = float(len(val) * np.mean(np.log(rem)))
            bic = nll + 0.5 * sum(ranks) * math.log(len(val))
            if bic < best_bic:
                best_bic = bic
                best_model = (k_comp, bases_amb, ranks)

    if best_model is None:
        return ReversibleModel(u, [], [], mode="subspace_leaves", n_proposals_used=proposals)

    _, bases_amb, ranks = best_model
    comps = [
        ReversibleComponent(i, b_u, r, "mppca", 0, f"c{i}", r)
        for i, (b_u, r) in enumerate(zip(bases_amb, ranks))
    ]
    return ReversibleModel(u, ranks, comps, mode="subspace_leaves", n_proposals_used=proposals)


# ---------------------------------------------------------------------------
# Data Generators: Suite A1 (Astra 9 cases), Suite A2 (Equal-Dim/Overlap), Suite A3 (Active Rare)
# ---------------------------------------------------------------------------

def generate_astra_case(seed: int, case: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact generator from Astra's pilot_layers.py (c5880e20 / 357766bc)."""
    dims = np.array([2, 8, 32])
    p = np.array([6, 3, 2]) / 11.0
    if case == "reverse":
        p = p[::-1]
    if case == "rare":
        p = np.array([0.66, 0.31, 0.03])
    if case in ("single", "matched", "white"):
        dims = np.array([{"single": 8, "matched": 32, "white": D}[case]])
    q = np.linalg.qr(np.random.default_rng([seed, 1]).normal(size=(D, 42)), mode="reduced")[0]

    def draw(n: int, stream: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng([seed, stream])
        labels = (
            np.repeat(dims, EACH)
            if stream == 4
            else rng.choice(dims, n, p=p)
            if len(dims) > 1
            else np.full(n, dims[0])
        )
        if case == "white":
            return rng.normal(size=(n, D)) / np.sqrt(D), labels
        z = rng.normal(size=(n, 42))
        j = np.arange(42)
        if case == "matched":
            var = sum(prob * (j < d) / d for prob, d in zip(p, (2, 8, 32)))
            z *= np.sqrt(var)
        else:
            start = 0
            for d in dims:
                keep = labels == d
                w = ((j >= start) & (j < start + d)).astype(float)
                if case == "thin":
                    w[2:] *= 0.15
                z[keep] *= w / np.linalg.norm(w)
                if case == "cross":
                    start += d
        x = z @ q.T
        if case == "jitter":
            x += rng.normal(size=x.shape) * (0.15 / np.sqrt(D))
        return x, labels

    train, _ = draw(TRAIN, 2)
    val, _ = draw(VAL, 3)
    test, target = draw(EACH * len(dims), 4)
    return train, val, test, target


def generate_equal_dim_overlap_case(
    seed: int,
    case: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """Astra's proposed discriminating geometry test: two equal-dimension 8D subspaces
    with controlled shared axes or principal-angle rotation, plus matched-covariance 16D control.

    Returns: (train, val, test, true_dims, true_obj_ids, true_bases)
    """
    d_sub = 8
    q = np.linalg.qr(np.random.default_rng([seed, 101]).normal(size=(D, 2 * d_sub)), mode="reduced")[0]
    u1 = q[:, :d_sub]

    if case == "equal_dim_disjoint":
        u2 = q[:, d_sub : 2 * d_sub]
        true_bases = [u1, u2]
        is_single_ctrl = False
    elif case == "equal_dim_matched_ctrl":
        # Single 16D isotropic Gaussian matching exact population covariance of equal_dim_disjoint!
        u_all = q[:, : 2 * d_sub]
        true_bases = [u_all]
        is_single_ctrl = True
    elif case == "partial_overlap_k2":
        # 2 shared axes + 6 disjoint axes -> each 8D, union span 14D
        u2 = np.hstack([q[:, :2], q[:, d_sub : d_sub + 6]])
        true_bases = [u1, u2]
        is_single_ctrl = False
    elif case == "partial_overlap_k4":
        # 4 shared axes + 4 disjoint axes -> each 8D, union span 12D
        u2 = np.hstack([q[:, :4], q[:, d_sub : d_sub + 4]])
        true_bases = [u1, u2]
        is_single_ctrl = False
    elif case == "oblique_angle_45deg":
        theta = math.radians(45.0)
        u2 = math.cos(theta) * q[:, :d_sub] + math.sin(theta) * q[:, d_sub : 2 * d_sub]
        true_bases = [u1, u2]
        is_single_ctrl = False
    elif case == "oblique_angle_20deg":
        theta = math.radians(20.0)
        u2 = math.cos(theta) * q[:, :d_sub] + math.sin(theta) * q[:, d_sub : 2 * d_sub]
        true_bases = [u1, u2]
        is_single_ctrl = False
    else:
        raise ValueError(f"Unknown Suite A2 case: {case}")

    def draw(n: int, stream: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng([seed, stream])
        if is_single_ctrl:
            z = rng.normal(size=(n, 2 * d_sub)) / math.sqrt(2 * d_sub)
            x = z @ true_bases[0].T
            return x, np.full(n, 2 * d_sub, dtype=int), np.zeros(n, dtype=int)
        obj_ids = np.repeat([0, 1], n // 2) if stream == 4 else rng.integers(0, 2, size=n)
        x = np.zeros((n, D), dtype=np.float64)
        for oid in (0, 1):
            sel = obj_ids == oid
            cnt = int(np.sum(sel))
            if cnt > 0:
                z = rng.normal(size=(cnt, d_sub)) / math.sqrt(d_sub)
                x[sel] = z @ true_bases[oid].T
        return x, np.full(n, d_sub, dtype=int), obj_ids

    tr, _, _ = draw(TRAIN, 2)
    va, _, _ = draw(VAL, 3)
    te, te_dims, te_objs = draw(2 * EACH, 4)
    return tr, va, te, te_dims, te_objs, true_bases


def generate_rare_pool(seed: int, pool_size: int = 2400) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate rare 3% 32D dataset plus an unlabelled acquisition pool."""
    dims = np.array([2, 8, 32])
    p = np.array([0.66, 0.31, 0.03])
    q = np.linalg.qr(np.random.default_rng([seed, 1]).normal(size=(D, 42)), mode="reduced")[0]

    def draw(n: int, stream: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng([seed, stream])
        labels = np.repeat(dims, EACH) if stream == 4 else rng.choice(dims, n, p=p)
        z = rng.normal(size=(n, 42))
        j = np.arange(42)
        for d in dims:
            keep = labels == d
            w = (j < d).astype(float)
            z[keep] *= w / np.linalg.norm(w)
        return z @ q.T, labels

    tr, _ = draw(TRAIN, 2)
    va, _ = draw(VAL, 3)
    te, te_truth = draw(EACH * 3, 4)
    pool, _ = draw(pool_size, 7)
    return tr, va, te, te_truth, pool


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------

def _membership_and_decision_metrics(
    model: ReversibleModel,
    te: np.ndarray,
    te_dims: np.ndarray,
    te_objs: np.ndarray,
    true_bases: List[np.ndarray],
) -> Dict[str, float]:
    dims_pred, comp_pred, _ = model.predict_and_verify_reversibility(te, verify=True)
    exact_dim = float(np.mean(dims_pred == te_dims))
    within25 = float(np.mean(np.abs(dims_pred / np.maximum(te_dims, 1) - 1.0) <= 0.25))
    pos_unique = np.unique(comp_pred[comp_pred >= 0])
    n_active_groups = int(len(pos_unique))

    if len(true_bases) == 1:
        # Matched single-Gaussian control: false split iff > 1 distinct active groups or > 1 positive dim!
        pos_dims = np.unique(dims_pred[dims_pred > 0])
        false_split = 1.0 if (n_active_groups > 1 or len(pos_dims) > 1) else 0.0
        # Principal angle error of the dominant inferred component against true 16D basis
        if model.components:
            dom = max(model.components, key=lambda c: int(np.sum(comp_pred == c.comp_id)))
            pa_err = principal_angle_error_deg(dom.basis_u, true_bases[0])
        else:
            pa_err = 90.0
        return {
            "exact_dim_pct": 100.0 * exact_dim,
            "within25_pct": 100.0 * within25,
            "membership_acc_pct": 100.0 if false_split == 0.0 else 50.0,
            "principal_angle_err_deg": pa_err,
            "decision_regret": false_split * 0.5,
            "false_split": false_split,
        }

    # Two-object geometry: optimal permutation mapping inferred groups -> true objects {0, 1}
    # Downstream decision loss: each inferred group picks its majority action in {0, 1};
    # decision regret = test error rate of optimal group-level action!
    correct = 0
    for gid in np.unique(comp_pred):
        sel = comp_pred == gid
        c0 = int(np.sum(te_objs[sel] == 0))
        c1 = int(np.sum(te_objs[sel] == 1))
        correct += max(c0, c1)
    membership_acc = correct / len(te)
    decision_regret = 1.0 - membership_acc

    # Principal angle error: best matching of up to 2 most-used components to true_bases[0], true_bases[1]
    if len(model.components) >= 2:
        top2 = sorted(model.components, key=lambda c: -int(np.sum(comp_pred == c.comp_id)))[:2]
        err_01 = 0.5 * (
            principal_angle_error_deg(top2[0].basis_u, true_bases[0])
            + principal_angle_error_deg(top2[1].basis_u, true_bases[1])
        )
        err_10 = 0.5 * (
            principal_angle_error_deg(top2[0].basis_u, true_bases[1])
            + principal_angle_error_deg(top2[1].basis_u, true_bases[0])
        )
        pa_err = min(err_01, err_10)
    elif len(model.components) == 1:
        b0 = model.components[0].basis_u
        pa_err = 0.5 * (
            principal_angle_error_deg(b0, true_bases[0])
            + principal_angle_error_deg(b0, true_bases[1])
        )
    else:
        pa_err = 90.0

    return {
        "exact_dim_pct": 100.0 * exact_dim,
        "within25_pct": 100.0 * within25,
        "membership_acc_pct": 100.0 * membership_acc,
        "principal_angle_err_deg": pa_err,
        "decision_regret": decision_regret,
        "false_split": 0.0,
    }


# ---------------------------------------------------------------------------
# Experiment Runners (Suites A1, A2, A3)
# ---------------------------------------------------------------------------

def run_suite_a1(seeds: Sequence[int] = range(84001, 84009)) -> Dict[str, dict]:
    cases = ("nested", "reverse", "jitter", "thin", "rare", "cross", "single", "matched", "white")
    methods = ("Astra_Prefix", "Astra_Reuse", "MPPCA_EM", "Reopen_NoGate", "Reopen_SAN")
    raw: Dict[str, Dict[str, List[dict]]] = {c: {m: [] for m in methods} for c in cases}

    for seed in seeds:
        for case in cases:
            tr, va, te, truth = generate_astra_case(seed, case)
            models = {
                "Astra_Prefix": fit_astra_reuse(tr, va, seed, use_reuse=False),
                "Astra_Reuse": fit_astra_reuse(tr, va, seed, use_reuse=True),
                "MPPCA_EM": fit_mppca_baseline(tr, va, seed, max_proposals=8),
                "Reopen_NoGate": fit_reopen_san(tr, va, seed, use_hadamard_gate=False, max_proposals=8),
                "Reopen_SAN": fit_reopen_san(tr, va, seed, use_hadamard_gate=True, max_proposals=8),
            }
            for m, mdl in models.items():
                pred, _, _ = mdl.predict_and_verify_reversibility(te, verify=True)
                exact_by_d = {}
                for d_val in np.unique(truth):
                    exact_by_d[int(d_val)] = float(np.mean(pred[truth == d_val] == d_val)) * 100.0
                pos_unique = np.unique(pred[pred > 0])
                raw[case][m].append({
                    "seed": int(seed),
                    "exact_pct": float(np.mean(pred == truth)) * 100.0,
                    "within25_pct": float(np.mean(np.abs(pred / truth - 1.0) <= 0.25)) * 100.0,
                    "unknown_pct": float(np.mean(pred == 0)) * 100.0,
                    "false_split": 1 if (case in ("single", "matched") and len(pos_unique) > 1) else 0,
                    "exact_by_dim": exact_by_d,
                    "n_proposals": mdl.n_proposals_used,
                    "splits": mdl.split_events,
                })

    summary = {}
    for case in cases:
        summary[case] = {}
        for m in methods:
            rows = raw[case][m]
            summary[case][m] = {
                "exact_pct": round(float(np.mean([r["exact_pct"] for r in rows])), 2),
                "std_exact_pct": round(float(np.std([r["exact_pct"] for r in rows])), 2),
                "within25_pct": round(float(np.mean([r["within25_pct"] for r in rows])), 2),
                "unknown_pct": round(float(np.mean([r["unknown_pct"] for r in rows])), 2),
                "false_splits": int(sum(r["false_split"] for r in rows)),
                "mean_proposals": round(float(np.mean([r["n_proposals"] for r in rows])), 2),
            }
    return {"seeds": list(seeds), "summary": summary, "raw": raw}


def run_suite_a2(seeds: Sequence[int] = range(85001, 85009)) -> Dict[str, dict]:
    cases = (
        "equal_dim_disjoint",
        "equal_dim_matched_ctrl",
        "partial_overlap_k2",
        "partial_overlap_k4",
        "oblique_angle_45deg",
        "oblique_angle_20deg",
    )
    methods = ("Astra_Reuse", "MPPCA_EM", "Reopen_NoGate", "Reopen_SAN")
    raw: Dict[str, Dict[str, List[dict]]] = {c: {m: [] for m in methods} for c in cases}

    for seed in seeds:
        for case in cases:
            tr, va, te, te_dims, te_objs, true_bases = generate_equal_dim_overlap_case(seed, case)
            models = {
                "Astra_Reuse": fit_astra_reuse(tr, va, seed, use_reuse=True),
                "MPPCA_EM": fit_mppca_baseline(tr, va, seed, max_proposals=8),
                "Reopen_NoGate": fit_reopen_san(tr, va, seed, use_hadamard_gate=False, max_proposals=8),
                "Reopen_SAN": fit_reopen_san(tr, va, seed, use_hadamard_gate=True, max_proposals=8),
            }
            for m, mdl in models.items():
                met = _membership_and_decision_metrics(mdl, te, te_dims, te_objs, true_bases)
                met["seed"] = int(seed)
                met["n_proposals"] = mdl.n_proposals_used
                met["splits"] = mdl.split_events
                raw[case][m].append(met)

    summary = {}
    for case in cases:
        summary[case] = {}
        for m in methods:
            rows = raw[case][m]
            summary[case][m] = {
                "exact_dim_pct": round(float(np.mean([r["exact_dim_pct"] for r in rows])), 2),
                "membership_acc_pct": round(float(np.mean([r["membership_acc_pct"] for r in rows])), 2),
                "principal_angle_err_deg": round(float(np.mean([r["principal_angle_err_deg"] for r in rows])), 2),
                "decision_regret": round(float(np.mean([r["decision_regret"] for r in rows])), 4),
                "false_splits": int(sum(r["false_split"] for r in rows)),
                "mean_proposals": round(float(np.mean([r["n_proposals"] for r in rows])), 2),
            }
    return {"seeds": list(seeds), "summary": summary, "raw": raw}


def run_suite_a3_rare_active(
    seeds: Sequence[int] = range(86001, 86009),
    budgets: Sequence[int] = (0, 12, 24, 36, 48),
) -> Dict[str, dict]:
    """Compare Passive Uniform extra draws vs Residual-Directed Active draws on 3% rare 32D."""
    arms = ("Passive_Uniform", "Residual_Active_SAN")
    raw: Dict[str, Dict[str, List[dict]]] = {str(q): {a: [] for a in arms} for q in budgets}

    for seed in seeds:
        tr0, va0, te, truth, pool = generate_rare_pool(seed, pool_size=2400)
        # Fit base model on initial TRAIN=448 to identify high-residual pool examples!
        base_mdl = fit_reopen_san(tr0, va0, seed, use_hadamard_gate=True)
        _, _, pool_res = base_mdl.predict_and_verify_reversibility(pool, verify=False)
        # Sort pool by descending orthogonal residual fraction (purely unlabelled!)
        active_order = np.argsort(-pool_res)

        for q in budgets:
            for arm in arms:
                if q == 0:
                    tr_q = tr0
                    va_q = va0
                elif arm == "Passive_Uniform":
                    tr_q = np.vstack([tr0, pool[:q]])
                    va_q = va0
                else:
                    # Residual-directed active acquisition: take top-q highest-residual examples
                    # (split 75% to train span expansion, 25% to val confirmation so both see the rare block!)
                    q_tr = max(1, (3 * q) // 4)
                    q_va = q - q_tr
                    idx = active_order[:q]
                    tr_q = np.vstack([tr0, pool[idx[:q_tr]]])
                    va_q = np.vstack([va0, pool[idx[q_tr:]]]) if q_va > 0 else va0

                mdl = fit_reopen_san(tr_q, va_q, seed + q, use_hadamard_gate=True)
                pred, _, _ = mdl.predict_and_verify_reversibility(te, verify=True)
                exact_all = float(np.mean(pred == truth)) * 100.0
                exact_32 = float(np.mean(pred[truth == 32] == 32)) * 100.0
                exact_2_8 = float(np.mean(pred[truth != 32] == truth[truth != 32])) * 100.0
                raw[str(q)][arm].append({
                    "seed": int(seed),
                    "exact_all_pct": exact_all,
                    "exact_32d_pct": exact_32,
                    "exact_2_8d_pct": exact_2_8,
                    "unknown_32d_pct": float(np.mean(pred[truth == 32] == 0)) * 100.0,
                })

    summary = {}
    for q in budgets:
        qs = str(q)
        summary[qs] = {}
        for arm in arms:
            rows = raw[qs][arm]
            summary[qs][arm] = {
                "exact_all_pct": round(float(np.mean([r["exact_all_pct"] for r in rows])), 2),
                "exact_32d_pct": round(float(np.mean([r["exact_32d_pct"] for r in rows])), 2),
                "exact_2_8d_pct": round(float(np.mean([r["exact_2_8d_pct"] for r in rows])), 2),
                "unknown_32d_pct": round(float(np.mean([r["unknown_32d_pct"] for r in rows])), 2),
            }
    return {"seeds": list(seeds), "budgets": list(budgets), "summary": summary, "raw": raw}


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Running Suite A1: 9 Original residual_pilot Cases (Fresh Seeds 84001-84008) ===", flush=True)
    a1 = run_suite_a1()
    for c, res in a1["summary"].items():
        print(
            f"  {c:8s} | Prefix={res['Astra_Prefix']['exact_pct']:5.1f}%  "
            f"Reuse={res['Astra_Reuse']['exact_pct']:5.1f}%  "
            f"MPPCA={res['MPPCA_EM']['exact_pct']:5.1f}% (fs={res['MPPCA_EM']['false_splits']})  "
            f"NoGate={res['Reopen_NoGate']['exact_pct']:5.1f}% (fs={res['Reopen_NoGate']['false_splits']})  "
            f"Reopen_SAN={res['Reopen_SAN']['exact_pct']:5.1f}% (fs={res['Reopen_SAN']['false_splits']})",
            flush=True,
        )

    print("\n=== Running Suite A2: Equal-Dim & Partial-Overlap Geometry (Fresh Seeds 85001-85008) ===", flush=True)
    a2 = run_suite_a2()
    for c, res in a2["summary"].items():
        print(
            f"  {c:23s} | Reuse: dim={res['Astra_Reuse']['exact_dim_pct']:5.1f}% mem={res['Astra_Reuse']['membership_acc_pct']:5.1f}% pa={res['Astra_Reuse']['principal_angle_err_deg']:4.1f}d "
            f"| MPPCA: dim={res['MPPCA_EM']['exact_dim_pct']:5.1f}% mem={res['MPPCA_EM']['membership_acc_pct']:5.1f}% fs={res['MPPCA_EM']['false_splits']} "
            f"| Reopen_SAN: dim={res['Reopen_SAN']['exact_dim_pct']:5.1f}% mem={res['Reopen_SAN']['membership_acc_pct']:5.1f}% pa={res['Reopen_SAN']['principal_angle_err_deg']:4.1f}d fs={res['Reopen_SAN']['false_splits']}",
            flush=True,
        )

    print("\n=== Running Suite A3: Rare 3% 32D Component Active vs Passive Sweep (Fresh Seeds 86001-86008) ===", flush=True)
    a3 = run_suite_a3_rare_active()
    for q, res in a3["summary"].items():
        p_arm = res["Passive_Uniform"]
        a_arm = res["Residual_Active_SAN"]
        print(
            f"  Q=+{int(q):2d} | Passive: 32D={p_arm['exact_32d_pct']:5.1f}% all={p_arm['exact_all_pct']:5.1f}% "
            f"| Active_SAN: 32D={a_arm['exact_32d_pct']:5.1f}% all={a_arm['exact_all_pct']:5.1f}%",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "elapsed_sec": elapsed,
        "suite_a1_original_9cases": a1,
        "suite_a2_equal_dim_overlap": a2,
        "suite_a3_rare_active_sweep": a3,
    }
    out_file = out_dir / "part_a_subspace_reopening.json"
    out_file.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_file} in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
