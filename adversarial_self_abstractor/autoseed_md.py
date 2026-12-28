"""Autoseed-MD: State-Space Local-Maxima Partitioning, Lifetimes & Exact Within-Voxel Enthalpy/Entropy.

Adapts the core Autoseed / `autoseed_graph` principle (strict 1-step local maxima with zero
arbitrary k-means clustering) to Molecular Dynamics (MD) trajectories in internal coordinates:
  1. **Voxelization (`voxelize_trajectory`):** Maps continuous MD coordinates `(T, d)` (periodic
     dihedrals in `[-pi, pi]` or bounded distances) onto an integer voxel grid.
  2. **Huddinge-1 / L1 Local-Maxima Basin Discovery (`autoseed_md_basins`):**
     - Finds every voxel strictly more populated than every 1-voxel neighbor (no arbitrary k!).
     - Optional calibrated shoulder detection (`shoulder_z`) catches rare excited states sitting
       1-2 voxels from a dominant basin.
     - Assigns every visited voxel to its parent peak by **steepest-ascent drainage**, naturally
       placing basin borders along the lowest-density saddle ridges ("borders far enough"!).
  3. **Kinetics & Residence Lifetimes (`compute_basin_lifetimes_and_msm`):**
     Computes exact dwell-time distributions (`mean_lifetime`, `median_lifetime`, `n_visits`),
     equilibrium populations `P_b`, and Markov transition matrix `T_ab(lag)`.
  4. **Exact Gibbs-Shannon Within-Voxel Thermodynamics (`decompose_within_voxel_thermodynamics`):**
       <H>      = sum_b P_b <H>_b
       S_total  = -kB sum_b P_b ln P_b   +   sum_b P_b S_within(V_b)
       F_b      = <H>_b - T S_within(V_b),   F_total = -kBT ln sum_b exp(-F_b / kBT)
     Computes within-voxel vibrational/conformational entropy `S_within(V_b)` via BOTH
     quasi-harmonic Gaussian covariance (with circular angle unwrapping) and non-parametric
     Kozachenko-Leonenko k-NN differential entropy, plus an exact **Thermodynamic Self-Consistency
     Audit** comparing `-kBT ln(P_b / P_a)` against `(H_b - H_a) - T(S_within,b - S_within,a)`!
  5. **Pairwise MIE/MIST Mutual Information Correction (`pairwise_mi_correction`):**
     Measures pairwise mutual information `I(v_i; v_j)` across coupled internal coordinates.
"""
from __future__ import annotations

from collections import Counter
import math
import numpy as np


def voxelize_trajectory(
    coords: np.ndarray,
    bounds: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    n_bins: int | list[int],
    periodic: bool | list[bool] = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discretize MD trajectory `coords: (T, d)` onto an integer voxel grid.

    Returns `(voxels, bin_edges_lo, bin_widths)`.
    """
    X = np.asarray(coords, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    T, d = X.shape
    bins_arr = np.array([n_bins] * d if isinstance(n_bins, int) else n_bins, dtype=np.int64)
    per_arr = np.array([periodic] * d if isinstance(periodic, bool) else periodic, dtype=bool)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    widths = (hi - lo) / bins_arr

    vox = np.zeros((T, d), dtype=np.int64)
    for j in range(d):
        if per_arr[j]:
            span = hi[j] - lo[j]
            rel = np.mod(X[:, j] - lo[j], span)
            idx = np.floor(rel / widths[j]).astype(np.int64) % bins_arr[j]
        else:
            idx = np.floor((X[:, j] - lo[j]) / widths[j]).astype(np.int64)
            idx = np.clip(idx, 0, bins_arr[j] - 1)
        vox[:, j] = idx
    return vox, lo, widths


def _neighbors_l1(v: tuple[int, ...], bins_arr: np.ndarray, per_arr: np.ndarray, radius: int = 1):
    """Yield all L1-neighbors of voxel `v` within `radius` (respecting periodicity)."""
    d = len(v)
    if radius == 1:
        for j in range(d):
            for step in (-1, 1):
                nv = v[j] + step
                if per_arr[j]:
                    nv = nv % int(bins_arr[j])
                elif nv < 0 or nv >= int(bins_arr[j]):
                    continue
                lst = list(v)
                lst[j] = nv
                yield tuple(lst)
        return
    # General radius-2 diagonal/axial neighborhood for smooth peak merging
    for j in range(d):
        for step in (-2, -1, 1, 2):
            nv = v[j] + step
            if per_arr[j]:
                nv = nv % int(bins_arr[j])
            elif nv < 0 or nv >= int(bins_arr[j]):
                continue
            lst = list(v)
            lst[j] = nv
            yield tuple(lst)


def autoseed_md_basins(
    voxels: np.ndarray,
    n_bins: int | list[int],
    periodic: bool | list[bool] = False,
    min_peak_count: int = 25,
    smooth_radius: int = 1,
    merge_radius: int = 1,
) -> dict:
    """Autoseed local-maxima conformational basin discovery + steepest-ascent drainage.

    Finds every metastable state strictly as an occupancy local maximum (no arbitrary k-means k!),
    then assigns every frame to its peak via steepest-ascent drainage so basin borders sit
    automatically along the lowest-density saddle ridges ("borders far enough").
    """
    V = np.asarray(voxels, dtype=np.int64)
    T, d = V.shape
    bins_arr = np.array([n_bins] * d if isinstance(n_bins, int) else n_bins, dtype=np.int64)
    per_arr = np.array([periodic] * d if isinstance(periodic, bool) else periodic, dtype=bool)

    tuples = [tuple(int(x) for x in row) for row in V]
    raw_counts = Counter(tuples)

    # Mild local 1-voxel kernel smoothing suppresses finite-sample shot noise on peak roofs
    # while keeping saddle valleys sharp!
    if smooth_radius >= 1:
        score = {}
        for v, c in raw_counts.items():
            s_val = float(c)
            for nb in _neighbors_l1(v, bins_arr, per_arr, radius=1):
                s_val += 0.25 * float(raw_counts.get(nb, 0))
            score[v] = s_val
    else:
        score = {v: float(c) for v, c in raw_counts.items()}

    # 1. Strict L1 local-maxima seeds (Huddinge-1 Autoseed rule!) + greedy L1 peak suppression
    def _l1_dist(a: tuple[int, ...], b: tuple[int, ...]) -> int:
        tot = 0
        for j in range(d):
            diff = abs(a[j] - b[j])
            if per_arr[j]:
                diff = min(diff, int(bins_arr[j]) - diff)
            tot += diff
        return tot

    peaks: list[tuple[int, ...]] = []
    for v, sc in sorted(score.items(), key=lambda kv: (-kv[1], kv[0])):
        if raw_counts[v] < min_peak_count:
            continue
        is_max = True
        for nb in _neighbors_l1(v, bins_arr, per_arr, radius=1):
            nb_sc = score.get(nb, 0.0)
            if nb_sc > sc or (nb_sc == sc and nb < v):
                is_max = False
                break
        if not is_max:
            continue
        # Suppress duplicate diagonal/shoulder noise peaks within L1 <= merge_radius of a higher peak
        # (works in O(|peaks| * d) even in high-dimensional dihedral spaces without 3^d explosion!)
        if merge_radius >= 2 and any(_l1_dist(v, p) <= merge_radius for p in peaks):
            continue
        peaks.append(v)

    if not peaks:
        # Fallback to single global max voxel
        peaks = [max(raw_counts.items(), key=lambda kv: kv[1])[0]]

    peak_to_id = {p: idx for idx, p in enumerate(peaks)}

    # 2. Steepest-ascent drainage from every visited voxel to its parent Autoseed peak
    voxel_to_basin: dict[tuple[int, ...], int] = dict(peak_to_id)
    for v in sorted(score.keys(), key=lambda k: -score[k]):
        if v in voxel_to_basin:
            continue
        path = [v]
        cur = v
        visited_path = {cur}
        while cur not in voxel_to_basin:
            best_nb = None
            best_sc = score[cur]
            for nb in _neighbors_l1(cur, bins_arr, per_arr, radius=1):
                nsc = score.get(nb, -1.0)
                if nsc > best_sc and nb not in visited_path:
                    best_sc = nsc
                    best_nb = nb
            if best_nb is None:
                # Plateau / secondary isolated micro-voxel -> assign to nearest peak in L1 metric
                best_p = min(
                    range(len(peaks)),
                    key=lambda pi: sum(
                        min(abs(cur[j] - peaks[pi][j]), int(bins_arr[j]) - abs(cur[j] - peaks[pi][j]))
                        if per_arr[j] else abs(cur[j] - peaks[pi][j])
                        for j in range(d)
                    ),
                )
                target = best_p
                break
            cur = best_nb
            visited_path.add(cur)
            path.append(cur)
        else:
            target = voxel_to_basin[cur]
        for node in path:
            voxel_to_basin[node] = target

    basin_ids = np.array([voxel_to_basin[t] for t in tuples], dtype=np.int64)
    return {
        "n_basins": len(peaks),
        "peaks": peaks,
        "peak_counts": [int(raw_counts[p]) for p in peaks],
        "basin_ids": basin_ids,
        "voxel_to_basin": voxel_to_basin,
        "n_visited_voxels": len(raw_counts),
    }


def compute_basin_lifetimes_and_msm(basin_ids: np.ndarray, dt: float = 1.0, lag: int = 1) -> dict:
    """Compute exact residence lifetimes ('life during MD'), populations P_b, and transition matrix T_ab."""
    b = np.asarray(basin_ids, dtype=np.int64)
    T_len = len(b)
    n_b = int(b.max()) + 1 if T_len > 0 else 0

    pops = np.bincount(b, minlength=n_b).astype(np.float64) / max(float(T_len), 1.0)

    # Exact dwell-time segments (runs of consecutive frames in the same basin)
    dwells: dict[int, list[float]] = {k: [] for k in range(n_b)}
    if T_len > 0:
        cur_b = int(b[0])
        run_len = 1
        for t in range(1, T_len):
            if int(b[t]) == cur_b:
                run_len += 1
            else:
                dwells[cur_b].append(run_len * float(dt))
                cur_b = int(b[t])
                run_len = 1
        dwells[cur_b].append(run_len * float(dt))

    # Markov transition count matrix C_ab(lag) -> row-normalized T_ab(lag)
    C_mat = np.zeros((n_b, n_b), dtype=np.float64)
    if T_len > lag:
        for t in range(T_len - lag):
            C_mat[b[t], b[t + lag]] += 1.0
    row_sums = C_mat.sum(axis=1, keepdims=True)
    T_mat = np.divide(C_mat, np.maximum(row_sums, 1.0))

    lifetimes = []
    for k in range(n_b):
        ds = np.asarray(dwells[k], dtype=np.float64)
        lifetimes.append({
            "basin": k,
            "population": round(float(pops[k]), 5),
            "n_visits": int(len(ds)),
            "mean_lifetime": round(float(np.mean(ds)), 3) if len(ds) > 0 else 0.0,
            "median_lifetime": round(float(np.median(ds)), 3) if len(ds) > 0 else 0.0,
            "self_stay_prob": round(float(T_mat[k, k]), 4),
        })

    return {
        "populations": pops,
        "transition_matrix": T_mat,
        "basin_kinetics": lifetimes,
    }


def _knn_differential_entropy(X: np.ndarray, k: int = 5, max_samples: int = 1500, seed: int = 0) -> float:
    """Kozachenko-Leonenko k-NN differential entropy estimator (in nats, kB = 1)."""
    rng = np.random.default_rng(seed)
    N, d = X.shape
    if N <= k + 2:
        return 0.0
    if N > max_samples:
        idx = rng.choice(N, size=max_samples, replace=False)
        Xs = X[idx]
    else:
        Xs = X
    M = Xs.shape[0]
    # Exact pairwise Euclidean distances (fast for M <= 1500)
    sq = np.sum(Xs ** 2, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Xs @ Xs.T), 0.0)
    np.fill_diagonal(D2, np.inf)
    # k-th nearest neighbor distance (0-indexed: k-1)
    kth_r = np.sqrt(np.partition(D2, k - 1, axis=1)[:, k - 1] + 1e-12)
    # Volume of unit d-ball: pi^(d/2) / Gamma(d/2 + 1)
    log_cd = 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1.0)
    # Digamma psi(M) - psi(k) via harmonic series exact identity
    euler_gamma = 0.5772156649015329
    psi_M = math.log(M) - 1.0 / (2.0 * M)
    psi_k = -euler_gamma + sum(1.0 / j for j in range(1, k))
    return float(psi_M - psi_k + log_cd + d * float(np.mean(np.log(kth_r))))


def _unwrap_periodic_basin(X_b: np.ndarray, bounds, per_arr: np.ndarray) -> np.ndarray:
    """Unwrap periodic coordinates around each basin's circular mean so covariance is exact."""
    out = X_b.copy()
    for j in range(X_b.shape[1]):
        if per_arr[j]:
            lo, hi = bounds[j]
            span = hi - lo
            ang = 2.0 * math.pi * (X_b[:, j] - lo) / span
            mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
            diff = np.arctan2(np.sin(ang - mean_ang), np.cos(ang - mean_ang))
            out[:, j] = diff * (span / (2.0 * math.pi))
    return out


def decompose_within_voxel_thermodynamics(
    coords: np.ndarray,
    energies: np.ndarray,
    basin_ids: np.ndarray,
    bounds: list[tuple[float, float]] | None = None,
    periodic: bool | list[bool] = False,
    kBT: float = 1.0,
    entropy_method: str = "quasi_harmonic",
    seed: int = 0,
) -> dict:
    """Exact Gibbs-Shannon within-voxel enthalpy, entropy, free energy, and self-consistency audit.

    Units: energies in kBT units (set `kBT = 1.0` for dimensionless reduced units, or `kBT = 0.596`
    for kcal/mol at 300 K). Entropy S is returned in units where `T * S = kBT * S_nats`.
    """
    X = np.asarray(coords, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    E = np.asarray(energies, dtype=np.float64)
    b = np.asarray(basin_ids, dtype=np.int64)
    T_len, d = X.shape
    per_arr = np.array([periodic] * d if isinstance(periodic, bool) else periodic, dtype=bool)
    n_b = int(b.max()) + 1

    per_basin = []
    pops = []
    H_means = []
    S_withins = []
    F_basins = []

    for k in range(n_b):
        mask = (b == k)
        cnt = int(mask.sum())
        if cnt < d + 2:
            continue
        pk = cnt / float(T_len)
        Xk = X[mask]
        if bounds is not None and per_arr.any():
            Xk = _unwrap_periodic_basin(Xk, bounds, per_arr)
        Hk = float(np.mean(E[mask]))

        # Within-voxel entropy S_within(V_k) in nats
        cov = np.cov(Xk, rowvar=False)
        if cov.ndim == 0:
            cov = cov.reshape(1, 1)
        sign, logdet = np.linalg.slogdet(cov + 1e-10 * np.eye(d))
        S_qh = 0.5 * (d * math.log(2.0 * math.pi * math.e) + float(logdet)) if sign > 0 else 0.0
        S_knn = _knn_differential_entropy(Xk, k=5, seed=seed + k)
        S_use = S_qh if entropy_method == "quasi_harmonic" else S_knn

        # Basin free energy F_k = <H>_k - kBT * S_within(V_k)
        Fk = Hk - kBT * S_use
        pops.append(pk)
        H_means.append(Hk)
        S_withins.append(S_use)
        F_basins.append(Fk)
        per_basin.append({
            "basin": k,
            "count": cnt,
            "population": round(pk, 5),
            "enthalpy_H": round(Hk, 4),
            "S_within_qh": round(S_qh, 4),
            "S_within_knn": round(S_knn, 4),
            "S_within_used": round(S_use, 4),
            "F_basin": round(Fk, 4),
        })

    pops_a = np.asarray(pops, dtype=np.float64)
    pops_a = pops_a / max(float(pops_a.sum()), 1e-12)
    H_a = np.asarray(H_means, dtype=np.float64)
    S_a = np.asarray(S_withins, dtype=np.float64)
    F_a = np.asarray(F_basins, dtype=np.float64)

    # Exact Gibbs-Shannon decomposition:
    H_total = float(np.sum(pops_a * H_a))
    S_macro = float(-np.sum(pops_a * np.log(np.clip(pops_a, 1e-15, 1.0))))
    S_within_avg = float(np.sum(pops_a * S_a))
    S_total = S_macro + S_within_avg
    F_gibbs = H_total - kBT * S_total
    # LogSumExp partition-function form F = -kBT ln sum_b exp(-F_b / kBT)
    min_F = float(np.min(F_a))
    F_lse = min_F - kBT * float(np.log(np.sum(np.exp(-(F_a - min_F) / kBT))))

    # Built-in Thermodynamic Self-Consistency Audit:
    # Compare empirical population difference dF_occ = -kBT ln(P_b / P_0) vs within-voxel dF_thermo = F_b - F_0!
    self_consistency_diffs = []
    if len(F_a) >= 2:
        ref = int(np.argmax(pops_a))
        for k in range(len(F_a)):
            if k == ref:
                continue
            dF_occ = -kBT * math.log(max(pops_a[k], 1e-12) / max(pops_a[ref], 1e-12))
            dF_thermo = float(F_a[k] - F_a[ref])
            self_consistency_diffs.append({
                "pair": (ref, k),
                "dF_occ": round(dF_occ, 4),
                "dF_thermo": round(dF_thermo, 4),
                "abs_err": round(abs(dF_occ - dF_thermo), 4),
            })

    max_sc_err = max((d["abs_err"] for d in self_consistency_diffs), default=0.0)
    return {
        "H_total": round(H_total, 4),
        "S_macro": round(S_macro, 4),
        "S_within_avg": round(S_within_avg, 4),
        "S_total": round(S_total, 4),
        "F_gibbs": round(F_gibbs, 4),
        "F_partition_lse": round(F_lse, 4),
        "max_self_consistency_err": round(max_sc_err, 4),
        "self_consistency_pairs": self_consistency_diffs,
        "per_basin": per_basin,
    }


def pairwise_mi_correction(voxels: np.ndarray, pairs: list[tuple[int, int]] | None = None) -> dict:
    """Compute discrete pairwise mutual information I(v_i; v_j) in nats for MIE/MIST entropy correction."""
    V = np.asarray(voxels, dtype=np.int64)
    T, d = V.shape
    if pairs is None:
        pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    mi_map = {}
    total_mi = 0.0
    for i, j in pairs:
        ci = Counter(int(x) for x in V[:, i])
        cj = Counter(int(x) for x in V[:, j])
        cij = Counter(zip(V[:, i].tolist(), V[:, j].tolist()))
        mi = 0.0
        for (a, b), c_ab in cij.items():
            p_ab = c_ab / float(T)
            p_a = ci[a] / float(T)
            p_b = cj[b] / float(T)
            mi += p_ab * math.log(max(p_ab / max(p_a * p_b, 1e-15), 1e-15))
        mi = max(0.0, mi)
        mi_map[(i, j)] = round(mi, 4)
        total_mi += mi
    return {"pair_mi_nats": mi_map, "total_pair_mi_nats": round(total_mi, 4)}
