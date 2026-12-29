"""Domain-independent core primitives for Visionary Creativity & OOD Generalisation:
  - Signed Autoseed peak/hole discovery (`autoseed_graph.kmer_nd` + Poisson deviance)
  - PMI combinatorial rewiring matrices
  - Open-World Anti-Fog Visionary Frontier metrics (no closed softmax, no muddy-fog loophole!)
  - Domain Exhaustion estimators (Heaps' law saturation, realizable hole fraction, collision decay).
"""
from __future__ import annotations

import math
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
from autoseed_graph import kmer_nd


def signed_poisson_z(obs: np.ndarray, exp: np.ndarray) -> np.ndarray:
    """Exact signed Poisson deviance z-score (finite at obs == 0, per lean4_autoseed)."""
    obs = np.asarray(obs, dtype=np.float64)
    exp = np.maximum(np.asarray(exp, dtype=np.float64), 1e-9)
    ratio = np.where(obs > 0, obs / exp, 1.0)
    dev = 2.0 * np.maximum(0.0, np.where(obs > 0, obs * np.log(ratio) - (obs - exp), exp))
    return np.sign(obs - exp) * np.sqrt(dev)


def count_k3_tensor(seqs: Sequence[np.ndarray], V: int) -> np.ndarray:
    valid = [np.asarray(s, dtype=np.uint8) for s in seqs if len(s) >= 3]
    if not valid:
        return np.zeros((V, V, V), dtype=np.int64)
    counts = kmer_nd.count_patches(valid, shape=(3,))
    tensor = np.zeros((V, V, V), dtype=np.int64)
    for k, c in counts.items():
        tensor[int(k[0]), int(k[1]), int(k[2])] = int(c)
    return tensor


def markov1_expected_k3(seqs: Sequence[np.ndarray], V: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 1st-order Markov null expectation for all V^3 3-mers + transition matrix P(next|curr)."""
    c2 = np.zeros((V, V), dtype=np.float64)
    total_tri = 0
    for s in seqs:
        if len(s) < 3:
            continue
        total_tri += len(s) - 2
        np.add.at(c2, (s[:-1], s[1:]), 1.0)
    p_ab = (c2 + 1e-6) / (c2.sum() + 1e-6 * V * V)
    p_c_given_b = (c2 + 1e-6) / (c2.sum(axis=1, keepdims=True) + 1e-6 * V)
    exp = total_tri * p_ab[:, :, None] * p_c_given_b[None, :, :]
    return exp, p_c_given_b


def discover_signed_autoseed_k3(
    seqs: Sequence[np.ndarray],
    V: int,
    z_pos: float = 2.5,
    z_neg: float = -2.5,
    min_obs: int = 5,
    lam_min: float = 5.0,
) -> Dict[str, object]:
    """Run real `autoseed_graph.kmer_nd.local_maxima` over the complete V^3 Huddinge-1 grid
    for BOTH positive peaks and support-floored negative forbidden holes."""
    obs = count_k3_tensor(seqs, V)
    exp, p_trans = markov1_expected_k3(seqs, V)
    z = signed_poisson_z(obs, exp)

    pos_scores = {}
    neg_scores = {}
    pos_sig, neg_sig = set(), set()
    for a in range(V):
        for b in range(V):
            for c in range(V):
                bk = bytes((a, b, c))
                zi = float(z[a, b, c])
                pos_scores[bk] = zi if obs[a, b, c] >= min_obs else -1e9
                neg_scores[bk] = (-zi) if exp[a, b, c] >= lam_min else -1e9
                if zi >= z_pos and obs[a, b, c] >= min_obs:
                    pos_sig.add((a, b, c))
                if zi <= z_neg and exp[a, b, c] >= lam_min:
                    neg_sig.add((a, b, c))

    pos_peaks = [(tuple(int(x) for x in p), float(sc))
                 for p, sc in kmer_nd.local_maxima(pos_scores, shape=(3,), min_score=z_pos)]
    neg_holes = [(tuple(int(x) for x in p), float(sc))
                 for p, sc in kmer_nd.local_maxima(neg_scores, shape=(3,), min_score=-z_neg)]
    return dict(
        obs=obs, exp=exp, z=z, p_trans=p_trans,
        pos_peaks=pos_peaks, neg_holes=neg_holes,
        pos_sig=pos_sig, neg_sig=neg_sig,
    )


def pmi_matrix_lags(seqs: Sequence[np.ndarray], V: int, lags=(1, 2, 3)) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.zeros(V, dtype=np.float64)
    c = np.zeros((V, V), dtype=np.float64)
    for s in seqs:
        np.add.at(u, s, 1.0)
        for lag in lags:
            if len(s) > lag:
                np.add.at(c, (s[:-lag], s[lag:]), 1.0)
    pu = (u + 1.0) / (u.sum() + V)
    pc = (c + 0.5) / (c.sum() + 0.5 * V * V)
    pmi = np.log2(pc / (pu[:, None] * pu[None, :] + 1e-12))
    return pmi, c, u


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64) + 1e-12
    q = np.asarray(q, dtype=np.float64) + 1e-12
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def estimate_heaps_exhaustion(
    seqs: Sequence[np.ndarray],
    V: int,
    checkpoints: Sequence[int],
    n_shuffles: int = 5,
    seed: int = 42,
) -> Dict[str, object]:
    """Measure symbolic domain saturation (Heaps' law exponent beta for V_unique(N) ~ c * N^beta
    and Autoseed peak / realizable hole counts as corpus size grows)."""
    rng = np.random.default_rng(seed)
    N = len(seqs)
    cks = [n for n in checkpoints if n <= N]
    if not cks or cks[-1] != N:
        cks.append(N)

    # Track unique observed 3-mers, Autoseed positive peaks, and realizable forbidden holes
    uniq_curves = {n: [] for n in cks}
    peak_curves = {n: [] for n in cks}
    hole_curves = {n: [] for n in cks}

    for sh in range(n_shuffles):
        perm = rng.permutation(N)
        for n in cks:
            sub = [seqs[i] for i in perm[:n]]
            d = discover_signed_autoseed_k3(sub, V, min_obs=3, lam_min=5.0)
            uniq_curves[n].append(int((d["obs"] >= 3).sum()))
            peak_curves[n].append(len(d["pos_peaks"]))
            hole_curves[n].append(len(d["neg_holes"]))

    ns = np.array(cks, dtype=np.float64)
    u_mean = np.array([float(np.mean(uniq_curves[n])) for n in cks])
    p_mean = np.array([float(np.mean(peak_curves[n])) for n in cks])
    h_mean = np.array([float(np.mean(hole_curves[n])) for n in cks])

    # Fit Heaps' law exponent beta on log(ns) vs log(u_mean)
    beta_uniq = float(np.polyfit(np.log(ns), np.log(np.maximum(u_mean, 1.0)), 1)[0]) if len(ns) >= 2 else 0.0
    # Occupancy fraction of total V^3 space & realizable (exp >= 5) space
    full_d = discover_signed_autoseed_k3(seqs, V, min_obs=3, lam_min=5.0)
    n_expected_cells = int((full_d["exp"] >= 5.0).sum())
    n_occupied_expected = int(((full_d["exp"] >= 5.0) & (full_d["obs"] >= 3)).sum())
    n_unoccupied_holes = int(((full_d["exp"] >= 5.0) & (full_d["z"] <= -2.5)).sum())

    return dict(
        checkpoints=[int(x) for x in cks],
        mean_unique_k3=[round(x, 1) for x in u_mean],
        mean_pos_peaks=[round(x, 2) for x in p_mean],
        mean_neg_holes=[round(x, 2) for x in h_mean],
        heaps_beta_k3=round(beta_uniq, 4),
        total_v3_space=int(V ** 3),
        k3_coverage_frac=round(float(u_mean[-1]) / float(V ** 3), 4),
        expected_support_cells=n_expected_cells,
        occupied_expected_frac=round(n_occupied_expected / max(n_expected_cells, 1), 4),
        remaining_depleted_hole_cells=n_unoccupied_holes,
        remaining_hole_frac_of_expected=round(n_unoccupied_holes / max(n_expected_cells, 1), 4),
    )
