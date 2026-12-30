#!/usr/bin/env python3
"""
Empirical Test: Can Higher-Order Musical Abstractions ("Classical", "Rock/Groove", etc.)
Be Derived Unsupervised From the Data — And Does a Multi-Level Hierarchy Beat Flat Pots?
========================================================================================
Zero human labels enter clustering or compression!
  1. Builds the 247-song similarity graph Laplacian spectral embedding.
  2. Builds a strict UNSUPERVISED HIERARCHICAL TREE (Ward agglomerative tree on the
     normalized spectral Laplacian embedding — a nested hierarchy at K = 1, 2, 3, 6, 12):
       - Level 0 (K=1):  Universal Music Prior
       - Level 1 (K=2):  Data-derived Macro-Superfamilies (e.g. Groove/Guitar vs. Counterpoint/Chromatic?)
       - Level 2 (K=3):  3-Way Superfamilies
       - Level 3 (K=6):  Mid-Order Style Pots
       - Level 4 (K=12): Fine-Grained Artist/Idiom Shards
       - Level 5 (Song): Online Per-Song Causal Self-Abstractor
  3. Audits EVERY level with:
       - Exact Leave-One-Song-Out lossless bits/note (with full tree-path MDL header!)
       - Multi-level Hierarchical Tree Shrinkage (combining ALL levels Song->12->6->2->1)
         vs. Flat K=1, Flat K=2, Flat K=6, Flat K=12!
       - Independent post-hoc NMI & group-composition audit against hidden human labels
         (showing where data agrees with human genres AND where music structure crosses them!).
"""

import collections
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from signed_recursive_autoseed.benchmark_autoseed_compression import (
    _interp_prob,
    build_ngram_tables,
    restore_song,
    song_to_streams,
    subtract_song,
)
from signed_recursive_autoseed.discover_graph_style_pots import load_247_songs_with_artist_and_group

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument")


def multilevel_tree_codelength(
    seq: List[int],
    alpha_sz: int,
    level_tables: List,
    level_weights: List[float],
    alpha_atlas: float = 0.35,
    header_bits: float = 0.0,
) -> float:
    """
    Causal lossless arithmetic-coding codelength using a nested multi-level hierarchy of
    data-derived abstractions (`level_tables` = [Fine, Mid, Macro, Global]) shrunk together
    with weights `level_weights` (sum=1), blended with the online per-song local self-abstractor!
    """
    loc_tri = collections.defaultdict(collections.Counter)
    loc_bi = collections.defaultdict(collections.Counter)
    loc_uni = collections.Counter()
    loc_tot = 0

    tots = [sum(tbl[2].values()) for tbl in level_tables]
    total_bits = header_bits
    for t, x in enumerate(seq):
        p_atlas = 0.0
        for tbl, tot, w in zip(level_tables, tots, level_weights):
            if w > 0.0:
                p_atlas += w * _interp_prob(x, t, seq, alpha_sz, tbl[0], tbl[1], tbl[2], tot)
        p_loc = _interp_prob(x, t, seq, alpha_sz, loc_tri, loc_bi, loc_uni, loc_tot, d1=0.35, d2=0.8, d3=0.8)
        w_a = alpha_atlas + (1.0 - alpha_atlas) * math.exp(-t / 18.0)
        p = w_a * p_atlas + (1.0 - w_a) * p_loc
        total_bits += -math.log2(max(p, 1e-12))

        loc_uni[x] += 1
        loc_tot += 1
        if t >= 1:
            loc_bi[seq[t - 1]][x] += 1
        if t >= 2:
            loc_tri[(seq[t - 2], seq[t - 1])][x] += 1
    return total_bits / len(seq)


def main():
    t0 = time.time()
    print("=== UNSUPERVISED HIERARCHICAL ABSTRACTION DISCOVERY (247 REAL SONGS, ZERO LABELS) ===", flush=True)
    songs = load_247_songs_with_artist_and_group()

    # Keep valid songs
    valid_songs, iv_seqs, rhy_seqs = [], [], []
    for s in songs:
        ivs, rhys = song_to_streams(s["notes"], max_notes=240)
        if len(ivs) >= 24:
            valid_songs.append(s)
            iv_seqs.append(ivs)
            rhy_seqs.append(rhys)

    N = len(valid_songs)
    X = np.vstack([s["feat16"] for s in valid_songs])
    Z = (X - np.mean(X, axis=0)) / np.maximum(np.std(X, axis=0), 1e-8)

    # 1. Symmetric k-NN Similarity Graph + Normalized Laplacian Spectral Embedding (6D)
    sq_d = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)
    sigma2 = float(np.median(sq_d[sq_d > 0])) * 0.45
    W = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in np.argsort(sq_d[i])[1:11]:
            w_ij = math.exp(-sq_d[i, j] / max(sigma2, 1e-6))
            W[i, j] = max(W[i, j], w_ij)
            W[j, i] = max(W[j, i], w_ij)
    deg = np.sum(W, axis=1)
    L_sym = np.eye(N) - np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-12))) @ W @ np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    evals, evecs = np.linalg.eigh(L_sym)
    U = evecs[:, :8]
    U_norm = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)

    # Spectral eigengap inspection (what natural scales does the graph itself suggest?)
    gaps = [(k, round(float(evals[k] - evals[k - 1]), 4)) for k in range(1, 12)]
    print(f"  Laplacian Eigenvalues (0..9): {[round(float(e), 4) for e in evals[:10]]}", flush=True)
    print(f"  Top Spectral Eigengaps (K, Δλ): {sorted(gaps, key=lambda x: -x[1])[:5]}", flush=True)

    # 2. STRICTLY NESTED UNSUPERVISED HIERARCHY (Ward Agglomerative Tree on Spectral Embedding!)
    # Every K=12 node is a strict child of a K=6 node, which is a strict child of K=3 and K=2!
    levels_K = [1, 2, 3, 6, 12]
    lvl_labels: Dict[int, np.ndarray] = {1: np.zeros(N, dtype=int)}
    for K in [2, 3, 6, 12]:
        agg = AgglomerativeClustering(n_clusters=K, linkage="ward")
        lvl_labels[K] = agg.fit_predict(U_norm)

    # Post-hoc audit against hidden human labels (NEVER used to build the tree!)
    human_groups = [s["group"] for s in valid_songs]
    print("\n--- 1. WHAT HIGHER-ORDER ABSTRACTIONS EMERGE PURELY FROM DATA? ---", flush=True)
    tree_report = {}
    for K in [2, 3, 6, 12]:
        labs = lvl_labels[K]
        nmi = normalized_mutual_info_score(human_groups, labs)
        ari = adjusted_rand_score(human_groups, labs)
        print(f"\n  [LEVEL K={K:2d}] Post-hoc alignment vs. hidden 5 human genres: NMI={nmi:.3f}, ARI={ari:.3f}", flush=True)
        nodes = []
        # Sort clusters by chromaticism for readability
        order = sorted(range(K), key=lambda c: float(np.mean(X[labs == c, 12])))
        for c in order:
            idx = np.where(labs == c)[0]
            g_cnt = collections.Counter(valid_songs[i]["group"] for i in idx)
            a_cnt = collections.Counter(valid_songs[i]["artist"] for i in idx)
            xc = np.mean(X[idx], axis=0)
            # Parent in coarser level
            parent_k = {2: 1, 3: 2, 6: 3, 12: 6}[K]
            parent_c = int(collections.Counter(lvl_labels[parent_k][idx]).most_common(1)[0][0])
            top_g_str = ", ".join(f"{g}:{v}" for g, v in g_cnt.most_common(3))
            top_a_str = ", ".join(a for a, _ in a_cnt.most_common(3))
            if K <= 6:
                print(f"    Node C{c} (n={len(idx):3d}, parent=L{parent_k}.C{parent_c}) | Chrom={xc[12]:.2f} Offbt={xc[8]:.2f} Step={xc[9]:.2f} Leap={xc[10]:.2f} | Groups=[{top_g_str}] | Artists=[{top_a_str}]", flush=True)
            nodes.append({
                "node_id": int(c),
                "parent_level": parent_k,
                "parent_id": parent_c,
                "n": int(len(idx)),
                "chromatic_rate": round(float(xc[12]), 3),
                "offbeat_rate": round(float(xc[8]), 3),
                "stepwise_rate": round(float(xc[9]), 3),
                "wide_leap_rate": round(float(xc[10]), 3),
                "groups": dict(g_cnt.most_common(5)),
                "top_artists": [a for a, _ in a_cnt.most_common(4)],
            })
        tree_report[f"K={K}"] = {"nmi": round(float(nmi), 3), "ari": round(float(ari), 3), "nodes": nodes}

    # 3. EXACT LOSO MDL COMPRESSION TEST ACROSS EVERY LEVEL + FULL NESTED TREE!
    tables = {}
    for K in levels_K:
        tables[K] = [build_ngram_tables([iv_seqs[i] for i in range(N) if lvl_labels[K][i] == c]) for c in range(K)]

    configs = [
        ("Flat K=1 (Universal Global Only)",               [1],          [1.0],                   0.0),
        ("Flat K=2 (Macro Superfamilies + Global)",        [2, 1],       [0.60, 0.40],            math.log2(2)),
        ("Flat K=3 (3-Way Superfamilies + Global)",        [3, 1],       [0.60, 0.40],            math.log2(3)),
        ("Flat K=6 (6 Style Pots + Global)",               [6, 1],       [0.55, 0.45],            math.log2(6)),
        ("Flat K=12 (12 Fine Shards + Global)",            [12, 1],      [0.45, 0.55],            math.log2(12)),
        ("FULL TREE (K=12 -> K=6 -> K=2 -> K=1 Nested!)",  [12, 6, 2, 1],[0.25, 0.25, 0.25, 0.25],math.log2(12)),
        ("3-TIER TREE (K=6 -> K=2 -> K=1 Nested!)",        [6, 2, 1],    [0.35, 0.35, 0.30],      math.log2(6)),
    ]

    scores = {name: [] for name, _, _, _ in configs}
    for i in range(N):
        seq = iv_seqs[i]
        # Subtract song i from its node at every level (exact LOSO!)
        for K in levels_K:
            subtract_song(*tables[K][lvl_labels[K][i]], seq)

        for name, ks, ws, hdr in configs:
            lt = [tables[K][lvl_labels[K][i]] for K in ks]
            b = multilevel_tree_codelength(seq, 25, lt, ws, alpha_atlas=0.35, header_bits=hdr)
            scores[name].append(b)

        for K in levels_K:
            restore_song(*tables[K][lvl_labels[K][i]], seq)

    print("\n--- 2. EXACT LOSO MDL COMPRESSION BY ABSTRACTION HIERARCHY (BITS / NOTE, INCL. HEADER) ---", flush=True)
    comp_report = []
    base = np.array(scores["Flat K=1 (Universal Global Only)"])
    for name, ks, ws, hdr in configs:
        arr = np.array(scores[name])
        mb = float(np.mean(arr))
        wins = int(np.sum(arr < base))
        print(f"  {name:48s} | {mb:.4f} b/note (hdr={hdr:.2f}b) | Beats K=1 on {wins:3d}/{N} ({100*wins/N:4.1f}%)", flush=True)
        comp_report.append({
            "config": name,
            "mean_bpn": round(mb, 4),
            "header_bits": round(hdr, 2),
            "beats_k1_pct": round(100.0 * wins / N, 1),
        })

    # Also test pure static atlas compression (alpha_atlas=1.0, NO per-song online cache) so we see the
    # PURE prior gain of higher-order abstractions on COLD-START (first 30 notes of a brand-new tune)!
    print("\n--- 3. COLD-START (FIRST 24 NOTES) PRIOR GAIN OF HIERARCHICAL ABSTRACTIONS (α=1.0) ---", flush=True)
    cold_scores = {name: [] for name, _, _, _ in configs}
    for i in range(N):
        seq_full = iv_seqs[i]
        seq_cold = seq_full[:24]
        for K in levels_K:
            subtract_song(*tables[K][lvl_labels[K][i]], seq_full)
        for name, ks, ws, hdr in configs:
            lt = [tables[K][lvl_labels[K][i]] for K in ks]
            b = multilevel_tree_codelength(seq_cold, 25, lt, ws, alpha_atlas=1.0, header_bits=hdr)
            cold_scores[name].append(b)
        for K in levels_K:
            restore_song(*tables[K][lvl_labels[K][i]], seq_full)

    cold_base = np.array(cold_scores["Flat K=1 (Universal Global Only)"])
    cold_report = []
    for name, ks, ws, hdr in configs:
        arr = np.array(cold_scores[name])
        mb = float(np.mean(arr))
        wins = int(np.sum(arr < cold_base))
        print(f"  {name:48s} | {mb:.4f} b/note | Beats K=1 on {wins:3d}/{N} ({100*wins/N:4.1f}%)", flush=True)
        cold_report.append({"config": name, "cold24_bpn": round(mb, 4), "beats_k1_pct": round(100.0 * wins / N, 1)})

    out_p = os.path.join(OUT_DIR, "hierarchical_abstractions_audit.json")
    with open(out_p, "w") as f:
        json.dump({
            "n_songs": N,
            "laplacian_evals_top10": [round(float(e), 4) for e in evals[:10]],
            "top_eigengaps": sorted(gaps, key=lambda x: -x[1])[:5],
            "tree": tree_report,
            "full_song_mdl": comp_report,
            "cold_start_24notes": cold_report,
        }, f, indent=2)
    print(f"\nDONE ({round(time.time()-t0, 1)}s) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
