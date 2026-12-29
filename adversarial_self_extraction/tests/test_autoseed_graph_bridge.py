"""Unit tests for the real compiled C-core `autoseed_graph` bridge (`fastmotifs` + `kmer_nd`)."""
from __future__ import annotations

import networkx as nx
import numpy as np

from adversarial_self_extraction.core.autoseed_graph_bridge import (
    count_graph_motif_in_sample,
    mine_autoseed_graph_contrastive,
    mine_autoseed_graph_oneshot_null,
    mine_kmer_nd_2d_patches,
    verify_autoseed_graph_available,
)


def _make_graph_with_motifs(rng: np.random.Generator, inject_ffl: bool, inject_cycle: bool) -> nx.DiGraph:
    G = nx.DiGraph()
    labels = ["T", "T", "A", "A", "B", "B", "C", "C"]
    for i, lab in enumerate(labels):
        G.add_node(i, label=lab)
    for u in range(len(labels)):
        for v in range(len(labels)):
            if u != v and rng.random() < 0.08:
                G.add_edge(u, v, etype=int(rng.choice([1, 2])))
    if inject_ffl:
        # Plant T(0) -[1]-> A(2), T(0) -[1]-> B(4), A(2) -[1]-> B(4)
        G.add_edge(0, 2, etype=1)
        G.add_edge(0, 4, etype=1)
        G.add_edge(2, 4, etype=1)
    if inject_cycle:
        # Plant A(3) -[1]-> B(5), B(5) -[1]-> C(6), C(6) -[2]-> A(3)
        G.add_edge(3, 5, etype=1)
        G.add_edge(5, 6, etype=1)
        G.add_edge(6, 3, etype=2)
    return G


def test_autoseed_graph_c_core_and_contrastive_recovery():
    info = verify_autoseed_graph_available()
    assert info["fastmotifs_c_core"] is True
    assert info["kmer_nd_available"] is True

    rng = np.random.default_rng(7)
    real_gs = [_make_graph_with_motifs(rng, inject_ffl=True, inject_cycle=False) for _ in range(40)]
    gen_gs = [_make_graph_with_motifs(rng, inject_ffl=False, inject_cycle=True) for _ in range(40)]

    pos_m, neg_m = mine_autoseed_graph_contrastive(
        real_gs, gen_gs,
        w_pos=np.ones(len(real_gs)), w_neg=np.ones(len(gen_gs)),
        ks=(3,), edge_label="etype", edge_label_names={1: "+", 2: "-"},
        min_count=8, top_pos=6, top_neg=6, threads=2,
    )
    assert len(pos_m) >= 1
    assert len(neg_m) >= 1
    # Top positive motif must recover the planted T->A->B FFL
    top_pos_labs = sorted(pos_m[0]["node_labels"])
    assert top_pos_labs == ["A", "B", "T"]
    assert count_graph_motif_in_sample(real_gs[0], pos_m[0]["node_labels"], pos_m[0]["edges"]) >= 1
    # Top negative motif must recover the planted forbidden A->B->C cycle
    top_neg_labs = sorted(neg_m[0]["node_labels"])
    assert top_neg_labs == ["A", "B", "C"]

    # Also verify one-shot Maslov-Sneppen null grower runs cleanly
    oneshot = mine_autoseed_graph_oneshot_null(
        real_gs[:20], k0=2, k_max=3, n_null=5,
        edge_label="etype", edge_label_names={1: "+", 2: "-"},
        min_count=6, shoulders=True, seed=7,
    )
    assert isinstance(oneshot, list)


def test_kmer_nd_2d_patch_recovery():
    rng = np.random.default_rng(11)
    # Real 2D grids have deterministic Rule-110-style (1,0,1)->1 transition; gen is uniform random
    real_g = rng.integers(0, 2, size=(60, 6, 8), dtype=np.int64)
    for g in real_g:
        for r in range(1, 6):
            for c in range(1, 7):
                if g[r - 1, c - 1] == 1 and g[r - 1, c] == 0 and g[r - 1, c + 1] == 1:
                    g[r, c] = 1
    gen_g = rng.integers(0, 2, size=(60, 6, 8), dtype=np.int64)
    mask = np.array([[True, True, True], [False, True, False]], dtype=bool)
    pos_p, neg_p = mine_kmer_nd_2d_patches(
        real_g, gen_g, w_pos=np.ones(60), w_neg=np.ones(60),
        patch_shape=(2, 3), mask=mask, min_count=10, top_pos=6, top_neg=4,
    )
    assert len(pos_p) >= 1
    # Must recover the planted (1, 0, 1) -> 1 transition patch in top candidates!
    assert any(tuple(p["patch"]) == (1, 0, 1, 1) for p in pos_p)
