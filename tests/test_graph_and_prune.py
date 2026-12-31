"""Unit tests for Universal Graph-Walk Primitives & Opt-In MDL Prune/Swap (`enable_prune_replace`)."""
from __future__ import annotations

import numpy as np


def test_graph_walk_solves_arbitrary_length_2d_chain_boundary():
    """Verify universal BFS component walk extracts exact boundary count on a 6-stone snake."""
    from san.hasa import extract_seed_walk_features, grid_to_graph

    board = np.zeros((5, 5), dtype=np.int64)
    # 6-stone L-shaped black snake starting at (2, 2) -> node 12
    snake = [(2, 2), (2, 3), (2, 4), (1, 4), (0, 4), (0, 3)]
    for r, c in snake:
        board[r, c] = 1
    board[1, 3] = -1  # 1 opponent stone touching the snake
    ns, adj = grid_to_graph(board)
    vals, names, _ = extract_seed_walk_features(ns, adj, seed_node=12, boundary_states=(0, -1))
    d = dict(zip(names, vals))
    assert d["walk_comp_size"] == 6.0
    assert d["walk_boundary_state_-1"] == 1.0
    # Empty liberties around this 6-stone snake: (2,1),(1,2),(3,2),(3,3),(3,4),(0,2) = 6
    assert d["walk_boundary_state_0"] == 6.0


def test_whole_graph_invariants_cycles_and_diameter():
    """Verify whole-graph topological invariants on a 6-node cycle + 1 tail leaf (7 nodes, 7 edges, 1 ring)."""
    from san.hasa import extract_whole_graph_features

    # Benzene-like 6-cycle (nodes 0..5, label 6) + 1 hetero leaf (node 6, label 8) attached to node 0
    ns = [6, 6, 6, 6, 6, 6, 8]
    adj = [[1, 5, 6], [0, 2], [1, 3], [2, 4], [3, 5], [4, 0], [0]]
    vals, names, _ = extract_whole_graph_features(ns, adj)
    d = dict(zip(names, vals))
    assert d["g_n_nodes"] == 7.0
    assert d["g_n_edges"] == 7.0
    assert d["g_rings"] == 1.0
    assert d["g_n_leaves"] == 1.0
    assert d["g_n_branch"] == 1.0
    assert d["g_diameter"] == 4.0
    assert d["g_max_homog_comp"] == 6.0
    assert d["g_hetero_edges"] == 1.0


def test_enable_prune_replace_removes_redundant_scaffolding_with_zero_null_fp():
    """Verify opt-in backward MDL pruning cleans redundant terms without false alarms on null."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(1301)
    X_tr = rng.uniform(-2.0, 2.0, size=(700, 4))
    X_va = rng.uniform(-2.0, 2.0, size=(350, 4))
    X_te = rng.uniform(-2.0, 2.0, size=(300, 4))
    # True signal depends ONLY on x0, seeded with a noisy initial irrelevant feature x3
    y_tr = 2.0 * X_tr[:, 0] + rng.normal(0.0, 0.1, len(X_tr))
    y_va = 2.0 * X_va[:, 0] + rng.normal(0.0, 0.1, len(X_va))

    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        initial_features=[{"kind": "linear", "indices": [3]}],
        strategy={"interaction_order": 1, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=5),
        seed=1301,
    )
    sess.run(max_rounds=5)
    fids = {sp.feature_id for sp in sess.active_features}
    assert "linear_0" in fids
    assert "linear_3" not in fids  # pruned cleanly!
    assert sess.evaluate_test(X_te, 2.0 * X_te[:, 0])["r2"] > 0.99

    # Null control -> 0 active features
    sn = SANSession(
        X_tr, rng.normal(0, 1, len(X_tr)), X_va, rng.normal(0, 1, len(X_va)),
        strategy={"interaction_order": 2, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=5),
        seed=1302,
    )
    sn.run(max_rounds=5)
    assert len(sn.active_features) == 0
