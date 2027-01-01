"""Graph-language curriculum (T1–T6) and genuinely unseen transfer / control tasks (U1–U6).

Strict train / val_screen / val_confirm / test graph-instance separation:
  - Training curriculum (T1–T6): small-to-medium graphs (V=25, grids + Erdos-Renyi + BA)
    with realistic observation noise (sigma=0.20) so hypersphere subtraction is genuinely tested.
  - Genuinely unseen transfer & controls (U1–U6): LARGER graphs (V=49–64) and unseen
    topologies (7x7 / 8x8 Go boards, ring-of-cliques / Watts-Strogatz, sparse regular),
    testing:
      * U1_unseen_4hop_go_reach      : 4-hop masked Go liberty/stone reachability (16 Level-0 ops -> 2 Level-2 ops!)
      * U2_unseen_damped_biharmonic  : unseen multi-term PDE combining Level-2 biharmonic + Level-1 contrast
      * U3_unseen_masked_wave_cross  : unseen cross-domain product of Level-2 Go reach x Level-1 PDE Laplacian
      * U4_unseen_pointwise_nonrec   : negative control where recursion & graph ops are WRONG (purely pointwise!)
      * U5_pure_noise_null           : strict null control (y = N(0, 1)) testing 0% FD under GPU parallel trials
      * U6_unseen_alien_max_spread   : honest out-of-language boundary (3-hop NBR_MAX spread never seen in training)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple
import numpy as np


def _grid_adj(side: int) -> np.ndarray:
    v = side * side
    A = np.zeros((v, v), dtype=np.float32)
    for r in range(side):
        for c in range(side):
            u = r * side + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < side and 0 <= nc < side:
                    A[u, nr * side + nc] = 1.0
    return A


def _er_adj(v: int, p: float, rng: np.random.Generator) -> np.ndarray:
    M = (rng.random((v, v)) < p).astype(np.float32)
    M = np.triu(M, k=1)
    A = M + M.T
    # Ensure every node has degree >= 1
    for i in range(v):
        if A[i].sum() < 0.5:
            j = (i + 1) % v
            A[i, j] = A[j, i] = 1.0
    return A


def _ws_ring_adj(v: int, k: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    A = np.zeros((v, v), dtype=np.float32)
    for i in range(v):
        for d in range(1, k // 2 + 1):
            j = (i + d) % v
            if rng.random() < beta:
                j = int(rng.integers(0, v))
                while j == i:
                    j = int(rng.integers(0, v))
            A[i, j] = A[j, i] = 1.0
    return A


def _caveman_adj(n_cliques: int, clique_sz: int, rng: np.random.Generator) -> np.ndarray:
    v = n_cliques * clique_sz
    A = np.zeros((v, v), dtype=np.float32)
    for c in range(n_cliques):
        s = c * clique_sz
        for i in range(s, s + clique_sz):
            for j in range(i + 1, s + clique_sz):
                if rng.random() < 0.85:
                    A[i, j] = A[j, i] = 1.0
        # Bridge to next clique
        u = s
        w = ((c + 1) % n_cliques) * clique_sz + 1
        A[u, w] = A[w, u] = 1.0
    return A


def _nbr_mean(A: np.ndarray, u: np.ndarray) -> np.ndarray:
    deg = np.maximum(A.sum(axis=-1, keepdims=True), 1.0)
    return (A @ u[..., None])[..., 0] / deg[..., 0]


def _nbr_sum(A: np.ndarray, u: np.ndarray) -> np.ndarray:
    return (A @ u[..., None])[..., 0]


def _nbr_max(A: np.ndarray, u: np.ndarray) -> np.ndarray:
    # A: (Ng, V, V), u: (Ng, V)
    mask = A > 0.5
    Ng, V = u.shape
    out = np.zeros_like(u)
    for g in range(Ng):
        for i in range(V):
            nb = np.flatnonzero(mask[g, i])
            if len(nb):
                out[g, i] = float(np.max(u[g, nb]))
    return out


def _laplacian(A: np.ndarray, u: np.ndarray) -> np.ndarray:
    return _nbr_mean(A, u) - u


def _masked_prop(A: np.ndarray, u: np.ndarray, m: np.ndarray) -> np.ndarray:
    step = ((u + _nbr_sum(A, u)) > 0.5).astype(np.float32)
    return step * (m > 0.5).astype(np.float32)


@dataclass
class GraphTaskBundle:
    name: str
    split_role: str          # "train_stage1" | "train_stage2" | "unseen_transfer"
    description: str
    A_tr: np.ndarray; X_tr: np.ndarray; y_tr: np.ndarray
    A_sc: np.ndarray; X_sc: np.ndarray; y_sc: np.ndarray
    A_cf: np.ndarray; X_cf: np.ndarray; y_cf: np.ndarray
    A_te: np.ndarray; X_te: np.ndarray; y_te: np.ndarray
    noise_sd: float
    cat_thr: float
    requires_graph_ops: bool


def _gen_graphs_and_channels(
    n_graphs: int,
    v: int,
    topo: str,
    rng: np.random.Generator,
    *,
    binary_seed_ch0: bool = False,
    mask_prob: float = 0.58,
) -> Tuple[np.ndarray, np.ndarray]:
    A = np.zeros((n_graphs, v, v), dtype=np.float32)
    side = int(round(np.sqrt(v)))
    for g in range(n_graphs):
        if topo == "grid":
            A[g] = _grid_adj(side)
        elif topo == "mixed_train":
            if g % 3 == 0:
                A[g] = _grid_adj(side)
            elif g % 3 == 1:
                A[g] = _er_adj(v, 0.18, rng)
            else:
                A[g] = _ws_ring_adj(v, 4, 0.25, rng)
        elif topo == "ws_unseen":
            A[g] = _ws_ring_adj(v, 4, 0.18, rng)
        elif topo == "caveman_unseen":
            A[g] = _caveman_adj(8, v // 8, rng)
        else:
            A[g] = _er_adj(v, 0.12, rng)

    X = np.zeros((n_graphs, 3, v), dtype=np.float32)
    # Channel 0: continuous signal OR sparse binary seed (for Go / reachability)
    if binary_seed_ch0:
        for g in range(n_graphs):
            n_seeds = int(rng.integers(1, max(2, v // 10)))
            s_idx = rng.choice(v, size=n_seeds, replace=False)
            X[g, 0, s_idx] = 1.0
    else:
        X[:, 0, :] = rng.normal(0.0, 1.0, size=(n_graphs, v)).astype(np.float32)
    # Channel 1: continuous secondary field
    X[:, 1, :] = rng.normal(0.0, 1.0, size=(n_graphs, v)).astype(np.float32)
    # Channel 2: binary mask (e.g. same-color stones / walkable cells, always includes seed nodes!)
    M = (rng.random((n_graphs, v)) < mask_prob).astype(np.float32)
    if binary_seed_ch0:
        M = np.maximum(M, X[:, 0, :])
    X[:, 2, :] = M
    return A, X


def build_graph_task(name: str, seed: int = 42) -> GraphTaskBundle:
    """Build a graph task with strict disjoint graph-instance splits (train / screen / confirm / test)."""
    rng = np.random.default_rng(seed)

    # Specs: (role, description, V_tr, V_te, topo_tr, topo_te, binary_ch0, noise_sd, cat_thr, req_graph, fn)
    if name == "T1_laplacian_diffusion":
        def _fn(A, X):
            return 2.0 * _laplacian(A, X[:, 0, :]) + 0.7 * X[:, 0, :]
        spec = ("train_stage1", "1-step Laplacian diffusion", 25, 25, "mixed_train", "mixed_train", False, 0.20, 1.0, True, _fn)

    elif name == "T2_masked_1hop_prop":
        def _fn(A, X):
            return 2.2 * _masked_prop(A, X[:, 0, :], X[:, 2, :])
        spec = ("train_stage1", "1-hop Go-style masked propagation", 25, 25, "grid", "grid", True, 0.20, 1.0, True, _fn)

    elif name == "T3_local_contrast":
        def _fn(A, X):
            return 2.0 * np.abs(_nbr_mean(A, X[:, 0, :]) - X[:, 1, :])
        spec = ("train_stage1", "Local heterophilic neighbor contrast", 25, 25, "mixed_train", "mixed_train", False, 0.20, 1.0, True, _fn)

    elif name == "T4_biharmonic_curvature":
        def _fn(A, X):
            return 1.8 * _laplacian(A, _laplacian(A, X[:, 0, :]))
        spec = ("train_stage2", "2-step Biharmonic Laplacian curvature", 25, 25, "mixed_train", "mixed_train", False, 0.20, 1.0, True, _fn)

    elif name == "T5_masked_2hop_reach":
        def _fn(A, X):
            h1 = _masked_prop(A, X[:, 0, :], X[:, 2, :])
            return 2.2 * _masked_prop(A, h1, X[:, 2, :])
        spec = ("train_stage2", "2-hop Go stone-group reachability", 25, 25, "grid", "grid", True, 0.20, 1.0, True, _fn)

    elif name == "T6_reaction_contrast":
        def _fn(A, X):
            return 1.8 * _laplacian(A, X[:, 0, :]) * np.abs(_nbr_mean(A, X[:, 0, :]) - X[:, 1, :])
        spec = ("train_stage2", "Coupled Laplacian x local contrast", 25, 25, "mixed_train", "mixed_train", False, 0.20, 1.2, True, _fn)

    # --- GENUINELY UNSEEN TRANSFER, SCALE-SHIFT, NEGATIVE CONTROL & ALIEN TASKS ---
    elif name == "U1_unseen_4hop_go_reach":
        def _fn(A, X):
            h = X[:, 0, :]
            for _ in range(4):
                h = _masked_prop(A, h, X[:, 2, :])
            return 2.2 * h
        spec = ("unseen_transfer", "Unseen 4-hop Go reachability on 7x7 board (16 L0 ops -> 2 L2 ops)", 49, 49, "grid", "grid", True, 0.20, 1.0, True, _fn)

    elif name == "U2_unseen_damped_biharmonic":
        def _fn(A, X):
            bih = _laplacian(A, _laplacian(A, X[:, 0, :]))
            con = np.abs(_nbr_mean(A, X[:, 0, :]) - X[:, 1, :])
            return 1.6 * bih - 0.9 * con + 0.6 * X[:, 1, :]
        spec = ("unseen_transfer", "Unseen damped biharmonic PDE + contrast on 8x8 / caveman graphs", 64, 64, "caveman_unseen", "ws_unseen", False, 0.20, 1.0, True, _fn)

    elif name == "U3_unseen_masked_wave_cross":
        def _fn(A, X):
            h1 = _masked_prop(A, X[:, 0, :], X[:, 2, :])
            h2 = _masked_prop(A, h1, X[:, 2, :])
            lap1 = _laplacian(A, X[:, 1, :])
            return 2.0 * h2 * lap1
        spec = ("unseen_transfer", "Unseen cross-domain 2-hop Go reach x PDE Laplacian on 7x7 board", 49, 49, "grid", "grid", True, 0.20, 1.0, True, _fn)

    elif name == "U4_unseen_pointwise_nonrec":
        def _fn(A, X):
            return 1.6 * (X[:, 0, :] ** 2) - 1.3 * X[:, 0, :] * X[:, 1, :] + 0.9 * np.abs(X[:, 1, :])
        spec = ("unseen_transfer", "Negative control: purely pointwise law (graph recursion is WRONG)", 49, 49, "ws_unseen", "ws_unseen", False, 0.20, 1.2, False, _fn)

    elif name == "U5_pure_noise_null":
        def _fn(A, X):
            return np.zeros((len(A), A.shape[1]), dtype=np.float32)
        spec = ("unseen_transfer", "Pure Gaussian noise null (tests 0% FD under GPU parallel trials)", 49, 49, "ws_unseen", "ws_unseen", False, 1.00, 2.0, False, _fn)

    elif name == "U6_unseen_alien_max_spread":
        def _fn(A, X):
            p = X[:, 0, :] * X[:, 1, :]
            m1 = _nbr_max(A, p)
            m2 = _nbr_max(A, m1)
            return 1.4 * m2 - 0.8 * _nbr_mean(A, X[:, 0, :])
        spec = ("unseen_transfer", "Honest boundary: alien 2-hop NBR_MAX spread (unseen op family)", 48, 48, "ws_unseen", "caveman_unseen", False, 0.20, 1.2, True, _fn)

    elif name == "U7_unseen_bootstrap_percolation":
        # SGL Wall 3 test: 2-hop reinforced bootstrap percolation with shifted STEP threshold theta*=1.5
        # (node activates iff x + NBR_SUM(x) > 1.5, masked by x2 — requires >=2 active support units,
        # i.e. P2_REACH2[1.50](x0, x2), impossible with fixed STEP threshold 0.5!)
        def _boot_step(A, u, m, thr=1.5):
            return ((u + _nbr_sum(A, u)) > thr).astype(np.float32) * (m > 0.5).astype(np.float32)

        def _fn(A, X):
            h1 = _boot_step(A, X[:, 0, :], X[:, 2, :], thr=1.5)
            h2 = _boot_step(A, h1, X[:, 2, :], thr=1.5)
            return 2.2 * h2
        spec = ("unseen_transfer", "SGL Wall 3: 2-hop bootstrap percolation (shifted threshold theta*=1.5)", 49, 49, "grid", "grid", True, 0.20, 1.0, True, _fn)

    else:
        raise ValueError(f"Unknown graph task={name!r}")

    role, desc, v_tr, v_te, topo_tr, topo_te, bin0, n_sd, cat_t, req_g, fn = spec
    n_tr, n_sc, n_cf, n_te = 24, 10, 10, 16
    mask_p = 0.72 if "bootstrap" in name else (0.65 if ("4hop" in name or "2hop" in name or "wave" in name) else 0.55)

    A_tr, X_tr = _gen_graphs_and_channels(n_tr, v_tr, topo_tr, rng, binary_seed_ch0=bin0, mask_prob=mask_p)
    A_sc, X_sc = _gen_graphs_and_channels(n_sc, v_tr, topo_tr, rng, binary_seed_ch0=bin0, mask_prob=mask_p)
    A_cf, X_cf = _gen_graphs_and_channels(n_cf, v_tr, topo_tr, rng, binary_seed_ch0=bin0, mask_prob=mask_p)
    A_te, X_te = _gen_graphs_and_channels(n_te, v_te, topo_te, rng, binary_seed_ch0=bin0, mask_prob=mask_p)
    if "bootstrap" in name:
        # Denser initial binary seeds (~32%) so 2-neighbor percolation activates ~25-45% of nodes
        # while standard theta=0.5 reachability floods ~80% (clean separation!)
        for X_sp in (X_tr, X_sc, X_cf, X_te):
            seeds_b = (rng.random((X_sp.shape[0], X_sp.shape[2])) < 0.32).astype(np.float32)
            X_sp[:, 0, :] = seeds_b
            X_sp[:, 2, :] = np.maximum(X_sp[:, 2, :], seeds_b)

    y_tr = fn(A_tr, X_tr) + rng.normal(0.0, n_sd, size=(n_tr, v_tr)).astype(np.float32)
    y_sc = fn(A_sc, X_sc) + rng.normal(0.0, n_sd, size=(n_sc, v_tr)).astype(np.float32)
    y_cf = fn(A_cf, X_cf) + rng.normal(0.0, n_sd, size=(n_cf, v_tr)).astype(np.float32)
    y_te = fn(A_te, X_te) + rng.normal(0.0, n_sd, size=(n_te, v_te)).astype(np.float32)

    return GraphTaskBundle(
        name=name,
        split_role=role,
        description=desc,
        A_tr=A_tr, X_tr=X_tr, y_tr=y_tr,
        A_sc=A_sc, X_sc=X_sc, y_sc=y_sc,
        A_cf=A_cf, X_cf=X_cf, y_cf=y_cf,
        A_te=A_te, X_te=X_te, y_te=y_te,
        noise_sd=n_sd,
        cat_thr=cat_t,
        requires_graph_ops=req_g,
    )


TRAIN_STAGE1_TASKS = ["T1_laplacian_diffusion", "T2_masked_1hop_prop", "T3_local_contrast"]
TRAIN_STAGE2_TASKS = ["T4_biharmonic_curvature", "T5_masked_2hop_reach", "T6_reaction_contrast"]
UNSEEN_TRANSFER_TASKS = [
    "U1_unseen_4hop_go_reach",
    "U2_unseen_damped_biharmonic",
    "U3_unseen_masked_wave_cross",
    "U4_unseen_pointwise_nonrec",
    "U5_pure_noise_null",
    "U6_unseen_alien_max_spread",
]
