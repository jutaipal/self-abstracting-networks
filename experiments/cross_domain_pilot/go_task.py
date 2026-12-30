"""Domain 5: Mini-Go 5x5 (Exact Topological Liberties / Atari & Tromp-Taylor Win).

Pure-NumPy fast 5x5 Go engine with exact connected-component flood-fill liberties, capture
rules, D_4 canonical deduplication (zero rotated/reflected board leakage across splits!),
and compact 2D-CNN baseline support (`grid_shape=(1, 5, 5)`):

  - Task 5A (`go_a_liberties_chain`): Predict exact liberty count of the center Black group
    at (2, 2) from the raw 25-cell 5x5 stone grid {-1, 0, +1}.
    * Topological depth stress-test:
        - k=1 stone: simple 4-neighbor additive count (in-reach for SAN & H0!)
        - k=2, 3 stones: higher-order conditional liberties
        - OOD split: **k >= 4 connected stones** held out from training on k in {1, 2, 3}!
    * Exact D_4 8-fold dihedral symmetry invariance!

  - Task 5B (`go_b_minigo_win`): Binary classification — does Black win a 5x5 Mini-Go game
    from a legal midgame board state (scored via deterministic Monte-Carlo Tromp-Taylor rollouts
    with exact captures and area scoring)?
    * Strictly D_4-canonical-deduplicated; exact D_4 rotation invariance AND Black/White
      color-flip antisymmetry (`P(Black wins | -B) = 1 - P(Black wins | B)`)!
    * OOD split: denser late-midgame boards (14–18 stones vs 8–13 stones in training).
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Set, Tuple

import numpy as np

from .harness import DomainTask

_NEIGHBORS_5: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
for _r in range(5):
    for _c in range(5):
        _nb = []
        for _dr, _dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            _nr, _nc = _r + _dr, _c + _dc
            if 0 <= _nr < 5 and 0 <= _nc < 5:
                _nb.append((_nr, _nc))
        _NEIGHBORS_5[(_r, _c)] = _nb


def _d4_canonical_key(board: np.ndarray) -> bytes:
    """Canonical byte key under all 8 D_4 symmetries of a 5x5 board."""
    b = board
    best = b.tobytes()
    for k in range(4):
        rot = np.rot90(b, k)
        kb = rot.tobytes()
        if kb < best:
            best = kb
        fb = np.fliplr(rot).tobytes()
        if fb < best:
            best = fb
    return best


def _group_and_liberties(board: np.ndarray, r0: int, c0: int) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
    color = int(board[r0, c0])
    assert color != 0
    group: Set[Tuple[int, int]] = {(r0, c0)}
    libs: Set[Tuple[int, int]] = set()
    q = deque([(r0, c0)])
    while q:
        r, c = q.popleft()
        for nr, nc in _NEIGHBORS_5[(r, c)]:
            v = int(board[nr, nc])
            if v == 0:
                libs.add((nr, nc))
            elif v == color and (nr, nc) not in group:
                group.add((nr, nc))
                q.append((nr, nc))
    return group, libs


def _play_move(board: np.ndarray, r: int, c: int, color: int) -> bool:
    """Attempt legal Go move (captures opponent 0-liberty groups; forbids suicide)."""
    if board[r, c] != 0:
        return False
    board[r, c] = color
    captured: List[Tuple[int, int]] = []
    for nr, nc in _NEIGHBORS_5[(r, c)]:
        if board[nr, nc] == -color:
            g, libs = _group_and_liberties(board, nr, nc)
            if len(libs) == 0:
                for gr, gc in g:
                    board[gr, gc] = 0
                    captured.append((gr, gc))
    _, my_libs = _group_and_liberties(board, r, c)
    if len(my_libs) == 0:
        # Illegal suicide -> undo
        board[r, c] = 0
        for gr, gc in captured:
            board[gr, gc] = -color
        return False
    return True


def _tromp_taylor_score(board: np.ndarray, komi: float = 0.0) -> float:
    """Exact Tromp-Taylor area score (Black - White - komi)."""
    b_score = int(np.sum(board == 1))
    w_score = int(np.sum(board == -1))
    visited = np.zeros((5, 5), dtype=bool)
    for r in range(5):
        for c in range(5):
            if board[r, c] != 0 or visited[r, c]:
                continue
            comp = [(r, c)]
            visited[r, c] = True
            q = deque([(r, c)])
            adj_colors = set()
            while q:
                cr, cc = q.popleft()
                for nr, nc in _NEIGHBORS_5[(cr, cc)]:
                    v = int(board[nr, nc])
                    if v == 0 and not visited[nr, nc]:
                        visited[nr, nc] = True
                        comp.append((nr, nc))
                        q.append((nr, nc))
                    elif v != 0:
                        adj_colors.add(v)
            if adj_colors == {1}:
                b_score += len(comp)
            elif adj_colors == {-1}:
                w_score += len(comp)
    return float(b_score - w_score) - komi


def _rollout_black_win_prob(board: np.ndarray, rng: np.random.Generator, n_rollouts: int = 9) -> Tuple[float, float]:
    """Deterministic multi-rollout MC evaluation with exact capture & Tromp-Taylor scoring (komi=0
    for exact color-flip antisymmetry when randomizing first player symmetrically!)."""
    scores = []
    for r_i in range(n_rollouts):
        b = board.copy()
        turn = 1 if (r_i % 2 == 0) else -1  # symmetric turn start for exact color antisymmetry
        passes = 0
        for _ in range(28):
            empties = np.argwhere(b == 0)
            if len(empties) == 0:
                break
            order = rng.permutation(len(empties))
            moved = False
            for oi in order:
                r, c = int(empties[oi, 0]), int(empties[oi, 1])
                # Avoid filling own simple 1-point eye
                nbs = _NEIGHBORS_5[(r, c)]
                if all(b[nr, nc] == turn for nr, nc in nbs):
                    continue
                if _play_move(b, r, c, turn):
                    moved = True
                    break
            if moved:
                passes = 0
            else:
                passes += 1
                if passes >= 2:
                    break
            turn = -turn
        scores.append(_tromp_taylor_score(b, komi=0.0))
    mean_score = float(np.mean(scores))
    win_prob = float(np.mean([1.0 if s > 0 else (0.5 if s == 0 else 0.0) for s in scores]))
    return win_prob, mean_score


def build_go_tasks(seed: int = 2026) -> List[DomainTask]:
    rng = np.random.default_rng(seed + 505)
    tasks: List[DomainTask] = []

    cell_names = [f"g_{r}_{c}" for r in range(5) for c in range(5)]

    # ------------------------------------------------------------------
    # Task 5A: 5x5 Local Go Center-Group Liberty Count (Topological Depth Probe)
    #   ID: center chain size k in {1, 2, 3}
    #   OOD: larger connected chains k >= 4!
    # ------------------------------------------------------------------
    seen_5a: Set[bytes] = set()
    id_X, id_y, id_k = [], [], []
    ood_X, ood_y, ood_k = [], [], []

    while len(id_y) < 3600 or len(ood_y) < 900:
        b = np.zeros((5, 5), dtype=np.int8)
        b[2, 2] = 1  # center stone is always Black
        # Randomly populate other 24 cells with varied densities so k=1,2,3,4+ all occur richly
        p_black = float(rng.uniform(0.15, 0.45))
        p_white = float(rng.uniform(0.15, 0.45))
        u = rng.random((5, 5))
        b = np.where(u < p_black, 1, np.where(u < p_black + p_white, -1, 0)).astype(np.int8)
        b[2, 2] = 1
        grp, libs = _group_and_liberties(b, 2, 2)
        n_libs = len(libs)
        if n_libs == 0:
            continue  # illegal dead center group
        k = len(grp)
        key = _d4_canonical_key(b)
        if key in seen_5a:
            continue
        seen_5a.add(key)
        flat = b.astype(np.float64).ravel()
        if k <= 3 and len(id_y) < 3600:
            id_X.append(flat)
            id_y.append(float(n_libs))
            id_k.append(k)
        elif k >= 4 and len(ood_y) < 900:
            ood_X.append(flat)
            ood_y.append(float(n_libs))
            ood_k.append(k)

    Xg_all = np.vstack(id_X)
    yg_all = np.asarray(id_y, dtype=np.float64)
    kg_all = np.asarray(id_k, dtype=np.int64)
    Xg_ood = np.vstack(ood_X)
    yg_ood = np.asarray(ood_y, dtype=np.float64)

    Xg_tr, yg_tr = Xg_all[:1800], yg_all[:1800]
    Xg_va, yg_va = Xg_all[1800:2700], yg_all[1800:2700]
    Xg_te, yg_te, kg_te = Xg_all[2700:], yg_all[2700:], kg_all[2700:]

    # Rare/hard topological stratum on ID: 3-stone chains or atari (liberties == 1)
    rare_5a = (kg_te == 3) | (yg_te == 1.0)
    cat_thr_5a = 2.0  # >=2 liberties error

    def _d4_rot90_transform(X_raw: np.ndarray) -> Tuple[np.ndarray, float]:
        B = X_raw.reshape(-1, 5, 5)
        B_rot = np.rot90(B, k=1, axes=(1, 2))
        return B_rot.reshape(-1, 25), +1.0

    def _d4_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        B = X_raw.reshape(-1, 5, 5)
        p0 = pred_raw_fn(X_raw)
        p_rot = pred_raw_fn(np.rot90(B, k=1, axes=(1, 2)).reshape(-1, 25))
        p_flip = pred_raw_fn(np.flip(B, axis=2).reshape(-1, 25))
        return {
            "d4_rot90_mae": round(float(np.mean(np.abs(p0 - p_rot))), 5),
            "d4_fliplr_mae": round(float(np.mean(np.abs(p0 - p_flip))), 5),
        }

    tasks.append(DomainTask(
        domain="go",
        task_id="go_a_liberties_chain",
        title="5x5 Go Center-Group Liberties (Chain Depth k<=3 -> k>=4 OOD)",
        task_type="regression",
        data_source="exact_simulation",
        feature_names=cell_names,
        X_train=Xg_tr, y_train=yg_tr, X_val=Xg_va, y_val=yg_va,
        X_test_id=Xg_te, y_test_id=yg_te, X_test_ood=Xg_ood, y_test_ood=yg_ood,
        rare_mask_id=rare_5a, rare_label="chain_k3_or_atari",
        cat_threshold=cat_thr_5a,
        symmetry_probe=_d4_sym_probe,
        symmetry_transform=_d4_rot90_transform,
        grid_shape=(1, 5, 5),
        shared_scale_groups=[list(range(25))],
        metadata={
            "id_chain_sizes": {str(k): int(np.sum(kg_all == k)) for k in (1, 2, 3)},
            "ood_chain_sizes_min_max": [int(min(ood_k)), int(max(ood_k))],
            "d4_deduplicated": True,
        },
    ))

    # ------------------------------------------------------------------
    # Task 5B: 5x5 Mini-Go Midgame Winner Classification (Binary)
    #   ID: 8-13 moves played; OOD: 15-19 moves played (dense tactical endgame)
    # ------------------------------------------------------------------
    seen_5b: Set[bytes] = set()
    w_id_X, w_id_y, w_id_margin = [], [], []
    w_ood_X, w_ood_y = [], []

    def _gen_midgame(n_moves: int) -> np.ndarray:
        b = np.zeros((5, 5), dtype=np.int8)
        turn = 1
        for _ in range(n_moves):
            empties = np.argwhere(b == 0)
            if len(empties) == 0:
                break
            order = rng.permutation(len(empties))
            for oi in order:
                r, c = int(empties[oi, 0]), int(empties[oi, 1])
                if _play_move(b, r, c, turn):
                    break
            turn = -turn
        return b

    while len(w_id_y) < 3200:
        b = _gen_midgame(int(rng.integers(8, 14)))
        # Deduplicate under D_4 AND color-flip so neither rotation nor color swap leaks!
        k_pos = _d4_canonical_key(b)
        k_neg = _d4_canonical_key(-b)
        key = min(k_pos, k_neg)
        if key in seen_5b:
            continue
        wp, sc = _rollout_black_win_prob(b, rng, n_rollouts=9)
        if abs(wp - 0.5) < 0.05:
            continue  # skip exact ties
        seen_5b.add(key)
        w_id_X.append(b.astype(np.float64).ravel())
        w_id_y.append(1.0 if wp > 0.5 else 0.0)
        w_id_margin.append(abs(sc))

    while len(w_ood_y) < 800:
        b = _gen_midgame(int(rng.integers(15, 20)))
        k_pos = _d4_canonical_key(b)
        k_neg = _d4_canonical_key(-b)
        key = min(k_pos, k_neg)
        if key in seen_5b:
            continue
        wp, _ = _rollout_black_win_prob(b, rng, n_rollouts=9)
        if abs(wp - 0.5) < 0.05:
            continue
        seen_5b.add(key)
        w_ood_X.append(b.astype(np.float64).ravel())
        w_ood_y.append(1.0 if wp > 0.5 else 0.0)

    Xb_all = np.vstack(w_id_X)
    yb_all = np.asarray(w_id_y, dtype=np.float64)
    mb_all = np.asarray(w_id_margin, dtype=np.float64)
    Xb_ood = np.vstack(w_ood_X)
    yb_ood = np.asarray(w_ood_y, dtype=np.float64)

    Xb_tr, yb_tr = Xb_all[:1600], yb_all[:1600]
    Xb_va, yb_va = Xb_all[1600:2400], yb_all[1600:2400]
    Xb_te, yb_te, mb_te = Xb_all[2400:], yb_all[2400:], mb_all[2400:]

    rare_5b = mb_te <= np.quantile(mb_te, 0.20)  # Close contested games!

    def _go_color_antisym_transform(X_raw: np.ndarray) -> Tuple[np.ndarray, float]:
        # Color flip (-B) swaps Black/White win probability: p(-B) = 1 - p(B)
        return -np.array(X_raw, dtype=np.float64, copy=True), -1.0

    def _go_5b_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        B = X_raw.reshape(-1, 5, 5)
        p0 = pred_raw_fn(X_raw)
        p_flip_color = pred_raw_fn(-X_raw)
        p_rot = pred_raw_fn(np.rot90(B, k=1, axes=(1, 2)).reshape(-1, 25))
        return {
            "color_flip_antisym_mae": round(float(np.mean(np.abs(p0 - (1.0 - p_flip_color)))), 5),
            "d4_rot90_mae": round(float(np.mean(np.abs(p0 - p_rot))), 5),
        }

    tasks.append(DomainTask(
        domain="go",
        task_id="go_b_minigo_win",
        title="5x5 Mini-Go Midgame Win Prediction (MC Tromp-Taylor)",
        task_type="binary",
        data_source="exact_simulation",
        feature_names=cell_names,
        X_train=Xb_tr, y_train=yb_tr, X_val=Xb_va, y_val=yb_va,
        X_test_id=Xb_te, y_test_id=yb_te, X_test_ood=Xb_ood, y_test_ood=yb_ood,
        rare_mask_id=rare_5b, rare_label="close_contested_games_20pct",
        cat_threshold=0.5,
        symmetry_probe=_go_5b_sym_probe,
        symmetry_transform=_go_color_antisym_transform,
        grid_shape=(1, 5, 5),
        shared_scale_groups=[list(range(25))],
        metadata={"rollouts_per_board": 9, "d4_and_color_deduplicated": True},
    ))

    return tasks
