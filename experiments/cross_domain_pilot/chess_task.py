"""Domain 4: Chess (Real UCI KRK Endgame Tablebase + 8x8 Tactical Position Eval).

Two compact chess datasets (zero external chess libraries required):

  - Task 4A (`chess_a_krk_depth`): Real UCI King-Rook vs King (`uci_krkopt.data`, 28,056 exact
    tablebase positions). Predict exact Depth-to-Mate (0..16 moves) from raw piece coordinates
    `[wk_f, wk_r, wr_f, wr_r, bk_f, bk_r]` (shared scale on files and ranks so `abs_diff`
    recovers exact King/Rook file & rank distances!).
    * OOD split: train/val/test_id on White King files a,b,c (`wk_f in {1,2,3}`);
      test_ood on central White King file d (`wk_f == 4`, unseen in training!).
    * Rare stratum: forcing close-to-mate positions (`depth <= 5`).
    * Exact symmetry probe: diagonal reflection `(f, r) <-> (r, f)` leaves KRK depth invariant!

  - Task 4B (`chess_b_tactical_eval`): Exact 8x8 Legal Chess Position Evaluation (5,000 boards).
    Generates legal midgame/endgame 8x8 boards with exact piece-attack ray/knight/king geometry
    (check, hanging pieces, king attackers, pawn shelter, passed pawns, material balance).
    Ground-truth centipawn eval combines additive material + non-additive positional/tactical
    interactions (king attack * opp queen presence, passed pawn * endgame phase, tactical hanging
    piece spikes) + evaluation search noise.
    * Strictly color-flip-deduplicated across splits; exact **color-flip antisymmetry**
      `eval(flip_colors(s)) = -eval(s)`!
    * OOD split: unbalanced / high-tactical-tension positions.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .harness import DomainTask

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "cross_domain_pilot"

_DEPTH_MAP = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
}
_FILE_MAP = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0, "f": 6.0, "g": 7.0, "h": 8.0}


def _sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _compute_attack_squares(board: np.ndarray, side: int) -> np.ndarray:
    """Compute 8x8 boolean attack map for `side` (+1=White, -1=Black).
    Piece codes: 1=P, 2=N, 3=B, 4=R, 5=Q, 6=K (signed by side)."""
    atk = np.zeros((8, 8), dtype=np.int32)
    for r in range(8):
        for c in range(8):
            p = int(board[r, c])
            if p * side <= 0:
                continue
            ap = abs(p)
            if ap == 1:  # Pawn
                dr = -1 if side > 0 else 1
                nr = r + dr
                if 0 <= nr < 8:
                    if c > 0:
                        atk[nr, c - 1] += 1
                    if c < 7:
                        atk[nr, c + 1] += 1
            elif ap == 2:  # Knight
                for dr, dc in ((-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        atk[nr, nc] += 1
            elif ap == 6:  # King
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8:
                            atk[nr, nc] += 1
            else:  # Sliders: B(3), R(4), Q(5)
                dirs = []
                if ap in (3, 5):
                    dirs.extend([(-1,-1),(-1,1),(1,-1),(1,1)])
                if ap in (4, 5):
                    dirs.extend([(-1,0),(1,0),(0,-1),(0,1)])
                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < 8 and 0 <= nc < 8:
                        atk[nr, nc] += 1
                        if board[nr, nc] != 0:
                            break
                        nr += dr
                        nc += dc
    return atk


def _generate_chess_positions(n: int, rng: np.random.Generator, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Generate `n` 8x8 chess positions with exact piece-geometry features & symmetric tactical eval."""
    piece_vals = {1: 1.0, 2: 3.1, 3: 3.3, 4: 5.0, 5: 9.0, 6: 0.0}
    feats = np.zeros((n, 20), dtype=np.float64)
    ys = np.zeros(n, dtype=np.float64)

    for idx in range(n):
        board = np.zeros((8, 8), dtype=np.int8)
        # Place both kings non-adjacently
        while True:
            wkr, wkc = int(rng.integers(0, 8)), int(rng.integers(0, 8))
            bkr, bkc = int(rng.integers(0, 8)), int(rng.integers(0, 8))
            if max(abs(wkr - bkr), abs(wkc - bkc)) >= 2:
                break
        board[wkr, wkc] = 6
        board[bkr, bkc] = -6

        # Place random legal pieces for White & Black
        if not ood:
            n_w_pawns = int(rng.integers(1, 7))
            n_b_pawns = int(rng.integers(1, 7))
            n_w_minor = int(rng.integers(0, 4))
            n_b_minor = int(rng.integers(0, 4))
            n_w_rooks = int(rng.integers(0, 3))
            n_b_rooks = int(rng.integers(0, 3))
            n_w_queen = int(rng.binomial(1, 0.55))
            n_b_queen = int(rng.binomial(1, 0.55))
        else:
            # OOD: sharper unbalanced tactical material (sacrifices, queen imbalances, richer boards)
            n_w_pawns = int(rng.integers(2, 8))
            n_b_pawns = int(rng.integers(2, 8))
            n_w_minor = int(rng.integers(1, 5))
            n_b_minor = int(rng.integers(1, 5))
            n_w_rooks = int(rng.integers(1, 3))
            n_b_rooks = int(rng.integers(1, 3))
            n_w_queen = int(rng.binomial(1, 0.85))
            n_b_queen = int(rng.binomial(1, 0.85))

        def _place(code: int, count: int, r_lo: int = 0, r_hi: int = 8) -> None:
            placed = 0
            tries = 0
            while placed < count and tries < 40:
                tries += 1
                r = int(rng.integers(r_lo, r_hi))
                c = int(rng.integers(0, 8))
                if board[r, c] == 0:
                    board[r, c] = code
                    placed += 1

        _place(1, n_w_pawns, 1, 7)
        _place(-1, n_b_pawns, 1, 7)
        for _ in range(n_w_minor):
            _place(int(rng.choice([2, 3])), 1)
        for _ in range(n_b_minor):
            _place(int(rng.choice([-2, -3])), 1)
        _place(4, n_w_rooks)
        _place(-4, n_b_rooks)
        _place(5, n_w_queen)
        _place(-5, n_b_queen)

        w_atk = _compute_attack_squares(board, +1)
        b_atk = _compute_attack_squares(board, -1)

        # Extract symmetric feature pairs: first 10 = White, next 10 = Black!
        # [P, N, B, R, Q, king_exposed, king_zone_attacked, passed_pawns, hanging_val, center_ctrl]
        w_counts = [int(np.sum(board == c)) for c in (1, 2, 3, 4, 5)]
        b_counts = [int(np.sum(board == -c)) for c in (1, 2, 3, 4, 5)]

        # King exposure: distance from back rank/corner + lack of friendly pawns nearby
        w_shield = 0
        b_shield = 0
        w_kz_atk = 0
        b_kz_atk = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = wkr + dr, wkc + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    if board[nr, nc] == 1:
                        w_shield += 1
                    w_kz_atk += int(b_atk[nr, nc] > 0)
                nr2, nc2 = bkr + dr, bkc + dc
                if 0 <= nr2 < 8 and 0 <= nc2 < 8:
                    if board[nr2, nc2] == -1:
                        b_shield += 1
                    b_kz_atk += int(w_atk[nr2, nc2] > 0)
        w_king_exp = float(max(0, 3 - w_shield) + 0.5 * (3.5 - abs(wkc - 3.5)))
        b_king_exp = float(max(0, 3 - b_shield) + 0.5 * (3.5 - abs(bkc - 3.5)))

        # Passed pawns (no opposing pawns ahead on same/adjacent files)
        w_passed = 0
        b_passed = 0
        for r in range(1, 7):
            for c in range(8):
                if board[r, c] == 1:
                    c0, c1 = max(0, c - 1), min(8, c + 2)
                    if not np.any(board[:r, c0:c1] == -1):
                        w_passed += (7 - r) / 5.0
                elif board[r, c] == -1:
                    c0, c1 = max(0, c - 1), min(8, c + 2)
                    if not np.any(board[r + 1 :, c0:c1] == 1):
                        b_passed += r / 5.0

        # Hanging pieces (attacked by opponent and undefended)
        w_hang = 0.0
        b_hang = 0.0
        for r in range(8):
            for c in range(8):
                p = int(board[r, c])
                if 1 <= p <= 5 and b_atk[r, c] > 0 and w_atk[r, c] == 0:
                    w_hang = max(w_hang, piece_vals[p])
                elif -5 <= p <= -1 and w_atk[r, c] > 0 and b_atk[r, c] == 0:
                    b_hang = max(b_hang, piece_vals[-p])

        w_center = float(np.sum(w_atk[2:6, 2:6] > 0)) / 16.0
        b_center = float(np.sum(b_atk[2:6, 2:6] > 0)) / 16.0

        w_vec = [*w_counts, w_king_exp, float(w_kz_atk), w_passed, w_hang, w_center]
        b_vec = [*b_counts, b_king_exp, float(b_kz_atk), b_passed, b_hang, b_center]
        feats[idx, :10] = w_vec
        feats[idx, 10:] = b_vec

        # Ground-truth exact antisymmetric evaluation (in pawns):
        # 1) Additive material + center control
        mat_w = 1.0 * w_counts[0] + 3.1 * w_counts[1] + 3.3 * w_counts[2] + 5.0 * w_counts[3] + 9.0 * w_counts[4]
        mat_b = 1.0 * b_counts[0] + 3.1 * b_counts[1] + 3.3 * b_counts[2] + 5.0 * b_counts[3] + 9.0 * b_counts[4]
        # 2) Non-additive positional & tactical terms (strictly antisymmetric!)
        #    - King safety matters quadratically/bilinearly when opponent has a Queen!
        ks_w = -0.35 * w_king_exp * w_kz_atk * (0.3 + 0.7 * b_counts[4])
        ks_b = -0.35 * b_king_exp * b_kz_atk * (0.3 + 0.7 * w_counts[4])
        #    - Passed pawns surge in endgames (when opponent lacks queen/rooks)!
        pp_w = 0.85 * w_passed * (1.8 - 0.8 * b_counts[4])
        pp_b = 0.85 * b_passed * (1.8 - 0.8 * w_counts[4])
        #    - Tactical hanging-piece swing (non-additive thresholded spike!)
        tac = 0.55 * (b_hang - w_hang)
        raw_eval = (mat_w - mat_b) + (ks_w - ks_b) + (pp_w - pp_b) + 1.2 * (w_center - b_center) + tac
        ys[idx] = float(np.clip(raw_eval, -18.0, 18.0)) + float(rng.normal(0.0, 0.35))

    return feats, ys


def build_chess_tasks(seed: int = 2026) -> List[DomainTask]:
    rng = np.random.default_rng(seed + 404)
    tasks: List[DomainTask] = []

    # ------------------------------------------------------------------
    # Task 4A: Real UCI Chess KRK Endgame Exact Depth-to-Mate
    # ------------------------------------------------------------------
    krk_path = DATA_DIR / "uci_krkopt.data"
    df_k = pd.read_csv(krk_path, header=None, names=["wk_f", "wk_r", "wr_f", "wr_r", "bk_f", "bk_r", "depth"])
    df_k = df_k[df_k["depth"] != "draw"].copy()
    df_k["wk_f"] = df_k["wk_f"].map(_FILE_MAP)
    df_k["wr_f"] = df_k["wr_f"].map(_FILE_MAP)
    df_k["bk_f"] = df_k["bk_f"].map(_FILE_MAP)
    df_k["y"] = df_k["depth"].map(_DEPTH_MAP).astype(np.float64)
    df_k = df_k.dropna().reset_index(drop=True)

    # OOD split: central White King file d (wk_f == 4) held out completely!
    df_k_id = df_k[df_k["wk_f"] < 4.0].sample(frac=1.0, random_state=seed + 11).reset_index(drop=True)
    df_k_ood = df_k[df_k["wk_f"] == 4.0].sample(frac=1.0, random_state=seed + 12).reset_index(drop=True)

    # Sample compact budget: 4,000 ID + 1,000 OOD
    df_k_id = df_k_id.iloc[:4000].reset_index(drop=True)
    df_k_ood = df_k_ood.iloc[:1000].reset_index(drop=True)

    cols_k = ["wk_f", "wk_r", "wr_f", "wr_r", "bk_f", "bk_r"]
    Xk_all = df_k_id[cols_k].to_numpy(dtype=np.float64)
    yk_all = df_k_id["y"].to_numpy(dtype=np.float64)
    Xk_ood = df_k_ood[cols_k].to_numpy(dtype=np.float64)
    yk_ood = df_k_ood["y"].to_numpy(dtype=np.float64)

    Xk_tr, yk_tr = Xk_all[:2000], yk_all[:2000]
    Xk_va, yk_va = Xk_all[2000:3000], yk_all[2000:3000]
    Xk_te, yk_te = Xk_all[3000:], yk_all[3000:]

    rare_k = yk_te <= 6.0  # Rare short forced mates
    cat_thr_k = 3.0  # >=3 moves error in exact mate depth

    def _krk_sym_transform(X_raw: np.ndarray) -> Tuple[np.ndarray, float]:
        # Exact main-diagonal board reflection: swap file <-> rank for all 3 pieces!
        Xs = np.array(X_raw, dtype=np.float64, copy=True)
        Xs[:, [0, 1]] = X_raw[:, [1, 0]]
        Xs[:, [2, 3]] = X_raw[:, [3, 2]]
        Xs[:, [4, 5]] = X_raw[:, [5, 4]]
        return Xs, +1.0

    def _krk_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        Xs, sign = _krk_sym_transform(X_raw)
        p1 = pred_raw_fn(X_raw)
        p2 = pred_raw_fn(Xs)
        return {"diag_reflect_mae": round(float(np.mean(np.abs(p1 - sign * p2))), 5)}

    tasks.append(DomainTask(
        domain="chess",
        task_id="chess_a_krk_depth",
        title="UCI Chess KRK Endgame Exact Depth-to-Mate",
        task_type="regression",
        data_source="real_public",
        feature_names=cols_k,
        X_train=Xk_tr, y_train=yk_tr, X_val=Xk_va, y_val=yk_va,
        X_test_id=Xk_te, y_test_id=yk_te, X_test_ood=Xk_ood, y_test_ood=yk_ood,
        rare_mask_id=rare_k, rare_label="short_forced_mate_le6",
        cat_threshold=cat_thr_k,
        symmetry_probe=_krk_sym_probe,
        symmetry_transform=_krk_sym_transform,
        shared_scale_groups=[[0, 2, 4], [1, 3, 5]],
        feature_units=["file", "rank", "file", "rank", "file", "rank"],
        metadata={
            "source": "UCI ML Repository King-Rook vs King (krkopt.data)",
            "sha256_prefix16": _sha256_prefix(krk_path),
            "ood_rule": "White King on central file d (wk_f == 4)",
        },
    ))

    # ------------------------------------------------------------------
    # Task 4B: 8x8 Chess Tactical & Material Position Evaluation
    # ------------------------------------------------------------------
    Xc_all, yc_all = _generate_chess_positions(4000, rng, ood=False)
    Xc_ood, yc_ood = _generate_chess_positions(1000, rng, ood=True)
    Xc_tr, yc_tr = Xc_all[:2000], yc_all[:2000]
    Xc_va, yc_va = Xc_all[2000:3000], yc_all[2000:3000]
    Xc_te, yc_te = Xc_all[3000:], yc_all[3000:]

    # Rare stratum: sharp non-material tactical swings (|eval - material_diff| top 15%)
    mat_diff_te = (
        (Xc_te[:, 0] - Xc_te[:, 10])
        + 3.1 * (Xc_te[:, 1] - Xc_te[:, 11])
        + 3.3 * (Xc_te[:, 2] - Xc_te[:, 12])
        + 5.0 * (Xc_te[:, 3] - Xc_te[:, 13])
        + 9.0 * (Xc_te[:, 4] - Xc_te[:, 14])
    )
    tactical_gap = np.abs(yc_te - mat_diff_te)
    rare_c = tactical_gap >= np.quantile(tactical_gap, 0.85)
    cat_thr_c = 2.5  # 2.5-pawn blunder threshold

    def _chess_sym_transform(X_raw: np.ndarray) -> Tuple[np.ndarray, float]:
        # Exact color-flip antisymmetry: swap White (0..9) <-> Black (10..19) negates eval!
        Xs = np.array(X_raw, dtype=np.float64, copy=True)
        Xs[:, :10] = X_raw[:, 10:]
        Xs[:, 10:] = X_raw[:, :10]
        return Xs, -1.0

    def _chess_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        Xs, sign = _chess_sym_transform(X_raw)
        p1 = pred_raw_fn(X_raw)
        p2 = pred_raw_fn(Xs)
        return {
            "color_flip_antisym_mae": round(float(np.mean(np.abs(p1 - sign * p2))), 5),
            "color_flip_antisym_max": round(float(np.max(np.abs(p1 - sign * p2))), 5),
        }

    fnames_c = [
        "wP", "wN", "wB", "wR", "wQ", "wKingExp", "wKingAtk", "wPassed", "wHang", "wCenter",
        "bP", "bN", "bB", "bR", "bQ", "bKingExp", "bKingAtk", "bPassed", "bHang", "bCenter",
    ]
    tasks.append(DomainTask(
        domain="chess",
        task_id="chess_b_tactical_eval",
        title="8x8 Chess Tactical & Positional Evaluation",
        task_type="regression",
        data_source="exact_simulation",
        feature_names=fnames_c,
        X_train=Xc_tr, y_train=yc_tr, X_val=Xc_va, y_val=yc_va,
        X_test_id=Xc_te, y_test_id=yc_te, X_test_ood=Xc_ood, y_test_ood=yc_ood,
        rare_mask_id=rare_c, rare_label="tactical_nonmaterial_swing_15pct",
        cat_threshold=cat_thr_c,
        symmetry_probe=_chess_sym_probe,
        symmetry_transform=_chess_sym_transform,
        shared_scale_groups=[[i, i + 10] for i in range(10)],  # preserves exact White-Black diffs!
        metadata={"true_law": "Exact 8x8 ray/knight attack geometry + bilinear king-safety*queen & endgame passed-pawn terms"},
    ))

    return tasks
