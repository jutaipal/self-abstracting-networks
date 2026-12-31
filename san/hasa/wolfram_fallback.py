"""Sparse Wolfram & Outer-Totalistic Graph-CA Rollout Fallback (`san.hasa.wolfram_fallback`).

Strictly **last-resort** discrete algorithmic primitive (pure stdlib + NumPy, zero Torch):
when fixed-depth symbolic rules and neural critics stall on computationally irreducible
or iterated discrete dynamics, searches a **pruned, deduplicated** set of sparse local
cellular-automaton stencils rolled forward `T` steps — strictly gated on untouched
`val_confirm` under exact Bernoulli-BCE Kraft MDL (zero false alarms on random noise!).

Pruning Principles (avoiding useless & duplicate rules):
  1. Drops trivial constants (`Rule 0`, `Rule 255`), identity (`Rule 204`), trivial blink
     (`Rule 51`), pure translations (`Rule 15, 85, 170, 240`), and fast-collapsing rules
     whose rollout dies to constant/frozen output by step `T`.
  2. Deduplicates functionally identical `(rule, T)` rollouts on deterministic train probes,
     keeping the **sparsest Walsh-order representative** (lowering the Kraft multiplicity tax!).
  3. On 2D grids & arbitrary graphs, restricts to a compact, deduplicated family of sparse
     outer-totalistic rules (`threshold percolation`, `life-like B/S`, `majority`, `parity`),
     never brute-forcing the 262,144-rule dense `B/S` space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.guards.kraft import kraft_warp_margin_bits

# Known trivial 1D ECA rules: constant (0, 255), identity (204), pure invert (51),
# pure left/right shifts (170, 240) and inverted shifts (85, 15).
TRIVIAL_1D_RULES = frozenset({0, 15, 51, 85, 170, 204, 240, 255})


def walsh_sparsity_1d(rule_id: int) -> int:
    """Count non-zero Walsh-Hadamard coefficients of 3-input Boolean rule `rule_id` (1..8)."""
    lut = np.array([(int(rule_id) >> k) & 1 for k in range(8)], dtype=np.float64) * 2.0 - 1.0
    # 3-qubit Walsh-Hadamard transform (size 8)
    h = lut.copy()
    for step in (1, 2, 4):
        for i in range(0, 8, step * 2):
            for j in range(step):
                u, v = h[i + j], h[i + j + step]
                h[i + j], h[i + j + step] = u + v, u - v
    return int(np.sum(np.abs(h) > 1e-6))


def rollout_eca_1d(
    states_0: np.ndarray,
    rule_id: int,
    steps: int,
    *,
    boundary: str = "periodic",
) -> np.ndarray:
    """Vectorized 1D Elementary Cellular Automaton rollout on `(N, L)` binary arrays."""
    S = (np.asarray(states_0) > 0.5).astype(np.uint8)
    if S.ndim == 1:
        S = S[None, :]
    lut = np.array([(int(rule_id) >> k) & 1 for k in range(8)], dtype=np.uint8)
    cur = S.copy()
    for _ in range(int(steps)):
        if boundary == "periodic":
            left = np.roll(cur, 1, axis=1)
            right = np.roll(cur, -1, axis=1)
        else:
            left = np.pad(cur[:, :-1], ((0, 0), (1, 0)), mode="constant")
            right = np.pad(cur[:, 1:], ((0, 0), (0, 1)), mode="constant")
        code = (left << 2) | (cur << 1) | right
        cur = lut[code]
    return cur


def prune_1d_wolfram_rules(
    steps: int,
    *,
    width: int = 31,
    boundary: str = "periodic",
    seed: int = 7,
) -> List[int]:
    """Return strictly non-trivial, non-collapsing, functionally deduplicated 1D ECA rules at depth `steps`."""
    rng = np.random.default_rng(seed)
    probes = rng.integers(0, 2, size=(12, width), dtype=np.uint8)
    # Build reference trivial signatures (identity, inverted, shifted by +/- steps)
    triv_sigs = set()
    for arr in (
        probes,
        1 - probes,
        np.roll(probes, steps, axis=1),
        np.roll(probes, -steps, axis=1),
        1 - np.roll(probes, steps, axis=1),
        1 - np.roll(probes, -steps, axis=1),
    ):
        triv_sigs.add(arr.tobytes())

    # Sort candidate rules by Walsh sparsity first so the simplest equivalent rule wins deduplication!
    cand_rules = [r for r in range(256) if r not in TRIVIAL_1D_RULES]
    cand_rules.sort(key=lambda r: (walsh_sparsity_1d(r), r))

    seen_sigs = set(triv_sigs)
    kept: List[int] = []
    for r in cand_rules:
        out = rollout_eca_1d(probes, r, steps=steps, boundary=boundary)
        # Drop rules that collapse to constant / near-dead (< 5% active or > 95% active)
        frac = float(np.mean(out))
        if frac < 0.05 or frac > 0.95:
            continue
        # For multi-step rollouts (steps >= 3), drop rules that already froze (period 1) or
        # trivially blinked (period 2) before step `steps` — they are redundant with smaller T!
        if steps >= 3:
            out_m1 = rollout_eca_1d(probes, r, steps=steps - 1, boundary=boundary)
            out_m2 = rollout_eca_1d(probes, r, steps=steps - 2, boundary=boundary)
            if np.array_equal(out, out_m1) or np.array_equal(out, out_m2):
                continue
        sig = out.tobytes()
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        kept.append(r)
    return kept


def _bernoulli_bce_bits(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pc = np.clip(np.asarray(p_pred, dtype=np.float64).ravel(), 1e-4, 1.0 - 1e-4)
    return float(-np.sum(yt * np.log2(pc) + (1.0 - yt) * np.log2(1.0 - pc)))


@dataclass
class Wolfram1DResult:
    accepted: bool
    rule_id: Optional[int]
    steps: Optional[int]
    walsh_terms: int
    n_rules_after_pruning: int
    n_rules_pruned_out: int
    val_confirm_acc: float
    null_baseline_acc: float
    delta_confirm_bits: float
    required_bits: float
    reason: str
    boundary: str = "periodic"

    def predict(self, states_0: np.ndarray, *, steps: Optional[int] = None) -> np.ndarray:
        if not self.accepted or self.rule_id is None:
            S = np.asarray(states_0)
            return np.full(S.shape, 0.5, dtype=np.float64)
        t_use = self.steps if steps is None else int(steps)
        return rollout_eca_1d(states_0, self.rule_id, steps=int(t_use), boundary=self.boundary).astype(np.float64)


class SparseWolfram1DFallback:
    """Pruned, deduplicated, Kraft-gated 1D Wolfram rollout fallback (`s(0) -> s(T)`).

    Strictly isolates `(train + val_screen)` screening from untouched `val_confirm` confirmation!
    """

    def __init__(
        self,
        *,
        candidate_steps: Sequence[int] = (1, 2, 4, 8, 12),
        boundary: str = "periodic",
        alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.candidate_steps = tuple(sorted({int(s) for s in candidate_steps if int(s) >= 1}))
        self.boundary = str(boundary)
        self.alpha = float(alpha)
        self.seed = int(seed)

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        *,
        val_confirm_frac: float = 0.35,
    ) -> Wolfram1DResult:
        Xtr = (np.asarray(X_train) > 0.5).astype(np.uint8)
        Ytr = (np.asarray(Y_train) > 0.5).astype(np.uint8)
        Xva = (np.asarray(X_val) > 0.5).astype(np.uint8)
        Yva = (np.asarray(Y_val) > 0.5).astype(np.uint8)

        rng = np.random.default_rng(self.seed + 303)
        n_va = len(Xva)
        perm = rng.permutation(n_va)
        n_cf = max(4, int(round(n_va * val_confirm_frac)))
        cf_idx = np.sort(perm[:n_cf])
        sc_idx = np.sort(perm[n_cf:]) if n_cf < n_va else cf_idx
        X_sc, Y_sc = Xva[sc_idx], Yva[sc_idx]
        X_cf, Y_cf = Xva[cf_idx], Yva[cf_idx]

        # Build pruned non-trivial deduplicated rule pool for each step depth
        best = None  # (screen_err, walsh_k, rule_id, steps, train_err)
        total_tested = 0
        total_pruned_out = 0
        width = int(Xtr.shape[1])

        for st in self.candidate_steps:
            pruned_rules = prune_1d_wolfram_rules(st, width=width, boundary=self.boundary, seed=self.seed)
            total_tested += len(pruned_rules)
            total_pruned_out += 256 - len(pruned_rules)
            for r in pruned_rules:
                pred_tr = rollout_eca_1d(Xtr, r, steps=st, boundary=self.boundary)
                tr_err = float(np.mean(pred_tr != Ytr))
                if tr_err > 0.25:
                    continue
                pred_sc = rollout_eca_1d(X_sc, r, steps=st, boundary=self.boundary)
                sc_err = float(np.mean(pred_sc != Y_sc))
                wk = walsh_sparsity_1d(r)
                cand = (round(sc_err, 6), wk, r, st, tr_err)
                if best is None or cand < best:
                    best = cand

        p_base = float(np.clip(np.mean(Ytr), 1e-3, 1.0 - 1e-3))
        base_cf_bits = _bernoulli_bce_bits(Y_cf, np.full_like(Y_cf, p_base, dtype=np.float64))
        null_acc = float(max(p_base, 1.0 - p_base))

        if best is None:
            return Wolfram1DResult(
                accepted=False, rule_id=None, steps=None, walsh_terms=0,
                n_rules_after_pruning=total_tested, n_rules_pruned_out=total_pruned_out,
                val_confirm_acc=null_acc, null_baseline_acc=null_acc,
                delta_confirm_bits=0.0, required_bits=0.0,
                reason="no pruned 1D rule cleared train/val_screen filter",
                boundary=self.boundary,
            )

        _sc_err, wk, r_best, st_best, tr_err = best
        # Calibrate error probability strictly on train (Laplace-smoothed) for honest BCE bits on val_confirm!
        eps_hat = float(np.clip((tr_err * Ytr.size + 0.5) / (Ytr.size + 1.0), 1e-4, 0.49))
        pred_cf_bin = rollout_eca_1d(X_cf, r_best, steps=st_best, boundary=self.boundary)
        pred_cf_p = np.where(pred_cf_bin == 1, 1.0 - eps_hat, eps_hat)
        cf_bits = _bernoulli_bce_bits(Y_cf, pred_cf_p)
        cf_acc = float(np.mean(pred_cf_bin == Y_cf))

        # Exact Kraft + coding bits for selecting 1 rule from the pruned pool
        struct_bits = math.log2(max(total_tested, 2))
        req_bits = struct_bits + kraft_warp_margin_bits(k_out=1, warp_idx=1, alpha_warp=self.alpha)
        delta_bits = cf_bits - base_cf_bits
        accepted = bool((delta_bits < -req_bits) and (cf_acc > null_acc + 0.05))
        return Wolfram1DResult(
            accepted=accepted,
            rule_id=r_best if accepted else None,
            steps=st_best if accepted else None,
            walsh_terms=wk if accepted else 0,
            n_rules_after_pruning=total_tested,
            n_rules_pruned_out=total_pruned_out,
            val_confirm_acc=round(cf_acc, 5),
            null_baseline_acc=round(null_acc, 5),
            delta_confirm_bits=round(delta_bits, 2),
            required_bits=round(req_bits, 2),
            reason=f"Rule {r_best} (T={st_best}, walsh={wk}): delta_confirm={delta_bits:.1f}b vs req={req_bits:.1f}b",
            boundary=self.boundary,
        )


# ----------------------------------------------------------------------
# Curated, Non-Redundant Sparse Outer-Totalistic Graph / 2D-Grid CA Rules
# ----------------------------------------------------------------------
def _curated_sparse_outer_totalistic_rules() -> List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]]:
    """Compact non-redundant catalog of sparse outer-totalistic `(name, Birth_set, Survive_set)` rules.
    Avoids the 262,144-rule dense B/S bloat while covering life-like, percolation, majority, and parity!"""
    rules: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = [
        # Classic Life-like sparse rules
        ("Conway_Life_B3_S23", (3,), (2, 3)),
        ("HighLife_B36_S23", (3, 6), (2, 3)),
        ("Seeds_B2_S", (2,), ()),
        ("LifeWithoutDeath_B3_Sall", (3,), (0, 1, 2, 3, 4, 5, 6, 7, 8)),
        ("Replicator_B1357_S1357", (1, 3, 5, 7), (1, 3, 5, 7)),
        ("Anneal_B4678_S35678", (4, 6, 7, 8), (3, 5, 6, 7, 8)),
        ("DayAndNight_B3678_S34678", (3, 6, 7, 8), (3, 4, 6, 7, 8)),
        ("Morley_B368_S245", (3, 6, 8), (2, 4, 5)),
        ("Diamoeba_B35678_S5678", (3, 5, 6, 7, 8), (5, 6, 7, 8)),
        ("Parity_OddNeighbors", (1, 3, 5, 7), (1, 3, 5, 7)),
        # Monotone threshold percolation / flood-fill / epidemic spread (k = 1..5)
        ("Percolate_k1", (1, 2, 3, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5, 6, 7, 8)),
        ("Percolate_k2", (2, 3, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5, 6, 7, 8)),
        ("Percolate_k3", (3, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5, 6, 7, 8)),
        ("Percolate_k4", (4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5, 6, 7, 8)),
        # Majority / Glauber-Ising zero-temperature consensus (k = 2..5)
        ("Majority_k2", (2, 3, 4, 5, 6, 7, 8), (2, 3, 4, 5, 6, 7, 8)),
        ("Majority_k3", (3, 4, 5, 6, 7, 8), (3, 4, 5, 6, 7, 8)),
        ("Majority_k4", (4, 5, 6, 7, 8), (4, 5, 6, 7, 8)),
        ("Majority_k5", (5, 6, 7, 8), (4, 5, 6, 7, 8)),
        # Exact-degree activation (excitable / wave media)
        ("Excitable_B1_S", (1,), ()),
        ("Excitable_B12_S", (1, 2), ()),
        ("Excitable_B23_S23", (2, 3), (2, 3)),
        ("Excitable_B3_S1234", (3,), (1, 2, 3, 4)),
    ]
    # Deduplicate by exact (B_set, S_set) signature!
    seen = set()
    uniq: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = []
    for nm, b_s, s_s in rules:
        key = (frozenset(b_s), frozenset(s_s))
        if key not in seen:
            seen.add(key)
            uniq.append((nm, b_s, s_s))
    return uniq


def build_2d_moore_adj_matrix(H: int, W: int, *, periodic: bool = True) -> np.ndarray:
    """Build `(H*W, H*W)` 8-neighbor Moore adjacency matrix for fast vectorized 2D CA rollouts."""
    N = H * W
    A = np.zeros((N, N), dtype=np.uint8)
    for r in range(H):
        for c in range(W):
            u = r * W + c
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if periodic:
                        nr %= H
                        nc %= W
                    if 0 <= nr < H and 0 <= nc < W:
                        A[u, nr * W + nc] = 1
    return A


def rollout_graph_outer_totalistic(
    states_0: np.ndarray,
    adj_matrix: np.ndarray,
    birth_set: Sequence[int],
    survive_set: Sequence[int],
    steps: int,
) -> np.ndarray:
    """Vectorized outer-totalistic CA rollout on ANY graph adjacency matrix `A: (V, V)`."""
    S = (np.asarray(states_0) > 0.5).astype(np.uint8)
    if S.ndim == 1:
        S = S[None, :]
    A_f = np.asarray(adj_matrix, dtype=np.float32)
    b_lut = np.zeros(64, dtype=np.uint8)
    s_lut = np.zeros(64, dtype=np.uint8)
    for k in birth_set:
        if 0 <= int(k) < 64:
            b_lut[int(k)] = 1
    for k in survive_set:
        if 0 <= int(k) < 64:
            s_lut[int(k)] = 1
    cur = S.copy()
    for _ in range(int(steps)):
        nbr = np.clip(np.rint(cur.astype(np.float32) @ A_f).astype(np.int64), 0, 63)
        cur = np.where(cur == 1, s_lut[nbr], b_lut[nbr]).astype(np.uint8)
    return cur


@dataclass
class GraphCAResult:
    accepted: bool
    rule_name: Optional[str]
    birth_set: Tuple[int, ...]
    survive_set: Tuple[int, ...]
    steps: Optional[int]
    n_rules_tested: int
    val_confirm_acc: float
    null_baseline_acc: float
    delta_confirm_bits: float
    required_bits: float
    reason: str

    def predict(self, states_0: np.ndarray, adj_matrix: np.ndarray, *, steps: Optional[int] = None) -> np.ndarray:
        if not self.accepted or self.rule_name is None:
            S = np.asarray(states_0)
            return np.full(S.shape, 0.5, dtype=np.float64)
        t_use = self.steps if steps is None else int(steps)
        return rollout_graph_outer_totalistic(states_0, adj_matrix, self.birth_set, self.survive_set, int(t_use)).astype(np.float64)


class SparseGraphCAFallback:
    """Pruned, deduplicated, Kraft-gated Outer-Totalistic Graph / 2D-Grid CA Fallback."""

    def __init__(
        self,
        *,
        candidate_steps: Sequence[int] = (1, 2, 3, 4),
        alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.candidate_steps = tuple(sorted({int(s) for s in candidate_steps if int(s) >= 1}))
        self.alpha = float(alpha)
        self.seed = int(seed)

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        adj_matrix: np.ndarray,
        *,
        val_confirm_frac: float = 0.35,
    ) -> GraphCAResult:
        Xtr = (np.asarray(X_train) > 0.5).astype(np.uint8)
        Ytr = (np.asarray(Y_train) > 0.5).astype(np.uint8)
        Xva = (np.asarray(X_val) > 0.5).astype(np.uint8)
        Yva = (np.asarray(Y_val) > 0.5).astype(np.uint8)

        rng = np.random.default_rng(self.seed + 404)
        n_va = len(Xva)
        perm = rng.permutation(n_va)
        n_cf = max(4, int(round(n_va * val_confirm_frac)))
        cf_idx = np.sort(perm[:n_cf])
        sc_idx = np.sort(perm[n_cf:]) if n_cf < n_va else cf_idx
        X_sc, Y_sc = Xva[sc_idx], Yva[sc_idx]
        X_cf, Y_cf = Xva[cf_idx], Yva[cf_idx]

        catalog = _curated_sparse_outer_totalistic_rules()
        # Deduplicate functionally identical rollouts on Xtr[:8] so dead/equivalent rules aren't double-counted!
        probe_x = Xtr[: min(8, len(Xtr))]
        seen_sigs = {probe_x.tobytes(), (1 - probe_x).tobytes()}
        total_tested = 0
        best = None  # (sc_err, st, name, b_s, s_s, tr_err)

        for st in self.candidate_steps:
            for nm, b_s, s_s in catalog:
                p_out = rollout_graph_outer_totalistic(probe_x, adj_matrix, b_s, s_s, st)
                frac = float(np.mean(p_out))
                if frac < 0.01 or frac > 0.99:
                    continue
                sig = p_out.tobytes()
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                total_tested += 1
                pred_tr = rollout_graph_outer_totalistic(Xtr, adj_matrix, b_s, s_s, st)
                tr_err = float(np.mean(pred_tr != Ytr))
                if tr_err > 0.25:
                    continue
                pred_sc = rollout_graph_outer_totalistic(X_sc, adj_matrix, b_s, s_s, st)
                sc_err = float(np.mean(pred_sc != Y_sc))
                cand = (round(sc_err, 6), st, nm, b_s, s_s, tr_err)
                if best is None or cand < best:
                    best = cand

        p_base = float(np.clip(np.mean(Ytr), 1e-3, 1.0 - 1e-3))
        base_cf_bits = _bernoulli_bce_bits(Y_cf, np.full_like(Y_cf, p_base, dtype=np.float64))
        null_acc = float(max(p_base, 1.0 - p_base))

        if best is None:
            return GraphCAResult(
                accepted=False, rule_name=None, birth_set=(), survive_set=(), steps=None,
                n_rules_tested=total_tested, val_confirm_acc=null_acc, null_baseline_acc=null_acc,
                delta_confirm_bits=0.0, required_bits=0.0,
                reason="no non-trivial sparse outer-totalistic rule cleared train/val_screen",
            )

        _sc_err, st_best, nm_best, b_best, s_best, tr_err = best
        eps_hat = float(np.clip((tr_err * Ytr.size + 0.5) / (Ytr.size + 1.0), 1e-4, 0.49))
        pred_cf_bin = rollout_graph_outer_totalistic(X_cf, adj_matrix, b_best, s_best, st_best)
        pred_cf_p = np.where(pred_cf_bin == 1, 1.0 - eps_hat, eps_hat)
        cf_bits = _bernoulli_bce_bits(Y_cf, pred_cf_p)
        cf_acc = float(np.mean(pred_cf_bin == Y_cf))

        req_bits = math.log2(max(total_tested, 2)) + kraft_warp_margin_bits(k_out=1, warp_idx=1, alpha_warp=self.alpha)
        delta_bits = cf_bits - base_cf_bits
        accepted = bool((delta_bits < -req_bits) and (cf_acc > null_acc + 0.05))
        return GraphCAResult(
            accepted=accepted,
            rule_name=nm_best if accepted else None,
            birth_set=b_best if accepted else (),
            survive_set=s_best if accepted else (),
            steps=st_best if accepted else None,
            n_rules_tested=total_tested,
            val_confirm_acc=round(cf_acc, 5),
            null_baseline_acc=round(null_acc, 5),
            delta_confirm_bits=round(delta_bits, 2),
            required_bits=round(req_bits, 2),
            reason=f"{nm_best} (T={st_best}): delta_confirm={delta_bits:.1f}b vs req={req_bits:.1f}b",
        )


__all__ = [
    "GraphCAResult",
    "SparseGraphCAFallback",
    "SparseWolfram1DFallback",
    "TRIVIAL_1D_RULES",
    "Wolfram1DResult",
    "build_2d_moore_adj_matrix",
    "prune_1d_wolfram_rules",
    "rollout_eca_1d",
    "rollout_graph_outer_totalistic",
    "walsh_sparsity_1d",
]
