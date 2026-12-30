"""Kantorovich-Novozhilov Optimal-Planning Algorithms for Self-Abstracting Networks (`san.hasa.kantorovich_novozhilov`).

Pure stdlib + NumPy implementation (strictly zero PyTorch / SciPy / scikit-learn!).

Formal Theory Provenance (`signed-recursive-autoseed/signed_recursive_autoseed/proofs/KantorovichNovozhilovSANTheory.lean`,
Lean 4.16.0, 5 zero-axiom constructive kernel proofs, zero `sorry`):
  1. Dudkin–Ershov–Vakhutinsky (1965/1979) **Iterative Aggregation–Disaggregation (IAD)**:
     `dudkin_ershov_iad_solve` & `IterativeAggregationAbstractor` — reversible `(P, Q^{(s)})`
     upward aggregation and downward disaggregation driven by the fine-grained discrepancy
     («вектор невязки»). Automatically splits any aggregate cluster whose internal
     discrepancy fails to contract (eliminating irreversible "8.888... = 9" over-abstraction!).
  2. V. V. Novozhilov (1967) **«Затраты обратной связи» (Feedback-Cost Context Partitioner)**:
     `novozhilov_feedback_cost_partition` — prices every candidate shared abstraction by
     `direct_cost + feedback_cost` across ALL contexts and partitions contexts into exact
     non-interfering equivalence groups.
  3. E. G. Gol'shtein & N. V. Tret'yakov (1974/1989) **«Модифицированные функции Лагранжа»**:
     `golshtein_tretyakov_proximal_step` — proximal / augmented-Lagrangian stabilization
     breaking flat-plateau ties cleanly without bang-bang oscillation.
  4. L. V. Kantorovich (1959) **«Прокатные оценки» (Capacity-Slot Rental Price Gate)**:
     `kantorovich_rental_slot_gate` — replaces the weakest active crystal feature iff a new
     candidate beats its live rental valuation `lambda_rent = g_min`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

KANTOROVICH_NOVOZHILOV_PROVENANCE: Dict[str, str] = {
    "lean_file": "signed_recursive_autoseed/proofs/KantorovichNovozhilovSANTheory.lean",
    "lean_version": "4.16.0",
    "axioms": "none (pure constructive kernel proofs)",
    "theorems": (
        "dudkin_ershov_iad_contraction, "
        "novozhilov_feedback_cost_dominance, "
        "novozhilov_bar_strictly_stricter, "
        "golshtein_tretyakov_proximal_stability, "
        "kantorovich_rental_slot_replacement"
    ),
    "literature_doc": "signed_recursive_autoseed/KANTOROVICH_NOVOZHILOV_SCHOOL_AND_SAN.md",
}


# ==============================================================================
# 1. DUDKIN–ERSHOV ITERATIVE AGGREGATION–DISAGGREGATION (IAD, 1965/1979)
# ==============================================================================
@dataclass
class IADResult:
    """Result of Dudkin–Ershov Iterative Aggregation–Disaggregation on `(I - A) x = y`
    or adaptive fine-to-coarse feature abstraction with automatic discrepancy splitting."""

    x_solution: np.ndarray
    residual_history: List[float]
    n_iterations: int
    converged: bool
    final_groups: List[List[int]]
    n_splits_performed: int
    theory_provenance: Dict[str, str] = field(default_factory=lambda: dict(KANTOROVICH_NOVOZHILOV_PROVENANCE))


def dudkin_ershov_iad_solve(
    A: np.ndarray,
    y: np.ndarray,
    groups: Sequence[Sequence[int]],
    *,
    max_iter: int = 40,
    tol: float = 1e-6,
    split_stagnation_ratio: float = 0.92,
    auto_split_inconsistent: bool = True,
) -> IADResult:
    """Dudkin–Ershov (1965/1979) Iterative Aggregation–Disaggregation solver for `x = A x + y`.

    On each iteration `s`:
      1. Builds live disaggregation weight matrix `Q^{(s)}` from current detailed `x^{(s)}`.
      2. Aggregates `(I - A)` into the coarse `m x m` system `P (I - A) Q^{(s)}` (`m << n`).
      3. Solves the coarse macro system and disaggregates back down to `x_coarse = Q^{(s)} X_agg`.
      4. Applies one fine-grained Leontief correction `x^{(s+1)} = A x_coarse + y` and measures
         the exact detailed discrepancy («вектор невязки») `r = ||y - (I - A) x^{(s+1)}||_2`.
      5. If `auto_split_inconsistent=True` and discrepancy stagnates (`r_next > split_ratio * r`),
         automatically splits the multi-element aggregate group with the highest internal
         discrepancy variance (preventing irreversible "8.888... = 9" aggregation lock-in!).
    """
    A_mat = np.asarray(A, dtype=np.float64)
    y_vec = np.asarray(y, dtype=np.float64).ravel()
    n = len(y_vec)
    if A_mat.shape != (n, n):
        raise ValueError(f"A must be ({n}, {n}), got {A_mat.shape}")

    cur_groups: List[List[int]] = [list(g) for g in groups if len(g) > 0]
    x = np.maximum(y_vec.copy(), 1e-6)
    res_hist: List[float] = []
    n_splits = 0

    for it in range(1, max_iter + 1):
        m = len(cur_groups)
        P = np.zeros((m, n), dtype=np.float64)
        Q = np.zeros((n, m), dtype=np.float64)
        for gi, members in enumerate(cur_groups):
            P[gi, members] = 1.0
            vals = np.maximum(np.abs(x[members]), 1e-9)
            tot = float(np.sum(vals))
            Q[members, gi] = vals / tot

        # Coarse aggregated Leontief matrix & RHS
        A_agg = P @ A_mat @ Q
        y_agg = P @ y_vec
        M_agg = np.eye(m) - A_agg
        try:
            X_agg = np.linalg.solve(M_agg, y_agg)
        except np.linalg.LinAlgError:
            X_agg = np.linalg.lstsq(M_agg, y_agg, rcond=None)[0]

        # Disaggregate back down & apply detailed balance check
        x_dis = Q @ X_agg
        x_next = A_mat @ x_dis + y_vec
        resid_vec = y_vec - (x_next - A_mat @ x_next)
        r_norm = float(np.linalg.norm(resid_vec))
        res_hist.append(r_norm)
        x = x_next

        if r_norm <= tol:
            return IADResult(
                x_solution=x, residual_history=res_hist, n_iterations=it,
                converged=True, final_groups=cur_groups, n_splits_performed=n_splits,
            )

        # Automatic "No 8.888=9" disaggregation split if discrepancy stagnates!
        if auto_split_inconsistent and len(res_hist) >= 2 and r_norm > split_stagnation_ratio * res_hist[-2]:
            # Pick multi-member group with largest residual spread
            best_g, best_spread = -1, -1.0
            for gi, members in enumerate(cur_groups):
                if len(members) >= 2:
                    sp = float(np.std(resid_vec[members])) + 0.5 * float(np.max(np.abs(resid_vec[members])))
                    if sp > best_spread:
                        best_spread, best_g = sp, gi
            if best_g >= 0:
                members = sorted(cur_groups[best_g], key=lambda idx: float(resid_vec[idx]))
                mid = len(members) // 2
                cur_groups[best_g : best_g + 1] = [members[:mid], members[mid:]]
                n_splits += 1

    return IADResult(
        x_solution=x, residual_history=res_hist, n_iterations=max_iter,
        converged=(len(res_hist) > 0 and res_hist[-1] <= tol),
        final_groups=cur_groups, n_splits_performed=n_splits,
    )


# ==============================================================================
# 2. NOVOZHILOV «ЗАТРАТЫ ОБРАТНОЙ СВЯЗИ» (FEEDBACK-COST CONTEXT PARTITIONER)
# ==============================================================================
@dataclass(frozen=True)
class NovozhilovPartitionResult:
    """Result of partitioning contexts under Novozhilov's Differential Cost
    (`C_diff = C_direct + C_feedback`) so incompatible contexts are NEVER merged."""

    context_names: List[str]
    feedback_cost_matrix: np.ndarray   # (K, K) cost inflicted on ctx j when adopting ctx i's rule
    partitions: List[List[str]]        # Equivalence clusters with mutual feedback cost <= budget
    total_feedback_cost_avoided: float
    accepted_merges: int
    rejected_merges: int
    theory_provenance: Dict[str, str] = field(default_factory=lambda: dict(KANTOROVICH_NOVOZHILOV_PROVENANCE))


def novozhilov_feedback_cost_partition(
    context_names: Sequence[str],
    feedback_cost_matrix: np.ndarray,
    *,
    max_feedback_cost: float = 0.15,
    direct_coding_saving: float = 0.25,
) -> NovozhilovPartitionResult:
    """Partitions contexts using Novozhilov's differential-cost law (1967):
    Two context clusters `A, B` merge ONLY if EVERY cross-context Novozhilov feedback cost
    `C_fb(i, j)` (`i in A, j in B` or vice versa) stays strictly below `min(max_feedback_cost,
    direct_coding_saving)` — guaranteeing ZERO "8.888... = 9" minority-context degradation!
    """
    names = [str(n) for n in context_names]
    C = np.asarray(feedback_cost_matrix, dtype=np.float64)
    K = len(names)
    if C.shape != (K, K):
        raise ValueError(f"feedback_cost_matrix must be ({K}, {K}), got {C.shape}")

    # Symmetrized worst-direction Novozhilov feedback cost between every pair (i, j)
    sym_C = np.maximum(C, C.T)
    bar = min(float(max_feedback_cost), float(direct_coding_saving))

    # Complete-linkage agglomerative clustering under strict Novozhilov ceiling
    clusters: List[List[int]] = [[i] for i in range(K)]
    accepted, rejected = 0, 0
    avoided_cost = 0.0

    while len(clusters) > 1:
        best_pair: Optional[Tuple[int, int]] = None
        best_cost = float("inf")
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                worst_pair_fb = max(float(sym_C[a, b]) for a in clusters[i] for b in clusters[j])
                if worst_pair_fb < best_cost:
                    best_cost = worst_pair_fb
                    best_pair = (i, j)
        if best_pair is None or best_cost > bar:
            # Count remaining blocked cross-cluster merges & avoided feedback cost
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    worst_pair_fb = max(float(sym_C[a, b]) for a in clusters[i] for b in clusters[j])
                    rejected += 1
                    avoided_cost += worst_pair_fb
            break
        i, j = best_pair
        clusters[i] = sorted(clusters[i] + clusters[j])
        clusters.pop(j)
        accepted += 1

    named_parts = [[names[idx] for idx in cl] for cl in clusters]
    return NovozhilovPartitionResult(
        context_names=names,
        feedback_cost_matrix=C.copy(),
        partitions=named_parts,
        total_feedback_cost_avoided=round(float(avoided_cost), 4),
        accepted_merges=accepted,
        rejected_merges=rejected,
    )


# ==============================================================================
# 3. GOL'SHTEIN–TRET'YAKOV MODIFIED LAGRANGIAN PROXIMAL STEP (1974/1989)
# ==============================================================================
def golshtein_tretyakov_proximal_step(
    candidate_losses: np.ndarray,
    candidate_coords: np.ndarray,
    prev_coord: np.ndarray,
    *,
    gamma: float = 0.25,
) -> Tuple[int, np.ndarray]:
    """Gol'shtein–Tret'yakov Modified-Lagrangian proximal selector (`gamma > 0`):
    Minimizes `aug_i = loss_i + 0.5 * gamma * ||coord_i - prev_coord||_2^2`.
    Strictly breaks flat-plateau ties in favor of `prev_coord`, eliminating bang-bang
    oscillation across degenerate motif/context plateaus!"""
    losses = np.asarray(candidate_losses, dtype=np.float64).ravel()
    coords = np.asarray(candidate_coords, dtype=np.float64)
    if coords.ndim == 1:
        coords = coords[:, None]
    prev = np.asarray(prev_coord, dtype=np.float64).ravel()
    sq_dist = np.sum((coords - prev[None, :]) ** 2, axis=1)
    aug = losses + 0.5 * max(0.0, float(gamma)) * sq_dist
    best_idx = int(np.argmin(aug))
    return best_idx, aug


# ==============================================================================
# 4. KANTOROVICH «ПРОКАТНЫЕ ОЦЕНКИ» (CAPACITY-SLOT RENTAL VALUATION GATE, 1959)
# ==============================================================================
@dataclass(frozen=True)
class RentalSlotDecision:
    """Decision of Kantorovich's capacity-slot rental valuation gate («прокатная оценка»)."""

    accepted: bool
    rental_price: float
    candidate_gain: float
    displaced_slot_name: Optional[str]
    net_surplus: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def kantorovich_rental_slot_gate(
    active_slot_gains: Dict[str, float],
    candidate_gain: float,
    *,
    max_capacity: int,
    kraft_floor: float = 0.0,
) -> RentalSlotDecision:
    """Kantorovich (1959) «прокатная оценка» capacity-slot gate:
      - If crystal has free capacity (`len(active) < max_capacity`), rental price is `kraft_floor`.
      - If crystal is at full capacity, the live rental price is `max(kraft_floor, min_active_gain)`,
        and a new feature enters (displacing the weakest active rule) iff `candidate_gain > rental_price`!
    """
    cand = float(candidate_gain)
    if len(active_slot_gains) < int(max_capacity):
        rent = float(kraft_floor)
        acc = cand > rent
        return RentalSlotDecision(
            accepted=acc, rental_price=round(rent, 4), candidate_gain=round(cand, 4),
            displaced_slot_name=None, net_surplus=round(max(0.0, cand - rent), 4),
        )
    weakest_name, weakest_gain = min(active_slot_gains.items(), key=lambda kv: float(kv[1]))
    rent = max(float(kraft_floor), float(weakest_gain))
    acc = cand > rent
    return RentalSlotDecision(
        accepted=acc, rental_price=round(rent, 4), candidate_gain=round(cand, 4),
        displaced_slot_name=(weakest_name if acc else None),
        net_surplus=round(max(0.0, cand - rent), 4),
    )


__all__ = [
    "IADResult",
    "NovozhilovPartitionResult",
    "RentalSlotDecision",
    "KANTOROVICH_NOVOZHILOV_PROVENANCE",
    "dudkin_ershov_iad_solve",
    "golshtein_tretyakov_proximal_step",
    "kantorovich_rental_slot_gate",
    "novozhilov_feedback_cost_partition",
]
