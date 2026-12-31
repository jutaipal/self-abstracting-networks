#!/usr/bin/env python3
"""
General Kantorovich-Novozhilov Reversible Self-Abstractor (`KantorovichNovozhilovAbstractor`)
==========================================================================
Domain-independent, zero-torch, reversible self-abstractor integrating all four pillars
of the Kantorovich-Novozhilov optimal-planning school directly into the self-abstraction loop:

  1. Dudkin–Ershov (1965/1979) Iterative Aggregation–Disaggregation (IAD):
     Iteratively aggregates compatible contexts into shared cluster abstractions (`P`),
     disaggregates back down (`Q^(s)`) to measure per-context OOF discrepancy («невязка»),
     and reversibly SPLITS any cluster whose internal discrepancy refuses to contract or
     breaks under later regime drift (`revise_on_new_batch`)!
  2. Novozhilov (1967) «Затраты обратной связи» (Feedback Costs) + Complementary Opportunity Cost:
     Separately prices harmful cross-context mismatch (`C_fb`) from beneficial complementary /
     expressive deviations (`G_comp`), maximizing net surplus `G_comp - C_fb - tau_kraft`
     instead of over-suppressing complementary signals!
  3. Two-Sided Uncertain-Direction Kraft-MDL Gate:
     Evaluates candidate complementary features symmetrically across both positive and negative
     effect directions (paying exact two-sided Kraft tax `log2(2 * M / alpha)`).
  4. Kantorovich (1959) «Прокатные оценки» (Rental Price Allocation) + Gol'shtein–Tret'yakov
     (1974/1989) Modified-Lagrangian Proximal Stabilization:
     Manages a strict finite feature budget `K_max` via live slot rental prices `lambda_rent`
     and proximal stability on flat plateaus!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))


def _binary_nll_bits(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.sum(y * np.log2(pc) + (1.0 - y) * np.log2(1.0 - pc)))


def _fit_ridge_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1.0,
    prev_w: Optional[np.ndarray] = None,
    prox_gamma: float = 0.0,
    max_iter: int = 25,
) -> Tuple[np.ndarray, float]:
    """Pure-NumPy Newton-Raphson L2-regularized logistic regression with optional
    Gol'shtein–Tret'yakov quadratic proximal anchor `0.5 * prox_gamma * ||w - prev_w||^2`."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n, d = X_arr.shape
    w = np.zeros(d, dtype=np.float64) if prev_w is None else np.asarray(prev_w, dtype=np.float64).copy()
    p_bar = float(np.clip(np.mean(y_arr), 0.02, 0.98))
    b = float(math.log(p_bar / (1.0 - p_bar)))
    if d == 0 or n < 2:
        return w, b
    w_ref = np.zeros(d, dtype=np.float64) if prev_w is None else np.asarray(prev_w, dtype=np.float64)
    lam_tot = max(1e-4, float(l2)) + max(0.0, float(prox_gamma))

    for _ in range(max_iter):
        z = X_arr @ w + b
        p = _sigmoid(z)
        wt = np.maximum(p * (1.0 - p), 1e-5)
        r = p - y_arr
        g_w = (X_arr.T @ r) / n + (l2 / n) * w + (prox_gamma / n) * (w - w_ref)
        g_b = float(np.mean(r))
        # (d+1)x(d+1) Hessian
        Xw = X_arr * wt[:, None]
        H_ww = (X_arr.T @ Xw) / n + (lam_tot / n) * np.eye(d)
        H_wb = np.mean(Xw, axis=0)
        H_bb = float(np.mean(wt)) + 1e-5
        H = np.zeros((d + 1, d + 1), dtype=np.float64)
        H[:d, :d] = H_ww
        H[:d, d] = H_wb
        H[d, :d] = H_wb
        H[d, d] = H_bb
        g = np.concatenate([g_w, [g_b]])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        w -= step[:d]
        b -= float(step[d])
        if float(np.linalg.norm(step)) < 1e-5:
            break
    return w, b


def _oof_logistic_logits(X: np.ndarray, y: np.ndarray, *, l2: float = 1.5, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Leak-free stratified K-fold OOF logits using pure NumPy."""
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(y_arr)
    oof = np.zeros(n, dtype=np.float64)
    pos = np.where(y_arr >= 0.5)[0]
    neg = np.where(y_arr < 0.5)[0]
    k = min(int(n_folds), max(2, min(len(pos), len(neg))))
    if k < 2:
        p = float(np.clip(np.mean(y_arr), 0.05, 0.95))
        return np.full(n, math.log(p / (1.0 - p)), dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos = rng.permutation(pos)
    neg = rng.permutation(neg)
    folds: List[List[int]] = [[] for _ in range(k)]
    for i, idx in enumerate(pos):
        folds[i % k].append(int(idx))
    for i, idx in enumerate(neg):
        folds[i % k].append(int(idx))
    for f in range(k):
        va = np.array(folds[f], dtype=np.int64)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[va] = False
        tr = np.where(tr_mask)[0]
        w, b = _fit_ridge_logistic(X[tr], y_arr[tr], l2=l2)
        oof[va] = X[va] @ w + b
    return oof


@dataclass
class ContextAbstractionState:
    """Learned state for one context inside `KantorovichNovozhilovAbstractor`."""

    context_id: str
    cluster_id: int
    active_feature_ids: List[int]
    active_slot_gains_bits: Dict[int, float]
    weights: np.ndarray
    bias: float
    alpha_shared: float
    local_oof_nll_bits: float
    final_oof_nll_bits: float
    novozhilov_feedback_cost_bits: float
    revision_count: int = 0


@dataclass
class ReversibleAbstractorReport:
    """Full auditable trace of the Kantorovich-Novozhilov Reversible Self-Abstractor."""

    clusters: Dict[int, List[str]]
    n_iad_iterations: int
    n_reversible_splits: int
    n_rental_swaps: int
    per_context_alpha: Dict[str, float]
    per_context_active_features: Dict[str, List[int]]
    per_context_feedback_cost_bits: Dict[str, float]
    per_context_gain_bits: Dict[str, float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class KantorovichNovozhilovAbstractor:
    """General, reversible, zero-torch self-abstractor uniting:
      - Dudkin–Ershov Iterative Aggregation–Disaggregation (IAD) with automatic невязка splitting
      - Novozhilov Feedback-Cost (`C_fb`) vs. Complementary Opportunity-Cost (`G_comp`) accounting
      - Two-sided uncertain-direction Kraft-MDL feature discovery
      - Kantorovich Rental-Price (`lambda_rent`) finite-capacity slot allocation (`K_max`)
      - Gol'shtein–Tret'yakov Modified-Lagrangian proximal stabilization (`prox_gamma`)
    """

    def __init__(
        self,
        *,
        max_capacity: int = 4,
        alpha_fwer: float = 0.05,
        l2_reg: float = 1.5,
        prox_gamma: float = 0.35,
        max_iad_iters: int = 8,
        novozhilov_split_bits: float = 2.0,
        rental_swap_margin_bits: float = 0.75,
        seed: int = 42,
    ) -> None:
        self.max_capacity = int(max_capacity)
        self.alpha_fwer = float(alpha_fwer)
        self.l2_reg = float(l2_reg)
        self.prox_gamma = float(prox_gamma)
        self.max_iad_iters = int(max_iad_iters)
        self.novozhilov_split_bits = float(novozhilov_split_bits)
        self.rental_swap_margin_bits = float(rental_swap_margin_bits)
        self.seed = int(seed)

        self.contexts_: Dict[str, ContextAbstractionState] = {}
        self.clusters_: Dict[int, List[str]] = {}
        self.cluster_models_: Dict[int, Tuple[np.ndarray, float, List[int]]] = {}
        self._data_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._n_splits: int = 0
        self._n_swaps: int = 0
        self._n_iad_iters: int = 0

    def _select_features_two_sided_kantorovich(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        initial_slots: Optional[Dict[int, float]] = None,
        seed_off: int = 0,
    ) -> Tuple[List[int], Dict[int, float], int]:
        """Selects up to `max_capacity` features using:
          1. Two-sided uncertain-direction Kraft-MDL residual gain (catches BOTH + and - signals!),
          2. Kantorovich «прокатная оценка» capacity-slot replacement when full!"""
        n, d = X.shape
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        p_null = np.full(n, float(np.clip(np.mean(y_arr), 0.02, 0.98)), dtype=np.float64)
        base_bits = _binary_nll_bits(y_arr, p_null)
        # Two-sided Kraft multiplicity tax (factor 2 accounts for uncertain sign direction ±!)
        kraft_tax = math.log2(max(2.0, 2.0 * float(d) / max(1e-6, self.alpha_fwer)))

        active_gains: Dict[int, float] = dict(initial_slots or {})
        n_swaps = 0

        # Evaluate marginal OOF gain of current slots if pre-populated
        cur_ids = sorted(active_gains.keys())
        cur_bits = (
            _binary_nll_bits(y_arr, _sigmoid(_oof_logistic_logits(X[:, cur_ids], y_arr, l2=self.l2_reg, seed=self.seed + seed_off)))
            if cur_ids else base_bits
        )

        for step in range(max(self.max_capacity + 2, 4)):
            best_j = -1
            best_gain = 0.0
            for j in range(d):
                if j in active_gains:
                    continue
                cand_ids = sorted(list(active_gains.keys()) + [j])
                # Two-sided OOF logistic fits BOTH + and - signs without sign-lock!
                oof_lg = _oof_logistic_logits(X[:, cand_ids], y_arr, l2=self.l2_reg, seed=self.seed + seed_off + step)
                cand_bits = _binary_nll_bits(y_arr, _sigmoid(oof_lg))
                gain = cur_bits - cand_bits
                if gain > best_gain:
                    best_gain = gain
                    best_j = j

            if best_j < 0 or best_gain <= kraft_tax:
                break

            if len(active_gains) < self.max_capacity:
                active_gains[best_j] = round(float(best_gain), 4)
                cur_ids = sorted(active_gains.keys())
                cur_bits = _binary_nll_bits(
                    y_arr, _sigmoid(_oof_logistic_logits(X[:, cur_ids], y_arr, l2=self.l2_reg, seed=self.seed + seed_off + step + 1))
                )
            else:
                # Kantorovich «прокатная оценка»: swap weakest occupied slot iff candidate beats rental price!
                weakest_j, lam_rent = min(active_gains.items(), key=lambda kv: kv[1])
                cand_swap_ids = sorted([k for k in active_gains.keys() if k != weakest_j] + [best_j])
                swap_bits = _binary_nll_bits(
                    y_arr, _sigmoid(_oof_logistic_logits(X[:, cand_swap_ids], y_arr, l2=self.l2_reg, seed=self.seed + seed_off + step + 1))
                )
                swap_gain = cur_bits - swap_bits
                if swap_gain > self.rental_swap_margin_bits and best_gain > lam_rent + self.rental_swap_margin_bits:
                    del active_gains[weakest_j]
                    active_gains[best_j] = round(float(best_gain), 4)
                    cur_ids = cand_swap_ids
                    cur_bits = swap_bits
                    n_swaps += 1
                else:
                    break

        return sorted(active_gains.keys()), active_gains, n_swaps

    def _fit_cluster_and_audit_novozhilov(
        self,
        cid: int,
        members: List[str],
        local_oof: Dict[str, np.ndarray],
        local_nll: Dict[str, float],
        prev_cluster_w: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, List[int], Dict[str, float], Dict[str, float]]:
        """Aggregates `members` into a cluster model (`P`), disaggregates back down (`Q`) onto
        each member `c`, and computes exact per-member Kantorovich `alpha_c` AND Novozhilov
        feedback cost `C_fb(cluster, c)` (positive iff forcing `c` into the cluster harms `c`!)."""
        X_pool = np.vstack([self._data_cache[m][0] for m in members])
        y_pool = np.concatenate([self._data_cache[m][1] for m in members])
        d = X_pool.shape[1]

        # Select cluster features under finite capacity K_max (stay empty on pure null!)
        c_feats, _, sw = self._select_features_two_sided_kantorovich(X_pool, y_pool, seed_off=cid * 13)
        self._n_swaps += sw
        if not c_feats:
            # Even if opposing contexts cancelled each other in the pooled cluster, compute
            # leave-one-context-out Novozhilov feedback costs to detect an opposite-sign offender!
            fb_cancel: Dict[str, float] = {}
            for m in members:
                if len(members) >= 2:
                    Xm, ym = self._data_cache[m]
                    others = [o for o in members if o != m]
                    Xo = np.vstack([self._data_cache[o][0] for o in others])
                    yo = np.concatenate([self._data_cache[o][1] for o in others])
                    f_o, _, _ = self._select_features_two_sided_kantorovich(Xo, yo, seed_off=cid * 31 + len(m))
                    if f_o:
                        wo, bo = _fit_ridge_logistic(Xo[:, f_o], yo, l2=self.l2_reg)
                        cl_nll = _binary_nll_bits(ym, _sigmoid(Xm[:, f_o] @ wo + bo))
                        fb_cancel[m] = round(max(0.0, cl_nll - local_nll[m]), 4)
                    else:
                        fb_cancel[m] = 0.0
                else:
                    fb_cancel[m] = 0.0
            p_bar = float(np.clip(np.mean(y_pool), 0.02, 0.98))
            b_null = float(math.log(p_bar / (1.0 - p_bar)))
            return (
                np.zeros(d, dtype=np.float64),
                b_null,
                [],
                {m: 0.0 for m in members},
                fb_cancel,
            )

        prev_sub = (
            prev_cluster_w[c_feats]
            if (prev_cluster_w is not None and len(prev_cluster_w) == d)
            else None
        )
        w_sub, b_cl = _fit_ridge_logistic(
            X_pool[:, c_feats], y_pool, l2=self.l2_reg, prev_w=prev_sub, prox_gamma=self.prox_gamma
        )
        w_full = np.zeros(d, dtype=np.float64)
        w_full[c_feats] = w_sub

        # Downward Disaggregation: evaluate cluster prior on EACH individual member `m` via leave-one-context-out!
        alphas: Dict[str, float] = {}
        fb_costs: Dict[str, float] = {}
        for m in members:
            Xm, ym = self._data_cache[m]
            # Strictly leak-free leave-member-out cluster model when >=2 members!
            if len(members) >= 2:
                others = [o for o in members if o != m]
                Xo = np.vstack([self._data_cache[o][0] for o in others])
                yo = np.concatenate([self._data_cache[o][1] for o in others])
                wo_sub, bo = _fit_ridge_logistic(Xo[:, c_feats], yo, l2=self.l2_reg)
                lg_cl_m = Xm[:, c_feats] @ wo_sub + bo
            else:
                lg_cl_m = local_oof[m]

            cl_nll = _binary_nll_bits(ym, _sigmoid(lg_cl_m))
            # Novozhilov feedback cost: how many bits worse the shared cluster prior is than local OOF!
            fb_cost = max(0.0, cl_nll - local_nll[m])
            fb_costs[m] = round(float(fb_cost), 4)

            # Optimal Kantorovich convex blend `alpha in [0, 1]` between local OOF & cluster prior
            best_a, best_ll = 0.0, local_nll[m]
            for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                lg_mix = (1.0 - a) * local_oof[m] + a * lg_cl_m
                ll = _binary_nll_bits(ym, _sigmoid(lg_mix))
                if ll < best_ll - 1e-6:
                    best_ll = ll
                    best_a = a
            alphas[m] = best_a

        return w_full, b_cl, c_feats, alphas, fb_costs

    def fit(self, context_datasets: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> ReversibleAbstractorReport:
        """Runs Dudkin–Ershov IAD + Novozhilov Feedback-Cost Splitting + Kantorovich Rental Allocation."""
        self._data_cache = {
            cid: (np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64).ravel())
            for cid, (X, y) in context_datasets.items()
        }
        ctx_names = list(self._data_cache.keys())
        self._n_splits = 0
        self._n_swaps = 0

        # Step 1: Compute per-context local particular baseline (strictly leak-free OOF!)
        local_feats: Dict[str, List[int]] = {}
        local_slots: Dict[str, Dict[int, float]] = {}
        local_oof: Dict[str, np.ndarray] = {}
        local_nll: Dict[str, float] = {}
        for idx, cid in enumerate(ctx_names):
            Xc, yc = self._data_cache[cid]
            f_ids, s_gains, sw = self._select_features_two_sided_kantorovich(Xc, yc, seed_off=100 + idx * 17)
            self._n_swaps += sw
            local_feats[cid] = f_ids
            local_slots[cid] = s_gains
            if f_ids:
                oof_lg = _oof_logistic_logits(Xc[:, f_ids], yc, l2=self.l2_reg, seed=self.seed + idx)
            else:
                p_b = float(np.clip(np.mean(yc), 0.05, 0.95))
                oof_lg = np.full(len(yc), math.log(p_b / (1.0 - p_b)), dtype=np.float64)
            local_oof[cid] = oof_lg
            local_nll[cid] = _binary_nll_bits(yc, _sigmoid(oof_lg))

        # Step 2: Dudkin–Ershov IAD loop — start maximally shared (1 cluster) and reversibly split
        # every context whose Novozhilov feedback cost exceeds `novozhilov_split_bits`!
        clusters: Dict[int, List[str]] = {0: list(ctx_names)}
        next_cid = 1
        prev_ws: Dict[int, np.ndarray] = {}
        final_alphas: Dict[str, float] = {c: 0.0 for c in ctx_names}
        final_fb: Dict[str, float] = {c: 0.0 for c in ctx_names}

        for it in range(1, self.max_iad_iters + 1):
            self._n_iad_iters = it
            any_split = False
            new_clusters: Dict[int, List[str]] = {}
            for cid, members in list(clusters.items()):
                w_full, b_cl, c_feats, alphas, fb_costs = self._fit_cluster_and_audit_novozhilov(
                    cid, members, local_oof, local_nll, prev_cluster_w=prev_ws.get(cid)
                )
                prev_ws[cid] = w_full
                self.cluster_models_[cid] = (w_full, b_cl, c_feats)
                for m in members:
                    final_alphas[m] = alphas[m]
                    final_fb[m] = fb_costs[m]

                # Novozhilov Hard-Stop Split: if multi-member cluster inflicts excessive feedback cost
                # on any member (the worst offender!), reversibly split that offender out!
                if len(members) >= 2:
                    worst_m = max(members, key=lambda m: fb_costs[m])
                    if fb_costs[worst_m] > self.novozhilov_split_bits or (c_feats and alphas[worst_m] == 0.0):
                        rem = [m for m in members if m != worst_m]
                        new_clusters[cid] = rem
                        new_clusters[next_cid] = [worst_m]
                        next_cid += 1
                        self._n_splits += 1
                        any_split = True
                    else:
                        new_clusters[cid] = members
                else:
                    new_clusters[cid] = members
            clusters = new_clusters
            if not any_split:
                break

        # Final pass: fit clean cluster models & per-context Kantorovich-blended + complementary states!
        self.clusters_ = clusters
        self.cluster_models_ = {}
        self.contexts_ = {}
        per_ctx_gain: Dict[str, float] = {}

        for cid, members in clusters.items():
            w_cl, b_cl, c_feats, alphas, fb_costs = self._fit_cluster_and_audit_novozhilov(
                cid, members, local_oof, local_nll, prev_cluster_w=prev_ws.get(cid)
            )
            self.cluster_models_[cid] = (w_cl, b_cl, c_feats)
            for m in members:
                Xm, ym = self._data_cache[m]
                d = Xm.shape[1]
                # Combine shared cluster abstraction (weight alpha) + local complementary features!
                f_loc = local_feats[m]
                w_loc_full = np.zeros(d, dtype=np.float64)
                if f_loc:
                    wl, bl = _fit_ridge_logistic(Xm[:, f_loc], ym, l2=self.l2_reg)
                    w_loc_full[f_loc] = wl
                else:
                    p_b = float(np.clip(np.mean(ym), 0.05, 0.95))
                    bl = float(math.log(p_b / (1.0 - p_b)))
                a_m = alphas[m] if len(members) >= 2 else 0.0
                w_comb = (1.0 - a_m) * w_loc_full + a_m * w_cl
                b_comb = (1.0 - a_m) * bl + a_m * b_cl
                active_union = sorted(set(f_loc) | (set(c_feats) if a_m > 0.0 else set()))
                # Enforce hard capacity K_max on active_union via Kantorovich rental ranking!
                if len(active_union) > self.max_capacity:
                    ranked = sorted(active_union, key=lambda j: -abs(w_comb[j]))[: self.max_capacity]
                    mask = np.zeros(d, dtype=bool)
                    mask[ranked] = True
                    w_comb = np.where(mask, w_comb, 0.0)
                    active_union = sorted(ranked)

                final_nll = _binary_nll_bits(ym, _sigmoid(Xm @ w_comb + b_comb))
                per_ctx_gain[m] = round(max(0.0, local_nll[m] - final_nll), 4)
                self.contexts_[m] = ContextAbstractionState(
                    context_id=m, cluster_id=cid, active_feature_ids=active_union,
                    active_slot_gains_bits=local_slots[m], weights=w_comb, bias=b_comb,
                    alpha_shared=round(float(a_m), 4), local_oof_nll_bits=round(local_nll[m], 4),
                    final_oof_nll_bits=round(final_nll, 4),
                    novozhilov_feedback_cost_bits=round(float(fb_costs[m]), 4),
                )

        return self.report(per_ctx_gain)

    def revise_on_new_batch(
        self, context_id: str, X_new: np.ndarray, y_new: np.ndarray
    ) -> Tuple[bool, float, float]:
        """Reversible Revision Gate (Astra's Mission: 'when existing abstractions must be revised'):
        Tests whether `context_id`'s existing shared cluster abstraction still fits the new
        batch `(X_new, y_new)` or has drifted!
        If the cluster's Novozhilov discrepancy on the new batch exceeds `novozhilov_split_bits`
        relative to a fresh local fit on `(X_new, y_new)`, **reversibly splits `context_id`**
        out of its stale cluster and refits it on its new law!
        Returns `(revised, stale_nll_bits, revised_nll_bits)`."""
        Xn = np.asarray(X_new, dtype=np.float64)
        yn = np.asarray(y_new, dtype=np.float64).ravel()
        if context_id not in self.contexts_:
            if not self.contexts_:
                raise ValueError(
                    f"Cannot revise unseen context_id={context_id!r} before fit() has been called."
                )
            # Route unseen OOD context to the best-fitting existing cluster prototype first (BUG-004 fix)
            best_proto = min(
                self.contexts_.values(),
                key=lambda cst: _binary_nll_bits(yn, _sigmoid(Xn @ cst.weights + cst.bias)),
            )
            st = ContextAbstractionState(
                context_id=str(context_id),
                cluster_id=int(best_proto.cluster_id),
                active_feature_ids=list(best_proto.active_feature_ids),
                active_slot_gains_bits=list(best_proto.active_slot_gains_bits),
                weights=np.asarray(best_proto.weights, dtype=np.float64).copy(),
                bias=float(best_proto.bias),
                alpha_shared=float(best_proto.alpha_shared),
                local_oof_nll_bits=0.0,
                final_oof_nll_bits=0.0,
                novozhilov_feedback_cost_bits=0.0,
                revision_count=0,
            )
            self.contexts_[str(context_id)] = st
            self.clusters_.setdefault(int(best_proto.cluster_id), []).append(str(context_id))
            self._data_cache[str(context_id)] = (Xn, yn)
        else:
            st = self.contexts_[context_id]
        stale_nll = _binary_nll_bits(yn, _sigmoid(Xn @ st.weights + st.bias))

        # Fit fresh local OOF model on the new batch to check for regime drift!
        f_new, s_new, sw = self._select_features_two_sided_kantorovich(Xn, yn, seed_off=999)
        self._n_swaps += sw
        if not f_new:
            return False, round(stale_nll, 4), round(stale_nll, 4)
        oof_new = _oof_logistic_logits(Xn[:, f_new], yn, l2=self.l2_reg, seed=self.seed + 77)
        fresh_nll = _binary_nll_bits(yn, _sigmoid(oof_new))

        # If stale shared abstraction suffers Novozhilov drift penalty > threshold -> REVISE & SPLIT!
        if (stale_nll - fresh_nll) > self.novozhilov_split_bits:
            d = Xn.shape[1]
            wn, bn = _fit_ridge_logistic(Xn[:, f_new], yn, l2=self.l2_reg)
            w_full = np.zeros(d, dtype=np.float64)
            w_full[f_new] = wn
            # Split context_id into its own fresh cluster!
            old_cid = st.cluster_id
            if old_cid in self.clusters_ and context_id in self.clusters_[old_cid] and len(self.clusters_[old_cid]) > 1:
                self.clusters_[old_cid] = [m for m in self.clusters_[old_cid] if m != context_id]
                new_cid = max(self.clusters_.keys()) + 1
                self.clusters_[new_cid] = [context_id]
                st.cluster_id = new_cid
                self._n_splits += 1
            st.weights = w_full
            st.bias = bn
            st.active_feature_ids = f_new
            st.active_slot_gains_bits = s_new
            st.alpha_shared = 0.0
            st.revision_count += 1
            self._data_cache[context_id] = (Xn, yn)
            return True, round(stale_nll, 4), round(fresh_nll, 4)
        return False, round(stale_nll, 4), round(stale_nll, 4)

    def predict_proba(self, context_id: str, X_new: np.ndarray) -> np.ndarray:
        st = self.contexts_[context_id]
        X_arr = np.asarray(X_new, dtype=np.float64)
        return _sigmoid(X_arr @ st.weights + st.bias)

    def report(self, per_ctx_gain: Optional[Dict[str, float]] = None) -> ReversibleAbstractorReport:
        return ReversibleAbstractorReport(
            clusters={k: list(v) for k, v in self.clusters_.items()},
            n_iad_iterations=self._n_iad_iters,
            n_reversible_splits=self._n_splits,
            n_rental_swaps=self._n_swaps,
            per_context_alpha={c: s.alpha_shared for c, s in self.contexts_.items()},
            per_context_active_features={c: list(s.active_feature_ids) for c, s in self.contexts_.items()},
            per_context_feedback_cost_bits={c: s.novozhilov_feedback_cost_bits for c, s in self.contexts_.items()},
            per_context_gain_bits=dict(per_ctx_gain or {}),
        )

    def domain_specific_direction(
        self,
        context_id: str,
        shared_direction: Optional[np.ndarray] = None,
        *,
        alpha_override: Optional[float] = None,
    ) -> np.ndarray:
        """Returns the unit-normalized Kantorovich-blended Domain-Specific Injection Direction
        `u_d = unit(alpha_d * w_shared + (1 - alpha_d) * w_particular_d)` so generative injection
        respects BOTH shared cross-domain structure AND domain-particular coordinates!"""
        st = self.contexts_[context_id]
        w_part = np.asarray(st.weights, dtype=np.float64)
        a = float(st.alpha_shared if alpha_override is None else alpha_override)
        if shared_direction is None:
            cid = st.cluster_id
            w_sh = self.cluster_models_[cid][0] if cid in self.cluster_models_ else w_part
        else:
            w_sh = np.asarray(shared_direction, dtype=np.float64)
        w_sh_u = w_sh / max(float(np.linalg.norm(w_sh)), 1e-12)
        w_pt_u = w_part / max(float(np.linalg.norm(w_part)), 1e-12)
        v = a * w_sh_u + (1.0 - a) * w_pt_u
        return v / max(float(np.linalg.norm(v)), 1e-12)


@dataclass
class ManifoldShapeAudit:
    """Multi-dimensional trajectory geometry & collapse audit (strictly beyond 1D scalar IC!)."""

    d_eff: float
    d_spec: float
    top3_geom_vol: float
    shape_curvature: float
    shape_fidelity: float
    collapsed: bool
    shadow_price_collapse: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def audit_trajectory_manifold(
    Z: np.ndarray,
    *,
    ref_mu: Optional[np.ndarray] = None,
    ref_sd: Optional[np.ndarray] = None,
    Z_ref: Optional[np.ndarray] = None,
    min_d_eff: float = 1.50,
    min_vol3: float = 0.20,
    curv_bounds: Tuple[float, float] = (0.75, 1.78),
) -> ManifoldShapeAudit:
    """Audits a multi-step trajectory `Z` of shape `(B, p)` in a standardized `p`-D manifold:
      - `d_eff`: Participation ratio `(sum lam)^2 / sum(lam^2)` (catches Rank-1 loop/ping-pong collapse!)
      - `d_spec`: Exponential spectral entropy `exp(-sum p_k ln p_k)`
      - `top3_geom_vol`: `(lam1 * lam2 * lam3)^(1/3)` (3D occupied manifold volume)
      - `shape_curvature`: Mean turning angle `1 - cos(dz_t, dz_{t-1})` (catches 0.0 line & 2.0 ping-pong!)
      - `shape_fidelity`: Mean step-direction cosine alignment with `Z_ref` (if provided)
      - `shadow_price_collapse`: Kantorovich penalty (> 0 iff dimensionality, volume, or shape collapsed!)
    """
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim != 2 or Z_arr.shape[0] < 4:
        return ManifoldShapeAudit(1.0, 1.0, 0.0, 0.0, 0.0, True, 10.0)
    if ref_mu is not None and ref_sd is not None:
        Zs = (Z_arr - np.asarray(ref_mu, dtype=np.float64)) / np.maximum(np.asarray(ref_sd, dtype=np.float64), 1e-6)
    else:
        Zs = (Z_arr - np.mean(Z_arr, axis=0)) / np.maximum(np.std(Z_arr, axis=0), 1e-6)

    Zc = Zs - np.mean(Zs, axis=0)
    cov = (Zc.T @ Zc) / max(1, Zc.shape[0] - 1)
    eigs = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    s1 = float(np.sum(eigs))
    s2 = float(np.sum(eigs ** 2))
    d_eff = float((s1 ** 2) / max(s2, 1e-12)) if s1 > 1e-9 else 0.0
    p_e = eigs / max(s1, 1e-12)
    p_pos = p_e[p_e > 1e-12]
    d_spec = float(math.exp(-float(np.sum(p_pos * np.log(p_pos))))) if len(p_pos) else 0.0
    vol3 = float((eigs[0] * eigs[1] * eigs[2]) ** (1.0 / 3.0)) if len(eigs) >= 3 else 0.0

    dz = np.diff(Zs, axis=0)
    norms = np.linalg.norm(dz, axis=1)
    curvs = []
    for i in range(1, len(dz)):
        if norms[i] > 1e-5 and norms[i - 1] > 1e-5:
            c = float(np.dot(dz[i], dz[i - 1]) / (norms[i] * norms[i - 1]))
            curvs.append(1.0 - max(-1.0, min(1.0, c)))
    curv = float(np.mean(curvs)) if curvs else 0.0

    fidelity = 1.0
    if Z_ref is not None and np.asarray(Z_ref).shape == Z_arr.shape:
        Zr = np.asarray(Z_ref, dtype=np.float64)
        if ref_mu is not None and ref_sd is not None:
            Zr = (Zr - np.asarray(ref_mu, dtype=np.float64)) / np.maximum(np.asarray(ref_sd, dtype=np.float64), 1e-6)
        dzr = np.diff(Zr, axis=0)
        nr = np.linalg.norm(dzr, axis=1)
        fids = [
            float(np.dot(dz[i], dzr[i]) / (norms[i] * nr[i]))
            for i in range(len(dz))
            if norms[i] > 1e-5 and nr[i] > 1e-5
        ]
        fidelity = float(np.mean(fids)) if fids else 0.0

    d_def = max(0.0, float(min_d_eff) - d_eff)
    v_def = max(0.0, float(min_vol3) - vol3)
    c_def = max(0.0, float(curv_bounds[0]) - curv) + max(0.0, curv - float(curv_bounds[1]))
    shadow = 2.5 * d_def + 4.0 * v_def + 2.0 * c_def
    collapsed = bool(d_def > 0.0 or v_def > 0.0 or c_def > 0.0)
    return ManifoldShapeAudit(
        d_eff=round(d_eff, 4),
        d_spec=round(d_spec, 4),
        top3_geom_vol=round(vol3, 4),
        shape_curvature=round(curv, 4),
        shape_fidelity=round(fidelity, 4),
        collapsed=collapsed,
        shadow_price_collapse=round(float(shadow), 4),
    )


def project_manifold_preserving(
    Z_host: np.ndarray,
    direction: np.ndarray,
    domain_interior_target: np.ndarray,
    *,
    strength: float = 1.0,
    compress_along_u: float = 0.0,
    visionary_dir: Optional[np.ndarray] = None,
    visionary_radius: float = 0.0,
    manifold_cov: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Orthogonal-Complement & Controlled-Pareto Projection + Riemannian Σ⁻¹ Visionary Escape:
      1. Mean shift along unit domain-specific direction `u` toward interior target `mu_target`:
           `delta_u = lam * (u^T (mu_target - mean(Z_host))) * u`
      2. Controlled Pareto compression `gamma = clip(compress_along_u, 0, 0.35)` ONLY along `u`.
      3. Optional Visionary Escape (`visionary_dir`, `visionary_radius`):
         - If `manifold_cov` (empirical manifold covariance Σ) is provided, uses the **Riemannian
           Σ⁻¹-conjugate natural direction** `v_riem ∝ Σ v - ((u^T Σ v) / (u^T Σ u)) Σ u`!
           This strictly preserves the hit coordinate (`u^T v_riem == 0`) WHILE minimizing
           Mahalanobis off-manifold stress `v^T Σ⁻¹ v` across non-orthogonal coupled features!
         - Otherwise falls back to Euclidean Gram-Schmidt `v - (u^T v) u`.
    When `compress_along_u == 0.0` and `visionary_radius == 0.0`, this reduces to exact
    covariance/eigenvalue/curvature isometry (`Cov(Z_new) == Cov(Z_host)`)."""
    Z = np.asarray(Z_host, dtype=np.float64)
    u = np.asarray(direction, dtype=np.float64).ravel()
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    mu_t = np.asarray(domain_interior_target, dtype=np.float64).ravel()
    lam = float(np.clip(strength, 0.0, 1.0))
    gamma = float(np.clip(compress_along_u, 0.0, 0.35))

    mean_host = np.mean(Z, axis=0)
    Zc = Z - mean_host[None, :]
    proj_u = (Zc @ u)[:, None] * u[None, :]
    Zc_perp = Zc - proj_u
    Z_new = mean_host[None, :] + Zc_perp + (1.0 - lam * gamma) * proj_u
    delta_scalar = float(np.dot(u, mu_t - mean_host))
    Z_new = Z_new + (lam * delta_scalar) * u[None, :]

    if visionary_dir is not None and abs(float(visionary_radius)) > 1e-12:
        v = np.asarray(visionary_dir, dtype=np.float64).ravel()
        if manifold_cov is not None:
            Sigma = np.asarray(manifold_cov, dtype=np.float64)
            g_nat = Sigma @ v
            sig_u = Sigma @ u
            denom = float(np.dot(u, sig_u))
            v_orth = g_nat - (float(np.dot(u, g_nat)) / max(denom, 1e-12)) * sig_u
        else:
            v_orth = v - float(np.dot(v, u)) * u
        v_norm = float(np.linalg.norm(v_orth))
        if v_norm > 1e-12:
            v_hat = v_orth / v_norm
            t_arc = np.sin(np.linspace(0.0, 2.0 * math.pi, Z.shape[0]))
            Z_new = Z_new + float(visionary_radius) * (0.85 + 0.25 * t_arc)[:, None] * v_hat[None, :]
    return Z_new
