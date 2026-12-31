"""Blind Unsupervised Implicit-Law & Conservation-Invariant Discoverer (`san.hasa.implicit_law`).

Given ONLY an unlabeled state table `X` (ZERO target column `y`!), discovers exact or
near-exact implicit equations / conservation laws `g(x_j) - f(X_{-j}) = const` by:
  1. Iterating over candidate target coordinates `j` (and generic canonical charts `x_j`,
     `x_j^2`, `log(x_j)` for positive cols, `log(1 - x_j)` for `(0, 1)` cols).
  2. Fitting `SANSession` strictly on `(X_train, X_val_screen)` predicting `g(x_j)` from `X_{-j}`.
  3. Confirming ONLY on untouched `val_confirm` via exact Law-2 Kraft MDL + strict invariance
     threshold (`val_confirm R^2 >= min_r2`, default `0.92`) so weak correlations and pure
     random noise produce **0 false invariants**!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.session import SANSession, SessionBudget


@dataclass
class DiscoveredInvariant:
    target_col: int
    target_expr: str
    rhs_rules: List[str]
    bias: float
    target_chart: str
    val_confirm_r2: float
    test_r2: Optional[float]
    invariance_ratio: float  # std(residual) / std(target); 0.0 = exact conservation law!
    n_rules: int
    equation_str: str


class ImplicitInvariantDiscoverer:
    """Unsupervised discoverer of hidden conservation laws `g(x_j) = f(X_{-j})` with zero `y`."""

    def __init__(
        self,
        *,
        min_confirm_r2: float = 0.92,
        max_rounds: int = 8,
        rich_primitives: Any = "on_demand",
        seed: int = 42,
    ) -> None:
        self.min_confirm_r2 = float(min_confirm_r2)
        self.max_rounds = int(max_rounds)
        self.rich_primitives = rich_primitives
        self.seed = int(seed)

    def discover(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        *,
        X_test: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        feature_units: Optional[Sequence[Optional[str]]] = None,
        top_k: int = 3,
        deduplicate_jacobian: bool = True,
        jacobian_indep_tol: float = 0.15,
    ) -> List[DiscoveredInvariant]:
        Xtr = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        Xva = np.atleast_2d(np.asarray(X_val, dtype=np.float64))
        Xte = None if X_test is None else np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        d = Xtr.shape[1]
        names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(d)]
        units = list(feature_units) if feature_units is not None else None

        found_with_fn: List[Tuple[DiscoveredInvariant, Any]] = []
        for j in range(d):
            col_tr = Xtr[:, j]
            col_va = Xva[:, j]
            if float(np.std(col_tr)) <= 1e-8 or float(np.std(col_va)) <= 1e-8:
                continue
            other_idx = [k for k in range(d) if k != j]
            other_names = [names[k] for k in other_idx]
            other_units = None if units is None else [units[k] for k in other_idx]

            # Build canonical target charts strictly from train domain properties
            charts: List[Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray]]] = [
                (names[j], col_tr, col_va, None if Xte is None else Xte[:, j]),
            ]
            # If column changes sign (like momentum p), also test energy-like square `0.5 * p^2`!
            if float(np.min(col_tr)) < 0.0 and float(np.max(col_tr)) > 0.0:
                charts.append((
                    f"{names[j]}^2",
                    col_tr ** 2,
                    col_va ** 2,
                    None if Xte is None else Xte[:, j] ** 2,
                ))
            # If column is strictly in (0, 1) (like epidemic fraction R_inf), test `ln(1 - x_j)`!
            if float(np.min(col_tr)) > 1e-4 and float(np.max(col_tr)) < 1.0 - 1e-4 and float(np.max(col_va)) < 1.0 - 1e-4:
                te_v = None if Xte is None else np.log(np.maximum(1.0 - Xte[:, j], 1e-6))
                charts.append((f"ln(1-{names[j]})", np.log(1.0 - col_tr), np.log(1.0 - col_va), te_v))

            best_for_j: Optional[Tuple[DiscoveredInvariant, Any]] = None

            def _make_residual_fn(
                col_j: int,
                expr_nm_c: str,
                sess_c: SANSession,
                other_idx_c: List[int],
                cross_k_list: List[int],
            ):
                def _eval_res(X_in: np.ndarray) -> np.ndarray:
                    X2 = np.atleast_2d(np.asarray(X_in, dtype=np.float64))
                    xj = X2[:, col_j]
                    if expr_nm_c == f"{names[col_j]}^2":
                        lhs_v = xj ** 2
                    elif expr_nm_c == f"ln(1-{names[col_j]})":
                        lhs_v = np.log(np.maximum(1.0 - xj, 1e-6))
                    else:
                        lhs_v = xj
                    if cross_k_list:
                        X_rhs = np.column_stack([X2[:, other_idx_c]] + [xj * X2[:, kk] for kk in cross_k_list])
                    else:
                        X_rhs = X2[:, other_idx_c]
                    if sess_c.target_chart == "log":
                        # Evaluate invariant directly in log space: ln(lhs) - z_hat = 0
                        A = sess_c._build_design(sess_c._sanitize_X(X_rhs), sess_c.active_features)
                        z_hat = A @ np.concatenate([sess_c.weights_, np.array([sess_c.bias_], dtype=np.float64)])
                        return np.log(np.maximum(lhs_v, 1e-12)) - z_hat
                    return lhs_v - sess_c.predict(X_rhs).mean
                return _eval_res

            def _eval_and_record(
                expr_nm: str,
                ytr_j: np.ndarray,
                yva_j: np.ndarray,
                yte_j: Optional[np.ndarray],
                Xtr_rhs: np.ndarray,
                Xva_rhs: np.ndarray,
                Xte_rhs: Optional[np.ndarray],
                rhs_names: List[str],
                rhs_units: Optional[List[Optional[str]]],
                *,
                interaction_order: int,
                rich_primitives: Any,
                seed_off: int,
                cross_src_cols: Optional[Dict[int, int]] = None,
            ) -> None:
                nonlocal best_for_j
                sess = SANSession(
                    Xtr_rhs, ytr_j, Xva_rhs, yva_j,
                    feature_names=rhs_names,
                    feature_units=rhs_units,
                    strategy={
                        "interaction_order": interaction_order,
                        "rich_primitives": rich_primitives,
                        "enable_prune_replace": True,
                        "max_candidates": 32,
                    },
                    budget=SessionBudget(max_rounds=self.max_rounds),
                    seed=self.seed + seed_off,
                )
                sess.run(max_rounds=self.max_rounds)
                if not sess.active_features:
                    return
                cf_idx = sess._val_confirm_idx
                cf_m = sess.evaluate_test(Xva_rhs[cf_idx], yva_j[cf_idx])
                cf_r2 = float(cf_m["r2"])
                if cf_r2 < self.min_confirm_r2:
                    return
                # Anti-tautology permutation guard for non-separable cross-terms `x_j * x_k`:
                # Shuffling the partner variable `x_k` on `val_confirm` MUST destroy R^2!
                if cross_src_cols:
                    used_cross = [
                        (loc_idx, orig_k)
                        for loc_idx, orig_k in cross_src_cols.items()
                        if any(loc_idx in sp.indices for sp in sess.active_features)
                    ]
                    if used_cross:
                        rng_perm = np.random.default_rng(self.seed + 7919 + seed_off)
                        Xva_shuf = Xva_rhs[cf_idx].copy()
                        perm_cf = rng_perm.permutation(len(cf_idx))
                        for loc_idx, orig_k in used_cross:
                            Xva_shuf[:, loc_idx] = Xva[cf_idx, j] * Xva[cf_idx[perm_cf], orig_k]
                        shuf_r2 = float(sess.evaluate_test(Xva_shuf, yva_j[cf_idx])["r2"])
                        if shuf_r2 > 0.70 or (cf_r2 - shuf_r2) < 0.25:
                            return
                te_r2 = None
                if Xte_rhs is not None and yte_j is not None:
                    te_r2 = float(sess.evaluate_test(Xte_rhs, yte_j)["r2"])
                inv_ratio = float(math.sqrt(max(0.0, 1.0 - cf_r2)))

                def _fmt(sp, w):
                    nm = sp.feature_id
                    for idx_loc, onm in enumerate(rhs_names):
                        nm = nm.replace(f"_{idx_loc}_", f"_{onm}_")
                        if nm.endswith(f"_{idx_loc}"):
                            nm = nm[: -(len(str(idx_loc)) + 1)] + f"_{onm}"
                    return f"{w:+.4f}*{nm}"

                r_list = [_fmt(sp, float(w)) for sp, w in zip(sess.active_features, sess.weights_)]
                lhs = f"ln({expr_nm})" if sess.target_chart == "log" else expr_nm
                eq = f"{lhs} = " + " ".join(r_list) + f" {sess.bias_:+.4f}"
                cand = DiscoveredInvariant(
                    target_col=j,
                    target_expr=expr_nm,
                    rhs_rules=r_list,
                    bias=round(float(sess.bias_), 4),
                    target_chart=sess.target_chart,
                    val_confirm_r2=round(cf_r2, 5),
                    test_r2=None if te_r2 is None else round(te_r2, 5),
                    invariance_ratio=round(inv_ratio, 5),
                    n_rules=len(r_list),
                    equation_str=eq,
                )
                def _inv_score(inv: DiscoveredInvariant) -> float:
                    nl_pen = 0.002 if inv.target_expr != names[inv.target_col] else 0.0
                    return inv.val_confirm_r2 - 0.005 * inv.n_rules - nl_pen

                cross_k_list = [cross_src_cols[pos] for pos in sorted(cross_src_cols.keys())] if cross_src_cols else []
                res_fn = _make_residual_fn(j, expr_nm, sess, other_idx, cross_k_list)
                if best_for_j is None or _inv_score(cand) > _inv_score(best_for_j[0]):
                    best_for_j = (cand, res_fn)

            for c_idx, (expr_nm, ytr_j, yva_j, yte_j) in enumerate(charts):
                # Pass 1: Separable conservation law `g(x_j) = f(X_{-j})`
                _eval_and_record(
                    expr_nm, ytr_j, yva_j, yte_j,
                    Xtr[:, other_idx], Xva[:, other_idx],
                    None if Xte is None else Xte[:, other_idx],
                    other_names, other_units,
                    interaction_order=2,
                    rich_primitives=self.rich_primitives,
                    seed_off=j * 13 + c_idx,
                )
                # Pass 2 (BUG-012 fix): Non-separable implicit cross-terms `{x_j * x_k : k != j}`
                # ONLY for strictly nonlinear charts `g(x_j)` (`ln(1 - x_j)`, `x_j^2`), never raw `x_j`,
                # and strictly verified by the partner-variable shuffle test above!
                if expr_nm != names[j]:
                    cross_cols_tr, cross_cols_va, cross_cols_te = [], [], []
                    cross_names: List[str] = []
                    cross_src_cols: Dict[int, int] = {}
                    for k in other_idx:
                        xk_tr = Xtr[:, k]
                        if float(np.std(xk_tr)) <= 0.15 * max(abs(float(np.mean(xk_tr))), 1e-6):
                            continue
                        loc_pos = len(other_idx) + len(cross_cols_tr)
                        cross_src_cols[loc_pos] = k
                        cross_cols_tr.append(col_tr * xk_tr)
                        cross_cols_va.append(col_va * Xva[:, k])
                        if Xte is not None:
                            cross_cols_te.append(Xte[:, j] * Xte[:, k])
                        cross_names.append(f"{names[j]}*{names[k]}")
                    if cross_cols_tr:
                        Xtr_ns = np.column_stack([Xtr[:, other_idx]] + cross_cols_tr)
                        Xva_ns = np.column_stack([Xva[:, other_idx]] + cross_cols_va)
                        Xte_ns = None if Xte is None else np.column_stack([Xte[:, other_idx]] + cross_cols_te)
                        ns_units = None if other_units is None else other_units + [None] * len(cross_names)
                        _eval_and_record(
                            expr_nm, ytr_j, yva_j, yte_j,
                            Xtr_ns, Xva_ns, Xte_ns,
                            other_names + cross_names, ns_units,
                            interaction_order=1,
                            rich_primitives=False,
                            seed_off=j * 13 + c_idx + 503,
                            cross_src_cols=cross_src_cols,
                        )
            if best_for_j is not None:
                found_with_fn.append(best_for_j)

        found_with_fn.sort(
            key=lambda pair: (pair[0].val_confirm_r2 - 0.005 * pair[0].n_rules - (0.002 if pair[0].target_expr != names[pair[0].target_col] else 0.0)),
            reverse=True,
        )
        if not deduplicate_jacobian or len(found_with_fn) <= 1:
            return [inv for inv, _ in found_with_fn[:top_k]]

        # Jacobian-rank algebraic independence filter (Implicit Function Theorem):
        # Compute normalized finite-difference gradients grad_x F_m(x_s) at S untouched X_val
        # points and drop any invariant whose gradient lies in the span of already-kept invariants!
        n_probe = min(24, len(Xva))
        probe_idx = np.linspace(0, len(Xva) - 1, n_probe, dtype=np.int64)
        X_probe = Xva[probe_idx]
        col_scales = np.maximum(np.std(Xtr, axis=0), 1e-6)
        eps = 1e-4

        def _grad_matrix(res_fn) -> np.ndarray:
            # Returns (n_probe, d) normalized gradient vectors
            G = np.zeros((n_probe, d), dtype=np.float64)
            for col_a in range(d):
                step = eps * col_scales[col_a]
                Xp = X_probe.copy(); Xp[:, col_a] += step
                Xm = X_probe.copy(); Xm[:, col_a] -= step
                G[:, col_a] = (res_fn(Xp) - res_fn(Xm)) / (2.0 * step)
            # Standardize gradient coordinates by column scale for unit-invariance
            G = G * col_scales[None, :]
            norms = np.linalg.norm(G, axis=1, keepdims=True)
            norms = np.where(norms < 1e-10, 1.0, norms)
            return G / norms

        kept: List[DiscoveredInvariant] = []
        kept_grads: List[np.ndarray] = []  # each (n_probe, d)
        for inv, rfn in found_with_fn:
            G_new = _grad_matrix(rfn)
            if not kept_grads:
                kept.append(inv)
                kept_grads.append(G_new)
            else:
                # Pointwise orthogonal residual against span of accepted gradients at each x_s
                orth_res = np.empty(n_probe, dtype=np.float64)
                for s_i in range(n_probe):
                    B_mat = np.column_stack([Gk[s_i] for Gk in kept_grads])  # (d, k)
                    Q_mat, _ = np.linalg.qr(B_mat, mode="reduced")
                    g_vec = G_new[s_i]
                    proj = Q_mat @ (Q_mat.T @ g_vec)
                    orth_res[s_i] = float(np.linalg.norm(g_vec - proj))
                if float(np.median(orth_res)) >= float(jacobian_indep_tol):
                    kept.append(inv)
                    kept_grads.append(G_new)
            if len(kept) >= top_k:
                break
        return kept

    def estimate_algebraic_dimension(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        *,
        X_test: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        feature_units: Optional[Sequence[Optional[str]]] = None,
        jacobian_indep_tol: float = 0.15,
    ) -> Dict[str, Any]:
        """Discover all algebraically independent constraints `k` and report exact manifold
        dimension `algebraic_dim = ambient_dim - k` via Jacobian-rank deduplication."""
        Xtr = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        d = int(Xtr.shape[1])
        invs = self.discover(
            X_train, X_val, X_test=X_test,
            feature_names=feature_names, feature_units=feature_units,
            top_k=d, deduplicate_jacobian=True, jacobian_indep_tol=jacobian_indep_tol,
        )
        k_indep = len(invs)
        return {
            "ambient_dim": d,
            "n_independent_invariants": k_indep,
            "algebraic_dim": max(0, d - k_indep),
            "equations": [iv.equation_str for iv in invs],
            "invariants": invs,
        }


__all__ = [
    "DiscoveredInvariant",
    "ImplicitInvariantDiscoverer",
]
