"""
san/recursive_universal/sklearn_adapter.py
==========================================
Scikit-learn & SRBench compatible adapter for SANA
(SANA Abstracts Networks Adaptively — RecursiveSCurHASA).

Exposes:
  - `SANARegressor`: sklearn-compatible estimator (`fit`, `predict`, `get_params`,
    `set_params`, `max_time`, `random_state`) with zero PyTorch dependency.
  - `get_expression(feature_names=None)`: returns an exact SymPy-compatible
    symbolic expression string in the original input coordinate frame.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .solver import RecursiveSCurHASA, SeamSpec, SolveReport

try:
    from sklearn.base import BaseEstimator, RegressorMixin
except ImportError:  # pragma: no cover - lightweight core env without sklearn

    class BaseEstimator:  # type: ignore[no-redef]
        def get_params(self, deep: bool = True) -> Dict[str, Any]:
            return {
                k: v
                for k, v in self.__dict__.items()
                if not k.startswith("_") and not k.endswith("_")
            }

        def set_params(self, **params: Any) -> "BaseEstimator":
            for k, v in params.items():
                setattr(self, k, v)
            return self

    class RegressorMixin:  # type: ignore[no-redef]
        def score(self, X: Any, y: Any) -> float:
            y_arr = np.asarray(y, dtype=np.float64).ravel()
            pred = self.predict(X)  # type: ignore[attr-defined]
            denom = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
            if denom <= 1e-12:
                return 0.0
            return float(1.0 - np.sum((y_arr - pred) ** 2) / denom)


def _extract_feature_names(X: Any, n_features: int) -> List[str]:
    cols = getattr(X, "columns", None)
    if cols is not None:
        return [str(c) for c in cols]
    return [f"x{i}" for i in range(n_features)]


class SANARegressor(RegressorMixin, BaseEstimator):
    """
    Scikit-learn & SRBench compatible Symbolic Regressor backed by SANA
    (`RecursiveSCurHASA`: H-ASA closure peeling + Kraft/Ville MDL seam gating
    + SC dual-basis kaleidoscope exploration + Braess pruning).
    """

    def __init__(
        self,
        max_depth: int = 4,
        max_seams_per_depth: int = 6,
        kraft_margin_bits: float = 6.0,
        depth_syntax_bits: float = 4.0,
        ridge_alpha: float = 1e-2,
        enable_l2_tail: bool = False,
        max_time: float = 3600.0,
        random_state: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.max_seams_per_depth = max_seams_per_depth
        self.kraft_margin_bits = kraft_margin_bits
        self.depth_syntax_bits = depth_syntax_bits
        self.ridge_alpha = ridge_alpha
        self.enable_l2_tail = enable_l2_tail
        self.max_time = max_time
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "SANARegressor":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        y_arr = np.asarray(y, dtype=np.float64).ravel()

        self.n_features_in_ = int(X_arr.shape[1])
        self.feature_names_in_ = np.asarray(
            _extract_feature_names(X, self.n_features_in_), dtype=object
        )

        seed = 42 if self.random_state is None else int(self.random_state)
        self.solver_ = RecursiveSCurHASA(
            max_depth=int(self.max_depth),
            max_seams_per_depth=int(self.max_seams_per_depth),
            kraft_margin_bits=float(self.kraft_margin_bits),
            depth_syntax_bits=float(self.depth_syntax_bits),
            ridge_alpha=float(self.ridge_alpha),
            enable_l2_tail=bool(self.enable_l2_tail),
            seed=seed,
        )
        self.report_: SolveReport = self.solver_.fit(
            X_arr, y_arr, universe_name="sana_srbench"
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        return self.solver_.predict(X_arr)

    def get_expression(self, feature_names: Optional[Sequence[str]] = None) -> str:
        """
        Export the exact fitted SANA model as a SymPy-compatible string
        in the original feature coordinates.
        """
        if not hasattr(self, "solver_") or self.solver_._beta is None:
            raise RuntimeError("SANARegressor must be fitted before calling get_expression().")

        names = (
            [str(n) for n in feature_names]
            if feature_names is not None
            else [str(n) for n in self.feature_names_in_]
        )
        beta = self.solver_._beta
        seams: List[SeamSpec] = self.solver_._accepted_seams
        chart = getattr(self.solver_, "_target_chart", "id")
        y_scale = float(getattr(self.solver_, "_y_scale", 1.0))
        if not seams:
            c0 = y_scale * float(self.solver_._inv_chart(np.array([float(beta[0])]), chart)[0])
            return f"{c0:.10g}"

        assert self.solver_._whiten_params is not None
        mu, sd, _, _ = self.solver_._whiten_params

        # Pool of symbolic strings: standardized raw inputs z_0..z_{d-1}, then accepted seams
        pool: List[str] = []
        for i, name in enumerate(names):
            m_i = float(mu[i])
            s_i = float(sd[i])
            pool.append(f"(({name} - ({m_i:.10g})) / ({s_i:.10g}))")

        seam_exprs: List[str] = []
        has_nonpoly = chart != "id"
        for sp in seams:
            if sp.kind == "linear":
                expr = pool[sp.cols[0]]
            elif sp.kind == "inv":
                has_nonpoly = True
                expr = f"(({float(sp.param):.10g}) / ({names[sp.cols[0]]}))"
            elif sp.kind == "log":
                has_nonpoly = True
                expr = f"log(({names[sp.cols[0]]}) / ({float(sp.param):.10g}))"
            elif sp.kind == "cos_raw":
                has_nonpoly = True
                expr = f"cos({names[sp.cols[0]]})"
            elif sp.kind == "sin_raw":
                has_nonpoly = True
                expr = f"sin({names[sp.cols[0]]})"
            elif sp.kind == "cos_prod":
                has_nonpoly = True
                expr = f"cos(({names[sp.cols[0]]}) * ({names[sp.cols[1]]}))"
            elif sp.kind == "sin_prod":
                has_nonpoly = True
                expr = f"sin(({names[sp.cols[0]]}) * ({names[sp.cols[1]]}))"
            elif sp.kind == "cos_diff":
                has_nonpoly = True
                expr = f"cos(({names[sp.cols[0]]}) - ({names[sp.cols[1]]}))"
            elif sp.kind == "sin_diff":
                has_nonpoly = True
                expr = f"sin(({names[sp.cols[0]]}) - ({names[sp.cols[1]]}))"
            elif sp.kind == "quad":
                expr = f"(({pool[sp.cols[0]]})**2 - ({float(sp.param):.10g}))"
            elif sp.kind == "quad_raw":
                s_i = float(sd[sp.cols[0]])
                expr = f"((({names[sp.cols[0]]}) / ({s_i:.10g}))**2 - ({float(sp.param):.10g}))"
            elif sp.kind == "sq_diff":
                s_ij = max(0.5 * (float(sd[sp.cols[0]]) + float(sd[sp.cols[1]])), 1e-300)
                expr = f"(((({names[sp.cols[0]]}) - ({names[sp.cols[1]]})) / ({s_ij:.10g}))**2 - ({float(sp.param):.10g}))"
            elif sp.kind in ("prod", "recursive_prod"):
                expr = f"(({pool[sp.cols[0]]}) * ({pool[sp.cols[1]]}))"
            elif sp.kind == "triple_prod":
                expr = f"(({pool[sp.cols[0]]}) * ({pool[sp.cols[1]]}) * ({pool[sp.cols[2]]}))"
            elif sp.kind == "sign":
                has_nonpoly = True
                expr = f"sign(({pool[sp.cols[0]]}) - ({float(sp.param):.10g}))"
            elif sp.kind == "sign_gate":
                has_nonpoly = True
                expr = f"(({pool[sp.cols[0]]}) * sign(({pool[sp.cols[1]]}) - ({float(sp.param):.10g})))"
            elif sp.kind == "dual_cos":
                has_nonpoly = True
                omega = 2.0 * math.pi * float(sp.param)
                expr = f"cos(({omega:.10g}) * ({pool[sp.cols[0]]}))"
            elif sp.kind == "dual_sin":
                has_nonpoly = True
                omega = 2.0 * math.pi * float(sp.param)
                expr = f"sin(({omega:.10g}) * ({pool[sp.cols[0]]}))"
            elif sp.kind == "topo_shell":
                has_nonpoly = True
                terms_sq = " + ".join(f"({pool[c]})**2" for c in sp.cols)
                expr = f"sqrt({terms_sq} + 1e-12)"
            else:
                raise ValueError(f"Unsupported seam kind for symbolic export: {sp.kind}")
            seam_exprs.append(expr)
            pool.append(expr)

        terms = [f"({float(beta[0]):.10g})"]
        for w, s_expr in zip(beta[1:], seam_exprs):
            w_f = float(w)
            if abs(w_f) < 1e-12:
                continue
            terms.append(f"({w_f:.10g}) * ({s_expr})")
        raw_expr = " + ".join(terms)
        if chart == "log":
            raw_expr = f"({y_scale:.10g}) * exp({raw_expr})"
        elif chart == "neg_log":
            raw_expr = f"(-({y_scale:.10g})) * exp({raw_expr})"
        elif chart == "logit":
            raw_expr = f"(1.0 / (1.0 + exp(-({raw_expr}))))"
        elif chart == "sq":
            raw_expr = f"({y_scale:.10g}) * sqrt({raw_expr})"
        elif chart == "inv":
            raw_expr = f"({y_scale:.10g}) / ({raw_expr})"
        elif chart == "inv_sq":
            raw_expr = f"({y_scale:.10g}) / sqrt({raw_expr})"
        elif abs(y_scale - 1.0) > 1e-12:
            raw_expr = f"({y_scale:.10g}) * ({raw_expr})"

        # Optionally expand pure polynomial expressions via SymPy for crisp human readability
        if not has_nonpoly:
            try:
                import sympy as sp_mod

                local_dict = {n: sp_mod.Symbol(n) for n in names}
                parsed = sp_mod.parse_expr(raw_expr, local_dict=local_dict)
                expanded = sp_mod.expand(parsed)
                return str(expanded)
            except Exception:
                return raw_expr
        return raw_expr
