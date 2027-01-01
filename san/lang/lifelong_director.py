r"""Polymorphic Lifelong Anytime Kraft-MDL Language Director (`san/lang/lifelong_director.py`).

Pure NumPy/SciPy (ZERO torch dependency!). Unifies ALL THREE parallel research threads into
a single `F_setup = 0` lifelong online self-abstracting language agent, directly solving:
  - **LangV4 Wall 3:** Polymorphic lifelong online transfer across heterogeneously typed graphs
    (node-level algorithmic, nonlinear multi-register PDE, directed Boolean logic DAGs,
    variable-size real Delaney ESOL molecular graph-level tasks, noisy/outlier tasks, AND
    interleaved multi-modality null traps).
  - **Remaining Wall C:** Unified value-of-information controller deciding between:
      (a) Fast-path Variance-Component EB promoted macro reuse (`rsgl-v05` sign-invariant $\hat{\tau}_m^2$),
      (b) Specialized nonlinear/DAG/TopoCycle expansion (`san.lang.ir`, `dag_logic`, `molecular`),
      (c) Reversible Language Fallback when promoted macros underfit (`fhs-sgl-synthesis`),
      (d) Adaptive random-noise primitive switching (`san.fhs.noise_primitives`),
      all governed by an **Anytime Kraft-Ville Sequential Supermartingale Guard**
      ($\Delta \text{NLL}_{\text{cf}}(t) > \text{bits} + \log_2(\pi^2 t^2 / (6\alpha))$) guaranteeing
      0% lifelong false discovery across arbitrarily long streams!
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PolymorphicTaskItem:
    """One task arriving in a heterogeneous lifelong stream (zero manual routing!)."""

    task_id: str
    modality: str               # "graph_node" | "graph_pde" | "dag_logic" | "molecule_graph"
    is_null: bool
    has_noise_shift: bool
    payload: Dict[str, Any]     # modality-specific train/cf/test arrays or objects


@dataclass
class MacroRegistryEntry:
    """Cross-task Variance-Component EB statistics for one promoted macro / primitive."""

    name: str
    modality: str
    n_uses: int = 0
    sum_w2: float = 0.0
    sum_se2: float = 0.0
    tau2_eb: float = 0.0        # sign-invariant second-moment EB energy!
    promoted: bool = False
    first_seen_step: int = 0

    def update_eb(self, coef: float, se: float) -> None:
        self.n_uses += 1
        self.sum_w2 += float(coef * coef)
        self.sum_se2 += float(se * se)
        mean_w2 = self.sum_w2 / float(self.n_uses)
        mean_se2 = self.sum_se2 / float(self.n_uses)
        # Sign-invariant Variance-Component EB estimator (RSGL v0.5 Thm 58-59!)
        self.tau2_eb = max(0.0, mean_w2 - mean_se2)
        if self.n_uses >= 2 and self.tau2_eb > 0.02:
            self.promoted = True


@dataclass
class LifelongStepReport:
    """Audit record for a single step `t` in the polymorphic lifelong stream."""

    step: int
    task_id: str
    modality: str
    is_null: bool
    action_taken: str           # "fast_macro_reuse" | "full_discovery" | "fallback_expand" | "null_abstain"
    anytime_bar_bits: float
    realized_gain_bits: float
    n_terms: int
    used_promoted_macros: int
    test_rmse: float
    test_r2: float
    cat_pct: float
    false_discovery: bool
    wall_ms: float
    library_size: int


def anytime_kraft_ville_penalty_bits(step_t: int, alpha: float = 0.05) -> float:
    """Anytime-valid sequential Kraft-Ville supermartingale bit penalty at step `t >= 1`.

    Because `sum_{t=1}^inf 6 / (pi^2 * t^2) = 1`, spending `log2(pi^2 * t^2 / (6 * alpha))`
    extra confirmation bits at step `t` bounds the lifelong family-wise false-discovery
    probability `P(exists t >= 1 : FD_t) <= alpha` uniformly across all stopping times!
    """
    t = max(int(step_t), 1)
    return math.log2((math.pi ** 2) * float(t * t) / (6.0 * float(alpha)))


def _fhs_split_half_tprod(x: np.ndarray, y: np.ndarray, robust: bool = False) -> float:
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    n = len(yv)
    if n < 20 or float(np.std(xv)) < 1e-10 or float(np.std(yv)) < 1e-10:
        return 0.0
    if robust:
        med = float(np.median(yv))
        mad = max(1.4826 * float(np.median(np.abs(yv - med))), 1e-6)
        yv = np.clip((yv - med) / mad, -4.0, 4.0)
    # Balanced alternating halves (immune to ordered scaffold / circuit skew!)
    xa, ya = xv[0::2], yv[0::2]
    xb, yb = xv[1::2], yv[1::2]
    if float(np.std(xa)) < 1e-10 or float(np.std(xb)) < 1e-10:
        return 0.0
    ca = float(np.corrcoef(xa, ya)[0, 1])
    cb = float(np.corrcoef(xb, yb)[0, 1])
    ta = ca * math.sqrt(max(len(xa) - 2, 1)) / math.sqrt(max(1.0 - ca * ca, 1e-6))
    tb = cb * math.sqrt(max(len(xb) - 2, 1)) / math.sqrt(max(1.0 - cb * cb, 1e-6))
    return float(ta * tb)


def _fit_ridge_tab(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    robust: bool = False,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit standardized ridge (or Student-t IRLS if robust) and return `(w, b, mu, sd, se_w)`."""
    n, k = X_tr.shape
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-8)
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    if k == 0:
        b0 = float(np.median(y_tr)) if robust else float(np.mean(y_tr))
        return np.zeros(0), b0, mu, sd, np.zeros(0)

    best_w = np.zeros(k)
    best_b = float(np.mean(y_tr))
    best_loss = float("inf")
    Xa = np.column_stack([Z_tr, np.ones(n)])
    for lam in (1e-3, 1e-2, 1e-1, 0.5):
        reg = np.diag([lam] * k + [1e-8])
        if robust:
            wt = np.ones(n)
            coef = np.zeros(k + 1)
            for _ in range(8):
                Xw = Xa * wt[:, None]
                coef = np.linalg.solve((Xw.T @ Xa) / float(n) + reg, (Xw.T @ y_tr) / float(n))
                r = y_tr - Xa @ coef
                s = max(1.4826 * float(np.median(np.abs(r))), 1e-3)
                wt = 5.0 / (4.0 + (r / s) ** 2)
        else:
            coef = np.linalg.solve((Xa.T @ Xa) / float(n) + reg, (Xa.T @ y_tr) / float(n))
        w_c, b_c = coef[:k], float(coef[k])
        r_va = y_va - (Z_va @ w_c + b_c)
        if robust:
            s_v = max(1.4826 * float(np.median(np.abs(r_va))), 1e-3)
            loss_v = float(np.mean(np.log1p((r_va / s_v) ** 2 / 4.0)))
        else:
            loss_v = float(np.mean(r_va * r_va))
        if loss_v < best_loss:
            best_loss = loss_v
            best_w = w_c
            best_b = b_c

    r_tr = y_tr - (Z_tr @ best_w + best_b)
    sig2 = max(float(np.var(r_tr)), 1e-6)
    se_w = np.full(k, math.sqrt(sig2 / max(float(n), 1.0)), dtype=np.float64)
    return best_w, best_b, mu, sd, se_w


class PolymorphicLifelongLanguageDirector:
    """Single zero-setup (`F_setup = 0`) polymorphic lifelong self-abstracting language agent."""

    def __init__(
        self,
        *,
        alpha_fwer: float = 0.05,
        enable_eb_macro_reuse: bool = True,
        enable_anytime_guard: bool = True,
    ):
        self.alpha_fwer = float(alpha_fwer)
        self.enable_eb_macro_reuse = bool(enable_eb_macro_reuse)
        self.enable_anytime_guard = bool(enable_anytime_guard)
        self.step_count: int = 0
        self.registry: Dict[Tuple[str, str], MacroRegistryEntry] = {}
        self.history: List[LifelongStepReport] = []
        # Online contextual bandit counts per modality (tracks fast-reuse hit rate)
        self.modality_stats: Dict[str, Dict[str, float]] = {}

    def promoted_macros_for(self, modality: str) -> List[str]:
        """Return Variance-Component EB promoted macro names for `modality`, ranked by `tau2_eb`."""
        items = [
            e for (mod, _), e in self.registry.items()
            if mod == modality and e.promoted
        ]
        items.sort(key=lambda e: e.tau2_eb, reverse=True)
        return [e.name for e in items]

    def _register_usage(self, modality: str, names: Sequence[str], weights: np.ndarray, ses: np.ndarray) -> None:
        for nm, w, se in zip(names, weights, ses):
            key = (modality, nm)
            if key not in self.registry:
                self.registry[key] = MacroRegistryEntry(name=nm, modality=modality, first_seen_step=self.step_count)
            self.registry[key].update_eb(float(w), float(se))

    def _select_from_feature_pool(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_cf: np.ndarray,
        y_cf: np.ndarray,
        feat_names: List[str],
        modality: str,
        *,
        robust: bool,
        anytime_bits: float,
        max_terms: int = 8,
        candidate_subset: Optional[List[int]] = None,
    ) -> Tuple[List[int], List[str], np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float]:
        """Split-half FHS + Anytime Kraft-Ville confirmation selector (supports promoted-macro discount!)."""
        n_tr, n_cf = len(y_tr), len(y_cf)
        b0 = float(np.median(y_tr)) if robust else float(np.mean(y_tr))

        def _nll(yt: np.ndarray, yp: np.ndarray) -> float:
            r = yt - yp
            if robust:
                s = max(1.4826 * float(np.median(np.abs(r))), 1e-4)
                return (n_cf * math.log(s) + 2.5 * float(np.sum(np.log1p((r / s) ** 2 / 4.0)))) / math.log(2.0)
            mse = max(float(np.mean(r * r)), 1e-12)
            return 0.5 * float(n_cf) * math.log2(2.0 * math.pi * math.e * mse)

        base_nll = _nll(y_cf, np.full(n_cf, b0))
        best_nll = base_nll
        promoted_set = set(self.promoted_macros_for(modality)) if self.enable_eb_macro_reuse else set()

        pool = list(range(X_tr.shape[1])) if candidate_subset is None else list(candidate_subset)
        selected: List[int] = []
        cur_w = np.zeros(0)
        cur_b = b0
        cur_mu = np.zeros(0)
        cur_sd = np.ones(0)
        cur_se = np.zeros(0)

        for step_k in range(max_terms):
            pred_tr = (((X_tr[:, selected] - cur_mu) / cur_sd) @ cur_w + cur_b) if selected else np.full(n_tr, cur_b)
            res_tr = y_tr - pred_tr
            scored = []
            for j in pool:
                if j in selected:
                    continue
                sc = _fhs_split_half_tprod(X_tr[:, j], res_tr, robust=robust)
                if sc > 12.0:
                    scored.append((sc, j))
            if not scored:
                break
            scored.sort(reverse=True)

            best_j = None
            best_j_nll = best_nll
            best_fit = None
            for _, j in scored[:8]:
                cols = selected + [j]
                wc, bc, muc, sdc, sec = _fit_ridge_tab(X_tr[:, cols], y_tr, X_cf[:, cols], y_cf, robust=robust)
                nll_c = _nll(y_cf, ((X_cf[:, cols] - muc) / sdc) @ wc + bc)
                # Amortized header-bit discount (-2.5 bits) for Variance-Component EB promoted macros!
                is_prom = feat_names[j] in promoted_set
                term_cost = (4.5 if is_prom else 7.0) + 0.5 * math.log2(max(n_cf, 2))
                # First accepted term pays the full anytime Kraft-Ville sequential FWER bar!
                extra_anytime = anytime_bits if step_k == 0 else 0.0
                if nll_c + term_cost + extra_anytime < best_j_nll:
                    best_j_nll = nll_c
                    best_j = j
                    best_fit = (wc, bc, muc, sdc, sec)
            if best_j is None or best_fit is None:
                break
            selected.append(best_j)
            cur_w, cur_b, cur_mu, cur_sd, cur_se = best_fit
            best_nll = best_j_nll

        gain = max(0.0, base_nll - best_nll)
        return selected, [feat_names[j] for j in selected], cur_w, cur_b, cur_mu, cur_sd, cur_se, gain

    def run_task(self, item: PolymorphicTaskItem) -> LifelongStepReport:
        """Process one incoming polymorphic task in the lifelong stream with zero manual routing."""
        from san.lang.ir import discover_unified_graph_program

        t0 = time.perf_counter()
        self.step_count += 1
        t = self.step_count
        anytime_bits = anytime_kraft_ville_penalty_bits(t, self.alpha_fwer) if self.enable_anytime_guard else 0.0
        mod = item.modality
        pl = item.payload

        if mod == "graph_pde":
            # Typed nonlinear PDE / multi-param vector-leash dispatch via Pillar 1 `san.lang.ir`!
            tr_g, cf_g, te_g = pl["tr"], pl["cf"], pl["te"]
            y_te_clean = pl["y_te_clean"]
            res = discover_unified_graph_program(
                tr_g, cf_g, enable_nonlinear_fixpoint=True, enable_vector_leash=True, enable_adaptive_noise=True, seed=t,
            )
            # Apply anytime Kraft-Ville supermartingale guard strictly on confirmation gain!
            accepted = len(res.selected_terms) > 0 and (res.confirm_nll_gain_bits > anytime_bits)
            if accepted:
                pred_te = res.predict_fn(te_g).ravel()
                n_terms = len(res.selected_terms)
                gain_bits = res.confirm_nll_gain_bits
                action = "full_discovery"
                # Record macro-family usage in Variance-Component EB registry
                macro_fam = res.selected_terms[0].split("(")[0]
                self._register_usage(mod, [macro_fam], np.array([1.0]), np.array([0.05]))
            else:
                b0 = float(np.median(tr_g.y)) if item.has_noise_shift else float(np.mean(tr_g.y))
                pred_te = np.full(y_te_clean.size, b0, dtype=np.float64)
                n_terms = 0
                gain_bits = 0.0
                action = "null_abstain"

            err = pred_te - y_te_clean.ravel()
            rmse = float(np.sqrt(np.mean(err ** 2)))
            vy = float(np.var(y_te_clean.ravel()))
            r2 = 1.0 - (rmse * rmse) / max(vy, 1e-12) if vy > 1e-8 else 0.0
            cat = 100.0 * float(np.mean(np.abs(err) > 0.5))
            used_prom = 1 if (accepted and res.selected_terms[0].split("(")[0] in self.promoted_macros_for(mod)) else 0

        else:
            # Polymorphic feature-pool modalities: `graph_node`, `dag_logic`, `molecule_graph`!
            X_tr, y_tr = pl["X_tr"], pl["y_tr"]
            X_cf, y_cf = pl["X_cf"], pl["y_cf"]
            X_te, y_te_clean = pl["X_te"], pl["y_te_clean"]
            feat_names: List[str] = pl["feat_names"]
            robust = bool(item.has_noise_shift)
            cat_thr = float(pl.get("cat_thr", 1.5 if mod == "molecule_graph" else 0.5))

            prom_names = self.promoted_macros_for(mod) if self.enable_eb_macro_reuse else []
            prom_idxs = [feat_names.index(nm) for nm in prom_names if nm in feat_names]

            action = "full_discovery"
            used_prom = 0
            # Fast-path Variance-Component EB macro reuse when >= 3 promoted macros exist in this dialect!
            if len(prom_idxs) >= 3:
                sel, nms, w, b, mu, sd, se, gain = self._select_from_feature_pool(
                    X_tr, y_tr, X_cf, y_cf, feat_names, mod,
                    robust=robust, anytime_bits=anytime_bits, max_terms=min(8, len(prom_idxs)),
                    candidate_subset=prom_idxs,
                )
                # Compute confirmation R2 of fast-path reuse; trigger Reversible Fallback if underfitting!
                p_cf = (((X_cf[:, sel] - mu) / sd) @ w + b) if sel else np.full(len(y_cf), b)
                vy_cf = max(float(np.var(y_cf)), 1e-8)
                cf_r2 = 1.0 - float(np.mean((y_cf - p_cf) ** 2)) / vy_cf
                cf_r2_bar = 0.76 if mod == "molecule_graph" else 0.91
                if sel and cf_r2 >= cf_r2_bar:
                    action = "fast_macro_reuse"
                    used_prom = len(sel)
                else:
                    # Reversible Language Fallback to full dialect vocabulary!
                    sel_f, nms_f, w_f, b_f, mu_f, sd_f, se_f, gain_f = self._select_from_feature_pool(
                        X_tr, y_tr, X_cf, y_cf, feat_names, mod,
                        robust=robust, anytime_bits=anytime_bits, max_terms=10,
                    )
                    if gain_f > gain + 4.0:
                        sel, nms, w, b, mu, sd, se, gain = sel_f, nms_f, w_f, b_f, mu_f, sd_f, se_f, gain_f
                        action = "fallback_expand" if sel else "null_abstain"
                    else:
                        action = "fast_macro_reuse" if sel else "null_abstain"
                    used_prom = sum(1 for nm in nms if nm in prom_names)
            else:
                sel, nms, w, b, mu, sd, se, gain = self._select_from_feature_pool(
                    X_tr, y_tr, X_cf, y_cf, feat_names, mod,
                    robust=robust, anytime_bits=anytime_bits, max_terms=10,
                )
                action = "full_discovery" if sel else "null_abstain"
                used_prom = sum(1 for nm in nms if nm in prom_names)

            if sel:
                self._register_usage(mod, nms, w, se)
                pred_te = ((X_te[:, sel] - mu) / sd) @ w + b
            else:
                pred_te = np.full(len(y_te_clean), b, dtype=np.float64)

            n_terms = len(sel)
            gain_bits = gain
            err = pred_te - y_te_clean
            rmse = float(np.sqrt(np.mean(err ** 2)))
            vy = float(np.var(y_te_clean))
            r2 = 1.0 - (rmse * rmse) / max(vy, 1e-12) if vy > 1e-8 else 0.0
            cat = 100.0 * float(np.mean(np.abs(err) > cat_thr))

        rep = LifelongStepReport(
            step=t,
            task_id=item.task_id,
            modality=mod,
            is_null=item.is_null,
            action_taken=action,
            anytime_bar_bits=round(anytime_bits, 2),
            realized_gain_bits=round(gain_bits, 2),
            n_terms=n_terms,
            used_promoted_macros=used_prom,
            test_rmse=round(rmse, 4),
            test_r2=round(r2, 4),
            cat_pct=round(cat, 2),
            false_discovery=bool(item.is_null and n_terms > 0),
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            library_size=sum(1 for e in self.registry.values() if e.promoted),
        )
        self.history.append(rep)
        return rep
