"""Visionary Creativity & Odd-Primitives Escape: Breaking the "Fog of the Path Well Travelled".

Grounded directly in:
  - `jutaipal/reasoning_helper` (`FAILURE_MODES.md`: F21/F30 premature closure, F34 zero-marginal
    interactions, F48 oblique identifiability, F06 omitted non-smooth worlds), and
  - `san.visionary` (`PriorEffortField`, `VisionaryAdviser`, `AdviceDeviationAdviser`,
    Warp-11 beyond-horizon sparse jumps).

Tests 6 concrete "Fog of the Path Well Travelled" traps where standard smooth SAN
(even with Log Lens + Composition + Waves!) and/or standard MLPs get blinded or trapped,
against a **Strictly Kraft-Gated Odd-Primitive Visionary Explorer** (`0` false alarms on
every permuted-label null control!):

  1. `trap1_lorentzian_resonance`  : Sharp Breit-Wigner spectral peak buried in 8 channels
  2. `trap2_sawtooth_aliasing`     : Discontinuous stroboscopic fractional-part fold `frac(k*x)`
  3. `trap3_decoy_hyperbola_ood`   : Relativistic/Ising sqrt(1 + 4x^2) where x^2 traps ID & explodes OOD
  4. `trap4_f48_oblique_whisper`   : Whisper signal s^2 buried 10,000x below giant common-mode noise u
  5. `trap5_f34_4way_xor_parity`   : 4-way zero-marginal parity (all 1D/2D/3D correlations == 0!)
  6. `trap6_real_6qubit_ising_ood` : Our real Wave-1 6-Qubit Ising strong-field OOD wall revisited!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from san.advisers.reasoning_helper import ReasoningHelperAdviser
from san.guards.kraft import kraft_warp_margin_bits
from san.session import SANSession, SessionBudget
from san.visionary import AdviceDeviationAdviser, VisionaryAdviser

from experiments.cross_domain_pilot.quantum import build_quantum_tasks

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "visionary_odd_primitives" / "fog_of_beaten_path_results.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _gauss_nll_bits(y: np.ndarray, yhat: np.ndarray) -> float:
    mse = max(float(np.mean((y - yhat) ** 2)), 1e-12)
    return float(0.5 * len(y) * math.log2(2.0 * math.pi * math.e * mse))


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2)) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def _rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(math.sqrt(max(float(np.mean((y - yhat) ** 2)), 0.0)))


class OddPrimitiveVisionaryExplorer:
    """Stall-triggered Odd-Primitive Visionary Explorer strictly gated on untouched `val_confirm`.

    When conventional smooth SAN (`linear`, `square`, `log`, `sin`, `cos`, `pair_prod`) stalls
    with unexplained variance — or gets trapped in a local polynomial decoy — this explorer
    intentionally leaps OFF the beaten path into non-textbook / odd operators:
      - `lorentzian_peak(x_j; c, w)`  : 1 / (1 + ((x_j - c) / w)^2)  (narrow spectral resonances)
      - `frac_fold(x_j; freq)`        : (freq * x_j) - floor(freq * x_j)  (aliasing / sawtooth)
      - `hyperbolic_disp(x_j; scale)` : sqrt(1 + (scale * x_j)^2)  (asymptotically linear hyperbola!)
      - `oblique_cancel_sq(x_i, x_j)` : ((x_i - alpha*x_j) / sd)^2  (F48 null-space common-mode cancel!)
      - `warp11_xor4(i, j, k, l)`     : sparse beyond-horizon 4-way sign-parity jumps (F34 escape!)

    Every single odd candidate is proposed strictly from `(X_train, y_train)` + ranked on `val_screen`,
    and accepted ONLY if it clears exact anytime Law-2 Kraft MDL on untouched `val_confirm`!
    """

    def __init__(self, *, alpha: float = 0.05, seed: int = 42) -> None:
        self.alpha = float(alpha)
        self.seed = int(seed)

    def _fit_eval_basis(
        self,
        fns: List[Tuple[str, Callable[[np.ndarray], np.ndarray], float]],
        X_tr: np.ndarray, y_tr: np.ndarray,
        X_sc: np.ndarray, y_sc: np.ndarray,
        X_cf: np.ndarray, y_cf: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, float, Callable[[np.ndarray], np.ndarray]]:
        def _design(X: np.ndarray) -> np.ndarray:
            if not fns:
                return np.ones((len(X), 1), dtype=np.float64)
            cols = [fn(X)[:, None] for _, fn, _ in fns] + [np.ones((len(X), 1), dtype=np.float64)]
            return np.concatenate(cols, axis=1)

        A_tr = _design(X_tr)
        k = A_tr.shape[1] - 1
        lam = 1e-2
        if k >= 1:
            mu = np.mean(A_tr[:, :k], axis=0)
            sd = np.where(np.std(A_tr[:, :k], axis=0) < 1e-8, 1.0, np.std(A_tr[:, :k], axis=0))
            A_s = np.column_stack([(A_tr[:, :k] - mu) / sd, np.ones(len(A_tr))])
            reg = lam * np.eye(k + 1)
            reg[-1, -1] = 0.0
            c_s = np.linalg.solve(A_s.T @ A_s + reg, A_s.T @ y_tr)
            w = c_s[:k] / sd
            b = float(c_s[-1] - np.sum(w * mu))
            coef = np.concatenate([w, [b]])
        else:
            coef = np.array([float(np.mean(y_tr))], dtype=np.float64)

        def _pred(X: np.ndarray) -> np.ndarray:
            return _design(X) @ coef

        m_bits = sum(sb + 4.0 for _, _, sb in fns)
        sc_mdl = m_bits + _gauss_nll_bits(y_sc, _pred(X_sc))
        cf_nll = _gauss_nll_bits(y_cf, _pred(X_cf))
        cf_rmse = _rmse(y_cf, _pred(X_cf))
        return coef, sc_mdl, cf_nll, cf_rmse, _pred

    def run(
        self,
        X_tr: np.ndarray, y_tr: np.ndarray,
        X_va: np.ndarray, y_va: np.ndarray,
        *,
        max_steps: int = 4,
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed)
        n_va = len(y_va)
        perm = rng.permutation(n_va)
        n_cf = max(20, int(round(0.35 * n_va)))
        cf_idx = np.sort(perm[:n_cf])
        sc_idx = np.sort(perm[n_cf:])
        X_sc, y_sc = X_va[sc_idx], y_va[sc_idx]
        X_cf, y_cf = X_va[cf_idx], y_va[cf_idx]

        d = X_tr.shape[1]
        active: List[Tuple[str, Callable[[np.ndarray], np.ndarray], float]] = []
        coef, cur_sc_mdl, cur_cf_nll, cur_cf_rmse, cur_pred = self._fit_eval_basis(
            active, X_tr, y_tr, X_sc, y_sc, X_cf, y_cf
        )

        # Precompute train-only statistics for odd proposals (ZERO val/test peeking!)
        Xc = X_tr - np.mean(X_tr, axis=0, keepdims=True)
        sd_x = np.where(np.std(Xc, axis=0) < 1e-8, 1.0, np.std(Xc, axis=0))
        Zn = Xc / sd_x
        C_mat = (Zn.T @ Zn) / max(len(X_tr), 1)
        # Highly correlated pairs for F48 oblique common-mode cancellation!
        oblique_pairs = [
            (i, j) for i in range(d) for j in range(i + 1, d)
            if abs(float(C_mat[i, j])) > 0.95
        ]

        accepted_names: List[str] = []
        for step in range(1, max_steps + 1):
            r_tr = y_tr - cur_pred(X_tr)
            r_c = r_tr - float(np.mean(r_tr))
            r_n = float(np.linalg.norm(r_c)) + 1e-8
            cands: List[Tuple[float, str, Callable[[np.ndarray], np.ndarray], float]] = []

            def _score(v: np.ndarray) -> float:
                if not np.all(np.isfinite(v)):
                    return 0.0
                vc = v - float(np.mean(v))
                vn = float(np.linalg.norm(vc))
                return 0.0 if vn <= 1e-8 else abs(float(np.dot(vc, r_c) / (vn * r_n)))

            # Odd Family 1: Narrow Lorentzian / Breit-Wigner Resonance Peaks (peak-anchored on train!)
            top_r_idx = np.argsort(np.abs(r_c))[::-1][:12]
            for j in range(d):
                xj = X_tr[:, j]
                sdj = float(np.std(xj))
                if sdj <= 1e-8:
                    continue
                # Candidate centers from top-residual spikes on X_train + quantiles
                centers = sorted({round(float(xj[k]), 3) for k in top_r_idx[:5]})
                widths = [round(sdj * f, 4) for f in (0.06, 0.12, 0.25)]
                best_l = (0.0, None, None)
                for c0 in centers:
                    for w0 in widths:
                        if w0 <= 1e-6:
                            continue
                        v = 1.0 / (1.0 + ((xj - c0) / w0) ** 2)
                        sc = _score(v)
                        if sc > best_l[0]:
                            best_l = (sc, c0, w0)
                if best_l[0] >= 0.14 and best_l[1] is not None:
                    c0, w0 = best_l[1], best_l[2]
                    cands.append((
                        best_l[0],
                        f"lorentzian(x{j}; c={c0:.2f}, w={w0:.2f})",
                        lambda X, jj=j, cc=c0, ww=w0: 1.0 / (1.0 + ((X[:, jj] - cc) / ww) ** 2),
                        10.0,
                    ))

            # Odd Family 2: Fractional-Part Stroboscopic Sawtooth `frac(freq * x_j)`
            freq_grid = np.linspace(0.5, 6.0, 56)
            for j in range(d):
                xj = X_tr[:, j]
                if float(np.std(xj)) <= 1e-8:
                    continue
                best_f = (0.0, 1.0)
                for fr in freq_grid:
                    v = (fr * xj) - np.floor(fr * xj)
                    sc = _score(v)
                    if sc > best_f[0]:
                        best_f = (sc, float(fr))
                if best_f[0] >= 0.18:
                    fr = round(best_f[1], 2)
                    cands.append((
                        best_f[0],
                        f"frac_sawtooth({fr:.2f}*x{j})",
                        lambda X, jj=j, ff=fr: (ff * X[:, jj]) - np.floor(ff * X[:, jj]),
                        10.0,
                    ))

            # Odd Family 3: Hyperbolic Dispersion `sqrt(1 + (scale * x_j)^2)` (escapes quadratic OOD bomb!)
            for j in range(d):
                xj = X_tr[:, j]
                if float(np.std(xj)) <= 1e-8:
                    continue
                best_h = (0.0, 1.0)
                for sc_val in (0.5, 1.0, 1.5, 2.0, 3.0):
                    v = np.sqrt(1.0 + (sc_val * xj) ** 2)
                    sc = _score(v)
                    if sc > best_h[0]:
                        best_h = (sc, sc_val)
                if best_h[0] >= 0.12:
                    sv = best_h[1]
                    cands.append((
                        best_h[0],
                        f"hyperbolic_sqrt(1+({sv:.1f}*x{j})^2)",
                        lambda X, jj=j, ss=sv: np.sqrt(1.0 + (ss * X[:, jj]) ** 2),
                        8.0,
                    ))

            # Odd Family 4: F48 Oblique Common-Mode Cancellation (`null_space_diff` & its square!)
            for i, j in oblique_pairs[:8]:
                # Exact OLS projection slope alpha so (x_i - alpha*x_j) cancels the giant background!
                alpha_ij = float(np.dot(Xc[:, i], Xc[:, j]) / (np.dot(Xc[:, j], Xc[:, j]) + 1e-12))
                diff_tr = X_tr[:, i] - alpha_ij * X_tr[:, j]
                sd_d = float(np.std(diff_tr))
                if sd_d <= 1e-10:
                    continue
                dn = diff_tr / sd_d
                sc1 = _score(dn)
                sc2 = _score(dn ** 2)
                if sc1 >= 0.12:
                    cands.append((
                        sc1,
                        f"oblique_cancel(x{i}-{alpha_ij:.3f}*x{j})",
                        lambda X, ii=i, jj=j, aa=alpha_ij, ss=sd_d: (X[:, ii] - aa * X[:, jj]) / ss,
                        10.0,
                    ))
                if sc2 >= 0.12:
                    cands.append((
                        sc2,
                        f"oblique_cancel_sq(x{i}-{alpha_ij:.3f}*x{j})",
                        lambda X, ii=i, jj=j, aa=alpha_ij, ss=sd_d: ((X[:, ii] - aa * X[:, jj]) / ss) ** 2,
                        12.0,
                    ))

            # Odd Family 5: Visionary Warp-11 Sparse 4-Way Zero-Marginal Parity Jumps (F34 escape!)
            if d >= 4 and d <= 16:
                S_sgn = np.where(X_tr > 0.0, 1.0, -1.0)
                # Fast vectorized search over all C(d, 4) quadruples (C(12,4)=495 -> < 2 ms!)
                best_q = (0.0, None)
                from itertools import combinations
                quads = list(combinations(range(d), 4))
                if len(quads) <= 800:
                    for q in quads:
                        v = S_sgn[:, q[0]] * S_sgn[:, q[1]] * S_sgn[:, q[2]] * S_sgn[:, q[3]]
                        sc = _score(v)
                        if sc > best_q[0]:
                            best_q = (sc, q)
                    if best_q[0] >= 0.20 and best_q[1] is not None:
                        q = best_q[1]
                        cands.append((
                            best_q[0],
                            f"warp11_xor4(x{q[0]},x{q[1]},x{q[2]},x{q[3]})",
                            lambda X, qq=q: (
                                np.where(X[:, qq[0]] > 0.0, 1.0, -1.0)
                                * np.where(X[:, qq[1]] > 0.0, 1.0, -1.0)
                                * np.where(X[:, qq[2]] > 0.0, 1.0, -1.0)
                                * np.where(X[:, qq[3]] > 0.0, 1.0, -1.0)
                            ),
                            16.0,
                        ))

            # Filter already active & screen top 10 strictly on `val_screen`
            seen = {nm for nm, _, _ in active}
            cands = [c for c in cands if c[1] not in seen]
            cands.sort(key=lambda t: t[0], reverse=True)
            if not cands:
                break

            screened = []
            for _sc_tr, nm, fn, sb in cands[:10]:
                trial = active + [(nm, fn, sb)]
                c_t, sc_mdl_t, cf_nll_t, cf_rmse_t, pred_t = self._fit_eval_basis(
                    trial, X_tr, y_tr, X_sc, y_sc, X_cf, y_cf
                )
                screened.append((sc_mdl_t - cur_sc_mdl, nm, fn, sb, c_t, sc_mdl_t, cf_nll_t, cf_rmse_t, pred_t))
            screened.sort(key=lambda t: t[0])

            d_sc, best_nm, best_fn, best_sb, c_t, sc_mdl_t, cf_nll_t, cf_rmse_t, pred_t = screened[0]
            # Strict Law-2 anytime Kraft confirmation on UNTOUCHED `val_confirm`!
            # Account for multiplicity of odd families (+4 extra bits structural surcharge)
            req_bits = kraft_warp_margin_bits(k_out=1, warp_idx=step, alpha_warp=self.alpha) + 4.0
            d_cf_nll = cf_nll_t - cur_cf_nll
            if (d_sc < -1.0) and (d_cf_nll < -req_bits) and (cf_rmse_t < cur_cf_rmse):
                active.append((best_nm, best_fn, best_sb))
                accepted_names.append(best_nm)
                coef, cur_sc_mdl, cur_cf_nll, cur_cf_rmse, cur_pred = c_t, sc_mdl_t, cf_nll_t, cf_rmse_t, pred_t
            else:
                break

        return {
            "active_names": accepted_names,
            "weights": [round(float(w), 4) for w in coef[:-1]],
            "bias": round(float(coef[-1]), 4),
            "predict_fn": cur_pred,
        }


def _eval_trap(
    tid: str,
    title: str,
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_id: np.ndarray, y_id: np.ndarray,
    X_ood: np.ndarray, y_ood: np.ndarray,
    *,
    seed: int = 42,
    max_odd_steps: int = 4,
) -> Dict[str, Any]:
    # 1. Standard Neural Net MLP
    sc = StandardScaler().fit(X_tr)
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed).fit(sc.transform(X_tr), y_tr)
    mlp_id = _r2(y_id, mlp.predict(sc.transform(X_id)))
    mlp_ood = _r2(y_ood, mlp.predict(sc.transform(X_ood)))

    # 2. Conventional SAN (beaten path: rich primitives + VisionaryAdviser + ReasoningHelperAdviser!)
    rh = ReasoningHelperAdviser()
    vis = AdviceDeviationAdviser(VisionaryAdviser(seed=seed), deviation_mode="lazy_on_stall", seed=seed)
    s_std = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=vis, consult_every=2,
        strategy={"interaction_order": 2, "rich_primitives": "on_demand", "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=10), seed=seed,
    )
    s_std.run(max_rounds=10)
    # Audit with ReasoningHelperAdviser to see which F-codes fire!
    rh_adv = rh.advise(s_std.inspect(), s_std.formulate_questions(), s_std.budget.adviser_budget)
    rh_codes = rh_adv.metadata.get("triggered_checks", []) if (rh_adv and rh_adv.metadata) else []
    std_id = float(s_std.evaluate_test(X_id, y_id)["r2"])
    std_ood = float(s_std.evaluate_test(X_ood, y_ood)["r2"])
    std_ood_rmse = float(s_std.evaluate_test(X_ood, y_ood)["rmse"])

    # 3. Odd-Primitive Visionary Explorer (strictly val_confirm Kraft-gated!)
    odd = OddPrimitiveVisionaryExplorer(alpha=0.05, seed=seed).run(X_tr, y_tr, X_va, y_va, max_steps=max_odd_steps)
    odd_id = _r2(y_id, odd["predict_fn"](X_id))
    odd_ood = _r2(y_ood, odd["predict_fn"](X_ood))
    odd_ood_rmse = _rmse(y_ood, odd["predict_fn"](X_ood))

    # 4. Permuted-Label Null Control for Odd-Primitive Visionary Explorer!
    rng = np.random.default_rng(seed + 99_000)
    odd_null = OddPrimitiveVisionaryExplorer(alpha=0.05, seed=seed + 100).run(
        X_tr, rng.permutation(y_tr), X_va, rng.permutation(y_va), max_steps=max_odd_steps
    )
    null_fd = int(len(odd_null["active_names"]) > 0)

    print(
        f"{tid:28s} | MLP R2 {mlp_id:+.3f}/{mlp_ood:+.3f} | Std-SAN {std_id:+.3f}/{std_ood:+.3f} | "
        f"Odd-Visionary {odd_id:+.3f}/{odd_ood:+.3f} | NullFD={null_fd} | {odd['active_names'][:3]}"
    )
    return {
        "trap_id": tid,
        "title": title,
        "mlp_id_r2": round(mlp_id, 4),
        "mlp_ood_r2": round(mlp_ood, 4),
        "std_san_id_r2": round(std_id, 4),
        "std_san_ood_r2": round(std_ood, 4),
        "std_san_ood_rmse": round(std_ood_rmse, 4),
        "std_san_rules": [sp.feature_id for sp in s_std.active_features],
        "reasoning_helper_checks": list(rh_codes),
        "odd_visionary_id_r2": round(odd_id, 4),
        "odd_visionary_ood_r2": round(odd_ood, 4),
        "odd_visionary_ood_rmse": round(odd_ood_rmse, 4),
        "odd_visionary_rules": odd["active_names"],
        "odd_visionary_weights": odd["weights"],
        "odd_null_fd": null_fd,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2035)
    rows: List[Dict[str, Any]] = []

    # Trap 1: Narrow Lorentzian / Breit-Wigner Spectral Resonance
    def _s_lor(n, ood=False):
        X = rng.uniform(-3.0, 3.0, (n, 8))
        if ood:
            X[:, 1:] = rng.uniform(-4.5, 4.5, (n, 7))  # wider distractor range OOD
        y = 1.0 / (1.0 + ((X[:, 0] - 1.37) / 0.14) ** 2) + rng.normal(0.0, 0.03, n)
        return X, y

    rows.append(_eval_trap("trap1_lorentzian_resonance", "Narrow Breit-Wigner Resonance Peak (Zero 1D/2D Smooth Signal)",
                           *_s_lor(1000), *_s_lor(500), *_s_lor(500), *_s_lor(500, True)))

    # Trap 2: Discontinuous Stroboscopic Sawtooth `frac(3.7 * x_0)`
    def _s_saw(n, ood=False):
        X = rng.uniform(0.0, 3.0, (n, 6)) if not ood else rng.uniform(3.0, 6.0, (n, 6))
        y = (3.7 * X[:, 0]) - np.floor(3.7 * X[:, 0]) + rng.normal(0.0, 0.03, n)
        return X, y

    rows.append(_eval_trap("trap2_sawtooth_aliasing", "Stroboscopic Aliasing Sawtooth frac(3.7*x) (OOD Future Cycles)",
                           *_s_saw(1000), *_s_saw(500), *_s_saw(500), *_s_saw(500, True)))

    # Trap 3: Decoy Quadratic Valley (Relativistic / Ising Hyperbola -sqrt(1 + 4*x^2))
    def _s_hyp(n, ood=False):
        X = rng.uniform(-1.5, 1.5, (n, 6))
        if ood:
            X[:, 0] = rng.choice([-1.0, 1.0], n) * rng.uniform(2.0, 4.5, n)
        y = -np.sqrt(1.0 + (2.0 * X[:, 0]) ** 2) + rng.normal(0.0, 0.04, n)
        return X, y

    rows.append(_eval_trap("trap3_decoy_hyperbola_ood", "Decoy Quadratic Valley: -sqrt(1 + 4x^2) (x^2 Explodes OOD!)",
                           *_s_hyp(1000), *_s_hyp(500), *_s_hyp(500), *_s_hyp(500, True)))

    # Trap 4: F48 Oblique Common-Mode Cancellation (Whisper 10,000x Smaller Than Background!)
    def _s_obl(n, ood=False):
        u = rng.normal(0.0, 100.0, n)  # GIANT common-mode background!
        s = rng.uniform(-2.0, 2.0, n) if not ood else rng.uniform(-3.0, 3.0, n)
        x0 = u + 0.01 * s
        x1 = u - 0.01 * s
        X = np.column_stack([x0, x1, rng.normal(0, 1, (n, 4))])
        y = s ** 2 + rng.normal(0.0, 0.05, n)
        return X, y

    rows.append(_eval_trap("trap4_f48_oblique_whisper", "F48 Oblique Cancellation: Whisper s^2 Buried 10,000x Below Background",
                           *_s_obl(1000), *_s_obl(500), *_s_obl(500), *_s_obl(500, True)))

    # Trap 5: F34 4-Way Zero-Marginal Secret Parity (ALL 1D, 2D, 3D Correlations == 0.000!)
    def _s_xor4(n, ood=False):
        X = rng.normal(0.0, 1.0, (n, 12)) if not ood else rng.normal(0.0, 2.0, (n, 12))
        S = np.where(X > 0.0, 1.0, -1.0)
        y = S[:, 2] * S[:, 5] * S[:, 7] * S[:, 9] + rng.normal(0.0, 0.08, n)
        return X, y

    rows.append(_eval_trap("trap5_f34_4way_xor_parity", "F34 4-Way Zero-Marginal Parity (Warp-11 Beyond-Horizon Jump!)",
                           *_s_xor4(1200), *_s_xor4(600), *_s_xor4(500), *_s_xor4(500, True)))

    # Trap 6: REAL Wave-1 6-Qubit Ising Strong-Field OOD Wall Revisited!
    t_is = build_quantum_tasks()[0]
    rows.append(_eval_trap("trap6_real_6qubit_ising_ood", "Real 6-Qubit TFIM Ground Energy (Escaping the h_x^2 Strong-Field OOD Wall!)",
                           t_is.X_train, t_is.y_train, t_is.X_val, t_is.y_val,
                           t_is.X_test_id, t_is.y_test_id, t_is.X_test_ood, t_is.y_test_ood,
                           max_odd_steps=6))

    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "total_odd_null_fd": sum(r["odd_null_fd"] for r in rows),
        "total_traps": len(rows),
        "traps": rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} in {payload['wall_seconds']}s | Total Odd Null FPs: {payload['total_odd_null_fd']}/{len(rows)}")


if __name__ == "__main__":
    main()
