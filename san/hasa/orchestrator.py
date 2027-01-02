"""External H-ASA Orchestrator & Specialist Tier-2/Tier-3 Workers (`san.hasa.orchestrator`).

Implements the complete **H-ASA (Hierarchical Adversarial Self-Abstractor)** stack with the
**Hierarchical outer layer (`H-`) strictly separated OUTSIDE the inner ASA self-abstraction loop**:

  - **Tier 0 (`Tier0Gatekeeper`):** Commander's Intent (`MissionSpec`), untouched `val_confirm`
    and locked test vaults, and immutable Kraft MDL + Overfit Detector acceptance gates.
  - **Tier 1 (`StrategicMetaAuditor`):** `reasoning_helper` + Overfit Detector + `r_BB` router.
  - **Tier 2 Workers (full tactical autonomy; zero access to `val_confirm` labels or test vaults):**
      * `SymbolicASAWorker` (`2A_symbolic_asa`): wraps an unmodified inner `SANSession` as a
        black-box sequential residual-whitening & Crystal equation engine (Lean Theorem 9).
      * `ParallelEKIScoutWorker` (`2B_parallel_eki_scout`): screens external EKI pillars in
        parallel on `val_screen`, prunes F31 echoes (Lean Theorem 4), checks exact sub-min
        orthogonality (Lean Theorem 3), and proposes both convex (Theorem 5) and joint
        contrast-ridge (Theorem 7) fusions!
      * `SymmetryReformulatorWorker` (`2C_symmetry_loss`): enforces exact fixed-backbone
        antisymmetry / zero self-bias or physical uncertainty recalibration when Detector flags fire.
      * `VisionaryRedTeamWorker` (`2D_visionary_audit`): invokes `san.visionary` stall-escape
        on the inner ASA session only when Tier 1 diagnoses stall-with-headroom.
  - **Tier 3 (`CrystalFluidConsolidator`):** Bidirectional Crystal <-> Fluid consolidation —
    pairs Fluid multi-pillar point accuracy with Crystal compact laws & physical variance sigma,
    returning every candidate to Tier 0's immutable Kraft + Overfit gates.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.session.engine import SANSession

from .experimental_direction import (
    ExperimentalDirectionHead,
    ModelDiagnosticsForExperiment,
)
from .gpu_guard import GPUResourceStatus, assess_gpu_headroom
from .gates import (
    Tier0Gatekeeper,
    check_parallel_eki_orthogonality,
    fit_convex_or_contrast_fusion,
)
from .red_plenty import (
    apply_kantorovich_continuous_mixer,
    fit_kantorovich_continuous_mixer,
)
from .router import StrategicMetaAuditor
from .types import (
    CandidateEvaluation,
    DiagnosticState,
    HASARunReport,
    MissionSpec,
    ParallelEKIOrthogonalityReport,
    PillarProposal,
    Tier1Directive,
)
from .version import HASA_VERSION


def _pred_mean(out: Any) -> np.ndarray:
    """Extract a 1D float64 mean array from either a `Prediction` object or an ndarray."""
    val = out.mean if (hasattr(out, "mean") and not callable(out.mean)) else out
    return np.asarray(val, dtype=np.float64).ravel()


def _fit_missing_pillar_heteroscedastic_sigma(
    y_screen: np.ndarray,
    mu_k_screen: np.ndarray,
    mu_bar_screen: np.ndarray,
    epist_std_screen: np.ndarray,
    sib_sig_screen: Optional[np.ndarray] = None,
    *,
    ridge_alpha: float = 50.0,
) -> Tuple[np.ndarray, Callable[[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]], np.ndarray]]:
    """Fit a compact, strictly sign-symmetric heteroscedastic variance proxy on `val_screen`
    for a pillar lacking an explicit `sigma_fn`.

    Uses `[1, |mu_k|, |mu_bar|, epist_std]` (plus `log(sib_sig)` when sigma-equipped sibling
    pillars exist — inheriting their rich input-conditioned heteroscedasticity while scaling to
    pillar `k`'s own `val_screen` residuals!). Strictly invariant under `(mu -> -mu)` so exact
    state-potential symmetry is preserved, and prevents flat homoscedastic fallbacks from
    diluting sharp sibling uncertainties.
    """
    y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
    mk = np.asarray(mu_k_screen, dtype=np.float64).ravel()
    mb = np.asarray(mu_bar_screen, dtype=np.float64).ravel()
    ep = np.asarray(epist_std_screen, dtype=np.float64).ravel()
    use_sib = sib_sig_screen is not None

    sq_err = (y_sc - mk) ** 2
    base_var = max(float(np.mean(sq_err)), 1e-6)
    floor_v = max(0.05 * base_var, 1e-8)
    ceil_v = max(25.0 * base_var, 1.0)

    def _raw_feats(a: np.ndarray, b: np.ndarray, c: np.ndarray, s: Optional[np.ndarray]) -> np.ndarray:
        cols = [np.abs(a), np.abs(b), np.abs(c)]
        if use_sib and s is not None:
            cols.append(np.log(np.maximum(np.asarray(s, dtype=np.float64).ravel(), 1e-4)))
        return np.column_stack(cols)

    F_sc = _raw_feats(mk, mb, ep, sib_sig_screen)
    f_mu = np.mean(F_sc, axis=0)
    f_sd = np.maximum(np.std(F_sc, axis=0), 1e-6)

    def _design(a: np.ndarray, b: np.ndarray, c: np.ndarray, s: Optional[np.ndarray]) -> np.ndarray:
        Z = np.clip((_raw_feats(a, b, c, s) - f_mu[None, :]) / f_sd[None, :], -5.0, 5.0)
        return np.column_stack([np.ones(len(Z), dtype=np.float64), Z])

    Phi = _design(mk, mb, ep, sib_sig_screen)
    target = np.log(np.maximum(sq_err, 0.05 * base_var))
    reg = float(ridge_alpha) * np.eye(Phi.shape[1], dtype=np.float64)
    reg[0, 0] = 0.0
    try:
        w = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ target)
    except np.linalg.LinAlgError:
        w = np.zeros(Phi.shape[1], dtype=np.float64)
        w[0] = math.log(base_var)

    lo_lv, hi_lv = math.log(floor_v), math.log(ceil_v)
    raw_v_sc = np.exp(np.clip(Phi @ w, lo_lv, hi_lv))
    scale_v = float(np.clip(float(np.mean(sq_err / np.maximum(raw_v_sc, 1e-8))), 0.25, 4.0))

    def _var_fn(a: np.ndarray, b: np.ndarray, c: np.ndarray, s: Optional[np.ndarray]) -> np.ndarray:
        lv = np.clip(_design(a, b, c, s) @ w, lo_lv, hi_lv)
        return np.maximum(scale_v * np.exp(lv), floor_v)

    return _var_fn(mk, mb, ep, sib_sig_screen), _var_fn


def law_of_total_variance_sigma(
    y_screen: np.ndarray,
    preds_screen: Sequence[np.ndarray],
    preds_confirm: Sequence[np.ndarray],
    sigmas_screen: Sequence[Optional[np.ndarray]],
    sigmas_confirm: Sequence[Optional[np.ndarray]],
    weights: np.ndarray,
    pred_ens_screen: np.ndarray,
    pred_ens_confirm: np.ndarray,
    *,
    predictor_fns: Optional[Sequence[Optional[Callable[[np.ndarray], np.ndarray]]]] = None,
    sigma_fns: Optional[Sequence[Optional[Callable[[np.ndarray], np.ndarray]]]] = None,
    calibrate_on_screen: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[Callable[[np.ndarray], np.ndarray]], float]:
    """Compute exact Law-of-Total-Variance ensemble uncertainty calibrated strictly on `val_screen`.

    Implements the full mixture variance decomposition:
        sigma_raw^2(x) = sum_k w_tilde_k * sigma_k^2(x)
                       + sum_k w_tilde_k * (mu_k(x) - mu_bar(x))^2
    where `w_tilde_k = |w_k| / sum_j |w_j|` (identical to `w_k` for convex simplex weights) and
    `mu_bar(x) = sum_k w_tilde_k * mu_k(x)`.

    Any pillar lacking an explicit `sigma_k` receives a sign-symmetric heteroscedastic variance
    proxy fit strictly on `val_screen` from `[1, |mu_k|, |mu_bar|, epist_std]` (plus sibling
    heteroscedastic `log(sib_sig)` when sigma-equipped siblings exist, falling back to screen MSE
    only if `len(y_screen) < 16`), preventing constant homoscedastic fallbacks from diluting sharp
    heteroscedastic uncertainties of sibling pillars! A single Gaussian NLL-optimal scalar
    multiplier `c_cal` is fit strictly on `val_screen`.

    Returns `(sigma_screen, sigma_confirm, sigma_fn_or_none, c_cal)`.
    """
    y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
    Ps = np.column_stack([np.asarray(p, dtype=np.float64).ravel() for p in preds_screen])
    Pc = np.column_stack([np.asarray(p, dtype=np.float64).ravel() for p in preds_confirm])
    ens_sc = np.asarray(pred_ens_screen, dtype=np.float64).ravel()
    K = Ps.shape[1]

    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    if w_arr.size != K:
        w_tilde = np.full(K, 1.0 / max(K, 1), dtype=np.float64)
    elif bool(np.all(w_arr >= -1e-9)) and abs(float(np.sum(w_arr)) - 1.0) <= 1e-5:
        w_pos = np.maximum(w_arr, 0.0)
        s_pos = float(np.sum(w_pos))
        w_tilde = (w_pos / s_pos) if s_pos > 1e-12 else np.full(K, 1.0 / max(K, 1), dtype=np.float64)
    else:
        w_abs = np.abs(w_arr)
        s_abs = float(np.sum(w_abs))
        w_tilde = (w_abs / s_abs) if s_abs > 1e-12 else np.full(K, 1.0 / max(K, 1), dtype=np.float64)

    mu_bar_sc = Ps @ w_tilde
    mu_bar_cf = Pc @ w_tilde
    epist_sc = ((Ps - mu_bar_sc[:, None]) ** 2) @ w_tilde
    epist_cf = ((Pc - mu_bar_cf[:, None]) ** 2) @ w_tilde
    ep_std_sc = np.sqrt(np.maximum(epist_sc, 1e-8))
    ep_std_cf = np.sqrt(np.maximum(epist_cf, 1e-8))

    # First pass: populate sigma-equipped pillars and compute weighted sibling RMS sigma
    has_sig = [bool(sigmas_screen[k] is not None and sigmas_confirm[k] is not None) for k in range(K)]
    Vs = np.zeros_like(Ps)
    Vc = np.zeros_like(Pc)
    fallback_vars = np.zeros(K, dtype=np.float64)
    for k in range(K):
        fallback_vars[k] = max(float(np.mean((y_sc - Ps[:, k]) ** 2)), 1e-6)
        if has_sig[k]:
            Vs[:, k] = np.maximum(np.asarray(sigmas_screen[k], dtype=np.float64).ravel() ** 2, 1e-8)
            Vc[:, k] = np.maximum(np.asarray(sigmas_confirm[k], dtype=np.float64).ravel() ** 2, 1e-8)

    sib_idx = [k for k in range(K) if has_sig[k]]
    sib_w = np.zeros(K, dtype=np.float64)
    sib_sig_sc: Optional[np.ndarray] = None
    sib_sig_cf: Optional[np.ndarray] = None
    if sib_idx:
        w_s_raw = np.array([w_tilde[k] for k in sib_idx], dtype=np.float64)
        w_s_sum = float(np.sum(w_s_raw))
        w_s_norm = (w_s_raw / w_s_sum) if w_s_sum > 1e-12 else np.full(len(sib_idx), 1.0 / len(sib_idx))
        for j_i, k in enumerate(sib_idx):
            sib_w[k] = w_s_norm[j_i]
        sib_sig_sc = np.sqrt(np.maximum(Vs @ sib_w, 1e-8))
        sib_sig_cf = np.sqrt(np.maximum(Vc @ sib_w, 1e-8))

    # Second pass: fit sign-symmetric heteroscedastic proxy for pillars missing sigma_fn
    proxy_var_fns: List[Optional[Callable[[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]], np.ndarray]]] = [None] * K
    for k in range(K):
        if has_sig[k]:
            continue
        if len(y_sc) >= 16:
            v_sc_k, v_fn_k = _fit_missing_pillar_heteroscedastic_sigma(
                y_sc, Ps[:, k], mu_bar_sc, ep_std_sc, sib_sig_sc
            )
            proxy_var_fns[k] = v_fn_k
            Vs[:, k] = v_sc_k
            Vc[:, k] = v_fn_k(Pc[:, k], mu_bar_cf, ep_std_cf, sib_sig_cf)
        else:
            Vs[:, k] = fallback_vars[k]
            Vc[:, k] = fallback_vars[k]

    aleat_sc = Vs @ w_tilde
    aleat_cf = Vc @ w_tilde

    ens_resid_std = float(np.std(y_sc - ens_sc))
    sig_floor = max(0.05 * ens_resid_std, 1e-4)
    raw_var_sc = np.maximum(aleat_sc + epist_sc, sig_floor ** 2)
    raw_var_cf = np.maximum(aleat_cf + epist_cf, sig_floor ** 2)

    if calibrate_on_screen and len(y_sc) >= 4:
        sq_err_sc = (y_sc - ens_sc) ** 2
        ratio = float(np.mean(sq_err_sc / raw_var_sc))
        c_cal = float(np.sqrt(np.clip(ratio, 0.25, 9.0)))
    else:
        c_cal = 1.0

    sig_sc = np.maximum(c_cal * np.sqrt(raw_var_sc), sig_floor)
    sig_cf = np.maximum(c_cal * np.sqrt(raw_var_cf), sig_floor)

    sig_fn_out: Optional[Callable[[np.ndarray], np.ndarray]] = None
    if predictor_fns is not None and all(fn is not None for fn in predictor_fns):
        p_fns = [fn for fn in predictor_fns if fn is not None]
        s_fns = list(sigma_fns) if sigma_fns is not None else [None] * K
        w_t_copy = w_tilde.copy()
        sib_w_copy = sib_w.copy()
        has_sib_any = bool(sib_idx)
        fb_copy = fallback_vars.copy()
        pvf_copy = list(proxy_var_fns)
        c_val = float(c_cal)
        fl_val = float(sig_floor)

        def _ltv_sigma_fn(X_in: np.ndarray) -> np.ndarray:
            P_in = np.column_stack([np.asarray(fn(X_in), dtype=np.float64).ravel() for fn in p_fns])
            n_in = P_in.shape[0]
            mu_b = P_in @ w_t_copy
            ep_in = ((P_in - mu_b[:, None]) ** 2) @ w_t_copy
            ep_sd_in = np.sqrt(np.maximum(ep_in, 1e-8))
            V_in = np.zeros((n_in, K), dtype=np.float64)
            for k_i in range(K):
                sf = s_fns[k_i]
                if sf is not None:
                    V_in[:, k_i] = np.maximum(np.asarray(sf(X_in), dtype=np.float64).ravel() ** 2, 1e-8)
            sib_in = np.sqrt(np.maximum(V_in @ sib_w_copy, 1e-8)) if has_sib_any else None
            for k_i in range(K):
                if s_fns[k_i] is not None:
                    continue
                if pvf_copy[k_i] is not None:
                    V_in[:, k_i] = pvf_copy[k_i](P_in[:, k_i], mu_b, ep_sd_in, sib_in)
                else:
                    V_in[:, k_i] = fb_copy[k_i]
            tot_v = (V_in @ w_t_copy) + ep_in
            return np.maximum(c_val * np.sqrt(np.maximum(tot_v, fl_val ** 2)), fl_val)

        sig_fn_out = _ltv_sigma_fn

    return sig_sc, sig_cf, sig_fn_out, c_cal


def _combine_optional_probes(
    probes: Sequence[Optional[np.ndarray]],
    weights: np.ndarray,
    intercept: float = 0.0,
) -> Optional[np.ndarray]:
    """Propagate optional confirmation-probe arrays linearly when every constituent pillar supplies them."""
    if not probes or any(p is None for p in probes):
        return None
    P = np.column_stack([np.asarray(p, dtype=np.float64).ravel() for p in probes])
    return float(intercept) + P @ np.asarray(weights, dtype=np.float64).ravel()


def _fit_heteroscedastic_logvar_sigma(
    X_screen: np.ndarray,
    y_screen: np.ndarray,
    pred_screen: np.ndarray,
    *,
    ridge_alpha: float = 25.0,
) -> Callable[[np.ndarray], np.ndarray]:
    """Fit a compact, NLL-calibrated heteroscedastic log-variance predictor strictly on `val_screen`.

    Uses standardized `|X|` + `|pred|` difficulty features with strong ridge regularization so
    Crystal pillars produce discriminative `DetAUROC` and calibrated NLL without overfitting.
    """
    X_sc = np.atleast_2d(np.asarray(X_screen, dtype=np.float64))
    y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
    p_sc = np.asarray(pred_screen, dtype=np.float64).ravel()
    sq_err = (y_sc - p_sc) ** 2
    base_var = max(float(np.mean(sq_err)), 1e-6)
    floor_sig = max(0.05 * float(np.std(y_sc - p_sc)), 1e-4)

    # Cap to at most 48 standardized |X| columns + global RMS magnitude for O(ms) stability
    d = X_sc.shape[1]
    use_cols = np.arange(min(d, 48), dtype=np.int64)
    mu_x = np.mean(X_sc[:, use_cols], axis=0)
    sd_x = np.maximum(np.std(X_sc[:, use_cols], axis=0), 1e-6)

    def _feat(X_in: np.ndarray) -> np.ndarray:
        Xin = np.atleast_2d(np.asarray(X_in, dtype=np.float64))
        Z = np.clip(np.abs((Xin[:, use_cols] - mu_x[None, :]) / sd_x[None, :]), 0.0, 6.0)
        rms = np.sqrt(np.mean(Z ** 2, axis=1, keepdims=True))
        return np.hstack([np.ones((len(Xin), 1), dtype=np.float64), Z, rms])

    Phi_sc = _feat(X_sc)
    log_target = np.log(np.maximum(sq_err, 0.05 * base_var))
    # Regularize slopes strongly (never intercept)
    reg = float(ridge_alpha) * np.eye(Phi_sc.shape[1], dtype=np.float64)
    reg[0, 0] = 0.0
    try:
        w_lv = np.linalg.solve(Phi_sc.T @ Phi_sc + reg, Phi_sc.T @ log_target)
    except np.linalg.LinAlgError:
        w_lv = np.zeros(Phi_sc.shape[1], dtype=np.float64)
        w_lv[0] = float(np.log(base_var))

    raw_logv_sc = np.clip(Phi_sc @ w_lv, float(np.log(floor_sig ** 2)), float(np.log(max(25.0 * base_var, 1.0))))
    raw_var_sc = np.exp(raw_logv_sc)
    c_cal = float(np.sqrt(np.clip(float(np.mean(sq_err / np.maximum(raw_var_sc, 1e-8))), 0.25, 9.0)))
    lo_lv = float(np.log(floor_sig ** 2))
    hi_lv = float(np.log(max(25.0 * base_var, 1.0)))

    def _sigma_fn(X_in: np.ndarray) -> np.ndarray:
        lv = np.clip(_feat(X_in) @ w_lv, lo_lv, hi_lv)
        return np.maximum(c_cal * np.sqrt(np.exp(lv)), floor_sig)

    return _sigma_fn


def estimate_nonlinear_residual_rbb(
    X_tr: np.ndarray,
    resid_tr: np.ndarray,
    X_va: np.ndarray,
    resid_va: np.ndarray,
    *,
    max_pairs: int = 32,
) -> float:
    """Lightweight NumPy proxy for the nonlinear residual critic `r_BB` (R^2 on `val_screen`).

    Probes quadratic + top pairwise product terms on residuals fit strictly on `X_tr` and
    evaluated on `X_va` (`val_screen`), returning clamped `max(0.0, R^2_va)`. Callers may also
    pass an explicit GPU/neural critic callback to `SymbolicASAWorker`.
    """
    Xtr = np.atleast_2d(np.asarray(X_tr, dtype=np.float64))
    Xva = np.atleast_2d(np.asarray(X_va, dtype=np.float64))
    rtr = np.asarray(resid_tr, dtype=np.float64).ravel()
    rva = np.asarray(resid_va, dtype=np.float64).ravel()
    var_va = float(np.var(rva))
    if var_va <= 1e-12 or Xtr.shape[0] < 10:
        return 0.0

    d = Xtr.shape[1]
    cols_tr = [np.ones(len(rtr), dtype=np.float64)]
    cols_va = [np.ones(len(rva), dtype=np.float64)]
    # Quadratic terms
    max_d = min(d, 16)
    for i in range(max_d):
        cols_tr.append(Xtr[:, i] ** 2)
        cols_va.append(Xva[:, i] ** 2)
    # Pairwise interactions (bounded for O(1ms) speed)
    added = 0
    for i in range(max_d):
        for j in range(i + 1, max_d):
            if added >= max_pairs:
                break
            cols_tr.append(Xtr[:, i] * Xtr[:, j])
            cols_va.append(Xva[:, i] * Xva[:, j])
            added += 1
        if added >= max_pairs:
            break

    Phi_tr = np.column_stack(cols_tr)
    Phi_va = np.column_stack(cols_va)
    # Ridge fit on train residuals only
    reg = np.eye(Phi_tr.shape[1], dtype=np.float64) * 1.0
    reg[0, 0] = 0.0
    try:
        w = np.linalg.solve(Phi_tr.T @ Phi_tr + reg, Phi_tr.T @ rtr)
    except np.linalg.LinAlgError:
        return 0.0
    pred_va = Phi_va @ w
    mse_va = float(np.mean((rva - pred_va) ** 2))
    return float(max(0.0, 1.0 - mse_va / var_va))


@dataclass
class ExternalEKIPillar:
    """Registered external EKI specialist pillar (pretrained model, physics engine, or prior)."""

    name: str
    predictor_fn: Callable[[np.ndarray], np.ndarray]
    sigma_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    n_params: int = 1
    struct_bits: float = 12.0
    # Optional static physics / memorization probe arrays on val_confirm
    pred_self_mutation: Optional[np.ndarray] = None
    pred_forward: Optional[np.ndarray] = None
    pred_reverse: Optional[np.ndarray] = None
    pred_context_shuffled: Optional[np.ndarray] = None
    provenance: Optional[Dict[str, Any]] = None


class SymbolicASAWorker:
    """Tier 2A Specialist: wraps an unmodified inner `SANSession` strictly as a black box.

    Demonstrates exact architectural separation: `SANSession` has zero knowledge of H-ASA.
    When `warm_start_ridge_block=True` (default in H-ASA v0.4.0), initializes an empty session
    via `SANSession.warm_start_physical_basis()` (cross-validated, Kraft-gated ridge physical
    basis — Layer 1B in `FirstPrinciplesLayer1Theory.lean`) before greedy symbolic residual
    discovery so Crystal never starves at a handful of linear terms on dense physical tasks.
    """

    role = "2A_symbolic_asa"

    def __init__(
        self,
        session: SANSession,
        *,
        rounds_per_dispatch: int = 4,
        rbb_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]] = None,
        name: str = "Crystal_SAN_ASA",
        probe_kwargs: Optional[Dict[str, np.ndarray]] = None,
        warm_start_ridge_block: bool = True,
        warm_start_alpha_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
        warm_start_max_features: Optional[int] = None,
    ) -> None:
        self.session = session
        self.rounds_per_dispatch = int(max(1, rounds_per_dispatch))
        self.rbb_fn = rbb_fn or estimate_nonlinear_residual_rbb
        self.name = name
        self.probe_kwargs = dict(probe_kwargs or {})
        self.warm_start_ridge_block = bool(warm_start_ridge_block)
        self.warm_start_alpha_grid = tuple(float(a) for a in warm_start_alpha_grid)
        self.warm_start_max_features = warm_start_max_features
        self._warm_start_report: Optional[Dict[str, Any]] = None

    def run(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
    ) -> PillarProposal:
        before_tested = int(self.session.cumulative_candidates_tested)
        if (
            self.warm_start_ridge_block
            and self._warm_start_report is None
            and len(self.session.active_features) == 0
            and int(self.session.round_idx) == 0
        ):
            self._warm_start_report = self.session.warm_start_physical_basis(
                alpha_grid=self.warm_start_alpha_grid,
                max_basis_features=self.warm_start_max_features,
            )
            # Once a linear physical basis is admitted, start directly at interaction discovery!
            if self._warm_start_report.get("admitted", False):
                self.session.update_strategy(
                    interaction_order=max(2, int(self.session.strategy.get("interaction_order", 1)))
                )
        self.session.run(max_rounds=self.rounds_per_dispatch)
        after_tested = int(self.session.cumulative_candidates_tested)

        pred_tr = _pred_mean(self.session.predict(X_train))
        pred_sc = _pred_mean(self.session.predict(X_screen))
        pred_cf = _pred_mean(self.session.predict(X_confirm))

        # Fit NLL-calibrated heteroscedastic log-variance predictor strictly on val_screen
        _sigma_fn = _fit_heteroscedastic_logvar_sigma(X_screen, y_screen, pred_sc)
        sig_sc = _sigma_fn(X_screen)
        sig_cf = _sigma_fn(X_confirm)

        # Measure remaining within-pillar nonlinear residual critic r_BB on train -> val_screen
        rbb = float(self.rbb_fn(X_train, y_train - pred_tr, X_screen, y_screen - pred_sc))

        # Capture frozen predictor closure (uses active features & weights snapshot!)
        snap_session = self.session
        active_specs = list(self.session.active_features)
        struct_bits = float(sum(float(f.struct_bits) for f in active_specs))

        return PillarProposal(
            name=f"{self.name}_c{cycle_idx}",
            role=self.role,
            pred_screen=pred_sc,
            pred_confirm=pred_cf,
            sigma_screen=sig_sc,
            sigma_confirm=sig_cf,
            n_params=max(1, len(active_specs) + 1),
            struct_bits=struct_bits,
            n_candidates_searched=max(1, after_tested - before_tested),
            pred_self_mutation=self.probe_kwargs.get("pred_self_mutation"),
            pred_forward=self.probe_kwargs.get("pred_forward"),
            pred_reverse=self.probe_kwargs.get("pred_reverse"),
            pred_context_shuffled=self.probe_kwargs.get("pred_context_shuffled"),
            predictor_fn=lambda X_in, s=snap_session: _pred_mean(s.predict(X_in)),
            sigma_fn=_sigma_fn,
            adversary_rbb_r2=rbb,
            provenance={
                "source": "inner_SANSession",
                "active_features": [f.feature_id for f in active_specs],
                "rounds_completed": int(self.session.round_idx),
                "rbb_r2": round(rbb, 6),
                "warm_start_report": self._warm_start_report,
            },
        )


class StatePotentialASAWorker:
    """Tier 2A Crystal Specialist backed natively by `SymbolicStatePotential` (exact 0.000 symmetry).

    Solves the symmetry ergonomics gap when `MissionSpec(require_zero_self_bias=True,
    require_antisymmetry=True)` is active: unlike flat-row `SANSession`, `StatePotentialASAWorker`
    fits a WT-identity-free per-site state potential `E(c_i, s(i, a))` directly inside Tier 2A
    so Crystal passes Tier 0 natively on Cycle 1, anchors the prior-independent zero-EKI shadow,
    and enters Tier 3 `CrystalFluidConsolidator` cleanly against Tier 2B external Fluid pillars!

    Accepts an `extractor_fn(X) -> (ctx, state_a, state_b)` (plus optional `site_ids_train`),
    automatically emits exact `0.000` self-transition & forward/reverse probes, fits symmetric
    heteroscedastic uncertainty strictly on `val_screen`, and measures within-pillar `r_BB`.
    """

    role = "2A_symbolic_asa"

    def __init__(
        self,
        extractor_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        model: Optional[Any] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        site_ids_train: Optional[Sequence[Any]] = None,
        ctx_names: Optional[Sequence[str]] = None,
        state_names: Optional[Sequence[str]] = None,
        struct_bits: float = 18.0,
        rbb_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]] = None,
        name: str = "Crystal_StatePotential",
    ) -> None:
        self.extractor_fn = extractor_fn
        self.model = model
        self.model_kwargs = dict(model_kwargs or {})
        self.site_ids_train = site_ids_train
        self.ctx_names = ctx_names
        self.state_names = state_names
        self.struct_bits = float(struct_bits)
        self.rbb_fn = rbb_fn or estimate_nonlinear_residual_rbb
        self.name = str(name)
        self._fitted_model: Optional[Any] = None

    def run(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
    ) -> PillarProposal:
        from .state_potential import SymbolicStatePotential

        c_tr, sa_tr, sb_tr = self.extractor_fn(X_train)
        c_sc, sa_sc, sb_sc = self.extractor_fn(X_screen)
        c_cf, sa_cf, sb_cf = self.extractor_fn(X_confirm)

        if self._fitted_model is None:
            sp = self.model if self.model is not None else SymbolicStatePotential(**self.model_kwargs)
            sp.fit(
                c_tr,
                sa_tr,
                sb_tr,
                y_train,
                site_ids=self.site_ids_train,
                ctx_names=self.ctx_names,
                state_names=self.state_names,
            )
            sp.fit_symmetric_sigma(c_sc, sa_sc, sb_sc, y_screen)
            self._fitted_model = sp
        else:
            sp = self._fitted_model

        pred_tr = sp.predict(c_tr, sa_tr, sb_tr)
        pred_sc = sp.predict(c_sc, sa_sc, sb_sc)
        pred_cf = sp.predict(c_cf, sa_cf, sb_cf)
        sig_sc = sp.predict_sigma(c_sc, sa_sc, sb_sc)
        sig_cf = sp.predict_sigma(c_cf, sa_cf, sb_cf)

        # Exact symmetry probes on val_confirm (0.000 self-bias and 0.000 antisymmetry by construction!)
        pred_self_cf = sp.predict(c_cf, sa_cf, sa_cf)
        pred_rev_cf = sp.predict(c_cf, sb_cf, sa_cf)

        # Measure within-pillar nonlinear residual r_BB on state-difference coordinates
        rbb = float(
            self.rbb_fn(
                sb_tr - sa_tr,
                np.asarray(y_train, dtype=np.float64).ravel() - pred_tr,
                sb_sc - sa_sc,
                np.asarray(y_screen, dtype=np.float64).ravel() - pred_sc,
            )
        )

        ext = self.extractor_fn

        def _pred_fn(X_in: np.ndarray, m=sp, fn=ext) -> np.ndarray:
            ci, sai, sbi = fn(X_in)
            return m.predict(ci, sai, sbi)

        def _sig_fn(X_in: np.ndarray, m=sp, fn=ext) -> np.ndarray:
            ci, sai, sbi = fn(X_in)
            return m.predict_sigma(ci, sai, sbi)

        return PillarProposal(
            name=f"{self.name}_c{cycle_idx}",
            role=self.role,
            pred_screen=pred_sc,
            pred_confirm=pred_cf,
            sigma_screen=sig_sc,
            sigma_confirm=sig_cf,
            n_params=max(1, int(sp.theta_.size)),
            struct_bits=self.struct_bits,
            n_candidates_searched=1,
            pred_self_mutation=pred_self_cf,
            pred_forward=pred_cf,
            pred_reverse=pred_rev_cf,
            predictor_fn=_pred_fn,
            sigma_fn=_sig_fn,
            adversary_rbb_r2=rbb,
            provenance={
                "source": "tier2a_symbolic_state_potential",
                "uses_eki": False,
                "training_summary": dict(sp.training_summary_),
                "top_symbolic_laws": sp.top_symbolic_laws(8),
                "rbb_r2": round(rbb, 6),
            },
        )


class ParallelEKIScoutWorker:
    """Tier 2B Specialist: Parallel EKI pillar scouting, echo pruning, & joint fusion.

    Implements `ParallelEKITheory.lean` Theorems 1–7 directly:
      1. Evaluates all registered external EKI pillars **in parallel** on `val_screen`.
      2. Prunes F31 echo-chamber duplicates (`is_f31_echo_chamber`, Theorem 4).
      3. Proposes the best standalone external EKI pillar, the exact optimal convex parallel
         fusion (Theorems 1–3 & 5, preventing common-mode overshoot), AND the joint contrast-ridge
         parallel fusion (Theorem 7, solving correlated suppressors like `p1 - p2` in 1 cycle!).
    """

    role = "2B_parallel_eki_scout"

    def __init__(
        self,
        pillars: Sequence[ExternalEKIPillar],
        *,
        echo_corr_threshold: float = 0.995,
        ridge_alpha: float = 1e-3,
        zero_intercept: bool = False,
    ) -> None:
        self.pillars: List[ExternalEKIPillar] = list(pillars)
        self.echo_corr_threshold = float(echo_corr_threshold)
        self.ridge_alpha = float(ridge_alpha)
        self.zero_intercept = bool(zero_intercept)
        self._evaluated_names: set[str] = set()

    @property
    def unused_pillar_names(self) -> List[str]:
        return [p.name for p in self.pillars if p.name not in self._evaluated_names]

    def run(
        self,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
        anchor_proposal: Optional[PillarProposal] = None,
    ) -> Tuple[List[PillarProposal], List[ParallelEKIOrthogonalityReport]]:
        y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
        proposals: List[PillarProposal] = []
        orth_audits: List[ParallelEKIOrthogonalityReport] = []

        # Step 1: Run all unscouted external EKI pillars in parallel on (X_screen, X_confirm)
        cached: List[Tuple[ExternalEKIPillar, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []
        for pil in self.pillars:
            ps = np.asarray(pil.predictor_fn(X_screen), dtype=np.float64).ravel()
            pc = np.asarray(pil.predictor_fn(X_confirm), dtype=np.float64).ravel()
            ss = None if pil.sigma_fn is None else np.asarray(pil.sigma_fn(X_screen), dtype=np.float64).ravel()
            sc = None if pil.sigma_fn is None else np.asarray(pil.sigma_fn(X_confirm), dtype=np.float64).ravel()
            cached.append((pil, ps, pc, ss, sc))
            self._evaluated_names.add(pil.name)

        if not cached:
            return proposals, orth_audits

        # Step 2: Pairwise Lean-4 Orthogonality & F31 Echo-Chamber audit (strictly on val_screen!)
        kept: List[Tuple[ExternalEKIPillar, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []
        # Sort by val_screen MSE ascending so higher-accuracy pillar is kept if two are F31 echoes
        cached.sort(key=lambda item: float(np.mean((y_sc - item[1]) ** 2)))

        for item in cached:
            pil, ps, pc, ss, sc = item
            is_echo = False
            # Compare against anchor (current champion) and already-kept pillars
            if anchor_proposal is not None:
                rep_anc = check_parallel_eki_orthogonality(
                    y_sc,
                    anchor_proposal.pred_screen,
                    ps,
                    name_a=anchor_proposal.name,
                    name_b=pil.name,
                    echo_corr_threshold=self.echo_corr_threshold,
                )
                orth_audits.append(rep_anc)
                if rep_anc.is_f31_echo_chamber:
                    is_echo = True
            for k_pil, k_ps, *_ in kept:
                rep = check_parallel_eki_orthogonality(
                    y_sc,
                    k_ps,
                    ps,
                    name_a=k_pil.name,
                    name_b=pil.name,
                    echo_corr_threshold=self.echo_corr_threshold,
                )
                orth_audits.append(rep)
                if rep.is_f31_echo_chamber:
                    is_echo = True
            if not is_echo:
                kept.append(item)

        n_screened = max(1, len(cached))

        # Step 3a: Propose each non-echo standalone EKI pillar
        for pil, ps, pc, ss, sc in kept:
            proposals.append(
                PillarProposal(
                    name=f"EKI_{pil.name}",
                    role=self.role,
                    pred_screen=ps,
                    pred_confirm=pc,
                    sigma_screen=ss,
                    sigma_confirm=sc,
                    n_params=int(pil.n_params),
                    struct_bits=float(pil.struct_bits),
                    n_candidates_searched=n_screened,
                    pred_self_mutation=pil.pred_self_mutation,
                    pred_forward=pil.pred_forward,
                    pred_reverse=pil.pred_reverse,
                    pred_context_shuffled=pil.pred_context_shuffled,
                    predictor_fn=pil.predictor_fn,
                    sigma_fn=pil.sigma_fn,
                    adversary_rbb_r2=0.02,
                    provenance={
                        "source": "parallel_eki_pillar",
                        "pillar_name": pil.name,
                        "screen_mse": round(float(np.mean((y_sc - ps) ** 2)), 6),
                        **(pil.provenance or {}),
                    },
                )
            )

        # Step 3b: Joint Parallel EKI Convex Fusion (Lean Theorems 1–3 & 5) & Contrast-Ridge Fusion (Theorem 7)
        if len(kept) >= 2:
            ps_list = [it[1] for it in kept]
            pc_list = [it[2] for it in kept]
            ss_list = [it[3] for it in kept]
            sc_list = [it[4] for it in kept]
            fns = [it[0].predictor_fn for it in kept]
            sig_fns = [it[0].sigma_fn for it in kept]
            names = [it[0].name for it in kept]
            tot_params = sum(int(it[0].n_params) for it in kept)
            tot_bits = float(sum(float(it[0].struct_bits) for it in kept)) + 4.0 * len(kept)

            self_probes = [it[0].pred_self_mutation for it in kept]
            fwd_probes = [it[0].pred_forward for it in kept]
            rev_probes = [it[0].pred_reverse for it in kept]
            shuf_probes = [it[0].pred_context_shuffled for it in kept]

            def _make_linear_fn(w_vec: np.ndarray, b0: float, fn_list: List[Callable[[np.ndarray], np.ndarray]]) -> Callable[[np.ndarray], np.ndarray]:
                def _fn(X_in: np.ndarray) -> np.ndarray:
                    P = np.column_stack([np.asarray(f(X_in), dtype=np.float64).ravel() for f in fn_list])
                    return b0 + P @ w_vec
                return _fn

            # Convex simplex fusion (guaranteed zero common-mode overshoot, Lean Thm 5)
            conv_sc, conv_cf, w_conv, _ = fit_convex_or_contrast_fusion(
                y_sc, ps_list, pc_list, mode="convex"
            )
            # Exact Law of Total Variance: sigma_total^2 = sum_k w_k * sigma_k^2 + sum_k w_k * (mu_k - mu_ens)^2
            sig_conv_sc, sig_conv_cf, sig_conv_fn, c_cal_conv = law_of_total_variance_sigma(
                y_sc,
                ps_list,
                pc_list,
                ss_list,
                sc_list,
                w_conv,
                conv_sc,
                conv_cf,
                predictor_fns=fns,
                sigma_fns=sig_fns,
            )

            proposals.append(
                PillarProposal(
                    name=f"ParallelEKI_Convex_c{cycle_idx}",
                    role=self.role,
                    pred_screen=conv_sc,
                    pred_confirm=conv_cf,
                    sigma_screen=sig_conv_sc,
                    sigma_confirm=sig_conv_cf,
                    n_params=tot_params + len(kept),
                    struct_bits=tot_bits,
                    n_candidates_searched=n_screened + 2,
                    pred_self_mutation=_combine_optional_probes(self_probes, w_conv, 0.0),
                    pred_forward=_combine_optional_probes(fwd_probes, w_conv, 0.0),
                    pred_reverse=_combine_optional_probes(rev_probes, w_conv, 0.0),
                    pred_context_shuffled=_combine_optional_probes(shuf_probes, w_conv, 0.0),
                    predictor_fn=_make_linear_fn(w_conv, 0.0, fns),
                    sigma_fn=sig_conv_fn,
                    adversary_rbb_r2=0.015,
                    provenance={
                        "source": "parallel_eki_convex_fusion",
                        "pillars": names,
                        "weights": [round(float(x), 4) for x in w_conv],
                        "uncertainty_mode": "law_of_total_variance",
                        "sigma_c_cal": round(float(c_cal_conv), 4),
                        "lean_theorems": ["Thm1_Ambiguity", "Thm3_OrthogonalSubMin", "Thm5_NoOvershoot"],
                    },
                )
            )

            # Contrast-Ridge fusion (solves correlated contrast / suppressor pairs p1 - p2, Lean Thm 7!)
            # Preserve exact zero-self-bias / antisymmetry when requested or when all pillars are exact state potentials!
            all_zero_self = bool(
                self_probes
                and all(p is not None and float(np.max(np.abs(p))) < 1e-6 for p in self_probes)
            )
            use_intercept_cr = not (self.zero_intercept or all_zero_self)
            cr_sc, cr_cf, w_cr, b_cr = fit_convex_or_contrast_fusion(
                y_sc,
                ps_list,
                pc_list,
                mode="contrast_ridge",
                ridge_alpha=self.ridge_alpha,
                fit_intercept=use_intercept_cr,
            )
            sig_cr_sc, sig_cr_cf, sig_cr_fn, c_cal_cr = law_of_total_variance_sigma(
                y_sc,
                ps_list,
                pc_list,
                ss_list,
                sc_list,
                w_cr,
                cr_sc,
                cr_cf,
                predictor_fns=fns,
                sigma_fns=sig_fns,
            )
            proposals.append(
                PillarProposal(
                    name=f"ParallelEKI_ContrastRidge_c{cycle_idx}",
                    role=self.role,
                    pred_screen=cr_sc,
                    pred_confirm=cr_cf,
                    sigma_screen=sig_cr_sc,
                    sigma_confirm=sig_cr_cf,
                    n_params=tot_params + len(kept) + 1,
                    struct_bits=tot_bits + 2.0,
                    n_candidates_searched=n_screened + 2,
                    pred_self_mutation=_combine_optional_probes(self_probes, w_cr, b_cr),
                    pred_forward=_combine_optional_probes(fwd_probes, w_cr, b_cr),
                    pred_reverse=_combine_optional_probes(rev_probes, w_cr, b_cr),
                    pred_context_shuffled=_combine_optional_probes(shuf_probes, w_cr, b_cr),
                    predictor_fn=_make_linear_fn(w_cr, b_cr, fns),
                    sigma_fn=sig_cr_fn,
                    adversary_rbb_r2=0.01,
                    provenance={
                        "source": "parallel_eki_contrast_ridge",
                        "pillars": names,
                        "weights": [round(float(x), 4) for x in w_cr],
                        "intercept": round(float(b_cr), 6),
                        "uncertainty_mode": "law_of_total_variance",
                        "sigma_c_cal": round(float(c_cal_cr), 4),
                        "lean_theorems": ["Thm7_CorrelatedContrast"],
                    },
                )
            )

        return proposals, orth_audits


class SymmetryReformulatorWorker:
    """Tier 2C Specialist: enforces exact physical symmetries (antisymmetry, zero self-bias, variance recalibration)."""

    role = "2C_symmetry_loss"

    def __init__(
        self,
        reformulator_fn: Callable[[PillarProposal, List[str], np.ndarray, np.ndarray, np.ndarray], PillarProposal],
    ) -> None:
        self.reformulator_fn = reformulator_fn

    def run(
        self,
        champion: PillarProposal,
        flags: List[str],
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
    ) -> PillarProposal:
        return self.reformulator_fn(champion, list(flags), X_screen, y_screen, X_confirm)


class VisionaryRedTeamWorker:
    """Tier 2D Specialist: stall-triggered `san.visionary` escape on inner ASA."""

    role = "2D_visionary_audit"

    def __init__(
        self,
        asa_worker: SymbolicASAWorker,
        *,
        rounds_per_dispatch: int = 3,
    ) -> None:
        self.asa_worker = asa_worker
        self.rounds_per_dispatch = int(max(1, rounds_per_dispatch))

    def run(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
    ) -> PillarProposal:
        # Temporarily widen search order / warp cleanly via public SANSession API (no internal hacks!)
        sess = self.asa_worker.session
        sess.update_strategy(
            interaction_order=min(3, max(2, int(sess.strategy.get("interaction_order", 2)) + 1)),
            warp=max(2, int(sess.strategy.get("warp", 0)) + 2),
        )
        prop = self.asa_worker.run(X_train, y_train, X_screen, y_screen, X_confirm, cycle_idx=cycle_idx)
        prop.name = f"VisionaryEscape_c{cycle_idx}"
        prop.role = self.role
        prop.provenance["source"] = "2D_visionary_escape"
        return prop


class CrystalFluidConsolidator:
    """Tier 3 Specialist: Bidirectional Crystal <-> Fluid consolidation.

    Fuses the best accepted Crystal (compact symbolic ASA + physical variance sigma) with the
    best accepted Fluid (multi-pillar Parallel EKI) on `val_screen`, checks Lean Theorem 3
    orthogonality & Theorem 4 F31 echo pruning, and submits the consolidated candidate back to
    Tier 0's immutable `val_confirm` gate!
    """

    role = "3_consolidate"

    def consolidate(
        self,
        crystal: PillarProposal,
        fluid: PillarProposal,
        y_screen: np.ndarray,
        *,
        cycle_idx: int,
        echo_corr_threshold: float = 0.995,
        groups_screen: Optional[np.ndarray] = None,
    ) -> Tuple[List[PillarProposal], ParallelEKIOrthogonalityReport]:
        y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
        orth = check_parallel_eki_orthogonality(
            y_sc,
            fluid.pred_screen,
            crystal.pred_screen,
            name_a=fluid.name,
            name_b=crystal.name,
            echo_corr_threshold=echo_corr_threshold,
        )
        if orth.is_f31_echo_chamber:
            return [], orth

        proposals: List[PillarProposal] = []
        cand_specs: List[Tuple[str, str, float, np.ndarray, np.ndarray, np.ndarray, float]] = []
        both_zero_self = bool(
            fluid.pred_self_mutation is not None
            and crystal.pred_self_mutation is not None
            and float(np.max(np.abs(fluid.pred_self_mutation))) < 1e-6
            and float(np.max(np.abs(crystal.pred_self_mutation))) < 1e-6
        )
        for mode, suffix, extra_bits in (("convex", "Convex", 4.0), ("contrast_ridge", "JointRidge", 6.0)):
            f_sc, f_cf, w_fc, b0 = fit_convex_or_contrast_fusion(
                y_sc,
                [fluid.pred_screen, crystal.pred_screen],
                [fluid.pred_confirm, crystal.pred_confirm],
                mode=mode,
                fit_intercept=(not both_zero_self),
            )
            cand_specs.append((mode, suffix, extra_bits, f_sc, f_cf, w_fc, b0))
            # James-Stein damped convex shrinkage toward the stronger pillar (guards small-cluster
            # screen variance while preserving exact Lean Thm 3 sub-min orthogonality!)
            if mode == "convex" and 0.02 < float(w_fc[1]) < 0.80:
                wc_damped = min(0.15, 0.45 * float(w_fc[1]))
                w_sh = np.array([1.0 - wc_damped, wc_damped], dtype=np.float64)
                f_sc_sh = w_sh[0] * fluid.pred_screen + w_sh[1] * crystal.pred_screen
                f_cf_sh = w_sh[0] * fluid.pred_confirm + w_sh[1] * crystal.pred_confirm
                cand_specs.append(("convex_damped", "DampedConvex", 3.0, f_sc_sh, f_cf_sh, w_sh, 0.0))

        # Red Plenty group-robust continuous Kantorovich mixer (protects worst-case unseen groups!)
        if groups_screen is not None:
            kmix = fit_kantorovich_continuous_mixer(
                fluid.pred_screen, crystal.pred_screen, y_sc, groups=groups_screen
            )
            if not kmix.prior_rejected and 0.0 < float(kmix.alpha_star) < 1.0:
                w_k = np.array([1.0 - float(kmix.alpha_star), float(kmix.alpha_star)], dtype=np.float64)
                f_sc_k = apply_kantorovich_continuous_mixer(kmix, fluid.pred_screen, crystal.pred_screen)
                f_cf_k = apply_kantorovich_continuous_mixer(kmix, fluid.pred_confirm, crystal.pred_confirm)
                cand_specs.append(("kantorovich_group", "KantorovichGroup", 3.0, f_sc_k, f_cf_k, w_k, 0.0))

        n_cands = max(1, len(cand_specs))
        for mode, suffix, extra_bits, f_sc, f_cf, w_fc, b0 in cand_specs:
            pred_fn = None
            if fluid.predictor_fn is not None and crystal.predictor_fn is not None:
                wf, wc, b_val = float(w_fc[0]), float(w_fc[1]), float(b0)
                pred_fn = lambda X_in, ff=fluid.predictor_fn, cf=crystal.predictor_fn, a=wf, b=wc, c=b_val: (
                    c
                    + a * np.asarray(ff(X_in), dtype=np.float64).ravel()
                    + b * np.asarray(cf(X_in), dtype=np.float64).ravel()
                )
            # Exact Law of Total Variance with actual consolidation weights (w_fluid, w_crystal)
            sig_sc, sig_cf, sig_fn, c_cal = law_of_total_variance_sigma(
                y_sc,
                [fluid.pred_screen, crystal.pred_screen],
                [fluid.pred_confirm, crystal.pred_confirm],
                [fluid.sigma_screen, crystal.sigma_screen],
                [fluid.sigma_confirm, crystal.sigma_confirm],
                w_fc,
                f_sc,
                f_cf,
                predictor_fns=[fluid.predictor_fn, crystal.predictor_fn],
                sigma_fns=[fluid.sigma_fn, crystal.sigma_fn],
            )
            proposals.append(
                PillarProposal(
                    name=f"HASA_CrystalFluid_{suffix}_c{cycle_idx}",
                    role=self.role,
                    pred_screen=f_sc,
                    pred_confirm=f_cf,
                    sigma_screen=sig_sc,
                    sigma_confirm=sig_cf,
                    n_params=int(fluid.n_params + crystal.n_params + (2 if mode == "contrast_ridge" else 1)),
                    struct_bits=float(max(fluid.struct_bits, crystal.struct_bits) + extra_bits),
                    n_candidates_searched=n_cands,
                    pred_self_mutation=_combine_optional_probes([fluid.pred_self_mutation, crystal.pred_self_mutation], w_fc, b0),
                    pred_forward=_combine_optional_probes([fluid.pred_forward, crystal.pred_forward], w_fc, b0),
                    pred_reverse=_combine_optional_probes([fluid.pred_reverse, crystal.pred_reverse], w_fc, b0),
                    pred_context_shuffled=_combine_optional_probes([fluid.pred_context_shuffled, crystal.pred_context_shuffled], w_fc, b0),
                    predictor_fn=pred_fn,
                    sigma_fn=sig_fn,
                    adversary_rbb_r2=min(
                        fluid.adversary_rbb_r2 if fluid.adversary_rbb_r2 is not None else 0.02,
                        crystal.adversary_rbb_r2 if crystal.adversary_rbb_r2 is not None else 0.02,
                    ),
                    provenance={
                        "source": f"tier3_crystal_fluid_{mode}",
                        "fluid_pillar": fluid.name,
                        "crystal_pillar": crystal.name,
                        "weights_fluid_crystal": [round(float(w_fc[0]), 4), round(float(w_fc[1]), 4)],
                        "intercept": round(float(b0), 6),
                        "uncertainty_mode": "law_of_total_variance",
                        "sigma_c_cal": round(float(c_cal), 4),
                        "orthogonality": orth.to_dict(),
                    },
                )
            )
        return proposals, orth


class HASAOrchestrator:
    """External H-ASA Orchestrator: Hierarchical outer loop strictly OUTSIDE inner ASA.

    Coordinates Tier 0 (`Tier0Gatekeeper`), Tier 1 (`StrategicMetaAuditor`), pluggable Tier 2
    specialists (`2A_symbolic_asa`, `2B_parallel_eki_scout`, `2C_symmetry_loss`,
    `2D_visionary_audit`), and Tier 3 (`CrystalFluidConsolidator`).
    """

    def __init__(
        self,
        mission: MissionSpec,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        y_confirm: np.ndarray,
        groups_screen: Optional[np.ndarray] = None,
        groups_confirm: Optional[np.ndarray] = None,
        familiarity_mask_confirm: Optional[np.ndarray] = None,
        asa_worker: Optional[SymbolicASAWorker] = None,
        parallel_eki_worker: Optional[ParallelEKIScoutWorker] = None,
        symmetry_worker: Optional[SymmetryReformulatorWorker] = None,
        visionary_worker: Optional[VisionaryRedTeamWorker] = None,
        consolidator: Optional[CrystalFluidConsolidator] = None,
        auto_f46_precondition: bool = False,
        f06_pocket_specialist: Optional[Any] = None,
        future_direction_head: Optional[ExperimentalDirectionHead] = None,
        future_budget_usd: Optional[float] = None,
        future_extra_diagnostics: Optional[Dict[str, float]] = None,
        # Paired Crystal + Neural-Residue delivery & GPU headroom policy
        delivery_mode: str = "both",
        neural_residue_mode: str = "auto",
        progressive_primitive_ladder: bool = True,
        adaptive_fluid_width: bool = True,
        adaptive_crystal_ridge: bool = False,
        neural_residue_config: Optional[Dict[str, Any]] = None,
        gpu_min_free_vram_mb: float = 512.0,
        gpu_max_vram_used_frac: float = 0.85,
        gpu_max_util_pct: float = 85.0,
    ) -> None:
        dm = str(delivery_mode or "both").strip().lower()
        if dm not in ("both", "crystal_only", "composite"):
            raise ValueError(f"delivery_mode must be 'both', 'crystal_only', or 'composite', got {delivery_mode!r}")
        nrm = str(neural_residue_mode or "auto").strip().lower()
        if nrm not in ("auto", "always", "off"):
            raise ValueError(f"neural_residue_mode must be 'auto', 'always', or 'off', got {neural_residue_mode!r}")

        self.mission = mission
        X_tr_orig = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        X_sc_orig = np.atleast_2d(np.asarray(X_screen, dtype=np.float64))
        X_cf_orig = np.atleast_2d(np.asarray(X_confirm, dtype=np.float64))
        X_tr_raw = X_tr_orig
        X_sc_raw = X_sc_orig
        X_cf_raw = X_cf_orig
        self.f46_preconditioner: Optional[Any] = None
        if auto_f46_precondition:
            from .specialists import F46RawBackgroundShellPreconditioner

            pre = F46RawBackgroundShellPreconditioner(auto_gate=True).fit(X_tr_orig)
            self.f46_preconditioner = pre
            if pre.is_active:
                X_tr_raw = pre.transform(X_tr_orig)
                X_sc_raw = pre.transform(X_sc_orig)
                X_cf_raw = pre.transform(X_cf_orig)
                self._sync_unstarted_asa_session(
                    asa_worker,
                    pre,
                    X_tr_orig=X_tr_orig,
                    X_tr_pre=X_tr_raw,
                    X_sc_orig=X_sc_orig,
                    X_sc_pre=X_sc_raw,
                )
        self.X_train = X_tr_raw
        self.y_train = np.asarray(y_train, dtype=np.float64).ravel()
        self.X_screen = X_sc_raw
        self.y_screen = np.asarray(y_screen, dtype=np.float64).ravel()
        self.X_confirm = X_cf_raw
        self.y_confirm = np.asarray(y_confirm, dtype=np.float64).ravel()
        self.groups_screen = None if groups_screen is None else np.asarray(groups_screen).ravel()
        self.f06_pocket_specialist = f06_pocket_specialist
        self.delivery_mode = dm
        self.neural_residue_mode = nrm
        self.progressive_primitive_ladder = bool(progressive_primitive_ladder)
        self.adaptive_fluid_width = bool(adaptive_fluid_width)
        self.adaptive_crystal_ridge = bool(adaptive_crystal_ridge)
        self.neural_residue_config = dict(neural_residue_config or {})
        self.gpu_min_free_vram_mb = float(gpu_min_free_vram_mb)
        self.gpu_max_vram_used_frac = float(gpu_max_vram_used_frac)
        self.gpu_max_util_pct = float(gpu_max_util_pct)
        self._gpu_probe_override: Optional[Dict[str, Any]] = None

        self.gatekeeper = Tier0Gatekeeper(
            mission,
            self.y_confirm,
            groups_confirm=groups_confirm,
            familiarity_mask_confirm=familiarity_mask_confirm,
            y_screen=self.y_screen,
            X_confirm=self.X_confirm,
        )
        self.auditor = StrategicMetaAuditor(mission)

        self.asa_worker = asa_worker
        self.parallel_eki_worker = parallel_eki_worker
        self.symmetry_worker = symmetry_worker
        self.visionary_worker = visionary_worker
        self.consolidator = consolidator or CrystalFluidConsolidator()
        self.future_direction_head = future_direction_head
        self.future_budget_usd = future_budget_usd
        self.future_extra_diagnostics = dict(future_extra_diagnostics or {})

        self._best_crystal: Optional[PillarProposal] = None
        self._best_fluid: Optional[PillarProposal] = None
        self._crystal_eval: Optional[CandidateEvaluation] = None
        self._composite_eval: Optional[CandidateEvaluation] = None
        self._neural_residue_model: Optional[Any] = None
        self._neural_residue_report: Optional[Dict[str, Any]] = None
        self.gpu_status: Optional[GPUResourceStatus] = None
        self._warnings: List[str] = []
        self._accepted_pillars: Dict[str, PillarProposal] = {}
        self._orth_audits: List[ParallelEKIOrthogonalityReport] = []
        self._directives: List[Tier1Directive] = []

    def _available_worker_ids(self) -> List[str]:
        out: List[str] = []
        if self.asa_worker is not None:
            out.append("2A_symbolic_asa")
        if self.parallel_eki_worker is not None:
            out.append("2B_parallel_eki_scout")
        if self.symmetry_worker is not None:
            out.append("2C_symmetry_loss")
        if self.visionary_worker is not None:
            out.append("2D_visionary_audit")
        if self.consolidator is not None:
            out.append("3_consolidate")
        return out

    def run(self, *, max_cycles: Optional[int] = None) -> HASARunReport:
        """Execute the external H-ASA outer mission loop until convergence or budget cap."""
        t0 = time.perf_counter()
        cap_cycles = int(self.mission.max_cycles if max_cycles is None else max_cycles)
        stall_streak = 0
        latest_rbb = 1.0
        latest_overfit_verdict = "clean"
        latest_overfit_flags: List[str] = []
        asa_runs = 0
        eki_runs = 0
        consolidated = False
        symmetry_attempted = False
        visionary_attempted = False
        f06_attempted = False
        stop_reason = "max_cycles_reached"

        for cyc in range(1, cap_cycles + 1):
            if (time.perf_counter() - t0) >= float(self.mission.max_wall_seconds):
                stop_reason = "wall_budget_exhausted"
                break

            champ_ev = self.gatekeeper.champion_eval
            state = DiagnosticState(
                cycle_idx=cyc,
                champion_name=None if champ_ev is None else champ_ev.proposal_name,
                champion_role=None if champ_ev is None else champ_ev.role,
                champion_confirm_mae=float("inf") if champ_ev is None else champ_ev.confirm_mae,
                champion_confirm_r2=0.0 if champ_ev is None else champ_ev.confirm_r2,
                champion_cat_resistance=0.0 if champ_ev is None else champ_ev.confirm_cat_resistance,
                adversary_rbb_r2=float(latest_rbb),
                stall_streak=stall_streak,
                overfit_verdict=latest_overfit_verdict,
                overfit_flags=list(latest_overfit_flags),
                available_workers=self._available_worker_ids(),
                unused_eki_pillars=[] if self.parallel_eki_worker is None else self.parallel_eki_worker.unused_pillar_names,
                accepted_pillar_names=list(self._accepted_pillars.keys()),
                consolidated=consolidated,
                symmetry_attempted=symmetry_attempted,
                visionary_attempted=visionary_attempted,
                asa_rounds_run=asa_runs,
                parallel_eki_runs=eki_runs,
            )

            directive = self.auditor.decide(state)
            self._directives.append(directive)

            if directive.target_worker == "stop_converged":
                # Before stopping, if an F06CarvedPocketSpecialist is attached and has not yet
                # inspected the champion's tail residuals, run one Tier-2 F06 pocket check
                # (strictly gated by Tier-0 on untouched val_confirm!).
                if (
                    self.f06_pocket_specialist is not None
                    and not f06_attempted
                    and self.gatekeeper.champion_proposal is not None
                ):
                    f06_attempted = True
                    fb_f06 = self.f06_pocket_specialist.carve_and_propose(
                        self.gatekeeper.champion_proposal,
                        self.X_train,
                        self.y_train,
                        self.X_screen,
                        self.y_screen,
                        self.X_confirm,
                        cycle_idx=cyc,
                    )
                    for prop in fb_f06.proposals:
                        ev = self.gatekeeper.evaluate_and_gate(prop, cycle_idx=cyc)
                        latest_overfit_verdict = ev.overfit_verdict
                        latest_overfit_flags = list(ev.overfit_flags)
                        if ev.accepted:
                            self._accepted_pillars[prop.name] = prop
                            self._best_crystal = prop
                stop_reason = directive.rationale
                break

            proposals_this_cycle: List[PillarProposal] = []

            if directive.target_worker == "2A_symbolic_asa" and self.asa_worker is not None:
                asa_runs += 1
                prop = self.asa_worker.run(
                    self.X_train, self.y_train, self.X_screen, self.y_screen, self.X_confirm, cycle_idx=cyc
                )
                if prop.adversary_rbb_r2 is not None:
                    latest_rbb = float(prop.adversary_rbb_r2)
                proposals_this_cycle.append(prop)

            elif directive.target_worker == "2B_parallel_eki_scout" and self.parallel_eki_worker is not None:
                eki_runs += 1
                props, orths = self.parallel_eki_worker.run(
                    self.X_screen,
                    self.y_screen,
                    self.X_confirm,
                    cycle_idx=cyc,
                    anchor_proposal=self.gatekeeper.champion_proposal,
                )
                self._orth_audits.extend(orths)
                proposals_this_cycle.extend(props)

            elif directive.target_worker == "2C_symmetry_loss" and self.symmetry_worker is not None:
                symmetry_attempted = True
                base_prop = self.gatekeeper.champion_proposal or (
                    self._best_crystal or self._best_fluid
                )
                if base_prop is not None:
                    prop = self.symmetry_worker.run(
                        base_prop, latest_overfit_flags, self.X_screen, self.y_screen, self.X_confirm
                    )
                    proposals_this_cycle.append(prop)

            elif directive.target_worker == "2D_visionary_audit" and self.visionary_worker is not None:
                visionary_attempted = True
                prop = self.visionary_worker.run(
                    self.X_train, self.y_train, self.X_screen, self.y_screen, self.X_confirm, cycle_idx=cyc
                )
                if prop.adversary_rbb_r2 is not None:
                    latest_rbb = float(prop.adversary_rbb_r2)
                proposals_this_cycle.append(prop)

            elif directive.target_worker == "3_consolidate":
                consolidated = True
                if self._best_crystal is not None and self._best_fluid is not None:
                    c_props, orth = self.consolidator.consolidate(
                        self._best_crystal,
                        self._best_fluid,
                        self.y_screen,
                        cycle_idx=cyc,
                        echo_corr_threshold=self.mission.echo_corr_threshold,
                        groups_screen=self.groups_screen,
                    )
                    self._orth_audits.append(orth)
                    proposals_this_cycle.extend(c_props)

            # Screen-rank multiple proposals inside a cycle so best screen candidate is gated first
            if len(proposals_this_cycle) > 1:
                proposals_this_cycle.sort(
                    key=lambda p: float(np.mean((self.y_screen - np.asarray(p.pred_screen).ravel()) ** 2))
                )

            accepted_any = False
            for prop in proposals_this_cycle:
                ev = self.gatekeeper.evaluate_and_gate(prop, cycle_idx=cyc)
                latest_overfit_verdict = ev.overfit_verdict
                latest_overfit_flags = list(ev.overfit_flags)
                if ev.accepted:
                    accepted_any = True
                    self._accepted_pillars[prop.name] = prop
                    if prop.role in ("2A_symbolic_asa", "2D_visionary_audit"):
                        self._best_crystal = prop
                    elif prop.role == "2B_parallel_eki_scout":
                        self._best_fluid = prop
                    elif prop.role == "2C_symmetry_loss":
                        if self._best_crystal is not None and self._best_fluid is None:
                            self._best_crystal = prop
                        else:
                            self._best_fluid = prop
                else:
                    # Track strongest Crystal across 2A/2D by val_screen MSE even when Fluid already holds
                    # champion so Tier 2C and Tier 3 always consolidate against the best Crystal law!
                    if prop.role in ("2A_symbolic_asa", "2D_visionary_audit"):
                        if self._best_crystal is None:
                            self._best_crystal = prop
                        else:
                            cur_mse = float(np.mean((self.y_screen - np.asarray(self._best_crystal.pred_screen).ravel()) ** 2))
                            new_mse_sc = float(np.mean((self.y_screen - np.asarray(prop.pred_screen).ravel()) ** 2))
                            if new_mse_sc < cur_mse - 1e-9:
                                self._best_crystal = prop

            if accepted_any:
                stall_streak = 0
                if self.gatekeeper.champion_eval is not None:
                    latest_overfit_verdict = self.gatekeeper.champion_eval.overfit_verdict
                    latest_overfit_flags = list(self.gatekeeper.champion_eval.overfit_flags)
            else:
                stall_streak += 1

            # Optional Active Doubt / Leave-One-Out EKI eviction against prior-independent shadow
            if self.mission.enable_active_doubt:
                evict_ev = self.gatekeeper.run_active_doubt_eviction(cycle_idx=cyc)
                if evict_ev is not None and self.gatekeeper.champion_eval is not None:
                    latest_overfit_verdict = self.gatekeeper.champion_eval.overfit_verdict
                    latest_overfit_flags = list(self.gatekeeper.champion_eval.overfit_flags)

        # Optional / GPU-default Paired Crystal + Bidirectional Neural Residue compression
        self._run_paired_neural_residue_stage(cycle_idx=len(self._directives) + 1)

        # Record separate Crystal vs. Composite confirm evaluations for paired delivery
        for ev_h in self.gatekeeper.history:
            if self._best_crystal is not None and ev_h.proposal_name == self._best_crystal.name:
                self._crystal_eval = ev_h
            if ev_h.accepted and ev_h.role in ("3_consolidate", "2B_parallel_eki_scout"):
                self._composite_eval = ev_h
        if self._composite_eval is None:
            self._composite_eval = self.gatekeeper.champion_eval

        champ_ev = self.gatekeeper.champion_eval
        future_dir_payload: Optional[Dict[str, Any]] = None
        if self.future_direction_head is not None:
            epist = 1.0 if champ_ev is None else float(np.clip(1.0 - champ_ev.confirm_r2, 0.0, 1.0))
            cat_rate = 0.0 if champ_ev is None else float(np.clip(1.0 - champ_ev.confirm_cat_resistance, 0.0, 1.0))
            extras = self.future_extra_diagnostics
            diag_exp = ModelDiagnosticsForExperiment(
                unexplained_epistemic_var=epist,
                adversary_rbb_r2=float(max(0.0, latest_rbb)),
                catastrophic_error_rate=cat_rate,
                buried_core_cat_rate=float(extras.get("buried_core_cat_rate", 0.0)),
                antisymmetry_violation=float(extras.get("antisymmetry_violation", 0.0)),
                positive_effect_blindness=float(extras.get("positive_effect_blindness", 0.0)),
                scaffold_familiarity_gap=float(extras.get("scaffold_familiarity_gap", 0.0)),
                cross_assay_gap=float(extras.get("cross_assay_gap", 0.0)),
                missing_3d_structure_frac=float(extras.get("missing_3d_structure_frac", 0.0)),
                aleatoric_noise_floor_hit=bool(extras.get("aleatoric_noise_floor_hit", False)),
                overfit_flags=tuple(latest_overfit_flags),
            )
            ranked_sources = self.future_direction_head.rank_data_types(diag_exp)
            plan_uncon = self.future_direction_head.plan_unconstrained(diag_exp)
            future_dir_payload = {
                "diagnostics_signals": diag_exp.signal_vector(),
                "ranked_data_types": [r.to_dict() for r in ranked_sources],
                "unconstrained_plan": plan_uncon.to_dict(),
                "budgeted_plan": (
                    None
                    if self.future_budget_usd is None
                    else self.future_direction_head.plan_with_budget(diag_exp, float(self.future_budget_usd)).to_dict()
                ),
            }

        return HASARunReport(
            mission=self.mission,
            champion_name=None if champ_ev is None else champ_ev.proposal_name,
            champion_role=None if champ_ev is None else champ_ev.role,
            champion_eval=champ_ev,
            cycles_completed=len(self._directives),
            wall_seconds=time.perf_counter() - t0,
            cumulative_candidates_tested=int(self.gatekeeper.cumulative_candidates_tested),
            directives=list(self._directives),
            evaluations=list(self.gatekeeper.history),
            orthogonality_audits=list(self._orth_audits),
            crystal_name=None if self._best_crystal is None else self._best_crystal.name,
            fluid_name=None if self._best_fluid is None else self._best_fluid.name,
            stop_reason=stop_reason,
            hasa_version=HASA_VERSION,
            future_directions=future_dir_payload,
            prior_independent_shadow_name=(
                None
                if self.gatekeeper.prior_independent_shadow_proposal is None
                else self.gatekeeper.prior_independent_shadow_proposal.name
            ),
            active_doubt_events=list(self.gatekeeper.active_doubt_events),
            delivery_mode=self.delivery_mode,
            crystal_eval=self._crystal_eval,
            composite_eval=self._composite_eval,
            gpu_status=None if self.gpu_status is None else self.gpu_status.to_dict(),
            warnings=list(self._warnings),
            neural_residue_report=self._neural_residue_report,
        )

    def _run_paired_neural_residue_stage(self, *, cycle_idx: int) -> None:
        """Run paired Crystal + Bidirectional Neural Residue compression when enabled & GPU headroom allows.

        Default policy (`neural_residue_mode='auto'`, `delivery_mode='both'`):
          - Runs paired Crystal + Neural Residue automatically when a GPU with free VRAM and
            headroom is available, using the staged progressive-primitive ladder + adaptive
            GPU width shrinkage (Lean 4 IterativeNeuralResidueTheory Theorems 1-9).
          - Emits a clear warning and falls back cleanly to Crystal-only when GPU utilization
            or VRAM pressure is currently too high (or when PyTorch/GPU is unavailable).
          - Skips automatically in `'auto'` mode on binary `{0, 1}` targets or strict
            exact-antisymmetry/zero-self-bias protein state-potential missions.
        """
        self._warnings = []
        eff_mode = "off" if self.delivery_mode == "crystal_only" else self.neural_residue_mode
        if eff_mode == "off":
            self.gpu_status = assess_gpu_headroom(
                min_free_vram_mb=self.gpu_min_free_vram_mb,
                max_vram_used_frac=self.gpu_max_vram_used_frac,
                max_gpu_util_pct=self.gpu_max_util_pct,
                neural_residue_mode="off",
                emit_warning=False,
                _probe_override=self._gpu_probe_override,
            )
            return

        # Auto-guard: skip unstructured Gaussian neural residual when no ASA/Crystal worker is
        # configured (e.g. explicit `ParallelEKI_Only_NoASA` ablation arms, BUG-021), on binary
        # targets, or on strict antisymmetry / zero-self-bias protein state-potential missions.
        uniq_y = np.unique(self.y_train[np.isfinite(self.y_train)])
        is_binary = len(uniq_y) <= 2 and all(abs(u) <= 1e-12 or abs(u - 1.0) <= 1e-12 for u in uniq_y)
        if eff_mode == "auto" and (
            self.asa_worker is None
            or is_binary
            or self.mission.require_antisymmetry
            or self.mission.require_zero_self_bias
        ):
            self.gpu_status = assess_gpu_headroom(
                min_free_vram_mb=self.gpu_min_free_vram_mb,
                max_vram_used_frac=self.gpu_max_vram_used_frac,
                max_gpu_util_pct=self.gpu_max_util_pct,
                neural_residue_mode="off",
                emit_warning=False,
                _probe_override=self._gpu_probe_override,
            )
            return

        # Check GPU headroom & utilization (zero-torch probe!)
        self.gpu_status = assess_gpu_headroom(
            min_free_vram_mb=self.gpu_min_free_vram_mb,
            max_vram_used_frac=self.gpu_max_vram_used_frac,
            max_gpu_util_pct=self.gpu_max_util_pct,
            neural_residue_mode=eff_mode,
            emit_warning=True,
            _probe_override=self._gpu_probe_override,
        )
        if self.gpu_status.warning_message:
            self._warnings.append(self.gpu_status.warning_message)
        if not self.gpu_status.should_enable_neural_residue:
            return

        # Skip redundant neural training if existing Crystal already hits noise floor ceiling
        champ_ev = self.gatekeeper.champion_eval
        if (
            eff_mode == "auto"
            and champ_ev is not None
            and self._best_crystal is not None
            and champ_ev.confirm_r2 >= float(self.mission.noise_floor_r2_ceiling)
        ):
            return

        from .bidirectional_residual import BidirectionalConfig, BidirectionalResidualAbstractor

        cfg_kw: Dict[str, Any] = {
            "max_rounds": 4,
            "fluid_epochs_per_round": 75,
            "kraft_alpha": float(self.mission.kraft_alpha),
            "cat_threshold": float(self.mission.catastrophic_threshold),
            "progressive_primitive_ladder": bool(self.progressive_primitive_ladder),
            "adaptive_fluid_width": bool(self.adaptive_fluid_width),
            "adaptive_crystal_ridge": bool(self.adaptive_crystal_ridge),
            "device": self.gpu_status.device,
        }
        cfg_kw.update(self.neural_residue_config)
        # Enforce GPU guard device if caller did not explicitly pin device
        if "device" not in self.neural_residue_config:
            cfg_kw["device"] = self.gpu_status.device

        feat_names = None
        if self.asa_worker is not None and hasattr(self.asa_worker, "session"):
            feat_names = getattr(self.asa_worker.session, "feature_names", None)

        br = BidirectionalResidualAbstractor(
            self.X_train,
            self.y_train,
            self.X_screen,
            self.y_screen,
            self.X_confirm,
            self.y_confirm,
            groups_screen=self.groups_screen,
            feature_names=feat_names,
            config=BidirectionalConfig(**cfg_kw),
        )
        br_rep = br.fit()
        self._neural_residue_model = br
        self._neural_residue_report = br_rep.to_dict()

        # Register pure interpretable Crystal proposal AND Tier-3 Composite proposal through Tier-0 Gatekeeper!
        c_sc = br.predict_crystal(self.X_screen)
        c_cf = br.predict_crystal(self.X_confirm)
        c_sig_val = max(float(np.std(self.y_screen - c_sc)), 1e-4)
        c_prop = PillarProposal(
            name=f"Crystal_StagedResidual_c{cycle_idx}",
            role="2A_symbolic_asa",
            pred_screen=c_sc,
            pred_confirm=c_cf,
            sigma_screen=np.full(len(c_sc), c_sig_val, dtype=np.float64),
            sigma_confirm=np.full(len(c_cf), c_sig_val, dtype=np.float64),
            n_params=max(1, len(br.active_features)),
            struct_bits=float(sum(sp.struct_bits for sp in br.active_features)),
            n_candidates_searched=max(1, br.cumulative_candidates_tested),
            predictor_fn=br.predict_crystal,
            sigma_fn=lambda X_in, s=c_sig_val: np.full(len(np.atleast_2d(X_in)), s, dtype=np.float64),
            provenance={"source": "bidirectional_staged_crystal", "uses_eki": False},
        )
        ev_c = self.gatekeeper.evaluate_and_gate(c_prop, cycle_idx=cycle_idx)
        self._crystal_eval = ev_c
        if ev_c.accepted or self._best_crystal is None:
            self._best_crystal = c_prop
            if ev_c.accepted:
                self._accepted_pillars[c_prop.name] = c_prop
        else:
            # Prefer whichever Crystal has lower val_screen MSE
            cur_mse = float(np.mean((self.y_screen - np.asarray(self._best_crystal.pred_screen).ravel()) ** 2))
            new_mse = float(np.mean((self.y_screen - c_sc) ** 2))
            if new_mse < cur_mse - 1e-9:
                self._best_crystal = c_prop

        comp_prop = br.to_pillar_proposal(name="HASA_BidirectionalComposite", cycle_idx=cycle_idx)
        # Mark as first-principles internal residual (not external EKI prior) so EKI tax doesn't double-charge
        comp_prop.provenance["uses_eki"] = False
        ev_comp = self.gatekeeper.evaluate_and_gate(comp_prop, cycle_idx=cycle_idx)
        self._composite_eval = ev_comp
        if ev_comp.accepted:
            self._best_fluid = comp_prop
            self._accepted_pillars[comp_prop.name] = comp_prop

    @staticmethod
    def _sync_unstarted_asa_session(
        asa_worker: Optional[Any],
        pre: Any,
        *,
        X_tr_orig: np.ndarray,
        X_tr_pre: np.ndarray,
        X_sc_orig: np.ndarray,
        X_sc_pre: np.ndarray,
    ) -> None:
        """Align an unstarted `SymbolicASAWorker`'s inner `SANSession` when F46 preconditioning
        activates so training, screening, confirmation, and inference share one feature space."""
        sess = getattr(asa_worker, "session", None)
        if sess is None or not isinstance(sess, SANSession):
            return
        if int(getattr(sess, "round_idx", 0)) != 0 or len(getattr(sess, "active_features", ())) > 0:
            return
        if sess.X_train.shape != X_tr_orig.shape or not np.allclose(sess.X_train, X_tr_orig, rtol=1e-7, atol=1e-9):
            return

        sess.X_train = X_tr_pre.copy()
        if sess.X_val.shape == X_sc_orig.shape and np.allclose(sess.X_val, X_sc_orig, rtol=1e-7, atol=1e-9):
            sess.X_val = X_sc_pre.copy()
        else:
            sess.X_val = pre.transform(sess.X_val)

        sess._train_col_medians = (
            np.median(sess.X_train, axis=0)
            if len(sess.X_train)
            else np.zeros(sess.n_features, dtype=np.float64)
        )
        sess._feature_scales.clear()
        sess._col_cache_tr.clear()
        sess._col_cache_va.clear()
        sess._train_pos_floors = []
        sess._train_is_continuous = []
        sess._train_hinge_knots = []
        for j in range(sess.n_features):
            col_j = sess.X_train[:, j]
            mn = float(np.min(col_j))
            sd = float(np.std(col_j))
            sess._train_is_continuous.append(int(len(np.unique(np.round(col_j, 6)))) > 12)
            sess._train_pos_floors.append(max(1e-12, 0.01 * mn) if (mn > 0.0 and sd > 1e-8) else None)
            if sd > 1e-8:
                qs = np.quantile(col_j, [0.25, 0.50, 0.75])
                sess._train_hinge_knots.append(tuple(sorted({round(float(q), 3) for q in qs})))
            else:
                sess._train_hinge_knots.append(())
        sess._correlated_pairs_cache = sess._discover_train_correlated_pairs()
        sess._refit_model()
        sess.checkpoint("init")

    def _precondition_X(self, X: Any) -> np.ndarray:
        """Apply the train-fitted F46 background hypersphere preconditioner exactly once when active."""
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.f46_preconditioner is not None and self.f46_preconditioner.is_active:
            return self.f46_preconditioner.transform(X2)
        return X2

    def evaluate_locked_vault(
        self,
        vault_name: str,
        X_test: np.ndarray,
        y_test: np.ndarray,
        *,
        groups_test: Optional[np.ndarray] = None,
        familiarity_mask_test: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Delegate read-only untouched test evaluation to Tier 0 Gatekeeper."""
        X_test_ready = self._precondition_X(X_test)
        return self.gatekeeper.evaluate_locked_vault(
            vault_name,
            X_test_ready,
            y_test,
            groups_test=groups_test,
            familiarity_mask_test=familiarity_mask_test,
        )

    def _predict_crystal_ready(self, X2: np.ndarray) -> "Prediction":
        from san.core.types import Prediction, UncertaintyEstimate

        if self._neural_residue_model is not None:
            fc = self._neural_residue_model.predict_crystal(X2)
            sig_val = max(float(getattr(self._neural_residue_model, "_crystal_resid_std", 1e-4)), 1e-4)
            return Prediction(
                mean=fc,
                uncertainty=UncertaintyEstimate(total_std=np.full(len(X2), sig_val, dtype=np.float64)),
                metadata={"model_variant": "crystal_only", "n_crystal_features": len(self._neural_residue_model.active_features)},
            )
        c_prop = self._best_crystal or self.gatekeeper.prior_independent_shadow_proposal or self.gatekeeper.champion_proposal
        if c_prop is None or c_prop.predictor_fn is None:
            mean = np.full(len(X2), float(np.mean(self.y_train)), dtype=np.float64)
            sig = np.full(len(X2), max(float(np.std(self.y_train)), 1e-4), dtype=np.float64)
            return Prediction(mean=mean, uncertainty=UncertaintyEstimate(total_std=sig), metadata={"model_variant": "crystal_only"})
        mean = _pred_mean(c_prop.predictor_fn(X2))
        unc = None
        if c_prop.sigma_fn is not None:
            sig = np.maximum(np.asarray(c_prop.sigma_fn(X2), dtype=np.float64).ravel(), 1e-4)
            unc = UncertaintyEstimate(total_std=sig)
        return Prediction(
            mean=mean,
            uncertainty=unc,
            metadata={"model_variant": "crystal_only", "crystal_name": c_prop.name},
        )

    def _predict_composite_ready(self, X2: np.ndarray) -> "Prediction":
        from san.core.types import Prediction, UncertaintyEstimate

        champ = self.gatekeeper.champion_proposal
        if champ is None or champ.predictor_fn is None:
            return self._predict_crystal_ready(X2)
        mean = _pred_mean(champ.predictor_fn(X2))
        unc = None
        if champ.sigma_fn is not None:
            sig = np.maximum(np.asarray(champ.sigma_fn(X2), dtype=np.float64).ravel(), 1e-4)
            unc = UncertaintyEstimate(total_std=sig)
        return Prediction(
            mean=mean,
            uncertainty=unc,
            metadata={"model_variant": "composite", "champion_name": champ.name, "role": champ.role},
        )

    def _predict_components_ready(self, X2: np.ndarray) -> Dict[str, Any]:
        if self._neural_residue_model is not None:
            y_tot, y_c, y_f = self._neural_residue_model.predict_components(X2)
            champ = self.gatekeeper.champion_proposal
            # If Tier 0 kept pure Crystal (or rejected the composite), respect Tier-0's verdict!
            if champ is None or champ.role == "2A_symbolic_asa":
                y_c_ch = (
                    _pred_mean(champ.predictor_fn(X2))
                    if (champ is not None and champ.predictor_fn is not None)
                    else y_c
                )
                return {
                    "y_total": y_c_ch,
                    "y_crystal": y_c_ch,
                    "y_fluid": np.zeros_like(y_c_ch),
                    "fluid_alpha": 0.0,
                    "fluid_retained": False,
                }
            return {
                "y_total": y_tot,
                "y_crystal": y_c,
                "y_fluid": y_f,
                "fluid_alpha": float(self._neural_residue_model._fluid.alpha_active),
                "fluid_retained": bool(self._neural_residue_model._fluid.retained),
            }
        pc = self._predict_crystal_ready(X2).mean
        pt = self._predict_composite_ready(X2).mean
        pf = pt - pc
        has_fluid = bool(np.max(np.abs(pf)) > 1e-10) if len(pf) > 0 else False
        return {
            "y_total": pt,
            "y_crystal": pc,
            "y_fluid": pf,
            "fluid_alpha": 1.0 if has_fluid else 0.0,
            "fluid_retained": has_fluid,
        }

    def predict_crystal(self, X: Any) -> "Prediction":
        """Predict using ONLY the interpretable symbolic Crystal model (zero neural black box)."""
        return self._predict_crystal_ready(self._precondition_X(X))

    def predict_composite(self, X: Any) -> "Prediction":
        """Predict using the Tier-0 accepted Composite / Champion model (Crystal + alpha* Fluid)."""
        return self._predict_composite_ready(self._precondition_X(X))

    def predict_components(self, X: Any) -> Dict[str, Any]:
        """Return exact paired `(y_total, y_crystal, y_fluid)` decomposition per input row."""
        return self._predict_components_ready(self._precondition_X(X))

    def predict(self, X: Any, *, mode: Optional[str] = None) -> "Prediction":
        """Pure `san.core.Predictor` interface honoring `delivery_mode` (`both`|`crystal_only`|`composite`)."""
        from san.core.types import Prediction

        X2 = self._precondition_X(X)
        eff = str(self.delivery_mode if mode is None else mode).strip().lower()
        if eff == "crystal_only":
            return self._predict_crystal_ready(X2)
        if eff == "composite":
            return self._predict_composite_ready(X2)
        # Default "both": deliver Composite mean + exact Crystal & Fluid decomposition in metadata!
        comp = self._predict_composite_ready(X2)
        parts = self._predict_components_ready(X2)
        meta = dict(comp.metadata or {})
        meta.update({
            "delivery_mode": "both",
            "crystal_mean": parts["y_crystal"],
            "fluid_residual": parts["y_fluid"],
            "fluid_alpha": float(parts["fluid_alpha"]),
            "fluid_retained": bool(parts["fluid_retained"]),
        })
        return Prediction(mean=comp.mean, uncertainty=comp.uncertainty, probs=comp.probs, metadata=meta)

    def get_rules(self) -> List[Any]:
        """Return accepted symbolic rules from the active Crystal representation (`san.core.HasRules`)."""
        if self._neural_residue_model is not None and len(self._neural_residue_model.active_features) > 0:
            return list(self._neural_residue_model.get_rules())
        sess = getattr(self.asa_worker, "session", None)
        if sess is not None and hasattr(sess, "get_rules"):
            return list(sess.get_rules())
        return []
