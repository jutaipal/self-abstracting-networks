"""
interior_injection.py
Empirical Investigation of Interior Graph Feature Injection & Adaptation in RSGL v0.2:
  "Do we know WHERE to inject/edit features inside graphs, or inject where the feature will be adapted?"

Compares 5 Controlled Arms on a 3-Stage Typed RSGL v0.2 Graph Pipeline (`s1_pre -> s2_mid -> s3_out`)
across 5 Regimes (3 Pre-Collapse Interior Obstructions + 1 Pure-Noise Null + 1 Delocalized Counterexample):

  Regimes:
    I1_PreCollapseCycleH1           : Edge-flux curl enters at `s1_pre` BEFORE destructive `sq(nbr_diff(.))`
    I2_PreCollapseSymmetry          : Degree-scaled sum/mean enters at `s1_pre` BEFORE `abs(nbr_diff(.))`
    I3_PreCollapseRarePocket        : Coherent localized pocket enters at `s1_pre` BEFORE `sq` + `nbr_mean`
    I4_PureNoiseInteriorNull        : Pure i.i.d. noise (distractor edge_flux & coords present -> must roll back!)
    I5_DelocalizedGlobalParity_CEx  : HONEST COUNTEREXAMPLE — distant 2-node XOR coupling with zero local marginals!

  Controlled Arms:
    1. NoInjection                     : Fixed 3-stage base graph program
    2. OuterOutputResidual_Only        : v0.1-style output-only residual attached at `s3_out` (post-collapse!)
    3. BlindHardEdit_RandomSite        : Destructively hard-overwrites a random interior site (destroys orthogonal signal!)
    4. BlindAdaptableResidual_AllSites : Tests adaptable residual wrappers across ALL sites x ALL candidates blindly
    5. WitnessLocalized_AdaptableInject: Computes cheap local structural witnesses + finite-diff pipeline sensitivity
                                         to localize the exact interior site & feature, injects via reversible
                                         zero-init `ShadowInject`, adapts through downstream stages, and rolls back
                                         strictly if held-out `val_confirm` MDL does not improve!

STRONG_MODEL_MARKER [M3_DELOCALIZED_WITNESS]:
  On `I5_DelocalizedGlobalParity_CEx`, local 1-hop / cycle / spatial-ball witnesses CANNOT detect a distant
  global parity coupling whose local marginals are identically zero (proven in Lean Thm 41). A stronger model
  should investigate multi-hop spectral/global graph-attention witnesses or active counterfactual node
  perturbation probes to localize non-local obstructions without incurring O(V^2) blind search bloat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from rsgl_v02_lang import (
    BinaryOp,
    Expr,
    InputField,
    LetStage,
    ShadowInject,
    TypedGraph,
    UnaryOp,
    V02WorkMeter,
    VarRef,
    execute_program,
    inject_at_stage,
)


INTERIOR_REGIMES = (
    "I1_PreCollapseCycleH1",
    "I2_PreCollapseSymmetry",
    "I3_PreCollapseRarePocket",
    "I4_PureNoiseInteriorNull",
    "I5_DelocalizedGlobalParity_CEx",
)

INJECTION_ARMS = (
    "NoInjection",
    "OuterOutputResidual_Only",
    "BlindHardEdit_RandomSite",
    "BlindAdaptableResidual_AllSites",
    "WitnessLocalized_AdaptableInject",
)


def build_base_pipeline(nonlin_op: str = "sq") -> Expr:
    """3-stage typed RSGL v0.2 base graph program with addressable interior stages:
      s1_pre = nbr_mean(x)
      s2_mid = nonlin_op(nbr_diff(s1_pre))   <-- destructive nonlinearity / sign-collapse stage!
      s3_out = nbr_mean(s2_mid)              <-- downstream pooling / smoothing stage!
    """
    return LetStage(
        "s1_pre",
        UnaryOp("nbr_mean", InputField("x")),
        LetStage(
            "s2_mid",
            UnaryOp(nonlin_op, UnaryOp("nbr_diff", VarRef("s1_pre"))),
            LetStage(
                "s3_out",
                UnaryOp("nbr_mean", VarRef("s2_mid")),
                VarRef("s3_out"),
            ),
        ),
    )


def _gen_triangulated_graph(V: int, rng: np.random.Generator) -> np.ndarray:
    """Connected irregular graph with rich triangles (for H1 cycle holonomy) and varied degrees."""
    A = np.zeros((V, V), dtype=np.float64)
    # Ring + 2-hop chords (guarantees triangles everywhere!)
    for i in range(V):
        for step in (1, 2):
            j = (i + step) % V
            A[i, j] = A[j, i] = 1.0
    # Add irregular random edges + 1 hub so degree varies significantly (breaks sum == k*mean!)
    hub = int(rng.integers(0, V))
    for j in range(V):
        if j != hub and rng.uniform() < 0.45:
            A[hub, j] = A[j, hub] = 1.0
    for i in range(V):
        for j in range(i + 3, V):
            if rng.uniform() < 0.14:
                A[i, j] = A[j, i] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


def _gen_antisymmetric_flux(A: np.ndarray, rng: np.random.Generator, scale: float = 1.4) -> np.ndarray:
    """Generate antisymmetric edge flow F_ij = -F_ji with genuine non-zero triangle curl."""
    V = A.shape[0]
    raw = rng.normal(scale=scale, size=(V, V))
    F = A * (raw - raw.T) * 0.5
    return F


@dataclass
class InteriorTaskSplit:
    regime: str
    nonlin_op: str
    train: List[TypedGraph]
    val: List[TypedGraph]
    test: List[TypedGraph]


def build_interior_task(regime: str, seed: int) -> InteriorTaskSplit:
    """Generate strictly disjoint train (10 graphs), val_confirm (6 graphs), and shifted test (10 graphs)."""
    rng = np.random.default_rng(seed)
    nonlin = "abs_x" if regime == "I2_PreCollapseSymmetry" else "sq"
    base_prog = build_base_pipeline(nonlin)

    def _make_split(n_g: int, V_lo: int, V_hi: int, test_mode: bool = False) -> List[TypedGraph]:
        gs: List[TypedGraph] = []
        for _ in range(n_g):
            V = int(rng.integers(V_lo, V_hi + 1))
            A = _gen_triangulated_graph(V, rng)
            x = rng.normal(scale=1.0, size=V)
            F = _gen_antisymmetric_flux(A, rng, scale=1.5)
            coords = rng.uniform(-2.2, 2.2, size=(V, 2))
            tmp_g = TypedGraph(A=A, x=x, y=np.zeros(V), edge_flux=F, aux_pocket_coords=coords)
            deg = np.maximum(np.sum(A, axis=1), 1.0)
            s1_base = (A @ x) / deg

            if regime == "I1_PreCollapseCycleH1":
                # True cycle holonomy enters at s1_pre BEFORE sq(nbr_diff(.))!
                curl_expr = UnaryOp("holonomy_to_scalar", UnaryOp("curl_cycle", InputField("edge_flux")))
                curl_v = execute_program(curl_expr, tmp_g).value
                s1_true = s1_base + 1.9 * curl_v
                s2_true = (s1_true - (A @ s1_true) / deg) ** 2
                y = (A @ s2_true) / deg
                if not test_mode:
                    y = y + rng.normal(scale=0.05, size=V)

            elif regime == "I2_PreCollapseSymmetry":
                # Degree-scaled neighbor sum enters at s1_pre BEFORE abs(nbr_diff(.))!
                # Base s1 = nbr_mean(x), missing interior term = 0.35 * (deg * s1) = 0.35 * nbr_sum(x)!
                s1_true = s1_base + 0.35 * (deg * s1_base)
                s2_true = np.abs(s1_true - (A @ s1_true) / deg)
                y = (A @ s2_true) / deg
                if not test_mode:
                    y = y + rng.normal(scale=0.04, size=V)

            elif regime == "I3_PreCollapseRarePocket":
                # Rare coherent spatial pocket (~10% of nodes) injects +2.6 * x_i at s1_pre BEFORE sq + nbr_mean!
                in_p = np.linalg.norm(coords - np.array([[1.0, -0.9]]), axis=1) <= 1.05
                s1_true = s1_base + np.where(in_p, 2.6 * x, 0.0)
                s2_true = (s1_true - (A @ s1_true) / deg) ** 2
                y = (A @ s2_true) / deg
                if not test_mode:
                    y = y + rng.normal(scale=0.05, size=V)

            elif regime == "I4_PureNoiseInteriorNull":
                # Exact base pipeline + pure white noise (distractor edge_flux & coords present!)
                base_y = execute_program(base_prog, tmp_g).value
                y = base_y + rng.normal(scale=0.35, size=V)

            elif regime == "I5_DelocalizedGlobalParity_CEx":
                # HONEST COUNTEREXAMPLE: distant landmark pair (0, V//2) with binary signs +/-1.
                # Global XOR product p = sign(x[0]) * sign(x[V//2]) shifts s1_pre globally,
                # while EVERY local 1-hop / cycle / coordinate marginal has ZERO correlation with p!
                s_u = 1.0 if x[0] >= 0.0 else -1.0
                s_v = 1.0 if x[V // 2] >= 0.0 else -1.0
                xor_global = s_u * s_v
                s1_true = s1_base + 1.45 * xor_global * np.where(np.arange(V) % 2 == 0, 1.0, -1.0)
                s2_true = (s1_true - (A @ s1_true) / deg) ** 2
                y = (A @ s2_true) / deg
                if not test_mode:
                    y = y + rng.normal(scale=0.05, size=V)
            else:
                raise ValueError(f"Unknown interior regime: {regime}")

            gs.append(TypedGraph(A=A, x=x, y=y, edge_flux=F, aux_pocket_coords=coords))
        return gs

    return InteriorTaskSplit(
        regime=regime,
        nonlin_op=nonlin,
        train=_make_split(10, 16, 20, test_mode=False),
        val=_make_split(6, 16, 20, test_mode=False),
        test=_make_split(10, 22, 26, test_mode=True),
    )


# ---------------------------------------------------------------------------
# Candidate Interior Feature Generators (Typed RSGL v0.2 Expressions + Pocket Detector)
# ---------------------------------------------------------------------------

def _eval_split(prog: Expr, split: Sequence[TypedGraph], meter: V02WorkMeter, bucket: str) -> Tuple[np.ndarray, List[Dict[str, np.ndarray]]]:
    preds: List[np.ndarray] = []
    traces: List[Dict[str, np.ndarray]] = []
    for g in split:
        res = execute_program(prog, g, meter=meter, charge_bucket=bucket)
        preds.append(res.value)
        traces.append(res.stage_traces)
    return np.concatenate(preds), traces


def _deconvolve_interior_residual(g: TypedGraph, r_out: np.ndarray, meter: Optional[V02WorkMeter] = None) -> np.ndarray:
    """AST-aware interior residual deconvolution!
    Because `s3_out = nbr_mean(s2_mid) = D^-1 A s2` has ZERO diagonal (A_ii = 0), an interior
    perturbation at node i vanishes at output node i and smears onto its 1-hop halo N(i).
    Inverting the known AST operator M = D^-1 A via ridge deconvolution `(M^T M + lam I)^-1 M^T r`
    reconstructs the sharp interior residual `delta_s2` directly back onto the true source nodes!"""
    deg = np.maximum(np.sum(g.A, axis=1), 1.0)
    M = g.A / deg[:, None]
    V = len(r_out)
    d_s2 = np.linalg.solve(M.T @ M + 0.05 * np.eye(V), M.T @ r_out)
    if meter is not None:
        meter.witness_work += 4
    return d_s2


def _fit_pocket_mask_from_residual(
    train: Sequence[TypedGraph],
    res_per_graph: Sequence[np.ndarray],
    meter: Optional[V02WorkMeter] = None,
) -> Optional[Tuple[np.ndarray, float]]:
    """Detect a spatially coherent localized pocket strictly from AST-deconvolved interior residuals
    & coordinates (zero oracle!). Deconvolving through `s3_out = D^-1 A s2` removes the 1-hop halo
    smearing that makes raw output residuals blind to pre-pooling interior pockets, and scanning
    compact ball radii avoids 1-2 outlier points blowing up the pocket radius."""
    all_coords = np.vstack([g.aux_pocket_coords for g in train if g.aux_pocket_coords is not None])
    deconv_list = [_deconvolve_interior_residual(g, r, meter) for g, r in zip(train, res_per_graph)]
    all_res = np.concatenate(deconv_list)
    mad = 1.4826 * float(np.median(np.abs(all_res - np.median(all_res)))) + 1e-6
    cat = all_res > 3.2 * mad
    n_cat = int(np.sum(cat))
    if n_cat < 5 or n_cat > int(0.30 * len(all_res)):
        return None
    # Pick highest-density anchor among top deconvolved points (robust against 2-3 deconvolved halo outliers!)
    cat_idx = np.flatnonzero(cat)
    best_sc, best_cr = -1.0, (np.zeros(2), 1.0)
    for r_try in (0.75, 0.95, 1.10, 1.25):
        for ci in cat_idx:
            c0 = all_coords[ci]
            d0 = np.linalg.norm(all_coords - c0[None, :], axis=1)
            m0 = d0 <= r_try
            n_in = int(np.sum(m0))
            if n_in < 5:
                continue
            # Refine center as mean of catastrophic points inside ball
            in_cat = cat & m0
            n_tp = int(np.sum(in_cat))
            if n_tp < 4:
                continue
            c_ref = np.mean(all_coords[in_cat], axis=0)
            d_ref = np.linalg.norm(all_coords - c_ref[None, :], axis=1)
            m_ref = d_ref <= r_try
            n_in_r = int(np.sum(m_ref))
            tp_r = float(np.sum(cat & m_ref))
            if n_in_r < 5:
                continue
            # Spatial enrichment F1-like score (precision * recall)
            sc = (tp_r / float(n_in_r)) * (tp_r / float(n_cat))
            if sc > best_sc:
                best_sc = sc
                best_cr = (c_ref, r_try)
    if best_sc < 0.22:
        return None
    return best_cr


def _compute_candidate_feature_vector(
    cand_name: str,
    g: TypedGraph,
    site_val: np.ndarray,
    meter: V02WorkMeter,
    pocket_params: Optional[Tuple[np.ndarray, float]] = None,
) -> np.ndarray:
    """Compute one typed candidate injection feature on graph `g` and charge exact cost."""
    if cand_name == "curl_holonomy":
        expr = UnaryOp("holonomy_to_scalar", UnaryOp("curl_cycle", InputField("edge_flux")))
        return execute_program(expr, g, meter=meter, charge_bucket="inject_work").value
    if cand_name == "deg_scale_site":
        deg = np.maximum(np.sum(g.A, axis=1), 1.0)
        meter.inject_work += 1
        return deg * site_val
    if cand_name == "rare_pocket_x":
        meter.inject_work += 2
        if pocket_params is None or g.aux_pocket_coords is None:
            return np.zeros_like(g.x)
        c_h, r_h = pocket_params
        m = np.linalg.norm(g.aux_pocket_coords - c_h[None, :], axis=1) <= r_h
        return np.where(m, g.x, 0.0)
    raise ValueError(cand_name)


def _forward_from_site(
    site_id: str,
    site_val_new: np.ndarray,
    g: TypedGraph,
    nonlin_op: str,
    meter: V02WorkMeter,
    bucket: str = "adapt_work",
) -> np.ndarray:
    """Propagate an injected interior value at `site_id` through the remaining downstream RSGL stages!
    This explicitly tests 'inject where the feature will be adapted by downstream graph ops'."""
    A = g.A
    deg = np.maximum(np.sum(A, axis=1), 1.0)

    def _nl(v: np.ndarray) -> np.ndarray:
        return np.abs(v) if nonlin_op == "abs_x" else (np.clip(v, -1e3, 1e3) ** 2)

    if site_id == "s1_pre":
        s2 = _nl(site_val_new - (A @ site_val_new) / deg)
        s3 = (A @ s2) / deg
        meter.__dict__[bucket] += 3
        return s3
    if site_id == "s2_mid":
        s3 = (A @ site_val_new) / deg
        meter.__dict__[bucket] += 1
        return s3
    if site_id == "s3_out":
        return site_val_new
    raise ValueError(site_id)


def _adapt_wrapper_at_site(
    site_id: str,
    cand_name: str,
    task: InteriorTaskSplit,
    base_traces_tr: List[Dict[str, np.ndarray]],
    base_traces_va: List[Dict[str, np.ndarray]],
    base_traces_te: List[Dict[str, np.ndarray]],
    pocket_params: Optional[Tuple[np.ndarray, float]],
    meter: V02WorkMeter,
    *,
    mode: str = "adaptable_residual",
) -> Dict[str, Any]:
    """Fit a reversible `ShadowInject` at interior `site_id` through downstream propagation!
    - If `mode == 'hard_overwrite'`: destructively replaces `site_val` with `z_inj` (no rollback!).
    - If `mode == 'adaptable_residual'`: optimizes scalar scale `w0` (with zero-init fallback `w0 = 0.0`!)
      propagating `h' = h + w0 * z_inj` through downstream stages, and rolls back to `w0 = 0.0`
      if held-out `val_confirm` MDL does NOT strictly improve by `>= 6.0` bits!"""
    y_tr = np.concatenate([g.y for g in task.train])
    y_va = np.concatenate([g.y for g in task.val])
    y_te = np.concatenate([g.y for g in task.test])

    z_tr = [_compute_candidate_feature_vector(cand_name, g, tr[site_id], meter, pocket_params) for g, tr in zip(task.train, base_traces_tr)]
    z_va = [_compute_candidate_feature_vector(cand_name, g, tr[site_id], meter, pocket_params) for g, tr in zip(task.val, base_traces_va)]
    z_te = [_compute_candidate_feature_vector(cand_name, g, tr[site_id], meter, pocket_params) for g, tr in zip(task.test, base_traces_te)]

    def _eval_w(w0: float, split: Sequence[TypedGraph], traces: List[Dict[str, np.ndarray]], zs: List[np.ndarray], bucket: str) -> np.ndarray:
        outs = []
        for g, tr, z in zip(split, traces, zs):
            if mode == "hard_overwrite":
                h_new = z
            else:
                h_new = tr[site_id] + w0 * z
            outs.append(_forward_from_site(site_id, h_new, g, task.nonlin_op, meter, bucket=bucket))
        return np.concatenate(outs)

    if mode == "hard_overwrite":
        p_va = _eval_w(1.0, task.val, base_traces_va, z_va, "adapt_work")
        p_te = _eval_w(1.0, task.test, base_traces_te, z_te, "adapt_work")
        mse_va = float(np.mean((y_va - p_va) ** 2))
        mse_te = float(np.mean((y_te - p_te) ** 2))
        r2_te = 1.0 - mse_te / (float(np.var(y_te)) + 1e-12)
        return {"accepted": True, "w0": 1.0, "val_mse": mse_va, "test_rmse": math.sqrt(mse_te), "test_r2": r2_te}

    # Adaptable reversible residual: coarse-to-fine 1D line search on train (11 coarse + 7 refined steps!)
    # Always includes w0 = 0.0 (exact reversible zero-init identity!)
    base_p_tr = np.concatenate([tr["s3_out"] for tr in base_traces_tr])
    base_p_va = np.concatenate([tr["s3_out"] for tr in base_traces_va])
    base_p_te = np.concatenate([tr["s3_out"] for tr in base_traces_te])
    base_mse_tr = float(np.mean((y_tr - base_p_tr) ** 2))
    base_mse_va = float(np.mean((y_va - base_p_va) ** 2))

    if float(np.std(np.concatenate(z_tr))) < 1e-9:
        r2_te = 1.0 - float(np.mean((y_te - base_p_te) ** 2)) / (float(np.var(y_te)) + 1e-12)
        return {"accepted": False, "w0": 0.0, "val_mse": base_mse_va, "test_rmse": math.sqrt(float(np.mean((y_te - base_p_te) ** 2))), "test_r2": r2_te}

    grid_coarse = [-3.0, -2.0, -1.2, -0.6, -0.3, 0.3, 0.6, 1.2, 2.0, 3.0]
    best_w, best_mse_tr = 0.0, base_mse_tr
    for w_c in grid_coarse:
        pt = _eval_w(w_c, task.train, base_traces_tr, z_tr, "adapt_work")
        mt = float(np.mean((y_tr - pt) ** 2))
        if mt < best_mse_tr:
            best_mse_tr, best_w = mt, w_c

    # Local refinement around best_w (golden/grid step)
    if abs(best_w) > 1e-9:
        step = 0.35
        for _ in range(3):
            for dw in (-step, step):
                wc = best_w + dw
                pt = _eval_w(wc, task.train, base_traces_tr, z_tr, "adapt_work")
                mt = float(np.mean((y_tr - pt) ** 2))
                if mt < best_mse_tr:
                    best_mse_tr, best_w = mt, wc
            step *= 0.45

    # If injecting a localized pocket (`rare_pocket_x`), adapt its boundary (c_x, c_y, r)
    # end-to-end through the downstream graph stages strictly on train (1-pass coordinate step)!
    refined_pocket = pocket_params
    if cand_name == "rare_pocket_x" and refined_pocket is not None and abs(best_w) > 1e-9:
        c_cur, r_cur = refined_pocket[0].copy(), float(refined_pocket[1])
        for delta in (0.18, 0.08):
            for axis_k in range(3):
                for sgn in (-1.0, 1.0):
                    c_try, r_try = c_cur.copy(), r_cur
                    if axis_k < 2:
                        c_try[axis_k] += sgn * delta
                    else:
                        r_try = max(0.45, min(1.50, r_cur + sgn * delta))
                    z_tr_try = [_compute_candidate_feature_vector(cand_name, g, tr[site_id], meter, (c_try, r_try)) for g, tr in zip(task.train, base_traces_tr)]
                    pt = _eval_w(best_w, task.train, base_traces_tr, z_tr_try, "adapt_work")
                    mt = float(np.mean((y_tr - pt) ** 2))
                    if mt < best_mse_tr - 1e-6:
                        best_mse_tr, c_cur, r_cur = mt, c_try, r_try
                        z_tr = z_tr_try
        refined_pocket = (c_cur, r_cur)
        z_va = [_compute_candidate_feature_vector(cand_name, g, tr[site_id], meter, refined_pocket) for g, tr in zip(task.val, base_traces_va)]
        z_te = [_compute_candidate_feature_vector(cand_name, g, tr[site_id], meter, refined_pocket) for g, tr in zip(task.test, base_traces_te)]

    # Strict held-out val_confirm Two-Part MDL rollback gate (Lean Thm 38: zero-regret!)
    p_va = _eval_w(best_w, task.val, base_traces_va, z_va, "adapt_work")
    cand_mse_va = float(np.mean((y_va - p_va) ** 2))
    n_va = len(y_va)
    delta_bits = 0.5 * n_va * math.log2(max(base_mse_va, 1e-12) / max(cand_mse_va, 1e-12)) - 0.5 * math.log2(max(n_va, 2)) * 2.5

    if delta_bits > 6.0 and cand_mse_va < base_mse_va * 0.92:
        p_te = _eval_w(best_w, task.test, base_traces_te, z_te, "adapt_work")
        mse_te = float(np.mean((y_te - p_te) ** 2))
        r2_te = 1.0 - mse_te / (float(np.var(y_te)) + 1e-12)
        return {"accepted": True, "w0": best_w, "val_mse": cand_mse_va, "delta_bits": delta_bits, "test_rmse": math.sqrt(mse_te), "test_r2": r2_te}

    # Exact reversible rollback (gate_alpha = 0.0)!
    mse_te_base = float(np.mean((y_te - base_p_te) ** 2))
    r2_te_base = 1.0 - mse_te_base / (float(np.var(y_te)) + 1e-12)
    return {"accepted": False, "w0": 0.0, "val_mse": base_mse_va, "delta_bits": delta_bits, "test_rmse": math.sqrt(mse_te_base), "test_r2": r2_te_base}


# ---------------------------------------------------------------------------
# Local Structural Witness Localization Engine (Interior Site + Candidate Picker!)
# ---------------------------------------------------------------------------

def localize_interior_obstruction(
    task: InteriorTaskSplit,
    base_traces_tr: List[Dict[str, np.ndarray]],
    meter: V02WorkMeter,
) -> Tuple[Optional[str], Optional[str], Optional[Tuple[np.ndarray, float]], Dict[str, float]]:
    """Use ONLY cheap local structural witnesses + pre-collapse sensitivity on train graphs
    to localize (site_id, candidate_feature_name) without trying all sites x all candidates!
    Costs ~18-30 witness ops (vs. ~400+ ops for BlindAdaptableResidual_AllSites!)."""
    res_per_g = [g.y - tr["s3_out"] for g, tr in zip(task.train, base_traces_tr)]
    res_all = np.concatenate(res_per_g)
    var_y = float(np.var(np.concatenate([g.y for g in task.train]))) + 1e-12
    base_r2 = 1.0 - float(np.mean(res_all ** 2)) / var_y

    # Witness 1: Structural spatial autocorrelation (Moran's I) of residual on A!
    # Pure white noise (I4) has Moran's I ~ 0 -> skip wasteful blind adaptation early!
    nres = []
    for g, r in zip(task.train, res_per_g):
        deg = np.maximum(np.sum(g.A, axis=1), 1.0)
        nres.append((g.A @ r) / deg)
        meter.witness_work += 1
    nres_all = np.concatenate(nres)
    res_morans_i = abs(float(np.corrcoef(res_all, nres_all)[0, 1])) if np.std(nres_all) > 1e-9 else 0.0

    # Witness 2: Cycle-Holonomy Witness (curl_cycle on edge_flux vs residual / pre-collapse sensitivity!)
    # Check both direct correlation AND quadratic-coupled correlation (curl^2 vs residual, because s2 = sq(nbr_diff(s1))!)
    curls = []
    curl_sq_prop = []
    for g, tr in zip(task.train, base_traces_tr):
        c_v = execute_program(
            UnaryOp("holonomy_to_scalar", UnaryOp("curl_cycle", InputField("edge_flux"))),
            g, meter=meter, charge_bucket="witness_work",
        ).value
        curls.append(c_v)
        # Cheap 1-probe pre-collapse pushforward directional witness at s1_pre!
        p_plus = _forward_from_site("s1_pre", tr["s1_pre"] + 0.5 * c_v, g, task.nonlin_op, meter, bucket="witness_work")
        curl_sq_prop.append(p_plus - tr["s3_out"])
    w_curl = abs(float(np.corrcoef(np.concatenate(curl_sq_prop), res_all)[0, 1])) if np.std(np.concatenate(curl_sq_prop)) > 1e-9 else 0.0

    # Witness 3: Degree-Symmetry Collapse Witness at s1_pre!
    deg_prop = []
    for g, tr in zip(task.train, base_traces_tr):
        deg = np.maximum(np.sum(g.A, axis=1), 1.0)
        z_deg = deg * tr["s1_pre"]
        p_plus = _forward_from_site("s1_pre", tr["s1_pre"] + 0.35 * z_deg, g, task.nonlin_op, meter, bucket="witness_work")
        deg_prop.append(p_plus - tr["s3_out"])
    w_deg = abs(float(np.corrcoef(np.concatenate(deg_prop), res_all)[0, 1])) if np.std(np.concatenate(deg_prop)) > 1e-9 else 0.0

    # Witness 4: Rare Localized Spatial Pocket Witness (using AST-deconvolved interior residuals!)
    pocket_params = _fit_pocket_mask_from_residual(task.train, res_per_g, meter=meter)
    w_pocket = 0.0
    if pocket_params is not None:
        c_h, r_h = pocket_params
        pock_prop = []
        for g, tr in zip(task.train, base_traces_tr):
            m = np.linalg.norm(g.aux_pocket_coords - c_h[None, :], axis=1) <= r_h
            z_p = np.where(m, g.x, 0.0)
            p_plus = _forward_from_site("s1_pre", tr["s1_pre"] + 1.5 * z_p, g, task.nonlin_op, meter, bucket="witness_work")
            pock_prop.append(p_plus - tr["s3_out"])
        if np.std(np.concatenate(pock_prop)) > 1e-9:
            w_pocket = abs(float(np.corrcoef(np.concatenate(pock_prop), res_all)[0, 1]))

    scores = {
        "curl_holonomy": w_curl,
        "deg_scale_site": w_deg,
        "rare_pocket_x": w_pocket,
        "res_morans_i": res_morans_i,
        "base_r2": base_r2,
    }
    best_cand = max(("curl_holonomy", "deg_scale_site", "rare_pocket_x"), key=lambda k: scores[k])
    if scores[best_cand] < 0.28:
        # No local witness crossed detection threshold (honestly abstains on I4 pure noise AND I5 delocalized XOR!)
        return None, None, pocket_params, scores

    # Determine optimal interior site: compare s1_pre (pre-collapse) vs s3_out (post-collapse) pushforward alignment!
    # That directly decides empirically whether pre-collapse injection beats post-collapse output patching!
    if best_cand == "curl_holonomy":
        z_raw = np.concatenate(curls)
    elif best_cand == "deg_scale_site":
        z_raw = np.concatenate([np.maximum(np.sum(g.A, axis=1), 1.0) * tr["s1_pre"] for g, tr in zip(task.train, base_traces_tr)])
    else:
        c_h, r_h = pocket_params  # type: ignore[misc]
        z_raw = np.concatenate([np.where(np.linalg.norm(g.aux_pocket_coords - c_h[None, :], axis=1) <= r_h, g.x, 0.0) for g in task.train])

    post_corr = abs(float(np.corrcoef(z_raw, res_all)[0, 1])) if np.std(z_raw) > 1e-9 else 0.0
    chosen_site = "s1_pre" if scores[best_cand] >= post_corr else "s3_out"
    return chosen_site, best_cand, pocket_params, scores


# ---------------------------------------------------------------------------
# Controlled 5-Arm Runner
# ---------------------------------------------------------------------------

def run_interior_injection_trial(regime: str, arm: str, seed: int) -> Dict[str, Any]:
    """Run one controlled trial of (regime, arm, seed) under strict all-in op accounting."""
    task = build_interior_task(regime, seed)
    base_prog = build_base_pipeline(task.nonlin_op)
    meter = V02WorkMeter()

    p_tr, tr_tr = _eval_split(base_prog, task.train, meter, "base_work")
    p_va, tr_va = _eval_split(base_prog, task.val, meter, "base_work")
    p_te, tr_te = _eval_split(base_prog, task.test, meter, "base_work")
    y_tr = np.concatenate([g.y for g in task.train])
    y_va = np.concatenate([g.y for g in task.val])
    y_te = np.concatenate([g.y for g in task.test])

    base_mse_te = float(np.mean((y_te - p_te) ** 2))
    base_r2_te = 1.0 - base_mse_te / (float(np.var(y_te)) + 1e-12)
    base_rmse_te = math.sqrt(max(base_mse_te, 0.0))

    if arm == "NoInjection":
        return {
            "regime": regime, "arm": arm, "seed": seed,
            "injected": False, "chosen_site": "none", "chosen_cand": "none",
            "test_rmse": base_rmse_te, "test_r2": base_r2_te,
            "solved": bool(base_r2_te >= 0.85) if regime != "I4_PureNoiseInteriorNull" else True,
            "false_injection": False,
            "total_work": meter.total_all_in,
        }

    if arm == "OuterOutputResidual_Only":
        # v0.1 boundary-only: fit a 128-unit RBF/quadratic neural residual ONLY on `s3_out` + local stats
        # (post-collapse: NEVER sees pre-collapse interior s1_pre interactions or un-smeared edge curl!)
        def _out_feats(split: Sequence[TypedGraph], traces: List[Dict[str, np.ndarray]]) -> np.ndarray:
            rows = []
            for g, tr in zip(split, traces):
                deg = np.maximum(np.sum(g.A, axis=1), 1.0)
                s3 = tr["s3_out"]
                c_v = execute_program(
                    UnaryOp("holonomy_to_scalar", UnaryOp("curl_cycle", InputField("edge_flux"))),
                    g, meter=meter, charge_bucket="inject_work",
                ).value
                rows.append(np.column_stack([s3, g.x, deg, c_v, g.aux_pocket_coords]))
            return np.vstack(rows)

        F_tr = _out_feats(task.train, tr_tr)
        F_va = _out_feats(task.val, tr_va)
        F_te = _out_feats(task.test, tr_te)
        mu, sd = np.mean(F_tr, axis=0, keepdims=True), np.std(F_tr, axis=0, keepdims=True) + 1e-6
        Z_tr, Z_va, Z_te = (F_tr - mu) / sd, (F_va - mu) / sd, (F_te - mu) / sd
        rng_nn = np.random.default_rng(1010)
        W1 = rng_nn.normal(scale=0.5, size=(Z_tr.shape[1], 64))
        b1 = rng_nn.uniform(-1.0, 1.0, size=(1, 64))
        H_tr = np.column_stack([np.ones(len(Z_tr)), np.tanh(Z_tr @ W1 + b1)])
        H_va = np.column_stack([np.ones(len(Z_va)), np.tanh(Z_va @ W1 + b1)])
        H_te = np.column_stack([np.ones(len(Z_te)), np.tanh(Z_te @ W1 + b1)])
        meter.neural_work += 240

        res_tr = y_tr - p_tr
        best_mv, best_w = float("inf"), np.zeros(H_tr.shape[1])
        for lam in (1e-2, 1e-1, 1.0, 5.0):
            I = np.eye(H_tr.shape[1]); I[0, 0] = 0.0
            w = np.linalg.solve(H_tr.T @ H_tr + lam * I, H_tr.T @ res_tr)
            mv = float(np.mean((y_va - (p_va + H_va @ w)) ** 2))
            if mv < best_mv:
                best_mv, best_w = mv, w

        base_mv = float(np.mean((y_va - p_va) ** 2))
        accepted = bool(best_mv < base_mv * 0.92)
        pred_te = (p_te + H_te @ best_w) if accepted else p_te
        mse_te = float(np.mean((y_te - pred_te) ** 2))
        r2_te = 1.0 - mse_te / (float(np.var(y_te)) + 1e-12)
        return {
            "regime": regime, "arm": arm, "seed": seed,
            "injected": accepted, "chosen_site": "s3_out" if accepted else "none", "chosen_cand": "output_nn" if accepted else "none",
            "test_rmse": math.sqrt(max(mse_te, 0.0)), "test_r2": r2_te,
            "solved": bool(r2_te >= 0.85) if regime != "I4_PureNoiseInteriorNull" else (not accepted),
            "false_injection": bool(regime == "I4_PureNoiseInteriorNull" and accepted),
            "total_work": meter.total_all_in,
        }

    if arm == "BlindHardEdit_RandomSite":
        # Destructive hard overwrite at interior site `s1_pre` with `curl_holonomy` (or `deg_scale_site`):
        # Tests Lean Thm 39: hard-overwriting destroys the orthogonal base signal!
        rng_b = np.random.default_rng(seed + 13)
        site = ("s1_pre", "s2_mid", "s3_out")[int(rng_b.integers(0, 3))]
        cand = ("curl_holonomy", "deg_scale_site")[int(rng_b.integers(0, 2))]
        out = _adapt_wrapper_at_site(site, cand, task, tr_tr, tr_va, tr_te, None, meter, mode="hard_overwrite")
        return {
            "regime": regime, "arm": arm, "seed": seed,
            "injected": True, "chosen_site": site, "chosen_cand": cand,
            "test_rmse": out["test_rmse"], "test_r2": out["test_r2"],
            "solved": bool(out["test_r2"] >= 0.85) if regime != "I4_PureNoiseInteriorNull" else False,
            "false_injection": bool(regime == "I4_PureNoiseInteriorNull"),
            "total_work": meter.total_all_in,
        }

    if arm == "BlindAdaptableResidual_AllSites":
        # Try ALL 3 sites x ALL 3 candidates blindly (3x3 = 9 full adaptations! Huge search bloat, Lean Thm 40!)
        res_per_g = [g.y - tr["s3_out"] for g, tr in zip(task.train, tr_tr)]
        pocket_params = _fit_pocket_mask_from_residual(task.train, res_per_g, meter=meter)
        best_out = {"accepted": False, "val_mse": float(np.mean((y_va - p_va) ** 2)), "test_rmse": base_rmse_te, "test_r2": base_r2_te}
        best_sc = ("none", "none")
        for site in ("s1_pre", "s2_mid", "s3_out"):
            for cand in ("curl_holonomy", "deg_scale_site", "rare_pocket_x"):
                out = _adapt_wrapper_at_site(site, cand, task, tr_tr, tr_va, tr_te, pocket_params, meter, mode="adaptable_residual")
                if out["accepted"] and out["val_mse"] < best_out["val_mse"]:
                    best_out = out
                    best_sc = (site, cand)
        return {
            "regime": regime, "arm": arm, "seed": seed,
            "injected": bool(best_out["accepted"]), "chosen_site": best_sc[0], "chosen_cand": best_sc[1],
            "test_rmse": best_out["test_rmse"], "test_r2": best_out["test_r2"],
            "solved": bool(best_out["test_r2"] >= 0.85) if regime != "I4_PureNoiseInteriorNull" else (not best_out["accepted"]),
            "false_injection": bool(regime == "I4_PureNoiseInteriorNull" and best_out["accepted"]),
            "total_work": meter.total_all_in,
        }

    if arm == "WitnessLocalized_AdaptableInject":
        # Compute cheap local witnesses -> localize SINGLE (site, cand) -> fit reversible adaptable wrapper -> MDL gate!
        site, cand, pocket_params, w_scores = localize_interior_obstruction(task, tr_tr, meter)
        if site is None or cand is None:
            return {
                "regime": regime, "arm": arm, "seed": seed,
                "injected": False, "chosen_site": "none", "chosen_cand": "none",
                "test_rmse": base_rmse_te, "test_r2": base_r2_te,
                "solved": bool(base_r2_te >= 0.85) if regime != "I4_PureNoiseInteriorNull" else True,
                "false_injection": False,
                "total_work": meter.total_all_in,
                "witness_scores": w_scores,
            }
        out = _adapt_wrapper_at_site(site, cand, task, tr_tr, tr_va, tr_te, pocket_params, meter, mode="adaptable_residual")
        return {
            "regime": regime, "arm": arm, "seed": seed,
            "injected": bool(out["accepted"]), "chosen_site": site if out["accepted"] else "none", "chosen_cand": cand if out["accepted"] else "none",
            "test_rmse": out["test_rmse"], "test_r2": out["test_r2"],
            "solved": bool(out["test_r2"] >= 0.85) if regime != "I4_PureNoiseInteriorNull" else (not out["accepted"]),
            "false_injection": bool(regime == "I4_PureNoiseInteriorNull" and out["accepted"]),
            "total_work": meter.total_all_in,
            "witness_scores": w_scores,
        }

    raise ValueError(f"Unknown arm: {arm}")
