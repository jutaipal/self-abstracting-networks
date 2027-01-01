"""
rsgl_v03_adjoint.py
RSGL v0.3 — Exact Reverse-Mode AST Adjoint (VJP Pullback) & Deep 5-Stage Simultaneous
Multi-Site Interior Graph Feature Injection.

Directly addresses `STRONG_MODEL_MARKER [M5_MULTI_HOP_NONLINEAR_ADJOINT]` from v0.2:
  v0.2's `_deconvolve_interior_residual` only inverted a single linear final pooling stage (`s3 -> s2`).
  Here we implement exact reverse-mode Vector-Jacobian Products (VJP) for RSGL v0.2/v0.3 AST stages
  and test a DEEP 5-STAGE INTERLEAVED NONLINEAR PIPELINE:

    s1 = nbr_mean(x)
    s2 = tanh_x(nbr_diff(s1))       <-- Nonlinearity 1
    s3 = nbr_mean(s2)               <-- Pooling 1 (zero-diagonal!)
    s4 = sq(nbr_diff(s3))           <-- Nonlinearity 2 (destructive sign collapse!)
    s5 = nbr_mean(s4)               <-- Pooling 2 (zero-diagonal 1-hop halo!)

  Four Controlled Deep Regimes (5 fresh seeds):
    D1_Deep5_EarlyCycleAtS1         : Cycle-H1 obstruction enters at `s1` (4 downstream nonlinear/pooling stages!)
    D2_Deep5_MidPocketAtS3          : Rare localized pocket enters at interior `s3` (behind `sq` + `nbr_mean`)
    D3_Deep5_DualSimultaneous_S1_S3 : SIMULTANEOUS TWO-SITE OBSTRUCTION! Cycle-H1 at `s1` AND Rare Pocket at `s3`!
    D4_Deep5_PureNoiseNull          : Pure white noise on 5-stage pipeline (must achieve 0% false injection!)

  Four Controlled Arms:
    1. NoInjection                     : Base 5-stage graph pipeline
    2. OuterOutputResidual_Only        : Post-collapse neural residual at `s5` only
    3. FinalStageLinearDeconv_v02      : v0.2 baseline (only linear deconvolution at `s4`, single-site)
    4. ReverseMode_AST_Adjoint_v03     : Exact reverse-mode VJP pullbacks `(g_s1, g_s2, g_s3, g_s4)` +
                                         iterative multi-site reversible `ShadowInject` gated by `val_confirm` MDL!
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

V02_DIR = Path(__file__).resolve().parent.parent / "rsgl_v02"
if str(V02_DIR) not in sys.path:
    sys.path.insert(0, str(V02_DIR))

from rsgl_v02_lang import (
    InputField,
    TypedGraph,
    UnaryOp,
    V02WorkMeter,
    execute_program,
)
from interior_injection import (
    _gen_antisymmetric_flux,
    _gen_triangulated_graph,
)


DEEP5_REGIMES = (
    "D1_Deep5_EarlyCycleAtS1",
    "D2_Deep5_MidPocketAtS3",
    "D3_Deep5_DualSimultaneous_S1_S3",
    "D4_Deep5_PureNoiseNull",
)

DEEP5_ARMS = (
    "NoInjection",
    "OuterOutputResidual_Only",
    "FinalStageLinearDeconv_v02",
    "ReverseMode_AST_Adjoint_v03",
)


# ---------------------------------------------------------------------------
# Exact Forward + Reverse-Mode VJP Engine for the 5-Stage Typed Graph Pipeline
# ---------------------------------------------------------------------------

@dataclass
class ActiveInjection:
    site_id: str         # "s1" or "s3"
    cand_name: str       # "curl_holonomy" | "deg_scale" | "rare_pocket_x"
    w0: float
    pocket_params: Optional[Tuple[np.ndarray, float]] = None


def _eval_cand_vec(
    cand_name: str,
    g: TypedGraph,
    site_val: np.ndarray,
    meter: Optional[V02WorkMeter] = None,
    pocket_params: Optional[Tuple[np.ndarray, float]] = None,
    bucket: str = "inject_work",
) -> np.ndarray:
    if cand_name == "curl_holonomy":
        expr = UnaryOp("holonomy_to_scalar", UnaryOp("curl_cycle", InputField("edge_flux")))
        return execute_program(expr, g, meter=meter, charge_bucket=bucket).value
    if cand_name == "deg_scale":
        deg = np.maximum(np.sum(g.A, axis=1), 1.0)
        if meter is not None:
            setattr(meter, bucket, getattr(meter, bucket) + 1)
        return deg * site_val
    if cand_name == "rare_pocket_x":
        if meter is not None:
            setattr(meter, bucket, getattr(meter, bucket) + 2)
        if pocket_params is None or g.aux_pocket_coords is None:
            return np.zeros_like(g.x)
        c_h, r_h = pocket_params
        m = np.linalg.norm(g.aux_pocket_coords - c_h[None, :], axis=1) <= r_h
        return np.where(m, g.x, 0.0)
    raise ValueError(cand_name)


def forward_deep5(
    g: TypedGraph,
    injections: Sequence[ActiveInjection] = (),
    meter: Optional[V02WorkMeter] = None,
    bucket: str = "base_work",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Execute the 5-stage interleaved nonlinear RSGL pipeline with optional reversible injections
    at `s1` and/or `s3`, returning `(y_hat, tape)` for exact reverse-mode AST VJP backprop."""
    A = g.A
    deg = np.maximum(np.sum(A, axis=1), 1.0)
    M = A / deg[:, None]

    # Stage 1: s1 = nbr_mean(x)
    s1_raw = M @ g.x
    s1 = s1_raw.copy()
    for inj in injections:
        if inj.site_id == "s1" and abs(inj.w0) > 1e-12:
            z = _eval_cand_vec(inj.cand_name, g, s1_raw, meter, inj.pocket_params, bucket="inject_work")
            s1 = s1 + inj.w0 * z

    # Stage 2: u2 = nbr_diff(s1), s2 = tanh_x(u2)
    u2 = s1 - M @ s1
    s2 = np.tanh(u2)

    # Stage 3: s3 = nbr_mean(s2)
    s3_raw = M @ s2
    s3 = s3_raw.copy()
    for inj in injections:
        if inj.site_id == "s3" and abs(inj.w0) > 1e-12:
            z = _eval_cand_vec(inj.cand_name, g, s3_raw, meter, inj.pocket_params, bucket="inject_work")
            s3 = s3 + inj.w0 * z

    # Stage 4: u4 = nbr_diff(s3), s4 = sq(u4)
    u4 = s3 - M @ s3
    s4 = np.clip(u4, -1e3, 1e3) ** 2

    # Stage 5: s5 = nbr_mean(s4)
    s5 = M @ s4

    if meter is not None:
        setattr(meter, bucket, getattr(meter, bucket) + 7)

    tape = {
        "s1_raw": s1_raw, "s1": s1,
        "u2": u2, "s2": s2,
        "s3_raw": s3_raw, "s3": s3,
        "u4": u4, "s4": s4,
        "s5": s5,
    }
    return s5, tape


def backward_ast_vjp_deep5(
    g: TypedGraph,
    tape: Dict[str, np.ndarray],
    r_out: np.ndarray,
    meter: Optional[V02WorkMeter] = None,
) -> Dict[str, np.ndarray]:
    """EXACT Reverse-Mode AST Adjoint (VJP) pulling the output residual `r_out = y - s5` back
    through ALL 5 interleaved nonlinear & pooling stages to produce exact local gradients:
      `g_s4 = dL/ds4`, `g_s3 = dL/ds3`, `g_s2 = dL/ds2`, `g_s1 = dL/ds1`
    where `L = -0.5 * ||y - s5||^2` so positive alignment `<g_site, z>` directly measures
    first-order loss reduction from injecting `z` at `site` (verified against finite differences!)."""
    A = g.A
    deg = np.maximum(np.sum(A, axis=1), 1.0)
    M = A / deg[:, None]
    MT = M.T

    # Stage 5 VJP: s5 = M @ s4  ==>  g_s4 = M^T @ g_s5
    g_s5 = r_out
    g_s4 = MT @ g_s5

    # Stage 4 VJP: s4 = u4^2, u4 = (I - M) @ s3  ==>  g_u4 = 2*u4*g_s4, g_s3 = (I - M^T) @ g_u4
    g_u4 = 2.0 * tape["u4"] * g_s4
    g_s3 = g_u4 - MT @ g_u4

    # Stage 3 VJP: s3 = M @ s2  ==>  g_s2 = M^T @ g_s3
    g_s2 = MT @ g_s3

    # Stage 2 VJP: s2 = tanh(u2), u2 = (I - M) @ s1  ==>  g_u2 = (1 - s2^2)*g_s2, g_s1 = (I - M^T) @ g_u2
    g_u2 = (1.0 - tape["s2"] ** 2) * g_s2
    g_s1 = g_u2 - MT @ g_u2

    # Also compute AST-deconvolved `d_s4` for sparse nonnegative pocket localization behind `sq` + `nbr_mean`!
    V = len(r_out)
    d_s4 = np.linalg.solve(M.T @ M + 0.05 * np.eye(V), M.T @ r_out)

    if meter is not None:
        meter.witness_work += 10

    return {"g_s5": g_s5, "g_s4": g_s4, "g_s3": g_s3, "g_s2": g_s2, "g_s1": g_s1, "d_s4": d_s4}


def verify_vjp_against_finite_diff(seed: int = 7070) -> float:
    """Numerical Jacobian verification: confirm `backward_ast_vjp_deep5` matches central finite differences
    for `<r_out, ds5/ds1 @ v>` and `<r_out, ds5/ds3 @ v>` to < 1e-6!"""
    rng = np.random.default_rng(seed)
    V = 16
    A = _gen_triangulated_graph(V, rng)
    x = rng.normal(size=V)
    g = TypedGraph(A=A, x=x, y=np.zeros(V))
    s5, tape = forward_deep5(g)
    r_out = rng.normal(size=V)
    vjps = backward_ast_vjp_deep5(g, tape, r_out)

    # Check exact inner product <g_s1, v> vs central finite diff of <r_out, s5(s1 + eps*v)>
    eps = 1e-6
    v = rng.normal(size=V)
    deg = np.maximum(np.sum(A, axis=1), 1.0)
    M = A / deg[:, None]

    def _from_s1(s1_val: np.ndarray) -> float:
        s2 = np.tanh(s1_val - M @ s1_val)
        s3 = M @ s2
        s4 = (s3 - M @ s3) ** 2
        s5_v = M @ s4
        return float(np.dot(r_out, s5_v))

    fd_s1 = (_from_s1(tape["s1"] + eps * v) - _from_s1(tape["s1"] - eps * v)) / (2.0 * eps)
    an_s1 = float(np.dot(vjps["g_s1"], v))

    def _from_s3(s3_val: np.ndarray) -> float:
        s4 = (s3_val - M @ s3_val) ** 2
        s5_v = M @ s4
        return float(np.dot(r_out, s5_v))

    fd_s3 = (_from_s3(tape["s3"] + eps * v) - _from_s3(tape["s3"] - eps * v)) / (2.0 * eps)
    an_s3 = float(np.dot(vjps["g_s3"], v))

    return max(abs(fd_s1 - an_s1), abs(fd_s3 - an_s3))


# ---------------------------------------------------------------------------
# Deep 5-Stage Benchmark Generator (`D1..D4`)
# ---------------------------------------------------------------------------

@dataclass
class Deep5Split:
    regime: str
    train: List[TypedGraph]
    val: List[TypedGraph]
    test: List[TypedGraph]


def build_deep5_task(regime: str, seed: int) -> Deep5Split:
    rng = np.random.default_rng(seed)

    def _mk(n_g: int, v_lo: int, v_hi: int, test_mode: bool) -> List[TypedGraph]:
        gs: List[TypedGraph] = []
        for _ in range(n_g):
            V = int(rng.integers(v_lo, v_hi + 1))
            A = _gen_triangulated_graph(V, rng)
            x = rng.normal(scale=1.0, size=V)
            F = _gen_antisymmetric_flux(A, rng, scale=1.6)
            coords = rng.uniform(-2.2, 2.2, size=(V, 2))
            tmp = TypedGraph(A=A, x=x, y=np.zeros(V), edge_flux=F, aux_pocket_coords=coords)
            injs: List[ActiveInjection] = []
            if regime == "D1_Deep5_EarlyCycleAtS1":
                injs = [ActiveInjection("s1", "curl_holonomy", 2.2)]
            elif regime == "D2_Deep5_MidPocketAtS3":
                injs = [ActiveInjection("s3", "rare_pocket_x", 1.35, (np.array([0.9, -0.8]), 1.05))]
            elif regime == "D3_Deep5_DualSimultaneous_S1_S3":
                # Simultaneous two-site obstruction on comparable scales:
                #   s1 (before tanh -> nbr_mean -> sq -> nbr_mean): Cycle-H1 curl
                #   s3 (after tanh -> nbr_mean, before sq -> nbr_mean): Degree-symmetry OR Rare Pocket!
                # Let's include BOTH Cycle-H1 at s1 AND Degree-Symmetry at s3 (so BOTH must be found at exact sites!)
                injs = [
                    ActiveInjection("s1", "curl_holonomy", 2.2),
                    ActiveInjection("s3", "deg_scale", 0.28),
                ]
            elif regime == "D4_Deep5_PureNoiseNull":
                injs = []
            else:
                raise ValueError(regime)
            y, _ = forward_deep5(tmp, injs)
            if regime == "D4_Deep5_PureNoiseNull":
                y = y + rng.normal(scale=0.18, size=V)
            elif not test_mode:
                y = y + rng.normal(scale=0.02, size=V)
            gs.append(TypedGraph(A=A, x=x, y=y, edge_flux=F, aux_pocket_coords=coords))
        return gs

    return Deep5Split(
        regime=regime,
        train=_mk(12, 16, 20, False),
        val=_mk(6, 16, 20, False),
        test=_mk(10, 22, 26, True),
    )


# ---------------------------------------------------------------------------
# Iterative Reverse-Mode AST Adjoint Localization & Multi-Site Reversible Injection
# ---------------------------------------------------------------------------

def _detect_pocket_from_deconv(
    train: Sequence[TypedGraph],
    d_s4_list: Sequence[np.ndarray],
) -> Optional[Tuple[np.ndarray, float]]:
    all_coords = np.vstack([g.aux_pocket_coords for g in train if g.aux_pocket_coords is not None])
    all_d = np.concatenate(d_s4_list)
    mad = 1.4826 * float(np.median(np.abs(all_d - np.median(all_d)))) + 1e-6
    cat = all_d > 3.2 * mad
    n_cat = int(np.sum(cat))
    if n_cat < 5 or n_cat > int(0.30 * len(all_d)):
        return None
    cat_idx = np.flatnonzero(cat)
    best_sc, best_cr = -1.0, (np.zeros(2), 1.0)
    for r_try in (0.75, 0.95, 1.10, 1.25):
        for ci in cat_idx:
            c0 = all_coords[ci]
            m0 = np.linalg.norm(all_coords - c0[None, :], axis=1) <= r_try
            in_cat = cat & m0
            if int(np.sum(m0)) < 5 or int(np.sum(in_cat)) < 4:
                continue
            c_ref = np.mean(all_coords[in_cat], axis=0)
            m_ref = np.linalg.norm(all_coords - c_ref[None, :], axis=1) <= r_try
            n_in_r = int(np.sum(m_ref))
            tp_r = float(np.sum(cat & m_ref))
            if n_in_r < 5:
                continue
            sc = (tp_r / float(n_in_r)) * (tp_r / float(n_cat))
            if sc > best_sc:
                best_sc = sc
                best_cr = (c_ref, r_try)
    return best_cr if best_sc >= 0.22 else None


def _fit_one_deep5_injection(
    task: Deep5Split,
    existing: List[ActiveInjection],
    site_id: str,
    cand_name: str,
    pocket_params: Optional[Tuple[np.ndarray, float]],
    meter: V02WorkMeter,
) -> Optional[ActiveInjection]:
    """Fit reversible scalar weight `w0` (plus pocket refinement if `rare_pocket_x`) end-to-end
    through the 5-stage pipeline on train, accepting ONLY if held-out `val_confirm` MDL improves!"""
    y_tr = np.concatenate([g.y for g in task.train])
    y_va = np.concatenate([g.y for g in task.val])

    def _eval_split_mse(injs: Sequence[ActiveInjection], split: Sequence[TypedGraph], y_true: np.ndarray, bucket: str) -> float:
        preds = [forward_deep5(g, injs, meter=meter, bucket=bucket)[0] for g in split]
        return float(np.mean((y_true - np.concatenate(preds)) ** 2))

    base_mse_tr = _eval_split_mse(existing, task.train, y_tr, "adapt_work")
    base_mse_va = _eval_split_mse(existing, task.val, y_va, "adapt_work")

    best_w, best_mt = 0.0, base_mse_tr
    for w_c in (-2.8, -2.0, -1.2, -0.5, 0.5, 1.2, 2.0, 2.8):
        mt = _eval_split_mse(existing + [ActiveInjection(site_id, cand_name, w_c, pocket_params)], task.train, y_tr, "adapt_work")
        if mt < best_mt:
            best_mt, best_w = mt, w_c

    if abs(best_w) < 1e-9:
        return None

    step = 0.35
    for _ in range(3):
        for dw in (-step, step):
            wc = best_w + dw
            mt = _eval_split_mse(existing + [ActiveInjection(site_id, cand_name, wc, pocket_params)], task.train, y_tr, "adapt_work")
            if mt < best_mt:
                best_mt, best_w = mt, wc
        step *= 0.45

    ref_p = pocket_params
    if cand_name == "rare_pocket_x" and ref_p is not None:
        c_cur, r_cur = ref_p[0].copy(), float(ref_p[1])
        for delta in (0.18, 0.08):
            for ax_k in range(3):
                for sgn in (-1.0, 1.0):
                    c_try, r_try = c_cur.copy(), r_cur
                    if ax_k < 2:
                        c_try[ax_k] += sgn * delta
                    else:
                        r_try = max(0.45, min(1.50, r_cur + sgn * delta))
                    mt = _eval_split_mse(existing + [ActiveInjection(site_id, cand_name, best_w, (c_try, r_try))], task.train, y_tr, "adapt_work")
                    if mt < best_mt - 1e-6:
                        best_mt, c_cur, r_cur = mt, c_try, r_try
        ref_p = (c_cur, r_cur)

    cand_inj = ActiveInjection(site_id, cand_name, best_w, ref_p)
    cand_mse_va = _eval_split_mse(existing + [cand_inj], task.val, y_va, "adapt_work")
    n_va = len(y_va)
    delta_bits = 0.5 * n_va * math.log2(max(base_mse_va, 1e-12) / max(cand_mse_va, 1e-12)) - 0.5 * math.log2(max(n_va, 2)) * 2.8
    if delta_bits > 8.0 and cand_mse_va < base_mse_va * 0.90:
        return cand_inj
    return None


def run_deep5_trial(regime: str, arm: str, seed: int) -> Dict[str, Any]:
    task = build_deep5_task(regime, seed)
    meter = V02WorkMeter()
    y_tr = np.concatenate([g.y for g in task.train])
    y_va = np.concatenate([g.y for g in task.val])
    y_te = np.concatenate([g.y for g in task.test])

    base_tr = [forward_deep5(g, (), meter=meter, bucket="base_work") for g in task.train]
    base_va = [forward_deep5(g, (), meter=meter, bucket="base_work") for g in task.val]
    base_te = [forward_deep5(g, (), meter=meter, bucket="base_work") for g in task.test]
    p_tr = np.concatenate([x[0] for x in base_tr])
    p_va = np.concatenate([x[0] for x in base_va])
    p_te = np.concatenate([x[0] for x in base_te])

    def _r2_rmse(pred: np.ndarray) -> Tuple[float, float]:
        mse = float(np.mean((y_te - pred) ** 2))
        return 1.0 - mse / (float(np.var(y_te)) + 1e-12), math.sqrt(max(mse, 0.0))

    if arm == "NoInjection":
        r2, rmse = _r2_rmse(p_te)
        return {
            "regime": regime, "arm": arm, "seed": seed, "n_injections": 0, "sites": [],
            "test_r2": r2, "test_rmse": rmse,
            "solved": bool(r2 >= 0.80) if regime != "D4_Deep5_PureNoiseNull" else True,
            "false_injection": False, "total_work": meter.total_all_in,
        }

    if arm == "OuterOutputResidual_Only":
        def _of(split, b_out):
            rows = []
            for g, (s5, _) in zip(split, b_out):
                deg = np.maximum(np.sum(g.A, axis=1), 1.0)
                c_v = _eval_cand_vec("curl_holonomy", g, g.x, meter, bucket="inject_work")
                rows.append(np.column_stack([s5, g.x, deg, c_v, g.aux_pocket_coords]))
            return np.vstack(rows)
        F_tr, F_va, F_te = _of(task.train, base_tr), _of(task.val, base_va), _of(task.test, base_te)
        mu, sd = np.mean(F_tr, axis=0, keepdims=True), np.std(F_tr, axis=0, keepdims=True) + 1e-6
        Z_tr, Z_va, Z_te = (F_tr - mu) / sd, (F_va - mu) / sd, (F_te - mu) / sd
        rng_n = np.random.default_rng(1010)
        W1 = rng_n.normal(scale=0.5, size=(Z_tr.shape[1], 64))
        b1 = rng_n.uniform(-1.0, 1.0, size=(1, 64))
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
        acc = bool(best_mv < float(np.mean((y_va - p_va) ** 2)) * 0.90)
        pred_te = (p_te + H_te @ best_w) if acc else p_te
        r2, rmse = _r2_rmse(pred_te)
        return {
            "regime": regime, "arm": arm, "seed": seed, "n_injections": 1 if acc else 0, "sites": ["s5"] if acc else [],
            "test_r2": r2, "test_rmse": rmse,
            "solved": bool(r2 >= 0.80) if regime != "D4_Deep5_PureNoiseNull" else (not acc),
            "false_injection": bool(regime == "D4_Deep5_PureNoiseNull" and acc),
            "total_work": meter.total_all_in,
        }

    if arm == "FinalStageLinearDeconv_v02":
        # v0.2 baseline: only checks final-stage linear deconvolution at `s3` (single round, no multi-hop VJP to `s1`!)
        d_s4_list = [backward_ast_vjp_deep5(g, tp, g.y - s5, meter)["d_s4"] for g, (s5, tp) in zip(task.train, base_tr)]
        pock = _detect_pocket_from_deconv(task.train, d_s4_list)
        injs: List[ActiveInjection] = []
        if pock is not None:
            inj = _fit_one_deep5_injection(task, [], "s3", "rare_pocket_x", pock, meter)
            if inj is not None:
                injs.append(inj)
        pred_te = np.concatenate([forward_deep5(g, injs, meter=meter, bucket="base_work")[0] for g in task.test]) if injs else p_te
        r2, rmse = _r2_rmse(pred_te)
        return {
            "regime": regime, "arm": arm, "seed": seed, "n_injections": len(injs), "sites": [f"{x.site_id}:{x.cand_name}" for x in injs],
            "test_r2": r2, "test_rmse": rmse,
            "solved": bool(r2 >= 0.80) if regime != "D4_Deep5_PureNoiseNull" else (len(injs) == 0),
            "false_injection": bool(regime == "D4_Deep5_PureNoiseNull" and len(injs) > 0),
            "total_work": meter.total_all_in,
        }

    if arm == "ReverseMode_AST_Adjoint_v03":
        # Iterative multi-site reverse-mode AST VJP localization + reversible ShadowInject (up to 2 rounds!)
        # Round 1 finds the dominant obstruction (either s1 or s3 via exact VJP alignment + directional probe);
        # Round 2 re-computes exact reverse-mode AST VJP on the UPDATED residual to uncover a simultaneous second site!
        injs: List[ActiveInjection] = []
        used_keys: set = set()
        for _round in range(2):
            cur_tr = [forward_deep5(g, injs, meter=meter, bucket="witness_work") for g in task.train]
            res_list = [g.y - s5 for g, (s5, _) in zip(task.train, cur_tr)]
            res_all = np.concatenate(res_list)
            var_y = float(np.var(y_tr)) + 1e-12
            if 1.0 - float(np.mean(res_all ** 2)) / var_y > 0.97:
                break

            vjps = [backward_ast_vjp_deep5(g, tp, r, meter) for g, (_, tp), r in zip(task.train, cur_tr, res_list)]
            pock = _detect_pocket_from_deconv(task.train, [v["d_s4"] for v in vjps])

            # Score candidate (site, feature) pairs via EXACT reverse-mode VJP inner-product alignment
            # + 1-step nonlinear directional pushforward (handles quadratic zero-gradient points like `s4 = u4^2`!)
            cand_scores: List[Tuple[float, str, str, Optional[Tuple[np.ndarray, float]]]] = []
            for site in ("s1", "s3"):
                g_site_all = np.concatenate([v[f"g_{site}"] for v in vjps])
                for cand in ("curl_holonomy", "deg_scale", "rare_pocket_x"):
                    if (site, cand) in used_keys:
                        continue
                    if cand == "rare_pocket_x" and pock is None:
                        continue
                    zs = [_eval_cand_vec(cand, g, tp[f"{site}_raw"], meter, pock, bucket="witness_work") for g, (_, tp) in zip(task.train, cur_tr)]
                    z_all = np.concatenate(zs)
                    if float(np.std(z_all)) < 1e-9:
                        continue
                    # Metric A: Exact reverse-mode VJP alignment |corr(g_site, z)|
                    vjp_al = abs(float(np.corrcoef(g_site_all, z_all)[0, 1])) if float(np.std(g_site_all)) > 1e-9 else 0.0
                    # Metric B: 1-probe finite-amplitude pushforward alignment (captures second-order `sq` terms!)
                    probe_w = 0.35 if cand == "deg_scale" else 1.4
                    prop = []
                    for g, (s5_0, _) in zip(task.train, cur_tr):
                        s5_p, _ = forward_deep5(g, injs + [ActiveInjection(site, cand, probe_w, pock)], meter=meter, bucket="witness_work")
                        prop.append(s5_p - s5_0)
                    p_all = np.concatenate(prop)
                    pf_al = abs(float(np.corrcoef(p_all, res_all)[0, 1])) if float(np.std(p_all)) > 1e-9 else 0.0
                    sc = max(vjp_al, pf_al)
                    cand_scores.append((sc, site, cand, pock if cand == "rare_pocket_x" else None))

            if not cand_scores:
                break
            cand_scores.sort(key=lambda it: it[0], reverse=True)
            best_sc, b_site, b_cand, b_pock = cand_scores[0]
            if best_sc < 0.18:
                break
            inj = _fit_one_deep5_injection(task, injs, b_site, b_cand, b_pock, meter)
            if inj is None:
                break
            injs.append(inj)
            used_keys.add((b_site, b_cand))

        # If 2 simultaneous coupled sites were discovered, jointly adapt `(w0, w1)` via
        # Levenberg-Marquardt Gauss-Newton (handles the ill-conditioned coupled valley between
        # saturated `tanh(s1)` and quadratic `sq(s3)` in <= 8 iterations!).
        if len(injs) == 2:
            def _eval_vec(ws: np.ndarray, split: Sequence[TypedGraph]) -> np.ndarray:
                cur_injs = [
                    ActiveInjection(injs[k].site_id, injs[k].cand_name, float(ws[k]), injs[k].pocket_params)
                    for k in range(2)
                ]
                return np.concatenate([forward_deep5(g, cur_injs, meter=meter, bucket="adapt_work")[0] for g in split])

            def _run_lm_from(w_init: np.ndarray) -> Tuple[np.ndarray, float]:
                ws_c = w_init.copy()
                pred = _eval_vec(ws_c, task.train)
                res = y_tr - pred
                cur_mse = float(np.mean(res ** 2))
                lam = 1e-2
                eps = 1e-4
                for _it in range(10):
                    J = np.zeros((len(y_tr), 2), dtype=np.float64)
                    for k in range(2):
                        w_p = ws_c.copy(); w_p[k] += eps
                        J[:, k] = (_eval_vec(w_p, task.train) - pred) / eps
                    H = J.T @ J
                    g_v = J.T @ res
                    dw = np.linalg.solve(H + lam * (np.diag(np.diag(H)) + 1e-4 * np.eye(2)), g_v)
                    ws_try = np.clip(ws_c + dw, -5.0, 5.0)
                    pred_try = _eval_vec(ws_try, task.train)
                    res_try = y_tr - pred_try
                    mse_try = float(np.mean(res_try ** 2))
                    if mse_try < cur_mse - 1e-8:
                        ws_c, pred, res, cur_mse = ws_try, pred_try, res_try, mse_try
                        lam = max(lam * 0.3, 1e-5)
                        if float(np.linalg.norm(dw)) < 1e-4:
                            break
                    else:
                        lam = min(lam * 5.0, 1e3)
                return ws_c, cur_mse

            # Check initial sign AND sign-flipped start (escapes even-symmetry `(-u)^2 = u^2` local valley!)
            w0_arr = np.array([injs[0].w0, injs[1].w0], dtype=np.float64)
            ws, best_lm_mse = _run_lm_from(w0_arr)
            if best_lm_mse > 0.02:
                ws_alt, mse_alt = _run_lm_from(np.array([-w0_arr[0], w0_arr[1]], dtype=np.float64))
                if mse_alt < best_lm_mse:
                    ws, best_lm_mse = ws_alt, mse_alt

            ref_injs = [
                ActiveInjection(injs[k].site_id, injs[k].cand_name, float(ws[k]), injs[k].pocket_params)
                for k in range(2)
            ]
            va_old = float(np.mean((y_va - np.concatenate([forward_deep5(g, injs, meter=meter, bucket="adapt_work")[0] for g in task.val])) ** 2))
            va_new = float(np.mean((y_va - np.concatenate([forward_deep5(g, ref_injs, meter=meter, bucket="adapt_work")[0] for g in task.val])) ** 2))
            if va_new < va_old:
                injs = ref_injs

        pred_te = np.concatenate([forward_deep5(g, injs, meter=meter, bucket="base_work")[0] for g in task.test]) if injs else p_te
        r2, rmse = _r2_rmse(pred_te)
        return {
            "regime": regime, "arm": arm, "seed": seed, "n_injections": len(injs),
            "sites": [f"{x.site_id}:{x.cand_name}" for x in injs],
            "test_r2": r2, "test_rmse": rmse,
            "solved": bool(r2 >= 0.80) if regime != "D4_Deep5_PureNoiseNull" else (len(injs) == 0),
            "false_injection": bool(regime == "D4_Deep5_PureNoiseNull" and len(injs) > 0),
            "total_work": meter.total_all_in,
        }

    raise ValueError(f"Unknown arm: {arm}")
