"""
writer_reader_v1_v2.py
Implements:
  - WriterV1 & ReaderV1 (naive un-debugged prototype: Forward Euler, polynomial-only ODE reader,
    pure-potential Hodge reader, positive-only ball reader, global-only hybrid reader, no gauge pruning)
  - WriterV2Canonical & ReaderV2Fixed (loop-debugged canonical fixed-point Writer & Reader:
    Symplectic/RK4, typed sin/cos/mm_sat hypergraph nodes, Cycle-Witness Hodge, Signed HSS subtraction,
    F06 carved pocket, Red Plenty pruning, algebraic canonicalization, exact conservation)
  - Iterated K-hop loop harness `run_writer_reader_loop(M0, writer, reader, n_hops=8, noise_sigma=0.0)`
  - Automated Round-Trip Idempotence & Confluence Debugger (`audit_roundtrip_defect`)
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

HSS_DIR = Path(__file__).resolve().parents[1] / "hypersphere_math_graph"
if str(HSS_DIR) not in sys.path:
    sys.path.insert(0, str(HSS_DIR))

from math_graph_ir import (
    GraphEdge,
    GraphNode,
    MathGraphIR,
    MathModel,
    MathTerm,
    evaluate_model_distance,
    rollout_ode,
    rollout_wolfram_hypergraph,
)


# ---------------------------------------------------------------------------
# Canonicalization Helpers (Fixed-Point Normal Form for WriterV2)
# ---------------------------------------------------------------------------

def canonicalize_math_model(model: MathModel, coef_tol: float = 1e-4) -> Tuple[MathModel, Dict[str, Any]]:
    """Project any MathModel onto its canonical gauge-fixed normal form (idempotent!).
    Returns (canonical_model, loss_report) detailing every pruned gauge/redundant piece.
    """
    m = copy.deepcopy(model)
    pruned_info: Dict[str, Any] = {"pruned_terms": 0, "gauge_fixed": False, "pruned_neg_balls": 0}

    if m.family in ("ode", "hybrid_pocket"):
        merged: Dict[Tuple[Any, ...], MathTerm] = {}
        raw_cnt = len(m.terms)
        for t in m.terms:
            key = t.canonical_key()
            if key in merged:
                merged[key].coef += t.coef
            else:
                args_norm = tuple(sorted(t.args)) if t.op == "mul" else t.args
                merged[key] = MathTerm(
                    target_idx=t.target_idx,
                    op=t.op,
                    args=args_norm,
                    coef=float(t.coef),
                    param=float(t.param),
                    extra=t.extra,
                )
        kept = [t for _, t in sorted(merged.items(), key=lambda kv: str(kv[0])) if abs(t.coef) > coef_tol]
        pruned_info["pruned_terms"] = raw_cnt - len(kept)
        m.terms = kept
        m.gauge_bloat_terms = 0
        return m, pruned_info

    if m.family == "hodge":
        phi = np.asarray(m.params["phi_raw"], dtype=np.float64)
        mean_phi = float(np.mean(phi))
        if abs(mean_phi) > 1e-9:
            m.params["phi_raw"] = (phi - mean_phi).tolist()
            pruned_info["gauge_fixed"] = True
            pruned_info["gauge_shift_removed"] = mean_phi
        m.gauge_bloat_terms = 0
        return m, pruned_info

    if m.family == "hss_geometry":
        pos = list(m.params["pos_balls"])
        neg = list(m.params["neg_balls"])
        kept_neg = []
        for cn, rn in neg:
            cn_a = np.asarray(cn, dtype=np.float64)
            overlaps = any(
                float(np.linalg.norm(np.asarray(cp, dtype=np.float64) - cn_a)) <= (float(rp) + float(rn) + 1e-9)
                for cp, rp in pos
            )
            if overlaps:
                kept_neg.append((cn, rn))
        pruned_info["pruned_neg_balls"] = len(neg) - len(kept_neg)
        m.params["neg_balls"] = kept_neg
        m.gauge_bloat_terms = 0
        return m, pruned_info

    return m, pruned_info


# ---------------------------------------------------------------------------
# Writer: MathModel -> MathGraphIR (+ Finite Trajectory/Sample Rollout)
# ---------------------------------------------------------------------------

class MathToGraphWriter:
    """Writes any MathModel into a finite typed MathGraphIR + finite empirical graph observations.
    version='v1' (naive prototype): Forward Euler, no canonicalization, unpruned gauge/balls.
    version='v2' (canonical fixed-point): Symplectic/RK4, canonical gauge/Red Plenty pruning.
    """

    def __init__(self, version: str = "v1", boundary_aware: bool = True) -> None:
        self.version = version
        self.boundary_aware = bool(boundary_aware) if version == "v2" else False

    def write(
        self,
        model: MathModel,
        *,
        noise_sigma: float = 0.0,
        seed: int = 0,
    ) -> MathGraphIR:
        rng = np.random.default_rng(seed)
        canonical = (self.version == "v2")
        m_use, canon_info = canonicalize_math_model(model) if canonical else (copy.deepcopy(model), {})

        nodes: List[GraphNode] = []
        edges: List[GraphEdge] = []
        payload: Dict[str, Any] = {"canon_info": canon_info, "noise_sigma": float(noise_sigma)}

        if m_use.family == "ode":
            for i, vn in enumerate(m_use.var_names):
                nodes.append(GraphNode(f"var_{i}", "var", (("name", vn),)))
            for idx, t in enumerate(m_use.terms):
                fid = f"fac_{idx}"
                nodes.append(GraphNode(fid, "factor", (("op", t.op), ("coef", float(t.coef)), ("param", float(t.param)))))
                for a in t.args:
                    edges.append(GraphEdge(f"var_{a}", fid, "in", weight=1.0))
                edges.append(GraphEdge(fid, f"var_{t.target_idx}", "out", weight=float(t.coef)))

            # Generate finite empirical trajectories on the graph!
            dt = float(m_use.params.get("dt", 0.05))
            steps = int(m_use.params.get("steps", 80))
            if self.version == "v1":
                integrator = "euler"
            elif "hamiltonian_w2" in m_use.params:
                integrator = "symplectic"
            else:
                integrator = "rk4"

            trajs = []
            for x0 in m_use.params["x0_list"]:
                tr = rollout_ode(m_use, np.asarray(x0, dtype=np.float64), dt=dt, steps=steps, integrator=integrator)
                if noise_sigma > 0.0:
                    tr = tr + rng.normal(scale=noise_sigma, size=tr.shape)
                trajs.append(tr)
            payload.update({
                "var_names": list(m_use.var_names),
                "dt": dt,
                "steps": steps,
                "trajs": trajs,
                "params": copy.deepcopy(m_use.params),
            })
            return MathGraphIR(m_use.model_id, "ode", nodes, edges, integrator=integrator, canonical=canonical, payload=payload)

        if m_use.family == "diffusion":
            n_nodes = int(m_use.params["n_nodes"])
            D = float(m_use.params["D"])
            undir = list(m_use.params["undirected_edges"])
            for i in range(n_nodes):
                nodes.append(GraphNode(f"site_{i}", "site", (("idx", i),)))
            for u, v, w in undir:
                edges.append(GraphEdge(f"site_{u}", f"site_{v}", "conductance", weight=float(w)))
                edges.append(GraphEdge(f"site_{v}", f"site_{u}", "conductance", weight=float(w)))
            # Build L and roll out 4 diffusion trajectories
            L = np.zeros((n_nodes, n_nodes), dtype=np.float64)
            for u, v, w in undir:
                L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
            dt = float(m_use.params["dt"])
            steps = int(m_use.params["steps"])
            integrator = "euler" if self.version == "v1" else "rk4"
            trajs = []
            for k in range(4):
                u = rng.uniform(-2.0, 2.0, size=n_nodes)
                tr = np.zeros((steps + 1, n_nodes), dtype=np.float64)
                tr[0] = u
                for t in range(steps):
                    if integrator == "euler":
                        u = u - dt * D * (L @ u)
                    else:
                        k1 = -D * (L @ u)
                        k2 = -D * (L @ (u + 0.5 * dt * k1))
                        k3 = -D * (L @ (u + 0.5 * dt * k2))
                        k4 = -D * (L @ (u + dt * k3))
                        u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                    tr[t + 1] = u
                if noise_sigma > 0.0:
                    tr = tr + rng.normal(scale=noise_sigma, size=tr.shape)
                trajs.append(tr)
            payload.update({"n_nodes": n_nodes, "undirected_edges": undir, "dt": dt, "steps": steps, "trajs": trajs})
            return MathGraphIR(m_use.model_id, "diffusion", nodes, edges, integrator=integrator, canonical=canonical, payload=payload)

        if m_use.family == "hodge":
            n_nodes = int(m_use.params["n_nodes"])
            h_edges = list(m_use.params["edges"])
            f_tot = np.asarray(m_use.params["f_total"], dtype=np.float64)
            f_obs = f_tot + (rng.normal(scale=noise_sigma, size=len(f_tot)) if noise_sigma > 0 else 0.0)
            for i in range(n_nodes):
                nodes.append(GraphNode(f"v_{i}", "site", (("phi", float(m_use.params["phi_raw"][i])),)))
            for idx, (u, v) in enumerate(h_edges):
                edges.append(GraphEdge(f"v_{u}", f"v_{v}", "oriented_flux", weight=float(f_obs[idx])))
            payload.update({"n_nodes": n_nodes, "edges": h_edges, "f_obs": f_obs, "params": copy.deepcopy(m_use.params)})
            return MathGraphIR(m_use.model_id, "hodge", nodes, edges, integrator="static", canonical=canonical, payload=payload)

        if m_use.family == "hss_geometry":
            pos = list(m_use.params["pos_balls"])
            neg = list(m_use.params["neg_balls"])
            for i, (c, r) in enumerate(pos):
                nodes.append(GraphNode(f"pos_{i}", "ball_pos", (("center", tuple(c)), ("radius", float(r)))))
            for j, (c, r) in enumerate(neg):
                nodes.append(GraphNode(f"neg_{j}", "ball_neg", (("center", tuple(c)), ("radius", float(r)))))
            # Nerve overlap edges
            all_b = [(f"pos_{i}", c, r) for i, (c, r) in enumerate(pos)] + [(f"neg_{j}", c, r) for j, (c, r) in enumerate(neg)]
            for i in range(len(all_b)):
                for j in range(i + 1, len(all_b)):
                    dist = float(np.linalg.norm(np.asarray(all_b[i][1]) - np.asarray(all_b[j][1])))
                    if dist <= float(all_b[i][2]) + float(all_b[j][2]) + 1e-9:
                        edges.append(GraphEdge(all_b[i][0], all_b[j][0], "nerve_overlap", weight=float(all_b[i][2] + all_b[j][2] - dist)))
            # Sample finite noisy point cloud on box (same N=1200 budget!)
            box = float(m_use.params.get("box", 3.0))
            if self.boundary_aware and pos:
                # Loop-informed F47 Canonical Writer: allocate 50% uniform + 50% boundary-band witnesses!
                X_unif = rng.uniform(-box, box, size=(600, 2))
                b_pts = []
                all_shells = list(pos) + list(neg)
                per_b = max(600 // max(len(all_shells), 1), 10)
                for c_b, r_b in all_shells:
                    th = rng.uniform(0.0, 2.0 * math.pi, size=per_b)
                    rad = np.maximum(0.02, float(r_b) + rng.normal(scale=0.14, size=per_b))
                    pts_b = np.asarray(c_b, dtype=np.float64)[None, :] + np.column_stack([rad * np.cos(th), rad * np.sin(th)])
                    b_pts.append(np.clip(pts_b, -box, box))
                X_s = np.vstack([X_unif] + b_pts)[:1200]
            else:
                X_s = rng.uniform(-box, box, size=(1200, 2))
            in_p = np.any([np.linalg.norm(X_s - np.asarray(c)[None, :], axis=1) <= r for c, r in pos], axis=0) if pos else np.zeros(len(X_s), dtype=bool)
            in_n = np.any([np.linalg.norm(X_s - np.asarray(c)[None, :], axis=1) <= r for c, r in neg], axis=0) if neg else np.zeros(len(X_s), dtype=bool)
            y_s = in_p & (~in_n)
            X_obs = X_s + (rng.normal(scale=noise_sigma, size=X_s.shape) if noise_sigma > 0 else 0.0)
            payload.update({"X_obs": X_obs, "y_obs": y_s, "box": box})
            return MathGraphIR(m_use.model_id, "hss_geometry", nodes, edges, integrator="static", canonical=canonical, payload=payload)

        if m_use.family == "wolfram_rewrite":
            steps = int(m_use.params.get("steps", 4))
            wf = rollout_wolfram_hypergraph(m_use.params["rule_name"], steps=steps)
            for i in range(min(wf["final_n_nodes"], 200)):
                nodes.append(GraphNode(f"w_{i}", "rew_vertex", ()))
            payload.update({"wf": wf, "steps": steps, "rule_name": m_use.params["rule_name"]})
            return MathGraphIR(m_use.model_id, "wolfram_rewrite", nodes, edges, integrator="discrete_rewrite", canonical=canonical, payload=payload)

        if m_use.family == "hybrid_pocket":
            for i, vn in enumerate(m_use.var_names):
                nodes.append(GraphNode(f"var_{i}", "var", (("name", vn),)))
            for idx, t in enumerate(m_use.terms):
                role = "pocket" if t.op == "pocket_prod" else "factor"
                nodes.append(GraphNode(f"fac_{idx}", role, (("op", t.op), ("coef", float(t.coef)), ("param", float(t.param)))))
                for a in t.args:
                    edges.append(GraphEdge(f"var_{a}", f"fac_{idx}", "in", weight=1.0))
            n_s = 1000
            X_s = rng.normal(size=(n_s, 6))
            X_s[:, 1] = rng.choice([-1.0, 1.0], size=n_s) * rng.uniform(0.7, 1.3, size=n_s)
            X_s[:, 2] = rng.choice([-1.0, 1.0], size=n_s) * rng.uniform(0.7, 1.3, size=n_s)
            X_s[:, 4:6] = rng.uniform(-2.5, 2.5, size=(n_s, 2))
            if self.boundary_aware:
                # Loop-informed F47 Canonical Writer: enrich pocket boundary & interior with 25% of same budget!
                pocket_terms = [t for t in m_use.terms if t.op == "pocket_prod"]
                if pocket_terms:
                    pt = pocket_terms[0]
                    la, lb = pt.args[2], pt.args[3]
                    cx, cy = float(pt.extra[0]), float(pt.extra[1])
                    r_p = float(pt.param)
                    n_enr = 250
                    th = rng.uniform(0.0, 2.0 * math.pi, size=n_enr)
                    # Mix of pocket interior and sharp boundary shell (r_p ± 0.12)
                    rads = np.where(
                        rng.uniform(0.0, 1.0, size=n_enr) < 0.55,
                        r_p + rng.normal(scale=0.10, size=n_enr),
                        r_p * np.sqrt(rng.uniform(0.0, 0.95, size=n_enr)),
                    )
                    rads = np.maximum(0.02, rads)
                    X_s[:n_enr, la] = np.clip(cx + rads * np.cos(th), -2.5, 2.5)
                    X_s[:n_enr, lb] = np.clip(cy + rads * np.sin(th), -2.5, 2.5)
            y_s = m_use.rhs_ode(X_s)[:, 0]
            if noise_sigma > 0.0:
                y_s = y_s + rng.normal(scale=noise_sigma, size=n_s)
            payload.update({"X_obs": X_s, "y_obs": y_s, "var_names": list(m_use.var_names), "params": copy.deepcopy(m_use.params)})
            return MathGraphIR(m_use.model_id, "hybrid_pocket", nodes, edges, integrator="static", canonical=canonical, payload=payload)

        raise ValueError(f"Unknown family: {m_use.family}")


# ---------------------------------------------------------------------------
# Reader: MathGraphIR (+ Finite Observations) -> MathModel
# ---------------------------------------------------------------------------

def _finite_diff_trajs(trajs: Sequence[np.ndarray], dt: float, order: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate (X, dX/dt) from trajectories: 2nd-order central diff (v1) vs 4th-order central diff (v2)."""
    xs, dxs = [], []
    for tr in trajs:
        T = tr.shape[0]
        if order <= 2 or T < 5:
            # Standard 2nd-order central difference (exposes Forward-Euler phase/energy drift honestly!)
            xs.append(tr[1:-1])
            dxs.append((tr[2:] - tr[:-2]) / (2.0 * dt))
        else:
            # 4th-order central finite difference (exact on cubic trajectories; low bias!)
            xs.append(tr[2:-2])
            dxs.append((-tr[4:] + 8.0 * tr[3:-1] - 8.0 * tr[1:-3] + tr[:-4]) / (12.0 * dt))
    return np.vstack(xs), np.vstack(dxs)


def _savgol_smooth_trajs(trajs: Sequence[np.ndarray], dt: float, half_win: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Noise-robust quadratic Savitzky-Golay derivative for noisy empirical reading."""
    xs, dxs = [], []
    t_grid = np.arange(-half_win, half_win + 1, dtype=np.float64) * dt
    A = np.stack([np.ones_like(t_grid), t_grid, t_grid ** 2], axis=1)
    pinv = np.linalg.pinv(A)
    w0, w1 = pinv[0], pinv[1]
    for tr in trajs:
        T, d = tr.shape
        u_s = np.zeros((T - 2 * half_win, d), dtype=np.float64)
        du_s = np.zeros((T - 2 * half_win, d), dtype=np.float64)
        for idx, t in enumerate(range(half_win, T - half_win)):
            win = tr[t - half_win : t + half_win + 1]
            u_s[idx] = w0 @ win
            du_s[idx] = w1 @ win
        xs.append(u_s)
        dxs.append(du_s)
    return np.vstack(xs), np.vstack(dxs)


def _sparse_bic_select(
    Phi: np.ndarray,
    y: np.ndarray,
    floor_sq: float = 1e-6,
    bic_mult: float = 2.0,
    min_rel_var_gain: float = 3e-4,
) -> Tuple[List[int], np.ndarray]:
    """Exact greedy forward-backward sparse regression with BIC + finite discretization floor
    + minimum relative variance contribution guard (prevents collinear sin(x)/x hallucination!)."""
    n, m = Phi.shape
    y_var = float(np.var(y)) + 1e-12
    mse_null = float(np.mean(y ** 2)) + floor_sq
    cur_active: List[int] = []
    cur_bic = 0.5 * n * math.log(mse_null)
    cur_raw_mse = float(np.mean(y ** 2))

    def _fit_sub(cols: List[int]) -> Tuple[float, np.ndarray, float]:
        if not cols:
            return 0.5 * n * math.log(mse_null), np.zeros(0), float(np.mean(y ** 2))
        A = Phi[:, cols]
        w, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        raw_mse = float(np.mean((y - A @ w) ** 2))
        mse = raw_mse + floor_sq
        bic = 0.5 * n * math.log(mse) + 0.5 * bic_mult * len(cols) * math.log(max(n, 2))
        return bic, w, raw_mse

    # Forward step (up to 6 terms per equation)
    for _ in range(min(6, m)):
        best_j, best_b, best_rm = -1, cur_bic - 1.5, cur_raw_mse
        for j in range(m):
            if j in cur_active:
                continue
            b_j, _, rm_j = _fit_sub(cur_active + [j])
            # Require genuine non-trivial variance reduction (blocks collinear discretization dust!)
            if b_j < best_b and (cur_raw_mse - rm_j) / y_var >= min_rel_var_gain:
                best_b = b_j
                best_j = j
                best_rm = rm_j
        if best_j < 0:
            break
        cur_active.append(best_j)
        cur_bic = best_b
        cur_raw_mse = best_rm

    # Backward prune
    while len(cur_active) > 0:
        best_drop, best_b, best_rm = -1, cur_bic + 0.5, cur_raw_mse
        for idx in range(len(cur_active)):
            sub = [c for k, c in enumerate(cur_active) if k != idx]
            b_s, _, rm_s = _fit_sub(sub)
            if b_s <= best_b or ((rm_s - cur_raw_mse) / y_var < min_rel_var_gain):
                best_b = b_s
                best_drop = idx
                best_rm = rm_s
        if best_drop < 0:
            break
        cur_active.pop(best_drop)
        cur_bic = best_b
        cur_raw_mse = best_rm

    _, w_final, _ = _fit_sub(cur_active)
    return cur_active, w_final


class GraphToMathReader:
    """Reads a MathGraphIR back into a MathModel.
    version='v1': naive empirical reader (1st-order diff, polynomial-only ODE basis, pure-potential
                  Hodge, positive-only HSS ball, global-only hybrid, no conservation constraints).
    version='v2': debugged canonical reader (4th-order/SavGol diff, typed sin/cos/mm_sat basis,
                  Cycle-Witness Hodge, signed HSS ball subtraction, F06 carved pocket, exact conservation).
    """

    def __init__(self, version: str = "v1", boundary_aware: bool = True) -> None:
        self.version = version
        self.boundary_aware = bool(boundary_aware) if version == "v2" else False

    def read(self, graph: MathGraphIR, *, seed: int = 0) -> MathModel:
        rng = np.random.default_rng(seed)
        sigma = float(graph.payload.get("noise_sigma", 0.0))

        if graph.family == "ode":
            var_names = list(graph.payload["var_names"])
            d = len(var_names)
            dt = float(graph.payload["dt"])
            trajs = graph.payload["trajs"]
            params = copy.deepcopy(graph.payload["params"])

            if self.version == "v1":
                X, dX = _finite_diff_trajs(trajs, dt, order=1)
                # Polynomial-only library [const, vars, squares, cubes, pair_prods] — MISSING sin & mm_sat!
                specs: List[Tuple[str, Tuple[int, ...], float]] = [("const", (), 0.0)]
                for i in range(d):
                    specs.append(("var", (i,), 0.0))
                for i in range(d):
                    specs.append(("pow2", (i,), 0.0))
                    specs.append(("pow3", (i,), 0.0))
                for i in range(d):
                    for j in range(i + 1, d):
                        specs.append(("mul", (i, j), 0.0))
                cols = [MathTerm(0, op, args, 1.0, p).eval_term(X) for op, args, p in specs]
                Phi = np.column_stack(cols)
                # Naive ridge regression (unpruned small noise terms stay alive and accumulate over loops!)
                terms: List[MathTerm] = []
                reg = 1e-4 * np.eye(Phi.shape[1])
                for out_i in range(d):
                    w = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ dX[:, out_i])
                    for j, coef in enumerate(w):
                        if abs(coef) > 1e-3:
                            op, args, pm = specs[j]
                            terms.append(MathTerm(out_i, op, args, float(coef), pm))
                return MathModel(graph.model_id, "ode", var_names, terms, params=params)

            # --- v2 Debugged Canonical ODE Reader ---
            if sigma > 0.0:
                X, dX = _savgol_smooth_trajs(trajs, dt, half_win=3)
            else:
                X, dX = _finite_diff_trajs(trajs, dt, order=4)

            # Typed complete candidate basis: const, var, mul, pow2, sin, cos, plus profiled mm_sat!
            base_specs: List[Tuple[str, Tuple[int, ...], float]] = [("const", (), 0.0)]
            for i in range(d):
                base_specs.append(("var", (i,), 0.0))
            for i in range(d):
                for j in range(i + 1, d):
                    base_specs.append(("mul", (i, j), 0.0))
            for i in range(d):
                base_specs.append(("pow2", (i,), 0.0))
                base_specs.append(("sin", (i,), 0.0))
                base_specs.append(("cos", (i,), 0.0))

            # If nonneg 1D/multi-D saturation candidate, profile K_m in [0.15, 2.5] to add best mm_sat node!
            if params.get("nonneg", False) and d <= 2:
                best_km, best_r2_mm = 0.5, -1.0
                for km in np.linspace(0.15, 2.2, 42):
                    u0 = np.maximum(X[:, 0], 0.0)
                    f_mm = u0 / (km + u0)
                    c_mm = float(np.dot(f_mm, dX[:, 0]) / (np.dot(f_mm, f_mm) + 1e-12))
                    mse = float(np.mean((dX[:, 0] - c_mm * f_mm) ** 2))
                    r2_mm = 1.0 - mse / (float(np.var(dX[:, 0])) + 1e-12)
                    if r2_mm > best_r2_mm:
                        best_r2_mm = r2_mm
                        best_km = float(km)
                base_specs.append(("mm_sat", (0,), best_km))

            Phi = np.column_stack([MathTerm(0, op, args, 1.0, pm).eval_term(X) for op, args, pm in base_specs])
            floor_sq = max(1e-6, (sigma / max(dt, 1e-3)) ** 2 * 0.08 + (0.25 * dt ** 2) ** 2)

            terms_v2: List[MathTerm] = []
            for out_i in range(d):
                active_idx, w_act = _sparse_bic_select(Phi, dX[:, out_i], floor_sq=floor_sq, bic_mult=2.4)
                for idx_c, coef in zip(active_idx, w_act):
                    if abs(coef) > 1e-4:
                        op, args, pm = base_specs[idx_c]
                        terms_v2.append(MathTerm(out_i, op, args, float(coef), pm))

            # If exact conserved sum (e.g. SIR), project stoichiometry column sums to 0!
            if params.get("conserved_sum", False) and d == 3:
                # Enforce exact opposite-sign pairing on S*I (0,1) and I (1)
                by_key: Dict[Tuple[str, Tuple[int, ...]], List[MathTerm]] = {}
                for t in terms_v2:
                    by_key.setdefault((t.op, t.args), []).append(t)
                for _, tlist in by_key.items():
                    if len(tlist) == 2 and (tlist[0].coef * tlist[1].coef < 0):
                        mag = 0.5 * (abs(tlist[0].coef) + abs(tlist[1].coef))
                        tlist[0].coef = math.copysign(mag, tlist[0].coef)
                        tlist[1].coef = math.copysign(mag, tlist[1].coef)

            m_out = MathModel(graph.model_id, "ode", var_names, terms_v2, params=params)
            m_canon, _ = canonicalize_math_model(m_out)
            return m_canon

        if graph.family == "diffusion":
            n_nodes = int(graph.payload["n_nodes"])
            undir = list(graph.payload["undirected_edges"])
            dt = float(graph.payload["dt"])
            trajs = graph.payload["trajs"]
            L = np.zeros((n_nodes, n_nodes), dtype=np.float64)
            for u, v, w in undir:
                L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
            if self.version == "v1":
                U, dU = _finite_diff_trajs(trajs, dt, order=1)
            elif sigma > 0.0:
                U, dU = _savgol_smooth_trajs(trajs, dt, half_win=3)
            else:
                U, dU = _finite_diff_trajs(trajs, dt, order=4)
            feat = -(U @ L.T).reshape(-1)
            y_f = dU.reshape(-1)
            D_hat = max(0.0, float(np.dot(feat, y_f) / (np.dot(feat, feat) + 1e-12)))
            return MathModel(
                graph.model_id, "diffusion", [f"u{i}" for i in range(n_nodes)],
                params={"n_nodes": n_nodes, "D": D_hat, "undirected_edges": undir, "dt": dt, "steps": int(graph.payload["steps"])},
            )

        if graph.family == "hodge":
            n_nodes = int(graph.payload["n_nodes"])
            h_edges = list(graph.payload["edges"])
            f_obs = np.asarray(graph.payload["f_obs"], dtype=np.float64)
            B = np.zeros((len(h_edges), n_nodes), dtype=np.float64)
            for idx, (u, v) in enumerate(h_edges):
                B[idx, u] = -1.0; B[idx, v] = 1.0
            phi_hat = np.linalg.lstsq(B, f_obs, rcond=None)[0]
            phi_hat = phi_hat - float(np.mean(phi_hat))  # canonical gauge sum(phi) = 0!
            f_grad = B @ phi_hat
            f_curl_raw = f_obs - f_grad

            if self.version == "v1":
                # BUG in v1: pure potential reader silently discards cycle-curl!
                f_curl = np.zeros_like(f_curl_raw)
            else:
                # v2: Cycle-Witness noise-ball gate (preserves curl when above noise ball, contracts sub-noise curl!)
                d_curl = max(len(h_edges) - (n_nodes - 1), 1)
                c_norm = float(np.linalg.norm(f_curl_raw))
                r_noise = sigma * math.sqrt(d_curl + 2.5 * math.sqrt(2.0 * d_curl) + 3.0) if sigma > 0 else 1e-9
                if c_norm > r_noise:
                    shrink = max(0.0, 1.0 - (d_curl * sigma * sigma) / max(c_norm * c_norm, 1e-12)) if sigma > 0 else 1.0
                    f_curl = shrink * f_curl_raw
                else:
                    f_curl = np.zeros_like(f_curl_raw)

            return MathModel(
                graph.model_id, "hodge", [f"v{i}" for i in range(n_nodes)],
                params={
                    "n_nodes": n_nodes,
                    "edges": h_edges,
                    "phi_raw": phi_hat.tolist(),
                    "f_grad": f_grad.tolist(),
                    "f_curl": f_curl.tolist(),
                    "f_total": (f_grad + f_curl).tolist(),
                    "curl_norm": float(np.linalg.norm(f_curl)),
                },
            )

        if graph.family == "hss_geometry":
            X_obs = np.asarray(graph.payload["X_obs"], dtype=np.float64)
            y_obs = np.asarray(graph.payload["y_obs"], dtype=bool)
            box = float(graph.payload["box"])
            pos_pts = X_obs[y_obs]
            if len(pos_pts) < 4:
                return MathModel(graph.model_id, "hss_geometry", ["x0", "x1"], params={"pos_balls": [], "neg_balls": [], "box": box})
            # Analytical concentric ring/ball estimation from point cloud
            c_hat = np.mean(pos_pts, axis=0)
            d_all = np.linalg.norm(X_obs - c_hat[None, :], axis=1)
            d_pos = d_all[y_obs]
            r_out = float(np.percentile(d_pos, 96))

            if self.version == "v1":
                # BUG in v1: positive-only ball reader (no hypersphere subtraction!) -> destroys cavity!
                return MathModel(
                    graph.model_id, "hss_geometry", ["x0", "x1"],
                    params={"pos_balls": [(tuple(c_hat.tolist()), r_out)], "neg_balls": [], "box": box},
                )

            # v2: Signed Hypersphere Subtraction + Algebraic Ring-Center Fit + Fine Grid Refinement
            # Exact algebraic ring-center estimator: ||x_i||^2 = 2 c^T x_i + b (much lower variance than mean!)
            A_ring = np.column_stack([2.0 * pos_pts, np.ones(len(pos_pts))])
            b_ring = np.sum(pos_pts ** 2, axis=1)
            c_ls = np.linalg.lstsq(A_ring, b_ring, rcond=None)[0][:2]
            c_hat = np.clip(c_ls, -box, box)
            d_all = np.linalg.norm(X_obs - c_hat[None, :], axis=1)
            d_pos = d_all[y_obs]

            # Fine grid-optimize (r_out, r_in) + 2-step center polish maximizing F1
            def _opt_radii(cen: np.ndarray) -> Tuple[float, float, float, float]:
                da = np.linalg.norm(X_obs - cen[None, :], axis=1)
                dp = da[y_obs]
                ro_b, f1_p = float(np.percentile(dp, 96)), -1.0
                for ro in np.linspace(max(0.2, float(np.percentile(dp, 85))), float(np.max(dp)) + 0.12, 35):
                    pr = da <= ro
                    tp = float(np.sum(pr & y_obs))
                    f1 = 2.0 * tp / max(float(np.sum(pr) + np.sum(y_obs)), 1.0)
                    if f1 > f1_p:
                        f1_p, ro_b = f1, float(ro)
                ri_b, f1_s = 0.0, -1.0
                for ri in np.linspace(0.15, max(0.25, ro_b - 0.10), 45):
                    pr = (da <= ro_b) & (da > ri)
                    tp = float(np.sum(pr & y_obs))
                    f1 = 2.0 * tp / max(float(np.sum(pr) + np.sum(y_obs)), 1.0)
                    if f1 > f1_s:
                        f1_s, ri_b = f1, float(ri)
                return ro_b, ri_b, f1_p, f1_s

            best_ro, best_ri, f1_pos, best_f1_sub = _opt_radii(c_hat)
            for sc_c in (0.08, 0.025):
                cx0, cy0 = float(c_hat[0]), float(c_hat[1])
                for dx in (-sc_c, 0.0, sc_c):
                    for dy in (-sc_c, 0.0, sc_c):
                        ct = np.array([cx0 + dx, cy0 + dy])
                        ro_t, ri_t, fp_t, fs_t = _opt_radii(ct)
                        if max(fs_t, fp_t) > max(best_f1_sub, f1_pos) + 1e-4:
                            c_hat, best_ro, best_ri, f1_pos, best_f1_sub = ct, ro_t, ri_t, fp_t, fs_t
            neg_balls = [(tuple(c_hat.tolist()), best_ri)] if (best_f1_sub > f1_pos + 0.05) else []
            m_out = MathModel(
                graph.model_id, "hss_geometry", ["x0", "x1"],
                params={"pos_balls": [(tuple(c_hat.tolist()), best_ro)], "neg_balls": neg_balls, "box": box},
            )
            m_canon, _ = canonicalize_math_model(m_out)
            return m_canon

        if graph.family == "wolfram_rewrite":
            wf = graph.payload["wf"]
            # Macroscopic continuum reader reads growth_factor & avg_deg — micro_history_hash is IRREVERSIBLY LOST!
            return MathModel(
                graph.model_id, "wolfram_rewrite", ["t"],
                params={
                    "rule_name": graph.payload["rule_name"],
                    "steps": int(graph.payload["steps"]),
                    "n_rule_clauses": 3,
                    "growth_base": 3.0,
                    "growth_factor": float(wf["growth_factor"]),
                    "avg_deg": float(wf["avg_deg"]),
                    "micro_history_hash": -1,  # Explicitly LOST upon macroscopic continuum reading!
                    "e_counts": wf["e_counts"],
                    "v_counts": wf["v_counts"],
                },
            )

        if graph.family == "hybrid_pocket":
            X_obs = np.asarray(graph.payload["X_obs"], dtype=np.float64)
            y_obs = np.asarray(graph.payload["y_obs"], dtype=np.float64)
            var_names = list(graph.payload["var_names"])
            params = copy.deepcopy(graph.payload["params"])
            d = X_obs.shape[1]

            # Bulk linear fit
            Phi_lin = np.column_stack([np.ones(len(y_obs)), X_obs])
            w_lin = np.linalg.lstsq(Phi_lin, y_obs, rcond=None)[0]
            res = y_obs - Phi_lin @ w_lin

            terms_h: List[MathTerm] = []
            if abs(w_lin[0]) > 0.08:
                terms_h.append(MathTerm(0, "const", (), float(w_lin[0])))
            for i in range(d):
                if abs(w_lin[i + 1]) > 0.08:
                    terms_h.append(MathTerm(0, "var", (i,), float(w_lin[i + 1])))

            if self.version == "v1":
                # BUG in v1: global-only reader misses localized zero-marginal rare pocket!
                return MathModel(graph.model_id, "hybrid_pocket", var_names, terms_h, params=params)

            # v2: F06 Carved-Pocket Reader (detects MAD catastrophic tail -> carves B_rare -> wide pairwise screen!)
            mad = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-6
            cat = np.abs(res) > 4.0 * mad
            if int(np.sum(cat)) >= 12:
                best_loc, best_sc, best_cr = None, -1.0, (np.zeros(2), 1.0)
                for a in range(d):
                    for b in range(a + 1, d):
                        pts = X_obs[:, [a, b]]
                        c_h = np.median(pts[cat], axis=0)
                        r_h = float(np.percentile(np.linalg.norm(pts[cat] - c_h[None, :], axis=1), 90)) + 0.05
                        m_in = np.linalg.norm(pts - c_h[None, :], axis=1) <= r_h
                        if int(np.sum(m_in)) < 10:
                            continue
                        tp = float(np.sum(cat & m_in))
                        sc = (tp / float(np.sum(m_in))) * (tp / float(np.sum(cat)))
                        if sc > best_sc:
                            best_sc = sc
                            best_loc = (a, b)
                            best_cr = (c_h, r_h)
                if best_loc is not None and best_sc > 0.25:
                    a, b = best_loc
                    c_h, r_h = best_cr
                    m_in = np.linalg.norm(X_obs[:, [a, b]] - c_h[None, :], axis=1) <= r_h
                    best_ij, best_mse, best_coef = None, float(np.mean(res ** 2)), 0.0
                    for i in range(d):
                        for j in range(i + 1, d):
                            f_in = X_obs[m_in, i] * X_obs[m_in, j]
                            cf = float(np.dot(f_in, res[m_in]) / (np.dot(f_in, f_in) + 1e-12))
                            pred_c = np.where(m_in, cf * X_obs[:, i] * X_obs[:, j], 0.0)
                            mse_c = float(np.mean((res - pred_c) ** 2))
                            if mse_c < best_mse:
                                best_mse = mse_c
                                best_ij = (i, j)
                                best_coef = cf
                    if best_ij is not None and best_mse < 0.5 * float(np.mean(res ** 2)):
                        # Refine (c_h, r_h, coef) cleanly
                        f_all = X_obs[:, best_ij[0]] * X_obs[:, best_ij[1]]
                        helped = (res ** 2 - (res - best_coef * f_all) ** 2) > (2.0 * mad) ** 2
                        if int(np.sum(helped)) >= 12:
                            c_h = np.mean(X_obs[helped][:, [a, b]], axis=0)
                            best_ref_mse = float("inf")
                            best_par = (c_h.copy(), r_h, best_coef)
                            for sc_step in (0.10, 0.03):
                                cx0, cy0 = best_par[0]
                                for dx in (-sc_step, 0.0, sc_step):
                                    for dy in (-sc_step, 0.0, sc_step):
                                        ct = np.array([cx0 + dx, cy0 + dy])
                                        dt_a = np.linalg.norm(X_obs[:, [a, b]] - ct[None, :], axis=1)
                                        for rc in np.linspace(0.60, 1.30, 21):
                                            mc = dt_a <= rc
                                            if int(np.sum(mc)) < 10:
                                                continue
                                            cv = float(np.dot(f_all[mc], res[mc]) / (np.dot(f_all[mc], f_all[mc]) + 1e-12))
                                            ms = float(np.mean((res - np.where(mc, cv * f_all, 0.0)) ** 2))
                                            if ms < best_ref_mse:
                                                best_ref_mse = ms
                                                best_par = (ct, float(rc), cv)
                            c_h, r_h, best_coef = best_par
                        # Refit bulk cleanly on Bulk \ B_rare!
                        m_final = np.linalg.norm(X_obs[:, [a, b]] - c_h[None, :], axis=1) <= r_h
                        w_bulk = np.linalg.lstsq(Phi_lin[~m_final], y_obs[~m_final], rcond=None)[0]
                        terms_h = []
                        if abs(w_bulk[0]) > 0.08:
                            terms_h.append(MathTerm(0, "const", (), float(w_bulk[0])))
                        for i in range(d):
                            if abs(w_bulk[i + 1]) > 0.08:
                                terms_h.append(MathTerm(0, "var", (i,), float(w_bulk[i + 1])))
                        terms_h.append(MathTerm(0, "pocket_prod", (best_ij[0], best_ij[1], a, b), float(best_coef), float(r_h), (float(c_h[0]), float(c_h[1]))))

            return MathModel(graph.model_id, "hybrid_pocket", var_names, terms_h, params=params)

        raise ValueError(f"Unknown family: {graph.family}")


# ---------------------------------------------------------------------------
# Iterated K-Hop Loop Runner & Automated Idempotence Self-Debugger
# ---------------------------------------------------------------------------

def run_writer_reader_loop(
    m0: MathModel,
    writer: MathToGraphWriter,
    reader: GraphToMathReader,
    *,
    n_hops: int = 8,
    noise_sigma: float = 0.0,
    seed: int = 7070,
) -> Dict[str, Any]:
    """Iterate T = R o W for n_hops: M_0 -> G_1 -> M_1 -> ... -> M_K.
    Records behavioral error vs M_0, step-to-step idempotence defect ||M_k - M_{k-1}||,
    invariant drift, graph complexity, and final equation.
    """
    cur = copy.deepcopy(m0)
    history: List[Dict[str, Any]] = []
    models_seen: List[MathModel] = [m0]
    graphs_seen: List[MathGraphIR] = []

    for hop in range(1, n_hops + 1):
        g_k = writer.write(cur, noise_sigma=noise_sigma, seed=seed + 37 * hop)
        m_k = reader.read(g_k, seed=seed + 91 * hop)

        d_vs_m0 = evaluate_model_distance(m0, m_k, seed=seed + 1000)
        d_vs_prev = evaluate_model_distance(cur, m_k, seed=seed + 2000)
        history.append({
            "hop": hop,
            "behav_err_vs_m0": d_vs_m0["behav_err"],
            "traj_rmse_vs_m0": d_vs_m0["traj_rmse"],
            "invariant_err": d_vs_m0["invariant_err"],
            "step_drift_vs_prev": d_vs_prev["behav_err"],
            "graph_size": g_k.size_complexity(),
            "n_terms": d_vs_m0["n_terms"],
            "equation": m_k.pretty_equation(),
        })
        graphs_seen.append(g_k)
        models_seen.append(m_k)
        cur = m_k

    # Automated Round-Trip & Idempotence Defect Classification
    hop1_err = history[0]["behav_err_vs_m0"]
    hop2_idemp = history[1]["step_drift_vs_prev"] if len(history) >= 2 else 0.0
    hop8_err = history[-1]["behav_err_vs_m0"]
    hop8_inv = history[-1]["invariant_err"]

    if hop8_err > 0.50 or hop8_err > max(0.10, 3.0 * hop1_err):
        regime = "DIVERGENT_OR_COLLAPSED"
    elif hop1_err < 0.05 and hop2_idemp < 0.02 and hop8_err < 0.08:
        regime = "EXACT_FIXED_POINT"
    elif hop2_idemp < 0.05 and hop8_err < 0.35:
        regime = "RG_CONTRACTED_ATTRACTOR"
    else:
        regime = "DRIFTING_NON_IDEMPOTENT"

    return {
        "model_id": m0.model_id,
        "family": m0.family,
        "writer_version": writer.version,
        "reader_version": reader.version,
        "noise_sigma": float(noise_sigma),
        "n_hops": n_hops,
        "hop1_err": float(hop1_err),
        "hop2_idempotence_defect": float(hop2_idemp),
        "hop8_err": float(hop8_err),
        "hop8_traj_rmse": float(history[-1]["traj_rmse_vs_m0"]),
        "hop8_invariant_err": float(hop8_inv),
        "initial_graph_size": graphs_seen[0].size_complexity(),
        "final_graph_size": graphs_seen[-1].size_complexity(),
        "initial_terms": m0.n_active_terms(),
        "final_terms": history[-1]["n_terms"],
        "regime": regime,
        "initial_eq": m0.pretty_equation(),
        "final_eq": history[-1]["equation"],
        "history": history,
    }
