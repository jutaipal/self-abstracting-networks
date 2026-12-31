"""
math_graph_ir.py
Unified Typed Math-Graph Intermediate Representation (MathGraphIR), 12-Model Diverse Math Zoo,
and Iterated Loop Metrics for `T^k = (Reader o Writer)^k` (`Math_0 -> G_1 -> Math_1 -> ... -> Math_K`).

Models cover 12 distinct mathematical worlds designed to expose real Writer/Reader bugs,
irrelevant gauge losses, finite-resolution RG contractions, Wolfram-style confluence,
and genuine irreversible walls:
  M01_HarmonicOscillator    : Hamiltonian symplectic system (exposes Euler anti-damping blowup!)
  M02_DampedPendulum        : Nonlinear trig ODE (exposes polynomial-only loss of 2pi periodicity!)
  M03_MichaelisMenten       : Rational saturation law (exposes Taylor divergence without 1/(K+S) node!)
  M04_LotkaVolterra         : Asymmetric predator-prey + Casimir invariant (exposes orientation/hyperedge loss!)
  M05_ConservationDiffusion : 12-node weighted graph Laplacian PDE (conservation + additive gauge!)
  M06_BipartiteSIR          : Multi-body stoichiometric reaction hypergraph (exact mass conservation!)
  M07_HodgePotentialCurl    : Potential + cycle-curl field (gauge phi+c loss vs relevant curl loss!)
  M08_ConcentricShell_HSS   : Signed hypersphere subtraction + disconnected redundant negative ball!
  M09_LorenzChaos           : 3D strange attractor (trajectory point-identity LOST vs ODE law PRESERVED!)
  M10_AlgebraicGaugeTwin    : Syntactically bloated twin of linear system (Wolfram confluence test!)
  M11_WolframHypergraphRule : Discrete local edge-subdivision/triangle rewrite -> macroscopic growth law!
  M12_HybridRarePocket_F06  : Bulk linear law + localized zero-marginal rare pocket (piecewise loss!)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# 1. Unified Typed Math-Graph IR (Nodes + Typed Oriented Hyperedges)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GraphNode:
    node_id: str
    role: str  # "var" | "factor" | "site" | "ball_pos" | "ball_neg" | "pocket" | "rew_vertex"
    attrs: Tuple[Tuple[str, Any], ...] = ()

    def attr_dict(self) -> Dict[str, Any]:
        return dict(self.attrs)


@dataclass(frozen=True)
class GraphEdge:
    src: str
    dst: str
    role: str  # "in" | "out" | "conductance" | "oriented_flux" | "nerve_overlap" | "rew_edge"
    weight: float = 1.0
    order: int = 1


@dataclass
class MathGraphIR:
    """Finite typed graph/hypergraph representation written by W(Math) and read by R(Graph)."""
    model_id: str
    family: str  # "ode" | "diffusion" | "hodge" | "hss_geometry" | "wolfram_rewrite" | "hybrid_pocket"
    nodes: List[GraphNode]
    edges: List[GraphEdge]
    integrator: str = "euler"
    canonical: bool = False
    payload: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def size_complexity(self) -> int:
        return len(self.nodes) + len(self.edges)


# ---------------------------------------------------------------------------
# 2. Unified Math Model Specification (Symbolic Terms + Executable Semantics)
# ---------------------------------------------------------------------------

@dataclass
class MathTerm:
    """One symbolic term contributing `coef * op(args)` to target equation `target_idx`."""
    target_idx: int
    op: str  # "const" | "var" | "mul" | "pow2" | "pow3" | "sin" | "cos" | "mm_sat" | "pocket_prod"
    args: Tuple[int, ...] = ()
    coef: float = 1.0
    param: float = 0.0  # e.g. K_m in mm_sat: u / (param + u), or radius in pocket_prod
    extra: Tuple[Any, ...] = ()

    def eval_term(self, X: np.ndarray) -> np.ndarray:
        """Evaluate term on array X of shape (N, d)."""
        n = X.shape[0]
        if self.op == "const":
            return np.full(n, self.coef, dtype=np.float64)
        if self.op == "var":
            return self.coef * X[:, self.args[0]]
        if self.op == "mul":
            out = np.ones(n, dtype=np.float64)
            for idx in self.args:
                out = out * X[:, idx]
            return self.coef * out
        if self.op == "pow2":
            return self.coef * (X[:, self.args[0]] ** 2)
        if self.op == "pow3":
            return self.coef * (X[:, self.args[0]] ** 3)
        if self.op == "sin":
            return self.coef * np.sin(X[:, self.args[0]])
        if self.op == "cos":
            return self.coef * np.cos(X[:, self.args[0]])
        if self.op == "mm_sat":
            u = np.maximum(X[:, self.args[0]], 0.0)
            km = max(float(self.param), 1e-4)
            return self.coef * (u / (km + u))
        if self.op == "hill_sat":
            # Cooperative Hill kinetics: u^n / (K^n + u^n), extra = (n_hill,)
            u = np.maximum(X[:, self.args[0]], 0.0)
            km = max(float(self.param), 1e-4)
            n_h = float(self.extra[0]) if self.extra else 2.0
            un = u ** n_h
            return self.coef * (un / ((km ** n_h) + un))
        if self.op == "mul_pow2":
            # Mixed cubic hyperedge: x_i^2 * x_j (e.g. Van der Pol nonlinear damping)
            return self.coef * (X[:, self.args[0]] ** 2) * X[:, self.args[1]]
        if self.op == "pocket_prod":
            # args = (i, j, loc_a, loc_b), param = radius, extra = (cx, cy)
            i, j, la, lb = self.args
            cx, cy = float(self.extra[0]), float(self.extra[1])
            d_loc = np.sqrt((X[:, la] - cx) ** 2 + (X[:, lb] - cy) ** 2)
            mask = d_loc <= float(self.param)
            return np.where(mask, self.coef * X[:, i] * X[:, j], 0.0)
        raise ValueError(f"Unknown op: {self.op}")

    def canonical_key(self) -> Tuple[Any, ...]:
        args_norm = tuple(sorted(self.args)) if self.op == "mul" else self.args
        return (self.target_idx, self.op, args_norm, round(float(self.param), 4), self.extra)


@dataclass
class MathModel:
    """Interpretable math model across all 6 mathematical families in the 12-model zoo."""
    model_id: str
    family: str  # "ode" | "diffusion" | "hodge" | "hss_geometry" | "wolfram_rewrite" | "hybrid_pocket"
    var_names: List[str]
    terms: List[MathTerm] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)
    gauge_bloat_terms: int = 0  # counts explicit algebraic/gauge redundancies present in initial expression

    def rhs_ode(self, X: np.ndarray) -> np.ndarray:
        """Evaluate vectorized ODE RHS or static regression map on X (N, d) -> (N, n_out)."""
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n_out = int(self.params.get("n_out", len(self.var_names)))
        out = np.zeros((X2.shape[0], n_out), dtype=np.float64)
        for term in self.terms:
            if 0 <= term.target_idx < n_out:
                out[:, term.target_idx] += term.eval_term(X2)
        return out

    def n_active_terms(self) -> int:
        if self.family in ("ode", "hybrid_pocket"):
            return sum(1 for t in self.terms if abs(t.coef) > 1e-7)
        if self.family == "hss_geometry":
            return len(self.params.get("pos_balls", [])) + len(self.params.get("neg_balls", []))
        if self.family == "diffusion":
            return 1 + len(self.params.get("undirected_edges", []))
        if self.family == "hodge":
            return 1 + (1 if float(self.params.get("curl_norm", 0.0)) > 1e-6 else 0)
        if self.family == "wolfram_rewrite":
            return int(self.params.get("n_rule_clauses", 2))
        return len(self.terms)

    def pretty_equation(self) -> str:
        if self.family in ("ode", "hybrid_pocket"):
            n_out = int(self.params.get("n_out", len(self.var_names)))
            eqs = []
            for idx in range(n_out):
                lhs = f"d{self.var_names[idx]}/dt" if self.family == "ode" else "y"
                parts = []
                for t in self.terms:
                    if t.target_idx != idx or abs(t.coef) < 1e-6:
                        continue
                    sgn = "+" if t.coef >= 0 else "-"
                    c = abs(t.coef)
                    if t.op == "const":
                        expr = f"{c:.3f}"
                    elif t.op == "var":
                        expr = f"{c:.3f}*{self.var_names[t.args[0]]}"
                    elif t.op == "mul":
                        vn = "*".join(self.var_names[a] for a in t.args)
                        expr = f"{c:.3f}*{vn}"
                    elif t.op == "pow2":
                        expr = f"{c:.3f}*{self.var_names[t.args[0]]}^2"
                    elif t.op == "pow3":
                        expr = f"{c:.3f}*{self.var_names[t.args[0]]}^3"
                    elif t.op in ("sin", "cos"):
                        expr = f"{c:.3f}*{t.op}({self.var_names[t.args[0]]})"
                    elif t.op == "mm_sat":
                        vn = self.var_names[t.args[0]]
                        expr = f"{c:.3f}*{vn}/({t.param:.3f}+{vn})"
                    elif t.op == "hill_sat":
                        vn = self.var_names[t.args[0]]
                        n_h = int(t.extra[0]) if t.extra else 2
                        expr = f"{c:.3f}*{vn}^{n_h}/({t.param:.3f}^{n_h}+{vn}^{n_h})"
                    elif t.op == "mul_pow2":
                        expr = f"{c:.3f}*{self.var_names[t.args[0]]}^2*{self.var_names[t.args[1]]}"
                    elif t.op == "pocket_prod":
                        i, j, la, lb = t.args
                        expr = f"{c:.3f}*{self.var_names[i]}*{self.var_names[j]}*1[B(({t.extra[0]:.2f},{t.extra[1]:.2f}),{t.param:.2f})]"
                    else:
                        expr = f"{c:.3f}*{t.op}"
                    parts.append(f"{sgn} {expr}")
                rhs = " ".join(parts).lstrip("+ ") if parts else "0"
                eqs.append(f"{lhs} = {rhs}")
            return "; ".join(eqs)
        if self.family == "diffusion":
            return f"du/dt = -{self.params['D']:.4f} * L_w u  (|E|={len(self.params['undirected_edges'])})"
        if self.family == "hodge":
            gn = float(np.linalg.norm(self.params.get("f_grad", [0.0])))
            cn = float(np.linalg.norm(self.params.get("f_curl", [0.0])))
            return f"f = edge_diff(phi) [||grad||={gn:.3f}] + f_curl [||curl||={cn:.3f}]"
        if self.family == "hss_geometry":
            ps = [f"B({tuple(round(v,2) for v in c)}, {r:.2f})" for c, r in self.params["pos_balls"]]
            ns = [f"B({tuple(round(v,2) for v in c)}, {r:.2f})" for c, r in self.params["neg_balls"]]
            return f"({' ∪ '.join(ps)}) \\ ({' ∪ '.join(ns)})" if ns else " ∪ ".join(ps)
        if self.family == "wolfram_rewrite":
            return (
                f"Rule({self.params['rule_name']}) -> |V|(t) ~ {self.params.get('growth_base', 1.0):.3f} * "
                f"({self.params.get('growth_factor', 2.0):.3f})^t, avg_deg={self.params.get('avg_deg', 2.0):.3f}"
            )
        return self.model_id


# ---------------------------------------------------------------------------
# 3. Integrators (Forward Euler vs. Symplectic/RK4) & Wolfram Rewrite Rollout
# ---------------------------------------------------------------------------

def rollout_ode(
    model: MathModel,
    x0: np.ndarray,
    dt: float,
    steps: int,
    integrator: str = "rk4",
    clip_val: float = 1e4,
) -> np.ndarray:
    """Integrate ODE model from x0 (d,) for `steps` steps using 'euler', 'symplectic', or 'rk4'."""
    x = np.asarray(x0, dtype=np.float64).copy()
    traj = np.zeros((steps + 1, len(x)), dtype=np.float64)
    traj[0] = x
    for t in range(steps):
        if integrator == "euler":
            dx = model.rhs_ode(x[None, :])[0]
            x = x + dt * dx
        elif integrator == "symplectic" and len(x) == 2:
            # 4th-order Yoshida symplectic integrator for 2D canonical (q, p):
            # preserves Hamiltonian energy AND achieves O(dt^4) phase accuracy!
            cbrt2 = 2.0 ** (1.0 / 3.0)
            w1 = 1.0 / (2.0 - cbrt2)
            w0 = -cbrt2 / (2.0 - cbrt2)
            c_coeffs = (0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1)
            d_coeffs = (w1, w0, w1, 0.0)
            q_cur, p_cur = float(x[0]), float(x[1])
            for c_k, d_k in zip(c_coeffs, d_coeffs):
                if c_k != 0.0:
                    dq = float(model.rhs_ode(np.array([[q_cur, p_cur]]))[0, 0])
                    q_cur += c_k * dt * dq
                if d_k != 0.0:
                    dp = float(model.rhs_ode(np.array([[q_cur, p_cur]]))[0, 1])
                    p_cur += d_k * dt * dp
            x = np.array([q_cur, p_cur], dtype=np.float64)
        else:
            k1 = model.rhs_ode(x[None, :])[0]
            k2 = model.rhs_ode((x + 0.5 * dt * k1)[None, :])[0]
            k3 = model.rhs_ode((x + 0.5 * dt * k2)[None, :])[0]
            k4 = model.rhs_ode((x + dt * k3)[None, :])[0]
            x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x = np.clip(x, -clip_val, clip_val)
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=clip_val, posinf=clip_val, neginf=-clip_val)
        traj[t + 1] = x
    return traj


def rollout_wolfram_hypergraph(
    rule_name: str,
    steps: int = 5,
    init_edges: Optional[List[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Discrete Wolfram-style local graph rewrite system.
    Rule 'triangle_subdivide': every directed edge (u, v) spawns a fresh vertex w and rewrites to
    {(u, w), (w, v), (u, v)} — exponential vertex growth |V_t| = 3 + 3*(3^t - 1)/2, deterministic
    macroscopic power/exponential law, while micro vertex-creation order grows exponentially!
    """
    edges = list(init_edges) if init_edges is not None else [(0, 1), (1, 2), (2, 0)]
    next_v = max(max(u, v) for u, v in edges) + 1
    v_counts = [next_v]
    e_counts = [len(edges)]
    avg_degs = [2.0 * len(edges) / max(next_v, 1)]
    creation_order_hash = 0

    for step in range(steps):
        new_edges: List[Tuple[int, int]] = []
        for idx, (u, v) in enumerate(edges):
            w = next_v
            next_v += 1
            creation_order_hash = (creation_order_hash * 31 + u * 7 + v * 13 + w) % 1_000_000_007
            if rule_name == "triangle_subdivide":
                new_edges.append((u, w))
                new_edges.append((w, v))
                new_edges.append((u, v))
            else:
                # Edge subdivision (linear path doubling): (u, v) -> (u, w), (w, v)
                new_edges.append((u, w))
                new_edges.append((w, v))
        edges = new_edges
        v_counts.append(next_v)
        e_counts.append(len(edges))
        avg_degs.append(2.0 * len(edges) / max(next_v, 1))

    # Fit macroscopic exponential growth |E_t| = E_0 * g^t
    ratios = [e_counts[t + 1] / max(e_counts[t], 1) for t in range(len(e_counts) - 1)]
    growth_factor = float(np.mean(ratios))
    return {
        "rule_name": rule_name,
        "v_counts": v_counts,
        "e_counts": e_counts,
        "avg_degs": avg_degs,
        "final_n_nodes": next_v,
        "final_n_edges": len(edges),
        "growth_factor": growth_factor,
        "avg_deg": float(avg_degs[-1]),
        "micro_history_hash": int(creation_order_hash),
    }


# ---------------------------------------------------------------------------
# 4. The 12-Model Diverse Zoo
# ---------------------------------------------------------------------------

def build_12_model_zoo(seed: int = 7070) -> Dict[str, MathModel]:
    """Construct all 12 diverse math models for iterated Writer <-> Reader loop debugging."""
    rng = np.random.default_rng(seed)
    zoo: Dict[str, MathModel] = {}

    # M01: Harmonic Oscillator (Hamiltonian, conserved E = 0.5*(p^2 + w^2 q^2), w=1.5)
    zoo["M01_HarmonicOscillator"] = MathModel(
        model_id="M01_HarmonicOscillator",
        family="ode",
        var_names=["q", "p"],
        terms=[
            MathTerm(0, "var", (1,), coef=1.0),
            MathTerm(1, "var", (0,), coef=-2.25),
        ],
        params={"dt": 0.08, "steps": 80, "domain_box": 2.0, "hamiltonian_w2": 2.25, "x0_list": [[1.5, 0.0], [0.0, 2.0], [1.0, -1.2]]},
    )

    # M02: Damped Nonlinear Pendulum (trig nonlinearity sin(theta), periodic mod 2pi!)
    zoo["M02_DampedPendulum"] = MathModel(
        model_id="M02_DampedPendulum",
        family="ode",
        var_names=["th", "w"],
        terms=[
            MathTerm(0, "var", (1,), coef=1.0),
            MathTerm(1, "sin", (0,), coef=-1.8),
            MathTerm(1, "var", (1,), coef=-0.35),
        ],
        params={"dt": 0.06, "steps": 90, "domain_box": 3.0, "x0_list": [[2.6, 0.0], [-2.5, 0.5], [1.4, -1.2]]},
    )

    # M03: Michaelis-Menten Enzyme Saturation (rational denominator K_m + S!)
    zoo["M03_MichaelisMenten"] = MathModel(
        model_id="M03_MichaelisMenten",
        family="ode",
        var_names=["S"],
        terms=[
            MathTerm(0, "mm_sat", (0,), coef=-2.4, param=0.65),
        ],
        params={"dt": 0.08, "steps": 75, "domain_box": 4.5, "nonneg": True, "x0_list": [[4.0], [2.5], [1.2]]},
    )

    # M04: Lotka-Volterra Predator-Prey (asymmetric directed 2-body hyperedge + Casimir invariant!)
    zoo["M04_LotkaVolterra"] = MathModel(
        model_id="M04_LotkaVolterra",
        family="ode",
        var_names=["x", "y"],
        terms=[
            MathTerm(0, "var", (0,), coef=1.1),
            MathTerm(0, "mul", (0, 1), coef=-0.45),
            MathTerm(1, "mul", (0, 1), coef=0.30),
            MathTerm(1, "var", (1,), coef=-0.75),
        ],
        params={"dt": 0.05, "steps": 100, "domain_box": 3.5, "nonneg": True, "x0_list": [[2.2, 1.5], [1.2, 2.8], [3.0, 0.9]]},
    )

    # M05: 12-Node Weighted Conservation Diffusion PDE (du/dt = -D L_w u, exact sum=0)
    n_diff = 12
    diff_edges = []
    seen = set()
    for i in range(n_diff):
        j = (i + 1) % n_diff
        e = (min(i, j), max(i, j))
        seen.add(e)
        diff_edges.append((e[0], e[1], round(float(rng.uniform(0.7, 1.4)), 4)))
    while len(diff_edges) < 18:
        u, v = int(rng.integers(0, n_diff)), int(rng.integers(0, n_diff))
        e = (min(u, v), max(u, v))
        if u != v and e not in seen:
            seen.add(e)
            diff_edges.append((e[0], e[1], round(float(rng.uniform(0.6, 1.3)), 4)))
    zoo["M05_ConservationDiffusion"] = MathModel(
        model_id="M05_ConservationDiffusion",
        family="diffusion",
        var_names=[f"u{i}" for i in range(n_diff)],
        params={"n_nodes": n_diff, "D": 0.65, "undirected_edges": diff_edges, "dt": 0.025, "steps": 70},
    )

    # M06: Bipartite Multi-Body SIR Reaction Hypergraph (exact conservation S+I+R = const)
    zoo["M06_BipartiteSIR"] = MathModel(
        model_id="M06_BipartiteSIR",
        family="ode",
        var_names=["S", "I", "R"],
        terms=[
            MathTerm(0, "mul", (0, 1), coef=-0.50),
            MathTerm(1, "mul", (0, 1), coef=0.50),
            MathTerm(1, "var", (1,), coef=-0.20),
            MathTerm(2, "var", (1,), coef=0.20),
        ],
        params={"dt": 0.08, "steps": 90, "domain_box": 1.0, "nonneg": True, "conserved_sum": True,
                "x0_list": [[0.85, 0.12, 0.03], [0.70, 0.25, 0.05], [0.92, 0.06, 0.02]]},
    )

    # M07: Hodge Potential + Non-Conservative Cycle Curl on 4x4 Grid (phi has additive gauge +7.5!)
    h_edges = []
    for r in range(4):
        for c in range(4):
            u = r * 4 + c
            if c + 1 < 4:
                h_edges.append((u, u + 1))
            if r + 1 < 4:
                h_edges.append((u, u + 4))
    B = np.zeros((len(h_edges), 16), dtype=np.float64)
    for idx, (u, v) in enumerate(h_edges):
        B[idx, u] = -1.0
        B[idx, v] = 1.0
    phi_raw = rng.normal(scale=1.0, size=16) + 7.5  # explicit irrelevant additive gauge shift +7.5!
    f_grad = B @ phi_raw
    raw_cyc = np.zeros(len(h_edges), dtype=np.float64)
    emap = {e: idx for idx, e in enumerate(h_edges)}
    for (u, v, sgn) in [(5, 6, +1), (6, 10, +1), (9, 10, -1), (5, 9, -1)]:
        raw_cyc[emap[(u, v)]] = float(sgn)
    f_curl = raw_cyc - B @ np.linalg.lstsq(B, raw_cyc, rcond=None)[0]
    f_curl = 1.2 * f_curl / np.linalg.norm(f_curl)
    zoo["M07_HodgePotentialCurl"] = MathModel(
        model_id="M07_HodgePotentialCurl",
        family="hodge",
        var_names=[f"v{i}" for i in range(16)],
        params={
            "n_nodes": 16,
            "edges": h_edges,
            "phi_raw": phi_raw.tolist(),
            "f_grad": f_grad.tolist(),
            "f_curl": f_curl.tolist(),
            "f_total": (f_grad + f_curl).tolist(),
            "curl_norm": float(np.linalg.norm(f_curl)),
        },
        gauge_bloat_terms=1,  # +7.5 gauge constant
    )

    # M08: Signed Hypersphere-Subtraction Concentric Shell + Disconnected Redundant Negative Ball!
    zoo["M08_ConcentricShell_HSS"] = MathModel(
        model_id="M08_ConcentricShell_HSS",
        family="hss_geometry",
        var_names=["x0", "x1"],
        params={
            "pos_balls": [((0.0, 0.0), 2.10)],
            "neg_balls": [((0.0, 0.0), 1.15), ((9.0, 9.0), 0.50)],  # second neg ball is gauge-redundant!
            "box": 3.0,
        },
        gauge_bloat_terms=1,
    )

    # M09: Lorenz Chaotic Attractor (Lyapunov > 0: trajectory point-identity LOST vs ODE law PRESERVED!)
    # Scaled by 1/10 so coordinates sit comfortably in [-3, 5] while keeping exact chaotic dynamics!
    # Let X = x/10, Y = y/10, Z = z/10 -> dX = 10(Y-X), dY = 28X - Y - 10XZ, dZ = 10XY - (8/3)Z
    zoo["M09_LorenzChaos"] = MathModel(
        model_id="M09_LorenzChaos",
        family="ode",
        var_names=["X", "Y", "Z"],
        terms=[
            MathTerm(0, "var", (1,), coef=10.0),
            MathTerm(0, "var", (0,), coef=-10.0),
            MathTerm(1, "var", (0,), coef=28.0),
            MathTerm(1, "var", (1,), coef=-1.0),
            MathTerm(1, "mul", (0, 2), coef=-10.0),
            MathTerm(2, "mul", (0, 1), coef=10.0),
            MathTerm(2, "var", (2,), coef=-8.0 / 3.0),
        ],
        params={"dt": 0.01, "steps": 180, "domain_box": 3.5, "chaotic": True,
                "x0_list": [[0.1, 0.1, 0.1], [-0.5, 0.8, 1.5], [1.2, -0.6, 2.1]]},
    )

    # M10: Algebraic Gauge Twin (syntactically bloated with cancelling +2u^2 - 2u^2 + 0.0*u*v!)
    # Exact behavior equals du/dt = 1.5*v - 0.5*u, dv/dt = -0.8*u - 0.4*v!
    zoo["M10_AlgebraicGaugeTwin"] = MathModel(
        model_id="M10_AlgebraicGaugeTwin",
        family="ode",
        var_names=["u", "v"],
        terms=[
            MathTerm(0, "pow2", (0,), coef=2.0),
            MathTerm(0, "pow2", (0,), coef=-2.0),       # cancels exactly!
            MathTerm(0, "var", (1,), coef=1.0),
            MathTerm(0, "var", (1,), coef=0.5),         # merges to 1.5*v!
            MathTerm(0, "var", (0,), coef=-0.5),
            MathTerm(0, "const", (), coef=1.25),
            MathTerm(0, "const", (), coef=-1.25),       # cancels exactly!
            MathTerm(1, "var", (0,), coef=-0.8),
            MathTerm(1, "var", (1,), coef=-0.4),
        ],
        params={"dt": 0.06, "steps": 80, "domain_box": 2.5, "x0_list": [[1.8, -0.5], [-1.2, 1.5], [0.6, 1.1]]},
        gauge_bloat_terms=5,
    )

    # M11: Wolfram Local Hypergraph Rewrite Rule (discrete micro history -> macroscopic exponential law)
    wf = rollout_wolfram_hypergraph("triangle_subdivide", steps=4)
    zoo["M11_WolframHypergraphRule"] = MathModel(
        model_id="M11_WolframHypergraphRule",
        family="wolfram_rewrite",
        var_names=["t"],
        params={
            "rule_name": "triangle_subdivide",
            "steps": 4,
            "n_rule_clauses": 3,
            "growth_base": 3.0,
            "growth_factor": wf["growth_factor"],
            "avg_deg": wf["avg_deg"],
            "micro_history_hash": wf["micro_history_hash"],
            "e_counts": wf["e_counts"],
            "v_counts": wf["v_counts"],
        },
    )

    # M12: Hybrid Piecewise Rare-Pocket Law (Bulk linear + localized zero-marginal 3.6*x1*x2!)
    zoo["M12_HybridRarePocket_F06"] = MathModel(
        model_id="M12_HybridRarePocket_F06",
        family="hybrid_pocket",
        var_names=["x0", "x1", "x2", "x3", "x4", "x5"],
        terms=[
            MathTerm(0, "var", (0,), coef=1.8),
            MathTerm(0, "var", (3,), coef=-1.1),
            MathTerm(0, "pocket_prod", (1, 2, 4, 5), coef=3.6, param=0.95, extra=(1.10, -1.00)),
        ],
        params={"n_out": 1, "domain_box": 2.5, "loc_pair": [4, 5], "pocket_center": [1.10, -1.00], "pocket_radius": 0.95},
    )

    return zoo


# ---------------------------------------------------------------------------
# 5. Exact Behavioral, Structural & Invariant Distance Evaluators
# ---------------------------------------------------------------------------

def evaluate_model_distance(
    m_ref: MathModel,
    m_cur: MathModel,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Compare two MathModels across behavioral fidelity, invariant preservation, and complexity."""
    rng = np.random.default_rng(seed)

    if m_ref.family == "ode":
        d = len(m_ref.var_names)
        box = float(m_ref.params.get("domain_box", 2.0))
        if m_ref.params.get("nonneg", False):
            X_probe = rng.uniform(0.05, box, size=(600, d))
            if m_ref.params.get("conserved_sum", False):
                X_probe = X_probe / np.sum(X_probe, axis=1, keepdims=True)
        else:
            X_probe = rng.uniform(-box, box, size=(600, d))

        f_ref = m_ref.rhs_ode(X_probe)
        f_cur = m_cur.rhs_ode(X_probe)
        rhs_rmse = float(np.sqrt(np.mean((f_ref - f_cur) ** 2)))
        rhs_std = float(np.std(f_ref)) + 1e-9
        rhs_rel_err = rhs_rmse / rhs_std

        # Long-horizon rollout divergence (detects symplectic drift & chaotic Lyapunov divergence!)
        dt = float(m_ref.params.get("dt", 0.05))
        steps = int(m_ref.params.get("steps", 80))
        if m_ref.params.get("chaotic", False):
            steps = 1200  # 12s (~11 Lyapunov times!) to honestly expose chaotic trajectory divergence!
        x0 = np.asarray(m_ref.params["x0_list"][0], dtype=np.float64)
        tr_ref = rollout_ode(m_ref, x0, dt, steps, integrator="rk4")
        tr_cur = rollout_ode(m_cur, x0, dt, steps, integrator="rk4")
        traj_rmse = float(np.sqrt(np.mean((tr_ref - tr_cur) ** 2)))

        # Special physical invariant checks
        inv_err = 0.0
        if "hamiltonian_w2" in m_ref.params:
            w2 = float(m_ref.params["hamiltonian_w2"])
            E_tr = 0.5 * (tr_cur[:, 1] ** 2 + w2 * tr_cur[:, 0] ** 2)
            inv_err = float(abs(E_tr[-1] - E_tr[0]) / max(E_tr[0], 1e-9))
        elif m_ref.params.get("conserved_sum", False):
            inv_err = float(np.max(np.abs(np.sum(f_cur, axis=1))))

        # Exact algebraic canonical match on terms
        return {
            "behav_err": float(min(rhs_rel_err, 99.0)),
            "rhs_rmse": float(min(rhs_rmse, 999.0)),
            "traj_rmse": float(min(traj_rmse, 999.0)),
            "invariant_err": float(min(inv_err, 999.0)),
            "n_terms": m_cur.n_active_terms(),
            "ref_terms": m_ref.n_active_terms(),
        }

    if m_ref.family == "diffusion":
        D_ref = float(m_ref.params["D"])
        D_cur = float(m_cur.params["D"])
        n = int(m_ref.params["n_nodes"])
        def _L(ed):
            L = np.zeros((n, n))
            for u, v, w in ed:
                L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
            return L
        L_ref = _L(m_ref.params["undirected_edges"])
        L_cur = _L(m_cur.params["undirected_edges"])
        U_p = rng.normal(size=(200, n))
        f_ref = -D_ref * (U_p @ L_ref.T)
        f_cur = -D_cur * (U_p @ L_cur.T)
        rel = float(np.sqrt(np.mean((f_ref - f_cur) ** 2)) / (np.std(f_ref) + 1e-9))
        inv_err = float(np.max(np.abs(np.sum(f_cur, axis=1))))
        return {"behav_err": rel, "rhs_rmse": rel, "traj_rmse": abs(D_cur - D_ref) / max(D_ref, 1e-9), "invariant_err": inv_err, "n_terms": m_cur.n_active_terms(), "ref_terms": m_ref.n_active_terms()}

    if m_ref.family == "hodge":
        f_ref = np.asarray(m_ref.params["f_total"], dtype=np.float64)
        f_cur = np.asarray(m_cur.params["f_total"], dtype=np.float64)
        rel = float(np.linalg.norm(f_ref - f_cur) / (np.linalg.norm(f_ref) + 1e-9))
        # Gauge difference on phi (irrelevant!) vs curl difference (relevant!)
        c_ref = np.asarray(m_ref.params["f_curl"], dtype=np.float64)
        c_cur = np.asarray(m_cur.params["f_curl"], dtype=np.float64)
        curl_err = float(np.linalg.norm(c_ref - c_cur) / (np.linalg.norm(c_ref) + 1e-9))
        return {"behav_err": rel, "rhs_rmse": rel, "traj_rmse": curl_err, "invariant_err": curl_err, "n_terms": m_cur.n_active_terms(), "ref_terms": m_ref.n_active_terms()}

    if m_ref.family == "hss_geometry":
        box = float(m_ref.params.get("box", 3.0))
        X_p = rng.uniform(-box, box, size=(2000, 2))
        def _in(m: MathModel) -> np.ndarray:
            ps = m.params["pos_balls"]
            ns = m.params["neg_balls"]
            if not ps:
                return np.zeros(len(X_p), dtype=bool)
            in_p = np.any([np.linalg.norm(X_p - np.asarray(c)[None, :], axis=1) <= r for c, r in ps], axis=0)
            if ns:
                in_n = np.any([np.linalg.norm(X_p - np.asarray(c)[None, :], axis=1) <= r for c, r in ns], axis=0)
                return in_p & (~in_n)
            return in_p
        yr, yc = _in(m_ref), _in(m_cur)
        tp = int(np.sum(yr & yc))
        iou = tp / max(int(np.sum(yr | yc)), 1)
        return {"behav_err": float(1.0 - iou), "rhs_rmse": float(1.0 - iou), "traj_rmse": float(1.0 - iou), "invariant_err": 0.0, "n_terms": m_cur.n_active_terms(), "ref_terms": m_ref.n_active_terms()}

    if m_ref.family == "wolfram_rewrite":
        g_ref = float(m_ref.params["growth_factor"])
        g_cur = float(m_cur.params["growth_factor"])
        d_ref = float(m_ref.params["avg_deg"])
        d_cur = float(m_cur.params["avg_deg"])
        macro_err = abs(g_cur - g_ref) / max(g_ref, 1e-9) + 0.25 * abs(d_cur - d_ref) / max(d_ref, 1e-9)
        micro_lost = 1.0 if m_cur.params.get("micro_history_hash") != m_ref.params.get("micro_history_hash") else 0.0
        return {"behav_err": float(macro_err), "rhs_rmse": float(macro_err), "traj_rmse": float(macro_err), "invariant_err": micro_lost, "n_terms": m_cur.n_active_terms(), "ref_terms": m_ref.n_active_terms()}

    if m_ref.family == "hybrid_pocket":
        X_p = rng.normal(size=(1000, 6))
        X_p[:, 1] = rng.choice([-1.0, 1.0], size=1000) * rng.uniform(0.7, 1.3, size=1000)
        X_p[:, 2] = rng.choice([-1.0, 1.0], size=1000) * rng.uniform(0.7, 1.3, size=1000)
        X_p[:, 4:6] = rng.uniform(-2.5, 2.5, size=(1000, 2))
        y_ref = m_ref.rhs_ode(X_p)[:, 0]
        y_cur = m_cur.rhs_ode(X_p)[:, 0]
        err = np.abs(y_ref - y_cur)
        rel = float(np.sqrt(np.mean(err ** 2)) / (np.std(y_ref) + 1e-9))
        q99 = float(np.percentile(err, 99))
        return {"behav_err": rel, "rhs_rmse": float(np.sqrt(np.mean(err ** 2))), "traj_rmse": q99, "invariant_err": q99, "n_terms": m_cur.n_active_terms(), "ref_terms": m_ref.n_active_terms()}

    return {"behav_err": 0.0, "rhs_rmse": 0.0, "traj_rmse": 0.0, "invariant_err": 0.0, "n_terms": 0, "ref_terms": 0}
