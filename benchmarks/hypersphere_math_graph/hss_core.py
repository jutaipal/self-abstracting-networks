"""
hss_core.py
Signed Hypersphere-Subtraction Graph Algebra (HSS-GraphLang) core:
  - Static physical-dimensional unit type system (PhysDim)
  - Bidirectional Math <-> Finite Typed Graph compiler & deterministic symbolic decompiler
    covering 4 interpretable math families:
      1. Signed Hypersphere-Subtraction Geometry (CSG shells, cavities, crescents, Voronoi)
      2. Physical Conservation Diffusion / Heat ODEs on Graphs (du/dt = -D L_w u)
      3. Bipartite Multi-Body Reaction / SIR Networks (Species <-> Reaction hypergraph)
      4. Hodge Potential + Cycle-Curl Edge Fields (d0 phi + curl in ker d0*)
  - CPU & NVIDIA RTX 3060 batched GPU evaluation with grazing-boundary uncertainty bands
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. Static Physical Dimensional Type System
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PhysDim:
    """Exact integer exponents for physical dimensions (M, L, T, N_pop)."""
    M: int = 0
    L: int = 0
    T: int = 0
    N: int = 0

    def __mul__(self, other: "PhysDim") -> "PhysDim":
        return PhysDim(self.M + other.M, self.L + other.L, self.T + other.T, self.N + other.N)

    def __truediv__(self, other: "PhysDim") -> "PhysDim":
        return PhysDim(self.M - other.M, self.L - other.L, self.T - other.T, self.N - other.N)

    def __str__(self) -> str:
        parts = []
        for sym, p in [("M", self.M), ("L", self.L), ("T", self.T), ("N", self.N)]:
            if p == 1:
                parts.append(sym)
            elif p != 0:
                parts.append(f"{sym}^{p}")
        return "·".join(parts) if parts else "1"


DIM_ONE = PhysDim()
DIM_LEN = PhysDim(L=1)
DIM_TIME = PhysDim(T=1)
DIM_RATE = PhysDim(T=-1)
DIM_MASS = PhysDim(M=1)
DIM_DIFFUSIVITY = PhysDim(L=2, T=-1)
DIM_INV_LEN2 = PhysDim(L=-2)
DIM_POP = PhysDim(N=1)
DIM_POP_RATE = PhysDim(T=-1, N=-1)  # beta in dS/dt = -beta * S * I


class DimensionalTypeError(TypeError):
    """Raised when a compiled math-to-graph operator violates dimensional homogeneity."""


def check_dim_equal(actual: PhysDim, expected: PhysDim, context: str) -> None:
    if actual != expected:
        raise DimensionalTypeError(
            f"Dimensional mismatch in {context}: got [{actual}], expected [{expected}]"
        )


# ---------------------------------------------------------------------------
# 2. Family 1: Signed Hypersphere-Subtraction Geometry <-> Signed Nerve Graph
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BallSpec:
    center: Tuple[float, ...]
    radius: float
    sign: int  # +1 (include) or -1 (subtract)

    def dim(self) -> int:
        return len(self.center)

    def center_np(self) -> np.ndarray:
        return np.asarray(self.center, dtype=np.float64)


@dataclass
class SignedBallModel:
    r"""Interpretable analytical hypersphere-subtraction expression:
       (Union_{i in pos} B(c_i, r_i)) \ (Union_{j in neg} B(c_j, r_j))
    """
    pos_balls: List[BallSpec]
    neg_balls: List[BallSpec]
    name: str = "HSS_Model"
    dim_unit: PhysDim = DIM_LEN

    def ambient_dim(self) -> int:
        if self.pos_balls:
            return self.pos_balls[0].dim()
        if self.neg_balls:
            return self.neg_balls[0].dim()
        return 0

    def all_balls(self) -> List[BallSpec]:
        return list(self.pos_balls) + list(self.neg_balls)


@dataclass
class SignedNerveGraph:
    """Finite typed signed intersection (nerve) graph compiled from SignedBallModel.
    Nodes carry (center, radius, sign in {+1, -1}).
    Edges connect pairs (u, v) whose balls intersect: ||c_u - c_v|| <= r_u + r_v.
    Red Plenty sparsification prunes disconnected negative nodes (exact by Lean Theorem 6).
    """
    pos_centers: np.ndarray        # (P, d)
    pos_radii: np.ndarray          # (P,)
    neg_centers: np.ndarray        # (M, d)
    neg_radii: np.ndarray          # (M,)
    nerve_edges: List[Tuple[int, int, float]]  # (node_u, node_v, overlap_margin)
    pruned_neg_count: int = 0
    total_raw_neg: int = 0
    name: str = "HSS_NerveGraph"

    @property
    def n_pos(self) -> int:
        return int(self.pos_centers.shape[0])

    @property
    def n_neg(self) -> int:
        return int(self.neg_centers.shape[0])

    @property
    def n_nodes(self) -> int:
        return self.n_pos + self.n_neg


def compile_balls_to_nerve_graph(
    model: SignedBallModel,
    prune_disconnected_neg: bool = True,
    eps_tol: float = 1e-12,
) -> SignedNerveGraph:
    """Forward compiler: SignedBallModel (Math) -> SignedNerveGraph (Finite Graph).
    By Lean Theorem 6 (signed_nerve_compile_roundtrip), pruning negative balls with no
    nerve edge to any positive ball is semantically exact.
    """
    d = model.ambient_dim()
    pos_c = np.asarray([b.center for b in model.pos_balls], dtype=np.float64).reshape(-1, d) if model.pos_balls else np.zeros((0, d))
    pos_r = np.asarray([b.radius for b in model.pos_balls], dtype=np.float64) if model.pos_balls else np.zeros((0,))
    raw_neg_c = np.asarray([b.center for b in model.neg_balls], dtype=np.float64).reshape(-1, d) if model.neg_balls else np.zeros((0, d))
    raw_neg_r = np.asarray([b.radius for b in model.neg_balls], dtype=np.float64) if model.neg_balls else np.zeros((0,))

    kept_neg_idx: List[int] = []
    if prune_disconnected_neg and len(raw_neg_r) > 0:
        if len(pos_r) == 0:
            kept_neg_idx = []
        else:
            dists = np.linalg.norm(pos_c[:, None, :] - raw_neg_c[None, :, :], axis=-1)  # (P, M)
            overlaps = dists <= (pos_r[:, None] + raw_neg_r[None, :] + eps_tol)
            for j in range(len(raw_neg_r)):
                if bool(np.any(overlaps[:, j])):
                    kept_neg_idx.append(j)
    else:
        kept_neg_idx = list(range(len(raw_neg_r)))

    neg_c = raw_neg_c[kept_neg_idx] if kept_neg_idx else np.zeros((0, d))
    neg_r = raw_neg_r[kept_neg_idx] if kept_neg_idx else np.zeros((0,))

    # Build 1-skeleton nerve edges among all retained nodes (pos: 0..P-1, neg: P..P+M-1)
    all_c = np.vstack([pos_c, neg_c]) if (len(pos_r) + len(neg_r)) > 0 else np.zeros((0, d))
    all_r = np.concatenate([pos_r, neg_r]) if (len(pos_r) + len(neg_r)) > 0 else np.zeros((0,))
    edges: List[Tuple[int, int, float]] = []
    n_tot = len(all_r)
    for i in range(n_tot):
        for j in range(i + 1, n_tot):
            dist_ij = float(np.linalg.norm(all_c[i] - all_c[j]))
            margin = float(all_r[i] + all_r[j] - dist_ij)
            if margin >= -eps_tol:
                edges.append((i, j, margin))

    return SignedNerveGraph(
        pos_centers=pos_c,
        pos_radii=pos_r,
        neg_centers=neg_c,
        neg_radii=neg_r,
        nerve_edges=edges,
        pruned_neg_count=len(raw_neg_r) - len(kept_neg_idx),
        total_raw_neg=len(raw_neg_r),
        name=model.name,
    )


def eval_nerve_graph_cpu(
    graph: SignedNerveGraph,
    X: np.ndarray,
    grazing_band: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Evaluate SignedNerveGraph on points X (N, d) on CPU.
    Returns exact Boolean membership, signed radial margin (>0 inside, <0 outside),
    and grazing-boundary uncertainty mask (|margin| <= grazing_band).
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if graph.n_pos == 0:
        margin = np.full(n, -1e9, dtype=np.float64)
        inside = np.zeros(n, dtype=bool)
        grazing = np.zeros(n, dtype=bool)
        return {"inside": inside, "margin": margin, "grazing": grazing}

    # Positive union: max_i (r_i - ||x - c_i||)
    d_pos = np.linalg.norm(X[:, None, :] - graph.pos_centers[None, :, :], axis=-1)  # (N, P)
    pos_margin = np.max(graph.pos_radii[None, :] - d_pos, axis=1)  # >= 0 iff in union(pos)

    if graph.n_neg > 0:
        d_neg = np.linalg.norm(X[:, None, :] - graph.neg_centers[None, :, :], axis=-1)  # (N, M)
        # Outside all negative balls iff min_j (||x - c_j|| - r_j) > 0
        neg_clear = np.min(d_neg - graph.neg_radii[None, :], axis=1)
        margin = np.minimum(pos_margin, neg_clear)
        inside = (pos_margin >= 0.0) & (neg_clear > 0.0)
    else:
        margin = pos_margin
        inside = pos_margin >= 0.0

    grazing = np.abs(margin) <= grazing_band if grazing_band > 0.0 else np.zeros(n, dtype=bool)
    return {"inside": inside, "margin": margin, "grazing": grazing}


def eval_nerve_graph_gpu(
    graph: SignedNerveGraph,
    X: np.ndarray,
    grazing_band: float = 0.0,
    dtype: torch.dtype = torch.float64,
    device: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate SignedNerveGraph on NVIDIA RTX 3060 (or fallback CPU torch)."""
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    xt = torch.as_tensor(X, dtype=dtype, device=dev)
    n = xt.shape[0]
    if graph.n_pos == 0:
        return {
            "inside": np.zeros(n, dtype=bool),
            "margin": np.full(n, -1e9, dtype=np.float64),
            "grazing": np.zeros(n, dtype=bool),
        }

    pc = torch.as_tensor(graph.pos_centers, dtype=dtype, device=dev)
    pr = torch.as_tensor(graph.pos_radii, dtype=dtype, device=dev)
    d_pos = torch.cdist(xt, pc, p=2)  # (N, P)
    pos_margin = torch.max(pr.unsqueeze(0) - d_pos, dim=1).values

    if graph.n_neg > 0:
        nc = torch.as_tensor(graph.neg_centers, dtype=dtype, device=dev)
        nr = torch.as_tensor(graph.neg_radii, dtype=dtype, device=dev)
        d_neg = torch.cdist(xt, nc, p=2)  # (N, M)
        neg_clear = torch.min(d_neg - nr.unsqueeze(0), dim=1).values
        margin = torch.minimum(pos_margin, neg_clear)
        inside = (pos_margin >= 0.0) & (neg_clear > 0.0)
    else:
        margin = pos_margin
        inside = pos_margin >= 0.0

    grazing = (torch.abs(margin) <= grazing_band) if grazing_band > 0.0 else torch.zeros(n, dtype=torch.bool, device=dev)
    return {
        "inside": inside.detach().cpu().numpy().astype(bool),
        "margin": margin.detach().cpu().numpy().astype(np.float64),
        "grazing": grazing.detach().cpu().numpy().astype(bool),
    }


def decompile_nerve_graph_to_math(
    graph: SignedNerveGraph,
    radius_se: Optional[np.ndarray] = None,
    precision: int = 2,
) -> Dict[str, Any]:
    """Deterministic symbolic decompiler: SignedNerveGraph -> human-readable math & LaTeX."""
    fmt = f"{{:.{precision}f}}"

    def _fmt_vec(v: np.ndarray) -> str:
        return "(" + ", ".join(fmt.format(float(c)) for c in v) + ")"

    pos_terms_txt: List[str] = []
    pos_terms_tex: List[str] = []
    for i in range(graph.n_pos):
        c_str = _fmt_vec(graph.pos_centers[i])
        r_str = fmt.format(float(graph.pos_radii[i]))
        if radius_se is not None and i < len(radius_se):
            r_str += f"±{fmt.format(float(radius_se[i]))}"
        pos_terms_txt.append(f"B({c_str}, {r_str})")
        pos_terms_tex.append(rf"\|x - {c_str}\|_2 \le {r_str}")

    neg_terms_txt: List[str] = []
    neg_terms_tex: List[str] = []
    for j in range(graph.n_neg):
        c_str = _fmt_vec(graph.neg_centers[j])
        r_str = fmt.format(float(graph.neg_radii[j]))
        idx = graph.n_pos + j
        if radius_se is not None and idx < len(radius_se):
            r_str += f"±{fmt.format(float(radius_se[idx]))}"
        neg_terms_txt.append(f"B({c_str}, {r_str})")
        neg_terms_tex.append(rf"\|x - {c_str}\|_2 \le {r_str}")

    if not pos_terms_txt:
        return {
            "text": "∅",
            "latex": r"\emptyset",
            "model": SignedBallModel([], [], name=graph.name),
        }

    pos_txt = " ∪ ".join(pos_terms_txt)
    pos_tex = r" \lor ".join(pos_terms_tex)
    if neg_terms_txt:
        neg_txt = " ∪ ".join(neg_terms_txt)
        neg_tex = r" \lor ".join(neg_terms_tex)
        txt = f"({pos_txt}) \\ ({neg_txt})"
        tex = rf"\bigl({pos_tex}\bigr) \;\land\; \neg\bigl({neg_tex}\bigr)"
    else:
        txt = pos_txt
        tex = pos_tex

    model = SignedBallModel(
        pos_balls=[BallSpec(tuple(float(v) for v in graph.pos_centers[i]), float(graph.pos_radii[i]), +1) for i in range(graph.n_pos)],
        neg_balls=[BallSpec(tuple(float(v) for v in graph.neg_centers[j]), float(graph.neg_radii[j]), -1) for j in range(graph.n_neg)],
        name=graph.name,
    )
    return {
        "text": txt,
        "latex": tex,
        "model": model,
        "n_pos": graph.n_pos,
        "n_neg": graph.n_neg,
        "n_nerve_edges": len(graph.nerve_edges),
        "pruned_neg": graph.pruned_neg_count,
    }


# ---------------------------------------------------------------------------
# 3. Family 2: Physical Conservation Diffusion ODE <-> Incidence Graph
# ---------------------------------------------------------------------------

@dataclass
class PhysicalIncidenceGraph:
    """Typed finite incidence graph for conservation laws: du/dt = -D * L_w u + alpha * src_u."""
    n_nodes: int
    edge_src: np.ndarray        # (E,) directed edges (both directions for undirected)
    edge_dst: np.ndarray        # (E,)
    edge_weight: np.ndarray     # (E,) symmetric positive conductance w_uv = w_vu
    diffusivity_D: float        # D > 0
    decay_alpha: float = 0.0    # optional linear sink/source (0 => strict conservation)
    u_dim: PhysDim = DIM_MASS
    w_dim: PhysDim = DIM_INV_LEN2
    D_dim: PhysDim = DIM_DIFFUSIVITY

    def verify_dimensions(self) -> PhysDim:
        """Static dimensional check for du/dt = D * agg_sum(w * edge_diff(u))."""
        rate_dim = self.D_dim * self.w_dim
        check_dim_equal(rate_dim, DIM_RATE, "Diffusion operator D * w")
        return self.u_dim / DIM_TIME

    def rhs(self, u: np.ndarray) -> np.ndarray:
        """Compute du/dt via exact incidence ops: edge_diff -> e_mul -> agg_sum."""
        # edge_diff(u) = u[dst] - u[src]; flux J_e = D * w_e * (u[dst] - u[src])
        e_diff = u[self.edge_dst] - u[self.edge_src]
        flux = self.diffusivity_D * self.edge_weight * e_diff
        # agg_sum at src node: sum_{v in N(i)} D w_iv (u_v - u_i) = -(D L_w u)_i
        du = np.zeros_like(u, dtype=np.float64)
        np.add.at(du, self.edge_src, flux)
        if self.decay_alpha != 0.0:
            du = du - self.decay_alpha * u
        return du

    def laplacian_matrix(self) -> np.ndarray:
        L = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float64)
        for s, d, w in zip(self.edge_src, self.edge_dst, self.edge_weight):
            L[s, s] += w
            L[s, d] -= w
        return L

    def simulate(self, u0: np.ndarray, dt: float, steps: int) -> np.ndarray:
        """RK4 rollout on the incidence graph (returns trajectory (steps+1, N))."""
        traj = np.zeros((steps + 1, self.n_nodes), dtype=np.float64)
        u = np.asarray(u0, dtype=np.float64).copy()
        traj[0] = u
        for t in range(steps):
            k1 = self.rhs(u)
            k2 = self.rhs(u + 0.5 * dt * k1)
            k3 = self.rhs(u + 0.5 * dt * k2)
            k4 = self.rhs(u + dt * k3)
            u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            traj[t + 1] = u
        return traj

    def decompile_to_math(self, D_se: Optional[float] = None, alpha_se: Optional[float] = None) -> Dict[str, Any]:
        d_str = f"{self.diffusivity_D:.4f}" + (f"±{D_se:.4f}" if D_se is not None else "")
        if abs(self.decay_alpha) < 1e-8:
            txt = f"du/dt = -{d_str} * L_w * u  [GraphLang: agg_sum(e_mul({d_str}*w, edge_diff(u)))]"
            tex = rf"\frac{{du}}{{dt}} = -({d_str})\, L_w u"
            conserved = True
        else:
            a_str = f"{self.decay_alpha:.4f}" + (f"±{alpha_se:.4f}" if alpha_se is not None else "")
            txt = f"du/dt = -{d_str} * L_w * u - {a_str} * u"
            tex = rf"\frac{{du}}{{dt}} = -({d_str})\, L_w u - ({a_str})\, u"
            conserved = False
        return {"text": txt, "latex": tex, "conserved": conserved, "dim_du_dt": str(self.verify_dimensions())}


def build_symmetric_incidence_graph(
    n_nodes: int,
    undirected_edges: Sequence[Tuple[int, int, float]],
    diffusivity_D: float,
    decay_alpha: float = 0.0,
) -> PhysicalIncidenceGraph:
    src, dst, w = [], [], []
    for u, v, weight in undirected_edges:
        src.extend([u, v])
        dst.extend([v, u])
        w.extend([float(weight), float(weight)])
    g = PhysicalIncidenceGraph(
        n_nodes=n_nodes,
        edge_src=np.asarray(src, dtype=np.int64),
        edge_dst=np.asarray(dst, dtype=np.int64),
        edge_weight=np.asarray(w, dtype=np.float64),
        diffusivity_D=float(diffusivity_D),
        decay_alpha=float(decay_alpha),
    )
    g.verify_dimensions()
    return g


# ---------------------------------------------------------------------------
# 4. Family 3: Bipartite Multi-Body Reaction Graph (SIR / Mass-Action)
# ---------------------------------------------------------------------------

@dataclass
class BipartiteReactionGraph:
    """Bipartite hypergraph (Species <-> Reactions) for exact multi-body mass-action ODEs.
    Stoichiometry S[s, r] = product_coeff - reactant_coeff.
    Exact mass conservation iff sum_s S[s, r] == 0 for every reaction r.
    """
    species_names: List[str]
    reaction_names: List[str]
    reactant_matrix: np.ndarray     # (n_species, n_reactions) integer order
    stoich_matrix: np.ndarray       # (n_species, n_reactions) net change
    rates: np.ndarray               # (n_reactions,) positive rate constants

    def verify_conservation(self) -> float:
        """Returns max absolute column sum of stoichiometry matrix (0.0 => exact conservation)."""
        return float(np.max(np.abs(np.sum(self.stoich_matrix, axis=0))))

    def reaction_fluxes(self, state: np.ndarray) -> np.ndarray:
        """Bipartite message pass Species -> Reaction: v_r = k_r * prod_s x_s^{R[s,r]}."""
        n_r = len(self.rates)
        flux = np.empty(n_r, dtype=np.float64)
        for r in range(n_r):
            val = float(self.rates[r])
            for s in range(len(self.species_names)):
                order = int(self.reactant_matrix[s, r])
                if order > 0:
                    val *= float(state[s]) ** order
            flux[r] = val
        return flux

    def rhs(self, state: np.ndarray) -> np.ndarray:
        """Bipartite message pass Reaction -> Species: dx/dt = S @ v(x)."""
        return self.stoich_matrix @ self.reaction_fluxes(state)

    def simulate(self, x0: np.ndarray, dt: float, steps: int) -> np.ndarray:
        traj = np.zeros((steps + 1, len(self.species_names)), dtype=np.float64)
        x = np.asarray(x0, dtype=np.float64).copy()
        traj[0] = x
        for t in range(steps):
            k1 = self.rhs(x)
            k2 = self.rhs(x + 0.5 * dt * k1)
            k3 = self.rhs(x + 0.5 * dt * k2)
            k4 = self.rhs(x + dt * k3)
            x = np.maximum(0.0, x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
            traj[t + 1] = x
        return traj

    def decompile_to_math(self, rate_se: Optional[np.ndarray] = None) -> Dict[str, Any]:
        eqs_txt, eqs_tex = [], []
        for s_idx, s_name in enumerate(self.species_names):
            terms_txt, terms_tex = [], []
            for r_idx in range(len(self.rates)):
                coeff = float(self.stoich_matrix[s_idx, r_idx])
                if abs(coeff) < 1e-12:
                    continue
                k_val = float(self.rates[r_idx])
                k_str = f"{k_val:.4f}" + (f"±{rate_se[r_idx]:.4f}" if rate_se is not None else "")
                mon_parts = []
                for sp_i, sp_n in enumerate(self.species_names):
                    ord_i = int(self.reactant_matrix[sp_i, r_idx])
                    if ord_i == 1:
                        mon_parts.append(sp_n)
                    elif ord_i > 1:
                        mon_parts.append(f"{sp_n}^{ord_i}")
                mon = "·".join(mon_parts) if mon_parts else "1"
                sign = "+" if coeff > 0 else "-"
                mag = "" if abs(abs(coeff) - 1.0) < 1e-9 else f"{abs(coeff):g}*"
                terms_txt.append(f"{sign} {mag}{k_str}*{mon}")
                terms_tex.append(f"{sign} {mag}({k_str})\\,{mon.replace('·', ' ')}")
            rhs_t = " ".join(terms_txt).lstrip("+ ") if terms_txt else "0"
            rhs_l = " ".join(terms_tex).lstrip("+ ") if terms_tex else "0"
            eqs_txt.append(f"d{s_name}/dt = {rhs_t}")
            eqs_tex.append(rf"\dot{{{s_name}}} = {rhs_l}")
        return {
            "text": "; ".join(eqs_txt),
            "latex": r",\; ".join(eqs_tex),
            "conservation_residual": self.verify_conservation(),
        }


def compile_sir_to_bipartite_graph(beta: float, gamma: float) -> BipartiteReactionGraph:
    """Compile compartmental SIR ODE to exact bipartite Species <-> Reaction hypergraph."""
    check_dim_equal(DIM_POP_RATE * DIM_POP * DIM_POP, DIM_POP / DIM_TIME, "SIR infection term beta*S*I")
    check_dim_equal(DIM_RATE * DIM_POP, DIM_POP / DIM_TIME, "SIR recovery term gamma*I")
    reactants = np.array([
        [1, 0],  # S
        [1, 1],  # I
        [0, 0],  # R
    ], dtype=np.int64)
    stoich = np.array([
        [-1,  0],  # S
        [+1, -1],  # I
        [ 0, +1],  # R
    ], dtype=np.float64)
    return BipartiteReactionGraph(
        species_names=["S", "I", "R"],
        reaction_names=["infection", "recovery"],
        reactant_matrix=reactants,
        stoich_matrix=stoich,
        rates=np.array([float(beta), float(gamma)], dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 5. Family 4: Hodge Potential + Cycle-Curl Decomposition on Finite Graphs
# ---------------------------------------------------------------------------

@dataclass
class EdgeIncidenceGraph:
    """Oriented finite graph (V, E) with coboundary matrix B (d0: Node -> Edge)."""
    n_nodes: int
    edges: List[Tuple[int, int]]  # oriented (u -> v)

    def coboundary_matrix(self) -> np.ndarray:
        """B[e, v] = +1, B[e, u] = -1 so (B @ phi)[e] = phi[v] - phi[u] = edge_diff(phi)."""
        B = np.zeros((len(self.edges), self.n_nodes), dtype=np.float64)
        for idx, (u, v) in enumerate(self.edges):
            B[idx, u] = -1.0
            B[idx, v] = +1.0
        return B

    def extract_fundamental_cycles(self) -> List[List[Tuple[int, int]]]:
        """Spanning-tree fundamental cycle basis. Each cycle is a list of (edge_idx, orientation in {+1,-1})."""
        adj: Dict[int, List[Tuple[int, int, int]]] = {i: [] for i in range(self.n_nodes)}
        for e_idx, (u, v) in enumerate(self.edges):
            adj[u].append((v, e_idx, +1))
            adj[v].append((u, e_idx, -1))

        parent: Dict[int, Optional[Tuple[int, int, int]]] = {}
        depth: Dict[int, int] = {}
        tree_edges = set()

        for root in range(self.n_nodes):
            if root in parent:
                continue
            parent[root] = None
            depth[root] = 0
            queue = [root]
            while queue:
                curr = queue.pop(0)
                for nxt, e_idx, ori in adj[curr]:
                    if nxt not in parent:
                        parent[nxt] = (curr, e_idx, ori)
                        depth[nxt] = depth[curr] + 1
                        tree_edges.add(e_idx)
                        queue.append(nxt)

        cycles: List[List[Tuple[int, int]]] = []
        for e_idx, (u, v) in enumerate(self.edges):
            if e_idx in tree_edges:
                continue
            # Path from v back to u in spanning tree + edge (u -> v)
            path_u: List[Tuple[int, int]] = []
            path_v: List[Tuple[int, int]] = []
            a, b = u, v
            while depth.get(a, 0) > depth.get(b, 0):
                p, pe, po = parent[a]  # p -> a has orientation po
                path_u.append((pe, po))
                a = p
            while depth.get(b, 0) > depth.get(a, 0):
                p, pe, po = parent[b]
                path_v.append((pe, -po))  # traverse b -> p
                b = p
            while a != b:
                pa, pea, poa = parent[a]
                pb, peb, pob = parent[b]
                path_u.append((pea, poa))
                path_v.append((peb, -pob))
                a, b = pa, pb
            # Cycle goes: u -> v (+1), then v -> lca (path_v), then lca -> u (reversed path_u)
            cyc = [(e_idx, +1)] + path_v + list(reversed(path_u))
            cycles.append(cyc)
        return cycles

    def hodge_decompose(self, f_edge: np.ndarray) -> Dict[str, Any]:
        """Exact orthogonal Hodge decomposition f = d0(phi) + f_curl, with d0*(f_curl) = 0."""
        B = self.coboundary_matrix()
        phi, _, _, _ = np.linalg.lstsq(B, f_edge, rcond=None)
        phi = phi - np.mean(phi)  # gauge fix sum(phi) = 0
        f_grad = B @ phi
        f_curl = f_edge - f_grad
        cycles = self.extract_fundamental_cycles()
        cycle_sums = []
        cycle_zscores_unit_sigma = []
        for cyc in cycles:
            csum = sum(ori * float(f_edge[e_idx]) for e_idx, ori in cyc)
            L = len(cyc)
            cycle_sums.append((L, csum))
            cycle_zscores_unit_sigma.append(abs(csum) / math.sqrt(max(L, 1)))
        return {
            "phi": phi,
            "f_grad": f_grad,
            "f_curl": f_curl,
            "grad_norm": float(np.linalg.norm(f_grad)),
            "curl_norm": float(np.linalg.norm(f_curl)),
            "cycle_sums": cycle_sums,
            "max_unit_sigma_z": max(cycle_zscores_unit_sigma) if cycle_zscores_unit_sigma else 0.0,
        }
