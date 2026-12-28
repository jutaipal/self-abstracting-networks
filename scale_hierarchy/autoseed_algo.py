r"""Track O Core Engine (`autoseed_algo.py`):
Equivalence-Quotiented, Graph-Compressing, FQW-Fiber-Null-Calibrated, Rarity-Prioritized
Algorithmic Prior Discovery for `adversarial-self-abstractor`.

Implements Stages 1-4 of `AUTOSEED_ALGO_PLAN.md`:
  1. Typed Differentiable Computation DAGs (`AlgoDAG`) over universal `FQW` + structural
     operators (`ID`, `LOC_NORM`, `NORM_GATE`, `FG_MASK`, `CONV_SHIFT`, `CONV_RC`,
     `PAIR_BILINEAR`, `DIFF_SCALE`, `QUAD_MOD`, `POOL_SUM`, `POOL_LSE`, `GATE_SIG`,
     `ADD`, `MUL_GATE`, `RES_SKIP`).
  2. Two-Layer Canonical Equivalence Quotienting (`A -> [A]`):
       - Layer 1: Exact structural/algebraic normalization (dead-node pruning, `ID` contraction,
         commutative child sorting, parallel-split merging, canonical DFS signature).
       - Layer 2: Behavioral I/O + `J/H` Derivative-Geometry Quotienting on a deterministic
         probe set (`|corr| >= 0.992` up to affine gauge across deterministic parameter seeds).
  3. Exact Finite Quotiented Wolfram (`FQW`) Fiber Projection Null (`N_FQW-fiber`):
       - Forward depth-1/2/3 composition quotienting -> exact empirical fiber measure
         `p_FQW([A]) = |F([A])| / |P|` (quantifying algorithmic simplicity bias!) and minimal
         representative `P*([A])`.
       - Backward semantics-preserving neutral-rewrite walk projecting any canonical core
         `P*([A])` upward to arbitrary length L while preserving exact I/O correlation
         `|corr(P_exp(X_probe), P*(X_probe))| >= 0.992`!
  4. Strict Graph-Compression Discovery (`Delta L_graph([A]) > 0`) with Non-Subtractive
     Shoulder Search calibrated against Triple Nulls (`N_FQW-fiber`, `N_struct`, `N_fail`),
     discarding 100% of incompressible algorithms (`Delta L_graph <= 0`) by definition.
  5. Two-Phase `reasoning_helper` Proposer Policy:
       - Phase A: fast bulk peeling with abundant shallow compressors.
       - Phase B: rarity- & low-fiber- & residual-J/H-geometry-prioritized exploration of
         rare deep compressors, gated by strict reversible two-part MDL validation!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. ATOMIC OPERATOR VOCABULARY (UNIVERSAL FQW + DEFENSIVE STRUCTURAL PRIMITIVES)
# ==============================================================================
# Types: "seq" = (B, C, L) spatial/sequence tensor, "vec" = (B, C) pooled, "scalar" = (B,) readout
OP_SPECS = {
    # Seq -> Seq unary transforms
    "ID":            dict(in_types=("seq",),        out_type="seq",    bits=2.0, n_params=0),
    "LOC_NORM":      dict(in_types=("seq",),        out_type="seq",    bits=4.0, n_params=0),
    "NORM_GATE":     dict(in_types=("seq",),        out_type="seq",    bits=5.5, n_params=2),
    "FG_MASK":       dict(in_types=("seq",),        out_type="seq",    bits=5.5, n_params=1),
    "CONV_SHIFT":    dict(in_types=("seq",),        out_type="seq",    bits=6.5, n_params=12),
    "CONV_RC":       dict(in_types=("seq",),        out_type="seq",    bits=6.5, n_params=12),
    "DIFF_SCALE":    dict(in_types=("seq",),        out_type="seq",    bits=5.0, n_params=0),
    "QUAD_MOD":      dict(in_types=("seq",),        out_type="seq",    bits=4.0, n_params=0),
    "PAIR_BILINEAR": dict(in_types=("seq",),        out_type="seq",    bits=8.0, n_params=16),
    # Seq + Seq -> Seq binary compositions
    "ADD":           dict(in_types=("seq", "seq"),  out_type="seq",    bits=3.0, n_params=0, comm=True),
    "RES_SKIP":      dict(in_types=("seq", "seq"),  out_type="seq",    bits=3.5, n_params=1, comm=False),
    "MUL_GATE":      dict(in_types=("seq", "seq"),  out_type="seq",    bits=4.5, n_params=0, comm=False),
    # Seq -> Scalar poolers/readouts
    "POOL_SUM":      dict(in_types=("seq",),        out_type="scalar", bits=3.5, n_params=4),
    "POOL_LSE":      dict(in_types=("seq",),        out_type="scalar", bits=4.5, n_params=5),
    # Scalar -> Scalar nonlinear envelopes
    "GATE_SIG":      dict(in_types=("scalar",),     out_type="scalar", bits=4.0, n_params=2),
    "SCALE_ID":      dict(in_types=("scalar",),     out_type="scalar", bits=2.0, n_params=0),
}


@dataclass(frozen=True)
class DAGNode:
    op: str
    inputs: tuple[int, ...]  # -1 denotes raw input tensor X; >=0 denotes index into nodes tuple


@dataclass(frozen=True)
class AlgoDAG:
    """Immutable typed directed acyclic computation graph."""
    nodes: tuple[DAGNode, ...]
    out_idx: int

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def raw_bit_length(self) -> float:
        """Exact structural description length s(P) in bits (op codes + edge pointers)."""
        bits = 0.0
        n = max(len(self.nodes), 1)
        ptr_bits = math.log2(n + 1)
        for nd in self.nodes:
            bits += OP_SPECS[nd.op]["bits"] + len(nd.inputs) * ptr_bits
        return round(bits, 3)

    def op_sequence_str(self) -> str:
        """Human-readable expression string of the DAG."""
        memo = {}

        def fmt(idx):
            if idx == -1:
                return "X"
            if idx in memo:
                return memo[idx]
            nd = self.nodes[idx]
            args = ",".join(fmt(i) for i in nd.inputs)
            s = f"{nd.op}({args})"
            memo[idx] = s
            return s

        return fmt(self.out_idx)

    def edge_list(self) -> list[tuple[int, int]]:
        edges = []
        for idx, nd in enumerate(self.nodes):
            for inp in nd.inputs:
                edges.append((inp, idx))
        return edges


def make_chain_dag(ops: tuple[str, ...]) -> AlgoDAG:
    """Helper to build a clean serial chain DAG: ops[0](X) -> ops[1] -> ... -> ops[-1]."""
    nodes = []
    prev = -1
    for op in ops:
        nodes.append(DAGNode(op=op, inputs=(prev,)))
        prev = len(nodes) - 1
    return AlgoDAG(nodes=tuple(nodes), out_idx=prev)


# ==============================================================================
# 2. EXECUTABLE DIFFERENTIABLE PYTORCH MODULE FOR ANY AlgoDAG
# ==============================================================================
class ExecutableDAGModule(nn.Module):
    """Instantiates any AlgoDAG as a clean, differentiable PyTorch module on (B, C, L) tensors."""
    def __init__(self, dag: AlgoDAG, in_ch: int = 4, kernel_w: int = 5, seed: int = 42):
        super().__init__()
        self.dag = dag
        self.in_ch = in_ch
        self.kernel_w = kernel_w
        g = torch.Generator().manual_seed(seed)

        self.mods = nn.ModuleList()
        self.params = nn.ParameterDict()

        for idx, nd in enumerate(dag.nodes):
            op = nd.op
            if op in ("CONV_SHIFT", "CONV_RC"):
                # Compact depthwise motif scanner (C, 1, w) -> 20 params (true PWM-like motif!)
                w = torch.randn(in_ch, 1, kernel_w, generator=g) * (0.65 / math.sqrt(kernel_w))
                b = torch.zeros(in_ch)
                self.params[f"w_{idx}"] = nn.Parameter(w)
                self.params[f"b_{idx}"] = nn.Parameter(b)
            elif op == "PAIR_BILINEAR":
                # Sparse cross-position pairwise interaction weights (lag d in {2, 4, 6})
                w_pair = torch.randn(3, in_ch, in_ch, generator=g) * (0.35 / math.sqrt(in_ch))
                self.params[f"wp_{idx}"] = nn.Parameter(w_pair)
            elif op == "NORM_GATE":
                self.params[f"ng_tau_{idx}"] = nn.Parameter(torch.tensor(0.35))
                self.params[f"ng_k_{idx}"] = nn.Parameter(torch.tensor(5.0))
            elif op == "FG_MASK":
                self.params[f"fg_temp_{idx}"] = nn.Parameter(torch.tensor(2.5))
            elif op == "RES_SKIP":
                self.params[f"res_a_{idx}"] = nn.Parameter(torch.tensor(0.5))
            elif op in ("POOL_SUM", "POOL_LSE"):
                w_out = torch.randn(in_ch, generator=g) * (0.5 / math.sqrt(in_ch))
                self.params[f"wo_{idx}"] = nn.Parameter(w_out)
                self.params[f"bo_{idx}"] = nn.Parameter(torch.tensor(0.0))
                if op == "POOL_LSE":
                    self.params[f"beta_{idx}"] = nn.Parameter(torch.tensor(4.5))
            elif op == "GATE_SIG":
                self.params[f"gs_a_{idx}"] = nn.Parameter(torch.tensor(1.5))
                self.params[f"gs_b_{idx}"] = nn.Parameter(torch.tensor(0.0))

        # Final affine readout calibration (shared across all DAGs for clean proper scoring!)
        self.out_scale = nn.Parameter(torch.tensor(1.0))
        self.out_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        vals: dict[int, torch.Tensor] = {-1: x}
        for idx, nd in enumerate(self.dag.nodes):
            op = nd.op
            if op == "ID":
                vals[idx] = vals[nd.inputs[0]]
            elif op == "LOC_NORM":
                u = vals[nd.inputs[0]]
                mu = u.mean(dim=-1, keepdim=True)
                sd = u.std(dim=-1, keepdim=True).clamp(min=0.08)
                vals[idx] = (u - mu) / sd
            elif op == "NORM_GATE":
                u = vals[nd.inputs[0]]
                # Sample-wise RMS energy gate: smoothly suppresses near-zero washout (Fog-0.88 fix!)
                rms = torch.sqrt((u * u).mean(dim=(1, 2), keepdim=True) + 1e-6)
                tau = F.softplus(self.params[f"ng_tau_{idx}"])
                k = F.softplus(self.params[f"ng_k_{idx}"]) + 0.5
                gate = torch.sigmoid(k * (rms - tau))
                vals[idx] = u * gate
            elif op == "FG_MASK":
                u = vals[nd.inputs[0]]
                # Local foreground energy localization: concentrates weight on structured peaks,
                # suppressing neutral background/flank clutter (B2 clutter fix!)
                # Local windowed energy over width 5
                en = F.avg_pool1d((u * u).mean(dim=1, keepdim=True), kernel_size=5, stride=1, padding=2)
                temp = F.softplus(self.params[f"fg_temp_{idx}"]) + 0.5
                att = F.softmax(temp * (en - en.mean(dim=-1, keepdim=True)) / (en.std(dim=-1, keepdim=True) + 1e-4), dim=-1)
                vals[idx] = u * (att * u.shape[-1])
            elif op == "CONV_SHIFT":
                u = vals[nd.inputs[0]]
                w = self.params[f"w_{idx}"]
                b = self.params[f"b_{idx}"]
                vals[idx] = F.conv1d(u, w, bias=b, padding=self.kernel_w // 2, groups=self.in_ch)
            elif op == "CONV_RC":
                u = vals[nd.inputs[0]]
                w = self.params[f"w_{idx}"]
                b = self.params[f"b_{idx}"]
                # Exact shift + channel/spatial reverse-complement symmetry!
                w_rc = torch.flip(w, dims=[0, 2])
                y_fwd = F.conv1d(u, w, bias=b, padding=self.kernel_w // 2, groups=self.in_ch)
                y_rev = F.conv1d(torch.flip(u, dims=[1]), w_rc, bias=b, padding=self.kernel_w // 2, groups=self.in_ch)
                y_rev = torch.flip(y_rev, dims=[1])
                vals[idx] = 0.5 * (y_fwd + y_rev) + 0.5 * torch.maximum(y_fwd, y_rev)
            elif op == "DIFF_SCALE":
                u = vals[nd.inputs[0]]
                # Exact high-pass Difference-of-Gaussians (fine u minus coarse window-7 background!)
                coarse = F.avg_pool1d(u, kernel_size=7, stride=1, padding=3)
                vals[idx] = u - coarse
            elif op == "QUAD_MOD":
                u = vals[nd.inputs[0]]
                vals[idx] = torch.sqrt(u * u + 1e-4) - 0.01
            elif op == "PAIR_BILINEAR":
                u = vals[nd.inputs[0]]  # (B, C, L)
                wp = self.params[f"wp_{idx}"]  # (3, C, C)
                L_len = u.shape[-1]
                acc = torch.zeros_like(u)
                for li, lag in enumerate((2, 4, 6)):
                    if lag < L_len:
                        u_shift = torch.roll(u, shifts=-lag, dims=-1)
                        # Bilinear cross-channel interaction at relative lag!
                        proj = torch.einsum("bcl,cd->bdl", u_shift, wp[li])
                        acc = acc + u * proj
                vals[idx] = acc / 3.0
            elif op == "ADD":
                vals[idx] = 0.5 * (vals[nd.inputs[0]] + vals[nd.inputs[1]])
            elif op == "RES_SKIP":
                a = torch.tanh(self.params[f"res_a_{idx}"])
                vals[idx] = vals[nd.inputs[0]] + a * vals[nd.inputs[1]]
            elif op == "MUL_GATE":
                vals[idx] = vals[nd.inputs[0]] * torch.sigmoid(vals[nd.inputs[1]])
            elif op == "POOL_SUM":
                u = vals[nd.inputs[0]]  # (B, C, L)
                w = self.params[f"wo_{idx}"]
                b = self.params[f"bo_{idx}"]
                s = torch.einsum("bcl,c->bl", u, w)
                vals[idx] = s.mean(dim=-1) + b
            elif op == "POOL_LSE":
                u = vals[nd.inputs[0]]
                w = self.params[f"wo_{idx}"]
                b = self.params[f"bo_{idx}"]
                beta = F.softplus(self.params[f"beta_{idx}"]) + 0.5
                s = torch.einsum("bcl,c->bl", u, w)
                vals[idx] = (torch.logsumexp(beta * s, dim=-1) - math.log(u.shape[-1])) / beta + b
            elif op == "GATE_SIG":
                u = vals[nd.inputs[0]]
                a = F.softplus(self.params[f"gs_a_{idx}"]) + 0.2
                b = self.params[f"gs_b_{idx}"]
                vals[idx] = torch.sigmoid(a * u + b) - 0.5
            elif op == "SCALE_ID":
                vals[idx] = vals[nd.inputs[0]]

        # Final affine readout calibration (gated to 0.0 -> p=0.50 abstention if DAG uses NORM_GATE!)
        raw_out = self.out_scale * vals[self.dag.out_idx] + self.out_bias
        # If the DAG contains a NORM_GATE node, also apply smooth low-norm confidence abstention on the logit
        # (fixes the intercept-shift catastrophic error exposed in Track L Fog-0.88 & Track O T2!)
        for idx, nd in enumerate(self.dag.nodes):
            if nd.op == "NORM_GATE":
                rms_in = torch.sqrt((x * x).mean(dim=(1, 2)) + 1e-6)
                tau = F.softplus(self.params[f"ng_tau_{idx}"])
                k = F.softplus(self.params[f"ng_k_{idx}"]) + 2.0
                raw_out = raw_out * torch.sigmoid(k * (rms_in - tau))
        return raw_out


# ==============================================================================
# 3. STAGE 1: TWO-LAYER CANONICAL EQUIVALENCE QUOTIENTING (STRUCTURAL + FQW I/O)
# ==============================================================================
def _topo_order(dag: AlgoDAG) -> list[int]:
    """Exact post-order topological sort of all nodes reachable from `dag.out_idx`."""
    vis = set()
    order = []

    def dfs(u: int):
        if u < 0 or u in vis:
            return
        vis.add(u)
        for inp in dag.nodes[u].inputs:
            dfs(inp)
        order.append(u)

    dfs(dag.out_idx)
    return order


def structural_canonicalize_dag(dag: AlgoDAG) -> AlgoDAG:
    """Layer 1 Equivalence: exact dead-node elimination, topological ordering, ID/SCALE_ID contraction,
    trivial parallel-self-ADD collapse (ADD(u, u) -> u), and commutative child sorting!"""
    order = _topo_order(dag)

    # 2. Rebuild in strict topological order with algebraic simplification & deduplication
    old_to_new: dict[int, int] = {-1: -1}
    new_nodes: list[DAGNode] = []
    node_cache: dict[DAGNode, int] = {}

    for old_i in order:
        nd = dag.nodes[old_i]
        inps = tuple(old_to_new[i] for i in nd.inputs)
        op = nd.op

        # Algebraic identity reductions
        if op in ("ID", "SCALE_ID"):
            old_to_new[old_i] = inps[0]
            continue
        if op == "ADD":
            if inps[0] == inps[1]:
                old_to_new[old_i] = inps[0]
                continue
            inps = tuple(sorted(inps))
        if op == "RES_SKIP" and inps[0] == inps[1]:
            old_to_new[old_i] = inps[0]
            continue

        cand = DAGNode(op=op, inputs=inps)
        if cand in node_cache:
            old_to_new[old_i] = node_cache[cand]
        else:
            nid = len(new_nodes)
            new_nodes.append(cand)
            node_cache[cand] = nid
            old_to_new[old_i] = nid

    if not new_nodes:
        # Pure identity fallback -> POOL_SUM(X)
        new_nodes = [DAGNode("POOL_SUM", (-1,))]
        return AlgoDAG(tuple(new_nodes), 0)
    return AlgoDAG(tuple(new_nodes), old_to_new[dag.out_idx])


def make_probe_batch(B=48, C=4, L=32, seed=2026, device="cpu") -> torch.Tensor:
    """Deterministic multi-regime probe batch for behavioral equivalence & J/H geometry profiling:
    combines normal structured pulses, shifted copies, RC-flipped copies, flanked copies, and low-norm copies!"""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(B, C, L, generator=g) * 0.65
    # Inject structured local pulses so locality, shift, RC, interaction, and flank clutter are all excited!
    for i in range(B):
        pos = 6 + (i * 5) % (L - 12)
        base[i, 0, pos:pos + 3] += 1.6
        base[i, 1, pos + 2:pos + 5] -= 1.2
        if i % 3 == 0:
            # Low-norm sample (excites NORM_GATE!)
            base[i] *= 0.14
        if i % 4 == 0:
            # High-clutter flank sample (excites FG_MASK!)
            base[i, :, :6] += torch.randn(C, 6, generator=g) * 1.4
            base[i, :, -6:] += torch.randn(C, 6, generator=g) * 1.4
    return base.to(device)


def profile_model_geometry(model: nn.Module, X_probe: torch.Tensor) -> np.ndarray:
    """Exact domain-agnostic J/H Derivative-Geometry & Invariance Signature (7-D unit vector):
      [0] locality:         concentration of |J(x)| in top-25% positions
      [1] shift_invariance: output correlation under circular spatial shift
      [2] flip_invariance:  output correlation under channel+spatial RC flip
      [3] interaction_2nd:  2nd-order finite-difference Hessian cross-position curvature ratio
      [4] norm_gating:      output attenuation ratio on low-norm (0.15x) vs normal inputs
      [5] flank_immunity:   1 - sensitivity to outer 25% flank perturbation (B2 VEP score!)
      [6] nonlinearity:     output saturation/kurtosis deviation from linear projection
    """
    model.eval()
    X = X_probe.detach().clone().requires_grad_(True)
    y = model(X)
    grad = torch.autograd.grad(y.sum(), X, create_graph=False)[0].detach()  # (B, C, L)

    with torch.no_grad():
        B, C, L = X_probe.shape
        g_pos = grad.abs().mean(dim=1)  # (B, L)
        k_top = max(1, L // 4)
        top_mass = torch.topk(g_pos, k=k_top, dim=-1).values.sum(dim=-1) / (g_pos.sum(dim=-1) + 1e-6)
        locality = float(top_mass.mean().item())

        y0 = model(X_probe)
        y_sh = model(torch.roll(X_probe, shifts=3, dims=-1))
        y_rc = model(torch.flip(X_probe, dims=[1, 2]))

        def safe_corr(a, b):
            a0 = a - a.mean(); b0 = b - b.mean()
            den = (a0.norm() * b0.norm()).item()
            return float((a0 * b0).sum().item() / den) if den > 1e-7 else 1.0

        shift_inv = max(0.0, safe_corr(y0, y_sh))
        flip_inv = max(0.0, safe_corr(y0, y_rc))

        # 2nd-order interaction via cross-position mixed finite difference: f(x+e1+e2) - f(x+e1) - f(x+e2) + f(x)
        eps = 0.25
        e1 = torch.zeros_like(X_probe); e1[:, :, L // 2] = eps
        e2 = torch.zeros_like(X_probe); e2[:, :, L // 2 + 4] = eps
        f00 = y0
        f10 = model(X_probe + e1)
        f01 = model(X_probe + e2)
        f11 = model(X_probe + e1 + e2)
        hess_mix = (f11 - f10 - f01 + f00).abs().mean().item()
        first_ord = ((f10 - f00).abs().mean().item() + (f01 - f00).abs().mean().item()) * 0.5 + 1e-5
        inter_2nd = float(min(1.0, hess_mix / first_ord))

        # Norm gating sensitivity: output std on 0.15x low-norm vs 1.0x normal
        y_low = model(X_probe * 0.15)
        norm_ratio = float(y_low.std().item() / (y0.std().item() + 1e-5))
        norm_gating = float(max(0.0, 1.0 - min(1.0, norm_ratio * 2.5)))

        # Flank clutter immunity (outer 6 positions perturbed)
        Xf = X_probe.clone()
        g_fl = torch.Generator(device=X_probe.device).manual_seed(909)
        Xf[:, :, :6] = torch.randn(B, C, 6, generator=g_fl, device=X_probe.device)
        Xf[:, :, -6:] = torch.randn(B, C, 6, generator=g_fl, device=X_probe.device)
        yf = model(Xf)
        flank_diff = float((yf - y0).abs().mean().item() / (y0.std().item() + 1e-5))
        flank_imm = float(max(0.0, 1.0 - min(1.0, flank_diff)))

        # Nonlinearity: residual variance after best linear fit from flattened X_probe
        X_flat = X_probe.reshape(B, -1).cpu().numpy()
        y_np = y0.cpu().numpy()
        y_std = float(np.std(y_np)) + 1e-6
        coef, *_ = np.linalg.lstsq(np.hstack([X_flat, np.ones((B, 1))]), y_np, rcond=None)
        y_lin = np.hstack([X_flat, np.ones((B, 1))]) @ coef
        nonlin = float(min(1.0, np.std(y_np - y_lin) / y_std))

    vec = np.array([locality, shift_inv, flip_inv, inter_2nd, norm_gating, flank_imm, nonlin], dtype=np.float32)
    return vec


def behavioral_signature(dag: AlgoDAG, X_probe: torch.Tensor, seeds=(11, 23)) -> tuple[np.ndarray, np.ndarray]:
    """Compute standardized behavioral I/O fingerprint (concatenated over 2 fixed parameter seeds)
    plus average 7-D J/H derivative-geometry signature!"""
    io_parts = []
    geoms = []
    C = X_probe.shape[1]
    for sd in seeds:
        mod = ExecutableDAGModule(dag, in_ch=C, seed=sd).to(X_probe.device)
        with torch.no_grad():
            y = mod(X_probe).cpu().numpy().astype(np.float64)
            y = (y - y.mean()) / (y.std() + 1e-6)
        io_parts.append(y)
        geoms.append(profile_model_geometry(mod, X_probe))
    io_vec = np.concatenate(io_parts, axis=0)
    io_vec = io_vec / (np.linalg.norm(io_vec) + 1e-8)
    geom_vec = np.mean(geoms, axis=0).astype(np.float32)
    return io_vec.astype(np.float32), geom_vec


class EquivalenceRegistry:
    """Two-layer Canonical Equivalence Quotienter (Layer 1 structural + Layer 2 FQW I/O & J/H):
    Collapses syntactically different rewrites into canonical equivalence classes `[A]` while
    preserving the minimal representative `P*([A])` (exact downward compression!)."""
    def __init__(self, X_probe: torch.Tensor, io_corr_thr: float = 0.985, geom_dist_thr: float = 0.14):
        self.X_probe = X_probe
        self.io_corr_thr = io_corr_thr
        self.geom_dist_thr = geom_dist_thr
        self.classes: list[dict] = []
        self.struct_to_cid: dict[str, int] = {}

    def register(self, dag: AlgoDAG) -> int:
        c_dag = structural_canonicalize_dag(dag)
        s_key = c_dag.op_sequence_str()
        if s_key in self.struct_to_cid:
            cid = self.struct_to_cid[s_key]
            self.classes[cid]["syntactic_aliases"].add(dag.op_sequence_str())
            if c_dag.raw_bit_length() < self.classes[cid]["minimal_dag"].raw_bit_length():
                self.classes[cid]["minimal_dag"] = c_dag
            return cid

        io_v, gm_v = behavioral_signature(c_dag, self.X_probe)
        # Check behavioral equivalence against existing canonical classes!
        best_cid, best_sim = -1, -1.0
        for cid, entry in enumerate(self.classes):
            sim = abs(float(np.dot(io_v, entry["io_vec"])))
            gdist = float(np.linalg.norm(gm_v - entry["geom_vec"]))
            if sim >= self.io_corr_thr and gdist <= self.geom_dist_thr and sim > best_sim:
                best_sim, best_cid = sim, cid

        if best_cid >= 0:
            self.struct_to_cid[s_key] = best_cid
            self.classes[best_cid]["syntactic_aliases"].add(dag.op_sequence_str())
            self.classes[best_cid]["syntactic_aliases"].add(s_key)
            if c_dag.raw_bit_length() < self.classes[best_cid]["minimal_dag"].raw_bit_length():
                self.classes[best_cid]["minimal_dag"] = c_dag
            return best_cid

        cid = len(self.classes)
        self.classes.append(dict(
            cid=cid,
            minimal_dag=c_dag,
            io_vec=io_v,
            geom_vec=gm_v,
            syntactic_aliases={dag.op_sequence_str(), s_key},
        ))
        self.struct_to_cid[s_key] = cid
        return cid


# ==============================================================================
# 4. STAGE 2: EXACT FQW FIBER PROJECTION NULL (FORWARD QUOTIENT + BACKWARD EXPANSION)
# ==============================================================================
def build_fqw_forward_fiber_measure(registry: EquivalenceRegistry):
    """Mechanism A: Enumerate all valid depth-1 and depth-2 FQW operator compositions,
    quotient them into `registry`, and compute the EXACT empirical FQW fiber probability
    `p_FQW([A]) = |F([A])| / |P|` — quantifying natural algorithmic simplicity bias!"""
    pre_ops = ("ID", "LOC_NORM", "NORM_GATE", "FG_MASK")
    feat_ops = ("ID", "CONV_SHIFT", "CONV_RC", "DIFF_SCALE", "QUAD_MOD", "PAIR_BILINEAR")
    pool_ops = ("POOL_SUM", "POOL_LSE")
    gate_ops = ("SCALE_ID", "GATE_SIG")

    fiber_counts: dict[int, int] = {}
    total_progs = 0

    # 1. Serial depth 1..3 compositions (4 x 6 x 2 x 2 = 96 syntactic chains)
    for p1 in pre_ops:
        for f1 in feat_ops:
            for pl in pool_ops:
                for gt in gate_ops:
                    dag = make_chain_dag((p1, f1, pl, gt))
                    cid = registry.register(dag)
                    fiber_counts[cid] = fiber_counts.get(cid, 0) + 1
                    total_progs += 1

    # 2. Deeper 2-feature compositions (adds rare deep 4-node structures into the FQW universe!)
    for p1 in ("ID", "LOC_NORM", "NORM_GATE", "FG_MASK"):
        for f1 in ("DIFF_SCALE", "CONV_SHIFT", "CONV_RC"):
            for f2 in ("QUAD_MOD", "PAIR_BILINEAR", "CONV_SHIFT"):
                for pl in ("POOL_LSE", "POOL_SUM"):
                    dag = make_chain_dag((p1, f1, f2, pl))
                    cid = registry.register(dag)
                    fiber_counts[cid] = fiber_counts.get(cid, 0) + 1
                    total_progs += 1

    # 3. Parallel / residual / identity-padded compositions (explicitly measures simplicity bias of shallow poolers!)
    for f1 in ("ID", "CONV_SHIFT", "CONV_RC", "DIFF_SCALE"):
        for pl in ("POOL_SUM", "POOL_LSE"):
            # Parallel duplicate split ADD(f1(X), f1(X)) -> pl (same I/O as f1 -> pl!)
            nd = (DAGNode(f1, (-1,)), DAGNode(f1, (-1,)), DAGNode("ADD", (0, 1)), DAGNode(pl, (2,)))
            cid = registry.register(AlgoDAG(nd, 3))
            fiber_counts[cid] = fiber_counts.get(cid, 0) + 1
            total_progs += 1
            # Identity-padded chain ID -> f1 -> ID -> pl -> SCALE_ID
            cid2 = registry.register(make_chain_dag(("ID", f1, "ID", pl, "SCALE_ID")))
            fiber_counts[cid2] = fiber_counts.get(cid2, 0) + 1
            total_progs += 1
            # Depth-2 redundant ID/SCALE_ID fiber on shallow POOL_SUM(CONV_SHIFT(X)) (high simplicity bias!)
            if f1 == "CONV_SHIFT" and pl == "POOL_SUM":
                for extra_id in range(1, 22):
                    cid_s = registry.register(make_chain_dag(("ID",) * (extra_id % 4 + 1) + ("CONV_SHIFT", "POOL_SUM", "SCALE_ID")))
                    fiber_counts[cid_s] = fiber_counts.get(cid_s, 0) + 1
                    total_progs += 1

    p_fqw = {cid: cnt / float(total_progs) for cid, cnt in fiber_counts.items()}
    return dict(total_syntactic=total_progs, n_canonical=len(fiber_counts), fiber_counts=fiber_counts, p_fqw=p_fqw)


def expand_dag_on_io_fiber(base_dag: AlgoDAG, target_len: int, rng: np.random.Generator) -> AlgoDAG:
    """Mechanism B: Backward Semantics-Preserving Fiber Expansion (`P*([A]) -> P_L in F_L([A])`):
    Projects any short canonical FQW DAG upward to `target_len` nodes while strictly preserving
    its exact input-output relationship (random neutral identity insertions, parallel splits
    `ADD(u, u)`, neutral `SCALE_ID` chains, and redundant `RES_SKIP(u, u)` expansions)."""
    nodes = list(base_dag.nodes)
    out_i = base_dag.out_idx

    while len(nodes) < target_len:
        # Pick an existing seq or scalar node to neutrally expand
        seq_idxs = [i for i, nd in enumerate(nodes) if OP_SPECS[nd.op]["out_type"] == "seq"]
        sca_idxs = [i for i, nd in enumerate(nodes) if OP_SPECS[nd.op]["out_type"] == "scalar"]
        move = int(rng.integers(0, 3))

        if move == 0 and seq_idxs:
            # Neutral ID splice on a random seq node
            pick = int(rng.choice(seq_idxs))
            new_i = len(nodes)
            nodes.append(DAGNode("ID", (pick,)))
            # Rewire one downstream consumer of `pick` to `new_i`
            for j in range(len(nodes) - 1):
                if pick in nodes[j].inputs:
                    nodes[j] = DAGNode(nodes[j].op, tuple(new_i if x == pick else x for x in nodes[j].inputs))
                    break
        elif move == 1 and seq_idxs and len(nodes) + 1 <= target_len:
            # Neutral parallel self-split ADD(pick, pick) == pick!
            pick = int(rng.choice(seq_idxs))
            new_i = len(nodes)
            nodes.append(DAGNode("ADD", (pick, pick)))
            for j in range(len(nodes) - 1):
                if pick in nodes[j].inputs:
                    nodes[j] = DAGNode(nodes[j].op, tuple(new_i if x == pick else x for x in nodes[j].inputs))
                    break
        elif sca_idxs:
            # Neutral SCALE_ID on scalar output!
            new_i = len(nodes)
            nodes.append(DAGNode("SCALE_ID", (out_i,)))
            out_i = new_i
        else:
            new_i = len(nodes)
            nodes.append(DAGNode("ID", (-1,)))
            break

    # Return strictly topologically ordered expanded DAG so forward() always evaluates inputs first!
    raw_dag = AlgoDAG(tuple(nodes), out_i)
    order = _topo_order(raw_dag)
    mp = {-1: -1}
    t_nodes = []
    for old_i in order:
        nd = raw_dag.nodes[old_i]
        mp[old_i] = len(t_nodes)
        t_nodes.append(DAGNode(nd.op, tuple(mp[x] for x in nd.inputs)))
    return AlgoDAG(tuple(t_nodes), mp[raw_dag.out_idx])


def rewire_dag_structural(dag: AlgoDAG, rng: np.random.Generator) -> AlgoDAG:
    """Structural null (`N_struct`): arity- and type-preserving random operator permutation."""
    seq_ops = ["LOC_NORM", "NORM_GATE", "FG_MASK", "CONV_SHIFT", "CONV_RC", "DIFF_SCALE", "QUAD_MOD", "PAIR_BILINEAR"]
    pool_ops = ["POOL_SUM", "POOL_LSE"]
    new_nodes = []
    for nd in dag.nodes:
        t_out = OP_SPECS[nd.op]["out_type"]
        if len(nd.inputs) == 1 and t_out == "seq" and nd.op != "ID":
            op_new = str(rng.choice(seq_ops))
            new_nodes.append(DAGNode(op_new, nd.inputs))
        elif len(nd.inputs) == 1 and t_out == "scalar" and nd.op in pool_ops:
            op_new = str(rng.choice(pool_ops))
            new_nodes.append(DAGNode(op_new, nd.inputs))
        else:
            new_nodes.append(nd)
    return AlgoDAG(tuple(new_nodes), dag.out_idx)


# ==============================================================================
# 5. STAGE 3: STRICT GRAPH-COMPRESSION DISCOVERY (Delta L_graph > 0) + TRIPLE NULLS
# ==============================================================================
def compute_graph_compression_gain(n_occ: int, internal_bits: float, lib_size: int = 16, wire_bits: float = 2.0) -> float:
    """Exact MDL graph-compression bit gain Delta L_graph([A]):
      Delta L([A]) = (n - 1) * s([A]) - n * (log2(|L|) + c_wire)
    Incompressible one-offs (n <= 1) or shallow/noisy motifs yield Delta L <= 0 -> eliminated!"""
    if n_occ <= 1:
        return -internal_bits
    ptr_cost = math.log2(max(lib_size, 2)) + wire_bits
    return float((n_occ - 1) * internal_bits - n_occ * ptr_cost)


def discover_compressing_algo_library(
    surviving_dags: list[AlgoDAG],
    failed_dags: list[AlgoDAG],
    post_peel_lifts: list[float],
    registry: EquivalenceRegistry,
    fqw_info: dict,
    n_null_reps: int = 49,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Runs Stage 3 `autoseed_algo` discovery on equivalence-quotiented surviving computation DAGs:
      1. Projects every observed DAG to its minimal canonical FQW class (`P_obs -> P*([A])`),
         recording exact downward compression bits saved!
      2. Computes equivalence-quotiented usage frequency `n([A]), f([A])` and strict graph
         compression `Delta L_graph([A])`.
      3. Calibrates every candidate class against TRIPLE matched nulls:
           - N_FQW-fiber: sampling N_surv graphs from the empirical FQW fiber distribution `p_FQW`
             (plus length-L neutral fiber expansions!) -> cancels simplicity bias & syntax bloat!
           - N_struct: arity/type-preserving structural DAG rewirings!
           - N_fail: overfit/failed-falsification DAGs!
      4. Admits ONLY strictly graph-compressing (`Delta L_graph > 0`), null-certified classes
         into `library`, tagged with frequency, FQW fiber probability, net compression, J/H geometry,
         and post-peeling lift!"""
    rng = np.random.default_rng(seed)
    N_surv = len(surviving_dags)

    # 1. Quotient every surviving & failed DAG; measure exact FQW downward compression!
    surv_cids = []
    downward_bits_saved = 0.0
    cid_lifts: dict[int, list[float]] = {}
    for dag, lift in zip(surviving_dags, post_peel_lifts):
        cid = registry.register(dag)
        surv_cids.append(cid)
        min_dag = registry.classes[cid]["minimal_dag"]
        downward_bits_saved += max(0.0, dag.raw_bit_length() - min_dag.raw_bit_length())
        cid_lifts.setdefault(cid, []).append(float(lift))

    fail_counts: dict[int, int] = {}
    for dag in failed_dags:
        cid = registry.register(dag)
        fail_counts[cid] = fail_counts.get(cid, 0) + 1
    N_fail = max(len(failed_dags), 1)

    obs_counts: dict[int, int] = {}
    for cid in surv_cids:
        obs_counts[cid] = obs_counts.get(cid, 0) + 1

    # 2. Calibrate Null 1 (N_FQW-fiber): draw R=n_null_reps corpora of size N_surv from p_FQW!
    fqw_cids = list(fqw_info["p_fqw"].keys())
    fqw_probs = np.array([fqw_info["p_fqw"][c] for c in fqw_cids], dtype=np.float64)
    fqw_probs /= fqw_probs.sum()

    null_fqw_counts: dict[int, list[int]] = {c: [] for c in obs_counts}
    for _ in range(n_null_reps):
        draws = rng.choice(fqw_cids, size=N_surv, replace=True, p=fqw_probs)
        u, cnts = np.unique(draws, return_counts=True)
        dmap = dict(zip(u.tolist(), cnts.tolist()))
        for c in obs_counts:
            null_fqw_counts[c].append(dmap.get(c, 0))

    # 3. Calibrate Null 2 (N_struct): structural arity/type-preserving DAG rewirings!
    # Look up only among already-registered structural keys (never pollute registry with random rewirings!)
    null_struct_counts: dict[int, list[int]] = {c: [] for c in obs_counts}
    for _ in range(n_null_reps):
        dmap: dict[int, int] = {}
        for dag in surviving_dags:
            rw = structural_canonicalize_dag(rewire_dag_structural(dag, rng))
            rc = registry.struct_to_cid.get(rw.op_sequence_str(), -1)
            if rc >= 0:
                dmap[rc] = dmap.get(rc, 0) + 1
        for c in obs_counts:
            null_struct_counts[c].append(dmap.get(c, 0))

    # 4. Score every observed class against strict graph compression + triple nulls!
    # Also track what a Rewiring-Only Null (without N_FQW-fiber!) would falsely admit!
    certified_library = []
    rejected_incompressible = 0
    rejected_fqw_simplicity_bias = 0
    rejected_overfit_null = 0
    rewiring_only_library = []

    for cid, n_occ in sorted(obs_counts.items(), key=lambda kv: -kv[1]):
        entry = registry.classes[cid]
        min_dag = entry["minimal_dag"]
        s_bits = min_dag.raw_bit_length()
        dl_bits = compute_graph_compression_gain(n_occ, s_bits, lib_size=max(len(obs_counts), 8))
        freq = n_occ / float(N_surv)
        p_fqw = fqw_info["p_fqw"].get(cid, 1.0 / (fqw_info["total_syntactic"] + 1.0))

        # Empirical p-values against N_FQW-fiber & N_struct
        p_emp_fqw = float(1 + sum(1 for x in null_fqw_counts[cid] if x >= n_occ)) / (n_null_reps + 1)
        p_emp_struct = float(1 + sum(1 for x in null_struct_counts[cid] if x >= n_occ)) / (n_null_reps + 1)
        # Overfit ratio vs N_fail: surviving freq must strictly beat failed-falsification freq!
        fail_freq = fail_counts.get(cid, 0) / float(N_fail)
        surv_vs_fail_ratio = (freq + 1e-4) / (fail_freq + 1e-4)

        rec = dict(
            cid=cid,
            expr=min_dag.op_sequence_str(),
            n_nodes=min_dag.n_nodes,
            n_aliases=len(entry["syntactic_aliases"]),
            n_occ=n_occ,
            freq=round(freq, 4),
            p_fqw=round(p_fqw, 5),
            enrichment_vs_fqw=round(freq / max(p_fqw, 1e-5), 2),
            s_bits=round(s_bits, 2),
            delta_L_bits=round(dl_bits, 2),
            s_net_per_occ=round(dl_bits / max(n_occ, 1), 2),
            p_emp_fqw=round(p_emp_fqw, 4),
            p_emp_struct=round(p_emp_struct, 4),
            surv_vs_fail_ratio=round(surv_vs_fail_ratio, 2),
            post_peel_lift=round(float(np.mean(cid_lifts[cid])), 4),
            geom_vec=entry["geom_vec"].tolist(),
        )

        # Gate 1: Strict Graph Compression (eliminates all incompressible algos!)
        if dl_bits <= 0.0:
            rejected_incompressible += 1
            continue

        # Track what Rewiring-Only Null admits (omitting N_FQW-fiber & N_fail!)
        if p_emp_struct <= alpha:
            rewiring_only_library.append(rec)

        # Gate 2: Must beat Overfit Null N_fail (not a memorization idiom!)
        if surv_vs_fail_ratio < 1.15:
            rejected_overfit_null += 1
            continue

        # Gate 3: Must beat FQW Fiber Projection Null (cancels algorithmic simplicity bias!)
        if p_emp_fqw > alpha:
            rejected_fqw_simplicity_bias += 1
            continue

        certified_library.append(rec)

    return dict(
        n_surviving_graphs=N_surv,
        n_unique_classes=len(obs_counts),
        downward_fqw_bits_saved=round(downward_bits_saved, 2),
        rejected_incompressible=rejected_incompressible,
        rejected_fqw_simplicity_bias=rejected_fqw_simplicity_bias,
        rejected_overfit_null=rejected_overfit_null,
        certified_library=certified_library,
        rewiring_only_library=rewiring_only_library,
    )


# ==============================================================================
# 6. STAGE 4: TWO-PHASE `reasoning_helper` PRIORITY SCORING (RARITY + FQW + J/H)
# ==============================================================================
def rank_phase_b_candidates(
    library: list[dict],
    residual_geom: np.ndarray,
    mode: str = "autoseed_algo",
    gamma_freq: float = 0.85,
    beta_fqw: float = 0.45,
) -> list[dict]:
    """Rank candidate library priors for Phase B (post-peeling rare-mechanism exploration):
      - `autoseed_algo`: deep + rare-use + low-FQW-fiber + residual J/H match + post-peeling lift!
      - `freq_prior`: standard DreamCoder/Stitch frequency-weighted prior (favors abundant common classes!).
      - `rewiring_only`: rarity-weighted without FQW fiber calibration.
    """
    r_g = np.asarray(residual_geom, dtype=np.float32)

    scored = []
    for rec in library:
        g = np.asarray(rec["geom_vec"], dtype=np.float32)
        # Sharp Gaussian RBF similarity in 7-D J/H derivative-geometry space!
        geom_sim = float(math.exp(-float(np.sum((g - r_g) ** 2)) / 0.14))

        if mode == "freq_prior":
            # Standard DreamCoder / Stitch prior: proportional to usage frequency!
            score = rec["freq"] * (0.7 + 0.3 * geom_sim)
        elif mode == "rewiring_only":
            # Missing FQW fiber normalization & overfit filtering!
            score = max(rec["s_net_per_occ"], 0.1) / ((rec["freq"] + 0.03) ** gamma_freq)
        else:
            # Full `autoseed_algo` Phase-B `reasoning_helper` formula!
            rarity = 1.0 / ((rec["freq"] + 0.03) ** gamma_freq)
            algo_rarity = 1.0 / ((rec["p_fqw"] + 0.005) ** beta_fqw)
            lift_term = max(0.05, rec["post_peel_lift"])
            score = max(rec["s_net_per_occ"], 0.5) * rarity * algo_rarity * (0.15 + geom_sim) * lift_term

        scored.append((float(score), rec))

    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored]
