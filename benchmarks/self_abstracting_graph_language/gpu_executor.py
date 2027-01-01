"""GPU-Parallel Graph Program Executor & Exact Graph Hypersphere Subtraction (`gpu_executor.py`).

Executes batches of `B` candidate `GraphProgram` subroutines simultaneously on CUDA (RTX 3060)
using batched tensor graph operations `(N_graphs, V, V)` x `(B, N_graphs, V)` and scores all
`B` candidate subroutines in parallel with **Exact Graph Hypersphere Subtraction**:

    tau_graph(r, B, delta) = gamma_hs * sigma_resid * sqrt(r + 2 * ln(max(B, 1) / delta))

Any candidate subroutine whose residual projection norm falls inside the combined finite-N
sampling-noise + parallel-trial multiplicity hypersphere collapses identically to 0.0!
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from graph_lang import BASE_OPS, GraphNode, GraphProgram, LanguageLibrary


def resolve_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class GraphDatasetSplit:
    """Batched graph dataset stored directly as contiguous float32 tensors on `device`."""

    A: torch.Tensor       # (N_g, V, V) adjacency (0/1)
    A_norm: torch.Tensor  # (N_g, V, V) row-normalized D^{-1} A
    X: torch.Tensor       # (N_g, C, V) node input channels
    y: torch.Tensor       # (N_g, V) node regression targets
    n_graphs: int
    n_nodes: int
    n_channels: int
    device: torch.device

    @classmethod
    def from_numpy(
        cls,
        A_np: np.ndarray,
        X_np: np.ndarray,
        y_np: np.ndarray,
        device: torch.device,
    ) -> "GraphDatasetSplit":
        A_t = torch.tensor(A_np, dtype=torch.float32, device=device)
        deg = A_t.sum(dim=-1, keepdim=True).clamp(min=1.0)
        A_norm = A_t / deg
        X_t = torch.tensor(X_np, dtype=torch.float32, device=device)
        y_t = torch.tensor(y_np, dtype=torch.float32, device=device)
        return cls(
            A=A_t,
            A_norm=A_norm,
            X=X_t,
            y=y_t,
            n_graphs=int(A_t.shape[0]),
            n_nodes=int(A_t.shape[1]),
            n_channels=int(X_t.shape[1]),
            device=device,
        )


# ==============================================================================
# Batched Elementary Op Execution on CUDA
# ==============================================================================
def _apply_base_op_batched(
    op: str,
    inputs: Sequence[torch.Tensor],
    A: torch.Tensor,       # (N_g, V, V)
    A_norm: torch.Tensor,  # (N_g, V, V)
    *,
    param: Optional[float] = None,
) -> torch.Tensor:
    """Execute a Level-0 op over a batch of `B` candidate fields simultaneously.
    Each input tensor has shape `(B, N_g, V)` -> output `(B, N_g, V)`."""
    if op == "NBR_SUM":
        # (B, N_g, V) x (N_g, V, V) -> (B, N_g, V)
        return torch.einsum("gnm,bgm->bgn", A, inputs[0])
    if op == "NBR_MEAN":
        return torch.einsum("gnm,bgm->bgn", A_norm, inputs[0])
    if op == "NBR_MAX":
        # Masked max over neighbors: (B, N_g, 1, V) masked by A (1, N_g, V, V)
        u = inputs[0]
        # Avoid allocating huge 4D tensor if B is very large by chunking
        B, Ng, V = u.shape
        mask = (A > 0.5).unsqueeze(0)  # (1, N_g, V, V)
        has_nbr = (A.sum(dim=-1) > 0.5).unsqueeze(0)  # (1, N_g, V)
        out = torch.empty_like(u)
        chunk = max(1, min(B, 64))
        for s0 in range(0, B, chunk):
            u_c = u[s0 : s0 + chunk].unsqueeze(2).expand(-1, -1, V, -1)
            masked = u_c.masked_fill(~mask, -1e9)
            mx = masked.max(dim=-1).values
            out[s0 : s0 + chunk] = torch.where(has_nbr, mx, torch.zeros_like(mx))
        return out
    if op == "ABS":
        return torch.abs(inputs[0])
    if op == "SQ":
        return torch.clamp(inputs[0], -20.0, 20.0) ** 2
    if op == "NEG":
        return -inputs[0]
    if op == "RELU":
        return torch.relu(inputs[0])
    if op == "STEP":
        th = 0.5 if param is None else float(param)
        return (inputs[0] > th).to(inputs[0].dtype)
    if op == "TANH":
        return torch.tanh(inputs[0])
    if op == "ADD":
        return inputs[0] + inputs[1]
    if op == "SUB":
        return inputs[0] - inputs[1]
    if op == "MUL":
        return torch.clamp(inputs[0], -20.0, 20.0) * torch.clamp(inputs[1], -20.0, 20.0)
    if op == "MASK":
        return inputs[0] * (inputs[1] > 0.5).to(inputs[0].dtype)
    raise ValueError(f"Unknown base op={op!r}")


def eval_single_program(
    prog: GraphProgram,
    split: GraphDatasetSplit,
    lib: LanguageLibrary,
    *,
    memo_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """Evaluate a single `GraphProgram` (any recursion level) -> tensor `(N_g, V)` on `split.device`.
    Uses exact Level-0 expansion when needed or direct recursive primitive evaluation."""
    expanded = lib.inline_expand(prog)
    key = expanded.canonical_key()
    if memo_cache is not None and key in memo_cache:
        return memo_cache[key]

    vals: List[torch.Tensor] = []
    for nd in expanded.nodes:
        if nd.op == "ARG":
            c = min(nd.arg_idx, split.n_channels - 1)
            vals.append(split.X[:, c, :].unsqueeze(0))  # (1, N_g, V)
        else:
            ins = [vals[j] for j in nd.inputs]
            out = _apply_base_op_batched(nd.op, ins, split.A, split.A_norm, param=nd.param)
            out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
            vals.append(out)
    res = vals[expanded.output_idx].squeeze(0)  # (N_g, V)
    if memo_cache is not None:
        memo_cache[key] = res
    return res


def eval_programs_batched_gpu(
    programs: Sequence[GraphProgram],
    split: GraphDatasetSplit,
    lib: LanguageLibrary,
    *,
    op_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """GPU-parallel evaluation of `B` candidate `GraphProgram` subroutines simultaneously!

    Uses **structural topological wave-batching**:
      1. Expands all `B` programs to canonical Level-0 DAGs.
      2. Deduplicates shared subexpressions across ALL `B` candidates globally (common-subexpression
         elimination across the entire parallel search batch!).
      3. Groups all nodes at the same topological depth & identical `(op, param)` into a SINGLE
         batched CUDA kernel call `(B_op, N_g, V)`!

    Returns `(B, N_g, V)` tensor on `split.device`.
    """
    if not programs:
        return torch.zeros((0, split.n_graphs, split.n_nodes), dtype=torch.float32, device=split.device)

    expanded_list = [lib.inline_expand(p) for p in programs]
    expr_tensor: Dict[str, torch.Tensor] = {} if op_cache is None else op_cache

    # Seed ARG channels
    for c in range(split.n_channels):
        k_arg = f"ARG({c})"
        if k_arg not in expr_tensor:
            expr_tensor[k_arg] = split.X[:, c, :]  # (N_g, V)

    # Collect unique subexpression AST nodes across all B programs sorted by depth
    pending_by_depth: Dict[int, Dict[str, Tuple[str, Tuple[str, ...], Optional[float]]]] = {}
    prog_out_keys: List[str] = []

    for exp in expanded_list:
        local_keys: List[str] = []
        local_depths: List[int] = []
        for nd in exp.nodes:
            if nd.op == "ARG":
                c = min(nd.arg_idx, split.n_channels - 1)
                k = f"ARG({c})"
                d = 0
            else:
                in_ks = [local_keys[j] for j in nd.inputs]
                ptag = f"[{nd.param:.3f}]" if nd.param is not None else ""
                if nd.op in ("ADD", "MUL") and len(in_ks) == 2:
                    in_ks_sorted = sorted(in_ks)
                    k = f"{nd.op}{ptag}({in_ks_sorted[0]},{in_ks_sorted[1]})"
                    in_tup = tuple(in_ks_sorted)
                else:
                    k = f"{nd.op}{ptag}({','.join(in_ks)})"
                    in_tup = tuple(in_ks)
                d = 1 + max((local_depths[j] for j in nd.inputs), default=0)
                if k not in expr_tensor:
                    pending_by_depth.setdefault(d, {})[k] = (nd.op, in_tup, nd.param)
            local_keys.append(k)
            local_depths.append(d)
        prog_out_keys.append(local_keys[exp.output_idx])

    # Execute wave-by-wave on GPU, batching ALL identical `(op, param)` at depth `d` into one CUDA kernel!
    for depth in sorted(pending_by_depth.keys()):
        by_op: Dict[Tuple[str, Optional[float]], List[Tuple[str, Tuple[str, ...]]]] = {}
        for k, (op_name, in_tup, p_val) in pending_by_depth[depth].items():
            if k not in expr_tensor:
                by_op.setdefault((op_name, p_val), []).append((k, in_tup))
        for (op_name, p_val), items in by_op.items():
            arity = int(BASE_OPS[op_name]["arity"])
            batched_ins = []
            for a_i in range(arity):
                batched_ins.append(torch.stack([expr_tensor[it[1][a_i]] for it in items], dim=0))  # (B_op, N_g, V)
            out_b = _apply_base_op_batched(op_name, batched_ins, split.A, split.A_norm, param=p_val)
            out_b = torch.nan_to_num(out_b, nan=0.0, posinf=0.0, neginf=0.0)
            for idx_item, (k, _) in enumerate(items):
                expr_tensor[k] = out_b[idx_item]

    return torch.stack([expr_tensor[k] for k in prog_out_keys], dim=0)  # (B, N_g, V)


# ==============================================================================
# GPU-Parallel Graph Hypersphere Subtraction & Scoring
# ==============================================================================
def hypersphere_score_batch_gpu(
    cand_tr: torch.Tensor,         # (B, N_tr_nodes) candidate outputs on train
    resid_tr: torch.Tensor,        # (N_tr_nodes,) current residual on train
    active_Q_tr: Optional[torch.Tensor],  # (N_tr_nodes, K) orthonormal active basis on train (incl. intercept)
    *,
    enable_hypersphere: bool = True,
    sphere_gamma: float = 1.6,
    delta_fwer: float = 0.05,
    n_total_trials: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPU scoring of `B` candidate subroutines with **Exact Graph Hypersphere Subtraction**.

    Projects every candidate `b = 1..B` orthogonally to the active basis `active_Q_tr`,
    computes its exact unit-norm projection `c_b = <u_b, resid_tr>`, and strips the finite-N
    sampling-noise + parallel-trial multiplicity hypersphere shell:

        tau_graph = sphere_gamma * sigma_resid * sqrt(1 + 2 * ln(max(B_tot, 1) / delta_fwer))

    Any candidate with `|c_b| <= tau_graph` collapses to **exact 0.0**!
    Returns `(clean_energy_gain, raw_corr, shrink_factor)` each of shape `(B,)` on GPU.
    """
    B, N = cand_tr.shape
    if B == 0:
        z = torch.zeros(0, dtype=torch.float32, device=cand_tr.device)
        return z, z, z

    # Orthogonalize all B candidates against current active basis Q in ONE batched GPU matmul!
    if active_Q_tr is not None and active_Q_tr.shape[1] > 0:
        # cand_tr: (B, N), active_Q_tr: (N, K) -> proj: (B, K)
        proj = cand_tr @ active_Q_tr
        V_perp = cand_tr - proj @ active_Q_tr.T
    else:
        V_perp = cand_tr - cand_tr.mean(dim=1, keepdim=True)

    norms = torch.linalg.norm(V_perp, dim=1)  # (B,)
    valid = norms > 1e-6
    U = V_perp / norms.clamp(min=1e-6).unsqueeze(1)  # (B, N) unit-norm columns

    r_c = resid_tr - resid_tr.mean()
    r_norm = torch.linalg.norm(r_c).clamp(min=1e-6)
    sigma_r = r_norm / math.sqrt(max(N - 1, 1))

    # Exact projection amplitudes c_b = <u_b, r_c> (under pure noise, c_b ~ N(0, sigma_r^2)!)
    c_raw = U @ r_c  # (B,)
    c_abs = torch.abs(c_raw) * valid.to(c_raw.dtype)
    raw_corr = c_abs / r_norm

    if enable_hypersphere:
        b_tot = max(int(n_total_trials if n_total_trials is not None else B), 1)
        tau_graph = float(sphere_gamma) * float(sigma_r.item()) * math.sqrt(1.0 + 2.0 * math.log(b_tot / max(delta_fwer, 1e-6)))
        shrink = torch.clamp(1.0 - tau_graph / c_abs.clamp(min=1e-8), min=0.0) * valid.to(c_raw.dtype)
    else:
        shrink = valid.to(c_raw.dtype)

    c_clean = shrink * c_abs
    clean_energy_gain = c_clean * c_clean  # squared cleaned projection energy (0.0 inside hypersphere!)
    return clean_energy_gain, raw_corr, shrink


def benchmark_gpu_vs_cpu_throughput(
    programs: Sequence[GraphProgram],
    A_np: np.ndarray,
    X_np: np.ndarray,
    y_np: np.ndarray,
    lib: LanguageLibrary,
) -> Dict[str, Any]:
    """Measure exact wall-clock throughput (candidate subroutines/sec) on CPU vs CUDA."""
    out: Dict[str, Any] = {"n_programs": len(programs), "cuda_available": bool(torch.cuda.is_available())}
    for dev_name in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        dev = torch.device(dev_name)
        sp = GraphDatasetSplit.from_numpy(A_np, X_np, y_np, dev)
        # Warmup once
        _ = eval_programs_batched_gpu(programs[: min(16, len(programs))], sp, lib)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_t = eval_programs_batched_gpu(programs, sp, lib)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        out[f"{dev_name}_seconds"] = round(dt, 4)
        out[f"{dev_name}_progs_per_sec"] = round(len(programs) / dt, 1)
        out[f"{dev_name}_shape"] = list(out_t.shape)
    if "cuda_seconds" in out and "cpu_seconds" in out:
        out["gpu_speedup"] = round(out["cpu_seconds"] / max(out["cuda_seconds"], 1e-6), 2)
    return out


def fit_leashed_step_programs_gpu(
    programs: Sequence[GraphProgram],
    sp_tr: GraphDatasetSplit,
    resid_tr: torch.Tensor,
    active_Q_tr: Optional[torch.Tensor],
    lib: LanguageLibrary,
    *,
    sqrt_w_t: Optional[torch.Tensor] = None,
    op_cache: Optional[Dict[str, torch.Tensor]] = None,
    enable_hypersphere: bool = True,
    sphere_gamma: float = 1.6,
    delta_fwer: float = 0.05,
    base_trials: int = 256,
    coarse_grid: Sequence[float] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
    max_return: int = 8,
) -> List[GraphProgram]:
    """GPU-parallel inner-leash continuous threshold optimization for `STEP`-containing primitives (Wall 3).

    For every candidate program `p` whose Level-0 expansion contains a `STEP` gate (including
    recursively promoted macros like `P1_MASKED_PROP` and `P2_REACH2`!):
      1. Evaluates all `len(programs) * len(coarse_grid)` leashed threshold copies in ONE batched
         GPU call `eval_programs_batched_gpu` (reusing shared pre-STEP subexpressions!).
      2. Scores all copies with FWER-adjusted `hypersphere_score_batch_gpu` paying the full grid
         multiplicity (`n_total_trials = (base_trials + n_grid_evals) * 2`).
      3. For any program whose non-default threshold `th* != 0.5` clears the hypersphere and beats
         `th = 0.5` by at least +10% clean energy gain, performs a batched local refinement pass
         `th* + {-0.25, -0.10, 0.0, +0.10, +0.25}` on GPU and returns the winning leashed
         `GraphProgram` (which subsequently pays explicit continuous-parameter MDL bits on `val_confirm`).
    """
    from graph_lang import with_leashed_param

    step_progs = [p for p in programs if lib.program_has_step(p)][:64]
    if not step_progs:
        return []

    grid_list = [float(t) for t in coarse_grid]
    G = len(grid_list)
    leashed_batch: List[GraphProgram] = []
    for p in step_progs:
        for th in grid_list:
            leashed_batch.append(with_leashed_param(p, th))

    cand_mat = eval_programs_batched_gpu(leashed_batch, sp_tr, lib, op_cache=op_cache).reshape(len(leashed_batch), -1)
    if sqrt_w_t is not None:
        cand_mat = cand_mat * sqrt_w_t[None, :]

    # Strict FWER adjustment for continuous threshold grid multiplicity (protects U5 null!)
    n_trials_eff = max(base_trials, 1) + len(leashed_batch) * 2
    clean_gain, _, _ = hypersphere_score_batch_gpu(
        cand_mat,
        resid_tr,
        active_Q_tr,
        enable_hypersphere=enable_hypersphere,
        sphere_gamma=sphere_gamma,
        delta_fwer=delta_fwer,
        n_total_trials=n_trials_eff,
    )
    gains_np = clean_gain.detach().cpu().numpy().reshape(len(step_progs), G)

    # Identify index of default 0.5 threshold in coarse_grid
    idx_def = min(range(G), key=lambda i: abs(grid_list[i] - 0.5))
    promising: List[Tuple[float, GraphProgram, float]] = []
    for i_p, p in enumerate(step_progs):
        g_row = gains_np[i_p]
        best_g_idx = int(np.argmax(g_row))
        best_g = float(g_row[best_g_idx])
        def_g = float(g_row[idx_def])
        best_th = grid_list[best_g_idx]
        if best_g > 1e-8 and abs(best_th - 0.5) >= 0.25 and best_g > 1.10 * max(def_g, 0.0):
            promising.append((best_g, p, best_th))

    if not promising:
        return []

    promising.sort(key=lambda t: t[0], reverse=True)
    promising = promising[:max_return]

    # Batched local refinement pass around each promising coarse optimum
    fine_offsets = (-0.25, -0.10, 0.0, 0.10, 0.25)
    fine_batch: List[GraphProgram] = []
    fine_meta: List[Tuple[int, float]] = []
    for idx_pr, (_, p, th0) in enumerate(promising):
        for off in fine_offsets:
            th_f = round(th0 + off, 3)
            fine_batch.append(with_leashed_param(p, th_f))
            fine_meta.append((idx_pr, th_f))

    fine_mat = eval_programs_batched_gpu(fine_batch, sp_tr, lib, op_cache=op_cache).reshape(len(fine_batch), -1)
    if sqrt_w_t is not None:
        fine_mat = fine_mat * sqrt_w_t[None, :]
    fine_gain, _, _ = hypersphere_score_batch_gpu(
        fine_mat,
        resid_tr,
        active_Q_tr,
        enable_hypersphere=enable_hypersphere,
        sphere_gamma=sphere_gamma,
        delta_fwer=delta_fwer,
        n_total_trials=n_trials_eff + len(fine_batch) * 2,
    )
    fg_np = fine_gain.detach().cpu().numpy()

    best_per_prog: Dict[int, Tuple[float, GraphProgram]] = {}
    for idx_f, (idx_pr, _) in enumerate(fine_meta):
        g_val = float(fg_np[idx_f])
        if g_val > 1e-8:
            prev = best_per_prog.get(idx_pr)
            if prev is None or g_val > prev[0]:
                best_per_prog[idx_pr] = (g_val, fine_batch[idx_f])

    ranked = sorted(best_per_prog.values(), key=lambda t: t[0], reverse=True)
    return [p for _, p in ranked[:max_return]]

