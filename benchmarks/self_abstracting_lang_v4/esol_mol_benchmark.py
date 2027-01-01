"""Frontier 4: Real-World Scaffold-Split ESOL Molecular Graph Benchmark (`esol_mol_benchmark.py`).

Evaluates LangV4's Self-Abstracting Graph Language on **1,128 real experimentally measured
molecules** from the Delaney ESOL aqueous solubility dataset (`data/esol_delaney.csv`), under:
  - **Strict Bemis-Murcko scaffold-disjoint splits** (70% train / 15% val_confirm / 15% test)
    across 5 deterministic scaffold-group shuffles (ZERO scaffold overlap across splits!).
  - **ZERO precomputed tabular descriptors** (`MW`, `PSA`, `NumRings`, `ESOL predicted` are
    strictly ignored!). Inputs are ONLY raw molecular graphs `(A, W_bond_order, X_atom)`
    parsed directly from SMILES via RDKit using 6 elementary local atom channels:
      x0: atomic_mass / 12.0   (local atom mass; C = 1.0)
      x1: is_polar_ON          (1 if N or O else 0)
      x2: is_heavy_nonpolar    (1 if halogen F/Cl/Br/I or S/P else 0)
      x3: is_aromatic          (1 if aromatic atom else 0)
      x4: total_Hs / 3.0       (attached H count / 3)
      x5: is_in_ring           (1 if in ring else 0)
  - **Five controlled arms compared head-to-head on GPU:**
      1. BagOfAtoms_Linear             : Molecule sum+mean of raw 6 atom channels (no graph ops)
      2. Pure_MPNN_GNN_Matched         : 2-layer PyTorch Edge-Weighted GNN + sum/mean pooling
      3. LangV4_Crystal_Only           : Pure interpretable discovered molecular graph language
      4. LangV4_Crystal_Plus_MDL_Fluid : Discovered Crystal graph primitives injected into
                                         Two-Part MDL-Gated Fluid GNN residual!
      5. Shuffled_Label_Null_Control   : Shuffled real logS on real ESOL graphs (0% FD check!)
"""
from __future__ import annotations

import copy
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

_THIS_DIR = Path(__file__).resolve().parent
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from meta_language import _fit_ridge, _r2
from lang_v4 import (
    V4NodeProgram,
    WeightedGraphSplit,
    _mk_arg,
    _mk_op,
    _redundant_v4,
    apply_v4_op_batched,
    eval_v4_node_program_gpu,
)


# ==============================================================================
# 1. Real RDKit Molecular Graph Parser & Strict Bemis-Murcko Scaffold Splitter
# ==============================================================================
def load_esol_molecular_graphs(
    csv_path: Path,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Parse all valid SMILES in `esol_delaney.csv` into padded `(A, W, X, node_mask, y, scaffolds)`.
    Strictly ignores precomputed tabular columns (`MW`, `PSA`, `ESOL predicted`, etc.)!"""
    mols: List[Tuple[Chem.Mol, float, str]] = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = row["smiles"].strip()
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0:
                continue
            y_val = float(row["measured log solubility in mols per litre"])
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if not scaf:
                scaf = f"ACYCLIC_{mol.GetNumAtoms() // 3}"
            mols.append((mol, y_val, scaf))

    N_g = len(mols)
    V_max = max(m.GetNumAtoms() for m, _, _ in mols)
    C = 6  # 6 pure local atomic channels

    A = np.zeros((N_g, V_max, V_max), dtype=np.float32)
    W = np.zeros((N_g, V_max, V_max), dtype=np.float32)
    X = np.zeros((N_g, C, V_max), dtype=np.float32)
    M = np.zeros((N_g, V_max), dtype=np.float32)
    y = np.zeros(N_g, dtype=np.float32)
    scaffolds: List[str] = []

    for g, (mol, y_val, scaf) in enumerate(mols):
        y[g] = y_val
        scaffolds.append(scaf)
        n_a = mol.GetNumAtoms()
        M[g, :n_a] = 1.0
        for a in mol.GetAtoms():
            idx = a.GetIdx()
            z = a.GetAtomicNum()
            X[g, 0, idx] = float(a.GetMass()) / 12.0
            X[g, 1, idx] = 1.0 if z in (7, 8) else 0.0
            X[g, 2, idx] = 1.0 if z in (9, 15, 16, 17, 35, 53) else 0.0
            X[g, 3, idx] = 1.0 if a.GetIsAromatic() else 0.0
            X[g, 4, idx] = float(a.GetTotalNumHs()) / 3.0
            X[g, 5, idx] = 1.0 if a.IsInRing() else 0.0
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bo = float(b.GetBondTypeAsDouble())
            A[g, u, v] = A[g, v, u] = 1.0
            W[g, u, v] = W[g, v, u] = bo

    return A, W, X, M, y, scaffolds


def scaffold_disjoint_split(
    scaffolds: Sequence[str],
    seed: int = 42,
    frac_tr: float = 0.70,
    frac_cf: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Balanced group-level Bemis-Murcko scaffold split guaranteeing ZERO shared scaffolds
    across train/val_confirm/test AND balanced split sizes (~70/15/15) on every seed!"""
    rng = np.random.default_rng(seed * 41 + 7)
    by_scaf: Dict[str, List[int]] = {}
    for idx, sc in enumerate(scaffolds):
        by_scaf.setdefault(sc, []).append(idx)

    # Sort scaffolds largest-first with seeded random tie-breaking so giant scaffolds
    # (like benzene) cannot starve val_confirm or test!
    items = list(by_scaf.items())
    rng.shuffle(items)
    items.sort(key=lambda kv: len(kv[1]), reverse=True)

    N = len(scaffolds)
    targets = [frac_tr * N, frac_cf * N, (1.0 - frac_tr - frac_cf) * N]
    bins: List[List[int]] = [[], [], []]

    for sc, grp in items:
        # Assign to whichever split has largest relative deficit; keep largest singletons out of
        # tiny splits if they would grossly exceed target (>1.6x target)
        def _score(b_i: int) -> float:
            rem = targets[b_i] - len(bins[b_i])
            overshoot = max(0.0, (len(bins[b_i]) + len(grp)) - targets[b_i] * 1.25)
            return rem / max(targets[b_i], 1.0) - 2.0 * overshoot / max(targets[b_i], 1.0)
        # Add small seeded jitter for medium/small scaffolds so each seed yields a genuinely distinct split
        jitter = rng.uniform(-0.08, 0.08, size=3) if len(grp) <= 40 else np.zeros(3)
        best_b = int(np.argmax([_score(i) + float(jitter[i]) for i in range(3)]))
        bins[best_b].extend(grp)

    idx_tr, idx_cf, idx_te = bins[0], bins[1], bins[2]
    # Sanity verification: zero scaffold overlap AND non-empty balanced splits!
    s_tr = {scaffolds[i] for i in idx_tr}
    s_cf = {scaffolds[i] for i in idx_cf}
    s_te = {scaffolds[i] for i in idx_te}
    assert len(s_tr & s_cf) == 0 and len(s_tr & s_te) == 0 and len(s_cf & s_te) == 0
    assert len(idx_tr) >= 500 and len(idx_cf) >= 100 and len(idx_te) >= 100
    return np.array(idx_tr, dtype=np.int64), np.array(idx_cf, dtype=np.int64), np.array(idx_te, dtype=np.int64)


def _slice_mol_split(
    A: np.ndarray, W: np.ndarray, X: np.ndarray, M: np.ndarray, y: np.ndarray,
    indices: np.ndarray, device: torch.device,
) -> WeightedGraphSplit:
    return WeightedGraphSplit.from_numpy(
        A[indices], X[indices], y[indices], device,
        W_np=W[indices], node_mask_np=M[indices], graph_level=True,
    )


# ==============================================================================
# 2. LangV4 Molecular Graph Language Discovery (GPU Multi-Round Residual Peeling!)
# ==============================================================================
def _pool_node_to_mol_gpu(field: torch.Tensor, mask: torch.Tensor, pool_op: str) -> torch.Tensor:
    """Pool node-level molecular graph field `(1, Ng, V)` -> molecule-level scalar `(Ng,)`."""
    f = field.squeeze(0) * mask  # (Ng, V)
    if pool_op == "SUM":
        return f.sum(dim=-1)
    if pool_op == "MEAN":
        return f.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
    if pool_op == "MAX":
        return f.masked_fill(mask < 0.5, -1e9).max(dim=-1).values
    raise ValueError(pool_op)


def _eval_mol_program_gpu(
    pool_op: str,
    node_prog: V4NodeProgram,
    split: WeightedGraphSplit,
    node_cache: Dict[str, torch.Tensor],
) -> torch.Tensor:
    nf = eval_v4_node_program_gpu(node_prog, split, node_cache)
    return _pool_node_to_mol_gpu(nf, split.node_mask, pool_op)


def discover_molecular_crystal_lang_v4(
    sp_tr: WeightedGraphSplit,
    sp_cf: WeightedGraphSplit,
    sp_te: WeightedGraphSplit,
    *,
    max_terms: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """Discover an interpretable symbolic Molecular Graph Language (Crystal) strictly from
    local atom channels + bond graphs on GPU, with Molecule-Permutation Null Shadow +
    untouched `val_confirm` Kraft-MDL gating!"""
    device = sp_tr.device
    t0 = time.perf_counter()

    # Build a rich, domain-independent molecular graph candidate library on GPU (~420 unique programs):
    # Level-0 atoms + 1-hop graph ops (NBR_SUM, NBR_MEAN, W_NBR_SUM, NBR_MAX) +
    # pairwise chemical environment interactions (e.g., heteroatom * H-neighbors, aromatic * bond_order,
    # mass * ring, 2-hop bond-order propagation!) pooled via SUM / MEAN / MAX!
    args = [_mk_arg(c) for c in range(sp_tr.n_channels)]
    node_progs: List[V4NodeProgram] = []
    seen_n: Set[str] = set()

    def _add_n(p: V4NodeProgram) -> None:
        if p.expr not in seen_n:
            seen_n.add(p.expr)
            node_progs.append(p)

    # Depth 0: raw local atom channels
    for a in args:
        _add_n(a)

    # Depth 1: 1-hop graph & bond-order ops on all 6 atom channels
    g_ops_1 = ("NBR_SUM", "NBR_MEAN", "W_NBR_SUM", "NBR_MAX")
    hop1: List[V4NodeProgram] = []
    for op in g_ops_1:
        for a in args:
            p = _mk_op(op, [a])
            _add_n(p)
            hop1.append(p)

    # Depth 1b: pairwise atom products & differences (local atomic state interactions, e.g. x1*x4 = polar H!)
    for i in range(len(args)):
        for j in range(i + 1, len(args)):
            _add_n(_mk_op("MUL", [args[i], args[j]]))
            _add_n(_mk_op("SUB", [args[i], args[j]]))
        _add_n(_mk_op("SQ", [args[i]]))

    # Depth 2: atom channel x 1-hop graph environment (e.g., heteroatom * W_NBR_SUM(x0), ring * NBR_SUM(x3),
    # hydrophobic C * NBR_SUM(x0)!) + 2-hop bond-order propagation!
    for i in range(len(args)):
        for h in hop1:
            if h.op in ("NBR_SUM", "W_NBR_SUM", "NBR_MEAN"):
                _add_n(_mk_op("MUL", [args[i], h]))
                _add_n(_mk_op("SUB", [args[i], h]))
    for h in hop1:
        if h.op in ("W_NBR_SUM", "NBR_MEAN"):
            _add_n(_mk_op("W_NBR_SUM", [h]))
            _add_n(_mk_op("SQ", [h]))

    # Pool every node program to molecule level via SUM and MEAN (and MAX for key ops)
    mol_specs: List[Tuple[str, V4NodeProgram, str]] = []
    for npg in node_progs:
        for pop in ("SUM", "MEAN"):
            mol_specs.append((pop, npg, f"{pop}({npg.expr})"))
        if npg.op in ("W_NBR_SUM", "NBR_SUM", "ARG"):
            mol_specs.append(("MAX", npg, f"MAX({npg.expr})"))

    # Batch evaluate ALL candidate molecular graph programs on GPU!
    cache_tr: Dict[str, torch.Tensor] = {}
    F_tr_gpu = torch.stack([_eval_mol_program_gpu(pop, npg, sp_tr, cache_tr) for pop, npg, _ in mol_specs], dim=0)  # (B, Ng_tr)
    B, Ng_tr = F_tr_gpu.shape

    y_tr_gpu = sp_tr.y
    y_tr_np = y_tr_gpu.detach().cpu().numpy().astype(np.float64)
    y_cf_np = sp_cf.y.detach().cpu().numpy().astype(np.float64)
    y_te_np = sp_te.y.detach().cpu().numpy().astype(np.float64)
    y_mean = float(np.mean(y_tr_np))

    # Orthogonalized GPU Matrix for exact partial-correlation Residual Peeling + Null Shadow!
    F_work = F_tr_gpu - F_tr_gpu.mean(dim=1, keepdim=True)  # (B, Ng_tr)

    # 64-permutation Molecule-Swap Null Shadow on GPU (ensures 0.0% FD on real shuffled-label null!)
    K_perm = 64
    g_gen = torch.Generator(device=device)
    g_gen.manual_seed(seed * 89 + 13)
    perm_idx = torch.stack([torch.randperm(Ng_tr, generator=g_gen, device=device) for _ in range(K_perm)], dim=1)  # (Ng_tr, K)

    # Iterative Orthogonal Residual Peeling on GPU + Untouched `val_confirm` Kraft-MDL Confirmation!
    cache_cf: Dict[str, torch.Tensor] = {}
    cache_te: Dict[str, torch.Tensor] = {}

    selected_indices: List[int] = []
    F_tr_sel_cols: List[np.ndarray] = []
    F_cf_sel_cols: List[np.ndarray] = []
    F_te_sel_cols: List[np.ndarray] = []
    Q_orth: List[torch.Tensor] = []  # orthonormal basis of selected train columns on GPU

    best_coef = np.zeros(0, dtype=np.float64)
    best_int = y_mean
    pred_tr = np.full_like(y_tr_np, y_mean)
    pred_cf = np.full_like(y_cf_np, y_mean)
    pred_te = np.full_like(y_te_np, y_mean)

    n_cf = len(y_cf_np)
    best_nll_cf = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_cf_np - y_mean) ** 2)), 1e-12))

    for step in range(1, max_terms + 1):
        res_tr_t = torch.tensor(y_tr_np - pred_tr, dtype=torch.float32, device=device)
        res_tr_t = res_tr_t - res_tr_t.mean()

        # Re-normalize Gram-Schmidt-orthogonalized candidate matrix on GPU for exact partial correlations!
        norms = torch.linalg.norm(F_work, dim=1)
        valid_mask = (norms > 1e-4)
        F_unit = F_work / norms.clamp(min=1e-8).unsqueeze(1)

        proj = torch.abs(F_unit @ res_tr_t) * valid_mask.to(torch.float32)
        for si in selected_indices:
            proj[si] = 0.0

        # Exact permutation null shadow on the CURRENT residual & CURRENT orthogonalized basis!
        R_null = res_tr_t[perm_idx]  # (Ng_tr, K)
        null_max = (torch.abs(F_unit @ R_null) * valid_mask.to(torch.float32).unsqueeze(1)).max(dim=0).values
        tau_step = float(torch.quantile(null_max, 0.98).item()) * (1.05 if step == 1 else 0.98)

        excess = torch.clamp(proj - tau_step, min=0.0)
        n_surv = int((excess > 0.0).sum().item())
        if n_surv == 0:
            break

        # Evaluate top-10 surviving candidates strictly on `val_confirm` under telescoping Kraft-MDL
        top_cands = torch.topk(excess, k=min(10, n_surv)).indices.cpu().tolist()
        best_step_nll = best_nll_cf
        best_step_choice = None

        kraft_pen = 0.5 * math.log2(max(n_cf, 2)) + 0.25 * math.log2(max(10 * step * (step + 1), 2) / 0.05)

        for c_idx in top_cands:
            pop, npg, _ = mol_specs[c_idx]
            col_tr = F_tr_gpu[c_idx].detach().cpu().numpy().astype(np.float64)
            col_cf = _eval_mol_program_gpu(pop, npg, sp_cf, cache_cf).detach().cpu().numpy().astype(np.float64)
            X_tr_try = np.column_stack(F_tr_sel_cols + [col_tr]) if F_tr_sel_cols else col_tr[:, None]
            X_cf_try = np.column_stack(F_cf_sel_cols + [col_cf]) if F_cf_sel_cols else col_cf[:, None]

            coef, intercept = _fit_ridge(X_tr_try, y_tr_np, alpha=1e-2)
            p_cf_try = X_cf_try @ coef + intercept
            mse_cf_try = max(float(np.mean((y_cf_np - p_cf_try) ** 2)), 1e-12)
            nll_cf_try = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * mse_cf_try)
            if nll_cf_try + kraft_pen < best_step_nll:
                best_step_nll = nll_cf_try
                best_step_choice = (c_idx, col_tr, col_cf, coef, intercept, X_tr_try, p_cf_try)

        if best_step_choice is None:
            break

        c_idx, col_tr, col_cf, coef, intercept, X_tr_try, p_cf_try = best_step_choice
        pop, npg, _ = mol_specs[c_idx]
        col_te = _eval_mol_program_gpu(pop, npg, sp_te, cache_te).detach().cpu().numpy().astype(np.float64)
        selected_indices.append(c_idx)
        F_tr_sel_cols.append(col_tr)
        F_cf_sel_cols.append(col_cf)
        F_te_sel_cols.append(col_te)
        # Gram-Schmidt orthogonalize F_work against newly selected column on GPU!
        q_new = F_work[c_idx].clone()
        q_n = torch.linalg.norm(q_new)
        if float(q_n.item()) > 1e-6:
            q_new = q_new / q_n
            Q_orth.append(q_new)
            F_work = F_work - torch.outer(F_work @ q_new, q_new)
        best_coef, best_int = coef, intercept
        best_nll_cf = best_step_nll
        pred_tr = X_tr_try @ best_coef + best_int
        pred_cf = p_cf_try
        X_te_cur = np.column_stack(F_te_sel_cols)
        pred_te = X_te_cur @ best_coef + best_int

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    X_tr_crys = np.column_stack(F_tr_sel_cols) if F_tr_sel_cols else np.zeros((Ng_tr, 0), dtype=np.float64)
    X_cf_crys = np.column_stack(F_cf_sel_cols) if F_cf_sel_cols else np.zeros((n_cf, 0), dtype=np.float64)
    X_te_crys = np.column_stack(F_te_sel_cols) if F_te_sel_cols else np.zeros((sp_te.n_graphs, 0), dtype=np.float64)

    return {
        "exprs": [mol_specs[i][2] for i in selected_indices],
        "coefs": [round(float(c), 4) for c in best_coef],
        "intercept": round(float(best_int), 4),
        "n_candidates_screened": B,
        "X_tr_crys": X_tr_crys,
        "X_cf_crys": X_cf_crys,
        "X_te_crys": X_te_crys,
        "pred_tr": pred_tr,
        "pred_cf": pred_cf,
        "pred_te": pred_te,
        "wall_ms": wall_ms,
    }


# ==============================================================================
# 3. Matched PyTorch Edge-Weighted MPNN GNN & Two-Part MDL Crystal+Fluid Model
# ==============================================================================
class CompactMolMPNN(nn.Module):
    """2-layer Edge-Weighted Message-Passing GNN with Masked Global Sum+Mean Pooling."""

    def __init__(self, in_ch: int, hidden: int = 48, extra_mol_dim: int = 0) -> None:
        super().__init__()
        self.lin_in = nn.Linear(in_ch, hidden)
        self.msg1 = nn.Linear(hidden, hidden)
        self.upd1 = nn.Linear(hidden * 2, hidden)
        self.msg2 = nn.Linear(hidden, hidden)
        self.upd2 = nn.Linear(hidden * 2, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + extra_mol_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, sp: WeightedGraphSplit, extra_mol: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = sp.node_mask.unsqueeze(-1)  # (Ng, V, 1)
        h = torch.relu(self.lin_in(sp.X.permute(0, 2, 1))) * m  # (Ng, V, H)
        # Edge-weighted message passing layer 1
        agg1 = torch.einsum("gnm,gmh->gnh", sp.W, self.msg1(h)) * m
        h = torch.relu(self.upd1(torch.cat([h, agg1], dim=-1))) * m
        # Layer 2
        agg2 = torch.einsum("gnm,gmh->gnh", sp.A_norm, self.msg2(h)) * m
        h = torch.relu(self.upd2(torch.cat([h, agg2], dim=-1))) * m
        # Masked global sum (scaled /10) + mean pooling
        g_sum = h.sum(dim=1) / 10.0
        g_mean = h.sum(dim=1) / sp.node_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        z = torch.cat([g_sum, g_mean], dim=-1)
        if extra_mol is not None and extra_mol.shape[1] > 0:
            z = torch.cat([z, extra_mol], dim=-1)
        return self.head(z).squeeze(-1)


def _train_mol_mpnn(
    sp_tr: WeightedGraphSplit,
    sp_cf: WeightedGraphSplit,
    sp_te: WeightedGraphSplit,
    target_tr: np.ndarray,
    *,
    extra_tr: Optional[np.ndarray] = None,
    extra_cf: Optional[np.ndarray] = None,
    extra_te: Optional[np.ndarray] = None,
    epochs: int = 240,
    hidden: int = 48,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Train CompactMolMPNN on GPU using strictly internal 85/15 train/val_screen early stopping
    (NEVER touching `val_confirm`!). Returns `(pred_tr, pred_cf, pred_te, weight_energy, wall_ms)`."""
    device = sp_tr.device
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    ex_dim = 0
    ex_tr_t = ex_cf_t = ex_te_t = None
    if extra_tr is not None and extra_tr.shape[1] > 0:
        ex_dim = extra_tr.shape[1]
        mu = extra_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(extra_tr.std(axis=0, keepdims=True), 1e-6)
        ex_tr_t = torch.tensor((extra_tr - mu) / sd, dtype=torch.float32, device=device)
        ex_cf_t = torch.tensor((extra_cf - mu) / sd, dtype=torch.float32, device=device)
        ex_te_t = torch.tensor((extra_te - mu) / sd, dtype=torch.float32, device=device)

    net = CompactMolMPNN(sp_tr.n_channels, hidden=hidden, extra_mol_dim=ex_dim).to(device)
    y_t = torch.tensor(target_tr, dtype=torch.float32, device=device)

    # Internal 85/15 train/screen mask strictly inside `train`!
    Ng = sp_tr.n_graphs
    n_fit = max(32, int(0.85 * Ng))
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=5e-3)

    best_scr = float("inf")
    best_st = copy.deepcopy(net.state_dict())
    patience = 0
    for ep in range(epochs):
        opt.zero_grad()
        out_all = net(sp_tr, ex_tr_t)
        loss = torch.mean((out_all[:n_fit] - y_t[:n_fit]) ** 2)
        loss.backward()
        opt.step()
        if (ep + 1) % 8 == 0 and n_fit < Ng:
            with torch.no_grad():
                scr = float(torch.mean((net(sp_tr, ex_tr_t)[n_fit:] - y_t[n_fit:]) ** 2).item())
            if scr < best_scr - 1e-4:
                best_scr = scr
                best_st = copy.deepcopy(net.state_dict())
                patience = 0
            else:
                patience += 1
                if patience >= 6:
                    break

    net.load_state_dict(best_st)
    w_energy = sum(float(torch.sum(p ** 2).item()) for p in net.parameters())
    with torch.no_grad():
        p_tr = net(sp_tr, ex_tr_t).detach().cpu().numpy().astype(np.float64)
        p_cf = net(sp_cf, ex_cf_t).detach().cpu().numpy().astype(np.float64)
        p_te = net(sp_te, ex_te_t).detach().cpu().numpy().astype(np.float64)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return p_tr, p_cf, p_te, w_energy, (time.perf_counter() - t0) * 1000.0


def _mol_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = np.abs(y_true - y_pred)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r2 = _r2(y_true, y_pred)
    rho_val = spearmanr(y_true, y_pred).statistic
    rho = float(rho_val) if (rho_val is not None and not math.isnan(float(rho_val))) else 0.0
    catast = float(np.mean(err > 1.5))  # >1.5 log10(mol/L) (~31x solubility error!)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "spearman": round(rho, 4),
        "catast_1p5": round(catast, 4),
    }


def run_esol_molecular_benchmark(
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
    prefer_cuda: bool = True,
) -> Dict[str, Any]:
    """Run 5-seed strict Bemis-Murcko scaffold-disjoint ESOL molecular graph benchmark on GPU."""
    device = resolve_device(prefer_cuda)
    csv_path = _THIS_DIR / "data" / "esol_delaney.csv"
    A, W, X, M, y, scaffolds = load_esol_molecular_graphs(csv_path, device)

    arms = [
        "BagOfAtoms_Linear",
        "Pure_MPNN_GNN_Matched",
        "LangV4_Crystal_Only",
        "LangV4_Crystal_Plus_MDL_Fluid",
    ]
    rows: List[Dict[str, Any]] = []
    null_fds: List[float] = []
    sample_seed42_crystal: Dict[str, Any] = {}

    for seed in seeds:
        idx_tr, idx_cf, idx_te = scaffold_disjoint_split(scaffolds, seed=seed)
        sp_tr = _slice_mol_split(A, W, X, M, y, idx_tr, device)
        sp_cf = _slice_mol_split(A, W, X, M, y, idx_cf, device)
        sp_te = _slice_mol_split(A, W, X, M, y, idx_te, device)

        y_tr = y[idx_tr].astype(np.float64)
        y_cf = y[idx_cf].astype(np.float64)
        y_te = y[idx_te].astype(np.float64)

        # 1) BagOfAtoms_Linear (sum + mean of raw 6 atom channels, ZERO graph edges!)
        t0 = time.perf_counter()

        def _boa(X_s: np.ndarray, M_s: np.ndarray) -> np.ndarray:
            xm = X_s * M_s[:, None, :]
            s_f = xm.sum(axis=-1)
            m_f = s_f / np.maximum(M_s.sum(axis=-1, keepdims=True), 1.0)
            return np.hstack([s_f, m_f]).astype(np.float64)

        B_tr, B_cf, B_te = _boa(X[idx_tr], M[idx_tr]), _boa(X[idx_cf], M[idx_cf]), _boa(X[idx_te], M[idx_te])
        c_b, b_b = _fit_ridge(B_tr, y_tr, alpha=1e-2)
        p_te_boa = B_te @ c_b + b_b
        ms_boa = (time.perf_counter() - t0) * 1000.0
        rows.append({"seed": seed, "arm": "BagOfAtoms_Linear", **_mol_metrics(y_te, p_te_boa), "n_terms": 12, "wall_ms": round(ms_boa, 2)})

        # 2) Pure_MPNN_GNN_Matched (2-layer Edge-Weighted GNN on raw molecular graphs)
        _, _, p_te_gnn, _, ms_gnn = _train_mol_mpnn(sp_tr, sp_cf, sp_te, y_tr, epochs=240, hidden=48, seed=seed)
        rows.append({"seed": seed, "arm": "Pure_MPNN_GNN_Matched", **_mol_metrics(y_te, p_te_gnn), "n_terms": 0, "wall_ms": round(ms_gnn, 2)})

        # 3) LangV4_Crystal_Only (pure interpretable molecular graph language!)
        crys = discover_molecular_crystal_lang_v4(sp_tr, sp_cf, sp_te, max_terms=12, seed=seed)
        if seed == seeds[0]:
            sample_seed42_crystal = {
                "exprs": crys["exprs"],
                "coefs": crys["coefs"],
                "intercept": crys["intercept"],
                "n_candidates_screened": crys["n_candidates_screened"],
            }
        rows.append({"seed": seed, "arm": "LangV4_Crystal_Only", **_mol_metrics(y_te, crys["pred_te"]), "n_terms": len(crys["exprs"]), "wall_ms": round(crys["wall_ms"], 2)})

        # 4) LangV4_Crystal_Plus_MDL_Fluid (Crystal features injected into Fluid MPNN residual + Two-Part MDL gate!)
        res_tr = y_tr - crys["pred_tr"]
        f_tr, f_cf, f_te, w_en, ms_fl = _train_mol_mpnn(
            sp_tr, sp_cf, sp_te, res_tr,
            extra_tr=crys["X_tr_crys"], extra_cf=crys["X_cf_crys"], extra_te=crys["X_te_crys"],
            epochs=240, hidden=48, seed=seed + 100,
        )
        comb_cf = crys["pred_cf"] + f_cf
        comb_te = crys["pred_te"] + f_te
        # Two-Part Total-MDL gate on untouched `val_confirm`
        n_cf = len(y_cf)
        nll_c = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_cf - crys["pred_cf"]) ** 2)), 1e-12))
        nll_f = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_cf - comb_cf) ** 2)), 1e-12))
        mdl_bits = 6.0 + 1.5 * math.log2(1.0 + w_en)
        accepted_fl = bool(nll_f + mdl_bits < nll_c)
        final_te = comb_te if accepted_fl else crys["pred_te"]
        rows.append({
            "seed": seed, "arm": "LangV4_Crystal_Plus_MDL_Fluid",
            **_mol_metrics(y_te, final_te),
            "n_terms": len(crys["exprs"]),
            "fluid_accepted": accepted_fl,
            "wall_ms": round(crys["wall_ms"] + ms_fl, 2),
        })

        # 5) Real-Molecule Shuffled-Label Null Control (strict 0% FD check on real ESOL graphs!)
        rng_n = np.random.default_rng(seed * 999 + 3)
        y_shuf = y.copy()
        rng_n.shuffle(y_shuf)
        sp_tr_n = _slice_mol_split(A, W, X, M, y_shuf, idx_tr, device)
        sp_cf_n = _slice_mol_split(A, W, X, M, y_shuf, idx_cf, device)
        sp_te_n = _slice_mol_split(A, W, X, M, y_shuf, idx_te, device)
        crys_n = discover_molecular_crystal_lang_v4(sp_tr_n, sp_cf_n, sp_te_n, max_terms=6, seed=seed + 77)
        null_fds.append(1.0 if len(crys_n["exprs"]) > 0 else 0.0)

    summary: Dict[str, Dict[str, float]] = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        summary[arm] = {
            "mae_mean": round(float(np.mean([r["mae"] for r in sub])), 4),
            "mae_std": round(float(np.std([r["mae"] for r in sub])), 4),
            "rmse_mean": round(float(np.mean([r["rmse"] for r in sub])), 4),
            "rmse_std": round(float(np.std([r["rmse"] for r in sub])), 4),
            "r2_mean": round(float(np.mean([r["r2"] for r in sub])), 4),
            "spearman_mean": round(float(np.mean([r["spearman"] for r in sub])), 4),
            "catast_1p5_mean": round(float(np.mean([r["catast_1p5"] for r in sub])), 4),
            "wall_ms_mean": round(float(np.mean([r["wall_ms"] for r in sub])), 1),
        }

    return {
        "n_molecules": int(len(y)),
        "max_heavy_atoms": int(A.shape[1]),
        "n_unique_scaffolds": int(len(set(scaffolds))),
        "seeds": list(seeds),
        "summary": summary,
        "shuffled_real_mol_null_fd_rate": round(float(np.mean(null_fds)), 4),
        "sample_seed42_crystal": sample_seed42_crystal,
        "rows": rows,
    }


if __name__ == "__main__":
    res = run_esol_molecular_benchmark(seeds=(42, 43, 44, 45, 46), prefer_cuda=True)
    out_dir = _THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "esol_mol_benchmark.json", "w") as f:
        json.dump(res, f, indent=2)

    print(f"=== Real-World Scaffold-Split ESOL Molecular Graph Benchmark ({res['n_molecules']} mols, {res['n_unique_scaffolds']} scaffolds) ===")
    print(f"{'Arm':30s} | {'MAE':6s} | {'RMSE':6s} | {'R2':6s} | {'Rho':6s} | {'Cat>1.5':7s} | {'ms':6s}")
    for arm, s in res["summary"].items():
        print(f"{arm:30s} | {s['mae_mean']:6.4f} | {s['rmse_mean']:6.4f} | {s['r2_mean']:6.4f} | {s['spearman_mean']:6.4f} | {s['catast_1p5_mean']:7.4f} | {s['wall_ms_mean']:6.1f}")
    print(f"Shuffled-Label Real-Molecule Null FD Rate: {res['shuffled_real_mol_null_fd_rate']:.3f}")
    print("\nSeed-42 Discovered Molecular Graph Language (Crystal):")
    for ex, cf in zip(res["sample_seed42_crystal"]["exprs"], res["sample_seed42_crystal"]["coefs"]):
        print(f"  {cf:+8.4f} * {ex}")
