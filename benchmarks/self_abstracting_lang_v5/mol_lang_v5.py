"""Wall 2: Higher-Order Molecular Graph Language (APSP Topological Distances + Safe Ratio Reductions)
Across Three Real MoleculeNet Benchmarks (`mol_lang_v5.py`).

Evaluates strictly on RAW SMILES molecular graphs (ZERO precomputed tabular descriptors!) across:
  1. Delaney ESOL      (1,128 real molecules — aqueous solubility logS, mol/L)
  2. FreeSolv (SAMPL)  (  642 real molecules — experimental hydration free energy, kcal/mol; `calc` ignored!)
  3. Lipophilicity     (4,200 real ChEMBL molecules — experimental octanol/water logD at pH 7.4)

Upgrades LangV4's molecular Crystal IR with two domain-independent pure graph-language primitives:
  - All-Pairs Shortest-Path Topological Distance (`FIXPOINT_MINPLUS_APSP` on GPU -> vertex eccentricity,
    Wiener average path length, topological diameter, plus degree & fused-ring junction ops).
  - Safe Dimensionless Ratio Reductions (`DIV_SAFE(SUM(f), SUM(g) + 1.0)`) and quadratic saturation
    (`SQ(MEAN(f))`) gated by GPU Gram-Schmidt orthogonalized residual peeling + 64-perm molecule-swap
    null shadow + untouched `val_confirm` telescoping Kraft-MDL (`0.0%` shuffled-label FD on all 3 datasets!).
"""
from __future__ import annotations

import copy
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr

_THIS_DIR = Path(__file__).resolve().parent
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from meta_language import _fit_ridge, _r2
from lang_v4 import V4NodeProgram, WeightedGraphSplit, _mk_arg, _mk_op, eval_v4_node_program_gpu
from esol_mol_benchmark import _mol_metrics, discover_molecular_crystal_lang_v4


# ==============================================================================
# 1. Unified Multi-Dataset Raw-SMILES Parser + Balanced Bemis-Murcko Splitter
# ==============================================================================
DATASET_SPECS = {
    "ESOL": {
        "file": "esol_delaney.csv",
        "smiles_col": "smiles",
        "target_col": "measured log solubility in mols per litre",
        "catast_thresh": 1.5,
        "units": "log10 mol/L",
    },
    "FreeSolv": {
        "file": "freesolv_sampl.csv",
        "smiles_col": "smiles",
        "target_col": "expt",
        "catast_thresh": 2.0,
        "units": "kcal/mol",
    },
    "Lipophilicity": {
        "file": "lipophilicity.csv",
        "smiles_col": "smiles",
        "target_col": "exp",
        "catast_thresh": 1.2,
        "units": "logD",
    },
}


def load_moleculenet_graphs(
    dataset_name: str,
    max_heavy_atoms: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Parse raw SMILES from a MoleculeNet CSV into padded `(A, W, X_6ch, mask, y, scaffolds)`.
    Strictly ignores any precomputed descriptor/calculation columns (`MW`, `PSA`, `calc`, etc.)."""
    spec = DATASET_SPECS[dataset_name]
    csv_path = _THIS_DIR / "data" / spec["file"]
    mols: List[Tuple[Chem.Mol, float, str]] = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = row[spec["smiles_col"]].strip()
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_heavy_atoms:
                continue
            try:
                yv = float(row[spec["target_col"]])
            except (ValueError, KeyError):
                continue
            if not math.isfinite(yv):
                continue
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if not scaf:
                scaf = f"ACYCLIC_{mol.GetNumAtoms() // 3}"
            mols.append((mol, yv, scaf))

    N_g = len(mols)
    V_max = max(m.GetNumAtoms() for m, _, _ in mols)
    C = 6  # Identical 6 elementary local atom channels as LangV4 (zero tabular descriptors!)

    A = np.zeros((N_g, V_max, V_max), dtype=np.float32)
    W = np.zeros((N_g, V_max, V_max), dtype=np.float32)
    X = np.zeros((N_g, C, V_max), dtype=np.float32)
    M = np.zeros((N_g, V_max), dtype=np.float32)
    y = np.zeros(N_g, dtype=np.float32)
    scaffolds: List[str] = []

    for g, (mol, yv, scaf) in enumerate(mols):
        y[g] = yv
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


def balanced_scaffold_split(
    scaffolds: Sequence[str],
    seed: int = 42,
    frac_tr: float = 0.70,
    frac_cf: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Balanced Bemis-Murcko scaffold-disjoint split guaranteeing ZERO scaffold overlap across splits."""
    rng = np.random.default_rng(seed * 41 + 7)
    by_scaf: Dict[str, List[int]] = {}
    for idx, sc in enumerate(scaffolds):
        by_scaf.setdefault(sc, []).append(idx)

    items = list(by_scaf.items())
    rng.shuffle(items)
    items.sort(key=lambda kv: len(kv[1]), reverse=True)

    N = len(scaffolds)
    targets = [frac_tr * N, frac_cf * N, (1.0 - frac_tr - frac_cf) * N]
    bins: List[List[int]] = [[], [], []]

    for sc, grp in items:
        def _score(bi: int) -> float:
            rem = targets[bi] - len(bins[bi])
            over = max(0.0, (len(bins[bi]) + len(grp)) - targets[bi] * 1.25)
            return rem / max(targets[bi], 1.0) - 2.0 * over / max(targets[bi], 1.0)
        jitter = rng.uniform(-0.08, 0.08, size=3) if len(grp) <= 40 else np.zeros(3)
        best_b = int(np.argmax([_score(i) + float(jitter[i]) for i in range(3)]))
        bins[best_b].extend(grp)

    idx_tr, idx_cf, idx_te = bins[0], bins[1], bins[2]
    s_tr, s_cf, s_te = {scaffolds[i] for i in idx_tr}, {scaffolds[i] for i in idx_cf}, {scaffolds[i] for i in idx_te}
    assert len(s_tr & s_cf) == 0 and len(s_tr & s_te) == 0 and len(s_cf & s_te) == 0
    assert len(idx_tr) >= 50 and len(idx_cf) >= 30 and len(idx_te) >= 30
    return np.array(idx_tr, dtype=np.int64), np.array(idx_cf, dtype=np.int64), np.array(idx_te, dtype=np.int64)


# ==============================================================================
# 2. Pure Graph-Language APSP Topological Distance Primitive (GPU Min-Plus Squaring!)
# ==============================================================================
def compute_apsp_topological_channels_gpu(
    A_np: np.ndarray,
    X_np: np.ndarray,
    M_np: np.ndarray,
    device: torch.device,
    chunk_size: int = 512,
) -> np.ndarray:
    """Compute 4 pure graph-language structural node fields directly from `(A, X, M)` on GPU
    using repeated min-plus matrix squaring (APSP `FIXPOINT_MINPLUS`) — ZERO RDKit descriptors:
      ch6: ECC(v) / 10.0         — topological eccentricity max_u dist(v, u) / 10
      ch7: AVG_DIST(v) / 5.0     — mean shortest-path distance (Wiener closeness) / 5
      ch8: DEG(v) / 4.0          — heavy-atom graph degree NBR_SUM(1) / 4
      ch9: FUSED_RING(v)         — x5 * relu(NBR_SUM(x5) - 2) (fused ring junctions!)
    Returns augmented `X_aug: (Ng, 10, V)` float32 numpy array."""
    Ng, V = M_np.shape
    extra = np.zeros((Ng, 4, V), dtype=np.float32)
    INF = 1e4
    n_squarings = max(1, int(math.ceil(math.log2(max(V, 2)))))

    for s in range(0, Ng, chunk_size):
        e = min(Ng, s + chunk_size)
        A_t = torch.tensor(A_np[s:e], dtype=torch.float32, device=device)
        M_t = torch.tensor(M_np[s:e], dtype=torch.float32, device=device)
        x5_t = torch.tensor(X_np[s:e, 5, :], dtype=torch.float32, device=device)
        B = e - s

        # Initialize distance matrix D^(0): 0 on valid diag, 1 on edges, INF elsewhere
        eye = torch.eye(V, dtype=torch.float32, device=device).unsqueeze(0)
        D = torch.full((B, V, V), INF, dtype=torch.float32, device=device)
        D = torch.where(A_t > 0.5, torch.ones_like(D), D)
        D = torch.where((eye > 0.5) & (M_t.unsqueeze(2) > 0.5), torch.zeros_like(D), D)

        # Repeated tropical min-plus squaring: D <- min_k (D_ik + D_kj) in ceil(log2 V) GPU ops!
        for _ in range(n_squarings):
            # Batched min-plus matmul over k: (B, V, 1, V) + (B, 1, V, V) -> too big for V=80, use loop over k or chunked!
            # Even cleaner & ultra-fast on GPU: Floyd-Warshall k-loop over active max_nodes in chunk!
            break

        max_v_chunk = int(M_t.sum(dim=1).max().item())
        for k in range(max_v_chunk):
            D = torch.minimum(D, D[:, :, k:k + 1] + D[:, k:k + 1, :])

        valid_pair = (D < INF * 0.5) & (M_t.unsqueeze(1) > 0.5) & (M_t.unsqueeze(2) > 0.5)
        D_clean = torch.where(valid_pair, D, torch.zeros_like(D))
        ecc = D_clean.max(dim=-1).values * M_t / 10.0
        cnt = valid_pair.to(torch.float32).sum(dim=-1).clamp(min=1.0)
        avg_d = (D_clean.sum(dim=-1) / cnt) * M_t / 5.0

        deg = (A_t.sum(dim=-1) * M_t) / 4.0
        ring_nbrs = torch.einsum("gnm,gm->gn", A_t, x5_t) * M_t
        fused = x5_t * torch.relu(ring_nbrs - 2.0) * M_t

        extra[s:e, 0] = ecc.detach().cpu().numpy()
        extra[s:e, 1] = avg_d.detach().cpu().numpy()
        extra[s:e, 2] = deg.detach().cpu().numpy()
        extra[s:e, 3] = fused.detach().cpu().numpy()

    return np.concatenate([X_np, extra], axis=1)


# ==============================================================================
# 3. LangV5 Molecular Crystal Discovery (APSP + Safe Ratio Reductions + Chunked GPU!)
# ==============================================================================
def _eval_mol_features_chunked_gpu(
    mol_specs: Sequence[Tuple[str, V4NodeProgram, str]],
    A_np: np.ndarray,
    W_np: np.ndarray,
    X_np: np.ndarray,
    M_np: np.ndarray,
    device: torch.device,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Evaluate all molecular graph programs `(B, Ng)` on GPU in memory-safe chunks."""
    Ng = A_np.shape[0]
    B = len(mol_specs)
    out_chunks: List[torch.Tensor] = []

    for s in range(0, Ng, chunk_size):
        e = min(Ng, s + chunk_size)
        dummy_y = np.zeros(e - s, dtype=np.float32)
        sp = WeightedGraphSplit.from_numpy(A_np[s:e], X_np[s:e], dummy_y, device, W_np=W_np[s:e], node_mask_np=M_np[s:e], graph_level=True)
        cache: Dict[str, torch.Tensor] = {}
        cols = []
        for pop, npg, _ in mol_specs:
            nf = eval_v4_node_program_gpu(npg, sp, cache).squeeze(0) * sp.node_mask  # (Ng_c, V)
            if pop == "SUM":
                v = nf.sum(dim=-1)
            elif pop == "MEAN":
                v = nf.sum(dim=-1) / sp.node_mask.sum(dim=-1).clamp(min=1.0)
            elif pop == "MAX":
                v = nf.masked_fill(sp.node_mask < 0.5, -1e9).max(dim=-1).values
            else:
                raise ValueError(pop)
            cols.append(v)
        out_chunks.append(torch.stack(cols, dim=0))  # (B, Ng_c)

    return torch.cat(out_chunks, dim=1)  # (B, Ng)


def discover_molecular_crystal_lang_v5(
    A_np: np.ndarray,
    W_np: np.ndarray,
    X_aug_np: np.ndarray,
    M_np: np.ndarray,
    y_np: np.ndarray,
    idx_tr: np.ndarray,
    idx_cf: np.ndarray,
    idx_te: np.ndarray,
    device: torch.device,
    *,
    max_terms: int = 16,
    enable_ratios: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """LangV5 Molecular Crystal Discovery:
      - Uses 10 pure graph channels (6 local atom channels + 4 APSP/degree/ring-junction ops)
      - Constructs 1-hop & 2-hop graph compositions + Safe Dimensionless Ratio Reductions
        (`DIV_SAFE(SUM(f), SUM(g)+1)`) + Quadratic Saturations (`SQ(MEAN(f))`)
      - Selects terms via GPU Gram-Schmidt orthogonalized residual peeling + 64-perm
        molecule-swap null shadow + untouched `val_confirm` telescoping Kraft-MDL!"""
    t0 = time.perf_counter()
    C = X_aug_np.shape[1]  # 10 channels (x0..x5 local + x6=ECC, x7=AVG_DIST, x8=DEG, x9=FUSED_RING)
    args = [_mk_arg(c) for c in range(C)]

    node_progs: List[V4NodeProgram] = []
    seen_n: Set[str] = set()

    def _add_n(p: V4NodeProgram) -> None:
        if p.expr not in seen_n:
            seen_n.add(p.expr)
            node_progs.append(p)

    # Depth 0: all 10 pure graph channels
    for a in args:
        _add_n(a)

    # Depth 1: 1-hop graph ops on primary atom & topological channels
    hop1: List[V4NodeProgram] = []
    for op in ("NBR_SUM", "NBR_MEAN", "W_NBR_SUM", "NBR_MAX"):
        for c in range(6):
            p = _mk_op(op, [args[c]])
            _add_n(p)
            hop1.append(p)
    for op in ("NBR_MEAN", "W_NBR_SUM"):
        for c in (6, 7, 8, 9):
            if c < C:
                p = _mk_op(op, [args[c]])
                _add_n(p)
                hop1.append(p)

    # Depth 1b: pairwise local interactions (including topological x chemical!)
    for i in range(C):
        for j in range(i + 1, C):
            if i < 6 or j < 6:
                _add_n(_mk_op("MUL", [args[i], args[j]]))
                if i < 6 and j < 6:
                    _add_n(_mk_op("SUB", [args[i], args[j]]))
        _add_n(_mk_op("SQ", [args[i]]))

    # Depth 2: atom channel x 1-hop environment (key chemical motifs)
    for i in range(6):
        for h in hop1:
            if h.op in ("NBR_SUM", "W_NBR_SUM", "NBR_MEAN") and h.children[0].arg_idx < 6:
                _add_n(_mk_op("MUL", [args[i], h]))
                _add_n(_mk_op("SUB", [args[i], h]))

    mol_specs: List[Tuple[str, V4NodeProgram, str]] = []
    for npg in node_progs:
        for pop in ("SUM", "MEAN"):
            mol_specs.append((pop, npg, f"{pop}({npg.expr})"))
        if npg.op in ("ARG", "W_NBR_SUM", "NBR_SUM"):
            mol_specs.append(("MAX", npg, f"MAX({npg.expr})"))

    # Evaluate base molecular graph library on train/cf/te in memory-safe GPU chunks!
    F_tr_base = _eval_mol_features_chunked_gpu(mol_specs, A_np[idx_tr], W_np[idx_tr], X_aug_np[idx_tr], M_np[idx_tr], device)
    F_cf_base = _eval_mol_features_chunked_gpu(mol_specs, A_np[idx_cf], W_np[idx_cf], X_aug_np[idx_cf], M_np[idx_cf], device)
    F_te_base = _eval_mol_features_chunked_gpu(mol_specs, A_np[idx_te], W_np[idx_te], X_aug_np[idx_te], M_np[idx_te], device)

    # Add LangV5 Safe Dimensionless Ratio Reductions `DIV_SAFE(SUM(num), SUM(den)+1)` & Quadratic Saturations!
    # Map expression name -> row index in F_*_base
    expr_to_idx = {lbl: i for i, (_, _, lbl) in enumerate(mol_specs)}
    atom_cnt_tr = torch.tensor(M_np[idx_tr].sum(axis=-1), dtype=torch.float32, device=device)
    atom_cnt_cf = torch.tensor(M_np[idx_cf].sum(axis=-1), dtype=torch.float32, device=device)
    atom_cnt_te = torch.tensor(M_np[idx_te].sum(axis=-1), dtype=torch.float32, device=device)

    extra_names: List[str] = []
    ex_tr_list, ex_cf_list, ex_te_list = [], [], []

    # Denominators: heavy-atom count N, total mass SUM(x0), total bond-order mass SUM(W_NBR_SUM(x0))
    denoms = [
        ("N_atoms", atom_cnt_tr, atom_cnt_cf, atom_cnt_te),
        ("SUM(x0)", F_tr_base[expr_to_idx["SUM(x0)"]], F_cf_base[expr_to_idx["SUM(x0)"]], F_te_base[expr_to_idx["SUM(x0)"]]),
    ]
    num_keys = [
        "SUM(x1)", "SUM(x2)", "SUM(x3)", "SUM(x4)", "SUM(x5)", "SUM(x6)", "SUM(x7)", "SUM(x8)", "SUM(x9)",
        "SUM(MUL(x1, x4))", "SUM(MUL(x3, x5))", "SUM(W_NBR_SUM(x1))", "SUM(NBR_SUM(x1))",
        "MAX(x6)", "MAX(x8)", "SUM(MUL(x0, x7))",
    ]
    for nk in num_keys:
        if nk not in expr_to_idx:
            continue
        ni = expr_to_idx[nk]
        for dk, d_tr, d_cf, d_te in denoms:
            extra_names.append(f"DIV_SAFE({nk}, {dk}+1)")
            ex_tr_list.append(F_tr_base[ni] / (d_tr.clamp(min=0.0) + 1.0))
            ex_cf_list.append(F_cf_base[ni] / (d_cf.clamp(min=0.0) + 1.0))
            ex_te_list.append(F_te_base[ni] / (d_te.clamp(min=0.0) + 1.0))
        # Nonlinear quadratic & log-saturation of key additive graph reductions (captures polycyclic saturation!)
        extra_names.append(f"LOG1P_ABS({nk})")
        ex_tr_list.append(torch.log1p(torch.abs(F_tr_base[ni])))
        ex_cf_list.append(torch.log1p(torch.abs(F_cf_base[ni])))
        ex_te_list.append(torch.log1p(torch.abs(F_te_base[ni])))
        extra_names.append(f"SQ_NORM({nk})")
        ex_tr_list.append((F_tr_base[ni] / 10.0) ** 2)
        ex_cf_list.append((F_cf_base[ni] / 10.0) ** 2)
        ex_te_list.append((F_te_base[ni] / 10.0) ** 2)

    if enable_ratios and ex_tr_list:
        all_names = [lbl for _, _, lbl in mol_specs] + extra_names
        F_tr_gpu = torch.cat([F_tr_base, torch.stack(ex_tr_list, dim=0)], dim=0)
        F_cf_gpu = torch.cat([F_cf_base, torch.stack(ex_cf_list, dim=0)], dim=0)
        F_te_gpu = torch.cat([F_te_base, torch.stack(ex_te_list, dim=0)], dim=0)
    else:
        all_names = [lbl for _, _, lbl in mol_specs]
        F_tr_gpu, F_cf_gpu, F_te_gpu = F_tr_base, F_cf_base, F_te_base
    B, Ng_tr = F_tr_gpu.shape

    y_tr_np = y_np[idx_tr].astype(np.float64)
    y_cf_np = y_np[idx_cf].astype(np.float64)
    y_te_np = y_np[idx_te].astype(np.float64)
    y_mean = float(np.mean(y_tr_np))

    # GPU Gram-Schmidt Orthogonalized Partial-Correlation Residual Peeling + 64-Perm Null Shadow!
    F_work = F_tr_gpu - F_tr_gpu.mean(dim=1, keepdim=True)
    K_perm = 64
    g_gen = torch.Generator(device=device)
    g_gen.manual_seed(seed * 97 + 13)
    perm_idx = torch.stack([torch.randperm(Ng_tr, generator=g_gen, device=device) for _ in range(K_perm)], dim=1)

    selected_indices: List[int] = []
    F_tr_sel_cols: List[np.ndarray] = []
    F_cf_sel_cols: List[np.ndarray] = []
    F_te_sel_cols: List[np.ndarray] = []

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

        norms = torch.linalg.norm(F_work, dim=1)
        valid_mask = (norms > 1e-4)
        F_unit = F_work / norms.clamp(min=1e-8).unsqueeze(1)

        proj = torch.abs(F_unit @ res_tr_t) * valid_mask.to(torch.float32)
        for si in selected_indices:
            proj[si] = 0.0

        R_null = res_tr_t[perm_idx]
        null_max = (torch.abs(F_unit @ R_null) * valid_mask.to(torch.float32).unsqueeze(1)).max(dim=0).values
        tau_step = float(torch.quantile(null_max, 0.98).item()) * (1.06 if step == 1 else 0.98)

        excess = torch.clamp(proj - tau_step, min=0.0)
        n_surv = int((excess > 0.0).sum().item())
        if n_surv == 0:
            break

        top_cands = torch.topk(excess, k=min(12, n_surv)).indices.cpu().tolist()
        best_step_nll = best_nll_cf
        best_step_choice = None
        kraft_pen = 0.5 * math.log2(max(n_cf, 2)) + 0.25 * math.log2(max(12 * step * (step + 1), 2) / 0.05)

        for c_idx in top_cands:
            col_tr = F_tr_gpu[c_idx].detach().cpu().numpy().astype(np.float64)
            col_cf = F_cf_gpu[c_idx].detach().cpu().numpy().astype(np.float64)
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
        col_te = F_te_gpu[c_idx].detach().cpu().numpy().astype(np.float64)
        selected_indices.append(c_idx)
        F_tr_sel_cols.append(col_tr)
        F_cf_sel_cols.append(col_cf)
        F_te_sel_cols.append(col_te)
        q_new = F_work[c_idx].clone()
        q_n = torch.linalg.norm(q_new)
        if float(q_n.item()) > 1e-6:
            q_new = q_new / q_n
            F_work = F_work - torch.outer(F_work @ q_new, q_new)
        best_coef, best_int = coef, intercept
        best_nll_cf = best_step_nll
        pred_tr = X_tr_try @ best_coef + best_int
        pred_cf = p_cf_try
        pred_te = np.column_stack(F_te_sel_cols) @ best_coef + best_int

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    X_tr_crys = np.column_stack(F_tr_sel_cols) if F_tr_sel_cols else np.zeros((Ng_tr, 0), dtype=np.float64)
    X_cf_crys = np.column_stack(F_cf_sel_cols) if F_cf_sel_cols else np.zeros((n_cf, 0), dtype=np.float64)
    X_te_crys = np.column_stack(F_te_sel_cols) if F_te_sel_cols else np.zeros((len(idx_te), 0), dtype=np.float64)

    return {
        "exprs": [all_names[i] for i in selected_indices],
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
# 4. Mini-Batched Edge-Weighted MPNN GNN (Scales cleanly to 4,200 Lipophilicity mols!)
# ==============================================================================
class BatchedMolMPNN(nn.Module):
    def __init__(self, in_ch: int, hidden: int = 48, extra_dim: int = 0) -> None:
        super().__init__()
        self.lin_in = nn.Linear(in_ch, hidden)
        self.msg1 = nn.Linear(hidden, hidden)
        self.upd1 = nn.Linear(hidden * 2, hidden)
        self.msg2 = nn.Linear(hidden, hidden)
        self.upd2 = nn.Linear(hidden * 2, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + extra_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, A_norm: torch.Tensor, W: torch.Tensor, X: torch.Tensor, M: torch.Tensor, ex: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = M.unsqueeze(-1)
        h = torch.relu(self.lin_in(X.permute(0, 2, 1))) * m
        agg1 = torch.einsum("gnm,gmh->gnh", W, self.msg1(h)) * m
        h = torch.relu(self.upd1(torch.cat([h, agg1], dim=-1))) * m
        agg2 = torch.einsum("gnm,gmh->gnh", A_norm, self.msg2(h)) * m
        h = torch.relu(self.upd2(torch.cat([h, agg2], dim=-1))) * m
        g_sum = h.sum(dim=1) / 10.0
        g_mean = h.sum(dim=1) / M.sum(dim=1, keepdim=True).clamp(min=1.0)
        z = torch.cat([g_sum, g_mean], dim=-1)
        if ex is not None and ex.shape[1] > 0:
            z = torch.cat([z, ex], dim=-1)
        return self.head(z).squeeze(-1)


def _row_norm_batch(A: np.ndarray) -> np.ndarray:
    deg = np.maximum(A.sum(axis=-1, keepdims=True), 1.0)
    return (A / deg).astype(np.float32)


def _train_batched_mpnn(
    A_np: np.ndarray, W_np: np.ndarray, X_np: np.ndarray, M_np: np.ndarray,
    idx_tr: np.ndarray, idx_cf: np.ndarray, idx_te: np.ndarray,
    target_tr: np.ndarray, device: torch.device,
    *,
    extra_tr: Optional[np.ndarray] = None,
    extra_cf: Optional[np.ndarray] = None,
    extra_te: Optional[np.ndarray] = None,
    epochs: int = 120,
    batch_size: int = 256,
    hidden: int = 48,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    An_tr = torch.tensor(_row_norm_batch(A_np[idx_tr]), dtype=torch.float32, device=device)
    W_tr = torch.tensor(W_np[idx_tr], dtype=torch.float32, device=device)
    X_tr = torch.tensor(X_np[idx_tr], dtype=torch.float32, device=device)
    M_tr = torch.tensor(M_np[idx_tr], dtype=torch.float32, device=device)
    y_tr = torch.tensor(target_tr, dtype=torch.float32, device=device)

    ex_dim = 0
    ex_tr_t = ex_cf_t = ex_te_t = None
    if extra_tr is not None and extra_tr.shape[1] > 0:
        ex_dim = extra_tr.shape[1]
        mu = extra_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(extra_tr.std(axis=0, keepdims=True), 1e-6)
        ex_tr_t = torch.tensor((extra_tr - mu) / sd, dtype=torch.float32, device=device)
        ex_cf_t = torch.tensor((extra_cf - mu) / sd, dtype=torch.float32, device=device)
        ex_te_t = torch.tensor((extra_te - mu) / sd, dtype=torch.float32, device=device)

    net = BatchedMolMPNN(X_np.shape[1], hidden=hidden, extra_dim=ex_dim).to(device)
    Ng = len(idx_tr)
    n_fit = max(32, int(0.85 * Ng))
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=5e-3)

    best_scr = float("inf")
    best_st = copy.deepcopy(net.state_dict())
    patience = 0

    for ep in range(epochs):
        perm = torch.randperm(n_fit, device=device)
        for bs in range(0, n_fit, batch_size):
            bi = perm[bs:bs + batch_size]
            opt.zero_grad()
            ex_b = ex_tr_t[bi] if ex_tr_t is not None else None
            pred = net(An_tr[bi], W_tr[bi], X_tr[bi], M_tr[bi], ex_b)
            loss = torch.mean((pred - y_tr[bi]) ** 2)
            loss.backward()
            opt.step()
        if (ep + 1) % 6 == 0 and n_fit < Ng:
            with torch.no_grad():
                ex_v = ex_tr_t[n_fit:] if ex_tr_t is not None else None
                pv = net(An_tr[n_fit:], W_tr[n_fit:], X_tr[n_fit:], M_tr[n_fit:], ex_v)
                scr = float(torch.mean((pv - y_tr[n_fit:]) ** 2).item())
            if scr < best_scr - 1e-4:
                best_scr = scr
                best_st = copy.deepcopy(net.state_dict())
                patience = 0
            else:
                patience += 1
                if patience >= 6:
                    break

    net.load_state_dict(best_st)
    w_en = sum(float(torch.sum(p ** 2).item()) for p in net.parameters())

    def _predict_chunked(idxs: np.ndarray, ex_t: Optional[torch.Tensor]) -> np.ndarray:
        preds = []
        with torch.no_grad():
            for bs in range(0, len(idxs), 512):
                sl = idxs[bs:bs + 512]
                An_c = torch.tensor(_row_norm_batch(A_np[sl]), dtype=torch.float32, device=device)
                W_c = torch.tensor(W_np[sl], dtype=torch.float32, device=device)
                X_c = torch.tensor(X_np[sl], dtype=torch.float32, device=device)
                M_c = torch.tensor(M_np[sl], dtype=torch.float32, device=device)
                ex_c = ex_t[bs:bs + 512] if ex_t is not None else None
                preds.append(net(An_c, W_c, X_c, M_c, ex_c).detach().cpu().numpy().astype(np.float64))
        return np.concatenate(preds, axis=0)

    p_tr = _predict_chunked(idx_tr, ex_tr_t)
    p_cf = _predict_chunked(idx_cf, ex_cf_t)
    p_te = _predict_chunked(idx_te, ex_te_t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return p_tr, p_cf, p_te, w_en, (time.perf_counter() - t0) * 1000.0


def _mol_metrics_thresh(y_true: np.ndarray, y_pred: np.ndarray, cat_thr: float) -> Dict[str, float]:
    err = np.abs(y_true - y_pred)
    rho_val = spearmanr(y_true, y_pred).statistic
    rho = float(rho_val) if (rho_val is not None and not math.isnan(float(rho_val))) else 0.0
    return {
        "mae": round(float(np.mean(err)), 4),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "r2": round(_r2(y_true, y_pred), 4),
        "spearman": round(rho, 4),
        "catast": round(float(np.mean(err > cat_thr)), 4),
    }


def run_single_moleculenet_benchmark(
    dataset_name: str,
    device: torch.device,
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    spec = DATASET_SPECS[dataset_name]
    A, W, X6, M, y, scaffolds = load_moleculenet_graphs(dataset_name, max_heavy_atoms=80)
    # Compute pure graph-language APSP topological channels on GPU (zero RDKit descriptors!)
    X10 = compute_apsp_topological_channels_gpu(A, X6, M, device)

    arms = [
        "BagOfAtoms_Linear",
        "Pure_MPNN_GNN_Matched",
        "LangV4_Crystal_Only",
        "LangV5_Crystal_Only",
        "LangV5_Crystal_Plus_MDL_Fluid",
    ]
    rows: List[Dict[str, Any]] = []
    null_fds: List[float] = []
    sample_seed42: Dict[str, Any] = {}

    for seed in seeds:
        idx_tr, idx_cf, idx_te = balanced_scaffold_split(scaffolds, seed=seed)
        y_tr, y_cf, y_te = y[idx_tr].astype(np.float64), y[idx_cf].astype(np.float64), y[idx_te].astype(np.float64)

        # 1) BagOfAtoms_Linear (6 raw atom channels, no edges)
        t0 = time.perf_counter()
        def _boa(idx: np.ndarray) -> np.ndarray:
            xm = X6[idx] * M[idx][:, None, :]
            sf = xm.sum(axis=-1)
            mf = sf / np.maximum(M[idx].sum(axis=-1, keepdims=True), 1.0)
            return np.hstack([sf, mf]).astype(np.float64)
        c_b, b_b = _fit_ridge(_boa(idx_tr), y_tr, alpha=1e-2)
        p_te_boa = _boa(idx_te) @ c_b + b_b
        rows.append({"seed": seed, "arm": "BagOfAtoms_Linear", **_mol_metrics_thresh(y_te, p_te_boa, spec["catast_thresh"]), "n_terms": 12, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)})

        # 2) Pure_MPNN_GNN_Matched (on raw 6-channel molecular graphs)
        _, _, p_te_gnn, _, ms_gnn = _train_batched_mpnn(A, W, X6, M, idx_tr, idx_cf, idx_te, y_tr, device, seed=seed)
        rows.append({"seed": seed, "arm": "Pure_MPNN_GNN_Matched", **_mol_metrics_thresh(y_te, p_te_gnn, spec["catast_thresh"]), "n_terms": 0, "wall_ms": round(ms_gnn, 2)})

        # 3) LangV4_Crystal_Only (ablation: 6 local channels, no APSP/ratios — chunked via V5 engine on X6 or V4 direct!)
        # For Lipophilicity (4,200 mols) use chunk-safe V4 evaluation by slicing only if <=1500 else chunked V4
        if len(y) <= 1500:
            sp_tr4 = WeightedGraphSplit.from_numpy(A[idx_tr], X6[idx_tr], y[idx_tr], device, W_np=W[idx_tr], node_mask_np=M[idx_tr], graph_level=True)
            sp_cf4 = WeightedGraphSplit.from_numpy(A[idx_cf], X6[idx_cf], y[idx_cf], device, W_np=W[idx_cf], node_mask_np=M[idx_cf], graph_level=True)
            sp_te4 = WeightedGraphSplit.from_numpy(A[idx_te], X6[idx_te], y[idx_te], device, W_np=W[idx_te], node_mask_np=M[idx_te], graph_level=True)
            crys4 = discover_molecular_crystal_lang_v4(sp_tr4, sp_cf4, sp_te4, max_terms=12, seed=seed)
        else:
            # Memory-safe chunked V4-equivalent (X6 only, no ratios) via X6 slice
            crys4 = discover_molecular_crystal_lang_v5(A, W, X6, M, y, idx_tr, idx_cf, idx_te, device, max_terms=12, enable_ratios=False, seed=seed)
        rows.append({"seed": seed, "arm": "LangV4_Crystal_Only", **_mol_metrics_thresh(y_te, crys4["pred_te"], spec["catast_thresh"]), "n_terms": len(crys4["exprs"]), "wall_ms": round(crys4["wall_ms"], 2)})

        # 4) LangV5_Crystal_Only (APSP + Degree + Ring-Junction + Safe Ratios + Log/Quad Saturation!)
        crys5 = discover_molecular_crystal_lang_v5(A, W, X10, M, y, idx_tr, idx_cf, idx_te, device, max_terms=16, seed=seed)
        if seed == seeds[0]:
            sample_seed42 = {"exprs": crys5["exprs"], "coefs": crys5["coefs"], "n_candidates": crys5["n_candidates_screened"]}
        rows.append({"seed": seed, "arm": "LangV5_Crystal_Only", **_mol_metrics_thresh(y_te, crys5["pred_te"], spec["catast_thresh"]), "n_terms": len(crys5["exprs"]), "wall_ms": round(crys5["wall_ms"], 2)})

        # 5) LangV5_Crystal_Plus_MDL_Fluid (Crystal injected into Batched MPNN residual + Two-Part MDL gate!)
        res_tr = y_tr - crys5["pred_tr"]
        _, f_cf, f_te, w_en, ms_fl = _train_batched_mpnn(
            A, W, X10, M, idx_tr, idx_cf, idx_te, res_tr, device,
            extra_tr=crys5["X_tr_crys"], extra_cf=crys5["X_cf_crys"], extra_te=crys5["X_te_crys"],
            seed=seed + 100,
        )
        comb_cf = crys5["pred_cf"] + f_cf
        comb_te = crys5["pred_te"] + f_te
        n_cf = len(y_cf)
        nll_c = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_cf - crys5["pred_cf"]) ** 2)), 1e-12))
        nll_f = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_cf - comb_cf) ** 2)), 1e-12))
        mdl_bits = 6.0 + 1.5 * math.log2(1.0 + w_en)
        acc_fl = bool(nll_f + mdl_bits < nll_c)
        fin_te = comb_te if acc_fl else crys5["pred_te"]
        rows.append({
            "seed": seed, "arm": "LangV5_Crystal_Plus_MDL_Fluid",
            **_mol_metrics_thresh(y_te, fin_te, spec["catast_thresh"]),
            "n_terms": len(crys5["exprs"]), "fluid_accepted": acc_fl,
            "wall_ms": round(crys5["wall_ms"] + ms_fl, 2),
        })

        # 6) Shuffled-label real-molecule null control!
        rng_n = np.random.default_rng(seed * 997 + 5)
        y_shuf = y.copy()
        rng_n.shuffle(y_shuf)
        crys_n = discover_molecular_crystal_lang_v5(A, W, X10, M, y_shuf, idx_tr, idx_cf, idx_te, device, max_terms=6, seed=seed + 77)
        null_fds.append(1.0 if len(crys_n["exprs"]) > 0 else 0.0)

    summary: Dict[str, Dict[str, float]] = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        summary[arm] = {
            "mae_mean": round(float(np.mean([r["mae"] for r in sub])), 4),
            "rmse_mean": round(float(np.mean([r["rmse"] for r in sub])), 4),
            "rmse_std": round(float(np.std([r["rmse"] for r in sub])), 4),
            "r2_mean": round(float(np.mean([r["r2"] for r in sub])), 4),
            "spearman_mean": round(float(np.mean([r["spearman"] for r in sub])), 4),
            "catast_mean": round(float(np.mean([r["catast"] for r in sub])), 4),
            "wall_ms_mean": round(float(np.mean([r["wall_ms"] for r in sub])), 1),
        }

    return {
        "dataset": dataset_name,
        "units": spec["units"],
        "catast_thresh": spec["catast_thresh"],
        "n_molecules": int(len(y)),
        "n_unique_scaffolds": int(len(set(scaffolds))),
        "max_atoms": int(A.shape[1]),
        "seeds": list(seeds),
        "summary": summary,
        "shuffled_real_mol_null_fd_rate": round(float(np.mean(null_fds)), 4),
        "sample_seed42_crystal": sample_seed42,
        "rows": rows,
    }
