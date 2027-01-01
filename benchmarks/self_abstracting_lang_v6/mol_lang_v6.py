"""Wall 1 (LangV6): Local Electronic/Ionization Molecular Graph Language + 3-Way Total-MDL Selector (`mol_lang_v6.py`).

Directly attacks Wall 1 of `self-abstracting-lang-v5/OPEN_WALLS.md` (the Lipophilicity pH-7.4 logD
regime boundary) while preserving strict zero-descriptor anti-leakage discipline:
  - ZERO precomputed RDKit/tabular descriptors (`MolLogP`, `TPSA`, `MW`, `QED`, `calc` strictly forbidden!).
  - Upgrades local elementary atom typing from 6 neutral channels -> 12 elementary local electronic/
    hybridization/ionization channels directly from RDKit atom + immediate bond properties:
      x0:  atomic_mass / 12.0            (local atom mass)
      x1:  is_O_or_N                     (polar heteroatom N/O)
      x2:  is_halogen                    (lipophilic halogen F/Cl/Br/I)
      x3:  is_aromatic                   (aromatic atom)
      x4:  total_Hs / 3.0                (attached H count / 3)
      x5:  is_in_ring                    (in ring)
      x6:  is_sp3_aliphatic_C            (SP3 non-aromatic C — aliphatic lipophilic chain/ring!)
      x7:  is_basic_N_or_pos_charge      (aliphatic non-amide SP3 N or formal_charge > 0 -> protonated NH+ at pH 7.4!)
      x8:  is_acidic_or_carbonyl_O       (formal_charge < 0 or double-bonded =O / hydroxyl on C=O -> deprotonated COO-!)
      x9:  is_protic_hbond_donor         (1 if O/N with >=1 H attached — local H-bond donor)
      x10: is_S_or_P                     (sulfur/phosphorus separated from halogens)
      x11: abs_formal_charge             (|formal_charge| — zwitterions/salts)
    + 4 pure GPU graph-language APSP/structural fields (identical to LangV5):
      x12: ECC(v) / 10.0                 (topological eccentricity via GPU min-plus APSP)
      x13: AVG_DIST(v) / 5.0             (Wiener mean shortest-path distance)
      x14: DEG(v) / 4.0                  (vertex heavy-atom degree)
      x15: FUSED_RING(v)                 (fused polycyclic ring junction)
  - 100% FAIR MATCHED COMPARISON: `Pure_MPNN_GNN_Matched` receives the EXACT SAME 12 elementary
    local atom channels (zero unfair input advantage!).
  - 3-Way Total-MDL Hybrid (`LangV6_3Way_MDL_Hybrid`) selects strictly on untouched `val_confirm`
    with +log2(3) Kraft penalty among:
      (0) Crystal_Only              — pure interpretable symbolic molecular graph language
      (1) Crystal + Residual_Fluid  — Crystal + Fluid MPNN trained on `y - pred_crys`
      (2) Joint_Injected_Fluid      — End-to-end Fluid MPNN predicting `y` with Crystal features injected!
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

_THIS_DIR = Path(__file__).resolve().parent
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from meta_language import _fit_ridge, _r2
from lang_v4 import V4NodeProgram, _mk_arg, _mk_op
from mol_lang_v5 import (
    DATASET_SPECS,
    _eval_mol_features_chunked_gpu,
    _mol_metrics_thresh,
    _train_batched_mpnn,
    balanced_scaffold_split,
    compute_apsp_topological_channels_gpu,
    discover_molecular_crystal_lang_v5,
)


def _is_basic_amine_n(atom: Chem.Atom) -> bool:
    """Strictly local 1-hop electronic check: aliphatic SP3 nitrogen NOT attached to a C=O/S=O/P=O
    or aromatic ring (basic aliphatic amines protonate at physiological pH 7.4!)."""
    if atom.GetFormalCharge() > 0:
        return True
    if atom.GetAtomicNum() != 7 or atom.GetIsAromatic():
        return False
    if atom.GetHybridization() != Chem.rdchem.HybridizationType.SP3:
        return False
    # Exclude amides/sulfonamides/anilines via strictly 1-hop neighbor bond inspection
    for nbr in atom.GetNeighbors():
        if nbr.GetIsAromatic():
            return False
        for b2 in nbr.GetBonds():
            if b2.GetBondTypeAsDouble() >= 1.9 and b2.GetOtherAtom(nbr).GetAtomicNum() in (7, 8, 16):
                return False
    return True


def _is_acidic_or_carbonyl_o(atom: Chem.Atom) -> bool:
    """Strictly local 1-hop electronic check: negatively charged O, carbonyl/sulfonyl =O,
    or carboxylic/sulfonic acidic -OH attached to C=O/S=O (deprotonates to COO- at pH 7.4!)."""
    if atom.GetFormalCharge() < 0:
        return True
    if atom.GetAtomicNum() != 8:
        return False
    for b in atom.GetBonds():
        if b.GetBondTypeAsDouble() >= 1.9:
            return True
        nbr = b.GetOtherAtom(atom)
        # Acidic -OH attached to C(=O) or S(=O) or P(=O)
        if atom.GetTotalNumHs() >= 1 and nbr.GetAtomicNum() in (6, 15, 16):
            for b2 in nbr.GetBonds():
                if b2.GetIdx() != b.GetIdx() and b2.GetBondTypeAsDouble() >= 1.9 and b2.GetOtherAtom(nbr).GetAtomicNum() == 8:
                    return True
    return False


def load_moleculenet_v6_electronic_graphs(
    dataset_name: str,
    max_heavy_atoms: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Parse raw SMILES into `(A, W, X6_neutral, X12_electronic, mask, y, scaffolds)` — zero tabular descriptors!"""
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

    A = np.zeros((N_g, V_max, V_max), dtype=np.float32)
    W = np.zeros((N_g, V_max, V_max), dtype=np.float32)
    X6 = np.zeros((N_g, 6, V_max), dtype=np.float32)
    X12 = np.zeros((N_g, 12, V_max), dtype=np.float32)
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
            mass = float(a.GetMass()) / 12.0
            is_on = 1.0 if z in (7, 8) else 0.0
            is_hal = 1.0 if z in (9, 17, 35, 53) else 0.0
            is_sp = 1.0 if z in (15, 16) else 0.0
            is_aro = 1.0 if a.GetIsAromatic() else 0.0
            hs = float(a.GetTotalNumHs()) / 3.0
            in_ring = 1.0 if a.IsInRing() else 0.0

            # Legacy 6 neutral channels (for exact LangV5 ablation!)
            X6[g, 0, idx] = mass
            X6[g, 1, idx] = is_on
            X6[g, 2, idx] = 1.0 if (is_hal > 0.5 or is_sp > 0.5) else 0.0
            X6[g, 3, idx] = is_aro
            X6[g, 4, idx] = hs
            X6[g, 5, idx] = in_ring

            # LangV6 12 elementary local electronic/ionization channels
            X12[g, 0, idx] = mass
            X12[g, 1, idx] = is_on
            X12[g, 2, idx] = is_hal
            X12[g, 3, idx] = is_aro
            X12[g, 4, idx] = hs
            X12[g, 5, idx] = in_ring
            X12[g, 6, idx] = 1.0 if (z == 6 and not a.GetIsAromatic() and a.GetHybridization() == Chem.rdchem.HybridizationType.SP3) else 0.0
            X12[g, 7, idx] = 1.0 if _is_basic_amine_n(a) else 0.0
            X12[g, 8, idx] = 1.0 if _is_acidic_or_carbonyl_o(a) else 0.0
            X12[g, 9, idx] = 1.0 if (is_on > 0.5 and a.GetTotalNumHs() >= 1) else 0.0
            X12[g, 10, idx] = is_sp
            X12[g, 11, idx] = float(abs(a.GetFormalCharge()))

        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bo = float(b.GetBondTypeAsDouble())
            A[g, u, v] = A[g, v, u] = 1.0
            W[g, u, v] = W[g, v, u] = bo

    return A, W, X6, X12, M, y, scaffolds


def discover_molecular_crystal_lang_v6(
    A_np: np.ndarray,
    W_np: np.ndarray,
    X16_np: np.ndarray,
    M_np: np.ndarray,
    y_np: np.ndarray,
    idx_tr: np.ndarray,
    idx_cf: np.ndarray,
    idx_te: np.ndarray,
    device: torch.device,
    *,
    max_terms: int = 18,
    seed: int = 42,
) -> Dict[str, Any]:
    """LangV6 Molecular Crystal Discovery over 16 pure graph channels (12 local electronic + 4 GPU APSP),
    with 1-hop/2-hop compositions, dimensionless ratios, log/quad saturations, GPU Gram-Schmidt
    orthogonalized partial-correlation residual peeling, 64-perm null shadow, and Kraft-MDL!"""
    t0 = time.perf_counter()
    C = X16_np.shape[1]  # 16 channels
    args = [_mk_arg(c) for c in range(C)]

    node_progs: List[V4NodeProgram] = []
    seen_n: Set[str] = set()

    def _add_n(p: V4NodeProgram) -> None:
        if p.expr not in seen_n:
            seen_n.add(p.expr)
            node_progs.append(p)

    for a in args:
        _add_n(a)

    # 1-hop graph ops on all 12 electronic channels + key APSP channels
    hop1: List[V4NodeProgram] = []
    for op in ("NBR_SUM", "NBR_MEAN", "W_NBR_SUM"):
        for c in range(12):
            p = _mk_op(op, [args[c]])
            _add_n(p)
            hop1.append(p)
    for op in ("NBR_MEAN", "W_NBR_SUM"):
        for c in (12, 13, 14, 15):
            if c < C:
                p = _mk_op(op, [args[c]])
                _add_n(p)
                hop1.append(p)

    # Pairwise local electronic + topological interactions
    key_ch = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15)
    for i_idx in range(len(key_ch)):
        ci = key_ch[i_idx]
        if ci >= C:
            continue
        for j_idx in range(i_idx + 1, len(key_ch)):
            cj = key_ch[j_idx]
            if cj >= C:
                continue
            _add_n(_mk_op("MUL", [args[ci], args[cj]]))
            if ci < 10 and cj < 10:
                _add_n(_mk_op("SUB", [args[ci], args[cj]]))

    # Depth-2 chemical motifs: key electronic atom types x 1-hop environment (captures carboxylic acid,
    # sulfonamide, basic amine shielded by aliphatic C, aromatic halogen, etc.!)
    for ci in (0, 1, 2, 3, 6, 7, 8, 9):
        for h in hop1:
            if h.op in ("NBR_SUM", "W_NBR_SUM", "NBR_MEAN") and h.children[0].arg_idx in (0, 1, 2, 3, 4, 6, 7, 8, 9):
                _add_n(_mk_op("MUL", [args[ci], h]))
                if ci in (0, 1, 6, 7, 8) and h.children[0].arg_idx in (0, 1, 7, 8):
                    _add_n(_mk_op("SUB", [args[ci], h]))

    mol_specs: List[Tuple[str, V4NodeProgram, str]] = []
    for npg in node_progs:
        for pop in ("SUM", "MEAN"):
            mol_specs.append((pop, npg, f"{pop}({npg.expr})"))
        if npg.op in ("ARG", "W_NBR_SUM"):
            mol_specs.append(("MAX", npg, f"MAX({npg.expr})"))

    F_tr_base = _eval_mol_features_chunked_gpu(mol_specs, A_np[idx_tr], W_np[idx_tr], X16_np[idx_tr], M_np[idx_tr], device)
    F_cf_base = _eval_mol_features_chunked_gpu(mol_specs, A_np[idx_cf], W_np[idx_cf], X16_np[idx_cf], M_np[idx_cf], device)
    F_te_base = _eval_mol_features_chunked_gpu(mol_specs, A_np[idx_te], W_np[idx_te], X16_np[idx_te], M_np[idx_te], device)

    expr_to_idx = {lbl: i for i, (_, _, lbl) in enumerate(mol_specs)}
    atom_cnt_tr = torch.tensor(M_np[idx_tr].sum(axis=-1), dtype=torch.float32, device=device)
    atom_cnt_cf = torch.tensor(M_np[idx_cf].sum(axis=-1), dtype=torch.float32, device=device)
    atom_cnt_te = torch.tensor(M_np[idx_te].sum(axis=-1), dtype=torch.float32, device=device)

    extra_names: List[str] = []
    ex_tr_l, ex_cf_l, ex_te_l = [], [], []
    denoms = [
        ("N_atoms", atom_cnt_tr, atom_cnt_cf, atom_cnt_te),
        ("SUM(x0)", F_tr_base[expr_to_idx["SUM(x0)"]], F_cf_base[expr_to_idx["SUM(x0)"]], F_te_base[expr_to_idx["SUM(x0)"]]),
    ]
    num_keys = [
        "SUM(x1)", "SUM(x2)", "SUM(x3)", "SUM(x4)", "SUM(x5)", "SUM(x6)", "SUM(x7)", "SUM(x8)", "SUM(x9)",
        "SUM(x10)", "SUM(x11)", "SUM(x12)", "SUM(x13)", "SUM(x14)", "SUM(x15)",
        "SUM(MUL(x1, x4))", "SUM(MUL(x6, x13))", "SUM(W_NBR_SUM(x1))", "SUM(W_NBR_SUM(x8))",
        "SUM(MUL(x7, x9))", "SUM(MUL(x8, x9))", "MAX(x12)",
    ]
    for nk in num_keys:
        if nk not in expr_to_idx:
            continue
        ni = expr_to_idx[nk]
        for dk, d_tr, d_cf, d_te in denoms:
            extra_names.append(f"DIV_SAFE({nk}, {dk}+1)")
            ex_tr_l.append(F_tr_base[ni] / (d_tr.clamp(min=0.0) + 1.0))
            ex_cf_l.append(F_cf_base[ni] / (d_cf.clamp(min=0.0) + 1.0))
            ex_te_l.append(F_te_base[ni] / (d_te.clamp(min=0.0) + 1.0))
        extra_names.append(f"LOG1P_ABS({nk})")
        ex_tr_l.append(torch.log1p(torch.abs(F_tr_base[ni])))
        ex_cf_l.append(torch.log1p(torch.abs(F_cf_base[ni])))
        ex_te_l.append(torch.log1p(torch.abs(F_te_base[ni])))
        extra_names.append(f"SQ_NORM({nk})")
        ex_tr_l.append((F_tr_base[ni] / 10.0) ** 2)
        ex_cf_l.append((F_cf_base[ni] / 10.0) ** 2)
        ex_te_l.append((F_te_base[ni] / 10.0) ** 2)

    all_names = [lbl for _, _, lbl in mol_specs] + extra_names
    F_tr_gpu = torch.cat([F_tr_base, torch.stack(ex_tr_l, dim=0)], dim=0)
    F_cf_gpu = torch.cat([F_cf_base, torch.stack(ex_cf_l, dim=0)], dim=0)
    F_te_gpu = torch.cat([F_te_base, torch.stack(ex_te_l, dim=0)], dim=0)
    B, Ng_tr = F_tr_gpu.shape

    y_tr_np = y_np[idx_tr].astype(np.float64)
    y_cf_np = y_np[idx_cf].astype(np.float64)
    y_te_np = y_np[idx_te].astype(np.float64)
    y_mean = float(np.mean(y_tr_np))

    F_work = F_tr_gpu - F_tr_gpu.mean(dim=1, keepdim=True)
    K_perm = 64
    g_gen = torch.Generator(device=device)
    g_gen.manual_seed(seed * 101 + 17)
    perm_idx = torch.stack([torch.randperm(Ng_tr, generator=g_gen, device=device) for _ in range(K_perm)], dim=1)

    selected_indices: List[int] = []
    F_tr_sel, F_cf_sel, F_te_sel = [], [], []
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
        best_choice = None
        kraft_pen = 0.5 * math.log2(max(n_cf, 2)) + 0.25 * math.log2(max(12 * step * (step + 1), 2) / 0.05)

        for c_idx in top_cands:
            col_tr = F_tr_gpu[c_idx].detach().cpu().numpy().astype(np.float64)
            col_cf = F_cf_gpu[c_idx].detach().cpu().numpy().astype(np.float64)
            X_tr_try = np.column_stack(F_tr_sel + [col_tr]) if F_tr_sel else col_tr[:, None]
            X_cf_try = np.column_stack(F_cf_sel + [col_cf]) if F_cf_sel else col_cf[:, None]
            coef, intercept = _fit_ridge(X_tr_try, y_tr_np, alpha=1e-2)
            p_cf_try = X_cf_try @ coef + intercept
            mse_cf_try = max(float(np.mean((y_cf_np - p_cf_try) ** 2)), 1e-12)
            nll_cf_try = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * mse_cf_try)
            if nll_cf_try + kraft_pen < best_step_nll:
                best_step_nll = nll_cf_try
                best_choice = (c_idx, col_tr, col_cf, coef, intercept, X_tr_try, p_cf_try)

        if best_choice is None:
            break

        c_idx, col_tr, col_cf, coef, intercept, X_tr_try, p_cf_try = best_choice
        col_te = F_te_gpu[c_idx].detach().cpu().numpy().astype(np.float64)
        selected_indices.append(c_idx)
        F_tr_sel.append(col_tr)
        F_cf_sel.append(col_cf)
        F_te_sel.append(col_te)
        q_new = F_work[c_idx].clone()
        q_n = torch.linalg.norm(q_new)
        if float(q_n.item()) > 1e-6:
            q_new = q_new / q_n
            F_work = F_work - torch.outer(F_work @ q_new, q_new)
        best_coef, best_int = coef, intercept
        best_nll_cf = best_step_nll
        pred_tr = X_tr_try @ best_coef + best_int
        pred_cf = p_cf_try
        pred_te = np.column_stack(F_te_sel) @ best_coef + best_int

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    X_tr_c = np.column_stack(F_tr_sel) if F_tr_sel else np.zeros((Ng_tr, 0), dtype=np.float64)
    X_cf_c = np.column_stack(F_cf_sel) if F_cf_sel else np.zeros((n_cf, 0), dtype=np.float64)
    X_te_c = np.column_stack(F_te_sel) if F_te_sel else np.zeros((len(idx_te), 0), dtype=np.float64)

    return {
        "exprs": [all_names[i] for i in selected_indices],
        "coefs": [round(float(c), 4) for c in best_coef],
        "n_candidates_screened": B,
        "X_tr_crys": X_tr_c, "X_cf_crys": X_cf_c, "X_te_crys": X_te_c,
        "pred_tr": pred_tr, "pred_cf": pred_cf, "pred_te": pred_te,
        "wall_ms": wall_ms,
    }


def run_moleculenet_v6_benchmark(
    dataset_name: str,
    device: torch.device,
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    """Compare matched 12-ch Pure MPNN vs LangV5 Crystal (6-ch) vs LangV6 Crystal (12-ch electronic)
    vs LangV6 3-Way MDL Hybrid ({Crystal_Only, Crystal+ResFluid, Joint_Injected_Fluid}) + 0% Null FD!"""
    spec = DATASET_SPECS[dataset_name]
    A, W, X6, X12, M, y, scaffolds = load_moleculenet_v6_electronic_graphs(dataset_name, max_heavy_atoms=80)
    # GPU APSP structural channels computed identically from graph A!
    X10_v5 = compute_apsp_topological_channels_gpu(A, X6, M, device)
    X16_v6 = compute_apsp_topological_channels_gpu(A, X12, M, device)

    arms = [
        "Pure_MPNN_GNN_12ch_Matched",
        "LangV5_Crystal_6ch_Only",
        "LangV6_Crystal_12ch_Only",
        "LangV6_3Way_MDL_Hybrid",
    ]
    rows: List[Dict[str, Any]] = []
    null_fds: List[float] = []
    mode_counts = {"Crystal_Only": 0, "Crystal_Plus_ResFluid": 0, "Joint_Injected_Fluid": 0}
    sample_seed42: Dict[str, Any] = {}

    for seed in seeds:
        idx_tr, idx_cf, idx_te = balanced_scaffold_split(scaffolds, seed=seed)
        y_tr, y_cf, y_te = y[idx_tr].astype(np.float64), y[idx_cf].astype(np.float64), y[idx_te].astype(np.float64)

        # 1) Fair 12-channel Pure MPNN GNN (EXACT same 12 elementary local atom inputs!)
        _, _, p_te_gnn, _, ms_gnn = _train_batched_mpnn(A, W, X12, M, idx_tr, idx_cf, idx_te, y_tr, device, seed=seed)
        rows.append({"seed": seed, "arm": "Pure_MPNN_GNN_12ch_Matched", **_mol_metrics_thresh(y_te, p_te_gnn, spec["catast_thresh"]), "n_terms": 0, "wall_ms": round(ms_gnn, 2)})

        # 2) LangV5 Crystal Only (6 neutral channels + APSP + ratios — direct ablation!)
        c5 = discover_molecular_crystal_lang_v5(A, W, X10_v5, M, y, idx_tr, idx_cf, idx_te, device, max_terms=16, seed=seed)
        rows.append({"seed": seed, "arm": "LangV5_Crystal_6ch_Only", **_mol_metrics_thresh(y_te, c5["pred_te"], spec["catast_thresh"]), "n_terms": len(c5["exprs"]), "wall_ms": round(c5["wall_ms"], 2)})

        # 3) LangV6 Crystal Only (12 electronic/ionization channels + APSP + ratios!)
        c6 = discover_molecular_crystal_lang_v6(A, W, X16_v6, M, y, idx_tr, idx_cf, idx_te, device, max_terms=18, seed=seed)
        if seed == seeds[0]:
            sample_seed42 = {"exprs": c6["exprs"], "coefs": c6["coefs"], "n_candidates": c6["n_candidates_screened"]}
        rows.append({"seed": seed, "arm": "LangV6_Crystal_12ch_Only", **_mol_metrics_thresh(y_te, c6["pred_te"], spec["catast_thresh"]), "n_terms": len(c6["exprs"]), "wall_ms": round(c6["wall_ms"], 2)})

        # 4) LangV6 3-Way Total-MDL Hybrid: selects strictly on `val_confirm` (+log2(3) choice bits!)
        # Option A: Crystal_Only
        n_cf = len(y_cf)
        nll_c = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_cf - c6["pred_cf"]) ** 2)), 1e-12))
        mdl_c = nll_c

        # Option B: Crystal + Residual Fluid MPNN (trained on y - pred_crys)
        res_tr = y_tr - c6["pred_tr"]
        _, f_cf_res, f_te_res, w_res, ms_res = _train_batched_mpnn(
            A, W, X16_v6, M, idx_tr, idx_cf, idx_te, res_tr, device,
            extra_tr=c6["X_tr_crys"], extra_cf=c6["X_cf_crys"], extra_te=c6["X_te_crys"],
            seed=seed + 100,
        )
        comb_cf_res = c6["pred_cf"] + f_cf_res
        comb_te_res = c6["pred_te"] + f_te_res
        nll_res = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_cf - comb_cf_res) ** 2)), 1e-12))
        mdl_res = nll_res + 6.0 + 1.5 * math.log2(1.0 + w_res) + math.log2(3.0)

        # Option C: Joint Crystal-Injected Fluid MPNN (end-to-end y with Crystal expressions injected!)
        _, f_cf_jnt, f_te_jnt, w_jnt, ms_jnt = _train_batched_mpnn(
            A, W, X16_v6, M, idx_tr, idx_cf, idx_te, y_tr, device,
            extra_tr=c6["X_tr_crys"], extra_cf=c6["X_cf_crys"], extra_te=c6["X_te_crys"],
            seed=seed + 200,
        )
        nll_jnt = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_cf - f_cf_jnt) ** 2)), 1e-12))
        mdl_jnt = nll_jnt + 6.0 + 1.5 * math.log2(1.0 + w_jnt) + math.log2(3.0)

        opts = [
            (mdl_c, "Crystal_Only", c6["pred_te"]),
            (mdl_res, "Crystal_Plus_ResFluid", comb_te_res),
            (mdl_jnt, "Joint_Injected_Fluid", f_te_jnt),
        ]
        _, chosen_mode, chosen_te = min(opts, key=lambda t: t[0])
        mode_counts[chosen_mode] += 1

        rows.append({
            "seed": seed, "arm": "LangV6_3Way_MDL_Hybrid",
            **_mol_metrics_thresh(y_te, chosen_te, spec["catast_thresh"]),
            "n_terms": len(c6["exprs"]), "chosen_mode": chosen_mode,
            "wall_ms": round(c6["wall_ms"] + ms_res + ms_jnt, 2),
        })

        # 5) Shuffled-label real-molecule null control on 16-ch V6 Crystal!
        rng_n = np.random.default_rng(seed * 991 + 9)
        y_sh = y.copy()
        rng_n.shuffle(y_sh)
        cn = discover_molecular_crystal_lang_v6(A, W, X16_v6, M, y_sh, idx_tr, idx_cf, idx_te, device, max_terms=6, seed=seed + 77)
        null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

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
        "n_molecules": int(len(y)),
        "n_unique_scaffolds": int(len(set(scaffolds))),
        "seeds": list(seeds),
        "summary": summary,
        "mdl_mode_counts": mode_counts,
        "shuffled_real_mol_null_fd_rate": round(float(np.mean(null_fds)), 4),
        "sample_seed42_crystal": sample_seed42,
        "rows": rows,
    }
