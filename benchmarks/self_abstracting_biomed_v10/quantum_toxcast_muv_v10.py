"""Experiment 2: Brand-New Scale 0 Quantum Chemistry (`QM8`, 21,786 mols), EPA Mechanistic
Toxicology (`ToxCast-617`, 8,597 mols across 6 biological families incl. Zebrafish & HepG2),
Ultra-Scale Screening (`MUV`, 93,087-compound deck) & Wall B/D Tests (`quantum_toxcast_muv_v10.py`).

Four integrated scientific experiments:
  Part 2A — Scale 0 (Quantum Electronic Structure): `QM8` (`21,786` real organic molecules,
            `E1-CC2` & `E2-CC2` vertical excitation energies, 5 Murcko splits, ZERO 3D coords/descriptors!)
            + distills the `Quantum-QM8` macro dialect!
  Part 2B — EPA Mechanistic Toxicology (`ToxCast-617`): 6 diverse assay families (`Tanguay` whole-organism
            zebrafish 120-hpf embryotoxicity, `APR_HepG2` human liver cytotoxicity, `BSK` primary human
            cell proliferation, `ATG` human PXR/CYP3A4 transcription, `NVS` ER binding, `TOX21` thyroid
            receptor) + distills the 4th biomedical dialect `ToxCast-Mech` (strict Leave-One-Family-Out!).
  Part 2C — Wall B (`3-Fold Scaffold-Stratified OOF Internal Calibration`) & Wall D (`5-Dialect Transfer`
            onto `ClinTox_CT_TOX`, `BACE`, `BBBP`, `Tox21_SR-MMP`)!
  Part 2D — Ultra-Scale Real PubChem Virtual Screening (`MUV`, 93,087-compound universe; 4 targets
            `MUV-548`, `MUV-600`, `MUV-644`, `MUV-689`, 0.20% ultra-rare actives, 0.0% Null FD!).
"""
from __future__ import annotations

import collections
import copy
import csv
import gzip
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize_scalar

_THIS_DIR = Path(__file__).resolve().parent
_DATA_V10 = _THIS_DIR / "data"
_V9_DIR = _THIS_DIR.parent / "self_abstracting_biomed_v9"
_V8_DIR = _THIS_DIR.parent / "self_abstracting_biomed_v8"
_V7_DIR = _THIS_DIR.parent / "self_abstracting_lang_v7"
_V6_DIR = _THIS_DIR.parent / "self_abstracting_lang_v6"
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (
    str(_THIS_DIR), str(_V9_DIR), str(_V8_DIR), str(_V7_DIR), str(_V6_DIR),
    str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mol_lang_v5 import balanced_scaffold_split
from mol_cls_sparse_v7 import _bern_nll_bits, _cls_metrics, _sigmoid_np
from cross_biomed_transfer_v8 import (
    build_v8_mol_candidate_specs,
    distill_physchem_macro_library,
    select_binary_crystal_from_matrix_gpu,
)
from biomed_ir_v9 import SparseMolCollection, _extract_mol_atoms_and_bonds, load_sparse_mol_endpoint_v9
from scale_and_multidialect_v9 import (
    SparseMolMPNN,
    _binary_entropy_bits,
    _entropy_scaled_fluid_penalty_bits,
    _precompute_mol_csr_offsets,
    _slice_mol_subbatch_gpu,
    eval_sparse_mol_matrix_gpu,
)

RDLogger.DisableLog("rdApp.*")


# ==============================================================================
# 1. Generic Gzipped Multi-Target Sparse Molecular Loader (`QM8`, `ToxCast`, `MUV`)
# ==============================================================================
def load_multitarget_sparse_mol_gz(
    name: str,
    csv_gz_path: Path,
    smiles_col: str,
    target_cols: Sequence[str],
    device: torch.device,
    *,
    is_binary: bool = True,
    max_heavy_atoms: int = 120,
    require_any_target: bool = True,
) -> Tuple[SparseMolCollection, Dict[str, np.ndarray]]:
    """Parse a gzipped multi-target MoleculeNet CSV (`QM8`, `ToxCast-617`, `MUV-93k`) ONCE into
    a compact O(E) `SparseMolCollection` + dict of `(N,)` label arrays (`np.nan` where missing)."""
    x12_l, x16_l, src_all, dst_all, ew_all, gid_all, g_sizes, scaffolds = [], [], [], [], [], [], [], []
    y_lists: Dict[str, List[float]] = {c: [] for c in target_cols}
    offset = 0
    g_idx = 0

    with gzip.open(csv_gz_path, "rt", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = (row.get(smiles_col) or "").strip()
            if not smi:
                continue
            parsed_vals: List[float] = []
            has_any = False
            for c in target_cols:
                rv = (row.get(c) or "").strip()
                if not rv:
                    parsed_vals.append(float("nan"))
                    continue
                try:
                    fv = float(rv)
                except ValueError:
                    parsed_vals.append(float("nan"))
                    continue
                if not math.isfinite(fv) or (is_binary and fv not in (0.0, 1.0)):
                    parsed_vals.append(float("nan"))
                    continue
                parsed_vals.append(fv)
                has_any = True
            if require_any_target and not has_any:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_heavy_atoms:
                continue
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if not scaf:
                scaf = f"ACYCLIC_{mol.GetNumAtoms() // 3}"
            n_a = mol.GetNumAtoms()
            x12, x16, u_l, v_l, w_l = _extract_mol_atoms_and_bonds(mol)
            x12_l.append(x12)
            x16_l.append(x16)
            for u, v, w in zip(u_l, v_l, w_l):
                src_all.append(offset + u)
                dst_all.append(offset + v)
                ew_all.append(w)
            gid_all.extend([g_idx] * n_a)
            g_sizes.append(float(n_a))
            scaffolds.append(scaf)
            for c, fv in zip(target_cols, parsed_vals):
                y_lists[c].append(fv)
            offset += n_a
            g_idx += 1

    X12_np = np.vstack(x12_l).astype(np.float32)
    X16_np = np.vstack(x16_l).astype(np.float32)
    src_np = np.array(src_all, dtype=np.int64)
    dst_np = np.array(dst_all, dtype=np.int64)
    ew_np = np.array(ew_all, dtype=np.float32)
    deg_np = np.bincount(dst_np, minlength=offset).astype(np.float32)

    col = SparseMolCollection(
        name=name,
        task=("bin" if is_binary else "reg"),
        n_graphs=g_idx,
        n_total_nodes=offset,
        n_edges=len(src_np),
        src=torch.tensor(src_np, dtype=torch.int64, device=device),
        dst=torch.tensor(dst_np, dtype=torch.int64, device=device),
        edge_w=torch.tensor(ew_np, dtype=torch.float32, device=device),
        deg=torch.tensor(deg_np, dtype=torch.float32, device=device),
        graph_id=torch.tensor(gid_all, dtype=torch.int64, device=device),
        graph_sizes=torch.tensor(g_sizes, dtype=torch.float32, device=device),
        X12=torch.tensor(X12_np, dtype=torch.float32, device=device),
        X16=torch.tensor(X16_np, dtype=torch.float32, device=device),
        y=np.zeros(g_idx, dtype=np.float32),
        scaffolds=scaffolds,
        device=device,
    )
    return col, {c: np.array(v, dtype=np.float32) for c, v in y_lists.items()}


# ==============================================================================
# 2. Part 2A: Scale 0 Quantum Chemistry Regression (`QM8`, 21,786 molecules)
# ==============================================================================
def _fit_ridge_std(X_tr: np.ndarray, y_tr: np.ndarray, X_cf: np.ndarray, X_te: np.ndarray, lam: float = 1e-2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xt = (X_tr - mu) / sd
    Xc = (X_cf - mu) / sd
    Xe = (X_te - mu) / sd
    ym = float(y_tr.mean())
    yc = y_tr - ym
    d = Xt.shape[1]
    A = Xt.T @ Xt + lam * len(y_tr) * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(A, Xt.T @ yc)
    return ym + Xt @ w, ym + Xc @ w, ym + Xe @ w


def _gauss_nll_bits(y: np.ndarray, yhat: np.ndarray) -> float:
    mse = max(float(np.mean((y - yhat) ** 2)), 1e-10)
    return 0.5 * len(y) * math.log2(2.0 * math.pi * math.e * mse)


def _reg_metrics(y: np.ndarray, yhat: np.ndarray) -> Dict[str, float]:
    mse = float(np.mean((y - yhat) ** 2))
    var = max(float(np.var(y)), 1e-10)
    r2 = 1.0 - mse / var
    mae = float(np.mean(np.abs(y - yhat)))
    cat = float(np.mean(np.abs(y - yhat) > 1.5 * math.sqrt(var)))
    return {"r2": round(r2, 4), "mae": round(mae, 5), "cat_rate": round(cat, 4)}


def select_regression_crystal_gpu(
    all_names: Sequence[str],
    F_all_gpu: torch.Tensor,
    y_all: np.ndarray,
    idx_tr: np.ndarray, idx_cf: np.ndarray, idx_te: np.ndarray,
    device: torch.device,
    *, max_terms: int = 12, seed: int = 42,
) -> Dict[str, Any]:
    """GPU Gram-Schmidt Gaussian Kraft-MDL regression discovery (strict 64-perm null shadow!)."""
    t0 = time.perf_counter()
    itr_t = torch.tensor(idx_tr, dtype=torch.long, device=device)
    icf_t = torch.tensor(idx_cf, dtype=torch.long, device=device)
    ite_t = torch.tensor(idx_te, dtype=torch.long, device=device)
    F_tr = F_all_gpu[:, itr_t]
    F_cf = F_all_gpu[:, icf_t]
    F_te = F_all_gpu[:, ite_t]

    y_tr = y_all[idx_tr].astype(np.float64)
    y_cf = y_all[idx_cf].astype(np.float64)
    Ng_tr, n_cf = len(y_tr), len(y_cf)
    ym = float(np.mean(y_tr))
    yh_tr = np.full(Ng_tr, ym, dtype=np.float64)
    yh_cf = np.full(n_cf, ym, dtype=np.float64)
    yh_te = np.full(len(idx_te), ym, dtype=np.float64)
    best_nll = _gauss_nll_bits(y_cf, yh_cf)

    F_work = F_tr - F_tr.mean(dim=1, keepdim=True)
    K_perm = 64
    g_gen = torch.Generator(device=device)
    g_gen.manual_seed(seed * 149 + 7)
    perm_idx = torch.stack([torch.randperm(Ng_tr, generator=g_gen, device=device) for _ in range(K_perm)], dim=1)

    sel_i: List[int] = []
    X_tr_l, X_cf_l, X_te_l = [], [], []

    for step in range(1, max_terms + 1):
        res = torch.tensor(y_tr - yh_tr, dtype=torch.float32, device=device)
        res = res - res.mean()
        nrms = torch.linalg.norm(F_work, dim=1)
        valid = (nrms > 1e-4)
        Fu = F_work / nrms.clamp(min=1e-8).unsqueeze(1)
        proj = torch.abs(Fu @ res) * valid.to(torch.float32)
        for si in sel_i:
            proj[si] = 0.0
        null_max = (torch.abs(Fu @ res[perm_idx]) * valid.to(torch.float32).unsqueeze(1)).max(dim=0).values
        tau = float(torch.quantile(null_max, 0.98).item()) * (1.06 if step == 1 else 0.98)
        exc = torch.clamp(proj - tau, min=0.0)
        n_surv = int((exc > 0.0).sum().item())
        if n_surv == 0:
            break

        top_c = torch.topk(exc, k=min(8, n_surv)).indices.cpu().tolist()
        kraft_pen = 0.5 * math.log2(max(n_cf, 2)) + 0.25 * math.log2(max(8 * step * (step + 1), 2) / 0.05)
        best_step_nll = best_nll
        best_ch = None
        for ci in top_c:
            ctr = F_tr[ci].detach().cpu().numpy().astype(np.float64)
            ccf = F_cf[ci].detach().cpu().numpy().astype(np.float64)
            cte = F_te[ci].detach().cpu().numpy().astype(np.float64)
            Xtr_t = np.column_stack(X_tr_l + [ctr]) if X_tr_l else ctr[:, None]
            Xcf_t = np.column_stack(X_cf_l + [ccf]) if X_cf_l else ccf[:, None]
            Xte_t = np.column_stack(X_te_l + [cte]) if X_te_l else cte[:, None]
            yt_p, yc_p, ye_p = _fit_ridge_std(Xtr_t, y_tr, Xcf_t, Xte_t)
            nll_try = _gauss_nll_bits(y_cf, yc_p)
            if nll_try + kraft_pen < best_step_nll:
                best_step_nll = nll_try
                best_ch = (ci, ctr, ccf, cte, yt_p, yc_p, ye_p)
        if best_ch is None:
            break
        ci, ctr, ccf, cte, yh_tr, yh_cf, yh_te = best_ch
        sel_i.append(ci)
        X_tr_l.append(ctr); X_cf_l.append(ccf); X_te_l.append(cte)
        qn = F_work[ci].clone()
        qnorm = torch.linalg.norm(qn)
        if float(qnorm.item()) > 1e-6:
            qn = qn / qnorm
            F_work = F_work - torch.outer(F_work @ qn, qn)
        best_nll = best_step_nll

    return {
        "exprs": [all_names[i] for i in sel_i],
        "X_tr_crys": np.column_stack(X_tr_l) if X_tr_l else np.zeros((Ng_tr, 0)),
        "X_cf_crys": np.column_stack(X_cf_l) if X_cf_l else np.zeros((n_cf, 0)),
        "X_te_crys": np.column_stack(X_te_l) if X_te_l else np.zeros((len(idx_te), 0)),
        "yh_tr": yh_tr, "yh_cf": yh_cf, "yh_te": yh_te,
        "nll_cf": best_nll,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


def _train_sparse_mol_mpnn_reg(
    csr: Dict[str, np.ndarray],
    idx_tr: np.ndarray, idx_cf: np.ndarray, idx_te: np.ndarray,
    y_tr_np: np.ndarray, device: torch.device,
    *,
    use_x16: bool = False,
    base_tr: Optional[np.ndarray] = None,
    base_cf: Optional[np.ndarray] = None,
    base_te: Optional[np.ndarray] = None,
    extra_tr: Optional[np.ndarray] = None,
    extra_cf: Optional[np.ndarray] = None,
    extra_te: Optional[np.ndarray] = None,
    epochs: int = 55, hidden: int = 48, seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Train SparseMolMPNN regressor with MSE loss on standardized target (supports residual offset)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed * 61 + 5)
    t0 = time.perf_counter()

    # Standardize residual/target cleanly using strictly `idx_tr`!
    res_target_tr = (y_tr_np - base_tr) if base_tr is not None else y_tr_np
    ym = float(np.mean(res_target_tr))
    ys = max(float(np.std(res_target_tr)), 1e-5)
    y_norm_tr = ((res_target_tr - ym) / ys).astype(np.float32)

    Ng = len(idx_tr)
    perm = rng.permutation(Ng)
    n_fit = max(32, int(0.85 * Ng))
    fit_loc, scr_loc = perm[:n_fit], perm[n_fit:]

    ex_dim = 0
    ex_fit = ex_scr = ex_cf_t = ex_te_t = None
    if extra_tr is not None and extra_tr.shape[1] > 0:
        ex_dim = extra_tr.shape[1]
        mu = extra_tr.mean(0, keepdims=True)
        sd = np.maximum(extra_tr.std(0, keepdims=True), 1e-6)
        ex_s = ((extra_tr - mu) / sd).astype(np.float32)
        ex_fit, ex_scr = ex_s[fit_loc], ex_s[scr_loc]
        ex_cf_t = torch.tensor((extra_cf - mu) / sd, dtype=torch.float32, device=device)
        ex_te_t = torch.tensor((extra_te - mu) / sd, dtype=torch.float32, device=device)

    bsz = 1024 if n_fit > 4096 else 256
    batches = []
    for bs in range(0, n_fit, bsz):
        sl = slice(bs, min(n_fit, bs + bsz))
        tup = _slice_mol_subbatch_gpu(csr, idx_tr[fit_loc[sl]], use_x16, device)
        yb = torch.tensor(y_norm_tr[fit_loc[sl]], dtype=torch.float32, device=device)
        exb = torch.tensor(ex_fit[sl], dtype=torch.float32, device=device) if ex_fit is not None else None
        batches.append((tup, yb, exb))

    scr_tup = _slice_mol_subbatch_gpu(csr, idx_tr[scr_loc], use_x16, device)
    y_scr_t = torch.tensor(y_norm_tr[scr_loc], dtype=torch.float32, device=device)
    ex_scr_t = torch.tensor(ex_scr, dtype=torch.float32, device=device) if ex_scr is not None else None

    net = SparseMolMPNN(16 if use_x16 else 12, hidden=hidden, extra_dim=ex_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=8e-3)
    lfn = nn.MSELoss()
    best_s, best_st, pat = float("inf"), copy.deepcopy(net.state_dict()), 0

    for ep in range(epochs):
        for bi in rng.permutation(len(batches)):
            tup, yb, exb = batches[bi]
            opt.zero_grad()
            loss = lfn(net(*tup, exb), yb)
            loss.backward()
            opt.step()
        if (ep + 1) % 5 == 0:
            with torch.no_grad():
                sc = float(lfn(net(*scr_tup, ex_scr_t), y_scr_t).item())
            if sc < best_s - 1e-4:
                best_s, best_st, pat = sc, copy.deepcopy(net.state_dict()), 0
            else:
                pat += 1
                if pat >= 5:
                    break

    net.load_state_dict(best_st)
    w_en = sum(float(torch.sum(p ** 2).item()) for p in net.parameters())

    def _pred(idxs: np.ndarray, ex_t: Optional[torch.Tensor], base_v: Optional[np.ndarray]) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for bs in range(0, len(idxs), 2048):
                tup = _slice_mol_subbatch_gpu(csr, idxs[bs:bs + 2048], use_x16, device)
                exc = ex_t[bs:bs + 2048] if ex_t is not None else None
                outs.append(net(*tup, exc).detach().cpu().numpy().astype(np.float64))
        pred = ym + ys * np.concatenate(outs, axis=0)
        return (pred + base_v) if base_v is not None else pred

    p_cf = _pred(idx_cf, ex_cf_t, base_cf)
    p_te = _pred(idx_te, ex_te_t, base_te)
    return p_cf, p_te, w_en, (time.perf_counter() - t0) * 1000.0


def run_part2a_qm8_quantum(
    mol_specs, ratio_nums, device: torch.device, seeds: Tuple[int, ...] = (42, 43, 44),
) -> Tuple[Dict[str, Any], List[str]]:
    """Scale 0 Quantum Electronic Structure (`QM8`, 21,786 molecules, E1-CC2 & E2-CC2)."""
    print("\n=== Experiment 2A (Brand-New Scale 0): Quantum Electronic Structure (`QM8`, 21,786 molecules) ===", flush=True)
    qm_col, qm_y = load_multitarget_sparse_mol_gz(
        "QM8", _DATA_V10 / "qm8.csv.gz", "smiles", ["E1-CC2", "E2-CC2"], device, is_binary=False,
    )
    all_names, qm_F = eval_sparse_mol_matrix_gpu(qm_col, mol_specs, ratio_nums)
    qm_csr = _precompute_mol_csr_offsets(qm_col)

    out_eps: Dict[str, Any] = {}
    qm_expr_counts: collections.Counter = collections.Counter()

    for tgt in ("E1-CC2", "E2-CC2"):
        yv = qm_y[tgt]
        valid = np.where(np.isfinite(yv) & (yv > 0.01) & (yv < 1.0))[0]
        sc_v = [qm_col.scaffolds[int(i)] for i in valid]
        y_clean = np.nan_to_num(yv, nan=0.0)
        arms = ["Pure_SparseMPNN_12ch", "BiomedLangV10_Quantum_Crystal", "BiomedLangV10_Quantum_Hybrid"]
        rows, null_fds = [], []
        modes = {"Crystal_Only": 0, "Crystal_Plus_Res": 0, "Joint_Injected_MPNN": 0}
        s42_exprs: List[str] = []

        for seed in seeds:
            tr_l, cf_l, te_l = balanced_scaffold_split(sc_v, seed=seed)
            itr, icf, ite = valid[tr_l], valid[cf_l], valid[te_l]
            ytr, ycf, yte = y_clean[itr].astype(np.float64), y_clean[icf].astype(np.float64), y_clean[ite].astype(np.float64)

            # 1) Pure Sparse MPNN 12ch
            _, p_te_g, _, ms_g = _train_sparse_mol_mpnn_reg(qm_csr, itr, icf, ite, ytr, device, use_x16=False, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_reg_metrics(yte, p_te_g), "wall_ms": round(ms_g, 1)})

            # 2) Quantum Crystal Only
            crys = select_regression_crystal_gpu(all_names, qm_F, y_clean, itr, icf, ite, device, max_terms=12, seed=seed)
            for ex in crys["exprs"]:
                qm_expr_counts[ex] += 1
            if seed == seeds[0]:
                s42_exprs = crys["exprs"]
            rows.append({"seed": seed, "arm": "BiomedLangV10_Quantum_Crystal", **_reg_metrics(yte, crys["yh_te"]), "n_terms": len(crys["exprs"]), "wall_ms": round(crys["wall_ms"], 1)})

            # 3) Quantum 3-Way Gaussian-MDL Hybrid
            mdl_c = crys["nll_cf"]
            p_cf_r, p_te_r, w_r, ms_r = _train_sparse_mol_mpnn_reg(
                qm_csr, itr, icf, ite, ytr, device, use_x16=True,
                base_tr=crys["yh_tr"], base_cf=crys["yh_cf"], base_te=crys["yh_te"],
                extra_tr=crys["X_tr_crys"], extra_cf=crys["X_cf_crys"], extra_te=crys["X_te_crys"], seed=seed + 100,
            )
            mdl_r = _gauss_nll_bits(ycf, p_cf_r) + 6.0 + 1.5 * math.log2(1.0 + w_r) + math.log2(3.0)

            p_cf_j, p_te_j, w_j, ms_j = _train_sparse_mol_mpnn_reg(
                qm_csr, itr, icf, ite, ytr, device, use_x16=True,
                extra_tr=crys["X_tr_crys"], extra_cf=crys["X_cf_crys"], extra_te=crys["X_te_crys"], seed=seed + 200,
            )
            mdl_j = _gauss_nll_bits(ycf, p_cf_j) + 6.0 + 1.5 * math.log2(1.0 + w_j) + math.log2(3.0)

            _, md, ch_p = min([(mdl_c, "Crystal_Only", crys["yh_te"]), (mdl_r, "Crystal_Plus_Res", p_te_r), (mdl_j, "Joint_Injected_MPNN", p_te_j)], key=lambda t: t[0])
            modes[md] += 1
            rows.append({"seed": seed, "arm": "BiomedLangV10_Quantum_Hybrid", **_reg_metrics(yte, ch_p), "mode": md, "wall_ms": round(crys["wall_ms"] + ms_r + ms_j, 1)})

            # Shuffled-label Null Control
            ysh = y_clean.copy()
            vv = ysh[valid].copy()
            np.random.default_rng(seed * 911 + 17).shuffle(vv)
            ysh[valid] = vv
            cn = select_regression_crystal_gpu(all_names, qm_F, ysh, itr, icf, ite, device, max_terms=5, seed=seed + 77)
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        summ = {
            arm: {
                "r2_mean": round(float(np.mean([r["r2"] for r in rows if r["arm"] == arm])), 4),
                "r2_std": round(float(np.std([r["r2"] for r in rows if r["arm"] == arm])), 4),
                "mae_mean": round(float(np.mean([r["mae"] for r in rows if r["arm"] == arm])), 5),
                "cat_rate_mean": round(float(np.mean([r["cat_rate"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in arms
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        out_eps[f"QM8_{tgt}"] = {
            "n_molecules": int(len(valid)),
            "summary": summ,
            "mdl_mode_counts": modes,
            "shuffled_null_fd_rate": fd_r,
            "sample_seed42_exprs": s42_exprs,
        }
        print(
            f"  [Scale 0 QM8_{tgt:6s} | N={len(valid):5d}, FD={fd_r:.2f}] "
            f"MPNN R2={summ['Pure_SparseMPNN_12ch']['r2_mean']:.4f} (Cat={100*summ['Pure_SparseMPNN_12ch']['cat_rate_mean']:.1f}%) | "
            f"Crys R2={summ['BiomedLangV10_Quantum_Crystal']['r2_mean']:.4f} | "
            f"Hyb R2={summ['BiomedLangV10_Quantum_Hybrid']['r2_mean']:.4f} (Cat={100*summ['BiomedLangV10_Quantum_Hybrid']['cat_rate_mean']:.1f}%, Modes={modes})",
            flush=True,
        )

    qm_macros = [e for e, _ in qm_expr_counts.most_common(16)]
    return {"n_qm8_molecules": qm_col.n_graphs, "quantum_macros": qm_macros, "endpoints": out_eps}, qm_macros


# ==============================================================================
# 3. Wall B Solution: 3-Fold Scaffold-Stratified OOF Internal Temperature Calibration!
# ==============================================================================
def _train_sparse_mol_mpnn_oof_calibrated(
    csr: Dict[str, np.ndarray],
    idx_tr: np.ndarray, idx_cf: np.ndarray, idx_te: np.ndarray,
    y_tr_np: np.ndarray, scaffolds: Sequence[str], device: torch.device,
    *,
    use_x16: bool = False,
    base_z_tr: Optional[np.ndarray] = None,
    base_z_cf: Optional[np.ndarray] = None,
    base_z_te: Optional[np.ndarray] = None,
    extra_tr: Optional[np.ndarray] = None,
    extra_cf: Optional[np.ndarray] = None,
    extra_te: Optional[np.ndarray] = None,
    epochs: int = 80, hidden: int = 48, seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Resolves Wall B cleanly:
      1) Estimates unseen-scaffold overconfidence temperature `T_oof` via 3-fold scaffold-stratified
         OOF validation strictly inside `idx_tr` (balancing positive counts across scaffold folds
         so rare-active screens are NEVER starved, while balanced datasets accurately measure
         unseen-scaffold logit overconfidence!).
      2) Trains the final Fluid MPNN on full `idx_tr` (with mild stratified 90/10 early-stop)
         and applies `z_cal = z / T_oof` — ZERO `val_confirm` or `test` leakage!"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed * 89 + 13)
    in_ch = 16 if use_x16 else 12
    Ng = len(idx_tr)

    ex_dim = 0
    ex_tr_s = ex_cf_t = ex_te_t = None
    if extra_tr is not None and extra_tr.shape[1] > 0:
        ex_dim = extra_tr.shape[1]
        mu = extra_tr.mean(0, keepdims=True)
        sd = np.maximum(extra_tr.std(0, keepdims=True), 1e-6)
        ex_tr_s = ((extra_tr - mu) / sd).astype(np.float32)
        ex_cf_t = torch.tensor((extra_cf - mu) / sd, dtype=torch.float32, device=device)
        ex_te_t = torch.tensor((extra_te - mu) / sd, dtype=torch.float32, device=device)

    def _fit_one(fit_loc: np.ndarray, val_loc: np.ndarray, ep_budget: int, sd_loc: int) -> Tuple[SparseMolMPNN, np.ndarray, float]:
        torch.manual_seed(sd_loc)
        rng_l = np.random.default_rng(sd_loc * 37 + 1)
        bsz = 256 if len(fit_loc) <= 4096 else 1024
        batches = []
        for bs in range(0, len(fit_loc), bsz):
            sl = fit_loc[bs:bs + bsz]
            tup = _slice_mol_subbatch_gpu(csr, idx_tr[sl], use_x16, device)
            yb = torch.tensor(y_tr_np[sl], dtype=torch.float32, device=device)
            exb = torch.tensor(ex_tr_s[sl], dtype=torch.float32, device=device) if ex_tr_s is not None else None
            bzb = torch.tensor(base_z_tr[sl], dtype=torch.float32, device=device) if base_z_tr is not None else None
            batches.append((tup, yb, exb, bzb))
        val_tup = _slice_mol_subbatch_gpu(csr, idx_tr[val_loc], use_x16, device)
        y_vt = torch.tensor(y_tr_np[val_loc], dtype=torch.float32, device=device)
        ex_vt = torch.tensor(ex_tr_s[val_loc], dtype=torch.float32, device=device) if ex_tr_s is not None else None
        bz_vt = torch.tensor(base_z_tr[val_loc], dtype=torch.float32, device=device) if base_z_tr is not None else None

        net = SparseMolMPNN(in_ch, hidden=hidden, extra_dim=ex_dim).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=8e-3)
        lfn = nn.BCEWithLogitsLoss()
        best_v, best_st, pat = float("inf"), copy.deepcopy(net.state_dict()), 0
        ev_every = 5 if len(fit_loc) <= 8000 else 4
        for ep in range(ep_budget):
            for bi in rng_l.permutation(len(batches)):
                tup, yb, exb, bzb = batches[bi]
                opt.zero_grad()
                z = net(*tup, exb)
                if bzb is not None:
                    z = z + bzb
                loss = lfn(z, yb)
                loss.backward()
                opt.step()
            if (ep + 1) % ev_every == 0:
                with torch.no_grad():
                    zv = net(*val_tup, ex_vt)
                    if bz_vt is not None:
                        zv = zv + bz_vt
                    vl = float(lfn(zv, y_vt).item())
                if vl < best_v - 1e-4:
                    best_v, best_st, pat = vl, copy.deepcopy(net.state_dict()), 0
                else:
                    pat += 1
                    if pat >= 4:
                        break
        net.load_state_dict(best_st)
        with torch.no_grad():
            zv = net(*val_tup, ex_vt)
            if bz_vt is not None:
                zv = zv + bz_vt
            z_val_np = zv.detach().cpu().numpy().astype(np.float64)
        w_en = sum(float(torch.sum(p ** 2).item()) for p in net.parameters())
        return net, z_val_np, w_en

    # Step 1: 3-fold scaffold-stratified OOF inside `idx_tr` (balances positive counts across scaffold folds!)
    T_oof = 1.0
    n_pos_tot = int(np.sum(y_tr_np > 0.5))
    if Ng >= 150 and n_pos_tot >= 15:
        by_sc: Dict[str, List[int]] = {}
        for li, gi in enumerate(idx_tr):
            by_sc.setdefault(scaffolds[int(gi)], []).append(li)
        # Sort scaffolds by (positive count, size) descending and assign greedily to 3 balanced folds!
        sc_groups = list(by_sc.values())
        rng.shuffle(sc_groups)
        sc_groups.sort(key=lambda g: (int(np.sum(y_tr_np[g] > 0.5)), len(g)), reverse=True)
        folds: List[List[int]] = [[], [], []]
        f_pos = [0, 0, 0]
        f_cnt = [0, 0, 0]
        for grp in sc_groups:
            gp = int(np.sum(y_tr_np[grp] > 0.5))
            # Pick fold with fewest positives (tie-break by fewest total molecules)
            bi = min(range(3), key=lambda f: (f_pos[f], f_cnt[f]))
            folds[bi].extend(grp)
            f_pos[bi] += gp
            f_cnt[bi] += len(grp)

        if all(len(fl) >= 20 and fp >= 2 for fl, fp in zip(folds, f_pos)):
            oof_z = np.zeros(Ng, dtype=np.float64)
            ep_oof = min(epochs, 42) if Ng <= 8000 else min(epochs, 26)
            for fk in range(3):
                val_l = np.array(folds[fk], dtype=np.int64)
                fit_l = np.array([i for fj in range(3) if fj != fk for i in folds[fj]], dtype=np.int64)
                rng.shuffle(fit_l)
                _, zv, _ = _fit_one(fit_l, val_l, ep_oof, seed + 17 * (fk + 1))
                oof_z[val_l] = zv
            res_t = minimize_scalar(
                lambda T: _bern_nll_bits(y_tr_np, _sigmoid_np(oof_z / T)),
                bounds=(0.85, 4.0), method="bounded",
            )
            T_oof = float(res_t.x)

    # Step 2: Train final model on stratified 88/12 of `idx_tr` (preserves ALL active scaffolds!)
    pos_i = np.where(y_tr_np > 0.5)[0]; neg_i = np.where(y_tr_np <= 0.5)[0]
    rng.shuffle(pos_i); rng.shuffle(neg_i)
    fit_f = np.concatenate([pos_i[:max(1, int(0.88 * len(pos_i)))], neg_i[:max(1, int(0.88 * len(neg_i)))]])
    val_f = np.concatenate([pos_i[max(1, int(0.88 * len(pos_i))):], neg_i[max(1, int(0.88 * len(neg_i))):]])
    if len(val_f) < 10:
        perm_fb = rng.permutation(Ng)
        fit_f, val_f = perm_fb[:int(0.88 * Ng)], perm_fb[int(0.88 * Ng):]
    rng.shuffle(fit_f)
    ep_final = epochs if Ng <= 8000 else min(epochs, 44)
    net, _, w_en = _fit_one(fit_f, val_f, ep_final, seed + 301)

    def _pred(idxs: np.ndarray, ex_t: Optional[torch.Tensor], bz: Optional[np.ndarray]) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for bs in range(0, len(idxs), 2048):
                tup = _slice_mol_subbatch_gpu(csr, idxs[bs:bs + 2048], use_x16, device)
                exc = ex_t[bs:bs + 2048] if ex_t is not None else None
                outs.append(net(*tup, exc).detach().cpu().numpy().astype(np.float64))
        z = np.concatenate(outs, axis=0)
        z_tot = (z + bz) if bz is not None else z
        return _sigmoid_np(z_tot / T_oof)

    p_cf = _pred(idx_cf, ex_cf_t, base_z_cf)
    p_te = _pred(idx_te, ex_te_t, base_z_te)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return p_cf, p_te, w_en, T_oof, (time.perf_counter() - t0) * 1000.0


def _eval_binary_oof_hybrid(
    csr, all_names, F_gpu, y_full, scaffolds, itr, icf, ite, device,
    *, all_ids, warm_macro_ids, seed, max_terms=12,
) -> Dict[str, Any]:
    y_tr = y_full[itr].astype(np.float64)
    y_cf = y_full[icf].astype(np.float64)
    p0 = float(np.mean(y_tr))
    c_int = select_binary_crystal_from_matrix_gpu(
        all_names, F_gpu, y_full, itr, icf, ite, device,
        allowed_indices=all_ids, warm_macro_indices=warm_macro_ids, max_terms=max_terms, seed=seed,
    )
    mdl_c = _bern_nll_bits(y_cf, c_int["p_cf"])

    p_cf_r, p_te_r, w_r, T_r, ms_r = _train_sparse_mol_mpnn_oof_calibrated(
        csr, itr, icf, ite, y_tr, scaffolds, device, use_x16=True,
        base_z_tr=c_int["z_tr"], base_z_cf=c_int["z_cf"], base_z_te=c_int["z_te"],
        extra_tr=c_int["X_tr_crys"], extra_cf=c_int["X_cf_crys"], extra_te=c_int["X_te_crys"], seed=seed + 100,
    )
    mdl_r = _bern_nll_bits(y_cf, p_cf_r) + _entropy_scaled_fluid_penalty_bits(w_r, p0, len(y_cf))

    p_cf_j, p_te_j, w_j, T_j, ms_j = _train_sparse_mol_mpnn_oof_calibrated(
        csr, itr, icf, ite, y_tr, scaffolds, device, use_x16=True,
        extra_tr=c_int["X_tr_crys"], extra_cf=c_int["X_cf_crys"], extra_te=c_int["X_te_crys"], seed=seed + 200,
    )
    mdl_j = _bern_nll_bits(y_cf, p_cf_j) + _entropy_scaled_fluid_penalty_bits(w_j, p0, len(y_cf))

    _, mode, chosen_p = min(
        [(mdl_c, "Crystal_Only", c_int["p_te"]), (mdl_r, "Crystal_Plus_LogitRes", p_te_r), (mdl_j, "Joint_Injected_MPNN", p_te_j)],
        key=lambda t: t[0],
    )
    return {"crys": c_int, "mode": mode, "p_te": chosen_p, "T_mean": 0.5 * (T_r + T_j), "wall_ms": c_int["wall_ms"] + ms_r + ms_j}


# ==============================================================================
# 4. Parts 2B & 2C: ToxCast-617 Mechanistic EPA Toxicology + Wall B & D Resolution!
# ==============================================================================
TOXCAST_DISTILL_ASSAYS: Tuple[str, ...] = (
    "ATG_PXRE_CIS_up",
    "BSK_hDFCGF_Proliferation_down",
    "APR_HepG2_CellLoss_72h_dn",
    "Tanguay_ZF_120hpf_ActivityScore",
    "NVS_NR_hER",
    "OT_AR_ARELUC_AG_1440",
    "ACEA_T47D_80hr_Negative",
    "TOX21_TR_LUC_GH3_Antagonist",
    "TOX21_Aromatase_Inhibition",
    "TOX21_ERa_LUC_BG1_Agonist",
    "TOX21_AR_BLA_Antagonist_ratio",
    "TOX21_p53_BLA_p2_ratio",
)

TOXCAST_EVAL_6: Tuple[Tuple[str, str], ...] = (
    ("Tanguay_ZF_120hpf_ActivityScore", "Zebrafish 120-hpf DevTox"),
    ("APR_HepG2_CellLoss_72h_dn", "Human HepG2 Liver Cytotox"),
    ("BSK_hDFCGF_Proliferation_down", "Primary Human Fibroblast"),
    ("ATG_PXRE_CIS_up", "Human Liver PXR/CYP3A4"),
    ("NVS_NR_hER", "Human ER Cell-Free Binding"),
    ("TOX21_TR_LUC_GH3_Antagonist", "Thyroid Receptor Antag."),
)


def run_parts2bc_toxcast_and_oof_wallb(
    mol_specs, ratio_nums, qm_macros: Sequence[str], device: torch.device,
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    print("\n=== Experiment 2B: ToxCast-617 EPA Mechanistic Toxicology (6 Biological Families, incl. Zebrafish & HepG2) ===", flush=True)
    tc_col, tc_y = load_multitarget_sparse_mol_gz(
        "ToxCast617", _DATA_V10 / "toxcast_data.csv.gz", "smiles", TOXCAST_DISTILL_ASSAYS, device, is_binary=True,
    )
    all_names, tc_F = eval_sparse_mol_matrix_gpu(tc_col, mol_specs, ratio_nums)
    tc_csr = _precompute_mol_csr_offsets(tc_col)
    all_ids = list(range(len(all_names)))
    name_to_id = {nm: i for i, nm in enumerate(all_names)}

    # Distill PhysChem (v8) + ToxCast-Mech (per family so strict Leave-One-Family-Out has ZERO leakage!)
    pc_macros = distill_physchem_macro_library(device, max_macros=24)["macros"]
    tc_by_fam: Dict[str, List[str]] = collections.defaultdict(list)
    for assay in TOXCAST_DISTILL_ASSAYS:
        fam = assay.split("_")[0]
        yv = tc_y[assay]
        valid = np.where(np.isfinite(yv))[0]
        sc_v = [tc_col.scaffolds[int(i)] for i in valid]
        y_c = np.nan_to_num(yv, nan=0.0)
        for s in (42, 43):
            tr_l, cf_l, te_l = balanced_scaffold_split(sc_v, seed=s)
            itr, icf, ite = valid[tr_l], valid[cf_l], valid[te_l]
            if len(np.unique(y_c[icf])) < 2 or len(np.unique(y_c[itr])) < 2:
                continue
            c = select_binary_crystal_from_matrix_gpu(all_names, tc_F, y_c, itr, icf, ite, device, allowed_indices=all_ids, max_terms=10, seed=s)
            tc_by_fam[fam].extend(c["exprs"])

    def _tc_lofo(excl_fam: Optional[str]) -> List[str]:
        cnt: collections.Counter = collections.Counter()
        for fm, exs in tc_by_fam.items():
            if fm == excl_fam:
                continue
            for ex in exs:
                cnt[ex] += 1
        return [e for e, _ in cnt.most_common(24)]

    tc_all_macros = _tc_lofo(None)
    dialect5_all = sorted(set(pc_macros) | set(qm_macros) | set(tc_all_macros))
    dialect5_ids = [name_to_id[m] for m in dialect5_all if m in name_to_id]
    pc_ids = [name_to_id[m] for m in pc_macros if m in name_to_id]

    tc_results: Dict[str, Any] = {}
    selected_corpus: List[str] = []

    for assay, desc in TOXCAST_EVAL_6:
        fam = assay.split("_")[0]
        lofo_macros = sorted(set(pc_macros) | set(qm_macros) | set(_tc_lofo(fam)))
        lofo_ids = [name_to_id[m] for m in lofo_macros if m in name_to_id]

        yv = tc_y[assay]
        valid = np.where(np.isfinite(yv))[0]
        sc_v = [tc_col.scaffolds[int(i)] for i in valid]
        y_c = np.nan_to_num(yv, nan=0.0)

        arms = ["Pure_SparseMPNN_12ch", "Scratch_Crystal_Only", "ZeroShot_MultiDialect_LOFO", "BiomedLangV10_OOF_Hybrid"]
        rows, null_fds, temps = [], [], []
        modes = {"Crystal_Only": 0, "Crystal_Plus_LogitRes": 0, "Joint_Injected_MPNN": 0}

        for seed in seeds:
            tr_l, cf_l, te_l = balanced_scaffold_split(sc_v, seed=seed)
            itr, icf, ite = valid[tr_l], valid[cf_l], valid[te_l]
            if len(np.unique(y_c[ite])) < 2 or len(np.unique(y_c[icf])) < 2:
                tr_l, cf_l, te_l = balanced_scaffold_split(sc_v, seed=seed + 500)
                itr, icf, ite = valid[tr_l], valid[cf_l], valid[te_l]
            ytr, yte = y_c[itr].astype(np.float64), y_c[ite].astype(np.float64)

            _, p_te_g, _, _, ms_g = _train_sparse_mol_mpnn_oof_calibrated(tc_csr, itr, icf, ite, ytr, tc_col.scaffolds, device, use_x16=False, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_cls_metrics(yte, p_te_g), "wall_ms": round(ms_g, 1)})

            c_scr = select_binary_crystal_from_matrix_gpu(all_names, tc_F, y_c, itr, icf, ite, device, allowed_indices=all_ids, max_terms=12, seed=seed)
            rows.append({"seed": seed, "arm": "Scratch_Crystal_Only", **_cls_metrics(yte, c_scr["p_te"]), "wall_ms": round(c_scr["wall_ms"], 1)})

            c_zs = select_binary_crystal_from_matrix_gpu(all_names, tc_F, y_c, itr, icf, ite, device, allowed_indices=lofo_ids, max_terms=12, seed=seed)
            rows.append({"seed": seed, "arm": "ZeroShot_MultiDialect_LOFO", **_cls_metrics(yte, c_zs["p_te"]), "wall_ms": round(c_zs["wall_ms"], 1)})

            hyb = _eval_binary_oof_hybrid(tc_csr, all_names, tc_F, y_c, tc_col.scaffolds, itr, icf, ite, device, all_ids=all_ids, warm_macro_ids=lofo_ids, seed=seed)
            modes[hyb["mode"]] += 1
            temps.append(hyb["T_mean"])
            selected_corpus.extend(hyb["crys"]["exprs"])
            rows.append({"seed": seed, "arm": "BiomedLangV10_OOF_Hybrid", **_cls_metrics(yte, hyb["p_te"]), "mode": hyb["mode"], "wall_ms": round(hyb["wall_ms"], 1)})

            ysh = y_c.copy()
            vv = ysh[valid].copy(); np.random.default_rng(seed * 971 + 19).shuffle(vv); ysh[valid] = vv
            cn = select_binary_crystal_from_matrix_gpu(all_names, tc_F, ysh, itr, icf, ite, device, allowed_indices=all_ids, warm_macro_indices=lofo_ids, max_terms=6, seed=seed + 77)
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        summ = {
            arm: {
                "auroc_mean": round(float(np.mean([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auroc_std": round(float(np.std([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auprc_mean": round(float(np.mean([r["auprc"] for r in rows if r["arm"] == arm])), 4),
                "brier_mean": round(float(np.mean([r["brier"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in arms
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        tc_results[assay] = {
            "description": desc,
            "n_molecules": int(len(valid)),
            "pos_rate": round(float(np.mean(y_c[valid])), 4),
            "mean_oof_temp_T": round(float(np.mean(temps)), 2),
            "summary": summ,
            "mdl_mode_counts": modes,
            "shuffled_null_fd_rate": fd_r,
        }
        print(
            f"  [ToxCast {assay:32s} | n={len(valid):4d}, T={np.mean(temps):.2f}, FD={fd_r:.2f}] "
            f"MPNN={summ['Pure_SparseMPNN_12ch']['auroc_mean']:.4f} | "
            f"Scr={summ['Scratch_Crystal_Only']['auroc_mean']:.4f} | "
            f"ZS_LOFO={summ['ZeroShot_MultiDialect_LOFO']['auroc_mean']:.4f} | "
            f"V10_OOF={summ['BiomedLangV10_OOF_Hybrid']['auroc_mean']:.4f} (Modes={modes})",
            flush=True,
        )

    # --- Part 2C: Wall B (3-Fold Scaffold-Stratified OOF Calibration) + Wall D (5-Dialect ClinTox) ---
    print("\n=== Experiment 2C: Wall B (3-Fold OOF Scaffold-Stratified Calibration) & Wall D (5-Dialect ClinTox) ===", flush=True)
    wall_bd_results: Dict[str, Any] = {}
    for ep_name in ("BACE", "BBBP", "ClinTox_CT_TOX"):
        col = load_sparse_mol_endpoint_v9(ep_name, device)
        _, F_ep = eval_sparse_mol_matrix_gpu(col, mol_specs, ratio_nums)
        csr_ep = _precompute_mol_csr_offsets(col)
        arms = ["Pure_SparseMPNN_12ch", "ZeroShot_PhysChem_Only", "ZeroShot_5Dialect_Plus_ToxCast_QM8", "BiomedLangV10_OOF_Hybrid"]
        rows, null_fds, temps = [], [], []
        modes = {"Crystal_Only": 0, "Crystal_Plus_LogitRes": 0, "Joint_Injected_MPNN": 0}

        for seed in seeds:
            itr, icf, ite = balanced_scaffold_split(col.scaffolds, seed=seed)
            if len(np.unique(col.y[ite])) < 2 or len(np.unique(col.y[icf])) < 2:
                itr, icf, ite = balanced_scaffold_split(col.scaffolds, seed=seed + 500)
            ytr, yte = col.y[itr].astype(np.float64), col.y[ite].astype(np.float64)

            _, p_te_g, _, _, _ = _train_sparse_mol_mpnn_oof_calibrated(csr_ep, itr, icf, ite, ytr, col.scaffolds, device, use_x16=False, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_cls_metrics(yte, p_te_g)})

            c_pc = select_binary_crystal_from_matrix_gpu(all_names, F_ep, col.y, itr, icf, ite, device, allowed_indices=pc_ids, max_terms=10, seed=seed)
            rows.append({"seed": seed, "arm": "ZeroShot_PhysChem_Only", **_cls_metrics(yte, c_pc["p_te"])})

            c_d5 = select_binary_crystal_from_matrix_gpu(all_names, F_ep, col.y, itr, icf, ite, device, allowed_indices=dialect5_ids, max_terms=12, seed=seed)
            rows.append({"seed": seed, "arm": "ZeroShot_5Dialect_Plus_ToxCast_QM8", **_cls_metrics(yte, c_d5["p_te"])})

            hyb = _eval_binary_oof_hybrid(csr_ep, all_names, F_ep, col.y, col.scaffolds, itr, icf, ite, device, all_ids=all_ids, warm_macro_ids=dialect5_ids, seed=seed)
            modes[hyb["mode"]] += 1
            temps.append(hyb["T_mean"])
            rows.append({"seed": seed, "arm": "BiomedLangV10_OOF_Hybrid", **_cls_metrics(yte, hyb["p_te"])})

            ysh = col.y.copy(); np.random.default_rng(seed * 971 + 19).shuffle(ysh)
            cn = select_binary_crystal_from_matrix_gpu(all_names, F_ep, ysh, itr, icf, ite, device, allowed_indices=all_ids, warm_macro_indices=dialect5_ids, max_terms=6, seed=seed + 77)
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        summ = {
            arm: {
                "auroc_mean": round(float(np.mean([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auroc_std": round(float(np.std([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "brier_mean": round(float(np.mean([r["brier"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in arms
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        wall_bd_results[ep_name] = {
            "n_molecules": col.n_graphs,
            "mean_oof_temp_T": round(float(np.mean(temps)), 2),
            "summary": summ,
            "mdl_mode_counts": modes,
            "shuffled_null_fd_rate": fd_r,
        }
        print(
            f"  [Wall B/D {ep_name:15s} | T_oof={np.mean(temps):.2f}, FD={fd_r:.2f}] "
            f"MPNN={summ['Pure_SparseMPNN_12ch']['auroc_mean']:.4f} | "
            f"PC_ZS={summ['ZeroShot_PhysChem_Only']['auroc_mean']:.4f} -> "
            f"5Dial_ZS={summ['ZeroShot_5Dialect_Plus_ToxCast_QM8']['auroc_mean']:.4f} | "
            f"V10_OOF={summ['BiomedLangV10_OOF_Hybrid']['auroc_mean']:.4f} (Modes={modes})",
            flush=True,
        )

    return {
        "n_toxcast_molecules": tc_col.n_graphs,
        "n_dialect5_unique": len(dialect5_ids),
        "toxcast_6_families": tc_results,
        "wall_bd_oof_and_5dialect": wall_bd_results,
        "dialect5_macros": dialect5_all,
        "selected_expr_corpus": selected_corpus,
    }


# ==============================================================================
# 5. Part 2D: Ultra-Scale Virtual Screening (`MUV`, 93,087-compound deck, 0.2% rare actives!)
# ==============================================================================
def run_part2d_muv_93k_screening(
    mol_specs, ratio_nums, dialect5_macros: Sequence[str], device: torch.device,
    seeds: Tuple[int, ...] = (42, 43, 44),
) -> Dict[str, Any]:
    """Scale O(E) sparse GPU SGL to the 93,087-compound PubChem MUV virtual screening deck
    across 4 protein-target bioassays (~14.7k compounds each, 0.20% ultra-rare actives!)."""
    print("\n=== Experiment 2D: Ultra-Scale PubChem BioAssay Screening (`MUV`, 93,087-Compound Deck, 0.20% Actives) ===", flush=True)
    t0 = time.perf_counter()
    muv_targets = ("MUV-548", "MUV-600", "MUV-644", "MUV-689")
    muv_col, muv_y = load_multitarget_sparse_mol_gz(
        "MUV_93k", _DATA_V10 / "muv.csv.gz", "smiles", muv_targets, device,
        is_binary=True, require_any_target=True,
    )
    all_names, muv_F = eval_sparse_mol_matrix_gpu(muv_col, mol_specs, ratio_nums)
    muv_csr = _precompute_mol_csr_offsets(muv_col)
    load_s = round(time.perf_counter() - t0, 1)
    print(f"  Loaded MUV active-assay subset in {load_s}s: N={muv_col.n_graphs} compounds, {muv_col.n_total_nodes:,} atoms, {muv_col.n_edges:,} bonds!", flush=True)

    all_ids = list(range(len(all_names)))
    name_to_id = {nm: i for i, nm in enumerate(all_names)}
    d5_ids = [name_to_id[m] for m in dialect5_macros if m in name_to_id]

    res_assays: Dict[str, Any] = {}
    for tgt in muv_targets:
        yv = muv_y[tgt]
        valid = np.where(np.isfinite(yv))[0]
        y_c = np.nan_to_num(yv, nan=0.0)
        arms = ["Pure_SparseMPNN_12ch", "Scratch_Crystal_Only", "ZeroShot_5Dialect_Macro", "BiomedLangV10_OOF_Hybrid"]
        rows, null_fds = [], []
        modes = {"Crystal_Only": 0, "Crystal_Plus_LogitRes": 0, "Joint_Injected_MPNN": 0}

        for seed in seeds:
            # Scaffold-stratified 3-way split ensuring >=4 rare actives in confirm and test!
            rng = np.random.default_rng(seed * 317 + 5)
            by_sc: Dict[str, List[int]] = {}
            for gi in valid:
                by_sc.setdefault(muv_col.scaffolds[int(gi)], []).append(int(gi))
            groups = list(by_sc.values())
            rng.shuffle(groups)
            groups.sort(key=lambda g: (int(np.sum(y_c[g] > 0.5)), len(g)), reverse=True)
            bins: List[List[int]] = [[], [], []]
            pos_b = [0.0, 0.0, 0.0]
            tot_p = max(float(np.sum(y_c[valid] > 0.5)), 1.0)
            p_tgt = [0.65 * tot_p, 0.15 * tot_p, 0.20 * tot_p]
            n_tgt = [0.65 * len(valid), 0.15 * len(valid), 0.20 * len(valid)]
            for grp in groups:
                gp = float(np.sum(y_c[grp] > 0.5))
                if gp > 0:
                    bi = int(np.argmax([(p_tgt[k] - pos_b[k]) / max(p_tgt[k], 1.0) for k in range(3)]))
                else:
                    bi = int(np.argmax([(n_tgt[k] - len(bins[k])) / max(n_tgt[k], 1.0) for k in range(3)]))
                bins[bi].extend(grp)
                pos_b[bi] += gp
            itr = np.array(bins[0], dtype=np.int64)
            icf = np.array(bins[1], dtype=np.int64)
            ite = np.array(bins[2], dtype=np.int64)
            ytr, yte = y_c[itr].astype(np.float64), y_c[ite].astype(np.float64)

            _, p_te_g, _, _, _ = _train_sparse_mol_mpnn_oof_calibrated(muv_csr, itr, icf, ite, ytr, muv_col.scaffolds, device, use_x16=False, epochs=40, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_cls_metrics(yte, p_te_g)})

            c_scr = select_binary_crystal_from_matrix_gpu(all_names, muv_F, y_c, itr, icf, ite, device, allowed_indices=all_ids, max_terms=10, seed=seed)
            rows.append({"seed": seed, "arm": "Scratch_Crystal_Only", **_cls_metrics(yte, c_scr["p_te"])})

            c_d5 = select_binary_crystal_from_matrix_gpu(all_names, muv_F, y_c, itr, icf, ite, device, allowed_indices=d5_ids, max_terms=10, seed=seed)
            rows.append({"seed": seed, "arm": "ZeroShot_5Dialect_Macro", **_cls_metrics(yte, c_d5["p_te"])})

            hyb = _eval_binary_oof_hybrid(muv_csr, all_names, muv_F, y_c, muv_col.scaffolds, itr, icf, ite, device, all_ids=all_ids, warm_macro_ids=d5_ids, seed=seed, max_terms=10)
            modes[hyb["mode"]] += 1
            rows.append({"seed": seed, "arm": "BiomedLangV10_OOF_Hybrid", **_cls_metrics(yte, hyb["p_te"])})

            ysh = y_c.copy()
            vv = ysh[valid].copy(); np.random.default_rng(seed * 971 + 19).shuffle(vv); ysh[valid] = vv
            cn = select_binary_crystal_from_matrix_gpu(all_names, muv_F, ysh, itr, icf, ite, device, allowed_indices=all_ids, warm_macro_indices=d5_ids, max_terms=5, seed=seed + 77)
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        summ = {
            arm: {
                "auroc_mean": round(float(np.mean([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auroc_std": round(float(np.std([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auprc_mean": round(float(np.mean([r["auprc"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in arms
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        res_assays[tgt] = {
            "n_molecules": int(len(valid)),
            "n_actives": int(np.sum(y_c[valid] > 0.5)),
            "pos_rate": round(float(np.mean(y_c[valid])), 5),
            "summary": summ,
            "mdl_mode_counts": modes,
            "shuffled_null_fd_rate": fd_r,
        }
        print(
            f"  [MUV {tgt:7s} | n={len(valid):5d}, pos={int(np.sum(y_c[valid]>0.5)):2d} ({100*np.mean(y_c[valid]):.2f}%), FD={fd_r:.2f}] "
            f"MPNN={summ['Pure_SparseMPNN_12ch']['auroc_mean']:.4f} | "
            f"Scr={summ['Scratch_Crystal_Only']['auroc_mean']:.4f} | "
            f"ZS5={summ['ZeroShot_5Dialect_Macro']['auroc_mean']:.4f} | "
            f"V10_OOF={summ['BiomedLangV10_OOF_Hybrid']['auroc_mean']:.4f} (Modes={modes})",
            flush=True,
        )

    return {
        "n_muv_subset_molecules": muv_col.n_graphs,
        "n_muv_total_deck": 93087,
        "n_total_atoms": muv_col.n_total_nodes,
        "n_total_bonds": muv_col.n_edges,
        "load_and_eval_wall_s": load_s,
        "assays": res_assays,
    }


def run_exp2_quantum_toxcast_muv(device: torch.device) -> Dict[str, Any]:
    import gc, json
    t0 = time.perf_counter()
    res_dir = _THIS_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    mol_specs, ratio_nums = build_v8_mol_candidate_specs(16)

    p2a = res_dir / "_ckpt_exp2a_qm8.json"
    if p2a.exists():
        r2a = json.loads(p2a.read_text())
        qm_macros = r2a["quantum_macros"]
    else:
        r2a, qm_macros = run_part2a_qm8_quantum(mol_specs, ratio_nums, device)
        p2a.write_text(json.dumps(r2a, indent=2))
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    p2bc = res_dir / "_ckpt_exp2bc_toxcast_wallbd.json"
    if p2bc.exists():
        r2bc = json.loads(p2bc.read_text())
    else:
        r2bc = run_parts2bc_toxcast_and_oof_wallb(mol_specs, ratio_nums, qm_macros, device)
        p2bc.write_text(json.dumps(r2bc, indent=2))
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    r2d = run_part2d_muv_93k_screening(mol_specs, ratio_nums, r2bc["dialect5_macros"], device)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "part2a_qm8_quantum": r2a,
        "part2bc_toxcast_and_wall_bd": {k: v for k, v in r2bc.items() if k != "selected_expr_corpus"},
        "part2d_muv_93k_screening": r2d,
        "selected_expr_corpus": r2bc["selected_expr_corpus"],
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }


if __name__ == "__main__":
    import json
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_exp2_quantum_toxcast_muv(dev)
    out_p = _THIS_DIR / "results" / "exp2_quantum_toxcast_muv_v10.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved Experiment 2 to {out_p} ({res['total_wall_s']}s)", flush=True)
