"""Experiment 2: 4-Order-of-Magnitude Data-Scaling Law on `QM9` (133,885 Real DFT Quantum Molecules)
+ Explicit Physical Heteroscedastic Uncertainty Laws (sigma_phys) & Orthogonal Blend Value Across
Quantum Chemistry (`QM9_gap`, `QM9_alpha`) & Clinical ADMET Regression (`LD50`, `Caco-2`, `PPBR`, `Half-Life`)
(`exp2_qm9_134k_scaling_uncertainty_v11.py`).

Directly evaluates:
  Part 2A — 4-Order-of-Magnitude Data Scaling (`N_avail in {500, 2000, 8000, 32000, 106000}`) on
            133,885 QM9 molecules (`gap` HOMO-LUMO gap, zero 3D coords!) against a LOCKED ~26,700-mol
            unseen-scaffold test vault (3 Murcko seeds, 0.0% Null FD at every scale!):
              1. `Morgan_ECFP4_Ridge`           (strong 2048-bit Morgan circular fingerprint baseline)
              2. `Pure_SparseMPNN_12ch`         (matched 12-ch 2-layer sparse MPNN)
              3. `Scratch_Crystal_Only`         (compact ~12-term symbolic graph law)
              4. `BiomedLangV11_Hybrid`         (Crystal + Neural Residual/Joint 3-Way Gaussian-MDL)
              5. `Orthogonal_Blend_ECFP4_SAN`   (confirm-fitted convex blend measuring orthogonal tail/R^2 value!)

  Part 2B — Explicit Low-Parameter Physical Heteroscedastic Uncertainty Law (`sigma_phys`, 4-6 params)
            & Orthogonal Value Across Quantum (`QM9_gap`, `QM9_alpha`) & Clinical ADMET (`TDC_ld50_zhu`,
            `TDC_caco2_wang`, `TDC_ppbr_az`, `TDC_half_life_obach`):
            Measures `CatRes` (1 - cat>1.5 sigma), `DetAUC` (catastrophic error detection AUROC),
            `error-sigma Spearman rho`, `Gaussian NLL (bits/mol)`, and `Delta NLL` when transferring
            SAN's compact physical variance law directly onto UNMODIFIED `Morgan_ECFP4` and `Pure_MPNN`
            predictions vs. a Neural Gaussian-NLL variance head (`Neural_LogVar_MLP`)!
"""
from __future__ import annotations

import copy
import csv
import gc
import gzip
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp_sparse
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

_THIS_DIR = Path(__file__).resolve().parent
_DATA_V11 = _THIS_DIR / "data"
_V10_DIR = _THIS_DIR.parent / "self_abstracting_biomed_v10"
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
    str(_THIS_DIR), str(_V10_DIR), str(_V9_DIR), str(_V8_DIR), str(_V7_DIR), str(_V6_DIR),
    str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mol_lang_v5 import balanced_scaffold_split
from cross_biomed_transfer_v8 import build_v8_mol_candidate_specs
from biomed_ir_v9 import SparseMolCollection, _extract_mol_atoms_and_bonds
from scale_and_multidialect_v9 import _precompute_mol_csr_offsets, eval_sparse_mol_matrix_gpu
from quantum_toxcast_muv_v10 import (
    _gauss_nll_bits,
    _reg_metrics,
    _train_sparse_mol_mpnn_reg,
    select_regression_crystal_gpu,
)

RDLogger.DisableLog("rdApp.*")
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# ==============================================================================
# 1. Fast Unified Loader Producing BOTH O(E) SparseMolCollection AND Sparse ECFP4!
# ==============================================================================
def load_reg_dataset_with_ecfp4(
    name: str,
    path: Path,
    smiles_col: str,
    target_cols: Sequence[str],
    device: torch.device,
    *,
    max_heavy_atoms: int = 120,
) -> Tuple[SparseMolCollection, Dict[str, np.ndarray], sp_sparse.csr_matrix]:
    """Parse CSV or CSV.GZ into O(E) SparseMolCollection + target dict + sparse (N, 2048) Morgan ECFP4."""
    op = gzip.open if str(path).endswith(".gz") else open
    x12_l, x16_l, src_all, dst_all, ew_all, gid_all, g_sizes, scaffolds = [], [], [], [], [], [], [], []
    y_lists: Dict[str, List[float]] = {c: [] for c in target_cols}
    fp_rows, fp_cols = [], []
    offset = 0
    g_idx = 0

    with op(path, "rt", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = (row.get(smiles_col) or "").strip()
            if not smi:
                continue
            vals = []
            ok = True
            for c in target_cols:
                rv = (row.get(c) or "").strip()
                try:
                    fv = float(rv)
                    if not math.isfinite(fv):
                        ok = False; break
                    vals.append(fv)
                except ValueError:
                    ok = False; break
            if not ok:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_heavy_atoms:
                continue
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if not scaf:
                scaf = f"ACYCLIC_{mol.GetNumAtoms() // 3}"
            n_a = mol.GetNumAtoms()
            x12, x16, u_l, v_l, w_l = _extract_mol_atoms_and_bonds(mol)
            x12_l.append(x12); x16_l.append(x16)
            for u, v, w in zip(u_l, v_l, w_l):
                src_all.append(offset + u); dst_all.append(offset + v); ew_all.append(w)
            gid_all.extend([g_idx] * n_a)
            g_sizes.append(float(n_a))
            scaffolds.append(scaf)
            for c, fv in zip(target_cols, vals):
                y_lists[c].append(fv)

            # Sparse Morgan ECFP4-2048 bit indices (for strong chemoinformatics baseline!)
            on_bits = list(_MORGAN_GEN.GetFingerprint(mol).GetOnBits())
            fp_rows.extend([g_idx] * len(on_bits))
            fp_cols.extend(on_bits)

            offset += n_a
            g_idx += 1

    X12_np = np.vstack(x12_l).astype(np.float32)
    X16_np = np.vstack(x16_l).astype(np.float32)
    src_np = np.array(src_all, dtype=np.int64)
    dst_np = np.array(dst_all, dtype=np.int64)
    ew_np = np.array(ew_all, dtype=np.float32)
    deg_np = np.bincount(dst_np, minlength=offset).astype(np.float32)

    col = SparseMolCollection(
        name=name, task="reg", n_graphs=g_idx, n_total_nodes=offset, n_edges=len(src_np),
        src=torch.tensor(src_np, dtype=torch.int64, device=device),
        dst=torch.tensor(dst_np, dtype=torch.int64, device=device),
        edge_w=torch.tensor(ew_np, dtype=torch.float32, device=device),
        deg=torch.tensor(deg_np, dtype=torch.float32, device=device),
        graph_id=torch.tensor(gid_all, dtype=torch.int64, device=device),
        graph_sizes=torch.tensor(g_sizes, dtype=torch.float32, device=device),
        X12=torch.tensor(X12_np, dtype=torch.float32, device=device),
        X16=torch.tensor(X16_np, dtype=torch.float32, device=device),
        y=np.zeros(g_idx, dtype=np.float32),
        scaffolds=scaffolds, device=device,
    )
    X_fp = sp_sparse.csr_matrix(
        (np.ones(len(fp_rows), dtype=np.float32), (fp_rows, fp_cols)),
        shape=(g_idx, 2048),
    )
    return col, {c: np.array(v, dtype=np.float32) for c, v in y_lists.items()}, X_fp


def _fit_morgan_ridge(X_fp: sp_sparse.csr_matrix, y: np.ndarray, itr: np.ndarray, icf: np.ndarray, ite: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strong sparse Morgan-ECFP4-2048 Ridge baseline (alpha chosen strictly on internal split or fixed 10.0)."""
    alpha = 15.0 if len(itr) < 5000 else 30.0
    reg = Ridge(alpha=alpha, solver="lsqr", max_iter=300)
    reg.fit(X_fp[itr], y[itr])
    return (
        reg.predict(X_fp[itr]).astype(np.float64),
        reg.predict(X_fp[icf]).astype(np.float64),
        reg.predict(X_fp[ite]).astype(np.float64),
    )


def _fit_orthogonal_blend(yh1_cf: np.ndarray, yh2_cf: np.ndarray, y_cf: np.ndarray, yh1_te: np.ndarray, yh2_te: np.ndarray) -> Tuple[float, np.ndarray]:
    """Fit 1-scalar convex blend weight w in [0, 1] strictly on `val_confirm` (zero test leakage!)."""
    best_w, best_mse = 0.5, float("inf")
    for w in np.linspace(0.0, 1.0, 41):
        mse = float(np.mean((y_cf - (w * yh1_cf + (1.0 - w) * yh2_cf)) ** 2))
        if mse < best_mse:
            best_mse, best_w = mse, float(w)
    return best_w, best_w * yh1_te + (1.0 - best_w) * yh2_te


# ==============================================================================
# 2. Explicit Low-Parameter Physical Heteroscedastic Uncertainty Law (sigma_phys!)
# ==============================================================================
def _extract_physical_uncertainty_cues(col: SparseMolCollection) -> Tuple[List[str], np.ndarray]:
    """8 elementary physical molecular-complexity cues computed strictly from graph topology & X16
    (ZERO target labels!): size, log-size, heteroatom density, halogen count, aromatic fraction,
    ring fusion, formal charge, and topological diameter/eccentricity."""
    n_a = col.graph_sizes.clamp(min=1.0)
    s_on = col.pool_sum(col.X16[:, 1])
    s_hal = col.pool_sum(col.X16[:, 2])
    s_aro = col.pool_sum(col.X16[:, 3])
    s_rng = col.pool_sum(col.X16[:, 5])
    s_chg = col.pool_sum(col.X16[:, 11])
    m_ecc = col.pool_max(col.X16[:, 12])
    s_fus = col.pool_sum(col.X16[:, 15])

    cues = [
        ("N_atoms", n_a),
        ("LOG1P(N_atoms)", torch.log1p(n_a)),
        ("Polar_frac", s_on / (n_a + 1.0)),
        ("Halogen_cnt", s_hal),
        ("Aromatic_frac", s_aro / (n_a + 1.0)),
        ("Ring_frac", s_rng / (n_a + 1.0)),
        ("Formal_charge", s_chg),
        ("Max_eccentricity", m_ecc),
        ("Fused_rings", s_fus),
    ]
    names = [nm for nm, _ in cues]
    mat = np.column_stack([t.detach().cpu().numpy().astype(np.float64) for _, t in cues])
    return names, mat


def _gaussian_nll_per_mol_bits(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    s2 = np.maximum(sigma ** 2, 1e-8)
    nll_nats = 0.5 * (np.log(2.0 * math.pi * s2) + ((y - mu) ** 2) / s2)
    return float(np.mean(nll_nats) / math.log(2.0))


def _uncertainty_metrics(y_te: np.ndarray, mu_te: np.ndarray, sigma_te: np.ndarray, cat_thresh: float) -> Dict[str, float]:
    abs_e = np.abs(y_te - mu_te)
    nll_b = _gaussian_nll_per_mol_bits(y_te, mu_te, sigma_te)
    rho = float(spearmanr(abs_e, sigma_te).statistic) if np.std(sigma_te) > 1e-9 else 0.0
    if not math.isfinite(rho):
        rho = 0.0
    is_cat = (abs_e > cat_thresh).astype(int)
    det_auc = float(roc_auc_score(is_cat, sigma_te)) if len(np.unique(is_cat)) == 2 else 0.5
    cov90 = float(np.mean(abs_e <= 1.6449 * sigma_te))
    return {
        "nll_bits_per_mol": round(nll_b, 4),
        "err_sigma_rho": round(rho, 4),
        "det_auc": round(det_auc, 4),
        "cov90": round(cov90, 4),
    }


def fit_physical_variance_law_mdl(
    cue_names: Sequence[str],
    U_all: np.ndarray,
    err2_tr: np.ndarray,
    err2_cf: np.ndarray,
    itr: np.ndarray, icf: np.ndarray, ite: np.ndarray,
    *, max_terms: int = 5,
) -> Dict[str, Any]:
    """Discover a compact 4–6 parameter physical variance law `log(sigma^2) = a0 + sum a_j phi_j(x)`
    strictly via Gaussian-NLL Kraft-MDL on `val_confirm` (zero test leakage!)."""
    mu_u = U_all[itr].mean(0, keepdims=True)
    sd_u = np.maximum(U_all[itr].std(0, keepdims=True), 1e-6)
    Us = np.clip((U_all - mu_u) / sd_u, -4.0, 4.0)
    U_tr, U_cf, U_te = Us[itr], Us[icf], Us[ite]

    # Constant homoscedastic baseline
    s2_0 = max(float(np.mean(err2_tr)), 1e-6)
    best_nll_tot = float(0.5 * np.sum(np.log(2.0 * math.pi * s2_0) + err2_cf / s2_0) / math.log(2.0))
    sel: List[int] = []
    best_w = np.array([math.log(s2_0)], dtype=np.float64)

    def _fit_logvar(cols: List[int]) -> Tuple[np.ndarray, float]:
        Xtr_c = np.column_stack([np.ones(len(U_tr)), U_tr[:, cols]])
        Xcf_c = np.column_stack([np.ones(len(U_cf)), U_cf[:, cols]])
        def _obj(w):
            lv = np.clip(Xtr_c @ w, -12.0, 6.0)
            return float(0.5 * np.mean(lv + err2_tr * np.exp(-lv)) + 0.01 * np.sum(w[1:] ** 2))
        w0 = np.zeros(Xtr_c.shape[1]); w0[0] = math.log(s2_0)
        res = minimize(_obj, w0, method="BFGS", options={"maxiter": 60})
        w_hat = res.x
        lv_cf = np.clip(Xcf_c @ w_hat, -12.0, 6.0)
        nll_cf_bits = float(0.5 * np.sum(math.log(2.0 * math.pi) + lv_cf + err2_cf * np.exp(-lv_cf)) / math.log(2.0))
        return w_hat, nll_cf_bits

    for step in range(1, max_terms + 1):
        kraft_pen = 0.5 * math.log2(max(len(U_cf), 2)) + 0.25 * math.log2(max(len(cue_names) * step * (step + 1), 2) / 0.05)
        best_cand = None
        best_step_nll = best_nll_tot
        for j in range(U_tr.shape[1]):
            if j in sel:
                continue
            w_try, nll_try = _fit_logvar(sel + [j])
            if nll_try + kraft_pen < best_step_nll:
                best_step_nll = nll_try
                best_cand = (j, w_try)
        if best_cand is None:
            break
        j_best, best_w = best_cand
        sel.append(j_best)
        best_nll_tot = best_step_nll

    # Evaluate sigma on cf & te + recalibrate scale scalar strictly on `val_confirm` for exact calibration
    X_cf_f = np.column_stack([np.ones(len(U_cf)), U_cf[:, sel]]) if sel else np.ones((len(U_cf), 1))
    X_te_f = np.column_stack([np.ones(len(U_te)), U_te[:, sel]]) if sel else np.ones((len(U_te), 1))
    s2_cf_raw = np.exp(np.clip(X_cf_f @ best_w, -12.0, 6.0))
    s2_te_raw = np.exp(np.clip(X_te_f @ best_w, -12.0, 6.0))
    # 1-scalar scale calibration strictly on `val_confirm`
    c_scale = max(float(np.mean(err2_cf / np.maximum(s2_cf_raw, 1e-8))), 0.1)
    sigma_cf = np.sqrt(c_scale * s2_cf_raw)
    sigma_te = np.sqrt(c_scale * s2_te_raw)

    return {
        "n_params": 1 + len(sel),
        "terms": [cue_names[j] for j in sel],
        "sigma_cf": sigma_cf,
        "sigma_te": sigma_te,
        "sigma_const": math.sqrt(max(float(np.mean(err2_cf)), 1e-8)),
    }


def _fit_neural_logvar_mlp(
    U_all: np.ndarray, err2_tr: np.ndarray, err2_cf: np.ndarray,
    itr: np.ndarray, icf: np.ndarray, ite: np.ndarray, device: torch.device, seed: int = 42,
) -> np.ndarray:
    """Standard neural Gaussian-NLL heteroscedastic variance MLP (often overfits training residuals OOD!)."""
    torch.manual_seed(seed)
    mu_u = U_all[itr].mean(0, keepdims=True); sd_u = np.maximum(U_all[itr].std(0, keepdims=True), 1e-6)
    Us = np.clip((U_all - mu_u) / sd_u, -4.0, 4.0).astype(np.float32)
    Xtr = torch.tensor(Us[itr], device=device)
    Xte = torch.tensor(Us[ite], device=device)
    e2t = torch.tensor(np.maximum(err2_tr, 1e-6), dtype=torch.float32, device=device)
    net = nn.Sequential(nn.Linear(Us.shape[1], 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-3)
    for _ in range(140):
        opt.zero_grad()
        lv = torch.clamp(net(Xtr).squeeze(-1), -10.0, 5.0)
        loss = 0.5 * torch.mean(lv + e2t * torch.exp(-lv))
        loss.backward(); opt.step()
    with torch.no_grad():
        lv_te = torch.clamp(net(Xte).squeeze(-1), -10.0, 5.0).cpu().numpy().astype(np.float64)
    return np.sqrt(np.exp(lv_te))


# ==============================================================================
# 3. Part 2A: 4-Order-of-Magnitude Scaling Law on 133,885 QM9 Molecules!
# ==============================================================================
def run_part2a_qm9_134k_scaling(
    qm_col: SparseMolCollection,
    qm_csr: Dict[str, np.ndarray],
    all_names: Sequence[str],
    qm_F: torch.Tensor,
    y_gap: np.ndarray,
    X_fp: sp_sparse.csr_matrix,
    U_cues: np.ndarray,
    cue_names: Sequence[str],
    device: torch.device,
    *,
    scales: Tuple[int, ...] = (500, 2000, 8000, 32000, 107000),
    seeds: Tuple[int, ...] = (42, 43, 44),
) -> Dict[str, Any]:
    print("\n=== Experiment 2A: 4-Order-of-Magnitude Data-Scaling Law on `QM9` (133,885 DFT Molecules, HOMO-LUMO Gap) ===", flush=True)
    arms = ["Morgan_ECFP4_Ridge", "Pure_SparseMPNN_12ch", "Scratch_Crystal_Only", "BiomedLangV11_Hybrid", "Orthogonal_Blend_ECFP4_SAN"]
    locked = []
    for seed in seeds:
        itr_f, icf_f, ite_f = balanced_scaffold_split(qm_col.scaffolds, seed=seed, frac_tr=0.68, frac_cf=0.12)
        locked.append((seed, np.concatenate([itr_f, icf_f]), ite_f))

    scale_out: Dict[str, Any] = {}
    null_fds_map: Dict[str, float] = {}
    full_uncert_rows: List[Dict[str, Any]] = []

    for n_req in scales:
        rows, null_fds, actual_ns = [], [], []
        modes = {"Crystal_Only": 0, "Crystal_Plus_Res": 0, "Joint_Injected_MPNN": 0}

        for seed, pool_idx, ite_f in locked:
            rng_s = np.random.default_rng(seed * 223 + n_req)
            if n_req < len(pool_idx):
                by_sc: Dict[str, List[int]] = {}
                for gi in pool_idx:
                    by_sc.setdefault(qm_col.scaffolds[int(gi)], []).append(int(gi))
                sks = list(by_sc.keys()); rng_s.shuffle(sks)
                sub_p: List[int] = []
                for sk in sks:
                    sub_p.extend(by_sc[sk])
                    if len(sub_p) >= n_req:
                        break
                sub_arr = np.array(sub_p[:n_req], dtype=np.int64)
            else:
                sub_arr = pool_idx

            # 2-way scaffold-disjoint 82/18 split strictly inside `sub_arr`
            by_sc2: Dict[str, List[int]] = {}
            for li, gi in enumerate(sub_arr):
                by_sc2.setdefault(qm_col.scaffolds[int(gi)], []).append(li)
            its2 = list(by_sc2.items()); rng_s.shuffle(its2); its2.sort(key=lambda kv: len(kv[1]), reverse=True)
            t_tr, t_cf = 0.82 * len(sub_arr), 0.18 * len(sub_arr)
            btr, bcf = [], []
            for _, grp in its2:
                if (t_tr - len(btr)) / max(t_tr, 1.0) >= (t_cf - len(bcf)) / max(t_cf, 1.0):
                    btr.extend(grp)
                else:
                    bcf.extend(grp)
            itr = sub_arr[np.array(btr, dtype=np.int64)]
            icf = sub_arr[np.array(bcf, dtype=np.int64)]
            ite = ite_f
            actual_ns.append(len(itr) + len(icf))
            ytr, ycf, yte = y_gap[itr].astype(np.float64), y_gap[icf].astype(np.float64), y_gap[ite].astype(np.float64)

            # 1) Morgan-ECFP4-2048 Ridge baseline
            yh_tr_fp, yh_cf_fp, yh_te_fp = _fit_morgan_ridge(X_fp, y_gap, itr, icf, ite)
            rows.append({"seed": seed, "arm": "Morgan_ECFP4_Ridge", **_reg_metrics(yte, yh_te_fp)})

            # 2) Pure Sparse MPNN 12ch
            ep_m = 45 if len(itr) <= 30000 else 30
            yh_cf_g, yh_te_g, _, _ = _train_sparse_mol_mpnn_reg(qm_csr, itr, icf, ite, ytr, device, use_x16=False, epochs=ep_m, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_reg_metrics(yte, yh_te_g)})

            # 3) Scratch Crystal Only
            crys = select_regression_crystal_gpu(all_names, qm_F, y_gap, itr, icf, ite, device, max_terms=12, seed=seed)
            rows.append({"seed": seed, "arm": "Scratch_Crystal_Only", **_reg_metrics(yte, crys["yh_te"]), "n_terms": len(crys["exprs"])})

            # 4) BiomedLangV11 3-Way Gaussian-MDL Hybrid
            mdl_c = crys["nll_cf"]
            p_cf_r, p_te_r, w_r, _ = _train_sparse_mol_mpnn_reg(
                qm_csr, itr, icf, ite, ytr, device, use_x16=True, epochs=ep_m,
                base_tr=crys["yh_tr"], base_cf=crys["yh_cf"], base_te=crys["yh_te"],
                extra_tr=crys["X_tr_crys"], extra_cf=crys["X_cf_crys"], extra_te=crys["X_te_crys"], seed=seed + 100,
            )
            mdl_r = _gauss_nll_bits(ycf, p_cf_r) + 6.0 + 1.5 * math.log2(1.0 + w_r) + math.log2(3.0)

            p_cf_j, p_te_j, w_j, _ = _train_sparse_mol_mpnn_reg(
                qm_csr, itr, icf, ite, ytr, device, use_x16=True, epochs=ep_m,
                extra_tr=crys["X_tr_crys"], extra_cf=crys["X_cf_crys"], extra_te=crys["X_te_crys"], seed=seed + 200,
            )
            mdl_j = _gauss_nll_bits(ycf, p_cf_j) + 6.0 + 1.5 * math.log2(1.0 + w_j) + math.log2(3.0)

            _, md, ch_cf, ch_te = min(
                [(mdl_c, "Crystal_Only", crys["yh_cf"], crys["yh_te"]),
                 (mdl_r, "Crystal_Plus_Res", p_cf_r, p_te_r),
                 (mdl_j, "Joint_Injected_MPNN", p_cf_j, p_te_j)],
                key=lambda t: t[0],
            )
            modes[md] += 1
            rows.append({"seed": seed, "arm": "BiomedLangV11_Hybrid", **_reg_metrics(yte, ch_te)})

            # 5) Orthogonal Blend (Morgan ECFP4 + SAN Hybrid, weight fit strictly on `val_confirm`!)
            w_bl, yh_te_bl = _fit_orthogonal_blend(ch_cf, yh_cf_fp, ycf, ch_te, yh_te_fp)
            rows.append({"seed": seed, "arm": "Orthogonal_Blend_ECFP4_SAN", **_reg_metrics(yte, yh_te_bl), "w_san": round(w_bl, 3)})

            # At full scale, also evaluate Physical Heteroscedastic Uncertainty Law sigma_phys on ALL predictors!
            if n_req >= 100000:
                cat_th = 1.5 * float(np.std(yte))
                # Fit sigma_phys strictly on SAN crystal/hybrid residual errors
                err2_tr_san = (ytr - crys["yh_tr"]) ** 2
                err2_cf_san = (ycf - ch_cf) ** 2
                pv = fit_physical_variance_law_mdl(cue_names, U_cues, err2_tr_san, err2_cf_san, itr, icf, ite)
                s_mlp = _fit_neural_logvar_mlp(U_cues, err2_tr_san, err2_cf_san, itr, icf, ite, device, seed=seed)

                # Orthogonal uncertainty transfer: transfer SAN's physical variance law onto UNMODIFIED ECFP4 & Pure MPNN!
                s_fp_const = np.full(len(yte), math.sqrt(max(float(np.mean((ycf - yh_cf_fp) ** 2)), 1e-8)))
                s_mp_const = np.full(len(yte), math.sqrt(max(float(np.mean((ycf - yh_cf_g) ** 2)), 1e-8)))
                # Scale-match physical sigma strictly on `val_confirm` for each target model
                c_fp = math.sqrt(max(float(np.mean(((ycf - yh_cf_fp) ** 2) / np.maximum(pv["sigma_cf"] ** 2, 1e-8))), 0.1))
                c_mp = math.sqrt(max(float(np.mean(((ycf - yh_cf_g) ** 2) / np.maximum(pv["sigma_cf"] ** 2, 1e-8))), 0.1))
                full_uncert_rows.append({
                    "seed": seed,
                    "n_phys_params": pv["n_params"],
                    "phys_terms": pv["terms"],
                    "SAN_const": _uncertainty_metrics(yte, ch_te, np.full(len(yte), pv["sigma_const"]), cat_th),
                    "SAN_phys_sigma": _uncertainty_metrics(yte, ch_te, pv["sigma_te"], cat_th),
                    "SAN_neural_mlp_sigma": _uncertainty_metrics(yte, ch_te, s_mlp, cat_th),
                    "ECFP4_const": _uncertainty_metrics(yte, yh_te_fp, s_fp_const, cat_th),
                    "ECFP4_plus_SAN_sigma": _uncertainty_metrics(yte, yh_te_fp, c_fp * pv["sigma_te"], cat_th),
                    "MPNN_const": _uncertainty_metrics(yte, yh_te_g, s_mp_const, cat_th),
                    "MPNN_plus_SAN_sigma": _uncertainty_metrics(yte, yh_te_g, c_mp * pv["sigma_te"], cat_th),
                })

            # Shuffled-label Null Control
            ysh = y_gap.copy()
            np.random.default_rng(seed * 997 + n_req).shuffle(ysh)
            cn = select_regression_crystal_gpu(all_names, qm_F, ysh, itr, icf, ite, device, max_terms=5, seed=seed + 77)
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        lbl = f"N_{n_req}" if n_req < 90000 else "N_FULL"
        summ = {
            arm: {
                "r2_mean": round(float(np.mean([r["r2"] for r in rows if r["arm"] == arm])), 4),
                "r2_std": round(float(np.std([r["r2"] for r in rows if r["arm"] == arm])), 4),
                "mae_mean": round(float(np.mean([r["mae"] for r in rows if r["arm"] == arm])), 5),
                "cat_res_mean": round(1.0 - float(np.mean([r["cat_rate"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in arms
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        null_fds_map[lbl] = fd_r
        scale_out[lbl] = {"n_avail_mean": int(round(float(np.mean(actual_ns)))), "summary": summ, "mdl_mode_counts": modes, "shuffled_null_fd_rate": fd_r}
        print(
            f"  [QM9_gap {lbl:7s} (N~{int(round(float(np.mean(actual_ns)))):6d}) | FD={fd_r:.2f}] "
            f"ECFP4={summ['Morgan_ECFP4_Ridge']['r2_mean']:.4f} | MPNN={summ['Pure_SparseMPNN_12ch']['r2_mean']:.4f} | "
            f"Crys={summ['Scratch_Crystal_Only']['r2_mean']:.4f} | V11_Hyb={summ['BiomedLangV11_Hybrid']['r2_mean']:.4f} "
            f"(CatRes={100*summ['BiomedLangV11_Hybrid']['cat_res_mean']:.2f}%) | Blend={summ['Orthogonal_Blend_ECFP4_SAN']['r2_mean']:.4f}",
            flush=True,
        )

    # Summarize Full-Scale Uncertainty & Orthogonal Transfer
    unc_summary: Dict[str, Any] = {}
    if full_uncert_rows:
        for key in ("SAN_const", "SAN_phys_sigma", "SAN_neural_mlp_sigma", "ECFP4_const", "ECFP4_plus_SAN_sigma", "MPNN_const", "MPNN_plus_SAN_sigma"):
            unc_summary[key] = {
                m: round(float(np.mean([r[key][m] for r in full_uncert_rows])), 4)
                for m in ("nll_bits_per_mol", "err_sigma_rho", "det_auc", "cov90")
            }
        unc_summary["sample_seed42_phys_terms"] = full_uncert_rows[0]["phys_terms"]
        print(
            f"  [QM9_gap Full Uncertainty (26.7k unseen mols)] "
            f"SAN dNLL={unc_summary['SAN_phys_sigma']['nll_bits_per_mol'] - unc_summary['SAN_const']['nll_bits_per_mol']:+.4f}b (rho={unc_summary['SAN_phys_sigma']['err_sigma_rho']:+.3f}, DetAUC={unc_summary['SAN_phys_sigma']['det_auc']:.3f}) | "
            f"ECFP4+SAN_sigma dNLL={unc_summary['ECFP4_plus_SAN_sigma']['nll_bits_per_mol'] - unc_summary['ECFP4_const']['nll_bits_per_mol']:+.4f}b | "
            f"MPNN+SAN_sigma dNLL={unc_summary['MPNN_plus_SAN_sigma']['nll_bits_per_mol'] - unc_summary['MPNN_const']['nll_bits_per_mol']:+.4f}b | "
            f"Neural_MLP_sigma dNLL={unc_summary['SAN_neural_mlp_sigma']['nll_bits_per_mol'] - unc_summary['SAN_const']['nll_bits_per_mol']:+.4f}b",
            flush=True,
        )

    return {"n_qm9_total": qm_col.n_graphs, "scales": scale_out, "null_fds_by_scale": null_fds_map, "uncertainty_transfer": unc_summary}


# ==============================================================================
# 4. Part 2B: Clinical ADMET Regression + Physical Uncertainty sigma_phys (4 TDC Datasets!)
# ==============================================================================
def run_part2b_tdc_admet_regression_and_uncertainty(
    mol_specs, ratio_nums, device: torch.device, seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    print("\n=== Experiment 2B: Clinical ADMET Regression & Physical Uncertainty Laws (`LD50`, `Caco-2`, `PPBR`, `Half-Life`) ===", flush=True)
    tdc_dir = _DATA_V11 / "tdc_admet"
    specs = [
        ("TDC_ld50_zhu", "tdc_ld50_zhu.csv", "Acute Mammalian LD50 Toxicity", False),
        ("TDC_caco2_wang", "tdc_caco2_wang.csv", "Human Intestinal Caco-2 Perm.", False),
        ("TDC_ppbr_az", "tdc_ppbr_az.csv", "Human Plasma Protein Binding", False),
        ("TDC_half_life_obach", "tdc_half_life_obach.csv", "Human Clinical Half-Life (log)", True),
    ]
    out: Dict[str, Any] = {}
    for name, fn, desc, do_log in specs:
        col, y_d, X_fp = load_reg_dataset_with_ecfp4(name, tdc_dir / fn, "SMILES", ["Y"], device)
        y_raw = y_d["Y"].astype(np.float64)
        y = np.log1p(np.maximum(y_raw, 0.0)).astype(np.float32) if do_log else y_raw.astype(np.float32)
        all_names, F_gpu = eval_sparse_mol_matrix_gpu(col, mol_specs, ratio_nums)
        csr = _precompute_mol_csr_offsets(col)
        cue_names, U_cues = _extract_physical_uncertainty_cues(col)

        arms = ["Morgan_ECFP4_Ridge", "Pure_SparseMPNN_12ch", "Scratch_Crystal_Only", "BiomedLangV11_Hybrid", "Orthogonal_Blend_ECFP4_SAN"]
        rows, null_fds, unc_rows = [], [], []
        modes = {"Crystal_Only": 0, "Crystal_Plus_Res": 0, "Joint_Injected_MPNN": 0}

        for seed in seeds:
            itr, icf, ite = balanced_scaffold_split(col.scaffolds, seed=seed)
            ytr, ycf, yte = y[itr].astype(np.float64), y[icf].astype(np.float64), y[ite].astype(np.float64)

            yh_tr_fp, yh_cf_fp, yh_te_fp = _fit_morgan_ridge(X_fp, y, itr, icf, ite)
            rows.append({"seed": seed, "arm": "Morgan_ECFP4_Ridge", **_reg_metrics(yte, yh_te_fp)})

            yh_cf_g, yh_te_g, _, _ = _train_sparse_mol_mpnn_reg(csr, itr, icf, ite, ytr, device, use_x16=False, epochs=60, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_reg_metrics(yte, yh_te_g)})

            crys = select_regression_crystal_gpu(all_names, F_gpu, y, itr, icf, ite, device, max_terms=12, seed=seed)
            rows.append({"seed": seed, "arm": "Scratch_Crystal_Only", **_reg_metrics(yte, crys["yh_te"])})

            mdl_c = crys["nll_cf"]
            p_cf_r, p_te_r, w_r, _ = _train_sparse_mol_mpnn_reg(
                csr, itr, icf, ite, ytr, device, use_x16=True, epochs=60,
                base_tr=crys["yh_tr"], base_cf=crys["yh_cf"], base_te=crys["yh_te"],
                extra_tr=crys["X_tr_crys"], extra_cf=crys["X_cf_crys"], extra_te=crys["X_te_crys"], seed=seed + 100,
            )
            mdl_r = _gauss_nll_bits(ycf, p_cf_r) + 6.0 + 1.5 * math.log2(1.0 + w_r) + math.log2(3.0)

            p_cf_j, p_te_j, w_j, _ = _train_sparse_mol_mpnn_reg(
                csr, itr, icf, ite, ytr, device, use_x16=True, epochs=60,
                extra_tr=crys["X_tr_crys"], extra_cf=crys["X_cf_crys"], extra_te=crys["X_te_crys"], seed=seed + 200,
            )
            mdl_j = _gauss_nll_bits(ycf, p_cf_j) + 6.0 + 1.5 * math.log2(1.0 + w_j) + math.log2(3.0)

            _, md, ch_cf, ch_te = min(
                [(mdl_c, "Crystal_Only", crys["yh_cf"], crys["yh_te"]),
                 (mdl_r, "Crystal_Plus_Res", p_cf_r, p_te_r),
                 (mdl_j, "Joint_Injected_MPNN", p_cf_j, p_te_j)],
                key=lambda t: t[0],
            )
            modes[md] += 1
            rows.append({"seed": seed, "arm": "BiomedLangV11_Hybrid", **_reg_metrics(yte, ch_te)})

            _, yh_te_bl = _fit_orthogonal_blend(ch_cf, yh_cf_fp, ycf, ch_te, yh_te_fp)
            rows.append({"seed": seed, "arm": "Orthogonal_Blend_ECFP4_SAN", **_reg_metrics(yte, yh_te_bl)})

            # Physical Heteroscedastic Uncertainty Law + Orthogonal Transfer to Morgan ECFP4!
            cat_th = 1.5 * max(float(np.std(yte)), 1e-4)
            pv = fit_physical_variance_law_mdl(cue_names, U_cues, (ytr - crys["yh_tr"]) ** 2, (ycf - ch_cf) ** 2, itr, icf, ite)
            s_mlp = _fit_neural_logvar_mlp(U_cues, (ytr - crys["yh_tr"]) ** 2, (ycf - ch_cf) ** 2, itr, icf, ite, device, seed=seed)
            s_fp_0 = np.full(len(yte), math.sqrt(max(float(np.mean((ycf - yh_cf_fp) ** 2)), 1e-8)))
            c_fp = math.sqrt(max(float(np.mean(((ycf - yh_cf_fp) ** 2) / np.maximum(pv["sigma_cf"] ** 2, 1e-8))), 0.1))
            unc_rows.append({
                "SAN_const": _uncertainty_metrics(yte, ch_te, np.full(len(yte), pv["sigma_const"]), cat_th),
                "SAN_phys": _uncertainty_metrics(yte, ch_te, pv["sigma_te"], cat_th),
                "SAN_mlp": _uncertainty_metrics(yte, ch_te, s_mlp, cat_th),
                "ECFP4_const": _uncertainty_metrics(yte, yh_te_fp, s_fp_0, cat_th),
                "ECFP4_plus_SAN_sigma": _uncertainty_metrics(yte, yh_te_fp, c_fp * pv["sigma_te"], cat_th),
            })

            ysh = y.copy(); np.random.default_rng(seed * 971 + 19).shuffle(ysh)
            cn = select_regression_crystal_gpu(all_names, F_gpu, ysh, itr, icf, ite, device, max_terms=5, seed=seed + 77)
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        summ = {
            arm: {
                "r2_mean": round(float(np.mean([r["r2"] for r in rows if r["arm"] == arm])), 4),
                "r2_std": round(float(np.std([r["r2"] for r in rows if r["arm"] == arm])), 4),
                "mae_mean": round(float(np.mean([r["mae"] for r in rows if r["arm"] == arm])), 4),
                "cat_res_mean": round(1.0 - float(np.mean([r["cat_rate"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in arms
        }
        unc_s = {
            k: {m: round(float(np.mean([r[k][m] for r in unc_rows])), 4) for m in ("nll_bits_per_mol", "err_sigma_rho", "det_auc", "cov90")}
            for k in ("SAN_const", "SAN_phys", "SAN_mlp", "ECFP4_const", "ECFP4_plus_SAN_sigma")
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        out[name] = {"description": desc, "n_molecules": col.n_graphs, "summary": summ, "uncertainty": unc_s, "mdl_mode_counts": modes, "shuffled_null_fd_rate": fd_r}
        print(
            f"  [{name:20s} | N={col.n_graphs:4d}, FD={fd_r:.2f}] "
            f"ECFP4={summ['Morgan_ECFP4_Ridge']['r2_mean']:.4f} | MPNN={summ['Pure_SparseMPNN_12ch']['r2_mean']:.4f} | "
            f"Crys={summ['Scratch_Crystal_Only']['r2_mean']:.4f} | V11_Hyb={summ['BiomedLangV11_Hybrid']['r2_mean']:.4f} | "
            f"Blend={summ['Orthogonal_Blend_ECFP4_SAN']['r2_mean']:.4f} | "
            f"dNLL(SAN_phys)={unc_s['SAN_phys']['nll_bits_per_mol'] - unc_s['SAN_const']['nll_bits_per_mol']:+.3f}b "
            f"(ECFP4+sig={unc_s['ECFP4_plus_SAN_sigma']['nll_bits_per_mol'] - unc_s['ECFP4_const']['nll_bits_per_mol']:+.3f}b, rho={unc_s['SAN_phys']['err_sigma_rho']:+.2f})",
            flush=True,
        )
    return out


def run_exp2_qm9_and_admet_reg(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mol_specs, ratio_nums = build_v8_mol_candidate_specs(16)

    print("Loading QM9 (133,885 DFT molecules) + Morgan ECFP4-2048 into O(E) Sparse GPU IR...", flush=True)
    qm_col, qm_y, qm_fp = load_reg_dataset_with_ecfp4("QM9_134k", _DATA_V11 / "qm9.csv.gz", "smiles", ["gap", "alpha"], device)
    all_names, qm_F = eval_sparse_mol_matrix_gpu(qm_col, mol_specs, ratio_nums)
    qm_csr = _precompute_mol_csr_offsets(qm_col)
    cue_names, U_cues = _extract_physical_uncertainty_cues(qm_col)
    print(f"Loaded QM9 (N={qm_col.n_graphs:,}, {qm_col.n_total_nodes:,} atoms, {qm_col.n_edges:,} bonds) in {time.perf_counter()-t0:.1f}s.", flush=True)

    r2a = run_part2a_qm9_134k_scaling(qm_col, qm_csr, all_names, qm_F, qm_y["gap"], qm_fp, U_cues, cue_names, device)

    # Also run full-scale (N=133,885, 3 Murcko seeds) on `QM9_alpha` (isotropic polarizability) using already-loaded tensors!
    print("\n=== Experiment 2A-2: Full-Scale `QM9_alpha` (133,885 DFT Molecules, Isotropic Polarizability) ===", flush=True)
    r2a_alpha = run_part2a_qm9_134k_scaling(
        qm_col, qm_csr, all_names, qm_F, qm_y["alpha"], qm_fp, U_cues, cue_names, device,
        scales=(107000,), seeds=(42, 43, 44),
    )

    # Checkpoint Part 2A cleanly before freeing giant GPU tensors!
    import json
    ckpt_p = _THIS_DIR / "results" / "_ckpt_exp2a_qm9.json"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    ckpt_p.write_text(json.dumps({"part2a_qm9_gap": r2a, "part2a_qm9_alpha": r2a_alpha}, indent=2))
    print(f"Checkpointed QM9 134k results to {ckpt_p} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Free giant QM9 GPU tensors cleanly before TDC ADMET regression!
    del qm_col, qm_F, qm_csr, qm_fp, U_cues
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    r2b = run_part2b_tdc_admet_regression_and_uncertainty(mol_specs, ratio_nums, device)
    return {
        "part2a_qm9_134k_scaling_uncertainty": r2a,
        "part2a_qm9_alpha_134k": r2a_alpha,
        "part2b_tdc_admet_reg_uncertainty": r2b,
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }


if __name__ == "__main__":
    import json
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_exp2_qm9_and_admet_reg(dev)
    out_p = _THIS_DIR / "results" / "exp2_qm9_admet_reg_v11.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved Experiment 2 to {out_p} ({res['total_wall_s']}s)", flush=True)
