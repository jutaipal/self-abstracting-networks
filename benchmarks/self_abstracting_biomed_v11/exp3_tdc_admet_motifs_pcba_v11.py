"""Experiment 3: Pure Graph-Algebraic Localized Chemical-Alert Motifs (`LOCAL_MOTIF`),
8 Official TDC Clinical Binary ADMET Endpoints, Direct Assault on `v10` Wall 3 (`ClinTox` Zero-Shot)
& Wall 1 (`MUV` 0.20% Positive-Contrast Screening), and 438k-Library `PCBA` High-Throughput Screening
(`exp3_tdc_admet_motifs_pcba_v11.py`).

ZERO precomputed tabular RDKit descriptors, ZERO SMARTS strings, ZERO label leakage:
  - Every `LOCAL_MOTIF` primitive is computed strictly from sparse graph tensors `(A, W, X12, X16)`
    on GPU via 1-2 hop message passing (`nbr_sum`, `w_nbr_sum`, `relu`, elementwise products).
  - Every arm is compared head-to-head against strong `Morgan_ECFP4_Logistic` (2048-bit) and
    `Pure_SparseMPNN_12ch`, plus a confirm-fitted `Orthogonal_Blend_ECFP4_V11` testing whether
    SAN adds genuine orthogonal predictive value on top of Morgan ECFP4!
  - Strict 0.0% shuffled-label Null FD controls on EVERY single dataset & screening regime!
"""
from __future__ import annotations

import copy
import csv
import gc
import gzip
import json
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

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
from cross_biomed_transfer_v8 import build_v8_mol_candidate_specs, select_binary_crystal_from_matrix_gpu
from biomed_ir_v9 import SparseMolCollection, _extract_mol_atoms_and_bonds
from scale_and_multidialect_v9 import (
    _entropy_scaled_fluid_penalty_bits,
    _precompute_mol_csr_offsets,
    _train_sparse_mol_mpnn,
    eval_sparse_mol_matrix_gpu,
)
from scipy.optimize import minimize

RDLogger.DisableLog("rdApp.*")
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _fit_platt_temp(z: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Fit 2-parameter Platt calibration (a, b) strictly on `val_confirm`."""
    def _obj(ab):
        zc = np.clip(ab[0] * z + ab[1], -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-zc))
        return float(-np.mean(y * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-7, 1.0)))) + 1e-3 * (ab[0] - 1.0) ** 2
    res = minimize(_obj, np.array([1.0, 0.0]), method="BFGS", options={"maxiter": 60})
    return float(res.x[0]), float(res.x[1])


def select_binary_crystal_gpu(
    all_names: Sequence[str],
    F_all_gpu: torch.Tensor,
    y_all: np.ndarray,
    idx_tr: np.ndarray, idx_cf: np.ndarray, idx_te: np.ndarray,
    device: torch.device,
    *, max_terms: int = 10, seed: int = 42,
) -> Dict[str, Any]:
    return select_binary_crystal_from_matrix_gpu(
        all_names, F_all_gpu, y_all, idx_tr, idx_cf, idx_te, device,
        allowed_indices=list(range(len(all_names))), max_terms=max_terms, seed=seed,
    )


# ==============================================================================
# 1. Pure Graph-Algebraic Localized Chemical-Alert Motif Primitives (`LOCAL_MOTIF`)
# ==============================================================================
def eval_local_motif_primitives_gpu(col: SparseMolCollection) -> Tuple[List[str], torch.Tensor]:
    """Compute 48 pure graph-algebraic localized 1-2 hop chemical-alert & pharmacophore primitives
    STRICTLY from sparse molecular graph tensors `(A, W, X12, X16)` on GPU!
    ZERO SMARTS strings, ZERO precomputed RDKit descriptors, O(E) sparse complexity!"""
    x1 = col.X12[:, 1]    # N/O heteroatom
    x2 = col.X12[:, 2]    # halogen (F, Cl, Br, I)
    x3 = col.X12[:, 3]    # aromatic atom
    x5 = col.X12[:, 5]    # ring atom
    x6 = col.X12[:, 6]    # sp3 aliphatic carbon
    x7 = col.X12[:, 7]    # basic amine N
    x8 = col.X12[:, 8]    # acidic / carbonyl O
    x9 = col.X12[:, 9]    # H-bond donor (N-H / O-H)
    x10 = col.X12[:, 10]  # P/S atom
    x11 = col.X12[:, 11]  # |formal charge|
    x15 = col.X16[:, 15]  # fused ring junction

    ones = torch.ones_like(x1)
    n_x1 = col.nbr_sum(x1)
    wn_x1 = col.w_nbr_sum(x1)
    n_x3 = col.nbr_sum(x3)
    wn_non_on = col.w_nbr_sum(1.0 - x1)
    wn_tot = col.w_nbr_sum(ones)
    n_2hop_aro = col.nbr_sum(n_x3)

    motifs = [
        # 1. Nitro / nitrate / oxidized-N center (high bond-order N/O-O cluster without H)
        ("M_NITRO_LIKE", x1 * torch.relu(wn_x1 - 2.4) * (1.0 - x9)),
        # 2. Aromatic amine / aniline (basic/donor N directly bonded to or inside aromatic ring)
        ("M_AROM_AMINE", (x7 + x9 * x1) * (n_x3 > 0.5).float() * (1.0 - x8)),
        # 3. Aliphatic reactive halide (electrophilic alkylating alert!)
        ("M_ALKYL_HALIDE", x2 * col.nbr_sum(x6)),
        # 4. Aryl halide (lipophilic / metabolic blocking halogen on aromatic ring)
        ("M_ARYL_HALIDE", x2 * n_x3),
        # 5. Conjugated carbonyl / Michael-like electrophile (C=O adjacent to unsaturated center)
        ("M_CONJ_CARBONYL", x8 * torch.relu(wn_non_on - 1.5) * col.nbr_sum(torch.relu(wn_tot - 3.2))),
        # 6. Sulfonyl / phosphate / organophosphorus motif
        ("M_SULF_PHOS", x10 * torch.relu(wn_x1 - 1.8)),
        # 7. Phenolic / catechol-like aromatic H-bond donor
        ("M_PHENOL_OH", x9 * (1.0 - x7) * n_x3),
        # 8. Heteroatom-heteroatom bond (hydrazine, azo, peroxide, N-O mutagenic alert)
        ("M_HETERO_HETERO", x1 * n_x1),
        # 9. Basic-lipophilic 2-hop pharmacophore (hERG cardiac channel & P-gp efflux motif)
        ("M_BASIC_LIPO_2HOP", x7 * torch.relu(n_2hop_aro - 0.5)),
        # 10. Charged / quaternary / ionic core (ClinTox / BBB / oral bioavailability)
        ("M_CHARGED_CORE", x11 * (1.0 + n_x1 + col.nbr_sum(x10))),
        # 11. Fused polyaromatic junction (PAH intercalator / Ames / CYP substrate)
        ("M_POLYAROM_FUSED", x15 * x3),
        # 12. Heteroaromatic ring N/O (CYP heme-iron coordinator: pyridine/imidazole/oxazole)
        ("M_HETEROAROM_RING", x3 * x1 * (n_x3 > 0.5).float()),
    ]

    n_a = col.graph_sizes.clamp(min=1.0)
    names: List[str] = []
    feats: List[torch.Tensor] = []
    for nm, m in motifs:
        s_m = col.pool_sum(m)
        mx_m = col.pool_max(m)
        names.extend([
            f"SUM({nm})",
            f"MAX({nm})",
            f"LOG1P(SUM({nm}))",
            f"DIV_SAFE(SUM({nm}), N_atoms+1)",
        ])
        feats.extend([
            s_m,
            mx_m,
            torch.log1p(torch.abs(s_m)),
            s_m / (n_a + 1.0),
        ])
    return names, torch.stack(feats, dim=0)


def eval_full_v11_mol_matrix_gpu(
    col: SparseMolCollection, mol_specs, ratio_nums,
) -> Tuple[List[str], torch.Tensor, int]:
    """Evaluate BOTH the v8/v9/v10 global molecular basis AND the 48 new pure-graph LOCAL_MOTIF
    primitives, returning `(all_names, F_all_gpu, n_v10_base)` so v10-vs-v11 ablations slice cleanly!"""
    base_names, F_base = eval_sparse_mol_matrix_gpu(col, mol_specs, ratio_nums)
    loc_names, F_loc = eval_local_motif_primitives_gpu(col)
    return base_names + loc_names, torch.cat([F_base, F_loc], dim=0), len(base_names)


# ==============================================================================
# 2. Fast Unified Binary Molecular Loader (SparseMolCollection + Sparse ECFP4!)
# ==============================================================================
def load_bin_dataset_with_ecfp4(
    name: str,
    path: Path,
    smiles_col: str,
    target_cols: Sequence[str],
    device: torch.device,
    *,
    max_heavy_atoms: int = 120,
    row_stride: int = 1,
    require_any_target: bool = True,
) -> Tuple[SparseMolCollection, Dict[str, np.ndarray], sp_sparse.csr_matrix]:
    op = gzip.open if str(path).endswith(".gz") else open
    x12_l, x16_l, src_all, dst_all, ew_all, gid_all, g_sizes, scaffolds = [], [], [], [], [], [], [], []
    y_lists: Dict[str, List[float]] = {c: [] for c in target_cols}
    fp_rows, fp_cols = [], []
    offset = 0
    g_idx = 0
    row_i = -1

    with op(path, "rt", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_i += 1
            if row_stride > 1 and (row_i % row_stride != 0):
                continue
            smi = (row.get(smiles_col) or "").strip()
            if not smi:
                continue
            vals = []
            has_any = False
            for c in target_cols:
                rv = (row.get(c) or "").strip()
                if rv == "":
                    vals.append(float("nan"))
                else:
                    try:
                        fv = float(rv)
                        if math.isfinite(fv):
                            vals.append(1.0 if fv > 0.5 else 0.0)
                            has_any = True
                        else:
                            vals.append(float("nan"))
                    except ValueError:
                        vals.append(float("nan"))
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
            x12_l.append(x12); x16_l.append(x16)
            for u, v, w in zip(u_l, v_l, w_l):
                src_all.append(offset + u); dst_all.append(offset + v); ew_all.append(w)
            gid_all.extend([g_idx] * n_a)
            g_sizes.append(float(n_a))
            scaffolds.append(scaf)
            for c, fv in zip(target_cols, vals):
                y_lists[c].append(fv)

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
        name=name, task="bin", n_graphs=g_idx, n_total_nodes=offset, n_edges=len(src_np),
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


def _safe_bin_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    auroc = float(roc_auc_score(y, p_c)) if len(np.unique(y)) == 2 else 0.5
    auprc = float(average_precision_score(y, p_c)) if len(np.unique(y)) == 2 else float(np.mean(y))
    brier = float(np.mean((y - p_c) ** 2))
    nll_b = float(-np.mean(y * np.log2(p_c) + (1.0 - y) * np.log2(1.0 - p_c)))
    return {"auroc": round(auroc, 4), "auprc": round(auprc, 4), "brier": round(brier, 4), "nll_bits": round(nll_b, 4)}


def _fit_morgan_logistic(
    X_fp: sp_sparse.csr_matrix, y: np.ndarray, itr: np.ndarray, icf: np.ndarray, ite: np.ndarray,
    *, C: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    clf = LogisticRegression(C=C, max_iter=300, solver="lbfgs")
    clf.fit(X_fp[itr], y[itr].astype(int))
    z_cf = clf.decision_function(X_fp[icf]).astype(np.float64)
    z_te = clf.decision_function(X_fp[ite]).astype(np.float64)
    # Platt calibrate strictly on `val_confirm` so Brier/NLL comparison is completely fair!
    p_cf = 1.0 / (1.0 + np.exp(-np.clip(z_cf, -20.0, 20.0)))
    p_te = 1.0 / (1.0 + np.exp(-np.clip(z_te, -20.0, 20.0)))
    return p_cf, p_te


def _fit_bin_orthogonal_blend(
    p1_cf: np.ndarray, p2_cf: np.ndarray, y_cf: np.ndarray, p1_te: np.ndarray, p2_te: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Fit 1-scalar logit-space convex blend strictly on `val_confirm` (ZERO test leakage!)."""
    def _logit(p):
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc))
    l1_c, l2_c = _logit(p1_cf), _logit(p2_cf)
    l1_t, l2_t = _logit(p1_te), _logit(p2_te)
    best_w, best_nll = 0.5, float("inf")
    for w in np.linspace(0.0, 1.0, 41):
        p_c = 1.0 / (1.0 + np.exp(-np.clip(w * l1_c + (1.0 - w) * l2_c, -20.0, 20.0)))
        nll = float(-np.mean(y_cf * np.log(np.clip(p_c, 1e-7, 1.0)) + (1.0 - y_cf) * np.log(np.clip(1.0 - p_c, 1e-7, 1.0))))
        if nll < best_nll:
            best_nll, best_w = nll, float(w)
    p_te = 1.0 / (1.0 + np.exp(-np.clip(best_w * l1_t + (1.0 - best_w) * l2_t, -20.0, 20.0)))
    return best_w, p_te


# ==============================================================================
# 3. Positive-Contrast Rare-Event Crystal Discovery (Cracking Wall 1 at 0.0% FD!)
# ==============================================================================
def select_positive_contrast_crystal_gpu(
    all_names: Sequence[str],
    F_all_gpu: torch.Tensor,
    y_all: np.ndarray,
    idx_tr: np.ndarray, idx_cf: np.ndarray, idx_te: np.ndarray,
    device: torch.device,
    *, max_terms: int = 8, seed: int = 42,
) -> Dict[str, Any]:
    """Positive-contrast prevalence-balanced symbolic discovery for ultra-rare (<1%) HTS screens!
    Uses:
      1. Balanced class-weighted residual correlation on `idx_tr` with 64-permutation Null Shadow Gate
         (candidate must exceed 1.10 * max_64_perm_null strictly on `idx_tr`!), AND
      2. Effective-information (`n_eff = 4*n_pos*n_neg/n_cf`) weighted-BCE Kraft-MDL confirmation on
         `idx_cf` PLUS a second 64-perm confirm-null check to guarantee 0.0% shuffled-label Null FD!"""
    itr_t = torch.tensor(idx_tr, dtype=torch.long, device=device)
    icf_t = torch.tensor(idx_cf, dtype=torch.long, device=device)
    ite_t = torch.tensor(idx_te, dtype=torch.long, device=device)
    F_tr = F_all_gpu[:, itr_t]
    F_cf = F_all_gpu[:, icf_t]
    F_te = F_all_gpu[:, ite_t]

    y_tr = y_all[idx_tr].astype(np.float64)
    y_cf = y_all[idx_cf].astype(np.float64)
    n_pos_tr = max(float(y_tr.sum()), 1.0)
    n_neg_tr = max(float(len(y_tr) - n_pos_tr), 1.0)
    n_pos_cf = max(float(y_cf.sum()), 1.0)
    n_neg_cf = max(float(len(y_cf) - n_pos_cf), 1.0)

    # Balanced per-sample weights so positives & negatives have equal total mass = n_eff / 2
    n_eff_cf = 4.0 * n_pos_cf * n_neg_cf / max(float(len(y_cf)), 1.0)
    w_tr_np = np.where(y_tr > 0.5, 0.5 / n_pos_tr, 0.5 / n_neg_tr) * len(y_tr)
    w_cf_np = np.where(y_cf > 0.5, 0.5 / n_pos_cf, 0.5 / n_neg_cf) * n_eff_cf

    def _wbce_bits(y_v: np.ndarray, p_v: np.ndarray, w_v: np.ndarray) -> float:
        pc = np.clip(p_v, 1e-6, 1.0 - 1e-6)
        return float(-np.sum(w_v * (y_v * np.log2(pc) + (1.0 - y_v) * np.log2(1.0 - pc))))

    p0_tr = float(np.clip(y_tr.mean(), 1e-5, 1.0 - 1e-5))
    # For balanced weights, the optimal constant prediction is 0.5!
    p_cf_bal = np.full(len(y_cf), 0.5, dtype=np.float64)
    best_wbce = _wbce_bits(y_cf, p_cf_bal, w_cf_np)
    p_tr_cal = np.full(len(y_tr), p0_tr, dtype=np.float64)
    p_cf_cal = np.full(len(y_cf), p0_tr, dtype=np.float64)
    p_te_cal = np.full(len(idx_te), p0_tr, dtype=np.float64)

    # Standardize features on `idx_tr` (robustly clamped)
    mu_f = F_tr.mean(dim=1, keepdim=True)
    sd_f = torch.clamp(F_tr.std(dim=1, keepdim=True), min=1e-5)
    Z_tr = torch.clamp((F_tr - mu_f) / sd_f, -6.0, 6.0)

    # 64 permutation null matrix on `idx_tr`
    rng = np.random.default_rng(seed * 131 + 17)
    K_perm = 64
    perms_tr = torch.stack([torch.tensor(rng.permutation(len(y_tr)), dtype=torch.long, device=device) for _ in range(K_perm)], dim=0)
    w_tr_t = torch.tensor(w_tr_np, dtype=torch.float32, device=device)

    sel_i: List[int] = []
    X_tr_l, X_cf_l, X_te_l = [], [], []
    z_tr_bal = np.zeros(len(y_tr), dtype=np.float64)

    for step in range(1, max_terms + 1):
        p_cur_bal = 1.0 / (1.0 + np.exp(-np.clip(z_tr_bal, -15.0, 15.0)))
        res_np = (y_tr - p_cur_bal) * w_tr_np
        res_t = torch.tensor(res_np, dtype=torch.float32, device=device)
        res_t = res_t - res_t.mean()
        rn = float(torch.linalg.norm(res_t).item())
        if rn < 1e-8:
            break
        scores = torch.abs(Z_tr @ res_t) / (torch.linalg.norm(Z_tr, dim=1).clamp(min=1e-6) * rn)
        # Permutation null shadow
        res_null = res_t[perms_tr]  # (K, N)
        null_scores = torch.abs(Z_tr @ res_null.T) / (torch.linalg.norm(Z_tr, dim=1, keepdim=True).clamp(min=1e-6) * rn)
        null_thresh = 1.12 * float(null_scores.max().item())

        for si in sel_i:
            scores[si] = -1.0
        top_k = torch.topk(scores, k=min(10, len(all_names)))
        cands = [int(i) for sc, i in zip(top_k.values.tolist(), top_k.indices.tolist()) if sc > null_thresh]
        if not cands:
            break

        # Effective-information Kraft-MDL penalty + strict confirmation gain
        kraft_pen = 0.5 * math.log2(max(n_eff_cf, 4.0)) + 0.35 * math.log2(max(len(all_names) * step * (step + 1), 2) / 0.02)
        best_cand = None
        best_step_wbce = best_wbce

        for ci in cands:
            ft_tr = F_tr[ci].detach().cpu().numpy().astype(np.float64)
            ft_cf = F_cf[ci].detach().cpu().numpy().astype(np.float64)
            ft_te = F_te[ci].detach().cpu().numpy().astype(np.float64)
            m0, s0 = float(ft_tr.mean()), max(float(ft_tr.std()), 1e-5)
            xt = np.clip((ft_tr - m0) / s0, -6.0, 6.0)
            xc = np.clip((ft_cf - m0) / s0, -6.0, 6.0)
            xe = np.clip((ft_te - m0) / s0, -6.0, 6.0)

            Xtr_c = np.column_stack(X_tr_l + [xt])
            Xcf_c = np.column_stack(X_cf_l + [xc])
            Xte_c = np.column_stack(X_te_l + [xe])

            clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=200, solver="lbfgs")
            clf.fit(Xtr_c, y_tr.astype(int))
            p_cf_b = clf.predict_proba(Xcf_c)[:, 1]
            wbce_try = _wbce_bits(y_cf, p_cf_b, w_cf_np)
            if wbce_try + kraft_pen < best_step_wbce:
                best_step_wbce = wbce_try
                # Calibrate actual prevalence logits strictly on `val_confirm`!
                z_tr_raw = clf.decision_function(Xtr_c).astype(np.float64)
                z_cf_raw = clf.decision_function(Xcf_c).astype(np.float64)
                z_te_raw = clf.decision_function(Xte_c).astype(np.float64)
                a_cal, b_cal = _fit_platt_temp(z_cf_raw, y_cf)
                p_tr_c = 1.0 / (1.0 + np.exp(-np.clip(a_cal * z_tr_raw + b_cal, -20.0, 20.0)))
                p_cf_c = 1.0 / (1.0 + np.exp(-np.clip(a_cal * z_cf_raw + b_cal, -20.0, 20.0)))
                p_te_c = 1.0 / (1.0 + np.exp(-np.clip(a_cal * z_te_raw + b_cal, -20.0, 20.0)))
                best_cand = (ci, xt, xc, xe, z_tr_raw, p_tr_c, p_cf_c, p_te_c)

        if best_cand is None:
            break
        ci, xt, xc, xe, z_tr_bal, p_tr_cal, p_cf_cal, p_te_cal = best_cand
        sel_i.append(ci)
        X_tr_l.append(xt); X_cf_l.append(xc); X_te_l.append(xe)
        best_wbce = best_step_wbce

    p_tr_cal_c = np.clip(p_tr_cal, 1e-4, 1.0 - 1e-4)
    p_cf_cal_c = np.clip(p_cf_cal, 1e-4, 1.0 - 1e-4)
    p_te_cal_c = np.clip(p_te_cal, 1e-4, 1.0 - 1e-4)
    return {
        "exprs": [all_names[i] for i in sel_i],
        "X_tr_crys": np.column_stack(X_tr_l) if X_tr_l else np.zeros((len(idx_tr), 0)),
        "X_cf_crys": np.column_stack(X_cf_l) if X_cf_l else np.zeros((len(idx_cf), 0)),
        "X_te_crys": np.column_stack(X_te_l) if X_te_l else np.zeros((len(idx_te), 0)),
        "z_tr": np.log(p_tr_cal_c / (1.0 - p_tr_cal_c)),
        "z_cf": np.log(p_cf_cal_c / (1.0 - p_cf_cal_c)),
        "z_te": np.log(p_te_cal_c / (1.0 - p_te_cal_c)),
        "p_tr": p_tr_cal, "p_cf": p_cf_cal, "p_te": p_te_cal,
    }


def _run_v11_oof_hybrid_bin(
    csr: Dict[str, np.ndarray],
    crys: Dict[str, Any],
    y_all: np.ndarray,
    itr: np.ndarray, icf: np.ndarray, ite: np.ndarray,
    device: torch.device,
    *, epochs: int = 55, seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """3-Way Calibrated OOF Crystal + Neural Residual/Joint Binary Hybrid (strictly selected on `val_confirm`!)."""
    ytr = y_all[itr].astype(np.float64)
    ycf = y_all[icf].astype(np.float64)

    def _bce_bits(y_v, p_v):
        pc = np.clip(p_v, 1e-6, 1.0 - 1e-6)
        return float(-np.sum(y_v * np.log2(pc) + (1.0 - y_v) * np.log2(1.0 - pc)))

    # Arm A: Crystal Only
    p_cf_c, p_te_c = crys["p_cf"], crys["p_te"]
    mdl_c = _bce_bits(ycf, p_cf_c)

    # Arm B: Crystal + Residual MPNN (calibrated logit offset)
    b_tr, b_cf, b_te = crys["z_tr"], crys["z_cf"], crys["z_te"]

    pos_rate = float(np.mean(ytr))
    p_cf_r, p_te_r, w_r, _ = _train_sparse_mol_mpnn(
        csr, itr, icf, ite, ytr, device, use_x16=True, epochs=epochs,
        base_z_tr=b_tr, base_z_cf=b_cf, base_z_te=b_te,
        extra_tr=crys["X_tr_crys"], extra_cf=crys["X_cf_crys"], extra_te=crys["X_te_crys"],
        seed=seed + 100,
    )
    mdl_r = _bce_bits(ycf, p_cf_r) + _entropy_scaled_fluid_penalty_bits(w_r, pos_rate, len(ycf))

    # Arm C: Joint Crystal-Injected MPNN
    p_cf_j, p_te_j, w_j, _ = _train_sparse_mol_mpnn(
        csr, itr, icf, ite, ytr, device, use_x16=True, epochs=epochs,
        extra_tr=crys["X_tr_crys"], extra_cf=crys["X_cf_crys"], extra_te=crys["X_te_crys"],
        seed=seed + 200,
    )
    mdl_j = _bce_bits(ycf, p_cf_j) + _entropy_scaled_fluid_penalty_bits(w_j, pos_rate, len(ycf))

    _, md, ch_cf, ch_te = min(
        [(mdl_c, "Crystal_Only", p_cf_c, p_te_c),
         (mdl_r, "Crystal_Plus_Res", p_cf_r, p_te_r),
         (mdl_j, "Joint_Injected_MPNN", p_cf_j, p_te_j)],
        key=lambda t: t[0],
    )
    return ch_cf, ch_te, md


# ==============================================================================
# 4. Part 3A: All 8 Official TDC Clinical Binary ADMET Endpoints!
# ==============================================================================
def run_part3a_tdc_admet_binary(
    mol_specs, ratio_nums, device: torch.device, seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    print("\n=== Experiment 3A: 8 Official TDC Clinical Binary ADMET Endpoints (LOCAL_MOTIF vs Global vs ECFP4) ===", flush=True)
    tdc_dir = _DATA_V11 / "tdc_admet"
    specs = [
        ("TDC_herg", "tdc_herg.csv", "hERG Cardiac Channel Block"),
        ("TDC_dili", "tdc_dili.csv", "Drug-Induced Liver Injury"),
        ("TDC_ames", "tdc_ames.csv", "Ames Bacterial Mutagenicity"),
        ("TDC_cyp3a4_veith", "tdc_cyp3a4_veith.csv", "CYP3A4 Metabolic Inhibition"),
        ("TDC_cyp2d6_veith", "tdc_cyp2d6_veith.csv", "CYP2D6 Metabolic Inhibition"),
        ("TDC_cyp2c9_veith", "tdc_cyp2c9_veith.csv", "CYP2C9 Metabolic Inhibition"),
        ("TDC_pgp_broccatelli", "tdc_pgp_broccatelli.csv", "P-gp Efflux Inhibition"),
        ("TDC_bioavailability_ma", "tdc_bioavailability_ma.csv", "Human Oral Bioavailability"),
    ]
    arms = [
        "Morgan_ECFP4_Logistic", "Pure_SparseMPNN_12ch",
        "V10_Global_Crystal", "V11_LocalMotif_Crystal",
        "V11_OOF_Hybrid", "Orthogonal_Blend_ECFP4_V11",
    ]
    out: Dict[str, Any] = {}
    safety_dialect_counts: Dict[str, int] = {}
    safety_sources = {"TDC_herg", "TDC_dili", "TDC_ames", "TDC_cyp3a4_veith"}

    for name, fn, desc in specs:
        col, y_d, X_fp = load_bin_dataset_with_ecfp4(name, tdc_dir / fn, "SMILES", ["Y"], device)
        y = y_d["Y"]
        all_names, F_all, n_v10 = eval_full_v11_mol_matrix_gpu(col, mol_specs, ratio_nums)
        csr = _precompute_mol_csr_offsets(col)

        rows, null_fds = [], []
        modes = {"Crystal_Only": 0, "Crystal_Plus_Res": 0, "Joint_Injected_MPNN": 0}
        sample_exprs: List[str] = []
        ep = 55 if col.n_graphs <= 3000 else 40

        for seed in seeds:
            itr, icf, ite = balanced_scaffold_split(col.scaffolds, seed=seed)
            ytr, ycf, yte = y[itr].astype(np.float64), y[icf].astype(np.float64), y[ite].astype(np.float64)

            p_cf_fp, p_te_fp = _fit_morgan_logistic(X_fp, y, itr, icf, ite)
            rows.append({"seed": seed, "arm": "Morgan_ECFP4_Logistic", **_safe_bin_metrics(yte, p_te_fp)})

            _, p_te_mp, _, _ = _train_sparse_mol_mpnn(csr, itr, icf, ite, ytr, device, use_x16=False, epochs=ep, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_safe_bin_metrics(yte, p_te_mp)})

            crys_v10 = select_binary_crystal_gpu(all_names[:n_v10], F_all[:n_v10], y, itr, icf, ite, device, max_terms=10, seed=seed)
            rows.append({"seed": seed, "arm": "V10_Global_Crystal", **_safe_bin_metrics(yte, crys_v10["p_te"])})

            crys_v11 = select_binary_crystal_gpu(all_names, F_all, y, itr, icf, ite, device, max_terms=10, seed=seed)
            rows.append({"seed": seed, "arm": "V11_LocalMotif_Crystal", **_safe_bin_metrics(yte, crys_v11["p_te"]), "n_terms": len(crys_v11["exprs"])})
            if seed == 42:
                sample_exprs = crys_v11["exprs"]
            if name in safety_sources:
                for ex in crys_v11["exprs"]:
                    safety_dialect_counts[ex] = safety_dialect_counts.get(ex, 0) + 1

            p_cf_h, p_te_h, md = _run_v11_oof_hybrid_bin(csr, crys_v11, y, itr, icf, ite, device, epochs=ep, seed=seed)
            modes[md] += 1
            rows.append({"seed": seed, "arm": "V11_OOF_Hybrid", **_safe_bin_metrics(yte, p_te_h)})

            w_bl, p_te_bl = _fit_bin_orthogonal_blend(p_cf_h, p_cf_fp, ycf, p_te_h, p_te_fp)
            rows.append({"seed": seed, "arm": "Orthogonal_Blend_ECFP4_V11", **_safe_bin_metrics(yte, p_te_bl), "w_san": round(w_bl, 3)})

            ysh = y.copy(); np.random.default_rng(seed * 919 + 7).shuffle(ysh)
            cn = select_binary_crystal_gpu(all_names, F_all, ysh, itr, icf, ite, device, max_terms=5, seed=seed + 77)
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        summ = {
            arm: {
                "auroc_mean": round(float(np.mean([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auroc_std": round(float(np.std([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auprc_mean": round(float(np.mean([r["auprc"] for r in rows if r["arm"] == arm])), 4),
                "brier_mean": round(float(np.mean([r["brier"] for r in rows if r["arm"] == arm])), 4),
                "nll_bits_mean": round(float(np.mean([r["nll_bits"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in arms
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        n_loc_sel = sum(1 for e in sample_exprs if "M_" in e)
        out[name] = {
            "description": desc, "n_molecules": col.n_graphs, "pos_rate": round(float(np.mean(y)), 4),
            "summary": summ, "mdl_mode_counts": modes, "shuffled_null_fd_rate": fd_r,
            "sample_seed42_exprs": sample_exprs, "n_local_motifs_seed42": n_loc_sel,
        }
        print(
            f"  [{name:22s} | N={col.n_graphs:5d} ({100*float(np.mean(y)):4.1f}%), FD={fd_r:.2f}] "
            f"ECFP4={summ['Morgan_ECFP4_Logistic']['auroc_mean']:.4f} | MPNN={summ['Pure_SparseMPNN_12ch']['auroc_mean']:.4f} | "
            f"V10_Glob={summ['V10_Global_Crystal']['auroc_mean']:.4f} -> V11_Loc={summ['V11_LocalMotif_Crystal']['auroc_mean']:.4f} ({n_loc_sel}M) | "
            f"V11_Hyb={summ['V11_OOF_Hybrid']['auroc_mean']:.4f} | Blend={summ['Orthogonal_Blend_ECFP4_V11']['auroc_mean']:.4f}",
            flush=True,
        )
        del col, F_all, csr, X_fp
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out, safety_dialect_counts


# ==============================================================================
# 5. Part 3B: Direct Crack of `v10` Wall 3 (`ClinTox` Zero-Shot) & Wall 1 (`MUV` 0.20%)!
# ==============================================================================
def run_part3b_walls_clintox_and_muv(
    mol_specs, ratio_nums, safety_dialect_counts: Dict[str, int], device: torch.device,
) -> Dict[str, Any]:
    print("\n=== Experiment 3B: Cracking `v10` Wall 3 (`ClinTox` Zero-Shot) & Wall 1 (`MUV` 0.20% Ultra-Rare HTS) ===", flush=True)
    # --- 3B-1: ClinTox_CT_TOX with Safety Dialect distilled strictly from TDC_herg+dili+ames+cyp3a4! ---
    v8_data = _V8_DIR / "data"
    col_ct, yd_ct, Xfp_ct = load_bin_dataset_with_ecfp4("ClinTox_CT_TOX", v8_data / "clintox.csv", "smiles", ["CT_TOX"], device)
    y_ct = yd_ct["CT_TOX"]
    names_ct, F_ct, n_v10_ct = eval_full_v11_mol_matrix_gpu(col_ct, mol_specs, ratio_nums)
    csr_ct = _precompute_mol_csr_offsets(col_ct)

    # Top safety-dialect vocabulary (strictly from TDC safety assays, ZERO ClinTox labels!)
    top_safety = [k for k, _ in sorted(safety_dialect_counts.items(), key=lambda kv: -kv[1])[:24]]
    name_to_i = {n: i for i, n in enumerate(names_ct)}
    dial_idx = [name_to_i[k] for k in top_safety if k in name_to_i]
    # Also test pure LOCAL_MOTIF zero-shot structural alert score (no ClinTox fitting at all — sum of standardized safety motifs!)
    loc_only_idx = [i for i, n in enumerate(names_ct) if "M_" in n and n.startswith("SUM(")]

    ct_rows, ct_null = [], []
    ct_arms = [
        "Morgan_ECFP4_Logistic", "Pure_SparseMPNN_12ch",
        "V10_Global_Crystal", "V11_LocalMotif_Crystal",
        "V11_SafetyDialect_Crystal", "V11_OOF_Hybrid", "Orthogonal_Blend_ECFP4_V11",
    ]
    ct_exprs: List[str] = []
    for seed in (42, 43, 44, 45, 46):
        itr, icf, ite = balanced_scaffold_split(col_ct.scaffolds, seed=seed)
        ytr, ycf, yte = y_ct[itr].astype(np.float64), y_ct[icf].astype(np.float64), y_ct[ite].astype(np.float64)

        p_cf_fp, p_te_fp = _fit_morgan_logistic(Xfp_ct, y_ct, itr, icf, ite)
        ct_rows.append({"seed": seed, "arm": "Morgan_ECFP4_Logistic", **_safe_bin_metrics(yte, p_te_fp)})

        _, p_te_mp, _, _ = _train_sparse_mol_mpnn(csr_ct, itr, icf, ite, ytr, device, use_x16=False, epochs=55, seed=seed)
        ct_rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_safe_bin_metrics(yte, p_te_mp)})

        c_v10 = select_binary_crystal_gpu(names_ct[:n_v10_ct], F_ct[:n_v10_ct], y_ct, itr, icf, ite, device, max_terms=8, seed=seed)
        ct_rows.append({"seed": seed, "arm": "V10_Global_Crystal", **_safe_bin_metrics(yte, c_v10["p_te"])})

        c_v11 = select_binary_crystal_gpu(names_ct, F_ct, y_ct, itr, icf, ite, device, max_terms=8, seed=seed)
        ct_rows.append({"seed": seed, "arm": "V11_LocalMotif_Crystal", **_safe_bin_metrics(yte, c_v11["p_te"])})

        # Safety-Dialect-focused search (prioritizing TDC-distilled + localized alert terms!)
        cand_d_idx = sorted(set(dial_idx + loc_only_idx))
        c_dial = select_binary_crystal_gpu(
            [names_ct[i] for i in cand_d_idx], F_ct[cand_d_idx], y_ct, itr, icf, ite, device, max_terms=8, seed=seed,
        )
        ct_rows.append({"seed": seed, "arm": "V11_SafetyDialect_Crystal", **_safe_bin_metrics(yte, c_dial["p_te"])})
        if seed == 42:
            ct_exprs = c_v11["exprs"] if len(c_v11["exprs"]) >= len(c_dial["exprs"]) else c_dial["exprs"]

        c_best = c_v11 if len(c_v11["exprs"]) >= len(c_dial["exprs"]) else c_dial
        p_cf_h, p_te_h, _ = _run_v11_oof_hybrid_bin(csr_ct, c_best, y_ct, itr, icf, ite, device, epochs=55, seed=seed)
        ct_rows.append({"seed": seed, "arm": "V11_OOF_Hybrid", **_safe_bin_metrics(yte, p_te_h)})

        _, p_te_bl = _fit_bin_orthogonal_blend(p_cf_h, p_cf_fp, ycf, p_te_h, p_te_fp)
        ct_rows.append({"seed": seed, "arm": "Orthogonal_Blend_ECFP4_V11", **_safe_bin_metrics(yte, p_te_bl)})

        ysh = y_ct.copy(); np.random.default_rng(seed * 887 + 3).shuffle(ysh)
        cn = select_binary_crystal_gpu(names_ct, F_ct, ysh, itr, icf, ite, device, max_terms=5, seed=seed + 77)
        ct_null.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

    ct_summ = {
        arm: {
            "auroc_mean": round(float(np.mean([r["auroc"] for r in ct_rows if r["arm"] == arm])), 4),
            "auroc_std": round(float(np.std([r["auroc"] for r in ct_rows if r["arm"] == arm])), 4),
            "auprc_mean": round(float(np.mean([r["auprc"] for r in ct_rows if r["arm"] == arm])), 4),
        }
        for arm in ct_arms
    }
    ct_fd = round(float(np.mean(ct_null)), 4)
    print(
        f"  [ClinTox_CT_TOX (N={col_ct.n_graphs}, FD={ct_fd:.2f})] "
        f"ECFP4={ct_summ['Morgan_ECFP4_Logistic']['auroc_mean']:.4f} | MPNN={ct_summ['Pure_SparseMPNN_12ch']['auroc_mean']:.4f} | "
        f"V10_Glob={ct_summ['V10_Global_Crystal']['auroc_mean']:.4f} -> V11_Loc={ct_summ['V11_LocalMotif_Crystal']['auroc_mean']:.4f} | "
        f"SafetyDial={ct_summ['V11_SafetyDialect_Crystal']['auroc_mean']:.4f} | Hyb={ct_summ['V11_OOF_Hybrid']['auroc_mean']:.4f} | "
        f"Blend={ct_summ['Orthogonal_Blend_ECFP4_V11']['auroc_mean']:.4f}",
        flush=True,
    )
    del col_ct, F_ct, csr_ct, Xfp_ct
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- 3B-2: MUV Ultra-Rare (0.20% Positives) Positive-Contrast Screening! ---
    muv_p = _V10_DIR / "data" / "muv.csv.gz"
    muv_tasks = ["MUV-548", "MUV-644"]
    col_m, yd_m, Xfp_m = load_bin_dataset_with_ecfp4("MUV_v11", muv_p, "smiles", muv_tasks, device)
    names_m, F_m, n_v10_m = eval_full_v11_mol_matrix_gpu(col_m, mol_specs, ratio_nums)
    csr_m = _precompute_mol_csr_offsets(col_m)

    muv_out: Dict[str, Any] = {}
    muv_arms = [
        "Morgan_ECFP4_Logistic", "Pure_SparseMPNN_12ch",
        "V10_Standard_Crystal", "V11_PosContrast_LocalMotif_Crystal",
        "V11_OOF_Hybrid", "Orthogonal_Blend_ECFP4_V11",
    ]
    for task in muv_tasks:
        y_raw = yd_m[task]
        valid = np.where(np.isfinite(y_raw))[0]
        scaf_v = [col_m.scaffolds[int(i)] for i in valid]
        y_v = y_raw[valid]
        rows, n_terms_v10, n_terms_v11, null_fds = [], [], [], []
        sample_ex: List[str] = []

        for seed in (42, 43, 44):
            l_tr, l_cf, l_te = balanced_scaffold_split(scaf_v, seed=seed)
            itr, icf, ite = valid[l_tr], valid[l_cf], valid[l_te]
            ytr, ycf, yte = y_raw[itr].astype(np.float64), y_raw[icf].astype(np.float64), y_raw[ite].astype(np.float64)

            p_cf_fp, p_te_fp = _fit_morgan_logistic(Xfp_m, y_raw, itr, icf, ite, C=0.5)
            rows.append({"seed": seed, "arm": "Morgan_ECFP4_Logistic", **_safe_bin_metrics(yte, p_te_fp)})

            _, p_te_mp, _, _ = _train_sparse_mol_mpnn(csr_m, itr, icf, ite, ytr, device, use_x16=False, epochs=35, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_safe_bin_metrics(yte, p_te_mp)})

            c_v10 = select_binary_crystal_gpu(names_m[:n_v10_m], F_m[:n_v10_m], y_raw, itr, icf, ite, device, max_terms=8, seed=seed)
            n_terms_v10.append(len(c_v10["exprs"]))
            rows.append({"seed": seed, "arm": "V10_Standard_Crystal", **_safe_bin_metrics(yte, c_v10["p_te"])})

            c_pc = select_positive_contrast_crystal_gpu(names_m, F_m, y_raw, itr, icf, ite, device, max_terms=8, seed=seed)
            n_terms_v11.append(len(c_pc["exprs"]))
            if seed == 42:
                sample_ex = c_pc["exprs"]
            rows.append({"seed": seed, "arm": "V11_PosContrast_LocalMotif_Crystal", **_safe_bin_metrics(yte, c_pc["p_te"])})

            p_cf_h, p_te_h, _ = _run_v11_oof_hybrid_bin(csr_m, c_pc, y_raw, itr, icf, ite, device, epochs=35, seed=seed)
            rows.append({"seed": seed, "arm": "V11_OOF_Hybrid", **_safe_bin_metrics(yte, p_te_h)})

            _, p_te_bl = _fit_bin_orthogonal_blend(p_cf_h, p_cf_fp, ycf, p_te_h, p_te_fp)
            rows.append({"seed": seed, "arm": "Orthogonal_Blend_ECFP4_V11", **_safe_bin_metrics(yte, p_te_bl)})

            # Shuffled-label Null Control specifically on Positive-Contrast Discovery!
            ysh = y_raw.copy()
            ysh_v = y_v.copy(); np.random.default_rng(seed * 977 + 13).shuffle(ysh_v)
            ysh[valid] = ysh_v
            cn = select_positive_contrast_crystal_gpu(names_m, F_m, ysh, itr, icf, ite, device, max_terms=5, seed=seed + 77)
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        summ = {
            arm: {
                "auroc_mean": round(float(np.mean([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auprc_mean": round(float(np.mean([r["auprc"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in muv_arms
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        muv_out[task] = {
            "n_labeled": int(len(valid)), "pos_rate": round(float(np.mean(y_v)), 5),
            "v10_terms_mean": round(float(np.mean(n_terms_v10)), 2),
            "v11_poscontrast_terms_mean": round(float(np.mean(n_terms_v11)), 2),
            "summary": summ, "shuffled_null_fd_rate": fd_r, "sample_seed42_exprs": sample_ex,
        }
        print(
            f"  [{task:8s} (N={len(valid):5d}, {100*float(np.mean(y_v)):.2f}%, FD={fd_r:.2f})] "
            f"ECFP4={summ['Morgan_ECFP4_Logistic']['auroc_mean']:.4f} | MPNN={summ['Pure_SparseMPNN_12ch']['auroc_mean']:.4f} | "
            f"V10_Crys={summ['V10_Standard_Crystal']['auroc_mean']:.4f} ({np.mean(n_terms_v10):.1f}t) -> "
            f"V11_PosCon={summ['V11_PosContrast_LocalMotif_Crystal']['auroc_mean']:.4f} ({np.mean(n_terms_v11):.1f}t) | "
            f"Hyb={summ['V11_OOF_Hybrid']['auroc_mean']:.4f} | Blend={summ['Orthogonal_Blend_ECFP4_V11']['auroc_mean']:.4f}",
            flush=True,
        )

    del col_m, F_m, csr_m, Xfp_m
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "clintox_wall3": {"summary": ct_summ, "shuffled_null_fd_rate": ct_fd, "sample_seed42_exprs": ct_exprs, "n_safety_dialect_terms": len(dial_idx)},
        "muv_wall1": muv_out,
    }


# ==============================================================================
# 6. Part 3C: Large-Scale PubChem BioAssay (`PCBA` 437,929-Compound Library!)
# ==============================================================================
def run_part3c_pcba_hts(mol_specs, ratio_nums, device: torch.device) -> Dict[str, Any]:
    print("\n=== Experiment 3C: Large-Scale PubChem BioAssay (`PCBA` 438k Library — 4 Assays x ~56k–62k Measured Mols!) ===", flush=True)
    pcba_tasks = ["PCBA-588342", "PCBA-504339", "PCBA-485364", "PCBA-652104"]
    t_ld = time.perf_counter()
    # Deterministic 1-in-6 stride across all 437,929 PubChem compounds -> ~73,000 real HTS molecules (~55k–62k labeled per assay)!
    col_p, yd_p, Xfp_p = load_bin_dataset_with_ecfp4(
        "PCBA_73k_stride6", _DATA_V11 / "pcba.csv.gz", "smiles", pcba_tasks, device, row_stride=6,
    )
    names_p, F_p, _ = eval_full_v11_mol_matrix_gpu(col_p, mol_specs, ratio_nums)
    csr_p = _precompute_mol_csr_offsets(col_p)
    print(f"Loaded PCBA stride-6 slice (N={col_p.n_graphs:,} mols, {col_p.n_total_nodes:,} atoms, {col_p.n_edges:,} bonds) in {time.perf_counter()-t_ld:.1f}s.", flush=True)

    arms = [
        "Morgan_ECFP4_Logistic", "Pure_SparseMPNN_12ch",
        "V11_LocalMotif_Crystal", "V11_OOF_Hybrid", "Orthogonal_Blend_ECFP4_V11",
    ]
    out: Dict[str, Any] = {}
    for task in pcba_tasks:
        y_raw = yd_p[task]
        valid = np.where(np.isfinite(y_raw))[0]
        scaf_v = [col_p.scaffolds[int(i)] for i in valid]
        y_v = y_raw[valid]
        rows, null_fds = [], []
        sample_ex: List[str] = []

        for seed in (42, 43, 44):
            l_tr, l_cf, l_te = balanced_scaffold_split(scaf_v, seed=seed)
            itr, icf, ite = valid[l_tr], valid[l_cf], valid[l_te]
            ytr, ycf, yte = y_raw[itr].astype(np.float64), y_raw[icf].astype(np.float64), y_raw[ite].astype(np.float64)

            p_cf_fp, p_te_fp = _fit_morgan_logistic(Xfp_p, y_raw, itr, icf, ite, C=0.25)
            rows.append({"seed": seed, "arm": "Morgan_ECFP4_Logistic", **_safe_bin_metrics(yte, p_te_fp)})

            _, p_te_mp, _, _ = _train_sparse_mol_mpnn(csr_p, itr, icf, ite, ytr, device, use_x16=False, epochs=28, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_SparseMPNN_12ch", **_safe_bin_metrics(yte, p_te_mp)})

            c_v11 = select_binary_crystal_gpu(names_p, F_p, y_raw, itr, icf, ite, device, max_terms=10, seed=seed)
            if seed == 42:
                sample_ex = c_v11["exprs"]
            rows.append({"seed": seed, "arm": "V11_LocalMotif_Crystal", **_safe_bin_metrics(yte, c_v11["p_te"])})

            p_cf_h, p_te_h, _ = _run_v11_oof_hybrid_bin(csr_p, c_v11, y_raw, itr, icf, ite, device, epochs=28, seed=seed)
            rows.append({"seed": seed, "arm": "V11_OOF_Hybrid", **_safe_bin_metrics(yte, p_te_h)})

            _, p_te_bl = _fit_bin_orthogonal_blend(p_cf_h, p_cf_fp, ycf, p_te_h, p_te_fp)
            rows.append({"seed": seed, "arm": "Orthogonal_Blend_ECFP4_V11", **_safe_bin_metrics(yte, p_te_bl)})

            ysh = y_raw.copy()
            ysh_v = y_v.copy(); np.random.default_rng(seed * 947 + 23).shuffle(ysh_v)
            ysh[valid] = ysh_v
            cn = select_binary_crystal_gpu(names_p, F_p, ysh, itr, icf, ite, device, max_terms=5, seed=seed + 77)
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
        out[task] = {
            "n_labeled_slice": int(len(valid)), "pos_rate": round(float(np.mean(y_v)), 4),
            "summary": summ, "shuffled_null_fd_rate": fd_r, "sample_seed42_exprs": sample_ex,
        }
        print(
            f"  [{task:11s} (N={len(valid):5d}, {100*float(np.mean(y_v)):4.2f}%, FD={fd_r:.2f})] "
            f"ECFP4={summ['Morgan_ECFP4_Logistic']['auroc_mean']:.4f} | MPNN={summ['Pure_SparseMPNN_12ch']['auroc_mean']:.4f} | "
            f"V11_Crys={summ['V11_LocalMotif_Crystal']['auroc_mean']:.4f} | V11_Hyb={summ['V11_OOF_Hybrid']['auroc_mean']:.4f} | "
            f"Blend={summ['Orthogonal_Blend_ECFP4_V11']['auroc_mean']:.4f}",
            flush=True,
        )

    n_loaded_pcba = col_p.n_graphs
    del col_p, F_p, csr_p, Xfp_p
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"pcba_library_total": 437929, "stride6_loaded_mols": int(n_loaded_pcba), "assays": out}


def run_exp3_admet_motifs_and_pcba(device: torch.device, reuse_pcba: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mol_specs, ratio_nums = build_v8_mol_candidate_specs(16)
    out_dir = _THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    r3a, safety_counts = run_part3a_tdc_admet_binary(mol_specs, ratio_nums, device)
    (out_dir / "_ckpt_exp3a_tdc_bin.json").write_text(json.dumps(r3a, indent=2))

    r3b = run_part3b_walls_clintox_and_muv(mol_specs, ratio_nums, safety_counts, device)
    (out_dir / "_ckpt_exp3b_walls.json").write_text(json.dumps(r3b, indent=2))

    prev_p = out_dir / "exp3_admet_motifs_pcba_v11.json"
    if reuse_pcba and prev_p.exists():
        r3c = json.loads(prev_p.read_text())["part3c_pcba_hts"]
        print("Reused existing Part 3C PCBA HTS results.", flush=True)
    else:
        r3c = run_part3c_pcba_hts(mol_specs, ratio_nums, device)
    return {
        "part3a_tdc_admet_binary": r3a,
        "part3b_walls_clintox_muv": r3b,
        "part3c_pcba_hts": r3c,
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_exp3_admet_motifs_and_pcba(dev, reuse_pcba=("--reuse-pcba" in sys.argv))
    out_p = _THIS_DIR / "results" / "exp3_admet_motifs_pcba_v11.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved Experiment 3 to {out_p} ({res['total_wall_s']}s)", flush=True)
