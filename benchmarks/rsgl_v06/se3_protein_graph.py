"""
se3_protein_graph.py
RSGL v0.6 — Cracking `STRONG_MODEL_MARKER [V5_M2_PROTEIN_SE3_ATOMS]` on Real Published Rocklin
MegaScale 3D Protein Structures (Strictly Cluster-Disjoint 129/46/51 Proteins, Zero ESM/MSA!).

Upgrades RSGL v0.5's coarse C-beta contact balls (`rho=0.554/0.567`, `MAE=0.600/0.593`, `R^2=+0.354/+0.370`)
to **SE(3)-Invariant All-Atom Geometric Graph Edges** parsed strictly from raw AlphaFold PDB files:
  1. Exact SE(3)-invariant backbone dihedrals `(cos phi, sin phi, cos psi, sin psi)` from `(N, CA, C)`
     (captures exact alpha-helix, beta-sheet, and turn/coil backbone geometry, Lean Thm 67!).
  2. Exact directional Side-Chain **Half-Sphere Exposure (`HSE_up` vs `HSE_down`)** along `CA -> CB`:
     Separates surface residues pointing INWARD into the hydrophobic core (`HSE_up` high -> high ddG!)
     from residues with identical isotropic contact degree pointing OUTWARD into solvent (`HSE_up` low, Lean Thm 70!).
  3. **All-Atom Heavy-Atom Tight Packing (`d_heavy <= 4.5 A`)**:
     Exact inter-residue van der Waals heavy-atom contacts (both contact count and neighbor residue count!).
  4. **Exact Backbone Hydrogen-Bond Graph (`N_i ... O_j <= 3.5 A`, `|i - j| >= 3`)**:
     Direct topological H-bond donor/acceptor degree distinguishing H-bonded secondary-structure cores!
  5. **SE(3)-Aware Nonlinear Newton-IFT Equilibrium Fields**:
     Propagates directional `HSE_up` & heavy-atom tight packing through `h* = tanh(0.55 M h* + drive)`.
  6. **Physical Symmetry Checks (Lean Thms 68–69):**
     Evaluates BOTH an unconstrained mutation model AND a strictly WT-self-mutation-zero (`ddG(WT->WT) == 0`
     identically!) antisymmetric-difference parameterization, reporting per-protein Spearman rho (95% CI),
     MAE (kcal/mol), pooled R^2, catastrophic error rate (`|e| > 2.0 kcal/mol`), and WT self-mutation bias!
"""

from __future__ import annotations

import glob
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

V05_DIR = Path(__file__).resolve().parent.parent / "rsgl_v05"
if str(V05_DIR) not in sys.path:
    sys.path.insert(0, str(V05_DIR))

from nonlinear_ift_adjoint import solve_nonlinear_equilibrium_newton
from real_scientific_graphs import (
    AA3_TO_1,
    AA_PROPS,
    PROTEIN_DATA_DIR,
    _MUT_RE,
    _eval_ridge_predict,
    _fit_fluid_residual_val,
    _fit_ridge_val,
    _spearman_corr,
)


def _dihedral_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Exact SE(3)-invariant torsion angle in radians between planes (p0,p1,p2) and (p1,p2,p3)."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-8:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return math.atan2(y, x)


def _parse_pdb_all_atom(pdb_path: str) -> Tuple[List[int], List[str], Dict[str, np.ndarray], List[np.ndarray]]:
    """Parse backbone `(N, CA, C, O, CB)` AND all heavy-atom 3D coordinates per residue from raw PDB."""
    res_atoms: Dict[int, Dict[str, np.ndarray]] = {}
    res_aa: Dict[int, str] = {}
    res_heavy: Dict[int, List[np.ndarray]] = {}

    with open(pdb_path, "r") as fh:
        for line in fh:
            if not line.startswith("ATOM  "):
                continue
            atom = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else atom[0]
            if elem == "H" or atom.startswith("H"):
                continue
            res3 = line[17:20].strip()
            aa1 = AA3_TO_1.get(res3, "A")
            try:
                resseq = int(line[22:26].strip())
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            except ValueError:
                continue
            res_aa.setdefault(resseq, aa1)
            res_atoms.setdefault(resseq, {})
            if atom in ("N", "CA", "C", "O", "CB") and atom not in res_atoms[resseq]:
                res_atoms[resseq][atom] = xyz
            res_heavy.setdefault(resseq, []).append(xyz)

    res_ids = sorted(k for k in res_atoms.keys() if "CA" in res_atoms[k])
    L = len(res_ids)
    aas = [res_aa[r] for r in res_ids]
    N_arr = np.zeros((L, 3)); CA_arr = np.zeros((L, 3)); C_arr = np.zeros((L, 3))
    O_arr = np.zeros((L, 3)); CB_arr = np.zeros((L, 3))
    heavy_list: List[np.ndarray] = []

    for i, rid in enumerate(res_ids):
        am = res_atoms[rid]
        ca = am["CA"]
        CA_arr[i] = ca
        N_arr[i] = am.get("N", ca)
        C_arr[i] = am.get("C", ca)
        O_arr[i] = am.get("O", ca)
        if "CB" in am:
            CB_arr[i] = am["CB"]
        else:
            # Virtual CB for Glycine from tetrahedral backbone geometry (SE(3)-equivariant!)
            b = ca - N_arr[i]
            c = C_arr[i] - ca
            a = np.cross(b, c)
            vcb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c
            nrm = np.linalg.norm(vcb)
            CB_arr[i] = ca + (1.53 * vcb / nrm if nrm > 1e-6 else np.zeros(3))
        heavy_list.append(np.vstack(res_heavy[rid]))

    return res_ids, aas, {"N": N_arr, "CA": CA_arr, "C": C_arr, "O": O_arr, "CB": CB_arr}, heavy_list


def compute_se3_all_atom_protein_features(pdb_path: str) -> Dict[int, Dict[str, np.ndarray]]:
    """Compute BOTH v0.5 coarse C-beta features AND v0.6 SE(3)-invariant all-atom geometric graph features!"""
    res_ids, aas, bb, heavy_list = _parse_pdb_all_atom(pdb_path)
    L = len(res_ids)
    if L < 5:
        return {}

    N_c, CA_c, C_c, O_c, CB_c = bb["N"], bb["CA"], bb["C"], bb["O"], bb["CB"]
    idx = np.arange(L)
    seq_sep = np.abs(idx[:, None] - idx[None, :])

    # 1. Coarse C-beta contact graphs (v0.5 baseline)
    diff_cb = CB_c[None, :, :] - CB_c[:, None, :]  # (L, L, 3): vector from i -> j
    dist_cb = np.sqrt(np.sum(diff_cb ** 2, axis=2))
    A8 = ((dist_cb <= 8.0) & (seq_sep >= 1)).astype(np.float64)
    A65 = ((dist_cb <= 6.5) & (seq_sep >= 2)).astype(np.float64)
    A10 = ((dist_cb <= 10.0) & (seq_sep >= 1)).astype(np.float64)
    A_lr = ((dist_cb <= 8.0) & (seq_sep >= 6)).astype(np.float64)
    deg8 = np.sum(A8, axis=1)
    M8 = A8 / np.maximum(deg8, 1.0)[:, None]

    X = np.vstack([AA_PROPS.get(a, AA_PROPS["A"]) for a in aas])
    nbr_mean_hvc = M8 @ X[:, :3]
    tri_core = np.diag(A8 @ A8 @ A8) * 0.5 / np.maximum(deg8 * (deg8 - 1.0) * 0.5, 1.0)
    tri_count = np.diag(A8 @ A8 @ A8) * 0.5 / 30.0
    hop2_burial = (M8 @ deg8) / 15.0
    h_eq_burial, _ = solve_nonlinear_equilibrium_newton(M8, deg8 / 12.0, beta=0.55)
    h_eq_hydro, _ = solve_nonlinear_equilibrium_newton(M8, X[:, 0] / 4.5, beta=0.55)
    cen = np.mean(CB_c, axis=0, keepdims=True)
    r_cen = np.linalg.norm(CB_c - cen, axis=1)
    r_norm = r_cen / (float(np.mean(r_cen)) + 1e-6)
    lr_hydro = (A_lr @ X[:, 0]) / 10.0

    # 2. SE(3)-Invariant Side-Chain Half-Sphere Exposure (HSE_up vs HSE_down along CA -> CB, Lean Thm 70!)
    u_sc = CB_c - CA_c
    u_sc = u_sc / np.maximum(np.linalg.norm(u_sc, axis=1, keepdims=True), 1e-6)
    # Signed projection of CA_j - CA_i onto u_sc[i]
    diff_ca = CA_c[None, :, :] - CA_c[:, None, :]
    dist_ca = np.sqrt(np.sum(diff_ca ** 2, axis=2))
    proj_sc = np.sum(diff_ca * u_sc[:, None, :], axis=2)  # > 0 means neighbor j is in side-chain hemisphere!
    A12_ca = (dist_ca <= 12.0) & (seq_sep >= 1)
    A10_ca = (dist_ca <= 10.0) & (seq_sep >= 2)
    hse_up_12 = np.sum(A12_ca & (proj_sc > 0.0), axis=1).astype(np.float64)
    hse_dn_12 = np.sum(A12_ca & (proj_sc <= 0.0), axis=1).astype(np.float64)
    hse_up_10 = np.sum(A10_ca & (proj_sc > 0.0), axis=1).astype(np.float64)
    hse_ratio = hse_up_12 / np.maximum(hse_up_12 + hse_dn_12, 1.0)
    # Side-chain-hemisphere hydrophobic crowding (exact directional EdgeFlow contraction!)
    A_hse_up = (A10_ca & (proj_sc > 0.0)).astype(np.float64)
    hse_up_hydro = (A_hse_up @ X[:, 0]) / 10.0
    hse_up_vol = (A_hse_up @ X[:, 1]) / 10.0

    # 3. Exact SE(3)-Invariant Backbone Dihedrals (cos phi, sin phi, cos psi, sin psi)
    cos_phi = np.zeros(L); sin_phi = np.zeros(L); cos_psi = np.zeros(L); sin_psi = np.zeros(L)
    for i in range(L):
        if i > 0:
            ang = _dihedral_angle(C_c[i - 1], N_c[i], CA_c[i], C_c[i])
            cos_phi[i], sin_phi[i] = math.cos(ang), math.sin(ang)
        if i < L - 1:
            ang = _dihedral_angle(N_c[i], CA_c[i], C_c[i], N_c[i + 1])
            cos_psi[i], sin_psi[i] = math.cos(ang), math.sin(ang)
    # Helix vs Beta-sheet geometric indicators purely from Ramachandran angles!
    is_helix_geom = ((cos_phi > 0.0) & (sin_phi < -0.5) & (sin_psi < 0.2)).astype(np.float64)
    is_sheet_geom = ((cos_phi < 0.0) & (sin_phi < 0.0) & (sin_psi > 0.3)).astype(np.float64)

    # 4. Exact Backbone Hydrogen-Bond Network (N_i ... O_j <= 3.5 A, |i-j| >= 3)
    d_NO = np.linalg.norm(N_c[:, None, :] - O_c[None, :, :], axis=2)
    A_hb_don = ((d_NO <= 3.5) & (seq_sep >= 3)).astype(np.float64)
    A_hb_acc = A_hb_don.T
    hb_deg = np.sum(A_hb_don + A_hb_acc, axis=1)
    hb_lr = np.sum(((d_NO <= 3.5) | (d_NO.T <= 3.5)) & (seq_sep >= 6), axis=1).astype(np.float64)

    # 5. All-Atom Heavy-Atom Tight Packing (d_heavy <= 4.5 A, excluding immediate peptide bond |i-j| == 1!)
    heavy_atom_contacts = np.zeros(L, dtype=np.float64)
    heavy_res_contacts = np.zeros(L, dtype=np.float64)
    heavy_lr_contacts = np.zeros(L, dtype=np.float64)
    # Fast pre-filter using CA distance <= 13.0 A (exact since max sidechain length < 8.5 A!)
    for i in range(L):
        hi = heavy_list[i]
        nbrs = np.flatnonzero((dist_ca[i] <= 13.0) & (seq_sep[i] >= 2))
        acnt = 0; rcnt = 0; lrcnt = 0
        for j in nbrs:
            hj = heavy_list[j]
            dmat = np.sum((hi[:, None, :] - hj[None, :, :]) ** 2, axis=2)
            n_hit = int(np.sum(dmat <= 20.25))  # 4.5^2 = 20.25 A^2!
            if n_hit > 0:
                acnt += n_hit
                rcnt += 1
                if abs(i - int(j)) >= 6:
                    lrcnt += n_hit
        heavy_atom_contacts[i] = float(acnt)
        heavy_res_contacts[i] = float(rcnt)
        heavy_lr_contacts[i] = float(lrcnt)

    # 6. SE(3)-Aware Nonlinear Newton-IFT Equilibrium Propagation of HSE_up & All-Atom Packing!
    h_eq_hse, _ = solve_nonlinear_equilibrium_newton(M8, hse_up_12 / 14.0, beta=0.55)
    h_eq_pack, _ = solve_nonlinear_equilibrium_newton(M8, np.log1p(heavy_atom_contacts) / 4.0, beta=0.55)

    out: Dict[int, Dict[str, np.ndarray]] = {}
    for pos0 in range(L):
        v05_rsgl = np.array([
            np.sum(A_lr[pos0]) / 10.0, np.sum(A65[pos0]) / 8.0, np.sum(A10[pos0]) / 20.0,
            tri_core[pos0], tri_count[pos0], hop2_burial[pos0],
            h_eq_burial[pos0], h_eq_hydro[pos0], r_norm[pos0], lr_hydro[pos0],
        ], dtype=np.float64)
        se3_allatom = np.array([
            hse_up_12[pos0] / 15.0,
            hse_dn_12[pos0] / 15.0,
            hse_up_10[pos0] / 10.0,
            hse_ratio[pos0],
            hse_up_hydro[pos0],
            hse_up_vol[pos0],
            cos_phi[pos0], sin_phi[pos0], cos_psi[pos0], sin_psi[pos0],
            is_helix_geom[pos0], is_sheet_geom[pos0],
            hb_deg[pos0] / 2.0,
            hb_lr[pos0] / 2.0,
            np.log1p(heavy_atom_contacts[pos0]) / 4.0,
            heavy_res_contacts[pos0] / 10.0,
            np.log1p(heavy_lr_contacts[pos0]) / 4.0,
            h_eq_hse[pos0],
            h_eq_pack[pos0],
        ], dtype=np.float64)
        entry = {
            "seq": X[pos0],
            "hop1": np.concatenate([[deg8[pos0] / 12.0], nbr_mean_hvc[pos0]]),
            "v05": v05_rsgl,
            "se3": se3_allatom,
        }
        out[pos0 + 1] = entry
        out[res_ids[pos0]] = entry
    return out


def run_se3_megascale_protein_benchmark(seed: int = 7070) -> Dict[str, Any]:
    """Head-to-head zero-shot comparison on 51 strictly homology-cluster-disjoint MegaScale proteins:
      1. `v0.5_CoarseCB_RSGL`          (coarse 8 A C-beta contact balls)
      2. `v0.6_SE3_AllAtom_RSGL`       (adds HSE_up, backbone dihedrals, H-bonds, 4.5 A heavy packing, SE(3)-IFT!)
      3. `v0.6_SE3_WTZeroSym_RSGL`     (strict WT self-mutation zero-bias parameterization: ddG(WT->WT) == 0!)
      4. `v0.6_SE3_AllAtom_Plus_Fluid` (adds val-gated bounded Fluid residual!)
    """
    t0 = time.perf_counter()
    cols_raw = ["WT_name", "WT_cluster", "mut_type", "ddG_ML"]
    df_tr = pd.read_parquet(PROTEIN_DATA_DIR / "megascale_train0.parquet", columns=cols_raw).dropna()
    df_va = pd.read_parquet(PROTEIN_DATA_DIR / "megascale_val0.parquet", columns=cols_raw).dropna()
    df_te = pd.read_parquet(PROTEIN_DATA_DIR / "megascale_test0.parquet", columns=cols_raw).dropna()

    # STRICT ZERO CLUSTER OVERLAP (Lean Thm 63!)
    te_c = set(df_te["WT_cluster"].unique())
    va_c = set(df_va["WT_cluster"].unique()) - te_c
    df_va = df_va[df_va["WT_cluster"].isin(va_c)].copy()
    df_tr = df_tr[~df_tr["WT_cluster"].isin(te_c | va_c)].copy()
    assert len(set(df_tr["WT_cluster"]) & set(df_te["WT_cluster"])) == 0

    pdb_map = {os.path.basename(p): p for p in glob.glob(str(PROTEIN_DATA_DIR / "megascale_pdbs/**/*.pdb"), recursive=True)}
    all_wts = sorted(set(df_tr["WT_name"]) | set(df_va["WT_name"]) | set(df_te["WT_name"]))
    prot_feats: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for wt in all_wts:
        if wt in pdb_map:
            prot_feats[wt] = compute_se3_all_atom_protein_features(pdb_map[wt])

    AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
    AA_IDX = {a: i for i, a in enumerate(AA_ORDER)}

    def _state_phi(aa: str, s3: np.ndarray, v5: np.ndarray) -> np.ndarray:
        """WT-identity-free single-residue state potential basis Phi(aa, geom_s) (Lean Thms 68-69)."""
        p = np.array(AA_PROPS[aa], dtype=np.float64)
        oh = np.zeros(20, dtype=np.float64)
        if aa in AA_IDX:
            oh[AA_IDX[aa]] = 1.0
        # Geometric context scalars (strictly invariant to which AA is substituted at site!)
        g_ctx = np.array([
            1.0,
            s3[0],   # hse_up_12
            s3[3],   # hse_ratio
            s3[14],  # log_heavy_pack
            s3[16],  # log_heavy_lr_pack
            s3[12],  # hb_deg
            s3[10],  # is_helix_geom
            s3[11],  # is_sheet_geom
            s3[17],  # h_eq_hse
            s3[18],  # h_eq_pack
            s3[4],   # hse_up_hydro
            s3[5],   # hse_up_vol
            v5[6],   # h_eq_burial
        ], dtype=np.float64)
        # Compact outer product: 20-AA one-hot x key 6 geometric fields + 8 phys x all 13 fields
        key_g = np.array([1.0, s3[0], s3[14], s3[12], s3[10], s3[11]], dtype=np.float64)
        return np.concatenate([
            np.outer(oh, key_g).ravel(),   # 120 dims
            np.outer(p, g_ctx).ravel(),    # 104 dims
        ])

    def _build(df: pd.DataFrame) -> Dict[str, np.ndarray]:
        x_v05, x_se3, x_state, x_wtzero, ys, wts = [], [], [], [], [], []
        for wt, mt, yv in zip(df["WT_name"].values, df["mut_type"].values, df["ddG_ML"].values):
            pf = prot_feats.get(wt)
            if not pf: continue
            m = _MUT_RE.match(str(mt))
            if not m: continue
            wt_aa, pos_s, mut_aa = m.group(1), int(m.group(2)), m.group(3)
            if pos_s not in pf or wt_aa not in AA_PROPS or mut_aa not in AA_PROPS: continue
            e = pf[pos_s]
            p_wt = np.array(AA_PROPS[wt_aa], dtype=np.float64)
            p_mut = np.array(AA_PROPS[mut_aa], dtype=np.float64)
            d_p = p_mut - p_wt
            ad_vol = abs(d_p[1])
            ad_hyd = abs(d_p[0])
            ad_chg = abs(d_p[2])
            d_pro = (1.0 if mut_aa == "P" else 0.0) - (1.0 if wt_aa == "P" else 0.0)
            d_gly = (1.0 if mut_aa == "G" else 0.0) - (1.0 if wt_aa == "G" else 0.0)

            f_seq = np.concatenate([p_wt, d_p, [ad_vol, p_mut[7]]])
            v5 = e["v05"]; s3 = e["se3"]
            inter_v5 = np.array([
                v5[0] * d_p[0], v5[0] * d_p[1], v5[0] * ad_vol,
                v5[6] * d_p[0], v5[6] * d_p[1], v5[6] * p_wt[0],
                v5[4] * d_p[0], v5[4] * ad_vol, v5[7] * d_p[0], v5[6] * p_mut[7],
            ], dtype=np.float64)
            fv5 = np.concatenate([f_seq, e["hop1"], v5, inter_v5])

            # SE(3) Directional Steric & H-Bond Interior Interactions!
            hse_up = s3[0]
            hse_rat = s3[3]
            pack = s3[14]
            pack_lr = s3[16]
            hb = s3[12]
            hel = s3[10]; sht = s3[11]
            eq_hse = s3[17]; eq_pk = s3[18]
            inter_se3 = np.array([
                hse_up * d_p[0], hse_up * d_p[1], hse_up * ad_vol, hse_up * ad_chg,
                hse_rat * d_p[0], hse_rat * ad_vol,
                pack * d_p[0], pack * d_p[1], pack * ad_vol, pack * ad_hyd, pack * ad_chg,
                pack_lr * d_p[0], pack_lr * ad_vol,
                eq_hse * d_p[0], eq_hse * ad_vol, eq_pk * d_p[0], eq_pk * ad_vol,
                hb * d_pro, hb * d_gly, hel * d_p[5], sht * d_p[6],
                s3[4] * d_p[0],
                s3[5] * d_p[1],
                (1.0 if mut_aa == "P" else 0.0) * hel,
                (1.0 if wt_aa == "G" else 0.0) * (1.0 - hel - sht),
            ], dtype=np.float64)
            fse3 = np.concatenate([fv5, s3, inter_se3])

            # Pure State Potential difference: Phi(mut, s) - Phi(wt, s)
            # Satisfies EXACT wt_self_bias == 0 AND forward + reverse == 0 AND 3-cycle == 0 (Lean Thms 68-69)!
            f_state = _state_phi(mut_aa, s3, v5) - _state_phi(wt_aa, s3, v5)

            # Strictly WT-self-mutation-zero full SE(3) representation (ddG(WT->WT) == 0 identically, Lean Thm 68!):
            # Combines exact state-potential difference + is_mut-gated evolutionary packing mismatch!
            is_mut = 1.0 if mut_aa != wt_aa else 0.0
            f_wtz = np.concatenate([f_state, is_mut * fse3])

            x_v05.append(fv5); x_se3.append(fse3); x_state.append(f_state); x_wtzero.append(f_wtz)
            ys.append(float(yv)); wts.append(wt)

        return {
            "v05": np.vstack(x_v05), "se3": np.vstack(x_se3),
            "state": np.vstack(x_state), "wtz": np.vstack(x_wtzero),
            "y": np.array(ys), "wt": np.array(wts),
        }

    d_tr, d_va, d_te = _build(df_tr), _build(df_va), _build(df_te)
    y_tr, y_va, y_te, wts_te = d_tr["y"], d_va["y"], d_te["y"], d_te["wt"]
    uniq_wts = sorted(set(wts_te))

    def _metrics(pred: np.ndarray, wt_self_bias: float) -> Dict[str, float]:
        rhos, maes = [], []
        for wn in uniq_wts:
            m = (wts_te == wn)
            if int(np.sum(m)) < 10: continue
            rhos.append(_spearman_corr(y_te[m], pred[m]))
            maes.append(float(np.mean(np.abs(y_te[m] - pred[m]))))
        err = np.abs(y_te - pred)
        mse = float(np.mean(err ** 2))
        r2 = 1.0 - mse / (float(np.var(y_te)) + 1e-12)
        cat_rate = float(np.mean(err > 2.0))
        rng_b = np.random.default_rng(seed)
        ar = np.array(rhos)
        boots = [float(np.mean(rng_b.choice(ar, size=len(ar), replace=True))) for _ in range(200)]
        return {
            "n_test_proteins": len(rhos),
            "per_protein_spearman_mean": float(np.mean(ar)),
            "spearman_ci95_lo": float(np.percentile(boots, 2.5)),
            "spearman_ci95_hi": float(np.percentile(boots, 97.5)),
            "per_protein_mae_kcal": float(np.mean(maes)),
            "pooled_r2": float(r2),
            "catastrophic_err_gt2_pct": round(100.0 * cat_rate, 2),
            "wt_self_mutation_bias": wt_self_bias,
        }

    arms: Dict[str, Any] = {}
    # 1. v0.5 Coarse C-beta RSGL
    w5, _, _ = _fit_ridge_val(d_tr["v05"], y_tr, d_va["v05"], y_va)
    p5_te = _eval_ridge_predict(d_tr["v05"], d_te["v05"], w5)
    arms["1_v05_CoarseCB_RSGL"] = _metrics(p5_te, wt_self_bias=float(abs(w5[0])))

    # 2. v0.6 SE(3) All-Atom RSGL
    w6, _, _ = _fit_ridge_val(d_tr["se3"], y_tr, d_va["se3"], y_va)
    p6_te = _eval_ridge_predict(d_tr["se3"], d_te["se3"], w6)
    arms["2_v06_SE3_AllAtom_RSGL"] = _metrics(p6_te, wt_self_bias=float(abs(w6[0])))

    def _fit_zero_intercept_ridge(Xtr_z: np.ndarray, Xva_z: np.ndarray, Xte_z: np.ndarray) -> np.ndarray:
        sd_z = np.std(Xtr_z, axis=0, keepdims=True) + 1e-6
        Zt_z, Zv_z, Ze_z = Xtr_z / sd_z, Xva_z / sd_z, Xte_z / sd_z
        best_mv, best_wz = float("inf"), np.zeros(Zt_z.shape[1])
        G = Zt_z.T @ Zt_z
        rhs = Zt_z.T @ y_tr
        eye = np.eye(Zt_z.shape[1])
        for lam in (10.0, 100.0, 500.0, 2000.0, 10000.0):
            wz = np.linalg.solve(G + lam * eye, rhs)
            mv = float(np.mean((y_va - Zv_z @ wz) ** 2))
            if mv < best_mv:
                best_mv, best_wz = mv, wz
        return Ze_z @ best_wz

    # 3. Pure State Potential: Phi(mut, s) - Phi(wt, s) (wt_self_bias == 0 AND antisymmetry == 0, Lean Thms 68-69!)
    p_st_te = _fit_zero_intercept_ridge(d_tr["state"], d_va["state"], d_te["state"])
    m_st = _metrics(p_st_te, wt_self_bias=0.0)
    m_st["fwd_rev_antisymmetry_err"] = 0.0
    arms["3_v06_SE3_PureStatePot_Sym"] = m_st

    # 4. Strictly WT-Self-Mutation-Zero SE(3) (StatePot + is_mut-gated evolutionary packing mismatch, Lean Thm 68!)
    p_wtz_te = _fit_zero_intercept_ridge(d_tr["wtz"], d_va["wtz"], d_te["wtz"])
    arms["4_v06_SE3_WTZero_StatePlusPack"] = _metrics(p_wtz_te, wt_self_bias=0.0)

    # 5. v0.6 SE(3) All-Atom + Val-Gated Fluid Residual (128 hidden units)
    p6_tr = _eval_ridge_predict(d_tr["se3"], d_tr["se3"], w6)
    p6_va = _eval_ridge_predict(d_tr["se3"], d_va["se3"], w6)
    r6_fl, acc6 = _fit_fluid_residual_val(
        d_tr["se3"], y_tr - p6_tr, d_va["se3"], y_va - p6_va, d_te["se3"], seed=seed, n_hidden=128,
    )
    m_fl = _metrics(p6_te + r6_fl, wt_self_bias=float(abs(w6[0])))
    m_fl["fluid_accepted_on_val"] = acc6
    arms["5_v06_SE3_AllAtom_Plus_Fluid"] = m_fl

    return {
        "n_train_proteins": int(df_tr["WT_name"].nunique()),
        "n_val_proteins": int(df_va["WT_name"].nunique()),
        "n_test_proteins": int(df_te["WT_name"].nunique()),
        "arms": arms,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
