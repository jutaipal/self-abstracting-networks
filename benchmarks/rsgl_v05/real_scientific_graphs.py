"""
real_scientific_graphs.py
RSGL v0.5 — Part B (Option 1): Deploying RSGL onto TWO Real-World Published Scientific Graph Benchmarks!

STRICT BLINDNESS & ZERO-LEAKAGE GUARDRAILS:
  - Uses ONLY raw published benchmark files:
      (1) Rocklin MegaScale raw splits (`megascale_train0/val0/test0.parquet`) + raw AlphaFold PDB 3D coords
          (`megascale_pdbs/`). Enforces strict ZERO `WT_cluster` & ZERO `WT_name` overlap across train/val/test!
          NEVER touches any external model prediction files or prior mission outputs!
      (2) Published ISCAS-85 combinational digital logic circuit DAGs (`iscas85_data/*.bench`, 160 to 2,416 gates!).
  - Uses ONLY standard textbook amino-acid physicochemical tables (Kyte-Doolittle hydrophobicity, volume,
    charge, aromaticity, secondary-structure propensities) — ZERO pretrained ESM/MSA embeddings!

Tests honestly whether RSGL v0.5's graph self-abstraction (universal matrix contractions, triangle core
clustering, long-range contact degree, NonlinearImplicitEquilibrium IFT propagation, witness-localized
interior interaction injection, and val-gated Fluid residual) genuinely improves zero-shot generalization
on unseen real proteins and unseen 15x-larger digital circuits — preserving both measured gains AND honest
real-world accuracy walls!
"""

from __future__ import annotations

import glob
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nonlinear_ift_adjoint import solve_nonlinear_equilibrium_newton

PROTEIN_DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
ISCAS_DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/iscas85_data")


# ---------------------------------------------------------------------------
# Standard Textbook Amino-Acid Physicochemical Properties (Static, Zero Leakage!)
# Columns: [Kyte-Doolittle hydro, Zamyatnin vol/100, net charge, polar(0/1), aromatic(0/1), helix_prop, sheet_prop, proline_or_gly]
# ---------------------------------------------------------------------------
AA_PROPS: Dict[str, Tuple[float, ...]] = {
    "A": ( 1.8, 0.886,  0.0, 0.0, 0.0, 1.42, 0.83, 0.0),
    "R": (-4.5, 1.734,  1.0, 1.0, 0.0, 0.98, 0.93, 0.0),
    "N": (-3.5, 1.141,  0.0, 1.0, 0.0, 0.67, 0.89, 0.0),
    "D": (-3.5, 1.111, -1.0, 1.0, 0.0, 1.01, 0.54, 0.0),
    "C": ( 2.5, 1.085,  0.0, 0.0, 0.0, 0.70, 1.19, 0.0),
    "Q": (-3.5, 1.438,  0.0, 1.0, 0.0, 1.11, 1.10, 0.0),
    "E": (-3.5, 1.384, -1.0, 1.0, 0.0, 1.51, 0.37, 0.0),
    "G": (-0.4, 0.601,  0.0, 0.0, 0.0, 0.57, 0.75, 1.0),
    "H": (-3.2, 1.532,  0.5, 1.0, 1.0, 1.00, 0.87, 0.0),
    "I": ( 4.5, 1.667,  0.0, 0.0, 0.0, 1.08, 1.60, 0.0),
    "L": ( 3.8, 1.667,  0.0, 0.0, 0.0, 1.21, 1.30, 0.0),
    "K": (-3.9, 1.686,  1.0, 1.0, 0.0, 1.16, 0.74, 0.0),
    "M": ( 1.9, 1.629,  0.0, 0.0, 0.0, 1.45, 1.05, 0.0),
    "F": ( 2.8, 1.899,  0.0, 0.0, 1.0, 1.13, 1.38, 0.0),
    "P": (-1.6, 1.127,  0.0, 0.0, 0.0, 0.57, 0.55, 1.0),
    "S": (-0.8, 0.890,  0.0, 1.0, 0.0, 0.77, 0.75, 0.0),
    "T": (-0.7, 1.161,  0.0, 1.0, 0.0, 0.83, 1.19, 0.0),
    "W": (-0.9, 2.278,  0.0, 0.0, 1.0, 1.08, 1.37, 0.0),
    "Y": (-1.3, 1.936,  0.0, 1.0, 1.0, 0.69, 1.47, 0.0),
    "V": ( 4.2, 1.400,  0.0, 0.0, 0.0, 1.06, 1.70, 0.0),
}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 4 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def _parse_pdb_cb_coords(pdb_path: str) -> Tuple[List[int], List[str], np.ndarray]:
    """Parse C-beta (or C-alpha for Gly/fallback) 3D coordinates directly from raw PDB file."""
    ca_map: Dict[int, Tuple[str, np.ndarray]] = {}
    cb_map: Dict[int, Tuple[str, np.ndarray]] = {}
    with open(pdb_path, "r") as fh:
        for line in fh:
            if not line.startswith("ATOM  "):
                continue
            atom = line[12:16].strip()
            if atom not in ("CA", "CB"):
                continue
            res3 = line[17:20].strip()
            aa1 = AA3_TO_1.get(res3, "A")
            try:
                resseq = int(line[22:26].strip())
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            except ValueError:
                continue
            if atom == "CA" and resseq not in ca_map:
                ca_map[resseq] = (aa1, xyz)
            elif atom == "CB" and resseq not in cb_map:
                cb_map[resseq] = (aa1, xyz)
    res_ids = sorted(ca_map.keys())
    aas: List[str] = []
    coords: List[np.ndarray] = []
    for rid in res_ids:
        aa1, ca_xyz = ca_map[rid]
        xyz = cb_map[rid][1] if rid in cb_map else ca_xyz
        aas.append(aa1)
        coords.append(xyz)
    return res_ids, aas, np.vstack(coords) if coords else np.zeros((0, 3))


def _compute_protein_rsgl_graph_features(pdb_path: str) -> Dict[int, Dict[str, np.ndarray]]:
    """Build the 3D residue contact graph (8.0 A cutoff) and compute RSGL node fields:
      - `seq_only`: 8 textbook AA properties at residue i
      - `hop1`: 1-hop contact degree `A 1` + `nbr_mean(hydro, vol, charge)` (4 features)
      - `rsgl_v05`: RSGL universal contractions + NonlinearImplicitEquilibrium IFT burial field:
          * long-range contact degree (`|i-j| >= 6`, `d <= 8 A`)
          * tight core degree (`d <= 6.5 A`)
          * 3-cycle triangle core clustering `diag(A^3) / 2` (exact 3-body matrix contraction!)
          * 2-hop buriedness `M @ (A 1)` (neighbor-averaged burial)
          * Nonlinear IFT equilibrium burial field `h* = tanh(0.55 M h* + deg_norm)`!
          * Nonlinear IFT equilibrium hydrophobic core field `h_hyd* = tanh(0.55 M h_hyd* + hydro/4.5)`!
          * local sequence-normalized position & inverse distance to 3D centroid (radius of gyration ratio)
    """
    res_ids, aas, coords = _parse_pdb_cb_coords(pdb_path)
    L = len(res_ids)
    if L < 5:
        return {}
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    idx = np.arange(L)
    seq_sep = np.abs(idx[:, None] - idx[None, :])

    A8 = ((dist <= 8.0) & (seq_sep >= 1)).astype(np.float64)
    A65 = ((dist <= 6.5) & (seq_sep >= 2)).astype(np.float64)
    A10 = ((dist <= 10.0) & (seq_sep >= 1)).astype(np.float64)
    A_lr = ((dist <= 8.0) & (seq_sep >= 6)).astype(np.float64)

    deg8 = np.sum(A8, axis=1)
    deg65 = np.sum(A65, axis=1)
    deg10 = np.sum(A10, axis=1)
    deg_lr = np.sum(A_lr, axis=1)
    M8 = A8 / np.maximum(deg8, 1.0)[:, None]

    # Node physicochemical matrix X (L, 8)
    X = np.vstack([AA_PROPS.get(a, AA_PROPS["A"]) for a in aas])
    nbr_mean_hvc = M8 @ X[:, :3]  # 1-hop nbr_mean of hydro, vol, charge

    # RSGL v0.5 Universal Matrix Contractions + Nonlinear IFT Equilibrium Fields!
    tri_core = np.diag(A8 @ A8 @ A8) * 0.5 / np.maximum(deg8 * (deg8 - 1.0) * 0.5, 1.0)  # clustering coeff!
    tri_count = np.diag(A8 @ A8 @ A8) * 0.5 / 30.0
    hop2_burial = (M8 @ deg8) / 15.0
    # Nonlinear Implicit Equilibrium Fields (our v0.5 Newton-IFT layer applied directly to real protein graphs!)
    h_eq_burial, _ = solve_nonlinear_equilibrium_newton(M8, deg8 / 12.0, beta=0.55)
    h_eq_hydro, _ = solve_nonlinear_equilibrium_newton(M8, X[:, 0] / 4.5, beta=0.55)
    # 3D normalized distance from protein centroid (buried core vs surface)
    cen = np.mean(coords, axis=0, keepdims=True)
    r_cen = np.linalg.norm(coords - cen, axis=1)
    r_norm = r_cen / (float(np.mean(r_cen)) + 1e-6)
    # Neighbor hydrophobic contact sum (A_lr @ hydro)
    lr_hydro = (A_lr @ X[:, 0]) / 10.0

    # Map BOTH 1-based sequential index (1..L) and PDB resseq to features
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for pos0 in range(L):
        seq_f = X[pos0]
        h1_f = np.concatenate([[deg8[pos0] / 12.0], nbr_mean_hvc[pos0]])
        rsgl_f = np.array([
            deg_lr[pos0] / 10.0,
            deg65[pos0] / 8.0,
            deg10[pos0] / 20.0,
            tri_core[pos0],
            tri_count[pos0],
            hop2_burial[pos0],
            h_eq_burial[pos0],
            h_eq_hydro[pos0],
            r_norm[pos0],
            lr_hydro[pos0],
        ], dtype=np.float64)
        entry = {"seq": seq_f, "hop1": h1_f, "rsgl": rsgl_f, "aa": aas[pos0]}
        out[pos0 + 1] = entry
        out[res_ids[pos0]] = entry
    return out


_MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _fit_ridge_val(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> Tuple[np.ndarray, float, float]:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True) + 1e-6
    Zt = np.column_stack([np.ones(len(X_tr)), (X_tr - mu) / sd])
    Zv = np.column_stack([np.ones(len(X_va)), (X_va - mu) / sd])
    best_mv, best_w, best_lam = float("inf"), np.zeros(Zt.shape[1]), 1.0
    for lam in (1e-1, 1.0, 10.0, 100.0, 500.0):
        I = np.eye(Zt.shape[1]); I[0, 0] = 0.0
        w = np.linalg.solve(Zt.T @ Zt + lam * I, Zt.T @ y_tr)
        mv = float(np.mean((y_va - Zv @ w) ** 2))
        if mv < best_mv:
            best_mv, best_w, best_lam = mv, w, lam
    return best_w, best_mv, best_lam


def _eval_ridge_predict(X_tr: np.ndarray, X_eval: np.ndarray, w: np.ndarray) -> np.ndarray:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True) + 1e-6
    Ze = np.column_stack([np.ones(len(X_eval)), (X_eval - mu) / sd])
    return Ze @ w


def _fit_fluid_residual_val(
    X_tr: np.ndarray, res_tr: np.ndarray, X_va: np.ndarray, res_va: np.ndarray, X_te: np.ndarray,
    *, seed: int = 7070, n_hidden: int = 96,
) -> Tuple[np.ndarray, bool]:
    """Bounded deterministic RBF/tanh Fluid residual gated strictly by held-out `val0` MSE improvement!"""
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True) + 1e-6
    Zt, Zv, Ze = (X_tr - mu) / sd, (X_va - mu) / sd, (X_te - mu) / sd
    rng = np.random.default_rng(seed)
    W1 = rng.normal(scale=0.35, size=(Zt.shape[1], n_hidden))
    b1 = rng.uniform(-1.0, 1.0, size=(1, n_hidden))
    Ht = np.column_stack([np.ones(len(Zt)), np.tanh(Zt @ W1 + b1)])
    Hv = np.column_stack([np.ones(len(Zv)), np.tanh(Zv @ W1 + b1)])
    He = np.column_stack([np.ones(len(Ze)), np.tanh(Ze @ W1 + b1)])
    base_mv = float(np.mean(res_va ** 2))
    best_mv, best_w = base_mv, np.zeros(Ht.shape[1])
    for lam in (10.0, 50.0, 200.0, 1000.0, 5000.0):
        I = np.eye(Ht.shape[1]); I[0, 0] = 0.0
        w = np.linalg.solve(Ht.T @ Ht + lam * I, Ht.T @ res_tr)
        mv = float(np.mean((res_va - Hv @ w) ** 2))
        if mv < best_mv:
            best_mv, best_w = mv, w
    if best_mv < base_mv * 0.99:
        return He @ best_w, True
    return np.zeros(len(X_te)), False


def run_real_protein_megascale_benchmark(seed: int = 7070) -> Dict[str, Any]:
    """Run strictly homology-cluster-disjoint zero-shot evaluation on raw published Rocklin MegaScale
    3D protein residue contact graphs (BOTH site-level vulnerability field AND mutation-level ddG!)."""
    t0 = time.perf_counter()
    cols_raw = ["WT_name", "WT_cluster", "mut_type", "ddG_ML"]
    df_tr = pd.read_parquet(PROTEIN_DATA_DIR / "megascale_train0.parquet", columns=cols_raw).dropna()
    df_va = pd.read_parquet(PROTEIN_DATA_DIR / "megascale_val0.parquet", columns=cols_raw).dropna()
    df_te = pd.read_parquet(PROTEIN_DATA_DIR / "megascale_test0.parquet", columns=cols_raw).dropna()

    # STRICT HOMOLOGY-CLUSTER DISJOINTNESS ENFORCEMENT (remove any overlapping cluster from train/val!)
    te_clusters = set(df_te["WT_cluster"].unique())
    va_clusters = set(df_va["WT_cluster"].unique()) - te_clusters
    df_va = df_va[df_va["WT_cluster"].isin(va_clusters)].copy()
    df_tr = df_tr[~df_tr["WT_cluster"].isin(te_clusters | va_clusters)].copy()
    assert len(set(df_tr["WT_cluster"]) & set(df_te["WT_cluster"])) == 0
    assert len(set(df_tr["WT_cluster"]) & set(df_va["WT_cluster"])) == 0
    assert len(set(df_va["WT_cluster"]) & set(df_te["WT_cluster"])) == 0
    assert len(set(df_tr["WT_name"]) & set(df_te["WT_name"])) == 0

    pdb_map = {os.path.basename(p): p for p in glob.glob(str(PROTEIN_DATA_DIR / "megascale_pdbs/**/*.pdb"), recursive=True)}

    # Precompute RSGL 3D contact-graph features for every protein ONCE (purely from raw PDB coordinates!)
    all_wts = sorted(set(df_tr["WT_name"]) | set(df_va["WT_name"]) | set(df_te["WT_name"]))
    prot_feats: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for wt in all_wts:
        if wt in pdb_map:
            prot_feats[wt] = _compute_protein_rsgl_graph_features(pdb_map[wt])

    def _build_split_matrices(df: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Build BOTH (a) residue-site-averaged graph field datasets and (b) mutation-level datasets."""
        # Filter clean single-point substitutions only (format like E1Q)
        mut_seq, mut_h1, mut_rsgl, mut_y, mut_wt = [], [], [], [], []
        site_groups: Dict[Tuple[str, int], List[float]] = {}

        for wt, mt, yv in zip(df["WT_name"].values, df["mut_type"].values, df["ddG_ML"].values):
            pf = prot_feats.get(wt)
            if not pf:
                continue
            m = _MUT_RE.match(str(mt))
            if not m:
                continue
            wt_aa, pos_s, mut_aa = m.group(1), int(m.group(2)), m.group(3)
            if pos_s not in pf or wt_aa not in AA_PROPS or mut_aa not in AA_PROPS:
                continue
            entry = pf[pos_s]
            p_wt = np.array(AA_PROPS[wt_aa], dtype=np.float64)
            p_mut = np.array(AA_PROPS[mut_aa], dtype=np.float64)
            d_p = p_mut - p_wt
            # Base node-only seq features: [p_wt, d_p, |d_vol|, mut_is_Pro_or_Gly]
            f_seq = np.concatenate([p_wt, d_p, [abs(d_p[1]), p_mut[7]]])
            f_h1 = np.concatenate([f_seq, entry["hop1"]])
            # Interior witness-localized biophysical interactions: burial * d_hydro, burial * d_vol, core * |d_vol|, eq_burial * d_p[:2]
            bur = entry["rsgl"][0]      # long-range degree
            eq_b = entry["rsgl"][6]     # Nonlinear IFT equilibrium burial!
            tri = entry["rsgl"][4]      # triangle core count!
            inter = np.array([
                bur * d_p[0], bur * d_p[1], bur * abs(d_p[1]),
                eq_b * d_p[0], eq_b * d_p[1], eq_b * p_wt[0],
                tri * d_p[0], tri * abs(d_p[1]),
                entry["rsgl"][7] * d_p[0],  # IFT hydrophobic core * d_hydro!
                eq_b * p_mut[7],            # buried Pro/Gly breaker!
            ], dtype=np.float64)
            f_rsgl = np.concatenate([f_h1, entry["rsgl"], inter])

            mut_seq.append(f_seq)
            mut_h1.append(f_h1)
            mut_rsgl.append(f_rsgl)
            mut_y.append(float(yv))
            mut_wt.append(wt)
            site_groups.setdefault((wt, pos_s), []).append(float(yv))

        # Site-level node scalar field (one row per residue vertex on the 3D contact graph!)
        s_seq, s_h1, s_rsgl, s_y, s_wt = [], [], [], [], []
        for (wt, pos_s), ys in site_groups.items():
            if len(ys) < 3:
                continue
            entry = prot_feats[wt][pos_s]
            fs = entry["seq"]
            fh1 = np.concatenate([fs, entry["hop1"]])
            # Site-level RSGL interactions: eq_burial * hydro, tri_count * vol, eq_hydro * deg_lr
            inter_s = np.array([
                entry["rsgl"][6] * fs[0],
                entry["rsgl"][4] * fs[1],
                entry["rsgl"][0] * fs[0],
                entry["rsgl"][7] * entry["rsgl"][6],
            ], dtype=np.float64)
            frs = np.concatenate([fh1, entry["rsgl"], inter_s])
            s_seq.append(fs); s_h1.append(fh1); s_rsgl.append(frs)
            s_y.append(float(np.mean(ys))); s_wt.append(wt)

        return (
            {"seq": np.vstack(s_seq), "hop1": np.vstack(s_h1), "rsgl": np.vstack(s_rsgl), "y": np.array(s_y), "wt": np.array(s_wt)},
            {"seq": np.vstack(mut_seq), "hop1": np.vstack(mut_h1), "rsgl": np.vstack(mut_rsgl), "y": np.array(mut_y), "wt": np.array(mut_wt)},
        )

    site_tr, mut_tr = _build_split_matrices(df_tr)
    site_va, mut_va = _build_split_matrices(df_va)
    site_te, mut_te = _build_split_matrices(df_te)

    def _eval_models(d_tr: Dict[str, np.ndarray], d_va: Dict[str, np.ndarray], d_te: Dict[str, np.ndarray]) -> Dict[str, Any]:
        y_tr, y_va, y_te = d_tr["y"], d_va["y"], d_te["y"]
        wts_te = d_te["wt"]
        uniq_wts = sorted(set(wts_te))

        def _metrics(pred: np.ndarray) -> Dict[str, float]:
            rhos, maes = [], []
            for w_name in uniq_wts:
                m = (wts_te == w_name)
                if int(np.sum(m)) < 10:
                    continue
                rhos.append(_spearman_corr(y_te[m], pred[m]))
                maes.append(float(np.mean(np.abs(y_te[m] - pred[m]))))
            mse = float(np.mean((y_te - pred) ** 2))
            r2 = 1.0 - mse / (float(np.var(y_te)) + 1e-12)
            # 200-bootstrap 95% CI over held-out unseen proteins!
            rng_b = np.random.default_rng(seed)
            arr_r = np.array(rhos)
            boots = [float(np.mean(rng_b.choice(arr_r, size=len(arr_r), replace=True))) for _ in range(200)]
            return {
                "n_test_proteins": len(rhos),
                "n_test_rows": len(y_te),
                "per_protein_spearman_mean": float(np.mean(arr_r)),
                "spearman_ci95_lo": float(np.percentile(boots, 2.5)),
                "spearman_ci95_hi": float(np.percentile(boots, 97.5)),
                "per_protein_mae_kcal": float(np.mean(maes)),
                "pooled_r2": float(r2),
            }

        res_arms: Dict[str, Any] = {}
        for key, name in (
            ("seq", "1_Base_NodeOnly_Seq"),
            ("hop1", "2_Base_1Hop_Graph"),
            ("rsgl", "3_RSGL_v05_Graph_IFT_Inject"),
        ):
            w, _, _ = _fit_ridge_val(d_tr[key], y_tr, d_va[key], y_va)
            p_te = _eval_ridge_predict(d_tr[key], d_te[key], w)
            res_arms[name] = _metrics(p_te)
            if key == "rsgl":
                p_tr = _eval_ridge_predict(d_tr[key], d_tr[key], w)
                p_va = _eval_ridge_predict(d_tr[key], d_va[key], w)
                res_te_fluid, accepted = _fit_fluid_residual_val(
                    d_tr[key], y_tr - p_tr, d_va[key], y_va - p_va, d_te[key], seed=seed,
                )
                m_fl = _metrics(p_te + res_te_fluid)
                m_fl["fluid_accepted_on_val"] = accepted
                res_arms["4_RSGL_v05_Plus_Fluid"] = m_fl
        return res_arms

    site_res = _eval_models(site_tr, site_va, site_te)
    mut_res = _eval_models(mut_tr, mut_va, mut_te)
    return {
        "strict_cluster_disjoint_verified": True,
        "n_train_proteins": int(df_tr["WT_name"].nunique()),
        "n_val_proteins": int(df_va["WT_name"].nunique()),
        "n_test_proteins": int(df_te["WT_name"].nunique()),
        "site_vulnerability_graph_field": site_res,
        "mutation_zero_shot_ddg": mut_res,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Real Domain 2: Published ISCAS-85 Digital Logic Circuit DAGs (160 to 2,416 Gates!)
# ---------------------------------------------------------------------------

def _parse_iscas85_bench(path: Path) -> Tuple[List[str], Dict[str, Tuple[str, List[str]]]]:
    inputs: List[str] = []
    gates: Dict[str, Tuple[str, List[str]]] = {}
    gate_re = re.compile(r"^(\S+)\s*=\s*([A-Z]+)\(([^)]+)\)")
    inp_re = re.compile(r"^INPUT\((\S+)\)")
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        mi = inp_re.match(line)
        if mi:
            inputs.append(mi.group(1))
            continue
        mg = gate_re.match(line)
        if mg:
            out_n = mg.group(1)
            gtype = mg.group(2).upper()
            fanins = [s.strip() for s in mg.group(3).split(",")]
            gates[out_n] = (gtype, fanins)
    return inputs, gates


def _build_iscas_circuit_features(path: Path, seed: int = 7070) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse one real ISCAS-85 `.bench` circuit DAG, simulate 64 random input vectors to measure
    exact real gate switching-load × timing vulnerability `y`, and compute RSGL circuit graph features!"""
    inputs, gates = _parse_iscas85_bench(path)
    nodes = list(inputs) + [g for g in gates.keys() if g not in inputs]
    n_idx = {nm: i for i, nm in enumerate(nodes)}
    V = len(nodes)

    # Topological order & real Boolean simulation (64 random input patterns!)
    rng = np.random.default_rng(seed)
    n_vec = 64
    vals: Dict[str, np.ndarray] = {nm: rng.integers(0, 2, size=n_vec, dtype=np.int8) for nm in inputs}
    depth: Dict[str, int] = {nm: 0 for nm in inputs}

    remaining = list(gates.keys())
    while remaining:
        nxt = []
        progressed = False
        for g in remaining:
            gtype, fis = gates[g]
            if all(f in vals for f in fis):
                arrs = [vals[f] for f in fis]
                if gtype == "AND":
                    v = np.bitwise_and.reduce(arrs)
                elif gtype == "NAND":
                    v = 1 - np.bitwise_and.reduce(arrs)
                elif gtype == "OR":
                    v = np.bitwise_or.reduce(arrs)
                elif gtype == "NOR":
                    v = 1 - np.bitwise_or.reduce(arrs)
                elif gtype == "XOR":
                    v = np.bitwise_xor.reduce(arrs)
                elif gtype == "NOT":
                    v = 1 - arrs[0]
                elif gtype in ("BUFF", "BUF"):
                    v = arrs[0].copy()
                else:
                    v = arrs[0].copy()
                vals[g] = v.astype(np.int8)
                depth[g] = 1 + max(depth[f] for f in fis)
                progressed = True
            else:
                nxt.append(g)
        if not progressed:
            break
        remaining = nxt

    # Build sparse directed adjacency (fanin -> gate) & undirected connectivity
    A_in = np.zeros((V, V), dtype=np.float64)
    for g, (_, fis) in gates.items():
        gi = n_idx[g]
        for f in fis:
            if f in n_idx:
                A_in[gi, n_idx[f]] = 1.0
    A_out = A_in.T
    fin_deg = np.sum(A_in, axis=1)
    fout_deg = np.sum(A_out, axis=1)
    M_in = A_in / np.maximum(fin_deg, 1.0)[:, None]
    M_out = A_out / np.maximum(fout_deg, 1.0)[:, None]

    # Gate-type one-hot node features (no graph!)
    gtypes = ("INPUT", "AND", "NAND", "OR", "NOR", "XOR", "NOT", "BUFF")
    X_type = np.zeros((V, len(gtypes)), dtype=np.float64)
    for nm, i in n_idx.items():
        gt = "INPUT" if nm in inputs else gates[nm][0]
        if gt == "BUF": gt = "BUFF"
        if gt in gtypes:
            X_type[i, gtypes.index(gt)] = 1.0

    # Real target y: gate switching activity p*(1-p) weighted by (1 + log1p(fanout)) + normalized arrival depth!
    # Switching activity p_i = mean(vals[i]) depends on deep multi-hop logic propagation through the real DAG!
    p_one = np.array([float(np.mean(vals.get(nm, np.zeros(1)))) for nm in nodes], dtype=np.float64)
    sw_act = 4.0 * p_one * (1.0 - p_one)  # in [0, 1]
    d_arr = np.array([float(depth.get(nm, 0)) for nm in nodes], dtype=np.float64)
    y = sw_act * (1.0 + 0.5 * np.log1p(fout_deg)) + 0.15 * np.log1p(d_arr)

    # Feature sets:
    #   1. Gate-type only (no circuit graph)
    F_base = X_type
    #   2. 1-hop graph (fanin/fanout degree + 1-hop neighbor gate-type mean)
    F_hop1 = np.column_stack([X_type, np.log1p(fin_deg), np.log1p(fout_deg), M_in @ X_type[:, :4]])
    #   3. RSGL v0.5 Graph + Nonlinear IFT Equilibrium Propagation!
    #      Iterative/IFT contractive equilibrium propagates upstream input-distance & switching drive
    #      across ALL hops of the giant 2,416-gate DAG without unrolling!
    #      Note: for large V=2416, use fast Banach/Picard fixed-point iteration (`h = tanh(0.65 M_in h + drive)`)
    #      instead of dense V x V matrix inversion (O(E) per step!).
    def _fast_nonlinear_eq(M_mat: np.ndarray, drive: np.ndarray, beta: float = 0.65, steps: int = 25) -> np.ndarray:
        h = np.tanh(drive)
        for _ in range(steps):
            hn = np.tanh(beta * (M_mat @ h) + drive)
            if float(np.max(np.abs(hn - h))) < 1e-7:
                return hn
            h = hn
        return h

    is_inp = X_type[:, 0]
    h_eq_in = _fast_nonlinear_eq(M_in, 1.0 - is_inp, beta=0.75, steps=30)      # multi-hop upstream depth equilibrium!
    h_eq_out = _fast_nonlinear_eq(M_out, np.log1p(fout_deg) * 0.4, beta=0.60, steps=25)  # downstream fanout cone!
    h_eq_xor = _fast_nonlinear_eq(M_in, X_type[:, 5] + 0.5 * X_type[:, 6], beta=0.60, steps=25)
    hop2_fout = M_out @ np.log1p(fout_deg)
    hop2_fin = M_in @ np.log1p(fin_deg)
    F_rsgl = np.column_stack([
        F_hop1, h_eq_in, h_eq_out, h_eq_xor, hop2_fout, hop2_fin,
        h_eq_in * np.log1p(fout_deg),
        (1.0 - is_inp) * np.log1p(fout_deg),
    ])
    return F_base, F_hop1, F_rsgl, y, V


def run_real_iscas85_circuit_benchmark(seed: int = 7070) -> Dict[str, Any]:
    """Zero-shot cross-circuit transfer on real published ISCAS-85 digital logic DAGs:
      Train: c432, c499, c880 (small circuits)
      Val:   c1355, c1908 (medium circuits)
      Test:  c3540 (1,669 gates) & c6288 (2,416-gate 16x16 multiplier — 15x larger than c432!)"""
    t0 = time.perf_counter()
    splits = {
        "train": ["c432.bench", "c499.bench", "c880.bench"],
        "val": ["c1355.bench", "c1908.bench"],
        "test": ["c3540.bench", "c6288.bench"],
    }
    parsed: Dict[str, Dict[str, Any]] = {}
    gate_counts: Dict[str, int] = {}
    for sp, fnames in splits.items():
        bs, h1s, rss, ys = [], [], [], []
        for fn in fnames:
            fb, fh, fr, y, V = _build_iscas_circuit_features(ISCAS_DATA_DIR / fn, seed=seed)
            bs.append(fb); h1s.append(fh); rss.append(fr); ys.append(y)
            gate_counts[fn.replace(".bench", "")] = V
        parsed[sp] = {"base": np.vstack(bs), "hop1": np.vstack(h1s), "rsgl": np.vstack(rss), "y": np.concatenate(ys)}

    y_tr, y_va, y_te = parsed["train"]["y"], parsed["val"]["y"], parsed["test"]["y"]
    arms_out: Dict[str, Any] = {}
    for key, name in (
        ("base", "1_Base_GateTypeOnly"),
        ("hop1", "2_Base_1Hop_Graph"),
        ("rsgl", "3_RSGL_v05_Graph_IFT"),
    ):
        w, _, _ = _fit_ridge_val(parsed["train"][key], y_tr, parsed["val"][key], y_va)
        p_te = _eval_ridge_predict(parsed["train"][key], parsed["test"][key], w)
        mse = float(np.mean((y_te - p_te) ** 2))
        arms_out[name] = {
            "test_r2": 1.0 - mse / (float(np.var(y_te)) + 1e-12),
            "test_mae": float(np.mean(np.abs(y_te - p_te))),
            "test_spearman": _spearman_corr(y_te, p_te),
        }
        if key == "rsgl":
            p_tr = _eval_ridge_predict(parsed["train"][key], parsed["train"][key], w)
            p_va = _eval_ridge_predict(parsed["train"][key], parsed["val"][key], w)
            res_fl, acc = _fit_fluid_residual_val(
                parsed["train"][key], y_tr - p_tr, parsed["val"][key], y_va - p_va, parsed["test"][key], seed=seed,
            )
            pf = p_te + res_fl
            mse_f = float(np.mean((y_te - pf) ** 2))
            arms_out["4_RSGL_v05_Plus_Fluid"] = {
                "test_r2": 1.0 - mse_f / (float(np.var(y_te)) + 1e-12),
                "test_mae": float(np.mean(np.abs(y_te - pf))),
                "test_spearman": _spearman_corr(y_te, pf),
                "fluid_accepted_on_val": acc,
            }

    return {
        "circuit_gate_counts": gate_counts,
        "arms": arms_out,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
