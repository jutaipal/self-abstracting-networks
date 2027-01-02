#!/usr/bin/env python3
"""
Head-to-Head Real-World Evaluation:
  Universal Recursive Solver (`RecursiveSCurHASA` via `GraphLanVM`)
    vs.
  Hand-Crafted 2-Direction Domain "Hacks" (Flat L2, Hand-Engineered Biophysical
  Seams, and Dense Pairwise/Polynomial Interaction Ladders)

Strictly Zero-Leakage Out-of-Distribution Real-World Problems:
  1. Protein Folding Stability — Tsuboyama MegaScale (ALL 51,545 single mutants
     across 51 protein domains, STRICT 5-fold UNSEEN-PROTEIN-DOMAIN CV!):
       - Mode A (Pure 6 biophysical+3D features, ZERO substitution lookup):
           Flat Linear (7p) vs Dense Depth-2/3 Poly Hack (28p/84p) vs Blind GraphLanVM
       - Mode B (Exact apples-to-apples with earlier hand-crafted 2-direction hack):
           Flat sub_pair (1p) vs Hand-Crafted 2-Dir Biophysical Seam Hack (6p) vs Blind GraphLanVM
       - Matched Shuffled-Target Null Audit (must emit `#G{}` with 0 seams!)

  2. Human Enhancer Gene Expression — Real K562 (Leukemia) & HepG2 (Liver Cancer)
     lentiMPRA (~140k canonical RC-deduplicated human enhancers, scanned on GPU
     with 160 real in-vitro TFin3D PWMs, STRICT held-out chromosome fold == 10!):
       - Flat L2 Linear TF Core (13p)
       - Hand-Crafted 2-Direction Dense TFxTF + Quadratic Hack (91p)
       - Blind RecursiveSCurHASA via GraphLanVM (sparse GraphLan grammar `#G{...}`)
       - Plus K562-minus-HepG2 Differential Cell-State Switch on matched enhancers!

  3. Cross-Domain Homoiconic Meta-Sleep (`vm.compress_graphlan_corpus()`):
       - Runs ONE persistent GraphLanVM across BOTH Protein Folding AND Human
         Cancer Enhancers and tests whether the same compressed GraphLan idioms
         (`@0` downward context sign-flip gates, saturation, pairs) recur & collapse!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

from san.recursive_universal import (
    GraphLanVM,
    RecursiveSCurHASA,
    build_recursive_solver_graphlan,
    project_to_interpretable,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = Path(__file__).resolve().parent / "graphlan_vs_handcrafted_realworld_results.json"
MEGA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
MPRA_DIR = Path("/tmp/human_mpra_data")
BANK_PATH = Path("/home/agy/.gemini/antigravity-cli/scratch/tfin3d-crystal-fluid-injection/data/tfin3d_160tf_multimodal_bank.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

KD_HYDRO = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
AA_VOL = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7,
    "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2,
    "M": 162.9, "I": 166.7, "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9,
    "Y": 193.6, "W": 227.8,
}


def _mdl_eval(y_true: np.ndarray, y_pred: np.ndarray, k_params: int) -> Dict[str, float]:
    n = len(y_true)
    mse = float(np.mean((y_true - y_pred) ** 2))
    var = float(np.var(y_true))
    r2 = 1.0 - mse / max(var, 1e-12)
    r = float(stats.pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    rmse = math.sqrt(max(mse, 0.0))
    data_bits = 0.5 * n * math.log2(2.0 * math.pi * math.e * max(mse, 1e-12))
    model_bits = 0.5 * k_params * math.log2(max(n, 2))
    return {
        "n_test": int(n),
        "k_params": int(k_params),
        "r2": round(r2, 4),
        "pearson_r": round(r, 4),
        "rmse": round(rmse, 4),
        "total_mdl_bits": round(data_bits + model_bits, 1),
    }


def _fit_ridge(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    mu = Xtr.mean(axis=0)
    sd = np.where(Xtr.std(axis=0) > 1e-8, Xtr.std(axis=0), 1.0)
    Ztr = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    Zte = np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd])
    reg = alpha * np.eye(Ztr.shape[1])
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Ztr.T @ Ztr + reg, Ztr.T @ ytr)
    return Zte @ beta


def _poly2_features(X: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    cols = [X]
    for i in range(d):
        cols.append((X[:, i] ** 2)[:, None])
    for i in range(d):
        for j in range(i + 1, d):
            cols.append((X[:, i] * X[:, j])[:, None])
    return np.hstack(cols)


def _poly3_features(X: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    cols = [_poly2_features(X)]
    for i in range(d):
        for j in range(i, d):
            for k in range(j, d):
                cols.append((X[:, i] * X[:, j] * X[:, k])[:, None])
    return np.hstack(cols)


def _parse_pdb_ca_contacts(pdb_path: Path, cutoff: float = 8.0) -> Dict[int, int]:
    coords = []
    seen_res = set()
    with open(pdb_path, "r") as f:
        for line in f:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                res_id = (line[21], line[22:27].strip())
                if res_id in seen_res:
                    continue
                seen_res.add(res_id)
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not coords:
        return {}
    arr = np.asarray(coords, dtype=np.float64)
    diff = arr[:, None, :] - arr[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    counts = np.sum((dist2 <= cutoff * cutoff) & (dist2 > 1e-6), axis=1)
    return {pos + 1: int(cnt) for pos, cnt in enumerate(counts)}


def run_benchmark_1_megascale(shared_vm: GraphLanVM) -> Dict:
    t0 = time.time()
    print("\n=== BENCHMARK 1: REAL MEGASCALE PROTEINS (51,545 variants, STRICT 5-fold UNSEEN-DOMAIN CV) ===")
    df = pd.read_parquet(MEGA_DIR / "megascale_test0.parquet")
    pdb_dir = MEGA_DIR / "megascale_pdbs"
    pdb_files = {}
    for p in pdb_dir.rglob("*.pdb"):
        pdb_files[p.name] = p
        pdb_files[p.stem] = p

    contacts_cache: Dict[str, Dict[int, int]] = {}
    rows = []
    for wt_name, sub in df.groupby("WT_name"):
        pdb_path = pdb_files.get(wt_name) or pdb_files.get(wt_name.replace(".pdb", ""))
        if pdb_path is None:
            continue
        if wt_name not in contacts_cache:
            contacts_cache[wt_name] = _parse_pdb_ca_contacts(pdb_path, cutoff=8.0)
        cmap = contacts_cache[wt_name]
        if not cmap:
            continue
        for rec in sub[["mut_type", "ddG_ML"]].itertuples(index=False):
            m = str(rec.mut_type)
            if len(m) < 3 or ":" in m or not np.isfinite(rec.ddG_ML):
                continue
            wt_aa, mut_aa = m[0], m[-1]
            try:
                pos = int(m[1:-1])
            except ValueError:
                continue
            if pos not in cmap or wt_aa not in KD_HYDRO or mut_aa not in KD_HYDRO:
                continue
            wh, mh = KD_HYDRO[wt_aa], KD_HYDRO[mut_aa]
            wv, mv = AA_VOL[wt_aa] / 100.0, AA_VOL[mut_aa] / 100.0
            pg = 1.0 if (wt_aa in ("P", "G") or mut_aa in ("P", "G")) else 0.0
            rows.append((wt_name, f"{wt_aa}->{mut_aa}", wh, mh - wh, wv, mv - wv, float(cmap[pos]), pg, float(rec.ddG_ML)))

    mdf = pd.DataFrame(rows, columns=["wt_name", "sub_pair", "WT_Hydro", "dHydro", "WT_Vol", "dVol", "Burial_8A", "ProGly", "ddg"])
    fnames_6 = ["WT_Hydro", "dHydro", "WT_Vol", "dVol", "Burial_8A", "ProGly"]
    X_all = mdf[fnames_6].to_numpy(dtype=np.float64)
    y_all = mdf["ddg"].to_numpy(dtype=np.float64)

    domains = sorted(mdf["wt_name"].unique())
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(domains), 5)

    # Accumulators across all 5 STRICT UNSEEN-DOMAIN folds
    y_te_all = []
    # Mode A (pure 6 features, zero substitution lookup table)
    p_flat6, p_poly2, p_poly3, p_gl6 = [], [], [], []
    k_gl6_list, depth_gl6_list = [], []
    # Mode B (with train-only Level-1 substitution lookup `sub_mean` — exact apples-to-apples with hand-crafted 2-dir hack!)
    p_sub_flat, p_hack_2dir, p_gl_sub = [], [], []
    k_gl_sub_list, depth_gl_sub_list = [], []

    last_g6_proj, last_gsub_proj = None, None
    for f_idx, test_doms in enumerate(folds):
        mask_te = mdf["wt_name"].isin(set(test_doms)).to_numpy()
        mask_tr = ~mask_te
        Xtr, ytr = X_all[mask_tr], y_all[mask_tr]
        Xte, yte = X_all[mask_te], y_all[mask_te]
        y_te_all.append(yte)

        # --- MODE A: Pure 6 biophysical+3D features ---
        p_flat6.append(_fit_ridge(Xtr, ytr, Xte, alpha=1.0))
        p_poly2.append(_fit_ridge(_poly2_features(Xtr), ytr, _poly2_features(Xte), alpha=10.0))
        p_poly3.append(_fit_ridge(_poly3_features(Xtr), ytr, _poly3_features(Xte), alpha=50.0))

        vm6 = GraphLanVM(build_recursive_solver_graphlan(), seed=42 + f_idx, max_depth=3, max_seams_per_depth=6, kraft_margin_bits=8.0)
        g6, r6 = vm6.execute_solver_graph(Xtr, ytr, f"MegaScale_6f_fold{f_idx}", feature_names=fnames_6)
        p_gl6.append(vm6.engine.predict(Xte))
        k_gl6_list.append(len(r6.accepted_seams) + 1)
        depth_gl6_list.append(r6.detected_depth)
        if f_idx == 0:
            last_g6_proj = project_to_interpretable(g6)
            # Also register fold-0 model in shared cross-domain VM!
            shared_vm.execute_solver_graph(Xtr, ytr, "Real_MegaScale_Proteins", feature_names=fnames_6)

        # --- MODE B: With Level-1 substitution lookup (exact apples-to-apples vs hand-crafted 2-dir hack!) ---
        tr_df = mdf.iloc[np.where(mask_tr)[0]]
        te_df = mdf.iloc[np.where(mask_te)[0]]
        g_mean = float(tr_df["ddg"].mean())
        sub_means = tr_df.groupby("sub_pair")["ddg"].mean().to_dict()
        tr_sub = tr_df["sub_pair"].map(sub_means).fillna(g_mean).to_numpy()
        te_sub = te_df["sub_pair"].map(sub_means).fillna(g_mean).to_numpy()
        p_sub_flat.append(te_sub)

        # Hand-crafted 2-direction hack from run_multilevel_generating_system_bridge.py (6 params!)
        c_tr, c_te = Xtr[:, 4], Xte[:, 4]
        H_tr = np.column_stack([tr_sub, c_tr, tr_sub * c_tr, c_tr * Xtr[:, 0], c_tr * Xtr[:, 1]])
        H_te = np.column_stack([te_sub, c_te, te_sub * c_te, c_te * Xte[:, 0], c_te * Xte[:, 1]])
        p_hack_2dir.append(_fit_ridge(H_tr, ytr, H_te, alpha=1e-3))

        # Blind GraphLanVM given [sub_mean, WT_Hydro, dHydro, WT_Vol, dVol, Burial_8A, ProGly]
        fnames_7 = ["SubMean", "WT_Hydro", "dHydro", "WT_Vol", "dVol", "Burial_8A", "ProGly"]
        Xtr7 = np.column_stack([tr_sub, Xtr])
        Xte7 = np.column_stack([te_sub, Xte])
        vm7 = GraphLanVM(build_recursive_solver_graphlan(), seed=100 + f_idx, max_depth=3, max_seams_per_depth=6, kraft_margin_bits=8.0)
        g7, r7 = vm7.execute_solver_graph(Xtr7, ytr, f"MegaScale_7f_fold{f_idx}", feature_names=fnames_7)
        p_gl_sub.append(vm7.engine.predict(Xte7))
        k_gl_sub_list.append(len(r7.accepted_seams) + 1)
        depth_gl_sub_list.append(r7.detected_depth)
        if f_idx == 0:
            last_gsub_proj = project_to_interpretable(g7)

    y_cat = np.concatenate(y_te_all)
    # Null permutation check on MegaScale
    y_shuf = rng.permutation(y_all[:10000])
    vm_null = GraphLanVM(build_recursive_solver_graphlan(), seed=999)
    g_null, r_null = vm_null.execute_solver_graph(X_all[:10000], y_shuf, "MegaScale_shuffled_null", feature_names=fnames_6)

    res = {
        "n_variants": int(len(y_cat)),
        "n_domains": int(len(domains)),
        "runtime_sec": round(time.time() - t0, 2),
        "mode_A_pure_6_biophysical_features": {
            "flat_linear_L2": _mdl_eval(y_cat, np.concatenate(p_flat6), k_params=7),
            "handcrafted_dense_poly2_hack": _mdl_eval(y_cat, np.concatenate(p_poly2), k_params=28),
            "handcrafted_dense_poly3_hack": _mdl_eval(y_cat, np.concatenate(p_poly3), k_params=84),
            "blind_graphlan_recursive_solver": {
                **_mdl_eval(y_cat, np.concatenate(p_gl6), k_params=int(round(np.mean(k_gl6_list)))),
                "mean_depth": round(float(np.mean(depth_gl6_list)), 2),
                "fold0_graphlan_wire": last_g6_proj["wire"],
                "fold0_wire_bits": last_g6_proj["wire_bits"],
                "fold0_equation": last_g6_proj["equation"],
            },
        },
        "mode_B_with_sub_pair_lookup_vs_2dir_hack": {
            "flat_sub_pair_only": _mdl_eval(y_cat, np.concatenate(p_sub_flat), k_params=1),
            "handcrafted_2dir_biophysical_hack": _mdl_eval(y_cat, np.concatenate(p_hack_2dir), k_params=6),
            "blind_graphlan_recursive_solver": {
                **_mdl_eval(y_cat, np.concatenate(p_gl_sub), k_params=int(round(np.mean(k_gl_sub_list)))),
                "mean_depth": round(float(np.mean(depth_gl_sub_list)), 2),
                "fold0_graphlan_wire": last_gsub_proj["wire"],
                "fold0_wire_bits": last_gsub_proj["wire_bits"],
                "fold0_equation": last_gsub_proj["equation"],
            },
        },
        "shuffled_null_audit": {
            "detected_depth": r_null.detected_depth,
            "accepted_seams": len(r_null.accepted_seams),
            "wire": g_null.to_compact_wire(),
        },
    }
    print("  Mode A (6 pure features, unseen domains):")
    for k, v in res["mode_A_pure_6_biophysical_features"].items():
        print(f"    {k:34s}: R2={v['r2']:.4f}  r={v['pearson_r']:.4f}  k={v['k_params']:2d}  MDL={v['total_mdl_bits']:.1f}b")
    print("  Mode B (+sub_pair lookup, unseen domains):")
    for k, v in res["mode_B_with_sub_pair_lookup_vs_2dir_hack"].items():
        print(f"    {k:34s}: R2={v['r2']:.4f}  r={v['pearson_r']:.4f}  k={v['k_params']:2d}  MDL={v['total_mdl_bits']:.1f}b")
    print(f"  Shuffled null wire: {g_null.to_compact_wire()} (depth={r_null.detected_depth}, seams={len(r_null.accepted_seams)})")
    return res


_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def _canon(s: str) -> str:
    rc = s.translate(_COMP)[::-1]
    return s if s <= rc else rc


def _load_mpra_and_scan_gpu(cell: str, pwm_lo: torch.Tensor, max_rows: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    df = pd.read_csv(MPRA_DIR / f"{cell}_averaged.tsv", sep="\t")
    if "rev" in df.columns:
        df = df[df["rev"] == 0]
    seen = {}
    for rec in df[["seq", "mean_value", "fold"]].itertuples(index=False):
        s = str(rec.seq).upper()
        if len(s) < 150 or "N" in s:
            continue
        ck = _canon(s)
        if ck not in seen:
            seen[ck] = (s, float(rec.mean_value), int(rec.fold))
    keys = list(seen.keys())
    if max_rows > 0 and len(keys) > max_rows:
        keys = keys[:max_rows]
    seqs = [seen[k][0] for k in keys]
    ys = np.array([seen[k][1] for k in keys], dtype=np.float64)
    folds = np.array([seen[k][2] for k in keys], dtype=np.int32)

    N, L = len(seqs), len(seqs[0])
    lut = np.zeros(128, dtype=np.uint8)
    lut[ord("A")], lut[ord("C")], lut[ord("G")], lut[ord("T")] = 0, 1, 2, 3
    w_fwd = pwm_lo.to(DEVICE, dtype=torch.float32)
    w_rc = torch.flip(w_fwd, dims=[1, 2]).contiguous()
    tf_occ = np.zeros((N, w_fwd.shape[0]), dtype=np.float32)
    gc_cpg = np.zeros((N, 2), dtype=np.float32)

    bs = 2048
    for st in range(0, N, bs):
        en = min(N, st + bs)
        B = en - st
        arr = np.zeros((B, L), dtype=np.uint8)
        for i, s in enumerate(seqs[st:en]):
            arr[i, : len(s[:L])] = lut[np.frombuffer(s[:L].encode("ascii"), dtype=np.uint8)]
        gc_cpg[st:en, 0] = np.mean((arr == 1) | (arr == 2), axis=1)
        gc_cpg[st:en, 1] = np.mean((arr[:, :-1] == 1) & (arr[:, 1:] == 2), axis=1)
        oh = F.one_hot(torch.from_numpy(arr.astype(np.int64)).to(DEVICE), num_classes=4).permute(0, 2, 1).float()
        with torch.no_grad():
            both = torch.cat([F.conv1d(oh, w_fwd), F.conv1d(oh, w_rc)], dim=2)
            tf_occ[st:en] = (torch.logsumexp(both, dim=2) - math.log(both.shape[2])).cpu().numpy()
    return np.hstack([tf_occ, gc_cpg]), ys, folds, keys


def run_benchmark_2_human_enhancers(shared_vm: GraphLanVM) -> Dict:
    t0 = time.time()
    print("\n=== BENCHMARK 2: REAL HUMAN CANCER ENHANCERS (K562 & HepG2 lentiMPRA, STRICT fold==10) ===")
    bank = torch.load(BANK_PATH, map_location="cpu", weights_only=False)
    pwm_lo = bank["pwm_lo"] if "pwm_lo" in bank else bank["pwms"]
    tf_names = list(bank.get("tf_names", [f"TF{i}" for i in range(pwm_lo.shape[0])]))

    out: Dict[str, object] = {}
    cell_cache = {}
    for cell in ["K562", "HepG2"]:
        X_full, y_full, folds, keys = _load_mpra_and_scan_gpu(cell, pwm_lo)
        cell_cache[cell] = (X_full, y_full, folds, keys)
        tr_m = folds != 10
        te_m = folds == 10
        Xtr_all, ytr = X_full[tr_m], y_full[tr_m]
        Xte_all, yte = X_full[te_m], y_full[te_m]

        # Select Top-10 biophysical TFs STRICTLY on TRAIN (zero test leakage!) + GC + CpG
        corrs = np.array([abs(float(np.corrcoef(Xtr_all[:, j], ytr)[0, 1])) for j in range(160)])
        top10 = np.argsort(corrs)[::-1][:10]
        sel_idx = list(top10) + [160, 161]
        sel_names = [str(tf_names[j]) for j in top10] + ["GC", "CpG"]

        Xtr, Xte = Xtr_all[:, sel_idx].astype(np.float64), Xte_all[:, sel_idx].astype(np.float64)

        # 1. Flat L2 Linear Core (12 features -> 13 params)
        p_lin = _fit_ridge(Xtr, ytr, Xte, alpha=10.0)
        # 2. Hand-crafted 2-Direction Dense Pairwise + Quad Hack (90 features -> 91 params!)
        Xtr_p2, Xte_p2 = _poly2_features(Xtr), _poly2_features(Xte)
        p_hack = _fit_ridge(Xtr_p2, ytr, Xte_p2, alpha=100.0)
        # 3. Blind RecursiveSCurHASA via GraphLanVM (on 25k train subsample for fast discovery, refit/predict on full held-out chr fold==10!)
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(len(Xtr), size=min(25000, len(Xtr)), replace=False)
        vm = GraphLanVM(build_recursive_solver_graphlan(), seed=42, max_depth=3, max_seams_per_depth=12, kraft_margin_bits=8.0)
        g_mod, rep = vm.execute_solver_graph(Xtr[sub_idx], ytr[sub_idx], f"Real_{cell}_Enhancers", feature_names=sel_names)
        p_gl = vm.engine.predict(Xte)
        proj = project_to_interpretable(g_mod)

        # Also register in shared cross-domain VM!
        shared_vm.execute_solver_graph(Xtr[sub_idx], ytr[sub_idx], f"Real_{cell}_Enhancers", feature_names=sel_names)

        # Shuffled null check
        vm_null = GraphLanVM(build_recursive_solver_graphlan(), seed=77, max_depth=3, max_seams_per_depth=12, kraft_margin_bits=8.0)
        g_null, r_null = vm_null.execute_solver_graph(Xtr[sub_idx[:8000]], rng.permutation(ytr[sub_idx[:8000]]), f"{cell}_null", feature_names=sel_names)

        out[cell] = {
            "n_train": int(len(ytr)),
            "n_test_fold10": int(len(yte)),
            "selected_top_features": sel_names,
            "flat_linear_L2": _mdl_eval(yte, p_lin, k_params=len(sel_idx) + 1),
            "handcrafted_2dir_dense_poly2_hack": _mdl_eval(yte, p_hack, k_params=Xtr_p2.shape[1] + 1),
            "blind_graphlan_recursive_solver": {
                **_mdl_eval(yte, p_gl, k_params=len(rep.accepted_seams) + 1),
                "detected_depth": rep.detected_depth,
                "braess_pruned": rep.braess_pruned_count,
                "graphlan_wire": proj["wire"],
                "wire_bits": proj["wire_bits"],
                "equation": proj["equation"],
            },
            "shuffled_null_wire": g_null.to_compact_wire(),
            "shuffled_null_depth": r_null.detected_depth,
        }
        print(f"  {cell} (n_tr={len(ytr)}, n_te={len(yte)}):")
        for nm in ["flat_linear_L2", "handcrafted_2dir_dense_poly2_hack", "blind_graphlan_recursive_solver"]:
            v = out[cell][nm]
            print(f"    {nm:36s}: R2={v['r2']:.4f}  r={v['pearson_r']:.4f}  k={v['k_params']:2d}  MDL={v['total_mdl_bits']:.1f}b")
        print(f"    GraphLan wire ({proj['wire_bits']}): {proj['wire']}")
        print(f"    Shuffled null: {g_null.to_compact_wire()} (depth={r_null.detected_depth})")

    # Differential Cell-State Switch: Delta(K562 - HepG2) on matched human enhancers!
    Xk, yk, fk, kk = cell_cache["K562"]
    Xh, yh, fh, kh = cell_cache["HepG2"]
    h_idx = {k: i for i, k in enumerate(kh)}
    mk_i, mh_i = [], []
    for i, k in enumerate(kk):
        if k in h_idx:
            mk_i.append(i)
            mh_i.append(h_idx[k])
    mk_i, mh_i = np.array(mk_i), np.array(mh_i)
    X_m = Xk[mk_i]
    y_diff = yk[mk_i] - yh[mh_i]
    f_m = fk[mk_i]
    tr_m, te_m = f_m != 10, f_m == 10
    corrs = np.array([abs(float(np.corrcoef(X_m[tr_m, j], y_diff[tr_m])[0, 1])) for j in range(160)])
    top10 = np.argsort(corrs)[::-1][:10]
    sel_idx = list(top10) + [160, 161]
    sel_names = [str(tf_names[j]) for j in top10] + ["GC", "CpG"]
    Xtr, ytr = X_m[tr_m][:, sel_idx].astype(np.float64), y_diff[tr_m]
    Xte, yte = X_m[te_m][:, sel_idx].astype(np.float64), y_diff[te_m]

    p_lin = _fit_ridge(Xtr, ytr, Xte, alpha=10.0)
    Xtr_p2, Xte_p2 = _poly2_features(Xtr), _poly2_features(Xte)
    p_hack = _fit_ridge(Xtr_p2, ytr, Xte_p2, alpha=100.0)
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(Xtr), size=min(25000, len(Xtr)), replace=False)
    vm_d = GraphLanVM(build_recursive_solver_graphlan(), seed=42, max_depth=3, max_seams_per_depth=12, kraft_margin_bits=8.0)
    gd, rd = vm_d.execute_solver_graph(Xtr[sub_idx], ytr[sub_idx], "Real_K562_minus_HepG2_Switch", feature_names=sel_names)
    p_gl = vm_d.engine.predict(Xte)
    proj_d = project_to_interpretable(gd)
    shared_vm.execute_solver_graph(Xtr[sub_idx], ytr[sub_idx], "Real_K562_minus_HepG2_Switch", feature_names=sel_names)

    out["K562_minus_HepG2_Switch"] = {
        "n_matched_train": int(len(ytr)),
        "n_matched_test_fold10": int(len(yte)),
        "selected_top_features": sel_names,
        "flat_linear_L2": _mdl_eval(yte, p_lin, k_params=len(sel_idx) + 1),
        "handcrafted_2dir_dense_poly2_hack": _mdl_eval(yte, p_hack, k_params=Xtr_p2.shape[1] + 1),
        "blind_graphlan_recursive_solver": {
            **_mdl_eval(yte, p_gl, k_params=len(rd.accepted_seams) + 1),
            "detected_depth": rd.detected_depth,
            "braess_pruned": rd.braess_pruned_count,
            "graphlan_wire": proj_d["wire"],
            "wire_bits": proj_d["wire_bits"],
            "equation": proj_d["equation"],
        },
    }
    print(f"  K562-minus-HepG2 Differential Switch (n_tr={len(ytr)}, n_te={len(yte)}):")
    for nm in ["flat_linear_L2", "handcrafted_2dir_dense_poly2_hack", "blind_graphlan_recursive_solver"]:
        v = out["K562_minus_HepG2_Switch"][nm]
        print(f"    {nm:36s}: R2={v['r2']:.4f}  r={v['pearson_r']:.4f}  k={v['k_params']:2d}  MDL={v['total_mdl_bits']:.1f}b")
    out["runtime_sec"] = round(time.time() - t0, 2)
    return out


def main() -> None:
    shared_vm = GraphLanVM(build_recursive_solver_graphlan(), seed=42, max_depth=3, max_seams_per_depth=10, kraft_margin_bits=8.0)
    b1 = run_benchmark_1_megascale(shared_vm)
    b2 = run_benchmark_2_human_enhancers(shared_vm)

    # Benchmark 3: Cross-Domain Homoiconic Meta-Sleep across REAL Proteins + REAL Human Cancer Enhancers!
    comp = shared_vm.compress_graphlan_corpus()
    print("\n=== BENCHMARK 3: CROSS-DOMAIN HOMOICONIC META-SLEEP (PROTEINS + CANCER ENHANCERS) ===")
    print("  Macros abstracted:", comp["macros_abstracted"])
    print(f"  Raw corpus wire bits: {comp['raw_corpus_bits']} -> Compressed: {comp['compressed_corpus_bits']} (wire delta={comp['wire_bits_saved']}b)")
    print(f"  Meta-Sleep Solver Library Bits Collapsed: {comp['meta_sleep_bits_collapsed']} bits")

    payload = {
        "benchmark_1_megascale_unseen_domains": b1,
        "benchmark_2_human_cancer_enhancers_fold10": b2,
        "benchmark_3_cross_domain_homoiconic_metasleep": {
            "universes_solved": [g.name for g in shared_vm.model_graphs],
            "solver_graphlan_wire": comp["solver_graphlan_wire"],
            "solver_graphlan_bits": comp["solver_graphlan_bits"],
            "macros_abstracted": comp["macros_abstracted"],
            "raw_corpus_bits": comp["raw_corpus_bits"],
            "compressed_corpus_bits": comp["compressed_corpus_bits"],
            "wire_bits_saved": comp["wire_bits_saved"],
            "meta_sleep_bits_collapsed": comp["meta_sleep_bits_collapsed"],
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full results to {OUT_JSON}")


if __name__ == "__main__":
    main()
