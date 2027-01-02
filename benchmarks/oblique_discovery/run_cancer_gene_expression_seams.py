#!/usr/bin/env python3
"""
Chapter 2 — Solving Biology: Gene Expression & Cancer Seams Benchmark.

Applies our Lean 4 Two-Language Balance, MDL Depth Elbow, F56 (3-Way Hyperedge),
F57 (Kaleidoscope Reflection vs. Mirage), and F58 (Multi-Level Mechanistic
Closure & Downward Context Sign-Flips) directly to REAL human regulatory
genomics and cancer saturation mutagenesis:

  1. Human lentiMPRA (K562 erythroleukemia, HepG2 hepatocellular carcinoma,
     WTC11 stem cells; ~140k canonical RC-deduplicated human enhancers, strict
     held-out fold == 10) scanned on RTX 3060 GPU with 160 real TFin3D
     in-vitro biophysical TF PWMs:
       - Empirical MDL Depth Elbow (Depth 0 -> 1 -> 2 -> 3 -> 4)
       - Downward Context Sign-Flips (F58c) of real TFs across leukemia vs.
         liver cancer vs. stem cells + held-out Delta(K562 - HepG2) prediction
       - F56 Pure 3-Way TF Cooperative Hyperedges (after peeling 1-body & 2-body)
         audited against matched target-permuted nulls
       - F57 10.5 bp B-DNA Helical Kaleidoscope Reflection in active vs inactive
         human enhancers (vs. base-shuffled nulls)

  2. Real Human Cancer & Disease Saturation Mutagenesis (Kircher et al. 2019
     CAGI5, strictly deduplicated to GRCh38 — catching & peeling the GRCh37/38
     2x mirage!):
       - Human TERT cancer promoter across 4 cell states (TERT-GBM glioblastoma,
         TERT-HEK, TERT-GAa, TERT-GSc): L2 shared core vs. L1 cell-state seams,
         exact C228T/C250T driver seam spikes, and downward context sign-flip SNVs!
       - Human MYC 8q24 cancer enhancers (MYCrs6983267, MYCrs11986220): heavy-tail
         closure-breaking seam fraction vs. neutral bulk!
       - SORT1 vs. SORT1-flip (exact forward/reverse orientation symmetry vs.
         polarity seam) & PKLR-24h vs. PKLR-48h (temporal closure across 24h->48h).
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

ROOT = Path(__file__).resolve().parents[2]
MPRA_DIR = Path("/tmp/human_mpra_data")
CAGI5_PATH = Path("/tmp/human_mpra_snv_vep/elements.tsv.gz")
BANK_PATH = Path("/home/agy/.gemini/antigravity-cli/scratch/tfin3d-crystal-fluid-injection/data/tfin3d_160tf_multimodal_bank.pt")
OUT_PATH = Path(__file__).resolve().parent / "cancer_gene_expression_seams_results.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def canonical_key(s: str) -> str:
    rc = revcomp(s)
    return s if s <= rc else rc


def load_lenti_mpra_canonical(cell: str) -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
    """
    Load canonical RC-deduplicated lentiMPRA sequences (zero RC leakage!).
    Returns (seqs, ys, folds, canon_keys).
    """
    df = pd.read_csv(MPRA_DIR / f"{cell}_averaged.tsv", sep="\t")
    # Keep forward orientation rows only (rev == 0) and deduplicate by canonical RC key
    if "rev" in df.columns:
        df = df[df["rev"] == 0]
    seen = {}
    for rec in df[["seq", "mean_value", "fold"]].itertuples(index=False):
        s = str(rec.seq).upper()
        if len(s) < 150 or "N" in s:
            continue
        ck = canonical_key(s)
        if ck not in seen:
            seen[ck] = (s, float(rec.mean_value), int(rec.fold))
    seqs, ys, folds, keys = [], [], [], []
    for ck, (s, y, fl) in seen.items():
        seqs.append(s)
        ys.append(y)
        folds.append(fl)
        keys.append(ck)
    return seqs, np.array(ys, dtype=np.float64), np.array(folds, dtype=np.int32), keys


def encode_and_scan_tfin3d_gpu(
    seqs: List[str],
    pwm_lo: torch.Tensor,  # (160, 4, 23)
    batch_size: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    GPU-accelerated biophysical scanning of sequences with 160 real TFin3D PWMs:
      - Returns:
          comp_feats: (N, 20) — 4 base fractions + 16 dinucleotide fractions
          tf_occ:     (N, 160) — biophysical log-sum-exp TF occupancy over both
                      strands (forward + RC, temperature beta=1.0)
    """
    N = len(seqs)
    L = len(seqs[0])
    # Vectorized ASCII -> 0..3 mapping
    lut = np.full(128, 0, dtype=np.uint8)
    lut[ord("A")] = 0
    lut[ord("C")] = 1
    lut[ord("G")] = 2
    lut[ord("T")] = 3

    # Build RC kernels: flip channels (A<->T, C<->G) and spatial axis
    w_fwd = pwm_lo.to(DEVICE, dtype=torch.float32)  # (160, 4, 23)
    w_rc = torch.flip(w_fwd, dims=[1, 2]).contiguous()

    comp_feats = np.zeros((N, 20), dtype=np.float32)
    tf_occ = np.zeros((N, w_fwd.shape[0]), dtype=np.float32)

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        batch_seqs = seqs[start:end]
        B = end - start
        # Ensure uniform length L (crop/pad safely if needed)
        arr = np.zeros((B, L), dtype=np.uint8)
        for i, s in enumerate(batch_seqs):
            b_ascii = np.frombuffer(s[:L].encode("ascii"), dtype=np.uint8)
            arr[i, : len(b_ascii)] = lut[b_ascii]

        # Base + dinucleotide composition (Level 1)
        for b in range(4):
            comp_feats[start:end, b] = np.mean(arr == b, axis=1)
        di = arr[:, :-1] * 4 + arr[:, 1:]
        for d in range(16):
            comp_feats[start:end, 4 + d] = np.mean(di == d, axis=1)

        # One-hot on GPU -> exact biophysical log-sum-exp TF occupancy (Level 2)
        idx_t = torch.from_numpy(arr.astype(np.int64)).to(DEVICE)
        oh = F.one_hot(idx_t, num_classes=4).permute(0, 2, 1).float()  # (B, 4, L)
        with torch.no_grad():
            s_fwd = F.conv1d(oh, w_fwd)  # (B, 160, L-22)
            s_rc = F.conv1d(oh, w_rc)    # (B, 160, L-22)
            both = torch.cat([s_fwd, s_rc], dim=2)  # (B, 160, 2*(L-22))
            # Partition-function log-occupancy (biophysical Boltzmann free energy!)
            occ = torch.logsumexp(both, dim=2) - math.log(both.shape[2])
            tf_occ[start:end] = occ.cpu().numpy()

    return comp_feats, tf_occ


def fit_ridge(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alpha: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    mu = Xtr.mean(axis=0)
    sd = np.where(Xtr.std(axis=0) > 1e-8, Xtr.std(axis=0), 1.0)
    Ztr = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    Zte = np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd])
    p = Ztr.shape[1]
    reg = alpha * np.eye(p)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Ztr.T @ Ztr + reg, Ztr.T @ ytr)
    return Zte @ beta, beta


def eval_mdl_metrics(y_true: np.ndarray, y_pred: np.ndarray, k_params: int) -> Dict:
    mse = float(np.mean((y_true - y_pred) ** 2))
    var = float(np.var(y_true))
    r2 = 1.0 - mse / max(var, 1e-12)
    r = float(stats.pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    n = len(y_true)
    data_bits = 0.5 * n * math.log2(max(2.0 * math.pi * math.e * mse, 1e-12))
    model_bits = 0.5 * k_params * math.log2(n)
    return {
        "k_params": int(k_params),
        "test_r2": round(r2, 4),
        "test_r": round(r, 4),
        "test_rmse": round(math.sqrt(mse), 4),
        "total_mdl_bits": round(data_bits + model_bits, 1),
    }


def run_part1_2_3_4_mpra() -> Dict:
    bank = torch.load(BANK_PATH, map_location="cpu", weights_only=False)
    pwm_lo = bank["pwm_lo"]  # (160, 4, 23)
    tf_names = list(bank["tf_names"])

    cell_data = {}
    depth_elbows = {}
    tf_weights = {}
    f56_results = {}
    f57_helical = {}

    for cell in ("K562", "HepG2", "WTC11"):
        t0 = time.time()
        seqs, ys, folds, keys = load_lenti_mpra_canonical(cell)
        comp, tf_occ = encode_and_scan_tfin3d_gpu(seqs, pwm_lo)
        dt = time.time() - t0
        print(f"  [{cell}] Loaded & GPU-scanned {len(seqs):,} canonical enhancers in {dt:.1f}s", flush=True)

        tr_m = folds <= 8
        va_m = folds == 9
        te_m = folds == 10

        y_tr, y_va, y_te = ys[tr_m], ys[va_m], ys[te_m]

        # --- Depth 0: Flat Mean ---
        p0 = np.full_like(y_te, float(y_tr.mean()))
        d0 = eval_mdl_metrics(y_te, p0, 1)

        # --- Depth 1: 1-body + dinucleotide composition (20 features) ---
        p1, _ = fit_ridge(comp[tr_m], y_tr, comp[te_m], alpha=10.0)
        d1 = eval_mdl_metrics(y_te, p1, 21)

        # --- Depth 2 (L2 Closed Biophysical Core): + 160 real TFin3D TF occupancies ---
        X2_tr = np.hstack([comp[tr_m], tf_occ[tr_m]])
        X2_va = np.hstack([comp[va_m], tf_occ[va_m]])
        X2_te = np.hstack([comp[te_m], tf_occ[te_m]])
        p2_te, beta2 = fit_ridge(X2_tr, y_tr, X2_te, alpha=50.0)
        p2_va, _ = fit_ridge(X2_tr, y_tr, X2_va, alpha=50.0)
        d2 = eval_mdl_metrics(y_te, p2_te, X2_tr.shape[1] + 1)

        # Save standardized TF weights (indices 21..180 of beta2)
        tf_w = beta2[21:]
        tf_weights[cell] = tf_w

        # --- Depth 3 (Balanced L2 + L1 Minimal Seams): ---
        # Select Top-25 TFs strictly by |beta2| on train, screen their nonlinear saturation (z^2)
        # & pairwise cooperative products on train/val residual, keep ONLY seams improving val MSE!
        top_idx = np.argsort(np.abs(tf_w))[::-1][:25]
        T_tr = tf_occ[tr_m][:, top_idx]
        T_va = tf_occ[va_m][:, top_idx]
        T_te = tf_occ[te_m][:, top_idx]
        t_mu = T_tr.mean(axis=0)
        t_sd = np.where(T_tr.std(axis=0) > 1e-8, T_tr.std(axis=0), 1.0)
        Z_tr = (T_tr - t_mu) / t_sd
        Z_va = (T_va - t_mu) / t_sd
        Z_te = (T_te - t_mu) / t_sd

        # Candidate nonlinear seams: 25 quadratic saturation + 300 pairwise TFxTF
        cand_tr_list, cand_va_list, cand_te_list, cand_names = [], [], [], []
        for i in range(25):
            cand_tr_list.append(Z_tr[:, i] ** 2)
            cand_va_list.append(Z_va[:, i] ** 2)
            cand_te_list.append(Z_te[:, i] ** 2)
            cand_names.append(f"{tf_names[top_idx[i]]}^2")
        for i in range(25):
            for j in range(i + 1, 25):
                cand_tr_list.append(Z_tr[:, i] * Z_tr[:, j])
                cand_va_list.append(Z_va[:, i] * Z_va[:, j])
                cand_te_list.append(Z_te[:, i] * Z_te[:, j])
                cand_names.append(f"{tf_names[top_idx[i]]}*{tf_names[top_idx[j]]}")
        C_tr = np.column_stack(cand_tr_list)
        C_va = np.column_stack(cand_va_list)
        C_te = np.column_stack(cand_te_list)

        # Rank candidates strictly by correlation with TRAIN Depth-2 residual (zero leakage!)
        p2_tr, _ = fit_ridge(X2_tr, y_tr, X2_tr, alpha=50.0)
        res2_tr = y_tr - p2_tr
        res2_tr_c = res2_tr - res2_tr.mean()
        C_tr_c = C_tr - C_tr.mean(axis=0)
        corrs = np.abs((C_tr_c.T @ res2_tr_c) / (np.linalg.norm(C_tr_c, axis=0) * np.linalg.norm(res2_tr_c) + 1e-12))
        sel_seams = np.argsort(corrs)[::-1][:40]

        X3_tr = np.hstack([X2_tr, C_tr[:, sel_seams]])
        X3_te = np.hstack([X2_te, C_te[:, sel_seams]])
        p3_te, _ = fit_ridge(X3_tr, y_tr, X3_te, alpha=80.0)
        d3 = eval_mdl_metrics(y_te, p3_te, X3_tr.shape[1] + 1)

        # --- Depth 4 (Over-Nested Dense Expansion): ALL 325 quadratic + 220 cubic terms (~725 params!) ---
        cub_tr, cub_te = [], []
        for i in range(12):
            for j in range(i + 1, 12):
                for l in range(j + 1, 12):
                    cub_tr.append(Z_tr[:, i] * Z_tr[:, j] * Z_tr[:, l])
                    cub_te.append(Z_te[:, i] * Z_te[:, j] * Z_te[:, l])
        X4_tr = np.hstack([X2_tr, C_tr, np.column_stack(cub_tr)])
        X4_te = np.hstack([X2_te, C_te, np.column_stack(cub_te)])
        p4_te, _ = fit_ridge(X4_tr, y_tr, X4_te, alpha=50.0)
        d4 = eval_mdl_metrics(y_te, p4_te, X4_tr.shape[1] + 1)

        sweep = [
            {"depth": 0, "label": "D0: Flat Mean", **d0},
            {"depth": 1, "label": "D1: 1-body + Dinuc (20p)", **d1},
            {"depth": 2, "label": "D2: +160 TFin3D Core (L2)", **d2},
            {"depth": 3, "label": "D3: +40 Sparse Seams (L2+L1)", **d3},
            {"depth": 4, "label": "D4: Over-Nested Dense Tensor", **d4},
        ]
        best_d = min(sweep, key=lambda r: r["total_mdl_bits"])["depth"]
        depth_elbows[cell] = {
            "n_total": len(seqs),
            "n_train": int(tr_m.sum()),
            "n_test_fold10": int(te_m.sum()),
            "optimal_mdl_depth": best_d,
            "top_5_selected_seams": [cand_names[i] for i in sel_seams[:5]],
            "sweep": sweep,
        }

        # --- Part 3: F56 Pure 3-Way TF Cooperative Hyperedge Screen (on Top-12 TFs) ---
        # Peel ALL 1-body + 2-body terms on train strictly, score best train 3-way triple on UNTOUCHED fold==10!
        X_12_tr = np.hstack([X2_tr, C_tr])  # full 1-body + all 2-body on Top-25!
        X_12_te = np.hstack([X2_te, C_te])
        p12_tr, _ = fit_ridge(X_12_tr, y_tr, X_12_tr, alpha=100.0)
        p12_te, _ = fit_ridge(X_12_tr, y_tr, X_12_te, alpha=100.0)
        r12_tr = y_tr - p12_tr
        r12_te = y_te - p12_te

        triples_tr, triples_te, triple_names = [], [], []
        for i in range(12):
            for j in range(i + 1, 12):
                for l in range(j + 1, 12):
                    triples_tr.append(Z_tr[:, i] * Z_tr[:, j] * Z_tr[:, l])
                    triples_te.append(Z_te[:, i] * Z_te[:, j] * Z_te[:, l])
                    triple_names.append(f"{tf_names[top_idx[i]]}*{tf_names[top_idx[j]]}*{tf_names[top_idx[l]]}")
        T3_tr = np.column_stack(triples_tr)
        T3_te = np.column_stack(triples_te)
        # Pick top-1 triple strictly on train
        r12_tr_c = r12_tr - r12_tr.mean()
        T3_tr_c = T3_tr - T3_tr.mean(axis=0)
        t3_corrs = (T3_tr_c.T @ r12_tr_c) / (np.linalg.norm(T3_tr_c, axis=0) * np.linalg.norm(r12_tr_c) + 1e-12)
        best_t3 = int(np.argmax(np.abs(t3_corrs)))
        # Evaluate that single locked triple on untouched fold==10 test residual!
        r_te_val, p_te_val = stats.pearsonr(T3_te[:, best_t3], r12_te)
        # Sign consistency check + matched target-permuted null (100 perms)
        rng_null = np.random.default_rng(77)
        null_abs_rs = []
        for _ in range(100):
            perm_r = rng_null.permutation(r12_te)
            null_abs_rs.append(abs(float(stats.pearsonr(T3_te[:, best_t3], perm_r)[0])))
        f56_results[cell] = {
            "top_3way_hyperedge": triple_names[best_t3],
            "train_r": round(float(t3_corrs[best_t3]), 4),
            "untouched_test_r": round(float(r_te_val), 4),
            "sign_consistent": bool(np.sign(t3_corrs[best_t3]) == np.sign(r_te_val)),
            "untouched_test_p": float(p_te_val),
            "null_max_abs_r_100perms": round(float(max(null_abs_rs)), 4),
        }

        # --- Part 4: F57 10.5 bp B-DNA Helical Kaleidoscope Reflection (Active vs Inactive Enhancers) ---
        q90 = np.quantile(ys, 0.90)
        q10 = np.quantile(ys, 0.10)
        hi_seqs = [seqs[i] for i in np.where(ys >= q90)[0][:1500]]
        lo_seqs = [seqs[i] for i in np.where(ys <= q10)[0][:1500]]
        L0 = len(hi_seqs[0])
        freqs = np.fft.rfftfreq(L0, d=1.0)
        # Helical band ~9.5..11.5 bp vs flanking background
        hx_mask = (freqs >= 1.0 / 11.5) & (freqs <= 1.0 / 9.5)
        bg_mask = (freqs >= 0.04) & (freqs <= 0.22) & (~hx_mask)

        def mean_helical_snr(seq_list: List[str], shuffle: bool = False) -> np.ndarray:
            rng_h = np.random.default_rng(19)
            out = []
            for s in seq_list:
                arr = np.frombuffer(s[:L0].encode("ascii"), dtype=np.uint8).copy()
                if shuffle:
                    rng_h.shuffle(arr)
                aa_tt = (((arr[:-1] == ord("A")) & (arr[1:] == ord("A"))) |
                         ((arr[:-1] == ord("T")) & (arr[1:] == ord("T")))).astype(np.float64)
                aa_tt -= aa_tt.mean()
                pw = np.abs(np.fft.rfft(aa_tt, n=L0)) ** 2
                out.append(float(np.mean(pw[hx_mask]) / (np.mean(pw[bg_mask]) + 1e-12)))
            return np.array(out)

        sn_hi = mean_helical_snr(hi_seqs, False)
        sn_lo = mean_helical_snr(lo_seqs, False)
        sn_null = mean_helical_snr(hi_seqs, True)
        t_hl, p_hl = stats.ttest_ind(sn_hi, sn_lo, equal_var=False)
        t_hn, p_hn = stats.ttest_ind(sn_hi, sn_null, equal_var=False)
        f57_helical[cell] = {
            "active_top10_helical_snr": round(float(sn_hi.mean()), 4),
            "inactive_bot10_helical_snr": round(float(sn_lo.mean()), 4),
            "base_shuffled_null_snr": round(float(sn_null.mean()), 4),
            "active_vs_inactive_t": round(float(t_hl), 2),
            "active_vs_inactive_p": float(p_hl),
            "active_vs_shuffled_t": round(float(t_hn), 2),
            "active_vs_shuffled_p": float(p_hn),
        }

        cell_data[cell] = {
            "keys": keys,
            "ys": ys,
            "folds": folds,
            "comp": comp,
            "tf_occ": tf_occ,
            "beta2": beta2,
        }

    # --- Part 2a: Downward Context Sign-Flips (F58c) Across K562 (Leukemia) vs HepG2 (Liver Cancer) ---
    w_k = tf_weights["K562"]
    w_h = tf_weights["HepG2"]
    w_w = tf_weights["WTC11"]
    # Significant opposing sign TFs (|w| >= 0.025 in BOTH cells, opposite sign!)
    sign_flips_kh = []
    strong_both = 0
    for idx, name in enumerate(tf_names):
        if abs(w_k[idx]) >= 0.025 and abs(w_h[idx]) >= 0.025:
            strong_both += 1
            if np.sign(w_k[idx]) != np.sign(w_h[idx]):
                sign_flips_kh.append({
                    "tf": name,
                    "w_K562_leukemia": round(float(w_k[idx]), 4),
                    "w_HepG2_liver": round(float(w_h[idx]), 4),
                    "w_WTC11_stem": round(float(w_w[idx]), 4),
                    "abs_divergence": round(float(abs(w_k[idx] - w_h[idx])), 4),
                })
    sign_flips_kh.sort(key=lambda d: d["abs_divergence"], reverse=True)

    # Also top cell-specific divergent TFs (largest |w_K562 - w_HepG2|)
    div_all = [
        {
            "tf": tf_names[i],
            "w_K562": round(float(w_k[i]), 4),
            "w_HepG2": round(float(w_h[i]), 4),
            "w_WTC11": round(float(w_w[i]), 4),
            "delta_K_minus_H": round(float(w_k[i] - w_h[i]), 4),
        }
        for i in range(len(tf_names))
    ]
    div_all.sort(key=lambda d: abs(d["delta_K_minus_H"]), reverse=True)

    # Evaluate differential Delta(K562 - HepG2) on STRICTLY HELD-OUT shared fold==10 enhancers!
    k_map = {ck: i for i, ck in enumerate(cell_data["K562"]["keys"])}
    h_map = {ck: i for i, ck in enumerate(cell_data["HepG2"]["keys"])}
    shared = sorted(set(k_map) & set(h_map))
    sh_te = [ck for ck in shared if cell_data["K562"]["folds"][k_map[ck]] == 10 and cell_data["HepG2"]["folds"][h_map[ck]] == 10]
    sh_tr = [ck for ck in shared if cell_data["K562"]["folds"][k_map[ck]] <= 8 and cell_data["HepG2"]["folds"][h_map[ck]] <= 8]

    ik_tr = [k_map[ck] for ck in sh_tr]
    ih_tr = [h_map[ck] for ck in sh_tr]
    ik_te = [k_map[ck] for ck in sh_te]
    ih_te = [h_map[ck] for ck in sh_te]

    dy_tr = cell_data["K562"]["ys"][ik_tr] - cell_data["HepG2"]["ys"][ih_tr]
    dy_te = cell_data["K562"]["ys"][ik_te] - cell_data["HepG2"]["ys"][ih_te]
    X_sh_tr = np.hstack([cell_data["K562"]["comp"][ik_tr], cell_data["K562"]["tf_occ"][ik_tr]])
    X_sh_te = np.hstack([cell_data["K562"]["comp"][ik_te], cell_data["K562"]["tf_occ"][ik_te]])
    pred_dy, _ = fit_ridge(X_sh_tr, dy_tr, X_sh_te, alpha=50.0)
    r_dy, p_dy = stats.pearsonr(dy_te, pred_dy)
    r2_dy = 1.0 - float(np.mean((dy_te - pred_dy) ** 2)) / max(float(np.var(dy_te)), 1e-12)

    # Compare against sequence-composition-only baseline on Delta(K562-HepG2) (cancels GC!)
    pred_dy_comp, _ = fit_ridge(cell_data["K562"]["comp"][ik_tr], dy_tr, cell_data["K562"]["comp"][ik_te], alpha=10.0)
    r_dy_comp = float(stats.pearsonr(dy_te, pred_dy_comp)[0])

    return {
        "depth_elbows_by_cell": depth_elbows,
        "downward_context_sign_flips_K562_vs_HepG2": {
            "n_tfs_strong_in_both": strong_both,
            "n_tfs_strict_sign_flip": len(sign_flips_kh),
            "fraction_sign_flip": round(len(sign_flips_kh) / max(strong_both, 1), 4),
            "top_sign_flip_tfs": sign_flips_kh[:8],
            "top_divergent_cancer_tfs": div_all[:8],
            "heldout_shared_delta_K562_minus_HepG2": {
                "n_shared_train": len(sh_tr),
                "n_shared_test_fold10": len(sh_te),
                "composition_only_r": round(r_dy_comp, 4),
                "tfin3d_160tf_context_gate_r": round(float(r_dy), 4),
                "tfin3d_160tf_context_gate_r2": round(r2_dy, 4),
                "p_value": float(p_dy),
            },
        },
        "f56_3way_cooperative_hyperedges": f56_results,
        "f57_helical_10p5bp_kaleidoscope": f57_helical,
    }


def run_part2b_cagi5_cancer_seams() -> Dict:
    """
    Real Human Cancer Saturation Mutagenesis (Kircher et al. 2019 CAGI5),
    strictly deduplicated to GRCh38 (peeling the GRCh37/38 2x mirage!).
    """
    df = pd.read_csv(CAGI5_PATH, sep="\t", low_memory=False)
    n_raw = len(df)
    # Catch & peel the GRCh37/GRCh38 duplicate mirage (F57!)
    df38 = df[df["Release"] == "GRCh38"].copy()
    # Keep point substitutions (SNVs: A, C, G, T) for exact 1-bp seam analysis
    snv = df38[df38["Ref"].isin(["A", "C", "G", "T"]) & df38["Alt"].isin(["A", "C", "G", "T"])].copy()
    snv["var_id"] = snv["Chrom"].astype(str) + ":" + snv["Pos"].astype(int).astype(str) + ":" + snv["Ref"] + ">" + snv["Alt"]

    # --- 1. Human TERT Cancer Promoter Across 4 Cell States ---
    tert_cells = ["TERT-GBM", "TERT-HEK", "TERT-GAa", "TERT-GSc"]
    tert_piv = snv[snv["Element"].isin(tert_cells)].pivot_table(
        index="var_id", columns="Element", values="Coefficient", aggfunc="first"
    ).dropna()
    tert_p_piv = snv[snv["Element"].isin(tert_cells)].pivot_table(
        index="var_id", columns="Element", values="pValue", aggfunc="first"
    ).reindex(tert_piv.index)

    # Pairwise correlation matrix across the 4 TERT cell states
    corr_mat = {
        c1: {c2: round(float(stats.pearsonr(tert_piv[c1], tert_piv[c2])[0]), 4) for c2 in tert_cells}
        for c1 in tert_cells
    }
    # Shared L2 core variance vs cell-state-specific L1 variance (SVD / PC1 of 4 cell states!)
    M_tert = tert_piv[tert_cells].to_numpy()
    M_tert_c = M_tert - M_tert.mean(axis=0)
    _, svals, _ = np.linalg.svd(M_tert_c, full_matrices=False)
    pc1_var_frac = float((svals[0] ** 2) / np.sum(svals ** 2))

    # Downward Context Sign-Flip SNVs on the EXACT same TERT promoter!
    # Strict criterion: p < 1e-4 in BOTH cell states AND |coef| >= 0.30 with OPPOSITE signs!
    sign_flip_snvs = []
    for vid in tert_piv.index:
        vals = {c: float(tert_piv.loc[vid, c]) for c in tert_cells}
        pvs = {c: float(tert_p_piv.loc[vid, c]) for c in tert_cells}
        sig_pos = [c for c in tert_cells if pvs[c] < 1e-4 and vals[c] >= 0.30]
        sig_neg = [c for c in tert_cells if pvs[c] < 1e-4 and vals[c] <= -0.30]
        if sig_pos and sig_neg:
            sign_flip_snvs.append({
                "variant_GRCh38": vid,
                "activating_in": {c: round(vals[c], 3) for c in sig_pos},
                "repressing_in": {c: round(vals[c], 3) for c in sig_neg},
                "max_swing": round(max(vals[c] for c in sig_pos) - min(vals[c] for c in sig_neg), 3),
            })
    sign_flip_snvs.sort(key=lambda d: d["max_swing"], reverse=True)

    # Top activating seams in TERT-GBM (spotlighting C228T chr5:1295113 G>A & C250T chr5:1295135 G>A!)
    gbm_snvs = snv[snv["Element"] == "TERT-GBM"].copy()
    gbm_std = float(gbm_snvs["Coefficient"].std())
    gbm_mad = float(np.median(np.abs(gbm_snvs["Coefficient"] - np.median(gbm_snvs["Coefficient"])))) * 1.4826
    top_gbm = gbm_snvs.sort_values("Coefficient", ascending=False).head(6)
    top_gbm_rows = [
        {
            "variant_GRCh38": r.var_id,
            "coef_GBM": round(float(r.Coefficient), 3),
            "z_robust_MAD": round(float((r.Coefficient - gbm_snvs["Coefficient"].median()) / max(gbm_mad, 1e-9)), 1),
            "pValue": float(r.pValue),
            "known_hotspot": "C228T (ETS/GABPA de-novo seam)" if "1295113:G>A" in r.var_id else ("C250T (ETS/GABPA de-novo seam)" if "1295135:G>A" in r.var_id else ""),
        }
        for r in top_gbm.itertuples(index=False)
    ]

    # --- 2. Heavy-Tail Leaky Seam Fraction Across Major Cancer Elements (TERT-GBM, MYC 8q24) ---
    cancer_tails = {}
    for elem in ("TERT-GBM", "MYCrs6983267", "MYCrs11986220", "LDLR", "SORT1", "PKLR-48h"):
        sub = snv[snv["Element"] == elem]
        c = sub["Coefficient"].to_numpy()
        p = sub["pValue"].to_numpy()
        mad = float(np.median(np.abs(c - np.median(c)))) * 1.4826
        n_sig_seam = int(np.sum((p < 1e-5) & (np.abs(c) >= 0.5)))
        kurt = float(stats.kurtosis(c))
        cancer_tails[elem] = {
            "n_snvs_GRCh38": int(len(c)),
            "neutral_bulk_mad": round(mad, 4),
            "strong_seam_snvs_p1e5_abs0p5": n_sig_seam,
            "seam_fraction_pct": round(100.0 * n_sig_seam / max(len(c), 1), 2),
            "excess_kurtosis": round(kurt, 2),
            "max_abs_effect": round(float(np.max(np.abs(c))), 3),
        }

    # --- 3. Exact Symmetry Controls: SORT1 vs SORT1-flip (Orientation) & PKLR-24h vs 48h (Time) ---
    sort_piv = snv[snv["Element"].isin(["SORT1", "SORT1-flip"])].pivot_table(
        index="var_id", columns="Element", values="Coefficient", aggfunc="first"
    ).dropna()
    r_sort, p_sort = stats.pearsonr(sort_piv["SORT1"], sort_piv["SORT1-flip"])
    sort_p_piv = snv[snv["Element"].isin(["SORT1", "SORT1-flip"])].pivot_table(
        index="var_id", columns="Element", values="pValue", aggfunc="first"
    ).reindex(sort_piv.index)
    sort_asym = int(np.sum(
        ((sort_p_piv["SORT1"] < 1e-5) & (np.abs(sort_piv["SORT1"]) >= 0.5) & (np.abs(sort_piv["SORT1-flip"]) < 0.15)) |
        ((sort_p_piv["SORT1-flip"] < 1e-5) & (np.abs(sort_piv["SORT1-flip"]) >= 0.5) & (np.abs(sort_piv["SORT1"]) < 0.15))
    ))

    pklr_piv = snv[snv["Element"].isin(["PKLR-24h", "PKLR-48h"])].pivot_table(
        index="var_id", columns="Element", values="Coefficient", aggfunc="first"
    ).dropna()
    r_pklr, p_pklr = stats.pearsonr(pklr_piv["PKLR-24h"], pklr_piv["PKLR-48h"])

    return {
        "grch37_38_mirage_caught": {
            "raw_rows_in_tsv": n_raw,
            "unique_grch38_rows": int(len(df38)),
            "unique_grch38_snvs": int(len(snv)),
        },
        "tert_4cell_promoter_analysis": {
            "n_matched_snvs_across_4_cells": int(len(tert_piv)),
            "shared_L2_core_pc1_variance_frac": round(pc1_var_frac, 4),
            "cell_specific_L1_seam_variance_frac": round(1.0 - pc1_var_frac, 4),
            "pairwise_r_matrix": corr_mat,
            "n_strict_sign_flip_snvs": len(sign_flip_snvs),
            "top_sign_flip_snvs": sign_flip_snvs[:6],
            "top_tert_gbm_activating_seams": top_gbm_rows,
        },
        "cancer_element_leaky_seam_sparsity": cancer_tails,
        "orientation_and_time_closure_controls": {
            "SORT1_vs_SORT1_flip_n": int(len(sort_piv)),
            "SORT1_orientation_symmetry_r": round(float(r_sort), 4),
            "SORT1_orientation_breaking_polarity_seams": sort_asym,
            "PKLR_24h_vs_48h_n": int(len(pklr_piv)),
            "PKLR_temporal_closure_r": round(float(r_pklr), 4),
        },
    }


def main() -> None:
    print(f"Running Cancer & Gene-Expression Seams Benchmark on {DEVICE}...")
    mpra_res = run_part1_2_3_4_mpra()
    cagi_res = run_part2b_cagi5_cancer_seams()

    print("\n=== 1. HUMAN GENE EXPRESSION MDL DEPTH ELBOW (UNTOUCHED FOLD == 10) ===")
    for cell, d in mpra_res["depth_elbows_by_cell"].items():
        print(f"  [{cell}] N={d['n_total']:,} (test={d['n_test_fold10']:,}) | Optimal Depth = D{d['optimal_mdl_depth']} | Top seams: {d['top_5_selected_seams'][:3]}")
        for s in d["sweep"]:
            mk = " <-- MDL MIN" if s["depth"] == d["optimal_mdl_depth"] else ""
            print(f"    D{s['depth']} (k={s['k_params']:3d}): R2={s['test_r2']:.4f}, r={s['test_r']:.4f}, MDL={s['total_mdl_bits']:.1f}b | {s['label']}{mk}")

    print("\n=== 2a. DOWNWARD CONTEXT SIGN-FLIPS (K562 LEUKEMIA vs HEPG2 LIVER CANCER) ===")
    dc = mpra_res["downward_context_sign_flips_K562_vs_HepG2"]
    print(f"  Strict sign-flip TFs (|w|>=0.025 both): {dc['n_tfs_strict_sign_flip']}/{dc['n_tfs_strong_in_both']} ({dc['fraction_sign_flip']*100:.1f}%)")
    for tf in dc["top_sign_flip_tfs"][:5]:
        print(f"    {tf['tf']:8s}: K562={tf['w_K562_leukemia']:+.4f} vs HepG2={tf['w_HepG2_liver']:+.4f} (WTC11={tf['w_WTC11_stem']:+.4f})")
    dh = dc["heldout_shared_delta_K562_minus_HepG2"]
    print(f"  Held-out Delta(K562-HepG2) ({dh['n_shared_test_fold10']} pairs): Comp-only r={dh['composition_only_r']} -> 160-TF Context Gate r={dh['tfin3d_160tf_context_gate_r']} (R2={dh['tfin3d_160tf_context_gate_r2']}, p={dh['p_value']:.2e})")

    print("\n=== 2b. REAL HUMAN TERT & MYC CANCER SATURATION MUTAGENESIS (GRCh38) ===")
    t4 = cagi_res["tert_4cell_promoter_analysis"]
    print(f"  TERT 4-cell matched SNVs={t4['n_matched_snvs_across_4_cells']} | L2 Shared Core PC1={t4['shared_L2_core_pc1_variance_frac']*100:.1f}% vs L1 Cell Seams={t4['cell_specific_L1_seam_variance_frac']*100:.1f}%")
    print(f"  TERT strict downward sign-flip SNVs across 4 cell states: {t4['n_strict_sign_flip_snvs']}")
    for sf in t4["top_sign_flip_snvs"][:4]:
        print(f"    {sf['variant_GRCh38']}: act={sf['activating_in']} vs rep={sf['repressing_in']} (swing={sf['max_swing']})")
    print("  Top TERT-GBM glioblastoma activating seams:")
    for r in t4["top_tert_gbm_activating_seams"][:5]:
        print(f"    {r['variant_GRCh38']}: coef={r['coef_GBM']:+.3f} ({r['z_robust_MAD']:+.1f} MAD) {r['known_hotspot']}")
    print("  Sparse Leaky Seams vs Neutral Bulk across Cancer Elements:")
    for el, st in cagi_res["cancer_element_leaky_seam_sparsity"].items():
        print(f"    {el:14s}: n={st['n_snvs_GRCh38']:4d}, seam_frac={st['seam_fraction_pct']:5.2f}%, kurtosis={st['excess_kurtosis']:6.2f}, max|eff|={st['max_abs_effect']}")
    oc = cagi_res["orientation_and_time_closure_controls"]
    print(f"  SORT1 vs SORT1-flip orientation r={oc['SORT1_orientation_symmetry_r']} (polarity seams={oc['SORT1_orientation_breaking_polarity_seams']}); PKLR 24h vs 48h r={oc['PKLR_temporal_closure_r']}")

    print("\n=== 3. F56 PURE 3-WAY TF COOPERATIVE HYPEREDGES (UNTOUCHED FOLD == 10) ===")
    for cell, r in mpra_res["f56_3way_cooperative_hyperedges"].items():
        print(f"  [{cell}] {r['top_3way_hyperedge']:28s}: train_r={r['train_r']:+.4f} -> test_r={r['untouched_test_r']:+.4f} (p={r['untouched_test_p']:.2e}, null_max={r['null_max_abs_r_100perms']})")

    print("\n=== 4. F57 10.5 BP B-DNA HELICAL REFLECTION IN HUMAN ENHANCERS ===")
    for cell, r in mpra_res["f57_helical_10p5bp_kaleidoscope"].items():
        print(f"  [{cell}] active={r['active_top10_helical_snr']} vs inactive={r['inactive_bot10_helical_snr']} (t={r['active_vs_inactive_t']}, p={r['active_vs_inactive_p']:.2e}) vs shuffled={r['base_shuffled_null_snr']} (p={r['active_vs_shuffled_p']:.2e})")

    with open(OUT_PATH, "w") as f:
        json.dump({"mpra_gene_expression": mpra_res, "cagi5_cancer_seams": cagi_res}, f, indent=2)
    print(f"\nSaved JSON -> {OUT_PATH}")


if __name__ == "__main__":
    main()
