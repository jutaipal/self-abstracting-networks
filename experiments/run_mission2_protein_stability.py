"""Mission 2 — Zero-Shot Protein Folding Stability Adversarial Self-Abstractor Benchmark.

Evaluates whether Adversarial Self-Abstraction (ASA: `r_BB` residual critic + permutation-equivariant
cluster-grouped `SANSession` + `BiophysicalStabilityAdviser`/`AlgorithmicAdviser`/`CPSATCombinatorialAdviser`
gated by independent Law-2 Telescoping Kraft MDL) improves zero-shot prediction of individual
amino-acid substitution effects (ΔΔG, kcal/mol) on previously unseen proteins.

Datasets (all real published experimental benchmarks, strictly leakage-audited):
  1. MegaScale (Tsuboyama et al., Nature 2023): 298 proteins, 271,231 mutants, 298/298 AlphaFold PDBs.
     - Untouched test set: exact 28 proteins (28,172 point mutants, 17 WT_clusters) from Rocklin-lab
       `fig3__megascale_point_mutants_predictions.csv` (matching `ddG_ML` to 2.4e-7), enabling direct
       head-to-head comparison against published `ThermoMPNN`, `ESM3dG`, `SaProtdG`, `ProteinDPO`.
     - Strict exclusion filter: EVERY train/val protein sharing a `WT_cluster` OR having >30% global
       sequence identity (`Bio.Align.PairwiseAligner`) to ANY test protein is excluded!
  2. MGnify Stability (Cho, Tsuboyama, Rocklin, Ovchinnikov et al., Zenodo 19411306): 455,589 domains
     (451,221 train / 817 val / 3,282 test) — contrasts absolute ΔG prediction vs finite-diff ΔΔG.
  3. Domainome 1.0 (Beltran et al., Nature 2025, Zenodo 14356805): Auxiliary cellular abundance (aPCA)
     endpoint across high-quality human domains & diverse Pfam families (zero Domainome training labels).

Outputs:
  - `results/mission2_protein_stability_results.json`
  - `results/mission2_test_predictions.parquet` (per-mutant predictions for figure generation)
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial_self_abstractor.protein_dms.encoding import AA_ALPHABET, AA_TO_IDX, N_AA
from adversarial_self_abstractor.protein_dms.zero_shot_stability_asa import (
    BLOSUM62,
    BiophysicalStabilityAdviser,
    FEATURE_NAMES_3D,
    HeteroscedasticStabilityNet,
    MGnifyAbsoluteStabilityCNN,
    SEQ_ONLY_FEATURE_INDICES,
    _AA_MAT_RAW,
    _AA_MAT_Z,
    encode_variable_seqs,
    evaluate_per_protein_stability,
    extract_pdb_structure_features,
    featurize_megascale_rows,
    predict_heteroscedastic_ensemble,
    train_heteroscedastic_net,
)
from san.advisers import (
    AdviserBudget,
    AlgorithmicAdviser,
    CPSATCombinatorialAdviser,
    CompositeAdviser,
)
from san.session import SANSession, SessionBudget
from san.session.engine import eval_feature_spec, make_feature_spec

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rms_scale_fit(X: np.ndarray) -> np.ndarray:
    """Zero-preserving positive RMS scaling (preserves exact physical 0.0 for signed deltas & burial!)."""
    rms = np.sqrt(np.mean(X ** 2, axis=0))
    return np.where(rms > 1e-6, rms, 1.0)


def fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    A = np.concatenate([X, np.ones((n, 1), dtype=np.float64)], axis=1)
    reg = alpha * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    coef = np.linalg.solve(A.T @ A + reg, A.T @ y)
    return coef[:-1], float(coef[-1])


def fit_heteroscedastic_calibrator(
    X_raw_tr: np.ndarray,
    resid_tr: np.ndarray,
    X_raw_va: np.ndarray,
    resid_va: np.ndarray,
    feat_indices: Sequence[int],
) -> Tuple[np.ndarray, float, float]:
    """Fit a compact, physically interpretable 4-feature log-variance calibrator on frozen residuals.

    Uses `[1, cn_8A, abs_d_volume, plddt]` (all physical uncertainty drivers!) on train residuals,
    then tunes a single scalar temperature factor on validation so 90% coverage is well calibrated.
    """
    Z_tr = X_raw_tr[:, feat_indices]
    Z_va = X_raw_va[:, feat_indices]
    # Normalize strictly on train
    mu = Z_tr.mean(axis=0)
    sd = np.maximum(Z_tr.std(axis=0), 1e-6)
    Zn_tr = (Z_tr - mu) / sd
    Zn_va = (Z_va - mu) / sd

    # Target: log(r^2 + eps) corrected by digamma bias (~ +1.27 for log chi^2_1)
    y_lv = np.log(np.maximum(resid_tr ** 2, 1e-4))
    w, b = fit_ridge_closed_form(Zn_tr, y_lv, alpha=10.0)
    raw_std_va = np.sqrt(np.exp(np.clip(Zn_va @ w + b, -4.0, 2.5)))
    # Calibrate single global scale factor on validation so empirical Gaussian NLL is minimized!
    scale = float(math.sqrt(float(np.mean((resid_va / np.maximum(raw_std_va, 1e-3)) ** 2))))
    return np.concatenate([w, [b], mu, sd]), scale, float(len(feat_indices) + 2)


def predict_heteroscedastic_calibrator(
    X_raw: np.ndarray,
    feat_indices: Sequence[int],
    params: np.ndarray,
    scale: float,
) -> np.ndarray:
    k = len(feat_indices)
    w = params[:k]
    b = params[k]
    mu = params[k + 1 : 2 * k + 1]
    sd = params[2 * k + 1 : 3 * k + 1]
    Zn = (X_raw[:, feat_indices] - mu) / sd
    return scale * np.sqrt(np.exp(np.clip(Zn @ w + b, -4.0, 2.5)))


def build_san_feature_matrix(sess: SANSession, X: np.ndarray) -> np.ndarray:
    """Evaluate all SAN-discovered active features into a dense matrix for neural residual guidance."""
    cols = []
    for sp in sess.active_features:
        sc = sess._compute_train_scale(sp)
        cols.append(eval_feature_spec(sp, X, train_stats={"scale": sc})[:, None])
    return np.concatenate(cols, axis=1) if cols else np.zeros((len(X), 0), dtype=np.float64)


def format_san_rules(sess: SANSession, feature_names: Sequence[str]) -> List[Dict[str, Any]]:
    """Produce human-readable biophysical law table from `SANSession`."""
    rules_out = []
    for idx, sp in enumerate(sess.active_features):
        w = float(sess.weights_[idx])
        nms = [feature_names[i] if i < len(feature_names) else f"x{i}" for i in sp.indices]
        if sp.kind == "linear":
            expr = nms[0]
        elif sp.kind == "pair_prod":
            expr = f"{nms[0]} * {nms[1]}"
        elif sp.kind == "pos_part_prod":
            expr = f"max(0, +{nms[0]}) * {nms[1]}"
        elif sp.kind == "neg_part_prod":
            expr = f"max(0, -{nms[0]}) * {nms[1]}"
        elif sp.kind == "corr_diff":
            expr = f"0.5*({nms[0]} - {nms[1]})"
        else:
            expr = f"{sp.kind}({', '.join(nms)})"
        rules_out.append({
            "feature_id": sp.feature_id,
            "kind": sp.kind,
            "indices": list(sp.indices),
            "expression": expr,
            "weight_kcal": round(w, 4),
            "abs_weight": round(abs(w), 4),
            "origin": sp.origin,
            "struct_bits": sp.struct_bits,
        })
    rules_out.sort(key=lambda d: d["abs_weight"], reverse=True)
    return rules_out


# ---------------------------------------------------------------------------
# Experiment B Helper: MGnify Stability (Absolute ΔG on 451k Domains!)
# ---------------------------------------------------------------------------
def run_mgnify_absolute_stability(device: torch.device) -> Tuple[Dict[str, Any], MGnifyAbsoluteStabilityCNN]:
    print("\n" + "=" * 76)
    print("EXPERIMENT B — MGnify Stability Absolute ΔG (455,589 Domains)")
    print("=" * 76)
    t0_all = time.perf_counter()
    mg = pd.read_csv(DATA_DIR / "mgnify_dmsv4_splits.csv")
    mg_fig = pd.read_csv(DATA_DIR / "published_preds/figures/fig1_2__mgnify_stability_predictions.csv")

    tr_df = mg[mg["split"] == "train"].reset_index(drop=True)
    va_df = mg[mg["split"] == "validation"].reset_index(drop=True)
    te_df = mg_fig.copy()

    # 1. Sequence-composition biophysical features (25 dims: 20 AA fracs + length + mean hydro/vol/charge/aro)
    def seq_comp_features(seqs: Sequence[str]) -> np.ndarray:
        n = len(seqs)
        X = np.zeros((n, 25), dtype=np.float64)
        for i, s in enumerate(seqs):
            L = max(len(s), 1)
            cnt = np.zeros(20, dtype=np.float64)
            for ch in s:
                idx = AA_TO_IDX.get(ch)
                if idx is not None:
                    cnt[idx] += 1.0
            frac = cnt / L
            X[i, :20] = frac
            X[i, 20] = L / 70.0
            X[i, 21] = float(frac @ _AA_MAT_Z[:, 0])      # mean hydropathy
            X[i, 22] = float(frac @ _AA_MAT_Z[:, 1])      # mean volume
            X[i, 23] = float(abs(frac @ _AA_MAT_RAW[:, 2]))  # |net charge per res|
            X[i, 24] = float(frac @ _AA_MAT_RAW[:, 4])    # aromatic fraction
        return X

    comp_names = [f"frac_{a}" for a in AA_ALPHABET] + [
        "len_norm", "mean_hydro", "mean_vol", "abs_net_charge", "frac_aromatic"
    ]
    print("  Featurizing MGnify sequence composition...")
    # Fit composition linear & SAN on 60k deterministic subsample of train (fast & low-variance)
    rng = np.random.default_rng(2026)
    sub_idx = rng.choice(len(tr_df), size=60_000, replace=False)
    X_comp_tr = seq_comp_features(tr_df["aa_seq"].iloc[sub_idx].tolist())
    y_comp_tr = tr_df["deltaG"].iloc[sub_idx].to_numpy(dtype=np.float64)
    # Clip extreme experimental outliers strictly in training target [-8, 12]
    y_comp_tr_c = np.clip(y_comp_tr, -8.0, 12.0)

    X_comp_va = seq_comp_features(va_df["aa_seq"].tolist())
    y_comp_va = va_df["deltaG"].to_numpy(dtype=np.float64)
    X_comp_te = seq_comp_features(te_df["seq"].tolist())
    y_comp_te = te_df["experiment"].to_numpy(dtype=np.float64)

    sc_c = rms_scale_fit(X_comp_tr)
    Xc_tr_s, Xc_va_s, Xc_te_s = X_comp_tr / sc_c, X_comp_va / sc_c, X_comp_te / sc_c

    t_lin = time.perf_counter()
    w_c, b_c = fit_ridge_closed_form(Xc_tr_s, y_comp_tr_c, alpha=5.0)
    pred_lin_te = Xc_te_s @ w_c + b_c
    dt_lin = time.perf_counter() - t_lin

    # Explicit SANSession on MGnify sequence-composition laws starting from additive linear base!
    t_san = time.perf_counter()
    init_mg = [make_feature_spec("linear", [j], origin="base_linear") for j in range(Xc_tr_s.shape[1])]
    san_mg = SANSession(
        Xc_tr_s, y_comp_tr_c, Xc_va_s, y_comp_va,
        adviser=CompositeAdviser([AlgorithmicAdviser(), CPSATCombinatorialAdviser(max_select=2)]),
        feature_names=comp_names,
        initial_features=init_mg,
        strategy={"interaction_order": 2, "enable_hinge_pairs": False, "pair_corr_floor": 0.05, "ridge_alpha": 5.0, "max_candidates": 20, "max_accept_per_round": 1, "max_stall_rounds": 3},
        budget=SessionBudget(max_rounds=12, max_total_candidates=300, adviser_budget=AdviserBudget(max_calls=30, max_cost_usd=0.0)),
        seed=2026,
    )
    san_mg.run()
    pred_san_te = san_mg.predict(Xc_te_s).mean
    dt_san = time.perf_counter() - t_san

    # 2. Train MGnifyAbsoluteStabilityCNN on ALL 451,221 training domains on GPU!
    print(f"  Encoding & training MGnifyAbsoluteStabilityCNN on {len(tr_df):,} train domains ({device})...")
    t_cnn = time.perf_counter()
    arr_tr, len_tr = encode_variable_seqs(tr_df["aa_seq"].tolist(), max_len=100)
    y_tr_all = np.clip(tr_df["deltaG"].to_numpy(dtype=np.float32), -8.0, 12.0)
    arr_va, len_va = encode_variable_seqs(va_df["aa_seq"].tolist(), max_len=100)
    y_va_all = va_df["deltaG"].to_numpy(dtype=np.float32)
    arr_te, len_te = encode_variable_seqs(te_df["seq"].tolist(), max_len=100)

    torch.manual_seed(2026)
    cnn = MGnifyAbsoluteStabilityCNN(hidden=96).to(device)
    opt = torch.optim.AdamW(cnn.parameters(), lr=2.5e-3, weight_decay=5e-4)
    epochs = 12
    batch_size = 1024
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t = torch.from_numpy(arr_tr)
    L_tr_t = torch.from_numpy(len_tr)
    y_tr_t = torch.from_numpy(y_tr_all)
    X_va_t = torch.from_numpy(arr_va).to(device)
    L_va_t = torch.from_numpy(len_va).to(device)
    y_va_t = torch.from_numpy(y_va_all).to(device)

    best_va_mae = float("inf")
    best_sd = None
    n_tr = len(X_tr_t)
    for ep in range(epochs):
        cnn.train()
        perm = torch.randperm(n_tr)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            xb = X_tr_t[idx].to(device, non_blocking=True)
            lb = L_tr_t[idx].to(device, non_blocking=True)
            yb = y_tr_t[idx].to(device, non_blocking=True)
            pred = cnn(xb, lb)
            loss = F.huber_loss(pred, yb, delta=1.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cnn.parameters(), 2.0)
            opt.step()
        sched.step()
        cnn.eval()
        with torch.no_grad():
            pv = cnn(X_va_t, L_va_t)
            vmae = float(torch.mean(torch.abs(pv - y_va_t)).item())
        if vmae < best_va_mae:
            best_va_mae = vmae
            best_sd = {k: v.detach().cpu().clone() for k, v in cnn.state_dict().items()}
    if best_sd is not None:
        cnn.load_state_dict(best_sd)
    cnn.eval()
    dt_cnn = time.perf_counter() - t_cnn

    with torch.no_grad():
        preds_te = []
        for st in range(0, len(arr_te), 2048):
            xb = torch.from_numpy(arr_te[st : st + 2048]).to(device)
            lb = torch.from_numpy(len_te[st : st + 2048]).to(device)
            preds_te.append(cnn(xb, lb).cpu().numpy())
        pred_cnn_te = np.concatenate(preds_te).astype(np.float64)

    def _abs_metrics(y_t: np.ndarray, y_p: np.ndarray, wall_s: Optional[float] = None, n_params: Optional[int] = None) -> Dict[str, Any]:
        ok = np.isfinite(y_t) & np.isfinite(y_p)
        yt, yp = y_t[ok], y_p[ok]
        err = np.abs(yt - yp)
        return {
            "n": int(len(yt)),
            "mae_kcal": round(float(np.mean(err)), 4),
            "rmse_kcal": round(float(math.sqrt(float(np.mean((yt - yp) ** 2)))), 4),
            "pearson_r": round(float(pearsonr(yt, yp)[0]), 4),
            "spearman_rho": round(float(spearmanr(yt, yp)[0]), 4),
            "cat_rate_2kcal": round(float(np.mean(err > 2.0)), 4),
            "q99_err_kcal": round(float(np.quantile(err, 0.99)), 4),
            "wall_seconds": None if wall_s is None else round(wall_s, 2),
            "n_params": n_params,
        }

    models_mg: Dict[str, Any] = {
        "SeqComp_Linear_AbsDG": _abs_metrics(y_comp_te, pred_lin_te, dt_lin, 26),
        "SAN_AbsDG_ASA": _abs_metrics(y_comp_te, pred_san_te, dt_san, len(san_mg.active_features) + 1),
        "MGnify_AbsDG_CNN": _abs_metrics(y_comp_te, pred_cnn_te, dt_cnn, sum(p.numel() for p in cnn.parameters())),
    }
    for pub_col, label in [
        ("predicted_IFUM", "Published_IFUM"),
        ("predicted_BioEMU", "Published_BioEMU"),
        ("predicted_Single_ESM3dG", "Published_Single_ESM3dG"),
        ("predicted_ESM3dG", "Published_ESM3dG"),
        ("predicted_SaProtdG", "Published_SaProtdG"),
    ]:
        models_mg[label] = _abs_metrics(y_comp_te, te_df[pub_col].to_numpy(dtype=np.float64))

    for k, v in models_mg.items():
        print(f"    {k:26s}: MAE={v['mae_kcal']:.3f} kcal/mol | r={v['pearson_r']:.3f} | rho={v['spearman_rho']:.3f} | cat>2={100*v['cat_rate_2kcal']:.1f}%")

    out_mg = {
        "n_train_domains": int(len(tr_df)),
        "n_val_domains": int(len(va_df)),
        "n_test_domains": int(len(te_df)),
        "best_val_mae_cnn": round(best_va_mae, 4),
        "san_absdg_rules": format_san_rules(san_mg, comp_names)[:15],
        "models": models_mg,
        "total_wall_seconds": round(time.perf_counter() - t0_all, 2),
    }
    return out_mg, cnn


@torch.no_grad()
def predict_mgnify_deltaG(cnn: MGnifyAbsoluteStabilityCNN, seqs: Sequence[str], device: torch.device) -> np.ndarray:
    arr, lens = encode_variable_seqs(seqs, max_len=100)
    out = []
    cnn.eval()
    for st in range(0, len(arr), 2048):
        xb = torch.from_numpy(arr[st : st + 2048]).to(device)
        lb = torch.from_numpy(lens[st : st + 2048]).to(device)
        out.append(cnn(xb, lb).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# ---------------------------------------------------------------------------
# Experiment A: Strict Leakage-Resistant MegaScale Zero-Shot ΔΔG Benchmark
# ---------------------------------------------------------------------------
def run_megascale_zero_shot(
    mg_cnn: MGnifyAbsoluteStabilityCNN,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    print("\n" + "=" * 76)
    print("EXPERIMENT A — MegaScale Zero-Shot ΔΔG Benchmark (Strict Zero-Leakage)")
    print("=" * 76)
    t0_all = time.perf_counter()

    dfs = [pd.read_parquet(DATA_DIR / f"megascale_{s}0.parquet") for s in ["train", "val", "test"]]
    ms = pd.concat(dfs, ignore_index=True)
    fig3 = pd.read_csv(DATA_DIR / "published_preds/figures/fig3__megascale_point_mutants_predictions.csv")

    # 1. Extract 3D AlphaFold PDB structural features for all 298 MegaScale proteins!
    t_pdb = time.perf_counter()
    pdb_dir = DATA_DIR / "megascale_pdbs/AlphaFold_model_PDBs"
    pdb_files = {os.path.basename(p): p for p in glob.glob(str(pdb_dir / "*.pdb"))}
    pdb_cache: Dict[str, Dict[str, Any]] = {}
    wt_cluster_map: Dict[str, str] = {}
    for wtn, g in ms.groupby("WT_name"):
        p = pdb_files.get(wtn) or pdb_files.get(wtn.replace("|", ":")) or pdb_files.get(wtn.replace(":", "|"))
        if p is not None:
            pdb_cache[wtn] = extract_pdb_structure_features(p)
            wt_cluster_map[wtn] = str(g["WT_cluster"].iloc[0])
    dt_pdb = time.perf_counter() - t_pdb
    print(f"  Parsed {len(pdb_cache)} AlphaFold PDBs in {dt_pdb:.2f}s.")

    # Map wt_seq -> (WT_name, WT_cluster)
    seq_to_wt = {st["seq"]: (wtn, wt_cluster_map[wtn]) for wtn, st in pdb_cache.items()}
    fig3["WT_name"] = fig3["wt_seq"].map(lambda s: seq_to_wt[s][0])
    fig3["WT_cluster"] = fig3["wt_seq"].map(lambda s: seq_to_wt[s][1])
    ms["wt_seq"] = ms["WT_name"].map(lambda w: pdb_cache[w]["seq"])

    # Exact test dataframe: fig3 merged with MegaScale mut_type + ddG_ML
    test_df = fig3.merge(
        ms[["WT_name", "WT_cluster", "wt_seq", "aa_seq", "mut_type", "ddG_ML", "dG_ML"]],
        on=["WT_name", "WT_cluster", "wt_seq", "aa_seq"],
        how="inner",
    ).drop_duplicates(subset=["WT_name", "mut_type"]).reset_index(drop=True)

    test_wts = set(test_df["WT_name"].unique())
    test_clusters = set(test_df["WT_cluster"].unique())
    test_seqs = [pdb_cache[w]["seq"] for w in sorted(test_wts)]

    # 2. Strict zero-leakage filter: exclude test clusters AND ANY cluster with >30% global seq-id to test!
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5

    seq_leaked_clusters = set()
    max_id_kept = 0.0
    for wtn, st in pdb_cache.items():
        cl = wt_cluster_map[wtn]
        if cl in test_clusters:
            continue
        s1 = st["seq"]
        best = max(aligner.score(s1, s2) / max(len(s1), len(s2)) for s2 in test_seqs)
        if best > 0.30:
            seq_leaked_clusters.add(cl)

    excluded_clusters = test_clusters | seq_leaked_clusters
    clean_pool_wts = sorted([w for w in pdb_cache if wt_cluster_map[w] not in excluded_clusters])
    # Audit verified max global seq-id of clean_pool_wts vs test_seqs!
    for wtn in clean_pool_wts:
        s1 = pdb_cache[wtn]["seq"]
        best = max(aligner.score(s1, s2) / max(len(s1), len(s2)) for s2 in test_seqs)
        if best > max_id_kept:
            max_id_kept = best

    clean_clusters = sorted(set(wt_cluster_map[w] for w in clean_pool_wts))
    rng_sp = np.random.default_rng(2026)
    perm_cl = rng_sp.permutation(clean_clusters)
    n_val_cl = max(12, int(round(0.25 * len(clean_clusters))))
    val_clusters = set(perm_cl[:n_val_cl].tolist())
    train_clusters = set(perm_cl[n_val_cl:].tolist())

    pool_df = ms[ms["WT_name"].isin(clean_pool_wts)].copy().reset_index(drop=True)
    train_df = pool_df[pool_df["WT_cluster"].isin(train_clusters)].reset_index(drop=True)
    val_df = pool_df[pool_df["WT_cluster"].isin(val_clusters)].reset_index(drop=True)

    print(
        f"  Leakage-audited split: Train={train_df['WT_name'].nunique()} prots ({len(train_clusters)} clusters), "
        f"Val={val_df['WT_name'].nunique()} prots ({len(val_clusters)} clusters), "
        f"Test={test_df['WT_name'].nunique()} prots ({len(test_clusters)} clusters) | "
        f"Excluded >30% seq-id clusters={sorted(seq_leaked_clusters)} | Verified max seq-id={100*max_id_kept:.1f}%"
    )

    # 3. Featurize train / val / test strictly cleanly
    X_tr_raw, X_tr_aa, ok_tr = featurize_megascale_rows(train_df["WT_name"].tolist(), train_df["mut_type"].tolist(), pdb_cache)
    X_va_raw, X_va_aa, ok_va = featurize_megascale_rows(val_df["WT_name"].tolist(), val_df["mut_type"].tolist(), pdb_cache)
    X_te_raw, X_te_aa, ok_te = featurize_megascale_rows(test_df["WT_name"].tolist(), test_df["mut_type"].tolist(), pdb_cache)

    train_df = train_df[ok_tr].reset_index(drop=True)
    val_df = val_df[ok_va].reset_index(drop=True)
    test_df = test_df[ok_te].reset_index(drop=True)
    X_tr_raw, X_tr_aa = X_tr_raw[ok_tr], X_tr_aa[ok_tr]
    X_va_raw, X_va_aa = X_va_raw[ok_va], X_va_aa[ok_va]
    X_te_raw, X_te_aa = X_te_raw[ok_te], X_te_aa[ok_te]

    y_tr = train_df["ddG_ML"].to_numpy(dtype=np.float64)
    y_va = val_df["ddG_ML"].to_numpy(dtype=np.float64)
    y_te = test_df["ddG_ML"].to_numpy(dtype=np.float64)
    wt_te = test_df["WT_name"].tolist()
    cn8_te = X_te_raw[:, FEATURE_NAMES_3D.index("cn_8A")]
    val_cluster_arr = val_df["WT_cluster"].to_numpy()

    # Zero-preserving positive RMS scaling (fit strictly on train!)
    rms_sc = rms_scale_fit(X_tr_raw)
    X_tr = X_tr_raw / rms_sc
    X_va = X_va_raw / rms_sc
    X_te = X_te_raw / rms_sc

    print(f"  Valid single substitutions: train={len(y_tr):,}, val={len(y_va):,}, test={len(y_te):,}")

    # Helper to compute MGnify finite-diff ΔΔG = ΔG_hat(mut) - ΔG_hat(WT)
    print("  Computing MGnify absolute-ΔG finite-difference predictions across train/val/test...")
    t_mg_fd = time.perf_counter()
    wt_dg_cache = {}
    all_unique_wts = sorted(set(train_df["WT_name"]).union(val_df["WT_name"]).union(test_df["WT_name"]))
    wt_dg_vals = predict_mgnify_deltaG(mg_cnn, [pdb_cache[w]["seq"] for w in all_unique_wts], device)
    for w, v in zip(all_unique_wts, wt_dg_vals):
        wt_dg_cache[w] = float(v)

    def _mgnify_fd_features(df_part: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        dg_mut = predict_mgnify_deltaG(mg_cnn, df_part["aa_seq"].tolist(), device)
        dg_wt = np.array([wt_dg_cache[w] for w in df_part["WT_name"]], dtype=np.float64)
        return dg_mut - dg_wt, dg_wt

    mg_fd_tr, mg_wt_tr = _mgnify_fd_features(train_df)
    mg_fd_va, mg_wt_va = _mgnify_fd_features(val_df)
    mg_fd_te, mg_wt_te = _mgnify_fd_features(test_df)
    dt_mg_fd = time.perf_counter() - t_mg_fd

    results_models: Dict[str, Any] = {}
    pred_table = pd.DataFrame({
        "WT_name": wt_te,
        "WT_cluster": test_df["WT_cluster"].tolist(),
        "mut_type": test_df["mut_type"].tolist(),
        "y_true": y_te,
        "cn_8A": cn8_te,
        "d_volume": X_te_raw[:, FEATURE_NAMES_3D.index("d_volume")],
        "d_hydropathy": X_te_raw[:, FEATURE_NAMES_3D.index("d_hydropathy")],
        "plddt": X_te_raw[:, FEATURE_NAMES_3D.index("plddt")],
    })

    def _record_model(
        name: str,
        y_pred: np.ndarray,
        *,
        y_std: Optional[np.ndarray] = None,
        train_s: Optional[float] = None,
        infer_s: Optional[float] = None,
        n_params: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ev = evaluate_per_protein_stability(wt_te, y_te, y_pred, y_std=y_std, cn_8A=cn8_te)
        ev["train_seconds"] = None if train_s is None else round(train_s, 2)
        ev["infer_seconds"] = None if infer_s is None else round(infer_s, 3)
        ev["n_params"] = n_params
        if extra:
            ev.update(extra)
        results_models[name] = ev
        pred_table[f"pred_{name}"] = y_pred
        if y_std is not None:
            pred_table[f"std_{name}"] = y_std
        print(
            f"    {name:26s} | protMAE={ev['per_protein_mae_mean']:.3f} | protRho={ev['per_protein_rho_mean']:.3f} "
            f"| allMAE={ev['overall_mae']:.3f} | allR={ev['overall_r']:.3f} | cat>2={100*ev['cat_rate_2kcal']:.1f}% "
            f"| cov90={100*ev['cov90']:.1f}% | NLL={ev['nll_bits']:.2f}b"
        )
        return ev

    # --- Model 1: Baseline_Mean ---
    t0 = time.perf_counter()
    mu_mean = float(np.mean(y_tr))
    sd_mean = float(np.std(y_tr))
    _record_model(
        "Baseline_Mean",
        np.full_like(y_te, mu_mean),
        y_std=np.full_like(y_te, sd_mean),
        train_s=time.perf_counter() - t0,
        infer_s=0.001,
        n_params=2,
    )

    # --- Model 2: H0_SeqOnly_Linear (no 3D structure!) ---
    t0 = time.perf_counter()
    seq_idx = SEQ_ONLY_FEATURE_INDICES
    w_s, b_s = fit_ridge_closed_form(X_tr[:, seq_idx], y_tr, alpha=5.0)
    dt_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_s_te = X_te[:, seq_idx] @ w_s + b_s
    dt_inf = time.perf_counter() - t1
    _record_model("H0_SeqOnly_Linear", p_s_te, train_s=dt_tr, infer_s=dt_inf, n_params=len(seq_idx) + 1)

    # --- Model 3: MGnify_AbsDG_FiniteDiff (pure zero-shot ΔG(mut) - ΔG(WT)) ---
    _record_model(
        "MGnify_AbsDG_FiniteDiff",
        mg_fd_te,
        train_s=None,
        infer_s=dt_mg_fd * (len(y_te) / (len(y_tr) + len(y_va) + len(y_te))),
        n_params=sum(p.numel() for p in mg_cnn.parameters()),
    )

    # --- Model 4: H1_Linear_3D (28 1st-order 3D+biophysical descriptors) ---
    t0 = time.perf_counter()
    w_l3, b_l3 = fit_ridge_closed_form(X_tr, y_tr, alpha=5.0)
    dt_tr = time.perf_counter() - t0
    p_l3_tr = X_tr @ w_l3 + b_l3
    p_l3_va = X_va @ w_l3 + b_l3
    t1 = time.perf_counter()
    p_l3_te = X_te @ w_l3 + b_l3
    dt_inf = time.perf_counter() - t1
    cal_idx = [FEATURE_NAMES_3D.index(k) for k in ("cn_8A", "abs_d_volume", "plddt")]
    cal_p_l3, cal_sc_l3, _ = fit_heteroscedastic_calibrator(X_tr_raw, y_tr - p_l3_tr, X_va_raw, y_va - p_l3_va, cal_idx)
    std_l3_te = predict_heteroscedastic_calibrator(X_te_raw, cal_idx, cal_p_l3, cal_sc_l3)
    _record_model("H1_Linear_3D", p_l3_te, y_std=std_l3_te, train_s=dt_tr, infer_s=dt_inf, n_params=len(FEATURE_NAMES_3D) + 1)

    # --- Adversarial Critic r_BB BEFORE Self-Abstraction (hunts nonlinear residuals of H1_Linear_3D!) ---
    print("  Running Adversarial Residual Critic r_BB BEFORE self-abstraction...")
    r_lin_tr = y_tr - p_l3_tr
    r_lin_va = y_va - p_l3_va
    r_lin_te = y_te - p_l3_te
    X_nn_tr = np.concatenate([X_tr, X_tr_aa], axis=1)
    X_nn_va = np.concatenate([X_va, X_va_aa], axis=1)
    X_nn_te = np.concatenate([X_te, X_te_aa], axis=1)

    rbb_before_nets = [
        train_heteroscedastic_net(X_nn_tr, r_lin_tr, X_nn_va, r_lin_va, hidden=128, epochs=22, seed=100 + s, device=device)[0]
        for s in range(3)
    ]
    rbb_before_tr, _ = predict_heteroscedastic_ensemble(rbb_before_nets, X_nn_tr, device=device)
    rbb_before_te, _ = predict_heteroscedastic_ensemble(rbb_before_nets, X_nn_te, device=device)
    rbb_before_r2 = float(1.0 - np.mean((r_lin_te - rbb_before_te) ** 2) / max(np.var(r_lin_te), 1e-8))
    rbb_before_var_explained = float(np.var(r_lin_te) - np.mean((r_lin_te - rbb_before_te) ** 2))
    print(f"    [r_BB BEFORE ASA] Test residual var={np.var(r_lin_te):.4f} | r_BB extractable R^2={100*rbb_before_r2:.2f}% (var={rbb_before_var_explained:.4f})")

    init_h1 = [make_feature_spec("linear", [j], origin="base_h1") for j in range(X_tr.shape[1])]

    # --- Model 5: SAN_Autonomous_ASA (Pure autonomous SANSession starting from H1, zero domain adviser!) ---
    print("  Running SAN_Autonomous_ASA (strictly cluster-disjoint val_groups, zero domain adviser)...")
    t0 = time.perf_counter()
    san_auto = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=None,
        val_groups=val_cluster_arr,
        feature_names=FEATURE_NAMES_3D,
        initial_features=init_h1,
        strategy={
            "interaction_order": 2,
            "enable_hinge_pairs": True,
            "pair_corr_floor": 0.03,
            "ridge_alpha": 5.0,
            "max_candidates": 24,
            "max_accept_per_round": 1,
            "max_stall_rounds": 3,
        },
        budget=SessionBudget(max_rounds=18, max_total_candidates=600, adviser_budget=AdviserBudget(max_calls=0, max_cost_usd=0.0)),
        seed=2026,
    )
    san_auto.run()
    dt_auto = time.perf_counter() - t0
    p_auto_tr = san_auto.predict(X_tr).mean
    p_auto_va = san_auto.predict(X_va).mean
    t1 = time.perf_counter()
    p_auto_te = san_auto.predict(X_te).mean
    dt_inf = time.perf_counter() - t1
    cal_p_a, cal_sc_a, _ = fit_heteroscedastic_calibrator(X_tr_raw, y_tr - p_auto_tr, X_va_raw, y_va - p_auto_va, cal_idx)
    std_auto_te = predict_heteroscedastic_calibrator(X_te_raw, cal_idx, cal_p_a, cal_sc_a)
    _record_model(
        "SAN_Autonomous_ASA",
        p_auto_te,
        y_std=std_auto_te,
        train_s=dt_auto,
        infer_s=dt_inf,
        n_params=len(san_auto.active_features) + 1 + 5,
        extra={
            "n_active_rules": len(san_auto.active_features),
            "n_nonlinear_rules": sum(1 for sp in san_auto.active_features if sp.kind != "linear"),
            "rounds_run": san_auto.round_idx,
            "cumulative_candidates_tested": san_auto.cumulative_candidates_tested,
        },
    )

    # --- Model 6: SAN_PureBiophys_ASA (Actual Protein ASA Loop: r_BB-guided Biophysical + Algorithmic + CP-SAT Advisers!) ---
    print("  Running SAN_PureBiophys_ASA (r_BB-guided cluster-grouped SANSession + Biophysical/Algorithmic/CP-SAT Advisers)...")
    t0 = time.perf_counter()
    comp_adv = CompositeAdviser([
        BiophysicalStabilityAdviser(FEATURE_NAMES_3D, X_train=X_tr, rbb_train_pred=rbb_before_tr),
        AlgorithmicAdviser(max_proposals=4),
        CPSATCombinatorialAdviser(max_select=3, max_total_bits=28.0, disjoint_indices=False),
    ])
    san_bio = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=comp_adv,
        val_groups=val_cluster_arr,
        feature_names=FEATURE_NAMES_3D,
        initial_features=init_h1,
        strategy={
            "interaction_order": 2,
            "enable_hinge_pairs": True,
            "pair_corr_floor": 0.03,
            "ridge_alpha": 5.0,
            "max_candidates": 26,
            "max_accept_per_round": 1,
            "max_stall_rounds": 4,
        },
        budget=SessionBudget(max_rounds=22, max_total_candidates=800, adviser_budget=AdviserBudget(max_calls=90, max_cost_usd=0.0)),
        seed=2026,
    )
    san_bio.run()
    dt_bio = time.perf_counter() - t0
    p_bio_tr = san_bio.predict(X_tr).mean
    p_bio_va = san_bio.predict(X_va).mean
    t1 = time.perf_counter()
    p_bio_te = san_bio.predict(X_te).mean
    dt_inf = time.perf_counter() - t1
    cal_p_b, cal_sc_b, _ = fit_heteroscedastic_calibrator(X_tr_raw, y_tr - p_bio_tr, X_va_raw, y_va - p_bio_va, cal_idx)
    std_bio_te = predict_heteroscedastic_calibrator(X_te_raw, cal_idx, cal_p_b, cal_sc_b)

    val_sc_clusters = sorted(set(val_cluster_arr[san_bio._val_screen_idx].tolist()))
    val_cf_clusters = sorted(set(val_cluster_arr[san_bio._val_confirm_idx].tolist()))
    assert set(val_sc_clusters).isdisjoint(set(val_cf_clusters)), "val_screen and val_confirm clusters must be disjoint!"

    bio_rules = format_san_rules(san_bio, FEATURE_NAMES_3D)
    _record_model(
        "SAN_PureBiophys_ASA",
        p_bio_te,
        y_std=std_bio_te,
        train_s=dt_bio,
        infer_s=dt_inf,
        n_params=len(san_bio.active_features) + 1 + 5,
        extra={
            "n_active_rules": len(san_bio.active_features),
            "n_nonlinear_rules": sum(1 for sp in san_bio.active_features if sp.kind != "linear"),
            "rounds_run": san_bio.round_idx,
            "cumulative_candidates_tested": san_bio.cumulative_candidates_tested,
            "val_screen_clusters": len(val_sc_clusters),
            "val_confirm_clusters": len(val_cf_clusters),
            "top_rules": bio_rules[:20],
        },
    )

    # --- Adversarial Critic r_BB AFTER Self-Abstraction (Whitening Measurement!) ---
    print("  Running Adversarial Residual Critic r_BB AFTER SAN_PureBiophys_ASA...")
    r_san_tr = y_tr - p_bio_tr
    r_san_va = y_va - p_bio_va
    r_san_te = y_te - p_bio_te
    rbb_after_nets = [
        train_heteroscedastic_net(X_nn_tr, r_san_tr, X_nn_va, r_san_va, hidden=128, epochs=22, seed=200 + s, device=device)[0]
        for s in range(3)
    ]
    rbb_after_te, _ = predict_heteroscedastic_ensemble(rbb_after_nets, X_nn_te, device=device)
    rbb_after_r2 = float(1.0 - np.mean((r_san_te - rbb_after_te) ** 2) / max(np.var(r_san_te), 1e-8))
    rbb_after_var_explained = float(np.var(r_san_te) - np.mean((r_san_te - rbb_after_te) ** 2))
    whitening_pct = 100.0 * (1.0 - rbb_after_var_explained / max(rbb_before_var_explained, 1e-8))
    print(
        f"    [r_BB AFTER ASA ] Test residual var={np.var(r_san_te):.4f} | r_BB extractable R^2={100*rbb_after_r2:.2f}% "
        f"(var={rbb_after_var_explained:.4f}) -> Extractable nonlinear residual whitened by {whitening_pct:.1f}%!"
    )

    # --- Model 7: f_BB_NoASA (3-seed GPU HeteroscedasticStabilityNet WITHOUT Self-Abstraction!) ---
    print("  Training f_BB_NoASA (3-seed GPU neural baseline WITHOUT self-abstraction)...")
    t0 = time.perf_counter()
    fbb_nets = [
        train_heteroscedastic_net(X_nn_tr, y_tr, X_nn_va, y_va, hidden=128, epochs=28, seed=300 + s, device=device)[0]
        for s in range(3)
    ]
    dt_fbb = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_fbb_te, std_fbb_te = predict_heteroscedastic_ensemble(fbb_nets, X_nn_te, device=device)
    dt_inf = time.perf_counter() - t1
    _record_model(
        "f_BB_NoASA",
        p_fbb_te,
        y_std=std_fbb_te,
        train_s=dt_fbb,
        infer_s=dt_inf,
        n_params=sum(p.numel() for p in fbb_nets[0].parameters()) * 3,
    )

    # --- Model 8: SAN_ASA_Guided_NN (EXACT SAME 3-seed GPU architecture WITH SAN Physics Backbone + Discovered Interactions!) ---
    print("  Training SAN_ASA_Guided_NN (same 3-seed NN guided by SAN physics backbone + discovered interactions)...")
    t0 = time.perf_counter()
    Phi_tr = build_san_feature_matrix(san_bio, X_tr)
    Phi_va = build_san_feature_matrix(san_bio, X_va)
    Phi_te = build_san_feature_matrix(san_bio, X_te)
    phi_sc = rms_scale_fit(Phi_tr)
    X_guided_tr = np.concatenate([X_nn_tr, Phi_tr / phi_sc], axis=1)
    X_guided_va = np.concatenate([X_nn_va, Phi_va / phi_sc], axis=1)
    X_guided_te = np.concatenate([X_nn_te, Phi_te / phi_sc], axis=1)

    guided_nets = [
        train_heteroscedastic_net(X_guided_tr, r_san_tr, X_guided_va, r_san_va, hidden=128, epochs=28, seed=400 + s, device=device)[0]
        for s in range(3)
    ]
    r_g_va, _ = predict_heteroscedastic_ensemble(guided_nets, X_guided_va, device=device)
    # Tune single scalar residual shrinkage gamma on validation clusters (prevents neural overfitting!)
    best_gamma, best_vmse = 1.0, float("inf")
    for g_cand in np.linspace(0.0, 1.15, 24):
        vmse = float(np.mean((y_va - (p_bio_va + g_cand * r_g_va)) ** 2))
        if vmse < best_vmse:
            best_vmse = vmse
            best_gamma = float(g_cand)
    dt_guided = time.perf_counter() - t0
    t1 = time.perf_counter()
    r_g_te, std_g_te = predict_heteroscedastic_ensemble(guided_nets, X_guided_te, device=device)
    p_guided_te = p_bio_te + best_gamma * r_g_te
    dt_inf = time.perf_counter() - t1
    _record_model(
        "SAN_ASA_Guided_NN",
        p_guided_te,
        y_std=std_g_te,
        train_s=dt_guided + dt_bio,
        infer_s=dt_inf,
        n_params=sum(p.numel() for p in guided_nets[0].parameters()) * 3 + len(san_bio.active_features) + 1,
        extra={"val_selected_gamma": round(best_gamma, 3)},
    )

    # --- Model 9: SAN_ASA_Plus_MGnify (Ablation: does MGnify absolute-ΔG finite-diff help?) ---
    print("  Training SAN_ASA_Plus_MGnify ablation (adding MGnify finite-diff ΔΔG + WT ΔG)...")
    t0 = time.perf_counter()
    mg_f_tr = np.column_stack([mg_fd_tr, mg_wt_tr / 3.0])
    mg_f_va = np.column_stack([mg_fd_va, mg_wt_va / 3.0])
    mg_f_te = np.column_stack([mg_fd_te, mg_wt_te / 3.0])
    X_mg_g_tr = np.concatenate([X_guided_tr, mg_f_tr], axis=1)
    X_mg_g_va = np.concatenate([X_guided_va, mg_f_va], axis=1)
    X_mg_g_te = np.concatenate([X_guided_te, mg_f_te], axis=1)
    mg_guided_nets = [
        train_heteroscedastic_net(X_mg_g_tr, r_san_tr, X_mg_g_va, r_san_va, hidden=128, epochs=28, seed=500 + s, device=device)[0]
        for s in range(3)
    ]
    r_mg_va, _ = predict_heteroscedastic_ensemble(mg_guided_nets, X_mg_g_va, device=device)
    best_gamma_mg, best_vmse_mg = 1.0, float("inf")
    for g_cand in np.linspace(0.0, 1.15, 24):
        vmse = float(np.mean((y_va - (p_bio_va + g_cand * r_mg_va)) ** 2))
        if vmse < best_vmse_mg:
            best_vmse_mg = vmse
            best_gamma_mg = float(g_cand)
    dt_mg_g = time.perf_counter() - t0
    t1 = time.perf_counter()
    r_mg_te, std_mg_te = predict_heteroscedastic_ensemble(mg_guided_nets, X_mg_g_te, device=device)
    p_mg_g_te = p_bio_te + best_gamma_mg * r_mg_te
    dt_inf = time.perf_counter() - t1
    _record_model(
        "SAN_ASA_Plus_MGnify",
        p_mg_g_te,
        y_std=std_mg_te,
        train_s=dt_mg_g + dt_bio,
        infer_s=dt_inf,
        n_params=sum(p.numel() for p in mg_guided_nets[0].parameters()) * 3 + sum(p.numel() for p in mg_cnn.parameters()),
        extra={"val_selected_gamma": round(best_gamma_mg, 3)},
    )

    # --- Published Predictors on the EXACT SAME 28 Unseen Test Proteins (28,172 mutations!) ---
    print("  Evaluating exact published predictors from Rocklin-lab fig3 on matched test rows...")
    for col, label in [
        ("predicted_ProteinDPO", "Published_ProteinDPO"),
        ("predicted_Single_SaProtdG", "Published_Single_SaProtdG"),
        ("predicted_SaProtdG", "Published_SaProtdG"),
        ("predicted_ThermoMPNN", "Published_ThermoMPNN"),
        ("predicted_Single_ESM3dG", "Published_Single_ESM3dG"),
        ("predicted_ESM3dG", "Published_ESM3dG"),
    ]:
        _record_model(label, test_df[col].to_numpy(dtype=np.float64))

    # --- 3-Fold Cluster-Disjoint Internal Cross-Check (on the 211 non-test proteins!) ---
    print("\n  Running 3-Fold Cluster-Disjoint Internal Cross-Check on the 211 non-test proteins...")
    X_pool_raw, X_pool_aa, ok_pool = featurize_megascale_rows(pool_df["WT_name"].tolist(), pool_df["mut_type"].tolist(), pdb_cache)
    pool_clean = pool_df[ok_pool].reset_index(drop=True)
    X_pool_raw, X_pool_aa = X_pool_raw[ok_pool], X_pool_aa[ok_pool]
    y_pool = pool_clean["ddG_ML"].to_numpy(dtype=np.float64)
    cl_pool = pool_clean["WT_cluster"].to_numpy()
    wt_pool = pool_clean["WT_name"].to_numpy()

    uniq_cl = np.array(sorted(set(cl_pool.tolist())))
    rng_cv = np.random.default_rng(777)
    perm_cv = rng_cv.permutation(uniq_cl)
    fold_assignments = np.array_split(perm_cv, 3)

    cv_summary: List[Dict[str, Any]] = []
    for f_idx in range(3):
        te_cl = set(fold_assignments[f_idx].tolist())
        rem_cl = [c for c in perm_cv.tolist() if c not in te_cl]
        va_cl = set(rem_cl[: max(10, len(rem_cl) // 4)])
        tr_cl = set(rem_cl[max(10, len(rem_cl) // 4) :])

        m_tr = np.isin(cl_pool, list(tr_cl))
        m_va = np.isin(cl_pool, list(va_cl))
        m_te = np.isin(cl_pool, list(te_cl))

        sc_f = rms_scale_fit(X_pool_raw[m_tr])
        Xf_tr, Xf_va, Xf_te = X_pool_raw[m_tr] / sc_f, X_pool_raw[m_va] / sc_f, X_pool_raw[m_te] / sc_f
        yf_tr, yf_va, yf_te = y_pool[m_tr], y_pool[m_va], y_pool[m_te]
        wtf_te = wt_pool[m_te].tolist()

        # H1_Linear_3D
        wl, bl = fit_ridge_closed_form(Xf_tr, yf_tr, alpha=5.0)
        ev_l = evaluate_per_protein_stability(wtf_te, yf_te, Xf_te @ wl + bl)

        # SAN_PureBiophys_ASA (starting from H1 linear basis)
        s_f = SANSession(
            Xf_tr, yf_tr, Xf_va, yf_va,
            adviser=CompositeAdviser([BiophysicalStabilityAdviser(FEATURE_NAMES_3D), AlgorithmicAdviser(max_proposals=4)]),
            val_groups=cl_pool[m_va],
            feature_names=FEATURE_NAMES_3D,
            initial_features=init_h1,
            strategy={"interaction_order": 2, "enable_hinge_pairs": True, "pair_corr_floor": 0.03, "ridge_alpha": 5.0, "max_candidates": 24, "max_accept_per_round": 1, "max_stall_rounds": 3},
            budget=SessionBudget(max_rounds=18, max_total_candidates=600, adviser_budget=AdviserBudget(max_calls=60, max_cost_usd=0.0)),
            seed=2026 + f_idx,
        )
        s_f.run()
        pf_san_tr, pf_san_va, pf_san_te = s_f.predict(Xf_tr).mean, s_f.predict(Xf_va).mean, s_f.predict(Xf_te).mean
        ev_san = evaluate_per_protein_stability(wtf_te, yf_te, pf_san_te)

        # f_BB_NoASA vs SAN_ASA_Guided_NN (2 seeds per fold for speed)
        Xf_nn_tr = np.concatenate([Xf_tr, X_pool_aa[m_tr]], axis=1)
        Xf_nn_va = np.concatenate([Xf_va, X_pool_aa[m_va]], axis=1)
        Xf_nn_te = np.concatenate([Xf_te, X_pool_aa[m_te]], axis=1)
        nf_no = [train_heteroscedastic_net(Xf_nn_tr, yf_tr, Xf_nn_va, yf_va, hidden=128, epochs=22, seed=600 + 10 * f_idx + s, device=device)[0] for s in range(2)]
        pf_no, _ = predict_heteroscedastic_ensemble(nf_no, Xf_nn_te, device=device)
        ev_no = evaluate_per_protein_stability(wtf_te, yf_te, pf_no)

        Pf_tr, Pf_va, Pf_te = build_san_feature_matrix(s_f, Xf_tr), build_san_feature_matrix(s_f, Xf_va), build_san_feature_matrix(s_f, Xf_te)
        psc_f = rms_scale_fit(Pf_tr)
        Xf_g_tr = np.concatenate([Xf_nn_tr, Pf_tr / psc_f], axis=1)
        Xf_g_va = np.concatenate([Xf_nn_va, Pf_va / psc_f], axis=1)
        Xf_g_te = np.concatenate([Xf_nn_te, Pf_te / psc_f], axis=1)
        nf_g = [train_heteroscedastic_net(Xf_g_tr, yf_tr - pf_san_tr, Xf_g_va, yf_va - pf_san_va, hidden=128, epochs=22, seed=700 + 10 * f_idx + s, device=device)[0] for s in range(2)]
        rf_g_va, _ = predict_heteroscedastic_ensemble(nf_g, Xf_g_va, device=device)
        rf_g_te, _ = predict_heteroscedastic_ensemble(nf_g, Xf_g_te, device=device)
        gam_f = min(np.linspace(0.0, 1.15, 24), key=lambda g: float(np.mean((yf_va - (pf_san_va + g * rf_g_va)) ** 2)))
        ev_g = evaluate_per_protein_stability(wtf_te, yf_te, pf_san_te + float(gam_f) * rf_g_te)

        row_cv = {
            "fold": f_idx,
            "n_test_proteins": ev_san["n_proteins"],
            "n_test_mutants": ev_san["n_mutants"],
            "H1_Linear_3D_protMAE": round(ev_l["per_protein_mae_mean"], 4),
            "SAN_PureBiophys_ASA_protMAE": round(ev_san["per_protein_mae_mean"], 4),
            "f_BB_NoASA_protMAE": round(ev_no["per_protein_mae_mean"], 4),
            "SAN_ASA_Guided_NN_protMAE": round(ev_g["per_protein_mae_mean"], 4),
            "H1_Linear_3D_protRho": round(ev_l["per_protein_rho_mean"], 4),
            "SAN_PureBiophys_ASA_protRho": round(ev_san["per_protein_rho_mean"], 4),
            "f_BB_NoASA_protRho": round(ev_no["per_protein_rho_mean"], 4),
            "SAN_ASA_Guided_NN_protRho": round(ev_g["per_protein_rho_mean"], 4),
        }
        cv_summary.append(row_cv)
        print(
            f"    CV Fold {f_idx} ({ev_san['n_proteins']} prots): "
            f"H1={row_cv['H1_Linear_3D_protMAE']:.3f} -> SAN_Bio={row_cv['SAN_PureBiophys_ASA_protMAE']:.3f} | "
            f"f_BB={row_cv['f_BB_NoASA_protMAE']:.3f} vs SAN+NN={row_cv['SAN_ASA_Guided_NN_protMAE']:.3f} "
            f"(rho: {row_cv['f_BB_NoASA_protRho']:.3f} vs {row_cv['SAN_ASA_Guided_NN_protRho']:.3f})"
        )

    # Train sequence-only MegaScale models for Experiment C (Domainome cross-assay transfer!)
    print("\n  Training MegaScale sequence-only models for zero-shot Domainome cross-assay transfer...")
    seq_names = [FEATURE_NAMES_3D[i] for i in seq_idx]
    X_tr_seq, X_va_seq = X_tr[:, seq_idx], X_va[:, seq_idx]
    init_seq = [make_feature_spec("linear", [j], origin="base_h0") for j in range(X_tr_seq.shape[1])]
    san_seq = SANSession(
        X_tr_seq, y_tr, X_va_seq, y_va,
        adviser=CompositeAdviser([AlgorithmicAdviser(max_proposals=4)]),
        val_groups=val_cluster_arr,
        feature_names=seq_names,
        initial_features=init_seq,
        strategy={"interaction_order": 2, "enable_hinge_pairs": True, "pair_corr_floor": 0.03, "ridge_alpha": 5.0, "max_candidates": 20, "max_accept_per_round": 1, "max_stall_rounds": 3},
        budget=SessionBudget(max_rounds=12, max_total_candidates=400, adviser_budget=AdviserBudget(max_calls=30, max_cost_usd=0.0)),
        seed=2026,
    )
    san_seq.run()
    p_sseq_tr, p_sseq_va = san_seq.predict(X_tr_seq).mean, san_seq.predict(X_va_seq).mean

    X_seq_nn_tr = np.concatenate([X_tr_seq, X_tr_aa], axis=1)
    X_seq_nn_va = np.concatenate([X_va_seq, X_va_aa], axis=1)
    seq_no_nets = [train_heteroscedastic_net(X_seq_nn_tr, y_tr, X_seq_nn_va, y_va, hidden=96, epochs=22, seed=800 + s, device=device)[0] for s in range(3)]
    Pseq_tr, Pseq_va = build_san_feature_matrix(san_seq, X_tr_seq), build_san_feature_matrix(san_seq, X_va_seq)
    pseq_sc = rms_scale_fit(Pseq_tr)
    X_seq_g_tr = np.concatenate([X_seq_nn_tr, Pseq_tr / pseq_sc], axis=1)
    X_seq_g_va = np.concatenate([X_seq_nn_va, Pseq_va / pseq_sc], axis=1)
    seq_g_nets = [train_heteroscedastic_net(X_seq_g_tr, y_tr - p_sseq_tr, X_seq_g_va, y_va - p_sseq_va, hidden=96, epochs=22, seed=850 + s, device=device)[0] for s in range(3)]
    r_sg_va, _ = predict_heteroscedastic_ensemble(seq_g_nets, X_seq_g_va, device=device)
    gamma_seq = float(min(np.linspace(0.0, 1.15, 24), key=lambda g: float(np.mean((y_va - (p_sseq_va + g * r_sg_va)) ** 2))))

    seq_transfer_bundle = {
        "rms_sc": rms_sc,
        "seq_idx": seq_idx,
        "w_s": w_s,
        "b_s": b_s,
        "san_seq": san_seq,
        "seq_no_nets": seq_no_nets,
        "seq_g_nets": seq_g_nets,
        "pseq_sc": pseq_sc,
        "gamma_seq": gamma_seq,
        "train_wt_seqs": [pdb_cache[w]["seq"] for w in sorted(set(train_df["WT_name"]).union(val_df["WT_name"]))],
    }

    megascale_out = {
        "split_audit": {
            "total_proteins_dataset": len(pdb_cache),
            "train_proteins": int(train_df["WT_name"].nunique()),
            "train_clusters": len(train_clusters),
            "train_mutants": int(len(y_tr)),
            "val_proteins": int(val_df["WT_name"].nunique()),
            "val_clusters": len(val_clusters),
            "val_mutants": int(len(y_va)),
            "test_proteins": int(test_df["WT_name"].nunique()),
            "test_clusters": len(test_clusters),
            "test_mutants": int(len(y_te)),
            "excluded_seq_id_clusters": sorted(seq_leaked_clusters),
            "verified_max_global_seq_id_trainval_vs_test": round(float(max_id_kept), 4),
            "pdb_parse_seconds": round(dt_pdb, 2),
        },
        "adversarial_whitening": {
            "rbb_before_test_resid_var": round(float(np.var(r_lin_te)), 5),
            "rbb_before_extractable_r2": round(rbb_before_r2, 4),
            "rbb_before_extractable_var": round(rbb_before_var_explained, 5),
            "rbb_after_test_resid_var": round(float(np.var(r_san_te)), 5),
            "rbb_after_extractable_r2": round(rbb_after_r2, 4),
            "rbb_after_extractable_var": round(rbb_after_var_explained, 5),
            "extractable_nonlinear_var_whitened_pct": round(whitening_pct, 2),
        },
        "discovered_biophysical_rules": bio_rules,
        "models": results_models,
        "internal_3fold_cluster_cv": {
            "folds": cv_summary,
            "mean": {
                k: round(float(np.mean([f[k] for f in cv_summary])), 4)
                for k in cv_summary[0] if k not in ("fold", "n_test_proteins", "n_test_mutants")
            },
        },
        "total_wall_seconds": round(time.perf_counter() - t0_all, 2),
    }
    return megascale_out, seq_transfer_bundle, pred_table


# ---------------------------------------------------------------------------
# Experiment C: Domainome 1.0 Auxiliary Endpoint (Cellular Abundance aPCA)
# ---------------------------------------------------------------------------
def run_domainome_auxiliary(
    seq_bundle: Dict[str, Any],
    mg_cnn: MGnifyAbsoluteStabilityCNN,
    device: torch.device,
) -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("EXPERIMENT C — Domainome 1.0 Auxiliary Endpoint (Human aPCA Abundance, Zero-Shot)")
    print("=" * 76)
    t0 = time.perf_counter()
    dom = pd.read_csv(
        DATA_DIR / "domainome/Extended_data_Table_2_fitness_scores_normalized_domainranks.txt",
        sep="\t",
        low_memory=False,
    )
    dom_m = dom[
        (dom["STOP"] == False)
        & dom["normalized_fitness"].notna()
        & dom["wt_aa"].isin(list(AA_ALPHABET))
        & dom["mut_aa"].isin(list(AA_ALPHABET))
        & (dom["wt_aa"] != dom["mut_aa"])
    ].copy()
    dom_m["pfam"] = dom_m["domain_ID"].str.extract(r"(PF\d+)")[0].fillna("OTHER")

    # Select high-quality domains (quality_rank <= 150, n >= 100)
    dom_stats = dom_m.groupby("domain_ID").agg(
        n=("normalized_fitness", "size"),
        qrank=("quality_rank", "first"),
        pfam=("pfam", "first"),
    )
    hq_ids = sorted(dom_stats[(dom_stats["qrank"] <= 150) & (dom_stats["n"] >= 100)].index.tolist())
    dom_hq = dom_m[dom_m["domain_ID"].isin(hq_ids)].copy().reset_index(drop=True)

    # Reconstruct WT sequence for each Domainome domain & audit global sequence identity vs MegaScale train!
    dom_wt_seq: Dict[str, str] = {}
    for did, g in dom_hq.groupby("domain_ID"):
        r0 = g.iloc[0]
        seq = list(str(r0["aa_seq"]))
        pos = int(r0["position"]) - 1
        if 0 <= pos < len(seq):
            seq[pos] = str(r0["wt_aa"])
        dom_wt_seq[did] = "".join(seq)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5

    ms_train_seqs = seq_bundle["train_wt_seqs"]
    kept_dom_ids = []
    excluded_dom_ids = []
    max_dom_seq_id = 0.0
    for did in hq_ids:
        s1 = dom_wt_seq[did]
        best = max(aligner.score(s1, s2) / max(len(s1), len(s2)) for s2 in ms_train_seqs)
        if best > 0.30:
            excluded_dom_ids.append((did, round(best, 3)))
        else:
            kept_dom_ids.append(did)
            if best > max_dom_seq_id:
                max_dom_seq_id = best

    dom_eval = dom_hq[dom_hq["domain_ID"].isin(kept_dom_ids)].copy().reset_index(drop=True)
    n_dom = len(dom_eval)
    print(
        f"  Domainome high-quality domains: kept={len(kept_dom_ids)} across {dom_eval['pfam'].nunique()} Pfam families "
        f"({n_dom:,} missense variants) | Excluded >30% seq-id vs MegaScale={len(excluded_dom_ids)} | "
        f"Verified max seq-id={100*max_dom_seq_id:.1f}%"
    )

    # Build sequence-only features matching SEQ_ONLY_FEATURE_INDICES exact order!
    X_dom_full = np.zeros((n_dom, len(FEATURE_NAMES_3D)), dtype=np.float64)
    X_dom_aa = np.zeros((n_dom, 40), dtype=np.float32)
    wt_aas = dom_eval["wt_aa"].tolist()
    mut_aas = dom_eval["mut_aa"].tolist()
    poss = dom_eval["position"].to_numpy(dtype=np.int64) - 1
    dids = dom_eval["domain_ID"].tolist()
    lens = np.array([len(dom_wt_seq[d]) for d in dids], dtype=np.int64)

    for i in range(n_dom):
        wi = AA_TO_IDX[wt_aas[i]]
        mi = AA_TO_IDX[mut_aas[i]]
        d_z = _AA_MAT_Z[mi] - _AA_MAT_Z[wi]
        d_raw = _AA_MAT_RAW[mi] - _AA_MAT_RAW[wi]
        L = max(int(lens[i]), 1)
        p = int(np.clip(poss[i], 0, L - 1))
        X_dom_full[i, 0] = BLOSUM62[wi, mi] / 4.0
        X_dom_full[i, 1] = d_z[0]
        X_dom_full[i, 2] = d_z[1]
        X_dom_full[i, 3] = abs(d_z[1])
        X_dom_full[i, 4] = d_raw[2]
        X_dom_full[i, 5] = abs(d_raw[2])
        X_dom_full[i, 6] = d_z[3]
        X_dom_full[i, 7] = d_raw[4]
        X_dom_full[i, 8] = d_z[5]
        X_dom_full[i, 9] = d_z[6]
        X_dom_full[i, 10] = 1.0 if mut_aas[i] == "P" else 0.0
        X_dom_full[i, 11] = 1.0 if wt_aas[i] == "P" else 0.0
        X_dom_full[i, 12] = 1.0 if mut_aas[i] == "G" else 0.0
        X_dom_full[i, 13] = 1.0 if wt_aas[i] == "G" else 0.0
        X_dom_full[i, 21] = min(p, L - 1 - p) / max(0.5 * L, 1.0)
        X_dom_full[i, 22] = L / 60.0
        X_dom_full[i, 26] = _AA_MAT_Z[wi, 0]
        X_dom_full[i, 27] = _AA_MAT_Z[wi, 1]
        X_dom_aa[i, wi] = 1.0
        X_dom_aa[i, 20 + mi] = 1.0

    rms_sc = seq_bundle["rms_sc"]
    seq_idx = seq_bundle["seq_idx"]
    X_dom_seq = (X_dom_full / rms_sc)[:, seq_idx]
    y_dom = dom_eval["normalized_fitness"].to_numpy(dtype=np.float64)
    pfam_arr = dom_eval["pfam"].to_numpy()
    did_arr = np.asarray(dids)

    # Zero-shot predictions (strictly ZERO Domainome labels used!)
    p_blosum = X_dom_full[:, 0]
    p_h0 = X_dom_seq @ seq_bundle["w_s"] + seq_bundle["b_s"]
    p_san_seq = seq_bundle["san_seq"].predict(X_dom_seq).mean

    X_dom_nn = np.concatenate([X_dom_seq, X_dom_aa], axis=1)
    p_fbb_seq, _ = predict_heteroscedastic_ensemble(seq_bundle["seq_no_nets"], X_dom_nn, device=device)

    P_dom = build_san_feature_matrix(seq_bundle["san_seq"], X_dom_seq) / seq_bundle["pseq_sc"]
    r_dom_g, _ = predict_heteroscedastic_ensemble(seq_bundle["seq_g_nets"], np.concatenate([X_dom_nn, P_dom], axis=1), device=device)
    p_san_g_seq = p_san_seq + seq_bundle["gamma_seq"] * r_dom_g

    # MGnify absolute-ΔG finite-difference zero-shot transfer on Domainome!
    wt_dg_dom = {
        d: float(v)
        for d, v in zip(kept_dom_ids, predict_mgnify_deltaG(mg_cnn, [dom_wt_seq[d] for d in kept_dom_ids], device))
    }
    mut_dg_dom = predict_mgnify_deltaG(mg_cnn, dom_eval["aa_seq"].tolist(), device)
    p_mg_fd_dom = mut_dg_dom - np.array([wt_dg_dom[d] for d in dids], dtype=np.float64)

    def _eval_dom(y_p: np.ndarray) -> Dict[str, Any]:
        rhos, rs = [], []
        pfam_rhos: Dict[str, List[float]] = {}
        for d in kept_dom_ids:
            m = did_arr == d
            yt, yp = y_dom[m], y_p[m]
            if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
                rh = float(spearmanr(yt, yp)[0])
                rr = float(pearsonr(yt, yp)[0])
                rhos.append(rh)
                rs.append(rr)
                pf = str(pfam_arr[m][0])
                pfam_rhos.setdefault(pf, []).append(rh)
        pf_means = {pf: round(float(np.mean(vs)), 4) for pf, vs in pfam_rhos.items()}
        return {
            "n_domains": len(rhos),
            "n_pfam_families": len(pfam_rhos),
            "per_domain_spearman_mean": round(float(np.mean(rhos)), 4),
            "per_domain_spearman_median": round(float(np.median(rhos)), 4),
            "per_domain_pearson_mean": round(float(np.mean(rs)), 4),
            "pooled_spearman": round(float(spearmanr(y_dom, y_p)[0]), 4),
            "pooled_pearson": round(float(pearsonr(y_dom, y_p)[0]), 4),
            "per_pfam_spearman_mean": round(float(np.mean(list(pf_means.values()))), 4),
            "frac_domains_rho_gt_03": round(float(np.mean(np.array(rhos) > 0.30)), 4),
        }

    dom_models = {
        "BLOSUM62_Only": _eval_dom(p_blosum),
        "MGnify_AbsDG_FiniteDiff": _eval_dom(p_mg_fd_dom),
        "H0_SeqOnly_Linear": _eval_dom(p_h0),
        "SAN_Seq_ASA": _eval_dom(p_san_seq),
        "f_BB_SeqOnly_NoASA": _eval_dom(p_fbb_seq),
        "SAN_Seq_ASA_Guided_NN": _eval_dom(p_san_g_seq),
    }
    for k, v in dom_models.items():
        print(
            f"    {k:26s} | domRho={v['per_domain_spearman_mean']:.3f} (med={v['per_domain_spearman_median']:.3f}) "
            f"| pfamRho={v['per_pfam_spearman_mean']:.3f} | pooledRho={v['pooled_spearman']:.3f}"
        )

    return {
        "n_domains": len(kept_dom_ids),
        "n_pfam_families": int(dom_eval["pfam"].nunique()),
        "n_variants": int(n_dom),
        "excluded_gt30pct_megascale_domains": excluded_dom_ids,
        "verified_max_seq_id_vs_megascale": round(float(max_dom_seq_id), 4),
        "models": dom_models,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Mission 2 Protein Stability ASA Benchmark starting on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Experiment B first (trains MGnify Absolute-ΔG CNN on 451k domains, reused cleanly in Exp A & C!)
    mgnify_out, mg_cnn = run_mgnify_absolute_stability(device)

    # 2. Experiment A (Primary MegaScale Zero-Shot ΔΔG Benchmark + 3-fold Cluster CV)
    megascale_out, seq_bundle, pred_table = run_megascale_zero_shot(mg_cnn, device)

    # 3. Experiment C (Domainome 1.0 Auxiliary Cellular Abundance Endpoint)
    domainome_out = run_domainome_auxiliary(seq_bundle, mg_cnn, device)

    # Record SHA-256 hashes of primary data artifacts for complete provenance!
    provenance = {
        "megascale_train0_sha256": sha256_file(DATA_DIR / "megascale_train0.parquet")[:16],
        "megascale_val0_sha256": sha256_file(DATA_DIR / "megascale_val0.parquet")[:16],
        "megascale_test0_sha256": sha256_file(DATA_DIR / "megascale_test0.parquet")[:16],
        "fig3_published_sha256": sha256_file(DATA_DIR / "published_preds/figures/fig3__megascale_point_mutants_predictions.csv")[:16],
        "mgnify_splits_sha256": sha256_file(DATA_DIR / "mgnify_dmsv4_splits.csv")[:16],
        "domainome_t2_sha256": sha256_file(DATA_DIR / "domainome/Extended_data_Table_2_fitness_scores_normalized_domainranks.txt")[:16],
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "seed": 2026,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }

    payload = {
        "provenance": provenance,
        "experiment_a_megascale_ddg": megascale_out,
        "experiment_b_mgnify_abs_dg": mgnify_out,
        "experiment_c_domainome_apca": domainome_out,
    }
    out_json = RESULTS_DIR / "mission2_protein_stability_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_pq = RESULTS_DIR / "mission2_test_predictions.parquet"
    pred_table.to_parquet(out_pq, index=False)
    print(f"\nSaved complete Mission 2 results -> {out_json} and {out_pq} in {provenance['total_wall_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
