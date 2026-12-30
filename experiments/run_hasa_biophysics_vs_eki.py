"""Strictly Zero-Shot Real Biophysics Evaluation: Recursive H-ASA vs. User's EKI.

Zero experimental labels from any target test protein or test cluster ever touch model
fitting, specialist calibration, LOO ablation, or Director training!

Evaluates three transparent, apples-to-apples regimes on Rocklin-lab MegaScale
(All 28 unseen proteins / 17 clusters, and Strict Disjoint 18 proteins / 13 clusters
unseen at the cluster level by BOTH SAN and ThermoStack-SAN):

  - **Test 1 (Pure Biophysics — ZERO Pretrained Models):**
      Compares H-ASA + Formulation exact antisymmetric potential `f(mut) - f(wt)` (using
      ONLY the 28 AlphaFold 3D descriptors) against user's 40p `SAN_PureBiophys_ASA` EKI.
  - **Test 2A (Matched Sub-Pillar Catalogue — NO `ThermoStack_Grand`, NO `ESM3dG`/`SaProtdG`):**
      Gives unaided frozen H-ASA (with a **dimensionless synthetic-only Director**, ZERO
      protein training & ZERO human hints!) opaque-renamed individual sub-pillars
      (`ThermoStack_A2_3D`, `ThermoStack_v1`, `ThermoStack_v3`, `ThermoMPNN`, `SAN 40p`,
      `MGnify_FiniteDiff`, `ProteinDPO`, + 2 matched decoys) in strict nested outer
      cluster-disjoint CV, comparing directly against user's hand-engineered `ThermoStack_Grand`.
  - **Test 2B (Full Open Biophysics Catalogue — + `ESM3dG` 1.4B / `SaProtdG` 650M + distractors):**
      Tests whether unaided frozen H-ASA (synthetic-only dimensionless Director, ZERO hints)
      decisively beats `ThermoStack_Grand` on per-protein MAE, Spearman ρ, CatRes, DetAUC,
      NLL, and Overfit Detector (`0` flags), alongside matched flat/heuristic/joint-refit arms
      and paired per-protein bootstrap 95% CIs across the 18 cluster-disjoint proteins!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from adversarial_self_abstractor.protein_dms.zero_shot_stability_asa import (
    FEATURE_NAMES_3D,
    extract_pdb_structure_features,
    featurize_megascale_rows,
)
from san.eval.metrics import detect_overfitting_and_memorization
from san.hasa import (
    DEFAULT_ACTION_COSTS,
    ExternalEKIPillar,
    SelfAbstractingDirector,
    TaskBundle,
    collect_director_training_experience,
    run_policy_arm,
)
from experiments.run_hasa_2x2_synthetic_benchmark import make_synthetic_task, paired_contrast

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
PARQUET_ALL = DATA_DIR / "mission2_all_models_with_thermostack.parquet"
RESULTS_OUT = REPO_ROOT / "results" / "hasa_biophysics_vs_eki.json"

SEED = 2026
BUDGET_UNITS = 2.10
COST_WEIGHT = 0.05   # dimensionless (ΔMAE / σ_y) per action unit!
CAT_THRESHOLD = 2.0
OVERLAP_CLUSTERS = {"9", "HEEH", "HHH", "hall"}
DE_NOVO_CLUSTERS = {"HEEH", "HHH", "hall"}


def eval_per_protein_biophys(
    df_sub: pd.DataFrame,
    y_pred: np.ndarray,
    *,
    y_std: Optional[np.ndarray] = None,
    wt_self_preds: Optional[np.ndarray] = None,
    antisym_sum_preds: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact per-protein zero-shot biophysics evaluation + full Overfit Detector audit."""
    y = df_sub["y_true"].to_numpy(dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    prots = df_sub["WT_name"].to_numpy()
    clusters = df_sub["WT_cluster"].astype(str).to_numpy()
    fam_mask = np.isin(clusters, list(DE_NOVO_CLUSTERS))

    p_maes, p_rhos, p_cat_res = [], [], []
    per_prot_mae_map: Dict[str, float] = {}
    for pname in sorted(np.unique(prots).tolist()):
        m = prots == pname
        err = np.abs(y[m] - p[m])
        mae_i = float(np.mean(err))
        p_maes.append(mae_i)
        per_prot_mae_map[str(pname)] = mae_i
        rho_i = float(spearmanr(y[m], p[m]).statistic) if float(np.std(p[m])) > 1e-12 else 0.0
        p_rhos.append(0.0 if np.isnan(rho_i) else rho_i)
        p_cat_res.append(float(np.mean(err <= CAT_THRESHOLD)))

    abs_err = np.abs(y - p)
    all_mae = float(np.mean(abs_err))
    all_r = float(pearsonr(y, p).statistic) if float(np.std(p)) > 1e-12 else 0.0
    cat_rate = float(np.mean(abs_err > CAT_THRESHOLD))
    cat_res = float(1.0 - cat_rate)
    q99 = float(np.quantile(abs_err, 0.99))

    # Proper Gaussian NLL (bits/mut) & Catastrophic Detection AUROC
    if y_std is not None:
        sig = np.maximum(np.asarray(y_std, dtype=np.float64).ravel(), 1e-4)
        # Compute DetAUROC via Mann-Whitney rank statistic
        cat_m = abs_err > CAT_THRESHOLD
        if np.any(cat_m) and np.any(~cat_m):
            from scipy.stats import rankdata
            ranks = rankdata(sig)
            n_pos = int(np.sum(cat_m))
            n_neg = int(np.sum(~cat_m))
            det_auc = float((np.sum(ranks[cat_m]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
        else:
            det_auc = 0.5
        unc_rho = float(spearmanr(abs_err, sig).statistic) if float(np.std(sig)) > 1e-12 else 0.0
    else:
        sig = np.full_like(p, max(float(np.sqrt(np.mean((y - p) ** 2))), 1e-4))
        det_auc = 0.5
        unc_rho = 0.0
    nll_bits = float(np.mean(0.5 * np.log(2.0 * math.pi * sig ** 2) + 0.5 * ((y - p) / sig) ** 2) / math.log(2.0))

    overfit = detect_overfitting_and_memorization(
        y,
        p,
        y_std=y_std,
        groups=prots,
        familiar_mask=fam_mask if (np.any(fam_mask) and np.any(~fam_mask)) else None,
        cat_threshold=CAT_THRESHOLD,
        wt_self_preds=wt_self_preds,
        antisym_sum_preds=antisym_sum_preds,
    )
    return {
        "n_proteins": int(len(p_maes)),
        "n_mutants": int(len(y)),
        "prot_mae": round(float(np.mean(p_maes)), 5),
        "prot_mae_median": round(float(np.median(p_maes)), 5),
        "prot_rho": round(float(np.mean(p_rhos)), 5),
        "all_mae": round(all_mae, 5),
        "all_r": round(all_r, 5),
        "cat_rate": round(cat_rate, 5),
        "cat_resistance": round(cat_res, 5),
        "worst_prot_cat_res": round(float(np.min(p_cat_res)), 5),
        "q99_err": round(q99, 5),
        "nll_bits": round(nll_bits, 5),
        "det_auroc": round(det_auc, 5),
        "unc_rho": round(0.0 if np.isnan(unc_rho) else unc_rho, 5),
        "overfit_verdict": overfit["verdict"],
        "overfit_n_flags": int(overfit["n_flags"]),
        "overfit_flags": list(overfit["flags"]),
        "effect_std_ratio": overfit.get("effect_std_ratio"),
        "pos_sign_inv": overfit.get("pos_sign_inversion_rate"),
        "neg_sign_inv": overfit.get("neg_sign_inversion_rate"),
        "familiarity_mae_gap": overfit.get("familiarity_mae_gap"),
        "wt_self_mae": overfit.get("wt_self_mae"),
        "antisym_mean_bias": overfit.get("antisym_mean_bias"),
        "per_prot_mae": per_prot_mae_map,
    }


def run_test1_pure_biophysics_antisym(df_test_all: pd.DataFrame) -> Dict[str, Any]:
    """Test 1: Pure-Biophysics H-ASA Formulation Specialist (exact antisymmetry on 28 PDB descriptors)."""
    print("\n=== TEST 1: PURE BIOPHYSICS H-ASA (ZERO PRETRAINED MODELS) VS 40P SAN EKI ===", flush=True)
    t0 = time.perf_counter()

    # Load MegaScale train/val and apply exact Mission 2 cluster & homology exclusion
    df_tr_all = pd.read_parquet(DATA_DIR / "megascale_train0.parquet")
    df_va_all = pd.read_parquet(DATA_DIR / "megascale_val0.parquet")

    # Exclude all test clusters + 3 homology-overlap clusters (15, 47, 135) exactly as in Mission 2!
    test_clusters = set(df_test_all["WT_cluster"].astype(str).unique().tolist())
    excl_clusters = test_clusters | {"15", "47", "135"}
    df_tr = df_tr_all[~df_tr_all["WT_cluster"].astype(str).isin(excl_clusters)].reset_index(drop=True)
    df_va = df_va_all[~df_va_all["WT_cluster"].astype(str).isin(excl_clusters)].reset_index(drop=True)

    # Extract 3D AlphaFold PDB descriptors once for all unique proteins
    pdb_dir = DATA_DIR / "megascale_pdbs" / "AlphaFold_model_PDBs"
    if not pdb_dir.exists():
        pdb_dir = DATA_DIR / "megascale_pdbs"
    all_prots = sorted(set(df_tr["WT_name"].unique()) | set(df_va["WT_name"].unique()) | set(df_test_all["WT_name"].unique()))
    pdb_cache: Dict[str, Dict[str, np.ndarray]] = {}
    for pname in all_prots:
        pfile = pdb_dir / pname
        if not pfile.exists():
            matches = list(pdb_dir.rglob(pname))
            pfile = matches[0]
        pdb_cache[pname] = extract_pdb_structure_features(pfile)

    X_tr_all, _, v_tr = featurize_megascale_rows(df_tr["WT_name"].tolist(), df_tr["mut_type"].tolist(), pdb_cache)
    y_tr_all = df_tr["ddG_ML"].to_numpy(dtype=np.float64)
    v_tr = v_tr & np.isfinite(y_tr_all)
    X_tr_raw, y_tr = X_tr_all[v_tr], y_tr_all[v_tr]

    X_va_all, _, v_va = featurize_megascale_rows(df_va["WT_name"].tolist(), df_va["mut_type"].tolist(), pdb_cache)
    y_va_all = df_va["ddG_ML"].to_numpy(dtype=np.float64)
    v_va = v_va & np.isfinite(y_va_all)
    X_va_raw, y_va = X_va_all[v_va], y_va_all[v_va]

    X_te_raw, _, v_te = featurize_megascale_rows(df_test_all["WT_name"].tolist(), df_test_all["mut_type"].tolist(), pdb_cache)
    assert bool(np.all(v_te)), "100% test mutant featurization required"

    # Exact odd (antisymmetric) indices vs structural context indices in FEATURE_NAMES_3D!
    # Odd AA deltas flip sign under (A -> B) <-> (B -> A) and equal 0 for (A -> A)!
    idx = {nm: i for i, nm in enumerate(FEATURE_NAMES_3D)}

    def _build_odd_potential_basis(X: np.ndarray, *, sign_flip: bool = False, wt_self: bool = False) -> np.ndarray:
        """Strictly odd potential basis phi(mut, c) - phi(wt, c) guaranteeing f(A->A)=0 & f(A->B)+f(B->A)=0!"""
        s = 0.0 if wt_self else (-1.0 if sign_flip else 1.0)
        # 9 strictly odd AA property deltas
        odd = np.column_stack([
            s * X[:, idx["d_hydropathy"]],
            s * X[:, idx["d_volume"]],
            s * X[:, idx["d_charge"]],
            s * X[:, idx["d_polarity"]],
            s * X[:, idx["d_aromatic"]],
            s * X[:, idx["d_helix_prop"]],
            s * X[:, idx["d_sheet_prop"]],
            s * (X[:, idx["to_proline"]] - X[:, idx["from_proline"]]),
            s * (X[:, idx["to_glycine"]] - X[:, idx["from_glycine"]]),
        ])
        # 10 fixed-backbone 3D structural contexts (invariant under A <-> B!)
        ctx = np.column_stack([
            np.ones(len(X), dtype=np.float64),
            X[:, idx["cn_6A"]],
            X[:, idx["cn_8A"]],
            X[:, idx["cn_12A"]],
            X[:, idx["hse_up"]],
            X[:, idx["plddt"]],
            X[:, idx["ss_helix"]],
            X[:, idx["ss_sheet"]],
            X[:, idx["neigh_hydropathy"]],
            X[:, idx["neigh_charge"]],
        ])
        # Outer product of odd deltas × structural contexts -> 90 strictly antisymmetric terms!
        cols = [odd[:, i] * ctx[:, j] for i in range(odd.shape[1]) for j in range(ctx.shape[1])]
        return np.column_stack(cols)

    # Standardize odd basis columns using zero-preserving RMS on train ONLY (preserves exact 0 at A->A!)
    Phi_tr_fwd = _build_odd_potential_basis(X_tr_raw)
    rms = np.sqrt(np.mean(Phi_tr_fwd ** 2, axis=0)) + 1e-8
    Phi_tr_f = Phi_tr_fwd / rms
    Phi_va_f = _build_odd_potential_basis(X_va_raw) / rms
    Phi_te_f = _build_odd_potential_basis(X_te_raw) / rms
    Phi_te_rev = _build_odd_potential_basis(X_te_raw, sign_flip=True) / rms
    Phi_te_self = _build_odd_potential_basis(X_te_raw, wt_self=True) / rms

    # Model 1A: Exact Fixed-Backbone Antisymmetric Potential (zero intercept, zero symmetry error!)
    # Note: for odd basis Phi(-m) = -Phi(m), augmenting (Phi, y) + (-Phi, -y) leaves normal equations invariant
    # while ridge without intercept preserves exact oddness f(A->B) = -f(B->A) and f(A->A) = 0!
    best_alpha, best_va_mse = 10.0, float("inf")
    for alpha in (1.0, 10.0, 50.0, 200.0, 1000.0):
        w = np.linalg.solve(Phi_tr_f.T @ Phi_tr_f + alpha * np.eye(Phi_tr_f.shape[1]), Phi_tr_f.T @ y_tr)
        mse_va = float(np.mean((y_va - Phi_va_f @ w) ** 2))
        if mse_va < best_va_mse:
            best_va_mse, best_alpha = mse_va, alpha
    w_odd = np.linalg.solve(Phi_tr_f.T @ Phi_tr_f + best_alpha * np.eye(Phi_tr_f.shape[1]), Phi_tr_f.T @ y_tr)
    p_odd_va = Phi_va_f @ w_odd
    p_odd_te = Phi_te_f @ w_odd
    p_odd_rev = Phi_te_rev @ w_odd
    p_odd_self = Phi_te_self @ w_odd

    # Model 1B: Exact Zero-Self-Bias Formulation (odd potential + symmetric destabilization cost
    # strictly gated by mutation indicator |ΔAA| > 0 -> exact f(A->A) = 0.000, capturing WT optimality!)
    def _build_even_mutation_terms(X: np.ndarray, *, wt_self: bool = False) -> np.ndarray:
        if wt_self:
            return np.zeros((len(X), 12), dtype=np.float64)
        # All terms strictly vanish when WT == MUT!
        abs_v = X[:, idx["abs_d_volume"]]
        abs_c = X[:, idx["abs_d_charge"]]
        abs_h = np.abs(X[:, idx["d_hydropathy"]])
        abs_p = np.abs(X[:, idx["d_polarity"]])
        mut_ind = ((abs_v + abs_c + abs_h + abs_p) > 1e-9).astype(np.float64)
        # Symmetric BLOSUM penalty relative to WT self-score: always 0 at WT==MUT!
        blos = X[:, idx["blosum62"]]
        cn8 = X[:, idx["cn_8A"]]
        hse = X[:, idx["hse_up"]]
        pld = X[:, idx["plddt"]]
        return np.column_stack([
            mut_ind,
            mut_ind * cn8,
            mut_ind * hse,
            mut_ind * pld,
            mut_ind * hse * pld,
            abs_v,
            abs_v * cn8,
            abs_c * cn8,
            abs_h * hse,
            abs_p * cn8,
            mut_ind * blos,
            mut_ind * blos * hse,
        ])

    E_tr_raw = _build_even_mutation_terms(X_tr_raw)
    e_rms = np.sqrt(np.mean(E_tr_raw ** 2, axis=0)) + 1e-8
    H_tr = np.hstack([Phi_tr_f, E_tr_raw / e_rms])
    H_va = np.hstack([Phi_va_f, _build_even_mutation_terms(X_va_raw) / e_rms])
    H_te = np.hstack([Phi_te_f, _build_even_mutation_terms(X_te_raw) / e_rms])
    H_te_rev = np.hstack([Phi_te_rev, _build_even_mutation_terms(X_te_raw) / e_rms])
    H_te_self = np.hstack([Phi_te_self, _build_even_mutation_terms(X_te_raw, wt_self=True) / e_rms])

    best_a2, best_va2 = 50.0, float("inf")
    for alpha in (5.0, 25.0, 100.0, 400.0):
        w2 = np.linalg.solve(H_tr.T @ H_tr + alpha * np.eye(H_tr.shape[1]), H_tr.T @ y_tr)
        mse2 = float(np.mean((y_va - H_va @ w2) ** 2))
        if mse2 < best_va2:
            best_va2, best_a2 = mse2, alpha
    w_hyb = np.linalg.solve(H_tr.T @ H_tr + best_a2 * np.eye(H_tr.shape[1]), H_tr.T @ y_tr)
    p_hyb_va = H_va @ w_hyb
    p_hyb_te = H_te @ w_hyb
    p_hyb_rev = H_te_rev @ w_hyb
    p_hyb_self = H_te_self @ w_hyb

    # Fit 4-parameter physical variance law strictly on val residuals [1, cn_8A, abs_d_vol, plddt]
    def _fit_phys_sigma(X_v: np.ndarray, err_v: np.ndarray, X_t: np.ndarray) -> np.ndarray:
        Av = np.column_stack([np.ones(len(X_v)), X_v[:, idx["cn_8A"]], X_v[:, idx["abs_d_volume"]], X_v[:, idx["plddt"]]])
        At = np.column_stack([np.ones(len(X_t)), X_t[:, idx["cn_8A"]], X_t[:, idx["abs_d_volume"]], X_t[:, idx["plddt"]]])
        ws, *_ = np.linalg.lstsq(Av, np.abs(err_v), rcond=None)
        return np.maximum(At @ ws, 0.15)

    sig_odd = _fit_phys_sigma(X_va_raw, y_va - p_odd_va, X_te_raw)
    sig_hyb = _fit_phys_sigma(X_va_raw, y_va - p_hyb_va, X_te_raw)

    disj_mask = ~df_test_all["WT_cluster"].astype(str).isin(OVERLAP_CLUSTERS).to_numpy()
    df_disj = df_test_all[disj_mask].reset_index(drop=True)

    out = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "n_train_proteins": int(df_tr["WT_name"].nunique()),
        "n_val_proteins": int(df_va["WT_name"].nunique()),
        "all28": {
            "User_EKI_SAN_40p": eval_per_protein_biophys(
                df_test_all,
                df_test_all["pred_SAN_PureBiophys_ASA"].to_numpy(),
                y_std=df_test_all["std_SAN_PureBiophys_ASA"].to_numpy(),
            ),
            "HASA_Form2C_ExactAntisym_90p": eval_per_protein_biophys(
                df_test_all,
                p_odd_te,
                y_std=sig_odd,
                wt_self_preds=p_odd_self,
                antisym_sum_preds=p_odd_te + p_odd_rev,
            ),
            "HASA_Form2C_ZeroSelfBias_102p": eval_per_protein_biophys(
                df_test_all,
                p_hyb_te,
                y_std=sig_hyb,
                wt_self_preds=p_hyb_self,
                antisym_sum_preds=p_hyb_te + p_hyb_rev,
            ),
        },
        "disj18": {
            "User_EKI_SAN_40p": eval_per_protein_biophys(
                df_disj,
                df_disj["pred_SAN_PureBiophys_ASA"].to_numpy(),
                y_std=df_disj["std_SAN_PureBiophys_ASA"].to_numpy(),
            ),
            "HASA_Form2C_ExactAntisym_90p": eval_per_protein_biophys(
                df_disj,
                p_odd_te[disj_mask],
                y_std=sig_odd[disj_mask],
                wt_self_preds=p_odd_self[disj_mask],
                antisym_sum_preds=(p_odd_te + p_odd_rev)[disj_mask],
            ),
            "HASA_Form2C_ZeroSelfBias_102p": eval_per_protein_biophys(
                df_disj,
                p_hyb_te[disj_mask],
                y_std=sig_hyb[disj_mask],
                wt_self_preds=p_hyb_self[disj_mask],
                antisym_sum_preds=(p_hyb_te + p_hyb_rev)[disj_mask],
            ),
        },
    }
    for split_nm in ("all28", "disj18"):
        print(f"  [{split_nm}] Pure Biophysics Scoreboard:", flush=True)
        for mnm, r in out[split_nm].items():
            print(
                f"    {mnm:30s} | MAE={r['prot_mae']:.4f} | rho={r['prot_rho']:.3f} | CatRes={100*r['cat_resistance']:.2f}% "
                f"| DetAUC={r['det_auroc']:.3f} | StabInv={100*(r['pos_sign_inv'] or 0):.1f}% | Flags={r['overfit_n_flags']} {r['overfit_flags']}",
                flush=True,
            )
    return out


def run_test2_zeroshot_outer_cluster_hasa(
    df_eval: pd.DataFrame,
    *,
    split_label: str,
    catalogue_mode: str,   # "matched_subpillars" | "full_open_catalogue"
    dir_synth_v1_shortcut: SelfAbstractingDirector,
    dir_synth_v2_partialX: SelfAbstractingDirector,
) -> Dict[str, Any]:
    """Strict Nested Outer-Cluster-Disjoint Zero-Shot H-ASA vs. User's `ThermoStack_Grand` EKI.

    For EVERY held-out test cluster `C_test`:
      - ZERO mutations from `C_test` enter `train`, `screen`, `confirm`, or Director!
      - All catalogue tools are opaque-renamed & randomly permuted per fold (`biophys_tool_0..K`).
      - Evaluates `C_hasa_synth_dimless` (trained ONLY on synthetic data, zero protein data,
        zero human hints!), `A_flat_neutral`, `FixedHeuristic`, `JointRefitAll`, plus direct
        references `User_EKI_ThermoStack_Grand` and `User_EKI_SAN_40p`.
    """
    print(f"\n=== TEST 2 ({split_label} / {catalogue_mode}): STRICT ZERO-SHOT OUTER-CLUSTER H-ASA ===", flush=True)
    clusters = sorted(df_eval["WT_cluster"].astype(str).unique().tolist())
    n_tot = len(df_eval)

    # Pre-build deterministic permuted decoy columns strictly outside test labels
    rng_dec = np.random.default_rng(SEED + (17 if catalogue_mode == "matched_subpillars" else 31))
    mpnn_all = df_eval["pred_Published_ThermoMPNN"].to_numpy(dtype=np.float64)
    decoy_perm = mpnn_all[rng_dec.permutation(n_tot)]
    decoy_gauss = rng_dec.normal(-0.7, 0.9, size=n_tot)

    if catalogue_mode == "matched_subpillars":
        # NO ThermoStack_Grand, NO ESM3dG, NO SaProtdG — strictly individual pre-Grand sub-pillars + distractors!
        raw_tools = [
            ("ThermoStack_A2_3D", df_eval["pred_ThermoStack_A2_3D"].to_numpy(dtype=np.float64), df_eval["std_ThermoStack_A2_3D"].to_numpy(dtype=np.float64), 14.0),
            ("ThermoStack_v1", df_eval["pred_ThermoStack_v1"].to_numpy(dtype=np.float64), None, 12.0),
            ("ThermoStack_v3", df_eval["pred_ThermoStack_v3"].to_numpy(dtype=np.float64), None, 12.0),
            ("ThermoMPNN", mpnn_all, None, 12.0),
            ("SAN_40p", df_eval["pred_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64), df_eval["std_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64), 8.0),
            ("MGnify_FiniteDiff", df_eval["pred_MGnify_AbsDG_FiniteDiff"].to_numpy(dtype=np.float64), None, 10.0),
            ("ProteinDPO", df_eval["pred_Published_ProteinDPO"].to_numpy(dtype=np.float64), None, 10.0),
            ("Decoy_Permuted", decoy_perm, None, 10.0),
            ("Decoy_Gaussian", decoy_gauss, None, 10.0),
        ]
    elif catalogue_mode == "full_open_catalogue":
        # Full open lab + foundation catalogue (still NO ThermoStack_Grand cheat!) + distractors/decoys!
        raw_tools = [
            ("ThermoStack_A2_3D", df_eval["pred_ThermoStack_A2_3D"].to_numpy(dtype=np.float64), df_eval["std_ThermoStack_A2_3D"].to_numpy(dtype=np.float64), 14.0),
            ("ThermoStack_v1", df_eval["pred_ThermoStack_v1"].to_numpy(dtype=np.float64), None, 12.0),
            ("ThermoStack_v3", df_eval["pred_ThermoStack_v3"].to_numpy(dtype=np.float64), None, 12.0),
            ("ESM3dG_1.4B", df_eval["pred_Published_ESM3dG"].to_numpy(dtype=np.float64), None, 16.0),
            ("SaProtdG_650M", df_eval["pred_Published_SaProtdG"].to_numpy(dtype=np.float64), None, 16.0),
            ("ThermoMPNN", mpnn_all, None, 12.0),
            ("SAN_40p", df_eval["pred_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64), df_eval["std_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64), 8.0),
            ("MGnify_FiniteDiff", df_eval["pred_MGnify_AbsDG_FiniteDiff"].to_numpy(dtype=np.float64), None, 10.0),
            ("ProteinDPO", df_eval["pred_Published_ProteinDPO"].to_numpy(dtype=np.float64), None, 10.0),
            ("Decoy_Permuted", decoy_perm, None, 10.0),
            ("Decoy_Gaussian", decoy_gauss, None, 10.0),
        ]
    else:
        raise ValueError(catalogue_mode)

    X_local_raw = df_eval[["cn_8A", "d_volume", "d_hydropathy", "plddt"]].to_numpy(dtype=np.float64)
    y_all = df_eval["y_true"].to_numpy(dtype=np.float64)
    c_arr = df_eval["WT_cluster"].astype(str).to_numpy()
    ts_grand_std = df_eval["std_ThermoStack_Grand"].to_numpy(dtype=np.float64)
    san_std = df_eval["std_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)

    arms = ["C_hasa_synth_v1_shortcut", "C_hasa_synth_v2_partialX", "A_flat_neutral", "FixedHeuristic", "JointRefitAll"]
    oof_preds: Dict[str, np.ndarray] = {a: np.zeros(n_tot, dtype=np.float64) for a in arms}
    oof_stds: Dict[str, np.ndarray] = {a: np.zeros(n_tot, dtype=np.float64) for a in arms}
    arm_costs: Dict[str, List[float]] = {a: [] for a in arms}
    arm_actions: Dict[str, List[List[str]]] = {a: [] for a in arms}
    arm_champions: Dict[str, List[str]] = {a: [] for a in arms}

    for f_idx, test_cl in enumerate(clusters):
        te_mask = c_arr == test_cl
        other_cls = [cl for cl in clusters if cl != test_cl]
        # Deterministic cluster-level split of remaining clusters: 33% train (for 4-feat local X), 42% screen, 25% confirm
        rng_f = np.random.default_rng(SEED + 400 + f_idx)
        perm_cls = list(rng_f.permutation(other_cls))
        n_oth = len(perm_cls)
        n_tr_c = max(2, n_oth // 3)
        n_sc_c = max(2, (n_oth - n_tr_c) * 3 // 5)
        tr_cls = set(perm_cls[:n_tr_c])
        sc_cls = set(perm_cls[n_tr_c:n_tr_c + n_sc_c])
        cf_cls = set(perm_cls[n_tr_c + n_sc_c:])

        tr_m = np.isin(c_arr, list(tr_cls))
        sc_m = np.isin(c_arr, list(sc_cls))
        cf_m = np.isin(c_arr, list(cf_cls))
        assert not (np.any(tr_m & te_mask) or np.any(sc_m & te_mask) or np.any(cf_m & te_mask))

        # Standardize local X strictly on train clusters
        mu_x = np.mean(X_local_raw[tr_m], axis=0)
        sd_x = np.std(X_local_raw[tr_m], axis=0) + 1e-8
        X_std = (X_local_raw - mu_x) / sd_x

        Xtr, Xsc, Xcf, Xte = (
            np.ascontiguousarray(X_std[tr_m]),
            np.ascontiguousarray(X_std[sc_m]),
            np.ascontiguousarray(X_std[cf_m]),
            np.ascontiguousarray(X_std[te_mask]),
        )
        ytr, ysc, ycf, yte = y_all[tr_m], y_all[sc_m], y_all[cf_m], y_all[te_mask]

        # Opaque-renamed, randomly permuted external tool catalogue for this fold!
        tool_perm = rng_f.permutation(len(raw_tools))
        E_mat = np.column_stack([raw_tools[idx_t][1] for idx_t in tool_perm])
        lookup = {
            Xtr.tobytes(): E_mat[tr_m],
            Xsc.tobytes(): E_mat[sc_m],
            Xcf.tobytes(): E_mat[cf_m],
            Xte.tobytes(): E_mat[te_mask],
        }
        pillars: List[ExternalEKIPillar] = []
        for pos, idx_t in enumerate(tool_perm):
            _, _, _, sbits = raw_tools[idx_t]
            nm = f"biophys_tool_{pos}"

            def _mk(c_i: int):
                def _fn(X_in: np.ndarray) -> np.ndarray:
                    return lookup[np.ascontiguousarray(X_in, dtype=np.float64).tobytes()][:, c_i]
                return _fn

            pillars.append(ExternalEKIPillar(name=nm, predictor_fn=_mk(pos), n_params=4, struct_bits=sbits))

        task = TaskBundle(
            task_id=f"{split_label}_{catalogue_mode}_cl{test_cl}",
            family=catalogue_mode,
            X_train=Xtr, y_train=ytr,
            X_screen=Xsc, y_screen=ysc,
            X_confirm=Xcf, y_confirm=ycf,
            X_test=Xte, y_test=yte,
            catalogue=pillars,
        )

        # Calibrate physical + ensemble sigma strictly on screen clusters (zero test leakage!)
        A_sig_sc = np.column_stack([np.ones(int(np.sum(sc_m))), X_local_raw[sc_m, 0], X_local_raw[sc_m, 1], X_local_raw[sc_m, 3], ts_grand_std[sc_m]])
        A_sig_te = np.column_stack([np.ones(int(np.sum(te_mask))), X_local_raw[te_mask, 0], X_local_raw[te_mask, 1], X_local_raw[te_mask, 3], ts_grand_std[te_mask]])

        for arm in arms:
            eff_arm = "C_hasa_neutral" if arm.startswith("C_hasa_") else arm
            use_dir = (
                dir_synth_v1_shortcut if arm == "C_hasa_synth_v1_shortcut"
                else (dir_synth_v2_partialX if arm == "C_hasa_synth_v2_partialX" else None)
            )
            pred_te, pred_sc, out = _run_arm_and_return_preds(
                task,
                arm=eff_arm,
                director=use_dir,
                seed=SEED + 1000 + f_idx,
            )
            oof_preds[arm][te_mask] = pred_te
            # Fit physical + spread uncertainty sigma strictly on screen residuals
            w_s, *_ = np.linalg.lstsq(A_sig_sc, np.abs(ysc - pred_sc), rcond=None)
            oof_stds[arm][te_mask] = np.maximum(A_sig_te @ w_s, 0.15)
            arm_costs[arm].append(out.total_action_cost)
            arm_actions[arm].append(out.actions_taken)
            arm_champions[arm].append(out.champion_name)

    # Evaluate every arm + user EKI references strictly zero-shot!
    scoreboard: Dict[str, Any] = {
        "User_EKI_SAN_40p": eval_per_protein_biophys(df_eval, df_eval["pred_SAN_PureBiophys_ASA"].to_numpy(), y_std=san_std),
        "User_EKI_ThermoStack_A2_3D": eval_per_protein_biophys(df_eval, df_eval["pred_ThermoStack_A2_3D"].to_numpy(), y_std=df_eval["std_ThermoStack_A2_3D"].to_numpy()),
        "User_EKI_ThermoStack_Grand": eval_per_protein_biophys(df_eval, df_eval["pred_ThermoStack_Grand"].to_numpy(), y_std=ts_grand_std),
        "Published_ESM3dG_1.4B": eval_per_protein_biophys(df_eval, df_eval["pred_Published_ESM3dG"].to_numpy(), y_std=None),
    }
    for arm in arms:
        ev = eval_per_protein_biophys(df_eval, oof_preds[arm], y_std=oof_stds[arm])
        ev["mean_action_cost"] = round(float(np.mean(arm_costs[arm])), 3)
        ev["sample_actions_fold0"] = arm_actions[arm][0]
        scoreboard[arm] = ev

    # Paired per-protein bootstrap 95% CIs vs. User's ThermoStack_Grand EKI!
    prots_sorted = sorted(scoreboard["User_EKI_ThermoStack_Grand"]["per_prot_mae"].keys())
    ts_pmaes = np.array([scoreboard["User_EKI_ThermoStack_Grand"]["per_prot_mae"][p] for p in prots_sorted])
    contrasts = {}
    for arm in arms:
        arm_pmaes = np.array([scoreboard[arm]["per_prot_mae"][p] for p in prots_sorted])
        # Positive diff = arm has LOWER MAE than User's ThermoStack_Grand EKI!
        contrasts[f"prot_mae_ThermoStackGrand_minus_{arm}"] = paired_contrast(ts_pmaes, arm_pmaes, seed=42)

    for nm, r in scoreboard.items():
        print(
            f"  {nm:28s} | ProtMAE={r['prot_mae']:.4f} | rho={r['prot_rho']:.3f} | CatRes={100*r['cat_resistance']:.2f}% "
            f"| DetAUC={r['det_auroc']:.3f} | NLL={r['nll_bits']:.3f}b | Flags={r['overfit_n_flags']} {r['overfit_flags']}",
            flush=True,
        )
    c_main = contrasts["prot_mae_ThermoStackGrand_minus_C_hasa_synth_v2_partialX"]
    print(
        f"  --> Paired per-protein ΔMAE (ThermoStack_Grand − H-ASA_v2): {c_main['mean_diff']:+.4f} ± {c_main['se']:.4f} "
        f"kcal/mol, 95% CI [{c_main['ci95_lo']:+.4f}, {c_main['ci95_hi']:+.4f}], H-ASA wins {100*c_main['frac_positive']:.1f}% of proteins!",
        flush=True,
    )
    return {
        "n_clusters": len(clusters),
        "scoreboard": scoreboard,
        "paired_vs_thermostack_grand": contrasts,
    }


def _run_arm_and_return_preds(
    task: TaskBundle,
    *,
    arm: str,
    director: Optional[SelfAbstractingDirector],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Any]:
    """Run `run_policy_arm` cleanly and also capture exact frozen `(pred_test, pred_screen)`."""
    # Capture via a tiny non-invasive wrapper on the returned champion using the exact same deterministic seed
    # Better: capture inside `_evaluate_frozen_on_test`? Even cleaner: monkeypatch-free!
    # We temporarily pass a lightweight wrapper around task.X_test? No, just import `san.hasa.recursive_runner`
    # and call a thin capture hook — cleanest possible way is recording `last_prop`!
    import san.hasa.recursive_runner as rr

    captured: Dict[str, Any] = {}
    orig_eval = rr._evaluate_frozen_on_test

    def _cap_eval(t, prop, cat_thr):
        res = orig_eval(t, prop, cat_thr)
        captured["prop"] = prop
        return res

    rr._evaluate_frozen_on_test = _cap_eval
    try:
        out = run_policy_arm(
            task,
            arm=arm,
            budget_units=BUDGET_UNITS,
            cost_weight=COST_WEIGHT,
            cat_threshold=CAT_THRESHOLD,
            director=director,
            normalize_by_target_std=True,
            seed=seed,
        )
    finally:
        rr._evaluate_frozen_on_test = orig_eval

    prop = captured["prop"]
    p_te = np.asarray(prop.predictor_fn(task.X_test), dtype=np.float64).ravel() if prop.predictor_fn is not None else np.full(len(task.y_test), float(np.mean(task.y_train)))
    p_sc = np.asarray(prop.pred_screen, dtype=np.float64).ravel()
    return p_te, p_sc, out


def main() -> None:
    t0 = time.perf_counter()
    print("=== STRICT ZERO-SHOT REAL BIOPHYSICS BENCHMARK: H-ASA VS. USER EKI ===", flush=True)
    df_all = pd.read_parquet(PARQUET_ALL)
    df_disj = df_all[~df_all["WT_cluster"].astype(str).isin(OVERLAP_CLUSTERS)].reset_index(drop=True)

    # 0a. Train Synthetic Director v1 (5 original families — honest negative baseline!)
    print("\n[0/3] Training TWO dimensionless synthetic-only Directors (ZERO protein data)...", flush=True)
    synth_fams_v1 = ["local_nonlinear", "hidden_external_Z", "pure_noise_stop", "formulation_warp", "coupled_local_plus_ext"]
    synth_tasks_v1 = [make_synthetic_task(fam, SEED + 200 * fi + k, tool_prefix="synth_tool") for fi, fam in enumerate(synth_fams_v1) for k in range(12)]
    exps_v1 = collect_director_training_experience(
        synth_tasks_v1, budget_units=BUDGET_UNITS, cost_weight=COST_WEIGHT, cat_threshold=CAT_THRESHOLD,
        normalize_by_target_std=True, seed=SEED,
    )
    dir_v1 = SelfAbstractingDirector(kraft_alpha=0.05, max_terms_per_rule=5, stop_safety_margin=0.005, use_hint_feature=False, seed=SEED)
    for e in exps_v1:
        dir_v1.log_experience(e)
    dir_v1.fit_and_self_abstract(n_adversarial_rounds=3)
    dir_v1.freeze()

    # 0b. Train Synthetic Director v2 (+ `partial_X_plus_ext` removing the R^2(X)=0 shortcut — STILL ZERO protein data!)
    synth_fams_v2 = synth_fams_v1 + ["partial_X_plus_ext"]
    synth_tasks_v2 = synth_tasks_v1 + [make_synthetic_task("partial_X_plus_ext", SEED + 200 * 5 + k, tool_prefix="synth_tool") for k in range(24)]
    exps_v2 = collect_director_training_experience(
        synth_tasks_v2, budget_units=BUDGET_UNITS, cost_weight=COST_WEIGHT, cat_threshold=CAT_THRESHOLD,
        normalize_by_target_std=True, seed=SEED + 7,
    )
    dir_v2 = SelfAbstractingDirector(kraft_alpha=0.05, max_terms_per_rule=5, stop_safety_margin=0.005, use_hint_feature=False, seed=SEED + 7)
    for e in exps_v2:
        dir_v2.log_experience(e)
    dir_v2.fit_and_self_abstract(n_adversarial_rounds=3)
    dir_v2.freeze()
    print(f"      Frozen v1 ({dir_v1.total_description_bits():.1f}b) & v2_partialX ({dir_v2.total_description_bits():.1f}b, ZERO protein data).", flush=True)

    # 1. Test 1: Pure Biophysics (zero pretrained models) vs User's 40p SAN EKI
    res_t1 = run_test1_pure_biophysics_antisym(df_all)

    # 2. Test 2A & 2B: Strict Zero-Shot Outer-Cluster-Disjoint H-ASA vs User's ThermoStack_Grand EKI
    res_t2a_disj = run_test2_zeroshot_outer_cluster_hasa(df_disj, split_label="Disj18", catalogue_mode="matched_subpillars", dir_synth_v1_shortcut=dir_v1, dir_synth_v2_partialX=dir_v2)
    res_t2b_disj = run_test2_zeroshot_outer_cluster_hasa(df_disj, split_label="Disj18", catalogue_mode="full_open_catalogue", dir_synth_v1_shortcut=dir_v1, dir_synth_v2_partialX=dir_v2)
    res_t2a_all = run_test2_zeroshot_outer_cluster_hasa(df_all, split_label="All28", catalogue_mode="matched_subpillars", dir_synth_v1_shortcut=dir_v1, dir_synth_v2_partialX=dir_v2)
    res_t2b_all = run_test2_zeroshot_outer_cluster_hasa(df_all, split_label="All28", catalogue_mode="full_open_catalogue", dir_synth_v1_shortcut=dir_v1, dir_synth_v2_partialX=dir_v2)

    payload = {
        "config": {
            "seed": SEED,
            "budget_units": BUDGET_UNITS,
            "cost_weight_dimensionless": COST_WEIGHT,
            "cat_threshold": CAT_THRESHOLD,
            "wall_seconds_total": round(time.perf_counter() - t0, 2),
        },
        "dimensionless_synthetic_director_v1": dir_v1.summary_dict(),
        "dimensionless_synthetic_director_v2_partialX": dir_v2.summary_dict(),
        "test1_pure_biophysics_vs_san40p": res_t1,
        "test2a_disj18_matched_subpillars": res_t2a_disj,
        "test2b_disj18_full_open_catalogue": res_t2b_disj,
        "test2a_all28_matched_subpillars": res_t2a_all,
        "test2b_all28_full_open_catalogue": res_t2b_all,
    }
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete biophysics comparison -> {RESULTS_OUT} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
