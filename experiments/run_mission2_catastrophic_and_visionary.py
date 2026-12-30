"""Mission 2 Add-On — Standardized Catastrophic-Error Resistance Audit & `san.visionary` Benchmark.

1. Computes the complete AGENTS.md catastrophic-error resistance vector across ALL 13 MegaScale models
   plus all 4 published + SAN LOCO orthogonal ensembles:
     - cat_resistance_2kcal (1 - Pr(|e| > 2.0 kcal/mol))
     - per_protein_cat_resistance_mean & per_protein_cat_resistance_min (worst unseen protein!)
     - cat_mean_severity_kcal (E[|e| | |e| > 2.0])
     - q99_err_kcal
     - cat_detection_auroc (AUROC of predicted sigma flagging |e| > 2.0 before seeing labels!)
     - stratum catastrophic resistance (buried core CN>=10, strong destabilizing ddG<=-1.5, surface CN<=5)

2. Tests `san.visionary` (Visionary Creativity) honestly head-to-head on the exact zero-leakage MegaScale
   28-protein split (<= 26.6% global seq-id, strictly cluster-disjoint train/val_screen/val_confirm/test):
     - Arm 0: SAN_PureBiophys_ASA (control, no visionary)
     - Arm 1: SAN_Visionary_Declarative (`VisionaryAdviser` + `AdviceDeviationAdviser` on stall in `SANSession`)
     - Arm 2: SAN_Visionary_Escape_Continuous (`PriorEffortField` + `VisionaryEscapeSolver` + `VisionaryDestructor`
              firing sparse s=3 beyond-horizon vMF cone & Warp-11 oblique biophysical jumps, strictly Kraft-gated
              on the untouched 8-cluster val_confirm split!)
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial_self_abstractor.protein_dms.zero_shot_stability_asa import (
    BiophysicalStabilityAdviser,
    FEATURE_NAMES_3D,
    evaluate_per_protein_stability,
    extract_pdb_structure_features,
    featurize_megascale_rows,
    predict_heteroscedastic_ensemble,
    train_heteroscedastic_net,
)
from experiments.run_mission2_protein_stability import (
    fit_heteroscedastic_calibrator,
    fit_ridge_closed_form,
    format_san_rules,
    predict_heteroscedastic_calibrator,
    rms_scale_fit,
)
from san.advisers import (
    AdviserBudget,
    AlgorithmicAdviser,
    CPSATCombinatorialAdviser,
    CompositeAdviser,
)
from san.session import SANSession, SessionBudget
from san.session.engine import _gaussian_profile_nll_bits, make_feature_spec
from san.visionary import (
    AdviceDeviationAdviser,
    PriorEffortField,
    VisionaryAdviser,
    VisionaryDestructor,
    VisionaryEscapeSolver,
)

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
RESULTS_DIR = REPO_ROOT / "results"


def compute_catastrophic_resistance_scoreboard() -> Dict[str, Any]:
    print("=" * 76)
    print("PART 1 — Standardized Catastrophic-Error Resistance Audit (28 Unseen Proteins)")
    print("=" * 76)
    pq = DATA_DIR / "mission2_test_predictions.parquet"
    df = pd.read_parquet(pq)
    y = df["y_true"].to_numpy(dtype=np.float64)
    wtn = df["WT_name"].to_numpy()
    cl = df["WT_cluster"].to_numpy()
    cn8 = df["cn_8A"].to_numpy(dtype=np.float64)
    uniq_cl = sorted(set(cl.tolist()))
    p_san = df["pred_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)
    s_san = df["std_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)

    models_list = [
        "Baseline_Mean",
        "MGnify_AbsDG_FiniteDiff",
        "H0_SeqOnly_Linear",
        "H1_Linear_3D",
        "SAN_Autonomous_ASA",
        "SAN_PureBiophys_ASA",
        "f_BB_NoASA",
        "SAN_ASA_Guided_NN",
        "SAN_ASA_Plus_MGnify",
        "Published_ProteinDPO",
        "Published_ThermoMPNN",
        "Published_SaProtdG",
        "Published_ESM3dG",
    ]
    board: Dict[str, Any] = {}

    def _pack(ev: Dict[str, Any]) -> Dict[str, Any]:
        st = ev["strata"]
        return {
            "prot_mae": round(ev["per_protein_mae_mean"], 4),
            "prot_rho": round(ev["per_protein_rho_mean"], 4),
            "cat_rate_2kcal": round(ev["cat_rate_2kcal"], 4),
            "cat_resistance_2kcal": round(ev["cat_resistance_2kcal"], 4),
            "per_prot_cat_res_mean": round(ev["per_protein_cat_resistance_mean"], 4),
            "per_prot_cat_res_min": round(ev["per_protein_cat_resistance_min"], 4),
            "cat_mean_severity_kcal": round(ev["cat_mean_severity_kcal"], 4),
            "q99_err_kcal": round(ev["q99_err_kcal"], 4),
            "cat_detection_auroc": round(ev["cat_detection_auroc"], 4),
            "core_cat_resistance": round(st.get("cat_resistance_buried_core", 0.0), 4),
            "core_cat_severity": round(st.get("cat_severity_buried_core", 0.0), 4),
            "destab_cat_resistance": round(st.get("cat_resistance_strong_destab", 0.0), 4),
            "surf_cat_resistance": round(st.get("cat_resistance_surface", 0.0), 4),
        }

    for nm in models_list:
        yp = df[f"pred_{nm}"].to_numpy(dtype=np.float64)
        ys = df[f"std_{nm}"].to_numpy(dtype=np.float64) if f"std_{nm}" in df.columns else None
        ev = evaluate_per_protein_stability(wtn, y, yp, y_std=ys, cn_8A=cn8)
        board[nm] = _pack(ev)
        r = board[nm]
        print(
            f"  {nm:25s} | CatRes={100*r['cat_resistance_2kcal']:5.2f}% (minProt={100*r['per_prot_cat_res_min']:5.1f}%) "
            f"| Sev={r['cat_mean_severity_kcal']:.2f} | q99={r['q99_err_kcal']:.2f} | DetAUROC={r['cat_detection_auroc']:.3f} "
            f"| CoreRes={100*r['core_cat_resistance']:5.1f}% | DestabRes={100*r['destab_cat_resistance']:5.1f}%"
        )

    # Also evaluate strict LOCO Published + 40p SAN (with SAN physical sigma for catastrophic detection!)
    loco_board: Dict[str, Any] = {}
    for col_k, label in [
        ("Published_ProteinDPO", "ProteinDPO+SAN40"),
        ("Published_ThermoMPNN", "ThermoMPNN+SAN40"),
        ("Published_SaProtdG", "SaProtdG+SAN40"),
        ("Published_ESM3dG", "ESM3dG+SAN40"),
    ]:
        p_pub = df[f"pred_{col_k}"].to_numpy(dtype=np.float64)
        p_blend = np.zeros(len(y), dtype=np.float64)
        s_blend = np.zeros(len(y), dtype=np.float64)
        for hold_c in uniq_cl:
            m_te = cl == hold_c
            m_tr = ~m_te
            A_tr = np.column_stack([p_pub[m_tr], p_san[m_tr], np.ones(np.sum(m_tr))])
            A_te = np.column_stack([p_pub[m_te], p_san[m_te], np.ones(np.sum(m_te))])
            w, *_ = np.linalg.lstsq(A_tr, y[m_tr], rcond=None)
            p_blend[m_te] = A_te @ w
            sc = math.sqrt(float(np.mean(((y[m_tr] - A_tr @ w) / np.maximum(s_san[m_tr], 1e-3)) ** 2)))
            s_blend[m_te] = sc * s_san[m_te]
        ev_b = evaluate_per_protein_stability(wtn, y, p_blend, y_std=s_blend, cn_8A=cn8)
        loco_board[label] = _pack(ev_b)
        r = loco_board[label]
        print(
            f"  {label:25s} | CatRes={100*r['cat_resistance_2kcal']:5.2f}% (minProt={100*r['per_prot_cat_res_min']:5.1f}%) "
            f"| Sev={r['cat_mean_severity_kcal']:.2f} | q99={r['q99_err_kcal']:.2f} | DetAUROC={r['cat_detection_auroc']:.3f} "
            f"| CoreRes={100*r['core_cat_resistance']:5.1f}% | DestabRes={100*r['destab_cat_resistance']:5.1f}%"
        )

    return {"standalone": board, "loco_blends_with_san40": loco_board}


def run_visionary_megascale_experiment() -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("PART 2 — Testing `san.visionary` (Visionary Creativity) on MegaScale Zero-Shot ΔΔG")
    print("=" * 76)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Reconstruct the EXACT same leakage-audited MegaScale split (seed=2026)
    dfs = [pd.read_parquet(DATA_DIR / f"megascale_{s}0.parquet") for s in ["train", "val", "test"]]
    ms = pd.concat(dfs, ignore_index=True)
    fig3 = pd.read_csv(DATA_DIR / "published_preds/figures/fig3__megascale_point_mutants_predictions.csv")

    pdb_dir = DATA_DIR / "megascale_pdbs/AlphaFold_model_PDBs"
    pdb_files = {os.path.basename(p): p for p in glob.glob(str(pdb_dir / "*.pdb"))}
    pdb_cache, wt_cluster_map = {}, {}
    for wtn, g in ms.groupby("WT_name"):
        p = pdb_files.get(wtn) or pdb_files.get(wtn.replace("|", ":")) or pdb_files.get(wtn.replace(":", "|"))
        if p is not None:
            pdb_cache[wtn] = extract_pdb_structure_features(p)
            wt_cluster_map[wtn] = str(g["WT_cluster"].iloc[0])

    seq_to_wt = {st["seq"]: (wtn, wt_cluster_map[wtn]) for wtn, st in pdb_cache.items()}
    fig3["WT_name"] = fig3["wt_seq"].map(lambda s: seq_to_wt[s][0])
    fig3["WT_cluster"] = fig3["wt_seq"].map(lambda s: seq_to_wt[s][1])
    ms["wt_seq"] = ms["WT_name"].map(lambda w: pdb_cache[w]["seq"])

    test_df = fig3.merge(
        ms[["WT_name", "WT_cluster", "wt_seq", "aa_seq", "mut_type", "ddG_ML"]],
        on=["WT_name", "WT_cluster", "wt_seq", "aa_seq"],
        how="inner",
    ).drop_duplicates(subset=["WT_name", "mut_type"]).reset_index(drop=True)

    test_wts = set(test_df["WT_name"].unique())
    test_clusters = set(test_df["WT_cluster"].unique())
    test_seqs = [pdb_cache[w]["seq"] for w in sorted(test_wts)]

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5

    seq_leaked_clusters = set()
    for wtn, st in pdb_cache.items():
        cl = wt_cluster_map[wtn]
        if cl in test_clusters:
            continue
        s1 = st["seq"]
        if max(aligner.score(s1, s2) / max(len(s1), len(s2)) for s2 in test_seqs) > 0.30:
            seq_leaked_clusters.add(cl)

    excluded = test_clusters | seq_leaked_clusters
    clean_wts = sorted([w for w in pdb_cache if wt_cluster_map[w] not in excluded])
    clean_clusters = sorted(set(wt_cluster_map[w] for w in clean_wts))
    perm_cl = np.random.default_rng(2026).permutation(clean_clusters)
    n_val_cl = max(12, int(round(0.25 * len(clean_clusters))))
    val_clusters = set(perm_cl[:n_val_cl].tolist())
    train_clusters = set(perm_cl[n_val_cl:].tolist())

    pool_df = ms[ms["WT_name"].isin(clean_wts)].copy().reset_index(drop=True)
    train_df = pool_df[pool_df["WT_cluster"].isin(train_clusters)].reset_index(drop=True)
    val_df = pool_df[pool_df["WT_cluster"].isin(val_clusters)].reset_index(drop=True)

    X_tr_raw, X_tr_aa, ok_tr = featurize_megascale_rows(train_df["WT_name"].tolist(), train_df["mut_type"].tolist(), pdb_cache)
    X_va_raw, X_va_aa, ok_va = featurize_megascale_rows(val_df["WT_name"].tolist(), val_df["mut_type"].tolist(), pdb_cache)
    X_te_raw, X_te_aa, ok_te = featurize_megascale_rows(test_df["WT_name"].tolist(), test_df["mut_type"].tolist(), pdb_cache)

    train_df, val_df, test_df = train_df[ok_tr].reset_index(drop=True), val_df[ok_va].reset_index(drop=True), test_df[ok_te].reset_index(drop=True)
    X_tr_raw, X_va_raw, X_te_raw = X_tr_raw[ok_tr], X_va_raw[ok_va], X_te_raw[ok_te]
    X_tr_aa, X_va_aa, X_te_aa = X_tr_aa[ok_tr], X_va_aa[ok_va], X_te_aa[ok_te]
    y_tr = train_df["ddG_ML"].to_numpy(dtype=np.float64)
    y_va = val_df["ddG_ML"].to_numpy(dtype=np.float64)
    y_te = test_df["ddG_ML"].to_numpy(dtype=np.float64)
    wt_te = test_df["WT_name"].tolist()
    cn8_te = X_te_raw[:, FEATURE_NAMES_3D.index("cn_8A")]
    val_cluster_arr = val_df["WT_cluster"].to_numpy()

    rms_sc = rms_scale_fit(X_tr_raw)
    X_tr, X_va, X_te = X_tr_raw / rms_sc, X_va_raw / rms_sc, X_te_raw / rms_sc
    cal_idx = [FEATURE_NAMES_3D.index(k) for k in ("cn_8A", "abs_d_volume", "plddt")]
    init_h1 = [make_feature_spec("linear", [j], origin="base_h1") for j in range(X_tr.shape[1])]

    # Train r_BB residual critic once on H1 residuals (identical to primary benchmark!)
    w_l3, b_l3 = fit_ridge_closed_form(X_tr, y_tr, alpha=5.0)
    r_lin_tr = y_tr - (X_tr @ w_l3 + b_l3)
    r_lin_va = y_va - (X_va @ w_l3 + b_l3)
    X_nn_tr = np.concatenate([X_tr, X_tr_aa], axis=1)
    X_nn_va = np.concatenate([X_va, X_va_aa], axis=1)
    rbb_nets = [train_heteroscedastic_net(X_nn_tr, r_lin_tr, X_nn_va, r_lin_va, hidden=128, epochs=18, seed=100 + s, device=device)[0] for s in range(2)]
    rbb_tr, _ = predict_heteroscedastic_ensemble(rbb_nets, X_nn_tr, device=device)

    def _eval_and_print(name: str, p_tr: np.ndarray, p_va: np.ndarray, p_te: np.ndarray, n_params: int, wall_s: float, extra: Dict[str, Any]) -> Dict[str, Any]:
        cp, csc, _ = fit_heteroscedastic_calibrator(X_tr_raw, y_tr - p_tr, X_va_raw, y_va - p_va, cal_idx)
        std_te = predict_heteroscedastic_calibrator(X_te_raw, cal_idx, cp, csc)
        ev = evaluate_per_protein_stability(wt_te, y_te, p_te, y_std=std_te, cn_8A=cn8_te)
        rec = {
            "per_protein_mae": round(ev["per_protein_mae_mean"], 4),
            "per_protein_rho": round(ev["per_protein_rho_mean"], 4),
            "overall_r": round(ev["overall_r"], 4),
            "cat_rate_2kcal": round(ev["cat_rate_2kcal"], 4),
            "cat_resistance_2kcal": round(ev["cat_resistance_2kcal"], 4),
            "per_prot_cat_res_min": round(ev["per_protein_cat_resistance_min"], 4),
            "cat_mean_severity_kcal": round(ev["cat_mean_severity_kcal"], 4),
            "cat_detection_auroc": round(ev["cat_detection_auroc"], 4),
            "q99_err_kcal": round(ev["q99_err_kcal"], 4),
            "cov90": round(ev["cov90"], 4),
            "nll_bits": round(ev["nll_bits"], 4),
            "unc_error_spearman": round(ev["unc_error_spearman"], 4),
            "core_mae": round(ev["strata"]["mae_buried_core"], 4),
            "core_cat_res": round(ev["strata"]["cat_resistance_buried_core"], 4),
            "n_params": n_params,
            "wall_seconds": round(wall_s, 2),
            **extra,
        }
        print(
            f"  {name:32s} | protMAE={rec['per_protein_mae']:.4f} | protRho={rec['per_protein_rho']:.4f} "
            f"| allR={rec['overall_r']:.4f} | CatRes={100*rec['cat_resistance_2kcal']:.2f}% (Sev={rec['cat_mean_severity_kcal']:.2f}) "
            f"| NLL={rec['nll_bits']:.2f}b | params={n_params}"
        )
        return rec

    out_arms: Dict[str, Any] = {}

    # --- Arm 0: Control (`SAN_PureBiophys_ASA`, NO visionary) ---
    t0 = time.perf_counter()
    bio_adv0 = BiophysicalStabilityAdviser(FEATURE_NAMES_3D, X_train=X_tr, rbb_train_pred=rbb_tr)
    san_ctrl = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=CompositeAdviser([bio_adv0, AlgorithmicAdviser(max_proposals=4), CPSATCombinatorialAdviser(max_select=3, max_total_bits=28.0, disjoint_indices=False)]),
        val_groups=val_cluster_arr,
        feature_names=FEATURE_NAMES_3D,
        initial_features=init_h1,
        strategy={"interaction_order": 2, "enable_hinge_pairs": True, "pair_corr_floor": 0.03, "ridge_alpha": 5.0, "max_candidates": 26, "max_accept_per_round": 1, "max_stall_rounds": 4},
        budget=SessionBudget(max_rounds=22, max_total_candidates=800, adviser_budget=AdviserBudget(max_calls=120, max_cost_usd=0.0)),
        seed=2026,
    )
    san_ctrl.run()
    dt_ctrl = time.perf_counter() - t0
    p_c_tr, p_c_va, p_c_te = san_ctrl.predict(X_tr).mean, san_ctrl.predict(X_va).mean, san_ctrl.predict(X_te).mean
    ctrl_rules = [r for r in format_san_rules(san_ctrl, FEATURE_NAMES_3D) if r["kind"] != "linear"]
    out_arms["Arm0_SAN_PureBiophys_Control"] = _eval_and_print(
        "Arm0_SAN_PureBiophys_Control", p_c_tr, p_c_va, p_c_te, len(san_ctrl.active_features) + 6, dt_ctrl,
        {"n_nonlinear_rules": len(ctrl_rules), "rounds_run": san_ctrl.round_idx, "nonlinear_rules": ctrl_rules},
    )

    # --- Arm 1: Declarative `san.visionary` (`VisionaryAdviser` + `AdviceDeviationAdviser` on stall!) ---
    t0 = time.perf_counter()
    bio_adv1 = BiophysicalStabilityAdviser(FEATURE_NAMES_3D, X_train=X_tr, rbb_train_pred=rbb_tr)
    dev_adv = AdviceDeviationAdviser(bio_adv1, deviation_mode="lazy_on_stall", seed=2026)
    vis_adv = VisionaryAdviser(only_on_stall=True, n_proposals=6, seed=2026, name="visionary_warp11")
    san_vis = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=CompositeAdviser([dev_adv, vis_adv, AlgorithmicAdviser(max_proposals=4), CPSATCombinatorialAdviser(max_select=3, max_total_bits=28.0, disjoint_indices=False)]),
        val_groups=val_cluster_arr,
        feature_names=FEATURE_NAMES_3D,
        initial_features=init_h1,
        strategy={"interaction_order": 2, "enable_hinge_pairs": True, "pair_corr_floor": 0.03, "ridge_alpha": 5.0, "max_candidates": 32, "max_accept_per_round": 1, "max_stall_rounds": 6},
        budget=SessionBudget(max_rounds=28, max_total_candidates=1100, adviser_budget=AdviserBudget(max_calls=200, max_cost_usd=0.0)),
        seed=2026,
    )
    san_vis.run()
    dt_vis = time.perf_counter() - t0
    p_v_tr, p_v_va, p_v_te = san_vis.predict(X_tr).mean, san_vis.predict(X_va).mean, san_vis.predict(X_te).mean
    vis_rules = [r for r in format_san_rules(san_vis, FEATURE_NAMES_3D) if r["kind"] != "linear"]
    new_vs_ctrl = [r for r in vis_rules if r["feature_id"] not in {x["feature_id"] for x in ctrl_rules}]
    vis_calls = vis_adv._call_count
    dev_calls = dev_adv._call_count
    out_arms["Arm1_SAN_Visionary_Declarative"] = _eval_and_print(
        "Arm1_SAN_Visionary_Declarative", p_v_tr, p_v_va, p_v_te, len(san_vis.active_features) + 6, dt_vis,
        {
            "n_nonlinear_rules": len(vis_rules),
            "rounds_run": san_vis.round_idx,
            "visionary_adviser_triggers": vis_calls,
            "deviation_adviser_triggers": dev_calls,
            "new_rules_beyond_control": new_vs_ctrl,
            "nonlinear_rules": vis_rules,
        },
    )
    print(f"    [Arm1] Visionary triggers={vis_calls}, Deviation triggers={dev_calls}, NEW rules beyond control={len(new_vs_ctrl)}:")
    for nr in new_vs_ctrl:
        print(f"      + w={nr['weight_kcal']:+.4f} | {nr['kind']:14s} | {nr['expression']} | origin={nr['origin']}")

    # --- Arm 2: Continuous `VisionaryEscapeSolver` + `PriorEffortField` + `VisionaryDestructor` ---
    # Start from the exact stalled `san_ctrl` basis (`34` features). Fit `PriorEffortField` on the
    # heavily-trodden coordinate directions already exploited by `san_ctrl` in R^28, then fire sparse
    # (s=3) beyond-horizon vMF cone + Warp-11 oblique directions d in R^28 creating oblique hinge &
    # quadratic features phi_1(x) = max(0, d^T x), phi_2(x) = (d^T x)^2 — scored on val_screen, and
    # accepted ONLY if strictly confirmed by `VisionaryDestructor` (Kraft gate) on untouched 8-cluster val_confirm!
    print("\n  Running Arm 2: Continuous `VisionaryEscapeSolver` + `PriorEffortField` + `VisionaryDestructor`...")
    t0 = time.perf_counter()
    sc_idx = san_ctrl._val_screen_idx
    cf_idx = san_ctrl._val_confirm_idx

    A_tr_base = san_ctrl._build_design(X_tr, san_ctrl.active_features)
    A_va_base = san_ctrl._build_design(X_va, san_ctrl.active_features)
    A_te_base = san_ctrl._build_design(X_te, san_ctrl.active_features)
    d_feat = X_tr.shape[1]

    # Build PriorEffortField cloud from the 6 discovered nonlinear rules' coordinate indicator vectors
    # + weighted linear feature vectors (representing the "path well travelled" in R^28!)
    prior_cloud_rows = []
    rng_p = np.random.default_rng(2026)
    for sp in san_ctrl.active_features:
        v = np.zeros(d_feat, dtype=np.float64)
        for ii in sp.indices:
            v[ii] = 1.0
        v /= max(np.linalg.norm(v), 1e-8)
        # Replicate nonlinear explored directions more heavily so v_sell points squarely at trodden axes!
        reps = 6 if sp.kind != "linear" else 1
        for _ in range(reps):
            prior_cloud_rows.append(v + rng_p.normal(0.0, 0.05, size=d_feat))
    prior_cloud = np.stack(prior_cloud_rows, axis=0)
    pf = PriorEffortField().fit(prior_cloud)

    # Current stalled center z0 in R^28 = weighted average of discovered nonlinear directions
    z0 = np.mean(prior_cloud[-24:], axis=0)
    # Directional vague-vision cue = residual correlation vector of `san_ctrl` residuals on X_train!
    r_ctrl_tr = y_tr - p_c_tr
    cue_vec = (X_tr.T @ r_ctrl_tr) / len(X_tr)

    # Base val_screen & val_confirm negative NLL bits (higher score_bits = better!)
    base_sc_bits = -_gaussian_profile_nll_bits(y_va[sc_idx], p_c_va[sc_idx])
    base_cf_bits = -_gaussian_profile_nll_bits(y_va[cf_idx], p_c_va[cf_idx])

    def _fit_eval_oblique(z_dir: np.ndarray, A_tr_cur: np.ndarray, A_va_cur: np.ndarray, eval_idx: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        dn = float(np.linalg.norm(z_dir))
        if dn < 1e-8:
            return -1e9, np.zeros(0), np.zeros(0)
        u = z_dir / dn
        proj_tr = X_tr @ u
        proj_va = X_va @ u
        # 2-basis oblique biophysical feature: asymmetric positive hinge + symmetric quadratic
        phi_tr = np.column_stack([np.maximum(0.0, proj_tr), proj_tr ** 2])
        phi_va = np.column_stack([np.maximum(0.0, proj_va), proj_va ** 2])
        sc_phi = rms_scale_fit(phi_tr)
        phi_tr /= sc_phi
        phi_va /= sc_phi
        Atr = np.concatenate([A_tr_cur[:, :-1], phi_tr, A_tr_cur[:, -1:]], axis=1)
        Ava = np.concatenate([A_va_cur[:, :-1], phi_va, A_va_cur[:, -1:]], axis=1)
        p = Atr.shape[1]
        reg = 5.0 * np.eye(p, dtype=np.float64)
        reg[-1, -1] = 0.0
        coef = np.linalg.solve(Atr.T @ Atr + reg, Atr.T @ y_tr)
        pred_ev = Ava[eval_idx] @ coef
        return -_gaussian_profile_nll_bits(y_va[eval_idx], pred_ev), coef, sc_phi

    # Iterative continuous visionary escape (up to 4 escapes, each strictly Kraft-confirmed on val_confirm!)
    A_tr_cur, A_va_cur, A_te_cur = A_tr_base.copy(), A_va_base.copy(), A_te_base.copy()
    cur_sc_bits, cur_cf_bits = base_sc_bits, base_cf_bits
    accepted_escapes: List[Dict[str, Any]] = []
    destructor = VisionaryDestructor(tau_base_bits=12.0, alpha=0.05)

    for esc_round in range(1, 5):
        solver = VisionaryEscapeSolver(
            k_dims=(2, 3),
            n_jumps=28,
            warp11_frac=0.50,
            clear_factor=1.5,
            r_max=4.5,
            max_escalations=1,
            destructor=destructor,
            seed=2026 + 37 * esc_round,
        )
        # Search strictly on val_screen (NEVER touches val_confirm or test!)
        rep_esc = solver.escape(
            z0,
            score_fn=lambda z: _fit_eval_oblique(z, A_tr_cur, A_va_cur, sc_idx)[0],
            field=pf,
            directional_cue=cue_vec,
            round_idx=esc_round,
        )
        if not rep_esc.accepted or rep_esc.best_jump is None:
            print(f"    Escape round {esc_round}: stopped on val_screen (best_delta={rep_esc.delta_bits:+.2f}b < req={rep_esc.required_gain_bits:.2f}b)")
            break

        # Independent confirmation on untouched 8-cluster `val_confirm` using exact Kraft threshold!
        z_best = rep_esc.z_result
        cf_bits_new, coef_new, sc_phi = _fit_eval_oblique(z_best, A_tr_cur, A_va_cur, cf_idx)
        delta_cf = cf_bits_new - cur_cf_bits
        req_cf = destructor.required_gain_bits(1, round_idx=esc_round)
        top_dims = np.argsort(np.abs(z_best))[::-1][:4]
        top_expr = " + ".join(f"{z_best[i]:+.2f}*{FEATURE_NAMES_3D[i]}" for i in top_dims if abs(z_best[i]) > 1e-3)
        if delta_cf >= req_cf:
            u = z_best / max(float(np.linalg.norm(z_best)), 1e-8)
            for mat_name, X_m in [("tr", X_tr), ("va", X_va), ("te", X_te)]:
                proj = X_m @ u
                phi = np.column_stack([np.maximum(0.0, proj), proj ** 2]) / sc_phi
                if mat_name == "tr":
                    A_tr_cur = np.concatenate([A_tr_cur[:, :-1], phi, A_tr_cur[:, -1:]], axis=1)
                elif mat_name == "va":
                    A_va_cur = np.concatenate([A_va_cur[:, :-1], phi, A_va_cur[:, -1:]], axis=1)
                else:
                    A_te_cur = np.concatenate([A_te_cur[:, :-1], phi, A_te_cur[:, -1:]], axis=1)
            cur_sc_bits = rep_esc.best_score_bits
            cur_cf_bits = cf_bits_new
            accepted_escapes.append({
                "round": esc_round,
                "warp_mode": rep_esc.best_jump.warp_mode,
                "active_dims": [FEATURE_NAMES_3D[i] for i in rep_esc.best_jump.active_dims],
                "top_oblique_expr": top_expr,
                "val_screen_delta_bits": round(float(rep_esc.delta_bits), 2),
                "val_confirm_delta_bits": round(float(delta_cf), 2),
                "val_confirm_req_bits": round(float(req_cf), 2),
            })
            print(f"    Escape round {esc_round}: ACCEPTED on val_confirm (+{delta_cf:.1f}b >= {req_cf:.1f}b) | {rep_esc.best_jump.warp_mode} | {top_expr}")
            # Update prior cloud with accepted direction so next round avoids repeating it!
            prior_cloud = np.vstack([prior_cloud, np.tile(u, (4, 1))])
            pf = PriorEffortField().fit(prior_cloud)
        else:
            print(f"    Escape round {esc_round}: REJECTED on independent val_confirm ({delta_cf:+.1f}b < {req_cf:.1f}b) | {top_expr}")
            break

    # Final refit on full X_tr with all Kraft-confirmed continuous visionary escapes
    p_fin = A_tr_cur.shape[1]
    reg_f = 5.0 * np.eye(p_fin, dtype=np.float64)
    reg_f[-1, -1] = 0.0
    coef_f = np.linalg.solve(A_tr_cur.T @ A_tr_cur + reg_f, A_tr_cur.T @ y_tr)
    p_e_tr, p_e_va, p_e_te = A_tr_cur @ coef_f, A_va_cur @ coef_f, A_te_cur @ coef_f
    dt_esc = time.perf_counter() - t0

    out_arms["Arm2_SAN_Visionary_Continuous_Escape"] = _eval_and_print(
        "Arm2_SAN_Visionary_Continuous_Escape",
        p_e_tr, p_e_va, p_e_te,
        int(p_fin + 5), dt_ctrl + dt_esc,
        {
            "n_escapes_accepted": len(accepted_escapes),
            "accepted_escapes": accepted_escapes,
            "escape_wall_seconds": round(dt_esc, 2),
        },
    )

    return out_arms


def main() -> None:
    t0 = time.perf_counter()
    cat_res = compute_catastrophic_resistance_scoreboard()
    vis_res = run_visionary_megascale_experiment()
    payload = {
        "catastrophic_resistance_audit": cat_res,
        "visionary_creativity_experiment": vis_res,
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
    }
    out_p = RESULTS_DIR / "mission2_catastrophic_and_visionary.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved catastrophic resistance + visionary results -> {out_p} in {payload['total_wall_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
