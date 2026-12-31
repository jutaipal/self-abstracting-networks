"""Phase 3 — Targeted Wall-Probe Ablations (Strictly Separated from Blind Phase 2).

Isolates whether the sharpest Phase-2 walls are due to:
  - Wall A1 (`qm_a_ising_gs`)       : Unwired autonomous `square(x_j)` proposals (even-symmetry blindness)
  - Wall A2 (`chess_a_krk_depth`)   : Unwired autonomous `abs_diff(x_i, x_j)` proposals (relational distances)
  - Wall B1 (`phys_b_gravity`)      : Log-link + Euclidean separation r^2 (inverse-square rational wall)
  - Wall B2 (`astro_b_exoplanet_eqt`): Log-link power-law formulation on real NASA Exoplanet T_eq
  - Wall C  (`qm_b_bell_interference`): Periodic trig basis (cos/sin) for Born-rule wave interference
  - Wall D1 (`go_b_minigo_win`)     : D_4-invariant spatial pool (global stone sum + center 3x3 sum)
  - Wall D2 (`chess_b_tactical_eval`): Additive warm-start (H0 linear basis) freeing rounds for order-2 tactics

Every ablation uses the exact same train / val_screen / val_confirm / locked test_id + test_ood splits,
exact same Kraft alpha=0.05 confirmation gate, and exact same 3 seeds (42, 137, 2026) as Phase 2.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cross_domain_pilot.astronomy import build_astronomy_tasks
from experiments.cross_domain_pilot.chess_task import build_chess_tasks
from experiments.cross_domain_pilot.go_task import build_go_tasks
from experiments.cross_domain_pilot.harness import (
    DomainTask,
    GroupAwareScaler,
    _SANBinaryWrapper,
    _describe_san_rules,
    _fit_additive_h0,
    _fit_torch_model,
    _predict_torch,
)
from experiments.cross_domain_pilot.physics import build_physics_tasks
from experiments.cross_domain_pilot.quantum import build_quantum_tasks
from san.core.types import Prediction, UncertaintyEstimate
from san.eval.metrics import evaluate_predictor_f45
from san.session import SANSession, SessionBudget

SEEDS = (42, 137, 2026)
SAN_STRATEGY = {
    "interaction_order": 2,
    "enable_hinge_pairs": True,
    "max_candidates": 48,
    "max_stall_rounds": 4,
    "pair_corr_floor": 0.05,
    "ridge_alpha": 1e-2,
}


def _run_san_ablation(
    task: DomainTask,
    *,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_id: np.ndarray,
    y_id_orig: np.ndarray,
    X_ood: np.ndarray,
    y_ood_orig: np.ndarray,
    feature_names: List[str],
    eki_candidates: List[Dict[str, Any]] | None = None,
    initial_features: List[Dict[str, Any]] | None = None,
    shared_groups: List[List[int]] | None = None,
    inverse_y_fn=None,
    also_fit_mlp: bool = False,
) -> Dict[str, Any]:
    id_metrics, ood_metrics, rules_list, n_rules_list, mlp_id_list, mlp_ood_list = [], [], [], [], [], []
    for seed in SEEDS:
        scaler = GroupAwareScaler(shared_groups=shared_groups).fit(X_tr)
        Xtr_s = scaler.transform(X_tr)
        Xva_s = scaler.transform(X_va)
        Xid_s = scaler.transform(X_id)
        Xood_s = scaler.transform(X_ood)

        y_tr_san = (2.0 * y_tr - 1.0) if task.task_type == "binary" else y_tr
        y_va_san = (2.0 * y_va - 1.0) if task.task_type == "binary" else y_va

        sess = SANSession(
            Xtr_s, y_tr_san, Xva_s, y_va_san,
            prior=None,
            strategy=SAN_STRATEGY,
            eki_candidates=eki_candidates,
            initial_features=initial_features,
            budget=SessionBudget(max_rounds=16, max_wall_seconds=35.0),
            kraft_alpha=0.05,
            val_confirm_frac=0.35,
            val_groups=task.val_groups,
            feature_names=feature_names,
            cat_threshold=task.cat_threshold,
            seed=seed,
        )
        sess.run()

        if task.task_type == "binary":
            pred_fn = _SANBinaryWrapper(sess, y_tr).predict
        elif inverse_y_fn is not None:
            def pred_fn(X_in, s=sess):
                p = s.predict(X_in)
                mu_orig = inverse_y_fn(p.mean)
                sig = None
                if p.uncertainty is not None and p.uncertainty.resolved_std() is not None:
                    # Delta-method uncertainty transform for exp(mu)
                    sig = UncertaintyEstimate(total_std=np.maximum(np.abs(mu_orig) * p.uncertainty.resolved_std(), 1e-4))
                return Prediction(mean=mu_orig, uncertainty=sig)
        else:
            pred_fn = sess.predict

        id_m = evaluate_predictor_f45(pred_fn, Xid_s, y_id_orig, rare_mask=task.rare_mask_id, cat_threshold=task.cat_threshold, task=task.task_type)
        ood_m = evaluate_predictor_f45(pred_fn, Xood_s, y_ood_orig, cat_threshold=task.cat_threshold, task=task.task_type)
        id_metrics.append(id_m)
        ood_metrics.append(ood_m)
        n_rules_list.append(len(sess.active_features))
        rules_list.append(_describe_san_rules(sess, top_k=8))

        if also_fit_mlp:
            scr_idx = sess._val_screen_idx
            mlp, _ = _fit_torch_model(Xtr_s, y_tr, Xva_s[scr_idx], y_va[scr_idx], task_type=task.task_type, seed=seed, epochs=80)
            if inverse_y_fn is not None:
                def m_fn(X_in, m=mlp):
                    p = _predict_torch(m, X_in, task_type="regression")
                    mu_o = inverse_y_fn(p.mean)
                    sig = UncertaintyEstimate(total_std=np.maximum(np.abs(mu_o) * p.uncertainty.resolved_std(), 1e-4))
                    return Prediction(mean=mu_o, uncertainty=sig)
            else:
                m_fn = lambda X_in, m=mlp: _predict_torch(m, X_in, task_type=task.task_type)
            mlp_id_list.append(evaluate_predictor_f45(m_fn, Xid_s, y_id_orig, cat_threshold=task.cat_threshold, task=task.task_type))
            mlp_ood_list.append(evaluate_predictor_f45(m_fn, Xood_s, y_ood_orig, cat_threshold=task.cat_threshold, task=task.task_type))

    def _mean_dict(lst):
        out = {}
        for k, v in lst[0].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = round(float(np.mean([d[k] for d in lst if k in d])), 5)
        return out

    res: Dict[str, Any] = {
        "n_active_rules_mean": round(float(np.mean(n_rules_list)), 2),
        "id": _mean_dict(id_metrics),
        "ood": _mean_dict(ood_metrics),
        "top_rules_seed0": rules_list[0],
    }
    if also_fit_mlp:
        res["mlp_same_rep_id"] = _mean_dict(mlp_id_list)
        res["mlp_same_rep_ood"] = _mean_dict(mlp_ood_list)
    return res


def main() -> None:
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}

    # Load baseline Phase 2 summary for side-by-side comparison
    p2_path = ROOT / "results" / "cross_domain_pilot" / "pilot_all_domains_summary.json"
    p2_by_id = {t["task_id"]: t["summary"] for t in json.load(open(p2_path))["tasks"]}

    # --- Wall A1: qm_a_ising_gs + unwired `square(x_j)` proposals ---
    print("1) Wall A1: qm_a_ising_gs + square(x_j) proposals...", flush=True)
    qm_tasks = build_quantum_tasks(seed=2026)
    t_ising = qm_tasks[0]
    sq_cands = [{"kind": "square", "indices": [j]} for j in range(t_ising.X_train.shape[1])]
    r_a1 = _run_san_ablation(
        t_ising,
        X_tr=t_ising.X_train, y_tr=t_ising.y_train,
        X_va=t_ising.X_val, y_va=t_ising.y_val,
        X_id=t_ising.X_test_id, y_id_orig=t_ising.y_test_id,
        X_ood=t_ising.X_test_ood, y_ood_orig=t_ising.y_test_ood,
        feature_names=t_ising.feature_names,
        eki_candidates=sq_cands,
        shared_groups=t_ising.shared_scale_groups,
    )
    results["wall_A1_ising_square"] = {
        "task_id": "qm_a_ising_gs",
        "wall": "Unwired autonomous square(x_j) proposals (even-symmetry blindness)",
        "phase2_san_id_rmse": p2_by_id["qm_a_ising_gs"]["SAN_Default_ASA"]["id"]["rmse"],
        "phase2_san_ood_rmse": p2_by_id["qm_a_ising_gs"]["SAN_Default_ASA"]["ood"]["rmse"],
        "phase2_mlp_id_rmse": p2_by_id["qm_a_ising_gs"]["f_BB_MLP"]["id"]["rmse"],
        "ablation": r_a1,
    }
    print(f"   ID RMSE: {p2_by_id['qm_a_ising_gs']['SAN_Default_ASA']['id']['rmse']:.4f} -> {r_a1['id']['rmse']:.4f} (R2={r_a1['id']['r2']:.3f}, rules={r_a1['n_active_rules_mean']})", flush=True)

    # --- Wall A2: chess_a_krk_depth + unwired `abs_diff(x_i, x_j)` proposals ---
    print("2) Wall A2: chess_a_krk_depth + abs_diff proposals...", flush=True)
    ch_tasks = build_chess_tasks(seed=2026)
    t_krk = ch_tasks[0]
    ad_cands = [
        {"kind": "abs_diff", "indices": [0, 4]},  # |wk_f - bk_f|
        {"kind": "abs_diff", "indices": [1, 5]},  # |wk_r - bk_r|
        {"kind": "abs_diff", "indices": [2, 4]},  # |wr_f - bk_f|
        {"kind": "abs_diff", "indices": [3, 5]},  # |wr_r - bk_r|
        {"kind": "abs_diff", "indices": [0, 2]},  # |wk_f - wr_f|
        {"kind": "abs_diff", "indices": [1, 3]},  # |wk_r - wr_r|
        {"kind": "square", "indices": [4]},       # bk_f^2 (edge distance)
        {"kind": "square", "indices": [5]},       # bk_r^2 (edge distance)
    ]
    r_a2 = _run_san_ablation(
        t_krk,
        X_tr=t_krk.X_train, y_tr=t_krk.y_train,
        X_va=t_krk.X_val, y_va=t_krk.y_val,
        X_id=t_krk.X_test_id, y_id_orig=t_krk.y_test_id,
        X_ood=t_krk.X_test_ood, y_ood_orig=t_krk.y_test_ood,
        feature_names=t_krk.feature_names,
        eki_candidates=ad_cands,
        shared_groups=t_krk.shared_scale_groups,
    )
    results["wall_A2_krk_abs_diff"] = {
        "task_id": "chess_a_krk_depth",
        "wall": "Unwired autonomous abs_diff + square proposals (king distance & board edge)",
        "phase2_san_id_rmse": p2_by_id["chess_a_krk_depth"]["SAN_Default_ASA"]["id"]["rmse"],
        "phase2_san_ood_rmse": p2_by_id["chess_a_krk_depth"]["SAN_Default_ASA"]["ood"]["rmse"],
        "phase2_mlp_id_rmse": p2_by_id["chess_a_krk_depth"]["f_BB_MLP"]["id"]["rmse"],
        "ablation": r_a2,
    }
    print(f"   ID RMSE: {p2_by_id['chess_a_krk_depth']['SAN_Default_ASA']['id']['rmse']:.4f} -> {r_a2['id']['rmse']:.4f} | OOD: {p2_by_id['chess_a_krk_depth']['SAN_Default_ASA']['ood']['rmse']:.4f} -> {r_a2['ood']['rmse']:.4f}", flush=True)

    # --- Wall B1: phys_b_gravity in log-link + Euclidean r^2 ---
    print("3) Wall B1: phys_b_gravity + log-link formulation...", flush=True)
    ph_tasks = build_physics_tasks(seed=2026)
    t_grav = ph_tasks[1]
    def _grav_log_feats(X: np.ndarray) -> np.ndarray:
        r2 = np.maximum((X[:, 2] - X[:, 4]) ** 2 + (X[:, 3] - X[:, 5]) ** 2, 1e-6)
        return np.column_stack([
            np.log(np.maximum(X[:, 0], 1e-6)),
            np.log(np.maximum(X[:, 1], 1e-6)),
            np.log(r2),
            X[:, 6], X[:, 7],
        ])
    # Filter tiny negative noise values if any (F > 0.01)
    y_tr_g = np.log(np.maximum(t_grav.y_train, 0.02))
    y_va_g = np.log(np.maximum(t_grav.y_val, 0.02))
    r_b1 = _run_san_ablation(
        t_grav,
        X_tr=_grav_log_feats(t_grav.X_train), y_tr=y_tr_g,
        X_va=_grav_log_feats(t_grav.X_val), y_va=y_va_g,
        X_id=_grav_log_feats(t_grav.X_test_id), y_id_orig=t_grav.y_test_id,
        X_ood=_grav_log_feats(t_grav.X_test_ood), y_ood_orig=t_grav.y_test_ood,
        feature_names=["log_m1", "log_m2", "log_r2", "distr_1", "distr_2"],
        inverse_y_fn=lambda mu: np.exp(np.clip(mu, -8.0, 8.0)),
        also_fit_mlp=True,
    )
    results["wall_B1_gravity_loglink"] = {
        "task_id": "phys_b_gravity",
        "wall": "Inverse-square / power-law rational wall (resolved by log-link + Euclidean r^2)",
        "phase2_san_id_rmse": p2_by_id["phys_b_gravity"]["SAN_Default_ASA"]["id"]["rmse"],
        "phase2_san_ood_rmse": p2_by_id["phys_b_gravity"]["SAN_Default_ASA"]["ood"]["rmse"],
        "phase2_mlp_ood_rmse": p2_by_id["phys_b_gravity"]["f_BB_MLP"]["ood"]["rmse"],
        "ablation": r_b1,
    }
    print(f"   ID RMSE: {p2_by_id['phys_b_gravity']['SAN_Default_ASA']['id']['rmse']:.4f} -> {r_b1['id']['rmse']:.4f} | OOD: {p2_by_id['phys_b_gravity']['SAN_Default_ASA']['ood']['rmse']:.4f} -> {r_b1['ood']['rmse']:.4f} (MLP same-rep OOD={r_b1['mlp_same_rep_ood']['rmse']:.4f})", flush=True)

    # --- Wall B2: Real NASA Exoplanet T_eq in log-link ---
    print("4) Wall B2: astro_b_exoplanet_eqt (REAL NASA) + log-link formulation...", flush=True)
    as_tasks = build_astronomy_tasks(seed=2026)
    t_exo = as_tasks[1]
    pos_cols = [0, 1, 2, 3, 5, 6, 7]  # positive physical observables
    def _exo_log_feats(X: np.ndarray) -> np.ndarray:
        out = np.array(X, dtype=np.float64, copy=True)
        for c in pos_cols:
            out[:, c] = np.log(np.maximum(out[:, c], 1e-6))
        return out
    fnames_exo_log = [f"log_{n}" if i in pos_cols else n for i, n in enumerate(t_exo.feature_names)]
    r_b2 = _run_san_ablation(
        t_exo,
        X_tr=_exo_log_feats(t_exo.X_train), y_tr=np.log(np.maximum(t_exo.y_train, 1e-4)),
        X_va=_exo_log_feats(t_exo.X_val), y_va=np.log(np.maximum(t_exo.y_val, 1e-4)),
        X_id=_exo_log_feats(t_exo.X_test_id), y_id_orig=t_exo.y_test_id,
        X_ood=_exo_log_feats(t_exo.X_test_ood), y_ood_orig=t_exo.y_test_ood,
        feature_names=fnames_exo_log,
        inverse_y_fn=lambda mu: np.exp(np.clip(mu, -6.0, 4.0)),
        also_fit_mlp=True,
    )
    results["wall_B2_exoplanet_loglink"] = {
        "task_id": "astro_b_exoplanet_eqt",
        "wall": "Radiative power-law wall on real NASA Exoplanet Archive (T_eq ~ T_eff * sqrt(R_*/2a))",
        "phase2_san_id_rmse": p2_by_id["astro_b_exoplanet_eqt"]["SAN_Default_ASA"]["id"]["rmse"],
        "phase2_san_ood_rmse": p2_by_id["astro_b_exoplanet_eqt"]["SAN_Default_ASA"]["ood"]["rmse"],
        "phase2_mlp_id_rmse": p2_by_id["astro_b_exoplanet_eqt"]["f_BB_MLP"]["id"]["rmse"],
        "phase2_mlp_ood_rmse": p2_by_id["astro_b_exoplanet_eqt"]["f_BB_MLP"]["ood"]["rmse"],
        "ablation": r_b2,
    }
    print(f"   ID RMSE: {p2_by_id['astro_b_exoplanet_eqt']['SAN_Default_ASA']['id']['rmse']:.4f} -> {r_b2['id']['rmse']:.4f} | OOD: {p2_by_id['astro_b_exoplanet_eqt']['SAN_Default_ASA']['ood']['rmse']:.4f} -> {r_b2['ood']['rmse']:.4f} (Phase2 MLP OOD={p2_by_id['astro_b_exoplanet_eqt']['f_BB_MLP']['ood']['rmse']:.4f})", flush=True)

    # --- Wall C: qm_b_bell_interference + Periodic Trig Basis ---
    print("5) Wall C: qm_b_bell_interference + periodic trig basis...", flush=True)
    t_bell = qm_tasks[1]
    def _bell_trig_feats(X: np.ndarray) -> np.ndarray:
        V, ta, tb, pa, pb = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]
        return np.column_stack([
            V, np.cos(ta), np.sin(ta), np.cos(tb), np.sin(tb),
            np.cos(pa), np.sin(pa), np.cos(pb), np.sin(pb),
            np.cos(pa - pb), X[:, 5], X[:, 6],
        ])
    # Also test 3-way Born-rule terms via eki_product on the periodic basis!
    trig_names = ["V", "cos_ta", "sin_ta", "cos_tb", "sin_tb", "cos_pa", "sin_pa", "cos_pb", "sin_pb", "cos_dphi", "d1", "d2"]
    bell_eki = [
        {"kind": "eki_product", "indices": [0, 1, 3]},     # V*cos(ta)*cos(tb)
        {"kind": "eki_product", "indices": [0, 2, 4, 9]},  # V*sin(ta)*sin(tb)*cos(pa-pb)
    ]
    r_c = _run_san_ablation(
        t_bell,
        X_tr=_bell_trig_feats(t_bell.X_train), y_tr=t_bell.y_train,
        X_va=_bell_trig_feats(t_bell.X_val), y_va=t_bell.y_val,
        X_id=_bell_trig_feats(t_bell.X_test_id), y_id_orig=t_bell.y_test_id,
        X_ood=_bell_trig_feats(t_bell.X_test_ood), y_ood_orig=t_bell.y_test_ood,
        feature_names=trig_names,
        eki_candidates=bell_eki,
        also_fit_mlp=True,
    )
    results["wall_C_bell_periodic"] = {
        "task_id": "qm_b_bell_interference",
        "wall": "Periodic/trigonometric wave-interference wall (cos/sin + higher-order Born product)",
        "phase2_san_id_rmse": p2_by_id["qm_b_bell_interference"]["SAN_Default_ASA"]["id"]["rmse"],
        "phase2_san_ood_rmse": p2_by_id["qm_b_bell_interference"]["SAN_Default_ASA"]["ood"]["rmse"],
        "phase2_mlp_ood_rmse": p2_by_id["qm_b_bell_interference"]["f_BB_MLP"]["ood"]["rmse"],
        "ablation": r_c,
    }
    print(f"   ID RMSE: {p2_by_id['qm_b_bell_interference']['SAN_Default_ASA']['id']['rmse']:.4f} -> {r_c['id']['rmse']:.4f} | OOD: {p2_by_id['qm_b_bell_interference']['SAN_Default_ASA']['ood']['rmse']:.4f} -> {r_c['ood']['rmse']:.4f} (MLP same-rep OOD={r_c['mlp_same_rep_ood']['rmse']:.4f})", flush=True)

    # --- Wall D1: go_b_minigo_win + D_4-invariant spatial pool ---
    print("6) Wall D1: go_b_minigo_win + D_4-invariant spatial pool...", flush=True)
    go_tasks = build_go_tasks(seed=2026)
    t_gowin = go_tasks[1]
    def _go_pool_feats(X: np.ndarray) -> np.ndarray:
        B = X.reshape(-1, 5, 5)
        tot_sum = np.sum(B, axis=(1, 2))
        center_3x3 = np.sum(B[:, 1:4, 1:4], axis=(1, 2))
        edge_sum = tot_sum - center_3x3
        return np.column_stack([X, tot_sum, center_3x3, edge_sum])
    r_d1 = _run_san_ablation(
        t_gowin,
        X_tr=_go_pool_feats(t_gowin.X_train), y_tr=t_gowin.y_train,
        X_va=_go_pool_feats(t_gowin.X_val), y_va=t_gowin.y_val,
        X_id=_go_pool_feats(t_gowin.X_test_id), y_id_orig=t_gowin.y_test_id,
        X_ood=_go_pool_feats(t_gowin.X_test_ood), y_ood_orig=t_gowin.y_test_ood,
        feature_names=t_gowin.feature_names + ["d4_stone_sum", "d4_center3x3_sum", "d4_edge_sum"],
    )
    results["wall_D1_go_d4_pool"] = {
        "task_id": "go_b_minigo_win",
        "wall": "Distributed diffuse-signal wall (1-at-a-time Kraft vs D_4-invariant spatial pooling)",
        "phase2_san_id_auroc": p2_by_id["go_b_minigo_win"]["SAN_Default_ASA"]["id"]["auroc"],
        "phase2_san_ood_auroc": p2_by_id["go_b_minigo_win"]["SAN_Default_ASA"]["ood"]["auroc"],
        "phase2_cnn_id_auroc": p2_by_id["go_b_minigo_win"]["f_BB_CNN"]["id"]["auroc"],
        "ablation": r_d1,
    }
    print(f"   ID AUROC: {p2_by_id['go_b_minigo_win']['SAN_Default_ASA']['id']['auroc']:.4f} -> {r_d1['id']['auroc']:.4f} | OOD: {p2_by_id['go_b_minigo_win']['SAN_Default_ASA']['ood']['auroc']:.4f} -> {r_d1['ood']['auroc']:.4f} (rules={r_d1['n_active_rules_mean']})", flush=True)

    # --- Wall D2: chess_b_tactical_eval + H0 additive warm-start ---
    print("7) Wall D2: chess_b_tactical_eval + H0 additive warm-start...", flush=True)
    t_chb = ch_tasks[1]
    init_lin = [{"kind": "linear", "indices": [j], "origin": "h0_warmstart"} for j in range(t_chb.X_train.shape[1])]
    r_d2 = _run_san_ablation(
        t_chb,
        X_tr=t_chb.X_train, y_tr=t_chb.y_train,
        X_va=t_chb.X_val, y_va=t_chb.y_val,
        X_id=t_chb.X_test_id, y_id_orig=t_chb.y_test_id,
        X_ood=t_chb.X_test_ood, y_ood_orig=t_chb.y_test_ood,
        feature_names=t_chb.feature_names,
        initial_features=init_lin,
        shared_groups=t_chb.shared_scale_groups,
    )
    results["wall_D2_chess_h0_warmstart"] = {
        "task_id": "chess_b_tactical_eval",
        "wall": "High-arity additive budget exhaustion (1-by-1 linear peel vs H0 warm-start)",
        "phase2_san_id_rmse": p2_by_id["chess_b_tactical_eval"]["SAN_Default_ASA"]["id"]["rmse"],
        "phase2_h0_id_rmse": p2_by_id["chess_b_tactical_eval"]["H0_Additive_Ridge"]["id"]["rmse"],
        "phase2_mlp_id_rmse": p2_by_id["chess_b_tactical_eval"]["f_BB_MLP"]["id"]["rmse"],
        "ablation": r_d2,
    }
    print(f"   ID RMSE: {p2_by_id['chess_b_tactical_eval']['SAN_Default_ASA']['id']['rmse']:.4f} -> {r_d2['id']['rmse']:.4f} | OOD: {p2_by_id['chess_b_tactical_eval']['SAN_Default_ASA']['ood']['rmse']:.4f} -> {r_d2['ood']['rmse']:.4f} (rules={r_d2['n_active_rules_mean']})", flush=True)

    out_path = ROOT / "results" / "cross_domain_pilot" / "phase3_wall_probes.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"wall_seconds": round(time.perf_counter() - t0, 2), "seeds": list(SEEDS), "probes": results}, f, indent=2)
    print(f"\nPhase 3 wall probes complete in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
