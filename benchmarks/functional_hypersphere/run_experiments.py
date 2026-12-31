"""Full Falsification, Noise Decomposition, Single-Model & Recursive Meta-FHS Benchmark Runner.

Executes four complementary experimental studies on strictly untouched test/OOD splits:
  - Exp 1: Main 9-regime x 10-arm x N-seed Falsification Benchmark (decisive test of
           whether Functional Hypersphere Subtraction provides value beyond ensembling!).
  - Exp 2: Exact 2x2x2 Factorial Variance Decomposition (sampling vs optimization vs
           architecture bias vs environment confounder + unequal sample sizes).
  - Exp 3: Single-Model Recovery Audit (Influence Split vs Subnetwork Split vs Disjoint-
           Sample FHS) + Cross-Architecture Split-Probe CCA + Collective Reproducibility.
  - Exp 4: Recursive Meta-FHS Scaling Experiment (Section 5: applying FHS recursively to
           SAN's own graph-writing rules across independent task subsets + permuted null).

Usage:
  python benchmarks/functional_hypersphere/run_experiments.py --seeds 5 --out benchmarks/functional_hypersphere/results
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

# Ensure repo root is on path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from san.fhs import (
    FHSDirector,
    FHSSpectralShrinkage,
    collective_reproducibility_audit,
    compute_replica_gradients,
    fhs_factorial_decomposition,
    fhs_gradient_cross_covariance,
    fhs_multi_replica,
    fit_recursive_meta_fhs,
    single_model_influence_pseudo_replicas,
    single_model_subnetwork_pseudo_replicas,
    split_probe_fhs_cca,
)
from benchmarks.functional_hypersphere.regimes import ALL_REGIMES, RegimeDataset, generate_regime
from benchmarks.functional_hypersphere.models import (
    MLPNet,
    build_heterogeneous_arch,
    count_torch_params,
    evaluate_f45_arm,
    hidden_torch,
    infer_neural_active_vars,
    predict_torch,
    prune_and_finetune,
    train_torch_model,
)


def _train_replica_set(
    ds: RegimeDataset,
    seed: int,
    disjoint: bool = True,
    epochs: int = 160,
) -> Tuple[List[torch.nn.Module], float]:
    """Train R=4 parent neural networks on either disjoint splits (matched total data N_disc)
    or full N_disc with independent seeds/bootstraps."""
    t0 = time.perf_counter()
    models: List[torch.nn.Module] = []
    R = len(ds.replica_splits)
    rng = np.random.default_rng(7000 + 17 * seed)
    for r in range(R):
        torch.manual_seed(100 * seed + r)
        if ds.heterogeneous_archs:
            mod = build_heterogeneous_arch(r, ds.d)
        else:
            mod = MLPNet(ds.d, hidden=64, act="gelu")

        if disjoint:
            idx = ds.replica_splits[r]
            X_r, y_r = ds.X_disc[idx], ds.y_disc[idx]
        else:
            # Bootstrap resample of full discovery data for independent seed/sample diversity
            idx = rng.choice(len(ds.X_disc), size=len(ds.X_disc), replace=True)
            X_r, y_r = ds.X_disc[idx], ds.y_disc[idx]

        # Split 15% of replica's own slice for internal early stopping (ZERO peaking at X_cf!)
        n_r = len(X_r)
        n_val_r = max(16, int(round(0.15 * n_r)))
        train_torch_model(
            mod,
            X_r[:-n_val_r],
            y_r[:-n_val_r],
            X_val=X_r[-n_val_r:],
            y_val=y_r[-n_val_r:],
            epochs=epochs,
            lr=6e-3,
            weight_decay=2e-3,
            seed=100 * seed + r,
        )
        models.append(mod)
    return models, time.perf_counter() - t0


class _EnsembleWrapper:
    """Thin callable averaging a list of PyTorch models."""

    def __init__(self, models: List[torch.nn.Module]):
        self.models = models

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.mean([predict_torch(m, X) for m in self.models], axis=0)


def run_single_regime_seed(regime_name: str, seed: int) -> Dict[str, Any]:
    """Run all 10 matched-budget arms on one (regime, seed) pair."""
    ds = generate_regime(regime_name, seed=seed)
    results: Dict[str, Any] = {}

    # 1. Single_MLP (trained on full X_disc, early-stopped on internal split -> matched data budget)
    t0 = time.perf_counter()
    torch.manual_seed(500 * seed + 1)
    m_single = MLPNet(ds.d, hidden=64, act="gelu")
    n_es = max(32, int(round(0.15 * len(ds.X_disc))))
    train_torch_model(
        m_single, ds.X_disc[:-n_es], ds.y_disc[:-n_es],
        X_val=ds.X_disc[-n_es:], y_val=ds.y_disc[-n_es:],
        epochs=180, lr=5e-3, weight_decay=1e-3, seed=500 * seed + 1,
    )
    w_single = time.perf_counter() - t0
    p_single = count_torch_params(m_single)
    results["Single_MLP"] = evaluate_f45_arm(
        lambda X: predict_torch(m_single, X),
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, infer_neural_active_vars(m_single, ds.X_probe),
        ds.cat_threshold, p_single, m_single.flops_per_sample(), 4.0 * p_single, w_single,
    )

    # 2. Single_MLP_Reg (strong L2 + dropout tuned on X_cf)
    t0 = time.perf_counter()
    best_reg_mod = None
    best_reg_val = float("inf")
    for wd, dp in ((1e-2, 0.15), (5e-2, 0.25)):
        torch.manual_seed(500 * seed + 2)
        mr = MLPNet(ds.d, hidden=64, act="gelu", dropout=dp)
        train_torch_model(
            mr, ds.X_disc, ds.y_disc, X_val=ds.X_cf, y_val=ds.y_cf,
            epochs=180, lr=5e-3, weight_decay=wd, seed=500 * seed + 2,
        )
        vl = float(np.mean((predict_torch(mr, ds.X_cf) - ds.y_cf) ** 2))
        if vl < best_reg_val:
            best_reg_val = vl
            best_reg_mod = mr
    w_reg = time.perf_counter() - t0
    p_reg = count_torch_params(best_reg_mod)
    results["Single_MLP_Reg"] = evaluate_f45_arm(
        lambda X: predict_torch(best_reg_mod, X),
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, infer_neural_active_vars(best_reg_mod, ds.X_probe),
        ds.cat_threshold, p_reg, best_reg_mod.flops_per_sample(), 4.0 * p_reg, w_reg,
    )

    # 3. Pruned_MLP (80% magnitude pruned + fine-tuned)
    t0 = time.perf_counter()
    m_pruned, nnz_pruned = prune_and_finetune(
        m_single, ds.X_disc, ds.y_disc, ds.X_cf, ds.y_cf,
        prune_fraction=0.80, finetune_epochs=60, seed=500 * seed + 3,
    )
    w_pruned = time.perf_counter() - t0 + w_single
    results["Pruned_MLP"] = evaluate_f45_arm(
        lambda X: predict_torch(m_pruned, X),
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, infer_neural_active_vars(m_pruned, ds.X_probe),
        ds.cat_threshold, nnz_pruned, int(0.25 * m_single.flops_per_sample()), 6.0 * nnz_pruned, w_pruned,
    )

    # 4. Ensemble_Disjoint (R=4 independent replicas on disjoint splits of X_disc — matched total data!)
    reps_disj, w_disj = _train_replica_set(ds, seed=seed, disjoint=True, epochs=160)
    ens_disj = _EnsembleWrapper(reps_disj)
    p_disj = sum(count_torch_params(m) for m in reps_disj)
    f_disj = sum(m.flops_per_sample() for m in reps_disj)
    results["Ensemble_Disjoint"] = evaluate_f45_arm(
        ens_disj,
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, infer_neural_active_vars(ens_disj, ds.X_probe),
        ds.cat_threshold, p_disj, f_disj, 4.0 * p_disj, w_disj,
    )

    # 5. Ensemble_FullData (R=4 replicas each seeing full bootstrap of X_disc — stronger ensemble ceiling!)
    reps_full, w_full = _train_replica_set(ds, seed=seed + 50, disjoint=False, epochs=160)
    ens_full = _EnsembleWrapper(reps_full)
    p_full = sum(count_torch_params(m) for m in reps_full)
    f_full = sum(m.flops_per_sample() for m in reps_full)
    results["Ensemble_FullData"] = evaluate_f45_arm(
        ens_full,
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, infer_neural_active_vars(ens_full, ds.X_probe),
        ds.cat_threshold, p_full, f_full, 4.0 * p_full, w_full,
    )

    # 6. Distilled_MLP (compact student MLP distilled from Ensemble_Disjoint on X_probe + X_disc)
    t0 = time.perf_counter()
    torch.manual_seed(500 * seed + 6)
    m_distill = MLPNet(ds.d, hidden=32, act="gelu")
    X_dist_tr = np.vstack([ds.X_disc, ds.X_probe])
    y_dist_tr = ens_disj(X_dist_tr)
    train_torch_model(
        m_distill, X_dist_tr, y_dist_tr, X_val=ds.X_cf, y_val=ds.y_cf,
        epochs=160, lr=6e-3, weight_decay=2e-3, seed=500 * seed + 6,
    )
    w_dist = time.perf_counter() - t0 + w_disj
    p_dist = count_torch_params(m_distill)
    results["Distilled_MLP"] = evaluate_f45_arm(
        lambda X: predict_torch(m_distill, X),
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, infer_neural_active_vars(m_distill, ds.X_probe),
        ds.cat_threshold, p_dist, m_distill.flops_per_sample(), 4.0 * p_dist, w_dist,
    )

    # 7. SingleModel_FHS (last-layer ridge-influence data-split FHS on Single_MLP, zero retraining!)
    t0 = time.perf_counter()
    w_out = m_single.out.weight.detach().cpu().numpy().ravel()
    b_out = float(m_single.out.bias.detach().cpu().item())
    sm_res = single_model_influence_pseudo_replicas(
        lambda X: hidden_torch(m_single, X),
        w_out, b_out, ds.X_disc, ds.y_disc, ds.X_probe,
        ridge_alpha=2e-2, n_splits=4, seed=seed,
    )
    w_sm_wiener = sm_res["wiener_weights"]
    b_sm = sm_res["bias"]
    sm_pred_fn = lambda X: hidden_torch(m_single, X) @ w_sm_wiener + b_sm
    w_sm = time.perf_counter() - t0 + w_single
    results["SingleModel_FHS"] = evaluate_f45_arm(
        sm_pred_fn,
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, infer_neural_active_vars(sm_pred_fn, ds.X_probe),
        ds.cat_threshold, p_single, m_single.flops_per_sample(), 4.0 * p_single, w_sm,
    )

    # Prepare replicas for FHS: if cross-environment regime (S2b), group by environment
    # so FHS computes strictly CROSS-ENVIRONMENT inner products <g^(E0), g^(E1)>!
    unique_envs = sorted(set(ds.replica_envs))
    if len(unique_envs) >= 2:
        fhs_models = [
            _EnsembleWrapper([m for m, e in zip(reps_disj, ds.replica_envs) if e == env_val])
            for env_val in unique_envs
        ]
    else:
        fhs_models = reps_disj

    # 8. FHS_Spectral (Operator-level Wiener/hypersphere shrinkage without symbolic rewriting)
    t0 = time.perf_counter()
    spec = FHSSpectralShrinkage(alpha=0.05, mode="wiener", max_basis=48).fit(fhs_models, ds.X_probe, seed=seed)
    w_spec = time.perf_counter() - t0 + w_disj
    results["FHS_Spectral"] = evaluate_f45_arm(
        spec.predict,
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, infer_neural_active_vars(spec.predict, ds.X_probe),
        ds.cat_threshold, spec.n_active_params(), spec.flops_per_sample(), 8.0 * spec.n_active_params(), w_spec,
    )

    # 9. FHS_Graph_Crystal (Autoseed + Layer Cake + FHS reconstructed explicit graph, zero neural residual)
    t0 = time.perf_counter()
    dir_crys = FHSDirector(max_rounds=8, alpha=0.05, enable_neural_residual=False, seed=seed)
    hidden_pr = [hidden_torch(reps_disj[0], ds.X_probe), hidden_torch(reps_disj[1], ds.X_probe)] if ds.heterogeneous_archs else None
    g_crys, rep_crys = dir_crys.reconstruct(
        fhs_models, ds.X_probe, ds.X_disc, ds.y_disc, ds.X_cf, ds.y_cf,
        target_mode="data", hidden_probes=hidden_pr,
    )
    w_crys = time.perf_counter() - t0 + w_disj
    results["FHS_Graph_Crystal"] = evaluate_f45_arm(
        g_crys.predict,
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, set(g_crys.active_input_vars()),
        ds.cat_threshold, g_crys.n_active_params(), g_crys.flops_per_sample(), g_crys.structural_mdl_bits(), w_crys,
    )
    results["FHS_Graph_Crystal"]["equation"] = g_crys.describe_equation()
    results["FHS_Graph_Crystal"]["n_nodes"] = len(g_crys.nodes)
    results["FHS_Graph_Crystal"]["n_dormant"] = len(g_crys.dormant)
    results["FHS_Graph_Crystal"]["n_macros"] = len(g_crys.macros)

    # 10. FHS_Graph_BiDir (Full FHS graph + reversible dormant storage + Bidirectional Neural Residual)
    t0 = time.perf_counter()
    dir_bi = FHSDirector(max_rounds=8, alpha=0.05, enable_neural_residual=True, neural_hidden_dim=32, neural_epochs=110, seed=seed)
    g_bi, rep_bi = dir_bi.reconstruct(
        fhs_models, ds.X_probe, ds.X_disc, ds.y_disc, ds.X_cf, ds.y_cf,
        target_mode="data", hidden_probes=hidden_pr,
    )
    w_bi = time.perf_counter() - t0 + w_disj
    results["FHS_Graph_BiDir"] = evaluate_f45_arm(
        g_bi.predict,
        ds.X_cf, ds.y_cf, ds.X_test_id, ds.y_test_id_true, ds.y_test_id_obs,
        ds.X_test_ood, ds.y_test_ood_true, ds.rare_mask_id, ds.rare_mask_ood,
        ds.true_active_vars, set(g_bi.active_input_vars()),
        ds.cat_threshold, g_bi.n_active_params(), g_bi.flops_per_sample(), g_bi.structural_mdl_bits(), w_bi,
    )
    results["FHS_Graph_BiDir"]["equation"] = g_bi.describe_equation()
    results["FHS_Graph_BiDir"]["n_nodes"] = len(g_bi.nodes)
    results["FHS_Graph_BiDir"]["n_dormant"] = len(g_bi.dormant)
    results["FHS_Graph_BiDir"]["has_neural_residual"] = rep_bi.has_neural_residual
    results["FHS_Graph_BiDir"]["neural_alpha"] = round(rep_bi.neural_alpha, 4)

    return results


def run_exp2_factorial_and_unequal(seed: int = 0) -> Dict[str, Any]:
    """Exp 2: Exact 2x2 factorial variance decomposition (samples x seeds), cross-arch bias,
    cross-env confounder bias, and unequal sample sizes (n = 120, 240, 480, 960)."""
    rng = np.random.default_rng(404 + seed)
    d = 16
    X_pr = rng.normal(size=(500, d))
    f_true = lambda X: 1.8 * X[:, 0] * X[:, 1] - 1.4 * X[:, 2]
    true_s2 = float(np.var(f_true(X_pr)))

    # (A) 4 independent samples x 3 seeds = 12 models (separating V_samp vs V_opt!)
    G_grid, s_ids, seed_ids = [], [], []
    for s in range(4):
        Xs = rng.normal(size=(260, d))
        ys = f_true(Xs) + rng.normal(scale=0.6, size=len(Xs))
        for i in range(3):
            torch.manual_seed(200 * s + i)
            m = MLPNet(d, hidden=64, act="gelu")
            train_torch_model(m, Xs, ys, epochs=140, lr=6e-3, weight_decay=1e-3, seed=200 * s + i)
            G_grid.append(predict_torch(m, X_pr))
            s_ids.append(s)
            seed_ids.append(i)
    dec_ss = fhs_factorial_decomposition(np.vstack(G_grid), sample_ids=s_ids, seed_ids=seed_ids, center=True)

    # (B) Cross-environment confounder bias audit (Env 0 vs Env 1)
    G_env, s_env, e_env = [], [], []
    for e_idx, sgn in enumerate((1.0, -1.0)):
        for s_local in range(2):
            Xe = rng.normal(size=(250, d))
            fe = 1.5 * Xe[:, 0] - 1.2 * Xe[:, 1]
            Xe[:, 2] = sgn * 0.85 * fe + 0.35 * rng.normal(size=len(Xe))
            ye = fe + rng.normal(scale=0.35, size=len(Xe))
            m = MLPNet(d, hidden=48, act="gelu")
            train_torch_model(m, Xe, ye, epochs=150, lr=6e-3, weight_decay=2e-3, seed=900 + 10 * e_idx + s_local)
            G_env.append(predict_torch(m, X_pr))
            s_env.append(2 * e_idx + s_local)
            e_env.append(e_idx)
    dec_env = fhs_factorial_decomposition(np.vstack(G_env), sample_ids=s_env, env_ids=e_env, center=True)

    # (C) Unequal sample sizes: n = [100, 200, 500, 1000]
    ns = [100, 200, 500, 1000]
    G_uneq = []
    for idx_n, n_val in enumerate(ns):
        Xn = rng.normal(size=(n_val, d))
        yn = f_true(Xn) + rng.normal(scale=0.5, size=n_val)
        m = MLPNet(d, hidden=64, act="gelu")
        train_torch_model(m, Xn, yn, epochs=150, lr=6e-3, weight_decay=2e-3, seed=1200 + idx_n)
        G_uneq.append(predict_torch(m, X_pr))
    G_uneq_arr = np.vstack(G_uneq)
    est_unif = fhs_multi_replica(G_uneq_arr, center=True, seed=0)
    est_prec = fhs_multi_replica(G_uneq_arr, replica_weights=np.array(ns, dtype=np.float64), center=True, seed=0)

    return {
        "true_signal_sq": round(true_s2, 4),
        "sample_x_seed": {
            "total_energy": round(dec_ss.total_energy, 4),
            "reproducible_signal_sq": round(dec_ss.reproducible_signal_sq, 4),
            "sampling_variance": round(dec_ss.sampling_variance, 4),
            "optimization_variance": round(dec_ss.optimization_variance, 4),
            "multimodality_index": round(dec_ss.multimodality_index, 4),
            "identity_residual": dec_ss.identity_residual,
        },
        "cross_env_confounder": {
            "total_energy": round(dec_env.total_energy, 4),
            "causal_invariant_signal_sq": round(dec_env.reproducible_signal_sq, 4),
            "confounder_env_bias_sq": round(dec_env.confounder_env_bias_sq or 0.0, 4),
            "same_env_inner": round(dec_env.diff_sample_inner, 4),
        },
        "unequal_sample_sizes": {
            "n_per_replica": ns,
            "uniform_weighted_signal_sq": round(est_unif.signal_sq, 4),
            "precision_weighted_signal_sq": round(est_prec.signal_sq, 4),
            "uniform_noise_sq": round(est_unif.noise_sq, 4),
            "precision_noise_sq": round(est_prec.noise_sq, 4),
            "uniform_ens_rmse": round(float(np.sqrt(np.mean((np.mean(G_uneq_arr, axis=0) - f_true(X_pr)) ** 2))), 4),
            "precision_ens_rmse": round(float(np.sqrt(np.mean(((np.array(ns) / sum(ns)) @ G_uneq_arr - f_true(X_pr)) ** 2))), 4),
        },
    }


def run_exp3_diagnostics(seed: int = 0) -> Dict[str, Any]:
    """Exp 3: Single-Model Recovery Audit + Cross-Architecture Split-Probe CCA + Collective Reproducibility."""
    # (A) Cross-Architecture Split-Probe CCA vs Random-Init-Subtracted CKA & Output FHS on S5
    ds_s5 = generate_regime("S5_CrossArchitecture", seed=seed)
    reps_s5, _ = _train_replica_set(ds_s5, seed=seed, disjoint=True, epochs=180)
    H_list = [hidden_torch(m, ds_s5.X_probe) for m in reps_s5]
    G_s5_all = np.stack([predict_torch(m, ds_s5.X_probe) for m in reps_s5], axis=0)
    # Untrained random-init networks of the exact same 4 heterogeneous architectures (input-echo baseline!)
    untrained_s5 = []
    for r in range(4):
        torch.manual_seed(8000 + r)
        untrained_s5.append(build_heterogeneous_arch(r, ds_s5.d))
    H_untr = [hidden_torch(m, ds_s5.X_probe) for m in untrained_s5]
    arch_names = ["ReLU_MLP_64", "GELU_ResNet_32", "SiLU_Bottleneck_48_16_48", "Tanh_Wide_96"]
    cca_pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            res = split_probe_fhs_cca(H_list[i], H_list[j], seed=seed + i * 10 + j)
            res_u = split_probe_fhs_cca(H_untr[i], H_untr[j], seed=seed + i * 10 + j)
            # Output function-space correlation across heterogeneous architectures
            gi_c = G_s5_all[i] - np.mean(G_s5_all[i])
            gj_c = G_s5_all[j] - np.mean(G_s5_all[j])
            out_corr = float(np.dot(gi_c, gj_c) / max(np.linalg.norm(gi_c) * np.linalg.norm(gj_c), 1e-12))
            cca_pairs.append({
                "pair": f"{arch_names[i]}_vs_{arch_names[j]}",
                "dims": [int(H_list[i].shape[1]), int(H_list[j].shape[1])],
                "raw_hidden_val_corr": round(float(res.val_corrs[0]), 4) if len(res.val_corrs) > 0 else 0.0,
                "untrained_input_echo_corr": round(float(res_u.val_corrs[0]), 4) if len(res_u.val_corrs) > 0 else 0.0,
                "debiased_cka_trained": round(res.debiased_cka, 4),
                "debiased_cka_untrained": round(res_u.debiased_cka, 4),
                "excess_cka_over_untrained": round(res.debiased_cka - res_u.debiased_cka, 4),
                "output_fhs_corr": round(out_corr, 4),
            })

    # Null control on S1_PureNoise: proves raw hidden CCA suffers input-echo (~0.90) while Output/Grad FHS = 0!
    ds_s1 = generate_regime("S1_PureNoise", seed=seed)
    reps_s1, _ = _train_replica_set(ds_s1, seed=seed, disjoint=True, epochs=140)
    cca_null = split_probe_fhs_cca(
        hidden_torch(reps_s1[0], ds_s1.X_probe),
        hidden_torch(reps_s1[1], ds_s1.X_probe),
        seed=seed,
    )
    G_s1 = np.stack([predict_torch(m, ds_s1.X_probe) for m in reps_s1], axis=0)
    fhs_s1 = fhs_multi_replica(G_s1, center=True, seed=seed)
    g_s1_op = fhs_gradient_cross_covariance(compute_replica_gradients(reps_s1, ds_s1.X_probe))

    # (B) Collective vs Individual Reproducibility on S7_CollinearCollective
    ds_s7 = generate_regime("S7_CollinearCollective", seed=seed)
    reps_s7, _ = _train_replica_set(ds_s7, seed=seed, disjoint=True, epochs=160)
    grads_s7 = compute_replica_gradients(reps_s7, ds_s7.X_probe)
    # First-order attribution of the 4 collinear variables {0,1,2,3}: h_{r,j}(x) = mean_grad_{r,j} * x_j
    H_coll = np.zeros((4, 4, len(ds_s7.X_probe)), dtype=np.float64)
    for r in range(4):
        w_eff = np.mean(grads_s7[r, :, :4], axis=0)
        for c in range(4):
            H_coll[r, c] = w_eff[c] * ds_s7.X_probe[:, c]
    coll_audit = collective_reproducibility_audit(H_coll)

    # (C) Single-Model Recovery Audit on S5 vs True Disjoint-Sample FHS (R=2, R=4)
    m0 = reps_s5[0]
    w0 = m0.out.weight.detach().cpu().numpy().ravel()
    b0 = float(m0.out.bias.detach().cpu().item())
    sm_inf = single_model_influence_pseudo_replicas(
        lambda X: hidden_torch(m0, X), w0, b0, ds_s5.X_disc, ds_s5.y_disc, ds_s5.X_probe, n_splits=4, seed=seed
    )
    sm_sub = single_model_subnetwork_pseudo_replicas(hidden_torch(m0, ds_s5.X_probe), w0, b0, seed=seed)
    G_s5 = np.stack([predict_torch(m, ds_s5.X_probe) for m in reps_s5], axis=0)
    true_fhs_r2 = fhs_multi_replica(G_s5[:2], center=True, seed=seed)
    true_fhs_r4 = fhs_multi_replica(G_s5, center=True, seed=seed)
    true_var_s5 = float(np.var(1.8 * ds_s5.X_probe[:, 0] * ds_s5.X_probe[:, 1] - 1.5 * np.sin(1.7 * ds_s5.X_probe[:, 2]) + 1.3 * ds_s5.X_probe[:, 3]))

    return {
        "cross_arch_cca": cca_pairs,
        "pure_noise_cca": {
            "raw_hidden_n_repro_dims_input_echo": cca_null.n_reproducible_dims,
            "raw_hidden_top_val_corr_input_echo": round(float(cca_null.val_corrs[0]), 4) if len(cca_null.val_corrs) > 0 else 0.0,
            "raw_hidden_debiased_cka": round(cca_null.debiased_cka, 4),
            "output_fhs_above_shell": fhs_s1.signal_above_shell,
            "output_fhs_signal_sq": round(fhs_s1.signal_sq, 5),
            "grad_fhs_repro_dim": g_s1_op.reproducible_dim,
        },
        "collective_s7_audit": {
            "individual_signal_sq": [round(float(v), 4) for v in coll_audit["individual_signal_sq"]],
            "sum_individual_signal_sq": round(coll_audit["sum_individual_signal_sq"], 4),
            "collective_signal_sq": round(coll_audit["collective_signal_sq"], 4),
            "cross_component_coupling_sq": round(coll_audit["cross_component_coupling_sq"], 4),
            "superadditivity_ratio": round(coll_audit["superadditivity_ratio"], 3),
        },
        "single_model_vs_replicated_s5": {
            "true_signal_sq": round(true_var_s5, 4),
            "subnetwork_split_signal_sq": round(sm_sub.signal_sq, 4),
            "subnetwork_split_noise_sq": round(sm_sub.noise_sq, 4),
            "influence_split_signal_sq": round(sm_inf["fhs_estimate"].signal_sq, 4),
            "influence_split_noise_sq": round(sm_inf["fhs_estimate"].noise_sq, 4),
            "true_disjoint_r2_signal_sq": round(true_fhs_r2.signal_sq, 4),
            "true_disjoint_r2_noise_sq": round(true_fhs_r2.noise_sq, 4),
            "true_disjoint_r4_signal_sq": round(true_fhs_r4.signal_sq, 4),
            "true_disjoint_r4_noise_sq": round(true_fhs_r4.noise_sq, 4),
        },
    }


def run_exp4_recursive_meta_fhs(seed: int = 0) -> Dict[str, Any]:
    """Exp 4 (Section 5): Recursive Meta-FHS applied to SAN's own graph-writing director
    across 12 independent source tasks -> tested on 6 unseen held-out tasks with progressive
    source-task scaling (0 -> 6 -> 12) and matched permuted-null control."""
    rng = np.random.default_rng(9000 + seed)
    d = 12

    def _make_task(t_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[torch.nn.Module]]:
        trng = np.random.default_rng(9100 + 37 * t_id + seed)
        X_d = trng.normal(size=(480, d))
        X_c = trng.normal(size=(140, d))
        X_p = trng.normal(size=(300, d))
        X_te = trng.normal(size=(400, d))
        # Diverse compositional task family
        i0, i1, i2, i3 = trng.choice(d, size=4, replace=False)
        kind = t_id % 4
        if kind == 0:
            f = lambda X: 1.8 * X[:, i0] * X[:, i1] - 1.2 * X[:, i2]
        elif kind == 1:
            f = lambda X: 1.6 * np.sin(1.6 * X[:, i0]) + 1.3 * (X[:, i1] ** 2)
        elif kind == 2:
            f = lambda X: 2.0 * np.tanh(10.0 * X[:, i0] * X[:, i1]) + 1.1 * X[:, i2]
        else:
            f = lambda X: 1.5 * X[:, i0] - 1.4 * X[:, i1] + 1.2 * X[:, i2] * X[:, i3]

        y_d = f(X_d) + trng.normal(scale=0.35, size=len(X_d))
        y_c = f(X_c) + trng.normal(scale=0.35, size=len(X_c))
        y_te_true = f(X_te)

        # Train 3 disjoint parent MLPs
        reps = []
        splits = np.array_split(np.arange(len(X_d)), 3)
        for r, sp in enumerate(splits):
            torch.manual_seed(9500 + 10 * t_id + r)
            mod = MLPNet(d, hidden=48, act="gelu")
            train_torch_model(mod, X_d[sp], y_d[sp], epochs=120, lr=7e-3, weight_decay=2e-3, seed=9500 + 10 * t_id + r)
            reps.append(mod)
        return X_d, y_d, X_c, y_c, X_p, X_te, y_te_true, reps

    # Collect source curriculum logs (12 independent tasks)
    source_logs = []
    for t_id in range(12):
        X_d, y_d, X_c, y_c, X_p, _, _, reps = _make_task(t_id)
        dir_src = FHSDirector(max_rounds=5, enable_neural_residual=False, max_confirm_candidates=6, seed=t_id)
        _, rep = dir_src.reconstruct(reps, X_p, X_d, y_d, X_c, y_c)
        source_logs.append(rep.meta_scores_log)

    # Fit progressive Recursive Meta-FHS policies at N_source = 6 and N_source = 12 + Permuted Null
    pol_6 = fit_recursive_meta_fhs(source_logs[:6], n_meta_replicas=3, permute_null=False, seed=seed)
    pol_12 = fit_recursive_meta_fhs(source_logs[:12], n_meta_replicas=4, permute_null=False, seed=seed)
    pol_raw12 = fit_recursive_meta_fhs(source_logs[:12], n_meta_replicas=4, permute_null=False, seed=seed)
    pol_raw12.mode = "raw_ensemble"
    pol_null12 = fit_recursive_meta_fhs(source_logs[:12], n_meta_replicas=4, permute_null=True, seed=seed)

    # Evaluate on 6 unseen held-out tasks under tight confirmation budget (max_confirm_candidates=2!)
    # (Tight budget tests whether the learned meta-rule ranks the true edit into top-2 better!)
    eval_arms = {
        "Analytical_FHS_b2": None,
        "Meta_RawEnsemble_12_b2": pol_raw12.score_descriptor,
        "Meta_FHS_6_b2": pol_6.score_descriptor,
        "Meta_FHS_12_b2": pol_12.score_descriptor,
        "Meta_NullPerm_12_b2": pol_null12.score_descriptor,
    }
    unseen_scores: Dict[str, List[Dict[str, float]]] = {k: [] for k in eval_arms}
    for t_id in range(12, 18):
        X_d, y_d, X_c, y_c, X_p, X_te, y_te_true, reps = _make_task(t_id)
        for arm_name, scorer in eval_arms.items():
            director = FHSDirector(
                max_rounds=5, enable_neural_residual=False, max_confirm_candidates=2,
                meta_scorer=scorer, seed=t_id,
            )
            g, rep = director.reconstruct(reps, X_p, X_d, y_d, X_c, y_c)
            rmse = float(np.sqrt(np.mean((g.predict(X_te) - y_te_true) ** 2)))
            unseen_scores[arm_name].append({
                "rmse": rmse,
                "mdl_bits": g.total_mdl_bits(X_c, y_c),
                "n_confirm_evals": float(len(rep.meta_scores_log)),
                "n_nodes": float(len(g.nodes)),
            })

    summary = {}
    for arm_name, rows in unseen_scores.items():
        summary[arm_name] = {
            "mean_unseen_rmse": round(float(np.mean([r["rmse"] for r in rows])), 4),
            "mean_mdl_bits": round(float(np.mean([r["mdl_bits"] for r in rows])), 2),
            "mean_confirm_evals": round(float(np.mean([r["n_confirm_evals"] for r in rows])), 2),
            "mean_nodes": round(float(np.mean([r["n_nodes"] for r in rows])), 2),
        }

    return {
        "meta_policy_6_tasks": {
            "signal_above_shell": pol_6.meta_fhs_estimate.signal_above_shell,
            "meta_signal_sq": round(pol_6.meta_fhs_estimate.signal_sq, 4),
            "active_rules": pol_6.active_rules(),
        },
        "meta_policy_12_tasks": {
            "signal_above_shell": pol_12.meta_fhs_estimate.signal_above_shell,
            "meta_signal_sq": round(pol_12.meta_fhs_estimate.signal_sq, 4),
            "active_rules": pol_12.active_rules(),
            "raw_weights": {k: round(float(v), 4) for k, v in zip(pol_12.feature_names, pol_12.raw_ensemble_weights)},
        },
        "meta_policy_null_12": {
            "signal_above_shell": pol_null12.meta_fhs_estimate.signal_above_shell,
            "meta_signal_sq": round(pol_null12.meta_fhs_estimate.signal_sq, 4),
            "n_surviving_rules": int(np.sum(pol_null12.support_mask)),
            "active_rules": pol_null12.active_rules(),
        },
        "unseen_transfer_summary_b2": summary,
    }


def _run_regime_seed_worker(args_tuple: Tuple[str, int]) -> Tuple[str, int, Dict[str, Any]]:
    torch.set_num_threads(1)
    r_name, s = args_tuple
    return r_name, s, run_single_regime_seed(r_name, seed=s)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=str, default="benchmarks/functional_hypersphere/results")
    parser.add_argument("--regimes", type=str, default="all")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    regimes = list(ALL_REGIMES) if args.regimes == "all" else [r.strip() for r in args.regimes.split(",")]

    t_start = time.perf_counter()
    exp1_raw: Dict[str, List[Optional[Dict[str, Any]]]] = {r: [None] * args.seeds for r in regimes}
    jobs = [(r_name, s) for r_name in regimes for s in range(args.seeds)]

    if args.workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        print(f"Running {len(jobs)} (regime, seed) jobs across {args.workers} CPU workers...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r_name, s, res in ex.map(_run_regime_seed_worker, jobs):
                exp1_raw[r_name][s] = res
                ens_d = res["Ensemble_Disjoint"]
                ens_f = res["Ensemble_FullData"]
                crys = res["FHS_Graph_Crystal"]
                bi = res["FHS_Graph_BiDir"]
                print(
                    f"  [{r_name:24s} s={s}] EnsDisj={ens_d['rmse_id']:.3f}/{ens_d['rmse_ood']:.3f} | "
                    f"EnsFull={ens_f['rmse_id']:.3f}/{ens_f['rmse_ood']:.3f} | "
                    f"FHS_Crys={crys['rmse_id']:.3f}/{crys['rmse_ood']:.3f} F1={crys['mech_f1']:.2f} ({crys['flops']}F) | "
                    f"FHS_BiDir={bi['rmse_id']:.3f}/{bi['rmse_ood']:.3f} a={bi['neural_alpha']:.2f}",
                    flush=True,
                )
    else:
        torch.set_num_threads(1)
        for r_name in regimes:
            print(f"\n=== Regime: {r_name} ({args.seeds} seeds) ===", flush=True)
            for s in range(args.seeds):
                res = run_single_regime_seed(r_name, seed=s)
                exp1_raw[r_name][s] = res
                ens_d = res["Ensemble_Disjoint"]
                ens_f = res["Ensemble_FullData"]
                crys = res["FHS_Graph_Crystal"]
                bi = res["FHS_Graph_BiDir"]
                print(
                    f"  seed={s} | EnsDisj ID={ens_d['rmse_id']:.3f} OOD={ens_d['rmse_ood']:.3f} | "
                    f"EnsFull ID={ens_f['rmse_id']:.3f} OOD={ens_f['rmse_ood']:.3f} | "
                    f"FHS_Crys ID={crys['rmse_id']:.3f} OOD={crys['rmse_ood']:.3f} F1={crys['mech_f1']:.2f} ({crys['flops']} FLOPs) | "
                    f"FHS_BiDir ID={bi['rmse_id']:.3f} OOD={bi['rmse_ood']:.3f} alpha={bi['neural_alpha']:.2f}",
                    flush=True,
                )

    # Aggregate Exp 1 mean & std per (regime, arm)
    arm_names = list(exp1_raw[regimes[0]][0].keys())
    agg_rows = []
    exp1_summary: Dict[str, Dict[str, Any]] = {}
    for r_name in regimes:
        exp1_summary[r_name] = {}
        for arm in arm_names:
            entries = [run[arm] for run in exp1_raw[r_name]]
            def _mean(k: str) -> Optional[float]:
                vals = [e[k] for e in entries if e[k] is not None]
                return None if not vals else round(float(np.mean(vals)), 5)
            def _std(k: str) -> Optional[float]:
                vals = [e[k] for e in entries if e[k] is not None]
                return None if not vals else round(float(np.std(vals)), 5)

            row = {
                "regime": r_name,
                "arm": arm,
                "rmse_id_mean": _mean("rmse_id"),
                "rmse_id_std": _std("rmse_id"),
                "r2_id_mean": _mean("r2_id"),
                "rmse_ood_mean": _mean("rmse_ood"),
                "rmse_ood_std": _std("rmse_ood"),
                "rare_rmse_id_mean": _mean("rare_rmse_id"),
                "rare_rmse_ood_mean": _mean("rare_rmse_ood"),
                "cat_err_id_mean": _mean("cat_err_id"),
                "cat_err_ood_mean": _mean("cat_err_ood"),
                "q99_ood_mean": _mean("q99_ood"),
                "nll_bits_mean": _mean("nll_bits_per_sample"),
                "cov_95_mean": _mean("cov_95"),
                "mech_f1_mean": _mean("mech_f1"),
                "mech_fp_mean": _mean("mech_fp"),
                "n_params_mean": _mean("n_params"),
                "flops_mean": _mean("flops"),
                "mdl_bits_mean": _mean("mdl_bits"),
                "wall_s_mean": _mean("wall_s"),
            }
            exp1_summary[r_name][arm] = row
            agg_rows.append(row)

    # Save Leaderboard TSV
    tsv_path = out_dir / "LEADERBOARD.tsv"
    with open(tsv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(agg_rows)

    print("\n=== Running Exp 2: Factorial Variance Decomposition & Unequal Sample Sizes ===", flush=True)
    exp2 = run_exp2_factorial_and_unequal(seed=0)
    print(json.dumps(exp2, indent=2), flush=True)

    print("\n=== Running Exp 3: Cross-Arch CCA, Collective Reproducibility & Single-Model Audit ===", flush=True)
    exp3 = run_exp3_diagnostics(seed=0)
    print(json.dumps(exp3, indent=2), flush=True)

    print("\n=== Running Exp 4: Recursive Meta-FHS Scaling & Null Control ===", flush=True)
    exp4 = run_exp4_recursive_meta_fhs(seed=0)
    print(json.dumps(exp4, indent=2), flush=True)

    full_payload = {
        "metadata": {
            "seeds": args.seeds,
            "regimes": regimes,
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        },
        "exp1_summary": exp1_summary,
        "exp1_raw": exp1_raw,
        "exp2_factorial_and_unequal": exp2,
        "exp3_diagnostics": exp3,
        "exp4_recursive_meta_fhs": exp4,
    }
    json_path = out_dir / "fhs_benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump(full_payload, f, indent=2)
    print(f"\nSaved results to {json_path} and {tsv_path} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
