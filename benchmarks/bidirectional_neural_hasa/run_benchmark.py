#!/usr/bin/env python3
"""Full Multi-Regime Matched-Budget Benchmark for Bidirectional Neural Residual Self-Abstraction.

Evaluates 7 matched-budget arms across 9 regimes (5 seeds each = 315 runs):
  Regimes:
    R1_pure_null                : pure Gaussian noise (false-discovery & Fluid deactivation check)
    R2_confounder_leakage       : spurious batch confounder flipped OOD (confounder guard & leakage)
    R3_pure_symbolic_ood        : exact symbolic law + OOD covariate shift (reversibility check)
    R4_interaction_only_xor3    : zero-marginal 3-way parity + 2-way product (neither achieves alone)
    R5_coupled_mult_synergy     : coupled multiplicative/sin law + dense residual (Crystal->Fluid->Crystal)
    R6_masked_weak_plus_dense   : weak linear mechanism masked by dominant dense neural residual
    R7_pure_dense_nonabstract   : smooth non-sparse 2-layer neural truth (honest boundary test)
    R8_regime_sign_shift_ood    : mixed symbolic+dense under severe sign-flip OOD distribution shift
    R9_real_esol_solubility     : real Delaney ESOL aqueous solubility (14 RDKit descriptors, heavy-MW OOD)

  Matched-Budget Arms (all neural arms share total epoch cap = 360):
    1. Bidirectional_HASA       : full opt-in bidirectional Crystal <-> Fluid + calibrated FiLM + Kantorovich + reversibility
    2. Neural_Only              : matched-budget end-to-end MLP (no Crystal)
    3. Symbolic_Only            : Crystal only (no retained Fluid residual)
    4. Residual_Stacking        : one-shot Crystal + uncoupled Fluid on residual (no injection, no feedback)
    5. OneWay_Injection         : one-shot Crystal -> calibrated FiLM injection into Fluid (no Fluid->Crystal)
    6. Abl_NoRebalance          : Bidirectional with fixed alpha=1 (no Kantorovich / Kraft Fluid deactivation)
    7. Abl_WideUncalibrated     : Bidirectional with Law-3 wide uncalibrated layer-1 concat (no injection gate)

Saves immutable JSON results, per-round complexity trajectories, and LEADERBOARD.tsv.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ==============================================================================
# Dataset Generators (Strictly Decoupled Terrain: Train / Screen / Confirm / ID / OOD)
# ==============================================================================
def _dense_mlp_truth(X: np.ndarray, cols: slice, rng_seed: int, depth: int = 1, scale: float = 2.6) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    Xs = X[:, cols]
    d_sub = Xs.shape[1]
    W1 = rng.normal(0.0, 1.0 / np.sqrt(d_sub), size=(d_sub, 16))
    b1 = rng.normal(0.0, 0.35, size=(16,))
    H = np.tanh(Xs @ W1 + b1)
    if depth >= 2:
        W_mid = rng.normal(0.0, 1.0 / np.sqrt(16), size=(16, 16))
        b_mid = rng.normal(0.0, 0.25, size=(16,))
        H = np.sin(H @ W_mid + b_mid) + 0.5 * H
    W2 = rng.normal(0.0, 1.0 / np.sqrt(16), size=(16,))
    return float(scale) * (H @ W2)


_ESOL_CACHE: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]] = None


def _load_esol_rdkit() -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load Delaney ESOL aqueous solubility using 14 pure RDKit physicochemical descriptors
    computed strictly from SMILES (excluding the precomputed ESOL baseline column!)."""
    global _ESOL_CACHE
    if _ESOL_CACHE is not None:
        return _ESOL_CACHE
    from rdkit import Chem
    from rdkit.Chem import Descriptors, GraphDescriptors, Lipinski, MolSurf

    csv_path = BENCH_DIR / "data" / "esol_delaney.csv"
    feat_names = [
        "MolLogP", "MolWt", "NumRotBonds", "AromProp", "TPSA",
        "NumHDonors", "NumHAcceptors", "RingCount", "FracCSP3",
        "HeavyAtomCount", "LabuteASA", "BalabanJ", "BertzCT", "HallKierAlpha",
    ]
    rows_X: List[List[float]] = []
    rows_y: List[float] = []
    rows_mw: List[float] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            smi = (row.get("smiles") or "").strip()
            y_str = row.get("measured log solubility in mols per litre")
            if not smi or y_str is None:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            n_heavy = max(1, mol.GetNumHeavyAtoms())
            n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
            mw = float(Descriptors.MolWt(mol))
            vec = [
                float(Descriptors.MolLogP(mol)),
                mw / 100.0,
                float(Lipinski.NumRotatableBonds(mol)),
                float(n_arom) / float(n_heavy),
                float(MolSurf.TPSA(mol)) / 100.0,
                float(Lipinski.NumHDonors(mol)),
                float(Lipinski.NumHAcceptors(mol)),
                float(Lipinski.RingCount(mol)),
                float(Lipinski.FractionCSP3(mol)),
                float(n_heavy) / 10.0,
                float(MolSurf.LabuteASA(mol)) / 100.0,
                float(GraphDescriptors.BalabanJ(mol)),
                float(GraphDescriptors.BertzCT(mol)) / 500.0,
                float(GraphDescriptors.HallKierAlpha(mol)),
            ]
            if not np.all(np.isfinite(vec)):
                continue
            rows_X.append(vec)
            rows_y.append(float(y_str))
            rows_mw.append(mw)
    X_all = np.asarray(rows_X, dtype=np.float64)
    y_all = np.asarray(rows_y, dtype=np.float64)
    mw_all = np.asarray(rows_mw, dtype=np.float64)
    _ESOL_CACHE = (X_all, y_all, mw_all, feat_names)
    return _ESOL_CACHE


def build_regime_dataset(regime: str, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    if regime == "R9_real_esol_solubility":
        X_all, y_all, mw_all, feat_names = _load_esol_rdkit()
        # Strict OOD vault: top 22% heaviest molecules (MW > 78th percentile)
        mw_thr = float(np.quantile(mw_all, 0.78))
        ood_mask = mw_all >= mw_thr
        id_idx = np.flatnonzero(~ood_mask)
        ood_idx = np.flatnonzero(ood_mask)
        perm = rng.permutation(id_idx)
        n_id_tot = len(perm)
        n_tr = int(0.55 * n_id_tot)
        n_sc = int(0.15 * n_id_tot)
        n_cf = int(0.15 * n_id_tot)
        i0, i1, i2 = n_tr, n_tr + n_sc, n_tr + n_sc + n_cf
        return {
            "regime": regime,
            "X_tr": X_all[perm[:i0]], "y_tr": y_all[perm[:i0]],
            "X_sc": X_all[perm[i0:i1]], "y_sc": y_all[perm[i0:i1]],
            "X_cf": X_all[perm[i1:i2]], "y_cf": y_all[perm[i1:i2]],
            "X_id": X_all[perm[i2:]], "y_id": y_all[perm[i2:]],
            "X_ood": X_all[ood_idx], "y_ood": y_all[ood_idx],
            "feature_names": feat_names,
            "protected_indices": None,
            "cat_thr": 1.5,
            "expected_symbolic_tokens": ["linear_0", "linear_1"],
        }

    n_tr, n_sc, n_cf, n_id, n_ood = 700, 220, 220, 400, 400
    n_tot = n_tr + n_sc + n_cf + n_id
    d = 14 if regime == "R6_masked_weak_plus_dense" else 12
    X_id = rng.normal(0.0, 1.0, size=(n_tot, d))
    X_ood = rng.normal(0.0, 1.0, size=(n_ood, d))
    protected_indices: Optional[Tuple[int, ...]] = None
    expected_tokens: List[str] = []

    if regime == "R1_pure_null":
        f_id = np.zeros(n_tot, dtype=np.float64)
        f_ood = np.zeros(n_ood, dtype=np.float64)
        noise_sd, cat_thr = 1.0, 2.0

    elif regime == "R2_confounder_leakage":
        protected_indices = (11,)
        X_ood[:, 0] = rng.normal(1.6, 0.8, size=n_ood)
        X_ood[:, 1] = rng.normal(1.6, 0.8, size=n_ood)
        def _f(X: np.ndarray) -> np.ndarray:
            return 1.8 * X[:, 0] * X[:, 1] + 1.2 * np.sin(X[:, 2]) + 0.65 * _dense_mlp_truth(X, slice(4, 9), 303)
        f_id, f_ood = _f(X_id), _f(X_ood)
        # Spurious batch/confounder channel x11 strongly correlated with signal on train/val, FLIPPED OOD!
        X_id[:, 11] = 0.85 * (f_id / max(float(np.std(f_id)), 1e-6)) + rng.normal(0.0, 0.35, size=n_tot)
        X_ood[:, 11] = -0.85 * (f_ood / max(float(np.std(f_id)), 1e-6)) + rng.normal(0.0, 0.35, size=n_ood)
        noise_sd, cat_thr = 0.15, 1.5
        expected_tokens = ["pair_prod_0_1", "sin_2"]

    elif regime == "R3_pure_symbolic_ood":
        X_ood[:, 0] = rng.normal(2.2, 0.8, size=n_ood)
        X_ood[:, 1] = rng.normal(2.0, 0.8, size=n_ood)
        X_ood[:, 3] = rng.normal(2.5, 0.8, size=n_ood)
        def _f(X: np.ndarray) -> np.ndarray:
            return 2.0 * X[:, 0] * X[:, 1] + 1.5 * np.sin(X[:, 2]) - 1.2 * X[:, 3]
        f_id, f_ood = _f(X_id), _f(X_ood)
        noise_sd, cat_thr = 0.15, 1.5
        expected_tokens = ["pair_prod_0_1", "sin_2", "linear_3"]

    elif regime == "R4_interaction_only_xor3":
        X_ood[:, 3] = rng.normal(1.8, 0.8, size=n_ood)
        X_ood[:, 4] = rng.normal(1.8, 0.8, size=n_ood)
        def _f(X: np.ndarray) -> np.ndarray:
            s0 = np.where(X[:, 0] > 0.0, 1.0, -1.0)
            s1 = np.where(X[:, 1] > 0.0, 1.0, -1.0)
            s2 = np.where(X[:, 2] > 0.0, 1.0, -1.0)
            return 2.0 * (s0 * s1 * s2) + 1.5 * X[:, 3] * X[:, 4]
        f_id, f_ood = _f(X_id), _f(X_ood)
        noise_sd, cat_thr = 0.15, 1.5
        expected_tokens = ["xor3_0_1_2", "pair_prod_3_4"]

    elif regime == "R5_coupled_mult_synergy":
        X_ood[:, 0] = rng.normal(1.5, 0.7, size=n_ood)
        X_ood[:, 1] = rng.normal(1.5, 0.7, size=n_ood)
        X_ood[:, 2] = rng.normal(1.8, 0.7, size=n_ood)
        def _f(X: np.ndarray) -> np.ndarray:
            p01 = X[:, 0] * X[:, 1]
            return 1.8 * p01 + 1.5 * p01 * X[:, 2] + 1.1 * np.sin(p01) + 0.75 * _dense_mlp_truth(X, slice(5, 10), 202)
        f_id, f_ood = _f(X_id), _f(X_ood)
        noise_sd, cat_thr = 0.15, 2.0
        expected_tokens = ["pair_prod_0_1", "eki_product_0_1_2", "compose_sin(pair_prod_0_1)"]

    elif regime == "R6_masked_weak_plus_dense":
        X_ood[:, 0] = rng.normal(1.8, 0.8, size=n_ood)
        X_ood[:, 1] = rng.normal(1.8, 0.8, size=n_ood)
        X_ood[:, 4] = rng.normal(2.5, 0.8, size=n_ood)
        def _f(X: np.ndarray) -> np.ndarray:
            return 2.2 * X[:, 0] * X[:, 1] + 0.55 * X[:, 4] + 1.2 * _dense_mlp_truth(X, slice(5, 11), 101)
        f_id, f_ood = _f(X_id), _f(X_ood)
        noise_sd, cat_thr = 0.15, 1.5
        expected_tokens = ["pair_prod_0_1", "linear_4"]

    elif regime == "R7_pure_dense_nonabstract":
        X_ood = rng.normal(0.0, 1.35, size=(n_ood, d))
        def _f(X: np.ndarray) -> np.ndarray:
            return _dense_mlp_truth(X, slice(0, 10), 505, depth=2, scale=2.2)
        f_id, f_ood = _f(X_id), _f(X_ood)
        noise_sd, cat_thr = 0.15, 1.5

    elif regime == "R8_regime_sign_shift_ood":
        X_ood[:, 0] = rng.normal(-2.0, 1.1, size=n_ood)
        X_ood[:, 1] = rng.normal(1.5, 1.1, size=n_ood)
        X_ood[:, 2] = rng.normal(-2.2, 1.0, size=n_ood)
        def _f(X: np.ndarray) -> np.ndarray:
            return (
                1.8 * np.abs(X[:, 0] - X[:, 1])
                - 1.4 * X[:, 2]
                + 0.9 * np.cos(X[:, 3])
                + 0.65 * _dense_mlp_truth(X, slice(4, 9), 707)
            )
        f_id, f_ood = _f(X_id), _f(X_ood)
        noise_sd, cat_thr = 0.15, 1.5
        expected_tokens = ["abs_diff_0_1", "linear_2", "cos_3"]

    else:
        raise ValueError(f"Unknown regime={regime!r}")

    y_id = f_id + rng.normal(0.0, noise_sd, size=n_tot)
    y_ood = f_ood + rng.normal(0.0, noise_sd, size=n_ood)
    i0, i1, i2 = n_tr, n_tr + n_sc, n_tr + n_sc + n_cf
    return {
        "regime": regime,
        "X_tr": X_id[:i0], "y_tr": y_id[:i0],
        "X_sc": X_id[i0:i1], "y_sc": y_id[i0:i1],
        "X_cf": X_id[i1:i2], "y_cf": y_id[i1:i2],
        "X_id": X_id[i2:], "y_id": y_id[i2:],
        "X_ood": X_ood, "y_ood": y_ood,
        "feature_names": [f"x{j}" for j in range(d)],
        "protected_indices": protected_indices,
        "cat_thr": cat_thr,
        "expected_symbolic_tokens": expected_tokens,
    }


# ==============================================================================
# Single Worker Execution (Deterministic Per (regime, arm, seed))
# ==============================================================================
def run_single_job(job: Tuple[str, str, int]) -> Dict[str, Any]:
    regime, arm, seed = job
    import torch
    torch.set_num_threads(1)

    from san.hasa.bidirectional_residual import (
        BidirectionalConfig,
        BidirectionalResidualAbstractor,
    )

    ds = build_regime_dataset(regime, seed)
    prot = ds["protected_indices"]
    # On R2_confounder_leakage: Neural_Only & unprotected baselines do NOT have H-ASA's confounder guard;
    # wait: to be 100% fair on BOTH controlled comparison and guard evaluation, we pass `protected_indices`
    # to H-ASA arms (with confounder guard enabled) AND we ALSO report Neural_Only without guard (standard MLP)
    # so the leakage control measures the exact cost of ignoring a spurious confounder!
    # Wait: let's check — on R2, Symbolic_Only, Residual_Stacking, OneWay_Injection, Bidirectional_HASA all
    # share the same H-ASA confounder guard when `protected_indices` is supplied, while Neural_Only has no guard.
    # Better yet: let's keep `protected_indices` ONLY for H-ASA guarded arms on R2, and verify zero usage!
    use_prot = prot if (prot is not None and arm != "Neural_Only") else None

    base = dict(
        fluid_hidden_dim=64,
        fluid_depth=2,
        fluid_lr=1e-2,
        fluid_weight_decay=1e-3,
        cat_threshold=float(ds["cat_thr"]),
        protected_feature_indices=use_prot,
        enable_confounder_guard=bool(use_prot is not None),
        seed=int(seed),
    )

    if arm == "Bidirectional_HASA":
        cfg = BidirectionalConfig(
            max_rounds=3,
            crystal_steps_per_round=3,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=120,
            fluid_min_epochs=40,
            fluid_patience=25,
            injection_mode="calibrated_gated",
            enable_fluid_to_crystal=True,
            enable_rebalance=True,
            enable_reversibility=True,
            enable_backward_prune=True,
            mdl_force_interpretable=False,
            **base,
        )
    elif arm == "Bidirectional_MDL":
        cfg = BidirectionalConfig(
            max_rounds=3,
            crystal_steps_per_round=3,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=120,
            fluid_min_epochs=40,
            fluid_patience=25,
            injection_mode="calibrated_gated",
            enable_fluid_to_crystal=True,
            enable_rebalance=True,
            enable_reversibility=True,
            enable_backward_prune=True,
            mdl_force_interpretable=True,
            mdl_fluid_weight=1.0,
            mdl_enable_surrogate_escape=True,
            **base,
        )
    elif arm == "Bidirectional_MDL_HS":
        cfg = BidirectionalConfig(
            max_rounds=3,
            crystal_steps_per_round=3,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=120,
            fluid_min_epochs=40,
            fluid_patience=25,
            injection_mode="calibrated_gated",
            enable_fluid_to_crystal=True,
            enable_rebalance=True,
            enable_reversibility=True,
            enable_backward_prune=True,
            mdl_force_interpretable=True,
            mdl_fluid_weight=1.0,
            mdl_enable_surrogate_escape=True,
            hypersphere_strip_fluid=True,
            hypersphere_gamma=1.5,
            **base,
        )
    elif arm == "Neural_Only":
        cfg = BidirectionalConfig(
            max_rounds=1,
            crystal_steps_per_round=0,
            max_crystal_accepts_per_round=0,
            fluid_epochs_per_round=360,
            fluid_min_epochs=50,
            fluid_patience=45,
            injection_mode="none",
            enable_fluid_to_crystal=False,
            enable_rebalance=False,
            enable_reversibility=False,
            enable_backward_prune=False,
            **base,
        )
    elif arm == "Symbolic_Only":
        cfg = BidirectionalConfig(
            max_rounds=3,
            crystal_steps_per_round=4,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=1,
            fluid_min_epochs=1,
            fluid_retention_bits=1e9,
            injection_mode="none",
            enable_fluid_to_crystal=False,
            enable_rebalance=True,
            enable_reversibility=True,
            enable_backward_prune=True,
            **base,
        )
    elif arm == "Residual_Stacking":
        cfg = BidirectionalConfig(
            max_rounds=1,
            crystal_steps_per_round=6,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=360,
            fluid_min_epochs=50,
            fluid_patience=45,
            injection_mode="none",
            enable_fluid_to_crystal=False,
            enable_rebalance=True,
            enable_reversibility=True,
            enable_backward_prune=True,
            **base,
        )
    elif arm == "OneWay_Injection":
        cfg = BidirectionalConfig(
            max_rounds=1,
            crystal_steps_per_round=6,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=360,
            fluid_min_epochs=50,
            fluid_patience=45,
            injection_mode="calibrated_gated",
            enable_fluid_to_crystal=False,
            enable_rebalance=True,
            enable_reversibility=True,
            enable_backward_prune=True,
            **base,
        )
    elif arm == "Abl_NoRebalance":
        cfg = BidirectionalConfig(
            max_rounds=3,
            crystal_steps_per_round=3,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=120,
            fluid_min_epochs=40,
            fluid_patience=25,
            injection_mode="calibrated_gated",
            enable_fluid_to_crystal=True,
            enable_rebalance=False,
            enable_reversibility=False,
            enable_backward_prune=True,
            **base,
        )
    elif arm == "Abl_WideUncalibrated":
        cfg = BidirectionalConfig(
            max_rounds=3,
            crystal_steps_per_round=3,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=120,
            fluid_min_epochs=40,
            fluid_patience=25,
            injection_mode="wide_uncalibrated",
            injection_min_screen_gain=0.0,
            enable_fluid_to_crystal=True,
            enable_rebalance=True,
            enable_reversibility=True,
            enable_backward_prune=True,
            **base,
        )
    else:
        raise ValueError(f"Unknown arm={arm!r}")

    t0 = time.perf_counter()
    model = BidirectionalResidualAbstractor(
        ds["X_tr"], ds["y_tr"], ds["X_sc"], ds["y_sc"], ds["X_cf"], ds["y_cf"],
        config=cfg,
        feature_names=ds["feature_names"],
    )
    rep = model.fit()
    ev_id = model.evaluate_split(ds["X_id"], ds["y_id"])
    ev_ood = model.evaluate_split(ds["X_ood"], ds["y_ood"])
    wall = time.perf_counter() - t0

    last_comp = rep.rounds[-1].complexity.to_dict() if rep.rounds else {}
    round_traj = [
        {
            "round": rd.round_idx,
            "n_crystal": rd.n_crystal_features,
            "accepted": rd.accepted_this_round,
            "origins": rd.accepted_origins,
            "pruned": rd.pruned_this_round,
            "rolled_back": rd.rolled_back,
            "alpha": round(rd.fluid_alpha_active, 4),
            "confirm_joint_rmse": round(rd.confirm_joint_rmse, 4),
            "confirm_crystal_rmse": round(rd.confirm_crystal_rmse, 4),
            "ic_var": round(rd.interpretable_coverage_var, 4),
            "resid_var_ratio": round(rd.complexity.residual_var_ratio, 4),
            "grad_h1": round(rd.complexity.grad_energy_h1, 4),
            "hess_h2": round(rd.complexity.hessian_energy_h2, 4),
            "weight_norm": round(rd.complexity.weight_frobenius_norm, 4),
            "hidden_rank": round(rd.complexity.hidden_effective_rank, 4),
            "rbb_r2": round(rd.complexity.combined_rbb_r2, 4),
        }
        for rd in rep.rounds
    ]

    # Exact target token recovery rate (when known ground-truth symbolic tokens exist)
    exp_toks = ds["expected_symbolic_tokens"]
    feat_set = set(rep.final_crystal_features)
    n_tok_hit = 0
    for tok in exp_toks:
        if tok in feat_set:
            n_tok_hit += 1
        elif tok == "eki_product_0_1_2" and any("pair_prod_0_1" in f and "linear_2" in f for f in feat_set):
            n_tok_hit += 1
    tok_recall = (float(n_tok_hit) / float(len(exp_toks))) if exp_toks else float("nan")

    return {
        "regime": regime,
        "arm": arm,
        "seed": int(seed),
        "id": ev_id,
        "ood": ev_ood,
        "final_crystal_features": rep.final_crystal_features,
        "final_crystal_origins": rep.final_crystal_origins,
        "n_crystal_features": len(rep.final_crystal_features),
        "n_neural_discovered": rep.n_neural_discovered_features,
        "n_compositional": rep.n_compositional_features,
        "n_pruned": rep.n_pruned_features,
        "n_rollbacks": rep.n_rollbacks,
        "fluid_alpha": rep.final_fluid_alpha,
        "fluid_retained": rep.final_fluid_retained,
        "confounder_standalone_r2": rep.confounder_standalone_r2,
        "token_recall": None if math.isnan(tok_recall) else round(tok_recall, 4),
        "complexity": last_comp,
        "unexplained_opportunity": rep.unexplained_opportunity,
        "rounds": round_traj,
        "wall_seconds": round(wall, 3),
    }


def main() -> None:
    regimes = [
        "R1_pure_null",
        "R2_confounder_leakage",
        "R3_pure_symbolic_ood",
        "R4_interaction_only_xor3",
        "R5_coupled_mult_synergy",
        "R6_masked_weak_plus_dense",
        "R7_pure_dense_nonabstract",
        "R8_regime_sign_shift_ood",
        "R9_real_esol_solubility",
    ]
    arms = [
        "Neural_Only",
        "Symbolic_Only",
        "Residual_Stacking",
        "OneWay_Injection",
        "Abl_NoRebalance",
        "Abl_WideUncalibrated",
        "Bidirectional_HASA",
        "Bidirectional_MDL",
        "Bidirectional_MDL_HS",
    ]
    seeds = [42, 43, 44, 45, 46]

    jobs = [(r, a, s) for r in regimes for a in arms for s in seeds]
    print(f"Running {len(jobs)} matched-budget runs ({len(regimes)} regimes x {len(arms)} arms x {len(seeds)} seeds)...")
    t0 = time.perf_counter()

    results: List[Dict[str, Any]] = []
    max_workers = min(12, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(run_single_job, j): j for j in jobs}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 35 == 0 or done == len(jobs):
                print(f"  completed {done}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)")

    results.sort(key=lambda r: (regimes.index(r["regime"]), arms.index(r["arm"]), r["seed"]))

    # Aggregate mean +/- std per (regime, arm)
    summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    tsv_rows: List[List[str]] = []
    header = [
        "regime", "arm", "n_seeds",
        "id_rmse_mean", "id_rmse_sd", "id_r2_mean", "id_nll_bits",
        "ood_rmse_mean", "ood_rmse_sd", "ood_r2_mean", "ood_cat_pct", "ood_q99",
        "ic_var_mean", "ic_r2_mean", "fluid_alpha_mean", "fluid_retained_pct",
        "n_crystal_mean", "n_neural_disc_mean", "n_pruned_mean", "token_recall",
        "grad_h1_mean", "hess_h2_mean", "weight_norm_mean", "hidden_rank_mean",
        "resid_var_ratio", "rbb_r2_mean", "wall_s_mean",
    ]
    tsv_rows.append(header)

    for reg in regimes:
        summary[reg] = {}
        print(f"\n=== {reg} ===")
        print(
            f"{'Arm':<21} | {'ID_RMSE':>11} | {'OOD_RMSE':>11} | {'OOD_Cat%':>8} | "
            f"{'IC_var':>6} | {'alpha':>5} | {'H2_Hess':>7} | {'Rank':>5} | {'#Cryst':>6} | {'TokRec':>6}"
        )
        print("-" * 116)
        for arm in arms:
            sub = [r for r in results if r["regime"] == reg and r["arm"] == arm]
            def _ms(vals: Sequence[float]) -> Tuple[float, float]:
                arr = np.asarray(vals, dtype=np.float64)
                return float(np.mean(arr)), float(np.std(arr))

            id_rmse_m, id_rmse_s = _ms([r["id"]["rmse"] for r in sub])
            id_r2_m, _ = _ms([r["id"]["r2"] for r in sub])
            id_nll_m, _ = _ms([r["id"]["nll_bits"] for r in sub])
            ood_rmse_m, ood_rmse_s = _ms([r["ood"]["rmse"] for r in sub])
            ood_r2_m, _ = _ms([r["ood"]["r2"] for r in sub])
            ood_cat_m, _ = _ms([100.0 * r["ood"]["cat_rate"] for r in sub])
            ood_q99_m, _ = _ms([r["ood"]["q99_err"] for r in sub])
            ic_var_m, _ = _ms([r["id"]["interpretable_coverage_var"] for r in sub])
            ic_r2_m, _ = _ms([r["id"]["interpretable_coverage_r2"] for r in sub])
            alpha_m, _ = _ms([r["fluid_alpha"] for r in sub])
            ret_pct = 100.0 * float(np.mean([1.0 if r["fluid_retained"] else 0.0 for r in sub]))
            ncryst_m, _ = _ms([r["n_crystal_features"] for r in sub])
            nnd_m, _ = _ms([r["n_neural_discovered"] for r in sub])
            npr_m, _ = _ms([r["n_pruned"] for r in sub])
            tok_vals = [r["token_recall"] for r in sub if r["token_recall"] is not None]
            tok_m = float(np.mean(tok_vals)) if tok_vals else float("nan")
            h1_m, _ = _ms([r["complexity"].get("grad_energy_h1", 0.0) for r in sub])
            h2_m, _ = _ms([r["complexity"].get("hessian_energy_h2", 0.0) for r in sub])
            wn_m, _ = _ms([r["complexity"].get("weight_frobenius_norm", 0.0) for r in sub])
            rk_m, _ = _ms([r["complexity"].get("hidden_effective_rank", 0.0) for r in sub])
            rv_m, _ = _ms([r["complexity"].get("residual_var_ratio", 1.0) for r in sub])
            rbb_m, _ = _ms([r["complexity"].get("combined_rbb_r2", 0.0) for r in sub])
            w_m, _ = _ms([r["wall_seconds"] for r in sub])

            agg = {
                "n_seeds": len(sub),
                "id_rmse_mean": round(id_rmse_m, 4), "id_rmse_sd": round(id_rmse_s, 4),
                "id_r2_mean": round(id_r2_m, 4), "id_nll_bits": round(id_nll_m, 4),
                "ood_rmse_mean": round(ood_rmse_m, 4), "ood_rmse_sd": round(ood_rmse_s, 4),
                "ood_r2_mean": round(ood_r2_m, 4), "ood_cat_pct": round(ood_cat_m, 2),
                "ood_q99": round(ood_q99_m, 4),
                "ic_var_mean": round(ic_var_m, 4), "ic_r2_mean": round(ic_r2_m, 4),
                "fluid_alpha_mean": round(alpha_m, 4), "fluid_retained_pct": round(ret_pct, 1),
                "n_crystal_mean": round(ncryst_m, 2), "n_neural_disc_mean": round(nnd_m, 2),
                "n_pruned_mean": round(npr_m, 2),
                "token_recall": None if math.isnan(tok_m) else round(tok_m, 4),
                "grad_h1_mean": round(h1_m, 4), "hess_h2_mean": round(h2_m, 4),
                "weight_norm_mean": round(wn_m, 4), "hidden_rank_mean": round(rk_m, 2),
                "resid_var_ratio": round(rv_m, 4), "rbb_r2_mean": round(rbb_m, 4),
                "wall_s_mean": round(w_m, 3),
            }
            summary[reg][arm] = agg
            tok_s = "-" if math.isnan(tok_m) else f"{tok_m:6.2f}"
            print(
                f"{arm:<21} | {id_rmse_m:5.3f}±{id_rmse_s:4.3f} | {ood_rmse_m:5.3f}±{ood_rmse_s:4.3f} | "
                f"{ood_cat_m:7.1f}% | {ic_var_m:6.2f} | {alpha_m:5.2f} | {h2_m:7.2f} | {rk_m:5.1f} | {ncryst_m:6.1f} | {tok_s}"
            )
            tsv_rows.append([
                reg, arm, str(len(sub)),
                f"{id_rmse_m:.4f}", f"{id_rmse_s:.4f}", f"{id_r2_m:.4f}", f"{id_nll_m:.4f}",
                f"{ood_rmse_m:.4f}", f"{ood_rmse_s:.4f}", f"{ood_r2_m:.4f}", f"{ood_cat_m:.2f}", f"{ood_q99_m:.4f}",
                f"{ic_var_m:.4f}", f"{ic_r2_m:.4f}", f"{alpha_m:.4f}", f"{ret_pct:.1f}",
                f"{ncryst_m:.2f}", f"{nnd_m:.2f}", f"{npr_m:.2f}", "" if math.isnan(tok_m) else f"{tok_m:.4f}",
                f"{h1_m:.4f}", f"{h2_m:.4f}", f"{wn_m:.4f}", f"{rk_m:.2f}",
                f"{rv_m:.4f}", f"{rbb_m:.4f}", f"{w_m:.3f}",
            ])

    out_dir = BENCH_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "regimes": regimes,
            "arms": arms,
            "seeds": seeds,
            "total_runs": len(results),
            "wall_seconds": round(time.perf_counter() - t0, 2),
        },
        "summary": summary,
        "runs": results,
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (out_dir / "LEADERBOARD.tsv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerows(tsv_rows)

    print(f"\nSaved {out_dir / 'benchmark_results.json'} and {out_dir / 'LEADERBOARD.tsv'} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
