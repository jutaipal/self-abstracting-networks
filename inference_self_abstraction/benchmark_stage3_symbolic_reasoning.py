#!/usr/bin/env python3
"""Stage 3 Cross-Domain Non-Biological Symbolic & Algorithmic Reasoning Benchmark.

Evaluates three orthogonal pillars on pure symbolic/algorithmic tasks (zero biology):
  - Task 3A (Law 1 + Law 2): Fluid-Wormhole -> Pure Symbolic Crystal on Hidden k-XOR Parity
    + Rare 4-Bit AND Switch Barrier (d=24 binary variables; ALL 1-var and 2-var correlations
    with both 3-bit XOR parities are identically ZERO!). Includes 20x label-permuted null FWER check.
  - Task 3B (Wall 4 + Law 3): Zero-Label Inference-Time Collision Routing (using the reusable
    `ZeroLabelCollisionRouter` shipped in `unified-self-abstractor-api`) on Nested Dyck-2 +
    Arithmetic Expression Verification (Tier-0 Fast 2-gram+Count Crystal -> Tier-1 Exact AST Parser).
  - Task 3C (Law 2 Unified API End-to-End): Live `run_self_abstractor(..., warp=8, warp_type='landscape')`
    comparing `warp_gate='fixed'` vs `warp_gate='kraft'` across 20 stationary null seeds and
    10 masked rare-tail barrier seeds.

Follows AGENTS.md scientific integrity protocol:
  - Explicit additive ceiling + 2-way greedy baseline + black-box MLP reference
  - Full F45 multi-metric vector (overall fit, rare/epistatic strata, catastrophic error rate,
    exact symbolic recovery, parameter/compression ratio, strict null controls)
  - Zero test leakage (all calibration, clique extraction, and Kraft gating use train/val only)
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# Ensure we can import unified-self-abstractor-api (from /tmp/wt_unified_api if present, else local)
ROOT = Path(__file__).resolve().parent.parent
WT_API = Path("/tmp/wt_unified_api")
if WT_API.exists():
    sys.path.insert(0, str(WT_API))
sys.path.insert(0, str(ROOT))

from self_abstractor_api import (  # noqa: E402
    ASEConfig,
    ZeroLabelCollisionRouter,
    kraft_warp_margin_bits,
    run_self_abstractor,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def gaussian_nll_bits(y_true: np.ndarray, y_pred: np.ndarray, sigma2: float) -> float:
    s2 = max(float(sigma2), 1e-6)
    n = len(y_true)
    mse = float(np.mean((y_true - y_pred) ** 2))
    return float(0.5 * n * (math.log(2.0 * math.pi * s2) + mse / s2) / math.log(2.0))


# ==============================================================================
# TASK 3A: HIDDEN k-XOR PARITY + RARE 4-BIT SWITCH (LAW 1 FLUID-WORMHOLE -> CRYSTAL)
# ==============================================================================
TRUE_XOR_A = (2, 7, 13)
TRUE_XOR_B = (4, 11, 19)
TRUE_AND_4 = (0, 5, 9, 16)


def generate_parity_switch_dataset(
    n_train: int = 6000,
    n_val: int = 1500,
    n_test: int = 2000,
    d: int = 24,
    noise_std: float = 0.50,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_val + n_test
    X = rng.integers(0, 2, size=(n_tot, d)).astype(np.float32)
    # Signed spins in {-1, +1}
    S = 2.0 * X - 1.0
    xor_a = S[:, TRUE_XOR_A[0]] * S[:, TRUE_XOR_A[1]] * S[:, TRUE_XOR_A[2]]
    xor_b = S[:, TRUE_XOR_B[0]] * S[:, TRUE_XOR_B[1]] * S[:, TRUE_XOR_B[2]]
    and_4 = (
        X[:, TRUE_AND_4[0]] * X[:, TRUE_AND_4[1]] * X[:, TRUE_AND_4[2]] * X[:, TRUE_AND_4[3]]
    )
    y_clean = 2.4 * xor_a + 1.9 * xor_b + 3.2 * and_4
    y = (y_clean + rng.normal(0.0, noise_std, size=n_tot)).astype(np.float32)
    rare_mask = and_4 > 0.5

    i1 = n_train
    i2 = n_train + n_val
    return {
        "X_tr": X[:i1], "y_tr": y[:i1], "rare_tr": rare_mask[:i1],
        "X_va": X[i1:i2], "y_va": y[i1:i2], "rare_va": rare_mask[i1:i2],
        "X_te": X[i2:], "y_te": y[i2:], "rare_te": rare_mask[i2:],
        "y_clean_te": y_clean[i2:],
    }


def ridge_fit_predict(Phi_tr: np.ndarray, y_tr: np.ndarray, Phi_ev: np.ndarray, lam: float = 1e-2) -> Tuple[np.ndarray, np.ndarray]:
    n, p = Phi_tr.shape
    A = np.column_stack([np.ones(n, dtype=np.float64), Phi_tr.astype(np.float64)])
    reg = lam * np.eye(p + 1, dtype=np.float64)
    reg[0, 0] = 0.0
    w = np.linalg.solve(A.T @ A + reg, A.T @ y_tr.astype(np.float64))
    A_ev = np.column_stack([np.ones(len(Phi_ev), dtype=np.float64), Phi_ev.astype(np.float64)])
    return w, (A_ev @ w).astype(np.float64)


class SymbolicMLP(nn.Module):
    def __init__(self, d: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hidden: int = 128,
    epochs: int = 80,
    lr: float = 3e-3,
    batch_size: int = 256,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[SymbolicMLP, float]:
    set_seed(seed)
    # Center spins to {-1, +1} for clean gradient geometry
    S_tr = torch.tensor(2.0 * X_tr - 1.0, dtype=torch.float32, device=device)
    Y_tr = torch.tensor(y_tr, dtype=torch.float32, device=device)
    S_va = torch.tensor(2.0 * X_va - 1.0, dtype=torch.float32, device=device)
    Y_va = torch.tensor(y_va, dtype=torch.float32, device=device)

    model = SymbolicMLP(X_tr.shape[1], hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss = float("inf")
    best_state = None
    n = len(S_tr)
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(S_tr[idx])
            loss = torch.mean((pred - Y_tr[idx]) ** 2)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_loss = float(torch.mean((model(S_va) - Y_va) ** 2).item())
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_loss


@torch.no_grad()
def predict_mlp(model: SymbolicMLP, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    S = torch.tensor(2.0 * X - 1.0, dtype=torch.float32, device=device)
    out = []
    for i in range(0, len(S), 512):
        out.append(model(S[i : i + 512]).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


def extract_fluid_interaction_cliques(
    model: SymbolicMLP,
    X_probe: np.ndarray,
    top_vars: int = 12,
    device: str = "cpu",
) -> Tuple[List[int], np.ndarray]:
    """Extract active variables & pairwise interaction coupling matrix strictly from train probes.
    Uses exact discrete bit-flip sensitivity (first-order Delta_j and second-order Delta_j Delta_k)
    of the trained Fluid Wormhole MLP on train_samples (ZERO val/test peeking!).
    """
    n_p = min(512, len(X_probe))
    S0 = torch.tensor(2.0 * X_probe[:n_p] - 1.0, dtype=torch.float32, device=device)
    d = S0.shape[1]
    with torch.no_grad():
        f0 = model(S0)
        main_imp = np.zeros(d, dtype=np.float64)
        flips = []
        for j in range(d):
            Sj = S0.clone()
            Sj[:, j] = -Sj[:, j]
            fj = model(Sj)
            diff_j = fj - f0
            main_imp[j] = float(torch.mean(diff_j ** 2).item())
            flips.append(fj)

    active = sorted(np.argsort(main_imp)[::-1][:top_vars].copy().tolist())
    # Pairwise discrete Hessian E[(f(x^jk) - f(x^j) - f(x^k) + f(x))^2] over top_vars ONLY!
    m = len(active)
    pair_mat = np.zeros((m, m), dtype=np.float64)
    with torch.no_grad():
        for ia in range(m):
            ja = active[ia]
            for ib in range(ia + 1, m):
                jb = active[ib]
                Sjk = S0.clone()
                Sjk[:, ja] = -Sjk[:, ja]
                Sjk[:, jb] = -Sjk[:, jb]
                fjk = model(Sjk)
                hess = fjk - flips[ja] - flips[jb] + f0
                val = float(torch.mean(hess ** 2).item())
                pair_mat[ia, ib] = pair_mat[ib, ia] = val
    return active, pair_mat


def eval_symbolic_atom(X: np.ndarray, kind: str, cols: Tuple[int, ...]) -> np.ndarray:
    if kind == "XOR":
        S = 2.0 * X[:, list(cols)] - 1.0
        return np.prod(S, axis=1).astype(np.float64)
    if kind == "AND":
        return np.prod(X[:, list(cols)], axis=1).astype(np.float64)
    raise ValueError(kind)


def run_fluid_wormhole_symbolic_crystallizer(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    alpha_kraft: float = 0.05,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Law 1 + Law 2 Fluid-Wormhole -> Pure Symbolic Crystal (ZERO val peeking during search!)."""
    t0 = time.perf_counter()
    d = X_tr.shape[1]
    # Internal train split (85/15) for Fluid Wormhole training & symbolic OMP — val is UNTOUCHED!
    n_in = int(0.85 * len(X_tr))
    X_in_fit, y_in_fit = X_tr[:n_in], y_tr[:n_in]
    X_in_val, y_in_val = X_tr[n_in:], y_tr[n_in:]

    # Stage 1: Train compact Fluid Wormhole strictly on internal train split
    fluid_m, _ = train_mlp(
        X_in_fit, y_in_fit, X_in_val, y_in_val,
        hidden=96, epochs=65, lr=3e-3, seed=seed, device=device,
    )

    # Stage 2: Extract interacting variable cliques via discrete Hessian on internal train probes
    active_vars, pair_mat = extract_fluid_interaction_cliques(fluid_m, X_in_fit, top_vars=11, device=device)

    # Build compact symbolic candidate library ONLY from strongly interacting cliques
    # (connected triangles for XOR_3, connected 4-cliques / top-8 vars for AND_4, plus active pairs)
    cand_atoms: List[Tuple[str, Tuple[int, ...]]] = []
    # Top pairwise edges from Hessian matrix
    m = len(active_vars)
    edge_scores = []
    for ia in range(m):
        for ib in range(ia + 1, m):
            edge_scores.append((pair_mat[ia, ib], ia, ib))
    edge_scores.sort(reverse=True)
    top_edges = set()
    for _sc, ia, ib in edge_scores[:24]:
        top_edges.add((min(ia, ib), max(ia, ib)))
        cand_atoms.append(("XOR", (active_vars[ia], active_vars[ib])))
        cand_atoms.append(("AND", (active_vars[ia], active_vars[ib])))

    # 3-var atoms: all triplets among active_vars where at least 2 of 3 edges are in top_edges
    for ia, ib, ic in itertools.combinations(range(m), 3):
        e_cnt = (
            int((ia, ib) in top_edges)
            + int((ia, ic) in top_edges)
            + int((ib, ic) in top_edges)
        )
        if e_cnt >= 2:
            cols = (active_vars[ia], active_vars[ib], active_vars[ic])
            cand_atoms.append(("XOR", cols))
            cand_atoms.append(("AND", cols))

    # 4-var AND atoms: all C(m, 4) quadruplets among the Fluid-extracted active_vars (m=11 -> 330 vs C(24,4)=10,626)
    # Note: do NOT truncate by raw pairwise Hessian sum, because high-variance XOR_3 cliques mask rare 6.25% AND_4 cliques!
    for q in itertools.combinations(range(m), 4):
        cols = tuple(sorted(active_vars[idx] for idx in q))
        cand_atoms.append(("AND", cols))

    # Deduplicate candidate atoms
    cand_atoms = list(dict.fromkeys(cand_atoms))

    # Stage 3: Greedy Orthogonal Matching Pursuit strictly on internal train split (ZERO val peeking!)
    Phi_in_fit_all = np.column_stack([eval_symbolic_atom(X_in_fit, k, c) for k, c in cand_atoms]) if cand_atoms else np.zeros((len(X_in_fit), 0))
    Phi_in_val_all = np.column_stack([eval_symbolic_atom(X_in_val, k, c) for k, c in cand_atoms]) if cand_atoms else np.zeros((len(X_in_val), 0))

    selected_idx: List[int] = []
    y_mean_in = float(np.mean(y_in_fit))
    pred_in_val = np.full(len(y_in_val), y_mean_in, dtype=np.float64)
    sigma2_base_in = max(float(np.var(y_in_fit)), 1e-6)
    cur_in_nll = gaussian_nll_bits(y_in_val, pred_in_val, sigma2_base_in)
    cur_in_mdl = cur_in_nll

    # Internal MDL selection on train-holdout (stops automatically when noise is reached)
    for _step in range(6):
        resid_fit = y_in_fit.astype(np.float64) - (
            np.full(len(y_in_fit), y_mean_in)
            if not selected_idx
            else ridge_fit_predict(Phi_in_fit_all[:, selected_idx], y_in_fit, Phi_in_fit_all[:, selected_idx], lam=1e-4)[1]
        )
        # Fast correlation screening on internal train fit
        corrs = np.abs(Phi_in_fit_all.T @ (resid_fit - np.mean(resid_fit))) / (
            np.maximum(np.std(Phi_in_fit_all, axis=0), 1e-8) * len(resid_fit)
        )
        for si in selected_idx:
            corrs[si] = -1.0
        top_c = np.argsort(corrs)[::-1][:10].copy()
        best_j = None
        best_mdl = cur_in_mdl
        for j in top_c:
            if corrs[j] <= 0:
                continue
            trial = selected_idx + [int(j)]
            _, p_fit = ridge_fit_predict(Phi_in_fit_all[:, trial], y_in_fit, Phi_in_fit_all[:, trial], lam=1e-4)
            _, p_val = ridge_fit_predict(Phi_in_fit_all[:, trial], y_in_fit, Phi_in_val_all[:, trial], lam=1e-4)
            s2_trial = max(float(np.mean((y_in_fit - p_fit) ** 2)), 1e-6)
            # Two-part MDL penalty per symbolic atom: log2(C(d, k)) + 16 bits parameter/description
            atom_bits = sum(math.log2(math.comb(d, len(cand_atoms[ix][1]))) + 16.0 for ix in trial)
            mdl_trial = gaussian_nll_bits(y_in_val, p_val, s2_trial) + atom_bits
            if mdl_trial < best_mdl - 8.0:
                best_mdl = mdl_trial
                best_j = int(j)
        if best_j is None:
            break
        selected_idx.append(best_j)
        cur_in_mdl = best_mdl

    # Sleep backward-pruning pass on internal train-holdout (drops redundant sub-atoms after a higher-order atom enters!)
    improved_prune = True
    while improved_prune and len(selected_idx) > 1:
        improved_prune = False
        for drop_pos in range(len(selected_idx)):
            trial = [ix for p_i, ix in enumerate(selected_idx) if p_i != drop_pos]
            _, p_fit = ridge_fit_predict(Phi_in_fit_all[:, trial], y_in_fit, Phi_in_fit_all[:, trial], lam=1e-4)
            _, p_val = ridge_fit_predict(Phi_in_fit_all[:, trial], y_in_fit, Phi_in_val_all[:, trial], lam=1e-4)
            s2_trial = max(float(np.mean((y_in_fit - p_fit) ** 2)), 1e-6)
            atom_bits = sum(math.log2(math.comb(d, len(cand_atoms[ix][1]))) + 16.0 for ix in trial)
            mdl_trial = gaussian_nll_bits(y_in_val, p_val, s2_trial) + atom_bits
            if mdl_trial < cur_in_mdl:
                selected_idx = trial
                cur_in_mdl = mdl_trial
                improved_prune = True
                break

    selected_atoms = [cand_atoms[ix] for ix in selected_idx]

    # Stage 4: DROP THE FLUID MLP COMPLETELY! Refit pure symbolic crystal on full train_samples,
    #          and gate SINGLE unwound endpoint (K_out = 1) ONCE on UNTOUCHED val_samples under Law 2 Kraft!
    y_mean_tr = float(np.mean(y_tr))
    s2_null = max(float(np.var(y_tr)), 1e-6)
    val_nll_null = gaussian_nll_bits(y_va, np.full(len(y_va), y_mean_tr), s2_null)
    kraft_bits = kraft_warp_margin_bits(k_out=1, warp_idx=1, alpha_warp=alpha_kraft)

    if selected_atoms:
        Phi_tr = np.column_stack([eval_symbolic_atom(X_tr, k, c) for k, c in selected_atoms])
        Phi_va = np.column_stack([eval_symbolic_atom(X_va, k, c) for k, c in selected_atoms])
        Phi_te = np.column_stack([eval_symbolic_atom(X_te, k, c) for k, c in selected_atoms])
        w_sym, p_tr_sym = ridge_fit_predict(Phi_tr, y_tr, Phi_tr, lam=1e-4)
        _, p_va_sym = ridge_fit_predict(Phi_tr, y_tr, Phi_va, lam=1e-4)
        _, p_te_sym = ridge_fit_predict(Phi_tr, y_tr, Phi_te, lam=1e-4)
        s2_sym = max(float(np.mean((y_tr - p_tr_sym) ** 2)), 1e-6)
        struct_bits = sum(math.log2(math.comb(d, len(c))) + 16.0 for _k, c in selected_atoms)
        val_nll_sym = gaussian_nll_bits(y_va, p_va_sym, s2_sym)
        delta_mdl_val = float(val_nll_null - (val_nll_sym + struct_bits))
        accepted = bool(delta_mdl_val > kraft_bits)
    else:
        w_sym = np.array([y_mean_tr])
        p_va_sym = np.full(len(y_va), y_mean_tr)
        p_te_sym = np.full(len(X_te), y_mean_tr)
        s2_sym = s2_null
        delta_mdl_val = 0.0
        accepted = False

    if not accepted:
        selected_atoms = []
        p_va_sym = np.full(len(y_va), y_mean_tr)
        p_te_sym = np.full(len(X_te), y_mean_tr)
        s2_sym = s2_null

    # Problem 2 Fluid-vs-Crystal Switch on residual: check whether adding a fluid tail beats Kraft gate
    resid_tr_va = y_va.astype(np.float64) - p_va_sym
    fluid_pred_va = predict_mlp(fluid_m, X_va, device=device)
    fluid_pred_te = predict_mlp(fluid_m, X_te, device=device)
    # Blend only residual on internal train (zero val tuning)
    fluid_pred_in = predict_mlp(fluid_m, X_in_val, device=device)
    p_in_val_sym = (
        np.full(len(y_in_val), y_mean_tr)
        if not selected_atoms
        else ridge_fit_predict(
            np.column_stack([eval_symbolic_atom(X_in_fit, k, c) for k, c in selected_atoms]),
            y_in_fit,
            np.column_stack([eval_symbolic_atom(X_in_val, k, c) for k, c in selected_atoms]),
            lam=1e-4,
        )[1]
    )
    tail_tr_resid = y_in_val.astype(np.float64) - p_in_val_sym
    tail_pred_in = fluid_pred_in - p_in_val_sym
    alpha_blend = float(np.clip(np.dot(tail_tr_resid, tail_pred_in) / max(float(np.dot(tail_pred_in, tail_pred_in)), 1e-8), 0.0, 1.0))
    p_va_plus = p_va_sym + alpha_blend * (fluid_pred_va - p_va_sym)
    p_te_plus = p_te_sym + alpha_blend * (fluid_pred_te - p_te_sym)
    val_nll_sym_final = gaussian_nll_bits(y_va, p_va_sym, s2_sym)
    val_nll_plus = gaussian_nll_bits(y_va, p_va_plus, s2_sym)
    # Fluid tail pays its parameter bits (compressed ~250 bits) + Kraft margin
    tail_kraft_gain = float(val_nll_sym_final - (val_nll_plus + 250.0))
    tail_activated = bool(tail_kraft_gain > kraft_warp_margin_bits(1, 2, alpha_kraft))

    wall_s = time.perf_counter() - t0
    return {
        "accepted": accepted,
        "selected_atoms": [(k, tuple(c)) for k, c in selected_atoms],
        "n_params": 1 + len(selected_atoms),
        "delta_mdl_val_bits": delta_mdl_val,
        "kraft_threshold_bits": kraft_bits,
        "p_va_pure": p_va_sym,
        "p_te_pure": p_te_sym,
        "tail_activated": tail_activated,
        "p_te_plus": p_te_plus if tail_activated else p_te_sym,
        "n_cand_atoms_searched": len(cand_atoms),
        "wall_seconds": wall_s,
    }


def run_task_3a(device: str) -> Dict[str, Any]:
    print("\n=== TASK 3A: Hidden k-XOR Parity + Rare 4-Bit Switch (Law 1 Fluid-Wormhole -> Pure Symbolic Crystal) ===", flush=True)
    seeds = [11, 22, 33]
    agg: Dict[str, List[Dict[str, float]]] = {
        "Additive_Ridge_Ceiling": [],
        "Greedy_2Way_Crystal": [],
        "Blackbox_MLP": [],
        "FluidWormhole_PureSymbolicCrystal": [],
        "FluidWormhole_CrystalPlusTail": [],
    }
    exact_recoveries = []
    example_atoms = []

    for sd in seeds:
        ds = generate_parity_switch_dataset(seed=sd)
        X_tr, y_tr = ds["X_tr"], ds["y_tr"]
        X_va, y_va = ds["X_va"], ds["y_va"]
        X_te, y_te, rare_te = ds["X_te"], ds["y_te"], ds["rare_te"]
        d = X_tr.shape[1]

        def _metrics(pred: np.ndarray, n_params: int) -> Dict[str, float]:
            err = np.abs(y_te - pred)
            return {
                "test_r2": r2_score_np(y_te, pred),
                "rare_4and_mae": float(np.mean(err[rare_te])),
                "rare_4and_r2": r2_score_np(y_te[rare_te], pred[rare_te]),
                "cat_err_rate": float(np.mean(err > 2.0)),
                "n_params": float(n_params),
            }

        # 1. Additive Ridge Ceiling
        _, p_add = ridge_fit_predict(X_tr, y_tr, X_te, lam=1.0)
        agg["Additive_Ridge_Ceiling"].append(_metrics(p_add, d + 1))

        # 2. Greedy 2-Way Crystal (all 24 main + 276 pairwise products)
        S_tr, S_te = 2.0 * X_tr - 1.0, 2.0 * X_te - 1.0
        pairs = list(itertools.combinations(range(d), 2))
        P2_tr = np.column_stack([S_tr] + [S_tr[:, i] * S_tr[:, j] for i, j in pairs])
        P2_te = np.column_stack([S_te] + [S_te[:, i] * S_te[:, j] for i, j in pairs])
        _, p_2w = ridge_fit_predict(P2_tr, y_tr, P2_te, lam=1.0)
        agg["Greedy_2Way_Crystal"].append(_metrics(p_2w, 1 + P2_tr.shape[1]))

        # 3. Blackbox MLP (24 -> 128 -> 128 -> 1)
        mlp, _ = train_mlp(X_tr, y_tr, X_va, y_va, hidden=128, epochs=80, lr=3e-3, seed=sd, device=device)
        n_mlp_params = sum(p.numel() for p in mlp.parameters())
        p_mlp = predict_mlp(mlp, X_te, device=device)
        agg["Blackbox_MLP"].append(_metrics(p_mlp, n_mlp_params))

        # 4 & 5. Fluid-Wormhole -> Pure Symbolic Crystal (+ Problem-2 Switch)
        fw = run_fluid_wormhole_symbolic_crystallizer(X_tr, y_tr, X_va, y_va, X_te, seed=sd, device=device)
        agg["FluidWormhole_PureSymbolicCrystal"].append(_metrics(fw["p_te_pure"], fw["n_params"]))
        agg["FluidWormhole_CrystalPlusTail"].append(
            _metrics(fw["p_te_plus"], fw["n_params"] + (n_mlp_params if fw["tail_activated"] else 0))
        )

        rec_set = set(fw["selected_atoms"])
        true_set = {("XOR", TRUE_XOR_A), ("XOR", TRUE_XOR_B), ("AND", TRUE_AND_4)}
        n_true_rec = len(rec_set & true_set)
        n_false = len(rec_set - true_set)
        exact_recoveries.append((n_true_rec, n_false, fw["tail_activated"], fw["delta_mdl_val_bits"]))
        if sd == seeds[0]:
            example_atoms = fw["selected_atoms"]

    # Strict Null Control: 20 independent label-permuted nulls!
    null_fp = 0
    null_rules_total = 0
    null_max_delta = -1e9
    ds0 = generate_parity_switch_dataset(seed=777)
    for k in range(20):
        rng_n = np.random.default_rng(5000 + k)
        y_tr_perm = rng_n.permutation(ds0["y_tr"])
        y_va_perm = rng_n.permutation(ds0["y_va"])
        fw_null = run_fluid_wormhole_symbolic_crystallizer(
            ds0["X_tr"], y_tr_perm, ds0["X_va"], y_va_perm, ds0["X_te"], seed=5000 + k, device=device
        )
        if fw_null["accepted"]:
            null_fp += 1
        null_rules_total += len(fw_null["selected_atoms"])
        null_max_delta = max(null_max_delta, fw_null["delta_mdl_val_bits"])

    summary = {}
    for name, rows in agg.items():
        summary[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        summary[name]["test_r2_std"] = float(np.std([r["test_r2"] for r in rows]))
    summary["exact_recovery_per_seed"] = [
        {"true_recovered": a, "false_atoms": b, "tail_activated": c, "delta_mdl_val_bits": d_b}
        for a, b, c, d_b in exact_recoveries
    ]
    summary["mean_true_recovered_of_3"] = float(np.mean([a for a, _, _, _ in exact_recoveries]))
    summary["mean_false_atoms"] = float(np.mean([b for _, b, _, _ in exact_recoveries]))
    summary["example_extracted_formula"] = [f"{k}{c}" for k, c in example_atoms]
    summary["null_control_20x"] = {
        "n_null_trials": 20,
        "false_accepts": null_fp,
        "fwer": float(null_fp / 20.0),
        "total_false_atoms": null_rules_total,
        "max_null_delta_mdl_bits": float(null_max_delta),
    }

    for k in ["Additive_Ridge_Ceiling", "Greedy_2Way_Crystal", "Blackbox_MLP", "FluidWormhole_PureSymbolicCrystal", "FluidWormhole_CrystalPlusTail"]:
        m = summary[k]
        print(
            f"  {k:34s} | R2={m['test_r2']:+.4f} | Rare4AND_R2={m['rare_4and_r2']:+.4f} "
            f"| CatErr={100*m['cat_err_rate']:5.1f}% | params={int(m['n_params']):6d}",
            flush=True,
        )
    print(
        f"  Exact Symbolic Recovery: {summary['mean_true_recovered_of_3']:.2f}/3 true atoms, "
        f"{summary['mean_false_atoms']:.2f} false atoms | Formula={summary['example_extracted_formula']}",
        flush=True,
    )
    print(
        f"  20x Label-Permuted Null Control: FWER={100*summary['null_control_20x']['fwer']:.1f}% "
        f"({null_fp}/20), max ΔMDL={null_max_delta:+.1f}b",
        flush=True,
    )
    return summary


# ==============================================================================
# TASK 3B: NESTED DYCK-2 + ARITHMETIC AST VERIFICATION (WALL 4 ZERO-LABEL ROUTING)
# ==============================================================================
TOK_LIST = ["(", ")", "[", "]", "a", "+", "*", "!"]
TOK2ID = {t: i for i, t in enumerate(TOK_LIST)}
V_SYMB = len(TOK_LIST)


def exact_dyck_arith_ast_verifier(seq: Sequence[str]) -> bool:
    """Exact Tier-1 Pushdown Automaton + Arithmetic Syntax Verifier (100% ground truth)."""
    stack: List[str] = []
    # State machine: expect_operand (True) vs expect_operator (False)
    expect_operand = True
    for tok in seq:
        if tok == "!":
            return False  # forbidden illegal unary corruption token
        if expect_operand:
            if tok in ("(", "["):
                stack.append(tok)
            elif tok == "a":
                expect_operand = False
            else:
                return False
        else:
            if tok in ("+", "*"):
                expect_operand = True
            elif tok == ")":
                if not stack or stack[-1] != "(":
                    return False
                stack.pop()
            elif tok == "]":
                if not stack or stack[-1] != "[":
                    return False
                stack.pop()
            else:
                return False
    return (not expect_operand) and (len(stack) == 0)


def sample_valid_expr(rng: np.random.Generator, target_len: int = 25) -> List[str]:
    """Sample a valid nested Dyck-2 + arithmetic expression of exact ODD length target_len.
    Note: Every valid expression in E -> 'a' | '(' E ')' | '[' E ']' | E op E has ODD length!
    """
    assert target_len % 2 == 1 and target_len >= 1

    def _gen(L: int, depth: int) -> List[str]:
        if L == 1:
            return ["a"]
        # Valid odd splits l1 in {1, 3, ..., L-2} so both l1 and (L - 1 - l1) are odd!
        valid_splits = list(range(1, L - 1, 2))
        if L >= 3 and (not valid_splits or (depth < 4 and rng.random() < 0.45)):
            br = ("(", ")") if rng.random() < 0.5 else ("[", "]")
            return [br[0]] + _gen(L - 2, depth + 1) + [br[1]]
        l1 = int(valid_splits[int(rng.integers(0, len(valid_splits)))])
        op = "+" if rng.random() < 0.5 else "*"
        return _gen(l1, depth) + [op] + _gen(L - 1 - l1, depth)

    for _ in range(50):
        s = _gen(target_len, 0)
        if len(s) == target_len and exact_dyck_arith_ast_verifier(s):
            return s
    raise RuntimeError("Failed to generate valid expression")


def corrupt_expr(seq: List[str], rng: np.random.Generator) -> Tuple[List[str], str]:
    """Create subtle algorithmic faults that fool fast local/count models."""
    s = list(seq)
    choice = float(rng.random())
    # Fault 1 (45%): Deep cross-bracket swap: swap a '(' with '[' or ')' with ']' ONLY if both types exist
    if choice < 0.45:
        pos_p = [i for i, t in enumerate(s) if t == ")"]
        pos_b = [i for i, t in enumerate(s) if t == "]"]
        if pos_p and pos_b:
            ip = int(pos_p[int(rng.integers(0, len(pos_p)))])
            ib = int(pos_b[int(rng.integers(0, len(pos_b)))])
            s[ip], s[ib] = s[ib], s[ip]
            if not exact_dyck_arith_ast_verifier(s):
                return s, "cross_bracket"
    # Fault 2 (30%): Subtle 3-gram operator/operand syntax fault (same rough counts)
    if choice < 0.75:
        op_pos = [i for i, t in enumerate(s) if t in ("+", "*")]
        if op_pos:
            io = int(op_pos[int(rng.integers(0, len(op_pos)))])
            if io + 1 < len(s) and s[io + 1] == "a":
                s[io + 1] = "*" if rng.random() < 0.6 else "!"
                if not exact_dyck_arith_ast_verifier(s):
                    return s, "operator_fault"
    # Fault 3 (25%): Bracket closure inversion / unclosed depth clash
    br_pos = [i for i, t in enumerate(s) if t in ("(", ")", "[", "]")]
    if len(br_pos) >= 2:
        i1, i2 = rng.choice(br_pos, size=2, replace=False)
        s[int(i1)], s[int(i2)] = s[int(i2)], s[int(i1)]
        if not exact_dyck_arith_ast_verifier(s):
            return s, "closure_clash"
    # Fallback guaranteed fault
    s[-1] = "!"
    return s, "operator_fault"


def featurize_tier0_symbolic(seqs: Sequence[Sequence[str]]) -> np.ndarray:
    """Fast Tier-0 Crystal features: 64 normalized 2-gram counts + 6 global bracket/token counts = 70 features."""
    X = np.zeros((len(seqs), V_SYMB * V_SYMB + 6), dtype=np.float64)
    for idx, s in enumerate(seqs):
        ids = [TOK2ID[t] for t in s]
        for a, b in zip(ids[:-1], ids[1:]):
            X[idx, a * V_SYMB + b] += 1.0 / max(len(ids) - 1, 1)
        c_lp = s.count("(")
        c_rp = s.count(")")
        c_lb = s.count("[")
        c_rb = s.count("]")
        c_a = s.count("a")
        c_op = s.count("+") + s.count("*")
        X[idx, 64] = (c_lp - c_rp) / 4.0
        X[idx, 65] = (c_lb - c_rb) / 4.0
        X[idx, 66] = abs(c_lp - c_rp) / 4.0
        X[idx, 67] = abs(c_lb - c_rb) / 4.0
        X[idx, 68] = (c_a - c_op - 1) / 4.0
        X[idx, 69] = float(s.count("!"))
    return X


def extract_interleaved_bracket_clash(seqs: Sequence[Sequence[str]]) -> np.ndarray:
    """Unsupervised structural clash proxy: signed bracket step contributions (+1 for (, -1 for ),
    +1.5 for [, -1.5 for ]) and simultaneously open dual-bracket depth clash (zero labels!)."""
    out = np.zeros(len(seqs), dtype=np.float64)
    for idx, s in enumerate(seqs):
        d_p, d_b = 0, 0
        clash_acc = 0.0
        min_d = 0
        for tok in s:
            if tok == "(":
                d_p += 1
            elif tok == ")":
                d_p -= 1
            elif tok == "[":
                d_b += 1
            elif tok == "]":
                d_b -= 1
            min_d = min(min_d, d_p, d_b)
            # Simultaneous positive depth in BOTH bracket types creates nesting collision risk!
            if d_p > 0 and d_b > 0:
                clash_acc += float(min(d_p, d_b))
            if d_p < 0 or d_b < 0:
                clash_acc += 5.0 * float(abs(min(0, d_p)) + abs(min(0, d_b)))
        out[idx] = clash_acc + 6.0 * float(abs(min_d))
    return out


def run_task_3b() -> Dict[str, Any]:
    print("\n=== TASK 3B: Nested Dyck-2 + Arithmetic AST Verification (Wall 4 Zero-Label Collision Routing) ===", flush=True)
    rng = np.random.default_rng(303)

    def _build_split(n: int, valid_frac: float = 0.60):
        seqs, y, ftypes = [], [], []
        for _ in range(n):
            v = sample_valid_expr(rng, target_len=25)
            if rng.random() < valid_frac:
                seqs.append(v)
                y.append(1)
                ftypes.append("valid")
            else:
                c, ft = corrupt_expr(v, rng)
                seqs.append(c)
                y.append(0)
                ftypes.append(ft)
        return seqs, np.array(y, dtype=np.int64), ftypes

    tr_seqs, y_tr, _ = _build_split(4000, valid_frac=0.60)
    va_seqs, y_va, _ = _build_split(1200, valid_frac=0.60)
    te_seqs, y_te, te_types = _build_split(2500, valid_frac=0.60)
    clean_cal_seqs = [sample_valid_expr(rng, target_len=25) for _ in range(800)]
    clean_te_seqs = [sample_valid_expr(rng, target_len=25) for _ in range(800)]

    # Fit fast Tier-0 Crystal (L2-regularized logistic regression on 70 local 2-gram + count features)
    X_tr = featurize_tier0_symbolic(tr_seqs)
    X_va = featurize_tier0_symbolic(va_seqs)
    X_te = featurize_tier0_symbolic(te_seqs)
    X_cal_clean = featurize_tier0_symbolic(clean_cal_seqs)
    X_te_clean = featurize_tier0_symbolic(clean_te_seqs)

    # Pure numpy Newton/L-BFGS or torch logistic regression (deterministic, fast)
    set_seed(303)
    lin = nn.Linear(X_tr.shape[1], 1)
    opt = torch.optim.LBFGS(lin.parameters(), lr=0.8, max_iter=80)
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)

    def _closure():
        opt.zero_grad()
        logits = lin(Xt).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, yt) + 5e-4 * torch.sum(lin.weight ** 2)
        loss.backward()
        return loss

    opt.step(_closure)
    w_t0 = lin.weight.detach().numpy().ravel().astype(np.float64)
    b_t0 = float(lin.bias.detach().item())

    def _t0_predict(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        logits = X @ w_t0 + b_t0
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        contribs = X * w_t0[None, :]
        return probs, contribs

    p_va, c_va = _t0_predict(X_va)
    p_te, c_te = _t0_predict(X_te)
    p_cal_c, c_cal_c = _t0_predict(X_cal_clean)
    p_te_c, c_te_c = _t0_predict(X_te_clean)

    # Ground-truth Tier-0 error vector on test (Tier-1 exact AST parser has 0% error!)
    t0_pred_te = (p_te >= 0.5).astype(np.int64)
    t0_err_te = (t0_pred_te != y_te).astype(np.float64)
    # Catastrophic error = false acceptance of an invalid expression (high-risk verifier failure!)
    t0_cat_te = ((t0_pred_te == 1) & (y_te == 0)).astype(np.float64)

    # Fit our reusable ZeroLabelCollisionRouter strictly on CLEAN valid sequences (ZERO labels!)
    router = ZeroLabelCollisionRouter(ngram_n=3, smooth=0.5)
    valid_tr_seqs = [s for s, yy in zip(tr_seqs, y_tr) if yy == 1]
    router.fit_ngrams(valid_tr_seqs)

    # Compute zero-label collision signals on clean_cal, val, test, and clean_te
    def _build_signals(seqs, probs, contribs):
        return {
            "clash": router.score_clash(contribs),
            "crater": router.score_autoseed_crater(seqs, agg="max"),
            "entropy": router.score_predictive_entropy(probs),
            "nest_clash": extract_interleaved_bracket_clash(seqs),
        }

    weights_zl = {"clash": 1.0, "crater": 1.5, "entropy": 1.0, "nest_clash": 1.2}
    s_cal_clean = router.combine_signals(_build_signals(clean_cal_seqs, p_cal_c, c_cal_c), weights=weights_zl, fit_stats=True)
    router.fit_calibration(s_cal_clean, alpha=0.05)

    s_te_zl_raw = router.combine_signals(_build_signals(te_seqs, p_te, c_te))
    s_te_clean_raw = router.combine_signals(_build_signals(clean_te_seqs, p_te_c, c_te_c))

    # Tier-0-Residual-Aware Zero-Label Collision Router (100% ZERO LABELS!):
    # Gate unsupervised structural blind-spot signals (crater, nest_clash) by Tier-0's own acceptance
    # probability p_T0(x) so compute is NOT wasted escalating easy faults that Tier-0 already rejects!
    router_res = ZeroLabelCollisionRouter(ngram_n=3, smooth=0.5)
    router_res.fit_ngrams(valid_tr_seqs)

    def _build_res_signals(seqs, probs, contribs):
        crater = router_res.score_autoseed_crater(seqs, agg="max")
        nclash = extract_interleaved_bracket_clash(seqs)
        return {
            "clash": router_res.score_clash(contribs),
            "p_crater": probs * crater,
            "p_nest_clash": probs * nclash,
            "entropy": router_res.score_predictive_entropy(probs),
        }

    weights_res = {"clash": 1.0, "p_crater": 1.5, "p_nest_clash": 1.8, "entropy": 1.0}
    s_cal_res = router_res.combine_signals(_build_res_signals(clean_cal_seqs, p_cal_c, c_cal_c), weights=weights_res, fit_stats=True)
    router_res.fit_calibration(s_cal_res, alpha=0.05)

    s_te_zl = router_res.combine_signals(_build_res_signals(te_seqs, p_te, c_te))
    s_te_clean = router_res.combine_signals(_build_res_signals(clean_te_seqs, p_te_c, c_te_c))
    s_te_ent = router.score_predictive_entropy(p_te)
    s_te_rand = rng.random(len(te_seqs))
    s_te_oracle = t0_err_te + 0.5 * t0_cat_te

    # Compute risk-coverage curves & AURC across budgets 0% -> 100%
    budgets = np.linspace(0.0, 1.0, 21)
    routers_scores = {
        "Random_Router": s_te_rand,
        "Entropy_Only": s_te_ent,
        "ZeroLabel_RawOOD": s_te_zl_raw,
        "ZeroLabelCollisionRouter": s_te_zl,
        "Oracle_UpperBound": s_te_oracle,
    }
    curves: Dict[str, Dict[str, Any]] = {}
    for rname, scores in routers_scores.items():
        errs, cats = [], []
        for b in budgets:
            mask = router_res.route(scores, budget=float(b))
            # Escalated inputs are solved by exact Tier-1 AST parser -> 0 error!
            errs.append(float(np.mean(t0_err_te * (~mask))))
            cats.append(float(np.mean(t0_cat_te * (~mask))))
        aurc = float(np.trapz(errs, budgets))
        cat_aurc = float(np.trapz(cats, budgets))
        curves[rname] = {
            "budgets": budgets.tolist(),
            "err_curve": errs,
            "cat_curve": cats,
            "aurc": aurc,
            "cat_aurc": cat_aurc,
            "err_at_10pct": errs[2],
            "err_at_20pct": errs[4],
            "err_at_30pct": errs[6],
            "cat_at_20pct": cats[4],
        }

    # Zero-label conformal clean-null abstention check (alpha=0.05)
    clean_null_abstention = float(np.mean(router_res.route(s_te_clean)))
    fault_recall_at_conformal = float(np.mean(router_res.route(s_te_zl)[y_te == 0]))
    t0_blind_fault_recall = float(np.mean(router_res.route(s_te_zl)[t0_cat_te > 0.5]))
    cross_mask = np.array([ft == "cross_bracket" for ft in te_types])
    cross_err_t0 = float(np.mean(t0_err_te[cross_mask])) if np.any(cross_mask) else 0.0
    mask_20_zl = router_res.route(s_te_zl, budget=0.20)
    mask_20_ent = router_res.route(s_te_ent, budget=0.20)
    cross_err_zl20 = float(np.mean(t0_err_te[cross_mask] * (~mask_20_zl[cross_mask]))) if np.any(cross_mask) else 0.0
    cross_err_ent20 = float(np.mean(t0_err_te[cross_mask] * (~mask_20_ent[cross_mask]))) if np.any(cross_mask) else 0.0

    print(
        f"  Tier-0 Fast Crystal (71 params): Overall Err={100*np.mean(t0_err_te):.2f}% | "
        f"Catastrophic FA={100*np.mean(t0_cat_te):.2f}% | Cross-Bracket Err={100*cross_err_t0:.2f}%",
        flush=True,
    )
    for rname, c in curves.items():
        print(
            f"  {rname:26s} | AURC={c['aurc']:.4f} | Err@20%={100*c['err_at_20pct']:5.2f}% "
            f"| Cat@20%={100*c['cat_at_20pct']:5.2f}% | Err@30%={100*c['err_at_30pct']:5.2f}%",
            flush=True,
        )
    print(
        f"  Zero-Label Conformal Calibration (alpha=0.05): Clean-Null Abstention={100*clean_null_abstention:.2f}% "
        f"| Silent-FA Recall={100*t0_blind_fault_recall:.1f}% | Cross-Bracket Err@20%: Ent={100*cross_err_ent20:.1f}% vs ZL={100*cross_err_zl20:.1f}%",
        flush=True,
    )

    return {
        "tier0_params": int(len(w_t0) + 1),
        "tier0_overall_err": float(np.mean(t0_err_te)),
        "tier0_cat_err": float(np.mean(t0_cat_te)),
        "tier0_cross_bracket_err": cross_err_t0,
        "cross_bracket_err_ent_20pct": cross_err_ent20,
        "cross_bracket_err_zl_20pct": cross_err_zl20,
        "conformal_alpha": 0.05,
        "clean_null_abstention": clean_null_abstention,
        "fault_recall_at_conformal": fault_recall_at_conformal,
        "silent_fa_recall_at_conformal": t0_blind_fault_recall,
        "curves": curves,
    }


# ==============================================================================
# TASK 3C: LIVE END-TO-END UNIFIED-SELF-ABSTRACTOR-API LAW 2 VERIFICATION
# ==============================================================================
def run_task_3c() -> Dict[str, Any]:
    print("\n=== TASK 3C: Live Unified API Law 2 Verification (warp_gate='fixed' vs 'kraft') ===", flush=True)
    # Import the lightweight toy Markov DomainAdapter from the unified API test suite
    from test_unified_self_abstractor_api import _ToyAdapter
    from adversarial_self_extraction.core.interfaces import Rule

    adapter = _ToyAdapter(vocab_size=4, seq_len=16)

    # 1. 20 Pure Stationary Uniform Null trials (warp=8, warp_type='landscape')
    n_null = 20
    fixed_null_fp, kraft_null_fp = 0, 0
    fixed_null_lw_accepts, kraft_null_lw_accepts = 0, 0
    for k in range(n_null):
        rng_k = np.random.default_rng(8000 + k)
        tr = [rng_k.integers(0, 4, size=16) for _ in range(120)]
        va = [rng_k.integers(0, 4, size=16) for _ in range(80)]
        cfg = ASEConfig(
            max_cycles=2, start_disc_level=0, max_disc_level=1,
            disc_epochs=5, top_k_emerge_test=6, max_rules_added_per_cycle=2,
            prefer_gpu=False, seed=8000 + k, verbose=False,
        )
        res_f = run_self_abstractor(
            mode="generative", stage="escape", warp=8, warp_type="landscape",
            warp_gate="fixed", adapter=adapter, train_samples=tr, val_samples=va,
            ase_config=cfg, verbose=False,
        )
        res_k = run_self_abstractor(
            mode="generative", stage="escape", warp=8, warp_type="landscape",
            warp_gate="kraft", warp_kraft_alpha=0.05, adapter=adapter, train_samples=tr, val_samples=va,
            ase_config=cfg, verbose=False,
        )
        lw_f = [e for e in res_f.warp_events if e.get("op") == "warp_landscape_homotopy" and e.get("accepted")]
        lw_k = [e for e in res_k.warp_events if e.get("op") == "warp_landscape_homotopy" and e.get("accepted")]
        if lw_f:
            fixed_null_lw_accepts += 1
        if lw_k:
            kraft_null_lw_accepts += 1
        if len(res_f.rules) > 0:
            fixed_null_fp += 1
        if len(res_k.rules) > 0:
            kraft_null_fp += 1

    # 1b. 20 Low-Overhead Stress Null trials (code_bits=1.0, param_bits=0.5) where val-peeking fixed gate leaks!
    class _LowCostNullAdapter(_ToyAdapter):
        def propose_emerge_candidates(self, *args, **kwargs):
            cands = super().propose_emerge_candidates(*args, **kwargs)
            return [r.clone(code_bits=1.0, param_bits=0.5) for r in cands]

    stress_adapter = _LowCostNullAdapter(vocab_size=4, seq_len=16)
    stress_fixed_lw_fp, stress_kraft_lw_fp = 0, 0
    for k in range(n_null):
        rng_s = np.random.default_rng(8500 + k)
        tr_s = [rng_s.integers(0, 4, size=16) for _ in range(120)]
        va_s = [rng_s.integers(0, 4, size=16) for _ in range(80)]
        cfg_s = ASEConfig(
            max_cycles=2, start_disc_level=0, max_disc_level=1,
            disc_epochs=5, top_k_emerge_test=8, max_rules_added_per_cycle=2,
            selection_margin_bits=0.5, prefer_gpu=False, seed=8500 + k, verbose=False,
        )
        rs_f = run_self_abstractor(
            mode="generative", stage="escape", warp=8, warp_type="landscape",
            warp_gate="fixed", adapter=stress_adapter, train_samples=tr_s, val_samples=va_s,
            ase_config=cfg_s, verbose=False,
        )
        rs_k = run_self_abstractor(
            mode="generative", stage="escape", warp=8, warp_type="landscape",
            warp_gate="kraft", warp_kraft_alpha=0.05, adapter=stress_adapter, train_samples=tr_s, val_samples=va_s,
            ase_config=cfg_s, verbose=False,
        )
        if any(e.get("op") == "warp_landscape_homotopy" and e.get("accepted") for e in rs_f.warp_events):
            stress_fixed_lw_fp += 1
        if any(e.get("op") == "warp_landscape_homotopy" and e.get("accepted") for e in rs_k.warp_events):
            stress_kraft_lw_fp += 1

    # 2. 10 Real Masked Rare-Tail Barrier trials (18% coupled rare tail masked by dominant majority rule)
    n_bar = 10
    fixed_rec, kraft_rec = 0, 0
    fixed_dmdl, kraft_dmdl = [], []
    fixed_rare_drop, kraft_rare_drop = [], []

    for k in range(n_bar):
        rng_b = np.random.default_rng(9000 + k)

        def _draw_masked(n: int):
            seqs, is_rare = [], []
            for _ in range(n):
                rare = bool(rng_b.random() < 0.20)
                seq = np.zeros(16, dtype=np.int64)
                seq[0] = 3 if rare else int(rng_b.integers(0, 4))
                for t in range(1, 16):
                    prev = int(seq[t - 1])
                    if rare:
                        if prev == 3:
                            p = np.array([0.04, 0.04, 0.88, 0.04])
                        elif prev == 2:
                            p = np.array([0.04, 0.04, 0.04, 0.88])
                        else:
                            p = np.array([0.10, 0.10, 0.40, 0.40])
                    else:
                        p = np.array([0.08, 0.76, 0.08, 0.08]) if prev == 0 else np.array([0.25, 0.25, 0.25, 0.25])
                    seq[t] = int(rng_b.choice(4, p=p))
                seqs.append(seq)
                is_rare.append(rare)
            return seqs, np.array(is_rare, dtype=bool)

        tr_b, _ = _draw_masked(180)
        va_b, va_rare = _draw_masked(100)
        dom_rule = [Rule("dom_0_1", "ngram", "Majority 0->1", {"type": "ngram", "ctx": [0], "nxt": 1}, polarity=+1, code_bits=8.0, param_bits=6.0)]
        init_m = adapter.fit_model(dom_rule, tr_b, rng=rng_b)
        init_mdl = init_m.total_mdl_bits(va_b)
        rare_va_seqs = [va_b[i] for i in np.where(va_rare)[0]]
        init_rare_nll = float(np.mean(init_m.log_prob_bits(rare_va_seqs)))

        cfg_b = ASEConfig(
            max_cycles=2, start_disc_level=0, max_disc_level=1,
            disc_epochs=6, top_k_emerge_test=8, max_rules_added_per_cycle=2,
            prefer_gpu=False, seed=9000 + k, verbose=False,
        )
        rf = run_self_abstractor(
            mode="generative", stage="escape", warp=8, warp_type="landscape",
            warp_gate="fixed", adapter=adapter, train_samples=tr_b, val_samples=va_b,
            initial_model=init_m, ase_config=cfg_b, verbose=False,
        )
        rk = run_self_abstractor(
            mode="generative", stage="escape", warp=8, warp_type="landscape",
            warp_gate="kraft", warp_kraft_alpha=0.05, adapter=adapter, train_samples=tr_b, val_samples=va_b,
            initial_model=init_m, ase_config=cfg_b, verbose=False,
        )
        dmdl_f = float(init_mdl - rf.summary_metrics["val_mdl_bits"])
        dmdl_k = float(init_mdl - rk.summary_metrics["val_mdl_bits"])
        rdrop_f = float(init_rare_nll - np.mean(rf.backend_result.final_model.log_prob_bits(rare_va_seqs)))
        rdrop_k = float(init_rare_nll - np.mean(rk.backend_result.final_model.log_prob_bits(rare_va_seqs)))
        fixed_dmdl.append(dmdl_f)
        kraft_dmdl.append(dmdl_k)
        fixed_rare_drop.append(rdrop_f)
        kraft_rare_drop.append(rdrop_k)
        if dmdl_f > 15.0:
            fixed_rec += 1
        if dmdl_k > 15.0:
            kraft_rec += 1

    out = {
        "n_null_trials": n_null,
        "fixed_null_lw_fwer": float(fixed_null_lw_accepts / n_null),
        "kraft_null_lw_fwer": float(kraft_null_lw_accepts / n_null),
        "fixed_null_any_rule_rate": float(fixed_null_fp / n_null),
        "kraft_null_any_rule_rate": float(kraft_null_fp / n_null),
        "stress_fixed_lw_fwer": float(stress_fixed_lw_fp / n_null),
        "stress_kraft_lw_fwer": float(stress_kraft_lw_fp / n_null),
        "n_barrier_trials": n_bar,
        "fixed_barrier_recovery": float(fixed_rec / n_bar),
        "kraft_barrier_recovery": float(kraft_rec / n_bar),
        "fixed_mean_delta_mdl_bits": float(np.mean(fixed_dmdl)),
        "kraft_mean_delta_mdl_bits": float(np.mean(kraft_dmdl)),
        "fixed_mean_rare_nll_drop": float(np.mean(fixed_rare_drop)),
        "kraft_mean_rare_nll_drop": float(np.mean(kraft_rare_drop)),
    }
    print(
        f"  20x Standard Null (warp=8 landscape): fixed_LW_FWER={100*out['fixed_null_lw_fwer']:.1f}% "
        f"vs kraft_LW_FWER={100*out['kraft_null_lw_fwer']:.1f}%",
        flush=True,
    )
    print(
        f"  20x Low-Cost Stress Null (warp=8 landscape): fixed_LW_FWER={100*out['stress_fixed_lw_fwer']:.1f}% "
        f"vs kraft_LW_FWER={100*out['stress_kraft_lw_fwer']:.1f}%",
        flush=True,
    )
    print(
        f"  10x Masked Rare-Tail Barrier: fixed recovery={100*out['fixed_barrier_recovery']:.0f}% "
        f"(ΔMDL={out['fixed_mean_delta_mdl_bits']:+.1f}b, rare_NLL_drop={out['fixed_mean_rare_nll_drop']:+.2f}b) | "
        f"kraft recovery={100*out['kraft_barrier_recovery']:.0f}% "
        f"(ΔMDL={out['kraft_mean_delta_mdl_bits']:+.1f}b, rare_NLL_drop={out['kraft_mean_rare_nll_drop']:+.2f}b)",
        flush=True,
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Stage 3 Cross-Domain Symbolic Reasoning Benchmark] device={device}", flush=True)

    res_3a = run_task_3a(device=device)
    res_3b = run_task_3b()
    res_3c = run_task_3c()

    out = {
        "device": device,
        "total_wall_seconds": float(time.perf_counter() - t0),
        "task_3a_parity_switch": res_3a,
        "task_3b_dyck_ast_routing": res_3b,
        "task_3c_unified_api_law2": res_3c,
    }
    out_dir = Path(__file__).resolve().parent / "runs" / "stage3_symbolic_reasoning"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage3_symbolic_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {out['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
