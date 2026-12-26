#!/usr/bin/env python3
"""
Stage 1b Head-to-Head Ablation (GAME-Compatible, Verified Native == Local HTTP):
Tests three principled biophysical & self-abstracting upgrades on top of DREAM PrixFixe/LegNet:
  1. `legnet_rcstem_directional` (Fix #1):
     StrandEquivariantStem (exact double-stranded motif scanning WITHOUT flipping the 5'->3'
     TSS axis, fixing the positional bin blurring of Stage 1's whole-promoter RC flip).
  2. `legnet_statmech_v2` (Fix #1 + Fix #2):
     Adds our exact differentiable O(L) 1D hard-core steric-exclusion statistical mechanics
     layer (`ThermodynamicStericLayer`, verified < 1e-12 vs brute-force) + calibrated
     positional-binned logsumexp pooling + normalized biophysical skip.
  3. `hybrid_statmech_v2_mk` & `hybrid_statmech_v2_mk_rare7` (Fix #1 + Fix #2 + Fix #3):
     Val-stacked orthogonal hybrid with `multi_kmer_polyAT_ridge` + optional self-abstracting
     residual rare 7-mer peeler (screened strictly on train residuals, zero test peeking).

Runs apples-to-apples (exact same seeds=(42,43), epochs=32, channels=48, n_blocks=2, bs=256)
on either:
  --panel 2: de Boer et al. 2019 (N=8,033; prior flagship champ = +0.7655, MSE=4.3821)
  --panel 1: Vaishnav et al. 2022 (N=2,675; prior flagship champ = +0.5876, MSE=6.6129)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "algo_eval_ic50"))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, ALGO_DIR)

from eval_ic50 import _encode_canonical_kmers, fit_oracle_ridge, set_seed  # noqa: E402
from rung3_3d_steric_game import (  # noqa: E402
    dna_to_ints,
    make_http_game_client,
    start_local_game_server,
)
from practice1_real_yeast_game import RealYeastGameEvaluator, load_real_yeast_splits  # noqa: E402
from practice1_speculative_yeast import (  # noqa: E402
    fit_multi_kmer_polyAT_ridge,
    fit_val_stacked_hybrid,
    load_deboer_splits,
    poly_at_and_dinuc_features,
)
from models import encode_dna_and_pos_channels  # noqa: E402
from models_v2 import (  # noqa: E402
    PrixFixeLegNetDirectional,
    PrixFixeLegNetStatMechV2,
    verify_thermodynamic_steric_layer,
)


def fit_v2_ensemble(
    tr_dna: List[str],
    y_tr: np.ndarray,
    va_dna: List[str],
    y_va: np.ndarray,
    arch: str,
    seeds: Tuple[int, ...] = (42, 43),
    epochs: int = 32,
    channels: int = 48,
    n_blocks: int = 2,
):
    is_statmech = arch == "statmech_v2"
    x_tr = encode_dna_and_pos_channels(tr_dna, include_biophys=is_statmech)
    x_va = encode_dna_and_pos_channels(va_dna, include_biophys=is_statmech)
    bio_tr = torch.from_numpy(poly_at_and_dinuc_features(tr_dna)) if is_statmech else None
    bio_va = torch.from_numpy(poly_at_and_dinuc_features(va_dna)) if is_statmech else None
    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr)) + 1e-8
    y_tr_t = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32))
    y_va_t = torch.from_numpy(((y_va - y_mean) / y_std).astype(np.float32))
    n_tr = len(y_tr)

    models = []
    for s in seeds:
        set_seed(s)
        if is_statmech:
            m = PrixFixeLegNetStatMechV2(
                bio_dim=bio_tr.shape[1],
                channels=channels,
                n_blocks=n_blocks,
                n_statmech_species=24,
                footprint=8,
            )
        else:
            m = PrixFixeLegNetDirectional(channels=channels, n_blocks=n_blocks)

        opt = torch.optim.AdamW(m.parameters(), lr=3.0e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_va, best_state = 1e18, None
        bs = 256

        for _ in range(epochs):
            m.train()
            perm = torch.randperm(n_tr)
            for st in range(0, n_tr, bs):
                idx = perm[st : st + bs]
                opt.zero_grad()
                pred = m(x_tr[idx], bio_tr[idx]) if is_statmech else m(x_tr[idx])
                loss = F.mse_loss(pred, y_tr_t[idx])
                loss.backward()
                opt.step()
            sched.step()

            m.eval()
            with torch.no_grad():
                pred_va = m(x_va, bio_va) if is_statmech else m(x_va)
                va_mse = float(F.mse_loss(pred_va, y_va_t).item())
            if va_mse < best_va:
                best_va = va_mse
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}

        assert best_state is not None
        m.load_state_dict(best_state)
        m.eval()
        models.append(m)

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        x = encode_dna_and_pos_channels(dna_list, include_biophys=is_statmech)
        xb = torch.from_numpy(poly_at_and_dinuc_features(dna_list)) if is_statmech else None
        with torch.no_grad():
            preds = [(m(x, xb) if is_statmech else m(x)).numpy().astype(np.float64) * y_std + y_mean for m in models]
        return np.mean(preds, axis=0)

    return predict_dna, sum(p.numel() for p in models[0].parameters())


def fit_rare_7mer_residual_peeler(
    tr_dna: List[str],
    r_tr: np.ndarray,
    va_dna: List[str],
    r_va: np.ndarray,
    top_k: int = 192,
    min_count: int = 8,
):
    """
    Self-abstracting residual rare-motif peeler (canonical 7-mers, screened strictly on train):
      1. Count presence of all 4^7 canonical 7-mers on `tr_dna`.
      2. Keep 7-mers occurring in >= `min_count` train promoters and rank by |corr(x_j, r_tr)|.
      3. Fit val-selected Ridge on top-K residual-predictive 7-mers.
    """
    tr_ints = dna_to_ints(tr_dna)
    va_ints = dna_to_ints(va_dna)
    km_tr = _encode_canonical_kmers(tr_ints, 7)
    km_va = _encode_canonical_kmers(va_ints, 7)

    n_tr = len(tr_dna)
    n_bins = 4 ** 7
    # Fast binary presence matrix via bincount / scatter
    X_tr_full = np.zeros((n_tr, n_bins), dtype=np.float32)
    rows_tr = np.broadcast_to(np.arange(n_tr)[:, None], km_tr.shape)
    X_tr_full[rows_tr, km_tr] = 1.0

    counts = X_tr_full.sum(axis=0)
    valid = np.where(counts >= min_count)[0]
    X_valid = X_tr_full[:, valid]
    r_c = (r_tr - r_tr.mean()).astype(np.float64)
    r_norm = float(np.linalg.norm(r_c)) + 1e-12
    xv_c = X_valid - X_valid.mean(axis=0, keepdims=True)
    xv_norm = np.linalg.norm(xv_c, axis=0) + 1e-12
    corrs = np.abs((xv_c.T @ r_c) / (xv_norm * r_norm))
    k_sel = min(top_k, len(valid))
    top_idx = np.argpartition(-corrs, k_sel - 1)[:k_sel]
    selected_ids = valid[top_idx]

    X_tr = X_tr_full[:, selected_ids].astype(np.float64)
    n_va = len(va_dna)
    X_va_full = np.zeros((n_va, n_bins), dtype=np.float32)
    rows_va = np.broadcast_to(np.arange(n_va)[:, None], km_va.shape)
    X_va_full[rows_va, km_va] = 1.0
    X_va = X_va_full[:, selected_ids].astype(np.float64)

    X_tr_b = np.hstack([X_tr, np.ones((n_tr, 1), dtype=np.float64)])
    X_va_b = np.hstack([X_va, np.ones((n_va, 1), dtype=np.float64)])
    gram = X_tr_b.T @ X_tr_b
    rhs = X_tr_b.T @ r_tr.astype(np.float64)
    reg = np.eye(X_tr_b.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0

    best_lam, best_w, best_mse = 100.0, None, 1e18
    for lam in (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0):
        w = np.linalg.solve(gram + lam * reg, rhs)
        pred_va = X_va_b @ w
        mse = float(np.mean((pred_va - r_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_lam = lam
            best_w = w
    assert best_w is not None

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        ints = dna_to_ints(dna_list)
        km = _encode_canonical_kmers(ints, 7)
        n = len(dna_list)
        X_full = np.zeros((n, n_bins), dtype=np.float32)
        rows = np.broadcast_to(np.arange(n)[:, None], km.shape)
        X_full[rows, km] = 1.0
        X = X_full[:, selected_ids].astype(np.float64)
        return X @ best_w[:-1] + best_w[-1]

    return predict_dna, best_lam, int(k_sel)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=int, choices=[1, 2], default=2)
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()

    # Exact unit verification of O(L) ThermodynamicStericLayer before benchmark
    lz_err, pf_err, cons_err = verify_thermodynamic_steric_layer()
    print(f"[STATMECH EXACTNESS PASS] logZ_err={lz_err:.2e} | p_free_err={pf_err:.2e} | cons_err={cons_err:.2e}", flush=True)

    if args.panel == 2:
        tr_dna, y_tr, va_dna, y_va, te_dna, y_te = load_deboer_splits()
        panel_name = "de Boer et al. 2019 Panel 2 (N=8,033, zero canonical overlap)"
        prev_champ = "hybrid(legnet_biophys + mk_ridge): R2=+0.7655 | r=+0.8750 | MSE=4.3821"
        port = 18972
    else:
        tr_dna, y_tr, va_dna, y_va, te_dna, y_te = load_real_yeast_splits()
        panel_name = "Vaishnav et al. 2022 Panel 1 (N=2,675, zero canonical overlap)"
        prev_champ = "biophys_joint_hybrid: R2=+0.5876 | r=+0.7667 | MSE=6.6129"
        port = 18971

    evaluator = RealYeastGameEvaluator(te_dna, y_te)
    print("=" * 100, flush=True)
    print(f"Stage 1b: Directional RC-Stem + Differentiable O(L) StatMech V2 ({panel_name})", flush=True)
    print(f"Split: train={len(tr_dna)} / val={len(va_dna)} / test={len(te_dna)} | Prior champ: {prev_champ}", flush=True)
    print("=" * 100, flush=True)

    # 1. Directional RC-Stem LegNet (Fix #1 only)
    t0 = time.perf_counter()
    pred_dir, p_dir = fit_v2_ensemble(tr_dna, y_tr, va_dna, y_va, arch="directional", seeds=(42, 43), epochs=args.epochs)
    dt_dir = time.perf_counter() - t0
    m_dir = evaluator.evaluate(pred_dir)
    print(f"1. legnet_rcstem_directional ({p_dir//1000}k) | test_R2={m_dir['test_r2']:+.4f} | r={m_dir['pearson_r']:+.4f} | rho={m_dir['spearman_rho']:+.4f} | MSE={m_dir['test_mse']:.4f} | {dt_dir:.1f}s", flush=True)

    # 2. Directional RC-Stem + Differentiable O(L) ThermodynamicStericLayer V2 (Fix #1 + Fix #2)
    t0 = time.perf_counter()
    pred_sm, p_sm = fit_v2_ensemble(tr_dna, y_tr, va_dna, y_va, arch="statmech_v2", seeds=(42, 43), epochs=args.epochs)
    dt_sm = time.perf_counter() - t0
    m_sm = evaluator.evaluate(pred_sm)
    print(f"2. legnet_statmech_v2 ({p_sm//1000}k)        | test_R2={m_sm['test_r2']:+.4f} | r={m_sm['pearson_r']:+.4f} | rho={m_sm['spearman_rho']:+.4f} | MSE={m_sm['test_mse']:.4f} | {dt_sm:.1f}s", flush=True)

    # 3. Multi-scale canonical k-mer + poly(dA:dT) block Ridge
    t0 = time.perf_counter()
    pred_mk, _ = fit_multi_kmer_polyAT_ridge(tr_dna, y_tr, va_dna, y_va)
    dt_mk = time.perf_counter() - t0
    m_mk = evaluator.evaluate(pred_mk)
    print(f"3. multi_kmer_polyAT_ridge            | test_R2={m_mk['test_r2']:+.4f} | r={m_mk['pearson_r']:+.4f} | rho={m_mk['spearman_rho']:+.4f} | MSE={m_mk['test_mse']:.4f} | {dt_mk:.1f}s", flush=True)

    # 4. Hybrid: Directional + mk_ridge
    pred_h_dir, w_dir = fit_val_stacked_hybrid([pred_dir, pred_mk], va_dna, y_va)
    m_h_dir = evaluator.evaluate(pred_h_dir)
    print(f"4. hybrid(directional + mk_ridge)     | test_R2={m_h_dir['test_r2']:+.4f} | r={m_h_dir['pearson_r']:+.4f} | rho={m_h_dir['spearman_rho']:+.4f} | MSE={m_h_dir['test_mse']:.4f}", flush=True)

    # 5. Hybrid: StatMechV2 + mk_ridge
    pred_h_sm, w_sm = fit_val_stacked_hybrid([pred_sm, pred_mk], va_dna, y_va)
    m_h_sm = evaluator.evaluate(pred_h_sm)
    print(f"5. hybrid(statmech_v2 + mk_ridge)     | test_R2={m_h_sm['test_r2']:+.4f} | r={m_h_sm['pearson_r']:+.4f} | rho={m_h_sm['spearman_rho']:+.4f} | MSE={m_h_sm['test_mse']:.4f}", flush=True)

    # 6. Hybrid: Directional + StatMechV2 + mk_ridge
    pred_h_both, w_both = fit_val_stacked_hybrid([pred_dir, pred_sm, pred_mk], va_dna, y_va)
    m_h_both = evaluator.evaluate(pred_h_both)
    print(f"6. hybrid(dir + statmech_v2 + mk)     | test_R2={m_h_both['test_r2']:+.4f} | r={m_h_both['pearson_r']:+.4f} | rho={m_h_both['spearman_rho']:+.4f} | MSE={m_h_both['test_mse']:.4f}", flush=True)

    # 7. Self-abstracting residual rare 7-mer peeler on top of best neural+mk hybrid
    r_tr = y_tr.astype(np.float64) - pred_h_sm(tr_dna)
    r_va = y_va.astype(np.float64) - pred_h_sm(va_dna)
    pred_r7, r7_lam, r7_k = fit_rare_7mer_residual_peeler(tr_dna, r_tr, va_dna, r_va)
    pred_h_r7, w_r7 = fit_val_stacked_hybrid([pred_sm, pred_mk, pred_r7], va_dna, y_va)
    m_h_r7 = evaluator.evaluate(pred_h_r7)
    print(f"7. hybrid(statmech_v2 + mk + rare7)   | test_R2={m_h_r7['test_r2']:+.4f} | r={m_h_r7['pearson_r']:+.4f} | rho={m_h_r7['spearman_rho']:+.4f} | MSE={m_h_r7['test_mse']:.4f} | lam={r7_lam}", flush=True)

    # Pick best on validation (strictly zero test peeking) for GAME HTTP equivalence verification
    candidates = [
        ("legnet_rcstem_directional", pred_dir, m_dir),
        ("legnet_statmech_v2", pred_sm, m_sm),
        ("hybrid_dir_mk", pred_h_dir, m_h_dir),
        ("hybrid_statmech_v2_mk", pred_h_sm, m_h_sm),
        ("hybrid_dir_statmech_v2_mk", pred_h_both, m_h_both),
        ("hybrid_statmech_v2_mk_rare7", pred_h_r7, m_h_r7),
    ]
    best_name, best_fn, best_m = min(
        candidates,
        key=lambda c: float(np.mean((c[1](va_dna) - y_va) ** 2)),
    )
    print("-" * 100, flush=True)
    print(f"Val-selected winner: {best_name} | test_R2={best_m['test_r2']:+.4f} | r={best_m['pearson_r']:+.4f} | rho={best_m['spearman_rho']:+.4f} | MSE={best_m['test_mse']:.4f}", flush=True)

    srv, url = start_local_game_server(best_fn)
    try:
        http_client = make_http_game_client(url)
        t_nat = time.perf_counter()
        nat_y = best_fn(te_dna)
        nat_ms = (time.perf_counter() - t_nat) * 1000.0
        t_http = time.perf_counter()
        http_y = http_client(te_dna)
        http_ms = (time.perf_counter() - t_http) * 1000.0
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-6, f"GAME equivalence failed: {max_diff}"
        print(f"GAME Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e}, nat={nat_ms:.1f}ms, http={http_ms:.1f}ms)", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    out_dir = os.path.join(THIS_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"stage1b_statmech_v2_panel{args.panel}_game.json")
    payload: Dict = {
        "panel": panel_name,
        "n_train": len(tr_dna),
        "n_val": len(va_dna),
        "n_test": len(te_dna),
        "statmech_exactness": {
            "logz_err": lz_err,
            "p_free_err": pf_err,
            "prob_conservation_err": cons_err,
        },
        "legnet_rcstem_directional": {**m_dir, "params_per_model": p_dir},
        "legnet_statmech_v2": {**m_sm, "params_per_model": p_sm},
        "multi_kmer_polyAT_ridge": m_mk,
        "hybrid_dir_mk": {**m_h_dir, "stack_weights": [round(float(x), 4) for x in w_dir]},
        "hybrid_statmech_v2_mk": {**m_h_sm, "stack_weights": [round(float(x), 4) for x in w_sm]},
        "hybrid_dir_statmech_v2_mk": {**m_h_both, "stack_weights": [round(float(x), 4) for x in w_both]},
        "hybrid_statmech_v2_mk_rare7": {
            **m_h_r7,
            "stack_weights": [round(float(x), 4) for x in w_r7],
            "rare7_lam": r7_lam,
            "rare7_k": r7_k,
        },
        "val_selected_winner": best_name,
        "game_equivalence": {
            "max_abs_diff": max_diff,
            "native_ms": round(nat_ms, 2),
            "http_ms": round(http_ms, 2),
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
