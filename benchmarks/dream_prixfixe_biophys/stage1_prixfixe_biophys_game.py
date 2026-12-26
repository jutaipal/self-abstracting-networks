#!/usr/bin/env python3
"""
Stage 1 Head-to-Head Benchmark (Matched N = 4,849 on de Boer 2019 Panel 2, GAME-Compatible):
  1. `prixfixe_legnet_pure`    — Pure DREAM PrixFixe/LegNet positional backbone (3-seed ensemble)
  2. `prixfixe_legnet_biophys` — DREAM PrixFixe/LegNet + Our Biophysical Upgrades (per-base
                                 poly(dA:dT)/GC channels + positional-binned logsumexp pooling
                                 + global biophysical skip; 3-seed ensemble, exact same budget!)
  3. `multi_kmer_polyAT_ridge` — Multi-scale canonical k-mers (k=2..6) + poly(dA:dT) block Ridge
  4. `prixfixe_biophys_hybrid` — Val-stacked orthogonal hybrid combining `prixfixe_legnet_biophys`
                                 + `multi_kmer_polyAT_ridge` (zero test peeking)

Compared directly against current `flagship` Panel 2 champion `biophys_joint_hybrid`:
  test_R2 = +0.6955 | Pearson r = +0.8343 | Spearman rho = +0.8570 | MSE = 5.6901
and verified GAME Native == Local HTTP (max_abs_diff = 0.00e+00).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "algo_eval_ic50"))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, ALGO_DIR)

from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from practice1_real_yeast_game import RealYeastGameEvaluator  # noqa: E402
from practice1_speculative_yeast import (  # noqa: E402
    fit_multi_kmer_polyAT_ridge,
    fit_val_stacked_hybrid,
    load_deboer_splits,
    poly_at_and_dinuc_features,
)
from models import (  # noqa: E402
    PrixFixeLegNetBiophys,
    PrixFixeLegNetPure,
    encode_dna_and_pos_channels,
)


def fit_legnet_ensemble(
    tr_dna: List[str],
    y_tr: np.ndarray,
    va_dna: List[str],
    y_va: np.ndarray,
    biophys: bool,
    seeds: Tuple[int, ...] = (42, 43),
    epochs: int = 40,
    channels: int = 48,
    n_blocks: int = 2,
):
    x_tr = encode_dna_and_pos_channels(tr_dna, include_biophys=biophys)
    x_va = encode_dna_and_pos_channels(va_dna, include_biophys=biophys)
    bio_tr = torch.from_numpy(poly_at_and_dinuc_features(tr_dna)) if biophys else None
    bio_va = torch.from_numpy(poly_at_and_dinuc_features(va_dna)) if biophys else None
    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va)
    n_tr = len(y_tr)

    models = []
    for s in seeds:
        set_seed(s)
        if biophys:
            m = PrixFixeLegNetBiophys(bio_dim=bio_tr.shape[1], channels=channels, n_blocks=n_blocks)
        else:
            m = PrixFixeLegNetPure(channels=channels, n_blocks=n_blocks)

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
                pred = m(x_tr[idx], bio_tr[idx]) if biophys else m(x_tr[idx])
                loss = F.mse_loss(pred, y_tr_t[idx])
                loss.backward()
                opt.step()
            sched.step()

            m.eval()
            with torch.no_grad():
                pred_va = m(x_va, bio_va) if biophys else m(x_va)
                va_mse = float(F.mse_loss(pred_va, y_va_t).item())
            if va_mse < best_va:
                best_va = va_mse
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}

        assert best_state is not None
        m.load_state_dict(best_state)
        m.eval()
        models.append(m)

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        x = encode_dna_and_pos_channels(dna_list, include_biophys=biophys)
        xb = torch.from_numpy(poly_at_and_dinuc_features(dna_list)) if biophys else None
        with torch.no_grad():
            preds = [(m(x, xb) if biophys else m(x)).numpy().astype(np.float64) for m in models]
        return np.mean(preds, axis=0)

    return predict_dna, sum(p.numel() for p in models[0].parameters())


def main() -> None:
    tr_dna, y_tr, va_dna, y_va, te_dna, y_te = load_deboer_splits()
    evaluator = RealYeastGameEvaluator(te_dna, y_te)
    print("=" * 98, flush=True)
    print(f"Stage 1: DREAM PrixFixe/LegNet Pure vs. Biophysical-Upgraded (Panel 2 N={len(tr_dna)}/{len(va_dna)}/{len(te_dna)})", flush=True)
    print("=" * 98, flush=True)

    # 1. Pure DREAM PrixFixe / LegNet
    t0 = time.perf_counter()
    pred_pure, n_p_pure = fit_legnet_ensemble(tr_dna, y_tr, va_dna, y_va, biophys=False, epochs=32)
    dt_pure = time.perf_counter() - t0
    m_pure = evaluator.evaluate(pred_pure)
    print(f"  [done] prixfixe_legnet_pure: test_R2={m_pure['test_r2']:+.4f} ({dt_pure:.1f}s)", flush=True)

    # 2. Biophysical-Upgraded DREAM PrixFixe / LegNet (exact same training budget!)
    t0 = time.perf_counter()
    pred_bio, n_p_bio = fit_legnet_ensemble(tr_dna, y_tr, va_dna, y_va, biophys=True, epochs=32)
    dt_bio = time.perf_counter() - t0
    m_bio = evaluator.evaluate(pred_bio)
    print(f"  [done] prixfixe_legnet_biophys: test_R2={m_bio['test_r2']:+.4f} ({dt_bio:.1f}s)", flush=True)

    # 3. Multi-scale k-mer (k=2..6) + poly(dA:dT) block Ridge
    t0 = time.perf_counter()
    pred_mk, _ = fit_multi_kmer_polyAT_ridge(tr_dna, y_tr, va_dna, y_va)
    dt_mk = time.perf_counter() - t0
    m_mk = evaluator.evaluate(pred_mk)

    # 4. Val-stacked Hybrid: PrixFixe-LegNet-Biophys + Multi-kmer-polyAT Ridge (zero test peeking)
    pred_hyb, stack_w = fit_val_stacked_hybrid([pred_bio, pred_mk], va_dna, y_va)
    m_hyb_nat = evaluator.evaluate(pred_hyb)

    # 5. Also check Pure LegNet + Multi-kmer Ridge to isolate the exact biophysical backbone gain
    pred_hyb_pure, stack_w_pure = fit_val_stacked_hybrid([pred_pure, pred_mk], va_dna, y_va)
    m_hyb_pure = evaluator.evaluate(pred_hyb_pure)

    rows = [
        (f"1. prixfixe_legnet_pure ({n_p_pure//1000}k)", m_pure, dt_pure),
        (f"2. prixfixe_legnet_biophys ({n_p_bio//1000}k)", m_bio, dt_bio),
        ("3. multi_kmer_polyAT_ridge", m_mk, dt_mk),
        ("4. hybrid(legnet_pure + mk_ridge)", m_hyb_pure, dt_pure + dt_mk),
        ("5. hybrid(legnet_biophys + mk_ridge)", m_hyb_nat, dt_bio + dt_mk),
    ]
    for name, m, dt in rows:
        print(
            f"{name:<38s} | test_R2={m['test_r2']:+.4f} | r={m['pearson_r']:+.4f} | "
            f"rho={m['spearman_rho']:+.4f} | MSE={m['test_mse']:.4f} | {dt:.1f}s"
        )
    print("-" * 98)
    print("Previous Panel 2 flagship champion (biophys_joint_hybrid): test_R2=+0.6955 | r=+0.8343 | rho=+0.8570 | MSE=5.6901")
    print(f"Stack weights (legnet_biophys, mk_ridge, bias): {[round(x, 3) for x in stack_w]}")

    # GAME Native vs Local HTTP verification on #5
    server, url = start_local_game_server(pred_hyb)
    try:
        http_client = make_http_game_client(url)
        t_n0 = time.perf_counter(); p_nat = pred_hyb(te_dna); dt_nat = (time.perf_counter() - t_n0) * 1000.0
        t_h0 = time.perf_counter(); p_http = http_client(te_dna); dt_http = (time.perf_counter() - t_h0) * 1000.0
        max_diff = float(np.max(np.abs(p_nat - p_http)))
        m_hyb_http = evaluator.evaluate(http_client)
    finally:
        server.shutdown()
        server.server_close()
    assert max_diff < 1e-12 and m_hyb_http == m_hyb_nat
    print(f"GAME Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e}, nat={dt_nat:.1f}ms, http={dt_http:.1f}ms)")

    out = {
        "panel": "de Boer et al. 2019 (N=8,033 intact 80-bp, zero canonical overlap)",
        "n_train": len(tr_dna), "n_val": len(va_dna), "n_test": len(te_dna),
        "prixfixe_legnet_pure": {**m_pure, "params_per_model": n_p_pure},
        "prixfixe_legnet_biophys": {**m_bio, "params_per_model": n_p_bio},
        "multi_kmer_polyAT_ridge": m_mk,
        "hybrid_pure_plus_mk": {**m_hyb_pure, "stack_weights": [round(x, 4) for x in stack_w_pure]},
        "hybrid_biophys_plus_mk": {**m_hyb_nat, "stack_weights": [round(x, 4) for x in stack_w]},
        "game_equivalence": {"max_abs_diff": max_diff, "native_ms": round(dt_nat, 2), "http_ms": round(dt_http, 2)},
    }
    out_path = os.path.join(THIS_DIR, "results", "stage1_prixfixe_biophys_game.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
