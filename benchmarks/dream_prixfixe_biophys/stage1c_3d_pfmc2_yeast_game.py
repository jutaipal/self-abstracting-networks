#!/usr/bin/env python3
"""
Stage 1c Head-to-Head 3D PFMC2 & Helical B-DNA Benchmark (GAME-Compatible, Native == HTTP):
Compares at exact matched budget (seeds=(42,43), epochs=32, channels=48, n_blocks=2, bs=256):
  1. `statmech_v21_1d`         — Pruned clean 1D StatMech V2.1 (removes redundant pos-LSE)
  2. `statmech_3d_denovo`      — + Differentiable de novo 3D B-DNA `Helical3DStericLayer`
  3. `statmech_3d_yeast_pfmc2` — + Real *S. cerevisiae* 3D `.pfmc2` v0.3 PDB/cryo-EM footprints
  4. `statmech_3d_combined`    — + BOTH de novo 3D helical layer AND real yeast 3D `.pfmc2`
  + Val-stacked hybrids with `multi_kmer_polyAT_ridge` (zero test peeking).

Supports `--panel 1` (Vaishnav 2022, N=2,675) and `--panel 2` (de Boer 2019, N=8,033).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "algo_eval_ic50"))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, ALGO_DIR)

from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from practice1_real_yeast_game import RealYeastGameEvaluator, load_real_yeast_splits  # noqa: E402
from practice1_speculative_yeast import (  # noqa: E402
    fit_multi_kmer_polyAT_ridge,
    fit_val_stacked_hybrid,
    load_deboer_splits,
    poly_at_and_dinuc_features,
)
from models import encode_dna_and_pos_channels  # noqa: E402
from models_3d import (  # noqa: E402
    PrixFixeLegNetStatMechV21,
    build_pfmc2_3d_clash_kernel,
    compute_yeast_pfmc2_3d_tracks,
    load_yeast_pfmc2_atlas,
)

DEFAULT_ATLAS_DIR = Path("/home/antigravity/jutaipal/TFin3D/pfmc2/yeast_atlas")


def fit_3d_ensemble(
    tr_dna: List[str],
    y_tr: np.ndarray,
    va_dna: List[str],
    y_va: np.ndarray,
    use_3d_denovo: bool,
    use_pfmc2: bool,
    pfmc2_entries,
    clash_kernel,
    pf_tr_cache: Tuple[torch.Tensor, torch.Tensor] | None,
    pf_va_cache: Tuple[torch.Tensor, torch.Tensor] | None,
    seeds: Tuple[int, ...] = (42, 43),
    epochs: int = 32,
    channels: int = 48,
    n_blocks: int = 2,
):
    x_tr = encode_dna_and_pos_channels(tr_dna, include_biophys=True)
    x_va = encode_dna_and_pos_channels(va_dna, include_biophys=True)
    bio_tr = torch.from_numpy(poly_at_and_dinuc_features(tr_dna))
    bio_va = torch.from_numpy(poly_at_and_dinuc_features(va_dna))

    pf_tr_t, pf_tr_s = pf_tr_cache if (use_pfmc2 and pf_tr_cache is not None) else (None, None)
    pf_va_t, pf_va_s = pf_va_cache if (use_pfmc2 and pf_va_cache is not None) else (None, None)
    pf_track_dim = int(pf_tr_t.shape[1]) if pf_tr_t is not None else 0
    pf_sum_dim = int(pf_tr_s.shape[1]) if pf_tr_s is not None else 0

    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr)) + 1e-8
    y_tr_t = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32))
    y_va_t = torch.from_numpy(((y_va - y_mean) / y_std).astype(np.float32))
    n_tr = len(y_tr)

    models = []
    for s in seeds:
        set_seed(s)
        m = PrixFixeLegNetStatMechV21(
            bio_dim=bio_tr.shape[1],
            channels=channels,
            n_blocks=n_blocks,
            n_statmech_species=24,
            footprint=8,
            use_3d_denovo=use_3d_denovo,
            pfmc2_track_dim=pf_track_dim,
            pfmc2_summary_dim=pf_sum_dim,
        )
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
                pred = m(
                    x_tr[idx],
                    bio_tr[idx],
                    pf_tr_t[idx] if pf_tr_t is not None else None,
                    pf_tr_s[idx] if pf_tr_s is not None else None,
                )
                loss = F.mse_loss(pred, y_tr_t[idx])
                loss.backward()
                opt.step()
            sched.step()

            m.eval()
            with torch.no_grad():
                pred_va = m(x_va, bio_va, pf_va_t, pf_va_s)
                va_mse = float(F.mse_loss(pred_va, y_va_t).item())
            if va_mse < best_va:
                best_va = va_mse
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}

        assert best_state is not None
        m.load_state_dict(best_state)
        m.eval()
        models.append(m)

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        x = encode_dna_and_pos_channels(dna_list, include_biophys=True)
        xb = torch.from_numpy(poly_at_and_dinuc_features(dna_list))
        if use_pfmc2 and len(pfmc2_entries) > 0:
            pt, ps = compute_yeast_pfmc2_3d_tracks(dna_list, pfmc2_entries, clash_kernel)
        else:
            pt, ps = None, None
        with torch.no_grad():
            preds = [m(x, xb, pt, ps).numpy().astype(np.float64) * y_std + y_mean for m in models]
        return np.mean(preds, axis=0)

    return predict_dna, sum(p.numel() for p in models[0].parameters())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=int, choices=[1, 2], default=1)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--atlas-dir", type=Path, default=DEFAULT_ATLAS_DIR)
    ap.add_argument("--skip-pfmc2", action="store_true", help="Run only 1D V2.1 vs 3D De Novo (faster on Panel 2)")
    args = ap.parse_args()

    entries = [] if args.skip_pfmc2 else load_yeast_pfmc2_atlas(args.atlas_dir)
    clash_kernel = build_pfmc2_3d_clash_kernel(entries, max_delta=12) if entries else np.zeros((0, 0, 25), dtype=np.float32)
    if entries:
        print(f"[YEAST 3D PFMC2 ATLAS] Loaded {len(entries)} verified S. cerevisiae TFs: {[e.tf for e in entries]}", flush=True)

    if args.panel == 2:
        tr_dna, y_tr, va_dna, y_va, te_dna, y_te = load_deboer_splits()
        panel_name = "de Boer et al. 2019 Panel 2 (N=8,033, zero canonical overlap)"
        prior_champ = "hybrid(dir+statmech_v2+mk): R2=+0.7933 | standalone statmech_v2=+0.7808"
    else:
        tr_dna, y_tr, va_dna, y_va, te_dna, y_te = load_real_yeast_splits()
        panel_name = "Vaishnav et al. 2022 Panel 1 (N=2,675, zero canonical overlap)"
        prior_champ = "hybrid(statmech_v2+mk): R2=+0.6563 | standalone statmech_v2=+0.6340"

    evaluator = RealYeastGameEvaluator(te_dna, y_te)
    print("=" * 102, flush=True)
    print(f"Stage 1c: 3D Helical De Novo vs. Real Yeast 3D PFMC2 ({panel_name})", flush=True)
    print(f"Split: train={len(tr_dna)} / val={len(va_dna)} / test={len(te_dna)} | Prior champ: {prior_champ}", flush=True)
    print("=" * 102, flush=True)

    # Precompute real yeast 3D PFMC2 tracks once on train & val
    t_pf = time.perf_counter()
    pf_tr_cache = compute_yeast_pfmc2_3d_tracks(tr_dna, entries, clash_kernel) if entries else None
    pf_va_cache = compute_yeast_pfmc2_3d_tracks(va_dna, entries, clash_kernel) if entries else None
    if entries:
        print(f"  [precomputed real yeast 3D PFMC2 tracks in {time.perf_counter() - t_pf:.1f}s]", flush=True)

    variants = [
        ("1. statmech_v21_1d", False, False),
        ("2. statmech_3d_denovo", True, False),
    ]
    if not args.skip_pfmc2:
        variants.extend([
            ("3. statmech_3d_yeast_pfmc2", False, True),
            ("4. statmech_3d_combined", True, True),
        ])
    preds = {}
    metrics = {}
    params = {}
    for name, use_3d, use_pf in variants:
        t0 = time.perf_counter()
        fn, n_p = fit_3d_ensemble(
            tr_dna, y_tr, va_dna, y_va,
            use_3d_denovo=use_3d,
            use_pfmc2=use_pf,
            pfmc2_entries=entries,
            clash_kernel=clash_kernel,
            pf_tr_cache=pf_tr_cache,
            pf_va_cache=pf_va_cache,
            seeds=(42, 43),
            epochs=args.epochs,
        )
        dt = time.perf_counter() - t0
        m = evaluator.evaluate(fn)
        preds[name] = fn
        metrics[name] = {**m, "params": n_p, "seconds": round(dt, 1)}
        params[name] = n_p
        print(
            f"{name:<28s} ({n_p//1000:2d}k) | test_R2={m['test_r2']:+.4f} | r={m['pearson_r']:+.4f} | "
            f"rho={m['spearman_rho']:+.4f} | MSE={m['test_mse']:.4f} | {dt:.1f}s",
            flush=True,
        )

    # Multi-scale k-mer + polyAT Ridge + hybrids
    pred_mk, _ = fit_multi_kmer_polyAT_ridge(tr_dna, y_tr, va_dna, y_va)
    hybrids = {}
    for name in list(preds.keys()):
        h_name = f"hybrid({name[3:]} + mk)"
        h_fn, h_w = fit_val_stacked_hybrid([preds[name], pred_mk], va_dna, y_va)
        h_m = evaluator.evaluate(h_fn)
        hybrids[h_name] = (h_fn, {**h_m, "stack_weights": [round(float(x), 4) for x in h_w]})
        print(
            f"{h_name:<34s} | test_R2={h_m['test_r2']:+.4f} | r={h_m['pearson_r']:+.4f} | "
            f"rho={h_m['spearman_rho']:+.4f} | MSE={h_m['test_mse']:.4f}",
            flush=True,
        )
    # Also stack 1D V2.1 + 3D De Novo + mk
    h_both_fn, h_both_w = fit_val_stacked_hybrid([preds["1. statmech_v21_1d"], preds["2. statmech_3d_denovo"], pred_mk], va_dna, y_va)
    h_both_m = evaluator.evaluate(h_both_fn)
    hybrids["hybrid(v21_1d + 3d_denovo + mk)"] = (h_both_fn, {**h_both_m, "stack_weights": [round(float(x), 4) for x in h_both_w]})
    print(
        f"{'hybrid(v21_1d + 3d_denovo + mk)':<34s} | test_R2={h_both_m['test_r2']:+.4f} | r={h_both_m['pearson_r']:+.4f} | "
        f"rho={h_both_m['spearman_rho']:+.4f} | MSE={h_both_m['test_mse']:.4f}",
        flush=True,
    )

    # Pick val-selected winner (zero test peeking) and verify GAME Native == Local HTTP
    all_cands = [(k, preds[k], metrics[k]) for k in preds] + [(k, v[0], v[1]) for k, v in hybrids.items()]
    best_name, best_fn, best_m = min(all_cands, key=lambda c: float(np.mean((c[1](va_dna) - y_va) ** 2)))
    print("-" * 102, flush=True)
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

    out_path = os.path.join(THIS_DIR, "results", f"stage1c_3d_pfmc2_panel{args.panel}_game.json")
    payload: Dict = {
        "panel": panel_name,
        "yeast_pfmc2_tfs": [e.tf for e in entries],
        "n_yeast_pfmc2": len(entries),
        "standalone": metrics,
        "hybrids": {k: v[1] for k, v in hybrids.items()},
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
