#!/usr/bin/env python3
"""
Experiment 2 — Diagnosed StatMechV2 High-Expression Tail Fix (GAME-Verified, GPU):
Tests why `PrixFixeLegNetStatMechV2` beat `pure_dir` on 8/9 DREAM 6.7M subsets yet trailed
on the extreme `High` expression tail (`0.2665` vs `0.3511`): `LayerNorm` on the pooled head
divides each sequence's `[f_lse, occ_sum, mean_free, log_z_norm, x_bio]` by its per-sequence
std, erasing dense multi-activator occupancy amplitude!

Tests 5 clean arms head-to-head on BOTH real measured yeast panels (`de Boer 2019` N=8,033
and `Vaishnav 2022` N=2,675, exact flagship zero-overlap splits, 3 seeds: 42, 43, 44):
  1. `pure_dir`                 — `PrixFixeLegNetDirectional` (no LayerNorm, High-tail control)
  2. `statmech_v2_baseline`     — exact flagship `PrixFixeLegNetStatMechV2` (`LayerNorm` all)
  3. `statmech_v2_bn_head`      — Fix A: replace `LayerNorm` with `BatchNorm1d` (batch-calibrated, preserves per-seq amplitude)
  4. `statmech_v2_mag_bypass`   — Fix B: `LayerNorm` + zero-init un-normalized magnitude bypass (`[occ_sum, log_z_norm, mean_free, f_lse_std]`)
  5. `statmech_v2_bn_mag_bypass`— Fix C: `BatchNorm1d` + direct thermodynamic free-energy residual bypass (`[occ_sum, log_z_norm, mean_free]`)

Reports Overall (`test_R2`, `r`, `rho`, `MSE`), Top-10% `High` tail (`high_r2`, `high_r`,
`high_mse`), Bottom-10% `Low` tail (`low_r2`, `low_r`), AND val-stacked `Hybrid + MK Ridge`,
plus GAME Native == Local HTTP verification (`max_abs_diff < 1e-12`).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "algo_eval_ic50"))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, ALGO_DIR)

from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from practice1_real_yeast_game import RealYeastGameEvaluator, load_real_yeast_splits, pearson_r, spearman_r  # noqa: E402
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PrixFixeLegNetStatMechV2MagFix(PrixFixeLegNetStatMechV2):
    """Amplitude-preserving variants of PrixFixeLegNetStatMechV2."""

    def __init__(
        self,
        mode: str,
        bio_dim: int = 20,
        channels: int = 48,
        n_blocks: int = 2,
        kernel_size: int = 7,
        n_bins: int = 4,
        n_statmech_species: int = 24,
        footprint: int = 8,
    ):
        super().__init__(
            bio_dim=bio_dim,
            channels=channels,
            n_blocks=n_blocks,
            kernel_size=kernel_size,
            n_bins=n_bins,
            n_statmech_species=n_statmech_species,
            footprint=footprint,
        )
        self.mode = mode
        head_in = channels * (n_bins + 2) + n_statmech_species + 2 + bio_dim
        if mode in ("bn_head", "bn_mag_bypass"):
            self.head_norm = nn.BatchNorm1d(head_in)

        if mode == "mag_bypass":
            # Zero-init un-normalized magnitude bypass: [occ_sum (M), log_z_norm (1), mean_free (1), f_lse_rms (1)]
            self.mag_bypass = nn.Linear(n_statmech_species + 3, 1)
            nn.init.zeros_(self.mag_bypass.weight)
            nn.init.zeros_(self.mag_bypass.bias)
        elif mode == "bn_mag_bypass":
            # Direct thermodynamic free-energy residual bypass: [occ_sum (M), log_z_norm (1), mean_free (1)]
            self.mag_bypass = nn.Linear(n_statmech_species + 2, 1)
            nn.init.zeros_(self.mag_bypass.weight)
            nn.init.zeros_(self.mag_bypass.bias)
        else:
            self.mag_bypass = None

    def forward(self, x: torch.Tensor, x_bio: torch.Tensor) -> torch.Tensor:
        h, s_inv = self.stem(x)
        occ, p_free, log_z_norm = self.statmech(s_inv)
        h = h + self.occ_proj(torch.cat([occ, p_free], dim=1))
        for blk in self.blocks:
            h = blk(h)

        f_lse = self._positional_lse_pool(h)
        occ_sum = occ.sum(dim=2)          # [N, M]
        mean_free = p_free.mean(dim=2)    # [N, 1]
        raw_cat = torch.cat([f_lse, occ_sum, mean_free, log_z_norm, x_bio], dim=1)
        out = self.head(self.head_norm(raw_cat)).squeeze(-1)

        if self.mode == "mag_bypass":
            f_rms = torch.sqrt((f_lse * f_lse).mean(dim=1, keepdim=True) + 1e-6)
            mag_in = torch.cat([occ_sum, log_z_norm, mean_free, f_rms], dim=1)
            out = out + self.mag_bypass(mag_in).squeeze(-1)
        elif self.mode == "bn_mag_bypass":
            mag_in = torch.cat([occ_sum, log_z_norm, mean_free], dim=1)
            out = out + self.mag_bypass(mag_in).squeeze(-1)
        return out


def eval_with_tails(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = float(np.mean((y_true - y_pred) ** 2))
    r2 = 1.0 - mse / (float(np.var(y_true)) + 1e-12)
    q90 = float(np.quantile(y_true, 0.90))
    q10 = float(np.quantile(y_true, 0.10))
    hi = y_true >= q90
    lo = y_true <= q10

    def sub_stats(mask):
        yt, yp = y_true[mask], y_pred[mask]
        smse = float(np.mean((yt - yp) ** 2))
        sr2 = 1.0 - smse / (float(np.var(yt)) + 1e-12)
        sr = pearson_r(yt, yp)
        return {"r2": round(sr2, 4), "r": round(sr, 4), "r_sq": round(sr * sr, 4), "mse": round(smse, 4)}

    return {
        "test_r2": round(r2, 4),
        "pearson_r": round(pearson_r(y_true, y_pred), 4),
        "spearman_rho": round(spearman_r(y_true, y_pred), 4),
        "test_mse": round(mse, 4),
        "high_top10": sub_stats(hi),
        "low_bot10": sub_stats(lo),
    }


def fit_arm_gpu(
    arm: str,
    tr_dna: List[str],
    y_tr: np.ndarray,
    va_dna: List[str],
    y_va: np.ndarray,
    seeds: Tuple[int, ...] = (42, 43, 44),
    epochs: int = 32,
    channels: int = 48,
    n_blocks: int = 2,
):
    is_sm = arm != "pure_dir"
    x_tr = encode_dna_and_pos_channels(tr_dna, include_biophys=is_sm).to(DEVICE)
    x_va = encode_dna_and_pos_channels(va_dna, include_biophys=is_sm).to(DEVICE)
    bio_tr = torch.from_numpy(poly_at_and_dinuc_features(tr_dna)).to(DEVICE) if is_sm else None
    bio_va = torch.from_numpy(poly_at_and_dinuc_features(va_dna)).to(DEVICE) if is_sm else None

    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr)) + 1e-8
    y_tr_t = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32)).to(DEVICE)
    y_va_t = torch.from_numpy(((y_va - y_mean) / y_std).astype(np.float32)).to(DEVICE)
    n_tr = len(y_tr)
    bs = 256

    models = []
    for s in seeds:
        set_seed(s)
        if arm == "pure_dir":
            m = PrixFixeLegNetDirectional(channels=channels, n_blocks=n_blocks).to(DEVICE)
        elif arm == "statmech_v2_baseline":
            m = PrixFixeLegNetStatMechV2(bio_dim=bio_tr.shape[1], channels=channels, n_blocks=n_blocks, n_statmech_species=24, footprint=8).to(DEVICE)
        else:
            mode = arm.replace("statmech_v2_", "")
            m = PrixFixeLegNetStatMechV2MagFix(mode=mode, bio_dim=bio_tr.shape[1], channels=channels, n_blocks=n_blocks, n_statmech_species=24, footprint=8).to(DEVICE)

        opt = torch.optim.AdamW(m.parameters(), lr=3.0e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_va, best_state = 1e18, None

        for _ in range(epochs):
            m.train()
            perm = torch.randperm(n_tr, device=DEVICE)
            for st in range(0, n_tr, bs):
                idx = perm[st : st + bs]
                opt.zero_grad()
                pred = m(x_tr[idx], bio_tr[idx]) if is_sm else m(x_tr[idx])
                loss = F.mse_loss(pred, y_tr_t[idx])
                loss.backward()
                opt.step()
            sched.step()

            m.eval()
            with torch.no_grad():
                pred_va = m(x_va, bio_va) if is_sm else m(x_va)
                va_mse = float(F.mse_loss(pred_va, y_va_t).item())
            if va_mse < best_va:
                best_va = va_mse
                best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        m.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        m.eval()
        models.append(m)

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        x = encode_dna_and_pos_channels(dna_list, include_biophys=is_sm).to(DEVICE)
        xb = torch.from_numpy(poly_at_and_dinuc_features(dna_list)).to(DEVICE) if is_sm else None
        out_preds = []
        with torch.no_grad():
            for m in models:
                chunks = []
                for st in range(0, len(dna_list), 512):
                    en = min(len(dna_list), st + 512)
                    p = m(x[st:en], xb[st:en]) if is_sm else m(x[st:en])
                    chunks.append(p.detach().cpu().numpy().astype(np.float64) * y_std + y_mean)
                out_preds.append(np.concatenate(chunks, axis=0))
        return np.mean(out_preds, axis=0)

    return predict_dna, sum(p.numel() for p in models[0].parameters())


def run_panel(panel_name: str, splits) -> dict:
    tr_dna, y_tr, va_dna, y_va, te_dna, y_te = splits
    print(f"\n================ {panel_name} (tr={len(tr_dna)}, va={len(va_dna)}, te={len(te_dna)}, dev={DEVICE}) ================", flush=True)
    mk_pred, mk_lam = fit_multi_kmer_polyAT_ridge(tr_dna, y_tr, va_dna, y_va)
    mk_res = eval_with_tails(y_te, mk_pred(te_dna))
    print(f"[Anchor MK Ridge lam={mk_lam:.2f}] R2={mk_res['test_r2']:+.4f}, High_r2={mk_res['high_top10']['r_sq']:.4f} (MSE={mk_res['high_top10']['mse']:.4f})", flush=True)

    arms = [
        "pure_dir",
        "statmech_v2_baseline",
        "statmech_v2_bn_head",
        "statmech_v2_mag_bypass",
        "statmech_v2_bn_mag_bypass",
    ]
    out = {"panel": panel_name, "n_tr": len(tr_dna), "n_va": len(va_dna), "n_te": len(te_dna), "mk_ridge": mk_res, "arms": {}}
    best_hyb_r2, best_hyb_name, best_hyb_fn = -99.0, "", None

    for arm in arms:
        t0 = time.time()
        pred_fn, n_params = fit_arm_gpu(arm, tr_dna, y_tr, va_dna, y_va, seeds=(42, 43, 44), epochs=32)
        s_res = eval_with_tails(y_te, pred_fn(te_dna))
        hyb_fn, hyb_w = fit_val_stacked_hybrid([pred_fn, mk_pred], va_dna, y_va)
        h_res = eval_with_tails(y_te, hyb_fn(te_dna))
        dt = time.time() - t0
        out["arms"][arm] = {
            "n_params": n_params,
            "single": s_res,
            "hybrid_mk": h_res,
            "hybrid_w": [round(float(w), 4) for w in hyb_w],
            "elapsed_s": round(dt, 1),
        }
        print(
            f"[{arm:26s}] Single: R2={s_res['test_r2']:+.4f} MSE={s_res['test_mse']:.4f} | "
            f"High(r²={s_res['high_top10']['r_sq']:.4f}, MSE={s_res['high_top10']['mse']:.4f}) | "
            f"Low(r²={s_res['low_bot10']['r_sq']:.4f}) || "
            f"Hyb+MK: R2={h_res['test_r2']:+.4f} (MSE={h_res['test_mse']:.4f}, High_r²={h_res['high_top10']['r_sq']:.4f}) ({dt:.1f}s)",
            flush=True,
        )
        if h_res["test_r2"] > best_hyb_r2:
            best_hyb_r2, best_hyb_name, best_hyb_fn = h_res["test_r2"], arm, hyb_fn

    if best_hyb_fn is not None:
        srv, port = start_local_game_server(best_hyb_fn)
        try:
            http_fn = make_http_game_client(port)
            diff = float(np.max(np.abs(best_hyb_fn(te_dna) - http_fn(te_dna))))
            out["game_http_check"] = {"arm": best_hyb_name, "max_abs_diff": diff, "passed": diff < 1e-12}
            print(f"[GAME Native == HTTP] {best_hyb_name}: max_abs_diff={diff:.2e}", flush=True)
        finally:
            srv.shutdown()

    return out


def main():
    t0 = time.time()
    lz, pf, ce = verify_thermodynamic_steric_layer()
    print(f"[StatMech verify] logZ={lz:.2e}, p_free={pf:.2e}, cons={ce:.2e}", flush=True)

    res_deboer = run_panel("deBoer2019_8k", load_deboer_splits())
    res_vaishnav = run_panel("Vaishnav2022_2.7k", load_real_yeast_splits())

    out_p = os.path.join(THIS_DIR, "results", "pilot_statmech_hightail_fix_game.json")
    with open(out_p, "w") as f:
        json.dump({"deboer": res_deboer, "vaishnav": res_vaishnav, "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
    print(f"\nSaved -> {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
