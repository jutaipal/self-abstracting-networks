#!/usr/bin/env python3
"""
Rigor Audit R3 — Explicit DREAM 2022 N-Scaling Curve (N = 10k, 100k, 1M, and locked 6.64M)
for `PrixFixeLegNetPureDirectional` (2.74M) vs. `PrixFixeLegNetStatMechV3ADMC2` (2.84M).

Directly tests the reviewer hypothesis:
  "Does the biophysical + .admc2 gain decay toward +0.01 as N scales from small-N to 6.64M,
   or do OOD / mechanistic subsets (Challenging, Motif Tiling, SNVs, Native Yeast) retain a
   wide advantage even at full 6.64M scale?"

Trains matched-capacity models at N = 10,000 (20 ep), N = 100,000 (10 ep), and N = 1,000,000 (5 ep)
on nested prefixes of the exact same official DREAM 2022 training split (zero overlap with 100k val
or 71,103 private-leaderboard test set), and appends the locked N = 6,639,258 (4 ep) results from
`dream2022_6m_gpu_game.json` & `dream2022_6m_v3_admc2_gpu_game.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR.parent / "algo_eval_ic50"))

from eval_ic50 import set_seed  # noqa: E402
from train_dream_6m_gpu import (  # noqa: E402
    GPUDreamBatchEncoder,
    OfficialDreamPrivateEvaluator,
    build_model,
    predict_u8,
)

DREAM_DIR = Path("/tmp/dream2022")
OUT_JSON = THIS_DIR / "results" / "dream2022_n_scaling_curve_gpu.json"


def train_subset(
    arch: str,
    tr_u8: np.ndarray,
    tr_y: np.ndarray,
    va_u8: np.ndarray,
    va_y: np.ndarray,
    *,
    channels: int = 256,
    blocks: int = 6,
    epochs: int = 10,
    bs: int = 512,
    lr: float = 3e-3,
    device: torch.device = torch.device("cuda"),
    seed: int = 17,
) -> tuple[nn.Module, GPUDreamBatchEncoder, float, float, float, float]:
    t0 = time.perf_counter()
    set_seed(seed)
    biophys = arch != "pure_dir"
    encoder = GPUDreamBatchEncoder(L=80, include_biophys=biophys).to(device)
    model = build_model(arch, channels=channels, blocks=blocks).to(device)

    y_mean = float(tr_y.mean())
    y_std = float(tr_y.std()) + 1e-8
    tr_yn = ((tr_y - y_mean) / y_std).astype(np.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n_tr = len(tr_y)
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_va, best_sd = 1e18, None
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            bu = torch.from_numpy(tr_u8[idx]).to(device, non_blocking=True)
            by = torch.from_numpy(tr_yn[idx]).to(device, non_blocking=True)
            x, xb = encoder(bu)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                pred = model(x, xb) if biophys else model(x)
                loss = F.mse_loss(pred, by)
                if hasattr(model, "regularization_loss"):
                    loss = loss + model.regularization_loss()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        va_p = predict_u8(model, encoder, va_u8, biophys, y_mean, y_std, bs=1024, device=device)
        va_mse = float(np.mean((va_p - va_y) ** 2))
        if va_mse < best_va:
            best_va = va_mse
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model, encoder, y_mean, y_std, best_va, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Rigor Audit R3: DREAM 2022 N-Scaling Curve (10k, 100k, 1M, 6.64M) ({device}) ===", flush=True)

    tr_u8_all = np.load(DREAM_DIR / "tr_u8.npy", mmap_mode="r")
    tr_y_all = np.load(DREAM_DIR / "tr_y.npy", mmap_mode="r")
    # Exact same train/val partition as train_dream_6m_gpu.py (first 100k = val, rest = 6,639,258 train)
    va_u8 = np.array(tr_u8_all[:100_000], copy=True)
    va_y = np.array(tr_y_all[:100_000], dtype=np.float64, copy=True)

    evaluator = OfficialDreamPrivateEvaluator(DREAM_DIR)

    # Fixed random permutation of training indices so 10k ⊂ 100k ⊂ 1M ⊂ 6.64M cleanly
    rng = np.random.default_rng(2026)
    n_avail = len(tr_y_all) - 100_000
    perm_1m = 100_000 + rng.choice(n_avail, size=1_000_000, replace=False)

    schedule = [
        (10_000, 20, 256),
        (100_000, 10, 512),
        (1_000_000, 5, 512),
    ]

    curve = {}
    for n_sub, ep, bs in schedule:
        idx = perm_1m[:n_sub]
        sub_u8 = np.array(tr_u8_all[idx], copy=True)
        sub_y = np.array(tr_y_all[idx], dtype=np.float64, copy=True)
        curve[str(n_sub)] = {}
        for arch in ("pure_dir", "statmech_v3_admc2"):
            m, enc, ym, ys, va_mse, dt = train_subset(
                arch, sub_u8, sub_y, va_u8, va_y,
                channels=args.channels, blocks=args.blocks, epochs=ep, bs=bs, lr=3e-3, device=device, seed=args.seed,
            )
            te_p = predict_u8(m, enc, evaluator.te_u8, arch != "pure_dir", ym, ys, bs=1024, device=device)
            sc = evaluator.score(te_p)
            curve[str(n_sub)][arch] = {
                "epochs": ep, "val_mse": round(va_mse, 4), "train_s": round(dt, 1), **sc,
            }
            sr2 = sc["subset_r2"]
            print(
                f"  [N={n_sub:7,d} | {arch:18s} | {dt:5.1f}s] P={sc['official_pearson_score']:.4f} S={sc['official_spearman_score']:.4f} | "
                f"All={sr2['all']:.4f} Rnd={sr2['random']:.4f} Chal={sr2['challenging']:.4f} SNV={sr2['snvs']:.4f} "
                f"Tile={sr2['motif_tiling']:.4f} Yeast={sr2['yeast']:.4f} High={sr2['high']:.4f}",
                flush=True,
            )
            del m, enc; gc.collect(); torch.cuda.empty_cache()

        a = curve[str(n_sub)]["pure_dir"]
        b = curve[str(n_sub)]["statmech_v3_admc2"]
        deltas = {
            "d_P": round(b["official_pearson_score"] - a["official_pearson_score"], 4),
            "d_S": round(b["official_spearman_score"] - a["official_spearman_score"], 4),
            "d_all": round(b["subset_r2"]["all"] - a["subset_r2"]["all"], 4),
            "d_random": round(b["subset_r2"]["random"] - a["subset_r2"]["random"], 4),
            "d_challenging": round(b["subset_r2"]["challenging"] - a["subset_r2"]["challenging"], 4),
            "d_snvs": round(b["subset_r2"]["snvs"] - a["subset_r2"]["snvs"], 4),
            "d_tiling": round(b["subset_r2"]["motif_tiling"] - a["subset_r2"]["motif_tiling"], 4),
            "d_yeast": round(b["subset_r2"]["yeast"] - a["subset_r2"]["yeast"], 4),
        }
        curve[str(n_sub)]["delta_v3_minus_pure"] = deltas
        print(f"  >> Δ(v3_admc2 - pure_dir) at N={n_sub:,}: {deltas}", flush=True)

    # Append locked N = 6,639,258 official results for complete 4-point curve!
    p_full_pure = THIS_DIR / "results" / "dream2022_6m_gpu_game.json"
    p_full_v3 = THIS_DIR / "results" / "dream2022_6m_v3_admc2_gpu_game.json"
    if p_full_pure.exists() and p_full_v3.exists():
        j_p_raw = json.loads(p_full_pure.read_text())["models"]["pure_dir"]
        j_v_raw = json.loads(p_full_v3.read_text())["models"]["statmech_v3_admc2"]
        j_p = j_p_raw.get("private_leaderboard", j_p_raw)
        j_v = j_v_raw.get("private_leaderboard", j_v_raw)
        curve["6639258"] = {
            "pure_dir": j_p,
            "statmech_v3_admc2": j_v,
            "delta_v3_minus_pure": {
                "d_P": round(j_v["official_pearson_score"] - j_p["official_pearson_score"], 4),
                "d_S": round(j_v["official_spearman_score"] - j_p["official_spearman_score"], 4),
                "d_all": round(j_v["subset_r2"]["all"] - j_p["subset_r2"]["all"], 4),
                "d_random": round(j_v["subset_r2"]["random"] - j_p["subset_r2"]["random"], 4),
                "d_challenging": round(j_v["subset_r2"]["challenging"] - j_p["subset_r2"]["challenging"], 4),
                "d_snvs": round(j_v["subset_r2"]["snvs"] - j_p["subset_r2"]["snvs"], 4),
                "d_tiling": round(j_v["subset_r2"]["motif_tiling"] - j_p["subset_r2"]["motif_tiling"], 4),
                "d_yeast": round(j_v["subset_r2"]["yeast"] - j_p["subset_r2"]["yeast"], 4),
            },
        }
        print(f"  >> Δ(v3_admc2 - pure_dir) at N=6,639,258 (locked): {curve['6639258']['delta_v3_minus_pure']}", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"config": vars(args), "curve": curve}, indent=2))
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
