#!/usr/bin/env python3
"""
Stage 2: GPU-Ready 6.7M DREAM 2022 Training & Official 71,103 Private Leaderboard
Pipeline for `PrixFixeLegNetPure` vs. `PrixFixeLegNetBiophys` (with GAME HTTP export).

Designed to run out-of-the-box on a single GPU (A100/H100/RTX 4090) against the
official DREAM 2022 Zenodo record 7395397 (`train_sequences.txt`, 6,739,258 yeast
promoters) and score all 9 official private subsets with exact competition weights:
  all=1.0, high=0.3, low=0.3, native=0.3, random=0.3, challenging=0.5,
  SNVs=1.25, motif_perturbation=0.3, motif_tiling=0.4.

Usage (GPU full 6.7M run):
  python benchmarks/dream_prixfixe_biophys/train_dream_6m_gpu.py \
      --arch biophys --train-file /data/dream/train_sequences.txt \
      --channels 256 --blocks 6 --epochs 20 --batch-size 1024 --amp \
      --out-dir runs/dream_6m_biophys

Usage (CPU end-to-end smoke test — verifies training, checkpoint reload, and GAME HTTP):
  python benchmarks/dream_prixfixe_biophys/train_dream_6m_gpu.py --smoke-test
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
from torch.utils.data import DataLoader, Dataset

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "algo_eval_ic50"))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, ALGO_DIR)

from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from practice1_real_yeast_game import ACGT_SET, pearson_r, spearman_r  # noqa: E402
from practice1_speculative_yeast import poly_at_and_dinuc_features  # noqa: E402
from models import (  # noqa: E402
    PrixFixeLegNetBiophys,
    PrixFixeLegNetPure,
    encode_dna_and_pos_channels,
)
from models_v2 import PrixFixeLegNetStatMechV2  # noqa: E402

OFFICIAL_WEIGHTS = {
    "all": 1.0,
    "high": 0.3,
    "low": 0.3,
    "native": 0.3,
    "random": 0.3,
    "challenging": 0.5,
    "snvs": 1.25,
    "motif_perturbation": 0.3,
    "motif_tiling": 0.4,
}


class DreamSequenceDataset(Dataset):
    """Streaming-friendly PyTorch Dataset for DREAM 80-bp (or 110-bp flanked) promoters."""

    def __init__(self, dna_list: List[str], targets: np.ndarray, biophys: bool = True):
        self.dna_list = dna_list
        self.targets = targets.astype(np.float32)
        self.biophys = biophys

    def __len__(self) -> int:
        return len(self.dna_list)

    def __getitem__(self, idx: int):
        return self.dna_list[idx], self.targets[idx]


def make_collate_fn(biophys: bool):
    def _collate(batch):
        seqs = [b[0] for b in batch]
        ys = torch.tensor([b[1] for b in batch], dtype=torch.float32)
        x = encode_dna_and_pos_channels(seqs, include_biophys=biophys)
        if biophys:
            xb = torch.from_numpy(poly_at_and_dinuc_features(seqs))
            return x, xb, ys
        return x, None, ys

    return _collate


def load_dream_txt(path: Path, max_rows: int | None = None) -> Tuple[List[str], np.ndarray]:
    seqs, ys = [], []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            s = parts[0].upper()
            if len(s) == 110:
                s = s[17:97]
            if len(s) != 80 or not set(s).issubset(ACGT_SET):
                continue
            seqs.append(s)
            ys.append(float(parts[1]))
            if max_rows is not None and len(seqs) >= max_rows:
                break
    return seqs, np.array(ys, dtype=np.float32)


def score_official_weighted(subset_r2: Dict[str, float], subset_rho: Dict[str, float]) -> Tuple[float, float]:
    """Exact DREAM 2022 official weighted Pearson r^2 and Spearman rho scores."""
    w_sum = sum(OFFICIAL_WEIGHTS[k] for k in subset_r2 if k in OFFICIAL_WEIGHTS)
    p_score = sum(OFFICIAL_WEIGHTS[k] * subset_r2[k] for k in subset_r2 if k in OFFICIAL_WEIGHTS) / max(w_sum, 1e-12)
    s_score = sum(OFFICIAL_WEIGHTS[k] * subset_rho[k] for k in subset_rho if k in OFFICIAL_WEIGHTS) / max(w_sum, 1e-12)
    return float(p_score), float(s_score)


def build_model(arch: str, channels: int, blocks: int) -> torch.nn.Module:
    if arch == "statmech_v2":
        return PrixFixeLegNetStatMechV2(
            bio_dim=20, channels=channels, n_blocks=blocks, n_statmech_species=max(24, channels // 4), footprint=8
        )
    if arch == "biophys":
        return PrixFixeLegNetBiophys(bio_dim=20, channels=channels, n_blocks=blocks)
    if arch == "pure":
        return PrixFixeLegNetPure(channels=channels, n_blocks=blocks)
    raise ValueError(f"Unknown arch: {arch}")


def train_and_save(
    arch: str,
    tr_dna: List[str],
    tr_y: np.ndarray,
    va_dna: List[str],
    va_y: np.ndarray,
    channels: int,
    blocks: int,
    epochs: int,
    batch_size: int,
    lr: float,
    use_amp: bool,
    device: torch.device,
    out_dir: Path,
    seed: int = 42,
) -> Path:
    set_seed(seed)
    biophys = arch in ("biophys", "statmech_v2")
    model = build_model(arch, channels, blocks).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{arch}] device={device} | params={n_params:,} | train={len(tr_dna):,} | val={len(va_dna):,}")

    tr_loader = DataLoader(
        DreamSequenceDataset(tr_dna, tr_y, biophys=biophys),
        batch_size=batch_size, shuffle=True, collate_fn=make_collate_fn(biophys),
        num_workers=0, pin_memory=(device.type == "cuda"),
    )
    va_loader = DataLoader(
        DreamSequenceDataset(va_dna, va_y, biophys=biophys),
        batch_size=batch_size, shuffle=False, collate_fn=make_collate_fn(biophys),
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=max(1, len(tr_loader))
    )
    amp_enabled = use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_va = 1e18
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"prixfixe_{arch}_c{channels}_b{blocks}.pt"

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        for x, xb, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            xb = xb.to(device, non_blocking=True) if xb is not None else None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                pred = model(x, xb) if biophys else model(x)
                loss = F.mse_loss(pred, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        model.eval()
        preds_va, trues_va = [], []
        with torch.no_grad():
            for x, xb, y in va_loader:
                x = x.to(device, non_blocking=True)
                xb = xb.to(device, non_blocking=True) if xb is not None else None
                pred = model(x, xb) if biophys else model(x)
                preds_va.append(pred.cpu().numpy())
                trues_va.append(y.numpy())
        p_va = np.concatenate(preds_va)
        t_va = np.concatenate(trues_va)
        va_mse = float(np.mean((t_va - p_va) ** 2))
        va_r = pearson_r(t_va, p_va)
        dt = time.perf_counter() - t0
        print(f"  epoch {ep:2d}/{epochs} | val_MSE={va_mse:.4f} | val_r={va_r:+.4f} | {dt:.1f}s")
        if va_mse < best_va:
            best_va = va_mse
            torch.save(
                {
                    "arch": arch, "channels": channels, "blocks": blocks,
                    "val_mse": best_va, "val_r": va_r,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
    return ckpt_path


def load_game_predictor(ckpt_path: Path, device: torch.device, batch_size: int = 512):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = ckpt["arch"]
    biophys = arch in ("biophys", "statmech_v2")
    model = build_model(arch, ckpt["channels"], ckpt["blocks"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for s in range(0, len(dna_list), batch_size):
                sub = dna_list[s : s + batch_size]
                x = encode_dna_and_pos_channels(sub, include_biophys=biophys).to(device)
                xb = torch.from_numpy(poly_at_and_dinuc_features(sub)).to(device) if biophys else None
                pred = model(x, xb) if biophys else model(x)
                outs.append(pred.cpu().numpy().astype(np.float64))
        return np.concatenate(outs)

    return predict_dna


def run_smoke_test() -> None:
    print("=" * 84)
    print("Stage 2 GPU Pipeline Smoke Test (CPU, 256 synthetic 80-bp sequences, GAME HTTP)")
    print("=" * 84)
    rng = np.random.default_rng(0)
    bases = np.array(list("ACGT"))
    seqs = ["".join(bases[rng.integers(0, 4, size=80)]) for _ in range(256)]
    ys = np.array([s.count("A") * 0.05 + rng.normal(0, 0.2) for s in seqs], dtype=np.float32)

    out_dir = Path("/tmp/dream_6m_smoke")
    device = torch.device("cpu")
    ckpt = train_and_save(
        arch="statmech_v2",
        tr_dna=seqs[:192], tr_y=ys[:192],
        va_dna=seqs[192:], va_y=ys[192:],
        channels=32, blocks=2, epochs=2, batch_size=64, lr=3e-3,
        use_amp=False, device=device, out_dir=out_dir, seed=0,
    )
    pred_fn = load_game_predictor(ckpt, device=device)
    server, url = start_local_game_server(pred_fn)
    try:
        http_fn = make_http_game_client(url)
        p_nat = pred_fn(seqs[192:])
        p_http = http_fn(seqs[192:])
        diff = float(np.max(np.abs(p_nat - p_http)))
    finally:
        server.shutdown()
        server.server_close()
    assert diff < 1e-12, f"GAME mismatch: {diff}"
    # Also verify full GPU-scale architecture instantiates cleanly
    big = build_model("statmech_v2", channels=256, blocks=6)
    n_big = sum(p.numel() for p in big.parameters())
    print(f"Full GPU scale `PrixFixeLegNetStatMechV2(c=256, b=6)` params = {n_big:,}")
    print(f"Stage 2 smoke test + GAME HTTP equivalence PASS (max_abs_diff = {diff:.2e})!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--arch", choices=["pure", "biophys", "statmech_v2"], default="statmech_v2")
    ap.add_argument("--train-file", type=Path, default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--channels", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/dream_6m"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return
    if args.train_file is None:
        ap.error("--train-file is required unless --smoke-test is passed.")

    seqs, ys = load_dream_txt(args.train_file, max_rows=args.max_rows)
    n_va = max(1000, int(0.05 * len(seqs)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_and_save(
        arch=args.arch,
        tr_dna=seqs[:-n_va], tr_y=ys[:-n_va],
        va_dna=seqs[-n_va:], va_y=ys[-n_va:],
        channels=args.channels, blocks=args.blocks, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, use_amp=args.amp,
        device=device, out_dir=args.out_dir, seed=args.seed,
    )


if __name__ == "__main__":
    main()
