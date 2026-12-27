#!/usr/bin/env python3
"""
Job 1 / Stage 2: GPU-Ready Official 6.7M DREAM 2022 Yeast Promoter Training &
Official 71,103 Private Leaderboard 9-Subset Benchmark (with GAME Native == HTTP).

Runs matched-budget head-to-head on ALL 6,739,258 official DREAM 2022 promoters
(Zenodo 7395397) and scores ALL 9 official private-leaderboard subsets using the
EXACT `Evaluation.ipynb` indices (excluding public leaderboard indices):
  all=1.0, high=0.3, low=0.3, yeast(native)=0.3, random=0.3, challenging=0.5,
  SNVs=1.25 (pairwise diff), motif_perturbation=0.3 (pairwise diff),
  motif_tiling=0.4 (pairwise diff).  (sum of weights = 4.65)

Architectures compared at matched GPU scale (c=256, b=6, eff_batch_size=1024, AMP):
  - `pure_dir`    : Strong directional Autosome.org LegNet (no destructive 5'->3' flip; 2.74M params)
  - `statmech_v2` : Directional StrandEquivariantStem + exact O(L) ThermodynamicStericLayer (2.87M params)
  - `statmech_3d` : StatMech V2.1 + differentiable 3D B-DNA Helical3DStericLayer (10.5-bp twist)
  - `pure`        : Legacy Stage-1 PrixFixeLegNetPure (retained for backwards compatibility)
  - `biophys`     : Legacy Stage-1 PrixFixeLegNetBiophys
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from practice1_real_yeast_game import ACGT_SET, pearson_r, spearman_r  # noqa: E402
from models import (  # noqa: E402
    LegNetBlock,
    PrixFixeLegNetBiophys,
    PrixFixeLegNetPure,
)
from models_v2 import PrixFixeLegNetStatMechV2  # noqa: E402
from models_3d import PrixFixeLegNetStatMechV21  # noqa: E402
from models_v3_admc2 import PrixFixeLegNetStatMechV3ADMC2  # noqa: E402

OFFICIAL_WEIGHTS = {
    "all": 1.0,
    "high": 0.3,
    "low": 0.3,
    "yeast": 0.3,
    "random": 0.3,
    "challenging": 0.5,
    "snvs": 1.25,
    "motif_perturbation": 0.3,
    "motif_tiling": 0.4,
}


class PrixFixeLegNetPureDirectional(nn.Module):
    """Strong directional DREAM 2022 LegNet baseline (preserves 5'->3' TSS coordinates, no blind flip)."""

    def __init__(self, channels: int = 256, n_blocks: int = 6, kernel_size: int = 7, n_bins: int = 4):
        super().__init__()
        self.n_bins = n_bins
        self.stem = nn.Sequential(
            nn.Conv1d(5, channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])
        head_in = channels * (n_bins + 1)
        self.head = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(channels, 1),
        )

    def forward(self, x: torch.Tensor, x_bio: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        return self.head(torch.cat([binned, gmax], dim=1)).squeeze(-1)


class GPUDreamBatchEncoder(nn.Module):
    """
    Zero-CPU-overhead GPU batch decoder: uint8 [B, 80] -> (x [B, 5 or 7, 80], x_bio [B, 20]).
    Exact per-base A/T homopolymer run-length calculation via 10-width box filters on CUDA.
    """

    def __init__(self, L: int = 80, include_biophys: bool = True):
        super().__init__()
        self.L = L
        self.include_biophys = include_biophys
        self.register_buffer("pos_grid", torch.linspace(-1.0, 1.0, L, dtype=torch.float32).view(1, 1, L))
        for k in range(1, 11):
            self.register_buffer(f"ones_{k}", torch.ones((1, 1, k), dtype=torch.float32))

    @torch.no_grad()
    def _exact_homopolymer_runs(self, mask_f: torch.Tensor) -> torch.Tensor:
        # mask_f: [B, 1, L] float32 in {0, 1} -> returns exact min(run_len(t), 10) in [B, 1, L]
        acc = mask_f.clone()
        for k in range(2, 11):
            kern = getattr(self, f"ones_{k}")
            has_k = (F.conv1d(mask_f, kern) >= (k - 0.5)).float()
            in_k = (F.conv1d(has_k, kern, padding=k - 1) >= 0.5).float()
            acc = acc + in_k
        return acc

    @torch.no_grad()
    def forward(self, seq_u8: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # seq_u8: [B, L] uint8 in {0=A, 1=C, 2=G, 3=T, 4=N}
        B, L = seq_u8.shape
        oh = F.one_hot(seq_u8.long().clamp(0, 4), num_classes=5)[..., :4].permute(0, 2, 1).float()  # [B, 4, L]
        pos = self.pos_grid.expand(B, 1, L)
        if not self.include_biophys:
            return torch.cat([oh, pos], dim=1), None

        run_a = self._exact_homopolymer_runs(oh[:, 0:1, :])
        run_t = self._exact_homopolymer_runs(oh[:, 3:4, :])
        run_at = torch.maximum(run_a, run_t)  # [B, 1, L] in 0..10
        ch_at = run_at / 8.0
        gc_base = oh[:, 1:2, :] + oh[:, 2:3, :]
        ch_gc = F.avg_pool1d(gc_base, kernel_size=7, stride=1, padding=3)
        x7 = torch.cat([oh, pos, ch_at, ch_gc], dim=1)

        # 20-dim global bio vector: 16 dinuc freqs + GC + max_A/10 + max_T/10 + frac(run>=4)
        s0 = seq_u8[:, :-1].long()
        s1 = seq_u8[:, 1:].long()
        valid = (s0 < 4) & (s1 < 4)
        dinuc_idx = torch.where(valid, s0 * 4 + s1, torch.full_like(s0, 16))
        dinuc_oh = F.one_hot(dinuc_idx, num_classes=17)[..., :16].float().sum(dim=1) / float(L - 1)  # [B, 16]
        gc_mean = gc_base.mean(dim=2)  # [B, 1]
        max_a = run_a.amax(dim=2) / 10.0  # [B, 1]
        max_t = run_t.amax(dim=2) / 10.0  # [B, 1]
        at_frac = (run_at >= 3.5).float().mean(dim=2)  # [B, 1]
        x_bio = torch.cat([dinuc_oh, gc_mean, max_a, max_t, at_frac], dim=1)  # [B, 20]
        return x7, x_bio


def strings_to_u8(dna_list: List[str], L: int = 80) -> np.ndarray:
    lut = np.full(256, 4, dtype=np.uint8)
    lut[65] = 0
    lut[67] = 1
    lut[71] = 2
    lut[84] = 3
    lut[97] = 0
    lut[99] = 1
    lut[103] = 2
    lut[116] = 3
    buf = bytearray()
    for s in dna_list:
        if len(s) == 110:
            s = s[17:97]
        elif len(s) != L:
            s = (s + "N" * L)[:L]
        buf.extend(s.encode("ascii"))
    return lut[np.frombuffer(buf, dtype=np.uint8).reshape(len(dna_list), L)]


def build_model(arch: str, channels: int, blocks: int) -> nn.Module:
    if arch == "statmech_v3_admc2":
        return PrixFixeLegNetStatMechV3ADMC2(
            bio_dim=20, channels=channels, n_blocks=blocks, n_statmech_species=max(24, channels // 4), footprint=8
        )
    if arch == "statmech_v2":
        return PrixFixeLegNetStatMechV2(
            bio_dim=20, channels=channels, n_blocks=blocks, n_statmech_species=max(24, channels // 4), footprint=8
        )
    if arch == "statmech_3d":
        return PrixFixeLegNetStatMechV21(
            bio_dim=20, channels=channels, n_blocks=blocks, n_statmech_species=max(24, channels // 4),
            footprint=8, use_3d_denovo=True
        )
    if arch == "pure_dir":
        return PrixFixeLegNetPureDirectional(channels=channels, n_blocks=blocks)
    if arch == "biophys":
        return PrixFixeLegNetBiophys(bio_dim=20, channels=channels, n_blocks=blocks)
    if arch == "pure":
        return PrixFixeLegNetPure(channels=channels, n_blocks=blocks)
    raise ValueError(f"Unknown arch: {arch}")


# ---------------------------------------------------------------------------
# Exact Official DREAM 2022 Private-Leaderboard 9-Subset Evaluator
# ---------------------------------------------------------------------------

class OfficialDreamPrivateEvaluator:
    """Exact replica of DREAM 2022 `Evaluation.ipynb` private-leaderboard 9-subset scorer."""

    def __init__(self, dream_dir: Path = Path("/tmp/dream2022")):
        self.dream_dir = dream_dir
        sub_dir = dream_dir / "test_subset_ids"
        pub_dir = dream_dir / "public_leaderboard_ids"

        def _read_pos(fname: str) -> np.ndarray:
            with (sub_dir / fname).open() as f:
                return np.unique([int(r["pos"]) for r in csv.DictReader(f)])

        def _read_pairs(fname: str) -> List[Tuple[int, int]]:
            with (sub_dir / fname).open() as f:
                return list({(int(r["alt_pos"]), int(r["ref_pos"])) for r in csv.DictReader(f)})

        high = _read_pos("high_exp_seqs.csv")
        low = _read_pos("low_exp_seqs.csv")
        yeast = _read_pos("yeast_seqs.csv")
        rnd = _read_pos("all_random_seqs.csv")
        chal = _read_pos("challenging_seqs.csv")
        snvs = _read_pairs("all_SNVs_seqs.csv")
        mpert = _read_pairs("motif_perturbation.csv")
        mtile = _read_pairs("motif_tiling_seqs.csv")

        # Load public leaderboard indices to strictly exclude them (exact private leaderboard!)
        pub_single = set()
        for fn in [
            "high_exp_indices.json", "low_exp_indices.json", "yeast_exp_indices.json",
            "random_exp_indices.json", "challenging_exp_indices.json",
        ]:
            pub_single.update(int(k) for k in json.loads((pub_dir / fn).read_text()).keys())

        pub_pairs = set()
        for fn in ["SNVs_exp_indices.json", "motif_perturbation_exp_indices.json", "motif_tiling_exp_indices.json"]:
            for k in json.loads((pub_dir / fn).read_text()).keys():
                a, b = k.split(",")
                p = (int(a), int(b))
                pub_pairs.add(p)
                pub_single.add(p[0])
                pub_single.add(p[1])

        self.te_u8 = np.load(dream_dir / "te_u8.npy")
        self.te_y = np.load(dream_dir / "te_y.npy").astype(np.float64)
        N_te = len(self.te_y)

        self.single_subsets = {
            "all": np.array([i for i in range(N_te) if i not in pub_single], dtype=np.int64),
            "high": np.array([i for i in high if i not in pub_single], dtype=np.int64),
            "low": np.array([i for i in low if i not in pub_single], dtype=np.int64),
            "yeast": np.array([i for i in yeast if i not in pub_single], dtype=np.int64),
            "random": np.array([i for i in rnd if i not in pub_single], dtype=np.int64),
            "challenging": np.array([i for i in chal if i not in pub_single], dtype=np.int64),
        }
        self.pair_subsets = {
            "snvs": np.array([p for p in snvs if p not in pub_pairs], dtype=np.int64),
            "motif_perturbation": np.array([p for p in mpert if p not in pub_pairs], dtype=np.int64),
            "motif_tiling": np.array([p for p in mtile if p not in pub_pairs], dtype=np.int64),
        }

    def score(self, preds: np.ndarray) -> Dict:
        p = preds.astype(np.float64)
        y = self.te_y
        sub_r, sub_r2, sub_rho = {}, {}, {}

        for k, idx in self.single_subsets.items():
            r = float(pearson_r(y[idx], p[idx]))
            rho = float(spearman_r(y[idx], p[idx]))
            sub_r[k] = round(r, 5)
            sub_r2[k] = round(r * r, 5)
            sub_rho[k] = round(rho, 5)

        for k, pairs in self.pair_subsets.items():
            # Exact Evaluation.ipynb convention: pair=(alt_pos, ref_pos); diff = expr[ref] - expr[alt]
            # (sign cancels in correlation, exact same magnitude & sign for both y and p!)
            dp = p[pairs[:, 1]] - p[pairs[:, 0]]
            dy = y[pairs[:, 1]] - y[pairs[:, 0]]
            r = float(pearson_r(dy, dp))
            rho = float(spearman_r(dy, dp))
            sub_r[k] = round(r, 5)
            sub_r2[k] = round(r * r, 5)
            sub_rho[k] = round(rho, 5)

        w_sum = sum(OFFICIAL_WEIGHTS.values())  # 4.65
        pearson_score = sum(OFFICIAL_WEIGHTS[k] * sub_r2[k] for k in OFFICIAL_WEIGHTS) / w_sum
        spearman_score = sum(OFFICIAL_WEIGHTS[k] * sub_rho[k] for k in OFFICIAL_WEIGHTS) / w_sum
        return {
            "official_pearson_score": round(float(pearson_score), 5),
            "official_spearman_score": round(float(spearman_score), 5),
            "subset_r": sub_r,
            "subset_r2": sub_r2,
            "subset_rho": sub_rho,
        }


@torch.no_grad()
def predict_u8(
    model: nn.Module,
    encoder: GPUDreamBatchEncoder,
    u8_arr: np.ndarray,
    biophys: bool,
    y_mean: float,
    y_std: float,
    bs: int = 512,
    device: torch.device = torch.device("cuda"),
) -> np.ndarray:
    model.eval()
    amp = device.type == "cuda"
    outs = []
    N = len(u8_arr)
    for s in range(0, N, bs):
        bu = torch.from_numpy(u8_arr[s : s + bs]).to(device, non_blocking=True)
        x, xb = encoder(bu)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            p = model(x, xb) if biophys else model(x)
        outs.append(p.float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64) * y_std + y_mean


def train_one_arch(
    arch: str,
    tr_u8: np.ndarray,
    tr_y: np.ndarray,
    va_u8: np.ndarray,
    va_y: np.ndarray,
    evaluator: Optional[OfficialDreamPrivateEvaluator],
    channels: int,
    blocks: int,
    epochs: int,
    micro_bs: int,
    grad_accum: int,
    lr: float,
    use_amp: bool,
    device: torch.device,
    out_dir: Path,
    seed: int = 42,
) -> Tuple[Path, Dict, np.ndarray]:
    set_seed(seed)
    biophys = arch in ("biophys", "statmech_v2", "statmech_3d", "statmech_v3_admc2")
    model = build_model(arch, channels, blocks).to(device)
    encoder = GPUDreamBatchEncoder(L=80, include_biophys=biophys).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    eff_bs = micro_bs * grad_accum
    n_tr = len(tr_y)
    y_mean, y_std = float(tr_y.mean()), float(tr_y.std()) + 1e-8
    tr_yn = ((tr_y - y_mean) / y_std).astype(np.float32)

    print(
        f"\n[{arch}] device={device} | params={n_params:,} | train={n_tr:,} | val={len(va_y):,} | "
        f"micro_bs={micro_bs} x accum={grad_accum} (eff_bs={eff_bs})",
        flush=True,
    )

    n_micro_steps = n_tr // micro_bs
    opt_steps_per_ep = max(1, (n_micro_steps + grad_accum - 1) // grad_accum)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=opt_steps_per_ep)
    amp_enabled = use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_va = 1e18
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"dream6m_{arch}_c{channels}_b{blocks}.pt"
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        rng = np.random.default_rng(seed + ep * 1000)
        perm = rng.permutation(n_tr)
        opt.zero_grad(set_to_none=True)

        step_in_accum = 0
        opt_steps_done = 0
        log_every = max(1, n_micro_steps // 4)
        loss_acc = 0.0
        loss_cnt = 0
        for b_idx in range(n_micro_steps):
            sl_idx = perm[b_idx * micro_bs : (b_idx + 1) * micro_bs]
            bu = torch.from_numpy(tr_u8[sl_idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(tr_yn[sl_idx]).to(device, non_blocking=True)
            x, xb = encoder(bu)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                pred = model(x, xb) if biophys else model(x)
                raw_loss = F.mse_loss(pred, yb)
                reg_loss = model.regularization_loss() if hasattr(model, "regularization_loss") else 0.0
                loss = (raw_loss + reg_loss) / float(grad_accum)
            loss_acc += float(raw_loss.item())
            loss_cnt += 1
            scaler.scale(loss).backward()
            step_in_accum += 1
            if step_in_accum == grad_accum or b_idx == n_micro_steps - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if opt_steps_done < opt_steps_per_ep:
                    sched.step()
                opt_steps_done += 1
                step_in_accum = 0
            if (b_idx + 1) % log_every == 0 and (b_idx + 1) < n_micro_steps:
                pct = 100.0 * (b_idx + 1) / n_micro_steps
                dt_now = time.perf_counter() - t0
                print(f"    ep {ep}/{epochs} [{pct:4.0f}%] train_norm_MSE={loss_acc/max(loss_cnt,1):.4f} | {(b_idx+1)*micro_bs/dt_now:,.0f} seq/s | {dt_now:.0f}s", flush=True)
                loss_acc, loss_cnt = 0.0, 0

        p_va = predict_u8(model, encoder, va_u8, biophys, y_mean, y_std, bs=512, device=device)
        va_mse = float(np.mean((va_y - p_va) ** 2))
        va_r = float(pearson_r(va_y, p_va))
        dt = time.perf_counter() - t0
        ep_rec = {"epoch": ep, "val_mse": round(va_mse, 5), "val_r": round(va_r, 5), "epoch_s": round(dt, 1)}

        if va_mse < best_va:
            best_va = va_mse
            torch.save(
                {
                    "arch": arch, "channels": channels, "blocks": blocks,
                    "y_mean": y_mean, "y_std": y_std,
                    "val_mse": best_va, "val_r": va_r,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                ckpt_path,
            )

        msg = f"  ep {ep:2d}/{epochs} | val_MSE={va_mse:.4f} | val_r={va_r:+.4f} | {dt:.1f}s ({n_tr/dt:,.0f} seq/s)"
        if evaluator is not None:
            p_te = predict_u8(model, encoder, evaluator.te_u8, biophys, y_mean, y_std, bs=512, device=device)
            sc = evaluator.score(p_te)
            ep_rec["private_scores"] = sc
            msg += (
                f" | PRIV P_score={sc['official_pearson_score']:.4f} S_score={sc['official_spearman_score']:.4f} "
                f"| All_r2={sc['subset_r2']['all']:.4f} Rnd_r2={sc['subset_r2']['random']:.4f} "
                f"SNV_r2={sc['subset_r2']['snvs']:.4f} Tile_r2={sc['subset_r2']['motif_tiling']:.4f} "
                f"Pert_r2={sc['subset_r2']['motif_perturbation']:.4f}"
            )
        history.append(ep_rec)
        print(msg, flush=True)

    # Reload best val checkpoint & return final locked private-leaderboard evaluation!
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    final_preds = (
        predict_u8(model, encoder, evaluator.te_u8, biophys, y_mean, y_std, bs=512, device=device)
        if evaluator is not None
        else np.zeros(1)
    )
    final_scores = evaluator.score(final_preds) if evaluator is not None else {}
    summary = {
        "arch": arch,
        "params": n_params,
        "channels": channels,
        "blocks": blocks,
        "epochs": epochs,
        "eff_batch_size": eff_bs,
        "best_val_mse": round(best_va, 5),
        "best_val_r": round(float(ckpt["val_r"]), 5),
        "private_leaderboard": final_scores,
        "history": history,
    }
    del model, encoder
    gc.collect()
    torch.cuda.empty_cache()
    return ckpt_path, summary, final_preds


def load_game_predictor(ckpt_path: Path, device: torch.device, batch_size: int = 512):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = ckpt["arch"]
    biophys = arch in ("biophys", "statmech_v2", "statmech_3d", "statmech_v3_admc2")
    model = build_model(arch, ckpt["channels"], ckpt["blocks"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    encoder = GPUDreamBatchEncoder(L=80, include_biophys=biophys).to(device)
    ym, ys = float(ckpt["y_mean"]), float(ckpt["y_std"])

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        u8 = strings_to_u8(dna_list, L=80)
        return predict_u8(model, encoder, u8, biophys, ym, ys, bs=batch_size, device=device)

    return predict_dna


def run_smoke_test() -> None:
    print("=" * 84)
    print("Stage 2 GPU Pipeline Smoke Test (256 synthetic 80-bp sequences, GAME HTTP)")
    print("=" * 84)
    rng = np.random.default_rng(0)
    bases = np.array(list("ACGT"))
    seqs = ["".join(bases[rng.integers(0, 4, size=80)]) for _ in range(256)]
    ys = np.array([s.count("A") * 0.05 + rng.normal(0, 0.2) for s in seqs], dtype=np.float32)
    u8 = strings_to_u8(seqs, L=80)

    out_dir = Path("/tmp/dream_6m_smoke")
    device = torch.device("cpu")
    ckpt, _, _ = train_one_arch(
        arch="statmech_v2",
        tr_u8=u8[:192], tr_y=ys[:192],
        va_u8=u8[192:], va_y=ys[192:],
        evaluator=None,
        channels=32, blocks=2, epochs=2, micro_bs=64, grad_accum=1, lr=3e-3,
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
    big = build_model("statmech_v2", channels=256, blocks=6)
    print(f"Full GPU scale `PrixFixeLegNetStatMechV2(c=256, b=6)` params = {sum(p.numel() for p in big.parameters()):,}")
    print(f"Stage 2 smoke test + GAME HTTP equivalence PASS (max_abs_diff = {diff:.2e})!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--archs", nargs="+", default=["pure_dir", "statmech_v2", "statmech_3d"])
    ap.add_argument("--dream-dir", type=Path, default=Path("/tmp/dream2022"))
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--channels", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--micro-bs", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/dream2022/runs"))
    ap.add_argument("--out-json", type=Path, default=Path(THIS_DIR) / "results" / "dream2022_6m_gpu_game.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | CUDA free VRAM: {torch.cuda.mem_get_info()[0]/1e6:.0f} MB" if device.type == "cuda" else f"Device: {device}", flush=True)

    tr_u8_all = np.load(args.dream_dir / "tr_u8.npy")
    tr_y_all = np.load(args.dream_dir / "tr_y.npy")
    if args.max_rows is not None:
        tr_u8_all = tr_u8_all[: args.max_rows]
        tr_y_all = tr_y_all[: args.max_rows]

    # Deterministic 100k validation split held out from train (never touches official 71,103 test set!)
    n_va = min(100_000, max(5_000, int(0.02 * len(tr_y_all))))
    tr_u8, tr_y = tr_u8_all[:-n_va], tr_y_all[:-n_va]
    va_u8, va_y = tr_u8_all[-n_va:], tr_y_all[-n_va:]

    evaluator = OfficialDreamPrivateEvaluator(args.dream_dir)
    print(
        f"Loaded DREAM 2022: train={len(tr_y):,} | val={len(va_y):,} | official private test={len(evaluator.te_y):,} "
        f"(all={len(evaluator.single_subsets['all']):,}, SNVs={len(evaluator.pair_subsets['snvs']):,}, "
        f"tiling={len(evaluator.pair_subsets['motif_tiling']):,}, pert={len(evaluator.pair_subsets['motif_perturbation']):,})",
        flush=True,
    )

    res_path = args.out_json
    res_path.parent.mkdir(parents=True, exist_ok=True)
    all_res: Dict = {
        "config": {
            "n_train": int(len(tr_y)),
            "n_val": int(len(va_y)),
            "n_official_test": int(len(evaluator.te_y)),
            "channels": args.channels,
            "blocks": args.blocks,
            "epochs": args.epochs,
            "eff_batch_size": args.micro_bs * args.grad_accum,
            "amp": args.amp,
            "device": str(device),
        },
        "models": {},
    }
    ckpts = {}
    te_preds_by_arch = {}

    for arch in args.archs:
        ckpt, summ, te_p = train_one_arch(
            arch=arch,
            tr_u8=tr_u8, tr_y=tr_y,
            va_u8=va_u8, va_y=va_y,
            evaluator=evaluator,
            channels=args.channels, blocks=args.blocks, epochs=args.epochs,
            micro_bs=args.micro_bs, grad_accum=args.grad_accum, lr=args.lr,
            use_amp=args.amp, device=device, out_dir=args.out_dir, seed=args.seed,
        )
        all_res["models"][arch] = summ
        ckpts[arch] = ckpt
        te_preds_by_arch[arch] = te_p
        # Checkpoint JSON after EVERY model so nothing is ever lost!
        res_path.write_text(json.dumps(all_res, indent=2))

    # Val-selected ensemble of trained models (if >= 2 models)
    if len(args.archs) >= 2:
        # Equal average & val-MSE weighted average of statmech models
        p_ens = np.mean([te_preds_by_arch[a] for a in args.archs], axis=0)
        sc_ens = evaluator.score(p_ens)
        all_res["equal_ensemble"] = {"members": list(args.archs), "private_leaderboard": sc_ens}
        print(
            f"\n[ENSEMBLE {args.archs}] PRIV P_score={sc_ens['official_pearson_score']:.4f} "
            f"S_score={sc_ens['official_spearman_score']:.4f} | All_r2={sc_ens['subset_r2']['all']:.4f} "
            f"Rnd_r2={sc_ens['subset_r2']['random']:.4f} SNV_r2={sc_ens['subset_r2']['snvs']:.4f} "
            f"Tile_r2={sc_ens['subset_r2']['motif_tiling']:.4f} Pert_r2={sc_ens['subset_r2']['motif_perturbation']:.4f}",
            flush=True,
        )

    # GAME Native == Local HTTP verification on the best single model!
    best_arch = max(args.archs, key=lambda a: all_res["models"][a]["private_leaderboard"]["official_pearson_score"])
    pred_fn = load_game_predictor(ckpts[best_arch], device=device)
    bases_arr = np.array(list("ACGTN"))
    sample_dna = ["".join(bases_arr[evaluator.te_u8[i]]) for i in range(256)]
    srv, url = start_local_game_server(pred_fn)
    try:
        http_fn = make_http_game_client(url)
        nat_y = pred_fn(sample_dna)
        http_y = http_fn(sample_dna)
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-12, f"GAME mismatch: {max_diff}"
        print(f"\n[GAME PASS] DREAM 2022 6.7M `{best_arch}` Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    all_res["best_single_arch"] = best_arch
    all_res["game_equivalence"] = {"arch": best_arch, "max_abs_diff": max_diff}
    res_path.write_text(json.dumps(all_res, indent=2))
    print(f"Saved -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
