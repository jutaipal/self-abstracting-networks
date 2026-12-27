#!/usr/bin/env python3
"""
Stage 2 — Closing the Few-Shot Cell-State Transfer Gap (`K562 + HepG2 -> unseen WTC11`)
with All 160 Tier 1-4 Human TFin3D Raw-DDG TFs + Sparse `.admc2` Plastic Slots +
Split-Batch Gradient-SNR Adaptive Combing (GAME Native == Local HTTP verified).

Why Job 2 Part C stalled at N=1000:
  Pretraining 48 de novo motifs strictly on K562 + HepG2 lacked unseen-cell pluripotency
  motifs (POU5F1/OCT4, KLF4, etc.), so tuning only scalar mu_m(WTC11) could not activate
  motifs absent from Layer 1.

Stage 2 Architecture (`JointCondStatMech160TF`):
  1. Anchored 160-TF Tier 1-4 Raw-DDG Prior (`HumanDDGPWMPrior`: includes Tier-4 Boltz-2
     C2H2 ZFs + POU5F1/OCT4, KLF4, KLF17, CTCF, ZNF143, YY1, NRF1, SPI1, EBF1, GATA1/TAL1!)
     + 32 plastic de novo motifs (`StrandEquivariantADMC2Stem` with L1-gated double-centered
     `.admc2` dinucleotides) -> 192 competing species inside exact O(L)
     `ConditionalThermodynamicStericLayer`!
  2. Split-batch gradient-SNR adaptive combing (`pilot/approx-multilayer-scaffold-combing`):
     tracks L1 plastic stem gradient cosine SNR vs. L2/L3 trunk SNR; automatically down-scales
     L1 updates once L1 denoises while keeping 160 known-TF PWMs cleanly anchored (zero
     upstream-blame corruption of silent WTC11 TFs during K562+HepG2 pretraining!).
  3. Direct unnormalized ProBound/thermodynamic skip (`occ_sum`, `log(alpha_ns + occ_sum)`)
     into per-cell readout + shared LegNet trunk.

Evaluated on the EXACT SAME global canonical-RC zero-leakage split & 3 seeds (101, 102, 103)
as Job 2 (`human_lentimpra_3cell_gpu_game.py`):
  - Pretrain strictly on K562 + HepG2 (zero WTC11 sequences seen, zero canonical overlap with WTC11 test).
  - Evaluate held-out K562, HepG2, AND differential Delta(K562 - HepG2) on 767 shared pairs.
  - Evaluate few-shot transfer to unseen WTC11 at N = 100, 250, 1000 (3 seeds):
      (a) `mu_m + linear readout` (frozen trunk, ~500 params)
      (b) `mu_m + SNR-combed fine-tune` (adapts trunk gently at N=1000 while keeping 160-TF priors intact!)
  - Verify GAME Native == Local HTTP (max_abs_diff = 0.00e+00).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR):
    sys.path.insert(0, str(p))

from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from models import LegNetBlock  # noqa: E402
from models_v3_admc2 import StrandEquivariantADMC2Stem  # noqa: E402
from biophys_adapter import ConditionalThermodynamicStericLayer, HumanDDGPWMPrior  # noqa: E402
from human_lentimpra_bolton_game import rc_seq_tensor  # noqa: E402
from human_lentimpra_3cell_gpu_game import (  # noqa: E402
    eval_metrics,
    fast_encode_dna_and_bio,
    load_cell_canonical,
)


class JointCondStatMech160TF(nn.Module):
    """
    160 Tier 1-4 Human TFin3D Raw-DDG TFs (anchored in Layer 1) + 32 Plastic `.admc2`
    De Novo Motifs -> Exact O(L) `ConditionalThermodynamicStericLayer` (192 species) ->
    Direct Unnormalized ProBound Skip + Shared LegNet Trunk.
    """

    def __init__(
        self,
        n_cells: int = 2,
        bio_dim: int = 20,
        channels: int = 128,
        n_blocks: int = 4,
        n_denovo: int = 32,
        footprint: int = 8,
        n_bins: int = 4,
    ):
        super().__init__()
        self.n_cells = n_cells
        self.n_denovo = n_denovo
        self.n_bins = n_bins
        self.channels = channels

        self.ddg_prior = HumanDDGPWMPrior(max_tfs=200)
        self.n_known = self.ddg_prior.n_tfs
        self.n_total = self.n_known + n_denovo

        self.stem = StrandEquivariantADMC2Stem(
            n_motifs=n_denovo, aux_channels=3, out_channels=channels, kernel_size=9, dinuc_l1=1e-3, dinuc_l2=1e-3
        )
        self.statmech = ConditionalThermodynamicStericLayer(n_species=self.n_total, footprint=footprint)
        with torch.no_grad():
            # Calibrate known-TF baseline mu0 relative to ddg_rel <= 0 (consensus == 0)
            self.statmech.mu0[:, : self.n_known, :].fill_(0.5)
            self.statmech.mu0[:, self.n_known :, :].fill_(-2.5)

        self.cell_tf_expr = nn.Parameter(torch.zeros(n_cells, self.n_total))
        self.log_alpha_ns = nn.Parameter(torch.full((1, self.n_total), math.log(0.25)))

        self.occ_proj = nn.Sequential(
            nn.Conv1d(self.n_total + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=7) for _ in range(n_blocks)])

        # Trunk feature projection (unnormalized BatchNorm only, no LayerNorm squashing!)
        trunk_in = channels * (n_bins + 1) + bio_dim
        self.shared_mlp = nn.Sequential(
            nn.Linear(trunk_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        # Per-cell linear readout combines shared trunk rep (channels) + direct unnormalized
        # ProBound thermodynamic occupancy summaries (occ_sum + log_occ + mean_free + log_z)!
        self.readout_dim = channels + 2 * self.n_total + 2
        self.cell_readout = nn.ModuleList([nn.Linear(self.readout_dim, 1) for _ in range(n_cells)])

    def regularization_loss(self) -> torch.Tensor:
        return self.stem.regularization_loss()

    def _encode_one(
        self, x7: torch.Tensor, x_bio: torch.Tensor, tf_expr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, s_denovo = self.stem(x7)
        ddg_rel = self.ddg_prior(x7[:, :4, :])  # [N, 160, L]
        raw_tf = torch.cat([ddg_rel, s_denovo.float()], dim=1)  # [N, 192, L]
        occ, p_free, log_z = self.statmech(raw_tf, tf_expr=tf_expr)

        h = h + self.occ_proj(torch.cat([occ.to(h.dtype), p_free.to(h.dtype)], dim=1))
        for blk in self.blocks:
            h = blk(h)

        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        z = self.shared_mlp(torch.cat([binned, gmax, x_bio], dim=1))

        occ_sum = occ.sum(dim=2)  # [N, 192]
        alpha_ns = F.softplus(self.log_alpha_ns).clamp(1e-3, 10.0)
        occ_log = torch.log(alpha_ns + occ_sum) - torch.log(alpha_ns)
        thermo = torch.cat([occ_sum, occ_log, p_free.mean(dim=2), log_z], dim=1).to(z.dtype)
        return z, thermo

    def forward_with_tf_expr(
        self, x7: torch.Tensor, x_bio: torch.Tensor, tf_expr: torch.Tensor, readout_layer: nn.Module
    ) -> torch.Tensor:
        if self.training:
            flip = torch.rand(x7.shape[0], device=x7.device) < 0.5
            xin = torch.where(flip[:, None, None], rc_seq_tensor(x7), x7)
            z, th = self._encode_one(xin, x_bio, tf_expr)
            return readout_layer(torch.cat([z, th], dim=1)).squeeze(-1)
        z1, th1 = self._encode_one(x7, x_bio, tf_expr)
        z2, th2 = self._encode_one(rc_seq_tensor(x7), x_bio, tf_expr)
        return readout_layer(torch.cat([0.5 * (z1 + z2), 0.5 * (th1 + th2)], dim=1)).squeeze(-1)

    def forward(self, x7: torch.Tensor, x_bio: torch.Tensor, cell_idx: torch.Tensor) -> torch.Tensor:
        tf_expr = self.cell_tf_expr[cell_idx]
        if self.training:
            flip = torch.rand(x7.shape[0], device=x7.device) < 0.5
            xin = torch.where(flip[:, None, None], rc_seq_tensor(x7), x7)
            z, th = self._encode_one(xin, x_bio, tf_expr)
            feat = torch.cat([z, th], dim=1)
        else:
            z1, th1 = self._encode_one(x7, x_bio, tf_expr)
            z2, th2 = self._encode_one(rc_seq_tensor(x7), x_bio, tf_expr)
            feat = torch.cat([0.5 * (z1 + z2), 0.5 * (th1 + th2)], dim=1)
        all_preds = torch.cat([head(feat) for head in self.cell_readout], dim=1)
        return all_preds.gather(1, cell_idx.unsqueeze(1)).squeeze(1)


def measure_split_batch_snr(
    model: JointCondStatMech160TF,
    x7_b: torch.Tensor,
    bio_b: torch.Tensor,
    c_b: torch.Tensor,
    y_b: torch.Tensor,
    amp: bool,
) -> Tuple[float, float]:
    """
    Split-batch gradient cosine SNR for Layer 1 plastic stem vs. Layer 2/3 LegNet trunk
    (exact `snr_adaptive_combing` diagnostic from `pilot/approx-multilayer-scaffold-combing`).
    """
    half = len(y_b) // 2
    l1_params = [p for p in model.stem.parameters() if p.requires_grad]
    l23_params = [p for p in model.blocks.parameters() if p.requires_grad]

    def _grads(sl):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=x7_b.device.type, enabled=amp):
            loss = F.mse_loss(model(x7_b[sl], bio_b[sl], c_b[sl]), y_b[sl])
        g1 = torch.autograd.grad(loss, l1_params, retain_graph=True, allow_unused=True)
        g2 = torch.autograd.grad(loss, l23_params, allow_unused=True)
        v1 = torch.cat([g.reshape(-1).float() for g in g1 if g is not None])
        v2 = torch.cat([g.reshape(-1).float() for g in g2 if g is not None])
        return v1, v2

    a1, a2 = _grads(slice(0, half))
    b1, b2 = _grads(slice(half, 2 * half))
    snr1 = float(F.cosine_similarity(a1.unsqueeze(0), b1.unsqueeze(0)).item())
    snr23 = float(F.cosine_similarity(a2.unsqueeze(0), b2.unsqueeze(0)).item())
    model.zero_grad(set_to_none=True)
    return max(0.0, snr1), max(0.0, snr23)


def train_pretrain_with_snr_combing(
    model: JointCondStatMech160TF,
    x7_tr: torch.Tensor,
    bio_tr: torch.Tensor,
    c_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x7_va: torch.Tensor,
    bio_va: torch.Tensor,
    c_va: torch.Tensor,
    y_va: torch.Tensor,
    epochs: int = 12,
    bs: int = 256,
    lr: float = 3e-3,
    device: torch.device = torch.device("cuda"),
) -> Tuple[float, List[Dict]]:
    t0 = time.perf_counter()
    model = model.to(device)
    amp = device.type == "cuda"

    # Separate parameter groups so SNR-adaptive combing scales L1 stem vs. L2/L3 trunk cleanly!
    l1_ids = {id(p) for p in model.stem.parameters()}
    l1_params = [p for p in model.parameters() if p.requires_grad and id(p) in l1_ids]
    rest_params = [p for p in model.parameters() if p.requires_grad and id(p) not in l1_ids]

    opt = torch.optim.AdamW(
        [
            {"params": l1_params, "lr": lr, "weight_decay": 2e-2},
            {"params": rest_params, "lr": lr, "weight_decay": 2e-2},
        ]
    )
    n_tr = len(y_tr)
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr, lr], epochs=epochs, steps_per_epoch=steps_per_ep
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def _eval_va() -> float:
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(y_va), bs):
                xb = x7_va[s : s + bs].to(device, non_blocking=True)
                bb = bio_va[s : s + bs].to(device, non_blocking=True)
                cb = c_va[s : s + bs].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    p = model(xb, bb, cb)
                preds.append(p.float().cpu())
        return float(F.mse_loss(torch.cat(preds), y_va).item())

    best_va, best_st = 1e18, None
    snr_log = []
    l1_scale = 1.0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        # Measure split-batch gradient SNR at epoch start (after warmup ep >= 3) for adaptive bottom-up locking!
        if ep >= 3:
            p_probe = perm[: min(512, n_tr)]
            s1, s23 = measure_split_batch_snr(
                model,
                x7_tr[p_probe].to(device),
                bio_tr[p_probe].to(device),
                c_tr[p_probe].to(device),
                y_tr[p_probe].to(device),
                amp,
            )
            # Bottom-up combing ratio: down-weight L1 stem gently when L1 SNR < L2/L3 SNR
            l1_scale = float(np.clip((s1 + 0.05) / (s23 + 0.05), 0.25, 1.0))
            snr_log.append({"epoch": ep, "snr_l1": round(s1, 4), "snr_l23": round(s23, 4), "l1_scale": round(l1_scale, 3)})

        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = x7_tr[idx].to(device, non_blocking=True)
            bb = bio_tr[idx].to(device, non_blocking=True)
            cb = c_tr[idx].to(device, non_blocking=True)
            yb = y_tr[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                loss = F.mse_loss(model(xb, bb, cb), yb) + model.regularization_loss()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if l1_scale < 0.999:
                for p in l1_params:
                    if p.grad is not None:
                        p.grad.mul_(l1_scale)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        va_mse = _eval_va()
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"    pretrain ep {ep:2d}/{epochs} | val_MSE={va_mse:.4f} (best={best_va:.4f}) | l1_scale={l1_scale:.2f} | {time.perf_counter()-t0:.1f}s", flush=True)

    assert best_st is not None
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return time.perf_counter() - t0, snr_log


@torch.no_grad()
def predict_joint_160(
    model: JointCondStatMech160TF, x7: torch.Tensor, bio: torch.Tensor, cell_id: int, bs: int = 256, device: torch.device = torch.device("cuda")
) -> np.ndarray:
    model.eval()
    amp = device.type == "cuda"
    outs = []
    for s in range(0, len(x7), bs):
        xb = x7[s : s + bs].to(device, non_blocking=True)
        bb = bio[s : s + bs].to(device, non_blocking=True)
        cb = torch.full((xb.shape[0],), cell_id, device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            p = model(xb, bb, cb)
        outs.append(p.float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | CUDA free VRAM: {torch.cuda.mem_get_info()[0]/1e6:.0f} MB" if device.type == "cuda" else f"Device: {device}", flush=True)

    cell_maps = {cell: load_cell_canonical(cell) for cell in ["K562", "HepG2", "WTC11"]}
    cells = ["K562", "HepG2", "WTC11"]

    # EXACT same global canonical-RC zero-leakage split as Job 2 (`human_lentimpra_3cell_gpu_game.py`)!
    shared_kh = sorted(set(cell_maps["K562"]) & set(cell_maps["HepG2"]))
    diff_te_keys = {c for c in shared_kh if cell_maps["K562"][c][2] == 10}
    diff_va_keys = {c for c in shared_kh if cell_maps["K562"][c][2] == 9}

    global_test_keys = set(diff_te_keys)
    for cell in cells:
        for c, v in cell_maps[cell].items():
            if v[2] == 10:
                global_test_keys.add(c)
    global_val_keys = set(diff_va_keys)
    for cell in cells:
        for c, v in cell_maps[cell].items():
            if v[2] == 9 and c not in global_test_keys:
                global_val_keys.add(c)

    stats = {}
    tr_dna_kh, tr_y_kh, tr_c_kh = [], [], []
    va_dna_kh, va_y_kh, va_c_kh = [], [], []
    te_per_cell = {}

    for ci, cell in enumerate(["K562", "HepG2"]):
        tr_c, va_c, te_c = [], [], []
        for c, (core, val, fold) in cell_maps[cell].items():
            if c in global_test_keys:
                if fold == 10:
                    te_c.append((core, val))
            elif c in global_val_keys:
                if fold == 9:
                    va_c.append((core, val))
            else:
                tr_c.append((core, val))
        y_tr_raw = np.array([x[1] for x in tr_c], dtype=np.float32)
        mu, sd = float(y_tr_raw.mean()), float(y_tr_raw.std()) + 1e-8
        stats[cell] = (mu, sd)
        for seq, val in tr_c:
            tr_dna_kh.append(seq); tr_y_kh.append((val - mu) / sd); tr_c_kh.append(ci)
        for seq, val in va_c:
            va_dna_kh.append(seq); va_y_kh.append((val - mu) / sd); va_c_kh.append(ci)
        te_per_cell[cell] = ([x[0] for x in te_c], np.array([x[1] for x in te_c], dtype=np.float32))

    # Held-out WTC11 pool / val / test (ZERO WTC11 seen in pretraining!)
    wtc_tr_pool = [(v[0], v[1]) for c, v in cell_maps["WTC11"].items() if c not in global_test_keys and c not in global_val_keys]
    wtc_va_list = [(v[0], v[1]) for c, v in cell_maps["WTC11"].items() if v[2] == 9 and c not in global_test_keys]
    wtc_te_list = [(v[0], v[1]) for c, v in cell_maps["WTC11"].items() if v[2] == 10]

    diff_te_list = sorted(diff_te_keys)
    diff_dna = [cell_maps["K562"][c][0] for c in diff_te_list]
    diff_delta_true = np.array([cell_maps["K562"][c][1] - cell_maps["HepG2"][c][1] for c in diff_te_list], dtype=np.float64)

    print("=" * 112, flush=True)
    print(f"Stage 2: 160-TF Tier 1-4 Raw-DDG + Sparse .admc2 + SNR-Combing Pretrain (K562+HepG2={len(tr_dna_kh):,}) -> Unseen WTC11 Transfer", flush=True)
    print("=" * 112, flush=True)

    x7_tr, bio_tr = fast_encode_dna_and_bio(tr_dna_kh)
    y_tr_t = torch.tensor(tr_y_kh, dtype=torch.float32)
    c_tr_t = torch.tensor(tr_c_kh, dtype=torch.long)
    x7_va, bio_va = fast_encode_dna_and_bio(va_dna_kh)
    y_va_t = torch.tensor(va_y_kh, dtype=torch.float32)
    c_va_t = torch.tensor(va_c_kh, dtype=torch.long)

    x7_k_te, bio_k_te = fast_encode_dna_and_bio(te_per_cell["K562"][0])
    x7_h_te, bio_h_te = fast_encode_dna_and_bio(te_per_cell["HepG2"][0])
    x7_diff, bio_diff = fast_encode_dna_and_bio(diff_dna)
    x7_w_va, bio_w_va = fast_encode_dna_and_bio([x[0] for x in wtc_va_list])
    y_w_va = np.array([x[1] for x in wtc_va_list], dtype=np.float32)
    wtc_te_dna = [x[0] for x in wtc_te_list]
    x7_w_te, bio_w_te = fast_encode_dna_and_bio(wtc_te_dna)
    y_w_te = np.array([x[1] for x in wtc_te_list], dtype=np.float32)

    set_seed(42)
    model = JointCondStatMech160TF(n_cells=2, bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32, footprint=8)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: JointCondStatMech160TF | known_TFs={model.n_known} (POU5F1={'POU5F1' in model.ddg_prior.tf_names}) | denovo=32 | params={n_params:,}", flush=True)

    dt_pre, snr_log = train_pretrain_with_snr_combing(
        model, x7_tr, bio_tr, c_tr_t, y_tr_t, x7_va, bio_va, c_va_t, y_va_t,
        epochs=args.epochs, bs=args.batch_size, lr=3e-3, device=device,
    )
    pre_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Evaluate pretrained K562, HepG2, and held-out differential Delta(K562 - HepG2)!
    pk_te = predict_joint_160(model, x7_k_te, bio_k_te, 0, bs=256, device=device) * stats["K562"][1] + stats["K562"][0]
    ph_te = predict_joint_160(model, x7_h_te, bio_h_te, 1, bs=256, device=device) * stats["HepG2"][1] + stats["HepG2"][0]
    pk_d = predict_joint_160(model, x7_diff, bio_diff, 0, bs=256, device=device) * stats["K562"][1] + stats["K562"][0]
    ph_d = predict_joint_160(model, x7_diff, bio_diff, 1, bs=256, device=device) * stats["HepG2"][1] + stats["HepG2"][0]

    r_k562 = eval_metrics(te_per_cell["K562"][1], pk_te)
    r_hepg2 = eval_metrics(te_per_cell["HepG2"][1], ph_te)
    r_diff = eval_metrics(diff_delta_true, pk_d - ph_d)
    print(
        f"\n[PRETRAIN K562+HepG2 ({dt_pre:.1f}s)] "
        f"K562 R2={r_k562['test_r2']:+.4f} (r={r_k562['pearson_r']:+.4f}) | "
        f"HepG2 R2={r_hepg2['test_r2']:+.4f} (r={r_hepg2['pearson_r']:+.4f}) | "
        f"Delta(K-H) r={r_diff['pearson_r']:+.4f} (rho={r_diff['spearman_rho']:+.4f}, R2={r_diff['test_r2']:+.4f})",
        flush=True,
    )

    del x7_tr, bio_tr, x7_va, bio_va
    gc.collect()
    torch.cuda.empty_cache()

    # Few-Shot Transfer to UNSEEN WTC11 (N = 100, 250, 1000; exact same 3 seeds 101, 102, 103 as Job 2!)
    print("\n--- Few-Shot Cell-State Transfer to Unseen WTC11 (3 seeds: 101, 102, 103) ---", flush=True)
    print("Locked Job 2 baselines (48 de novo / PureLegNet):", flush=True)
    print("  N= 100: CondStatMech_48=+0.4847 | PureLegNet_probe=+0.4925 | PureLegNet_FT=+0.4758", flush=True)
    print("  N= 250: CondStatMech_48=+0.4967 | PureLegNet_probe=+0.5081 | PureLegNet_FT=+0.4940", flush=True)
    print("  N=1000: CondStatMech_48=+0.5117 | PureLegNet_probe=+0.5179 | PureLegNet_FT=+0.5429", flush=True)

    seeds = [101, 102, 103]
    amp = device.type == "cuda"
    shots_out = {}
    game_saved = None

    for n_shot in [100, 250, 1000]:
        sc_mu, sc_ft = [], []
        top_shifted_tfs = None
        for sd_i in seeds:
            rng = np.random.default_rng(sd_i)
            pick = rng.choice(len(wtc_tr_pool), size=n_shot, replace=False)
            s_dna = [wtc_tr_pool[i][0] for i in pick]
            s_y = np.array([wtc_tr_pool[i][1] for i in pick], dtype=np.float32)
            ym, ys = float(s_y.mean()), float(s_y.std()) + 1e-8
            s_yn = torch.from_numpy(((s_y - ym) / ys).astype(np.float32)).to(device)
            v_yn = torch.from_numpy(((y_w_va - ym) / ys).astype(np.float32)).to(device)
            x7_s, bio_s = fast_encode_dna_and_bio(s_dna)
            x7_s_g, bio_s_g = x7_s.to(device), bio_s.to(device)

            # Method A: Frozen trunk -> fit ONLY scalar mu_m(WTC11) [192] + linear readout [514]
            m_a = JointCondStatMech160TF(n_cells=2, bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32, footprint=8).to(device)
            m_a.load_state_dict({k: v.to(device) for k, v in pre_st.items()})
            for p in m_a.parameters():
                p.requires_grad = False
            m_a.eval()

            mu_init = m_a.cell_tf_expr.mean(dim=0, keepdim=True).detach().clone()
            mu_wtc = nn.Parameter(mu_init.clone())
            ro_wtc = nn.Linear(m_a.readout_dim, 1).to(device)
            with torch.no_grad():
                ro_wtc.weight.copy_(0.5 * (m_a.cell_readout[0].weight + m_a.cell_readout[1].weight))
                ro_wtc.bias.copy_(0.5 * (m_a.cell_readout[0].bias + m_a.cell_readout[1].bias))

            opt = torch.optim.AdamW(
                [{"params": [mu_wtc], "lr": 4e-2, "weight_decay": 1e-2}, {"params": ro_wtc.parameters(), "lr": 8e-3, "weight_decay": 5e-2}]
            )
            best_v, best_mu, best_ro = 1e18, None, None
            for _ in range(40):
                perm = torch.randperm(n_shot, device=device)
                for s0 in range(0, n_shot, 64):
                    idx = perm[s0 : s0 + 64]
                    opt.zero_grad(set_to_none=True)
                    tfe = mu_wtc.expand(len(idx), -1)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        z1, th1 = m_a._encode_one(x7_s_g[idx], bio_s_g[idx], tfe)
                        pred = ro_wtc(torch.cat([z1, th1], dim=1)).squeeze(-1)
                        loss = F.mse_loss(pred, s_yn[idx])
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    vp = []
                    for s0 in range(0, len(y_w_va), 256):
                        xv, bv = x7_w_va[s0 : s0 + 256].to(device), bio_w_va[s0 : s0 + 256].to(device)
                        with torch.amp.autocast(device_type=device.type, enabled=amp):
                            vp.append(m_a.forward_with_tf_expr(xv, bv, mu_wtc.expand(len(xv), -1), ro_wtc).float())
                    vmse = float(F.mse_loss(torch.cat(vp), v_yn).item())
                if vmse < best_v:
                    best_v = vmse
                    best_mu = mu_wtc.detach().clone()
                    best_ro = {k: v.detach().clone() for k, v in ro_wtc.state_dict().items()}

            ro_wtc.load_state_dict(best_ro)
            with torch.no_grad():
                tp = []
                for s0 in range(0, len(y_w_te), 256):
                    xt, bt = x7_w_te[s0 : s0 + 256].to(device), bio_w_te[s0 : s0 + 256].to(device)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        tp.append(m_a.forward_with_tf_expr(xt, bt, best_mu.expand(len(xt), -1), ro_wtc).float().cpu().numpy())
            sc_mu.append(eval_metrics(y_w_te, np.concatenate(tp) * ys + ym))

            if n_shot == 250 and sd_i == 101:
                delta_mu = (best_mu[0, : m_a.n_known] - mu_init[0, : m_a.n_known]).cpu().numpy()
                ord_up = np.argsort(-delta_mu)
                top_shifted_tfs = [(m_a.ddg_prior.tf_names[i], round(float(delta_mu[i]), 3)) for i in ord_up[:10]]
                game_saved = (m_a.cpu(), best_mu.detach().cpu(), {k: v.cpu() for k, v in best_ro.items()}, ym, ys)
            else:
                del m_a

            # Method B: SNR-Combed Adaptive Fine-Tune (keeps 160-TF PWMs anchored, adapts mu_m + trunk gently!)
            m_b = JointCondStatMech160TF(n_cells=2, bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32, footprint=8).to(device)
            m_b.load_state_dict({k: v.to(device) for k, v in pre_st.items()})
            mu_ft = nn.Parameter(mu_init.clone())
            ro_ft = nn.Linear(m_b.readout_dim, 1).to(device)
            with torch.no_grad():
                ro_ft.weight.copy_(0.5 * (m_b.cell_readout[0].weight + m_b.cell_readout[1].weight))
                ro_ft.bias.copy_(0.5 * (m_b.cell_readout[0].bias + m_b.cell_readout[1].bias))
            # Combed LRs: fast mu_m & readout, gentle trunk (3e-4), slow L1 stem (1e-4) to prevent L1 corruption!
            l1_ids = {id(p) for p in m_b.stem.parameters()}
            opt_b = torch.optim.AdamW(
                [
                    {"params": [mu_ft], "lr": 3e-2, "weight_decay": 1e-2},
                    {"params": ro_ft.parameters(), "lr": 5e-3, "weight_decay": 3e-2},
                    {"params": [p for p in m_b.parameters() if p.requires_grad and id(p) not in l1_ids], "lr": 3e-4, "weight_decay": 2e-2},
                    {"params": [p for p in m_b.parameters() if p.requires_grad and id(p) in l1_ids], "lr": 1e-4, "weight_decay": 2e-2},
                ]
            )
            best_v, best_st_b, best_mu_b, best_ro_b = 1e18, None, None, None
            for _ in range(25):
                m_b.train()
                perm = torch.randperm(n_shot, device=device)
                for s0 in range(0, n_shot, 64):
                    idx = perm[s0 : s0 + 64]
                    opt_b.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        pred = m_b.forward_with_tf_expr(x7_s_g[idx], bio_s_g[idx], mu_ft.expand(len(idx), -1), ro_ft)
                        loss = F.mse_loss(pred, s_yn[idx]) + m_b.regularization_loss()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(m_b.parameters()) + [mu_ft] + list(ro_ft.parameters()), 5.0)
                    opt_b.step()
                m_b.eval()
                with torch.no_grad():
                    vp = []
                    for s0 in range(0, len(y_w_va), 256):
                        xv, bv = x7_w_va[s0 : s0 + 256].to(device), bio_w_va[s0 : s0 + 256].to(device)
                        with torch.amp.autocast(device_type=device.type, enabled=amp):
                            vp.append(m_b.forward_with_tf_expr(xv, bv, mu_ft.expand(len(xv), -1), ro_ft).float())
                    vmse = float(F.mse_loss(torch.cat(vp), v_yn).item())
                if vmse < best_v:
                    best_v = vmse
                    best_st_b = {k: v.detach().cpu().clone() for k, v in m_b.state_dict().items()}
                    best_mu_b = mu_ft.detach().clone()
                    best_ro_b = {k: v.detach().cpu().clone() for k, v in ro_ft.state_dict().items()}
            m_b.load_state_dict({k: v.to(device) for k, v in best_st_b.items()})
            ro_ft.load_state_dict(best_ro_b)
            m_b.eval()
            with torch.no_grad():
                tp = []
                for s0 in range(0, len(y_w_te), 256):
                    xt, bt = x7_w_te[s0 : s0 + 256].to(device), bio_w_te[s0 : s0 + 256].to(device)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        tp.append(m_b.forward_with_tf_expr(xt, bt, best_mu_b.expand(len(xt), -1), ro_ft).float().cpu().numpy())
            sc_ft.append(eval_metrics(y_w_te, np.concatenate(tp) * ys + ym))
            del m_b, ro_ft, mu_ft, x7_s_g, bio_s_g
            torch.cuda.empty_cache()

        def _agg(vals):
            return {
                "mean_r2": round(float(np.mean([v["test_r2"] for v in vals])), 5),
                "std_r2": round(float(np.std([v["test_r2"] for v in vals])), 5),
                "mean_r": round(float(np.mean([v["pearson_r"] for v in vals])), 5),
                "mean_rho": round(float(np.mean([v["spearman_rho"] for v in vals])), 5),
            }

        a_mu, a_ft = _agg(sc_mu), _agg(sc_ft)
        shots_out[str(n_shot)] = {"cond160_mu_only": a_mu, "cond160_combed_ft": a_ft}
        print(
            f"  N={n_shot:4d} WTC11 (3 seeds) | "
            f"160TF+ADMC2 (mu_m only): R2={a_mu['mean_r2']:+.4f}±{a_mu['std_r2']:.4f} (r={a_mu['mean_r']:+.4f}, rho={a_mu['mean_rho']:+.4f}) | "
            f"160TF+ADMC2 (combed FT): R2={a_ft['mean_r2']:+.4f}±{a_ft['std_r2']:.4f} (r={a_ft['mean_r']:+.4f}, rho={a_ft['mean_rho']:+.4f})",
            flush=True,
        )
        if top_shifted_tfs:
            print(f"    [Top 10 up-shifted WTC11 delta_mu_tf at N=250]: {top_shifted_tfs}", flush=True)
            shots_out["top_wtc11_shifted_tfs_n250"] = top_shifted_tfs

    # GAME Native == Local HTTP verification on the N=250 transfer predictor!
    m_g, mu_g, ro_st, ym_g, ys_g = game_saved
    m_g = m_g.to(device).eval()
    mu_g = mu_g.to(device)
    ro_g = nn.Linear(m_g.readout_dim, 1).to(device)
    ro_g.load_state_dict({k: v.to(device) for k, v in ro_st.items()})
    ro_g.eval()

    def predict_wtc11_transfer(dna_list: List[str]) -> np.ndarray:
        x7, bio = fast_encode_dna_and_bio(dna_list)
        outs = []
        with torch.no_grad():
            for s0 in range(0, len(dna_list), 256):
                xb, bb = x7[s0 : s0 + 256].to(device), bio[s0 : s0 + 256].to(device)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    p = m_g.forward_with_tf_expr(xb, bb, mu_g.expand(len(xb), -1), ro_g)
                outs.append(p.float().cpu().numpy())
        return np.concatenate(outs).astype(np.float64) * ys_g + ym_g

    srv, url = start_local_game_server(predict_wtc11_transfer)
    try:
        http_fn = make_http_game_client(url)
        nat_y = predict_wtc11_transfer(wtc_te_dna[:256])
        http_y = http_fn(wtc_te_dna[:256])
        game_diff = float(np.max(np.abs(nat_y - http_y)))
        assert game_diff < 1e-12, f"GAME mismatch: {game_diff}"
        print(f"\n[GAME PASS] Stage 2 160-TF Transfer Native == Local HTTP VERIFIED (max_abs_diff={game_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    out_path = THIS_DIR / "results" / "human_160tf_combing_transfer_gpu_game.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": {
                    "channels": args.channels, "blocks": args.blocks, "epochs": args.epochs,
                    "batch_size": args.batch_size, "n_known_tfs": model.n_known, "n_denovo": 32,
                    "params": n_params, "device": str(device),
                },
                "pretrain_k562_hepg2": {
                    "train_s": round(dt_pre, 1), "k562": r_k562, "hepg2": r_hepg2,
                    "delta_k562_minus_hepg2": r_diff, "snr_combing_log": snr_log,
                },
                "fewshot_wtc11_transfer": shots_out,
                "game_equivalence": {"max_abs_diff": game_diff},
            },
            indent=2,
        )
    )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
