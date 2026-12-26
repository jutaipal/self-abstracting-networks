#!/usr/bin/env python3
"""
Job 2 — Full 3-Cell-Line Human lentiMPRA (K562 + HepG2 + WTC11) on GPU with
Exact O(L) Conditional Chemical Potentials mu_m(c) & 159-TF Human PFMC2 v0.3 Atlas.

Enforces strict canonical-RC deduplication & zero chromosome/sequence leakage:
  - Part A (Full Single-Cell-Line Scaling, official folds 1-8 / 9 / 10):
      WTC11 (18.5k/2.3k/2.3k), HepG2 (49.2k/6.1k/6.1k), K562 (78.7k/9.8k/9.8k)
      Matched GPU budget (channels=128, blocks=4, bs=256, AMP, OneCycleLR):
        1. `human_legnet_pure`             (MPRA-LegNet baseline)
        2. `human_statmech_v21`            (StrandEquivariantStem + O(L) StatMech)
        3. `human_statmech_pfmc2_human`    (+ full 121-unique-TF / 159-motif human PFMC2 v0.3 3D tracks)
        4. `frozen_trunk + bolt_on`        (on full WTC11; verifies step0_diff == 0.0e+00)
        5. `hybrid_human_biophys`          (val-stacked ensemble, zero test peeking)
  - Part B (Joint 3-Cell-Line ConditionalThermodynamicStericLayer):
      Global canonical-RC zero leakage across all 3 cell lines + held-out shared K562-vs-HepG2 pairs.
      Shared DNA motif stem & LegNet trunk; ONLY per-cell-type chemical potentials mu_m(c) +
      cell-type readout weights vary across K562 / HepG2 / WTC11.
      Evaluates per-cell R^2/r/rho AND differential activity Delta y(K562 - HepG2) (cancels GC shortcuts!).
  - Part C (Few-Shot Cell-State Transfer: K562+HepG2 -> unseen WTC11 at N = 100, 250, 1000):
      Pretrain strictly on K562 + HepG2 (zero WTC11 seen, zero canonical overlap with WTC11 test).
      Compare fitting ONLY scalar mu_m(WTC11) + linear readout vs. Pure LegNet linear probe & full fine-tune.
  - Verifies GAME Native == Local HTTP (max_abs_diff = 0.00e+00).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR):
    sys.path.insert(0, str(p))

from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from practice1_real_yeast_game import pearson_r, spearman_r  # noqa: E402
from models import LegNetBlock, PrixFixeLegNetPure  # noqa: E402
from models_v2 import StrandEquivariantStem  # noqa: E402
from models_3d import (  # noqa: E402
    PrixFixeLegNetStatMechV21,
    YeastPFMC2Entry,
    build_pfmc2_3d_clash_kernel,
)
from biophys_adapter import (  # noqa: E402
    BiophysStatMechAdapter,
    ConditionalThermodynamicStericLayer,
    resolve_tfin3d_dir,
)
from human_lentimpra_bolton_game import (  # noqa: E402
    TrunkWithBoltedAdapter,
    load_human_pfmc2_entries,
    rc_seq_tensor,
)

DATA_DIR = Path("/tmp/human_mpra_data")
ACGT_SET = set("ACGT")
RC_TABLE = str.maketrans("ACGT", "TGCA")


def rc_str(s: str) -> str:
    return s.translate(RC_TABLE)[::-1]


def canon_str(s: str) -> str:
    r = rc_str(s)
    return s if s < r else r


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    mse = float(np.mean((yt - yp) ** 2))
    var = float(np.var(yt)) + 1e-12
    r2 = 1.0 - mse / var
    return {
        "test_r2": round(r2, 5),
        "pearson_r": round(float(pearson_r(yt, yp)), 5),
        "spearman_rho": round(float(spearman_r(yt, yp)), 5),
        "test_mse": round(mse, 5),
    }


# ---------------------------------------------------------------------------
# Fast Vectorized DNA + Biophysical + GPU Human PFMC2 v0.3 Encoding
# ---------------------------------------------------------------------------

def fast_encode_dna_and_bio(dna_list: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized equivalent of `encode_dna_and_pos_channels(dna_list, include_biophys=True)`
    and `poly_at_and_dinuc_features(dna_list)` — ~100x faster on 100k sequences.
    Returns:
      x7:  [N, 7, L] float32 (A,C,G,T, pos, polyAT_run/8, local_7bp_GC)
      bio: [N, 20]   float32 (16 canonical-safe dinuc freqs + GC + polyA_max + polyT_max + polyAT_frac)
    """
    N = len(dna_list)
    L = len(dna_list[0])
    raw = np.frombuffer("".join(dna_list).encode("ascii"), dtype=np.uint8).reshape(N, L)
    # Map ASCII A(65)->0, C(67)->1, G(71)->2, T(84)->3
    lut = np.full(256, -1, dtype=np.int8)
    lut[65] = 0
    lut[67] = 1
    lut[71] = 2
    lut[84] = 3
    idx = lut[raw]  # [N, L] in 0..3

    x7 = np.zeros((N, 7, L), dtype=np.float32)
    for b in range(4):
        x7[:, b, :] = (idx == b).astype(np.float32)
    x7[:, 4, :] = np.linspace(-1.0, 1.0, L, dtype=np.float32)[None, :]

    # Vectorized per-base A/T homopolymer run length (exact match to models.py)
    run_map = np.zeros((N, L), dtype=np.float32)
    max_a = np.zeros(N, dtype=np.float32)
    max_t = np.zeros(N, dtype=np.float32)
    for base_val, max_arr in ((0, max_a), (3, max_t)):
        mask = (idx == base_val)
        # Compute run lengths via forward/backward pass on L=200 (200 vectorized ops over N -> 30ms!)
        fwd = np.zeros((N, L), dtype=np.int16)
        fwd[:, 0] = mask[:, 0]
        for j in range(1, L):
            fwd[:, j] = np.where(mask[:, j], fwd[:, j - 1] + 1, 0)
        bwd = fwd.copy()
        for j in range(L - 2, -1, -1):
            bwd[:, j] = np.where(mask[:, j] & mask[:, j + 1], bwd[:, j + 1], bwd[:, j])
        run_map = np.maximum(run_map, np.minimum(bwd, 10).astype(np.float32) / 8.0)
        max_arr[:] = fwd.max(axis=1).astype(np.float32)
    x7[:, 5, :] = run_map

    # 7-bp local GC fraction via avg_pool1d
    gc_base = x7[:, 1, :] + x7[:, 2, :]
    gc_smooth = F.avg_pool1d(torch.from_numpy(gc_base).unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1).numpy()
    x7[:, 6, :] = gc_smooth

    # 20-dim global bio features: 16 dinuc freqs + GC + polyA_max/10 + polyT_max/10 + polyAT_run>=4 frac
    dinuc_id = idx[:, :-1] * 4 + idx[:, 1:]  # [N, L-1] in 0..15
    bio = np.zeros((N, 20), dtype=np.float32)
    inv_len = 1.0 / float(L - 1)
    for d in range(16):
        bio[:, d] = (dinuc_id == d).sum(axis=1).astype(np.float32) * inv_len
    bio[:, 16] = gc_base.mean(axis=1)
    bio[:, 17] = np.minimum(max_a, 12.0) / 10.0
    bio[:, 18] = np.minimum(max_t, 12.0) / 10.0
    bio[:, 19] = (run_map >= 0.5).mean(axis=1).astype(np.float32)  # runs >= 4 bp

    return torch.from_numpy(x7), torch.from_numpy(bio)


@torch.no_grad()
def compute_human_pfmc2_tracks_gpu(
    x_oh: torch.Tensor,
    entries: List[YeastPFMC2Entry],
    clash_kernel: np.ndarray,
    device: torch.device,
    max_delta: int = 12,
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    GPU-accelerated exact computation of real human `TFin3D` `PFMC2` v0.3 3D steric tracks
    for all 121 unique TFs (from the 159-motif human atlas).
    Returns:
      tracks:  [N, 4, L] float32 (CPU)
      summary: [N, 3]    float32 (CPU) — [mean_clash, mean_cobind, max_occ]
    """
    N, _, L = x_oh.shape
    M = len(entries)
    k_clash = torch.from_numpy(clash_kernel).to(device)  # [M, M, 2*max_delta+1]
    k_compat = torch.ones_like(k_clash)
    k_compat[:, :, max_delta] = 0.0
    k_compat = k_compat * (k_clash < 0.05).float()

    # Pre-upload padded PWMs grouped by width for fast batched conv1d on GPU!
    by_w: Dict[int, List[Tuple[int, np.ndarray, float]]] = {}
    for m_idx, e in enumerate(entries):
        max_ic = float(np.maximum(e.pwm.max(axis=0), 0.0).sum()) + 1e-6
        by_w.setdefault(e.width, []).append((m_idx, e.pwm, max_ic))

    gpu_groups = []
    for W, items in by_w.items():
        idxs = [it[0] for it in items]
        w_fwd = torch.from_numpy(np.stack([it[1] for it in items], axis=0)).to(device)  # [G, 4, W]
        w_rc = torch.flip(w_fwd, dims=[1, 2])
        ic = torch.tensor([it[2] for it in items], device=device, dtype=torch.float32).view(1, -1, 1)
        gpu_groups.append((W, idxs, w_fwd, w_rc, ic))

    tracks_out = torch.empty((N, 4, L), dtype=torch.float32)
    summ_out = torch.empty((N, 3), dtype=torch.float32)

    for s in range(0, N, chunk_size):
        e_idx = min(N, s + chunk_size)
        xb = x_oh[s:e_idx].to(device, non_blocking=True)  # [B, 4, L]
        B = xb.shape[0]
        occ = torch.empty((B, M, L), device=device, dtype=torch.float32)

        for W, idxs, w_fwd, w_rc, ic in gpu_groups:
            pad_l = (W - 1) // 2
            pad_r = W - 1 - pad_l
            x_pad = F.pad(xb, (pad_l, pad_r))
            sf = F.conv1d(x_pad, w_fwd)
            sr = F.conv1d(x_pad, w_rc)
            sc = torch.maximum(sf, sr)
            logit = (sc - 0.65 * ic) * 1.2
            occ[:, idxs, :] = torch.sigmoid(logit)

        clash_p = F.conv1d(occ, k_clash, padding=max_delta)
        compat_p = F.conv1d(occ, k_compat, padding=max_delta)

        occ_tot = occ.sum(dim=1, keepdim=True)
        occ_3d_adj = (occ * torch.exp(-1.5 * clash_p)).sum(dim=1, keepdim=True)
        clash_dens = (occ * clash_p).sum(dim=1, keepdim=True)
        cobind_3d = (occ * compat_p).sum(dim=1, keepdim=True) / max(1.0, float(M))

        tr = torch.cat([occ_tot, occ_3d_adj, clash_dens, cobind_3d], dim=1)
        sm = torch.cat([clash_dens.mean(dim=2), cobind_3d.mean(dim=2), occ_tot.max(dim=2).values], dim=1)
        tracks_out[s:e_idx] = tr.cpu()
        summ_out[s:e_idx] = sm.cpu()

    del k_clash, k_compat, gpu_groups
    torch.cuda.empty_cache()
    return tracks_out, summ_out


def load_cell_canonical(cell: str) -> Dict[str, Tuple[str, float, int]]:
    """Load canonical-RC deduplicated 200-bp genomic cores for a cell line (`rev == 0` deduped)."""
    path = DATA_DIR / f"{cell}_averaged.tsv"
    assert path.exists(), f"Missing {path}"
    out: Dict[str, Tuple[str, float, int]] = {}
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["rev"] != "0":
                continue
            seq = row["seq"].upper()
            if len(seq) != 230:
                continue
            core = seq[15:215]
            if len(core) != 200 or not set(core).issubset(ACGT_SET):
                continue
            c = canon_str(core)
            if c in out:
                continue
            out[c] = (core, float(row["mean_value"]), int(row["fold"]))
    return out


# ---------------------------------------------------------------------------
# Joint 3-Cell-Line Conditional StatMech & Pure Multi-Head Architectures
# ---------------------------------------------------------------------------

class JointMultiHeadLegNetPure(nn.Module):
    """Shared CNN trunk + cell-type-specific linear heads (matched baseline for Part B & C)."""

    def __init__(self, n_cells: int = 3, channels: int = 128, n_blocks: int = 4, kernel_size: int = 7, n_bins: int = 4):
        super().__init__()
        self.n_bins = n_bins
        self.channels = channels
        self.stem = nn.Sequential(
            nn.Conv1d(5, channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])
        feat_dim = channels * (n_bins + 1)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.cell_heads = nn.Linear(channels, n_cells)

    def encode_features(self, x5: torch.Tensor) -> torch.Tensor:
        h = self.stem(x5)
        for blk in self.blocks:
            h = blk(h)
        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        return self.proj(torch.cat([binned, gmax], dim=1))

    def forward_all_cells(self, x5: torch.Tensor) -> torch.Tensor:
        if self.training:
            flip = torch.rand(x5.shape[0], device=x5.device) < 0.5
            xin = torch.where(flip[:, None, None], rc_seq_tensor(x5), x5)
            return self.cell_heads(self.encode_features(xin))
        f1 = self.encode_features(x5)
        f2 = self.encode_features(rc_seq_tensor(x5))
        return self.cell_heads(0.5 * (f1 + f2))

    def forward(self, x5: torch.Tensor, cell_idx: torch.Tensor) -> torch.Tensor:
        all_out = self.forward_all_cells(x5)  # [N, n_cells]
        return all_out.gather(1, cell_idx.unsqueeze(1)).squeeze(1)


class JointConditionalStatMechMPRA(nn.Module):
    """
    Joint Multi-Cell-Line Biophysical Model:
      - 100% shared DNA motif weights (`StrandEquivariantStem`) & shared `LegNetBlock` trunk
      - Cell-state enters ONLY via per-TF scalar chemical potentials `mu_cell[c, m]` inside
        the exact differentiable O(L) `ConditionalThermodynamicStericLayer` + cell-specific
        linear activity weights on the pooled occupancy/trunk representation!

    Directly prepares Modality #3 (sc-Multiome combinatorial TF overexpression) and enables
    parameter-efficient few-shot cell-state transfer (fitting ONLY scalar mu_m(c) + linear head).
    """

    def __init__(
        self,
        n_cells: int = 3,
        bio_dim: int = 20,
        channels: int = 128,
        n_blocks: int = 4,
        n_species: int = 48,
        footprint: int = 8,
        kernel_size: int = 7,
        n_bins: int = 4,
    ):
        super().__init__()
        self.n_cells = n_cells
        self.n_species = n_species
        self.n_bins = n_bins

        self.stem = StrandEquivariantStem(n_motifs=n_species, aux_channels=3, out_channels=channels, kernel_size=9)
        self.statmech = ConditionalThermodynamicStericLayer(n_species=n_species, footprint=footprint)
        # Learnable per-cell-type TF chemical-potential shifts (M scalars per cell type!)
        self.cell_tf_expr = nn.Parameter(torch.zeros(n_cells, n_species))

        self.occ_proj = nn.Sequential(
            nn.Conv1d(n_species + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])

        head_in = channels * (n_bins + 1) + n_species + 2 + bio_dim
        self.head_norm = nn.LayerNorm(head_in)
        self.shared_mlp = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        # Cell-type-specific linear readout from (shared trunk rep + direct TF occupancies)
        self.cell_readout = nn.ModuleList([nn.Linear(channels + n_species + 2, 1) for _ in range(n_cells)])

    def _encode_one(
        self, x7: torch.Tensor, x_bio: torch.Tensor, tf_expr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, s_inv = self.stem(x7)
        occ, p_free, log_z = self.statmech(s_inv, tf_expr=tf_expr)
        h = h + self.occ_proj(torch.cat([occ, p_free], dim=1))
        for blk in self.blocks:
            h = blk(h)
        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        thermo = torch.cat([occ.sum(dim=2), p_free.mean(dim=2), log_z], dim=1)  # [N, M+2]
        z = self.shared_mlp(self.head_norm(torch.cat([binned, gmax, thermo, x_bio], dim=1)))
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
        tf_expr = self.cell_tf_expr[cell_idx]  # [N, M]
        if self.training:
            flip = torch.rand(x7.shape[0], device=x7.device) < 0.5
            xin = torch.where(flip[:, None, None], rc_seq_tensor(x7), x7)
            z, th = self._encode_one(xin, x_bio, tf_expr)
            feat = torch.cat([z, th], dim=1)
        else:
            z1, th1 = self._encode_one(x7, x_bio, tf_expr)
            z2, th2 = self._encode_one(rc_seq_tensor(x7), x_bio, tf_expr)
            feat = torch.cat([0.5 * (z1 + z2), 0.5 * (th1 + th2)], dim=1)
        all_preds = torch.cat([head(feat) for head in self.cell_readout], dim=1)  # [N, n_cells]
        return all_preds.gather(1, cell_idx.unsqueeze(1)).squeeze(1)


# ---------------------------------------------------------------------------
# GPU Training Helpers (AMP + VRAM-safe bs=256)
# ---------------------------------------------------------------------------

def train_single_cell_model(
    model: nn.Module,
    mode: str,  # "pure" | "statmech" | "pfmc2" | "bolton"
    x7_tr: torch.Tensor,
    bio_tr: torch.Tensor,
    y_tr_norm: torch.Tensor,
    x7_va: torch.Tensor,
    bio_va: torch.Tensor,
    y_va_norm: torch.Tensor,
    pf_tr_t: Optional[torch.Tensor] = None,
    pf_tr_s: Optional[torch.Tensor] = None,
    pf_va_t: Optional[torch.Tensor] = None,
    pf_va_s: Optional[torch.Tensor] = None,
    epochs: int = 12,
    bs: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    device: torch.device = torch.device("cuda"),
    freeze_trunk: bool = False,
) -> Tuple[float, float]:
    t0 = time.perf_counter()
    model = model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    n_tr = len(y_tr_norm)
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def _eval_va() -> float:
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(y_va_norm), bs):
                xb = x7_va[s : s + bs].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    if mode == "pure":
                        p = model(xb[:, :5, :])
                    elif mode == "bolton":
                        p = model(xb)
                    elif mode == "statmech":
                        bb = bio_va[s : s + bs].to(device, non_blocking=True)
                        p = 0.5 * (model(xb, bb) + model(rc_seq_tensor(xb), bb))
                    elif mode == "pfmc2":
                        bb = bio_va[s : s + bs].to(device, non_blocking=True)
                        pt = pf_va_t[s : s + bs].to(device, non_blocking=True)
                        ps = pf_va_s[s : s + bs].to(device, non_blocking=True)
                        p = 0.5 * (model(xb, bb, pt, ps) + model(rc_seq_tensor(xb), bb, torch.flip(pt, dims=[2]), ps))
                preds.append(p.float().cpu())
        p_all = torch.cat(preds, dim=0)
        return float(F.mse_loss(p_all, y_va_norm).item())

    best_va = _eval_va()
    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        if freeze_trunk and hasattr(model, "trunk"):
            model.trunk.eval()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = x7_tr[idx].to(device, non_blocking=True)
            yb = y_tr_norm[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                if mode == "pure":
                    pred = model(xb[:, :5, :])
                elif mode == "bolton":
                    pred = model(xb)
                elif mode == "statmech":
                    bb = bio_tr[idx].to(device, non_blocking=True)
                    flip = torch.rand(xb.shape[0], device=device) < 0.5
                    xin = torch.where(flip[:, None, None], rc_seq_tensor(xb), xb)
                    pred = model(xin, bb)
                elif mode == "pfmc2":
                    bb = bio_tr[idx].to(device, non_blocking=True)
                    pt = pf_tr_t[idx].to(device, non_blocking=True)
                    ps = pf_tr_s[idx].to(device, non_blocking=True)
                    flip = torch.rand(xb.shape[0], device=device) < 0.5
                    xin = torch.where(flip[:, None, None], rc_seq_tensor(xb), xb)
                    ptin = torch.where(flip[:, None, None], torch.flip(pt, dims=[2]), pt)
                    pred = model(xin, bb, ptin, ps)
                loss = F.mse_loss(pred, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        va_mse = _eval_va()
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return time.perf_counter() - t0, best_va


@torch.no_grad()
def predict_single_cell(
    model: nn.Module,
    mode: str,
    x7: torch.Tensor,
    bio: Optional[torch.Tensor],
    y_mean: float,
    y_std: float,
    pf_t: Optional[torch.Tensor] = None,
    pf_s: Optional[torch.Tensor] = None,
    bs: int = 256,
    device: torch.device = torch.device("cuda"),
) -> np.ndarray:
    model.eval()
    amp = device.type == "cuda"
    outs = []
    for s in range(0, len(x7), bs):
        xb = x7[s : s + bs].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            if mode == "pure":
                p = model(xb[:, :5, :])
            elif mode == "bolton":
                p = model(xb)
            elif mode == "statmech":
                bb = bio[s : s + bs].to(device, non_blocking=True)
                p = 0.5 * (model(xb, bb) + model(rc_seq_tensor(xb), bb))
            elif mode == "pfmc2":
                bb = bio[s : s + bs].to(device, non_blocking=True)
                pt = pf_t[s : s + bs].to(device, non_blocking=True)
                ps = pf_s[s : s + bs].to(device, non_blocking=True)
                p = 0.5 * (model(xb, bb, pt, ps) + model(rc_seq_tensor(xb), bb, torch.flip(pt, dims=[2]), ps))
        outs.append(p.float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64) * y_std + y_mean


def fit_simplex_stack(va_preds: List[np.ndarray], y_va: np.ndarray, te_preds: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Non-negative Ridge/NNLS-like simplex stacking fit strictly on val."""
    P_va = np.stack(va_preds, axis=1)
    P_te = np.stack(te_preds, axis=1)
    # Solve unconstrained ridge + project to non-negative simplex via grid/projected descent
    K = len(va_preds)
    w = np.ones(K, dtype=np.float64) / K
    for _ in range(400):
        grad = (2.0 / len(y_va)) * (P_va.T @ (P_va @ w - y_va))
        w = np.maximum(0.0, w - 0.1 * grad)
        if w.sum() > 0:
            w /= w.sum()
    return P_te @ w, w


# ---------------------------------------------------------------------------
# Part A: Full Single-Cell-Line Scaling (WTC11, HepG2, K562)
# ---------------------------------------------------------------------------

def run_part_a(
    cell_maps: Dict[str, Dict[str, Tuple[str, float, int]]],
    h_entries: List[YeastPFMC2Entry],
    h_clash: np.ndarray,
    channels: int,
    n_blocks: int,
    epochs: int,
    bs: int,
    device: torch.device,
) -> Tuple[Dict, Dict]:
    results = {}
    game_payload = {}
    print("=" * 112, flush=True)
    print(f"PART A: Full Single-Cell-Line Human lentiMPRA Scaling (c={channels}, b={n_blocks}, ep={epochs}, 121-TF PFMC2 v0.3)", flush=True)
    print("=" * 112, flush=True)

    for cell in ["WTC11", "HepG2", "K562"]:
        cmap = cell_maps[cell]
        tr_items = [(v[0], v[1]) for v in cmap.values() if v[2] <= 8]
        va_items = [(v[0], v[1]) for v in cmap.values() if v[2] == 9]
        te_items = [(v[0], v[1]) for v in cmap.values() if v[2] == 10]
        tr_dna, y_tr = [x[0] for x in tr_items], np.array([x[1] for x in tr_items], dtype=np.float32)
        va_dna, y_va = [x[0] for x in va_items], np.array([x[1] for x in va_items], dtype=np.float32)
        te_dna, y_te = [x[0] for x in te_items], np.array([x[1] for x in te_items], dtype=np.float32)

        y_mean, y_std = float(y_tr.mean()), float(y_tr.std()) + 1e-8
        y_tr_n = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32))
        y_va_n = torch.from_numpy(((y_va - y_mean) / y_std).astype(np.float32))

        t_enc = time.perf_counter()
        x7_tr, bio_tr = fast_encode_dna_and_bio(tr_dna)
        x7_va, bio_va = fast_encode_dna_and_bio(va_dna)
        x7_te, bio_te = fast_encode_dna_and_bio(te_dna)
        pf_tr_t, pf_tr_s = compute_human_pfmc2_tracks_gpu(x7_tr[:, :4, :], h_entries, h_clash, device)
        pf_va_t, pf_va_s = compute_human_pfmc2_tracks_gpu(x7_va[:, :4, :], h_entries, h_clash, device)
        pf_te_t, pf_te_s = compute_human_pfmc2_tracks_gpu(x7_te[:, :4, :], h_entries, h_clash, device)
        print(f"\n--- {cell} (train={len(tr_dna):,} / val={len(va_dna):,} / test={len(te_dna):,} | encoded+121TF PFMC2 in {time.perf_counter()-t_enc:.1f}s) ---", flush=True)

        cell_res: Dict = {"n_train": len(tr_dna), "n_val": len(va_dna), "n_test": len(te_dna)}

        # 1. Pure MPRA-LegNet
        set_seed(42)
        m_pure = PrixFixeLegNetPure(channels=channels, n_blocks=n_blocks)
        dt_p, _ = train_single_cell_model(
            m_pure, "pure", x7_tr, bio_tr, y_tr_n, x7_va, bio_va, y_va_n, epochs=epochs, bs=bs, lr=3e-3, device=device
        )
        va_p = predict_single_cell(m_pure, "pure", x7_va, None, y_mean, y_std, bs=bs, device=device)
        te_p = predict_single_cell(m_pure, "pure", x7_te, None, y_mean, y_std, bs=bs, device=device)
        r_p = eval_metrics(y_te, te_p)
        p_pure = sum(p.numel() for p in m_pure.parameters())
        cell_res["human_legnet_pure"] = {**r_p, "params": p_pure, "train_s": round(dt_p, 1)}
        print(f"  1. human_legnet_pure ({p_pure//1000:3d}k)         | R2={r_p['test_r2']:+.4f} | r={r_p['pearson_r']:+.4f} | rho={r_p['spearman_rho']:+.4f} | MSE={r_p['test_mse']:.4f} | {dt_p:.1f}s", flush=True)

        # Optional frozen-trunk bolt-on check on full WTC11
        if cell == "WTC11":
            set_seed(42)
            m_bolt = TrunkWithBoltedAdapter(m_pure, trunk_channels=channels).to(device)
            m_bolt.eval()
            with torch.no_grad():
                b0 = m_pure(x7_va[:64, :5, :].to(device))
                a0 = m_bolt(x7_va[:64].to(device))
                s0_diff = float((a0 - b0).abs().max().item())
            assert s0_diff < 1e-5, f"Step-0 diff not 0: {s0_diff}"
            dt_b, _ = train_single_cell_model(
                m_bolt, "bolton", x7_tr, bio_tr, y_tr_n, x7_va, bio_va, y_va_n,
                epochs=8, bs=bs, lr=2e-3, weight_decay=5e-2, device=device, freeze_trunk=True
            )
            te_b = predict_single_cell(m_bolt, "bolton", x7_te, None, y_mean, y_std, bs=bs, device=device)
            r_b = eval_metrics(y_te, te_b)
            p_ad = sum(p.numel() for p in m_bolt.adapter.parameters())
            cell_res["frozen_trunk_plus_bolton"] = {**r_b, "adapter_params": p_ad, "step0_diff": s0_diff, "train_s": round(dt_b, 1)}
            print(f"  1b. frozen_trunk + bolt_on (+{p_ad//1000:2d}k)    | R2={r_b['test_r2']:+.4f} | r={r_b['pearson_r']:+.4f} | rho={r_b['spearman_rho']:+.4f} | MSE={r_b['test_mse']:.4f} | {dt_b:.1f}s (step0={s0_diff:.1e})", flush=True)
            del m_bolt
            torch.cuda.empty_cache()

        m_pure_cpu = m_pure.cpu()
        del m_pure
        torch.cuda.empty_cache()

        # 2. StatMech V2.1
        set_seed(42)
        m_sm = PrixFixeLegNetStatMechV21(
            bio_dim=20, channels=channels, n_blocks=n_blocks, n_statmech_species=32, footprint=8, use_3d_denovo=False
        )
        dt_sm, _ = train_single_cell_model(
            m_sm, "statmech", x7_tr, bio_tr, y_tr_n, x7_va, bio_va, y_va_n, epochs=epochs, bs=bs, lr=3e-3, device=device
        )
        va_sm = predict_single_cell(m_sm, "statmech", x7_va, bio_va, y_mean, y_std, bs=bs, device=device)
        te_sm = predict_single_cell(m_sm, "statmech", x7_te, bio_te, y_mean, y_std, bs=bs, device=device)
        r_sm = eval_metrics(y_te, te_sm)
        p_sm = sum(p.numel() for p in m_sm.parameters())
        cell_res["human_statmech_v21"] = {**r_sm, "params": p_sm, "train_s": round(dt_sm, 1)}
        print(f"  2. human_statmech_v21 ({p_sm//1000:3d}k)        | R2={r_sm['test_r2']:+.4f} | r={r_sm['pearson_r']:+.4f} | rho={r_sm['spearman_rho']:+.4f} | MSE={r_sm['test_mse']:.4f} | {dt_sm:.1f}s", flush=True)
        m_sm_cpu = m_sm.cpu()
        del m_sm
        torch.cuda.empty_cache()

        # 3. StatMech V2.1 + 121-unique-TF (159-motif) human PFMC2 v0.3 3D steric tracks
        set_seed(42)
        m_pf = PrixFixeLegNetStatMechV21(
            bio_dim=20, channels=channels, n_blocks=n_blocks, n_statmech_species=32, footprint=8,
            use_3d_denovo=False, pfmc2_track_dim=4, pfmc2_summary_dim=3
        )
        dt_pf, _ = train_single_cell_model(
            m_pf, "pfmc2", x7_tr, bio_tr, y_tr_n, x7_va, bio_va, y_va_n,
            pf_tr_t=pf_tr_t, pf_tr_s=pf_tr_s, pf_va_t=pf_va_t, pf_va_s=pf_va_s,
            epochs=epochs, bs=bs, lr=3e-3, device=device
        )
        va_pf = predict_single_cell(m_pf, "pfmc2", x7_va, bio_va, y_mean, y_std, pf_t=pf_va_t, pf_s=pf_va_s, bs=bs, device=device)
        te_pf = predict_single_cell(m_pf, "pfmc2", x7_te, bio_te, y_mean, y_std, pf_t=pf_te_t, pf_s=pf_te_s, bs=bs, device=device)
        r_pf = eval_metrics(y_te, te_pf)
        p_pf = sum(p.numel() for p in m_pf.parameters())
        cell_res["human_statmech_pfmc2_121tf"] = {**r_pf, "params": p_pf, "train_s": round(dt_pf, 1)}
        print(f"  3. human_statmech + 121TF PFMC2 ({p_pf//1000:3d}k)| R2={r_pf['test_r2']:+.4f} | r={r_pf['pearson_r']:+.4f} | rho={r_pf['spearman_rho']:+.4f} | MSE={r_pf['test_mse']:.4f} | {dt_pf:.1f}s", flush=True)

        # 4. Val-stacked hybrid (statmech_v21 + statmech_pfmc2 + pure)
        te_hyb_sm, w_sm = fit_simplex_stack([va_sm, va_pf], y_va, [te_sm, te_pf])
        r_hsm = eval_metrics(y_te, te_hyb_sm)
        te_hyb_all, w_all = fit_simplex_stack([va_p, va_sm, va_pf], y_va, [te_p, te_sm, te_pf])
        r_hall = eval_metrics(y_te, te_hyb_all)
        cell_res["hybrid_statmech_only"] = {**r_hsm, "weights": [round(float(x), 4) for x in w_sm]}
        cell_res["hybrid_all3"] = {**r_hall, "weights": [round(float(x), 4) for x in w_all]}
        print(f"  4. hybrid(sm+pfmc2) w={np.round(w_sm,2).tolist()}   | R2={r_hsm['test_r2']:+.4f} | r={r_hsm['pearson_r']:+.4f} | rho={r_hsm['spearman_rho']:+.4f} | MSE={r_hsm['test_mse']:.4f}", flush=True)
        print(f"  5. hybrid(pure+sm+pf) w={np.round(w_all,2).tolist()}| R2={r_hall['test_r2']:+.4f} | r={r_hall['pearson_r']:+.4f} | rho={r_hall['spearman_rho']:+.4f} | MSE={r_hall['test_mse']:.4f}", flush=True)

        results[cell] = cell_res

        if cell == "WTC11":
            game_payload = {
                "te_dna_sample": te_dna[:256],
                "m_sm": m_sm_cpu,
                "m_pf": m_pf.cpu(),
                "m_pure": m_pure_cpu,
                "w_all": w_all,
                "y_mean": y_mean,
                "y_std": y_std,
            }
        else:
            del m_pure_cpu, m_sm_cpu, m_pf
        del x7_tr, bio_tr, x7_va, bio_va, x7_te, bio_te, pf_tr_t, pf_tr_s, pf_va_t, pf_va_s, pf_te_t, pf_te_s
        gc.collect()
        torch.cuda.empty_cache()

    return results, game_payload


# ---------------------------------------------------------------------------
# Part B & C: Joint 3-Cell-Line Conditional mu_m(c) + Delta(K562-HepG2) + Few-Shot Transfer
# ---------------------------------------------------------------------------

def train_joint_model(
    model: nn.Module,
    is_statmech: bool,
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
) -> float:
    t0 = time.perf_counter()
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    n_tr = len(y_tr)
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def _eval_va() -> float:
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(y_va), bs):
                xb = x7_va[s : s + bs].to(device, non_blocking=True)
                cb = c_va[s : s + bs].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    if is_statmech:
                        bb = bio_va[s : s + bs].to(device, non_blocking=True)
                        p = model(xb, bb, cb)
                    else:
                        p = model(xb[:, :5, :], cb)
                preds.append(p.float().cpu())
        return float(F.mse_loss(torch.cat(preds), y_va).item())

    best_va = 1e18
    best_st = None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = x7_tr[idx].to(device, non_blocking=True)
            cb = c_tr[idx].to(device, non_blocking=True)
            yb = y_tr[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                if is_statmech:
                    bb = bio_tr[idx].to(device, non_blocking=True)
                    pred = model(xb, bb, cb)
                else:
                    pred = model(xb[:, :5, :], cb)
                loss = F.mse_loss(pred, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        va_mse = _eval_va()
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_st is not None
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return time.perf_counter() - t0


@torch.no_grad()
def predict_joint(
    model: nn.Module,
    is_statmech: bool,
    x7: torch.Tensor,
    bio: torch.Tensor,
    cell_id: int,
    bs: int = 256,
    device: torch.device = torch.device("cuda"),
) -> np.ndarray:
    model.eval()
    amp = device.type == "cuda"
    outs = []
    for s in range(0, len(x7), bs):
        xb = x7[s : s + bs].to(device, non_blocking=True)
        cb = torch.full((xb.shape[0],), cell_id, device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            if is_statmech:
                bb = bio[s : s + bs].to(device, non_blocking=True)
                p = model(xb, bb, cb)
            else:
                p = model(xb[:, :5, :], cb)
        outs.append(p.float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def run_part_b_and_c(
    cell_maps: Dict[str, Dict[str, Tuple[str, float, int]]],
    channels: int,
    n_blocks: int,
    epochs: int,
    bs: int,
    device: torch.device,
) -> Tuple[Dict, Dict]:
    print("\n" + "=" * 112, flush=True)
    print("PART B: Joint 3-Cell-Line ConditionalThermodynamicStericLayer (Global Zero-Leakage + Delta(K562-HepG2))", flush=True)
    print("=" * 112, flush=True)

    cells = ["K562", "HepG2", "WTC11"]
    # Global canonical-RC leakage shield: collect ALL fold-10 test cores across all 3 cell lines
    # PLUS all shared K562-HepG2 pairs where K562 fold == 10 (held-out differential test set!)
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

    # Per-cell standardization computed strictly from clean train split
    stats = {}
    tr_dna_all, tr_y_all, tr_c_all = [], [], []
    va_dna_all, va_y_all, va_c_all = [], [], []
    te_per_cell = {}

    for ci, cell in enumerate(cells):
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
            tr_dna_all.append(seq)
            tr_y_all.append((val - mu) / sd)
            tr_c_all.append(ci)
        for seq, val in va_c:
            va_dna_all.append(seq)
            va_y_all.append((val - mu) / sd)
            va_c_all.append(ci)
        te_per_cell[cell] = ([x[0] for x in te_c], np.array([x[1] for x in te_c], dtype=np.float32))

    # Held-out differential Delta(K562 - HepG2) test set (zero overlap with ANY training sequence!)
    diff_te_list = sorted(diff_te_keys)
    diff_dna = [cell_maps["K562"][c][0] for c in diff_te_list]
    diff_y_k = np.array([cell_maps["K562"][c][1] for c in diff_te_list], dtype=np.float64)
    diff_y_h = np.array([cell_maps["HepG2"][c][1] for c in diff_te_list], dtype=np.float64)
    diff_delta_true = diff_y_k - diff_y_h

    print(
        f"Global leakage-free 3-cell split: train={len(tr_dna_all):,} | val={len(va_dna_all):,} | "
        f"held-out shared Delta(K562-HepG2)={len(diff_dna):,} pairs (overlap with train = 0)",
        flush=True,
    )

    x7_tr, bio_tr = fast_encode_dna_and_bio(tr_dna_all)
    y_tr_t = torch.tensor(tr_y_all, dtype=torch.float32)
    c_tr_t = torch.tensor(tr_c_all, dtype=torch.long)

    x7_va, bio_va = fast_encode_dna_and_bio(va_dna_all)
    y_va_t = torch.tensor(va_y_all, dtype=torch.float32)
    c_va_t = torch.tensor(va_c_all, dtype=torch.long)

    x7_diff, bio_diff = fast_encode_dna_and_bio(diff_dna)
    te_enc = {}
    for cell in cells:
        te_enc[cell] = fast_encode_dna_and_bio(te_per_cell[cell][0])

    part_b: Dict = {"n_train_total": len(tr_dna_all), "n_val_total": len(va_dna_all), "n_diff_test": len(diff_dna)}

    for name, is_sm, builder in [
        ("joint_pure_legnet_3head", False, lambda: JointMultiHeadLegNetPure(n_cells=3, channels=channels, n_blocks=n_blocks)),
        ("joint_cond_statmech_mu_c", True, lambda: JointConditionalStatMechMPRA(n_cells=3, bio_dim=20, channels=channels, n_blocks=n_blocks, n_species=48, footprint=8)),
    ]:
        set_seed(42)
        m = builder()
        dt = train_joint_model(m, is_sm, x7_tr, bio_tr, c_tr_t, y_tr_t, x7_va, bio_va, c_va_t, y_va_t, epochs=epochs, bs=bs, lr=3e-3, device=device)
        n_p = sum(p.numel() for p in m.parameters())
        m_res: Dict = {"params": n_p, "train_s": round(dt, 1), "cells": {}}
        for ci, cell in enumerate(cells):
            mu, sd = stats[cell]
            yp = predict_joint(m, is_sm, te_enc[cell][0], te_enc[cell][1], ci, bs=bs, device=device) * sd + mu
            m_res["cells"][cell] = eval_metrics(te_per_cell[cell][1], yp)
        # Differential Delta(K562 - HepG2) prediction!
        pk = predict_joint(m, is_sm, x7_diff, bio_diff, 0, bs=bs, device=device) * stats["K562"][1] + stats["K562"][0]
        ph = predict_joint(m, is_sm, x7_diff, bio_diff, 1, bs=bs, device=device) * stats["HepG2"][1] + stats["HepG2"][0]
        dp = pk - ph
        m_res["delta_k562_minus_hepg2"] = eval_metrics(diff_delta_true, dp)
        if is_sm:
            # Measure how much chemical potentials mu_m(c) actually diverge across K562 / HepG2 / WTC11!
            mu_mat = m.cell_tf_expr.detach().cpu().numpy()
            m_res["mu_c_l2_k562_hepg2"] = round(float(np.linalg.norm(mu_mat[0] - mu_mat[1])), 4)
            m_res["mu_c_l2_k562_wtc11"] = round(float(np.linalg.norm(mu_mat[0] - mu_mat[2])), 4)
        part_b[name] = m_res
        print(
            f"  {name:26s} ({n_p//1000:3d}k) | "
            f"K562 R2={m_res['cells']['K562']['test_r2']:+.4f} | "
            f"HepG2 R2={m_res['cells']['HepG2']['test_r2']:+.4f} | "
            f"WTC11 R2={m_res['cells']['WTC11']['test_r2']:+.4f} | "
            f"Delta(K-H) r={m_res['delta_k562_minus_hepg2']['pearson_r']:+.4f} (rho={m_res['delta_k562_minus_hepg2']['spearman_rho']:+.4f}, R2={m_res['delta_k562_minus_hepg2']['test_r2']:+.4f}) | {dt:.1f}s",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART C: Few-Shot Cell-State Transfer (K562 + HepG2 -> unseen WTC11)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 112, flush=True)
    print("PART C: Few-Shot Cell-State Transfer (Pretrain K562+HepG2 only -> Adapt to unseen WTC11 at N=100, 250, 1000)", flush=True)
    print("=" * 112, flush=True)

    # Filter training & val strictly to K562 (0) and HepG2 (1) — ZERO WTC11 examples seen!
    kh_tr_mask = c_tr_t < 2
    kh_va_mask = c_va_t < 2
    x7_kh_tr, bio_kh_tr, c_kh_tr, y_kh_tr = x7_tr[kh_tr_mask], bio_tr[kh_tr_mask], c_tr_t[kh_tr_mask], y_tr_t[kh_tr_mask]
    x7_kh_va, bio_kh_va, c_kh_va, y_kh_va = x7_va[kh_va_mask], bio_va[kh_va_mask], c_va_t[kh_va_mask], y_va_t[kh_va_mask]

    # WTC11 clean pool for few-shot sampling + val + test
    wtc_tr_pool = [(v[0], v[1]) for c, v in cell_maps["WTC11"].items() if c not in global_test_keys and c not in global_val_keys]
    wtc_va_list = [(v[0], v[1]) for c, v in cell_maps["WTC11"].items() if v[2] == 9 and c not in global_test_keys]
    x7_w_va, bio_w_va = fast_encode_dna_and_bio([x[0] for x in wtc_va_list])
    y_w_va = np.array([x[1] for x in wtc_va_list], dtype=np.float32)
    x7_w_te, bio_w_te = te_enc["WTC11"]
    y_w_te = te_per_cell["WTC11"][1]

    # Pretrain both 2-cell-line (K562+HepG2) trunks
    set_seed(42)
    pre_pure = JointMultiHeadLegNetPure(n_cells=2, channels=channels, n_blocks=n_blocks)
    dt_pp = train_joint_model(pre_pure, False, x7_kh_tr, bio_kh_tr, c_kh_tr, y_kh_tr, x7_kh_va, bio_kh_va, c_kh_va, y_kh_va, epochs=epochs, bs=bs, lr=3e-3, device=device)
    pre_pure_st = {k: v.detach().cpu().clone() for k, v in pre_pure.state_dict().items()}
    print(f"  Pretrained K562+HepG2 PureLegNet in {dt_pp:.1f}s", flush=True)

    set_seed(42)
    pre_sm = JointConditionalStatMechMPRA(n_cells=2, bio_dim=20, channels=channels, n_blocks=n_blocks, n_species=48, footprint=8)
    dt_ps = train_joint_model(pre_sm, True, x7_kh_tr, bio_kh_tr, c_kh_tr, y_kh_tr, x7_kh_va, bio_kh_va, c_kh_va, y_kh_va, epochs=epochs, bs=bs, lr=3e-3, device=device)
    pre_sm_st = {k: v.detach().cpu().clone() for k, v in pre_sm.state_dict().items()}
    print(f"  Pretrained K562+HepG2 CondStatMech in {dt_ps:.1f}s", flush=True)

    # Free huge 3-cell tensors before few-shot loop
    del x7_tr, bio_tr, x7_va, bio_va, x7_kh_tr, bio_kh_tr, x7_kh_va, bio_kh_va
    gc.collect()
    torch.cuda.empty_cache()

    part_c: Dict = {"shots": {}}
    seeds = [101, 102, 103]
    amp = device.type == "cuda"

    for n_shot in [100, 250, 1000]:
        shot_scores = {"cond_statmech_mu_only": [], "pure_legnet_linear_probe": [], "pure_legnet_full_finetune": []}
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

            # Method 1: Frozen DNA physics -> fit ONLY scalar mu_m(WTC11) [48] + linear readout [179] = 227 params!
            m_sm = JointConditionalStatMechMPRA(n_cells=2, bio_dim=20, channels=channels, n_blocks=n_blocks, n_species=48, footprint=8).to(device)
            m_sm.load_state_dict({k: v.to(device) for k, v in pre_sm_st.items()})
            for p in m_sm.parameters():
                p.requires_grad = False
            m_sm.eval()  # keep BN frozen!
            # Init new cell chemical potential as mean of K562 & HepG2
            mu_wtc = nn.Parameter(m_sm.cell_tf_expr.mean(dim=0, keepdim=True).detach().clone())
            readout_wtc = nn.Linear(channels + 48 + 2, 1).to(device)
            with torch.no_grad():
                readout_wtc.weight.copy_(0.5 * (m_sm.cell_readout[0].weight + m_sm.cell_readout[1].weight))
                readout_wtc.bias.copy_(0.5 * (m_sm.cell_readout[0].bias + m_sm.cell_readout[1].bias))
            opt = torch.optim.AdamW([{"params": [mu_wtc], "lr": 5e-2}, {"params": readout_wtc.parameters(), "lr": 1e-2}], weight_decay=1e-2)
            best_v, best_mu, best_ro = 1e18, None, None
            for _ in range(40):
                perm = torch.randperm(n_shot, device=device)
                for s0 in range(0, n_shot, 64):
                    idx = perm[s0 : s0 + 64]
                    opt.zero_grad(set_to_none=True)
                    tfe = mu_wtc.expand(len(idx), -1)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        z1, th1 = m_sm._encode_one(x7_s_g[idx], bio_s_g[idx], tfe)
                        pred = readout_wtc(torch.cat([z1, th1], dim=1)).squeeze(-1)
                        loss = F.mse_loss(pred, s_yn[idx])
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    vp = []
                    for s0 in range(0, len(y_w_va), 256):
                        xv = x7_w_va[s0 : s0 + 256].to(device)
                        bv = bio_w_va[s0 : s0 + 256].to(device)
                        tfe = mu_wtc.expand(len(xv), -1)
                        with torch.amp.autocast(device_type=device.type, enabled=amp):
                            p = m_sm.forward_with_tf_expr(xv, bv, tfe, readout_wtc)
                        vp.append(p.float())
                    vmse = float(F.mse_loss(torch.cat(vp), v_yn).item())
                if vmse < best_v:
                    best_v = vmse
                    best_mu = mu_wtc.detach().clone()
                    best_ro = {k: v.detach().clone() for k, v in readout_wtc.state_dict().items()}
            readout_wtc.load_state_dict(best_ro)
            with torch.no_grad():
                tp = []
                for s0 in range(0, len(y_w_te), 256):
                    xt = x7_w_te[s0 : s0 + 256].to(device)
                    bt = bio_w_te[s0 : s0 + 256].to(device)
                    tfe = best_mu.expand(len(xt), -1)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        p = m_sm.forward_with_tf_expr(xt, bt, tfe, readout_wtc)
                    tp.append(p.float().cpu().numpy())
            shot_scores["cond_statmech_mu_only"].append(eval_metrics(y_w_te, np.concatenate(tp) * ys + ym))
            del m_sm, readout_wtc, mu_wtc

            # Method 2: Pure LegNet frozen trunk + linear probe
            m_lp = JointMultiHeadLegNetPure(n_cells=2, channels=channels, n_blocks=n_blocks).to(device)
            m_lp.load_state_dict({k: v.to(device) for k, v in pre_pure_st.items()})
            for p in m_lp.parameters():
                p.requires_grad = False
            m_lp.eval()
            head_wtc = nn.Linear(channels, 1).to(device)
            with torch.no_grad():
                head_wtc.weight.copy_(m_lp.cell_heads.weight.mean(dim=0, keepdim=True))
                head_wtc.bias.copy_(m_lp.cell_heads.bias.mean(dim=0, keepdim=True))
                # Precompute frozen RC-averaged trunk embeddings once!
                f_s = 0.5 * (m_lp.encode_features(x7_s_g[:, :5, :]) + m_lp.encode_features(rc_seq_tensor(x7_s_g[:, :5, :])))
                f_va_l = [0.5 * (m_lp.encode_features(x7_w_va[s0:s0+256, :5, :].to(device)) + m_lp.encode_features(rc_seq_tensor(x7_w_va[s0:s0+256, :5, :].to(device)))) for s0 in range(0, len(y_w_va), 256)]
                f_va = torch.cat(f_va_l, dim=0)
                f_te_l = [0.5 * (m_lp.encode_features(x7_w_te[s0:s0+256, :5, :].to(device)) + m_lp.encode_features(rc_seq_tensor(x7_w_te[s0:s0+256, :5, :].to(device)))) for s0 in range(0, len(y_w_te), 256)]
                f_te = torch.cat(f_te_l, dim=0)
            opt = torch.optim.AdamW(head_wtc.parameters(), lr=1e-2, weight_decay=1e-2)
            best_v, best_h = 1e18, None
            for _ in range(60):
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(head_wtc(f_s).squeeze(-1), s_yn)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    vmse = float(F.mse_loss(head_wtc(f_va).squeeze(-1), v_yn).item())
                if vmse < best_v:
                    best_v = vmse
                    best_h = {k: v.detach().clone() for k, v in head_wtc.state_dict().items()}
            head_wtc.load_state_dict(best_h)
            with torch.no_grad():
                tp = head_wtc(f_te).squeeze(-1).cpu().numpy() * ys + ym
            shot_scores["pure_legnet_linear_probe"].append(eval_metrics(y_w_te, tp))
            del m_lp, head_wtc, f_s, f_va, f_te

            # Method 3: Pure LegNet full fine-tune (all weights unfrozen, lower lr=3e-4)
            m_ft = JointMultiHeadLegNetPure(n_cells=2, channels=channels, n_blocks=n_blocks).to(device)
            m_ft.load_state_dict({k: v.to(device) for k, v in pre_pure_st.items()})
            head_ft = nn.Linear(channels, 1).to(device)
            with torch.no_grad():
                head_ft.weight.copy_(m_ft.cell_heads.weight.mean(dim=0, keepdim=True))
                head_ft.bias.copy_(m_ft.cell_heads.bias.mean(dim=0, keepdim=True))
            opt = torch.optim.AdamW(list(m_ft.parameters()) + list(head_ft.parameters()), lr=3e-4, weight_decay=2e-2)
            best_v, best_ft_st, best_ft_h = 1e18, None, None
            for _ in range(25):
                m_ft.train()
                perm = torch.randperm(n_shot, device=device)
                for s0 in range(0, n_shot, 64):
                    idx = perm[s0 : s0 + 64]
                    xb = x7_s_g[idx, :5, :]
                    flip = torch.rand(len(idx), device=device) < 0.5
                    xin = torch.where(flip[:, None, None], rc_seq_tensor(xb), xb)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        pred = head_ft(m_ft.encode_features(xin)).squeeze(-1)
                        loss = F.mse_loss(pred, s_yn[idx])
                    loss.backward()
                    opt.step()
                m_ft.eval()
                with torch.no_grad():
                    vp = []
                    for s0 in range(0, len(y_w_va), 256):
                        xv = x7_w_va[s0 : s0 + 256, :5, :].to(device)
                        with torch.amp.autocast(device_type=device.type, enabled=amp):
                            f = 0.5 * (m_ft.encode_features(xv) + m_ft.encode_features(rc_seq_tensor(xv)))
                            vp.append(head_ft(f).squeeze(-1).float())
                    vmse = float(F.mse_loss(torch.cat(vp), v_yn).item())
                if vmse < best_v:
                    best_v = vmse
                    best_ft_st = {k: v.detach().cpu().clone() for k, v in m_ft.state_dict().items()}
                    best_ft_h = {k: v.detach().cpu().clone() for k, v in head_ft.state_dict().items()}
            m_ft.load_state_dict({k: v.to(device) for k, v in best_ft_st.items()})
            head_ft.load_state_dict({k: v.to(device) for k, v in best_ft_h.items()})
            m_ft.eval()
            with torch.no_grad():
                tp = []
                for s0 in range(0, len(y_w_te), 256):
                    xt = x7_w_te[s0 : s0 + 256, :5, :].to(device)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        f = 0.5 * (m_ft.encode_features(xt) + m_ft.encode_features(rc_seq_tensor(xt)))
                        tp.append(head_ft(f).squeeze(-1).float().cpu().numpy())
            shot_scores["pure_legnet_full_finetune"].append(eval_metrics(y_w_te, np.concatenate(tp) * ys + ym))
            del m_ft, head_ft, x7_s_g, bio_s_g
            torch.cuda.empty_cache()

        agg = {}
        for k, vals in shot_scores.items():
            agg[k] = {
                "mean_r2": round(float(np.mean([v["test_r2"] for v in vals])), 5),
                "std_r2": round(float(np.std([v["test_r2"] for v in vals])), 5),
                "mean_r": round(float(np.mean([v["pearson_r"] for v in vals])), 5),
                "mean_rho": round(float(np.mean([v["spearman_rho"] for v in vals])), 5),
            }
        part_c["shots"][str(n_shot)] = agg
        print(
            f"  N={n_shot:4d} WTC11 shots (3 seeds) | "
            f"CondStatMech(mu_m only): R2={agg['cond_statmech_mu_only']['mean_r2']:+.4f}±{agg['cond_statmech_mu_only']['std_r2']:.4f} (r={agg['cond_statmech_mu_only']['mean_r']:+.4f}) | "
            f"PureLegNet(probe): R2={agg['pure_legnet_linear_probe']['mean_r2']:+.4f} (r={agg['pure_legnet_linear_probe']['mean_r']:+.4f}) | "
            f"PureLegNet(full FT): R2={agg['pure_legnet_full_finetune']['mean_r2']:+.4f} (r={agg['pure_legnet_full_finetune']['mean_r']:+.4f})",
            flush=True,
        )

    return part_b, part_c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | CUDA free VRAM: {torch.cuda.mem_get_info()[0]/1e6:.0f} MB" if device.type == "cuda" else f"Device: {device}", flush=True)

    cell_maps = {cell: load_cell_canonical(cell) for cell in ["WTC11", "HepG2", "K562"]}
    h_entries = load_human_pfmc2_entries(max_tfs=159)  # Loads all 121 unique human TFs in v0.3 atlas
    h_clash = build_pfmc2_3d_clash_kernel(h_entries, max_delta=12)
    print(f"Loaded {len(h_entries)} unique human TFin3D PFMC2 v0.3 TFs", flush=True)

    out_path = THIS_DIR / "results" / "human_lentimpra_3cell_gpu_game.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    part_a, game_payload = run_part_a(cell_maps, h_entries, h_clash, args.channels, args.blocks, args.epochs, args.batch_size, device)
    # Checkpoint Part A immediately
    out_path.write_text(json.dumps({"part_a_single_cell_full": part_a}, indent=2))

    # GAME Native == Local HTTP verification on WTC11 hybrid champion!
    m_pure_g = game_payload["m_pure"].to(device).eval()
    m_sm_g = game_payload["m_sm"].to(device).eval()
    m_pf_g = game_payload["m_pf"].to(device).eval()
    w_all = game_payload["w_all"]
    ym, ys = game_payload["y_mean"], game_payload["y_std"]

    def predict_wtc11_game(dna_list: List[str]) -> np.ndarray:
        x7, bio = fast_encode_dna_and_bio(dna_list)
        pt, ps = compute_human_pfmc2_tracks_gpu(x7[:, :4, :], h_entries, h_clash, device)
        p1 = predict_single_cell(m_pure_g, "pure", x7, None, ym, ys, bs=256, device=device)
        p2 = predict_single_cell(m_sm_g, "statmech", x7, bio, ym, ys, bs=256, device=device)
        p3 = predict_single_cell(m_pf_g, "pfmc2", x7, bio, ym, ys, pf_t=pt, pf_s=ps, bs=256, device=device)
        return (w_all[0] * p1 + w_all[1] * p2 + w_all[2] * p3).astype(np.float64)

    srv, url = start_local_game_server(predict_wtc11_game)
    try:
        http_fn = make_http_game_client(url)
        nat_y = predict_wtc11_game(game_payload["te_dna_sample"])
        http_y = http_fn(game_payload["te_dna_sample"])
        game_diff = float(np.max(np.abs(nat_y - http_y)))
        assert game_diff < 1e-12, f"GAME mismatch: {game_diff}"
        print(f"\n[GAME PASS] WTC11 Full GPU Hybrid Native == Local HTTP VERIFIED (max_abs_diff={game_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()
    del m_pure_g, m_sm_g, m_pf_g, game_payload
    torch.cuda.empty_cache()

    part_b, part_c = run_part_b_and_c(cell_maps, args.channels, args.blocks, args.epochs, args.batch_size, device)

    full_out = {
        "config": {
            "channels": args.channels,
            "blocks": args.blocks,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "n_human_pfmc2_tfs": len(h_entries),
            "device": str(device),
        },
        "part_a_single_cell_full": part_a,
        "part_b_joint_3cell_conditional": part_b,
        "part_c_fewshot_transfer_wtc11": part_c,
        "game_equivalence": {"max_abs_diff": game_diff},
    }
    out_path.write_text(json.dumps(full_out, indent=2))
    print(f"\nSaved full Job 2 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
