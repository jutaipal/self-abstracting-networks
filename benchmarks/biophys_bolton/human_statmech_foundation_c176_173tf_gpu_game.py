#!/usr/bin/env python3
"""
Option 1 — Upgraded `flagship` Unified DNA Foundation (`JointCondStatMech173TF`, c=176 < 986k of 2 Specialists)
+ 173 Human TFs (+13 Missing Housekeeping/Border JASPAR PFMs: SP1, SP3, KLF5, KLF9, NFYA, NFYB,
  GABPA, E2F1, E2F4, ZBTB33, THAP11, ATF1, REST)
+ BN-Safe Paired Δ(K562 - HepG2) Supervision (train-only folds 1..8, BN running stats frozen)
+ Pre-BN Stem-Only Cycle-0 Null-Background Silence (`scan_motifs` directly, zero BN pollution!).

Strict Scientific Bar (exact locked `flagship` R1 split: 124,786 canonical-RC train cores,
1,725 held-out paired Δ(K-H), 15,341 Kircher 2019 / CAGI5 zero-shot SNVs, unseen WTC11 few-shot
N = 100, 250, 1000 across seeds 101, 102, 103; matched 3-seed homogeneous ensemble seeds 17, 18, 19):
  - Beat 3x Single-Cell Specialists (2 x 493k = 986k):
      K562 R² = 0.6546 | HepG2 R² = 0.5994 | ΔKH R² = 0.3221 (r = 0.5961) | CAGI5 = 0.4405
  - Beat flagship 3x JointCondStatMech160TF (c=128):
      K562 R² = 0.6479 | HepG2 R² = 0.6207 | ΔKH R² = 0.4564 (r = 0.6790) | CAGI5 = 0.4631
      (mean12 = 0.4937, sig = 0.5405) | WTC11 = 0.4945 / 0.5147 / 0.5393
  - Strictly < 986k params per model (single unified foundation smaller than two specialists!)
  - Verify GAME Native == Local HTTP (`max_abs_diff = 0.00e+00`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import os

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
TFIN3D_ROOT = Path(os.environ.get("TFIN3D_DIR", "/workspace/TFin3D"))
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR, TFIN3D_ROOT / "pfmc2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("TFIN3D_DIR", str(TFIN3D_ROOT))

from biophys_adapter import ConditionalThermodynamicStericLayer  # noqa: E402
from eval_ic50 import set_seed  # noqa: E402
from fiberseq_evoflow_moddrop_173tf_gpu_game import EXTRA_PFMS_JSON, HumanDDGPWMPrior173  # noqa: E402
from human_lentimpra_3cell_gpu_game import (  # noqa: E402
    eval_metrics,
    fast_encode_dna_and_bio,
    load_cell_canonical,
)
from human_lentimpra_3seed_cagi5_rigor_gpu_game import (  # noqa: E402
    CAGI5_UNIQUE_ELEMENTS,
    load_cagi5_snvs,
    paired_bootstrap_delta_r,
    paired_bootstrap_delta_r2,
    predict_cagi5_delta,
    summarize_cagi5,
)
from human_lentimpra_bolton_game import rc_seq_tensor  # noqa: E402
from models import LegNetBlock  # noqa: E402
from models_v3_admc2 import StrandEquivariantADMC2Stem  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402

OUT_JSON = THIS_DIR / "results" / "human_statmech_foundation_c176_173tf_gpu_game.json"


@contextmanager
def freeze_bn_stats(module: nn.Module):
    """Put all BatchNorm1d layers in eval() mode (using running stats, zero stat corruption) while keeping grads."""
    saved = []
    for m in module.modules():
        if isinstance(m, nn.BatchNorm1d):
            saved.append((m, m.training))
            m.eval()
    try:
        yield
    finally:
        for m, was_train in saved:
            m.train(was_train)


def sample_gc_matched_null_dna(x_dna: torch.Tensor) -> torch.Tensor:
    """Fast GPU GC-matched random DNA null batch [B, 4, L] for pre-BN Cycle-0 motif silence."""
    B, _, L = x_dna.shape
    dev = x_dna.device
    # Match each sequence's empirical base frequencies via per-sequence random base permutation
    perm_pos = torch.argsort(torch.rand((B, L), device=dev), dim=1)
    idx = perm_pos.unsqueeze(1).expand(B, 4, L)
    return torch.gather(x_dna, 2, idx)


class JointCondStatMech173TF(nn.Module):
    """
    Upgraded `flagship` Unified DNA Foundation:
      - 173 Human TFs (`160` TFin3D Tier 1-4 + `13` missing housekeeping/border JASPAR PFMs:
        SP1, SP3, KLF5, KLF9, NFYA, NFYB, GABPA, E2F1, E2F4, ZBTB33, THAP11, ATF1, REST)
      - 32 plastic `.admc2` de novo motifs -> 205 competing species in exact O(L)
        `ConditionalThermodynamicStericLayer` with per-cell chemical potentials `mu_m(c)`
      - Widened shared LegNet trunk (`channels=176`, `n_blocks=4`, ~855k params < 986k of 2 specialists!)
      - Supports fast shared-stem paired Δ(K562 - HepG2) forward pass with frozen BN stats
      - Supports pre-BN stem-only Cycle-0 null-background silence (`stem.scan_motifs(x_null)`).
    """

    def __init__(
        self,
        n_cells: int = 2,
        bio_dim: int = 20,
        channels: int = 176,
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

        self.ddg_prior = HumanDDGPWMPrior173(extra_pfms_path=EXTRA_PFMS_JSON, max_tfs=200)
        self.n_known = self.ddg_prior.n_tfs
        self.n_total = self.n_known + n_denovo

        self.stem = StrandEquivariantADMC2Stem(
            n_motifs=n_denovo, aux_channels=3, out_channels=channels, kernel_size=9, dinuc_l1=1e-3, dinuc_l2=1e-3
        )
        self.statmech = ConditionalThermodynamicStericLayer(n_species=self.n_total, footprint=footprint)
        with torch.no_grad():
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

        trunk_in = channels * (n_bins + 1) + bio_dim
        self.shared_mlp = nn.Sequential(
            nn.Linear(trunk_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.readout_dim = channels + 2 * self.n_total + 2
        self.cell_readout = nn.ModuleList([nn.Linear(self.readout_dim, 1) for _ in range(n_cells)])

    def regularization_loss(self) -> torch.Tensor:
        return self.stem.regularization_loss()

    def _encode_from_stem(
        self, h_stem: torch.Tensor, raw_tf: torch.Tensor, x_bio: torch.Tensor, tf_expr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        occ, p_free, log_z = self.statmech(raw_tf, tf_expr=tf_expr)
        h = h_stem + self.occ_proj(torch.cat([occ.to(h_stem.dtype), p_free.to(h_stem.dtype)], dim=1))
        for blk in self.blocks:
            h = blk(h)

        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        z = self.shared_mlp(torch.cat([binned, gmax, x_bio], dim=1))

        occ_sum = occ.sum(dim=2)
        alpha_ns = F.softplus(self.log_alpha_ns).clamp(1e-3, 10.0)
        occ_log = torch.log(alpha_ns + occ_sum) - torch.log(alpha_ns)
        thermo = torch.cat([occ_sum, occ_log, p_free.mean(dim=2), log_z], dim=1).to(z.dtype)
        return z, thermo

    def _encode_one(
        self, x7: torch.Tensor, x_bio: torch.Tensor, tf_expr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_stem, s_denovo = self.stem(x7)
        ddg_rel = self.ddg_prior(x7[:, :4, :])
        raw_tf = torch.cat([ddg_rel, s_denovo.float()], dim=1)
        return self._encode_from_stem(h_stem, raw_tf, x_bio, tf_expr)

    def forward_paired_delta(self, x7: torch.Tensor, x_bio: torch.Tensor) -> torch.Tensor:
        """
        Compute paired Δ(K562 - HepG2) on the EXACT SAME RC orientation with shared stem/prior,
        designed to be called inside `freeze_bn_stats(model)` so BN running stats stay 100% pure!
        """
        flip = torch.rand(x7.shape[0], device=x7.device) < 0.5
        xin = torch.where(flip[:, None, None], rc_seq_tensor(x7), x7)
        h_stem, s_denovo = self.stem(xin)
        ddg_rel = self.ddg_prior(xin[:, :4, :])
        raw_tf = torch.cat([ddg_rel, s_denovo.float()], dim=1)

        N = x7.shape[0]
        tfe_k = self.cell_tf_expr[0:1].expand(N, -1)
        tfe_h = self.cell_tf_expr[1:2].expand(N, -1)
        zk, thk = self._encode_from_stem(h_stem, raw_tf, x_bio, tfe_k)
        zh, thh = self._encode_from_stem(h_stem, raw_tf, x_bio, tfe_h)
        pk = self.cell_readout[0](torch.cat([zk, thk], dim=1)).squeeze(-1)
        ph = self.cell_readout[1](torch.cat([zh, thh], dim=1)).squeeze(-1)
        return pk - ph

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
    model: JointCondStatMech173TF,
    x7_b: torch.Tensor,
    bio_b: torch.Tensor,
    c_b: torch.Tensor,
    y_b: torch.Tensor,
    amp: bool,
) -> Tuple[float, float]:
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

    with freeze_bn_stats(model):
        a1, a2 = _grads(slice(0, half))
        b1, b2 = _grads(slice(half, 2 * half))
    snr1 = float(F.cosine_similarity(a1.unsqueeze(0), b1.unsqueeze(0)).item())
    snr23 = float(F.cosine_similarity(a2.unsqueeze(0), b2.unsqueeze(0)).item())
    model.zero_grad(set_to_none=True)
    return max(0.0, snr1), max(0.0, snr23)


def train_foundation_c176_173tf(
    model: JointCondStatMech173TF,
    x7_tr: torch.Tensor,
    bio_tr: torch.Tensor,
    c_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x7_va: torch.Tensor,
    bio_va: torch.Tensor,
    c_va: torch.Tensor,
    y_va: torch.Tensor,
    x7_pair_tr: torch.Tensor,
    bio_pair_tr: torch.Tensor,
    dy_pair_tr: torch.Tensor,
    *,
    epochs: int = 12,
    bs: int = 256,
    bs_pair: int = 64,
    lr: float = 2e-3,
    pair_lam: float = 0.05,
    pair_warmup_epochs: int = 9,
    c0_lam: float = 0.0,
    device: torch.device = torch.device("cuda"),
) -> Tuple[float, List[Dict]]:
    t0 = time.perf_counter()
    model = model.to(device)
    amp = device.type == "cuda"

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
    n_pair = len(dy_pair_tr)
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
        pair_active = (pair_lam > 0.0) and (n_pair >= bs_pair) and (ep > pair_warmup_epochs)
        s1_val, s23_val = None, None
        if ep >= 3 and n_tr >= 4:
            p_probe = perm[: min(512, n_tr)]
            s1, s23 = measure_split_batch_snr(
                model,
                x7_tr[p_probe].to(device),
                bio_tr[p_probe].to(device),
                c_tr[p_probe].to(device),
                y_tr[p_probe].to(device),
                amp,
            )
            l1_scale = float(np.clip((s1 + 0.05) / (s23 + 0.05), 0.25, 1.0))
            s1_val, s23_val = round(s1, 4), round(s23, 4)

        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = x7_tr[idx].to(device, non_blocking=True)
            bb = bio_tr[idx].to(device, non_blocking=True)
            cb = c_tr[idx].to(device, non_blocking=True)
            yb = y_tr[idx].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                loss = F.mse_loss(model(xb, bb, cb), yb) + model.regularization_loss()

                # Pre-BN Stem-Only Cycle-0 Null-Background Silence (zero BN calls!)
                if c0_lam > 0.0:
                    x_null = sample_gc_matched_null_dna(xb[: min(64, len(xb)), :4, :])
                    s_inv_null, _ = model.stem.scan_motifs(x_null)
                    loss_c0 = F.relu(s_inv_null.float()).pow(2).mean()
                    loss = loss + c0_lam * loss_c0

                # BN-Safe Paired Δ(K562 - HepG2) Supervision: activated only after BN running stats stabilize!
                if pair_active:
                    p_idx = torch.randint(0, n_pair, (bs_pair,))
                    xp = x7_pair_tr[p_idx].to(device, non_blocking=True)
                    bp = bio_pair_tr[p_idx].to(device, non_blocking=True)
                    dyp = dy_pair_tr[p_idx].to(device, non_blocking=True)
                    with freeze_bn_stats(model):
                        pred_dy = model.forward_paired_delta(xp, bp)
                    loss = loss + pair_lam * F.mse_loss(pred_dy, dyp)

            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if l1_scale < 0.999:
                for p in l1_params:
                    if p.grad is not None:
                        p.grad.mul_(l1_scale)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()

        va_mse = _eval_va()
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        snr_log.append({
            "epoch": ep,
            "val_mse": round(va_mse, 5),
            "pair_active": pair_active,
            "snr_l1": s1_val,
            "snr_l23": s23_val,
            "l1_scale": round(l1_scale, 3),
        })
        print(
            f"    ep {ep:2d}/{epochs} | val_MSE={va_mse:.4f} (best={best_va:.4f}) | "
            f"pair={'ON' if pair_active else 'OFF'} | l1_scale={l1_scale:.2f} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    assert best_st is not None
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return time.perf_counter() - t0, snr_log


@torch.no_grad()
def predict_joint_173(
    model: JointCondStatMech173TF,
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
        bb = bio[s : s + bs].to(device, non_blocking=True)
        cb = torch.full((xb.shape[0],), cell_id, device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            p = model(xb, bb, cb)
        outs.append(p.float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def eval_wtc11_fewshot(
    pre_st: Dict[str, torch.Tensor],
    channels: int,
    n_blocks: int,
    wtc_tr_pool: List[Tuple[str, float]],
    x7_w_va: torch.Tensor,
    bio_w_va: torch.Tensor,
    y_w_va: np.ndarray,
    x7_w_te: torch.Tensor,
    bio_w_te: torch.Tensor,
    y_w_te: np.ndarray,
    device: torch.device,
    transfer_seeds: List[int] = (101, 102, 103),
) -> Tuple[Dict, Dict[int, List[np.ndarray]], Dict[int, List[np.ndarray]]]:
    """Exact same WTC11 few-shot transfer protocol (N=100, 250, 1000; seeds 101, 102, 103) as flagship Stage 2."""
    amp = device.type == "cuda"
    shots_out = {}
    preds_mu: Dict[int, List[np.ndarray]] = {}
    preds_ft: Dict[int, List[np.ndarray]] = {}

    for n_shot in [100, 250, 1000]:
        sc_mu, sc_ft = [], []
        preds_mu[n_shot], preds_ft[n_shot] = [], []
        for sd_i in transfer_seeds:
            rng = np.random.default_rng(sd_i)
            pick = rng.choice(len(wtc_tr_pool), size=n_shot, replace=False)
            s_dna = [wtc_tr_pool[i][0] for i in pick]
            s_y = np.array([wtc_tr_pool[i][1] for i in pick], dtype=np.float32)
            ym, ys = float(s_y.mean()), float(s_y.std()) + 1e-8
            s_yn = torch.from_numpy(((s_y - ym) / ys).astype(np.float32)).to(device)
            v_yn = torch.from_numpy(((y_w_va - ym) / ys).astype(np.float32)).to(device)
            x7_s, bio_s = fast_encode_dna_and_bio(s_dna)
            x7_s_g, bio_s_g = x7_s.to(device), bio_s.to(device)

            # Method A: Frozen trunk -> fit ONLY mu_m(WTC11) + linear readout
            m_a = JointCondStatMech173TF(n_cells=2, bio_dim=20, channels=channels, n_blocks=n_blocks, n_denovo=32).to(device)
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
            p_mu = np.concatenate(tp) * ys + ym
            preds_mu[n_shot].append(p_mu)
            sc_mu.append(eval_metrics(y_w_te, p_mu))
            del m_a

            # Method B: Combed Adaptive Fine-Tune
            m_b = JointCondStatMech173TF(n_cells=2, bio_dim=20, channels=channels, n_blocks=n_blocks, n_denovo=32).to(device)
            m_b.load_state_dict({k: v.to(device) for k, v in pre_st.items()})
            mu_ft = nn.Parameter(mu_init.clone())
            ro_ft = nn.Linear(m_b.readout_dim, 1).to(device)
            with torch.no_grad():
                ro_ft.weight.copy_(0.5 * (m_b.cell_readout[0].weight + m_b.cell_readout[1].weight))
                ro_ft.bias.copy_(0.5 * (m_b.cell_readout[0].bias + m_b.cell_readout[1].bias))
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
            p_ft = np.concatenate(tp) * ys + ym
            preds_ft[n_shot].append(p_ft)
            sc_ft.append(eval_metrics(y_w_te, p_ft))
            del m_b, ro_ft, mu_ft, x7_s_g, bio_s_g
            torch.cuda.empty_cache()

        def _agg(vals):
            return {
                "mean_r2": round(float(np.mean([v["test_r2"] for v in vals])), 5),
                "std_r2": round(float(np.std([v["test_r2"] for v in vals])), 5),
                "mean_r": round(float(np.mean([v["pearson_r"] for v in vals])), 5),
            }

        shots_out[str(n_shot)] = {"mu_only": _agg(sc_mu), "combed_ft": _agg(sc_ft)}
    return shots_out, preds_mu, preds_ft


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="17,18,19")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--channels", type=int, default=176)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pair-lam", type=float, default=0.05)
    ap.add_argument("--pair-warmup-epochs", type=int, default=9)
    ap.add_argument("--c0-lam", type=float, default=0.0)
    ap.add_argument(
        "--isolate-c176-only",
        action="store_true",
        help="1-variable isolation vs flagship c=128: forces pair_lam=0.0, c0_lam=0.0, lr=2e-3",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=THIS_DIR / "results" / "human_statmech_foundation_c176_173tf_latepair_gpu_game.json",
    )
    args = ap.parse_args()
    if args.isolate_c176_only:
        args.pair_lam = 0.0
        args.c0_lam = 0.0
        args.lr = 2e-3

    seeds = [int(s) for s in args.seeds.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Option 1: Upgraded flagship Foundation (c={args.channels}, 173 TFs, BN-safe paired ΔKH, pre-BN Cycle-0) ({device}) ===", flush=True)

    # 1. Exact locked global canonical-RC zero-leakage split (identical to Rigor Audit R1!)
    k562_d = load_cell_canonical("K562")
    hepg2_d = load_cell_canonical("HepG2")
    wtc11_d = load_cell_canonical("WTC11")
    wtc11_te_keys = {k for k, v in wtc11_d.items() if v[2] == 10}
    te_keys_all = {k for k, v in k562_d.items() if v[2] == 10} | {k for k, v in hepg2_d.items() if v[2] == 10} | wtc11_te_keys
    va_keys_all = ({k for k, v in k562_d.items() if v[2] == 9} | {k for k, v in hepg2_d.items() if v[2] == 9}) - te_keys_all

    tr_seqs, tr_y, tr_c = [], [], []
    va_seqs, va_y, va_c = [], [], []
    for cid, d_cell in enumerate([k562_d, hepg2_d]):
        for k, (sq, yv, fl) in d_cell.items():
            if k in te_keys_all:
                continue
            if k in va_keys_all:
                va_seqs.append(sq); va_y.append(yv); va_c.append(cid)
            elif fl <= 8:
                tr_seqs.append(sq); tr_y.append(yv); tr_c.append(cid)

    # Strictly train-only shared K562 & HepG2 pairs (folds <= 8, ZERO overlap with val/test/WTC11!)
    shared_tr_keys = sorted(
        k for k in (set(k562_d.keys()) & set(hepg2_d.keys()))
        if k not in te_keys_all and k not in va_keys_all and k562_d[k][2] <= 8 and hepg2_d[k][2] <= 8
    )
    pair_tr_seqs = [k562_d[k][0] for k in shared_tr_keys]
    pair_tr_dy = np.array([k562_d[k][1] - hepg2_d[k][1] for k in shared_tr_keys], dtype=np.float32)

    k_te = [(sq, yv) for k, (sq, yv, fl) in k562_d.items() if fl == 10]
    h_te = [(sq, yv) for k, (sq, yv, fl) in hepg2_d.items() if fl == 10]
    shared_kh_te = sorted((set(k562_d.keys()) & set(hepg2_d.keys())) & te_keys_all)
    kh_seqs = [k562_d[k][0] for k in shared_kh_te]
    kh_dy = np.array([k562_d[k][1] - hepg2_d[k][1] for k in shared_kh_te], dtype=np.float64)

    wtc_tr_pool = [(v[0], v[1]) for k, v in wtc11_d.items() if k not in te_keys_all and k not in va_keys_all and v[2] <= 8]
    wtc_va_list = [(v[0], v[1]) for k, v in wtc11_d.items() if v[2] == 9 and k not in te_keys_all]
    wtc_te_list = [(v[0], v[1]) for k, v in wtc11_d.items() if v[2] == 10]

    print(
        f"Locked Split | train={len(tr_seqs):,} (paired_tr={len(shared_tr_keys):,}) val={len(va_seqs):,} | "
        f"Test: K562={len(k_te):,}, HepG2={len(h_te):,}, ΔKH={len(shared_kh_te):,} | "
        f"Unseen WTC11: pool={len(wtc_tr_pool):,}, va={len(wtc_va_list):,}, te={len(wtc_te_list):,}",
        flush=True,
    )

    x7_tr, bio_tr = fast_encode_dna_and_bio(tr_seqs)
    x7_va, bio_va = fast_encode_dna_and_bio(va_seqs)
    y_tr_t, c_tr_t = torch.tensor(tr_y, dtype=torch.float32), torch.tensor(tr_c, dtype=torch.long)
    y_va_t, c_va_t = torch.tensor(va_y, dtype=torch.float32), torch.tensor(va_c, dtype=torch.long)

    x7_pair_tr, bio_pair_tr = fast_encode_dna_and_bio(pair_tr_seqs)
    dy_pair_tr_t = torch.from_numpy(pair_tr_dy)

    x7_kte, bio_kte = fast_encode_dna_and_bio([s for s, _ in k_te])
    y_kte = np.array([y for _, y in k_te], dtype=np.float64)
    x7_hte, bio_hte = fast_encode_dna_and_bio([s for s, _ in h_te])
    y_hte = np.array([y for _, y in h_te], dtype=np.float64)
    x7_kh, bio_kh = fast_encode_dna_and_bio(kh_seqs)

    x7_w_va, bio_w_va = fast_encode_dna_and_bio([s for s, _ in wtc_va_list])
    y_w_va = np.array([y for _, y in wtc_va_list], dtype=np.float32)
    x7_w_te, bio_w_te = fast_encode_dna_and_bio([s for s, _ in wtc_te_list])
    y_w_te = np.array([y for _, y in wtc_te_list], dtype=np.float32)

    cagi5 = load_cagi5_snvs()

    # Check exact parameter count upfront (< 986k of 2 specialists!)
    probe = JointCondStatMech173TF(n_cells=2, bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32)
    n_params = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    print(
        f"Model: JointCondStatMech173TF (c={args.channels}, b={args.blocks}) | "
        f"known_TFs={probe.n_known} (SP1={'SP1' in probe.ddg_prior.tf_names}, NFYA={'NFYA' in probe.ddg_prior.tf_names}, GABPA={'GABPA' in probe.ddg_prior.tf_names}) | "
        f"trainable_params={n_params:,} (< 986,000 of 2 specialists: {n_params < 986000})",
        flush=True,
    )
    del probe

    preds = {"k562": [], "hepg2": [], "delta_kh": [], "cagi5": []}
    wtc_ens_mu = {100: [], 250: [], 1000: []}
    wtc_ens_ft = {100: [], 250: [], 1000: []}
    seed_logs = []
    models_cpu = []

    for sd in seeds:
        print(
            f"\n--- Seed {sd}: JointCondStatMech173TF (c={args.channels}, 173 TFs, lr={args.lr}, "
            f"pair_lam={args.pair_lam} [ep>{args.pair_warmup_epochs}], c0_lam={args.c0_lam}) ---",
            flush=True,
        )
        set_seed(sd)
        ms = JointCondStatMech173TF(n_cells=2, bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32)
        dt_s, snr_log = train_foundation_c176_173tf(
            ms, x7_tr, bio_tr, c_tr_t, y_tr_t, x7_va, bio_va, c_va_t, y_va_t,
            x7_pair_tr, bio_pair_tr, dy_pair_tr_t,
            epochs=args.epochs, bs=args.batch_size, lr=args.lr,
            pair_lam=args.pair_lam, pair_warmup_epochs=args.pair_warmup_epochs,
            c0_lam=args.c0_lam, device=device,
        )
        pre_st = {k: v.detach().cpu().clone() for k, v in ms.state_dict().items()}

        sk = predict_joint_173(ms, x7_kte, bio_kte, 0, device=device)
        sh = predict_joint_173(ms, x7_hte, bio_hte, 1, device=device)
        skh = predict_joint_173(ms, x7_kh, bio_kh, 0, device=device) - predict_joint_173(ms, x7_kh, bio_kh, 1, device=device)
        sc5 = predict_cagi5_delta(
            lambda x7, bio: predict_joint_173(ms, x7, bio, 0, device=device),
            lambda x7, bio: predict_joint_173(ms, x7, bio, 1, device=device),
            cagi5,
        )
        preds["k562"].append(sk); preds["hepg2"].append(sh)
        preds["delta_kh"].append(skh); preds["cagi5"].append(sc5)

        smk, smh, smkh = eval_metrics(y_kte, sk), eval_metrics(y_hte, sh), eval_metrics(kh_dy, skh)
        smc5 = summarize_cagi5(sc5, cagi5)
        models_cpu.append(ms.cpu())
        del ms; gc.collect(); torch.cuda.empty_cache()

        # Unseen WTC11 few-shot transfer (N=100, 250, 1000; 3 transfer seeds)
        wtc_res, pmu, pft = eval_wtc11_fewshot(
            pre_st, args.channels, args.blocks, wtc_tr_pool,
            x7_w_va, bio_w_va, y_w_va, x7_w_te, bio_w_te, y_w_te, device=device,
        )
        for n_s in (100, 250, 1000):
            wtc_ens_mu[n_s].append(pmu[n_s])
            wtc_ens_ft[n_s].append(pft[n_s])

        print(
            f"  [Foundation173 s={sd}, {n_params//1000}k, {dt_s:.1f}s] "
            f"K562 R2={smk['test_r2']:.4f} | HepG2 R2={smh['test_r2']:.4f} | "
            f"ΔKH R2={smkh['test_r2']:.4f} (r={smkh['pearson_r']:.4f}) | "
            f"CAGI5={smc5['all_15341']['r']:.4f} (m12={smc5['mean_12_elements_r']:.4f}, sig={smc5['sig_p1e5']['r']:.4f}) | "
            f"WTC11 mu={wtc_res['100']['mu_only']['mean_r2']:.4f}/{wtc_res['250']['mu_only']['mean_r2']:.4f}/{wtc_res['1000']['mu_only']['mean_r2']:.4f} "
            f"ft={wtc_res['1000']['combed_ft']['mean_r2']:.4f}",
            flush=True,
        )
        seed_logs.append({
            "seed": sd, "params": n_params, "train_s": round(dt_s, 1),
            "k562": smk, "hepg2": smh, "delta_kh": smkh, "cagi5": smc5,
            "wtc11_fewshot": wtc_res, "snr_combing_log": snr_log,
        })

    # Aggregate 3-seed single-model mean ± std AND 3-seed homogeneous ensemble!
    def _ms(vals):
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    single_summary = {
        "k562_r2": _ms([x["k562"]["test_r2"] for x in seed_logs]),
        "hepg2_r2": _ms([x["hepg2"]["test_r2"] for x in seed_logs]),
        "delta_kh_r2": _ms([x["delta_kh"]["test_r2"] for x in seed_logs]),
        "delta_kh_r": _ms([x["delta_kh"]["pearson_r"] for x in seed_logs]),
        "cagi5_all_r": _ms([x["cagi5"]["all_15341"]["r"] for x in seed_logs]),
        "cagi5_mean12_r": _ms([x["cagi5"]["mean_12_elements_r"] for x in seed_logs]),
        "cagi5_sig_r": _ms([x["cagi5"]["sig_p1e5"]["r"] for x in seed_logs]),
        "wtc11_n100_mu_r2": _ms([x["wtc11_fewshot"]["100"]["mu_only"]["mean_r2"] for x in seed_logs]),
        "wtc11_n250_mu_r2": _ms([x["wtc11_fewshot"]["250"]["mu_only"]["mean_r2"] for x in seed_logs]),
        "wtc11_n1000_mu_r2": _ms([x["wtc11_fewshot"]["1000"]["mu_only"]["mean_r2"] for x in seed_logs]),
        "wtc11_n1000_ft_r2": _ms([x["wtc11_fewshot"]["1000"]["combed_ft"]["mean_r2"] for x in seed_logs]),
    }

    ens = {k: np.mean(v, axis=0) for k, v in preds.items()}
    # 3-seed homogeneous ensemble WTC11 few-shot (average across the 3 pretrained seeds for each transfer seed 101/102/103!)
    wtc_3x_ens = {}
    for n_s in (100, 250, 1000):
        mu_r2s, ft_r2s = [], []
        for t_i in range(3):
            p_mu_ens = np.mean([wtc_ens_mu[n_s][m_i][t_i] for m_i in range(len(seeds))], axis=0)
            p_ft_ens = np.mean([wtc_ens_ft[n_s][m_i][t_i] for m_i in range(len(seeds))], axis=0)
            mu_r2s.append(eval_metrics(y_w_te, p_mu_ens)["test_r2"])
            ft_r2s.append(eval_metrics(y_w_te, p_ft_ens)["test_r2"])
        wtc_3x_ens[str(n_s)] = {
            "mu_only_mean_r2": round(float(np.mean(mu_r2s)), 5),
            "combed_ft_mean_r2": round(float(np.mean(ft_r2s)), 5),
        }

    ens_summary = {
        "k562": eval_metrics(y_kte, ens["k562"]),
        "hepg2": eval_metrics(y_hte, ens["hepg2"]),
        "delta_kh": eval_metrics(kh_dy, ens["delta_kh"]),
        "cagi5": summarize_cagi5(ens["cagi5"], cagi5),
        "wtc11_3x_ens": wtc_3x_ens,
    }

    print("\n================ OPTION 1: UPGRADED FOUNDATION (c=176, 173 TFs) SUMMARY ================", flush=True)
    print("Single-Model 3-Seed mean ± std:", json.dumps(single_summary, indent=2), flush=True)
    print(
        f"  3x Foundation173 (c={args.channels}, {n_params//1000}k/model) | "
        f"K562 R2={ens_summary['k562']['test_r2']:.4f} (vs Spec 0.6546, Flag 0.6479) | "
        f"HepG2 R2={ens_summary['hepg2']['test_r2']:.4f} (vs Spec 0.5994, Flag 0.6207) | "
        f"ΔKH R2={ens_summary['delta_kh']['test_r2']:.4f} r={ens_summary['delta_kh']['pearson_r']:.4f} (vs Flag 0.4564/0.6790) | "
        f"CAGI5={ens_summary['cagi5']['all_15341']['r']:.4f} (vs Flag 0.4631) "
        f"m12={ens_summary['cagi5']['mean_12_elements_r']:.4f} (vs 0.4937) "
        f"sig={ens_summary['cagi5']['sig_p1e5']['r']:.4f} (vs 0.5405)",
        flush=True,
    )
    print("  WTC11 3x Ensemble Few-Shot:", json.dumps(wtc_3x_ens), flush=True)

    # GAME Native == Local HTTP verification
    m_gpu = [m.to(device).eval() for m in models_cpu]
    def predict_ens_dna(dna_list: List[str]) -> np.ndarray:
        x7, bio = fast_encode_dna_and_bio(dna_list)
        return np.mean([predict_joint_173(m, x7, bio, 0, device=device) for m in m_gpu], axis=0).astype(np.float64)

    sample_seqs = [s for s, _ in k_te[:32]]
    srv, url = start_local_game_server(predict_ens_dna)
    try:
        http_fn = make_http_game_client(url)
        nat_y = predict_ens_dna(sample_seqs)
        http_y = http_fn(sample_seqs)
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-12, f"GAME mismatch: {max_diff}"
        print(f"[GAME PASS] 3x JointCondStatMech173TF Native == HTTP (max_abs_diff={max_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    out_json = args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    out_json.write_text(
        json.dumps(
            {
                "config": cfg_dict | {"seeds": seeds, "params_per_model": n_params, "device": str(device)},
                "locked_references": {
                    "3x_single_cell_specialists_986k": {"k562_r2": 0.6546, "hepg2_r2": 0.5994, "delta_kh_r2": 0.3221, "delta_kh_r": 0.5961, "cagi5_all_r": 0.4405, "cagi5_m12_r": 0.4836, "cagi5_sig_r": 0.5233},
                    "3x_pure_legnet_c128": {"k562_r2": 0.6440, "hepg2_r2": 0.6133, "delta_kh_r2": 0.4369, "delta_kh_r": 0.6635, "cagi5_all_r": 0.4367, "cagi5_m12_r": 0.4724, "cagi5_sig_r": 0.5260},
                    "3x_flagship_statmech_160tf_c128": {"k562_r2": 0.6479, "hepg2_r2": 0.6207, "delta_kh_r2": 0.4564, "delta_kh_r": 0.6790, "cagi5_all_r": 0.4631, "cagi5_m12_r": 0.4937, "cagi5_sig_r": 0.5405, "wtc11_mu_single": [0.4945, 0.5147, 0.5393]},
                },
                "single_model_3seed_summary": single_summary,
                "homogeneous_3seed_ensemble": ens_summary,
                "per_seed_logs": seed_logs,
                "game_equivalence": {"max_abs_diff": max_diff},
            },
            indent=2,
        )
    )
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
