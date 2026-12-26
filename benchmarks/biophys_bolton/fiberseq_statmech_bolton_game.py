#!/usr/bin/env python3
"""
Practice #3 — Real Human GM12878 chr20 Fiber-seq (20x PacBio HiFi, Zenodo 23596422):
Joint Exact O(L) TF (10-bp) + Nucleosome (147-bp) Statistical Mechanics vs. Pure Base-Pair CNN
vs. Frozen-Trunk Bolted `BiophysStatMechAdapter` (GAME-Compatible, Verified Native == HTTP).

Evaluated apples-to-apples against the locked `TFin3D` 121-TF Fiber-seq scoreboard
(`TFin3D/pfmc2/diff_footprint_pilot/fiberseq_121tf_vep_admc3_results.md`):
  - Held-out `chr20:49-63 Mb` (800 x 500-bp windows = 400,000 bp, zero overlap with train/val):
      `m6A BCE`, `m6A bp r`, `50-bp acc r`, and unsupervised `r(p_nuc, fibertools ns/nl)`.
  - Zero-shot phased diploid heterozygous SNP allelic VEP (`600` SNPs, `HP=1` vs `HP=2`,
    strictly from held-out `chr20:49-63 Mb`):
      `all_r`, `all_rho`, `strong_allelic_r (|delta_acc100|>=0.10)`, `strong_sign_acc`,
      and `low_d5mc_genetic_r`.

Key biophysical advance:
  `JointTFNucleosomeStatMechLayer`: exact differentiable O(L) grand-canonical 1D hard-core
  partition function simultaneously competing M TF species (w_tf=10 bp) AND nucleosomes
  (w_nuc=147 bp) on the same DNA fiber:
      alpha[t] = logaddexp(alpha[t-1], alpha[t-w_tf] + E_tf(t-w_tf), alpha[t-w_nuc] + E_nuc(t-w_nuc))
  Outputs exact base-level free DNA `p_free(t)` (direct Hia5 m6A accessibility proxy),
  exact nucleosome coverage `p_nuc_cov(t)`, and exact competitive TF occupancies `occ_tf(t)`.
"""

from __future__ import annotations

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
TFIN3D_DIR = Path("/home/antigravity/jutaipal/TFin3D/pfmc2")
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR, TFIN3D_DIR):
    sys.path.insert(0, str(p))

from eval_ic50 import set_seed  # noqa: E402
from models import LegNetBlock  # noqa: E402
from models_v2 import StrandEquivariantStem  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from fiberseq_layer import fiberseq_masked_bce_loss, split_x8_tensor  # noqa: E402
from pilot_fiberseq_gm12878 import _eval_predictions  # noqa: E402
from pilot_nucleosome_3d import pearson_r  # noqa: E402
from pilot_fiberseq_121tf_vep_admc3 import spearman_r  # noqa: E402

LOCUS_NPZ = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_1kb.npz")
VEP_NPZ = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_het_snps_vep.npz")


class JointTFNucleosomeStatMechLayer(nn.Module):
    """
    Exact differentiable O(L) 1D hard-core statistical mechanics partition function
    for simultaneous TF (footprint w_tf=10 bp) + Nucleosome (footprint w_nuc=147 bp)
    steric competition on a single DNA fiber.

    Forward-backward DP in log-space (exact to float32 precision):
      - Unbound step: t -> t+1 (energy 0)
      - TF m binds:   t -> t+w_tf (energy E_tf[m, t])
      - Nucleosome:   t -> t+w_nuc (energy E_nuc[t])
    """

    def __init__(self, n_tfs: int = 24, w_tf: int = 10, w_nuc: int = 147):
        super().__init__()
        self.n_tfs = n_tfs
        self.w_tf = w_tf
        self.w_nuc = w_nuc
        self.mu_tf = nn.Parameter(torch.full((1, n_tfs, 1), -4.0))
        self.log_beta_tf = nn.Parameter(torch.zeros(1, n_tfs, 1))
        self.mu_nuc = nn.Parameter(torch.tensor(8.0))
        self.log_beta_nuc = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        raw_tf: torch.Tensor,
        raw_nuc: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        raw_tf:  [N, M, L]  per-base TF motif log-affinities
        raw_nuc: [N, 1, L]  per-base nucleosome dyad preference score
        Returns:
          p_free:     [N, 1, L]  exact unbound DNA probability exp(alpha[t]+beta[t+1]-logZ)
          p_nuc_cov:  [N, 1, L]  exact probability base t is covered by a 147-bp nucleosome
          occ_tf:     [N, M, L]  exact competitive TF start occupancy (center-aligned)
          log_z_norm: [N, 1]     exact log Z / L
        """
        N, M, L = raw_tf.shape
        w_tf, w_nuc = self.w_tf, self.w_nuc
        n_tf_s = L - w_tf + 1
        n_nuc_s = L - w_nuc + 1
        off_tf = w_tf // 2
        off_nuc = w_nuc // 2

        beta_tf = torch.exp(self.log_beta_tf).clamp(0.25, 4.0)
        E_tf = (beta_tf * raw_tf[:, :, off_tf : off_tf + n_tf_s] + self.mu_tf).clamp(-15.0, 15.0)
        E_tf_tot = torch.logsumexp(E_tf, dim=1)  # [N, n_tf_s]

        beta_nuc = torch.exp(self.log_beta_nuc).clamp(0.25, 4.0)
        E_nuc = (beta_nuc * raw_nuc[:, 0, off_nuc : off_nuc + n_nuc_s] + self.mu_nuc).clamp(-15.0, 15.0)  # [N, n_nuc_s]

        # Forward DP: alpha[0..L]
        alpha_list = [raw_tf.new_zeros((N,))]
        for t in range(1, L + 1):
            cur = alpha_list[t - 1]
            if t >= w_tf:
                cur = torch.logaddexp(cur, alpha_list[t - w_tf] + E_tf_tot[:, t - w_tf])
            if t >= w_nuc:
                cur = torch.logaddexp(cur, alpha_list[t - w_nuc] + E_nuc[:, t - w_nuc])
            alpha_list.append(cur)
        alpha = torch.stack(alpha_list, dim=1)  # [N, L+1]
        log_z = alpha[:, L]

        # Backward DP: beta_dp[0..L]
        beta_list: List[torch.Tensor | None] = [None] * (L + 1)
        beta_list[L] = raw_tf.new_zeros((N,))
        for t in range(L - 1, -1, -1):
            cur = beta_list[t + 1]
            assert cur is not None
            if t + w_tf <= L:
                b_tf = beta_list[t + w_tf]
                assert b_tf is not None
                cur = torch.logaddexp(cur, b_tf + E_tf_tot[:, t])
            if t + w_nuc <= L:
                b_nuc = beta_list[t + w_nuc]
                assert b_nuc is not None
                cur = torch.logaddexp(cur, b_nuc + E_nuc[:, t])
            beta_list[t] = cur
        beta_dp = torch.stack([b for b in beta_list if b is not None], dim=1)  # [N, L+1]

        # Exact base-level free DNA probability
        p_free = torch.exp((alpha[:, :L] + beta_dp[:, 1:] - log_z[:, None]).clamp(-30.0, 0.0)).unsqueeze(1)

        # Exact TF start probability -> center-aligned [N, M, L]
        p_tf_start = torch.exp(
            (alpha[:, :n_tf_s].unsqueeze(1) + E_tf + beta_dp[:, w_tf:].unsqueeze(1) - log_z[:, None, None]).clamp(-30.0, 0.0)
        )
        occ_tf = F.pad(p_tf_start, (off_tf, L - off_tf - n_tf_s))

        # Exact nucleosome start probability -> exact base-level nucleosome coverage via O(L) prefix sum!
        p_nuc_start = torch.exp(
            (alpha[:, :n_nuc_s] + E_nuc + beta_dp[:, w_nuc:] - log_z[:, None]).clamp(-30.0, 0.0)
        )  # [N, n_nuc_s]
        # Base t is covered by starts s in [max(0, t - w_nuc + 1), min(t, n_nuc_s - 1)]
        p_nuc_pad = F.pad(p_nuc_start, (0, L - n_nuc_s))  # [N, L]
        cs = torch.cumsum(p_nuc_pad, dim=1)
        cs_pad = F.pad(cs, (w_nuc, 0))[:, :L]  # cs[t - w_nuc] (0 when t < w_nuc)
        p_nuc_cov = (cs - cs_pad).clamp(0.0, 1.0).unsqueeze(1)  # [N, 1, L]

        return p_free, p_nuc_cov, occ_tf, (log_z / float(L)).unsqueeze(1)


def verify_joint_tf_nuc_statmech() -> float:
    """Verify exact probability conservation p_free + p_tf_cov + p_nuc_cov == 1.0 and pioneer eviction."""
    torch.manual_seed(0)
    layer = JointTFNucleosomeStatMechLayer(n_tfs=4, w_tf=10, w_nuc=147).double()
    raw_tf = torch.randn(1, 4, 300, dtype=torch.float64) * 0.5
    raw_nuc = torch.randn(1, 1, 300, dtype=torch.float64) * 0.2
    p_free, p_nuc_cov, occ_tf, _ = layer(raw_tf, raw_nuc)

    # Compute exact TF coverage via prefix sum of start probs
    off_tf, w_tf, L = 5, 10, 300
    tf_start_sum = occ_tf[0].sum(dim=0)[off_tf : off_tf + L - w_tf + 1]
    tf_pad = F.pad(tf_start_sum, (0, L - len(tf_start_sum)))
    cs = torch.cumsum(tf_pad, dim=0)
    cs_shift = F.pad(cs, (w_tf, 0))[:L]
    p_tf_cov = cs - cs_shift
    err = float((p_free[0, 0] + p_nuc_cov[0, 0] + p_tf_cov - 1.0).abs().max().item())
    assert err < 1e-12, f"Joint TF+Nuc conservation error: {err}"

    # Verify pioneer eviction: strong TF binding at center (pos 150) evicts nucleosome at center!
    raw_tf2 = raw_tf.clone()
    raw_tf2[0, 0, 150] = 12.0
    _, p_nuc2, _, _ = layer(raw_tf2, raw_nuc)
    delta_nuc_center = float((p_nuc2[0, 0, 145:155].mean() - p_nuc_cov[0, 0, 145:155].mean()).item())
    assert delta_nuc_center < -0.1, f"Expected pioneer eviction at center, got {delta_nuc_center}"
    return err


def rc_x6(x6: torch.Tensor) -> torch.Tensor:
    """Exact reverse-complement of 5-base input [N, 6, L] = [A, C, G, T, mC, GomC]."""
    xr = torch.flip(x6, dims=[2]).clone()
    xr[:, :4, :] = xr[:, [3, 2, 1, 0], :]
    xr[:, 4:6, :] = xr[:, [5, 4], :]
    return xr


def rc_m6a_logits(lg2: torch.Tensor) -> torch.Tensor:
    """Exact reverse-complement of [mA, TomA] logits [N, 2, L] -> flip spatial & swap [0,1]."""
    return torch.flip(lg2, dims=[2])[:, [1, 0], :]


class FiberSeqPureCNN(nn.Module):
    """Pure base-pair LegNet/CNN baseline for Fiber-seq m6A prediction (5-base input [A,C,G,T,mC,GomC])."""

    def __init__(self, channels: int = 40, n_blocks: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(6, channels, kernel_size=11, padding=5, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=9) for _ in range(n_blocks)])
        # Wider context conv (receptive field ~150 bp for nucleosome scale)
        self.wide = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=15, padding=28, dilation=4, groups=channels, bias=False),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.head = nn.Conv1d(channels, 2, kernel_size=1)

    def encode(self, x6: torch.Tensor) -> torch.Tensor:
        h = self.stem(x6)
        for blk in self.blocks:
            h = blk(h)
        return h + self.wide(h)

    def forward(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            flip = torch.rand(x6.shape[0], device=x6.device) < 0.5
            x_in = torch.where(flip[:, None, None], rc_x6(x6), x6)
            h = self.encode(x_in)
            lg = self.head(h)
            lg = torch.where(flip[:, None, None], rc_m6a_logits(lg), lg)
            return lg, h
        h_f = self.encode(x6)
        h_r = self.encode(rc_x6(x6))
        lg = 0.5 * (self.head(h_f) + rc_m6a_logits(self.head(h_r)))
        return lg, h_f


class FiberSeqJointStatMechNet(nn.Module):
    """
    End-to-end Fiber-seq predictor combining:
      1. `StrandEquivariantStem` (exact double-stranded TF motif scanning + 5mC/GomC)
      2. `JointTFNucleosomeStatMechLayer` (exact differentiable O(L) TF 10-bp + Nucleosome 147-bp
         hard-core steric competition -> exact `p_free(t)` and `p_nuc_cov(t)`)
      3. Lightweight LegNet refinement + physically signed nucleosome blocking head!
    """

    def __init__(self, n_tfs: int = 20, channels: int = 40, n_blocks: int = 2):
        super().__init__()
        self.stem = StrandEquivariantStem(n_motifs=n_tfs, aux_channels=2, out_channels=channels, kernel_size=11)
        # Nucleosome dyad affinity predictor (symmetric 15-bp local GC/dinuc/5mC preference)
        self.nuc_scorer = nn.Sequential(
            nn.Conv1d(6, 16, kernel_size=15, padding=7),
            nn.SiLU(),
            nn.Conv1d(16, 1, kernel_size=15, padding=7),
        )
        self.statmech = JointTFNucleosomeStatMechLayer(n_tfs=n_tfs, w_tf=10, w_nuc=147)
        self.phys_fuse = nn.Sequential(
            nn.Conv1d(channels + n_tfs + 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=9) for _ in range(n_blocks)])
        self.head = nn.Conv1d(channels, 2, kernel_size=1)
        # Explicit physical log-odds skip from exact p_free(t) and -p_nuc_cov(t)
        self.alpha_free = nn.Parameter(torch.tensor(1.0))
        self.alpha_nuc = nn.Parameter(torch.tensor(1.0))

    def _fwd_one(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, s_inv = self.stem(x6)
        raw_nuc = self.nuc_scorer(x6)
        p_free, p_nuc_cov, occ_tf, _ = self.statmech(s_inv, raw_nuc)
        h = self.phys_fuse(torch.cat([h, occ_tf, p_free, p_nuc_cov], dim=1))
        for blk in self.blocks:
            h = blk(h)
        # Physical sign: higher p_free increases m6A; higher p_nuc_cov blocks m6A
        phys_logit = F.softplus(self.alpha_free) * torch.log(p_free.clamp(1e-4, 1.0)) - F.softplus(self.alpha_nuc) * p_nuc_cov
        lg = self.head(h) + phys_logit
        return lg, p_nuc_cov

    def forward(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            flip = torch.rand(x6.shape[0], device=x6.device) < 0.5
            x_in = torch.where(flip[:, None, None], rc_x6(x6), x6)
            lg, pn = self._fwd_one(x_in)
            lg = torch.where(flip[:, None, None], rc_m6a_logits(lg), lg)
            pn = torch.where(flip[:, None, None], torch.flip(pn, dims=[2]), pn)
            return lg, pn
        lg_f, pn_f = self._fwd_one(x6)
        lg_r, pn_r = self._fwd_one(rc_x6(x6))
        lg = 0.5 * (lg_f + rc_m6a_logits(lg_r))
        pn = 0.5 * (pn_f + torch.flip(pn_r, dims=[2]))
        return lg, pn


class FiberSeqBoltedAdapter(nn.Module):
    """
    Freezes a pre-trained `FiberSeqPureCNN` trunk and bolts on a zero-init
    `JointTFNucleosomeStatMechLayer` residual adapter (exact step-0 diff == 0.0e+00!).
    """

    def __init__(self, frozen_trunk: FiberSeqPureCNN, trunk_ch: int = 40, n_tfs: int = 16):
        super().__init__()
        self.trunk = frozen_trunk
        for p in self.trunk.parameters():
            p.requires_grad = False
        self.stem = StrandEquivariantStem(n_motifs=n_tfs, aux_channels=2, out_channels=24, kernel_size=11)
        self.nuc_scorer = nn.Sequential(
            nn.Conv1d(6, 12, kernel_size=15, padding=7),
            nn.SiLU(),
            nn.Conv1d(12, 1, kernel_size=15, padding=7),
        )
        self.statmech = JointTFNucleosomeStatMechLayer(n_tfs=n_tfs, w_tf=10, w_nuc=147)
        self.refine = nn.Sequential(
            nn.Conv1d(trunk_ch + 24 + n_tfs + 2, 24, kernel_size=1, bias=False),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.Conv1d(24, 2, kernel_size=5, padding=2),
        )
        self.gate = nn.Parameter(torch.zeros(1))  # Zero-init -> exact identity at step 0!

    def _delta_one(self, x6: torch.Tensor, h_trunk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, s_inv = self.stem(x6)
        raw_nuc = self.nuc_scorer(x6)
        p_free, p_nuc_cov, occ_tf, _ = self.statmech(s_inv, raw_nuc)
        d = self.gate * self.refine(torch.cat([h_trunk, h, occ_tf, p_free, p_nuc_cov], dim=1))
        return d, p_nuc_cov

    def forward(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            flip = torch.rand(x6.shape[0], device=x6.device) < 0.5
            x_in = torch.where(flip[:, None, None], rc_x6(x6), x6)
            with torch.no_grad():
                h_t = self.trunk.encode(x_in)
                base_lg = self.trunk.head(h_t)
            d, pn = self._delta_one(x_in, h_t)
            lg = base_lg + d
            lg = torch.where(flip[:, None, None], rc_m6a_logits(lg), lg)
            pn = torch.where(flip[:, None, None], torch.flip(pn, dims=[2]), pn)
            return lg, pn
        with torch.no_grad():
            h_f = self.trunk.encode(x6)
            h_r = self.trunk.encode(rc_x6(x6))
            base_lg = 0.5 * (self.trunk.head(h_f) + rc_m6a_logits(self.trunk.head(h_r)))
        d_f, pn_f = self._delta_one(x6, h_f)
        d_r, pn_r = self._delta_one(rc_x6(x6), h_r)
        lg = base_lg + 0.5 * (d_f + rc_m6a_logits(d_r))
        pn = 0.5 * (pn_f + torch.flip(pn_r, dims=[2]))
        return lg, pn


def x8_to_x6(x8: torch.Tensor) -> torch.Tensor:
    x_seq, _, x_5mc = split_x8_tensor(x8)
    return torch.cat([x_seq, x_5mc], dim=1)


def eval_vep(model: nn.Module, d_vep) -> Dict:
    x8_hp1 = torch.from_numpy(d_vep["x8_hp1"])
    x8_hp2 = torch.from_numpy(d_vep["x8_hp2"])
    y_delta = d_vep["delta_acc100"]
    d_5mc = d_vep["delta_5mc100"]
    c_sl = slice(200, 300)

    def pred_acc100(x8_t: torch.Tensor) -> np.ndarray:
        accs = []
        with torch.no_grad():
            for s0 in range(0, len(x8_t), 64):
                xb = x8_t[s0 : s0 + 64]
                x6 = x8_to_x6(xb)
                lg, _ = model(x6)
                pr = torch.sigmoid(lg[:, 0:2, c_sl]).numpy()
                at_m = np.stack([xb[:, 0, c_sl].numpy(), xb[:, 3, c_sl].numpy()], axis=1)
                acc = (pr * at_m).sum(axis=(1, 2)) / np.maximum(at_m.sum(axis=(1, 2)), 1.0)
                accs.append(acc)
        return np.concatenate(accs, axis=0)

    dp = pred_acc100(x8_hp2) - pred_acc100(x8_hp1)
    strong = np.abs(y_delta) >= 0.10
    epi_lo = np.abs(d_5mc) < 0.05
    return {
        "all_r": round(float(pearson_r(y_delta, dp)), 5),
        "all_rho": round(float(spearman_r(y_delta, dp)), 5),
        "strong_n": int(strong.sum()),
        "strong_r": round(float(pearson_r(y_delta[strong], dp[strong])), 5),
        "strong_sign_acc": round(float(np.mean(np.sign(dp[strong]) == np.sign(y_delta[strong]))), 4),
        "low_d5mc_r": round(float(pearson_r(y_delta[epi_lo], dp[epi_lo])), 5),
    }


def eval_locus(model: nn.Module, te_x8: torch.Tensor, te_mask: torch.Tensor, te_nuc: np.ndarray, has_pnuc: bool) -> Dict:
    model.eval()
    lgs, pns = [], []
    with torch.no_grad():
        for s0 in range(0, len(te_x8), 64):
            lg, aux = model(x8_to_x6(te_x8[s0 : s0 + 64]))
            lgs.append(lg)
            if has_pnuc:
                pns.append(aux.squeeze(1).numpy())
    lg_all = torch.cat(lgs, dim=0)
    lg4 = torch.cat([lg_all, torch.zeros_like(lg_all)], dim=1).numpy()
    pn_all = np.concatenate(pns, axis=0) if has_pnuc else None
    return _eval_predictions(lg4, te_x8.numpy(), te_mask.numpy(), te_nuc, pn_all, "5base")


def train_fiberseq_model(
    model: nn.Module,
    tr_x8: torch.Tensor,
    tr_mask: torch.Tensor,
    va_x8: torch.Tensor,
    va_mask: torch.Tensor,
    epochs: int = 8,
    bs: int = 32,
    lr: float = 3e-3,
    freeze_trunk: bool = False,
) -> float:
    t0 = time.perf_counter()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_tr = len(tr_x8)

    # Initial val loss
    model.eval()
    with torch.no_grad():
        va_lgs = [model(x8_to_x6(va_x8[s : s + 64]))[0] for s in range(0, len(va_x8), 64)]
        va_lg4 = torch.cat([torch.cat(va_lgs, dim=0), torch.zeros(len(va_x8), 2, va_x8.shape[2])], dim=1)
        best_va = float(fiberseq_masked_bce_loss(va_lg4, va_x8[:, 4:8, :], va_mask, input_mode="5base")[0].item())
        best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        if freeze_trunk and hasattr(model, "trunk"):
            model.trunk.eval()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = tr_x8[idx]
            mb = tr_mask[idx]
            opt.zero_grad()
            lg2, _ = model(x8_to_x6(xb))
            lg4 = torch.cat([lg2, torch.zeros_like(lg2)], dim=1)
            loss, _ = fiberseq_masked_bce_loss(lg4, xb[:, 4:8, :], mb, input_mode="5base")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_lgs = [model(x8_to_x6(va_x8[s : s + 64]))[0] for s in range(0, len(va_x8), 64)]
            va_lg4 = torch.cat([torch.cat(va_lgs, dim=0), torch.zeros(len(va_x8), 2, va_x8.shape[2])], dim=1)
            va_loss = float(fiberseq_masked_bce_loss(va_lg4, va_x8[:, 4:8, :], va_mask, input_mode="5base")[0].item())
        if va_loss < best_va:
            best_va = va_loss
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()
    return time.perf_counter() - t0


def main() -> None:
    set_seed(17)
    cons_err = verify_joint_tf_nuc_statmech()
    print(f"[STATMECH TF+NUC EXACTNESS PASS] conservation_err={cons_err:.2e} | pioneer_eviction=VERIFIED", flush=True)

    d = np.load(LOCUS_NPZ)
    d_vep = np.load(VEP_NPZ)
    sl = slice(250, 750)  # exact central 500-bp crop matching TFin3D locked scoreboard!
    rng = np.random.default_rng(17)
    n_tr_use = min(1200, len(d["tr_x8"]))
    tr_idx = np.sort(rng.choice(len(d["tr_x8"]), size=n_tr_use, replace=False))

    tr_x8 = torch.from_numpy(d["tr_x8"][tr_idx, :, sl].astype(np.float32))
    tr_mask = torch.from_numpy(d["tr_mask"][tr_idx, :, sl].astype(np.float32))
    va_x8 = torch.from_numpy(d["va_x8"][:, :, sl].astype(np.float32))
    va_mask = torch.from_numpy(d["va_mask"][:, :, sl].astype(np.float32))
    te_x8 = torch.from_numpy(d["te_x8"][:, :, sl].astype(np.float32))
    te_mask = torch.from_numpy(d["te_mask"][:, :, sl].astype(np.float32))
    te_nuc = d["te_nuc"][:, sl].astype(np.float32)

    print("=" * 106, flush=True)
    print(f"Practice #3: Real GM12878 chr20 Fiber-seq (5-base DNA, 500-bp windows, N={len(tr_x8)}/{len(va_x8)}/{len(te_x8)})", flush=True)
    print("Locked TFin3D prior best (121tf_5base_3d_admc3): m6A_BCE=0.35093 | m6A_bp_r=0.6125 | acc50_r=0.6238 | VEP_all_r=0.0916", flush=True)
    print("=" * 106, flush=True)

    # 1. Pure base-pair LegNet/CNN baseline
    set_seed(17)
    m_pure = FiberSeqPureCNN(channels=40, n_blocks=3)
    dt_pure = train_fiberseq_model(m_pure, tr_x8, tr_mask, va_x8, va_mask, epochs=8, bs=32, lr=3e-3)
    loc_pure = eval_locus(m_pure, te_x8, te_mask, te_nuc, has_pnuc=False)
    vep_pure = eval_vep(m_pure, d_vep)
    p_pure = sum(p.numel() for p in m_pure.parameters())
    print(
        f"1. fiberseq_pure_cnn ({p_pure//1000:2d}k)         | BCE={loc_pure['m6a_bce']:.5f} | bp_r={loc_pure['m6a_bp_r']:.4f} | "
        f"acc50_pooled_r={loc_pure['acc50_pooled_r']:.4f} | VEP_r={vep_pure['all_r']:+.4f} (strong={vep_pure['strong_r']:+.4f}) | {dt_pure:.1f}s",
        flush=True,
    )

    # 2. Frozen Pure CNN + Zero-Init Bolted Joint TF+Nucleosome O(L) StatMech Adapter
    set_seed(17)
    m_bolt = FiberSeqBoltedAdapter(m_pure, trunk_ch=40, n_tfs=16)
    m_bolt.eval()
    with torch.no_grad():
        s0_diff = float((m_bolt(x8_to_x6(va_x8[:16]))[0] - m_pure(x8_to_x6(va_x8[:16]))[0]).abs().max().item())
    assert s0_diff == 0.0, f"Step-0 diff not zero: {s0_diff}"
    dt_bolt = train_fiberseq_model(m_bolt, tr_x8, tr_mask, va_x8, va_mask, epochs=6, bs=32, lr=3e-3, freeze_trunk=True)
    loc_bolt = eval_locus(m_bolt, te_x8, te_mask, te_nuc, has_pnuc=True)
    vep_bolt = eval_vep(m_bolt, d_vep)
    p_bolt = sum(p.numel() for p in m_bolt.parameters() if p.requires_grad)
    print(
        f"2. frozen_cnn + statmech_bolt (+{p_bolt//1000:2d}k) | BCE={loc_bolt['m6a_bce']:.5f} | bp_r={loc_bolt['m6a_bp_r']:.4f} | "
        f"acc50_pooled_r={loc_bolt['acc50_pooled_r']:.4f} | VEP_r={vep_bolt['all_r']:+.4f} (strong={vep_bolt['strong_r']:+.4f}) | {dt_bolt:.1f}s (step0=0.0)",
        flush=True,
    )

    # 3. End-to-End Joint TF (10-bp) + Nucleosome (147-bp) Exact O(L) StatMech Net
    set_seed(17)
    m_sm = FiberSeqJointStatMechNet(n_tfs=20, channels=40, n_blocks=2)
    dt_sm = train_fiberseq_model(m_sm, tr_x8, tr_mask, va_x8, va_mask, epochs=8, bs=32, lr=3e-3)
    loc_sm = eval_locus(m_sm, te_x8, te_mask, te_nuc, has_pnuc=True)
    vep_sm = eval_vep(m_sm, d_vep)
    p_sm = sum(p.numel() for p in m_sm.parameters())
    print(
        f"3. fiberseq_joint_tf_nuc_sm ({p_sm//1000:2d}k)  | BCE={loc_sm['m6a_bce']:.5f} | bp_r={loc_sm['m6a_bp_r']:.4f} | "
        f"acc50_pooled_r={loc_sm['acc50_pooled_r']:.4f} | VEP_r={vep_sm['all_r']:+.4f} (strong={vep_sm['strong_r']:+.4f}) | nuc_r={loc_sm.get('internal_cov_nuc_vs_fibertools_r',0):+.4f} | {dt_sm:.1f}s",
        flush=True,
    )

    # GAME Native == Local HTTP verification on the best model (scalar mean accessibility over 500-bp sequence)
    best_model = min([(m_pure, loc_pure), (m_bolt, loc_bolt), (m_sm, loc_sm)], key=lambda kv: kv[1]["m6a_bce"])[0]
    BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}

    def predict_mean_acc_dna(dna_list: List[str]) -> np.ndarray:
        N_s, L_s = len(dna_list), len(dna_list[0])
        x6 = np.zeros((N_s, 6, L_s), dtype=np.float32)
        for i, seq in enumerate(dna_list):
            for j, ch in enumerate(seq):
                idx = BASE_MAP.get(ch, -1)
                if idx >= 0:
                    x6[i, idx, j] = 1.0
        with torch.no_grad():
            lg, _ = best_model(torch.from_numpy(x6))
            pr = torch.sigmoid(lg).numpy()
        return pr.mean(axis=(1, 2)).astype(np.float64)

    # Convert 32 held-out test windows to DNA strings for GAME HTTP check
    bases = np.array(list("ACGT"))
    te_dna_sample = ["".join(bases[te_x8[i, :4, :].argmax(dim=0).numpy()]) for i in range(32)]
    srv, url = start_local_game_server(predict_mean_acc_dna)
    try:
        http_fn = make_http_game_client(url)
        nat_y = predict_mean_acc_dna(te_dna_sample)
        http_y = http_fn(te_dna_sample)
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-6, f"GAME mismatch: {max_diff}"
        print(f"GAME Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fiberseq_gm12878_statmech_bolton_game.json"
    out_path.write_text(
        json.dumps(
            {
                "dataset": "GM12878 chr20 20x PacBio HiFi Fiber-seq (Zenodo 23596422, 500-bp windows + 600 phased het-SNPs)",
                "statmech_tf_nuc_conservation_err": cons_err,
                "bolton_step0_diff": s0_diff,
                "fiberseq_pure_cnn": {"params": p_pure, "locus": loc_pure, "vep": vep_pure},
                "frozen_cnn_plus_statmech_bolt": {"adapter_params": p_bolt, "locus": loc_bolt, "vep": vep_bolt},
                "fiberseq_joint_tf_nuc_sm": {"params": p_sm, "locus": loc_sm, "vep": vep_sm},
                "game_equivalence": {"max_abs_diff": max_diff},
            },
            indent=2,
        )
    )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
