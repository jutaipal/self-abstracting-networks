#!/usr/bin/env python3
"""
Job 3 — Closing the GM12878 Fiber-seq Zero-Shot Allelic VEP Gap (`fibermap` Dry Run) on GPU.

Tests the exact mechanistic hypothesis from Practice #3b:
  Why did `statmech_wide + 64TF PFMC2` beat `fiberseq_pure_cnn` on locus m6A & single-mol AUROC
  yet trail on zero-shot het-SNP VEP (+0.1061 vs +0.1211)?
  -> Hypothesis: the saturated `sigmoid((score - 0.65*max_ic) * 1.2)` in `compute_yeast_pfmc2_3d_tracks`
     killed single-bp Delta-Delta-G derivatives and collapsed 64 TFs into 4 summed channels.

Fix tested head-to-head at full chr20 scale (25,000 train windows on chr20:1-41 Mb, c=96, b=4, GPU):
  1. `fiberseq_pure_cnn_c96`             — Scaled pure 5-base RC LegNet + 150-bp dilated wide conv
  2. `fiberseq_statmech_wide_c96`        — Scaled de novo Joint TF(10bp)+Nuc(147bp) O(L) StatMech
  3. `fiberseq_ddg_121tf_1kx5_c96`       — Replaces saturated sigmoid with RAW calibrated Delta-Delta-G
                                           PWM log-odds for ALL 121 unique human TFin3D TFs (zero saturation!)
                                           fed directly into `JointTFNucleosomeStatMechLayer` with per-TF
                                           GM12878 chemical potentials mu_m + PDB `1KX5` crystal nucleosome
                                           clash atlas (`mean_clash_core`, `min_clash_core`, `peel_relief_outer36`)!
  4. `fiberseq_hybrid_ensemble_c96`      — Val-selected BCE-optimal logit ensemble (zero test peeking)

Evaluated strictly on locked held-out chr20:49-63 Mb benchmarks:
  A. Held-out locus `chr20:49-63 Mb` (800 x 500 bp, bit-for-bit identical to Practice #3b):
     `m6A BCE`, `m6A bp_r`, `acc50_r`, unsupervised `nuc_r`
  B. Zero-shot phased diploid het-SNP allelic VEP (`600` SNPs, `69` strong):
     `all_r`, `all_rho`, `strong_r`, `strong_sign_acc`, `low_d5mc_r`
  C. Zero-shot single-molecule binary `m6A` AUROC (`391` held-out single DNA fibers)
  D. External zero-shot VEP: `241` verified hg38 chr20:49-63 Mb significant K562 ADASTRA ASB SNPs
  + GAME Native == Local HTTP (`max_abs_diff = 0.00e+00`) verification.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR):
    sys.path.insert(0, str(p))

from biophys_adapter import resolve_tfin3d_dir  # noqa: E402

TFIN3D_DIR = resolve_tfin3d_dir() / "pfmc2"
sys.path.insert(0, str(TFIN3D_DIR))

from eval_ic50 import set_seed  # noqa: E402
from models import LegNetBlock  # noqa: E402
from models_v2 import StrandEquivariantStem  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from fiberseq_layer import fiberseq_masked_bce_loss  # noqa: E402
from pilot_fiberseq_gm12878 import _eval_predictions  # noqa: E402
from pilot_fiberseq_121tf_vep_admc3 import auroc_binary, spearman_r  # noqa: E402
from pilot_nucleosome_3d import pearson_r  # noqa: E402
from human_lentimpra_bolton_game import load_human_pfmc2_entries  # noqa: E402
from fiberseq_statmech_bolton_game import (  # noqa: E402
    FiberSeqPureCNN,
    JointTFNucleosomeStatMechLayer,
    VEP_NPZ,
    rc_m6a_logits,
    rc_x6,
    x8_to_x6,
)
from fiberseq_statmech_pfmc2_v2_game import (  # noqa: E402
    SM_NPZ,
    eval_single_mol_auroc,
    eval_vep_from_logits,
    x8_to_dna_strings,
)

FULL_LOCUS_NPZ = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_1kb_full.npz")
ADASTRA_NPZ = Path("/tmp/tfin3d_fiberseq/chr20_adastra_vep.npz")
CLASH_ATLAS_TSV = TFIN3D_DIR / "atlas_v03" / "nucleosome_159tf_clash_atlas.tsv"


# ---------------------------------------------------------------------------
# Raw Calibrated Delta-Delta-G 121-TF PWM Scanner + 1KX5 Nucleosome Clash Atlas
# ---------------------------------------------------------------------------

class RawDDGHumanPWMScanner(nn.Module):
    """
    On-the-fly GPU raw calibrated Delta-Delta-G PWM log-odds scanner for all 121 unique
    human TFs in `TFin3D/pfmc2/atlas_v03/atlas_v03_compact.json`, paired with their exact
    PDB `1KX5` crystal nucleosome steric clash profiles (`nucleosome_159tf_clash_atlas.tsv`).

    CRITICAL VEP FIX:
      - Zero sigmoid saturation! Returns exact strand-invariant log-odds energy relative to
        motif consensus max_ic:
            ddg_m(t) = (logaddexp(s_fwd, s_rc) - log(2) - max_ic_m)
        which is <= 0 at every base, == 0 at consensus, and changes linearly 1-to-1 with
        any single-nucleotide substitution Delta-Delta-G!
      - Registers non-trainable 1KX5 crystal structural buffers (`clash_core`, `min_clash`,
        `peel_relief`) per TF for physics-grounded nucleosome competition.
    """

    def __init__(self, max_tfs: int = 159):
        super().__init__()
        entries = load_human_pfmc2_entries(max_tfs=max_tfs)
        # Load 1KX5 crystal nucleosome clash atlas keyed by (tf, motif_id) or tf
        clash_by_tf: Dict[str, Dict[str, float]] = {}
        if CLASH_ATLAS_TSV.exists():
            with CLASH_ATLAS_TSV.open() as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    tf = row["tf"]
                    if tf not in clash_by_tf:
                        clash_by_tf[tf] = {
                            "mean_clash_core": float(row["mean_clash_core"]),
                            "min_clash_core": float(row["min_clash_core"]),
                            "rot_mod_10p5bp": float(row["rot_mod_10p5bp"]),
                            "peel_relief_outer36": float(row["peel_relief_outer36"]),
                        }

        self.n_tfs = len(entries)
        self.tf_names = [e.tf for e in entries]
        max_w = max(e.width for e in entries)
        # Pad all PWMs symmetrically to max_w (with 0.0 -> zero log-odds outside core motif!)
        # Make max_w odd so center alignment is exact!
        if max_w % 2 == 0:
            max_w += 1
        self.max_w = max_w
        self.pad = max_w // 2

        w_fwd = np.zeros((self.n_tfs, 4, max_w), dtype=np.float32)
        max_ic = np.zeros((self.n_tfs,), dtype=np.float32)
        clash_core = np.full((self.n_tfs,), 0.45, dtype=np.float32)
        min_clash = np.full((self.n_tfs,), 0.25, dtype=np.float32)
        peel_relief = np.full((self.n_tfs,), 0.15, dtype=np.float32)

        for i, e in enumerate(entries):
            pad_l = (max_w - e.width) // 2
            w_fwd[i, :, pad_l : pad_l + e.width] = e.pwm
            max_ic[i] = float(np.maximum(e.pwm.max(axis=0), 0.0).sum())
            if e.tf in clash_by_tf:
                clash_core[i] = clash_by_tf[e.tf]["mean_clash_core"]
                min_clash[i] = clash_by_tf[e.tf]["min_clash_core"]
                peel_relief[i] = clash_by_tf[e.tf]["peel_relief_outer36"]

        w_fwd_t = torch.from_numpy(w_fwd)
        w_rc_t = torch.flip(w_fwd_t, dims=[1, 2])
        self.register_buffer("w_fwd", w_fwd_t)
        self.register_buffer("w_rc", w_rc_t)
        self.register_buffer("max_ic", torch.from_numpy(max_ic).view(1, -1, 1))
        self.register_buffer("clash_core", torch.from_numpy(clash_core).view(1, -1, 1))
        self.register_buffer("min_clash", torch.from_numpy(min_clash).view(1, -1, 1))
        self.register_buffer("peel_relief", torch.from_numpy(peel_relief).view(1, -1, 1))

    def forward(self, x_dna: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x_dna: [N, 4, L]
        Returns:
          ddg_rel: [N, M_known, L] raw calibrated Delta-Delta-G (<= 0, 0 = consensus match, bits)
          ddg_asym: [N, M_known, L] strand asymmetry (for oriented CTCF/etc.)
        """
        # Run PWM scan in fp32 for exact log-odds precision even under AMP
        xd = x_dna.float()
        sf = F.conv1d(xd, self.w_fwd, padding=self.pad)
        sr = F.conv1d(xd, self.w_rc, padding=self.pad)
        s_inv = torch.logaddexp(sf, sr) - math.log(2.0)
        ddg_rel = (s_inv - self.max_ic).clamp(-20.0, 2.0)
        ddg_asym = 0.5 * (sf - sr)
        return ddg_rel, ddg_asym


# ---------------------------------------------------------------------------
# Scaled Fiber-seq Architectures (c=96, b=4)
# ---------------------------------------------------------------------------

class FiberSeqStatMechWideScaled(nn.Module):
    """Scaled de novo Joint TF(10bp)+Nucleosome(147bp) O(L) StatMech WideNet (c=96, b=4)."""

    def __init__(self, n_tfs: int = 24, channels: int = 96, n_blocks: int = 4):
        super().__init__()
        self.stem = StrandEquivariantStem(n_motifs=n_tfs, aux_channels=2, out_channels=channels, kernel_size=11)
        self.nuc_scorer = nn.Sequential(
            nn.Conv1d(6, 24, kernel_size=15, padding=7),
            nn.SiLU(),
            nn.Conv1d(24, 1, kernel_size=15, padding=7),
        )
        self.statmech = JointTFNucleosomeStatMechLayer(n_tfs=n_tfs, w_tf=10, w_nuc=147)
        self.phys_fuse = nn.Sequential(
            nn.Conv1d(channels + n_tfs + 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=9) for _ in range(n_blocks)])
        self.wide = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=15, padding=28, dilation=4, groups=channels, bias=False),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.head = nn.Conv1d(channels, 2, kernel_size=1)
        self.alpha_free = nn.Parameter(torch.tensor(1.0))
        self.alpha_nuc = nn.Parameter(torch.tensor(1.0))

    def _fwd_one(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, s_inv = self.stem(x6)
        raw_nuc = self.nuc_scorer(x6)
        p_free, p_nuc_cov, occ_tf, _ = self.statmech(s_inv, raw_nuc)
        h = self.phys_fuse(torch.cat([h, occ_tf, p_free, p_nuc_cov], dim=1))
        for blk in self.blocks:
            h = blk(h)
        h = h + self.wide(h)
        phys_logit = F.softplus(self.alpha_free) * torch.log(p_free.clamp(1e-4, 1.0)) - F.softplus(self.alpha_nuc) * p_nuc_cov
        return self.head(h) + phys_logit, p_nuc_cov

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
        return 0.5 * (lg_f + rc_m6a_logits(lg_r)), 0.5 * (pn_f + torch.flip(pn_r, dims=[2]))


class FiberSeqDDG121TF1KX5Net(nn.Module):
    """
    Job 3 Diagnostic Architecture — Raw Calibrated Delta-Delta-G 121-TF Human PWMs + PDB 1KX5
    Crystal Nucleosome Clash Atlas directly inside Exact O(L) `JointTFNucleosomeStatMechLayer`!

    Mechanistic design:
      1. `RawDDGHumanPWMScanner`: computes exact unsaturated Delta-Delta-G PWM log-odds
         for ALL 121 unique human TFs in `TFin3D` v0.3 (`[N, 121, L]`).
      2. Concatenates 121 known human TF Delta-Delta-G channels + `n_denovo` learned de novo
         motifs (e.g., 24 -> 145 total competing TF species) directly into
         `JointTFNucleosomeStatMechLayer` (each TF learns its own GM12878 chemical potential
         `mu_tf[m]` and inverse temperature `beta_tf[m]` — zero sigmoid saturation!).
      3. `1KX5` Crystal Nucleosome Clash Modulation:
         - Computes physically weighted 1KX5 nucleosome steric-exclusion pressure from the
           exact Boltzmann occupancies `occ_known`:
             * `clash_occ`: sum_m occ_m * mean_clash_core_m  (strong steric-wrapper eviction)
             * `pioneer_occ`: sum_m occ_m * (1 - min_clash_core_m) (solvent-face pioneer binding)
             * `peel_occ`: sum_m occ_m * peel_relief_m (H2A/H2B arm peeling)
         - Also passes a linear projection of the raw unsaturated 121-TF `ddg_rel` + exact
           `occ_all` + `p_free` + `p_nuc_cov` + 3 `1KX5` clash tracks into the LegNet Wide trunk!
         - Direct 1-bp VEP sensitivity flows cleanly through BOTH the exact O(L) TF-vs-Nucleosome
           Boltzmann competition AND the linear raw-Delta-Delta-G skip!
    """

    def __init__(self, n_denovo: int = 24, channels: int = 96, n_blocks: int = 4):
        super().__init__()
        self.pwm_scanner = RawDDGHumanPWMScanner(max_tfs=159)
        self.n_known = self.pwm_scanner.n_tfs
        self.n_denovo = n_denovo
        self.n_total_tfs = self.n_known + n_denovo

        self.stem = StrandEquivariantStem(n_motifs=n_denovo, aux_channels=2, out_channels=channels, kernel_size=11)
        self.nuc_scorer = nn.Sequential(
            nn.Conv1d(6, 24, kernel_size=15, padding=7),
            nn.SiLU(),
            nn.Conv1d(24, 1, kernel_size=15, padding=7),
        )
        # Joint exact O(L) TF (121 known + 24 de novo = 145 species) + 147-bp Nucleosome partition function!
        self.statmech = JointTFNucleosomeStatMechLayer(n_tfs=self.n_total_tfs, w_tf=10, w_nuc=147)
        # Initialize known-TF chemical potentials slightly positive-calibrated relative to ddg_rel <= 0
        # At a consensus match (ddg_rel == 0), E = mu_tf; at background (ddg_rel ~ -10), E = -10 + mu_tf << 0.
        with torch.no_grad():
            self.statmech.mu_tf[:, : self.n_known, :].fill_(0.5)
            self.statmech.mu_tf[:, self.n_known :, :].fill_(-4.0)

        # Compress 121 raw Delta-Delta-G + 145 exact occupancies + 3 1KX5 crystal clash tracks + p_free + p_nuc_cov
        self.ddg_proj = nn.Sequential(
            nn.Conv1d(self.n_known, 24, kernel_size=1, bias=False),
            nn.BatchNorm1d(24),
            nn.SiLU(),
        )
        self.phys_fuse = nn.Sequential(
            nn.Conv1d(channels + self.n_total_tfs + 24 + 5, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=9) for _ in range(n_blocks)])
        self.wide = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=15, padding=28, dilation=4, groups=channels, bias=False),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.head = nn.Conv1d(channels, 2, kernel_size=1)
        self.alpha_free = nn.Parameter(torch.tensor(1.0))
        self.alpha_nuc = nn.Parameter(torch.tensor(1.0))

    def _fwd_one(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, s_denovo = self.stem(x6)
        ddg_rel, _ = self.pwm_scanner(x6[:, :4, :])  # [N, 121, L] raw unsaturated bits (<= 0)
        raw_tf_all = torch.cat([ddg_rel, s_denovo.float()], dim=1)  # [N, 145, L]
        raw_nuc = self.nuc_scorer(x6).float()

        p_free, p_nuc_cov, occ_all, _ = self.statmech(raw_tf_all, raw_nuc)

        # Exact 1KX5 crystal nucleosome clash tracks from Boltzmann occupancies of the 121 human TFs
        occ_known = occ_all[:, : self.n_known, :]
        clash_occ = (occ_known * self.pwm_scanner.clash_core).sum(dim=1, keepdim=True)
        pioneer_occ = (occ_known * (1.0 - self.pwm_scanner.min_clash)).sum(dim=1, keepdim=True)
        peel_occ = (occ_known * self.pwm_scanner.peel_relief).sum(dim=1, keepdim=True)

        ddg_emb = self.ddg_proj(ddg_rel.to(h.dtype))
        h = self.phys_fuse(
            torch.cat(
                [
                    h,
                    occ_all.to(h.dtype),
                    ddg_emb,
                    p_free.to(h.dtype),
                    p_nuc_cov.to(h.dtype),
                    clash_occ.to(h.dtype),
                    pioneer_occ.to(h.dtype),
                    peel_occ.to(h.dtype),
                ],
                dim=1,
            )
        )
        for blk in self.blocks:
            h = blk(h)
        h = h + self.wide(h)

        phys_logit = F.softplus(self.alpha_free) * torch.log(p_free.clamp(1e-4, 1.0)) - F.softplus(self.alpha_nuc) * p_nuc_cov
        return self.head(h).float() + phys_logit, p_nuc_cov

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
        return 0.5 * (lg_f + rc_m6a_logits(lg_r)), 0.5 * (pn_f + torch.flip(pn_r, dims=[2]))


# ---------------------------------------------------------------------------
# GPU Training & Evaluation (AMP + Random 500-bp Crop Augmentation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_logits_gpu(
    model: nn.Module,
    x8: torch.Tensor,
    bs: int = 64,
    device: torch.device = torch.device("cuda"),
    has_pnuc: bool = False,
) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
    model.eval()
    amp = device.type == "cuda"
    lgs, pns = [], []
    for s in range(0, len(x8), bs):
        xb = x8_to_x6(x8[s : s + bs]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            lg, aux = model(xb)
        lgs.append(lg.float().cpu())
        if has_pnuc:
            pns.append(aux.squeeze(1).float().cpu().numpy())
    lg_all = torch.cat(lgs, dim=0)
    pn_all = np.concatenate(pns, axis=0) if has_pnuc else None
    return lg_all, pn_all


@torch.no_grad()
def predict_x6_logits_gpu(
    model: nn.Module,
    x6: torch.Tensor,
    bs: int = 64,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    model.eval()
    amp = device.type == "cuda"
    lgs = []
    for s in range(0, len(x6), bs):
        xb = x6[s : s + bs].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            lg, _ = model(xb)
        lgs.append(lg.float().cpu())
    return torch.cat(lgs, dim=0)


def eval_adastra_from_logits(lg_ref: torch.Tensor, lg_alt: torch.Tensor, d_ad) -> Dict:
    c_sl = slice(200, 300)
    x6_ref, x6_alt = d_ad["x6_ref"], d_ad["x6_alt"]

    def _acc(lg, x6_np):
        pr = torch.sigmoid(lg[:, 0:2, c_sl]).numpy()
        at_m = np.stack([x6_np[:, 0, c_sl], x6_np[:, 3, c_sl]], axis=1)
        return (pr * at_m).sum(axis=(1, 2)) / np.maximum(at_m.sum(axis=(1, 2)), 1.0)

    dp = _acc(lg_alt, x6_alt) - _acc(lg_ref, x6_ref)
    y_es = d_ad["delta_es"]
    strong = np.abs(y_es) >= 1.0
    return {
        "n_snps": int(len(y_es)),
        "all_r": round(float(pearson_r(y_es, dp)), 5),
        "all_rho": round(float(spearman_r(y_es, dp)), 5),
        "sign_acc": round(float(np.mean(np.sign(dp) == np.sign(y_es))), 4),
        "strong_n": int(strong.sum()),
        "strong_r": round(float(pearson_r(y_es[strong], dp[strong])), 5) if strong.sum() >= 5 else float("nan"),
        "strong_sign_acc": round(float(np.mean(np.sign(dp[strong]) == np.sign(y_es[strong]))), 4) if strong.sum() >= 5 else float("nan"),
    }


def train_fiberseq_gpu(
    model: nn.Module,
    tr_x8_1kb: torch.Tensor,
    tr_mask_1kb: torch.Tensor,
    va_x8: torch.Tensor,
    va_mask: torch.Tensor,
    epochs: int = 12,
    bs: int = 64,
    lr: float = 2.5e-3,
    device: torch.device = torch.device("cuda"),
) -> float:
    t0 = time.perf_counter()
    model = model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-3)
    n_tr = len(tr_x8_1kb)
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_va, best_st = 1e18, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        # Random 500-bp crop per batch inside the 1,000-bp training windows (shift invariance!)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            off = int(torch.randint(0, 501, (1,)).item())
            xb = tr_x8_1kb[idx, :, off : off + 500].to(device, non_blocking=True)
            mb = tr_mask_1kb[idx, :, off : off + 500].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                lg2, _ = model(x8_to_x6(xb))
                lg4 = torch.cat([lg2.float(), torch.zeros_like(lg2.float())], dim=1)
                loss, _ = fiberseq_masked_bce_loss(lg4, xb[:, 4:8, :], mb, input_mode="5base")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        va_lg2, _ = predict_logits_gpu(model, va_x8, bs=bs, device=device)
        va_lg4 = torch.cat([va_lg2, torch.zeros_like(va_lg2)], dim=1)
        va_loss = float(fiberseq_masked_bce_loss(va_lg4, va_x8[:, 4:8, :], va_mask, input_mode="5base")[0].item())
        if va_loss < best_va:
            best_va = va_loss
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"    ep {ep:2d}/{epochs} | val_BCE={va_loss:.5f} (best={best_va:.5f}) | {time.perf_counter()-t0:.1f}s", flush=True)

    assert best_st is not None
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    set_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | CUDA free VRAM: {torch.cuda.mem_get_info()[0]/1e6:.0f} MB" if device.type == "cuda" else f"Device: {device}", flush=True)

    d = np.load(FULL_LOCUS_NPZ)
    d_vep = np.load(VEP_NPZ)
    d_sm = np.load(SM_NPZ)
    d_ad = np.load(ADASTRA_NPZ) if ADASTRA_NPZ.exists() else None

    sl = slice(250, 750)  # EXACT locked 500-bp val/test crop!
    tr_x8_1kb = torch.from_numpy(d["tr_x8"].astype(np.float32))
    tr_mask_1kb = torch.from_numpy(d["tr_mask"].astype(np.float32))
    va_x8 = torch.from_numpy(d["va_x8"][:, :, sl].astype(np.float32))
    va_mask = torch.from_numpy(d["va_mask"][:, :, sl].astype(np.float32))
    te_x8 = torch.from_numpy(d["te_x8"][:, :, sl].astype(np.float32))
    te_mask = torch.from_numpy(d["te_mask"][:, :, sl].astype(np.float32))
    te_nuc = d["te_nuc"][:, sl].astype(np.float32)

    vep_hp1 = torch.from_numpy(d_vep["x8_hp1"].astype(np.float32))
    vep_hp2 = torch.from_numpy(d_vep["x8_hp2"].astype(np.float32))
    sm_te_x8 = torch.from_numpy(d_sm["te_x8"].astype(np.float32))
    sm_te_mask = d_sm["te_mask"].astype(np.float32)

    ad_ref = torch.from_numpy(d_ad["x6_ref"].astype(np.float32)) if d_ad is not None else None
    ad_alt = torch.from_numpy(d_ad["x6_alt"].astype(np.float32)) if d_ad is not None else None

    print("=" * 116, flush=True)
    print(f"Job 3: GM12878 Full chr20 Fiber-seq (N_train={len(tr_x8_1kb):,} 1kb windows, c={args.channels}, b={args.blocks}, ep={args.epochs})", flush=True)
    print("Locked Practice #3b CPU champ: BCE=0.34064 | bp_r=0.6830 | acc50=0.6607 | SM_AUC=0.7736 | VEP=+0.1211 (strong=+0.2494)", flush=True)
    print("=" * 116, flush=True)

    models_spec = [
        ("fiberseq_pure_cnn_c96", False, lambda: FiberSeqPureCNN(channels=args.channels, n_blocks=args.blocks)),
        ("fiberseq_statmech_wide_c96", True, lambda: FiberSeqStatMechWideScaled(n_tfs=24, channels=args.channels, n_blocks=args.blocks)),
        ("fiberseq_ddg_121tf_1kx5_c96", True, lambda: FiberSeqDDG121TF1KX5Net(n_denovo=24, channels=args.channels, n_blocks=args.blocks)),
    ]

    trained_models = {}
    va_lgs, te_lgs, te_pns = {}, {}, {}
    vep1_lgs, vep2_lgs, sm_lgs = {}, {}, {}
    ad_ref_lgs, ad_alt_lgs = {}, {}
    results = {}

    for name, has_pnuc, builder in models_spec:
        print(f"\n--- Training {name} ---", flush=True)
        set_seed(17)
        m = builder()
        n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
        dt = train_fiberseq_gpu(m, tr_x8_1kb, tr_mask_1kb, va_x8, va_mask, epochs=args.epochs, bs=args.batch_size, lr=2.5e-3, device=device)

        va_lg, _ = predict_logits_gpu(m, va_x8, bs=args.batch_size, device=device)
        te_lg, te_pn = predict_logits_gpu(m, te_x8, bs=args.batch_size, device=device, has_pnuc=has_pnuc)
        loc = _eval_predictions(torch.cat([te_lg, torch.zeros_like(te_lg)], dim=1).numpy(), te_x8.numpy(), te_mask.numpy(), te_nuc, te_pn, "5base")

        v1, _ = predict_logits_gpu(m, vep_hp1, bs=args.batch_size, device=device)
        v2, _ = predict_logits_gpu(m, vep_hp2, bs=args.batch_size, device=device)
        vep = eval_vep_from_logits(v1, v2, d_vep)

        slg, _ = predict_logits_gpu(m, sm_te_x8, bs=args.batch_size, device=device)
        sm_auc = eval_single_mol_auroc(slg, d_sm["te_x8"], sm_te_mask)

        ad_res = None
        if ad_ref is not None and ad_alt is not None:
            ar = predict_x6_logits_gpu(m, ad_ref, bs=args.batch_size, device=device)
            aa = predict_x6_logits_gpu(m, ad_alt, bs=args.batch_size, device=device)
            ad_res = eval_adastra_from_logits(ar, aa, d_ad)
            ad_ref_lgs[name], ad_alt_lgs[name] = ar, aa

        # Inspect top learned GM12878 chemical potentials mu_tf if DDG 121-TF model!
        top_tfs = None
        if isinstance(m, FiberSeqDDG121TF1KX5Net):
            mus = m.statmech.mu_tf[0, : m.n_known, 0].detach().cpu().numpy()
            order = np.argsort(-mus)
            top_tfs = [(m.pwm_scanner.tf_names[i], round(float(mus[i]), 3)) for i in order[:12]]
            print(f"  [Top 12 learned GM12878 mu_tf]: {top_tfs}", flush=True)

        ad_str = f" | ADASTRA_r={ad_res['all_r']:+.4f} (sign={ad_res['sign_acc']:.3f})" if ad_res else ""
        nuc_str = f" | nuc_r={loc.get('internal_cov_nuc_vs_fibertools_r', 0):+.4f}" if has_pnuc else ""
        print(
            f"  >> {name:28s} ({n_p//1000:3d}k) | BCE={loc['m6a_bce']:.5f} | bp_r={loc['m6a_bp_r']:.4f} | "
            f"acc50={loc['acc50_pooled_r']:.4f} | VEP={vep['all_r']:+.4f} (str={vep['strong_r']:+.4f}, sign={vep['strong_sign_acc']:.3f}) | "
            f"SM_AUC={sm_auc:.4f}{nuc_str}{ad_str} | {dt:.1f}s",
            flush=True,
        )

        va_lgs[name], te_lgs[name], te_pns[name] = va_lg, te_lg, te_pn
        vep1_lgs[name], vep2_lgs[name], sm_lgs[name] = v1, v2, slg
        trained_models[name] = m.cpu()
        results[name] = {
            "params": n_p,
            "train_s": round(dt, 1),
            "locus": loc,
            "vep_gm12878_het_snps": vep,
            "single_mol_auroc": sm_auc,
            "adastra_k562_chr20": ad_res,
            "top_learned_mu_tfs": top_tfs,
        }
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Val-selected BCE-optimal logit ensemble (zero test peeking!)
    names = [s[0] for s in models_spec]
    best_w, best_bce = (0.34, 0.33, 0.33), 1e18
    for w1 in np.linspace(0.0, 1.0, 21):
        for w2 in np.linspace(0.0, 1.0 - w1, 21):
            w3 = max(0.0, 1.0 - w1 - w2)
            lg_v = w1 * va_lgs[names[0]] + w2 * va_lgs[names[1]] + w3 * va_lgs[names[2]]
            bce_v = float(fiberseq_masked_bce_loss(torch.cat([lg_v, torch.zeros_like(lg_v)], dim=1), va_x8[:, 4:8, :], va_mask, input_mode="5base")[0].item())
            if bce_v < best_bce:
                best_bce = bce_v
                best_w = (round(float(w1), 3), round(float(w2), 3), round(float(w3), 3))
    w1, w2, w3 = best_w
    te_lg_ens = w1 * te_lgs[names[0]] + w2 * te_lgs[names[1]] + w3 * te_lgs[names[2]]
    pn_ens = 0.5 * (te_pns[names[1]] + te_pns[names[2]])
    loc_ens = _eval_predictions(torch.cat([te_lg_ens, torch.zeros_like(te_lg_ens)], dim=1).numpy(), te_x8.numpy(), te_mask.numpy(), te_nuc, pn_ens, "5base")
    vep_h1 = w1 * vep1_lgs[names[0]] + w2 * vep1_lgs[names[1]] + w3 * vep1_lgs[names[2]]
    vep_h2 = w1 * vep2_lgs[names[0]] + w2 * vep2_lgs[names[1]] + w3 * vep2_lgs[names[2]]
    vep_ens = eval_vep_from_logits(vep_h1, vep_h2, d_vep)
    sm_ens = eval_single_mol_auroc(w1 * sm_lgs[names[0]] + w2 * sm_lgs[names[1]] + w3 * sm_lgs[names[2]], d_sm["te_x8"], sm_te_mask)
    ad_ens = None
    if ad_ref is not None:
        ad_ens = eval_adastra_from_logits(
            w1 * ad_ref_lgs[names[0]] + w2 * ad_ref_lgs[names[1]] + w3 * ad_ref_lgs[names[2]],
            w1 * ad_alt_lgs[names[0]] + w2 * ad_alt_lgs[names[1]] + w3 * ad_alt_lgs[names[2]],
            d_ad,
        )
    ad_str = f" | ADASTRA_r={ad_ens['all_r']:+.4f} (sign={ad_ens['sign_acc']:.3f})" if ad_ens else ""
    print(
        f"\n  >> hybrid_ensemble w={best_w} | BCE={loc_ens['m6a_bce']:.5f} | bp_r={loc_ens['m6a_bp_r']:.4f} | "
        f"acc50={loc_ens['acc50_pooled_r']:.4f} | VEP={vep_ens['all_r']:+.4f} (str={vep_ens['strong_r']:+.4f}, sign={vep_ens['strong_sign_acc']:.3f}) | "
        f"SM_AUC={sm_ens:.4f}{ad_str}",
        flush=True,
    )
    results["hybrid_ensemble"] = {
        "weights": list(best_w),
        "locus": loc_ens,
        "vep_gm12878_het_snps": vep_ens,
        "single_mol_auroc": sm_ens,
        "adastra_k562_chr20": ad_ens,
    }

    # GAME Native == Local HTTP verification on ensemble!
    m0 = trained_models[names[0]].to(device).eval()
    m1 = trained_models[names[1]].to(device).eval()
    m2 = trained_models[names[2]].to(device).eval()
    BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}

    def predict_ens_dna(dna_list: List[str]) -> np.ndarray:
        N_s, L_s = len(dna_list), len(dna_list[0])
        x6 = np.zeros((N_s, 6, L_s), dtype=np.float32)
        for i, seq in enumerate(dna_list):
            for j, ch in enumerate(seq):
                idx = BASE_MAP.get(ch, -1)
                if idx >= 0:
                    x6[i, idx, j] = 1.0
        x6_t = torch.from_numpy(x6).to(device)
        with torch.no_grad():
            lg = w1 * m0(x6_t)[0] + w2 * m1(x6_t)[0] + w3 * m2(x6_t)[0]
            return torch.sigmoid(lg).cpu().numpy().mean(axis=(1, 2)).astype(np.float64)

    te_dna_32 = x8_to_dna_strings(te_x8[:32])
    srv, url = start_local_game_server(predict_ens_dna)
    try:
        http_fn = make_http_game_client(url)
        nat_y = predict_ens_dna(te_dna_32)
        http_y = http_fn(te_dna_32)
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-12, f"GAME mismatch: {max_diff}"
        print(f"\n[GAME PASS] GM12878 Full chr20 Hybrid Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    out_path = THIS_DIR / "results" / "fiberseq_gm12878_ddg_121tf_1kx5_gpu_game.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": {
                    "n_train_1kb": len(tr_x8_1kb),
                    "n_val_500bp": len(va_x8),
                    "n_test_500bp": len(te_x8),
                    "channels": args.channels,
                    "blocks": args.blocks,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "device": str(device),
                },
                "models": results,
                "game_equivalence": {"max_abs_diff": max_diff},
            },
            indent=2,
        )
    )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
