#!/usr/bin/env python3
"""
Priority 1A (Practice #2) & Priority 2 (Practice #5) Unified GPU Benchmark:
  - Practice #2: Full 3-Cell-Line Human lentiMPRA (Agarwal et al. 2025: HepG2, K562, WTC11,
    plus Joint 3-Cell Differential Delta(K562 - HepG2), strict canonical-RC deduplication,
    official chromosome-disjoint folds 1-8 / 9 / 10).
  - Practice #5: Real Measured Human 1-bp SNV Delta-Expression MPRA VEP (Kircher et al. 2019 /
    CAGI5 saturation mutagenesis across 12 human disease-associated regulatory elements:
      * HepG2 exact cell match: F9, LDLR, LDLR.2, SORT1, SORT1.2, SORT1-flip (7,985 SNVs bc>=10)
      * K562 exact cell match:  PKLR-24h, PKLR-48h (2,748 SNVs bc>=10)
      * Erythroid HEL 92.1.7:   BCL11A, GP1BA, HBB, HBG1 (4,333 SNVs bc>=10)
    100% zero-shot cross-assay evaluation with verified zero canonical sequence overlap!).

Architectures & Watchlist Regularizer Ablations (exact matched c=128, b=4, 12-ep GPU budget):
  1. `human_legnet_pure`            : Locked flagship `PrixFixeLegNetPure` baseline
  2. `statmech_v3_121tf_mono`       : Upgraded v3 backbone pinned to legacy 121-TF mono-PWM atlas
                                      (exact ablation isolating the 160-TF + .admc2 gain!)
  3. `statmech_v3_160tf_admc2`      : Upgraded v3 backbone with 160-TF Tier 1-4 raw DDG prior
                                      (+23 Boltz-2 C2H2 ZFs, GATA1, TAL1) + 1KX5 clash tracks +
                                      ProBound/ENA `.admc2` dinucleotides + learnable L1-gated
                                      `.admc2` de novo stem + DirectBiophysicalSkip (no LayerNorm washout)
  4. `statmech_v3_160tf_cycle0`     : Watchlist Ablation A — adds Cycle-0 Null Silence on
                                      dinucleotide/block-shuffled null 200-bp DNA batches to crush
                                      non-motif flank clutter on 1-bp SNV VEP
  5. `statmech_v3_160tf_sleep`      : Watchlist Ablation B — adds Post-Wake Sleep Physarum
                                      consolidation (final 4 epochs: enc_fast LR 1.65x stem/statmech,
                                      0.35x trunk/head + zero-bias proximal Physarum column-group
                                      shrinkage + waved spatial motif dropout -> sober eval)
  6. `hybrid_val_stacked`           : Val-only NNLS ensemble (zero test & zero Kircher peeking)

Verifies GAME Native == Local HTTP equivalence (`max_abs_diff < 1e-5`) on both Agarwal fold-10
and Kircher 1-bp SNV ref/alt pairs.
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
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

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR):
    sys.path.insert(0, str(p))

from eval_ic50 import set_seed  # noqa: E402
from models import LegNetBlock, PrixFixeLegNetPure  # noqa: E402
from models_v2 import StrandEquivariantStem  # noqa: E402
from practice1_real_yeast_game import pearson_r, spearman_r  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from biophys_adapter import (  # noqa: E402
    ConditionalThermodynamicStericLayer,
    HumanDDGPWMPrior,
    StrandEquivariantADMC2Stem,
    resolve_tfin3d_dir,
)
from human_lentimpra_bolton_game import rc_seq_tensor  # noqa: E402
from human_lentimpra_3cell_gpu_game import (  # noqa: E402
    canon_str,
    eval_metrics,
    fast_encode_dna_and_bio,
    load_cell_canonical,
)

KIRCHER_DIR = Path("/tmp/human_mpra_snv_vep")
KIRCHER_TSV = KIRCHER_DIR / "elements.tsv.gz"
KIRCHER_REFS = KIRCHER_DIR / "kircher2019_ref_seqs.json"
PI = math.pi


# ---------------------------------------------------------------------------
# Upgraded BiophysStatMech v3 Single-Cell & Joint 3-Cell Architectures
# ---------------------------------------------------------------------------

class HumanStatMechV3Net(nn.Module):
    """
    Unified Biophysical Statistical-Mechanics + LegNet Architecture for Human lentiMPRA & 1-bp VEP:
      - Unsaturated raw calibrated Delta-Delta-G human PWM scanner (`v03_121tf` or `v03_160tf`)
        with optional ProBound/ENA `.admc2` dinucleotides and PDB `1KX5` crystal clash buffers
      - De novo `StrandEquivariantADMC2Stem` (or `StrandEquivariantStem` for 121-TF mono ablation)
      - Exact O(L) hard-core steric competition (`ConditionalThermodynamicStericLayer`) over
        ALL `n_known + n_denovo` species (zero sigmoid saturation: 1-bp SNV DDG flows linearly!)
      - `DirectBiophysicalSkip` bypassing LayerNorm: unnormalized `occ_sum`, ProBound non-specific
        affinity floor `log(alpha_ns + occ_sum)`, `1KX5` clash/pioneer/peel summaries, `log_z`, `x_bio`
      - Residual `LegNetBlock` trunk (`c=128, b=4`)
    """

    def __init__(
        self,
        bio_dim: int = 20,
        channels: int = 128,
        n_blocks: int = 4,
        n_denovo: int = 32,
        footprint: int = 8,
        kernel_size: int = 7,
        n_bins: int = 4,
        atlas_version: str = "v03_160tf",
        use_admc2_dinuc: bool = True,
        use_admc2_stem: bool = True,
    ):
        super().__init__()
        self.n_denovo = n_denovo
        self.n_bins = n_bins
        self.use_admc2_stem = use_admc2_stem

        self.ddg_prior = HumanDDGPWMPrior(
            max_tfs=256,
            atlas_version=atlas_version,
            use_admc2_dinuc=use_admc2_dinuc,
        )
        self.n_known = self.ddg_prior.n_tfs
        self.n_total_species = self.n_known + n_denovo

        if use_admc2_stem:
            self.stem = StrandEquivariantADMC2Stem(
                n_motifs=n_denovo,
                aux_channels=3,
                out_channels=channels,
                kernel_size=9,
                dinuc_l1=1e-3,
                dinuc_l2=1e-3,
            )
        else:
            self.stem = StrandEquivariantStem(
                n_motifs=n_denovo,
                aux_channels=3,
                out_channels=channels,
                kernel_size=9,
            )

        self.statmech = ConditionalThermodynamicStericLayer(
            n_species=self.n_total_species,
            footprint=footprint,
        )
        with torch.no_grad():
            self.statmech.mu0[:, : self.n_known, :].fill_(0.5)
            self.statmech.mu0[:, self.n_known :, :].fill_(-3.5)

        self.ddg_proj = nn.Sequential(
            nn.Conv1d(self.n_known, 32, kernel_size=1, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        self.occ_proj = nn.Sequential(
            nn.Conv1d(self.n_total_species + 32 + 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])

        # ProBound non-specific floor parameter log(alpha_ns + occ_sum)
        self.log_alpha_ns = nn.Parameter(torch.full((1, self.n_total_species), -3.0))

        # Direct unnormalized biophysical skip (bypasses LayerNorm washout on extreme SNVs & tails!)
        direct_dim = 2 * self.n_total_species + 5 + bio_dim
        self.direct_skip = nn.Linear(direct_dim, 1)
        nn.init.zeros_(self.direct_skip.weight)
        nn.init.zeros_(self.direct_skip.bias)

        head_in = channels * (n_bins + 1) + direct_dim
        self.head_norm = nn.LayerNorm(head_in)
        self.head = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(channels, 1),
        )

    def _forward_one(
        self,
        x7: torch.Tensor,
        x_bio: torch.Tensor,
        p_drop: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_dna = x7[:, :4, :]
        x_aux = x7[:, 4:, :]

        s_inv, s_asym = self.stem.scan_motifs(x_dna)
        if p_drop > 0.0 and self.training:
            keep = (torch.rand((s_inv.shape[0], s_inv.shape[1], 1), device=s_inv.device) >= p_drop).float()
            mask = keep / (1.0 - p_drop)
            s_inv_eff = s_inv * mask
            s_asym_eff = s_asym * mask
        else:
            s_inv_eff, s_asym_eff = s_inv, s_asym

        h = self.stem.fuse(torch.cat([s_inv_eff, s_asym_eff, x_aux], dim=1))
        ddg_rel = self.ddg_prior(x_dna)  # [N, n_known, L] raw unsaturated bits (<= 0)
        raw_tf = torch.cat([ddg_rel, s_inv_eff.float()], dim=1)
        occ, p_free, log_z = self.statmech(raw_tf)

        occ_known = occ[:, : self.n_known, :]
        clash_occ = (occ_known * self.ddg_prior.clash_core).sum(dim=1, keepdim=True)
        pioneer_occ = (occ_known * (1.0 - self.ddg_prior.min_clash)).sum(dim=1, keepdim=True)
        peel_occ = (occ_known * self.ddg_prior.peel_relief).sum(dim=1, keepdim=True)

        ddg_emb = self.ddg_proj(ddg_rel.to(h.dtype))
        h = h + self.occ_proj(
            torch.cat(
                [
                    occ.to(h.dtype),
                    ddg_emb,
                    p_free.to(h.dtype),
                    clash_occ.to(h.dtype),
                    pioneer_occ.to(h.dtype),
                    peel_occ.to(h.dtype),
                ],
                dim=1,
            )
        )
        for blk in self.blocks:
            h = blk(h)

        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values

        occ_sum = occ.sum(dim=2).float()
        alpha_ns = F.softplus(self.log_alpha_ns) + 1e-4
        log_occ = torch.log(alpha_ns + occ_sum) - torch.log(alpha_ns)
        direct_feat = torch.cat(
            [
                occ_sum,
                log_occ,
                p_free.mean(dim=2).float(),
                log_z.float(),
                clash_occ.mean(dim=2).float(),
                pioneer_occ.mean(dim=2).float(),
                peel_occ.mean(dim=2).float(),
                x_bio.float(),
            ],
            dim=1,
        )
        trunk_feat = torch.cat([binned.float(), gmax.float(), direct_feat], dim=1)
        pred = self.head(self.head_norm(trunk_feat)).squeeze(-1) + self.direct_skip(direct_feat).squeeze(-1)
        return pred, s_inv

    def forward(self, x7: torch.Tensor, x_bio: torch.Tensor, p_drop: float = 0.0) -> torch.Tensor:
        pred, _ = self._forward_one(x7, x_bio, p_drop=p_drop)
        return pred

    def reg_loss(self) -> torch.Tensor:
        if isinstance(self.stem, StrandEquivariantADMC2Stem):
            return self.stem.regularization_loss()
        return torch.tensor(0.0, device=self.log_alpha_ns.device)


class JointConditionalStatMechV3MPRA(nn.Module):
    """
    Joint 3-Cell-Line Conditional StatMech v3 (160-TF Tier 1-4 + 1KX5 + .admc2):
      - Shared 160-TF raw DDG prior + 32 de novo ADMC2 motifs + shared LegNet trunk
      - Cell-state enters ONLY via per-cell chemical potentials `cell_tf_expr[c, m]` inside
        the exact O(L) ConditionalThermodynamicStericLayer + cell-specific linear readout!
    """

    def __init__(
        self,
        n_cells: int = 3,
        bio_dim: int = 20,
        channels: int = 128,
        n_blocks: int = 4,
        n_denovo: int = 32,
        footprint: int = 8,
        kernel_size: int = 7,
        n_bins: int = 4,
        atlas_version: str = "v03_160tf",
        use_admc2_dinuc: bool = True,
    ):
        super().__init__()
        self.n_cells = n_cells
        self.n_denovo = n_denovo
        self.n_bins = n_bins

        self.ddg_prior = HumanDDGPWMPrior(
            max_tfs=256,
            atlas_version=atlas_version,
            use_admc2_dinuc=use_admc2_dinuc,
        )
        self.n_known = self.ddg_prior.n_tfs
        self.n_total_species = self.n_known + n_denovo

        self.stem = StrandEquivariantADMC2Stem(
            n_motifs=n_denovo,
            aux_channels=3,
            out_channels=channels,
            kernel_size=9,
            dinuc_l1=1e-3,
            dinuc_l2=1e-3,
        )
        self.statmech = ConditionalThermodynamicStericLayer(
            n_species=self.n_total_species,
            footprint=footprint,
        )
        with torch.no_grad():
            self.statmech.mu0[:, : self.n_known, :].fill_(0.5)
            self.statmech.mu0[:, self.n_known :, :].fill_(-3.5)

        self.cell_tf_expr = nn.Parameter(torch.zeros(n_cells, self.n_total_species))
        self.ddg_proj = nn.Sequential(
            nn.Conv1d(self.n_known, 32, kernel_size=1, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        self.occ_proj = nn.Sequential(
            nn.Conv1d(self.n_total_species + 32 + 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])
        self.log_alpha_ns = nn.Parameter(torch.full((1, self.n_total_species), -3.0))

        direct_dim = 2 * self.n_total_species + 5 + bio_dim
        head_in = channels * (n_bins + 1) + direct_dim
        self.head_norm = nn.LayerNorm(head_in)
        self.shared_mlp = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.cell_readout = nn.ModuleList([nn.Linear(channels + direct_dim, 1) for _ in range(n_cells)])

    def _encode_one(
        self, x7: torch.Tensor, x_bio: torch.Tensor, tf_expr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, s_denovo = self.stem(x7)
        ddg_rel = self.ddg_prior(x7[:, :4, :])
        raw_tf = torch.cat([ddg_rel, s_denovo.float()], dim=1)
        occ, p_free, log_z = self.statmech(raw_tf, tf_expr=tf_expr)

        occ_known = occ[:, : self.n_known, :]
        clash_occ = (occ_known * self.ddg_prior.clash_core).sum(dim=1, keepdim=True)
        pioneer_occ = (occ_known * (1.0 - self.ddg_prior.min_clash)).sum(dim=1, keepdim=True)
        peel_occ = (occ_known * self.ddg_prior.peel_relief).sum(dim=1, keepdim=True)

        ddg_emb = self.ddg_proj(ddg_rel.to(h.dtype))
        h = h + self.occ_proj(
            torch.cat(
                [
                    occ.to(h.dtype),
                    ddg_emb,
                    p_free.to(h.dtype),
                    clash_occ.to(h.dtype),
                    pioneer_occ.to(h.dtype),
                    peel_occ.to(h.dtype),
                ],
                dim=1,
            )
        )
        for blk in self.blocks:
            h = blk(h)

        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        occ_sum = occ.sum(dim=2).float()
        alpha_ns = F.softplus(self.log_alpha_ns) + 1e-4
        log_occ = torch.log(alpha_ns + occ_sum) - torch.log(alpha_ns)
        direct_feat = torch.cat(
            [
                occ_sum,
                log_occ,
                p_free.mean(dim=2).float(),
                log_z.float(),
                clash_occ.mean(dim=2).float(),
                pioneer_occ.mean(dim=2).float(),
                peel_occ.mean(dim=2).float(),
                x_bio.float(),
            ],
            dim=1,
        )
        z = self.shared_mlp(self.head_norm(torch.cat([binned.float(), gmax.float(), direct_feat], dim=1)))
        return z, direct_feat

    def forward(self, x7: torch.Tensor, x_bio: torch.Tensor, cell_idx: torch.Tensor) -> torch.Tensor:
        tf_expr = self.cell_tf_expr[cell_idx]
        if self.training:
            flip = torch.rand(x7.shape[0], device=x7.device) < 0.5
            xin = torch.where(flip[:, None, None], rc_seq_tensor(x7), x7)
            z, df = self._encode_one(xin, x_bio, tf_expr)
            feat = torch.cat([z, df], dim=1)
        else:
            z1, df1 = self._encode_one(x7, x_bio, tf_expr)
            z2, df2 = self._encode_one(rc_seq_tensor(x7), x_bio, tf_expr)
            feat = torch.cat([0.5 * (z1 + z2), 0.5 * (df1 + df2)], dim=1)
        all_preds = torch.cat([head(feat) for head in self.cell_readout], dim=1)
        return all_preds.gather(1, cell_idx.unsqueeze(1)).squeeze(1)


# ---------------------------------------------------------------------------
# Watchlist Regularizer Helpers: Cycle-0 Null Silence & Sleep Physarum
# ---------------------------------------------------------------------------

def make_block_shuffled_null_x7(x7: torch.Tensor) -> torch.Tensor:
    """Create composition-preserving block-shuffled 200-bp null DNA (4-bp blocks destroy TF motifs)."""
    N, C, L = x7.shape
    n_blk = L // 4
    xb = x7[:, :4, : n_blk * 4].view(N, 4, n_blk, 4)
    perm = torch.randperm(n_blk, device=x7.device)
    dna_null = xb[:, :, perm, :].reshape(N, 4, n_blk * 4)
    if n_blk * 4 < L:
        dna_null = torch.cat([dna_null, x7[:, :4, n_blk * 4 :]], dim=2)
    return torch.cat([dna_null, x7[:, 4:, :]], dim=1)


@torch.no_grad()
def apply_stem_prox_physarum(weight: torch.Tensor, lam: float) -> None:
    """Zero-bias column-group Proximal Physarum shrinkage on de novo motif weights [M, 4, K]."""
    if lam <= 0.0:
        return
    norms = weight.norm(dim=1, keepdim=True).clamp(min=1e-8)
    scale = (1.0 - lam / norms).clamp(min=0.0)
    weight.mul_(scale)


# ---------------------------------------------------------------------------
# Practice #5: Kircher 2019 (CAGI5) Human 1-bp SNV Delta-Expression Evaluator
# ---------------------------------------------------------------------------

def load_kircher_snv_dataset(
    min_barcodes: int = 10,
    agarwal_train_canons: Optional[set] = None,
) -> Dict[str, Dict]:
    """
    Load Kircher et al. 2019 GRCh38 1-bp SNVs (excluding indels) with exact 200-bp
    SNV-centered genomic ref/alt windows (`idx=100` is the mutated nucleotide).
    Verifies zero canonical overlap with Agarwal training sets!
    """
    assert KIRCHER_TSV.exists() and KIRCHER_REFS.exists(), (
        f"Missing Kircher 2019 cache in {KIRCHER_DIR}. Fetch elements.tsv.gz and kircher2019_ref_seqs.json first."
    )
    refs = json.loads(KIRCHER_REFS.read_text())
    by_el: Dict[str, Dict] = {}
    for el, info in refs.items():
        by_el[el] = {
            "cell": info["cell"],
            "kind": info["kind"],
            "chrom": info["chrom"],
            "ref_seqs": [],
            "alt_seqs": [],
            "y_log2fc": [],
            "pvals": [],
            "pos": [],
            "n_overlap_agarwal": 0,
        }

    with gzip.open(KIRCHER_TSV, "rt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["Release"] != "GRCh38":
                continue
            el = row["Element"]
            if el not in refs:
                continue
            ref_b, alt_b = row["Ref"].upper(), row["Alt"].upper()
            if ref_b not in "ACGT" or alt_b not in "ACGT" or ref_b == alt_b:
                continue
            if int(row["Barcodes"]) < min_barcodes:
                continue
            pos = int(row["Pos"])
            info = refs[el]
            seq_full = info["seq"]
            idx = pos - info["seq_start1"]
            if idx < 100 or idx + 100 > len(seq_full) or seq_full[idx] != ref_b:
                continue
            ref_win = seq_full[idx - 100 : idx + 100]
            alt_win = ref_win[:100] + alt_b + ref_win[101:]
            if len(ref_win) != 200 or not set(ref_win).issubset({"A", "C", "G", "T"}):
                continue
            if agarwal_train_canons is not None:
                if canon_str(ref_win) in agarwal_train_canons or canon_str(alt_win) in agarwal_train_canons:
                    by_el[el]["n_overlap_agarwal"] += 1
                    continue
            by_el[el]["ref_seqs"].append(ref_win)
            by_el[el]["alt_seqs"].append(alt_win)
            by_el[el]["y_log2fc"].append(float(row["Coefficient"]))
            by_el[el]["pvals"].append(float(row["pValue"]))
            by_el[el]["pos"].append(pos)

    for el, d in by_el.items():
        d["y_log2fc"] = np.asarray(d["y_log2fc"], dtype=np.float64)
        d["pvals"] = np.asarray(d["pvals"], dtype=np.float64)
        d["pos"] = np.asarray(d["pos"], dtype=np.int64)
        d["x7_ref"], d["bio_ref"] = fast_encode_dna_and_bio(d["ref_seqs"])
        d["x7_alt"], d["bio_alt"] = fast_encode_dna_and_bio(d["alt_seqs"])
    return by_el


def compute_kircher_replicate_ceilings(kircher: Dict[str, Dict]) -> Dict[str, float]:
    """Compute experimental replicate Pearson r ceilings on biological replicate pairs."""
    pairs = [("LDLR", "LDLR.2"), ("SORT1", "SORT1.2"), ("SORT1", "SORT1-flip"), ("PKLR-24h", "PKLR-48h")]
    out = {}
    for a, b in pairs:
        if a not in kircher or b not in kircher:
            continue
        map_a = {
            (int(p), rs[100], as_[100]): float(y)
            for p, rs, as_, y in zip(kircher[a]["pos"], kircher[a]["ref_seqs"], kircher[a]["alt_seqs"], kircher[a]["y_log2fc"])
        }
        ya, yb = [], []
        for p, rs, as_, y in zip(kircher[b]["pos"], kircher[b]["ref_seqs"], kircher[b]["alt_seqs"], kircher[b]["y_log2fc"]):
            k = (int(p), rs[100], as_[100])
            if k in map_a:
                ya.append(map_a[k])
                yb.append(float(y))
        if len(ya) >= 20:
            out[f"{a}_vs_{b}"] = round(float(pearson_r(np.array(ya), np.array(yb))), 5)
    return out


def score_snv_delta_metrics(y_true: np.ndarray, pvals: np.ndarray, dy_pred: np.ndarray) -> Dict[str, float]:
    r_all = float(pearson_r(y_true, dy_pred))
    rho_all = float(spearman_r(y_true, dy_pred))
    high = (np.abs(y_true) >= 0.5) & (pvals < 1e-4)
    neut = (np.abs(y_true) < 0.1) & (pvals > 0.2)
    rms_high = float(np.sqrt(np.mean(dy_pred[high] ** 2))) if high.sum() >= 5 else float("nan")
    rms_neut = float(np.sqrt(np.mean(dy_pred[neut] ** 2))) if neut.sum() >= 5 else float("nan")
    flank_clutter_ratio = float(rms_neut / max(rms_high, 1e-8)) if (high.sum() >= 5 and neut.sum() >= 5) else float("nan")
    return {
        "n_snvs": int(len(y_true)),
        "pearson_r": round(r_all, 5),
        "spearman_rho": round(rho_all, 5),
        "high_n": int(high.sum()),
        "high_r": round(float(pearson_r(y_true[high], dy_pred[high])), 5) if high.sum() >= 5 else float("nan"),
        "high_sign_acc": round(float(np.mean(np.sign(dy_pred[high]) == np.sign(y_true[high]))), 4) if high.sum() >= 5 else float("nan"),
        "neut_n": int(neut.sum()),
        "flank_clutter_ratio": round(flank_clutter_ratio, 5) if not math.isnan(flank_clutter_ratio) else None,
    }


@torch.no_grad()
def predict_model(
    model: nn.Module,
    mode: str,
    x7: torch.Tensor,
    bio: torch.Tensor,
    y_mean: float,
    y_std: float,
    bs: int = 256,
    device: torch.device = torch.device("cuda"),
) -> np.ndarray:
    model.eval()
    amp = device.type == "cuda"
    preds = []
    for s in range(0, len(x7), bs):
        xb = x7[s : s + bs].to(device, non_blocking=True)
        bb = bio[s : s + bs].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            if mode == "pure":
                p = model(xb[:, :5, :])
            else:
                p = 0.5 * (model(xb, bb) + model(rc_seq_tensor(xb), bb))
        preds.append(p.float().cpu().numpy())
    return np.concatenate(preds, axis=0) * y_std + y_mean


def eval_kircher_for_cell(
    model: nn.Module,
    mode: str,
    cell: str,
    kircher: Dict[str, Dict],
    y_mean: float,
    y_std: float,
    bs: int,
    device: torch.device,
) -> Dict:
    """Evaluate a cell-specific trained model on all relevant Kircher 2019 1-bp SNV elements."""
    if cell == "HepG2":
        target_els = ["F9", "LDLR", "LDLR.2", "SORT1", "SORT1.2", "SORT1-flip"]
    elif cell == "K562":
        target_els = ["PKLR-24h", "PKLR-48h", "BCL11A", "GP1BA", "HBB", "HBG1"]
    else:
        return {}

    per_el = {}
    exact_yt, exact_pv, exact_dp = [], [], []
    all_yt, all_pv, all_dp = [], [], []

    for el in target_els:
        if el not in kircher:
            continue
        kd = kircher[el]
        pr = predict_model(model, mode, kd["x7_ref"], kd["bio_ref"], y_mean, y_std, bs=bs, device=device)
        pa = predict_model(model, mode, kd["x7_alt"], kd["bio_alt"], y_mean, y_std, bs=bs, device=device)
        dp = pa - pr
        per_el[el] = score_snv_delta_metrics(kd["y_log2fc"], kd["pvals"], dp)
        per_el[el]["cell_assay"] = kd["cell"]
        all_yt.append(kd["y_log2fc"])
        all_pv.append(kd["pvals"])
        all_dp.append(dp)
        if kd["cell"] == cell:
            exact_yt.append(kd["y_log2fc"])
            exact_pv.append(kd["pvals"])
            exact_dp.append(dp)

    out = {
        "per_element": per_el,
        "mean_element_r": round(float(np.mean([v["pearson_r"] for v in per_el.values()])), 5),
        "mean_element_rho": round(float(np.mean([v["spearman_rho"] for v in per_el.values()])), 5),
        "exact_cell_pooled": score_snv_delta_metrics(
            np.concatenate(exact_yt), np.concatenate(exact_pv), np.concatenate(exact_dp)
        ),
        "all_matched_pooled": score_snv_delta_metrics(
            np.concatenate(all_yt), np.concatenate(all_pv), np.concatenate(all_dp)
        ),
    }
    if cell == "K562":
        # Also summarize erythroid HEL 92.1.7 separately (GATA1/TAL1/KLF1 driven!)
        ery_els = [e for e in ("BCL11A", "GP1BA", "HBB", "HBG1") if e in per_el]
        out["erythroid_hel_mean_r"] = round(float(np.mean([per_el[e]["pearson_r"] for e in ery_els])), 5)
    return out


# ---------------------------------------------------------------------------
# Training Loop (Standard, Cycle-0 Null Silence, & Post-Wake Sleep Physarum)
# ---------------------------------------------------------------------------

def train_single_cell_arm(
    model: nn.Module,
    mode: str,  # "pure" | "statmech_v3"
    x7_tr: torch.Tensor,
    bio_tr: torch.Tensor,
    y_tr_norm: torch.Tensor,
    x7_va: torch.Tensor,
    bio_va: torch.Tensor,
    y_va_norm: torch.Tensor,
    epochs: int = 12,
    bs: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    cycle0_lambda: float = 0.0,
    cycle0_mode: str = "full",  # "full" (p_null.var + s_null) | "stem_only" (F.relu(s_null)^2 only, matching Fiber-seq)
    sleep_physarum: bool = False,
    device: torch.device = torch.device("cuda"),
) -> Tuple[float, float]:
    t0 = time.perf_counter()
    model = model.to(device)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    n_tr = len(y_tr_norm)
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)

    def _eval_va() -> float:
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(y_va_norm), bs):
                xb = x7_va[s : s + bs].to(device, non_blocking=True)
                bb = bio_va[s : s + bs].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    if mode == "pure":
                        p = model(xb[:, :5, :])
                    else:
                        p = 0.5 * (model(xb, bb) + model(rc_seq_tensor(xb), bb))
                preds.append(p.float().cpu())
        return float(F.mse_loss(torch.cat(preds, dim=0), y_va_norm).item())

    wake_epochs = max(1, epochs - max(1, epochs // 3)) if sleep_physarum else epochs
    sleep_epochs = epochs - wake_epochs if sleep_physarum else 0

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=wake_epochs, steps_per_epoch=steps_per_ep)

    best_va = _eval_va()
    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Phase 1: Wake training
    for ep in range(1, wake_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = x7_tr[idx].to(device, non_blocking=True)
            bb = bio_tr[idx].to(device, non_blocking=True)
            yb = y_tr_norm[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                if mode == "pure":
                    pred = model(xb[:, :5, :])
                    loss = F.mse_loss(pred, yb)
                else:
                    flip = torch.rand(xb.shape[0], device=device) < 0.5
                    xin = torch.where(flip[:, None, None], rc_seq_tensor(xb), xb)
                    pred = model(xin, bb)
                    loss = F.mse_loss(pred, yb) + model.reg_loss()
                    if cycle0_lambda > 0.0:
                        # Cycle-0 Null Silence: suppress spurious de novo motif firing on shuffled DNA
                        n_null = max(16, len(xb) // 4)
                        x_null = make_block_shuffled_null_x7(xb[:n_null])
                        if cycle0_mode == "stem_only":
                            _, s_null = model.stem(x_null)
                            loss = loss + cycle0_lambda * F.relu(s_null).pow(2).mean()
                        else:
                            p_null, s_null = model._forward_one(x_null, bb[:n_null])
                            loss = loss + cycle0_lambda * (
                                p_null.var(unbiased=False) + 0.25 * F.relu(s_null).pow(2).mean()
                            )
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

    # Phase 2 (Optional): Post-Wake Sleep Physarum Consolidation -> Sober eval
    if sleep_physarum and sleep_epochs > 0 and isinstance(model, HumanStatMechV3Net):
        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        enc_params = list(model.stem.parameters()) + list(model.statmech.parameters())
        enc_ids = {id(p) for p in enc_params}
        rest_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
        base_sleep_lr = lr * 0.25
        opt_sleep = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": base_sleep_lr * 1.65, "weight_decay": weight_decay * 0.5},
                {"params": rest_params, "lr": base_sleep_lr * 0.35, "weight_decay": weight_decay},
            ]
        )
        sched_sleep = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sleep, T_max=sleep_epochs * steps_per_ep, eta_min=1e-5)
        for ep_s in range(1, sleep_epochs + 1):
            model.train()
            wave = 0.5 * (1.0 - math.cos(2.0 * PI * ep_s / max(1, sleep_epochs)))
            p_drop_ep = 0.15 * wave
            phys_lam = 1.5e-4 * (0.3 + 0.7 * wave)
            perm = torch.randperm(n_tr)
            for s in range(0, n_tr, bs):
                idx = perm[s : s + bs]
                xb = x7_tr[idx].to(device, non_blocking=True)
                bb = bio_tr[idx].to(device, non_blocking=True)
                yb = y_tr_norm[idx].to(device, non_blocking=True)
                opt_sleep.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    flip = torch.rand(xb.shape[0], device=device) < 0.5
                    xin = torch.where(flip[:, None, None], rc_seq_tensor(xb), xb)
                    pred = model(xin, bb, p_drop=p_drop_ep)
                    loss = F.mse_loss(pred, yb) + model.reg_loss()
                scaler.scale(loss).backward()
                scaler.unscale_(opt_sleep)
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                scaler.step(opt_sleep)
                scaler.update()
                sched_sleep.step()
                apply_stem_prox_physarum(model.stem.weight, phys_lam)

            va_mse = _eval_va()
            if va_mse < best_va:
                best_va = va_mse
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return time.perf_counter() - t0, best_va


def fit_nnls_simplex(preds_va: List[np.ndarray], y_va: np.ndarray) -> np.ndarray:
    """Grid/projected simplex NNLS weights strictly on validation predictions (zero test peeking)."""
    K = len(preds_va)
    X = np.stack(preds_va, axis=1).astype(np.float64)
    w = np.ones(K, dtype=np.float64) / K
    lr = 0.1
    for _ in range(400):
        grad = 2.0 * X.T @ (X @ w - y_va) / len(y_va)
        w = w - lr * grad
        # Project onto simplex
        u = np.sort(w)[::-1]
        cssv = np.cumsum(u) - 1.0
        rho = np.nonzero(u * np.arange(1, K + 1) > cssv)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
        w = np.maximum(w - theta, 0.0)
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=str, default="HepG2,K562,WTC11")
    ap.add_argument("--arms", type=str, default="pure,121tf,160tf,160tf_cycle0,160tf_sleep")
    ap.add_argument("--seeds", type=str, default="42")
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-train", type=int, default=0, help="Optional cap for smoke testing (0 = full)")
    ap.add_argument("--run-joint", action="store_true", help="Also run Joint 3-cell Delta(K562-HepG2)")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=THIS_DIR / "results" / "human_160tf_admc2_mpra_vep_gpu_game.json",
    )
    args = ap.parse_args()

    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | TFin3D: {resolve_tfin3d_dir()} | cells={cells} | arms={arm_list} | seeds={seeds}", flush=True)

    # Load all canonical Agarwal 2025 splits first to verify ZERO canonical overlap with Kircher 2019 SNVs
    cell_raw = {c: load_cell_canonical(c) for c in cells}
    all_tr_canons = set()
    for c, cmap in cell_raw.items():
        for canon_s, (_, _, fold) in cmap.items():
            if fold in range(1, 9):
                all_tr_canons.add(canon_s)

    kircher = load_kircher_snv_dataset(min_barcodes=10, agarwal_train_canons=all_tr_canons)
    tot_k_snvs = sum(len(d["y_log2fc"]) for d in kircher.values())
    tot_k_ov = sum(d["n_overlap_agarwal"] for d in kircher.values())
    rep_ceilings = compute_kircher_replicate_ceilings(kircher)
    print(
        f"Kircher 2019 (CAGI5) GRCh38 1-bp SNVs loaded: {tot_k_snvs:,} high-SNR SNVs (bc>=10) across "
        f"{len(kircher)} elements | Agarwal train overlap filtered: {tot_k_ov} | Replicate r ceilings: {rep_ceilings}",
        flush=True,
    )

    out_payload: Dict = {
        "config": {
            "cells": cells,
            "arms": arm_list,
            "seeds": seeds,
            "channels": args.channels,
            "blocks": args.blocks,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_train": args.max_train,
            "device": str(device),
        },
        "kircher2019_summary": {
            "n_snvs_bc10": tot_k_snvs,
            "n_overlap_filtered": tot_k_ov,
            "replicate_r_ceilings": rep_ceilings,
        },
        "single_cell": {},
        "joint_3cell_delta": None,
        "game_equivalence": None,
    }

    game_done = False

    for cell in cells:
        cmap = cell_raw[cell]
        tr_items = [(s, y) for (s, y, f) in cmap.values() if f in range(1, 9)]
        va_items = [(s, y) for (s, y, f) in cmap.values() if f == 9]
        te_items = [(s, y) for (s, y, f) in cmap.values() if f == 10]
        if args.max_train > 0:
            tr_items = tr_items[: args.max_train]
            va_items = va_items[: min(len(va_items), 1000)]
            te_items = te_items[: min(len(te_items), 1000)]

        x7_tr, bio_tr = fast_encode_dna_and_bio([s for s, _ in tr_items])
        y_tr = np.array([y for _, y in tr_items], dtype=np.float32)
        x7_va, bio_va = fast_encode_dna_and_bio([s for s, _ in va_items])
        y_va = np.array([y for _, y in va_items], dtype=np.float32)
        x7_te, bio_te = fast_encode_dna_and_bio([s for s, _ in te_items])
        y_te = np.array([y for _, y in te_items], dtype=np.float32)

        y_mean, y_std = float(y_tr.mean()), float(y_tr.std()) + 1e-8
        y_tr_n = torch.from_numpy((y_tr - y_mean) / y_std)
        y_va_n = torch.from_numpy((y_va - y_mean) / y_std)

        print(f"\n================ {cell} (train={len(y_tr):,}, val={len(y_va):,}, test={len(y_te):,}) ================", flush=True)
        cell_res: Dict = {"n_train": len(y_tr), "n_val": len(y_va), "n_test": len(y_te), "per_seed": {}, "summary": {}}

        for seed in seeds:
            va_preds_map, te_preds_map = {}, {}
            seed_res = {}
            for arm in arm_list:
                set_seed(seed)
                c0_lam = 0.0
                c0_mode = "full"
                use_sleep = False
                if arm == "pure":
                    mode = "pure"
                    m = PrixFixeLegNetPure(channels=args.channels, n_blocks=args.blocks)
                elif arm == "121tf":
                    mode = "statmech_v3"
                    m = HumanStatMechV3Net(
                        bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32,
                        atlas_version="v03_121tf", use_admc2_dinuc=False, use_admc2_stem=False,
                    )
                elif arm == "160tf":
                    mode = "statmech_v3"
                    m = HumanStatMechV3Net(
                        bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32,
                        atlas_version="v03_160tf", use_admc2_dinuc=True, use_admc2_stem=True,
                    )
                elif arm == "160tf_cycle0":
                    mode = "statmech_v3"
                    c0_lam = 0.05
                    c0_mode = "full"
                    m = HumanStatMechV3Net(
                        bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32,
                        atlas_version="v03_160tf", use_admc2_dinuc=True, use_admc2_stem=True,
                    )
                elif arm == "160tf_cycle0_stem":
                    mode = "statmech_v3"
                    c0_lam = 0.02
                    c0_mode = "stem_only"
                    m = HumanStatMechV3Net(
                        bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32,
                        atlas_version="v03_160tf", use_admc2_dinuc=True, use_admc2_stem=True,
                    )
                elif arm == "160tf_sleep":
                    mode = "statmech_v3"
                    use_sleep = True
                    m = HumanStatMechV3Net(
                        bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32,
                        atlas_version="v03_160tf", use_admc2_dinuc=True, use_admc2_stem=True,
                    )
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
                dt, _ = train_single_cell_arm(
                    m, mode, x7_tr, bio_tr, y_tr_n, x7_va, bio_va, y_va_n,
                    epochs=args.epochs, bs=args.batch_size, lr=3e-3, weight_decay=2e-2,
                    cycle0_lambda=c0_lam, cycle0_mode=c0_mode, sleep_physarum=use_sleep, device=device,
                )
                p_va = predict_model(m, mode, x7_va, bio_va, y_mean, y_std, bs=args.batch_size, device=device)
                p_te = predict_model(m, mode, x7_te, bio_te, y_mean, y_std, bs=args.batch_size, device=device)
                va_preds_map[arm] = p_va
                te_preds_map[arm] = p_te

                mpra_m = eval_metrics(y_te, p_te)
                kirch_m = eval_kircher_for_cell(m, mode, cell, kircher, y_mean, y_std, bs=args.batch_size, device=device)

                top_tfs = None
                if isinstance(m, HumanStatMechV3Net):
                    mus = m.statmech.mu0[0, : m.n_known, 0].detach().cpu().numpy()
                    top_tfs = [(m.ddg_prior.tf_names[i], round(float(mus[i]), 3)) for i in np.argsort(-mus)[:10]]

                k_str = ""
                if kirch_m:
                    ex = kirch_m["exact_cell_pooled"]
                    k_str = (
                        f" | Kircher({cell}): mean_r={kirch_m['mean_element_r']:+.4f} "
                        f"exact_r={ex['pearson_r']:+.4f} high_sign={ex['high_sign_acc']:.3f} "
                        f"clutter={ex['flank_clutter_ratio']}"
                    )
                print(
                    f"  [seed={seed} | {arm:14s}] params={n_p:,} ({dt:.1f}s) | "
                    f"lentiMPRA: R2={mpra_m['test_r2']:.5f} r={mpra_m['pearson_r']:.5f} rho={mpra_m['spearman_rho']:.5f}{k_str}",
                    flush=True,
                )

                seed_res[arm] = {
                    "params": int(n_p),
                    "train_s": round(dt, 1),
                    "lentimpra_test": mpra_m,
                    "kircher2019_snv_vep": kirch_m,
                    "top_learned_mu_tfs": top_tfs,
                }

                # Verify GAME Native == Local HTTP on our flagship upgraded arm (`160tf`)!
                if not game_done and arm == "160tf" and cell in ("HepG2", "K562"):
                    te_sub_seqs = [s for s, _ in te_items[:32]]
                    k_el = "SORT1" if cell == "HepG2" else "PKLR-48h"
                    k_ref_sub = kircher[k_el]["ref_seqs"][:16]
                    k_alt_sub = kircher[k_el]["alt_seqs"][:16]
                    game_seqs = te_sub_seqs + k_ref_sub + k_alt_sub

                    def _predict_game(seqs: List[str]) -> np.ndarray:
                        gx7, gbio = fast_encode_dna_and_bio(seqs)
                        return predict_model(m, mode, gx7, gbio, y_mean, y_std, bs=64, device=device)

                    nat = _predict_game(game_seqs)
                    srv, url = start_local_game_server(_predict_game)
                    try:
                        cli = make_http_game_client(url)
                        htt = np.asarray(cli(game_seqs), dtype=np.float64)
                    finally:
                        srv.shutdown()
                        srv.server_close()
                    mdiff = float(np.max(np.abs(nat.astype(np.float64) - htt)))
                    print(f"  [GAME Equivalence ({cell}/{arm}, 32 lentiMPRA + 16 SNV ref/alt pairs)] max_abs_diff = {mdiff:.2e}", flush=True)
                    assert mdiff < 1e-5, f"GAME equivalence failed: {mdiff}"
                    out_payload["game_equivalence"] = {
                        "cell": cell,
                        "arm": arm,
                        "n_seqs": len(game_seqs),
                        "max_abs_diff": mdiff,
                    }
                    game_done = True

                del m
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Val-stacked ensemble (pure + best statmech arms, zero test peeking!)
            if "pure" in va_preds_map and "160tf" in va_preds_map:
                ens_keys = [k for k in ("pure", "160tf", "160tf_cycle0", "160tf_sleep") if k in va_preds_map]
                w = fit_nnls_simplex([va_preds_map[k] for k in ens_keys], y_va)
                p_ens = sum(w[i] * te_preds_map[k] for i, k in enumerate(ens_keys))
                ens_m = eval_metrics(y_te, p_ens)
                seed_res["hybrid_val_stacked"] = {
                    "members": ens_keys,
                    "weights": [round(float(x), 4) for x in w],
                    "lentimpra_test": ens_m,
                }
                print(
                    f"  [seed={seed} | hybrid_stacked ] weights={dict(zip(ens_keys, [round(float(x), 3) for x in w]))} | "
                    f"lentiMPRA: R2={ens_m['test_r2']:.5f} r={ens_m['pearson_r']:.5f} rho={ens_m['spearman_rho']:.5f}",
                    flush=True,
                )

            cell_res["per_seed"][str(seed)] = seed_res

        # Aggregate multi-seed summary per arm
        for arm in list(cell_res["per_seed"][str(seeds[0])].keys()):
            r2s = [cell_res["per_seed"][str(sd)][arm]["lentimpra_test"]["test_r2"] for sd in seeds]
            rs = [cell_res["per_seed"][str(sd)][arm]["lentimpra_test"]["pearson_r"] for sd in seeds]
            summ = {
                "mean_r2": round(float(np.mean(r2s)), 5),
                "std_r2": round(float(np.std(r2s)), 5),
                "mean_r": round(float(np.mean(rs)), 5),
                "std_r": round(float(np.std(rs)), 5),
            }
            if arm != "hybrid_val_stacked" and cell in ("HepG2", "K562"):
                kr = [cell_res["per_seed"][str(sd)][arm]["kircher2019_snv_vep"]["mean_element_r"] for sd in seeds]
                kex = [cell_res["per_seed"][str(sd)][arm]["kircher2019_snv_vep"]["exact_cell_pooled"]["pearson_r"] for sd in seeds]
                kcl = [cell_res["per_seed"][str(sd)][arm]["kircher2019_snv_vep"]["exact_cell_pooled"]["flank_clutter_ratio"] for sd in seeds]
                summ["kircher_mean_el_r"] = round(float(np.mean(kr)), 5)
                summ["kircher_exact_pooled_r"] = round(float(np.mean(kex)), 5)
                summ["kircher_flank_clutter_ratio"] = round(float(np.mean(kcl)), 5)
            cell_res["summary"][arm] = summ

        out_payload["single_cell"][cell] = cell_res
        # Save incrementally after each cell!
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_payload, indent=2) + "\n")

    # Optional Part B: Joint 3-Cell Conditional StatMech v3 (160-TF + .admc2) -> Delta(K562 - HepG2)!
    if args.run_joint and set(["K562", "HepG2", "WTC11"]).issubset(cell_raw.keys()):
        print("\n================ Joint 3-Cell Conditional StatMech v3 (160-TF + .admc2) ================", flush=True)
        cell_order = ["K562", "HepG2", "WTC11"]
        # Global canonical-RC zero leakage across all 3 cell lines (identical protocol to flagship Job 2!)
        te_canons = {c for cm in cell_raw.values() for c, (_, _, f) in cm.items() if f == 10}
        va_canons = {c for cm in cell_raw.values() for c, (_, _, f) in cm.items() if f == 9} - te_canons

        tr_seqs, tr_y, tr_cid = [], [], []
        va_seqs, va_y, va_cid = [], [], []
        te_by_cell = {c: ([], []) for c in cell_order}
        cell_stats = {}

        for cid, c in enumerate(cell_order):
            vals = [y for canon, (_, y, f) in cell_raw[c].items() if f in range(1, 9) and canon not in te_canons and canon not in va_canons]
            mu, sd = float(np.mean(vals)), float(np.std(vals)) + 1e-8
            cell_stats[c] = (mu, sd)
            for canon, (seq, y, f) in cell_raw[c].items():
                if canon in te_canons:
                    if f == 10:
                        te_by_cell[c][0].append(seq)
                        te_by_cell[c][1].append(y)
                elif canon in va_canons:
                    if f == 9:
                        va_seqs.append(seq)
                        va_y.append((y - mu) / sd)
                        va_cid.append(cid)
                elif f in range(1, 9):
                    tr_seqs.append(seq)
                    tr_y.append((y - mu) / sd)
                    tr_cid.append(cid)

        if args.max_train > 0:
            tr_seqs, tr_y, tr_cid = tr_seqs[: args.max_train], tr_y[: args.max_train], tr_cid[: args.max_train]
            va_seqs, va_y, va_cid = va_seqs[:1000], va_y[:1000], va_cid[:1000]

        x7_tr_j, bio_tr_j = fast_encode_dna_and_bio(tr_seqs)
        y_tr_j = torch.tensor(tr_y, dtype=torch.float32)
        cid_tr_j = torch.tensor(tr_cid, dtype=torch.long)
        x7_va_j, bio_va_j = fast_encode_dna_and_bio(va_seqs)
        y_va_j = torch.tensor(va_y, dtype=torch.float32)
        cid_va_j = torch.tensor(va_cid, dtype=torch.long)

        # Shared held-out K562 vs HepG2 differential pairs on fold 10
        k_te_map = {canon_str(s): (s, y) for s, y in zip(*te_by_cell["K562"])}
        h_te_map = {canon_str(s): (s, y) for s, y in zip(*te_by_cell["HepG2"])}
        shared_c = sorted(set(k_te_map.keys()) & set(h_te_map.keys()))
        diff_seqs = [k_te_map[c][0] for c in shared_c]
        diff_true = np.array([k_te_map[c][1] - h_te_map[c][1] for c in shared_c], dtype=np.float64)
        x7_diff, bio_diff = fast_encode_dna_and_bio(diff_seqs)

        set_seed(42)
        jm = JointConditionalStatMechV3MPRA(
            n_cells=3, bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32,
            atlas_version="v03_160tf", use_admc2_dinuc=True,
        ).to(device)
        n_jp = sum(p.numel() for p in jm.parameters() if p.requires_grad)
        params = [p for p in jm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=2e-2)
        steps_ep = max(1, (len(y_tr_j) + args.batch_size - 1) // args.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, epochs=args.epochs, steps_per_epoch=steps_ep)
        amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

        t0 = time.perf_counter()
        best_va, best_st = 1e18, None
        for ep in range(1, args.epochs + 1):
            jm.train()
            perm = torch.randperm(len(y_tr_j))
            for s in range(0, len(y_tr_j), args.batch_size):
                idx = perm[s : s + args.batch_size]
                xb = x7_tr_j[idx].to(device, non_blocking=True)
                bb = bio_tr_j[idx].to(device, non_blocking=True)
                yb = y_tr_j[idx].to(device, non_blocking=True)
                cb = cid_tr_j[idx].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    pred = jm(xb, bb, cb)
                    loss = F.mse_loss(pred, yb) + jm.stem.regularization_loss()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

            jm.eval()
            vp = []
            with torch.no_grad():
                for s in range(0, len(y_va_j), args.batch_size):
                    xb = x7_va_j[s : s + args.batch_size].to(device, non_blocking=True)
                    bb = bio_va_j[s : s + args.batch_size].to(device, non_blocking=True)
                    cb = cid_va_j[s : s + args.batch_size].to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        vp.append(jm(xb, bb, cb).float().cpu())
            va_mse = float(F.mse_loss(torch.cat(vp, dim=0), y_va_j).item())
            if va_mse < best_va:
                best_va = va_mse
                best_st = {k: v.detach().cpu().clone() for k, v in jm.state_dict().items()}

        dt_j = time.perf_counter() - t0
        jm.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        jm.eval()

        def _pred_joint(x7_q, bio_q, cid_val, cell_name):
            mu, sd = cell_stats[cell_name]
            ps = []
            with torch.no_grad():
                for s in range(0, len(x7_q), args.batch_size):
                    xb = x7_q[s : s + args.batch_size].to(device, non_blocking=True)
                    bb = bio_q[s : s + args.batch_size].to(device, non_blocking=True)
                    cb = torch.full((len(xb),), cid_val, dtype=torch.long, device=device)
                    with torch.amp.autocast(device_type=device.type, enabled=amp):
                        ps.append(jm(xb, bb, cb).float().cpu().numpy())
            return np.concatenate(ps, axis=0) * sd + mu

        joint_cells_res = {}
        for cid, c in enumerate(cell_order):
            x7_c, bio_c = fast_encode_dna_and_bio(te_by_cell[c][0])
            p_c = _pred_joint(x7_c, bio_c, cid, c)
            joint_cells_res[c] = eval_metrics(np.array(te_by_cell[c][1], dtype=np.float64), p_c)

        pk_diff = _pred_joint(x7_diff, bio_diff, 0, "K562")
        ph_diff = _pred_joint(x7_diff, bio_diff, 1, "HepG2")
        diff_res = eval_metrics(diff_true, pk_diff - ph_diff)

        # Inspect top differential TF chemical potentials mu(K562) - mu(HepG2)!
        dmu = (jm.cell_tf_expr[0, : jm.n_known] - jm.cell_tf_expr[1, : jm.n_known]).detach().cpu().numpy()
        top_k562 = [(jm.ddg_prior.tf_names[i], round(float(dmu[i]), 3)) for i in np.argsort(-dmu)[:8]]
        top_hepg2 = [(jm.ddg_prior.tf_names[i], round(float(dmu[i]), 3)) for i in np.argsort(dmu)[:8]]

        print(
            f"  [Joint 3-cell 160-TF + .admc2] params={n_jp:,} ({dt_j:.1f}s) | "
            f"K562 r={joint_cells_res['K562']['pearson_r']:.5f} | HepG2 r={joint_cells_res['HepG2']['pearson_r']:.5f} | "
            f"WTC11 r={joint_cells_res['WTC11']['pearson_r']:.5f} | Delta(K562-HepG2) r={diff_res['pearson_r']:+.5f}",
            flush=True,
        )
        print(f"  [Top K562-enriched dmu]: {top_k562}", flush=True)
        print(f"  [Top HepG2-enriched dmu]: {top_hepg2}", flush=True)

        out_payload["joint_3cell_delta"] = {
            "n_train_total": len(y_tr_j),
            "n_val_total": len(y_va_j),
            "n_diff_test": len(diff_true),
            "params": int(n_jp),
            "train_s": round(dt_j, 1),
            "cells": joint_cells_res,
            "delta_k562_minus_hepg2": diff_res,
            "top_k562_enriched_dmu_tfs": top_k562,
            "top_hepg2_enriched_dmu_tfs": top_hepg2,
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"\nSaved complete results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
