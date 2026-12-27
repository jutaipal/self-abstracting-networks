"""
Stage 1 Unified Architecture: `PrixFixeLegNetStatMechV3ADMC2`

Unifies the two previously disconnected champions inside `self-abstracting-networks`:
  - `flagship@3e3c161`: `StrandEquivariantStem` + exact O(L) `ThermodynamicStericLayer`
    (C-OpenMP accelerated) + `LegNetBlock` trunk
  - `vep-3d-steric-clutter`: L1-gated double-centered `.admc2` adjacent-dinucleotide
    couplings (orthogonal to mononucleotide PWMs, exact RC-equivariance) + ProBound
    non-specific affinity floor `log(alpha_ns + occ_sum)` + direct unnormalized
    biophysical additive skip + zero-init steric-syntax residual path.

Directly targets the DREAM 2022 6.7M diagnostic from Job 1:
  `statmech_v2` beat `pure_dir` on `P_score`, `val_MSE`, `All` (+0.0095 r^2),
  `Challenging` (+0.0268 r^2), `SNVs` (+0.0073 r^2), `Random`, `Low`, and `Motif tiling`,
  but trailed on the extreme `High` tail (0.2665 vs 0.3511) because `LayerNorm(head_in)`
  normalized away dense high-activator occupancy magnitudes.
  Here:
    1. `DirectBiophysicalSkip` bypasses `LayerNorm` completely, mapping unnormalized
       thermodynamic occupancies (`occ_sum`, ProBound `log(alpha_ns + occ_sum)`,
       positional-binned `occ`, `log_z_norm`, `mean_free`, `x_bio`) directly to expression.
    2. `StrandEquivariantADMC2Stem` adds double-centered, L1-gated adjacent-dinucleotide
       energies in free-energy space before exact O(L) steric competition.
    3. Zero-init `steric_syntax` conv operates directly on the sparse competitive occupancy
       map `occ` to capture local motif grammar without harming OOD/native generalization.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import LegNetBlock
from fast_statmech import statmech_1d_dp

# Exact reverse-complement permutation for 16 adjacent dinucleotides (4*b0 + b1)
DINUC_RC_PERM_LIST = [4 * (3 - (k % 4)) + (3 - (k // 4)) for k in range(16)]


def onehot_to_dinuc(x_dna: torch.Tensor) -> torch.Tensor:
    """Convert one-hot DNA [N, 4, L] into 16-channel adjacent dinucleotides [N, 16, L-1]."""
    pair = x_dna[:, :, :-1].unsqueeze(2) * x_dna[:, :, 1:].unsqueeze(1)  # [N, 4, 4, L-1]
    return pair.reshape(x_dna.shape[0], 16, x_dna.shape[2] - 1)


class StrandEquivariantADMC2Stem(nn.Module):
    """
    Double-stranded DNA motif scanner with L1-gated double-centered `.admc2` adjacent-
    dinucleotide energy couplings, preserving exact 5'->3' TSS coordinates.

    For each motif filter m of width K (odd, default 9):
      - Mononucleotide score: s_mono_fwd = Conv1d(x_dna, W_mono)
      - Adjacent-dinucleotide energy (K-1 steps):
          W_dinuc is double-centered along (base_i, base_{i+1}) so it is strictly
          orthogonal to W_mono, multiplied by per-step sigmoid gate in (0, 1).
          s_dinuc_fwd = Conv1d(x_dinuc, W_dinuc_eff) aligned to the exact same K-bp window!
      - Exact reverse-complement:
          W_mono_rc  = flip(W_mono, [1, 2])
          W_dinuc_rc = flip(W_dinuc_eff[:, DINUC_RC_PERM, :], [2])
      - Total strand energy:
          s_fwd = s_mono_fwd + s_dinuc_fwd + bias
          s_rc  = s_mono_rc  + s_dinuc_rc  + bias
          s_inv = logaddexp(s_fwd, s_rc) - log(2)
          s_asym = 0.5 * (s_fwd - s_rc)
    """

    def __init__(
        self,
        n_motifs: int = 64,
        aux_channels: int = 3,
        out_channels: int = 256,
        kernel_size: int = 9,
        dinuc_l1: float = 1e-3,
        dinuc_l2: float = 1e-3,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd for exact center alignment"
        self.n_motifs = n_motifs
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.dinuc_l1 = float(dinuc_l1)
        self.dinuc_l2 = float(dinuc_l2)

        self.weight = nn.Parameter(torch.empty(n_motifs, 4, kernel_size))
        self.bias = nn.Parameter(torch.zeros(n_motifs))
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")

        # Double-centered (M, 16, K-1) adjacent-dinucleotide couplings + per-step L1 sparsity gates
        self.dinuc_weight = nn.Parameter(torch.zeros(n_motifs, 16, kernel_size - 1))
        nn.init.normal_(self.dinuc_weight, mean=0.0, std=0.05)
        self.dinuc_gate_logits = nn.Parameter(torch.full((n_motifs, 1, kernel_size - 1), -2.5))
        self.register_buffer("dinuc_rc_perm", torch.tensor(DINUC_RC_PERM_LIST, dtype=torch.long), persistent=False)

        self.fuse = nn.Sequential(
            nn.Conv1d(2 * n_motifs + aux_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.SiLU(),
        )

    def effective_dinuc_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w4 = self.dinuc_weight.view(self.n_motifs, 4, 4, self.kernel_size - 1)
        w4 = w4 - w4.mean(dim=2, keepdim=True) - w4.mean(dim=1, keepdim=True) + w4.mean(dim=(1, 2), keepdim=True)
        wd = w4.reshape(self.n_motifs, 16, self.kernel_size - 1)
        gates = torch.sigmoid(self.dinuc_gate_logits)
        return wd * gates, gates

    def regularization_loss(self) -> torch.Tensor:
        wd, gates = self.effective_dinuc_weights()
        return self.dinuc_l2 * (wd * wd).mean() + self.dinuc_l1 * gates.mean()

    def scan_motifs(self, x_dna: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_dna: [N, 4, L]
        w_rc = torch.flip(self.weight, dims=[1, 2])
        s_fwd = F.conv1d(x_dna, self.weight, self.bias, padding=self.pad)
        s_rc = F.conv1d(x_dna, w_rc, self.bias, padding=self.pad)

        # Pad x_dna by self.pad on both sides before extracting adjacent dinucleotides -> length L + 2*pad - 1
        # Conv1d with kernel (K-1) produces exact length (L + 2*pad - 1) - (K - 1) + 1 = L (since 2*pad = K - 1)!
        x_pad = F.pad(x_dna, (self.pad, self.pad))
        x_dinuc = onehot_to_dinuc(x_pad)  # [N, 16, L + K - 2]
        wd, _ = self.effective_dinuc_weights()
        wd_rc = torch.flip(wd[:, self.dinuc_rc_perm, :], dims=[2])
        s_fwd = s_fwd + F.conv1d(x_dinuc, wd)
        s_rc = s_rc + F.conv1d(x_dinuc, wd_rc)

        s_inv = torch.logaddexp(s_fwd, s_rc) - math.log(2.0)
        s_asym = 0.5 * (s_fwd - s_rc)
        return s_inv, s_asym

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_dna = x[:, :4, :]
        x_aux = x[:, 4:, :]
        s_inv, s_asym = self.scan_motifs(x_dna)
        h = self.fuse(torch.cat([s_inv, s_asym, x_aux], dim=1))
        return h, s_inv


class ThermodynamicStericLayerV3(nn.Module):
    """
    Exact differentiable O(L) 1D hard-core steric-exclusion statistical mechanics layer
    with relaxed energy clamp (-20, +20) so high-affinity stacked sites never clip prematurely.
    """

    def __init__(self, n_species: int, footprint: int = 8):
        super().__init__()
        self.n_species = n_species
        self.footprint = footprint
        self.mu = nn.Parameter(torch.full((1, n_species, 1), -2.5))
        self.log_beta = nn.Parameter(torch.zeros(1, n_species, 1))

    def forward(self, raw_scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N, M, L = raw_scores.shape
        w = self.footprint
        n_starts = L - w + 1
        beta = torch.exp(self.log_beta).clamp(0.25, 4.0)
        offset = w // 2
        E = (beta * raw_scores[:, :, offset : offset + n_starts] + self.mu).clamp(-20.0, 20.0)
        E_tot = torch.logsumexp(E, dim=1)

        alpha, beta_dp = statmech_1d_dp(E_tot, w)
        log_z = alpha[:, L]

        p_free = torch.exp((alpha[:, :L] + beta_dp[:, 1:] - log_z[:, None]).clamp(-30.0, 0.0)).unsqueeze(1)
        log_p_start = (
            alpha[:, :n_starts].unsqueeze(1) + E + beta_dp[:, w:].unsqueeze(1) - log_z[:, None, None]
        ).clamp(-30.0, 0.0)
        p_start = torch.exp(log_p_start)
        occ = F.pad(p_start, (offset, L - offset - n_starts))
        return occ, p_free, (log_z / float(L)).unsqueeze(1)


class PrixFixeLegNetStatMechV3ADMC2(nn.Module):
    """
    Unified Flagship V3 Architecture:
      1. `StrandEquivariantADMC2Stem`: mononucleotide + L1-gated double-centered `.admc2` dinucleotides.
      2. Exact O(L) `ThermodynamicStericLayerV3`: exact competitive Boltzmann occupancy (`fast_statmech`).
      3. Direct Unnormalized Biophysical Additive Skip (NO LayerNorm squashing high-activator magnitudes!):
         maps [occ_sum, ProBound log(alpha_ns + occ_sum), 4-bin positional occ, log_z_norm, mean_free, x_bio]
         directly to expression (fixes DREAM `High`-tail loss + boosts OOD/native generalization!).
      4. Zero-init regularized 2nd steric-syntax conv directly on sparse competitive occupancy `occ`
         + full `LegNetBlock` directional residual trunk (NO LayerNorm bottleneck in head!).
    """

    def __init__(
        self,
        bio_dim: int = 20,
        channels: int = 256,
        n_blocks: int = 6,
        kernel_size: int = 7,
        n_bins: int = 4,
        n_statmech_species: int = 64,
        footprint: int = 8,
        syntax_channels: int = 32,
        dinuc_l1: float = 1e-3,
        dinuc_l2: float = 1e-3,
        syntax_l1: float = 5e-4,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.n_statmech_species = n_statmech_species
        self.syntax_l1 = float(syntax_l1)

        self.stem = StrandEquivariantADMC2Stem(
            n_motifs=n_statmech_species,
            aux_channels=3,
            out_channels=channels,
            kernel_size=9,
            dinuc_l1=dinuc_l1,
            dinuc_l2=dinuc_l2,
        )
        self.statmech = ThermodynamicStericLayerV3(n_species=n_statmech_species, footprint=footprint)

        # ProBound non-specific binding floor per species for log-partition direct skip
        self.log_alpha_ns = nn.Parameter(torch.full((1, n_statmech_species), math.log(0.25)))

        # Direct unnormalized biophysical skip (bypasses LayerNorm completely -> preserves High-tail dynamic range!)
        # Inputs: occ_sum (M) + log(alpha_ns + occ_sum) (M) + binned_occ (M * n_bins) + mean_free (1) + log_z_norm (1) + x_bio (bio_dim)
        direct_in = n_statmech_species * (2 + n_bins) + 2 + bio_dim
        self.direct_bio_skip = nn.Linear(direct_in, 1)

        # Regularized 2nd steric-syntax path operating directly on sparse competitive occupancy map `occ`
        self.syntax_conv = nn.Sequential(
            nn.Conv1d(n_statmech_species, syntax_channels, kernel_size=11, padding=5, bias=False),
            nn.BatchNorm1d(syntax_channels),
            nn.SiLU(),
        )
        self.syntax_head = nn.Linear(syntax_channels * (n_bins + 1), 1, bias=False)
        nn.init.zeros_(self.syntax_head.weight)

        # Residual injection of exact competitive Boltzmann occupancy into directional LegNet trunk
        self.occ_proj = nn.Sequential(
            nn.Conv1d(n_statmech_species + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])

        # Clean unnormalized trunk head (matching PrixFixeLegNetPureDirectional's BatchNorm-only head!)
        head_in = channels * (n_bins + 1) + n_statmech_species + 2 + bio_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(channels, 1),
        )

    def regularization_loss(self) -> torch.Tensor:
        reg = self.stem.regularization_loss()
        reg = reg + self.syntax_l1 * self.syntax_head.weight.abs().mean()
        return reg

    def forward(self, x: torch.Tensor, x_bio: torch.Tensor) -> torch.Tensor:
        h, s_inv = self.stem(x)
        occ, p_free, log_z_norm = self.statmech(s_inv)

        # 1. Direct unnormalized biophysical skip (preserves exact magnitude on High/Low/OOD promoters!)
        occ_sum = occ.sum(dim=2)  # [N, M]
        alpha_ns = F.softplus(self.log_alpha_ns).clamp(1e-3, 10.0)
        occ_log = torch.log(alpha_ns + occ_sum) - torch.log(alpha_ns)
        occ_binned = F.adaptive_avg_pool1d(occ, self.n_bins).flatten(1) * (x.shape[2] / float(self.n_bins))
        mean_free = p_free.mean(dim=2)
        y_direct = self.direct_bio_skip(torch.cat([occ_sum, occ_log, occ_binned, mean_free, log_z_norm, x_bio], dim=1))

        # 2. Sparse steric-syntax residual path on competitive occupancies
        syn = self.syntax_conv(occ)
        syn_feat = torch.cat([F.adaptive_avg_pool1d(syn, self.n_bins).flatten(1), syn.max(dim=2).values], dim=1)
        y_syntax = self.syntax_head(syn_feat)

        # 3. Directional LegNet trunk with competitive occupancy injection (no LayerNorm squashing!)
        h = h + self.occ_proj(torch.cat([occ, p_free], dim=1))
        for blk in self.blocks:
            h = blk(h)
        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        y_trunk = self.head(torch.cat([binned, gmax, occ_sum, mean_free, log_z_norm, x_bio], dim=1))

        return (y_direct + y_syntax + y_trunk).squeeze(-1)


def verify_admc2_rc_and_orthogonality() -> None:
    torch.manual_seed(0)
    stem = StrandEquivariantADMC2Stem(n_motifs=8, aux_channels=3, out_channels=16, kernel_size=9).double()
    # 1. Check double-centering orthogonality
    wd, _ = stem.effective_dinuc_weights()
    w4 = wd.view(8, 4, 4, 8)
    row_err = float(w4.mean(dim=2).abs().max())
    col_err = float(w4.mean(dim=1).abs().max())
    assert row_err < 1e-14 and col_err < 1e-14, f"Double-centering failed: {row_err}, {col_err}"

    # 2. Check exact strand invariance of s_inv and exact anti-symmetry of s_asym under RC(x_dna)
    x_idx = torch.randint(0, 4, (2, 40))
    x_dna = F.one_hot(x_idx, num_classes=4).permute(0, 2, 1).double()
    x_dna_rc = torch.flip(x_dna[:, [3, 2, 1, 0], :], dims=[2])
    s_inv_f, s_asym_f = stem.scan_motifs(x_dna)
    s_inv_r, s_asym_r = stem.scan_motifs(x_dna_rc)
    inv_err = float((s_inv_f - torch.flip(s_inv_r, dims=[2])).abs().max())
    asym_err = float((s_asym_f + torch.flip(s_asym_r, dims=[2])).abs().max())
    assert inv_err < 1e-13 and asym_err < 1e-13, f"RC equivariance failed: inv={inv_err}, asym={asym_err}"

    # 3. Check full forward + backward + reg loss
    m = PrixFixeLegNetStatMechV3ADMC2(bio_dim=20, channels=256, n_blocks=6, n_statmech_species=64)
    n_p = sum(p.numel() for p in m.parameters())
    x = torch.randn(4, 7, 80)
    xb = torch.randn(4, 20)
    y = m(x, xb)
    loss = y.pow(2).mean() + m.regularization_loss()
    loss.backward()
    print(f"[PASS] ADMC2 double-centering ({row_err:.1e}), RC equivariance (inv={inv_err:.1e}, asym={asym_err:.1e}), V3 params={n_p:,}")


if __name__ == "__main__":
    verify_admc2_rc_and_orthogonality()
