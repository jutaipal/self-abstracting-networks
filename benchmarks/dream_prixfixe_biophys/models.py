"""
Shared DREAM PrixFixe / LegNet Backbones: Pure vs. Biophysical-Upgraded.

Used identically by:
  - Stage 1 (CPU matched-N Panel 2 GAME benchmark: `stage1_prixfixe_biophys_game.py`)
  - Stage 2 (GPU 6.7M DREAM official training & 71,103 private-leaderboard pipeline:
             `train_dream_6m_gpu.py`)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RC_MAP = {"A": "T", "C": "G", "G": "C", "T": "A"}
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def encode_dna_and_pos_channels(dna_list: List[str], include_biophys: bool = False) -> torch.Tensor:
    """
    Encode DNA sequences of equal length L into [N, C, L] float32:
      - Channels 0..3: A, C, G, T one-hot
      - Channel 4: normalized axial position in [-1, +1] (TSS distance coordinate)
      - If `include_biophys=True`:
          - Channel 5: per-base local A/T homopolymer run length / 8.0 (nucleosome exclusion)
          - Channel 6: per-base local 7-bp GC fraction
    """
    n = len(dna_list)
    L = len(dna_list[0])
    C = 7 if include_biophys else 5
    out = np.zeros((n, C, L), dtype=np.float32)
    pos_grid = np.linspace(-1.0, 1.0, L, dtype=np.float32)
    out[:, 4, :] = pos_grid[None, :]

    for i, seq in enumerate(dna_list):
        for j, ch in enumerate(seq):
            idx = BASE_TO_IDX.get(ch, -1)
            if idx >= 0:
                out[i, idx, j] = 1.0

    if include_biophys:
        # Per-base local A/T homopolymer run length (same-base A or T run)
        for i, seq in enumerate(dna_list):
            j = 0
            while j < L:
                ch = seq[j]
                if ch in ("A", "T"):
                    k = j + 1
                    while k < L and seq[k] == ch:
                        k += 1
                    run_val = min(k - j, 10) / 8.0
                    out[i, 5, j:k] = run_val
                    j = k
                else:
                    j += 1
        # Per-base local 7-bp GC fraction via box filter
        gc_base = out[:, 1, :] + out[:, 2, :]  # [N, L]
        gc_t = torch.from_numpy(gc_base).unsqueeze(1)
        gc_smooth = F.avg_pool1d(gc_t, kernel_size=7, stride=1, padding=3).squeeze(1).numpy()
        out[:, 6, :] = gc_smooth

    return torch.from_numpy(out)


def rc_tensor_with_channels(x: torch.Tensor) -> torch.Tensor:
    """
    Reverse-complement [N, C, L] sequence tensor while flipping DNA channels (0..3 -> 3..0),
    negating positional coordinate channel 4, and spatially reversing biophysical channels (5..).
    """
    x_rev = torch.flip(x, dims=[2]).clone()
    x_rev[:, :4, :] = x_rev[:, [3, 2, 1, 0], :]
    x_rev[:, 4, :] = -x_rev[:, 4, :]
    return x_rev


class SqueezeExcite1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=2)
        g = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(2)
        return x * g


class LegNetBlock(nn.Module):
    """Residual depthwise-separable Conv1d + Squeeze-and-Excitation block (DREAM LegNet/PrixFixe)."""

    def __init__(self, channels: int, kernel_size: int = 7, expansion: int = 2, dropout: float = 0.1):
        super().__init__()
        mid = channels * expansion
        self.pw1 = nn.Conv1d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(mid)
        self.dw = nn.Conv1d(mid, mid, kernel_size=kernel_size, padding=kernel_size // 2, groups=mid, bias=False)
        self.bn2 = nn.BatchNorm1d(mid)
        self.se = SqueezeExcite1D(mid)
        self.pw2 = nn.Conv1d(mid, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.pw1(x)))
        h = F.silu(self.bn2(self.dw(h)))
        h = self.se(h)
        h = self.drop(self.bn3(self.pw2(h)))
        return F.silu(x + h)


class PrixFixeLegNetPure(nn.Module):
    """Pure DREAM PrixFixe / LegNet-style positional backbone (5 input channels: DNA + position)."""

    def __init__(self, channels: int = 64, n_blocks: int = 3, kernel_size: int = 7, n_bins: int = 4):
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
            nn.Dropout(0.25),
            nn.Linear(channels, 1),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        # Positional-binned mean pooling + global max pooling (preserves TSS-distance resolution)
        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        return torch.cat([binned, gmax], dim=1)

    def forward(self, x: torch.Tensor, x_bio: torch.Tensor | None = None) -> torch.Tensor:
        if self.training:
            flip = torch.rand(x.shape[0], device=x.device) < 0.5
            x_in = torch.where(flip[:, None, None], rc_tensor_with_channels(x), x)
            return self.head(self._encode(x_in)).squeeze(-1)
        f_fwd = self._encode(x)
        f_rc = self._encode(rc_tensor_with_channels(x))
        return self.head(0.5 * (f_fwd + f_rc)).squeeze(-1)


class PrixFixeLegNetBiophys(nn.Module):
    """
    DREAM PrixFixe / LegNet + Our Biophysical Upgrades:
      1. 7 input channels: DNA (4) + axial position (1) + per-base poly(dA:dT) run (1) + local GC (1).
      2. Positional-binned biophysical `logsumexp` partition-function pooling (learnable beta per
         channel across `n_bins` spatial zones) + global `logsumexp` + global mean.
      3. Direct global dinucleotide + poly(dA:dT) nucleosome-exclusion skip connection.
    """

    def __init__(self, bio_dim: int = 20, channels: int = 64, n_blocks: int = 3, kernel_size: int = 7, n_bins: int = 4):
        super().__init__()
        self.n_bins = n_bins
        self.stem = nn.Sequential(
            nn.Conv1d(7, channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])
        self.log_beta = nn.Parameter(torch.zeros(channels))
        head_in = channels * (n_bins + 2) + bio_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(channels, 1),
        )
        self.bio_skip = nn.Linear(bio_dim, 1)

    def _positional_lse_pool(self, h: torch.Tensor) -> torch.Tensor:
        # h: [N, C, L]
        N, C, L = h.shape
        beta = torch.exp(self.log_beta).clamp(0.3, 4.0)[None, :, None]
        # Global partition-function logsumexp + mean
        g_lse = torch.logsumexp(beta * h, dim=2) / beta.squeeze(2)
        g_mean = h.mean(dim=2)
        # Positional-binned partition-function logsumexp (preserves TSS-distance & motif tiling!)
        bin_w = L // self.n_bins
        bins = []
        for b in range(self.n_bins):
            s = b * bin_w
            e = L if b == self.n_bins - 1 else (b + 1) * bin_w
            sub = h[:, :, s:e]
            bins.append(torch.logsumexp(beta * sub, dim=2) / beta.squeeze(2))
        return torch.cat(bins + [g_lse, g_mean], dim=1)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self._positional_lse_pool(h)

    def forward(self, x: torch.Tensor, x_bio: torch.Tensor) -> torch.Tensor:
        if self.training:
            flip = torch.rand(x.shape[0], device=x.device) < 0.5
            x_in = torch.where(flip[:, None, None], rc_tensor_with_channels(x), x)
            f_seq = self._encode(x_in)
        else:
            f_fwd = self._encode(x)
            f_rc = self._encode(rc_tensor_with_channels(x))
            f_seq = 0.5 * (f_fwd + f_rc)
        out = self.head(torch.cat([f_seq, x_bio], dim=1)) + self.bio_skip(x_bio)
        return out.squeeze(-1)
