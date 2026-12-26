"""
PrixFixe / LegNet V2: Directional Strand-Equivariant Stem + Differentiable O(L)
Thermodynamic Steric-Exclusion Partition-Function Layer (`TFin3D` statmech).

Two principled biophysical upgrades over Stage 1 (`models.py`):
  1. `StrandEquivariantStem`:
     Scans every learned DNA motif filter W and its exact reverse-complement RC(W)
     at each base position t WITHOUT flipping the 5'->3' promoter axis.
     Preserves exact TSS-distance orientation (fixing the whole-promoter RC-flip
     blurring in Stage 1) while guaranteeing exact double-stranded TF recognition
     and retaining directional strand-asymmetry (s_fwd - s_rc) for oriented elements
     (TATA, Inr, oriented GRFs).
  2. `ThermodynamicStericLayer`:
     Exact differentiable O(L) 1D hard-core steric-exclusion statistical mechanics
     partition function (vectorised PyTorch forward-backward DP in log-space).
     Given per-position motif binding energies E[N, M, L] and footprint width w,
     computes exact competitive Boltzmann binding probabilities P_m(s), exact
     free-DNA accessibility P_free(t) = exp(alpha[t] + beta[t+1] - logZ), and
     sequence-level free energy logZ = alpha[L].
     Exact to < 1e-12 vs. brute-force 2^K enumeration on small L, and fully
     differentiable via standard PyTorch autograd.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import LegNetBlock


class StrandEquivariantStem(nn.Module):
    """
    Double-stranded DNA motif scanner that preserves 5'->3' TSS directionality.

    For each DNA motif filter W_c in R^{4 x K}:
      - Forward score: s_fwd = Conv1d(x_dna, W)
      - Reverse-complement score: s_rc = Conv1d(x_dna, RC(W))
        where RC(W) flips both base channels [A,C,G,T]->[T,G,C,A] and spatial axis.
      - Strand-invariant Boltzmann affinity: logaddexp(s_fwd, s_rc)
      - Strand-oriented asymmetry: 0.5 * (s_fwd - s_rc)
    Non-DNA positional/biophysical channels (pos, polyAT, local GC) are fused
    preserving exact 5'->3' promoter orientation.
    """

    def __init__(
        self,
        n_motifs: int = 32,
        aux_channels: int = 3,
        out_channels: int = 48,
        kernel_size: int = 9,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.weight = nn.Parameter(torch.empty(n_motifs, 4, kernel_size))
        self.bias = nn.Parameter(torch.zeros(n_motifs))
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")
        # Fuse strand-invariant (n_motifs) + strand-asymmetry (n_motifs) + aux_channels
        self.fuse = nn.Sequential(
            nn.Conv1d(2 * n_motifs + aux_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.SiLU(),
        )
        self.n_motifs = n_motifs

    def scan_motifs(self, x_dna: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (s_inv, s_asym), each [N, n_motifs, L]."""
        w_rc = torch.flip(self.weight, dims=[1, 2])
        s_fwd = F.conv1d(x_dna, self.weight, self.bias, padding=self.pad)
        s_rc = F.conv1d(x_dna, w_rc, self.bias, padding=self.pad)
        s_inv = torch.logaddexp(s_fwd, s_rc) - math.log(2.0)
        s_asym = 0.5 * (s_fwd - s_rc)
        return s_inv, s_asym

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [N, 4 + aux_channels, L]
        Returns:
          h:     [N, out_channels, L] fused directional representation
          s_inv: [N, n_motifs, L]     strand-invariant motif log-affinities
        """
        x_dna = x[:, :4, :]
        x_aux = x[:, 4:, :]
        s_inv, s_asym = self.scan_motifs(x_dna)
        h = self.fuse(torch.cat([s_inv, s_asym, x_aux], dim=1))
        return h, s_inv


class ThermodynamicStericLayer(nn.Module):
    """
    Exact differentiable O(L) 1D hard-core steric-exclusion statistical mechanics layer.

    State space on sequence of length L:
      - Unbound step t -> t+1 with energy 0.
      - Bound TF species m (footprint width w) starting at s (occupying [s, s+w))
        with energy E_m(s) = beta * raw_score_m(s) + mu_m, clamped for numerical stability.

    Exact forward-backward DP in log-space:
      alpha[0] = 0
      alpha[t] = logaddexp(alpha[t-1], alpha[t-w] + E_tot(t-w))   for t >= w
      beta[L]  = 0
      beta[t]  = logaddexp(beta[t+1],  beta[t+w]  + E_tot(t))     for t <= L-w
      logZ     = alpha[L]

    Outputs:
      - occ_start: [N, M, L]  exact marginal binding probability P(TF m starts at s)
                              (zero-padded on the last w-1 positions)
      - p_free:    [N, 1, L]  exact base-level unbound probability exp(alpha[t]+beta[t+1]-logZ)
      - log_z:     [N, 1]     exact sequence log-partition function / L
    """

    def __init__(self, n_species: int, footprint: int = 8):
        super().__init__()
        self.n_species = n_species
        self.footprint = footprint
        # Learnable chemical potential mu_m (initialized negative so baseline occupancy is sparse)
        self.mu = nn.Parameter(torch.full((1, n_species, 1), -2.5))
        # Learnable inverse temperature per species
        self.log_beta = nn.Parameter(torch.zeros(1, n_species, 1))

    def forward(self, raw_scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # raw_scores: [N, M, L]
        N, M, L = raw_scores.shape
        w = self.footprint
        n_starts = L - w + 1
        assert n_starts > 0, f"Sequence length {L} < footprint {w}"

        beta = torch.exp(self.log_beta).clamp(0.25, 4.0)
        # Center-align footprint [s, s+w) to score at s + w//2
        offset = w // 2
        E = (beta * raw_scores[:, :, offset : offset + n_starts] + self.mu).clamp(-15.0, 15.0)
        # Combined binding energy across all M competing species at each start s: [N, n_starts]
        E_tot = torch.logsumexp(E, dim=1)

        # Forward pass: alpha[0..L]
        alpha_list = [raw_scores.new_zeros((N,))]
        for t in range(1, L + 1):
            prev = alpha_list[t - 1]
            if t >= w:
                bound = alpha_list[t - w] + E_tot[:, t - w]
                alpha_list.append(torch.logaddexp(prev, bound))
            else:
                alpha_list.append(prev)
        alpha = torch.stack(alpha_list, dim=1)  # [N, L+1]
        log_z = alpha[:, L]  # [N]

        # Backward pass: beta_dp[0..L]
        beta_list = [None] * (L + 1)
        beta_list[L] = raw_scores.new_zeros((N,))
        for t in range(L - 1, -1, -1):
            nxt = beta_list[t + 1]
            if t + w <= L:
                bound = beta_list[t + w] + E_tot[:, t]
                beta_list[t] = torch.logaddexp(nxt, bound)
            else:
                beta_list[t] = nxt
        beta_dp = torch.stack(beta_list, dim=1)  # [N, L+1]

        # Exact base-level free DNA probability: P(base t unbound) = exp(alpha[t] + beta_dp[t+1] - logZ)
        p_free = torch.exp((alpha[:, :L] + beta_dp[:, 1:] - log_z[:, None]).clamp(-30.0, 0.0)).unsqueeze(1)

        # Exact species-level start occupancy: P(m starts at s) = exp(alpha[s] + E_m(s) + beta_dp[s+w] - logZ)
        log_p_start = (
            alpha[:, :n_starts].unsqueeze(1)
            + E
            + beta_dp[:, w:].unsqueeze(1)
            - log_z[:, None, None]
        ).clamp(-30.0, 0.0)
        p_start = torch.exp(log_p_start)  # [N, M, n_starts]

        # Align back to [N, M, L] at footprint center
        occ = F.pad(p_start, (offset, L - offset - n_starts))
        return occ, p_free, (log_z / float(L)).unsqueeze(1)


class PrixFixeLegNetDirectional(nn.Module):
    """
    Ablation B (Fix #1 only):
    Pure DREAM LegNet blocks + StrandEquivariantStem preserving exact 5'->3' TSS orientation
    (no whole-promoter RC flipping). Uses 5 input channels (DNA + position).
    """

    def __init__(self, channels: int = 48, n_blocks: int = 2, kernel_size: int = 7, n_bins: int = 4):
        super().__init__()
        self.n_bins = n_bins
        self.stem = StrandEquivariantStem(
            n_motifs=channels // 2,
            aux_channels=1,
            out_channels=channels,
            kernel_size=9,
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

    def forward(self, x: torch.Tensor, x_bio: torch.Tensor | None = None) -> torch.Tensor:
        h, _ = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        return self.head(torch.cat([binned, gmax], dim=1)).squeeze(-1)


class PrixFixeLegNetStatMechV2(nn.Module):
    """
    Ablation C (Fix #1 + Fix #2):
    Directional StrandEquivariantStem + Differentiable O(L) ThermodynamicStericLayer
    + Calibrated Positional-Binned LogSumExp Pooling + Normalized Biophysical Skip.

    Input channels (7): DNA (4) + exact TSS axial position (1) + poly(dA:dT) run (1) + local GC (1).
    """

    def __init__(
        self,
        bio_dim: int = 20,
        channels: int = 48,
        n_blocks: int = 2,
        kernel_size: int = 7,
        n_bins: int = 4,
        n_statmech_species: int = 24,
        footprint: int = 8,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.stem = StrandEquivariantStem(
            n_motifs=n_statmech_species,
            aux_channels=3,
            out_channels=channels,
            kernel_size=9,
        )
        # Differentiable exact O(L) steric-exclusion partition function on first-layer motif affinities
        self.statmech = ThermodynamicStericLayer(n_species=n_statmech_species, footprint=footprint)
        # Fuse exact competitive occupancy [occ (M), p_free (1)] back into the LegNet trunk
        self.occ_proj = nn.Sequential(
            nn.Conv1d(n_statmech_species + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])
        self.log_beta = nn.Parameter(torch.zeros(channels))

        # Calibrated head: LayerNorm on pooled features prevents scale/mean drift from LSE + bio_skip
        head_in = channels * (n_bins + 2) + n_statmech_species + 2 + bio_dim
        self.head_norm = nn.LayerNorm(head_in)
        self.head = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(channels, 1),
        )

    def _positional_lse_pool(self, h: torch.Tensor) -> torch.Tensor:
        N, C, L = h.shape
        beta = torch.exp(self.log_beta).clamp(0.3, 4.0)[None, :, None]
        g_lse = torch.logsumexp(beta * h, dim=2) / beta.squeeze(2)
        g_mean = h.mean(dim=2)
        bin_w = L // self.n_bins
        bins = []
        for b in range(self.n_bins):
            s = b * bin_w
            e = L if b == self.n_bins - 1 else (b + 1) * bin_w
            sub = h[:, :, s:e]
            bins.append(torch.logsumexp(beta * sub, dim=2) / beta.squeeze(2))
        return torch.cat(bins + [g_lse, g_mean], dim=1)

    def forward(self, x: torch.Tensor, x_bio: torch.Tensor) -> torch.Tensor:
        h, s_inv = self.stem(x)
        occ, p_free, log_z_norm = self.statmech(s_inv)
        # Residual injection of exact competitive Boltzmann occupancy into LegNet trunk
        h = h + self.occ_proj(torch.cat([occ, p_free], dim=1))
        for blk in self.blocks:
            h = blk(h)

        f_lse = self._positional_lse_pool(h)
        # Global thermodynamic summary: expected total copies bound per species + mean free DNA + logZ/L
        occ_sum = occ.sum(dim=2)          # [N, M]
        mean_free = p_free.mean(dim=2)    # [N, 1]
        feats = self.head_norm(torch.cat([f_lse, occ_sum, mean_free, log_z_norm, x_bio], dim=1))
        return self.head(feats).squeeze(-1)


def verify_thermodynamic_steric_layer() -> Tuple[float, float, float]:
    """
    Exact unit verification of `ThermodynamicStericLayer` against brute-force enumeration
    on L=12, w=4, M=3, plus conservation-of-probability and autograd gradient check.
    Returns (max_logz_err, max_pfree_err, max_prob_conservation_err).
    """
    torch.manual_seed(0)
    L, w, M = 12, 4, 3
    layer = ThermodynamicStericLayer(n_species=M, footprint=w).double()
    raw = torch.randn(1, M, L, dtype=torch.float64, requires_grad=True)
    occ, p_free, log_z_norm = layer(raw)
    log_z_dp = float(log_z_norm.item() * L)

    # Brute-force enumeration over all valid non-overlapping configurations on [0..L-1]
    beta = torch.exp(layer.log_beta).clamp(0.25, 4.0)
    n_starts = L - w + 1
    offset = w // 2
    E = (beta * raw[:, :, offset : offset + n_starts] + layer.mu).clamp(-15.0, 15.0)[0].detach().numpy()

    configs = []  # list of (energy, occupied_mask_L, start_list)

    def dfs(pos: int, energy: float, mask: list, starts: list):
        if pos == L:
            configs.append((energy, list(mask), list(starts)))
            return
        # Option 0: unbound
        dfs(pos + 1, energy, mask + [0], starts)
        # Option 1..M: bind species m at pos
        if pos + w <= L:
            for m in range(M):
                dfs(pos + w, energy + float(E[m, pos]), mask + [1] * w, starts + [(m, pos)])

    dfs(0, 0.0, [], [])
    max_e = max(c[0] for c in configs)
    weights = [math.exp(c[0] - max_e) for c in configs]
    Z = sum(weights)
    log_z_bf = max_e + math.log(Z)

    p_free_bf = [0.0] * L
    for (e, mask, _), wt in zip(configs, weights):
        prob = wt / Z
        for t in range(L):
            if mask[t] == 0:
                p_free_bf[t] += prob

    p_free_dp = p_free[0, 0].detach().numpy()
    occ_dp = occ[0].detach().numpy()  # [M, L] aligned at s + offset
    # Conservation of probability at each base t: p_free[t] + sum_{s covers t} sum_m p(m starts at s) == 1
    cons_err = 0.0
    for t in range(L):
        covered = 0.0
        for s in range(max(0, t - w + 1), min(t, L - w) + 1):
            covered += float(occ_dp[:, s + offset].sum())
        cons_err = max(cons_err, abs(float(p_free_dp[t]) + covered - 1.0))

    # Verify autograd flows cleanly with finite gradients
    loss = occ.sum() + p_free.sum() + log_z_norm.sum()
    loss.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert layer.mu.grad is not None and torch.isfinite(layer.mu.grad).all()

    logz_err = abs(log_z_dp - log_z_bf)
    pfree_err = max(abs(float(p_free_dp[t]) - p_free_bf[t]) for t in range(L))
    assert logz_err < 1e-12, f"logZ mismatch: {logz_err}"
    assert pfree_err < 1e-12, f"p_free mismatch: {pfree_err}"
    assert cons_err < 1e-12, f"Conservation error: {cons_err}"
    return logz_err, pfree_err, cons_err


if __name__ == "__main__":
    import time

    lz, pf, ce = verify_thermodynamic_steric_layer()
    print(f"[PASS] ThermodynamicStericLayer exact vs brute-force: logZ_err={lz:.2e}, p_free_err={pf:.2e}, cons_err={ce:.2e}")

    # Benchmark forward+backward speed on CPU for batch=256, L=80
    model = PrixFixeLegNetStatMechV2(bio_dim=20, channels=48, n_blocks=2, n_statmech_species=24, footprint=8)
    n_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(256, 7, 80)
    xb = torch.randn(256, 20)
    t0 = time.perf_counter()
    y = model(x, xb)
    y.sum().backward()
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"[PASS] PrixFixeLegNetStatMechV2 ({n_params:,} params): 1 batch (256x80) fwd+bwd = {dt:.1f} ms")
