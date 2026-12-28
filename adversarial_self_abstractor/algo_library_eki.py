"""Scale 3 — Algorithm-Mined `EKI:algo_library` (Universal Scientific Algorithms Too Large for Flat FQW).

Wraps established, higher-description-length scientific/mathematical algorithms as soft,
revisable, MDL-gated `EKIPrior` modules (`source = "EKI:algo_library"`), unifying:
  1. `GrandCanonicalOrder1Module`: Fiber-seq `Order1Factor` grand-canonical Boltzmann pooling
     `log(1 + mean exp(beta * (s - mu)))` with optional involution symmetry.
  2. `OrthogonalOrder2LagModule`: Fiber-seq double-centered (strictly Order-1-orthogonal)
     lag-Delta pairwise contraction `W2[a, b, j]` across `(j, j + lag)`.
  3. `HierarchicalPairwiseContactModule`: low-rank factorized sparse pairwise coupling
     `U_p V_p^T` on active contact pairs (prevents C^2=400 overfitting per pair in proteins!).
  4. `SpectralFFTPeriodicModule`: 1D real-FFT spectral power filter capturing long-range
     periodicity / nucleosome phasing in O(L log L) where local windows fail.
  5. `SemiMarkov1DAdapter`: clean adapter around `divergence_residual_proposer.SemiMarkov1DStatMech`
     for exact O(L * l_max) 1D non-overlapping variable-width spacing potentials V(l).
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .divergence_residual_proposer import SemiMarkov1DStatMech
from .eki import EKIPrior
from .neural_algebraic_abstractor import (
    apply_involution_w1,
    apply_involution_w2,
    center_w1,
    double_center_w2,
    make_pair_features,
)


class GrandCanonicalOrder1Module(nn.Module):
    """Grand-canonical Boltzmann Order-1 local operator:
        phi(X) = log(1 + mean_{pos, strand} exp(beta * (conv1d(X, W1) - mu)))
    Unifies unbound reference state (+1 inside log) and chemical potential mu.
    """

    def __init__(self, C: int, L: int, width: int = 8, involution: tuple[int, ...] | None = None):
        super().__init__()
        self.C = int(C)
        self.L = int(L)
        self.width = min(int(width), L)
        self.involution = list(involution) if involution is not None else None
        self.W1 = nn.Parameter(torch.randn(C, self.width) * 0.2)
        self.log_beta = nn.Parameter(torch.tensor(math.log(2.5)))
        self.mu = nn.Parameter(torch.tensor(1.0))
        self.out_scale = nn.Parameter(torch.ones(1))
        self.out_bias = nn.Parameter(torch.zeros(1))

    def spatial_map(self, X: torch.Tensor) -> torch.Tensor:
        """Return per-position grand-canonical occupancy score map (B, L - width + 1)."""
        W1c = center_w1(self.W1)
        s_fwd = F.conv1d(X, W1c.unsqueeze(0)).squeeze(1)  # (B, L_w)
        beta = torch.clamp(self.log_beta.exp(), 0.5, 6.0)
        z_fwd = torch.clamp(beta * (s_fwd - self.mu), -20.0, 20.0)
        if self.involution is not None:
            W1_inv = apply_involution_w1(W1c, self.involution)
            s_rev = F.conv1d(X, W1_inv.unsqueeze(0)).squeeze(1)
            z_rev = torch.clamp(beta * (s_rev - self.mu), -20.0, 20.0)
            return torch.log1p(0.5 * (torch.exp(z_fwd) + torch.exp(z_rev)))
        return torch.log1p(torch.exp(z_fwd))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        W1c = center_w1(self.W1)
        s_fwd = F.conv1d(X, W1c.unsqueeze(0)).squeeze(1)
        beta = torch.clamp(self.log_beta.exp(), 0.5, 6.0)
        if self.involution is not None:
            W1_inv = apply_involution_w1(W1c, self.involution)
            s_rev = F.conv1d(X, W1_inv.unsqueeze(0)).squeeze(1)
            s_all = torch.cat([s_fwd, s_rev], dim=-1)
        else:
            s_all = s_fwd
        z = torch.clamp(beta * (s_all - self.mu), -20.0, 20.0)
        # log(1 + mean(exp(z))) computed stably
        m = z.max(dim=-1).values
        lme = m + torch.log(torch.exp(z - m.unsqueeze(-1)).mean(dim=-1) + 1e-12)
        gc = F.softplus(lme)  # log(1 + exp(lme)) = log(1 + mean(exp(z)))!
        return self.out_scale * gc + self.out_bias


class OrthogonalOrder2LagModule(nn.Module):
    """Double-centered (strictly Order-1-orthogonal) lag-Delta pairwise local operator
    inspired by `neural_algebraic_abstractor.Order2Factor(lag)`.
    Discovers adjacent dinucleotides (lag=1) or arbitrary lag-Delta local couplings (lag=2,3,...).
    """

    def __init__(self, C: int, L: int, width: int = 8, lag: int = 1, involution: tuple[int, ...] | None = None):
        super().__init__()
        self.C = int(C)
        self.L = int(L)
        self.width = min(int(width), L)
        self.lag = min(int(lag), max(1, self.width - 1))
        self.involution = list(involution) if involution is not None else None
        self.W1 = nn.Parameter(torch.randn(C, self.width) * 0.15)
        self.W2 = nn.Parameter(torch.randn(C, C, max(1, self.width - self.lag)) * 0.08)
        self.log_beta = nn.Parameter(torch.tensor(math.log(2.5)))
        self.mu = nn.Parameter(torch.tensor(1.0))
        self.out_scale = nn.Parameter(torch.ones(1))
        self.out_bias = nn.Parameter(torch.zeros(1))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        W1c = center_w1(self.W1)
        W2c = double_center_w2(self.W2)
        P_x = make_pair_features(X, self.lag)  # (B, C*C, L - lag)
        k2 = W2c.reshape(1, self.C * self.C, -1)
        s_fwd = F.conv1d(X, W1c.unsqueeze(0)).squeeze(1) + F.conv1d(P_x, k2).squeeze(1)
        if self.involution is not None:
            W1_inv = apply_involution_w1(W1c, self.involution)
            W2_inv = apply_involution_w2(W2c, self.involution)
            k2_inv = W2_inv.reshape(1, self.C * self.C, -1)
            s_rev = F.conv1d(X, W1_inv.unsqueeze(0)).squeeze(1) + F.conv1d(P_x, k2_inv).squeeze(1)
            s_all = torch.cat([s_fwd, s_rev], dim=-1)
        else:
            s_all = s_fwd
        beta = torch.clamp(self.log_beta.exp(), 0.5, 6.0)
        z = torch.clamp(beta * (s_all - self.mu), -20.0, 20.0)
        m = z.max(dim=-1).values
        lme = m + torch.log(torch.exp(z - m.unsqueeze(-1)).mean(dim=-1) + 1e-12)
        return self.out_scale * F.softplus(lme) + self.out_bias


class HierarchicalPairwiseContactModule(nn.Module):
    """Low-rank hierarchical sparse pairwise contact operator for high-alphabet domains (e.g. C=20 proteins).

    Factorizes each contact pair (i, j) into rank-r bilinear channels `U_p in R^{C x r}`,
    `V_p in R^{C x r}` (only `2*C*r` params per pair instead of `C^2`, preventing C=20 overfitting!),
    designed to compose cleanly INSIDE a latent Boltzmann free-energy envelope!
    """

    def __init__(self, C: int, L: int, pairs: list[tuple[int, int]], rank: int = 2):
        super().__init__()
        self.C = int(C)
        self.L = int(L)
        self.pairs = [(int(i), int(j)) for i, j in pairs]
        self.rank = int(rank)
        P = max(1, len(self.pairs))
        self.U = nn.Parameter(torch.randn(P, C, rank) * 0.08)
        self.V = nn.Parameter(torch.randn(P, C, rank) * 0.08)
        self.pair_gate = nn.Parameter(torch.ones(P) * 0.5)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(X.shape[0], device=X.device, dtype=X.dtype) + self.bias
        for p_idx, (i_p, j_p) in enumerate(self.pairs):
            ui = torch.einsum("bc,cr->br", X[:, :, i_p], self.U[p_idx])
            vj = torch.einsum("bc,cr->br", X[:, :, j_p], self.V[p_idx])
            out = out + self.pair_gate[p_idx] * (ui * vj).sum(dim=-1)
        return out


class SpectralFFTPeriodicModule(nn.Module):
    """Normalized 1D Real-FFT Spectral Shape Operator (O(L log L)):
    Detects long-range spatial periodicities / array phasing while excluding DC (freq 0)
    and normalizing by signal RMS energy so it CANNOT cheat by counting active-mutation
    norm/order (preventing the single-vs-double shortcut caught on cold GB1!).
    """

    def __init__(self, C: int, L: int, max_freqs: int | None = None):
        super().__init__()
        self.C = int(C)
        self.L = int(L)
        n_f = max(1, L // 2)  # exclude freq 0 (DC)
        self.n_keep = min(int(max_freqs), n_f) if max_freqs is not None else n_f
        self.ch_proj = nn.Parameter(torch.randn(2, C) * 0.4)
        self.freq_w = nn.Parameter(torch.zeros(2, self.n_keep))
        self.out_bias = nn.Parameter(torch.zeros(1))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # X: (B, C, L) -> projected 1D signals (B, 2, L), zero-mean & L2-normalized!
        sig = torch.einsum("kc,bcl->bkl", self.ch_proj, X)
        sig = sig - sig.mean(dim=-1, keepdim=True)
        rms = torch.sqrt((sig ** 2).mean(dim=-1, keepdim=True) + 1e-4)
        sig_norm = sig / rms
        # Exclude DC component [:, :, 0] -> pure normalized spectral shape!
        spec = torch.fft.rfft(sig_norm, dim=-1).abs()[:, :, 1 : 1 + self.n_keep] / math.sqrt(float(self.L))
        return (spec * self.freq_w[None, :, :]).sum(dim=(1, 2)) + self.out_bias


class SharedPairwisePotentialModule(nn.Module):
    """Shared-Weight Low-Rank Pairwise Interaction Kernel (Miyazawa-Jernigan / Graph-Conv Style).

    Pools statistical power across ALL local sequence-neighbor pairs (|i-j| in 1..max_lag)
    and optional long-range active contact pairs using ONE shared symmetric low-rank channel
    interaction matrix `M = U U^T - V V^T` (rank r, only `2*C*r` parameters total instead of
    `C^2` per pair!) — solving the ~3-doubles-per-pair undersampling wall caught on cold GB1.
    """

    def __init__(
        self,
        C: int,
        L: int,
        contact_pairs: list[tuple[int, int]] | None = None,
        max_local_lag: int = 4,
        rank: int = 3,
    ):
        super().__init__()
        self.C = int(C)
        self.L = int(L)
        self.max_local_lag = min(int(max_local_lag), max(1, L - 1))
        self.rank = int(rank)
        self.contact_pairs = [(int(i), int(j)) for i, j in (contact_pairs or [])]

        # Shared symmetric indefinite channel interaction M = U U^T - V V^T in R^{C x C}
        self.U = nn.Parameter(torch.randn(C, rank) * 0.15)
        self.V = nn.Parameter(torch.randn(C, rank) * 0.15)
        self.lag_weights = nn.Parameter(torch.ones(self.max_local_lag) * 0.2)
        if self.contact_pairs:
            self.contact_gate = nn.Parameter(torch.ones(len(self.contact_pairs)) * 0.3)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # X: (B, C, L) -> project into shared rank-r factor spaces: (B, r, L)
        Zu = torch.einsum("bcl,cr->brl", X, self.U)
        Zv = torch.einsum("bcl,cr->brl", X, self.V)
        out = torch.zeros(X.shape[0], device=X.device, dtype=X.dtype) + self.bias

        # 1. Local sequence-neighbor interactions pooled across ALL positions i = 0..L-d-1
        for d in range(1, self.max_local_lag + 1):
            pair_u = (Zu[:, :, :-d] * Zu[:, :, d:]).sum(dim=(1, 2))
            pair_v = (Zv[:, :, :-d] * Zv[:, :, d:]).sum(dim=(1, 2))
            out = out + self.lag_weights[d - 1] * (pair_u - pair_v)

        # 2. Optional long-range active contact pairs (blind Hessian or 3D PDB) sharing the same physics!
        if self.contact_pairs:
            for p_idx, (i_p, j_p) in enumerate(self.contact_pairs):
                pu = (Zu[:, :, i_p] * Zu[:, :, j_p]).sum(dim=-1)
                pv = (Zv[:, :, i_p] * Zv[:, :, j_p]).sum(dim=-1)
                out = out + self.contact_gate[p_idx] * (pu - pv)

        return out


def build_algo_library_eki_priors(
    C: int,
    L: int,
    contact_pairs: list[tuple[int, int]] | None = None,
    involution: tuple[int, ...] | None = None,
    local_w: int = 8,
    include_spectral: bool = True,
    include_order2_lags: tuple[int, ...] = (1, 2),
) -> list[EKIPrior]:
    """Build the curated Scale-3 `EKI:algo_library` priors for any 1D (C, L) domain."""
    priors: list[EKIPrior] = [
        EKIPrior(
            name="AlgoLib_GrandCanonical_Order1",
            kind="custom_module",
            payload=lambda c, l: GrandCanonicalOrder1Module(c, l, width=local_w, involution=involution),
            source="EKI:algo_library",
            rationale="Grand-canonical Boltzmann Order-1 local energy log(1 + mean exp(beta*(s-mu)))",
            citation="neural_algebraic_abstractor.Order1Factor (Fiber-seq thread)",
        ),
    ]
    for lag in include_order2_lags:
        if lag < local_w:
            priors.append(
                EKIPrior(
                    name=f"AlgoLib_Orthogonal_Order2_Lag{lag}",
                    kind="custom_module",
                    payload=lambda c, l, _lag=lag: OrthogonalOrder2LagModule(
                        c, l, width=local_w, lag=_lag, involution=involution
                    ),
                    source="EKI:algo_library",
                    rationale=f"Double-centered Order-1-orthogonal lag-{lag} pairwise local coupling",
                    citation="neural_algebraic_abstractor.Order2Factor (Fiber-seq thread)",
                )
            )
    if include_spectral and L >= 12:
        priors.append(
            EKIPrior(
                name="AlgoLib_SpectralFFT_Periodic",
                kind="custom_module",
                payload=lambda c, l: SpectralFFTPeriodicModule(c, l),
                source="EKI:algo_library",
                rationale="DC-free RMS-normalized O(L log L) 1D real-FFT spectral shape filter",
                citation="Cooley-Tukey FFT; spectral nucleosome/helical phasing",
            )
        )
    # Always include SharedPairwisePotentialModule (pools local |i-j|<=4 + optional long-range contacts!)
    priors.append(
        EKIPrior(
            name="AlgoLib_SharedPairwisePotential",
            kind="custom_module",
            payload=lambda c, l, _cp=contact_pairs: SharedPairwisePotentialModule(
                c, l, contact_pairs=_cp, max_local_lag=4, rank=3
            ),
            source="EKI:algo_library",
            rationale="Shared low-rank symmetric pairwise kernel M=UU^T-VV^T pooled across local neighbors + active contacts",
            citation="Miyazawa-Jernigan contact potentials; shared-weight pairwise graph convolution",
        )
    )
    if contact_pairs:
        priors.append(
            EKIPrior(
                name="AlgoLib_HierarchicalLowRankContacts",
                kind="custom_module",
                payload=lambda c, l: HierarchicalPairwiseContactModule(c, l, pairs=contact_pairs, rank=2),
                source="EKI:algo_library",
                rationale=f"Per-pair rank-2 sparse pairwise contacts on {len(contact_pairs)} active pairs",
                citation="Low-rank sparse epistasis; GRB2-SH3 H5-MDL",
            )
        )
    return priors


def make_semimarkov_1d_model(
    width_prior: int,
    max_linker: int = 80,
    linker_potential: np.ndarray | None = None,
) -> SemiMarkov1DStatMech:
    """Factory exposing the merged exact 1D Semi-Markov Boltzmann Transfer Matrix (`SemiMarkov1DStatMech`)
    as part of the Scale-3 Algorithm Library for multi-kb 1D occupancy / phasing tasks."""
    return SemiMarkov1DStatMech(
        object_widths=[int(width_prior)],
        max_linker=int(max_linker),
        linker_potential=linker_potential,
    )
