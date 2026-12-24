"""Controlled overlap-rule model family for testing filter overlap, steric exclusion, and clutter.

All motif-width models share the exact same PWM scan, per-filter sharpness/threshold parameterization,
and readout so differences isolate the overlap rule cleanly:
  1. short_kmer_cnn       - 2-layer overlapping W=5 RC-symmetric CNN (overlapping k-mer soup)
  2. motif_unconstrained  - W=14 conv1d + independent sigmoid occupancy sum (no overlap rule)
  3. motif_1d_steric      - W=14 conv1d + naive 1D footprint non-overlap (|dp| <= 6)
  4. motif_3d_learned     - W=14 conv1d + de novo learned 4-scalar 3D B-DNA helical pose
  5. motif_3d_pfmc2_prior - W=14 de novo PWMs + fixed PFMC2 3D helical clash kernel (M=24)
  6. motif_3d_pfmc2_full  - Supplied PFMC2 PWMs + 3D clash kernel + grazing-distance coop (prior ref)
  7. san_net_matrix       - self-abstracting-networks Net(method='G') unconstrained logsumexp + peer graph
  8. san_net_matrix_3d    - Net(method='G') peer graph fed by de novo learned 3D steric occupancy

Every model implements `overlap_diagnostics(x)` to measure local filter-overlap multiplicity per
base pair and correlate it directly with neutral-SNV clutter.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pfmc2_geometry import (
    build_1d_clash_kernel,
    build_differentiable_3d_clash_kernel,
    competitive_occupancy_torch,
)


def seqs_to_onehot(seqs: list[str], device: torch.device | str = 'cpu') -> torch.Tensor:
    lut = np.zeros(128, dtype=np.int64)
    lut[ord('A')] = 0
    lut[ord('C')] = 1
    lut[ord('G')] = 2
    lut[ord('T')] = 3
    arr = np.stack([lut[np.frombuffer(s.encode('ascii'), dtype=np.uint8)] for s in seqs], axis=0)
    t = torch.as_tensor(arr, dtype=torch.long, device=device)
    return F.one_hot(t, num_classes=4).permute(0, 2, 1).to(torch.float32)


def _compute_base_multiplicity(act_2m: torch.Tensor, width: int, seq_len: int, thr: float = 0.1) -> torch.Tensor:
    """Count simultaneously active (filter, strand, offset) windows covering each nucleotide (B, L)."""
    # act_2m: (B, 2M, P) where P = L - W + 1 (or L if padded).
    active = (act_2m > thr).to(torch.float32).sum(dim=1, keepdim=True)  # (B, 1, P)
    B, _, P = active.shape
    if P == seq_len:
        kernel = torch.ones((1, 1, width), device=act_2m.device, dtype=torch.float32)
        return F.conv1d(active, kernel, padding=width // 2)[:, 0, :seq_len]
    # Exact footprint coverage: an active window at start p covers bases [p, p + W - 1].
    kernel = torch.ones((1, 1, width), device=act_2m.device, dtype=torch.float32)
    return F.conv_transpose1d(active, kernel)[:, 0, :seq_len]


class ShortKmerCNN(nn.Module):
    """2-layer overlapping short-filter (W=5) RC-symmetric CNN (overlapping k-mer soup baseline)."""

    def __init__(self, out_dim: int, channels: int = 48, kernel_size: int = 5):
        super().__init__()
        self.kernel_size = kernel_size
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(4, channels, kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.head = nn.Linear(channels * 2, out_dim)

    def _encode_one(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = F.relu(self.conv1(x))
        h2 = F.relu(self.conv2(h1))
        feat = torch.cat([h2.mean(dim=2), h2.amax(dim=2)], dim=1)
        return feat, h2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_fwd, _ = self._encode_one(x)
        f_rev, _ = self._encode_one(x.flip((1, 2)))
        return self.head(0.5 * (f_fwd + f_rev))

    @torch.no_grad()
    def overlap_diagnostics(self, x: torch.Tensor) -> dict[str, Any]:
        _, h_fwd = self._encode_one(x)
        _, h_rev = self._encode_one(x.flip((1, 2)))
        # Normalize activity scale relative to per-channel 90th percentile on batch so threshold is comparable.
        h = torch.cat([h_fwd, h_rev.flip(2)], dim=1)  # (B, 2C, L)
        scale = h.amax(dim=(0, 2), keepdim=True).clamp(min=1e-4)
        h_norm = h / scale
        mult = _compute_base_multiplicity(h_norm, self.kernel_size, x.shape[2], thr=0.15)
        return dict(
            per_pos_multiplicity=mult,
            mean_base_multiplicity=float(mult.mean().item()),
            p99_base_multiplicity=float(torch.quantile(mult.reshape(-1), 0.99).item()),
            active_events_per_seq=float((h_norm > 0.15).to(torch.float32).sum(dim=(1, 2)).mean().item()),
        )


class MotifOccupancyNet(nn.Module):
    """Unified motif-width binding occupancy architecture isolating the overlap rule cleanly.

    Modes:
      - 'unconstrained': p = sigmoid(E), no clash kernel (independent additive over positions & filters)
      - 'within_max':    p = sigmoid(E) then per-motif max over positions/strands (kills shifted self-flanks, no cross-filter exclusion)
      - '1d_steric':     p = competitive_occupancy(E, C_1d) with naive 1D footprint |dp| <= 6
      - '3d_learned':    p = competitive_occupancy(E, C_3d(pos, phi, r, R)) learned de novo (4 scalars/filter)
      - '3d_pfmc2':      p = competitive_occupancy(E, C_3d_fixed) using TFin3D PFMC2 geometry
    """

    def __init__(
        self,
        out_dim: int,
        n_motifs: int = 32,
        width: int = 14,
        mode: str = 'unconstrained',
        max_dp: int = 8,
        n_iters: int = 3,
        fixed_clash_kernel: np.ndarray | None = None,
        init_pwms: np.ndarray | None = None,
        freeze_pwms: bool = False,
        init_tau: np.ndarray | None = None,
        use_dimer_coop: bool = False,
        dimer_specs: list[dict] | None = None,
        footprint_1d_half: int = 6,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.M = n_motifs
        self.width = width
        self.mode = mode
        self.max_dp = max_dp
        self.n_iters = n_iters
        self.use_dimer_coop = use_dimer_coop
        self.dimer_specs = dimer_specs or []

        self.conv = nn.Conv1d(4, n_motifs, width, bias=False)
        if init_pwms is not None:
            with torch.no_grad():
                self.conv.weight.copy_(torch.as_tensor(init_pwms, dtype=torch.float32))
            if freeze_pwms:
                self.conv.weight.requires_grad_(False)
        else:
            nn.init.normal_(self.conv.weight, mean=0.0, std=0.45)

        self.log_alpha = nn.Parameter(torch.full((n_motifs,), math.log(0.9)))
        if init_tau is not None:
            self.tau = nn.Parameter(torch.as_tensor(init_tau, dtype=torch.float32))
        else:
            self.tau = nn.Parameter(torch.full((n_motifs,), 2.2))

        self.head = nn.Linear(n_motifs, out_dim)

        if mode == '1d_steric':
            c1d = build_1d_clash_kernel(n_motifs, footprint_half=footprint_1d_half, max_dp=max_dp)
            self.register_buffer('fixed_clash', torch.as_tensor(c1d, dtype=torch.float32))
        elif mode == '3d_pfmc2':
            assert fixed_clash_kernel is not None
            # Crop center window to 2*max_dp+1 if larger for fast CPU/GPU conv1d.
            k_full = fixed_clash_kernel.shape[-1]
            c_mid = k_full // 2
            if c_mid > max_dp:
                fixed_clash_kernel = fixed_clash_kernel[:, :, c_mid - max_dp:c_mid + max_dp + 1]
            self.register_buffer('fixed_clash', torch.as_tensor(fixed_clash_kernel, dtype=torch.float32))
        elif mode == '3d_learned':
            # 4 scalars per filter parameterizing its B-DNA cylindrical pose (pos, phi, r, R).
            self.pose_pos = nn.Parameter(torch.full((n_motifs,), (width + 1.0) * 0.5) + torch.randn(n_motifs) * 0.5)
            self.pose_phi = nn.Parameter(torch.linspace(0.0, 2.0 * math.pi, n_motifs + 1)[:-1])
            self.pose_log_r = nn.Parameter(torch.full((n_motifs,), math.log(12.0)))
            self.pose_log_rad = nn.Parameter(torch.full((n_motifs,), math.log(8.5)))

        if use_dimer_coop:
            if self.dimer_specs:
                self.dimer_head = nn.Linear(len(self.dimer_specs), out_dim, bias=False)
            else:
                # De novo compact motif-width grazing-distance interaction head over non-clashing nearby pairs.
                self.coop_proj = nn.Linear(n_motifs, 16, bias=False)
                self.coop_conv = nn.Conv1d(16, 16, kernel_size=11, padding=5, groups=16, bias=False)
                self.coop_head = nn.Linear(16, out_dim, bias=False)

    def _get_clash_kernel(self) -> torch.Tensor | None:
        if self.mode in ('unconstrained', 'within_max'):
            return None
        if self.mode in ('1d_steric', '3d_pfmc2'):
            return self.fixed_clash
        if self.mode == '3d_learned':
            pfm_pos = self.pose_pos.clamp(1.0, float(self.width))
            r_A = self.pose_log_r.exp().clamp(4.0, 25.0)
            rad_A = self.pose_log_rad.exp().clamp(4.0, 14.0)
            return build_differentiable_3d_clash_kernel(
                pfm_pos, self.pose_phi, r_A, rad_A, width=self.width, max_dp=self.max_dp, soft_temp_A=2.0
            )
        raise ValueError(f'Unknown mode: {self.mode}')

    def compute_occupancy(self, x: torch.Tensor) -> torch.Tensor:
        w = self.conv.weight
        if self.conv.weight.requires_grad:
            w = w - w.mean(dim=1, keepdim=True)
        filt = torch.cat([w, w.flip((1, 2))], dim=0)  # (2M, 4, W)
        scores = F.conv1d(x, filt)                     # (B, 2M, P)
        alpha = self.log_alpha.exp().clamp(0.2, 4.0)
        alpha_2m = torch.cat([alpha, alpha], dim=0)[None, :, None]
        tau_2m = torch.cat([self.tau, self.tau], dim=0)[None, :, None]
        energy = alpha_2m * (scores - tau_2m)
        clash = self._get_clash_kernel()
        if clash is None:
            return torch.sigmoid(energy.clamp(-20.0, 20.0))
        return competitive_occupancy_torch(energy, clash, n_iters=self.n_iters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.compute_occupancy(x)  # (B, 2M, P)
        M = self.M
        if self.mode == 'within_max':
            # Hard/sharp max over positions & strands per motif (kills same-filter flanks, allows cross-filter overlap).
            p_u = p.unflatten(1, (2, M))
            occ_m = p_u.amax(dim=(1, 3))
        else:
            occ_m = p[:, :M, :].sum(dim=2) + p[:, M:, :].sum(dim=2)  # (B, M)
        out = self.head(occ_m)
        if self.use_dimer_coop:
            P = p.shape[2]
            if self.dimer_specs:
                feats = []
                for d in self.dimer_specs:
                    c1 = d['s1'] * M + d['m1']
                    c2 = d['s2'] * M + d['m2']
                    dp = int(d['dp'])
                    if dp >= 0:
                        feats.append((p[:, c1, :P - dp] * p[:, c2, dp:]).sum(dim=1))
                    else:
                        feats.append((p[:, c1, -dp:] * p[:, c2, :P + dp]).sum(dim=1))
                out = out + self.dimer_head(torch.stack(feats, dim=1))
            else:
                p_strand_sum = p[:, :M, :] + p[:, M:, :]  # (B, M, P)
                u = self.coop_proj(p_strand_sum.transpose(1, 2)).transpose(1, 2)  # (B, 16, P)
                nb = self.coop_conv(u)
                out = out + self.coop_head((u * nb).sum(dim=2))
        return out

    @torch.no_grad()
    def overlap_diagnostics(self, x: torch.Tensor) -> dict[str, Any]:
        p = self.compute_occupancy(x)
        if self.mode == 'within_max':
            # Only the winning position/strand per motif actually contributes to the readout.
            B, _, P = p.shape
            p_u = p.unflatten(1, (2, self.M))  # (B, 2, M, P)
            flat = p_u.permute(0, 2, 1, 3).reshape(B, self.M, 2 * P)
            idx = flat.argmax(dim=2, keepdim=True)
            mask = torch.zeros_like(flat).scatter_(2, idx, 1.0)
            p_win = (flat * mask).reshape(B, self.M, 2, P).permute(0, 2, 1, 3).reshape(B, 2 * self.M, P)
            mult = _compute_base_multiplicity(p_win, self.width, x.shape[2], thr=0.1)
            active_ev = float((p_win > 0.1).to(torch.float32).sum(dim=(1, 2)).mean().item())
        else:
            mult = _compute_base_multiplicity(p, self.width, x.shape[2], thr=0.1)
            active_ev = float((p > 0.1).to(torch.float32).sum(dim=(1, 2)).mean().item())
        return dict(
            per_pos_multiplicity=mult,
            mean_base_multiplicity=float(mult.mean().item()),
            p99_base_multiplicity=float(torch.quantile(mult.reshape(-1), 0.99).item()),
            active_events_per_seq=active_ev,
        )


def _unit_rows(t: torch.Tensor) -> torch.Tensor:
    return F.normalize(t, dim=1, eps=1e-6)


class SanMatrixNet(nn.Module):
    """Port of self-abstracting-networks Net(method='G') with optional 3D steric encoder."""

    def __init__(
        self,
        out_dim: int,
        anchor: torch.Tensor,
        n_motifs: int = 32,
        width: int = 14,
        use_3d_steric: bool = False,
        max_dp: int = 8,
        n_iters: int = 3,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.M = n_motifs
        self.width = width
        self.use_3d_steric = use_3d_steric
        self.max_dp = max_dp
        self.n_iters = n_iters
        self.register_buffer('anchor', anchor.clone(), persistent=False)

        self.conv = nn.Conv1d(4, n_motifs, width, bias=False)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.45)
        self.head = nn.Linear(n_motifs, out_dim)
        self.private = nn.Parameter(torch.zeros(n_motifs, out_dim))

        if use_3d_steric:
            self.log_alpha = nn.Parameter(torch.full((n_motifs,), math.log(0.9)))
            self.tau = nn.Parameter(torch.full((n_motifs,), 2.2))
            self.pose_pos = nn.Parameter(torch.full((n_motifs,), (width + 1.0) * 0.5) + torch.randn(n_motifs) * 0.5)
            self.pose_phi = nn.Parameter(torch.linspace(0.0, 2.0 * math.pi, n_motifs + 1)[:-1])
            self.pose_log_r = nn.Parameter(torch.full((n_motifs,), math.log(12.0)))
            self.pose_log_rad = nn.Parameter(torch.full((n_motifs,), math.log(8.5)))

    def encode_map(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.conv.weight
        w = w - w.mean(dim=1, keepdim=True)
        filt = torch.cat([w, w.flip((1, 2))], dim=0)
        s = F.conv1d(x, filt)  # (B, 2M, P)
        if not self.use_3d_steric:
            s_u = s.unflatten(1, (2, self.M))
            z = (torch.logsumexp(4.0 * s_u, dim=(1, 3)) - math.log(2 * s_u.shape[-1])) * 0.25
            z = F.layer_norm(z, (self.M,))
            act = torch.sigmoid(4.0 * (s - s.mean(dim=2, keepdim=True) - 1.5))
            return z, act
        alpha = self.log_alpha.exp().clamp(0.2, 4.0)
        alpha_2m = torch.cat([alpha, alpha], dim=0)[None, :, None]
        tau_2m = torch.cat([self.tau, self.tau], dim=0)[None, :, None]
        energy = alpha_2m * (s - tau_2m)
        clash = build_differentiable_3d_clash_kernel(
            self.pose_pos.clamp(1.0, float(self.width)),
            self.pose_phi,
            self.pose_log_r.exp().clamp(4.0, 25.0),
            self.pose_log_rad.exp().clamp(4.0, 14.0),
            width=self.width,
            max_dp=self.max_dp,
            soft_temp_A=2.0,
        )
        p = competitive_occupancy_torch(energy, clash, n_iters=self.n_iters)
        z = p[:, :self.M, :].sum(dim=2) + p[:, self.M:, :].sum(dim=2)
        return z, p

    def effective_weights(self) -> torch.Tensor:
        b = self.head.weight.T  # (M, C)
        ref, _ = self.encode_map(self.anchor)
        a = _unit_rows((ref - ref.mean(0)).T)
        corr = a @ a.T
        eye = torch.eye(self.M, device=b.device)
        for _ in range(2):
            p_dir = _unit_rows(b)
            w = torch.softmax(5.0 * (corr + p_dir @ p_dir.T) - 1e4 * eye, dim=1)
            b = 0.5 * (b + w @ b) + self.private - (w * corr).T @ self.private
        return b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.encode_map(x)
        b = self.effective_weights()
        return z @ b + self.head.bias

    @torch.no_grad()
    def overlap_diagnostics(self, x: torch.Tensor) -> dict[str, Any]:
        _, act = self.encode_map(x)
        mult = _compute_base_multiplicity(act, self.width, x.shape[2], thr=0.1)
        return dict(
            per_pos_multiplicity=mult,
            mean_base_multiplicity=float(mult.mean().item()),
            p99_base_multiplicity=float(torch.quantile(mult.reshape(-1), 0.99).item()),
            active_events_per_seq=float((act > 0.1).to(torch.float32).sum(dim=(1, 2)).mean().item()),
        )
