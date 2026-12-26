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
    competitive_occupancy_1d_fast,
    competitive_occupancy_torch,
)


def resolve_device(device: torch.device | str = 'auto') -> torch.device:
    if isinstance(device, torch.device):
        return device
    if str(device).lower() == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device('cpu')


def seqs_to_onehot(seqs: list[str], device: torch.device | str = 'cpu') -> torch.Tensor:
    lut = np.zeros(128, dtype=np.int64)
    lut[ord('A')] = 0
    lut[ord('C')] = 1
    lut[ord('G')] = 2
    lut[ord('T')] = 3
    arr = np.stack([lut[np.frombuffer(s.encode('ascii'), dtype=np.uint8)] for s in seqs], axis=0)
    t = torch.as_tensor(arr, dtype=torch.long, device=device)
    return F.one_hot(t, num_classes=4).permute(0, 2, 1).to(torch.float32)


@torch.no_grad()
def predict_batched(
    model: nn.Module,
    seqs: list[str],
    batch_size: int = 512,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Chunked GPU/CPU inference from raw DNA strings to float64 numpy array."""
    if not seqs:
        return np.zeros((0, 0), dtype=np.float64)
    dev = model_device(model) if device is None else resolve_device(device)
    model.eval()
    outs: list[np.ndarray] = []
    for i in range(0, len(seqs), batch_size):
        x = seqs_to_onehot(seqs[i:i + batch_size], device=dev)
        outs.append(model(x).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def predict_tensor_batched(
    model: nn.Module,
    x: torch.Tensor,
    batch_size: int = 512,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Chunked GPU/CPU inference from a CPU or GPU one-hot tensor to float64 numpy array."""
    dev = model_device(model) if device is None else resolve_device(device)
    model.eval()
    outs: list[np.ndarray] = []
    for i in range(0, x.shape[0], batch_size):
        xb = x[i:i + batch_size].to(dev, non_blocking=True)
        outs.append(model(xb).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0)


def _compute_base_multiplicity(act_2m: torch.Tensor, width: int, seq_len: int, thr: float = 0.1) -> torch.Tensor:
    """Count simultaneously active (filter, strand, offset) windows covering each nucleotide (B, L)."""
    active = (act_2m > thr).to(torch.float32).sum(dim=1, keepdim=True)  # (B, 1, P)
    B, _, P = active.shape
    if P == seq_len:
        kernel = torch.ones((1, 1, width), device=act_2m.device, dtype=torch.float32)
        return F.conv1d(active, kernel, padding=width // 2)[:, 0, :seq_len]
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


DINUC_RC_PERM_LIST = [4 * (3 - (k % 4)) + (3 - (k // 4)) for k in range(16)]


def _onehot_to_dinuc(x: torch.Tensor) -> torch.Tensor:
    """Convert one-hot DNA (B, 4, L) into 16-channel adjacent dinucleotide indicators (B, 16, L-1)."""
    pair = x[:, :, :-1].unsqueeze(2) * x[:, :, 1:].unsqueeze(1)  # (B, 4, 4, L-1)
    return pair.reshape(x.shape[0], 16, x.shape[2] - 1)


class MotifOccupancyNet(nn.Module):
    """Unified motif-width binding occupancy architecture isolating the overlap rule cleanly.

    Modes:
      - 'unconstrained': p = sigmoid(E), no clash kernel (independent additive over positions & filters)
      - 'within_max':    p = sigmoid(E) then per-motif max over positions/strands (kills shifted self-flanks, no cross-filter exclusion)
      - '1d_steric':     p = competitive_occupancy_1d_fast(E, footprint_half=6)
      - '3d_learned':    p = competitive_occupancy(E, C_3d(pos, phi, r, R)) learned de novo (4 scalars/filter)
      - '3d_pfmc2':      p = competitive_occupancy(E, C_3d_fixed) using TFin3D PFMC2 geometry

    Optional biophysical extensions:
      - `use_admc2_dinuc`: double-centered RC-equivariant adjacent-dinucleotide energy terms added
        in free-energy space before steric occupancy, with optional per-step L1-regularized sparsity
        gates (`dinuc_sparse=True`, implementing `.admc2` sparse dinucleotide couplings in PyTorch).
      - `use_probound_ns`: ProBound-inspired per-motif non-specific binding floor `alpha_NS` with
        log-partition readout `log(alpha_NS + sum p) - log(alpha_NS)` (Rube et al., Nat. Biotechnol. 2022).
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
        use_admc2_dinuc: bool = False,
        dinuc_sparse: bool = True,
        dinuc_l1: float = 2e-3,
        dinuc_l2: float = 2e-3,
        use_probound_ns: bool = False,
        use_steric_syntax: bool = False,
        syntax_channels: int = 24,
        syntax_kernel: int = 11,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.M = n_motifs
        self.width = width
        self.mode = mode
        self.max_dp = max_dp
        self.n_iters = n_iters
        self.footprint_1d_half = footprint_1d_half
        self.use_dimer_coop = use_dimer_coop
        self.dimer_specs = dimer_specs or []
        self.use_admc2_dinuc = use_admc2_dinuc
        self.dinuc_sparse = dinuc_sparse
        self.dinuc_l1 = float(dinuc_l1)
        self.dinuc_l2 = float(dinuc_l2)
        self.use_probound_ns = use_probound_ns
        self.use_steric_syntax = use_steric_syntax
        self.dinuc_enabled: bool = True
        self.clash_scale: float = 1.0
        self.warmup_within_max: bool = False
        self.center_filters: bool = (init_pwms is None)

        self.conv = nn.Conv1d(4, n_motifs, width, bias=False)
        if init_pwms is not None:
            with torch.no_grad():
                self.conv.weight.copy_(torch.as_tensor(init_pwms, dtype=torch.float32))
            if freeze_pwms:
                self.conv.weight.requires_grad_(False)
        else:
            nn.init.normal_(self.conv.weight, mean=0.0, std=0.45)

        if use_admc2_dinuc:
            # Double-centered (M, 16, W-1) adjacent-dinucleotide energy couplings.
            self.dinuc_weight = nn.Parameter(torch.zeros(n_motifs, 16, width - 1))
            nn.init.normal_(self.dinuc_weight, mean=0.0, std=0.05)
            self.register_buffer(
                'dinuc_rc_perm', torch.tensor(DINUC_RC_PERM_LIST, dtype=torch.long), persistent=False
            )
            if dinuc_sparse:
                # Per-step sparsity gate initialized near 0.08 (sigmoid(-2.5)) so steps stay off
                # unless gradient evidence overcomes the L1 gate penalty.
                self.dinuc_gate_logits = nn.Parameter(torch.full((n_motifs, 1, width - 1), -2.5))

        self.log_alpha = nn.Parameter(torch.full((n_motifs,), math.log(0.85)))
        if init_tau is not None:
            self.tau = nn.Parameter(torch.as_tensor(init_tau, dtype=torch.float32))
        else:
            self.tau = nn.Parameter(torch.full((n_motifs,), 3.5))

        if use_probound_ns:
            # Learnable per-motif log non-specific affinity floor alpha_NS (ProBound).
            self.log_alpha_ns = nn.Parameter(torch.full((n_motifs,), math.log(0.25)))

        self.head = nn.Linear(n_motifs, out_dim)

        if mode == '3d_pfmc2':
            assert fixed_clash_kernel is not None
            k_full = fixed_clash_kernel.shape[-1]
            c_mid = k_full // 2
            if c_mid > max_dp:
                fixed_clash_kernel = fixed_clash_kernel[:, :, c_mid - max_dp:c_mid + max_dp + 1]
            self.register_buffer('fixed_clash', torch.as_tensor(fixed_clash_kernel, dtype=torch.float32))
        elif mode == '3d_learned':
            self.pose_pos = nn.Parameter(torch.full((n_motifs,), (width + 1.0) * 0.5) + torch.randn(n_motifs) * 0.5)
            self.pose_phi = nn.Parameter(torch.linspace(0.0, 2.0 * math.pi, n_motifs + 1)[:-1])
            self.pose_log_r = nn.Parameter(torch.full((n_motifs,), math.log(12.0)))
            self.pose_log_rad = nn.Parameter(torch.full((n_motifs,), math.log(8.5)))

        if use_dimer_coop:
            if self.dimer_specs:
                self.dimer_head = nn.Linear(len(self.dimer_specs), out_dim, bias=False)
            else:
                self.coop_proj = nn.Linear(n_motifs, 16, bias=False)
                self.coop_conv = nn.Conv1d(16, 16, kernel_size=11, padding=5, groups=16, bias=False)
                self.coop_head = nn.Linear(16, out_dim, bias=False)

        if use_steric_syntax:
            # Lightweight RC-symmetric 2nd layer operating ONLY on sparse 3D-steric occupancy maps
            # (never on raw overlapping k-mer soup), capturing local motif syntax & spacing.
            self.syntax_conv = nn.Conv1d(n_motifs, syntax_channels, kernel_size=syntax_kernel, padding=syntax_kernel // 2)
            self.syntax_head = nn.Linear(syntax_channels * 2, out_dim, bias=False)
            nn.init.zeros_(self.syntax_head.weight)

    def effective_dinuc_weights(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return double-centered, optionally sparse-gated (M, 16, W-1) dinucleotide weights and gates."""
        w4 = self.dinuc_weight.view(self.M, 4, 4, self.width - 1)
        w4 = w4 - w4.mean(dim=2, keepdim=True) - w4.mean(dim=1, keepdim=True) + w4.mean(dim=(1, 2), keepdim=True)
        wd = w4.reshape(self.M, 16, self.width - 1)
        if self.dinuc_sparse:
            gates = torch.sigmoid(self.dinuc_gate_logits)
            return wd * gates, gates
        return wd, None

    def regularization_loss(self) -> torch.Tensor:
        if not self.use_admc2_dinuc or not self.dinuc_enabled:
            return self.conv.weight.new_zeros(())
        wd, gates = self.effective_dinuc_weights()
        reg = self.dinuc_l2 * (wd * wd).mean()
        if gates is not None:
            reg = reg + self.dinuc_l1 * gates.mean()
        return reg

    def _get_clash_kernel(self) -> torch.Tensor | None:
        if self.mode in ('unconstrained', 'within_max', '1d_steric'):
            return None
        if self.mode == '3d_pfmc2':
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
        if self.center_filters:
            w = w - w.mean(dim=1, keepdim=True)
        filt = torch.cat([w, w.flip((1, 2))], dim=0)  # (2M, 4, W)
        scores = F.conv1d(x, filt)                     # (B, 2M, P)
        if self.use_admc2_dinuc and self.dinuc_enabled:
            wd, _ = self.effective_dinuc_weights()
            wd_rc = wd[:, self.dinuc_rc_perm, :].flip(2)
            filt_d = torch.cat([wd, wd_rc], dim=0)     # (2M, 16, W-1)
            x_di = _onehot_to_dinuc(x)                 # (B, 16, L-1)
            scores = scores + F.conv1d(x_di, filt_d)   # (B, 2M, P)
        alpha = self.log_alpha.exp().clamp(0.2, 4.0)
        alpha_2m = torch.cat([alpha, alpha], dim=0)[None, :, None]
        tau_2m = torch.cat([self.tau, self.tau], dim=0)[None, :, None]
        energy = alpha_2m * (scores - tau_2m)
        if self.mode in ('unconstrained', 'within_max') or self.warmup_within_max:
            return torch.sigmoid(energy.clamp(-12.0, 12.0))
        if self.mode == '1d_steric':
            return competitive_occupancy_1d_fast(
                energy, footprint_half=self.footprint_1d_half, n_iters=self.n_iters, clash_scale=self.clash_scale
            )
        clash = self._get_clash_kernel()
        return competitive_occupancy_torch(energy, clash, n_iters=self.n_iters, clash_scale=self.clash_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.compute_occupancy(x)  # (B, 2M, P)
        M = self.M
        if self.mode == 'within_max' or self.warmup_within_max:
            p_u = p.unflatten(1, (2, M))
            occ_m = p_u.amax(dim=(1, 3))
        else:
            occ_m = p[:, :M, :].sum(dim=2) + p[:, M:, :].sum(dim=2)  # (B, M)
        if self.use_probound_ns:
            ns = self.log_alpha_ns.exp().clamp(1e-2, 5.0)[None, :]
            # ProBound log-partition readout relative to non-specific floor: log(1 + S_m / alpha_NS)
            occ_m = torch.log1p(occ_m / ns)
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
        if self.use_steric_syntax:
            p_occ = p[:, :M, :] + p[:, M:, :]  # (B, M, P)
            hf = F.gelu(self.syntax_conv(p_occ))
            hr = F.gelu(self.syntax_conv(p_occ.flip(2)))
            sf = torch.cat([hf.mean(dim=2), hf.amax(dim=2)], dim=1)
            sr = torch.cat([hr.mean(dim=2), hr.amax(dim=2)], dim=1)
            out = out + self.syntax_head(0.5 * (sf + sr))
        return out

    @torch.no_grad()
    def overlap_diagnostics(self, x: torch.Tensor) -> dict[str, Any]:
        p = self.compute_occupancy(x)
        if self.mode == 'within_max':
            B, _, P = p.shape
            p_u = p.unflatten(1, (2, self.M))
            flat = p_u.permute(0, 2, 1, 3).reshape(B, self.M, 2 * P)
            idx = flat.argmax(dim=2, keepdim=True)
            mask = torch.zeros_like(flat).scatter_(2, idx, 1.0)
            p_win = (flat * mask).reshape(B, self.M, 2, P).permute(0, 2, 1, 3).reshape(B, 2 * self.M, P)
            mult = _compute_base_multiplicity(p_win, self.width, x.shape[2], thr=0.1)
            active_ev = float((p_win > 0.1).to(torch.float32).sum(dim=(1, 2)).mean().item())
        else:
            mult = _compute_base_multiplicity(p, self.width, x.shape[2], thr=0.1)
            active_ev = float((p > 0.1).to(torch.float32).sum(dim=(1, 2)).mean().item())
        diag = dict(
            per_pos_multiplicity=mult,
            mean_base_multiplicity=float(mult.mean().item()),
            p99_base_multiplicity=float(torch.quantile(mult.reshape(-1), 0.99).item()),
            active_events_per_seq=active_ev,
        )
        if self.use_admc2_dinuc:
            wd, gates = self.effective_dinuc_weights()
            diag['dinuc_rms'] = float(torch.sqrt((wd * wd).mean()).item())
            if gates is not None:
                diag['dinuc_gate_mean'] = float(gates.mean().item())
                diag['dinuc_gate_active_frac'] = float((gates > 0.25).to(torch.float32).mean().item())
        return diag


class MultiScaleMotifOccupancyNet(nn.Module):
    """Capacity-matched multi-scale 3D-steric motif bank combining two widths (e.g., W=7 + W=11)."""

    def __init__(
        self,
        out_dim: int,
        widths: tuple[int, ...] = (7, 11),
        motifs_per_scale: tuple[int, ...] = (24, 24),
        mode: str = '3d_learned',
        n_iters: int = 1,
        use_admc2_dinuc: bool = False,
        dinuc_sparse: bool = True,
        use_probound_ns: bool = False,
    ):
        super().__init__()
        self.branches = nn.ModuleList([
            MotifOccupancyNet(
                out_dim=out_dim,
                n_motifs=m,
                width=w,
                mode=mode,
                max_dp=min(6, max(4, w - 2)),
                n_iters=n_iters,
                use_admc2_dinuc=use_admc2_dinuc,
                dinuc_sparse=dinuc_sparse,
                use_probound_ns=use_probound_ns,
            )
            for w, m in zip(widths, motifs_per_scale)
        ])

    @property
    def clash_scale(self) -> float:
        return self.branches[0].clash_scale

    @clash_scale.setter
    def clash_scale(self, val: float) -> None:
        for b in self.branches:
            b.clash_scale = val

    @property
    def warmup_within_max(self) -> bool:
        return self.branches[0].warmup_within_max

    @warmup_within_max.setter
    def warmup_within_max(self, val: bool) -> None:
        for b in self.branches:
            b.warmup_within_max = val

    def regularization_loss(self) -> torch.Tensor:
        return sum(b.regularization_loss() for b in self.branches)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branches[0](x)
        for b in self.branches[1:]:
            out = out + b(x)
        return out

    @torch.no_grad()
    def overlap_diagnostics(self, x: torch.Tensor) -> dict[str, Any]:
        diags = [b.overlap_diagnostics(x) for b in self.branches]
        mult = sum(d['per_pos_multiplicity'] for d in diags)
        return dict(
            per_pos_multiplicity=mult,
            mean_base_multiplicity=float(mult.mean().item()),
            p99_base_multiplicity=float(torch.quantile(mult.reshape(-1), 0.99).item()),
            active_events_per_seq=float(sum(d['active_events_per_seq'] for d in diags)),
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
        self.clash_scale: float = 1.0
        self.warmup_within_max: bool = False
        self.register_buffer('anchor', anchor.clone(), persistent=False)

        self.conv = nn.Conv1d(4, n_motifs, width, bias=False)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.45)
        self.head = nn.Linear(n_motifs, out_dim)
        self.private = nn.Parameter(torch.zeros(n_motifs, out_dim))

        if use_3d_steric:
            self.log_alpha = nn.Parameter(torch.full((n_motifs,), math.log(0.85)))
            self.tau = nn.Parameter(torch.full((n_motifs,), 3.5))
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
        if self.warmup_within_max:
            p = torch.sigmoid(energy.clamp(-12.0, 12.0))
            z = p.unflatten(1, (2, self.M)).amax(dim=(1, 3))
            return z, p
        clash = build_differentiable_3d_clash_kernel(
            self.pose_pos.clamp(1.0, float(self.width)),
            self.pose_phi,
            self.pose_log_r.exp().clamp(4.0, 25.0),
            self.pose_log_rad.exp().clamp(4.0, 14.0),
            width=self.width,
            max_dp=self.max_dp,
            soft_temp_A=2.0,
        )
        p = competitive_occupancy_torch(energy, clash, n_iters=self.n_iters, clash_scale=self.clash_scale)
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


def _dinuc_rc_features(x: torch.Tensor) -> torch.Tensor:
    """RC-symmetric standardized 16-dinucleotide frequencies (B, 16) with O(1/L) 1-bp sensitivity."""
    def _one(t: torch.Tensor) -> torch.Tensor:
        pair = torch.einsum('bil,bjl->bij', t[:, :, :-1], t[:, :, 1:]) / max(1, t.shape[2] - 1)
        return pair.reshape(t.shape[0], 16)
    return (0.5 * (_one(x) + _one(x.flip((1, 2)))) - 0.0625) * 20.0


class DinucCompWrapper(nn.Module):
    """Decompose predictor into low-capacity RC dinucleotide composition + sparse motif-width model."""

    def __init__(self, backbone: nn.Module, out_dim: int):
        super().__init__()
        self.backbone = backbone
        self.comp_head = nn.Linear(16, out_dim, bias=False)
        nn.init.zeros_(self.comp_head.weight)

    @property
    def clash_scale(self) -> float:
        return getattr(self.backbone, 'clash_scale', 1.0)

    @clash_scale.setter
    def clash_scale(self, val: float) -> None:
        if hasattr(self.backbone, 'clash_scale'):
            self.backbone.clash_scale = val

    @property
    def warmup_within_max(self) -> bool:
        return getattr(self.backbone, 'warmup_within_max', False)

    @warmup_within_max.setter
    def warmup_within_max(self, val: bool) -> None:
        if hasattr(self.backbone, 'warmup_within_max'):
            self.backbone.warmup_within_max = val

    def regularization_loss(self) -> torch.Tensor:
        if hasattr(self.backbone, 'regularization_loss'):
            return self.backbone.regularization_loss()
        return self.comp_head.weight.new_zeros(())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x) + self.comp_head(_dinuc_rc_features(x))

    @torch.no_grad()
    def overlap_diagnostics(self, x: torch.Tensor) -> dict[str, Any]:
        return self.backbone.overlap_diagnostics(x)
