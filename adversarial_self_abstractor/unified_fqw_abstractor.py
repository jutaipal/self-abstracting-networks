"""Unified FQW + Wake-Sleep Neural-to-Algebraic Self-Abstractor (Extended Operator Algebra).

Public-safe, 100% domain-agnostic framework unifying two complementary abstraction levels:

  Level 1 — Finite Quotiented Wolfram (FQW) & Blind Geometry Profiling:
    - Enumerates syntactic operator skeletons `(symmetry x scope x pooling x gate)`
      covering BOTH classic operators (pointwise, local window, order-2 local, global,
      sparse pairwise) AND complementary operators (periodic spectral, contiguous run-length).
    - Collapses behaviorally identical skeletons (`|corr| >= 0.999` up to affine gauge)
      into a canonical quotient catalog Q << N.
    - Profiles any black-box f_AI(X) (smooth OR ReLU) from raw inputs to infer:
        * flip/involution invariance (automatically deciding whether symmetry holds!)
        * locality & shift equivariance
        * Jacobian FFT periodicity & dominant period T (10.5-bp / 3.6-aa / codon / NRL)
        * contiguous run-length persistence
        * 2nd-order pairwise epistasis (local lag spectrum + global sparse contacts)

  Level 2 — Iterative Functional-Divergence Wake-Sleep MDL Engine:
    - Uses functional-divergence gradients nabla_X(f_AI(X) - G_{t-1}(X)) on signed
      Delta_AI_win to extract multiple orthogonal abstractions iteratively.
    - Composes minted abstractions with 5 complementary domain-agnostic operators:
        1. `PeriodicSpectralFactor`        : phase-invariant Fourier power at learned period T
        2. `RunLengthHomopolymerFactor`    : differentiable contiguous tract prod_{j=0}^{k-1} p(i+j)
        3. `AsymmetricOffsetComposition`   : directional relative-position syntax A_a(b) * A_b(b + delta)
        4. `CompetitivePartitionFactor`    : Shea-Ackers steric competition exp(z_a)/(1+exp(z_a)+exp(z_b))
        5. `CenterSurroundFactor`          : multi-scale DoG / spatial boundary edge contrast
      alongside `Order1Factor`, `Order2Factor`, `PairwiseComposition`, and `SparseGlobalPairwiseFactor`.
    - Gates every Wake addition and Sleep refactoring move strictly on two-part validation MDL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import itertools
import math
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .neural_algebraic_abstractor import (
    Order1Factor,
    Order2Factor,
    PairwiseComposition,
    apply_involution_x,
    center_w1,
    compute_ai_advantage_residual,
    double_center_w2,
    eval_composition,
    extract_gradient_patch_proposals,
    fit_head_and_predict,
    polish_order1_operator,
    polish_order2_operator,
    pool_to_bins,
    probe_second_order_epistasis,
)


# =============================================================================
# 1. Five Complementary Domain-Agnostic Operators (+ Sparse Global Pairwise)
# =============================================================================
@dataclass
class PeriodicSpectralFactor:
    """Phase-invariant Fourier power operator at continuous period T (e.g., 10.5-bp DNA / 3.6-aa helix).

    Computes local/global power spectral density:
      Phi(b) = mean_{i in R(b)}[s(i) cos(2pi i / T)]^2 + mean_{i in R(b)}[s(i) sin(2pi i / T)]^2
    where s(i) = u^T x_i is a zero-sum channel projection. Strictly phase-invariant!
    """
    op_id: str
    u: np.ndarray                  # [A], zero-mean
    period: float = 10.5
    pool_radius_bins: int = 0
    origin: str = "spectral_fft"

    def effective_params(self) -> int:
        return int(len(self.u) - 1) + 1  # (A-1) channel weights + 1 period

    def struct_bits(self) -> float:
        return 10.0

    def evaluate(self, x: torch.Tensor, n_bins: int, involution: Optional[Sequence[int]] = None) -> torch.Tensor:
        u_t = torch.as_tensor(self.u, dtype=x.dtype, device=x.device)
        return eval_periodic_spectral(x, u_t, self.period, n_bins, self.pool_radius_bins)


@dataclass
class RunLengthHomopolymerFactor:
    """Differentiable contiguous run-length / tract-exclusion operator (e.g., poly(dA:dT) / IDR).

    Computes soft contiguous tract occupancy of length k:
      p(i) = sigmoid(u^T x_i + bias)
      Run_k(i) = prod_{j=0}^{k-1} p(i + j) = exp(sum_{j=0}^{k-1} log p(i + j))
      Phi(b) = log(1 + sum_{i in R(b)} Run_k(i))
    Single base interruption strongly suppresses Run_k, separating contiguous tracts from
    matched-composition scattered sequences with only (A - 1) + 2 parameters!
    """
    op_id: str
    u: np.ndarray                  # [A], zero-mean
    bias: float = 0.0
    run_len: int = 6
    pool_radius_bins: int = 0
    origin: str = "run_length"

    def effective_params(self) -> int:
        return int(len(self.u) - 1) + 2  # u + bias + run_len

    def struct_bits(self) -> float:
        return 11.0

    def evaluate(self, x: torch.Tensor, n_bins: int, involution: Optional[Sequence[int]] = None) -> torch.Tensor:
        u_t = torch.as_tensor(self.u, dtype=x.dtype, device=x.device)
        return eval_run_length(x, u_t, self.bias, self.run_len, n_bins, self.pool_radius_bins, involution)


@dataclass
class AsymmetricOffsetComposition:
    """Oriented / directional relative-position syntax: A_a(b) * A_b(b + signed_offset).

    Unlike symmetric PairwiseComposition, distinguishes upstream (delta < 0) from downstream
    (delta > 0) ordering (e.g., TATA upstream of Inr, directional CTCF polarity, TSS asymmetry).
    """
    op_id: str
    parent_a: str
    parent_b: str
    signed_offset: int = 0
    origin: str = "asymmetric_offset"

    def effective_params(self) -> int:
        return 1

    def struct_bits(self, lib_size: int = 8) -> float:
        return 7.0 + 2.0 * math.log2(max(2, lib_size)) + math.log2(max(2, abs(self.signed_offset) * 2 + 1))


@dataclass
class CompetitivePartitionFactor:
    """Shea-Ackers multi-object steric / thermodynamic competition gate between A_a and A_b.

    Computes exact Boltzmann fractional occupancy where B mutually excludes / represses A:
      Phi(b) = exp(z_a) / (1 + exp(z_a) + exp(z_b))
    with z_a = softplus(gamma_a) * (norm(phi_a) - bias_a), z_b = softplus(gamma_b) * (norm(phi_b) - bias_b).
    """
    op_id: str
    parent_a: str
    parent_b: str
    gamma_a: float = 2.0
    gamma_b: float = 2.0
    bias_a: float = 0.0
    bias_b: float = 0.0
    mean_a: float = 0.0
    std_a: float = 1.0
    mean_b: float = 0.0
    std_b: float = 1.0
    origin: str = "steric_competition"

    def effective_params(self) -> int:
        return 4

    def struct_bits(self, lib_size: int = 8) -> float:
        return 8.0 + 2.0 * math.log2(max(2, lib_size))


@dataclass
class CenterSurroundFactor:
    """Multi-scale spatial contrast / boundary operator applied to a minted operator A_k.

    - `contrast_mode="dog"`: local peak minus wider surround (phi_{r_in} - phi_{r_out})
    - `contrast_mode="edge"`: signed spatial step gradient (phi(b + step) - phi(b - step))
    """
    op_id: str
    parent_id: str
    contrast_mode: str = "dog"     # "dog" or "edge"
    radius_out: int = 3
    origin: str = "center_surround"

    def effective_params(self) -> int:
        return 1

    def struct_bits(self, lib_size: int = 8) -> float:
        return 7.0 + math.log2(max(2, lib_size))


@dataclass
class SparseGlobalPairwiseFactor:
    """Non-shift-invariant global additive + sparse 2D pairwise interaction operator (e.g. 3D contacts)."""
    op_id: str
    w_add: np.ndarray              # [A, L]
    pairs: tuple[tuple[int, int], ...]
    J_pairs: np.ndarray            # [P, A, A], double-centered
    origin: str = "global_sparse_pairwise"

    def effective_params(self) -> int:
        a, l = self.w_add.shape
        return (a - 1) * l + len(self.pairs) * ((a - 1) ** 2)

    def struct_bits(self) -> float:
        l = max(2, self.w_add.shape[1])
        return 12.0 + len(self.pairs) * 2.0 * math.log2(l)

    def evaluate(self, x: torch.Tensor, n_bins: int, involution: Optional[Sequence[int]] = None) -> torch.Tensor:
        w_t = torch.as_tensor(self.w_add, dtype=x.dtype, device=x.device)
        j_t = torch.as_tensor(self.J_pairs, dtype=x.dtype, device=x.device)
        s = (x * w_t.unsqueeze(0)).sum(dim=(1, 2))  # [B]
        for pi, (i, j) in enumerate(self.pairs):
            # x[:, :, i] @ J[pi] @ x[:, :, j]
            xi = x[:, :, i]
            xj = x[:, :, j]
            s = s + torch.einsum("ba,ab,bb->b", xi, j_t[pi], xj) if False else s + ((xi @ j_t[pi]) * xj).sum(dim=1)
        return s.unsqueeze(1).expand(-1, n_bins)


AnyOperator = (
    Order1Factor
    | Order2Factor
    | PairwiseComposition
    | PeriodicSpectralFactor
    | RunLengthHomopolymerFactor
    | AsymmetricOffsetComposition
    | CompetitivePartitionFactor
    | CenterSurroundFactor
    | SparseGlobalPairwiseFactor
)


# =============================================================================
# 2. Differentiable Forward Evaluators for the 5 Complementary Operators
# =============================================================================
def eval_periodic_spectral(
    x: torch.Tensor,
    u: torch.Tensor,
    period: torch.Tensor | float,
    n_bins: int,
    pool_radius_bins: int = 0,
) -> torch.Tensor:
    """Phase-invariant Fourier power at period T over spatial bins [B, n_bins]."""
    bsz, _, l = x.shape
    u_c = u - u.mean()
    s = torch.einsum("a,bal->bl", u_c, x)  # [B, L]
    pos = torch.arange(l, dtype=x.dtype, device=x.device)
    omega = (2.0 * math.pi) / torch.clamp(torch.as_tensor(period, dtype=x.dtype, device=x.device), min=2.05)
    re = s * torch.cos(omega * pos).unsqueeze(0)
    im = s * torch.sin(omega * pos).unsqueeze(0)
    re_b = pool_to_bins(re, n_bins=n_bins, mode="linear_avg", pool_radius_bins=pool_radius_bins)
    im_b = pool_to_bins(im, n_bins=n_bins, mode="linear_avg", pool_radius_bins=pool_radius_bins)
    return re_b * re_b + im_b * im_b


def eval_run_length(
    x: torch.Tensor,
    u: torch.Tensor,
    bias: torch.Tensor | float,
    run_len: int,
    n_bins: int,
    pool_radius_bins: int = 0,
    involution: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Soft contiguous run-length count log(1 + mean_{R(b)} prod_{j=0}^{k-1} sigma(u^T x_{i+j} + bias))."""
    k = max(2, min(int(run_len), x.shape[2]))
    u_c = u - u.mean()

    def _one(u_vec: torch.Tensor) -> torch.Tensor:
        logits = torch.einsum("a,bal->bl", u_vec, x) + bias  # [B, L]
        log_p = F.logsigmoid(logits)                         # <= 0
        # Sum of k consecutive log_p -> exact log(prod p)
        ker = torch.ones((1, 1, k), dtype=x.dtype, device=x.device)
        log_run = F.conv1d(log_p.unsqueeze(1), ker).squeeze(1)  # [B, L - k + 1]
        return torch.exp(torch.clamp(log_run, min=-25.0, max=0.0))

    field = _one(u_c)
    if involution is not None:
        idx = torch.as_tensor(involution, dtype=torch.long, device=x.device)
        u_inv = u_c.index_select(0, idx)
        field = 0.5 * (field + _one(u_inv))
    # Multiply by effective length inside bin so log1p scales with expected run count
    scale_len = float(max(1, field.shape[1] // max(1, n_bins)))
    return pool_to_bins(field * scale_len, n_bins=n_bins, mode="boltzmann", pool_radius_bins=pool_radius_bins)


def eval_asymmetric_offset(phi_a: torch.Tensor, phi_b: torch.Tensor, signed_offset: int) -> torch.Tensor:
    """Directional composition A_a(b) * A_b(b + signed_offset) with zero boundary padding."""
    if signed_offset == 0 or phi_a.shape[1] == 1:
        return phi_a * phi_b
    b_len = phi_a.shape[1]
    off = int(signed_offset)
    if abs(off) >= b_len:
        return torch.zeros_like(phi_a)
    shifted = torch.zeros_like(phi_b)
    if off > 0:
        # phi_b(b + off): bin b looks downstream to b + off
        shifted[:, : b_len - off] = phi_b[:, off:]
    else:
        # phi_b(b - |off|): bin b looks upstream to b - |off|
        k = -off
        shifted[:, k:] = phi_b[:, : b_len - k]
    return phi_a * shifted


def eval_competitive_partition(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor,
    gamma_a: torch.Tensor | float,
    gamma_b: torch.Tensor | float,
    bias_a: torch.Tensor | float,
    bias_b: torch.Tensor | float,
    mean_a: float,
    std_a: float,
    mean_b: float,
    std_b: float,
) -> torch.Tensor:
    """Exact overflow-proof Shea-Ackers Boltzmann steric competition exp(z_a)/(1 + exp(z_a) + exp(z_b))."""
    na = (phi_a - mean_a) / max(std_a, 1e-6)
    nb = (phi_b - mean_b) / max(std_b, 1e-6)
    ga = F.softplus(torch.as_tensor(gamma_a, dtype=phi_a.dtype, device=phi_a.device))
    gb = F.softplus(torch.as_tensor(gamma_b, dtype=phi_a.dtype, device=phi_a.device))
    za = torch.clamp(ga * (na - bias_a), -18.0, 18.0)
    zb = torch.clamp(gb * (nb - bias_b), -18.0, 18.0)
    zeros = torch.zeros_like(za)
    probs = F.softmax(torch.stack([zeros, za, zb], dim=-1), dim=-1)
    return probs[..., 1]


def eval_center_surround(phi: torch.Tensor, contrast_mode: str, radius_out: int) -> torch.Tensor:
    """Multi-scale DoG (center - surround) or directional spatial edge gradient."""
    if phi.shape[1] <= 2:
        return torch.zeros_like(phi)
    r = max(1, min(int(radius_out), phi.shape[1] // 2))
    if contrast_mode == "dog":
        pad = F.pad(phi.unsqueeze(1), (r, r), mode="replicate")
        surr = F.avg_pool1d(pad, kernel_size=2 * r + 1, stride=1).squeeze(1)
        return phi - surr
    # Signed edge step: downstream minus upstream
    pad = F.pad(phi.unsqueeze(1), (r, r), mode="replicate").squeeze(1)
    b_len = phi.shape[1]
    return pad[:, 2 * r : 2 * r + b_len] - pad[:, :b_len]


# =============================================================================
# 3. Level 1: Finite Quotiented Wolfram (FQW) Expanded Catalog & Blind Geometry
# =============================================================================
FQW_SYMMETRIES = ("none", "shift", "shift_flip", "perm")
FQW_SCOPES_EXTENDED = ("w1", "local_w", "local_order2", "periodic_spectral", "run_length", "pairwise", "global")
FQW_POOLINGS = ("sum", "mean", "boltzmann_lse")
FQW_GATES = ("identity", "sigmoid")


@dataclass(frozen=True)
class ExtendedFQWSkeleton:
    symmetry: str
    scope: str
    pooling: str
    gate: str

    @property
    def name(self) -> str:
        return f"{self.symmetry}|{self.scope}|{self.pooling}|{self.gate}"


def build_extended_quotiented_fqw_catalog(
    a_sz: int,
    seq_len: int,
    local_w: int = 8,
    n_probe: int = 40,
    corr_tol: float = 0.999,
    seed: int = 0,
) -> dict:
    """Finite Quotiented Wolfram over the extended 4 x 7 x 3 x 2 = 168 syntactic operator space.

    Instantiates every syntactic tuple with deterministic shared probe parameters on a finite
    probe batch and collapses behaviorally identical operators (|corr| >= corr_tol up to affine
    gauge) into canonical equivalence classes Q << 168.
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, a_sz, (n_probe, seq_len), generator=g)
    x_probe = torch.zeros(n_probe, a_sz, seq_len, dtype=torch.float32)
    x_probe.scatter_(1, idx.unsqueeze(1), 1.0)
    inv = tuple(range(a_sz - 1, -1, -1))

    kw = min(local_w, seq_len)
    w_ch = center_w1(torch.randn(a_sz, 1, generator=g) * 0.6).squeeze(1)
    w_loc = center_w1(torch.randn(a_sz, kw, generator=g) * 0.6)
    w_pos = torch.randn(a_sz, seq_len, generator=g) * 0.4
    w_o2 = double_center_w2(torch.randn(a_sz, a_sz, max(1, kw - 1), generator=g) * 0.4)
    u_pair = torch.randn(2, a_sz, seq_len, generator=g) * 0.35
    v_pair = torch.randn(2, a_sz, seq_len, generator=g) * 0.35

    def _eval_skeleton(sk: ExtendedFQWSkeleton) -> np.ndarray:
        with torch.no_grad():
            sym_inv = inv if sk.symmetry == "shift_flip" else None
            if sk.scope == "periodic_spectral":
                val = eval_periodic_spectral(x_probe, w_ch, period=7.5, n_bins=1).squeeze(1)
            elif sk.scope == "run_length":
                val = eval_run_length(x_probe, w_ch * 2.5, bias=0.2, run_len=5, n_bins=1, involution=sym_inv).squeeze(1)
            elif sk.scope == "local_order2":
                from .neural_algebraic_abstractor import eval_order2_tensor
                mode = "boltzmann" if sk.pooling == "boltzmann_lse" else "linear_avg"
                val = eval_order2_tensor(x_probe, w_loc, w_o2, 1, 2.5, 0.8, 1, mode, 0, sym_inv).squeeze(1)
            elif sk.scope == "local_w":
                from .neural_algebraic_abstractor import eval_order1_tensor
                mode = "boltzmann" if sk.pooling == "boltzmann_lse" else "linear_avg"
                val = eval_order1_tensor(x_probe, w_loc, 2.5, 0.8, 1, mode, 0, sym_inv).squeeze(1)
            elif sk.scope == "w1":
                if sk.symmetry == "none":
                    s = (x_probe * w_pos.unsqueeze(0)).sum(dim=1)
                else:
                    s = torch.einsum("a,bal->bl", w_ch, x_probe)
                if sk.pooling == "boltzmann_lse":
                    val = torch.log1p(torch.exp(torch.clamp(2.5 * (s - 0.3), -15, 10)).mean(dim=1))
                elif sk.pooling == "sum":
                    val = s.sum(dim=1)
                else:
                    val = s.mean(dim=1)
            elif sk.scope == "pairwise":
                add = (x_probe * w_pos.unsqueeze(0)).sum(dim=(1, 2))
                pu = torch.einsum("ral,bal->br", u_pair, x_probe)
                pv = torch.einsum("ral,bal->br", v_pair, x_probe)
                val = add + (pu * pv).sum(dim=1)
            else:  # global
                val = (x_probe * w_pos.unsqueeze(0)).sum(dim=(1, 2))
            if sk.gate == "sigmoid":
                val = torch.sigmoid(val)
            return val.numpy().astype(np.float64)

    all_sks = [
        ExtendedFQWSkeleton(s, sc, p, gt)
        for s, sc, p, gt in itertools.product(FQW_SYMMETRIES, FQW_SCOPES_EXTENDED, FQW_POOLINGS, FQW_GATES)
    ]
    sigs = {}
    for sk in all_sks:
        y = _eval_skeleton(sk)
        yc = y - float(np.mean(y))
        nrm = float(np.linalg.norm(yc))
        sigs[sk.name] = (yc / nrm) if nrm > 1e-12 else None

    ordered = sorted(all_sks, key=lambda sk: (len(sk.name), sk.name))
    reps: list[ExtendedFQWSkeleton] = []
    rep_sigs: list[Optional[np.ndarray]] = []
    classes: dict[str, list[str]] = {}
    for sk in ordered:
        s = sigs[sk.name]
        matched = None
        for r_sk, r_s in zip(reps, rep_sigs):
            if s is None and r_s is None:
                matched = r_sk.name
                break
            if s is not None and r_s is not None and abs(float(np.dot(s, r_s))) >= corr_tol:
                matched = r_sk.name
                break
        if matched is None:
            reps.append(sk)
            rep_sigs.append(s)
            classes[sk.name] = [sk.name]
        else:
            classes[matched].append(sk.name)

    return {
        "n_syntactic": len(all_sks),
        "n_quotient": len(reps),
        "compression_ratio": round(len(all_sks) / max(1, len(reps)), 3),
        "canonical_skeletons": reps,
        "equivalence_classes": classes,
    }


def profile_blackbox_geometry_extended(
    f_ai: Callable[[torch.Tensor], torch.Tensor],
    x_probe: torch.Tensor,
    candidate_involution: Optional[Sequence[int]] = None,
    window_width: int = 8,
    min_period: float = 3.0,
    max_period: Optional[float] = None,
) -> dict:
    """Blind domain-agnostic geometric profiler over ANY black box f_AI (works on smooth AND ReLU!).

    Measures:
      - flip_invariance       : invariance under group involution (auto-decides RC/flip symmetry!)
      - locality_score        : concentration of |J(x)| inside a narrow contiguous window
      - spectral_periodicity  : peak-to-median FFT power ratio of input Jacobian |J(x)| + dominant_period T
      - run_persistence       : lag-1 sign-aligned persistence of input Jacobian along contiguous tracts
      - preferred_families    : automatically ranked operator families for Wake!
    """
    n_seq, a_sz, seq_len = x_probe.shape
    xb = x_probe[: min(n_seq, 96)].detach().clone().requires_grad_(True)
    y0 = f_ai(xb)  # [B, n_bins]
    n_bins = y0.shape[1]

    # 1. Flip / involution invariance (direct functional test — works on ANY network!)
    flip_inv = 0.0
    if candidate_involution is not None:
        with torch.no_grad():
            x_flip = apply_involution_x(xb.detach(), candidate_involution)
            y_flip = f_ai(x_flip).flip(dims=[-1]) if n_bins > 1 else f_ai(x_flip)
            a_v = y0.detach().reshape(-1).cpu().numpy()
            b_v = y_flip.reshape(-1).cpu().numpy()
            if np.std(a_v) > 1e-7 and np.std(b_v) > 1e-7:
                flip_inv = float(np.clip(np.corrcoef(a_v, b_v)[0, 1], 0.0, 1.0))

    # 2. 1st-order Input Jacobian J(x) = grad_x sum(f_AI(x))
    g = torch.autograd.grad(y0.sum(), xb, create_graph=False)[0].detach()
    g = g - g.mean(dim=1, keepdim=True)  # [B, A, L]
    g_np = g.cpu().numpy()
    x_np = xb.detach().cpu().numpy()

    # Position magnitude |J_i| and signed observed-letter attribution s_i
    pos_mag = np.linalg.norm(g_np, axis=1)  # [B, L]
    pos_sal = (g_np * x_np).sum(axis=1)     # [B, L]

    # Locality: fraction of total |J|^2 inside best contiguous window of width window_width
    w_eff = min(window_width, seq_len)
    ker = np.ones(w_eff, dtype=np.float64)
    loc_ratios = []
    for i in range(len(pos_mag)):
        e = pos_mag[i] ** 2
        tot = float(e.sum()) + 1e-12
        win_sum = np.convolve(e, ker, mode="valid")
        loc_ratios.append(float(win_sum.max()) / tot)
    baseline_loc = float(w_eff) / float(seq_len)
    raw_loc = float(np.mean(loc_ratios))
    locality_score = float(np.clip((raw_loc - baseline_loc) / max(1.0 - baseline_loc, 1e-6), 0.0, 1.0))

    # 3. Spectral Periodicity: FFT power spectrum of per-channel Jacobian J_a(i)
    # Using raw channel Jacobian g_np [B, A, L] directly exposes periodic preference for ANY base subset!
    max_p = float(max_period) if max_period is not None else float(min(seq_len // 2, 40))
    fft_pow = np.abs(np.fft.rfft(g_np, axis=2)) ** 2  # [B, A, L//2 + 1]
    mean_pow = fft_pow.mean(axis=(0, 1))              # [F]
    freqs = np.fft.rfftfreq(seq_len, d=1.0)
    valid = (freqs >= 1.0 / max_p) & (freqs <= 1.0 / max(min_period, 2.1))
    if np.any(valid):
        v_pow = mean_pow[valid]
        v_freqs = freqs[valid]
        pk_idx = int(np.argmax(v_pow))
        dom_freq = float(v_freqs[pk_idx])
        dom_period = 1.0 / max(dom_freq, 1e-6)
        med_pow = float(np.median(v_pow)) + 1e-12
        spec_ratio = float(v_pow[pk_idx] / med_pow)
        spectral_score = float(1.0 - math.exp(-max(0.0, spec_ratio - 2.0) / 5.0))
    else:
        dom_period, spec_ratio, spectral_score = 10.0, 1.0, 0.0

    # 4. Contiguous Run-Length Persistence: cosine similarity between adjacent Jacobian vectors J[:, i] and J[:, i+1]
    # In a homopolymer/tract rule (e.g., AAAAAA or hydrophobic run), adjacent positions share the EXACT same
    # channel preference vector u (cos(J[:, i], J[:, i+1]) >> 0), whereas distinct-letter motifs (ATTGGCA) do not!
    g_nrm = g_np / np.maximum(np.linalg.norm(g_np, axis=1, keepdims=True), 1e-8)
    adj_cos = (g_nrm[:, :, :-1] * g_nrm[:, :, 1:]).sum(axis=1)  # [B, L-1]
    # Weight by local saliency magnitude so background zeros don't dilute the signal
    w_adj = pos_mag[:, :-1] * pos_mag[:, 1:]
    run_persistence = float(np.sum(adj_cos * w_adj) / (np.sum(w_adj) + 1e-12))

    # Rank recommended operator families purely from geometry
    scores = {
        "order1_boltzmann": 0.65 * locality_score + 0.35 * (1.0 - max(0.0, run_persistence)),
        "periodic_spectral": spectral_score,
        "run_length": float(np.clip(run_persistence, 0.0, 1.0)) * (0.5 + 0.5 * locality_score),
        "global_additive": (1.0 - locality_score) * (1.0 - spectral_score),
    }
    ranked = sorted(scores.items(), key=lambda t: -t[1])

    return {
        "flip_invariance": round(flip_inv, 4),
        "auto_use_involution": bool(candidate_involution is not None and flip_inv >= 0.85),
        "locality_score": round(locality_score, 4),
        "spectral_peak_ratio": round(spec_ratio, 3),
        "spectral_periodicity_score": round(spectral_score, 4),
        "dominant_period": round(dom_period, 3),
        "run_persistence": round(run_persistence, 4),
        "family_ranking": [(k, round(v, 4)) for k, v in ranked],
    }


# =============================================================================
# 4. Fast GPU Polishers for the New Complementary Operators
# =============================================================================
def polish_periodic_operator(
    x_tr: torch.Tensor,
    target_y_tr: torch.Tensor,
    n_bins: int,
    init_period: float,
    pool_radius_bins: int = 0,
    base_eta_tr: Optional[torch.Tensor] = None,
    link: str = "linear",
    steps: int = 75,
    lr: float = 0.06,
) -> tuple[np.ndarray, float]:
    """Differentiably polish (u, period) for PeriodicSpectralFactor strictly on Train."""
    a_sz, seq_len = x_tr.shape[1], x_tr.shape[2]
    # Initialize u from top channel variance of FFT at init_period
    with torch.no_grad():
        pos = torch.arange(seq_len, dtype=x_tr.dtype, device=x_tr.device)
        om = 2.0 * math.pi / max(2.1, float(init_period))
        re = (x_tr * torch.cos(om * pos).view(1, 1, -1)).mean(dim=2)
        im = (x_tr * torch.sin(om * pos).view(1, 1, -1)).mean(dim=2)
        pow_ch = (re * re + im * im)  # [N, A]
        y_m = target_y_tr.mean(dim=1)
        y_c = y_m - y_m.mean()
        p_c = pow_ch - pow_ch.mean(dim=0, keepdim=True)
        corrs = (p_c * y_c.unsqueeze(1)).mean(dim=0)
        u_init = corrs / (torch.norm(corrs) + 1e-6)
        if float(torch.norm(u_init).item()) < 1e-4:
            u_init = torch.linspace(-0.5, 0.5, a_sz, device=x_tr.device)

    u_p = nn.Parameter(u_init.clone().detach().float())
    log_T = nn.Parameter(torch.tensor(math.log(max(2.1, float(init_period) - 2.05)), dtype=torch.float32, device=x_tr.device))
    scale_p = nn.Parameter(torch.tensor(1.0, dtype=torch.float32, device=x_tr.device))
    bias_p = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=x_tr.device))

    opt = torch.optim.Adam([
        {"params": [u_p, scale_p, bias_p], "lr": lr},
        {"params": [log_T], "lr": lr * 0.15},
    ])
    y_flat = target_y_tr.reshape(-1)
    eta_flat = base_eta_tr.reshape(-1) if base_eta_tr is not None else torch.zeros_like(y_flat)
    y_var = float(y_flat.var().item()) + 1e-6

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        T_val = 2.05 + torch.exp(torch.clamp(log_T, -4.0, 4.5))
        phi = eval_periodic_spectral(x_tr, u_p, T_val, n_bins, pool_radius_bins).reshape(-1)
        lin = eta_flat + scale_p * phi + bias_p
        pred = torch.sigmoid(lin) if link == "sigmoid" else lin
        loss = F.mse_loss(pred, y_flat) / y_var + 1e-3 * ((u_p - u_p.mean()) ** 2).mean()
        loss.backward()
        opt.step()

    u_out = (u_p.detach() - u_p.detach().mean()).cpu().numpy().astype(np.float32)
    T_out = float((2.05 + torch.exp(torch.clamp(log_T.detach(), -4.0, 4.5))).item())
    return u_out, T_out


def polish_run_length_operator(
    x_tr: torch.Tensor,
    target_y_tr: torch.Tensor,
    n_bins: int,
    run_len: int,
    u_init: Optional[np.ndarray] = None,
    pool_radius_bins: int = 0,
    involution: Optional[Sequence[int]] = None,
    base_eta_tr: Optional[torch.Tensor] = None,
    link: str = "linear",
    steps: int = 75,
    lr: float = 0.08,
) -> tuple[np.ndarray, float]:
    """Differentiably polish (u, bias) for RunLengthHomopolymerFactor strictly on Train."""
    a_sz = x_tr.shape[1]
    if u_init is None:
        u_t = torch.randn(a_sz, dtype=torch.float32, device=x_tr.device)
    else:
        u_t = torch.as_tensor(u_init, dtype=torch.float32, device=x_tr.device).clone()
    u_t = u_t - u_t.mean()
    nrm = float(torch.norm(u_t).item())
    if nrm > 1e-6:
        u_t = u_t * (3.5 / nrm)
    u_p = nn.Parameter(u_t)
    b_p = nn.Parameter(torch.tensor(0.4, dtype=torch.float32, device=x_tr.device))
    scale_p = nn.Parameter(torch.tensor(1.0, dtype=torch.float32, device=x_tr.device))
    bias_out = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=x_tr.device))

    opt = torch.optim.Adam([u_p, b_p, scale_p, bias_out], lr=max(lr, 0.12))
    y_flat = target_y_tr.reshape(-1)
    eta_flat = base_eta_tr.reshape(-1) if base_eta_tr is not None else torch.zeros_like(y_flat)
    y_var = float(y_flat.var().item()) + 1e-6

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        phi = eval_run_length(x_tr, u_p, b_p, run_len, n_bins, pool_radius_bins, involution).reshape(-1)
        lin = eta_flat + scale_p * phi + bias_out
        pred = torch.sigmoid(lin) if link == "sigmoid" else lin
        loss = F.mse_loss(pred, y_flat) / y_var + 2e-4 * ((u_p - u_p.mean()) ** 2).mean()
        loss.backward()
        opt.step()

    u_out = (u_p.detach() - u_p.detach().mean()).cpu().numpy().astype(np.float32)
    return u_out, float(b_p.detach().item())


def polish_competitive_partition(
    phi_a_tr: torch.Tensor,
    phi_b_tr: torch.Tensor,
    target_y_tr: torch.Tensor,
    base_eta_tr: Optional[torch.Tensor] = None,
    link: str = "linear",
    steps: int = 75,
    lr: float = 0.08,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Polish Shea-Ackers steric competition parameters (gamma_a, gamma_b, bias_a, bias_b) on Train."""
    ma = float(phi_a_tr.mean().item()); sa = max(float(phi_a_tr.std().item()), 1e-6)
    mb = float(phi_b_tr.mean().item()); sb = max(float(phi_b_tr.std().item()), 1e-6)
    ga = nn.Parameter(torch.tensor(2.0, dtype=torch.float32, device=phi_a_tr.device))
    gb = nn.Parameter(torch.tensor(2.0, dtype=torch.float32, device=phi_a_tr.device))
    ba = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=phi_a_tr.device))
    bb = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=phi_a_tr.device))
    scale_p = nn.Parameter(torch.tensor(0.5, dtype=torch.float32, device=phi_a_tr.device))
    bias_out = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=phi_a_tr.device))

    opt = torch.optim.Adam([ga, gb, ba, bb, scale_p, bias_out], lr=lr)
    y_flat = target_y_tr.reshape(-1)
    eta_flat = base_eta_tr.reshape(-1) if base_eta_tr is not None else torch.zeros_like(y_flat)
    y_var = float(y_flat.var().item()) + 1e-6

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        phi = eval_competitive_partition(phi_a_tr, phi_b_tr, ga, gb, ba, bb, ma, sa, mb, sb).reshape(-1)
        lin = eta_flat + scale_p * phi + bias_out
        pred = torch.sigmoid(lin) if link == "sigmoid" else lin
        loss = F.mse_loss(pred, y_flat) / y_var + 1e-3 * (ga * ga + gb * gb)
        loss.backward()
        opt.step()

    return (
        float(ga.detach().item()), float(gb.detach().item()),
        float(ba.detach().item()), float(bb.detach().item()),
        ma, sa, mb, sb,
    )


# =============================================================================
# 5. Unified FQW + Extended Wake-Sleep Self-Abstractor
# =============================================================================
class UnifiedFQWSelfAbstractor:
    """Fused Level-1 FQW Geometry Triage + Level-2 Extended Wake-Sleep MDL Self-Abstractor.

    Automatically detects symmetry (no hardcoded RC required!), profiles spectral periodicity
    and run-length persistence from f_AI's Jacobian, and iteratively synthesizes & compresses
    abstractions across the complete 8-operator domain-agnostic algebra:
      - Order1Factor (Boltzmann / linear)
      - Order2Factor (epistasis-triggered lagged coupling / ADM)
      - PeriodicSpectralFactor (Fourier phase-invariant period T)
      - RunLengthHomopolymerFactor (contiguous tract / exclusion run)
      - PairwiseComposition (symmetric co-occurrence)
      - AsymmetricOffsetComposition (oriented signed-offset syntax)
      - CompetitivePartitionFactor (Shea-Ackers steric competition / repression)
      - CenterSurroundFactor (multi-scale DoG / spatial edge contrast)
    """

    def __init__(
        self,
        candidate_involution: Optional[Sequence[int]] = None,
        link: str = "linear",
        patch_width: int = 9,
        pool_radii: Sequence[int] = (0,),
        enable_periodic: bool = True,
        enable_run_length: bool = True,
        enable_asymmetric_offset: bool = True,
        enable_steric_competition: bool = True,
        enable_center_surround: bool = True,
        enable_macro_linear: bool = False,
        max_lag: int = 3,
        max_active_pairs: int = 3,
        max_bin_offset: int = 3,
        epistasis_ratio_thresh: float = 0.10,
        mdl_lambda: float = 1.0,
        min_mdl_gain_bits: float = 3.0,
        polish_steps: int = 65,
        seed: int = 42,
    ):
        self.candidate_involution = tuple(candidate_involution) if candidate_involution is not None else None
        self.involution: Optional[tuple[int, ...]] = None  # auto-inferred by FQW Level-1 profiler!
        self.link = link
        self.patch_width = int(patch_width)
        self.pool_radii = tuple(pool_radii)
        self.enable_periodic = bool(enable_periodic)
        self.enable_run_length = bool(enable_run_length)
        self.enable_asymmetric_offset = bool(enable_asymmetric_offset)
        self.enable_steric_competition = bool(enable_steric_competition)
        self.enable_center_surround = bool(enable_center_surround)
        self.enable_macro_linear = bool(enable_macro_linear)
        self.max_lag = int(max_lag)
        self.max_active_pairs = int(max_active_pairs)
        self.max_bin_offset = int(max_bin_offset)
        self.epistasis_ratio_thresh = float(epistasis_ratio_thresh)
        self.mdl_lambda = float(mdl_lambda)
        self.min_mdl_gain_bits = float(min_mdl_gain_bits)
        self.polish_steps = int(polish_steps)
        self.rng = np.random.default_rng(seed)
        self.library: list[AnyOperator] = []
        self.history: list[dict] = []
        self.geometry_profile: dict = {}
        self.fqw_catalog_summary: dict = {}
        self._op_counter = 0

    def _next_id(self, prefix: str) -> str:
        self._op_counter += 1
        return f"{prefix}_{self._op_counter}"

    @torch.no_grad()
    def _eval_library_matrix(
        self,
        ops: Sequence[AnyOperator],
        x_t: torch.Tensor,
        n_bins: int,
        x_pair_cache: dict[int, torch.Tensor],
    ) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
        n_seq = x_t.shape[0]
        if not ops:
            return np.zeros((n_seq * n_bins, 0), dtype=np.float32), {}
        phi_map: dict[str, torch.Tensor] = {}
        cols = []
        for op in ops:
            if isinstance(op, Order1Factor):
                phi = op.evaluate(x_t, n_bins=n_bins, involution=self.involution)
            elif isinstance(op, Order2Factor):
                phi = op.evaluate(x_t, n_bins=n_bins, involution=self.involution, x_pair_cache=x_pair_cache)
            elif isinstance(op, (PeriodicSpectralFactor, RunLengthHomopolymerFactor, SparseGlobalPairwiseFactor)):
                phi = op.evaluate(x_t, n_bins=n_bins, involution=self.involution)
            elif isinstance(op, PairwiseComposition):
                phi = eval_composition(phi_map[op.parent_a], phi_map[op.parent_b], op.bin_offset)
            elif isinstance(op, AsymmetricOffsetComposition):
                phi = eval_asymmetric_offset(phi_map[op.parent_a], phi_map[op.parent_b], op.signed_offset)
            elif isinstance(op, CompetitivePartitionFactor):
                phi = eval_competitive_partition(
                    phi_map[op.parent_a], phi_map[op.parent_b],
                    op.gamma_a, op.gamma_b, op.bias_a, op.bias_b,
                    op.mean_a, op.std_a, op.mean_b, op.std_b,
                )
            elif isinstance(op, CenterSurroundFactor):
                phi = eval_center_surround(phi_map[op.parent_id], op.contrast_mode, op.radius_out)
            else:
                raise TypeError(f"Unsupported operator: {type(op)}")
            phi_map[op.op_id] = phi
            cols.append(phi.reshape(-1).cpu().numpy())
        return np.stack(cols, axis=1).astype(np.float32), phi_map

    def _mdl_bits(self, mse_val: float, n_val: int, n_train: int, ops: Sequence[AnyOperator]) -> dict[str, float]:
        var = max(float(mse_val), 1e-12)
        n_eff = float(max(n_train, n_val))
        l_data = 0.5 * n_eff * math.log2(2.0 * math.pi * math.e * var)
        bits_per_param = 0.5 * math.log2(max(2.0, float(n_train)))
        n_ops = max(2, len(ops))
        l_model = bits_per_param
        tot_p = 1
        for op in ops:
            p = op.effective_params()
            tot_p += p
            if isinstance(op, (PairwiseComposition, AsymmetricOffsetComposition, CompetitivePartitionFactor, CenterSurroundFactor)):
                sb = op.struct_bits(lib_size=n_ops)
            else:
                sb = op.struct_bits()
            l_model += p * bits_per_param + sb
        return {
            "mdl_total_bits": float(l_data + self.mdl_lambda * l_model),
            "l_data_bits": float(l_data),
            "l_model_bits": float(l_model),
            "effective_params": int(tot_p),
        }

    def _score_library(
        self,
        ops: Sequence[AnyOperator],
        x_tr: torch.Tensor,
        y_tr: np.ndarray,
        x_va: torch.Tensor,
        y_va: np.ndarray,
        n_bins: int,
        cache_tr: dict[int, torch.Tensor],
        cache_va: dict[int, torch.Tensor],
        x_te: Optional[torch.Tensor] = None,
        y_te: Optional[np.ndarray] = None,
        cache_te: Optional[dict[int, torch.Tensor]] = None,
    ) -> dict:
        Phi_tr, _ = self._eval_library_matrix(ops, x_tr, n_bins, cache_tr)
        Phi_va, _ = self._eval_library_matrix(ops, x_va, n_bins, cache_va)
        Phi_te = self._eval_library_matrix(ops, x_te, n_bins, cache_te)[0] if (x_te is not None and cache_te is not None) else None

        y_tr_f = y_tr.reshape(-1)
        y_va_f = y_va.reshape(-1)
        p_tr, p_va, p_te, w_std, b0 = fit_head_and_predict(Phi_tr, y_tr_f, Phi_va, Phi_te, link=self.link)
        mse_va = float(np.mean((y_va_f - p_va) ** 2))
        r_va = float(np.corrcoef(y_va_f, p_va)[0, 1]) if np.std(p_va) > 1e-8 else 0.0
        mdl = self._mdl_bits(mse_va, len(y_va_f), len(y_tr_f), ops)
        out = {
            "mse_tr": float(np.mean((y_tr_f - p_tr) ** 2)),
            "mse_va": mse_va,
            "r_va": r_va,
            "p_tr": p_tr.reshape(y_tr.shape),
            "p_va": p_va.reshape(y_va.shape),
            "w_std": w_std,
            "b0": b0,
            **mdl,
        }
        if p_te is not None and y_te is not None:
            y_te_f = y_te.reshape(-1)
            out["mse_te"] = float(np.mean((y_te_f - p_te) ** 2))
            out["r_te"] = float(np.corrcoef(y_te_f, p_te)[0, 1]) if np.std(p_te) > 1e-8 else 0.0
            out["p_te"] = p_te.reshape(y_te.shape)
        return out

    def _sleep_prune(
        self,
        x_tr: torch.Tensor,
        y_tr: np.ndarray,
        x_va: torch.Tensor,
        y_va: np.ndarray,
        n_bins: int,
        cache_tr: dict[int, torch.Tensor],
        cache_va: dict[int, torch.Tensor],
        cur_eval: dict,
        verbose: bool = True,
    ) -> tuple[dict, list[str]]:
        """Sleep compression pass: flank trimming + backward redundancy elimination."""
        actions: list[str] = []
        # 1. Trim flanks on Order1
        for idx, op in enumerate(self.library):
            if not isinstance(op, Order1Factor) or op.width <= 4:
                continue
            col_n = np.linalg.norm(op.w1, axis=0)
            pk = float(col_n.max())
            if pk <= 1e-8:
                continue
            keep = np.where(col_n >= 0.22 * pk)[0]
            if len(keep) < 3:
                continue
            lo, hi = int(keep[0]), int(keep[-1]) + 1
            if lo == 0 and hi == op.width:
                continue
            trm = copy.deepcopy(op)
            trm.w1 = op.w1[:, lo:hi].copy()
            cand = list(self.library); cand[idx] = trm
            ev = self._score_library(cand, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
            if ev["mdl_total_bits"] < cur_eval["mdl_total_bits"] - 0.5:
                gain = cur_eval["mdl_total_bits"] - ev["mdl_total_bits"]
                self.library[idx] = trm; cur_eval = ev
                msg = f"SLEEP_TRIM({op.op_id}: w {op.width}->{trm.width}, ΔMDL=-{gain:.1f}b)"
                actions.append(msg)
                if verbose:
                    print(f"    [Sleep] {msg}", flush=True)

        # 2. Backward pruning of subsumed operators (respecting parent dependencies)
        protected = set()
        for op in self.library:
            if isinstance(op, (PairwiseComposition, AsymmetricOffsetComposition, CompetitivePartitionFactor)):
                protected.add(op.parent_a); protected.add(op.parent_b)
            elif isinstance(op, CenterSurroundFactor):
                protected.add(op.parent_id)

        improved = True
        while improved and len(self.library) > 1:
            improved = False
            best_drop, best_ev = None, cur_eval
            for idx, op in enumerate(self.library):
                if op.op_id in protected:
                    continue
                cand = self.library[:idx] + self.library[idx + 1 :]
                ev = self._score_library(cand, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                if ev["mdl_total_bits"] < best_ev["mdl_total_bits"] - 0.5:
                    best_ev, best_drop = ev, idx
            if best_drop is not None:
                dropped = self.library.pop(best_drop)
                gain = cur_eval["mdl_total_bits"] - best_ev["mdl_total_bits"]
                cur_eval = best_ev; improved = True
                msg = f"SLEEP_PRUNE({dropped.op_id}, ΔMDL=-{gain:.1f}b)"
                actions.append(msg)
                if verbose:
                    print(f"    [Sleep] {msg}", flush=True)
        return cur_eval, actions

    def fit(
        self,
        f_ai: Callable[[torch.Tensor], torch.Tensor],
        x_tr: torch.Tensor,
        y_tr: np.ndarray,
        x_va: torch.Tensor,
        y_va: np.ndarray,
        n_rounds: int = 8,
        x_te: Optional[torch.Tensor] = None,
        y_te: Optional[np.ndarray] = None,
        sleep_every: int = 2,
        verbose: bool = True,
    ) -> dict:
        """Run fused Level-1 FQW Geometry Triage + Level-2 Extended Wake-Sleep MDL."""
        n_bins = int(y_tr.shape[1])
        a_sz, seq_len = int(x_tr.shape[1]), int(x_tr.shape[2])
        cache_tr: dict[int, torch.Tensor] = {}
        cache_va: dict[int, torch.Tensor] = {}
        cache_te: dict[int, torch.Tensor] = {}

        # ---- LEVEL 1: FQW Behavioral Quotienting & Blind Geometry Triage ----
        fqw_cat = build_extended_quotiented_fqw_catalog(a_sz=a_sz, seq_len=min(seq_len, 80), local_w=self.patch_width, seed=0)
        self.fqw_catalog_summary = {
            "n_syntactic": fqw_cat["n_syntactic"],
            "n_quotient": fqw_cat["n_quotient"],
            "compression_ratio": fqw_cat["compression_ratio"],
        }
        self.geometry_profile = profile_blackbox_geometry_extended(
            f_ai, x_tr, candidate_involution=self.candidate_involution, window_width=self.patch_width
        )
        # Auto-select involution symmetry strictly from measured black-box invariance!
        self.involution = self.candidate_involution if self.geometry_profile["auto_use_involution"] else None

        with torch.no_grad():
            def _bpred(xt: torch.Tensor) -> np.ndarray:
                return np.concatenate([f_ai(xt[i : i + 128]).cpu().numpy() for i in range(0, len(xt), 128)], axis=0)
            y_ai_tr = _bpred(x_tr)
            y_ai_va = _bpred(x_va)
            y_ai_te = _bpred(x_te) if x_te is not None else None

        ai_r_va = float(np.corrcoef(y_va.ravel(), y_ai_va.ravel())[0, 1])
        ai_r_te = float(np.corrcoef(y_te.ravel(), y_ai_te.ravel())[0, 1]) if (y_te is not None and y_ai_te is not None) else None

        cur_eval = self._score_library(self.library, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, x_te, y_te, cache_te)
        self.history = [{
            "round": 0, "gate": "INIT", "action": "EMPTY",
            "n_ops": 0, "val_r": round(cur_eval["r_va"], 4),
            "val_mdl_bits": round(cur_eval["mdl_total_bits"], 2),
            "effective_params": cur_eval["effective_params"],
            "test_r": round(cur_eval["r_te"], 4) if "r_te" in cur_eval else None,
        }]
        if verbose:
            gp = self.geometry_profile
            print(
                f"[Unified-FQW] Catalog {fqw_cat['n_syntactic']}->{fqw_cat['n_quotient']} ({fqw_cat['compression_ratio']}x) | "
                f"flip_inv={gp['flip_invariance']:.3f} (sym={'ON' if self.involution else 'OFF'}) | "
                f"loc={gp['locality_score']:.2f} | spec={gp['spectral_periodicity_score']:.2f} (T={gp['dominant_period']:.1f}) | "
                f"run_pers={gp['run_persistence']:.2f} | f_AI val_r={ai_r_va:.4f}",
                flush=True,
            )

        y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(x_tr.device)

        for rd in range(1, n_rounds + 1):
            delta_adv = compute_ai_advantage_residual(y_tr, cur_eval["p_tr"], y_ai_tr)
            raw_res = (y_tr - cur_eval["p_tr"]).astype(np.float32)
            if self.link == "sigmoid":
                p_c = np.clip(cur_eval["p_tr"], 1e-4, 1.0 - 1e-4)
                base_eta_t = torch.from_numpy(np.log(p_c / (1.0 - p_c)).astype(np.float32)).to(x_tr.device)
            else:
                base_eta_t = torch.from_numpy(cur_eval["p_tr"].astype(np.float32)).to(x_tr.device)
            adv_abs = np.abs(delta_adv)
            adv_w_np = 1.0 + 2.0 * (adv_abs / (float(adv_abs.mean()) + 1e-6))
            adv_w_t = torch.from_numpy((adv_w_np / float(adv_w_np.mean())).astype(np.float32)).to(x_tr.device)

            # Differentiable G_cur(X) for functional divergence nabla_X(f_AI - G) & residual epistasis
            g_w_std = cur_eval["w_std"]; g_b0 = float(cur_eval["b0"])
            Phi_cur, phi_tr_map = self._eval_library_matrix(self.library, x_tr, n_bins, cache_tr)
            g_mean_t = torch.as_tensor(Phi_cur.mean(axis=0), dtype=x_tr.dtype, device=x_tr.device) if len(self.library) else None
            g_std_t = torch.as_tensor(np.maximum(Phi_cur.std(axis=0), 1e-6), dtype=x_tr.dtype, device=x_tr.device) if len(self.library) else None
            g_w_t = torch.as_tensor(g_w_std, dtype=x_tr.dtype, device=x_tr.device) if len(self.library) else None

            def _cur_g_fn(xb: torch.Tensor) -> torch.Tensor:
                if not self.library:
                    return torch.full((xb.shape[0], n_bins), g_b0, dtype=xb.dtype, device=xb.device)
                pmap: dict[str, torch.Tensor] = {}
                lc: dict[int, torch.Tensor] = {}
                cols_t = []
                for o in self.library:
                    if isinstance(o, Order1Factor):
                        ph = o.evaluate(xb, n_bins=n_bins, involution=self.involution)
                    elif isinstance(o, Order2Factor):
                        ph = o.evaluate(xb, n_bins=n_bins, involution=self.involution, x_pair_cache=lc)
                    elif isinstance(o, (PeriodicSpectralFactor, RunLengthHomopolymerFactor, SparseGlobalPairwiseFactor)):
                        ph = o.evaluate(xb, n_bins=n_bins, involution=self.involution)
                    elif isinstance(o, PairwiseComposition):
                        ph = eval_composition(pmap[o.parent_a], pmap[o.parent_b], o.bin_offset)
                    elif isinstance(o, AsymmetricOffsetComposition):
                        ph = eval_asymmetric_offset(pmap[o.parent_a], pmap[o.parent_b], o.signed_offset)
                    elif isinstance(o, CompetitivePartitionFactor):
                        ph = eval_competitive_partition(
                            pmap[o.parent_a], pmap[o.parent_b], o.gamma_a, o.gamma_b, o.bias_a, o.bias_b,
                            o.mean_a, o.std_a, o.mean_b, o.std_b,
                        )
                    else:
                        ph = eval_center_surround(pmap[o.parent_id], o.contrast_mode, o.radius_out)
                    pmap[o.op_id] = ph
                    cols_t.append(ph)
                stk = torch.stack(cols_t, dim=-1)
                z = (stk - g_mean_t.view(1, 1, -1)) / g_std_t.view(1, 1, -1)
                lin = (z * g_w_t.view(1, 1, -1)).sum(dim=-1) + g_b0
                return torch.sigmoid(lin) if self.link == "sigmoid" else lin

            candidates: list[tuple[str, list[AnyOperator], dict]] = []

            # ---- POOL A: Functional-Divergence Gradient Clustering -> Order1Factor ----
            grad_seeds = extract_gradient_patch_proposals(
                f_ai=f_ai, x_tr=x_tr,
                delta_ai_win=delta_adv if float(np.abs(delta_adv).max()) > 1e-4 else raw_res,
                width=self.patch_width, n_clusters=4, involution=self.involution,
                rng=self.rng, g_cur_fn=_cur_g_fn if len(self.library) > 0 else None,
                search_bin_margin=self.max_bin_offset if (n_bins > 2 and self.enable_asymmetric_offset) else 0,
            )
            for s_idx, w1_init in enumerate(grad_seeds):
                for rad in self.pool_radii:
                    w1_p, b_p, m_p = polish_order1_operator(
                        w1_init, x_tr, y_tr_t, n_bins, "boltzmann", rad,
                        involution=self.involution, steps=self.polish_steps,
                        base_eta_tr=base_eta_t, link=self.link, sample_weights=adv_w_t,
                    )
                    op = Order1Factor(self._next_id("O1"), w1_p, b_p, m_p, "boltzmann", rad, f"grad_{s_idx}")
                    clib = self.library + [op]
                    ev = self._score_library(clib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"ADD_ORDER1({op.op_id}, w={op.width}, r={rad})", clib, ev))

            # ---- POOL B: PeriodicSpectralFactor (Fourier phase-invariant period T) ----
            if self.enable_periodic and rd <= 4:
                has_per = any(isinstance(o, PeriodicSpectralFactor) for o in self.library)
                if not has_per:
                    seed_periods = [float(self.geometry_profile["dominant_period"])]
                    # Also test standard biophysical/general harmonics if dominant period differs
                    for p_try in (3.6, 10.5):
                        if all(abs(p_try - sp) > 1.2 for sp in seed_periods) and p_try < seq_len / 2.2:
                            seed_periods.append(p_try)
                    for T_init in seed_periods[:2]:
                        rad = self.pool_radii[-1]
                        u_p, T_p = polish_periodic_operator(
                            x_tr, y_tr_t, n_bins, T_init, pool_radius_bins=rad,
                            base_eta_tr=base_eta_t, link=self.link, steps=self.polish_steps
                        )
                        op_per = PeriodicSpectralFactor(self._next_id("PER"), u_p, T_p, rad)
                        clib = self.library + [op_per]
                        ev = self._score_library(clib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                        candidates.append((f"ADD_PERIODIC({op_per.op_id}, T={T_p:.2f}, r={rad})", clib, ev))

            # ---- POOL C: RunLengthHomopolymerFactor (contiguous tract / exclusion) ----
            if self.enable_run_length and rd <= 5:
                has_run = any(isinstance(o, RunLengthHomopolymerFactor) for o in self.library)
                if not has_run:
                    # Seed u from mean channel direction of strongest gradient seed (if available)
                    u_seed = grad_seeds[0].mean(axis=1) if grad_seeds else None
                    for k_run in (5, 6):
                        if k_run >= seq_len:
                            continue
                        rad = self.pool_radii[0]
                        u_r, b_r = polish_run_length_operator(
                            x_tr, y_tr_t, n_bins, run_len=k_run, u_init=u_seed,
                            pool_radius_bins=rad, involution=self.involution,
                            base_eta_tr=base_eta_t, link=self.link, steps=self.polish_steps
                        )
                        op_run = RunLengthHomopolymerFactor(self._next_id("RUN"), u_r, b_r, k_run, rad)
                        clib = self.library + [op_run]
                        ev = self._score_library(clib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                        candidates.append((f"ADD_RUNLEN({op_run.op_id}, k={k_run}, r={rad})", clib, ev))

            # ---- POOL D: Macroscopic Linear Order1 (w=1) & Order2 (w=2, lag=1) ----
            if self.enable_macro_linear and rd <= 5:
                max_rad = max(self.pool_radii)
                if not any(isinstance(o, Order2Factor) and o.mode == "linear_avg" and o.width == 2 for o in self.library):
                    base_o1 = Order1Factor(self._next_id("O2_macro"), np.zeros((a_sz, 2), dtype=np.float32), 1.0, 0.0, "linear_avg", max_rad)
                    w1_p, w2_p, _, _ = polish_order2_operator(
                        base_o1, lag=1, active_pairs=(0,), x_tr=x_tr,
                        target_res_tr=torch.from_numpy(raw_res).to(x_tr.device),
                        n_bins=n_bins, involution=self.involution, x_pair_cache=cache_tr, steps=45, lr=0.08
                    )
                    op_m2 = Order2Factor(base_o1.op_id, w1_p, w2_p, 1, (0,), 1.0, 0.0, "linear_avg", max_rad, "macro_order2")
                    clib = self.library + [op_m2]
                    ev = self._score_library(clib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"ADD_MACRO_O2({op_m2.op_id}, w=2, r={max_rad})", clib, ev))

            # ---- POOL E: 2nd-Order Residual Epistasis -> Order1 to Order2(lag) Upgrade ----
            for idx, op in enumerate(self.library):
                if not isinstance(op, Order1Factor) or op.upgraded_to_order2 or op.width < 3 or op.mode != "boltzmann":
                    continue
                epi = probe_second_order_epistasis(
                    f_ai=f_ai, x_tr=x_tr, op=op, n_bins=n_bins,
                    max_lag=self.max_lag, n_patches=48, involution=self.involution,
                    op_baseline_fn=_cur_g_fn,
                )
                mean_1st_e = float(epi["mean_1st_order"]) + 1e-8
                other_ops = [o for j, o in enumerate(self.library) if j != idx and isinstance(o, (Order1Factor, Order2Factor, PeriodicSpectralFactor, RunLengthHomopolymerFactor))]
                if other_ops:
                    ev_o = self._score_library(other_ops, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    part_res = torch.from_numpy((y_tr - ev_o["p_tr"]).astype(np.float32)).to(x_tr.device)
                else:
                    part_res = torch.from_numpy((y_tr - y_tr.mean()).astype(np.float32)).to(x_tr.device)

                for cand_lag, prof in epi.get("lag_profiles", {}).items():
                    if len(prof) == 0:
                        continue
                    pk_e = float(np.max(prof))
                    lag_ratio = pk_e / mean_1st_e
                    if lag_ratio < self.epistasis_ratio_thresh:
                        continue
                    n_sel = min(self.max_active_pairs, len(prof))
                    top_p = sorted(int(i) for i in np.argsort(prof)[-n_sel:])
                    act_pairs = tuple(p_i for p_i in top_p if float(prof[p_i]) >= 0.35 * pk_e) or (int(np.argmax(prof)),)
                    w1_u, w2_u, b_u, m_u = polish_order2_operator(
                        op, lag=int(cand_lag), active_pairs=act_pairs, x_tr=x_tr, target_res_tr=part_res,
                        n_bins=n_bins, involution=self.involution, x_pair_cache=cache_tr, steps=int(self.polish_steps * 1.4)
                    )
                    op_up = Order2Factor(
                        op.op_id, w1_u, w2_u, int(cand_lag), act_pairs, b_u, m_u, op.mode, op.pool_radius_bins,
                        f"epistasis(lag={cand_lag},r={lag_ratio:.2f})", epi["lag_peak"]
                    )
                    clib = list(self.library); clib[idx] = op_up
                    ev = self._score_library(clib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"UPGRADE_ORDER2({op.op_id}, lag={cand_lag}, pairs={act_pairs})", clib, ev))

            # ---- POOL F: Higher-Order Compositions (Asymmetric Offset, Steric Competition, Center-Surround) ----
            base_ops = [o for o in self.library if isinstance(o, (Order1Factor, Order2Factor, PeriodicSpectralFactor, RunLengthHomopolymerFactor))]
            r_flat = (0.7 * delta_adv + 0.3 * raw_res).ravel()
            r_c = r_flat - r_flat.mean(); r_nrm = float(np.linalg.norm(r_c)) + 1e-8

            # F1. Asymmetric (oriented) offset composition:
            #   (a) Between any two already-minted operators in the library.
            #   (b) 2-step Distal-Partner Lookahead (breaks zero-marginal reachability traps!):
            #       when a distal partner B at b + delta has ZERO marginal effect at bin b until
            #       composed with A(b), jointly propose (B_new + AsymmetricOffset(A -> B_new, delta))!
            if len(base_ops) >= 2 and self.enable_asymmetric_offset:
                existing_asym = {(o.parent_a, o.parent_b, o.signed_offset) for o in self.library if isinstance(o, AsymmetricOffsetComposition)}
                offsets = list(range(-self.max_bin_offset, self.max_bin_offset + 1)) if n_bins > 2 else [0]
                best_sc, best_spec = 0.03, None
                for oa in base_ops:
                    for ob in base_ops:
                        for off in offsets:
                            if oa.op_id == ob.op_id and off <= 0:
                                continue
                            if (oa.op_id, ob.op_id, off) in existing_asym:
                                continue
                            if off == 0 and oa.op_id > ob.op_id:
                                continue
                            prod = eval_asymmetric_offset(phi_tr_map[oa.op_id], phi_tr_map[ob.op_id], off).reshape(-1).cpu().numpy()
                            pc = prod - prod.mean()
                            sc = abs(float(np.dot(pc, r_c) / ((np.linalg.norm(pc) + 1e-8) * r_nrm)))
                            if sc > best_sc:
                                best_sc, best_spec = sc, (oa.op_id, ob.op_id, off)
                if best_spec is not None:
                    pa, pb, off = best_spec
                    op_a = AsymmetricOffsetComposition(self._next_id("AOFF"), pa, pb, off)
                    clib = self.library + [op_a]
                    ev = self._score_library(clib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"ASYM_COMPOSE({pa}->{pb}, δ={off:+d})", clib, ev))

            if len(base_ops) >= 1 and n_bins > 2 and self.enable_asymmetric_offset and grad_seeds:
                # 2-step lookahead for distal oriented partner B_seed at signed offset delta from A
                offsets_nz = [d for d in range(-self.max_bin_offset, self.max_bin_offset + 1) if d != 0]
                best_la_sc, best_la = 0.08, None
                with torch.no_grad():
                    for s_idx, w1_init in enumerate(grad_seeds[:3]):
                        w1_t = center_w1(torch.as_tensor(w1_init, dtype=torch.float32, device=x_tr.device))
                        s0 = F.conv1d(x_tr, w1_t.unsqueeze(0)).squeeze(1)
                        mu0 = float(torch.quantile(s0.reshape(-1), 0.96).item())
                        op_tmp = Order1Factor("_tmp", w1_init, 3.0, mu0, "boltzmann", self.pool_radii[0])
                        phi_tmp = op_tmp.evaluate(x_tr, n_bins=n_bins, involution=self.involution)
                        for oa in base_ops[:3]:
                            for off in offsets_nz:
                                prod = eval_asymmetric_offset(phi_tr_map[oa.op_id], phi_tmp, off).reshape(-1).cpu().numpy()
                                pc = prod - prod.mean()
                                sc = abs(float(np.dot(pc, r_c) / ((np.linalg.norm(pc) + 1e-8) * r_nrm)))
                                if sc > best_la_sc:
                                    best_la_sc = sc
                                    best_la = (oa.op_id, w1_init, mu0, off)
                if best_la is not None:
                    pa_id, w1_init, mu0, off = best_la
                    # Polish B_new directly inside A(b) * B_new(b + off) against residual!
                    w1_p = nn.Parameter(center_w1(torch.as_tensor(w1_init, dtype=torch.float32, device=x_tr.device).clone()))
                    raw_b = nn.Parameter(torch.tensor(2.5, dtype=torch.float32, device=x_tr.device))
                    mu_p = nn.Parameter(torch.tensor(mu0, dtype=torch.float32, device=x_tr.device))
                    sc_p = nn.Parameter(torch.tensor(0.5, dtype=torch.float32, device=x_tr.device))
                    bi_p = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=x_tr.device))
                    opt_la = torch.optim.Adam([w1_p, raw_b, mu_p, sc_p, bi_p], lr=0.05)
                    y_f = y_tr_t.reshape(-1); e_f = base_eta_t.reshape(-1); yv = float(y_f.var().item()) + 1e-6
                    phi_pa = phi_tr_map[pa_id].detach()
                    from .neural_algebraic_abstractor import eval_order1_tensor, trim_weak_flanks_w1
                    for _ in range(self.polish_steps):
                        opt_la.zero_grad(set_to_none=True)
                        bv = F.softplus(raw_b) + 0.25
                        phi_b = eval_order1_tensor(x_tr, w1_p, bv, mu_p, n_bins, "boltzmann", self.pool_radii[0], self.involution)
                        comp = eval_asymmetric_offset(phi_pa, phi_b, off).reshape(-1)
                        lin = e_f + sc_p * comp + bi_p
                        pred = torch.sigmoid(lin) if self.link == "sigmoid" else lin
                        loss = F.mse_loss(pred, y_f) / yv + 0.01 * (center_w1(w1_p) ** 2).mean()
                        loss.backward(); opt_la.step()
                    w1_fin = trim_weak_flanks_w1(center_w1(w1_p.detach()).cpu().numpy(), 0.22, 5)
                    op_b = Order1Factor(
                        self._next_id("O1_dist"), w1_fin, float((F.softplus(raw_b.detach()) + 0.25).item()),
                        float(mu_p.detach().item()), "boltzmann", self.pool_radii[0], f"distal_partner(δ={off:+d})"
                    )
                    op_c = AsymmetricOffsetComposition(self._next_id("AOFF"), pa_id, op_b.op_id, off)
                    clib = self.library + [op_b, op_c]
                    ev = self._score_library(clib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"DISTAL_ASYM({pa_id}->{op_b.op_id}, δ={off:+d})", clib, ev))

            # F2. Shea-Ackers Steric Competition (CompetitivePartitionFactor)
            if len(base_ops) >= 2 and self.enable_steric_competition:
                existing_st = {(o.parent_a, o.parent_b) for o in self.library if isinstance(o, CompetitivePartitionFactor)}
                # Test ordered pairs (A repressed by B) — cap to top 4 base_ops for speed
                for oa in base_ops[:4]:
                    for ob in base_ops[:4]:
                        if oa.op_id == ob.op_id or (oa.op_id, ob.op_id) in existing_st:
                            continue
                        ga, gb, ba, bb, ma, sa, mb, sb = polish_competitive_partition(
                            phi_tr_map[oa.op_id], phi_tr_map[ob.op_id], y_tr_t,
                            base_eta_tr=base_eta_t, link=self.link, steps=60
                        )
                        op_st = CompetitivePartitionFactor(
                            self._next_id("STERIC"), oa.op_id, ob.op_id, ga, gb, ba, bb, ma, sa, mb, sb
                        )
                        clib = self.library + [op_st]
                        ev = self._score_library(clib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                        candidates.append((f"STERIC_COMP({oa.op_id} vs {ob.op_id})", clib, ev))

            # F3. Center-Surround / Boundary Edge Contrast (only meaningful for multi-bin spatial fields)
            if len(base_ops) >= 1 and n_bins >= 5 and self.enable_center_surround:
                existing_cs = {(o.parent_id, o.contrast_mode, o.radius_out) for o in self.library if isinstance(o, CenterSurroundFactor)}
                best_cs_sc, best_cs_spec = 0.04, None
                for oa in base_ops:
                    for cmode in ("dog", "edge"):
                        for rout in (2, 4):
                            if (oa.op_id, cmode, rout) in existing_cs:
                                continue
                            val = eval_center_surround(phi_tr_map[oa.op_id], cmode, rout).reshape(-1).cpu().numpy()
                            vc = val - val.mean()
                            sc = abs(float(np.dot(vc, r_c) / ((np.linalg.norm(vc) + 1e-8) * r_nrm)))
                            if sc > best_cs_sc:
                                best_cs_sc, best_cs_spec = sc, (oa.op_id, cmode, rout)
                if best_cs_spec is not None:
                    pid, cmode, rout = best_cs_spec
                    op_cs = CenterSurroundFactor(self._next_id("CS"), pid, cmode, rout)
                    clib = self.library + [op_cs]
                    ev = self._score_library(clib, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va)
                    candidates.append((f"CENTER_SURR({pid}, {cmode}, r={rout})", clib, ev))

            if not candidates:
                break
            candidates.sort(key=lambda t: t[2]["mdl_total_bits"])
            best_desc, best_lib, best_ev = candidates[0]
            mdl_gain = cur_eval["mdl_total_bits"] - best_ev["mdl_total_bits"]

            if mdl_gain >= self.min_mdl_gain_bits:
                self.library = best_lib
                cur_eval = self._score_library(self.library, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, x_te, y_te, cache_te)
                gate = "ACCEPT"
            else:
                gate = "REJECT_MDL"

            sleep_actions: list[str] = []
            if gate == "ACCEPT" and (rd % sleep_every == 0 or rd == n_rounds):
                cur_eval, sleep_actions = self._sleep_prune(
                    x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, cur_eval, verbose=verbose
                )
                if x_te is not None:
                    cur_eval = self._score_library(self.library, x_tr, y_tr, x_va, y_va, n_bins, cache_tr, cache_va, x_te, y_te, cache_te)

            row = {
                "round": rd, "gate": gate, "action": best_desc,
                "mdl_gain_bits": round(float(mdl_gain), 2),
                "sleep_actions": sleep_actions,
                "n_ops": len(self.library),
                "val_r": round(cur_eval["r_va"], 4),
                "val_mdl_bits": round(cur_eval["mdl_total_bits"], 2),
                "effective_params": cur_eval["effective_params"],
                "test_r": round(cur_eval["r_te"], 4) if "r_te" in cur_eval else None,
            }
            self.history.append(row)
            if verbose:
                te_s = f" | test_r={cur_eval['r_te']:.4f}" if "r_te" in cur_eval else ""
                print(
                    f"  [Rd {rd:2d}] {gate:10s} {best_desc:42s} | ΔMDL={-mdl_gain:+7.1f}b | "
                    f"ops={len(self.library):2d} ({cur_eval['effective_params']:3d}p) | "
                    f"val_r={cur_eval['r_va']:.4f}{te_s}",
                    flush=True,
                )
            if gate == "REJECT_MDL":
                break

        return {
            "fqw_catalog": self.fqw_catalog_summary,
            "geometry_profile": self.geometry_profile,
            "auto_involution": self.involution,
            "ai_val_r": round(ai_r_va, 4),
            "ai_test_r": round(ai_r_te, 4) if ai_r_te is not None else None,
            "final_eval": {k: v for k, v in cur_eval.items() if k not in ("p_tr", "p_va", "p_te", "w_std")},
            "head_weights_std": [round(float(x), 4) for x in cur_eval["w_std"]],
            "history": self.history,
            "library_types": [type(o).__name__ for o in self.library],
        }
