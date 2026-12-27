#!/usr/bin/env python3
"""
Track 1: Approximate Analytical Multi-Layer Scaffolding (L1 -> L2 -> L3)
Along the Path of Learning — Mechanistic 3-Layer Real-Motif DNA Benchmark.

Tests the hypothesis:
  "The analytical solution at higher layers does NOT need to be correct —
   merely an approximation along the path of learning so that the graph is
   approximately correct and SGD can deform past the approximation to find
   better optima."

Ground Truth (60-bp DNA, 12 real Tier-1 human PDB TFs from 12 unique families):
  - Layer 1: Exact 12-TF PWM scanning + local steric competition (9 'known' TFs + 3 unannotated rare TFs).
  - Layer 2: Nonlinear module assembly:
      * Collaborative Hill chromatin opening by pioneer TFs (0, 1, 2) gating activators (3..8)
      * Proximity-dependent geometric-mean heterodimers: (3,4), (5,6), (7,8) within <= 20 bp
      * Local repressor silencing: TF 2 represses module (3,4)
      * Unannotated biological exceptions: rare heterodimer (9,10) + rare pioneer (11)
  - Layer 3: Asymmetric Enhancer(Left)-Promoter(Right) synergy + finite-Mediator Michaelis-Menten saturation.

Approximate Analytical Scaffold (Deliberately WRONG / Misspecified at L1, L2, L3):
  - Approx L1: Misses all 3 rare TFs; noisy PWMs (sigma_pwm); wrong temperature; coarse 1-step steric norm.
  - Approx L2: Coarse bilinear/linear graph (wrong nonlinearity), missing edges, noisy/flipped weights,
               spurious false edges, zero knowledge of rare TFs or exceptions.
  - Approx L3: Coarse linear/tanh pooling with wrong K_m and missing L*R synergy.

Controlled Arms (exact same data splits, seeds, and evaluation):
  1. pure_e2e_cnn            : Matched 3-layer RC-equivariant ConvNet + MLP (no scaffold)
  2. frozen_approx_L123      : Raw approximate L1+L2+L3 + affine scale (shows how wrong approx is)
  3. hard_approx_L123_cal    : Calibrates only scalars inside fixed approx L1+L2+L3 (Law-2 ceiling)
  4. L1_only_plus_e2e_L23    : Relaxable approx L1 + unconstrained random neural L2 & L3
  5. scaffold_L123_relax     : Approx analytical L1+L2+L3 + progressive relaxation + zero-init residuals
  6. scaffold_L123_homotopy  : Path-only scaffold: anneals explicit approx shortcut gamma: 1->0 into learned graph
  7. wrong_graph_null_L123   : Identical to scaffold_L123_relax, but L2/L3 approx graph is randomly permuted!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ATLAS_PATH = "/home/agy/.gemini/antigravity-cli/scratch/biophys/TFin3D/pfmc2/atlas_v03/atlas_v03_compact.json"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def load_12_tier1_pwms(width: int = 10) -> Tuple[np.ndarray, List[str]]:
    """Load 12 real Tier-1 human PDB TFs from 12 distinct structural families, cropped/padded to width W."""
    data = json.load(open(ATLAS_PATH))
    chosen = []
    seen_fam = set()
    for e in data["entries"]:
        if int(e.get("tier", 9)) != 1:
            continue
        fam = e.get("family", "")
        if fam in seen_fam:
            continue
        pfm = np.asarray(e["pfm"], dtype=np.float64)  # (4, W_raw)
        if pfm.shape[0] != 4 or pfm.shape[1] < 8:
            continue
        # Crop highest-IC contiguous window of length `width` (or pad with uniform 0.25)
        probs = (pfm + 0.5) / (pfm.sum(axis=0, keepdims=True) + 2.0)
        ic = 2.0 + np.sum(probs * np.log2(np.clip(probs, 1e-9, 1.0)), axis=0)
        W_raw = probs.shape[1]
        if W_raw >= width:
            best_i = int(np.argmax([ic[i : i + width].sum() for i in range(W_raw - width + 1)]))
            sub = probs[:, best_i : best_i + width]
        else:
            pad_l = (width - W_raw) // 2
            pad_r = width - W_raw - pad_l
            sub = np.pad(probs, ((0, 0), (pad_l, pad_r)), constant_values=0.25)
        # Convert to centered log-odds PWM (zero-mean per column, normalized scale)
        pwm = np.log(np.clip(sub, 1e-4, 1.0) / 0.25)
        pwm = pwm - pwm.mean(axis=0, keepdims=True)
        # Scale so max site score is ~7.5
        max_score = float(np.sum(np.max(pwm, axis=0)))
        pwm = pwm * (7.5 / max(max_score, 1e-6))
        chosen.append((pwm.astype(np.float32), f"{e['tf']}({fam})"))
        seen_fam.add(fam)
        if len(chosen) == 12:
            break
    pwms = np.stack([c[0] for c in chosen], axis=0)  # (12, 4, W)
    names = [c[1] for c in chosen]
    return pwms, names


def rc_pwm(pwms: np.ndarray) -> np.ndarray:
    return pwms[:, ::-1, ::-1].copy()


def sample_motif_seq(rng: np.random.Generator, pwm: np.ndarray, temp: float = 0.85) -> np.ndarray:
    """Sample a binding site from the motif Boltzmann distribution."""
    logits = pwm / temp
    logits = logits - logits.max(axis=0, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=0, keepdims=True)
    W = pwm.shape[1]
    out = np.zeros(W, dtype=np.int64)
    for j in range(W):
        out[j] = rng.choice(4, p=probs[:, j])
    return out


class True3LayerSystem:
    """Exact ground-truth 3-layer biophysical regulatory system on 60-bp DNA."""

    def __init__(self, pwms: np.ndarray, seq_len: int = 60):
        self.pwms = pwms  # (12, 4, W)
        self.W = pwms.shape[2]
        self.L = seq_len
        self.M = pwms.shape[0]
        self.pwms_t = torch.from_numpy(pwms)
        self.pwms_rc_t = torch.from_numpy(rc_pwm(pwms))
        # Per-TF binding thresholds mu_m (sharp realistic binding: ~0.9 on planted site, ~1e-4 on random DNA)
        self.mu = torch.tensor(
            [5.2, 5.2, 5.2, 5.1, 5.1, 5.1, 5.1, 5.1, 5.1, 5.0, 5.0, 5.0], dtype=torch.float32
        )

    @torch.no_grad()
    def evaluate_torch(self, x_onehot: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x_onehot: (B, 4, L)
        Returns exact L1 occupancies, L2 module activations, L3 expression.
        """
        B, _, L = x_onehot.shape
        # --- Layer 1: Exact DS PWM scanning + local steric competition ---
        s_fwd = F.conv1d(x_onehot, self.pwms_t, padding=self.W // 2)[:, :, :L]
        s_rev = F.conv1d(x_onehot, self.pwms_rc_t, padding=self.W // 2)[:, :, :L]
        s_max = torch.maximum(s_fwd, s_rev)  # (B, 12, L)
        # Boltzmann weights w_m(i) = exp(2.0 * (s_max - mu_m)) -> sharp true sites, ~0 background
        w = torch.exp(torch.clamp(2.0 * (s_max - self.mu.view(1, -1, 1)), -14.0, 10.0))
        # Local 9-bp steric exclusion pool (multi-TF competition in a sliding window)
        pool = F.avg_pool1d(w.sum(dim=1, keepdim=True), kernel_size=9, stride=1, padding=4) * 9.0
        occ = w / (1.0 + pool)  # (B, 12, L) exact local steric occupancy in [0, 1]

        # Domain-specific occupancy sums: Left enhancer [0:30], Right promoter [30:60]
        occ_L = occ[:, :, : L // 2].sum(dim=-1)  # (B, 12)
        occ_R = occ[:, :, L // 2 :].sum(dim=-1)  # (B, 12)
        occ_tot = occ_L + occ_R  # (B, 12)

        # --- Layer 2: Nonlinear module assembly, chromatin gating, proximity heterodimers ---
        # Pioneer chromatin opening (Hill n=2) — TFs 0, 1, 2 (and rare pioneer TF 11!)
        pioneer_L = occ_L[:, 0] + occ_L[:, 1] + 0.7 * occ_L[:, 2] + 1.3 * occ_L[:, 11]
        pioneer_R = occ_R[:, 0] + occ_R[:, 1] + 0.7 * occ_R[:, 2] + 1.3 * occ_R[:, 11]
        g_open_L = 0.20 + 0.80 * (pioneer_L ** 2) / (0.35 ** 2 + pioneer_L ** 2)
        g_open_R = 0.20 + 0.80 * (pioneer_R ** 2) / (0.35 ** 2 + pioneer_R ** 2)

        # Proximity-coupled heterodimers within <= 18 bp (using smooth 19-bp local window co-occupancy)
        occ_win = F.avg_pool1d(occ, kernel_size=19, stride=1, padding=9) * 19.0  # local neighborhood
        def prox_dimer(i: int, j: int, sl: slice) -> torch.Tensor:
            # Smooth Michaelis-Menten AND gate (0 when either TF is absent, ~1 when both co-bind!)
            a, b = occ[:, i, sl], occ_win[:, j, sl]
            pair = (2.0 * a * b) / (0.25 + a + b)
            return pair.sum(dim=-1)

        sl_L = slice(0, L // 2)
        sl_R = slice(L // 2, L)

        # Repressor TF 2 selectively silences heterodimer (3, 4)
        rep_gate_L = 1.0 / (1.0 + 2.5 * occ_L[:, 2])
        rep_gate_R = 1.0 / (1.0 + 2.5 * occ_R[:, 2])

        d34_L = prox_dimer(3, 4, sl_L) * rep_gate_L
        d34_R = prox_dimer(3, 4, sl_R) * rep_gate_R
        d56_L = prox_dimer(5, 6, sl_L)
        d56_R = prox_dimer(5, 6, sl_R)
        d78_L = prox_dimer(7, 8, sl_L)
        d78_R = prox_dimer(7, 8, sl_R)

        # Unannotated rare biological exception: rare heterodimer (9, 10)
        d910_L = prox_dimer(9, 10, sl_L)
        d910_R = prox_dimer(9, 10, sl_R)

        # Module activities (gated by chromatin opening!) — ~75% dominant 3-layer grammar, ~25% unannotated rare exceptions
        act_L = g_open_L * (0.70 * (occ_L[:, 3] + occ_L[:, 5] + occ_L[:, 7]) + 2.4 * d34_L + 2.2 * d56_L + 2.0 * d78_L)
        act_R = g_open_R * (0.70 * (occ_R[:, 4] + occ_R[:, 6] + occ_R[:, 8]) + 2.4 * d34_R + 2.2 * d56_R + 2.0 * d78_R)
        rare_mod = 0.85 * (d910_L + d910_R) + 0.35 * occ_tot[:, 11]
        rep_mod = 0.75 * occ_tot[:, 2]

        # --- Layer 3: Asymmetric Enhancer(L)-Promoter(R) Synergy + Finite-Mediator Saturation ---
        raw_drive = 1.2 * act_L + 1.1 * act_R + 2.8 * (act_L * act_R) + rare_mod
        y_clean = 4.5 * (raw_drive / (1.8 + raw_drive)) - 0.65 * rep_mod

        return {
            "y": y_clean,
            "occ": occ,
            "act_L": act_L,
            "act_R": act_R,
            "rare_mod": rare_mod,
        }

    def generate_dataset(
        self, n_seq: int, seed: int, noise_std: float = 0.15
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate realistic multi-motif 60-bp sequences (rich combinatorial coverage + rare TFs)."""
        rng = np.random.default_rng(seed)
        seqs = rng.integers(0, 4, size=(n_seq, self.L), dtype=np.int64)
        for idx in range(n_seq):
            # Plant 2 to 6 sites per sequence so L1 sterics, L2 dimers/pioneers, and L3 L-R synergy fire!
            n_sites = int(rng.integers(2, 7))
            for _ in range(n_sites):
                # 85% dominant (0..8), 15% rare (9..11)
                if rng.random() < 0.84:
                    tf = int(rng.integers(0, 9))
                else:
                    tf = int(rng.integers(9, 12))
                site = sample_motif_seq(rng, self.pwms[tf], temp=0.45)
                if rng.random() < 0.5:
                    site = (3 - site)[::-1]
                pos = int(rng.integers(0, self.L - self.W + 1))
                seqs[idx, pos : pos + self.W] = site
            # With 30% prob, plant a co-binding partner near an existing site to enrich L2 proximity dimers
            if rng.random() < 0.35:
                pair_choice = int(rng.integers(0, 4))
                a, b = [(3, 4), (5, 6), (7, 8), (9, 10)][pair_choice]
                if pair_choice == 3 and rng.random() > 0.30:
                    a, b = (3, 4)
                p1 = int(rng.integers(0, self.L - self.W - 12))
                p2 = min(self.L - self.W, p1 + int(rng.integers(8, 15)))
                s1 = sample_motif_seq(rng, self.pwms[a], temp=0.45)
                s2 = sample_motif_seq(rng, self.pwms[b], temp=0.45)
                seqs[idx, p1 : p1 + self.W] = s1
                seqs[idx, p2 : p2 + self.W] = s2

        x_oh = np.eye(4, dtype=np.float32)[seqs].transpose(0, 2, 1)  # (N, 4, L)
        out = self.evaluate_torch(torch.from_numpy(x_oh))
        y_clean = out["y"].numpy().astype(np.float32)
        y_noisy = y_clean + rng.normal(0.0, noise_std, size=y_clean.shape).astype(np.float32)
        return x_oh, y_noisy, y_clean


def build_snv_probes(
    sys_true: True3LayerSystem, x_test: np.ndarray, n_base: int = 80, seed: int = 999
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 1-bp SNV test probes (all causal & neutral mutations) on held-out sequences."""
    rng = np.random.default_rng(seed)
    base_idx = rng.choice(len(x_test), size=min(n_base, len(x_test)), replace=False)
    x_ref_list, x_alt_list = [], []
    for bi in base_idx:
        seq_oh = x_test[bi]  # (4, L)
        seq_int = seq_oh.argmax(axis=0)
        # Sample 12 positions per sequence
        positions = rng.choice(sys_true.L, size=12, replace=False)
        for pos in positions:
            cur = int(seq_int[pos])
            alt = (cur + int(rng.integers(1, 4))) % 4
            mut = seq_oh.copy()
            mut[:, pos] = 0.0
            mut[alt, pos] = 1.0
            x_ref_list.append(seq_oh)
            x_alt_list.append(mut)
    x_ref = np.stack(x_ref_list, axis=0)
    x_alt = np.stack(x_alt_list, axis=0)
    y_ref = sys_true.evaluate_torch(torch.from_numpy(x_ref))["y"].numpy()
    y_alt = sys_true.evaluate_torch(torch.from_numpy(x_alt))["y"].numpy()
    dy_true = y_alt - y_ref
    return x_ref, x_alt, dy_true, np.abs(dy_true) < 0.02


def build_approx_priors(
    true_pwms: np.ndarray, misspec: str = "moderate", seed: int = 0
) -> Dict[str, np.ndarray]:
    """
    Construct DELIBERATELY IMPERFECT / APPROXIMATE L1, L2, L3 analytical priors.
      - 'moderate': 9/12 TFs (misses 3 rare), noisy PWMs (sigma=0.45), misses 1 of 3 dimers,
                    noisy L2 interaction graph + 2 spurious edges, linear approx L2, wrong L3 K_m.
      - 'severe'  : 9/12 TFs (misses 3 rare), heavy PWM noise (sigma=0.80), misses 2 of 3 dimers,
                    1 flipped repressor sign, 4 spurious L2 edges, wrong pioneer weights.
    """
    rng = np.random.default_rng(seed + 12345)
    K_known = 9  # Always blind to rare TFs 9, 10, 11!
    sigma_pwm = {"mild": 0.18, "moderate": 0.45, "severe": 0.85}[misspec]
    approx_pwms = true_pwms[:K_known].copy() + rng.normal(0.0, sigma_pwm, size=true_pwms[:K_known].shape).astype(np.float32)
    approx_pwms -= approx_pwms.mean(axis=1, keepdims=True)
    # Re-normalize each approximate PWM to matched max-score scale (realistic noisy motif, no scale shift!)
    for k in range(K_known):
        ms = float(np.sum(np.max(approx_pwms[k], axis=0)))
        approx_pwms[k] *= (7.5 / max(ms, 1e-6))

    # Approximate L2 pioneer weights (9-dim): true pioneers are (0, 1, 2)
    if misspec == "mild":
        pioneer_w = np.array([0.9, 0.9, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    elif misspec == "moderate":
        pioneer_w = np.array([0.8, 0.7, 0.5, 0.1, 0.0, 0.1, 0.0, 0.0, 0.0], dtype=np.float32)
    else:
        pioneer_w = np.array([0.6, 0.3, 0.0, 0.25, 0.0, 0.25, 0.0, 0.0, 0.0], dtype=np.float32)

    # Approximate L2 pairwise interaction matrix J_approx (9 x 9 symmetric):
    # True pairs among 0..8: (3,4) strong, (5,6) strong, (7,8) strong, and TF 2 represses (3,4)
    J = np.zeros((K_known, K_known), dtype=np.float32)
    if misspec == "mild":
        # Knows (3,4), (5,6), (7,8) with coarse bilinear form & noisy weights + 1 spurious edge, misses all 3 rare TFs & TF2->(3,4) gating
        J[3, 4] = J[4, 3] = 1.1
        J[5, 6] = J[6, 5] = 1.0
        J[7, 8] = J[8, 7] = 0.7
        J[0, 5] = J[5, 0] = 0.25  # spurious
        rep_w = np.array([0.0, 0.0, 0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    elif misspec == "moderate":
        # Knows (3,4) and (5,6) approximately, MISSES (7,8), adds 2 spurious edges (0,5), (1,7), misses TF2 repression
        J[3, 4] = J[4, 3] = 0.9
        J[5, 6] = J[6, 5] = 0.8
        J[0, 5] = J[5, 0] = 0.4  # spurious
        J[1, 7] = J[7, 1] = -0.35  # spurious
        rep_w = np.array([0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    else:
        # Severe: only knows (3,4) weakly, MISSES (5,6) & (7,8), adds 4 spurious edges, wrong repressor sign!
        J[3, 4] = J[4, 3] = 0.65
        J[0, 6] = J[6, 0] = 0.5
        J[1, 8] = J[8, 1] = 0.45
        J[2, 5] = J[5, 2] = -0.4
        J[4, 7] = J[7, 4] = 0.4
        rep_w = np.array([0.0, 0.0, -0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Approximate L2 monomer activator weights
    act_w = np.array([0.1, 0.1, -0.2, 0.4, 0.4, 0.4, 0.4, 0.3, 0.3], dtype=np.float32)
    if misspec == "severe":
        act_w += rng.normal(0.0, 0.2, size=K_known).astype(np.float32)

    return {
        "pwms": approx_pwms,
        "pioneer_w": pioneer_w,
        "J": J,
        "act_w": act_w,
        "rep_w": rep_w,
    }


class PureE2ECNN(nn.Module):
    """Strong matched-capacity 3-layer RC-equivariant ConvNet + MLP (zero analytical scaffold)."""

    def __init__(self, width: int = 10, n_filters: int = 24, hidden: int = 48):
        super().__init__()
        self.W = width
        self.conv1 = nn.Conv1d(4, n_filters, kernel_size=width, padding=width // 2)
        self.conv2 = nn.Conv1d(n_filters, hidden, kernel_size=11, padding=5)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.fc1 = nn.Linear(hidden * 2, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def _forward_single(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[-1]
        h1 = F.softplus(self.conv1(x)[:, :, :L])
        h2 = F.silu(self.bn2(self.conv2(h1)))
        hL = h2[:, :, : L // 2].mean(dim=-1)
        hR = h2[:, :, L // 2 :].mean(dim=-1)
        h = F.silu(self.fc1(torch.cat([hL, hR], dim=-1)))
        return self.fc2(h).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rc = x.flip(dims=[1, 2])
        return 0.5 * (self._forward_single(x) + self._forward_single(x_rc))


class MultiLayerApproxScaffoldNet(nn.Module):
    """
    Unified 3-layer architecture supporting all controlled modes:
      - 'frozen_approx'   : Fixed approximate analytical L1+L2+L3 + affine calibration (2 params)
      - 'hard_cal'        : Calibrates only scalar temperatures/weights inside fixed approx L1+L2+L3
      - 'L1_only_e2e_L23' : Relaxable approx L1 (9 known + 7 de novo) + unconstrained neural L2 & L3
      - 'scaffold_relax'  : Relaxable approx L1 + approx L2 graph + approx L3 readout + zero-init deformable residuals
      - 'scaffold_homotopy': Path-scaffolding homotopy: explicit approx shortcut gamma(t): 1->0 while learned graph absorbs it
      - 'wrong_graph_null': Identical to 'scaffold_relax', except L2/L3 approx graph is randomly permuted!
    """

    def __init__(
        self,
        priors: Dict[str, np.ndarray],
        mode: str = "scaffold_relax",
        n_denovo: int = 7,
        hidden: int = 32,
        null_seed: int = 777,
    ):
        super().__init__()
        self.mode = mode
        pwms = priors["pwms"]  # (K_known, 4, W)
        self.K_known, _, self.W = pwms.shape
        self.n_denovo = n_denovo if mode not in ("frozen_approx", "hard_cal") else 0
        self.M_tot = self.K_known + self.n_denovo

        # --- Layer 1: Known approx PWMs + zero-fog de novo slots ---
        self.known_pwms = nn.Parameter(torch.from_numpy(pwms.copy()))
        self.known_mu = nn.Parameter(torch.full((self.K_known,), 4.9))
        self.l1_beta = nn.Parameter(torch.tensor(1.4))  # Deliberately approximate temp (true=2.0)
        self.l1_steric_scale = nn.Parameter(torch.tensor(1.0))

        if self.n_denovo > 0:
            self.denovo_pwms = nn.Parameter(torch.randn(self.n_denovo, 4, self.W) * 0.35)
            # Zero-fog initialization (learned from PR #6 Steric-Fog discovery!)
            self.denovo_mu = nn.Parameter(torch.full((self.n_denovo,), 4.8))
            self.denovo_gate = nn.Parameter(torch.full((self.n_denovo,), -3.0))  # sigmoid ~0.047 at start

        # --- Layer 2: Approximate Analytical Graph + Deformable Residual ---
        pioneer_w = priors["pioneer_w"].copy()
        J_approx = priors["J"].copy()
        act_w = priors["act_w"].copy()
        rep_w = priors["rep_w"].copy()

        if mode == "wrong_graph_null":
            # Randomly permute the TF indices of the L2/L3 graph (same spectral norm, wrong topology!)
            rng = np.random.default_rng(null_seed)
            perm = rng.permutation(self.K_known)
            pioneer_w = pioneer_w[perm]
            J_approx = J_approx[np.ix_(perm, perm)]
            act_w = act_w[perm]
            rep_w = rep_w[perm]

        self.register_buffer("pioneer_w_init", torch.from_numpy(pioneer_w))
        self.register_buffer("J_init", torch.from_numpy(J_approx))
        self.register_buffer("act_w_init", torch.from_numpy(act_w))
        self.register_buffer("rep_w_init", torch.from_numpy(rep_w))

        # Scalar calibration knobs for approximate L2/L3 (used in hard_cal & scaffold)
        self.l2_pioneer_scale = nn.Parameter(torch.tensor(1.0))
        self.l2_pioneer_k = nn.Parameter(torch.tensor(1.0))
        self.l2_pair_scale = nn.Parameter(torch.tensor(1.0))
        self.l2_act_scale = nn.Parameter(torch.tensor(1.0))
        self.l2_rep_scale = nn.Parameter(torch.tensor(0.5))
        self.l3_scale = nn.Parameter(torch.tensor(3.5))
        self.l3_bias = nn.Parameter(torch.tensor(0.0))
        self.l3_km = nn.Parameter(torch.tensor(1.5))  # Deliberately wrong K_m

        if mode in ("scaffold_relax", "scaffold_homotopy", "wrong_graph_null"):
            # Deformable graph deltas (initialized to EXACT ZERO so step 0 == approx analytical graph!)
            self.delta_pioneer_w = nn.Parameter(torch.zeros(self.M_tot))
            self.delta_J = nn.Parameter(torch.zeros(self.M_tot, self.M_tot))
            self.delta_act_w = nn.Parameter(torch.zeros(self.M_tot))
            self.delta_rep_w = nn.Parameter(torch.zeros(self.M_tot))
            self.l2_hill_logit = nn.Parameter(torch.tensor(0.0))  # lets linear approx deform toward Hill!
            self.l3_lr_synergy = nn.Parameter(torch.tensor(0.0))  # zero-init missing L*R synergy!
            self.l3_w_L = nn.Parameter(torch.tensor(1.0))
            self.l3_w_R = nn.Parameter(torch.tensor(1.0))

            # Bypassable L2+L3 neural residual branch (takes L1 occupancies -> deforms past any approx bias)
            # Local spatial Conv for L2 proximity/exceptions + MLP for L3 integration
            self.res_conv2 = nn.Conv1d(self.M_tot, hidden, kernel_size=15, padding=7)
            self.res_fc1 = nn.Linear(hidden * 2 + self.M_tot * 2, hidden)
            self.res_fc2 = nn.Linear(hidden, 1)
            # Zero-init final residual projection so step 0 has ZERO collateral damage!
            nn.init.zeros_(self.res_fc2.weight)
            nn.init.zeros_(self.res_fc2.bias)

        elif mode == "L1_only_e2e_L23":
            # Unconstrained random neural L2 & L3 on top of approx L1
            self.e2e_conv2 = nn.Conv1d(self.M_tot, hidden, kernel_size=15, padding=7)
            self.e2e_fc1 = nn.Linear(hidden * 2 + self.M_tot * 2, hidden)
            self.e2e_fc2 = nn.Linear(hidden, 1)

        if mode == "scaffold_homotopy":
            # Additional unconstrained L2/L3 student trunk that receives the handoff as gamma: 1 -> 0
            self.stu_conv2 = nn.Conv1d(self.M_tot, hidden, kernel_size=15, padding=7)
            self.stu_fc1 = nn.Linear(hidden * 2 + self.M_tot * 2, hidden)
            self.stu_fc2 = nn.Linear(hidden, 1)

        self.gamma_homotopy = 1.0  # Controlled externally during training for scaffold_homotopy
        self.relax_phase = True    # Phase 1 vs Phase 2 toggle

    def set_phase(self, relax: bool, gamma: float = 1.0) -> None:
        self.relax_phase = relax
        self.gamma_homotopy = gamma
        if self.mode == "frozen_approx":
            for p in self.parameters():
                p.requires_grad = False
            self.l3_scale.requires_grad = True
            self.l3_bias.requires_grad = True
            return
        if self.mode == "hard_cal":
            for p in self.parameters():
                p.requires_grad = False
            for p in (
                self.known_mu,
                self.l1_beta,
                self.l1_steric_scale,
                self.l2_pioneer_scale,
                self.l2_pioneer_k,
                self.l2_pair_scale,
                self.l2_act_scale,
                self.l2_rep_scale,
                self.l3_scale,
                self.l3_bias,
                self.l3_km,
            ):
                p.requires_grad = True
            return
        if self.mode in ("scaffold_relax", "wrong_graph_null"):
            if not relax:
                # Phase 1: Anchor representations in the approximate analytical basin first
                # Freeze approximate PWMs & big residual trunk; calibrate scales + gentle graph delta
                for p in self.parameters():
                    p.requires_grad = True
                self.known_pwms.requires_grad = False
            else:
                # Phase 2: Full relaxation — every parameter (PWMs, L2 graph, L3 saturation, residuals) free!
                for p in self.parameters():
                    p.requires_grad = True

    def _compute_l1(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[-1]
        # Center PWMs per column
        kp = self.known_pwms - self.known_pwms.mean(dim=1, keepdim=True)
        kp_rc = kp.flip(dims=[1, 2])
        s_f = F.conv1d(x, kp, padding=self.W // 2)[:, :, :L]
        s_r = F.conv1d(x, kp_rc, padding=self.W // 2)[:, :, :L]
        s_k = torch.maximum(s_f, s_r)  # (B, K, L)
        beta = F.softplus(self.l1_beta) + 0.2
        w_k = torch.exp(torch.clamp(beta * (s_k - self.known_mu.view(1, -1, 1)), -12.0, 9.0))

        if self.n_denovo > 0:
            dp = self.denovo_pwms - self.denovo_pwms.mean(dim=1, keepdim=True)
            dp_rc = dp.flip(dims=[1, 2])
            df = F.conv1d(x, dp, padding=self.W // 2)[:, :, :L]
            dr = F.conv1d(x, dp_rc, padding=self.W // 2)[:, :, :L]
            s_d = torch.maximum(df, dr)
            gate = torch.sigmoid(self.denovo_gate).view(1, -1, 1)
            w_d = gate * torch.exp(torch.clamp(beta * (s_d - self.denovo_mu.view(1, -1, 1)), -12.0, 9.0))
            w_all = torch.cat([w_k, w_d], dim=1)
        else:
            w_all = w_k

        # Approximate 1-step steric competition (intentionally approximate vs exact multi-body)
        steric = F.softplus(self.l1_steric_scale)
        pool = F.avg_pool1d(w_all.sum(dim=1, keepdim=True), kernel_size=9, stride=1, padding=4) * 9.0
        occ = w_all / (1.0 + steric * pool)
        return occ  # (B, M_tot, L)

    def _approx_l2_l3(self, occ: torch.Tensor) -> torch.Tensor:
        L = occ.shape[-1]
        occ_L = occ[:, :, : L // 2].sum(dim=-1)  # (B, M_tot)
        occ_R = occ[:, :, L // 2 :].sum(dim=-1)  # (B, M_tot)

        # Pad approx L2 buffers to M_tot
        pad_n = self.M_tot - self.K_known
        pw = F.pad(self.pioneer_w_init, (0, pad_n))
        aw = F.pad(self.act_w_init, (0, pad_n))
        rw = F.pad(self.rep_w_init, (0, pad_n))
        J = F.pad(self.J_init, (0, pad_n, 0, pad_n))

        if self.mode in ("scaffold_relax", "scaffold_homotopy", "wrong_graph_null"):
            pw = pw + self.delta_pioneer_w
            aw = aw + self.delta_act_w
            rw = rw + self.delta_rep_w
            J_sym = 0.5 * (self.delta_J + self.delta_J.t())
            J = J + J_sym
            # Deformable pioneer gating: starts linear-ish, can deform toward steep Hill!
            hill_p = 1.0 + 1.5 * torch.sigmoid(self.l2_hill_logit)
        else:
            hill_p = 1.0  # Strictly linear/Michaelis-Menten approx (wrong vs true Hill n=2!)

        # Approximate L2 pioneer chromatin gate
        pio_L = F.softplus(torch.matmul(occ_L, pw))
        pio_R = F.softplus(torch.matmul(occ_R, pw))
        k_p = F.softplus(self.l2_pioneer_k) + 0.1
        g_L = 0.25 + 0.75 * (pio_L ** hill_p) / (k_p ** hill_p + pio_L ** hill_p + 1e-6)
        g_R = 0.25 + 0.75 * (pio_R ** hill_p) / (k_p ** hill_p + pio_R ** hill_p + 1e-6)

        # Approximate L2 bilinear proximity pair interaction (coarse approx to true geometric-mean AND!)
        occ_win = F.avg_pool1d(occ, kernel_size=19, stride=1, padding=9) * 19.0
        # Compute local cross-correlation C_ij = sum_pos occ_i(pos) * occ_win_j(pos) per half
        C_L = torch.einsum("bil,bjl->bij", occ[:, :, : L // 2], occ_win[:, :, : L // 2])
        C_R = torch.einsum("bil,bjl->bij", occ[:, :, L // 2 :], occ_win[:, :, L // 2 :])
        # Zero diagonal (no self-pairs)
        eye_mask = 1.0 - torch.eye(self.M_tot, device=occ.device).unsqueeze(0)
        pair_L = (C_L * eye_mask * J.unsqueeze(0)).sum(dim=(1, 2)) * 0.5
        pair_R = (C_R * eye_mask * J.unsqueeze(0)).sum(dim=(1, 2)) * 0.5

        # Approximate L2 monomer activator weights (strictly positive on activators)
        mono_L = F.softplus(torch.matmul(occ_L, aw))
        mono_R = F.softplus(torch.matmul(occ_R, aw))
        act_L = (F.softplus(self.l2_pioneer_scale) * g_L) * (F.softplus(self.l2_act_scale) * mono_L + F.softplus(self.l2_pair_scale) * pair_L)
        act_R = (F.softplus(self.l2_pioneer_scale) * g_R) * (F.softplus(self.l2_act_scale) * mono_R + F.softplus(self.l2_pair_scale) * pair_R)
        rep = torch.matmul(occ_L + occ_R, rw)

        # Approximate L3 global pooling & saturation
        if self.mode in ("scaffold_relax", "scaffold_homotopy", "wrong_graph_null"):
            drive = self.l3_w_L * act_L + self.l3_w_R * act_R + self.l3_lr_synergy * (act_L * act_R)
        else:
            drive = act_L + act_R  # Misses L*R synergy!

        km = F.softplus(self.l3_km) + 0.5
        drive_pos = F.softplus(drive)
        y_approx = self.l3_scale * (drive_pos / (km + drive_pos)) - self.l2_rep_scale * rep + self.l3_bias
        return y_approx

    def _neural_l2_l3(self, occ: torch.Tensor, conv: nn.Conv1d, fc1: nn.Linear, fc2: nn.Linear) -> torch.Tensor:
        L = occ.shape[-1]
        h = F.silu(conv(occ))
        hL = h[:, :, : L // 2].mean(dim=-1)
        hR = h[:, :, L // 2 :].mean(dim=-1)
        occ_L = occ[:, :, : L // 2].sum(dim=-1)
        occ_R = occ[:, :, L // 2 :].sum(dim=-1)
        z = F.silu(fc1(torch.cat([hL, hR, occ_L, occ_R], dim=-1)))
        return fc2(z).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        occ = self._compute_l1(x)
        if self.mode in ("frozen_approx", "hard_cal"):
            return self._approx_l2_l3(occ)
        if self.mode == "L1_only_e2e_L23":
            return self._neural_l2_l3(occ, self.e2e_conv2, self.e2e_fc1, self.e2e_fc2)
        if self.mode in ("scaffold_relax", "wrong_graph_null"):
            y_sc = self._approx_l2_l3(occ)
            y_res = self._neural_l2_l3(occ, self.res_conv2, self.res_fc1, self.res_fc2)
            return y_sc + y_res
        if self.mode == "scaffold_homotopy":
            y_sc = self._approx_l2_l3(occ)
            y_res = self._neural_l2_l3(occ, self.res_conv2, self.res_fc1, self.res_fc2)
            y_teach = y_sc + y_res
            y_stu = self._neural_l2_l3(occ, self.stu_conv2, self.stu_fc1, self.stu_fc2)
            self._last_y_teach = y_teach
            self._last_y_stu = y_stu
            g = self.gamma_homotopy
            # During early training g ~ 1 guides L1 & student via approx L2/L3; as g -> 0, learned graph takes over
            return g * y_teach + (1.0 - g) * y_stu
        raise ValueError(self.mode)


def train_and_eval(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor,
    y_te_clean: np.ndarray,
    snv_pack: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 8e-3,
    seed: int = 0,
    is_homotopy: bool = False,
) -> Dict[str, float]:
    set_seed(seed)
    t0 = time.time()
    n_tr = len(x_tr)
    phase1_ep = int(epochs * 0.25)

    if isinstance(model, MultiLayerApproxScaffoldNet):
        model.set_phase(relax=False, gamma=1.0)
        # Closed-form affine calibration on training set for frozen_approx (so scale/offset isn't an optimizer artifact!)
        if model.mode == "frozen_approx":
            with torch.no_grad():
                raw = model(x_tr).numpy()
                yt = y_tr.numpy()
                cov = np.cov(raw, yt)[0, 1]
                var = np.var(raw) + 1e-8
                slope = float(cov / var)
                intercept = float(yt.mean() - slope * raw.mean())
                model.l3_scale.data.mul_(slope)
                model.l2_rep_scale.data.mul_(slope)
                model.l3_bias.data.copy_(torch.tensor(model.l3_bias.item() * slope + intercept))
            epochs = 1
        else:
            with torch.no_grad():
                model.l3_bias.data.fill_(float(y_tr.mean().item()))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_va = float("inf")
    best_state = None
    aux_distill = is_homotopy

    for ep in range(epochs):
        if isinstance(model, MultiLayerApproxScaffoldNet):
            if ep == phase1_ep:
                model.set_phase(relax=True, gamma=1.0)
            if is_homotopy:
                # Smoothly anneal explicit scaffold weight gamma: 1.0 -> 0.0 over epochs [phase1..80%], sober after
                frac = max(0.0, min(1.0, (ep - phase1_ep) / max(1, int(epochs * 0.55))))
                gamma = 0.5 * (1.0 + math.cos(math.pi * frac))
                model.gamma_homotopy = gamma

        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]
            opt.zero_grad()
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            # Gentle L1 sparsity on delta_J so spurious edges can be deleted cleanly
            if isinstance(model, MultiLayerApproxScaffoldNet) and hasattr(model, "delta_J"):
                loss = loss + 3e-4 * model.delta_J.abs().mean()
            # For homotopy, reuse cached student/teacher from forward() to avoid 2x forward cost
            if aux_distill and ep < int(epochs * 0.6):
                loss = loss + 0.15 * F.mse_loss(model._last_y_stu, model._last_y_teach.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(F.mse_loss(model(x_va), y_va).item())
        # For homotopy, select best checkpoint only after handoff completes (gamma == 0)
        can_select = (not is_homotopy) or (ep >= int(epochs * 0.80))
        if can_select and va_loss < best_va:
            best_va = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    if is_homotopy:
        model.gamma_homotopy = 0.0

    model.eval()
    with torch.no_grad():
        y_pred = model(x_te).numpy()
        x_ref, x_alt, dy_true, neut_mask = snv_pack
        dy_pred = (model(torch.from_numpy(x_alt)) - model(torch.from_numpy(x_ref))).numpy()

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "test_r2": r2_score(y_te_clean, y_pred),
        "test_mse": float(np.mean((y_te_clean - y_pred) ** 2)),
        "test_r": pearson_r(y_te_clean, y_pred),
        "snv_r": pearson_r(dy_true, dy_pred),
        "neut_rms": float(np.sqrt(np.mean(dy_pred[neut_mask] ** 2))) if neut_mask.any() else 0.0,
        "params": n_params,
        "train_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--misspec", type=str, nargs="+", default=["moderate", "severe"])
    ap.add_argument("--out", type=str, default="track1_results.json")
    args = ap.parse_args()

    torch.set_num_threads(2)
    pwms, names = load_12_tier1_pwms(width=10)
    print(f"Loaded 12 Tier-1 human PDB TFs: {names}")
    sys_true = True3LayerSystem(pwms, seq_len=60)

    all_results = {"tf_names": names, "config": vars(args), "regimes": {}}

    for misspec in args.misspec:
        print(f"\n==================== MISSPECIFICATION: {misspec.upper()} ====================")
        regime_res: Dict[str, List[Dict[str, float]]] = {}

        for seed in args.seeds:
            x_tr_np, y_tr_np, _ = sys_true.generate_dataset(args.n_train, seed=100 + seed, noise_std=0.10)
            x_va_np, y_va_np, _ = sys_true.generate_dataset(400, seed=200 + seed, noise_std=0.10)
            x_te_np, _, y_te_clean = sys_true.generate_dataset(800, seed=300 + seed, noise_std=0.0)
            snv_pack = build_snv_probes(sys_true, x_te_np, n_base=80, seed=400 + seed)
            priors = build_approx_priors(pwms, misspec=misspec, seed=seed)

            x_tr, y_tr = torch.from_numpy(x_tr_np), torch.from_numpy(y_tr_np)
            x_va, y_va = torch.from_numpy(x_va_np), torch.from_numpy(y_va_np)
            x_te = torch.from_numpy(x_te_np)

            arms = [
                ("pure_e2e_cnn", lambda: PureE2ECNN(width=10, n_filters=24, hidden=48), False),
                ("frozen_approx_L123", lambda: MultiLayerApproxScaffoldNet(priors, "frozen_approx"), False),
                ("hard_approx_L123_cal", lambda: MultiLayerApproxScaffoldNet(priors, "hard_cal"), False),
                ("L1_only_plus_e2e_L23", lambda: MultiLayerApproxScaffoldNet(priors, "L1_only_e2e_L23"), False),
                ("wrong_graph_null_L123", lambda: MultiLayerApproxScaffoldNet(priors, "wrong_graph_null", null_seed=700 + seed), False),
                ("scaffold_L123_relax", lambda: MultiLayerApproxScaffoldNet(priors, "scaffold_relax"), False),
                ("scaffold_L123_homotopy", lambda: MultiLayerApproxScaffoldNet(priors, "scaffold_homotopy"), True),
            ]

            for arm_name, ctor, is_hom in arms:
                set_seed(seed)
                model = ctor()
                m = train_and_eval(
                    model, x_tr, y_tr, x_va, y_va, x_te, y_te_clean, snv_pack,
                    epochs=args.epochs, batch_size=128, lr=8e-3, seed=seed, is_homotopy=is_hom
                )
                regime_res.setdefault(arm_name, []).append(m)
                print(
                    f"  [{misspec} s={seed}] {arm_name:24s}: R2={m['test_r2']:+.4f} SNV={m['snv_r']:+.4f} Neut={m['neut_rms']:.4f} ({m['train_s']:.1f}s)",
                    flush=True,
                )

        # Print summary table
        summary = {}
        print(f"{'Arm':26s} | {'Test R2 (mean±sd)':18s} | {'Test MSE':8s} | {'SNV r':7s} | {'NeutRMS':7s} | {'Params':6s}")
        print("-" * 88)
        for arm_name, mlist in regime_res.items():
            r2s = [m["test_r2"] for m in mlist]
            mses = [m["test_mse"] for m in mlist]
            snvs = [m["snv_r"] for m in mlist]
            neuts = [m["neut_rms"] for m in mlist]
            summary[arm_name] = {
                "test_r2_mean": float(np.mean(r2s)),
                "test_r2_std": float(np.std(r2s)),
                "test_mse_mean": float(np.mean(mses)),
                "snv_r_mean": float(np.mean(snvs)),
                "neut_rms_mean": float(np.mean(neuts)),
                "params": mlist[0]["params"],
                "seeds": mlist,
            }
            print(
                f"{arm_name:26s} | {np.mean(r2s):+7.4f} ± {np.std(r2s):6.4f}   | "
                f"{np.mean(mses):8.4f} | {np.mean(snvs):+7.4f} | {np.mean(neuts):7.4f} | {mlist[0]['params']:6d}"
            )
        all_results["regimes"][misspec] = summary

    out_path = Path(args.out)
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved Track 1 results to {out_path.resolve()}")


if __name__ == "__main__":
    main()
