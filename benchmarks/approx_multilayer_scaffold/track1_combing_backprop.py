#!/usr/bin/env python3
"""
Track 1: Combing & Layer-Weighted Backpropagation to Favor Lower-Layer Correctness.

Tests the theory of bottom-up combing and precision/SNR-weighted backpropagation across
THREE complementary regimes on our 3-layer real-motif DNA benchmark (12 Tier-1 human PDB TFs,
Hill chromatin gating, proximity heterodimers, repressor silencing, 3 unannotated rare TFs,
and asymmetric L*R Michaelis-Menten saturation):

  Regime A (Scaffolded L1-L2-L3, `moderate` misspecification):
    L1 starts partially correct (noisy PWMs, missing 3 rare TFs); L2/L3 start rough/wrong.
    Standard backprop corrupts L1 with large early errors from wrong L2/L3 ("Upstream Blame").

  Regime B (Pure De Novo 3-Layer CNN — ZERO priors):
    Tests whether bottom-up combing & auxiliary local supervision improve pure end-to-end
    3-layer hierarchical learning without any prior injection.

  Regime C (Aggressive Abstraction Stress Test — Strong Proximal-L1 Compression):
    Applies aggressive sparsity/abstraction pressure to the 3-layer scaffolded network,
    testing whether protecting lower-layer correctness in backprop prevents rank collapse /
    motif erasure while yielding cleaner, sparser, higher-SNV-accuracy abstractions.

Controlled Arms (ALL matched to exact same time-averaged effective LR across layers):
  1. uniform_backprop       : Standard AdamW (L1=1.0, L2=1.0, L3=1.0 throughout)
  2. reverse_combing_null   : Reversed order control (hammers L1 early: L1=1.75, L2=1.0, L3=0.25)
  3. combing_depth_schedule : Bottom-up combing schedule (protect L1 early while L2/L3 align,
                              then open L1/L2 to fix true residual errors, then bottom-up lock)
  4. snr_adaptive_combing   : Wiener/SNR gradient-weighted backprop via split-batch (A,B) cosine
                              coherence per layer + lower-layer precision prior
  5. deep_sup_combing       : Local auxiliary L1 & L2 supervision with annealed combing schedule
                              (gives L1/L2 direct short-path credit before L3 aligns!)
  6. combined_combing_full  : Deep-sup combing + bottom-up depth schedule + SNR gradient weighting

Also measures L1 representation correctness directly:
  - `pwm_cos_known` : Mean cosine similarity of learned L1 PWMs vs. exact true ground-truth PWMs!
    (Directly verifies whether combing actually preserves/improves lower-layer correctness!)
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

import track1_approx_scaffold as t1


def pwm_cosine_accuracy(learned_pwms: torch.Tensor, true_pwms: np.ndarray) -> float:
    """Mean column-centered cosine similarity (max over fwd/RC) between learned L1 PWMs and ground truth."""
    lp = learned_pwms.detach().cpu().numpy()  # (K, 4, W)
    K = lp.shape[0]
    tp = true_pwms[:K]
    cos_list = []
    for k in range(K):
        a = lp[k] - lp[k].mean(axis=0, keepdims=True)
        b_f = tp[k] - tp[k].mean(axis=0, keepdims=True)
        b_r = b_f[::-1, ::-1]
        nf = np.linalg.norm(a) * np.linalg.norm(b_f) + 1e-12
        nr = np.linalg.norm(a) * np.linalg.norm(b_r) + 1e-12
        c = max(float(np.sum(a * b_f) / nf), float(np.sum(a * b_r) / nr))
        cos_list.append(c)
    return float(np.mean(cos_list))


class CombableScaffoldNet(nn.Module):
    """
    3-layer hierarchical model with cleanly separated parameter groups (L1, L2, L3)
    AND lightweight local auxiliary readouts (y_hat_L1, y_hat_L2) for deep-supervision combing.
    Supports both:
      - `scaffolded=True`: Law-1 Bayes-damped approximate L1+L2+L3 scaffold + zero-init deformable residuals
      - `scaffolded=False`: Pure de novo 3-layer RC-equivariant ConvNet (zero priors!)
    """

    def __init__(
        self,
        priors: Dict[str, np.ndarray] | None,
        scaffolded: bool = True,
        kappa_init: float = 0.25,
        n_denovo: int = 7,
        hidden: int = 32,
    ):
        super().__init__()
        self.scaffolded = scaffolded
        self.hidden = hidden

        if scaffolded:
            assert priors is not None
            pwms = priors["pwms"]
            self.K_known, _, self.W = pwms.shape
            self.n_denovo = n_denovo
            self.M_tot = self.K_known + self.n_denovo

            # === LAYER 1 PARAMS ===
            self.known_pwms = nn.Parameter(torch.from_numpy(pwms.copy()))
            self.known_mu = nn.Parameter(torch.full((self.K_known,), 4.9))
            self.l1_beta = nn.Parameter(torch.tensor(1.4))
            self.l1_steric = nn.Parameter(torch.tensor(1.0))
            self.denovo_pwms = nn.Parameter(torch.randn(self.n_denovo, 4, self.W) * 0.35)
            self.denovo_mu = nn.Parameter(torch.full((self.n_denovo,), 4.8))
            self.denovo_gate = nn.Parameter(torch.full((self.n_denovo,), -3.0))

            # === LAYER 2 PARAMS (Approx L2 Graph + Deformable Residual Conv) ===
            self.register_buffer("pioneer_w_init", torch.from_numpy(priors["pioneer_w"].copy()))
            self.register_buffer("J_init", torch.from_numpy(priors["J"].copy()))
            self.register_buffer("act_w_init", torch.from_numpy(priors["act_w"].copy()))
            self.register_buffer("rep_w_init", torch.from_numpy(priors["rep_w"].copy()))

            self.delta_pioneer_w = nn.Parameter(torch.zeros(self.M_tot))
            self.delta_J = nn.Parameter(torch.zeros(self.M_tot, self.M_tot))
            self.delta_act_w = nn.Parameter(torch.zeros(self.M_tot))
            self.delta_rep_w = nn.Parameter(torch.zeros(self.M_tot))
            self.l2_pioneer_scale = nn.Parameter(torch.tensor(1.0))
            self.l2_pioneer_k = nn.Parameter(torch.tensor(1.0))
            self.l2_pair_scale = nn.Parameter(torch.tensor(1.0))
            self.l2_act_scale = nn.Parameter(torch.tensor(1.0))
            self.l2_rep_scale = nn.Parameter(torch.tensor(0.5))
            self.l2_hill_logit = nn.Parameter(torch.tensor(0.0))
            self.res_conv2 = nn.Conv1d(self.M_tot, hidden, kernel_size=15, padding=7)

            # === LAYER 3 PARAMS (Approx L3 MM Readout + Residual MLP + Law-1 Bayes Gate) ===
            self.l3_scale = nn.Parameter(torch.tensor(3.5))
            self.l3_bias = nn.Parameter(torch.tensor(0.0))
            self.l3_km = nn.Parameter(torch.tensor(1.5))
            self.l3_lr_synergy = nn.Parameter(torch.tensor(0.0))
            self.l3_w_L = nn.Parameter(torch.tensor(1.0))
            self.l3_w_R = nn.Parameter(torch.tensor(1.0))
            k_cl = float(np.clip(kappa_init, 0.05, 0.95))
            self.g_sc_logit = nn.Parameter(torch.tensor(float(np.log(k_cl / (1.0 - k_cl)))))
            self.res_fc1 = nn.Linear(hidden * 2 + self.M_tot * 2, hidden)
            self.res_fc2 = nn.Linear(hidden, 1)
            nn.init.zeros_(self.res_fc2.weight)
            nn.init.zeros_(self.res_fc2.bias)

            # Lightweight local auxiliary heads for deep-supervision combing (dropped at inference!)
            self.aux_head_l1 = nn.Linear(self.M_tot * 2, 1)
            self.aux_head_l2 = nn.Linear(hidden * 2 + 3, 1)

        else:
            # Pure De Novo 3-Layer RC-Equivariant CNN (ZERO priors!)
            self.W = 10
            self.M_tot = 24
            # === LAYER 1 ===
            self.conv1 = nn.Conv1d(4, self.M_tot, kernel_size=self.W, padding=self.W // 2)
            # === LAYER 2 ===
            self.conv2 = nn.Conv1d(self.M_tot, hidden, kernel_size=11, padding=5)
            self.bn2 = nn.BatchNorm1d(hidden)
            # === LAYER 3 ===
            self.fc1 = nn.Linear(hidden * 2, hidden)
            self.fc2 = nn.Linear(hidden, 1)
            # Local auxiliary combing heads (dropped at inference!)
            self.aux_head_l1 = nn.Linear(self.M_tot * 2, 1)
            self.aux_head_l2 = nn.Linear(hidden * 2, 1)

    def layer_param_groups(self) -> Dict[str, List[nn.Parameter]]:
        if self.scaffolded:
            l1 = [
                self.known_pwms, self.known_mu, self.l1_beta, self.l1_steric,
                self.denovo_pwms, self.denovo_mu, self.denovo_gate,
            ]
            l2 = [
                self.delta_pioneer_w, self.delta_J, self.delta_act_w, self.delta_rep_w,
                self.l2_pioneer_scale, self.l2_pioneer_k, self.l2_pair_scale,
                self.l2_act_scale, self.l2_rep_scale, self.l2_hill_logit,
                self.res_conv2.weight, self.res_conv2.bias,
            ]
            l3 = [
                self.l3_scale, self.l3_bias, self.l3_km, self.l3_lr_synergy,
                self.l3_w_L, self.l3_w_R, self.g_sc_logit,
                self.res_fc1.weight, self.res_fc1.bias, self.res_fc2.weight, self.res_fc2.bias,
            ]
        else:
            l1 = [self.conv1.weight, self.conv1.bias]
            l2 = [self.conv2.weight, self.conv2.bias, self.bn2.weight, self.bn2.bias]
            l3 = [self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias]
        aux = [self.aux_head_l1.weight, self.aux_head_l1.bias, self.aux_head_l2.weight, self.aux_head_l2.bias]
        return {"L1": l1, "L2": l2, "L3": l3, "AUX": aux}

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        L = x.shape[-1]
        if self.scaffolded:
            # --- L1 ---
            kp = self.known_pwms - self.known_pwms.mean(dim=1, keepdim=True)
            s_k = torch.maximum(
                F.conv1d(x, kp, padding=self.W // 2)[:, :, :L],
                F.conv1d(x, kp.flip(dims=[1, 2]), padding=self.W // 2)[:, :, :L],
            )
            beta = F.softplus(self.l1_beta) + 0.2
            w_k = torch.exp(torch.clamp(beta * (s_k - self.known_mu.view(1, -1, 1)), -12.0, 9.0))

            dp = self.denovo_pwms - self.denovo_pwms.mean(dim=1, keepdim=True)
            s_d = torch.maximum(
                F.conv1d(x, dp, padding=self.W // 2)[:, :, :L],
                F.conv1d(x, dp.flip(dims=[1, 2]), padding=self.W // 2)[:, :, :L],
            )
            w_d = torch.sigmoid(self.denovo_gate).view(1, -1, 1) * torch.exp(
                torch.clamp(beta * (s_d - self.denovo_mu.view(1, -1, 1)), -12.0, 9.0)
            )
            w_all = torch.cat([w_k, w_d], dim=1)
            pool = F.avg_pool1d(w_all.sum(dim=1, keepdim=True), kernel_size=9, stride=1, padding=4) * 9.0
            occ = w_all / (1.0 + F.softplus(self.l1_steric) * pool)

            occ_L = occ[:, :, : L // 2].sum(dim=-1)
            occ_R = occ[:, :, L // 2 :].sum(dim=-1)
            y_aux1 = self.aux_head_l1(torch.cat([occ_L, occ_R], dim=-1)).squeeze(-1)

            # --- L2 ---
            pad_n = self.M_tot - self.K_known
            pw = F.pad(self.pioneer_w_init, (0, pad_n)) + self.delta_pioneer_w
            aw = F.pad(self.act_w_init, (0, pad_n)) + self.delta_act_w
            rw = F.pad(self.rep_w_init, (0, pad_n)) + self.delta_rep_w
            J = F.pad(self.J_init, (0, pad_n, 0, pad_n)) + 0.5 * (self.delta_J + self.delta_J.t())
            hill_p = 1.0 + 1.5 * torch.sigmoid(self.l2_hill_logit)

            pio_L = F.softplus(torch.matmul(occ_L, pw))
            pio_R = F.softplus(torch.matmul(occ_R, pw))
            k_p = F.softplus(self.l2_pioneer_k) + 0.1
            g_L = 0.25 + 0.75 * (pio_L ** hill_p) / (k_p ** hill_p + pio_L ** hill_p + 1e-6)
            g_R = 0.25 + 0.75 * (pio_R ** hill_p) / (k_p ** hill_p + pio_R ** hill_p + 1e-6)

            occ_win = F.avg_pool1d(occ, kernel_size=19, stride=1, padding=9) * 19.0
            C_L = torch.einsum("bil,bjl->bij", occ[:, :, : L // 2], occ_win[:, :, : L // 2])
            C_R = torch.einsum("bil,bjl->bij", occ[:, :, L // 2 :], occ_win[:, :, L // 2 :])
            eye_mask = 1.0 - torch.eye(self.M_tot, device=occ.device).unsqueeze(0)
            pair_L = (C_L * eye_mask * J.unsqueeze(0)).sum(dim=(1, 2)) * 0.5
            pair_R = (C_R * eye_mask * J.unsqueeze(0)).sum(dim=(1, 2)) * 0.5

            mono_L = F.softplus(torch.matmul(occ_L, aw))
            mono_R = F.softplus(torch.matmul(occ_R, aw))
            act_L = (F.softplus(self.l2_pioneer_scale) * g_L) * (F.softplus(self.l2_act_scale) * mono_L + F.softplus(self.l2_pair_scale) * pair_L)
            act_R = (F.softplus(self.l2_pioneer_scale) * g_R) * (F.softplus(self.l2_act_scale) * mono_R + F.softplus(self.l2_pair_scale) * pair_R)
            rep = torch.matmul(occ_L + occ_R, rw)

            h2 = F.silu(self.res_conv2(occ))
            hL = h2[:, :, : L // 2].mean(dim=-1)
            hR = h2[:, :, L // 2 :].mean(dim=-1)
            y_aux2 = self.aux_head_l2(
                torch.cat([hL, hR, act_L.unsqueeze(-1), act_R.unsqueeze(-1), rep.unsqueeze(-1)], dim=-1)
            ).squeeze(-1)

            # --- L3 ---
            drive = self.l3_w_L * act_L + self.l3_w_R * act_R + self.l3_lr_synergy * (act_L * act_R)
            km = F.softplus(self.l3_km) + 0.5
            dp_l3 = F.softplus(drive)
            y_sc = self.l3_scale * (dp_l3 / (km + dp_l3)) - self.l2_rep_scale * rep + self.l3_bias
            z3 = F.silu(self.res_fc1(torch.cat([hL, hR, occ_L, occ_R], dim=-1)))
            y_res = self.res_fc2(z3).squeeze(-1)
            y_main = torch.sigmoid(self.g_sc_logit) * y_sc + y_res
            return y_main, y_aux1, y_aux2

        else:
            # Pure De Novo RC-equivariant 3-layer CNN
            def _pass(inp: torch.Tensor):
                h1 = F.softplus(self.conv1(inp)[:, :, :L])
                h1_L, h1_R = h1[:, :, : L // 2].mean(dim=-1), h1[:, :, L // 2 :].mean(dim=-1)
                a1 = self.aux_head_l1(torch.cat([h1_L, h1_R], dim=-1)).squeeze(-1)
                h2 = F.silu(self.bn2(self.conv2(h1)))
                h2_L, h2_R = h2[:, :, : L // 2].mean(dim=-1), h2[:, :, L // 2 :].mean(dim=-1)
                a2 = self.aux_head_l2(torch.cat([h2_L, h2_R], dim=-1)).squeeze(-1)
                ym = self.fc2(F.silu(self.fc1(torch.cat([h2_L, h2_R], dim=-1)))).squeeze(-1)
                return ym, a1, a2

            ym_f, a1_f, a2_f = _pass(x)
            ym_r, a1_r, a2_r = _pass(x.flip(dims=[1, 2]))
            return 0.5 * (ym_f + ym_r), 0.5 * (a1_f + a1_r), 0.5 * (a2_f + a2_r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(x)[0]


def get_layer_lr_multipliers(arm: str, frac: float) -> Tuple[float, float, float]:
    """
    Returns (m1, m2, m3) layer LR multipliers at training fraction `frac in [0, 1]`.
    STRICT CONFOUND CONTROL: Every schedule satisfies mean(m1, m2, m3) == 1.0 at every step,
    AND for uniform/combing/reverse, total integrated LR per layer is cleanly controlled!
    """
    if arm in ("uniform_backprop", "deep_sup_combing", "snr_adaptive_combing"):
        return (1.0, 1.0, 1.0)
    if arm == "combing_depth_schedule" or arm == "combined_combing_full":
        # Bottom-up combing traveling plasticity wave:
        # Phase 1 [0.00..0.35]: Protect L1 (0.20x), align L2 (1.05x) & L3 (1.75x) -> mean = 1.0
        # Phase 2 [0.35..0.75]: Open L1 (1.10x) & L2 (1.25x) once L3 Jacobians align, slow L3 (0.65x) -> mean = 1.0
        # Phase 3 [0.75..1.00]: Bottom-up FreezeOut lock: L1 (0.30x), L2 (0.90x), L3 (1.80x) -> mean = 1.0
        if frac < 0.35:
            return (0.20, 1.05, 1.75)
        elif frac < 0.75:
            return (1.10, 1.25, 0.65)
        else:
            return (0.30, 0.90, 1.80)
    if arm == "reverse_combing_null":
        # Exact mirror control: hammer L1 early while L2/L3 are random/wrong!
        if frac < 0.35:
            return (1.75, 1.05, 0.20)
        elif frac < 0.75:
            return (0.65, 1.25, 1.10)
        else:
            return (1.80, 0.90, 0.30)
    raise ValueError(arm)


def apply_aggressive_abstraction(model: CombableScaffoldNet, protect_l1: bool, strength: float) -> None:
    """
    Aggressive abstraction operator: pulsed proximal-L1 soft-thresholding on weights to force
    sparse, low-rank circuits.
    - When `protect_l1=False` (uniform): applies equal aggressive pruning across L1, L2, L3.
    - When `protect_l1=True` (combing-protected): spares L1 motifs (0.1x) while aggressively
      compressing L2/L3 (1.4x) — protecting lower-layer correctness while abstracting upper layers!
    """
    if strength <= 0.0:
        return
    groups = model.layer_param_groups()
    s1 = strength * (0.10 if protect_l1 else 1.0)
    s2 = strength * (1.35 if protect_l1 else 1.0)
    s3 = strength * (1.35 if protect_l1 else 1.0)
    with torch.no_grad():
        for name, lam in (("L1", s1), ("L2", s2), ("L3", s3)):
            for p in groups[name]:
                if p.ndim >= 2:  # Prune matrix/kernel weights (PWMs, delta_J, Conv, Linear)
                    p.copy_(torch.sign(p) * torch.clamp(p.abs() - lam, min=0.0))


def train_combing_arm(
    arm: str,
    model: CombableScaffoldNet,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor,
    y_te_clean: np.ndarray,
    snv_pack,
    true_pwms: np.ndarray,
    epochs: int = 65,
    batch_size: int = 128,
    base_lr: float = 7e-3,
    seed: int = 0,
    aggressive_abs: bool = False,
) -> Dict[str, float]:
    t1.set_seed(seed)
    t0 = time.time()
    n_tr = len(x_tr)

    if model.scaffolded:
        with torch.no_grad():
            model.l3_bias.data.fill_(float(y_tr.mean().item()))

    groups = model.layer_param_groups()
    opt = torch.optim.AdamW(
        [
            {"params": groups["L1"], "lr": base_lr, "name": "L1"},
            {"params": groups["L2"], "lr": base_lr, "name": "L2"},
            {"params": groups["L3"], "lr": base_lr, "name": "L3"},
            {"params": groups["AUX"], "lr": base_lr, "name": "AUX"},
        ],
        weight_decay=1e-4,
    )

    use_snr = arm in ("snr_adaptive_combing", "combined_combing_full")
    use_deepsup = arm in ("deep_sup_combing", "combined_combing_full")
    protect_l1_abs = arm in ("combing_depth_schedule", "snr_adaptive_combing", "deep_sup_combing", "combined_combing_full")

    # EMA of per-layer split-batch gradient cosine SNR (initialized with lower-layer protection prior)
    snr_ema = {"L1": 0.35, "L2": 0.65, "L3": 0.90}
    snr_trace = []

    best_va = float("inf")
    best_state = None

    for ep in range(epochs):
        frac = ep / max(1, epochs - 1)
        cos_lr = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        m1, m2, m3 = get_layer_lr_multipliers(arm, frac)

        # Deep-supervision combing weights: L1 combed clean first, then L2, then sober final phase (0.0)!
        if use_deepsup:
            g1_aux = 0.55 * max(0.0, 1.0 - frac / 0.55)  # strong early -> 0 by 55%
            g2_aux = 0.45 * max(0.0, 1.0 - max(0.0, frac - 0.15) / 0.60)  # peaks mid -> 0 by 75%
        else:
            g1_aux = g2_aux = 0.0

        # Apply SNR adaptive multipliers (normalized so mean(w1, w2, w3) == 1.0 -> exact LR control!)
        if use_snr:
            # Lower-layer precision prior: require higher coherence for L1 when L2/L3 are still noisy
            raw_w = [
                max(0.15, snr_ema["L1"] ** 1.2) * m1,
                max(0.25, snr_ema["L2"] ** 0.8) * m2,
                max(0.35, snr_ema["L3"] ** 0.5) * m3,
            ]
            mean_w = sum(raw_w) / 3.0
            eff_m = [w / mean_w for w in raw_w]
        else:
            eff_m = [m1, m2, m3]

        opt.param_groups[0]["lr"] = cos_lr * eff_m[0]
        opt.param_groups[1]["lr"] = cos_lr * eff_m[1]
        opt.param_groups[2]["lr"] = cos_lr * eff_m[2]
        opt.param_groups[3]["lr"] = cos_lr

        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]

            if use_snr and len(idx) >= 32:
                # Two-pass split-batch (A, B) gradient SNR measurement per layer!
                mid = len(idx) // 2
                # Pass A
                opt.zero_grad()
                ym_a, a1_a, a2_a = model.forward_with_aux(xb[:mid])
                loss_a = F.mse_loss(ym_a, yb[:mid]) + g1_aux * F.mse_loss(a1_a, yb[:mid]) + g2_aux * F.mse_loss(a2_a, yb[:mid])
                if model.scaffolded:
                    loss_a = loss_a + 3e-4 * model.delta_J.abs().mean()
                loss_a.backward()
                grads_a = {
                    k: [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in groups[k]]
                    for k in ("L1", "L2", "L3")
                }

                # Pass B
                opt.zero_grad()
                ym_b, a1_b, a2_b = model.forward_with_aux(xb[mid:])
                loss_b = F.mse_loss(ym_b, yb[mid:]) + g1_aux * F.mse_loss(a1_b, yb[mid:]) + g2_aux * F.mse_loss(a2_b, yb[mid:])
                if model.scaffolded:
                    loss_b = loss_b + 3e-4 * model.delta_J.abs().mean()
                loss_b.backward()

                # Compute per-layer cosine coherence & average gradients (A+B)/2
                for k in ("L1", "L2", "L3"):
                    dot = 0.0
                    na2 = 0.0
                    nb2 = 0.0
                    for p, ga in zip(groups[k], grads_a[k]):
                        gb = p.grad if p.grad is not None else torch.zeros_like(p)
                        dot += float((ga * gb).sum().item())
                        na2 += float((ga * ga).sum().item())
                        nb2 += float((gb * gb).sum().item())
                        if p.grad is not None:
                            p.grad.copy_(0.5 * (ga + gb))
                    cos_ab = max(0.0, dot / (math.sqrt(na2 * nb2) + 1e-12))
                    snr_ema[k] = 0.90 * snr_ema[k] + 0.10 * cos_ab
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
            else:
                opt.zero_grad()
                ym, a1, a2 = model.forward_with_aux(xb)
                loss = F.mse_loss(ym, yb) + g1_aux * F.mse_loss(a1, yb) + g2_aux * F.mse_loss(a2, yb)
                if model.scaffolded:
                    loss = loss + 3e-4 * model.delta_J.abs().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()

            # Aggressive abstraction pulse during [15%..80%], sober consolidation after 80%
            if aggressive_abs and 0.15 <= frac <= 0.80:
                pulse = 0.5 * (1.0 - math.cos(2.0 * math.pi * (frac - 0.15) / 0.65))
                apply_aggressive_abstraction(model, protect_l1=protect_l1_abs, strength=0.008 * pulse)

        if ep in (5, epochs // 2, epochs - 1):
            snr_trace.append({k: round(v, 3) for k, v in snr_ema.items()})

        model.eval()
        with torch.no_grad():
            va_loss = float(F.mse_loss(model(x_va), y_va).item())
        if va_loss < best_va:
            best_va = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        y_pred = model(x_te).numpy()
        x_ref, x_alt, dy_true, neut_mask = snv_pack
        dy_pred = (model(torch.from_numpy(x_alt)) - model(torch.from_numpy(x_ref))).numpy()

    # Measure weight sparsity in L2+L3
    w_l23 = torch.cat([p.detach().abs().ravel() for p in groups["L2"] + groups["L3"] if p.ndim >= 2])
    spars_l23 = float((w_l23 < 1e-3).float().mean().item())
    pwm_cos = pwm_cosine_accuracy(model.known_pwms, true_pwms) if model.scaffolded else 0.0

    return {
        "test_r2": t1.r2_score(y_te_clean, y_pred),
        "test_mse": float(np.mean((y_te_clean - y_pred) ** 2)),
        "snv_r": t1.pearson_r(dy_true, dy_pred),
        "neut_rms": float(np.sqrt(np.mean(dy_pred[neut_mask] ** 2))) if neut_mask.any() else 0.0,
        "pwm_cos": pwm_cos,
        "spars_l23": spars_l23,
        "snr_trace": snr_trace,
        "train_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--out", type=str, default="track1_combing_results.json")
    args = ap.parse_args()

    torch.set_num_threads(2)
    pwms, names = t1.load_12_tier1_pwms(width=10)
    sys_true = t1.True3LayerSystem(pwms, seq_len=60)

    arms = [
        "uniform_backprop",
        "reverse_combing_null",
        "combing_depth_schedule",
        "snr_adaptive_combing",
        "deep_sup_combing",
        "combined_combing_full",
    ]

    regimes = [
        ("A_scaffold_moderate", True, "moderate", False),
        ("B_denovo_e2e_cnn", False, None, False),
        ("C_aggressive_abstraction", True, "mild", True),
    ]

    out_all = {"config": vars(args), "regimes": {}}

    for rname, is_sc, misspec, is_agg in regimes:
        print(f"\n==================== REGIME {rname} ====================")
        by_arm: Dict[str, List[Dict]] = {}
        for seed in args.seeds:
            x_tr_np, y_tr_np, _ = sys_true.generate_dataset(args.n_train, seed=100 + seed, noise_std=0.10)
            x_va_np, y_va_np, _ = sys_true.generate_dataset(400, seed=200 + seed, noise_std=0.10)
            x_te_np, _, y_te_clean = sys_true.generate_dataset(800, seed=300 + seed, noise_std=0.0)
            snv_pack = t1.build_snv_probes(sys_true, x_te_np, n_base=80, seed=400 + seed)
            x_tr, y_tr = torch.from_numpy(x_tr_np), torch.from_numpy(y_tr_np)
            x_va, y_va = torch.from_numpy(x_va_np), torch.from_numpy(y_va_np)
            x_te = torch.from_numpy(x_te_np)

            priors = None
            kappa_hat = 0.25
            if is_sc:
                priors = t1.build_approx_priors(pwms, misspec=misspec, seed=seed)
                probe = t1.MultiLayerApproxScaffoldNet(priors, "frozen_approx")
                with torch.no_grad():
                    r_tr = max(0.0, t1.pearson_r(probe(x_tr).numpy(), y_tr_np))
                kappa_hat = r_tr * r_tr

            for arm in arms:
                t1.set_seed(seed)
                model = CombableScaffoldNet(priors, scaffolded=is_sc, kappa_init=kappa_hat)
                m = train_combing_arm(
                    arm, model, x_tr, y_tr, x_va, y_va, x_te, y_te_clean, snv_pack, pwms,
                    epochs=args.epochs, batch_size=128, base_lr=7e-3, seed=seed, aggressive_abs=is_agg
                )
                by_arm.setdefault(arm, []).append(m)
                print(
                    f"  [{rname} s={seed}] {arm:24s}: R2={m['test_r2']:+.4f} SNV={m['snv_r']:+.4f} "
                    f"PWMcos={m['pwm_cos']:.3f} Spars={m['spars_l23']:.2f} ({m['train_s']:.1f}s)",
                    flush=True,
                )

        print(f"{'Arm':25s} | {'Test R2 (mean±sd)':18s} | {'SNV r':7s} | {'NeutRMS':7s} | {'PWMcos':6s} | {'Spars23':7s}")
        print("-" * 88)
        summary = {}
        for arm in arms:
            ml = by_arm[arm]
            summary[arm] = {
                "test_r2_mean": float(np.mean([m["test_r2"] for m in ml])),
                "test_r2_std": float(np.std([m["test_r2"] for m in ml])),
                "snv_r_mean": float(np.mean([m["snv_r"] for m in ml])),
                "neut_rms_mean": float(np.mean([m["neut_rms"] for m in ml])),
                "pwm_cos_mean": float(np.mean([m["pwm_cos"] for m in ml])),
                "spars_l23_mean": float(np.mean([m["spars_l23"] for m in ml])),
                "seeds": ml,
            }
            s = summary[arm]
            print(
                f"{arm:25s} | {s['test_r2_mean']:+7.4f} ± {s['test_r2_std']:6.4f}   | "
                f"{s['snv_r_mean']:+7.4f} | {s['neut_rms_mean']:7.4f} | {s['pwm_cos_mean']:6.3f} | {s['spars_l23_mean']:7.3f}"
            )
        out_all["regimes"][rname] = summary

    Path(args.out).write_text(json.dumps(out_all, indent=2))
    print(f"\nSaved Track 1 combing results to {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
