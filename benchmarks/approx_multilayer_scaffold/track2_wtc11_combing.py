#!/usr/bin/env python3
"""
Track 2: Real Human WTC11 lentiMPRA Validation of Combing & Layer-Weighted Backpropagation.

Tests on canonical-RC-deduplicated real human WTC11 200-bp enhancers (folds 1-8 / 9 / 10)
using our strong Raw-DNA + Analytical 121-TF Boltzmann Steric architecture (3 clean depth blocks:
L1 = 121-TF Boltzmann steric + DNA Conv1; L2 = Conv2 + Conv3 interaction blocks; L3 = Readout MLP):

  1. uniform_backprop       : Standard AdamW (L1=1.0, L2=1.0, L3=1.0)
  2. reverse_combing_null   : Reversed order control (hammers L1 early: 1.75 / 1.05 / 0.20)
  3. combing_depth_schedule : Bottom-up combing schedule (protect L1 early, open mid, lock late)
  4. deep_sup_combing       : Local auxiliary L1 & L2 supervision annealed bottom-up to sober final phase
  5. combined_combing_full  : Deep-sup combing + bottom-up combing depth schedule (exact matched mean LR)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import track2_wtc11_scaffold as t2


class CombableWTC11Net(nn.Module):
    """3-stage Raw-DNA + 121-TF Analytical Steric L1 model with explicit L1/L2/L3 groups & aux heads."""

    def __init__(self, M: int, s_max: np.ndarray, ch: int = 32):
        super().__init__()
        self.M = M
        # === L1: Raw DNA stem + 121-TF Boltzmann Steric ===
        self.c1 = nn.Conv1d(4, ch, kernel_size=11, padding=5)
        self.b1 = nn.BatchNorm1d(ch)
        self.mu = nn.Parameter(torch.from_numpy((0.72 * s_max).astype(np.float32)))
        self.beta_l1 = nn.Parameter(torch.tensor(0.6))
        self.steric_l1 = nn.Parameter(torch.tensor(0.3))

        # === L2: Higher-order spatial/motif interaction blocks ===
        self.c2 = nn.Conv1d(ch, ch, kernel_size=7, padding=3)
        self.b2 = nn.BatchNorm1d(ch)
        self.c3 = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.b3 = nn.BatchNorm1d(ch)
        self.tf_conv2 = nn.Conv1d(M, ch, kernel_size=5, padding=2)
        self.tf_bn2 = nn.BatchNorm1d(ch)

        # === L3: Global integration & readout ===
        self.fc1 = nn.Linear(ch * 4 + M, ch * 2)
        self.fc2 = nn.Linear(ch * 2, 1)

        # === Local auxiliary combing heads (dropped at inference!) ===
        self.aux1 = nn.Linear(ch * 2 + M, 1)
        self.aux2 = nn.Linear(ch * 4, 1)

    def layer_param_groups(self) -> Dict[str, List[nn.Parameter]]:
        l1 = [self.c1.weight, self.c1.bias, self.b1.weight, self.b1.bias, self.mu, self.beta_l1, self.steric_l1]
        l2 = [
            self.c2.weight, self.c2.bias, self.b2.weight, self.b2.bias,
            self.c3.weight, self.c3.bias, self.b3.weight, self.b3.bias,
            self.tf_conv2.weight, self.tf_conv2.bias, self.tf_bn2.weight, self.tf_bn2.bias,
        ]
        l3 = [self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias]
        aux = [self.aux1.weight, self.aux1.bias, self.aux2.weight, self.aux2.bias]
        return {"L1": l1, "L2": l2, "L3": l3, "AUX": aux}

    def forward_with_aux(
        self, x_oh: torch.Tensor, s_tf: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Analytical L1: 121-TF raw-DDG Boltzmann steric occupancy
        beta = F.softplus(self.beta_l1) + 0.1
        w = torch.exp(torch.clamp(beta * (s_tf - self.mu.view(1, -1, 1)), -10.0, 8.0))
        pool = F.avg_pool1d(w.sum(dim=1, keepdim=True), kernel_size=3, stride=1, padding=1) * 3.0
        occ = w / (1.0 + F.softplus(self.steric_l1) * pool)  # (B, M, 25)
        occ_sum = occ.sum(dim=-1)  # (B, M)

        # RC-equivariant DNA L1 -> L2
        def _dna_l1_l2(inp: torch.Tensor):
            h1 = F.silu(self.b1(self.c1(inp)))
            h1_pool = torch.cat([h1.mean(dim=-1), h1.max(dim=-1).values], dim=-1)
            h = F.max_pool1d(h1, 2)
            h = F.silu(self.b2(self.c2(h))) + h
            h = F.max_pool1d(h, 2)
            h2 = F.silu(self.b3(self.c3(h))) + h
            h2_pool = torch.cat([h2.mean(dim=-1), h2.max(dim=-1).values], dim=-1)
            return h1_pool, h2_pool

        h1_f, h2_f = _dna_l1_l2(x_oh)
        h1_r, h2_r = _dna_l1_l2(x_oh.flip(dims=[1, 2]))
        h1_p = 0.5 * (h1_f + h1_r)
        h2_dna = 0.5 * (h2_f + h2_r)

        # L2 TF-motif spatial interaction
        htf = F.silu(self.tf_bn2(self.tf_conv2(occ)))
        h2_tf = torch.cat([htf.mean(dim=-1), htf.max(dim=-1).values], dim=-1)

        y_aux1 = self.aux1(torch.cat([h1_p, occ_sum], dim=-1)).squeeze(-1)
        y_aux2 = self.aux2(torch.cat([h2_dna, h2_tf], dim=-1)).squeeze(-1)
        z3 = F.silu(self.fc1(torch.cat([h2_dna, h2_tf, occ_sum], dim=-1)))
        y_main = self.fc2(z3).squeeze(-1)
        return y_main, y_aux1, y_aux2

    def forward(self, x_oh: torch.Tensor, s_tf: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(x_oh, s_tf)[0]


def lr_mults(arm: str, frac: float) -> Tuple[float, float, float]:
    if arm in ("uniform_backprop", "deep_sup_combing"):
        return (1.0, 1.0, 1.0)
    if arm in ("combing_depth_schedule", "combined_combing_full"):
        if frac < 0.35:
            return (0.25, 1.00, 1.75)
        elif frac < 0.75:
            return (1.10, 1.25, 0.65)
        else:
            return (0.35, 0.90, 1.75)
    if arm == "reverse_combing_null":
        if frac < 0.35:
            return (1.75, 1.00, 0.25)
        elif frac < 0.75:
            return (0.65, 1.25, 1.10)
        else:
            return (1.75, 0.90, 0.35)
    raise ValueError(arm)


def train_wtc11_combing(
    arm: str,
    model: CombableWTC11Net,
    tr_data,
    va_data,
    te_data,
    epochs: int = 22,
    batch_size: int = 256,
    base_lr: float = 3e-3,
    seed: int = 11,
) -> Dict[str, float]:
    t2.set_seed(seed)
    t0 = time.time()
    x_tr, s_tr, y_tr = tr_data
    x_va, s_va, y_va = va_data
    x_te, s_te, y_te = te_data
    N = len(y_tr)

    groups = model.layer_param_groups()
    opt = torch.optim.AdamW(
        [
            {"params": groups["L1"], "lr": base_lr},
            {"params": groups["L2"], "lr": base_lr},
            {"params": groups["L3"], "lr": base_lr},
            {"params": groups["AUX"], "lr": base_lr},
        ],
        weight_decay=2e-4,
    )
    use_deepsup = arm in ("deep_sup_combing", "combined_combing_full")

    best_va = float("inf")
    best_state = None
    for ep in range(epochs):
        frac = ep / max(1, epochs - 1)
        cos_lr = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        m1, m2, m3 = lr_mults(arm, frac)
        opt.param_groups[0]["lr"] = cos_lr * m1
        opt.param_groups[1]["lr"] = cos_lr * m2
        opt.param_groups[2]["lr"] = cos_lr * m3
        opt.param_groups[3]["lr"] = cos_lr

        if use_deepsup:
            g1 = 0.50 * max(0.0, 1.0 - frac / 0.55)
            g2 = 0.40 * max(0.0, 1.0 - max(0.0, frac - 0.15) / 0.60)
        else:
            g1 = g2 = 0.0

        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            ym, a1, a2 = model.forward_with_aux(x_tr[idx], s_tr[idx])
            loss = F.mse_loss(ym, y_tr[idx]) + g1 * F.mse_loss(a1, y_tr[idx]) + g2 * F.mse_loss(a2, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(F.mse_loss(model(x_va, s_va), y_va).item())
        if va_loss < best_va:
            best_va = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yp = model(x_te, s_te).numpy()
    return {
        "test_r2": t2.r2_score(y_te, yp),
        "pearson_r": t2.pearson_r(y_te, yp),
        "spearman_rho": t2.spearman_r(y_te, yp),
        "test_mse": float(np.mean((y_te - yp) ** 2)),
        "train_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="track2_wtc11_combing_results.json")
    args = ap.parse_args()

    torch.set_num_threads(2)
    splits = t2.load_wtc11_splits()
    pwms, fams, J_fam, s_max = t2.load_121_human_tfs()
    M = len(pwms)
    x_tr_all = t2.encode_onehot(splits["train"][0])
    x_va_all = t2.encode_onehot(splits["val"][0])
    x_te_all = t2.encode_onehot(splits["test"][0])
    y_tr_all, y_va_all, y_te_all = splits["train"][1], splits["val"][1], splits["test"][1]
    s_tr_all, _ = t2.precompute_l1_tracks(x_tr_all, pwms, bin_size=8)
    s_va_all, _ = t2.precompute_l1_tracks(x_va_all, pwms, bin_size=8)
    s_te_all, _ = t2.precompute_l1_tracks(x_te_all, pwms, bin_size=8)

    va_t = (torch.from_numpy(x_va_all), torch.from_numpy(s_va_all), torch.from_numpy(y_va_all))
    te_t = (torch.from_numpy(x_te_all), torch.from_numpy(s_te_all), y_te_all)

    arms = [
        "uniform_backprop",
        "reverse_combing_null",
        "combing_depth_schedule",
        "deep_sup_combing",
        "combined_combing_full",
    ]
    out_all = {"regimes": {}}

    for n_use, epochs, seeds in [(4000, 22, [11, 22, 33]), (18499, 16, [11, 22])]:
        key = f"N_{n_use}"
        print(f"\n==================== REAL WTC11 COMBING ({key}) ====================")
        by_arm: Dict[str, List[Dict]] = {}
        for seed in seeds:
            rng = np.random.default_rng(3000 + seed)
            idx = rng.choice(len(y_tr_all), size=n_use, replace=False) if n_use < len(y_tr_all) else np.arange(len(y_tr_all))
            tr_t = (torch.from_numpy(x_tr_all[idx]), torch.from_numpy(s_tr_all[idx]), torch.from_numpy(y_tr_all[idx]))
            for arm in arms:
                t2.set_seed(seed)
                model = CombableWTC11Net(M, s_max, ch=32)
                m = train_wtc11_combing(arm, model, tr_t, va_t, te_t, epochs=epochs, batch_size=256, base_lr=3e-3, seed=seed)
                by_arm.setdefault(arm, []).append(m)
                print(
                    f"  [{key} s={seed}] {arm:24s}: R2={m['test_r2']:+.4f} r={m['pearson_r']:+.4f} rho={m['spearman_rho']:+.4f} ({m['train_s']:.1f}s)",
                    flush=True,
                )
        summary = {}
        print(f"{'Arm':25s} | {'Test R2 (mean±sd)':18s} | {'Pearson r':9s} | {'Spearman':9s}")
        print("-" * 72)
        for arm in arms:
            ml = by_arm[arm]
            summary[arm] = {
                "test_r2_mean": float(np.mean([m["test_r2"] for m in ml])),
                "test_r2_std": float(np.std([m["test_r2"] for m in ml])),
                "pearson_r_mean": float(np.mean([m["pearson_r"] for m in ml])),
                "spearman_rho_mean": float(np.mean([m["spearman_rho"] for m in ml])),
                "seeds": ml,
            }
            s = summary[arm]
            print(f"{arm:25s} | {s['test_r2_mean']:+7.4f} ± {s['test_r2_std']:6.4f}   | {s['pearson_r_mean']:+9.4f} | {s['spearman_rho_mean']:+9.4f}")
        out_all["regimes"][key] = summary

    Path(args.out).write_text(json.dumps(out_all, indent=2))
    print(f"\nSaved Track 2 WTC11 combing results to {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
