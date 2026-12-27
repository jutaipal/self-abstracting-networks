#!/usr/bin/env python3
"""
Targeted Verification of True Backprop Reweighting & Precision-Weighted Combing.

Fixes the three exact flaws diagnosed from `track1_combing_backprop.py`:
  1. Do NOT inflate L3 LR to 1.75x (caused L3 overfitting / higher NeutRMS).
  2. Do NOT use linear local aux loss on a nonlinear 3-layer target (distorted L1 motifs).
  3. Use backprop reweighting that AdamW does NOT cancel out:
       - `l1_warmup_combing`         : Protect L1 early (0.05x -> 1.0x) while L2/L3 align at 1.0x
       - `coherent_grad_gate_L1`     : Instantaneous backprop gradient gating on L1: scales each
                                       minibatch's backpropagated L1 gradient by ReLU(cos(g_L1, m_ema)),
                                       rejecting noisy/conflicting top-down spikes before Adam!
       - `precision_weighted_combing`: Combines L1 warmup + split-precision L1 (lower LR on high-
                                       confidence known L1 primitives, full LR on de novo rare-TF
                                       slots!) + coherent backprop gating on L1 + L1-sparing under
                                       aggressive L2/L3 abstraction!

Tested on BOTH:
  - Regime A (`A_scaffold_moderate`, 3 seeds)
  - Regime C_strong (`C_strong_aggressive_abs`, strength=0.025 — pruning 60-85% of weights!, 3 seeds)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import track1_approx_scaffold as t1
import track1_combing_backprop as tc


def run_arm(
    arm: str,
    priors: Dict[str, np.ndarray],
    kappa_hat: float,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor,
    y_te_clean: np.ndarray,
    snv_pack,
    true_pwms: np.ndarray,
    epochs: int = 65,
    base_lr: float = 7e-3,
    seed: int = 11,
    agg_strength: float = 0.0,
) -> Dict[str, float]:
    t1.set_seed(seed)
    t0 = time.time()
    model = tc.CombableScaffoldNet(priors, scaffolded=True, kappa_init=kappa_hat)
    with torch.no_grad():
        model.l3_bias.data.fill_(float(y_tr.mean().item()))

    groups = model.layer_param_groups()
    # Split L1 into known (partially correct) vs de novo (unlearned rare-TF slots!)
    l1_known = [model.known_pwms, model.known_mu, model.l1_beta, model.l1_steric]
    l1_denovo = [model.denovo_pwms, model.denovo_mu, model.denovo_gate]

    opt = torch.optim.AdamW(
        [
            {"params": l1_known, "lr": base_lr},
            {"params": l1_denovo, "lr": base_lr},
            {"params": groups["L2"], "lr": base_lr},
            {"params": groups["L3"], "lr": base_lr},
        ],
        weight_decay=1e-4,
    )

    # Running EMA direction for coherent backprop gating on L1 (not cancelled by Adam!)
    l1_all = l1_known + l1_denovo
    ema_g = [torch.zeros_like(p) for p in l1_all]
    ema_init = False
    gate_vals = []

    use_warmup = arm in ("l1_warmup_combing", "precision_weighted_combing")
    use_split_prec = arm == "precision_weighted_combing"
    use_coh_gate = arm in ("coherent_grad_gate_L1", "precision_weighted_combing")
    protect_l1_abs = arm in ("l1_warmup_combing", "coherent_grad_gate_L1", "precision_weighted_combing")

    n_tr = len(x_tr)
    best_va = float("inf")
    best_state = None

    for ep in range(epochs):
        frac = ep / max(1, epochs - 1)
        cos_lr = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))

        if use_warmup:
            # Smooth bottom-up combing ramp: protect L1 early while L2/L3 align at 1.0x (NO L3 inflation!)
            ramp = min(1.0, max(0.0, (frac - 0.15) / 0.25))  # 0 until 15%, ramps 0->1 over [15%..40%]
            # Late FreezeOut protection for known L1 primitives after 75%
            late_lock = 0.35 if frac > 0.75 else 1.0
            if use_split_prec:
                # High-confidence known L1 moves gently (0.05 -> 0.55 -> 0.20), unlearned de novo L1 gets 1.0x!
                lr_k = cos_lr * (0.05 + 0.55 * ramp) * late_lock
                lr_d = cos_lr * (0.20 + 0.80 * ramp)
            else:
                lr_k = cos_lr * (0.05 + 0.95 * ramp) * late_lock
                lr_d = lr_k
        else:
            lr_k = lr_d = cos_lr

        opt.param_groups[0]["lr"] = lr_k
        opt.param_groups[1]["lr"] = lr_d
        opt.param_groups[2]["lr"] = cos_lr
        opt.param_groups[3]["lr"] = cos_lr

        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 128):
            idx = perm[i : i + 128]
            opt.zero_grad()
            pred = model(x_tr[idx])
            loss = F.mse_loss(pred, y_tr[idx]) + 3e-4 * model.delta_J.abs().mean()
            loss.backward()

            # True Backward-Pass Coherent Gradient Gating on L1 (rejects noisy top-down spikes!)
            if use_coh_gate:
                with torch.no_grad():
                    cur_g = [p.grad.detach() if p.grad is not None else torch.zeros_like(p) for p in l1_all]
                    if not ema_init:
                        for eg, cg in zip(ema_g, cur_g):
                            eg.copy_(cg)
                        ema_init = True
                        gate = 0.5
                    else:
                        dot = sum(float((eg * cg).sum().item()) for eg, cg in zip(ema_g, cur_g))
                        ne = math.sqrt(sum(float((eg * eg).sum().item()) for eg in ema_g)) + 1e-12
                        nc = math.sqrt(sum(float((cg * cg).sum().item()) for cg in cur_g)) + 1e-12
                        cos_c = dot / (ne * nc)
                        # Reject conflicting top-down L1 gradients (cos < 0 -> near-zero), pass coherent ones!
                        gate = max(0.05, min(1.0, 0.5 + 0.75 * cos_c)) if cos_c > -0.2 else 0.05
                        for eg, cg in zip(ema_g, cur_g):
                            eg.mul_(0.85).add_(cg, alpha=0.15)
                    gate_vals.append(gate)
                    for p in l1_all:
                        if p.grad is not None:
                            p.grad.mul_(gate)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()

            if agg_strength > 0.0 and 0.15 <= frac <= 0.80:
                pulse = 0.5 * (1.0 - math.cos(2.0 * math.pi * (frac - 0.15) / 0.65))
                tc.apply_aggressive_abstraction(model, protect_l1=protect_l1_abs, strength=agg_strength * pulse)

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
        yp = model(x_te).numpy()
        x_ref, x_alt, dy_true, neut_mask = snv_pack
        dy_pred = (model(torch.from_numpy(x_alt)) - model(torch.from_numpy(x_ref))).numpy()

    w_l23 = torch.cat([p.detach().abs().ravel() for p in groups["L2"] + groups["L3"] if p.ndim >= 2])
    return {
        "test_r2": t1.r2_score(y_te_clean, yp),
        "snv_r": t1.pearson_r(dy_true, dy_pred),
        "neut_rms": float(np.sqrt(np.mean(dy_pred[neut_mask] ** 2))) if neut_mask.any() else 0.0,
        "pwm_cos": tc.pwm_cosine_accuracy(model.known_pwms, true_pwms),
        "spars_l23": float((w_l23 < 1e-3).float().mean().item()),
        "mean_gate": float(np.mean(gate_vals)) if gate_vals else 1.0,
        "train_s": round(time.time() - t0, 2),
    }


def main():
    torch.set_num_threads(2)
    pwms, _ = t1.load_12_tier1_pwms(width=10)
    sys_true = t1.True3LayerSystem(pwms, seq_len=60)
    arms = ["uniform_backprop", "l1_warmup_combing", "coherent_grad_gate_L1", "precision_weighted_combing"]
    out = {}

    for rname, misspec, agg_str in [
        ("A_moderate_scaffold", "moderate", 0.0),
        ("C_strong_aggressive_abs", "mild", 0.025),
    ]:
        print(f"\n==================== {rname} (agg={agg_str}) ====================")
        by_arm: Dict[str, List[Dict]] = {}
        for seed in [11, 22, 33]:
            x_tr_np, y_tr_np, _ = sys_true.generate_dataset(1000, seed=100 + seed, noise_std=0.10)
            x_va_np, y_va_np, _ = sys_true.generate_dataset(400, seed=200 + seed, noise_std=0.10)
            x_te_np, _, y_te_clean = sys_true.generate_dataset(800, seed=300 + seed, noise_std=0.0)
            snv_pack = t1.build_snv_probes(sys_true, x_te_np, n_base=80, seed=400 + seed)
            priors = t1.build_approx_priors(pwms, misspec=misspec, seed=seed)
            x_tr, y_tr = torch.from_numpy(x_tr_np), torch.from_numpy(y_tr_np)
            x_va, y_va = torch.from_numpy(x_va_np), torch.from_numpy(y_va_np)
            x_te = torch.from_numpy(x_te_np)

            probe = t1.MultiLayerApproxScaffoldNet(priors, "frozen_approx")
            with torch.no_grad():
                r_tr = max(0.0, t1.pearson_r(probe(x_tr).numpy(), y_tr_np))
            kappa_hat = r_tr * r_tr

            for arm in arms:
                m = run_arm(arm, priors, kappa_hat, x_tr, y_tr, x_va, y_va, x_te, y_te_clean, snv_pack, pwms, epochs=65, seed=seed, agg_strength=agg_str)
                by_arm.setdefault(arm, []).append(m)
                print(
                    f"  [{rname} s={seed}] {arm:26s}: R2={m['test_r2']:+.4f} SNV={m['snv_r']:+.4f} "
                    f"Neut={m['neut_rms']:.4f} PWMcos={m['pwm_cos']:.3f} Spars={m['spars_l23']:.2f} ({m['train_s']:.1f}s)",
                    flush=True,
                )

        print(f"{'Arm':27s} | {'Test R2 (mean±sd)':18s} | {'SNV r':7s} | {'NeutRMS':7s} | {'PWMcos':6s} | {'Spars23':7s}")
        print("-" * 90)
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
                f"{arm:27s} | {s['test_r2_mean']:+7.4f} ± {s['test_r2_std']:6.4f}   | "
                f"{s['snv_r_mean']:+7.4f} | {s['neut_rms_mean']:7.4f} | {s['pwm_cos_mean']:6.3f} | {s['spars_l23_mean']:7.3f}"
            )
        out[rname] = summary

    Path("true_combing_results.json").write_text(json.dumps(out, indent=2))
    print("\nSaved true_combing_results.json")


if __name__ == "__main__":
    main()
