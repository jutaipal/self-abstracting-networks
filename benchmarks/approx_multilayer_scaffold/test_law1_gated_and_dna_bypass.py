#!/usr/bin/env python3
"""
Targeted Follow-Up Testing Two Mechanisms Surfaced by Track 1 & Track 2:

  Part A (Track 1 — Law-1 Bayes-Damped Gating across mild / moderate / severe):
    In Track 1, forced (weight=1.0) approximate L2/L3 scaffolding won decisively at `mild`
    (frozen_approx R2=0.273 > 0.25: +0.055 R2 over L1-only, +0.063 over wrong_graph_null),
    but suffered Law-1 forced-write drag at `moderate` (R2=0.130 < 0.25) and `severe` (0.018).
    Here we test a **damped / gated approximate L2/L3 scaffold** (`y = g_sc * y_approx + y_res`,
    where `g_sc` is initialized at the empirical Phase-1 alignment kappa_hat = max(0, corr)^2
    and refined jointly with the deformable graph & residual) across mild, moderate, severe (3 seeds).

  Part B (Track 2 — Real Human WTC11 N=18,499 WITH Raw-DNA Bypass):
    Removes the accidental Layer-1 Law-2 bottleneck (121-TF-only) by pairing the raw 200-bp DNA
    `PureE2ECNN` directly with:
      1. `pure_e2e_cnn` (raw DNA only)
      2. `dna_plus_L1_only` (raw DNA + analytical 121-TF Boltzmann steric L1)
      3. `dna_plus_wrong_L23_null` (raw DNA + L1 + permuted L2/L3 scaffold)
      4. `dna_plus_approx_L123` (raw DNA + relaxable approximate L1+L2+L3 scaffold)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import track1_approx_scaffold as t1
import track2_wtc11_scaffold as t2


class GatedTrack1Scaffold(t1.MultiLayerApproxScaffoldNet):
    """Same as scaffold_relax, but with a Law-1 Bayes-damped scalar gate `g_sc` initialized from kappa_hat."""

    def __init__(self, priors, kappa_init: float = 0.5):
        super().__init__(priors, mode="scaffold_relax")
        # Bayes-optimal Law-1 damping: alpha* = kappa / (kappa + (1 - kappa)) = kappa!
        # Clamp slightly away from 0/1 so gradients flow cleanly in both directions.
        k = float(np.clip(kappa_init, 0.05, 0.95))
        logit = float(np.log(k / (1.0 - k)))
        self.g_sc_logit = nn.Parameter(torch.tensor(logit, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        occ = self._compute_l1(x)
        y_sc = self._approx_l2_l3(occ)
        y_res = self._neural_l2_l3(occ, self.res_conv2, self.res_fc1, self.res_fc2)
        g_sc = torch.sigmoid(self.g_sc_logit)
        return g_sc * y_sc + y_res


def run_part_a_track1_gated():
    print("\n================ PART A: TRACK 1 LAW-1 BAYES-DAMPED GATE ================")
    pwms, _ = t1.load_12_tier1_pwms(width=10)
    sys_true = t1.True3LayerSystem(pwms, seq_len=60)
    out = {}

    for misspec in ["mild", "moderate", "severe"]:
        l1_list, gated_list, gates = [], [], []
        for seed in [11, 22, 33]:
            x_tr_np, y_tr_np, _ = sys_true.generate_dataset(1000, seed=100 + seed, noise_std=0.10)
            x_va_np, y_va_np, _ = sys_true.generate_dataset(400, seed=200 + seed, noise_std=0.10)
            x_te_np, _, y_te_clean = sys_true.generate_dataset(800, seed=300 + seed, noise_std=0.0)
            snv_pack = t1.build_snv_probes(sys_true, x_te_np, n_base=80, seed=400 + seed)
            priors = t1.build_approx_priors(pwms, misspec=misspec, seed=seed)

            x_tr, y_tr = torch.from_numpy(x_tr_np), torch.from_numpy(y_tr_np)
            x_va, y_va = torch.from_numpy(x_va_np), torch.from_numpy(y_va_np)
            x_te = torch.from_numpy(x_te_np)

            # Estimate empirical training alignment kappa_hat = max(0, r_train)^2 (zero test/val peeking!)
            probe = t1.MultiLayerApproxScaffoldNet(priors, "frozen_approx")
            with torch.no_grad():
                raw_tr = probe(x_tr).numpy()
            r_tr = max(0.0, t1.pearson_r(raw_tr, y_tr_np))
            kappa_hat = r_tr * r_tr

            # Train Law-1 Bayes-damped gated scaffold
            t1.set_seed(seed)
            m_g = GatedTrack1Scaffold(priors, kappa_init=kappa_hat)
            res_g = t1.train_and_eval(m_g, x_tr, y_tr, x_va, y_va, x_te, y_te_clean, snv_pack, epochs=55, batch_size=128, lr=8e-3, seed=seed)
            g_final = float(torch.sigmoid(m_g.g_sc_logit).item())
            gated_list.append(res_g)
            gates.append((kappa_hat, g_final))

            # Matched L1_only baseline on exact same split
            t1.set_seed(seed)
            m_l1 = t1.MultiLayerApproxScaffoldNet(priors, "L1_only_e2e_L23")
            res_l1 = t1.train_and_eval(m_l1, x_tr, y_tr, x_va, y_va, x_te, y_te_clean, snv_pack, epochs=55, batch_size=128, lr=8e-3, seed=seed)
            l1_list.append(res_l1)

        out[misspec] = {
            "L1_only_r2": float(np.mean([m["test_r2"] for m in l1_list])),
            "L1_only_snv": float(np.mean([m["snv_r"] for m in l1_list])),
            "gated_scaffold_r2": float(np.mean([m["test_r2"] for m in gated_list])),
            "gated_scaffold_std": float(np.std([m["test_r2"] for m in gated_list])),
            "gated_scaffold_snv": float(np.mean([m["snv_r"] for m in gated_list])),
            "mean_kappa_init": float(np.mean([g[0] for g in gates])),
            "mean_gate_final": float(np.mean([g[1] for g in gates])),
        }
        r = out[misspec]
        print(
            f"  [{misspec:8s}] kappa_init={r['mean_kappa_init']:.3f} -> g_final={r['mean_gate_final']:.3f} | "
            f"L1_only R2={r['L1_only_r2']:+.4f} (SNV {r['L1_only_snv']:+.4f}) | "
            f"Gated_L123 R2={r['gated_scaffold_r2']:+.4f} ± {r['gated_scaffold_std']:.4f} (SNV {r['gated_scaffold_snv']:+.4f})",
            flush=True,
        )
    return out


class WTC11DNABypassHybrid(nn.Module):
    """Raw 200-bp DNA PureE2ECNN + zero-init bypassable analytical L1 or L1+L2+L3 scaffold."""

    def __init__(self, M: int, J_fam: np.ndarray, s_max: np.ndarray, branch: str = "dna_only", null_seed: int = 777):
        super().__init__()
        self.branch = branch
        self.dna_cnn = t2.PureE2ECNN(ch=32)
        if branch == "dna_plus_L1_only":
            # Raw DNA CNN + analytical L1 (121-TF Boltzmann steric) linear/MLP side-channel (zero-init!)
            self.mu = nn.Parameter(torch.from_numpy((0.72 * s_max).astype(np.float32)))
            self.beta_l1 = nn.Parameter(torch.tensor(0.6))
            self.steric_l1 = nn.Parameter(torch.tensor(0.3))
            self.l1_head = nn.Linear(M, 1)
            nn.init.zeros_(self.l1_head.weight)
            nn.init.zeros_(self.l1_head.bias)
        elif branch in ("dna_plus_approx_L123", "dna_plus_wrong_L23_null"):
            mode = "scaffold_relax" if branch == "dna_plus_approx_L123" else "wrong_graph_null"
            self.sc = t2.WTC11MultiLayerScaffoldNet(M, J_fam, s_max, mode=mode, hidden=32, rank=12, null_seed=null_seed)
            # Zero-init scalar gate so step 0 == exact PureE2ECNN (zero collateral damage!)
            self.sc_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_oh: torch.Tensor, s_tf: torch.Tensor, e_dna: torch.Tensor) -> torch.Tensor:
        y_dna = self.dna_cnn(x_oh, s_tf, e_dna)
        if self.branch == "dna_only":
            return y_dna
        if self.branch == "dna_plus_L1_only":
            beta = F.softplus(self.beta_l1) + 0.1
            w = torch.exp(torch.clamp(beta * (s_tf - self.mu.view(1, -1, 1)), -10.0, 8.0))
            pool = F.avg_pool1d(w.sum(dim=1, keepdim=True), kernel_size=3, stride=1, padding=1) * 3.0
            occ = w / (1.0 + F.softplus(self.steric_l1) * pool)
            return y_dna + self.l1_head(occ.sum(dim=-1)).squeeze(-1)
        return y_dna + self.sc_gate * self.sc(x_oh, s_tf, e_dna)


def run_part_b_wtc11_bypass():
    print("\n================ PART B: REAL WTC11 WITH RAW-DNA BYPASS (N=4,000 & N=18,499) ================")
    splits = t2.load_wtc11_splits()
    pwms, fams, J_fam, s_max = t2.load_121_human_tfs()
    M = len(pwms)

    x_tr_all = t2.encode_onehot(splits["train"][0])
    x_va_all = t2.encode_onehot(splits["val"][0])
    x_te_all = t2.encode_onehot(splits["test"][0])
    y_tr_all, y_va_all, y_te_all = splits["train"][1], splits["val"][1], splits["test"][1]
    s_tr_all, e_tr_all = t2.precompute_l1_tracks(x_tr_all, pwms, bin_size=8)
    s_va_all, e_va_all = t2.precompute_l1_tracks(x_va_all, pwms, bin_size=8)
    s_te_all, e_te_all = t2.precompute_l1_tracks(x_te_all, pwms, bin_size=8)

    va_t = (torch.from_numpy(x_va_all), torch.from_numpy(s_va_all), torch.from_numpy(e_va_all), torch.from_numpy(y_va_all))
    te_t = (torch.from_numpy(x_te_all), torch.from_numpy(s_te_all), torch.from_numpy(e_te_all), y_te_all)

    out = {}
    for n_use, epochs, seeds in [(4000, 20, [11, 22]), (18499, 14, [11])]:
        key = f"N_{n_use}"
        print(f"\n--- WTC11 Raw-DNA Bypass ({key}) ---")
        by_arm = {}
        for seed in seeds:
            rng = np.random.default_rng(2000 + seed)
            idx = rng.choice(len(y_tr_all), size=n_use, replace=False) if n_use < len(y_tr_all) else np.arange(len(y_tr_all))
            tr_t = (
                torch.from_numpy(x_tr_all[idx]),
                torch.from_numpy(s_tr_all[idx]),
                torch.from_numpy(e_tr_all[idx]),
                torch.from_numpy(y_tr_all[idx]),
            )
            for branch in ["dna_only", "dna_plus_L1_only", "dna_plus_wrong_L23_null", "dna_plus_approx_L123"]:
                t2.set_seed(seed)
                model = WTC11DNABypassHybrid(M, J_fam, s_max, branch=branch, null_seed=800 + seed)
                m = t2.train_and_eval_wtc11(model, tr_t, va_t, te_t, epochs=epochs, batch_size=256, lr=3e-3, seed=seed)
                by_arm.setdefault(branch, []).append(m)
                print(
                    f"  [{key} s={seed}] {branch:24s}: R2={m['test_r2']:+.4f} r={m['pearson_r']:+.4f} rho={m['spearman_rho']:+.4f} ({m['train_s']:.1f}s)",
                    flush=True,
                )
        out[key] = {
            k: {
                "test_r2_mean": float(np.mean([x["test_r2"] for x in v])),
                "pearson_r_mean": float(np.mean([x["pearson_r"] for x in v])),
                "spearman_rho_mean": float(np.mean([x["spearman_rho"] for x in v])),
                "params": v[0]["params"],
                "seeds": v,
            }
            for k, v in by_arm.items()
        }
    return out


def main():
    torch.set_num_threads(2)
    res_a = run_part_a_track1_gated()
    res_b = run_part_b_wtc11_bypass()
    out_p = Path("followup_gated_and_bypass_results.json")
    out_p.write_text(json.dumps({"part_a_track1_gated": res_a, "part_b_wtc11_bypass": res_b}, indent=2))
    print(f"\nSaved follow-up results to {out_p.resolve()}")


if __name__ == "__main__":
    main()
