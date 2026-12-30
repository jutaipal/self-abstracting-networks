#!/usr/bin/env python3
"""
Experiment 4 — PWM64 Real-Human-TF Cortical Minicolumn Scaling (M1 = 256, M1/K = 4.0, GPU)
               & SNR-Gated 2-Hit Pareto-Frontier Test.

Scales our Track-2 cortical-minicolumn Sleep breakthrough (M1=64, K=16 -> +0.122 R2, 3.60/6 rare)
by 4x in motif diversity and filter width on RTX 3060 GPU:
  - 64 UNIQUE real human PDB crystal TFs drawn verbatim from `TFin3D` `atlas_v03_compact.json`
    (12-bp max-IC cores, calibrated log-odds PWMs, reverse-complement strand invariance).
  - Power-law Zipf motif frequency spectrum on 100-bp DNA sequences (N_tr=4,000, N_va=800, N_te=1,000):
      * 16 Dominant TFs (p = 0.16 -> 0.08)
      * 32 Medium TFs   (p = 0.075 -> 0.032)
      * 16 Rare TFs     (p = 0.028 -> 0.012 — masked under dominant TFs + nonlinear saturation + 12 pairwise interactions!)
  - Strictly de novo 2-layer RC-CNN (`M1 = 256` cortical minicolumns, `M2 = 32`, zero motif priors!).
  - Evaluates Test R^2, 1-bp SNV VEP r (3,000 mutations), Neutral Flank Clutter,
    16-Rare-TF sensitivity (`Rare r` + `Rare/16` recovered >= 35% true delta), and Motif ColSp.

Compares 7 confound-controlled Post-Wake Sleep arms (all starting from IDENTICAL Wake ckpt, 3 seeds):
  1. `wake_plain_adamw`                — continued sober baseline
  2. `wake_enc_fast_static`            — Post-Wake `enc_fast` (1.65:0.35, matched cumulative WD)
  3. `wake_enc_fast_drop_wave`         — Post-Wake `enc_fast` + Waved spatial channel dropout
  4. `wake_enc_fast_physarum_drop`     — Overnight #1 Test R^2 / SNV (aggressive unshielded Proximal Physarum + DropWave)
  5. `wake_enc_fast_sw_2hit_prox_drop` — Overnight #1 Rare (standard `dot > 0` 2-hit + GPU Small-World ConnLap + DropWave)
  6. `wake_enc_fast_snr_2hit_phys_drop`— NEW! SNR-gated 2-hit (`cos(gA_col, gB_col) > 0.35`) + full-strength Physarum + DropWave
  7. `wake_enc_fast_sw_snr_2hit_lat_drop` — NEW Full Synthesis: SNR-2hit Physarum + GPU SW ConnLap + Waved Spatial Lateral Inhibition + DropWave
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ATLAS_PATH = "/home/agy/.gemini/antigravity-cli/scratch/TFin3D/pfmc2/atlas_v03/atlas_v03_compact.json"
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "overnight_results", "pwm64_m256_gpu_results.json")
PI = math.pi
SEQ_LEN = 100
MOTIF_W = 12


def load_64_human_tfs() -> List[dict]:
    """Select 64 distinct human PDB crystal TFs from TFin3D atlas_v03_compact.json."""
    d = json.load(open(ATLAS_PATH))
    seen_tf = set()
    chosen = []
    # Prioritize Tier 1, then Tier 2, then Tier 3 for maximum structural diversity
    entries = sorted(d["entries"], key=lambda e: (e.get("tier", 3), e["motif_id"]))
    for e in entries:
        tf = e["tf"]
        if tf in seen_tf:
            continue
        pfm = np.asarray(e["pfm"], dtype=np.float64)  # [4, W]
        if pfm.shape[0] != 4 or pfm.shape[1] < 6:
            continue
        # Convert to probabilities with pseudocount and extract max-IC 12-bp core (padded with uniform 0.25 if W<12)
        probs = (pfm + 0.5) / (pfm.sum(axis=0, keepdims=True) + 2.0)
        ic = 2.0 + np.sum(probs * np.log2(np.clip(probs, 1e-9, 1.0)), axis=0)
        W = probs.shape[1]
        if W >= MOTIF_W:
            best_s = max(range(W - MOTIF_W + 1), key=lambda s: float(ic[s : s + MOTIF_W].sum()))
            core = probs[:, best_s : best_s + MOTIF_W]
        else:
            core = np.full((4, MOTIF_W), 0.25, dtype=np.float64)
            pad_l = (MOTIF_W - W) // 2
            core[:, pad_l : pad_l + W] = probs
        pwm = np.log2(np.clip(core / 0.25, 1e-6, 1e6))  # [4, 12]
        # Calibrate max score and reasonable binding threshold
        max_sc = float(pwm.max(axis=0).sum())
        if max_sc < 7.0:
            continue
        seen_tf.add(tf)
        chosen.append({
            "tf": tf, "family": e.get("family", ""), "tier": e.get("tier", 3),
            "probs": core.astype(np.float32), "pwm": pwm.astype(np.float32),
            "max_sc": max_sc, "thresh": 0.62 * max_sc,
        })
        if len(chosen) == 64:
            break
    assert len(chosen) == 64
    return chosen


def build_pwm64_ground_truth(tfs: List[dict], seed: int = 1234):
    """Assign Zipf power-law frequencies, signed effects, and 12 pairwise interactions."""
    rng = np.random.default_rng(seed)
    K = len(tfs)
    # Zipf incidence rates: Dominant [0..15]: 0.16..0.08, Mid [16..47]: 0.075..0.032, Rare [48..63]: 0.028..0.012
    freqs = np.zeros(K, dtype=np.float64)
    freqs[:16] = np.linspace(0.16, 0.08, 16)
    freqs[16:48] = np.linspace(0.075, 0.032, 32)
    freqs[48:] = np.linspace(0.028, 0.012, 16)
    signs = rng.choice([-1.0, 1.0], size=K)
    # Rare TFs have real functional magnitude (comparable per-site effect, just rarer!)
    mags = rng.uniform(0.75, 1.35, size=K)
    effects = (signs * mags).astype(np.float32)
    # 12 pairwise cooperative/antagonistic interactions among top 32 TFs
    pairs = []
    for _ in range(12):
        a, b = rng.choice(32, size=2, replace=False)
        pairs.append((int(a), int(b), float(rng.choice([-0.8, 0.9]))))
    return freqs, effects, pairs


def score_sequences_exact(seqs_oh: torch.Tensor, pwms_t: torch.Tensor, thresh_t: torch.Tensor, effects_t: torch.Tensor, pairs) -> torch.Tensor:
    """Exact differentiable-free ground-truth multi-TF expression on GPU [N, 4, L] -> [N]."""
    with torch.no_grad():
        pwms_rc = torch.flip(pwms_t, dims=[1, 2])
        sf = F.conv1d(seqs_oh, pwms_t)      # [N, K, L-11]
        sr = F.conv1d(seqs_oh, pwms_rc)
        # Soft-thresholded occupancy per site (both strands), summed across sequence
        act = F.softplus(2.5 * (sf - thresh_t)) / 2.5 + F.softplus(2.5 * (sr - thresh_t)) / 2.5
        site_sum = torch.tanh(0.45 * act.sum(dim=2))  # [N, K] saturating per-TF binding
        y = site_sum @ effects_t
        for a, b, w in pairs:
            y = y + w * (site_sum[:, a] * site_sum[:, b])
        return y


def sample_pwm64_dataset(tfs, freqs, effects, pairs, n_seqs: int, seed: int, noise_std: float = 0.08):
    rng = np.random.default_rng(seed)
    K = len(tfs)
    seqs = rng.integers(0, 4, size=(n_seqs, SEQ_LEN), dtype=np.int64)
    # Implant TF instances according to Zipf frequencies (both strands)
    for k in range(K):
        probs = tfs[k]["probs"]  # [4, 12]
        cdf = np.cumsum(probs, axis=0)
        hits = np.where(rng.random(n_seqs) < freqs[k])[0]
        for i in hits:
            pos = int(rng.integers(0, SEQ_LEN - MOTIF_W + 1))
            u = rng.random(MOTIF_W)
            bases = (cdf < u[None, :]).sum(axis=0).clip(0, 3)
            if rng.random() < 0.5:
                bases = 3 - bases[::-1]
            seqs[i, pos : pos + MOTIF_W] = bases

    oh = F.one_hot(torch.from_numpy(seqs), 4).permute(0, 2, 1).float().to(DEVICE)
    pwms_t = torch.from_numpy(np.stack([t["pwm"] for t in tfs], axis=0)).to(DEVICE)
    thresh_t = torch.tensor([t["thresh"] for t in tfs], dtype=torch.float32, device=DEVICE)[None, :, None]
    eff_t = torch.from_numpy(effects).to(DEVICE)
    y_clean = score_sequences_exact(oh, pwms_t, thresh_t, eff_t, pairs)
    if noise_std > 0.0:
        g_noise = torch.from_numpy(rng.normal(0.0, noise_std, size=n_seqs).astype(np.float32)).to(DEVICE)
        y_obs = y_clean + g_noise
    else:
        y_obs = y_clean
    return seqs, oh, y_obs, y_clean


def build_probes(tfs, effects, pairs, seed: int = 99999):
    rng = np.random.default_rng(seed)
    pwms_t = torch.from_numpy(np.stack([t["pwm"] for t in tfs], axis=0)).to(DEVICE)
    thresh_t = torch.tensor([t["thresh"] for t in tfs], dtype=torch.float32, device=DEVICE)[None, :, None]
    eff_t = torch.from_numpy(effects).to(DEVICE)

    # 1. Rare-TF intervention probes: 16 rare TFs (indices 48..63) x 24 backgrounds = 384 pairs
    rare_with, rare_without, rare_ids = [], [], []
    for k in range(48, 64):
        probs = tfs[k]["probs"]
        cons = probs.argmax(axis=0)
        for _ in range(24):
            bg = rng.integers(0, 4, size=SEQ_LEN, dtype=np.int64)
            pos = int(rng.integers(5, SEQ_LEN - MOTIF_W - 5))
            sw = bg.copy()
            sw[pos : pos + MOTIF_W] = cons
            rare_without.append(bg); rare_with.append(sw); rare_ids.append(k)
    oh_w = F.one_hot(torch.from_numpy(np.stack(rare_with)), 4).permute(0, 2, 1).float().to(DEVICE)
    oh_wo = F.one_hot(torch.from_numpy(np.stack(rare_without)), 4).permute(0, 2, 1).float().to(DEVICE)
    true_rare_delta = (score_sequences_exact(oh_w, pwms_t, thresh_t, eff_t, pairs) -
                       score_sequences_exact(oh_wo, pwms_t, thresh_t, eff_t, pairs)).cpu().numpy()

    # 2. 1-bp SNV VEP + neutral flank clutter probes: 100 test sequences x 30 random 1-bp SNVs = 3,000 mutations
    base_seqs = rng.integers(0, 4, size=(100, SEQ_LEN), dtype=np.int64)
    # Implant ~3 motifs per base seq so we get both motif-hit SNVs and neutral flank SNVs
    for i in range(100):
        for k in rng.choice(64, size=3, replace=False):
            pos = int(rng.integers(0, SEQ_LEN - MOTIF_W + 1))
            base_seqs[i, pos : pos + MOTIF_W] = tfs[k]["probs"].argmax(axis=0)
    oh_base = F.one_hot(torch.from_numpy(base_seqs), 4).permute(0, 2, 1).float().to(DEVICE)
    y_base = score_sequences_exact(oh_base, pwms_t, thresh_t, eff_t, pairs).cpu().numpy()

    mut_seqs, mut_parent = [], []
    for i in range(100):
        for pos in rng.choice(SEQ_LEN, size=30, replace=False):
            orig = int(base_seqs[i, pos])
            alt = (orig + int(rng.integers(1, 4))) % 4
            ms = base_seqs[i].copy(); ms[pos] = alt
            mut_seqs.append(ms); mut_parent.append(i)
    oh_mut = F.one_hot(torch.from_numpy(np.stack(mut_seqs)), 4).permute(0, 2, 1).float().to(DEVICE)
    y_mut = score_sequences_exact(oh_mut, pwms_t, thresh_t, eff_t, pairs).cpu().numpy()
    true_snv_delta = np.array([y_mut[j] - y_base[mut_parent[j]] for j in range(len(mut_parent))], dtype=np.float64)

    return {
        "oh_rare_w": oh_w, "oh_rare_wo": oh_wo, "rare_ids": rare_ids, "true_rare_delta": true_rare_delta,
        "oh_vep_base": oh_base, "oh_vep_mut": oh_mut, "mut_parent": mut_parent, "true_snv_delta": true_snv_delta,
    }


class DeNovoRCCNN(nn.Module):
    """Exact GPU PyTorch twin of Track-2 de novo 2-layer RC-CNN scaled to M1=256 cortical minicolumns."""

    def __init__(self, M1: int = 256, M2: int = 32):
        super().__init__()
        self.M1 = M1; self.M2 = M2
        self.W1 = nn.Parameter(torch.randn(M1, 4, MOTIF_W) * 0.45)
        self.b1 = nn.Parameter(torch.full((M1,), -1.8))
        self.W2 = nn.Parameter(torch.randn(M2, M1, 9) * (0.12 * math.sqrt(24.0 / M1)))
        self.b2 = nn.Parameter(torch.zeros(M2))
        self.v1 = nn.Parameter(torch.randn(M1) * (0.25 * math.sqrt(24.0 / M1)))
        self.v2 = nn.Parameter(torch.randn(M2) * (0.10 * math.sqrt(16.0 / M2)))
        self.b0 = nn.Parameter(torch.tensor(-0.1))

    def forward(self, x: torch.Tensor, p_drop: float = 0.0, lat_gamma: float = 0.0) -> torch.Tensor:
        w1_rc = torch.flip(self.W1, dims=[1, 2])
        sf = F.conv1d(x, self.W1, self.b1)
        sr = F.conv1d(x, w1_rc, self.b1)
        h1_raw = (F.softplus(3.0 * sf) + F.softplus(3.0 * sr)) / 3.0  # [N, M1, L_out]

        if lat_gamma > 0.0:
            pos_mean = h1_raw.mean(dim=1, keepdim=True)
            h1 = F.relu(h1_raw - lat_gamma * pos_mean)
        else:
            h1 = h1_raw

        if p_drop > 0.0:
            keep = (torch.rand((h1.shape[0], self.M1, 1), device=h1.device) >= p_drop).float()
            h1 = h1 * (keep / (1.0 - p_drop))

        s1 = h1.sum(dim=2)  # [N, M1]
        h2 = torch.tanh(F.conv1d(h1, self.W2, self.b2, padding=4))
        s2 = h2.sum(dim=2)  # [N, M2]
        return self.b0 + s1 @ self.v1 + s2 @ self.v2


@torch.no_grad()
def apply_gpu_prox_physarum(m: DeNovoRCCNN, lam: float, shield_w1: torch.Tensor | None = None, shield_w2: torch.Tensor | None = None):
    if lam <= 0.0:
        return
    # Column-group Zero-Bias Proximal Physarum on W1 [M1, 4, 12]
    norms = torch.linalg.norm(m.W1, dim=1)  # [M1, 12]
    mx = norms.max(dim=1, keepdim=True).values.clamp(min=1e-9)
    g = (norms / mx).pow(1.5)
    thr = lam * (1.0 - 0.85 * g)
    if shield_w1 is not None:
        thr = torch.where(shield_w1, torch.zeros_like(thr), thr)
    scale = (norms - thr).clamp(min=0.0) / norms.clamp(min=1e-12)
    m.W1.mul_(scale.unsqueeze(1))

    # Edge-level Zero-Bias Proximal Physarum on W2 [M2, M1, 9]
    w2a = m.W2.abs()
    mx2 = w2a.amax(dim=(1, 2), keepdim=True).clamp(min=1e-9)
    g2 = (w2a / mx2).pow(1.5)
    thr2 = (0.6 * lam) * (1.0 - 0.85 * g2)
    if shield_w2 is not None:
        thr2 = torch.where(shield_w2, torch.zeros_like(thr2), thr2)
    m.W2.copy_(torch.sign(m.W2) * (w2a - thr2).clamp(min=0.0))


@torch.no_grad()
def apply_gpu_sw_conn_laplacian(m: DeNovoRCCNN, gamma: float):
    """Fast vectorized GPU Small-World RC+Shift Connection Graph-Laplacian on W1 [M1, 4, 12]."""
    if gamma <= 0.0:
        return
    W1 = m.W1; M1 = W1.shape[0]
    cen = W1 - W1.mean(dim=1, keepdim=True)  # [M1, 4, 12]
    cen_flat = F.normalize(cen.reshape(M1, -1), dim=1)  # [M1, 48]

    # Evaluate 6 alignments (rc in {0,1} x delta in {-1,0,1}) vectorized across all M1 x M1 pairs!
    best_cos = torch.full((M1, M1), -2.0, device=W1.device)
    best_t_idx = torch.zeros((M1, M1), dtype=torch.long, device=W1.device)
    trans_list = []
    idx_t = 0
    for rc in (False, True):
        base_w = torch.flip(W1, dims=[1, 2]) if rc else W1
        base_c = torch.flip(cen, dims=[1, 2]) if rc else cen
        for delta in (-1, 0, 1):
            if delta == 0:
                tw, tc = base_w, base_c
            elif delta > 0:
                tw = F.pad(base_w[:, :, :-delta], (delta, 0))
                tc = F.pad(base_c[:, :, :-delta], (delta, 0))
            else:
                tw = F.pad(base_w[:, :, -delta:], (0, -delta))
                tc = F.pad(base_c[:, :, -delta:], (0, -delta))
            trans_list.append(tw)
            tc_flat = F.normalize(tc.reshape(M1, -1), dim=1)
            cs = cen_flat @ tc_flat.T  # [M1, M1]
            better = cs > best_cos
            best_cos = torch.where(better, cs, best_cos)
            best_t_idx = torch.where(better, torch.full_like(best_t_idx, idx_t), best_t_idx)
            idx_t += 1

    # Mask self-loops and opposite readout v1 signs
    same_sign = (m.v1[:, None] * m.v1[None, :]) >= 0.0
    eye = torch.eye(M1, dtype=torch.bool, device=W1.device)
    valid = same_sign & (~eye) & (best_cos > 0.35)
    scores = torch.where(valid, best_cos - 0.35, torch.zeros_like(best_cos))
    top_w, top_j = torch.topk(scores, k=3, dim=1)  # [M1, 3]
    deg = top_w.sum(dim=1, keepdim=True)  # [M1, 1]
    has_nb = (deg.squeeze(1) > 0.0)

    T_stack = torch.stack(trans_list, dim=0)  # [6, M1, 4, 12]
    W_new = W1.clone(); b_new = m.b1.clone()
    if has_nb.any():
        probs = top_w / deg.clamp(min=1e-12)  # [M1, 3]
        avg_w = torch.zeros_like(W1); avg_b = torch.zeros_like(m.b1)
        row_idx = torch.arange(M1, device=W1.device)
        for k in range(3):
            jk = top_j[:, k]
            tk = best_t_idx[row_idx, jk]
            wk = T_stack[tk, jk]  # [M1, 4, 12]
            pk = probs[:, k]
            avg_w += pk[:, None, None] * wk
            avg_b += pk * m.b1[jk]
        g_loc = 0.75 * gamma
        mask_f = has_nb.float()
        W_new = (1.0 - g_loc * mask_f[:, None, None]) * W_new + (g_loc * mask_f[:, None, None]) * avg_w
        b_new = (1.0 - g_loc * mask_f) * b_new + (g_loc * mask_f) * avg_b

    # Small-world aligned expander jump (25% weight)
    rand_j = torch.randint(0, M1, (M1,), device=W1.device)
    row_idx = torch.arange(M1, device=W1.device)
    exp_ok = (rand_j != row_idx) & (m.v1 * m.v1[rand_j] >= 0.0) & (best_cos[row_idx, rand_j] > 0.15)
    if exp_ok.any():
        te = best_t_idx[row_idx, rand_j]
        we = T_stack[te, rand_j]
        g_e = 0.25 * gamma
        ef = exp_ok.float()
        W_new = (1.0 - g_e * ef[:, None, None]) * W_new + (g_e * ef[:, None, None]) * we
        b_new = (1.0 - g_e * ef) * b_new + (g_e * ef) * m.b1[rand_j]

    m.W1.copy_(W_new); m.b1.copy_(b_new)


def compute_twohalf_shields_gpu(m: DeNovoRCCNN, x_tr: torch.Tensor, y_tr: torch.Tensor, cos_thresh: float = 0.0):
    """Full-dataset disjoint-half 2-hit confirmation masks on GPU!
       cos_thresh = 0.0  -> standard 2-hit (`dot(gA_col, gB_col) > 0`)
       cos_thresh = 0.35 -> SNR-gated 2-hit (`cos(gA_col, gB_col) > 0.35`, pruning 77% of random flank noise!)."""
    n = x_tr.shape[0]
    perm = torch.randperm(n, device=DEVICE)
    mid = n // 2
    ia, ib = perm[:mid], perm[mid:]

    m.zero_grad(set_to_none=True)
    # Chunked exact gradient accumulation over half A & B to keep VRAM tiny
    def half_grad(idx):
        m.zero_grad(set_to_none=True)
        n_h = len(idx)
        for st in range(0, n_h, 512):
            sub = idx[st : st + 512]
            loss = F.mse_loss(m(x_tr[sub]), y_tr[sub], reduction="sum") / float(n_h)
            loss.backward()
        return m.W1.grad.detach().clone(), m.W2.grad.detach().clone()

    gA1, gA2 = half_grad(ia)
    gB1, gB2 = half_grad(ib)
    m.zero_grad(set_to_none=True)

    dot1 = (gA1 * gB1).sum(dim=1)  # [M1, 12]
    if cos_thresh > 0.0:
        nA = torch.linalg.norm(gA1, dim=1).clamp(min=1e-12)
        nB = torch.linalg.norm(gB1, dim=1).clamp(min=1e-12)
        cos1 = dot1 / (nA * nB)
        shield_w1 = cos1 > cos_thresh
    else:
        shield_w1 = dot1 > 0.0

    # W2: edge-level 2-hit confirmation (with SNR magnitude margin if cos_thresh > 0)
    prod2 = gA2 * gB2
    if cos_thresh > 0.0:
        med2 = prod2.abs().median()
        shield_w2 = prod2 > (0.5 * med2)
    else:
        shield_w2 = prod2 > 0.0
    return shield_w1, shield_w2


def evaluate_pwm64(m: DeNovoRCCNN, oh_te: torch.Tensor, y_te: torch.Tensor, probes: dict) -> dict:
    m.eval()
    with torch.no_grad():
        def pred_batched(x):
            outs = [m(x[st : st + 512]) for st in range(0, x.shape[0], 512)]
            return torch.cat(outs, dim=0).cpu().numpy().astype(np.float64)

        pte = pred_batched(oh_te)
        yte = y_te.cpu().numpy().astype(np.float64)
        r2 = 1.0 - float(np.mean((pte - yte) ** 2)) / (float(np.var(yte)) + 1e-12)

        # Rare 16 TFs
        pw = pred_batched(probes["oh_rare_w"])
        pwo = pred_batched(probes["oh_rare_wo"])
        p_rare = pw - pwo
        t_rare = probes["true_rare_delta"]
        rare_r = float(np.corrcoef(p_rare, t_rare)[0, 1]) if np.std(p_rare) > 1e-9 else 0.0
        rare_ids = np.asarray(probes["rare_ids"])
        n_found = 0
        for k in range(48, 64):
            mask = rare_ids == k
            mt = float(np.mean(t_rare[mask])); mp_v = float(np.mean(p_rare[mask]))
            if abs(mt) > 1e-6 and (mp_v / mt) >= 0.35:
                n_found += 1

        # 1-bp SNV VEP & Neutral Flank Clutter
        pb = pred_batched(probes["oh_vep_base"])
        pm = pred_batched(probes["oh_vep_mut"])
        p_snv = np.array([pm[j] - pb[probes["mut_parent"][j]] for j in range(len(probes["mut_parent"]))], dtype=np.float64)
        t_snv = probes["true_snv_delta"]
        snv_r = float(np.corrcoef(p_snv, t_snv)[0, 1]) if np.std(p_snv) > 1e-9 else 0.0
        neut = np.abs(t_snv) < 0.01
        clutter = float(np.sqrt(np.mean(p_snv[neut] ** 2))) if np.any(neut) else 0.0

        norms = torch.linalg.norm(m.W1, dim=1)
        mx = norms.max(dim=1, keepdim=True).values.clamp(min=1e-9)
        col_sp = float((norms < 0.08 * mx).float().mean().item())

    return {
        "test_r2": round(r2, 4), "snv_r": round(snv_r, 4), "flank_clutter": round(clutter, 4),
        "rare_r": round(rare_r, 4), "rare_found_16": n_found, "motif_col_sparsity": round(col_sp, 4),
    }


def main():
    t_all = time.time()
    tfs = load_64_human_tfs()
    freqs, effects, pairs = build_pwm64_ground_truth(tfs, seed=1234)
    probes = build_probes(tfs, effects, pairs, seed=99999)
    print(f"[PWM64 Real Human TFin3D] 64 unique TFs loaded (16 dom / 32 mid / 16 rare), M1=256 cortical minicolumns, device={DEVICE}", flush=True)

    ARMS = [
        "wake_plain_adamw",
        "wake_enc_fast_static",
        "wake_enc_fast_drop_wave",
        "wake_enc_fast_physarum_drop",
        "wake_enc_fast_sw_2hit_prox_drop",
        "wake_enc_fast_snr_2hit_phys_drop",
        "wake_enc_fast_sw_snr_2hit_lat_drop",
    ]
    by_arm: Dict[str, List[dict]] = {a: [] for a in ARMS}
    wake_logs = []

    for s_idx in range(3):
        seed = 2000 + s_idx * 137
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        _, oh_tr, y_tr, _ = sample_pwm64_dataset(tfs, freqs, effects, pairs, 4000, seed=seed, noise_std=0.08)
        _, oh_va, _, y_va = sample_pwm64_dataset(tfs, freqs, effects, pairs, 800, seed=seed + 30000, noise_std=0.0)
        _, oh_te, _, y_te = sample_pwm64_dataset(tfs, freqs, effects, pairs, 1000, seed=seed + 50000, noise_std=0.0)

        # Phase 1: Identical Sober Wake (75 epochs, AdamW lr=0.015, bs=256)
        m_wake = DeNovoRCCNN(M1=256, M2=32).to(DEVICE)
        opt_w = torch.optim.AdamW([
            {"params": [m_wake.W1], "weight_decay": 0.005},
            {"params": [m_wake.W2], "weight_decay": 0.008},
            {"params": [m_wake.v1, m_wake.v2], "weight_decay": 0.004},
            {"params": [m_wake.b1, m_wake.b2, m_wake.b0], "weight_decay": 0.0},
        ], lr=0.015)
        for ep in range(75):
            perm = torch.randperm(4000, device=DEVICE)
            for st in range(0, 4000, 256):
                idx = perm[st : st + 256]
                opt_w.zero_grad()
                loss = F.mse_loss(m_wake(oh_tr[idx]), y_tr[idx])
                loss.backward()
                opt_w.step()
        wake_m = evaluate_pwm64(m_wake, oh_te, y_te, probes)
        with torch.no_grad():
            tr_p = torch.cat([m_wake(oh_tr[i:i+512]) for i in range(0, 4000, 512)])
            tr_r2 = 1.0 - float(F.mse_loss(tr_p, y_tr).item()) / (float(torch.var(y_tr).item()) + 1e-12)
        wake_ckpt = {k: v.detach().clone() for k, v in m_wake.state_dict().items()}
        wake_logs.append({"seed_idx": s_idx, "wake_tr_r2": round(tr_r2, 4), **wake_m})
        print(f"[Seed {s_idx} Wake ep75] tr_R2={tr_r2:+.4f}, te_R2={wake_m['test_r2']:+.4f}, SNV={wake_m['snv_r']:+.4f}, Rare/16={wake_m['rare_found_16']}", flush=True)

        # Phase 2: 75-epoch Post-Wake Sleep -> Sober across all 7 arms
        sleep_ep = 75
        for arm in ARMS:
            torch.manual_seed(seed + 777)
            m = DeNovoRCCNN(M1=256, M2=32).to(DEVICE)
            m.load_state_dict({k: v.clone() for k, v in wake_ckpt.items()})
            use_enc = arm != "wake_plain_adamw"
            lre, lrd = (0.010 * 1.65, 0.010 * 0.35) if use_enc else (0.010, 0.010)
            wde_m, wdd_m = (1.0 / 1.65, 1.0 / 0.35) if use_enc else (1.0, 1.0)
            opt = torch.optim.AdamW([
                {"params": [m.W1], "lr": lre, "weight_decay": 0.005 * wde_m},
                {"params": [m.b1], "lr": lre, "weight_decay": 0.0},
                {"params": [m.W2], "lr": lrd, "weight_decay": 0.008 * wdd_m},
                {"params": [m.v1, m.v2], "lr": lrd, "weight_decay": 0.004 * wdd_m},
                {"params": [m.b2, m.b0], "lr": lrd, "weight_decay": 0.0},
            ])

            use_drop = arm in ("wake_enc_fast_drop_wave", "wake_enc_fast_physarum_drop",
                               "wake_enc_fast_sw_2hit_prox_drop", "wake_enc_fast_snr_2hit_phys_drop",
                               "wake_enc_fast_sw_snr_2hit_lat_drop")
            use_phys = (arm == "wake_enc_fast_physarum_drop")
            use_std_2hit = (arm == "wake_enc_fast_sw_2hit_prox_drop")
            use_snr_2hit = arm in ("wake_enc_fast_snr_2hit_phys_drop", "wake_enc_fast_sw_snr_2hit_lat_drop")
            use_sw = arm in ("wake_enc_fast_sw_2hit_prox_drop", "wake_enc_fast_sw_snr_2hit_lat_drop")
            use_lat = (arm == "wake_enc_fast_sw_snr_2hit_lat_drop")

            for ep in range(sleep_ep):
                frac = ep / max(1.0, float(sleep_ep - 1))
                sober = frac >= 0.75
                u = (frac / 0.75) if not sober else 1.0
                env = max(0.0, 1.0 - u * u) if not sober else 0.0
                wave = (env * (math.sin(u * 4.0 * PI) ** 2)) if not sober else 0.0
                p_drop = (0.48 * wave) if use_drop else 0.0
                lat_g = (1.35 * wave) if use_lat else 0.0

                perm = torch.randperm(4000, device=DEVICE)
                for st in range(0, 4000, 256):
                    idx = perm[st : st + 256]
                    opt.zero_grad()
                    loss = F.mse_loss(m(oh_tr[idx], p_drop=p_drop, lat_gamma=lat_g), y_tr[idx])
                    loss.backward()
                    opt.step()

                if wave > 0.0:
                    if use_phys:
                        apply_gpu_prox_physarum(m, lam=0.075 * wave)
                    elif use_std_2hit and (ep % 2 == 0):
                        sw1, sw2 = compute_twohalf_shields_gpu(m, oh_tr, y_tr, cos_thresh=0.0)
                        apply_gpu_prox_physarum(m, lam=0.080 * wave, shield_w1=sw1, shield_w2=sw2)
                    elif use_snr_2hit and (ep % 2 == 0):
                        sw1, sw2 = compute_twohalf_shields_gpu(m, oh_tr, y_tr, cos_thresh=0.35)
                        apply_gpu_prox_physarum(m, lam=0.095 * wave, shield_w1=sw1, shield_w2=sw2)
                    if use_sw:
                        apply_gpu_sw_conn_laplacian(m, gamma=0.045 * wave)

            res = evaluate_pwm64(m, oh_te, y_te, probes)
            by_arm[arm].append({"seed_idx": s_idx, **res})

    print("\n================ PWM64 (64 REAL HUMAN TFs, M1=256, 3 SEEDS) ================", flush=True)
    summary = {}
    for arm in ARMS:
        rows = by_arm[arm]
        def mstd(k):
            vs = [r[k] for r in rows]
            mu = sum(vs) / len(vs)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vs) / len(vs))
            return mu, sd
        r2m, r2s = mstd("test_r2"); snvm, _ = mstd("snv_r"); clm, _ = mstd("flank_clutter")
        rrm, _ = mstd("rare_r"); rfm, _ = mstd("rare_found_16"); spm, _ = mstd("motif_col_sparsity")
        summary[arm] = {
            "test_r2": round(r2m, 4), "test_r2_std": round(r2s, 4), "snv_r": round(snvm, 4),
            "flank_clutter": round(clm, 4), "rare_r": round(rrm, 4), "rare_found_16": round(rfm, 2),
            "motif_col_sparsity": round(spm, 4),
        }
        print(
            f"{arm:35s} | R2={r2m:+.4f}±{r2s:.3f} | SNV={snvm:+.4f} | Clut={clm:.4f} | "
            f"Rare_r={rrm:+.4f} | Rare/16={rfm:.2f} | ColSp={spm:.3f}",
            flush=True,
        )

    with open(OUT_PATH, "w") as f:
        json.dump({"wake_logs": wake_logs, "summary": summary, "per_seed": by_arm, "elapsed_s": round(time.time() - t_all, 1)}, f, indent=2)
    print(f"\nSaved -> {OUT_PATH} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
