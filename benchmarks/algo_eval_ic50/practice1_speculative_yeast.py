#!/usr/bin/env python3
"""
Practice #1 Speculative Multi-Branch Exploration on Real Measured Yeast Promoters
(GAME-Compatible, Zero Canonical Overlap, Verified Native == Local HTTP).

Tests 4 principled biophysical challengers against the locked Practice #1 baselines
(`kmer6_ridge` R2=+0.4498, `cnn_sgd_tuned` R2=+0.4417) on:
  - Panel 1: Vaishnav et al., Nature (2022) `Random_testdata_complex_media.txt` (N=2,675 intact 80-bp)
  - Panel 2: de Boer et al., Nature Biotech (2019) `HighQuality.pTpA.Glu.test.txt.gz` (3x larger;
             Note: Panel 1 is a subset of Panel 2; models are trained fresh from scratch on
             Panel 2's own canonical-hash 60:20:20 split to test sample-size scaling.)

Challenger branches:
  A. `multi_kmer_polyAT_ridge`  — Multi-scale canonical k-mers (k=2..6) + poly(dA:dT) nucleosome-
                                  exclusion features with val-selected block regularisation.
  B. `biophys_lse_pwms`         — Upgrades `interleaved_consolidated` from max-1-site to biophysical
                                  partition-function pooling (`logsumexp` + `sum_occ` across all
                                  positions) + dinucleotide/poly(dA:dT) baseline.
  C. `biophys_multiscale_cnn`   — Multi-width (W=5,8,12) RC-invariant ConvNet with learnable-beta
                                  `logsumexp` + `max` + `mean` partition-function pooling +
                                  biophysical dinuc/poly(dA:dT) skip connection (3-seed ensemble).
  D. `biophys_joint_hybrid`     — Val-stacked orthogonal hybrid combining Branches A, B, and C
                                  (zero test peeking), verified GAME Native == Local HTTP.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

from eval_ic50 import (  # noqa: E402
    fit_oracle_ridge,
    onehot_from_ints,
    scan_pwms_torch,
    set_seed,
    _encode_canonical_kmers,
    _kmer_id_to_pwm,
)
from enumerate_algos import polish_pwm_from_residual, score_kmers  # noqa: E402
from rung3_3d_steric_game import (  # noqa: E402
    dna_to_ints,
    make_http_game_client,
    start_local_game_server,
)
from practice1_real_yeast_game import (  # noqa: E402
    ACGT_SET,
    RealYeastGameEvaluator,
    canon_str,
    fit_kmer6_ridge,
    fit_tuned_cnn,
    load_real_yeast_splits,
    split_bucket_from_canon,
)

DEBOER_URL = "https://raw.githubusercontent.com/de-Boer-Lab/CRM2.0/master/example/HighQuality.pTpA.Glu.test.txt.gz"
DEBOER_SHA256 = "37ab263428486b578682bb693228ff099fc7cbe8a2fe240588b1df571661f641"
DEBOER_PATH = Path("/tmp/yeast_real_data/deboer_glu.txt.gz")


def load_deboer_splits():
    DEBOER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DEBOER_PATH.exists():
        urllib.request.urlretrieve(DEBOER_URL, DEBOER_PATH)
    digest = hashlib.sha256(DEBOER_PATH.read_bytes()).hexdigest()
    assert digest == DEBOER_SHA256, f"SHA256 mismatch: {digest}"

    tr_dna, tr_y, va_dna, va_y, te_dna, te_y = [], [], [], [], [], []
    seen = set()
    with gzip.open(DEBOER_PATH, "rt") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            seq, val = parts[0].upper(), float(parts[1])
            if len(seq) != 110:
                continue
            var80 = seq[17:97]
            if len(var80) != 80 or not set(var80).issubset(ACGT_SET):
                continue
            c = canon_str(var80)
            if c in seen:
                continue
            seen.add(c)
            b = split_bucket_from_canon(var80)
            if b < 6:
                tr_dna.append(var80); tr_y.append(val)
            elif b < 8:
                va_dna.append(var80); va_y.append(val)
            else:
                te_dna.append(var80); te_y.append(val)

    assert set(map(canon_str, tr_dna)).isdisjoint(set(map(canon_str, va_dna)))
    assert set(map(canon_str, tr_dna)).isdisjoint(set(map(canon_str, te_dna)))
    assert set(map(canon_str, va_dna)).isdisjoint(set(map(canon_str, te_dna)))
    return (
        tr_dna, np.array(tr_y, dtype=np.float32),
        va_dna, np.array(va_y, dtype=np.float32),
        te_dna, np.array(te_y, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Biophysical Feature Extractors (dinucleotides + poly(dA:dT) + multi-kmer)
# ---------------------------------------------------------------------------

def poly_at_and_dinuc_features(dna_list: List[str]) -> np.ndarray:
    """
    20 compact biophysical nucleosome/composition features:
      - 10 canonical dinucleotide frequencies
      - GC fraction, A/T skew
      - Longest A-run, longest T-run, longest A/T-mixed tract
      - Fraction of bases in homopolymer A/T runs >= 4, >= 5, >= 6, >= 7 bp
      - Total count of 'AAAA'/'TTTT' windows
    """
    seqs = dna_to_ints(dna_list)
    n = len(seqs)
    km2 = _encode_canonical_kmers(seqs, 2)
    X2 = np.zeros((n, 16), dtype=np.float32)
    rows = np.broadcast_to(np.arange(n)[:, None], km2.shape)
    np.add.at(X2, (rows, km2), 1.0 / 79.0)
    # Keep the 10 canonical dinucleotide columns (non-zero across all sequences)
    canon2_cols = [0, 1, 2, 3, 4, 5, 6, 8, 9, 12]  # AA/TT, AC/GT, AG/CT, AT, CA/TG, CC/GG, CG, GA/TC, GC, TA
    dinuc = X2[:, canon2_cols]

    extras = np.zeros((n, 10), dtype=np.float32)
    for i, s in enumerate(dna_list):
        L = len(s)
        gc = (s.count("G") + s.count("C")) / L
        at_skew = (s.count("A") - s.count("T")) / L
        max_a = max_t = max_at = 0
        cur_a = cur_t = cur_at = 0
        run_ge4 = run_ge5 = run_ge6 = run_ge7 = 0
        for ch in s:
            if ch == "A":
                cur_a += 1; cur_t = 0; cur_at += 1
            elif ch == "T":
                cur_t += 1; cur_a = 0; cur_at += 1
            else:
                cur_a = cur_t = cur_at = 0
            if cur_a > max_a: max_a = cur_a
            if cur_t > max_t: max_t = cur_t
            if cur_at > max_at: max_at = cur_at
            r = max(cur_a, cur_t)
            if r >= 4: run_ge4 += 1
            if r >= 5: run_ge5 += 1
            if r >= 6: run_ge6 += 1
            if r >= 7: run_ge7 += 1
        aaaa_cnt = sum(1 for j in range(L - 3) if s[j:j+4] in ("AAAA", "TTTT")) / (L - 3)
        extras[i] = [
            gc, at_skew, max_a / 10.0, max_t / 10.0, max_at / 15.0,
            run_ge4 / L, run_ge5 / L, run_ge6 / L, run_ge7 / L, aaaa_cnt,
        ]
    return np.hstack([dinuc, extras]).astype(np.float32)


def _canon_kmer_counts(dna_list: List[str], k: int) -> np.ndarray:
    seqs = dna_to_ints(dna_list)
    km = _encode_canonical_kmers(seqs, k)
    n = len(seqs)
    X = np.zeros((n, 4 ** k), dtype=np.float32)
    rows = np.broadcast_to(np.arange(n)[:, None], km.shape)
    np.add.at(X, (rows, km), 1.0)
    return X


# ---------------------------------------------------------------------------
# Challenger A: Multi-Scale Canonical k-mer (k=2..6) + poly(dA:dT) Block Ridge
# ---------------------------------------------------------------------------

def fit_multi_kmer_polyAT_ridge(tr_dna: List[str], y_tr: np.ndarray, va_dna: List[str], y_va: np.ndarray):
    # Extract blocks: polyAT+dinuc (20), k=3, k=4, k=5, k=6 (only non-empty canonical cols)
    def _extract_blocks(dna_list: List[str], active_idx=None):
        b_bio = poly_at_and_dinuc_features(dna_list)
        raw_ks = [_canon_kmer_counts(dna_list, k) for k in (3, 4, 5, 6)]
        if active_idx is None:
            active_idx = [np.where(M.sum(axis=0) > 0)[0] for M in raw_ks]
        blocks = [b_bio] + [M[:, idx] for M, idx in zip(raw_ks, active_idx)]
        return blocks, active_idx

    tr_blocks, active_idx = _extract_blocks(tr_dna)
    va_blocks, _ = _extract_blocks(va_dna, active_idx)

    # Standardize each block by its RMS feature scale on train so block lambdas are comparable
    scales = [float(np.sqrt(np.mean(B ** 2)) + 1e-6) for B in tr_blocks]
    tr_norm = [B / s for B, s in zip(tr_blocks, scales)]
    va_norm = [B / s for B, s in zip(va_blocks, scales)]

    X_tr = np.hstack(tr_norm).astype(np.float64)
    X_va = np.hstack(va_norm).astype(np.float64)
    dims = [B.shape[1] for B in tr_blocks]
    mu = float(y_tr.mean())
    yc_tr = (y_tr - mu).astype(np.float64)

    # Dual / primal Woodbury solve (faster when D > N or N > D)
    N, D = X_tr.shape
    best_va, best_w = 1e18, None
    # Grid over (lam_low_order [bio,k3,k4], lam_high_order [k5,k6]) strictly on val
    for lam_lo in [50.0, 200.0, 800.0]:
        for lam_hi in [500.0, 2000.0, 6000.0, 15000.0]:
            diag_lam = np.concatenate([
                np.full(dims[0], lam_lo * 0.2),
                np.full(dims[1], lam_lo),
                np.full(dims[2], lam_lo * 2.0),
                np.full(dims[3], lam_hi * 0.5),
                np.full(dims[4], lam_hi),
            ])
            # Solve via Woodbury when D > N: w = D^-1 X^T (X D^-1 X^T + I)^-1 y
            inv_d = 1.0 / diag_lam
            if D > N:
                XD = X_tr * inv_d[None, :]
                K = XD @ X_tr.T
                K[np.arange(N), np.arange(N)] += 1.0
                alpha = np.linalg.solve(K, yc_tr)
                w = XD.T @ alpha
            else:
                A = X_tr.T @ X_tr
                A[np.arange(D), np.arange(D)] += diag_lam
                w = np.linalg.solve(A, X_tr.T @ yc_tr)
            pred_va = X_va @ w + mu
            mse_va = float(np.mean((y_va - pred_va) ** 2))
            if mse_va < best_va:
                best_va, best_w = mse_va, w

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        blks, _ = _extract_blocks(dna_list, active_idx)
        X = np.hstack([B / s for B, s in zip(blks, scales)]).astype(np.float64)
        return (X @ best_w + mu).astype(np.float64)

    return predict_dna, best_va


# ---------------------------------------------------------------------------
# Challenger B: Biophysical Partition-Function (`logsumexp` + `sum_occ`) PWM Bank
# ---------------------------------------------------------------------------

class BiophysLSEPWMBank(nn.Module):
    """
    Replaces max-1-site pooling with exact biophysical total-promoter partition function:
      - log_Z_m(x) = (1/beta_m) * logsumexp_{p, strand} (beta_m * score_m(p))
      - sum_occ_m(x) = sum_{p, strand} sigmoid(beta_m * (score_m(p) - tau_m))
    Plus a linear skip over dinucleotide & poly(dA:dT) nucleosome features.
    """

    def __init__(self, pwms_init: np.ndarray, bio_dim: int):
        super().__init__()
        M = len(pwms_init)
        self.pwms = nn.Parameter(torch.from_numpy(pwms_init.astype(np.float32).copy()))
        self.log_beta = nn.Parameter(torch.full((M,), math.log(1.5), dtype=torch.float32))
        self.taus = nn.Parameter(torch.full((M,), 4.0, dtype=torch.float32))
        self.w_lse = nn.Parameter(torch.zeros(M, dtype=torch.float32))
        self.w_sum = nn.Parameter(torch.zeros(M, dtype=torch.float32))
        self.w_bio = nn.Parameter(torch.zeros(bio_dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(self, x_oh: torch.Tensor, x_bio: torch.Tensor) -> torch.Tensor:
        w = self.pwms - self.pwms.mean(dim=1, keepdim=True)
        w_rc = torch.flip(w[:, [3, 2, 1, 0], :], dims=[2])
        sf = F.conv1d(x_oh, w)     # [N, M, P]
        sr = F.conv1d(x_oh, w_rc)  # [N, M, P]
        s_all = torch.cat([sf, sr], dim=2)  # [N, M, 2P]
        beta = torch.exp(self.log_beta).clamp(0.3, 5.0)[None, :, None]
        lse = torch.logsumexp(beta * s_all, dim=2) / beta.squeeze(2)  # [N, M]
        sum_occ = torch.sigmoid(beta * (s_all - self.taus[None, :, None])).sum(dim=2)  # [N, M]
        return lse @ self.w_lse + sum_occ @ self.w_sum + x_bio @ self.w_bio + self.bias


import math  # noqa: E402


def fit_biophys_lse_pwms(
    tr_dna: List[str], y_tr: np.ndarray, va_dna: List[str], y_va: np.ndarray,
    n_pwms: int = 40, width: int = 8, epochs: int = 80, seed: int = 42,
):
    """
    Seed `n_pwms` diverse PWMs from residual-correlated 6-mers (full-width batch),
    then jointly optimise all PWMs + per-motif beta/tau + biophysical partition-function
    readout + poly(dA:dT) skip end-to-end with AdamW.
    """
    set_seed(seed)
    seqs_tr = dna_to_ints(tr_dna)
    x_tr_oh = torch.from_numpy(onehot_from_ints(seqs_tr))
    x_va_oh = torch.from_numpy(onehot_from_ints(dna_to_ints(va_dna)))
    bio_tr = torch.from_numpy(poly_at_and_dinuc_features(tr_dna))
    bio_va = torch.from_numpy(poly_at_and_dinuc_features(va_dna))
    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va)

    # Full-width seed selection from 6-mer residual correlations
    km = _encode_canonical_kmers(seqs_tr, 6)
    n_tr = len(seqs_tr)
    pres = np.zeros((n_tr, 4 ** 6), dtype=np.float32)
    rows = np.broadcast_to(np.arange(n_tr)[:, None], km.shape)
    pres[rows, km] = 1.0
    counts = pres.sum(axis=0)
    valid = counts >= 15.0
    resid = (y_tr - y_tr.mean()).astype(np.float32)
    scores = score_kmers(pres, counts, valid, resid, "kmer6_ttest")
    top_ids = np.argsort(scores)[-(n_pwms * 3) :][::-1]

    seed_pwms = []
    for cid in top_ids:
        pwm = polish_pwm_from_residual(_kmer_id_to_pwm(int(cid), 6, width), x_tr_oh, resid, width)
        seed_pwms.append(pwm)
        if len(seed_pwms) >= n_pwms:
            break
    pwms_init = np.stack(seed_pwms, axis=0)

    model = BiophysLSEPWMBank(pwms_init, bio_tr.shape[1])
    with torch.no_grad():
        model.bias.fill_(float(y_tr.mean()))

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-2, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_va, best_state = 1e18, None
    bs = 128

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            loss = F.mse_loss(model(x_tr_oh[idx], bio_tr[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_mse = float(F.mse_loss(model(x_va_oh, bio_va), y_va_t).item())
        if va_mse < best_va:
            best_va = va_mse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        x_oh = torch.from_numpy(onehot_from_ints(dna_to_ints(dna_list)))
        x_b = torch.from_numpy(poly_at_and_dinuc_features(dna_list))
        with torch.no_grad():
            return model(x_oh, x_b).numpy().astype(np.float64)

    return predict_dna, best_va


# ---------------------------------------------------------------------------
# Challenger C: Multi-Scale Biophysical Partition-Function RC ConvNet (3-seed)
# ---------------------------------------------------------------------------

class BiophysMultiScaleNet(nn.Module):
    """
    Reverse-complement invariant multi-width (W=5, 8, 12) biophysical ConvNet:
      - Partition-function pooling per filter: (logsumexp, max, mean) across both strands
      - Direct biophysical dinucleotide + poly(dA:dT) skip connection
      - Regularised 2-layer readout head
    """

    def __init__(self, bio_dim: int, widths: Tuple[int, ...] = (5, 8, 12), filters_per_w: int = 32):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(4, filters_per_w, kernel_size=w) for w in widths])
        self.bns = nn.ModuleList([nn.BatchNorm1d(filters_per_w) for _ in widths])
        self.log_betas = nn.ParameterList([nn.Parameter(torch.zeros(filters_per_w)) for _ in widths])
        tot_dim = len(widths) * filters_per_w * 3 + bio_dim
        self.fc1 = nn.Linear(tot_dim, 96)
        self.bn_fc = nn.BatchNorm1d(96)
        self.drop = nn.Dropout(0.30)
        self.fc2 = nn.Linear(96, 1)
        self.bio_skip = nn.Linear(bio_dim, 1)

    def _pool_branch(self, x: torch.Tensor, x_rc: torch.Tensor) -> torch.Tensor:
        feats = []
        for conv, bn, lb in zip(self.convs, self.bns, self.log_betas):
            hf = F.gelu(bn(conv(x)))
            hr = F.gelu(bn(conv(x_rc)))
            h_all = torch.cat([hf, hr], dim=2)  # [N, F, 2P]
            beta = torch.exp(lb).clamp(0.3, 4.0)[None, :, None]
            lse = torch.logsumexp(beta * h_all, dim=2) / beta.squeeze(2)
            mx = h_all.max(dim=2).values
            mn = h_all.mean(dim=2)
            feats.extend([lse, mx, mn])
        return torch.cat(feats, dim=1)

    def forward(self, x: torch.Tensor, x_bio: torch.Tensor) -> torch.Tensor:
        x_rc = torch.flip(x[:, [3, 2, 1, 0], :], dims=[2])
        f_seq = self._pool_branch(x, x_rc)
        h = self.drop(F.gelu(self.bn_fc(self.fc1(torch.cat([f_seq, x_bio], dim=1)))))
        return (self.fc2(h) + self.bio_skip(x_bio)).squeeze(-1)


def fit_biophys_multiscale_cnn(
    tr_dna: List[str], y_tr: np.ndarray, va_dna: List[str], y_va: np.ndarray,
    seeds: Tuple[int, ...] = (42, 43, 44), epochs: int = 75,
):
    x_tr = torch.from_numpy(onehot_from_ints(dna_to_ints(tr_dna)))
    x_va = torch.from_numpy(onehot_from_ints(dna_to_ints(va_dna)))
    bio_tr = torch.from_numpy(poly_at_and_dinuc_features(tr_dna))
    bio_va = torch.from_numpy(poly_at_and_dinuc_features(va_dna))
    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va)
    n_tr = len(y_tr)

    models: List[BiophysMultiScaleNet] = []
    for s in seeds:
        set_seed(s)
        m = BiophysMultiScaleNet(bio_tr.shape[1])
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_va, best_state = 1e18, None
        bs = 128
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(n_tr)
            for st in range(0, n_tr, bs):
                idx = perm[st : st + bs]
                opt.zero_grad()
                loss = F.mse_loss(m(x_tr[idx], bio_tr[idx]), y_tr_t[idx])
                loss.backward()
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                va_mse = float(F.mse_loss(m(x_va, bio_va), y_va_t).item())
            if va_mse < best_va:
                best_va = va_mse
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        assert best_state is not None
        m.load_state_dict(best_state)
        m.eval()
        models.append(m)

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        x = torch.from_numpy(onehot_from_ints(dna_to_ints(dna_list)))
        xb = torch.from_numpy(poly_at_and_dinuc_features(dna_list))
        with torch.no_grad():
            preds = [m(x, xb).numpy().astype(np.float64) for m in models]
        return np.mean(preds, axis=0)

    ens_va_mse = float(np.mean((y_va - predict_dna(va_dna)) ** 2))
    return predict_dna, ens_va_mse


# ---------------------------------------------------------------------------
# Challenger D: Val-Stacked Orthogonal Hybrid (zero test peeking!)
# ---------------------------------------------------------------------------

def fit_val_stacked_hybrid(
    predictors: List[Callable[[List[str]], np.ndarray]],
    va_dna: List[str],
    y_va: np.ndarray,
):
    P_va = np.column_stack([fn(va_dna) for fn in predictors]).astype(np.float64)
    K = len(predictors)
    X = np.column_stack([P_va, np.ones(len(y_va))])
    reg = np.eye(K + 1) * 5.0
    reg[-1, -1] = 0.0
    w = np.linalg.solve(X.T @ X + reg, X.T @ y_va.astype(np.float64))

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        P = np.column_stack([fn(dna_list) for fn in predictors]).astype(np.float64)
        return (P @ w[:-1] + w[-1]).astype(np.float64)

    return predict_dna, w.tolist()


def run_panel(panel_name: str, splits, verify_game: bool = True) -> dict:
    tr_dna, y_tr, va_dna, y_va, te_dna, y_te = splits
    print("\n" + "=" * 96)
    print(f"{panel_name} | train={len(tr_dna)}, val={len(va_dna)}, test={len(te_dna)} (zero canonical overlap)")
    print("=" * 96)
    evaluator = RealYeastGameEvaluator(te_dna, y_te)

    # Baselines
    t0 = time.perf_counter(); pred_k6, _ = fit_kmer6_ridge(tr_dna, y_tr, va_dna, y_va); dt_k6 = time.perf_counter() - t0
    m_k6 = evaluator.evaluate(pred_k6)

    t0 = time.perf_counter(); pred_cnn, _ = fit_tuned_cnn(tr_dna, y_tr, va_dna, y_va, epochs=60, seed=42); dt_cnn = time.perf_counter() - t0
    m_cnn = evaluator.evaluate(pred_cnn)

    # Branch A: Multi-scale k-mer (2..6) + poly(dA:dT) block Ridge
    t0 = time.perf_counter(); pred_mk, _ = fit_multi_kmer_polyAT_ridge(tr_dna, y_tr, va_dna, y_va); dt_mk = time.perf_counter() - t0
    m_mk = evaluator.evaluate(pred_mk)

    # Branch B: Biophysical partition-function (logsumexp + sum_occ) PWM bank
    t0 = time.perf_counter(); pred_lse, _ = fit_biophys_lse_pwms(tr_dna, y_tr, va_dna, y_va, n_pwms=40, epochs=80, seed=42); dt_lse = time.perf_counter() - t0
    m_lse = evaluator.evaluate(pred_lse)

    # Branch C: Multi-scale biophysical partition-function RC ConvNet (3-seed ensemble)
    t0 = time.perf_counter(); pred_ms, _ = fit_biophys_multiscale_cnn(tr_dna, y_tr, va_dna, y_va, seeds=(42, 43, 44), epochs=75); dt_ms = time.perf_counter() - t0
    m_ms = evaluator.evaluate(pred_ms)

    # Branch D: Val-stacked hybrid combining A + B + C (zero test peeking)
    pred_hyb, stack_w = fit_val_stacked_hybrid([pred_mk, pred_lse, pred_ms], va_dna, y_va)
    m_hyb = evaluator.evaluate(pred_hyb)

    rows = [
        ("kmer6_ridge (baseline)", m_k6, dt_k6),
        ("cnn_sgd_tuned (baseline)", m_cnn, dt_cnn),
        ("A: multi_kmer_polyAT_ridge", m_mk, dt_mk),
        ("B: biophys_lse_pwms (40 PWMs)", m_lse, dt_lse),
        ("C: biophys_multiscale_cnn (3x)", m_ms, dt_ms),
        ("D: biophys_joint_hybrid (A+B+C)", m_hyb, dt_mk + dt_lse + dt_ms),
    ]
    for name, m, dt in rows:
        print(
            f"{name:<34s} | test_R2={m['test_r2']:+.4f} | r={m['pearson_r']:+.4f} | "
            f"rho={m['spearman_rho']:+.4f} | MSE={m['test_mse']:.4f} | {dt:.1f}s"
        )
    print(f"   Stacking weights (A, B, C, bias): {[round(x, 3) for x in stack_w]}")

    game_eq = None
    if verify_game:
        server, url = start_local_game_server(pred_hyb)
        try:
            http_client = make_http_game_client(url)
            t_n0 = time.perf_counter(); p_nat = pred_hyb(te_dna); dt_nat = (time.perf_counter() - t_n0) * 1000.0
            t_h0 = time.perf_counter(); p_http = http_client(te_dna); dt_http = (time.perf_counter() - t_h0) * 1000.0
            max_diff = float(np.max(np.abs(p_nat - p_http)))
            m_http = evaluator.evaluate(http_client)
        finally:
            server.shutdown()
            server.server_close()
        assert max_diff < 1e-12 and m_http == m_hyb
        print(f"   GAME Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e}, nat={dt_nat:.1f}ms, http={dt_http:.1f}ms)")
        game_eq = {"max_abs_diff": max_diff, "native_ms": round(dt_nat, 2), "http_ms": round(dt_http, 2)}

    return {
        "n_train": len(tr_dna), "n_val": len(va_dna), "n_test": len(te_dna),
        "kmer6_ridge": m_k6,
        "cnn_sgd_tuned": m_cnn,
        "multi_kmer_polyAT_ridge": m_mk,
        "biophys_lse_pwms": m_lse,
        "biophys_multiscale_cnn": m_ms,
        "biophys_joint_hybrid": {**m_hyb, "stack_weights": [round(x, 4) for x in stack_w]},
        "game_equivalence": game_eq,
    }


def main() -> None:
    res_p1 = run_panel("Panel 1: Vaishnav et al. 2022 (N=2,675)", load_real_yeast_splits(), verify_game=True)
    res_p2 = run_panel("Panel 2: de Boer et al. 2019 (3x larger scaling panel)", load_deboer_splits(), verify_game=True)

    out = {"panel1_vaishnav2022": res_p1, "panel2_deboer2019": res_p2}
    out_path = "benchmarks/algo_eval_ic50/results/practice1_speculative_yeast.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
