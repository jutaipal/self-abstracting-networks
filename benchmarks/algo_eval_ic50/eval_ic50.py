#!/usr/bin/env python3
"""
Rung 1: IC50-style (M50) Rare-under-Masking Algorithm Evaluator.

Respects information theory by pairing every candidate algorithm against:
  1. `oracle_true_pwms`  — exact known-motif ridge ceiling (must stay >90% across the ladder)
  2. `null_permuted_cnn` — identical CNN trained on permuted labels (must stay ~0%)
  3. `cnn_sgd`           — standard reverse-complement 1D CNN trained end-to-end
  4. `discrete_peel`     — two-module discrete residual seed proposer + VarPro ridge calibrator

Sweeps co-active masking motif count M_bg in {4, 16, 36, 72} while holding the 6 rare target
motifs and 4 null control motifs fixed, measuring:
  - Rare recovery fraction (0.5 <= pred/true <= 1.5 and > 3 * null_rms)
  - Continuous rare signed effect ratio & Oracle-normalized fraction
  - Null-motif false-positive RMS
  - Interpolated M50 (50% rare-recovery threshold in M_bg, log-linear)
  - Wall-clock runtime (s)

Usage:
  /home/antigravity/.venv/bin/python benchmarks/algo_eval_ic50/eval_ic50.py --seeds 2 --m-bg 4 16 36 72
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHABET = "ACGT"
RC_IDX = np.array([3, 2, 1, 0], dtype=np.int64)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def rc_pwm(pwm: np.ndarray) -> np.ndarray:
    """Reverse complement of [4, W] PWM."""
    return pwm[RC_IDX, ::-1].copy()


def pwm_to_logodds(probs: np.ndarray) -> np.ndarray:
    lo = np.log2(np.clip(probs, 1e-4, 1.0) / 0.25)
    # Zero-center per column so uniform background has mean score 0
    lo = lo - lo.mean(axis=0, keepdims=True)
    return lo.astype(np.float32)


def sample_distinct_pwms(
    n_motifs: int, width: int, rng: np.random.Generator, conc: float = 0.08
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample high-IC, pairwise-distinct PWMs (probabilities and centered log-odds)."""
    probs_list: List[np.ndarray] = []
    lo_list: List[np.ndarray] = []
    consensus_list: List[np.ndarray] = []
    attempts = 0
    while len(probs_list) < n_motifs:
        attempts += 1
        if attempts > n_motifs * 200:
            raise RuntimeError("Could not sample distinct PWMs")
        cols = rng.dirichlet(np.full(4, conc), size=width).T  # [4, W]
        # Ensure sharp consensus (at least width-1 columns with max prob >= 0.80)
        if np.sum(cols.max(axis=0) >= 0.80) < max(width - 1, 5):
            continue
        cons = cols.argmax(axis=0)
        rc_cons = RC_IDX[cons[::-1]]
        # Reject palindromes or near-duplicates against existing motifs (both strands)
        if np.sum(cons != rc_cons) < 2:
            continue
        too_close = False
        for prev in consensus_list:
            if np.sum(cons != prev) < 3 or np.sum(rc_cons != prev) < 3:
                too_close = True
                break
        if too_close:
            continue
        probs_list.append(cols.astype(np.float32))
        lo_list.append(pwm_to_logodds(cols))
        consensus_list.append(cons)
    return np.stack(probs_list, axis=0), np.stack(lo_list, axis=0)


def onehot_from_ints(seqs: np.ndarray) -> np.ndarray:
    """[N, L] int8 -> [N, 4, L] float32."""
    n, length = seqs.shape
    out = np.zeros((n, 4, length), dtype=np.float32)
    out[np.arange(n)[:, None], seqs, np.arange(length)[None, :]] = 1.0
    return out


def scan_pwms_torch(x_oh: torch.Tensor, lo_pwms: torch.Tensor) -> torch.Tensor:
    """Exact reverse-complement max-pooled PWM score: [N, 4, L] x [M, 4, W] -> [N, M]."""
    rc_pwms = torch.flip(lo_pwms[:, [3, 2, 1, 0], :], dims=[-1])
    fwd = F.conv1d(x_oh, lo_pwms)  # [N, M, L-W+1]
    rev = F.conv1d(x_oh, rc_pwms)
    mx = torch.maximum(fwd, rev).amax(dim=-1)
    return mx


def calibrate_thresholds(
    lo_pwms: np.ndarray, width: int, seq_len: int, rng: np.random.Generator
) -> np.ndarray:
    """Calibrate per-motif threshold tau_k so background is near 0 and planted instances fire ~0.9."""
    bg_ints = rng.integers(0, 4, size=(512, seq_len), dtype=np.int8)
    bg_oh = torch.from_numpy(onehot_from_ints(bg_ints))
    pwms_t = torch.from_numpy(lo_pwms)
    with torch.no_grad():
        bg_scores = scan_pwms_torch(bg_oh, pwms_t).numpy()  # [512, M]
    p99 = np.percentile(bg_scores, 99.0, axis=0)
    max_possible = np.sum(lo_pwms.max(axis=1), axis=1)
    tau = p99 + 0.22 * np.maximum(max_possible - p99, 1.0)
    return tau.astype(np.float32)


def compute_occupancies(
    seqs_int: np.ndarray, lo_pwms: np.ndarray, tau: np.ndarray, beta_temp: float = 2.5
) -> np.ndarray:
    """Compute [N, M] continuous sigmoid occupancy in batches."""
    pwms_t = torch.from_numpy(lo_pwms)
    tau_t = torch.from_numpy(tau)[None, :]
    n = seqs_int.shape[0]
    out = np.empty((n, lo_pwms.shape[0]), dtype=np.float32)
    bs = 1024
    with torch.no_grad():
        for i in range(0, n, bs):
            x_oh = torch.from_numpy(onehot_from_ints(seqs_int[i : i + bs]))
            sc = scan_pwms_torch(x_oh, pwms_t)
            occ = torch.sigmoid(beta_temp * (sc - tau_t))
            out[i : i + bs] = occ.numpy()
    return out


def sample_motif_instance(prob_pwm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    w = prob_pwm.shape[1]
    inst = np.empty(w, dtype=np.int8)
    for j in range(w):
        p = prob_pwm[:, j]
        inst[j] = rng.choice(4, p=p / p.sum())
    if rng.random() < 0.5:
        inst = RC_IDX[inst[::-1]].astype(np.int8)
    return inst


def generate_dataset(
    n_seq: int,
    seq_len: int,
    probs: np.ndarray,
    lo_pwms: np.ndarray,
    tau: np.ndarray,
    plant_probs: np.ndarray,
    betas: np.ndarray,
    noise_sd: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate DNA sequences with planted motifs and noisy continuous expression."""
    seqs = rng.integers(0, 4, size=(n_seq, seq_len), dtype=np.int8)
    m, _, w = probs.shape
    for k in range(m):
        mask = rng.random(n_seq) < plant_probs[k]
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            continue
        starts = rng.integers(0, seq_len - w + 1, size=len(idxs))
        for seq_i, pos in zip(idxs, starts):
            seqs[seq_i, pos : pos + w] = sample_motif_instance(probs[k], rng)
    occ = compute_occupancies(seqs, lo_pwms, tau)
    y_clean = occ @ betas
    y = y_clean + rng.normal(0.0, noise_sd, size=n_seq).astype(np.float32)
    return seqs, y.astype(np.float32), occ


def generate_interventions(
    n_pairs: int,
    seq_len: int,
    probs: np.ndarray,
    lo_pwms: np.ndarray,
    tau: np.ndarray,
    plant_probs: np.ndarray,
    betas: np.ndarray,
    motif_indices: List[int],
    rng: np.random.Generator,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, float]]:
    """For each motif k, create matched (with_motif, with_shuffled_motif) sequence pairs in context."""
    w = probs.shape[2]
    out: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
    for k in motif_indices:
        # Context sequences with background distribution (excluding motif k planting)
        p_ctx = plant_probs.copy()
        p_ctx[k] = 0.0
        base_seqs, _, _ = generate_dataset(
            n_pairs, seq_len, probs, lo_pwms, tau, p_ctx, betas, 0.0, rng
        )
        pos_seqs = base_seqs.copy()
        neg_seqs = base_seqs.copy()
        starts = rng.integers(0, seq_len - w + 1, size=n_pairs)
        for i, pos in enumerate(starts):
            inst = sample_motif_instance(probs[k], rng)
            shuf = inst.copy()
            rng.shuffle(shuf)
            pos_seqs[i, pos : pos + w] = inst
            neg_seqs[i, pos : pos + w] = shuf
        occ_pos = compute_occupancies(pos_seqs, lo_pwms, tau)
        occ_neg = compute_occupancies(neg_seqs, lo_pwms, tau)
        true_delta = float(np.mean((occ_pos - occ_neg) @ betas))
        out[k] = (pos_seqs, neg_seqs, true_delta)
    return out


# ---------------- Models ----------------


class RCConvNet(nn.Module):
    """Standard reverse-complement equivariant 1D CNN baseline."""

    def __init__(self, n_filters: int, width: int):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, kernel_size=width, bias=True)
        self.head = nn.Linear(n_filters, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_rc = torch.flip(self.conv.weight[:, [3, 2, 1, 0], :], dims=[-1])
        fwd = F.conv1d(x, self.conv.weight, self.conv.bias)
        rev = F.conv1d(x, w_rc, self.conv.bias)
        h = F.softplus(torch.maximum(fwd, rev))
        pooled = h.amax(dim=-1)
        return self.head(pooled).squeeze(-1)


def fit_oracle_ridge(
    occ_tr: np.ndarray, y_tr: np.ndarray, occ_va: np.ndarray, y_va: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Known-PWM ridge oracle (information-theoretic / known-feature ceiling)."""
    x_tr = np.hstack([occ_tr, np.ones((len(occ_tr), 1), dtype=np.float32)])
    x_va = np.hstack([occ_va, np.ones((len(occ_va), 1), dtype=np.float32)])
    d = x_tr.shape[1]
    eye = np.eye(d, dtype=np.float64)
    eye[-1, -1] = 0.0
    xtx = x_tr.T.astype(np.float64) @ x_tr.astype(np.float64)
    xty = x_tr.T.astype(np.float64) @ y_tr.astype(np.float64)
    best_mse = float("inf")
    best_w = None
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        w = np.linalg.solve(xtx + lam * eye, xty)
        mse = float(np.mean((x_va @ w - y_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_w = w
    return best_w.astype(np.float32), best_mse


def fit_cnn_sgd(
    seqs_tr: np.ndarray,
    y_tr: np.ndarray,
    seqs_va: np.ndarray,
    y_va: np.ndarray,
    n_filters: int,
    width: int,
    epochs: int,
    seed: int,
) -> Tuple[RCConvNet, float]:
    set_seed(seed)
    x_tr = torch.from_numpy(onehot_from_ints(seqs_tr))
    y_tr_t = torch.from_numpy(y_tr)
    x_va = torch.from_numpy(onehot_from_ints(seqs_va))
    y_va_t = torch.from_numpy(y_va)

    model = RCConvNet(n_filters=n_filters, width=width)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-2, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_va = float("inf")
    best_state = None
    bs = 128
    n = len(seqs_tr)
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            pred = model(x_tr[idx])
            loss = F.mse_loss(pred, y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_mse = float(F.mse_loss(model(x_va), y_va_t).item())
        if va_mse < best_va:
            best_va = va_mse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_va


def _encode_canonical_kmers(seqs: np.ndarray, k: int) -> np.ndarray:
    """Return [N, L-k+1] integer IDs of canonical k-mers (min of kmer, rc_kmer)."""
    n, length = seqs.shape
    powers = (4 ** np.arange(k - 1, -1, -1, dtype=np.int32))
    rc_powers = (4 ** np.arange(0, k, dtype=np.int32))
    n_pos = length - k + 1
    fwd = np.zeros((n, n_pos), dtype=np.int32)
    rev = np.zeros((n, n_pos), dtype=np.int32)
    for j in range(k):
        sl = seqs[:, j : j + n_pos].astype(np.int32)
        fwd += sl * powers[j]
        rev += (3 - sl) * rc_powers[j]
    return np.minimum(fwd, rev)


def _kmer_id_to_pwm(kmer_id: int, k: int, width: int) -> np.ndarray:
    """Convert canonical k-mer integer into a centered [4, width] log-odds PWM."""
    bases = []
    x = int(kmer_id)
    for _ in range(k):
        bases.append(x % 4)
        x //= 4
    bases = bases[::-1]
    probs = np.full((4, width), 0.25, dtype=np.float32)
    offset = (width - k) // 2
    for j, b in enumerate(bases):
        probs[:, offset + j] = 0.04
        probs[b, offset + j] = 0.88
    return pwm_to_logodds(probs)


class DiscretePeelModel:
    """
    Two-module discrete residual proposer + continuous VarPro ridge calibrator.
    Demonstrates peeling strong co-active motifs off the residual before scanning for rare ones.
    """

    def __init__(self, pwms: np.ndarray, taus: np.ndarray, w_ridge: np.ndarray, beta_temp: float = 2.5):
        self.pwms = pwms
        self.taus = taus
        self.w_ridge = w_ridge
        self.beta_temp = beta_temp

    def predict(self, seqs: np.ndarray) -> np.ndarray:
        if len(self.pwms) == 0:
            return np.full(len(seqs), self.w_ridge[-1], dtype=np.float32)
        occ = compute_occupancies(seqs, self.pwms, self.taus, beta_temp=self.beta_temp)
        x = np.hstack([occ, np.ones((len(occ), 1), dtype=np.float32)])
        return (x @ self.w_ridge).astype(np.float32)


def fit_discrete_peel(
    seqs_tr: np.ndarray,
    y_tr: np.ndarray,
    seqs_va: np.ndarray,
    y_va: np.ndarray,
    width: int,
    max_features: int,
    rng: np.random.Generator,
    kmer_k: int = 6,
) -> Tuple[DiscretePeelModel, float]:
    """
    Iterative discrete seed discovery on VarPro residuals + validation-gated acceptance.
    """
    n_tr, seq_len = seqs_tr.shape
    kmers_tr = _encode_canonical_kmers(seqs_tr, kmer_k)  # [N, L-k+1]
    n_vocab = 4 ** kmer_k
    # Build sparse binary presence list per sequence (unique canonical k-mers per sequence)
    # Fast vectorized presence matrix: [N, n_vocab] uint8 -> 2000 x 4096 = 8 MB!
    pres = np.zeros((n_tr, n_vocab), dtype=np.float32)
    row_idx = np.broadcast_to(np.arange(n_tr)[:, None], kmers_tr.shape)
    pres[row_idx, kmers_tr] = 1.0
    counts = pres.sum(axis=0)
    valid_mask = counts >= 12.0  # minimum support

    selected_kmers: List[int] = []
    selected_pwms: List[np.ndarray] = []
    selected_taus: List[float] = []
    occ_tr_cols: List[np.ndarray] = []
    occ_va_cols: List[np.ndarray] = []

    best_va_mse = float(np.mean((y_va - y_tr.mean()) ** 2))
    best_w = np.array([y_tr.mean()], dtype=np.float32)
    resid = (y_tr - y_tr.mean()).astype(np.float32)

    # Background sequences for quick threshold calibration
    bg_ints = rng.integers(0, 4, size=(256, seq_len), dtype=np.int8)
    bg_oh = torch.from_numpy(onehot_from_ints(bg_ints))
    x_tr_oh = torch.from_numpy(onehot_from_ints(seqs_tr))
    x_va_oh = torch.from_numpy(onehot_from_ints(seqs_va))

    consec_rejects = 0
    for _step in range(max_features):
        # Compute standardized correlation of every canonical k-mer with current residual
        r_centered = resid - resid.mean()
        dots = pres.T @ r_centered  # [n_vocab]
        # t-stat proxy: |dot| / sqrt(count * (1 - count/N))
        denom = np.sqrt(np.maximum(counts * (1.0 - counts / n_tr), 1.0))
        scores = np.abs(dots) / denom
        scores[~valid_mask] = -1.0
        for used in selected_kmers:
            scores[used] = -1.0

        # Try top 3 candidates in case the top one is an already-covered shift
        top_cands = np.argsort(scores)[-3:][::-1]
        accepted = False
        for cand_id in top_cands:
            if scores[cand_id] <= 0:
                continue
            cand_pwm = _kmer_id_to_pwm(int(cand_id), kmer_k, width)
            # Polish PWM once using top residual-aligned windows from training sequences
            with torch.no_grad():
                p_t = torch.from_numpy(cand_pwm[None, :, :])
                sc_bg = scan_pwms_torch(bg_oh, p_t).numpy()[:, 0]
                p99 = float(np.percentile(sc_bg, 99.0))
                max_s = float(np.sum(cand_pwm.max(axis=0)))
                cand_tau = p99 + 0.22 * max(max_s - p99, 1.0)

                occ_tr_c = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t)[:, 0] - cand_tau)).numpy()
                occ_va_c = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t)[:, 0] - cand_tau)).numpy()

            cand_occ_tr = np.column_stack(occ_tr_cols + [occ_tr_c]) if occ_tr_cols else occ_tr_c[:, None]
            cand_occ_va = np.column_stack(occ_va_cols + [occ_va_c]) if occ_va_cols else occ_va_c[:, None]
            w_new, va_mse_new = fit_oracle_ridge(cand_occ_tr, y_tr, cand_occ_va, y_va)

            if va_mse_new < best_va_mse - 1e-3:
                selected_kmers.append(int(cand_id))
                selected_pwms.append(cand_pwm)
                selected_taus.append(cand_tau)
                occ_tr_cols.append(occ_tr_c)
                occ_va_cols.append(occ_va_c)
                best_va_mse = va_mse_new
                best_w = w_new
                x_full = np.hstack([cand_occ_tr, np.ones((n_tr, 1), dtype=np.float32)])
                resid = y_tr - (x_full @ best_w)
                accepted = True
                consec_rejects = 0
                break
            else:
                # Permanently suppress this candidate so we don't re-try it
                selected_kmers.append(int(cand_id))

        if not accepted:
            consec_rejects += 1
            if consec_rejects >= 3:
                break

    pwms_arr = np.stack(selected_pwms, axis=0) if selected_pwms else np.zeros((0, 4, width), dtype=np.float32)
    taus_arr = np.array(selected_taus, dtype=np.float32)
    return DiscretePeelModel(pwms_arr, taus_arr, best_w), best_va_mse


# ---------------- Evaluation & M50 ----------------


@dataclass
class EvalMetrics:
    rare_rec_frac: float
    rare_mean_ratio: float
    null_rms: float
    test_r2: float
    train_sec: float


def evaluate_predictor(
    predict_fn,
    interventions: Dict[int, Tuple[np.ndarray, np.ndarray, float]],
    rare_ids: List[int],
    null_ids: List[int],
    seqs_te: np.ndarray,
    y_te: np.ndarray,
    train_sec: float,
) -> EvalMetrics:
    # Test R^2
    pred_te = predict_fn(seqs_te)
    ss_res = float(np.sum((y_te - pred_te) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean()) ** 2)) + 1e-12
    test_r2 = 1.0 - ss_res / ss_tot

    # Null RMS
    null_deltas = []
    for k in null_ids:
        pos_s, neg_s, _ = interventions[k]
        d = float(np.mean(predict_fn(pos_s) - predict_fn(neg_s)))
        null_deltas.append(d)
    null_rms = float(np.sqrt(np.mean(np.square(null_deltas))))

    # Rare recovery & continuous signed ratio
    ratios = []
    recovered = 0
    for k in rare_ids:
        pos_s, neg_s, true_d = interventions[k]
        pred_d = float(np.mean(predict_fn(pos_s) - predict_fn(neg_s)))
        ratio = pred_d / true_d if abs(true_d) > 1e-6 else 0.0
        ratios.append(float(np.clip(ratio, -0.5, 1.5)))
        if 0.5 <= ratio <= 1.5 and abs(pred_d) > max(3.0 * null_rms, 0.15):
            recovered += 1

    return EvalMetrics(
        rare_rec_frac=recovered / len(rare_ids),
        rare_mean_ratio=float(np.mean(ratios)),
        null_rms=null_rms,
        test_r2=test_r2,
        train_sec=train_sec,
    )


def compute_m50(m_vals: List[int], y_vals: List[float], target: float = 0.50) -> str:
    """Log1p-linear interpolation of the 50% recovery threshold M50 (handles M_bg=0)."""
    if all(v >= target for v in y_vals):
        return f">{m_vals[-1]}"
    if all(v < target for v in y_vals):
        return f"<{m_vals[0]}"
    for i in range(len(m_vals) - 1):
        y0, y1 = y_vals[i], y_vals[i + 1]
        if (y0 >= target >= y1) or (y0 <= target <= y1):
            if abs(y1 - y0) < 1e-9:
                return f"{m_vals[i]:.1f}"
            frac = (target - y0) / (y1 - y0)
            x0, x1 = math.log1p(m_vals[i]), math.log1p(m_vals[i + 1])
            return f"{math.expm1(x0 + frac * (x1 - x0)):.1f}"
    return "n/a"


def run_benchmark(
    m_bg_list: List[int],
    n_seeds: int,
    n_train: int,
    n_val: int,
    n_test: int,
    seq_len: int,
    width: int,
    cnn_epochs: int,
    out_dir: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    n_rare = 6
    n_null = 4
    rows = []

    methods = ["oracle_true_pwms", "discrete_peel", "cnn_sgd", "null_permuted_cnn"]

    for m_bg in m_bg_list:
        for seed in range(n_seeds):
            run_seed = 1000 + m_bg * 10 + seed
            set_seed(run_seed)
            rng = np.random.default_rng(run_seed)

            m_total = n_rare + n_null + m_bg
            probs, lo_pwms = sample_distinct_pwms(m_total, width, rng)
            tau = calibrate_thresholds(lo_pwms, width, seq_len, rng)

            plant_probs = np.empty(m_total, dtype=np.float32)
            betas = np.empty(m_total, dtype=np.float32)

            # 0..n_rare-1: rare targets
            for k in range(n_rare):
                plant_probs[k] = 0.08
                betas[k] = 2.0 if (k % 2 == 0) else -2.0
            # n_rare..n_rare+n_null-1: null controls
            for k in range(n_rare, n_rare + n_null):
                plant_probs[k] = 0.10
                betas[k] = 0.0
            # remaining: strong co-active masking motifs
            for idx, k in enumerate(range(n_rare + n_null, m_total)):
                plant_probs[k] = 0.25
                betas[k] = 2.5 if (idx % 2 == 0) else -2.5

            seqs_tr, y_tr, occ_tr = generate_dataset(
                n_train, seq_len, probs, lo_pwms, tau, plant_probs, betas, 0.5, rng
            )
            seqs_va, y_va, occ_va = generate_dataset(
                n_val, seq_len, probs, lo_pwms, tau, plant_probs, betas, 0.5, rng
            )
            seqs_te, y_te, _ = generate_dataset(
                n_test, seq_len, probs, lo_pwms, tau, plant_probs, betas, 0.5, rng
            )

            rare_ids = list(range(n_rare))
            null_ids = list(range(n_rare, n_rare + n_null))
            interventions = generate_interventions(
                100, seq_len, probs, lo_pwms, tau, plant_probs, betas, rare_ids + null_ids, rng
            )

            # 1. Oracle
            t0 = time.perf_counter()
            w_ora, _ = fit_oracle_ridge(occ_tr, y_tr, occ_va, y_va)
            dt_ora = time.perf_counter() - t0

            def pred_ora(s: np.ndarray) -> np.ndarray:
                o = compute_occupancies(s, lo_pwms, tau)
                return (np.hstack([o, np.ones((len(o), 1), dtype=np.float32)]) @ w_ora).astype(np.float32)

            m_ora = evaluate_predictor(pred_ora, interventions, rare_ids, null_ids, seqs_te, y_te, dt_ora)

            # 2. Discrete residual peeling
            t0 = time.perf_counter()
            peel_model, _ = fit_discrete_peel(
                seqs_tr, y_tr, seqs_va, y_va, width, max_features=m_total + 12, rng=rng
            )
            dt_peel = time.perf_counter() - t0
            m_peel = evaluate_predictor(
                peel_model.predict, interventions, rare_ids, null_ids, seqs_te, y_te, dt_peel
            )

            # 3. Standard SGD CNN
            n_filters = max(32, m_total + 16)
            t0 = time.perf_counter()
            cnn, _ = fit_cnn_sgd(seqs_tr, y_tr, seqs_va, y_va, n_filters, width, cnn_epochs, run_seed)
            dt_cnn = time.perf_counter() - t0

            def make_cnn_pred(net: RCConvNet):
                def _pred(s: np.ndarray) -> np.ndarray:
                    with torch.no_grad():
                        return net(torch.from_numpy(onehot_from_ints(s))).numpy()
                return _pred

            m_cnn = evaluate_predictor(
                make_cnn_pred(cnn), interventions, rare_ids, null_ids, seqs_te, y_te, dt_cnn
            )

            # 4. Permuted-label null CNN
            y_tr_perm = rng.permutation(y_tr)
            y_va_perm = rng.permutation(y_va)
            t0 = time.perf_counter()
            cnn_null, _ = fit_cnn_sgd(
                seqs_tr, y_tr_perm, seqs_va, y_va_perm, n_filters, width, cnn_epochs, run_seed + 77
            )
            dt_null = time.perf_counter() - t0
            m_null = evaluate_predictor(
                make_cnn_pred(cnn_null), interventions, rare_ids, null_ids, seqs_te, y_te, dt_null
            )

            for name, met in [
                ("oracle_true_pwms", m_ora),
                ("discrete_peel", m_peel),
                ("cnn_sgd", m_cnn),
                ("null_permuted_cnn", m_null),
            ]:
                ora_norm = met.rare_mean_ratio / max(m_ora.rare_mean_ratio, 1e-6)
                rows.append(
                    {
                        "m_bg": m_bg,
                        "seed": seed,
                        "method": name,
                        "rare_rec_frac": round(met.rare_rec_frac, 4),
                        "rare_mean_ratio": round(met.rare_mean_ratio, 4),
                        "oracle_norm_ratio": round(ora_norm, 4),
                        "null_rms": round(met.null_rms, 4),
                        "test_r2": round(met.test_r2, 4),
                        "train_sec": round(met.train_sec, 3),
                    }
                )
            print(
                f"M_bg={m_bg:2d} seed={seed} | "
                f"oracle={m_ora.rare_rec_frac:.2f} (r={m_ora.rare_mean_ratio:.2f}) | "
                f"peel={m_peel.rare_rec_frac:.2f} (r={m_peel.rare_mean_ratio:.2f}, {dt_peel:.1f}s) | "
                f"cnn={m_cnn.rare_rec_frac:.2f} (r={m_cnn.rare_mean_ratio:.2f}, {dt_cnn:.1f}s) | "
                f"null={m_null.rare_rec_frac:.2f} (rms={m_null.null_rms:.3f})",
                flush=True,
            )

    tsv_path = os.path.join(out_dir, "rung1_m50_results.tsv")
    with open(tsv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate summary and compute M50 per method
    summary: Dict[str, dict] = {}
    for name in methods:
        by_m = {}
        rec_curve = []
        ratio_curve = []
        for m_bg in m_bg_list:
            sub = [r for r in rows if r["method"] == name and r["m_bg"] == m_bg]
            rec_m = float(np.mean([r["rare_rec_frac"] for r in sub]))
            rat_m = float(np.mean([r["rare_mean_ratio"] for r in sub]))
            on_m = float(np.mean([r["oracle_norm_ratio"] for r in sub]))
            nrms_m = float(np.mean([r["null_rms"] for r in sub]))
            r2_m = float(np.mean([r["test_r2"] for r in sub]))
            sec_m = float(np.mean([r["train_sec"] for r in sub]))
            by_m[str(m_bg)] = {
                "rare_rec_frac": round(rec_m, 4),
                "rare_mean_ratio": round(rat_m, 4),
                "oracle_norm_ratio": round(on_m, 4),
                "null_rms": round(nrms_m, 4),
                "test_r2": round(r2_m, 4),
                "train_sec": round(sec_m, 2),
            }
            rec_curve.append(rec_m)
            ratio_curve.append(rat_m)
        summary[name] = {
            "M50_rec": compute_m50(m_bg_list, rec_curve, 0.50),
            "M50_ratio": compute_m50(m_bg_list, ratio_curve, 0.50),
            "by_m_bg": by_m,
        }

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY (M50 = 50% rare recovery threshold in co-active M_bg) ===")
    for name in methods:
        s = summary[name]
        curve_str = "  ".join(
            f"M{m}:{s['by_m_bg'][str(m)]['rare_rec_frac']:.2f}(r={s['by_m_bg'][str(m)]['rare_mean_ratio']:.2f})"
            for m in m_bg_list
        )
        print(f"{name:18s} | M50_rec={s['M50_rec']:>5s} | M50_ratio={s['M50_ratio']:>5s} | {curve_str}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--m-bg", type=int, nargs="+", default=[0, 4, 16, 48])
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--n-train", type=int, default=2400)
    p.add_argument("--n-val", type=int, default=500)
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--seq-len", type=int, default=80)
    p.add_argument("--width", type=int, default=7)
    p.add_argument("--cnn-epochs", type=int, default=35)
    p.add_argument("--out-dir", type=str, default="benchmarks/algo_eval_ic50/results")
    args = p.parse_args()
    run_benchmark(
        args.m_bg,
        args.seeds,
        args.n_train,
        args.n_val,
        args.n_test,
        args.seq_len,
        args.width,
        args.cnn_epochs,
        args.out_dir,
    )


if __name__ == "__main__":
    main()
