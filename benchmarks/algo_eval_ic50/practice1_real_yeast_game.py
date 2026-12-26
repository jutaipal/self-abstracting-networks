#!/usr/bin/env python3
"""
Practice #1: Real Measured Yeast Promoter Expression Benchmark (GAME-Compatible)
Dataset: Vaishnav et al., Nature (2022) `Random_testdata_complex_media.txt`
         (MIT licence; SHA256 094961bd5f207958306d663123f3150a201566bba9f8eb0b2924dd5e3bd693d6;
         auto-downloaded to /tmp/yeast_real_data/ if absent; never committed to git).

Protocol (strict zero-leakage & GAME-compatible):
  - Keep intact 110-bp constructs (17-bp left flank + 80-bp variable region + 13-bp right flank),
    extract the 80-bp variable promoter (ACGT only), and split 60:20:20 by deterministic
    canonical reverse-complement SHA256 hash bucket (verified zero overlap across splits).
  - Predictors ONLY receive `List[str]` DNA sequences (Native in-process and Local GAME HTTP
    `POST /predict`, verified numerically identical `max_abs_diff < 1e-12`).
  - Evaluates held-out `test_R2`, Pearson `r`, Spearman `rho`, `test_MSE`, and a permuted-label
    CNN negative control (`null_permuted_cnn`, must stay R2 <= 0).

Models compared head-to-head on identical train/val/test splits:
  1. `kmer6_ridge`                    — full 2,080 canonical 6-mer Ridge (val-selected lambda)
  2. `cnn_sgd_tuned`                  — tuned reverse-complement 1D CNN (64 filters, width 9,
                                        AdamW + cosine LR, 60 epochs, val-best checkpoint)
  3. `interleaved_consolidated`       — Rung 1 champion (discrete peeling <-> joint PWM refinement
                                        <-> merge/prune consolidation)
  4. `hybrid_consolidated_plus_kmer6` — principled hybrid: `interleaved_consolidated` PWM bank
                                        + orthogonal residual 6-mer Ridge (val-selected lambda)
  5. `null_permuted_cnn`              — identical CNN trained on permuted labels (negative control)
"""

from __future__ import annotations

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
    RC_IDX,
    fit_oracle_ridge,
    onehot_from_ints,
    scan_pwms_torch,
    set_seed,
    _encode_canonical_kmers,
    _kmer_id_to_pwm,
)
from enumerate_algos import polish_pwm_from_residual, score_kmers  # noqa: E402
from test_joint_refine import joint_refine_bank  # noqa: E402
from rung3_3d_steric_game import (  # noqa: E402
    dna_to_ints,
    make_http_game_client,
    start_local_game_server,
)

DATA_URL = "https://raw.githubusercontent.com/1edv/evolution/master/app/Random_testdata_complex_media.txt"
DATA_SHA256 = "094961bd5f207958306d663123f3150a201566bba9f8eb0b2924dd5e3bd693d6"
DATA_PATH = Path("/tmp/yeast_real_data/Random_testdata_complex_media.txt")
ACGT_SET = set("ACGT")
RC_TRANS = str.maketrans("ACGT", "TGCA")


def rc_str(s: str) -> str:
    return s.translate(RC_TRANS)[::-1]


def canon_str(s: str) -> str:
    r = rc_str(s)
    return s if s <= r else r


def split_bucket_from_canon(seq: str) -> int:
    return int(hashlib.sha256(canon_str(seq).encode("ascii")).hexdigest(), 16) % 10


def ensure_data() -> Path:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    assert digest == DATA_SHA256, f"SHA256 mismatch: {digest} != {DATA_SHA256}"
    return DATA_PATH


def load_real_yeast_splits():
    path = ensure_data()
    tr_dna, tr_y = [], []
    va_dna, va_y = [], []
    te_dna, te_y = [], []
    seen = set()

    for line in path.read_text().splitlines():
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

    # Leakage verification: zero canonical overlap
    assert set(map(canon_str, tr_dna)).isdisjoint(set(map(canon_str, va_dna)))
    assert set(map(canon_str, tr_dna)).isdisjoint(set(map(canon_str, te_dna)))
    assert set(map(canon_str, va_dna)).isdisjoint(set(map(canon_str, te_dna)))

    return (
        tr_dna, np.array(tr_y, dtype=np.float32),
        va_dna, np.array(va_y, dtype=np.float32),
        te_dna, np.array(te_y, dtype=np.float32),
    )


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx @ ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean(); yc = y - y.mean()
    return float((xc @ yc) / (np.linalg.norm(xc) * np.linalg.norm(yc) + 1e-12))


class RealYeastGameEvaluator:
    """GAME-compatible evaluator: communicates strictly via `predict_dna(List[str]) -> np.ndarray`."""

    def __init__(self, test_dna: List[str], y_te: np.ndarray):
        self.test_dna = test_dna
        self.y_te = y_te.astype(np.float64)

    def evaluate(self, predict_dna: Callable[[List[str]], np.ndarray]) -> dict:
        pred = np.asarray(predict_dna(self.test_dna), dtype=np.float64)
        mse = float(np.mean((self.y_te - pred) ** 2))
        var = float(np.var(self.y_te))
        r2 = 1.0 - mse / (var + 1e-12)
        return {
            "test_r2": round(r2, 4),
            "pearson_r": round(pearson_r(self.y_te, pred), 4),
            "spearman_rho": round(spearman_r(self.y_te, pred), 4),
            "test_mse": round(mse, 4),
        }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def build_kmer6_features(dna_list: List[str]) -> np.ndarray:
    seqs = dna_to_ints(dna_list)
    km = _encode_canonical_kmers(seqs, 6)
    n = len(seqs)
    X = np.zeros((n, 4 ** 6), dtype=np.float32)
    rows = np.broadcast_to(np.arange(n)[:, None], km.shape)
    np.add.at(X, (rows, km), 1.0)
    return X


def fit_kmer6_ridge(tr_dna: List[str], y_tr: np.ndarray, va_dna: List[str], y_va: np.ndarray):
    X_tr = build_kmer6_features(tr_dna)
    X_va = build_kmer6_features(va_dna)
    active = np.where(X_tr.sum(axis=0) > 0)[0]
    X_tr_a = X_tr[:, active]
    X_va_a = X_va[:, active]

    # Select ridge lambda on validation set
    mu = float(y_tr.mean())
    yc_tr = y_tr - mu
    XtX = (X_tr_a.T @ X_tr_a).astype(np.float64)
    Xty = (X_tr_a.T @ yc_tr).astype(np.float64)
    best_va, best_w = 1e18, None
    for lam in [10.0, 50.0, 200.0, 500.0, 1500.0, 5000.0]:
        w = np.linalg.solve(XtX + lam * np.eye(len(active)), Xty)
        pred_va = X_va_a @ w + mu
        mse_va = float(np.mean((y_va - pred_va) ** 2))
        if mse_va < best_va:
            best_va, best_w = mse_va, w

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        X = build_kmer6_features(dna_list)[:, active]
        return (X @ best_w + mu).astype(np.float64)

    return predict_dna, best_va


class TunedRCConvNet(nn.Module):
    """Strong reverse-complement 1D CNN with max+mean pooling and 2-layer MLP head."""

    def __init__(self, n_filters: int = 64, width: int = 9):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, kernel_size=width)
        self.bn = nn.BatchNorm1d(n_filters)
        self.fc1 = nn.Linear(n_filters * 2, 64)
        self.drop = nn.Dropout(0.25)
        self.fc2 = nn.Linear(64, 1)

    def _branch(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn(self.conv(x)))
        return torch.cat([h.max(dim=2).values, h.mean(dim=2)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rc = torch.flip(x[:, [3, 2, 1, 0], :], dims=[2])
        feat = 0.5 * (self._branch(x) + self._branch(x_rc))
        return self.fc2(self.drop(F.gelu(self.fc1(feat)))).squeeze(-1)


def fit_tuned_cnn(
    tr_dna: List[str], y_tr: np.ndarray, va_dna: List[str], y_va: np.ndarray,
    epochs: int = 60, seed: int = 42, permute_labels: bool = False,
):
    set_seed(seed)
    x_tr = torch.from_numpy(onehot_from_ints(dna_to_ints(tr_dna)))
    x_va = torch.from_numpy(onehot_from_ints(dna_to_ints(va_dna)))
    y_use = y_tr.copy()
    if permute_labels:
        rng = np.random.default_rng(seed + 1000)
        rng.shuffle(y_use)
    y_tr_t = torch.from_numpy(y_use)
    y_va_t = torch.from_numpy(y_va)

    model = TunedRCConvNet(n_filters=64, width=9)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_va = 1e18
    best_state = None
    bs = 128
    n = len(y_tr)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            loss = F.mse_loss(model(x_tr[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_mse = float(F.mse_loss(model(x_va), y_va_t).item())
        if va_mse < best_va:
            best_va = va_mse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        x = torch.from_numpy(onehot_from_ints(dna_to_ints(dna_list)))
        with torch.no_grad():
            return model(x).numpy().astype(np.float64)

    return predict_dna, best_va


def fit_interleaved_consolidated_yeast(
    tr_dna: List[str], y_tr: np.ndarray, va_dna: List[str], y_va: np.ndarray,
    max_features: int = 40, width: int = 8, seed: int = 42,
):
    """Rung 1 champion (`interleaved_consolidated`) adapted cleanly to real 80-bp yeast promoters."""
    seqs_tr = dna_to_ints(tr_dna)
    seqs_va = dna_to_ints(va_dna)
    x_tr_oh = torch.from_numpy(onehot_from_ints(seqs_tr))
    x_va_oh = torch.from_numpy(onehot_from_ints(seqs_va))
    n_tr = len(seqs_tr)
    half = n_tr // 2

    rng = np.random.default_rng(seed)
    bg_oh = torch.from_numpy(onehot_from_ints(rng.integers(0, 4, size=(256, 80), dtype=np.int8)))
    kmers_tr = _encode_canonical_kmers(seqs_tr, 6)
    pres = np.zeros((n_tr, 4 ** 6), dtype=np.float32)
    rows = np.broadcast_to(np.arange(n_tr)[:, None], kmers_tr.shape)
    pres[rows, kmers_tr] = 1.0
    counts = pres.sum(axis=0)
    valid_mask = counts >= 15.0

    sel_pwms: List[np.ndarray] = []
    sel_taus: List[float] = []
    occ_tr_cols: List[np.ndarray] = []
    occ_va_cols: List[np.ndarray] = []
    used_kmers: List[int] = []

    best_va = float(np.mean((y_va - y_tr.mean()) ** 2))
    best_w = np.array([y_tr.mean()], dtype=np.float32)
    resid = (y_tr - y_tr.mean()).astype(np.float32)

    def _refine_and_consolidate(s_seed: int):
        nonlocal sel_pwms, sel_taus, occ_tr_cols, occ_va_cols, best_w, best_va, resid
        if not sel_pwms:
            return
        pwms_arr = np.stack(sel_pwms, axis=0)
        taus_arr = np.array(sel_taus, dtype=np.float32)
        pwms_arr, taus_arr, best_w, best_va = joint_refine_bank(
            pwms_arr, taus_arr, best_w, x_tr_oh, y_tr, x_va_oh, y_va,
            steps=25, lr=0.06, seed=s_seed,
        )
        with torch.no_grad():
            p_t = torch.from_numpy(pwms_arr)
            mat_tr = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t) - torch.from_numpy(taus_arr[None, :]))).numpy()
            mat_va = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t) - torch.from_numpy(taus_arr[None, :]))).numpy()
        # Consolidate duplicates (|corr| > 0.70)
        k_p, k_t, k_tr, k_va = [], [], [], []
        for i in range(len(pwms_arr)):
            o = mat_tr[:, i]
            if k_tr:
                ex = np.column_stack(k_tr)
                oc = o - o.mean(); ec = ex - ex.mean(axis=0, keepdims=True)
                corrs = np.abs(ec.T @ oc) / (np.sqrt(np.sum(ec * ec, axis=0) * np.sum(oc * oc)) + 1e-8)
                if float(np.max(corrs)) > 0.70:
                    continue
            k_p.append(pwms_arr[i]); k_t.append(float(taus_arr[i]))
            k_tr.append(o); k_va.append(mat_va[:, i])
        sel_pwms, sel_taus, occ_tr_cols, occ_va_cols = k_p, k_t, k_tr, k_va
        mat_tr_f = np.column_stack(occ_tr_cols)
        mat_va_f = np.column_stack(occ_va_cols)
        best_w, best_va = fit_oracle_ridge(mat_tr_f, y_tr, mat_va_f, y_va)
        resid = y_tr - (np.hstack([mat_tr_f, np.ones((n_tr, 1), dtype=np.float32)]) @ best_w)

    since_ref = 0
    consec_rej = 0
    for step in range(30):
        if len(sel_pwms) >= max_features:
            break
        scores = score_kmers(pres, counts, valid_mask, resid, "kmer6_tail_enrich")
        for u in used_kmers:
            scores[u] = -1.0
        top_cands = np.argsort(scores)[-8:][::-1]
        acc = 0
        for cid in top_cands:
            if acc >= 4 or len(sel_pwms) >= max_features or scores[cid] <= 0:
                break
            used_kmers.append(int(cid))
            pwm = polish_pwm_from_residual(_kmer_id_to_pwm(int(cid), 6, width), x_tr_oh, resid, width)
            with torch.no_grad():
                p_t = torch.from_numpy(pwm[None, :, :])
                sc_bg = scan_pwms_torch(bg_oh, p_t).numpy()[:, 0]
                p99 = float(np.percentile(sc_bg, 99.0))
                max_s = float(np.sum(pwm.max(axis=0)))
                tau_c = p99 + 0.18 * max(max_s - p99, 1.0)
                o_tr = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t)[:, 0] - tau_c)).numpy()
                o_va = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t)[:, 0] - tau_c)).numpy()

            if occ_tr_cols:
                ex = np.column_stack(occ_tr_cols)
                oc = o_tr - o_tr.mean(); ec = ex - ex.mean(axis=0, keepdims=True)
                corrs = np.abs(ec.T @ oc) / (np.sqrt(np.sum(ec * ec, axis=0) * np.sum(oc * oc)) + 1e-8)
                if float(np.max(corrs)) > 0.70:
                    continue

            o1, r1 = o_tr[:half], resid[:half]
            o2, r2 = o_tr[half:], resid[half:]
            o1c, r1c = o1 - o1.mean(), r1 - r1.mean()
            o2c, r2c = o2 - o2.mean(), r2 - r2.mean()
            c1 = float(np.sum(o1c * r1c)) / (float(np.sqrt(np.sum(o1c * o1c) * np.sum(r1c * r1c))) + 1e-8)
            c2 = float(np.sum(o2c * r2c)) / (float(np.sqrt(np.sum(o2c * o2c) * np.sum(r2c * r2c))) + 1e-8)
            t1, t2 = c1 * np.sqrt(half), c2 * np.sqrt(n_tr - half)
            if not ((t1 * t2 > 0.0) and min(abs(t1), abs(t2)) >= 1.8):
                continue

            mat_tr_try = np.column_stack(occ_tr_cols + [o_tr]) if occ_tr_cols else o_tr[:, None]
            mat_va_try = np.column_stack(occ_va_cols + [o_va]) if occ_va_cols else o_va[:, None]
            w_try, va_try = fit_oracle_ridge(mat_tr_try, y_tr, mat_va_try, y_va)
            if va_try < best_va - 1e-3:
                sel_pwms.append(pwm); sel_taus.append(tau_c)
                occ_tr_cols.append(o_tr); occ_va_cols.append(o_va)
                best_w, best_va = w_try, va_try
                acc += 1; since_ref += 1

        if acc > 0:
            consec_rej = 0
            mat_tr_all = np.column_stack(occ_tr_cols)
            resid = y_tr - (np.hstack([mat_tr_all, np.ones((n_tr, 1), dtype=np.float32)]) @ best_w)
            if since_ref >= 6:
                _refine_and_consolidate(seed + 100 + step)
                since_ref = 0
                used_kmers = []
        else:
            if since_ref > 0 and sel_pwms:
                _refine_and_consolidate(seed + 200 + step)
                since_ref = 0
                used_kmers = []
                continue
            consec_rej += 1
            if consec_rej >= 2:
                break

    if sel_pwms:
        _refine_and_consolidate(seed + 777)

    pwms_f = np.stack(sel_pwms, axis=0)
    taus_f = np.array(sel_taus, dtype=np.float32)

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        x_oh = torch.from_numpy(onehot_from_ints(dna_to_ints(dna_list)))
        with torch.no_grad():
            phi = torch.sigmoid(
                2.5 * (scan_pwms_torch(x_oh, torch.from_numpy(pwms_f)) - torch.from_numpy(taus_f[None, :]))
            ).numpy()
        return (phi @ best_w[:-1] + best_w[-1]).astype(np.float64)

    return predict_dna, len(pwms_f), best_va


def main() -> None:
    print("=" * 94)
    print("Practice #1: Real Measured Yeast Promoter Expression (Vaishnav et al., Nature 2022, GAME)")
    print("=" * 94)
    tr_dna, y_tr, va_dna, y_va, te_dna, y_te = load_real_yeast_splits()
    print(f"Loaded intact 80-bp promoters: train={len(tr_dna)}, val={len(va_dna)}, test={len(te_dna)} (zero canonical overlap)")
    evaluator = RealYeastGameEvaluator(te_dna, y_te)

    # 1. Full 6-mer Ridge
    t0 = time.perf_counter()
    pred_k6, _ = fit_kmer6_ridge(tr_dna, y_tr, va_dna, y_va)
    dt_k6 = time.perf_counter() - t0
    m_k6 = evaluator.evaluate(pred_k6)

    # 2. Tuned end-to-end RC 1D CNN
    t0 = time.perf_counter()
    pred_cnn, _ = fit_tuned_cnn(tr_dna, y_tr, va_dna, y_va, epochs=60, seed=42)
    dt_cnn = time.perf_counter() - t0
    m_cnn = evaluator.evaluate(pred_cnn)

    # 3. Interleaved consolidated PWM bank (Rung 1 champion)
    t0 = time.perf_counter()
    pred_ic, n_pwms, _ = fit_interleaved_consolidated_yeast(tr_dna, y_tr, va_dna, y_va, max_features=40, seed=42)
    dt_ic = time.perf_counter() - t0
    m_ic = evaluator.evaluate(pred_ic)

    # 4. Principled Hybrid: Interleaved consolidated PWMs + orthogonal residual 6-mer Ridge
    t0 = time.perf_counter()
    res_tr = (y_tr - pred_ic(tr_dna)).astype(np.float32)
    res_va = (y_va - pred_ic(va_dna)).astype(np.float32)
    pred_res_k6, _ = fit_kmer6_ridge(tr_dna, res_tr, va_dna, res_va)
    pred_hyb = lambda dna: pred_ic(dna) + pred_res_k6(dna)
    dt_hyb = dt_ic + (time.perf_counter() - t0)
    m_hyb_native = evaluator.evaluate(pred_hyb)

    # 5. Null permuted-label CNN (negative control)
    t0 = time.perf_counter()
    pred_null, _ = fit_tuned_cnn(tr_dna, y_tr, va_dna, y_va, epochs=40, seed=42, permute_labels=True)
    dt_null = time.perf_counter() - t0
    m_null = evaluator.evaluate(pred_null)

    # 6. Verify GAME Native vs Local HTTP equivalence on hybrid
    server, url = start_local_game_server(pred_hyb)
    try:
        http_client = make_http_game_client(url)
        t_n0 = time.perf_counter()
        p_nat = pred_hyb(te_dna)
        dt_nat = (time.perf_counter() - t_n0) * 1000.0
        t_h0 = time.perf_counter()
        p_http = http_client(te_dna)
        dt_http = (time.perf_counter() - t_h0) * 1000.0
        max_diff = float(np.max(np.abs(p_nat - p_http)))
        m_hyb_http = evaluator.evaluate(http_client)
    finally:
        server.shutdown()
        server.server_close()

    rows = [
        ("kmer6_ridge (2080 feats)", m_k6, dt_k6),
        ("cnn_sgd_tuned (64f, 60ep)", m_cnn, dt_cnn),
        (f"interleaved_consolidated ({n_pwms} PWMs)", m_ic, dt_ic),
        (f"hybrid_ic_plus_kmer6_resid", m_hyb_native, dt_hyb),
        ("null_permuted_cnn (control)", m_null, dt_null),
    ]
    for name, m, dt in rows:
        print(
            f"{name:<36s} | test_R2={m['test_r2']:+.4f} | r={m['pearson_r']:+.4f} | "
            f"rho={m['spearman_rho']:+.4f} | MSE={m['test_mse']:.4f} | {dt:.1f}s"
        )
    print("-" * 94)
    print(f"GAME Native vs Local HTTP max_abs_diff = {max_diff:.2e} (native={dt_nat:.1f}ms, http={dt_http:.1f}ms)")
    assert max_diff < 1e-12
    assert m_hyb_native == m_hyb_http
    print("GAME Native == Local HTTP VERIFIED IDENTICAL!")

    out = {
        "dataset": {
            "source": "Vaishnav et al., Nature (2022) Random_testdata_complex_media.txt",
            "sha256": DATA_SHA256,
            "n_train": len(tr_dna), "n_val": len(va_dna), "n_test": len(te_dna),
        },
        "kmer6_ridge": m_k6,
        "cnn_sgd_tuned": m_cnn,
        "interleaved_consolidated": {**m_ic, "n_pwms": n_pwms},
        "hybrid_ic_plus_kmer6_resid": m_hyb_native,
        "null_permuted_cnn": m_null,
        "game_equivalence": {
            "max_abs_diff": max_diff, "native_ms": round(dt_nat, 2), "http_ms": round(dt_http, 2),
        },
    }
    out_path = "benchmarks/algo_eval_ic50/results/practice1_real_yeast_game.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
