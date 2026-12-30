#!/usr/bin/env python3
"""Flagship Real Human Genomics Consolidation Benchmark (Option B).

Pressure-tests the consolidated `unified-self-abstractor-api` theory primitives together on
real human regulatory DNA (ZERO known PWMs, strict chromosome-fold splits, zero leakage):
  - Real Human K562 lentiMPRA (folds 1-8 train, fold 9 val, fold 10 held-out test; 200-bp cores)
  - Real Human Kircher 2019 / CAGI5 Saturation Mutagenesis VEP (ALL 15,341 ref-verified SNVs:
    7,150 K562 SNVs + 8,191 HepG2 SNVs) + 1-bp Neutral Random-Flank Clutter audit
  - Real Human K562 -> HepG2 Cross-Cell-Type Online ITSA Transfer (4,000 held-out HepG2 fold-10
    enhancers + 4,000 K562 stationary-null stream) using `UniversalVilleSwitch`
  - Zero-Label Tier-0 -> Tier-1 Routing on K562 fold 10 using `ZeroLabelCollisionRouter`

Consolidated primitives exercised directly from `self_abstractor_api`:
  1. `conformal_hypersphere_denoise` (`music-kolmogorov-wormhole` Part 9)
  2. `kraft_warp_margin_bits` (Law 2 zero-val-peeking anytime Kraft gate)
  3. `SpectralRLCTPhaseSwitch` (Wall 6 spectral d_eff fluid-vs-crystal switch)
  4. `UniversalVilleSwitch` (Wall 2 exact anytime mixture-martingale e-process)
  5. `ZeroLabelCollisionRouter` (Wall 4 + Law 3 zero-label collision router)
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
WT_API = Path("/tmp/wt_unified_api")
if WT_API.exists():
    sys.path.insert(0, str(WT_API))
sys.path.insert(0, str(ROOT))

from self_abstractor_api import (  # noqa: E402
    SpectralRLCTPhaseSwitch,
    UniversalVilleSwitch,
    ZeroLabelCollisionRouter,
    conformal_hypersphere_denoise,
    kraft_warp_margin_bits,
)

K562_TSV = Path("/workspace/TFin3D/pfmc2/.lentimpra_data/K562_averaged.tsv")
HEPG2_TSV = Path("/workspace/TFin3D/pfmc2/.lentimpra_data/HepG2_averaged.tsv")
CAGI5_DIR = Path("/tmp/human_mpra_snv_vep")

CAGI5_ELEMENT_CELL: Dict[str, str] = {
    "F9": "HepG2", "LDLR": "HepG2", "LDLR.2": "HepG2",
    "SORT1": "HepG2", "SORT1.2": "HepG2", "SORT1-flip": "HepG2",
    "PKLR-24h": "K562", "PKLR-48h": "K562", "BCL11A": "K562",
    "HBB": "K562", "HBG1": "K562", "GP1BA": "K562",
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_r(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return pearson_r(ra, rb)


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def paired_bootstrap_delta_r(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 800, seed: int = 42
) -> Dict[str, float]:
    n = len(y)
    obs = pearson_r(y, pred_b) - pearson_r(y, pred_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = pearson_r(y[idx], pred_b[idx]) - pearson_r(y[idx], pred_a[idx])
    sd = float(diffs.std())
    z = obs / max(sd, 1e-12)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "delta_r": round(obs, 5),
        "ci_lo": round(float(np.percentile(diffs, 2.5)), 5),
        "ci_hi": round(float(np.percentile(diffs, 97.5)), 5),
        "z_score": round(z, 2),
        "p_value": float(f"{p:.2e}"),
    }


def one_hot_encode_dna(seqs: List[str], seq_len: int = 200) -> np.ndarray:
    """Fast vectorized (N, 4, L) float32 one-hot encoding (A=0, C=1, G=2, T=3)."""
    n = len(seqs)
    lut = np.full(128, -1, dtype=np.int8)
    lut[ord("A")] = 0
    lut[ord("C")] = 1
    lut[ord("G")] = 2
    lut[ord("T")] = 3
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(n, seq_len)
    idx = lut[raw]
    oh = np.zeros((n, 4, seq_len), dtype=np.float32)
    for b in range(4):
        oh[:, b, :] = (idx == b)
    return oh


def reverse_complement_oh(oh: torch.Tensor) -> torch.Tensor:
    # A(0)<->T(3), C(1)<->G(2) and reverse spatial axis
    return torch.flip(oh, dims=[1, 2])


def extract_4mer_features(seqs: List[str]) -> np.ndarray:
    """Vectorized RC-symmetric canonical 4-mer + GC features (136 canonical 4-mers + GC = 137 features)."""
    n = len(seqs)
    L = len(seqs[0])
    lut = np.zeros(128, dtype=np.int32)
    lut[ord("C")] = 1
    lut[ord("G")] = 2
    lut[ord("T")] = 3
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(n, L)
    b = lut[raw]
    codes = (b[:, :-3] << 6) | (b[:, 1:-2] << 4) | (b[:, 2:-1] << 2) | b[:, 3:]
    # Map each 4-mer to its canonical RC representative
    rc_map = np.zeros(256, dtype=np.int32)
    canon_ids = {}
    for c in range(256):
        b0, b1, b2, b3 = (c >> 6) & 3, (c >> 4) & 3, (c >> 2) & 3, c & 3
        rc = ((3 - b3) << 6) | ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0)
        key = min(c, rc)
        if key not in canon_ids:
            canon_ids[key] = len(canon_ids)
        rc_map[c] = canon_ids[key]
    n_can = len(canon_ids)  # 136
    c_mapped = rc_map[codes]
    # Fast bincount per row via flat offsets
    row_off = np.arange(n, dtype=np.int64)[:, None] * n_can
    flat = (c_mapped + row_off).ravel()
    counts = np.bincount(flat, minlength=n * n_can).reshape(n, n_can).astype(np.float32)
    counts /= float(L - 3)
    gc = np.mean((b == 1) | (b == 2), axis=1, keepdims=True).astype(np.float32)
    return np.concatenate([counts, gc], axis=1)


def load_lentimpra_splits(
    tsv_path: Path,
    max_train: int = 24000,
    max_val: int = 4000,
    max_test: int = 6000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load official chromosome-fold splits (rev == 0, 200-bp core seq[15:215]) with zero leakage."""
    tr_s, tr_y = [], []
    va_s, va_y = [], []
    te_s, te_y = [], []
    with open(tsv_path, "r") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row["rev"] != "0":
                continue
            seq = row["seq"].strip().upper()
            if len(seq) < 215:
                continue
            core = seq[15:215]
            if len(core) != 200 or not set(core).issubset({"A", "C", "G", "T"}):
                continue
            y = float(row["mean_value"])
            fold = int(row["fold"])
            if fold <= 8:
                tr_s.append(core)
                tr_y.append(y)
            elif fold == 9:
                va_s.append(core)
                va_y.append(y)
            elif fold == 10:
                te_s.append(core)
                te_y.append(y)

    rng = np.random.default_rng(seed)

    def _sub(ss, yy, cap):
        if len(ss) <= cap:
            return ss, np.asarray(yy, dtype=np.float32)
        idx = rng.choice(len(ss), size=cap, replace=False)
        return [ss[int(i)] for i in idx], np.asarray([yy[int(i)] for i in idx], dtype=np.float32)

    tr_s, tr_y = _sub(tr_s, tr_y, max_train)
    va_s, va_y = _sub(va_s, va_y, max_val)
    te_s, te_y = _sub(te_s, te_y, max_test)
    return {"tr_s": tr_s, "tr_y": tr_y, "va_s": va_s, "va_y": va_y, "te_s": te_s, "te_y": te_y}


def load_cagi5_snvs() -> Dict[str, Any]:
    """Load all 15,341 exact ref-verified GRCh38 Kircher 2019 / CAGI5 saturation mutagenesis SNVs."""
    refs = json.loads((CAGI5_DIR / "kircher2019_ref_seqs.json").read_text())
    ref_seqs, alt_seqs, coefs, elements, cells = [], [], [], [], []
    with gzip.open(CAGI5_DIR / "elements.tsv.gz", "rt") as f:
        _ = f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 11:
                continue
            _chrom, pos_s, ref_b, alt_b, _bc, _dna, _rna, coef_s, _pval_s, el, rel = p[:11]
            if rel != "GRCh38" or el not in CAGI5_ELEMENT_CELL or el not in refs:
                continue
            if len(ref_b) != 1 or len(alt_b) != 1 or ref_b not in "ACGT" or alt_b not in "ACGT":
                continue
            info = refs[el]
            seq_full = info["seq"].upper()
            idx = int(pos_s) - int(info["seq_start1"])
            if idx < 100 or idx + 100 > len(seq_full) or seq_full[idx] != ref_b:
                continue
            w_ref = seq_full[idx - 100 : idx + 100]
            if len(w_ref) != 200 or not set(w_ref).issubset({"A", "C", "G", "T"}):
                continue
            w_alt = w_ref[:100] + alt_b + w_ref[101:]
            ref_seqs.append(w_ref)
            alt_seqs.append(w_alt)
            coefs.append(float(coef_s))
            elements.append(el)
            cells.append(CAGI5_ELEMENT_CELL[el])
    return {
        "ref_seqs": ref_seqs,
        "alt_seqs": alt_seqs,
        "coef": np.asarray(coefs, dtype=np.float64),
        "element": np.asarray(elements),
        "cell": np.asarray(cells),
    }


def make_neutral_flank_clutter_pairs(n_pairs: int = 1000, seed: int = 999) -> Tuple[List[str], List[str]]:
    """Generate 1-bp random neutral DNA pairs (uniform random 200-bp background -> pure SNV clutter check!)."""
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    ref_s, alt_s = [], []
    for _ in range(n_pairs):
        seq = bases[rng.integers(0, 4, size=200)]
        r_str = "".join(seq)
        orig = seq[100]
        alts = [b for b in "ACGT" if b != orig]
        seq[100] = alts[int(rng.integers(0, 3))]
        ref_s.append(r_str)
        alt_s.append("".join(seq))
    return ref_s, alt_s


# ==============================================================================
# MODELS: BLACKBOX CNN & TRAIN-ONLY FLUID WORMHOLE MOTIF SCANNER
# ==============================================================================
class BlackboxDilatedCNN(nn.Module):
    """Strong RC-equivariant multi-scale dilated Conv1D baseline (~72k params)."""

    def __init__(self, c: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, c, kernel_size=11, padding=5), nn.BatchNorm1d(c), nn.GELU())
        self.b1 = nn.Sequential(nn.Conv1d(c, c, kernel_size=5, padding=2), nn.BatchNorm1d(c), nn.GELU())
        self.b2 = nn.Sequential(nn.Conv1d(c, c, kernel_size=5, padding=4, dilation=2), nn.BatchNorm1d(c), nn.GELU())
        self.b3 = nn.Sequential(nn.Conv1d(c, c, kernel_size=5, padding=8, dilation=4), nn.BatchNorm1d(c), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * c, c), nn.GELU(), nn.Dropout(0.15), nn.Linear(c, 1))

    def _fwd_one(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = h + self.b1(h)
        h = h + self.b2(h)
        h = h + self.b3(h)
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(feat).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self._fwd_one(x) + self._fwd_one(reverse_complement_oh(x)))


class FluidWormholeScanner(nn.Module):
    """Train-only Fluid Wormhole: 1-layer RC-equivariant 9-bp biophysical conv bank + smooth MLP head.
    Used ONLY transiently on `train` (zero val peeking!) to discover de novo motifs, then DROPPED!
    """

    def __init__(self, n_filters: int = 96, k_len: int = 9) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, kernel_size=k_len, padding=0)
        self.bn = nn.BatchNorm1d(n_filters)
        self.mlp = nn.Sequential(nn.Linear(2 * n_filters, 64), nn.SiLU(), nn.Linear(64, 1))

    def _scan(self, x: torch.Tensor) -> torch.Tensor:
        # RC-symmetric pooled energy per filter
        z_f = F.gelu(self.bn(self.conv(x)))
        z_r = F.gelu(self.bn(self.conv(reverse_complement_oh(x))))
        z_cat = torch.cat([z_f, z_r], dim=-1)
        lse = torch.logsumexp(2.0 * z_cat, dim=-1) / 2.0
        mean_p = z_cat.mean(dim=-1)
        return torch.cat([lse, mean_p], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self._scan(x)).squeeze(-1)


def train_torch_model(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int = 18,
    bs: int = 256,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cuda",
) -> nn.Module:
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_loss = float("inf")
    best_st = None
    n = len(X_tr)
    for _ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            xb = torch.tensor(X_tr[idx], dtype=torch.float32, device=device)
            yb = torch.tensor(y_tr[idx], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        va_preds = predict_torch(model, X_va, device=device)
        va_loss = float(np.mean((va_preds - y_va) ** 2))
        if va_loss < best_loss:
            best_loss = va_loss
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_st is not None
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return model


@torch.no_grad()
def predict_torch(model: nn.Module, X: np.ndarray, device: str = "cuda", bs: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i : i + bs], dtype=torch.float32, device=device)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


@torch.no_grad()
def scan_biophysical_pwms_rc(
    X_oh: np.ndarray,
    W_pwm: np.ndarray,
    beta: float = 2.0,
    device: str = "cuda",
    bs: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact RC-symmetric Boltzmann log-sum-exp (peak affinity) + ReLU occupancy scan
    plus RC strand asymmetry diagnostic (for Wall 4 zero-label routing!)."""
    wt = torch.tensor(W_pwm, dtype=torch.float32, device=device)  # (K, 4, L_k)
    wt_rc = torch.flip(wt, dims=[1, 2])
    feats, rc_asym = [], []
    for i in range(0, len(X_oh), bs):
        xb = torch.tensor(X_oh[i : i + bs], dtype=torch.float32, device=device)
        sf = F.conv1d(xb, wt)
        sr = F.conv1d(xb, wt_rc)
        lse_f = torch.logsumexp(beta * sf, dim=-1) / beta
        lse_r = torch.logsumexp(beta * sr, dim=-1) / beta
        # Exact RC-invariant peak binding energy + mean positive occupancy (multi-site additive sum)
        lse_both = torch.logaddexp(beta * lse_f, beta * lse_r) / beta
        occ_both = 0.5 * (F.relu(sf - 0.5).mean(dim=-1) + F.relu(sr - 0.5).mean(dim=-1))
        feats.append(torch.cat([lse_both, occ_both], dim=-1).cpu().numpy())
        rc_asym.append(torch.mean(torch.abs(lse_f - lse_r), dim=-1).cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float64), np.concatenate(rc_asym, axis=0).astype(np.float64)


def ridge_fit_pred(X_tr: np.ndarray, y_tr: np.ndarray, lam: float = 10.0) -> Tuple[np.ndarray, float]:
    n, p = X_tr.shape
    xm = X_tr.mean(axis=0)
    xs = X_tr.std(axis=0) + 1e-8
    Xn = (X_tr - xm) / xs
    ym = float(y_tr.mean())
    yc = y_tr - ym
    w_n = np.linalg.solve(Xn.T @ Xn + lam * np.eye(p), Xn.T @ yc)
    w = w_n / xs
    b = ym - float(np.dot(xm, w))
    return w.astype(np.float64), float(b)


def gaussian_nll_bits(y_true: np.ndarray, y_pred: np.ndarray, sigma2: float) -> float:
    s2 = max(float(sigma2), 1e-6)
    n = len(y_true)
    mse = float(np.mean((y_true - y_pred) ** 2))
    return float(0.5 * n * (math.log(2.0 * math.pi * s2) + mse / s2) / math.log(2.0))


def build_fluid_wormhole_crystal(
    X_oh_tr: np.ndarray,
    F4_tr: np.ndarray,
    y_tr: np.ndarray,
    X_oh_va: np.ndarray,
    F4_va: np.ndarray,
    y_va: np.ndarray,
    hypersphere_mode: str = "none",  # "none" | "pwm_only_refit" | "blind_linear_shrink"
    alpha_kraft: float = 0.05,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Law 1 + Law 2 + optional Conformal Hypersphere Denoising -> Pure Biophysical Crystal (ZERO val peeking!)."""
    t0 = time.perf_counter()
    # Internal 85/15 train split for Fluid Wormhole training & PWM/feature selection (val fold 9 is UNTOUCHED!)
    n_in = int(0.85 * len(y_tr))
    X_in_fit, y_in_fit = X_oh_tr[:n_in], y_tr[:n_in]
    X_in_val, y_in_val = X_oh_tr[n_in:], y_tr[n_in:]

    # Stage 1: Train compact Fluid Wormhole strictly on internal train split
    wormhole = train_torch_model(
        FluidWormholeScanner(n_filters=96, k_len=9),
        X_in_fit, y_in_fit, X_in_val, y_in_val,
        epochs=16, bs=256, lr=3e-3, seed=seed, device=device,
    )

    # Extract raw 9-bp conv filters -> zero-mean per position (gauge-canonical PWM energies!)
    W_raw = wormhole.conv.weight.detach().cpu().numpy().astype(np.float64)  # (96, 4, 9)
    W_raw = W_raw - np.mean(W_raw, axis=1, keepdims=True)

    # Optional Conformal Hypersphere Noise-Push-Out on PWM flank weights
    if hypersphere_mode in ("pwm_only_refit", "blind_linear_shrink"):
        W_den = np.zeros_like(W_raw)
        n_pwm_zeroed = 0
        for m_i in range(W_raw.shape[0]):
            wm = W_raw[m_i]
            mad = float(np.median(np.abs(wm))) * 1.4826 + 1e-6
            # Gentle push-out on PWM weights (zeroes weak flank noise while preserving core consensus!)
            se_scale = 0.22 if hypersphere_mode == "pwm_only_refit" else 0.28
            d_out = conformal_hypersphere_denoise(wm, se=se_scale * mad, alpha=0.10, mode="l1_soft")
            w_clean = d_out["compressed"]
            w_clean = w_clean - np.mean(w_clean, axis=0, keepdims=True)
            W_den[m_i] = w_clean
            n_pwm_zeroed += d_out["n_zeroed"]
        W_pwm_all = W_den
    else:
        W_pwm_all = W_raw
        n_pwm_zeroed = 0

    # Keep only non-degenerate active PWMs & prune duplicates (correlation > 0.90) on internal train!
    norms = np.linalg.norm(W_pwm_all.reshape(W_pwm_all.shape[0], -1), axis=1)
    keep_nz = np.where(norms > 0.15)[0]
    if len(keep_nz) == 0:
        keep_nz = np.argsort(norms)[::-1][:16].copy()
    W_cand = W_pwm_all[keep_nz]
    W_cand = W_cand / np.maximum(np.linalg.norm(W_cand.reshape(len(W_cand), -1), axis=1)[:, None, None], 1e-6) * 2.5

    # Scan internal train to rank PWMs (using peak-affinity block [:len(W_cand)]) & pick top-64 non-redundant motifs
    E_in_full, _ = scan_biophysical_pwms_rc(X_in_fit, W_cand, beta=2.0, device=device)
    E_in_fit = E_in_full[:, : len(W_cand)]
    E_c = E_in_fit - E_in_fit.mean(axis=0, keepdims=True)
    E_s = E_c / (E_c.std(axis=0, keepdims=True) + 1e-8)
    y_c = y_in_fit - y_in_fit.mean()
    marg_r = np.abs((E_s.T @ y_c) / (len(y_c) * (y_c.std() + 1e-8)))
    order = np.argsort(marg_r)[::-1].copy()
    sel_motifs: List[int] = []
    for idx in order:
        if len(sel_motifs) >= 64:
            break
        if all(abs(float(np.mean(E_s[:, idx] * E_s[:, j]))) < 0.92 for j in sel_motifs):
            sel_motifs.append(int(idx))
    W_final = W_cand[sel_motifs]

    # Build full Crystal design matrix on full train (ZERO val peeking!)
    E_tr, _ = scan_biophysical_pwms_rc(X_oh_tr, W_final, beta=2.0, device=device)
    E_va, rc_asym_va = scan_biophysical_pwms_rc(X_oh_va, W_final, beta=2.0, device=device)

    # Top-24 synergistic pairwise products among top-12 motifs (computed strictly on train!)
    n_top_int = min(12, W_final.shape[0])
    pair_idx: List[Tuple[int, int]] = []
    for a in range(n_top_int):
        for b in range(a + 1, n_top_int):
            pair_idx.append((a, b))
    E_tr_z = (E_tr - E_tr.mean(axis=0, keepdims=True)) / (E_tr.std(axis=0, keepdims=True) + 1e-8)
    E_va_z = (E_va - E_tr.mean(axis=0, keepdims=True)) / (E_tr.std(axis=0, keepdims=True) + 1e-8)
    P_tr_all = np.column_stack([E_tr_z[:, a] * E_tr_z[:, b] for a, b in pair_idx]) if pair_idx else np.zeros((len(y_tr), 0))
    P_va_all = np.column_stack([E_va_z[:, a] * E_va_z[:, b] for a, b in pair_idx]) if pair_idx else np.zeros((len(y_va), 0))

    p_corr = np.abs(P_tr_all[:n_in].T @ (y_in_fit - y_in_fit.mean())) / (n_in * (y_in_fit.std() + 1e-8))
    top_p = np.argsort(p_corr)[::-1][:24].copy().tolist()
    sel_pairs = [pair_idx[i] for i in top_p]

    # Combine Crystal features: de novo Boltzmann PWMs (peak + occupancy) + top pairs + canonical 4-mers
    Phi_tr = np.concatenate([E_tr, P_tr_all[:, top_p], F4_tr], axis=1)
    Phi_va = np.concatenate([E_va, P_va_all[:, top_p], F4_va], axis=1)

    w_crys, b_crys = ridge_fit_pred(Phi_tr, y_tr, lam=25.0)
    if hypersphere_mode == "blind_linear_shrink":
        res_tr = y_tr - (Phi_tr @ w_crys + b_crys)
        sig_tr = float(np.std(res_tr))
        feat_sd = np.std(Phi_tr, axis=0) + 1e-8
        se_w = sig_tr / (math.sqrt(len(y_tr)) * feat_sd)
        den_w = conformal_hypersphere_denoise(w_crys, se=se_w, alpha=0.05, mode="l1_soft")
        w_crys = den_w["compressed"]
        b_crys = float(np.mean(y_tr - Phi_tr @ w_crys))
        n_w_zeroed = int(den_w["n_zeroed"])
    else:
        n_w_zeroed = 0

    pred_tr = Phi_tr @ w_crys + b_crys
    pred_va = Phi_va @ w_crys + b_crys
    k_eff = int(np.sum(np.abs(w_crys) > 1e-9)) + 1

    # Stage 3: DROP THE FLUID WORMHOLE! Gate SINGLE unwound endpoint (K_out=1) ONCE on untouched val
    #          under Law 2's exact held-out predictive Kraft gate (NO double-counting in-sample BIC on val!).
    y_mean_tr = float(np.mean(y_tr))
    s2_null = max(float(np.var(y_tr)), 1e-6)
    # Exact out-of-sample Gaussian log-likelihood ratio in bits at null noise scale s2_null:
    # under H0, any overfit train model has E[val_nll_null - val_nll_crys] <= 0!
    val_nll_null = gaussian_nll_bits(y_va, np.full(len(y_va), y_mean_tr), s2_null)
    val_nll_crys = gaussian_nll_bits(y_va, pred_va, s2_null)
    delta_mdl_val = float(val_nll_null - val_nll_crys)
    kraft_thr = kraft_warp_margin_bits(k_out=1, warp_idx=1, alpha_warp=alpha_kraft)
    accepted = bool(delta_mdl_val > kraft_thr)

    # Also compute Wall 6 Spectral d_eff diagnostic on Phi_tr!
    spec_diag = SpectralRLCTPhaseSwitch.spectral_fluid_complexity(
        (Phi_tr[:2000] - Phi_tr[:2000].mean(axis=0)) / (Phi_tr[:2000].std(axis=0) + 1e-8),
        tau2=0.05, sigma2=1.0,
    )

    # Pack clean pure-Crystal predictor (NO Fluid Wormhole weights used inside!)
    e_tr_mean = E_tr.mean(axis=0, keepdims=True)
    e_tr_std = E_tr.std(axis=0, keepdims=True) + 1e-8

    def _predict_pure_crystal(X_oh_ev: np.ndarray, F4_ev: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not accepted:
            return np.full(len(X_oh_ev), y_mean_tr), np.zeros((len(X_oh_ev), 1)), np.zeros(len(X_oh_ev))
        E_ev, asym_ev = scan_biophysical_pwms_rc(X_oh_ev, W_final, beta=2.0, device=device)
        E_ev_z = (E_ev - e_tr_mean) / e_tr_std
        P_ev = np.column_stack([E_ev_z[:, a] * E_ev_z[:, b] for a, b in sel_pairs]) if sel_pairs else np.zeros((len(X_oh_ev), 0))
        Phi_ev = np.concatenate([E_ev, P_ev, F4_ev], axis=1)
        contribs = Phi_ev * w_crys[None, :]
        return (Phi_ev @ w_crys + b_crys).astype(np.float64), contribs, asym_ev

    return {
        "accepted": accepted,
        "delta_mdl_val_bits": delta_mdl_val,
        "kraft_threshold_bits": kraft_thr,
        "k_eff_linear": k_eff,
        "n_pwms": int(W_final.shape[0]),
        "n_total_params": int(k_eff + np.sum(np.abs(W_final) > 1e-9)),
        "n_pwm_entries_zeroed": int(n_pwm_zeroed),
        "n_linear_weights_zeroed": int(n_w_zeroed),
        "spectral_deff": spec_diag["d_eff"],
        "spectral_d_ambient": spec_diag["d_ambient"],
        "predict_fn": _predict_pure_crystal,
        "wormhole_model": wormhole,
        "val_r2": r2_score_np(y_va, pred_va) if accepted else 0.0,
        "wall_seconds": float(time.perf_counter() - t0),
    }


def main() -> None:
    t0_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Flagship Real Human Consolidation Benchmark] device={device}", flush=True)

    # 1. Load real human K562, HepG2, CAGI5 (15,341 SNVs), and Neutral Flank Clutter pairs
    k562 = load_lentimpra_splits(K562_TSV, max_train=24000, max_val=4000, max_test=6000, seed=42)
    hepg2 = load_lentimpra_splits(HEPG2_TSV, max_train=2000, max_val=1000, max_test=4000, seed=42)
    cagi5 = load_cagi5_snvs()
    flank_ref, flank_alt = make_neutral_flank_clutter_pairs(n_pairs=1000, seed=999)
    print(
        f"Loaded K562 (tr={len(k562['tr_y'])}, va={len(k562['va_y'])}, te={len(k562['te_y'])}), "
        f"HepG2 held-out={len(hepg2['te_y'])}, CAGI5={len(cagi5['coef']):,} SNVs "
        f"(K562={int(np.sum(cagi5['cell']=='K562')):,}, HepG2={int(np.sum(cagi5['cell']=='HepG2')):,})",
        flush=True,
    )

    # Pre-encode sequences once
    X_tr = one_hot_encode_dna(k562["tr_s"])
    X_va = one_hot_encode_dna(k562["va_s"])
    X_te = one_hot_encode_dna(k562["te_s"])
    F4_tr = extract_4mer_features(k562["tr_s"])
    F4_va = extract_4mer_features(k562["va_s"])
    F4_te = extract_4mer_features(k562["te_s"])

    X_hep_te = one_hot_encode_dna(hepg2["te_s"])
    F4_hep_te = extract_4mer_features(hepg2["te_s"])

    m_cagi_k = cagi5["cell"] == "K562"
    m_cagi_h = cagi5["cell"] == "HepG2"
    X_cagi_k_ref = one_hot_encode_dna([cagi5["ref_seqs"][i] for i in np.where(m_cagi_k)[0]])
    X_cagi_k_alt = one_hot_encode_dna([cagi5["alt_seqs"][i] for i in np.where(m_cagi_k)[0]])
    F4_cagi_k_ref = extract_4mer_features([cagi5["ref_seqs"][i] for i in np.where(m_cagi_k)[0]])
    F4_cagi_k_alt = extract_4mer_features([cagi5["alt_seqs"][i] for i in np.where(m_cagi_k)[0]])
    y_cagi_k = cagi5["coef"][m_cagi_k]

    X_cagi_h_ref = one_hot_encode_dna([cagi5["ref_seqs"][i] for i in np.where(m_cagi_h)[0]])
    X_cagi_h_alt = one_hot_encode_dna([cagi5["alt_seqs"][i] for i in np.where(m_cagi_h)[0]])
    F4_cagi_h_ref = extract_4mer_features([cagi5["ref_seqs"][i] for i in np.where(m_cagi_h)[0]])
    F4_cagi_h_alt = extract_4mer_features([cagi5["alt_seqs"][i] for i in np.where(m_cagi_h)[0]])
    y_cagi_h = cagi5["coef"][m_cagi_h]

    X_fl_ref = one_hot_encode_dna(flank_ref)
    X_fl_alt = one_hot_encode_dna(flank_alt)
    F4_fl_ref = extract_4mer_features(flank_ref)
    F4_fl_alt = extract_4mer_features(flank_alt)

    # --------------------------------------------------------------------------
    # PART A: K562 HELD-OUT FOLD 10 + KIRCHER 2019 CAGI5 VEP + FLANK CLUTTER
    # --------------------------------------------------------------------------
    print("\n=== PART A: Real Human K562 lentiMPRA (Fold 10) + CAGI5 K562 (7,150 SNVs) + Flank Clutter ===", flush=True)
    y_tr, y_va, y_te = k562["tr_y"].astype(np.float64), k562["va_y"].astype(np.float64), k562["te_y"].astype(np.float64)
    rare_hi_te = y_te >= float(np.quantile(y_te, 0.90))

    # 1. Explicit Additive 4-mer Ridge Ceiling
    w_add, b_add = ridge_fit_pred(F4_tr, y_tr, lam=10.0)
    p_te_add = F4_te @ w_add + b_add
    d_cagi_k_add = (F4_cagi_k_alt @ w_add) - (F4_cagi_k_ref @ w_add)
    d_fl_add = (F4_fl_alt @ w_add) - (F4_fl_ref @ w_add)

    # 2. Strong Blackbox RC-Dilated CNN (~72k params)
    cnn = train_torch_model(
        BlackboxDilatedCNN(c=64), X_tr, k562["tr_y"], X_va, k562["va_y"],
        epochs=18, bs=256, lr=2.5e-3, seed=42, device=device,
    )
    n_cnn_params = sum(p.numel() for p in cnn.parameters())
    p_te_cnn = predict_torch(cnn, X_te, device=device)
    p_va_cnn = predict_torch(cnn, X_va, device=device)
    d_cagi_k_cnn = predict_torch(cnn, X_cagi_k_alt, device=device) - predict_torch(cnn, X_cagi_k_ref, device=device)
    d_fl_cnn = predict_torch(cnn, X_fl_alt, device=device) - predict_torch(cnn, X_fl_ref, device=device)

    # 3. Law-1 FluidWormhole -> Pure Biophysical Crystal (calibrated, no hypersphere shrink)
    fw_pure = build_fluid_wormhole_crystal(
        X_tr, F4_tr, y_tr, X_va, F4_va, y_va, hypersphere_mode="none", seed=42, device=device,
    )
    p_te_pure, contribs_te_pure, asym_te_pure = fw_pure["predict_fn"](X_te, F4_te)
    p_va_pure, contribs_va_pure, asym_va_pure = fw_pure["predict_fn"](X_va, F4_va)
    d_cagi_k_pure = fw_pure["predict_fn"](X_cagi_k_alt, F4_cagi_k_alt)[0] - fw_pure["predict_fn"](X_cagi_k_ref, F4_cagi_k_ref)[0]
    d_fl_pure = fw_pure["predict_fn"](X_fl_alt, F4_fl_alt)[0] - fw_pure["predict_fn"](X_fl_ref, F4_fl_ref)[0]

    # 4a. Conformal Hypersphere PWM-Only + Clean Ridge Refit (properly calibrated!)
    fw_hs_pwm = build_fluid_wormhole_crystal(
        X_tr, F4_tr, y_tr, X_va, F4_va, y_va, hypersphere_mode="pwm_only_refit", seed=42, device=device,
    )
    p_te_hsp, _, _ = fw_hs_pwm["predict_fn"](X_te, F4_te)
    d_cagi_k_hsp = fw_hs_pwm["predict_fn"](X_cagi_k_alt, F4_cagi_k_alt)[0] - fw_hs_pwm["predict_fn"](X_cagi_k_ref, F4_cagi_k_ref)[0]
    d_fl_hsp = fw_hs_pwm["predict_fn"](X_fl_alt, F4_fl_alt)[0] - fw_hs_pwm["predict_fn"](X_fl_ref, F4_fl_ref)[0]

    # 4b. Honest Negative Ablation: Blind L1-Soft Hypersphere Shrinkage on Correlated Ridge Weights (no refit)
    fw_hs_blind = build_fluid_wormhole_crystal(
        X_tr, F4_tr, y_tr, X_va, F4_va, y_va, hypersphere_mode="blind_linear_shrink", seed=42, device=device,
    )
    p_te_hsb, _, _ = fw_hs_blind["predict_fn"](X_te, F4_te)
    d_cagi_k_hsb = fw_hs_blind["predict_fn"](X_cagi_k_alt, F4_cagi_k_alt)[0] - fw_hs_blind["predict_fn"](X_cagi_k_ref, F4_cagi_k_ref)[0]
    d_fl_hsb = fw_hs_blind["predict_fn"](X_fl_alt, F4_fl_alt)[0] - fw_hs_blind["predict_fn"](X_fl_ref, F4_fl_ref)[0]

    # Pick the val-selected PureCrystal (pure vs pwm_only_refit strictly on fold-9 val — ZERO test peeking!)
    fw_best = fw_hs_pwm if fw_hs_pwm["val_r2"] > fw_pure["val_r2"] else fw_pure
    p_te_best, contribs_te_best, asym_te_best = fw_best["predict_fn"](X_te, F4_te)
    p_va_best, contribs_va_best, asym_va_best = fw_best["predict_fn"](X_va, F4_va)
    d_cagi_k_best = fw_best["predict_fn"](X_cagi_k_alt, F4_cagi_k_alt)[0] - fw_best["predict_fn"](X_cagi_k_ref, F4_cagi_k_ref)[0]
    d_fl_best = fw_best["predict_fn"](X_fl_alt, F4_fl_alt)[0] - fw_best["predict_fn"](X_fl_ref, F4_fl_ref)[0]

    # 5. Crystal + Residual Fluid Tail (blended strictly via val fold 9!)
    wh_va = predict_torch(fw_best["wormhole_model"], X_va, device=device)
    wh_te = predict_torch(fw_best["wormhole_model"], X_te, device=device)
    wh_cagi_k = predict_torch(fw_best["wormhole_model"], X_cagi_k_alt, device=device) - predict_torch(fw_best["wormhole_model"], X_cagi_k_ref, device=device)
    wh_fl = predict_torch(fw_best["wormhole_model"], X_fl_alt, device=device) - predict_torch(fw_best["wormhole_model"], X_fl_ref, device=device)
    r_va_c = y_va - p_va_best
    d_va_wh = wh_va - p_va_best
    alpha_tail = float(np.clip(np.dot(r_va_c, d_va_wh) / max(float(np.dot(d_va_wh, d_va_wh)), 1e-8), 0.0, 1.0))
    p_te_plus = p_te_best + alpha_tail * (wh_te - p_te_best)
    d_cagi_k_plus = d_cagi_k_best + alpha_tail * (wh_cagi_k - d_cagi_k_best)
    d_fl_plus = d_fl_best + alpha_tail * (wh_fl - d_fl_best)

    def _eval_part_a(name: str, p_te: np.ndarray, d_cagi: np.ndarray, d_fl: np.ndarray, n_params: int) -> Dict[str, Any]:
        err = np.abs(y_te - p_te)
        pred_sd = max(float(np.std(p_te)), 1e-6)
        raw_clutter = float(np.std(d_fl))
        norm_clutter = raw_clutter / pred_sd
        row = {
            "k562_test_r2": r2_score_np(y_te, p_te),
            "k562_test_r": pearson_r(y_te, p_te),
            "k562_top10_rmse": float(np.sqrt(np.mean((y_te[rare_hi_te] - p_te[rare_hi_te]) ** 2))),
            "k562_cat_err_gt1": float(np.mean(err > 1.0)),
            "cagi5_k562_pearson_r": pearson_r(y_cagi_k, d_cagi),
            "cagi5_k562_spearman_r": spearman_r(y_cagi_k, d_cagi),
            "neutral_flank_clutter_sd": raw_clutter,
            "norm_flank_clutter": norm_clutter,
            "n_params": int(n_params),
        }
        print(
            f"  {name:34s} | K562 R2={row['k562_test_r2']:.4f} (r={row['k562_test_r']:.4f}) "
            f"| CAGI5_K562 r={row['cagi5_k562_pearson_r']:.4f} (rho={row['cagi5_k562_spearman_r']:.4f}) "
            f"| Clutter={row['norm_flank_clutter']:.4f} | params={n_params:6d}",
            flush=True,
        )
        return row

    part_a = {
        "Additive_4mer_Ceiling": _eval_part_a("Additive_4mer_Ceiling", p_te_add, d_cagi_k_add, d_fl_add, len(w_add) + 1),
        "Blackbox_DilatedCNN": _eval_part_a("Blackbox_DilatedCNN", p_te_cnn, d_cagi_k_cnn, d_fl_cnn, n_cnn_params),
        "FluidWormhole_PureCrystal": _eval_part_a("FluidWormhole_PureCrystal", p_te_pure, d_cagi_k_pure, d_fl_pure, fw_pure["n_total_params"]),
        "FluidWormhole_HyperspherePWM": _eval_part_a("FluidWormhole_HyperspherePWM", p_te_hsp, d_cagi_k_hsp, d_fl_hsp, fw_hs_pwm["n_total_params"]),
        "FluidWormhole_BlindShrink_Ablation": _eval_part_a("FluidWormhole_BlindShrink_Ablation", p_te_hsb, d_cagi_k_hsb, d_fl_hsb, fw_hs_blind["n_total_params"]),
        "FluidWormhole_CrystalPlusTail": _eval_part_a("FluidWormhole_CrystalPlusTail", p_te_plus, d_cagi_k_plus, d_fl_plus, fw_best["n_total_params"] + sum(p.numel() for p in fw_best["wormhole_model"].parameters())),
    }
    boot_pure_vs_add = paired_bootstrap_delta_r(y_cagi_k, d_cagi_k_add, d_cagi_k_pure)
    boot_pure_vs_cnn = paired_bootstrap_delta_r(y_cagi_k, d_cagi_k_cnn, d_cagi_k_pure)
    boot_plus_vs_cnn = paired_bootstrap_delta_r(y_cagi_k, d_cagi_k_cnn, d_cagi_k_plus)
    part_a["bootstrap_cagi5_k562"] = {
        "PureCrystal_vs_Additive": boot_pure_vs_add,
        "PureCrystal_vs_BlackboxCNN": boot_pure_vs_cnn,
        "CrystalPlusTail_vs_BlackboxCNN": boot_plus_vs_cnn,
    }
    part_a["hypersphere_compression"] = {
        "pwm_only_zeroed": fw_hs_pwm["n_pwm_entries_zeroed"],
        "blind_shrink_linear_zeroed": fw_hs_blind["n_linear_weights_zeroed"],
        "pure_k_eff_linear": fw_pure["k_eff_linear"],
        "spectral_deff": fw_pure["spectral_deff"],
        "spectral_d_ambient": fw_pure["spectral_d_ambient"],
        "delta_mdl_val_bits": fw_pure["delta_mdl_val_bits"],
        "val_selected_crystal": "FluidWormhole_HyperspherePWM" if fw_best is fw_hs_pwm else "FluidWormhole_PureCrystal",
    }
    print(
        f"  CAGI5 Paired Bootstrap: PureCrystal vs Additive Δr={boot_pure_vs_add['delta_r']:+.4f} (p={boot_pure_vs_add['p_value']}) | "
        f"PureCrystal vs CNN Δr={boot_pure_vs_cnn['delta_r']:+.4f} (p={boot_pure_vs_cnn['p_value']}) | "
        f"Crystal+Tail vs CNN Δr={boot_plus_vs_cnn['delta_r']:+.4f} (p={boot_plus_vs_cnn['p_value']})",
        flush=True,
    )

    # Strict 5x Label-Permuted Null Control on real K562!
    print("  Running 5x Label-Permuted K562 Null Control...", flush=True)
    null_fp = 0
    for kn in range(5):
        rng_n = np.random.default_rng(7700 + kn)
        fw_n = build_fluid_wormhole_crystal(
            X_tr[:6000], F4_tr[:6000], rng_n.permutation(y_tr[:6000]),
            X_va[:2000], F4_va[:2000], rng_n.permutation(y_va[:2000]),
            hypersphere_mode="none", seed=7700 + kn, device=device,
        )
        if fw_n["accepted"]:
            null_fp += 1
    part_a["label_permuted_null_5x"] = {"n_trials": 5, "false_accepts": null_fp, "fwer": float(null_fp / 5.0)}
    print(f"  5x Label-Permuted K562 Null FWER: {100*null_fp/5.0:.1f}% ({null_fp}/5)", flush=True)

    # --------------------------------------------------------------------------
    # PART B: CROSS-CELL-TYPE K562 -> HepG2 ONLINE ITSA (`UniversalVilleSwitch`)
    #         + ZERO-SHOT HepG2 CAGI5 VEP (8,191 SNVs) + K562 STATIONARY NULL!
    # --------------------------------------------------------------------------
    print("\n=== PART B: Cross-Cell-Type K562 -> HepG2 Online ITSA (UniversalVilleSwitch) + 8,191 HepG2 CAGI5 SNVs ===", flush=True)
    y_hep_te = hepg2["te_y"].astype(np.float64)
    p_hep_static, C_hep, _ = fw_best["predict_fn"](X_hep_te, F4_hep_te)
    p_k562_null_static, C_knull, _ = fw_best["predict_fn"](X_te[:4000], F4_te[:4000])
    y_k562_null = y_te[:4000]
    sigma0_k562 = float(np.std(y_va - p_va_best))

    active_cols = np.argsort(np.std(contribs_va_best, axis=0))[::-1][:32].copy()
    Z_hep = C_hep[:, active_cols]
    Z_knull = C_knull[:, active_cols]
    z_sc = np.std(contribs_va_best[:, active_cols], axis=0) + 1e-6
    Z_hep = Z_hep / z_sc[None, :]
    Z_knull = Z_knull / z_sc[None, :]

    p_ch_ref, C_ch_ref, _ = fw_best["predict_fn"](X_cagi_h_ref, F4_cagi_h_ref)
    p_ch_alt, C_ch_alt, _ = fw_best["predict_fn"](X_cagi_h_alt, F4_cagi_h_alt)
    Z_ch_diff = (C_ch_alt[:, active_cols] - C_ch_ref[:, active_cols]) / z_sc[None, :]
    d_cagi_h_static = p_ch_alt - p_ch_ref

    def _run_cell_itsa(Z: np.ndarray, p0: np.ndarray, y: np.ndarray, mode: str) -> Tuple[Dict[str, float], np.ndarray]:
        n = len(y)
        mu_out = np.zeros(n)
        w_ad = np.zeros(Z.shape[1], dtype=np.float64)
        b_ad = 0.0
        # 4 cell-shift prototypes (offset/scale) + 1 causal shadow-TTT = 5 exact Ville alternatives!
        regimes = [(-0.35, 0.90), (+0.35, 0.90), (0.0, 0.70), (0.0, 1.30)]
        sw = UniversalVilleSwitch(n_alts=len(regimes) + 1)
        lr = 0.025

        for t in range(n):
            m0 = float(p0[t])
            zt = Z[t]
            mu_ttt = m0 + float(np.dot(w_ad, zt) + b_ad)
            alt_mus = [r[1] * m0 + r[0] for r in regimes] + [mu_ttt]
            pw = sw.posterior_alt_weights()
            mu_h1 = float(np.dot(pw, alt_mus))

            if mode == "Static_K562":
                pred = m0
            elif mode == "Continuous_TTT":
                pred = mu_ttt
            elif mode == "UniversalVille_Hard":
                pred = mu_h1 if sw.hard_ville_triggered(alpha=0.02) else m0
            elif mode == "UniversalVille_BayesSwitch":
                w_sh = sw.bayes_shift_weight(prior_shift=0.02)
                pred = (1.0 - w_sh) * m0 + w_sh * mu_h1
            else:
                raise ValueError(mode)

            mu_out[t] = pred
            yt = float(y[t])
            sw.update_gaussian(yt, mu0=m0, alt_mus=alt_mus, sigma0=sigma0_k562)
            # Shadow online NLMS update (F_t-measurable for next step!)
            err = yt - mu_ttt
            step = lr * err / (float(np.dot(zt, zt)) + 4.0)
            w_ad += step * zt
            b_ad += step

        return {
            "r2": r2_score_np(y, mu_out),
            "late_r2": r2_score_np(y[n // 2 :], mu_out[n // 2 :]),
            "rmse": float(np.sqrt(np.mean((y - mu_out) ** 2))),
            "triggered": int(sw.hard_ville_triggered(alpha=0.02)),
            "trigger_step": int(sw.ever_triggered_at_ or -1),
        }, w_ad

    part_b = {"hepg2_transfer": {}, "k562_stationary_null": {}, "cagi5_hepg2_vep": {}}
    for mode in ["Static_K562", "Continuous_TTT", "UniversalVille_Hard", "UniversalVille_BayesSwitch"]:
        m_hep, w_hep = _run_cell_itsa(Z_hep, p_hep_static, y_hep_te, mode)
        m_nul, _ = _run_cell_itsa(Z_knull, p_k562_null_static, y_k562_null, mode)
        part_b["hepg2_transfer"][mode] = m_hep
        part_b["k562_stationary_null"][mode] = m_nul
        # Evaluate adapted weights zero-shot on ALL 8,191 real HepG2 CAGI5 SNVs!
        d_ch = d_cagi_h_static if mode == "Static_K562" else (d_cagi_h_static + Z_ch_diff @ w_hep)
        r_ch = pearson_r(y_cagi_h, d_ch)
        rho_ch = spearman_r(y_cagi_h, d_ch)
        part_b["cagi5_hepg2_vep"][mode] = {"pearson_r": r_ch, "spearman_r": rho_ch}
        print(
            f"  {mode:28s} | HepG2 R2={m_hep['r2']:.4f} (late={m_hep['late_r2']:.4f}, trig@{m_hep['trigger_step']}) "
            f"| K562-Null R2={m_nul['r2']:.4f} (trig={m_nul['triggered']}) "
            f"| CAGI5_HepG2(8.2k) r={r_ch:.4f}",
            flush=True,
        )
    # Also report Blackbox K562 CNN zero-shot on HepG2 lentiMPRA & HepG2 CAGI5
    p_hep_cnn = predict_torch(cnn, X_hep_te, device=device)
    d_ch_cnn = predict_torch(cnn, X_cagi_h_alt, device=device) - predict_torch(cnn, X_cagi_h_ref, device=device)
    part_b["blackbox_cnn_k562_zeroshot"] = {
        "hepg2_r2": r2_score_np(y_hep_te, p_hep_cnn),
        "cagi5_hepg2_pearson_r": pearson_r(y_cagi_h, d_ch_cnn),
        "cagi5_hepg2_spearman_r": spearman_r(y_cagi_h, d_ch_cnn),
    }
    print(
        f"  {'Blackbox_CNN (K562 0-shot)':28s} | HepG2 R2={part_b['blackbox_cnn_k562_zeroshot']['hepg2_r2']:.4f} "
        f"| CAGI5_HepG2(8.2k) r={part_b['blackbox_cnn_k562_zeroshot']['cagi5_hepg2_pearson_r']:.4f}",
        flush=True,
    )

    # --------------------------------------------------------------------------
    # PART C: ZERO-LABEL COLLISION ROUTING ON K562 FOLD 10 (`ZeroLabelCollisionRouter`)
    # --------------------------------------------------------------------------
    print("\n=== PART C: Zero-Label Collision Routing on K562 Fold 10 (PureCrystal Tier-0 -> Blackbox CNN Tier-1) ===", flush=True)
    router = ZeroLabelCollisionRouter(ngram_n=4, smooth=0.5)
    # Fit unsupervised 4-gram craters on K562 train sequences (ZERO labels!)
    router.fit_ngrams([s[:80] for s in k562["tr_s"][:4000]])

    def _sig_k562(seqs, contribs, asym, preds):
        return {
            "clash": router.score_clash(contribs),
            "rc_asym": asym,
            "crater": router.score_autoseed_crater([s[:80] for s in seqs], agg="max"),
            "mag": np.abs(preds - float(np.mean(y_tr))),
        }

    s_va = router.combine_signals(
        _sig_k562(k562["va_s"], contribs_va_best, asym_va_best, p_va_best),
        weights={"clash": 1.2, "rc_asym": 0.8, "crater": 0.5, "mag": 1.0},
        fit_stats=True,
    )
    router.fit_calibration(s_va, alpha=0.05)
    s_te_zl = router.combine_signals(_sig_k562(k562["te_s"], contribs_te_best, asym_te_best, p_te_best))
    s_te_mag = np.abs(p_te_best - float(np.mean(y_tr)))
    s_te_rand = np.random.default_rng(42).random(len(y_te))
    s_te_oracle = (y_te - p_te_best) ** 2 - (y_te - p_te_cnn) ** 2

    budgets = np.linspace(0.0, 1.0, 11)
    part_c = {}
    for rname, sc in [
        ("Random", s_te_rand),
        ("Magnitude_Only", s_te_mag),
        ("ZeroLabelCollisionRouter", s_te_zl),
        ("Oracle_UpperBound", s_te_oracle),
    ]:
        r2_curve = []
        for b in budgets:
            mask = router.route(sc, budget=float(b))
            blend = np.where(mask, p_te_cnn, p_te_best)
            r2_curve.append(r2_score_np(y_te, blend))
        aurc_r2 = float(np.trapz(r2_curve, budgets))
        part_c[rname] = {
            "budgets": budgets.tolist(),
            "r2_curve": r2_curve,
            "aurc_r2": aurc_r2,
            "r2_at_20pct": r2_curve[2],
            "r2_at_30pct": r2_curve[3],
        }
        print(
            f"  {rname:26s} | AURC_R2={aurc_r2:.4f} | R2@20%={r2_curve[2]:.4f} | R2@30%={r2_curve[3]:.4f}",
            flush=True,
        )

    out = {
        "device": device,
        "total_wall_seconds": float(time.perf_counter() - t0_all),
        "part_a_k562_cagi5_clutter": part_a,
        "part_b_cross_cell_itsa_hepg2": part_b,
        "part_c_zero_label_routing_k562": part_c,
    }
    out_dir = Path(__file__).resolve().parent / "runs" / "flagship_human_consolidation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "flagship_human_consolidation_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {out['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
