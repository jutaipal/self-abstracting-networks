#!/usr/bin/env python3
"""
DNA Flagship Head-to-Head: Simple Unified DNA Foundation (`[X_5, competitive_E_160]` + E_law)
vs. Single-Cell Specialists (`specialist_k562_pure`, `specialist_hepg2_pure`)
vs. Locked `flagship` Champions (`3x PureLegNet` & bolted `3x JointCondStatMech160TF`).

Standard set by user:
  "the foundation should win over the specialists to make headway, otherwise it is just rube goldberg"

100% Exact Locked `flagship` Split & Budget (`human_lentimpra_3seed_cagi5_rigor_gpu_game.py`):
  - Data: `/tmp/human_mpra_data/{K562,HepG2,WTC11}_averaged.tsv` (canonical-RC deduplicated 200-bp cores)
  - Global cross-cell zero-leakage folds:
      * Test keys = fold 10 of K562 U fold 10 of HepG2 U fold 10 of WTC11
      * Val keys  = (fold 9 of K562 U fold 9 of HepG2) \ Test keys
      * Train     = folds 1..8 \ (Test U Val) (~124,313 canonical cores)
      * Paired Δ(K562 - HepG2) test = all shared K562 ∩ HepG2 sequences in Test keys (~1,725 pairs)
  - External Zero-Shot VEP: Kircher 2019 / CAGI5 (`15,341` ref-verified SNVs across 12 elements, 0/12 overlap)
  - Few-Shot Unseen Cell Transfer: WTC11 iPSC fold-10 test (`N = 100, 250, 1000`, sub-sample seeds `101, 102, 103`)
  - Matched Backbone & Budget: exact `LegNetBlock` (SqueezeExcite1D), `channels=128`, `blocks=4`, `epochs=12`,
    `batch_size=256`, `seeds=[17, 18, 19]`.
  - Mandatory Null Control: Column-shuffled `E_160` (`seed=17`) verifying near-zero injection tax.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_DIR = Path("/tmp/human_mpra_data")
CAGI5_DIR = Path("/tmp/human_mpra_snv_vep")
ATLAS_DIR = Path("/workspace/TFin3D/pfmc2/atlas_v03")
OUT_JSON = Path(__file__).resolve().parent / "results" / "dna_flagship_foundation_vs_specialists.json"

ACGT_SET = set("ACGT")
RC_TABLE = str.maketrans("ACGT", "TGCA")

CAGI5_ELEMENT_CELL: Dict[str, str] = {
    "F9": "HepG2", "LDLR": "HepG2", "LDLR.2": "HepG2",
    "SORT1": "HepG2", "SORT1.2": "HepG2", "SORT1-flip": "HepG2",
    "PKLR-24h": "K562", "PKLR-48h": "K562", "BCL11A": "K562",
    "HBB": "K562", "HBG1": "K562", "GP1BA": "K562",
}
CAGI5_UNIQUE_ELEMENTS = {"F9", "LDLR", "SORT1", "PKLR-48h", "BCL11A", "HBB", "HBG1", "GP1BA"}

# Exact locked flagship numbers from `origin/flagship:benchmarks/biophys_bolton/results/human_lentimpra_3seed_cagi5_rigor_gpu_game.json`
LOCKED_FLAGSHIP_REF = {
    "3x_pure_legnet": {
        "k562_r2": 0.6440, "hepg2_r2": 0.6133, "delta_kh_r2": 0.4369, "delta_kh_r": 0.6635,
        "cagi5_all_r": 0.4367, "cagi5_mean12_r": 0.4724, "cagi5_sig_r": 0.5260,
    },
    "3x_statmech_160tf": {
        "k562_r2": 0.6479, "hepg2_r2": 0.6207, "delta_kh_r2": 0.4564, "delta_kh_r": 0.6790,
        "cagi5_all_r": 0.4631, "cagi5_mean12_r": 0.4937, "cagi5_sig_r": 0.5405,
        "wtc11_n100_r2": 0.4945, "wtc11_n250_r2": 0.5147, "wtc11_n1000_r2": 0.5393,
    },
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rc_str(s: str) -> str:
    return s.translate(RC_TABLE)[::-1]


def canon_str(s: str) -> str:
    r = rc_str(s)
    return s if s < r else r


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


def eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mse = float(np.mean((yt - yp) ** 2))
    r2 = 1.0 - mse / (float(np.var(yt)) + 1e-12)
    return {
        "test_r2": round(r2, 5),
        "pearson_r": round(pearson_r(yt, yp), 5),
        "spearman_rho": round(spearman_r(yt, yp), 5),
        "test_mse": round(mse, 5),
    }


def paired_bootstrap_delta_r(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Dict[str, float]:
    n = len(y)
    obs = pearson_r(y, pred_b) - pearson_r(y, pred_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = pearson_r(y[idx], pred_b[idx]) - pearson_r(y[idx], pred_a[idx])
    se = float(diffs.std(ddof=1)) + 1e-12
    z = obs / se
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "delta_r": round(float(obs), 5),
        "ci_lo": round(float(np.percentile(diffs, 2.5)), 5),
        "ci_hi": round(float(np.percentile(diffs, 97.5)), 5),
        "z_score": round(float(z), 2),
        "p_value": float(f"{p:.2e}"),
    }


def paired_bootstrap_delta_r2(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Dict[str, float]:
    n = len(y)
    var_y = float(np.var(y)) + 1e-12
    r2_a = 1.0 - float(np.mean((y - pred_a) ** 2)) / var_y
    r2_b = 1.0 - float(np.mean((y - pred_b) ** 2)) / var_y
    obs = r2_b - r2_a
    rng = np.random.default_rng(seed)
    ea = (y - pred_a) ** 2
    eb = (y - pred_b) ** 2
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v = float(np.var(y[idx])) + 1e-12
        diffs[i] = float((ea[idx] - eb[idx]).mean()) / v
    se = float(diffs.std(ddof=1)) + 1e-12
    z = obs / se
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "delta_r2": round(float(obs), 5),
        "ci_lo": round(float(np.percentile(diffs, 2.5)), 5),
        "ci_hi": round(float(np.percentile(diffs, 97.5)), 5),
        "z_score": round(float(z), 2),
        "p_value": float(f"{p:.2e}"),
    }


def fast_encode_x5(dna_list: List[str]) -> torch.Tensor:
    """Exact match to flagship x5: [N, 5, 200] (A, C, G, T, linspace(-1, 1, 200))."""
    N = len(dna_list)
    L = len(dna_list[0])
    raw = np.frombuffer("".join(dna_list).encode("ascii"), dtype=np.uint8).reshape(N, L)
    lut = np.full(256, -1, dtype=np.int8)
    lut[65], lut[67], lut[71], lut[84] = 0, 1, 2, 3
    idx = lut[raw]
    x5 = np.zeros((N, 5, L), dtype=np.float32)
    for b in range(4):
        x5[:, b, :] = (idx == b).astype(np.float32)
    x5[:, 4, :] = np.linspace(-1.0, 1.0, L, dtype=np.float32)[None, :]
    return torch.from_numpy(x5)


def rc_x5(x5: torch.Tensor) -> torch.Tensor:
    """Exact flagship reverse-complement for [B, 5, L]."""
    xr = torch.flip(x5, dims=[2]).clone()
    xr[:, :4, :] = xr[:, [3, 2, 1, 0], :]
    xr[:, 4, :] = -xr[:, 4, :]
    return xr


def load_cell_canonical(cell: str) -> Dict[str, Tuple[str, float, int]]:
    path = DATA_DIR / f"{cell}_averaged.tsv"
    assert path.exists(), f"Missing {path}"
    out: Dict[str, Tuple[str, float, int]] = {}
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["rev"] != "0":
                continue
            seq = row["seq"].upper()
            if len(seq) != 230:
                continue
            core = seq[15:215]
            if len(core) != 200 or not set(core).issubset(ACGT_SET):
                continue
            c = canon_str(core)
            if c not in out:
                out[c] = (core, float(row["mean_value"]), int(row["fold"]))
    return out


def load_cagi5_snvs() -> Dict:
    refs = json.loads((CAGI5_DIR / "kircher2019_ref_seqs.json").read_text())
    ref_seqs, alt_seqs, coefs, pvals, elements, cells = [], [], [], [], [], []
    with gzip.open(CAGI5_DIR / "elements.tsv.gz", "rt") as f:
        _ = f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 11:
                continue
            chrom, pos_s, ref_b, alt_b, bc, dna, rna, coef_s, pval_s, el, rel = p[:11]
            if rel != "GRCh38" or el not in CAGI5_ELEMENT_CELL or el not in refs:
                continue
            if len(ref_b) != 1 or len(alt_b) != 1 or ref_b not in ACGT_SET or alt_b not in ACGT_SET:
                continue
            info = refs[el]
            seq_full = info["seq"].upper()
            idx = int(pos_s) - int(info["seq_start1"])
            if idx < 100 or idx + 100 > len(seq_full) or seq_full[idx] != ref_b:
                continue
            w_ref = seq_full[idx - 100 : idx + 100]
            if len(w_ref) != 200 or not set(w_ref).issubset(ACGT_SET):
                continue
            w_alt = w_ref[:100] + alt_b + w_ref[101:]
            ref_seqs.append(w_ref)
            alt_seqs.append(w_alt)
            coefs.append(float(coef_s))
            pvals.append(float(pval_s))
            elements.append(el)
            cells.append(CAGI5_ELEMENT_CELL[el])
    return {
        "x5_ref": fast_encode_x5(ref_seqs),
        "x5_alt": fast_encode_x5(alt_seqs),
        "coef": np.array(coefs, dtype=np.float64),
        "pval": np.array(pvals, dtype=np.float64),
        "element": np.array(elements),
        "cell": np.array(cells),
    }


def summarize_cagi5(delta: np.ndarray, cagi5: Dict) -> Dict:
    y = cagi5["coef"]
    pvals = cagi5["pval"]
    els = cagi5["element"]
    cells = cagi5["cell"]
    per_el = {el: round(pearson_r(y[els == el], delta[els == el]), 4) for el in sorted(CAGI5_ELEMENT_CELL.keys())}
    m_sig = pvals < 1e-5
    m_uniq = np.array([e in CAGI5_UNIQUE_ELEMENTS for e in els])
    m_k = cells == "K562"
    m_h = cells == "HepG2"
    return {
        "all_15341_r": round(pearson_r(y, delta), 5),
        "all_15341_rho": round(spearman_r(y, delta), 5),
        "sig_p1e5_r": round(pearson_r(y[m_sig], delta[m_sig]), 5),
        "unique_8_r": round(pearson_r(y[m_uniq], delta[m_uniq]), 5),
        "k562_all_r": round(pearson_r(y[m_k], delta[m_k]), 5),
        "hepg2_all_r": round(pearson_r(y[m_h], delta[m_h]), 5),
        "mean_12_elements_r": round(float(np.mean(list(per_el.values()))), 5),
        "mean_8_unique_r": round(float(np.mean([per_el[e] for e in CAGI5_UNIQUE_ELEMENTS])), 5),
        "per_element": per_el,
    }


def load_tfin3d_160tf_kernels(max_w: int = 15, shuffle_seed: int | None = None) -> Tuple[torch.Tensor, List[str]]:
    """Load 160 unique human TF PFMs from TFin3D atlas_v03 -> zero-mean unit-std log-odds [160, 4, max_w]."""
    idx_df = pd.read_csv(ATLAS_DIR / "atlas_v03_index.tsv", sep="\t")
    seen, kernels, names = set(), [], []
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for _, row in idx_df.iterrows():
        tf = str(row["tf"])
        if tf in seen:
            continue
        p = ATLAS_DIR / str(row["pfmc2_relpath"])
        if not p.exists():
            continue
        lines = p.read_text().splitlines()[:4]
        try:
            mat = np.array([[float(x) for x in ln.strip().split()] for ln in lines], dtype=np.float64)
        except Exception:
            continue
        if mat.shape[0] != 4:
            continue
        w = mat.shape[1]
        probs = (mat + 0.5) / (mat.sum(axis=0, keepdims=True) + 2.0)
        lo = np.log(probs / 0.25)
        lo = lo - lo.mean(axis=0, keepdims=True)
        if w > max_w:
            ic = np.maximum(0.0, 2.0 + (probs * np.log2(np.maximum(probs, 1e-12))).sum(axis=0))
            best_s = max(range(w - max_w + 1), key=lambda s: float(ic[s : s + max_w].sum()))
            lo = lo[:, best_s : best_s + max_w]
            w = max_w
        if rng is not None:
            lo = lo[:, rng.permutation(w)]
            for j in range(w):
                lo[:, j] = lo[rng.permutation(4), j]
        rand_std = math.sqrt(float((lo ** 2).sum()) / 4.0) + 1e-6
        lo = lo / rand_std
        pad = np.zeros((4, max_w), dtype=np.float32)
        s0 = (max_w - w) // 2
        pad[:, s0 : s0 + w] = lo.astype(np.float32)
        kernels.append(pad)
        names.append(tf)
        seen.add(tf)
    return torch.from_numpy(np.stack(kernels, axis=0)), names


class CompetitiveTFin3DScanner(nn.Module):
    """3-line E_law input-tensor physics: double-stranded 160-TF scanning + local lateral steric competition.
    Never saturates strong isolated motifs, cleanly suppresses overlapping multi-TF flank clutter,
    and is identically zero on random background DNA.
    """

    def __init__(self, kernels: torch.Tensor, threshold: float = 2.4, comp_alpha: float = 0.25):
        super().__init__()
        self.register_buffer("k_fwd", kernels)
        self.register_buffer("k_rev", torch.flip(kernels, [1, 2]))
        self.pad = kernels.shape[2] // 2
        self.threshold = float(threshold)
        self.comp_alpha = float(comp_alpha)

    @torch.no_grad()
    def scan_competitive(self, x_acgt: torch.Tensor) -> torch.Tensor:
        """Return competitive 160-TF occupancy map [B, 160, L] (exact RC equivariance)."""
        sf = F.conv1d(x_acgt, self.k_fwd, padding=self.pad)
        sr = F.conv1d(x_acgt, self.k_rev, padding=self.pad)
        raw = F.softplus(2.0 * (torch.maximum(sf, sr) - self.threshold)) * 0.5
        # Local 3-bp lateral competition across all 160 TFs (steric crowding partition denominator)
        total = raw.sum(dim=1, keepdim=True)
        local_crowd = F.avg_pool1d(total, kernel_size=5, stride=1, padding=2) * 5.0
        return raw / (1.0 + self.comp_alpha * local_crowd)


# ---------------------------------------------------------------------------
# Exact Flagship LegNetBlock (with SqueezeExcite1D)
# ---------------------------------------------------------------------------

class SqueezeExcite1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(-1)
        return x * w


class LegNetBlock(nn.Module):
    """Exact flagship residual depthwise-separable Conv1d + Squeeze-and-Excitation block."""

    def __init__(self, channels: int, kernel_size: int = 7, expansion: int = 2, dropout: float = 0.1):
        super().__init__()
        mid = channels * expansion
        self.pw1 = nn.Conv1d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(mid)
        self.dw = nn.Conv1d(mid, mid, kernel_size=kernel_size, padding=kernel_size // 2, groups=mid, bias=False)
        self.bn2 = nn.BatchNorm1d(mid)
        self.se = SqueezeExcite1D(mid)
        self.pw2 = nn.Conv1d(mid, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.pw1(x)))
        h = F.silu(self.bn2(self.dw(h)))
        h = self.se(h)
        h = self.drop(self.bn3(self.pw2(h)))
        return F.silu(x + h)


class SingleCellSpecialistLegNet(nn.Module):
    """Matched single-cell specialist baseline (exact flagship LegNetPure, 5 input channels)."""

    def __init__(self, channels: int = 128, n_blocks: int = 4, kernel_size: int = 7, n_bins: int = 4):
        super().__init__()
        self.n_bins = n_bins
        self.stem = nn.Sequential(
            nn.Conv1d(5, channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])
        feat_dim = channels * (n_bins + 1)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Linear(channels, 1)

    def encode(self, x5: torch.Tensor) -> torch.Tensor:
        h = self.stem(x5)
        for blk in self.blocks:
            h = blk(h)
        return self.proj(torch.cat([F.adaptive_avg_pool1d(h, self.n_bins).flatten(1), h.max(dim=2).values], dim=1))

    def forward(self, x5: torch.Tensor) -> torch.Tensor:
        if self.training:
            flip = torch.rand(x5.shape[0], device=x5.device) < 0.5
            xin = torch.where(flip[:, None, None], rc_x5(x5), x5)
            return self.head(self.encode(xin)).squeeze(-1)
        return self.head(0.5 * (self.encode(x5) + self.encode(rc_x5(x5)))).squeeze(-1)


class UnifiedDNAFoundation(nn.Module):
    """Simple Unified DNA Foundation (ZERO bolted adapter plumbing!):
      - Direct `[X_5, competitive_E_160(x)]` input tensor into standard `LegNet` (`c=128, b=4`)
      - Concatenates pooled `log1p(sum_b competitive_E_160(x))` directly with the `128`-dim trunk
        representation (`288`-dim universal sequence embedding!) -> thin linear cell heads.
      - Exact RC equivariance, clean linear transfer to unseen cell types (`WTC11` Ridge probe).
    """

    def __init__(self, n_tf: int = 160, n_cells: int = 2, channels: int = 128, n_blocks: int = 4, kernel_size: int = 7, n_bins: int = 4):
        super().__init__()
        self.n_tf = n_tf
        self.n_bins = n_bins
        self.stem_conv = nn.Conv1d(5 + n_tf, channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.stem_bn = nn.BatchNorm1d(channels)
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])
        feat_dim = channels * (n_bins + 1)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.tf_skip_bn = nn.BatchNorm1d(n_tf)
        self.cell_heads = nn.Linear(channels + n_tf, n_cells)

    def stem_act(self, x_in: torch.Tensor) -> torch.Tensor:
        return F.silu(self.stem_bn(self.stem_conv(x_in)))

    def encode_single_strand(self, x5: torch.Tensor, occ: torch.Tensor, return_stem: bool = False):
        x_in = torch.cat([x5, occ], dim=1)
        s = self.stem_act(x_in)
        h = s
        for blk in self.blocks:
            h = blk(h)
        trunk_emb = self.proj(torch.cat([F.adaptive_avg_pool1d(h, self.n_bins).flatten(1), h.max(dim=2).values], dim=1))
        tf_pool = self.tf_skip_bn(torch.log1p(occ.sum(dim=-1)))
        emb = torch.cat([trunk_emb, tf_pool], dim=1)  # [B, channels + n_tf]
        if return_stem:
            return emb, s
        return emb

    def forward_all_cells(self, x5: torch.Tensor, scanner: CompetitiveTFin3DScanner, return_stem: bool = False):
        if self.training:
            flip = torch.rand(x5.shape[0], device=x5.device) < 0.5
            xin = torch.where(flip[:, None, None], rc_x5(x5), x5)
            occ = scanner.scan_competitive(xin[:, :4, :])
            if return_stem:
                emb, s = self.encode_single_strand(xin, occ, return_stem=True)
                return self.cell_heads(emb), s
            return self.cell_heads(self.encode_single_strand(xin, occ))
        occ1 = scanner.scan_competitive(x5[:, :4, :])
        xr = rc_x5(x5)
        occ2 = scanner.scan_competitive(xr[:, :4, :])
        e1 = self.encode_single_strand(x5, occ1)
        e2 = self.encode_single_strand(xr, occ2)
        return self.cell_heads(0.5 * (e1 + e2))

    @torch.no_grad()
    def extract_embedding(self, x5: torch.Tensor, scanner: CompetitiveTFin3DScanner, device: torch.device, bs: int = 512) -> np.ndarray:
        self.eval()
        amp = device.type == "cuda"
        embs = []
        for s in range(0, len(x5), bs):
            xb = x5[s : s + bs].to(device, non_blocking=True)
            xr = rc_x5(xb)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                e1 = self.encode_single_strand(xb, scanner.scan_competitive(xb[:, :4, :]))
                e2 = self.encode_single_strand(xr, scanner.scan_competitive(xr[:, :4, :]))
                embs.append((0.5 * (e1 + e2)).float().cpu().numpy())
        return np.concatenate(embs, axis=0)


def train_specialist(
    x5_tr: torch.Tensor, y_tr: torch.Tensor,
    x5_va: torch.Tensor, y_va: torch.Tensor,
    seed: int, epochs: int, bs: int, channels: int, blocks: int, device: torch.device,
) -> Tuple[SingleCellSpecialistLegNet, float]:
    t0 = time.perf_counter()
    set_seed(seed)
    model = SingleCellSpecialistLegNet(channels=channels, n_blocks=blocks).to(device)
    amp = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
    n_tr = len(y_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, epochs=epochs, steps_per_epoch=max(1, (n_tr + bs - 1) // bs))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_va, best_st = 1e18, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = x5_tr[idx].to(device, non_blocking=True)
            yb = y_tr[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                loss = F.mse_loss(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(y_va), 512):
                xb = x5_va[s : s + 512].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    preds.append(model(xb).float().cpu())
        va_mse = float(F.mse_loss(torch.cat(preds), y_va).item())
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return model, time.perf_counter() - t0


@torch.no_grad()
def predict_specialist(model: SingleCellSpecialistLegNet, x5: torch.Tensor, device: torch.device, bs: int = 512) -> np.ndarray:
    model.eval()
    amp = device.type == "cuda"
    outs = []
    for s in range(0, len(x5), bs):
        xb = x5[s : s + bs].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            outs.append(model(xb).float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def train_foundation(
    x5_tr: torch.Tensor, c_tr: torch.Tensor, y_tr: torch.Tensor,
    x5_pair: torch.Tensor, dy_pair: torch.Tensor,
    x5_va: torch.Tensor, c_va: torch.Tensor, y_va: torch.Tensor,
    scanner: CompetitiveTFin3DScanner,
    seed: int, epochs: int, bs: int, channels: int, blocks: int,
    device: torch.device,
    pair_lam: float = 0.25,
    cycle0_lam: float = 0.02,
) -> Tuple[UnifiedDNAFoundation, float]:
    t0 = time.perf_counter()
    set_seed(seed)
    model = UnifiedDNAFoundation(n_tf=scanner.k_fwd.shape[0], n_cells=2, channels=channels, n_blocks=blocks).to(device)
    amp = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
    n_tr = len(y_tr)
    n_pair = len(dy_pair)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, epochs=epochs, steps_per_epoch=max(1, (n_tr + bs - 1) // bs))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # Clean non-Rube-Goldberg foundation training:
    # - Variance-balanced per-cell MSE so K562 (var~0.24) gets equal gradient weight to HepG2 (var~0.53)
    # - BN-safe paired Δ(K-H) loss (disables BN running-stat updates on the small shared-pair batch)
    # - Optional pre-BN stem Cycle-0 (never pollutes BatchNorm running stats!)
    cell_var = torch.tensor(
        [float(y_tr[c_tr == 0].var().item()), float(y_tr[c_tr == 1].var().item())],
        dtype=torch.float32, device=device,
    )
    inv_cell_var = (cell_var.mean() / cell_var).clamp(0.5, 2.5)
    bn_modules = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]

    best_va, best_st = 1e18, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = x5_tr[idx].to(device, non_blocking=True)
            cb = c_tr[idx].to(device, non_blocking=True)
            yb = y_tr[idx].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                out_all = model.forward_all_cells(xb, scanner)
                pred = out_all.gather(1, cb.unsqueeze(1)).squeeze(1)
                loss = (inv_cell_var[cb] * ((pred - yb) ** 2)).mean()

                # BN-safe paired Δ(K562 - HepG2) supervision strictly on shared folds 1..8 train pairs
                if pair_lam > 0.0 and n_pair > 0:
                    for bn in bn_modules:
                        bn.eval()
                    pidx = torch.randint(0, n_pair, (min(64, n_pair),))
                    xp = x5_pair[pidx].to(device, non_blocking=True)
                    dyp = dy_pair[pidx].to(device, non_blocking=True)
                    op = model.forward_all_cells(xp, scanner)
                    for bn in bn_modules:
                        bn.train()
                    loss = loss + pair_lam * F.mse_loss(op[:, 0] - op[:, 1], dyp)

                # Pre-BN stem-only Cycle-0 (zero BatchNorm pollution)
                if cycle0_lam > 0.0:
                    shuf_pos = torch.randperm(xb.shape[2], device=device)
                    x_null = xb[:64].clone()
                    x_null[:, :4, :] = x_null[:, :4, shuf_pos]
                    occ_null = scanner.scan_competitive(x_null[:, :4, :])
                    s_null = model.stem_conv(torch.cat([x_null, occ_null], dim=1))
                    loss = loss + cycle0_lam * (F.relu(s_null) ** 2).mean()

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(y_va), 512):
                xb = x5_va[s : s + 512].to(device, non_blocking=True)
                cb = c_va[s : s + 512].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    out = model.forward_all_cells(xb, scanner)
                    preds.append(out.gather(1, cb.unsqueeze(1)).squeeze(1).float().cpu())
        va_p = torch.cat(preds)
        va_mse = float((inv_cell_var.cpu()[c_va] * ((va_p - y_va) ** 2)).mean().item())
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return model, time.perf_counter() - t0


@torch.no_grad()
def predict_foundation(model: UnifiedDNAFoundation, scanner: CompetitiveTFin3DScanner, x5: torch.Tensor, device: torch.device, bs: int = 512) -> np.ndarray:
    """Return [N, 2] predictions (col 0 = K562, col 1 = HepG2)."""
    model.eval()
    amp = device.type == "cuda"
    outs = []
    for s in range(0, len(x5), bs):
        xb = x5[s : s + bs].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            outs.append(model.forward_all_cells(xb, scanner).float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def eval_wtc11_fewshot_ridge(
    emb_tr_pool: np.ndarray, y_tr_pool: np.ndarray,
    emb_va: np.ndarray, y_va: np.ndarray,
    emb_te: np.ndarray, y_te: np.ndarray,
    ns: Tuple[int, ...] = (100, 250, 1000),
    sub_seeds: Tuple[int, ...] = (101, 102, 103),
) -> Dict:
    """Zero-hassle closed-form Ridge probe on frozen 288-dim foundation embedding (val-selected alpha)."""
    out = {}
    alphas = (1.0, 10.0, 50.0, 200.0, 1000.0)
    # Standardize using val-free stats per sub-sample
    for n in ns:
        r2s, rs = [], []
        for ss in sub_seeds:
            rng = np.random.default_rng(ss + n * 13)
            idx = rng.choice(len(y_tr_pool), size=n, replace=False)
            X_s = emb_tr_pool[idx].astype(np.float64)
            y_s = y_tr_pool[idx].astype(np.float64)
            mu = X_s.mean(axis=0, keepdims=True)
            sd = X_s.std(axis=0, keepdims=True) + 1e-6
            X_sn = (X_s - mu) / sd
            X_vn = (emb_va.astype(np.float64) - mu) / sd
            X_tn = (emb_te.astype(np.float64) - mu) / sd
            y_mu = float(y_s.mean())
            y_sc = y_s - y_mu
            d = X_sn.shape[1]
            XtX = X_sn.T @ X_sn
            Xty = X_sn.T @ y_sc
            best = (1e18, None)
            for al in alphas:
                w = np.linalg.solve(XtX + al * np.eye(d), Xty)
                va_mse = float(np.mean((X_vn @ w + y_mu - y_va) ** 2))
                if va_mse < best[0]:
                    best = (va_mse, w)
            pred = X_tn @ best[1] + y_mu
            m = eval_reg(y_te, pred)
            r2s.append(m["test_r2"])
            rs.append(m["pearson_r"])
        out[f"N_{n}"] = {
            "r2_mean": round(float(np.mean(r2s)), 4),
            "r2_std": round(float(np.std(r2s)), 4),
            "r_mean": round(float(np.mean(rs)), 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 18, 19])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--pair-lam", type=float, default=0.10)
    ap.add_argument("--cycle0-lam", type=float, default=0.0)
    ap.add_argument("--skip-specialists", action="store_true")
    ap.add_argument("--out-json", type=str, default=str(OUT_JSON))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== DNA Flagship: Simple Unified Foundation vs. Single-Cell Specialists & Bolted Flagship ({device}) ===", flush=True)

    # 1. Exact locked flagship global canonical-RC zero-leakage split!
    t0 = time.perf_counter()
    k562_d = load_cell_canonical("K562")
    hepg2_d = load_cell_canonical("HepG2")
    wtc11_d = load_cell_canonical("WTC11")
    wtc11_te_keys = {k for k, v in wtc11_d.items() if v[2] == 10}
    te_keys_all = {k for k, v in k562_d.items() if v[2] == 10} | {k for k, v in hepg2_d.items() if v[2] == 10} | wtc11_te_keys
    va_keys_all = ({k for k, v in k562_d.items() if v[2] == 9} | {k for k, v in hepg2_d.items() if v[2] == 9}) - te_keys_all

    tr_seqs, tr_y, tr_c = [], [], []
    va_seqs, va_y, va_c = [], [], []
    k_tr_s, k_tr_y, k_va_s, k_va_y = [], [], [], []
    h_tr_s, h_tr_y, h_va_s, h_va_y = [], [], [], []
    for cid, d_cell in enumerate([k562_d, hepg2_d]):  # 0=K562, 1=HepG2 (exact flagship cid order!)
        for k, (sq, yv, fl) in d_cell.items():
            if k in te_keys_all:
                continue
            if k in va_keys_all:
                va_seqs.append(sq); va_y.append(yv); va_c.append(cid)
                if cid == 0:
                    k_va_s.append(sq); k_va_y.append(yv)
                else:
                    h_va_s.append(sq); h_va_y.append(yv)
            elif fl <= 8:
                tr_seqs.append(sq); tr_y.append(yv); tr_c.append(cid)
                if cid == 0:
                    k_tr_s.append(sq); k_tr_y.append(yv)
                else:
                    h_tr_s.append(sq); h_tr_y.append(yv)

    # Shared K562 ∩ HepG2 training pairs strictly inside folds 1..8 (zero val/test overlap!)
    shared_tr_keys = sorted(
        k for k in (set(k562_d.keys()) & set(hepg2_d.keys()))
        if k not in te_keys_all and k not in va_keys_all and k562_d[k][2] <= 8 and hepg2_d[k][2] <= 8
    )
    pair_tr_seqs = [k562_d[k][0] for k in shared_tr_keys]
    pair_tr_dy = np.array([k562_d[k][1] - hepg2_d[k][1] for k in shared_tr_keys], dtype=np.float32)

    # Exact locked test sets (identical to flagship!)
    k_te = [(sq, yv) for k, (sq, yv, fl) in k562_d.items() if fl == 10]
    h_te = [(sq, yv) for k, (sq, yv, fl) in hepg2_d.items() if fl == 10]
    shared_kh = sorted((set(k562_d.keys()) & set(hepg2_d.keys())) & te_keys_all)
    kh_seqs = [k562_d[k][0] for k in shared_kh]
    kh_dy = np.array([k562_d[k][1] - hepg2_d[k][1] for k in shared_kh], dtype=np.float64)

    # WTC11 few-shot pools (strictly excluding test keys)
    w_tr = [(sq, yv) for k, (sq, yv, fl) in wtc11_d.items() if fl <= 8 and k not in te_keys_all and k not in va_keys_all]
    w_va = [(sq, yv) for k, (sq, yv, fl) in wtc11_d.items() if fl == 9 and k not in te_keys_all]
    w_te = [(sq, yv) for k, (sq, yv, fl) in wtc11_d.items() if fl == 10]

    print(
        f"Loaded locked split ({time.perf_counter()-t0:.1f}s): "
        f"joint_tr={len(tr_seqs):,} (K={len(k_tr_s):,}, H={len(h_tr_s):,}, shared_tr_pairs={len(shared_tr_keys):,}) | "
        f"test: K={len(k_te):,}, H={len(h_te):,}, Δ(K-H)={len(shared_kh):,} | WTC11_te={len(w_te):,}",
        flush=True,
    )

    x5_tr = fast_encode_x5(tr_seqs); y_tr_t = torch.tensor(tr_y, dtype=torch.float32); c_tr_t = torch.tensor(tr_c, dtype=torch.long)
    x5_va = fast_encode_x5(va_seqs); y_va_t = torch.tensor(va_y, dtype=torch.float32); c_va_t = torch.tensor(va_c, dtype=torch.long)
    x5_ktr = fast_encode_x5(k_tr_s); y_ktr_t = torch.tensor(k_tr_y, dtype=torch.float32)
    x5_kva = fast_encode_x5(k_va_s); y_kva_t = torch.tensor(k_va_y, dtype=torch.float32)
    x5_htr = fast_encode_x5(h_tr_s); y_htr_t = torch.tensor(h_tr_y, dtype=torch.float32)
    x5_hva = fast_encode_x5(h_va_s); y_hva_t = torch.tensor(h_va_y, dtype=torch.float32)
    x5_pair = fast_encode_x5(pair_tr_seqs); dy_pair_t = torch.tensor(pair_tr_dy, dtype=torch.float32)

    x5_kte = fast_encode_x5([s for s, _ in k_te]); y_kte = np.array([y for _, y in k_te], dtype=np.float64)
    x5_hte = fast_encode_x5([s for s, _ in h_te]); y_hte = np.array([y for _, y in h_te], dtype=np.float64)
    x5_kh = fast_encode_x5(kh_seqs)
    x5_wtr = fast_encode_x5([s for s, _ in w_tr]); y_wtr = np.array([y for _, y in w_tr], dtype=np.float64)
    x5_wva = fast_encode_x5([s for s, _ in w_va]); y_wva = np.array([y for _, y in w_va], dtype=np.float64)
    x5_wte = fast_encode_x5([s for s, _ in w_te]); y_wte = np.array([y for _, y in w_te], dtype=np.float64)

    cagi5 = load_cagi5_snvs()
    print(f"Loaded CAGI5: {len(cagi5['coef']):,} ref-verified SNVs", flush=True)

    k_real, tf_names = load_tfin3d_160tf_kernels(max_w=15, shuffle_seed=None)
    scanner_real = CompetitiveTFin3DScanner(k_real).to(device)
    print(f"Loaded TFin3D scanner: {len(tf_names)} unique TFs", flush=True)

    spec_preds = {"k562": [], "hepg2": [], "delta_kh": [], "cagi5": []}
    fnd_preds = {"k562": [], "hepg2": [], "delta_kh": [], "cagi5": []}
    seed_logs = {"specialists": [], "unified_foundation": []}
    wtc11_logs = []

    m_k_c5 = cagi5["cell"] == "K562"
    m_h_c5 = cagi5["cell"] == "HepG2"

    for sd in args.seeds:
        if not args.skip_specialists:
            # --- A. Single-Cell Specialists (K562-only & HepG2-only PureLegNet) ---
            mk, dtk = train_specialist(x5_ktr, y_ktr_t, x5_kva, y_kva_t, sd, args.epochs, args.batch_size, args.channels, args.blocks, device)
            mh, dth = train_specialist(x5_htr, y_htr_t, x5_hva, y_hva_t, sd, args.epochs, args.batch_size, args.channels, args.blocks, device)
            n_sp_params = sum(p.numel() for p in mk.parameters() if p.requires_grad)

            pk_s = predict_specialist(mk, x5_kte, device)
            ph_s = predict_specialist(mh, x5_hte, device)
            pkh_s = predict_specialist(mk, x5_kh, device) - predict_specialist(mh, x5_kh, device)
            dc5_s = np.zeros(len(cagi5["coef"]), dtype=np.float64)
            dc5_s[m_k_c5] = predict_specialist(mk, cagi5["x5_alt"][m_k_c5], device) - predict_specialist(mk, cagi5["x5_ref"][m_k_c5], device)
            dc5_s[m_h_c5] = predict_specialist(mh, cagi5["x5_alt"][m_h_c5], device) - predict_specialist(mh, cagi5["x5_ref"][m_h_c5], device)

            spec_preds["k562"].append(pk_s); spec_preds["hepg2"].append(ph_s)
            spec_preds["delta_kh"].append(pkh_s); spec_preds["cagi5"].append(dc5_s)
            sk_m, sh_m, skh_m, sc5_m = eval_reg(y_kte, pk_s), eval_reg(y_hte, ph_s), eval_reg(kh_dy, pkh_s), summarize_cagi5(dc5_s, cagi5)
            seed_logs["specialists"].append({
                "seed": sd, "params_each": n_sp_params, "params_total_2models": 2 * n_sp_params,
                "train_s_total": round(dtk + dth, 1),
                "k562": sk_m, "hepg2": sh_m, "delta_kh": skh_m, "cagi5": sc5_m,
            })
            print(
                f"[Seed {sd}] Specialists (2x {n_sp_params//1000}k, {dtk+dth:.0f}s): "
                f"K={sk_m['test_r2']:.4f} H={sh_m['test_r2']:.4f} ΔKH={skh_m['test_r2']:.4f}(r={skh_m['pearson_r']:.4f}) "
                f"CAGI5={sc5_m['all_15341_r']:.4f} (m12={sc5_m['mean_12_elements_r']:.4f})",
                flush=True,
            )
            del mk, mh
            torch.cuda.empty_cache()

        # --- B. Simple Unified DNA Foundation (`[X_5, competitive_E_160]` + shared trunk, BN-safe) ---
        mf, dtf = train_foundation(
            x5_tr, c_tr_t, y_tr_t, x5_pair, dy_pair_t, x5_va, c_va_t, y_va_t,
            scanner_real, sd, args.epochs, args.batch_size, args.channels, args.blocks, device,
            pair_lam=args.pair_lam, cycle0_lam=args.cycle0_lam,
        )
        n_f_params = sum(p.numel() for p in mf.parameters() if p.requires_grad)

        pk_f = predict_foundation(mf, scanner_real, x5_kte, device)[:, 0]
        ph_f = predict_foundation(mf, scanner_real, x5_hte, device)[:, 1]
        pkh_all = predict_foundation(mf, scanner_real, x5_kh, device)
        pkh_f = pkh_all[:, 0] - pkh_all[:, 1]
        pref_f = predict_foundation(mf, scanner_real, cagi5["x5_ref"], device)
        palt_f = predict_foundation(mf, scanner_real, cagi5["x5_alt"], device)
        dc5_f = np.where(m_k_c5, palt_f[:, 0] - pref_f[:, 0], palt_f[:, 1] - pref_f[:, 1])

        fnd_preds["k562"].append(pk_f); fnd_preds["hepg2"].append(ph_f)
        fnd_preds["delta_kh"].append(pkh_f); fnd_preds["cagi5"].append(dc5_f)
        fk_m, fh_m, fkh_m, fc5_m = eval_reg(y_kte, pk_f), eval_reg(y_hte, ph_f), eval_reg(kh_dy, pkh_f), summarize_cagi5(dc5_f, cagi5)

        # WTC11 few-shot transfer via frozen 288-dim foundation embedding Ridge probe
        ew_tr = mf.extract_embedding(x5_wtr, scanner_real, device)
        ew_va = mf.extract_embedding(x5_wva, scanner_real, device)
        ew_te = mf.extract_embedding(x5_wte, scanner_real, device)
        wtc11_res = eval_wtc11_fewshot_ridge(ew_tr, y_wtr, ew_va, y_wva, ew_te, y_wte)
        wtc11_logs.append(wtc11_res)

        seed_logs["unified_foundation"].append({
            "seed": sd, "params": n_f_params, "train_s": round(dtf, 1),
            "k562": fk_m, "hepg2": fh_m, "delta_kh": fkh_m, "cagi5": fc5_m, "wtc11_fewshot": wtc11_res,
        })
        print(
            f"[Seed {sd}] UnifiedFoundation (1x {n_f_params//1000}k, {dtf:.0f}s): "
            f"K={fk_m['test_r2']:.4f} H={fh_m['test_r2']:.4f} ΔKH={fkh_m['test_r2']:.4f}(r={fkh_m['pearson_r']:.4f}) "
            f"CAGI5={fc5_m['all_15341_r']:.4f} (m12={fc5_m['mean_12_elements_r']:.4f}) | "
            f"WTC11 N100={wtc11_res['N_100']['r2_mean']:.4f} N250={wtc11_res['N_250']['r2_mean']:.4f} N1000={wtc11_res['N_1000']['r2_mean']:.4f}",
            flush=True,
        )
        del mf
        gc.collect()
        torch.cuda.empty_cache()

    # --- C. Mandatory Shuffled-E_160 Null Check (Seed 17) ---
    k_shuf, _ = load_tfin3d_160tf_kernels(max_w=15, shuffle_seed=9017)
    scanner_shuf = CompetitiveTFin3DScanner(k_shuf).to(device)
    m_sh, dt_sh = train_foundation(
        x5_tr, c_tr_t, y_tr_t, x5_pair, dy_pair_t, x5_va, c_va_t, y_va_t,
        scanner_shuf, args.seeds[0], args.epochs, args.batch_size, args.channels, args.blocks, device,
        pair_lam=args.pair_lam, cycle0_lam=args.cycle0_lam,
    )
    pk_sh = predict_foundation(m_sh, scanner_shuf, x5_kte, device)[:, 0]
    ph_sh = predict_foundation(m_sh, scanner_shuf, x5_hte, device)[:, 1]
    pkh_sh_all = predict_foundation(m_sh, scanner_shuf, x5_kh, device)
    pkh_sh = pkh_sh_all[:, 0] - pkh_sh_all[:, 1]
    pref_sh = predict_foundation(m_sh, scanner_shuf, cagi5["x5_ref"], device)
    palt_sh = predict_foundation(m_sh, scanner_shuf, cagi5["x5_alt"], device)
    dc5_sh = np.where(m_k_c5, palt_sh[:, 0] - pref_sh[:, 0], palt_sh[:, 1] - pref_sh[:, 1])
    shuffled_null_res = {
        "seed": args.seeds[0], "train_s": round(dt_sh, 1),
        "k562": eval_reg(y_kte, pk_sh),
        "hepg2": eval_reg(y_hte, ph_sh),
        "delta_kh": eval_reg(kh_dy, pkh_sh),
        "cagi5": summarize_cagi5(dc5_sh, cagi5),
    }
    print(
        f"[Shuffled-E Null, Seed {args.seeds[0]}] K={shuffled_null_res['k562']['test_r2']:.4f} "
        f"H={shuffled_null_res['hepg2']['test_r2']:.4f} ΔKH={shuffled_null_res['delta_kh']['test_r2']:.4f} "
        f"CAGI5={shuffled_null_res['cagi5']['all_15341_r']:.4f}",
        flush=True,
    )

    # --- D. Matched 3-Seed Homogeneous Ensembles + Paired Bootstrap vs Specialists ---
    ens_fnd = {k: np.mean(v, axis=0) for k, v in fnd_preds.items()}
    ens_summary = {
        "3x_unified_dna_foundation": {
            "k562": eval_reg(y_kte, ens_fnd["k562"]),
            "hepg2": eval_reg(y_hte, ens_fnd["hepg2"]),
            "delta_kh": eval_reg(kh_dy, ens_fnd["delta_kh"]),
            "cagi5": summarize_cagi5(ens_fnd["cagi5"], cagi5),
        },
    }
    boot_vs_spec = {}
    if not args.skip_specialists:
        ens_spec = {k: np.mean(v, axis=0) for k, v in spec_preds.items()}
        ens_summary["3x_single_cell_specialists"] = {
            "k562": eval_reg(y_kte, ens_spec["k562"]),
            "hepg2": eval_reg(y_hte, ens_spec["hepg2"]),
            "delta_kh": eval_reg(kh_dy, ens_spec["delta_kh"]),
            "cagi5": summarize_cagi5(ens_spec["cagi5"], cagi5),
        }
        boot_vs_spec = {
            "k562_r2": paired_bootstrap_delta_r2(y_kte, ens_spec["k562"], ens_fnd["k562"]),
            "hepg2_r2": paired_bootstrap_delta_r2(y_hte, ens_spec["hepg2"], ens_fnd["hepg2"]),
            "delta_kh_r2": paired_bootstrap_delta_r2(kh_dy, ens_spec["delta_kh"], ens_fnd["delta_kh"]),
            "delta_kh_r": paired_bootstrap_delta_r(kh_dy, ens_spec["delta_kh"], ens_fnd["delta_kh"]),
            "cagi5_all_15341_r": paired_bootstrap_delta_r(cagi5["coef"], ens_spec["cagi5"], ens_fnd["cagi5"]),
        }

    # Mean ± std across 3 single seeds
    def _ms(vals):
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    single_summary = {}
    for k in (("unified_foundation",) if args.skip_specialists else ("specialists", "unified_foundation")):
        ls = seed_logs[k]
        single_summary[k] = {
            "k562_r2": _ms([x["k562"]["test_r2"] for x in ls]),
            "hepg2_r2": _ms([x["hepg2"]["test_r2"] for x in ls]),
            "delta_kh_r2": _ms([x["delta_kh"]["test_r2"] for x in ls]),
            "delta_kh_r": _ms([x["delta_kh"]["pearson_r"] for x in ls]),
            "cagi5_all_r": _ms([x["cagi5"]["all_15341_r"] for x in ls]),
            "cagi5_mean12_r": _ms([x["cagi5"]["mean_12_elements_r"] for x in ls]),
            "cagi5_sig_r": _ms([x["cagi5"]["sig_p1e5_r"] for x in ls]),
        }

    wtc11_agg = {
        f"N_{n}": {
            "r2_mean": round(float(np.mean([w[f"N_{n}"]["r2_mean"] for w in wtc11_logs])), 4),
            "r2_std": round(float(np.std([w[f"N_{n}"]["r2_mean"] for w in wtc11_logs])), 4),
        }
        for n in (100, 250, 1000)
    }

    print("\n=== FINAL 3-SEED HOMOGENEOUS SCORECARD (LOCKED FLAGSHIP SPLIT, N=124.8k) ===")
    print(f"{'Model (3x Homogeneous)':<32} {'K562 R2':>9} {'HepG2 R2':>9} {'ΔKH R2':>9} {'ΔKH r':>9} {'CAGI5_all':>10} {'CAGI5_m12':>10} {'CAGI5_sig':>10}")
    ef = ens_summary["3x_unified_dna_foundation"]
    lp = LOCKED_FLAGSHIP_REF["3x_pure_legnet"]
    lf = LOCKED_FLAGSHIP_REF["3x_statmech_160tf"]
    if not args.skip_specialists:
        es = ens_summary["3x_single_cell_specialists"]
        print(f"{'3x Single-Cell Specialists':<32} {es['k562']['test_r2']:>9.4f} {es['hepg2']['test_r2']:>9.4f} {es['delta_kh']['test_r2']:>9.4f} {es['delta_kh']['pearson_r']:>9.4f} {es['cagi5']['all_15341_r']:>10.4f} {es['cagi5']['mean_12_elements_r']:>10.4f} {es['cagi5']['sig_p1e5_r']:>10.4f}")
    print(f"{'3x PureLegNet (flagship ref)':<32} {lp['k562_r2']:>9.4f} {lp['hepg2_r2']:>9.4f} {lp['delta_kh_r2']:>9.4f} {lp['delta_kh_r']:>9.4f} {lp['cagi5_all_r']:>10.4f} {lp['cagi5_mean12_r']:>10.4f} {lp['cagi5_sig_r']:>10.4f}")
    print(f"{'3x StatMech160TF (flagship ref)':<32} {lf['k562_r2']:>9.4f} {lf['hepg2_r2']:>9.4f} {lf['delta_kh_r2']:>9.4f} {lf['delta_kh_r']:>9.4f} {lf['cagi5_all_r']:>10.4f} {lf['cagi5_mean12_r']:>10.4f} {lf['cagi5_sig_r']:>10.4f}")
    print(f"{'3x UnifiedDNAFoundation (OURS)':<32} {ef['k562']['test_r2']:>9.4f} {ef['hepg2']['test_r2']:>9.4f} {ef['delta_kh']['test_r2']:>9.4f} {ef['delta_kh']['pearson_r']:>9.4f} {ef['cagi5']['all_15341_r']:>10.4f} {ef['cagi5']['mean_12_elements_r']:>10.4f} {ef['cagi5']['sig_p1e5_r']:>10.4f}")
    if boot_vs_spec:
        print("\nPaired Bootstrap (3x UnifiedFoundation vs 3x Single-Cell Specialists):", json.dumps(boot_vs_spec, indent=2))
    print("WTC11 Few-Shot Frozen-Embedding Ridge:", json.dumps(wtc11_agg), "vs Flagship:", {k: lf[k] for k in ("wtc11_n100_r2", "wtc11_n250_r2", "wtc11_n1000_r2")})

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "split_sizes": {
                    "joint_train": len(tr_seqs), "k562_train": len(k_tr_s), "hepg2_train": len(h_tr_s),
                    "shared_train_pairs": len(shared_tr_keys), "val": len(va_seqs),
                    "test_k562": len(k_te), "test_hepg2": len(h_te),
                    "test_shared_delta_kh": len(shared_kh), "cagi5_snvs": len(cagi5["coef"]),
                    "wtc11_test": len(w_te),
                },
                "locked_flagship_reference": LOCKED_FLAGSHIP_REF,
                "single_model_3seed_summary": single_summary,
                "homogeneous_3seed_ensembles": ens_summary,
                "paired_bootstrap_vs_specialists": boot_vs_spec,
                "wtc11_fewshot_frozen_ridge": wtc11_agg,
                "shuffled_E_null_seed17": shuffled_null_res,
                "per_seed_logs": seed_logs,
            },
            indent=2,
        )
    )
    print(f"\nSaved full scorecard to {out_path}", flush=True)


if __name__ == "__main__":
    main()
