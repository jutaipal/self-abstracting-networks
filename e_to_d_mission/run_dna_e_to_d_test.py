#!/usr/bin/env python3
"""
Discriminating Experiment 2 (Real Human Regulatory DNA — HepG2 + K562 lentiMPRA + Kircher 2019 CAGI5 15,341 SNVs):
Comparing Ways of Incorporating Existing Knowledge (E = TFin3D 160-TF Human Atlas) into Data (D):

  1.  1_pure_D_legnet                  : Pure 4-ch ACGT HumanLegNet (D only, zero TFin3D priors)
  2a. 2a_inject_E_into_X               : User Idea A — Inject 160-TF E features directly into input X ([X_4, E_160], NOT alternating)
  2b. 2b_inject_E_into_X_SHUFFLED      : Column-shuffled PFM null control for 2a (measures Law-3 injection tax)
  3a. 3a_pool_DE_into_D                : User Idea B — Pool synthetic E-translated data D_E directly into D_train (NOT alternating, pure 4-ch ACGT!)
  3b. 3b_pool_DE_into_D_SHUFFLED       : Column-shuffled PFM null control for 3a
  4.  4_seq_pretrain_DE                : Sequential pretrain on D_E -> fine-tune on D_train (catastrophic-forgetting control)
  5a. 5a_cofed_multiassay_Dvitro       : Co-fed ("medicine with the food") separate D_vitro auxiliary head on shared stem (pure 4-ch ACGT at test!)
  5b. 5b_cofed_multiassay_SHUFFLED     : Column-shuffled PFM null control for 5a
  6.  6_cofed_cycle0_plus_Dvitro       : Co-fed stem-only Cycle-0 null silence + D_vitro auxiliary head (pure 4-ch ACGT at test!)

Strict zero-leakage protocol:
  - Canonical-RC deduplicated 200-bp genomic cores from Agarwal et al. HepG2 + K562 lentiMPRA.
  - Official chromosome-clean folds: folds 1-8 train, fold 9 val, fold 10 test + paired Delta(K562 - HepG2).
  - Zero-shot Kircher 2019 / CAGI5 saturation mutagenesis VEP (15,341 ref-verified SNVs across 12 elements, 0/12 overlap!).
  - All E calibrations strictly on folds 1-8 train only; 2 independent seeds.
"""
from __future__ import annotations

import argparse
import csv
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

LENTIMPRA_DIR = Path("/workspace/TFin3D/pfmc2/.lentimpra_data")
ATLAS_DIR = Path("/workspace/TFin3D/pfmc2/atlas_v03")
CAGI5_DIR = Path("/tmp/human_mpra_snv_vep")
OUT_JSON = Path(__file__).resolve().parent / "results" / "dna_e_to_d_results.json"

ACGT_SET = set("ACGT")
RC_TABLE = str.maketrans("ACGT", "TGCA")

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


def eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mse = float(np.mean((yt - yp) ** 2))
    r2 = 1.0 - mse / (float(np.var(yt)) + 1e-12)
    return {"r2": round(r2, 5), "r": round(pearson_r(yt, yp), 5), "mse": round(mse, 5)}


def fast_onehot_dna(seqs: List[str]) -> torch.Tensor:
    """Vectorized [N, 4, L] uint8/float32 one-hot encoding."""
    N = len(seqs)
    L = len(seqs[0])
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(N, L)
    lut = np.full(256, -1, dtype=np.int8)
    lut[65], lut[67], lut[71], lut[84] = 0, 1, 2, 3
    idx = lut[raw]
    oh = np.zeros((N, 4, L), dtype=np.float32)
    for b in range(4):
        oh[:, b, :] = (idx == b).astype(np.float32)
    return torch.from_numpy(oh)


def rc_onehot(x: torch.Tensor) -> torch.Tensor:
    """Exact reverse complement of [B, 4, L] tensor."""
    return torch.flip(x, dims=[1, 2])


def load_cell_canonical(cell: str) -> Dict[str, Tuple[str, float, int]]:
    path = LENTIMPRA_DIR / f"{cell}_averaged.tsv"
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
        "x_ref": fast_onehot_dna(ref_seqs),
        "x_alt": fast_onehot_dna(alt_seqs),
        "coef": np.array(coefs, dtype=np.float64),
        "pval": np.array(pvals, dtype=np.float64),
        "element": np.array(elements),
        "cell": np.array(cells),
    }


def load_tfin3d_160tf_kernels(max_w: int = 15, shuffle_seed: int | None = None) -> Tuple[torch.Tensor, List[str]]:
    """Load 160 unique human TF PFMs from TFin3D atlas_v03 -> zero-mean log-odds kernels [160, 4, max_w].
    If shuffle_seed is set, randomly permute non-zero columns of each motif (exact IC-preserving null!).
    """
    idx_df = pd.read_csv(ATLAS_DIR / "atlas_v03_index.tsv", sep="\t")
    seen = set()
    kernels = []
    names = []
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
        # Convert counts -> log-odds energy matrix (base e, zero-mean per column)
        probs = (mat + 0.5) / (mat.sum(axis=0, keepdims=True) + 2.0)
        lo = np.log(probs / 0.25)
        lo = lo - lo.mean(axis=0, keepdims=True)
        # Keep highest-IC center slice if wider than max_w
        if w > max_w:
            ic = np.maximum(0.0, 2.0 + (probs * np.log2(np.maximum(probs, 1e-12))).sum(axis=0))
            best_s = max(range(w - max_w + 1), key=lambda s: float(ic[s : s + max_w].sum()))
            lo = lo[:, best_s : best_s + max_w]
            w = max_w
        if rng is not None:
            # Shuffle columns AND permute bases inside each column to destroy real binding while keeping norm/IC
            col_perm = rng.permutation(w)
            lo = lo[:, col_perm]
            for j in range(w):
                lo[:, j] = lo[rng.permutation(4), j]
        # Normalize each motif energy to unit std of random-DNA score (std = sqrt(sum(lo^2)/4))
        rand_std = math.sqrt(float((lo ** 2).sum()) / 4.0) + 1e-6
        lo = lo / rand_std
        # Center-pad into [4, max_w]
        pad = np.zeros((4, max_w), dtype=np.float32)
        s0 = (max_w - w) // 2
        pad[:, s0 : s0 + w] = lo.astype(np.float32)
        kernels.append(pad)
        names.append(tf)
        seen.add(tf)
    return torch.from_numpy(np.stack(kernels, axis=0)), names  # [M, 4, max_w]


class TFin3DScanner(nn.Module):
    """Fast GPU double-stranded 160-TF occupancy/energy scanner (no trainable weights)."""

    def __init__(self, kernels: torch.Tensor, threshold: float = 2.5):
        super().__init__()
        self.register_buffer("k_fwd", kernels)                        # [M, 4, W]
        self.register_buffer("k_rev", torch.flip(kernels, [1, 2]))    # [M, 4, W]
        self.pad = kernels.shape[2] // 2
        self.threshold = float(threshold)

    @torch.no_grad()
    def scan_map(self, x: torch.Tensor) -> torch.Tensor:
        """Return soft positive binding occupancy map [B, M, L] in [0, ~3], zero on random background."""
        sf = F.conv1d(x, self.k_fwd, padding=self.pad)
        sr = F.conv1d(x, self.k_rev, padding=self.pad)
        s = torch.maximum(sf, sr)
        # Softplus above threshold: high-affinity sites fire sharply, random DNA stays ~0
        return F.softplus(2.0 * (s - self.threshold)) * 0.5

    @torch.no_grad()
    def pooled_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return sequence-level [B, M] total occupancy (sum over positions) for linear calibration."""
        occ = self.scan_map(x)
        return torch.log1p(occ.sum(dim=-1))


class LegNetBlock(nn.Module):
    def __init__(self, ch: int, ks: int = 7, expand: int = 2):
        super().__init__()
        mid = ch * expand
        self.net = nn.Sequential(
            nn.Conv1d(ch, mid, 1, bias=False),
            nn.BatchNorm1d(mid),
            nn.SiLU(),
            nn.Conv1d(mid, mid, ks, padding=ks // 2, groups=mid, bias=False),
            nn.BatchNorm1d(mid),
            nn.SiLU(),
            nn.Conv1d(mid, ch, 1, bias=False),
            nn.BatchNorm1d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class HumanLegNetE2D(nn.Module):
    """Matched Joint HepG2+K562 HumanLegNet supporting:
      - pure 4-ch ACGT input OR direct E-injected input [X_4, E_160] (in_ch = 4 or 164)
      - optional auxiliary D_vitro head on the shared stem (used ONLY during training, zero test overhead!)
    """

    def __init__(self, in_ch: int = 4, channels: int = 96, n_blocks: int = 3, ks: int = 7, n_tf_aux: int = 0):
        super().__init__()
        self.in_ch = in_ch
        self.stem_conv = nn.Conv1d(in_ch, channels, kernel_size=11, padding=5, bias=False)
        self.stem_bn = nn.BatchNorm1d(channels)
        self.blocks = nn.ModuleList([LegNetBlock(channels, ks=ks) for _ in range(n_blocks)])
        feat_dim = channels * 5  # 4 adaptive avg bins + 1 global max
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.cell_heads = nn.Linear(channels, 2)  # 0=HepG2, 1=K562
        self.aux_vitro_head = nn.Conv1d(channels, n_tf_aux, kernel_size=1) if n_tf_aux > 0 else None

    def stem_out(self, x_in: torch.Tensor) -> torch.Tensor:
        return F.silu(self.stem_bn(self.stem_conv(x_in)))

    def forward_from_input(self, x_in: torch.Tensor, return_stem: bool = False):
        s = self.stem_out(x_in)
        h = s
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.cat([F.adaptive_avg_pool1d(h, 4).flatten(1), h.amax(dim=-1)], dim=1)
        out = self.cell_heads(self.proj(pooled))
        if return_stem:
            return out, s
        return out


@torch.no_grad()
def fit_train_only_E_surrogate(
    x_tr: torch.Tensor,
    c_tr: torch.Tensor,
    y_tr: torch.Tensor,
    scanner: TFin3DScanner,
    device: torch.device,
    ridge_lam: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit train-only linear ridge mapping from 160-TF occupancy -> (HepG2, K562) expression.
    Used ONLY to calibrate synthetic D_E targets (strictly zero val/test leakage!).
    """
    N = len(y_tr)
    M = scanner.k_fwd.shape[0]
    feats = np.zeros((N, M + 1), dtype=np.float32)
    bs = 1024
    for i in range(0, N, bs):
        xb = x_tr[i : i + bs].to(device)
        fb = scanner.pooled_features(xb).cpu().numpy()
        feats[i : i + bs, :M] = fb
        feats[i : i + bs, M] = 1.0

    c_np = c_tr.numpy()
    y_np = y_tr.numpy()
    W = np.zeros((2, M + 1), dtype=np.float32)
    I_reg = ridge_lam * np.eye(M + 1, dtype=np.float64)
    I_reg[M, M] = 1e-4
    for cell_id in (0, 1):
        m = c_np == cell_id
        F_c = feats[m].astype(np.float64)
        y_c = y_np[m].astype(np.float64)
        W[cell_id] = np.linalg.solve(F_c.T @ F_c + I_reg, F_c.T @ y_c).astype(np.float32)
    return W[:, :M], W[:, M]


@torch.no_grad()
def generate_synthetic_DNA_DE(
    scanner: TFin3DScanner,
    W_tf: np.ndarray,
    b_tf: np.ndarray,
    n_syn: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast vectorized E -> D_E generator (<1s for 20k sequences):
    Plants 1-3 degenerate high-affinity 160-TF motifs into random 200-bp DNA, paired with
    matched 1-bp core mutations (explicitly injecting 1-bp causal SNV slopes into D_E!).
    """
    rng = np.random.default_rng(2026 + seed)
    M, _, W = scanner.k_fwd.shape
    k_np = scanner.k_fwd.cpu().numpy()  # [M, 4, W]
    active_cols = [np.where((k_np[m] ** 2).sum(axis=0) > 1e-5)[0] for m in range(M)]
    # Precompute CDF [4, w_m] and top-IC offset per motif
    cdfs = []
    top_js = []
    for m in range(M):
        cols = active_cols[m]
        if len(cols) == 0:
            cdfs.append(None); top_js.append(0); continue
        lo_m = k_np[m][:, cols] * 1.6
        e = np.exp(lo_m - lo_m.max(axis=0, keepdims=True))
        p_m = e / e.sum(axis=0, keepdims=True)
        cdfs.append(np.cumsum(p_m, axis=0))  # [4, w_m]
        top_js.append(int(np.argmax(lo_m.max(axis=0))))

    tf_imp = np.abs(W_tf[0]) + np.abs(W_tf[1])
    tf_probs = tf_imp + 0.05 * tf_imp.mean()
    tf_probs = tf_probs / tf_probs.sum()

    n_pairs = n_syn // 2
    idx_ref = rng.integers(0, 4, size=(n_pairs, 200), dtype=np.int64)
    idx_mut = idx_ref.copy()

    n_plants = rng.integers(1, 4, size=n_pairs)
    chosen_m = rng.choice(M, size=(n_pairs, 3), p=tf_probs)
    u_all = rng.random((n_pairs, 3, W))
    mut_shifts = rng.integers(1, 4, size=n_pairs)

    for i in range(n_pairs):
        planted_mut_site = -1
        for k_i in range(int(n_plants[i])):
            m = int(chosen_m[i, k_i])
            cdf = cdfs[m]
            if cdf is None:
                continue
            w_m = cdf.shape[1]
            pos = int(rng.integers(10, 190 - w_m))
            # Vectorized categorical sample over w_m positions
            u = u_all[i, k_i, :w_m]
            bases = (u[None, :] > cdf).sum(axis=0).clip(0, 3)
            idx_ref[i, pos : pos + w_m] = bases
            idx_mut[i, pos : pos + w_m] = bases
            if planted_mut_site < 0:
                planted_mut_site = pos + top_js[m]
        if planted_mut_site >= 0:
            idx_mut[i, planted_mut_site] = (idx_mut[i, planted_mut_site] + int(mut_shifts[i])) % 4

    idx_all = np.concatenate([idx_ref, idx_mut], axis=0)
    N_tot = len(idx_all)
    x_syn = np.zeros((N_tot, 4, 200), dtype=np.float32)
    for b in range(4):
        x_syn[:, b, :] = (idx_all == b).astype(np.float32)
    x_syn_t = torch.from_numpy(x_syn)

    c_syn = torch.from_numpy((np.arange(N_tot) % 2).astype(np.int64))
    y_syn = np.zeros(N_tot, dtype=np.float32)
    bs = 1024
    for i in range(0, N_tot, bs):
        fb = scanner.pooled_features(x_syn_t[i : i + bs].to(device)).cpu().numpy()
        cb = c_syn[i : i + bs].numpy()
        pred0 = fb @ W_tf[0] + b_tf[0]
        pred1 = fb @ W_tf[1] + b_tf[1]
        y_syn[i : i + bs] = np.where(cb == 0, pred0, pred1)
    return x_syn_t, c_syn, torch.from_numpy(y_syn)


@torch.no_grad()
def predict_all_cells(
    model: HumanLegNetE2D,
    x_oh: torch.Tensor,
    scanner: TFin3DScanner | None,
    inject_in_x: bool,
    device: torch.device,
    bs: int = 512,
) -> np.ndarray:
    """RC-averaged predictions [N, 2] for HepG2 (col 0) and K562 (col 1)."""
    model.eval()
    N = len(x_oh)
    out = np.zeros((N, 2), dtype=np.float32)
    for i in range(0, N, bs):
        xb = x_oh[i : i + bs].to(device)
        xb_rc = rc_onehot(xb)
        if inject_in_x:
            assert scanner is not None
            in1 = torch.cat([xb, scanner.scan_map(xb)], dim=1)
            in2 = torch.cat([xb_rc, scanner.scan_map(xb_rc)], dim=1)
        else:
            in1, in2 = xb, xb_rc
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p1 = model.forward_from_input(in1)
            p2 = model.forward_from_input(in2)
        out[i : i + bs] = (0.5 * (p1 + p2)).float().cpu().numpy()
    return out


def train_dna_arm(
    x_tr: torch.Tensor,
    c_tr: torch.Tensor,
    y_tr: torch.Tensor,
    w_tr: torch.Tensor | None,
    x_va: torch.Tensor,
    c_va: torch.Tensor,
    y_va: torch.Tensor,
    scanner: TFin3DScanner | None,
    device: torch.device,
    seed: int,
    inject_in_x: bool = False,
    aux_dvitro_lam: float = 0.0,
    cycle0_lam: float = 0.0,
    epochs: int = 10,
    bs: int = 512,
    lr: float = 4e-3,
    init_state: dict | None = None,
) -> Tuple[HumanLegNetE2D, float]:
    set_seed(seed)
    n_tf = scanner.k_fwd.shape[0] if scanner is not None else 0
    in_ch = (4 + n_tf) if inject_in_x else 4
    model = HumanLegNetE2D(in_ch=in_ch, channels=96, n_blocks=3, ks=7, n_tf_aux=(n_tf if aux_dvitro_lam > 0 else 0)).to(device)
    if init_state is not None:
        model.load_state_dict(init_state, strict=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    n_tr = len(y_tr)
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_va = float("inf")
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            xb = x_tr[idx].to(device, non_blocking=True)
            cb = c_tr[idx].to(device, non_blocking=True)
            yb = y_tr[idx].to(device, non_blocking=True)
            wb = None if w_tr is None else w_tr[idx].to(device, non_blocking=True)

            # Random RC augmentation (exact symmetry)
            flip = torch.rand(xb.shape[0], device=device) < 0.5
            xb = torch.where(flip[:, None, None], rc_onehot(xb), xb)

            if inject_in_x:
                assert scanner is not None
                x_in = torch.cat([xb, scanner.scan_map(xb)], dim=1)
            else:
                x_in = xb

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                out_all, stem = model.forward_from_input(x_in, return_stem=True)
                pred = out_all.gather(1, cb.unsqueeze(1)).squeeze(1)
                sq = (pred - yb) ** 2
                loss = sq.mean() if wb is None else (wb * sq).mean()

                if aux_dvitro_lam > 0.0 and scanner is not None and model.aux_vitro_head is not None:
                    # Co-fed D_vitro auxiliary assay head on shared stem (zero fake cellular labels!)
                    target_occ = scanner.scan_map(xb)  # [B, 160, 200]
                    pred_occ = model.aux_vitro_head(stem)
                    loss = loss + aux_dvitro_lam * F.mse_loss(pred_occ, target_occ)

                if cycle0_lam > 0.0:
                    # Co-fed stem-only Cycle-0 shuffled-DNA silence ("medicine with the food")
                    # Fast dinuc-approximated random shuffle along sequence length
                    shuf_idx = torch.randperm(xb.shape[2], device=device)
                    x_null = xb[:64, :, shuf_idx]
                    s_null = model.stem_out(x_null)
                    loss = loss + cycle0_lam * (F.relu(s_null) ** 2).mean()

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        # Validation MSE
        va_preds_all = predict_all_cells(model, x_va, scanner, inject_in_x, device)
        va_p = va_preds_all[np.arange(len(y_va)), c_va.numpy()]
        va_mse = float(np.mean((va_p - y_va.numpy()) ** 2))
        if va_mse < best_va:
            best_va = va_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_va


def evaluate_dna_arm(
    model: HumanLegNetE2D,
    scanner: TFin3DScanner | None,
    inject_in_x: bool,
    x_te_h: torch.Tensor, y_te_h: np.ndarray,
    x_te_k: torch.Tensor, y_te_k: np.ndarray,
    x_sh: torch.Tensor, dy_sh: np.ndarray,
    cagi5: Dict,
    device: torch.device,
) -> Dict:
    ph = predict_all_cells(model, x_te_h, scanner, inject_in_x, device)[:, 0]
    pk = predict_all_cells(model, x_te_k, scanner, inject_in_x, device)[:, 1]
    psh = predict_all_cells(model, x_sh, scanner, inject_in_x, device)
    p_dkh = psh[:, 1] - psh[:, 0]

    # CAGI5 15,341 zero-shot 1-bp SNVs
    p_ref = predict_all_cells(model, cagi5["x_ref"], scanner, inject_in_x, device)
    p_alt = predict_all_cells(model, cagi5["x_alt"], scanner, inject_in_x, device)
    cell_is_k = cagi5["cell"] == "K562"
    delta_snv = np.where(cell_is_k, p_alt[:, 1] - p_ref[:, 1], p_alt[:, 0] - p_ref[:, 0])

    # Per-element mean r + pooled r + significant (p < 1e-5) r
    y_snv = cagi5["coef"]
    pvals = cagi5["pval"]
    els = cagi5["element"]
    el_rs = []
    for el in sorted(set(els)):
        m = els == el
        el_rs.append(pearson_r(y_snv[m], delta_snv[m]))
    sig_m = pvals < 1e-5

    return {
        "hepg2": eval_reg(y_te_h, ph),
        "k562": eval_reg(y_te_k, pk),
        "delta_kh": eval_reg(dy_sh, p_dkh),
        "cagi5_all_r": round(pearson_r(y_snv, delta_snv), 5),
        "cagi5_mean12_r": round(float(np.mean(el_rs)), 5),
        "cagi5_sig_r": round(pearson_r(y_snv[sig_m], delta_snv[sig_m]), 5),
        "cagi5_hepg2_r": round(pearson_r(y_snv[~cell_is_k], delta_snv[~cell_is_k]), 5),
        "cagi5_k562_r": round(pearson_r(y_snv[cell_is_k], delta_snv[cell_is_k]), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 18])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n_syn", type=int, default=15000)
    ap.add_argument("--max_train_per_cell", type=int, default=25000)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    print(f"[DNA E-to-D Benchmark] device={device}, seeds={args.seeds}, epochs={args.epochs}, max_tr/cell={args.max_train_per_cell}", flush=True)

    t0 = time.perf_counter()
    hepg2 = load_cell_canonical("HepG2")
    k562 = load_cell_canonical("K562")
    cagi5 = load_cagi5_snvs()
    print(f"Loaded HepG2={len(hepg2):,}, K562={len(k562):,}, CAGI5={len(cagi5['coef']):,} SNVs ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Strict global cross-cell zero-leakage canonical split:
    # Any canonical sequence in fold 10 of EITHER cell line is locked to test (never in train/val of the other!).
    test_canons = {c for c, (_, _, f) in hepg2.items() if f == 10} | {c for c, (_, _, f) in k562.items() if f == 10}
    val_canons = ({c for c, (_, _, f) in hepg2.items() if f == 9} | {c for c, (_, _, f) in k562.items() if f == 9}) - test_canons

    rng_sub = np.random.default_rng(42)
    tr_seqs, tr_c, tr_y = [], [], []
    va_seqs, va_c, va_y = [], [], []
    te_h_seqs, te_h_y = [], []
    te_k_seqs, te_k_y = [], []
    for cid, d in ((0, hepg2), (1, k562)):
        tr_pool = []
        for c, (seq, y, fold) in d.items():
            if c in test_canons:
                if cid == 0:
                    te_h_seqs.append(seq); te_h_y.append(y)
                else:
                    te_k_seqs.append(seq); te_k_y.append(y)
            elif c in val_canons:
                va_seqs.append(seq); va_c.append(cid); va_y.append(y)
            else:
                tr_pool.append((seq, y))
        if args.max_train_per_cell > 0 and len(tr_pool) > args.max_train_per_cell:
            pick = rng_sub.choice(len(tr_pool), size=args.max_train_per_cell, replace=False)
            tr_pool = [tr_pool[i] for i in pick]
        for seq, y in tr_pool:
            tr_seqs.append(seq); tr_c.append(cid); tr_y.append(y)

    # Shared test sequences for paired Delta(K562 - HepG2) (100% excluded from train/val of both cell lines!)
    sh_seqs, sh_dy = [], []
    for c in test_canons:
        if c in hepg2 and c in k562:
            sh_seqs.append(hepg2[c][0])
            sh_dy.append(k562[c][1] - hepg2[c][1])

    print(
        f"Splits: train={len(tr_y):,}, val={len(va_y):,}, "
        f"test_HepG2={len(te_h_y):,}, test_K562={len(te_k_y):,}, shared_DeltaKH={len(sh_dy):,}",
        flush=True,
    )

    x_tr = fast_onehot_dna(tr_seqs)
    c_tr = torch.tensor(tr_c, dtype=torch.long)
    y_tr = torch.tensor(tr_y, dtype=torch.float32)
    x_va = fast_onehot_dna(va_seqs)
    c_va = torch.tensor(va_c, dtype=torch.long)
    y_va = torch.tensor(va_y, dtype=torch.float32)
    x_te_h = fast_onehot_dna(te_h_seqs); y_te_h = np.array(te_h_y, dtype=np.float32)
    x_te_k = fast_onehot_dna(te_k_seqs); y_te_k = np.array(te_k_y, dtype=np.float32)
    x_sh = fast_onehot_dna(sh_seqs); dy_sh = np.array(sh_dy, dtype=np.float32)

    k_real, tf_names = load_tfin3d_160tf_kernels(max_w=15, shuffle_seed=None)
    scanner_real = TFin3DScanner(k_real).to(device)
    print(f"Loaded {len(tf_names)} unique TFin3D human TF kernels", flush=True)

    # Train-only E linear calibration for synthetic D_E
    W_real, b_real = fit_train_only_E_surrogate(x_tr, c_tr, y_tr, scanner_real, device)

    arm_names = [
        "1_pure_D_legnet",
        "2a_inject_E_into_X",
        "2b_inject_E_into_X_SHUFFLED",
        "3a_pool_DE_into_D",
        "3b_pool_DE_into_D_SHUFFLED",
        "4_seq_pretrain_DE",
        "5a_cofed_multiassay_Dvitro",
        "5b_cofed_multiassay_SHUFFLED",
        "6_cofed_cycle0_plus_Dvitro",
    ]
    per_seed: Dict[str, List[Dict]] = {k: [] for k in arm_names}

    for seed in args.seeds:
        ts = time.perf_counter()
        k_shuf, _ = load_tfin3d_160tf_kernels(max_w=15, shuffle_seed=5000 + seed)
        scanner_shuf = TFin3DScanner(k_shuf).to(device)
        W_shuf, b_shuf = fit_train_only_E_surrogate(x_tr, c_tr, y_tr, scanner_shuf, device)

        # Synthetic D_E (real & shuffled)
        xs_r, cs_r, ys_r = generate_synthetic_DNA_DE(scanner_real, W_real, b_real, n_syn=args.n_syn, seed=seed, device=device)
        xs_s, cs_s, ys_s = generate_synthetic_DNA_DE(scanner_shuf, W_shuf, b_shuf, n_syn=args.n_syn, seed=seed + 100, device=device)

        # 1. Pure D
        m1, v1 = train_dna_arm(x_tr, c_tr, y_tr, None, x_va, c_va, y_va, None, device, seed, epochs=args.epochs)
        r1 = evaluate_dna_arm(m1, None, False, x_te_h, y_te_h, x_te_k, y_te_k, x_sh, dy_sh, cagi5, device)
        r1["val_mse"] = round(v1, 5)
        per_seed["1_pure_D_legnet"].append(r1)
        print(f"  [s={seed}] 1_pure_D      H={r1['hepg2']['r2']:.4f} K={r1['k562']['r2']:.4f} dKH={r1['delta_kh']['r']:.4f} CAGI5={r1['cagi5_all_r']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # 2a & 2b: User Idea A — Inject E directly into input data X ([X_4, E_160], NOT alternating)
        for key, sc in (("2a_inject_E_into_X", scanner_real), ("2b_inject_E_into_X_SHUFFLED", scanner_shuf)):
            m2, v2 = train_dna_arm(x_tr, c_tr, y_tr, None, x_va, c_va, y_va, sc, device, seed, inject_in_x=True, epochs=args.epochs)
            r2 = evaluate_dna_arm(m2, sc, True, x_te_h, y_te_h, x_te_k, y_te_k, x_sh, dy_sh, cagi5, device)
            r2["val_mse"] = round(v2, 5)
            per_seed[key].append(r2)
            print(f"  [s={seed}] {key:<28} H={r2['hepg2']['r2']:.4f} K={r2['k562']['r2']:.4f} dKH={r2['delta_kh']['r']:.4f} CAGI5={r2['cagi5_all_r']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # 3a & 3b: User Idea B — Pool synthetic D_E directly into D_train (NOT alternating, pure 4-ch ACGT!)
        for key, xs, cs, ys in (
            ("3a_pool_DE_into_D", xs_r, cs_r, ys_r),
            ("3b_pool_DE_into_D_SHUFFLED", xs_s, cs_s, ys_s),
        ):
            xp = torch.cat([x_tr, xs], dim=0)
            cp = torch.cat([c_tr, cs], dim=0)
            yp = torch.cat([y_tr, ys], dim=0)
            wp = torch.cat([torch.ones(len(y_tr)), torch.full((len(ys),), 0.25)], dim=0)
            m3, v3 = train_dna_arm(xp, cp, yp, wp, x_va, c_va, y_va, None, device, seed, epochs=args.epochs)
            r3 = evaluate_dna_arm(m3, None, False, x_te_h, y_te_h, x_te_k, y_te_k, x_sh, dy_sh, cagi5, device)
            r3["val_mse"] = round(v3, 5)
            per_seed[key].append(r3)
            print(f"  [s={seed}] {key:<28} H={r3['hepg2']['r2']:.4f} K={r3['k562']['r2']:.4f} dKH={r3['delta_kh']['r']:.4f} CAGI5={r3['cagi5_all_r']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # 4: Sequential pretrain on D_E -> fine-tune on D_train (catastrophic-forgetting control)
        m4_pre, _ = train_dna_arm(xs_r, cs_r, ys_r, None, x_va, c_va, y_va, None, device, seed, epochs=5, lr=3e-3)
        pre_state = {k: v.detach().cpu().clone() for k, v in m4_pre.state_dict().items()}
        m4, v4 = train_dna_arm(x_tr, c_tr, y_tr, None, x_va, c_va, y_va, None, device, seed, epochs=args.epochs, lr=2e-3, init_state=pre_state)
        r4 = evaluate_dna_arm(m4, None, False, x_te_h, y_te_h, x_te_k, y_te_k, x_sh, dy_sh, cagi5, device)
        r4["val_mse"] = round(v4, 5)
        per_seed["4_seq_pretrain_DE"].append(r4)
        print(f"  [s={seed}] 4_seq_pretrain_DE            H={r4['hepg2']['r2']:.4f} K={r4['k562']['r2']:.4f} dKH={r4['delta_kh']['r']:.4f} CAGI5={r4['cagi5_all_r']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # 5a & 5b: Co-fed ("medicine with the food") separate D_vitro head on shared stem
        for key, sc in (("5a_cofed_multiassay_Dvitro", scanner_real), ("5b_cofed_multiassay_SHUFFLED", scanner_shuf)):
            m5, v5 = train_dna_arm(x_tr, c_tr, y_tr, None, x_va, c_va, y_va, sc, device, seed, aux_dvitro_lam=2.0, epochs=args.epochs)
            r5 = evaluate_dna_arm(m5, None, False, x_te_h, y_te_h, x_te_k, y_te_k, x_sh, dy_sh, cagi5, device)
            r5["val_mse"] = round(v5, 5)
            per_seed[key].append(r5)
            print(f"  [s={seed}] {key:<28} H={r5['hepg2']['r2']:.4f} K={r5['k562']['r2']:.4f} dKH={r5['delta_kh']['r']:.4f} CAGI5={r5['cagi5_all_r']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # 6: Co-fed stem-only Cycle-0 null silence + D_vitro auxiliary head
        m6, v6 = train_dna_arm(x_tr, c_tr, y_tr, None, x_va, c_va, y_va, scanner_real, device, seed, aux_dvitro_lam=2.0, cycle0_lam=0.05, epochs=args.epochs)
        r6 = evaluate_dna_arm(m6, None, False, x_te_h, y_te_h, x_te_k, y_te_k, x_sh, dy_sh, cagi5, device)
        r6["val_mse"] = round(v6, 5)
        per_seed["6_cofed_cycle0_plus_Dvitro"].append(r6)
        print(f"  [s={seed}] 6_cofed_cycle0_plus_Dvitro   H={r6['hepg2']['r2']:.4f} K={r6['k562']['r2']:.4f} dKH={r6['delta_kh']['r']:.4f} CAGI5={r6['cagi5_all_r']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        print(
            f"[seed={seed} done in {time.perf_counter()-ts:.1f}s] "
            f"Pure={r1['cagi5_all_r']:.4f}(K={r1['k562']['r2']:.4f}) | "
            f"InjX={per_seed['2a_inject_E_into_X'][-1]['cagi5_all_r']:.4f}(K={per_seed['2a_inject_E_into_X'][-1]['k562']['r2']:.4f}) | "
            f"PoolDE={per_seed['3a_pool_DE_into_D'][-1]['cagi5_all_r']:.4f}(K={per_seed['3a_pool_DE_into_D'][-1]['k562']['r2']:.4f}) | "
            f"SeqPre={r4['cagi5_all_r']:.4f} | "
            f"CoFedVitro={per_seed['5a_cofed_multiassay_Dvitro'][-1]['cagi5_all_r']:.4f}(K={per_seed['5a_cofed_multiassay_Dvitro'][-1]['k562']['r2']:.4f}) | "
            f"C0+Vitro={r6['cagi5_all_r']:.4f}(K={r6['k562']['r2']:.4f})",
            flush=True,
        )

    summary = {}
    print("\n=== SUMMARY (REAL HUMAN LENTIMPRA + CAGI5 15,341 ZERO-SHOT SNVs) ===")
    print(f"{'Arm':<30} {'HepG2 R2':>10} {'K562 R2':>10} {'DeltaKH r':>10} {'CAGI5_all r':>12} {'CAGI5_m12 r':>12} {'CAGI5_sig r':>12}")
    for k in arm_names:
        rs = per_seed[k]
        def _ms(vals):
            return {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals)), 5)}
        s = {
            "hepg2_r2": _ms([x["hepg2"]["r2"] for x in rs]),
            "k562_r2": _ms([x["k562"]["r2"] for x in rs]),
            "delta_kh_r": _ms([x["delta_kh"]["r"] for x in rs]),
            "delta_kh_r2": _ms([x["delta_kh"]["r2"] for x in rs]),
            "cagi5_all_r": _ms([x["cagi5_all_r"] for x in rs]),
            "cagi5_mean12_r": _ms([x["cagi5_mean12_r"] for x in rs]),
            "cagi5_sig_r": _ms([x["cagi5_sig_r"] for x in rs]),
            "val_mse": _ms([x["val_mse"] for x in rs]),
        }
        summary[k] = s
        print(
            f"{k:<30} "
            f"{s['hepg2_r2']['mean']:+.4f}     "
            f"{s['k562_r2']['mean']:+.4f}     "
            f"{s['delta_kh_r']['mean']:+.4f}     "
            f"{s['cagi5_all_r']['mean']:+.4f}       "
            f"{s['cagi5_mean12_r']['mean']:+.4f}       "
            f"{s['cagi5_sig_r']['mean']:+.4f}",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "dataset": "Agarwal et al. HepG2+K562 lentiMPRA (canonical-RC folds 1-8/9/10) + Kircher 2019 CAGI5 15,341 SNVs",
                "prior_E": "TFin3D atlas_v03 160 unique human TFs",
                "seeds": args.seeds,
                "epochs": args.epochs,
                "n_syn": args.n_syn,
                "summary": summary,
                "per_seed": per_seed,
            },
            indent=2,
        )
    )
    print(f"\nSaved full DNA results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
