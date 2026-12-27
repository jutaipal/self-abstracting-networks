#!/usr/bin/env python3
"""
Real Experimental Heterotypic Layer-2 Priors (CAP-SELEX + PDB 1KX5 Nucleosome Clash)
with Law-1 Bayes-Damped Gating & Raw-DNA Bypass on Real Human lentiMPRA (WTC11, HepG2, K562).

Strict Zero-Leakage Protocol:
  - Canonical-RC deduplicated 200-bp genomic cores (seq[15:215], rev == 0).
  - Official chromosome-disjoint folds: Train = folds 1-8, Val = fold 9, Test = fold 10.
  - All L1 & L2 priors come strictly from in vitro / structural data (zero MPRA label peeking):
      * L1  : 160 unique human TFin3D atlas_v03 TFs (70 Tier-1, 12 Tier-2, 55 Tier-3, 23 Tier-4 Boltz-2)
              raw unsaturated DDG + per-TF biophysical thresholds mu_m = 0.72 * S_max_m + local steric pool
      * L2A : Real PDB 1KX5 crystal nucleosome clash & pioneer-relief profiles (nucleosome_159tf_clash_atlas.json):
              pioneer TFs collaboratively open chromatin g_open(x); high-clash gyre-clashers are gated harder!
      * L2B : Sparse real experimental CAP-SELEX heterodimer graph (1,898 Jolma 2015 + Xie 2025 rows):
              - 119 exact experimental TF-TF heterodimer pairs (with zero-init sparse edge relaxation!)
              - Heterotypic CAP-SELEX family-pair compatibility J_cap_fam (strictly fam_i != fam_j!)
      * L3  : Signed unsaturated Michaelis-Menten finite-cofactor saturation readout.

Two Rigorous Null-Controlled Evaluations across WTC11, HepG2, and K562 (N = 2,000 & Full Scale):
  Part 1 — Pure Analytical Biophysical Models (~350-500 params, zero DNA trunk):
    - hard_L1_only            : Analytical L1 (160-TF Boltzmann steric) + L3 MM only
    - hard_L123_wrong_null    : Identical to hard_L123_real, but 1KX5 & CAP-SELEX edges randomly permuted!
    - hard_L123_1kx5_only     : Analytical L1 + real PDB 1KX5 nucleosome pioneer/clasher gate + L3 MM
    - hard_L123_capselex_only : Analytical L1 + real sparse CAP-SELEX heterodimer graph + L3 MM
    - hard_L123_real_full     : Analytical L1 + real 1KX5 + real CAP-SELEX + L3 MM

  Part 2 — Full Hybrids with Raw-DNA Bypass + Law-1 Bayes-Damped Gating (~70k params):
    - dna_only                : Strong RC-equivariant 4-block Raw-DNA ResConvNet (ch=64)
    - dna_plus_L1_only        : Raw-DNA + Law-1 Bayes-damped analytical L1 only
    - dna_plus_L2_wrong_null  : Raw-DNA + L1 + permuted 1KX5 & permuted CAP-SELEX L2 (exact matched null!)
    - dna_plus_L2_1kx5_only   : Raw-DNA + L1 + real PDB 1KX5 nucleosome gate
    - dna_plus_L2_real_full   : Raw-DNA + L1 + real 1KX5 + real sparse CAP-SELEX + Law-1 Bayes-damped gate
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from real_l2_priors import load_real_160tf_and_l2_priors

DATA_DIR = Path("/tmp/human_mpra_data")
ACGT_SET = set("ACGT")
RC_TABLE = str.maketrans("ACGT", "TGCA")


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
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_r(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return pearson_r(ra, rb)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = np.asarray(y_true, np.float64).ravel(), np.asarray(y_pred, np.float64).ravel()
    return float(1.0 - np.sum((yt - yp) ** 2) / max(np.sum((yt - yt.mean()) ** 2), 1e-12))


def load_cell_splits(cell: str) -> Dict[str, Tuple[List[str], np.ndarray]]:
    path = DATA_DIR / f"{cell}_averaged.tsv"
    assert path.exists(), f"Missing {path}"
    by_canon: Dict[str, Tuple[str, List[float], int]] = {}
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
            val = float(row["mean_value"])
            fold = int(row["fold"])
            if c not in by_canon:
                by_canon[c] = (core, [val], fold)
            else:
                by_canon[c][1].append(val)

    splits: Dict[str, Tuple[List[str], List[float]]] = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for core, vals, fold in by_canon.values():
        y = float(np.mean(vals))
        key = "test" if fold == 10 else ("val" if fold == 9 else "train")
        splits[key][0].append(core)
        splits[key][1].append(y)

    c_tr = {canon_str(s) for s in splits["train"][0]}
    c_va = {canon_str(s) for s in splits["val"][0]}
    c_te = {canon_str(s) for s in splits["test"][0]}
    assert len(c_tr & c_va) == 0 and len(c_tr & c_te) == 0 and len(c_va & c_te) == 0
    return {k: (v[0], np.asarray(v[1], dtype=np.float32)) for k, v in splits.items()}


def encode_uint8_idx(seqs: List[str]) -> np.ndarray:
    """Compact uint8 DNA index array (N, L) in {0,1,2,3} — uses 16x less RAM than float32 one-hot!"""
    N, L = len(seqs), len(seqs[0])
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(N, L)
    lut = np.zeros(256, dtype=np.uint8)
    lut[65], lut[67], lut[71], lut[84] = 0, 1, 2, 3
    return lut[raw]


def idx_to_onehot(idx_b: torch.Tensor) -> torch.Tensor:
    """Fast GPU/CPU one-hot conversion: (B, L) uint8/long -> (B, 4, L) float32."""
    return F.one_hot(idx_b.long(), num_classes=4).permute(0, 2, 1).float()


@torch.no_grad()
def precompute_160tf_tracks(
    idx_np: np.ndarray, pwms: List[np.ndarray], device: torch.device, bin_size: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute at 4-bp resolution (50 bins across 200 bp -> 3-bin window = exact <= 12 bp 3D contact range!):
      - S_tf  : (N, M, 50) float16 raw unsaturated DS max-PWM log-odds binned by max over 4 bp
      - E_dna : (N, 2, 50) float32 local GC fraction + poly-A/T stiffness proxy
    """
    N, L = idx_np.shape
    M = len(pwms)
    B_out = L // bin_size
    S_tf = np.empty((N, M, B_out), dtype=np.float16)
    E_dna = np.empty((N, 2, B_out), dtype=np.float32)

    by_w: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for m, p in enumerate(pwms):
        by_w.setdefault(p.shape[1], []).append((m, p))

    groups = []
    for W, items in by_w.items():
        idxs = [it[0] for it in items]
        wf = torch.from_numpy(np.stack([it[1] for it in items], axis=0)).to(device)
        wr = wf.flip(dims=[1, 2])
        groups.append((W, idxs, wf, wr))

    chunk = 1024
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        xb = idx_to_onehot(torch.from_numpy(idx_np[s:e]).to(device))  # (B, 4, L)
        for W, idxs, wf, wr in groups:
            pl = (W - 1) // 2
            pr = W - 1 - pl
            xp = F.pad(xb, (pl, pr))
            sc = torch.maximum(F.conv1d(xp, wf), F.conv1d(xp, wr))
            sc_bin = F.max_pool1d(sc, kernel_size=bin_size, stride=bin_size)
            S_tf[s:e, idxs, :] = sc_bin.to(torch.float16).cpu().numpy()

        gc_t = xb[:, 1, :] + xb[:, 2, :]
        at_a = F.avg_pool1d(xb[:, 0:1, :], kernel_size=5, stride=1, padding=2).squeeze(1)
        at_t = F.avg_pool1d(xb[:, 3:4, :], kernel_size=5, stride=1, padding=2).squeeze(1)
        poly_at = torch.maximum(at_a, at_t) ** 2
        E_dna[s:e, 0, :] = F.avg_pool1d(gc_t.unsqueeze(1), kernel_size=bin_size, stride=bin_size).squeeze(1).cpu().numpy()
        E_dna[s:e, 1, :] = F.avg_pool1d(poly_at.unsqueeze(1), kernel_size=bin_size, stride=bin_size).squeeze(1).cpu().numpy()

    return S_tf, E_dna


class AnalyticalRealL2Scaffold(nn.Module):
    """
    Compact (~350-500 param) Pure Analytical L1 -> L2 -> L3 Biophysical Model:
      - L1  : 160-TF raw-DDG Boltzmann + local 24-bp steric competition
      - L2A : Real PDB 1KX5 crystal pioneer vs. gyre-clasher chromatin gate
      - L2B : Sparse real experimental CAP-SELEX 119-pair heterodimers (with zero-init sparse edge delta!)
              + heterotypic CAP-SELEX family-pair proximity co-binding J_cap_fam
      - L3  : Signed unsaturated Michaelis-Menten finite-cofactor saturation readout

    Modes:
      - 'L1_only'       : L1 + L3 only (no L2 chromatin or CAP-SELEX)
      - '1kx5_only'     : L1 + real PDB 1KX5 pioneer/clasher gate + L3
      - 'capselex_only' : L1 + real sparse CAP-SELEX heterodimers + L3
      - 'real_full'     : L1 + real 1KX5 + real sparse CAP-SELEX + L3
      - 'wrong_null'    : Identical to 'real_full', except 1KX5 vectors & CAP-SELEX edges are randomly permuted!
    """

    def __init__(self, priors: Dict, mode: str = "real_full", null_seed: int = 777):
        super().__init__()
        self.mode = mode
        M = len(priors["tf_names"])
        self.M = M

        # L1 parameters
        self.mu = nn.Parameter(torch.from_numpy((0.72 * priors["s_max"]).astype(np.float32)))
        self.beta_l1 = nn.Parameter(torch.tensor(0.60))
        self.steric_l1 = nn.Parameter(torch.tensor(0.30))

        # Prepare L2 priors (optionally permuted for strict structural null!)
        u_pio = priors["u_pioneer"].copy()
        c_cl = priors["c_clash"].copy()
        cap_edges = priors["cap_edges"].copy()  # (E, 2)
        cap_w = priors["cap_weights"].copy()
        J_fam = priors["J_cap_fam"].copy()

        if mode == "wrong_null":
            rng = np.random.default_rng(null_seed)
            perm = rng.permutation(M)
            u_pio = u_pio[perm]
            c_cl = c_cl[perm]
            # Permute CAP-SELEX edge endpoints consistently (same degree distribution & sparsity, wrong pairs!)
            cap_edges = np.stack([perm[cap_edges[:, 0]], perm[cap_edges[:, 1]]], axis=1)
            J_fam = J_fam[np.ix_(perm, perm)]

        self.register_buffer("u_pio", torch.from_numpy(u_pio))
        self.register_buffer("c_clash", torch.from_numpy(c_cl))
        self.register_buffer("cap_i", torch.from_numpy(cap_edges[:, 0]).long())
        self.register_buffer("cap_j", torch.from_numpy(cap_edges[:, 1]).long())
        self.register_buffer("cap_w_init", torch.from_numpy(cap_w))
        self.register_buffer("J_fam", torch.from_numpy(J_fam))

        self.use_1kx5 = mode in ("1kx5_only", "real_full", "wrong_null")
        self.use_cap = mode in ("capselex_only", "real_full", "wrong_null")

        if self.use_1kx5:
            self.evict_w = nn.Parameter(torch.tensor(0.8))
            self.gc_w = nn.Parameter(torch.tensor(1.2))
            self.at_w = nn.Parameter(torch.tensor(0.8))
            self.nuc_bias = nn.Parameter(torch.tensor(0.2))
            self.clash_gate_strength = nn.Parameter(torch.tensor(0.5))  # sigmoid -> ~0.62
            self.w_open = nn.Parameter(torch.tensor(0.1))

        if self.use_cap:
            # Signed cell-state activity weights on ONLY the E=119 exact CAP-SELEX heterodimers (zero-init!)
            # Allows each cell line to assign + (activator dimer) or - (repressor dimer) without cancellation,
            # while paying only p_cal = 119 instead of O(M^2) = 25,600!
            self.v_cap_exact = nn.Parameter(torch.zeros(len(cap_w)))
            # Plus per-TF heterotypic family-partner summary weights (sparse, zero-init, p_cal = M)
            self.v_cap_fam = nn.Parameter(torch.zeros(M))

        # L3 finite-cofactor signed Michaelis-Menten readout
        self.w_tf = nn.Parameter(torch.zeros(M))
        self.w_gc_lin = nn.Parameter(torch.tensor(0.0))
        self.w_at_lin = nn.Parameter(torch.tensor(0.0))
        self.km_sat = nn.Parameter(torch.tensor(2.5))
        self.l3_scale = nn.Parameter(torch.tensor(1.5))
        self.l3_bias = nn.Parameter(torch.tensor(0.0))

    def forward_features(self, s_tf: torch.Tensor, e_dna: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (y_pred, occ_gated) so hybrid can optionally read L2 states."""
        # --- L1: 160-TF raw-DDG Boltzmann + local 12-bp steric competition (3 bins x 4 bp = 12 bp) ---
        beta = F.softplus(self.beta_l1) + 0.1
        w = torch.exp(torch.clamp(beta * (s_tf - self.mu.view(1, -1, 1)), -10.0, 8.0))
        steric = F.softplus(self.steric_l1)
        pool = F.avg_pool1d(w.sum(dim=1, keepdim=True), kernel_size=3, stride=1, padding=1) * 3.0
        occ = w / (1.0 + steric * pool)  # (B, M, 50)

        gc_track = e_dna[:, 0, :]
        at_track = e_dna[:, 1, :]
        open_term = 0.0

        # --- L2A: Real PDB 1KX5 Pioneer-Driven Chromatin Opening & Clash-Weighted Gating ---
        if self.use_1kx5:
            pio_load = (occ * self.u_pio.view(1, -1, 1)).sum(dim=1, keepdim=True)
            pio_win = F.avg_pool1d(pio_load, kernel_size=9, stride=1, padding=4).squeeze(1)  # ~36-bp collaborative window
            g_open = torch.sigmoid(
                self.evict_w * pio_win - self.gc_w * gc_track + self.at_w * at_track + self.nuc_bias
            )  # (B, 50)
            # Clash-proportional gating: low-clash pioneers pass freely, high-clash gyre-clashers require g_open!
            g_str = torch.sigmoid(self.clash_gate_strength)
            cl = (g_str * self.c_clash).view(1, -1, 1)
            occ_eff = occ * ((1.0 - cl) + cl * g_open.unsqueeze(1))
            open_term = self.w_open * g_open.mean(dim=-1)
        else:
            occ_eff = occ

        # --- L2B: Sparse Real CAP-SELEX Heterodimers (<= 12-bp direct 3D contact AND-gate!) ---
        cap_term = 0.0
        if self.use_cap:
            # Local 3-bin (12-bp) direct 3D heterodimer contact window
            occ_nbr = F.avg_pool1d(occ_eff, kernel_size=3, stride=1, padding=1) * 3.0  # (B, M, 50)
            # Exact 119 CAP-SELEX pairs via smooth Michaelis-Menten AND-gate + SIGNED cell-state weights v_cap_exact!
            oi = occ_eff[:, self.cap_i, :]   # (B, E, 50)
            oj = occ_nbr[:, self.cap_j, :]   # (B, E, 50)
            pair_and = ((2.0 * oi * oj) / (0.15 + oi + oj)).sum(dim=-1) * self.cap_w_init.view(1, -1)  # (B, E)
            cap_exact_score = torch.matmul(pair_and, self.v_cap_exact)

            # Heterotypic CAP-SELEX family-pair compatibility (per-TF signed activity v_cap_fam, strictly fam_i != fam_j!)
            J_occ = torch.einsum("ij,bjt->bit", self.J_fam, occ_nbr)
            pair_fam_per_tf = (occ_eff * J_occ).sum(dim=-1)  # (B, M)
            cap_fam_score = torch.matmul(pair_fam_per_tf, self.v_cap_fam)
            cap_term = cap_exact_score + cap_fam_score

        # --- L3: Signed Unsaturated Michaelis-Menten Finite-Cofactor Readout ---
        occ_sum = occ_eff.sum(dim=-1)  # (B, M)
        raw_drive = (
            torch.matmul(occ_sum, self.w_tf)
            + cap_term
            + open_term
            + self.w_gc_lin * gc_track.mean(dim=-1)
            + self.w_at_lin * at_track.mean(dim=-1)
        )
        km = F.softplus(self.km_sat) + 0.5
        y_pred = self.l3_scale * (raw_drive / (1.0 + raw_drive.abs() / km)) + self.l3_bias
        return y_pred, occ_eff

    def forward(self, s_tf: torch.Tensor, e_dna: torch.Tensor) -> torch.Tensor:
        return self.forward_features(s_tf, e_dna)[0]


class RawDNAResConvNet(nn.Module):
    """Strong RC-equivariant 4-block Raw-DNA ConvNet (~68k params, fast on GPU)."""

    def __init__(self, ch: int = 64):
        super().__init__()
        self.stem = nn.Conv1d(4, ch, kernel_size=11, padding=5)
        self.bn0 = nn.BatchNorm1d(ch)
        self.b1a = nn.Conv1d(ch, ch, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(ch)
        self.b2a = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(ch)
        self.b3a = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.bn3 = nn.BatchNorm1d(ch)
        self.fc1 = nn.Linear(ch * 2, ch)
        self.fc2 = nn.Linear(ch, 1)

    def _fwd(self, x_oh: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn0(self.stem(x_oh)))
        h = F.max_pool1d(h, 2)
        h = F.silu(self.bn1(self.b1a(h))) + h
        h = F.max_pool1d(h, 2)
        h = F.silu(self.bn2(self.b2a(h))) + h
        h = F.max_pool1d(h, 2)
        h = F.silu(self.bn3(self.b3a(h))) + h
        z = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.fc2(F.silu(self.fc1(z))).squeeze(-1)

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self._fwd(x_oh) + self._fwd(x_oh.flip(dims=[1, 2])))


class Law1BayesDampedHybrid(nn.Module):
    """
    Raw-DNA RC-ResConvNet + Law-1 Bayes-Damped Analytical L1-L2-L3 Scaffold.
      y_hat = f_DNA(x) + sigmoid(g_sc_logit) * f_bio(s_tf, e_dna)
    where g_sc_logit is initialized from empirical training alignment kappa_hat (zero val/test peeking!),
    and f_bio is pre-warmed cleanly on train split so step 0 adds positive signal with ZERO Law-1 collateral damage!
    """

    def __init__(self, bio_module: AnalyticalRealL2Scaffold, kappa_init: float, ch: int = 64):
        super().__init__()
        self.dna_net = RawDNAResConvNet(ch=ch)
        self.bio_net = bio_module
        # Keep dna_net NORMALLY initialized (NEVER zero fc2 — zeroing fc2 starves the DNA trunk of gradients!).
        # Instead, weight the pre-warmed bio scaffold by Law-1 Bayes-damped scalar gate `sigmoid(g_sc_logit)`
        # so both branches receive healthy gradients from step 0 and never suffer high-N lock-in!
        k = float(np.clip(kappa_init, 0.05, 0.95))
        self.g_sc_logit = nn.Parameter(torch.tensor(float(np.log(k / (1.0 - k))), dtype=torch.float32))

    def forward(self, x_oh: torch.Tensor, s_tf: torch.Tensor, e_dna: torch.Tensor) -> torch.Tensor:
        y_dna = self.dna_net(x_oh)
        y_bio = self.bio_net(s_tf, e_dna)
        return y_dna + torch.sigmoid(self.g_sc_logit) * y_bio


def train_pure_bio(
    model: AnalyticalRealL2Scaffold,
    s_tr: np.ndarray,
    e_tr: np.ndarray,
    y_tr: np.ndarray,
    s_va: np.ndarray,
    e_va: np.ndarray,
    y_va: np.ndarray,
    s_te: np.ndarray,
    e_te: np.ndarray,
    y_te: np.ndarray,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 8e-3,
    seed: int = 11,
) -> Tuple[Dict[str, float], float]:
    set_seed(seed)
    t0 = time.time()
    model.to(device)
    with torch.no_grad():
        model.l3_bias.data.fill_(float(y_tr.mean()))

    N = len(y_tr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_va = float("inf")
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            sb = torch.from_numpy(s_tr[idx]).to(device, dtype=torch.float32)
            eb = torch.from_numpy(e_tr[idx]).to(device)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            opt.zero_grad()
            pred = model(sb, eb)
            loss = F.mse_loss(pred, yb)
            if hasattr(model, "v_cap_exact"):
                loss = loss + 1.5e-3 * (model.v_cap_exact.abs().mean() + model.v_cap_fam.abs().mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for i in range(0, len(y_va), 512):
                sb = torch.from_numpy(s_va[i : i + 512]).to(device, dtype=torch.float32)
                eb = torch.from_numpy(e_va[i : i + 512]).to(device)
                yb = torch.from_numpy(y_va[i : i + 512]).to(device)
                va_losses.append(float(F.mse_loss(model(sb, eb), yb, reduction="sum").item()))
        va_mse = sum(va_losses) / len(y_va)
        if va_mse < best_va:
            best_va = va_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Measure training alignment kappa_hat (zero val/test peeking!) & test metrics
    tr_preds = []
    with torch.no_grad():
        for i in range(0, min(N, 4096), 512):
            sb = torch.from_numpy(s_tr[i : i + 512]).to(device, dtype=torch.float32)
            eb = torch.from_numpy(e_tr[i : i + 512]).to(device)
            tr_preds.append(model(sb, eb).cpu().numpy())
    r_tr = max(0.0, pearson_r(y_tr[: len(np.concatenate(tr_preds))], np.concatenate(tr_preds)))
    kappa_hat = r_tr * r_tr

    te_preds = []
    with torch.no_grad():
        for i in range(0, len(y_te), 512):
            sb = torch.from_numpy(s_te[i : i + 512]).to(device, dtype=torch.float32)
            eb = torch.from_numpy(e_te[i : i + 512]).to(device)
            te_preds.append(model(sb, eb).cpu().numpy())
    yp = np.concatenate(te_preds)
    res = {
        "test_r2": r2_score(y_te, yp),
        "pearson_r": pearson_r(y_te, yp),
        "spearman_rho": spearman_r(y_te, yp),
        "test_mse": float(np.mean((y_te - yp) ** 2)),
        "kappa_hat": kappa_hat,
        "params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.time() - t0, 2),
    }
    return res, kappa_hat


def train_dna_or_hybrid(
    model: nn.Module,
    is_hybrid: bool,
    idx_tr: np.ndarray,
    s_tr: np.ndarray,
    e_tr: np.ndarray,
    y_tr: np.ndarray,
    idx_va: np.ndarray,
    s_va: np.ndarray,
    e_va: np.ndarray,
    y_va: np.ndarray,
    idx_te: np.ndarray,
    s_te: np.ndarray,
    e_te: np.ndarray,
    y_te: np.ndarray,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    seed: int = 11,
) -> Dict[str, float]:
    set_seed(seed)
    t0 = time.time()
    model.to(device)
    N = len(y_tr)

    if is_hybrid:
        # Gentle LR on pre-warmed bio scaffold, full LR on raw-DNA residual trunk (prevents high-N lock-in!)
        opt = torch.optim.AdamW(
            [
                {"params": model.dna_net.parameters(), "lr": lr, "weight_decay": 3e-4},
                {"params": model.bio_net.parameters(), "lr": lr * 0.35, "weight_decay": 5e-4},
                {"params": [model.g_sc_logit], "lr": lr * 0.5, "weight_decay": 0.0},
            ]
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_va = float("inf")
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(N)
        for i in range(0, N, batch_size):
            ii = perm[i : i + batch_size]
            xb = idx_to_onehot(torch.from_numpy(idx_tr[ii]).to(device))
            yb = torch.from_numpy(y_tr[ii]).to(device)
            opt.zero_grad()
            if is_hybrid:
                sb = torch.from_numpy(s_tr[ii]).to(device, dtype=torch.float32)
                eb = torch.from_numpy(e_tr[ii]).to(device)
                pred = model(xb, sb, eb)
            else:
                pred = model(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for i in range(0, len(y_va), 512):
                xb = idx_to_onehot(torch.from_numpy(idx_va[i : i + 512]).to(device))
                yb = torch.from_numpy(y_va[i : i + 512]).to(device)
                if is_hybrid:
                    sb = torch.from_numpy(s_va[i : i + 512]).to(device, dtype=torch.float32)
                    eb = torch.from_numpy(e_va[i : i + 512]).to(device)
                    vp = model(xb, sb, eb)
                else:
                    vp = model(xb)
                va_losses.append(float(F.mse_loss(vp, yb, reduction="sum").item()))
        va_mse = sum(va_losses) / len(y_va)
        if va_mse < best_va:
            best_va = va_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    te_preds = []
    with torch.no_grad():
        for i in range(0, len(y_te), 512):
            xb = idx_to_onehot(torch.from_numpy(idx_te[i : i + 512]).to(device))
            if is_hybrid:
                sb = torch.from_numpy(s_te[i : i + 512]).to(device, dtype=torch.float32)
                eb = torch.from_numpy(e_te[i : i + 512]).to(device)
                tp = model(xb, sb, eb)
            else:
                tp = model(xb)
            te_preds.append(tp.cpu().numpy())
    yp = np.concatenate(te_preds)
    res = {
        "test_r2": r2_score(y_te, yp),
        "pearson_r": pearson_r(y_te, yp),
        "spearman_rho": spearman_r(y_te, yp),
        "test_mse": float(np.mean((y_te - yp) ** 2)),
        "params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.time() - t0, 2),
    }
    if is_hybrid:
        res["g_sc_final"] = round(float(torch.sigmoid(model.g_sc_logit).item()), 4)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=str, nargs="+", default=["WTC11", "HepG2", "K562"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, default="real_heterotypic_l2_results.json")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Running Real Heterotypic L2 Benchmark on device={device}", flush=True)

    priors = load_real_160tf_and_l2_priors()
    print(
        f"Priors loaded: M={len(priors['tf_names'])} human TFs, "
        f"1KX5 direct={priors['n_nuc_direct']}/{len(priors['tf_names'])}, "
        f"exact CAP-SELEX edges={len(priors['cap_edges'])}, "
        f"heterotypic J_cap_fam nnz={int((priors['J_cap_fam'] > 0).sum())}",
        flush=True,
    )

    all_out = {"config": vars(args), "device": str(device), "cells": {}}

    for cell in args.cells:
        t_c = time.time()
        splits = load_cell_splits(cell)
        idx_tr_all = encode_uint8_idx(splits["train"][0])
        idx_va_all = encode_uint8_idx(splits["val"][0])
        idx_te_all = encode_uint8_idx(splits["test"][0])
        y_tr_all, y_va_all, y_te_all = splits["train"][1], splits["val"][1], splits["test"][1]

        print(
            f"\n==================== {cell} (train={len(y_tr_all)}, val={len(y_va_all)}, test={len(y_te_all)}) ====================",
            flush=True,
        )
        s_tr_all, e_tr_all = precompute_160tf_tracks(idx_tr_all, priors["pwms"], device, bin_size=4)
        s_va_all, e_va_all = precompute_160tf_tracks(idx_va_all, priors["pwms"], device, bin_size=4)
        s_te_all, e_te_all = precompute_160tf_tracks(idx_te_all, priors["pwms"], device, bin_size=4)
        print(f"  Precomputed 160-TF tracks in {time.time() - t_c:.1f}s (S_tr={s_tr_all.shape})", flush=True)

        # Evaluate BOTH small-N sample-efficiency (N=2,000, 3 seeds) AND full scale (2 seeds for speed)!
        n_regimes = [(2000, args.seeds), (len(y_tr_all), args.seeds[:2])]
        cell_out = {}

        for n_use, seed_list in n_regimes:
            rkey = f"N_{n_use}" if n_use < len(y_tr_all) else f"N_full_{n_use}"
            print(f"\n--- {cell} | {rkey} ---", flush=True)
            by_arm: Dict[str, List[Dict]] = {}
            ep_bio = 24 if n_use <= 4000 else 14
            ep_hyb = 22 if n_use <= 4000 else 14
            bs_use = 256 if n_use <= 4000 else 512

            for seed in seed_list:
                rng = np.random.default_rng(5000 + seed)
                if n_use < len(y_tr_all):
                    sub = rng.choice(len(y_tr_all), size=n_use, replace=False)
                else:
                    sub = np.arange(len(y_tr_all))
                ix_tr, st_tr, ed_tr, yt_tr = idx_tr_all[sub], s_tr_all[sub], e_tr_all[sub], y_tr_all[sub]

                # --- PART 1: Pure Analytical Biophysical Models (~350-500 params) ---
                warm_models: Dict[str, Tuple[AnalyticalRealL2Scaffold, float]] = {}
                for bmode in ["L1_only", "wrong_null", "1kx5_only", "capselex_only", "real_full"]:
                    arm = f"hard_{bmode}"
                    bm = AnalyticalRealL2Scaffold(priors, mode=bmode, null_seed=900 + seed)
                    m, khat = train_pure_bio(
                        bm, st_tr, ed_tr, yt_tr, s_va_all, e_va_all, y_va_all,
                        s_te_all, e_te_all, y_te_all, device=device, epochs=ep_bio, batch_size=bs_use, lr=8e-3, seed=seed
                    )
                    by_arm.setdefault(arm, []).append(m)
                    warm_models[bmode] = (bm, khat)
                    print(
                        f"  [{cell} {rkey} s={seed}] {arm:24s}: R2={m['test_r2']:+.4f} r={m['pearson_r']:+.4f} rho={m['spearman_rho']:+.4f} (k={khat:.2f}, {m['train_s']:.1f}s)",
                        flush=True,
                    )

                # --- PART 2: Raw-DNA + Law-1 Bayes-Damped Hybrids ---
                dna_m = RawDNAResConvNet(ch=64)
                m_dna = train_dna_or_hybrid(
                    dna_m, False, ix_tr, st_tr, ed_tr, yt_tr, idx_va_all, s_va_all, e_va_all, y_va_all,
                    idx_te_all, s_te_all, e_te_all, y_te_all, device=device, epochs=ep_hyb, batch_size=bs_use, lr=2.5e-3, seed=seed
                )
                by_arm.setdefault("dna_only", []).append(m_dna)
                print(
                    f"  [{cell} {rkey} s={seed}] {'dna_only':24s}: R2={m_dna['test_r2']:+.4f} r={m_dna['pearson_r']:+.4f} rho={m_dna['spearman_rho']:+.4f} ({m_dna['train_s']:.1f}s)",
                    flush=True,
                )

                for bmode in ["L1_only", "wrong_null", "1kx5_only", "real_full"]:
                    arm = f"dna_plus_{bmode}"
                    bm_warm, khat = warm_models[bmode]
                    # Clone warmed biophysical module so each hybrid starts cleanly from its own pre-warmed scaffold
                    bm_copy = AnalyticalRealL2Scaffold(priors, mode=bmode, null_seed=900 + seed)
                    bm_copy.load_state_dict({k: v.detach().cpu().clone() for k, v in bm_warm.state_dict().items()})
                    hyb = Law1BayesDampedHybrid(bm_copy, kappa_init=khat, ch=64)
                    m_h = train_dna_or_hybrid(
                        hyb, True, ix_tr, st_tr, ed_tr, yt_tr, idx_va_all, s_va_all, e_va_all, y_va_all,
                        idx_te_all, s_te_all, e_te_all, y_te_all, device=device, epochs=ep_hyb, batch_size=bs_use, lr=2.5e-3, seed=seed
                    )
                    by_arm.setdefault(arm, []).append(m_h)
                    print(
                        f"  [{cell} {rkey} s={seed}] {arm:24s}: R2={m_h['test_r2']:+.4f} r={m_h['pearson_r']:+.4f} rho={m_h['spearman_rho']:+.4f} (g={m_h['g_sc_final']:.2f}, {m_h['train_s']:.1f}s)",
                        flush=True,
                    )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Summary table for (cell, rkey)
            print(f"\nSummary {cell} | {rkey} ({len(seed_list)} seeds):")
            print(f"{'Arm':25s} | {'Test R2 (mean±sd)':18s} | {'Pearson r':9s} | {'Spearman':9s} | {'Params':7s}")
            print("-" * 80)
            summary = {}
            for arm, ml in by_arm.items():
                summary[arm] = {
                    "test_r2_mean": float(np.mean([m["test_r2"] for m in ml])),
                    "test_r2_std": float(np.std([m["test_r2"] for m in ml])),
                    "pearson_r_mean": float(np.mean([m["pearson_r"] for m in ml])),
                    "spearman_rho_mean": float(np.mean([m["spearman_rho"] for m in ml])),
                    "params": ml[0]["params"],
                    "seeds": ml,
                }
                s = summary[arm]
                print(
                    f"{arm:25s} | {s['test_r2_mean']:+7.4f} ± {s['test_r2_std']:6.4f}   | "
                    f"{s['pearson_r_mean']:+9.4f} | {s['spearman_rho_mean']:+9.4f} | {s['params']:7d}"
                )
            cell_out[rkey] = summary

        all_out["cells"][cell] = cell_out
        # Flush incremental JSON after every cell line!
        Path(args.out).write_text(json.dumps(all_out, indent=2))
        del idx_tr_all, idx_va_all, idx_te_all, s_tr_all, e_tr_all, s_va_all, e_va_all, s_te_all, e_te_all
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if torch.cuda.is_available():
        print(f"\nPeak GPU VRAM allocated: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
    print(f"Saved full results to {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
