#!/usr/bin/env python3
"""
Track 2: Real Human WTC11 iPSC lentiMPRA (23k Enhancers, Chromosome-Clean Folds 1-8/9/10)
Testing Approximate Analytical Multi-Layer Scaffolding (L1 -> L2 -> L3) + Progressive Relaxation.

Zero canonical-RC leakage, zero target leakage in prior construction:
  - Approx L1: 121 unique human TFin3D PFMC2 raw unsaturated Delta-Delta-G + differentiable local steric Boltzmann competition.
  - Approx L2:
      (a) Mirny-style collaborative nucleosome-eviction chromatin gate using local TF load vs. GC/polyAT DNA energy.
      (b) Coarse structural DBD-family proximity co-binding graph J_fam (purely from TFin3D family labels, zero label peeking).
  - Approx L3: Finite-cofactor Michaelis-Menten saturating transcriptional readout (separate activator/repressor pools).

Arms compared at both N_train = 2,000 (sample efficiency) and N_train = full (~18.5k) across 3 seeds:
  1. pure_e2e_cnn          : Matched RC-equivariant ConvNet directly on raw 200-bp 1-hot DNA
  2. L1_only_plus_e2e_L23  : Analytical L1 (121-TF steric) + unconstrained neural L2 & L3
  3. hard_approx_L123_cal  : Fixed approximate L1+L2+L3 equations (scalar/linear calibration only, no relaxation)
  4. wrong_graph_null_L123 : Identical to scaffold_L123_relax, except L2 family graph & chromatin tracks are randomly permuted!
  5. scaffold_L123_relax   : Approximate analytical L1+L2+L3 scaffold + Phase 1->2 relaxation + zero-init deformable residuals
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ATLAS_PATH = Path("/home/agy/.gemini/antigravity-cli/scratch/biophys/TFin3D/pfmc2/atlas_v03/atlas_v03_compact.json")
WTC11_PATH = Path("/tmp/human_mpra_data/WTC11_averaged.tsv")
ACGT_SET = set("ACGT")
RC_TABLE = str.maketrans("ACGT", "TGCA")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def load_wtc11_splits() -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Canonical-RC deduplicated WTC11 200-bp cores with official chromosome-clean folds 1-8 / 9 / 10."""
    by_canon: Dict[str, Tuple[str, List[float], int]] = {}
    with WTC11_PATH.open() as f:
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

    splits: Dict[str, Tuple[List[str], List[float]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }
    for core, vals, fold in by_canon.values():
        y = float(np.mean(vals))
        if fold == 10:
            key = "test"
        elif fold == 9:
            key = "val"
        else:
            key = "train"
        splits[key][0].append(core)
        splits[key][1].append(y)

    # Assert zero canonical overlap across splits
    c_tr = {canon_str(s) for s in splits["train"][0]}
    c_va = {canon_str(s) for s in splits["val"][0]}
    c_te = {canon_str(s) for s in splits["test"][0]}
    assert len(c_tr & c_va) == 0 and len(c_tr & c_te) == 0 and len(c_va & c_te) == 0
    return {k: (v[0], np.asarray(v[1], dtype=np.float32)) for k, v in splits.items()}


def load_121_human_tfs() -> Tuple[List[np.ndarray], List[str], np.ndarray, np.ndarray]:
    """Load unique human TFs from TFin3D atlas_v03_compact.json + coarse DBD-family adjacency + per-TF S_max."""
    data = json.load(ATLAS_PATH.open())
    entries = sorted(data["entries"], key=lambda e: (int(e.get("tier", 9)), e["tf"]))
    pwms: List[np.ndarray] = []
    fams: List[str] = []
    s_max_list: List[float] = []
    seen_tf = set()
    for e in entries:
        tf = e["tf"]
        if tf in seen_tf:
            continue
        pfm = np.asarray(e["pfm"], dtype=np.float64)
        if pfm.shape[0] != 4 or pfm.shape[1] < 4:
            continue
        probs = (pfm + 0.5) / (pfm.sum(axis=0, keepdims=True) + 2.0)
        pwm = np.log(np.clip(probs, 1e-4, 1.0) / 0.25)
        pwm = pwm - pwm.mean(axis=0, keepdims=True)
        s_max = float(np.sum(np.max(pwm, axis=0)))
        pwms.append(pwm.astype(np.float32))
        fams.append(e.get("family", "unknown"))
        s_max_list.append(s_max)
        seen_tf.add(tf)

    M = len(pwms)
    # Build coarse, purely biophysical DBD-family interaction matrix J_fam (zero target leakage!)
    J_fam = np.zeros((M, M), dtype=np.float32)
    for i in range(M):
        for j in range(M):
            if i != j and fams[i] == fams[j] and fams[i] != "unknown":
                J_fam[i, j] = 1.0
    # Normalize rows gently so spectral norm is bounded
    row_sum = np.maximum(J_fam.sum(axis=1, keepdims=True), 1.0)
    J_fam = J_fam / np.sqrt(row_sum * row_sum.T)
    return pwms, fams, J_fam, np.asarray(s_max_list, dtype=np.float32)


def encode_onehot(seqs: List[str]) -> np.ndarray:
    N = len(seqs)
    L = len(seqs[0])
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(N, L)
    lut = np.full(256, 0, dtype=np.int8)
    lut[65], lut[67], lut[71], lut[84] = 0, 1, 2, 3
    idx = lut[raw]
    oh = np.zeros((N, 4, L), dtype=np.float32)
    for b in range(4):
        oh[:, b, :] = (idx == b).astype(np.float32)
    return oh


@torch.no_grad()
def precompute_l1_tracks(
    x_oh_np: np.ndarray, pwms: List[np.ndarray], bin_size: int = 8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute:
      - S_tf : (N, M, L // bin_size) raw unsaturated DS max-PWM log-odds binned by max over `bin_size` bp
      - E_dna: (N, 2, L // bin_size) local GC fraction + poly-A/T stretch proxy (nucleosome stiffness prior)
    Purely deterministic function of DNA sequence (zero label info).
    """
    N, _, L = x_oh_np.shape
    M = len(pwms)
    B_out = L // bin_size
    S_tf = np.empty((N, M, B_out), dtype=np.float32)
    E_dna = np.empty((N, 2, B_out), dtype=np.float32)

    # Group PWMs by width for fast batched Conv1d
    by_w: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for m, p in enumerate(pwms):
        by_w.setdefault(p.shape[1], []).append((m, p))

    groups = []
    for W, items in by_w.items():
        idxs = [it[0] for it in items]
        wf = torch.from_numpy(np.stack([it[1] for it in items], axis=0))
        wr = wf.flip(dims=[1, 2])
        groups.append((W, idxs, wf, wr))

    chunk = 2048
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        xb = torch.from_numpy(x_oh_np[s:e])  # (B, 4, L)
        for W, idxs, wf, wr in groups:
            pl = (W - 1) // 2
            pr = W - 1 - pl
            xp = F.pad(xb, (pl, pr))
            sc = torch.maximum(F.conv1d(xp, wf), F.conv1d(xp, wr))  # (B, G, L)
            sc_bin = F.max_pool1d(sc, kernel_size=bin_size, stride=bin_size)  # (B, G, B_out)
            S_tf[s:e, idxs, :] = sc_bin.numpy()

        # Local GC and poly-A/T stiffness proxy
        gc = xb[:, 1, :] + xb[:, 2, :]  # (B, L)
        at_a = F.avg_pool1d(xb[:, 0:1, :], kernel_size=5, stride=1, padding=2).squeeze(1)
        at_t = F.avg_pool1d(xb[:, 3:4, :], kernel_size=5, stride=1, padding=2).squeeze(1)
        poly_at = torch.maximum(at_a, at_t) ** 2  # peaks on AAAAA/TTTTT tracts
        E_dna[s:e, 0, :] = F.avg_pool1d(gc.unsqueeze(1), kernel_size=bin_size, stride=bin_size).squeeze(1).numpy()
        E_dna[s:e, 1, :] = F.avg_pool1d(poly_at.unsqueeze(1), kernel_size=bin_size, stride=bin_size).squeeze(1).numpy()

    return S_tf, E_dna


class PureE2ECNN(nn.Module):
    """RC-equivariant 3-block ConvNet directly on raw 200-bp DNA."""

    def __init__(self, ch: int = 48):
        super().__init__()
        self.c1 = nn.Conv1d(4, ch, kernel_size=11, padding=5)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=7, padding=3)
        self.b2 = nn.BatchNorm1d(ch)
        self.c3 = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.b3 = nn.BatchNorm1d(ch)
        self.fc1 = nn.Linear(ch * 2, ch)
        self.fc2 = nn.Linear(ch, 1)

    def _fwd(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.b1(self.c1(x)))
        h = F.max_pool1d(h, 2)
        h = F.silu(self.b2(self.c2(h))) + h
        h = F.max_pool1d(h, 2)
        h = F.silu(self.b3(self.c3(h))) + h
        z = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.fc2(F.silu(self.fc1(z))).squeeze(-1)

    def forward(self, x_oh: torch.Tensor, s_tf: torch.Tensor, e_dna: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self._fwd(x_oh) + self._fwd(x_oh.flip(dims=[1, 2])))


class WTC11MultiLayerScaffoldNet(nn.Module):
    """
    Unified WTC11 architecture testing Approximate Analytical L1 -> L2 -> L3 Scaffolding:
      - 'L1_only_e2e_L23'  : Analytical L1 (121-TF Boltzmann steric) + unconstrained neural L2 & L3
      - 'hard_approx_L123' : Fixed approx L1 + Mirny nucleosome gate + J_fam + MM saturation (no relaxation/bypass)
      - 'wrong_graph_null' : Identical to 'scaffold_relax', except L2 family graph & chromatin tracks are randomly permuted!
      - 'scaffold_relax'   : Approx analytical L1+L2+L3 + Phase 1->2 relaxation + zero-init deformable L2/L3 residuals
    """

    def __init__(
        self,
        M: int,
        J_fam: np.ndarray,
        s_max: np.ndarray,
        mode: str = "scaffold_relax",
        hidden: int = 48,
        rank: int = 12,
        null_seed: int = 999,
    ):
        super().__init__()
        self.M = M
        self.mode = mode

        # --- Layer 1: Differentiable 121-TF Raw-DDG Boltzmann + Local Steric Competition ---
        # Biophysical per-TF threshold mu_m = 0.72 * S_max_m (prevents wide motifs like CTCF from causing steric fog!)
        self.register_buffer("s_max_buf", torch.from_numpy(s_max))
        self.mu = nn.Parameter(torch.from_numpy((0.72 * s_max).astype(np.float32)))
        self.beta_l1 = nn.Parameter(torch.tensor(0.6))
        self.steric_l1 = nn.Parameter(torch.tensor(0.3))

        # --- Layer 2: Approximate Analytical Chromatin Gate + Family Co-Binding Graph ---
        J_init = J_fam.copy()
        if mode == "wrong_graph_null":
            rng = np.random.default_rng(null_seed)
            perm = rng.permutation(M)
            J_init = J_init[np.ix_(perm, perm)]
            self.register_buffer("null_tf_perm", torch.from_numpy(perm))
        else:
            self.register_buffer("null_tf_perm", torch.arange(M))
        self.register_buffer("J_fam", torch.from_numpy(J_init))

        # Mirny collaborative nucleosome eviction parameters
        self.evict_w = nn.Parameter(torch.tensor(0.6))
        self.gc_w = nn.Parameter(torch.tensor(1.2))
        self.at_w = nn.Parameter(torch.tensor(0.8))
        self.nuc_bias = nn.Parameter(torch.tensor(0.2))

        # Layer 2 & 3 analytical readout parameters (properly scaled so MM starts in unsaturated linear regime!)
        self.w_tf = nn.Parameter(torch.zeros(M))
        self.w_pair = nn.Parameter(torch.tensor(0.1))
        self.w_open = nn.Parameter(torch.tensor(0.2))
        self.w_gc_lin = nn.Parameter(torch.tensor(0.0))
        self.km_sat = nn.Parameter(torch.tensor(2.0))
        self.l3_scale = nn.Parameter(torch.tensor(1.5))
        self.l3_bias = nn.Parameter(torch.tensor(-0.3))

        if mode in ("scaffold_relax", "wrong_graph_null"):
            # Deformable low-rank delta_J (zero-initialized -> step 0 == exact approx J_fam!)
            self.dJ_u = nn.Parameter(torch.randn(M, rank) * 0.02)
            self.dJ_v = nn.Parameter(torch.zeros(M, rank))
            # Deformable per-TF chromatin-eviction pioneer weights (zero-init delta over uniform Mirny!)
            self.delta_pioneer = nn.Parameter(torch.zeros(M))
            # Bypassable L2+L3 neural residual branch (strictly zero-init output!)
            self.res_c1 = nn.Conv1d(M + 2, hidden, kernel_size=5, padding=2)
            self.res_bn1 = nn.BatchNorm1d(hidden)
            self.res_c2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.res_bn2 = nn.BatchNorm1d(hidden)
            self.res_fc1 = nn.Linear(hidden * 2 + M + 2, hidden)
            self.res_fc2 = nn.Linear(hidden, 1)
            nn.init.zeros_(self.res_fc2.weight)
            nn.init.zeros_(self.res_fc2.bias)

        elif mode == "L1_only_e2e_L23":
            # Matched unconstrained neural L2 & L3 on top of analytical L1 + DNA tracks
            self.e2e_c1 = nn.Conv1d(M + 2, hidden, kernel_size=5, padding=2)
            self.e2e_bn1 = nn.BatchNorm1d(hidden)
            self.e2e_c2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.e2e_bn2 = nn.BatchNorm1d(hidden)
            self.e2e_fc1 = nn.Linear(hidden * 2 + M + 2, hidden)
            self.e2e_fc2 = nn.Linear(hidden, 1)

    def set_phase(self, relax: bool) -> None:
        if self.mode in ("hard_approx_L123", "L1_only_e2e_L23"):
            for p in self.parameters():
                p.requires_grad = True
            return
        if self.mode in ("scaffold_relax", "wrong_graph_null"):
            # Phase 1: anchor L1+L2+L3 approximate physics before relaxing residual + delta_J
            for p in self.parameters():
                p.requires_grad = True
            if not relax:
                for p in (self.res_fc2.weight, self.res_fc2.bias, self.dJ_v):
                    p.requires_grad = False

    def _compute_l1(self, s_tf: torch.Tensor) -> torch.Tensor:
        beta = F.softplus(self.beta_l1) + 0.1
        w = torch.exp(torch.clamp(beta * (s_tf - self.mu.view(1, -1, 1)), -10.0, 8.0))
        steric = F.softplus(self.steric_l1)
        # Local 3-bin (24-bp) steric competition pool
        pool = F.avg_pool1d(w.sum(dim=1, keepdim=True), kernel_size=3, stride=1, padding=1) * 3.0
        return w / (1.0 + steric * pool)  # (B, M, 25)

    def _approx_l2_l3(self, occ: torch.Tensor, e_dna: torch.Tensor) -> torch.Tensor:
        # In wrong_graph_null, flip GC/AT sign & permute TF interaction topology to test genuine structure
        if self.mode == "wrong_graph_null":
            gc_track = e_dna[:, 1, :].flip(dims=[-1])  # scrambled spatial chromatin track
            at_track = e_dna[:, 0, :].flip(dims=[-1])
        else:
            gc_track = e_dna[:, 0, :]
            at_track = e_dna[:, 1, :]

        # --- Layer 2A: Mirny Collaborative Nucleosome Eviction Gate ---
        if self.mode in ("scaffold_relax", "wrong_graph_null"):
            pio_w = (1.0 + self.delta_pioneer).view(1, -1, 1)
            tf_load = (occ * pio_w).sum(dim=1, keepdim=True)
        else:
            tf_load = occ.sum(dim=1, keepdim=True)
        tf_win = F.avg_pool1d(tf_load, kernel_size=5, stride=1, padding=2).squeeze(1)  # ~40-bp collaborative window
        g_open = torch.sigmoid(
            self.evict_w * tf_win - self.gc_w * gc_track + self.at_w * at_track + self.nuc_bias
        )  # (B, 25)
        occ_gated = occ * g_open.unsqueeze(1)  # (B, M, 25)

        # --- Layer 2B: Coarse DBD-Family Local Proximity Co-Binding Graph ---
        occ_nbr = F.avg_pool1d(occ_gated, kernel_size=5, stride=1, padding=2) * 5.0  # <= 40-bp proximity
        J = self.J_fam
        if self.mode in ("scaffold_relax", "wrong_graph_null"):
            dJ = torch.matmul(self.dJ_u, self.dJ_v.t())
            dJ = 0.5 * (dJ + dJ.t())
            J = J + dJ
        # Fast O(B * M * B_out) quadratic form: sum_{i,j,b} occ_gated[b,i,t] * J[i,j] * occ_nbr[b,j,t]
        J_occ = torch.einsum("ij,bjt->bit", J, occ_nbr)
        pair_score = (occ_gated * J_occ).sum(dim=(1, 2)) / occ.shape[-1]

        # --- Layer 3: Finite-Cofactor Signed Michaelis-Menten Saturation Readout ---
        # occ_sum: (B, M) summed across 25 bins
        occ_sum = occ_gated.sum(dim=-1)  # (B, M)
        raw_drive = torch.matmul(occ_sum, self.w_tf) + self.w_pair * pair_score + self.w_open * g_open.mean(dim=-1) + self.w_gc_lin * gc_track.mean(dim=-1)
        km = F.softplus(self.km_sat) + 0.5
        # Smooth signed Michaelis-Menten saturation: x / (1 + |x|/K), linear near 0 -> never dead-gradient!
        y_mm = self.l3_scale * (raw_drive / (1.0 + raw_drive.abs() / km)) + self.l3_bias
        return y_mm

    def _neural_head(
        self,
        occ: torch.Tensor,
        e_dna: torch.Tensor,
        c1: nn.Conv1d,
        bn1: nn.BatchNorm1d,
        c2: nn.Conv1d,
        bn2: nn.BatchNorm1d,
        fc1: nn.Linear,
        fc2: nn.Linear,
    ) -> torch.Tensor:
        inp = torch.cat([occ, e_dna], dim=1)
        h = F.silu(bn1(c1(inp)))
        h = F.silu(bn2(c2(h))) + h
        z = torch.cat([h.mean(dim=-1), h.max(dim=-1).values, occ.mean(dim=-1), e_dna.mean(dim=-1)], dim=-1)
        return fc2(F.silu(fc1(z))).squeeze(-1)

    def forward(self, x_oh: torch.Tensor, s_tf: torch.Tensor, e_dna: torch.Tensor) -> torch.Tensor:
        occ = self._compute_l1(s_tf)
        if self.mode == "hard_approx_L123":
            return self._approx_l2_l3(occ, e_dna)
        if self.mode == "L1_only_e2e_L23":
            return self._neural_head(
                occ, e_dna, self.e2e_c1, self.e2e_bn1, self.e2e_c2, self.e2e_bn2, self.e2e_fc1, self.e2e_fc2
            )
        y_sc = self._approx_l2_l3(occ, e_dna)
        y_res = self._neural_head(
            occ, e_dna, self.res_c1, self.res_bn1, self.res_c2, self.res_bn2, self.res_fc1, self.res_fc2
        )
        return y_sc + y_res


def train_and_eval_wtc11(
    model: nn.Module,
    tr_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    va_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    te_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray],
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 0,
) -> Dict[str, float]:
    set_seed(seed)
    t0 = time.time()
    x_tr, s_tr, e_tr, y_tr = tr_data
    x_va, s_va, e_va, y_va = va_data
    x_te, s_te, e_te, y_te = te_data
    N = len(y_tr)
    phase1_ep = max(4, int(epochs * 0.25))

    if isinstance(model, WTC11MultiLayerScaffoldNet):
        model.set_phase(relax=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_va = float("inf")
    best_state = None
    for ep in range(epochs):
        if isinstance(model, WTC11MultiLayerScaffoldNet) and ep == phase1_ep:
            model.set_phase(relax=True)
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred = model(x_tr[idx], s_tr[idx], e_tr[idx])
            loss = F.mse_loss(pred, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(x_va, s_va, e_va)
            va_loss = float(F.mse_loss(vp, y_va).item())
        if va_loss < best_va:
            best_va = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yp = model(x_te, s_te, e_te).numpy()

    return {
        "test_r2": r2_score(y_te, yp),
        "pearson_r": pearson_r(y_te, yp),
        "spearman_rho": spearman_r(y_te, yp),
        "test_mse": float(np.mean((y_te - yp) ** 2)),
        "params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-list", type=int, nargs="+", default=[2000, 18500])
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--out", type=str, default="track2_wtc11_results.json")
    args = ap.parse_args()

    torch.set_num_threads(2)
    t0 = time.time()
    splits = load_wtc11_splits()
    pwms, fams, J_fam, s_max = load_121_human_tfs()
    M = len(pwms)
    print(
        f"Loaded WTC11 canonical splits: train={len(splits['train'][1])}, "
        f"val={len(splits['val'][1])}, test={len(splits['test'][1])}; {M} unique human TFin3D TFs"
    )

    x_tr_all = encode_onehot(splits["train"][0])
    x_va_all = encode_onehot(splits["val"][0])
    x_te_all = encode_onehot(splits["test"][0])
    y_tr_all = splits["train"][1]
    y_va_all = splits["val"][1]
    y_te_all = splits["test"][1]

    print("Precomputing 121-TF raw DDG & DNA nucleosome tracks on CPU...")
    s_tr_all, e_tr_all = precompute_l1_tracks(x_tr_all, pwms, bin_size=8)
    s_va_all, e_va_all = precompute_l1_tracks(x_va_all, pwms, bin_size=8)
    s_te_all, e_te_all = precompute_l1_tracks(x_te_all, pwms, bin_size=8)
    print(f"Precompute done in {time.time() - t0:.1f}s (S_tf={s_tr_all.shape})")

    va_t = (torch.from_numpy(x_va_all), torch.from_numpy(s_va_all), torch.from_numpy(e_va_all), torch.from_numpy(y_va_all))
    te_t = (torch.from_numpy(x_te_all), torch.from_numpy(s_te_all), torch.from_numpy(e_te_all), y_te_all)

    all_out = {"n_tfs": M, "config": vars(args), "regimes": {}}

    for n_req in args.n_list:
        n_use = min(n_req, len(y_tr_all))
        key = f"N_{n_use}"
        print(f"\n==================== REAL HUMAN WTC11 lentiMPRA ({key}) ====================")
        res_by_arm: Dict[str, List[Dict[str, float]]] = {}

        for seed in args.seeds:
            rng = np.random.default_rng(1000 + seed)
            if n_use < len(y_tr_all):
                idx = rng.choice(len(y_tr_all), size=n_use, replace=False)
            else:
                idx = np.arange(len(y_tr_all))
            tr_t = (
                torch.from_numpy(x_tr_all[idx]),
                torch.from_numpy(s_tr_all[idx]),
                torch.from_numpy(e_tr_all[idx]),
                torch.from_numpy(y_tr_all[idx]),
            )

            arms = [
                ("pure_e2e_cnn", lambda: PureE2ECNN(ch=32)),
                ("hard_approx_L123_cal", lambda: WTC11MultiLayerScaffoldNet(M, J_fam, s_max, "hard_approx_L123")),
                ("L1_only_plus_e2e_L23", lambda: WTC11MultiLayerScaffoldNet(M, J_fam, s_max, "L1_only_e2e_L23")),
                ("wrong_graph_null_L123", lambda: WTC11MultiLayerScaffoldNet(M, J_fam, s_max, "wrong_graph_null", null_seed=500 + seed)),
                ("scaffold_L123_relax", lambda: WTC11MultiLayerScaffoldNet(M, J_fam, s_max, "scaffold_relax")),
            ]

            for arm_name, ctor in arms:
                set_seed(seed)
                model = ctor()
                ep_use = args.epochs if n_use <= 4000 else max(20, args.epochs - 8)
                bs_use = 128 if n_use <= 4000 else 256
                m = train_and_eval_wtc11(
                    model, tr_t, va_t, te_t, epochs=ep_use, batch_size=bs_use, lr=3e-3, seed=seed
                )
                res_by_arm.setdefault(arm_name, []).append(m)
                print(
                    f"  [{key} s={seed}] {arm_name:24s}: R2={m['test_r2']:+.4f} r={m['pearson_r']:+.4f} rho={m['spearman_rho']:+.4f} ({m['train_s']:.1f}s)",
                    flush=True,
                )

        summary = {}
        print(f"{'Arm':25s} | {'Test R2 (mean±sd)':18s} | {'Pearson r':9s} | {'Spearman':9s} | {'MSE':8s} | {'Params':6s}")
        print("-" * 92)
        for arm_name, mlist in res_by_arm.items():
            r2s = [m["test_r2"] for m in mlist]
            rs = [m["pearson_r"] for m in mlist]
            rhos = [m["spearman_rho"] for m in mlist]
            mses = [m["test_mse"] for m in mlist]
            summary[arm_name] = {
                "test_r2_mean": float(np.mean(r2s)),
                "test_r2_std": float(np.std(r2s)),
                "pearson_r_mean": float(np.mean(rs)),
                "spearman_rho_mean": float(np.mean(rhos)),
                "test_mse_mean": float(np.mean(mses)),
                "params": mlist[0]["params"],
                "seeds": mlist,
            }
            print(
                f"{arm_name:25s} | {np.mean(r2s):+7.4f} ± {np.std(r2s):6.4f}   | "
                f"{np.mean(rs):+9.4f} | {np.mean(rhos):+9.4f} | {np.mean(mses):8.4f} | {mlist[0]['params']:6d}"
            )
        all_out["regimes"][key] = summary

    out_path = Path(args.out)
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved Track 2 WTC11 results to {out_path.resolve()}")


if __name__ == "__main__":
    main()
