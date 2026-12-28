#!/usr/bin/env python3
"""
Discriminating Experiment 1 (Protein DMS — Cold GB1, SPG1_STRSG_Olson_2014 + 2QMT.pdb):
Comparing Ways of Incorporating Existing Knowledge (E = 2QMT 3D Crystal Structure) into Data (D):

  1. 1_pure_D_boltz             : Pure-D two-state Boltzmann (main + uniform-L2 pairwise)
  2. 2_pure_D_cnn               : Pure-D Delta-CNN black box (zero PDB knowledge)
  3a. 3a_inject_E_into_X_cnn    : Direct feature injection into input data tensor [X, phi_E(X)] (NOT alternating)
  3b. 3b_inject_E_into_X_PERM   : Shuffled-PDB null control for 3a
  4a. 4a_pool_DE_into_D_cnn     : Direct synthetic data pooling D_train U D_E in ONE dataset (NOT alternating)
  4b. 4b_pool_DE_into_D_PERM    : Shuffled-PDB null control for 4a
  4c. 4c_seq_pretrain_DE_cnn    : Sequential pretrain on D_E -> fine-tune on D_train (catastrophic-forgetting control)
  5a. 5a_cofed_invariance_cnn   : Co-fed ("medicine with the food") distant-pair zero-epistasis invariance on latent energy
  5b. 5b_cofed_invariance_PERM  : Shuffled-PDB null control for 5a
  6a. 6a_eb_prior_boltz         : Continuous Empirical-Bayes prior precision Lambda_phi(E) + joint refit (Boltzmann)
  6b. 6b_eb_prior_boltz_PERM    : Shuffled-PDB null control for 6a

Zero leakage: strict mutational-order split (85% singles + 4400 doubles train; 15% singles + 1200 doubles val;
2400 completely unseen doubles test), 3 independent seeds, all tuning strictly on val.
Reports overall unseen-double R^2 / r / NLL AND breakdown on 3D-contact (d <= 8A) vs distant (d > 8A) test doubles.
"""
from __future__ import annotations

import argparse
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

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}
AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

DEFAULT_DMS = Path(
    "/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/"
    "scratch/dms_data/DMS_ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv"
)
DEFAULT_PDB = Path(
    "/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/"
    "scratch/dms_data/2QMT.pdb"
)
OUT_JSON = Path(__file__).resolve().parent / "results" / "gb1_e_to_d_results.json"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_2qmt_pdb(pdb_path: Path) -> Tuple[str, np.ndarray, np.ndarray]:
    """Parse 2QMT.pdb -> (56-aa WT seq, heavy-atom min distance [56,56], 8A burial count [56])."""
    coords: Dict[int, List[np.ndarray]] = {}
    seq_map: Dict[int, str] = {}
    for ln in pdb_path.read_text().splitlines():
        if not ln.startswith("ATOM"):
            continue
        atom_name = ln[12:16].strip()
        if atom_name.startswith("H"):
            continue
        resseq = int(ln[22:26])
        resname = ln[17:20].strip()
        if resname not in AA3_TO_1:
            continue
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
        idx = resseq - 1  # 0..55
        coords.setdefault(idx, []).append(xyz)
        if atom_name == "CA":
            seq_map[idx] = AA3_TO_1[resname]

    L = 56
    wt_seq = "".join(seq_map[i] for i in range(L))
    D = np.zeros((L, L), dtype=np.float32)
    arrs = [np.stack(coords[i], axis=0) for i in range(L)]
    for i in range(L):
        for j in range(i + 1, L):
            diff = arrs[i][:, None, :] - arrs[j][None, :, :]
            d_min = float(np.sqrt(np.sum(diff * diff, axis=-1)).min())
            D[i, j] = D[j, i] = d_min
    burial = ((D > 0) & (D <= 8.0)).sum(axis=1).astype(np.float32)
    burial = (burial - burial.mean()) / (burial.std() + 1e-6)
    return wt_seq, D, burial


def load_gb1_data(dms_path: Path, wt_seq: str) -> Tuple[List[List[Tuple[int, int]]], np.ndarray, np.ndarray]:
    """Load Olson 2014 GB1 singles and doubles mapped to 0..55."""
    df = pd.read_csv(dms_path, usecols=["mutant", "DMS_score"])
    muts_list: List[List[Tuple[int, int]]] = []
    scores: List[float] = []
    orders: List[int] = []
    for m_str, sc in zip(df["mutant"].values, df["DMS_score"].values):
        toks = m_str.split(":")
        parsed = []
        ok = True
        for t in toks:
            wt_aa, pos, mut_aa = t[0], int(t[1:-1]) - 227, t[-1]
            if not (0 <= pos < 56) or mut_aa not in AA_TO_IDX or wt_seq[pos] != wt_aa:
                ok = False
                break
            parsed.append((pos, AA_TO_IDX[mut_aa]))
        if ok:
            muts_list.append(parsed)
            scores.append(float(sc))
            orders.append(len(parsed))
    return muts_list, np.array(scores, dtype=np.float32), np.array(orders, dtype=np.int32)


def encode_muts_delta(muts_list: List[List[Tuple[int, int]]], L: int = 56) -> np.ndarray:
    """Encode mutation list as sparse delta tensor (N, 20, L) with 1 at (mut_aa, pos)."""
    N = len(muts_list)
    X = np.zeros((N, 20, L), dtype=np.float32)
    for n, m in enumerate(muts_list):
        for p, a in m:
            X[n, a, p] = 1.0
    return X


def encode_muts_with_E(
    muts_list: List[List[Tuple[int, int]]], D_pdb: np.ndarray, burial: np.ndarray, L: int = 56
) -> np.ndarray:
    """User Idea A: Inject E features directly into input data tensor X -> (N, 24, L).
    Channels 0..19: mutation delta one-hot.
    Channel 20: site burial_i * is_mutated(i).
    Channel 21: mean 3D proximity exp(-d_ij/5) to co-mutated partner(s) at mutated sites.
    Channel 22: direct contact indicator (d_ij <= 8A) at mutated sites.
    Channel 23: inverse distance 1/(1 + d_ij/4) to co-mutated partner(s) at mutated sites.
    """
    N = len(muts_list)
    X = np.zeros((N, 24, L), dtype=np.float32)
    for n, m in enumerate(muts_list):
        for p, a in m:
            X[n, a, p] = 1.0
            X[n, 20, p] = burial[p]
        if len(m) >= 2:
            for idx_a, (p1, _) in enumerate(m):
                d_vals = [D_pdb[p1, p2] for idx_b, (p2, _) in enumerate(m) if idx_b != idx_a]
                d_min = min(d_vals)
                X[n, 21, p1] = math.exp(-d_min / 5.0)
                X[n, 22, p1] = 1.0 if d_min <= 8.0 else 0.0
                X[n, 23, p1] = 1.0 / (1.0 + d_min / 4.0)
    return X


def build_split(
    muts_all: List[List[Tuple[int, int]]],
    y_all: np.ndarray,
    orders_all: np.ndarray,
    seed: int,
    n_tr_doubles: int = 4400,
    n_va_doubles: int = 1200,
    n_te_doubles: int = 2400,
) -> Dict:
    rng = np.random.default_rng(1000 + seed)
    idx_s = np.where(orders_all == 1)[0]
    idx_d = np.where(orders_all == 2)[0]
    rng.shuffle(idx_s)
    rng.shuffle(idx_d)

    n_s_tr = int(0.85 * len(idx_s))
    tr_idx = np.concatenate([idx_s[:n_s_tr], idx_d[:n_tr_doubles]])
    va_idx = np.concatenate([idx_s[n_s_tr:], idx_d[n_tr_doubles : n_tr_doubles + n_va_doubles]])
    te_idx = idx_d[n_tr_doubles + n_va_doubles : n_tr_doubles + n_va_doubles + n_te_doubles]

    rng.shuffle(tr_idx)
    return {
        "tr_muts": [muts_all[i] for i in tr_idx],
        "tr_y": y_all[tr_idx],
        "va_muts": [muts_all[i] for i in va_idx],
        "va_y": y_all[va_idx],
        "te_muts": [muts_all[i] for i in te_idx],
        "te_y": y_all[te_idx],
    }


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    mse = float(np.mean((y_t - y_p) ** 2))
    var = max(float(np.var(y_t)), 1e-12)
    r2 = 1.0 - mse / var
    r = float(np.corrcoef(y_t, y_p)[0, 1]) if y_p.std() > 1e-12 else 0.0
    nll = 0.5 * math.log(2.0 * math.pi * math.e * max(mse, 1e-8))
    return {"r2": round(r2, 5), "r": round(r, 5), "mse": round(mse, 5), "nll": round(nll, 5)}


def eval_gb1_full(te_muts: List[List[Tuple[int, int]]], te_y: np.ndarray, te_pred: np.ndarray, D_pdb: np.ndarray) -> Dict:
    dists = np.array([D_pdb[m[0][0], m[1][0]] for m in te_muts], dtype=np.float32)
    c_mask = dists <= 8.0
    d_mask = dists > 8.0
    return {
        "all": eval_metrics(te_y, te_pred),
        "contact_le8A": eval_metrics(te_y[c_mask], te_pred[c_mask]),
        "distant_gt8A": eval_metrics(te_y[d_mask], te_pred[d_mask]),
        "n_contact": int(c_mask.sum()),
        "n_distant": int(d_mask.sum()),
    }


class DeltaCNN(nn.Module):
    """Strong black-box mutation-delta ResNet (captures arbitrary long-range 3D interactions, ~350k params)."""

    def __init__(self, in_ch: int = 20, L: int = 56, hid: int = 192):
        super().__init__()
        self.in_proj = nn.Linear(in_ch * L, hid)
        self.b1 = nn.Sequential(nn.LayerNorm(hid), nn.GELU(), nn.Linear(hid, hid), nn.Dropout(0.1), nn.GELU(), nn.Linear(hid, hid))
        self.b2 = nn.Sequential(nn.LayerNorm(hid), nn.GELU(), nn.Linear(hid, hid), nn.Dropout(0.1), nn.GELU(), nn.Linear(hid, hid))
        self.head = nn.Sequential(nn.LayerNorm(hid), nn.GELU(), nn.Linear(hid, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x.reshape(x.shape[0], -1))
        h = h + self.b1(h)
        h = h + self.b2(h)
        return self.head(h).squeeze(-1)


class JointBoltzmannModel(nn.Module):
    """Joint two-state Boltzmann folding model with low-rank per-pair couplings J_ij = U_ij @ V_ij^T.
    Supports uniform L2 (pure D) OR continuous Empirical-Bayes 3D-distance prior precision Lambda_phi(E)!
    """

    def __init__(self, L: int = 56, C: int = 20, rank: int = 2):
        super().__init__()
        self.L = L
        self.C = C
        self.rank = rank
        self.h1 = nn.Parameter(torch.zeros(C, L))
        self.eta0 = nn.Parameter(torch.tensor(2.0))
        self.y_lo = nn.Parameter(torch.tensor(-5.5))
        self.y_span = nn.Parameter(torch.tensor(6.0))
        # Factorized pairwise interaction per unordered pair (i < j): U[p, C, r], V[p, C, r]
        ii, jj = np.triu_indices(L, k=1)
        self.register_buffer("pair_i", torch.from_numpy(ii).long())
        self.register_buffer("pair_j", torch.from_numpy(jj).long())
        self.n_pairs = len(ii)
        self.U = nn.Parameter(torch.randn(self.n_pairs, C, rank) * 0.02)
        self.V = nn.Parameter(torch.randn(self.n_pairs, C, rank) * 0.02)
        # Fast lookup table (L, L) -> pair index
        lut = np.full((L, L), -1, dtype=np.int64)
        for p_idx, (a, b) in enumerate(zip(ii, jj)):
            lut[a, b] = p_idx
            lut[b, a] = p_idx
        self.lut = lut

    def latent_energy(self, x: torch.Tensor, pair_idx: torch.Tensor, a_i: torch.Tensor, a_j: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L); pair_idx: (B,) with -1 for singles
        e = self.eta0 + (x * self.h1.unsqueeze(0)).sum(dim=(1, 2))
        has_pair = pair_idx >= 0
        if has_pair.any():
            p = pair_idx[has_pair]
            ai = a_i[has_pair]
            aj = a_j[has_pair]
            u_vec = self.U[p, ai]  # (Bp, r)
            v_vec = self.V[p, aj]  # (Bp, r)
            e_pair = (u_vec * v_vec).sum(dim=-1)
            e = e.clone()
            e[has_pair] = e[has_pair] + e_pair
        return e

    def forward(self, x: torch.Tensor, pair_idx: torch.Tensor, a_i: torch.Tensor, a_j: torch.Tensor) -> torch.Tensor:
        e = torch.clamp(self.latent_energy(x, pair_idx, a_i, a_j), -14.0, 14.0)
        return self.y_lo + self.y_span * torch.sigmoid(e)

    def pair_penalty(self, inv_var_pairs: torch.Tensor) -> torch.Tensor:
        # inv_var_pairs: (n_pairs,) = 1 / sigma^2_ij
        frob2 = (self.U ** 2).sum(dim=(1, 2)) + (self.V ** 2).sum(dim=(1, 2))
        return 0.5 * (inv_var_pairs * frob2).sum()


def build_pair_tensors(muts: List[List[Tuple[int, int]]], lut: np.ndarray, device: torch.device):
    N = len(muts)
    p_idx = np.full(N, -1, dtype=np.int64)
    a_i = np.zeros(N, dtype=np.int64)
    a_j = np.zeros(N, dtype=np.int64)
    for n, m in enumerate(muts):
        if len(m) == 2:
            (p1, c1), (p2, c2) = m
            if p1 > p2:
                p1, c1, p2, c2 = p2, c2, p1, c1
            p_idx[n] = lut[p1, p2]
            a_i[n] = c1
            a_j[n] = c2
    return (
        torch.from_numpy(p_idx).to(device),
        torch.from_numpy(a_i).to(device),
        torch.from_numpy(a_j).to(device),
    )


def generate_synthetic_DE_from_singles_and_pdb(
    tr_muts: List[List[Tuple[int, int]]],
    tr_y: np.ndarray,
    D_pdb: np.ndarray,
    burial: np.ndarray,
    n_syn: int,
    seed: int,
) -> Tuple[List[List[Tuple[int, int]]], np.ndarray]:
    """Translate E (2QMT.pdb) + train-singles ONLY (zero val/test leakage!) into synthetic double-mutant data D_E.
    Fits a simple 1st-order two-state Boltzmann curve strictly on train singles, then generates unseen
    double mutants whose fitness obeys thermodynamic additivity for distant pairs (d > 10A) and
    adds a burial/distance-scaled destabilization prior on tight 3D contacts (d < 6A).
    """
    rng = np.random.default_rng(777 + seed)
    # 1. Fit 1st-order Boltzmann strictly on train singles ONLY
    s_idx = [i for i, m in enumerate(tr_muts) if len(m) == 1]
    s_muts = [tr_muts[i][0] for i in s_idx]
    s_y = tr_y[s_idx]

    y_hi = float(np.percentile(s_y, 98))
    y_lo = float(np.percentile(s_y, 2))
    y_span = max(y_hi - y_lo, 0.5)
    # Estimate per-single latent ddG via clipped logit
    p_s = np.clip((s_y - y_lo) / y_span, 0.02, 0.98)
    eta_s = np.log(p_s / (1.0 - p_s))
    eta_wt = float(np.percentile(eta_s, 95))
    h1 = np.zeros((20, 56), dtype=np.float32)
    seen_singles = set()
    for (pos, aa), et in zip(s_muts, eta_s):
        h1[aa, pos] = float(et - eta_wt)
        seen_singles.add((pos, aa))

    # Avoid duplicating any exact train/val/test? Only exclude train singles/doubles (strict zero leakage!)
    train_double_keys = set()
    for m in tr_muts:
        if len(m) == 2:
            a, b = sorted(m)
            train_double_keys.add((a, b))

    # Sample pairs: 50% distant (d > 12A, clean thermodynamic additivity), 50% contacts (d <= 8A)
    singles_pool = list(seen_singles)
    syn_muts: List[List[Tuple[int, int]]] = []
    syn_y: List[float] = []
    attempts = 0
    while len(syn_muts) < n_syn and attempts < n_syn * 20:
        attempts += 1
        i1 = int(rng.integers(0, len(singles_pool)))
        i2 = int(rng.integers(0, len(singles_pool)))
        p1, a1 = singles_pool[i1]
        p2, a2 = singles_pool[i2]
        if p1 == p2:
            continue
        key = tuple(sorted([(p1, a1), (p2, a2)]))
        if key in train_double_keys:
            continue
        d_ij = float(D_pdb[p1, p2])
        # Balance distant pairs (exact additivity invariance!) and close contacts
        want_distant = (len(syn_muts) % 2 == 0)
        if want_distant and d_ij <= 10.0:
            continue
        if (not want_distant) and d_ij > 8.0:
            continue
        # Thermodynamic two-state prediction + small negative steric synergy on close double destabilizers
        e1 = h1[a1, p1]
        e2 = h1[a2, p2]
        e_int = 0.0
        if d_ij <= 6.5 and e1 < -0.5 and e2 < -0.5:
            e_int = -0.25 * math.exp(-d_ij / 5.0) * min(abs(e1), abs(e2))
        eta = float(np.clip(eta_wt + e1 + e2 + e_int, -10.0, 10.0))
        y_hat = y_lo + y_span / (1.0 + math.exp(-eta))
        syn_muts.append([(p1, a1), (p2, a2)])
        syn_y.append(float(y_hat))

    return syn_muts, np.array(syn_y, dtype=np.float32)


def train_cnn_standard(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray | None,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int = 45,
    bs: int = 512,
    lr: float = 3e-3,
    init_state: dict | None = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    set_seed(seed)
    model = DeltaCNN(in_ch=X_tr.shape[1], L=X_tr.shape[2]).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)

    x_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    w_tr_t = torch.ones_like(y_tr_t) if w_tr is None else torch.from_numpy(w_tr).to(device)
    x_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    x_te_t = torch.from_numpy(X_te).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_va = float("inf")
    best_state = None
    n = len(y_tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                pred = model(x_tr_t[idx])
                loss = (w_tr_t[idx] * (pred - y_tr_t[idx]) ** 2).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                va_loss = float(F.mse_loss(model(x_va_t), y_va_t).item())
                if va_loss < best_va:
                    best_va = va_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_pred = model(x_va_t).cpu().numpy()
        te_pred = model(x_te_t).cpu().numpy()
    return va_pred, te_pred, best_state


def train_cnn_cofed_invariance(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    tr_muts: List[List[Tuple[int, int]]],
    D_pdb: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    device: torch.device,
    seed: int,
    lam_inv: float,
    epochs: int = 45,
    bs: int = 512,
    lr: float = 3e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Co-fed ("medicine with the food") pure physical invariance:
    Inside every training batch, sample pairs of mutated sites with d_ij > 12A (distant in 3D).
    In two-state folding space (logit of normalized fitness), distant mutations should have ~0
    non-additive epistasis: eta(m1, m2) - eta(m1) - eta(m2) + eta(WT) ~ 0.
    Zero fake fitness labels!
    """
    set_seed(seed)
    model = DeltaCNN(in_ch=20, L=56).to(device)
    x_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    x_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    x_te_t = torch.from_numpy(X_te).to(device)

    # Precompute tensorized distant-pair pool on GPU (zero Python loops per batch!)
    singles_pool = [m[0] for m in tr_muts if len(m) == 1]
    by_pos: Dict[int, List[int]] = {}
    for p, a in singles_pool:
        by_pos.setdefault(p, []).append(a)
    dist_pairs = [(i, j) for i in range(56) for j in range(i + 1, 56) if D_pdb[i, j] > 12.0 and i in by_pos and j in by_pos]
    rng = np.random.default_rng(555 + seed)

    # Pre-sample 4096 distant pairs once on CPU -> move to GPU in 1 shot!
    n_pool = 4096
    x1_pool = np.zeros((n_pool, 20, 56), dtype=np.float32)
    x2_pool = np.zeros((n_pool, 20, 56), dtype=np.float32)
    x12_pool = np.zeros((n_pool, 20, 56), dtype=np.float32)
    if len(dist_pairs) > 0:
        picks = rng.integers(0, len(dist_pairs), size=n_pool)
        for bi, pi in enumerate(picks):
            p1, p2 = dist_pairs[pi]
            a1 = by_pos[p1][int(rng.integers(0, len(by_pos[p1])))]
            a2 = by_pos[p2][int(rng.integers(0, len(by_pos[p2])))]
            x1_pool[bi, a1, p1] = 1.0
            x2_pool[bi, a2, p2] = 1.0
            x12_pool[bi, a1, p1] = 1.0
            x12_pool[bi, a2, p2] = 1.0
    x1_pool_t = torch.from_numpy(x1_pool).to(device)
    x2_pool_t = torch.from_numpy(x2_pool).to(device)
    x12_pool_t = torch.from_numpy(x12_pool).to(device)

    y_lo = float(np.percentile(y_tr, 1)) - 0.1
    y_hi = float(np.percentile(y_tr, 99)) + 0.1
    y_span = max(y_hi - y_lo, 0.5)

    def to_latent(y_hat: torch.Tensor) -> torch.Tensor:
        p = torch.clamp((y_hat - y_lo) / y_span, 0.02, 0.98)
        return torch.log(p / (1.0 - p))

    x_wt = torch.zeros((1, 20, 56), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_va = float("inf")
    best_state = None
    n = len(y_tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss_data = F.mse_loss(model(x_tr_t[idx]), y_tr_t[idx])

                if lam_inv > 0 and len(dist_pairs) > 0:
                    p_idx = torch.randint(0, n_pool, (64,), device=device)
                    e_wt = to_latent(model(x_wt))
                    e1 = to_latent(model(x1_pool_t[p_idx]))
                    e2 = to_latent(model(x2_pool_t[p_idx]))
                    e12 = to_latent(model(x12_pool_t[p_idx]))
                    epi = e12 - e1 - e2 + e_wt
                    loss = loss_data + lam_inv * (epi ** 2).mean()
                else:
                    loss = loss_data

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                va_loss = float(F.mse_loss(model(x_va_t), y_va_t).item())
                if va_loss < best_va:
                    best_va = va_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(x_va_t).cpu().numpy(), model(x_te_t).cpu().numpy()


def train_boltzmann_eb(
    X_tr: np.ndarray,
    tr_muts: List[List[Tuple[int, int]]],
    y_tr: np.ndarray,
    X_va: np.ndarray,
    va_muts: List[List[Tuple[int, int]]],
    y_va: np.ndarray,
    X_te: np.ndarray,
    te_muts: List[List[Tuple[int, int]]],
    D_pdb: np.ndarray | None,
    device: torch.device,
    seed: int,
    sigma0: float,
    sigma3d: float,
    ell: float,
    h1_l2: float = 1e-4,
    rank: int = 3,
    steps: int = 400,
    lr: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Joint two-state Boltzmann with continuous Empirical-Bayes prior precision:
        sigma^2_ij = sigma0^2 + sigma3d^2 * exp(-d_ij / ell)
    When D_pdb is None or sigma3d == 0 -> Pure-D uniform L2 baseline.
    """
    set_seed(seed)
    model = JointBoltzmannModel(L=56, C=20, rank=rank).to(device)
    x_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    x_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    x_te_t = torch.from_numpy(X_te).to(device)

    p_tr, ai_tr, aj_tr = build_pair_tensors(tr_muts, model.lut, device)
    p_va, ai_va, aj_va = build_pair_tensors(va_muts, model.lut, device)
    p_te, ai_te, aj_te = build_pair_tensors(te_muts, model.lut, device)

    ii = model.pair_i.cpu().numpy()
    jj = model.pair_j.cpu().numpy()
    if D_pdb is None or sigma3d <= 0.0:
        var_pairs = np.full(model.n_pairs, sigma0 ** 2, dtype=np.float32)
    else:
        d_vec = D_pdb[ii, jj]
        var_pairs = (sigma0 ** 2) + (sigma3d ** 2) * np.exp(-d_vec / max(ell, 0.5))
    inv_var = torch.from_numpy((1.0 / np.maximum(var_pairs, 1e-6)).astype(np.float32)).to(device)
    n_tr = float(len(y_tr))

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    best_va = float("inf")
    best_state = None
    for st in range(steps):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(x_tr_t, p_tr, ai_tr, aj_tr)
        mse = F.mse_loss(pred, y_tr_t)
        reg = (model.pair_penalty(inv_var) / n_tr) + h1_l2 * (model.h1 ** 2).mean()
        loss = mse + reg
        loss.backward()
        opt.step()
        sched.step()
        if (st + 1) % 25 == 0 or st == steps - 1:
            model.eval()
            with torch.no_grad():
                vl = float(F.mse_loss(model(x_va_t, p_va, ai_va, aj_va), y_va_t).item())
                if vl < best_va:
                    best_va = vl
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_p = model(x_va_t, p_va, ai_va, aj_va).cpu().numpy()
        te_p = model(x_te_t, p_te, ai_te, aj_te).cpu().numpy()
    return va_p, te_p, best_va


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    print(f"[GB1 E-to-D Benchmark] device={device}, seeds={args.seeds}", flush=True)

    t0 = time.perf_counter()
    wt_seq, D_pdb, burial = parse_2qmt_pdb(DEFAULT_PDB)
    muts_all, y_all, orders_all = load_gb1_data(DEFAULT_DMS, wt_seq)
    print(f"Loaded GB1: {len(y_all):,} variants (singles={(orders_all==1).sum()}, doubles={(orders_all==2).sum()}), WT={wt_seq[:12]}... ({time.perf_counter()-t0:.1f}s)", flush=True)

    arm_names = [
        "1_pure_D_boltz",
        "2_pure_D_cnn",
        "3a_inject_E_into_X_cnn",
        "3b_inject_E_into_X_PERM",
        "4a_pool_DE_into_D_cnn",
        "4b_pool_DE_into_D_PERM",
        "4c_seq_pretrain_DE_cnn",
        "5a_cofed_invariance_cnn",
        "5b_cofed_invariance_PERM",
        "6a_eb_prior_boltz",
        "6b_eb_prior_boltz_PERM",
    ]
    per_seed_results: Dict[str, List[Dict]] = {k: [] for k in arm_names}

    for seed in args.seeds:
        ts = time.perf_counter()
        sp = build_split(muts_all, y_all, orders_all, seed=seed)
        tr_muts, tr_y = sp["tr_muts"], sp["tr_y"]
        va_muts, va_y = sp["va_muts"], sp["va_y"]
        te_muts, te_y = sp["te_muts"], sp["te_y"]

        # Permuted PDB null (exact same distance & burial distribution, randomly permuted residue labels!)
        rng_p = np.random.default_rng(9000 + seed)
        perm_idx = rng_p.permutation(56)
        D_perm = D_pdb[np.ix_(perm_idx, perm_idx)]
        burial_perm = burial[perm_idx]

        X_tr = encode_muts_delta(tr_muts)
        X_va = encode_muts_delta(va_muts)
        X_te = encode_muts_delta(te_muts)

        # --- Arm 1: Pure-D Boltzmann (uniform L2 tuned on val) ---
        best_b1 = (float("inf"), None, None)
        for s0 in (0.10, 0.30):
            vp, tp, vl = train_boltzmann_eb(X_tr, tr_muts, tr_y, X_va, va_muts, va_y, X_te, te_muts, None, device, seed, s0, 0.0, 5.0)
            if vl < best_b1[0]:
                best_b1 = (vl, tp, s0)
        res1 = eval_gb1_full(te_muts, te_y, best_b1[1], D_pdb)
        res1["val_mse"] = round(best_b1[0], 5)
        res1["chosen_sigma0"] = best_b1[2]
        per_seed_results["1_pure_D_boltz"].append(res1)
        print(f"  [s={seed}] Arm1 Boltz={res1['all']['r2']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # --- Arm 2: Pure-D Delta-CNN ---
        vp2, tp2, _ = train_cnn_standard(X_tr, tr_y, None, X_va, va_y, X_te, device, seed, epochs=args.epochs)
        res2 = eval_gb1_full(te_muts, te_y, tp2, D_pdb)
        res2["val_mse"] = round(eval_metrics(va_y, vp2)["mse"], 5)
        per_seed_results["2_pure_D_cnn"].append(res2)
        print(f"  [s={seed}] Arm2 CNN={res2['all']['r2']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # --- Arm 3a & 3b: User Idea A — Inject E directly into input data X (NOT alternating) ---
        for arm_key, D_use, bur_use in [
            ("3a_inject_E_into_X_cnn", D_pdb, burial),
            ("3b_inject_E_into_X_PERM", D_perm, burial_perm),
        ]:
            Xe_tr = encode_muts_with_E(tr_muts, D_use, bur_use)
            Xe_va = encode_muts_with_E(va_muts, D_use, bur_use)
            Xe_te = encode_muts_with_E(te_muts, D_use, bur_use)
            vp3, tp3, _ = train_cnn_standard(Xe_tr, tr_y, None, Xe_va, va_y, Xe_te, device, seed, epochs=args.epochs)
            r3 = eval_gb1_full(te_muts, te_y, tp3, D_pdb)
            r3["val_mse"] = round(eval_metrics(va_y, vp3)["mse"], 5)
            per_seed_results[arm_key].append(r3)
        print(f"  [s={seed}] Arm3 InjX={per_seed_results['3a_inject_E_into_X_cnn'][-1]['all']['r2']:.4f} / PERM={per_seed_results['3b_inject_E_into_X_PERM'][-1]['all']['r2']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # --- Arm 4a & 4b: User Idea B — Pool synthetic D_E directly into D_train (NOT alternating) ---
        syn_muts_real, syn_y_real = generate_synthetic_DE_from_singles_and_pdb(tr_muts, tr_y, D_pdb, burial, n_syn=4000, seed=seed)
        syn_muts_perm, syn_y_perm = generate_synthetic_DE_from_singles_and_pdb(tr_muts, tr_y, D_perm, burial_perm, n_syn=4000, seed=seed + 50)
        X_syn_real = encode_muts_delta(syn_muts_real)
        X_syn_perm = encode_muts_delta(syn_muts_perm)

        for arm_key, X_s, y_s in [
            ("4a_pool_DE_into_D_cnn", X_syn_real, syn_y_real),
            ("4b_pool_DE_into_D_PERM", X_syn_perm, syn_y_perm),
        ]:
            X_pool = np.concatenate([X_tr, X_s], axis=0)
            y_pool = np.concatenate([tr_y, y_s], axis=0)
            best_4 = (float("inf"), None, None)
            for w_e in (0.15, 0.45):
                w_pool = np.concatenate([np.ones(len(tr_y), dtype=np.float32), np.full(len(y_s), w_e, dtype=np.float32)])
                vp4, tp4, _ = train_cnn_standard(X_pool, y_pool, w_pool, X_va, va_y, X_te, device, seed, epochs=args.epochs)
                vl4 = eval_metrics(va_y, vp4)["mse"]
                if vl4 < best_4[0]:
                    best_4 = (vl4, tp4, w_e)
            r4 = eval_gb1_full(te_muts, te_y, best_4[1], D_pdb)
            r4["val_mse"] = round(best_4[0], 5)
            r4["chosen_w_e"] = best_4[2]
            per_seed_results[arm_key].append(r4)

        # --- Arm 4c: Sequential Pretrain on D_E -> Fine-tune on D_train (Catastrophic-forgetting control) ---
        _, _, pre_state = train_cnn_standard(X_syn_real, syn_y_real, None, X_va, va_y, X_te, device, seed, epochs=25, lr=3e-3)
        vp4c, tp4c, _ = train_cnn_standard(X_tr, tr_y, None, X_va, va_y, X_te, device, seed, epochs=args.epochs, lr=2e-3, init_state=pre_state)
        r4c = eval_gb1_full(te_muts, te_y, tp4c, D_pdb)
        r4c["val_mse"] = round(eval_metrics(va_y, vp4c)["mse"], 5)
        per_seed_results["4c_seq_pretrain_DE_cnn"].append(r4c)
        print(f"  [s={seed}] Arm4 PoolDE={per_seed_results['4a_pool_DE_into_D_cnn'][-1]['all']['r2']:.4f} / SeqPre={r4c['all']['r2']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # --- Arm 5a & 5b: Co-fed distant-pair zero-epistasis invariance (zero fake labels) ---
        for arm_key, D_use in [
            ("5a_cofed_invariance_cnn", D_pdb),
            ("5b_cofed_invariance_PERM", D_perm),
        ]:
            best_5 = (float("inf"), None, None)
            for lam in (0.04, 0.16):
                vp5, tp5 = train_cnn_cofed_invariance(X_tr, tr_y, tr_muts, D_use, X_va, va_y, X_te, device, seed, lam_inv=lam, epochs=args.epochs)
                vl5 = eval_metrics(va_y, vp5)["mse"]
                if vl5 < best_5[0]:
                    best_5 = (vl5, tp5, lam)
            r5 = eval_gb1_full(te_muts, te_y, best_5[1], D_pdb)
            r5["val_mse"] = round(best_5[0], 5)
            r5["chosen_lam"] = best_5[2]
            per_seed_results[arm_key].append(r5)
        print(f"  [s={seed}] Arm5 CoFedInv={per_seed_results['5a_cofed_invariance_cnn'][-1]['all']['r2']:.4f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # --- Arm 6a & 6b: Joint Empirical-Bayes Prior Precision Lambda_phi(E) ---
        for arm_key, D_use in [
            ("6a_eb_prior_boltz", D_pdb),
            ("6b_eb_prior_boltz_PERM", D_perm),
        ]:
            best_6 = (float("inf"), None, None)
            grid = [
                (0.10, 0.0, 5.0),
                (0.05, 0.80, 4.5),
                (0.05, 1.40, 5.5),
                (0.10, 1.50, 5.0),
            ]
            for s0, s3, ell in grid:
                vp6, tp6, vl6 = train_boltzmann_eb(X_tr, tr_muts, tr_y, X_va, va_muts, va_y, X_te, te_muts, D_use, device, seed, s0, s3, ell)
                if vl6 < best_6[0]:
                    best_6 = (vl6, tp6, {"sigma0": s0, "sigma3d": s3, "ell": ell})
            r6 = eval_gb1_full(te_muts, te_y, best_6[1], D_pdb)
            r6["val_mse"] = round(best_6[0], 5)
            r6["chosen_phi"] = best_6[2]
            per_seed_results[arm_key].append(r6)

        print(
            f"[seed={seed} done in {time.perf_counter()-ts:.1f}s] "
            f"Boltz_D={res1['all']['r2']:.4f} | CNN_D={res2['all']['r2']:.4f} | "
            f"InjX={per_seed_results['3a_inject_E_into_X_cnn'][-1]['all']['r2']:.4f} | "
            f"PoolDE={per_seed_results['4a_pool_DE_into_D_cnn'][-1]['all']['r2']:.4f} | "
            f"SeqPre={r4c['all']['r2']:.4f} | "
            f"CoFedInv={per_seed_results['5a_cofed_invariance_cnn'][-1]['all']['r2']:.4f} | "
            f"EB_Boltz={per_seed_results['6a_eb_prior_boltz'][-1]['all']['r2']:.4f}",
            flush=True,
        )

    # Aggregate 3-seed mean ± std
    summary = {}
    print("\n=== 3-SEED SUMMARY (COLD GB1 UNSEEN DOUBLES, N_test=2400) ===")
    print(f"{'Arm':<26} {'All R2':>14} {'All r':>14} {'Contact(<=8A) R2':>18} {'Distant(>8A) R2':>17}")
    for k in arm_names:
        rs = per_seed_results[k]
        def _ms(vals):
            return {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals)), 5)}
        s = {
            "all_r2": _ms([x["all"]["r2"] for x in rs]),
            "all_r": _ms([x["all"]["r"] for x in rs]),
            "all_nll": _ms([x["all"]["nll"] for x in rs]),
            "contact_r2": _ms([x["contact_le8A"]["r2"] for x in rs]),
            "contact_r": _ms([x["contact_le8A"]["r"] for x in rs]),
            "distant_r2": _ms([x["distant_gt8A"]["r2"] for x in rs]),
            "val_mse": _ms([x["val_mse"] for x in rs]),
        }
        summary[k] = s
        print(
            f"{k:<26} "
            f"{s['all_r2']['mean']:+.4f}±{s['all_r2']['std']:.4f} "
            f"{s['all_r']['mean']:+.4f}±{s['all_r']['std']:.4f} "
            f"{s['contact_r2']['mean']:+.4f}±{s['contact_r2']['std']:.4f}   "
            f"{s['distant_r2']['mean']:+.4f}±{s['distant_r2']['std']:.4f}",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "dataset": "SPG1_STRSG_Olson_2014 (Protein G GB1, L=56, C=20)",
                "pdb": "2QMT.pdb",
                "seeds": args.seeds,
                "epochs": args.epochs,
                "summary": summary,
                "per_seed": per_seed_results,
            },
            indent=2,
        )
    )
    print(f"\nSaved full results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
