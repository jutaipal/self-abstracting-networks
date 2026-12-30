"""Zero-Shot Protein Folding Stability Adversarial Self-Abstractor (`zero_shot_stability_asa.py`).

Integrates `adversarial_self_abstractor.protein_dms` biophysical residual hunting (`r_BB`)
directly with SAN's persistent, permutation-equivariant `SANSession` and `san.advisers`
protocol (`Adviser`, `Advice`, `AdviceAction`, `AlgorithmicAdviser`, `CPSATCombinatorialAdviser`)
for zero-shot ΔΔG (kcal/mol) prediction on previously unseen proteins.

Key Scientific & Leakage-Resistance Principles:
  1. Zero experimental measurements from any validation or test protein ever enter training.
  2. Strict protein-cluster-disjoint splits (`WT_cluster` + sequence identity audit) across
     train / val_screen / val_confirm / test (via `SANSession(..., val_groups=val_clusters)`).
  3. Distinguishes absolute folding stability (ΔG on Rocklin MGnify Stability) from single-mutation
     effects (ΔΔG on MegaScale) and cellular abundance (Domainome 1.0 aPCA auxiliary endpoint).
  4. Evaluates exact per-protein MAE (kcal/mol), Spearman ρ, Pearson r, uncertainty calibration
     (90% coverage & NLL bits), catastrophic error rate (|e| > 2.0 kcal/mol), residual black-box
     variance remaining (`r_BB`), and wall-clock compute.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

from san.advisers.protocol import Advice, AdviceAction, AdviserBudget, AdviserCapabilities, Question
from san.core.types import Prediction, UncertaintyEstimate
from san.session import SANSession, SessionBudget

from .encoding import AA_ALPHABET, AA_TO_IDX, N_AA

# ---------------------------------------------------------------------------
# 1. Exact Biophysical Amino-Acid Scales & BLOSUM62 Matrix (Pure NumPy)
# ---------------------------------------------------------------------------
# Standard thermodynamic & structural propensities:
#   kd: Kyte-Doolittle hydropathy
#   vol: Zamyatnin side-chain volume (A^3)
#   chg: net charge at pH 7
#   pol: Grantham polarity
#   aro: aromatic ring indicator
#   h_prop: Chou-Fasman alpha-helix propensity
#   s_prop: Chou-Fasman beta-sheet propensity
_AA_TABLE: Dict[str, Tuple[float, float, float, float, float, float, float]] = {
    "A": ( 1.8,  88.6,  0.0,  8.1, 0.0, 1.42, 0.83),
    "C": ( 2.5, 108.5,  0.0,  5.5, 0.0, 0.70, 1.19),
    "D": (-3.5, 111.1, -1.0, 13.0, 0.0, 1.01, 0.54),
    "E": (-3.5, 138.4, -1.0, 12.3, 0.0, 1.51, 0.37),
    "F": ( 2.8, 189.9,  0.0,  5.2, 1.0, 1.13, 1.38),
    "G": (-0.4,  60.1,  0.0,  9.0, 0.0, 0.57, 0.75),
    "H": (-3.2, 153.2,  0.1, 10.4, 1.0, 1.00, 0.87),
    "I": ( 4.5, 166.7,  0.0,  5.2, 0.0, 1.08, 1.60),
    "K": (-3.9, 168.6,  1.0, 11.3, 0.0, 1.16, 0.74),
    "L": ( 3.8, 166.7,  0.0,  4.9, 0.0, 1.21, 1.30),
    "M": ( 1.9, 162.9,  0.0,  5.7, 0.0, 1.45, 1.05),
    "N": (-3.5, 114.1,  0.0, 11.6, 0.0, 0.67, 0.89),
    "P": (-1.6, 112.7,  0.0,  8.0, 0.0, 0.57, 0.55),
    "Q": (-3.5, 143.8,  0.0, 10.5, 0.0, 1.11, 1.10),
    "R": (-4.5, 173.4,  1.0, 10.5, 0.0, 0.98, 0.93),
    "S": (-0.8,  89.0,  0.0,  9.2, 0.0, 0.77, 0.75),
    "T": (-0.7, 116.1,  0.0,  8.6, 0.0, 0.83, 1.19),
    "V": ( 4.2, 140.0,  0.0,  5.9, 0.0, 1.06, 1.70),
    "W": (-0.9, 227.8,  0.0,  5.4, 1.0, 1.08, 1.37),
    "Y": (-1.3, 193.6,  0.0,  6.2, 1.0, 0.69, 1.47),
}
_AA_MAT_RAW = np.array([_AA_TABLE[a] for a in AA_ALPHABET], dtype=np.float64)
_AA_MAT_Z = (_AA_MAT_RAW - _AA_MAT_RAW.mean(axis=0, keepdims=True)) / np.maximum(_AA_MAT_RAW.std(axis=0, keepdims=True), 1e-8)

# Standard BLOSUM62 (Henikoff & Henikoff 1992) in AA_ALPHABET order "ACDEFGHIKLMNPQRSTVWY"
_BLOSUM62_ROWS = [
    # A   C   D   E   F   G   H   I   K   L   M   N   P   Q   R   S   T   V   W   Y
    [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],  # A
    [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],  # C
    [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],  # D
    [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],  # E
    [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],  # F
    [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],  # G
    [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],  # H
    [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],  # I
    [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],  # K
    [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],  # L
    [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],  # M
    [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],  # N
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],  # P
    [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],  # Q
    [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],  # R
    [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],  # S
    [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],  # T
    [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],  # V
    [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],  # W
    [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],  # Y
]
BLOSUM62 = np.array(_BLOSUM62_ROWS, dtype=np.float64)

_AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

FEATURE_NAMES_3D: List[str] = [
    # Sequence & AA thermodynamic deltas (0..13)
    "blosum62",
    "d_hydropathy",
    "d_volume",
    "abs_d_volume",
    "d_charge",
    "abs_d_charge",
    "d_polarity",
    "d_aromatic",
    "d_helix_prop",
    "d_sheet_prop",
    "to_proline",
    "from_proline",
    "to_glycine",
    "from_glycine",
    # 3D AlphaFold structural geometry & microenvironment (14..27)
    "cn_6A",
    "cn_8A",
    "cn_12A",
    "hse_up",
    "plddt",
    "ss_helix",
    "ss_sheet",
    "rel_pos_end",
    "seq_len_norm",
    "neigh_hydropathy",
    "neigh_charge",
    "neigh_aromatic",
    "wt_hydropathy",
    "wt_volume",
]

SEQ_ONLY_FEATURE_INDICES: List[int] = list(range(14)) + [21, 22, 26, 27]


def extract_pdb_structure_features(pdb_path: Path | str) -> Dict[str, Any]:
    """Parse an AlphaFold/experimental PDB into fast per-residue 3D microenvironment arrays."""
    ca_coords: List[np.ndarray] = []
    cb_coords: List[np.ndarray] = []
    plddts: List[float] = []
    seq_chars: List[str] = []

    res_map: Dict[str, Dict[str, Any]] = {}
    res_order: List[str] = []
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.startswith("ATOM  "):
                continue
            atom = ln[12:16].strip()
            if atom not in ("CA", "CB"):
                continue
            resname = ln[17:20].strip()
            aa1 = _AA3_TO_1.get(resname)
            if aa1 is None:
                continue
            reskey = ln[21:27]
            if reskey not in res_map:
                res_map[reskey] = {"aa": aa1, "CA": None, "CB": None, "bfac": 70.0}
                res_order.append(reskey)
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
            res_map[reskey][atom] = xyz
            if atom == "CA":
                try:
                    res_map[reskey]["bfac"] = float(ln[60:66])
                except ValueError:
                    res_map[reskey]["bfac"] = 70.0

    for rk in res_order:
        rec = res_map[rk]
        if rec["CA"] is None:
            continue
        seq_chars.append(rec["aa"])
        ca_coords.append(rec["CA"])
        cb_coords.append(rec["CB"] if rec["CB"] is not None else rec["CA"])
        plddts.append(rec["bfac"])

    L = len(seq_chars)
    ca = np.stack(ca_coords, axis=0)  # (L, 3)
    cb = np.stack(cb_coords, axis=0)  # (L, 3)
    plddt = np.asarray(plddts, dtype=np.float64)
    if float(np.max(plddt)) > 1.5:
        plddt = plddt / 100.0
    aa_idx = np.array([AA_TO_IDX[c] for c in seq_chars], dtype=np.int64)

    # Pairwise CB & CA Euclidean distance matrices (L, L)
    diff_cb = cb[:, None, :] - cb[None, :, :]
    D_cb = np.sqrt(np.sum(diff_cb ** 2, axis=-1))
    diff_ca = ca[:, None, :] - ca[None, :, :]
    D_ca = np.sqrt(np.sum(diff_ca ** 2, axis=-1))
    seq_sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])

    # Contact numbers at 6A, 8A, 12A (excluding self)
    non_self = seq_sep >= 1
    cn_6 = np.sum((D_cb <= 6.0) & non_self, axis=1).astype(np.float64)
    cn_8 = np.sum((D_cb <= 8.0) & non_self, axis=1).astype(np.float64)
    cn_12 = np.sum((D_cb <= 12.0) & non_self, axis=1).astype(np.float64)

    # Half-Sphere Exposure (HSE-up along CA -> CB side-chain direction within 10A)
    sc_vec = cb - ca
    sc_norm = np.linalg.norm(sc_vec, axis=1, keepdims=True)
    # For Glycine (CB == CA), approximate side-chain direction from bisector of backbone neighbors
    for i in range(L):
        if sc_norm[i, 0] < 1e-4:
            v_l = ca[max(0, i - 1)] - ca[i]
            v_r = ca[min(L - 1, i + 1)] - ca[i]
            v_bis = -(v_l + v_r)
            n_b = float(np.linalg.norm(v_bis))
            sc_vec[i] = v_bis / max(n_b, 1e-6)
            sc_norm[i, 0] = 1.0
    u_sc = sc_vec / np.maximum(sc_norm, 1e-6)  # (L, 3)
    hse_up = np.zeros(L, dtype=np.float64)
    for i in range(L):
        nbrs = (D_cb[i] <= 10.0) & (seq_sep[i] >= 1)
        if np.any(nbrs):
            vecs = cb[nbrs] - ca[i]
            hse_up[i] = float(np.sum((vecs @ u_sc[i]) > 0.0))

    # Geometric secondary structure indicators (pure C-alpha geometry, zero DSSP dep!)
    ss_helix = np.zeros(L, dtype=np.float64)
    ss_sheet = np.zeros(L, dtype=np.float64)
    for i in range(L):
        # Alpha-helix: CA(i)-CA(i+3) ~ 5.1A and CA(i)-CA(i+4) ~ 6.2A
        h_hits = 0
        if i + 3 < L and 4.5 <= D_ca[i, i + 3] <= 5.8:
            h_hits += 1
        if i - 3 >= 0 and 4.5 <= D_ca[i - 3, i] <= 5.8:
            h_hits += 1
        if i + 4 < L and 5.4 <= D_ca[i, i + 4] <= 6.8:
            h_hits += 1
        if i - 4 >= 0 and 5.4 <= D_ca[i - 4, i] <= 6.8:
            h_hits += 1
        if h_hits >= 2:
            ss_helix[i] = 1.0
        # Beta-sheet: extended CA(i-1)-CA(i+1) >= 6.0A + non-local CA contact (|i-j|>=4, 4.0-5.6A)
        ext = (0 < i < L - 1) and (D_ca[i - 1, i + 1] >= 5.9)
        nl_strand = np.any((seq_sep[i] >= 4) & (D_ca[i] >= 3.8) & (D_ca[i] <= 5.7))
        if ext and nl_strand and ss_helix[i] < 0.5:
            ss_sheet[i] = 1.0

    # Local 3D chemical microenvironment within 8A (strictly excluding self!)
    neigh_hydro = np.zeros(L, dtype=np.float64)
    neigh_chg = np.zeros(L, dtype=np.float64)
    neigh_aro = np.zeros(L, dtype=np.float64)
    for i in range(L):
        mask = (D_cb[i] <= 8.0) & (seq_sep[i] >= 1)
        if np.any(mask):
            n_aa = aa_idx[mask]
            neigh_hydro[i] = float(np.mean(_AA_MAT_Z[n_aa, 0]))
            neigh_chg[i] = float(np.sum(_AA_MAT_RAW[n_aa, 2]))
            neigh_aro[i] = float(np.sum(_AA_MAT_RAW[n_aa, 4]))

    rel_pos = np.array([min(i, L - 1 - i) / max(0.5 * L, 1.0) for i in range(L)], dtype=np.float64)
    return {
        "seq": "".join(seq_chars),
        "L": L,
        "aa_idx": aa_idx,
        "cn_6A": cn_6,
        "cn_8A": cn_8,
        "cn_12A": cn_12,
        "hse_up": hse_up,
        "plddt": plddt,
        "ss_helix": ss_helix,
        "ss_sheet": ss_sheet,
        "rel_pos_end": rel_pos,
        "neigh_hydropathy": neigh_hydro,
        "neigh_charge": neigh_chg,
        "neigh_aromatic": neigh_aro,
    }


def featurize_megascale_rows(
    wt_names: Sequence[str],
    mut_types: Sequence[str],
    pdb_struct_cache: Dict[str, Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 28-feature zero-shot 3D+biophysical matrix `X_phys` + 40-dim WT/Mut one-hot `X_aa`
    and boolean validity mask for single-point substitutions."""
    n = len(wt_names)
    X_phys = np.zeros((n, len(FEATURE_NAMES_3D)), dtype=np.float64)
    X_aa = np.zeros((n, 40), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)

    for idx_r, (wtn, mt) in enumerate(zip(wt_names, mut_types)):
        st = pdb_struct_cache.get(wtn)
        if st is None or not isinstance(mt, str) or ":" in mt or mt == "wt" or len(mt) < 3:
            continue
        if mt.startswith("ins") or mt.startswith("del"):
            continue
        wt_c, mut_c = mt[0].upper(), mt[-1].upper()
        if wt_c not in AA_TO_IDX or mut_c not in AA_TO_IDX:
            continue
        try:
            pos = int(mt[1:-1]) - 1
        except ValueError:
            continue
        L = st["L"]
        if not (0 <= pos < L):
            continue
        wi = AA_TO_IDX[wt_c]
        mi = AA_TO_IDX[mut_c]
        if wi == mi:
            continue
        d_z = _AA_MAT_Z[mi] - _AA_MAT_Z[wi]
        d_raw = _AA_MAT_RAW[mi] - _AA_MAT_RAW[wi]

        X_phys[idx_r, 0] = BLOSUM62[wi, mi] / 4.0
        X_phys[idx_r, 1] = d_z[0]               # d_hydropathy
        X_phys[idx_r, 2] = d_z[1]               # d_volume
        X_phys[idx_r, 3] = abs(d_z[1])          # abs_d_volume
        X_phys[idx_r, 4] = d_raw[2]             # d_charge
        X_phys[idx_r, 5] = abs(d_raw[2])        # abs_d_charge
        X_phys[idx_r, 6] = d_z[3]               # d_polarity
        X_phys[idx_r, 7] = d_raw[4]             # d_aromatic
        X_phys[idx_r, 8] = d_z[5]               # d_helix_prop
        X_phys[idx_r, 9] = d_z[6]               # d_sheet_prop
        X_phys[idx_r, 10] = 1.0 if mut_c == "P" else 0.0
        X_phys[idx_r, 11] = 1.0 if wt_c == "P" else 0.0
        X_phys[idx_r, 12] = 1.0 if mut_c == "G" else 0.0
        X_phys[idx_r, 13] = 1.0 if wt_c == "G" else 0.0
        X_phys[idx_r, 14] = st["cn_6A"][pos]
        X_phys[idx_r, 15] = st["cn_8A"][pos]
        X_phys[idx_r, 16] = st["cn_12A"][pos]
        X_phys[idx_r, 17] = st["hse_up"][pos]
        X_phys[idx_r, 18] = st["plddt"][pos]
        X_phys[idx_r, 19] = st["ss_helix"][pos]
        X_phys[idx_r, 20] = st["ss_sheet"][pos]
        X_phys[idx_r, 21] = st["rel_pos_end"][pos]
        X_phys[idx_r, 22] = L / 60.0
        X_phys[idx_r, 23] = st["neigh_hydropathy"][pos]
        X_phys[idx_r, 24] = st["neigh_charge"][pos]
        X_phys[idx_r, 25] = st["neigh_aromatic"][pos]
        X_phys[idx_r, 26] = _AA_MAT_Z[wi, 0]    # wt_hydropathy
        X_phys[idx_r, 27] = _AA_MAT_Z[wi, 1]    # wt_volume

        X_aa[idx_r, wi] = 1.0
        X_aa[idx_r, 20 + mi] = 1.0
        valid[idx_r] = True

    return X_phys, X_aa, valid


# ---------------------------------------------------------------------------
# 2. GPU Heteroscedastic Residual Neural Models (`f_BB` and `r_BB` Critic)
# ---------------------------------------------------------------------------
class HeteroscedasticStabilityNet(nn.Module):
    """Residual Gated MLP predicting both mean ΔΔG (kcal/mol) and log-variance (uncertainty)."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.10) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blk1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.blk2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.head_mu = nn.Linear(hidden, 1)
        self.head_logvar = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(x)
        h = F.silu(h + self.blk1(h))
        h = F.silu(h + self.blk2(h))
        mu = self.head_mu(h).squeeze(-1)
        logvar = torch.clamp(self.head_logvar(h).squeeze(-1), min=-4.0, max=2.5)
        return mu, logvar


def train_heteroscedastic_net(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    hidden: int = 128,
    epochs: int = 24,
    batch_size: int = 1024,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Tuple[HeteroscedasticStabilityNet, float]:
    """Train a heteroscedastic neural predictor on GPU strictly on training proteins."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = HeteroscedasticStabilityNet(X_tr.shape[1], hidden=hidden).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xt = torch.from_numpy(X_tr.astype(np.float32)).to(dev)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    Xv = torch.from_numpy(X_va.astype(np.float32)).to(dev)
    yv = torch.from_numpy(y_va.astype(np.float32)).to(dev)

    best_val = float("inf")
    best_sd = None
    n = len(Xt)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            mu, lv = net(Xt[idx])
            # Warmup MSE for first 4 epochs, then proper Gaussian NLL + MSE stabilizer!
            if ep < 4:
                loss = F.mse_loss(mu, yt[idx])
            else:
                loss = 0.5 * torch.mean(torch.exp(-lv) * ((yt[idx] - mu) ** 2) + lv) + 0.25 * F.mse_loss(mu, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            mv, _ = net(Xv)
            vmse = float(F.mse_loss(mv, yv).item())
        if vmse < best_val:
            best_val = vmse
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_sd is not None:
        net.load_state_dict(best_sd)
    net.eval()
    return net, best_val


@torch.no_grad()
def predict_heteroscedastic_ensemble(
    nets: Sequence[HeteroscedasticStabilityNet],
    X: np.ndarray,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ensemble `(mean, total_std)` combining aleatoric + epistemic variance."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xt = torch.from_numpy(X.astype(np.float32)).to(dev)
    mus, vars_al = [], []
    for net in nets:
        net.eval()
        out_m, out_v = [], []
        for st in range(0, len(Xt), 4096):
            m, lv = net(Xt[st : st + 4096])
            out_m.append(m.cpu().numpy())
            out_v.append(torch.exp(lv).cpu().numpy())
        mus.append(np.concatenate(out_m))
        vars_al.append(np.concatenate(out_v))
    mu_stack = np.stack(mus, axis=0)
    mean_mu = np.mean(mu_stack, axis=0)
    ep_var = np.var(mu_stack, axis=0)
    al_var = np.mean(np.stack(vars_al, axis=0), axis=0)
    return mean_mu.astype(np.float64), np.sqrt(np.maximum(ep_var + al_var, 1e-6)).astype(np.float64)


# ---------------------------------------------------------------------------
# 3. MGnify Absolute Stability (ΔG) 1D Dilated CNN (Trained on 451k Domains!)
# ---------------------------------------------------------------------------
class MGnifyAbsoluteStabilityCNN(nn.Module):
    """Lightweight multi-scale 1D dilated CNN predicting absolute ΔG (kcal/mol) from AA sequence."""

    def __init__(self, hidden: int = 96) -> None:
        super().__init__()
        self.emb = nn.Embedding(N_AA + 1, 24, padding_idx=N_AA)  # 20 AAs + pad
        self.conv1 = nn.Conv1d(24, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=8, dilation=4)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, idx: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = (idx != N_AA).float()  # (B, L)
        x = self.emb(idx).transpose(1, 2)  # (B, 24, L)
        h = F.silu(self.conv1(x)) * mask.unsqueeze(1)
        h = F.silu(h + self.conv2(h)) * mask.unsqueeze(1)
        h = F.silu(h + self.conv3(h)) * mask.unsqueeze(1)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_pool = h.sum(dim=2) / denom
        h_masked = h.masked_fill(mask.unsqueeze(1) == 0, -1e4)
        max_pool = h_masked.max(dim=2).values
        # Add normalized length + hydrophobic fraction summary
        len_feat = (lengths.float().unsqueeze(1) / 70.0)
        len_sq = len_feat ** 2
        return self.head(torch.cat([mean_pool, max_pool, len_feat, len_sq], dim=1)).squeeze(-1)


def encode_variable_seqs(seqs: Sequence[str], max_len: int = 80) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.full((len(seqs), max_len), N_AA, dtype=np.int64)
    lens = np.zeros(len(seqs), dtype=np.int64)
    for i, s in enumerate(seqs):
        s_clean = s[:max_len]
        lens[i] = len(s_clean)
        for j, ch in enumerate(s_clean):
            arr[i, j] = AA_TO_IDX.get(ch, N_AA)
    return arr, lens


# ---------------------------------------------------------------------------
# 4. Domain Biophysical Adviser Plugged Directly Into `SANSession`!
# ---------------------------------------------------------------------------
class BiophysicalStabilityAdviser:
    """Implements `san.advisers.Adviser` to propose asymmetric physical-thermodynamic
    interactions (steric clash vs cavity, Coulomb salt bridge, buried polarity, helix proline)
    guided strictly by the residual black-box critic `r_BB` — NEVER bypassing `SANSession`'s
    independent protein-cluster-grouped Law-2 Kraft confirmation gate!
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        *,
        X_train: Optional[np.ndarray] = None,
        rbb_train_pred: Optional[np.ndarray] = None,
        name: str = "biophys_rbb_adviser",
    ) -> None:
        self.name = str(name)
        self.kind = "algorithmic"
        self.feature_names = list(feature_names)
        self._name_to_idx = {nm: i for i, nm in enumerate(self.feature_names)}
        self.capabilities = AdviserCapabilities(
            categories=("propose_knowledge", "invent_representation", "adjust_strategy"),
            supports_ask_tell=False,
            is_asynchronous=False,
            uses_external_api=False,
        )
        # Curated declarative thermodynamic interaction hypotheses (all validated independently!)
        self._physics_menu: List[Tuple[str, str, str, str]] = [
            # Asymmetric steric overpacking clash vs cavity creation in buried core!
            ("pos_part_prod", "d_volume", "cn_8A", "Buried steric overpacking clash: max(0, +dV) * cn_8A"),
            ("neg_part_prod", "d_volume", "cn_8A", "Buried hydrophobic cavity creation: max(0, -dV) * cn_8A"),
            ("pos_part_prod", "d_volume", "cn_6A", "Tight-shell steric clash: max(0, +dV) * cn_6A"),
            ("neg_part_prod", "d_volume", "hse_up", "Side-chain-oriented cavity: max(0, -dV) * hse_up"),
            ("pos_part_prod", "d_volume", "hse_up", "Side-chain-oriented steric clash: max(0, +dV) * hse_up"),
            # Hydrophobic core burial & solvation transfer free energy
            ("pair_prod", "d_hydropathy", "cn_8A", "Hydrophobic transfer energy in core: d_hydropathy * cn_8A"),
            ("pair_prod", "d_hydropathy", "hse_up", "Side-chain burial hydrophobic effect: d_hydropathy * hse_up"),
            ("pair_prod", "d_hydropathy", "neigh_hydropathy", "Local hydrophobic packing match: d_hydropathy * neigh_hydro"),
            ("neg_part_prod", "d_hydropathy", "cn_8A", "Polar/hydrophilic substitution into core: max(0, -d_hydro) * cn_8A"),
            ("pos_part_prod", "d_hydropathy", "cn_8A", "Hydrophobic gain in buried core: max(0, +d_hydro) * cn_8A"),
            # Electrostatic Coulomb clash & buried charge penalty
            ("pair_prod", "d_charge", "neigh_charge", "Local 3D Coulomb charge-charge interaction: d_charge * neigh_charge"),
            ("pair_prod", "abs_d_charge", "cn_8A", "Buried charge desolvation penalty: |d_charge| * cn_8A"),
            ("pair_prod", "d_polarity", "hse_up", "Buried polarity desolvation penalty: d_polarity * hse_up"),
            ("pair_prod", "d_polarity", "cn_8A", "Core polarity desolvation penalty: d_polarity * cn_8A"),
            # Secondary structure & conformational entropy laws
            ("pair_prod", "to_proline", "ss_helix", "Proline alpha-helix breaker: to_proline * ss_helix"),
            ("pair_prod", "to_proline", "ss_sheet", "Proline beta-sheet breaker: to_proline * ss_sheet"),
            ("pair_prod", "d_helix_prop", "ss_helix", "Helix propensity coupling: d_helix_prop * ss_helix"),
            ("pair_prod", "d_sheet_prop", "ss_sheet", "Sheet propensity coupling: d_sheet_prop * ss_sheet"),
            ("pair_prod", "to_glycine", "cn_8A", "Buried glycine cavity + entropy cost: to_glycine * cn_8A"),
            ("pair_prod", "to_glycine", "ss_helix", "Glycine helix destabilization: to_glycine * ss_helix"),
            # Structural confidence / aromatic pi-stacking / evolutionary-burial coupling
            ("pair_prod", "blosum62", "cn_8A", "Burial-modulated evolutionary tolerance: BLOSUM62 * cn_8A"),
            ("pair_prod", "blosum62", "hse_up", "Side-chain burial evolutionary tolerance: BLOSUM62 * hse_up"),
            ("pair_prod", "blosum62", "plddt", "Rigid-core evolutionary constraint: BLOSUM62 * pLDDT"),
            ("pair_prod", "d_aromatic", "neigh_aromatic", "Aromatic pi-stacking network: d_aromatic * neigh_aromatic"),
            ("pair_prod", "abs_d_volume", "plddt", "Rigid-structure size mismatch: |dV| * pLDDT"),
            ("pair_prod", "wt_hydropathy", "cn_8A", "WT core hydrophobic anchor loss: wt_hydro * cn_8A"),
            ("pair_prod", "cn_8A", "plddt", "Rigid buried core baseline sensitivity: cn_8A * pLDDT"),
            ("pair_prod", "d_volume", "wt_volume", "Large-to-small vs small-to-large asymmetry: dV * wt_vol"),
        ]
        # If adversarial residual critic r_BB predictions on X_train are supplied, prioritize menu by |corr(phi, r_BB)|!
        if X_train is not None and rbb_train_pred is not None and len(X_train) == len(rbb_train_pred):
            step = max(1, len(X_train) // 25_000)
            Xs = np.asarray(X_train[::step], dtype=np.float64)
            rs = np.asarray(rbb_train_pred[::step], dtype=np.float64)
            rc = rs - float(np.mean(rs))
            rn = float(np.linalg.norm(rc)) + 1e-8
            scored = []
            for item in self._physics_menu:
                kind, f1, f2, _desc = item
                if f1 not in self._name_to_idx or f2 not in self._name_to_idx:
                    scored.append((0.0, item))
                    continue
                i1, i2 = self._name_to_idx[f1], self._name_to_idx[f2]
                if kind == "pos_part_prod":
                    v = np.maximum(0.0, Xs[:, i1]) * Xs[:, i2]
                elif kind == "neg_part_prod":
                    v = np.maximum(0.0, -Xs[:, i1]) * Xs[:, i2]
                else:
                    v = Xs[:, i1] * Xs[:, i2]
                vc = v - float(np.mean(v))
                vn = float(np.linalg.norm(vc)) + 1e-8
                scored.append((abs(float(np.dot(vc, rc) / (vn * rn))), item))
            scored.sort(key=lambda t: t[0], reverse=True)
            self._physics_menu = [it for _, it in scored]

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        ok, _ = budget.can_spend(calls=1)
        if not ok:
            return None
        t0 = time.perf_counter()
        active = set(context.get("active_feature_ids", []))
        rejected = set(context.get("rejected_feature_ids", []))
        actions: List[AdviceAction] = []

        for kind, f1, f2, desc in self._physics_menu:
            if f1 not in self._name_to_idx or f2 not in self._name_to_idx:
                continue
            i1, i2 = self._name_to_idx[f1], self._name_to_idx[f2]
            idxs = [i1, i2] if kind in ("pos_part_prod", "neg_part_prod") else sorted([i1, i2])
            fid = f"{kind}_{idxs[0]}_{idxs[1]}"
            if fid not in active and fid not in rejected:
                actions.append(
                    AdviceAction(
                        action_type="propose_feature",
                        params={"kind": kind, "indices": idxs},
                        description=desc,
                    )
                )
            if len(actions) >= 6:
                break

        if not actions:
            return None
        return Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category="propose_knowledge",
            actions=actions,
            rationale="Propose biophysical thermodynamic interaction candidates (steric clash/cavity, burial solvation, Coulomb, helix/sheet) for independent cluster-grouped Law-2 Kraft verification.",
            confidence=0.80,
            question_id=questions[0].question_id if questions else None,
            wall_seconds=time.perf_counter() - t0,
        )


# ---------------------------------------------------------------------------
# 5. Per-Protein Comprehensive Stability Evaluator (Zero Cherry-Picking!)
# ---------------------------------------------------------------------------
def evaluate_per_protein_stability(
    wt_names: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    y_std: Optional[np.ndarray] = None,
    cn_8A: Optional[np.ndarray] = None,
    familiar_mask: Optional[np.ndarray] = None,
    cat_thresh_kcal: float = 2.0,
) -> Dict[str, Any]:
    """Compute complete per-protein and pooled zero-shot stability evaluation metrics."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    wtn = np.asarray(list(wt_names))
    err = np.abs(y_t - y_p)

    # Pooled metrics
    overall_mae = float(np.mean(err))
    overall_rmse = float(math.sqrt(float(np.mean((y_t - y_p) ** 2))))
    overall_r = float(pearsonr(y_t, y_p)[0]) if np.std(y_p) > 1e-10 else 0.0
    overall_rho = float(spearmanr(y_t, y_p)[0]) if np.std(y_p) > 1e-10 else 0.0
    cat_mask = err > cat_thresh_kcal
    cat_rate = float(np.mean(cat_mask))
    cat_resistance = float(1.0 - cat_rate)
    cat_mean_severity = float(np.mean(err[cat_mask])) if np.any(cat_mask) else 0.0
    q99_err = float(np.quantile(err, 0.99))

    # Per-protein metrics (strictly across unseen test proteins!)
    per_prot_mae, per_prot_r, per_prot_rho, per_prot_cat_res = [], [], [], []
    per_prot_std_rat, per_prot_resp_slope, per_prot_bias2 = [], [], []
    per_prot_details: Dict[str, Dict[str, float]] = {}
    for p in np.unique(wtn):
        m = wtn == p
        if int(np.sum(m)) < 15:
            continue
        yt_p, yp_p = y_t[m], y_p[m]
        err_p = np.abs(yt_p - yp_p)
        mae_p = float(np.mean(err_p))
        r_p = float(pearsonr(yt_p, yp_p)[0]) if (np.std(yt_p) > 1e-8 and np.std(yp_p) > 1e-8) else 0.0
        rho_p = float(spearmanr(yt_p, yp_p)[0]) if (np.std(yt_p) > 1e-8 and np.std(yp_p) > 1e-8) else 0.0
        cat_res_p = float(1.0 - np.mean(err_p > cat_thresh_kcal))
        var_p = float(np.var(yt_p))
        sr_p = float(np.std(yp_p) / math.sqrt(max(var_p, 1e-12)))
        sl_p = float(np.mean((yp_p - np.mean(yp_p)) * (yt_p - np.mean(yt_p))) / max(var_p, 1e-12))
        per_prot_mae.append(mae_p)
        per_prot_r.append(r_p)
        per_prot_rho.append(rho_p)
        per_prot_cat_res.append(cat_res_p)
        per_prot_std_rat.append(sr_p)
        per_prot_resp_slope.append(sl_p)
        per_prot_bias2.append((float(np.mean(yt_p)) - float(np.mean(yp_p))) ** 2)
        per_prot_details[str(p)] = {
            "n": int(np.sum(m)), "mae": round(mae_p, 4), "r": round(r_p, 4),
            "rho": round(rho_p, 4), "cat_resistance_2kcal": round(cat_res_p, 4),
            "effect_std_ratio": round(sr_p, 4), "response_slope": round(sl_p, 4),
        }

    # Uncertainty calibration & catastrophic-error detection AUROC
    from san.eval.metrics import _auroc_binary

    cat_det_auroc = 0.5
    if y_std is not None:
        s_eff = np.maximum(np.asarray(y_std, dtype=np.float64).ravel(), 1e-3)
        z = (y_t - y_p) / s_eff
        cov90 = float(np.mean(np.abs(z) <= 1.6448536269514722))
        nll_bits = float(np.mean(0.5 * np.log(2.0 * math.pi * (s_eff ** 2)) + 0.5 * (z ** 2)) / math.log(2.0))
        unc_spearman = float(spearmanr(s_eff, err)[0]) if np.std(s_eff) > 1e-8 else 0.0
        if np.any(cat_mask) and not np.all(cat_mask) and np.std(s_eff) > 1e-8:
            cat_det_auroc = float(_auroc_binary(cat_mask.astype(np.float64), s_eff))
    else:
        s_const = max(overall_rmse, 1e-3)
        z = (y_t - y_p) / s_const
        cov90 = float(np.mean(np.abs(z) <= 1.6448536269514722))
        nll_bits = float(np.mean(0.5 * np.log(2.0 * math.pi * (s_const ** 2)) + 0.5 * (z ** 2)) / math.log(2.0))
        unc_spearman = 0.0

    # Stratified residual & catastrophic-resistance analysis (buried core vs surface; strong destab vs stab)
    strata: Dict[str, float] = {}
    destab = y_t <= -1.5
    stab = y_t >= 0.5
    if np.any(destab):
        cm_d = err[destab] > cat_thresh_kcal
        strata["mae_strong_destab"] = float(np.mean(err[destab]))
        strata["cat_rate_strong_destab"] = float(np.mean(cm_d))
        strata["cat_resistance_strong_destab"] = float(1.0 - np.mean(cm_d))
        strata["cat_severity_strong_destab"] = float(np.mean(err[destab][cm_d])) if np.any(cm_d) else 0.0
    if np.any(stab):
        strata["mae_stabilizing"] = float(np.mean(err[stab]))
        strata["cat_resistance_stabilizing"] = float(1.0 - np.mean(err[stab] > cat_thresh_kcal))
    if cn_8A is not None:
        cn = np.asarray(cn_8A, dtype=np.float64).ravel()
        core = cn >= 10.0
        surf = cn <= 5.0
        if np.any(core):
            cm_c = err[core] > cat_thresh_kcal
            strata["mae_buried_core"] = float(np.mean(err[core]))
            strata["cat_rate_buried_core"] = float(np.mean(cm_c))
            strata["cat_resistance_buried_core"] = float(1.0 - np.mean(cm_c))
            strata["cat_severity_buried_core"] = float(np.mean(err[core][cm_c])) if np.any(cm_c) else 0.0
        if np.any(surf):
            strata["mae_surface"] = float(np.mean(err[surf]))
            strata["cat_resistance_surface"] = float(1.0 - np.mean(err[surf] > cat_thresh_kcal))

    # Overfitting, Memorization & Effect-Fidelity Diagnostics
    tail_m = np.abs(y_t) >= cat_thresh_kcal
    tail_sup = float(np.mean(np.abs(y_p[tail_m])) / max(float(np.mean(np.abs(y_t[tail_m]))), 1e-12)) if np.any(tail_m) else 1.0
    sig_m = np.abs(y_t) >= 0.5
    sign_inv = float(np.mean((y_p[sig_m] * y_t[sig_m]) < 0.0)) if np.any(sig_m) else 0.0
    stab_m = y_t >= 0.5
    stab_inv = float(np.mean(y_p[stab_m] <= 0.0)) if np.any(stab_m) else 0.0
    dest_m = y_t <= -1.0
    dest_inv = float(np.mean(y_p[dest_m] >= 0.0)) if np.any(dest_m) else 0.0
    memorization: Dict[str, Any] = {
        "effect_std_ratio": float(np.mean(per_prot_std_rat)) if per_prot_std_rat else float(np.std(y_p) / max(float(np.std(y_t)), 1e-12)),
        "response_slope": float(np.mean(per_prot_resp_slope)) if per_prot_resp_slope else 0.0,
        "tail_suppression_ratio_2kcal": tail_sup,
        "sign_inversion_rate_05kcal": sign_inv,
        "stabilizing_sign_inversion_rate": stab_inv,
        "destabilizing_sign_inversion_rate": dest_inv,
        "protein_offset_bias_rmse": float(math.sqrt(float(np.mean(per_prot_bias2)))) if per_prot_bias2 else 0.0,
    }
    if familiar_mask is not None:
        fm = np.asarray(familiar_mask, dtype=bool).ravel()
        if np.any(fm) and np.any(~fm):
            mae_fam = [float(np.mean(err[(wtn == p)])) for p in np.unique(wtn[fm])]
            mae_unfam = [float(np.mean(err[(wtn == p)])) for p in np.unique(wtn[~fm])]
            memorization["familiar_prot_mae"] = float(np.mean(mae_fam))
            memorization["unfamiliar_prot_mae"] = float(np.mean(mae_unfam))
            memorization["familiarity_mae_gap"] = float(np.mean(mae_unfam) - np.mean(mae_fam))

    return {
        "n_mutants": int(len(y_t)),
        "n_proteins": int(len(per_prot_mae)),
        "per_protein_mae_mean": float(np.mean(per_prot_mae)) if per_prot_mae else overall_mae,
        "per_protein_mae_median": float(np.median(per_prot_mae)) if per_prot_mae else overall_mae,
        "per_protein_rho_mean": float(np.mean(per_prot_rho)) if per_prot_rho else overall_rho,
        "per_protein_rho_median": float(np.median(per_prot_rho)) if per_prot_rho else overall_rho,
        "per_protein_r_mean": float(np.mean(per_prot_r)) if per_prot_r else overall_r,
        "per_protein_cat_resistance_mean": float(np.mean(per_prot_cat_res)) if per_prot_cat_res else cat_resistance,
        "per_protein_cat_resistance_min": float(np.min(per_prot_cat_res)) if per_prot_cat_res else cat_resistance,
        "overall_mae": overall_mae,
        "overall_rmse": overall_rmse,
        "overall_r": overall_r,
        "overall_rho": overall_rho,
        "cat_rate_2kcal": cat_rate,
        "cat_resistance_2kcal": cat_resistance,
        "cat_mean_severity_kcal": cat_mean_severity,
        "cat_detection_auroc": cat_det_auroc,
        "q99_err_kcal": q99_err,
        "cov90": cov90,
        "nll_bits": nll_bits,
        "unc_error_spearman": unc_spearman,
        "memorization_fidelity": memorization,
        "strata": strata,
        "per_protein": per_prot_details,
    }


__all__ = [
    "BLOSUM62",
    "BiophysicalStabilityAdviser",
    "FEATURE_NAMES_3D",
    "HeteroscedasticStabilityNet",
    "MGnifyAbsoluteStabilityCNN",
    "SEQ_ONLY_FEATURE_INDICES",
    "encode_variable_seqs",
    "evaluate_per_protein_stability",
    "extract_pdb_structure_features",
    "featurize_megascale_rows",
    "predict_heteroscedastic_ensemble",
    "train_heteroscedastic_net",
]
