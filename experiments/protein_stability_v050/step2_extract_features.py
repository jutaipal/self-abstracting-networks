#!/usr/bin/env python3
"""Step 2: WT-Identity-Free 3D Structural Biophysics + ESM-2 650M Feature Extraction.

Extracts strictly WT-identity-free site context `ctx(i)` and per-site amino-acid state
features `state(i, a)` across all 298 MegaScale WT proteins (271,231 single mutations),
plus separated proteolysis assay-nuisance features `X_nuis` for NuisanceFactorizedModel.

All data-dependent scalers / PCA projections are fit STRICTLY on the `train` split only.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from Bio.Align import substitution_matrices
from Bio.PDB import PDBParser
from transformers import AutoTokenizer, EsmForMaskedLM

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
PDB_DIR = DATA_DIR / "megascale_pdbs" / "AlphaFold_model_PDBs"
REPO_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/hasa-v050-protein-stability")
OUT_DIR = REPO_DIR / "results" / "protein_stability_v050"

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA20)}
AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

# Standard published amino-acid physicochemical scales (indexed by AA20)
# Kyte & Doolittle (1982) hydropathy
KD_HYDRO = np.array([1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                     1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3], dtype=np.float64)
# Wimley-White (1996) whole-residue octanol transfer free energy (kcal/mol, favorable burial = negative)
WW_OCT = np.array([0.50, -0.02, 3.64, 3.63, -1.71, 1.15, 0.11, -1.12, 2.80, -1.25,
                   -0.67, 0.85, 0.14, 0.77, 1.81, 0.46, 0.25, -0.46, -2.09, -0.71], dtype=np.float64)
# Zamyatnin (1972) amino-acid residue volume (A^3, normalized /100)
VOLUME = np.array([88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7,
                   162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6], dtype=np.float64) / 100.0
# Formal net charge at pH 7.4
CHARGE = np.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0,
                   0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
# Grantham (1974) polarity (normalized /10)
POLARITY = np.array([8.1, 5.5, 13.0, 12.3, 5.2, 9.0, 10.4, 5.2, 11.3, 4.9,
                     5.7, 11.6, 8.0, 10.5, 10.5, 9.2, 8.6, 5.9, 5.4, 6.2], dtype=np.float64) / 10.0
AROMATIC = np.array([1.0 if a in "FWY" else 0.0 for a in AA20], dtype=np.float64)
ALIPHATIC = np.array([1.0 if a in "ILV" else 0.0 for a in AA20], dtype=np.float64)
BETA_BRANCH = np.array([1.0 if a in "ITV" else 0.0 for a in AA20], dtype=np.float64)
HB_DONOR = np.array([0, 1, 0, 0, 0, 0, 1, 0, 3, 0, 0, 2, 0, 2, 5, 1, 1, 0, 1, 1], dtype=np.float64)
HB_ACC = np.array([0, 0, 4, 4, 0, 0, 1, 0, 0, 0, 0, 2, 0, 2, 0, 2, 2, 0, 0, 1], dtype=np.float64)
# Pace & Scholtz (1998) alpha-helix propensity penalty (kcal/mol; Ala=0, Pro=3.16, Gly=1.0)
HELIX_PEN = np.array([0.00, 0.68, 0.69, 0.40, 0.54, 1.00, 0.61, 0.41, 0.26, 0.21,
                      0.24, 0.65, 3.16, 0.39, 0.21, 0.50, 0.66, 0.61, 0.49, 0.53], dtype=np.float64)
# Minor & Kim (1994) beta-sheet propensity (kcal/mol; higher = more favorable in beta sheet)
SHEET_PROP = np.array([0.00, 0.52, -0.94, 0.01, 0.86, -1.20, -0.02, 1.00, 0.27, 0.51,
                       0.72, -0.08, -3.00, 0.23, 0.45, 0.70, 0.83, 0.82, 0.54, 0.96], dtype=np.float64)
IS_PRO = np.array([1.0 if a == "P" else 0.0 for a in AA20], dtype=np.float64)
IS_GLY = np.array([1.0 if a == "G" else 0.0 for a in AA20], dtype=np.float64)
IS_CYS = np.array([1.0 if a == "C" else 0.0 for a in AA20], dtype=np.float64)

AA_PHYS_MAT = np.column_stack([
    KD_HYDRO / 4.5,
    WW_OCT / 3.6,
    VOLUME,
    CHARGE,
    POLARITY,
    AROMATIC,
    ALIPHATIC,
    BETA_BRANCH,
    HB_DONOR / 5.0,
    HB_ACC / 4.0,
    HELIX_PEN / 3.16,
    SHEET_PROP / 3.0,
    IS_PRO,
    IS_GLY,
    IS_CYS,
])  # (20, 15)

AA_PHYS_NAMES = [
    "kd_hydro", "ww_oct", "volume", "charge", "polarity",
    "aromatic", "aliphatic", "beta_branch", "hb_donor", "hb_acc",
    "helix_pen", "sheet_prop", "is_pro", "is_gly", "is_cys",
]

# Miyazawa-Jernigan (1996) Table 3 contact energy matrix (e_ij in RT units; lower = more favorable!)
# Canonical order: C M F I L V W Y A G T S N Q D E H R K P
_MJ_ORDER = "CMFILVWYAGTSNQDEHRKP"
_MJ_UPPER = [
    [-5.44,-4.99,-5.80,-5.50,-5.83,-4.96,-4.95,-4.16,-3.57,-3.16,-3.11,-2.86,-2.59,-2.85,-2.41,-2.27,-3.60,-2.57,-1.95,-3.07],
    [-5.46,-6.56,-6.02,-6.41,-5.32,-5.55,-4.91,-3.94,-3.39,-3.51,-3.03,-2.95,-3.30,-2.57,-2.89,-3.98,-3.12,-2.48,-3.45],
    [-7.26,-6.84,-7.28,-6.29,-6.16,-5.66,-4.81,-4.13,-4.28,-4.02,-3.75,-4.10,-3.48,-3.56,-4.77,-3.98,-3.36,-4.25],
    [-6.54,-7.04,-6.05,-5.78,-5.25,-4.58,-3.78,-4.03,-3.52,-3.24,-3.67,-3.17,-3.27,-4.14,-3.63,-3.01,-3.76],
    [-7.37,-6.48,-6.14,-5.67,-4.91,-4.16,-4.34,-3.92,-3.74,-4.04,-3.40,-3.59,-4.54,-4.03,-3.37,-4.20],
    [-5.52,-5.18,-4.62,-4.04,-3.38,-3.46,-3.05,-2.83,-3.07,-2.48,-2.67,-3.58,-3.07,-2.49,-3.32],
    [-5.06,-4.66,-3.82,-3.42,-3.22,-2.99,-3.07,-3.11,-2.84,-2.99,-3.98,-3.41,-2.69,-3.73],
    [-4.17,-3.36,-3.01,-3.01,-2.78,-2.76,-2.97,-2.76,-2.79,-3.52,-3.16,-2.60,-3.19],
    [-2.72,-2.31,-2.32,-2.01,-1.84,-1.89,-1.70,-1.51,-2.41,-1.83,-1.31,-2.03],
    [-2.24,-2.08,-1.82,-1.74,-1.66,-1.59,-1.22,-2.15,-1.72,-1.15,-1.87],
    [-2.12,-1.96,-1.88,-1.90,-1.80,-1.74,-2.42,-1.90,-1.31,-1.90],
    [-1.67,-1.58,-1.49,-1.63,-1.48,-2.11,-1.62,-1.05,-1.57],
    [-1.68,-1.71,-1.68,-1.51,-2.08,-1.64,-1.21,-1.53],
    [-1.54,-1.46,-1.42,-1.98,-1.80,-1.29,-1.73],
    [-1.21,-1.02,-2.32,-2.29,-1.68,-1.33],
    [-0.91,-2.15,-2.27,-1.80,-1.26],
    [-3.05,-2.16,-1.35,-2.25],
    [-1.55,-0.59,-1.70],
    [-0.12,-0.97],
    [-1.75],
]


def build_mj_matrix() -> np.ndarray:
    m_raw = np.zeros((20, 20), dtype=np.float64)
    for i, row in enumerate(_MJ_UPPER):
        for off, val in enumerate(row):
            j = i + off
            m_raw[i, j] = m_raw[j, i] = val
    # Reorder into canonical AA20 order
    mj = np.zeros((20, 20), dtype=np.float64)
    for i, ai in enumerate(_MJ_ORDER):
        for j, aj in enumerate(_MJ_ORDER):
            mj[AA_TO_IDX[ai], AA_TO_IDX[aj]] = m_raw[i, j]
    return mj


MJ_MAT = build_mj_matrix()


def build_blosum62_matrix() -> np.ndarray:
    b = substitution_matrices.load("BLOSUM62")
    mat = np.zeros((20, 20), dtype=np.float64)
    for i, ai in enumerate(AA20):
        for j, aj in enumerate(AA20):
            mat[i, j] = float(b[ai, aj])
    return mat


BLOSUM62_MAT = build_blosum62_matrix()


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-8:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return math.atan2(y, x)


def extract_pdb_3d_features(wt_name: str, wt_seq: str) -> Tuple[np.ndarray, np.ndarray]:
    """Extract strictly WT-identity-free 3D site context (L, 26) and MJ contact energies (L, 20)."""
    parser = PDBParser(QUIET=True)
    pdb_path = PDB_DIR / wt_name
    if not pdb_path.exists():
        pdb_path = PDB_DIR / f"{wt_name}.pdb"
    struct = parser.get_structure("p", str(pdb_path))
    chain = next(struct[0].get_chains())
    residues = [r for r in chain.get_residues() if r.id[0] == " "]
    L = len(wt_seq)
    assert len(residues) == L, f"PDB length {len(residues)} != WT seq length {L} for {wt_name}"

    N_xyz = np.zeros((L, 3), dtype=np.float64)
    CA_xyz = np.zeros((L, 3), dtype=np.float64)
    C_xyz = np.zeros((L, 3), dtype=np.float64)
    vCB_xyz = np.zeros((L, 3), dtype=np.float64)  # Virtual CB from backbone ONLY (100% WT-identity-free!)
    plddt = np.zeros(L, dtype=np.float64)
    seq_idx = np.array([AA_TO_IDX[c] for c in wt_seq], dtype=np.int64)

    for i, r in enumerate(residues):
        n_c = r["N"].get_coord().astype(np.float64)
        ca_c = r["CA"].get_coord().astype(np.float64)
        c_c = r["C"].get_coord().astype(np.float64)
        N_xyz[i], CA_xyz[i], C_xyz[i] = n_c, ca_c, c_c
        plddt[i] = float(r["CA"].get_bfactor()) / 100.0
        # Standard tetrahedral virtual C-beta reconstruction from backbone N, CA, C (strictly WT-free!)
        b = ca_c - n_c
        c_v = c_c - ca_c
        a = np.cross(b, c_v)
        vCB_xyz[i] = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c_v + ca_c

    # Pairwise distances between virtual CB positions
    diff = vCB_xyz[:, None, :] - vCB_xyz[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))  # (L, L)
    np.fill_diagonal(dist, 1e9)  # Strictly exclude self (j != i)!

    cn6 = np.sum(dist < 6.0, axis=1).astype(np.float64)
    cn8 = np.sum(dist < 8.0, axis=1).astype(np.float64)
    cn10 = np.sum(dist < 10.0, axis=1).astype(np.float64)
    cn12 = np.sum(dist < 12.0, axis=1).astype(np.float64)
    wcn = np.sum(1.0 / (dist ** 2 + 1.0), axis=1)

    # Half-Sphere Exposure along virtual CA -> vCB vector within 12 A (strictly j != i)
    cb_dir = vCB_xyz - CA_xyz
    cb_dir = cb_dir / np.maximum(np.linalg.norm(cb_dir, axis=1, keepdims=True), 1e-8)
    hse_up = np.zeros(L, dtype=np.float64)
    hse_down = np.zeros(L, dtype=np.float64)
    for i in range(L):
        nbrs = np.where(dist[i] < 12.0)[0]
        if len(nbrs) > 0:
            vecs = CA_xyz[nbrs] - CA_xyz[i]
            dots = vecs @ cb_dir[i]
            hse_up[i] = float(np.sum(dots >= 0.0))
            hse_down[i] = float(np.sum(dots < 0.0))
    hse_frac_up = hse_up / np.maximum(hse_up + hse_down, 1.0)

    # Burial depth relative to centroid / radius of gyration
    cm = np.mean(CA_xyz, axis=0)
    r_cm = np.linalg.norm(CA_xyz - cm[None, :], axis=1)
    rg = max(float(np.sqrt(np.mean(r_cm ** 2))), 1.0)
    burial_depth = r_cm / rg

    # Local 8 A pLDDT and neighbor physicochemical microenvironment (strictly j != i!)
    plddt_loc8 = np.zeros(L, dtype=np.float64)
    nbr_hydro = np.zeros(L, dtype=np.float64)
    nbr_vol = np.zeros(L, dtype=np.float64)
    nbr_chg_net = np.zeros(L, dtype=np.float64)
    nbr_chg_abs = np.zeros(L, dtype=np.float64)
    nbr_polar = np.zeros(L, dtype=np.float64)
    nbr_arom = np.zeros(L, dtype=np.float64)
    nbr_pg = np.zeros(L, dtype=np.float64)
    nbr_cys = np.zeros(L, dtype=np.float64)
    mj_energy = np.zeros((L, 20), dtype=np.float64)  # E_MJ(i, a) for all 20 AAs!

    for i in range(L):
        nbr8 = np.where(dist[i] < 8.0)[0]
        if len(nbr8) > 0:
            plddt_loc8[i] = float(np.mean(plddt[nbr8]))
            n_aas = seq_idx[nbr8]
            nbr_hydro[i] = float(np.mean(KD_HYDRO[n_aas])) / 4.5
            nbr_vol[i] = float(np.mean(VOLUME[n_aas]))
            nbr_chg_net[i] = float(np.sum(CHARGE[n_aas]))
            nbr_chg_abs[i] = float(np.mean(np.abs(CHARGE[n_aas]) > 0.5))
            nbr_polar[i] = float(np.mean(POLARITY[n_aas]))
            nbr_arom[i] = float(np.mean(AROMATIC[n_aas]))
            nbr_pg[i] = float(np.mean((IS_PRO[n_aas] + IS_GLY[n_aas]) > 0.5))
            # Distance-weighted Miyazawa-Jernigan contact energy (negative = stabilizing, so negate to stability +!)
            # Note: MegaScale ddG_ML > 0 means STABILIZING (mut dG - wt dG > 0)!
            # Since MJ_MAT is energy (more negative = more stable), -MJ_MAT is stability contribution!
            w_d = 1.0 / (1.0 + np.exp((dist[i, nbr8] - 6.5) / 1.0))  # smooth contact weight
            mj_energy[i] = -(MJ_MAT[:, n_aas] @ w_d)
        else:
            plddt_loc8[i] = plddt[i]
        nbr65 = np.where(dist[i] < 6.5)[0]
        if len(nbr65) > 0:
            nbr_cys[i] = float(np.sum(IS_CYS[seq_idx[nbr65]]))

    # Backbone Ramachandran dihedrals & smooth geometry-based secondary structure
    phi = np.zeros(L, dtype=np.float64)
    psi = np.zeros(L, dtype=np.float64)
    for i in range(L):
        if i > 0:
            phi[i] = _dihedral(C_xyz[i - 1], N_xyz[i], CA_xyz[i], C_xyz[i])
        if i < L - 1:
            psi[i] = _dihedral(N_xyz[i], CA_xyz[i], C_xyz[i], N_xyz[i + 1])
    phi_deg = np.degrees(phi)
    psi_deg = np.degrees(psi)
    is_helix = ((phi_deg > -100) & (phi_deg < -30) & (psi_deg > -75) & (psi_deg < -10)).astype(np.float64)
    is_sheet = ((phi_deg > -170) & (phi_deg < -70) & ((psi_deg > 80) | (psi_deg < -150))).astype(np.float64)
    is_coil = np.maximum(0.0, 1.0 - np.maximum(is_helix, is_sheet))

    pos_arr = np.arange(L, dtype=np.float64)
    rel_pos = pos_arr / max(L - 1, 1)
    term_dist = np.minimum(pos_arr, (L - 1) - pos_arr) / 10.0
    term_dist = np.clip(term_dist, 0.0, 1.0)
    seq_len_norm = np.full(L, math.log(L / 50.0), dtype=np.float64)

    ctx_3d = np.column_stack([
        cn6 / 6.0, cn8 / 12.0, cn10 / 20.0, cn12 / 30.0, wcn / 10.0,
        hse_up / 15.0, hse_down / 15.0, hse_frac_up,
        burial_depth, plddt, plddt_loc8,
        np.sin(phi), np.cos(phi), np.sin(psi), np.cos(psi),
        is_helix, is_sheet, is_coil,
        rel_pos, term_dist, seq_len_norm,
        nbr_hydro, nbr_vol, nbr_chg_net / 3.0, nbr_chg_abs, nbr_polar,
        nbr_arom, nbr_pg, nbr_cys,
    ])  # (L, 29)
    return ctx_3d, mj_energy


CTX_3D_NAMES = [
    "cn6", "cn8", "cn10", "cn12", "wcn",
    "hse_up", "hse_down", "hse_frac_up",
    "burial_depth", "plddt", "plddt_loc8",
    "sin_phi", "cos_phi", "sin_psi", "cos_psi",
    "ss_helix", "ss_sheet", "ss_coil",
    "rel_pos", "term_dist", "seq_len_norm",
    "nbr_hydro", "nbr_vol", "nbr_chg_net", "nbr_chg_abs", "nbr_polar",
    "nbr_arom", "nbr_pg", "nbr_cys",
]


@torch.no_grad()
def compute_esm2_masked_features(
    wt_seqs: Dict[str, str],
    batch_size: int = 128,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute exact WT-masked ESM-2 650M log-probs (L, 20), masked hidden states (L, 1280),
    and unmasked WT mean embeddings (1280,) on CUDA FP16."""
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(
        "facebook/esm2_t33_650M_UR50D", local_files_only=True, torch_dtype=torch.float16
    ).cuda().eval()

    aa_tok_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA20], device="cuda", dtype=torch.long)
    mask_id = tok.mask_token_id

    # 1. Unmasked WT sequence mean embeddings (fast single pass)
    wt_names = sorted(wt_seqs.keys())
    wt_mean_emb: Dict[str, np.ndarray] = {}
    for st in range(0, len(wt_names), 64):
        chunk = wt_names[st : st + 64]
        seqs = [wt_seqs[w] for w in chunk]
        enc = tok(seqs, return_tensors="pt", padding=True).to("cuda")
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[-1].float()  # (B, T, 1280)
        for bi, w in enumerate(chunk):
            L = len(wt_seqs[w])
            wt_mean_emb[w] = h[bi, 1 : L + 1, :].mean(dim=0).cpu().numpy().astype(np.float32)

    # 2. Exact per-position WT-masked marginal log-probs & masked hidden states
    # Group proteins by length bucket for minimal padding overhead
    masked_logp: Dict[str, np.ndarray] = {}
    masked_hid: Dict[str, np.ndarray] = {}

    # Build flat list of (wt_name, pos_0idx) sorted by seq length
    jobs: List[Tuple[int, str, int]] = []
    for w in wt_names:
        L = len(wt_seqs[w])
        masked_logp[w] = np.zeros((L, 20), dtype=np.float32)
        masked_hid[w] = np.zeros((L, 1280), dtype=np.float32)
        for p in range(L):
            jobs.append((L, w, p))
    jobs.sort()

    # Pre-tokenize each WT once
    wt_tok_ids = {w: tok(wt_seqs[w], return_tensors="pt")["input_ids"][0] for w in wt_names}
    pad_id = tok.pad_token_id

    total = len(jobs)
    for st in range(0, total, batch_size):
        batch = jobs[st : st + batch_size]
        max_t = max(wt_tok_ids[w].shape[0] for _, w, _ in batch)
        input_ids = torch.full((len(batch), max_t), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_t), dtype=torch.long)
        pos_tensor = torch.zeros(len(batch), dtype=torch.long)
        for bi, (_, w, p) in enumerate(batch):
            ids = wt_tok_ids[w]
            T = ids.shape[0]
            input_ids[bi, :T] = ids
            input_ids[bi, p + 1] = mask_id  # +1 for BOS token
            attn_mask[bi, :T] = 1
            pos_tensor[bi] = p + 1

        input_ids = input_ids.cuda(non_blocking=True)
        attn_mask = attn_mask.cuda(non_blocking=True)
        out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        b_idx = torch.arange(len(batch), device="cuda")
        pos_gpu = pos_tensor.cuda(non_blocking=True)
        logits_pos = out.logits[b_idx, pos_gpu, :].float()  # (B, V)
        # Log-softmax strictly over the 20 canonical amino acids
        aa_logits = logits_pos[:, aa_tok_ids]  # (B, 20)
        aa_logp = torch.log_softmax(aa_logits, dim=-1).cpu().numpy().astype(np.float32)
        h_pos = out.hidden_states[-1][b_idx, pos_gpu, :].float().cpu().numpy().astype(np.float32)

        for bi, (_, w, p) in enumerate(batch):
            masked_logp[w][p] = aa_logp[bi]
            masked_hid[w][p] = h_pos[bi]

        if (st // batch_size) % 30 == 0:
            print(f"  ESM-2 masked pass: {min(st + batch_size, total):,}/{total:,} sites ({time.perf_counter() - t0:.1f}s)")

    print(f"Completed ESM-2 650M masked pass for {len(wt_names)} proteins ({total:,} sites) in {time.perf_counter() - t0:.1f}s")
    return masked_logp, masked_hid, wt_mean_emb


def main() -> None:
    t0 = time.perf_counter()
    with open(OUT_DIR / "split_manifest.json") as f:
        manifest = json.load(f)
    df = pd.read_parquet(OUT_DIR / "megascale_strict_splits.parquet")
    wt_meta = manifest["wt_metadata"]
    wt_seqs = {w: str(info["wt_seq"]) for w, info in wt_meta.items()}

    # 1. Extract 3D AlphaFold structural biophysics for all 298 WTs
    print("Extracting 3D AlphaFold PDB structural biophysics for 298 WT proteins...")
    pdb_ctx: Dict[str, np.ndarray] = {}
    pdb_mj: Dict[str, np.ndarray] = {}
    for w in sorted(wt_seqs.keys()):
        c3d, mj = extract_pdb_3d_features(w, wt_seqs[w])
        pdb_ctx[w] = c3d
        pdb_mj[w] = mj
    print(f"Extracted 3D PDB features in {time.perf_counter() - t0:.2f}s")

    # 2. Extract exact WT-masked ESM-2 650M features on RTX 3060 GPU
    masked_logp, masked_hid, wt_mean_emb = compute_esm2_masked_features(wt_seqs, batch_size=128)

    # 3. Fit 8-dim PCA on masked ESM-2 hidden states STRICTLY on TRAIN split sites only!
    train_h_blocks = [masked_hid[w] for w in sorted(wt_seqs.keys()) if wt_meta[w]["strict_split"] == "train"]
    H_tr = np.vstack(train_h_blocks).astype(np.float64)
    h_mean = H_tr.mean(axis=0)
    H_tr_c = H_tr - h_mean[None, :]
    # Fast randomized/SVD PCA via covariance eigendecomposition
    cov = (H_tr_c.T @ H_tr_c) / max(len(H_tr_c) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    top8 = eigvecs[:, -8:][:, ::-1]  # (1280, 8)
    top8_std = np.sqrt(np.maximum(eigvals[-8:][::-1], 1e-8))
    print(f"Train-only ESM-2 masked hidden PCA top-8 variance ratio: {float(np.sum(eigvals[-8:]) / np.sum(eigvals)):.4f}")

    # Save frozen PCA + WT mean embeddings for reuse on Domainome & MGnify
    np.savez_compressed(
        OUT_DIR / "esm2_train_pca_and_wt_embs.npz",
        h_mean=h_mean.astype(np.float32),
        pca_vecs=top8.astype(np.float32),
        pca_std=top8_std.astype(np.float32),
        wt_names=np.array(sorted(wt_seqs.keys())),
        wt_mean_embs=np.vstack([wt_mean_emb[w] for w in sorted(wt_seqs.keys())]),
    )

    # 4. Assemble per-site ESM-2 masked context & state tensors for all 298 WTs
    esm_ctx: Dict[str, np.ndarray] = {}
    esm_state_logp: Dict[str, np.ndarray] = {}
    esm_state_rankz: Dict[str, np.ndarray] = {}
    esm_state_prob: Dict[str, np.ndarray] = {}

    for w in sorted(wt_seqs.keys()):
        lp = masked_logp[w].astype(np.float64)  # (L, 20)
        p = np.exp(lp)
        ent = -np.sum(p * lp, axis=1) / math.log(20.0)
        max_p = np.max(p, axis=1)
        exp_hydro = (p @ KD_HYDRO) / 4.5
        exp_vol = p @ VOLUME
        exp_chg = p @ CHARGE
        p_pro = p[:, AA_TO_IDX["P"]]
        p_gly = p[:, AA_TO_IDX["G"]]
        pcs = ((masked_hid[w].astype(np.float64) - h_mean[None, :]) @ top8) / top8_std[None, :]
        L = len(wt_seqs[w])
        pos_arr = np.arange(L, dtype=np.float64)
        rel_pos = pos_arr / max(L - 1, 1)
        term_dist = np.clip(np.minimum(pos_arr, (L - 1) - pos_arr) / 10.0, 0.0, 1.0)
        seq_len_norm = np.full(L, math.log(L / 50.0), dtype=np.float64)

        esm_ctx[w] = np.column_stack([
            ent, max_p, exp_hydro, exp_vol, exp_chg, p_pro, p_gly,
            rel_pos, term_dist, seq_len_norm,
            pcs,
        ])  # (L, 18) — 100% sequence-only & WT-identity-free!

        lp_mu = lp.mean(axis=1, keepdims=True)
        lp_sd = np.maximum(lp.std(axis=1, keepdims=True), 0.1)
        esm_state_logp[w] = lp
        esm_state_rankz[w] = (lp - lp_mu) / lp_sd
        esm_state_prob[w] = p

    ESM_CTX_NAMES = [
        "esm_entropy", "esm_max_p", "esm_exp_hydro", "esm_exp_vol", "esm_exp_chg",
        "esm_p_pro", "esm_p_gly", "seq_rel_pos", "seq_term_dist", "seq_len_norm",
        *[f"esm_hid_pc{k+1}" for k in range(8)],
    ]

    # 5. Materialize aligned per-mutation tensors for all 271,231 mutations
    N = len(df)
    d_ctx_full = len(CTX_3D_NAMES) + len(ESM_CTX_NAMES)  # 29 + 18 = 47
    d_ctx_seq = len(ESM_CTX_NAMES)                       # 18
    d_state_full = 15 + 4 + 3                            # 22
    d_state_seq = 15 + 2 + 3                             # 20

    ctx_full = np.zeros((N, d_ctx_full), dtype=np.float32)
    ctx_seq = np.zeros((N, d_ctx_seq), dtype=np.float32)
    state_a_full = np.zeros((N, d_state_full), dtype=np.float32)
    state_b_full = np.zeros((N, d_state_full), dtype=np.float32)
    state_a_seq = np.zeros((N, d_state_seq), dtype=np.float32)
    state_b_seq = np.zeros((N, d_state_seq), dtype=np.float32)
    X_nuis = np.zeros((N, 12), dtype=np.float32)

    esm2_llr = np.zeros(N, dtype=np.float32)
    blosum_sc = np.zeros(N, dtype=np.float32)
    kd_delta = np.zeros(N, dtype=np.float32)
    mj_delta = np.zeros(N, dtype=np.float32)

    # Index masks for protease cleavage sites
    IS_TRYPSIN = np.array([1.0 if a in "KR" else 0.0 for a in AA20], dtype=np.float64)
    IS_CHYMO = np.array([1.0 if a in "FWYL" else 0.0 for a in AA20], dtype=np.float64)

    # Vectorize per WT protein for speed (<2s total!)
    for w, idx_series in df.groupby("WT_name").groups.items():
        rows = np.asarray(idx_series, dtype=np.int64)
        pos0 = df["pos_1idx"].values[rows] - 1
        ia = np.array([AA_TO_IDX[c] for c in df["wt_aa"].values[rows]], dtype=np.int64)
        ib = np.array([AA_TO_IDX[c] for c in df["mut_aa"].values[rows]], dtype=np.int64)

        c3 = pdb_ctx[w][pos0]     # (m, 29)
        ce = esm_ctx[w][pos0]     # (m, 18)
        ctx_full[rows] = np.hstack([c3, ce]).astype(np.float32)
        ctx_seq[rows] = ce.astype(np.float32)

        # Unpack key site context scalars for site-specific state energies
        hse_up = c3[:, 5]
        nbr_chg_net = c3[:, 23]
        ss_h = c3[:, 15]
        ss_s = c3[:, 16]
        cn8_norm = c3[:, 1]       # cn8 / 12
        plddt_v = c3[:, 9]
        term_d = c3[:, 19]
        exp_hydro_v = ce[:, 2]
        exp_chg_v = ce[:, 4]

        mj_w = pdb_mj[w]          # (L, 20)
        lp_w = esm_state_logp[w]  # (L, 20)
        rz_w = esm_state_rankz[w]
        pr_w = esm_state_prob[w]

        def _build_state_full(aa_idx: np.ndarray) -> np.ndarray:
            phys = AA_PHYS_MAT[aa_idx]  # (m, 15)
            mj_e = mj_w[pos0, aa_idx] / 10.0
            bur_h = hse_up * (KD_HYDRO[aa_idx] / 4.5)
            elec_c = -CHARGE[aa_idx] * nbr_chg_net
            ss_c = ss_h * (-HELIX_PEN[aa_idx] / 3.16) + ss_s * (SHEET_PROP[aa_idx] / 3.0)
            lp_v = lp_w[pos0, aa_idx]
            rz_v = rz_w[pos0, aa_idx]
            pr_v = pr_w[pos0, aa_idx]
            return np.column_stack([phys, mj_e, bur_h, elec_c, ss_c, lp_v, rz_v, pr_v]).astype(np.float32)

        def _build_state_seq(aa_idx: np.ndarray) -> np.ndarray:
            phys = AA_PHYS_MAT[aa_idx]  # (m, 15)
            seq_bur_h = exp_hydro_v * (KD_HYDRO[aa_idx] / 4.5)
            seq_elec = -CHARGE[aa_idx] * exp_chg_v
            lp_v = lp_w[pos0, aa_idx]
            rz_v = rz_w[pos0, aa_idx]
            pr_v = pr_w[pos0, aa_idx]
            return np.column_stack([phys, seq_bur_h, seq_elec, lp_v, rz_v, pr_v]).astype(np.float32)

        state_a_full[rows] = _build_state_full(ia)
        state_b_full[rows] = _build_state_full(ib)
        state_a_seq[rows] = _build_state_seq(ia)
        state_b_seq[rows] = _build_state_seq(ib)

        # Baselines
        esm2_llr[rows] = (lp_w[pos0, ib] - lp_w[pos0, ia]).astype(np.float32)
        blosum_sc[rows] = BLOSUM62_MAT[ia, ib].astype(np.float32)
        kd_delta[rows] = (KD_HYDRO[ib] - KD_HYDRO[ia]).astype(np.float32)
        mj_delta[rows] = (mj_w[pos0, ib] - mj_w[pos0, ia]).astype(np.float32)

        # Proteolysis & surface-display assay nuisance features (for NuisanceFactorizedModel)
        surf_exp = 1.0 / (1.0 + np.maximum(cn8_norm, 0.0) * 2.0)  # high on surface
        low_plddt = np.clip(1.0 - plddt_v, 0.0, 1.0)
        near_term = np.clip(1.0 - term_d, 0.0, 1.0)
        d_kr = IS_TRYPSIN[ib] - IS_TRYPSIN[ia]
        d_fwyl = IS_CHYMO[ib] - IS_CHYMO[ia]
        d_chg = CHARGE[ib] - CHARGE[ia]
        d_hyd = (KD_HYDRO[ib] - KD_HYDRO[ia]) / 4.5
        d_pro = IS_PRO[ib] - IS_PRO[ia]
        d_cys = IS_CYS[ib] - IS_CYS[ia]
        X_nuis[rows] = np.column_stack([
            surf_exp * d_kr,
            surf_exp * d_fwyl,
            low_plddt * d_kr,
            low_plddt * d_fwyl,
            near_term * d_kr,
            near_term * d_fwyl,
            surf_exp * d_chg,
            surf_exp * d_hyd,
            surf_exp * d_pro,
            surf_exp * d_cys,
            near_term * d_hyd,
            low_plddt * d_hyd,
        ]).astype(np.float32)

    STATE_FULL_NAMES = AA_PHYS_NAMES + ["mj_contact", "burial_hydro", "elec_compat", "ss_compat", "esm2_logp", "esm2_rankz", "esm2_prob"]
    STATE_SEQ_NAMES = AA_PHYS_NAMES + ["seq_burial_hydro", "seq_elec_compat", "esm2_logp", "esm2_rankz", "esm2_prob"]
    NUIS_NAMES = [
        "surf_trypsin_KR", "surf_chymo_FWYL", "lowplddt_trypsin_KR", "lowplddt_chymo_FWYL",
        "term_trypsin_KR", "term_chymo_FWYL", "surf_d_charge", "surf_d_hydro",
        "surf_d_pro", "surf_d_cys", "term_d_hydro", "lowplddt_d_hydro",
    ]

    # Quick sanity check on baselines on val_screen (NOT test_locked!)
    m_sc = (df["strict_split"] == "val_screen").values
    y_sc = df["ddG_ML"].values[m_sc]
    from scipy.stats import spearmanr
    print("\nQuick val_screen Spearman check (zero-shot baselines):")
    for nm, arr in [
        ("ESM-2 650M masked LLR", esm2_llr[m_sc]),
        ("3D Miyazawa-Jernigan dE", mj_delta[m_sc]),
        ("BLOSUM62", blosum_sc[m_sc]),
        ("Kyte-Doolittle dHydro", kd_delta[m_sc]),
    ]:
        rho = float(spearmanr(y_sc, arr).statistic)
        print(f"  {nm:28s}: pooled Spearman rho = {rho:.4f}")

    # Verify assay-nuisance correlation with actual MegaScale (deltaG_t - deltaG_c) contrast on TRAIN ONLY!
    m_tr = (df["strict_split"] == "train").values
    dg_diff = (df["deltaG_t"].values - df["deltaG_c"].values)[m_tr]
    fin = np.isfinite(dg_diff)
    r_kr = float(np.corrcoef(dg_diff[fin], X_nuis[m_tr][fin, 0])[0, 1])
    r_fwyl = float(np.corrcoef(dg_diff[fin], X_nuis[m_tr][fin, 1])[0, 1])
    print(f"Train-only trypsin-vs-chymotrypsin contrast check: corr(dGt-dGc, surf_KR)={r_kr:+.4f}, corr(dGt-dGc, surf_FWYL)={r_fwyl:+.4f}")

    np.savez_compressed(
        OUT_DIR / "megascale_features.npz",
        ctx_full=ctx_full,
        ctx_seq=ctx_seq,
        state_a_full=state_a_full,
        state_b_full=state_b_full,
        state_a_seq=state_a_seq,
        state_b_seq=state_b_seq,
        X_nuis=X_nuis,
        esm2_llr=esm2_llr,
        blosum_sc=blosum_sc,
        kd_delta=kd_delta,
        mj_delta=mj_delta,
        ctx_full_names=np.array(CTX_3D_NAMES + ESM_CTX_NAMES),
        ctx_seq_names=np.array(ESM_CTX_NAMES),
        state_full_names=np.array(STATE_FULL_NAMES),
        state_seq_names=np.array(STATE_SEQ_NAMES),
        nuis_names=np.array(NUIS_NAMES),
    )
    print(f"Saved megascale_features.npz in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
