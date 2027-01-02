"""Unified Multi-Scale Biomedical Graph IR & Loaders (`biomed_ir_v8.py`).

Unifies 10 real published biomedical datasets spanning 4 distinct biological scales under a
single anti-leakage graph representation:
  - Scale 1 (Small-Molecule Physical Chemistry): ESOL, FreeSolv, Lipophilicity (5,968 mols)
  - Scale 2 (Clinical Pharmacology, Toxicology & Human Organ ADRs): BBBP, BACE, Tox21_SR-MMP,
            Tox21_NR-AhR, ClinTox_CT_TOX, SIDER_Hepatobiliary (18,816 endpoint measurements)
  - Scale 3 (Macromolecular 3D Protein Folds & Enzymes): TUDataset PROTEINS (1,113 proteins,
            V_max=620) & ENZYMES (600 6-class EC enzymes, V_max=126) in O(E) Sparse GPU IR
  - Scale 4 (Human Systems-Biology Interactome): BioSNAP Human PPI (21,557 genes, 342,353 edges)
            with strict train/val_confirm/test edge-disjoint splitting (zero test-edge leakage!)
"""
from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp_sparse
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

_THIS_DIR = Path(__file__).resolve().parent
_DATA_DIR = _THIS_DIR / "data"
_V7_DIR = _THIS_DIR.parent / "self_abstracting_lang_v7"
_V6_DIR = _THIS_DIR.parent / "self_abstracting_lang_v6"
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V7_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mol_lang_v5 import compute_apsp_topological_channels_gpu
from mol_lang_v6 import _is_acidic_or_carbonyl_o, _is_basic_amine_n


# ==============================================================================
# 1. Scales 1 & 2: Unified Raw-SMILES Molecular Endpoint Loader (Zero Descriptors!)
# ==============================================================================
BIOMED_MOL_SPECS: Dict[str, Dict[str, str]] = {
    # Scale 1: Physical Chemistry (Source Macro-Library — ZERO clinical/tox labels!)
    "ESOL": {"file": "esol_delaney.csv", "smiles_col": "smiles", "target_col": "measured log solubility in mols per litre", "task": "reg"},
    "FreeSolv": {"file": "freesolv_sampl.csv", "smiles_col": "smiles", "target_col": "expt", "task": "reg"},
    "Lipophilicity": {"file": "lipophilicity.csv", "smiles_col": "smiles", "target_col": "exp", "task": "reg"},
    # Scale 2: Clinical Pharmacology, Cellular Toxicology & Organ-System ADRs
    "BBBP": {"file": "bbbp.csv", "smiles_col": "smiles", "target_col": "p_np", "task": "bin"},
    "BACE": {"file": "bace.csv", "smiles_col": "mol", "target_col": "Class", "task": "bin"},
    "Tox21_SR-MMP": {"file": "tox21.csv", "smiles_col": "smiles", "target_col": "SR-MMP", "task": "bin"},
    "Tox21_NR-AhR": {"file": "tox21.csv", "smiles_col": "smiles", "target_col": "NR-AhR", "task": "bin"},
    "ClinTox_CT_TOX": {"file": "clintox.csv", "smiles_col": "smiles", "target_col": "CT_TOX", "task": "bin"},
    "SIDER_Hepatobiliary": {"file": "sider.csv", "smiles_col": "smiles", "target_col": "Hepatobiliary disorders", "task": "bin"},
}


def load_biomed_mol_endpoint(
    endpoint_name: str,
    device: torch.device,
    max_heavy_atoms: int = 85,
) -> Dict[str, object]:
    """Parse raw SMILES from any of the 9 MoleculeNet/clinical endpoints into `(A, W, X12, X16, M, y, scaffolds)`.
    Strictly discards ALL precomputed tabular/descriptor columns!"""
    spec = BIOMED_MOL_SPECS[endpoint_name]
    csv_path = _DATA_DIR / spec["file"]
    is_bin = (spec["task"] == "bin")

    # Suppress noisy RDKit valence warnings on known malformed SMILES in BBBP/ClinTox/Tox21
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    mols: List[Tuple[Chem.Mol, float, str]] = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = row.get(spec["smiles_col"], "").strip()
            raw_y = row.get(spec["target_col"], "").strip()
            if not smi or not raw_y:
                continue
            try:
                yv = float(raw_y)
            except ValueError:
                continue
            if not math.isfinite(yv):
                continue
            if is_bin and yv not in (0.0, 1.0):
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_heavy_atoms:
                continue
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if not scaf:
                scaf = f"ACYCLIC_{mol.GetNumAtoms() // 3}"
            mols.append((mol, yv, scaf))

    N_g = len(mols)
    V_max = max(m.GetNumAtoms() for m, _, _ in mols)
    A = np.zeros((N_g, V_max, V_max), dtype=np.float32)
    W = np.zeros((N_g, V_max, V_max), dtype=np.float32)
    X12 = np.zeros((N_g, 12, V_max), dtype=np.float32)
    M = np.zeros((N_g, V_max), dtype=np.float32)
    y = np.zeros(N_g, dtype=np.float32)
    scaffolds: List[str] = []

    for g, (mol, yv, scaf) in enumerate(mols):
        y[g] = yv
        scaffolds.append(scaf)
        n_a = mol.GetNumAtoms()
        M[g, :n_a] = 1.0
        for a in mol.GetAtoms():
            idx = a.GetIdx()
            z = a.GetAtomicNum()
            is_on = 1.0 if z in (7, 8) else 0.0
            X12[g, 0, idx] = float(a.GetMass()) / 12.0
            X12[g, 1, idx] = is_on
            X12[g, 2, idx] = 1.0 if z in (9, 17, 35, 53) else 0.0
            X12[g, 3, idx] = 1.0 if a.GetIsAromatic() else 0.0
            X12[g, 4, idx] = float(a.GetTotalNumHs()) / 3.0
            X12[g, 5, idx] = 1.0 if a.IsInRing() else 0.0
            X12[g, 6, idx] = 1.0 if (z == 6 and not a.GetIsAromatic() and a.GetHybridization() == Chem.rdchem.HybridizationType.SP3) else 0.0
            X12[g, 7, idx] = 1.0 if _is_basic_amine_n(a) else 0.0
            X12[g, 8, idx] = 1.0 if _is_acidic_or_carbonyl_o(a) else 0.0
            X12[g, 9, idx] = 1.0 if (is_on > 0.5 and a.GetTotalNumHs() >= 1) else 0.0
            X12[g, 10, idx] = 1.0 if z in (15, 16) else 0.0
            X12[g, 11, idx] = float(abs(a.GetFormalCharge()))
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bo = float(b.GetBondTypeAsDouble())
            A[g, u, v] = A[g, v, u] = 1.0
            W[g, u, v] = W[g, v, u] = bo

    X16 = compute_apsp_topological_channels_gpu(A, X12, M, device)
    return {
        "name": endpoint_name,
        "task": spec["task"],
        "A": A, "W": W, "X12": X12, "X16": X16, "M": M, "y": y,
        "scaffolds": scaffolds,
        "n_molecules": N_g,
        "n_scaffolds": len(set(scaffolds)),
    }


# ==============================================================================
# 2. Scale 3: O(E) Sparse GPU 3D Protein Fold & Enzyme Graphs (`PROTEINS`, `ENZYMES`)
# ==============================================================================
@dataclass
class SparseBiomedGraphCollection:
    """Unified O(E) Sparse GPU graph collection for variable-size 3D protein structures (up to V=620)."""
    name: str
    n_graphs: int
    n_total_nodes: int
    n_channels: int
    n_classes: int
    src: torch.Tensor       # (E,) int64
    dst: torch.Tensor       # (E,) int64
    deg: torch.Tensor       # (N_tot,) float32
    graph_id: torch.Tensor  # (N_tot,) int64 in [0, n_graphs-1]
    graph_sizes: torch.Tensor  # (n_graphs,) float32
    X: torch.Tensor         # (N_tot, C) float32
    y: np.ndarray           # (n_graphs,) int64 class labels in [0, n_classes-1]
    device: torch.device

    def nbr_sum(self, f: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(f)
        out.index_add_(0, self.dst, f[self.src])
        return out

    def nbr_mean(self, f: torch.Tensor) -> torch.Tensor:
        return self.nbr_sum(f) / self.deg.clamp(min=1.0)

    def nbr_max(self, f: torch.Tensor) -> torch.Tensor:
        out = torch.full_like(f, -1e9)
        out.scatter_reduce_(0, self.dst, f[self.src], reduce="amax", include_self=True)
        return torch.where(out > -1e8, out, torch.zeros_like(out))

    def pool_sum(self, f: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.n_graphs, dtype=f.dtype, device=self.device)
        out.index_add_(0, self.graph_id, f)
        return out

    def pool_mean(self, f: torch.Tensor) -> torch.Tensor:
        return self.pool_sum(f) / self.graph_sizes.clamp(min=1.0)

    def pool_max(self, f: torch.Tensor) -> torch.Tensor:
        out = torch.full((self.n_graphs,), -1e9, dtype=f.dtype, device=self.device)
        out.scatter_reduce_(0, self.graph_id, f, reduce="amax", include_self=True)
        return torch.where(out > -1e8, out, torch.zeros_like(out))


def load_tu_protein_sparse_v8(dataset_name: str, device: torch.device) -> SparseBiomedGraphCollection:
    """Load real PDB 3D protein secondary-structure contact graphs (`PROTEINS` or `ENZYMES`)
    directly into O(E) Sparse GPU tensors (supporting up to V=620 without dense O(V^2) padding!)."""
    d = _DATA_DIR / dataset_name
    # Graph indicator: 1-indexed node -> 1-indexed graph id
    gi = np.array([int(x.strip()) - 1 for x in open(d / f"{dataset_name}_graph_indicator.txt")], dtype=np.int64)
    gl_raw = np.array([int(x.strip()) for x in open(d / f"{dataset_name}_graph_labels.txt")], dtype=np.int64)
    uniq_cls = sorted(set(gl_raw.tolist()))
    cls_map = {c: i for i, c in enumerate(uniq_cls)}
    y = np.array([cls_map[c] for c in gl_raw], dtype=np.int64)

    nl = np.array([int(x.strip()) for x in open(d / f"{dataset_name}_node_labels.txt")], dtype=np.int64)
    uniq_nl = sorted(set(nl.tolist()))
    nl_oh = np.zeros((len(nl), len(uniq_nl)), dtype=np.float32)
    nl_map = {v: i for i, v in enumerate(uniq_nl)}
    for idx, v in enumerate(nl):
        nl_oh[idx, nl_map[int(v)]] = 1.0

    # Physical/biochemical SSE node attributes (standardized globally or robustly clipped;
    # note standardization is per-node feature scaling independent of graph labels!)
    attr_rows = []
    with open(d / f"{dataset_name}_node_attributes.txt") as f:
        for line in f:
            vals = [float(x) for x in line.strip().split(",") if x.strip()]
            attr_rows.append(vals)
    attr_mat = np.array(attr_rows, dtype=np.float32)
    # Keep up to first 8 attributes (PROTEINS has 1 SSE length; ENZYMES has 18 physical SSE attrs)
    if attr_mat.shape[1] > 8:
        attr_mat = attr_mat[:, :8]
    mu_a = attr_mat.mean(axis=0, keepdims=True)
    sd_a = np.maximum(attr_mat.std(axis=0, keepdims=True), 1e-6)
    attr_norm = np.clip((attr_mat - mu_a) / sd_a, -5.0, 5.0)

    # Edges (1-indexed -> 0-indexed)
    src_l, dst_l = [], []
    with open(d / f"{dataset_name}_A.txt") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 2:
                u, v = int(parts[0]) - 1, int(parts[1]) - 1
                src_l.append(u)
                dst_l.append(v)

    N_tot = len(gi)
    N_g = len(y)
    deg = np.zeros(N_tot, dtype=np.float32)
    for dst_v in dst_l:
        deg[dst_v] += 1.0

    # Append normalized vertex degree as pure graph-topology channel!
    deg_ch = (deg / max(float(np.percentile(deg, 95)), 1.0))[:, None]
    X_np = np.hstack([nl_oh, attr_norm, deg_ch]).astype(np.float32)

    g_sizes = np.bincount(gi, minlength=N_g).astype(np.float32)

    return SparseBiomedGraphCollection(
        name=dataset_name,
        n_graphs=N_g,
        n_total_nodes=N_tot,
        n_channels=X_np.shape[1],
        n_classes=len(uniq_cls),
        src=torch.tensor(src_l, dtype=torch.int64, device=device),
        dst=torch.tensor(dst_l, dtype=torch.int64, device=device),
        deg=torch.tensor(deg, dtype=torch.float32, device=device),
        graph_id=torch.tensor(gi, dtype=torch.int64, device=device),
        graph_sizes=torch.tensor(g_sizes, dtype=torch.float32, device=device),
        X=torch.tensor(X_np, dtype=torch.float32, device=device),
        y=y,
        device=device,
    )


# ==============================================================================
# 3. Scale 4: Stanford BioSNAP Human PPI Interactome (21,557 Genes, 342,353 Edges!)
# ==============================================================================
def load_human_ppi_edges_v8() -> Tuple[int, np.ndarray]:
    """Load real Human Protein-Protein Interaction Network (BioSNAP PP-Pathways).
    Returns `(n_genes, unique_undirected_edges: (E, 2) int64 with u < v)`."""
    edges_set = set()
    gene_map: Dict[str, int] = {}
    with open(_DATA_DIR / "human_ppi_biosnap.csv") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 2:
                continue
            g1, g2 = parts[0].strip(), parts[1].strip()
            if not g1 or not g2 or g1 == g2:
                continue
            if g1 not in gene_map:
                gene_map[g1] = len(gene_map)
            if g2 not in gene_map:
                gene_map[g2] = len(gene_map)
            u, v = gene_map[g1], gene_map[g2]
            if u > v:
                u, v = v, u
            edges_set.add((u, v))
    edges = np.array(sorted(edges_set), dtype=np.int64)
    return len(gene_map), edges


def build_ppi_link_split_matrices(
    n_genes: int,
    edges: np.ndarray,
    *,
    seed: int = 42,
    n_tr_pos: int = 12000,
    n_cf_pos: int = 4000,
    n_te_pos: int = 8000,
) -> Dict[str, object]:
    """Strictly leakage-free edge split on the 21,557-gene Human PPI Interactome!
    Holds out 20% of edges for test and 15% for val_confirm; builds sparse adjacency `A_obs`
    STRICTLY from the remaining 65% training graph (ZERO confirm/test edges leak into topology!),
    plus an additional split inside training edges so message-passing `A_mp` is disjoint from
    the supervised positive training links `pos_tr`!"""
    rng = np.random.default_rng(seed * 311 + 17)
    E = len(edges)
    perm = rng.permutation(E)
    n_mp = int(0.55 * E)
    n_tr_all = int(0.65 * E)
    n_cf_all = int(0.80 * E)

    mp_edges = edges[perm[:n_mp]]
    tr_pos_pool = edges[perm[n_mp:n_tr_all]]
    cf_pos_pool = edges[perm[n_tr_all:n_cf_all]]
    te_pos_pool = edges[perm[n_cf_all:]]

    pos_tr = tr_pos_pool[:min(n_tr_pos, len(tr_pos_pool))]
    pos_cf = cf_pos_pool[:min(n_cf_pos, len(cf_pos_pool))]
    pos_te = te_pos_pool[:min(n_te_pos, len(te_pos_pool))]

    # Sample hard & uniform non-interacting negative gene pairs (verified NOT in full edge set!)
    edge_lookup = {(int(u), int(v)) for u, v in edges}

    def _sample_negs(n_want: int) -> np.ndarray:
        negs = []
        while len(negs) < n_want:
            us = rng.integers(0, n_genes, size=n_want * 2)
            vs = rng.integers(0, n_genes, size=n_want * 2)
            for u, v in zip(us, vs):
                u_i, v_i = int(u), int(v)
                if u_i == v_i:
                    continue
                if u_i > v_i:
                    u_i, v_i = v_i, u_i
                if (u_i, v_i) not in edge_lookup:
                    negs.append((u_i, v_i))
                    if len(negs) >= n_want:
                        break
        return np.array(negs, dtype=np.int64)

    neg_tr = _sample_negs(len(pos_tr))
    neg_cf = _sample_negs(len(pos_cf))
    neg_te = _sample_negs(len(pos_te))

    # Build sparse symmetric adjacency STRICTLY from `mp_edges` (for train supervision) and
    # `mp_edges + tr_pos_pool` (for confirm/test evaluation — ZERO confirm or test edges!)
    def _to_csr(e_arr: np.ndarray) -> sp_sparse.csr_matrix:
        rows = np.concatenate([e_arr[:, 0], e_arr[:, 1]])
        cols = np.concatenate([e_arr[:, 1], e_arr[:, 0]])
        data = np.ones(len(rows), dtype=np.float32)
        return sp_sparse.csr_matrix((data, (rows, cols)), shape=(n_genes, n_genes))

    A_mp = _to_csr(mp_edges)
    A_tr_full = _to_csr(edges[perm[:n_tr_all]])

    pairs_tr = np.vstack([pos_tr, neg_tr])
    y_tr = np.concatenate([np.ones(len(pos_tr), dtype=np.float64), np.zeros(len(neg_tr), dtype=np.float64)])
    pairs_cf = np.vstack([pos_cf, neg_cf])
    y_cf = np.concatenate([np.ones(len(pos_cf), dtype=np.float64), np.zeros(len(neg_cf), dtype=np.float64)])
    pairs_te = np.vstack([pos_te, neg_te])
    y_te = np.concatenate([np.ones(len(pos_te), dtype=np.float64), np.zeros(len(neg_te), dtype=np.float64)])

    return {
        "n_genes": n_genes,
        "n_total_edges": E,
        "A_mp": A_mp,
        "A_tr_full": A_tr_full,
        "pairs_tr": pairs_tr, "y_tr": y_tr,
        "pairs_cf": pairs_cf, "y_cf": y_cf,
        "pairs_te": pairs_te, "y_te": y_te,
    }
