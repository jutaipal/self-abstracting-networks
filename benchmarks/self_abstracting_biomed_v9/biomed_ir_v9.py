"""Unified Large-Scale Biomedical Graph IR & O(E) Sparse Loaders (`biomed_ir_v9.py`).

Scales the Self-Abstracting Biomedical Graph Language across 17+ real published biomedical
datasets spanning 5 biological/clinical scales — with ZERO precomputed tabular descriptors
and strict anti-leakage splits:
  - Scale 1 (Physical Chemistry): ESOL, FreeSolv, Lipophilicity (5,968 mols)
  - Scale 2 (Large-Scale Antiviral, Cellular Tox & Human ADRs):
      * HIV antiviral screen (41,120+ compounds, data-scaling benchmark!)
      * ALL 12 Tox21 human nuclear-receptor & stress pathways (7,831 compounds)
      * ClinTox_CT_TOX, BBBP, BACE, and 4 organ-system SIDER ADRs
        (Hepatobiliary, Cardiac, Renal/Urinary, Vascular)
  - Scale 3 (Large Macromolecular 3D Proteins & Oncology Graphs, O(E) Sparse GPU):
      * DD (1,178 large PDB 3D proteins, mean V=284, V_max=5,748; ~7,500x smaller than dense!)
      * NCI1 (4,110 real NCI anti-cancer screening graphs)
      * PROTEINS (1,113 PDB proteins, V_max=620) & ENZYMES (600 6-class EC enzymes)
  - Scale 4 & 5 (True Cross-Scale Biomedical Knowledge Graphs — Exact Entity ID Linkages!):
      * DrugBank Tripartite Graph: Clinical Polypharmacy DDI (`ChCh-Miner`, 48,514 edges)
        joined by exact `DBxxxxx` ID to Drug–Target Proteomics (`ChG-Miner`, 15,138 edges, 79.6% overlap)
        and CTD Human Disease–Chemical (`DCh-Miner`, 466,656 edges, 66.1% overlap; 892 3-way drugs!)
      * Decagon × Human Interactome Graph: Drug–Human-Gene Targets (`ChG-TargetDecagon`, 18,690 links)
        joined by exact Entrez Gene ID (91.0% overlap!) to the 21,557-gene, 342,352-edge Human PPI!
"""
from __future__ import annotations

import csv
import gzip
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp_sparse
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

_THIS_DIR = Path(__file__).resolve().parent
_DATA_V9 = _THIS_DIR / "data"
_DATA_V8 = _THIS_DIR.parent / "self_abstracting_biomed_v8" / "data"
_V8_DIR = _THIS_DIR.parent / "self_abstracting_biomed_v8"
_V7_DIR = _THIS_DIR.parent / "self_abstracting_lang_v7"
_V6_DIR = _THIS_DIR.parent / "self_abstracting_lang_v6"
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (
    str(_THIS_DIR), str(_V8_DIR), str(_V7_DIR), str(_V6_DIR), str(_V5_DIR),
    str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mol_lang_v6 import _is_acidic_or_carbonyl_o, _is_basic_amine_n
from biomed_ir_v8 import SparseBiomedGraphCollection

RDLogger.DisableLog("rdApp.*")


# ==============================================================================
# 1. O(E) Sparse Molecular Graph Collection (Handles 41,120+ HIV Molecules Fast!)
# ==============================================================================
TOX21_ASSAYS: Tuple[str, ...] = (
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
)

BIOMED_V9_MOL_SPECS: Dict[str, Dict[str, str]] = {
    # Scale 1: Physical Chemistry (Source Dialect 1)
    "ESOL": {"dir": "v8", "file": "esol_delaney.csv", "smiles_col": "smiles", "target_col": "measured log solubility in mols per litre", "task": "reg"},
    "FreeSolv": {"dir": "v8", "file": "freesolv_sampl.csv", "smiles_col": "smiles", "target_col": "expt", "task": "reg"},
    "Lipophilicity": {"dir": "v8", "file": "lipophilicity.csv", "smiles_col": "smiles", "target_col": "exp", "task": "reg"},
    # Scale 2A: Large-Scale Antiviral Screening (Source Dialect 3 & Data-Scaling Benchmark!)
    "HIV": {"dir": "v9", "file": "hiv.csv", "smiles_col": "smiles", "target_col": "HIV_active", "task": "bin"},
    # Scale 2B: Clinical Pharmacology, Clinical Safety & 4 Organ-System Human ADRs
    "BBBP": {"dir": "v8", "file": "bbbp.csv", "smiles_col": "smiles", "target_col": "p_np", "task": "bin"},
    "BACE": {"dir": "v8", "file": "bace.csv", "smiles_col": "mol", "target_col": "Class", "task": "bin"},
    "ClinTox_CT_TOX": {"dir": "v8", "file": "clintox.csv", "smiles_col": "smiles", "target_col": "CT_TOX", "task": "bin"},
    "SIDER_Hepatobiliary": {"dir": "v8", "file": "sider.csv", "smiles_col": "smiles", "target_col": "Hepatobiliary disorders", "task": "bin"},
    "SIDER_Cardiac": {"dir": "v8", "file": "sider.csv", "smiles_col": "smiles", "target_col": "Cardiac disorders", "task": "bin"},
    "SIDER_Renal": {"dir": "v8", "file": "sider.csv", "smiles_col": "smiles", "target_col": "Renal and urinary disorders", "task": "bin"},
    "SIDER_Vascular": {"dir": "v8", "file": "sider.csv", "smiles_col": "smiles", "target_col": "Vascular disorders", "task": "bin"},
}
for _assay in TOX21_ASSAYS:
    BIOMED_V9_MOL_SPECS[f"Tox21_{_assay}"] = {
        "dir": "v8", "file": "tox21.csv", "smiles_col": "smiles", "target_col": _assay, "task": "bin"
    }


@dataclass
class SparseMolCollection:
    """Memory-compact O(E) Sparse GPU Molecular Graph Collection (`~25 MB` for 41,120 HIV mols!).
    Stores ALL 12 raw electronic atom channels + 4 exact topological APSP channels (`X16`)
    in flat CSR/COO edge tensors so both symbolic graph-language evaluation and sparse MPNN
    training run with ZERO dense O(V^2) padding waste!"""
    name: str
    task: str
    n_graphs: int
    n_total_nodes: int
    n_edges: int
    src: torch.Tensor          # (E,) int64
    dst: torch.Tensor          # (E,) int64
    edge_w: torch.Tensor       # (E,) float32 (RDKit bond order: 1.0, 1.5, 2.0, 3.0)
    deg: torch.Tensor          # (N_tot,) float32
    graph_id: torch.Tensor     # (N_tot,) int64
    graph_sizes: torch.Tensor  # (n_graphs,) float32
    X12: torch.Tensor          # (N_tot, 12) float32
    X16: torch.Tensor          # (N_tot, 16) float32
    y: np.ndarray              # (n_graphs,) float32
    scaffolds: List[str]
    device: torch.device

    def nbr_sum(self, f: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(f)
        out.index_add_(0, self.dst, f[self.src])
        return out

    def nbr_mean(self, f: torch.Tensor) -> torch.Tensor:
        return self.nbr_sum(f) / self.deg.clamp(min=1.0)

    def w_nbr_sum(self, f: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(f)
        out.index_add_(0, self.dst, f[self.src] * self.edge_w)
        return out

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


def _compute_exact_apsp_4ch_per_mol(mol: Chem.Mol, x12_mol: np.ndarray) -> np.ndarray:
    """Compute the EXACT 4 topological APSP channels identical to `mol_lang_v5.compute_apsp_topological_channels_gpu`:
      ch12: ECC(v) / 10.0        — topological eccentricity max_u dist(v, u) / 10
      ch13: AVG_DIST(v) / 5.0    — mean shortest-path distance (Wiener closeness) / 5
      ch14: DEG(v) / 4.0         — heavy-atom graph degree NBR_SUM(1) / 4
      ch15: FUSED_RING(v)        — x5 * relu(NBR_SUM(x5) - 2.0) (fused ring junctions!)
    Uses RDKit's C++ `Chem.GetDistanceMatrix(mol)` which handles arbitrary molecule sizes up to
    V=250+ with ZERO dense batch padding and matches `mol_lang_v5` to <1e-6!"""
    D = Chem.GetDistanceMatrix(mol).astype(np.float32)  # (V, V), 1e8 for disconnected components
    finite = (D < 1e4)
    D_fin = np.where(finite, D, 0.0)
    n_reach = np.maximum(finite.sum(axis=1), 1.0)

    ecc = D_fin.max(axis=1) / 10.0
    avg_d = (D_fin.sum(axis=1) / n_reach) / 5.0

    # Degree & fused-ring junction directly from bonds
    V = D.shape[0]
    deg = np.zeros(V, dtype=np.float32)
    ring_nbrs = np.zeros(V, dtype=np.float32)
    x5 = x12_mol[:, 5]
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        deg[u] += 1.0
        deg[v] += 1.0
        ring_nbrs[u] += x5[v]
        ring_nbrs[v] += x5[u]
    deg_ch = deg / 4.0
    fused = x5 * np.maximum(ring_nbrs - 2.0, 0.0)
    return np.stack([ecc, avg_d, deg_ch, fused], axis=1).astype(np.float32)


def _extract_mol_atoms_and_bonds(mol: Chem.Mol) -> Tuple[np.ndarray, np.ndarray, List[int], List[int], List[float]]:
    n_a = mol.GetNumAtoms()
    x12 = np.zeros((n_a, 12), dtype=np.float32)
    for a in mol.GetAtoms():
        idx = a.GetIdx()
        z = a.GetAtomicNum()
        is_on = 1.0 if z in (7, 8) else 0.0
        x12[idx, 0] = float(a.GetMass()) / 12.0
        x12[idx, 1] = is_on
        x12[idx, 2] = 1.0 if z in (9, 17, 35, 53) else 0.0
        x12[idx, 3] = 1.0 if a.GetIsAromatic() else 0.0
        x12[idx, 4] = float(a.GetTotalNumHs()) / 3.0
        x12[idx, 5] = 1.0 if a.IsInRing() else 0.0
        x12[idx, 6] = 1.0 if (z == 6 and not a.GetIsAromatic() and a.GetHybridization() == Chem.rdchem.HybridizationType.SP3) else 0.0
        x12[idx, 7] = 1.0 if _is_basic_amine_n(a) else 0.0
        x12[idx, 8] = 1.0 if _is_acidic_or_carbonyl_o(a) else 0.0
        x12[idx, 9] = 1.0 if (is_on > 0.5 and a.GetTotalNumHs() >= 1) else 0.0
        x12[idx, 10] = 1.0 if z in (15, 16) else 0.0
        x12[idx, 11] = float(abs(a.GetFormalCharge()))
    apsp4 = _compute_exact_apsp_4ch_per_mol(mol, x12)
    x16 = np.concatenate([x12, apsp4], axis=1)
    u_l, v_l, w_l = [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        u_l.extend((u, v))
        v_l.extend((v, u))
        w_l.extend((bo, bo))
    return x12, x16, u_l, v_l, w_l


def load_sparse_mol_endpoint_v9(
    endpoint_name: str,
    device: torch.device,
    max_heavy_atoms: int = 120,
) -> SparseMolCollection:
    """Load ANY of the 23 biomedical molecular endpoints (including 41,120-compound HIV &
    all 12 Tox21 pathways!) strictly from raw SMILES into a compact O(E) SparseMolCollection."""
    spec = BIOMED_V9_MOL_SPECS[endpoint_name]
    csv_path = (_DATA_V9 if spec["dir"] == "v9" else _DATA_V8) / spec["file"]
    is_bin = (spec["task"] == "bin")

    x12_list: List[np.ndarray] = []
    x16_list: List[np.ndarray] = []
    src_all: List[int] = []
    dst_all: List[int] = []
    ew_all: List[float] = []
    gid_all: List[int] = []
    g_sizes: List[float] = []
    y_list: List[float] = []
    scaffolds: List[str] = []

    offset = 0
    g_idx = 0
    with open(csv_path, "r", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = (row.get(spec["smiles_col"]) or "").strip()
            raw_y = (row.get(spec["target_col"]) or "").strip()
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
            n_a = mol.GetNumAtoms()
            x12, x16, u_l, v_l, w_l = _extract_mol_atoms_and_bonds(mol)
            x12_list.append(x12)
            x16_list.append(x16)
            for u, v, w in zip(u_l, v_l, w_l):
                src_all.append(offset + u)
                dst_all.append(offset + v)
                ew_all.append(w)
            gid_all.extend([g_idx] * n_a)
            g_sizes.append(float(n_a))
            y_list.append(yv)
            scaffolds.append(scaf)
            offset += n_a
            g_idx += 1

    X12_np = np.vstack(x12_list).astype(np.float32)
    X16_np = np.vstack(x16_list).astype(np.float32)
    src_np = np.array(src_all, dtype=np.int64)
    dst_np = np.array(dst_all, dtype=np.int64)
    ew_np = np.array(ew_all, dtype=np.float32)
    deg_np = np.bincount(dst_np, minlength=offset).astype(np.float32)

    return SparseMolCollection(
        name=endpoint_name,
        task=spec["task"],
        n_graphs=g_idx,
        n_total_nodes=offset,
        n_edges=len(src_np),
        src=torch.tensor(src_np, dtype=torch.int64, device=device),
        dst=torch.tensor(dst_np, dtype=torch.int64, device=device),
        edge_w=torch.tensor(ew_np, dtype=torch.float32, device=device),
        deg=torch.tensor(deg_np, dtype=torch.float32, device=device),
        graph_id=torch.tensor(gid_all, dtype=torch.int64, device=device),
        graph_sizes=torch.tensor(g_sizes, dtype=torch.float32, device=device),
        X12=torch.tensor(X12_np, dtype=torch.float32, device=device),
        X16=torch.tensor(X16_np, dtype=torch.float32, device=device),
        y=np.array(y_list, dtype=np.float32),
        scaffolds=scaffolds,
        device=device,
    )


def load_tox21_all12_shared_graphs(device: torch.device, max_heavy_atoms: int = 120) -> Tuple[SparseMolCollection, Dict[str, np.ndarray]]:
    """Parse `tox21.csv` ONCE into a single `SparseMolCollection` plus a dict of `(N,)` label arrays
    with `np.nan` for missing assays — avoids reparsing 7,831 SMILES 12 separate times!"""
    csv_path = _DATA_V8 / "tox21.csv"
    x12_list, x16_list, src_all, dst_all, ew_all, gid_all, g_sizes, scaffolds = [], [], [], [], [], [], [], []
    assay_vals: Dict[str, List[float]] = {a: [] for a in TOX21_ASSAYS}

    offset = 0
    g_idx = 0
    with open(csv_path, "r", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = (row.get("smiles") or "").strip()
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_heavy_atoms:
                continue
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if not scaf:
                scaf = f"ACYCLIC_{mol.GetNumAtoms() // 3}"
            n_a = mol.GetNumAtoms()
            x12, x16, u_l, v_l, w_l = _extract_mol_atoms_and_bonds(mol)
            x12_list.append(x12)
            x16_list.append(x16)
            for u, v, w in zip(u_l, v_l, w_l):
                src_all.append(offset + u)
                dst_all.append(offset + v)
                ew_all.append(w)
            gid_all.extend([g_idx] * n_a)
            g_sizes.append(float(n_a))
            scaffolds.append(scaf)
            for a in TOX21_ASSAYS:
                rv = (row.get(a) or "").strip()
                if rv in ("0", "1", "0.0", "1.0"):
                    assay_vals[a].append(float(rv))
                else:
                    assay_vals[a].append(float("nan"))
            offset += n_a
            g_idx += 1

    X12_np = np.vstack(x12_list).astype(np.float32)
    X16_np = np.vstack(x16_list).astype(np.float32)
    src_np = np.array(src_all, dtype=np.int64)
    dst_np = np.array(dst_all, dtype=np.int64)
    ew_np = np.array(ew_all, dtype=np.float32)
    deg_np = np.bincount(dst_np, minlength=offset).astype(np.float32)

    col = SparseMolCollection(
        name="Tox21_All12",
        task="bin",
        n_graphs=g_idx,
        n_total_nodes=offset,
        n_edges=len(src_np),
        src=torch.tensor(src_np, dtype=torch.int64, device=device),
        dst=torch.tensor(dst_np, dtype=torch.int64, device=device),
        edge_w=torch.tensor(ew_np, dtype=torch.float32, device=device),
        deg=torch.tensor(deg_np, dtype=torch.float32, device=device),
        graph_id=torch.tensor(gid_all, dtype=torch.int64, device=device),
        graph_sizes=torch.tensor(g_sizes, dtype=torch.float32, device=device),
        X12=torch.tensor(X12_np, dtype=torch.float32, device=device),
        X16=torch.tensor(X16_np, dtype=torch.float32, device=device),
        y=np.zeros(g_idx, dtype=np.float32),
        scaffolds=scaffolds,
        device=device,
    )
    y_dict = {a: np.array(v, dtype=np.float32) for a, v in assay_vals.items()}
    return col, y_dict


def load_sider_shared_graphs(device: torch.device, max_heavy_atoms: int = 120) -> Tuple[SparseMolCollection, Dict[str, np.ndarray]]:
    """Parse `sider.csv` ONCE into a `SparseMolCollection` plus label arrays for 4 diverse human organ ADRs."""
    target_cols = {
        "SIDER_Hepatobiliary": "Hepatobiliary disorders",
        "SIDER_Cardiac": "Cardiac disorders",
        "SIDER_Renal": "Renal and urinary disorders",
        "SIDER_Vascular": "Vascular disorders",
    }
    csv_path = _DATA_V8 / "sider.csv"
    x12_list, x16_list, src_all, dst_all, ew_all, gid_all, g_sizes, scaffolds = [], [], [], [], [], [], [], []
    y_map: Dict[str, List[float]] = {k: [] for k in target_cols}

    offset = 0
    g_idx = 0
    with open(csv_path, "r", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = (row.get("smiles") or "").strip()
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_heavy_atoms:
                continue
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if not scaf:
                scaf = f"ACYCLIC_{mol.GetNumAtoms() // 3}"
            n_a = mol.GetNumAtoms()
            x12, x16, u_l, v_l, w_l = _extract_mol_atoms_and_bonds(mol)
            x12_list.append(x12)
            x16_list.append(x16)
            for u, v, w in zip(u_l, v_l, w_l):
                src_all.append(offset + u)
                dst_all.append(offset + v)
                ew_all.append(w)
            gid_all.extend([g_idx] * n_a)
            g_sizes.append(float(n_a))
            scaffolds.append(scaf)
            for k, cname in target_cols.items():
                y_map[k].append(float(row[cname]))
            offset += n_a
            g_idx += 1

    X12_np = np.vstack(x12_list).astype(np.float32)
    X16_np = np.vstack(x16_list).astype(np.float32)
    src_np = np.array(src_all, dtype=np.int64)
    dst_np = np.array(dst_all, dtype=np.int64)
    ew_np = np.array(ew_all, dtype=np.float32)
    deg_np = np.bincount(dst_np, minlength=offset).astype(np.float32)

    col = SparseMolCollection(
        name="SIDER_4Organs",
        task="bin",
        n_graphs=g_idx,
        n_total_nodes=offset,
        n_edges=len(src_np),
        src=torch.tensor(src_np, dtype=torch.int64, device=device),
        dst=torch.tensor(dst_np, dtype=torch.int64, device=device),
        edge_w=torch.tensor(ew_np, dtype=torch.float32, device=device),
        deg=torch.tensor(deg_np, dtype=torch.float32, device=device),
        graph_id=torch.tensor(gid_all, dtype=torch.int64, device=device),
        graph_sizes=torch.tensor(g_sizes, dtype=torch.float32, device=device),
        X12=torch.tensor(X12_np, dtype=torch.float32, device=device),
        X16=torch.tensor(X16_np, dtype=torch.float32, device=device),
        y=np.zeros(g_idx, dtype=np.float32),
        scaffolds=scaffolds,
        device=device,
    )
    return col, {k: np.array(v, dtype=np.float32) for k, v in y_map.items()}


# ==============================================================================
# 2. Scale 3: Unified O(E) Sparse Loader for Large 3D Proteins (`DD`, V_max=5,748!),
#    Oncology (`NCI1`, 4,110 graphs), `PROTEINS` & `ENZYMES` (Supports `.gz`!)
# ==============================================================================
def _open_maybe_gz(path: Path):
    if path.exists():
        return open(path, "r", errors="replace")
    gz = Path(str(path) + ".gz")
    if gz.exists():
        return gzip.open(gz, "rt", errors="replace")
    raise FileNotFoundError(f"Neither {path} nor {gz} exists")


def load_tu_graph_sparse_v9(dataset_name: str, device: torch.device) -> Tuple[SparseBiomedGraphCollection, Dict[str, float]]:
    """Load TUDataset `DD`, `NCI1`, `PROTEINS`, or `ENZYMES` into O(E) SparseBiomedGraphCollection.
    Returns `(collection, memory_stats)` reporting exact sparse vs hypothetical dense O(V^2) MB!"""
    d = (_DATA_V9 / dataset_name) if (_DATA_V9 / dataset_name).exists() else (_DATA_V8 / dataset_name)

    with _open_maybe_gz(d / f"{dataset_name}_graph_indicator.txt") as f:
        gi = np.array([int(x.strip()) - 1 for x in f if x.strip()], dtype=np.int64)
    with _open_maybe_gz(d / f"{dataset_name}_graph_labels.txt") as f:
        gl_raw = np.array([int(x.strip()) for x in f if x.strip()], dtype=np.int64)
    uniq_cls = sorted(set(gl_raw.tolist()))
    cls_map = {c: i for i, c in enumerate(uniq_cls)}
    y = np.array([cls_map[c] for c in gl_raw], dtype=np.int64)

    with _open_maybe_gz(d / f"{dataset_name}_node_labels.txt") as f:
        nl = np.array([int(x.strip()) for x in f if x.strip()], dtype=np.int64)
    uniq_nl, counts_nl = np.unique(nl, return_counts=True)
    # Sort node labels by descending frequency so top-K channels are ALWAYS the most informative
    # unsupervised structural types (zero label leakage!)
    order_nl = np.argsort(-counts_nl)
    sorted_nl = uniq_nl[order_nl]
    # Keep top 24 labels explicitly + 1 "rare_other" bucket for very high-cardinality label sets like DD (82)
    max_explicit = 24
    if len(sorted_nl) > max_explicit:
        nl_map = {int(v): i for i, v in enumerate(sorted_nl[:max_explicit])}
        nl_oh = np.zeros((len(nl), max_explicit + 1), dtype=np.float32)
        for idx, v in enumerate(nl):
            nl_oh[idx, nl_map.get(int(v), max_explicit)] = 1.0
    else:
        nl_map = {int(v): i for i, v in enumerate(sorted_nl)}
        nl_oh = np.zeros((len(nl), len(sorted_nl)), dtype=np.float32)
        for idx, v in enumerate(nl):
            nl_oh[idx, nl_map[int(v)]] = 1.0

    # Optional continuous node attributes (PROTEINS / ENZYMES have them; DD / NCI1 do not)
    attr_path = d / f"{dataset_name}_node_attributes.txt"
    has_attr = attr_path.exists() or Path(str(attr_path) + ".gz").exists()
    feats_list = [nl_oh]
    if has_attr:
        attr_rows = []
        with _open_maybe_gz(attr_path) as f:
            for line in f:
                vals = [float(x) for x in line.strip().split(",") if x.strip()]
                if vals:
                    attr_rows.append(vals)
        attr_mat = np.array(attr_rows, dtype=np.float32)
        if attr_mat.shape[1] > 8:
            attr_mat = attr_mat[:, :8]
        mu_a = attr_mat.mean(axis=0, keepdims=True)
        sd_a = np.maximum(attr_mat.std(axis=0, keepdims=True), 1e-6)
        feats_list.append(np.clip((attr_mat - mu_a) / sd_a, -5.0, 5.0))

    src_l, dst_l = [], []
    with _open_maybe_gz(d / f"{dataset_name}_A.txt") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 2:
                src_l.append(int(parts[0]) - 1)
                dst_l.append(int(parts[1]) - 1)

    N_tot = len(gi)
    N_g = len(y)
    src_np = np.array(src_l, dtype=np.int64)
    dst_np = np.array(dst_l, dtype=np.int64)
    deg = np.bincount(dst_np, minlength=N_tot).astype(np.float32)

    # Pure structural graph-topology channels (degree + log-degree + 1-hop mean neighbor degree)
    p95 = max(float(np.percentile(deg, 95)), 1.0)
    deg_ch = (deg / p95)[:, None]
    log_deg = (np.log1p(deg) / max(math.log1p(p95), 1.0))[:, None]
    nbr_deg_sum = np.zeros(N_tot, dtype=np.float32)
    np.add.at(nbr_deg_sum, dst_np, deg[src_np])
    nbr_deg_mean = (nbr_deg_sum / np.maximum(deg, 1.0) / p95)[:, None]

    feats_list.extend([deg_ch, log_deg, nbr_deg_mean])
    X_np = np.hstack(feats_list).astype(np.float32)
    g_sizes = np.bincount(gi, minlength=N_g).astype(np.float32)

    v_max = int(g_sizes.max())
    dense_adj_mb = (N_g * v_max * v_max * 4.0) / (1024.0 ** 2)
    sparse_adj_mb = ((len(src_np) * 2 * 8) + (N_tot * X_np.shape[1] * 4)) / (1024.0 ** 2)
    mem_stats = {
        "n_graphs": int(N_g),
        "n_total_nodes": int(N_tot),
        "n_edges": int(len(src_np)),
        "v_mean": round(float(g_sizes.mean()), 1),
        "v_max": v_max,
        "n_raw_node_labels": int(len(uniq_nl)),
        "dense_adj_mb": round(dense_adj_mb, 1),
        "sparse_gpu_mb": round(sparse_adj_mb, 2),
        "mem_reduction_x": round(dense_adj_mb / max(sparse_adj_mb, 1e-3), 1),
    }

    col = SparseBiomedGraphCollection(
        name=dataset_name,
        n_graphs=N_g,
        n_total_nodes=N_tot,
        n_channels=X_np.shape[1],
        n_classes=len(uniq_cls),
        src=torch.tensor(src_np, dtype=torch.int64, device=device),
        dst=torch.tensor(dst_np, dtype=torch.int64, device=device),
        deg=torch.tensor(deg, dtype=torch.float32, device=device),
        graph_id=torch.tensor(gi, dtype=torch.int64, device=device),
        graph_sizes=torch.tensor(g_sizes, dtype=torch.float32, device=device),
        X=torch.tensor(X_np, dtype=torch.float32, device=device),
        y=y,
        device=device,
    )
    return col, mem_stats


# ==============================================================================
# 3. Scales 4 & 5: True Exact-ID Cross-Scale Human Biomedical Knowledge Graphs
# ==============================================================================
def _read_pairs_clean(path: Path, sep: Optional[str] = None) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    with _open_maybe_gz(path) as f:
        text = f.read().replace("\r\n", "\n").replace("\r", "\n")
    for ln in text.split("\n"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split(sep) if sep else ln.split()
        if len(parts) >= 2:
            a, b = parts[0].strip(), parts[1].strip()
            if a and b:
                pairs.append((a, b))
    return pairs


def load_drugbank_tripartite_v9() -> Dict[str, object]:
    """Load exact-ID linked DrugBank Tripartite Biomedical Knowledge Graph:
      1) Clinical Drug–Drug Polypharmacy (`biosnap_ddi_chch.tsv`: 48,514 edges, 1,514 drugs)
      2) Drug–Target Proteomics (`biosnap_dti_chg.tsv`: DrugBank -> UniProt proteins, 79.6% overlap!)
      3) CTD Human Disease–Chemical (`biosnap_disease_chem.tsv.gz`: MeSH Disease -> DrugBank, 66.1% overlap!)
    Returns clean integer-indexed sparse adjacency matrices on the exact DDI drug universe!"""
    ddi_raw = _read_pairs_clean(_DATA_V9 / "biosnap_ddi_chch.tsv", sep="\t")
    dti_raw = _read_pairs_clean(_DATA_V9 / "biosnap_dti_chg.tsv", sep="\t")
    dch_raw = _read_pairs_clean(_DATA_V9 / "biosnap_disease_chem.tsv", sep="\t")

    drug_map: Dict[str, int] = {}
    ddi_set = set()
    for a, b in ddi_raw:
        if a == b:
            continue
        if a not in drug_map:
            drug_map[a] = len(drug_map)
        if b not in drug_map:
            drug_map[b] = len(drug_map)
        u, v = drug_map[a], drug_map[b]
        if u > v:
            u, v = v, u
        ddi_set.add((u, v))
    n_drugs = len(drug_map)
    ddi_edges = np.array(sorted(ddi_set), dtype=np.int64)

    # Map Drug -> Target Protein strictly for drugs in `drug_map`
    prot_map: Dict[str, int] = {}
    dt_rows, dt_cols = [], []
    dt_seen = set()
    drugs_with_dti = set()
    for d_id, p_id in dti_raw:
        if d_id not in drug_map:
            continue
        if p_id not in prot_map:
            prot_map[p_id] = len(prot_map)
        di, pi = drug_map[d_id], prot_map[p_id]
        if (di, pi) not in dt_seen:
            dt_seen.add((di, pi))
            dt_rows.append(di)
            dt_cols.append(pi)
            drugs_with_dti.add(di)
    B_drug_prot = sp_sparse.csr_matrix(
        (np.ones(len(dt_rows), dtype=np.float32), (dt_rows, dt_cols)),
        shape=(n_drugs, max(len(prot_map), 1)),
    )

    # Map Drug -> MeSH Human Disease strictly for drugs in `drug_map`
    dis_map: Dict[str, int] = {}
    ddis_rows, ddis_cols = [], []
    ddis_seen = set()
    drugs_with_dis = set()
    for dis_id, chem_id in dch_raw:
        if chem_id not in drug_map:
            continue
        if dis_id not in dis_map:
            dis_map[dis_id] = len(dis_map)
        di, mi = drug_map[chem_id], dis_map[dis_id]
        if (di, mi) not in ddis_seen:
            ddis_seen.add((di, mi))
            ddis_rows.append(di)
            ddis_cols.append(mi)
            drugs_with_dis.add(di)
    B_drug_dis = sp_sparse.csr_matrix(
        (np.ones(len(ddis_rows), dtype=np.float32), (ddis_rows, ddis_cols)),
        shape=(n_drugs, max(len(dis_map), 1)),
    )

    return {
        "n_drugs": n_drugs,
        "n_ddi_edges": len(ddi_edges),
        "ddi_edges": ddi_edges,
        "n_proteins": len(prot_map),
        "n_dti_links_on_ddi_drugs": len(dt_rows),
        "n_drugs_with_dti": len(drugs_with_dti),
        "n_diseases": len(dis_map),
        "n_disease_links_on_ddi_drugs": len(ddis_rows),
        "n_drugs_with_disease": len(drugs_with_dis),
        "n_drugs_3way_overlap": len(drugs_with_dti & drugs_with_dis),
        "B_drug_prot": B_drug_prot,
        "B_drug_dis": B_drug_dis,
    }


def load_decagon_ppi_cross_scale_v9() -> Dict[str, object]:
    """Load exact-Entrez-Gene-ID linked Decagon Drug–Target (`ChG-TargetDecagon`, 18,690 links)
    joined onto the 21,557-gene BioSNAP Human PPI Interactome (`human_ppi_biosnap.csv`, 342,352 edges)."""
    ppi_raw = _read_pairs_clean(_DATA_V8 / "human_ppi_biosnap.csv", sep=",")
    dec_raw = _read_pairs_clean(_DATA_V9 / "biosnap_decagon_targets.csv", sep=",")

    gene_map: Dict[str, int] = {}
    ppi_set = set()
    for g1, g2 in ppi_raw:
        if g1 == g2:
            continue
        if g1 not in gene_map:
            gene_map[g1] = len(gene_map)
        if g2 not in gene_map:
            gene_map[g2] = len(gene_map)
        u, v = gene_map[g1], gene_map[g2]
        if u > v:
            u, v = v, u
        ppi_set.add((u, v))

    # Also register any Decagon genes not present in PPI so ZERO Decagon links are dropped
    drug_map: Dict[str, int] = {}
    dt_set = set()
    n_dec_genes_in_ppi = set()
    n_dec_genes_all = set()
    n_ppi_only = len(gene_map)
    for d_id, g_id in dec_raw:
        n_dec_genes_all.add(g_id)
        if g_id in gene_map and gene_map[g_id] < n_ppi_only:
            n_dec_genes_in_ppi.add(g_id)
        if g_id not in gene_map:
            gene_map[g_id] = len(gene_map)
        if d_id not in drug_map:
            drug_map[d_id] = len(drug_map)
        dt_set.add((drug_map[d_id], gene_map[g_id]))

    n_genes = len(gene_map)
    n_drugs = len(drug_map)
    ppi_arr = np.array(sorted(ppi_set), dtype=np.int64)
    rows = np.concatenate([ppi_arr[:, 0], ppi_arr[:, 1]])
    cols = np.concatenate([ppi_arr[:, 1], ppi_arr[:, 0]])
    A_ppi = sp_sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_genes, n_genes))
    dt_edges = np.array(sorted(dt_set), dtype=np.int64)

    return {
        "n_drugs": n_drugs,
        "n_genes": n_genes,
        "n_ppi_edges": len(ppi_arr),
        "n_dt_edges": len(dt_edges),
        "n_decagon_genes_total": len(n_dec_genes_all),
        "n_decagon_genes_in_ppi": len(n_dec_genes_in_ppi),
        "gene_overlap_pct": round(100.0 * len(n_dec_genes_in_ppi) / max(len(n_dec_genes_all), 1), 1),
        "A_ppi": A_ppi,
        "dt_edges": dt_edges,
    }
