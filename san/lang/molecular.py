"""Pure-Python SMILES Molecular Graph Parser, Bemis-Murcko Scaffold Extractor, and
Topological Distance / Cycle-Basis Self-Abstracting Molecular Language (`san/lang/molecular.py`).

ZERO RDKit dependency, ZERO torch dependency at import!
Strictly consumes ONLY raw SMILES strings (ignoring all precomputed CSV descriptors like MW,
PSA, NumRings, ESOL predicted) and builds typed molecular graphs `(A, W_bond_order, X_atom)`
plus first-principles graph-language primitives directly addressing **LangV4 Wall 2**:
  1. `FIXPOINT_WEIGHTED_MINPLUS` (exact all-pairs shortest-path topological distance matrix `D`):
     molecular topological diameter, Wiener index, mean distance, polar-polar intramolecular
     H-bond proximity (`d_ij in {3, 4, 5}`), and polar-vs-hydrophobic spatial dispersion.
  2. `CYCLE_BASIS` (exact minimum cycle basis via graph theory):
     per-atom ring membership, smallest ring size (`<=5`, `6`, `>=7`), **fused-ring junction atoms**
     (atoms shared by >= 2 independent rings — directly targeting polycyclic steroids/PAHs/pesticides!),
     and aromatic vs aliphatic ring counts.
  3. Nonlinear outer pooled compositions (`DIV_SAFE`, `LOG1P`, `MUL`) discovered via split-half
     FHS stability screening + untouched `val_confirm` Kraft-MDL!
"""
from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np


_ATOMIC_MASS: Dict[str, float] = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45,
    "As": 74.922, "Se": 78.971, "Br": 79.904, "I": 126.904,
}
_ATOMIC_NUM: Dict[str, int] = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "Si": 14, "P": 15, "S": 16, "Cl": 17, "As": 33, "Se": 34, "Br": 35, "I": 53,
}
_STD_VALENCE: Dict[str, Tuple[int, ...]] = {
    "B": (3,), "C": (4,), "N": (3, 5), "O": (2,), "F": (1,),
    "Si": (4,), "P": (3, 5), "S": (2, 4, 6), "Cl": (1,), "Br": (1,), "I": (1,),
}
_ORGANIC_TWO = ("Cl", "Br", "Si", "Se", "As")
_AROMATIC_SET = set("bcnops")


@dataclass
class MolecularGraph:
    """Pure graph representation of one molecule parsed strictly from SMILES."""

    smiles: str
    y: float
    scaffold_id: str
    atoms: List[str]            # element symbol per heavy atom
    is_aromatic: np.ndarray     # (V,) float64 0/1
    n_hydrogens: np.ndarray     # (V,) float64 implicit + explicit Hs
    A: np.ndarray               # (V, V) binary covalent adjacency
    W: np.ndarray               # (V, V) bond order (1.0, 1.5, 2.0, 3.0)
    X_local: np.ndarray         # (6, V) 6 elementary local atom channels (same as LangV4!)
    formal_charge: np.ndarray = None  # (V,) float64 parsed formal charge from SMILES brackets
    X_rich: np.ndarray = None         # (16, V) elementary local atom channels (element, charge, hybrid, H, ring)


def _parse_bracket_charge(rest: str) -> float:
    """Parse SMILES bracket formal charge (e.g. '+', '-', '+2', '-2', '++', '--')."""
    if "+" in rest:
        idx = rest.find("+")
        if idx + 1 < len(rest) and rest[idx + 1].isdigit():
            return float(int(rest[idx + 1]))
        return float(rest.count("+"))
    if "-" in rest:
        idx = rest.find("-")
        if idx + 1 < len(rest) and rest[idx + 1].isdigit():
            return -float(int(rest[idx + 1]))
        return -float(rest.count("-"))
    return 0.0


def parse_smiles_to_graph(smiles: str, y: float = 0.0) -> Optional[MolecularGraph]:
    """Parse a SMILES string into a `MolecularGraph` without RDKit."""
    s = smiles.strip()
    if not s:
        return None

    atoms: List[str] = []
    arom: List[bool] = []
    explicit_h: List[Optional[int]] = []
    charges: List[float] = []
    edges: List[Tuple[int, int, float]] = []

    stack: List[int] = []
    ring_open: Dict[int, Tuple[int, Optional[float]]] = {}
    prev_atom: Optional[int] = None
    pending_bond: Optional[float] = None

    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "(":
            if prev_atom is not None:
                stack.append(prev_atom)
            i += 1
            continue
        if ch == ")":
            if stack:
                prev_atom = stack.pop()
            pending_bond = None
            i += 1
            continue
        if ch == ".":
            prev_atom = None
            pending_bond = None
            i += 1
            continue
        if ch in "-=#:/\\":
            if ch == "-":
                pending_bond = 1.0
            elif ch == "=":
                pending_bond = 2.0
            elif ch == "#":
                pending_bond = 3.0
            elif ch == ":":
                pending_bond = 1.5
            else:
                # cis/trans stereo bond '/' or '\' -> single bond
                pending_bond = 1.0
            i += 1
            continue
        if ch == "%" or ch.isdigit():
            if ch == "%" and i + 2 < n:
                rnum = int(s[i + 1 : i + 3])
                i += 3
            else:
                rnum = int(ch)
                i += 1
            if prev_atom is None:
                continue
            if rnum in ring_open:
                u, b_open = ring_open.pop(rnum)
                bo = pending_bond if pending_bond is not None else b_open
                if bo is None:
                    bo = 1.5 if (arom[u] and arom[prev_atom]) else 1.0
                if u != prev_atom:
                    edges.append((u, prev_atom, bo))
            else:
                ring_open[rnum] = (prev_atom, pending_bond)
            pending_bond = None
            continue

        # Parse atom (bracketed or organic subset)
        is_ar = False
        exp_h: Optional[int] = None
        f_chg = 0.0
        if ch == "[":
            end = s.find("]", i + 1)
            if end < 0:
                return None
            tok = s[i + 1 : end]
            i = end + 1
            # Strip leading isotope digits
            j = 0
            while j < len(tok) and tok[j].isdigit():
                j += 1
            # Extract element symbol
            if j + 1 < len(tok) and tok[j : j + 2] in _ATOMIC_MASS:
                elem = tok[j : j + 2]
                j += 2
            elif j < len(tok) and tok[j].lower() in _AROMATIC_SET and tok[j].islower():
                elem = tok[j].upper()
                is_ar = True
                j += 1
            elif j < len(tok) and tok[j].upper() in _ATOMIC_MASS:
                elem = tok[j].upper()
                j += 1
            else:
                return None
            # Check explicit H count & formal charge inside bracket (e.g., [nH], [CH2], [NH3+], [O-])
            rest = tok[j:]
            f_chg = _parse_bracket_charge(rest)
            h_idx = rest.find("H")
            if h_idx >= 0:
                if h_idx + 1 < len(rest) and rest[h_idx + 1].isdigit():
                    exp_h = int(rest[h_idx + 1])
                else:
                    exp_h = 1
            else:
                exp_h = 0
        else:
            if i + 1 < n and s[i : i + 2] in _ORGANIC_TWO:
                elem = s[i : i + 2]
                i += 2
            elif ch in _AROMATIC_SET:
                elem = ch.upper()
                is_ar = True
                i += 1
            elif ch in _ATOMIC_MASS:
                elem = ch
                i += 1
            else:
                # Skip unknown stereo markers
                i += 1
                continue

        idx = len(atoms)
        atoms.append(elem)
        arom.append(is_ar)
        explicit_h.append(exp_h)
        charges.append(f_chg)

        if prev_atom is not None:
            bo = pending_bond
            if bo is None:
                bo = 1.5 if (arom[prev_atom] and is_ar) else 1.0
            edges.append((prev_atom, idx, bo))
        prev_atom = idx
        pending_bond = None

    V = len(atoms)
    if V == 0:
        return None

    A = np.zeros((V, V), dtype=np.float64)
    W = np.zeros((V, V), dtype=np.float64)
    for u, v, bo in edges:
        A[u, v] = A[v, u] = 1.0
        W[u, v] = W[v, u] = max(W[u, v], float(bo))

    # Compute implicit hydrogen counts via standard valence rules
    n_h = np.zeros(V, dtype=np.float64)
    bo_sum = np.sum(W, axis=1)
    for idx in range(V):
        if explicit_h[idx] is not None:
            n_h[idx] = float(explicit_h[idx])
        else:
            elem = atoms[idx]
            if arom[idx]:
                # Aromatic C has 1 H if degree == 2 (and no exocyclic double bond), aromatic N/O/S without [nH] has 0
                if elem == "C":
                    n_h[idx] = max(0.0, 4.0 - math.ceil(bo_sum[idx]))
                else:
                    n_h[idx] = 0.0
            else:
                vals = _STD_VALENCE.get(elem, (0,))
                bs = int(round(bo_sum[idx]))
                chosen = vals[-1]
                for v_ok in vals:
                    if v_ok >= bs:
                        chosen = v_ok
                        break
                n_h[idx] = float(max(0, chosen - bs))

    # Exact graph cycle membership & Bemis-Murcko scaffold via networkx
    G = nx.Graph()
    for idx in range(V):
        G.add_node(idx, elem=atoms[idx], arom=arom[idx])
    for u, v, bo in edges:
        G.add_edge(u, v, bo=round(bo, 1))

    cycles = nx.cycle_basis(G)
    in_ring = np.zeros(V, dtype=np.float64)
    for cyc in cycles:
        for u in cyc:
            in_ring[u] = 1.0

    # Bemis-Murcko scaffold: iteratively prune all degree-1 terminal atoms until only rings + linkers remain!
    H_scaf = G.copy()
    while True:
        leaves = [u for u, deg in H_scaf.degree() if deg <= 1]
        if not leaves:
            break
        H_scaf.remove_nodes_from(leaves)
    if H_scaf.number_of_nodes() == 0:
        scaffold_id = f"ACYCLIC_{V // 3}"
    else:
        # Canonical Weisfeiler-Lehman graph hash over scaffold atom types + bond orders (order-invariant!)
        for u in H_scaf.nodes():
            H_scaf.nodes[u]["lbl"] = f"{H_scaf.nodes[u]['elem']}_{int(H_scaf.nodes[u]['arom'])}"
        for u, v in H_scaf.edges():
            H_scaf.edges[u, v]["elbl"] = str(H_scaf.edges[u, v]["bo"])
        scaffold_id = nx.weisfeiler_lehman_graph_hash(H_scaf, edge_attr="elbl", node_attr="lbl", iterations=4)

    # Build 6 elementary local atom channels (exact match to LangV4 Frontier 4!)
    X_loc = np.zeros((6, V), dtype=np.float64)
    f_chg_arr = np.array(charges, dtype=np.float64)
    # Build 16 elementary local atom channels (zero external descriptors: element, formal charge,
    # pure valence hybridization sp/sp2/sp3, aromaticity, H count, ring membership, degree)
    X_rich = np.zeros((16, V), dtype=np.float64)
    max_bo = np.max(W, axis=1) if V > 0 else np.zeros(0)
    n_dbl = np.sum(W >= 1.9, axis=1)
    deg = np.sum(A, axis=1)

    for idx in range(V):
        el = atoms[idx]
        z = _ATOMIC_NUM.get(el, 6)
        X_loc[0, idx] = _ATOMIC_MASS.get(el, 12.011) / 12.0
        X_loc[1, idx] = 1.0 if z in (7, 8) else 0.0
        X_loc[2, idx] = 1.0 if z in (9, 15, 16, 17, 35, 53) else 0.0
        X_loc[3, idx] = 1.0 if arom[idx] else 0.0
        X_loc[4, idx] = n_h[idx] / 3.0
        X_loc[5, idx] = in_ring[idx]

        # Rich elementary channels (0..7 element groups, 8=charge, 9=arom, 10=H/3, 11=ring, 12=sp, 13=sp2, 14=sp3, 15=deg/4)
        is_sp = (max_bo[idx] >= 2.8) or (n_dbl[idx] >= 2)
        is_sp2 = (not is_sp) and (arom[idx] or max_bo[idx] >= 1.9)
        is_sp3 = (not is_sp) and (not is_sp2)
        X_rich[0, idx] = 1.0 if el == "C" else 0.0
        X_rich[1, idx] = 1.0 if el == "N" else 0.0
        X_rich[2, idx] = 1.0 if el == "O" else 0.0
        X_rich[3, idx] = 1.0 if el == "F" else 0.0
        X_rich[4, idx] = 1.0 if el in ("Cl", "Br", "I") else 0.0
        X_rich[5, idx] = 1.0 if el == "S" else 0.0
        X_rich[6, idx] = 1.0 if el == "P" else 0.0
        X_rich[7, idx] = _ATOMIC_MASS.get(el, 12.011) / 12.0
        X_rich[8, idx] = f_chg_arr[idx]
        X_rich[9, idx] = 1.0 if arom[idx] else 0.0
        X_rich[10, idx] = n_h[idx] / 3.0
        X_rich[11, idx] = in_ring[idx]
        X_rich[12, idx] = 1.0 if is_sp else 0.0
        X_rich[13, idx] = 1.0 if is_sp2 else 0.0
        X_rich[14, idx] = 1.0 if is_sp3 else 0.0
        X_rich[15, idx] = deg[idx] / 4.0

    return MolecularGraph(
        smiles=s,
        y=float(y),
        scaffold_id=scaffold_id,
        atoms=atoms,
        is_aromatic=np.array(arom, dtype=np.float64),
        n_hydrogens=n_h,
        A=A,
        W=W,
        X_local=X_loc,
        formal_charge=f_chg_arr,
        X_rich=X_rich,
    )


def load_moleculenet_csv_pure_python(
    csv_path: Path,
    *,
    smiles_col: str = "smiles",
    target_col: str = "expt",
) -> List[MolecularGraph]:
    """Load any MoleculeNet CSV strictly from `(smiles_col, target_col)` with ZERO RDKit/precomputed descriptors."""
    mols: List[MolecularGraph] = []
    with open(csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            raw_y = row.get(target_col, "").strip()
            raw_s = row.get(smiles_col, "").strip()
            if not raw_y or not raw_s:
                continue
            mg = parse_smiles_to_graph(raw_s, y=float(raw_y))
            if mg is not None:
                mols.append(mg)
    return mols


def load_esol_molecules_pure_python(csv_path: Path) -> List[MolecularGraph]:
    """Load all real ESOL molecules strictly from `(smiles, measured log solubility)` columns."""
    return load_moleculenet_csv_pure_python(
        csv_path,
        smiles_col="smiles",
        target_col="measured log solubility in mols per litre",
    )


def scaffold_disjoint_split(
    scaffolds: Sequence[str],
    seed: int = 42,
    frac_tr: float = 0.70,
    frac_cf: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Balanced Bemis-Murcko scaffold-disjoint 70/15/15 split with strict ZERO scaffold overlap."""
    rng = np.random.default_rng(seed * 41 + 7)
    by_scaf: Dict[str, List[int]] = {}
    for idx, sc in enumerate(scaffolds):
        by_scaf.setdefault(sc, []).append(idx)

    items = list(by_scaf.items())
    rng.shuffle(items)
    items.sort(key=lambda kv: len(kv[1]), reverse=True)

    N = len(scaffolds)
    targets = [frac_tr * N, frac_cf * N, (1.0 - frac_tr - frac_cf) * N]
    bins: List[List[int]] = [[], [], []]
    for sc, grp in items:
        def _score(bi: int) -> float:
            rem = targets[bi] - len(bins[bi])
            over = max(0.0, (len(bins[bi]) + len(grp)) - targets[bi] * 1.25)
            return rem / max(targets[bi], 1.0) - 2.0 * over / max(targets[bi], 1.0)
        jit = rng.uniform(-0.08, 0.08, size=3) if len(grp) <= 40 else np.zeros(3)
        best_b = int(np.argmax([_score(i) + float(jit[i]) for i in range(3)]))
        bins[best_b].extend(grp)

    idx_tr, idx_cf, idx_te = bins[0], bins[1], bins[2]
    s_tr = {scaffolds[i] for i in idx_tr}
    s_cf = {scaffolds[i] for i in idx_cf}
    s_te = {scaffolds[i] for i in idx_te}
    assert len(s_tr & s_cf) == 0 and len(s_tr & s_te) == 0 and len(s_cf & s_te) == 0
    return np.array(idx_tr, dtype=np.int64), np.array(idx_cf, dtype=np.int64), np.array(idx_te, dtype=np.int64)


# ==============================================================================
# 2. First-Principles Topological Distance (FIXPOINT_MINPLUS) & Cycle-Basis Primitives!
# ==============================================================================
def extract_molecular_graph_primitives(mols: Sequence[MolecularGraph]) -> Dict[str, Any]:
    """Compute exact graph-language feature libraries for all controlled arms:
      - `bag_of_atoms`: 12 features (SUM + MEAN of 6 elementary local atom channels; no edges!)
      - `lang_v4_local`: 1- and 2-hop local message-passing + pairwise local products (LangV4 baseline)
      - `unified_topocycle`: Full Pillar 3 library adding:
          * `FIXPOINT_MINPLUS` all-pairs shortest-path matrix `D` (diameter, Wiener index, mean path,
            polar-polar intramolecular H-bond proximity `d in {3,4,5}`, hydrophobic spatial span!)
          * `CYCLE_BASIS` minimum cycle basis (smallest ring size 5 / 6 / >=7, fused-ring junction
            atoms shared by >=2 rings, aromatic vs aliphatic ring counts, bridgehead/rotatable-bond
            non-ring single-bond counts!)
          * Nonlinear outer pooled compositions (`DIV_SAFE`, `LOG1P`, `SQRT`, pairwise products!)
    """
    N = len(mols)
    bag_rows: List[np.ndarray] = []
    v4_rows: List[np.ndarray] = []
    topo_rows: List[np.ndarray] = []
    fused_flags = np.zeros(N, dtype=bool)

    v4_names: List[str] = []
    topo_names: List[str] = []

    for idx_m, m in enumerate(mols):
        V = len(m.atoms)
        A = m.A
        W = m.W
        X = m.X_local  # (6, V): [mass, polar_ON, heavy_nonpolar, arom, H/3, in_ring]
        deg = np.sum(A, axis=1)
        A_norm = A / np.maximum(deg, 1.0)[:, None]

        # --- Arm 1: Bag of Atoms (no graph edges!) ---
        s_loc = np.sum(X, axis=1)
        m_loc = np.mean(X, axis=1)
        bag_rows.append(np.concatenate([s_loc, m_loc]))

        # --- Arm 2: LangV4-style local 1-2 hop message passing ---
        nbr_sum = (A @ X.T).T         # (6, V)
        nbr_mean = (A_norm @ X.T).T   # (6, V)
        w_nbr = (W @ X.T).T           # (6, V)
        w2_nbr = (W @ w_nbr.T).T      # (6, V)
        # Local chemical environment products (node-level before SUM/MEAN pooling)
        x0, x1, x2, x3, x4, x5 = X[0], X[1], X[2], X[3], X[4], X[5]
        # Carbon/nonpolar atom indicator & H-bond donor indicator (polar_ON * H)
        is_c = ((x1 < 0.5) & (x2 < 0.5)).astype(np.float64)
        hbd = x1 * (x4 > 0.05).astype(np.float64)      # N-H or O-H
        hbd_h = x1 * x4                                 # total polar H
        polar_dbl = x1 * (np.max(W, axis=1) >= 1.9).astype(np.float64)  # C=O, N=O, etc.
        arom_c = x3 * is_c
        aliph_c = (1.0 - x3) * is_c
        nonpolar_mass = x0 * (1.0 - x1)
        local_node_fields = [
            ("mass", x0), ("polar", x1), ("halS", x2), ("arom", x3), ("H", x4), ("ring", x5),
            ("is_C", is_c), ("hbd", hbd), ("hbd_H", hbd_h), ("polar_dbl", polar_dbl),
            ("arom_C", arom_c), ("aliph_C", aliph_c), ("nonpolar_mass", nonpolar_mass),
            ("polar*nbr_H", x1 * nbr_sum[4]),
            ("polar*w_nbr_C", x1 * (W @ is_c)),
            ("arom*w_nbr_arom", x3 * w_nbr[3]),
            ("halS*arom", x2 * x3),
            ("halS*aliph", x2 * (1.0 - x3)),
            ("mass*ring", x0 * x5),
            ("mass*arom", x0 * x3),
            ("deg", deg),
            ("w_deg", np.sum(W, axis=1)),
            ("polar*deg", x1 * deg),
            ("arom*deg", x3 * deg),
            ("nbr_polar*is_C", (A @ x1) * is_c),          # carbons directly bonded to O/N (less hydrophobic!)
            ("hydrophobic_C", is_c * (A @ x1 < 0.5).astype(np.float64)),  # pure hydrocarbon carbons!
            ("nbr2_polar*is_C", (A @ (A @ x1)) * is_c),
            ("w2_polar", w2_nbr[1]),
        ]
        v4_vals: List[float] = []
        v4_n_loc: List[str] = []
        for fnm, fld in local_node_fields:
            v4_vals.append(float(np.sum(fld)))
            v4_vals.append(float(np.mean(fld)))
            v4_n_loc.extend([f"SUM({fnm})", f"MEAN({fnm})"])
        v4_rows.append(np.array(v4_vals, dtype=np.float64))
        if idx_m == 0:
            v4_names = v4_n_loc

        # --- Arm 3: Exact Topological Distance (`FIXPOINT_MINPLUS`) & `CYCLE_BASIS` Primitives! ---
        # 3a. Exact all-pairs shortest-path via Floyd-Warshall / min-plus fixpoint on A
        INF = 1e6
        D = np.where(A > 0.5, 1.0, INF)
        np.fill_diagonal(D, 0.0)
        for k_v in range(V):
            D = np.minimum(D, D[:, k_v : k_v + 1] + D[k_v : k_v + 1, :])
        finite_mask = D < (INF * 0.5)
        D_fin = np.where(finite_mask, D, 0.0)

        diameter = float(np.max(D_fin)) if V > 1 else 0.0
        ecc = np.max(D_fin, axis=1)
        radius = float(np.min(ecc)) if V > 1 else 0.0
        wiener = 0.5 * float(np.sum(D_fin))
        n_pairs = max(0.5 * float(np.sum(finite_mask) - V), 1.0)
        mean_path = wiener / n_pairs

        # Polar-polar topological proximity (intramolecular H-bond / polar clustering d in {3, 4, 5}!)
        polar_idx = np.flatnonzero(x1 > 0.5)
        n_polar = len(polar_idx)
        intra_hbond_pairs = 0.0
        polar_mean_dist = 0.0
        if n_polar >= 2:
            D_pp = D_fin[np.ix_(polar_idx, polar_idx)]
            tri_pp = D_pp[np.triu_indices(n_polar, k=1)]
            intra_hbond_pairs = float(np.sum((tri_pp >= 2.5) & (tri_pp <= 5.5)))
            polar_mean_dist = float(np.mean(tri_pp))

        # Hydrophobic (pure C + halogen) spatial span & Wiener index!
        hp_idx = np.flatnonzero((x1 < 0.5) & ((A @ x1) < 0.5))
        if len(hp_idx) >= 2:
            D_hp = D_fin[np.ix_(hp_idx, hp_idx)]
            hp_diam = float(np.max(D_hp))
            hp_wiener = 0.5 * float(np.sum(D_hp))
        else:
            hp_diam = 0.0
            hp_wiener = 0.0

        # 3b. Exact Minimum Cycle Basis (`CYCLE_BASIS`: ring sizes, fused-ring junctions, rotatable bonds!)
        G = nx.Graph()
        G.add_nodes_from(range(V))
        us, vs = np.nonzero(np.triu(A, k=1))
        for u, v in zip(us, vs):
            G.add_edge(int(u), int(v))
        mcb = nx.minimum_cycle_basis(G)
        ring_cnt = np.zeros(V, dtype=np.float64)
        min_ring_sz = np.zeros(V, dtype=np.float64)
        n_rings_tot = float(len(mcb))
        n_rings_5 = 0.0
        n_rings_6 = 0.0
        n_rings_7p = 0.0
        n_arom_rings = 0.0
        n_aliph_rings = 0.0
        ring_edges = set()
        for cyc in mcb:
            sz = len(cyc)
            if sz <= 5:
                n_rings_5 += 1.0
            elif sz == 6:
                n_rings_6 += 1.0
            else:
                n_rings_7p += 1.0
            if np.mean(x3[cyc]) > 0.6:
                n_arom_rings += 1.0
            else:
                n_aliph_rings += 1.0
            for u in cyc:
                ring_cnt[u] += 1.0
                if min_ring_sz[u] == 0.0 or sz < min_ring_sz[u]:
                    min_ring_sz[u] = float(sz)
            # Mark all edges within the cycle subgraph as ring edges
            sub_g = G.subgraph(cyc)
            for eu, ev in sub_g.edges():
                ring_edges.add((min(eu, ev), max(eu, ev)))

        fused_atoms = (ring_cnt >= 2.0).astype(np.float64)
        n_fused = float(np.sum(fused_atoms))
        fused_flags[idx_m] = (n_fused >= 2.0) or (n_rings_tot >= 3.0)

        # Graph-theoretic rotatable bonds: single non-ring bonds between non-terminal (deg >= 2) heavy atoms!
        n_rot_bonds = 0.0
        for u, v in zip(us, vs):
            if W[u, v] < 1.2 and (int(u), int(v)) not in ring_edges and deg[u] >= 2.0 and deg[v] >= 2.0:
                n_rot_bonds += 1.0

        # Non-ring terminal atoms & degree-3/4 branching (sp3 steric compactness!)
        n_branch_34 = float(np.sum((deg >= 3.0) & (x3 < 0.5) & (is_c > 0.5)))
        n_arom_ch = float(np.sum((x3 > 0.5) & (is_c > 0.5) & (x4 > 0.1)))
        n_arom_sub = float(np.sum((x3 > 0.5) & (is_c > 0.5) & (x4 <= 0.1)))
        # Approximate pure-graph polar vs nonpolar atom-environment counts
        sum_mass = float(np.sum(x0))
        sum_polar = float(np.sum(x1))
        sum_hal = float(np.sum(x2))
        sum_arom = float(np.sum(x3))
        sum_h = float(np.sum(x4))
        sum_hbd = float(np.sum(hbd))
        sum_hp_c = float(np.sum(is_c * (A @ x1 < 0.5).astype(np.float64)))
        sum_nonpolar_mass = float(np.sum(nonpolar_mass))
        # Pure-graph chlorine/bromine/iodine vs fluorine distinction via atomic mass (>2.0 = Cl/Br/I)
        sum_heavy_hal = float(np.sum((x2 > 0.5) & (x0 > 2.2)))
        sum_f = float(np.sum((x2 > 0.5) & (x0 < 2.0)))
        # Exposed hydrophobic surface proxy: hydrophobic carbons weighted by (4 - deg) + heavy halogens
        hp_exposed = float(np.sum(is_c * (A @ x1 < 0.5).astype(np.float64) * np.maximum(4.0 - deg, 0.5)))

        topo_extras = [
            ("MINPLUS_DIAM", diameter),
            ("MINPLUS_RADIUS", radius),
            ("LOG1P_WIENER", math.log1p(wiener)),
            ("MINPLUS_MEAN_PATH", mean_path),
            ("INTRA_HBOND_D35", intra_hbond_pairs),
            ("POLAR_MEAN_DIST", polar_mean_dist),
            ("HP_DIAM", hp_diam),
            ("LOG1P_HP_WIENER", math.log1p(hp_wiener)),
            ("CYCLE_N_RINGS", n_rings_tot),
            ("CYCLE_N_R5", n_rings_5),
            ("CYCLE_N_R6", n_rings_6),
            ("CYCLE_N_R7P", n_rings_7p),
            ("CYCLE_N_AROM_RINGS", n_arom_rings),
            ("CYCLE_N_ALIPH_RINGS", n_aliph_rings),
            ("CYCLE_FUSED_ATOMS", n_fused),
            ("GRAPH_ROT_BONDS", n_rot_bonds),
            ("GRAPH_SP3_BRANCH", n_branch_34),
            ("AROM_CH", n_arom_ch),
            ("AROM_SUB_C", n_arom_sub),
            ("HEAVY_HAL_ClBrI", sum_heavy_hal),
            ("LIGHT_HAL_F", sum_f),
            ("HP_EXPOSED", hp_exposed),
            # Nonlinear outer ratio & log compositions (`DIV_SAFE`, `LOG1P`, `MUL`!)
            ("DIV_SAFE(polar,mass)", sum_polar / (1.0 + sum_mass)),
            ("DIV_SAFE(hbd,mass)", sum_hbd / (1.0 + sum_mass)),
            ("DIV_SAFE(arom,V)", sum_arom / float(V)),
            ("DIV_SAFE(hp_c,V)", sum_hp_c / float(V)),
            ("DIV_SAFE(fused,V)", n_fused / float(V)),
            ("DIV_SAFE(polar,1+hp_c)", sum_polar / (1.0 + sum_hp_c)),
            ("DIV_SAFE(intra_hb,1+polar)", intra_hbond_pairs / (1.0 + sum_polar)),
            ("LOG1P(mass)", math.log1p(sum_mass)),
            ("LOG1P(nonpolar_mass)", math.log1p(sum_nonpolar_mass)),
            ("LOG1P(polar)", math.log1p(sum_polar)),
            ("LOG1P(hp_c)", math.log1p(sum_hp_c)),
            ("SQRT(V)", math.sqrt(float(V))),
            ("MUL(arom_rings,LOG1P_DIAM)", n_arom_rings * math.log1p(diameter)),
            ("MUL(fused,LOG1P_mass)", n_fused * math.log1p(sum_mass)),
            ("MUL(nonpolar_mass,DIV_arom)", sum_nonpolar_mass * (sum_arom / float(V))),
            ("MUL(polar,LOG1P_DIAM)", sum_polar * math.log1p(diameter)),
            ("MUL(hal,arom_rings)", sum_heavy_hal * (1.0 + n_arom_rings)),
            ("MUL(hbd,polar)", sum_hbd * sum_polar),
            ("MUL(rot_bonds,LOG1P_mass)", n_rot_bonds * math.log1p(sum_mass)),
        ]
        t_vals = v4_vals + [val for _, val in topo_extras]
        topo_rows.append(np.array(t_vals, dtype=np.float64))
        if idx_m == 0:
            topo_names = v4_n_loc + [nm for nm, _ in topo_extras]

    return {
        "bag_of_atoms": np.vstack(bag_rows),
        "lang_v4_local": np.vstack(v4_rows),
        "lang_v4_names": v4_names,
        "unified_topocycle": np.vstack(topo_rows),
        "unified_topocycle_names": topo_names,
        "is_polycyclic_fused": fused_flags,
        "y": np.array([m.y for m in mols], dtype=np.float64),
        "scaffolds": [m.scaffold_id for m in mols],
    }


# ==============================================================================
# 3. Ionization-State, Hybridization & Electronic-Subgraph Primitives (Cracks LangV5 Wall 1!)
# ==============================================================================
def extract_molecular_electronic_primitives(mols: Sequence[MolecularGraph]) -> Dict[str, Any]:
    """Extend `extract_molecular_graph_primitives` with elementary 1-to-2-hop formal-charge,
    valence hybridization (`sp/sp2/sp3`), pH-7.4 acid/base ionization-state graph predicates
    (carboxylic acid, tetrazole, basic aliphatic amine, amidine/guanidine, amide, sulfonamide,
    aniline, pyridine, phenol, alcohol, ether, nitro, nitrile, halogen types), and APSP
    ionizable-to-hydrophobic spatial shielding (`FIXPOINT_MINPLUS`).

    Strictly pure graph predicates from SMILES (ZERO RDKit, ZERO precomputed descriptors!).
    """
    base = extract_molecular_graph_primitives(mols)
    N = len(mols)
    elec_rows: List[np.ndarray] = []
    elec_names: List[str] = []

    for idx_m, m in enumerate(mols):
        V = len(m.atoms)
        A = m.A
        W = m.W
        deg = np.sum(A, axis=1)
        max_bo = np.max(W, axis=1) if V > 0 else np.zeros(0)
        n_dbl = np.sum(W >= 1.9, axis=1)
        arom = m.is_aromatic
        n_h = m.n_hydrogens
        q = m.formal_charge if m.formal_charge is not None else np.zeros(V, dtype=np.float64)

        is_c = np.array([1.0 if a == "C" else 0.0 for a in m.atoms], dtype=np.float64)
        is_n = np.array([1.0 if a == "N" else 0.0 for a in m.atoms], dtype=np.float64)
        is_o = np.array([1.0 if a == "O" else 0.0 for a in m.atoms], dtype=np.float64)
        is_s = np.array([1.0 if a == "S" else 0.0 for a in m.atoms], dtype=np.float64)
        is_p = np.array([1.0 if a == "P" else 0.0 for a in m.atoms], dtype=np.float64)
        is_f = np.array([1.0 if a == "F" else 0.0 for a in m.atoms], dtype=np.float64)
        is_cl = np.array([1.0 if a == "Cl" else 0.0 for a in m.atoms], dtype=np.float64)
        is_br = np.array([1.0 if a == "Br" else 0.0 for a in m.atoms], dtype=np.float64)
        is_i = np.array([1.0 if a == "I" else 0.0 for a in m.atoms], dtype=np.float64)
        is_hal_heavy = is_cl + is_br + is_i
        is_polar = is_n + is_o

        # Pure valence hybridization
        is_sp = ((max_bo >= 2.8) | (n_dbl >= 2)).astype(np.float64)
        is_sp2 = ((is_sp < 0.5) & ((arom > 0.5) | (max_bo >= 1.9))).astype(np.float64)
        is_sp3 = ((is_sp < 0.5) & (is_sp2 < 0.5)).astype(np.float64)

        # Double-bond & single-bond adjacency matrices
        W_dbl = (W >= 1.9).astype(np.float64)
        W_trp = (W >= 2.8).astype(np.float64)
        W_sng = ((W >= 0.9) & (W < 1.3)).astype(np.float64)

        # 1-hop elementary functional-group graph predicates (ZERO external SMARTS library!)
        is_carbonyl_c = is_c * ((W_dbl @ is_o) >= 0.5).astype(np.float64)
        is_thiocarbonyl_c = is_c * ((W_dbl @ is_s) >= 0.5).astype(np.float64)
        is_carbonyl_o = is_o * ((W_dbl @ is_c) >= 0.5).astype(np.float64)
        is_sulfonyl_s = is_s * ((W_dbl @ is_o) >= 1.5).astype(np.float64)
        is_sulfoxide_s = is_s * ((W_dbl @ is_o) >= 0.5).astype(np.float64) * (1.0 - is_sulfonyl_s)
        is_nitro_n = is_n * (((A @ is_o) >= 1.5) & ((q > 0.5) | ((W_dbl @ is_o) >= 1.5))).astype(np.float64)

        # Acidic groups (deprotonated at pH 7.4 -> massive negative logD shift!)
        # Carboxylic acid O=C-OH or carboxylate O=C-O-, sulfonic acid S(=O)2-OH, phosphoric acid
        adj_carbonyl_c = (A @ is_carbonyl_c) >= 0.5
        adj_sulfonyl_s = (A @ is_sulfonyl_s) >= 0.5
        adj_p_dbl_o = (A @ (is_p * ((W_dbl @ is_o) >= 0.5))) >= 0.5
        is_carboxyl_oh = is_o * ((n_h >= 0.5) | (q < -0.5)).astype(np.float64) * adj_carbonyl_c.astype(np.float64)
        is_sulfo_phospho_oh = is_o * ((n_h >= 0.5) | (q < -0.5)).astype(np.float64) * (adj_sulfonyl_s | adj_p_dbl_o).astype(np.float64)
        # Ester / lactone O: single-bonded O (H==0) attached to carbonyl_C
        is_ester_o = is_o * (n_h < 0.5).astype(np.float64) * (is_carbonyl_o < 0.5).astype(np.float64) * adj_carbonyl_c.astype(np.float64)
        # Phenol vs aliphatic alcohol vs ether
        is_phenol_oh = is_o * (n_h >= 0.5).astype(np.float64) * (1.0 - is_carboxyl_oh) * ((A @ (is_c * arom)) >= 0.5).astype(np.float64)
        is_aliph_oh = is_o * (n_h >= 0.5).astype(np.float64) * (1.0 - is_carboxyl_oh) * (1.0 - is_phenol_oh) * (1.0 - is_sulfo_phospho_oh)
        is_ether_o = is_o * (n_h < 0.5).astype(np.float64) * (arom < 0.5).astype(np.float64) * (max_bo < 1.5).astype(np.float64) * (1.0 - is_ester_o)
        is_arom_o = is_o * arom

        # Nitrogen electronic classes (distinguishes neutral amide/aniline/sulfonamide from BASIC pH-7.4 amines!)
        adj_ewg_n = ((A @ is_carbonyl_c) >= 0.5) | ((A @ is_thiocarbonyl_c) >= 0.5) | ((A @ is_sulfonyl_s) >= 0.5)
        is_amide_n = is_n * (arom < 0.5).astype(np.float64) * ((A @ is_carbonyl_c) >= 0.5).astype(np.float64)
        is_sulfonamide_n = is_n * (arom < 0.5).astype(np.float64) * ((A @ is_sulfonyl_s) >= 0.5).astype(np.float64)
        is_nitrile_n = is_n * ((W_trp @ is_c) >= 0.5).astype(np.float64)
        # Amidine / guanidine: N attached to sp2 non-aromatic C with >= 2 N neighbors (super-basic, pKa 10-13!)
        is_amidine_c = is_c * (arom < 0.5).astype(np.float64) * (is_sp2 > 0.5).astype(np.float64) * ((A @ is_n) >= 1.5).astype(np.float64) * (1.0 - is_carbonyl_c)
        is_amidine_n = is_n * (arom < 0.5).astype(np.float64) * ((A @ is_amidine_c) >= 0.5).astype(np.float64)
        # Aniline / conjugated aryl-N (lone pair delocalized into aromatic ring -> mostly neutral at pH 7.4)
        is_aniline_n = (
            is_n * (arom < 0.5).astype(np.float64) * (max_bo < 1.5).astype(np.float64)
            * (1.0 - adj_ewg_n.astype(np.float64)) * (1.0 - is_nitro_n) * (1.0 - is_amidine_n)
            * ((A @ arom) >= 0.5).astype(np.float64)
        )
        # Basic aliphatic amine (protonated +1 at pH 7.4 -> strong hydrophilic shift!)
        is_basic_amine_n = (
            is_n * (arom < 0.5).astype(np.float64) * (max_bo < 1.5).astype(np.float64)
            * (1.0 - adj_ewg_n.astype(np.float64)) * (1.0 - is_nitro_n) * (1.0 - is_aniline_n)
            * (1.0 - is_amidine_n) * ((A @ is_o) < 0.5).astype(np.float64)
        )
        is_basic_prim_sec_n = is_basic_amine_n * (n_h >= 0.5).astype(np.float64)
        is_basic_tert_n = is_basic_amine_n * (n_h < 0.5).astype(np.float64)
        is_arom_n_hba = is_n * arom * (n_h < 0.5).astype(np.float64)
        is_arom_nh = is_n * arom * (n_h >= 0.5).astype(np.float64)
        is_imine_n = is_n * (arom < 0.5).astype(np.float64) * ((W_dbl @ is_c) >= 0.5).astype(np.float64) * (1.0 - is_amidine_n)

        # Tetrazole / acidic 5-ring (cycle with >= 4 N atoms)
        G = nx.Graph()
        G.add_nodes_from(range(V))
        us, vs = np.nonzero(np.triu(A, k=1))
        for u, v in zip(us, vs):
            G.add_edge(int(u), int(v))
        mcb = nx.minimum_cycle_basis(G)
        n_tetrazole = 0.0
        n_hetero_arom_rings = 0.0
        n_carbocyclic_arom_rings = 0.0
        n_hetero_aliph_rings = 0.0
        for cyc in mcb:
            c_idx = np.array(cyc, dtype=np.int64)
            n_n_cyc = float(np.sum(is_n[c_idx]))
            n_het_cyc = float(np.sum(is_n[c_idx] + is_o[c_idx] + is_s[c_idx]))
            is_ar_cyc = float(np.mean(arom[c_idx])) > 0.6
            if len(cyc) == 5 and n_n_cyc >= 4.0:
                n_tetrazole += 1.0
            if is_ar_cyc:
                if n_het_cyc >= 1.0:
                    n_hetero_arom_rings += 1.0
                else:
                    n_carbocyclic_arom_rings += 1.0
            else:
                if n_het_cyc >= 1.0:
                    n_hetero_aliph_rings += 1.0

        # Pure-graph carbon micro-environments (Crippen-like 1-hop electronic typing!)
        nbr_polar = A @ is_polar
        nbr2_polar = A @ nbr_polar
        c_hp_pure = is_c * (nbr_polar < 0.5).astype(np.float64) * (nbr2_polar < 0.5).astype(np.float64)
        c_hp_1hop = is_c * (nbr_polar < 0.5).astype(np.float64)
        c_polar_adj = is_c * (nbr_polar >= 0.5).astype(np.float64)
        c_sp3_hp = c_hp_1hop * is_sp3
        c_arom_hp = c_hp_1hop * arom
        c_cf3_like = is_c * ((A @ is_f) >= 2.5).astype(np.float64)  # CF3 / CF2 lipophilic fluorocarbon!
        f_arom = is_f * ((A @ arom) >= 0.5).astype(np.float64)
        cl_arom = is_cl * ((A @ arom) >= 0.5).astype(np.float64)
        br_arom = is_br * ((A @ arom) >= 0.5).astype(np.float64)
        s_arom = is_s * arom
        s_thioether = is_s * (arom < 0.5).astype(np.float64) * (is_sulfonyl_s < 0.5).astype(np.float64) * (is_sulfoxide_s < 0.5).astype(np.float64)

        # Pure-graph TPSA-like polar exposure & H-bond counts (strictly from local atom degree/H/bonds!)
        # Each exposed polar atom contributes polarity scaled by its steric openness (3 - heavy_deg) and H count
        polar_open_o = float(np.sum(is_o * (1.0 + 0.6 * n_h + 0.5 * np.maximum(2.0 - deg, 0.0))))
        polar_open_n = float(np.sum(is_n * (1.0 + 0.6 * n_h + 0.4 * np.maximum(3.0 - deg, 0.0))))
        n_acid = float(np.sum(is_carboxyl_oh) + np.sum(is_sulfo_phospho_oh) + n_tetrazole)
        n_base = float(np.sum(is_basic_amine_n) + np.sum(is_amidine_n))
        n_zwit = 1.0 if (n_acid >= 0.5 and n_base >= 0.5) else 0.0
        n_formal_abs = float(np.sum(np.abs(q)))
        n_ion_pH74 = n_acid + n_base + 0.5 * n_formal_abs
        n_hbd = float(np.sum((is_o + is_n) * (n_h >= 0.5)))
        n_hba = float(np.sum(is_o) + np.sum(is_arom_n_hba) + np.sum(is_basic_amine_n) + np.sum(is_aniline_n) + np.sum(is_imine_n) + np.sum(is_nitrile_n))

        # Exact APSP distance from ionizable centers to hydrophobic carbons (`FIXPOINT_MINPLUS`!)
        INF = 1e6
        D = np.where(A > 0.5, 1.0, INF)
        np.fill_diagonal(D, 0.0)
        for k_v in range(V):
            D = np.minimum(D, D[:, k_v : k_v + 1] + D[k_v : k_v + 1, :])
        D_fin = np.where(D < (INF * 0.5), D, 0.0)

        ion_mask = (is_carboxyl_oh + is_sulfo_phospho_oh + is_basic_amine_n + is_amidine_n + (np.abs(q) > 0.5)) > 0.5
        ion_idx = np.flatnonzero(ion_mask)
        hp_idx = np.flatnonzero(c_hp_1hop > 0.5)
        if len(ion_idx) >= 1 and len(hp_idx) >= 1:
            d_ih = D_fin[np.ix_(ion_idx, hp_idx)]
            ion_hp_mean_d = float(np.mean(d_ih))
            ion_hp_max_d = float(np.max(d_ih))
        else:
            ion_hp_mean_d = 0.0
            ion_hp_max_d = 0.0

        # Polar-polar mean inverse distance (intramolecular H-bond shielding reduces hydrophilicity!)
        pol_idx = np.flatnonzero(is_polar > 0.5)
        if len(pol_idx) >= 2:
            D_pp = D_fin[np.ix_(pol_idx, pol_idx)]
            tri = D_pp[np.triu_indices(len(pol_idx), k=1)]
            polar_inv_d = float(np.sum(1.0 / np.maximum(tri, 1.0)))
            polar_close_12 = float(np.sum(tri <= 2.5))  # 1-2 or 1-3 polar neighbors (shield each other!)
        else:
            polar_inv_d = 0.0
            polar_close_12 = 0.0

        n_c_tot = max(float(np.sum(is_c)), 1.0)
        f_sp3_c = float(np.sum(is_c * is_sp3)) / n_c_tot
        sum_c_hp = float(np.sum(c_hp_1hop))
        sum_c_pure = float(np.sum(c_hp_pure))
        sum_hal = float(np.sum(is_hal_heavy))
        sum_f = float(np.sum(is_f))
        sum_pol = float(np.sum(is_polar))
        sum_amide = float(np.sum(is_amide_n))
        sum_sulfon = float(np.sum(is_sulfonyl_s))

        elec_feats = [
            # Element counts & fractions
            ("ELEC_N_C", float(np.sum(is_c))),
            ("ELEC_N_N", float(np.sum(is_n))),
            ("ELEC_N_O", float(np.sum(is_o))),
            ("ELEC_N_S", float(np.sum(is_s))),
            ("ELEC_N_F", sum_f),
            ("ELEC_N_Cl", float(np.sum(is_cl))),
            ("ELEC_N_Br", float(np.sum(is_br))),
            ("ELEC_N_I", float(np.sum(is_i))),
            ("ELEC_FORMAL_ABS", n_formal_abs),
            # Hybridization
            ("HYB_N_SP", float(np.sum(is_sp))),
            ("HYB_N_SP2", float(np.sum(is_sp2))),
            ("HYB_N_SP3", float(np.sum(is_sp3))),
            ("HYB_FSP3_C", f_sp3_c),
            # Ionization & Acid/Base pH-7.4 state
            ("ION_CARBOXYL_OH", float(np.sum(is_carboxyl_oh))),
            ("ION_SULFO_PHOSPHO_OH", float(np.sum(is_sulfo_phospho_oh))),
            ("ION_TETRAZOLE", n_tetrazole),
            ("ION_N_ACID", n_acid),
            ("ION_BASIC_AMINE", float(np.sum(is_basic_amine_n))),
            ("ION_BASIC_PRIM_SEC", float(np.sum(is_basic_prim_sec_n))),
            ("ION_BASIC_TERT", float(np.sum(is_basic_tert_n))),
            ("ION_AMIDINE_GUAN", float(np.sum(is_amidine_n))),
            ("ION_N_BASE", n_base),
            ("ION_TOTAL_PH74", n_ion_pH74),
            ("ION_ZWITTERION", n_zwit),
            ("ION_HAS_ACID", 1.0 if n_acid >= 0.5 else 0.0),
            ("ION_HAS_BASE", 1.0 if n_base >= 0.5 else 0.0),
            # Neutral polar / resonance-stabilized functional groups
            ("FG_CARBONYL_O", float(np.sum(is_carbonyl_o))),
            ("FG_AMIDE_N", sum_amide),
            ("FG_AMIDE_NH", float(np.sum(is_amide_n * (n_h >= 0.5)))),
            ("FG_SULFONYL_S", sum_sulfon),
            ("FG_SULFOXIDE_S", float(np.sum(is_sulfoxide_s))),
            ("FG_SULFONAMIDE_N", float(np.sum(is_sulfonamide_n))),
            ("FG_NITRO_N", float(np.sum(is_nitro_n))),
            ("FG_NITRILE_N", float(np.sum(is_nitrile_n))),
            ("FG_ESTER_O", float(np.sum(is_ester_o))),
            ("FG_PHENOL_OH", float(np.sum(is_phenol_oh))),
            ("FG_ALIPH_OH", float(np.sum(is_aliph_oh))),
            ("FG_ETHER_O", float(np.sum(is_ether_o))),
            ("FG_AROM_O", float(np.sum(is_arom_o))),
            ("FG_ANILINE_N", float(np.sum(is_aniline_n))),
            ("FG_AROM_N_HBA", float(np.sum(is_arom_n_hba))),
            ("FG_AROM_NH", float(np.sum(is_arom_nh))),
            ("FG_IMINE_N", float(np.sum(is_imine_n))),
            ("FG_S_AROM", float(np.sum(s_arom))),
            ("FG_S_THIOETHER", float(np.sum(s_thioether))),
            ("FG_CF3_LIKE", float(np.sum(c_cf3_like))),
            ("FG_F_AROM", float(np.sum(f_arom))),
            ("FG_Cl_AROM", float(np.sum(cl_arom))),
            ("FG_Br_AROM", float(np.sum(br_arom))),
            # Ring heteroatom separation
            ("RING_CARB_AROM", n_carbocyclic_arom_rings),
            ("RING_HET_AROM", n_hetero_arom_rings),
            ("RING_HET_ALIPH", n_hetero_aliph_rings),
            # Carbon micro-environments & polarity/shielding
            ("C_HP_PURE_D2", sum_c_pure),
            ("C_HP_1HOP", sum_c_hp),
            ("C_POLAR_ADJ", float(np.sum(c_polar_adj))),
            ("C_SP3_HP", float(np.sum(c_sp3_hp))),
            ("C_AROM_HP", float(np.sum(c_arom_hp))),
            ("POLAR_OPEN_O", polar_open_o),
            ("POLAR_OPEN_N", polar_open_n),
            ("POLAR_HBD_GRAPH", n_hbd),
            ("POLAR_HBA_GRAPH", n_hba),
            ("POLAR_INV_DIST", polar_inv_d),
            ("POLAR_CLOSE_12", polar_close_12),
            ("ION_HP_MEAN_DIST", ion_hp_mean_d),
            ("ION_HP_MAX_DIST", ion_hp_max_d),
            # Nonlinear outer ratio & interaction compositions (pure graph!)
            ("DIV_SAFE(ion,V)", n_ion_pH74 / float(V)),
            ("DIV_SAFE(hbd+hba,V)", (n_hbd + n_hba) / float(V)),
            ("DIV_SAFE(hbd+hba,1+c_hp)", (n_hbd + n_hba) / (1.0 + sum_c_hp)),
            ("DIV_SAFE(c_hp_pure,V)", sum_c_pure / float(V)),
            ("DIV_SAFE(c_arom_hp,V)", float(np.sum(c_arom_hp)) / float(V)),
            ("DIV_SAFE(hal_heavy,V)", sum_hal / float(V)),
            ("DIV_SAFE(polar_close,1+polar)", polar_close_12 / (1.0 + sum_pol)),
            ("DIV_SAFE(het_arom,1+arom_r)", n_hetero_arom_rings / (1.0 + n_hetero_arom_rings + n_carbocyclic_arom_rings)),
            ("LOG1P(ion_ph74)", math.log1p(n_ion_pH74)),
            ("LOG1P(polar_open)", math.log1p(polar_open_o + polar_open_n)),
            ("LOG1P(c_hp_pure)", math.log1p(sum_c_pure)),
            ("MUL(ion,LOG1P_c_hp)", n_ion_pH74 * math.log1p(sum_c_hp)),
            ("MUL(has_acid,c_hp)", (1.0 if n_acid >= 0.5 else 0.0) * math.log1p(sum_c_hp)),
            ("MUL(has_base,c_hp)", (1.0 if n_base >= 0.5 else 0.0) * math.log1p(sum_c_hp)),
            ("MUL(hbd,LOG1P_V)", n_hbd * math.log1p(float(V))),
            ("MUL(amide,sulfon)", sum_amide * sum_sulfon),
            ("NET_LIPO_PROXY", (sum_c_hp + 1.2 * sum_hal + 0.3 * sum_f) - (1.8 * n_hbd + 0.9 * n_hba + 2.5 * n_ion_pH74)),
        ]
        elec_rows.append(np.array([v for _, v in elec_feats], dtype=np.float64))
        if idx_m == 0:
            elec_names = [nm for nm, _ in elec_feats]

    X_elec = np.vstack(elec_rows)
    base["unified_electronic_topocycle"] = np.hstack([base["unified_topocycle"], X_elec])
    base["unified_electronic_topocycle_names"] = list(base["unified_topocycle_names"]) + elec_names
    return base

