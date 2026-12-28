"""Amino-acid encoding, DMS table/PDB I/O, and mutational-order splitting (zero leakage).

Strictly 20-amino-acid protein alphabet (NO reverse complement).
"""
from __future__ import annotations

import csv
import gzip
from pathlib import Path
import numpy as np

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
IDX_TO_AA = list(AA_ALPHABET)
N_AA = 20

# Standard physical amino-acid descriptors (normalized ~[-1, 1]):
# [Kyte-Doolittle hydropathy, net charge at pH 7, side-chain volume, polarity, aromaticity]
_RAW_PROPS = {
    "A": (1.8, 0.0, 88.6, 8.1, 0.0),
    "C": (2.5, 0.0, 108.5, 5.5, 0.0),
    "D": (-3.5, -1.0, 111.1, 13.0, 0.0),
    "E": (-3.5, -1.0, 138.4, 12.3, 0.0),
    "F": (2.8, 0.0, 189.9, 5.2, 1.0),
    "G": (-0.4, 0.0, 60.1, 9.0, 0.0),
    "H": (-3.2, 0.1, 153.2, 10.4, 1.0),
    "I": (4.5, 0.0, 166.7, 5.2, 0.0),
    "K": (-3.9, 1.0, 168.6, 11.3, 0.0),
    "L": (3.8, 0.0, 166.7, 4.9, 0.0),
    "M": (1.9, 0.0, 162.9, 5.7, 0.0),
    "N": (-3.5, 0.0, 114.1, 11.6, 0.0),
    "P": (-1.6, 0.0, 112.7, 8.0, 0.0),
    "Q": (-3.5, 0.0, 143.8, 10.5, 0.0),
    "R": (-4.5, 1.0, 173.4, 10.5, 0.0),
    "S": (-0.8, 0.0, 89.0, 9.2, 0.0),
    "T": (-0.7, 0.0, 116.1, 8.6, 0.0),
    "V": (4.2, 0.0, 140.0, 5.9, 0.0),
    "W": (-0.9, 0.0, 227.8, 5.4, 1.0),
    "Y": (-1.3, 0.0, 193.6, 6.2, 1.0),
}
_PROP_MAT = np.array([_RAW_PROPS[a] for a in AA_ALPHABET], dtype=np.float32)
_PROP_MAT = (_PROP_MAT - _PROP_MAT.mean(axis=0, keepdims=True)) / np.maximum(_PROP_MAT.std(axis=0, keepdims=True), 1e-6)
AA_PROPS = _PROP_MAT  # (20, 5)


def encode_aa_indices(seqs) -> np.ndarray:
    """List of equal-length AA strings -> int64 array (N, L) with values 0..19."""
    N = len(seqs)
    L = len(seqs[0])
    out = np.zeros((N, L), dtype=np.int64)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            out[i, j] = AA_TO_IDX[ch]
    return out


def encode_aa_onehot(seqs) -> np.ndarray:
    """List of equal-length AA strings -> float32 array (N, 20, L)."""
    idx = encode_aa_indices(seqs)
    N, L = idx.shape
    oh = np.zeros((N, N_AA, L), dtype=np.float32)
    rows = np.repeat(np.arange(N), L)
    cols = np.tile(np.arange(L), N)
    oh[rows, idx.ravel(), cols] = 1.0
    return oh


def encode_aa_delta_indices(seqs, wt_seq: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (idx (N, L), is_mut (N, L) bool) relative to WT sequence."""
    idx = encode_aa_indices(seqs)
    wt_idx = encode_aa_indices([wt_seq])[0]
    return idx, (idx != wt_idx[None, :])


def apply_mutations(wt_seq: str, muts: list[tuple[int, str]]) -> str:
    """Apply 0-indexed (pos, alt_aa) mutations to wt_seq."""
    arr = list(wt_seq)
    for pos, alt in muts:
        arr[pos] = alt
    return "".join(arr)


def parse_mutant_code(code: str, wt_seq: str, one_indexed: bool = True) -> str:
    """Parse standard DMS mutant string like 'A12V:K27E' (or 'WT') into full AA sequence."""
    c = code.strip()
    if not c or c.upper() == "WT":
        return wt_seq
    arr = list(wt_seq)
    for tok in c.replace(",", ":").replace(";", ":").split(":"):
        tok = tok.strip()
        if not tok:
            continue
        wt_aa, alt_aa = tok[0].upper(), tok[-1].upper()
        pos = int(tok[1:-1]) - (1 if one_indexed else 0)
        if not (0 <= pos < len(arr)):
            raise ValueError(f"Position {pos} out of range for {tok}")
        if arr[pos] != wt_aa:
            raise ValueError(f"WT mismatch at {tok}: expected {wt_aa}, found {arr[pos]}")
        arr[pos] = alt_aa
    return "".join(arr)


def seq_to_mutant_code(seq: str, wt_seq: str, one_indexed: bool = True) -> str:
    muts = [f"{w}{i + (1 if one_indexed else 0)}{a}" for i, (w, a) in enumerate(zip(wt_seq, seq)) if w != a]
    return ":".join(muts) if muts else "WT"


def hamming_orders(seqs, wt_seq: str) -> np.ndarray:
    """Return integer mutational order (number of substitutions vs WT) for each sequence."""
    _, is_mut = encode_aa_delta_indices(seqs, wt_seq)
    return is_mut.sum(axis=1).astype(np.int32)


def load_dms_table(path: Path | str, wt_seq: str | None = None):
    """Load standard ProteinGym/DMS CSV or TSV (`mutated_sequence`+`DMS_score`, or `mutant`+score).

    Returns (seqs, y, wt_seq).
    """
    p = Path(path)
    op = gzip.open if str(p).endswith(".gz") else open
    delim = "\t" if str(p).endswith((".tsv", ".tsv.gz")) else ","
    seqs, ys = [], []
    with op(p, "rt") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        fields = set(reader.fieldnames or [])
        seq_col = next((c for c in ("mutated_sequence", "sequence", "seq") if c in fields), None)
        mut_col = next((c for c in ("mutant", "mutations", "variant") if c in fields), None)
        y_col = next((c for c in ("DMS_score", "score", "fitness", "y", "ddG") if c in fields), None)
        if y_col is None or (seq_col is None and mut_col is None):
            raise ValueError(f"Cannot infer sequence/score columns from {fields}")
        for row in reader:
            try:
                yv = float(row[y_col])
            except (ValueError, TypeError):
                continue
            if seq_col is not None:
                s = row[seq_col].strip().upper()
            else:
                if wt_seq is None:
                    raise ValueError("wt_seq required when table uses mutant codes instead of full sequences")
                s = parse_mutant_code(row[mut_col], wt_seq)
            if set(s) <= set(AA_ALPHABET):
                seqs.append(s)
                ys.append(yv)
    if wt_seq is None and seqs:
        # Infer WT as modal consensus residue per position
        idx = encode_aa_indices(seqs)
        wt_seq = "".join(IDX_TO_AA[int(np.bincount(idx[:, j], minlength=N_AA).argmax())] for j in range(idx.shape[1]))
    return seqs, np.asarray(ys, dtype=np.float64), wt_seq


def load_pdb_distance_matrix(pdb_path: Path | str, chain: str | None = None) -> np.ndarray:
    """Parse C-beta (C-alpha for Gly) pairwise heavy-atom Euclidean distance matrix (L, L) in Angstroms."""
    coords = []
    seen_res = {}
    with open(pdb_path) as fh:
        for ln in fh:
            if not ln.startswith("ATOM  "):
                continue
            ch = ln[21].strip()
            if chain is not None and ch != chain:
                continue
            atom = ln[12:16].strip()
            resname = ln[17:20].strip()
            resseq = ln[22:27].strip()
            want = "CA" if resname == "GLY" else "CB"
            if atom == want or (atom == "CA" and resseq not in seen_res):
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
                seen_res[resseq] = (atom == want, xyz)
    for k in seen_res:
        coords.append(seen_res[k][1])
    arr = np.stack(coords, axis=0)
    diff = arr[:, None, :] - arr[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def split_dms_mutational_order(
    seqs,
    y,
    wt_seq: str,
    double_train_frac: float = 0.45,
    double_val_frac: float = 0.20,
    seed: int = 42,
):
    """Strict zero-leakage DMS split testing higher-order epistasis generalization.

    - WT + 85% of single mutants + `double_train_frac` of double mutants -> TRAIN
    - 15% of singles + `double_val_frac` of doubles -> VAL
    - Remaining unseen double mutants + ALL triple/higher-order mutants -> TEST

    Guarantees zero duplicate sequences across splits.
    """
    rng = np.random.default_rng(seed)
    # Deduplicate sequences (average scores if repeated)
    uniq_map = {}
    for s, v in zip(seqs, y):
        uniq_map.setdefault(s, []).append(float(v))
    u_seqs = list(uniq_map.keys())
    u_y = np.array([np.mean(uniq_map[s]) for s in u_seqs], dtype=np.float64)
    orders = hamming_orders(u_seqs, wt_seq)

    tr_idx, va_idx, te_idx = [], [], []
    # WT always in train
    wt_i = np.flatnonzero(orders == 0)
    tr_idx.extend(wt_i.tolist())

    # Singles: 85% train, 15% val
    s1 = rng.permutation(np.flatnonzero(orders == 1))
    n1_tr = int(round(0.85 * len(s1)))
    tr_idx.extend(s1[:n1_tr].tolist())
    va_idx.extend(s1[n1_tr:].tolist())

    # Doubles: split into train / val / unseen test
    s2 = rng.permutation(np.flatnonzero(orders == 2))
    n2_tr = int(round(double_train_frac * len(s2)))
    n2_va = int(round(double_val_frac * len(s2)))
    tr_idx.extend(s2[:n2_tr].tolist())
    va_idx.extend(s2[n2_tr : n2_tr + n2_va].tolist())
    te_idx.extend(s2[n2_tr + n2_va :].tolist())

    # All triples and higher-order mutants go strictly to held-out TEST (epistasis extrapolation!)
    s3p = np.flatnonzero(orders >= 3)
    te_idx.extend(s3p.tolist())

    def _gather(idxs):
        return [u_seqs[i] for i in idxs], u_y[idxs], orders[idxs]

    return {
        "train": _gather(tr_idx),
        "val": _gather(va_idx),
        "test": _gather(te_idx),
    }
