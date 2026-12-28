"""Locked Zero-Leakage Benchmarks for Meta-Self-Abstractor.

Tracks:
  - M1 (Meta-Train): Abstract from within (zero priors, 16 Zipf PWMs incl. 6 rare,
      2 epistatic pairs, correlated neutral decoy flanks, 1-bp SNV + clutter).
  - M2 (Meta-Train): Minimal-damage feature injection (6 accurate priors + 2 corrupted
      exception priors + 2 null decoy priors + 6 hidden novel/rare motifs).
  - M3 (Real DNA): DREAM 2022 yeast random promoters (sample-starved N=8,000 reservoir sample).
  - M4 (Locked Cold Cross-Modality Meta-Test): Real human GRB2 C-SH3 combinatorial DMS
      (56-aa 20-AA protein, mutational-order split predicting 2,400 unseen doubles).
"""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
import numpy as np
import torch

DNA_ALPHABET = "ACGT"
DNA_TO_IDX = {b: i for i, b in enumerate(DNA_ALPHABET)}
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}

# Universal physical descriptors per AA: hydropathy, charge, volume, polarity, aromaticity
AA_PROPS = np.array([
    [ 1.8,  0.0,  0.25, 0.0, 0.0],  # A
    [ 2.5,  0.0,  0.40, 0.2, 0.0],  # C
    [-3.5, -1.0,  0.45, 1.0, 0.0],  # D
    [-3.5, -1.0,  0.60, 1.0, 0.0],  # E
    [ 2.8,  0.0,  0.85, 0.0, 1.0],  # F
    [-0.4,  0.0,  0.05, 0.0, 0.0],  # G
    [-3.2,  0.5,  0.70, 0.8, 1.0],  # H
    [ 4.5,  0.0,  0.75, 0.0, 0.0],  # I
    [-3.9,  1.0,  0.80, 1.0, 0.0],  # K
    [ 3.8,  0.0,  0.75, 0.0, 0.0],  # L
    [ 1.9,  0.0,  0.72, 0.1, 0.0],  # M
    [-3.5,  0.0,  0.48, 0.9, 0.0],  # N
    [-1.6,  0.0,  0.42, 0.1, 0.0],  # P
    [-3.5,  0.0,  0.62, 0.9, 0.0],  # Q
    [-4.5,  1.0,  0.88, 1.0, 0.0],  # R
    [-0.8,  0.0,  0.30, 0.7, 0.0],  # S
    [-0.7,  0.0,  0.45, 0.6, 0.0],  # T
    [ 4.2,  0.0,  0.58, 0.0, 0.0],  # V
    [-0.9,  0.0,  1.00, 0.2, 1.0],  # W
    [-1.3,  0.0,  0.88, 0.5, 1.0],  # Y
], dtype=np.float32)
AA_PROPS = (AA_PROPS - AA_PROPS.mean(axis=0)) / (AA_PROPS.std(axis=0) + 1e-6)


def rc_dna(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def onehot_dna(seqs: list[str]) -> np.ndarray:
    """Encode list of equal-length DNA strings -> (N, 4, L) float32."""
    n = len(seqs)
    L = len(seqs[0])
    arr = np.zeros((n, 4, L), dtype=np.float32)
    lut = np.full(128, -1, dtype=np.int8)
    for ch, idx in DNA_TO_IDX.items():
        lut[ord(ch)] = idx
        lut[ord(ch.lower())] = idx
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(n, L)
    codes = lut[raw]
    for b in range(4):
        arr[:, b, :] = (codes == b).astype(np.float32)
    return arr


def onehot_protein(seqs: list[str], wt_seq: str) -> np.ndarray:
    """Encode 20-AA protein sequences as (N, 25, L): 20 one-hot delta from WT + 5 physical delta."""
    n = len(seqs)
    L = len(wt_seq)
    lut = np.full(128, 0, dtype=np.int8)
    for ch, idx in AA_TO_IDX.items():
        lut[ord(ch)] = idx
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(n, L)
    codes = lut[raw]
    wt_codes = lut[np.frombuffer(wt_seq.encode("ascii"), dtype=np.uint8)]
    oh = np.zeros((n, 20, L), dtype=np.float32)
    for a in range(20):
        oh[:, a, :] = (codes == a).astype(np.float32)
    # Subtract WT one-hot so WT = 0 everywhere (clean delta representation, preserves linear/nonlinear info)
    wt_oh = np.zeros((1, 20, L), dtype=np.float32)
    wt_oh[0, wt_codes, np.arange(L)] = 1.0
    delta_oh = oh - wt_oh
    # 5 physical descriptor deltas (N, 5, L)
    phys = AA_PROPS[codes].transpose(0, 2, 1) - AA_PROPS[wt_codes].T[None, :, :]
    return np.concatenate([delta_oh, phys], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- Synthetic DNA Oracle (Tracks M1 & M2)

# 16 well-separated 8-bp motif consensuses (min pairwise Hamming >= 3 across RC)
_CONSENSUSES_16 = [
    # 4 dominant motifs (idx 0..3)
    "CACGTGAC", "TGACTCAT", "CCGGAAGT", "GGGCGGAG",
    # 6 medium motifs (idx 4..9)
    "TATAATAG", "CCAATCAG", "TGACGTCA", "AGGTCAAG", "GATAAGAT", "CATGTTGC",
    # 6 rare motifs (idx 10..15)
    "ACGTCGCG", "TTCCTAGA", "GCTAGCAA", "CAGCTGTT", "ATGCGATC", "GTACGTAC",
]

# 2 null decoy motifs for Track M2 (distinct from the 16 active motifs)
_NULL_PRIORS_2 = ["CCATGGTC", "AGATCTCG"]


def _consensus_to_pwm(cons: str, sharpness: float = 0.86) -> np.ndarray:
    """Create a degenerate (4, W) probability PWM and log-odds score matrix."""
    W = len(cons)
    off = (1.0 - sharpness) / 3.0
    probs = np.full((4, W), off, dtype=np.float32)
    for j, ch in enumerate(cons):
        probs[DNA_TO_IDX[ch], j] = sharpness
    return probs


def _corrupt_consensus(cons: str, positions=(2, 5)) -> str:
    """Create a shifted/mutated prior consensus (exception motif in Track M2)."""
    chars = list(cons)
    rot = {"A": "C", "C": "G", "G": "T", "T": "A"}
    for p in positions:
        chars[p] = rot[chars[p]]
    return "".join(chars)


def _pwm_logodds(probs: np.ndarray) -> np.ndarray:
    return np.log2(np.maximum(probs, 1e-4) / 0.25).astype(np.float32)


def _scan_pwm_occupancy(oh: np.ndarray, logodds: np.ndarray, thr: float = 7.5, beta: float = 1.2) -> np.ndarray:
    """Boltzmann max-site occupancy across both strands for (N, 4, L) -> (N,)."""
    # oh: (N, 4, L), logodds: (4, W)
    W = logodds.shape[1]
    L = oh.shape[2]
    rc_lo = logodds[::-1, ::-1].copy()
    # Fast vectorized sliding dot product via torch conv1d
    x = torch.from_numpy(oh)
    w = torch.from_numpy(np.stack([logodds, rc_lo], axis=0))  # (2, 4, W)
    scores = torch.nn.functional.conv1d(x, w)  # (N, 2, L-W+1)
    # Soft occupancy per site, summed across sequence (clamped at 1.5 for realistic saturation)
    occ = torch.sigmoid(beta * (scores - thr)).sum(dim=(1, 2)).clamp(max=1.5)
    return occ.numpy().astype(np.float32)


def _sample_motif_seq(rng: np.random.Generator, probs: np.ndarray, rc_prob: float = 0.5) -> str:
    W = probs.shape[1]
    idx = [int(rng.choice(4, p=probs[:, j])) for j in range(W)]
    s = "".join(DNA_ALPHABET[i] for i in idx)
    return rc_dna(s) if rng.random() < rc_prob else s


class SyntheticDNAOracle:
    """Exact ground-truth sequence-to-expression oracle for Tracks M1 and M2."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed + 999)
        self.pwms = [_consensus_to_pwm(c, sharpness=0.88 if i < 4 else (0.87 if i < 10 else 0.90))
                     for i, c in enumerate(_CONSENSUSES_16)]
        self.logodds = [_pwm_logodds(p) for p in self.pwms]
        # True linear weights: dominant (large + moderate), medium, rare (substantial effect when present!)
        self.weights = np.array([
            +2.4, -2.1, +1.9, +1.7,              # 4 dominant
            +1.3, -1.2, +1.1, +1.0, -1.1, +0.9,  # 6 medium
            +1.6, -1.5, +1.4, -1.4, +1.3, +1.2,  # 6 rare (strong local effect, low prevalence!)
        ], dtype=np.float32)
        # Zipf-like implantation rates
        self.rates = np.array([
            0.42, 0.38, 0.35, 0.32,
            0.16, 0.14, 0.13, 0.12, 0.11, 0.10,
            0.038, 0.035, 0.032, 0.030, 0.028, 0.025,
        ], dtype=np.float32)
        # 2 pairwise epistatic interactions
        self.epistasis = [(0, 1, +1.5), (2, 4, -1.3)]
        self.noise_std = 0.25
        self._rng = rng

    def evaluate_noiseless(self, oh: np.ndarray) -> np.ndarray:
        N = oh.shape[0]
        occs = np.stack([_scan_pwm_occupancy(oh, lo) for lo in self.logodds], axis=1)  # (N, 16)
        y = occs @ self.weights
        for a, b, w_ab in self.epistasis:
            y = y + w_ab * (occs[:, a] * occs[:, b])
        # Mild global nonlinear saturation (soft-Boltzmann ceiling)
        y = 4.5 * np.tanh(y / 4.5)
        return y.astype(np.float32)

    def generate_dataset(self, n: int, L: int = 80, seed: int = 0) -> tuple[list[str], np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        seqs = []
        for _ in range(n):
            # Sample sequence with mild GC heterogeneity; correlated decoy GC burst when motif 0/1 present!
            has_dom0 = rng.random() < self.rates[0]
            has_dom1 = rng.random() < self.rates[1]
            # Correlated neutral GC decoy flank: high-GC background correlated with dom0!
            gc = 0.64 if has_dom0 else (0.36 if has_dom1 else 0.50)
            p_bg = np.array([(1.0 - gc) / 2, gc / 2, gc / 2, (1.0 - gc) / 2])
            arr = list(rng.choice(list(DNA_ALPHABET), size=L, p=p_bg))
            occupied = np.zeros(L, dtype=bool)
            for m_idx in range(16):
                do_plant = has_dom0 if m_idx == 0 else (has_dom1 if m_idx == 1 else (rng.random() < self.rates[m_idx]))
                if not do_plant:
                    continue
                ms = _sample_motif_seq(rng, self.pwms[m_idx])
                W = len(ms)
                for _try in range(15):
                    pos = int(rng.integers(2, L - W - 2))
                    if not occupied[pos : pos + W].any():
                        arr[pos : pos + W] = list(ms)
                        occupied[pos : pos + W] = True
                        break
            seqs.append("".join(arr))
        oh = onehot_dna(seqs)
        y_clean = self.evaluate_noiseless(oh)
        y = y_clean + rng.normal(0.0, self.noise_std, size=n).astype(np.float32)
        return seqs, oh, y

    def build_interventions(self, L: int = 80, seed: int = 12345) -> dict:
        """Build exact matched interventional tests: per-motif (dominant/med/rare), null priors, and 1-bp SNVs."""
        rng = np.random.default_rng(seed)
        n_bg = 24
        bgs = ["".join(rng.choice(list(DNA_ALPHABET), size=L)) for _ in range(n_bg)]
        oh_bg = onehot_dna(bgs)
        y_bg = self.evaluate_noiseless(oh_bg)

        # Per-motif interventional delta (implant consensus at center of neutral background)
        motif_deltas_true = []
        motif_oh_ins = []
        pos0 = L // 2 - 4
        for m_idx, cons in enumerate(_CONSENSUSES_16):
            ins_seqs = [s[:pos0] + cons + s[pos0 + len(cons) :] for s in bgs]
            oh_ins = onehot_dna(ins_seqs)
            y_ins = self.evaluate_noiseless(oh_ins)
            motif_oh_ins.append(oh_ins)
            motif_deltas_true.append(float(np.mean(y_ins - y_bg)))

        # Null prior interventions
        null_oh_ins = []
        for cons in _NULL_PRIORS_2:
            ins_seqs = [s[:pos0] + cons + s[pos0 + len(cons) :] for s in bgs]
            null_oh_ins.append(onehot_dna(ins_seqs))

        # 1-bp SNV test: 20 sequences containing 2 motifs each; mutate every position (active + neutral flank)
        snv_wt_seqs = []
        snv_mut_seqs = []
        snv_is_flank = []
        for i in range(18):
            arr = list(rng.choice(list(DNA_ALPHABET), size=L))
            m_a = i % 16
            m_b = (i * 5 + 3) % 16
            p_a, p_b = 14, 52
            arr[p_a : p_a + 8] = list(_CONSENSUSES_16[m_a])
            arr[p_b : p_b + 8] = list(_CONSENSUSES_16[m_b])
            wt = "".join(arr)
            # Sample 16 active positions + 24 neutral flank positions per sequence
            active_pos = list(range(p_a, p_a + 8)) + list(range(p_b, p_b + 8))
            flank_pos = list(range(2, 10)) + list(range(28, 44))
            for pos in active_pos + flank_pos:
                wt_b = wt[pos]
                alt_b = DNA_ALPHABET[(DNA_TO_IDX[wt_b] + 1 + (pos % 3)) % 4]
                snv_wt_seqs.append(wt)
                snv_mut_seqs.append(wt[:pos] + alt_b + wt[pos + 1 :])
                snv_is_flank.append(pos in flank_pos)

        oh_snv_wt = onehot_dna(snv_wt_seqs)
        oh_snv_mut = onehot_dna(snv_mut_seqs)
        snv_delta_true = self.evaluate_noiseless(oh_snv_mut) - self.evaluate_noiseless(oh_snv_wt)
        return {
            "oh_bg": oh_bg,
            "motif_oh_ins": motif_oh_ins,
            "motif_deltas_true": np.array(motif_deltas_true, dtype=np.float32),
            "null_oh_ins": null_oh_ins,
            "oh_snv_wt": oh_snv_wt,
            "oh_snv_mut": oh_snv_mut,
            "snv_delta_true": snv_delta_true,
            "snv_is_flank": np.array(snv_is_flank, dtype=bool),
        }


def build_track_m1(seed: int = 0, n_train: int = 4000, n_val: int = 1000, n_test: int = 1500) -> dict:
    """Track M1: Abstract from Within (zero priors, long-tailed Zipf PWMs + decoys)."""
    oracle = SyntheticDNAOracle(seed=seed)
    tr_s, tr_x, tr_y = oracle.generate_dataset(n_train, seed=seed * 100 + 1)
    va_s, va_x, va_y = oracle.generate_dataset(n_val, seed=seed * 100 + 2)
    te_s, te_x, te_y = oracle.generate_dataset(n_test, seed=seed * 100 + 3)
    inter = oracle.build_interventions(seed=seed * 100 + 4)
    return {
        "name": "M1_abstract_from_within",
        "in_channels": 4,
        "seq_len": 80,
        "rc_equivariant": True,
        "noise_std": oracle.noise_std,
        "train": (tr_x, tr_y, tr_s),
        "val": (va_x, va_y, va_s),
        "test": (te_x, te_y, te_s),
        "priors": None,  # Zero priors!
        "interventions": inter,
    }


def build_track_m2(seed: int = 0, n_train: int = 4000, n_val: int = 1000, n_test: int = 1500) -> dict:
    """Track M2: Minimal-Damage Feature Injection (6 accurate + 2 corrupted + 2 null priors + 6 hidden novel)."""
    data = build_track_m1(seed=seed, n_train=n_train, n_val=n_val, n_test=n_test)
    data["name"] = "M2_minimal_damage_inject"
    # Build 10 supplied prior PWMs:
    #   - 6 accurate: indices 0, 1, 2, 4, 5, 6
    #   - 2 corrupted exceptions: indices 3, 7 (2 core positions mutated!)
    #   - 2 null decoys: _NULL_PRIORS_2 (zero true effect!)
    # Hidden novel motifs NOT in priors: indices 8, 9 (medium) + 10, 11, 12, 13, 14, 15 (all 6 rare!)
    prior_logodds = []
    for idx in (0, 1, 2, 4, 5, 6):
        prior_logodds.append(_pwm_logodds(_consensus_to_pwm(_CONSENSUSES_16[idx], sharpness=0.87)))
    for idx in (3, 7):
        corrupted = _corrupt_consensus(_CONSENSUSES_16[idx], positions=(2, 5))
        prior_logodds.append(_pwm_logodds(_consensus_to_pwm(corrupted, sharpness=0.87)))
    for cons in _NULL_PRIORS_2:
        prior_logodds.append(_pwm_logodds(_consensus_to_pwm(cons, sharpness=0.87)))
    data["priors"] = np.stack(prior_logodds, axis=0).astype(np.float32)  # (10, 4, 8)
    data["prior_meta"] = {
        "accurate_motif_idx": [0, 1, 2, 4, 5, 6],
        "corrupted_motif_idx": [3, 7],
        "hidden_novel_idx": [8, 9, 10, 11, 12, 13, 14, 15],
        "n_null_priors": 2,
    }
    return data


# --------------------------------------------------------------------------- Track M3: Real DREAM Yeast Promoters

def load_track_m3_dream_yeast(
    n_train: int = 8000,
    n_val: int = 1500,
    n_test: int = 2500,
    seed: int = 42,
    data_dir: Path = Path("/workspace/steric_gpu/data/priority2/dream_official"),
) -> dict:
    """Uniform reservoir sample from official DREAM 2022 yeast random promoters (zero leakage)."""
    rng = np.random.default_rng(seed)

    def _sample_file(path: Path, max_n: int, trim_flanks: bool = True):
        res = []
        seen = 0
        valid = set("ACGT")
        with open(path, "r") as fh:
            for ln in fh:
                parts = ln.strip().split()
                if len(parts) < 2:
                    continue
                s = parts[0].upper()
                # DREAM promoters have fixed 17-bp 5' and 13-bp 3' vector flanks around 80-bp variable core
                if trim_flanks and len(s) == 110:
                    s = s[17:97]
                if len(s) != 80 or not (set(s) <= valid):
                    continue
                y = float(parts[1])
                seen += 1
                if len(res) < max_n:
                    res.append((s, y))
                else:
                    j = int(rng.integers(0, seen))
                    if j < max_n:
                        res[j] = (s, y)
                # Cap scan at 250k lines for speed while remaining uniformly distributed
                if seen >= 250000:
                    break
        return res

    tr_rows = _sample_file(data_dir / "train.txt", n_train + 500)
    va_te_rows = _sample_file(data_dir / "val.txt", n_val + n_test + 500)
    # Canonical-RC deduplication across train and val/test
    seen_canon = set()
    tr_clean = []
    for s, y in tr_rows:
        c = min(s, rc_dna(s))
        if c not in seen_canon:
            seen_canon.add(c)
            tr_clean.append((s, y))
        if len(tr_clean) >= n_train:
            break
    va_clean, te_clean = [], []
    for s, y in va_te_rows:
        c = min(s, rc_dna(s))
        if c in seen_canon:
            continue
        seen_canon.add(c)
        if len(va_clean) < n_val:
            va_clean.append((s, y))
        elif len(te_clean) < n_test:
            te_clean.append((s, y))
        else:
            break

    def _pack(rows):
        seqs = [r[0] for r in rows]
        y = np.array([r[1] for r in rows], dtype=np.float32)
        return onehot_dna(seqs), y, seqs

    tr_x, tr_y, tr_s = _pack(tr_clean)
    va_x, va_y, va_s = _pack(va_clean)
    te_x, te_y, te_s = _pack(te_clean)
    # Standardize target using TRAIN stats only
    mu, sd = float(tr_y.mean()), float(tr_y.std() + 1e-6)
    tr_y = (tr_y - mu) / sd
    va_y = (va_y - mu) / sd
    te_y = (te_y - mu) / sd
    return {
        "name": "M3_real_dream_yeast_N8k",
        "in_channels": 4,
        "seq_len": 80,
        "rc_equivariant": False,  # Promoters are directional relative to TSS!
        "noise_std": None,
        "train": (tr_x, tr_y, tr_s),
        "val": (va_x, va_y, va_s),
        "test": (te_x, te_y, te_s),
        "priors": None,
        "interventions": None,
    }


# --------------------------------------------------------------------------- Track M4: LOCKED COLD CROSS-MODALITY META-TEST (GRB2-SH3 Protein DMS)

def load_track_m4_grb2_dms(
    seed: int = 42,
    csv_path: Path = Path(
        "/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/"
        "DMS_ProteinGym_substitutions/GRB2_HUMAN_Faure_2021.csv"
    ),
) -> dict:
    """Locked cold cross-modality meta-test: 56-aa human GRB2 C-SH3 combinatorial DMS.

    Mutational-order zero-leakage split:
      - train: 85% of singles + 4,400 doubles
      - val  : 15% of singles + 1,200 doubles
      - test : 2,400 completely unseen double mutants
    """
    rng = np.random.default_rng(seed)
    # Domain slice residues 159..214 (1-indexed -> 158:214 0-indexed, length 56)
    singles, doubles = [], []
    wt_votes = [{} for _ in range(56)]
    with open(csv_path, "r") as fh:
        rdr = csv.DictReader(fh)
        for row in rdr:
            mut = row["mutant"].strip()
            seq = row["mutated_sequence"].strip()[158:214]
            if len(seq) != 56 or not (set(seq) <= set(AA_ALPHABET)):
                continue
            y = float(row["DMS_score"])
            parts = mut.split(":")
            for p in parts:
                pos = int(p[1:-1]) - 159
                if 0 <= pos < 56:
                    wt_votes[pos][p[0]] = wt_votes[pos].get(p[0], 0) + 1
            if len(parts) == 1:
                singles.append((seq, y))
            elif len(parts) == 2:
                doubles.append((seq, y))

    # Reconstruct exact 56-aa WT sequence from consensus of unmutated positions / mutant WT chars
    wt_chars = []
    sample_seq = singles[0][0]
    for i in range(56):
        if wt_votes[i]:
            wt_chars.append(max(wt_votes[i].items(), key=lambda kv: kv[1])[0])
        else:
            wt_chars.append(sample_seq[i])
    wt_seq = "".join(wt_chars)

    rng.shuffle(singles)
    rng.shuffle(doubles)
    n_s_tr = int(0.85 * len(singles))
    tr_rows = singles[:n_s_tr] + doubles[:4400]
    va_rows = singles[n_s_tr:] + doubles[4400:5600]
    te_rows = doubles[5600:8000]

    def _pack(rows):
        seqs = [r[0] for r in rows]
        y = np.array([r[1] for r in rows], dtype=np.float32)
        return onehot_protein(seqs, wt_seq), y, seqs

    tr_x, tr_y, tr_s = _pack(tr_rows)
    va_x, va_y, va_s = _pack(va_rows)
    te_x, te_y, te_s = _pack(te_rows)
    mu, sd = float(tr_y.mean()), float(tr_y.std() + 1e-6)
    tr_y = (tr_y - mu) / sd
    va_y = (va_y - mu) / sd
    te_y = (te_y - mu) / sd
    return {
        "name": "M4_cold_protein_grb2_sh3",
        "in_channels": 25,
        "seq_len": 56,
        "rc_equivariant": False,
        "noise_std": None,
        "wt_seq": wt_seq,
        "train": (tr_x, tr_y, tr_s),
        "val": (va_x, va_y, va_s),
        "test": (te_x, te_y, te_s),
        "priors": None,
        "interventions": None,
    }


# --------------------------------------------------------------------------- Standardized Evaluation (4 Co-Equal Metrics)

def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def calibrated_gaussian_nll(y_val: np.ndarray, pred_val: np.ndarray, y_test: np.ndarray, pred_test: np.ndarray) -> float:
    """Proper scoring rule: Gaussian NLL (nats/sample) with variance calibrated strictly on val split."""
    var = max(float(np.mean((y_val - pred_val) ** 2)), 1e-6)
    mse_te = float(np.mean((y_test - pred_test) ** 2))
    return 0.5 * (math.log(2.0 * math.pi * var) + mse_te / var)


def evaluate_predictions(
    predict_fn,
    track: dict,
    model_stats: dict,
    loop_stats: dict,
) -> dict:
    """Evaluate any model across Predictive NLL/R2, Interventional/Rare fidelity, L(M), and L(loop)."""
    va_x, va_y, _ = track["val"]
    te_x, te_y, _ = track["test"]
    p_va = predict_fn(va_x)
    p_te = predict_fn(te_x)

    mse_te = float(np.mean((te_y - p_te) ** 2))
    r2_te = 1.0 - mse_te / max(float(np.var(te_y)), 1e-12)
    r_te = pearson_r(te_y, p_te)
    nll_te = calibrated_gaussian_nll(va_y, p_va, te_y, p_te)

    # Two-part MDL proxy in bits on test set (data bits + amortized parameter bits)
    # 1 nat = 1 / ln(2) bits; each active float parameter coded at ~8 effective bits (standard MDL proxy)
    n_te = len(te_y)
    data_bits_per_sample = nll_te / math.log(2.0)
    eff_params = int(model_stats["eff_params"])
    model_bits = eff_params * 8.0
    total_mdl_bits_per_sample = data_bits_per_sample + model_bits / max(len(track["train"][1]), 1)

    res = {
        "test_r2": round(r2_te, 4),
        "test_r": round(r_te, 4),
        "test_nll": round(nll_te, 4),
        "mdl_bits_per_sample": round(total_mdl_bits_per_sample, 4),
        "eff_params": eff_params,
        "eff_K": int(model_stats.get("eff_K", 0)),
        "total_params": int(model_stats.get("total_params", eff_params)),
        "K_loop": int(loop_stats["K_loop"]),
        "S_outer": int(loop_stats["S_outer"]),
        "N_aux": int(loop_stats["N_aux"]),
        "wall_sec": round(float(loop_stats["wall_sec"]), 2),
    }

    inter = track.get("interventions")
    if inter is not None:
        p_bg = predict_fn(inter["oh_bg"])
        pred_deltas = []
        for oh_ins in inter["motif_oh_ins"]:
            pred_deltas.append(float(np.mean(predict_fn(oh_ins) - p_bg)))
        pred_deltas = np.array(pred_deltas, dtype=np.float32)
        true_deltas = inter["motif_deltas_true"]

        # Rare motifs: indices 10..15
        rare_true = true_deltas[10:]
        rare_pred = pred_deltas[10:]
        rare_r = pearson_r(rare_true, rare_pred)
        rare_ratio = rare_pred / np.where(np.abs(rare_true) > 1e-6, rare_true, 1.0)
        rare_rec = float(np.mean((rare_ratio >= 0.45) & (rare_ratio <= 1.55)))
        all_rec = float(np.mean(((pred_deltas / true_deltas) >= 0.45) & ((pred_deltas / true_deltas) <= 1.55)))

        # 1-bp SNV calibration & neutral-flank clutter
        p_wt = predict_fn(inter["oh_snv_wt"])
        p_mut = predict_fn(inter["oh_snv_mut"])
        snv_pred = p_mut - p_wt
        snv_true = inter["snv_delta_true"]
        flank_mask = inter["snv_is_flank"]
        snv_r = pearson_r(snv_true, snv_pred)
        clutter = float(np.mean(np.abs(snv_pred[flank_mask])))

        res.update({
            "rare_r": round(rare_r, 4),
            "rare_rec": round(rare_rec, 4),
            "all_rec": round(all_rec, 4),
            "snv_r": round(snv_r, 4),
            "clutter": round(clutter, 4),
        })

        # Track M2 extra diagnostics: corrupted exceptions, hidden novels, null-prior leak
        pmeta = track.get("prior_meta")
        if pmeta is not None:
            exc_idx = pmeta["corrupted_motif_idx"]
            hid_idx = pmeta["hidden_novel_idx"]
            exc_ratio = pred_deltas[exc_idx] / true_deltas[exc_idx]
            exc_rec = float(np.mean((exc_ratio >= 0.45) & (exc_ratio <= 1.55)))
            exc_err = float(np.mean(np.abs(pred_deltas[exc_idx] - true_deltas[exc_idx])))
            hid_r = pearson_r(true_deltas[hid_idx], pred_deltas[hid_idx])
            hid_rec = float(np.mean(((pred_deltas[hid_idx] / true_deltas[hid_idx]) >= 0.45) &
                                    ((pred_deltas[hid_idx] / true_deltas[hid_idx]) <= 1.55)))
            null_leaks = [abs(float(np.mean(predict_fn(oh_n) - p_bg))) for oh_n in inter["null_oh_ins"]]
            res.update({
                "exc_rec": round(exc_rec, 4),
                "exc_mae": round(exc_err, 4),
                "hidden_novel_r": round(hid_r, 4),
                "hidden_novel_rec": round(hid_rec, 4),
                "null_leak": round(float(np.mean(null_leaks)), 4),
            })

    return res
