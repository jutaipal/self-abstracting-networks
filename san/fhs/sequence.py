"""De Novo Raw DNA Sequence Motif & Syntax Discovery via Split-Half FHS (`san.fhs.sequence`).

Zero torch dependency (pure NumPy!). Removes the supplied-motif-dictionary crutch from
Track 2A sequence-to-expression modeling: given ONLY raw ACGT DNA strings and noisy labels
(including heteroscedastic depth noise + 5% ±9.0 PCR spikes), discovers non-redundant
k-mer motifs strictly inside the discovery split `(seqs_disc, y_disc, splits)` via:

  1. Fast 2-bit integer encoding of all k-mers (`k = 8` bp -> 65,536 codes).
  2. Split-Half FHS Functional Marginal Screen (`t_A * t_B` on winsorized residuals).
  3. Split-Half Extreme-Tail Co-Enrichment (`T_A+ ∩ T_B+`, `T_A- ∩ T_B-`) to capture
     zero-marginal 2%-frequency rare biological dimers (`M11*M12`, `M13*M14`) even under
     5% random impulsive PCR spikes!
  4. Split-Half Sequence-Enriched Vocabulary Screen (`cnt_A, cnt_B` >> random background)
     to capture pure-epistasis/repressor partner motifs (`M3`, `M6`), while leaving all
     predictive inclusion strictly gated by FHS + untouched `X_cf` Kraft-MDL.
  5. Shift-overlap & Hamming-distance deduplication into canonical non-redundant motifs,
     paired with generic occupancy + proximal-pair feature extraction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


_BASE_TO_INT = np.full(256, -1, dtype=np.int16)
_BASE_TO_INT[ord("A")] = 0
_BASE_TO_INT[ord("a")] = 0
_BASE_TO_INT[ord("C")] = 1
_BASE_TO_INT[ord("c")] = 1
_BASE_TO_INT[ord("G")] = 2
_BASE_TO_INT[ord("g")] = 2
_BASE_TO_INT[ord("T")] = 3
_BASE_TO_INT[ord("t")] = 3
_INT_TO_BASE = "ACGT"


def decode_kmer(code: int, k: int = 8) -> str:
    """Decode a 2-bit integer k-mer code back into an ACGT string."""
    chars = []
    c = int(code)
    for _ in range(int(k)):
        chars.append(_INT_TO_BASE[c & 3])
        c >>= 2
    return "".join(reversed(chars))


def encode_sequences_to_kmers(seqs: Sequence[str], k: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Encode N equal-length ACGT sequences into integer k-mer codes `(N, L - k + 1)`
    and base-index array `(N, L)` in pure vectorized NumPy."""
    N = len(seqs)
    if N == 0:
        return np.zeros((0, 0), dtype=np.int32), np.zeros((0, 0), dtype=np.int8)
    L = len(seqs[0])
    # Convert ASCII bytes to 0..3 integer matrix (N, L)
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(N, L)
    bases = _BASE_TO_INT[raw].astype(np.int32)
    if np.any(bases < 0):
        bases = np.where(bases < 0, 0, bases)
    n_win = L - int(k) + 1
    codes = np.zeros((N, n_win), dtype=np.int32)
    for off in range(int(k)):
        codes = (codes << 2) | bases[:, off : off + n_win]
    return codes, bases.astype(np.int8)


def _motifs_overlap_or_similar(a: str, b: str, max_hamming: int = 2, min_shift_overlap: int = 6) -> bool:
    """Return True if two k-mers are within `max_hamming` mismatches OR share a shifted
    substring overlap of at least `min_shift_overlap` bp (collapse shifted/mutated echoes!)."""
    if len(a) != len(b):
        return False
    k = len(a)
    mm = sum(1 for ca, cb in zip(a, b) if ca != cb)
    if mm <= max_hamming:
        return True
    max_shift = k - min_shift_overlap
    for s in range(1, max_shift + 1):
        # a[s:] vs b[:k-s] or b[s:] vs a[:k-s] allowing at most 1 mismatch on the overlap
        ov1 = sum(1 for ca, cb in zip(a[s:], b[: k - s]) if ca == cb)
        ov2 = sum(1 for ca, cb in zip(b[s:], a[: k - s]) if ca == cb)
        if max(ov1, ov2) >= min_shift_overlap:
            return True
    return False


@dataclass
class DeNovoMotifDiscoveryResult:
    """Result of leak-free split-half FHS de novo motif discovery on raw DNA strings."""

    motifs: List[str]
    motif_sources: Dict[str, str]
    motif_scores: Dict[str, float]
    k: int = 8
    n_functional_hits: int = 0
    n_rare_tail_hits: int = 0
    n_seq_enriched_hits: int = 0


def discover_denovo_motifs_fhs(
    seqs_disc: Sequence[str],
    y_disc: np.ndarray,
    splits: Sequence[np.ndarray],
    *,
    k: int = 8,
    max_motifs: int = 20,
) -> DeNovoMotifDiscoveryResult:
    """Discover non-redundant de novo DNA motifs strictly inside `(seqs_disc, y_disc, splits)`.

    Combines three split-half FHS channels (immune to 5% ±9.0 PCR spikes via winsorization):
      1. Functional marginal split-half FHS (`t_A * t_B > 8.0`).
      2. Extreme-tail split-half co-enrichment (`z_tail_A * z_tail_B > 9.0`) for zero-marginal
         2%-frequency rare biological dimers!
      3. Split-half sequence-vocabulary enrichment (`cnt_A, cnt_B >= max(14, 6*exp)`) to expose
         pure-epistasis/repressor partners to downstream FHS + untouched `X_cf` Kraft-MDL.
    """
    N = len(seqs_disc)
    y = np.asarray(y_disc, dtype=np.float64).ravel()
    if N < 60 or len(splits) < 2:
        return DeNovoMotifDiscoveryResult([], {}, {}, k=k)

    codes, _ = encode_sequences_to_kmers(seqs_disc, k=k)
    n_win = codes.shape[1]
    n_vocab = 1 << (2 * int(k))

    # Winsorized robust target z in [-4.0, +4.0] (immune to 5% ±9.0 impulsive PCR spikes!)
    med_y = float(np.median(y))
    mad_y = max(1.4826 * float(np.median(np.abs(y - med_y))), 1e-6)
    z = np.clip((y - med_y) / mad_y, -4.0, 4.0)

    half = max(1, len(splits) // 2)
    idx_a = np.concatenate(splits[:half])
    idx_b = np.concatenate(splits[half:])
    na, nb = len(idx_a), len(idx_b)

    def _half_presence_stats(idx_h: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per-sequence unique k-mer counts, target sums, target sq-sums, and +/- tail counts."""
        n_h = len(idx_h)
        zh = z[idx_h]
        ch = codes[idx_h]  # (n_h, n_win)
        # Deduplicate k-mers within each sequence via fast row-wise sorting
        ch_sorted = np.sort(ch, axis=1)
        uniq_mask = np.ones_like(ch_sorted, dtype=bool)
        uniq_mask[:, 1:] = ch_sorted[:, 1:] != ch_sorted[:, :-1]
        row_ids, col_ids = np.nonzero(uniq_mask)
        flat_codes = ch_sorted[row_ids, col_ids]
        flat_z = zh[row_ids]

        cnt = np.bincount(flat_codes, minlength=n_vocab).astype(np.float64)
        s1 = np.bincount(flat_codes, weights=flat_z, minlength=n_vocab).astype(np.float64)
        s2 = np.bincount(flat_codes, weights=flat_z * flat_z, minlength=n_vocab).astype(np.float64)
        pos_mask = flat_z > 1.8
        neg_mask = flat_z < -1.8
        tc_pos = np.bincount(flat_codes[pos_mask], minlength=n_vocab).astype(np.float64)
        tc_neg = np.bincount(flat_codes[neg_mask], minlength=n_vocab).astype(np.float64)
        return cnt, s1, s2, tc_pos, tc_neg

    cnt_a, s1_a, s2_a, pos_a, neg_a = _half_presence_stats(idx_a)
    cnt_b, s1_b, s2_b, pos_b, neg_b = _half_presence_stats(idx_b)

    # Channel 1: Functional marginal split-half FHS t-product (t_A * t_B)
    za_mean, zb_mean = float(np.mean(z[idx_a])), float(np.mean(z[idx_b]))
    za_var, zb_var = max(float(np.var(z[idx_a])), 0.25), max(float(np.var(z[idx_b])), 0.25)

    valid_m = (cnt_a >= 6.0) & (cnt_b >= 6.0) & (cnt_a <= 0.85 * na) & (cnt_b <= 0.85 * nb)
    cand_pool: List[Tuple[float, int, str]] = []  # (priority_score, code, source)

    n_func_hits = 0
    if np.any(valid_m):
        v_idx = np.flatnonzero(valid_m)
        ma = s1_a[v_idx] / cnt_a[v_idx]
        mb = s1_b[v_idx] / cnt_b[v_idx]
        va = np.maximum(s2_a[v_idx] / cnt_a[v_idx] - ma * ma, 0.25)
        vb = np.maximum(s2_b[v_idx] / cnt_b[v_idx] - mb * mb, 0.25)
        ta = (ma - za_mean) / np.sqrt(va / cnt_a[v_idx] + za_var / np.maximum(na - cnt_a[v_idx], 1.0))
        tb = (mb - zb_mean) / np.sqrt(vb / cnt_b[v_idx] + zb_var / np.maximum(nb - cnt_b[v_idx], 1.0))
        t_prod = ta * tb
        for loc_i, code in enumerate(v_idx):
            tp = float(t_prod[loc_i])
            if tp > 8.0:
                n_func_hits += 1
                cand_pool.append((100.0 + tp, int(code), "fhs_marginal"))

    # Channel 2: Extreme-tail split-half co-enrichment (zero-marginal 2% rare dimers!)
    n_pos_a = max(float(np.sum(z[idx_a] > 1.8)), 1.0)
    n_pos_b = max(float(np.sum(z[idx_b] > 1.8)), 1.0)
    n_neg_a = max(float(np.sum(z[idx_a] < -1.8)), 1.0)
    n_neg_b = max(float(np.sum(z[idx_b] < -1.8)), 1.0)
    n_tail_hits = 0

    for tc_a, tc_b, np_a, np_b, tag in (
        (pos_a, pos_b, n_pos_a, n_pos_b, "fhs_rare_pos_tail"),
        (neg_a, neg_b, n_neg_a, n_neg_b, "fhs_rare_neg_tail"),
    ):
        mask_t = (tc_a >= 4.0) & (tc_b >= 4.0)
        if np.any(mask_t):
            t_idx = np.flatnonzero(mask_t)
            exp_a = cnt_a[t_idx] * (np_a / float(na))
            exp_b = cnt_b[t_idx] * (np_b / float(nb))
            za_t = (tc_a[t_idx] - exp_a) / np.sqrt(np.maximum(exp_a, 0.5))
            zb_t = (tc_b[t_idx] - exp_b) / np.sqrt(np.maximum(exp_b, 0.5))
            for loc_i, code in enumerate(t_idx):
                if za_t[loc_i] > 2.0 and zb_t[loc_i] > 2.0 and (za_t[loc_i] * zb_t[loc_i]) > 8.5:
                    n_tail_hits += 1
                    cand_pool.append((60.0 + float(za_t[loc_i] * zb_t[loc_i]), int(code), tag))

    # Channel 3: Split-half sequence-enriched vocabulary (catches pure-epistasis repressors like M3, M6!)
    # Expected random count in half of size n_h with L-k+1 windows: n_h * (1 - (1 - 1/4^k)^n_win)
    p_rand = 1.0 - (1.0 - 1.0 / float(n_vocab)) ** float(n_win)
    exp_cnt_a = max(float(na) * p_rand, 0.5)
    exp_cnt_b = max(float(nb) * p_rand, 0.5)
    thr_a = max(14.0, exp_cnt_a + 6.0 * math.sqrt(exp_cnt_a))
    thr_b = max(14.0, exp_cnt_b + 6.0 * math.sqrt(exp_cnt_b))
    mask_seq = (cnt_a >= thr_a) & (cnt_b >= thr_b)
    n_seq_hits = 0
    if np.any(mask_seq):
        s_idx = np.flatnonzero(mask_seq)
        for code in s_idx:
            n_seq_hits += 1
            enrich_score = math.sqrt(float(cnt_a[code] * cnt_b[code]))
            cand_pool.append((10.0 + enrich_score / 10.0, int(code), "fhs_seq_enriched"))

    # Sort descending by priority and snap any 1-2bp shifted echo onto its highest-prevalence
    # consensus center (strictly using D_disc counts cnt_a + cnt_b; e.g., a planted 8-mer has
    # ~4x the count of a 1-bp shifted flank echo!) before canonical deduplication.
    cnt_tot = cnt_a + cnt_b
    mask_k = n_vocab - 1

    def _snap_shift_center(code_in: int) -> int:
        best_c = int(code_in)
        best_cnt = float(cnt_tot[best_c])
        # Check all 1-bp left/right shifted neighbors (4 choices for each flanking base)
        for base in range(4):
            c_right = ((code_in << 2) & mask_k) | base
            if float(cnt_tot[c_right]) > 1.35 * best_cnt:
                best_cnt = float(cnt_tot[c_right])
                best_c = int(c_right)
            c_left = (code_in >> 2) | (base << (2 * (int(k) - 1)))
            if float(cnt_tot[c_left]) > 1.35 * best_cnt:
                best_cnt = float(cnt_tot[c_left])
                best_c = int(c_left)
        return best_c

    cand_pool.sort(key=lambda t: t[0], reverse=True)
    selected: List[str] = []
    sources: Dict[str, str] = {}
    scores: Dict[str, float] = {}

    for sc, code, src in cand_pool:
        snapped = _snap_shift_center(code)
        # Apply one more pass in case a 2-bp shift steps 1+1 into the peak center
        snapped = _snap_shift_center(snapped)
        kmer = decode_kmer(snapped, k=k)
        # Skip low-complexity homopolymers (e.g., AAAAAAAA)
        if len(set(kmer)) <= 1:
            continue
        if any(_motifs_overlap_or_similar(kmer, ex, max_hamming=2, min_shift_overlap=max(k - 2, 5)) for ex in selected):
            continue
        selected.append(kmer)
        sources[kmer] = src
        scores[kmer] = round(float(sc), 3)
        if len(selected) >= int(max_motifs):
            break

    return DeNovoMotifDiscoveryResult(
        motifs=selected,
        motif_sources=sources,
        motif_scores=scores,
        k=int(k),
        n_functional_hits=int(n_func_hits),
        n_rare_tail_hits=int(n_tail_hits),
        n_seq_enriched_hits=int(n_seq_hits),
    )


def extract_denovo_sequence_features(
    seqs: Sequence[str],
    motifs: Sequence[str],
    *,
    max_mm: int = 1,
    n_prox_top: int = 6,
    prox_max_gap: int = 10,
) -> Tuple[np.ndarray, List[str]]:
    """Extract generic biophysical occupancy & proximal-pair features for de novo discovered motifs.

    Vectorized in pure NumPy! Given `M` discovered motifs of length `k`:
      - `M` binary occupancy indicators (`<= max_mm` mismatch match anywhere in the sequence).
      - `n_p * (n_p - 1) / 2` proximal co-occupancy indicators (`-2 <= min_gap <= prox_max_gap`)
        among the top `n_prox_top` highest-frequency/priority discovered motifs (zero oracle hints!).
    """
    N = len(seqs)
    M = len(motifs)
    if N == 0 or M == 0:
        return np.zeros((N, 0), dtype=np.float64), []

    k = len(motifs[0])
    L = len(seqs[0])
    n_win = L - k + 1
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(N, L)
    bases = _BASE_TO_INT[raw].astype(np.int8)
    if np.any(bases < 0):
        bases = np.where(bases < 0, 0, bases)

    # Sliding windows view: (N, n_win, k)
    windows = np.lib.stride_tricks.sliding_window_view(bases, window_shape=k, axis=1)
    m_arr = np.array([[_BASE_TO_INT[ord(ch)] for ch in m] for m in motifs], dtype=np.int8)  # (M, k)

    # Compute exact mismatch hit masks per motif: hit_pos[m] has shape (N, n_win) bool
    occ = np.zeros((N, M), dtype=np.float64)
    hit_masks: List[np.ndarray] = []
    for m_idx in range(M):
        mm = np.sum(windows != m_arr[m_idx][None, None, :], axis=2)  # (N, n_win)
        hm = mm <= int(max_mm)
        occ[:, m_idx] = np.any(hm, axis=1).astype(np.float64)
        hit_masks.append(hm)

    # Generic proximal pairs among top `n_prox_top` motifs (by discovery priority / prevalence)
    n_p = min(M, int(n_prox_top))
    prox_pairs = [(i, j) for i in range(n_p) for j in range(i + 1, n_p)]
    prox = np.zeros((N, len(prox_pairs)), dtype=np.float64)

    for p_idx, (i, j) in enumerate(prox_pairs):
        both = np.flatnonzero((occ[:, i] > 0.5) & (occ[:, j] > 0.5))
        hm_i, hm_j = hit_masks[i], hit_masks[j]
        for r in both:
            pi = np.flatnonzero(hm_i[r])
            pj = np.flatnonzero(hm_j[r])
            # Edge-to-edge gap: |a - b| - k
            min_gap = int(np.min(np.abs(pi[:, None] - pj[None, :]) - k))
            if -2 <= min_gap <= int(prox_max_gap):
                prox[r, p_idx] = 1.0

    X = np.hstack([occ, prox]) if prox_pairs else occ
    names = [f"DM{i}_{motifs[i]}" for i in range(M)] + [f"prox_DM{i}_DM{j}" for i, j in prox_pairs]
    return X, names
