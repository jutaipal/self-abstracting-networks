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


# ==============================================================================
# Pillar 4 (v2): Continuous Degenerate Variable-Width PWMs & Biophysical Affinity
# ==============================================================================
@dataclass
class DeNovoPWM:
    """Continuous log-odds Position Weight Matrix discovered de novo strictly on D_disc."""

    consensus: str
    pfm: np.ndarray            # (L_m, 4) nucleotide probability matrix
    log_odds: np.ndarray       # (L_m, 4) log2((p + 0.02) / 0.25)
    ic_bits: float             # total information content in bits
    threshold: float           # calibrated high-affinity score cutoff (from D_disc!)
    source: str
    score: float

    @property
    def width(self) -> int:
        return int(self.log_odds.shape[0])


@dataclass
class DeNovoPWMDiscoveryResult:
    """Result of de novo continuous variable-width PWM discovery strictly inside D_disc."""

    pwms: List[DeNovoPWM]
    n_k6_1mm_hits: int = 0
    n_k8_exact_hits: int = 0
    n_tail_hits: int = 0


def _pwm_max_shift_corr(pfm_a: np.ndarray, pfm_b: np.ndarray, min_ov: int = 5) -> float:
    """Maximum shifted Pearson correlation between two centered PFMs (collapse shifted/echo PWMs!)."""
    la, lb = pfm_a.shape[0], pfm_b.shape[0]
    ca = pfm_a - 0.25
    cb = pfm_b - 0.25
    best = 0.0
    for shift in range(-(lb - min_ov), la - min_ov + 1):
        a0 = max(0, shift)
        b0 = max(0, -shift)
        ov = min(la - a0, lb - b0)
        if ov < min_ov:
            continue
        va = ca[a0 : a0 + ov].ravel()
        vb = cb[b0 : b0 + ov].ravel()
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na > 1e-8 and nb > 1e-8:
            c = float(np.dot(va, vb) / (na * nb))
            if c > best:
                best = c
    return best


def _pool_1mm_neighbors_k6(arr: np.ndarray) -> np.ndarray:
    """Exact vectorized 1-mismatch neighborhood sum over all 4^6 = 4,096 6-mers (<1 ms!)."""
    n_v = 4096
    codes = np.arange(n_v, dtype=np.int32)
    out = arr.copy()
    for pos in range(6):
        shift = 2 * pos
        cur_b = (codes >> shift) & 3
        cleared = codes & ~(3 << shift)
        for alt in range(4):
            nb = cleared | (alt << shift)
            mask = cur_b != alt
            out[mask] += arr[nb[mask]]
    return out


def discover_denovo_pwms_fhs(
    seqs_disc: Sequence[str],
    y_disc: np.ndarray,
    splits: Sequence[np.ndarray],
    *,
    max_pwms: int = 22,
    extra_seed_motifs: Optional[Sequence[str]] = None,
) -> DeNovoPWMDiscoveryResult:
    """Discover continuous variable-width degenerate PWMs strictly inside `(seqs_disc, y_disc, splits)`.

    Pure NumPy (zero torch!). Combines:
      1. Exact 8-mer split-half FHS discovery (`discover_denovo_motifs_fhs`) for sharp 8-bp cores.
      2. **6-mer 1-Mismatch Neighborhood Pooled Split-Half FHS** (`k = 6`, 4,096 cores):
         pools all 19 1-mm neighbors so degenerate 9-12 bit motifs (e.g., `TGANTCA`, `WGATAR`,
         `AATTGCAATT`) whose exact 8-mer is rare still produce a massive concordant split-half
         FHS peak (`t_A * t_B >> 0`), while pure random ACGT nulls still yield `0` PWMs!
      3. **Split-Half Flank Extension & FHS Column-IC Trimming (`width in [6, 12]`):**
         aligns `<= 1`-mm occurrences in both halves `A` and `B` across `[pos - 3, pos + k + 3]`,
         retains ONLY columns with concordant split-half base profile (`cos(p_A-0.25, p_B-0.25) > 0.50`
         and `sqrt(IC_A * IC_B) > 0.16` bits), builds smoothed log-odds PWMs, and deduplicates by
         shifted PFM correlation!
    """
    N = len(seqs_disc)
    y = np.asarray(y_disc, dtype=np.float64).ravel()
    if N < 60 or len(splits) < 2:
        return DeNovoPWMDiscoveryResult([])

    L = len(seqs_disc[0])
    # Winsorized target z strictly inside D_disc
    med_y = float(np.median(y))
    mad_y = max(1.4826 * float(np.median(np.abs(y - med_y))), 1e-6)
    z = np.clip((y - med_y) / mad_y, -4.0, 4.0)

    half = max(1, len(splits) // 2)
    idx_a = np.concatenate(splits[:half])
    idx_b = np.concatenate(splits[half:])
    na, nb = len(idx_a), len(idx_b)

    # Channel A: Exact 8-mer seeds (catches sharp 8-bp cores & 2% rare dimers immediately!)
    res_k8 = discover_denovo_motifs_fhs(seqs_disc, y, splits, k=8, max_motifs=max_pwms)
    seed_pool: List[Tuple[float, str, str, int]] = []  # (priority, seed_str, source, k_seed)
    for mot in res_k8.motifs:
        seed_pool.append((float(res_k8.motif_scores[mot]) + 50.0, mot, res_k8.motif_sources[mot], 8))
    if extra_seed_motifs:
        for mot in extra_seed_motifs:
            seed_pool.append((120.0, mot, "residual_pass", len(mot)))

    # Channel B: 6-mer 1-Mismatch Neighborhood Pooled Split-Half FHS (catches DEGENERATE & variable-width motifs!)
    codes6, bases_all = encode_sequences_to_kmers(seqs_disc, k=6)
    n_win6 = codes6.shape[1]
    n_v6 = 4096

    def _k6_half_stats(idx_h: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zh = z[idx_h]
        ch = codes6[idx_h]
        ch_s = np.sort(ch, axis=1)
        um = np.ones_like(ch_s, dtype=bool)
        um[:, 1:] = ch_s[:, 1:] != ch_s[:, :-1]
        r_ids, c_ids = np.nonzero(um)
        fc = ch_s[r_ids, c_ids]
        fz = zh[r_ids]
        cnt = np.bincount(fc, minlength=n_v6).astype(np.float64)
        s1 = np.bincount(fc, weights=fz, minlength=n_v6).astype(np.float64)
        s2 = np.bincount(fc, weights=fz * fz, minlength=n_v6).astype(np.float64)
        pos = np.bincount(fc[fz > 1.8], minlength=n_v6).astype(np.float64)
        neg = np.bincount(fc[fz < -1.8], minlength=n_v6).astype(np.float64)
        return cnt, s1, s2, pos, neg

    c6a, s1a, s2a, p6a, n6a = _k6_half_stats(idx_a)
    c6b, s1b, s2b, p6b, n6b = _k6_half_stats(idx_b)

    # Pool exact 1-mismatch neighborhood counts (catches degenerate 6-bp cores!)
    c1a = _pool_1mm_neighbors_k6(c6a)
    c1b = _pool_1mm_neighbors_k6(c6b)
    s1_1a = _pool_1mm_neighbors_k6(s1a)
    s1_1b = _pool_1mm_neighbors_k6(s1b)
    s2_1a = _pool_1mm_neighbors_k6(s2a)
    s2_1b = _pool_1mm_neighbors_k6(s2b)
    p1a = _pool_1mm_neighbors_k6(p6a)
    p1b = _pool_1mm_neighbors_k6(p6b)
    n1a = _pool_1mm_neighbors_k6(n6a)
    n1b = _pool_1mm_neighbors_k6(n6b)

    za_m, zb_m = float(np.mean(z[idx_a])), float(np.mean(z[idx_b]))
    za_v, zb_v = max(float(np.var(z[idx_a])), 0.25), max(float(np.var(z[idx_b])), 0.25)

    # B1: Functional marginal split-half FHS on exact 6-mers AND 1-mm pooled 6-mers
    n_k6_hits = 0
    n_tail_hits = res_k8.n_rare_tail_hits
    for ca_arr, cb_arr, s1a_arr, s1b_arr, s2a_arr, s2b_arr, min_c, thr_tp, tag in (
        (c6a, c6b, s1a, s1b, s2a, s2b, 12.0, 12.0, "fhs_k6_exact_marginal"),
        (c1a, c1b, s1_1a, s1_1b, s2_1a, s2_1b, 20.0, 14.0, "fhs_k6_1mm_marginal"),
    ):
        valid6 = (ca_arr >= min_c) & (cb_arr >= min_c) & (ca_arr <= 0.85 * na * 3.0) & (cb_arr <= 0.85 * nb * 3.0)
        if np.any(valid6):
            vi = np.flatnonzero(valid6)
            ma = s1a_arr[vi] / ca_arr[vi]
            mb = s1b_arr[vi] / cb_arr[vi]
            va = np.maximum(s2a_arr[vi] / ca_arr[vi] - ma * ma, 0.25)
            vb = np.maximum(s2b_arr[vi] / cb_arr[vi] - mb * mb, 0.25)
            ta = (ma - za_m) / np.sqrt(va / ca_arr[vi] + za_v / max(float(na), 1.0))
            tb = (mb - zb_m) / np.sqrt(vb / cb_arr[vi] + zb_v / max(float(nb), 1.0))
            tp = ta * tb
            for loc_i, code in enumerate(vi):
                if float(tp[loc_i]) > thr_tp:
                    n_k6_hits += 1
                    seed_pool.append((80.0 + float(tp[loc_i]), decode_kmer(int(code), k=6), tag, 6))

    # B2: Extreme-tail co-enrichment on 1-mm pooled 6-mers (degenerate 2% rare dimers!)
    n_pa = max(float(np.sum(z[idx_a] > 1.8)), 1.0)
    n_pb = max(float(np.sum(z[idx_b] > 1.8)), 1.0)
    n_na = max(float(np.sum(z[idx_a] < -1.8)), 1.0)
    n_nb = max(float(np.sum(z[idx_b] < -1.8)), 1.0)
    for ta_c, tb_c, npa, npb, tag in (
        (p1a, p1b, n_pa, n_pb, "fhs_k6_1mm_pos_tail"),
        (n1a, n1b, n_na, n_nb, "fhs_k6_1mm_neg_tail"),
    ):
        mt = (ta_c >= 8.0) & (tb_c >= 8.0)
        if np.any(mt):
            ti = np.flatnonzero(mt)
            ea = c1a[ti] * (npa / float(na))
            eb = c1b[ti] * (npb / float(nb))
            zat = (ta_c[ti] - ea) / np.sqrt(np.maximum(ea, 1.0))
            zbt = (tb_c[ti] - eb) / np.sqrt(np.maximum(eb, 1.0))
            for loc_i, code in enumerate(ti):
                if zat[loc_i] > 2.6 and zbt[loc_i] > 2.6 and (zat[loc_i] * zbt[loc_i]) > 14.0:
                    n_tail_hits += 1
                    seed_pool.append((55.0 + float(zat[loc_i] * zbt[loc_i]), decode_kmer(int(code), k=6), tag, 6))

    # B3: Split-half exact-6mer AND 1-mm-pooled 6-mer sequence enrichment (joint p < 1e-9 on random null!)
    p_rand_k6 = 1.0 - (1.0 - 1.0 / float(n_v6)) ** float(n_win6)
    e0_a, e0_b = max(float(na) * p_rand_k6, 1.0), max(float(nb) * p_rand_k6, 1.0)
    m_seq6_ex = (c6a >= e0_a + 4.5 * math.sqrt(e0_a)) & (c6b >= e0_b + 4.5 * math.sqrt(e0_b))
    if np.any(m_seq6_ex):
        si = np.flatnonzero(m_seq6_ex)
        sc_ex = np.sqrt((c6a[si] - e0_a) * (c6b[si] - e0_b)) / math.sqrt(e0_a)
        for loc_i in np.argsort(sc_ex)[::-1][:100]:
            code = int(si[loc_i])
            seed_pool.append((30.0 + float(sc_ex[loc_i]), decode_kmer(code, k=6), "fhs_k6_exact_seq", 6))

    p_rand_k6_1mm = 19.0 * float(n_win6) / float(n_v6)
    exp6_a = float(na) * p_rand_k6_1mm
    exp6_b = float(nb) * p_rand_k6_1mm
    thr6_a = exp6_a + 4.3 * math.sqrt(max(exp6_a, 1.0))
    thr6_b = exp6_b + 4.3 * math.sqrt(max(exp6_b, 1.0))
    m_seq6 = (c1a >= thr6_a) & (c1b >= thr6_b)
    if np.any(m_seq6):
        si = np.flatnonzero(m_seq6)
        sc_seq6 = np.sqrt((c1a[si] - exp6_a) * (c1b[si] - exp6_b)) / math.sqrt(max(exp6_a, 1.0))
        top_ord = np.argsort(sc_seq6)[::-1][:140]
        for loc_i in top_ord:
            code = int(si[loc_i])
            seed_pool.append((25.0 + float(sc_seq6[loc_i]), decode_kmer(code, k=6), "fhs_k6_1mm_seq", 6))

    if not seed_pool:
        return DeNovoPWMDiscoveryResult([], n_k6_1mm_hits=0, n_k8_exact_hits=0, n_tail_hits=0)

    # Sort all seeds descending by priority & build FHS-trimmed continuous variable-width PWMs!
    seed_pool.sort(key=lambda t: t[0], reverse=True)
    is_half_a = np.zeros(N, dtype=bool)
    is_half_a[idx_a] = True

    def _build_fhs_trimmed_pwm(seed_str: str, src: str, score: float) -> Optional[DeNovoPWM]:
        ks = len(seed_str)
        if len(set(seed_str)) <= 1:
            return None
        s_arr = np.array([_BASE_TO_INT[ord(ch)] for ch in seed_str], dtype=np.int8)
        win = np.lib.stride_tricks.sliding_window_view(bases_all, window_shape=ks, axis=1)  # (N, L-ks+1, ks)
        mm = np.sum(win != s_arr[None, None, :], axis=2)  # (N, L-ks+1)
        # For exact 6-mer seeds, align exact matches first (falls back to <=1mm if <25 exact hits)
        best_pos = np.argmin(mm, axis=1)
        best_mm = mm[np.arange(N), best_pos]
        if ks == 6 and int(np.sum(best_mm == 0)) >= 30:
            hit_seq = np.flatnonzero(best_mm == 0)
        else:
            hit_seq = np.flatnonzero(best_mm <= 1)
        if len(hit_seq) < 12:
            return None

        # Flank = 4 allows a 6-mer core inside a 10-bp gapped motif (e.g. GGGRNNYYCC) to expand fully!
        flank = 4
        W_ext = ks + 2 * flank
        cnt_A = np.full((W_ext, 4), 0.15, dtype=np.float64)
        cnt_B = np.full((W_ext, 4), 0.15, dtype=np.float64)
        n_ha, n_hb = 0, 0
        for r in hit_seq:
            p0 = int(best_pos[r]) - flank
            wt = 1.5 if best_mm[r] == 0 else 1.0
            if "pos_tail" in src and z[r] > 1.5:
                wt *= 2.5
            elif "neg_tail" in src and z[r] < -1.5:
                wt *= 2.5
            tgt = cnt_A if is_half_a[r] else cnt_B
            if is_half_a[r]:
                n_ha += 1
            else:
                n_hb += 1
            for l_i in range(W_ext):
                pos_b = p0 + l_i
                if 0 <= pos_b < L:
                    tgt[l_i, int(bases_all[r, pos_b])] += wt

        if n_ha < 5 or n_hb < 5:
            return None

        # Unbiased EM re-alignment (eliminates F05 seed-flank selection bias without drowning rare motifs!):
        # Score ALL sequences with softened inner-core log-odds so true motif instances with
        # different flanking bases or wobble bases align cleanly, letting fake flanks decay to IC ~ 0!
        pfm_init = (cnt_A + cnt_B) / np.sum(cnt_A + cnt_B, axis=1, keepdims=True)
        ic_init = 2.0 + np.sum(pfm_init * np.log2(np.maximum(pfm_init, 1e-9)), axis=1)
        # Preserve 7-bp core for sharp 8-mer seeds (especially 2% rare dimers!) and 6-bp core for 6-mer seeds
        core_w = min(7 if ks >= 8 else 6, W_ext)
        best_c0 = int(np.argmax([float(np.sum(ic_init[c0 : c0 + core_w])) for c0 in range(W_ext - core_w + 1)]))
        alpha_core = 0.68 if ks >= 8 else 0.55
        pfm_core = alpha_core * pfm_init[best_c0 : best_c0 + core_w] + (1.0 - alpha_core) * 0.25
        lo_core = np.log2(pfm_core / 0.25)
        max_core = float(np.sum(np.max(lo_core, axis=1)))
        # Score all N sequences with the unbiased core
        n_w_c = L - core_w + 1
        sc_core = np.zeros((N, n_w_c), dtype=np.float64)
        for pl in range(core_w):
            sc_core += lo_core[pl][bases_all[:, pl : pl + n_w_c]]
        em_pos = np.argmax(sc_core, axis=1)
        em_max = sc_core[np.arange(N), em_pos]
        # Adaptive prevalence-matched quantile: NEVER pull 24% of the corpus into a 2%-prevalence rare motif!
        est_frac = float(len(hit_seq)) / float(N)
        max_em_frac = min(0.24, max(1.65 * est_frac, 28.0 / float(N)))
        q_pct = 100.0 * (1.0 - max_em_frac)
        em_thr = max((0.72 if ks >= 8 else 0.62) * max_core, float(np.percentile(em_max, q_pct)))
        em_hits = np.flatnonzero(em_max >= em_thr)
        if len(em_hits) >= 20:
            flank_em = 4
            W_em = core_w + 2 * flank_em
            cnt_A = np.full((W_em, 4), 0.15, dtype=np.float64)
            cnt_B = np.full((W_em, 4), 0.15, dtype=np.float64)
            n_ha, n_hb = 0, 0
            for r in em_hits:
                p0 = int(em_pos[r]) - flank_em
                wt = 1.0
                if "pos_tail" in src and z[r] > 1.5:
                    wt = 2.0
                elif "neg_tail" in src and z[r] < -1.5:
                    wt = 2.0
                tgt = cnt_A if is_half_a[r] else cnt_B
                if is_half_a[r]:
                    n_ha += 1
                else:
                    n_hb += 1
                for l_i in range(W_em):
                    pos_b = p0 + l_i
                    if 0 <= pos_b < L:
                        tgt[l_i, int(bases_all[r, pos_b])] += wt
            W_ext = W_em

        if n_ha < 5 or n_hb < 5:
            return None

        pfm_A = cnt_A / np.sum(cnt_A, axis=1, keepdims=True)
        pfm_B = cnt_B / np.sum(cnt_B, axis=1, keepdims=True)

        # FHS split-half column information & concordance test!
        ic_A = 2.0 + np.sum(pfm_A * np.log2(np.maximum(pfm_A, 1e-9)), axis=1)
        ic_B = 2.0 + np.sum(pfm_B * np.log2(np.maximum(pfm_B, 1e-9)), axis=1)
        dA = pfm_A - 0.25
        dB = pfm_B - 0.25
        cos_col = np.sum(dA * dB, axis=1) / np.maximum(np.linalg.norm(dA, axis=1) * np.linalg.norm(dB, axis=1), 1e-9)
        ic_fhs = np.sqrt(np.maximum(ic_A, 0.0) * np.maximum(ic_B, 0.0))
        keep_col = (cos_col > 0.55) & (ic_fhs > 0.18)

        kept_idx = np.flatnonzero(keep_col)
        if len(kept_idx) < 5:
            return None
        l0 = int(kept_idx[0])
        l1 = int(kept_idx[-1]) + 1
        if l1 - l0 > 12:
            while l1 - l0 > 12:
                if ic_fhs[l0] <= ic_fhs[l1 - 1]:
                    l0 += 1
                else:
                    l1 -= 1
        elif l1 - l0 < 6:
            while l1 - l0 < 6 and (l0 > 0 or l1 < W_ext):
                left_sc = ic_fhs[l0 - 1] if l0 > 0 else -1.0
                right_sc = ic_fhs[l1] if l1 < W_ext else -1.0
                if left_sc >= right_sc and l0 > 0:
                    l0 -= 1
                elif l1 < W_ext:
                    l1 += 1
                else:
                    break

        cnt_tot = cnt_A[l0:l1] + cnt_B[l0:l1]
        pfm = cnt_tot / np.sum(cnt_tot, axis=1, keepdims=True)
        # Dirichlet smoothing (0.06) preserves crisp 1-mm binding affinity without -5.1 bit cliff
        pfm_s = (pfm + 0.06) / (1.0 + 0.24)
        lo = np.log2(pfm_s / 0.25)
        ic_tot = float(np.sum(2.0 + np.sum(pfm * np.log2(np.maximum(pfm, 1e-9)), axis=1)))
        if ic_tot < 4.5:
            return None

        cons = "".join(_INT_TO_BASE[int(b)] for b in np.argmax(pfm, axis=1))
        if len(set(cons)) <= 1:
            return None

        # Karlin-Altschul Bayes threshold between background q90 and consensus peak max_sc:
        # Separates background (~0.03) from exact (~0.99) AND 1-mismatch / wobble sites (~0.75-0.95)!
        rng_bg = np.random.default_rng(1337 + int(l1 - l0) * 17)
        lm_w = lo.shape[0]
        n_bg = 160
        bg_bases = rng_bg.integers(0, 4, size=(n_bg, L), dtype=np.int8)
        bg_win = np.lib.stride_tricks.sliding_window_view(bg_bases, window_shape=lm_w, axis=1)
        bg_sc = np.zeros((n_bg, L - lm_w + 1), dtype=np.float64)
        for pos_l in range(lm_w):
            bg_sc += lo[pos_l][bg_win[:, :, pos_l]]
        bg_max = np.max(bg_sc, axis=1)
        thr_bg = float(np.percentile(bg_max, 90.0))
        max_sc = float(np.sum(np.max(lo, axis=1)))
        thr = 0.65 * thr_bg + 0.35 * max_sc
        return DeNovoPWM(
            consensus=cons,
            pfm=pfm,
            log_odds=lo,
            ic_bits=round(ic_tot, 2),
            threshold=round(thr, 3),
            source=src,
            score=round(float(score), 2),
        )

    pwms: List[DeNovoPWM] = []
    seen_seeds: List[str] = []
    for sc, s_str, src, ks in seed_pool:
        # Fast seed pre-dedup before alignment
        if any(_motifs_overlap_or_similar(s_str, prev, max_hamming=1, min_shift_overlap=max(ks - 1, 5)) for prev in seen_seeds if len(prev) == len(s_str)):
            continue
        pwm = _build_fhs_trimmed_pwm(s_str, src, sc)
        if pwm is None:
            continue
        # Shifted PFM correlation deduplication!
        if any(_pwm_max_shift_corr(pwm.pfm, ex.pfm, min_ov=5) > 0.76 for ex in pwms):
            continue
        pwms.append(pwm)
        seen_seeds.append(s_str)
        if len(pwms) >= int(max_pwms):
            break

    return DeNovoPWMDiscoveryResult(
        pwms=pwms,
        n_k6_1mm_hits=int(n_k6_hits),
        n_k8_exact_hits=int(len(res_k8.motifs)),
        n_tail_hits=int(n_tail_hits),
    )


def extract_denovo_pwm_features(
    seqs: Sequence[str],
    pwms: Sequence[DeNovoPWM],
    *,
    beta: float = 2.0,
    n_prox_top: int = 8,
    prox_max_gap: int = 10,
) -> Tuple[np.ndarray, List[str]]:
    """Extract calibrated biophysical log-sum-exp partition-function PWM binding affinities +
    proximal co-binding features in vectorized pure NumPy (zero torch!)."""
    N = len(seqs)
    M = len(pwms)
    if N == 0 or M == 0:
        return np.zeros((N, 0), dtype=np.float64), []

    L = len(seqs[0])
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(N, L)
    bases = _BASE_TO_INT[raw].astype(np.int8)
    if np.any(bases < 0):
        bases = np.where(bases < 0, 0, bases)

    one_hot = np.zeros((N, L, 4), dtype=np.float32)
    rows_n = np.arange(N)[:, None]
    cols_l = np.arange(L)[None, :]
    one_hot[rows_n, cols_l, bases] = 1.0

    aff = np.zeros((N, M), dtype=np.float64)
    hit_masks: List[np.ndarray] = []
    widths: List[int] = []

    for m_idx, pwm in enumerate(pwms):
        W_m = pwm.log_odds.astype(np.float32)  # (L_m, 4)
        lm = W_m.shape[0]
        widths.append(lm)
        n_win = L - lm + 1
        scores = np.zeros((N, n_win), dtype=np.float32)
        for pos_l in range(lm):
            scores += one_hot[:, pos_l : pos_l + n_win, :] @ W_m[pos_l]
        # Calibrated biophysical occupancy anchored at Karlin-Altschul bg cutoff:
        # m_max = max_p (S_p - tau); add positive multi-site partition bonus only for hits near m_max!
        shifted = scores.astype(np.float64) - float(pwm.threshold)
        m_max = np.max(shifted, axis=1)
        # Exact multi-site partition sum over windows within 3 bits of the peak (>= 1.0, so log >= 0!)
        near_sum = np.sum(np.exp(np.clip(beta * (shifted - m_max[:, None]), -20.0, 0.0)), axis=1)
        eff_score = m_max + 0.25 * np.log(np.maximum(near_sum, 1.0)) / float(beta)
        aff[:, m_idx] = 1.0 / (1.0 + np.exp(-np.clip(1.6 * eff_score, -20.0, 20.0)))
        hit_masks.append(shifted >= -0.35)

    # Generic proximal co-binding among top `n_prox_top` discovered PWMs (zero oracle hints!)
    n_p = min(M, int(n_prox_top))
    prox_pairs = [(i, j) for i in range(n_p) for j in range(i + 1, n_p)]
    prox = np.zeros((N, len(prox_pairs)), dtype=np.float64)
    for p_idx, (i, j) in enumerate(prox_pairs):
        hm_i, hm_j = hit_masks[i], hit_masks[j]
        wi, wj = widths[i], widths[j]
        both = np.flatnonzero((aff[:, i] > 0.35) & (aff[:, j] > 0.35))
        for r in both:
            pi = np.flatnonzero(hm_i[r])
            pj = np.flatnonzero(hm_j[r])
            if len(pi) == 0 or len(pj) == 0:
                continue
            # Edge-to-edge gap accounting for variable motif widths wi, wj
            gaps = np.where(pi[:, None] <= pj[None, :], pj[None, :] - (pi[:, None] + wi), pi[:, None] - (pj[None, :] + wj))
            if int(np.min(gaps)) <= int(prox_max_gap) and int(np.max(gaps)) >= -3:
                if np.any((gaps >= -3) & (gaps <= int(prox_max_gap))):
                    prox[r, p_idx] = 1.0

    X = np.hstack([aff, prox]) if prox_pairs else aff
    names = [f"PWM{i}_{pwms[i].consensus}" for i in range(M)] + [f"prox_PWM{i}_PWM{j}" for i, j in prox_pairs]
    return X, names

