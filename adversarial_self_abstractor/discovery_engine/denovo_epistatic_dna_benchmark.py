"""True De Novo Power-Law Epistatic 120-bp DNA Discovery Benchmark (ZERO Motif Hints!).

Unlike `epistatic_dna_pwm_benchmark.py` (which evaluates syntax discovery given scanned motif
occupancies), this benchmark hides `MOTIF_CONSENSUSES` completely from the learner and forces
end-to-end discovery directly from raw 120-bp ACGT sequences + expression targets:
  1. Iterative Residual-Guided De Novo 8-mer/PWM Mining (zero oracle access!):
       - Vectorized 16-bit 8-mer scanning across all 65,536 8-mers on strictly `train` sequences.
       - Combines **global residual Welch-t association** (catches additive + weak power-law tail
         motifs M7..M10 at 3-7% frequency) AND **catastrophic residual tail enrichment**
         (`r > +1.5` and `r < -1.5`, catches ~2% rare catastrophic dimers M11+M12 / M13+M14
         and masked repressors M3 / M6 once primary activators are peeled away!).
       - Shift-and-Hamming local-maximum deduplication (no overlap-slice over-merging).
  2. Multi-Pass Alternating Discovery Loop:
       - Pass 1: Mine de novo motifs from raw `y_tr` -> extract generic occupancy + proximity
         features -> run `RecursiveDiscoveryController` -> compute train residuals `r_1`.
       - Pass 2: Mine masked weak-tail / rare-dimer / repressor motifs directly from `r_1` ->
         merge into de novo motif library -> run `RecursiveDiscoveryController` -> verify retention,
         decoy rejection, and 1-bp VEP on untouched interventional confirmation!
  3. Head-to-Head F45 Comparison (both zero motif hints!):
       - `EndToEnd_DilatedCNN` (raw 120-bp DNA)
       - `DeNovo_Additive_Ridge` (additive ceiling on discovered motifs)
       - `DeNovo_HistGBDT` (black box on discovered motifs + proximity)
       - `DeNovo_Discovery_Engine` (zero motif hints, full iterative de novo + epistatic controller)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

from ..models_e2e import DilatedSequenceNet, encode_indices, predict_expression, train_expression_model
from .controller import RecursiveDiscoveryController
from .epistatic_dna_pwm_benchmark import (
    MOTIF_CONSENSUSES,
    HiddenPowerLawDNAOracle,
    evaluate_1bp_vep_catastrophic,
    scan_motif_positions,
)
from .epistatic_powerlaw_benchmark import compute_epistatic_and_catastrophic_metrics

_BASES = "ACGT"
_POW4 = np.array([4 ** (7 - i) for i in range(8)], dtype=np.int32)


def _int_to_kmer8(code: int) -> str:
    out = []
    v = int(code)
    for _ in range(8):
        out.append(_BASES[v & 3])
        v >>= 2
    return "".join(reversed(out))


def _kmer_overlap_or_hamming_similar(a: str, b: str, max_hamming: int = 1, min_shift_overlap: int = 6) -> bool:
    """True if two 8-mers are near-duplicates (Hamming <= max_hamming or exact shifted overlap >= min_shift_overlap).

    Requires exact match (`mm == 0`) on shifted overlaps of length >= 6 so distinct TF families
    sharing a 4-bp core (e.g. CREB `TGACGTCA` vs AP-1 `ATGACTCA`) are NEVER falsely merged!
    """
    W = len(a)
    if sum(x != y for x, y in zip(a, b)) <= max_hamming:
        return True
    for shift in range(-(W - min_shift_overlap), W - min_shift_overlap + 1):
        if shift == 0:
            continue
        a0, b0 = max(0, shift), max(0, -shift)
        ov = min(W - a0, W - b0)
        if ov >= min_shift_overlap:
            if a[a0 : a0 + ov] == b[b0 : b0 + ov]:
                return True
    return False


def _seq_kmer8_presence_matrix(seqs: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized extraction of all unique 8-mer codes per sequence -> (seq_ids, kmer_codes) sparse COO pairs."""
    arr = encode_indices(seqs).astype(np.int32)  # [N, L]
    N, L = arr.shape
    n_pos = L - 7
    codes = np.zeros((N, n_pos), dtype=np.int32)
    for k in range(8):
        codes = (codes << 2) | arr[:, k : k + n_pos]
    # Deduplicate per-sequence via sorting (seq_id * 65536 + code)
    flat_keys = (np.arange(N, dtype=np.int64)[:, None] * 65536 + codes.astype(np.int64)).ravel()
    uniq_keys = np.unique(flat_keys)
    seq_ids = (uniq_keys // 65536).astype(np.int32)
    kmer_ids = (uniq_keys % 65536).astype(np.int32)
    return seq_ids, kmer_ids


def _refine_kmer8_by_ic_centering(
    seed_kmer: str,
    tr_seqs: List[str],
    weights: Optional[np.ndarray] = None,
    flank: int = 4,
) -> str:
    """First-principles Shannon Information-Content (IC) centering of a discovered 8-mer seed.

    Fixes off-by-1/2 shifted seeds (e.g. `AGATAAGA` -> `GATAAGAA`, `CGGCGGGG` -> `GGGGCGGG`)
    with ZERO ground-truth access:
      1. Extract the 6-bp core of `seed_kmer` (testing inner 6-mers `[0:6], [1:7], [2:8]`) and align
         all training occurrences (weighted by |residual| or tail indicator) with `flank` bp on each side.
      2. Compute per-column Shannon IC = 2 + sum_b p_b log2(p_b) across the (6 + 2*flank)-bp window.
      3. Slide an 8-bp window across the IC profile and return the consensus of the maximum-IC 8-bp window!
    """
    bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    W_win = 6 + 2 * flank
    best_ic = -1.0
    best_cons = seed_kmer

    for sub_start in (1, 0, 2):
        core = seed_kmer[sub_start : sub_start + 6]
        counts = np.full((4, W_win), 0.25, dtype=np.float64)
        n_hits = 0.0
        for r_i, s in enumerate(tr_seqs):
            w_r = 1.0 if weights is None else float(weights[r_i])
            if w_r <= 0.0:
                continue
            pos = s.find(core)
            while pos != -1:
                st = pos - flank
                en = pos + 6 + flank
                if st >= 0 and en <= len(s):
                    win = s[st:en]
                    for j, ch in enumerate(win):
                        counts[bmap[ch], j] += w_r
                    n_hits += w_r
                pos = s.find(core, pos + 1)
        if n_hits < 4.0:
            continue
        P = counts / np.maximum(counts.sum(axis=0, keepdims=True), 1e-12)
        ic = 2.0 + np.sum(P * np.log2(np.maximum(P, 1e-12)), axis=0)  # [W_win]
        # Slide 8-bp window across IC profile
        for s0 in range(W_win - 7):
            win_ic = float(np.sum(ic[s0 : s0 + 8]))
            if win_ic > best_ic:
                best_ic = win_ic
                best_cons = "".join(_BASES[int(np.argmax(P[:, s0 + k]))] for k in range(8))
    return best_cons


def mine_denovo_motifs_from_residuals(
    tr_seqs: List[str],
    residuals: np.ndarray,
    existing_motifs: List[str],
    max_new_linear: int = 10,
    max_new_tail: int = 8,
    min_count: int = 10,
    t_thresh: float = 3.6,
    tail_z_thresh: float = 4.2,
    cat_tail_thresh: float = 1.4,
) -> List[Dict[str, Any]]:
    """De novo 8-mer motif discovery directly from raw DNA sequences and signed residuals.

    Zero access to ground-truth motifs! Combines:
      1. Global Welch-t association with signed residuals (discovers common & weak-tail linear motifs).
      2. Catastrophic positive/negative residual tail enrichment (`r > +cat_tail_thresh` and
         `r < -cat_tail_thresh`, discovers rare ~2% catastrophic dimers & masked repressors!).
    """
    N = len(tr_seqs)
    r = np.asarray(residuals, dtype=np.float64)
    r_mean = float(np.mean(r))
    r_std = max(float(np.std(r)), 1e-6)

    seq_ids, kmer_ids = _seq_kmer8_presence_matrix(tr_seqs)
    n_k = 65536

    cnt = np.bincount(kmer_ids, minlength=n_k).astype(np.float64)
    sum_r = np.bincount(kmer_ids, weights=r[seq_ids], minlength=n_k)
    sum_r2 = np.bincount(kmer_ids, weights=(r[seq_ids] ** 2), minlength=n_k)

    # 1. Exact point-biserial correlation t-statistic |r(kmer, residual)| * sqrt((N-2)/(1-r^2))
    #    (Unlike unregularized Welch-t, point-biserial |r| scales with sqrt(n1 * n0) * |delta_mu|,
    #     so a true centered motif ALWAYS outranks any 1-2bp shifted variant with 4x fewer hits!)
    valid = (cnt >= min_count) & (cnt <= N - min_count)
    t_stat = np.zeros(n_k, dtype=np.float64)
    r_c = r - r_mean
    r_norm = float(np.sqrt(np.sum(r_c ** 2))) + 1e-12
    sum_rc = np.bincount(kmer_ids, weights=r_c[seq_ids], minlength=n_k)

    n1 = cnt[valid]
    n0 = N - n1
    corr = sum_rc[valid] / (np.sqrt(n1 * n0 / float(N)) * r_norm)
    corr = np.clip(corr, -0.9999, 0.9999)
    t_stat[valid] = corr * math.sqrt(max(N - 2, 1)) / np.sqrt(1.0 - corr ** 2)

    # 2. Catastrophic positive & negative tail enrichment z-scores (catches ~2% rare dimers & repressors!)
    pos_mask = r > max(cat_tail_thresh, float(np.quantile(r, 0.94)))
    neg_mask = r < min(-cat_tail_thresh, float(np.quantile(r, 0.06)))
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    tail_cands: List[Tuple[float, int, str]] = []
    for label, tmask, n_tail in (("pos_tail", pos_mask, n_pos), ("neg_tail", neg_mask, n_neg)):
        if n_tail < 8:
            continue
        p_tail = n_tail / float(N)
        cnt_t = np.bincount(kmer_ids, weights=tmask[seq_ids].astype(np.float64), minlength=n_k)
        # Require at least 6 hits in the tail AND count >= 8 globally
        ok_t = (cnt >= 8) & (cnt_t >= 6)
        exp_t = cnt[ok_t] * p_tail
        sd_t = np.sqrt(np.maximum(cnt[ok_t] * p_tail * (1.0 - p_tail), 0.5))
        z_t = (cnt_t[ok_t] - exp_t) / sd_t
        idxs = np.flatnonzero(ok_t)
        for ii, zval in zip(idxs, z_t):
            if zval >= tail_z_thresh:
                # Prefer strong enrichment ratio AND statistical z-score
                fold = float(cnt_t[ii]) / max(float(cnt[ii] * p_tail), 0.25)
                if fold >= 1.5:
                    tail_cands.append((float(zval), int(ii), label))

    tail_cands.sort(key=lambda x: -x[0])

    # Collect linear candidates
    lin_idxs = np.flatnonzero(np.abs(t_stat) >= t_thresh)
    lin_cands = sorted(
        [(float(abs(t_stat[i])), int(i), "linear_pos" if t_stat[i] > 0 else "linear_neg") for i in lin_idxs],
        key=lambda x: -x[0],
    )

    discovered: List[Dict[str, Any]] = []
    accepted_strs = list(existing_motifs)

    def _try_add(cands: List[Tuple[float, int, str]], cap: int, source: str) -> None:
        added = 0
        for score, code, subsrc in cands:
            if added >= cap:
                break
            raw_kstr = _int_to_kmer8(code)
            if any(_kmer_overlap_or_hamming_similar(raw_kstr, ex, max_hamming=1, min_shift_overlap=6) for ex in accepted_strs):
                continue
            # First-principles Shannon IC centering using residual/tail weights (zero oracle hints!)
            if subsrc == "pos_tail":
                w_ref = pos_mask.astype(np.float64)
            elif subsrc == "neg_tail":
                w_ref = neg_mask.astype(np.float64)
            else:
                w_ref = np.abs(r)
            kstr = _refine_kmer8_by_ic_centering(raw_kstr, tr_seqs, weights=w_ref, flank=4)
            if any(_kmer_overlap_or_hamming_similar(kstr, ex, max_hamming=1, min_shift_overlap=6) for ex in accepted_strs):
                continue
            accepted_strs.append(kstr)
            discovered.append({
                "consensus": kstr,
                "raw_seed": raw_kstr,
                "score": round(score, 3),
                "source": f"{source}:{subsrc}",
                "train_count": int(cnt[code]),
                "train_t": round(float(t_stat[code]), 3),
            })
            added += 1

    _try_add(lin_cands, max_new_linear, "global_t")
    _try_add(tail_cands, max_new_tail, "cat_tail")
    return discovered


def extract_denovo_dna_features(
    seqs: List[str],
    discovered_motifs: List[str],
    prox_top_k: int = 8,
    prox_pairs: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[np.ndarray, List[str], List[Tuple[int, int]]]:
    """Build interpretable motif occupancy + generic proximity-syntax matrix from DE NOVO motifs only.

    Pass `prox_pairs` learned on `train` into `val`, `confirm`, and VEP so feature columns match identically!
    """
    M = len(discovered_motifs)
    N = len(seqs)
    occ = np.zeros((N, M), dtype=np.float64)
    all_pos: List[List[List[int]]] = []
    for r, s in enumerate(seqs):
        pl = [scan_motif_positions(s, c, max_mm=1) for c in discovered_motifs]
        all_pos.append(pl)
        for m in range(M):
            if pl[m]:
                occ[r, m] = 1.0

    if prox_pairs is None:
        freqs = occ.mean(axis=0)
        top_idx = np.argsort(-freqs)[: min(prox_top_k, M)].tolist()
        top_idx.sort()
        prox_pairs = [(top_idx[a], top_idx[b]) for a in range(len(top_idx)) for b in range(a + 1, len(top_idx))]
    prox = np.zeros((N, len(prox_pairs)), dtype=np.float64)

    for r in range(N):
        pl = all_pos[r]
        for p_idx, (i, j) in enumerate(prox_pairs):
            if pl[i] and pl[j]:
                min_gap = min(abs(a - b) - 8 for a in pl[i] for b in pl[j])
                if -2 <= min_gap <= 10:
                    prox[r, p_idx] = 1.0

    X = np.hstack([occ, prox]) if prox.shape[1] > 0 else occ
    names = [f"DN{m}_{discovered_motifs[m]}" for m in range(M)] + [
        f"prox_DN{i}_DN{j}" for i, j in prox_pairs
    ]
    return X, names, prox_pairs


def audit_denovo_motif_recovery(discovered_motifs: List[str], active_used_motifs: List[str]) -> Dict[str, Any]:
    """Independent evaluator-only audit matching de novo discovered motifs against hidden truth."""
    def _match_set(pool: List[str], idx_range) -> Dict[str, Optional[str]]:
        out: Dict[str, Optional[str]] = {}
        for m_i in idx_range:
            true_c = MOTIF_CONSENSUSES[m_i]
            matched = None
            for cand in pool:
                if _kmer_overlap_or_hamming_similar(cand, true_c, max_hamming=1, min_shift_overlap=6):
                    matched = cand
                    break
            out[f"M{m_i}_{true_c}"] = matched
        return out

    lib_core = _match_set(discovered_motifs, range(0, 7))
    lib_weak = _match_set(discovered_motifs, range(7, 11))
    lib_rare = _match_set(discovered_motifs, range(11, 15))
    lib_decoy = _match_set(discovered_motifs, range(15, 18))

    used_core = _match_set(active_used_motifs, range(0, 7))
    used_weak = _match_set(active_used_motifs, range(7, 11))
    used_rare = _match_set(active_used_motifs, range(11, 15))
    used_decoy = _match_set(active_used_motifs, range(15, 18))

    return {
        "library_discovered_total": len(discovered_motifs),
        "library_core_epistatic_of_7": sum(v is not None for v in lib_core.values()),
        "library_weak_tail_of_4": sum(v is not None for v in lib_weak.values()),
        "library_rare_dimer_motifs_of_4": sum(v is not None for v in lib_rare.values()),
        "library_decoys_present_of_3": sum(v is not None for v in lib_decoy.values()),
        "final_model_core_epistatic_of_7": sum(v is not None for v in used_core.values()),
        "final_model_weak_tail_of_4": sum(v is not None for v in used_weak.values()),
        "final_model_rare_dimer_motifs_of_4": sum(v is not None for v in used_rare.values()),
        "final_model_decoys_used_of_3": sum(v is not None for v in used_decoy.values()),
        "final_model_matches": {
            "core_epistatic": used_core,
            "weak_tail": used_weak,
            "rare_dimers": used_rare,
            "decoys": used_decoy,
        },
    }


def run_denovo_epistatic_dna_benchmark(
    out_dir: Optional[Path] = None,
    n_train: int = 1600,
    n_dev: int = 500,
    n_confirm: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """End-to-end TRUE DE NOVO DNA benchmark (zero motif hints!) under full F45 multi-metric vector."""
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oracle = HiddenPowerLawDNAOracle(seq_len=120, sigma=0.25, seed=seed)

    tr_seqs, y_tr, _, _ = oracle.sample_sequences(n_train, seed=seed + 1, interventional=False)
    va_seqs, y_va, _, _ = oracle.sample_sequences(n_dev, seed=seed + 2, interventional=False)
    co_seqs, y_co, y_co_clean, masks_co = oracle.sample_sequences(n_confirm, seed=seed + 3, interventional=True)

    # 1. End-to-End Dilated Sequence CNN (raw 120-bp DNA, zero motif hints!)
    cnn = DilatedSequenceNet(hidden=64, stranded=True)
    cnn, _ = train_expression_model(cnn, tr_seqs, y_tr, va_seqs, y_va, epochs=22, lr=2.5e-3, seed=seed, device=dev)
    pred_cnn_co = predict_expression(cnn, co_seqs, device=dev)

    # 2. Iterative Residual-Guided De Novo Motif Discovery + Epistatic Controller (ZERO motif hints!)
    discovered_log: List[Dict[str, Any]] = []
    motifs_found: List[str] = []

    # Pass 1: Mine initial motifs from raw y_tr residuals
    p1_new = mine_denovo_motifs_from_residuals(
        tr_seqs, y_tr - float(np.mean(y_tr)), motifs_found,
        max_new_linear=14, max_new_tail=8, min_count=10, t_thresh=3.5, tail_z_thresh=4.0,
    )
    discovered_log.append({"pass": 1, "added": p1_new})
    motifs_found.extend([d["consensus"] for d in p1_new])

    X_tr1, names1, pp1 = extract_denovo_dna_features(tr_seqs, motifs_found, prox_top_k=8)
    X_va1, _, _ = extract_denovo_dna_features(va_seqs, motifs_found, prox_pairs=pp1)
    ctrl1 = RecursiveDiscoveryController(
        var_names=names1, domain_bounds=(0.0, 1.0), max_iterations=24, experimental_budget=0, seed=seed
    )
    ctrl1.residual_analyzer.n_folds = 3
    res1 = ctrl1.run(X_tr1, y_tr, X_va1, y_va)
    m1 = res1["final_model"]
    r_tr1 = y_tr - m1.predict_mean(X_tr1)

    # Pass 2: Residual-guided de novo mining on Pass-1 residuals (exposes masked repressors, weak tail, rare dimers!)
    p2_new = mine_denovo_motifs_from_residuals(
        tr_seqs, r_tr1, motifs_found,
        max_new_linear=8, max_new_tail=8, min_count=10, t_thresh=3.4, tail_z_thresh=4.0, cat_tail_thresh=1.2,
    )
    discovered_log.append({"pass": 2, "added": p2_new})
    motifs_found.extend([d["consensus"] for d in p2_new])

    # Extract final de novo feature matrix using top-10 frequent motifs for generic proximity syntax (locked from train!)
    X_tr, names, pp_final = extract_denovo_dna_features(tr_seqs, motifs_found, prox_top_k=10)
    X_va, _, _ = extract_denovo_dna_features(va_seqs, motifs_found, prox_pairs=pp_final)
    X_co, _, _ = extract_denovo_dna_features(co_seqs, motifs_found, prox_pairs=pp_final)
    M_dn = len(motifs_found)

    # Pass 2 full RecursiveDiscoveryController on expanded de novo motif library
    ctrl2 = RecursiveDiscoveryController(
        var_names=names, domain_bounds=(0.0, 1.0), max_iterations=30, experimental_budget=0, seed=seed + 10
    )
    ctrl2.residual_analyzer.n_folds = 3
    res2 = ctrl2.run(X_tr, y_tr, X_va, y_va)
    final_m = res2["final_model"]
    pred_disc_co = final_m.predict_mean(X_co)

    # Pass 3 check: if any catastrophic residual > 1.1 remains on train, mine once more and refit!
    r_tr2 = y_tr - final_m.predict_mean(X_tr)
    p3_new = mine_denovo_motifs_from_residuals(
        tr_seqs, r_tr2, motifs_found,
        max_new_linear=6, max_new_tail=6, min_count=10, t_thresh=3.5, tail_z_thresh=4.2, cat_tail_thresh=1.1,
    )
    if p3_new:
        discovered_log.append({"pass": 3, "added": p3_new})
        motifs_found.extend([d["consensus"] for d in p3_new])
        X_tr_3, names_3, pp_3 = extract_denovo_dna_features(tr_seqs, motifs_found, prox_top_k=10)
        X_va_3, _, _ = extract_denovo_dna_features(va_seqs, motifs_found, prox_pairs=pp_3)
        X_co_3, _, _ = extract_denovo_dna_features(co_seqs, motifs_found, prox_pairs=pp_3)
        ctrl3 = RecursiveDiscoveryController(
            var_names=names_3, domain_bounds=(0.0, 1.0), max_iterations=30, experimental_budget=0, seed=seed + 20
        )
        ctrl3.residual_analyzer.n_folds = 3
        res3 = ctrl3.run(X_tr_3, y_tr, X_va_3, y_va)
        if res3["final_model"].nll_nats(X_va_3, y_va) < final_m.nll_nats(X_va, y_va):
            res2 = res3
            final_m = res3["final_model"]
            X_tr, X_va, X_co = X_tr_3, X_va_3, X_co_3
            names, pp_final = names_3, pp_3
            M_dn = len(motifs_found)
            pred_disc_co = final_m.predict_mean(X_co)
        else:
            # Revert motifs_found to Pass-2 set if Pass-3 didn't improve dev NLL
            motifs_found = motifs_found[: len(motifs_found) - len(p3_new)]

    # De novo baselines on the exact same discovered features
    add_ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr[:, :M_dn], y_tr)
    pred_add_co = add_ridge.predict(X_co[:, :M_dn])

    gbdt = HistGradientBoostingRegressor(
        max_depth=5, max_iter=180, learning_rate=0.06, min_samples_leaf=10, random_state=seed
    ).fit(X_tr, y_tr)
    pred_gbdt_co = gbdt.predict(X_co)

    # Determine which discovered motifs are actually retained in the final interpretable equation
    # (note: proximity channels `prox_DN{i}_DN{j}` reference motifs i and j)
    active_motif_idxs = set()
    for t in final_m.terms:
        for v in t.vars:
            nm = names[v]
            if nm.startswith("DN"):
                active_motif_idxs.add(int(nm.split("_")[0][2:]))
            elif nm.startswith("prox_DN"):
                parts = nm.split("_")
                active_motif_idxs.add(int(parts[1][2:]))
                active_motif_idxs.add(int(parts[2][2:]))
    active_used_motifs = [motifs_found[i] for i in sorted(active_motif_idxs)]

    # 1-bp VEP catastrophic-error evaluation (strictly using locked de novo feature extractor!)
    def _feat_fn(s_list: List[str]) -> np.ndarray:
        return extract_denovo_dna_features(s_list, motifs_found, prox_pairs=pp_final)[0]

    vep_cnn = evaluate_1bp_vep_catastrophic(oracle, co_seqs, lambda s: predict_expression(cnn, s, device=dev), seed=seed)
    vep_add = evaluate_1bp_vep_catastrophic(oracle, co_seqs, lambda s: add_ridge.predict(_feat_fn(s)[:, :M_dn]), seed=seed)
    vep_gbdt = evaluate_1bp_vep_catastrophic(oracle, co_seqs, lambda s: gbdt.predict(_feat_fn(s)), seed=seed)
    vep_disc = evaluate_1bp_vep_catastrophic(oracle, co_seqs, lambda s: final_m.predict_mean(_feat_fn(s)), seed=seed)

    recovery_audit = audit_denovo_motif_recovery(motifs_found, active_used_motifs)
    retention_trace = [
        {"iter": im["iter"], "stage": im["stage"], "n_terms": im["dev_score"]["n_terms"], "dev_r2": im["dev_score"]["r2"], "dev_nll": im["dev_score"]["nll_nats"]}
        for im in res2["intermediate_models"]
    ]

    report = {
        "benchmark": "TRUE_DE_NOVO_PowerLawEpistaticDNA120bp (ZERO motif hints! Raw 120-bp ACGT + expression only)",
        "splits": {"train": n_train, "dev": n_dev, "confirm_interventional": n_confirm},
        "denovo_mining_passes": discovered_log,
        "f45_confirmation_metrics": {
            "EndToEnd_DilatedCNN": {**compute_epistatic_and_catastrophic_metrics(y_co, y_co_clean, pred_cnn_co, masks_co), **vep_cnn},
            "DeNovo_Additive_Ridge": {**compute_epistatic_and_catastrophic_metrics(y_co, y_co_clean, pred_add_co, masks_co), **vep_add},
            "DeNovo_HistGBDT": {**compute_epistatic_and_catastrophic_metrics(y_co, y_co_clean, pred_gbdt_co, masks_co), **vep_gbdt},
            "DeNovo_Discovery_Engine": {**compute_epistatic_and_catastrophic_metrics(y_co, y_co_clean, pred_disc_co, masks_co), **vep_disc},
        },
        "denovo_motif_and_mechanism_audit": {
            **recovery_audit,
            "discovered_terms": [t.format_expr(names) for t in final_m.terms],
            "final_equation": res2["final_equation"],
            "feature_acquisition_retention_trace": retention_trace,
        },
        "reusable_holdout_audit": res2["reusable_holdout_audit"],
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "denovo_epistatic_dna_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    out_p = Path(__file__).resolve().parent.parent / "runs" / "discovery_engine_denovo_epistatic_dna"
    rep = run_denovo_epistatic_dna_benchmark(out_dir=out_p, seed=2026)
    print(json.dumps({
        "f45_confirmation_metrics": rep["f45_confirmation_metrics"],
        "denovo_audit": {k: v for k, v in rep["denovo_motif_and_mechanism_audit"].items() if k != "feature_acquisition_retention_trace"},
        "wall_clock_s": rep["wall_clock_s"],
    }, indent=2))
