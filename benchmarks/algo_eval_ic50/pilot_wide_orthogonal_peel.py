#!/usr/bin/env python3
"""
Pure-NumPy Pilot on the Rung 1 IC50 (M50) Rare-under-Masking Task:
Comparing:
  1. oracle_true_pwms       (known-motif Ridge ceiling)
  2. wide_1cycle            (1-cycle wide batch k-mer + PWM polish, no residual orthogonalisation)
  3. wide_orth_multicycle   (4-cycle Wide -> Orthogonalise Residual -> Wide PWM bank + exact VarPro Ridge)

Directly tests the Theory of Experimental Science principle:
  - 1-cycle wide extraction gets swamped by M_bg = 48 dominant background motifs.
  - Multi-cycle Wide -> Think (exact orthogonal residual r_perp) -> Wide peels
    dominant background variance cleanly so rare masked motifs emerge.

Pure NumPy (zero PyTorch dependency).
"""

from __future__ import annotations

import json
import time
import numpy as np

RC_IDX = np.array([3, 2, 1, 0], dtype=np.int64)


def rc_pwm(pwm: np.ndarray) -> np.ndarray:
    return pwm[RC_IDX, ::-1].copy()


def pwm_to_logodds(probs: np.ndarray) -> np.ndarray:
    lo = np.log2(np.clip(probs, 1e-4, 1.0) / 0.25)
    lo = lo - lo.mean(axis=0, keepdims=True)
    return lo.astype(np.float64)


def sample_distinct_pwms(n_motifs: int, width: int, rng: np.random.Generator, conc: float = 0.08):
    probs_list, lo_list, cons_list = [], [], []
    attempts = 0
    while len(probs_list) < n_motifs:
        attempts += 1
        if attempts > n_motifs * 300:
            raise RuntimeError("Could not sample distinct PWMs")
        cols = rng.dirichlet(np.full(4, conc), size=width).T
        if np.sum(cols.max(axis=0) >= 0.80) < max(width - 1, 5):
            continue
        cons = cols.argmax(axis=0)
        rc_cons = RC_IDX[cons[::-1]]
        if np.sum(cons != rc_cons) < 2:
            continue
        if any(np.sum(cons != p) < 3 or np.sum(rc_cons != p) < 3 for p in cons_list):
            continue
        probs_list.append(cols)
        lo_list.append(pwm_to_logodds(cols))
        cons_list.append(cons)
    return np.stack(probs_list, axis=0), np.stack(lo_list, axis=0)


def scan_pwms_max_np(seqs: np.ndarray, pwms_lo: np.ndarray) -> np.ndarray:
    """
    Fast pure-NumPy reverse-complement max-score scanning.
    seqs: [N, L] int8 in {0,1,2,3}
    pwms_lo: [M, 4, W] float64
    Returns: [N, M] max score across positions and both strands.
    """
    N, L = seqs.shape
    M, _, W = pwms_lo.shape
    n_pos = L - W + 1
    # One-hot sliding windows via strided view or direct indexing
    # Vectorized over positions: [N, n_pos, W]
    idx = np.arange(n_pos)[None, :, None] + np.arange(W)[None, None, :]
    windows = seqs[:, idx]  # [N, n_pos, W]
    # Flatten to one-hot [N * n_pos, 4 * W] -> matmul with [4 * W, 2 * M]
    # Memory-efficient chunking over N
    pwms_rc = np.stack([rc_pwm(p) for p in pwms_lo], axis=0)
    # Reshape PWMs to [W, 4, M] -> [4*W, M]
    W_fwd = np.transpose(pwms_lo, (2, 1, 0)).reshape(4 * W, M)
    W_rc = np.transpose(pwms_rc, (2, 1, 0)).reshape(4 * W, M)
    W_both = np.concatenate([W_fwd, W_rc], axis=1)  # [4*W, 2*M]

    out = np.full((N, M), -1e9, dtype=np.float64)
    chunk = 256
    eye4 = np.eye(4, dtype=np.float64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        w_sub = windows[start:end]  # [B, n_pos, W]
        B = end - start
        oh = eye4[w_sub].reshape(B * n_pos, 4 * W)
        sc = (oh @ W_both).reshape(B, n_pos, 2 * M)
        sc_max = np.maximum(sc[:, :, :M].max(axis=1), sc[:, :, M:].max(axis=1))
        out[start:end] = sc_max
    return out


def compute_occ(seqs: np.ndarray, pwms_lo: np.ndarray, frac: float = 0.72, beta: float = 0.6) -> np.ndarray:
    sc = scan_pwms_max_np(seqs, pwms_lo)
    # Per-motif max possible score: sum over columns of max log-odds entry
    max_sc = np.sum(np.max(pwms_lo, axis=1), axis=1)  # [M,]
    tau = frac * max_sc[None, :]
    return 1.0 / (1.0 + np.exp(-np.clip(beta * (sc - tau), -30.0, 30.0)))


def make_ic50_dataset(
    m_bg: int,
    n_rare: int = 6,
    n_null: int = 4,
    n_train: int = 2000,
    n_test: int = 1000,
    seq_len: int = 80,
    width: int = 8,
    seed: int = 10,
):
    rng = np.random.default_rng(seed)
    n_tot = m_bg + n_rare + n_null
    probs, lo = sample_distinct_pwms(n_tot, width, rng)

    bg_lo = lo[:m_bg]
    rare_lo = lo[m_bg : m_bg + n_rare]
    null_lo = lo[m_bg + n_rare :]
    bg_probs = probs[:m_bg]
    rare_probs = probs[m_bg : m_bg + n_rare]

    # True weights: background motifs strong & frequent, rare motifs sparse (~3%)
    w_bg = rng.choice([-1.0, 1.0], size=m_bg) * rng.uniform(1.5, 2.5, size=m_bg)
    w_rare = rng.choice([-1.0, 1.0], size=n_rare) * rng.uniform(1.2, 1.8, size=n_rare)

    def gen_seqs(n: int):
        seqs = rng.integers(0, 4, size=(n, seq_len), dtype=np.int8)
        # Implant background motifs at ~15% frequency each
        for j in range(m_bg):
            mask = rng.random(n) < 0.15
            for idx_s in np.where(mask)[0]:
                pos = int(rng.integers(0, seq_len - width + 1))
                # Sample from PWM
                p = bg_probs[j]
                if rng.random() < 0.5:
                    p = rc_pwm(p)
                for col in range(width):
                    seqs[idx_s, pos + col] = rng.choice(4, p=p[:, col])
        # Implant rare motifs at ~3.5% frequency each
        for j in range(n_rare):
            mask = rng.random(n) < 0.035
            for idx_s in np.where(mask)[0]:
                pos = int(rng.integers(0, seq_len - width + 1))
                p = rare_probs[j]
                if rng.random() < 0.5:
                    p = rc_pwm(p)
                for col in range(width):
                    seqs[idx_s, pos + col] = rng.choice(4, p=p[:, col])
        occ_all = compute_occ(seqs, lo[: m_bg + n_rare])
        y_clean = occ_all[:, :m_bg] @ w_bg + occ_all[:, m_bg:] @ w_rare
        y = y_clean + rng.normal(0.0, 0.25, size=n)
        return seqs, y, y_clean

    x_tr, y_tr, _ = gen_seqs(n_train)
    x_te, y_te, y_te_clean = gen_seqs(n_test)
    return {
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_te": x_te,
        "y_te": y_te,
        "y_te_clean": y_te_clean,
        "bg_lo": bg_lo,
        "rare_lo": rare_lo,
        "null_lo": null_lo,
        "w_bg": w_bg,
        "w_rare": w_rare,
        "all_true_lo": lo[: m_bg + n_rare],
    }


def extract_canonical_kmer_matrix(seqs: np.ndarray, k: int = 6):
    """Build binary presence matrix [N, n_canon] for all canonical k-mers (k=6 -> 2080 features)."""
    N, L = seqs.shape
    powers = (4 ** np.arange(k - 1, -1, -1, dtype=np.int32))
    # Build canonical lookup table for 4^k k-mers
    n_all = 4 ** k
    rc_table = np.zeros(n_all, dtype=np.int32)
    for code in range(n_all):
        tmp = code
        rc_code = 0
        for _ in range(k):
            base = tmp & 3
            tmp >>= 2
            rc_code = (rc_code << 2) | (3 - base)
        rc_table[code] = min(code, rc_code)
    uniq, inv = np.unique(rc_table, return_inverse=True)
    n_canon = len(uniq)

    # Encode all k-mer windows in seqs
    n_pos = L - k + 1
    codes = np.zeros((N, n_pos), dtype=np.int32)
    for j in range(k):
        codes = (codes << 2) | seqs[:, j : j + n_pos].astype(np.int32)
    canon_codes = inv[codes]  # [N, n_pos]

    X = np.zeros((N, n_canon), dtype=np.float64)
    rows = np.repeat(np.arange(N), n_pos)
    X[rows, canon_codes.ravel()] = 1.0
    return X, uniq, codes, canon_codes


def kmer_code_to_pwm(code: int, k: int = 6, width: int = 8) -> np.ndarray:
    """Embed a k-mer seed into a centered width-bp PWM."""
    bases = []
    tmp = code
    for _ in range(k):
        bases.append(tmp & 3)
        tmp >>= 2
    bases = bases[::-1]
    probs = np.full((4, width), 0.25, dtype=np.float64)
    pad = (width - k) // 2
    for j, b in enumerate(bases):
        probs[:, pad + j] = 0.02
        probs[b, pad + j] = 0.94
    return pwm_to_logodds(probs)


def polish_pwm_from_hits(
    seqs: np.ndarray,
    residual: np.ndarray,
    seed_pwm: np.ndarray,
    width: int = 8,
) -> np.ndarray:
    """Polish a seed PWM using residual-weighted alignment of top matching windows."""
    N, L = seqs.shape
    n_pos = L - width + 1
    idx = np.arange(n_pos)[None, :, None] + np.arange(width)[None, None, :]
    windows = seqs[:, idx]  # [N, n_pos, W]
    eye4 = np.eye(4, dtype=np.float64)
    W_fwd = np.transpose(seed_pwm, (1, 0)).reshape(4 * width)
    W_rc = np.transpose(rc_pwm(seed_pwm), (1, 0)).reshape(4 * width)

    # Find best position & strand per sequence
    best_pos = np.zeros(N, dtype=np.int32)
    best_rc = np.zeros(N, dtype=bool)
    best_sc = np.full(N, -1e9, dtype=np.float64)
    chunk = 512
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        oh = eye4[windows[s:e]].reshape((e - s) * n_pos, 4 * width)
        sf = (oh @ W_fwd).reshape(e - s, n_pos)
        sr = (oh @ W_rc).reshape(e - s, n_pos)
        pf = np.argmax(sf, axis=1)
        pr = np.argmax(sr, axis=1)
        mf = sf[np.arange(e - s), pf]
        mr = sr[np.arange(e - s), pr]
        use_rc = mr > mf
        best_pos[s:e] = np.where(use_rc, pr, pf)
        best_rc[s:e] = use_rc
        best_sc[s:e] = np.where(use_rc, mr, mf)

    # Select sequences with high seed match AND consistent residual sign
    hit_mask = best_sc >= np.percentile(best_sc, 92)
    if np.sum(hit_mask) < 10:
        return seed_pwm
    sign = 1.0 if np.mean(residual[hit_mask]) >= 0 else -1.0
    weights = np.maximum(0.0, sign * residual[hit_mask])
    if np.sum(weights) < 1e-6:
        return seed_pwm

    counts = np.full((4, width), 0.5, dtype=np.float64)
    for seq_i, w_i in zip(np.where(hit_mask)[0], weights):
        win = seqs[seq_i, best_pos[seq_i] : best_pos[seq_i] + width]
        if best_rc[seq_i]:
            win = RC_IDX[win[::-1]]
        for col in range(width):
            counts[win[col], col] += w_i
    probs = counts / counts.sum(axis=0, keepdims=True)
    return pwm_to_logodds(probs)


def fit_ridge(Phi: np.ndarray, y: np.ndarray, lam: float = 1.0) -> tuple[np.ndarray, float]:
    N, M = Phi.shape
    X = np.column_stack([Phi, np.ones(N)])
    reg = np.eye(M + 1) * lam
    reg[-1, -1] = 0.0
    w = np.linalg.solve(X.T @ X + reg, X.T @ y)
    return w[:-1], float(w[-1])


def eval_intervention_recovery(
    predict_fn,
    rare_lo: np.ndarray,
    null_lo: np.ndarray,
    w_rare: np.ndarray,
    seq_len: int = 80,
    seed: int = 999,
) -> tuple[float, float, float]:
    """Measure rare motif recovery via synthetic implant interventions (matching eval_ic50)."""
    rng = np.random.default_rng(seed)
    n_bg_seqs = 128
    base_seqs = rng.integers(0, 4, size=(n_bg_seqs, seq_len), dtype=np.int8)
    base_pred = predict_fn(base_seqs)

    def measure_motif(pwm_lo):
        # Implant consensus of pwm_lo into center of base_seqs
        cons = np.argmax(pwm_lo, axis=0)
        W = len(cons)
        pos = (seq_len - W) // 2
        mod = base_seqs.copy()
        mod[:, pos : pos + W] = cons[None, :]
        return float(np.mean(predict_fn(mod) - base_pred))

    null_effs = [measure_motif(null_lo[i]) for i in range(len(null_lo))]
    null_rms = float(np.sqrt(np.mean(np.square(null_effs))))

    ratios = []
    rec = 0
    for i in range(len(rare_lo)):
        est = measure_motif(rare_lo[i])
        ratio = est / w_rare[i]
        ratios.append(ratio)
        if 0.5 <= ratio <= 1.5 and abs(est) > 3.0 * null_rms:
            rec += 1
    return rec / len(rare_lo), float(np.mean(ratios)), null_rms


def run_wide_orthogonal_peel(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    n_cycles: int,
    batch_per_cycle: int,
    width: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Wide -> Think (Orthogonalise Residual) -> Wide PWM discovery.
    - n_cycles = 1: single wide batch without orthogonal residualisation.
    - n_cycles = 4: 4 wide cycles, each peeling a batch from the exact orthogonal residual.
    """
    X_kmer, uniq_codes, _, _ = extract_canonical_kmer_matrix(x_tr, k=6)
    X_centered = X_kmer - X_kmer.mean(axis=0, keepdims=True)
    col_norms = np.sqrt(np.sum(X_centered ** 2, axis=0)) + 1e-8

    pwms: list[np.ndarray] = []
    used_kmers: set[int] = set()
    residual = y_tr - np.mean(y_tr)
    Phi_tr = np.zeros((len(y_tr), 0), dtype=np.float64)
    w_lin = np.zeros(0, dtype=np.float64)
    bias = float(np.mean(y_tr))

    for _cycle in range(n_cycles):
        # Full-width simultaneous scoring of all 2,080 canonical 6-mers against residual
        r_c = residual - np.mean(residual)
        corr = np.abs(X_centered.T @ r_c) / col_norms
        order = np.argsort(-corr)

        new_pwms = []
        for idx in order:
            if idx in used_kmers:
                continue
            code = int(uniq_codes[idx])
            seed_pwm = kmer_code_to_pwm(code, k=6, width=width)
            polished = polish_pwm_from_hits(x_tr, residual, seed_pwm, width=width)
            # Check non-redundancy against already-accepted PWMs
            if pwms or new_pwms:
                existing = np.stack(pwms + new_pwms, axis=0)
                cand_occ = compute_occ(x_tr[:400], polished[None, :, :])[:, 0]
                ex_occ = compute_occ(x_tr[:400], existing)
                c0 = cand_occ - cand_occ.mean()
                e0 = ex_occ - ex_occ.mean(axis=0, keepdims=True)
                denom = (np.linalg.norm(c0) * np.linalg.norm(e0, axis=0)) + 1e-8
                if np.max(np.abs(e0.T @ c0) / denom) > 0.75:
                    used_kmers.add(idx)
                    continue
            used_kmers.add(idx)
            new_pwms.append(polished)
            if len(new_pwms) >= batch_per_cycle:
                break

        if not new_pwms:
            break
        pwms.extend(new_pwms)
        Phi_new = compute_occ(x_tr, np.stack(new_pwms, axis=0))
        Phi_tr = np.column_stack([Phi_tr, Phi_new]) if Phi_tr.shape[1] > 0 else Phi_new
        w_lin, bias = fit_ridge(Phi_tr, y_tr, lam=2.0)
        residual = y_tr - (Phi_tr @ w_lin + bias)

    return np.stack(pwms, axis=0), w_lin, bias


def main():
    print("=" * 84)
    print("Rung 1 IC50 Pilot (Pure NumPy): 1-Cycle Wide vs. 4-Cycle Wide Orthogonal Peel")
    print("=" * 84)
    results = {}
    for m_bg in [0, 4, 16, 48]:
        data = make_ic50_dataset(m_bg=m_bg, seed=10)
        x_tr, y_tr, x_te, y_te = data["x_tr"], data["y_tr"], data["x_te"], data["y_te"]

        # 1. Oracle true PWMs
        Phi_tr_o = compute_occ(x_tr, data["all_true_lo"])
        Phi_te_o = compute_occ(x_te, data["all_true_lo"])
        w_o, b_o = fit_ridge(Phi_tr_o, y_tr, lam=1.0)
        r2_o = 1.0 - np.mean((y_te - (Phi_te_o @ w_o + b_o)) ** 2) / np.var(y_te)
        rec_o, rat_o, nrms_o = eval_intervention_recovery(
            lambda s: compute_occ(s, data["all_true_lo"]) @ w_o + b_o,
            data["rare_lo"], data["null_lo"], data["w_rare"],
        )

        # 2. 1-cycle wide (same total bank budget: m_bg + 16 motifs in 1 shot, no orthogonalisation)
        t0 = time.perf_counter()
        total_k = max(16, m_bg + 16)
        pwms_1, w_1, b_1 = run_wide_orthogonal_peel(x_tr, y_tr, n_cycles=1, batch_per_cycle=total_k)
        dt_1 = time.perf_counter() - t0
        Phi_te_1 = compute_occ(x_te, pwms_1)
        r2_1 = 1.0 - np.mean((y_te - (Phi_te_1 @ w_1 + b_1)) ** 2) / np.var(y_te)
        rec_1, rat_1, nrms_1 = eval_intervention_recovery(
            lambda s: compute_occ(s, pwms_1) @ w_1 + b_1,
            data["rare_lo"], data["null_lo"], data["w_rare"],
        )

        # 3. 4-cycle Wide -> Orthogonalise Residual -> Wide (same total budget split across 4 cycles!)
        t0 = time.perf_counter()
        per_c = max(4, total_k // 4)
        pwms_4, w_4, b_4 = run_wide_orthogonal_peel(x_tr, y_tr, n_cycles=4, batch_per_cycle=per_c)
        dt_4 = time.perf_counter() - t0
        Phi_te_4 = compute_occ(x_te, pwms_4)
        r2_4 = 1.0 - np.mean((y_te - (Phi_te_4 @ w_4 + b_4)) ** 2) / np.var(y_te)
        rec_4, rat_4, nrms_4 = eval_intervention_recovery(
            lambda s: compute_occ(s, pwms_4) @ w_4 + b_4,
            data["rare_lo"], data["null_lo"], data["w_rare"],
        )

        print(f"\nM_bg = {m_bg:2d} (bank budget = {total_k} PWMs):")
        print(f"  oracle_true_pwms     | rare_rec={rec_o:5.1%} | ratio={rat_o:.3f} | null_rms={nrms_o:.3f} | test_R2={r2_o:.4f}")
        print(f"  wide_1cycle          | rare_rec={rec_1:5.1%} | ratio={rat_1:.3f} | null_rms={nrms_1:.3f} | test_R2={r2_1:.4f} | {dt_1:.2f}s")
        print(f"  wide_orth_4cycles    | rare_rec={rec_4:5.1%} | ratio={rat_4:.3f} | null_rms={nrms_4:.3f} | test_R2={r2_4:.4f} | {dt_4:.2f}s")

        results[str(m_bg)] = {
            "oracle": {"rare_rec": rec_o, "ratio": rat_o, "test_r2": r2_o},
            "wide_1cycle": {"rare_rec": rec_1, "ratio": rat_1, "test_r2": r2_1, "sec": dt_1},
            "wide_orth_4cycles": {"rare_rec": rec_4, "ratio": rat_4, "test_r2": r2_4, "sec": dt_4},
        }
    with open("benchmarks/algo_eval_ic50/results/wide_orth_pilot.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
