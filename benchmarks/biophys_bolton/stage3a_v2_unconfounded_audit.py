#!/usr/bin/env python3
"""
Stage 3a-v2 Precision Audit (100% Unconfounded):
  1. Bias-free same-molecule collective nucleosome movement test:
     Assigns each molecule's dyads to FIXED locus-consensus peaks (strictly INDEPENDENT
     of neighbor dyad positions, ZERO prev_d conditioning!) and compares same-molecule
     r(dx_k, dx_{k+1}) & conditional push-amplitude against exact cross-molecule null.
  2. Quantifies exact held-out AUROC (train chr20:1-41Mb -> test chr20:49-63Mb) of each
     border-stopping feature class for predicting SHARP vs. FUZZY +1 nucleosome borders,
     including relative-IC-calibrated CTCF / ZNF143 / ETS / YY1 / NRF1, SP1/GC-box,
     G-quadruplex (G4), sharp GC-step cliff, unmethylated CpG density, and 5mC drop!
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pysam

from stage3a_border_and_collective_discovery import (
    ATLAS_DIR,
    BAM_PATH,
    G4_FWD_RE,
    G4_REV_RE,
    load_160tf_pwms,
    rc_str,
)


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # tie handling approx
    sum_pos = ranks[y_true == 1].sum()
    n_p, n_n = len(pos), len(neg)
    return float((sum_pos - n_p * (n_p + 1) / 2.0) / (n_p * n_n))


def run_unconfounded_audit(bam: pysam.AlignmentFile, chrom: str, rs: int, re_: int, pwms_160: List):
    bins = [(130, 165, "tight_130_165"), (165, 205, "canon_165_205"), (205, 260, "loose_205_260"), (260, 500, "across_gap_260_500")]
    same_p = {b[2]: ([], []) for b in bins}
    null_p = {b[2]: ([], []) for b in bins}
    lag2_s, lag2_n = ([], []), ([], [])
    lag3_s, lag3_n = ([], []), ([], [])
    push_dx2, pull_dx2 = [], []
    # Also fixed-window array around MSP borders (STRICTLY fixed targets d1_mean + (rk-1)*185, NO prev_d!)
    fixed_rank_stds = {1: [], 2: [], 3: [], 4: []}
    fixed_rank_same = {1: ([], []), 2: ([], []), 3: ([], [])}
    fixed_rank_null = {1: ([], []), 2: ([], []), 3: ([], [])}

    borders = []
    rng = np.random.default_rng(7)
    chunk_size = 2_000_000

    for c0 in range(rs, re_, chunk_size):
        c1 = min(c0 + chunk_size, re_)
        clen = c1 - c0
        base_cnt = np.zeros((4, clen), dtype=np.uint16)
        cov = np.zeros(clen, dtype=np.uint16)
        mc_sum = np.zeros(clen, dtype=np.float32)
        mc_obs = np.zeros(clen, dtype=np.uint16)
        msp_cov = np.zeros(clen, dtype=np.uint16)
        dyad_hist = np.zeros(clen, dtype=np.uint16)
        reads = []

        for r in bam.fetch(chrom, c0, c1):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapping_quality < 20:
                continue
            seq = r.query_sequence
            if not seq or not r.modified_bases:
                continue
            qlen = len(seq)
            is_rev = r.is_reverse
            q_to_r = np.full(qlen, -1, dtype=np.int32)
            qi, ri = 0, r.reference_start
            for op, ln in (r.cigartuples or ()):
                if op in (0, 7, 8):
                    lo, hi = max(ri, c0), min(ri + ln, c1)
                    if hi > lo:
                        q_to_r[qi + (lo - ri) : qi + (hi - ri)] = np.arange(lo - c0, hi - c0, dtype=np.int32)
                    qi += ln; ri += ln
                elif op in (1, 4):
                    qi += ln
                elif op in (2, 3):
                    ri += ln
            vq = np.flatnonzero(q_to_r >= 0)
            if len(vq) < 500:
                continue
            vr = q_to_r[vq]
            cov[vr] += 1
            sb = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)[vq]
            base_cnt[0, vr[sb == 65]] += 1
            base_cnt[1, vr[sb == 67]] += 1
            base_cnt[2, vr[sb == 71]] += 1
            base_cnt[3, vr[sb == 84]] += 1

            for (_, _, code), vals in r.modified_bases.items():
                if code == "m":
                    for qp, ml in vals:
                        rp = int(q_to_r[qp])
                        if rp >= 0:
                            mc_sum[rp] += float(ml) / 255.0
                            mc_obs[rp] += 1

            r_dyads = []
            if r.has_tag("ns") and r.has_tag("nl"):
                for s_mol, ln_mol in zip(r.get_tag("ns"), r.get_tag("nl")):
                    if 90 <= ln_mol <= 220:
                        mid = int(s_mol) + int(ln_mol) // 2
                        mq = (qlen - 1 - mid) if is_rev else mid
                        if 0 <= mq < qlen:
                            rp = int(q_to_r[mq])
                            if rp >= 0:
                                r_dyads.append(rp)
                                dyad_hist[rp] += 1
            r_dyads.sort()
            if len(r_dyads) >= 4:
                reads.append((int(vr[0]), int(vr[-1]), np.array(r_dyads, dtype=np.int32)))

            if r.has_tag("as") and r.has_tag("al"):
                for s_mol, ln_mol in zip(r.get_tag("as"), r.get_tag("al")):
                    if ln_mol >= 100:
                        qs, qe = (qlen - int(s_mol) - int(ln_mol), qlen - int(s_mol)) if is_rev else (int(s_mol), int(s_mol) + int(ln_mol))
                        qs, qe = max(0, qs), min(qlen, qe)
                        if qe > qs:
                            rs_arr = q_to_r[qs:qe]
                            rs_arr = rs_arr[rs_arr >= 0]
                            if len(rs_arr) >= 80:
                                msp_cov[rs_arr] += 1

        if len(reads) < 20:
            continue
        dom = np.argmax(base_cnt, axis=0)
        seq_chunk = "".join(np.array(list("ACGT"))[dom])
        cov_f = np.maximum(cov.astype(np.float32), 1.0)
        msp_frac = msp_cov.astype(np.float32) / cov_f
        mc_rate = np.where(mc_obs > 0, mc_sum / np.maximum(mc_obs.astype(np.float32), 1.0), -1.0)

        # Smooth dyad density (Gaussian-like 25-bp sum of dyad prob per bp -> peak ~0.15-0.40 when well-positioned!)
        dyad_sm = np.convolve(dyad_hist.astype(np.float32) / cov_f, np.ones(25, dtype=np.float32), mode="same")

        # 1. UNCONFOUNDED fixed-peak collective sliding across interior 2-kb windows!
        for w0 in range(1000, clen - 3000, 4000):
            w1 = w0 + 2000
            if cov[w0:w1].min() < 10:
                continue
            sub_fibs = [rd[2][(rd[2] >= w0) & (rd[2] < w1)] for rd in reads if rd[0] <= w0 and rd[1] >= w1]
            if len(sub_fibs) < 10:
                continue
            sub_sm = dyad_sm[w0:w1]
            # Greedy local maxima >= 0.08 separated by >= 140 bp
            peaks = []
            for p in range(70, 1930):
                if sub_sm[p] >= 0.08 and sub_sm[p] == sub_sm[p - 45 : p + 46].max():
                    if not peaks or (p - peaks[-1]) >= 140:
                        peaks.append(w0 + p)
            if len(peaks) < 4:
                continue
            peaks_arr = np.array(peaks, dtype=np.int32)
            M, K = len(sub_fibs), len(peaks_arr)
            # Assign each molecule's dyad to FIXED peak pk within STRICT +-50 bp (disjoint since sep >= 140 bp -> ZERO overlap!)
            dx_mat = np.full((M, K), np.nan, dtype=np.float32)
            for mi, fib in enumerate(sub_fibs):
                if len(fib) == 0:
                    continue
                for ki, pk in enumerate(peaks_arr):
                    diffs = fib - pk
                    bi = int(np.argmin(np.abs(diffs)))
                    if abs(diffs[bi]) <= 50:
                        dx_mat[mi, ki] = float(diffs[bi])
            col_cnt = np.sum(~np.isnan(dx_mat), axis=0)
            col_mean = np.nanmean(dx_mat, axis=0)
            dx_c = dx_mat - col_mean[None, :]
            true_pos = peaks_arr + np.nan_to_num(col_mean)

            for ki in range(K - 1):
                if col_cnt[ki] < 8 or col_cnt[ki + 1] < 8:
                    continue
                sep = float(true_pos[ki + 1] - true_pos[ki])
                ok = (~np.isnan(dx_c[:, ki])) & (~np.isnan(dx_c[:, ki + 1]))
                if ok.sum() < 8:
                    continue
                v1, v2 = dx_c[ok, ki], dx_c[ok, ki + 1]
                for lo_d, hi_d, bname in bins:
                    if lo_d <= sep < hi_d:
                        same_p[bname][0].extend(v1.tolist())
                        same_p[bname][1].extend(v2.tolist())
                        perm = rng.permutation(len(v2))
                        null_p[bname][0].extend(v1.tolist())
                        null_p[bname][1].extend(v2[perm].tolist())
                        if lo_d < 205:
                            push_dx2.extend(v2[v1 >= 15.0].tolist())
                            pull_dx2.extend(v2[v1 <= -15.0].tolist())
                        break
                if ki + 2 < K and col_cnt[ki + 2] >= 8 and (true_pos[ki + 2] - true_pos[ki]) < 430:
                    ok2 = (~np.isnan(dx_c[:, ki])) & (~np.isnan(dx_c[:, ki + 2]))
                    if ok2.sum() >= 8:
                        v1_2, v3_2 = dx_c[ok2, ki], dx_c[ok2, ki + 2]
                        lag2_s[0].extend(v1_2.tolist()); lag2_s[1].extend(v3_2.tolist())
                        lag2_n[0].extend(v1_2.tolist()); lag2_n[1].extend(v3_2[rng.permutation(len(v3_2))].tolist())
                if ki + 3 < K and col_cnt[ki + 3] >= 8 and (true_pos[ki + 3] - true_pos[ki]) < 640:
                    ok3 = (~np.isnan(dx_c[:, ki])) & (~np.isnan(dx_c[:, ki + 3]))
                    if ok3.sum() >= 8:
                        v1_3, v4_3 = dx_c[ok3, ki], dx_c[ok3, ki + 3]
                        lag3_s[0].extend(v1_3.tolist()); lag3_s[1].extend(v4_3.tolist())
                        lag3_n[0].extend(v1_3.tolist()); lag3_n[1].extend(v4_3[rng.permutation(len(v4_3))].tolist())

        # 2. UNCONFOUNDED fixed-window array positioning around MSP borders + feature collection
        in_msp = (msp_frac >= 0.30) & (cov >= 10)
        diff_m = np.diff(in_msp.astype(np.int8), prepend=0, append=0)
        for ms, me in zip(np.flatnonzero(diff_m == 1), np.flatnonzero(diff_m == -1)):
            if (me - ms) < 100 or ms < 1000 or me > clen - 1000:
                continue
            for side in (+1, -1):
                edge_ref = me if side == +1 else ms
                lo_r = edge_ref - 200 if side == +1 else edge_ref - 900
                hi_r = edge_ref + 900 if side == +1 else edge_ref + 200
                if cov[lo_r:hi_r].min() < 10:
                    continue
                fibs = [rd[2] for rd in reads if rd[0] <= lo_r and rd[1] >= hi_r]
                if len(fibs) < 10:
                    continue
                # Find consensus +1, +2, +3, +4 peak centers independently from the POOLED dyad histogram!
                all_u = np.concatenate([(f - edge_ref) * side for f in fibs])
                all_u = all_u[(all_u >= 10) & (all_u <= 850)]
                if len(all_u) < 20:
                    continue
                hist_u = np.bincount(all_u.astype(np.int32), minlength=860).astype(np.float32)
                sm_u = np.convolve(hist_u, np.ones(25, dtype=np.float32), mode="same")
                # Locate +1 peak in [30..165], then +2..+4 from POOLED histogram (FIXED per locus, NOT per molecule!)
                p1 = int(30 + np.argmax(sm_u[30:165]))
                if sm_u[p1] < 0.3 * len(fibs):
                    continue
                fixed_pks = [p1]
                for rk in range(2, 5):
                    c_est = fixed_pks[-1] + 185
                    lo_s, hi_s = max(c_est - 40, fixed_pks[-1] + 135), min(c_est + 40, 820)
                    if hi_s <= lo_s:
                        break
                    pk = int(lo_s + np.argmax(sm_u[lo_s:hi_s]))
                    fixed_pks.append(pk)
                if len(fixed_pks) < 4:
                    continue

                # Assign each molecule's dyads INDEPENDENTLY to fixed_pks[0..3] within +-55 bp!
                mat = np.full((len(fibs), 4), np.nan, dtype=np.float32)
                for mi, f in enumerate(fibs):
                    u = (f - edge_ref) * side
                    if len(u) == 0:
                        continue
                    for rk in range(4):
                        diffs = u - fixed_pks[rk]
                        bi = int(np.argmin(np.abs(diffs)))
                        if abs(diffs[bi]) <= 55:
                            mat[mi, rk] = float(diffs[bi])
                cnt0 = int(np.sum(~np.isnan(mat[:, 0])))
                if cnt0 < 8:
                    continue
                d1_std = float(np.nanstd(mat[:, 0]))
                d1_mean = float(fixed_pks[0] + np.nanmean(mat[:, 0]))
                for rk in range(4):
                    v = mat[:, rk]
                    v = v[~np.isnan(v)]
                    if len(v) >= 8:
                        fixed_rank_stds[rk + 1].append(float(np.std(v)))
                for rk in range(3):
                    ok = (~np.isnan(mat[:, rk])) & (~np.isnan(mat[:, rk + 1]))
                    if ok.sum() >= 8:
                        v1 = mat[ok, rk] - mat[ok, rk].mean()
                        v2 = mat[ok, rk + 1] - mat[ok, rk + 1].mean()
                        fixed_rank_same[rk + 1][0].extend(v1.tolist())
                        fixed_rank_same[rk + 1][1].extend(v2.tolist())
                        fixed_rank_null[rk + 1][0].extend(v1.tolist())
                        fixed_rank_null[rk + 1][1].extend(v2[rng.permutation(len(v2))].tolist())

                edge_g = int(round(edge_ref + side * (d1_mean - 73.0)))
                if edge_g < 200 or edge_g > clen - 250:
                    continue
                if side == +1:
                    s_dna = seq_chunk[edge_g - 140 : edge_g + 180]
                    s_mc = mc_rate[edge_g - 140 : edge_g + 180].copy()
                else:
                    s_dna = rc_str(seq_chunk[edge_g - 180 : edge_g + 140])
                    s_mc = mc_rate[edge_g - 180 : edge_g + 140][::-1].copy()
                if len(s_dna) == 320 and "N" not in s_dna:
                    borders.append({"d1_std": d1_std, "dna": s_dna, "mc": s_mc})

    def _r(a, b):
        return round(float(np.corrcoef(a, b)[0, 1]), 4) if len(a) >= 20 else float("nan")

    coll_out = {
        "interior_by_spacing": {
            bname: {
                "n": len(same_p[bname][0]),
                "same_mol_r": _r(same_p[bname][0], same_p[bname][1]),
                "null_r": _r(null_p[bname][0], null_p[bname][1]),
                "same_dir": round(float(np.mean(np.array(same_p[bname][0]) * np.array(same_p[bname][1]) > 0)), 4) if same_p[bname][0] else float("nan"),
            }
            for _, _, bname in bins
        },
        "lag2_same_r": _r(lag2_s[0], lag2_s[1]),
        "lag2_null_r": _r(lag2_n[0], lag2_n[1]),
        "lag3_same_r": _r(lag3_s[0], lag3_s[1]),
        "lag3_null_r": _r(lag3_n[0], lag3_n[1]),
        "push_dx1_ge15_mean_dx2": round(float(np.mean(push_dx2)), 2) if push_dx2 else float("nan"),
        "pull_dx1_lem15_mean_dx2": round(float(np.mean(pull_dx2)), 2) if pull_dx2 else float("nan"),
        "border_fixed_rank_std": {str(k): round(float(np.mean(v)), 2) for k, v in fixed_rank_stds.items() if v},
        "border_fixed_rank_same_r": {f"{k}_to_{k+1}": _r(fixed_rank_same[k][0], fixed_rank_same[k][1]) for k in (1, 2, 3)},
        "border_fixed_rank_null_r": {f"{k}_to_{k+1}": _r(fixed_rank_null[k][0], fixed_rank_null[k][1]) for k in (1, 2, 3)},
    }
    return coll_out, borders


def build_border_features(borders: List[Dict], pwms_160: List):
    """Compute relative-IC-calibrated TF scores + physical/epigenetic barrier features per border."""
    N = len(borders)
    raw = np.frombuffer("".join(r["dna"] for r in borders).encode("ascii"), dtype=np.uint8).reshape(N, 320)
    oh = np.zeros((N, 4, 320), dtype=np.float32)
    for bi, code in enumerate((65, 67, 71, 84)):
        oh[:, bi, :] = (raw == code)

    # Scan key barrier TFs + ALL 160 TFs using RELATIVE score `score / max_ic` (fair across 7bp..20bp motifs!)
    sub = oh[:, :, 50:155]  # [-90, +15] around +1 nuc edge
    tf_names = [x[0] for x in pwms_160]
    rel_scores = np.zeros((N, len(pwms_160)), dtype=np.float32)
    for ti, (tf, tier, fam, pwm, max_ic) in enumerate(pwms_160):
        W = pwm.shape[1]
        pwm_rc = pwm[::-1, ::-1].copy()
        nw = sub.shape[2] - W + 1
        sf = np.zeros((N, nw), dtype=np.float32)
        sr = np.zeros((N, nw), dtype=np.float32)
        for k in range(W):
            sf += np.tensordot(sub[:, :, k : k + nw], pwm[:, k], axes=([1], [0]))
            sr += np.tensordot(sub[:, :, k : k + nw], pwm_rc[:, k], axes=([1], [0]))
        rel_scores[:, ti] = np.maximum(sf, sr).max(axis=1) / max(max_ic, 1.0)

    # Physical & missing-motif features
    gc_msp = (oh[:, 1, 60:140] + oh[:, 2, 60:140]).mean(axis=1)
    gc_nuc = (oh[:, 1, 150:280] + oh[:, 2, 150:280]).mean(axis=1)
    gc_drop = gc_msp - gc_nuc  # positive when MSP is higher GC than +1 nuc!
    cpg_msp = ((oh[:, 1, 60:139] > 0.5) & (oh[:, 2, 61:140] > 0.5)).mean(axis=1)
    mc_msp = np.array([float(r["mc"][60:140][r["mc"][60:140] >= 0].mean()) if (r["mc"][60:140] >= 0).sum() >= 1 else 0.4 for r in borders], dtype=np.float32)
    unmeth_cpg = cpg_msp * (1.0 - mc_msp)  # unmethylated CpG density!
    poly_at = np.array([float("AAAAA" in r["dna"][60:150] or "TTTTT" in r["dna"][60:150]) for r in borders], dtype=np.float32)
    g4 = np.array([float(bool(G4_FWD_RE.search(r["dna"][40:160]) or G4_REV_RE.search(r["dna"][40:160]))) for r in borders], dtype=np.float32)
    sp1 = np.array([float(r["dna"][60:150].count("GGGCGG") + r["dna"][60:150].count("CCGCCC")) for r in borders], dtype=np.float32)
    ets = np.array([float(r["dna"][60:150].count("CCGGAA") + r["dna"][60:150].count("TTCCGG")) for r in borders], dtype=np.float32)

    key_tfs = ["CTCF", "ZNF143", "YY1", "NRF1", "KLF4", "HIC2", "ETV1", "ELK1", "FLI1", "EBF1", "SPI1"]
    key_idx = {t: tf_names.index(t) for t in key_tfs if t in tf_names}

    return {
        "rel_160": rel_scores,
        "key_idx": key_idx,
        "phys": np.stack([gc_msp, gc_drop, cpg_msp, mc_msp, unmeth_cpg, poly_at, g4, sp1, ets], axis=1),
        "phys_names": ["gc_msp", "gc_drop", "cpg_msp", "mc_msp", "unmeth_cpg", "poly_at", "g4", "sp1_gcbox", "gabpa_ets"],
        "d1_std": np.array([r["d1_std"] for r in borders], dtype=np.float32),
    }


def main():
    import sys
    sys.path.insert(0, "/tmp")
    t0 = time.perf_counter()
    bam = pysam.AlignmentFile(str(BAM_PATH), "rb")
    pwms_160 = load_160tf_pwms(ATLAS_DIR)

    c_tr, b_tr = run_unconfounded_audit(bam, "chr20", 1_000_000, 41_000_000, pwms_160)
    c_te, b_te = run_unconfounded_audit(bam, "chr20", 49_000_000, 63_000_000, pwms_160)

    print("=== UNCONFOUNDED COLLECTIVE NUCLEOSOME MOVEMENT (FIXED CONSENSUS PEAKS, ZERO prev_d BIAS) ===", flush=True)
    for label, c in [("DISCOVERY 1-41Mb", c_tr), ("HELD-OUT 49-63Mb", c_te)]:
        print(f"\n[{label}]", flush=True)
        for k, v in c["interior_by_spacing"].items():
            print(f"  {k:20s} | n={v['n']:6d} | same_mol r={v['same_mol_r']:+.4f} | null r={v['null_r']:+.4f} | same_dir={v['same_dir']:.3f}", flush=True)
        print(f"  Lag-2: same={c['lag2_same_r']:+.4f} (null={c['lag2_null_r']:+.4f}) | Lag-3: same={c['lag3_same_r']:+.4f} (null={c['lag3_null_r']:+.4f})", flush=True)
        print(f"  Push test (<205bp): dx_k>=+15bp -> mean dx_{{k+1}}={c['push_dx1_ge15_mean_dx2']:+.2f}bp | dx_k<=-15bp -> mean dx_{{k+1}}={c['pull_dx1_lem15_mean_dx2']:+.2f}bp", flush=True)
        print(f"  MSP-Border FIXED-peak std (+1..+4): {c['border_fixed_rank_std']}", flush=True)
        print(f"  MSP-Border FIXED-peak same-mol r:   {c['border_fixed_rank_same_r']} | null: {c['border_fixed_rank_null_r']}", flush=True)

    # Border sharpness (Sharp Q25 vs Fuzzy Q75) prediction trained on 1-41Mb -> evaluated on held-out 49-63Mb!
    f_tr = build_border_features(b_tr, pwms_160)
    f_te = build_border_features(b_te, pwms_160)

    def _sharp_fuzzy_mask(stds):
        q25, q75 = np.percentile(stds, 25), np.percentile(stds, 75)
        m = (stds <= q25) | (stds >= q75)
        y = (stds[m] <= q25).astype(np.int32)
        return m, y

    m_tr, y_tr = _sharp_fuzzy_mask(f_tr["d1_std"])
    m_te, y_te = _sharp_fuzzy_mask(f_te["d1_std"])

    print("\n=== HELD-OUT (chr20:49-63Mb) BORDER SHARPNESS FEATURE DIAGNOSTIC (SHARP Q25 vs FUZZY Q75) ===", flush=True)
    # Relative-IC key TF AUROCs (single-feature zero-shot!)
    print("Single-feature zero-shot AUROC (Sharp vs Fuzzy on held-out chr20:49-63Mb):", flush=True)
    for t, idx in f_te["key_idx"].items():
        sc = f_te["rel_160"][m_te, idx]
        au = auroc(y_te, sc)
        # Also report hit rate at rel_score >= 0.72
        sh_h = float((sc[y_te == 1] >= 0.72).mean())
        fz_h = float((sc[y_te == 0] >= 0.72).mean())
        print(f"  TF {t:8s} | AUROC={au:.4f} | rel>=0.72: sharp={sh_h:.3f} vs fuzzy={fz_h:.3f} (ratio={(sh_h+1e-4)/(fz_h+1e-4):.2f}x)", flush=True)
    for pi, pname in enumerate(f_te["phys_names"]):
        sc = f_te["phys"][m_te, pi]
        # flip mc_msp sign so higher = more unmethylated
        au = auroc(y_te, -sc if pname == "mc_msp" else sc)
        print(f"  Phys {pname:12s} | AUROC={au:.4f} | sharp_mean={sc[y_te==1].mean():.4f} vs fuzzy_mean={sc[y_te==0].mean():.4f}", flush=True)

    # Ridge regression predicting continuous -d1_std (sharpness) trained on 1-41Mb -> tested on 49-63Mb!
    def _fit_ridge_eval(Xtr, ytr, Xte, yte, lam=100.0):
        mu = Xtr.mean(axis=0); sd = Xtr.std(axis=0) + 1e-6
        Xt = (Xtr - mu) / sd; Xv = (Xte - mu) / sd
        Xt_b = np.hstack([Xt, np.ones((len(Xt), 1))]); Xv_b = np.hstack([Xv, np.ones((len(Xv), 1))])
        I = np.eye(Xt_b.shape[1]); I[-1, -1] = 0.0
        w = np.linalg.solve(Xt_b.T @ Xt_b + lam * I, Xt_b.T @ ytr)
        p = Xv_b @ w
        return float(np.corrcoef(yte, p)[0, 1]), auroc(y_te, p[m_te])

    y_cont_tr = -f_tr["d1_std"]
    y_cont_te = -f_te["d1_std"]
    # Feature ablation on held-out chr20:49-63Mb!
    r_160, au_160 = _fit_ridge_eval(f_tr["rel_160"], y_cont_tr, f_te["rel_160"], y_cont_te, lam=300.0)
    r_phys, au_phys = _fit_ridge_eval(f_tr["phys"], y_cont_tr, f_te["phys"], y_cont_te, lam=50.0)
    r_both, au_both = _fit_ridge_eval(
        np.hstack([f_tr["rel_160"], f_tr["phys"]]), y_cont_tr,
        np.hstack([f_te["rel_160"], f_te["phys"]]), y_cont_te, lam=300.0
    )
    print(f"\nHeld-Out Border Sharpness Regression (train 1-41Mb -> test 49-63Mb, N_te={len(y_cont_te)}):", flush=True)
    print(f"  160-TF TFin3D PWMs only:          r={r_160:+.4f} | Sharp-vs-Fuzzy AUROC={au_160:.4f}", flush=True)
    print(f"  9 Physical/Epigenetic barriers:   r={r_phys:+.4f} | Sharp-vs-Fuzzy AUROC={au_phys:.4f}", flush=True)
    print(f"  Combined (160-TF + 9 Physical):   r={r_both:+.4f} | Sharp-vs-Fuzzy AUROC={au_both:.4f}", flush=True)

    out_p = Path("/tmp/stage3a_v2_unconfounded_audit.json")
    out_p.write_text(json.dumps({
        "discovery_collective": c_tr, "confirm_collective": c_te,
        "heldout_sharpness": {
            "160tf_only": {"r": round(r_160, 4), "auroc": round(au_160, 4)},
            "phys_9_only": {"r": round(r_phys, 4), "auroc": round(au_phys, 4)},
            "combined": {"r": round(r_both, 4), "auroc": round(au_both, 4)},
        }
    }, indent=2))
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
