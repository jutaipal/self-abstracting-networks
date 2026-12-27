#!/usr/bin/env python3
"""
Pure-CPU Multi-Fiber Chromatin Bundle Extractor for Stage 3b
(Unified Equilibrium + Collective-Move Barrier-Aware EvoFlow CTMC).

Extracts strictly non-overlapping chr20 splits directly from GM12878_PM00001.chr20.20x.bam
using ground-truth `fibertools` single-molecule `ns/nl` dyads (fixing the prototype's
unsupervised encoder polarity bug!) + 5-base consensus [A,C,G,T,mC,GomC] + bulk m6A rate.
Saves compact `/tmp/tfin3d_fiberseq/chr20_collective_evoflow_bundles.npz`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pysam

BAM_PATH = Path("/tmp/tfin3d_fiberseq/GM12878_PM00001.chr20.20x.bam")
OUT_NPZ = Path("/tmp/tfin3d_fiberseq/chr20_collective_evoflow_bundles.npz")

WIN_LEN = 512
BIN_BP = 8
N_BINS = 64
MIN_SEP_BINS = 15  # 120 bp hard steric exclusion
EDGE_MARGIN = 2
MAX_FIBERS = 20


def extract_split(
    bam: pysam.AlignmentFile,
    chrom: str,
    reg_s: int,
    reg_e: int,
    max_loci: int,
    seed: int = 17,
) -> Tuple[Dict[str, np.ndarray], Dict]:
    rng = np.random.default_rng(seed)
    cands = []
    chunk_size = 2_000_000

    for c0 in range(reg_s, reg_e, chunk_size):
        c1 = min(c0 + chunk_size, reg_e)
        clen = c1 - c0
        base_cnt = np.zeros((4, clen), dtype=np.uint16)
        cov = np.zeros(clen, dtype=np.uint16)
        ma_sum = np.zeros(clen, dtype=np.uint16)
        mc_sum = np.zeros(clen, dtype=np.float32)
        mc_obs = np.zeros(clen, dtype=np.uint16)
        gomc_sum = np.zeros(clen, dtype=np.float32)
        gomc_obs = np.zeros(clen, dtype=np.uint16)
        msp_cov = np.zeros(clen, dtype=np.uint16)
        reads = []  # (r_start, r_end, dyads_rel)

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
            if len(vq) < 512:
                continue
            vr = q_to_r[vq]
            cov[vr] += 1
            sb = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)[vq]
            base_cnt[0, vr[sb == 65]] += 1
            base_cnt[1, vr[sb == 67]] += 1
            base_cnt[2, vr[sb == 71]] += 1
            base_cnt[3, vr[sb == 84]] += 1

            for (_, _, code), vals in r.modified_bases.items():
                if code == "a":
                    for qp, ml in vals:
                        if ml >= 200:
                            rp = int(q_to_r[qp])
                            if rp >= 0:
                                ma_sum[rp] += 1
                elif code == "m":
                    for qp, ml in vals:
                        rp = int(q_to_r[qp])
                        if rp >= 0:
                            prob = float(ml) / 255.0
                            b = seq[qp]
                            if b == "C":
                                mc_sum[rp] += prob; mc_obs[rp] += 1
                            elif b == "G":
                                gomc_sum[rp] += prob; gomc_obs[rp] += 1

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
            r_dyads.sort()
            reads.append((int(vr[0]), int(vr[-1]), np.array(r_dyads, dtype=np.int32)))

            if r.has_tag("as") and r.has_tag("al"):
                for s_mol, ln_mol in zip(r.get_tag("as"), r.get_tag("al")):
                    if ln_mol >= 80:
                        qs, qe = (qlen - int(s_mol) - int(ln_mol), qlen - int(s_mol)) if is_rev else (int(s_mol), int(s_mol) + int(ln_mol))
                        qs, qe = max(0, qs), min(qlen, qe)
                        if qe > qs:
                            rs_arr = q_to_r[qs:qe]
                            rs_arr = rs_arr[rs_arr >= 0]
                            if len(rs_arr) >= 60:
                                msp_cov[rs_arr] += 1

        if len(reads) < 12:
            continue
        dom = np.argmax(base_cnt, axis=0)
        cov_f = np.maximum(cov.astype(np.float32), 1.0)
        msp_frac = msp_cov.astype(np.float32) / cov_f
        m6a_rate = ma_sum.astype(np.float32) / cov_f
        mc_rate = np.where(mc_obs > 0, mc_sum / np.maximum(mc_obs.astype(np.float32), 1.0), 0.0)
        gomc_rate = np.where(gomc_obs > 0, gomc_sum / np.maximum(gomc_obs.astype(np.float32), 1.0), 0.0)

        # Sample non-overlapping 512-bp windows (stride 1024 bp so adjacent loci never overlap!)
        for w0 in range(256, clen - WIN_LEN - 256, 1024):
            w1 = w0 + WIN_LEN
            if int(cov[w0:w1].min()) < 10:
                continue
            bc = base_cnt[:, w0:w1]
            if float((bc[dom[w0:w1], np.arange(WIN_LEN)] / np.maximum(bc.sum(axis=0), 1)).mean()) < 0.95:
                continue
            # Collect single fibers completely spanning [w0, w1]
            span = [rd[2] for rd in reads if rd[0] <= w0 and rd[1] >= w1]
            if len(span) < 10:
                continue
            if len(span) > MAX_FIBERS:
                idx_f = rng.choice(len(span), size=MAX_FIBERS, replace=False)
                span = [span[int(i)] for i in idx_f]

            # Convert each fiber's fibertools dyads into sterically valid 8-bp bins [0..63]
            fib_states = np.zeros((MAX_FIBERS, N_BINS), dtype=np.uint8)
            n_fib = len(span)
            for fi, arr in enumerate(span):
                sub_d = arr[(arr >= w0) & (arr < w1)] - w0
                chosen = []
                for pos in sub_d:
                    u = int(pos // BIN_BP)
                    if u < EDGE_MARGIN or u >= N_BINS - EDGE_MARGIN:
                        continue
                    if all(abs(u - v) >= MIN_SEP_BINS for v in chosen):
                        chosen.append(u)
                for u in chosen:
                    fib_states[fi, u] = 1

            # Build exact [6, 512] tensor = [A, C, G, T, mC, GomC]
            x6 = np.zeros((6, WIN_LEN), dtype=np.float32)
            d_w = dom[w0:w1]
            x6[d_w, np.arange(WIN_LEN)] = 1.0
            x6[4] = mc_rate[w0:w1] * x6[1]
            x6[5] = gomc_rate[w0:w1] * x6[2]
            at_m = (d_w == 0) | (d_w == 3)
            m6a_w = (m6a_rate[w0:w1] * at_m.astype(np.float32)).astype(np.float32)
            msp_pk = float(msp_frac[w0:w1].max())
            cands.append({
                "coord": int(c0 + w0),
                "x6": x6,
                "m6a": m6a_w,
                "fib_states": fib_states,
                "n_fib": n_fib,
                "msp_pk": msp_pk,
            })

    # Balanced selection: 60% regulatory/border (top msp_pk >= 0.15) + 40% background chromatin
    n_avail = len(cands)
    if n_avail > max_loci:
        order = np.argsort([-c["msp_pk"] for c in cands])
        n_reg = min(int(0.6 * max_loci), int(sum(c["msp_pk"] >= 0.15 for c in cands)))
        reg_idx = order[:n_reg]
        bg_idx = rng.choice(order[n_reg:], size=max_loci - n_reg, replace=False)
        sel = np.sort(np.concatenate([reg_idx, bg_idx]))
        selected = [cands[int(i)] for i in sel]
    else:
        selected = cands

    pack = {
        "coords": np.array([c["coord"] for c in selected], dtype=np.int64),
        "x6": np.stack([c["x6"] for c in selected], axis=0),
        "m6a": np.stack([c["m6a"] for c in selected], axis=0),
        "fib_states": np.stack([c["fib_states"] for c in selected], axis=0),
        "n_fib": np.array([c["n_fib"] for c in selected], dtype=np.int16),
        "msp_pk": np.array([c["msp_pk"] for c in selected], dtype=np.float32),
    }
    # QC check: verify bulk dyad coverage anti-correlates strongly with m6A!
    dyad_per_fib = pack["fib_states"].sum(axis=2)  # [N, MAX_FIBERS]
    mean_dyads = float(sum(dyad_per_fib[i, : pack["n_fib"][i]].mean() for i in range(len(selected))) / max(len(selected), 1))
    loc_dyad_mean = np.array([dyad_per_fib[i, : pack["n_fib"][i]].mean() for i in range(len(selected))])
    loc_m6a_mean = pack["m6a"].sum(axis=1) / np.maximum((pack["x6"][:, 0] + pack["x6"][:, 3]).sum(axis=1), 1.0)
    r_dyad_m6a = float(np.corrcoef(loc_dyad_mean, loc_m6a_mean)[0, 1])
    stats = {
        "n_avail": n_avail,
        "n_selected": len(selected),
        "n_reg_msp_ge_015": int(np.sum(pack["msp_pk"] >= 0.15)),
        "mean_fibers_per_locus": round(float(pack["n_fib"].mean()), 2),
        "mean_dyads_per_512bp": round(mean_dyads, 3),
        "r_dyad_vs_m6a_polarity": round(r_dyad_m6a, 4),
    }
    return pack, stats


def main():
    t0 = time.perf_counter()
    bam = pysam.AlignmentFile(str(BAM_PATH), "rb")
    tr, st_tr = extract_split(bam, "chr20", 1_000_000, 41_000_000, max_loci=2500, seed=17)
    print("TRAIN QC:", json.dumps(st_tr), flush=True)
    va, st_va = extract_split(bam, "chr20", 42_000_000, 48_000_000, max_loci=500, seed=18)
    print("VAL   QC:", json.dumps(st_va), flush=True)
    te, st_te = extract_split(bam, "chr20", 49_000_000, 63_000_000, max_loci=1000, seed=19)
    print("TEST  QC:", json.dumps(st_te), flush=True)

    np.savez_compressed(
        OUT_NPZ,
        tr_coords=tr["coords"], tr_x6=tr["x6"], tr_m6a=tr["m6a"], tr_fib=tr["fib_states"], tr_nfib=tr["n_fib"], tr_msp=tr["msp_pk"],
        va_coords=va["coords"], va_x6=va["x6"], va_m6a=va["m6a"], va_fib=va["fib_states"], va_nfib=va["n_fib"], va_msp=va["msp_pk"],
        te_coords=te["coords"], te_x6=te["x6"], te_m6a=te["m6a"], te_fib=te["fib_states"], te_nfib=te["n_fib"], te_msp=te["msp_pk"],
        stats_json=np.array(json.dumps({"train": st_tr, "val": st_va, "test": st_te})),
    )
    print(f"Saved {OUT_NPZ} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
