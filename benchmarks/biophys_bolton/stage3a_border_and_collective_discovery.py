#!/usr/bin/env python3
"""
Stage 3a — Empirical Biological Discovery on Real GM12878 chr20 Single-Molecule Fiber-seq
(GM12878_PM00001.chr20.20x.bam, 100% pure CPU, zero GPU contention).

Answers two fundamental biophysical questions directly from single DNA fibers,
with strict discovery (`chr20:1-41 Mb`) vs. held-out confirmation (`chr20:49-63 Mb`):

  1. COLLECTIVE NUCLEOSOME MOVEMENT & BARRIER PUSHING:
     - On individual molecules covering the same locus, when nucleosome k shifts by +dx
       relative to the locus consensus dyad, does adjacent nucleosome k+1 shift in the
       SAME direction (r(dx_k, dx_{k+1}) > 0 = collective array movement / steric pushing)
       vs. independent fluctuation (r ~ 0)?
     - Stratified by inter-dyad distance (tight steric contact 135-165 bp, canonical NRL
       165-205 bp, loose linker 205-260 bp, across MSP >260 bp) and compared to exact
       cross-molecule shuffled null (expected r = 0.000).
     - Barrier statistical positioning (Kornberg-Stryer): does dyad positional std grow
       monotonically (+1 < +2 < +3 < +4) moving away from sharp open-chromatin MSP borders?

  2. WHAT STOPS NUCLEOSOMES AT OPEN CHROMATIN BORDERS? (MISSING-FEATURE AUDIT):
     - Orient every open-chromatin MSP border canonically:
         x < 0 ([-120, 0)): inside the open chromatin MSP (obstacle / barrier zone)
         x = 0: exact consensus edge of the +1 nucleosome (dyad - 73 bp)
         x > 0 ([0, +150]): inside the +1 nucleosome (+73 bp = +1 dyad)
     - Compare SHARP / hard-stopped borders (top quartile of +1 dyad sharpness) vs.
       FUZZY borders (bottom quartile) vs. RANDOM interior linkers across:
         (a) All 160 Tier 1-4 human TFin3D TFs (CTCF, ZNF143, KLF4, YY1, NRF1, SPI1, EBF1, etc.)
         (b) 5mC DNA methylation profile & sharp 5mC step across x=0
         (c) CpG dinucleotide density & GC-step gradient
         (d) Rigid poly(dA:dT) homopolymer tracts (run >= 5 bp)
         (e) Non-B-DNA G-quadruplex (G4) motifs (both strands)
         (f) 10.5-bp AA/TT/TA rotational phasing amplitude inside +1 nucleosome
         (g) Core promoter / Pol II / missing-atlas canonical motifs (SP1/GC-box, NFY/CCAAT,
             REST/NRSF, RUNX, ETS/GABPA, TATA, Inr, Alu/LINE)
     - UNBIASED DE NOVO 6-MER DISCOVERY on the UNEXPLAINED sharp borders (sharp borders with
       NO strong hit in the 160-TF atlas) to reveal exact missing features!
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pysam

BAM_PATH = Path("/tmp/tfin3d_fiberseq/GM12878_PM00001.chr20.20x.bam")
ATLAS_DIR = Path("/tmp/tfin3d_pfmc2_footprint/pfmc2/atlas_v03")
OUT_JSON = Path("/tmp/stage3a_border_and_collective_discovery.json")

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
RC_TRANS = str.maketrans("ACGTN", "TGCAN")
G4_FWD_RE = re.compile(r"G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}")
G4_REV_RE = re.compile(r"C{3,}[ACGT]{1,7}C{3,}[ACGT]{1,7}C{3,}[ACGT]{1,7}C{3,}")


def rc_str(s: str) -> str:
    return s.translate(RC_TRANS)[::-1]


def load_160tf_pwms(atlas_dir: Path) -> List[Tuple[str, int, str, np.ndarray, float]]:
    """Load all 160 unique human TFs (Tiers 1-4) from atlas_v03_index.tsv."""
    idx_path = atlas_dir / "atlas_v03_index.tsv"
    rows = sorted(csv.DictReader(idx_path.open(), delimiter="\t"), key=lambda r: (int(r["tier"]), r["tf"]))
    out = []
    seen = set()
    for r in rows:
        tf = r["tf"]
        if tf in seen:
            continue
        p = atlas_dir / r["pfmc2_relpath"]
        if not p.exists():
            continue
        lines = [ln.strip().split("\t") for ln in p.read_text().splitlines() if ln.strip()]
        if len(lines) < 4:
            continue
        pfm = np.array([[float(x) for x in lines[b]] for b in range(4)], dtype=np.float64)
        probs = (pfm + 0.25) / (pfm.sum(axis=0, keepdims=True) + 1.0)
        pwm = np.log2(probs / 0.25).astype(np.float32)  # [4, W]
        max_ic = float(np.maximum(pwm.max(axis=0), 0.0).sum())
        out.append((tf, int(r["tier"]), r["family"], pwm, max_ic))
        seen.add(tf)
    return out


def project_read_dyads_and_msps(r: pysam.AlignedSegment, reg_s: int, reg_e: int):
    """Map single-molecule fibertools dyads (ns/nl) and MSPs (as/al) to genomic coordinates."""
    seq = r.query_sequence
    if not seq or not r.has_tag("ns") or not r.has_tag("nl"):
        return None
    qlen = len(seq)
    is_rev = r.is_reverse

    # Build fast piecewise mapping qpos -> rpos only via CIGAR blocks
    blocks = []  # (q0, q1, r0)
    qi, ri = 0, r.reference_start
    for op, ln in (r.cigartuples or ()):
        if op in (0, 7, 8):
            blocks.append((qi, qi + ln, ri))
            qi += ln
            ri += ln
        elif op in (1, 4):
            qi += ln
        elif op in (2, 3):
            ri += ln

    def q_to_r_point(qp: int) -> int:
        # binary search in blocks
        lo, hi = 0, len(blocks) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            q0, q1, r0 = blocks[mid]
            if qp < q0:
                hi = mid - 1
            elif qp >= q1:
                lo = mid + 1
            else:
                return r0 + (qp - q0)
        return -1

    dyads = []
    for s_mol, ln_mol in zip(r.get_tag("ns"), r.get_tag("nl")):
        if ln_mol < 90 or ln_mol > 220:
            continue
        mid_mol = int(s_mol) + int(ln_mol) // 2
        mq = (qlen - 1 - mid_mol) if is_rev else mid_mol
        if 0 <= mq < qlen:
            rp = q_to_r_point(mq)
            if reg_s <= rp < reg_e:
                dyads.append(rp)
    dyads.sort()

    msps = []
    if r.has_tag("as") and r.has_tag("al"):
        for s_mol, ln_mol in zip(r.get_tag("as"), r.get_tag("al")):
            if ln_mol < 80:
                continue
            if is_rev:
                qs, qe = qlen - int(s_mol) - int(ln_mol), qlen - int(s_mol)
            else:
                qs, qe = int(s_mol), int(s_mol) + int(ln_mol)
            rs = q_to_r_point(max(0, qs))
            re_ = q_to_r_point(min(qlen - 1, qe - 1))
            if rs >= 0 and re_ > rs and re_ >= reg_s and rs < reg_e:
                msps.append((rs, re_))
    return dyads, msps


def extract_region_consensus_and_fibers(
    bam: pysam.AlignmentFile, chrom: str, reg_start: int, reg_end: int, chunk_size: int = 2_000_000
):
    """
    Stream a genomic region in 2-Mb chunks to collect:
      1. Collective movement stats across multi-fiber 2-kb windows (`r(dx_k, dx_{k+1})` vs shuffled null)
      2. Oriented open-chromatin MSP borders with exact flanking 320-bp DNA + 5mC + m6A + +1..+4 dyad std!
    """
    # Part 1 accumulators: neighbor shift pairs stratified by inter-dyad distance
    bins = [(130, 165, "tight_130_165"), (165, 205, "canon_165_205"), (205, 260, "loose_205_260"), (260, 500, "across_msp_260_500")]
    same_mol_pairs = {b[2]: ([], []) for b in bins}
    null_mol_pairs = {b[2]: ([], []) for b in bins}
    lag2_same = ([], [])
    lag3_same = ([], [])
    # Push asymmetry: when k moves toward k+1 (dx_k > +15) vs away (dx_k < -15)
    push_toward_dx2 = []
    pull_away_dx2 = []

    # Part 2 accumulators: oriented MSP border records
    borders = []
    bg_linkers = []
    array_rank_stds = {1: [], 2: [], 3: [], 4: []}
    array_rank_corrs = {1: ([], []), 2: ([], []), 3: ([], [])}  # (+1,+2), (+2,+3), (+3,+4)

    rng = np.random.default_rng(42)

    for c0 in range(reg_start, reg_end, chunk_size):
        c1 = min(c0 + chunk_size, reg_end)
        clen = c1 - c0
        base_cnt = np.zeros((4, clen), dtype=np.uint16)
        cov = np.zeros(clen, dtype=np.uint16)
        mc_sum = np.zeros(clen, dtype=np.float32)
        mc_obs = np.zeros(clen, dtype=np.uint16)
        ma_sum = np.zeros(clen, dtype=np.uint16)
        msp_cov = np.zeros(clen, dtype=np.uint16)
        dyad_hist = np.zeros(clen, dtype=np.uint16)

        # Store lightweight per-read dyad arrays for this 2-Mb chunk
        read_records = []  # (r_start, r_end, dyads_rel_c0)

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
                    qi += ln
                    ri += ln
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
                            mc_sum[rp] += float(ml) / 255.0
                            mc_obs[rp] += 1

            # Dyads
            r_dyads = []
            if r.has_tag("ns") and r.has_tag("nl"):
                for s_mol, ln_mol in zip(r.get_tag("ns"), r.get_tag("nl")):
                    if ln_mol < 90 or ln_mol > 220:
                        continue
                    mid_mol = int(s_mol) + int(ln_mol) // 2
                    mq = (qlen - 1 - mid_mol) if is_rev else mid_mol
                    if 0 <= mq < qlen:
                        rp = int(q_to_r[mq])
                        if rp >= 0:
                            r_dyads.append(rp)
                            dyad_hist[rp] += 1
            r_dyads.sort()
            if len(r_dyads) >= 4:
                read_records.append((int(vr[0]), int(vr[-1]), np.array(r_dyads, dtype=np.int32)))

            # MSPs (>= 100 bp accessible patches)
            if r.has_tag("as") and r.has_tag("al"):
                for s_mol, ln_mol in zip(r.get_tag("as"), r.get_tag("al")):
                    if ln_mol < 100:
                        continue
                    qs, qe = (qlen - int(s_mol) - int(ln_mol), qlen - int(s_mol)) if is_rev else (int(s_mol), int(s_mol) + int(ln_mol))
                    qs, qe = max(0, qs), min(qlen, qe)
                    if qe > qs:
                        rs = q_to_r[qs:qe]
                        rs = rs[rs >= 0]
                        if len(rs) >= 80:
                            msp_cov[rs] += 1

        if len(read_records) < 20:
            continue

        # Consensus DNA & tracks for this chunk
        dom = np.argmax(base_cnt, axis=0)
        bases_lut = np.array(list("ACGT"))
        seq_chunk = "".join(bases_lut[dom])
        cov_f = np.maximum(cov.astype(np.float32), 1.0)
        msp_frac = msp_cov.astype(np.float32) / cov_f
        m6a_rate = ma_sum.astype(np.float32) / cov_f
        mc_rate = np.where(mc_obs > 0, mc_sum / np.maximum(mc_obs.astype(np.float32), 1.0), -1.0)

        # Smooth dyad histogram (sigma ~ 15 bp box) to locate locus-level nucleosome dyad peaks
        kern = np.ones(31, dtype=np.float32) / 31.0
        dyad_sm = np.convolve(dyad_hist.astype(np.float32) / cov_f, kern, mode="same")

        # --- PART 1: Collective Movement across 2-kb multi-fiber windows (sampled every 4 kb) ---
        for w0 in range(1000, clen - 3000, 4000):
            w1 = w0 + 2000
            if cov[w0:w1].min() < 10:
                continue
            # Find reads completely spanning [w0, w1]
            sub_fibs = [rd[2][(rd[2] >= w0) & (rd[2] < w1)] for rd in read_records if rd[0] <= w0 and rd[1] >= w1]
            if len(sub_fibs) < 10:
                continue
            # Find local maxima of dyad_sm separated by >= 130 bp
            sub_sm = dyad_sm[w0:w1]
            peaks = []
            for p in range(60, 1940):
                if sub_sm[p] > 0.002 and sub_sm[p] == sub_sm[p - 40 : p + 41].max():
                    if not peaks or (p - peaks[-1]) >= 130:
                        peaks.append(w0 + p)
            if len(peaks) < 4:
                continue
            peaks_arr = np.array(peaks, dtype=np.int32)
            # Assign each molecule's dyads to nearest peak within +-55 bp
            M = len(sub_fibs)
            K = len(peaks_arr)
            dx_mat = np.full((M, K), np.nan, dtype=np.float32)
            for mi, fib in enumerate(sub_fibs):
                if len(fib) == 0:
                    continue
                for ki, pk in enumerate(peaks_arr):
                    diffs = fib - pk
                    best_i = int(np.argmin(np.abs(diffs)))
                    if abs(diffs[best_i]) <= 55:
                        dx_mat[mi, ki] = float(diffs[best_i])
            # Center each peak column by its empirical mean across molecules
            col_means = np.nanmean(dx_mat, axis=0)
            col_cnt = np.sum(~np.isnan(dx_mat), axis=0)
            dx_c = dx_mat - col_means[None, :]
            true_pos = peaks_arr + np.nan_to_num(col_means)

            for ki in range(K - 1):
                if col_cnt[ki] < 8 or col_cnt[ki + 1] < 8:
                    continue
                sep = float(true_pos[ki + 1] - true_pos[ki])
                valid = (~np.isnan(dx_c[:, ki])) & (~np.isnan(dx_c[:, ki + 1]))
                if valid.sum() < 8:
                    continue
                v1 = dx_c[valid, ki]
                v2 = dx_c[valid, ki + 1]
                for lo_d, hi_d, bname in bins:
                    if lo_d <= sep < hi_d:
                        same_mol_pairs[bname][0].extend(v1.tolist())
                        same_mol_pairs[bname][1].extend(v2.tolist())
                        # Cross-molecule shuffled null (strictly different fibers at same locus!)
                        perm = rng.permutation(len(v2))
                        null_mol_pairs[bname][0].extend(v1.tolist())
                        null_mol_pairs[bname][1].extend(v2[perm].tolist())
                        if lo_d <= sep < 205:
                            push_toward_dx2.extend(v2[v1 >= 15.0].tolist())
                            pull_away_dx2.extend(v2[v1 <= -15.0].tolist())
                        break
                # Lag-2 & Lag-3 collective correlations (within contiguous array, spacing < 440 / 660 bp)
                if ki + 2 < K and col_cnt[ki + 2] >= 8 and (true_pos[ki + 2] - true_pos[ki]) < 430:
                    v13 = (~np.isnan(dx_c[:, ki])) & (~np.isnan(dx_c[:, ki + 2]))
                    if v13.sum() >= 8:
                        lag2_same[0].extend(dx_c[v13, ki].tolist())
                        lag2_same[1].extend(dx_c[v13, ki + 2].tolist())
                if ki + 3 < K and col_cnt[ki + 3] >= 8 and (true_pos[ki + 3] - true_pos[ki]) < 640:
                    v14 = (~np.isnan(dx_c[:, ki])) & (~np.isnan(dx_c[:, ki + 3]))
                    if v14.sum() >= 8:
                        lag3_same[0].extend(dx_c[v14, ki].tolist())
                        lag3_same[1].extend(dx_c[v14, ki + 3].tolist())

        # --- PART 2: Open Chromatin (MSP) Border Detection & Phased Array Measurement ---
        # Find contiguous MSP islands where msp_frac >= 0.30 for >= 100 bp
        in_msp = (msp_frac >= 0.30) & (cov >= 10)
        # Run-length find MSP intervals
        diff_m = np.diff(in_msp.astype(np.int8), prepend=0, append=0)
        starts = np.flatnonzero(diff_m == 1)
        ends = np.flatnonzero(diff_m == -1)

        for ms, me in zip(starts, ends):
            if (me - ms) < 100 or ms < 1000 or me > clen - 1000:
                continue
            # Both right border (strand=+1, MSP is left, +1 nuc is right) and left border (strand=-1, mirrored!)
            for side in (+1, -1):
                edge_ref = me if side == +1 else ms
                # Gather molecules covering [edge_ref - 200, edge_ref + 900] (or mirrored)
                lo_r = edge_ref - 200 if side == +1 else edge_ref - 900
                hi_r = edge_ref + 900 if side == +1 else edge_ref + 200
                if cov[lo_r:hi_r].min() < 10:
                    continue
                fibs = [rd[2] for rd in read_records if rd[0] <= lo_r and rd[1] >= hi_r]
                if len(fibs) < 10:
                    continue
                # Find the FIRST nucleosome dyad downstream of edge_ref on each molecule (in oriented coords u = side*(pos - edge_ref))
                # Expected +1 dyad is near u in [+20, +160] (since edge_ref is MSP end, dyad is ~73 bp inside nucleosome!)
                first_dyads = []
                mol_arrays = []
                for fib in fibs:
                    u = (fib - edge_ref) * side
                    u_pos = np.sort(u[(u >= 10) & (u <= 850)])
                    if len(u_pos) >= 1 and u_pos[0] <= 170:
                        first_dyads.append(float(u_pos[0]))
                        mol_arrays.append(u_pos)
                if len(first_dyads) < 8:
                    continue
                d1_med = float(np.median(first_dyads))
                # Restrict to molecules within +-55 bp of consensus +1 dyad to measure clean positional sharpness
                d1_in = [x for x in first_dyads if abs(x - d1_med) <= 55]
                if len(d1_in) < 8:
                    continue
                d1_mean = float(np.mean(d1_in))
                d1_std = float(np.std(d1_in))
                # Exact +1 nucleosome edge in genomic coords: u_edge = d1_mean - 73.0
                # Oriented coordinate x = 0 is the exact +1 nucleosome entry edge!
                edge_genomic = int(round(edge_ref + side * (d1_mean - 73.0)))
                if edge_genomic < 200 or edge_genomic > clen - 250:
                    continue

                # Measure +1, +2, +3, +4 array sharpness & collective correlation away from this border!
                # Track consensus dyads at d1_mean + (k-1)*185 +- 55 bp
                rank_dx = {1: [], 2: [], 3: [], 4: []}
                mol_rank_mat = np.full((len(mol_arrays), 4), np.nan, dtype=np.float32)
                for mi, u_pos in enumerate(mol_arrays):
                    prev_d = None
                    for rk in range(1, 5):
                        target = d1_mean if rk == 1 else (prev_d + 185.0)
                        cand = u_pos[np.abs(u_pos - target) <= 55.0]
                        if len(cand) > 0:
                            best = float(cand[np.argmin(np.abs(cand - target))])
                            mol_rank_mat[mi, rk - 1] = best
                            prev_d = best
                        else:
                            break
                for rk in range(1, 5):
                    vals = mol_rank_mat[:, rk - 1]
                    vals = vals[~np.isnan(vals)]
                    if len(vals) >= 8:
                        array_rank_stds[rk].append(float(np.std(vals)))
                for rk in range(1, 4):
                    v1 = mol_rank_mat[:, rk - 1]
                    v2 = mol_rank_mat[:, rk]
                    ok = (~np.isnan(v1)) & (~np.isnan(v2))
                    if ok.sum() >= 8:
                        array_rank_corrs[rk][0].extend((v1[ok] - v1[ok].mean()).tolist())
                        array_rank_corrs[rk][1].extend((v2[ok] - v2[ok].mean()).tolist())

                # Extract oriented 320-bp DNA sequence & 5mC/m6A spanning [-140, +180) around x=0 (+1 nuc entry edge)!
                if side == +1:
                    s_dna = seq_chunk[edge_genomic - 140 : edge_genomic + 180]
                    s_mc = mc_rate[edge_genomic - 140 : edge_genomic + 180].copy()
                    s_m6a = m6a_rate[edge_genomic - 140 : edge_genomic + 180].copy()
                else:
                    s_dna = rc_str(seq_chunk[edge_genomic - 180 : edge_genomic + 140])
                    s_mc = mc_rate[edge_genomic - 180 : edge_genomic + 140][::-1].copy()
                    s_m6a = m6a_rate[edge_genomic - 180 : edge_genomic + 140][::-1].copy()

                if len(s_dna) != 320 or "N" in s_dna:
                    continue
                borders.append({
                    "coord": int(c0 + edge_genomic),
                    "side": int(side),
                    "msp_width": int(me - ms),
                    "n_fibs": len(d1_in),
                    "d1_std": round(d1_std, 3),
                    "dna": s_dna,
                    "mc": s_mc,
                    "m6a": s_m6a,
                })

        # Also sample random closed-chromatin background linkers (msp_frac < 0.05) for null contrast
        for pos in range(1000, clen - 1000, 12000):
            if cov[pos - 140 : pos + 180].min() >= 10 and msp_frac[pos - 140 : pos + 180].max() < 0.05:
                s_dna = seq_chunk[pos - 140 : pos + 180]
                if len(s_dna) == 320 and "N" not in s_dna:
                    bg_linkers.append({
                        "dna": s_dna,
                        "mc": mc_rate[pos - 140 : pos + 180].copy(),
                        "m6a": m6a_rate[pos - 140 : pos + 180].copy(),
                    })

    # Compute summary statistics for Part 1
    def _corr(a, b):
        if len(a) < 20:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    coll_stats = {
        "by_spacing": {},
        "lag2_r": round(_corr(lag2_same[0], lag2_same[1]), 4),
        "lag2_n": len(lag2_same[0]),
        "lag3_r": round(_corr(lag3_same[0], lag3_same[1]), 4),
        "lag3_n": len(lag3_same[0]),
        "push_dx1_ge_15_mean_dx2": round(float(np.mean(push_toward_dx2)), 2) if push_toward_dx2 else float("nan"),
        "pull_dx1_le_m15_mean_dx2": round(float(np.mean(pull_away_dx2)), 2) if pull_away_dx2 else float("nan"),
        "array_rank_mean_std_bp": {str(k): round(float(np.mean(v)), 2) for k, v in array_rank_stds.items() if v},
        "array_rank_n": {str(k): len(v) for k, v in array_rank_stds.items()},
        "array_rank_collective_r": {f"{k}_to_{k+1}": round(_corr(v[0], v[1]), 4) for k, v in array_rank_corrs.items()},
    }
    for _, _, bname in bins:
        xs, ys = same_mol_pairs[bname]
        xn, yn = null_mol_pairs[bname]
        coll_stats["by_spacing"][bname] = {
            "n_pairs": len(xs),
            "same_molecule_r": round(_corr(xs, ys), 4),
            "cross_molecule_null_r": round(_corr(xn, yn), 4),
            "frac_same_direction": round(float(np.mean((np.array(xs) * np.array(ys)) > 0)), 4) if xs else float("nan"),
        }
    return coll_stats, borders, bg_linkers


def analyze_border_barriers(borders: List[Dict], bg_linkers: List[Dict], pwms_160: List) -> Dict:
    """
    Systematically audit what stops nucleosomes at open chromatin borders (x = 0 is +1 nuc edge;
    obstacle zone is [-80, +10] relative to x=0, which is slice [60:150] in our 320-bp window!).
    """
    stds = np.array([b["d1_std"] for b in borders])
    q25, q75 = float(np.percentile(stds, 25)), float(np.percentile(stds, 75))
    sharp = [b for b in borders if b["d1_std"] <= q25]
    fuzzy = [b for b in borders if b["d1_std"] >= q75]

    # One-hot encode helper [N, 4, 320]
    def _oh(recs):
        N = len(recs)
        raw = np.frombuffer("".join(r["dna"] for r in recs).encode("ascii"), dtype=np.uint8).reshape(N, 320)
        oh = np.zeros((N, 4, 320), dtype=np.float32)
        oh[:, 0, :] = (raw == 65)
        oh[:, 1, :] = (raw == 67)
        oh[:, 2, :] = (raw == 71)
        oh[:, 3, :] = (raw == 84)
        return oh

    def _scan_160(oh: np.ndarray):
        """Scan all 160 human TFs on obstacle zone [50:155] ([-90, +15] around +1 nuc edge)."""
        sub = oh[:, :, 50:155]  # [N, 4, 105]
        N = sub.shape[0]
        # Returns max calibrated ddg (score - max_ic, <= 0) per TF in obstacle zone: [N, 160]
        max_ddg = np.full((N, len(pwms_160)), -30.0, dtype=np.float32)
        best_pos = np.zeros((N, len(pwms_160)), dtype=np.int16)
        for ti, (_, _, _, pwm, max_ic) in enumerate(pwms_160):
            W = pwm.shape[1]
            pwm_rc = pwm[::-1, ::-1].copy()
            # Fast vectorized sliding dot product via stride_tricks
            L_sub = sub.shape[2]
            nw = L_sub - W + 1
            # [N, 4, nw, W]
            s_f = np.zeros((N, nw), dtype=np.float32)
            s_r = np.zeros((N, nw), dtype=np.float32)
            for k in range(W):
                s_f += np.tensordot(sub[:, :, k : k + nw], pwm[:, k], axes=([1], [0]))
                s_r += np.tensordot(sub[:, :, k : k + nw], pwm_rc[:, k], axes=([1], [0]))
            sc = np.maximum(s_f, s_r) - max_ic
            bi = np.argmax(sc, axis=1)
            max_ddg[:, ti] = sc[np.arange(N), bi]
            best_pos[:, ti] = bi + W // 2 - 90  # relative to x=0 (+1 nuc edge)
        return max_ddg, best_pos

    oh_sh, oh_fz, oh_bg = _oh(sharp), _oh(fuzzy), _oh(bg_linkers)
    ddg_sh, pos_sh = _scan_160(oh_sh)
    ddg_fz, _ = _scan_160(oh_fz)
    ddg_bg, _ = _scan_160(oh_bg)

    # Strong TF hit threshold: within 3.5 bits of consensus (ddg >= -3.5)
    hit_thr = -3.5
    tf_enrichment = []
    for ti, (tf, tier, fam, _, max_ic) in enumerate(pwms_160):
        f_sh = float(np.mean(ddg_sh[:, ti] >= hit_thr))
        f_fz = float(np.mean(ddg_fz[:, ti] >= hit_thr))
        f_bg = float(np.mean(ddg_bg[:, ti] >= hit_thr))
        enr_bg = (f_sh + 1e-4) / (f_bg + 1e-4)
        enr_fz = (f_sh + 1e-4) / (f_fz + 1e-4)
        mean_pos = float(np.mean(pos_sh[ddg_sh[:, ti] >= hit_thr, ti])) if (ddg_sh[:, ti] >= hit_thr).sum() >= 5 else float("nan")
        tf_enrichment.append({
            "tf": tf, "tier": tier, "family": fam,
            "sharp_frac": round(f_sh, 4), "fuzzy_frac": round(f_fz, 4), "bg_frac": round(f_bg, 4),
            "enr_vs_bg": round(enr_bg, 2), "enr_vs_fuzzy": round(enr_fz, 2),
            "mean_pos_rel_edge": round(mean_pos, 1) if not math.isnan(mean_pos) else None,
        })
    tf_enrichment.sort(key=lambda r: -(r["sharp_frac"] * math.log(max(r["enr_vs_bg"], 1.0))))

    # Sequence & Epigenetic Physical Barrier Features (Sharp vs Fuzzy vs Background)
    def _phys_profile(recs, oh):
        # Window indices: x = idx - 140 -> [-140..+180)
        # MSP obstacle zone: [-80, 0) = [60:140]; +1 nuc body: [+10, +140) = [150:280]
        gc_msp = (oh[:, 1, 60:140] + oh[:, 2, 60:140]).mean(axis=1)
        gc_nuc = (oh[:, 1, 150:280] + oh[:, 2, 150:280]).mean(axis=1)
        # CpG density in obstacle zone & +1 nuc
        cpg_msp = ((oh[:, 1, 60:139] > 0.5) & (oh[:, 2, 61:140] > 0.5)).mean(axis=1)
        cpg_nuc = ((oh[:, 1, 150:279] > 0.5) & (oh[:, 2, 151:280] > 0.5)).mean(axis=1)
        # Poly(dA:dT) >= 5 bp in obstacle zone [-80, +10]
        poly_at = np.array([1.0 if ("AAAAA" in r["dna"][60:150] or "TTTTT" in r["dna"][60:150]) else 0.0 for r in recs])
        poly_at7 = np.array([1.0 if ("AAAAAAA" in r["dna"][60:150] or "TTTTTTT" in r["dna"][60:150]) else 0.0 for r in recs])
        # G-quadruplex (G4) in obstacle zone [-100, +20]
        g4 = np.array([1.0 if (G4_FWD_RE.search(r["dna"][40:160]) or G4_REV_RE.search(r["dna"][40:160])) else 0.0 for r in recs])
        # Missing-from-160-atlas canonical motifs in obstacle zone [-80, +10]:
        # SP1/GC-box (GGGCGG/CCGCCC), NFY/CCAAT (CCAAT/ATTGG), ETS core (GGAA/TTCC + CCGGAA),
        # YY1 (CCAT/ATGG), TATA (TATAAA), CTCF core (CCACTAG/CTAGTGG), REST core (TTCAGCACC)
        sp1 = np.array([1.0 if ("GGGCGG" in r["dna"][60:150] or "CCGCCC" in r["dna"][60:150]) else 0.0 for r in recs])
        nfy = np.array([1.0 if ("CCAAT" in r["dna"][60:150] or "ATTGG" in r["dna"][60:150]) else 0.0 for r in recs])
        gabpa = np.array([1.0 if ("CCGGAA" in r["dna"][60:150] or "TTCCGG" in r["dna"][60:150]) else 0.0 for r in recs])
        tata = np.array([1.0 if ("TATAAA" in r["dna"][60:150] or "TTTATA" in r["dna"][60:150]) else 0.0 for r in recs])
        # 5mC methylation inside MSP [-80, 0) vs inside +1 nuc [+10, +140)
        mc_msp_vals, mc_nuc_vals, mc_step_vals = [], [], []
        for r in recs:
            m1 = r["mc"][60:140]
            m2 = r["mc"][150:280]
            v1 = m1[m1 >= 0]
            v2 = m2[m2 >= 0]
            if len(v1) >= 2:
                mc_msp_vals.append(float(v1.mean()))
            if len(v2) >= 2:
                mc_nuc_vals.append(float(v2.mean()))
            if len(v1) >= 2 and len(v2) >= 2:
                mc_step_vals.append(float(v2.mean() - v1.mean()))
        # 10.5-bp AA/TT/TA rotational phasing FFT power inside +1 nucleosome [140:287] (147 bp)
        at_dinuc = (
            ((oh[:, 0, 140:286] > 0.5) & (oh[:, 0, 141:287] > 0.5))
            | ((oh[:, 3, 140:286] > 0.5) & (oh[:, 3, 141:287] > 0.5))
            | ((oh[:, 3, 140:286] > 0.5) & (oh[:, 0, 141:287] > 0.5))
        ).astype(np.float32)
        # FFT power near period 10.5 bp (bins 13, 14, 15 out of 146 -> 146/14 = 10.43 bp)
        fft_p = np.abs(np.fft.rfft(at_dinuc - at_dinuc.mean(axis=1, keepdims=True), axis=1)) ** 2
        rot_10p5 = (fft_p[:, 13:16].mean(axis=1) / np.maximum(fft_p[:, 3:].mean(axis=1), 1e-6))

        return {
            "gc_msp": round(float(gc_msp.mean()), 4),
            "gc_nuc": round(float(gc_nuc.mean()), 4),
            "gc_step_nuc_minus_msp": round(float((gc_nuc - gc_msp).mean()), 4),
            "cpg_msp": round(float(cpg_msp.mean()), 4),
            "cpg_nuc": round(float(cpg_nuc.mean()), 4),
            "polyAT_ge5_frac": round(float(poly_at.mean()), 4),
            "polyAT_ge7_frac": round(float(poly_at7.mean()), 4),
            "g4_quadruplex_frac": round(float(g4.mean()), 4),
            "sp1_gcbox_frac": round(float(sp1.mean()), 4),
            "nfy_ccaat_frac": round(float(nfy.mean()), 4),
            "gabpa_ets_frac": round(float(gabpa.mean()), 4),
            "tata_box_frac": round(float(tata.mean()), 4),
            "mc_msp_mean": round(float(np.mean(mc_msp_vals)), 4) if mc_msp_vals else None,
            "mc_nuc_mean": round(float(np.mean(mc_nuc_vals)), 4) if mc_nuc_vals else None,
            "mc_step_nuc_minus_msp": round(float(np.mean(mc_step_vals)), 4) if mc_step_vals else None,
            "rotational_10p5bp_ratio": round(float(rot_10p5.mean()), 4),
        }

    # Unexplained Sharp Borders: NO hit >= -3.5 bits across all 160 TFin3D TFs!
    has_160tf_sh = (ddg_sh.max(axis=1) >= hit_thr)
    has_121tf_sh = (ddg_sh[:, [i for i, x in enumerate(pwms_160) if x[1] <= 3]].max(axis=1) >= hit_thr)
    has_t4_only_sh = has_160tf_sh & (~has_121tf_sh)

    unexp_sh = [sharp[i] for i in range(len(sharp)) if not has_160tf_sh[i]]
    # De novo canonical 6-mer enrichment in obstacle zone [-70, +10] of UNEXPLAINED sharp borders vs background!
    def _kmer_counts(recs, sl_s=70, sl_e=150):
        cnt = Counter()
        for r in recs:
            sub = r["dna"][sl_s:sl_e]
            seen_seq = set()
            for j in range(len(sub) - 5):
                km = sub[j : j + 6]
                rkm = rc_str(km)
                ck = km if km < rkm else rkm
                seen_seq.add(ck)
            for ck in seen_seq:
                cnt[ck] += 1
        return cnt

    c_unexp = _kmer_counts(unexp_sh)
    c_bg = _kmer_counts(bg_linkers)
    n_u, n_b = max(len(unexp_sh), 1), max(len(bg_linkers), 1)
    top_unexp_kmers = []
    for km, cu in c_unexp.items():
        fu = cu / n_u
        fb = (c_bg[km] + 0.5) / (n_b + 1.0)
        if cu >= 8:
            top_unexp_kmers.append({
                "kmer": km, "unexp_sharp_frac": round(fu, 4), "bg_frac": round(fb, 4),
                "enrichment": round(fu / fb, 2),
            })
    top_unexp_kmers.sort(key=lambda x: -x["enrichment"])

    return {
        "n_borders_total": len(borders),
        "n_sharp": len(sharp),
        "n_fuzzy": len(fuzzy),
        "n_bg_linkers": len(bg_linkers),
        "d1_std_q25_q75_bp": [round(q25, 2), round(q75, 2)],
        "sharp_explained_by_tier1_3_frac": round(float(has_121tf_sh.mean()), 4),
        "sharp_explained_by_all_160tf_frac": round(float(has_160tf_sh.mean()), 4),
        "sharp_uniquely_added_by_tier4_c2h2_frac": round(float(has_t4_only_sh.mean()), 4),
        "n_unexplained_sharp": len(unexp_sh),
        "physical_profiles": {
            "sharp_borders": _phys_profile(sharp, oh_sh),
            "fuzzy_borders": _phys_profile(fuzzy, oh_fz),
            "bg_closed_linkers": _phys_profile(bg_linkers, oh_bg),
            "unexplained_sharp_borders": _phys_profile(unexp_sh, _oh(unexp_sh)) if len(unexp_sh) >= 10 else {},
        },
        "top20_barrier_tfs": tf_enrichment[:20],
        "top20_de_novo_kmers_on_unexplained_sharp": top_unexp_kmers[:20],
    }


def main() -> None:
    t0 = time.perf_counter()
    bam = pysam.AlignmentFile(str(BAM_PATH), "rb")
    pwms_160 = load_160tf_pwms(ATLAS_DIR)
    print(f"Loaded {len(pwms_160)} unique human TFin3D Tier 1-4 TFs in {time.perf_counter()-t0:.1f}s", flush=True)

    # Run STRICTLY SEPARATED Discovery (chr20:1-41 Mb) and Held-Out Confirmation (chr20:49-63 Mb)!
    out = {}
    for split_name, rs, re_ in [("discovery_chr20_1_41Mb", 1_000_000, 41_000_000), ("confirm_chr20_49_63Mb", 49_000_000, 63_000_000)]:
        ts = time.perf_counter()
        coll, borders, bg = extract_region_consensus_and_fibers(bam, "chr20", rs, re_)
        barriers = analyze_border_barriers(borders, bg, pwms_160)
        out[split_name] = {"collective_movement": coll, "border_barriers": barriers, "elapsed_s": round(time.perf_counter() - ts, 1)}

        print("\n" + "=" * 104, flush=True)
        print(f"SPLIT: {split_name} ({time.perf_counter()-ts:.1f}s)", flush=True)
        print("=" * 104, flush=True)
        print("1. COLLECTIVE NUCLEOSOME MOVEMENT (same-molecule dyad shift r vs. cross-molecule shuffled null):", flush=True)
        for k, v in coll["by_spacing"].items():
            print(f"   {k:20s} | n={v['n_pairs']:6d} | same_mol r={v['same_molecule_r']:+.4f} | null r={v['cross_molecule_null_r']:+.4f} | same_dir={v['frac_same_direction']:.3f}", flush=True)
        print(f"   Lag-2 r={coll['lag2_r']:+.4f} (n={coll['lag2_n']}) | Lag-3 r={coll['lag3_r']:+.4f} (n={coll['lag3_n']})", flush=True)
        print(f"   Push test (canon spacing): when dx_k >= +15 bp -> mean dx_{{k+1}} = {coll['push_dx1_ge_15_mean_dx2']:+.2f} bp | when dx_k <= -15 bp -> mean dx_{{k+1}} = {coll['pull_dx1_le_m15_mean_dx2']:+.2f} bp", flush=True)
        print(f"   Barrier Statistical Positioning (mean dyad std by rank): {coll['array_rank_mean_std_bp']}", flush=True)
        print(f"   Array Collective Shift r by rank: {coll['array_rank_collective_r']}", flush=True)

        print(f"\n2. WHAT STOPS NUCLEOSOMES AT OPEN CHROMATIN BORDERS? (N={barriers['n_borders_total']}, sharp<=Q25={barriers['d1_std_q25_q75_bp'][0]}bp vs fuzzy>=Q75={barriers['d1_std_q25_q75_bp'][1]}bp)", flush=True)
        print(f"   Sharp explained by Tier 1-3 (137 TFs): {barriers['sharp_explained_by_tier1_3_frac']:.1%} | All 160 TFs (+Tier 4 C2H2): {barriers['sharp_explained_by_all_160tf_frac']:.1%} (+{barriers['sharp_uniquely_added_by_tier4_c2h2_frac']:.1%} unique Tier-4!)", flush=True)
        print("   Physical & Epigenetic Profiles (Sharp vs. Fuzzy vs. Closed Background vs. Unexplained Sharp):", flush=True)
        pp = barriers["physical_profiles"]
        for feat in ["gc_msp", "gc_nuc", "gc_step_nuc_minus_msp", "cpg_msp", "mc_msp_mean", "mc_nuc_mean", "mc_step_nuc_minus_msp",
                     "polyAT_ge5_frac", "g4_quadruplex_frac", "sp1_gcbox_frac", "nfy_ccaat_frac", "gabpa_ets_frac", "rotational_10p5bp_ratio"]:
            print(f"     {feat:24s}: sharp={str(pp['sharp_borders'].get(feat)):>7s} | fuzzy={str(pp['fuzzy_borders'].get(feat)):>7s} | bg={str(pp['bg_closed_linkers'].get(feat)):>7s} | unexp_sharp={str(pp['unexplained_sharp_borders'].get(feat)):>7s}", flush=True)
        print("   Top 12 Enriched Barrier TFs (160-TF Tier 1-4 Atlas):", flush=True)
        for r in barriers["top20_barrier_tfs"][:12]:
            print(f"     {r['tf']:10s} (T{r['tier']} {r['family'][:16]:16s}) | sharp={r['sharp_frac']:.3f} fuzzy={r['fuzzy_frac']:.3f} bg={r['bg_frac']:.3f} | enr_bg={r['enr_vs_bg']:5.2f}x enr_fz={r['enr_vs_fuzzy']:4.2f}x | pos={r['mean_pos_rel_edge']}bp", flush=True)
        print("   Top 12 De Novo 6-mers on UNEXPLAINED Sharp Borders (missing features!):", flush=True)
        for r in barriers["top20_de_novo_kmers_on_unexplained_sharp"][:12]:
            print(f"     {r['kmer']} | unexp_sharp={r['unexp_sharp_frac']:.3f} vs bg={r['bg_frac']:.3f} | enr={r['enrichment']:5.2f}x", flush=True)

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved complete Stage 3a discovery report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
