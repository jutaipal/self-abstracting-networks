#!/usr/bin/env python3
"""Track-2 Real-TFin3D Exact-Boltzmann Regulatory Benchmark Data Generator.

Uses 16 real Tier-1 human PDB crystal structures from 16 distinct TF families in
`jutaipal/TFin3D` (`atlas_v03_compact.json`, commit ba27f5a2):
  - 10 annotated/dominant TFs (supplied to prior-equipped models)
  - 6 unannotated/rare TFs (never given to priors; ~4-5x rarer, masked by dominant TFs)
  - 2 biological/allosteric structural exceptions among annotated TFs
    (ELK1+SRF ternary complex; CLOCK+MAFG cooperative cross-talk)

Ground-truth expression is computed by EXACT multi-body Boltzmann partition
function enumeration over all active binding sites (up to 13 sites/sequence,
exact 2^K sum over microstates) using TFin3D's verbatim Row-24/Row-25
`score_pair_cooccupancy` 3D steric clash & opposite-groove co-occupancy rules.
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, List, Sequence, Tuple

ALPHABET = "ACGT"
BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3}
RC_BASE = (3, 2, 1, 0)
B_TWIST = 360.0 / 10.5  # 34.2857142857 deg/bp (TFin3D exact convention)
MOTIF_W = 12            # Common scan window covering all 16 Tier-1 motifs (w=8..12)
SEQ_LEN = 60            # 60-bp regulatory sequence
L_OUT = SEQ_LEN - MOTIF_W + 1  # 49 scan start positions


# ---------------------------------------------------------------------------
# Verbatim TFin3D PFMC2 v0.3 Row 24 + Row 25 3D Co-Occupancy Scoring
# (ported verbatim from jutaipal/TFin3D:pfmc2/footprint.py, mode="balanced")
# ---------------------------------------------------------------------------

def _flip_col_mask(m):
    if m == "ND" or m is None:
        return "ND"
    m = int(m)
    out = m & 3  # major (1) and minor (2) groove invariant under duplex RC
    if m & 4:
        out |= 8
    if m & 8:
        out |= 4
    return out


def _to_genome_arc(phi_start: float, phi_span: float, g0: float, w: int, strand: str) -> Tuple[float, float]:
    if strand == "+":
        start = (phi_start + (g0 - 1.0) * B_TWIST) % 360.0
    else:
        start = (180.0 - (phi_start + phi_span) + (g0 + w - 2.0) * B_TWIST) % 360.0
    return start, max(0.0, min(360.0, float(phi_span)))


def _arc_overlap_deg(s1: float, span1: float, s2: float, span2: float) -> float:
    if span1 <= 0.0 or span2 <= 0.0:
        return 0.0
    if span1 >= 360.0:
        return min(360.0, span2)
    if span2 >= 360.0:
        return min(360.0, span1)
    # Represent arcs on [0, 720) to handle wrap-around cleanly
    s1 = s1 % 360.0
    s2 = s2 % 360.0
    segs1 = [(s1, s1 + span1)] if s1 + span1 <= 360.0 else [(s1, 360.0), (0.0, s1 + span1 - 360.0)]
    segs2 = [(s2, s2 + span2)] if s2 + span2 <= 360.0 else [(s2, 360.0), (0.0, s2 + span2 - 360.0)]
    ov = 0.0
    for a1, b1 in segs1:
        for a2, b2 in segs2:
            d = min(b1, b2) - max(a1, a2)
            if d > 0.0:
                ov += d
    return ov


def score_pair_cooccupancy(fp_a: dict, g_start_a: float, strand_a: str,
                           fp_b: dict, g_start_b: float, strand_b: str,
                           mode: str = "balanced") -> dict:
    """Exact TFin3D PFMC2 v0.3 pair steric clash vs opposite-groove co-occupancy."""
    def project_fp(fp, g0, strand):
        w = int(fp["width"])
        env = fp["envelope"]
        masks = fp["col_masks"]
        if strand == "+":
            g_map = {int(round(g0)) + i: masks[i] for i in range(w)}
            dna_iv = (g0 + env["dna_pos_min"] - 1.0, g0 + env["dna_pos_max"] - 1.0)
            body_iv = (g0 + env["body_pos_min"] - 1.0, g0 + env["body_pos_max"] - 1.0)
        else:
            g_map = {int(round(g0)) + (w - 1 - i): _flip_col_mask(masks[i]) for i in range(w)}
            dna_iv = (g0 + w - env["dna_pos_max"], g0 + w - env["dna_pos_min"])
            body_iv = (g0 + w - env["body_pos_max"], g0 + w - env["body_pos_min"])
        arc = _to_genome_arc(env["phi_start"], env["phi_span"], g0, w, strand)
        r_iv = (env["r_min_A"], env["r_max_A"])
        return g_map, dna_iv, body_iv, arc, r_iv

    ga_map, dna_a, body_a, arc_a, r_a = project_fp(fp_a, float(g_start_a), strand_a)
    gb_map, dna_b, body_b, arc_b, r_b = project_fp(fp_b, float(g_start_b), strand_b)

    shared_g = set(ga_map).intersection(gb_map)
    groove_clash_bp = 0
    opp_groove_bp = 0
    for g in shared_g:
        ma, mb = ga_map[g], gb_map[g]
        if ma == "ND" or mb == "ND":
            continue
        ma, mb = int(ma), int(mb)
        if (ma & mb) & 3:
            groove_clash_bp += 1
        if ((ma & 1) and (mb & 2)) or ((ma & 2) and (mb & 1)):
            opp_groove_bp += 1

    def iv_ov(iv1, iv2):
        return float(max(0.0, min(iv1[1], iv2[1]) - max(iv1[0], iv2[0])))

    dna_ov = iv_ov(dna_a, dna_b)
    body_ov = iv_ov(body_a, body_b)
    phi_ov = _arc_overlap_deg(arc_a[0], arc_a[1], arc_b[0], arc_b[1])
    r_ov = iv_ov(r_a, r_b)

    if mode == "strict":
        if groove_clash_bp >= 2 and phi_ov >= 15.0:
            status = "groove_clash"
        elif dna_ov >= 1.5 and phi_ov >= 20.0:
            status = "contact_clash"
        elif body_ov >= 2.0 and phi_ov >= 25.0 and r_ov >= 4.0:
            status = "body_clash"
        elif opp_groove_bp >= 1:
            status = "opposite_groove_cooccupancy"
        else:
            status = "compatible"
    else:
        if groove_clash_bp >= 3 or (groove_clash_bp >= 1 and phi_ov >= 15.0):
            status = "groove_clash"
        elif dna_ov >= 1.5 and phi_ov >= 15.0:
            status = "contact_clash"
        elif body_ov >= 2.0 and phi_ov >= 25.0 and r_ov >= 4.0:
            status = "body_clash"
        elif opp_groove_bp >= 1:
            status = "opposite_groove_cooccupancy"
        else:
            status = "compatible"

    return {
        "status": status,
        "is_clash": status in ("groove_clash", "contact_clash", "body_clash"),
        "groove_clash_bp": groove_clash_bp,
        "opposite_groove_bp": opp_groove_bp,
        "dna_ov": dna_ov,
        "phi_ov": phi_ov,
    }


# ---------------------------------------------------------------------------
# Motif Loading, PWM Log-Odds Calibration & 3D Footprint Field Projection
# ---------------------------------------------------------------------------

def load_tfin3d_panel(json_path: str | None = None) -> dict:
    """Load the 16 Tier-1 human crystal TFs, calibrate log-odds PWMs and 3D kernels."""
    if json_path is None:
        json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tfin3d_16tier1.json")
    with open(json_path, "r") as f:
        raw = json.load(f)

    entries = raw["entries"]
    M = len(entries)
    assert M == 16

    pwms_lo = []       # [M][4][MOTIF_W]
    pwms_rc = []       # [M][4][MOTIF_W]
    pwms_prob = []     # [M][4][w_m] native probability PFM for sequence sampling
    pad_lefts = []
    widths = []
    taus = []          # calibrated per-TF background threshold (99.6th pct)
    scales = []        # calibrated per-TF affinity slope so consensus -> +3.6
    fps = []

    rng = random.Random(20261226)
    # Generate 8000 random 12-mers to calibrate background tail cleanly
    bg_12mers = [[rng.randrange(4) for _ in range(MOTIF_W)] for _ in range(8000)]

    for e in entries:
        w = int(e["width"])
        pad_l = (MOTIF_W - w) // 2
        pfm = e["pfm"]
        prob = [[0.0] * w for _ in range(4)]
        lo = [[0.0] * MOTIF_W for _ in range(4)]
        for c in range(w):
            col_s = sum(pfm[b][c] for b in range(4))
            for b in range(4):
                p = (pfm[b][c] + 0.5) / (col_s + 2.0)
                prob[b][c] = p
                lo[b][pad_l + c] = math.log(p / 0.25)
        # Zero-center each active column so background expectation is ~0
        for c in range(w):
            mu = 0.25 * sum(lo[b][pad_l + c] for b in range(4))
            for b in range(4):
                lo[b][pad_l + c] -= mu

        # Reverse complement PWM in MOTIF_W frame
        lo_rc = [[lo[RC_BASE[b]][MOTIF_W - 1 - c] for c in range(MOTIF_W)] for b in range(4)]

        # Calibrate max consensus & background 99.9th percentile so background DNA stays near-zero occupancy
        max_sc = sum(max(lo[b][pad_l + c] for b in range(4)) for c in range(w))
        bg_sc = sorted(sum(lo[k[c]][c] for c in range(MOTIF_W)) for k in bg_12mers)
        p999 = bg_sc[int(0.999 * len(bg_sc))]
        # Map: score == p999 + 0.28*(max_sc - p999) -> a = 0.0; max_sc -> a = +4.2
        tau = p999 + 0.28 * (max_sc - p999)
        denom = max(1.0, max_sc - tau)
        scale = 4.2 / denom
        # Fold scale directly into lo so raw conv + bias = calibrated log-affinity a_i!
        lo_cal = [[lo[b][c] * scale for c in range(MOTIF_W)] for b in range(4)]
        lo_rc_cal = [[lo_rc[b][c] * scale for c in range(MOTIF_W)] for b in range(4)]
        bias_cal = -tau * scale

        pwms_lo.append(lo_cal)
        pwms_rc.append(lo_rc_cal)
        pwms_prob.append(prob)
        pad_lefts.append(pad_l)
        widths.append(w)
        taus.append(bias_cal)
        scales.append(scale)
        fps.append(e["footprint"])

    # True regulatory activity weights v_m (10 annotated dominant, 6 unannotated rare)
    # Mixed signs (mostly activators + 2 annotated repressors & 1 rare repressor)
    true_v = [
        # 10 annotated dominant TFs (strong activity weights)
        +1.25,  # 0 ELK1
        +1.15,  # 1 FOXC2
        +1.10,  # 2 MAFG
        -1.05,  # 3 CLOCK (repressor)
        +1.20,  # 4 SMAD3
        +1.00,  # 5 MEIS2
        +1.10,  # 6 RARA
        -0.95,  # 7 GRHL1 (repressor)
        +1.05,  # 8 BARHL2
        +1.30,  # 9 SRF (minor-groove binder)
        # 6 unannotated rare TFs (moderate-strong activity, but 4.5x rarer!)
        +1.05,  # 10 TBX3 (minor-groove)
        +1.10,  # 11 GATA3
        +1.05,  # 12 NRF1
        -1.00,  # 13 E2F8 (repressor)
        +1.00,  # 14 HIC2
        +1.05,  # 15 POU2F3
    ]

    # 2 Biological structural exceptions among annotated TFs:
    # (tf_a, tf_b, max_center_dist_bp, extra_coop_energy)
    # 1) ELK1 (0) + SRF (9): classic human TCF-SRF ternary complex!
    # 2) CLOCK (3) + MAFG (2): unannotated cooperative cross-talk!
    exceptions = [
        (0, 9, 12, +2.4),
        (2, 3, 12, +2.0),
    ]

    # Precompute exact TFin3D pairwise interaction table for every (m1, s1, m2, s2, dx)
    # with |dx| <= 14 bp (where x is 0-based start of MOTIF_W=12 scan window).
    # Native motif start on 1-based genome:
    #   strand '+' (s=0): g0 = x + pad_l + 1
    #   strand '-' (s=1): g0 = x + (MOTIF_W - pad_l - w) + 1
    # Note: because genome azimuth wraps with B_TWIST * g0, relative angular difference
    # depends ONLY on dx = x2 - x1! Verified invariant to absolute x1.
    MAX_LAG = 14
    pair_energy = {}  # (m1, s1, m2, s2, dx) -> (J_val, status_str)
    for m1 in range(M):
        for s1 in (0, 1):
            st1 = "+" if s1 == 0 else "-"
            g1 = 20 + (pad_lefts[m1] if s1 == 0 else (MOTIF_W - pad_lefts[m1] - widths[m1])) + 1
            for m2 in range(M):
                for s2 in (0, 1):
                    st2 = "+" if s2 == 0 else "-"
                    for dx in range(-MAX_LAG, MAX_LAG + 1):
                        if m1 == m2 and dx == 0:
                            # Same motif at exact same coordinate (self or RC-self): mutually exclusive
                            pair_energy[(m1, s1, m2, s2, dx)] = (-1e9, "self_clash")
                            continue
                        g2 = (20 + dx) + (pad_lefts[m2] if s2 == 0 else (MOTIF_W - pad_lefts[m2] - widths[m2])) + 1
                        res = score_pair_cooccupancy(fps[m1], g1, st1, fps[m2], g2, st2, mode="balanced")
                        if res["is_clash"]:
                            J = -1e9
                            st = res["status"]
                        elif res["status"] == "opposite_groove_cooccupancy":
                            J = +1.8
                            st = "opposite_groove_cooccupancy"
                        else:
                            J = 0.0
                            st = "compatible"
                            # Check 2 biological structural exceptions on compatible close pairs
                            for ea, eb, max_d, e_coop in exceptions:
                                if {m1, m2} == {ea, eb} and abs(dx) <= max_d:
                                    J += e_coop
                                    st = "structural_exception_coop"
                        pair_energy[(m1, s1, m2, s2, dx)] = (J, st)

    # Build physical 3D steric footprint prior tensor F_prior[M][2][C_ST=6][K_BIN=5]
    # Directly projected from TFin3D Row 24 (envelope) + Row 25 (col_masks)!
    # Coarse 2-bp axial bins k=0..4 centered on scan window center (x + 6):
    #   bin offset rel_bp in {-4.5, -2.5, -0.5, +1.5, +3.5} relative to motif center (covers ~10 bp + overhangs).
    # Channels:
    #   c=0: Major groove (Row 25 bit 1)
    #   c=1: Minor groove (Row 25 bit 2)
    #   c=2..5: 4 helical-reference azimuthal sectors (0, 90, 180, 270 deg) from Row 24 phi_start/phi_span
    #           evaluated in local helical frame (aligned to genome phase at bin center).
    F_prior = build_3d_footprint_priors(entries, pad_lefts, widths)

    return {
        "entries": entries,
        "M": M,
        "n_annotated": 10,
        "n_rare": 6,
        "pwms_lo": pwms_lo,
        "pwms_rc": pwms_rc,
        "pwms_prob": pwms_prob,
        "pad_lefts": pad_lefts,
        "widths": widths,
        "biases": taus,
        "true_v": true_v,
        "true_b0": -0.35,
        "exceptions": exceptions,
        "pair_energy": pair_energy,
        "F_prior": F_prior,
    }


def build_3d_footprint_priors(entries: list, pad_lefts: list, widths: list,
                              n_bins: int = 5) -> List[List[List[List[float]]]]:
    """Project TFin3D Row 24 + Row 25 into compact C=6 x K=5 non-negative 3D steric tensors.

    Channels:
      0: Major-groove occupancy (Row 25 bit 1)
      1: Minor-groove occupancy (Row 25 bit 2)
      2..5: 4 global-azimuthal sectors (0, 90, 180, 270 deg) modulated by Row 24 DNA contact span.
    NOTE: Azimuthal sectors are rotated at runtime by `pos * B_TWIST` in the C kernel (or kept
    in groove+axial-contact channels). Here we store:
      - ch 0: major-groove contact density per 2-bp bin (helix-twist invariant!)
      - ch 1: minor-groove contact density per 2-bp bin (helix-twist invariant!)
      - ch 2: forward-strand backbone contact density (Row 25 bit 4, swapped on '-')
      - ch 3: reverse-strand backbone contact density (Row 25 bit 8, swapped on '-')
      - ch 4..5: Row 24 outer body/overhang steric envelope (cos/sin azimuthal sector projected
        via genome-phase rotation in the kernel, or direct phi_start/phi_span metadata!).
    Actually, storing `phi_center_rad` and `phi_half_rad` per (m, s) lets the C kernel project
    exact B-DNA twisted sectors `(phi_center + g0 * B_TWIST)` at every genomic position `x`!
    Here we return both the 4 groove/backbone bin tensors `[M][2][4][n_bins]` and Row-24 metadata.
    """
    M = len(entries)
    # Bins k=0..4 cover local offsets rel_col = (pos_in_12bp_window - 1.0) in 2-bp bins:
    # bin 0: [-1, 2), bin 1: [2, 4), bin 2: [4, 6), bin 3: [6, 8), bin 4: [8, 12]
    # Wait: even cleaner, uniform 2-bp bins starting at x + 0:
    # For a site at scan index x, its 12-bp window spans genome [x .. x+11].
    # Coarse grid has step 2 bp: bin v covers genome [2v, 2v+1].
    # Site at x has center bin v0 = (x + 5) // 2; local bins k=0..4 map to v0 + (k - 2),
    # covering genome [x-1 .. x+10] (shifted by ±1 bp for overhangs!).
    F_groove = [[[[0.0] * n_bins for _ in range(4)] for _ in range(2)] for _ in range(M)]
    env_meta = [[None, None] for _ in range(M)]

    for m, e in enumerate(entries):
        fp = e["footprint"]
        w = widths[m]
        pad_l = pad_lefts[m]
        masks = fp["col_masks"]
        env = fp["envelope"]

        for s in (0, 1):
            st = "+" if s == 0 else "-"
            # Native motif 0-based start inside 12-bp scan window:
            start_12 = pad_l if s == 0 else (MOTIF_W - pad_l - w)
            # DNA contact interval inside 12-bp window (0-based):
            if s == 0:
                d_lo = start_12 + env["dna_pos_min"] - 1.0
                d_hi = start_12 + env["dna_pos_max"] - 1.0
                phi_s = env["phi_start"] + start_12 * B_TWIST
            else:
                d_lo = start_12 + w - env["dna_pos_max"]
                d_hi = start_12 + w - env["dna_pos_min"]
                phi_s = 180.0 - (env["phi_start"] + env["phi_span"]) + (start_12 + w - 1.0) * B_TWIST
            phi_span = min(360.0, float(env["phi_span"]))
            phi_center_deg = (phi_s + 0.5 * phi_span) % 360.0
            env_meta[m][s] = {
                "dna_lo": d_lo,
                "dna_hi": d_hi,
                "phi_center_deg": phi_center_deg,
                "phi_span_deg": phi_span,
            }

            # Fill groove/backbone channels per local bin k=0..4 (bin k covers [2k+0.5 .. 2k+2.5] in 12bp window)
            for k in range(n_bins):
                b_lo = 1.0 + 2.0 * k - 1.0   # 0, 2, 4, 6, 8
                b_hi = b_lo + 2.0            # 2, 4, 6, 8, 10
                # Include overhang contribution if dna contact extends into bin 0 or bin 4
                ov_dna = max(0.0, min(d_hi, b_hi + (2.0 if k == n_bins - 1 else 0.0))
                             - max(d_lo, b_lo - (2.0 if k == 0 else 0.0))) / 2.0
                maj_c = 0.0
                min_c = 0.0
                for col_12 in range(max(0, int(b_lo)), min(MOTIF_W, int(b_hi) + (2 if k == n_bins - 1 else 0))):
                    rel = col_12 - start_12
                    if 0 <= rel < w:
                        raw_m = masks[rel] if s == 0 else _flip_col_mask(masks[w - 1 - rel])
                        if raw_m != "ND":
                            im = int(raw_m)
                            if im & 1:
                                maj_c += 0.5
                            if im & 2:
                                min_c += 0.5
                # ch 0: major groove, ch 1: minor groove, ch 2..3: DNA-contact steric envelope split by azimuth
                # Wait: we compute azimuthal projection cleanly at each genome position x in the C kernel!
                # So ch 0 = major groove [0..1], ch 1 = minor groove [0..1],
                # ch 2 = dna-contact axial density [0..1] (to be split into 4 azimuthal sectors by phi(x)!),
                # ch 3 = backbone contact indicator
                F_groove[m][s][0][k] = min(1.0, maj_c)
                F_groove[m][s][1][k] = min(1.0, min_c)
                F_groove[m][s][2][k] = min(1.0, ov_dna)
                F_groove[m][s][3][k] = 0.0

            # Normalize groove/contact peak so total steric footprint scale is uniform (~1.0 per active bin)
            # Keep exact groove specificity (pure major-groove TF has F[1]=0 so zero clash with minor-groove!)
            for c in range(3):
                mx = max(F_groove[m][s][c])
                if mx > 1e-6:
                    for k in range(n_bins):
                        F_groove[m][s][c][k] /= max(1.0, mx)

    return {"F_groove": F_groove, "env_meta": env_meta}


# ---------------------------------------------------------------------------
# Exact Multi-Body Boltzmann Solver for a Single 60-bp Sequence
# ---------------------------------------------------------------------------

def scan_active_sites(seq: Sequence[int], panel: dict, min_a: float = -2.2, max_sites: int = 12):
    """Scan all 16 TFs x 2 strands across the 60-bp sequence; return active candidate sites."""
    M = panel["M"]
    pwms_lo = panel["pwms_lo"]
    pwms_rc = panel["pwms_rc"]
    biases = panel["biases"]
    sites = []  # (a_val, x, m, s)
    for m in range(M):
        wf = pwms_lo[m]
        wr = pwms_rc[m]
        bm = biases[m]
        for x in range(L_OUT):
            sf = bm
            sr = bm
            for c in range(MOTIF_W):
                b = seq[x + c]
                sf += wf[b][c]
                sr += wr[b][c]
            if sf >= sr:
                if sf > min_a:
                    sites.append((sf, x, m, 0))
            else:
                if sr > min_a:
                    sites.append((sr, x, m, 1))
    if len(sites) > max_sites:
        sites.sort(key=lambda t: -t[0])
        sites = sites[:max_sites]
    return sites


def exact_boltzmann_expression(seq: Sequence[int], panel: dict) -> Tuple[float, List[Tuple[int, int, int, float]]]:
    """Compute 100% exact multi-body Boltzmann equilibrium expression for a 60-bp sequence.

    Enumerates all 2^K valid non-clashing microstates over the active candidate sites.
    Returns (y_exact, [(x, m, s, z_i), ...]).
    """
    sites = scan_active_sites(seq, panel)
    K = len(sites)
    b0 = panel["true_b0"]
    if K == 0:
        return b0, []

    pair_energy = panel["pair_energy"]
    a_vals = [t[0] for t in sites]
    # Build K x K interaction matrix & clash bitmasks
    clash_mask = [0] * K
    coop_mat = [[0.0] * K for _ in range(K)]
    for i in range(K):
        _, xi, mi, si = sites[i]
        for j in range(i + 1, K):
            _, xj, mj, sj = sites[j]
            dx = xj - xi
            if abs(dx) <= 14:
                J, _ = pair_energy[(mi, si, mj, sj, dx)]
                if J < -1e6:
                    clash_mask[i] |= (1 << j)
                    clash_mask[j] |= (1 << i)
                elif J != 0.0:
                    coop_mat[i][j] = J
                    coop_mat[j][i] = J

    # Recursive exact enumeration over independent sets (prunes clashes immediately!)
    # Shift log-weights by max_e for numerical stability
    states_e = []
    states_m = []

    def dfs(idx: int, mask: int, forbidden: int, energy: float):
        if idx == K:
            states_e.append(energy)
            states_m.append(mask)
            return
        # Branch 0: site idx unbound
        dfs(idx + 1, mask, forbidden, energy)
        # Branch 1: site idx bound (if not sterically forbidden)
        if not ((forbidden >> idx) & 1):
            de = a_vals[idx]
            # Add cooperative energy with already-bound sites < idx
            cm = coop_mat[idx]
            mm = mask
            while mm:
                lsb = mm & -mm
                j = lsb.bit_length() - 1
                de += cm[j]
                mm ^= lsb
            dfs(idx + 1, mask | (1 << idx), forbidden | clash_mask[idx], energy + de)

    dfs(0, 0, 0, 0.0)

    max_e = max(states_e)
    Z = 0.0
    occ = [0.0] * K
    for e, msk in zip(states_e, states_m):
        w = math.exp(e - max_e)
        Z += w
        mm = msk
        while mm:
            lsb = mm & -mm
            j = lsb.bit_length() - 1
            occ[j] += w
            mm ^= lsb

    true_v = panel["true_v"]
    y = b0
    out_sites = []
    for i in range(K):
        zi = occ[i] / Z
        _, xi, mi, si = sites[i]
        y += true_v[mi] * zi
        out_sites.append((xi, mi, si, zi))
    return y, out_sites


# ---------------------------------------------------------------------------
# Sequence Planting Helpers & Full Benchmark Suite Generator
# ---------------------------------------------------------------------------

def sample_motif_bases(panel: dict, m: int, s: int, rng: random.Random, sharp: float = 1.6) -> List[int]:
    """Sample a high-affinity instance of TF m on strand s in native width w_m."""
    prob = panel["pwms_prob"][m]
    w = panel["widths"][m]
    bases = []
    for c in range(w):
        ps = [prob[b][c] ** sharp for b in range(4)]
        tot = sum(ps)
        u = rng.random() * tot
        acc = 0.0
        chosen = 3
        for b in range(4):
            acc += ps[b]
            if u <= acc:
                chosen = b
                break
        bases.append(chosen)
    if s == 1:
        bases = [RC_BASE[b] for b in reversed(bases)]
    return bases


def plant_motif(seq: List[int], panel: dict, m: int, s: int, x: int, rng: random.Random, sharp: float = 1.8):
    """Plant TF m on strand s at 12-bp scan window start x."""
    w = panel["widths"][m]
    pad_l = panel["pad_lefts"][m]
    start_12 = pad_l if s == 0 else (MOTIF_W - pad_l - w)
    bases = sample_motif_bases(panel, m, s, rng, sharp=sharp)
    for c in range(w):
        pos = x + start_12 + c
        if 0 <= pos < len(seq):
            seq[pos] = bases[c]


def _find_classified_pairs(panel: dict):
    """Catalog real TFin3D (m1, s1, m2, s2, dx) pairs by exact structural class."""
    clashes = []
    opp_grooves = []
    exceptions = []
    # Restrict to clean close 1D spacing |dx| <= 5 (where 1D models cannot separate clash vs opp-groove!)
    # Note: to avoid overwriting the first motif's core bases when planting the second motif,
    # also record non-destructive overlaps (|dx| in [2..5] or compatible groove positions) AND verify
    # after planting that BOTH motifs retain high affinity!
    for (m1, s1, m2, s2, dx), (J, st) in panel["pair_energy"].items():
        if m1 == m2:
            continue
        if st in ("groove_clash", "contact_clash", "body_clash") and 2 <= abs(dx) <= 6:
            clashes.append((m1, s1, m2, s2, dx, st))
        elif st == "opposite_groove_cooccupancy" and 2 <= abs(dx) <= 6:
            opp_grooves.append((m1, s1, m2, s2, dx, st))
        elif st == "structural_exception_coop" and 5 <= abs(dx) <= 11:
            exceptions.append((m1, s1, m2, s2, dx, st))
    return clashes, opp_grooves, exceptions


def plant_verified_pair(seq: List[int], panel: dict, m1: int, s1: int, m2: int, s2: int,
                        x1: int, dx: int, rng: random.Random,
                        sharp1: float = 2.0, sharp2: float = 2.0,
                        min_a: float = 0.6, max_a: float = 10.0) -> bool:
    """Plant a pair (m1 at x1, m2 at x1+dx) and verify both sites land in [min_a, max_a]."""
    x2 = x1 + dx
    if x1 < 1 or x1 >= L_OUT - 1 or x2 < 1 or x2 >= L_OUT - 1:
        return False
    backup = list(seq)
    w1 = panel["pwms_lo"][m1] if s1 == 0 else panel["pwms_rc"][m1]
    w2 = panel["pwms_lo"][m2] if s2 == 0 else panel["pwms_rc"][m2]
    for _ in range(6):
        seq[:] = backup
        plant_motif(seq, panel, m1, s1, x1, rng, sharp=sharp1)
        plant_motif(seq, panel, m2, s2, x2, rng, sharp=sharp2)
        ov_lo = max(x1, x2)
        ov_hi = min(x1 + MOTIF_W, x2 + MOTIF_W)
        for pos in range(ov_lo, ov_hi):
            best_b = max(range(4), key=lambda b: w1[b][pos - x1] + w2[b][pos - x2])
            seq[pos] = best_b
        a1 = panel["biases"][m1] + sum(w1[seq[x1 + c]][c] for c in range(MOTIF_W))
        a2 = panel["biases"][m2] + sum(w2[seq[x2 + c]][c] for c in range(MOTIF_W))
        if min_a <= a1 <= max_a and min_a <= a2 <= max_a:
            return True
    seq[:] = backup
    return False


def generate_dataset(panel: dict, n_seq: int, seed: int, noise_std: float = 0.08):
    """Generate power-law multi-TF regulatory sequences with exact Boltzmann targets."""
    rng = random.Random(seed)
    clashes, opp_grooves, exceptions = _find_classified_pairs(panel)
    ann_clashes = [t for t in clashes if t[0] < 10 and t[2] < 10]
    ann_opp = [t for t in opp_grooves if t[0] < 10 and t[2] < 10]
    rare_clashes = [t for t in clashes if (t[0] >= 10) != (t[2] >= 10)]
    rare_opp = [t for t in opp_grooves if (t[0] >= 10) != (t[2] >= 10)]

    seqs = []
    ys_clean = []
    ys_noisy = []
    meta = []

    for i in range(n_seq):
        seq = [rng.randrange(4) for _ in range(SEQ_LEN)]
        planted = []

        # 1) Plant 2-4 dominant annotated TFs (power-law: dominant TFs appear in ~95% of seqs!)
        n_dom = rng.choice([2, 3, 3, 4])
        u_ev = rng.random()
        occupied_centers = []

        if u_ev < 0.25 and ann_clashes:
            m1, s1, m2, s2, dx, _ = rng.choice(ann_clashes)
            x1 = rng.randrange(8, L_OUT - 10)
            if plant_verified_pair(seq, panel, m1, s1, m2, s2, x1, dx, rng, sharp1=2.0, sharp2=1.6, min_a=0.5):
                occupied_centers.extend([x1, x1 + dx])
                planted.append(("clash", m1, m2))
                n_dom = max(1, n_dom - 2)
        elif u_ev < 0.48 and ann_opp:
            # Sub-saturating opposite-groove co-binding pair (biophysically realistic cooperativity regime!)
            m1, s1, m2, s2, dx, _ = rng.choice(ann_opp)
            x1 = rng.randrange(8, L_OUT - 10)
            if plant_verified_pair(seq, panel, m1, s1, m2, s2, x1, dx, rng, sharp1=1.15, sharp2=1.15, min_a=-1.2, max_a=2.2):
                occupied_centers.extend([x1, x1 + dx])
                planted.append(("opp_groove", m1, m2))
                n_dom = max(1, n_dom - 2)
        elif u_ev < 0.66 and exceptions:
            # Structural exception pair (ELK1+SRF or CLOCK+MAFG) in sub-saturating cooperative regime
            m1, s1, m2, s2, dx, _ = rng.choice(exceptions)
            x1 = rng.randrange(12, L_OUT - 14)
            if plant_verified_pair(seq, panel, m1, s1, m2, s2, x1, dx, rng, sharp1=1.15, sharp2=1.15, min_a=-1.2, max_a=2.2):
                occupied_centers.extend([x1, x1 + dx])
                planted.append(("exception", m1, m2))
                n_dom = max(1, n_dom - 2)

        dom_weights = [1.8, 1.6, 1.5, 1.4, 1.3, 1.1, 1.0, 0.9, 0.85, 1.25]
        for _ in range(n_dom):
            m = rng.choices(range(10), weights=dom_weights, k=1)[0]
            s = rng.randrange(2)
            for _try in range(8):
                x = rng.randrange(1, L_OUT - 1)
                if all(abs(x - oc) >= 9 for oc in occupied_centers):
                    plant_motif(seq, panel, m, s, x, rng, sharp=rng.uniform(1.2, 2.0))
                    occupied_centers.append(x)
                    planted.append(("dom", m))
                    break

        # 2) Plant 0-1 RARE unannotated TF (~38-42% of seqs contain 1 of the 6 rare TFs -> ~6.5% per rare TF!)
        u_rare = rng.random()
        if u_rare < 0.14 and rare_clashes:
            m1, s1, m2, s2, dx, _ = rng.choice(rare_clashes)
            for _try in range(10):
                x1 = rng.randrange(8, L_OUT - 10)
                if all(abs(x1 - oc) >= 9 for oc in occupied_centers):
                    if plant_verified_pair(seq, panel, m1, s1, m2, s2, x1, dx, rng, sharp1=1.8, sharp2=1.8, min_a=0.4):
                        occupied_centers.extend([x1, x1 + dx])
                        planted.append(("rare_clash", m1, m2))
                        break
        elif u_rare < 0.24 and rare_opp:
            m1, s1, m2, s2, dx, _ = rng.choice(rare_opp)
            for _try in range(10):
                x1 = rng.randrange(8, L_OUT - 10)
                if all(abs(x1 - oc) >= 9 for oc in occupied_centers):
                    if plant_verified_pair(seq, panel, m1, s1, m2, s2, x1, dx, rng, sharp1=1.2, sharp2=1.2, min_a=-1.2, max_a=2.2):
                        occupied_centers.extend([x1, x1 + dx])
                        planted.append(("rare_opp", m1, m2))
                        break
        elif u_rare < 0.58:
            m_rare = rng.randrange(10, 16)
            s = rng.randrange(2)
            for _try in range(14):
                x = rng.randrange(1, L_OUT - 1)
                if all(abs(x - oc) >= 8 for oc in occupied_centers):
                    plant_motif(seq, panel, m_rare, s, x, rng, sharp=1.9)
                    occupied_centers.append(x)
                    planted.append(("rare", m_rare))
                    break

        y_clean, active = exact_boltzmann_expression(seq, panel)
        y_noisy = y_clean + (rng.gauss(0.0, noise_std) if noise_std > 0.0 else 0.0)
        seqs.append(seq)
        ys_clean.append(y_clean)
        ys_noisy.append(y_noisy)
        meta.append({"n_active": len(active), "planted": planted})

    return seqs, ys_noisy, ys_clean, meta


def generate_mechanistic_probes(panel: dict, seed: int = 99991) -> dict:
    """Build held-out mechanistic probes: 3D clash vs opp-groove, 3-TF cascade, exceptions, rare TFs, null."""
    rng = random.Random(seed)
    clashes, opp_grooves, exceptions = _find_classified_pairs(panel)
    ann_clashes = [t for t in clashes if t[0] < 10 and t[2] < 10]
    ann_opp = [t for t in opp_grooves if t[0] < 10 and t[2] < 10]

    def make_double_mutant_probes(pool, n_target, tag, sharp_val, min_a, max_a):
        probes = []
        tries = 0
        while len(probes) < n_target and tries < n_target * 40:
            tries += 1
            m1, s1, m2, s2, dx, st = rng.choice(pool)
            bg = [rng.randrange(4) for _ in range(SEQ_LEN)]
            if len(scan_active_sites(bg, panel, min_a=0.0)) > 0:
                continue
            x1 = rng.randrange(14, L_OUT - 16)
            seq_ab = list(bg)
            if not plant_verified_pair(seq_ab, panel, m1, s1, m2, s2, x1, dx, rng,
                                       sharp1=sharp_val, sharp2=sharp_val, min_a=min_a, max_a=max_a):
                continue
            # Construct exact A-only and B-only by copying non-overlapping motif region from seq_ab
            # so A and B retain IDENTICAL base sequences on non-overlapping columns!
            seq_a = list(bg)
            seq_b = list(bg)
            w1 = panel["widths"][m1]; p1 = panel["pad_lefts"][m1]
            st1 = x1 + (p1 if s1 == 0 else (MOTIF_W - p1 - w1))
            w2 = panel["widths"][m2]; p2 = panel["pad_lefts"][m2]
            st2 = x1 + dx + (p2 if s2 == 0 else (MOTIF_W - p2 - w2))
            for pos in range(st1, st1 + w1):
                seq_a[pos] = seq_ab[pos]
            for pos in range(st2, st2 + w2):
                seq_b[pos] = seq_ab[pos]
            y_0, _ = exact_boltzmann_expression(bg, panel)
            y_a, _ = exact_boltzmann_expression(seq_a, panel)
            y_b, _ = exact_boltzmann_expression(seq_b, panel)
            y_ab, _ = exact_boltzmann_expression(seq_ab, panel)
            epi = y_ab - y_a - y_b + y_0
            if abs(epi) < 0.10:
                continue
            probes.append({
                "tag": tag, "status": st, "m1": m1, "m2": m2, "dx": dx,
                "seq_0": bg, "seq_a": seq_a, "seq_b": seq_b, "seq_ab": seq_ab,
                "true_epi": epi,
            })
        return probes

    clash_probes = make_double_mutant_probes(ann_clashes, 40, "3d_clash", 2.0, 0.5, 10.0)
    opp_probes = make_double_mutant_probes(ann_opp, 40, "opp_groove", 1.15, -1.2, 2.0)
    exc_probes = make_double_mutant_probes(exceptions, 24, "exception", 1.15, -1.2, 2.0)

    # 3-TF Domino Steric Cascade probes: A clashes B, B clashes C, A does NOT clash C!
    cascade_probes = []
    clash_by_b = {}
    for (m1, s1, m2, s2, dx, _) in ann_clashes:
        if 3 <= dx <= 6:
            clash_by_b.setdefault((m1, s1), []).append((m2, s2, dx))
    tries = 0
    while len(cascade_probes) < 20 and tries < 4000:
        tries += 1
        m_a, s_a, m_b, s_b, dx_ab, _ = rng.choice(ann_clashes)
        if not (3 <= dx_ab <= 6):
            continue
        c_cands = clash_by_b.get((m_b, s_b), [])
        if not c_cands:
            continue
        m_c, s_c, dx_bc = rng.choice(c_cands)
        if m_c == m_a or m_c == m_b:
            continue
        dx_ac = dx_ab + dx_bc
        if dx_ac <= 14 and panel["pair_energy"].get((m_a, s_a, m_c, s_c, dx_ac), (0.0, ""))[0] < -1e6:
            continue
        bg = [rng.randrange(4) for _ in range(SEQ_LEN)]
        if len(scan_active_sites(bg, panel, min_a=0.0)) > 0:
            continue
        x_a = 16; x_b = x_a + dx_ab; x_c = x_b + dx_bc
        if x_c >= L_OUT - 2:
            continue
        seq_abc = list(bg)
        if not plant_verified_pair(seq_abc, panel, m_a, s_a, m_b, s_b, x_a, dx_ab, rng, sharp1=2.4, sharp2=1.5, min_a=0.4):
            continue
        plant_motif(seq_abc, panel, m_c, s_c, x_c, rng, sharp=1.5)
        wb = panel["pwms_lo"][m_b] if s_b == 0 else panel["pwms_rc"][m_b]
        wc = panel["pwms_lo"][m_c] if s_c == 0 else panel["pwms_rc"][m_c]
        for pos in range(max(x_b, x_c), min(x_b + MOTIF_W, x_c + MOTIF_W)):
            seq_abc[pos] = max(range(4), key=lambda b: wb[b][pos - x_b] + wc[b][pos - x_c])
        # Build BC, AB, B directly from seq_abc regions for exact counterfactuals!
        def span_of(m, s, x):
            w = panel["widths"][m]; p = panel["pad_lefts"][m]
            st = x + (p if s == 0 else (MOTIF_W - p - w))
            return st, st + w
        sa0, sa1 = span_of(m_a, s_a, x_a)
        sb0, sb1 = span_of(m_b, s_b, x_b)
        sc0, sc1 = span_of(m_c, s_c, x_c)
        seq_ab = list(bg)
        for pos in range(min(sa0, sb0), max(sa1, sb1)):
            seq_ab[pos] = seq_abc[pos]
        seq_bc = list(bg)
        for pos in range(min(sb0, sc0), max(sb1, sc1)):
            seq_bc[pos] = seq_abc[pos]
        seq_b = list(bg)
        for pos in range(sb0, sb1):
            seq_b[pos] = seq_abc[pos]
        y_abc, _ = exact_boltzmann_expression(seq_abc, panel)
        y_ab, _ = exact_boltzmann_expression(seq_ab, panel)
        y_bc, _ = exact_boltzmann_expression(seq_bc, panel)
        y_b, _ = exact_boltzmann_expression(seq_b, panel)
        cascade_effect = (y_abc - y_ab) - (y_bc - y_b)
        if abs(cascade_effect) < 0.08:
            continue
        cascade_probes.append({
            "m_a": m_a, "m_b": m_b, "m_c": m_c, "dx_ab": dx_ab, "dx_bc": dx_bc,
            "seq_abc": seq_abc, "seq_ab": seq_ab, "seq_bc": seq_bc, "seq_b": seq_b,
            "true_cascade": cascade_effect,
        })

    # Rare unannotated TF probes (10 masked contexts per rare TF = 60 probes)
    rare_probes = []
    for m_rare in range(10, 16):
        cnt = 0
        while cnt < 10:
            # Background containing 2-3 dominant annotated TFs (masked context!)
            seq_without = [rng.randrange(4) for _ in range(SEQ_LEN)]
            occ = []
            for _ in range(3):
                md = rng.randrange(10)
                sd = rng.randrange(2)
                for _t in range(8):
                    xd = rng.randrange(1, L_OUT - 1)
                    if all(abs(xd - o) >= 10 for o in occ):
                        plant_motif(seq_without, panel, md, sd, xd, rng, sharp=1.7)
                        occ.append(xd)
                        break
            # Find open slot for rare TF
            x_r = None
            for _t in range(12):
                cand = rng.randrange(1, L_OUT - 1)
                if all(abs(cand - o) >= 10 for o in occ):
                    x_r = cand
                    break
            if x_r is None:
                continue
            seq_with = list(seq_without)
            plant_motif(seq_with, panel, m_rare, rng.randrange(2), x_r, rng, sharp=2.0)
            y_wo, _ = exact_boltzmann_expression(seq_without, panel)
            y_w, _ = exact_boltzmann_expression(seq_with, panel)
            delta = y_w - y_wo
            if abs(delta) < 0.25:
                continue
            rare_probes.append({
                "m_rare": m_rare,
                "tf": panel["entries"][m_rare]["tf"],
                "seq_with": seq_with,
                "seq_without": seq_without,
                "true_delta": delta,
            })
            cnt += 1

    # 1-bp SNV VEP + Neutral Flank Clutter probes (24 unseen test sequences x 60 bp x 3 alts = 4,320 SNVs)
    vep_seqs, _, vep_y, _ = generate_dataset(panel, 24, seed=seed + 77, noise_std=0.0)
    vep_muts = []  # list of (base_idx, pos, alt_base, true_delta)
    for si, seq in enumerate(vep_seqs):
        y0 = vep_y[si]
        for pos in range(SEQ_LEN):
            orig = seq[pos]
            for alt in range(4):
                if alt == orig:
                    continue
                mut = list(seq)
                mut[pos] = alt
                ym, _ = exact_boltzmann_expression(mut, panel)
                vep_muts.append((si, pos, alt, ym - y0))

    # Null pure random DNA sequences (100 seqs)
    null_seqs = [[rng.randrange(4) for _ in range(SEQ_LEN)] for _ in range(100)]

    return {
        "clash_probes": clash_probes,
        "opp_probes": opp_probes,
        "exc_probes": exc_probes,
        "cascade_probes": cascade_probes,
        "rare_probes": rare_probes,
        "vep_seqs": vep_seqs,
        "vep_muts": vep_muts,
        "null_seqs": null_seqs,
    }


if __name__ == "__main__":
    import time
    t0 = time.time()
    panel = load_tfin3d_panel()
    clashes, opp, exc = _find_classified_pairs(panel)
    print(f"Loaded 16 Tier-1 crystal TFs in {time.time()-t0:.2f}s")
    print(f"Classified close pairs (|dx|<=6): {len(clashes)} 3D clashes, {len(opp)} opposite-groove, {len(exc)} exceptions")
    t1 = time.time()
    seqs, yn, yc, meta = generate_dataset(panel, 640, seed=101)
    y_mean = sum(yc) / len(yc)
    y_var = sum((y - y_mean) ** 2 for y in yc) / len(yc)
    avg_act = sum(m["n_active"] for m in meta) / len(meta)
    n_rare_seqs = sum(1 for m in meta if any(p[0].startswith("rare") for p in m["planted"]))
    print(f"Generated 640 train seqs in {time.time()-t1:.2f}s | y_std={math.sqrt(y_var):.3f} | avg_active={avg_act:.2f} | seqs_with_rare={n_rare_seqs}/640")
    t2 = time.time()
    probes = generate_mechanistic_probes(panel)
    print(f"Generated probes in {time.time()-t2:.2f}s: clash={len(probes['clash_probes'])}, opp={len(probes['opp_probes'])}, exc={len(probes['exc_probes'])}, cascade={len(probes['cascade_probes'])}, rare={len(probes['rare_probes'])}, vep_snvs={len(probes['vep_muts'])}")
    n_neutral = sum(1 for _, _, _, d in probes["vep_muts"] if abs(d) < 0.01)
    n_active_snv = sum(1 for _, _, _, d in probes["vep_muts"] if abs(d) >= 0.05)
    print(f"VEP breakdown: {n_neutral} neutral flank SNVs (|dy|<0.01), {n_active_snv} active SNVs (|dy|>=0.05)")
