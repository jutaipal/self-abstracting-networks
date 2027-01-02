#!/usr/bin/env python3
"""
1. Dissect the exact human TERT promoter DNA sequence & 160-TF binding grammar
   at our newly discovered glioma-specific downward context sign-flip locus
   (chr5:1295052 T>A & chr5:1295056 G>C, GRCh38) alongside C228T & C250T!
2. Test Spatially-Local (<= 25 bp) vs. Global (200 bp) TF-TF Cooperative Seams
   on real human K562 (leukemia) & HepG2 (liver cancer) lentiMPRA enhancers
   on RTX 3060 GPU (strictly held-out fold == 10!).
3. Quantitatively verify the Taipale (2018) EMBO J. genetic-load / selection-
   channel equations (3/150 bits vs. exact Muller-Haldane ln(8)/75 vs.
   positional entropy vs. Kondrashov truncation selection).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

CAGI5_PATH = Path("/tmp/human_mpra_snv_vep/elements.tsv.gz")
MPRA_DIR = Path("/tmp/human_mpra_data")
BANK_PATH = Path("/home/agy/.gemini/antigravity-cli/scratch/tfin3d-crystal-fluid-injection/data/tfin3d_160tf_multimodal_bank.pt")
OUT_PATH = Path(__file__).resolve().parent / "tert_signflip_and_local_3d_seams_results.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def canonical_key(s: str) -> str:
    rc = revcomp(s)
    return s if s <= rc else rc


# =============================================================================
# PART 1: DISSECT REAL HUMAN TERT PROMOTER SIGN-FLIP LOCUS (1295052-1295056)
# =============================================================================

def dissect_tert_signflip_grammar() -> Dict:
    df = pd.read_csv(CAGI5_PATH, sep="\t", low_memory=False)
    df38 = df[(df["Release"] == "GRCh38") & (df["Element"].isin(["TERT-GBM", "TERT-HEK", "TERT-GAa", "TERT-GSc"]))].copy()
    snv = df38[df38["Ref"].isin(["A", "C", "G", "T"]) & df38["Alt"].isin(["A", "C", "G", "T"])].copy()

    # Reconstruct the EXACT GRCh38 human TERT promoter DNA sequence directly from Pos & Ref!
    pos_ref = snv.groupby("Pos")["Ref"].first().sort_index()
    p_min = int(pos_ref.index.min())
    p_max = int(pos_ref.index.max())
    L = p_max - p_min + 1
    seq_chars = ["N"] * L
    for pos, ref_b in pos_ref.items():
        seq_chars[int(pos) - p_min] = str(ref_b).upper()
    wt_seq = "".join(seq_chars)
    n_missing = wt_seq.count("N")

    # Load 160 real TFin3D TF PWMs
    bank = torch.load(BANK_PATH, map_location="cpu", weights_only=False)
    pwm_lo = bank["pwm_lo"].float()  # (160, 4, 23)
    tf_names = list(bank["tf_names"])
    w_rc = torch.flip(pwm_lo, dims=[1, 2]).contiguous()

    lut = {"A": 0, "C": 1, "G": 2, "T": 3}

    def max_local_tf_scores(seq: str, center_idx: int, half_win: int = 24) -> np.ndarray:
        """Max PWM log-odds score over both strands overlapping center_idx."""
        lo_i = max(0, center_idx - half_win)
        hi_i = min(len(seq), center_idx + half_win + 1)
        sub = seq[lo_i:hi_i]
        arr = np.zeros((1, 4, len(sub)), dtype=np.float32)
        for i, ch in enumerate(sub):
            if ch in lut:
                arr[0, lut[ch], i] = 1.0
        t = torch.from_numpy(arr)
        with torch.no_grad():
            sf = F.conv1d(t, pwm_lo)[0]  # (160, len-22)
            sr = F.conv1d(t, w_rc)[0]
            mx = torch.maximum(sf.max(dim=1).values, sr.max(dim=1).values)
        return mx.numpy()

    # Probe our 4 key real mutations:
    #  - chr5:1295052 T>A (glioma sign-flip #2)
    #  - chr5:1295056 G>C (glioma sign-flip #1)
    #  - chr5:1295113 G>A (C228T canonical glioblastoma ETS/GABPA driver)
    #  - chr5:1295135 G>A (C250T canonical glioblastoma ETS/GABPA driver)
    targets = [
        ("SignFlip_1295052_T>A", 1295052, "T", "A"),
        ("SignFlip_1295056_G>C", 1295056, "G", "C"),
        ("C228T_1295113_G>A", 1295113, "G", "A"),
        ("C250T_1295135_G>A", 1295135, "G", "A"),
    ]
    dissections = {}
    for label, pos, ref_b, alt_b in targets:
        idx = pos - p_min
        ctx_wt = wt_seq[max(0, idx - 10) : min(L, idx + 11)]
        mut_list = list(wt_seq)
        mut_list[idx] = alt_b
        mut_seq = "".join(mut_list)
        ctx_mut = mut_seq[max(0, idx - 10) : min(L, idx + 11)]

        sc_wt = max_local_tf_scores(wt_seq, idx)
        sc_mut = max_local_tf_scores(mut_seq, idx)
        delta = sc_mut - sc_wt

        # Top 5 gained TFs (delta > 0) and top 5 lost TFs (delta < 0)
        gained_idx = np.argsort(delta)[::-1][:5]
        lost_idx = np.argsort(delta)[:5]

        # Also pull measured coefficients across all 4 TERT cell lines
        sub_m = snv[(snv["Pos"] == pos) & (snv["Alt"] == alt_b)]
        meas = {r.Element: round(float(r.Coefficient), 3) for r in sub_m.itertuples(index=False)}

        dissections[label] = {
            "pos_GRCh38": pos,
            "ref_in_seq": wt_seq[idx],
            "wt_21bp_fwd": ctx_wt,
            "mut_21bp_fwd": ctx_mut,
            "wt_21bp_rc": revcomp(ctx_wt),
            "mut_21bp_rc": revcomp(ctx_mut),
            "measured_4cell_coefs": meas,
            "top_gained_tfs": [
                {"tf": tf_names[i], "wt_score": round(float(sc_wt[i]), 2), "mut_score": round(float(sc_mut[i]), 2), "delta": round(float(delta[i]), 2)}
                for i in gained_idx
            ],
            "top_lost_tfs": [
                {"tf": tf_names[i], "wt_score": round(float(sc_wt[i]), 2), "mut_score": round(float(sc_mut[i]), 2), "delta": round(float(delta[i]), 2)}
                for i in lost_idx
            ],
        }

    # Check the 15bp window around 1295052..1295056 (reverse strand is TERT coding strand — TERT is on chr5 minus strand!)
    i52 = 1295052 - p_min
    locus_fwd = wt_seq[max(0, i52 - 8) : min(L, i52 + 15)]
    return {
        "reconstructed_tert_len_bp": L,
        "pos_range_GRCh38": [p_min, p_max],
        "missing_bases": n_missing,
        "locus_1295044_1295066_fwd": locus_fwd,
        "locus_1295044_1295066_tert_minus_strand": revcomp(locus_fwd),
        "dissections": dissections,
    }


# =============================================================================
# PART 2: SPATIALLY-LOCAL (<= 25 bp) VS GLOBAL TF-TF SEAMS ON K562 & HEPG2
# =============================================================================

def test_local_vs_global_3d_seams(cell: str, max_n: int = 80000) -> Dict:
    """
    Compare global bag-of-motifs TF*TF products against SPATIALLY-LOCAL
    (within <= 25 bp AND 10.5 bp helical-phase modulated!) TF-TF co-occupancy
    on real human K562 / HepG2 enhancers (strict held-out fold == 10!).
    """
    df = pd.read_csv(MPRA_DIR / f"{cell}_averaged.tsv", sep="\t")
    if "rev" in df.columns:
        df = df[df["rev"] == 0]
    seen = {}
    for rec in df[["seq", "mean_value", "fold"]].itertuples(index=False):
        s = str(rec.seq).upper()
        if len(s) < 150 or "N" in s:
            continue
        ck = canonical_key(s)
        if ck not in seen:
            seen[ck] = (s, float(rec.mean_value), int(rec.fold))

    seqs, ys, folds = [], [], []
    for s, y, fl in seen.values():
        seqs.append(s)
        ys.append(y)
        folds.append(fl)
    ys = np.array(ys, dtype=np.float64)
    folds = np.array(folds, dtype=np.int32)

    bank = torch.load(BANK_PATH, map_location="cpu", weights_only=False)
    pwm_lo = bank["pwm_lo"].to(DEVICE, dtype=torch.float32)  # (160, 4, 23)
    w_rc = torch.flip(pwm_lo, dims=[1, 2]).contiguous()
    tf_names = list(bank["tf_names"])

    # Select 12 major cancer/lineage TFs present in TFin3D bank (ETS, GATA/HNF, KLF/SP, AP1/ATF, CEBP, CTCF, YY1, NRF1)
    wanted = ["ETS2", "ETV1", "ELK1", "KLF4", "SP1", "CEBPB", "HNF4A", "HNF1A", "CTCF", "ATF2", "YY1", "NRF1", "GATA1", "FOSL1", "JUN", "MAX"]
    sel_idx = [i for i, n in enumerate(tf_names) if n in wanted][:12]
    sel_names = [tf_names[i] for i in sel_idx]
    K = len(sel_idx)

    # Scan all sequences on GPU:
    #  1) Full 160-TF global logsumexp occupancy (Depth-2 L2 baseline)
    #  2) Spatial binding probability profiles p_k(x) = softmax_x(score_k(x)) or exp(score_k - 6) for K key TFs,
    #     computing BOTH:
    #       - Global product: (sum_x p_i(x)) * (sum_x p_j(x))
    #       - Spatially-local <=25bp co-occupancy: sum_{|x-y|<=25} p_i(x) p_j(y)
    #       - 10.5bp helical-phase-modulated local co-occupancy: sum_{|x-y|<=25} cos(2*pi*(x-y)/10.5) p_i(x) p_j(y)
    N = len(seqs)
    L = len(seqs[0])
    L_out = L - 22
    lut = np.zeros(128, dtype=np.uint8)
    lut[ord("A")], lut[ord("C")], lut[ord("G")], lut[ord("T")] = 0, 1, 2, 3

    # Precompute spatial kernels on GPU (width 51: offsets -25..+25)
    offs = torch.arange(-25, 26, device=DEVICE, dtype=torch.float32)
    # Exclude exact overlap |d| < 4 (steric clash zone!) vs local coop zone 4 <= |d| <= 25
    k_clash = ((offs.abs() < 5)).float().view(1, 1, -1)
    k_local = ((offs.abs() >= 5) & (offs.abs() <= 25)).float().view(1, 1, -1)
    k_helix = (((offs.abs() >= 5) & (offs.abs() <= 25)).float() * torch.cos(2.0 * math.pi * offs / 10.5)).view(1, 1, -1)

    tf_occ = np.zeros((N, 160), dtype=np.float32)
    n_pairs = K * (K + 1) // 2
    feat_global_pair = np.zeros((N, n_pairs), dtype=np.float32)
    feat_local_pair = np.zeros((N, n_pairs), dtype=np.float32)
    feat_clash_pair = np.zeros((N, n_pairs), dtype=np.float32)
    feat_helix_pair = np.zeros((N, n_pairs), dtype=np.float32)

    sel_t = torch.tensor(sel_idx, device=DEVICE, dtype=torch.long)
    bs = 2048
    for start in range(0, N, bs):
        end = min(N, start + bs)
        B = end - start
        arr = np.zeros((B, L), dtype=np.uint8)
        for i, s in enumerate(seqs[start:end]):
            b_a = np.frombuffer(s[:L].encode("ascii"), dtype=np.uint8)
            arr[i, : len(b_a)] = lut[b_a]
        oh = F.one_hot(torch.from_numpy(arr.astype(np.int64)).to(DEVICE), num_classes=4).permute(0, 2, 1).float()
        with torch.no_grad():
            sf = F.conv1d(oh, pwm_lo)
            sr = F.conv1d(oh, w_rc)
            both = torch.cat([sf, sr], dim=2)
            tf_occ[start:end] = (torch.logsumexp(both, dim=2) - math.log(both.shape[2])).cpu().numpy()

            # Per-position strand-combined binding affinity for K key TFs: logsumexp over 2 strands -> Boltzmann prob
            s_sel = torch.logaddexp(sf[:, sel_t, :], sr[:, sel_t, :])  # (B, K, L_out)
            # Soft occupancy per site via sigmoid(s - 5.0) (clean physical occupancy in [0, 1]!)
            p_site = torch.sigmoid(s_sel - 5.5)  # (B, K, L_out)
            p_sum = p_site.sum(dim=2)  # (B, K)

            # Convolve p_site with spatial kernels (groups=K)
            p_local = F.conv1d(p_site, k_local.repeat(K, 1, 1), padding=25, groups=K)
            p_clash = F.conv1d(p_site, k_clash.repeat(K, 1, 1), padding=25, groups=K)
            p_helix = F.conv1d(p_site, k_helix.repeat(K, 1, 1), padding=25, groups=K)

            col = 0
            for i in range(K):
                for j in range(i, K):
                    feat_global_pair[start:end, col] = (p_sum[:, i] * p_sum[:, j]).cpu().numpy()
                    feat_local_pair[start:end, col] = (p_site[:, i, :] * p_local[:, j, :]).sum(dim=1).cpu().numpy()
                    feat_clash_pair[start:end, col] = (p_site[:, i, :] * p_clash[:, j, :]).sum(dim=1).cpu().numpy()
                    feat_helix_pair[start:end, col] = (p_site[:, i, :] * p_helix[:, j, :]).sum(dim=1).cpu().numpy()
                    col += 1

    tr_m = folds <= 8
    te_m = folds == 10
    y_tr, y_te = ys[tr_m], ys[te_m]

    def fit_eval(Xtr: np.ndarray, Xte: np.ndarray, alpha: float = 80.0) -> Dict:
        mu = Xtr.mean(axis=0)
        sd = np.where(Xtr.std(axis=0) > 1e-8, Xtr.std(axis=0), 1.0)
        Ztr = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
        Zte = np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd])
        p = Ztr.shape[1]
        reg = alpha * np.eye(p)
        reg[0, 0] = 0.0
        beta = np.linalg.solve(Ztr.T @ Ztr + reg, Ztr.T @ y_tr)
        pred = Zte @ beta
        mse = float(np.mean((y_te - pred) ** 2))
        var = float(np.var(y_te))
        r2 = 1.0 - mse / var
        r = float(stats.pearsonr(y_te, pred)[0])
        n = len(y_te)
        mdl = 0.5 * n * math.log2(2.0 * math.pi * math.e * mse) + 0.5 * p * math.log2(n)
        return {"k": p, "r2": round(r2, 5), "r": round(r, 5), "mdl_bits": round(mdl, 1)}, beta

    m_base, _ = fit_eval(tf_occ[tr_m], tf_occ[te_m])
    m_glob, _ = fit_eval(np.hstack([tf_occ[tr_m], feat_global_pair[tr_m]]), np.hstack([tf_occ[te_m], feat_global_pair[te_m]]))
    m_loc, _ = fit_eval(np.hstack([tf_occ[tr_m], feat_global_pair[tr_m], feat_local_pair[tr_m], feat_clash_pair[tr_m]]),
                        np.hstack([tf_occ[te_m], feat_global_pair[te_m], feat_local_pair[te_m], feat_clash_pair[te_m]]))
    m_hel, beta_hel = fit_eval(
        np.hstack([tf_occ[tr_m], feat_global_pair[tr_m], feat_local_pair[tr_m], feat_clash_pair[tr_m], feat_helix_pair[tr_m]]),
        np.hstack([tf_occ[te_m], feat_global_pair[te_m], feat_local_pair[te_m], feat_clash_pair[te_m], feat_helix_pair[te_m]]),
    )

    # Identify top steric-clash & local-cooperative TF pairs!
    pair_names = [f"{sel_names[i]}+{sel_names[j]}" for i in range(K) for j in range(i, K)]
    b_loc = beta_hel[1 + 160 + n_pairs : 1 + 160 + 2 * n_pairs]
    b_clsh = beta_hel[1 + 160 + 2 * n_pairs : 1 + 160 + 3 * n_pairs]
    top_loc = [{"pair": pair_names[i], "weight": round(float(b_loc[i]), 4)} for i in np.argsort(np.abs(b_loc))[::-1][:5]]
    top_clsh = [{"pair": pair_names[i], "weight": round(float(b_clsh[i]), 4)} for i in np.argsort(np.abs(b_clsh))[::-1][:5]]

    return {
        "cell": cell,
        "selected_12_tfs": sel_names,
        "n_test_fold10": int(te_m.sum()),
        "D2_160tf_additive": m_base,
        "D3a_plus_global_pairs": m_glob,
        "D3b_plus_local_25bp_and_clash": m_loc,
        "D3c_plus_10p5bp_helical_phase": m_hel,
        "delta_mdl_local_over_global_bits": round(m_glob["mdl_bits"] - m_loc["mdl_bits"], 1),
        "top_local_5_to_25bp_pairs": top_loc,
        "top_steric_clash_lt5bp_pairs": top_clsh,
    }


# =============================================================================
# PART 3: QUANTITATIVE AUDIT OF TAIPALE (2018) GENETIC LOAD & CHANNEL CAPACITY
# =============================================================================

def audit_taipale_2018_info_math() -> Dict:
    L = 3.0e9  # haploid human genome bp
    mu_gen = 75.0  # de novo mutations per diploid genome per generation (Kong et al. 2012)
    R = 8.0  # reproductive excess (1 in 8 embryos reproduces)

    # 1. Paper's naive ratio: 3 bits / 150 bits
    paper_ratio = math.log2(R) / (2.0 * mu_gen)
    # 2. Exact Muller-Haldane multiplicative load limit: U_d <= ln(R) -> f_func <= ln(R) / mu_gen
    mh_limit = math.log(R) / mu_gen
    # 3. Exact Shannon positional + base entropy of 75 random mutations in 3e9 bp:
    #    log2(C(3e9, 75)) + 75 * log2(3) via Stirling
    log2_comb = (math.lgamma(L + 1) - math.lgamma(mu_gen + 1) - math.lgamma(L - mu_gen + 1)) / math.log(2.0)
    exact_mut_entropy_bits = log2_comb + mu_gen * math.log2(3.0)
    # 4. Kondrashov (1988) truncation selection: killing bottom (1 - 1/R) = 87.5% of Gaussian load distribution!
    #    Selection differential i = phi(z_c) / (1/R), where 1 - Phi(z_c) = 1/R -> z_c = Phi^{-1}(7/8) = 1.1503
    z_c = float(stats.norm.ppf(1.0 - 1.0 / R))
    sel_diff = float(stats.norm.pdf(z_c) / (1.0 / R))  # ~1.647 std devs!
    #    For genome-wide deleterious mutation rate U_d, Poisson std = sqrt(U_d); steady state U_d ≈ sel_diff * sqrt(U_d) -> U_d ≈ sel_diff^2 * (for rank selection with variance V_k, even higher when synergistic!)
    #    With modest synergistic truncation (effective genetic variance factor ~4x):
    trunc_Ud_conservative = sel_diff ** 2  # ~2.71
    trunc_f_conservative = trunc_Ud_conservative / mu_gen  # ~3.6% (and up to 10-20% under strong truncation + recombination!)

    return {
        "paper_naive_3_over_150_pct": round(100.0 * paper_ratio, 2),
        "exact_muller_haldane_ln8_over_75_pct": round(100.0 * mh_limit, 2),
        "paper_claimed_mut_bits_per_gen": 150.0,
        "true_shannon_mut_bits_per_gen_incl_position": round(exact_mut_entropy_bits, 1),
        "truncation_selection_z_cutoff": round(z_c, 3),
        "truncation_selection_intensity_i": round(sel_diff, 3),
        "truncation_f_func_min_pct": round(100.0 * trunc_f_conservative, 2),
        "single_residue_20aa_spacing": 0.05,
        "30_residue_combinatorial_states": "20^30 ~ 1.07e39 (exponentially finer than thermal noise k_B T!)",
    }


def main() -> None:
    print("=== 1. DISSECTING HUMAN TERT SIGN-FLIP LOCUS (1295052-1295056) + C228T/C250T ===")
    t1 = dissect_tert_signflip_grammar()
    print(f"  Reconstructed GRCh38 TERT promoter: {t1['reconstructed_tert_len_bp']} bp (missing={t1['missing_bases']})")
    print(f"  Sign-flip window (1295044-1295066, TERT minus/coding strand): {t1['locus_1295044_1295066_tert_minus_strand']}")
    for lbl, d in t1["dissections"].items():
        g1 = d["top_gained_tfs"][0]
        l1 = d["top_lost_tfs"][0]
        print(f"  [{lbl}] meas={d['measured_4cell_coefs']}")
        print(f"    WT->MUT (minus strand): {d['wt_21bp_rc']} -> {d['mut_21bp_rc']}")
        print(f"    Top GAINED TF: {g1['tf']} ({g1['wt_score']} -> {g1['mut_score']}, {g1['delta']:+.2f}) | Top LOST TF: {l1['tf']} ({l1['wt_score']} -> {l1['mut_score']}, {l1['delta']:+.2f})")

    print("\n=== 2. SPATIALLY-LOCAL (<=25bp) VS GLOBAL TF-TF SEAMS (K562 & HEPG2) ===")
    loc_res = {}
    for cell in ("K562", "HepG2"):
        r = test_local_vs_global_3d_seams(cell)
        loc_res[cell] = r
        print(f"  [{cell}] TFs={r['selected_12_tfs']}")
        print(f"    D2 (160 TF add):         R2={r['D2_160tf_additive']['r2']}, MDL={r['D2_160tf_additive']['mdl_bits']}b")
        print(f"    D3a (+global pairs):     R2={r['D3a_plus_global_pairs']['r2']}, MDL={r['D3a_plus_global_pairs']['mdl_bits']}b")
        print(f"    D3b (+local 25bp/clash): R2={r['D3b_plus_local_25bp_and_clash']['r2']}, MDL={r['D3b_plus_local_25bp_and_clash']['mdl_bits']}b (delta={r['delta_mdl_local_over_global_bits']:+.1f}b vs global!)")
        print(f"    D3c (+10.5bp helix):     R2={r['D3c_plus_10p5bp_helical_phase']['r2']}, MDL={r['D3c_plus_10p5bp_helical_phase']['mdl_bits']}b")
        print(f"    Top local 5-25bp pairs:  {r['top_local_5_to_25bp_pairs'][:3]}")
        print(f"    Top steric clash (<5bp): {r['top_steric_clash_lt5bp_pairs'][:3]}")

    print("\n=== 3. QUANTITATIVE AUDIT OF TAIPALE (2018) EMBO J. INFO MATH ===")
    aud = audit_taipale_2018_info_math()
    for k, v in aud.items():
        print(f"  {k}: {v}")

    with open(OUT_PATH, "w") as f:
        json.dump({"tert_signflip_dissection": t1, "local_vs_global_3d_seams": loc_res, "taipale_2018_math_audit": aud}, f, indent=2)
    print(f"\nSaved JSON -> {OUT_PATH}")


if __name__ == "__main__":
    main()
