"""genint-ADMC2 -> Dilated CNN -> Denoised .admc2 (PFMC2 v0.4) recovery pilot.

Tests Jussi Taipale's denoised .admc2 design:
  - Full 16 x (W-1) .adm frame appended to PFMC2 v0.3 (Rows 28-44, format version 0.4),
  - Statistical + effect-size noise filter: non-significant steps replaced by exact mononucleotide
    outer product P_j(a) * P_{j+1}(b) (zero PMI, zero overfitting); significant steps use
    mononucleotide-product Dirichlet shrinkage.

Runs two complementary evaluations:
  1. Finite-sample HT-SELEX count benchmark (N = 150, 400, 1000 sites/motif): compares
     mononucleotide .pfmc2 vs. unfiltered dense .adm vs. denoised .admc2 on held-out log-likelihood
     and active-step sensitivity/specificity.
  2. Full end-to-end genint-ADMC2 -> Black-Box Dilated CNN -> .admc2 recovery:
     - Plants 6 ground-truth adjacent dinucleotide couplings across 4 of the 8 real TFin3D Tier-1
       motifs (leaving 74/80 steps strictly independent mononucleotide, including 4 mono-only TFs),
     - Generates 18,000 + 2,000 + 2,000 sequences with exact Markov ADM sampling + exact 3D
       Boltzmann steric/grazing occupancy,
     - Trains a pure sequence-to-activity CNN (zero motif, dinucleotide, or 3D priors),
     - Recovers Rows 28-44 via adjacent 2-bp double-mutant ISM, compares denoised .admc2 vs.
       mononucleotide .pfmc2 vs. unfiltered dense .adm on held-out 1-bp/2-bp VEP & binding score,
     - Recovers 3D Row 17/24 poses via 2nd-order spacing x orientation epistasis and writes valid
       44-row `.admc2` files (`evidence_flag = 4`) verified with TFin3D's `steric_kernel.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TFIN3D_PFMC2_DIR = Path('/home/antigravity/jutaipal/TFin3D/pfmc2')
if str(TFIN3D_PFMC2_DIR) not in sys.path:
    sys.path.insert(0, str(TFIN3D_PFMC2_DIR))

from admc2 import (  # noqa: E402
    Admc2DinucBlock,
    _sinkhorn_to_marginals,
    _step_mi_bits,
    compute_admc2_pmi_tables,
    fit_denoised_dinuc_from_boltzmann_ism,
    fit_denoised_dinuc_from_counts,
    fit_denoised_dinuc_from_energy_residuals,
    sample_admc2_instance,
    score_windows_admc2,
)
from generate_pfmc2 import _write_pfmc2  # noqa: E402
from steric_envelope import B_RISE, StericEnvelope  # noqa: E402
from steric_kernel import parse_pfmc2_file  # noqa: E402

from genint_pfmc2.genint_pfmc2 import (  # noqa: E402
    BASES,
    MotifModel,
    build_clean_3d_kernels,
    load_panel,
)
from genint_pfmc2.recover_pfmc2 import (  # noqa: E402
    discover_denovo_pfms_from_attributions,
    evaluate_pose_recovery,
    extract_cnn_epistasis_tensor,
    solve_3d_geometry_from_epistasis,
)
from genint_pfmc2.train_cnn import (  # noqa: E402
    RegulatoryDilatedCNN,
    pearson_r,
    predict_batched,
    seqs_to_onehot_tensor,
)


# 6 ground-truth adjacent dinucleotide couplings planted across 4 of the 8 TFin3D motifs;
# all other 74/80 steps (and 4/8 TFs completely) remain strictly independent mononucleotide (MI = 0).
# Each spec: motif_idx -> list of (step_0based, (a1, b1), (a2, b2), coupling_strength)
# where (a1, b1) and (a2, b2) are mutually-compatible favored dinucleotides (like AA/TT or CG/TA)
# and cross pairs (a1, b2), (a2, b1) are strongly disfavored.
PLANTED_DINUC_SPECS: dict[int, list[tuple[int, tuple[int, int], tuple[int, int], float]]] = {
    1: [  # GATA3_ID-3823 (W=11, hidden 3D target)
        (2, (3, 0), (0, 3), 2.8),   # step 3: TA / AT favored vs TT / AA
        (6, (0, 2), (2, 0), 2.8),   # step 7: AG / GA favored vs AA / GG
    ],
    2: [  # FOXC2_ID-0407 (W=11, anchor)
        (3, (0, 0), (3, 3), 2.8),   # step 4: AA / TT favored vs AT / TA (A-tract / T-tract shape kink)
        (7, (0, 1), (1, 0), 2.6),   # step 8: AC / CA favored vs AA / CC
    ],
    3: [  # PBX1_ID-3090 (W=10, hidden 3D target)
        (4, (1, 2), (3, 0), 2.8),   # step 5: CG / TA favored vs CA / TG
    ],
    6: [  # MAFG_ID-3266 (W=10, hidden 3D target)
        (5, (2, 1), (0, 3), 2.8),   # step 6: GC / AT favored vs GT / AC
    ],
}


@dataclass
class Admc2MotifModel:
    base: MotifModel
    mono_counts: np.ndarray     # (4, W)
    mono_probs: np.ndarray      # (4, W)
    dinuc: Admc2DinucBlock
    mono_lo: np.ndarray         # (4, W)
    pmi_lo: np.ndarray          # (16, W-1)
    max_score: float
    threshold: float
    planted_steps: list[int]    # 0-based active steps


def build_admc2_panel(base_models: list[MotifModel], seq_len: int = 80) -> list[Admc2MotifModel]:
    """Build 8-TF ADMC2 ground-truth panel with 6 sparse coupled steps and 74 strictly independent steps."""
    out: list[Admc2MotifModel] = []
    for m_idx, m in enumerate(base_models):
        W = m.record.width
        mp = m.probs.copy()
        # On planted coupled steps, make the two involved bases balanced (~45%/45%) in the mononucleotide
        # marginal so the dinucleotide exclusivity carries high mutual information (~0.45-0.65 bits)
        # while mononucleotide marginals alone look ambiguous!
        specs = PLANTED_DINUC_SPECS.get(m_idx, [])
        for j, (a1, b1), (a2, b2), _ in specs:
            for col, (x1, x2) in ((j, (a1, a2)), (j + 1, (b1, b2))):
                p_col = np.full(4, 0.05, dtype=np.float64)
                p_col[x1] = 0.45
                p_col[x2] = 0.45
                mp[:, col] = p_col

        mono_counts = mp * 1000.0
        mi_arr = np.zeros(W - 1, dtype=np.float64)
        dinuc_tab = np.zeros((16, W - 1), dtype=np.float64)
        spec_map = {s[0]: s for s in specs}

        for j in range(W - 1):
            outer = np.outer(mp[:, j], mp[:, j + 1])
            if j in spec_map:
                _, (a1, b1), (a2, b2), strength = spec_map[j]
                E = np.zeros((4, 4), dtype=np.float64)
                E[a1, b1] = +strength
                E[a2, b2] = +strength
                E[a1, b2] = -strength
                E[a2, b1] = -strength
                joint = _sinkhorn_to_marginals(outer * np.exp(E), mp[:, j], mp[:, j + 1])
                mi_arr[j] = _step_mi_bits(joint)
                dinuc_tab[:, j] = 1000.0 * joint.ravel()
            else:
                mi_arr[j] = 0.0
                dinuc_tab[:, j] = 1000.0 * outer.ravel()

        block = Admc2DinucBlock(mi_bits=mi_arr, dinuc_table=dinuc_tab)
        mono_lo, pmi_lo = compute_admc2_pmi_tables(mono_counts, block, pseudocount=0.25)

        # Compute exact maximum ADM score via dynamic programming over 4 states per column
        dp_sc = mono_lo[:, 0].copy()
        for j in range(W - 1):
            trans = pmi_lo[:, j].reshape(4, 4)
            dp_sc = np.max(dp_sc[:, None] + trans, axis=0) + mono_lo[:, j + 1]
        max_sc = float(np.max(dp_sc))

        out.append(
            Admc2MotifModel(
                base=m,
                mono_counts=mono_counts,
                mono_probs=mp,
                dinuc=block,
                mono_lo=mono_lo,
                pmi_lo=pmi_lo,
                max_score=max_sc,
                threshold=0.60 * max_sc,
                planted_steps=[s[0] for s in specs],
            )
        )

    # Calibrate background thresholds on random 80 bp sequences
    rng = np.random.default_rng(12345)
    bg = rng.integers(0, 4, size=(4000, seq_len), dtype=np.int64)
    for am in out:
        sf = score_windows_admc2(bg, am.mono_lo, am.pmi_lo, reverse_complement=False)
        sr = score_windows_admc2(bg, am.mono_lo, am.pmi_lo, reverse_complement=True)
        seq_max = np.maximum(sf.max(axis=1), sr.max(axis=1))
        bg_q = float(np.percentile(seq_max, 98.5))
        am.threshold = float(min(max(bg_q, 0.50 * am.max_score), 0.78 * am.max_score))
    return out


def score_sequences_admc2_3d(
    seqs_idx: np.ndarray,
    admc_models: list[Admc2MotifModel],
    clash_kernel: np.ndarray,
    grazing_kernel: np.ndarray,
    j_clash: float = 12.0,
    j_coop: float = 1.6,
    coop_readout: float = 0.55,
    beta_aff: float = 1.25,
    min_aff: float = 0.03,
    max_exact_sites: int = 10,
) -> np.ndarray:
    """Exact ADM binding affinity + 3D Boltzmann microstate occupancy readout."""
    N = seqs_idx.shape[0]
    M = len(admc_models)
    max_dp = (clash_kernel.shape[2] - 1) // 2
    active: list[list[tuple[int, int, float]]] = [[] for _ in range(N)]

    for m_idx, am in enumerate(admc_models):
        scale = 4.5 / max(1.0, (am.max_score - am.threshold))
        for strand in (0, 1):
            sc = score_windows_admc2(seqs_idx, am.mono_lo, am.pmi_lo, reverse_complement=(strand == 1))
            z = beta_aff * scale * (sc - am.threshold) - 1.5
            aff = np.exp(np.clip(z, -12.0, 6.0))
            c = strand * M + m_idx
            rows, cols = np.where(aff >= min_aff)
            for n_i, p_i in zip(rows.tolist(), cols.tolist()):
                active[n_i].append((c, p_i, float(aff[n_i, p_i])))

    bit_tables = {}
    for k in range(1, max_exact_sites + 1):
        states = np.arange(1 << k, dtype=np.int32)[:, None]
        bit_tables[k] = ((states >> np.arange(k, dtype=np.int32)[None, :]) & 1).astype(np.float64)

    y = np.zeros(N, dtype=np.float32)
    for i in range(N):
        sites = active[i]
        if not sites:
            continue
        if len(sites) > max_exact_sites:
            sites = sorted(sites, key=lambda t: t[2], reverse=True)[:max_exact_sites]
        K = len(sites)
        chans = [s[0] for s in sites]
        poss = [s[1] for s in sites]
        ln_a = np.array([math.log(max(s[2], 1e-12)) for s in sites], dtype=np.float64)
        C_mat = np.zeros((K, K), dtype=np.float64)
        G_mat = np.zeros((K, K), dtype=np.float64)
        for u in range(K):
            for v in range(u + 1, K):
                dp = poss[v] - poss[u]
                if -max_dp <= dp <= max_dp:
                    C_mat[u, v] = float(clash_kernel[chans[u], chans[v], dp + max_dp])
                    G_mat[u, v] = float(grazing_kernel[chans[u], chans[v], dp + max_dp])
        bits = bit_tables[K]
        pair_J = -j_clash * C_mat + j_coop * G_mat
        log_w = bits @ ln_a + np.sum((bits @ pair_J) * bits, axis=1)
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        ps = w / np.sum(w)
        val = float(np.sum(ps @ bits))
        if np.any(G_mat > 0.0):
            pair_g = np.sum((bits @ G_mat) * bits, axis=1)
            val += coop_readout * float(np.dot(ps, pair_g))
        y[i] = float(val)
    return y


def _best_admc2_consensus(am: Admc2MotifModel) -> np.ndarray:
    """Viterbi exact highest-scoring consensus sequence under the ADM model."""
    W = am.mono_lo.shape[1]
    dp = np.zeros((4, W), dtype=np.float64)
    back = np.zeros((4, W), dtype=np.int64)
    dp[:, 0] = am.mono_lo[:, 0]
    for j in range(1, W):
        trans = am.pmi_lo[:, j - 1].reshape(4, 4)
        cand = dp[:, j - 1][:, None] + trans
        back[:, j] = np.argmax(cand, axis=0)
        dp[:, j] = np.max(cand, axis=0) + am.mono_lo[:, j]
    seq = np.zeros(W, dtype=np.int64)
    seq[W - 1] = int(np.argmax(dp[:, W - 1]))
    for j in range(W - 2, -1, -1):
        seq[j] = back[seq[j + 1], j + 1]
    return seq


def generate_admc2_dataset(
    admc_models: list[Admc2MotifModel],
    clash_kernel: np.ndarray,
    grazing_kernel: np.ndarray,
    n_seqs: int = 16000,
    seq_len: int = 80,
    noise_std: float = 0.02,
    seed: int = 42,
) -> dict:
    """Generate genint-ADMC2 sequences using exact Markov ADM planting + occasional forbidden-dinuc counterexamples."""
    rng = np.random.default_rng(seed)
    M = len(admc_models)
    seqs = rng.integers(0, 4, size=(n_seqs, seq_len), dtype=np.int64)
    annotations: list[list[tuple[int, int, int]]] = []

    def _draw_site(am: Admc2MotifModel, strand: int) -> np.ndarray:
        # 80% valid Markov ADM sample; 20% independent mononucleotide sample (so the CNN sees
        # forbidden cross-dinucleotides like AT/TA on coupled steps and learns their low activity!)
        if rng.random() < 0.80:
            s = sample_admc2_instance(am.mono_probs, am.dinuc, rng, sharpen=1.85)
        else:
            s = sample_admc2_instance(am.mono_probs, None, rng, sharpen=1.85)
        return (3 - s[::-1]) if strand == 1 else s

    for i in range(n_seqs):
        r = rng.random()
        ann: list[tuple[int, int, int]] = []
        if r < 0.08:
            pass
        elif r < 0.34:
            m1 = int(rng.integers(0, M))
            s1 = int(rng.integers(0, 2))
            w1 = admc_models[m1].base.record.width
            p1 = int(rng.integers(4, seq_len - w1 - 4))
            seqs[i, p1:p1 + w1] = _draw_site(admc_models[m1], s1)
            ann.append((m1, p1, s1))
        elif r < 0.88:
            m1 = int(rng.integers(0, M))
            m2 = int(rng.integers(0, M))
            s1 = int(rng.integers(0, 2))
            s2 = int(rng.integers(0, 2))
            w1, w2 = admc_models[m1].base.record.width, admc_models[m2].base.record.width
            gap = int(rng.integers(0, 12)) if (r < 0.78) else int(rng.integers(16, 28))
            dp = (w1 + gap) if (rng.random() < 0.5) else -(w2 + gap)
            p1_lo = max(3, 3 - dp)
            p1_hi = min(seq_len - w1 - 3, seq_len - w2 - 3 - dp)
            if p1_hi <= p1_lo:
                p1 = max(3, min(seq_len - w1 - 3, seq_len // 2 - w1 // 2))
                p2 = max(3, min(seq_len - w2 - 3, p1 + dp))
            else:
                p1 = int(rng.integers(p1_lo, p1_hi + 1))
                p2 = p1 + dp
            seqs[i, p1:p1 + w1] = _draw_site(admc_models[m1], s1)
            seqs[i, p2:p2 + w2] = _draw_site(admc_models[m2], s2)
            ann.extend([(m1, p1, s1), (m2, p2, s2)])
        else:
            ms = [int(rng.integers(0, M)) for _ in range(3)]
            ss = [int(rng.integers(0, 2)) for _ in range(3)]
            w0, w1, w2 = [admc_models[m].base.record.width for m in ms]
            p0 = int(rng.integers(5, 22))
            p1 = min(seq_len - w1 - w2 - 6, p0 + w0 + int(rng.integers(0, 8)))
            p2 = min(seq_len - w2 - 3, p1 + w1 + int(rng.integers(3, 14)))
            for m_k, p_k, s_k in zip(ms, (p0, p1, p2), ss):
                w_k = admc_models[m_k].base.record.width
                seqs[i, p_k:p_k + w_k] = _draw_site(admc_models[m_k], s_k)
                ann.append((m_k, p_k, s_k))
        annotations.append(ann)

    y_clean = score_sequences_admc2_3d(seqs, admc_models, clash_kernel, grazing_kernel)
    y = (y_clean + rng.normal(0.0, noise_std, size=n_seqs)).astype(np.float32) if noise_std > 0 else y_clean.copy()
    return dict(seqs=seqs, y=y, y_clean=y_clean, annotations=annotations)


def run_finite_sample_count_overfitting_benchmark(admc_models: list[Admc2MotifModel]) -> dict:
    """Benchmark 1: Finite-sample HT-SELEX count fitting (mono .pfmc2 vs. dense .adm vs. denoised .admc2)."""
    results = {}
    for N_train in (150, 400, 1000):
        rng = np.random.default_rng(1000 + N_train)
        ll_mono, ll_dense, ll_denoised = [], [], []
        tp, fp, tn, fn = 0, 0, 0, 0
        for am in admc_models:
            W = am.mono_probs.shape[1]
            # Sample independent train & held-out test motif instances from exact ground-truth Markov ADM
            tr = np.array([sample_admc2_instance(am.mono_probs, am.dinuc, rng) for _ in range(N_train)])
            te = np.array([sample_admc2_instance(am.mono_probs, am.dinuc, rng) for _ in range(2000)])

            mono_c = np.zeros((4, W), dtype=np.float64)
            for j in range(W):
                for b in range(4):
                    mono_c[b, j] = np.sum(tr[:, j] == b)
            raw_d = np.zeros((16, W - 1), dtype=np.float64)
            for j in range(W - 1):
                di = tr[:, j] * 4 + tr[:, j + 1]
                for k in range(16):
                    raw_d[k, j] = np.sum(di == k)

            blk_denoised, _ = fit_denoised_dinuc_from_counts(mono_c, raw_d, fdr_alpha=1e-3, min_mi_bits=0.04, prior_alpha=15.0)
            blk_dense, _ = fit_denoised_dinuc_from_counts(mono_c, raw_d, unfiltered=True)

            true_act = set(am.planted_steps)
            for j in range(W - 1):
                pred_act = bool(blk_denoised.active_steps[j])
                if j in true_act and pred_act: tp += 1
                elif j in true_act and not pred_act: fn += 1
                elif j not in true_act and pred_act: fp += 1
                else: tn += 1

            # Evaluate held-out log2-likelihood per motif sequence (bits, higher is better)
            def _mean_ll(dinuc_blk):
                m_lo, p_lo = compute_admc2_pmi_tables(mono_c, dinuc_blk, pseudocount=0.5)
                # log2 P(S) = score_logodds + W * log2(0.25)
                sc = score_windows_admc2(te, m_lo, p_lo)[:, 0] - 2.0 * W
                return float(np.mean(sc))

            ll_mono.append(_mean_ll(None))
            ll_dense.append(_mean_ll(blk_dense))
            ll_denoised.append(_mean_ll(blk_denoised))

        results[f'N={N_train}'] = dict(
            n_train_sites=N_train,
            true_coupled_steps=tp + fn,
            true_indep_steps=tn + fp,
            step_tp=tp, step_fp=fp, step_tn=tn, step_fn=fn,
            step_sensitivity=round(tp / max(1, tp + fn), 4),
            step_specificity=round(tn / max(1, tn + fp), 4),
            mean_test_ll_mono_bits=round(float(np.mean(ll_mono)), 4),
            mean_test_ll_dense_adm_bits=round(float(np.mean(ll_dense)), 4),
            mean_test_ll_denoised_admc2_bits=round(float(np.mean(ll_denoised)), 4),
            gain_denoised_over_mono_bits=round(float(np.mean(ll_denoised) - np.mean(ll_mono)), 4),
            gain_denoised_over_dense_bits=round(float(np.mean(ll_denoised) - np.mean(ll_dense)), 4),
        )
    return results


def recover_dinuc_from_cnn_2bp_ism(
    net: RegulatoryDilatedCNN,
    admc_models: list[Admc2MotifModel],
    seq_len: int = 80,
    n_bg: int = 16,
    seed: int = 4040,
    ism_mode: str = 'boltzmann',
) -> dict:
    """Recover Rows 28-44 dinucleotides strictly from a trained CNN via adjacent 2-bp double-mutant ISM.

    `ism_mode='boltzmann'` uses ProBound-style additive-plus-dinucleotide free-energy modeling through
    the saturating Boltzmann occupancy link (`fit_denoised_dinuc_from_boltzmann_ism`, Rube et al. 2022)
    to eliminate sigmoid-saturation false positives; `ism_mode='raw'` computes raw occupancy residuals.
    """
    net.eval()
    rng = np.random.default_rng(seed)
    bg_cand = rng.integers(0, 4, size=(n_bg * 8, seq_len), dtype=np.int64)
    bg_y = predict_batched(net, bg_cand)
    keep = np.argsort(np.abs(bg_y))[:n_bg]
    bgs = bg_cand[keep]
    y0_bg = float(np.mean(bg_y[keep]))

    denoised_blocks: list[Admc2DinucBlock] = []
    dense_blocks: list[Admc2DinucBlock] = []
    step_rows = []
    tp, fp, tn, fn = 0, 0, 0, 0

    for m_idx, am in enumerate(admc_models):
        W = am.mono_probs.shape[1]
        cons = _best_admc2_consensus(am)
        p0 = seq_len // 2 - W // 2

        # Build all 16 * (W - 1) double-mutant queries across n_bg backgrounds in one batched forward pass
        seq_list = []
        for j in range(W - 1):
            for a in range(4):
                for b in range(4):
                    arr = bgs.copy()
                    arr[:, p0:p0 + W] = cons[None, :]
                    arr[:, p0 + j] = a
                    arr[:, p0 + j + 1] = b
                    seq_list.append(arr)
        all_q = np.concatenate(seq_list, axis=0)
        preds = predict_batched(net, all_q, batch_size=1024).reshape(W - 1, 4, 4, n_bg)

        if ism_mode == 'boltzmann':
            blk_den, diag_den = fit_denoised_dinuc_from_boltzmann_ism(
                am.mono_probs, preds, y0=y0_bg,
                beta_scale=1.5, l2_mono=1e-3, l2_dinuc=1e-2,
                min_occ_resid=0.06, z_min=4.0, min_mi_bits=0.05, prior_alpha=15.0,
            )
            blk_raw, _ = fit_denoised_dinuc_from_boltzmann_ism(
                am.mono_probs, preds, y0=y0_bg,
                beta_scale=1.5, l2_mono=1e-3, l2_dinuc=1e-2, unfiltered=True,
            )
            eff_key = 'max_occ_resid'
        else:
            dd_mean = np.zeros((16, W - 1), dtype=np.float64)
            dd_se = np.zeros((16, W - 1), dtype=np.float64)
            for j in range(W - 1):
                a0, b0 = int(cons[j]), int(cons[j + 1])
                y_j = preds[j]
                dd_bg = y_j - y_j[:, b0:b0 + 1, :] - y_j[a0:a0 + 1, :, :] + y_j[a0:a0 + 1, b0:b0 + 1, :]
                dd_mean[:, j] = dd_bg.mean(axis=2).ravel()
                dd_se[:, j] = (dd_bg.std(axis=2, ddof=1) / math.sqrt(n_bg)).ravel()
            blk_den, diag_den = fit_denoised_dinuc_from_energy_residuals(
                am.mono_probs, dd_mean, dd_se=dd_se,
                beta_scale=5.5, z_min=4.0, min_mi_bits=0.05, min_max_dd=0.12, prior_alpha=15.0,
            )
            blk_raw, _ = fit_denoised_dinuc_from_energy_residuals(
                am.mono_probs, dd_mean, dd_se=dd_se, beta_scale=5.5, unfiltered=True,
            )
            eff_key = 'max_abs_dd'

        denoised_blocks.append(blk_den)
        dense_blocks.append(blk_raw)

        true_act = set(am.planted_steps)
        for j in range(W - 1):
            pred_act = bool(blk_den.active_steps[j])
            is_true = (j in true_act)
            if is_true and pred_act: tp += 1
            elif is_true and not pred_act: fn += 1
            elif (not is_true) and pred_act: fp += 1
            else: tn += 1
            step_rows.append(
                dict(
                    tf=am.base.record.name,
                    step_1based=j + 1,
                    is_true_coupled=is_true,
                    true_mi_bits=round(float(am.dinuc.mi_bits[j]), 4),
                    cnn_raw_mi_bits=round(float(diag_den['raw_mi_bits'][j]), 4),
                    cnn_denoised_mi_bits=round(float(blk_den.mi_bits[j]), 4),
                    cnn_max_dd=round(float(diag_den[eff_key][j]), 4),
                    cnn_max_z=round(float(diag_den['max_z'][j]), 2),
                    pred_active=pred_act,
                )
            )

    # Step detection AUROC using cnn_raw_mi_bits
    pos_s = np.array([r['cnn_raw_mi_bits'] for r in step_rows if r['is_true_coupled']])
    neg_s = np.array([r['cnn_raw_mi_bits'] for r in step_rows if not r['is_true_coupled']])
    step_auroc = float(np.mean((pos_s[:, None] > neg_s[None, :]) + 0.5 * (pos_s[:, None] == neg_s[None, :])))

    # Held-out 2-bp coupled-step & single-site scoring comparison: mono .pfmc2 vs. unfiltered dense .adm vs. denoised .admc2
    rng_eval = np.random.default_rng(9090)
    corrs_mono, corrs_dense, corrs_denoised = [], [], []
    corrs_mono_indep, corrs_dense_indep, corrs_denoised_indep = [], [], []
    for m_idx, am in enumerate(admc_models):
        W = am.mono_probs.shape[1]
        # Draw 400 diverse single-motif instances (mix of Markov-valid + independent mono + 1-2bp mutants)
        insts = []
        for k in range(400):
            s = sample_admc2_instance(am.mono_probs, am.dinuc if (k % 2 == 0) else None, rng_eval, sharpen=1.4)
            if k % 3 == 0:
                pos_m = int(rng_eval.integers(0, W))
                s[pos_m] = int(rng_eval.integers(0, 4))
            insts.append(s)
        arr = np.asarray(insts, dtype=np.int64)
        sc_true = score_windows_admc2(arr, am.mono_lo, am.pmi_lo)[:, 0]

        m_lo_0, p_lo_0 = compute_admc2_pmi_tables(am.mono_counts, None)
        m_lo_d, p_lo_d = compute_admc2_pmi_tables(am.mono_counts, dense_blocks[m_idx])
        m_lo_n, p_lo_n = compute_admc2_pmi_tables(am.mono_counts, denoised_blocks[m_idx])

        r0 = pearson_r(sc_true, score_windows_admc2(arr, m_lo_0, p_lo_0)[:, 0])
        rd = pearson_r(sc_true, score_windows_admc2(arr, m_lo_d, p_lo_d)[:, 0])
        rn = pearson_r(sc_true, score_windows_admc2(arr, m_lo_n, p_lo_n)[:, 0])
        if am.planted_steps:
            corrs_mono.append(r0); corrs_dense.append(rd); corrs_denoised.append(rn)
        else:
            corrs_mono_indep.append(r0); corrs_dense_indep.append(rd); corrs_denoised_indep.append(rn)

    return dict(
        step_detection=dict(
            n_total_steps=len(step_rows),
            n_true_coupled=tp + fn,
            n_true_indep=tn + fp,
            tp=tp, fp=fp, tn=tn, fn=fn,
            sensitivity=round(tp / max(1, tp + fn), 4),
            specificity=round(tn / max(1, tn + fp), 4),
            step_auroc=round(step_auroc, 4),
        ),
        heldout_scoring_r=dict(
            coupled_tfs_mono_pfmc2=round(float(np.mean(corrs_mono)), 4),
            coupled_tfs_dense_adm=round(float(np.mean(corrs_dense)), 4),
            coupled_tfs_denoised_admc2=round(float(np.mean(corrs_denoised)), 4),
            mono_only_tfs_mono_pfmc2=round(float(np.mean(corrs_mono_indep)), 4),
            mono_only_tfs_dense_adm=round(float(np.mean(corrs_dense_indep)), 4),
            mono_only_tfs_denoised_admc2=round(float(np.mean(corrs_denoised_indep)), 4),
        ),
        denoised_blocks=denoised_blocks,
        step_rows=step_rows,
    )


def run_pilot(
    out_dir: Path | str = 'genint_pfmc2/runs/pilot_admc2',
    n_train: int = 16000,
    epochs: int = 22,
    channels: int = 48,
    seed: int = 42,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    base_models = load_panel()
    admc_models = build_admc2_panel(base_models, seq_len=80)
    ker = build_clean_3d_kernels(base_models, max_dp=24, rg_scale=1.50)

    print("=== Part 1: Finite-sample HT-SELEX count overfitting benchmark ===")
    count_bench = run_finite_sample_count_overfitting_benchmark(admc_models)
    for k, v in count_bench.items():
        print(f"  {k}: sens={v['step_sensitivity']:.2f} spec={v['step_specificity']:.3f} | LL mono={v['mean_test_ll_mono_bits']:.3f} dense={v['mean_test_ll_dense_adm_bits']:.3f} denoised={v['mean_test_ll_denoised_admc2_bits']:.3f} (gain vs mono={v['gain_denoised_over_mono_bits']:+.3f}, vs dense={v['gain_denoised_over_dense_bits']:+.3f})")

    print("\n=== Part 2: genint-ADMC2 -> Black-Box CNN -> Denoised .admc2 Recovery ===")
    t0 = time.time()
    train_ds = generate_admc2_dataset(admc_models, ker['clash'], ker['grazing'], n_seqs=n_train, noise_std=0.02, seed=seed + 101)
    val_ds = generate_admc2_dataset(admc_models, ker['clash'], ker['grazing'], n_seqs=2000, noise_std=0.0, seed=seed + 202)
    test_ds = generate_admc2_dataset(admc_models, ker['clash'], ker['grazing'], n_seqs=2000, noise_std=0.0, seed=seed + 303)
    print(f"  Generated {n_train}+2000+2000 ADMC2 sequences in {time.time()-t0:.1f}s")

    net = RegulatoryDilatedCNN(channels=channels, stem_kernel=15, dropout=0.05)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    x_tr = seqs_to_onehot_tensor(train_ds['seqs'])
    y_tr = torch.from_numpy(train_ds['y'])
    x_va = seqs_to_onehot_tensor(val_ds['seqs'])
    y_va = val_ds['y_clean']

    best_mse, best_state = float('inf'), None
    t_tr = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, 128):
            idx = perm[i:i + 128]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(net(x_tr[idx]), y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vp = np.concatenate([net(x_va[i:i + 512]).cpu().numpy() for i in range(0, len(y_va), 512)])
        vmse = float(np.mean((vp - y_va) ** 2))
        if vmse < best_mse:
            best_mse = vmse
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep in (1, 6, 12, 18, epochs):
            print(f"  [admc2 CNN] ep {ep:2d}/{epochs} | val_mse={vmse:.4f} | val_r={pearson_r(y_va, vp):.4f} | {time.time()-t_tr:.1f}s")

    net.load_state_dict(best_state)
    test_pred = predict_batched(net, test_ds['seqs'])
    test_r = pearson_r(test_ds['y_clean'], test_pred)
    test_r2 = float(1.0 - np.mean((test_pred - test_ds['y_clean']) ** 2) / np.var(test_ds['y_clean']))
    print(f"  [admc2 CNN] DONE test_r={test_r:.4f} test_r2={test_r2:.4f} ({time.time()-t_tr:.1f}s)")

    # Recover dinucleotides via 2-bp double-mutant ISM
    dinuc_rec = recover_dinuc_from_cnn_2bp_ism(net, admc_models, seq_len=80)
    print(f"  [2-bp ISM dinuc recovery] {dinuc_rec['step_detection']}")
    print(f"  [Held-out scoring r]      {dinuc_rec['heldout_scoring_r']}")

    # Recover 3D Row 17/24 poses using 2nd-order spacing x orientation epistasis with Viterbi ADM consensuses
    viterbi_probs = []
    for am in admc_models:
        c = _best_admc2_consensus(am)
        vp = np.full((4, len(c)), 0.02, dtype=np.float64)
        vp[c, np.arange(len(c))] = 0.94
        viterbi_probs.append(vp)
    epi = extract_cnn_epistasis_tensor(net, viterbi_probs, seq_len=80)
    anchors_50 = {
        i: dict(pfm_position=m.record.pfm_position, phi_deg=m.record.phi_deg, r_A=m.record.r_A, rg_A=m.rg_A)
        for i, m in enumerate(base_models) if m.role == 'anchor'
    }
    hidden_50 = [i for i, m in enumerate(base_models) if m.role == 'hidden']
    inv_3d = solve_3d_geometry_from_epistasis(epi, anchors_50, known_rg_scale=1.50)
    eval_3d = evaluate_pose_recovery(base_models, inv_3d['poses'], hidden_50)
    print(f"  [3D pose recovery] fit_r={inv_3d['fit_r']:.4f} | {eval_3d['summary']}")

    # Serialize all 8 complete 44-row .admc2 (PFMC2 v0.4) files and verify round-trip parse!
    admc_dir = out_path / 'recovered_admc2'
    admc_dir.mkdir(parents=True, exist_ok=True)
    n_parsed = 0
    for i, am in enumerate(admc_models):
        W = am.mono_probs.shape[1]
        pose = inv_3d['poses'][i]
        pos_val, phi_val, r_val, rg_val = pose['pfm_position'], pose['phi_deg'], pose['r_A'], pose['rg_A']
        geom = dict(pfm_position=pos_val, phi=phi_val, r=r_val, z=(pos_val - 1.0) * B_RISE)
        half_z = 0.85 * rg_val / B_RISE
        phi_half = min(180.0, math.degrees(math.asin(min(1.0, 0.85 * rg_val / max(r_val, 1.0)))))
        env = StericEnvelope(0, rg_val, 1.45 * rg_val, pos_val - half_z, pos_val + half_z, max(0.0, r_val - 0.85 * rg_val), r_val + 0.85 * rg_val, phi_half)
        fp = admc_dir / f"{am.base.record.name}_recovered.admc2"
        _write_pfmc2(
            fp, am.mono_counts.tolist(), [['ND'] * W for _ in range(12)], geom,
            dict(study='CNN_recovered_ADMC2', motif_ID=am.base.record.name),
            'ND', 'ND', 'CNN_2bp_ISM\t0.1.0', 0, 'ND', 'ND', 'ND', 0,
            1 if pose['is_anchor'] else 4, 1, 0 if pose['is_anchor'] else 1,
            geom_prog_line='genint_admc2_inverse\t0.1.0',
            steric_envelope=env, groove_occlusion=None,
            admc2_dinuc=dinuc_rec['denoised_blocks'][i],
        )
        rec = parse_pfmc2_file(fp)
        assert rec.format_version == '0.4' and rec.dinuc is not None and rec.envelope is not None
        n_parsed += 1

    summary = dict(
        finite_sample_count_benchmark=count_bench,
        cnn_training=dict(n_train=n_train, epochs=epochs, test_r=round(test_r, 4), test_r2=round(test_r2, 4), train_sec=round(time.time() - t_tr, 1)),
        cnn_dinuc_recovery=dict(
            step_detection=dinuc_rec['step_detection'],
            heldout_scoring_r=dinuc_rec['heldout_scoring_r'],
            coupled_steps_detail=[r for r in dinuc_rec['step_rows'] if r['is_true_coupled'] or r['pred_active']],
        ),
        cnn_3d_pose_recovery=dict(
            identifiable=inv_3d['identifiable'],
            fit_r=round(float(inv_3d['fit_r']), 4),
            summary=eval_3d['summary'],
            per_tf=eval_3d['per_tf'],
        ),
        n_44row_admc2_files_verified=n_parsed,
    )
    (out_path / 'admc2_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f"  Verified {n_parsed}/8 44-row .admc2 files cleanly parsed by TFin3D steric_kernel.py!")
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='genint_pfmc2/runs/pilot_admc2')
    ap.add_argument('--n-train', type=int, default=16000)
    ap.add_argument('--epochs', type=int, default=22)
    args = ap.parse_args()
    run_pilot(out_dir=args.out, n_train=args.n_train, epochs=args.epochs)
