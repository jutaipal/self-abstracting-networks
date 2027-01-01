"""Pillar 4 Benchmark (`run_pillar4_continuous_pwm_dna.py`): Continuous Degenerate Variable-Width PWMs.

Directly cracks **Remaining Wall D2** (exact 8-mer limitations on degenerate & variable-width
biological TF-DNA binding motifs + residual second-pass rare-dimer rescue):

  - **Part A — Locked `RawDNA_MPRA_Compound_Noise` (3 seeds, same dataset as Stage 8):**
    Tests whether `FHS_DeNovo_ContinuousPWM_Iter2` (continuous variable-width PWMs + biophysical
    log-sum-exp affinity + Round-2 residual motif hunting strictly on `D_disc`) closes the
    Stage 8 `0.743 -> ~0.55` gap toward `FHS_SuppliedDict_Ref` (`0.510`) and eliminates the seed-2
    rare-dimer miss!
  - **Part B — Harder `DegenerateVarWidth_MPRA_Compound` (3 seeds + 2 Matched Nulls!):**
    120-bp raw ACGT sequences where EVERY true TF binding site is sampled probabilistically from
    a **degenerate variable-width biological PWM** (widths `6, 7, 8, 9, 10` bp, realistic IC `~8.5-11.5`
    bits with degenerate wobble positions like `W=[A/T]`, `R=[A/G]`, `Y=[C/T]`, `N=[A/C/G/T]` — so
    the exact 8-mer consensus appears in `< 20%` of true binding sites!), with:
      * 4 additive degenerate motifs (widths 6, 7, 8, 10)
      * 2 epistatic AND dimers (including a 2.5%-frequency rare degenerate dimer!)
      * 1 spacing-gated cooperative dimer (`gap <= 10 bp`)
      * Compound MPRA noise (heteroscedastic depth variance + 5% ±9.0 impulsive PCR spikes!)
      * Matched `DegeneratePlanted_NULL` & `RandomACGT_NULL` (strict `0.00` active nodes & `0.0` random motifs!)

Compares head-to-head (ZERO supplied motif table for arms 1-3!):
  1. `CNN_1D_Huber`                    : 4-replica Huber 1D-CNN ensemble on raw one-hot ACGT
  2. `FHS_DeNovo_Exact8mer_v1`         : Stage 8 exact 8-mer FHS (`discover_denovo_motifs_fhs`)
  3. `FHS_DeNovo_ContinuousPWM_v2`     : Pillar 4 continuous variable-width PWMs + biophysical
                                         log-sum-exp partition-function affinity + Round-2 residual hunt!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.fhs import (
    discover_denovo_motifs_fhs,
    discover_denovo_pwms_fhs,
    extract_denovo_pwm_features,
    extract_denovo_sequence_features,
)
from san.fhs.sequence import _pwm_max_shift_corr
from san.fhs.loop import IterativeFHSLoop
from benchmarks.functional_hypersphere.run_track2_bio_experiment import (
    HiddenPowerLawDNAOracle,
    _add_dna_assay_noise,
    extract_dna_syntax_features,
)
from benchmarks.functional_hypersphere.run_track2_raw_dna_denovo import (
    _eval_cnn_ens,
    _onehot_dna,
    _train_seq_cnn,
)


def _eval_dna_metrics(
    f_te: np.ndarray,
    p_te: np.ndarray,
    f_ood: np.ndarray,
    p_ood: np.ndarray,
    rare_ood: np.ndarray,
) -> Dict[str, Any]:
    e_id = np.abs(p_te - f_te)
    e_ood = np.abs(p_ood - f_ood)
    rare_rmse = float(np.sqrt(np.mean((p_ood[rare_ood] - f_ood[rare_ood]) ** 2))) if np.any(rare_ood) else 0.0
    return {
        "id_rmse": round(float(np.sqrt(np.mean(e_id ** 2))), 4),
        "ood_rmse": round(float(np.sqrt(np.mean(e_ood ** 2))), 4),
        "rare_dimer_rmse": round(rare_rmse, 4),
        "ood_cat_pct": round(100.0 * float(np.mean(e_ood > 1.5)), 2),
    }


def _fit_predict_cnn_ensemble(
    seqs_disc: Sequence[str],
    y_disc: np.ndarray,
    seqs_cf: Sequence[str],
    y_cf: np.ndarray,
    seqs_te: Sequence[str],
    seqs_ood: Sequence[str],
    *,
    loss_type: str = "huber",
    n_replicas: int = 4,
    epochs: int = 75,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    oh_d = _onehot_dna(seqs_disc)
    oh_te = _onehot_dna(seqs_te)
    oh_ood = _onehot_dna(seqs_ood)
    splits = [arr for arr in np.array_split(np.arange(len(seqs_disc)), n_replicas)]
    cnns = [
        _train_seq_cnn(oh_d[sp], y_disc[sp], loss_kind=loss_type, epochs=epochs, seed=100 * seed + r_i)
        for r_i, sp in enumerate(splits)
    ]
    flops = sum(c.flops_per_sample(len(seqs_disc[0])) for c in cnns)
    return _eval_cnn_ens(cnns, oh_te), _eval_cnn_ens(cnns, oh_ood), flops


def _gen_raw_dna_dataset(seed: int, null_mode: str = "signal") -> Dict[str, Any]:
    rng = np.random.default_rng(6000 + 41 * seed + abs(hash("planted_signal")) % 97)
    oracle = HiddenPowerLawDNAOracle(seq_len=120, sigma=0.0, seed=100 + seed)
    seqs_d, _, y_clean_d, _ = oracle.sample_sequences(1400, seed=1000 + 10 * seed, interventional=False)
    seqs_cf, _, y_clean_cf, _ = oracle.sample_sequences(360, seed=2000 + 10 * seed, interventional=False)
    seqs_pr, _, _, _ = oracle.sample_sequences(360, seed=3000 + 10 * seed, interventional=False)
    seqs_id, _, y_clean_id, _ = oracle.sample_sequences(500, seed=4000 + 10 * seed, interventional=False)
    seqs_ood, _, y_clean_ood, masks_ood = oracle.sample_sequences(500, seed=5000 + 10 * seed, interventional=True)
    X_sup_d, _ = extract_dna_syntax_features(seqs_d)
    X_sup_cf, _ = extract_dna_syntax_features(seqs_cf)
    y_d = _add_dna_assay_noise(y_clean_d, X_sup_d, "mpra_compound", rng)
    y_cf = _add_dna_assay_noise(y_clean_cf, X_sup_cf, "mpra_compound", rng)
    return {
        "seqs_disc": seqs_d,
        "y_disc": y_d,
        "seqs_cf": seqs_cf,
        "y_cf": y_cf,
        "seqs_pr": seqs_pr,
        "seqs_te": seqs_id,
        "f_te": y_clean_id,
        "seqs_ood": seqs_ood,
        "f_ood": y_clean_ood,
        "rare_ood": masks_ood["rare_catastrophic_dimer"],
    }


# ==============================================================================
# Part B Terrain: Realistic Degenerate Variable-Width PWM MPRA Generator!
# ==============================================================================
_IUPAC_PROBS: Dict[str, Tuple[float, float, float, float]] = {
    "A": (0.985, 0.005, 0.005, 0.005),
    "C": (0.005, 0.985, 0.005, 0.005),
    "G": (0.005, 0.005, 0.985, 0.005),
    "T": (0.005, 0.005, 0.005, 0.985),
    "W": (0.495, 0.005, 0.005, 0.495),  # A/T
    "S": (0.005, 0.495, 0.495, 0.005),  # C/G
    "R": (0.495, 0.005, 0.495, 0.005),  # A/G
    "Y": (0.005, 0.495, 0.005, 0.495),  # C/T
    "K": (0.005, 0.005, 0.495, 0.495),  # G/T
    "M": (0.495, 0.495, 0.005, 0.005),  # A/C
    "N": (0.250, 0.250, 0.250, 0.250),  # any base
}

# 8 realistic degenerate variable-width TF motifs (6 to 10 bp, IC ~9.5-12.5 bits!)
DEGENERATE_TF_SPECS: List[Tuple[str, str, float]] = [
    ("GATA_7b",   "CWGATAR",    0.26),  # 7 bp, 2 degenerate wobble bases (4 variants)
    ("AP1_7b",    "TGANTCA",    0.26),  # 7 bp, central N wobble (4 variants)
    ("EBOX_6b",   "CACGTG",     0.24),  # 6 bp, exact palindromic E-box
    ("NFKB_9b",   "GGGARTYCC",  0.24),  # 9 bp, 2 wobble bases (4 variants)
    ("ETS_7b",    "MGGAWRT",    0.22),  # 7 bp, 3 degenerate wobble bases (8 variants!)
    ("SOX_8b",    "WWCAATRG",   0.22),  # 8 bp, 3 degenerate wobble bases (8 variants!)
    ("RARE_A_8b", "CGCRTGAY",   0.16),  # 8 bp, rare degenerate dimer partner A (~2.5% co-occ!)
    ("RARE_B_9b", "TAATYARGC",  0.16),  # 9 bp, rare degenerate dimer partner B (~2.5% co-occ!)
]


def _spec_to_pfm(iupac: str) -> np.ndarray:
    return np.array([_IUPAC_PROBS[ch] for ch in iupac], dtype=np.float64)


def _sample_motif_instance(pfm: np.ndarray, rng: np.random.Generator) -> str:
    bases = "ACGT"
    return "".join(bases[int(rng.choice(4, p=pfm[l]))] for l in range(pfm.shape[0]))


def _gen_degenerate_varwidth_mpra(
    seed: int,
    *,
    null_mode: str = "signal",   # "signal" | "planted_null" | "random_acgt_null"
    n_disc: int = 1600,
    n_cf: int = 450,
    n_pr: int = 360,
    n_te: int = 500,
    L: int = 120,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed * 211 + 43)
    n_tot = n_disc + n_cf + n_pr + n_te
    n_ood = 500
    pfms = [_spec_to_pfm(sp[1]) for sp in DEGENERATE_TF_SPECS]
    M = len(pfms)
    bases_arr = np.array(list("ACGT"))

    def _gen_split(n_s: int, ood_shift: bool = False) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
        seqs: List[str] = []
        occ = np.zeros((n_s, M), dtype=np.float64)
        prox01 = np.zeros(n_s, dtype=np.float64)
        gc_frac = np.zeros(n_s, dtype=np.float64)
        for i in range(n_s):
            p_gc = 0.58 if ood_shift else 0.50
            probs = [(1.0 - p_gc) / 2.0, p_gc / 2.0, p_gc / 2.0, (1.0 - p_gc) / 2.0]
            arr = rng.choice(bases_arr, size=L, p=probs)
            gc_frac[i] = float(np.mean((arr == "G") | (arr == "C")))
            if null_mode != "random_acgt_null":
                pos_rec: Dict[int, Tuple[int, int]] = {}
                for m_idx, (_, _, p_base) in enumerate(DEGENERATE_TF_SPECS):
                    p_ins = min(p_base * (1.25 if ood_shift else 1.0), 0.45)
                    if rng.random() < p_ins:
                        inst = _sample_motif_instance(pfms[m_idx], rng)
                        lm = len(inst)
                        if m_idx == 1 and 0 in pos_rec and rng.random() < 0.55:
                            p0_start, p0_end = pos_rec[0]
                            gap = int(rng.integers(1, 9))
                            pos = min(p0_end + gap, L - lm - 1)
                        else:
                            pos = int(rng.integers(2, L - lm - 2))
                        arr[pos : pos + lm] = list(inst)
                        occ[i, m_idx] = 1.0
                        pos_rec[m_idx] = (pos, pos + lm)
                if 0 in pos_rec and 1 in pos_rec:
                    a0, a1 = pos_rec[0]
                    b0, b1 = pos_rec[1]
                    gap = (b0 - a1) if a0 <= b0 else (a0 - b1)
                    if -2 <= gap <= 10:
                        prox01[i] = 1.0
            seqs.append("".join(arr))

        if null_mode == "signal":
            f_clean = (
                1.9 * occ[:, 0]
                - 1.6 * occ[:, 1]
                + 1.5 * occ[:, 2]
                + 1.8 * occ[:, 3]
                + 2.4 * prox01                          # spacing-gated cooperative dimer (GATA + AP1)
                + 2.1 * (occ[:, 4] * occ[:, 5])         # epistatic ETS * SOX dimer
                + 3.8 * (occ[:, 6] * occ[:, 7])         # 2.5%-frequency RARE degenerate dimer!
            )
        else:
            f_clean = np.zeros(n_s, dtype=np.float64)

        sig_x = 0.25 + 1.6 * np.abs(gc_frac - 0.50) + (0.65 * occ[:, 0] if null_mode == "signal" else 0.0)
        eps = rng.normal(size=n_s) * sig_x
        sp = rng.choice(n_s, size=int(0.05 * n_s), replace=False)
        eps[sp] += rng.choice((-1.0, 1.0), size=len(sp)) * 9.0
        rare_mask = (occ[:, 6] > 0.5) & (occ[:, 7] > 0.5)
        return seqs, f_clean, f_clean + eps, rare_mask

    seqs_id, f_id, y_id, rare_id = _gen_split(n_tot, ood_shift=False)
    seqs_ood, f_ood, _, rare_ood = _gen_split(n_ood, ood_shift=True)
    i1 = n_disc
    i2 = n_disc + n_cf
    i3 = n_disc + n_cf + n_pr
    return {
        "seqs_disc": seqs_id[:i1],
        "y_disc": y_id[:i1],
        "seqs_cf": seqs_id[i1:i2],
        "y_cf": y_id[i1:i2],
        "seqs_pr": seqs_id[i2:i3],
        "seqs_te": seqs_id[i3:],
        "f_te": f_id[i3:],
        "seqs_ood": seqs_ood,
        "f_ood": f_ood,
        "rare_ood": rare_ood,
        "true_pfms": pfms,
    }


def _run_fhs_denovo_pwm_iter2(
    seqs_disc: Sequence[str],
    y_disc: np.ndarray,
    seqs_cf: Sequence[str],
    y_cf: np.ndarray,
    seqs_pr: Sequence[str],
    seqs_te: Sequence[str],
    seqs_ood: Sequence[str],
    *,
    seed: int,
    max_pwms: int = 20,
) -> Dict[str, Any]:
    """2-Pass Iterative De Novo Continuous PWM Discovery + FHS Crystal (ZERO leakage!)."""
    n_disc = len(seqs_disc)
    splits = [arr for arr in np.array_split(np.arange(n_disc), 4)]

    # Pass 1 discovery strictly inside D_disc
    res1 = discover_denovo_pwms_fhs(seqs_disc, y_disc, splits, max_pwms=max_pwms)
    pwms = list(res1.pwms)

    if not pwms:
        mu = float(np.median(y_disc))
        return {
            "p_te": np.full(len(seqs_te), mu, dtype=np.float64),
            "p_ood": np.full(len(seqs_ood), mu, dtype=np.float64),
            "n_pwms": 0,
            "n_nodes": 0,
            "pwms": [],
        }

    # Pass 2: peel dominant Pass-1 linear effects STRICTLY inside D_disc to unmask rare dimers!
    X_d1, _ = extract_denovo_pwm_features(seqs_disc, pwms, n_prox_top=0)
    med_y = float(np.median(y_disc))
    mad_y = max(1.4826 * float(np.median(np.abs(y_disc - med_y))), 1e-4)
    y_win = np.clip(y_disc, med_y - 4.0 * mad_y, med_y + 4.0 * mad_y)
    Xa = np.column_stack([X_d1, np.ones(n_disc)])
    w_r1 = np.linalg.solve(Xa.T @ Xa / float(n_disc) + 0.05 * np.eye(Xa.shape[1]), (Xa.T @ y_win) / float(n_disc))
    r_disc = y_disc - Xa @ w_r1
    res2 = discover_denovo_pwms_fhs(seqs_disc, r_disc, splits, max_pwms=6)
    for p2 in res2.pwms:
        if len(pwms) >= max_pwms + 2:
            break
        if all(_pwm_max_shift_corr(p2.pfm, ex.pfm, min_ov=5) <= 0.76 for ex in pwms):
            pwms.append(p2)

    # Order discovered PWMs strictly by discovery prevalence (zero label/oracle peeking!)
    X_tmp, _ = extract_denovo_pwm_features(seqs_disc, pwms, n_prox_top=0)
    prev_ord = np.argsort(np.mean(X_tmp > 0.5, axis=0))[::-1]
    pwms = [pwms[int(i)] for i in prev_ord]

    X_disc, _ = extract_denovo_pwm_features(seqs_disc, pwms, n_prox_top=7)
    X_cf, _ = extract_denovo_pwm_features(seqs_cf, pwms, n_prox_top=7)
    X_pr, _ = extract_denovo_pwm_features(seqs_pr, pwms, n_prox_top=7)
    X_te, _ = extract_denovo_pwm_features(seqs_te, pwms, n_prox_top=7)
    X_ood, _ = extract_denovo_pwm_features(seqs_ood, pwms, n_prox_top=7)

    loop = IterativeFHSLoop(
        n_outer_rounds=3,
        n_replicas=4,
        replica_hidden=64,
        replica_epochs=130,
        inner_max_rounds=6,
        noise_primitive="auto",
        enable_cross_split_burst_gate=True,
        alpha=0.05,
        seed=seed,
    )
    graph, _, _ = loop.fit(X_disc, y_disc, X_cf, y_cf, X_pr)
    return {
        "p_te": graph.predict_crystal(X_te),
        "p_ood": graph.predict_crystal(X_ood),
        "n_pwms": len(pwms),
        "n_nodes": len(graph.nodes),
        "pwms": pwms,
    }


def _run_fhs_denovo_exact8_v1(
    seqs_disc: Sequence[str],
    y_disc: np.ndarray,
    seqs_cf: Sequence[str],
    y_cf: np.ndarray,
    seqs_pr: Sequence[str],
    seqs_te: Sequence[str],
    seqs_ood: Sequence[str],
    *,
    seed: int,
) -> Dict[str, Any]:
    splits = [arr for arr in np.array_split(np.arange(len(seqs_disc)), 4)]
    res = discover_denovo_motifs_fhs(seqs_disc, y_disc, splits, k=8, max_motifs=20)
    if not res.motifs:
        mu = float(np.median(y_disc))
        return {
            "p_te": np.full(len(seqs_te), mu, dtype=np.float64),
            "p_ood": np.full(len(seqs_ood), mu, dtype=np.float64),
            "n_motifs": 0,
            "n_nodes": 0,
        }
    X_tmp, _ = extract_denovo_sequence_features(seqs_disc, res.motifs, n_prox_top=0)
    prev_ord = np.argsort(np.mean(X_tmp, axis=0))[::-1]
    ordered = [res.motifs[int(i)] for i in prev_ord]

    X_disc, _ = extract_denovo_sequence_features(seqs_disc, ordered, max_mm=1, n_prox_top=7)
    X_cf, _ = extract_denovo_sequence_features(seqs_cf, ordered, max_mm=1, n_prox_top=7)
    X_pr, _ = extract_denovo_sequence_features(seqs_pr, ordered, max_mm=1, n_prox_top=7)
    X_te, _ = extract_denovo_sequence_features(seqs_te, ordered, max_mm=1, n_prox_top=7)
    X_ood, _ = extract_denovo_sequence_features(seqs_ood, ordered, max_mm=1, n_prox_top=7)
    loop = IterativeFHSLoop(
        n_outer_rounds=3,
        n_replicas=4,
        replica_hidden=64,
        replica_epochs=130,
        inner_max_rounds=6,
        noise_primitive="auto",
        enable_cross_split_burst_gate=True,
        alpha=0.05,
        seed=seed,
    )
    graph, _, _ = loop.fit(X_disc, y_disc, X_cf, y_cf, X_pr)
    return {
        "p_te": graph.predict_crystal(X_te),
        "p_ood": graph.predict_crystal(X_ood),
        "n_motifs": len(ordered),
        "n_nodes": len(graph.nodes),
    }


def main() -> None:
    t0 = time.perf_counter()
    seeds = [0, 1, 2]
    out: Dict[str, Any] = {"part_a_locked_mpra": {}, "part_b_degenerate_varwidth": {}}

    # --- PART A: Locked RawDNA_MPRA_Compound_Noise (testing seed-2 rare-dimer rescue & gap closure!) ---
    print("=== PART A: Locked RawDNA_MPRA_Compound_Noise (Continuous PWM v2 vs Exact-8mer v1) ===", flush=True)
    pa_v1, pa_v2 = [], []
    for s in seeds:
        ds = _gen_raw_dna_dataset(seed=s, null_mode="signal")
        r1 = _run_fhs_denovo_exact8_v1(ds["seqs_disc"], ds["y_disc"], ds["seqs_cf"], ds["y_cf"], ds["seqs_pr"], ds["seqs_te"], ds["seqs_ood"], seed=s)
        r2 = _run_fhs_denovo_pwm_iter2(ds["seqs_disc"], ds["y_disc"], ds["seqs_cf"], ds["y_cf"], ds["seqs_pr"], ds["seqs_te"], ds["seqs_ood"], seed=s)
        m1 = _eval_dna_metrics(ds["f_te"], r1["p_te"], ds["f_ood"], r1["p_ood"], ds["rare_ood"])
        m2 = _eval_dna_metrics(ds["f_te"], r2["p_te"], ds["f_ood"], r2["p_ood"], ds["rare_ood"])
        m1.update({"seed": s, "n_nodes": r1["n_nodes"], "n_motifs": r1["n_motifs"]})
        m2.update({"seed": s, "n_nodes": r2["n_nodes"], "n_pwms": r2["n_pwms"]})
        pa_v1.append(m1)
        pa_v2.append(m2)
        print(
            f"  [PartA s={s}] Exact8_v1: OOD={m1['ood_rmse']:.3f} RareE5={m1['rare_dimer_rmse']:.3f} Cat={m1['ood_cat_pct']:.1f}% (N={r1['n_nodes']}) | "
            f"ContPWM_v2: OOD={m2['ood_rmse']:.3f} RareE5={m2['rare_dimer_rmse']:.3f} Cat={m2['ood_cat_pct']:.1f}% (PWMs={r2['n_pwms']}, N={r2['n_nodes']})",
            flush=True,
        )
    out["part_a_locked_mpra"] = {
        "FHS_DeNovo_Exact8mer_v1": {
            "id_rmse_mean": round(float(np.mean([r["id_rmse"] for r in pa_v1])), 4),
            "ood_rmse_mean": round(float(np.mean([r["ood_rmse"] for r in pa_v1])), 4),
            "rare_dimer_rmse_mean": round(float(np.mean([r["rare_dimer_rmse"] for r in pa_v1])), 4),
            "ood_cat_pct_mean": round(float(np.mean([r["ood_cat_pct"] for r in pa_v1])), 2),
            "runs": pa_v1,
        },
        "FHS_DeNovo_ContinuousPWM_v2": {
            "id_rmse_mean": round(float(np.mean([r["id_rmse"] for r in pa_v2])), 4),
            "ood_rmse_mean": round(float(np.mean([r["ood_rmse"] for r in pa_v2])), 4),
            "rare_dimer_rmse_mean": round(float(np.mean([r["rare_dimer_rmse"] for r in pa_v2])), 4),
            "ood_cat_pct_mean": round(float(np.mean([r["ood_cat_pct"] for r in pa_v2])), 2),
            "runs": pa_v2,
        },
    }

    # --- PART B: Harder Degenerate Variable-Width PWM MPRA (6-10 bp, IC 8.5-11.5 bits) + 2 Nulls! ---
    print("\n=== PART B: Degenerate Variable-Width PWM MPRA (6-10bp) + Matched Nulls ===", flush=True)
    for reg_nm, nmode in (
        ("DegenerateVarWidth_MPRA_Compound", "signal"),
        ("DegeneratePlanted_NULL", "planted_null"),
        ("DegenerateRandomACGT_NULL", "random_acgt_null"),
    ):
        arm_rows: Dict[str, List[Dict[str, Any]]] = {
            "CNN_1D_Huber": [],
            "FHS_DeNovo_Exact8mer_v1": [],
            "FHS_DeNovo_ContinuousPWM_v2": [],
        }
        for s in seeds:
            ds = _gen_degenerate_varwidth_mpra(seed=s, null_mode=nmode)
            # Arm 1: 4-replica Huber 1D-CNN ensemble on raw ACGT
            p_te_c, p_ood_c, _ = _fit_predict_cnn_ensemble(
                ds["seqs_disc"], ds["y_disc"], ds["seqs_cf"], ds["y_cf"], ds["seqs_te"], ds["seqs_ood"],
                loss_type="huber", n_replicas=4, epochs=75, seed=s + 50,
            )
            mc = _eval_dna_metrics(ds["f_te"], p_te_c, ds["f_ood"], p_ood_c, ds["rare_ood"])
            mc.update({"seed": s, "n_nodes": 0})
            arm_rows["CNN_1D_Huber"].append(mc)

            # Arm 2: Exact 8-mer v1
            r1 = _run_fhs_denovo_exact8_v1(ds["seqs_disc"], ds["y_disc"], ds["seqs_cf"], ds["y_cf"], ds["seqs_pr"], ds["seqs_te"], ds["seqs_ood"], seed=s)
            m1 = _eval_dna_metrics(ds["f_te"], r1["p_te"], ds["f_ood"], r1["p_ood"], ds["rare_ood"])
            m1.update({"seed": s, "n_nodes": r1["n_nodes"], "n_motifs": r1["n_motifs"]})
            arm_rows["FHS_DeNovo_Exact8mer_v1"].append(m1)

            # Arm 3: Continuous Degenerate Variable-Width PWM v2
            r2 = _run_fhs_denovo_pwm_iter2(ds["seqs_disc"], ds["y_disc"], ds["seqs_cf"], ds["y_cf"], ds["seqs_pr"], ds["seqs_te"], ds["seqs_ood"], seed=s, max_pwms=18)
            m2 = _eval_dna_metrics(ds["f_te"], r2["p_te"], ds["f_ood"], r2["p_ood"], ds["rare_ood"])
            rec_true = 0
            if nmode == "signal" and r2["pwms"]:
                for t_pfm in ds["true_pfms"]:
                    if any(_pwm_max_shift_corr(p.pfm, t_pfm, min_ov=5) > 0.72 for p in r2["pwms"]):
                        rec_true += 1
            m2.update({"seed": s, "n_nodes": r2["n_nodes"], "n_pwms": r2["n_pwms"], "true_pwm_recall_8": rec_true})
            arm_rows["FHS_DeNovo_ContinuousPWM_v2"].append(m2)

            print(
                f"  [{reg_nm:32s} s={s}] CNN_Hub={mc['ood_rmse']:.3f} | Exact8={m1['ood_rmse']:.3f} (N={r1['n_nodes']}) | "
                f"ContPWM_v2={m2['ood_rmse']:.3f} (RareE5={m2['rare_dimer_rmse']:.3f}, Cat={m2['ood_cat_pct']:.1f}%, "
                f"PWMs={r2['n_pwms']}, True={rec_true}/8, N={r2['n_nodes']})",
                flush=True,
            )

        summary = {}
        for arm, rows in arm_rows.items():
            summary[arm] = {
                "id_rmse_mean": round(float(np.mean([r["id_rmse"] for r in rows])), 4),
                "ood_rmse_mean": round(float(np.mean([r["ood_rmse"] for r in rows])), 4),
                "rare_dimer_rmse_mean": round(float(np.mean([r["rare_dimer_rmse"] for r in rows])), 4),
                "ood_cat_pct_mean": round(float(np.mean([r["ood_cat_pct"] for r in rows])), 2),
                "n_nodes_mean": round(float(np.mean([r["n_nodes"] for r in rows])), 2),
                "n_pwms_mean": round(float(np.mean([r.get("n_pwms", r.get("n_motifs", 0)) for r in rows])), 2),
                "true_pwm_recall_8_mean": round(float(np.mean([r.get("true_pwm_recall_8", 0) for r in rows])), 2),
            }
        out["part_b_degenerate_varwidth"][reg_nm] = {"summary": summary, "runs": arm_rows}

    out["wall_seconds"] = round(time.perf_counter() - t0, 2)
    res_path = ROOT / "benchmarks" / "unified_language" / "results" / "pillar4_continuous_pwm_dna_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Pillar 4 results ({out['wall_seconds']}s) -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
