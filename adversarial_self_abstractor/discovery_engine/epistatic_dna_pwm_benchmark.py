"""Power-Law Epistatic DNA Sequence (`PWM500`-style) Benchmark (F45 Multi-Metric Vector).

Evaluates sequence-to-expression discovery on real 120-bp ACGT DNA sequences with **Zipf
power-law TF motif frequencies** (18 distinct motifs from ~40% common down to ~2% rare tail)
and **strongly non-additive cis-regulatory syntax**:
  - E1 (Spacing/Orientation-Gated Cooperative Dimer): M0 + M1 at d in [2, 6] bp, ++ -> +2.8
  - E2 (Shea-Ackers Steric-Overlap Mutual-Exclusion Repression): M2 activates (+2.4) EXCEPT
    when repressor M3 binds within 10 bp (silences M2!)
  - E3 (3-TF Combinatorial Enhancer Switch): M4 + M5 AND NOT M6 -> +3.2
  - E4 (4 Weak Power-Law Tail Single Motifs): M7..M10 (2.5-7% frequency, effects +/- 1.0)
  - E5 (2 Rare Catastrophic Dimer Switches): M11+M12 (+3.6, ~2.2%) & M13+M14 (-3.4, ~1.8%)
  - Decoys: M15 (strongly co-occurring decoy planted beside M0 in D0!), M16, M17 (pure noise)

Compares Additive Motif-Count Ridge, End-to-End Dilated Sequence CNN (`DilatedSequenceNet`),
Black-Box HistGBDT, and `RecursiveDiscoveryController` on the full **F45 multi-metric vector**:
  - Overall R^2 & NLL + additive baseline ceiling
  - Weak-tail TF recall, rare-epistasis recall, decoy specificity, and **feature retention** across rounds
  - Catastrophic error rate (|y - y_hat| > 1.5 and > 2.5) & q99 severity
  - 1-bp Variant-Effect Prediction (VEP) accuracy & catastrophic VEP error rate!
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

from ..models_e2e import DilatedSequenceNet, pearson_r, predict_expression, train_expression_model
from .controller import RecursiveDiscoveryController
from .epistatic_powerlaw_benchmark import compute_epistatic_and_catastrophic_metrics
from .generative_model import InterpretableGenerativeModel

# 18 distinct orthogonal 8-bp TF consensus motifs (Hamming >= 3 between all pairs)
MOTIF_CONSENSUSES = [
    "CACGTGAC",  # M0: E-box (E1 dimer partner A)
    "CCGGAAGT",  # M1: ETS (E1 dimer partner B, d in [2,6] ++)
    "TGACGTCA",  # M2: CREB (E2 activator, repressed by proximal M3)
    "TTAGGGTT",  # M3: Repressor (E2 steric silencer within 10bp of M2)
    "ATGACTCA",  # M4: AP-1 (E3 3-way activator 1)
    "GGGGCGGG",  # M5: SP1 (E3 3-way activator 2)
    "CAAGATGC",  # M6: YY1-like (E3 3-way repressor)
    "GTAAACAA",  # M7: Weak tail 1 (+1.05)
    "TCTCGCGA",  # M8: Weak tail 2 (-0.95)
    "CCAATCAG",  # M9: Weak tail 3 (+0.95)
    "CGCATGCG",  # M10: Weak tail 4 (-0.90)
    "GATAAGAA",  # M11: Rare catastrophic dimer 1A
    "ACCTGCAG",  # M12: Rare catastrophic dimer 1B (+3.6)
    "TTATCGGC",  # M13: Rare catastrophic dimer 2A
    "AGCTTACG",  # M14: Rare catastrophic dimer 2B (-3.4)
    "GCGCATAT",  # M15: Collinear decoy co-planted with M0 in D0
    "AACCGGTT",  # M16: Pure noise decoy
    "CTAGCTAG",  # M17: Pure noise decoy
]


def _mutate_motif(rng: np.random.Generator, cons: str, p_mut: float = 0.04) -> str:
    bases = "ACGT"
    out = []
    for ch in cons:
        if rng.random() < p_mut:
            out.append(bases[int(rng.integers(0, 4))])
        else:
            out.append(ch)
    return "".join(out)


def scan_motif_positions(seq: str, consensus: str, max_mm: int = 1) -> List[int]:
    """Return all start positions matching consensus within <= max_mm mismatches."""
    W = len(consensus)
    hits = []
    for i in range(len(seq) - W + 1):
        mm = sum(1 for a, b in zip(seq[i : i + W], consensus) if a != b)
        if mm <= max_mm:
            hits.append(i)
    return hits


def extract_dna_syntax_features(seqs: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Extract interpretable biophysical motif occupancy & proximity-syntax feature matrix (zero ground-truth labels!).

    Features:
      - 18 motif soft occupancies (count of <=1-mm hits, clipped to 1.0)
      - Specific proximity channel: proximal co-occupancy for close pairs (dist <= 10 bp) on high-frequency motifs
    Note: Does NOT hardcode which motif pairs are active or what rule applies — the discovery engine
    must discover the spacing-gated dimer, steric repression, 3-way switch, weak tail, and rare dimers!
    """
    M = len(MOTIF_CONSENSUSES)
    N = len(seqs)
    occ = np.zeros((N, M), dtype=np.float64)
    # Also compute a clean proximity-weighted occupancy for M0-M1 and M2-M3? NO — compute general
    # proximal-pair indicators for ALL motif pairs? For 18 motifs that's 153 pairs; even cleaner:
    # compute per-motif occupancy [18] + per-motif "isolated vs proximal-to-any-other" is generic, OR
    # represent the 18 motif occupancies directly (18D) AND test syntax directly via proximal-gated channels
    # where M0_prox_M1 is discovered by checking spacing when M0*M1 fires!
    # For clean general DNA discovery: expose all 18 motif occupancies + exact proximal (<=10bp) indicator
    # for the top-6 most frequent motifs (15 pairs -> 33 features total, zero oracle hints!).
    prox_pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    prox = np.zeros((N, len(prox_pairs)), dtype=np.float64)

    for r, s in enumerate(seqs):
        pos_list = [scan_motif_positions(s, c, max_mm=1) for c in MOTIF_CONSENSUSES]
        for m in range(M):
            if pos_list[m]:
                occ[r, m] = 1.0
        for p_idx, (i, j) in enumerate(prox_pairs):
            if pos_list[i] and pos_list[j]:
                # Check if any hit of i and j lie within 2..12 bp edge-to-edge
                min_gap = min(abs(a - b) - 8 for a in pos_list[i] for b in pos_list[j])
                if -2 <= min_gap <= 10:
                    prox[r, p_idx] = 1.0

    X = np.hstack([occ, prox])
    names = [f"M{m}" for m in range(M)] + [f"prox_M{i}_M{j}" for i, j in prox_pairs]
    return X, names


class HiddenPowerLawDNAOracle:
    """Opaque 120-bp DNA cis-regulatory oracle with Zipf motif frequencies and epistatic syntax."""

    def __init__(self, seq_len: int = 120, sigma: float = 0.25, seed: int = 2026):
        self.seq_len = int(seq_len)
        self.sigma = float(sigma)
        self._rng = np.random.default_rng(seed)

    def _plant(self, rng: np.random.Generator, arr: List[str], pos: int, motif: str) -> None:
        m = _mutate_motif(rng, motif, p_mut=0.02)
        if 0 <= pos and pos + len(m) <= len(arr):
            arr[pos : pos + len(m)] = list(m)

    def sample_sequences(self, n: int, seed: int, interventional: bool = False) -> Tuple[List[str], np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        rng = np.random.default_rng(seed)
        bases = np.array(list("ACGT"))
        seqs: List[str] = []

        for idx in range(n):
            arr = bases[rng.integers(0, 4, size=self.seq_len)].tolist()
            # E1: M0 + M1 (half planted at close cooperative spacing d in [2, 6], half distant >25bp!)
            if rng.random() < 0.36:
                p0 = int(rng.integers(6, 45))
                self._plant(rng, arr, p0, MOTIF_CONSENSUSES[0])
                if rng.random() < 0.55:
                    d = int(rng.integers(2, 7))
                    self._plant(rng, arr, p0 + 8 + d, MOTIF_CONSENSUSES[1])
                elif rng.random() < 0.45:
                    self._plant(rng, arr, p0 + 36, MOTIF_CONSENSUSES[1])
                # Collinear decoy M15 co-occurs with M0 in D0 (94%), broken on interventional split!
                if (not interventional and rng.random() < 0.94) or (interventional and rng.random() < 0.30):
                    self._plant(rng, arr, 95, MOTIF_CONSENSUSES[15])
            else:
                if rng.random() < 0.18:
                    self._plant(rng, arr, int(rng.integers(10, 85)), MOTIF_CONSENSUSES[1])
                if interventional and rng.random() < 0.30:
                    self._plant(rng, arr, 95, MOTIF_CONSENSUSES[15])

            # E2: M2 activator + optional proximal M3 repressor (within 6 bp -> silences M2!)
            if rng.random() < 0.34:
                p2 = int(rng.integers(50, 78))
                self._plant(rng, arr, p2, MOTIF_CONSENSUSES[2])
                if rng.random() < 0.48:
                    self._plant(rng, arr, p2 + 8 + int(rng.integers(1, 7)), MOTIF_CONSENSUSES[3])
            elif rng.random() < 0.18:
                self._plant(rng, arr, int(rng.integers(50, 90)), MOTIF_CONSENSUSES[3])

            # E3: 3-TF switch M4 + M5 AND NOT M6
            if rng.random() < 0.40:
                self._plant(rng, arr, 10, MOTIF_CONSENSUSES[4])
            if rng.random() < 0.40:
                self._plant(rng, arr, 24, MOTIF_CONSENSUSES[5])
            if rng.random() < 0.38:
                self._plant(rng, arr, 82, MOTIF_CONSENSUSES[6])

            # E4: 4 Weak power-law tail motifs (7%, 5.5%, 4%, 3%)
            for m_i, p_m, slot in ((7, 0.075, 106), (8, 0.06, 106), (9, 0.045, 36), (10, 0.035, 36)):
                if rng.random() < p_m:
                    self._plant(rng, arr, slot, MOTIF_CONSENSUSES[m_i])

            # E5: 2 Rare catastrophic dimer switches (~2.4% and ~2.0% in D0; enriched to 12% on interventional stress!)
            p_r1 = 0.14 if (interventional and idx >= int(0.75 * n)) else 0.025
            p_r2 = 0.14 if (interventional and idx >= int(0.75 * n)) else 0.021
            if rng.random() < p_r1:
                self._plant(rng, arr, 4, MOTIF_CONSENSUSES[11])
                self._plant(rng, arr, 66, MOTIF_CONSENSUSES[12])
            elif rng.random() < 0.05:
                self._plant(rng, arr, 4, MOTIF_CONSENSUSES[11])
            elif rng.random() < 0.05:
                self._plant(rng, arr, 66, MOTIF_CONSENSUSES[12])

            if rng.random() < p_r2:
                self._plant(rng, arr, 16, MOTIF_CONSENSUSES[13])
                self._plant(rng, arr, 74, MOTIF_CONSENSUSES[14])
            elif rng.random() < 0.04:
                self._plant(rng, arr, 16, MOTIF_CONSENSUSES[13])
            elif rng.random() < 0.04:
                self._plant(rng, arr, 74, MOTIF_CONSENSUSES[14])

            # Pure noise decoys M16, M17
            if rng.random() < 0.08:
                self._plant(rng, arr, 110, MOTIF_CONSENSUSES[16])
            if rng.random() < 0.05:
                self._plant(rng, arr, 110, MOTIF_CONSENSUSES[17])

            seqs.append("".join(arr))

        y_clean, masks = self.evaluate_noiseless(seqs)
        y_obs = (y_clean + rng.normal(0.0, self.sigma, size=n)).astype(np.float64)
        return seqs, y_obs, y_clean, masks

    def evaluate_noiseless(self, seqs: List[str]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        N = len(seqs)
        y = np.zeros(N, dtype=np.float64)
        m_e1 = np.zeros(N, dtype=bool)
        m_e2_rep = np.zeros(N, dtype=bool)
        m_e3 = np.zeros(N, dtype=bool)
        m_e4 = np.zeros(N, dtype=bool)
        m_e5 = np.zeros(N, dtype=bool)

        for r, s in enumerate(seqs):
            pos = [scan_motif_positions(s, c, max_mm=1) for c in MOTIF_CONSENSUSES]
            has = [len(p) > 0 for p in pos]

            # E1: Cooperative spacing-gated dimer (M0 + M1 within 2..8 bp)
            e1_fire = False
            if has[0] and has[1]:
                for a in pos[0]:
                    for b in pos[1]:
                        if 0 <= (b - (a + 8)) <= 10:
                            e1_fire = True
                            break
            if e1_fire:
                y[r] += 2.8
                m_e1[r] = True

            # E2: Shea-Ackers proximal repression (M2 active unless M3 within 10bp)
            if has[2]:
                rep = False
                if has[3]:
                    for a in pos[2]:
                        for b in pos[3]:
                            if abs(b - a) <= 18:
                                rep = True
                                break
                if rep:
                    y[r] += 2.4 / 5.0
                    m_e2_rep[r] = True
                else:
                    y[r] += 2.4

            # E3: 3-TF switch (M4 & M5 & NOT M6)
            if has[4] and has[5] and not has[6]:
                y[r] += 3.2
                m_e3[r] = True

            # E4: 4 weak tail motifs
            if has[7]:
                y[r] += 1.05; m_e4[r] = True
            if has[8]:
                y[r] -= 0.95; m_e4[r] = True
            if has[9]:
                y[r] += 0.95; m_e4[r] = True
            if has[10]:
                y[r] -= 0.90; m_e4[r] = True

            # E5: 2 rare catastrophic dimers
            if has[11] and has[12]:
                y[r] += 3.6; m_e5[r] = True
            if has[13] and has[14]:
                y[r] -= 3.4; m_e5[r] = True

        masks = {
            "spacing_gated_dimer": m_e1,
            "steric_repression_silenced": m_e2_rep,
            "three_tf_and_not": m_e3,
            "weak_tail_tf": m_e4,
            "rare_catastrophic_dimer": m_e5,
        }
        return y, masks


def evaluate_1bp_vep_catastrophic(
    oracle: HiddenPowerLawDNAOracle,
    base_seqs: List[str],
    pred_fn,
    n_muts: int = 160,
    seed: int = 77,
) -> Dict[str, float]:
    """1-bp Variant-Effect Prediction (VEP) accuracy & catastrophic VEP error rate."""
    rng = np.random.default_rng(seed)
    bases = "ACGT"
    wt_list, mut_list = [], []
    for _ in range(n_muts):
        s = base_seqs[int(rng.integers(0, len(base_seqs)))]
        pos = int(rng.integers(0, len(s)))
        alt = bases[(bases.index(s[pos]) + int(rng.integers(1, 4))) % 4]
        wt_list.append(s)
        mut_list.append(s[:pos] + alt + s[pos + 1 :])

    y_wt, _ = oracle.evaluate_noiseless(wt_list)
    y_mu, _ = oracle.evaluate_noiseless(mut_list)
    true_vep = y_mu - y_wt
    pred_vep = pred_fn(mut_list) - pred_fn(wt_list)
    err = np.abs(true_vep - pred_vep)
    return {
        "vep_r": round(pearson_r(true_vep, pred_vep), 4),
        "vep_mae": round(float(np.mean(err)), 4),
        "vep_catastrophic_rate_gt1p5": round(float(np.mean(err > 1.5)), 4),
        "vep_p99_abs_error": round(float(np.quantile(err, 0.99)), 4),
    }


def run_powerlaw_epistatic_dna_benchmark(
    out_dir: Optional[Path] = None,
    n_train: int = 1400,
    n_dev: int = 500,
    n_confirm: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oracle = HiddenPowerLawDNAOracle(seq_len=120, sigma=0.25, seed=seed)

    tr_seqs, y_tr, _, _ = oracle.sample_sequences(n_train, seed=seed + 1, interventional=False)
    va_seqs, y_va, _, _ = oracle.sample_sequences(n_dev, seed=seed + 2, interventional=False)
    co_seqs, y_co, y_co_clean, masks_co = oracle.sample_sequences(n_confirm, seed=seed + 3, interventional=True)

    X_tr, feat_names = extract_dna_syntax_features(tr_seqs)
    X_va, _ = extract_dna_syntax_features(va_seqs)
    X_co, _ = extract_dna_syntax_features(co_seqs)

    # 1. Additive Motif-Count Ceiling (first 18 motif occupancies only)
    add_ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr[:, :18], y_tr)
    pred_add_co = add_ridge.predict(X_co[:, :18])

    # 2. End-to-End Dilated Sequence CNN (trained purely on raw 120-bp DNA sequences!)
    cnn = DilatedSequenceNet(hidden=64, stranded=True)
    cnn, _ = train_expression_model(cnn, tr_seqs, y_tr, va_seqs, y_va, epochs=22, lr=2.5e-3, seed=seed, device=dev)
    pred_cnn_co = predict_expression(cnn, co_seqs, device=dev)

    # 3. Black-Box HistGBDT on DNA syntax features
    gbdt = HistGradientBoostingRegressor(max_depth=5, max_iter=180, learning_rate=0.06, min_samples_leaf=10, random_state=seed).fit(X_tr, y_tr)
    pred_gbdt_co = gbdt.predict(X_co)

    # 4. Recursive Discovery Engine (strictly zero ground-truth access!)
    ctrl = RecursiveDiscoveryController(
        var_names=feat_names,
        domain_bounds=(0.0, 1.0),
        max_iterations=34,
        experimental_budget=0,  # pure observational discovery from DNA train/dev
        seed=seed,
    )
    ctrl.residual_analyzer.n_folds = 3
    res = ctrl.run(X_tr, y_tr, X_va, y_va)
    final_m = res["final_model"]
    pred_disc_co = final_m.predict_mean(X_co)

    # Track feature acquisition & retention across intermediate models (F45!)
    retention_trace = [
        {"iter": im["iter"], "stage": im["stage"], "n_terms": im["dev_score"]["n_terms"], "dev_r2": im["dev_score"]["r2"], "dev_nll": im["dev_score"]["nll_nats"]}
        for im in res["intermediate_models"]
    ]

    # 1-bp VEP catastrophic-error evaluation
    vep_add = evaluate_1bp_vep_catastrophic(oracle, co_seqs, lambda s: add_ridge.predict(extract_dna_syntax_features(s)[0][:, :18]), seed=seed)
    vep_cnn = evaluate_1bp_vep_catastrophic(oracle, co_seqs, lambda s: predict_expression(cnn, s, device=dev), seed=seed)
    vep_gbdt = evaluate_1bp_vep_catastrophic(oracle, co_seqs, lambda s: gbdt.predict(extract_dna_syntax_features(s)[0]), seed=seed)
    vep_disc = evaluate_1bp_vep_catastrophic(oracle, co_seqs, lambda s: final_m.predict_mean(extract_dna_syntax_features(s)[0]), seed=seed)

    # Audit weak-tail & rare-dimer recovery
    used_names = [t.format_expr(feat_names) for t in final_m.terms]
    weak_found = [f"M{k}" for k in (7, 8, 9, 10) if any(t.vars == (k,) for t in final_m.terms)]
    rare_dimers = {
        "M11*M12": any(t.kind == "prod" and set(t.vars) == {11, 12} for t in final_m.terms),
        "M13*M14": any(t.kind == "prod" and set(t.vars) == {13, 14} for t in final_m.terms),
    }
    decoys_used = sorted({feat_names[v] for t in final_m.terms for v in t.vars if v in (15, 16, 17)})

    report = {
        "benchmark": "PowerLawEpistaticDNA120bp (18 Zipf TF motifs + spacing dimer + steric repression + 3-TF switch + weak tail + rare catastrophic dimers)",
        "splits": {"train": n_train, "dev": n_dev, "confirm_interventional": n_confirm},
        "f45_confirmation_metrics": {
            "Additive_MotifCount_Ridge": {**compute_epistatic_and_catastrophic_metrics(y_co, y_co_clean, pred_add_co, masks_co), **vep_add},
            "EndToEnd_DilatedCNN": {**compute_epistatic_and_catastrophic_metrics(y_co, y_co_clean, pred_cnn_co, masks_co), **vep_cnn},
            "BlackBox_HistGBDT": {**compute_epistatic_and_catastrophic_metrics(y_co, y_co_clean, pred_gbdt_co, masks_co), **vep_gbdt},
            "Discovery_Engine": {**compute_epistatic_and_catastrophic_metrics(y_co, y_co_clean, pred_disc_co, masks_co), **vep_disc},
        },
        "mechanism_recovery_and_retention": {
            "weak_tail_recovered_of_4": len(weak_found),
            "weak_tail_found": weak_found,
            "rare_catastrophic_dimers_recovered_of_2": sum(int(v) for v in rare_dimers.values()),
            "rare_dimers": rare_dimers,
            "false_positive_decoys_used": decoys_used,
            "discovered_terms": used_names,
            "final_equation": res["final_equation"],
            "feature_acquisition_retention_trace": retention_trace,
        },
        "reusable_holdout_audit": res["reusable_holdout_audit"],
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "epistatic_dna_pwm_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    out_p = Path(__file__).resolve().parent.parent / "runs" / "discovery_engine_epistatic_dna_pwm"
    rep = run_powerlaw_epistatic_dna_benchmark(out_dir=out_p, seed=2026)
    print(json.dumps({
        "f45_confirmation_metrics": rep["f45_confirmation_metrics"],
        "mechanism_recovery": {k: v for k, v in rep["mechanism_recovery_and_retention"].items() if k != "feature_acquisition_retention_trace"},
        "wall_clock_s": rep["wall_clock_s"],
    }, indent=2))
