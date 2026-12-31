"""Track 2 Biological & Real-Assay Validation for Functional Hypersphere Subtraction.

Fulfills `AGENTS.md` mandatory Track 2 evaluation alongside Track 1 synthetic regimes:

  Track 2A — Epistatic 120-bp DNA Sequence-to-Expression (`PWM500`-style):
    Uses `HiddenPowerLawDNAOracle` (18 orthogonal 8-bp TF motifs, spacing-gated dimer E1,
    Shea-Ackers steric repression E2, 3-TF combinatorial switch E3, weak power-law tail E4,
    rare catastrophic dimers E5, and collinear decoy M15 broken on interventional OOD test!).
    Evaluates under BOTH standard Gaussian assay noise AND realistic MPRA compound sequencing
    noise (heteroscedastic depth variance + 5% PCR/barcode impulsive spikes), plus a matched
    pure-noise DNA null control!
    Disclosure: All compared models receive the exact same 33 motif-occupancy & generic
    proximity features extracted from raw 120-bp ACGT sequences (supplied motif dictionary;
    tests de novo cis-regulatory syntax discovery & noise-primitive adaptation).

  Track 2B — Real Experimental Molecular Solubility (`esol_delaney.csv`, 1,128 real molecules):
    Zero synthetic noise! Tests FHS + adaptive noise primitives on genuine laboratory
    measurements across both 5-fold CV and Molecular-Weight OOD extrapolation (strictly
    excluding Delaney's precomputed ESOL prediction column to prevent leakage).
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from adversarial_self_abstractor.discovery_engine.epistatic_dna_pwm_benchmark import (
    HiddenPowerLawDNAOracle,
    extract_dna_syntax_features,
)
from san.fhs.graph import BidirectionalFHSResidual
from san.fhs.loop import IterativeFHSLoop, _InjectedReplicaMLP, _train_replica
from san.fhs.noise_primitives import proper_nll_with_primitive
from san.fhs.operators import _eval_predictor
from san.guards.kraft import kraft_selection_bits


def _attach_gated_neural_residual(
    graph: Any,
    X_disc: np.ndarray,
    y_disc: np.ndarray,
    X_cf: np.ndarray,
    y_cf: np.ndarray,
    noise_diag: Any,
    seed: int = 0,
    hidden_dim: int = 32,
    epochs: int = 120,
) -> Any:
    """Optionally attach a Kraft-MDL-gated BidirectionalFHSResidual to a loop-reconstructed graph."""
    import copy

    g_bi = copy.deepcopy(graph)
    n_tr = len(X_disc)
    rng = np.random.default_rng(seed + 19)
    perm = rng.permutation(n_tr)
    n_sub = max(24, int(round(0.8 * n_tr)))
    i_nt, i_ns = perm[:n_sub], perm[n_sub:]

    C_tr = g_bi.evaluate_nodes(X_disc) if g_bi.nodes else np.zeros((n_tr, 0), dtype=np.float64)
    r_tr = y_disc - g_bi.predict_crystal(X_disc)
    # Clip extreme spikes strictly on discovery residual if robust/compound noise diagnosed
    prim = noise_diag.chosen_primitive if noise_diag is not None else "gaussian_l2"
    if prim in ("student_t_robust", "compound_hetero_t"):
        med = float(np.median(r_tr))
        mad = max(1.4826 * float(np.median(np.abs(r_tr - med))), 0.25)
        r_tr_fit = np.clip(r_tr, med - 4.0 * mad, med + 4.0 * mad)
    else:
        r_tr_fit = r_tr

    nr = BidirectionalFHSResidual(
        d_in=X_disc.shape[1],
        n_crystal=C_tr.shape[1],
        hidden_dim=hidden_dim,
        seed=seed + 7,
    )
    nr.fit(X_disc[i_nt], C_tr[i_nt], r_tr_fit[i_nt], X_disc[i_ns], C_tr[i_ns], r_tr_fit[i_ns], epochs=epochs)

    cf_nll_c = proper_nll_with_primitive(y_cf, g_bi.predict_crystal(X_cf), X_cf, noise_diag)
    C_cf = g_bi.evaluate_nodes(X_cf) if g_bi.nodes else np.zeros((len(X_cf), 0), dtype=np.float64)
    cf_nll_j = proper_nll_with_primitive(y_cf, g_bi.predict_crystal(X_cf) + nr.predict(X_cf, C_cf), X_cf, noise_diag)
    if (cf_nll_c - cf_nll_j) > (kraft_selection_bits(1, 1, 0.05) + 3.0):
        g_bi.neural_residual = nr
    return g_bi


def _add_dna_assay_noise(
    y_clean: np.ndarray,
    X_feat: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(y_clean)
    if mode == "gaussian":
        return y_clean + rng.normal(0.0, 0.50, size=n)
    if mode == "mpra_compound":
        # Library-depth heteroscedasticity driven by GC/motif richness (sum of occupancy features) + 5% PCR spikes!
        # Zero mean everywhere!
        richness = np.sum(X_feat[:, :18], axis=1)
        sig_x = 0.22 + 0.55 * np.maximum(richness - 2.0, 0.0)
        eps = rng.normal(size=n) * sig_x
        n_sp = max(1, int(round(0.05 * n)))
        idx = rng.choice(n, size=n_sp, replace=False)
        eps[idx] += rng.choice((-1.0, 1.0), size=n_sp) * 9.0
        return y_clean + eps
    raise ValueError(f"Unknown DNA noise mode: {mode}")


def run_track2a_dna_pwm(seeds: List[int] = [0, 1, 2]) -> Dict[str, Any]:
    """Run Track 2A: 120-bp Epistatic DNA Sequence-to-Expression under Gaussian & Compound MPRA noise."""
    torch.set_num_threads(1)
    configs = [
        ("DNA_Gaussian_Assay", "gaussian", False),
        ("DNA_MPRA_Compound_Noise", "mpra_compound", False),
        ("DNA_MPRA_Compound_NULL", "mpra_compound", True),
    ]
    out: Dict[str, Any] = {}

    for cname, noise_mode, is_null in configs:
        per_seed_rows: List[Dict[str, Any]] = []
        for seed in seeds:
            t0 = time.perf_counter()
            rng = np.random.default_rng(5000 + 37 * seed + (100 if is_null else 0))
            oracle = HiddenPowerLawDNAOracle(seq_len=120, sigma=0.0, seed=100 + seed)

            seqs_d, _, y_clean_d, _ = oracle.sample_sequences(1400, seed=1000 + 10 * seed, interventional=False)
            seqs_cf, _, y_clean_cf, _ = oracle.sample_sequences(360, seed=2000 + 10 * seed, interventional=False)
            seqs_pr, _, _, _ = oracle.sample_sequences(360, seed=3000 + 10 * seed, interventional=False)
            seqs_id, _, y_clean_id, masks_id = oracle.sample_sequences(500, seed=4000 + 10 * seed, interventional=False)
            seqs_ood, _, y_clean_ood, masks_ood = oracle.sample_sequences(500, seed=5000 + 10 * seed, interventional=True)

            X_d, feat_names = extract_dna_syntax_features(seqs_d)
            X_cf, _ = extract_dna_syntax_features(seqs_cf)
            X_pr, _ = extract_dna_syntax_features(seqs_pr)
            X_id, _ = extract_dna_syntax_features(seqs_id)
            X_ood, _ = extract_dna_syntax_features(seqs_ood)

            if is_null:
                y_clean_d = np.zeros_like(y_clean_d)
                y_clean_cf = np.zeros_like(y_clean_cf)
                y_clean_id = np.zeros_like(y_clean_id)
                y_clean_ood = np.zeros_like(y_clean_ood)

            y_d = _add_dna_assay_noise(y_clean_d, X_d, noise_mode, rng)
            y_cf = _add_dna_assay_noise(y_clean_cf, X_cf, noise_mode, rng)

            def _score_dna(pred_id: np.ndarray, pred_ood: np.ndarray, flops: int, n_nodes: int = 0, active_vars: List[int] = []) -> Dict[str, Any]:
                e_id = np.abs(pred_id - y_clean_id)
                e_ood = np.abs(pred_ood - y_clean_ood)
                m_rare = masks_ood["rare_catastrophic_dimer"]
                rare_rmse = float(np.sqrt(np.mean((pred_ood[m_rare] - y_clean_ood[m_rare]) ** 2))) if np.any(m_rare) else 0.0
                decoy_hits = sum(1 for v in active_vars if v in (15, 16, 17))
                return {
                    "id_rmse": round(float(np.sqrt(np.mean(e_id ** 2))), 4),
                    "ood_rmse": round(float(np.sqrt(np.mean(e_ood ** 2))), 4),
                    "rare_dimer_rmse": round(rare_rmse, 4),
                    "ood_cat_pct": round(100.0 * float(np.mean(e_ood > 1.5)), 2),
                    "n_nodes": int(n_nodes),
                    "decoy_hits": int(decoy_hits),
                    "flops": int(flops),
                }

            arms: Dict[str, Any] = {}

            # 1. Additive Ridge ceiling (mandatory per F45!)
            ridge = RidgeCV(alphas=np.logspace(-2, 3, 15)).fit(np.vstack([X_d, X_cf]), np.concatenate([y_d, y_cf]))
            arms["Additive_Ridge"] = _score_dna(ridge.predict(X_id), ridge.predict(X_ood), flops=2 * X_d.shape[1])

            # 2. 4-replica Neural Ensemble (L2)
            splits4 = [arr for arr in np.array_split(np.arange(len(X_d)), 4)]
            ens = []
            for r_i, sp in enumerate(splits4):
                m = _InjectedReplicaMLP(d_in=X_d.shape[1], hidden=64)
                _train_replica(m, X_d[sp], y_d[sp], epochs=140, lr=6e-3, weight_decay=2e-3, seed=900 * seed + r_i)
                ens.append(m)
            p_id_e = np.mean([_eval_predictor(m, X_id) for m in ens], axis=0)
            p_ood_e = np.mean([_eval_predictor(m, X_ood) for m in ens], axis=0)
            ens_flops = 4 * (2 * X_d.shape[1] * 64 + 2 * 64 * 64 + 2 * 64)
            arms["MLP_Ens_L2"] = _score_dna(p_id_e, p_ood_e, flops=ens_flops)

            # 3. FHS Euclidean Fixed
            loop_eu = IterativeFHSLoop(
                n_outer_rounds=3, n_replicas=4, replica_hidden=64, replica_epochs=140,
                inner_max_rounds=6, noise_primitive="gaussian_l2", alpha=0.05, seed=seed,
            )
            g_eu, _, _ = loop_eu.fit(X_d, y_d, X_cf, y_cf, X_pr)
            arms["FHS_Euclidean_Fixed"] = _score_dna(
                g_eu.predict(X_id), g_eu.predict(X_ood), flops=g_eu.flops_per_sample(),
                n_nodes=len(g_eu.nodes), active_vars=g_eu.active_input_vars(),
            )

            # 4. FHS Adaptive Composable (Crystal)
            loop_au = IterativeFHSLoop(
                n_outer_rounds=3, n_replicas=4, replica_hidden=64, replica_epochs=140,
                inner_max_rounds=6, noise_primitive="auto", alpha=0.05, seed=seed,
            )
            g_au, _, _ = loop_au.fit(X_d, y_d, X_cf, y_cf, X_pr)
            diag_au = loop_au.last_noise_diagnosis
            arms["FHS_Adaptive_Crystal"] = {
                **_score_dna(
                    g_au.predict(X_id), g_au.predict(X_ood), flops=g_au.flops_per_sample(),
                    n_nodes=len(g_au.nodes), active_vars=g_au.active_input_vars(),
                ),
                "diagnosed_primitive": diag_au.chosen_primitive if diag_au is not None else "unknown",
                "nodes": [n.describe() for n in g_au.nodes],
            }

            # 5. FHS Adaptive Composable (BiDir = Crystal + gated BidirectionalFHSResidual)
            g_bi = _attach_gated_neural_residual(g_au, X_d, y_d, X_cf, y_cf, diag_au, seed=seed)
            arms["FHS_Adaptive_BiDir"] = {
                **_score_dna(
                    g_bi.predict(X_id), g_bi.predict(X_ood), flops=g_bi.flops_per_sample(),
                    n_nodes=len(g_bi.nodes), active_vars=g_bi.active_input_vars(),
                ),
                "has_neural": bool(g_bi.neural_residual is not None),
            }

            per_seed_rows.append({"seed": seed, "wall_s": round(time.perf_counter() - t0, 2), "arms": arms})
            print(
                f"[Track2A {cname} s={seed}] diag={arms['FHS_Adaptive_Crystal']['diagnosed_primitive']} "
                f"| OOD RMSE: Ridge={arms['Additive_Ridge']['ood_rmse']:.3f} Ens={arms['MLP_Ens_L2']['ood_rmse']:.3f} "
                f"EU={arms['FHS_Euclidean_Fixed']['ood_rmse']:.3f} AUTO_C={arms['FHS_Adaptive_Crystal']['ood_rmse']:.3f} "
                f"AUTO_Bi={arms['FHS_Adaptive_BiDir']['ood_rmse']:.3f} | nodes={arms['FHS_Adaptive_Crystal']['n_nodes']} "
                f"decoys={arms['FHS_Adaptive_Crystal']['decoy_hits']}",
                flush=True,
            )

        # Aggregate across seeds
        summary: Dict[str, Any] = {}
        for an in ["Additive_Ridge", "MLP_Ens_L2", "FHS_Euclidean_Fixed", "FHS_Adaptive_Crystal", "FHS_Adaptive_BiDir"]:
            rows = [r["arms"][an] for r in per_seed_rows]
            summary[an] = {
                "id_rmse_mean": round(float(np.mean([x["id_rmse"] for x in rows])), 4),
                "ood_rmse_mean": round(float(np.mean([x["ood_rmse"] for x in rows])), 4),
                "rare_dimer_rmse_mean": round(float(np.mean([x["rare_dimer_rmse"] for x in rows])), 4),
                "ood_cat_pct_mean": round(float(np.mean([x["ood_cat_pct"] for x in rows])), 2),
                "n_nodes_mean": round(float(np.mean([x["n_nodes"] for x in rows])), 2),
                "decoy_hits_mean": round(float(np.mean([x["decoy_hits"] for x in rows])), 2),
                "flops_mean": round(float(np.mean([x["flops"] for x in rows])), 1),
            }
            if an == "FHS_Adaptive_Crystal":
                summary[an]["diags"] = [x["diagnosed_primitive"] for x in rows]
        out[cname] = {"summary": summary, "runs": per_seed_rows}
    return out


def _load_esol_delaney() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load real Delaney ESOL dataset (1,128 molecules, strictly excluding ESOL predicted column!)."""
    path = ROOT / "benchmarks" / "bidirectional_neural_hasa" / "data" / "esol_delaney.csv"
    rows_X: List[List[float]] = []
    rows_y: List[float] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = row["smiles"].strip()
            # 6 tabular physicochemical columns (NEVER 'ESOL predicted log solubility'!)
            f_tab = [
                float(row["Minimum Degree"]),
                float(row["Molecular Weight"]),
                float(row["Number of H-Bond Donors"]),
                float(row["Number of Rings"]),
                float(row["Number of Rotatable Bonds"]),
                float(row["Polar Surface Area"]),
            ]
            # 4 lightweight SMILES chemistry counts
            n_c = float(len(re.findall(r"[Cc](?!l)", smi)))
            n_arom = float(sum(1 for ch in smi if ch in "cnos"))
            n_hal = float(len(re.findall(r"Cl|Br|F|I", smi)))
            n_no = float(sum(1 for ch in smi if ch in "NnOo"))
            rows_X.append(f_tab + [n_c, n_arom, n_hal, n_no])
            rows_y.append(float(row["measured log solubility in mols per litre"]))
    names = [
        "MinDeg", "MolWt", "HDonors", "Rings", "RotBonds", "PSA",
        "nCarbon", "nArom", "nHalogen", "nNO",
    ]
    return np.asarray(rows_X, dtype=np.float64), np.asarray(rows_y, dtype=np.float64), names


def run_track2b_real_esol() -> Dict[str, Any]:
    """Run Track 2B: Real Experimental Delaney Aqueous Solubility (5-fold CV + Heavy-MW OOD)."""
    torch.set_num_threads(1)
    X_raw, y_all, feat_names = _load_esol_delaney()
    N = len(y_all)

    def _eval_split(idx_tr_full: np.ndarray, idx_te: np.ndarray, seed: int, tag: str) -> Dict[str, Any]:
        rng = np.random.default_rng(8000 + seed)
        perm = rng.permutation(idx_tr_full)
        n_cf = max(80, int(round(0.18 * len(perm))))
        idx_cf = perm[:n_cf]
        idx_d = perm[n_cf:]

        # Standardize strictly on training discovery+cf split!
        mu = np.mean(X_raw[idx_tr_full], axis=0)
        sd = np.maximum(np.std(X_raw[idx_tr_full], axis=0), 1e-6)
        X_d = (X_raw[idx_d] - mu) / sd
        X_cf = (X_raw[idx_cf] - mu) / sd
        X_te = (X_raw[idx_te] - mu) / sd
        # Independent unlabeled probe set (using pooled unlabeled X_d + X_cf without labels)
        X_pr = np.vstack([X_d, X_cf])[:360]
        y_d, y_cf, y_te = y_all[idx_d], y_all[idx_cf], y_all[idx_te]

        def _metrics(pred: np.ndarray, flops: int, n_nodes: int = 0) -> Dict[str, Any]:
            e = np.abs(pred - y_te)
            ss_res = float(np.sum((y_te - pred) ** 2))
            ss_tot = max(float(np.sum((y_te - float(np.mean(y_te))) ** 2)), 1e-12)
            return {
                "rmse": round(float(np.sqrt(np.mean(e ** 2))), 4),
                "mae": round(float(np.mean(e)), 4),
                "r2": round(float(1.0 - ss_res / ss_tot), 4),
                "cat_pct_1p5": round(100.0 * float(np.mean(e > 1.5)), 2),
                "q99_err": round(float(np.percentile(e, 99)), 4),
                "n_nodes": int(n_nodes),
                "flops": int(flops),
            }

        arms: Dict[str, Any] = {}
        # 1. Additive Ridge
        ridge = RidgeCV(alphas=np.logspace(-2, 3, 15)).fit(np.vstack([X_d, X_cf]), np.concatenate([y_d, y_cf]))
        arms["Additive_Ridge"] = _metrics(ridge.predict(X_te), flops=2 * X_d.shape[1])

        # 2. 4-replica MLP Ensemble (L2)
        splits4 = [arr for arr in np.array_split(np.arange(len(X_d)), 4)]
        ens = []
        for r_i, sp in enumerate(splits4):
            m = _InjectedReplicaMLP(d_in=X_d.shape[1], hidden=64)
            _train_replica(m, X_d[sp], y_d[sp], epochs=160, lr=6e-3, weight_decay=3e-3, seed=400 * seed + r_i)
            ens.append(m)
        p_e = np.mean([_eval_predictor(m, X_te) for m in ens], axis=0)
        arms["MLP_Ens_L2"] = _metrics(p_e, flops=4 * (2 * X_d.shape[1] * 64 + 2 * 64 * 64 + 2 * 64))

        # 3. FHS Euclidean Fixed (Crystal)
        loop_eu = IterativeFHSLoop(
            n_outer_rounds=2, n_replicas=4, replica_hidden=64, replica_epochs=160,
            inner_max_rounds=6, noise_primitive="gaussian_l2", alpha=0.05, seed=seed,
        )
        g_eu, _, _ = loop_eu.fit(X_d, y_d, X_cf, y_cf, X_pr)
        arms["FHS_Euclidean_Crystal"] = _metrics(g_eu.predict(X_te), flops=g_eu.flops_per_sample(), n_nodes=len(g_eu.nodes))

        # 4. FHS Adaptive Composable (Crystal + BiDir)
        loop_au = IterativeFHSLoop(
            n_outer_rounds=2, n_replicas=4, replica_hidden=64, replica_epochs=160,
            inner_max_rounds=6, noise_primitive="auto", alpha=0.05, seed=seed,
        )
        g_au, _, _ = loop_au.fit(X_d, y_d, X_cf, y_cf, X_pr)
        diag_au = loop_au.last_noise_diagnosis
        arms["FHS_Adaptive_Crystal"] = {
            **_metrics(g_au.predict(X_te), flops=g_au.flops_per_sample(), n_nodes=len(g_au.nodes)),
            "diagnosed_primitive": diag_au.chosen_primitive if diag_au is not None else "unknown",
            "diag_notes": diag_au.notes if diag_au is not None else "",
            "nodes": [n.describe() for n in g_au.nodes],
        }

        g_bi = _attach_gated_neural_residual(g_au, X_d, y_d, X_cf, y_cf, diag_au, seed=seed)
        arms["FHS_Adaptive_BiDir"] = {
            **_metrics(g_bi.predict(X_te), flops=g_bi.flops_per_sample(), n_nodes=len(g_bi.nodes)),
            "has_neural": bool(g_bi.neural_residual is not None),
        }

        print(
            f"[Track2B ESOL {tag}] diag={arms['FHS_Adaptive_Crystal']['diagnosed_primitive']} "
            f"| RMSE: Ridge={arms['Additive_Ridge']['rmse']:.3f} Ens={arms['MLP_Ens_L2']['rmse']:.3f} "
            f"EU={arms['FHS_Euclidean_Crystal']['rmse']:.3f} AUTO_C={arms['FHS_Adaptive_Crystal']['rmse']:.3f} "
            f"AUTO_Bi={arms['FHS_Adaptive_BiDir']['rmse']:.3f} | cat>1.5: Ens={arms['MLP_Ens_L2']['cat_pct_1p5']:.1f}% "
            f"AUTO_Bi={arms['FHS_Adaptive_BiDir']['cat_pct_1p5']:.1f}%",
            flush=True,
        )
        return arms

    # 1. 5-fold CV
    rng_cv = np.random.default_rng(2026)
    perm_all = rng_cv.permutation(N)
    folds = np.array_split(perm_all, 5)
    cv_runs = []
    for f_i in range(5):
        idx_te = folds[f_i]
        idx_tr = np.concatenate([folds[j] for j in range(5) if j != f_i])
        cv_runs.append(_eval_split(idx_tr, idx_te, seed=f_i, tag=f"CV-fold{f_i}"))

    cv_summary: Dict[str, Any] = {}
    for an in ["Additive_Ridge", "MLP_Ens_L2", "FHS_Euclidean_Crystal", "FHS_Adaptive_Crystal", "FHS_Adaptive_BiDir"]:
        rows = [r[an] for r in cv_runs]
        cv_summary[an] = {
            "rmse_mean": round(float(np.mean([x["rmse"] for x in rows])), 4),
            "r2_mean": round(float(np.mean([x["r2"] for x in rows])), 4),
            "cat_pct_1p5_mean": round(float(np.mean([x["cat_pct_1p5"] for x in rows])), 2),
            "q99_err_mean": round(float(np.mean([x["q99_err"] for x in rows])), 4),
            "n_nodes_mean": round(float(np.mean([x["n_nodes"] for x in rows])), 2),
            "flops_mean": round(float(np.mean([x["flops"] for x in rows])), 1),
        }
        if an == "FHS_Adaptive_Crystal":
            cv_summary[an]["diags"] = [x["diagnosed_primitive"] for x in rows]

    # 2. Molecular-Weight OOD Extrapolation Split (train on lightest 80%, test on heaviest 20%!)
    mw_order = np.argsort(X_raw[:, 1])  # Molecular Weight column
    cut = int(round(0.80 * N))
    ood_arms = _eval_split(mw_order[:cut], mw_order[cut:], seed=99, tag="MW-OOD-Top20pct")

    return {
        "n_molecules": N,
        "feature_names": feat_names,
        "cv5_summary": cv_summary,
        "cv5_runs": cv_runs,
        "mw_ood": ood_arms,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== TRACK 2A: Epistatic 120-bp DNA Sequence-to-Expression ===", flush=True)
    res_2a = run_track2a_dna_pwm(seeds=[0, 1, 2])

    print("\n=== TRACK 2B: Real Experimental Delaney ESOL Solubility (1,128 Molecules) ===", flush=True)
    res_2b = run_track2b_real_esol()

    out_path = ROOT / "benchmarks" / "functional_hypersphere" / "results" / "track2_bio_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "wall_total_s": round(time.perf_counter() - t0, 1),
                "track2a_dna_pwm": res_2a,
                "track2b_real_esol": res_2b,
            },
            f,
            indent=2,
        )

    print(f"\n=== TRACK 2 COMPLETE ({time.perf_counter() - t0:.1f}s) ===", flush=True)
    print("\n-- Track 2A DNA PWM Summary (OOD Interventional RMSE | Rare Dimer RMSE | Cat>1.5%) --")
    for cname, block in res_2a.items():
        print(f"  {cname}:")
        for an, m in block["summary"].items():
            print(
                f"    {an:<24} ID={m['id_rmse_mean']:.3f} OOD={m['ood_rmse_mean']:.3f} "
                f"RareE5={m['rare_dimer_rmse_mean']:.3f} Cat={m['ood_cat_pct_mean']:5.1f}% "
                f"Nodes={m['n_nodes_mean']:.1f} Decoys={m['decoy_hits_mean']:.1f} FLOPs={m['flops_mean']:.0f}"
            )
    print("\n-- Track 2B Real ESOL Summary (5-Fold CV & Molecular-Weight OOD) --")
    for an, m in res_2b["cv5_summary"].items():
        o = res_2b["mw_ood"][an]
        print(
            f"    {an:<24} CV5_RMSE={m['rmse_mean']:.3f} (R2={m['r2_mean']:.3f}, Cat={m['cat_pct_1p5_mean']:4.1f}%) "
            f"| MW_OOD_RMSE={o['rmse']:.3f} (Cat={o['cat_pct_1p5']:4.1f}%) | FLOPs={m['flops_mean']:.0f}"
        )


if __name__ == "__main__":
    main()
