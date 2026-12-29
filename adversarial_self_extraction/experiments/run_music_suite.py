"""Benchmark 3 Runner: Mozart & Haydn Public-Domain String Quartets (>= 95-year-old editions).

Tests:
  1. Common A / B / C / D / E evaluation on BOTH Mozart and Haydn (3 seeds, quartet-grouped splits):
       A. Preserved Track AC De Bruijn symbolic motif stitcher (with negative taboo veto)
       B. Order-1 Markov statistical baseline
       C. One-shot Autoseed extraction without adversarial revision
       D. Adversarial Self-Extraction (our domain-agnostic ASE core)
       E. GPU-trained Causal Transformer LM (RTX 3060)
     + Ablation D_no_neg (disabling underrepresented/negative rules)
     + Discriminator Power Calibration (Real-vs-Real negative control + Defective generator power)
  2. Core Music Hypothesis:
       - Does Authentic-vs-Generated discrimination DECREASE across ASE cycles?
       - While Composer-Specific Distinctions (Mozart vs Haydn) PERSIST when scored by
         independent classifiers trained ONLY on real Mozart vs real Haydn quartets?
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Sequence
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from adversarial_self_extraction.core.autoseed_baseline import extract_autoseed_oneshot_model
from adversarial_self_extraction.core.discriminators import bootstrap_auc_ci, train_neural_discriminator
from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import (
    calibrate_discriminator_power,
    evaluate_model_common,
)
from adversarial_self_extraction.core.neural_baseline import (
    MarkovStatisticalModel,
    NeuralAutoregressiveBaseline,
)
from adversarial_self_extraction.domains.music import (
    MUSIC_VOCAB_SIZE,
    PHRASE_LEN,
    MusicDomainAdapter,
    PreservedTrackACDeBruijnGenerator,
    load_mozart_haydn_quartets_grouped,
)

MUSIC_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/music_quartets_pd"
OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "music",
)
os.makedirs(OUT_DIR, exist_ok=True)


def _save_json(name: str, obj: Any) -> str:
    p = os.path.join(OUT_DIR, name)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(p + ".tmp", p)
    return p


def _train_real_composer_judges(
    adapter: MusicDomainAdapter,
    moz_tr: Sequence[np.ndarray],
    hay_tr: Sequence[np.ndarray],
    moz_va: Sequence[np.ndarray],
    hay_va: Sequence[np.ndarray],
    moz_te: Sequence[np.ndarray],
    hay_te: Sequence[np.ndarray],
    seed: int,
) -> Dict[str, Any]:
    """Train independent Mozart-vs-Haydn composer judges STRICTLY on real quartets
    (neural DilatedResNet1D + GBDT + LogisticRegression) and measure real held-out accuracy."""
    X_m_tr, X_h_tr = adapter.to_tensor(moz_tr), adapter.to_tensor(hay_tr)
    X_m_va, X_h_va = adapter.to_tensor(moz_va), adapter.to_tensor(hay_va)
    X_m_te, X_h_te = adapter.to_tensor(moz_te), adapter.to_tensor(hay_te)

    # Neural composer judge: y=1 Mozart, y=0 Haydn
    neural_judge = train_neural_discriminator(
        X_m_tr, X_h_tr, X_m_va, X_h_va,
        level=2, epochs=24, seed=seed + 3000, check_neg_control=False,
    )
    X_te = np.concatenate([X_m_te, X_h_te], axis=0)
    y_te = np.concatenate([np.ones(len(moz_te)), np.zeros(len(hay_te))]).astype(np.int32)
    p_nn_te = neural_judge.predict_proba(X_te)
    nn_auc, nn_lo, nn_hi = bootstrap_auc_ci(y_te, p_nn_te, seed=seed)

    # Tabular composer judges
    F_tr = np.concatenate([adapter.summary_features(moz_tr), adapter.summary_features(hay_tr)], axis=0)
    y_tr = np.concatenate([np.ones(len(moz_tr)), np.zeros(len(hay_tr))]).astype(np.int32)
    F_te = np.concatenate([adapter.summary_features(moz_te), adapter.summary_features(hay_te)], axis=0)
    scaler = StandardScaler().fit(F_tr)
    lr_judge = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(scaler.transform(F_tr), y_tr)
    gb_judge = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=seed).fit(F_tr, y_tr)

    p_lr_te = lr_judge.predict_proba(scaler.transform(F_te))[:, 1]
    p_gb_te = gb_judge.predict_proba(F_te)[:, 1]
    lr_auc, lr_lo, lr_hi = bootstrap_auc_ci(y_te, p_lr_te, seed=seed + 1)
    gb_auc, gb_lo, gb_hi = bootstrap_auc_ci(y_te, p_gb_te, seed=seed + 2)

    return {
        "neural_judge": neural_judge,
        "scaler": scaler,
        "lr_judge": lr_judge,
        "gb_judge": gb_judge,
        "real_test_composer_auc": {
            "neural_dilated": {"auc": nn_auc, "ci95": [nn_lo, nn_hi]},
            "logreg": {"auc": lr_auc, "ci95": [lr_lo, lr_hi]},
            "gbdt": {"auc": gb_auc, "ci95": [gb_lo, gb_hi]},
            "mean_auc": float(np.mean([nn_auc, lr_auc, gb_auc])),
        },
    }


def _score_generated_composer_persistence(
    judges: Dict[str, Any],
    adapter: MusicDomainAdapter,
    gen_moz: Sequence[np.ndarray],
    gen_hay: Sequence[np.ndarray],
    seed: int,
) -> Dict[str, Any]:
    """Evaluate whether generated Mozart vs generated Haydn preserve genuine composer distinctions
    under the frozen real-trained Mozart-vs-Haydn judges."""
    X_g = np.concatenate([adapter.to_tensor(gen_moz), adapter.to_tensor(gen_hay)], axis=0)
    F_g = np.concatenate([adapter.summary_features(gen_moz), adapter.summary_features(gen_hay)], axis=0)
    y_g = np.concatenate([np.ones(len(gen_moz)), np.zeros(len(gen_hay))]).astype(np.int32)

    p_nn = judges["neural_judge"].predict_proba(X_g)
    p_lr = judges["lr_judge"].predict_proba(judges["scaler"].transform(F_g))[:, 1]
    p_gb = judges["gb_judge"].predict_proba(F_g)[:, 1]

    a_nn, lo_nn, hi_nn = bootstrap_auc_ci(y_g, p_nn, seed=seed + 10)
    a_lr, lo_lr, hi_lr = bootstrap_auc_ci(y_g, p_lr, seed=seed + 11)
    a_gb, lo_gb, hi_gb = bootstrap_auc_ci(y_g, p_gb, seed=seed + 12)
    return {
        "neural_dilated": {"auc": a_nn, "ci95": [lo_nn, hi_nn]},
        "logreg": {"auc": a_lr, "ci95": [lo_lr, hi_lr]},
        "gbdt": {"auc": a_gb, "ci95": [lo_gb, hi_gb]},
        "mean_auc": float(np.mean([a_nn, a_lr, a_gb])),
        "mozart_mean_prob_nn": float(np.mean(p_nn[:len(gen_moz)])),
        "haydn_mean_prob_nn": float(np.mean(p_nn[len(gen_moz):])),
    }


def run_music_suite(seeds: Sequence[int] = (601, 602, 603)) -> Dict[str, Any]:
    print("\n=== BENCHMARK 3: MOZART & HAYDN PUBLIC-DOMAIN STRING QUARTETS (>=95 YR EDITIONS) ===", flush=True)
    per_seed = []

    for seed in seeds:
        print(f"\n--- Music Seed {seed} ---", flush=True)
        corpus = load_mozart_haydn_quartets_grouped(MUSIC_ROOT, max_phrases_per_movement=14, seed=seed)
        for comp in ["Mozart", "Haydn"]:
            c = corpus[comp]
            print(
                f"  {comp}: mvts={c['n_movements_included']} (excluded={c['n_movements_excluded_edition']}) | "
                f"quartets tr/va/te={len(c['train_quartets'])}/{len(c['val_quartets'])}/{len(c['test_quartets'])} | "
                f"phrases tr/va/te={len(c['train'])}/{len(c['val'])}/{len(c['test'])} | "
                f"editions={c['verified_editions']}",
                flush=True,
            )

        shared_adapter = MusicDomainAdapter("Classical")
        judges = _train_real_composer_judges(
            shared_adapter,
            corpus["Mozart"]["train"], corpus["Haydn"]["train"],
            corpus["Mozart"]["val"], corpus["Haydn"]["val"],
            corpus["Mozart"]["test"], corpus["Haydn"]["test"],
            seed=seed,
        )
        print(
            f"  REAL Held-Out Mozart-vs-Haydn Judge AUROC: "
            f"Neural={judges['real_test_composer_auc']['neural_dilated']['auc']:.3f}, "
            f"LogReg={judges['real_test_composer_auc']['logreg']['auc']:.3f}, "
            f"GBDT={judges['real_test_composer_auc']['gbdt']['auc']:.3f}",
            flush=True,
        )

        comp_models: Dict[str, Dict[str, Any]] = {"Mozart": {}, "Haydn": {}}
        comp_evals: Dict[str, Dict[str, Any]] = {"Mozart": {}, "Haydn": {}}
        comp_power: Dict[str, Any] = {}
        ase_cycle_models: Dict[str, List[Any]] = {"Mozart": [], "Haydn": []}

        for comp in ["Mozart", "Haydn"]:
            tr = corpus[comp]["train"]
            va = corpus[comp]["val"]
            te = corpus[comp]["test"]
            adapter = MusicDomainAdapter(comp)

            power = calibrate_discriminator_power(adapter, tr, te, seed=seed)
            comp_power[comp] = power
            print(
                f"  [{comp}] Disc power check: neg_ctrl_max_AUC={power['negative_control_real_vs_real']['max_auc']:.3f}, "
                f"defective_max_AUC={power['defective_generator_power']['max_auc']:.3f}, verified={power['power_verified']}",
                flush=True,
            )

            # A. Preserved Existing Autoseed Music Generator (Track AC De Bruijn stitcher)
            t0 = time.perf_counter()
            m_a = PreservedTrackACDeBruijnGenerator(MUSIC_VOCAB_SIZE, PHRASE_LEN, k=4).fit(tr, seed=seed)
            t_a = time.perf_counter() - t0
            ev_a = evaluate_model_common("A_TrackAC_DeBruijn", adapter, m_a, tr, te, t_a, seed=seed, disc_epochs=18)

            # B. Order-1 Markov baseline
            t0 = time.perf_counter()
            m_b = MarkovStatisticalModel(MUSIC_VOCAB_SIZE, PHRASE_LEN, order=1).fit(tr)
            t_b = time.perf_counter() - t0
            ev_b = evaluate_model_common("B_Markov1", adapter, m_b, tr, te, t_b, seed=seed, disc_epochs=18)

            # C. One-Shot Autoseed without adversarial revision
            t0 = time.perf_counter()
            m_c = extract_autoseed_oneshot_model(tr, MUSIC_VOCAB_SIZE, PHRASE_LEN, ks=(2, 3), max_rules=16, seed=seed)
            t_c = time.perf_counter() - t0
            ev_c = evaluate_model_common("C_AutoseedNoRev", adapter, m_c, tr, te, t_c, seed=seed, disc_epochs=18)

            # D. Adversarial Self-Extraction (our domain-agnostic ASE core!)
            cfg = ASEConfig(
                max_cycles=8, start_disc_level=1, max_disc_level=4,
                disc_epochs=20, top_k_emerge_test=8, max_rules_added_per_cycle=3,
                selection_margin_bits=1.0, seed=seed, verbose=True,
            )
            ase_res = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
            ev_d = evaluate_model_common(
                "D_ASE_Hierarchical", adapter, ase_res.final_model, tr, te,
                ase_res.total_wall_seconds, seed=seed, disc_epochs=18,
                extra_metrics={
                    "lifecycle_counts": ase_res.lifecycle_counts,
                    "stop_reason": ase_res.stop_reason,
                    "history": [
                        {
                            "cycle": h.cycle, "disc_name": h.disc_name, "disc_val_auc": h.disc_val_auc,
                            "escalated_to": h.escalated_to, "n_rules_after": h.n_rules_after,
                            "model_bits_after": h.model_bits_after, "val_nll_bits_after": h.val_nll_bits_after,
                            "val_mdl_bits_after": h.val_mdl_bits_after, "accepted_ops": h.accepted_ops,
                        }
                        for h in ase_res.history
                    ],
                },
            )

            # D_no_neg ablation
            cfg_nn = ASEConfig(
                max_cycles=6, start_disc_level=1, max_disc_level=3,
                disc_epochs=18, enable_two_sided=False, seed=seed, verbose=False,
            )
            ase_nn = AdversarialSelfExtractor(adapter, cfg_nn).run(tr, va)
            ev_d_nn = evaluate_model_common("D_Ablation_NoNeg", adapter, ase_nn.final_model, tr, te, ase_nn.total_wall_seconds, seed=seed, disc_epochs=18)

            # E. GPU-trained Causal Transformer LM
            t0 = time.perf_counter()
            m_e = NeuralAutoregressiveBaseline(
                MUSIC_VOCAB_SIZE, PHRASE_LEN, d_model=64, n_layers=2, epochs=32, seed=seed,
            ).fit(tr, va)
            t_e = time.perf_counter() - t0
            ev_e = evaluate_model_common("E_NeuralTransformer", adapter, m_e, tr, te, t_e, seed=seed, disc_epochs=18)

            comp_models[comp] = {
                "M0_init": ase_res.initial_model,
                "A": m_a, "B": m_b, "C": m_c, "D": ase_res.final_model, "D_no_neg": ase_nn.final_model, "E": m_e,
            }
            comp_evals[comp] = {
                "A": ev_a, "B": ev_b, "C": ev_c, "D": ev_d, "D_no_neg": ev_d_nn, "E": ev_e,
            }

            for tag in ["A", "B", "C", "D", "D_no_neg", "E"]:
                ev = comp_evals[comp][tag]
                ds = ev["independent_discriminators"]["summary"]
                dm = ev["diversity_memorisation"]
                print(
                    f"    [{comp:6s}] {tag:8s} ({ev['model_name']:19s}) | maxAUC={ds['max_auc']:.3f} neuralAUC={ds['max_neural_auc']:.3f} | "
                    f"testNLL={ev['test_mean_nll_bits']:.2f}b MDL={ev['test_total_mdl_bits']:.0f}b (L={ev['model_bits']:.0f}b) | "
                    f"rules={ev['n_rules']} copy={dm['exact_copy_rate']:.3f}",
                    flush=True,
                )

        # Evaluate Composer-Specific Distinction Persistence (Mozart vs Haydn) across ALL methods!
        rng_c = np.random.default_rng(seed + 888)
        composer_persistence = {}
        for tag in ["M0_init", "A", "B", "C", "D", "D_no_neg", "E"]:
            gm = comp_models["Mozart"][tag].sample(320, rng_c)
            gh = comp_models["Haydn"][tag].sample(320, rng_c)
            cp_res = _score_generated_composer_persistence(judges, shared_adapter, gm, gh, seed=seed)
            composer_persistence[tag] = cp_res
            print(
                f"  Composer Persistence [{tag:8s}]: Generated Mozart-vs-Haydn AUROC -> "
                f"Neural={cp_res['neural_dilated']['auc']:.3f}, LogReg={cp_res['logreg']['auc']:.3f}, "
                f"GBDT={cp_res['gbdt']['auc']:.3f} (mean={cp_res['mean_auc']:.3f})",
                flush=True,
            )

        per_seed.append({
            "seed": seed,
            "provenance": {
                comp: {
                    "n_movements": corpus[comp]["n_movements_included"],
                    "n_excluded_edition": corpus[comp]["n_movements_excluded_edition"],
                    "verified_editions": corpus[comp]["verified_editions"],
                    "train_quartets": corpus[comp]["train_quartets"],
                    "val_quartets": corpus[comp]["val_quartets"],
                    "test_quartets": corpus[comp]["test_quartets"],
                }
                for comp in ["Mozart", "Haydn"]
            },
            "real_test_composer_auc": judges["real_test_composer_auc"],
            "power_calibration": comp_power,
            "composer_evals": comp_evals,
            "composer_persistence": composer_persistence,
        })
        _save_json("music_mozart_haydn_results.json", {"per_seed": per_seed})

    # Aggregate across seeds
    agg_by_comp: Dict[str, Dict[str, Any]] = {}
    for comp in ["Mozart", "Haydn"]:
        agg_by_comp[comp] = {}
        for k in ["A", "B", "C", "D", "D_no_neg", "E"]:
            ms = [p["composer_evals"][comp][k] for p in per_seed]
            agg_by_comp[comp][k] = {
                "model_name": ms[0]["model_name"],
                "max_auc_mean": float(np.mean([m["independent_discriminators"]["summary"]["max_auc"] for m in ms])),
                "max_auc_std": float(np.std([m["independent_discriminators"]["summary"]["max_auc"] for m in ms])),
                "max_neural_auc_mean": float(np.mean([m["independent_discriminators"]["summary"]["max_neural_auc"] for m in ms])),
                "test_nll_mean": float(np.mean([m["test_mean_nll_bits"] for m in ms])),
                "model_bits_mean": float(np.mean([m["model_bits"] for m in ms])),
                "total_mdl_mean": float(np.mean([m["test_total_mdl_bits"] for m in ms])),
                "n_rules_mean": float(np.mean([m["n_rules"] for m in ms])),
                "exact_copy_rate_mean": float(np.mean([m["diversity_memorisation"]["exact_copy_rate"] for m in ms])),
                "fit_wall_s_mean": float(np.mean([m["fit_wall_seconds"] for m in ms])),
            }

    agg_persistence = {
        "real_test_mean_auc": float(np.mean([p["real_test_composer_auc"]["mean_auc"] for p in per_seed])),
        "real_test_neural_auc": float(np.mean([p["real_test_composer_auc"]["neural_dilated"]["auc"] for p in per_seed])),
        "by_method": {
            tag: {
                "mean_auc": float(np.mean([p["composer_persistence"][tag]["mean_auc"] for p in per_seed])),
                "neural_auc": float(np.mean([p["composer_persistence"][tag]["neural_dilated"]["auc"] for p in per_seed])),
                "logreg_auc": float(np.mean([p["composer_persistence"][tag]["logreg"]["auc"] for p in per_seed])),
                "gbdt_auc": float(np.mean([p["composer_persistence"][tag]["gbdt"]["auc"] for p in per_seed])),
            }
            for tag in ["M0_init", "A", "B", "C", "D", "D_no_neg", "E"]
        },
    }

    final = {
        "per_seed": per_seed,
        "aggregate_by_composer": agg_by_comp,
        "composer_persistence_aggregate": agg_persistence,
    }
    _save_json("music_mozart_haydn_results.json", final)
    print("\n=== MOZART & HAYDN MUSIC SUITE COMPLETE ===", flush=True)
    return final


if __name__ == "__main__":
    run_music_suite()
