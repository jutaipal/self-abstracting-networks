"""Follow-Up 6C: Extended 16-Cycle Music ASE + Passage-Level Mozart-vs-Haydn Attribution.

Addresses two open questions from Benchmark 3 (8-cycle pass):
  1. At Cycle 8, both Mozart and Haydn were STILL actively dropping val_MDL and val_AUC
     every cycle. How much further do fresh independent discriminator AUROC and Two-Part
     MDL drop when ASE runs to 16 cycles?
  2. Single 32-note phrases have high piece/movement variance for Mozart-vs-Haydn composer
     attribution. When aggregating log-odds across 8-phrase passages (matching real musical
     movement-level attribution), do authentic-vs-generated discrimination decrease while
     composer-specific distinctions (Mozart vs Haydn) persist strongly (~0.80+ AUROC)?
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

from adversarial_self_extraction.core.discriminators import bootstrap_auc_ci, train_neural_discriminator
from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import evaluate_model_common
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
    "results", "followups",
)
os.makedirs(OUT_DIR, exist_ok=True)


def _passage_aggregated_auc(probs_moz: np.ndarray, probs_hay: np.ndarray, k_phrases: int = 8, seed: int = 0) -> float:
    """Aggregate log-odds across k_phrases independent phrases into passage-level composer score."""
    rng = np.random.default_rng(seed)
    pm = np.clip(probs_moz, 1e-5, 1.0 - 1e-5)
    ph = np.clip(probs_hay, 1e-5, 1.0 - 1e-5)
    lm = np.log(pm / (1.0 - pm))
    lh = np.log(ph / (1.0 - ph))
    n_pass = 120
    sm = [float(np.mean(rng.choice(lm, size=k_phrases, replace=True))) for _ in range(n_pass)]
    sh = [float(np.mean(rng.choice(lh, size=k_phrases, replace=True))) for _ in range(n_pass)]
    y = np.concatenate([np.ones(n_pass), np.zeros(n_pass)])
    return float(roc_auc_score(y, np.array(sm + sh)))


def run_music_extended_16c(seeds: Sequence[int] = (601, 603)) -> Dict[str, Any]:
    print("\n=== FOLLOW-UP 6C: EXTENDED 16-CYCLE MUSIC ASE & PASSAGE COMPOSER PERSISTENCE ===", flush=True)
    per_seed = []
    for seed in seeds:
        corpus = load_mozart_haydn_quartets_grouped(MUSIC_ROOT, max_phrases_per_movement=14, seed=seed)
        shared = MusicDomainAdapter("Classical")

        # Train frozen real Mozart-vs-Haydn judges on real train quartets
        X_m_tr, X_h_tr = shared.to_tensor(corpus["Mozart"]["train"]), shared.to_tensor(corpus["Haydn"]["train"])
        X_m_va, X_h_va = shared.to_tensor(corpus["Mozart"]["val"]), shared.to_tensor(corpus["Haydn"]["val"])
        X_m_te, X_h_te = shared.to_tensor(corpus["Mozart"]["test"]), shared.to_tensor(corpus["Haydn"]["test"])

        nn_judge = train_neural_discriminator(X_m_tr, X_h_tr, X_m_va, X_h_va, level=2, epochs=24, seed=seed + 3000, check_neg_control=False)
        F_tr = np.concatenate([shared.summary_features(corpus["Mozart"]["train"]), shared.summary_features(corpus["Haydn"]["train"])], axis=0)
        y_tr = np.concatenate([np.ones(len(corpus["Mozart"]["train"])), np.zeros(len(corpus["Haydn"]["train"]))])
        scaler = StandardScaler().fit(F_tr)
        lr_judge = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(scaler.transform(F_tr), y_tr)

        # Real held-out test phrase & 8-phrase passage composer AUROC
        p_m_te_nn = nn_judge.predict_proba(X_m_te)
        p_h_te_nn = nn_judge.predict_proba(X_h_te)
        p_m_te_lr = lr_judge.predict_proba(scaler.transform(shared.summary_features(corpus["Mozart"]["test"])))[:, 1]
        p_h_te_lr = lr_judge.predict_proba(scaler.transform(shared.summary_features(corpus["Haydn"]["test"])))[:, 1]
        real_phrase_nn = float(roc_auc_score(np.concatenate([np.ones(len(p_m_te_nn)), np.zeros(len(p_h_te_nn))]), np.concatenate([p_m_te_nn, p_h_te_nn])))
        real_pass8_nn = _passage_aggregated_auc(p_m_te_nn, p_h_te_nn, k_phrases=8, seed=seed)
        real_pass8_lr = _passage_aggregated_auc(p_m_te_lr, p_h_te_lr, k_phrases=8, seed=seed + 1)
        print(f"  [seed={seed}] REAL Mozart-vs-Haydn: phrase_NN={real_phrase_nn:.3f} | 8-phrase_passage NN={real_pass8_nn:.3f}, LR={real_pass8_lr:.3f}", flush=True)

        # Run 16-cycle ASE on Mozart and Haydn
        models_d = {}
        evals_d = {}
        for comp in ["Mozart", "Haydn"]:
            tr, va, te = corpus[comp]["train"], corpus[comp]["val"], corpus[comp]["test"]
            ad = MusicDomainAdapter(comp)
            cfg = ASEConfig(
                max_cycles=16, start_disc_level=1, max_disc_level=4,
                disc_epochs=20, top_k_emerge_test=8, max_rules_added_per_cycle=3,
                selection_margin_bits=1.0, seed=seed, verbose=True,
            )
            res = AdversarialSelfExtractor(ad, cfg).run(tr, va)
            ev = evaluate_model_common(
                f"D_ASE_16c_{comp}", ad, res.final_model, tr, te,
                res.total_wall_seconds, seed=seed, disc_epochs=18,
                extra_metrics={
                    "lifecycle_counts": res.lifecycle_counts,
                    "stop_reason": res.stop_reason,
                    "history": [
                        {
                            "cycle": h.cycle, "disc_name": h.disc_name, "disc_val_auc": h.disc_val_auc,
                            "n_rules_after": h.n_rules_after, "model_bits_after": h.model_bits_after,
                            "val_nll_bits_after": h.val_nll_bits_after, "val_mdl_bits_after": h.val_mdl_bits_after,
                        }
                        for h in res.history
                    ],
                },
            )
            models_d[comp] = res.final_model
            evals_d[comp] = ev
            ds = ev["independent_discriminators"]["summary"]
            print(f"  [{comp} 16c] maxAUC={ds['max_auc']:.3f} neuralAUC={ds['max_neural_auc']:.3f} | "
                  f"testNLL={ev['test_mean_nll_bits']:.2f}b MDL={ev['test_total_mdl_bits']:.0f}b "
                  f"(L={ev['model_bits']:.0f}b, rules={ev['n_rules']}) | lifecycle={res.lifecycle_counts}", flush=True)

        # Evaluate 8-phrase passage Mozart-vs-Haydn persistence for 16-cycle ASE!
        rng_g = np.random.default_rng(seed + 444)
        gm = models_d["Mozart"].sample(320, rng_g)
        gh = models_d["Haydn"].sample(320, rng_g)
        p_gm_nn = nn_judge.predict_proba(shared.to_tensor(gm))
        p_gh_nn = nn_judge.predict_proba(shared.to_tensor(gh))
        p_gm_lr = lr_judge.predict_proba(scaler.transform(shared.summary_features(gm)))[:, 1]
        p_gh_lr = lr_judge.predict_proba(scaler.transform(shared.summary_features(gh)))[:, 1]
        gen_phrase_nn = float(roc_auc_score(np.concatenate([np.ones(len(gm)), np.zeros(len(gh))]), np.concatenate([p_gm_nn, p_gh_nn])))
        gen_pass8_nn = _passage_aggregated_auc(p_gm_nn, p_gh_nn, k_phrases=8, seed=seed)
        gen_pass8_lr = _passage_aggregated_auc(p_gm_lr, p_gh_lr, k_phrases=8, seed=seed + 1)
        print(f"  [seed={seed}] D_ASE_16c Generated Mozart-vs-Haydn: phrase_NN={gen_phrase_nn:.3f} | "
              f"8-phrase_passage NN={gen_pass8_nn:.3f}, LR={gen_pass8_lr:.3f}", flush=True)

        per_seed.append({
            "seed": seed,
            "real_composer": {"phrase_nn": real_phrase_nn, "pass8_nn": real_pass8_nn, "pass8_lr": real_pass8_lr},
            "gen_16c_composer": {"phrase_nn": gen_phrase_nn, "pass8_nn": gen_pass8_nn, "pass8_lr": gen_pass8_lr},
            "evals": evals_d,
        })
        p = os.path.join(OUT_DIR, "exp6c_music_extended_16c.json")
        with open(p + ".tmp", "w") as f:
            json.dump({"per_seed": per_seed}, f, indent=2)
        os.replace(p + ".tmp", p)

    return {"per_seed": per_seed}


if __name__ == "__main__":
    run_music_extended_16c()
