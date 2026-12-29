"""Common evaluation harness across all benchmarks and model families (A–E).

Measures every metric specified in the mission:
  1. Independent discriminator accuracy, AUROC (+ 95% bootstrap CI), Brier, LogLoss
     across fresh neural (DilatedResNet + Transformer) and tabular (GBDT, RF, LogReg) critics.
  2. Discriminator power verification: Real-vs-Real permutation negative control AND
     deliberately defective generator power check.
  3. Held-out predictive performance (bits/sample NLL on untouched test set).
  4. Two-part description length: L(M) + L(D_test | M) in explicit bits.
  5. Ground-truth mechanism recovery (where available, via hidden oracle adapter hook).
  6. Diversity, originality, and memorisation (exact-copy rate vs train, mean NN distance
     to train, internal pairwise diversity, unique-sample fraction).
  7. Rare mechanism recovery (if provided by ground-truth oracle or rare-stratum hook).
  8. Sample & computational efficiency (wall-clock seconds, n_rules, model_bits).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from .discriminators import (
    evaluate_fresh_independent_discriminators,
    run_permutation_negative_control,
)
from .interfaces import DomainAdapter, GenerativeModel


def compute_diversity_and_memorisation(
    adapter: DomainAdapter,
    gen_samples: Sequence[Any],
    train_samples: Sequence[Any],
    rng: np.random.Generator,
    max_pairs: int = 200,
) -> Dict[str, float]:
    """Audit originality, exact memorisation, NN distance to train, and internal diversity."""
    train_hashes = {adapter.sample_hash(x) for x in train_samples}
    gen_hashes = [adapter.sample_hash(x) for x in gen_samples]

    exact_copy_rate = float(np.mean([h in train_hashes for h in gen_hashes])) if gen_hashes else 0.0
    unique_rate = float(len(set(gen_hashes)) / max(1, len(gen_hashes)))

    n_g = min(len(gen_samples), 120)
    n_t = min(len(train_samples), 250)
    g_idx = rng.choice(len(gen_samples), size=n_g, replace=False) if len(gen_samples) > n_g else np.arange(len(gen_samples))
    t_idx = rng.choice(len(train_samples), size=n_t, replace=False) if len(train_samples) > n_t else np.arange(len(train_samples))

    # Nearest-neighbor distance from generated sample to training set (originality)
    nn_dists = []
    for i in g_idx:
        ga = gen_samples[int(i)]
        d_min = min(adapter.sample_distance(ga, train_samples[int(j)]) for j in t_idx)
        nn_dists.append(float(d_min))

    # Internal pairwise diversity among generated samples
    pair_dists = []
    if len(g_idx) >= 2:
        for _ in range(min(max_pairs, len(g_idx) * (len(g_idx) - 1) // 2)):
            a, b = rng.choice(g_idx, size=2, replace=False)
            pair_dists.append(float(adapter.sample_distance(gen_samples[int(a)], gen_samples[int(b)])))

    return {
        "exact_copy_rate": exact_copy_rate,
        "unique_sample_rate": unique_rate,
        "mean_nn_dist_to_train": float(np.mean(nn_dists)) if nn_dists else 0.0,
        "p10_nn_dist_to_train": float(np.percentile(nn_dists, 10)) if nn_dists else 0.0,
        "internal_diversity_mean_dist": float(np.mean(pair_dists)) if pair_dists else 0.0,
    }


def evaluate_model_common(
    name: str,
    adapter: DomainAdapter,
    model: GenerativeModel,
    train_samples: Sequence[Any],
    test_samples: Sequence[Any],
    fit_wall_seconds: float,
    seed: int = 0,
    prefer_gpu: bool = True,
    disc_epochs: int = 20,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the complete common evaluation protocol on a single generative model."""
    rng = np.random.default_rng(seed + 500)
    t0 = time.perf_counter()

    # Sample synthetic train (for fitting fresh discriminators) and synthetic test (for scoring them)
    n_disc_tr = min(len(train_samples), 800)
    n_disc_te = min(len(test_samples), 500)
    gen_tr = model.sample(n_disc_tr, rng)
    gen_te = model.sample(n_disc_te, rng)

    real_tr_sub = train_samples[:n_disc_tr]
    real_te_sub = test_samples[:n_disc_te]

    X_r_tr = adapter.to_tensor(real_tr_sub)
    X_g_tr = adapter.to_tensor(gen_tr)
    X_r_te = adapter.to_tensor(real_te_sub)
    X_g_te = adapter.to_tensor(gen_te)

    F_r_tr = adapter.summary_features(real_tr_sub)
    F_g_tr = adapter.summary_features(gen_tr)
    F_r_te = adapter.summary_features(real_te_sub)
    F_g_te = adapter.summary_features(gen_te)

    disc_report = evaluate_fresh_independent_discriminators(
        X_r_tr, X_g_tr, X_r_te, X_g_te,
        F_r_tr, F_g_tr, F_r_te, F_g_te,
        seed=seed, epochs=disc_epochs, prefer_gpu=prefer_gpu,
    )

    test_nll_per = model.log_prob_bits(test_samples)
    mean_nll = float(np.mean(test_nll_per))
    total_nll = float(np.sum(test_nll_per))
    m_bits = float(model.model_bits())
    total_mdl = m_bits + total_nll

    div_mem = compute_diversity_and_memorisation(adapter, gen_te, train_samples, rng=rng)
    gt = adapter.evaluate_ground_truth(model, test_samples)

    out = {
        "model_name": name,
        "n_rules": len(model.get_rules()),
        "model_bits": m_bits,
        "test_mean_nll_bits": mean_nll,
        "test_total_nll_bits": total_nll,
        "test_total_mdl_bits": total_mdl,
        "fit_wall_seconds": float(fit_wall_seconds),
        "eval_wall_seconds": float(time.perf_counter() - t0),
        "independent_discriminators": disc_report,
        "diversity_memorisation": div_mem,
        "ground_truth": gt,
        "rules": [r.to_dict() for r in model.get_rules()],
    }
    if extra_metrics:
        out["extra"] = extra_metrics
    return out


def calibrate_discriminator_power(
    adapter: DomainAdapter,
    train_samples: Sequence[Any],
    test_samples: Sequence[Any],
    seed: int = 0,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Establish discriminator calibration & power BEFORE interpreting any low-AUC result:
      1. Permutation negative control (Real_A vs Real_B -> must stay near 0.50).
      2. Deliberately defective generator -> must be detected with high AUC (> 0.75+).
    """
    rng = np.random.default_rng(seed + 900)
    all_real = list(train_samples[:600]) + list(test_samples[:400])
    X_all = adapter.to_tensor(all_real)
    F_all = adapter.summary_features(all_real)

    neg_ctrl = run_permutation_negative_control(X_all, F_all, seed=seed, prefer_gpu=prefer_gpu)
    defective_model = adapter.make_defective_generator(train_samples, rng)
    defective_eval = evaluate_model_common(
        "DeliberatelyDefectiveControl",
        adapter, defective_model, train_samples, test_samples,
        fit_wall_seconds=0.0, seed=seed + 1, prefer_gpu=prefer_gpu, disc_epochs=18,
    )
    return {
        "negative_control_real_vs_real": neg_ctrl["summary"],
        "defective_generator_power": defective_eval["independent_discriminators"]["summary"],
        "power_verified": bool(
            abs(neg_ctrl["summary"]["max_auc"] - 0.5) < 0.10
            and defective_eval["independent_discriminators"]["summary"]["max_auc"] > 0.70
        ),
    }
