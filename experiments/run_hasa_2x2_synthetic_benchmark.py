"""2x2 Falsification Benchmark for Recursive H-ASA (Separating Access, Human Advice, and Hierarchy).

Implements Astra's exact matched experimental design:
  - Identical 5-tool catalogue (relevant sources + plausible distractors) and fixed action
    budget (`budget_units = 2.1`, `cost_weight = 0.08`) across ALL 9 full-catalogue arms,
    plus separate restricted-catalogue Access Control arm `A0_restricted_flat`.
  - Trains `SelfAbstractingDirector` + `DirectorCritic` strictly on 60 training missions
    (5 training families, tool prefix `train_tool_*`), then FREEZES the Director completely.
  - Evaluates on 120 FRESH, UNSEEN test tasks across 6 unfamiliar task families with
    OPAQUE RENAMED tools (`opaque_tool_0..4`) and paired seeds, reporting paired contrasts
    (`A0-A`, `A-C`, `B-D`, `A-B` vs `C-D`, `C vs B`, `FixedHeuristic`, `RandomRouting`,
    `JointRefitAll`, `ShuffledHint`) with bootstrap 95% CIs and per-family breakdowns.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from san.hasa import (
    DEFAULT_ACTION_COSTS,
    ExternalEKIPillar,
    SelfAbstractingDirector,
    TaskBundle,
    collect_director_training_experience,
    run_policy_arm,
)

RESULTS_OUT = REPO_ROOT / "results" / "hasa_2x2_synthetic_falsification.json"
SEED = 2026
BUDGET_UNITS = 2.10
COST_WEIGHT = 0.08
CAT_THRESHOLD = 2.0


def _build_ext_pillars(
    Xt_tr: np.ndarray,
    Xt_sc: np.ndarray,
    Xt_cf: np.ndarray,
    Xt_te: np.ndarray,
    E_tr: np.ndarray,
    E_sc: np.ndarray,
    E_cf: np.ndarray,
    E_te: np.ndarray,
    *,
    prefix: str,
    perm: np.ndarray,
) -> Tuple[List[ExternalEKIPillar], List[str]]:
    """Wrap external source columns into opaque-named `ExternalEKIPillar`s with ZERO leakage into X."""
    Xt_tr_c = np.ascontiguousarray(Xt_tr, dtype=np.float64)
    Xt_sc_c = np.ascontiguousarray(Xt_sc, dtype=np.float64)
    Xt_cf_c = np.ascontiguousarray(Xt_cf, dtype=np.float64)
    Xt_te_c = np.ascontiguousarray(Xt_te, dtype=np.float64)
    lookup = {
        Xt_tr_c.tobytes(): np.asarray(E_tr, dtype=np.float64),
        Xt_sc_c.tobytes(): np.asarray(E_sc, dtype=np.float64),
        Xt_cf_c.tobytes(): np.asarray(E_cf, dtype=np.float64),
        Xt_te_c.tobytes(): np.asarray(E_te, dtype=np.float64),
    }

    pillars: List[ExternalEKIPillar] = []
    # Permute column order so tool position never leaks which tool is real!
    orig_to_name: Dict[int, str] = {}
    for pos, orig_col in enumerate(perm):
        nm = f"{prefix}_{pos}"
        orig_to_name[int(orig_col)] = nm

        def _mk(c: int):
            def _fn(X_in: np.ndarray) -> np.ndarray:
                arr = np.ascontiguousarray(X_in, dtype=np.float64)
                return lookup[arr.tobytes()][:, c]
            return _fn

        pillars.append(ExternalEKIPillar(name=nm, predictor_fn=_mk(int(orig_col)), n_params=2, struct_bits=6.0))
    return pillars, [orig_to_name[i] for i in range(len(perm))]


def make_synthetic_task(family: str, seed: int, *, tool_prefix: str) -> TaskBundle:
    """Generate one leakage-free task bundle from either a training or fresh unseen test family."""
    rng = np.random.default_rng(seed)
    n_tr, n_sc, n_cf, n_te = 220, 150, 150, 250
    d = 5
    n_ext = 5

    def _split(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = rng.normal(0.0, 1.0, size=(n, d))
        E = rng.normal(0.0, 1.0, size=(n, n_ext))
        noise = rng.normal(0.0, 0.25, size=n)

        # ---- TRAINING FAMILIES ----
        if family == "local_nonlinear":
            y = 0.8 * X[:, 0] + 1.6 * (X[:, 0] * X[:, 1]) + 0.9 * (X[:, 2] ** 2 - 1.0) + noise
        elif family == "hidden_external_Z":
            E[:, 0] = rng.choice([-1.0, 1.0], size=n)
            E[:, 1] = rng.normal(0.0, 1.0, size=n)
            y = 1.45 * E[:, 0] + 0.85 * E[:, 1] + noise
        elif family == "pure_noise_stop":
            y = 1.3 * rng.choice([-1.0, 1.0], size=n) + rng.normal(0.0, 0.4, size=n)
        elif family == "formulation_warp":
            s = 0.9 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2]
            y = 0.45 * s + 0.55 * s * np.abs(s) + 0.9 + noise
        elif family == "coupled_local_plus_ext":
            y = 0.7 * X[:, 0] + 1.45 * (X[:, 0] * X[:, 1]) + 1.35 * E[:, 0] + noise
        elif family == "partial_X_plus_ext":
            # Realistic partial-explanation regime: linear X explains ~35% variance AND external sources explain another ~45%!
            y = 0.9 * X[:, 0] - 0.7 * X[:, 1] + 1.25 * E[:, 0] + 0.95 * E[:, 1] + noise

        # ---- FRESH UNSEEN TRANSFER TEST FAMILIES ----
        elif family == "unseen_local_xor":
            # Fresh sign-parity interaction inside X + 5 plausible distractors
            X = rng.choice([-1.0, 1.0], size=(n, d)) + rng.normal(0.0, 0.15, size=(n, d))
            y = 0.6 * X[:, 0] + 1.75 * np.sign(X[:, 1]) * np.sign(X[:, 2]) + noise
        elif family == "unseen_hidden_sign_Z":
            # Astra's exact paired World 1: X, Z independent fair signs, Y = 1.6*Z
            X = rng.choice([-1.0, 1.0], size=(n, d))
            E[:, 0] = rng.choice([-1.0, 1.0], size=n)
            for k in range(1, n_ext):
                E[:, k] = rng.choice([-1.0, 1.0], size=n)
            y = 1.6 * E[:, 0] + rng.normal(0.0, 0.2, size=n)
        elif family == "unseen_pure_noise_paired":
            # Astra's exact paired World 2: IDENTICAL (X, Y) marginal distribution to World 1, pure noise!
            X = rng.choice([-1.0, 1.0], size=(n, d))
            for k in range(n_ext):
                E[:, k] = rng.choice([-1.0, 1.0], size=n)
            y = 1.6 * rng.choice([-1.0, 1.0], size=n) + rng.normal(0.0, 0.2, size=n)
        elif family == "unseen_correlated_suppressor":
            # Lean ParallelEKITheory Theorem 7: strongly correlated E[:,0], E[:,1] with contrast y = 2.0*(s0 - s1)
            shared = rng.normal(0.0, 1.5, size=n)
            d_sig = rng.normal(0.0, 0.75, size=n)
            E[:, 0] = shared + d_sig
            E[:, 1] = shared - d_sig
            y = 1.3 * (E[:, 0] - E[:, 1]) + noise  # = 2.6 * d_sig; each marginal alone is heavily diluted by shared!
        elif family == "unseen_formulation_cubic":
            # Fresh cubic target distortion + measurement offset (no external signal)
            s = 0.85 * X[:, 1] - 0.75 * X[:, 3]
            y = 0.35 * s + 0.42 * (s ** 3) - 1.1 + noise
        elif family == "unseen_coupled_multi":
            # Coupled local x2*x4 + TWO orthogonal external sources E[:,0], E[:,1] + 3 distractors
            y = 0.6 * X[:, 2] + 1.40 * (X[:, 2] * X[:, 4]) + 1.25 * E[:, 0] + 1.10 * E[:, 1] + noise
        else:
            raise ValueError(f"Unknown family={family!r}")
        return X, E, y

    Xtr, Etr, ytr = _split(n_tr)
    Xsc, Esc, ysc = _split(n_sc)
    Xcf, Ecf, ycf = _split(n_cf)
    Xte, Ete, yte = _split(n_te)

    perm = rng.permutation(n_ext)
    pillars, orig_names = _build_ext_pillars(Xtr, Xsc, Xcf, Xte, Etr, Esc, Ecf, Ete, prefix=tool_prefix, perm=perm)

    # True helpful human hint for prompted arms B and D (NEVER visible to A or C!)
    hint_map: Dict[str, Tuple[str, Optional[List[str]]]] = {
        "local_nonlinear": ("local_rules", None),
        "hidden_external_Z": ("representation", [orig_names[0], orig_names[1]]),
        "pure_noise_stop": ("stop", None),
        "formulation_warp": ("formulation", None),
        "coupled_local_plus_ext": ("representation", [orig_names[0]]),
        "partial_X_plus_ext": ("probe_decoy", [orig_names[0], orig_names[1]]),
        "unseen_local_xor": ("local_rules", None),
        "unseen_hidden_sign_Z": ("representation", [orig_names[0]]),
        "unseen_pure_noise_paired": ("stop", None),
        "unseen_correlated_suppressor": ("representation", [orig_names[0], orig_names[1]]),
        "unseen_formulation_cubic": ("formulation", None),
        "unseen_coupled_multi": ("representation", [orig_names[0], orig_names[1]]),
    }
    h_act, h_srcs = hint_map[family]

    return TaskBundle(
        task_id=f"{family}_{seed}",
        family=family,
        X_train=Xtr, y_train=ytr,
        X_screen=Xsc, y_screen=ysc,
        X_confirm=Xcf, y_confirm=ycf,
        X_test=Xte, y_test=yte,
        catalogue=pillars,
        human_hint_action=h_act,
        human_hint_sources=h_srcs,
    )


def paired_contrast(a_vals: np.ndarray, b_vals: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Compute paired difference `a - b` with SE, 95% bootstrap CI, and win fraction."""
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = len(diff)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(max(n, 1))) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return {
        "mean_diff": round(mean, 5),
        "se": round(se, 5),
        "ci95_lo": round(ci_lo, 5),
        "ci95_hi": round(ci_hi, 5),
        "frac_positive": round(float(np.mean(diff > 1e-9)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== H-ASA 2x2 SYNTHETIC FALSIFICATION BENCHMARK ===", flush=True)

    # 1. Generate 60 training missions across 5 diverse training families (tool prefix `train_tool`)
    train_families = [
        "local_nonlinear",
        "hidden_external_Z",
        "pure_noise_stop",
        "formulation_warp",
        "coupled_local_plus_ext",
    ]
    train_tasks: List[TaskBundle] = []
    for f_idx, fam in enumerate(train_families):
        for k in range(12):
            train_tasks.append(make_synthetic_task(fam, SEED + 1000 * f_idx + k, tool_prefix="train_tool"))

    print(f"[1/4] Collecting counterfactual + human-hint experiences on {len(train_tasks)} training missions...", flush=True)
    exps = collect_director_training_experience(
        train_tasks,
        budget_units=BUDGET_UNITS,
        cost_weight=COST_WEIGHT,
        cat_threshold=CAT_THRESHOLD,
        seed=SEED,
    )
    director = SelfAbstractingDirector(
        kraft_alpha=0.05,
        max_terms_per_rule=5,
        stop_safety_margin=0.005,
        use_hint_feature=False,  # Strictly tool-name-invariant & hint-free rules for Arm C!
        seed=SEED,
    )
    for e in exps:
        director.log_experience(e)
    critic_reports = director.fit_and_self_abstract(n_adversarial_rounds=3)
    director.freeze()
    print(f"      Director trained & FROZEN ({director.total_description_bits():.1f} bits; "
          f"critic mean_regret {critic_reports[0].mean_regret:.4f} -> {critic_reports[-1].mean_regret:.4f}).", flush=True)

    # 2. Generate 120 FRESH, UNSEEN test missions across 6 unfamiliar families with OPAQUE RENAMED tools!
    test_families = [
        "unseen_local_xor",
        "unseen_hidden_sign_Z",
        "unseen_pure_noise_paired",
        "unseen_correlated_suppressor",
        "unseen_formulation_cubic",
        "unseen_coupled_multi",
    ]
    test_tasks: List[TaskBundle] = []
    for f_idx, fam in enumerate(test_families):
        for k in range(20):
            test_tasks.append(make_synthetic_task(fam, SEED + 50_000 + 1000 * f_idx + k, tool_prefix="opaque_tool"))

    # Create deterministic shuffled (misleading!) hints across test tasks for ShuffledHint controls
    shuf_rng = np.random.default_rng(SEED + 777)
    wrong_action_pool = ["local_rules", "representation", "formulation", "stop"]
    shuffled_hints: List[Tuple[str, Optional[List[str]]]] = []
    for t in test_tasks:
        alts = [a for a in wrong_action_pool if a != t.human_hint_action]
        w_act = str(alts[int(shuf_rng.integers(0, len(alts)))])
        # Pick wrong distractor source if w_act == "representation"
        w_srcs = [t.catalogue[-1].name] if w_act == "representation" else None
        shuffled_hints.append((w_act, w_srcs))

    arms = [
        "A0_restricted_flat",
        "A_flat_neutral",
        "B_flat_hint",
        "C_hasa_neutral",
        "D_hasa_hint",
        "FixedHeuristic",
        "RandomRouting",
        "JointRefitAll",
        "B_shuffled_hint",
        "D_shuffled_hint",
    ]

    print(f"[2/4] Running {len(arms)} matched arms across {len(test_tasks)} unseen test tasks (paired seeds)...", flush=True)
    outcomes_by_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    for t_idx, task in enumerate(test_tasks):
        w_act, w_srcs = shuffled_hints[t_idx]
        for arm in arms:
            res = run_policy_arm(
                task,
                arm=arm,
                budget_units=BUDGET_UNITS,
                cost_weight=COST_WEIGHT,
                cat_threshold=CAT_THRESHOLD,
                director=director if arm in ("C_hasa_neutral", "D_hasa_hint", "D_shuffled_hint") else None,
                hint_override_action=w_act if arm in ("B_shuffled_hint", "D_shuffled_hint") else None,
                hint_override_sources=w_srcs if arm in ("B_shuffled_hint", "D_shuffled_hint") else None,
                seed=SEED + 90_000 + t_idx,
            )
            outcomes_by_arm[arm].append(res.to_dict())
        if (t_idx + 1) % 30 == 0:
            print(f"      Completed {t_idx + 1}/{len(test_tasks)} test tasks ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 3. Aggregate scoreboards, per-family breakdowns, and Astra's exact paired contrasts!
    print("[3/4] Computing aggregate scoreboards, per-family breakdowns, and paired bootstrap contrasts...", flush=True)
    summary_by_arm: Dict[str, Dict[str, Any]] = {}
    per_family_by_arm: Dict[str, Dict[str, Dict[str, float]]] = {fam: {} for fam in test_families}

    for arm in arms:
        rows = outcomes_by_arm[arm]
        maes = np.array([r["test_mae"] for r in rows])
        utils = np.array([r["net_utility"] for r in rows])
        cats = np.array([r["test_cat_rate"] for r in rows])
        costs = np.array([r["total_action_cost"] for r in rows])
        bits = np.array([r["champion_struct_bits"] for r in rows])
        walls = np.array([r["wall_seconds"] for r in rows])
        summary_by_arm[arm] = {
            "mean_test_mae": round(float(np.mean(maes)), 5),
            "se_test_mae": round(float(np.std(maes, ddof=1) / np.sqrt(len(maes))), 5),
            "mean_net_utility": round(float(np.mean(utils)), 5),
            "se_net_utility": round(float(np.std(utils, ddof=1) / np.sqrt(len(utils))), 5),
            "mean_cat_rate": round(float(np.mean(cats)), 5),
            "mean_cat_resistance": round(float(1.0 - np.mean(cats)), 5),
            "mean_action_cost": round(float(np.mean(costs)), 4),
            "mean_struct_bits": round(float(np.mean(bits)), 2),
            "mean_wall_ms": round(float(1000.0 * np.mean(walls)), 2),
        }
        for fam in test_families:
            frows = [r for r in rows if r["family"] == fam]
            per_family_by_arm[fam][arm] = {
                "mae": round(float(np.mean([r["test_mae"] for r in frows])), 4),
                "net_utility": round(float(np.mean([r["net_utility"] for r in frows])), 4),
                "cat_rate": round(float(np.mean([r["test_cat_rate"] for r in frows])), 4),
                "cost": round(float(np.mean([r["total_action_cost"] for r in frows])), 3),
            }

    def _arr(arm: str, key: str) -> np.ndarray:
        return np.array([r[key] for r in outcomes_by_arm[arm]], dtype=np.float64)

    # Exact Astra Page 3b contrasts (for MAE: lower is better, so A - C > 0 means C beat A!;
    # for net_utility: higher is better, so C - A > 0 means C beat A!)
    contrasts = {
        "mae_A0_minus_A_access_gain": paired_contrast(_arr("A0_restricted_flat", "test_mae"), _arr("A_flat_neutral", "test_mae"), seed=1),
        "mae_A_minus_C_hierarchy_no_hint": paired_contrast(_arr("A_flat_neutral", "test_mae"), _arr("C_hasa_neutral", "test_mae"), seed=2),
        "mae_B_minus_D_hierarchy_with_hint": paired_contrast(_arr("B_flat_hint", "test_mae"), _arr("D_hasa_hint", "test_mae"), seed=3),
        "mae_A_minus_B_hint_gain_flat": paired_contrast(_arr("A_flat_neutral", "test_mae"), _arr("B_flat_hint", "test_mae"), seed=4),
        "mae_C_minus_D_hint_gain_hasa": paired_contrast(_arr("C_hasa_neutral", "test_mae"), _arr("D_hasa_hint", "test_mae"), seed=5),
        "mae_B_minus_C_unaided_hasa_vs_prompted_flat": paired_contrast(_arr("B_flat_hint", "test_mae"), _arr("C_hasa_neutral", "test_mae"), seed=6),
        "mae_FixedHeur_minus_C": paired_contrast(_arr("FixedHeuristic", "test_mae"), _arr("C_hasa_neutral", "test_mae"), seed=7),
        "mae_Random_minus_C": paired_contrast(_arr("RandomRouting", "test_mae"), _arr("C_hasa_neutral", "test_mae"), seed=8),
        "mae_JointRefit_minus_C": paired_contrast(_arr("JointRefitAll", "test_mae"), _arr("C_hasa_neutral", "test_mae"), seed=9),
        "mae_Bshuf_minus_Dshuf_misleading_hint_robustness": paired_contrast(_arr("B_shuffled_hint", "test_mae"), _arr("D_shuffled_hint", "test_mae"), seed=10),
        "utility_C_minus_A_hierarchy_no_hint": paired_contrast(_arr("C_hasa_neutral", "net_utility"), _arr("A_flat_neutral", "net_utility"), seed=11),
        "utility_C_minus_B_unaided_hasa_vs_prompted_flat": paired_contrast(_arr("C_hasa_neutral", "net_utility"), _arr("B_flat_hint", "net_utility"), seed=12),
        "utility_C_minus_FixedHeur": paired_contrast(_arr("C_hasa_neutral", "net_utility"), _arr("FixedHeuristic", "net_utility"), seed=13),
        "utility_C_minus_JointRefit": paired_contrast(_arr("C_hasa_neutral", "net_utility"), _arr("JointRefitAll", "net_utility"), seed=14),
        "utility_D_minus_B_hierarchy_with_hint": paired_contrast(_arr("D_hasa_hint", "net_utility"), _arr("B_flat_hint", "net_utility"), seed=15),
        "utility_Dshuf_minus_Bshuf_misleading_hint": paired_contrast(_arr("D_shuffled_hint", "net_utility"), _arr("B_shuffled_hint", "net_utility"), seed=16),
    }

    # Empirical Value of Directing V_learned = E[net_utility(C)] - max_fixed_single_arm_utility
    fixed_single_arms = ["A_flat_neutral", "FixedHeuristic", "JointRefitAll"]
    best_fixed_util = max(summary_by_arm[a]["mean_net_utility"] for a in fixed_single_arms)
    best_fixed_arm = max(fixed_single_arms, key=lambda a: summary_by_arm[a]["mean_net_utility"])
    v_learned = summary_by_arm["C_hasa_neutral"]["mean_net_utility"] - best_fixed_util

    payload = {
        "config": {
            "seed": SEED,
            "budget_units": BUDGET_UNITS,
            "cost_weight": COST_WEIGHT,
            "cat_threshold": CAT_THRESHOLD,
            "action_costs": DEFAULT_ACTION_COSTS,
            "n_train_tasks": len(train_tasks),
            "train_families": train_families,
            "n_test_tasks": len(test_tasks),
            "test_families": test_families,
            "wall_seconds_total": round(time.perf_counter() - t0, 2),
        },
        "director_summary": director.summary_dict(),
        "summary_by_arm": summary_by_arm,
        "per_family_by_arm": per_family_by_arm,
        "paired_contrasts": contrasts,
        "empirical_value_of_directing": {
            "best_fixed_baseline_arm": best_fixed_arm,
            "best_fixed_baseline_utility": round(best_fixed_util, 5),
            "learned_director_C_utility": summary_by_arm["C_hasa_neutral"]["mean_net_utility"],
            "V_learned_net_advantage": round(v_learned, 5),
        },
    }
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n[4/4] === SUMMARY SCOREBOARD (120 FRESH UNSEEN RENAMED-TOOL TASKS) ===", flush=True)
    for arm in arms:
        s = summary_by_arm[arm]
        print(
            f"  {arm:20s} | MAE={s['mean_test_mae']:.4f}±{s['se_test_mae']:.4f} "
            f"| NetUtil={s['mean_net_utility']:+.4f} | Cat={100*s['mean_cat_rate']:.2f}% "
            f"| Cost={s['mean_action_cost']:.2f} | Bits={s['mean_struct_bits']:.1f}",
            flush=True,
        )
    print("\nKey Paired Contrasts (MAE: positive = 2nd arm better; Utility: positive = 1st arm better):", flush=True)
    for k in (
        "mae_A0_minus_A_access_gain",
        "mae_A_minus_C_hierarchy_no_hint",
        "mae_B_minus_D_hierarchy_with_hint",
        "mae_B_minus_C_unaided_hasa_vs_prompted_flat",
        "mae_FixedHeur_minus_C",
        "mae_JointRefit_minus_C",
        "utility_C_minus_A_hierarchy_no_hint",
        "utility_C_minus_B_unaided_hasa_vs_prompted_flat",
        "utility_C_minus_FixedHeur",
        "utility_Dshuf_minus_Bshuf_misleading_hint",
    ):
        c = contrasts[k]
        print(f"  {k:48s}: {c['mean_diff']:+.4f} ± {c['se']:.4f}  95% CI [{c['ci95_lo']:+.4f}, {c['ci95_hi']:+.4f}]", flush=True)
    print(f"\nSaved -> {RESULTS_OUT}", flush=True)


if __name__ == "__main__":
    main()
