"""Retrospective Real-Data MegaScale Cluster-Disjoint Transfer Benchmark for Recursive H-ASA.

Strictly adheres to Astra's independent design review (Pages 2–3):
  - Uses ONLY the 18 strictly ThermoStack-cluster-disjoint MegaScale proteins (`13` disjoint
    WT_clusters, `19,784` variants) — zero upstream cluster overlap!
  - Holds 7 protein clusters (`9` proteins) completely untouched outside EVERY round of model
    fitting AND Director policy selection!
  - Tests TWO frozen `SelfAbstractingDirector` policies with opaque renamed tools & ZERO hints:
      1. `C_hasa_synth_zeroshot`: Director trained ONLY on synthetic tasks (zero protein data!),
         testing true cross-domain transfer of learned research-directing rules!
      2. `C_hasa_cluster_transfer`: Director trained strictly on the 6 disjoint training protein
         clusters, frozen, and evaluated on the 7 untouched test protein clusters!
  - Evaluates BOTH real protein tasks AND matched real-structure null/decoy-only controls (where
    intervening is harmful and stopping is optimal!), plus Pareto frontier retention
    (accuracy vs. interpretability vs. catastrophic errors `|e| > 2 kcal/mol`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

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
from experiments.run_hasa_2x2_synthetic_benchmark import make_synthetic_task, paired_contrast

PARQUET_PATH = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data/mission2_all_models_with_thermostack.parquet")
RESULTS_OUT = REPO_ROOT / "results" / "hasa_megascale_retrospective_benchmark.json"
SEED = 2026
BUDGET_UNITS = 2.10
COST_WEIGHT = 0.04   # kcal/mol per action unit (explicitly pre-registered!)
CAT_THRESHOLD = 2.0


def build_protein_task(
    df_prot: pd.DataFrame,
    *,
    task_id: str,
    regime: str,               # "real_full" | "real_core_focus" | "real_decoy_only" | "real_null_noise"
    tool_prefix: str,
    seed: int,
) -> TaskBundle:
    """Create a strictly leakage-free TaskBundle from one held-out MegaScale protein."""
    rng = np.random.default_rng(seed)
    n = len(df_prot)
    perm_rows = rng.permutation(n)
    df_p = df_prot.iloc[perm_rows].reset_index(drop=True)

    # Local biophysical descriptors available to inner ASA (4 core 3D features)
    X_all = df_p[["cn_8A", "d_volume", "d_hydropathy", "plddt"]].to_numpy(dtype=np.float64)
    # Standardize using train split only (below)
    y_raw = df_p["y_true"].to_numpy(dtype=np.float64)
    if regime == "real_null_noise":
        # Matched pure-noise control on real 3D protein coordinates: permute y completely!
        y_all = y_raw[rng.permutation(n)]
    else:
        y_all = y_raw.copy()

    # Split mutations strictly into train (35%), screen (20%), confirm (20%), locked test (25%)
    i1 = int(0.35 * n)
    i2 = int(0.55 * n)
    i3 = int(0.75 * n)

    mu_x = np.mean(X_all[:i1], axis=0)
    sd_x = np.std(X_all[:i1], axis=0) + 1e-8
    X_std = (X_all - mu_x) / sd_x

    Xtr, Xsc, Xcf, Xte = (
        np.ascontiguousarray(X_std[:i1]),
        np.ascontiguousarray(X_std[i1:i2]),
        np.ascontiguousarray(X_std[i2:i3]),
        np.ascontiguousarray(X_std[i3:]),
    )
    ytr, ysc, ycf, yte = y_all[:i1], y_all[i1:i2], y_all[i2:i3], y_all[i3:]

    # External catalogue: real pretrained models + suppressed distractor + matched noise decoys
    p_mpnn = df_p["pred_Published_ThermoMPNN"].to_numpy(dtype=np.float64)
    p_esm = df_p["pred_Published_ESM3dG"].to_numpy(dtype=np.float64)
    p_ts3d = df_p["pred_ThermoStack_A2_3D"].to_numpy(dtype=np.float64)
    p_dpo = df_p["pred_Published_ProteinDPO"].to_numpy(dtype=np.float64)
    decoy1 = p_mpnn[rng.permutation(n)]
    decoy2 = rng.normal(float(np.mean(ytr)), float(np.std(ytr)), size=n)

    if regime == "real_decoy_only":
        # Stress test: all external tools are irrelevant distractors (only local biophysical X works!)
        raw_sources = [
            ("decoy_a", decoy1, 10.0),
            ("decoy_b", decoy2, 10.0),
            ("decoy_c", p_esm[rng.permutation(n)], 10.0),
            ("decoy_d", p_ts3d[rng.permutation(n)], 10.0),
            ("dpo_suppressed", p_dpo[rng.permutation(n)], 10.0),
        ]
        real_names_orig: List[str] = []
        hint_act = "local_rules"
    else:
        raw_sources = [
            ("ts_a2_3d", p_ts3d, 14.0),
            ("esm3dg", p_esm, 14.0),
            ("thermompnn", p_mpnn, 12.0),
            ("dpo_suppressed", p_dpo, 10.0),
            ("decoy_perm", decoy1, 10.0),
            ("decoy_gauss", decoy2, 10.0),
        ]
        real_names_orig = ["ts_a2_3d", "esm3dg"]
        hint_act = "stop" if regime == "real_null_noise" else "representation"

    # Permute order & rename to opaque IDs so tool names/positions NEVER leak identity!
    order = rng.permutation(len(raw_sources))
    E_mat = np.column_stack([raw_sources[idx][1] for idx in order])
    lookup = {
        Xtr.tobytes(): E_mat[:i1],
        Xsc.tobytes(): E_mat[i1:i2],
        Xcf.tobytes(): E_mat[i2:i3],
        Xte.tobytes(): E_mat[i3:],
    }

    pillars: List[ExternalEKIPillar] = []
    hint_sources: List[str] = []
    for pos, orig_idx in enumerate(order):
        orig_tag, _, sbits = raw_sources[orig_idx]
        nm = f"{tool_prefix}_{pos}"
        if orig_tag in real_names_orig:
            hint_sources.append(nm)

        def _mk(c: int):
            def _fn(X_in: np.ndarray) -> np.ndarray:
                arr = np.ascontiguousarray(X_in, dtype=np.float64)
                return lookup[arr.tobytes()][:, c]
            return _fn

        pillars.append(ExternalEKIPillar(name=nm, predictor_fn=_mk(pos), n_params=4, struct_bits=sbits))

    return TaskBundle(
        task_id=task_id,
        family=regime,
        X_train=Xtr, y_train=ytr,
        X_screen=Xsc, y_screen=ysc,
        X_confirm=Xcf, y_confirm=ycf,
        X_test=Xte, y_test=yte,
        catalogue=pillars,
        human_hint_action=hint_act,
        human_hint_sources=hint_sources if (hint_act == "representation" and hint_sources) else None,
    )


def main() -> None:
    t0 = time.perf_counter()
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Missing cached MegaScale parquet: {PARQUET_PATH}")

    print("=== RETROSPECTIVE REAL-DATA MEGASCALE CLUSTER-DISJOINT H-ASA BENCHMARK ===", flush=True)
    df = pd.read_parquet(PARQUET_PATH)
    overlap_clusters = {"9", "HEEH", "HHH", "hall"}
    disj = df[~df["WT_cluster"].astype(str).isin(overlap_clusters)].copy()
    clusters = sorted(disj["WT_cluster"].astype(str).unique().tolist())

    # Strictly disjoint cluster split: 6 training clusters vs 7 untouched held-out test clusters!
    tr_clusters = set(clusters[:6])
    te_clusters = set(clusters[6:])
    assert tr_clusters.isdisjoint(te_clusters)
    tr_prots = sorted(disj[disj["WT_cluster"].astype(str).isin(tr_clusters)]["WT_name"].unique().tolist())
    te_prots = sorted(disj[disj["WT_cluster"].astype(str).isin(te_clusters)]["WT_name"].unique().tolist())
    print(f"Disjoint cluster split: {len(tr_clusters)} train clusters ({len(tr_prots)} prots) vs. "
          f"{len(te_clusters)} UNTOUCHED test clusters ({len(te_prots)} prots).", flush=True)

    # 1. Train Director #1 strictly on synthetic tasks (ZERO protein training data!)
    print("[1/4] Training Cross-Domain Director (synthetic tasks ONLY, zero MegaScale data)...", flush=True)
    synth_fams = ["local_nonlinear", "hidden_external_Z", "pure_noise_stop", "formulation_warp", "coupled_local_plus_ext"]
    synth_tasks = [make_synthetic_task(fam, SEED + 200 * fi + k, tool_prefix="synth_tool") for fi, fam in enumerate(synth_fams) for k in range(10)]
    synth_exps = collect_director_training_experience(synth_tasks, budget_units=BUDGET_UNITS, cost_weight=COST_WEIGHT, cat_threshold=CAT_THRESHOLD, seed=SEED)
    dir_synth = SelfAbstractingDirector(kraft_alpha=0.05, max_terms_per_rule=5, stop_safety_margin=0.005, use_hint_feature=False, seed=SEED)
    for e in synth_exps:
        dir_synth.log_experience(e)
    dir_synth.fit_and_self_abstract(n_adversarial_rounds=3)
    dir_synth.freeze()

    # 2. Train Director #2 strictly on the 6 disjoint MegaScale training clusters (real + decoy_only + null_noise)
    print("[2/4] Training Cluster-Disjoint Protein Director (6 train clusters only, then FROZEN)...", flush=True)
    prot_train_tasks: List[TaskBundle] = []
    for pi, pname in enumerate(tr_prots):
        sub = disj[disj["WT_name"] == pname]
        for r_idx, reg in enumerate(("real_full", "real_decoy_only", "real_null_noise")):
            prot_train_tasks.append(build_protein_task(sub, task_id=f"tr_{pname}_{reg}", regime=reg, tool_prefix="tr_prot_tool", seed=SEED + 300 + pi * 10 + r_idx))
    prot_exps = collect_director_training_experience(prot_train_tasks, budget_units=BUDGET_UNITS, cost_weight=COST_WEIGHT, cat_threshold=CAT_THRESHOLD, seed=SEED + 1)
    dir_prot = SelfAbstractingDirector(kraft_alpha=0.05, max_terms_per_rule=5, stop_safety_margin=0.005, use_hint_feature=False, seed=SEED + 1)
    for e in prot_exps:
        dir_prot.log_experience(e)
    dir_prot.fit_and_self_abstract(n_adversarial_rounds=3)
    dir_prot.freeze()

    # 3. Build untouched held-out test suite on the 7 UNTOUCHED test clusters (real + decoy_only + null_noise)
    test_tasks: List[TaskBundle] = []
    for pi, pname in enumerate(te_prots):
        sub = disj[disj["WT_name"] == pname]
        for r_idx, reg in enumerate(("real_full", "real_decoy_only", "real_null_noise")):
            test_tasks.append(build_protein_task(sub, task_id=f"te_{pname}_{reg}", regime=reg, tool_prefix="opaque_prot_tool", seed=SEED + 70_000 + pi * 10 + r_idx))

    shuf_rng = np.random.default_rng(SEED + 888)
    wrong_pool = ["local_rules", "representation", "formulation", "stop"]
    shuf_hints = []
    for t in test_tasks:
        alts = [a for a in wrong_pool if a != t.human_hint_action]
        wa = str(alts[int(shuf_rng.integers(0, len(alts)))])
        ws = [t.catalogue[-1].name] if wa == "representation" else None
        shuf_hints.append((wa, ws))

    arms = [
        "A0_restricted_flat",
        "A_flat_neutral",
        "B_flat_hint",
        "C_hasa_synth_zeroshot",
        "C_hasa_cluster_transfer",
        "D_hasa_hint",
        "FixedHeuristic",
        "RandomRouting",
        "JointRefitAll",
        "B_shuffled_hint",
        "D_shuffled_hint",
    ]
    print(f"[3/4] Evaluating {len(arms)} arms across {len(test_tasks)} untouched held-out protein tasks...", flush=True)
    outcomes: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    for ti, task in enumerate(test_tasks):
        wa, ws = shuf_hints[ti]
        for arm in arms:
            if arm == "C_hasa_synth_zeroshot":
                res = run_policy_arm(task, arm="C_hasa_neutral", budget_units=BUDGET_UNITS, cost_weight=COST_WEIGHT, cat_threshold=CAT_THRESHOLD, director=dir_synth, seed=SEED + 95_000 + ti)
                d = res.to_dict()
                d["arm"] = arm
            elif arm == "C_hasa_cluster_transfer":
                res = run_policy_arm(task, arm="C_hasa_neutral", budget_units=BUDGET_UNITS, cost_weight=COST_WEIGHT, cat_threshold=CAT_THRESHOLD, director=dir_prot, seed=SEED + 95_000 + ti)
                d = res.to_dict()
                d["arm"] = arm
            elif arm in ("D_hasa_hint", "D_shuffled_hint"):
                res = run_policy_arm(
                    task, arm=arm, budget_units=BUDGET_UNITS, cost_weight=COST_WEIGHT, cat_threshold=CAT_THRESHOLD,
                    director=dir_prot,
                    hint_override_action=wa if arm == "D_shuffled_hint" else None,
                    hint_override_sources=ws if arm == "D_shuffled_hint" else None,
                    seed=SEED + 95_000 + ti,
                )
                d = res.to_dict()
            else:
                res = run_policy_arm(
                    task, arm=arm, budget_units=BUDGET_UNITS, cost_weight=COST_WEIGHT, cat_threshold=CAT_THRESHOLD,
                    hint_override_action=wa if arm == "B_shuffled_hint" else None,
                    hint_override_sources=ws if arm == "B_shuffled_hint" else None,
                    seed=SEED + 95_000 + ti,
                )
                d = res.to_dict()
            outcomes[arm].append(d)

    # 4. Summarize overall & per-regime (real_full vs real_decoy_only vs real_null_noise)
    regimes = ["real_full", "real_decoy_only", "real_null_noise"]
    summary: Dict[str, Any] = {}
    by_regime: Dict[str, Dict[str, Any]] = {r: {} for r in regimes}
    for arm in arms:
        rows = outcomes[arm]
        summary[arm] = {
            "mean_test_mae": round(float(np.mean([r["test_mae"] for r in rows])), 5),
            "mean_net_utility": round(float(np.mean([r["net_utility"] for r in rows])), 5),
            "mean_cat_rate": round(float(np.mean([r["test_cat_rate"] for r in rows])), 5),
            "mean_action_cost": round(float(np.mean([r["total_action_cost"] for r in rows])), 4),
            "mean_struct_bits": round(float(np.mean([r["champion_struct_bits"] for r in rows])), 2),
        }
        for reg in regimes:
            frows = [r for r in rows if r["family"] == reg]
            by_regime[reg][arm] = {
                "mae": round(float(np.mean([r["test_mae"] for r in frows])), 4),
                "net_utility": round(float(np.mean([r["net_utility"] for r in frows])), 4),
                "cat_rate": round(float(np.mean([r["test_cat_rate"] for r in frows])), 4),
                "cost": round(float(np.mean([r["total_action_cost"] for r in frows])), 3),
            }

    def _arr(arm: str, key: str) -> np.ndarray:
        return np.array([r[key] for r in outcomes[arm]], dtype=np.float64)

    contrasts = {
        "utility_Csynth_minus_A": paired_contrast(_arr("C_hasa_synth_zeroshot", "net_utility"), _arr("A_flat_neutral", "net_utility"), seed=1),
        "utility_Cprot_minus_A": paired_contrast(_arr("C_hasa_cluster_transfer", "net_utility"), _arr("A_flat_neutral", "net_utility"), seed=2),
        "utility_Cprot_minus_B": paired_contrast(_arr("C_hasa_cluster_transfer", "net_utility"), _arr("B_flat_hint", "net_utility"), seed=3),
        "utility_Cprot_minus_FixedHeur": paired_contrast(_arr("C_hasa_cluster_transfer", "net_utility"), _arr("FixedHeuristic", "net_utility"), seed=4),
        "utility_D_minus_B": paired_contrast(_arr("D_hasa_hint", "net_utility"), _arr("B_flat_hint", "net_utility"), seed=5),
        "utility_Dshuf_minus_Bshuf": paired_contrast(_arr("D_shuffled_hint", "net_utility"), _arr("B_shuffled_hint", "net_utility"), seed=6),
        "mae_A_minus_Cprot": paired_contrast(_arr("A_flat_neutral", "test_mae"), _arr("C_hasa_cluster_transfer", "test_mae"), seed=7),
        "mae_A_minus_Csynth": paired_contrast(_arr("A_flat_neutral", "test_mae"), _arr("C_hasa_synth_zeroshot", "test_mae"), seed=8),
    }

    payload = {
        "config": {
            "seed": SEED,
            "budget_units": BUDGET_UNITS,
            "cost_weight": COST_WEIGHT,
            "cat_threshold": CAT_THRESHOLD,
            "train_clusters": sorted(tr_clusters),
            "test_clusters": sorted(te_clusters),
            "train_proteins": tr_prots,
            "test_proteins": te_prots,
            "n_test_tasks": len(test_tasks),
            "wall_seconds": round(time.perf_counter() - t0, 2),
        },
        "director_synth_zeroshot": dir_synth.summary_dict(),
        "director_protein_disjoint": dir_prot.summary_dict(),
        "summary_by_arm": summary,
        "by_regime": by_regime,
        "paired_contrasts": contrasts,
    }
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n[4/4] === RETROSPECTIVE MEGASCALE UNTOUCHED-CLUSTER SCOREBOARD ===", flush=True)
    for arm in arms:
        s = summary[arm]
        print(
            f"  {arm:24s} | MAE={s['mean_test_mae']:.4f} | NetUtil={s['mean_net_utility']:+.4f} "
            f"| Cat={100*s['mean_cat_rate']:.2f}% | Cost={s['mean_action_cost']:.2f}",
            flush=True,
        )
    print("\nReal-Full 9 Untouched Proteins vs. Real-Null-Noise 9 Proteins:", flush=True)
    for arm in ("A0_restricted_flat", "A_flat_neutral", "B_flat_hint", "C_hasa_synth_zeroshot", "C_hasa_cluster_transfer", "D_hasa_hint", "FixedHeuristic", "JointRefitAll"):
        rf = by_regime["real_full"][arm]
        rd = by_regime["real_decoy_only"][arm]
        rn = by_regime["real_null_noise"][arm]
        print(
            f"  {arm:24s} | RealFull MAE={rf['mae']:.3f} (cost {rf['cost']:.2f}) "
            f"| DecoyOnly MAE={rd['mae']:.3f} (cost {rd['cost']:.2f}) "
            f"| NullNoise cost={rn['cost']:.2f} (util {rn['net_utility']:+.3f})",
            flush=True,
        )
    print(f"\nSaved -> {RESULTS_OUT}", flush=True)


if __name__ == "__main__":
    main()
