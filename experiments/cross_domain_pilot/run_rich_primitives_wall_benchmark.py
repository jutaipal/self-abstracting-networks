"""Head-to-Head Wall Benchmark: Automatic Log Lens + 1-Step Composition + Periodic Primitives.

Evaluates `SANSession(..., strategy={"interaction_order": 2, "rich_primitives": "on_demand"})`
on RAW physical / board measurements (zero manual log transforms, zero pre-engineered features)
against:
  - Previous SAN (post-BUG-001..004 baseline, `rich_primitives=False`), and
  - Matched PyTorch MLP (`f_BB_MLP`) from the cross-domain pilot,
plus matched permuted-label Null Controls (`NullFD`) across 3 seeds on all 6 target benchmarks:
  1. phys_b_gravity          (Raw Cartesian 2-body inverse-square gravity)
  2. astro_b_exoplanet_eqt   (Real NASA 6,041 Exoplanet Archive T_eq, host-disjoint)
  3. qm_b_bell_interference  (3D Bloch Bell-Singlet Born correlation, 2*pi OOD)
  4. qm_a_ising_gs           (6-Qubit TFIM ground energy, strong-field OOD)
  5. chess_a_krk_depth       (Real UCI 28,056 Chess KRK exact depth-of-win)
  6. astro_a_sdss_photoz     (Real SDSS DR17 6,000 galaxies photo-z, faint OOD safety check)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from san.session import SANSession, SessionBudget

from .astronomy import build_astronomy_tasks
from .chess_task import build_chess_tasks
from .harness import GroupAwareScaler
from .physics import build_physics_tasks
from .quantum import build_quantum_tasks

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "rich_primitives" / "wall_benchmark_results.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _units_for_task(task) -> List[str | None] | None:
    if task.feature_units is not None:
        return list(task.feature_units)
    if task.task_id == "phys_b_gravity":
        return ["mass", "mass", "len", "len", "len", "len", "noise1", "noise2"]
    if task.task_id == "qm_b_bell_interference":
        return ["vis", "rad_t", "rad_t", "rad_p", "rad_p", "noise1", "noise2"]
    if task.task_id == "qm_a_ising_gs":
        return ["J", "J", "J", "J", "J", "h", "bz", "noise1", "noise2"]
    return None


def _run_one_arm(task, *, rich_mode: Any, seed: int, max_rounds: int = 16) -> Dict[str, Any]:
    units = _units_for_task(task)
    # Keep continuous physics/quantum/astronomy tasks in RAW physical units (preserving positivity & radians);
    # center discrete Chess board coordinates identically to the cross-domain pilot harness!
    if task.task_id == "chess_a_krk_depth":
        sc = GroupAwareScaler(task.shared_scale_groups).fit(task.X_train)
        X_tr = sc.transform(task.X_train)
        X_va = sc.transform(task.X_val)
        X_id = sc.transform(task.X_test_id)
        X_ood = sc.transform(task.X_test_ood)
        units = ["board"] * X_tr.shape[1]
        strat = {
            "interaction_order": 2,
            "enable_hinge_pairs": True,
            "rich_primitives": rich_mode,
            "max_candidates": 40,
        }
    else:
        X_tr, X_va, X_id, X_ood = task.X_train, task.X_val, task.X_test_id, task.X_test_ood
        strat = {
            "interaction_order": 2,
            "rich_primitives": rich_mode,
            "max_candidates": 32,
        }
    t0 = time.perf_counter()
    sess = SANSession(
        X_tr,
        task.y_train,
        X_va,
        task.y_val,
        prior=None,
        feature_names=task.feature_names,
        feature_units=units,
        val_groups=task.val_groups,
        cat_threshold=task.cat_threshold,
        strategy=strat,
        budget=SessionBudget(max_rounds=max_rounds),
        seed=seed,
    )
    sess.run(max_rounds=max_rounds)
    dt = time.perf_counter() - t0
    m_id = sess.evaluate_test(X_id, task.y_test_id, rare_mask=task.rare_mask_id)
    m_ood = sess.evaluate_test(X_ood, task.y_test_ood)

    # Permuted-label Null Control (exact same data & strategy, shuffled y)
    rng = np.random.default_rng(seed + 55_000)
    y_tr_null = rng.permutation(task.y_train)
    y_va_null = rng.permutation(task.y_val)
    sn = SANSession(
        X_tr,
        y_tr_null,
        X_va,
        y_va_null,
        prior=None,
        feature_names=task.feature_names,
        feature_units=units,
        val_groups=task.val_groups,
        cat_threshold=task.cat_threshold,
        strategy=strat,
        budget=SessionBudget(max_rounds=max_rounds),
        seed=seed + 999,
    )
    sn.run(max_rounds=max_rounds)

    # Readable rule list
    rules = [
        f"{sp.feature_id} (w={float(w):+.3f})"
        for sp, w in zip(sess.active_features, sess.weights_)
    ]
    return {
        "seed": seed,
        "target_chart": sess.target_chart,
        "n_rules": len(sess.active_features),
        "rules": rules,
        "id_rmse": float(m_id["rmse"]),
        "id_r2": float(m_id["r2"]),
        "ood_rmse": float(m_ood["rmse"]),
        "ood_r2": float(m_ood["r2"]),
        "null_fd": int(len(sn.active_features) > 0),
        "null_n_rules": int(len(sn.active_features)),
        "null_chart": sn.target_chart,
        "wall_s": round(dt, 3),
    }


def main() -> None:
    pilot_prev = {
        t["task_id"]: t["summary"]
        for t in json.loads((ROOT / "results" / "cross_domain_pilot" / "pilot_all_domains_summary.json").read_text())["tasks"]
    }
    all_tasks = (
        build_physics_tasks()
        + build_quantum_tasks()
        + build_astronomy_tasks()
        + build_chess_tasks()
    )
    target_ids = [
        "phys_b_gravity",
        "astro_b_exoplanet_eqt",
        "qm_b_bell_interference",
        "qm_a_ising_gs",
        "chess_a_krk_depth",
        "astro_a_sdss_photoz",
    ]
    task_map = {t.task_id: t for t in all_tasks}
    seeds = [42, 137, 2026]

    out_rows: List[Dict[str, Any]] = []
    print(f"{'Task':24s} | {'Prev SAN ID/OOD':17s} | {'MLP ID/OOD':15s} | {'New Rich SAN ID/OOD':22s} | {'Chart':5s} | {'NullFD':6s}")
    print("-" * 108)
    for tid in target_ids:
        task = task_map[tid]
        prev_s = pilot_prev[tid]["SAN_Default_ASA"]
        mlp_s = pilot_prev[tid]["f_BB_MLP"]
        runs_rich = [_run_one_arm(task, rich_mode="on_demand", seed=sd) for sd in seeds]
        id_rmse_m = float(np.mean([r["id_rmse"] for r in runs_rich]))
        id_r2_m = float(np.mean([r["id_r2"] for r in runs_rich]))
        ood_rmse_m = float(np.mean([r["ood_rmse"] for r in runs_rich]))
        ood_r2_m = float(np.mean([r["ood_r2"] for r in runs_rich]))
        null_fd = sum(r["null_fd"] for r in runs_rich)
        charts = sorted({r["target_chart"] for r in runs_rich})
        chart_s = "/".join(charts)

        print(
            f"{tid:24s} | "
            f"{prev_s['id']['rmse']:.4f} / {prev_s['ood']['rmse']:.4f}   | "
            f"{mlp_s['id']['rmse']:.4f} / {mlp_s['ood']['rmse']:.4f} | "
            f"{id_rmse_m:.4f} ({id_r2_m:+.3f}) / {ood_rmse_m:.4f} | "
            f"{chart_s:5s} | {null_fd}/{len(seeds)}"
        )
        print(f"   sample rules (seed 42): {runs_rich[0]['rules'][:6]}")
        out_rows.append({
            "task_id": tid,
            "title": task.title,
            "data_source": task.data_source,
            "prev_san_id_rmse": float(prev_s["id"]["rmse"]),
            "prev_san_id_r2": float(prev_s["id"]["r2"]),
            "prev_san_ood_rmse": float(prev_s["ood"]["rmse"]),
            "prev_san_ood_r2": float(prev_s["ood"]["r2"]),
            "mlp_id_rmse": float(mlp_s["id"]["rmse"]),
            "mlp_id_r2": float(mlp_s["id"]["r2"]),
            "mlp_ood_rmse": float(mlp_s["ood"]["rmse"]),
            "mlp_ood_r2": float(mlp_s["ood"]["r2"]),
            "rich_san_id_rmse": round(id_rmse_m, 5),
            "rich_san_id_r2": round(id_r2_m, 4),
            "rich_san_ood_rmse": round(ood_rmse_m, 5),
            "rich_san_ood_r2": round(ood_r2_m, 4),
            "rich_san_null_fd": int(null_fd),
            "rich_san_null_total": len(seeds),
            "charts": charts,
            "mean_n_rules": round(float(np.mean([r["n_rules"] for r in runs_rich])), 2),
            "runs": runs_rich,
        })

    OUT_PATH.write_text(json.dumps({"seeds": seeds, "tasks": out_rows}, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results -> {OUT_PATH}")


if __name__ == "__main__":
    main()
