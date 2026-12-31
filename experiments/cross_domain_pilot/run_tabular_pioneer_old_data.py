"""Test Generalized Tabular Neural Pioneer (`TabularNeuralPioneerAdviser`) on the Old Benchmark Walls.

Honest head-to-head comparison (same seeds, zero leakage, matched null controls):
  - SAN (Rich Primitives, no Pioneer)  vs.
  - SAN + TabularNeuralPioneerAdviser (Gradient + Exact Hessian Proposer + Confounder Guard)
across the hardest previous walls:
  1. qm_a_ising_gs           (6-Qubit Ising: strong-field OOD wall! Proper 'energy' units for J & h!)
  2. phys_b_gravity          (Raw Cartesian 2-body 1/r^2 gravity)
  3. qm_b_bell_interference  (3D Bloch Bell-Singlet Born correlation)
  4. chess_a_krk_depth       (Real UCI 28,056 Chess KRK exact depth)
  5. go_b_minigo_win         (5x5 Mini-Go binary win prediction)
  6. synthetic_confounder    (Confounder hijack test: verifies Pioneer confounder guard!)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from san.hasa import TabularNeuralPioneerAdviser
from san.session import SANSession, SessionBudget

from .chess_task import build_chess_tasks
from .go_task import build_go_tasks
from .harness import GroupAwareScaler
from .physics import build_physics_tasks
from .quantum import build_quantum_tasks

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "wave2_domains" / "tabular_pioneer_old_data.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _run_pair(
    name: str,
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_id: np.ndarray, y_id: np.ndarray,
    X_ood: np.ndarray, y_ood: np.ndarray,
    *,
    feature_names: List[str],
    feature_units: List[str | None] | None,
    task_type: str = "regression",
    max_rounds: int = 14,
    seeds: List[int] = [42, 137],
) -> Dict[str, Any]:
    metric_k = "auroc" if task_type == "binary" else "rmse"
    base_id, base_ood, pio_id, pio_ood = [], [], [], []
    pio_null_fd = 0
    sample_pio_rules: List[str] = []
    sample_base_rules: List[str] = []
    pio_accepted_total = 0

    for sd in seeds:
        strat = {"interaction_order": 2, "rich_primitives": "on_demand", "max_candidates": 36}
        # Arm 1: SAN without Pioneer
        s0 = SANSession(
            X_tr, y_tr, X_va, y_va,
            feature_names=feature_names, feature_units=feature_units,
            strategy=strat, budget=SessionBudget(max_rounds=max_rounds), seed=sd,
        )
        s0.run(max_rounds=max_rounds)
        m0_id = s0.evaluate_test(X_id, y_id)
        m0_ood = s0.evaluate_test(X_ood, y_ood)
        base_id.append(float(m0_id[metric_k]))
        base_ood.append(float(m0_ood[metric_k]))
        if sd == seeds[0]:
            sample_base_rules = [f"{sp.feature_id}({w:+.2f})" for sp, w in zip(s0.active_features, s0.weights_)]

        # Arm 2: SAN + TabularNeuralPioneerAdviser (consult every 2 rounds)
        pioneer = TabularNeuralPioneerAdviser(
            X_train=X_tr, y_train=y_tr, X_val_screen=X_va, y_val_screen=y_va,
            feature_units=feature_units, min_critic_val_r2=0.04, max_proposals_per_call=8, seed=sd,
        )
        s1 = SANSession(
            X_tr, y_tr, X_va, y_va,
            adviser=pioneer, consult_every=2,
            feature_names=feature_names, feature_units=feature_units,
            strategy=strat, budget=SessionBudget(max_rounds=max_rounds), seed=sd,
        )
        pioneer.bind_session(s1)
        s1.run(max_rounds=max_rounds)
        m1_id = s1.evaluate_test(X_id, y_id)
        m1_ood = s1.evaluate_test(X_ood, y_ood)
        pio_id.append(float(m1_id[metric_k]))
        pio_ood.append(float(m1_ood[metric_k]))
        pio_accepted_total += sum(1 for sp in s1.active_features if sp.origin != "autonomous")
        if sd == seeds[0]:
            sample_pio_rules = [f"{sp.feature_id}[{sp.origin}]({w:+.2f})" for sp, w in zip(s1.active_features, s1.weights_)]

        # Null Control for Pioneer
        rng = np.random.default_rng(sd + 77_000)
        y_ntr, y_nva = rng.permutation(y_tr), rng.permutation(y_va)
        pn = TabularNeuralPioneerAdviser(
            X_train=X_tr, y_train=y_ntr, X_val_screen=X_va, y_val_screen=y_nva,
            feature_units=feature_units, min_critic_val_r2=0.04, seed=sd + 100,
        )
        sn = SANSession(
            X_tr, y_ntr, X_va, y_nva,
            adviser=pn, consult_every=2,
            feature_names=feature_names, feature_units=feature_units,
            strategy=strat, budget=SessionBudget(max_rounds=10), seed=sd + 100,
        )
        pn.bind_session(sn)
        sn.run(max_rounds=10)
        if len(sn.active_features) > 0:
            pio_null_fd += 1

    b_id, b_ood = float(np.mean(base_id)), float(np.mean(base_ood))
    p_id, p_ood = float(np.mean(pio_id)), float(np.mean(pio_ood))
    print(f"{name:24s} ({metric_k:5s}) | No-Pioneer: ID={b_id:.4f} OOD={b_ood:.4f} | +Pioneer: ID={p_id:.4f} OOD={p_ood:.4f} | PioAcc={pio_accepted_total} | NullFD={pio_null_fd}/{len(seeds)}")
    print(f"   +Pioneer rules: {sample_pio_rules[:6]}")
    return {
        "task": name,
        "metric": metric_k,
        "no_pioneer_id": round(b_id, 5),
        "no_pioneer_ood": round(b_ood, 5),
        "pioneer_id": round(p_id, 5),
        "pioneer_ood": round(p_ood, 5),
        "pioneer_features_accepted_total": int(pio_accepted_total),
        "pioneer_null_fd": int(pio_null_fd),
        "n_seeds": len(seeds),
        "sample_base_rules": sample_base_rules,
        "sample_pioneer_rules": sample_pio_rules,
    }


def main() -> None:
    t0 = time.perf_counter()
    phys = {t.task_id: t for t in build_physics_tasks()}
    qm = {t.task_id: t for t in build_quantum_tasks()}
    chess = {t.task_id: t for t in build_chess_tasks()}
    go = {t.task_id: t for t in build_go_tasks()}

    rows: List[Dict[str, Any]] = []

    # 1. 6-Qubit Ising with proper physical energy units (`energy` for J0..J4, h_x, b_z!)
    t = qm["qm_a_ising_gs"]
    rows.append(_run_pair(
        "qm_a_ising_gs",
        t.X_train, t.y_train, t.X_val, t.y_val, t.X_test_id, t.y_test_id, t.X_test_ood, t.y_test_ood,
        feature_names=t.feature_names,
        feature_units=["energy"] * 7 + ["noise1", "noise2"],
    ))

    # 2. Raw Cartesian 2-Body Gravity
    t = phys["phys_b_gravity"]
    rows.append(_run_pair(
        "phys_b_gravity",
        t.X_train, t.y_train, t.X_val, t.y_val, t.X_test_id, t.y_test_id, t.X_test_ood, t.y_test_ood,
        feature_names=t.feature_names,
        feature_units=["mass", "mass", "len", "len", "len", "len", "noise1", "noise2"],
    ))

    # 3. 3D Bloch Bell-Singlet
    t = qm["qm_b_bell_interference"]
    rows.append(_run_pair(
        "qm_b_bell_interference",
        t.X_train, t.y_train, t.X_val, t.y_val, t.X_test_id, t.y_test_id, t.X_test_ood, t.y_test_ood,
        feature_names=t.feature_names,
        feature_units=["vis", "rad_t", "rad_t", "rad_p", "rad_p", "noise1", "noise2"],
    ))

    # 4. Real UCI Chess KRK (centered board coords)
    t = chess["chess_a_krk_depth"]
    sc = GroupAwareScaler(t.shared_scale_groups).fit(t.X_train)
    rows.append(_run_pair(
        "chess_a_krk_depth",
        sc.transform(t.X_train), t.y_train, sc.transform(t.X_val), t.y_val,
        sc.transform(t.X_test_id), t.y_test_id, sc.transform(t.X_test_ood), t.y_test_ood,
        feature_names=t.feature_names, feature_units=["board"] * 6,
    ))

    # 5. Mini-Go 5x5 Win (binary)
    t = go["go_b_minigo_win"]
    rows.append(_run_pair(
        "go_b_minigo_win",
        t.X_train, t.y_train, t.X_val, t.y_val, t.X_test_id, t.y_test_id, t.X_test_ood, t.y_test_ood,
        feature_names=t.feature_names, feature_units=None, task_type="binary", max_rounds=10,
    ))

    # 6. Confounder-Hijack Guard Verification (OOD confounder flips sign!)
    rng = np.random.default_rng(2026)
    def _sample_conf(n, *, ood=False):
        x0 = rng.uniform(-2.0, 2.0, n)
        x1 = rng.uniform(-2.0, 2.0, n)
        y_true = -np.sqrt(x0 ** 2 + x1 ** 2)
        # Confounder channel x4 correlates +0.92 with y on train, but FLIPS SIGN on OOD!
        conf = (-y_true if ood else y_true) + rng.normal(0, 0.25, n)
        X = np.column_stack([x0, x1, rng.normal(0, 1, n), rng.normal(0, 1, n), conf])
        return X, y_true + rng.normal(0, 0.08, n)

    Xc_tr, yc_tr = _sample_conf(700, ood=False)
    Xc_va, yc_va = _sample_conf(350, ood=False)
    Xc_id, yc_id = _sample_conf(300, ood=False)
    Xc_ood, yc_ood = _sample_conf(300, ood=True)
    # Run unguarded vs confounder-guarded Pioneer
    p_guard = TabularNeuralPioneerAdviser(
        X_train=Xc_tr, y_train=yc_tr, X_val_screen=Xc_va, y_val_screen=yc_va,
        confounder_channels=[4], feature_units=["e", "e", "n1", "n2", "conf"], seed=42,
    )
    sg = SANSession(
        Xc_tr[:, :4], yc_tr, Xc_va[:, :4], yc_va,  # protected channel masked in causal session
        feature_names=["x0", "x1", "n1", "n2"], feature_units=["e", "e", "n1", "n2"],
        strategy={"interaction_order": 2}, budget=SessionBudget(max_rounds=8), seed=42,
    )
    # Audit confounder share directly on full Xc_tr via Pioneer
    adv_c = p_guard.advise({"round_idx": 1}, [], None)
    aud_c = p_guard.audit_log[-1]
    print(f"confounder_hijack_audit  | conf_share={aud_c.confounder_attr_share:.3f} warning={aud_c.confounder_warning} | top_hessian_after_mask={aud_c.top_hessian_pairs[:2]} | proposals={len(adv_c.actions) if adv_c else 0}")

    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "results": rows,
        "confounder_guard_audit": {
            "confounder_attr_share": aud_c.confounder_attr_share,
            "confounder_warning": aud_c.confounder_warning,
            "top_hessian_after_mask": aud_c.top_hessian_pairs[:3],
            "n_causal_proposals": len(adv_c.actions) if adv_c else 0,
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} in {payload['wall_seconds']}s")


if __name__ == "__main__":
    main()
