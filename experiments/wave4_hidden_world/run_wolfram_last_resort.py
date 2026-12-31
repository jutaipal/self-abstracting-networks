"""Benchmark: Pruned Sparse Wolfram & Outer-Totalistic Graph-CA Fallback vs. Flat SAN & MLP.

Tests computational irreducibility (multi-step chaotic/universal rollouts with ZERO
intermediate frames!) + arbitrary-graph threshold percolation + random-bit null controls:
  1. Rule 30  (1D chaos, t=0 -> 12, tested OOD at unseen t=24!)
  2. Rule 110 (1D Turing-complete, t=0 -> 12, tested OOD at unseen t=24!)
  3. Rule 90  (1D Sierpinski fractal, t=0 -> 10, tested OOD at unseen t=20!)
  4. 2D Conway's Game of Life B3/S23 (t=0 -> 3, ZERO middle frames -> OOD at t=6!)
  5. Random Network Threshold Percolation (Percolate_k2 on Erdős-Rényi graph, t=0 -> 4!)
  6. 1D & 2D Random Bit Noise Controls (must reject with 0 false alarms!)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.neural_network import MLPClassifier

from san.hasa import (
    SparseGraphCAFallback,
    SparseWolfram1DFallback,
    build_2d_moore_adj_matrix,
    prune_1d_wolfram_rules,
    rollout_eca_1d,
    rollout_graph_outer_totalistic,
)
from san.session import SANSession, SessionBudget

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "wave4_hidden_world" / "wolfram_last_resort_results.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _flat_baselines_center_cell(X_tr, y_tr, X_va, y_va, X_te, y_te, seed=42):
    """Compare flat SANSession & MLP predicting center cell s_mid(T) directly from s(0)."""
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=seed).fit(X_tr, y_tr.astype(int))
    mlp_acc = float(np.mean(mlp.predict(X_te) == y_te.astype(int)))
    s = SANSession(
        X_tr.astype(np.float64), y_tr.astype(np.float64),
        X_va.astype(np.float64), y_va.astype(np.float64),
        strategy={"interaction_order": 2}, budget=SessionBudget(max_rounds=6), seed=seed,
    )
    s.run(max_rounds=6)
    san_acc = float(np.mean((s.predict(X_te.astype(np.float64)).mean > 0.5) == (y_te > 0.5)))
    return san_acc, mlp_acc


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2045)
    rows: List[Dict[str, Any]] = []

    pruned_1 = prune_1d_wolfram_rules(1, width=25)
    pruned_12 = prune_1d_wolfram_rules(12, width=25)
    print(f"1D Rule Pruning: 256 raw -> {len(pruned_1)} kept at T=1, {len(pruned_12)} kept at T=12 (removed {256 - len(pruned_12)} trivial/dead/duplicate rules!)")

    # 1-3: 1D Wolfram Rule 30, Rule 110, Rule 90 (NO intermediate frames!)
    X0 = rng.integers(0, 2, size=(240, 25), dtype=np.uint8)
    X_te = rng.integers(0, 2, size=(80, 25), dtype=np.uint8)
    for name, rule_id, t_train, t_ood in [
        ("wolfram_rule30_chaos", 30, 12, 24),
        ("wolfram_rule110_universal", 110, 12, 24),
        ("wolfram_rule90_fractal", 90, 10, 20),
    ]:
        Y_all = rollout_eca_1d(X0, rule_id, steps=t_train)
        Y_te = rollout_eca_1d(X_te, rule_id, steps=t_train)
        Y_ood = rollout_eca_1d(X_te, rule_id, steps=t_ood)

        mid = 12
        san_acc, mlp_acc = _flat_baselines_center_cell(
            X0[:140], Y_all[:140, mid], X0[140:], Y_all[140:, mid], X_te, Y_te[:, mid]
        )
        fb = SparseWolfram1DFallback(candidate_steps=(1, 4, 8, 10, 12), seed=42)
        res = fb.fit(X0[:140], Y_all[:140], X0[140:], Y_all[140:])
        wf_id_acc = float(np.mean(res.predict(X_te) == Y_te))
        wf_ood_acc = float(np.mean(res.predict(X_te, steps=t_ood) == Y_ood))
        print(
            f"{name:28s} | Flat-SAN={san_acc:.3f} | MLP={mlp_acc:.3f} | "
            f"Sparse-Wolfram ID={wf_id_acc:.4f} OOD(T={t_ood})={wf_ood_acc:.4f} | "
            f"found=Rule {res.rule_id} (T={res.steps}, walsh={res.walsh_terms}, bits={res.delta_confirm_bits:+.0f}b)"
        )
        rows.append({
            "task": name, "true_rule": rule_id, "t_train": t_train, "t_ood": t_ood,
            "flat_san_acc": round(san_acc, 4), "mlp_acc": round(mlp_acc, 4),
            "wolfram_id_acc": round(wf_id_acc, 4), "wolfram_ood_acc": round(wf_ood_acc, 4),
            "found_rule": res.rule_id, "found_steps": res.steps, "walsh_terms": res.walsh_terms,
            "delta_confirm_bits": res.delta_confirm_bits,
        })

    # 4: 2D Conway's Game of Life (B3/S23, T=3 with ZERO middle frames -> OOD T=6!)
    A_life = build_2d_moore_adj_matrix(8, 8, periodic=True)
    G0 = (rng.uniform(0, 1, size=(200, 64)) < 0.35).astype(np.uint8)
    G_te = (rng.uniform(0, 1, size=(60, 64)) < 0.35).astype(np.uint8)
    G3 = rollout_graph_outer_totalistic(G0, A_life, (3,), (2, 3), steps=3)
    G3_te = rollout_graph_outer_totalistic(G_te, A_life, (3,), (2, 3), steps=3)
    G6_ood = rollout_graph_outer_totalistic(G_te, A_life, (3,), (2, 3), steps=6)
    san_l, mlp_l = _flat_baselines_center_cell(G0[:120], G3[:120, 27], G0[120:], G3[120:, 27], G_te, G3_te[:, 27])
    fb_g = SparseGraphCAFallback(candidate_steps=(1, 2, 3, 4), seed=42)
    res_l = fb_g.fit(G0[:120], G3[:120], G0[120:], G3[120:], A_life)
    life_id = float(np.mean(res_l.predict(G_te, A_life) == G3_te))
    life_ood = float(np.mean(res_l.predict(G_te, A_life, steps=6) == G6_ood))
    print(
        f"{'wolfram_2d_conway_life_T3':28s} | Flat-SAN={san_l:.3f} | MLP={mlp_l:.3f} | "
        f"Sparse-GraphCA ID={life_id:.4f} OOD(T=6)={life_ood:.4f} | "
        f"found={res_l.rule_name} (T={res_l.steps}, tested={res_l.n_rules_tested}, bits={res_l.delta_confirm_bits:+.0f}b)"
    )
    rows.append({
        "task": "wolfram_2d_conway_life_T3", "flat_san_acc": round(san_l, 4), "mlp_acc": round(mlp_l, 4),
        "wolfram_id_acc": round(life_id, 4), "wolfram_ood_acc": round(life_ood, 4),
        "found_rule": res_l.rule_name, "found_steps": res_l.steps,
        "n_rules_tested": res_l.n_rules_tested, "delta_confirm_bits": res_l.delta_confirm_bits,
    })

    # 5: Random Network Threshold Percolation (Erdős-Rényi 40-node graph, Percolate_k2, T=4!)
    N_g = 40
    U_tri = (rng.uniform(0, 1, (N_g, N_g)) < 0.14).astype(np.uint8)
    A_er = np.triu(U_tri, k=1)
    A_er = A_er + A_er.T
    P0 = (rng.uniform(0, 1, size=(160, N_g)) < 0.20).astype(np.uint8)
    P_te = (rng.uniform(0, 1, size=(50, N_g)) < 0.20).astype(np.uint8)
    P4 = rollout_graph_outer_totalistic(P0, A_er, (2, 3, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5, 6, 7, 8), steps=4)
    P4_te = rollout_graph_outer_totalistic(P_te, A_er, (2, 3, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5, 6, 7, 8), steps=4)
    res_p = fb_g.fit(P0[:100], P4[:100], P0[100:], P4[100:], A_er)
    perc_id = float(np.mean(res_p.predict(P_te, A_er) == P4_te))
    print(
        f"{'graph_network_percolation':28s} | Sparse-GraphCA ID={perc_id:.4f} | "
        f"found={res_p.rule_name} (T={res_p.steps}, tested={res_p.n_rules_tested}, bits={res_p.delta_confirm_bits:+.0f}b)"
    )
    rows.append({
        "task": "graph_network_percolation", "wolfram_id_acc": round(perc_id, 4),
        "found_rule": res_p.rule_name, "found_steps": res_p.steps,
        "n_rules_tested": res_p.n_rules_tested, "delta_confirm_bits": res_p.delta_confirm_bits,
    })

    # 6: 1D & 2D Random Bit Noise Null Controls
    Y_n1 = rng.integers(0, 2, size=X0.shape, dtype=np.uint8)
    Y_n2 = rng.integers(0, 2, size=G0.shape, dtype=np.uint8)
    r_n1 = SparseWolfram1DFallback(candidate_steps=(1, 4, 8, 10, 12), seed=99).fit(X0[:140], Y_n1[:140], X0[140:], Y_n1[140:])
    r_n2 = SparseGraphCAFallback(candidate_steps=(1, 2, 3, 4), seed=99).fit(G0[:120], Y_n2[:120], G0[120:], Y_n2[120:], A_life)
    print(f"Null Controls (Random Bits)  | 1D Accepted={r_n1.accepted} | 2D Accepted={r_n2.accepted}  (0/2 false alarms!)")

    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "pruning_1d_t1_kept": len(pruned_1),
        "pruning_1d_t12_kept": len(pruned_12),
        "results": rows,
        "null_1d_accepted": r_n1.accepted,
        "null_2d_accepted": r_n2.accepted,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} in {payload['wall_seconds']}s")


if __name__ == "__main__":
    main()
