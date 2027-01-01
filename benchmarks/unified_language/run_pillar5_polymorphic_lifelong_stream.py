"""Pillar 5 Benchmark (`run_pillar5_polymorphic_lifelong_stream.py`): 60-Task Heterogeneous
Polymorphic Lifelong Online Stream (Cracking LangV4 Wall 3 + Remaining Wall C!).

Evaluates ONE zero-setup (`F_setup = 0`) `PolymorphicLifelongLanguageDirector` across **3 full
60-task heterogeneous streams (180 sequential tasks total!)** interleaving FOUR distinct typed
graph modalities + 12 interleaved multi-modality null traps per stream:
  - 16 `graph_node` tasks    (unweighted algorithmic diffusion, bilinear dark valleys, 2-hop, outlier-noisy)
  - 12 `graph_pde` tasks     (nonlinear Fisher-KPP, 2-reg Gray-Scott, Dirichlet harmonic, vector-leashed percolation)
  - 10 `dag_logic` tasks     (zero-shot small -> giant 1,100-2,400 gate ALU/multiplier DAG switching & fault risk)
  - 10 `molecule_graph` tasks(strictly Bemis-Murcko scaffold-disjoint REAL Delaney ESOL molecular solubility!)
  - 12 `null_trap` tasks     (3 per modality: pure noise, 5% ±10-sigma spikes, shuffled circuits, shuffled ESOL!)

Compares 3 controlled director ablations across identical task streams:
  1. `1_NoTransfer_NoGuard`         : `enable_eb_macro_reuse=False, enable_anytime_guard=False`
  2. `2_EB_Reuse_NoAnytimeGuard`    : `enable_eb_macro_reuse=True,  enable_anytime_guard=False`
  3. `3_PolymorphicLifelong_Full`   : `enable_eb_macro_reuse=True,  enable_anytime_guard=True`
                                      (Anytime Kraft-Ville supermartingale + RSGL v0.5 sign-invariant
                                       Variance-Component EB macro promotion + Reversible Fallback!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.lang import (
    PolymorphicLifelongLanguageDirector,
    PolymorphicTaskItem,
    dag_topo_backward_observability,
    extract_circuit_arm_features,
    extract_molecular_graph_primitives,
    load_esol_molecules_pure_python,
    make_alu_cla_circuit,
    make_array_multiplier_circuit,
    make_priority_interrupt_circuit,
    scaffold_disjoint_split,
    simulate_circuit_ground_truth,
)
from benchmarks.unified_language.run_pillar1_nonlinear_fixpoint_and_leashes import (
    _gen_connected_graphs,
    _make_regime,
)


def _make_graph_node_task(tid: str, kind: str, seed: int, is_null: bool = False, noisy: bool = False) -> PolymorphicTaskItem:
    """Create one unweighted node-level algorithmic graph task (including random-sign variants for EB testing!)."""
    rng = np.random.default_rng(seed * 131 + 19)
    n_tr, n_cf, n_te, V = 20, 10, 15, 16
    n_tot = n_tr + n_cf + n_te
    A = _gen_connected_graphs(n_tot, V, p_edge=0.24, rng=rng)
    deg = np.maximum(np.sum(A, axis=-1, keepdims=True), 1.0)
    An = A / deg
    Ln = np.eye(V)[None, :, :] - An
    X = rng.normal(0.0, 1.0, size=(n_tot, 3, V))

    x0, x1, x2 = X[:, 0, :], X[:, 1, :], X[:, 2, :]
    m0 = np.einsum("gij,gj->gi", An, x0)
    m2_0 = np.einsum("gij,gj->gi", An, m0)
    l0 = np.einsum("gij,gj->gi", Ln, x0)
    l1 = np.einsum("gij,gj->gi", Ln, x1)
    s0 = np.einsum("gij,gj->gi", A, x0)
    m1 = np.einsum("gij,gj->gi", An, x1)
    th0 = np.tanh(x0)

    # Rich candidate feature library (18 node-level graph primitives including bilinear dark-valley terms!)
    feat_names = [
        "x0", "x1", "x2",
        "NBR_MEAN(x0)", "NBR_MEAN2(x0)", "L_NORM(x0)", "L_NORM(x1)",
        "NBR_SUM(x0)", "NBR_MEAN(x1)", "TANH(x0)",
        "MUL(NBR_MEAN(x0),x1)", "MUL(L_NORM(x0),x2)", "MUL(NBR_MEAN2(x0),L_NORM(x1))",
        "SQ(NBR_MEAN(x0))", "ABS(L_NORM(x0))", "RELU(x0)",
        "MUL(x0,x1)", "MUL(TANH(x0),NBR_MEAN(x1))",
    ]
    cols = [
        x0, x1, x2, m0, m2_0, l0, l1, s0, m1, th0,
        m0 * x1, l0 * x2, m2_0 * l1,
        m0 * m0, np.abs(l0), np.maximum(x0, 0.0),
        x0 * x1, th0 * m1,
    ]
    F = np.stack([c.ravel() for c in cols], axis=1)

    # Random sign flips across tasks test sign-invariant Variance-Component EB (RSGL v0.5 Thm 58)!
    sgn = float(rng.choice((-1.0, 1.0)))
    if is_null:
        y_clean = np.zeros(len(F), dtype=np.float64)
    elif kind == "diff_wave":
        y_clean = sgn * (1.8 * m0.ravel() - 1.3 * m2_0.ravel() + 0.9 * l0.ravel())
    elif kind == "dark_valley":
        y_clean = sgn * (2.1 * (m2_0 * l1).ravel() + 1.4 * (m0 * x1).ravel())
    elif kind == "nonlinear_biharmonic":
        y_clean = sgn * (1.7 * np.abs(l0).ravel() + 1.5 * (th0 * m1).ravel())
    else:
        y_clean = sgn * (1.9 * (l0 * x2).ravel() - 1.2 * (m0 * m0).ravel())

    noise = rng.normal(0.0, 0.18 if not is_null else 1.0, size=len(F))
    if noisy:
        sp = rng.choice(len(F), size=int(0.05 * len(F)), replace=False)
        noise[sp] += rng.choice((-1.0, 1.0), size=len(sp)) * 9.0
    y_obs = y_clean + noise

    n1 = n_tr * V
    n2 = (n_tr + n_cf) * V
    return PolymorphicTaskItem(
        task_id=tid,
        modality="graph_node",
        is_null=is_null,
        has_noise_shift=noisy,
        payload={
            "X_tr": F[:n1], "y_tr": y_obs[:n1],
            "X_cf": F[n1:n2], "y_cf": y_obs[n1:n2],
            "X_te": F[n2:], "y_te_clean": y_clean[n2:],
            "feat_names": feat_names,
            "cat_thr": 0.5,
        },
    )


def _build_60_task_stream(
    stream_seed: int,
    esol_prim: Dict[str, Any],
    dag_cache: Dict[str, Any],
) -> List[PolymorphicTaskItem]:
    """Build one deterministic 60-task heterogeneous polymorphic lifelong stream."""
    rng = np.random.default_rng(stream_seed * 997 + 13)
    items: List[PolymorphicTaskItem] = []

    # 1. 16 graph_node signal tasks (4 archetypes x 4, including 4 outlier-noisy!)
    node_kinds = ["diff_wave", "dark_valley", "nonlinear_biharmonic", "quad_cross"]
    for i in range(16):
        k_nm = node_kinds[i % 4]
        noisy = (i % 4 == 3)
        items.append(_make_graph_node_task(f"GN_{i}_{k_nm}", k_nm, seed=stream_seed * 100 + i, is_null=False, noisy=noisy))

    # 2. 12 graph_pde signal tasks (Fisher-KPP, Gray-Scott, Dirichlet, VectorLeash, CompoundNoise PDE)
    pde_regs = [
        "P1_Nonlinear_FisherKPP",
        "P2_Coupled_GrayScott_2Reg",
        "P3_VectorLeash_Percolation",
        "P4_Dirichlet_Harmonic",
        "P5_FisherKPP_CompoundNoise",
    ]
    for i in range(12):
        reg = pde_regs[i % len(pde_regs)]
        tr_g, cf_g, te_g, y_te_c = _make_regime(reg, seed=stream_seed * 50 + i, n_tr=16, n_cf=8, n_te=12, V=14)
        items.append(PolymorphicTaskItem(
            task_id=f"PDE_{i}_{reg}",
            modality="graph_pde",
            is_null=False,
            has_noise_shift=("CompoundNoise" in reg),
            payload={"tr": tr_g, "cf": cf_g, "te": te_g, "y_te_clean": y_te_c},
        ))

    # 3. 10 dag_logic signal tasks (alternating switching-timing & forward*backward fault risk on giant circuits!)
    for i in range(10):
        s_sim = 7100 + stream_seed * 40 + i
        target_mode = "fault_risk" if (i % 2 == 1) else "iscas_v05"
        ys = {}
        for sp in ("train", "val", "test"):
            parts = []
            for idx_d, d in enumerate(dag_cache["dags"][sp]):
                sim = simulate_circuit_ground_truth(d, n_vectors=256, seed=s_sim + 11 * idx_d)
                if target_mode == "iscas_v05":
                    parts.append(sim["y_iscas_v05"])
                else:
                    obs_e = dag_topo_backward_observability(d, sim["p_true"])
                    parts.append(
                        sim["sw_act"] * obs_e * (1.0 + 0.5 * np.log1p(sim["fout_deg"]))
                        + 0.12 * np.log1p(sim["depth_fwd"]) + 0.08 * np.log1p(sim["depth_bwd"])
                    )
            ys[sp] = np.concatenate(parts)
        items.append(PolymorphicTaskItem(
            task_id=f"DAG_{i}_{target_mode}",
            modality="dag_logic",
            is_null=False,
            has_noise_shift=False,
            payload={
                "X_tr": dag_cache["feats"]["train"], "y_tr": ys["train"],
                "X_cf": dag_cache["feats"]["val"], "y_cf": ys["val"],
                "X_te": dag_cache["feats"]["test"], "y_te_clean": ys["test"],
                "feat_names": dag_cache["names"],
                "cat_thr": 0.5,
            },
        ))

    # 4. 10 real Delaney ESOL molecule_graph tasks (distinct scaffold-disjoint splits + sign/shift variants!)
    X_mol = esol_prim["unified_topocycle"]
    y_mol = esol_prim["y"]
    scafs = esol_prim["scaffolds"]
    mol_names = esol_prim["unified_topocycle_names"]
    for i in range(10):
        idx_tr, idx_cf, idx_te = scaffold_disjoint_split(scafs, seed=100 * stream_seed + 42 + i)
        sgn = -1.0 if (i % 3 == 2) else 1.0  # test sign-invariant EB reuse (solubility vs insolubility!)
        items.append(PolymorphicTaskItem(
            task_id=f"MOL_ESOL_{i}",
            modality="molecule_graph",
            is_null=False,
            has_noise_shift=True,  # real experimental assay outlier robustness
            payload={
                "X_tr": X_mol[idx_tr], "y_tr": sgn * y_mol[idx_tr],
                "X_cf": X_mol[idx_cf], "y_cf": sgn * y_mol[idx_cf],
                "X_te": X_mol[idx_te], "y_te_clean": sgn * y_mol[idx_te],
                "feat_names": mol_names,
                "cat_thr": 1.5,
            },
        ))

    # 5. 12 Interleaved Multi-Modality Null Traps (3 per modality -> strict 0% lifelong FD test!)
    for i in range(3):
        items.append(_make_graph_node_task(f"NULL_GN_{i}", "diff_wave", seed=9000 + stream_seed * 20 + i, is_null=True, noisy=(i == 2)))

        reg_n = "P7_Outlier_Null" if i == 2 else "P6_PureNoise_Null"
        tr_g, cf_g, te_g, y_te_c = _make_regime(reg_n, seed=8000 + stream_seed * 20 + i, n_tr=16, n_cf=8, n_te=12, V=14)
        items.append(PolymorphicTaskItem(
            task_id=f"NULL_PDE_{i}", modality="graph_pde", is_null=True, has_noise_shift=(i == 2),
            payload={"tr": tr_g, "cf": cf_g, "te": te_g, "y_te_clean": y_te_c},
        ))

        rng_dn = np.random.default_rng(7700 + stream_seed * 30 + i)
        items.append(PolymorphicTaskItem(
            task_id=f"NULL_DAG_{i}", modality="dag_logic", is_null=True, has_noise_shift=False,
            payload={
                "X_tr": dag_cache["feats"]["train"], "y_tr": rng_dn.normal(size=len(dag_cache["feats"]["train"])),
                "X_cf": dag_cache["feats"]["val"], "y_cf": rng_dn.normal(size=len(dag_cache["feats"]["val"])),
                "X_te": dag_cache["feats"]["test"], "y_te_clean": np.zeros(len(dag_cache["feats"]["test"])),
                "feat_names": dag_cache["names"], "cat_thr": 0.5,
            },
        ))

        idx_tr, idx_cf, idx_te = scaffold_disjoint_split(scafs, seed=500 + stream_seed * 20 + i)
        rng_mn = np.random.default_rng(6600 + stream_seed * 30 + i)
        y_sh = rng_mn.permutation(y_mol)
        items.append(PolymorphicTaskItem(
            task_id=f"NULL_MOL_{i}", modality="molecule_graph", is_null=True, has_noise_shift=True,
            payload={
                "X_tr": X_mol[idx_tr], "y_tr": y_sh[idx_tr],
                "X_cf": X_mol[idx_cf], "y_cf": y_sh[idx_cf],
                "X_te": X_mol[idx_te], "y_te_clean": np.full(len(idx_te), float(np.median(y_sh[idx_tr]))),
                "feat_names": mol_names, "cat_thr": 1.5,
            },
        ))

    # Interleave randomly (so all 4 modalities + null traps arrive heterogeneously in online order!)
    perm = rng.permutation(len(items))
    return [items[int(k)] for k in perm]


def main() -> None:
    t0 = time.perf_counter()
    # Preload real ESOL molecular graphs & deep circuit DAG suite once
    csv_path = ROOT / "benchmarks" / "unified_language" / "data" / "esol_delaney.csv"
    mols = load_esol_molecules_pure_python(csv_path)
    esol_prim = extract_molecular_graph_primitives(mols)

    dags_by_sp = {
        "train": [make_priority_interrupt_circuit(12), make_alu_cla_circuit(8), make_array_multiplier_circuit(5)],
        "val": [make_alu_cla_circuit(16), make_array_multiplier_circuit(7)],
        "test": [make_alu_cla_circuit(48), make_array_multiplier_circuit(12)],
    }
    dag_feats = {}
    dag_names: List[str] = []
    for sp, dlist in dags_by_sp.items():
        arrs = []
        for d in dlist:
            ex = extract_circuit_arm_features(d)
            dag_names = ex["dag_reconv_names"]
            arrs.append(ex["dag_bp_reconv"])
        dag_feats[sp] = np.vstack(arrs)
    dag_cache = {"dags": dags_by_sp, "feats": dag_feats, "names": dag_names}

    arm_cfgs = [
        ("1_NoTransfer_NoGuard",       False, False, False),
        ("2_EB_Reuse_NoAnytimeGuard",  True,  False, False),
        ("3_PolymorphicLifelong_NoVoI", True, True,  False),
        ("4_Polymorphic_VoI_Router",   True,  True,  True),
    ]
    stream_seeds = [0, 1, 2]
    all_results: Dict[str, Any] = {nm: [] for nm, _, _, _ in arm_cfgs}

    for s in stream_seeds:
        stream = _build_60_task_stream(s, esol_prim, dag_cache)
        baseline_late_ms = None
        baseline_late_solves = None
        for nm, use_eb, use_guard, use_voi in arm_cfgs:
            director = PolymorphicLifelongLanguageDirector(
                alpha_fwer=0.05,
                enable_eb_macro_reuse=use_eb,
                enable_anytime_guard=use_guard,
                enable_voi_router=use_voi,
            )
            reps = [director.run_task(it) for it in stream]
            sig_reps = [r for r in reps if not r.is_null]
            null_reps = [r for r in reps if r.is_null]
            # Matched-task late-stream (last 20 tasks) feature-pool latency & solve count!
            fp_late_reps = [r for r in reps[40:] if (not r.is_null and r.modality != "graph_pde")]
            late_ms = float(np.mean([r.wall_ms for r in fp_late_reps])) if fp_late_reps else 1.0
            late_solves = float(np.mean([r.ridge_solves for r in fp_late_reps])) if fp_late_reps else 1.0
            if nm == "1_NoTransfer_NoGuard":
                baseline_late_ms = late_ms
                baseline_late_solves = late_solves
            matched_speedup = float(baseline_late_ms) / max(late_ms, 1e-6) if baseline_late_ms is not None else 1.0
            solve_speedup = float(baseline_late_solves) / max(late_solves, 1e-6) if baseline_late_solves is not None else 1.0
            fast_reuse_rate = 100.0 * float(np.mean([r.action_taken == "fast_macro_reuse" for r in sig_reps if r.modality != "graph_pde"]))
            fallback_rate = 100.0 * float(np.mean([r.action_taken == "fallback_expand" for r in sig_reps if r.modality != "graph_pde"]))

            mod_r2 = {}
            for m_key in ("graph_node", "graph_pde", "dag_logic", "molecule_graph"):
                mr = [r.test_r2 for r in sig_reps if r.modality == m_key]
                mod_r2[m_key] = round(float(np.mean(mr)), 4) if mr else 0.0

            rec = {
                "seed": s,
                "n_tasks": len(reps),
                "solve_rate_r2_075": round(100.0 * float(np.mean([r.test_r2 >= 0.75 for r in sig_reps])), 2),
                "mean_r2_signal": round(float(np.mean([r.test_r2 for r in sig_reps])), 4),
                "mean_cat_signal": round(float(np.mean([r.cat_pct for r in sig_reps])), 2),
                "null_fd_count": int(sum(1 for r in null_reps if r.false_discovery)),
                "null_total": len(null_reps),
                "null_fd_pct": round(100.0 * float(np.mean([r.false_discovery for r in null_reps])), 2),
                "fast_reuse_pct": round(fast_reuse_rate, 1),
                "fallback_pct": round(fallback_rate, 1),
                "late_ms": round(late_ms, 2),
                "late_speedup": round(matched_speedup, 2),
                "late_solves": round(late_solves, 2),
                "solve_speedup": round(solve_speedup, 2),
                "final_promoted_macros": reps[-1].library_size,
                "modality_r2": mod_r2,
            }
            all_results[nm].append(rec)
            print(
                f"[Stream s={s} | {nm:27s}] Solve={rec['solve_rate_r2_075']:5.1f}% | R2={rec['mean_r2_signal']:.4f} | "
                f"NullFD={rec['null_fd_count']}/{rec['null_total']} | FastReuse={rec['fast_reuse_pct']:4.1f}% | "
                f"WallSpd={rec['late_speedup']:.2f}x | SolveSpd={rec['solve_speedup']:.2f}x ({rec['late_solves']:.1f}) | "
                f"Lib={rec['final_promoted_macros']} | ModR2={mod_r2}",
                flush=True,
            )

    summary = {}
    for nm, rows in all_results.items():
        summary[nm] = {
            "solve_rate_mean": round(float(np.mean([r["solve_rate_r2_075"] for r in rows])), 2),
            "mean_r2_signal": round(float(np.mean([r["mean_r2_signal"] for r in rows])), 4),
            "mean_cat_signal": round(float(np.mean([r["mean_cat_signal"] for r in rows])), 2),
            "null_fd_total": f"{sum(r['null_fd_count'] for r in rows)}/{sum(r['null_total'] for r in rows)}",
            "null_fd_pct": round(float(np.mean([r["null_fd_pct"] for r in rows])), 2),
            "fast_reuse_pct": round(float(np.mean([r["fast_reuse_pct"] for r in rows])), 1),
            "late_speedup_mean": round(float(np.mean([r["late_speedup"] for r in rows])), 2),
            "late_solves_mean": round(float(np.mean([r["late_solves"] for r in rows])), 2),
            "solve_speedup_mean": round(float(np.mean([r["solve_speedup"] for r in rows])), 2),
            "final_promoted_macros_mean": round(float(np.mean([r["final_promoted_macros"] for r in rows])), 1),
            "modality_r2_mean": {
                m_k: round(float(np.mean([r["modality_r2"][m_k] for r in rows])), 4)
                for m_k in ("graph_node", "graph_pde", "dag_logic", "molecule_graph")
            },
        }

    print("\n=== PILLAR 5B POLYMORPHIC LIFELONG + VOI ROUTER SUMMARY (3 × 60 = 180 Heterogeneous Tasks) ===", flush=True)
    for nm, sm in summary.items():
        print(
            f"  {nm:28s} | Solve={sm['solve_rate_mean']:5.1f}% | R2={sm['mean_r2_signal']:.4f} | "
            f"NullFD={sm['null_fd_total']} ({sm['null_fd_pct']:.1f}%) | FastReuse={sm['fast_reuse_pct']:4.1f}% | "
            f"WallSpd={sm['late_speedup_mean']:.2f}x | SolveSpd={sm['solve_speedup_mean']:.2f}x | "
            f"Macros={sm['final_promoted_macros_mean']} | {sm['modality_r2_mean']}",
            flush=True,
        )

    out = {
        "n_streams": len(stream_seeds),
        "tasks_per_stream": 60,
        "total_tasks_evaluated": 60 * len(stream_seeds),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "runs": all_results,
    }
    res_path = ROOT / "benchmarks" / "unified_language" / "results" / "pillar5_polymorphic_lifelong_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2))
    print(f"Saved Pillar 5 results ({out['wall_seconds']}s) -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
