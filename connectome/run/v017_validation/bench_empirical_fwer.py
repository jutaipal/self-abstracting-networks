"""Priority 2 Validation: Empirical False-Positive Rate (FWER) across 200 independent null
datasets spanning 4 realistic graph topologies (50 independent graphs each):
  1. ER_typed: random directed graph with 4 node labels
  2. Hub_rich: heavy-tailed in/out hubs + 4 node labels
  3. Recip_rich: 5x enriched reciprocal dyads + 4 node labels
  4. Lineage_blocks: 6 developmental blocks (strong intra-block wiring) + block-aware null

Runs BOTH full discovery pipelines on every single null graph:
  - Pipeline A: fm.grow(G, 99 nulls, k0=3, k_max=5, min_count=4, support='mni',
                        shoulders=True, vertical_shard=True, alpha=0.05)
  - Pipeline B: ag.grow_pwm(G_with_planted_k4_core_only, k_max=8, n_null=99, min_count=4,
                            alpha=0.05, fuzzy_mismatches=1, collapse_twins=True)
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import sys
import time
import numpy as np
import networkx as nx

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-connectome/connectome/run/v017_validation"
os.makedirs(OUT_DIR, exist_ok=True)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def make_null_graph(topo, seed, n_nodes=240):
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    types = ["A", "B", "C", "D"]
    for i in range(n_nodes):
        G.add_node(i, label=types[i % 4], block=(i // (n_nodes // 6)))

    if topo == "ER_typed":
        for _ in range(1100):
            u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
            if u != v:
                G.add_edge(u, v)
    elif topo == "Hub_rich":
        for _ in range(700):
            u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
            if u != v:
                G.add_edge(u, v)
        for h in range(16):
            for t in rng.choice(n_nodes, size=24, replace=False):
                if h != int(t):
                    G.add_edge(h, int(t))
                    if rng.random() < 0.2:
                        G.add_edge(int(t), h)
    elif topo == "Recip_rich":
        for _ in range(600):
            u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
            if u != v:
                G.add_edge(u, v)
        # 250 random mutual pairs -> strong k=2 reciprocity!
        for _ in range(250):
            u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
            if u != v:
                G.add_edge(u, v)
                G.add_edge(v, u)
    elif topo == "Lineage_blocks":
        # Strong within-block density (10x higher than between-block)
        bs = n_nodes // 6
        for b in range(6):
            lo, hi = b * bs, (b + 1) * bs
            for _ in range(150):
                u, v = int(rng.integers(lo, hi)), int(rng.integers(lo, hi))
                if u != v:
                    G.add_edge(u, v)
                    if rng.random() < 0.25:
                        G.add_edge(v, u)
        for _ in range(250):
            u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
            if u != v:
                G.add_edge(u, v)
    return G


def _make_key(G, sub_nodes):
    labels = sorted({G.nodes[u]["label"] for u in G.nodes}, key=str)
    code = {l: i for i, l in enumerate(labels)}
    k = len(sub_nodes)
    nl = [code[G.nodes[u]["label"]] for u in sub_nodes]
    A = [[1 if G.has_edge(sub_nodes[i], sub_nodes[j]) else 0 for j in range(k)] for i in range(k)]
    return ag.canonical(nl, A)


def run_one_trial(args):
    topo, trial_idx, base_seed = args
    seed = base_seed + trial_idx * 1009
    G = make_null_graph(topo, seed=seed, n_nodes=240)
    if topo == "Lineage_blocks":
        grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[u]["block"], G.nodes[v]["label"], G.nodes[v]["block"])
    else:
        grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])

    # --- Pipeline A: full fm.grow (shoulders + vertical_shard) on pure null G ---
    # Draw G_obs as one independent rewired realization from G's ensemble so G_obs and nulls
    # are strictly from the exact null ensemble (testing true Type-I error under the null)!
    G_obs = fm.randomized_reciprocal(G, seed=seed + 77777, group=grp).to_networkx()
    nulls = [fm.randomized_reciprocal(G_obs, seed=seed + 100 + r, group=grp) for r in range(99)]
    res, _ = fm.grow(
        G_obs, nulls, 3, 5, min_count=4, support="mni",
        shoulders=True, vertical_shard=True, alpha=0.05, n_parts=1,
    )
    fp_k3 = len(res.get(3, []))
    fp_k4 = len(res.get(4, []))
    fp_k5 = len(res.get(5, []))
    fp_any_grow = int((fp_k3 + fp_k4 + fp_k5) > 0)

    # --- Pipeline B: grow_pwm on pure null G with 14 planted k=4 cores and ZERO true extensions ---
    Gp = G_obs.copy()
    by_t = {t: [u for u in Gp.nodes if Gp.nodes[u]["label"] == t] for t in ["A", "B", "C", "D"]}
    core_sample = None
    # For Lineage_blocks, plant 2 cores per block (12 cores total) so block structure stays clean
    if topo == "Lineage_blocks":
        for b in range(6):
            bt = {t: [u for u in by_t[t] if Gp.nodes[u]["block"] == b] for t in ["A", "B", "C", "D"]}
            for c in range(2):
                a, bb, cc, dd = bt["A"][c], bt["B"][c], bt["C"][c], bt["D"][c]
                for u, v in [(a, bb), (bb, cc), (cc, dd), (a, cc), (bb, dd)]:
                    Gp.add_edge(u, v)
                if core_sample is None:
                    core_sample = [a, bb, cc, dd]
    else:
        for c in range(14):
            a, bb, cc, dd = by_t["A"][c], by_t["B"][c], by_t["C"][c], by_t["D"][c]
            for u, v in [(a, bb), (bb, cc), (cc, dd), (a, cc), (bb, dd)]:
                Gp.add_edge(u, v)
            if core_sample is None:
                core_sample = [a, bb, cc, dd]

    seed_key = _make_key(Gp, core_sample)
    if topo == "Lineage_blocks":
        grp_p = lambda u, v, d: (Gp.nodes[u]["label"], Gp.nodes[u]["block"], Gp.nodes[v]["label"], Gp.nodes[v]["block"])
    else:
        grp_p = lambda u, v, d: (Gp.nodes[u]["label"], Gp.nodes[v]["label"])
    pwm_res = ag.grow_pwm(
        Gp, seed_key, k_max=8, group=grp_p, n_null=99, min_count=4, alpha=0.05,
        fuzzy_mismatches=1, collapse_twins=True, seed=seed + 555,
    )
    fp_pwm = int(pwm_res["k_final"] > 4)
    pwm_steps = len(pwm_res["steps"])

    return dict(
        topo=topo,
        trial=trial_idx,
        fp_k3=fp_k3,
        fp_k4=fp_k4,
        fp_k5=fp_k5,
        fp_any_grow=fp_any_grow,
        fp_pwm=fp_pwm,
        pwm_steps=pwm_steps,
    )


def main(n_per_topo=50, workers=16):
    t0 = time.time()
    topos = ["ER_typed", "Hub_rich", "Recip_rich", "Lineage_blocks"]
    tasks = [(topo, i, 10000 + ti * 100000) for ti, topo in enumerate(topos) for i in range(n_per_topo)]
    print(f"Running {len(tasks)} independent null trials ({n_per_topo} x {len(topos)} topologies) on {workers} workers...", flush=True)

    rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one_trial, t) for t in tasks]
        for f in as_completed(futs):
            rows.append(f.result())
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  completed {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    summary = {"n_total": len(rows), "elapsed_sec": round(time.time() - t0, 1), "by_topology": {}, "overall": {}}
    for topo in topos:
        sub = [r for r in rows if r["topo"] == topo]
        n = len(sub)
        g_any = sum(r["fp_any_grow"] for r in sub)
        g_k3 = sum(1 for r in sub if r["fp_k3"] > 0)
        g_k4 = sum(1 for r in sub if r["fp_k4"] > 0)
        g_k5 = sum(1 for r in sub if r["fp_k5"] > 0)
        p_any = sum(r["fp_pwm"] for r in sub)
        summary["by_topology"][topo] = dict(
            n=n,
            grow_fwer=round(g_any / n, 4),
            grow_fwer_ci95=wilson_ci(g_any, n),
            grow_fp_k3=g_k3,
            grow_fp_k4=g_k4,
            grow_fp_k5=g_k5,
            pwm_fwer=round(p_any / n, 4),
            pwm_fwer_ci95=wilson_ci(p_any, n),
            pwm_fp_count=p_any,
        )
        print(f"  [{topo:14s}] n={n}: grow FWER={g_any}/{n} ({g_any/n:.3f}, k3={g_k3}, k4={g_k4}, k5={g_k5}) | "
              f"grow_pwm FWER={p_any}/{n} ({p_any/n:.3f})", flush=True)

    n = len(rows)
    g_any = sum(r["fp_any_grow"] for r in rows)
    p_any = sum(r["fp_pwm"] for r in rows)
    summary["overall"] = dict(
        n=n,
        grow_fwer=round(g_any / n, 4),
        grow_fwer_ci95=wilson_ci(g_any, n),
        grow_fp_count=g_any,
        pwm_fwer=round(p_any / n, 4),
        pwm_fwer_ci95=wilson_ci(p_any, n),
        pwm_fp_count=p_any,
    )
    print(f"\nOVERALL ({n} independent nulls, nominal alpha=0.05):")
    print(f"  fm.grow (shoulders+vshard) FWER = {g_any}/{n} = {g_any/n:.4f} (95% CI {wilson_ci(g_any, n)})")
    print(f"  grow_pwm (fuzzy m=1)       FWER = {p_any}/{n} = {p_any/n:.4f} (95% CI {wilson_ci(p_any, n)})")

    out_path = os.path.join(OUT_DIR, "empirical_fwer_200nulls.json")
    with open(out_path, "w") as f:
        json.dump(dict(summary=summary, trials=rows), f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main(n_per_topo=50, workers=16)
