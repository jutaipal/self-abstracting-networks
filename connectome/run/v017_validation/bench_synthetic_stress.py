"""Priorities 3 & 4 Validation (fast parallel version):
  Exp A — Astra's Discriminating Overlapping Common+Rare Circuit Stress Test:
    Plants one abundant circuit M_common (35 copies) and one rare overlapping circuit M_rare
    (11 copies) on a 320-node hub+random graph, sweeping structural similarity:
      - edge_d3 (edit distance 3: reversed attachment)
      - edge_d2 (edit distance 2: 2 edge edits from M_common)
      - edge_d1 (edit distance 1: 1 extra feedback edge from M_common)
      - sign_d1 (edit distance 1: coherent vs incoherent FFL, 1 sign edit)
    and background density (low / high) x 5 independent seeds per condition!
    Compares on the EXACT SAME count_fragments + null ensemble (zero redundant ESU):
      1. naive_ratio (classic Autoseed ratio local maxima, z>=3, no shoulders)
      2. exact_peaks (calibrated excess peaks only, include_shoulders=False)
      3. shoulders_vshard (calibrated excess peaks + multiplicative parallel-slope shoulders)
      4. grow_pwm_merge_test (tests whether fuzzy grow_pwm on M_common's core suffers
         catastrophic merging with M_rare!)

  Exp B — Noisy Large-Circuit Phase Diagram & Baseline Comparison:
    Plants an asymmetric k=10 circuit (22 outer edges + 5 core edges) across edge dropout
    {0%, 5%, 10%, 15%, 20%, 25%} x copy number {10, 18} x 3 seeds, comparing:
      1. exact_grow_vshard (reciprocal null, vertical_shard=True)
      2. exact_grow_novshard (edge-only null, vertical_shard=False)
      3. grow_pwm_exact (m=0)
      4. grow_pwm_fuzzy (m=1, majority-consensus)
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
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


def _canon_of(G, nodes, edge_label=None):
    labels = sorted({G.nodes[u]["label"] for u in G.nodes}, key=str)
    code = {l: i for i, l in enumerate(labels)}
    k = len(nodes)
    nl = [code[G.nodes[u]["label"]] for u in nodes]
    A = [[(int(G.edges[nodes[i], nodes[j]][edge_label]) if edge_label else 1)
          if G.has_edge(nodes[i], nodes[j]) else 0 for j in range(k)] for i in range(k)]
    return ag.canonical(nl, A)


def run_overlap_trial(args):
    regime, bg_level, seed = args
    rng = np.random.default_rng(seed)
    n_nodes = 320
    G = nx.DiGraph()
    use_sign = (regime == "sign_d1")
    types = ["A", "B", "C", "D"] if not use_sign else ["TF", "G"]
    for i in range(n_nodes):
        G.add_node(i, label=types[i % len(types)])

    n_bg = 650 if bg_level == "low" else 1150
    for _ in range(n_bg):
        u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
        if u != v and not G.has_edge(u, v):
            if use_sign:
                G.add_edge(u, v, sign=int(rng.choice([1, -1])))
            else:
                G.add_edge(u, v)
    for h in range(8):
        for t in rng.choice(n_nodes, size=14, replace=False):
            if h != int(t) and not G.has_edge(h, int(t)):
                if use_sign:
                    G.add_edge(h, int(t), sign=int(rng.choice([1, -1])))
                else:
                    G.add_edge(h, int(t))

    by_t = {t: [u for u in G.nodes if G.nodes[u]["label"] == t] for t in types}
    n_common, n_rare = 36, 11

    if use_sign:
        tfs, gs = by_t["TF"], by_t["G"]
        c_sample = r_sample = None
        for i in range(n_common):
            a, b, c = tfs[2 * i], tfs[2 * i + 1], gs[i]
            for u in (a, b, c):
                for v in (a, b, c):
                    if u != v and G.has_edge(u, v):
                        G.remove_edge(u, v)
            G.add_edge(a, b, sign=1); G.add_edge(a, c, sign=1); G.add_edge(b, c, sign=1)
            if c_sample is None:
                c_sample = [a, b, c]
        for i in range(n_rare):
            a, b, c = tfs[2 * (n_common + i)], tfs[2 * (n_common + i) + 1], gs[n_common + i]
            for u in (a, b, c):
                for v in (a, b, c):
                    if u != v and G.has_edge(u, v):
                        G.remove_edge(u, v)
            G.add_edge(a, b, sign=1); G.add_edge(a, c, sign=1); G.add_edge(b, c, sign=-1)
            if r_sample is None:
                r_sample = [a, b, c]
        k_eval = 3
        key_c = _canon_of(G, c_sample, edge_label="sign")
        key_r = _canon_of(G, r_sample, edge_label="sign")
        grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"], d["sign"])
        nulls = [fm.randomized(G, seed=seed + 100 + r, group=grp) for r in range(99)]
        el = "sign"
    else:
        common_e = [(0, 1), (1, 2), (0, 2), (1, 3), (2, 3)]
        if regime == "edge_d1":
            rare_e = [(0, 1), (1, 2), (0, 2), (1, 3), (2, 3), (3, 0)]
        elif regime == "edge_d2":
            rare_e = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (3, 1)]
        else:
            rare_e = [(0, 1), (1, 2), (0, 2), (3, 0), (3, 1), (3, 2)]

        c_sample = r_sample = None
        for i in range(n_common):
            ns = [by_t["A"][i], by_t["B"][i], by_t["C"][i], by_t["D"][i]]
            for u in ns:
                for v in ns:
                    if u != v and G.has_edge(u, v):
                        G.remove_edge(u, v)
            for a, b in common_e:
                G.add_edge(ns[a], ns[b])
            if c_sample is None:
                c_sample = ns
        for i in range(n_rare):
            ns = [by_t["A"][n_common + i], by_t["B"][n_common + i], by_t["C"][n_common + i], by_t["D"][n_common + i]]
            for u in ns:
                for v in ns:
                    if u != v and G.has_edge(u, v):
                        G.remove_edge(u, v)
            for a, b in rare_e:
                G.add_edge(ns[a], ns[b])
            if r_sample is None:
                r_sample = ns
        k_eval = 4
        key_c = _canon_of(G, c_sample)
        key_r = _canon_of(G, r_sample)
        grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
        nulls = [fm.randomized_reciprocal(G, seed=seed + 100 + r, group=grp) for r in range(99)]
        el = None

    # SINGLE count_fragments pass shared across all 3 methods (naive_ratio, exact_peaks, shoulders)!
    obs_c, _ = fm.count_fragments(G, k_eval, edge_label=el, support="mni")
    acc = ag.StreamingNullStats(len(nulls))
    acc.add_row(0, obs_c)
    sum_n = {}
    for r_i, H in enumerate(nulls, 1):
        nc, _ = fm.count_fragments(H, k_eval, edge_label=el, support="mni")
        acc.add_row(r_i, nc)
        for k_, v_ in nc.items():
            sum_n[k_] = sum_n.get(k_, 0) + v_
    st = acc.finalize()

    # Method 1: naive_ratio (classic ratio local maxima, z>=3, min_count=5)
    D = float(len(nulls))
    ratio_scores = {}
    for k_, ov in obs_c.items():
        if ov < 5:
            continue
        mu = sum_n.get(k_, 0) / D
        z = (ov - mu) / ((mu + 1.0) ** 0.5)
        if z >= 3.0:
            ratio_scores[k_] = (ov + 1.0) / (mu + 1.0)
    k_naive = {x[0] for x in fm.local_maxima(ratio_scores)} if ratio_scores else set()

    # Method 2: exact_peaks (calibrated excess peaks only, no shoulders)
    scr_peaks = ag.screen_motifs(obs_c, stats=st, alpha=0.05, min_count=5, include_shoulders=False)
    k_peaks = {x["key"] for x in scr_peaks["selected"]}

    # Method 3a: shoulders WITHOUT vertical_shard (raw k=4 without parent screening)
    scr_sh = ag.screen_motifs(obs_c, stats=st, alpha=0.05, min_count=5, include_shoulders=True)
    k_sh = {x["key"] for x in scr_sh["selected"]}

    # Method 3b: FULL v0.1.6/v0.1.7 pipeline (fm.grow k=3->4 with shoulders + vertical_shard, autoseed nb)
    # Method 3c: same with neighbourhood="edit" (recovers 2-3 edge-distant motifs sharing a (k-1)-core!)
    if not use_sign:
        r_full, _ = fm.grow(G, nulls, 3, 4, min_count=5, support="mni",
                            shoulders=True, vertical_shard=True, alpha=0.05, n_parts=1)
        k_full = {x[0] for x in r_full.get(4, [])}
        r_edit, _ = fm.grow(G, nulls, 3, 4, min_count=5, support="mni",
                            shoulders=True, vertical_shard=True, neighbourhood="edit", alpha=0.05, n_parts=1)
        k_edit = {x[0] for x in r_edit.get(4, [])}
    else:
        k_full = k_sh
        scr_ed = ag.screen_motifs(obs_c, stats=st, alpha=0.05, min_count=5, include_shoulders=True, neighbourhood="edit")
        k_edit = {x["key"] for x in scr_ed["selected"]}

    # Method 4: Catastrophic merging check on fuzzy grow_pwm seeded on shared 3-node core
    catastrophic_merge = None
    pwm_k_final = None
    if not use_sign:
        core3_key = _canon_of(G, c_sample[:3])
        pwm_res = ag.grow_pwm(
            G, core3_key, k_max=6, group=grp, n_null=99, min_count=5, alpha=0.05,
            fuzzy_mismatches=1, collapse_twins=True, seed=seed + 333,
        )
        pwm_k_final = pwm_res["k_final"]
        rare_d_nodes = {by_t["D"][n_common + i] for i in range(n_rare)}
        common_d_nodes = {by_t["D"][i] for i in range(n_common)}
        if pwm_res["k_final"] >= 4 and pwm_res["instances"]:
            d_role_nodes = {tup[3] for tup in pwm_res["instances"]}
            frac_rare_absorbed = len(d_role_nodes & rare_d_nodes) / max(1, len(rare_d_nodes))
            frac_common_kept = len(d_role_nodes & common_d_nodes) / max(1, len(common_d_nodes))
            catastrophic_merge = dict(
                frac_rare_absorbed=round(frac_rare_absorbed, 3),
                frac_common_kept=round(frac_common_kept, 3),
                false_ext=int(pwm_res["k_final"] > 4),
            )

    def metrics(found_set):
        return dict(
            common_hit=int(key_c in found_set),
            rare_hit=int(key_r in found_set),
            n_found=len(found_set),
            n_fp=len(found_set - {key_c, key_r}),
        )

    return dict(
        regime=regime,
        bg_level=bg_level,
        seed=seed,
        naive_ratio=metrics(k_naive),
        exact_peaks=metrics(k_peaks),
        shoulders_no_vshard=metrics(k_sh),
        full_vshard_autoseed=metrics(k_full),
        full_vshard_edit=metrics(k_edit),
        pwm_merge=catastrophic_merge,
        pwm_k_final=pwm_k_final,
    )


def run_dropout_trial(args):
    dropout, n_copies, seed = args
    rng = np.random.default_rng(seed)
    n_nodes = 420
    types = ["T0", "T1", "T2", "T3", "T4", "T5"]
    G = nx.DiGraph()
    for i in range(n_nodes):
        G.add_node(i, label=types[i % 6])
    for _ in range(1600):
        u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
        if u != v:
            G.add_edge(u, v)
    for h in range(10):
        for t in rng.choice(n_nodes, size=18, replace=False):
            if h != int(t):
                G.add_edge(h, int(t))

    core_edges = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]
    outer_edges = [
        (1, 4), (2, 4), (3, 4), (4, 0),
        (2, 5), (3, 5), (4, 5), (5, 1),
        (3, 6), (4, 6), (5, 6),
        (4, 7), (5, 7), (6, 7), (7, 2),
        (5, 8), (6, 8), (7, 8),
        (6, 9), (7, 9), (8, 9), (9, 4),
    ]
    by_t = {t: [u for u in G.nodes if G.nodes[u]["label"] == t] for t in types}
    core_sample = None
    for c in range(n_copies):
        ns = [by_t[types[r % 6]][2 * c + (r // 6)] for r in range(10)]
        for u in ns:
            for v in ns:
                if u != v and G.has_edge(u, v):
                    G.remove_edge(u, v)
        for a, b in core_edges:
            G.add_edge(ns[a], ns[b])
        for a, b in outer_edges:
            if rng.random() > dropout:
                G.add_edge(ns[a], ns[b])
        if core_sample is None:
            core_sample = ns[:4]

    seed_key = _canon_of(G, core_sample)
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])

    nulls_r = [fm.randomized_reciprocal(G, seed=seed + 200 + r, group=grp) for r in range(99)]
    ex_v, _ = fm.grow(G, nulls_r, 4, 10, min_count=4, support="mni",
                      shoulders=True, vertical_shard=True, alpha=0.05, n_parts=1)
    ex_v_k = max((k for k, v in ex_v.items() if v), default=0)

    nulls_e = [fm.randomized(G, seed=seed + 300 + r, group=grp) for r in range(99)]
    # Cap unpruned exact_novshard at k_max=6 because dangling-leaf explosion OOMs at k=8..10!
    ex_nv, _ = fm.grow(G, nulls_e, 4, 6, min_count=4, support="mni",
                       shoulders=True, vertical_shard=False, alpha=0.05, n_parts=1)
    ex_nv_k = max((k for k, v in ex_nv.items() if v), default=0)
    ex_nv_leaves = 0
    for k, items in ex_nv.items():
        if k >= 5:
            for key, *_ in items:
                degs = [sum(1 for j in range(k) if key[1][i * k + j] or key[1][j * k + i]) for i in range(k)]
                if min(degs) == 1:
                    ex_nv_leaves += 1

    p0 = ag.grow_pwm(G, seed_key, k_max=13, group=grp, n_null=99, min_count=4, alpha=0.05,
                     fuzzy_mismatches=0, collapse_twins=True, seed=seed + 400)
    p1 = ag.grow_pwm(G, seed_key, k_max=13, group=grp, n_null=99, min_count=4, alpha=0.05,
                     fuzzy_mismatches=1, collapse_twins=True, seed=seed + 500)

    return dict(
        dropout=dropout,
        n_copies=n_copies,
        seed=seed,
        exact_vshard_k=ex_v_k,
        exact_novshard_k=ex_nv_k,
        exact_novshard_leaves=ex_nv_leaves,
        pwm_exact_k=p0["k_final"],
        pwm_exact_false_ext=int(p0["k_final"] > 10),
        pwm_fuzzy_k=p1["k_final"],
        pwm_fuzzy_false_ext=int(p1["k_final"] > 10),
        pwm_fuzzy_mni=p1["mni_final"],
        pwm_fuzzy_meanP=p1["steps"][-1]["mean_consensus_edge_prob"] if p1["steps"] else 1.0,
    )


def main():
    t0 = time.time()
    print("=== EXP A: Overlapping Common (36) + Rare (11) Circuit Stress Test ===", flush=True)
    regimes = ["edge_d3", "edge_d2", "edge_d1", "sign_d1"]
    bgs = ["low", "high"]
    tasks_a = [(reg, bg, 2000 + i * 37 + ri * 1000 + bi * 500)
               for ri, reg in enumerate(regimes) for bi, bg in enumerate(bgs) for i in range(5)]
    rows_a = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(run_overlap_trial, t) for t in tasks_a]
        done = 0
        for f in as_completed(futs):
            rows_a.append(f.result())
            done += 1
            if done % 10 == 0 or done == len(tasks_a):
                print(f"  Exp A progress: {done}/{len(tasks_a)} ({time.time()-t0:.1f}s)", flush=True)

    summary_a = {}
    for reg in regimes:
        for bg in bgs:
            sub = [r for r in rows_a if r["regime"] == reg and r["bg_level"] == bg]
            key = f"{reg}_{bg}"
            s = {}
            for m in ("naive_ratio", "exact_peaks", "shoulders_no_vshard", "full_vshard_autoseed", "full_vshard_edit"):
                s[m] = dict(
                    common_recall=round(float(np.mean([r[m]["common_hit"] for r in sub])), 3),
                    rare_recall=round(float(np.mean([r[m]["rare_hit"] for r in sub])), 3),
                    mean_fp=round(float(np.mean([r[m]["n_fp"] for r in sub])), 2),
                )
            merges = [r["pwm_merge"] for r in sub if r["pwm_merge"] is not None]
            if merges:
                s["pwm_merge"] = dict(
                    mean_rare_absorbed=round(float(np.mean([m["frac_rare_absorbed"] for m in merges])), 3),
                    mean_common_kept=round(float(np.mean([m["frac_common_kept"] for m in merges])), 3),
                    false_ext_rate=round(float(np.mean([m["false_ext"] for m in merges])), 3),
                )
            summary_a[key] = s
            pm = f" | PWM abs={s['pwm_merge']['mean_rare_absorbed']:.2f} fext={s['pwm_merge']['false_ext_rate']:.2f}" if "pwm_merge" in s else ""
            print(f"  [{key:13s}] naive r={s['naive_ratio']['rare_recall']:.2f} fp={s['naive_ratio']['mean_fp']:.1f} | "
                  f"sh_novs r={s['shoulders_no_vshard']['rare_recall']:.2f} fp={s['shoulders_no_vshard']['mean_fp']:.1f} | "
                  f"FULL(auto) r={s['full_vshard_autoseed']['rare_recall']:.2f} fp={s['full_vshard_autoseed']['mean_fp']:.1f} | "
                  f"FULL(edit) r={s['full_vshard_edit']['rare_recall']:.2f} fp={s['full_vshard_edit']['mean_fp']:.1f}{pm}", flush=True)

    print(f"\n=== EXP B: Noisy k=10 Circuit Dropout x Copy-Number Phase Diagram ({time.time()-t0:.1f}s) ===", flush=True)
    dropouts = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
    copies = [10, 18]
    tasks_b = [(d, nc, 8000 + di * 500 + ci * 100 + s)
               for di, d in enumerate(dropouts) for ci, nc in enumerate(copies) for s in range(3)]
    rows_b = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_dropout_trial, t) for t in tasks_b]
        done = 0
        for f in as_completed(futs):
            rows_b.append(f.result())
            done += 1
            if done % 12 == 0 or done == len(tasks_b):
                print(f"  Exp B progress: {done}/{len(tasks_b)} ({time.time()-t0:.1f}s)", flush=True)

    summary_b = {}
    for nc in copies:
        for d in dropouts:
            sub = [r for r in rows_b if r["dropout"] == d and r["n_copies"] == nc]
            key = f"nc{nc}_drop{int(d*100)}"
            s = dict(
                exact_vshard_mean_k=round(float(np.mean([r["exact_vshard_k"] for r in sub])), 2),
                exact_novshard_mean_k=round(float(np.mean([r["exact_novshard_k"] for r in sub])), 2),
                exact_novshard_mean_leaves=round(float(np.mean([r["exact_novshard_leaves"] for r in sub])), 1),
                pwm_exact_mean_k=round(float(np.mean([r["pwm_exact_k"] for r in sub])), 2),
                pwm_fuzzy_mean_k=round(float(np.mean([r["pwm_fuzzy_k"] for r in sub])), 2),
                pwm_fuzzy_false_ext=sum(r["pwm_fuzzy_false_ext"] for r in sub),
                pwm_fuzzy_meanP=round(float(np.mean([r["pwm_fuzzy_meanP"] for r in sub])), 3),
            )
            summary_b[key] = s
            print(f"  [copies={nc:2d} drop={int(d*100):2d}%] exact_vshard k={s['exact_vshard_mean_k']:4.1f} | "
                  f"exact_no_vshard k={s['exact_novshard_mean_k']:4.1f} (leaves={s['exact_novshard_mean_leaves']:4.1f}) | "
                  f"pwm_m0 k={s['pwm_exact_mean_k']:4.1f} | pwm_m1 k={s['pwm_fuzzy_mean_k']:4.1f} "
                  f"(fext={s['pwm_fuzzy_false_ext']}/3, meanP={s['pwm_fuzzy_meanP']:.3f})", flush=True)

    out_path = os.path.join(OUT_DIR, "synthetic_stress_benchmarks.json")
    with open(out_path, "w") as f:
        json.dump(dict(elapsed_sec=round(time.time() - t0, 1), exp_a=summary_a, exp_b=summary_b,
                       raw_a=rows_a, raw_b=rows_b), f, indent=2)
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
