"""Cell-type-labelled motif discovery on C. elegans connectome vs matched trained RNNs
using autoseed_graph v0.1.5 (shoulders=True, max_step=1 vs 2, KMAX=16, MNI, Graph-PWMs)."""
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/data")
MODEL_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/models")
OUT_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/connectome_v015_search")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def matrix_to_digraph(mat, labels, thresh=1):
    G = nx.DiGraph()
    n = mat.shape[0]
    for i in range(n):
        G.add_node(i, label=str(labels[i]))
    rs, cs = np.nonzero(mat >= thresh)
    for u, v in zip(rs.tolist(), cs.tolist()):
        if u != v:
            G.add_edge(u, v)
    return G


def top_k_abs_digraph(wmat, labels, n_edges):
    """Build directed graph from top-n_edges off-diagonal |weight| entries."""
    W = np.abs(wmat).copy()
    np.fill_diagonal(W, -1.0)
    flat = W.ravel()
    idx = np.argpartition(flat, -n_edges)[-n_edges:]
    n = W.shape[0]
    G = nx.DiGraph()
    for i in range(n):
        G.add_node(i, label=str(labels[i]))
    for flat_i in idx.tolist():
        u, v = divmod(flat_i, n)
        if u != v:
            G.add_edge(u, v)
    return G


def describe_key(key, label_list):
    lab, A = ag.fragment_arrays(key)
    k = len(lab)
    names = [f"{chr(65+i)}={label_list[l]}" for i, l in enumerate(lab)]
    edges = [f"{chr(65+i)}->{chr(65+j)}" for i in range(k) for j in range(k) if A[i, j]]
    return " ".join(names) + " | " + " ".join(edges)


def run_one(name, G, n_null=199, k0=3, k_max=12, min_count=4, alpha=0.05, max_step=1, seed=0):
    t0 = time.time()
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    nulls = [fm.randomized(G, seed=seed + s, group=grp) for s in range(n_null)]
    t1 = time.time()
    t_lvl = [t1]
    def _on_lvl(k, sel_list, det):
        now = time.time()
        n_tot = len(det["stats"]["keys"]) if det else 0
        n_sh = sum(1 for r in det["selected"] if r["kind"] == "shoulder") if det else 0
        print(f"  [{name} step={max_step}] k={k:2d}: tot={n_tot:6d} sel={len(sel_list):3d} (sh={n_sh:2d}) dt={now - t_lvl[0]:.1f}s", flush=True)
        t_lvl[0] = now
    res, labels, details = fm.grow(
        G, nulls, k0, k_max, min_count=min_count, support="mni",
        shoulders=True, alpha=alpha, max_step=max_step, return_details=True, on_level=_on_lvl,
    )
    t2 = time.time()
    summary = {
        "name": name,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_null": n_null,
        "k0": k0,
        "k_max": k_max,
        "max_step": max_step,
        "alpha": alpha,
        "min_count": min_count,
        "null_sec": round(t1 - t0, 2),
        "grow_sec": round(t2 - t1, 2),
        "labels": labels,
        "levels": {},
    }
    for k, det in details.items():
        sel = det["selected"]
        pwms = ag.graph_pwms(det, label_list=labels) if sel else []
        pwm_by_key = {p["key"]: p for p in pwms}
        recs = []
        for r in sel:
            p = pwm_by_key.get(r["key"])
            recs.append({
                "key_lab": list(r["key"][0]),
                "key_adj": list(r["key"][1]),
                "motif": describe_key(r["key"], labels),
                "kind": r["kind"],
                "observed": int(r["observed"]),
                "expected": round(float(r["expected"]), 3),
                "excess": round(float(r["excess"]), 3),
                "predicted_skirt": round(float(r["predicted_skirt"]), 3),
                "residual": round(float(r["residual"]), 3),
                "p": round(float(r["p"]), 4),
                "phi_trim": round(float(r["phi_trim"]), 2),
                "model_type": r["model_type"],
                "total_ic": round(float(p["total_ic"]), 2) if p else None,
            })
        summary["levels"][str(k)] = {
            "n_selected": len(sel),
            "n_peaks": sum(1 for r in sel if r["kind"] == "peak"),
            "n_shoulders": sum(1 for r in sel if r["kind"] == "shoulder"),
            "motifs": recs,
        }
    max_k = max((int(k) for k, v in summary["levels"].items() if v["n_selected"] > 0), default=0)
    tot_sel = sum(v["n_selected"] for v in summary["levels"].values())
    tot_sh = sum(v["n_shoulders"] for v in summary["levels"].values())
    print(f"[{name}] step={max_step} n={G.number_of_nodes()} e={G.number_of_edges()} "
          f"null={t1-t0:.1f}s grow={t2-t1:.1f}s max_k={max_k} total={tot_sel} (shoulders={tot_sh}) "
          f"by_k={ {int(k): v['n_selected'] for k, v in summary['levels'].items() if v['n_selected']} }",
          flush=True)
    return summary


def main():
    d = np.load(DATA_DIR / "worm.npz")
    M, lab = d["mat"], d["labels"]
    results = {}

    # 1. C. elegans >=3 synapses: push step=1 all the way to KMAX=16 (and keep step=2 up to k=8)
    G3 = matrix_to_digraph(M, lab, thresh=3)
    results["worm_bio_ge3_step1_k16"] = run_one(
        "worm_bio_ge3_step1_k16", G3, n_null=199, k0=3, k_max=16, min_count=4, alpha=0.05, max_step=1, seed=100
    )
    (OUT_DIR / "worm_bio_ge3_step1_k16.json").write_text(json.dumps(results["worm_bio_ge3_step1_k16"], indent=2))

    # 2. C. elegans >=1 synapse (dense): k_max=5 for step=1 vs step=2
    G1 = matrix_to_digraph(M, lab, thresh=1)
    for ms in (1, 2):
        key = f"worm_bio_ge1_step{ms}"
        results[key] = run_one(key, G1, n_null=199, k0=3, k_max=5, min_count=4, alpha=0.05, max_step=ms, seed=100)
        (OUT_DIR / f"{key}.json").write_text(json.dumps(results[key], indent=2))

    # 3. Matched trained whole-worm RNNs (wormwhole8101..8106): matched to >=3 (745 edges, k_max=12)
    #    and matched to >=1 (2194 edges, k_max=5)
    n_e3, n_e1 = G3.number_of_edges(), G1.number_of_edges()
    for idx in range(8101, 8107):
        m = np.load(MODEL_DIR / f"wormwhole{idx}.npz")
        G_tr3 = top_k_abs_digraph(m["whole"], lab, n_e3)
        k3 = f"worm_rnn_{idx}_e745_step2"
        results[k3] = run_one(k3, G_tr3, n_null=199, k0=3, k_max=12, min_count=4, alpha=0.05, max_step=2, seed=100)
        (OUT_DIR / f"{k3}.json").write_text(json.dumps(results[k3], indent=2))

        G_tr1 = top_k_abs_digraph(m["whole"], lab, n_e1)
        k1 = f"worm_rnn_{idx}_e2194_step2"
        results[k1] = run_one(k1, G_tr1, n_null=199, k0=3, k_max=5, min_count=4, alpha=0.05, max_step=2, seed=100)
        (OUT_DIR / f"{k1}.json").write_text(json.dumps(results[k1], indent=2))

    out_path = OUT_DIR / "worm_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
