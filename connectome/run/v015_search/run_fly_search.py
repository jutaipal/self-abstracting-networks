"""Cell-type-labelled motif discovery on larval Drosophila connectome (Left vs Right
hemispheres, early/higher subcircuits, whole brain >=5 synapses) vs matched trained RNNs,
using autoseed_graph v0.1.5 (shoulders=True, max_step=1 vs 2, KMAX=16, MNI, Graph-PWMs).

Saves incremental JSON checkpoints after every completed run.
"""
import argparse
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


def matrix_to_digraph(mat, labels, thresh=5):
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


def canonical_label_signature(key, label_list):
    """Label-name-based canonical key (invariant across graphs with different label subsets)."""
    lab, flat = key
    return (tuple(label_list[i] for i in lab), tuple(flat))


def run_one(name, G, n_null=199, k0=3, k_max=16, min_count=4, alpha=0.05, max_step=1, seed=0):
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
            lab_names = [labels[i] for i in r["key"][0]]
            # Store compact PWM summary (mean present-edge prob, min present-edge prob, mean node prob)
            pwm_summary = None
            if p is not None:
                _, A = ag.fragment_arrays(r["key"])
                pres_probs = [p["edge_probs"][(u, v)][1] for (u, v) in p["edge_probs"] if A[u, v] != 0]
                node_top = [p["node_probs"][v][r["key"][0][v]] for v in range(len(lab_names))]
                pwm_summary = {
                    "total_ic": round(float(p["total_ic"]), 2),
                    "n_obligatory_edges": len(p["obligatory_edges"]),
                    "mean_edge_prob": round(float(np.mean(pres_probs)), 3) if pres_probs else 1.0,
                    "min_edge_prob": round(float(np.min(pres_probs)), 3) if pres_probs else 1.0,
                    "mean_node_prob": round(float(np.mean(node_top)), 3) if node_top else 1.0,
                }
            recs.append({
                "key_lab_names": lab_names,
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
                "pwm": pwm_summary,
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
    by_k = {int(k): v["n_selected"] for k, v in summary["levels"].items() if v["n_selected"]}
    print(f"[{name}] step={max_step} n={G.number_of_nodes()} e={G.number_of_edges()} "
          f"null={t1-t0:.1f}s grow={t2-t1:.1f}s max_k={max_k} total={tot_sel} (shoulders={tot_sh}) by_k={by_k}",
          flush=True)
    # Save individual checkpoint immediately
    (OUT_DIR / f"{name}.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["subcircuits", "hemispheres", "whole", "all"], default="all")
    ap.add_argument("--k-max", type=int, default=16)
    ap.add_argument("--n-null", type=int, default=199)
    args = ap.parse_args()

    d = np.load(DATA_DIR / "fly.npz")
    M, lab, side = d["mat"], d["labels"], d["side"]

    if args.suite in ("subcircuits", "all"):
        # Early (LN, PN, PN-somato) and Higher (KC, MBIN, MBON, MB-FBN, MB-FFN, CN) bio vs 6 matched trained RNNs
        for cname, types, thresh, km1, km2 in [
            ("early", ["LN", "PN", "PN-somato"], 3, 8, 6),
            ("higher", ["KC", "MBIN", "MBON", "MB-FBN", "MB-FFN", "CN"], 5, 7, 6),
        ]:
            idx = np.where(np.isin(lab, types))[0]
            subM = M[np.ix_(idx, idx)]
            subL = lab[idx]
            G_bio = matrix_to_digraph(subM, subL, thresh=thresh)
            run_one(f"fly_{cname}_ge{thresh}_step1", G_bio, n_null=args.n_null,
                    k0=3, k_max=min(args.k_max, km1), min_count=4, alpha=0.05, max_step=1, seed=200)
            run_one(f"fly_{cname}_ge{thresh}_step2", G_bio, n_null=args.n_null,
                    k0=3, k_max=min(args.k_max, km2), min_count=4, alpha=0.05, max_step=2, seed=200)
            # Matched trained RNNs (fly8101..8106) matched to exact edge count of G_bio
            n_edges = G_bio.number_of_edges()
            for mid in range(8101, 8107):
                m = np.load(MODEL_DIR / f"fly{mid}.npz")
                G_rnn = top_k_abs_digraph(m[cname], subL, n_edges)
                run_one(f"fly_{cname}_rnn{mid}_step2", G_rnn, n_null=args.n_null,
                        k0=3, k_max=min(args.k_max, 6), min_count=4, alpha=0.05, max_step=2, seed=200)

    if args.suite in ("hemispheres", "all"):
        # Independent Left & Right hemispheres (>= 5 synapses, all 18 cell-type labels)
        for sname, tag, seed in [("left_id", "left", 300), ("right_id", "right", 500)]:
            idx = np.where(side == sname)[0]
            G_h = matrix_to_digraph(M[np.ix_(idx, idx)], lab[idx], thresh=5)
            run_one(f"fly_{tag}_ge5_step1", G_h, n_null=args.n_null,
                    k0=3, k_max=min(args.k_max, 12), min_count=4, alpha=0.05, max_step=1, seed=seed)
            run_one(f"fly_{tag}_ge5_step2", G_h, n_null=args.n_null,
                    k0=3, k_max=min(args.k_max, 6), min_count=4, alpha=0.05, max_step=2, seed=seed)

    if args.suite in ("whole", "all"):
        # Whole larval Drosophila connectome (>= 5 synapses, 2952 nodes, 14787 edges)
        G_w = matrix_to_digraph(M, lab, thresh=5)
        run_one("fly_whole_ge5_step1", G_w, n_null=args.n_null,
                k0=3, k_max=min(args.k_max, 8), min_count=5, alpha=0.05, max_step=1, seed=700)


if __name__ == "__main__":
    main()
