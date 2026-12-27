"""Independent Left vs Right hemisphere replication on larval Drosophila (early circuit >=3
and full hemisphere >=3) + closed-core extension analysis (min_added_degree=2) on C. elegans
and Drosophila to separate true recurrent circuits from 1-edge dangling-leaf tree riders."""
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm

from run_fly_search import DATA_DIR, OUT_DIR, describe_key, matrix_to_digraph, run_one


def main():
    d = np.load(DATA_DIR / "fly.npz")
    M, lab, side = d["mat"], d["labels"], d["side"]

    # 1. Bilateral Left vs Right replication on fly_early (LN, PN, PN-somato, >=3 synapses)
    early_mask = np.isin(lab, ["LN", "PN", "PN-somato"])
    for sname, tag, seed in [("left_id", "left", 800), ("right_id", "right", 900)]:
        idx = np.where(early_mask & (side == sname))[0]
        G_h = matrix_to_digraph(M[np.ix_(idx, idx)], lab[idx], thresh=3)
        run_one(f"fly_early_{tag}_ge3_step1", G_h, n_null=199, k0=3, k_max=10,
                min_count=3, alpha=0.05, max_step=1, seed=seed)
        run_one(f"fly_early_{tag}_ge3_step2", G_h, n_null=199, k0=3, k_max=6,
                min_count=3, alpha=0.05, max_step=2, seed=seed)

    # 2. Full 18-cell-type Left vs Right hemispheres at >=3 synapses (k0=3..6)
    for sname, tag, seed in [("left_id", "left", 1100), ("right_id", "right", 1300)]:
        idx = np.where(side == sname)[0]
        G_h = matrix_to_digraph(M[np.ix_(idx, idx)], lab[idx], thresh=3)
        run_one(f"fly_{tag}_ge3_step1", G_h, n_null=199, k0=3, k_max=6,
                min_count=4, alpha=0.05, max_step=1, seed=seed)

    # 3. Closed core_extensions (min_added_degree=2, zero dangling leaves) on top k=3 seeds of:
    #    (a) C. elegans >=3 (motor reciprocal seed & sensory reciprocal shoulder)
    #    (b) fly_early >=3 (LN reciprocal peak & PN->(LN<->LN) shoulder)
    ce_summary = {}
    dw = np.load(DATA_DIR / "worm.npz")
    Gw = matrix_to_digraph(dw["mat"], dw["labels"], thresh=3)
    w_labs = sorted({Gw.nodes[u]["label"] for u in Gw.nodes}, key=str)
    w_grp = lambda u, v, data: (Gw.nodes[u]["label"], Gw.nodes[v]["label"])
    w_nulls = [fm.randomized(Gw, seed=1500 + s, group=w_grp) for s in range(199)]
    for sname, sl, sA in [
        ("worm_M_recip", [w_labs.index("M")] * 3, [[0, 0, 0], [0, 0, 1], [1, 1, 0]]),
        ("worm_S_recip", [w_labs.index("S")] * 3, [[0, 0, 0], [0, 0, 1], [1, 1, 0]]),
    ]:
        sk = fm.canonical_c(sl, np.array(sA, int))
        ce1 = ag.core_extensions(Gw, w_nulls, sk, support="mni", min_count=4, min_added_degree=1)
        ce2 = ag.core_extensions(Gw, w_nulls, sk, support="mni", min_count=4, min_added_degree=2)
        ce_summary[sname] = {
            "seed": describe_key(sk, w_labs),
            "n_all": len(ce1["selected"]),
            "n_dangling": sum(1 for r in ce1["selected"] if r["is_dangling_leaf"]),
            "n_closed": len(ce2["selected"]),
            "closed_motifs": [
                {
                    "motif": describe_key(r["key"], w_labs),
                    "kind": r["kind"],
                    "added_degree": r["added_degree"],
                    "observed": r["observed"],
                    "expected": round(r["expected"], 3),
                    "residual": round(r["residual"], 3),
                    "p": round(r["p"], 4),
                }
                for r in ce2["selected"]
            ],
        }
        print(f"[core_extensions {sname}] all={len(ce1['selected'])} dangling={ce_summary[sname]['n_dangling']} closed={len(ce2['selected'])}", flush=True)

    idx_e = np.where(early_mask)[0]
    Ge = matrix_to_digraph(M[np.ix_(idx_e, idx_e)], lab[idx_e], thresh=3)
    e_labs = sorted({Ge.nodes[u]["label"] for u in Ge.nodes}, key=str)
    e_grp = lambda u, v, data: (Ge.nodes[u]["label"], Ge.nodes[v]["label"])
    e_nulls = [fm.randomized(Ge, seed=1700 + s, group=e_grp) for s in range(199)]
    for sname, sl, sA in [
        ("fly_LN_recip", [e_labs.index("LN")] * 3, [[0, 0, 0], [0, 0, 1], [1, 1, 0]]),
        ("fly_PN_LN_recip", [e_labs.index("LN"), e_labs.index("LN"), e_labs.index("PN")], [[0, 1, 0], [1, 0, 0], [1, 1, 0]]),
    ]:
        sk = fm.canonical_c(sl, np.array(sA, int))
        ce1 = ag.core_extensions(Ge, e_nulls, sk, support="mni", min_count=4, min_added_degree=1)
        ce2 = ag.core_extensions(Ge, e_nulls, sk, support="mni", min_count=4, min_added_degree=2)
        ce_summary[sname] = {
            "seed": describe_key(sk, e_labs),
            "n_all": len(ce1["selected"]),
            "n_dangling": sum(1 for r in ce1["selected"] if r["is_dangling_leaf"]),
            "n_closed": len(ce2["selected"]),
            "closed_motifs": [
                {
                    "motif": describe_key(r["key"], e_labs),
                    "kind": r["kind"],
                    "added_degree": r["added_degree"],
                    "observed": r["observed"],
                    "expected": round(r["expected"], 3),
                    "residual": round(r["residual"], 3),
                    "p": round(r["p"], 4),
                }
                for r in ce2["selected"]
            ],
        }
        print(f"[core_extensions {sname}] all={len(ce1['selected'])} dangling={ce_summary[sname]['n_dangling']} closed={len(ce2['selected'])}", flush=True)

    (OUT_DIR / "core_extensions_summary.json").write_text(json.dumps(ce_summary, indent=2))
    print("Saved core_extensions_summary.json", flush=True)


if __name__ == "__main__":
    main()
