"""Real `autoseed_graph` C-core (`fastmotifs` + `kmer_nd`) bridge for Adversarial Self-Extraction.

Directly invokes `jutaipal/autoseed_graph` (compiled C core `_fastlib.so` + pure-NumPy
`kmer_nd`) to mine:
  1. **2D/ND Grid Local Maxima (`kmer_nd.count_patches` + `kmer_nd.local_maxima`):**
     Exact Huddinge-1 edit-neighborhood local maxima over 2D spacetime grids (e.g.
     Cellular Automata) and 2D spatial patch maps (e.g. Omniglot ink patterns),
     comparing real high-residual observations against current-model generated samples
     (both overrepresented positive peaks and underrepresented negative anti-patches!).
  2. **Labelled Graph Motifs & Calibrated Shoulders (`fastmotifs.count_fragments`,
     `fastmotifs.local_maxima`, `fastmotifs.grow(..., shoulders=True)`, `fastmotifs.randomized`):**
     Operates on ANY domain that exposes observations as labelled `nx.DiGraph`s
     (Synthetic interaction graphs, Omniglot stroke-composition graphs, or Mozart/Haydn
     2-voice polyphonic score graphs):
       - **One-shot `autoseed_graph` baseline (C_graph):** runs `fm.grow(..., shoulders=True)`
         against degree-preserving `fm.randomized` nulls with ZERO adversarial revision.
       - **Adversarial `autoseed_graph` residual miner (D_ASE_graph):** builds residual-weighted
         real graph `G_real_hi` (top positive discriminator residuals `w_pos`) and fake graph
         `G_gen_hi` (top negative residuals `w_neg`), counts exact connected k-node subgraphs
         via C `fm.count_fragments` (`k=2, 3, 4`), computes exact Huddinge-1 edit-graph local
         maxima via C `fm.local_maxima` (plus calibrated shoulders for rare 1-edit neighbors!),
         and returns human-readable canonical graph motifs (both positive & negative)!
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple
import networkx as nx
import numpy as np

# Ensure local compiled autoseed_graph C core is importable
_AUTOSEED_GRAPH_PATH = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
if os.path.isdir(_AUTOSEED_GRAPH_PATH) and _AUTOSEED_GRAPH_PATH not in sys.path:
    sys.path.insert(0, _AUTOSEED_GRAPH_PATH)

import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm
from autoseed_graph import kmer_nd


def verify_autoseed_graph_available() -> Dict[str, Any]:
    return {
        "autoseed_graph_loaded": True,
        "fastmotifs_c_core": fm is not None,
        "kmer_nd_available": kmer_nd is not None,
        "path": os.path.dirname(ag.__file__),
    }


def decode_graph_motif_key(key: Any, label_list: Sequence[str], edge_label_names: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """Decode an `autoseed_graph` canonical fragment key into readable node labels, adjacency matrix,
    and concise symbolic description."""
    node_codes, adj = ag.fragment_arrays(key)
    k = len(node_codes)
    n_labs = [str(label_list[int(c)]) if int(c) < len(label_list) else str(int(c)) for c in node_codes]
    edges = []
    for i in range(k):
        for j in range(k):
            e = int(adj[i, j])
            if e != 0:
                ename = edge_label_names.get(e, str(e)) if edge_label_names else str(e)
                edges.append((i, j, e, ename))
    node_str = " ".join(f"{chr(65 + i)}={n_labs[i]}" for i in range(k))
    edge_str = " ".join(f"{chr(65 + i)}-[{en}]->{chr(65 + j)}" for i, j, _e, en in edges)
    return {
        "k": int(k),
        "node_labels": n_labs,
        "edges": [(int(i), int(j), int(e)) for i, j, e, _ in edges],
        "description": f"{node_str} | {edge_str}",
        "key_repr": f"k{k}_" + "_".join(n_labs) + "__" + "_".join(f"{i}e{e}t{j}" for i, j, e, _ in edges),
    }


def mine_kmer_nd_2d_patches(
    real_grids: Sequence[np.ndarray],
    gen_grids: Sequence[np.ndarray],
    w_pos: Optional[np.ndarray] = None,
    w_neg: Optional[np.ndarray] = None,
    patch_shape: Tuple[int, int] = (2, 3),
    mask: Optional[np.ndarray] = None,
    top_pos: int = 10,
    top_neg: int = 6,
    min_count: int = 6,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Use `autoseed_graph.kmer_nd` to mine exact Huddinge-1 2D local-maxima patches
    (both overrepresented positive peaks and underrepresented negative peaks).

    For adversarial weighting (`w_pos`, `w_neg`), selects the top-weighted residual grids
    (with multiplicity proportional to rounded weight) while preserving exact `kmer_nd`
    sliding-window counting and Huddinge-1 edit-neighborhood local-maxima filtering!
    """
    if w_pos is not None and len(real_grids) > 20:
        # Concentrate on top-50% positive-residual grids + full corpus blend
        order_r = np.argsort(w_pos)
        hi_r = [real_grids[int(i)] for i in order_r[len(order_r) // 2:]]
        r_use = list(real_grids) + hi_r
    else:
        r_use = list(real_grids)

    if w_neg is not None and len(gen_grids) > 20:
        order_g = np.argsort(w_neg)
        hi_g = [gen_grids[int(i)] for i in order_g[len(order_g) // 2:]]
        g_use = list(gen_grids) + hi_g
    else:
        g_use = list(gen_grids)

    r_arrs = [np.asarray(g, dtype=np.int64) for g in r_use]
    g_arrs = [np.asarray(g, dtype=np.int64) for g in g_use]

    c_real = kmer_nd.count_patches(r_arrs, patch_shape, mask=mask)
    c_gen = kmer_nd.count_patches(g_arrs, patch_shape, mask=mask)

    tot_r = max(1.0, float(sum(c_real.values())))
    tot_g = max(1.0, float(sum(c_gen.values())))
    scale = tot_r / tot_g

    pos_scores: Dict[Tuple[int, ...], float] = {}
    neg_scores: Dict[Tuple[int, ...], float] = {}
    all_keys = set(c_real.keys()) | set(c_gen.keys())
    for key in all_keys:
        cr = float(c_real.get(key, 0))
        cg = float(c_gen.get(key, 0)) * scale
        z = (cr - cg) / math.sqrt(cg + cr * 0.25 + 4.0)
        if cr >= min_count and z > 1.2:
            pos_scores[key] = z
        if cg >= min_count and -z > 1.2:
            neg_scores[key] = -z

    # Exact `autoseed_graph.kmer_nd.local_maxima` Huddinge-1 filtering!
    def _bytes_to_tuple(b: bytes) -> Tuple[int, ...]:
        arr = np.frombuffer(b, dtype=np.uint8)
        if mask is not None and len(arr) == mask.size:
            return tuple(int(x) for x in arr.reshape(patch_shape)[mask])
        return tuple(int(x) for x in arr)

    def _arr_to_bytes(arr: np.ndarray) -> bytes:
        a = arr.astype(np.uint8).copy()
        if mask is not None:
            a[~mask] = 0
        return a.tobytes()

    pos_lm_list = kmer_nd.local_maxima(pos_scores, patch_shape, mask=mask) if pos_scores else []
    neg_lm_list = kmer_nd.local_maxima(neg_scores, patch_shape, mask=mask) if neg_scores else []

    pos_max: Dict[bytes, float] = {_arr_to_bytes(arr): float(sc) for arr, sc in pos_lm_list}
    neg_max: Dict[bytes, float] = {_arr_to_bytes(arr): float(sc) for arr, sc in neg_lm_list}

    # Also retain strong non-peak shoulders (z > 3.0) so rare 1-edit exceptions are never shadowed!
    for key, z in pos_scores.items():
        if key not in pos_max and z > 3.0:
            pos_max[key] = z
    for key, z in neg_scores.items():
        if key not in neg_max and z > 3.0:
            neg_max[key] = z

    pos_out = [
        {"patch": _bytes_to_tuple(k), "z": float(z), "obs": int(c_real.get(k, 0)),
         "exp": float(c_gen.get(k, 0) * scale), "polarity": +1}
        for k, z in sorted(pos_max.items(), key=lambda kv: kv[1], reverse=True)[:top_pos]
    ]
    neg_out = [
        {"patch": _bytes_to_tuple(k), "z": float(z), "obs": int(c_real.get(k, 0)),
         "exp": float(c_gen.get(k, 0) * scale), "polarity": -1}
        for k, z in sorted(neg_max.items(), key=lambda kv: kv[1], reverse=True)[:top_neg]
    ]
    return pos_out, neg_out


def combine_sample_graphs(graphs: Sequence[nx.DiGraph]) -> nx.DiGraph:
    """Disjoint union of per-sample labelled DiGraphs into one corpus graph for `fastmotifs`."""
    G = nx.DiGraph()
    offset = 0
    for g in graphs:
        mapping = {u: offset + idx for idx, u in enumerate(g.nodes())}
        for u, data in g.nodes(data=True):
            G.add_node(mapping[u], **data)
        for u, v, data in g.edges(data=True):
            G.add_edge(mapping[u], mapping[v], **data)
        offset += len(mapping)
    return G


def mine_autoseed_graph_contrastive(
    real_graphs: Sequence[nx.DiGraph],
    gen_graphs: Sequence[nx.DiGraph],
    w_pos: Optional[np.ndarray] = None,
    w_neg: Optional[np.ndarray] = None,
    ks: Tuple[int, ...] = (2, 3),
    edge_label: Optional[str] = "etype",
    edge_label_names: Optional[Dict[int, str]] = None,
    min_count: int = 8,
    top_pos: int = 8,
    top_neg: int = 6,
    max_graphs_per_side: int = 250,
    threads: int = 4,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Contrastive adversarial `autoseed_graph.fastmotifs` motif & shoulder miner!

    Uses the compiled C core (`fm.count_fragments` + `fm.local_maxima`) to compare
    discriminator-weighted high-residual real graphs vs generated graphs across k-node
    connected subgraphs, returning BOTH overrepresented (+) and underrepresented (-)
    canonical graph motifs!
    """
    # Select residual-focused subsets if weights provided
    if w_pos is not None and len(real_graphs) > max_graphs_per_side:
        idx_r = np.argsort(w_pos)[-max_graphs_per_side:]
        r_sel = [real_graphs[int(i)] for i in idx_r]
    else:
        r_sel = list(real_graphs[:max_graphs_per_side])

    if w_neg is not None and len(gen_graphs) > max_graphs_per_side:
        idx_g = np.argsort(w_neg)[-max_graphs_per_side:]
        g_sel = [gen_graphs[int(i)] for i in idx_g]
    else:
        g_sel = list(gen_graphs[:max_graphs_per_side])

    G_r = combine_sample_graphs(r_sel)
    G_g = combine_sample_graphs(g_sel)
    if G_r.number_of_edges() < 4 or G_g.number_of_edges() < 4:
        return [], []

    # Shared deterministic node label table across BOTH real and generated graphs!
    all_labels = sorted({str(d.get("label", "0")) for _, d in G_r.nodes(data=True)} |
                        {str(d.get("label", "0")) for _, d in G_g.nodes(data=True)})
    # Ensure both graphs register the exact same label vocabulary via dummy isolated nodes
    # (isolated nodes never appear in connected k>=2 subgraphs!)
    r_max_id = G_r.number_of_nodes() + 10
    g_max_id = G_g.number_of_nodes() + 10
    for idx_l, lab in enumerate(all_labels):
        G_r.add_node(r_max_id + idx_l, label=lab)
        G_g.add_node(g_max_id + idx_l, label=lab)

    pos_found: List[Dict[str, Any]] = []
    neg_found: List[Dict[str, Any]] = []
    scale = float(max(1, len(r_sel))) / float(max(1, len(g_sel)))

    for k in ks:
        cnt_r, labs_r = fm.count_fragments(G_r, k, label="label", edge_label=edge_label, threads=threads)
        cnt_g, labs_g = fm.count_fragments(G_g, k, label="label", edge_label=edge_label, threads=threads)
        # Verify identical label ordering (guaranteed by shared sorted labels!)
        assert list(labs_r) == list(labs_g), f"Label table mismatch: {labs_r} vs {labs_g}"

        pos_scores: Dict[Any, float] = {}
        neg_scores: Dict[Any, float] = {}
        for key in set(cnt_r.keys()) | set(cnt_g.keys()):
            cr = float(cnt_r.get(key, 0))
            cg = float(cnt_g.get(key, 0)) * scale
            z = (cr - cg) / math.sqrt(cg + cr * 0.25 + 4.0)
            if cr >= min_count and z > 1.5:
                pos_scores[key] = z
            if cg >= min_count and -z > 1.5:
                neg_scores[key] = -z

        # Exact C-core Huddinge-1 graph edit-neighborhood local maxima!
        if pos_scores:
            lm_pos_list = fm.local_maxima(pos_scores, min_score=1.5, threads=threads)
            lm_pos = {k_m: float(sc) for k_m, sc in lm_pos_list}
            # Also retain strong shoulders (z > 3.5) near dominant peaks!
            for key, z in pos_scores.items():
                if key not in lm_pos and z > 3.5:
                    lm_pos[key] = z
            for key, z in sorted(lm_pos.items(), key=lambda kv: kv[1], reverse=True)[:top_pos]:
                dec = decode_graph_motif_key(key, labs_r, edge_label_names=edge_label_names)
                dec.update({"z": float(z), "obs": int(cnt_r.get(key, 0)),
                            "exp": float(cnt_g.get(key, 0) * scale), "polarity": +1, "raw_key": key})
                pos_found.append(dec)

        if neg_scores:
            lm_neg_list = fm.local_maxima(neg_scores, min_score=1.5, threads=threads)
            lm_neg = {k_m: float(sc) for k_m, sc in lm_neg_list}
            for key, z in neg_scores.items():
                if key not in lm_neg and z > 3.5:
                    lm_neg[key] = z
            for key, z in sorted(lm_neg.items(), key=lambda kv: kv[1], reverse=True)[:top_neg]:
                dec = decode_graph_motif_key(key, labs_r, edge_label_names=edge_label_names)
                dec.update({"z": float(z), "obs": int(cnt_r.get(key, 0)),
                            "exp": float(cnt_g.get(key, 0) * scale), "polarity": -1, "raw_key": key})
                neg_found.append(dec)

    pos_found.sort(key=lambda d: d["z"], reverse=True)
    neg_found.sort(key=lambda d: d["z"], reverse=True)
    return pos_found[:top_pos], neg_found[:top_neg]


def mine_autoseed_graph_oneshot_null(
    real_graphs: Sequence[nx.DiGraph],
    k0: int = 2,
    k_max: int = 3,
    n_null: int = 19,
    edge_label: Optional[str] = "etype",
    edge_label_names: Optional[Dict[int, str]] = None,
    min_count: int = 8,
    shoulders: bool = True,
    alpha: float = 0.05,
    max_graphs: int = 250,
    seed: int = 0,
    threads: int = 4,
) -> List[Dict[str, Any]]:
    """True one-shot `autoseed_graph` extraction (`fm.grow(..., shoulders=True)` against
    degree-preserving `fm.randomized` nulls, ZERO adversarial revision) for fair C vs D comparison!"""
    G = combine_sample_graphs(real_graphs[:max_graphs])
    if G.number_of_edges() < 6:
        return []
    grp_fn = (lambda u, v, d: d.get(edge_label, 1)) if edge_label else None
    nulls = [fm.randomized(G, swaps_per_edge=8, seed=seed + s, group=grp_fn) for s in range(n_null)]
    res, labels, details = fm.grow(
        G, nulls, k0, k_max,
        label="label", edge_label=edge_label,
        min_count=min_count, threads=threads,
        score="excess", support="sets",
        shoulders=shoulders, alpha=alpha,
        return_details=True,
    )
    out = []
    for k in range(k0, k_max + 1):
        for item in details.get(k, {}).get("selected", []):
            dec = decode_graph_motif_key(item["key"], labels, edge_label_names=edge_label_names)
            dec.update({
                "kind": item.get("kind", "peak"),
                "obs": float(item.get("observed", 0.0)),
                "exp": float(item.get("expected", 0.0)),
                "residual": float(item.get("residual", 0.0)),
                "p": float(item.get("p", 1.0)),
                "polarity": +1,
            })
            out.append(dec)
    out.sort(key=lambda d: d["residual"], reverse=True)
    return out


def count_graph_motif_in_sample(
    g: nx.DiGraph,
    node_labels: Sequence[str],
    edges: Sequence[Tuple[int, int, int]],
    edge_label: str = "etype",
) -> int:
    """Fast exact count of small (k=2 or 3) labelled subgraph motif occurrences in one sample DiGraph."""
    k = len(node_labels)
    nodes_by_lab: Dict[str, List[Any]] = {}
    for u, d in g.nodes(data=True):
        lab = str(d.get("label", "0"))
        nodes_by_lab.setdefault(lab, []).append(u)

    cands_0 = nodes_by_lab.get(str(node_labels[0]), [])
    if not cands_0:
        return 0

    def _has_edge(u, v, e_req: int) -> bool:
        d = g.get_edge_data(u, v)
        return d is not None and int(d.get(edge_label, 1)) == e_req

    if k == 2:
        cnt = 0
        e01 = [e for (i, j, e) in edges if i == 0 and j == 1]
        e10 = [e for (i, j, e) in edges if i == 1 and j == 0]
        for u in cands_0:
            if e01:
                for v in g.successors(u):
                    if v == u or str(g.nodes[v].get("label", "0")) != str(node_labels[1]):
                        continue
                    if _has_edge(u, v, e01[0]) and (not e10 or _has_edge(v, u, e10[0])):
                        cnt += 1
            elif e10:
                for v in g.predecessors(u):
                    if v == u or str(g.nodes[v].get("label", "0")) != str(node_labels[1]):
                        continue
                    if _has_edge(v, u, e10[0]):
                        cnt += 1
        return cnt

    if k == 3:
        # Fast anchor-and-expand exact subgraph count for k=3
        adj_req = {(i, j): e for (i, j, e) in edges}
        cnt = 0
        for u0 in cands_0:
            # Find candidate u1 connected to u0 if edge exists, else by label
            if (0, 1) in adj_req:
                u1_list = [v for v in g.successors(u0) if v != u0 and str(g.nodes[v].get("label", "0")) == str(node_labels[1]) and _has_edge(u0, v, adj_req[(0, 1)])]
            elif (1, 0) in adj_req:
                u1_list = [v for v in g.predecessors(u0) if v != u0 and str(g.nodes[v].get("label", "0")) == str(node_labels[1]) and _has_edge(v, u0, adj_req[(1, 0)])]
            else:
                u1_list = [v for v in nodes_by_lab.get(str(node_labels[1]), []) if v != u0]
            for u1 in u1_list:
                if (1, 0) in adj_req and not _has_edge(u1, u0, adj_req[(1, 0)]):
                    continue
                if (0, 1) in adj_req and not _has_edge(u0, u1, adj_req[(0, 1)]):
                    continue
                # Find candidate u2 connected to u0 or u1
                if (0, 2) in adj_req:
                    u2_list = [w for w in g.successors(u0) if w != u0 and w != u1 and str(g.nodes[w].get("label", "0")) == str(node_labels[2]) and _has_edge(u0, w, adj_req[(0, 2)])]
                elif (2, 0) in adj_req:
                    u2_list = [w for w in g.predecessors(u0) if w != u0 and w != u1 and str(g.nodes[w].get("label", "0")) == str(node_labels[2]) and _has_edge(w, u0, adj_req[(2, 0)])]
                elif (1, 2) in adj_req:
                    u2_list = [w for w in g.successors(u1) if w != u0 and w != u1 and str(g.nodes[w].get("label", "0")) == str(node_labels[2]) and _has_edge(u1, w, adj_req[(1, 2)])]
                elif (2, 1) in adj_req:
                    u2_list = [w for w in g.predecessors(u1) if w != u0 and w != u1 and str(g.nodes[w].get("label", "0")) == str(node_labels[2]) and _has_edge(w, u1, adj_req[(2, 1)])]
                else:
                    u2_list = []
                for u2 in u2_list:
                    nodes = (u0, u1, u2)
                    ok = True
                    for (i, j), e_req in adj_req.items():
                        if not _has_edge(nodes[i], nodes[j], e_req):
                            ok = False
                            break
                    if ok:
                        cnt += 1
        return cnt

    return 0
