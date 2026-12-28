"""Hierarchical Renormalisation-Group Autoseed (`hierarchical_autoseed`):
Discovers multi-level functional hierarchies (motifs -> motifs-of-motifs -> motifs-of-motifs-of-motifs)
on arbitrary labelled directed graphs (digital logic CPU netlists, biological connectomes, RNNs).

At each hierarchy level L = 0, 1, ..., max_levels - 1:
  1. Runs calibrated autoseed_graph v0.1.7 discovery (`fm.grow` with grouped reciprocal-dyad nulls,
     vertical_shard=True, neighbourhood='edit', shoulders=True, alpha=0.05) on G^(L).
  2. Distinguishes true higher-order super-motifs (containing >= 1 or >= 2 contracted super-nodes
     from earlier levels) from leftover uncontracted raw-node motifs.
  3. Selects the top validated motif(s) at Level L (requiring >= min_pack_instances vertex-disjoint
     instances), packs maximal vertex-disjoint instances via VF2, and contracts each instance into
     a single typed super-node `L{L}_M{idx}` while preserving all external boundary wires.
  4. Stops cleanly when no statistically significant higher-order motif (with >= min_pack_instances
     disjoint copies) remains on the contracted super-graph G^(L+1).
"""
from collections import Counter
import re
import time
import numpy as np
import networkx as nx

_SUPER_RE = re.compile(r"^L\d+_M\d+$")


def _is_super_label(s):
    return bool(_SUPER_RE.match(str(s)))

import sys
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm


def format_motif_key(key, label_list):
    lab, flat = key
    k = len(lab)
    nm = [chr(65 + i) for i in range(k)]
    ns = " ".join(f"{nm[i]}={label_list[lab[i]]}" for i in range(k))
    es = " ".join(f"{nm[i]}->{nm[j]}" for i in range(k) for j in range(k) if flat[i * k + j])
    return f"{ns} | {es}"


def _vf2_disjoint_pack(G, key, label_list, occupied, label="label", max_scan=50000):
    """Find a deterministic maximal vertex-disjoint packing of induced instances of `key` in G
    using only nodes not in `occupied`. Returns list of tuples of node IDs."""
    lab, flat = key
    k = len(lab)
    M = nx.DiGraph()
    for i, lc in enumerate(lab):
        M.add_node(i, _lab=label_list[lc])
    for i in range(k):
        for j in range(k):
            if flat[i * k + j]:
                M.add_edge(i, j)

    needed = {label_list[lc] for lc in lab}
    sub_nodes = [u for u in G.nodes if u not in occupied and G.nodes[u][label] in needed]
    if len(sub_nodes) < k:
        return []
    sub_set = set(sub_nodes)
    H = nx.DiGraph()
    for u in sub_nodes:
        H.add_node(u, _lab=G.nodes[u][label])
    for u, v in G.edges():
        if u != v and u in sub_set and v in sub_set:
            H.add_edge(u, v)

    gm = nx.algorithms.isomorphism.DiGraphMatcher(H, M, node_match=lambda a, b: a["_lab"] == b["_lab"])
    # Collect unique candidate vertex sets up to max_scan, then pack deterministically
    packed = []
    local_occ = set(occupied)
    seen_sets = set()
    scanned = 0
    for mp in gm.subgraph_isomorphisms_iter():
        scanned += 1
        if scanned > max_scan:
            break
        verts = tuple(sorted(mp.keys(), key=str))
        if verts in seen_sets:
            continue
        seen_sets.add(verts)
        if any(u in local_occ for u in verts):
            continue
        # Preserve canonical role order (role 0..k-1)
        inv = {v: u for u, v in mp.items()}
        packed.append(tuple(inv[i] for i in range(k)))
        local_occ.update(verts)
    return packed


def _contract_level(G, selected_motifs, label_list, level, label="label",
                    max_motifs_contract=2, min_pack_instances=4):
    """Contract up to `max_motifs_contract` top validated motifs into disjoint typed super-nodes.
    Returns (G_next, contractions_list, node_to_raw_members)."""
    occupied = set()
    contractions = []
    node_map = {}  # old_node -> new_node_id
    new_node_attrs = {}

    for m_idx, m in enumerate(selected_motifs):
        if len(contractions) >= max_motifs_contract:
            break
        key = m["key"]
        packed = _vf2_disjoint_pack(G, key, label_list, occupied, label=label)
        if len(packed) < min_pack_instances:
            continue
        super_type = f"L{level + 1}_M{len(contractions)}"
        for inst_i, tup in enumerate(packed):
            sid = f"{super_type}#{inst_i}"
            occupied.update(tup)
            # Inherit side if present (same side -> keep, else 'cross')
            sides = {G.nodes[u].get("side") for u in tup if "side" in G.nodes[u]}
            side_val = next(iter(sides)) if len(sides) == 1 else ("cross" if sides else None)
            # Track total Level-0 raw nodes contained inside this super-node
            raw_size = sum(int(G.nodes[u].get("raw_size", 1)) for u in tup)
            attrs = {label: super_type, "raw_size": raw_size, "level": level + 1}
            if side_val is not None:
                attrs["side"] = side_val
            new_node_attrs[sid] = attrs
            for u in tup:
                node_map[u] = sid

        contractions.append(dict(
            super_type=super_type,
            source_k=len(key[0]),
            motif=m["motif"],
            observed_mni=m["observed"],
            expected_mni=m["expected"],
            p=m["p"],
            n_packed_disjoint=len(packed),
            n_super_children=sum(1 for c in key[0] if _is_super_label(label_list[c])),
            raw_nodes_per_instance=int(round(np.mean([
                sum(int(G.nodes[u].get("raw_size", 1)) for u in tup) for tup in packed
            ]))),
        ))

    if not contractions:
        return G, [], {}

    G_next = nx.DiGraph()
    # Add contracted super-nodes
    for sid, attrs in new_node_attrs.items():
        G_next.add_node(sid, **attrs)
    # Add uncontracted nodes
    for u, data in G.nodes(data=True):
        if u not in node_map:
            node_map[u] = u
            dcopy = dict(data)
            dcopy.setdefault("raw_size", 1)
            dcopy.setdefault("level", 0)
            G_next.add_node(u, **dcopy)
    # Rewire boundary edges between super-nodes & uncontracted nodes (no self-loops)
    for u, v in G.edges():
        nu, nv = node_map[u], node_map[v]
        if nu != nv:
            G_next.add_edge(nu, nv)

    return G_next, contractions, node_map


def hierarchical_autoseed(
    G,
    name="graph",
    label="label",
    use_side=False,
    max_levels=4,
    k0=3,
    k_max=4,
    n_null=99,
    min_count=4,
    min_pack_instances=4,
    max_motifs_contract=2,
    alpha=0.05,
    neighbourhood="edit",
    seed=42,
):
    """Run recursive multi-level Autoseed self-abstraction on G.

    At each level L = 0 .. max_levels - 1:
      - Discovers calibrated motifs using grouped reciprocal-dyad nulls + vertical_shard + shoulders.
      - For L >= 1, strictly requires contracted motifs to involve >= 1 super-node from earlier
        levels so leftover uncontracted raw motifs are never miscounted as hierarchical abstractions!
      - Contracts maximal vertex-disjoint instances into typed super-nodes and recurses.
    """
    t0 = time.time()
    G_cur = nx.DiGraph()
    for u, d in G.nodes(data=True):
        dc = dict(d)
        dc.setdefault("raw_size", 1)
        dc.setdefault("level", 0)
        G_cur.add_node(u, **dc)
    for u, v in G.edges():
        if u != v:
            G_cur.add_edge(u, v)

    n0 = G_cur.number_of_nodes()
    e0 = G_cur.number_of_edges()
    levels_log = []
    hierarchy_depth = 0

    for lv in range(max_levels):
        tl = time.time()
        n_cur = G_cur.number_of_nodes()
        e_cur = G_cur.number_of_edges()
        if n_cur < k0 or e_cur < k0:
            break

        if use_side:
            grp = lambda u, v, d: (G_cur.nodes[u][label], G_cur.nodes[u].get("side", "na"),
                                   G_cur.nodes[v][label], G_cur.nodes[v].get("side", "na"))
        else:
            grp = lambda u, v, d: (G_cur.nodes[u][label], G_cur.nodes[v][label])

        nulls = [fm.randomized_reciprocal(G_cur, seed=seed + lv * 10000 + r, group=grp) for r in range(n_null)]
        res, label_list, details = fm.grow(
            G_cur, nulls, k0, k_max, label=label, min_count=min_count, support="mni",
            shoulders=True, vertical_shard=True, neighbourhood=neighbourhood,
            alpha=alpha, n_parts=1, return_details=True,
        )

        # Collect all selected motifs across k=k0..k_max, tagging whether they use super-nodes
        all_sel = []
        for k in sorted(details.keys()):
            for r in details[k]["selected"]:
                key = r["key"]
                n_sup = sum(1 for c in key[0] if _is_super_label(label_list[c]))
                n_cur_lv_sup = sum(1 for c in key[0] if label_list[c].startswith(f"L{lv}_M"))
                degs = [sum(1 for j in range(k) if key[1][i * k + j] or key[1][j * k + i]) for i in range(k)]
                all_sel.append(dict(
                    k=k,
                    key=key,
                    motif=format_motif_key(key, label_list),
                    kind=r["kind"],
                    observed=int(r["observed"]),
                    expected=round(float(r["expected"]), 3),
                    excess=round(float(r["excess"]), 3),
                    p=round(float(r["p"]), 4),
                    n_super_nodes=n_sup,
                    n_prev_level_super=n_cur_lv_sup,
                    min_undir_deg=int(min(degs)),
                    n_edges=int(sum(1 for e in key[1] if e != 0)),
                ))

        # For Level 0, any validated motif is eligible; for Level >= 1, require genuine hierarchical
        # composition (at least 1 super-node from earlier levels, prioritizing >= 1 from level lv!)
        if lv == 0:
            eligible = list(all_sel)
        else:
            eligible = [m for m in all_sel if m["n_super_nodes"] >= 1]

        # Prioritize largest k closed circuits with strong excess (and for lv>=1, containing >=2 super-nodes or prev-level super-nodes)
        eligible.sort(key=lambda m: (
            -(1 if (lv > 0 and m["n_prev_level_super"] >= 1) else 0),
            -(1 if m["n_super_nodes"] >= 2 else 0),
            -(1 if m["min_undir_deg"] >= 2 else 0),
            -m["k"],
            -m["excess"],
        ))

        G_next, contractions, _ = _contract_level(
            G_cur, eligible, label_list, level=lv, label=label,
            max_motifs_contract=max_motifs_contract, min_pack_instances=min_pack_instances,
        )

        n_hier_1 = sum(1 for m in all_sel if m["n_super_nodes"] >= 1)
        n_hier_2 = sum(1 for m in all_sel if m["n_super_nodes"] >= 2)
        dt = time.time() - tl
        rec = dict(
            level=lv,
            n_nodes_in=n_cur,
            n_edges_in=e_cur,
            n_labels_in=len(label_list),
            n_selected_total=len(all_sel),
            n_selected_with_ge1_super=n_hier_1,
            n_selected_with_ge2_super=n_hier_2,
            top_selected=[{k_: v_ for k_, v_ in m.items() if k_ != "key"} for m in eligible[:6]],
            contractions=contractions,
            n_nodes_out=G_next.number_of_nodes(),
            n_edges_out=G_next.number_of_edges(),
            compression_ratio=round(n0 / max(1, G_next.number_of_nodes()), 2),
            elapsed_sec=round(dt, 2),
        )
        levels_log.append(rec)

        print(
            f"  [{name}] Level {lv}: N={n_cur}->{G_next.number_of_nodes()} (x{rec['compression_ratio']:.2f}) "
            f"E={e_cur}->{G_next.number_of_edges()} | sel={len(all_sel)} (sup>=1:{n_hier_1}, sup>=2:{n_hier_2}) "
            f"| contracted={len(contractions)} [{dt:.1f}s]",
            flush=True,
        )
        for c in contractions:
            print(f"      -> {c['super_type']}: packed={c['n_packed_disjoint']} (~{c['raw_nodes_per_instance']} raw nodes/copy) "
                  f"obs={c['observed_mni']} exp={c['expected_mni']} p={c['p']} | {c['motif']}", flush=True)

        if not contractions:
            break
        hierarchy_depth = lv + 1
        G_cur = G_next

    return dict(
        name=name,
        n_nodes_raw=n0,
        n_edges_raw=e0,
        hierarchy_depth=hierarchy_depth,
        final_compression_ratio=round(n0 / max(1, G_cur.number_of_nodes()), 2),
        max_raw_nodes_per_super=max(
            (c["raw_nodes_per_instance"] for lv in levels_log for c in lv["contractions"]),
            default=1,
        ),
        total_sec=round(time.time() - t0, 2),
        levels=levels_log,
    )
