"""Reproducible null-hierarchy stress test (type-pair reciprocal -> +hemisphere ->
+93 Winding et al. level_7_clusters) and exact bilateral homologous neuron-pair
validation for the headline larval Drosophila v0.1.6 independent motifs."""
import json
import os
import sys
import zipfile
import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm

DATA_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/data"
IN_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v016_independent"


def mni_vf2(H, key, label_list):
    lab, flat = key
    k = len(lab)
    _, korb = ag.graph_motifs.canonical_orbits(list(lab), np.array(flat).reshape(k, k))
    M = nx.DiGraph()
    for i, lc in enumerate(lab):
        M.add_node(i, _lab=label_list[lc])
    for i in range(k):
        for j in range(k):
            if flat[i * k + j]:
                M.add_edge(i, j)
    needed = {label_list[lc] for lc in lab}
    sub_nodes = [u for u in H.nodes if H.nodes[u]["label"] in needed]
    sub_set = set(sub_nodes)
    Hs = nx.DiGraph()
    for u in sub_nodes:
        Hs.add_node(u, _lab=H.nodes[u]["label"])
    for u, v in H.edges():
        if u != v and u in sub_set and v in sub_set:
            Hs.add_edge(u, v)
    gm = nx.algorithms.isomorphism.DiGraphMatcher(Hs, M, node_match=lambda a, b: a["_lab"] == b["_lab"])
    images = {o: set() for o in set(korb)}
    for mp in gm.subgraph_isomorphisms_iter():
        for gu, mi in mp.items():
            images[korb[mi]].add(gu)
    return min(len(s) for s in images.values())


def main(n_null=99):
    with zipfile.ZipFile(os.path.join(DATA_DIR, "S1.zip")) as z:
        adj_df = pd.read_csv(z.open("Supplementary-Data-S1/ad_connectivity_matrix.csv"), index_col=0)
        adj_df.columns = adj_df.columns.astype(int)
        adj_df = adj_df.loc[:, adj_df.index]
        ann = pd.read_csv(z.open("Supplementary-Data-S1/annotations.csv"))

    skids = adj_df.index.astype(int).tolist()
    meta = {}
    for row_i, r in ann.iterrows():
        li, ri = str(r["left_id"]), str(r["right_id"])
        l_sk = int(li) if li != "no pair" else None
        r_sk = int(ri) if ri != "no pair" else None
        if l_sk is not None:
            meta[l_sk] = dict(pair=row_i, side="L", ct=str(r["celltype"]), add=str(r["additional_annotations"]), cl=str(r["level_7_cluster"]), mate=r_sk)
        if r_sk is not None:
            meta[r_sk] = dict(pair=row_i, side="R", ct=str(r["celltype"]), add=str(r["additional_annotations"]), cl=str(r["level_7_cluster"]), mate=l_sk)

    fly = np.load(os.path.join(DATA_DIR, "fly.npz"), allow_pickle=True)
    mat, labs, side = fly["mat"], fly["labels"], fly["side"]
    G = nx.DiGraph()
    for i, (lb, sd) in enumerate(zip(labs, side)):
        cl = meta[skids[i]]["cl"] if skids[i] in meta else f"NA_{lb}"
        G.add_node(i, label=str(lb), side=str(sd), cluster=cl, skid=skids[i])
    rs, cs = np.where(mat >= 5)
    for r, c in zip(rs, cs):
        if r != c:
            G.add_edge(int(r), int(c))

    label_list = sorted({str(l) for l in labs}, key=str)
    grp_hs = lambda u, v, d: (G.nodes[u]["label"], G.nodes[u]["side"], G.nodes[v]["label"], G.nodes[v]["side"])
    grp_cl = lambda u, v, d: (G.nodes[u]["cluster"], G.nodes[u]["side"], G.nodes[v]["cluster"], G.nodes[v]["side"])
    nx_hs = [fm.randomized_reciprocal(G, seed=42 + r, group=grp_hs).to_networkx() for r in range(n_null)]
    nx_cl = [fm.randomized_reciprocal(G, seed=42 + r, group=grp_cl).to_networkx() for r in range(n_null)]

    d1 = json.load(open(os.path.join(IN_DIR, "fly_whole_ge5_recip_vshard_step1.json")))
    d2 = json.load(open(os.path.join(IN_DIR, "fly_whole_ge5_recip_vshard_step2.json")))
    targets = [
        ("k=3 PN->(LHN->LHN)", d1["levels"]["3"]["motifs"][0]),
        ("k=4 {2PN}->(LHN->LHN)", d1["levels"]["4"]["motifs"][0]),
        ("k=4 MBON+PN->(LHN->LHN)", d1["levels"]["4"]["motifs"][1]),
        ("k=5 {2PN}->(LHN->LHN)+LN", d1["levels"]["5"]["motifs"][0]),
        ("k=5 PN+MBON->(LHN->preDN->LHN)", d1["levels"]["5"]["motifs"][1]),
        ("k=6 {2sens}->{2PN}->{2LHN}+FFL", d2["levels"]["6"]["motifs"][1]),
        ("k=6 4LHN+PN->preDN bi-fan", d2["levels"]["6"]["motifs"][0]),
    ]

    rows = []
    for title, m in targets:
        key = (tuple(label_list.index(x) for x in m["key_lab_names"]), tuple(m["key_adj"]))
        obs = mni_vf2(G, key, label_list)
        c_hs = [mni_vf2(H, key, label_list) for H in nx_hs]
        c_cl = [mni_vf2(H, key, label_list) for H in nx_cl]
        occs = ag.shoulders._induced_occurrences_vf2(G, key, "label", None, label_list, max_sets=5000)
        L_sets = [t for t in occs if {G.nodes[u]["side"] for u in t} == {"left_id"}]
        R_sets = [t for t in occs if {G.nodes[u]["side"] for u in t} == {"right_id"}]
        L_pairs = {frozenset(meta[skids[u]]["pair"] for u in t if skids[u] in meta) for t in L_sets}
        R_pairs = {frozenset(meta[skids[u]]["pair"] for u in t if skids[u] in meta) for t in R_sets}
        rows.append(dict(
            title=title,
            motif=m["motif"],
            observed_mni=obs,
            exp_type_recip=m["expected"],
            exp_hemisphere_recip=round(float(np.mean(c_hs)), 3),
            p_hemisphere_recip=round((1 + sum(x >= obs for x in c_hs)) / (n_null + 1), 4),
            exp_l7_cluster_recip=round(float(np.mean(c_cl)), 3),
            p_l7_cluster_recip=round((1 + sum(x >= obs for x in c_cl)) / (n_null + 1), 4),
            sets_left=len(L_sets),
            sets_right=len(R_sets),
            exact_homologous_lr_circuits=len(L_pairs & R_pairs),
        ))
    out_path = os.path.join(IN_DIR, "fly_null_hierarchy.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
