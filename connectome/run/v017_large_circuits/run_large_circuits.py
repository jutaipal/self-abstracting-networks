"""Discover large (k = 7..20+) asymmetric biological circuits via fuzzy Graph-PWM seed extension
(autoseed_graph v0.1.7 `grow_pwm`) across:
  1. Larval Drosophila whole brain (>=5 syn): hemisphere+type-pair AND 93 level_7_cluster nulls
  2. Adult Drosophila FlyWire v783 Olf+LH+MB+DN (>=15 syn): hemisphere+Dale AND 68 hemilineage nulls
  3. Adult Drosophila FlyWire v783 Central Complex (>=20 syn): hemisphere+Dale AND 31 hemilineage nulls
  4. Adult Drosophila FlyWire v783 12.5k Whole Central Brain (>=50 syn): hemisphere+Dale AND 196 hemilineage nulls
  5. C. elegans (>=1 syn) + matched trained RNN negative controls

Includes apples-to-apples ablation comparing exact (fuzzy_mismatches=0) vs fuzzy (fuzzy_mismatches=1
and fractional 0.25) growth under the exact same frozen-core reciprocal-dyad null.
"""
import json
import os
import sys
import time
import zipfile
from collections import Counter
import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v016_flywire")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm
from run_flywire_signed import load_flywire_tables, build_signed_graph

REPO_DATA = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/data"
V16_IND = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v016_independent"
V16_FW = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v016_flywire"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v017_large_circuits"
os.makedirs(OUT_DIR, exist_ok=True)


def key_from_motif_json(m, label_list):
    return (tuple(label_list.index(x) for x in m["key_lab_names"]), tuple(m["key_adj"]))


def annotate_pwm_circuit(G, res, mode="flywire", larva_meta=None, larva_skids=None):
    """Extract per-role biological identities and exact L==R bilateral homology of a grown PWM circuit."""
    instances = res["instances"]
    k = res["k_final"]
    if not instances or k == 0:
        return dict(role_identities=[], left=0, right=0, cross=0, exact_lr_homologs=0)

    role_identities = []
    for j in range(k):
        nodes_j = {tup[j] for tup in instances}
        if mode == "larva":
            cts = Counter(larva_meta[larva_skids[u]]["ct"] if larva_skids[u] in larva_meta else G.nodes[u]["label"] for u in nodes_j)
            cls = Counter(G.nodes[u]["cluster"] for u in nodes_j)
            role_identities.append(dict(
                role=j,
                label=res["role_label_names"][j],
                n_unique_neurons=len(nodes_j),
                top_celltypes=[{"name": a, "n": b} for a, b in cts.most_common(4)],
                top_clusters=[{"name": a, "n": b} for a, b in cls.most_common(3)],
            ))
        elif mode == "flywire":
            cts = Counter(G.nodes[u]["cell_type"] for u in nodes_j)
            hls = Counter(G.nodes[u]["hemilineage"] for u in nodes_j)
            role_identities.append(dict(
                role=j,
                label=res["role_label_names"][j],
                n_unique_neurons=len(nodes_j),
                top_celltypes=[{"name": a, "n": b} for a, b in cts.most_common(4)],
                top_hemilineages=[{"name": a, "n": b} for a, b in hls.most_common(3)],
            ))
        else:
            role_identities.append(dict(
                role=j,
                label=res["role_label_names"][j],
                n_unique_neurons=len(nodes_j),
            ))

    # Deduplicate by physical vertex set for bilateral accounting
    uniq_sets = {}
    for tup in instances:
        fs = frozenset(tup)
        if fs not in uniq_sets:
            uniq_sets[fs] = tup

    n_L = n_R = n_X = 0
    exact_lr = 0
    if mode == "larva":
        L_pairs, R_pairs = set(), set()
        for tup in uniq_sets.values():
            ss = {G.nodes[u]["side"] for u in tup}
            ps = frozenset(larva_meta[larva_skids[u]]["pair"] for u in tup if larva_skids[u] in larva_meta)
            if ss == {"left_id"}:
                n_L += 1
                if len(ps) == len(tup):
                    L_pairs.add(ps)
            elif ss == {"right_id"}:
                n_R += 1
                if len(ps) == len(tup):
                    R_pairs.add(ps)
            else:
                n_X += 1
        exact_lr = len(L_pairs & R_pairs)
    elif mode == "flywire":
        L_cts, R_cts = set(), set()
        for tup in uniq_sets.values():
            ss = {G.nodes[u]["side"] for u in tup}
            sig = tuple(sorted(G.nodes[u]["cell_type"] for u in tup))
            if ss == {"left"}:
                n_L += 1
                L_cts.add(sig)
            elif ss == {"right"}:
                n_R += 1
                R_cts.add(sig)
            else:
                n_X += 1
        exact_lr = len(L_cts & R_cts)

    return dict(
        n_unique_vertex_sets=len(uniq_sets),
        role_identities=role_identities,
        left=n_L,
        right=n_R,
        cross=n_X,
        exact_lr_homologs=exact_lr,
    )


def summarize_run(tag, G, seed_key, seed_desc, grp, null_tier, fuzzy_mismatches=1,
                  k_max=18, n_null=99, min_count=4, alpha=0.05, collapse_twins=True,
                  mode="flywire", larva_meta=None, larva_skids=None, seed=42):
    t0 = time.time()
    res = ag.grow_pwm(
        G, seed_key, k_max=k_max, group=grp, n_null=n_null, min_count=min_count,
        alpha=alpha, min_att_deg=2, fuzzy_mismatches=fuzzy_mismatches, fuzzy_min_deg=3,
        collapse_twins=collapse_twins, max_branch=3, max_vertex_sets=600, max_aut=16,
        seed=seed,
    )
    dt = time.time() - t0
    bio = annotate_pwm_circuit(G, res, mode=mode, larva_meta=larva_meta, larva_skids=larva_skids)
    n_cons_edges = int(np.sum(res["consensus_adj"])) if res["consensus_adj"] else 0
    mean_p = res["steps"][-1]["mean_consensus_edge_prob"] if res["steps"] else 1.0
    min_p = res["steps"][-1]["min_consensus_edge_prob"] if res["steps"] else 1.0
    n_twins = sum(len(v) for v in res["twin_roles"].values())
    print(
        f"  [{tag} | {null_tier} | mm={fuzzy_mismatches}] k={res['k0']}->{res['k_final']} "
        f"(edges={n_cons_edges}, MNI={res['mni_final']}, neurons={res['n_neurons_final']}, "
        f"meanP={mean_p:.3f}, L/R/X={bio['left']}/{bio['right']}/{bio['cross']}, "
        f"homologLR={bio['exact_lr_homologs']}, twins={n_twins}) [{dt:.1f}s]",
        flush=True,
    )
    # Strip huge raw instance list from saved JSON (keep sample 5 instances for reproducibility)
    out = dict(
        tag=tag,
        seed_desc=seed_desc,
        null_tier=null_tier,
        fuzzy_mismatches=fuzzy_mismatches,
        collapse_twins=collapse_twins,
        elapsed_sec=round(dt, 2),
        k0=res["k0"],
        k_final=res["k_final"],
        n_consensus_edges=n_cons_edges,
        mni_final=res["mni_final"],
        n_neurons_final=res["n_neurons_final"],
        mean_consensus_edge_prob=mean_p,
        min_consensus_edge_prob=min_p,
        role_label_names=res["role_label_names"],
        consensus_adj=res["consensus_adj"],
        pwm_edge_prob=res["pwm_edge_prob"],
        twin_roles=res["twin_roles"],
        steps=res["steps"],
        biology=bio,
        sample_instances=[list(t) for t in res["instances"][:5]],
    )
    return out


def run_larva():
    print("\n=== 1. LARVAL DROSOPHILA WHOLE BRAIN (>=5 syn) ===", flush=True)
    with zipfile.ZipFile(os.path.join(REPO_DATA, "S1.zip")) as z:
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
            meta[l_sk] = dict(pair=row_i, side="L", ct=str(r["celltype"]), cl=str(r["level_7_cluster"]), mate=r_sk)
        if r_sk is not None:
            meta[r_sk] = dict(pair=row_i, side="R", ct=str(r["celltype"]), cl=str(r["level_7_cluster"]), mate=l_sk)

    fly = np.load(os.path.join(REPO_DATA, "fly.npz"), allow_pickle=True)
    mat, labs, side = fly["mat"], fly["labels"], fly["side"]
    G = nx.DiGraph()
    for i, (lb, sd) in enumerate(zip(labs, side)):
        cl = meta[skids[i]]["cl"] if skids[i] in meta else f"NA_{lb}"
        G.add_node(i, label=str(lb), side=str(sd), cluster=cl, skid=skids[i])
    rs, cs = np.where(mat >= 5)
    for r, c in zip(rs, cs):
        if r != c:
            G.add_edge(int(r), int(c))
    label_list = sorted({G.nodes[u]["label"] for u in G.nodes}, key=str)

    d1 = json.load(open(os.path.join(V16_IND, "fly_whole_ge5_recip_vshard_step1.json")))
    dh = json.load(open(os.path.join(V16_IND, "fly_whole_ge5_hemi_recip_vshard_k04_step2.json")))
    seeds = [
        ("larva_2pn_2lhn", d1["levels"]["4"]["motifs"][0]),
        ("larva_mbon_pn_2lhn", d1["levels"]["4"]["motifs"][1]),
        ("larva_mbon_pn_lhn_predn", d1["levels"]["5"]["motifs"][1]),
        ("larva_2mbin_2mbon", dh["levels"]["4"]["motifs"][3]),
        ("larva_2pnsom_2predn", dh["levels"]["4"]["motifs"][2]),
        ("larva_2sens_2pn", dh["levels"]["4"]["motifs"][1]),
        ("larva_4predn", dh["levels"]["4"]["motifs"][0]),
    ]
    grp_hs = lambda u, v, d: (G.nodes[u]["label"], G.nodes[u]["side"], G.nodes[v]["label"], G.nodes[v]["side"])
    grp_cl = lambda u, v, d: (G.nodes[u]["cluster"], G.nodes[u]["side"], G.nodes[v]["cluster"], G.nodes[v]["side"])

    results = []
    for tag, m in seeds:
        sk = key_from_motif_json(m, label_list)
        # Main fuzzy (m=1) under hemisphere null
        r_f1 = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_recip", fuzzy_mismatches=1,
                             k_max=18, n_null=99, min_count=4, mode="larva", larva_meta=meta, larva_skids=skids)
        results.append(r_f1)
        # Exact ablation (m=0) under hemisphere null
        r_f0 = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_recip", fuzzy_mismatches=0,
                             k_max=18, n_null=99, min_count=4, mode="larva", larva_meta=meta, larva_skids=skids)
        results.append(r_f0)
        # Strict 93 level_7_cluster null (fuzzy m=1)
        r_cl = summarize_run(tag, G, sk, m["motif"], grp_cl, "l7_cluster_recip", fuzzy_mismatches=1,
                             k_max=18, n_null=99, min_count=4, mode="larva", larva_meta=meta, larva_skids=skids)
        results.append(r_cl)
        # Fractional 0.25 fuzzy if it grew >= 8
        if r_f1["k_final"] >= 8:
            r_fp = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_recip", fuzzy_mismatches=0.25,
                                 k_max=22, n_null=99, min_count=4, mode="larva", larva_meta=meta, larva_skids=skids)
            results.append(r_fp)
    with open(os.path.join(OUT_DIR, "larva_pwm_large.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_flywire_olf(ann, edges):
    print("\n=== 2. ADULT FLYWIRE v783 OLF+LH+MB+DN (>=15 syn) ===", flush=True)
    olf_classes = {"ALPN", "ALLN", "ALIN", "ALON", "LHLN", "LHCENT", "MBON", "DAN", "MBIN", "olfactory"}
    olf_ids = set(ann.index[ann["cell_class"].isin(olf_classes) | (ann["super_class"] == "descending")])
    def olf_lab(row):
        if row["super_class"] == "descending":
            return "DN"
        cc = str(row["cell_class"])
        if cc in ("ALIN", "ALON"):
            return "ALLN"
        if cc == "LHCENT":
            return "LHLN"
        if cc == "MBIN":
            return "DAN"
        return cc
    G = build_signed_graph(ann, edges, olf_ids, olf_lab, min_syn=15)
    label_list = sorted({G.nodes[u]["label"] for u in G.nodes}, key=str)
    d = json.load(open(os.path.join(V16_FW, "flywire_olf_lh_mb_dn_ge15_signed_hemi_step1.json")))
    seeds = [
        ("fw_olf_alpn_lhln_dual", d["levels"]["5"]["motifs"][4]),
        ("fw_olf_dn_ach_cascade", d["levels"]["4"]["motifs"][0]),
        ("fw_olf_dn_ach_glu", d["levels"]["4"]["motifs"][1]),
        ("fw_olf_alln_gaba_mod", d["levels"]["4"]["motifs"][2]),
        ("fw_olf_alln_gaba_alpn", d["levels"]["3"]["motifs"][1]),
    ]
    grp_hs = lambda u, v, d: (G.nodes[u]["label"], G.nodes[u]["side"], G.nodes[v]["label"], G.nodes[v]["side"])
    grp_hl = lambda u, v, d: (G.nodes[u]["hemilineage"], G.nodes[u]["label"], G.nodes[u]["side"],
                              G.nodes[v]["hemilineage"], G.nodes[v]["label"], G.nodes[v]["side"])
    results = []
    for tag, m in seeds:
        sk = key_from_motif_json(m, label_list)
        r_f1 = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_dale", fuzzy_mismatches=1, k_max=18, n_null=99, min_count=5)
        results.append(r_f1)
        r_f0 = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_dale", fuzzy_mismatches=0, k_max=18, n_null=99, min_count=5)
        results.append(r_f0)
        r_hl = summarize_run(tag, G, sk, m["motif"], grp_hl, "hemilineage_dale", fuzzy_mismatches=1, k_max=18, n_null=99, min_count=5)
        results.append(r_hl)
        if r_f1["k_final"] >= 8:
            r_fp = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_dale", fuzzy_mismatches=0.25, k_max=22, n_null=99, min_count=5)
            results.append(r_fp)
    with open(os.path.join(OUT_DIR, "flywire_olf_pwm_large.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_flywire_cx(ann, edges):
    print("\n=== 3. ADULT FLYWIRE v783 CENTRAL COMPLEX (>=20 syn) ===", flush=True)
    cx_ids = set(ann.index[ann["cell_class"] == "CX"])
    def cx_lab(row):
        sc = str(row["cell_sub_class"]) if pd.notna(row["cell_sub_class"]) else "other"
        if sc == "ring neuron":
            return "Ring"
        if sc == "columnar":
            return "Col"
        if sc == "tangential":
            return "Tang"
        return "CX_other"
    G = build_signed_graph(ann, edges, cx_ids, cx_lab, min_syn=20)
    label_list = sorted({G.nodes[u]["label"] for u in G.nodes}, key=str)
    d = json.load(open(os.path.join(V16_FW, "flywire_cx_ge20_signed_hemi_step1.json")))
    seeds = [
        ("fw_cx_ring_cxother", d["levels"]["3"]["motifs"][4]),
        ("fw_cx_ach_colgaba", d["levels"]["4"]["motifs"][3]),
        ("fw_cx_ach_clique", d["levels"]["3"]["motifs"][2]),
        ("fw_cx_tang_glu", d["levels"]["4"]["motifs"][2]),
    ]
    grp_hs = lambda u, v, d: (G.nodes[u]["label"], G.nodes[u]["side"], G.nodes[v]["label"], G.nodes[v]["side"])
    grp_hl = lambda u, v, d: (G.nodes[u]["hemilineage"], G.nodes[u]["label"], G.nodes[u]["side"],
                              G.nodes[v]["hemilineage"], G.nodes[v]["label"], G.nodes[v]["side"])
    results = []
    for tag, m in seeds:
        sk = key_from_motif_json(m, label_list)
        r_f1 = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_dale", fuzzy_mismatches=1, k_max=18, n_null=99, min_count=5)
        results.append(r_f1)
        r_f0 = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_dale", fuzzy_mismatches=0, k_max=18, n_null=99, min_count=5)
        results.append(r_f0)
        r_hl = summarize_run(tag, G, sk, m["motif"], grp_hl, "hemilineage_dale", fuzzy_mismatches=1, k_max=18, n_null=99, min_count=5)
        results.append(r_hl)
        if r_f1["k_final"] >= 8:
            r_fp = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_dale", fuzzy_mismatches=0.25, k_max=22, n_null=99, min_count=5)
            results.append(r_fp)
    with open(os.path.join(OUT_DIR, "flywire_cx_pwm_large.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_flywire_cb(ann, edges):
    print("\n=== 4. ADULT FLYWIRE v783 12.5K WHOLE CENTRAL BRAIN (>=50 syn) ===", flush=True)
    cb_ids = set(ann.index[ann["super_class"].isin(["central", "descending", "ascending"])])
    def cb_lab(row):
        cc = str(row["cell_class"]) if pd.notna(row["cell_class"]) else ""
        if cc in ("Kenyon_Cell", "CX", "ALPN", "LHLN", "ALLN", "DAN", "MBON", "TuBu", "LHCENT"):
            return cc if cc != "Kenyon_Cell" else "KC"
        sc = str(row["super_class"])
        return {"central": "Cent", "descending": "DN", "ascending": "AN"}.get(sc, sc)
    G = build_signed_graph(ann, edges, cb_ids, cb_lab, min_syn=50)
    label_list = sorted({G.nodes[u]["label"] for u in G.nodes}, key=str)
    d = json.load(open(os.path.join(V16_FW, "flywire_central_brain_ge50_signed_hemi_step1.json")))
    seeds = [
        ("fw_cb_gaba_ffl", d["levels"]["3"]["motifs"][0]),
        ("fw_cb_an_negfb", d["levels"]["3"]["motifs"][2]),
        ("fw_cb_ach_gaba_glu", d["levels"]["4"]["motifs"][3]),
    ]
    grp_hs = lambda u, v, d: (G.nodes[u]["label"], G.nodes[u]["side"], G.nodes[v]["label"], G.nodes[v]["side"])
    grp_hl = lambda u, v, d: (G.nodes[u]["hemilineage"], G.nodes[u]["label"], G.nodes[u]["side"],
                              G.nodes[v]["hemilineage"], G.nodes[v]["label"], G.nodes[v]["side"])
    results = []
    for tag, m in seeds:
        sk = key_from_motif_json(m, label_list)
        r_f1 = summarize_run(tag, G, sk, m["motif"], grp_hs, "hemi_dale", fuzzy_mismatches=1, k_max=16, n_null=99, min_count=5)
        results.append(r_f1)
        r_hl = summarize_run(tag, G, sk, m["motif"], grp_hl, "hemilineage_dale", fuzzy_mismatches=1, k_max=16, n_null=99, min_count=5)
        results.append(r_hl)
    with open(os.path.join(OUT_DIR, "flywire_cb_pwm_large.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_worm_and_rnns():
    print("\n=== 5. C. ELEGANS & MATCHED TRAINED RNN CONTROLS ===", flush=True)
    worm = np.load(os.path.join(REPO_DATA, "worm.npz"), allow_pickle=True)
    mat, labs = worm["mat"], worm["labels"]
    G = nx.DiGraph()
    for i, lb in enumerate(labs):
        G.add_node(i, label=str(lb))
    rs, cs = np.where(mat >= 1)
    for r, c in zip(rs, cs):
        if r != c:
            G.add_edge(int(r), int(c))
    label_list = sorted({G.nodes[u]["label"] for u in G.nodes}, key=str)
    dw = json.load(open(os.path.join(V16_IND, "worm_bio_ge1_recip_vshard_step1.json")))
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    results = []
    for idx, tag in [(0, "worm_ss_i"), (1, "worm_ii_i"), (2, "worm_mm_m")]:
        m = dw["levels"]["3"]["motifs"][idx]
        sk = key_from_motif_json(m, label_list)
        results.append(summarize_run(tag, G, sk, m["motif"], grp, "type_recip", fuzzy_mismatches=1, k_max=14, n_null=99, min_count=4, mode="worm"))
        results.append(summarize_run(tag, G, sk, m["motif"], grp, "type_recip", fuzzy_mismatches=0, k_max=14, n_null=99, min_count=4, mode="worm"))

    # Matched trained RNN negative controls: seed directly on each RNN's most abundant k=3 connected triad!
    model_dir = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/models"
    for mfile in [f"wormwhole810{i}.npz" for i in range(1, 7)]:
        p = os.path.join(model_dir, mfile)
        if not os.path.exists(p):
            continue
        arr = np.load(p, allow_pickle=True)
        W = np.abs(arr["whole"])
        # Match C. elegans >=1 edge count (2194)
        np.fill_diagonal(W, 0)
        flat = W.ravel()
        thr = np.partition(flat, -2194)[-2194]
        Gr = nx.DiGraph()
        for i, lb in enumerate(labs):
            Gr.add_node(i, label=str(lb))
        rr, cc = np.where(W >= thr)
        for r, c in zip(rr, cc):
            if r != c:
                Gr.add_edge(int(r), int(c))
        cnts, rlabs = fm.count_fragments(Gr, 3, support="mni")
        # Pick top k=3 triangle (n_edges >= 3) by MNI support
        triads = [(v, k) for k, v in cnts.items() if sum(k[1]) >= 3]
        triads.sort(reverse=True)
        top_v, top_k = triads[0]
        grp_r = lambda u, v, d: (Gr.nodes[u]["label"], Gr.nodes[v]["label"])
        results.append(summarize_run(
            f"rnn_{mfile[:-4]}_top3", Gr, top_k, f"top_k3_mni={top_v}", grp_r, "type_recip",
            fuzzy_mismatches=1, k_max=12, n_null=99, min_count=4, mode="worm",
        ))
    with open(os.path.join(OUT_DIR, "worm_rnn_pwm_large.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "worm"):
        run_worm_and_rnns()
    if which in ("all", "larva"):
        run_larva()
    if which in ("all", "olf", "cx", "cb"):
        ann, edges = load_flywire_tables()
        if which in ("all", "olf"):
            run_flywire_olf(ann, edges)
        if which in ("all", "cx"):
            run_flywire_cx(ann, edges)
        if which in ("all", "cb"):
            run_flywire_cb(ann, edges)
    print("\nALL LARGE-CIRCUIT PWM RUNS COMPLETE!", flush=True)
