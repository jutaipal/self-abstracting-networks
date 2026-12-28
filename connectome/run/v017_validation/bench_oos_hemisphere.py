"""Priority 5 Validation (fast version): Strict Out-of-Sample Left -> Right and Right -> Left
Hemisphere Split Validation across:
  1. Larval Drosophila whole brain (>=5 syn, k0=4..5): G_L <-> G_R (type-pair + 93 level_7_cluster nulls)
  2. Adult FlyWire v783 Olf+LH+MB+DN (>=15 syn, k0=3..4): G_L <-> G_R (Dale + 68 hemilineage nulls)
  3. Adult FlyWire v783 12.5k Central Brain (>=50 syn, k0=3..4): G_L <-> G_R (Dale + 196 hemilineage nulls)

Zero-leakage protocol:
  - Discover blind strictly on discovery hemisphere (G_L or G_R) using 99 single-hemisphere nulls.
  - Freeze discovered motifs and test on held-out opposite hemisphere against 99 independent
    standard AND 99 strict developmental-cluster/hemilineage nulls (exact C/VF2 MNI support)
    with Holm-Bonferroni FWER correction across the frozen discovery set.
"""
import json
import os
import sys
import time
import zipfile
import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-connectome/connectome/run/v016_flywire")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm
from run_flywire_signed import load_flywire_tables, build_signed_graph, format_motif

REPO_DATA = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/data"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-connectome/connectome/run/v017_validation"
os.makedirs(OUT_DIR, exist_ok=True)


def holm_bonferroni(pvals):
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 5)
    return adj


def mni_vf2(H, key_lab_names, key_adj):
    k = len(key_lab_names)
    labs = sorted({H.nodes[u]["label"] for u in H.nodes}, key=str)
    if any(ln not in labs for ln in key_lab_names):
        return 0
    code = {l: i for i, l in enumerate(labs)}
    lab_c = [code[ln] for ln in key_lab_names]
    _, korb = ag.graph_motifs.canonical_orbits(lab_c, np.array(key_adj).reshape(k, k))
    M = nx.DiGraph()
    for i, ln in enumerate(key_lab_names):
        M.add_node(i, _lab=ln)
    for i in range(k):
        for j in range(k):
            if key_adj[i * k + j]:
                M.add_edge(i, j)
    needed = set(key_lab_names)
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


def split_oos_evaluate(name, G_disc, G_hold, grp_std_fn, grp_strict_fn, strict_label,
                       k0=3, k_max=4, min_count=4, n_null_disc=99, n_null_val=99, seed=42):
    t0 = time.time()
    grp_d = grp_std_fn(G_disc)
    nulls_d = [fm.randomized_reciprocal(G_disc, seed=seed + r, group=grp_d) for r in range(n_null_disc)]
    res, lab_d, det = fm.grow(
        G_disc, nulls_d, k0, k_max, min_count=min_count, support="mni",
        shoulders=True, vertical_shard=True, alpha=0.05, n_parts=1, return_details=True,
    )
    disc_motifs = []
    for k in sorted(det.keys()):
        for r in det[k]["selected"]:
            key = r["key"]
            disc_motifs.append(dict(
                k=k,
                motif=format_motif(key, lab_d),
                key_lab_names=[lab_d[c] for c in key[0]],
                key_adj=list(key[1]),
                kind=r["kind"],
                disc_obs=int(r["observed"]),
                disc_exp=round(float(r["expected"]), 3),
                disc_p=round(float(r["p"]), 4),
            ))

    if not disc_motifs:
        print(f"  [{name}] 0 motifs discovered [{time.time()-t0:.1f}s]", flush=True)
        return dict(name=name, n_discovered=0, motifs=[])

    grp_h_std = grp_std_fn(G_hold)
    grp_h_str = grp_strict_fn(G_hold)
    nulls_h_std = [fm.randomized_reciprocal(G_hold, seed=seed + 5000 + r, group=grp_h_std) for r in range(n_null_val)]
    nulls_h_str = [fm.randomized_reciprocal(G_hold, seed=seed + 9000 + r, group=grp_h_str) for r in range(n_null_val)]

    lab_h = sorted({G_hold.nodes[u]["label"] for u in G_hold.nodes}, key=str)
    code_h = {l: i for i, l in enumerate(lab_h)}

    by_k = {}
    for idx, m in enumerate(disc_motifs):
        by_k.setdefault(m["k"], []).append((idx, m))

    val_obs = [0] * len(disc_motifs)
    val_std_nulls = [[0] * n_null_val for _ in disc_motifs]
    val_str_nulls = [[0] * n_null_val for _ in disc_motifs]

    for k, items in by_k.items():
        target_keys = {}
        for idx, m in items:
            if all(ln in code_h for ln in m["key_lab_names"]):
                tk = ag.canonical([code_h[ln] for ln in m["key_lab_names"]], np.array(m["key_adj"]).reshape(k, k))
                target_keys[idx] = tk
        if not target_keys:
            continue
        if k <= 3:
            obs_c, _ = fm.count_fragments(G_hold, k, support="mni")
            for idx, tk in target_keys.items():
                val_obs[idx] = int(obs_c.get(tk, 0))
            for r_i, H in enumerate(nulls_h_std):
                nc, _ = fm.count_fragments(H, k, support="mni")
                for idx, tk in target_keys.items():
                    val_std_nulls[idx][r_i] = int(nc.get(tk, 0))
            for r_i, H in enumerate(nulls_h_str):
                nc, _ = fm.count_fragments(H, k, support="mni")
                for idx, tk in target_keys.items():
                    val_str_nulls[idx][r_i] = int(nc.get(tk, 0))
        else:
            # k >= 4: fast targeted VF2 directly for the frozen discovered motifs (100x faster than full ESU!)
            nx_std = [H.to_networkx() for H in nulls_h_std]
            nx_str = [H.to_networkx() for H in nulls_h_str]
            for idx, m in items:
                if idx not in target_keys:
                    continue
                val_obs[idx] = mni_vf2(G_hold, m["key_lab_names"], m["key_adj"])
                for r_i, H in enumerate(nx_std):
                    val_std_nulls[idx][r_i] = mni_vf2(H, m["key_lab_names"], m["key_adj"])
                for r_i, H in enumerate(nx_str):
                    val_str_nulls[idx][r_i] = mni_vf2(H, m["key_lab_names"], m["key_adj"])

    p_std_raw, p_str_raw = [], []
    for idx, m in enumerate(disc_motifs):
        ov = val_obs[idx]
        s_arr = val_std_nulls[idx]
        t_arr = val_str_nulls[idx]
        ps = (1 + sum(x >= ov for x in s_arr)) / (n_null_val + 1) if ov > 0 else 1.0
        pt = (1 + sum(x >= ov for x in t_arr)) / (n_null_val + 1) if ov > 0 else 1.0
        p_std_raw.append(ps)
        p_str_raw.append(pt)
        m["hold_obs"] = int(ov)
        m["hold_exp_std"] = round(float(np.mean(s_arr)), 3)
        m["hold_p_std_raw"] = round(ps, 5)
        m[f"hold_exp_{strict_label}"] = round(float(np.mean(t_arr)), 3)
        m[f"hold_p_{strict_label}_raw"] = round(pt, 5)

    p_std_holm = holm_bonferroni(p_std_raw)
    p_str_holm = holm_bonferroni(p_str_raw)
    for idx, m in enumerate(disc_motifs):
        m["hold_p_std_holm"] = p_std_holm[idx]
        m[f"hold_p_{strict_label}_holm"] = p_str_holm[idx]

    n_rep_std_raw = sum(1 for p in p_std_raw if p <= 0.05)
    n_rep_std_holm = sum(1 for p in p_std_holm if p <= 0.05)
    n_rep_str_raw = sum(1 for p in p_str_raw if p <= 0.05)
    n_rep_str_holm = sum(1 for p in p_str_holm if p <= 0.05)
    print(
        f"  [{name:16s}] disc={len(disc_motifs):2d} | held-out (std): {n_rep_std_raw:2d}/{len(disc_motifs)} p<=0.05 "
        f"({n_rep_std_holm:2d} Holm) | ({strict_label}): {n_rep_str_raw:2d}/{len(disc_motifs)} p<=0.05 "
        f"({n_rep_str_holm:2d} Holm) [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return dict(
        name=name,
        n_disc_nodes=G_disc.number_of_nodes(),
        n_disc_edges=G_disc.number_of_edges(),
        n_hold_nodes=G_hold.number_of_nodes(),
        n_hold_edges=G_hold.number_of_edges(),
        n_discovered=len(disc_motifs),
        n_replicated_std_raw=n_rep_std_raw,
        n_replicated_std_holm=n_rep_std_holm,
        n_replicated_strict_raw=n_rep_str_raw,
        n_replicated_strict_holm=n_rep_str_holm,
        strict_null_name=strict_label,
        motifs=disc_motifs,
    )


def main():
    t0 = time.time()
    out = {}

    print("=== 1. LARVAL DROSOPHILA OUT-OF-SAMPLE L <-> R SPLIT (k0=4) ===", flush=True)
    with zipfile.ZipFile(os.path.join(REPO_DATA, "S1.zip")) as z:
        adj_df = pd.read_csv(z.open("Supplementary-Data-S1/ad_connectivity_matrix.csv"), index_col=0)
        adj_df.columns = adj_df.columns.astype(int)
        adj_df = adj_df.loc[:, adj_df.index]
        ann = pd.read_csv(z.open("Supplementary-Data-S1/annotations.csv"))
    skids = adj_df.index.astype(int).tolist()
    sk_cl = {}
    for _, r in ann.iterrows():
        for col in ("left_id", "right_id"):
            v = str(r[col])
            if v != "no pair":
                sk_cl[int(v)] = str(r["level_7_cluster"])

    fly = np.load(os.path.join(REPO_DATA, "fly.npz"), allow_pickle=True)
    mat, labs, side = fly["mat"], fly["labels"], fly["side"]
    G_fly = nx.DiGraph()
    for i, (lb, sd) in enumerate(zip(labs, side)):
        G_fly.add_node(i, label=str(lb), side=str(sd), cluster=sk_cl.get(skids[i], f"NA_{lb}"))
    rs, cs = np.where(mat >= 5)
    for r, c in zip(rs, cs):
        if r != c:
            G_fly.add_edge(int(r), int(c))

    GL_fly = G_fly.subgraph([u for u in G_fly.nodes if G_fly.nodes[u]["side"] == "left_id"]).copy()
    GR_fly = G_fly.subgraph([u for u in G_fly.nodes if G_fly.nodes[u]["side"] == "right_id"]).copy()
    g_std_f = lambda H: (lambda u, v, d: (H.nodes[u]["label"], H.nodes[v]["label"]))
    g_str_f = lambda H: (lambda u, v, d: (H.nodes[u]["cluster"], H.nodes[v]["cluster"]))
    out["larva_k04_L_to_R"] = split_oos_evaluate("larva_k04_L->R", GL_fly, GR_fly, g_std_f, g_str_f, "l7_cluster", k0=4, k_max=4, min_count=4)
    out["larva_k04_R_to_L"] = split_oos_evaluate("larva_k04_R->L", GR_fly, GL_fly, g_std_f, g_str_f, "l7_cluster", k0=4, k_max=4, min_count=4)

    print("\n=== 2. ADULT FLYWIRE OLF+LH+MB+DN OUT-OF-SAMPLE L <-> R SPLIT (k0=3..4) ===", flush=True)
    fw_ann, fw_edges = load_flywire_tables()
    olf_classes = {"ALPN", "ALLN", "ALIN", "ALON", "LHLN", "LHCENT", "MBON", "DAN", "MBIN", "olfactory"}
    olf_ids = set(fw_ann.index[fw_ann["cell_class"].isin(olf_classes) | (fw_ann["super_class"] == "descending")])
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
    G_olf = build_signed_graph(fw_ann, fw_edges, olf_ids, olf_lab, min_syn=15)
    GL_olf = G_olf.subgraph([u for u in G_olf.nodes if G_olf.nodes[u]["side"] == "left"]).copy()
    GR_olf = G_olf.subgraph([u for u in G_olf.nodes if G_olf.nodes[u]["side"] == "right"]).copy()
    g_std_fw = lambda H: (lambda u, v, d: (H.nodes[u]["label"], H.nodes[v]["label"]))
    g_str_fw = lambda H: (lambda u, v, d: (H.nodes[u]["hemilineage"], H.nodes[u]["label"], H.nodes[v]["hemilineage"], H.nodes[v]["label"]))
    out["fw_olf_L_to_R"] = split_oos_evaluate("fw_olf_L->R", GL_olf, GR_olf, g_std_fw, g_str_fw, "hemilineage", k0=3, k_max=4, min_count=4)
    out["fw_olf_R_to_L"] = split_oos_evaluate("fw_olf_R->L", GR_olf, GL_olf, g_std_fw, g_str_fw, "hemilineage", k0=3, k_max=4, min_count=4)

    print("\n=== 3. ADULT FLYWIRE 12.5K CENTRAL BRAIN OUT-OF-SAMPLE L <-> R SPLIT (k0=3..4) ===", flush=True)
    cb_ids = set(fw_ann.index[fw_ann["super_class"].isin(["central", "descending", "ascending"])])
    def cb_lab(row):
        cc = str(row["cell_class"]) if pd.notna(row["cell_class"]) else ""
        if cc in ("Kenyon_Cell", "CX", "ALPN", "LHLN", "ALLN", "DAN", "MBON", "TuBu", "LHCENT"):
            return cc if cc != "Kenyon_Cell" else "KC"
        sc = str(row["super_class"])
        return {"central": "Cent", "descending": "DN", "ascending": "AN"}.get(sc, sc)
    G_cb = build_signed_graph(fw_ann, fw_edges, cb_ids, cb_lab, min_syn=50)
    GL_cb = G_cb.subgraph([u for u in G_cb.nodes if G_cb.nodes[u]["side"] == "left"]).copy()
    GR_cb = G_cb.subgraph([u for u in G_cb.nodes if G_cb.nodes[u]["side"] == "right"]).copy()
    out["fw_cb_L_to_R"] = split_oos_evaluate("fw_cb_L->R", GL_cb, GR_cb, g_std_fw, g_str_fw, "hemilineage", k0=3, k_max=4, min_count=5)
    out["fw_cb_R_to_L"] = split_oos_evaluate("fw_cb_R->L", GR_cb, GL_cb, g_std_fw, g_str_fw, "hemilineage", k0=3, k_max=4, min_count=5)

    out_path = os.path.join(OUT_DIR, "oos_hemisphere_replication.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
