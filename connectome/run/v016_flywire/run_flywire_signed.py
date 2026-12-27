"""Adult Drosophila FlyWire v783 signed-neurotransmitter motif discovery using
autoseed_graph v0.1.6 (grouped reciprocal-dyad + hemisphere + Dale's-law null,
multiplicative parallel-slope shoulders, parent-anchored vertical shard, max_step=1/2).

Data sources (public, zero-auth):
  - Schlegel et al. (2024) Nature: Supplemental_file1_neuron_annotations.tsv
  - Dorkenwald et al. (2024) Nature: proofread_connections_783.feather (Zenodo 10676866)
"""
import json
import os
import sys
import time
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow.feather as pf
import networkx as nx

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm

DATA_DIR = "/home/agy/.gemini/antigravity-cli/scratch/flywire_v783_data"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v016_flywire"
os.makedirs(OUT_DIR, exist_ok=True)

NT_CODE = {
    "acetylcholine": "ACh",
    "gaba": "GABA",
    "glutamate": "Glu",
    "dopamine": "DA",
    "serotonin": "Mod",
    "octopamine": "Mod",
}


def load_flywire_tables():
    cache_e = os.path.join(DATA_DIR, "edges_ge10.parquet")
    ann = pd.read_csv(
        os.path.join(DATA_DIR, "Supplemental_file1_neuron_annotations.tsv"),
        sep="\t", low_memory=False,
    ).drop_duplicates("root_id").set_index("root_id")

    if os.path.exists(cache_e):
        edges = pd.read_parquet(cache_e)
    else:
        t0 = time.time()
        conn = pf.read_feather(os.path.join(DATA_DIR, "proofread_connections_783.feather"))
        edges = conn.groupby(["pre_pt_root_id", "post_pt_root_id"], as_index=False)["syn_count"].sum()
        edges = edges[(edges["pre_pt_root_id"] != edges["post_pt_root_id"]) & (edges["syn_count"] >= 10)]
        edges.to_parquet(cache_e, index=False)
        print(f"Cached {len(edges):,} unique edges (>=10 syn) in {time.time()-t0:.1f}s", flush=True)
    return ann, edges


def build_signed_graph(ann, edges, node_ids, label_fn, min_syn=15):
    sub_e = edges[
        (edges["syn_count"] >= min_syn)
        & edges["pre_pt_root_id"].isin(node_ids)
        & edges["post_pt_root_id"].isin(node_ids)
    ]
    active = sorted(set(sub_e["pre_pt_root_id"]).union(set(sub_e["post_pt_root_id"])))
    rid_to_i = {r: i for i, r in enumerate(active)}
    G = nx.DiGraph()
    for i, r in enumerate(active):
        row = ann.loc[r]
        nt = NT_CODE.get(str(row["top_nt"]).lower(), "Unk")
        base = label_fn(row)
        side = str(row["side"]) if pd.notna(row["side"]) else "na"
        ct = str(row["cell_type"]) if pd.notna(row["cell_type"]) else (
            str(row["hemibrain_type"]) if pd.notna(row["hemibrain_type"]) else "untyped"
        )
        hl = str(row["ito_lee_hemilineage"]) if pd.notna(row["ito_lee_hemilineage"]) else "na"
        G.add_node(i, label=f"{base}:{nt}", base=base, nt=nt, side=side, root_id=int(r), cell_type=ct, hemilineage=hl)
    for pre, post, syn in zip(sub_e["pre_pt_root_id"], sub_e["post_pt_root_id"], sub_e["syn_count"]):
        u, v = rid_to_i[pre], rid_to_i[post]
        if u != v:
            G.add_edge(u, v, weight=int(syn))
    return G


def signed_reciprocity_audit(G, n_null=49, seed=1):
    """Exact k=2 pairwise reciprocity broken down by neurotransmitter pair (ACh<->ACh, ACh<->GABA, etc.)."""
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[u]["side"], G.nodes[v]["label"], G.nodes[v]["side"])
    def count_by_nt(H):
        if hasattr(H, "arrays"):
            s, t, _ = H.arrays()
            E = set(zip(s.tolist(), t.tolist()))
        else:
            E = {(u, v) for u, v in H.edges if u != v}
        c = Counter()
        tot = 0
        for u, v in E:
            if u < v and (v, u) in E:
                tot += 1
                pair = tuple(sorted((G.nodes[u]["nt"], G.nodes[v]["nt"])))
                c[f"{pair[0]}<->{pair[1]}"] += 1
        c["TOTAL"] = tot
        return c
    obs = count_by_nt(G)
    nulls = [count_by_nt(fm.randomized(G, seed=seed + r, group=grp)) for r in range(n_null)]
    out = {}
    for k in sorted(obs.keys(), key=lambda x: (x != "TOTAL", -obs[x])):
        vals = [d.get(k, 0) for d in nulls]
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        out[k] = dict(obs=int(obs[k]), exp=round(mu, 2), fold=round(obs[k] / mu, 2) if mu > 0 else float("inf"),
                      z=round((obs[k] - mu) / max(sd, 1e-6), 2))
    return out


def format_motif(key, label_list):
    lab, flat = key
    k = len(lab)
    nm = [chr(65 + i) for i in range(k)]
    ns = " ".join(f"{nm[i]}={label_list[lab[i]]}" for i in range(k))
    es = " ".join(f"{nm[i]}->{nm[j]}" for i in range(k) for j in range(k) if flat[i * k + j])
    return f"{ns} | {es}"


def annotate_occurrences(G, key, label_list, max_sets=2000):
    """Fast VF2 bilateral replication + named cell_type tuples + exact L==R cell_type homology."""
    occs = ag.shoulders._induced_occurrences_vf2(G, key, "label", None, label_list, max_sets=max_sets)
    n_L = n_R = n_X = 0
    nodes_used = set()
    L_ct_sets = set()
    R_ct_sets = set()
    ct_counter = Counter()
    for tup in occs:
        nodes_used.update(tup)
        ss = {G.nodes[u]["side"] for u in tup}
        ct_sig = tuple(sorted(G.nodes[u]["cell_type"] for u in tup))
        ct_counter[ct_sig] += 1
        if ss == {"left"}:
            n_L += 1
            L_ct_sets.add(ct_sig)
        elif ss == {"right"}:
            n_R += 1
            R_ct_sets.add(ct_sig)
        else:
            n_X += 1
    exact_homolog_ct = len(L_ct_sets & R_ct_sets)
    top_cts = [{"types": list(ct), "count": cnt} for ct, cnt in ct_counter.most_common(4)]
    return dict(
        n_sets=len(occs),
        capped=(len(occs) >= max_sets),
        n_neurons=len(nodes_used),
        left=n_L,
        right=n_R,
        cross=n_X,
        exact_homolog_celltype_tuples=exact_homolog_ct,
        top_cell_type_tuples=top_cts,
    )


def run_circuit(name, G, k0=3, k_max=5, max_step=1, n_null=99, min_count=5, alpha=0.05,
                hemi_null=True, seed=42):
    out_path = os.path.join(OUT_DIR, f"{name}.json")
    t0 = time.time()
    if hemi_null:
        grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[u]["side"], G.nodes[v]["label"], G.nodes[v]["side"])
    else:
        grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    nulls = [fm.randomized_reciprocal(G, seed=seed + r, group=grp) for r in range(n_null)]
    t_null = time.time() - t0
    print(f"[{name}] N={G.number_of_nodes():,}, E={G.number_of_edges():,}, labels={len({G.nodes[u]['label'] for u in G.nodes})}, nulls built in {t_null:.1f}s", flush=True)

    def _cb(k, lv_res, lv_det):
        n_pk = sum(1 for r in lv_det["selected"] if r["kind"] == "peak")
        n_sh = len(lv_res) - n_pk
        print(f"  [{name}] k={k}: sel={len(lv_res):3d} (pk={n_pk:2d}, sh={n_sh:3d}) elapsed={time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    res, label_list, details = fm.grow(
        G, nulls, k0, k_max, min_count=min_count, support="mni",
        shoulders=True, alpha=alpha, max_step=max_step,
        vertical_shard=True, n_parts=1, return_details=True, on_level=_cb,
    )
    t_grow = time.time() - t1

    k2_rec = signed_reciprocity_audit(G, n_null=49, seed=seed + 5000)

    levels_out = {}
    all_keys = []
    for k, scr in sorted(details.items()):
        ms = []
        for idx, r in enumerate(scr["selected"]):
            key = r["key"]
            all_keys.append(key)
            deg_tot = [sum(1 for j in range(k) if key[1][i * k + j] or key[1][j * k + i]) for i in range(k)]
            nts = [label_list[c].split(":")[-1] for c in key[0]]
            item = dict(
                key_lab_names=[label_list[c] for c in key[0]],
                key_adj=list(key[1]),
                motif=format_motif(key, label_list),
                kind=r["kind"],
                observed=int(r["observed"]),
                expected=round(float(r["expected"]), 4),
                excess=round(float(r["excess"]), 4),
                residual=round(float(r["residual"]), 4),
                p=round(float(r["p"]), 5),
                min_undir_deg=int(min(deg_tot)),
                n_edges=int(sum(1 for e in key[1] if e != 0)),
                nt_set=sorted(set(nts)),
                has_inhibitory=any(x in ("GABA", "Glu") for x in nts),
                has_excitatory=("ACh" in nts),
            )
            if "vertical_z" in r:
                item["vertical_z"] = round(float(r["vertical_z"]), 3)
                item["vertical_f0"] = round(float(r["vertical_f0"]), 4)
            # Annotate top 15 motifs per level with exact bilateral & named cell_type homology
            if idx < 15:
                item["biology"] = annotate_occurrences(G, key, label_list, max_sets=2000)
            ms.append(item)
        levels_out[str(k)] = dict(
            n_selected=len(ms),
            n_peaks=sum(1 for x in ms if x["kind"] == "peak"),
            n_shoulders=sum(1 for x in ms if x["kind"] == "shoulder"),
            motifs=ms,
        )

    payload = dict(
        name=name,
        n_nodes=G.number_of_nodes(),
        n_edges=G.number_of_edges(),
        hemi_null=hemi_null,
        k0=k0,
        k_max=k_max,
        max_step=max_step,
        n_null=n_null,
        alpha=alpha,
        min_count=min_count,
        null_sec=round(t_null, 2),
        grow_sec=round(t_grow, 2),
        reciprocity_k2_signed=k2_rec,
        labels=label_list,
        levels=levels_out,
    )
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    tot = sum(lv["n_selected"] for lv in levels_out.values())
    print(f"DONE {name}: total={tot} motifs, k2_recip_total={k2_rec['TOTAL']}, time={t_null+t_grow:.1f}s\n", flush=True)
    return payload


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    ann, edges = load_flywire_tables()

    if target in ("all", "olf"):
        # 1. Adult Olfactory + LH + MB Output + Descending (homolog of larval brain!)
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
        G_olf = build_signed_graph(ann, edges, olf_ids, olf_lab, min_syn=15)
        run_circuit("flywire_olf_lh_mb_dn_ge15_signed_hemi_step1", G_olf, k0=3, k_max=6, max_step=1, n_null=99, min_count=5, hemi_null=True)
        run_circuit("flywire_olf_lh_mb_dn_ge15_signed_hemi_step2", G_olf, k0=3, k_max=5, max_step=2, n_null=99, min_count=5, hemi_null=True)

    if target in ("all", "cx"):
        # 2. Adult Central Complex (CX compass/navigation brain)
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
        G_cx = build_signed_graph(ann, edges, cx_ids, cx_lab, min_syn=20)
        run_circuit("flywire_cx_ge20_signed_hemi_step1", G_cx, k0=3, k_max=6, max_step=1, n_null=99, min_count=5, hemi_null=True)
        run_circuit("flywire_cx_ge20_signed_hemi_step2", G_cx, k0=3, k_max=5, max_step=2, n_null=99, min_count=5, hemi_null=True)

    if target in ("all", "central"):
        # 3. Adult Whole Central Brain (all ~12,500 central + ascending + descending neurons >= 50 syn)
        cb_ids = set(ann.index[ann["super_class"].isin(["central", "descending", "ascending"])])
        def cb_lab(row):
            cc = str(row["cell_class"]) if pd.notna(row["cell_class"]) else ""
            if cc in ("Kenyon_Cell", "CX", "ALPN", "LHLN", "ALLN", "DAN", "MBON", "TuBu", "LHCENT"):
                return cc if cc != "Kenyon_Cell" else "KC"
            sc = str(row["super_class"])
            return {"central": "Cent", "descending": "DN", "ascending": "AN"}.get(sc, sc)
        G_cb = build_signed_graph(ann, edges, cb_ids, cb_lab, min_syn=50)
        run_circuit("flywire_central_brain_ge50_signed_hemi_step1", G_cb, k0=3, k_max=5, max_step=1, n_null=99, min_count=5, hemi_null=True)
