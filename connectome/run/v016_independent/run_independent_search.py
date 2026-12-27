"""Independent-enrichment connectome & RNN motif discovery using autoseed_graph v0.1.6:
  - Grouped reciprocal-dyad-preserving null: randomized_reciprocal(..., group=(src_label, dst_label))
  - Parent-anchored vertical shard screening: vertical_shard=True (generalising motifscan)
  - Multiplicative parallel-slope shoulders: shoulders=True, alpha=0.05, support='mni'
  - Explicit k=2 reciprocity audit + physical neuron-overlap motif_families + L/R bilateral check.
"""
import json
import os
import sys
import time
import numpy as np
import networkx as nx

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm

DATA_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/data"
MODEL_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/models"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/connectome_v016_independent"
os.makedirs(OUT_DIR, exist_ok=True)


def mat_to_digraph(mat, labels, thr=1, side=None):
    G = nx.DiGraph()
    for i, lb in enumerate(labels):
        attrs = {"label": str(lb)}
        if side is not None:
            attrs["side"] = str(side[i])
        G.add_node(i, **attrs)
    rs, cs = np.where(mat >= thr)
    for r, c in zip(rs, cs):
        if r != c:
            G.add_edge(int(r), int(c))
    return G


def load_fly(subset="whole", thr=5):
    z = np.load(os.path.join(DATA_DIR, "fly.npz"), allow_pickle=True)
    mat, labs, side = z["mat"], z["labels"], z["side"]
    if subset == "early":
        keep = [i for i, l in enumerate(labs) if str(l) in ("LN", "PN", "PN-somato")]
        mat = mat[np.ix_(keep, keep)]
        labs = labs[keep]
        side = side[keep]
    elif subset == "higher":
        keep = [i for i, l in enumerate(labs) if str(l) in ("KC", "MBIN", "MBON", "MB-FBN", "MB-FFN", "CN")]
        mat = mat[np.ix_(keep, keep)]
        labs = labs[keep]
        side = side[keep]
    return mat_to_digraph(mat, labs, thr=thr, side=side)


def load_worm(thr=3):
    z = np.load(os.path.join(DATA_DIR, "worm.npz"), allow_pickle=True)
    return mat_to_digraph(z["mat"], z["labels"], thr=thr, side=z["side"])


def load_rnn_matched(G_bio, model_path, layer_key="W"):
    """Build degree/edge-count-matched binary digraph from trained RNN weight matrix."""
    z = np.load(model_path, allow_pickle=True)
    if layer_key in z.files:
        W = np.abs(z[layer_key])
    else:
        # pick first square matrix matching len(G_bio)
        n = G_bio.number_of_nodes()
        W = None
        for k in z.files:
            arr = z[k]
            if arr.ndim == 2 and arr.shape == (n, n):
                W = np.abs(arr)
                break
        if W is None:
            raise ValueError(f"no {n}x{n} matrix in {model_path}: {z.files}")
    np.fill_diagonal(W, 0.0)
    m = G_bio.number_of_edges()
    flat = W.ravel()
    if m >= len(flat):
        thr = 0.0
    else:
        thr = float(np.partition(flat, -m)[-m])
    # break ties strictly to match exact edge count m
    idx = np.argsort(-flat)[:m]
    n = W.shape[0]
    G = nx.DiGraph()
    for u, d in G_bio.nodes(data=True):
        G.add_node(u, **dict(d))
    for flat_i in idx:
        r, c = divmod(int(flat_i), n)
        if r != c:
            G.add_edge(r, c)
    return G


def reciprocity_audit(G, n_null=49, seed=1):
    """Exact k=2 pairwise reciprocity audit against edge-only type-pair-preserving null."""
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    def count_recip(H):
        if hasattr(H, "arrays"):
            s, t, _ = H.arrays()
            E = set(zip(s.tolist(), t.tolist()))
        else:
            E = {(u, v) for u, v in H.edges if u != v}
        return sum(1 for u, v in E if u < v and (v, u) in E)
    obs = count_recip(G)
    nulls = [count_recip(fm.randomized(G, seed=seed + r, group=grp)) for r in range(n_null)]
    mu = float(np.mean(nulls))
    sd = float(np.std(nulls))
    return dict(
        n_nodes=G.number_of_nodes(),
        n_edges=G.number_of_edges(),
        obs_mutual_pairs=int(obs),
        exp_mutual_pairs=round(mu, 2),
        fold=round(obs / mu, 2) if mu > 0 else float("inf"),
        z=round((obs - mu) / max(sd, 1e-6), 2),
    )


def format_motif(key, label_list):
    lab, flat = key
    k = len(lab)
    names = [chr(65 + i) for i in range(k)]
    nodes_s = " ".join(f"{names[i]}={label_list[lab[i]]}" for i in range(k))
    edges_s = " ".join(
        f"{names[i]}->{names[j]}"
        for i in range(k) for j in range(k)
        if flat[i * k + j]
    )
    return f"{nodes_s} | {edges_s}"


def bilateral_counts(G, key, label_list):
    """Independent Left-only / Right-only / Cross-hemisphere occurrence sets via fast VF2."""
    if not any("side" in G.nodes[u] for u in G.nodes):
        return None
    occs = ag.shoulders._induced_occurrences_vf2(G, key, "label", None, label_list, max_sets=5000)
    n_L = n_R = n_X = 0
    nodes_used = set()
    for tup in occs:
        nodes_used.update(tup)
        ss = {G.nodes[u].get("side", "NA") for u in tup}
        if ss == {"left_id"} or ss == {"L"}:
            n_L += 1
        elif ss == {"right_id"} or ss == {"R"}:
            n_R += 1
        else:
            n_X += 1
    return dict(n_sets=len(occs), n_neurons=len(nodes_used), left=n_L, right=n_R, cross=n_X)


def run_one(name, G, k0=3, k_max=6, max_step=1, n_null=199, min_count=4, alpha=0.05,
            null_mode="reciprocal", vertical_shard=True, seed=42, do_bilateral=False):
    out_path = os.path.join(OUT_DIR, f"{name}.json")
    if os.path.exists(out_path):
        print(f"SKIP {name} (already exists)", flush=True)
        return json.load(open(out_path))
    t0 = time.time()
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    if null_mode == "reciprocal":
        nulls = [fm.randomized_reciprocal(G, seed=seed + r, group=grp) for r in range(n_null)]
    else:
        nulls = [fm.randomized(G, seed=seed + r, group=grp) for r in range(n_null)]
    t_null = time.time() - t0

    def _cb(k, lv_res, lv_det):
        n_sel = len(lv_res)
        n_pk = sum(1 for r in lv_det["selected"] if r["kind"] == "peak") if lv_det else 0
        n_sh = n_sel - n_pk
        print(f"  [{name}] k={k:2d}: sel={n_sel:3d} (pk={n_pk:2d}, sh={n_sh:3d})  elapsed={time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    res, label_list, details = fm.grow(
        G, nulls, k0, k_max, min_count=min_count, support="mni",
        shoulders=True, alpha=alpha, max_step=max_step,
        vertical_shard=vertical_shard, return_details=True, on_level=_cb,
    )
    t_grow = time.time() - t1

    k2_rec = reciprocity_audit(G, n_null=49, seed=seed + 9000)

    levels_out = {}
    all_selected_keys = []
    for k, scr in sorted(details.items()):
        ms = []
        pwms = ag.graph_pwms(scr) if scr["selected"] else {}
        for r in scr["selected"]:
            key = r["key"]
            all_selected_keys.append(key)
            deg_tot = [sum(1 for j in range(k) if key[1][i * k + j] or key[1][j * k + i]) for i in range(k)]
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
                phi_trim=round(float(r["phi_trim"]), 3),
                min_undir_deg=int(min(deg_tot)),
                n_edges=int(sum(1 for e in key[1] if e != 0)),
            )
            if "vertical_z" in r:
                item["vertical_excess"] = round(float(r["vertical_excess"]), 4)
                item["vertical_z"] = round(float(r["vertical_z"]), 3)
                item["vertical_p"] = float(f"{r['vertical_p']:.3e}")
                item["vertical_f0"] = round(float(r["vertical_f0"]), 4)
            if key in pwms:
                pw = pwms[key]
                item["pwm"] = dict(
                    total_ic=round(float(pw["total_ic"]), 2),
                    mean_edge_prob=round(float(pw["mean_edge_prob"]), 3),
                    min_edge_prob=round(float(pw["min_edge_prob"]), 3),
                )
            if do_bilateral and k <= 6:
                item["bilateral"] = bilateral_counts(G, key, label_list)
            ms.append(item)
        levels_out[str(k)] = dict(
            n_selected=len(ms),
            n_peaks=sum(1 for x in ms if x["kind"] == "peak"),
            n_shoulders=sum(1 for x in ms if x["kind"] == "shoulder"),
            motifs=ms,
        )

    fams = []
    if all_selected_keys and len(all_selected_keys) <= 200:
        for f in ag.motif_families(G, all_selected_keys, overlap_threshold=0.5):
            fams.append(dict(
                rep_k=len(f["representative"][0]),
                rep_motif=format_motif(f["representative"], label_list),
                size=f["size"],
                n_neurons=f["n_neurons"],
                rep_neurons=f["rep_neurons"],
                rep_occurrences=f["rep_occurrences"],
            ))

    payload = dict(
        name=name,
        null_mode=null_mode,
        vertical_shard=vertical_shard,
        max_step=max_step,
        n_null=n_null,
        alpha=alpha,
        min_count=min_count,
        k_max=k_max,
        null_sec=round(t_null, 2),
        grow_sec=round(t_grow, 2),
        reciprocity_k2=k2_rec,
        labels=label_list,
        levels=levels_out,
        families=fams,
    )
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    tot = sum(lv["n_selected"] for lv in levels_out.values())
    print(f"DONE {name}: total={tot} motifs, families={len(fams)}, k2_recip={k2_rec['obs_mutual_pairs']}/{k2_rec['exp_mutual_pairs']} ({k2_rec['fold']}x), time={t_null+t_grow:.1f}s\n", flush=True)
    return payload


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("all", "worm"):
        Gw3 = load_worm(thr=3)
        Gw1 = load_worm(thr=1)
        run_one("worm_bio_ge3_recip_vshard_step1", Gw3, k_max=10, max_step=1, do_bilateral=False)
        run_one("worm_bio_ge3_recip_vshard_step2", Gw3, k_max=8, max_step=2, do_bilateral=False)
        run_one("worm_bio_ge1_recip_vshard_step1", Gw1, k_max=8, max_step=1, do_bilateral=False)
        run_one("worm_bio_ge1_recip_vshard_step2", Gw1, k_max=6, max_step=2, do_bilateral=False)
        for mid in range(8101, 8107):
            mp = os.path.join(MODEL_DIR, f"wormwhole{mid}.npz")
            if os.path.exists(mp):
                Gr3 = load_rnn_matched(Gw3, mp)
                Gr1 = load_rnn_matched(Gw1, mp)
                run_one(f"worm_rnn{mid}_e745_recip_vshard_step2", Gr3, k_max=6, max_step=2)
                run_one(f"worm_rnn{mid}_e2194_recip_vshard_step2", Gr1, k_max=6, max_step=2)

    if mode in ("all", "fly_sub"):
        Gfe = load_fly("early", thr=3)
        Gfh = load_fly("higher", thr=5)
        run_one("fly_early_ge3_recip_vshard_step1", Gfe, k_max=8, max_step=1, do_bilateral=True)
        run_one("fly_early_ge3_recip_vshard_step2", Gfe, k_max=8, max_step=2, do_bilateral=True)
        run_one("fly_higher_ge5_recip_vshard_step1", Gfh, k_max=6, max_step=1, do_bilateral=True)
        for mid in range(8101, 8107):
            mp = os.path.join(MODEL_DIR, f"fly{mid}.npz")
            if os.path.exists(mp):
                # fly models have W_early (468x468) and W_higher (482x482)
                z = np.load(mp, allow_pickle=True)
                for sub_name, Gb in [("early", Gfe), ("higher", Gfh)]:
                    try:
                        Gr = load_rnn_matched(Gb, mp, layer_key="W_rec")
                        run_one(f"fly_{sub_name}_rnn{mid}_recip_vshard_step2", Gr, k_max=6, max_step=2)
                    except Exception as ex:
                        print(f"  skip fly_{sub_name}_rnn{mid}: {ex}")

    if mode in ("all", "fly_whole"):
        Gfw = load_fly("whole", thr=5)
        run_one("fly_whole_ge5_recip_vshard_step1", Gfw, k_max=8, max_step=1, do_bilateral=True)
        run_one("fly_whole_ge5_recip_vshard_step2", Gfw, k_max=6, max_step=2, do_bilateral=True)

    if mode in ("all", "fly_early_extra"):
        Gfe3 = load_fly("early", thr=3)
        Gfe1 = load_fly("early", thr=1)
        # Direct k0=4 under reciprocal null (catches 4-node motifs like bi-fans whose k=3 subgraphs are unenriched!)
        run_one("fly_early_ge3_recip_vshard_k04", Gfe3, k0=4, k_max=6, max_step=1, do_bilateral=True)
        # Edge null + vertical_shard (to separate k=2 reciprocity vs vertical hitchhiking)
        run_one("fly_early_ge3_edge_vshard_step2", Gfe3, k0=3, k_max=6, max_step=2, null_mode="edge", do_bilateral=True)
        # Early at >=1 synapse under reciprocal null
        run_one("fly_early_ge1_recip_vshard_step1", Gfe1, k0=3, k_max=6, max_step=1, do_bilateral=True)
