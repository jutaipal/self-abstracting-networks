"""Track A — Hierarchical Graph Self-Abstraction: CPU Gate-Level Wirings vs. Drosophila Brains vs. RNNs.

Tests the identical `hierarchical_autoseed` engine across:
  1. Pure rewired CPU null controls (must stop at depth=0 -> zero false abstractions!)
  2. Synthesized exact 16-bit CPU Ripple-Carry ALU + 8x8 Array Multiplier (known 3-level ground truth:
     Gates -> Half-Adder/MUX -> Full-Adder -> Ripple-Carry/Array)
  3. Real ISCAS-85 hardware benchmark netlists:
     - c6288 (16x16 Braun array multiplier, 2,416 gates = 240 repeating 9-NOR Full-Adders)
     - c1355 (32-bit SEC circuit, 546 gates with NAND-expanded XORs)
     - c880  (8-bit ALU, 383 gates)
     - c499  (32-bit SEC circuit, 202 gates)
     - c3540 (8-bit ALU, 1,669 gates)
     - c432  (27-channel interrupt controller, 160 gates)
  4. Biological connectomes & matched trained RNNs:
     - Larval Drosophila whole brain (>=5 syn, 2,952 neurons)
     - Adult FlyWire v783 Olf+LH+MB+DN (>=15 syn, 4,132 neurons)
     - Adult FlyWire v783 Central Complex (>=20 syn, 2,115 neurons)
     - Adult FlyWire v783 12.5k Central Brain (>=50 syn, 12,533 neurons)
     - C. elegans (>=1 syn, 279 neurons) + 2 matched trained RNNs (wormwhole8101, 8102)
"""
import json
import os
import re
import sys
import time
import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-connectome/connectome/run/v016_flywire")

from autoseed_graph import fastmotifs as fm
from hierarchical_autoseed import hierarchical_autoseed
from run_flywire_signed import load_flywire_tables, build_signed_graph

ISCAS_DIR = "/home/agy/.gemini/antigravity-cli/scratch/iscas85_data"
BIO_DATA = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/data"
MODEL_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-connectome/connectome/run/models"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_a_results"
os.makedirs(OUT_DIR, exist_ok=True)


def parse_bench(path):
    """Parse standard ISCAS-85 .bench netlist into a labelled directed graph (nodes=gates/inputs, edges=wires)."""
    G = nx.DiGraph()
    gate_re = re.compile(r"^\s*([^=\s]+)\s*=\s*([A-Za-z0-9_]+)\s*\(([^)]+)\)")
    in_re = re.compile(r"^\s*INPUT\s*\(([^)]+)\)")
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = in_re.match(line)
            if m:
                nid = m.group(1).strip()
                G.add_node(nid, label="INPUT")
                continue
            m = gate_re.match(line)
            if m:
                out_n = m.group(1).strip()
                gtype = m.group(2).strip().upper()
                ins = [x.strip() for x in m.group(3).split(",")]
                G.add_node(out_n, label=gtype)
                for src in ins:
                    if src not in G:
                        G.add_node(src, label="INPUT")
                    if src != out_n:
                        G.add_edge(src, out_n)
    return G


def build_synthetic_cpu_alu(n_bits=32):
    """Exact gate-level n-bit CPU ALU slice array:
      Each bit i contains:
        - 1 Full-Adder = 2 Half-Adders (XOR + AND) + OR carry-out
        - 1 2:1 Result MUX (NOT + 2 AND + OR) selecting between Add and Logic (XOR/AND)
        - Carry chain: FA[i].cout -> FA[i+1].cin
    Known exact 3-level hierarchy:
      Level 1: Half-Adder (XOR + AND) & 2:1 MUX
      Level 2: Full-Adder (2 Half-Adders + OR) + bit-slice
      Level 3: Ripple-Carry ALU chain (Full-Adder[i] -> Full-Adder[i+1])
    """
    G = nx.DiGraph()
    uid = [0]
    def gate(gtype, *ins):
        nid = f"{gtype}_{uid[0]}"
        uid[0] += 1
        G.add_node(nid, label=gtype)
        for s in ins:
            G.add_edge(s, nid)
        return nid

    sel = gate("INPUT")
    cin = gate("INPUT")
    for i in range(n_bits):
        a = gate("INPUT")
        b = gate("INPUT")
        # Half-Adder 1
        s1 = gate("XOR", a, b)
        c1 = gate("AND", a, b)
        # Half-Adder 2
        s_out = gate("XOR", s1, cin)
        c2 = gate("AND", s1, cin)
        # Carry-out OR
        cout = gate("OR", c1, c2)
        # Logic unit output (a AND b) + 2:1 MUX selecting s_out vs logic_out
        nsel = gate("NOT", sel)
        m1 = gate("AND", s_out, sel)
        m2 = gate("AND", c1, nsel)
        res = gate("OR", m1, m2)
        cin = cout
    return G


def run_cpu_track():
    print("\n================ TRACK A1: CPU / HARDWARE NETLISTS ================", flush=True)
    results = {}

    # 1. Synthesized 32-bit Ripple-Carry ALU + its rewired null control!
    G_alu = build_synthetic_cpu_alu(n_bits=32)
    results["synth_32bit_alu"] = hierarchical_autoseed(
        G_alu, name="synth_32bit_alu", max_levels=4, k0=3, k_max=4, n_null=99, min_count=4, min_pack_instances=4
    )
    grp_alu = lambda u, v, d: (G_alu.nodes[u]["label"], G_alu.nodes[v]["label"])
    G_alu_null = fm.randomized_reciprocal(G_alu, seed=999, group=grp_alu).to_networkx()
    results["synth_32bit_alu_NULL"] = hierarchical_autoseed(
        G_alu_null, name="synth_32bit_alu_NULL", max_levels=4, k0=3, k_max=4, n_null=99, min_count=4, min_pack_instances=4
    )

    # 2. Real ISCAS-85 hardware benchmark netlists + rewired c6288 null control!
    for cname in ["c6288", "c1355", "c880", "c499", "c432", "c3540"]:
        path = os.path.join(ISCAS_DIR, f"{cname}.bench")
        G = parse_bench(path)
        print(f"\n--- ISCAS-85 {cname}: N={G.number_of_nodes()}, E={G.number_of_edges()}, "
              f"gates={dict(pd.Series([G.nodes[u]['label'] for u in G.nodes]).value_counts())} ---", flush=True)
        results[f"iscas85_{cname}"] = hierarchical_autoseed(
            G, name=f"iscas85_{cname}", max_levels=4, k0=3, k_max=4, n_null=99, min_count=4, min_pack_instances=4
        )
        if cname == "c6288":
            grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
            Gn = fm.randomized_reciprocal(G, seed=888, group=grp).to_networkx()
            results["iscas85_c6288_NULL"] = hierarchical_autoseed(
                Gn, name="iscas85_c6288_NULL", max_levels=4, k0=3, k_max=4, n_null=99, min_count=4, min_pack_instances=4
            )

    out_path = os.path.join(OUT_DIR, "track_a_cpu_hierarchy.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)
    return results


def run_brain_track():
    print("\n================ TRACK A2: BIOLOGICAL CONNECTOMES & RNNS ================", flush=True)
    results = {}

    # 1. C. elegans + 2 matched trained RNNs
    worm = np.load(os.path.join(BIO_DATA, "worm.npz"), allow_pickle=True)
    mat, labs = worm["mat"], worm["labels"]
    Gw = nx.DiGraph()
    for i, lb in enumerate(labs):
        Gw.add_node(i, label=str(lb))
    rs, cs = np.where(mat >= 1)
    for r, c in zip(rs, cs):
        if r != c:
            Gw.add_edge(int(r), int(c))
    results["celegans_ge1"] = hierarchical_autoseed(
        Gw, name="celegans_ge1", max_levels=4, k0=3, k_max=4, n_null=99, min_count=4, min_pack_instances=4
    )

    for mfile in ["wormwhole8101.npz", "wormwhole8102.npz"]:
        arr = np.load(os.path.join(MODEL_DIR, mfile), allow_pickle=True)
        W = np.abs(arr["whole"])
        np.fill_diagonal(W, 0)
        thr = np.partition(W.ravel(), -2194)[-2194]
        Gr = nx.DiGraph()
        for i, lb in enumerate(labs):
            Gr.add_node(i, label=str(lb))
        rr, cc = np.where(W >= thr)
        for r, c in zip(rr, cc):
            if r != c:
                Gr.add_edge(int(r), int(c))
        results[f"rnn_{mfile[:-4]}"] = hierarchical_autoseed(
            Gr, name=f"rnn_{mfile[:-4]}", max_levels=4, k0=3, k_max=4, n_null=99, min_count=4, min_pack_instances=4
        )

    # 2. Larval Drosophila whole brain (>=5 syn) — test k0=3..4 AND k0=4..4!
    fly = np.load(os.path.join(BIO_DATA, "fly.npz"), allow_pickle=True)
    fmat, flabs, fside = fly["mat"], fly["labels"], fly["side"]
    Gf = nx.DiGraph()
    for i, (lb, sd) in enumerate(zip(flabs, fside)):
        Gf.add_node(i, label=str(lb), side=str(sd))
    rs, cs = np.where(fmat >= 5)
    for r, c in zip(rs, cs):
        if r != c:
            Gf.add_edge(int(r), int(c))
    results["larva_drosophila_k03"] = hierarchical_autoseed(
        Gf, name="larva_drosophila_k03", use_side=True, max_levels=4, k0=3, k_max=4, n_null=99, min_count=4, min_pack_instances=4
    )
    results["larva_drosophila_k04"] = hierarchical_autoseed(
        Gf, name="larva_drosophila_k04", use_side=True, max_levels=4, k0=4, k_max=4, n_null=99, min_count=4, min_pack_instances=4
    )

    # 3. Adult FlyWire v783 (Central Complex, Olf+LH+MB+DN, 12.5k Central Brain)
    ann, edges = load_flywire_tables()

    cx_ids = set(ann.index[ann["cell_class"] == "CX"])
    def cx_lab(row):
        sc = str(row["cell_sub_class"]) if pd.notna(row["cell_sub_class"]) else "other"
        return {"ring neuron": "Ring", "columnar": "Col", "tangential": "Tang"}.get(sc, "CX_other")
    G_cx = build_signed_graph(ann, edges, cx_ids, cx_lab, min_syn=20)
    results["flywire_cx_ge20"] = hierarchical_autoseed(
        G_cx, name="flywire_cx_ge20", use_side=True, max_levels=4, k0=3, k_max=4, n_null=99, min_count=5, min_pack_instances=4
    )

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
    results["flywire_olf_ge15"] = hierarchical_autoseed(
        G_olf, name="flywire_olf_ge15", use_side=True, max_levels=4, k0=3, k_max=4, n_null=99, min_count=5, min_pack_instances=4
    )

    cb_ids = set(ann.index[ann["super_class"].isin(["central", "descending", "ascending"])])
    def cb_lab(row):
        cc = str(row["cell_class"]) if pd.notna(row["cell_class"]) else ""
        if cc in ("Kenyon_Cell", "CX", "ALPN", "LHLN", "ALLN", "DAN", "MBON", "TuBu", "LHCENT"):
            return cc if cc != "Kenyon_Cell" else "KC"
        sc = str(row["super_class"])
        return {"central": "Cent", "descending": "DN", "ascending": "AN"}.get(sc, sc)
    G_cb = build_signed_graph(ann, edges, cb_ids, cb_lab, min_syn=50)
    results["flywire_cb_ge50"] = hierarchical_autoseed(
        G_cb, name="flywire_cb_ge50", use_side=True, max_levels=4, k0=3, k_max=4, n_null=99, min_count=5, min_pack_instances=4
    )

    out_path = os.path.join(OUT_DIR, "track_a_brain_hierarchy.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)
    return results


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "cpu"):
        run_cpu_track()
    if which in ("all", "brain"):
        run_brain_track()
