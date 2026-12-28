"""Generate publication-grade 2-panel Track A figure:
  Panel A: Hierarchy Depth (RG levels) & Compression Ratio across Rewired Nulls, Trained RNNs,
           Biological Connectomes (C. elegans, Larval Drosophila, Adult FlyWire CX/Olf/12.5k CB),
           and Digital Hardware Netlists (ISCAS-85 c432/c880/c499/c3540/c1355/c6288 + 32-bit ALU).
  Panel B: Renormalisation-Group Contraction Ladder — ISCAS-85 c6288 (4 levels, 5.08x compression,
           2,448 gates -> 449 Half-Adders -> 202 Full-Adders -> 82 2-bit slices -> 26 4-bit blocks)
           vs. Adult FlyWire & C. elegans connectomes.
"""
import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def true_nest_depth(res):
    height = {}
    for lv in res["levels"]:
        for c in lv["contractions"]:
            st = c["super_type"]
            lhs = c["motif"].split("|")[0]
            labs = re.findall(r"[A-Z]=(\S+)", lhs)
            ch_h = [height.get(lb, 0) for lb in labs]
            height[st] = 1 + max(ch_h) if ch_h else 1
    return max(height.values()) if height else 0

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_a_results"


def load_results():
    cpu = json.load(open(os.path.join(OUT_DIR, "track_a_cpu_hierarchy.json")))
    brain = json.load(open(os.path.join(OUT_DIR, "track_a_brain_hierarchy.json")))
    return cpu, brain


def make_figure():
    cpu, brain = load_results()

    # Ordered rows for Panel A (grouped cleanly: Hardware, Biological Connectomes, Trained RNNs, Rewired Nulls)
    rows = [
        ("ISCAS-85 c6288 (16x16 Multiplier)", cpu["iscas85_c6288"], "#1d4ed8", "Hardware"),
        ("ISCAS-85 c1355 (NAND-XOR SEC)",     cpu["iscas85_c1355"], "#2563eb", "Hardware"),
        ("Synth 32-bit Ripple-Carry ALU",     cpu["synth_32bit_alu"], "#3b82f6", "Hardware"),
        ("ISCAS-85 c3540 (8-bit ALU)",        cpu["iscas85_c3540"], "#60a5fa", "Hardware"),
        ("ISCAS-85 c499 (Collapsed XOR SEC)", cpu["iscas85_c499"], "#93c5fd", "Hardware"),
        ("ISCAS-85 c880 / c432 (Irregular)",  cpu["iscas85_c880"], "#bfdbfe", "Hardware"),
        ("Adult FlyWire 12.5k Central Brain", brain["flywire_cb_ge50"], "#059669", "Brain"),
        ("Adult FlyWire Olf+LH+MB+DN",        brain["flywire_olf_ge15"], "#10b981", "Brain"),
        ("Adult FlyWire Central Complex",     brain["flywire_cx_ge20"], "#34d399", "Brain"),
        ("Larval Drosophila Whole Brain",     brain["larva_drosophila_k04"], "#6ee7b7", "Brain"),
        ("C. elegans Whole Connectome",       brain["celegans_ge1"], "#0d9488", "Brain"),
        ("Trained RNN (wormwhole8101/02)",    brain["rnn_wormwhole8101"], "#d97706", "RNN"),
        ("Rewired c6288 Null Control",        cpu["iscas85_c6288_NULL"], "#64748b", "Null"),
        ("Rewired 32-bit ALU Null Control",   cpu["synth_32bit_alu_NULL"], "#94a3b8", "Null"),
    ]

    fig = plt.figure(figsize=(14.2, 7.6), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track A: Hierarchical Renormalisation-Group Autoseed — CPU Netlists vs. Animal Connectomes vs. RNNs",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=0.972,
    )
    fig.text(
        0.5, 0.938,
        "Identical Discovery -> Disjoint Super-Node Contraction -> Re-Discovery Engine (Exact Reciprocal-Dyad Null, max 4 RG levels)",
        ha="center", va="center", fontsize=8.6, color="#475569",
    )

    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], left=0.22, right=0.97, top=0.88, bottom=0.10, wspace=0.28)

    # ---------------- PANEL A: Horizontal bars of True Nesting Depth + Compression annotations ----------------
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(rows))[::-1]
    depths = [true_nest_depth(r[1]) for r in rows]
    comps = [r[1]["final_compression_ratio"] for r in rows]
    max_raw = [r[1]["max_raw_nodes_per_super"] for r in rows]
    colors = [r[2] for r in rows]
    labels = [r[0] for r in rows]

    bars = ax.barh(y, depths, height=0.68, color=colors, edgecolor="#0f172a", linewidth=0.55)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4, color="#0f172a")
    ax.set_xlim(0, 6.85)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("True Hierarchical Nesting Depth (Max Super-Node Tree Height)", fontsize=9.0, fontweight="bold", color="#1e293b")
    ax.set_title("A. True Nesting Depth & Whole-Graph Compression", fontsize=10.0, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Group separator lines
    for sep_y in [len(rows) - 6 - 0.5, len(rows) - 11 - 0.5, len(rows) - 12 - 0.5]:
        ax.axhline(sep_y, color="#cbd5e1", lw=0.9, ls=":")

    for yi, d, comp, mr, rec in zip(y, depths, comps, max_raw, [r[1] for r in rows]):
        if d == 0:
            txt = "0 levels  (1.00×)"
            ax.text(0.10, yi, txt, va="center", ha="left", fontsize=7.8, color="#475569", style="italic")
        else:
            txt = f"L{d}  |  {comp:.2f}×  (up to {mr} raw nodes/module)"
            ax.text(d + 0.10, yi, txt, va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0f172a")

    # ---------------- PANEL B: Renormalisation-Group Contraction Trajectory (Node Fraction vs Level) ----------------
    ax2 = fig.add_subplot(gs[0, 1])

    def plot_curve(res, label, color, marker, lw=2.3, ls="-"):
        n0 = res["n_nodes_raw"]
        xs = [0]
        ys = [100.0]
        for lv in res["levels"]:
            if lv["contractions"]:
                xs.append(lv["level"] + 1)
                ys.append(100.0 * lv["n_nodes_out"] / n0)
        ax2.plot(xs, ys, marker=marker, lw=lw, ls=ls, color=color, markersize=6.5, label=label)
        return xs, ys

    plot_curve(cpu["iscas85_c6288"], "ISCAS-85 c6288 (5.08×, 38g/mod)", "#1d4ed8", "o", lw=2.6)
    plot_curve(cpu["iscas85_c1355"], "ISCAS-85 c1355 (2.72×, 18g/mod)", "#3b82f6", "s", lw=2.2)
    plot_curve(cpu["synth_32bit_alu"], "32-bit ALU (2.46×, 21g/mod)", "#0284c7", "^", lw=2.0)
    plot_curve(cpu["iscas85_c3540"], "ISCAS-85 c3540 (1.23×, 6g/mod)", "#93c5fd", "d", lw=1.8)

    # Plot top biological connectomes
    for key, lbl, col, mk in [
        ("flywire_cb_ge50", "FlyWire 12.5k CB", "#059669", "P"),
        ("flywire_olf_ge15", "FlyWire Olf+LH+MB+DN", "#10b981", "X"),
        ("flywire_cx_ge20", "FlyWire Central Complex", "#34d399", "v"),
        ("larva_drosophila_k04", "Larval Drosophila", "#047857", "D"),
        ("celegans_ge1", "C. elegans", "#0d9488", "*"),
    ]:
        r = brain[key]
        plot_curve(r, f"{lbl} ({r['final_compression_ratio']:.2f}×, depth {true_nest_depth(r)})", col, mk, lw=2.0, ls="--")

    ax2.axhline(100.0, color="#64748b", lw=1.0, ls=":", label="Rewired Nulls & RNNs (100%, L0)")

    # Annotate the 4 RG stages of c6288 cleanly with ZERO legend overlap!
    c6 = cpu["iscas85_c6288"]
    c6_n0 = c6["n_nodes_raw"]
    c6_ann = [
        (1, 100.0 * c6["levels"][0]["n_nodes_out"] / c6_n0, "L1: 449 Half-Adder\ncores (3 NORs)", (-0.82, -16.0)),
        (2, 100.0 * c6["levels"][1]["n_nodes_out"] / c6_n0, "L2: 202 Full-Adders\n(8 NORs, 202 vs 0.0)", (-1.75, -14.0)),
        (3, 100.0 * c6["levels"][2]["n_nodes_out"] / c6_n0, "L3: 82 2-bit slices\n(18 gates)", (-1.35, -15.5)),
        (4, 100.0 * c6["levels"][3]["n_nodes_out"] / c6_n0, "L4: 26 4-bit blocks\n(38 gates, 19.7%)", (-1.05, 8.5)),
    ]
    for lx, ly, txt, (dx, dy) in c6_ann:
        ax2.annotate(
            txt, xy=(lx, ly), xytext=(lx + dx, ly + dy),
            fontsize=7.1, fontweight="bold", color="#1e3a8a",
            bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#93c5fd", lw=0.7),
            arrowprops=dict(arrowstyle="->", color="#2563eb", lw=0.9),
        )

    ax2.set_xlim(-0.20, 4.35)
    ax2.set_ylim(2, 108)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xticklabels(["L0\n(Raw)", "L1", "L2", "L3", "L4"], fontsize=8.5)
    ax2.set_ylabel("Remaining Graph Size (% of Raw Nodes)", fontsize=9.0, fontweight="bold", color="#1e293b")
    ax2.set_xlabel("Renormalisation-Group Contraction Level", fontsize=9.0, fontweight="bold", color="#1e293b")
    ax2.set_title("B. Contraction Trajectory: Hardware Multi-Level Ladder vs. Brains", fontsize=10.0, fontweight="bold", color="#0f172a", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=6.7, frameon=True, framealpha=0.94, ncol=1)

    pdf_p = os.path.join(OUT_DIR, "track_a_cpu_vs_brain.pdf")
    png_p = os.path.join(OUT_DIR, "track_a_cpu_vs_brain.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    make_figure()
