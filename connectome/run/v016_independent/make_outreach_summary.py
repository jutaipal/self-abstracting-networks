"""Generate a clean 1-page publication-style visual summary (PDF + PNG) of the
autoseed_graph v0.1.6 independent-enrichment connectome & RNN discoveries."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.gridspec import GridSpec

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v016_independent"

# Cohesive muted scientific palette (colorblind-safe Okabe-Ito / Nature inspired)
COLORS = {
    "sensory":    "#56B4E9",  # sky blue
    "PN":         "#0072B2",  # deep blue
    "LHN":        "#009E73",  # teal green
    "CN":         "#009E73",  # teal green
    "MBON":       "#E69F00",  # amber/orange
    "MBIN":       "#D55E00",  # vermilion
    "MB-FFN":     "#CC79A7",  # magenta/plum
    "pre-DN-VNC": "#B2182B",  # crimson
    "DN-VNC":     "#67001F",  # dark red
    "LN":         "#7570B3",  # indigo
}


def draw_circuit_card(ax, title, subtitle, stats_line, nodes, edges, highlight_edges=None):
    """Draw a clean directed microcircuit card inside ax with coordinates in [0, 1] x [0, 1]."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Card background
    bg = FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.015,rounding_size=0.03",
                        facecolor="#FAFBFD", edgecolor="#D0D7DE", linewidth=1.1, zorder=0)
    ax.add_patch(bg)

    # Header
    ax.text(0.05, 0.93, title, fontsize=9.2, fontweight="bold", color="#111827", va="top", ha="left")
    ax.text(0.05, 0.855, subtitle, fontsize=7.4, color="#4B5563", va="top", ha="left")

    # Draw edges first (use aspect-corrected Ellipse so nodes are true circles)
    ax.set_aspect("equal", adjustable="box")
    node_pos = {nid: (x, y) for nid, x, y, _, _ in nodes}
    r_node = 0.088
    hl = set(highlight_edges or [])
    for e in edges:
        u, v = e[0], e[1]
        rad = e[2] if len(e) > 2 else 0.0
        x1, y1 = node_pos[u]
        x2, y2 = node_pos[v]
        is_hl = (u, v) in hl
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.2,head_width=3.0",
            shrinkA=17, shrinkB=18,
            linewidth=2.0 if is_hl else 1.25,
            color="#B2182B" if is_hl else "#374151",
            alpha=0.92 if is_hl else 0.78,
            zorder=2,
        )
        ax.add_patch(arr)

    # Draw nodes
    for nid, x, y, ctype, lbl in nodes:
        col = COLORS.get(ctype, "#6B7280")
        circ = Circle((x, y), r_node, facecolor=col, edgecolor="white", linewidth=1.6, zorder=3)
        ax.add_patch(circ)
        fsize = 5.6 if max(len(line) for line in lbl.split("\n")) >= 7 else 6.4
        ax.text(x, y, lbl, fontsize=fsize, fontweight="bold", color="white",
                ha="center", va="center", linespacing=1.1, zorder=4)

    # Bottom stats strip
    strip = FancyBboxPatch((0.035, 0.032), 0.93, 0.135, boxstyle="round,pad=0.008,rounding_size=0.02",
                           facecolor="#EEF2F6", edgecolor="none", zorder=1)
    ax.add_patch(strip)
    ax.text(0.50, 0.100, stats_line, fontsize=6.4, color="#1F2937", ha="center", va="center",
            linespacing=1.28, zorder=2)


def build_figure():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(14.4, 9.6), dpi=300)
    fig.patch.set_facecolor("white")

    # Title banner (flush left with all panels)
    fig.text(
        0.025, 0.972,
        "Shadow-Free Higher-Order Microcircuit Discovery in Connectomes vs. Trained RNNs",
        fontsize=15.2, fontweight="bold", color="#0F172A", ha="left", va="top",
    )
    fig.text(
        0.025, 0.937,
        "autoseed_graph v0.1.6:  MNI hub control  •  exact-excess peaks & parallel-slope shoulders  •  grouped reciprocal-dyad null  •  parent-anchored vertical shard (from motifscan)  •  2-node jumps (max_step=2)",
        fontsize=8.6, color="#475569", ha="left", va="top",
    )

    # Separate GridSpecs for top cards, bottom-left bar chart (room for y-labels), and bottom-right table
    gs_top = GridSpec(1, 4, figure=fig, left=0.025, right=0.975, top=0.900, bottom=0.495, wspace=0.10)
    gs_bl  = GridSpec(1, 1, figure=fig, left=0.195, right=0.515, top=0.435, bottom=0.095)
    gs_br  = GridSpec(1, 1, figure=fig, left=0.545, right=0.975, top=0.435, bottom=0.095)

    # --- Card A: k=5 Closed Coincidence-to-Premotor Loop ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    draw_circuit_card(
        ax_a,
        "A.  Innate + Learned Premotor Loop (k=5)",
        "4 brain areas  •  grew from k=4 MBON+PN shoulder",
        "Obs MNI = 4  |  93-cluster+hemi exp = 0.18 (22×, p=0.01)\n100% R homologs (5/5 R==L): CN-27→pre-DN 5675990→CN-26",
        nodes=[
            ("PN",   0.23, 0.70, "PN",         "mPN\niACT B2"),
            ("MBON", 0.77, 0.70, "MBON",       "MBON\nb1/b2"),
            ("B",    0.26, 0.45, "LHN",        "CN-27\n(LHN)"),
            ("E",    0.66, 0.45, "pre-DN-VNC", "pre-DN\n5675990"),
            ("A",    0.46, 0.25, "LHN",        "CN-26\n(LHN)"),
        ],
        edges=[
            ("PN", "B", 0.0), ("PN", "A", 0.44),
            ("MBON", "B", 0.0), ("MBON", "A", -0.44),
            ("B", "A", 0.0), ("B", "E", 0.0), ("E", "A", 0.0),
        ],
        highlight_edges=[("B", "E"), ("E", "A")],
    )

    # --- Card B: k=6 Stacked 3-Layer Double Bi-Fan + FFL ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    draw_circuit_card(
        ax_b,
        "B.  3-Layer Double Bi-Fan + FFL (k=6)",
        "Discovered exclusively via max_step=2 (k=4 → k=6)",
        "Obs MNI = 7  |  93-cluster+hemi exp = 1.77 (4×, p=0.02)\n6 exact 6-neuron L==R pairs across 4 modalities & 14 clusters",
        nodes=[
            ("S1", 0.28, 0.72, "sensory", "Sens\n1"),
            ("S2", 0.72, 0.72, "sensory", "Sens\n2"),
            ("P1", 0.28, 0.49, "PN",      "PN\n1"),
            ("P2", 0.72, 0.49, "PN",      "PN\n2"),
            ("L1", 0.28, 0.26, "LHN",     "LHN\n1"),
            ("L2", 0.72, 0.26, "LHN",     "LHN\n2"),
        ],
        edges=[
            ("S1", "P1", 0.0), ("S1", "P2", 0.0), ("S2", "P1", 0.0), ("S2", "P2", 0.0),
            ("P1", "L1", 0.0), ("P1", "L2", 0.0), ("P2", "L1", 0.0), ("P2", "L2", 0.0),
            ("L1", "L2", 0.0),
        ],
        highlight_edges=[("L1", "L2")],
    )

    # --- Card C: k=6 Bilateral MB Reinforcement Cascade (blind k0=4 hemi) ---
    ax_c = fig.add_subplot(gs_top[0, 2])
    draw_circuit_card(
        ax_c,
        "C.  MB Reinforcement Cascade (k=6)",
        "Blind FWER k0=4 hemisphere+type reciprocal null",
        "Obs MNI = 9  |  93-cluster+hemi exp = 0.69 (13×, p=0.01)\n100% bilateral/commissural (19 cross-hemisphere sets)",
        nodes=[
            ("F1", 0.28, 0.72, "MB-FFN", "MB-FFN\n1"),
            ("F2", 0.72, 0.72, "MB-FFN", "MB-FFN\n2"),
            ("I1", 0.28, 0.49, "MBIN",   "MBIN\n1"),
            ("I2", 0.72, 0.49, "MBIN",   "MBIN\n2"),
            ("O1", 0.28, 0.26, "MBON",   "MBON\n1"),
            ("O2", 0.72, 0.26, "MBON",   "MBON\n2"),
        ],
        edges=[
            ("F1", "I1", 0.0), ("F1", "I2", 0.0), ("F2", "I1", 0.0), ("F2", "I2", 0.0),
            ("I1", "O1", 0.0), ("I1", "O2", 0.0), ("I2", "O1", 0.0), ("I2", "O2", 0.0),
        ],
    )

    # --- Card D: k=6 Convergence-to-Premotor Broadcast (blind k0=4 hemi) ---
    ax_d = fig.add_subplot(gs_top[0, 3])
    draw_circuit_card(
        ax_d,
        "D.  CN → Premotor 2×4 Broadcast (k=6)",
        "Blind FWER k0=4  •  12/12 k=4 hits are 2×2 bi-fans",
        "Obs MNI = 8  |  93-cluster+hemi exp = 0.87 (9×, p=0.01)\nC. elegans: {S⇄S⇄S}→I (42×) & 5-I bowtie relay (z_v=5.5)",
        nodes=[
            ("C1", 0.32, 0.68, "CN",         "CN\n1"),
            ("C2", 0.68, 0.68, "CN",         "CN\n2"),
            ("D1", 0.14, 0.31, "pre-DN-VNC", "pre-DN\n1"),
            ("D2", 0.38, 0.31, "pre-DN-VNC", "pre-DN\n2"),
            ("D3", 0.62, 0.31, "pre-DN-VNC", "pre-DN\n3"),
            ("D4", 0.86, 0.31, "pre-DN-VNC", "pre-DN\n4"),
        ],
        edges=[
            ("C1", "D1", 0.0), ("C1", "D2", 0.0), ("C1", "D3", 0.0), ("C1", "D4", 0.0),
            ("C2", "D1", 0.0), ("C2", "D2", 0.0), ("C2", "D3", 0.0), ("C2", "D4", 0.0),
        ],
    )

    # --- Panel E (Bottom Left): 3-Tier Null Hierarchy ---
    ax_e = fig.add_subplot(gs_bl[0, 0])
    labels_e = [
        "k=3  PN → (LHN→LHN)",
        "k=4  {2 PN} → (LHN→LHN)",
        "k=4  MBON+PN → (LHN→LHN) [sh]",
        "k=6  {2 sens}→{2 PN}→{2 LHN}+FFL",
        "k=6  {2 CN} → {4 pre-DN-VNC}",
        "k=6  {2 MB-FFN}→{2 MBIN}→{2 MBON}",
        "k=5  PN+MBON→(CN-27→preDN→CN-26)",
    ]
    fold_hemi = [37/29.49, 16/6.11, 6/1.73, 7/0.45, 8/0.04, 9/0.08, 4/0.06]
    fold_cl   = [37/35.05, 16/11.37, 6/2.73, 7/1.77, 8/0.87, 9/0.69, 4/0.18]
    p_cl_txt  = ["p=0.32 (n.s.)", "p=0.05", "p=0.01", "p=0.02", "p=0.01", "p=0.01", "p=0.01"]

    y = np.arange(len(labels_e))
    h = 0.34
    ax_e.barh(y + h/2, fold_hemi, height=h, color="#93C5FD", edgecolor="#2563EB", linewidth=0.8,
              label="+Hemisphere + Type-pair Reciprocal Null")
    ax_e.barh(y - h/2, fold_cl, height=h, color="#0F766E", edgecolor="#115E59", linewidth=0.8,
              label="+93 Winding level_7_cluster + Hemi Reciprocal Null")
    ax_e.axvline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
    ax_e.set_xscale("log")
    ax_e.set_xlim(0.75, 520)
    ax_e.set_yticks(y)
    ax_e.set_yticklabels(labels_e, fontsize=7.6, color="#111827")
    ax_e.invert_yaxis()
    ax_e.set_xlabel("MNI Fold Enrichment (Observed / Null Mean, log scale)", fontsize=8.1, color="#1F2937")
    fig.text(0.025, 0.450,
             "E.  Larval Drosophila Null-Hierarchy Stress Test (k=3 vanishes; k=4–6 survive 93 clusters)",
             fontsize=9.3, fontweight="bold", color="#0F172A", ha="left", va="bottom")
    for i, (fc, pt) in enumerate(zip(fold_cl, p_cl_txt)):
        col = "#9CA3AF" if "n.s." in pt else "#0F766E"
        wt = "normal" if "n.s." in pt else "bold"
        ax_e.text(fc * 1.15, y[i] - h/2, f"{fc:.1f}× ({pt})", va="center", ha="left",
                  fontsize=7.1, fontweight=wt, color=col)
    ax_e.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#D1D5DB")
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.grid(axis="x", linestyle=":", alpha=0.45)

    # --- Panel F (Bottom Right): Biology vs 32 Trained RNNs ---
    ax_f = fig.add_subplot(gs_br[0, 0])
    ax_f.axis("off")
    fig.text(0.545, 0.450,
             "F.  Biological Connectomes vs. 32 Matched Trained RNNs (v0.1.6, Recip Null + Vertical Shard)",
             fontsize=9.3, fontweight="bold", color="#0F172A", ha="left", va="bottom")

    rows = [
        ["System (N, E)", "k=2 Recip", "k=3", "k=4–6 (step=1 / step=2)", "Notes"],
        ["Fly whole >=5 (2952, 14.8k)", "1.70×", "2", "4  /  12  (all closed)", "90–100% L==R homologs"],
        ["Fly whole >=5 (blind k0=4 hemi)", "1.70×", "0*", "102  (12 k=4 bi-fans)", "Stacked 3-layer bi-fans"],
        ["Fly early >=1 (468, 3.1k)", "2.97×", "3", "10  (ALL d_min>=2)", "LN cliques & PN FFLs"],
        ["Fly higher MB >=5 (482, 2.7k)", "0.57×", "0", "0  /  0", "Near-random expansion"],
        ["C. elegans >=3 (279, 745)", "3.60×", "2", "1  /  1  (ALL d_min=2)", "0 dangling riders (vs 30)"],
        ["C. elegans >=1 (279, 2.2k)", "3.26×", "3", "1  /  8  (k=5–6 jumps)", "{S⇄S⇄S}→I & 5-I bowtie"],
        ["24 Standard RNNs (fly & worm)", "0.6–1.6×", "1/24", "0 / 24  (0%)", "worm8102: 220 → 0!"],
        ["4 L1 / Dale RNNs (97.7% acc)", "0.7–1.2×", "0/4", "0 / 4  (0%)", "Zero higher-order motifs"],
        ["4 Spatial (+Dale) RNNs (97.5%)", "2.8–3.1×", "0/4", "0 / 4  (0%)", "Reciprocity ↑, k>=3 still 0"],
    ]

    col_w = [0.35, 0.11, 0.08, 0.22, 0.24]
    col_x = [0.0]
    for w in col_w[:-1]:
        col_x.append(col_x[-1] + w)
    n_rows = len(rows)
    row_h = 0.092
    y_top = 0.96

    for ri, row in enumerate(rows):
        y0 = y_top - (ri + 1) * row_h
        if ri == 0:
            fc = "#1E293B"
            tc = "white"
            fw = "bold"
        elif ri <= 6:
            fc = "#F0FDFA" if ri in (1, 2, 6) else "#F8FAFC"
            tc = "#0F172A"
            fw = "normal"
        else:
            fc = "#FEF2F2" if ri == 7 else "#FFF7ED"
            tc = "#7F1D1D"
            fw = "bold" if ri == 7 else "normal"
        rect = FancyBboxPatch((0.0, y0 + 0.006), 1.0, row_h - 0.012,
                              boxstyle="round,pad=0.0,rounding_size=0.008",
                              facecolor=fc, edgecolor="#E2E8F0" if ri > 0 else "none", linewidth=0.6)
        ax_f.add_patch(rect)
        for ci, cell in enumerate(row):
            align = "left" if ci in (0, 4) else "center"
            tx = col_x[ci] + (0.012 if align == "left" else col_w[ci] / 2.0)
            c_fw = "bold" if (ri > 0 and ci == 3 and ("0 /" in cell or "12" in cell or "102" in cell)) else fw
            ax_f.text(tx, y0 + row_h / 2.0, cell, fontsize=7.0, fontweight=c_fw,
                      color=tc, ha=align, va="center")

    ax_f.text(0.0, 0.01,
              "*Under hemisphere+type-pair reciprocal null, k=3 vanishes (p=0.32), proving true sub-compartment wiring rules start at k=4 (2×2 bi-fans) and stack to k=6.",
              fontsize=6.6, color="#475569", ha="left", va="bottom", style="italic")

    # Footer
    fig.text(
        0.025, 0.016,
        "Code & reproducible checkpoints:  github.com/jutaipal/autoseed_graph (v0.1.6, C/OpenMP)  •  github.com/jutaipal/self-abstracting-networks (branch connectome-extension)  •  Data: Winding et al. (2023) Science; Varshney et al. (2011) PLoS CB",
        fontsize=7.3, color="#64748B", ha="left", va="bottom",
    )

    pdf_path = os.path.join(OUT_DIR, "outreach_summary.pdf")
    png_path = os.path.join(OUT_DIR, "outreach_summary.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {pdf_path} and {png_path}")


if __name__ == "__main__":
    build_figure()
