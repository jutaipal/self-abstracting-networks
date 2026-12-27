"""Generate a crisp 1-page publication-style visual summary (PDF + PNG) of the
adult Drosophila FlyWire v783 signed-neurotransmitter motif discoveries."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.gridspec import GridSpec

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v016_flywire"

# Sign-coded neurotransmitter palette: Blue/Teal = ACh (+), Crimson/Orange = GABA (-), Plum = Glu (-/GluCl), Gold = Mod
NT_COLORS = {
    "ACh":  "#0284C7",  # crisp excitatory blue
    "GABA": "#DC2626",  # inhibitory red
    "Glu":  "#7C3AED",  # glutamatergic violet (inhibitory GluCl in fly CNS)
    "Mod":  "#D97706",  # modulatory amber
}


def draw_signed_card(ax, title, subtitle, stats_line, nodes, edges):
    """Draw a signed-neurotransmitter directed circuit card (excitatory arrow vs inhibitory blunt/red)."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_aspect("equal", adjustable="box")

    bg = FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.015,rounding_size=0.03",
                        facecolor="#FAFBFD", edgecolor="#D0D7DE", linewidth=1.1, zorder=0)
    ax.add_patch(bg)
    ax.text(0.05, 0.935, title, fontsize=8.8, fontweight="bold", color="#0F172A", va="top", ha="left")
    ax.text(0.05, 0.860, subtitle, fontsize=7.0, color="#475569", va="top", ha="left")

    node_pos = {nid: (x, y) for nid, x, y, _, _ in nodes}
    node_nt  = {nid: nt for nid, _, _, nt, _ in nodes}
    r_node = 0.088

    for e in edges:
        u, v = e[0], e[1]
        rad = e[2] if len(e) > 2 else 0.0
        x1, y1 = node_pos[u]
        x2, y2 = node_pos[v]
        nt_u = node_nt[u]
        col = NT_COLORS.get(nt_u, "#374151")
        # Excitatory = solid triangle arrow; Inhibitory (GABA/Glu) = T-bar / blunt or dashed/crimson
        if nt_u in ("GABA", "Glu"):
            astyle = "-|>,head_length=4.6,head_width=2.8"
            lw = 1.45
        else:
            astyle = "-|>,head_length=5.2,head_width=3.1"
            lw = 1.45
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle=astyle,
            shrinkA=17, shrinkB=18,
            linewidth=lw,
            color=col,
            alpha=0.88,
            zorder=2,
        )
        ax.add_patch(arr)

    for nid, x, y, nt, lbl in nodes:
        col = NT_COLORS.get(nt, "#6B7280")
        circ = Circle((x, y), r_node, facecolor=col, edgecolor="white", linewidth=1.6, zorder=3)
        ax.add_patch(circ)
        fsize = 5.5 if max(len(line) for line in lbl.split("\n")) >= 7 else 6.3
        ax.text(x, y, lbl, fontsize=fsize, fontweight="bold", color="white",
                ha="center", va="center", linespacing=1.1, zorder=4)

    strip = FancyBboxPatch((0.035, 0.032), 0.93, 0.138, boxstyle="round,pad=0.008,rounding_size=0.02",
                           facecolor="#EEF2F6", edgecolor="none", zorder=1)
    ax.add_patch(strip)
    ax.text(0.50, 0.101, stats_line, fontsize=6.3, color="#1F2937", ha="center", va="center",
            linespacing=1.28, zorder=2)


def build_figure():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(14.4, 9.6), dpi=300)
    fig.patch.set_facecolor("white")

    fig.text(
        0.025, 0.974,
        "Adult Drosophila FlyWire v783: Signed-Neurotransmitter Microcircuits (autoseed_graph v0.1.6)",
        fontsize=15.0, fontweight="bold", color="#0F172A", ha="left", va="top",
    )
    fig.text(
        0.025, 0.938,
        "Dale's-law signed labels (ACh = blue +,  GABA = red −,  Glu = violet −,  Mod = amber)  •  Hemisphere + Dale reciprocal-dyad null  •  Vertical shard  •  Developmental hemilineage stress test",
        fontsize=8.4, color="#475569", ha="left", va="top",
    )

    gs_top = GridSpec(1, 4, figure=fig, left=0.025, right=0.975, top=0.900, bottom=0.495, wspace=0.10)
    gs_bl  = GridSpec(1, 1, figure=fig, left=0.155, right=0.450, top=0.435, bottom=0.095)
    gs_br  = GridSpec(1, 1, figure=fig, left=0.665, right=0.975, top=0.435, bottom=0.095)

    # --- Card A: 12.5k Central Brain #1 k=3 peak (Incoherent GABA FFL) + k=3 AN feedback shoulder ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    draw_signed_card(
        ax_a,
        "A.  Incoherent GABA FFL (12.5k Brain)",
        "#1 k=3 peak  •  12,548 adult central-brain neurons",
        "Obs MNI = 207  |  196-hemilineage exp = 65.9 (3.1×, p=0.02)\n91 exact L==R cell-type homologs (e.g. CB0559/CB0902/SMP545)",
        nodes=[
            ("C", 0.50, 0.70, "GABA", "Cent\nGABA (−)"),
            ("B", 0.25, 0.34, "ACh",  "Cent\nACh (+)"),
            ("A", 0.75, 0.34, "ACh",  "Cent\nACh (+)"),
        ],
        edges=[
            ("C", "B", 0.0), ("C", "A", 0.0), ("B", "A", 0.0),
        ],
    )

    # --- Card B: Adult Olf -> PN <-> PN -> Dual-Inhibitory LHN (GABA + Glu) ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    draw_signed_card(
        ax_b,
        "B.  Olf → PN⇄PN → Dual-Inhib LHN (k=6)",
        "Adult homolog of larval PN→LHN, now NT-resolved",
        "Obs MNI = 11 (k=6: exp=0.00; k=5: 18× vs 68 hemilineages, p=0.02)\nORN_DL1 → {2 DL1_adPN} → {2 LHLN:GABA + 1 LHLN:Glu}",
        nodes=[
            ("F", 0.50, 0.72, "ACh",  "ORN\nACh (+)"),
            ("A", 0.28, 0.49, "ACh",  "adPN\nACh (+)"),
            ("B", 0.72, 0.49, "ACh",  "adPN\nACh (+)"),
            ("C", 0.18, 0.26, "GABA", "LHLN\nGABA"),
            ("D", 0.50, 0.26, "GABA", "LHLN\nGABA"),
            ("E", 0.82, 0.26, "Glu",  "LHLN\nGlu (−)"),
        ],
        edges=[
            ("F", "A", 0.0), ("F", "B", 0.0),
            ("A", "B", 0.16), ("B", "A", 0.16),
            ("A", "C", 0.0), ("A", "D", 0.0), ("A", "E", 0.08),
            ("B", "C", -0.08), ("B", "D", 0.0), ("B", "E", 0.0),
        ],
    )

    # --- Card C: Adult Central Complex 3-NT Compass-to-Steering Circuit (max_step=2) ---
    ax_c = fig.add_subplot(gs_top[0, 2])
    draw_signed_card(
        ax_c,
        "C.  CX 3-NT Compass → Steering (k=5)",
        "Central Complex  •  discovered via max_step=2",
        "Obs MNI = 9  |  hemi+Dale exp = 0.25 (36×, z_v=6.23)\nVisual ER4m (GABA) + Delta7 (Glu) gate EPG → PFL2 (ACh)",
        nodes=[
            ("D", 0.26, 0.72, "GABA", "ER4m\nGABA"),
            ("E", 0.74, 0.72, "GABA", "ER4m\nGABA"),
            ("A", 0.32, 0.45, "ACh",  "EPG\nACh (+)"),
            ("B", 0.76, 0.45, "Glu",  "Delta7\nGlu (−)"),
            ("C", 0.50, 0.25, "ACh",  "PFL2\nACh (+)"),
        ],
        edges=[
            ("D", "E", 0.15), ("E", "D", 0.15),
            ("D", "A", 0.0), ("E", "A", 0.0),
            ("A", "C", 0.0), ("B", "C", 0.0),
        ],
    )

    # --- Card D: Adult CX Fan-Shaped Body 14-Edge E <-> Glu Vector Circuit (max_step=2) ---
    ax_d = fig.add_subplot(gs_top[0, 3])
    draw_signed_card(
        ax_d,
        "D.  CX Vector-Nav E ⇄ Glu Clique (k=5)",
        "14-edge reciprocal ACh⇄Glu circuit (max_step=2)",
        "Obs MNI = 16  |  hemi+Dale exp = 0.27 (59×, z_v=7.25)\nk=3 {hDeltaA⇄FB4Z}: 2.6× vs 31 hemilineages (p=0.02)",
        nodes=[
            ("A", 0.18, 0.68, "ACh", "hDeltaH\n1 (+)"),
            ("B", 0.50, 0.68, "ACh", "hDeltaH\n2 (+)"),
            ("C", 0.82, 0.68, "ACh", "hDeltaH\n3 (+)"),
            ("D", 0.32, 0.30, "Glu", "FB5R/U\n1 (Glu)"),
            ("E", 0.68, 0.30, "Glu", "FB5R/U\n2 (Glu)"),
        ],
        edges=[
            ("A", "B", 0.16), ("B", "A", 0.16),
            ("A", "D", 0.12), ("D", "A", 0.12),
            ("A", "E", 0.10), ("E", "A", 0.10),
            ("B", "D", 0.10), ("D", "B", 0.10),
            ("B", "E", 0.10), ("E", "B", 0.10),
            ("C", "D", 0.10), ("D", "C", 0.10),
            ("C", "E", 0.12), ("E", "C", 0.12),
        ],
    )

    # --- Panel E (Bottom Left): Signed k=2 Reciprocity in 12.5k Adult Central Brain ---
    ax_e = fig.add_subplot(gs_bl[0, 0])
    nt_pairs = [
        "ACh ⇄ Glu  (fast E ⇄ I)",
        "ACh ⇄ GABA  (fast E ⇄ I)",
        "GABA ⇄ Glu  (I ⇄ I)",
        "GABA ⇄ GABA  (I ⇄ I)",
        "ACh ⇄ ACh  (E ⇄ E)",
        "ACh ⇄ Mod  (5HT/OA)",
        "ACh ⇄ DA  (dopamine)",
        "GABA ⇄ Mod  (5HT/OA)",
        "DA ⇄ Mod  (modulatory)",
    ]
    folds_rec = [7.88, 4.95, 4.66, 3.16, 3.02, 1.77, 1.05, 1.03, 1.00]
    obs_rec   = [264, 549, 109, 112, 118, 143, 73, 72, 45]
    bar_cols  = ["#7C3AED", "#DC2626", "#9333EA", "#EF4444", "#0284C7", "#D97706", "#9CA3AF", "#9CA3AF", "#9CA3AF"]
    y = np.arange(len(nt_pairs))
    ax_e.barh(y, folds_rec, height=0.62, color=bar_cols, edgecolor="white", linewidth=0.6, alpha=0.90)
    ax_e.axvline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
    ax_e.set_xlim(0, 10.8)
    ax_e.set_yticks(y)
    ax_e.set_yticklabels(nt_pairs, fontsize=7.6, color="#111827")
    ax_e.invert_yaxis()
    ax_e.set_xlabel("Reciprocity Fold Enrichment vs. Hemisphere + Type-Pair Null", fontsize=8.0, color="#1F2937")
    fig.text(0.025, 0.450,
             "E.  12.5k Central Brain k=2 Reciprocity: Fast E⇄I Loops Dominate; Neuromodulators ≈ 1.0×",
             fontsize=9.1, fontweight="bold", color="#0F172A", ha="left", va="bottom")
    for i, (f, o) in enumerate(zip(folds_rec, obs_rec)):
        ax_e.text(f + 0.14, y[i], f"{f:.2f}× (n={o})", va="center", ha="left", fontsize=7.1,
                  fontweight="bold" if f >= 4.0 else "normal", color="#111827")
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.grid(axis="x", linestyle=":", alpha=0.45)

    # --- Panel F (Bottom Right): Developmental Hemilineage Null Stress Test (Adult FlyWire) ---
    ax_f = fig.add_subplot(gs_br[0, 0])
    hl_labels = [
        "CX k=5  {EPG,PEN_a,b}→EL (lineage-wired!)",
        "CX k=3  {hDeltaA⇄hDeltaA⇄FB4Z:Glu}",
        "12.5k k=3  AN:ACh→Cent:ACh→GABA [sh]",
        "12.5k k=3  Cent:GABA−|(ACh→ACh) IFFL",
        "Olf k=5  {5 DN:ACh} steering hierarchy",
        "Olf k=5  PN→{2 ALLN:GABA ⇄ 2 Mod}",
        "Olf k=5  {2 PN}→{2 LHLN:GABA + Glu}",
        "CX k=4  {3 ER4m:GABA}−|EPG [sh]",
        "CX k=4  {4 ER4d:GABA} ring clique",
    ]
    hl_fold = [8/8.22, 23/8.96, 12/5.20, 207/65.86, 14/1.88, 13/0.82, 11/0.61, 24/0.20, 74/0.18]
    hl_p    = ["p=1.00 (n.s.)", "p=0.02", "p=0.02", "p=0.02", "p=0.02", "p=0.02", "p=0.02", "p=0.02", "p=0.02"]
    y2 = np.arange(len(hl_labels))
    cols2 = ["#9CA3AF" if "n.s." in p else "#0F766E" for p in hl_p]
    ax_f.barh(y2, hl_fold, height=0.62, color=cols2, edgecolor="white", linewidth=0.6, alpha=0.92)
    ax_f.axvline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
    ax_f.set_xscale("log")
    ax_f.set_xlim(0.7, 2500)
    ax_f.set_yticks(y2)
    ax_f.set_yticklabels(hl_labels, fontsize=7.3, color="#111827")
    ax_f.invert_yaxis()
    ax_f.set_xlabel("MNI Fold Enrichment vs. Hemilineage + Hemisphere + Dale Recip Null (log)", fontsize=7.9, color="#1F2937")
    fig.text(0.490, 0.450,
             "F.  Developmental Hemilineage Null Test (31–196 Lineages): Lineage vs. Sub-Lineage Rules",
             fontsize=9.1, fontweight="bold", color="#0F172A", ha="left", va="bottom")
    for i, (fc, pt) in enumerate(zip(hl_fold, hl_p)):
        col = "#9CA3AF" if "n.s." in pt else "#0F766E"
        wt = "normal" if "n.s." in pt else "bold"
        ax_f.text(fc * 1.18, y2[i], f"{fc:.1f}× ({pt})", va="center", ha="left", fontsize=7.0, fontweight=wt, color=col)
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.grid(axis="x", linestyle=":", alpha=0.45)

    fig.text(
        0.025, 0.016,
        "FlyWire v783 (Schlegel et al. 2024; Dorkenwald et al. 2024; Eckstein et al. 2024)  •  autoseed_graph v0.1.6 (github.com/jutaipal/autoseed_graph)  •  Runtime: 17 s (CX), 72 s (Olf/LH/MB/DN), 97 s (12.5k Central Brain)",
        fontsize=7.2, color="#64748B", ha="left", va="bottom",
    )

    pdf_path = os.path.join(OUT_DIR, "flywire_signed_summary.pdf")
    png_path = os.path.join(OUT_DIR, "flywire_signed_summary.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {pdf_path} and {png_path}")


if __name__ == "__main__":
    build_figure()
