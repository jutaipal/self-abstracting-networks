"""Generate a clean, 6-slide widescreen (16:9) visual summary deck aimed at a general
biologist (non-neuroscientist): plain language, clear analogies to DNA motifs & gene
regulatory networks, zero unexplained neuroanatomy jargon.

Outputs:
  - connectome_motifs_slides.pdf  (6-page vector slide deck)
  - slides/slide_01.png .. slide_06.png  (high-res PNGs for review / import)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v017_large_circuits"
SLIDES_DIR = os.path.join(OUT_DIR, "slides")
os.makedirs(SLIDES_DIR, exist_ok=True)

# Clean, modern academic palette
BG = "#ffffff"
INK = "#0f172a"
MUTED = "#475569"
LIGHT = "#f8fafc"
BORDER = "#cbd5e1"
BLUE = "#2563eb"
BLUE_SOFT = "#eff6ff"
RED = "#dc2626"
RED_SOFT = "#fef2f2"
AMBER = "#d97706"
AMBER_SOFT = "#fffbeb"
GREEN = "#059669"
GREEN_SOFT = "#ecfdf5"
SLATE = "#64748b"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]


def new_slide(slide_num, total=6, title="", subtitle="", refs=""):
    fig = plt.figure(figsize=(13.333, 7.5), dpi=180)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Top accent bar
    ax.add_patch(Rectangle((0, 8.84), 16, 0.16, facecolor=BLUE, edgecolor="none"))
    if title:
        ax.text(0.65, 8.28, title, fontsize=20.5, fontweight="bold", color=INK, va="center", ha="left")
    if subtitle:
        ax.text(0.65, 7.72, subtitle, fontsize=11.5, color=MUTED, va="center", ha="left")
        ax.plot([0.65, 15.35], [7.38, 7.38], color=BORDER, lw=1.0)

    # Bottom references strip (above thin footer divider)
    if refs:
        ax.text(0.65, 0.78, refs, fontsize=7.3, color=SLATE, va="center", ha="left", linespacing=1.22)

    # Subtle signed footer
    ax.plot([0.65, 15.35], [0.50, 0.50], color="#e2e8f0", lw=0.8)
    ax.text(0.65, 0.25, "Jussi Taipale  ·  autoseed_graph v0.1.7 (github.com/jutaipal/autoseed_graph)  ·  Prepared with Antigravity AI",
            fontsize=8.1, color=SLATE, va="center", ha="left")
    ax.text(15.35, 0.25, f"{slide_num} / {total}", fontsize=8.6, fontweight="bold", color=SLATE, va="center", ha="right")
    return fig, ax


def card(ax, x, y, w, h, fc=LIGHT, ec=BORDER, lw=1.2, rad=0.18, zorder=1):
    box = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.04,rounding_size={rad}",
                         facecolor=fc, edgecolor=ec, lw=lw, zorder=zorder)
    ax.add_patch(box)
    return box


def arrow(ax, x1, y1, x2, y2, color=BLUE, lw=2.2, rad=0.0, ls="-", shrink=14, alpha=0.9, zorder=3):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=7,head_width=4.2",
        shrinkA=shrink, shrinkB=shrink,
        color=color, lw=lw, ls=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(arr)


def node_circle(ax, x, y, r, label, sub="", color=BLUE, fontsize=9.2, subsize=7.3, zorder=5):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="none", alpha=0.13, zorder=zorder - 1))
    ax.add_patch(Circle((x, y), r, facecolor="none", edgecolor=color, lw=2.2, zorder=zorder))
    if sub:
        ax.text(x, y + r * 0.18, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=INK, zorder=zorder + 1)
        ax.text(x, y - r * 0.32, sub, ha="center", va="center", fontsize=subsize, fontweight="bold", color=color, zorder=zorder + 1)
    else:
        ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=INK, zorder=zorder + 1)


def slide_1():
    fig, ax = new_slide(
        1, 6,
        refs="References: Nitta et al. (2015) eLife [Autoseed]; Cook et al. (2019) Nature [C. elegans]; Winding et al. (2023) Science [larval Drosophila];\n"
             "Dorkenwald et al. (2024) & Schlegel et al. (2024) Nature [FlyWire v783]; Eckstein et al. (2024) Cell [neurotransmitters].",
    )
    # Hero title block
    ax.text(0.8, 7.82, "BIOLOGICAL NETWORKS  ·  COMPUTATIONAL DISCOVERY", fontsize=10.5, fontweight="bold", color=BLUE)
    ax.text(0.8, 6.90, "Finding Reusable Circuit Modules\nin Animal Brains — and Testing AI",
            fontsize=29, fontweight="bold", color=INK, va="center", linespacing=1.18)
    ax.text(0.8, 5.66, "Generalising DNA motif discovery (Autoseed) from 1D sequences to whole-brain wiring diagrams",
            fontsize=13.5, color=MUTED, va="center")
    # Author & repo signature line
    ax.text(0.8, 5.14, "Jussi Taipale   ·   github.com/jutaipal/autoseed_graph   ·   github.com/jutaipal/self-abstracting-networks   ·   Dec 2026 (with Antigravity AI)",
            fontsize=9.6, fontweight="bold", color=SLATE, va="center")

    # 3-step visual analogy cards
    # Card 1: DNA
    card(ax, 0.8, 1.35, 4.35, 3.45, fc=BLUE_SOFT, ec="#93c5fd", lw=1.4)
    ax.text(1.05, 4.38, "1. Familiar Idea: DNA Motifs", fontsize=12.5, fontweight="bold", color=BLUE)
    ax.text(1.05, 3.72, "In genomics, short sequence words\n(e.g. TATAAA) repeat because they\nperform a conserved function.", fontsize=10.2, color=INK, va="top", linespacing=1.35)
    # Mini DNA motif visual
    seq_x = 1.15
    for idx, (ch, col) in enumerate([("G", SLATE), ("A", GREEN), ("C", BLUE), ("G", AMBER), ("T", RED), ("G", AMBER), ("A", GREEN), ("C", BLUE)]):
        bx = seq_x + idx * 0.46
        ax.add_patch(FancyBboxPatch((bx, 1.80), 0.38, 0.62, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor="white", edgecolor=col, lw=1.5, zorder=3))
        ax.text(bx + 0.19, 2.11, ch, ha="center", va="center", fontsize=12, fontweight="bold", color=col, zorder=4)
    ax.text(2.97, 1.54, "1D sequence  →  fuzzy motif (PWM)", ha="center", fontsize=9.2, color=MUTED, style="italic")

    arrow(ax, 5.20, 3.05, 5.75, 3.05, color=SLATE, lw=2.5, shrink=2)

    # Card 2: Connectome
    card(ax, 5.80, 1.35, 4.35, 3.45, fc=GREEN_SOFT, ec="#6ee7b7", lw=1.4)
    ax.text(6.05, 4.38, "2. Our Extension: Brain Circuits", fontsize=12.5, fontweight="bold", color=GREEN)
    ax.text(6.05, 3.72, "In a brain wiring map, cells have types\nand +/- connections. Which multi-cell\ncircuits repeat far above chance?", fontsize=10.2, color=INK, va="top", linespacing=1.35)
    # Mini 3-cell circuit diagram
    node_circle(ax, 6.75, 2.30, 0.34, "In", "+", BLUE, fontsize=8.5, subsize=8)
    node_circle(ax, 7.95, 2.60, 0.34, "Brake", "−", RED, fontsize=8.0, subsize=8)
    node_circle(ax, 9.15, 2.05, 0.34, "Out", "+", BLUE, fontsize=8.5, subsize=8)
    arrow(ax, 6.75, 2.30, 9.15, 2.05, color=BLUE, lw=2.0, rad=-0.12, shrink=20)
    arrow(ax, 7.95, 2.60, 6.75, 2.30, color=RED, lw=2.0, rad=0.14, shrink=20)
    arrow(ax, 7.95, 2.60, 9.15, 2.05, color=RED, lw=2.0, rad=-0.14, shrink=20)
    ax.text(7.97, 1.54, "3D wiring map  →  fuzzy circuit (Graph-PWM)", ha="center", fontsize=9.2, color=MUTED, style="italic")

    arrow(ax, 10.20, 3.05, 10.75, 3.05, color=SLATE, lw=2.5, shrink=2)

    # Card 3: Core Questions
    card(ax, 10.80, 1.35, 4.40, 3.45, fc=LIGHT, ec=BORDER, lw=1.4)
    ax.text(11.05, 4.38, "3. What We Tested", fontsize=12.5, fontweight="bold", color=INK)
    bullets = [
        "• Worm (279 neurons) & larval fly\n  (2,952 neurons) whole brains",
        "• Adult fly brain (FlyWire v783:\n  139,248 neurons, 16.8M synapses,\n  excitatory vs. inhibitory signs)",
        "• 32 trained AI neural networks\n  matched in size & wiring density",
    ]
    yy = 3.82
    for b in bullets:
        ax.text(11.05, yy, b, fontsize=9.9, color=INK, va="top", linespacing=1.32)
        yy -= 0.86

    return fig


def slide_2():
    fig, ax = new_slide(
        2, 6,
        title="Why Finding True Circuit Motifs Is Tricky — And How We Solved It",
        subtitle="Three statistical traps that fool standard graph-motif searches, and our solutions in autoseed_graph v0.1.7",
        refs="References: Milo et al. (2002) Science; Maslov & Sneppen (2002) Science; Bringmann & Nijssen (2008) [MNI support]; Nitta et al. (2015) eLife;\n"
             "Toivonen et al. (2020) Genome Res. [Autoseed]; github.com/jutaipal/motifscan & github.com/jutaipal/autoseed_graph (v0.1.7).",
    )

    traps = [
        (
            "Trap 1: Pairwise Echoes",
            RED, RED_SOFT, "#fca5a5",
            "Brain cells form 5–8× more two-way\nloops (A ↔ B) than random graphs.",
            "If the random baseline ignores two-way\npairs, hundreds of larger circuits look\nfalsely enriched just by containing pairs.",
            "Fix: Reciprocal-dyad null",
            "Random rewirings keep every cell's\ntype, brain side, developmental lineage,\nAND its exact count of two-way loops.",
        ),
        (
            "Trap 2: Passive Hitchhikers",
            AMBER, AMBER_SOFT, "#fcd34d",
            "Take any real 3-cell motif and tack on\none random bystander cell (a 'leaf').",
            "Because the 3-cell core is enriched,\nthe 4-cell copy inherits fake significance\n— accounting for 50–90% of naive hits!",
            "Fix: Parent-anchored shard filter",
            "Generalised from DNA 'dangling-base'\nsuppression (motifscan): a bigger circuit\nmust beat what its core predicts.",
        ),
        (
            "Trap 3: The Noise Wall",
            BLUE, BLUE_SOFT, "#93c5fd",
            "A 12-cell circuit has ~30 real wires.\nWith 15% biological variability, the chance\nall 30 stay intact is 0.85³⁰ = 0.8%.",
            "Exact matching shatters large real\ncircuits into 0–1 copies, hiding any\nmodule bigger than ~5 cells.",
            "Fix: Frozen-core fuzzy Graph-PWM",
            "Freeze the core's internal wires, rewire\nthe rest, pool ≥50%-conserved fuzzy\nattachments, and collapse duplicate copies.",
        ),
    ]

    for idx, (hdr, col, soft, ec, p1, p2, fhdr, ftxt) in enumerate(traps):
        x = 0.65 + idx * 4.98
        card(ax, x, 2.52, 4.72, 4.55, fc="white", ec=ec, lw=1.6)
        ax.add_patch(FancyBboxPatch((x, 6.42), 4.72, 0.65, boxstyle="round,pad=0.04,rounding_size=0.16",
                                    facecolor=soft, edgecolor="none", zorder=2))
        ax.text(x + 0.22, 6.74, hdr, fontsize=12.5, fontweight="bold", color=col, va="center", zorder=3)
        ax.text(x + 0.22, 6.14, p1, fontsize=9.8, fontweight="bold", color=INK, va="top", linespacing=1.30)
        ax.text(x + 0.22, 5.06, p2, fontsize=9.5, color=MUTED, va="top", linespacing=1.30)
        ax.plot([x + 0.22, x + 4.50], [3.95, 3.95], color="#e2e8f0", lw=1.0)
        ax.text(x + 0.22, 3.74, fhdr, fontsize=10.5, fontweight="bold", color=GREEN, va="top")
        ax.text(x + 0.22, 3.36, ftxt, fontsize=9.5, color=INK, va="top", linespacing=1.30)

    # Bottom pipeline bar
    card(ax, 0.65, 1.15, 14.70, 1.08, fc=LIGHT, ec=BORDER, lw=1.2)
    steps = [
        ("1. Find clean core", "3–5 cells\n(no hitchhikers)"),
        ("2. Freeze core wires", "Rewire external\nnetwork 99×"),
        ("3. Fuzzy Graph-PWM", "Allow 1 missing wire\n(≥50% conserved)"),
        ("4. Collapse twins", "Log backup copies;\ngrow to new roles"),
        ("5. Stop cleanly", "Strict FWER p≤0.05\n(0 false extensions)"),
    ]
    for i, (st, sd) in enumerate(steps):
        sx = 0.95 + i * 2.92
        ax.text(sx, 1.88, st, fontsize=9.8, fontweight="bold", color=BLUE, va="center")
        ax.text(sx, 1.44, sd, fontsize=8.6, color=MUTED, va="center", linespacing=1.2)
        if i < 4:
            arrow(ax, sx + 2.38, 1.70, sx + 2.78, 1.70, color=SLATE, lw=1.8, shrink=2)
    return fig


def slide_3():
    fig, ax = new_slide(
        3, 6,
        title="Proof It Works: Zero False Positives, Full Recovery Under Noise",
        subtitle="Before trusting any biological discovery, we stress-tested the algorithm on synthetic benchmarks and strict controls",
        refs="References: Winding et al. (2023) Science [93 larval level_7_clusters & exact L/R neuron pairs]; Schlegel et al. (2024) Nature [196 FlyWire\n"
             "hemilineages]; Dorkenwald et al. (2024) Nature; validation suite: autoseed_graph/tests/check_pwm_grow.py & check_independent.py.",
    )

    # Left: Bar chart embedded cleanly (plenty of left margin for y-labels)
    ax_bar = fig.add_axes([0.195, 0.21, 0.365, 0.54])
    cats = [
        "Random network + hubs\n(0 planted extensions)",
        "6 trained AI networks\n(seeded on top triad)",
        "Planted noisy 12-cell\ncircuit (15% missing wires)",
        "Twin-collapse test\n(copies + 2 new roles)",
    ]
    exact_v = [0, 0, 0, 0]
    pwm_v = [0, 0, 8, 2]
    y = np.arange(len(cats))

    ax_bar.barh(y + 0.17, exact_v, height=0.30, color="#94a3b8", edgecolor="#475569", label="Exact matching (shatters under noise)")
    ax_bar.barh(y - 0.17, pwm_v, height=0.30, color=BLUE, edgecolor="#1e3a8a", label="Our fuzzy Graph-PWM (grow_pwm)")

    annots = [
        "0 false additions (exact calibration)",
        "0 / 6 AI networks grew",
        "12 / 12 cells (92% wire cons.)\nExact matching found 0!",
        "Logged twins; found both new roles",
    ]
    for i in range(len(cats)):
        ax_bar.text(pwm_v[i] + 0.25, y[i], annots[i], va="center", ha="left", fontsize=8.3, color=INK, fontweight="bold" if i == 2 else "normal")

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(cats, fontsize=8.8, color=INK)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 17.5)
    ax_bar.set_xticks([0, 2, 4, 6, 8, 10])
    ax_bar.set_xlabel("New Functional Cell Roles Added Beyond Core Seed", fontsize=9.2, fontweight="bold", color=INK)
    ax_bar.grid(axis="x", linestyle=":", alpha=0.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.95)
    ax_bar.set_title("Benchmark Accuracy: Signal Recovery vs. False Positives", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=10)

    # Right: 3 Biological Reality Checks cards
    checks = [
        (
            "1. Left = Right Brain Replication",
            GREEN, GREEN_SOFT, "#6ee7b7",
            "Animal brains are built as two independent mirror halves.\n"
            "Our top discovered circuits appear independently on BOTH\n"
            "left and right sides — up to 91 exact homologous L=R\n"
            "circuits in adult fly and 45 exact L=R pairs in larva.",
        ),
        (
            "2. Survives Developmental Lineage Controls",
            BLUE, BLUE_SOFT, "#93c5fd",
            "Cells born from the same stem cell often wire together.\n"
            "When we restrict random rewirings strictly inside all 93\n"
            "larval cell clusters or 196 adult developmental lineages,\n"
            "our key 5- to 7-cell circuits STILL pass at p = 0.02–0.03.",
        ),
        (
            "3. Zero Dangling-Leaf Leakage",
            AMBER, AMBER_SOFT, "#fcd34d",
            "With no hard degree filter, 100% (26/26) of our single-step\n"
            "biological motifs are genuine closed circuits where every\n"
            "cell connects to at least 2 partners — not passive leaves.",
        ),
    ]
    for i, (t, col, soft, ec, body) in enumerate(checks):
        cy = 5.30 - i * 1.98
        card(ax, 9.35, cy, 5.95, 1.76, fc=soft, ec=ec, lw=1.3)
        ax.text(9.60, cy + 1.46, t, fontsize=11.0, fontweight="bold", color=col, va="center")
        ax.text(9.60, cy + 1.12, body, fontsize=9.1, color=INK, va="top", linespacing=1.30)
    return fig


def slide_4():
    fig, ax = new_slide(
        4, 6,
        title="Animal Brains Are Built From Circuit Modules — Trained AI Networks Are Not",
        subtitle="Direct comparison of whole biological connectomes vs. 32 matched trained recurrent neural networks (RNNs)",
        refs="References: Cook et al. (2019) Nature; Winding et al. (2023) Science; Dorkenwald et al. (2024) Nature; Zador (2019) Nat. Commun.\n"
             "[genomic bottleneck hypothesis]; Song et al. (2016) PLoS Comput. Biol. [Dale's-law RNNs].",
    )

    # Top half: clean comparison chart (panel left) + structured RNN controls (panel right)
    ax_c = fig.add_axes([0.195, 0.29, 0.365, 0.46])
    systems = [
        "AI: Standard RNNs (24)",
        "AI: Sparse+Dale+Spatial (8)",
        "Worm brain (C. elegans)",
        "Larval fly (Drosophila)",
        "Adult fly: Smell + Memory",
        "Adult fly: Compass",
        "Adult fly: 12.5k Central",
    ]
    max_k = [3, 3, 5, 8, 8, 7, 7]
    colors = ["#cbd5e1", "#cbd5e1", "#38bdf8", "#2563eb", "#1d4ed8", "#1e40af", "#059669"]
    yy = np.arange(len(systems))
    ax_c.barh(yy, max_k, height=0.56, color=colors, edgecolor="#334155", lw=0.9)

    labels_r = [
        "0 / 24 ≥4-cell; 0 / 6 grow",
        "0 / 8 ≥4-cell (w/ bio priors)",
        "k = 5 roles (motor/sensory)",
        "k = 7–8 (smell, MB, motor)",
        "k = 7–8 (74L / 74R sym.)",
        "k = 7 (compass attractor)",
        "k = 6–7 (vs 196 lineages!)",
    ]
    for i, (v, txt) in enumerate(zip(max_k, labels_r)):
        tx = 3.75 if i < 2 else v + 0.25
        ax_c.text(tx, yy[i], txt, va="center", ha="left", fontsize=8.1,
                  color=RED if i < 2 else INK, fontweight="bold" if i in (0, 6) else "normal")

    ax_c.axvline(3.5, color=RED, ls="--", lw=1.2, alpha=0.7)
    ax_c.text(3.7, -0.58, "Multi-cell module threshold (k ≥ 4)", fontsize=8.0, color=RED, fontweight="bold")
    ax_c.set_yticks(yy)
    ax_c.set_yticklabels(systems, fontsize=8.8, color=INK)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 17.5)
    ax_c.set_xticks([0, 2, 4, 6, 8, 10])
    ax_c.set_xlabel("Largest Verified Recurring Circuit Size (Distinct Cell Roles)", fontsize=9.1, fontweight="bold", color=INK)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", linestyle=":", alpha=0.45)

    # Right side: Why the contrast matters
    card(ax, 9.25, 4.22, 6.05, 2.86, fc=RED_SOFT, ec="#fca5a5", lw=1.4)
    ax.text(9.50, 6.76, "Even 'Biologically Constrained' AI Lacks Motifs", fontsize=11.5, fontweight="bold", color=RED)
    ax.text(9.50, 6.34,
            "We trained artificial neural networks with:\n"
            "  • L1 sparsity (encouraging few, strong wires)\n"
            "  • Dale's law (strict excitatory vs. inhibitory cells)\n"
            "  • 2D spatial wiring-length penalty (short local wires)\n"
            "  • Spatial + Dale combined\n\n"
            "Result: 0 / 32 AI networks formed recurring ≥4-cell\n"
            "circuit motifs, and 0 / 6 grew past 3 cells under grow_pwm.",
            fontsize=9.3, color=INK, va="top", linespacing=1.34)

    card(ax, 9.25, 1.22, 6.05, 2.72, fc=BLUE_SOFT, ec="#93c5fd", lw=1.4)
    ax.text(9.50, 3.62, "Why Do Real Brains Have Them?", fontsize=11.5, fontweight="bold", color=BLUE)
    ax.text(9.50, 3.20,
            "A fruit fly genome has ~14,000 genes — far too few to\n"
            "specify 16.8 million synapses one by one.\n\n"
            "Evolution solves this via developmental compression:\n"
            "reusing compact, genetically encoded circuit subroutines\n"
            "(filters, pipelines, compasses) across the brain.\n"
            "Gradient descent in AI has no such genome bottleneck.",
            fontsize=9.3, color=INK, va="top", linespacing=1.34)

    # Bottom highlight strip on left
    card(ax, 0.70, 1.22, 8.20, 0.64, fc=LIGHT, ec=BORDER, lw=1.0)
    ax.text(4.80, 1.54, "Takeaway: Standard AI uses distributed, unique weights — not repeated micro-circuits.",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=INK)
    return fig


def slide_5():
    fig, ax = new_slide(
        5, 6,
        title="Three Real Circuits Discovered Blindly in the Adult Fly Brain",
        subtitle="Recovered purely from wiring topology & +/- neurotransmitter sign — zero prior neuroanatomy",
        refs="References: Mangan & Alon (2003) PNAS & Alon (2007) Nat. Rev. Genet. [IFFL]; Bates et al. (2020) Curr. Biol. [olfactory LH]; Turner-Evans\n"
             "et al. (2017) & Hulse et al. (2021) eLife [central-complex ring attractor]; Dorkenwald et al. (2024) & Schlegel et al. (2024) Nature.",
    )

    # Legend pill at top-right (well clear of subtitle!)
    card(ax, 10.65, 7.52, 4.70, 0.44, fc=LIGHT, ec=BORDER, lw=0.9, rad=0.10)
    ax.text(13.00, 7.74, "Blue: Activate (+)    Red: Inhibit (−)    Amber: Modulatory (−)",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=INK)

    # Panel 1: Brain-wide Gain & Noise Filter (#1 motif)
    card(ax, 0.65, 1.22, 4.70, 5.88, fc="white", ec=BORDER, lw=1.4)
    ax.add_patch(FancyBboxPatch((0.65, 6.45), 4.70, 0.65, boxstyle="round,pad=0.04,rounding_size=0.15",
                                facecolor=RED_SOFT, edgecolor="none", zorder=2))
    ax.text(0.88, 6.78, "1. Brain-Wide Gain Control (#1 Hit)", fontsize=11.3, fontweight="bold", color=RED, va="center", zorder=3)
    ax.text(0.88, 6.20, "Incoherent Feed-Forward Loop (3–6 cells)", fontsize=9.6, fontweight="bold", color=INK)
    ax.text(0.88, 5.88, "207 vs. 66 expected (91 exact L=R pairs)\nSurvives all 196 developmental lineages", fontsize=8.7, color=MUTED, va="top")

    # Diagram 1
    node_circle(ax, 2.95, 4.65, 0.42, "Brake", "Inhibit −", RED, fontsize=8.5, subsize=7.0)
    node_circle(ax, 1.65, 3.45, 0.42, "Relay A", "Activate +", BLUE, fontsize=8.3, subsize=7.0)
    node_circle(ax, 4.25, 3.45, 0.42, "Relay B", "Activate +", BLUE, fontsize=8.3, subsize=7.0)
    arrow(ax, 1.65, 3.45, 4.25, 3.45, color=BLUE, lw=2.4, shrink=26)
    arrow(ax, 2.95, 4.65, 1.65, 3.45, color=RED, lw=2.4, shrink=26)
    arrow(ax, 2.95, 4.65, 4.25, 3.45, color=RED, lw=2.4, shrink=26)

    ax.text(0.88, 2.68, "What it computes:", fontsize=9.6, fontweight="bold", color=INK)
    ax.text(0.88, 2.38,
            "Exact neural cousin of the famous\n"
            "gene-regulation pulse/fold-change\n"
            "detector (Alon 2007): damps background\n"
            "noise so the brain reacts to sudden\n"
            "changes without saturating.",
            fontsize=9.1, color=MUTED, va="top", linespacing=1.32)

    # Panel 2: 3-Stage Smell Pipeline (8 roles)
    card(ax, 5.65, 1.22, 4.70, 5.88, fc="white", ec=BORDER, lw=1.4)
    ax.add_patch(FancyBboxPatch((5.65, 6.45), 4.70, 0.65, boxstyle="round,pad=0.04,rounding_size=0.15",
                                facecolor=BLUE_SOFT, edgecolor="none", zorder=2))
    ax.text(5.88, 6.78, "2. 3-Stage Smell Pipeline (8 Roles)", fontsize=11.3, fontweight="bold", color=BLUE, va="center", zorder=3)
    ax.text(5.88, 6.20, "Sensor → Gain Control → Dual Readout", fontsize=9.6, fontweight="bold", color=INK)
    ax.text(5.88, 5.88, "64 neurons; fuzzy 7-role version has exact\n74 Left / 74 Right symmetry (meanP = 0.94)", fontsize=8.7, color=MUTED, va="top")

    # Diagram 2 (clean 3 columns)
    node_circle(ax, 6.38, 4.80, 0.34, "Smell", "Sensor +", BLUE, fontsize=7.6, subsize=6.3)
    node_circle(ax, 6.38, 3.95, 0.34, "Gain 1", "Inhib −", RED, fontsize=7.6, subsize=6.3)
    node_circle(ax, 6.38, 3.10, 0.34, "Gain 2", "Mod −", AMBER, fontsize=7.6, subsize=6.3)
    node_circle(ax, 8.00, 4.35, 0.36, "Relay 1", "ACh +", BLUE, fontsize=7.6, subsize=6.3)
    node_circle(ax, 8.00, 3.50, 0.36, "Relay 2", "ACh +", BLUE, fontsize=7.6, subsize=6.3)
    node_circle(ax, 9.60, 4.80, 0.34, "Out 1", "Inhib −", RED, fontsize=7.6, subsize=6.3)
    node_circle(ax, 9.60, 3.95, 0.34, "Out 2", "Inhib −", RED, fontsize=7.6, subsize=6.3)
    node_circle(ax, 9.60, 3.10, 0.34, "Out 3", "Mod −", AMBER, fontsize=7.6, subsize=6.3)
    for y_r in (4.35, 3.50):
        arrow(ax, 6.38, 4.80, 8.00, y_r, color=BLUE, lw=1.6, shrink=20)
        arrow(ax, 6.38, 3.95, 8.00, y_r, color=RED, lw=1.6, shrink=20)
        arrow(ax, 8.00, y_r, 6.38, 3.10, color=BLUE, lw=1.4, shrink=20)
        for y_o in (4.80, 3.95, 3.10):
            arrow(ax, 8.00, y_r, 9.60, y_o, color=BLUE, lw=1.5, shrink=20)
    arrow(ax, 8.00, 4.35, 8.00, 3.50, color=BLUE, lw=1.5, rad=0.25, shrink=18)
    arrow(ax, 8.00, 3.50, 8.00, 4.35, color=BLUE, lw=1.5, rad=0.25, shrink=18)

    ax.text(5.88, 2.52, "What it computes:", fontsize=9.6, fontweight="bold", color=INK)
    ax.text(5.88, 2.22,
            "Normalises odour concentration at the\n"
            "input (like auto-exposure on a camera),\n"
            "then splits the signal onto fast and slow\n"
            "inhibitory gates for innate smell decisions\n"
            "(conserved from larva to adult!).",
            fontsize=9.1, color=MUTED, va="top", linespacing=1.32)

    # Panel 3: Internal Compass Ring (7 roles)
    card(ax, 10.65, 1.22, 4.70, 5.88, fc="white", ec=BORDER, lw=1.4)
    ax.add_patch(FancyBboxPatch((10.65, 6.45), 4.70, 0.65, boxstyle="round,pad=0.04,rounding_size=0.15",
                                facecolor=GREEN_SOFT, edgecolor="none", zorder=2))
    ax.text(10.88, 6.78, "3. Internal Compass Ring (7 Roles)", fontsize=11.3, fontweight="bold", color=GREEN, va="center", zorder=3)
    ax.text(10.88, 6.20, "Biological 'Gyroscope' (Ring Attractor)", fontsize=9.6, fontweight="bold", color=INK)
    ax.text(10.88, 5.88, "16 conserved wires across 58 neurons\n(meanP = 0.89; exact matching broke at 5)", fontsize=8.7, color=MUTED, va="top")

    # Diagram 3 (Ring around central brake)
    cx0, cy0 = 13.00, 3.98
    node_circle(ax, cx0, cy0, 0.37, "Global", "Brake −", RED, fontsize=7.6, subsize=6.5)
    ring_pts = [
        (cx0 - 1.15, cy0 + 0.65, "Turn L", "+"),
        (cx0,        cy0 + 0.98, "Dir 1",  "+"),
        (cx0 + 1.15, cy0 + 0.65, "Dir 2",  "+"),
        (cx0 + 1.15, cy0 - 0.55, "Turn R", "+"),
        (cx0,        cy0 - 0.92, "Output", "+"),
        (cx0 - 1.15, cy0 - 0.55, "Dir 3",  "+"),
    ]
    for rx, ry, rl, rs in ring_pts:
        node_circle(ax, rx, ry, 0.34, rl, rs, BLUE, fontsize=7.3, subsize=7.0)
        arrow(ax, rx, ry, cx0, cy0, color=BLUE, lw=1.4, shrink=20, alpha=0.65)
    # Ring connections
    for a_i, b_i in [(0, 1), (1, 2), (2, 3), (3, 2), (3, 4), (4, 5), (5, 0), (3, 5)]:
        x1, y1 = ring_pts[a_i][0], ring_pts[a_i][1]
        x2, y2 = ring_pts[b_i][0], ring_pts[b_i][1]
        arrow(ax, x1, y1, x2, y2, color=BLUE, lw=1.6, rad=0.14, shrink=20)

    ax.text(10.88, 2.52, "What it computes:", fontsize=9.6, fontweight="bold", color=INK)
    ax.text(10.88, 2.22,
            "Tracks which way the fly is facing even\n"
            "in total darkness: turning cells shift\n"
            "activity around the ring, while the central\n"
            "inhibitory brake ensures only ONE heading\n"
            "'bump' stays active at a time.",
            fontsize=9.1, color=MUTED, va="top", linespacing=1.32)
    return fig


def slide_6():
    fig, ax = new_slide(
        6, 6,
        title="Big-Picture Takeaway: Brains Use ~6–8-Role Reusable Subroutines",
        subtitle="Removing the exact-matching barrier reveals a natural scale for biological circuit motifs",
        refs="References: Milo et al. (2002) Science; Alon (2007) Nat. Rev. Genet.; Nitta et al. (2015) eLife; Zador (2019) Nat. Commun.; Winding et al.\n"
             "(2023) Science; Dorkenwald et al. (2024) & Schlegel et al. (2024) Nature; Code & data: github.com/jutaipal/autoseed_graph.",
    )

    # Visual scale diagram across the top half
    card(ax, 0.65, 4.35, 14.70, 2.65, fc=LIGHT, ec=BORDER, lw=1.3)
    ax.text(0.95, 6.66, "Scale of Repeated Wiring Patterns Across Biology", fontsize=12.0, fontweight="bold", color=INK)

    zones = [
        (0.95,  3.15, "2–3 cells", "Building blocks", "Two-way loops &\ngain-control triads\n(ubiquitous)", "#dbeafe", BLUE),
        (4.35,  5.10, "5–8 distinct roles\n(~15–40 cells with copies)", "Mesoscale functional modules", "Complete smell pipelines, internal compasses,\nassociative learning & sensory-motor gates.\nNatural biological saturation point!", "#d1fae5", GREEN),
        (9.70,  5.35, "10+ distinct roles", "Unique whole-brain pathways", "Our tool CAN find 12-cell circuits (proved in\nsynthetic noise tests), yet real brains stop at ~8:\nbeyond here, modules wire into one-of-a-kind circuits.", "#f1f5f9", SLATE),
    ]
    for zx, zw, ztop, zmid, zdesc, zfc, zcol in zones:
        card(ax, zx, 4.58, zw, 1.85, fc=zfc, ec=zcol, lw=1.6, rad=0.14)
        ax.text(zx + 0.18, 6.18, ztop, fontsize=10.2, fontweight="bold", color=zcol, va="top")
        ax.text(zx + 0.18, 5.62 if "\n" not in ztop else 5.50, zmid, fontsize=9.8, fontweight="bold", color=INK, va="top")
        ax.text(zx + 0.18, 5.26 if "\n" not in ztop else 5.16, zdesc, fontsize=8.6, color=MUTED, va="top", linespacing=1.28)
    arrow(ax, 4.10, 5.50, 4.34, 5.50, color=SLATE, lw=2.0, shrink=1)
    arrow(ax, 9.45, 5.50, 9.69, 5.50, color=SLATE, lw=2.0, shrink=1)

    # Bottom 3 concise takeaways
    takeaways = [
        ("1. New Open-Source Tool", BLUE,
         "autoseed_graph v0.1.7 brings rigorous,\n"
         "hitchhiker-free, fuzzy Graph-PWM discovery\n"
         "to ANY labelled biological network\n"
         "(connectomes, gene or protein networks)."),
        ("2. Biological Insight", GREEN,
         "Brains are modular at the 5–8-role scale\n"
         "(with backup copies per role), replicated\n"
         "across left/right hemispheres and surviving\n"
         "196-lineage developmental controls."),
        ("3. Next Step for Biology & AI", AMBER,
         "Test whether building AI networks from\n"
         "compressed, reusable 5–8-role primitives\n"
         "improves robustness, data efficiency, and\n"
         "interpretability over flat weight matrices."),
    ]
    for i, (th, tc, tb) in enumerate(takeaways):
        tx = 0.65 + i * 4.98
        card(ax, tx, 1.22, 4.72, 2.78, fc="white", ec=BORDER, lw=1.3)
        ax.add_patch(Rectangle((tx + 0.04, 3.90), 4.64, 0.10, facecolor=tc, edgecolor="none", zorder=3))
        ax.text(tx + 0.24, 3.55, th, fontsize=12.0, fontweight="bold", color=tc, va="center")
        ax.text(tx + 0.24, 3.12, tb, fontsize=9.9, color=INK, va="top", linespacing=1.40)
    return fig


def main():
    builders = [slide_1, slide_2, slide_3, slide_4, slide_5, slide_6]
    pdf_path = os.path.join(OUT_DIR, "connectome_motifs_slides.pdf")
    with PdfPages(pdf_path) as pdf:
        for idx, fn in enumerate(builders, 1):
            fig = fn()
            pdf.savefig(fig)
            png_path = os.path.join(SLIDES_DIR, f"slide_{idx:02d}.png")
            fig.savefig(png_path, dpi=180)
            plt.close(fig)
            print(f"Rendered slide {idx}: {png_path}")
    print(f"Saved 6-slide PDF deck: {pdf_path}")


if __name__ == "__main__":
    main()
