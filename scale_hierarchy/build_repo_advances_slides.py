"""Build an executive, human-readable 11-slide 16:9 PDF & Markdown summary of all
`self-abstracting-networks` research directions (one slide per direction), embedding
verified figures, honest limits, references, and signatures.
"""
import os
import textwrap
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle

SAN_ROOT = "/home/agy/.gemini/antigravity-cli/scratch"
OUT_DIR = f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/slides"
os.makedirs(OUT_DIR, exist_ok=True)

# Clean modern scientific palette
NAVY   = "#0f172a"
SLATE  = "#334155"
MUTED  = "#64748b"
TEAL   = "#0f766e"
INDIGO = "#4338ca"
AMBER  = "#b45309"
CRIMSON= "#b91c1c"
BG     = "#f8fafc"
CARD   = "#ffffff"
BORDER = "#e2e8f0"


def new_slide(fig_num, total_slides, badge, title, subtitle, accent=TEAL, footer_ref=""):
    fig = plt.figure(figsize=(13.333, 7.5), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.333); ax.set_ylim(0, 7.5)
    ax.axis("off")

    # Top header bar
    ax.add_patch(Rectangle((0, 6.45), 13.333, 1.05, facecolor=NAVY, edgecolor="none"))
    ax.add_patch(Rectangle((0, 6.40), 13.333, 0.05, facecolor=accent, edgecolor="none"))

    # Badge pill
    ax.add_patch(FancyBboxPatch((0.45, 7.05), 2.55, 0.28, boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=accent, edgecolor="none"))
    ax.text(1.725, 7.19, badge.upper(), color="white", fontsize=8.5, fontweight="bold", ha="center", va="center")

    # Title & subtitle
    ax.text(3.22, 7.17, title, color="white", fontsize=17.5, fontweight="bold", ha="left", va="center")
    ax.text(0.45, 6.68, subtitle, color="#cbd5e1", fontsize=10.8, ha="left", va="center")

    # Slide number
    ax.text(12.90, 7.18, f"{fig_num} / {total_slides}", color="#94a3b8", fontsize=10, fontweight="bold", ha="right", va="center")

    # Footer bar
    ax.add_patch(Rectangle((0, 0), 13.333, 0.42, facecolor="#f1f5f9", edgecolor="none"))
    ax.plot([0, 13.333], [0.42, 0.42], color=BORDER, lw=0.8)
    ax.text(0.45, 0.21, footer_ref, color=MUTED, fontsize=7.2, ha="left", va="center")
    ax.text(12.90, 0.21, "Jussi Taipale & Antigravity  |  self-abstracting-networks  |  Dec 2026",
            color=MUTED, fontsize=7.4, ha="right", va="center")
    return fig, ax


def add_bullets(ax, x, y_top, w_chars, items, accent=TEAL, dy_item=0.11, fs=8.9, line_h=0.182):
    """Draw clean structured bullets: crisp bold lead heading + neatly wrapped body underneath
    so zero text ever overlaps the bottom callout box!"""
    y = y_top
    for lead, body in items:
        ax.add_patch(FancyBboxPatch((x, y - 0.055), 0.095, 0.095, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    facecolor=accent, edgecolor="none"))
        ax.text(x + 0.17, y, lead, color=NAVY, fontsize=fs + 0.6, fontweight="bold", ha="left", va="center")
        y -= (line_h + 0.015)
        for line in textwrap.wrap(body, width=w_chars):
            ax.text(x + 0.17, y, line, color=SLATE, fontsize=fs, ha="left", va="center")
            y -= line_h
        y -= dy_item
    return y


def add_callout(ax, x, y, w, h, title, body, bg="#f0fdfa", border=TEAL, title_col=TEAL, fs=8.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor=bg, edgecolor=border, linewidth=1.2))
    ax.text(x + 0.15, y + h - 0.20, title, color=title_col, fontsize=fs + 0.4, fontweight="bold", ha="left", va="center")
    wrapped = textwrap.wrap(body, width=int(w * 12.6))
    cy = y + h - 0.42
    for line in wrapped:
        ax.text(x + 0.15, cy, line, color=NAVY, fontsize=fs, ha="left", va="center")
        cy -= 0.188


def add_image_card(fig, ax, img_path, x, y, w, h, caption=""):
    """Embed a real verified PNG inside a subtle framed white card preserving aspect ratio."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.10",
                                facecolor=CARD, edgecolor=BORDER, linewidth=1.1))
    im = Image.open(img_path).convert("RGB")
    iw, ih = im.size
    pad_x, pad_top, pad_bot = 0.09, 0.09, (0.30 if caption else 0.09)
    avail_w = w - 2 * pad_x
    avail_h = h - pad_top - pad_bot
    scale = min(avail_w / iw, avail_h / ih)
    dw, dh = iw * scale, ih * scale
    ix = x + pad_x + 0.5 * (avail_w - dw)
    iy = y + pad_bot + 0.5 * (avail_h - dh)

    ax_im = fig.add_axes([ix / 13.333, iy / 7.5, dw / 13.333, dh / 7.5])
    ax_im.imshow(im)
    ax_im.axis("off")
    if caption:
        ax.text(x + w / 2.0, y + 0.14, caption, color=MUTED, fontsize=8.0, style="italic", ha="center", va="center")


def build_slides():
    total = 11
    slides_data = []
    pdf_path = os.path.join(OUT_DIR, "REPO_ADVANCES_SLIDES.pdf")
    png_paths = []

    with PdfPages(pdf_path) as pdf:
        # ======================================================================
        # SLIDE 1: TITLE & MISSION OVERVIEW
        # ======================================================================
        fig = plt.figure(figsize=(13.333, 7.5), facecolor=NAVY)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 13.333); ax.set_ylim(0, 7.5); ax.axis("off")

        ax.add_patch(Rectangle((0, 0), 0.24, 7.5, facecolor=TEAL, edgecolor="none"))
        ax.add_patch(FancyBboxPatch((0.80, 6.22), 4.2, 0.36, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    facecolor="#134e4a", edgecolor=TEAL, lw=1.2))
        ax.text(2.90, 6.40, "RESEARCH SUMMARY  •  9 DIRECTIONS", color="#5eead4", fontsize=9.5, fontweight="bold", ha="center", va="center")

        ax.text(0.80, 5.45, "Self-Abstracting Networks &\nGeneralized Autoseed", color="white", fontsize=34, fontweight="bold", ha="left", va="center", linespacing=1.18)
        ax.text(0.80, 4.18, "From 1D DNA Sequences to Connectomes, Silicon CPUs, Continuous Vision,\nGenerative Art, Algorithms, Depleted Anomalies, Drug Discovery & Lean 4 Proofs",
                color="#cbd5e1", fontsize=13.5, ha="left", va="center", linespacing=1.45)

        # Core principle card
        ax.add_patch(FancyBboxPatch((0.80, 2.30), 11.75, 1.30, boxstyle="round,pad=0.05,rounding_size=0.12",
                                    facecolor="#1e293b", edgecolor="#334155", lw=1.2))
        ax.text(1.10, 3.30, "CORE UNIFYING IDEA", color="#5eead4", fontsize=10, fontweight="bold", ha="left", va="center")
        ax.text(1.10, 2.74, "Instead of memorizing raw inputs with overparameterized black boxes, compare observed structure against an exact\n"
                            "structural null (phase-scrambled, degree-rewired, Markov, or FQW fiber) to extract ONLY statistically falsified\n"
                            "excess patterns (Positive Autoseed) and forbidden depleted holes / negative shoulders (Autoseed-Anomaly).",
                color="#f1f5f9", fontsize=10.8, ha="left", va="center", linespacing=1.38)

        # 4 branch pills
        branches = [
            ("connectome-extension", "Brains, FlyWire & Slopes", "#0ea5e9"),
            ("scale-hierarchy-autoseed", "Vision, Graphs, Video, Chem & Anomalies", TEAL),
            ("origin/art", "18 Zero-NN 300-DPI Prints & EvoFlow", "#a855f7"),
            ("autoseed-math-lean4", "31 Zero-Sorry Lean 4 Theorems", "#f59e0b"),
        ]
        for i, (bname, bdesc, bcol) in enumerate(branches):
            bx = 0.80 + i * 2.98
            ax.add_patch(FancyBboxPatch((bx, 1.15), 2.80, 0.82, boxstyle="round,pad=0.04,rounding_size=0.10",
                                        facecolor="#1e293b", edgecolor=bcol, lw=1.4))
            ax.text(bx + 0.14, 1.72, bname, color=bcol, fontsize=9.2, fontweight="bold", ha="left", va="center", family="monospace")
            ax.text(bx + 0.14, 1.38, bdesc, color="#e2e8f0", fontsize=8.4, ha="left", va="center")

        ax.text(0.80, 0.45, "Signed: Jussi Taipale & Antigravity  •  github.com/jutaipal/self-abstracting-networks  •  December 2026",
                color="#94a3b8", fontsize=9.8, ha="left", va="center")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_01_title.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 2: DIRECTION 1 — BIOLOGICAL CONNECTOMES & PARALLEL-SLOPE DISCOVERY
        # ======================================================================
        fig, ax = new_slide(
            2, total, "Direction 1  •  Connectomes",
            "Biological Connectomes & Parallel-Slope Motif Discovery",
            "Generalising 1D DNA AutoSeed to branching & recurrent neural wiring graphs without greedy subtraction",
            accent="#0284c7",
            footer_ref="Branch: connectome-extension  |  Refs: Nitta et al. (2015); Milo et al. (2002); Winding (2023); FlyWire (2024)",
        )
        add_bullets(ax, 0.45, 6.10, 66, [
            ("Exact C Ownership + Parallel-Slope Squares", "Evaluates all positive-excess subgraphs via local multiplicative squares (pred = b·c/d) and Orbit-Stabilizer flank guards — removing the old 128-candidate cap without building the full motif graph."),
            ("Signed Adult FlyWire & Larval Drosophila", "Discovers independently enriched excitatory/inhibitory motifs (feedforward gates, lateral-inhibition loops, recurrent hubs) across larval Drosophila, adult FlyWire, C. elegans, and trained ANNs."),
            ("Scaling Beyond Small Motifs", "Fuzzy/exact recursive growth extends discovery up to 16+ neuron circuits while keeping strict out-of-sample left/right hemisphere validation."),
            ("Exhaustive Synthetic Validation", "Stress-tested on overlapping common+rare planted circuits, edge dropout, pure nulls, and macOS/Linux CI to guard against catastrophic merging and false extensions."),
        ], accent="#0284c7")
        add_callout(ax, 0.45, 0.58, 5.75, 1.12, "KEY TAKEAWAY",
                    "Non-subtractive multiplicative parallel-slope search recovers genuine rare neural circuits buried on the flank of abundant motifs while maintaining exact finite-sample FWER calibration.",
                    bg="#f0f9ff", border="#0284c7", title_col="#0369a1")
        add_image_card(fig, ax, f"{SAN_ROOT}/san-connectome/connectome/run/v016_flywire/flywire_signed_summary.png",
                       6.45, 0.65, 6.45, 5.45, "Adult FlyWire signed-neurotransmitter motif discovery & validation summary")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_02_connectomes.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 3: DIRECTION 2 — HIERARCHICAL GRAPHS: SILICON CPUs VS. BRAINS
        # ======================================================================
        fig, ax = new_slide(
            3, total, "Direction 2  •  Hierarchy (Track A)",
            "Hierarchical Scale-Invariant Graphs: Brains vs. Silicon CPUs",
            "Recursive Renormalization-Group (RG) motif contraction reveals fundamentally different wiring architectures",
            accent=INDIGO,
            footer_ref="Branch: scale-hierarchy-autoseed (Track A)  |  Data: ISCAS-85 CPUs, Drosophila, C. elegans & RNNs",
        )
        add_bullets(ax, 0.45, 6.10, 66, [
            ("Recursive RG Graph Autoseed", "Iteratively discovers statistically enriched motifs against degree-preserving nulls, contracts non-overlapping instances into typed super-nodes, and re-runs Autoseed at level L+1."),
            ("Silicon CPUs (ISCAS-85 Netlists)", "Exhibit deep, sharp multi-level compositional hierarchy (gates -> half/full adders -> carry-ripple chains in c6288 multiplier), completely absent in degree-matched rewired controls."),
            ("Biological Connectomes", "Show rich Level-1/Level-2 motif diversity (recurrent & parallel motifs) but shallower rigid tree depth than engineered digital logic — reflecting evolutionary fault tolerance and reuse."),
            ("Scientific Consequence", "Demonstrates that Autoseed detects true multi-scale compositional hierarchy in arbitrary directed graphs without knowing gate types or functional labels in advance."),
        ], accent=INDIGO)
        add_callout(ax, 0.45, 0.58, 5.75, 1.12, "KEY TAKEAWAY",
                    "Comparing silicon CPUs against biological brains under the exact same recursive null-falsified operator exposes engineered deep hierarchy vs. biological shallow-broad redundancy.",
                    bg="#eef2ff", border=INDIGO, title_col=INDIGO)
        add_image_card(fig, ax, f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/track_a_results/track_a_cpu_vs_brain.png",
                       6.45, 0.65, 6.45, 5.45, "Track A: Recursive RG hierarchy depth & enrichment across ISCAS-85 CPUs vs. biological connectomes")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_03_cpu_vs_brain.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 4: DIRECTION 3 — CONTINUOUS VISION AUTOSEED & VISUAL FORENSICS
        # ======================================================================
        fig, ax = new_slide(
            4, total, "Direction 3  •  Continuous Vision",
            "Smooth Continuous Vision Autoseed & Visual Forensics",
            "Zero-NN Morlet Wavelet Scattering (MM-MWS-AS), JPEG forensics & zero-homology scaling (Tracks B–N, R)",
            accent=TEAL,
            footer_ref="Branch: scale-hierarchy-autoseed (Tracks B–N, R)  |  Refs: Bruna & Mallat (2013); Oxford-IIIT Pets",
        )
        add_bullets(ax, 0.45, 6.10, 66, [
            ("From Discrete Pixels to Continuous Hyperspheres", "Solved raw-pixel fragility via Riemannian excess-density shoulder ascent inside zero-NN rotation-invariant 2nd-order Morlet Wavelet Scattering (RI-MWS) against 2D FFT phase-scrambled nulls."),
            ("Visual Forensics Caught a Real Confounder (Track N)", "Inspecting generated art spotted potential JPEG artifacts; causal audit ruled out Q-table leakage (AUC 0.49) but caught a hidden j=0 blur cliff (0.81 -> 0.47), cured via de-blocking + codec-matched null."),
            ("Zero-Homology Scaling (N = 100..2,400; 795 Unseen Breeds)", "MM-MWS-AS (17 sup + 380 unsup = 397 params) beats 241k CNN at N=100, halves Sphynx & 90° rotation catastrophic errors at N=2,400, and rescues PGD transfer attacks (0.57 vs 0.00)."),
            ("Orthogonal Gray-Box Helper Lift", "Pairing 241k CNN with low-bandwidth MWS leads N=300..1,200 and cuts N=2,400 clean catastrophic errors nearly in half (4.5% -> 2.7%)."),
        ], accent=TEAL)
        add_callout(ax, 0.45, 0.58, 5.75, 1.12, "HONEST LIMIT DIAGNOSED",
                    "Flat 1-level scattering plateaued at ~0.70 clean AUC vs CNN's 0.84 at N=2,400 — directly motivating Track V's recursive multi-level hierarchy + foreground mask.",
                    bg="#fffbeb", border=AMBER, title_col=AMBER)
        add_image_card(fig, ax, f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/track_n_results/track_n_compression_audit.png",
                       6.45, 0.65, 6.45, 5.45, "Track N: Visual forensics & codec-matched null audit curing j=0 high-frequency fragility")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_04_vision_forensics.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 5: DIRECTION 4 — NULL-SUBTRACTED GENERATIVE ART & EVOFLOW
        # ======================================================================
        fig, ax = new_slide(
            5, total, "Direction 4  •  Generative & Art",
            "Null-Subtracted Excess Art & EvoFlow Feature Diffusion",
            "18 museum-ready 300-DPI prints on origin/art + 27-channel zero-NN Oriented EvoFlow (Tracks M, P–U)",
            accent="#7c3aed",
            footer_ref="Branch: origin/art (18 prints) & Tracks M, P–U  |  Data: Oxford-IIIT, LFW, Flowers, Mona Lisa, Vermeer",
        )
        add_bullets(ax, 0.45, 6.10, 66, [
            ("Pure Mathematical Excess Inversion (Prints 7–16)", "Synthesizes images strictly from random noise with ZERO photographs and ZERO neural weights by inverting null-subtracted opponent scattering: Platonic Excess Cat (unseen CNN P=0.997) & Human (emergent face, P=0.70)."),
            ("Differential Individual & Iconic Portraits", "Using 240 other humans as the statistical null yields recognizable Excess Serena, Koizumi & Rumsfeld (3/3 zero-NN ID; 83.5% vs CNN 61.2%) plus Excess Mona Lisa & Vermeer (71.8x ultramarine turban!)."),
            ("4-Domain Oriented EvoFlow (Prints 17–18)", "Conditional Rectified Flow Matching on 27-ch zero-NN blueprints (20 Autoseed modes + 4 oriented S1 + 3 color) across 2,400 Cats/Dogs/Humans/Flowers achieves D_AI = 0.569 realism & r = 0.934 fidelity."),
            ("Paired Counterfactual Falsifier", "Editing exact blueprint modes with shared noise x_0 (Delete Fur; Graft Outer Flowers) showed MM-MWS-AS suffers 1.8x–2.65x smaller logit shocks than 241k CNN."),
        ], accent="#7c3aed")
        add_callout(ax, 0.45, 0.58, 5.75, 1.12, "CONCEPTUAL CONTRIBUTION",
                    "While visually echoing Portilla–Simoncelli / Bruna–Mallat / Turing patterns, inverting strictly the null-subtracted population surplus defines 'Null-Subtracted Excess Art' — and serves as a visual debugging lens.",
                    bg="#f5f3ff", border="#7c3aed", title_col="#6d28d9")
        # Show Print 11 (Platonic Human) + Print 18 (EvoFlow 4-Domain) side-by-side!
        add_image_card(fig, ax, f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/track_p_results/prints_300dpi/mws_autoseed_print_11_platonic_excess_human_color.png",
                       6.45, 3.45, 3.12, 2.65, "Print 11: Platonic Excess Human (Zero NN)")
        add_image_card(fig, ax, f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/track_p_results/prints_300dpi/mws_autoseed_print_10_platonic_excess_cat_color.png",
                       9.78, 3.45, 3.12, 2.65, "Print 10: Platonic Excess Cat (Zero NN)")
        add_image_card(fig, ax, f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/track_u_results/prints_300dpi/mws_autoseed_print_18_evoflow_4domain_botanical_portraits.png",
                       6.45, 0.65, 6.45, 2.62, "Print 18: 4-Domain Oriented EvoFlow (Mona Lisa, Flower->Cat->Human & Botanical Grafts)")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_05_generative_art_evoflow.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 6: DIRECTION 5 — UNIVERSAL RECURSIVE MULTI-LEVEL + FG_MASK
        # ======================================================================
        fig, ax = new_slide(
            6, total, "Direction 5  •  Universal Recursion",
            "Universal Recursive Autoseed (V1->V4->IT) + Zero-Box FG_MASK",
            "One domain-agnostic unsupervised operator spans 1D streams, 2D vision, continuous graphs & 2D+t video (Tracks V–W)",
            accent=TEAL,
            footer_ref="Branch: scale-hierarchy-autoseed (Tracks V–W)  |  191 sup params vs 241,089 CNN (1,262x lower bandwidth)",
        )
        add_bullets(ax, 0.45, 6.10, 66, [
            ("Gauge-Covariant Recursion + Zero-Box FG_MASK", "Stacks exact SO(2) radial-vs-tangential curvature + circular ring constellations (V2->V4->IT) against tile-shuffled nulls; smoothed V4+IT excess yields an equivariant FG_MASK with zero bounding boxes."),
            ("2D Vision Breakthrough (Hairless Sphynx & Scaling)", "Smashes flat MWS's 0.700 ceiling to 0.757 (RM-Helper beats CNN at N=2,400: 0.847 vs 0.843); beats 241k CNN outright on 100 hairless Sphynx (0.795 vs 0.783, 13x lower cat err: 0.5% vs 6.5%) & 90° rotation (+7.3 pts)!"),
            ("Adaptive White-Box EoT-PGD Resilience", "Under micro-saccade smoothing + instability gate against a 100% adaptive EoT-PGD attacker, cuts catastrophic error 11.7x at eps=0.02 (6.2% vs Smoothed CNN 72.5%)."),
            ("4-Modality Proof With the Exact Same Core", "1D cluttered streams: 0.639 -> 0.924 (87.3% zero-box localization); Continuous Graphs: 1.000 Real Brain vs CPU; 2D+t Video: 0.553 static -> 1.000 (beating 3D-CNN 0.999) + 6.1px 12-frame tracking!"),
        ], accent=TEAL)
        add_callout(ax, 0.45, 0.58, 5.75, 1.12, "HONEST REMAINING GAPS",
                    "At N=2,400 grayscale clean vision, standalone RM+FG (0.757) still trails CNN (0.843), adaptive EoT-PGD still breaks ranking AUC, and calibrated low-bandwidth logits flip more on pasted flower borders.",
                    bg="#fffbeb", border=AMBER, title_col=AMBER)
        add_image_card(fig, ax, f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/track_w_results/track_w_universal_modalities_and_fixes.png",
                       6.45, 0.65, 6.45, 5.45, "Track W: One universal operator across 1D streams, 2D Sphynx, Graphs/Connectomes & 2D+t Video tracking")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_06_universal_recursive.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 7: DIRECTION 6 — AUTOSEED_ALGO & EPISTEMIC MATRIX
        # ======================================================================
        fig, ax = new_slide(
            7, total, "Direction 6  •  Algorithmic Priors",
            "autoseed_algo & the Epistemic Matrix of False Knowns",
            "Dualising Autoseed from data to algorithms (Track O) + formalising Overabstractions in reasoning_helper",
            accent="#0f766e",
            footer_ref="Branches: scale-hierarchy-autoseed (Track O) & reasoning_helper:feat/epistemic-matrix-false-knowns",
        )
        add_bullets(ax, 0.45, 6.10, 66, [
            ("Equivalence + Strict Graph Compression", "FQW semantic quotient collapses 205 operator DAGs -> 139 canonical classes; strict downward graph-MDL gate (Delta L > 0, saving 1,072 bits) rejects 19/19 incompressible n=1 programs."),
            ("FQW Fiber Null & Rarity Priority", "Projecting finite-quotient fibers to longer programs eliminates simplicity-bias distractors; Phase-B rarity scoring prioritizes rare deep compressors over already-exhausted common idioms."),
            ("Zero-Homology Meta-Benchmark (Track O)", "Recovers 3/3 rare deep compressors (66.7% unseen rare recovery at B=2, 56x faster than flat FQW), cuts T2 fog catastrophic error 3x vs frequency priors (4.2% vs 12.5%), with 0% negative transfer."),
            ("4 x 2 Epistemic Matrix (reasoning_helper)", "Extends Rumsfeld's 2x2 matrix with Truth vs. Falsity — spotlighting 1F False Knowns (confident overabstractions) and 2F Tacit False Shortcuts (texture/codec biases) with 5 operational checks."),
        ], accent="#0f766e")
        add_callout(ax, 0.45, 0.58, 5.75, 1.12, "KEY TAKEAWAY",
                    "Treating surviving defensive circuits as a graph corpus lets Autoseed mine rare high-leverage algorithmic priors while soft MDL gating prevents bad priors from causing negative transfer.",
                    bg="#f0fdfa", border=TEAL, title_col=TEAL)
        add_image_card(fig, ax, f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/track_o_results/track_o_autoseed_algo.png",
                       6.45, 0.65, 6.45, 5.45, "Track O: autoseed_algo FQW fiber null, rare compressor recovery & zero-homology fog robustness")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_07_autoseed_algo.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 8: DIRECTION 7 — AUTOSEED-ANOMALY (FORBIDDEN HOLES & NEGATIVE SHOULDERS)
        # ======================================================================
        fig, ax = new_slide(
            8, total, "Direction 7  •  Autoseed-Anomaly",
            "Autoseed-Anomaly: Depleted Anti-Motifs & Negative Shoulders",
            "Finding 'absence where expected' across real E. coli DNA, phages, Drosophila brains & acyclic CPUs (Tracks X–Y)",
            accent=CRIMSON,
            footer_ref="Branch: scale-hierarchy-autoseed (Tracks X–Y)  |  Data: NCBI E. coli K-12, Phages, FlyWire, ISCAS-85",
        )
        add_bullets(ax, 0.45, 6.10, 66, [
            ("Solving Interior Craters Where Standard Detectors Fail", "Mahalanobis (0.02), IsoForest (0.05) & KDE (0.14) are blind to holes inside dense clusters; Autoseed-Anomaly hits 0.999–1.000 on interior craters & flank negative shoulders with 0% pure-null FPR."),
            ("Real E. coli K-12 Discovery (4.64 Mb; 0 FPs on 3 Mb Null)", "Blindly rediscovers VSP CTAG (10.4x) & AvrII CCTAGG (41.2x), PLUS 5 real biological Pure Negative Shoulders (100% OOS replicated!): PstI CTGCAG inside preferred Leu/Gln codons & Pribnow box TATAAT!"),
            ("Practical Utility: Phages, Brains & Acyclic CPU Trojans", "Trained ONLY on E. coli, flags lytic Phage T7 (0.996) & T4 (0.983) while honestly revealing temperate Lambda host mimicry; decodes Drosophila broadcast-hub anti-motifs (10.6x) & wins on strictly acyclic CPU Trojans (0.869)."),
            ("Honest Domain Boundary (Clinical Biopsies)", "On Wisconsin Breast Cancer (n=569), honestly reports 0 benign interior holes (Full 0.947 vs OCSVM 0.970) — confirming classical detectors suffice on unimodal outer-tail morphometry."),
        ], accent=CRIMSON)
        add_callout(ax, 0.45, 0.58, 5.75, 1.12, "KEY TAKEAWAY",
                    "Autoseed-Anomaly excels wherever negative selection or design constraints carve forbidden holes inside dense data (genomes, circuits, connectomes, texture tampering) — and emits explicit mechanistic alerts.",
                    bg="#fef2f2", border=CRIMSON, title_col=CRIMSON)
        add_image_card(fig, ax, f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/track_y_results/track_y_real_world_anomalies.png",
                       6.45, 0.65, 6.45, 5.45, "Track Y: Real E. coli negative shoulders (PstI & TATAAT), phage screening, acyclic CPUs & clinical boundary")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_08_autoseed_anomaly.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 9: DIRECTION 8 — CHEMICAL AUTOSEED (DRUG DISCOVERY)
        # ======================================================================
        fig, ax = new_slide(
            9, total, "Direction 8  •  Drug Discovery",
            "Positive & Negative Chemical Autoseed in Medicinal Chemistry",
            "FDA-approved drugs (1,248) vs. failed clinical trials (101) vs. size-matched NCI library (40.4k) & NIH Tox21 (Track Z)",
            accent="#059669",
            footer_ref="Branch: scale-hierarchy-autoseed (Track Z)  |  Refs: MoleculeNet ClinTox/HIV/Tox21; QED; Brenk; PAINS",
        )
        add_bullets(ax, 0.45, 6.10, 66, [
            ("Size-Matched Exact Morgan Subgraph Discovery (0 Null FPs)", "Heavy-atom stratified nulls (R=29, FWER<=0.05) yield 0 false discoveries on pure null, finding 25 enriched drug scaffolds (steroid enones 15.7x, iodinated aromatics 7.1x) and 41 depleted anti-motifs."),
            ("Blindly Rediscovers Classic Toxicophores — Without Static Bias", "Rediscovers thioureas (39.1x depleted), imines (40.5x), sulfenates (38.5x), thiocarbonyls (14.0x) & aryl-vinyls (12.4x) — while separating FDA-tolerated steroid enones that static PAINS+BRENK blindly flag (68.7%)!"),
            ("Screening-Library Drug-Likeness Triage (0.766 AUC)", "One-class ECFP4 ML collapses below chance (0.25–0.32) due to drug diversity; interpretable Chemical Autoseed hits 0.766 (AS-Neg 0.726), beating PAINS+BRENK (0.626) by +14 pts and QED (0.554) by +21 pts."),
            ("Zero-Shot Clinical Failure & Tox21 (Honest Ceiling)", "Strictly zero-shot (zero failed drugs seen), beats PAINS+BRENK & one-class ML on ClinTox failure (0.565 vs 0.531) and beats QED & ML on Tox21 (0.548), while noting supervised ceiling (0.813) reflects target-specific pharmacology."),
        ], accent="#059669")
        add_callout(ax, 0.45, 0.58, 5.75, 1.12, "HONEST CONFOUNDER CATCH",
                    "Inspecting top depleted SMILES immediately exposed HIV-library ribose-nucleoside bias (45x) alongside true toxicophores — demonstrating why interpretable substructure lists beat black-box scores.",
                    bg="#ecfdf5", border="#059669", title_col="#047857")
        add_image_card(fig, ax, f"{SAN_ROOT}/san-scale-hierarchy/scale_hierarchy/track_z_results/track_z_chemical_autoseed.png",
                       6.45, 0.65, 6.45, 5.45, "Track Z: Enriched drug scaffolds, avoided toxicophores, PAINS+BRENK comparison & zero-shot toxicity")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_09_chemical_autoseed.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 10: DIRECTION 9 — MATHEMATICAL FOUNDATIONS & LEAN 4 PROOFS
        # ======================================================================
        fig, ax = new_slide(
            10, total, "Direction 9  •  Lean 4 Theory",
            "Mathematical Foundations & Zero-sorry Lean 4 Formalisation",
            "31 formally verified theorems in Lean 4.16 + Mathlib constraining algorithm design (0 sorry, 0 admit, 0 custom axioms)",
            accent=AMBER,
            footer_ref="Branch: autoseed-math-lean4  |  Refs: Lindeberg (1998); Chaudhuri & Marron (1999); Genovese et al. (2014)",
        )
        add_bullets(ax, 0.45, 6.10, 66, [
            ("Refuting Naive (S, D) Shoulders & Explaining slope_search.py", "Completes 3-point (S, D) to an exact 7-way partition, then formally proves a pure Gaussian triggers both posShoulder & negShoulder and every exponential skirt triggers negShoulder — resolved by Autoseed's multiplicative square (exact 0)."),
            ("Sharp C¹'¹ Identifiability & Mechanism Ambiguity", "Proves |D_{h1,h2}(b+eta)| <= K·h1·h2/2 + 2·eps under weakest K-Lipschitz b' (exact sharpness witness), sharp impossibility below K·h² + 4·eps, and proves local curvature alone cannot tell center spikes from neighbor craters."),
            ("Irregular Grids, 2D Saddles & Recursive Pooling Loss", "Proves naive non-uniform midpoint leaks slope a(h1-h2)/2, isotropic Laplacians miss 2D saddles (u²-v²), and stride-m mean pooling provably erases detectable features (motivating FG_MASK / max pooling)."),
            ("Exact Finite-Sample Adaptive FWER Calibration", "Proves #{p_i <= alpha}/(R+1) <= alpha under arbitrary ties & adaptive search, necessity of R >= ceil(1/alpha)-1, and that silent fallback promotion forces pure-null FWER = 100%."),
        ], accent=AMBER)
        add_callout(ax, 0.45, 0.58, 5.75, 1.12, "FORMAL AUDIT STATUS",
                    "Compiled with Lean 4.16.0 + Mathlib v4.16.0; VerifyAxioms.lean confirms all 31 theorems depend only on [propext, Classical.choice, Quot.sound], backed by 50k C¹'¹ & 5k FWER falsification trials.",
                    bg="#fffbeb", border=AMBER, title_col=AMBER)
        add_image_card(fig, ax, f"{SAN_ROOT}/san-lean4-theory/lean4_autoseed/theory_verification_figure.png",
                       6.45, 0.65, 6.45, 5.45, "AutoseedTheory (Lean 4): Numerical verification of counterexamples, sharp phase boundary & adaptive FWER")
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_10_lean4_theory.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

        # ======================================================================
        # SLIDE 11: GRAND SYNTHESIS, HONEST LIMITS & REFERENCES
        # ======================================================================
        fig, ax = new_slide(
            11, total, "Synthesis & Outlook",
            "One Unified Functor, Honest Boundaries & Next Horizons",
            "A formally grounded theory of detectable structure — including features defined by the unexpected absence of observations",
            accent=TEAL,
            footer_ref="All code, checkpoints, Lean 4 proofs & figures preserved across isolated research branches",
        )
        # Top unified banner
        ax.add_patch(FancyBboxPatch((0.45, 5.32), 12.45, 0.84, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor="#f0fdfa", edgecolor=TEAL, lw=1.4))
        ax.text(6.67, 5.91, "Universal Recursive Autoseed Functor (Positive & Negative Dual)", color=TEAL, fontsize=11.2, fontweight="bold", ha="center", va="center")
        ax.text(6.67, 5.56, "A_l : (Field F^(l) on (Omega_l, G_l), Structural Null N_l)  -->  (Excess Modes M^(+) U Depleted Holes M^(-), F^(l+1), Zero-Box FG_MASK)",
                color=NAVY, fontsize=8.5, ha="center", va="center", family="monospace")

        # 3 clean summary columns
        cols_info = [
            ("WHERE AUTOSEED WINS CLEARLY", TEAL, "#f0fdfa", [
                "• Discrete & graph hierarchies (Connectomes, CPUs, 1D DNA, Molecules)",
                "• Forbidden-hole & negative-shoulder discovery (0% pure-null FPR)",
                "• Extreme OOD & catastrophic error (Sphynx 0.795, Fog 10x lower, EoT 11.7x lower)",
                "• Interpretable screening (E. coli -> Phages 0.996; FDA vs NCI 0.766)",
                "• Low-N generalization & orthogonal Gray-Box Helper lift up to N=2,400",
            ]),
            ("HONEST LIMITS & OPEN PROBLEMS", AMBER, "#fffbeb", [
                "• Large-N clean grayscale vision: standalone RM (0.757) < CNN (0.843)",
                "• Adaptive white-box PGD still degrades ranking AUC (protects Cat85 only)",
                "• Outer-tail unimodal tabular data (breast biopsies): classical ML suffices",
                "• Clinical off-target toxicity needs target-level data beyond generic alerts",
                "• Open math: probabilistic minimax rates for d-dim interior craters",
            ]),
            ("NEXT HIGH-VALUE STEPS", INDIGO, "#eef2ff", [
                "• Scale Chemical Autoseed to ChEMBL / ZINC20 (10k+ drugs -> MMP shoulders)",
                "• Test E. coli/human promoter negative shoulders & experimental mutagenesis",
                "• Submit Lean 4 AutoseedTheory + manuscript outline for external review",
                "• Apply RecursiveAutoseedGraph to GRNs & spatial transcriptomics",
                "• Combine FG_MASK + top-down masking inside LSE for cluttered vision",
            ]),
        ]
        for idx, (ctitle, ccol, cbg, clines) in enumerate(cols_info):
            cx = 0.45 + idx * 4.22
            ax.add_patch(FancyBboxPatch((cx, 2.22), 4.00, 2.92, boxstyle="round,pad=0.04,rounding_size=0.10",
                                        facecolor=cbg, edgecolor=ccol, lw=1.2))
            ax.text(cx + 0.16, 4.90, ctitle, color=ccol, fontsize=9.6, fontweight="bold", ha="left", va="center")
            cy = 4.54
            for ln in clines:
                for wl in textwrap.wrap(ln, width=42):
                    ax.text(cx + 0.16, cy, wl, color=NAVY, fontsize=8.6, ha="left", va="center")
                    cy -= 0.195
                cy -= 0.06

        # Key references box at bottom
        ax.add_patch(FancyBboxPatch((0.45, 0.58), 12.45, 1.44, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor=CARD, edgecolor=BORDER, lw=1.1))
        ax.text(0.65, 1.82, "SELECTED REFERENCES", color=NAVY, fontsize=9.2, fontweight="bold", ha="left", va="center")
        refs = (
            "[1] Nitta, Jolma, Ukkonen, Taipale et al. (2015) Conservation of transcription factor binding specificities across 600 million years of bilateria evolution, eLife 4:e04837 (Autoseed).   "
            "[2] Milo, Shen-Orr, Alon et al. (2002) Network Motifs: Simple Building Blocks of Complex Networks, Science 298:824.   "
            "[3] Bruna & Mallat (2013) Invariant Scattering Convolution Networks, IEEE TPAMI 35:1872.   "
            "[4] Lindeberg (1998) Feature Detection with Automatic Scale Selection, IJCV 30:79.   "
            "[5] Chaudhuri & Marron (1999) SiZer for Exploration of Structures in Curves, JASA 94:807; Genovese et al. (2014) Nonparametric Ridge Estimation, Ann. Stat. 42:1511.   "
            "[6] Hampikian & Andersen (2007) Absent Sequences: Nullomers and Primes, PSB; Brenk et al. (2008) ChemMedChem 3:435; Baell & Holloway (2010) PAINS, J. Med. Chem. 53:2719; Wu et al. (2018) MoleculeNet, Chem. Sci."
        )
        cy = 1.56
        for rl in textwrap.wrap(refs, width=148):
            ax.text(0.65, cy, rl, color=SLATE, fontsize=7.6, ha="left", va="center")
            cy -= 0.19
        pdf.savefig(fig, dpi=180); p = f"{OUT_DIR}/slide_11_synthesis.png"; fig.savefig(p, dpi=150); png_paths.append(p); plt.close(fig)

    print(f"Built 11-slide deck -> {pdf_path} ({len(png_paths)} PNG previews)", flush=True)


if __name__ == "__main__":
    build_slides()
