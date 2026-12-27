"""Generate publication-grade 1-page visual summary (large_circuits_summary.pdf / .png)
for autoseed_graph v0.1.7 fuzzy Graph-PWM large-circuit discovery across synthetic validation,
matched trained RNNs, larval Drosophila, and adult FlyWire v783 signed connectomes."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/connectome/run/v017_large_circuits"

NT_COLORS = {
    "ACh": "#2b6cb0",   # excitatory blue
    "GABA": "#c53030",  # inhibitory red
    "Glu": "#d97706",   # inhibitory/modulatory amber
    "Mod": "#7c3aed",   # purple
    "other": "#4a5568",
}


def draw_circuit(ax, nodes, edges_with_p, title, subtitle=""):
    """Clean circuit schematic with colored neurotransmitter nodes and edge-probability thickness."""
    ax.set_aspect("equal")
    ax.axis("off")
    # Nodes: list of (x, y, short_label, sublabel, nt)
    R = 0.27
    # Draw edges first
    for i, j, p in edges_with_p:
        x1, y1 = nodes[i][0], nodes[i][1]
        x2, y2 = nodes[j][0], nodes[j][1]
        nt_src = nodes[i][4]
        col = NT_COLORS.get(nt_src, NT_COLORS["other"])
        # Check if reciprocal edge exists
        has_rev = any(a == j and b == i for a, b, _ in edges_with_p)
        rad = 0.22 if has_rev else 0.08
        lw = 1.0 + 1.8 * p
        alpha = 0.40 + 0.55 * p
        ls = "-" if p >= 0.85 else "--"
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            shrinkA=17, shrinkB=17,
            color=col, lw=lw, ls=ls, alpha=alpha, zorder=2,
        )
        ax.add_patch(arr)

    # Draw nodes
    for x, y, lbl, sub, nt in nodes:
        col = NT_COLORS.get(nt, NT_COLORS["other"])
        c = Circle((x, y), R, facecolor="white", edgecolor=col, lw=2.2, zorder=4)
        ax.add_patch(c)
        c_fill = Circle((x, y), R, facecolor=col, edgecolor="none", alpha=0.14, zorder=3)
        ax.add_patch(c_fill)
        ax.text(x, y + 0.03, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1a202c", zorder=5)
        if sub:
            ax.text(x, y - 0.13, sub, ha="center", va="center", fontsize=6.0, color=col, fontweight="bold", zorder=5)

    xs = [n[0] for n in nodes]
    ys = [n[1] for n in nodes]
    ax.set_xlim(min(xs) - 0.65, max(xs) + 0.65)
    ax.set_ylim(min(ys) - 0.62, max(ys) + 0.72)
    ax.set_title(title, fontsize=9.8, fontweight="bold", color="#1a202c", pad=20)
    if subtitle:
        ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.3, color="#4a5568")


def main():
    cx_data = json.load(open(os.path.join(OUT_DIR, "flywire_cx_pwm_large.json")))
    olf_data = json.load(open(os.path.join(OUT_DIR, "flywire_olf_pwm_large.json")))
    cb_data = json.load(open(os.path.join(OUT_DIR, "flywire_cb_pwm_large.json")))
    larva_data = json.load(open(os.path.join(OUT_DIR, "larva_pwm_large.json")))
    worm_data = json.load(open(os.path.join(OUT_DIR, "worm_rnn_pwm_large.json")))

    cx_compass = next(r for r in cx_data if r["tag"] == "fw_cx_ach_colgaba" and r["null_tier"] == "hemi_dale" and r["fuzzy_mismatches"] == 1)
    olf_pipe = next(r for r in olf_data if r["tag"] == "fw_olf_alpn_lhln_dual" and r["null_tier"] == "hemi_dale" and r["fuzzy_mismatches"] == 0)
    cb_an = next(r for r in cb_data if r["tag"] == "fw_cb_an_negfb" and r["null_tier"] == "hemilineage_dale")
    cb_gaba = next(r for r in cb_data if r["tag"] == "fw_cb_gaba_ffl" and r["null_tier"] == "hemi_dale")

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    fig = plt.figure(figsize=(13.5, 9.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Title banner
    fig.suptitle(
        "Breaking the k(k−1) Fragmentation Wall: Frozen-Core Fuzzy Graph-PWM Discovery of Large (k = 6–12) Circuits",
        fontsize=12.8, fontweight="bold", color="#1a202c", y=0.975,
    )
    fig.text(
        0.5, 0.946,
        "autoseed_graph v0.1.7 grow_pwm  |  Exact frozen-core reciprocal-dyad & developmental-lineage nulls  |  Majority-consensus PWM edge conservation",
        ha="center", va="center", fontsize=8.6, color="#4a5568",
    )

    gs = fig.add_gridspec(2, 2, left=0.055, right=0.965, top=0.872, bottom=0.070, wspace=0.22, hspace=0.35)

    # ---- Panel A: Benchmark & Biological Size Landscape ----
    axA = fig.add_subplot(gs[0, 0])
    labels_a = [
        "Pure null + hubs\n(k0=4, synthetic)",
        "6 Trained RNNs\n(k0=3, top triad)",
        "Planted noisy k=12\n(15% edge dropout)",
        "C. elegans\n(motor/interneuron)",
        "Larval Drosophila\n(Sens-PN-LHN / MB)",
        "FlyWire Olf+LH\n(3-stage pipeline)",
        "FlyWire CX\n(compass attractor)",
        "FlyWire 12.5k CB\n(196 hemilineages)",
    ]
    exact_vals = [0, 0, 0, 5, 8, 8, 5, 5]     # max k reached by exact (or 0 extensions -> bar shows k_final - k0 or k_final)
    # Show max circuit size k_final (and extensions Δk annotated!)
    # Better: show Δk = k_final - k0 (extensions recovered!) for exact vs grow_pwm fuzzy/frozen-core!
    # Wait: exact fm.grow on noisy 12-node gave 0; grow_pwm recovered +8 roles (k=4->12).
    # Let's plot k_final reached (with k0 baseline hatch!) so absolute circuit sizes (k=6..12) are crystal clear!
    k0_vals = np.array([4, 3, 4, 3, 4, 5, 4, 4])
    k_exact = np.array([4, 3, 4, 5, 8, 8, 5, 5])  # exact fm.grow / m=0 (for noisy 12-node exact failed at k=4)
    k_pwm = np.array([4, 3, 12, 5, 8, 8, 7, 7])   # max clean grow_pwm circuit size (strict hemilineage for CB = k=7)
    y = np.arange(len(labels_a))
    h = 0.34

    bars_e = axA.barh(y + h/2, k_exact - k0_vals, left=k0_vals, height=h, color="#94a3b8", edgecolor="#475569", lw=0.8, label="Exact isomorphism / m=0")
    bars_p = axA.barh(y - h/2, k_pwm - k0_vals, left=k0_vals, height=h, color="#2563eb", edgecolor="#1e3a8a", lw=0.8, label="Frozen-core grow_pwm (v0.1.7)")
    # Draw k0 anchor markers
    axA.scatter(k0_vals, y, color="#1a202c", s=26, zorder=5, label="Core seed size k0")

    notes_a = [
        "0 false ext.",
        "0/6 RNNs ext.",
        "12/12 roles (meanP=0.92)",
        "k=5 (11 edges)",
        "k=8 exact / k=7 fuzzy (6 L=R)",
        "k=8 exact / k=7 fuzzy (74L/74R)",
        "k=7 (16 edges, meanP=0.89)",
        "k=7 vs 196 HLs; k=6 (14 L=R)",
    ]
    for i in range(len(labels_a)):
        xv = max(k_exact[i], k_pwm[i]) + 0.25
        axA.text(xv, y[i], notes_a[i], va="center", ha="left", fontsize=6.9, color="#1e293b", fontweight="normal")

    axA.set_yticks(y)
    axA.set_yticklabels(labels_a, fontsize=7.6)
    axA.invert_yaxis()
    axA.set_xlim(0, 18.8)
    axA.set_xlabel("Circuit Size k (Distinct Functional Roles; Twins Collapsed)", fontsize=8.3, fontweight="bold")
    axA.set_title("A. Calibration & Circuit Size Recovery Across Benchmarks and Connectomes", fontsize=9.8, fontweight="bold", loc="left", pad=20)
    axA.grid(axis="x", linestyle=":", alpha=0.45)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.95)

    # ---- Panel B: Adult FlyWire Central Complex Compass Ring Attractor (k=7) ----
    axB = fig.add_subplot(gs[0, 1])
    # Extract actual consensus edges & PWM probabilities from cx_compass!
    adj_cx = np.array(cx_compass["consensus_adj"])
    pwm_cx = np.array(cx_compass["pwm_edge_prob"])
    # Roles: 0=PEN1, 1=EPG1, 2=EPG2, 3=EL:GABA, 4=PEN2, 5=EPG3, 6=PEG/EPG
    cx_nodes = [
        (-1.45,  0.75, "PEN1", "ACh", "ACh"),      # R0
        (-0.30,  0.90, "EPG₁", "ACh", "ACh"),      # R1
        ( 0.85,  0.75, "EPG₂", "ACh", "ACh"),      # R2
        ( 0.00, -0.05, "EL",   "GABA", "GABA"),    # R3 (central global inhibition!)
        ( 1.25, -0.45, "PEN2", "ACh", "ACh"),      # R4
        (-1.25, -0.45, "EPG₃", "ACh", "ACh"),      # R5
        ( 0.00, -1.05, "PEG",  "ACh", "ACh"),      # R6
    ]
    cx_edges = [(i, j, float(pwm_cx[i, j])) for i in range(7) for j in range(7) if adj_cx[i, j]]
    draw_circuit(
        axB, cx_nodes, cx_edges,
        "B. Adult Central Complex: 7-Role Head-Direction Ring Attractor",
        f"k=4→7 (16 consensus edges, MNI=9, 58 neurons, meanP={cx_compass['mean_consensus_edge_prob']:.3f}, minP={cx_compass['min_consensus_edge_prob']:.2f})",
    )
    # Mini legend for edge style
    axB.text(0.01, -0.04, "Solid: P≥0.85   Dashed: 0.50≤P<0.85   Blue: ACh (+)   Red: GABA (−)   Amber: Glu (−)",
             transform=axB.transAxes, fontsize=6.5, color="#4a5568")

    # ---- Panel C: Adult FlyWire 3-Stage Olfactory Pipeline (k=8) ----
    axC = fig.add_subplot(gs[1, 0])
    adj_o = np.array(olf_pipe["consensus_adj"])
    pwm_o = np.array(olf_pipe["pwm_edge_prob"])
    # Roles: 0=adPN1, 1=adPN2, 2=LHLN:GABA1, 3=LHLN:GABA2, 4=LHLN:Glu, 5=ORN, 6=ALLN:GABA, 7=ALLN:Glu
    olf_nodes = [
        (-0.20,  0.55, "adPN₁", "ACh", "ACh"),      # R0
        (-0.20, -0.55, "adPN₂", "ACh", "ACh"),      # R1
        ( 1.45,  0.80, "LHLN₁", "GABA", "GABA"),    # R2
        ( 1.45,  0.00, "LHLN₂", "GABA", "GABA"),    # R3
        ( 1.45, -0.80, "LHLN₃", "Glu", "Glu"),      # R4
        (-1.65,  0.75, "ORN",   "ACh", "ACh"),      # R5
        (-1.65,  0.00, "ALLN₁", "GABA", "GABA"),    # R6
        (-1.65, -0.75, "ALLN₂", "Glu", "Glu"),      # R7
    ]
    olf_edges = [(i, j, float(pwm_o[i, j])) for i in range(8) for j in range(8) if adj_o[i, j]]
    draw_circuit(
        axC, olf_nodes, olf_edges,
        "C. Adult Olf+LH: 8-Role 3-Stage Olfactory Gain & Dual-Inhibition Pipeline",
        f"k=5→8 (14 exact edges, MNI=7, 64 neurons; fuzzy k=7: MNI=11, 74L/74R, meanP=0.937)",
    )
    axC.text(-1.65, 1.23, "Stage 1: Sensory + AL Gain", ha="center", fontsize=7.0, fontweight="bold", color="#475569")
    axC.text(-0.20, 1.23, "Stage 2: PN Relay", ha="center", fontsize=7.0, fontweight="bold", color="#475569")
    axC.text( 1.45, 1.23, "Stage 3: LH Dual Inh.", ha="center", fontsize=7.0, fontweight="bold", color="#475569")

    # ---- Panel D: Adult 12.5k Central Brain Sub-Lineage Circuits (Surviving 196 Hemilineages!) ----
    axD = fig.add_subplot(gs[1, 1])
    adj_an = np.array(cb_an["consensus_adj"])
    pwm_an = np.array(cb_an["pwm_edge_prob"])
    # Roles: 0=AN:ACh, 1=Cent:ACh(AVLP315), 2=Cent:GABA(AVLP080), 3=Cent:ACh(AVLP370b), 4=Cent:GABA(PVLP019), 5=Cent:ACh(PVLP135)
    an_nodes = [
        (-1.55,  0.05, "AN",      "ACh",  "ACh"),    # R0
        (-0.35,  0.70, "AVLP₁",   "ACh",  "ACh"),    # R1
        (-0.35, -0.65, "AVLP₂",   "GABA", "GABA"),   # R2
        ( 0.85,  0.80, "AVLP₃",   "ACh",  "ACh"),    # R3
        ( 0.85,  0.00, "PVLP₁",   "GABA", "GABA"),   # R4
        ( 0.85, -0.80, "PVLP₂",   "ACh",  "ACh"),    # R5
    ]
    an_edges = [(i, j, float(pwm_an[i, j])) for i in range(6) for j in range(6) if adj_an[i, j]]
    draw_circuit(
        axD, an_nodes, an_edges,
        "D. 12.5k Central Brain: 6-Role Ascending E–I Gate (Survives 196 Hemilineages)",
        f"k=3→6 (12 edges, MNI=8, 61 neurons, meanP={cb_an['mean_consensus_edge_prob']:.3f}, p=0.03 vs 196 HLs)",
    )
    axD.text(
        0.5, -0.07,
        "Also in 12.5k CB: GABA-FFL → k=6 (MNI=24, 14 exact L=R) & 3-NT ACh+GABA+Glu → k=7 (133 neurons, p=0.03 vs 196 HLs)",
        transform=axD.transAxes, ha="center", va="top", fontsize=6.6, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f1f5f9", edgecolor="#cbd5e1", lw=0.7),
    )

    out_pdf = os.path.join(OUT_DIR, "large_circuits_summary.pdf")
    out_png = os.path.join(OUT_DIR, "large_circuits_summary.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
