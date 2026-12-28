"""Visual Mechanistic Blueprint & Live-Locus Anatomy for Interpretable ASA Models.

Public-safe, domain-general visualization layer paired with `posthoc_interpreter.py`.
Translates any self-abstracted interpretable model into two human-readable visual explanations:

  1. `plot_model_circuit_blueprint(...)` — "What Is Inside & How It Works":
     End-to-end Nature-style computational circuit flowchart showing:
       * Input DNA sequence window & spatial discretization
       * Level-1 scanning operators (with inline stacked Information-Content sequence logos for
         de novo discovered motifs, polymer run-length glyphs, retained priors, and dashed grey
         Sleep-pruned ghost cards)
       * Level-2 higher-order spatial/compositional circuits (AsymmetricOffset, CenterSurround
         DoG/Edge, CompetitivePartition, MultiScalePool) wired directly from their Level-1 parents
       * Signed weighted linear readout (solid teal '+' activators vs dashed vermilion '-'
         repressors, stroke width proportional to |theta|) -> Sigmoid/linear occupancy curve ->
         Predicted output profile.

  2. `plot_locus_mechanistic_anatomy(...)` — "Watch the Model Compute on Real Sequences":
     Multi-panel Nature-style forward-pass decomposition showing:
       * Panel a: Spatial metaprofile of signed per-group contributions theta_k * phi_k(b) across
         a cohort of test loci (e.g. aligned around TSS) alongside mean observed vs predicted track
       * Panels b, c, ...: Live base-by-base forward-pass decomposition on concrete unseen test
         loci, pairing (top) Observed vs Interpretable Model vs optional Black-Box AI predictions
         with (bottom) exact stacked signed per-operator contribution ribbons showing WHICH
         motifs, biophysical rules, and Level-2 circuits fire at each coordinate to produce the
         output!
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import numpy as np

from adversarial_self_abstractor.posthoc_interpreter import iupac_to_pfm, pfm_to_log_odds

# Nature / Okabe-Ito colorblind-safe palette
N_INK = "#1B2430"
N_SLATE = "#334155"
N_GRAY = "#64748B"
N_SILVER = "#CBD5E1"
N_BG_SOFT = "#F8FAFC"
N_BLUE = "#0072B2"
N_SKY = "#56B4E9"
N_TEAL = "#009E73"
N_TEAL_DK = "#00664B"
N_VERM = "#D55E00"
N_AMBER = "#E69F00"
N_PURPLE = "#7C3AED"
BASE_COLS = {"A": "#009E73", "C": "#0072B2", "G": "#E69F00", "T": "#D55E00"}


def _bezier_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str,
    lw: float = 1.2,
    ls: str = "-",
    alpha: float = 0.85,
    rad_frac: float = 0.42,
    zorder: int = 2,
    arrow_head: bool = True,
) -> None:
    """Draw a smooth horizontal cubic Bezier curve from p0 to p1 with optional arrowhead."""
    x0, y0 = p0
    x1, y1 = p1
    dx = (x1 - x0) * rad_frac
    verts = [(x0, y0), (x0 + dx, y0), (x1 - dx, y1), (x1, y1)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    patch = mpatches.PathPatch(
        MplPath(verts, codes),
        facecolor="none",
        edgecolor=color,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if arrow_head:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x1 - max(0.008, (x1 - x0) * 0.04), y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=color, lw=max(0.8, lw * 0.7), alpha=alpha),
            zorder=zorder + 1,
        )


def _draw_inline_logo(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    consensus: str,
    pfm: Optional[np.ndarray] = None,
) -> None:
    """Draw a crisp miniature stacked IC sequence logo directly inside a diagram card."""
    mat = iupac_to_pfm(consensus) if pfm is None else np.asarray(pfm, dtype=np.float32)
    _, ic = pfm_to_log_odds(mat)
    L = mat.shape[1]
    col_w = w / max(L, 1)
    bases = "ACGT"
    # Subtle baseline
    ax.plot([x0, x0 + w], [y0, y0], color=N_SILVER, lw=0.6, zorder=5)
    for j in range(L):
        order = np.argsort(mat[:, j])
        bot = y0
        for bi in order:
            bh = float(mat[bi, j] * ic[j]) / 2.0 * h
            if bh > h * 0.03:
                rect = mpatches.Rectangle(
                    (x0 + j * col_w + col_w * 0.08, bot),
                    col_w * 0.84,
                    bh,
                    facecolor=BASE_COLS[bases[bi]],
                    edgecolor="white",
                    linewidth=0.25,
                    zorder=6,
                )
                ax.add_patch(rect)
                if bh >= h * 0.24:
                    ax.text(
                        x0 + (j + 0.5) * col_w,
                        bot + bh * 0.5,
                        bases[bi],
                        ha="center",
                        va="center",
                        fontsize=5.2,
                        fontweight="bold",
                        color="white",
                        zorder=7,
                    )
                bot += bh


def _draw_homopolymer_glyph(ax: plt.Axes, x0: float, y0: float, w: float, h: float, label: str) -> None:
    """Draw miniature tiled polymer run blocks (e.g., [G][G][G][G][G]) inside a RunLength card."""
    base = "G"
    for b in ("A", "C", "G", "T"):
        if f"[{b}]" in label:
            base = b
            break
    k = 5
    for digit in ("4", "5", "6", "7"):
        if f"^{digit}" in label:
            k = int(digit)
            break
    tile_w = min(w / max(k, 1), h * 1.15)
    total_w = tile_w * k
    sx = x0 + (w - total_w) * 0.5
    col = BASE_COLS.get(base, N_PURPLE)
    for j in range(k):
        rect = mpatches.FancyBboxPatch(
            (sx + j * tile_w + 0.001, y0 + h * 0.14),
            tile_w - 0.0025,
            h * 0.72,
            boxstyle="round,pad=0.0015,rounding_size=0.003",
            facecolor=col,
            edgecolor="white",
            linewidth=0.4,
            zorder=6,
        )
        ax.add_patch(rect)
        ax.text(
            sx + (j + 0.5) * tile_w,
            y0 + h * 0.50,
            base,
            ha="center",
            va="center",
            fontsize=5.8,
            fontweight="bold",
            color="white",
            zorder=7,
        )


def _draw_level2_glyph(ax: plt.Axes, x0: float, y0: float, w: float, h: float, syntax_kind: str) -> None:
    """Draw a tiny visual kernel sketch inside a Level-2 higher-order circuit card."""
    xs = np.linspace(0.0, 1.0, 60)
    if syntax_kind == "center_surround_dog":
        # Mexican hat DoG curve
        t = (xs - 0.5) * 5.0
        ys = (1.0 - t * t) * np.exp(-0.5 * t * t)
        ys = 0.5 + 0.36 * ys
        ax.axhline(y0 + h * 0.5, xmin=x0, xmax=x0 + w, color=N_SILVER, lw=0.5, zorder=5)
        ax.plot(x0 + xs * w, y0 + ys * h, color=N_VERM, lw=1.3, zorder=6)
    elif syntax_kind == "center_surround_edge":
        ys = np.where(xs < 0.5, 0.25, 0.75)
        ax.plot(x0 + xs * w, y0 + ys * h, color=N_BLUE, lw=1.3, zorder=6)
    elif syntax_kind == "asym_offset":
        # Two displaced pulses with directional shift arrow
        y_a = 0.20 + 0.55 * np.exp(-((xs - 0.30) / 0.09) ** 2)
        y_b = 0.20 + 0.55 * np.exp(-((xs - 0.72) / 0.09) ** 2)
        ax.plot(x0 + xs * w, y0 + y_a * h, color=N_BLUE, lw=1.2, zorder=6)
        ax.plot(x0 + xs * w, y0 + y_b * h, color=N_TEAL, lw=1.2, zorder=6)
        ax.annotate(
            "",
            xy=(x0 + 0.68 * w, y0 + 0.84 * h),
            xytext=(x0 + 0.34 * w, y0 + 0.84 * h),
            arrowprops=dict(arrowstyle="<->", color=N_INK, lw=0.8),
            zorder=7,
        )
    elif syntax_kind == "steric_comp":
        # Competing saturation curves
        y_a = 0.18 + 0.68 * (xs / (0.25 + xs))
        y_b = 0.18 + 0.68 * ((1.0 - xs) / (0.25 + 1.0 - xs))
        ax.plot(x0 + xs * w, y0 + y_a * h, color=N_TEAL, lw=1.1, zorder=6)
        ax.plot(x0 + xs * w, y0 + y_b * h, color=N_VERM, lw=1.1, ls="--", zorder=6)
    else:
        # Smooth multi-scale Gaussian kernel
        ys = 0.18 + 0.68 * np.exp(-((xs - 0.5) / 0.26) ** 2)
        ax.fill_between(x0 + xs * w, y0 + 0.18 * h, y0 + ys * h, color=N_SKY, alpha=0.4, zorder=5)
        ax.plot(x0 + xs * w, y0 + ys * h, color=N_BLUE, lw=1.2, zorder=6)


def _draw_sigmoid_box(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    bias_b0: Optional[float],
    link: str = "sigmoid",
) -> None:
    """Draw the readout link transformation card (mini S-curve + baseline occupancy)."""
    box = mpatches.FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor="#F0F9FF",
        edgecolor=N_BLUE,
        linewidth=1.2,
        zorder=4,
    )
    ax.add_patch(box)
    xs = np.linspace(-4.5, 4.5, 80)
    if link == "sigmoid":
        ys = 1.0 / (1.0 + np.exp(-xs))
        lbl = "Sigmoid σ(η)"
    else:
        ys = (xs + 4.5) / 9.0
        lbl = "Linear η"
    px = x0 + 0.12 * w + (xs + 4.5) / 9.0 * (0.76 * w)
    py = y0 + 0.24 * h + ys * (0.50 * h)
    ax.plot([x0 + 0.12 * w, x0 + 0.88 * w], [y0 + 0.24 * h, y0 + 0.24 * h], color=N_SILVER, lw=0.6, zorder=5)
    ax.plot([x0 + 0.50 * w, x0 + 0.50 * w], [y0 + 0.24 * h, y0 + 0.74 * h], color=N_SILVER, lw=0.6, ls=":", zorder=5)
    ax.plot(px, py, color=N_BLUE, lw=1.8, zorder=6)
    if bias_b0 is not None and link == "sigmoid":
        b_cl = float(np.clip(bias_b0, -4.0, 4.0))
        bx = x0 + 0.12 * w + (b_cl + 4.5) / 9.0 * (0.76 * w)
        by = y0 + 0.24 * h + (1.0 / (1.0 + np.exp(-b_cl))) * (0.50 * h)
        ax.scatter([bx], [by], s=22, color=N_VERM, edgecolors="white", linewidths=0.5, zorder=7)
        base_p = 1.0 / (1.0 + np.exp(-float(bias_b0)))
        sub = f"η₀={bias_b0:+.2f} (base {base_p:.2f})"
    else:
        sub = "bounded [0, 1]" if link == "sigmoid" else "continuous readout"
    ax.text(x0 + 0.5 * w, y0 + 0.87 * h, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color=N_INK, zorder=7)
    ax.text(x0 + 0.5 * w, y0 + 0.11 * h, sub, ha="center", va="center", fontsize=6.2, color=N_SLATE, zorder=7)


def plot_model_circuit_blueprint(
    report: Mapping[str, Any],
    out_path: str | Path,
    *,
    title: str = "Mechanistic Circuit Blueprint of the Self-Abstracted Interpretable Model",
    metrics_subtitle: str = "",
    bias_b0: Optional[float] = None,
    link: str = "sigmoid",
    bin_bp: int = 50,
    seq_len_bp: int = 2000,
    output_label: str = "Predicted Chromatin\nOpenness  ŷ(b) ∈ [0, 1]",
    pruned_notes: Optional[Mapping[str, str]] = None,
    dpi: int = 300,
) -> Path:
    """Render a publication-grade Nature-style computational circuit diagram from a PostHocInterpreter report."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.labelcolor": N_INK,
        "text.color": N_INK,
        "pdf.fonttype": 42,
    })

    ops = list(report.get("operators", []))
    l1_denovo = [it for it in ops if it.get("tier") not in ("RETAINED_PRIOR", "HIGHER_ORDER_SYNTAX")]
    l1_priors = [it for it in ops if it.get("tier") == "RETAINED_PRIOR"]
    l2_ops = [it for it in ops if it.get("tier") == "HIGHER_ORDER_SYNTAX"]
    pruned = list(report.get("sleep_pruned_priors", []))

    # Sort each L1 group by |theta| descending so dominant mechanisms sit prominently at top
    l1_denovo.sort(key=lambda it: -abs(float(it.get("theta", 0.0))))
    l1_priors.sort(key=lambda it: -abs(float(it.get("theta", 0.0))))
    l2_ops.sort(key=lambda it: -abs(float(it.get("theta", 0.0))))

    max_theta = max([abs(float(it.get("theta", 0.0))) for it in ops] + [0.1])

    n_denovo = len(l1_denovo)
    n_priors = len(l1_priors)
    n_pruned = len(pruned)

    # Dynamic vertical sizing so cards NEVER crowd or overlap
    row_units = (
        (n_denovo * 1.38 + (0.65 if n_denovo else 0.0))
        + (n_priors * 0.86 + (0.65 if n_priors else 0.0))
        + (n_pruned * 0.72 + (0.55 if n_pruned else 0.0))
    )
    fig_h = max(7.2, min(14.5, 2.3 + row_units * 0.56))
    fig_w = 15.2 if l2_ops else 13.4

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Header banner
    ax.text(0.015, 0.978, title, ha="left", va="top", fontsize=12.0, fontweight="bold", color=N_INK)
    if metrics_subtitle:
        ax.text(0.015, 0.949, metrics_subtitle, ha="left", va="top", fontsize=8.3, color=N_SLATE)
    ax.plot([0.015, 0.985], [0.927, 0.927], color=N_SILVER, lw=0.9)

    # Column geometry (generous lanes so L1->Sigma never collides with Level-2 cards!)
    has_l2 = len(l2_ops) > 0
    x_in, w_in = 0.014, 0.114
    x_l1, w_l1 = 0.168, 0.352 if has_l2 else 0.420
    x_l2, w_l2 = 0.570, 0.155
    x_sum = 0.785 if has_l2 else 0.695
    x_sig, w_sig = (0.838, 0.148) if has_l2 else (0.765, 0.215)

    # Stage headers
    stage_y = 0.905
    stages = [
        (x_in + w_in * 0.5, "1. INPUT SEQUENCE", N_SLATE),
        (x_l1 + w_l1 * 0.5, "2. LEVEL-1 SEQUENCE SCANNERS (MOTIFS, POLYMERS & PRIORS)", N_TEAL_DK),
    ]
    if has_l2:
        stages.append((x_l2 + w_l2 * 0.5, "3. LEVEL-2 SYNTAX", N_AMBER))
        stages.append((0.888, "4. READOUT & OCCUPANCY", N_BLUE))
    else:
        stages.append((0.835, "3. READOUT & OCCUPANCY", N_BLUE))
    for sx, slbl, scol in stages:
        ax.text(sx, stage_y, slbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color=scol)

    # -------------------------------------------------------------------------
    # Stage 1: Input DNA Sequence Block
    # -------------------------------------------------------------------------
    in_y0, in_h = 0.31, 0.36
    in_box = mpatches.FancyBboxPatch(
        (x_in, in_y0),
        w_in,
        in_h,
        boxstyle="round,pad=0.005,rounding_size=0.012",
        facecolor=N_BG_SOFT,
        edgecolor=N_SLATE,
        linewidth=1.3,
        zorder=4,
    )
    ax.add_patch(in_box)
    ax.text(x_in + w_in * 0.5, in_y0 + in_h * 0.87, "Raw DNA Window", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=N_INK, zorder=6)
    ax.text(x_in + w_in * 0.5, in_y0 + in_h * 0.76, f"X ∈ {{A,C,G,T}}^{seq_len_bp}", ha="center", va="center",
            fontsize=7.3, family="monospace", color=N_SLATE, zorder=6)

    # Mini DNA base ribbon inside the input card
    sample_seq = "GCCCGCGCCAATCGGGCG"
    tw = (w_in * 0.84) / len(sample_seq)
    sx0 = x_in + w_in * 0.08
    ry = in_y0 + in_h * 0.55
    for idx_b, ch in enumerate(sample_seq):
        ax.add_patch(mpatches.Rectangle(
            (sx0 + idx_b * tw, ry), tw * 0.90, in_h * 0.11,
            facecolor=BASE_COLS[ch], edgecolor="none", alpha=0.9, zorder=6,
        ))
    ax.text(x_in + w_in * 0.5, ry - in_h * 0.055, "5'  ⋯  one-hot DNA  ⋯  3'", ha="center", va="center",
            fontsize=6.2, color=N_GRAY, zorder=6)

    n_bins = max(1, seq_len_bp // max(1, bin_bp))
    ax.text(
        x_in + w_in * 0.5, in_y0 + in_h * 0.25,
        f"RC-equivariant scan\n{n_bins} bins × {bin_bp} bp\n\nMulti-scale pooling:\n50 / 150 / 350 / 450 bp",
        ha="center", va="center", fontsize=6.6, color=N_SLATE, linespacing=1.32, zorder=6,
    )
    in_out_pt = (x_in + w_in + 0.004, in_y0 + in_h * 0.50)

    # -------------------------------------------------------------------------
    # Stage 2: Level-1 Operator Cards (De Novo + Retained Priors + Sleep-Pruned)
    # -------------------------------------------------------------------------
    y_top, y_bot = 0.880, 0.070
    avail_h = y_top - y_bot
    unit_h = avail_h / max(row_units, 1.0)
    cur_y = y_top

    node_anchors: dict[str, tuple[float, float]] = {}  # op_id -> right-center anchor

    def _draw_section_tag(text: str, color: str) -> None:
        nonlocal cur_y
        cur_y -= unit_h * 0.36
        ax.text(x_l1, cur_y + unit_h * 0.06, text, ha="left", va="center", fontsize=7.0, fontweight="bold", color=color)
        ax.plot([x_l1, x_l1 + w_l1], [cur_y - unit_h * 0.10, cur_y - unit_h * 0.10], color=color, lw=0.6, alpha=0.45)
        cur_y -= unit_h * 0.24

    # 2A. De Novo Discovered Operators (Motifs & Biophysical Laws)
    if l1_denovo:
        _draw_section_tag(f"DE NOVO DISCOVERED BY SELF-ABSTRACTOR ({len(l1_denovo)} ops)", N_TEAL_DK)
        for it in l1_denovo:
            ch = unit_h * 1.18
            y0 = cur_y - ch
            yc = y0 + ch * 0.5
            theta = float(it.get("theta", 0.0))
            is_run = "Run" in str(it.get("class", "")) or it.get("tier") == "BIOPHYSICAL_TRACT"
            ec = N_PURPLE if is_run else (N_TEAL_DK if theta >= 0 else N_VERM)
            fc = "#FAF5FF" if is_run else ("#F0FDF4" if theta >= 0 else "#FFF7ED")

            card = mpatches.FancyBboxPatch(
                (x_l1, y0), w_l1, ch,
                boxstyle="round,pad=0.003,rounding_size=0.008",
                facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=4,
            )
            ax.add_patch(card)

            # Left half: Identity & badges; Right-inside: Inline sequence logo or polymer glyph
            mm = it.get("motif_match")
            scale_bp = it.get("scale_bp")
            scale_s = f"{scale_bp} bp" if scale_bp else ""
            if mm:
                tf = mm["best_tf"]
                head = f"{tf}  ({it['op_id']})"
                cpg_s = " • CpG" if mm.get("cpg_sensitivity", {}).get("has_cpg_core") else ""
                s3d_s = " • 3D:end-acc" if mm.get("structural_3d") else ""
                sub1 = f"{mm['best_source']} r={mm['best_r']:.2f}, q={mm.get('fdr_q', mm.get('empirical_p', 0)):.3f}"
                sub2 = f"Boltzmann {scale_s}{cpg_s}{s3d_s}".strip()
                ax.text(x_l1 + 0.009, y0 + ch * 0.76, head, ha="left", va="center", fontsize=7.5, fontweight="bold", color=ec, zorder=6)
                ax.text(x_l1 + 0.009, y0 + ch * 0.48, sub1, ha="left", va="center", fontsize=6.2, color=N_INK, zorder=6)
                ax.text(x_l1 + 0.009, y0 + ch * 0.21, sub2, ha="left", va="center", fontsize=5.9, color=N_GRAY, zorder=6)
                _draw_inline_logo(ax, x_l1 + w_l1 * 0.49, y0 + ch * 0.14, w_l1 * 0.31, ch * 0.72, mm["consensus"])
            else:
                head = f"{it.get('bio_label', it['op_id'])}  ({it['op_id']})"
                sub1 = "Homopolymer penalty (isolates true CpG/TF)" if is_run else it.get("class", "")
                sub2 = f"Window {scale_s} • {'closer (−)' if theta < 0 else 'opener (+)'}"
                ax.text(x_l1 + 0.009, y0 + ch * 0.76, head, ha="left", va="center", fontsize=7.5, fontweight="bold", color=ec, zorder=6)
                ax.text(x_l1 + 0.009, y0 + ch * 0.48, sub1, ha="left", va="center", fontsize=6.1, color=N_INK, zorder=6)
                ax.text(x_l1 + 0.009, y0 + ch * 0.21, sub2, ha="left", va="center", fontsize=5.9, color=N_GRAY, zorder=6)
                _draw_homopolymer_glyph(ax, x_l1 + w_l1 * 0.54, y0 + ch * 0.16, w_l1 * 0.26, ch * 0.68, str(it.get("bio_label", "[G]^5")))

            # Theta badge flush right inside card
            tcol = N_TEAL_DK if theta >= 0 else N_VERM
            ax.text(x_l1 + w_l1 - 0.007, yc, f"θ={theta:+.2f}", ha="right", va="center",
                    fontsize=6.9, fontweight="bold", color=tcol, zorder=7)

            _bezier_arrow(ax, in_out_pt, (x_l1 - 0.003, yc), color=N_SILVER, lw=0.8, alpha=0.85, arrow_head=False, zorder=1)
            node_anchors[it["op_id"]] = (x_l1 + w_l1 + 0.003, yc)
            cur_y -= unit_h * 1.38

    # 2B. Retained EKI / Biophysical Priors
    if l1_priors:
        _draw_section_tag(f"RETAINED BIOPHYSICAL & TF PRIORS ({len(l1_priors)} ops, sorted by |θ|)", N_BLUE)
        for it in l1_priors:
            ch = unit_h * 0.72
            y0 = cur_y - ch
            yc = y0 + ch * 0.5
            theta = float(it.get("theta", 0.0))
            tcol = N_TEAL_DK if theta >= 0 else N_VERM
            ec = N_BLUE if theta >= 0 else "#C2410C"
            fc = "#F4F7FA" if theta >= 0 else "#FFF7ED"

            card = mpatches.FancyBboxPatch(
                (x_l1, y0), w_l1, ch,
                boxstyle="round,pad=0.0025,rounding_size=0.006",
                facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=4,
            )
            ax.add_patch(card)

            lbl = it.get("bio_label", it["op_id"])
            s3d = it.get("structural_3d")
            s3d_tag = ""
            if s3d and s3d.get("structural_class"):
                sc = s3d["structural_class"]
                short = {
                    "solvent_face_periodic": "3D:solvent-periodic",
                    "partial_or_end_accessible": "3D:end-accessible",
                    "sterically_excluded_wrapper": "3D:steric-wrapper",
                }.get(sc, sc)
                s3d_tag = f"  [{short}]"
            elif "bp" in lbl:
                s3d_tag = "  [DNA composition]"

            ax.text(x_l1 + 0.009, yc, f"{lbl}", ha="left", va="center", fontsize=7.1, fontweight="bold", color=N_INK, zorder=6)
            ax.text(x_l1 + 0.095, yc, f"({it['op_id']}){s3d_tag}", ha="left", va="center", fontsize=6.0, color=N_GRAY, zorder=6)

            # Inline signed weight mini-bar + numeric theta
            bar_max = w_l1 * 0.14
            bw = bar_max * (abs(theta) / max_theta)
            bx = x_l1 + w_l1 - 0.068 - bw
            ax.add_patch(mpatches.Rectangle((bx, yc - ch * 0.24), bw, ch * 0.48, facecolor=tcol, alpha=0.30, edgecolor="none", zorder=5))
            ax.text(x_l1 + w_l1 - 0.007, yc, f"θ={theta:+.2f}", ha="right", va="center", fontsize=6.8, fontweight="bold", color=tcol, zorder=7)

            _bezier_arrow(ax, in_out_pt, (x_l1 - 0.003, yc), color=N_SILVER, lw=0.65, alpha=0.70, arrow_head=False, zorder=1)
            node_anchors[it["op_id"]] = (x_l1 + w_l1 + 0.003, yc)
            cur_y -= unit_h * 0.86

    # 2C. Sleep-Pruned Priors (Ghost Cards)
    if pruned:
        _draw_section_tag(f"AUTOMATICALLY PRUNED BY SLEEP MDL ({len(pruned)} removed — θ = 0)", N_GRAY)
        for pr in pruned:
            ch = unit_h * 0.58
            y0 = cur_y - ch
            yc = y0 + ch * 0.5
            card = mpatches.FancyBboxPatch(
                (x_l1, y0), w_l1, ch,
                boxstyle="round,pad=0.002,rounding_size=0.006",
                facecolor="#F8FAFC", edgecolor=N_GRAY, linewidth=0.8, linestyle="--", alpha=0.8, zorder=4,
            )
            ax.add_patch(card)
            pname = pr.get("pruned_name", pr.get("pruned_id", "?"))
            note = (pruned_notes or {}).get(pname) or (pruned_notes or {}).get(pr.get("pruned_id", "")) or pr.get("raw_event", "")
            ax.text(x_l1 + 0.009, yc, f"✕  {pname}", ha="left", va="center", fontsize=6.8, fontweight="bold", color=N_GRAY, zorder=6)
            ax.text(x_l1 + 0.088, yc, note, ha="left", va="center", fontsize=5.8, style="italic", color=N_GRAY, zorder=6)
            cur_y -= unit_h * 0.72

    # -------------------------------------------------------------------------
    # Stage 3: Level-2 Higher-Order Spatial / Compositional Circuits
    # -------------------------------------------------------------------------
    l2_anchors: dict[str, tuple[float, float]] = {}
    if has_l2:
        # Place each L2 card near the average vertical position of its parents (with minimum separation)
        raw_ys = []
        for it in l2_ops:
            ps = [p for p in it.get("parents", []) if p in node_anchors]
            y_pref = float(np.mean([node_anchors[p][1] for p in ps])) if ps else 0.50
            raw_ys.append(y_pref)
        # Sort top-to-bottom and enforce non-overlapping vertical spacing
        order_l2 = sorted(range(len(l2_ops)), key=lambda i: -raw_ys[i])
        card_h_l2 = min(0.145, max(0.095, 0.52 / max(len(l2_ops), 1)))
        placed_ys = [0.0] * len(l2_ops)
        min_gap = card_h_l2 + 0.032
        for rank, idx in enumerate(order_l2):
            yt = min(0.82 - card_h_l2 * 0.5, max(0.16 + card_h_l2 * 0.5, raw_ys[idx]))
            if rank > 0:
                prev_y = placed_ys[order_l2[rank - 1]]
                if prev_y - yt < min_gap:
                    yt = prev_y - min_gap
            placed_ys[idx] = yt
        # Shift upward gently if bottom overflowed
        if placed_ys:
            min_y = min(placed_ys)
            if min_y < 0.14 + card_h_l2 * 0.5:
                shift = (0.14 + card_h_l2 * 0.5) - min_y
                placed_ys = [y + shift for y in placed_ys]

        id_to_short = {}
        for it in l1_denovo + l1_priors:
            if "motif_match" in it:
                id_to_short[it["op_id"]] = it["motif_match"]["best_tf"]
            else:
                id_to_short[it["op_id"]] = it.get("bio_label", it["op_id"]).split(" ")[0]

        for idx, it in enumerate(l2_ops):
            yc = placed_ys[idx]
            y0 = yc - card_h_l2 * 0.5
            theta = float(it.get("theta", 0.0))
            tcol = N_TEAL_DK if theta >= 0 else N_VERM
            sk = it.get("syntax_kind", "higher_order")
            plbl = it.get("param_label", it.get("class", ""))
            ps = it.get("parents", [])
            p_str = " × ".join(id_to_short.get(p, p) for p in ps) if ps else ""

            card = mpatches.FancyBboxPatch(
                (x_l2, y0), w_l2, card_h_l2,
                boxstyle="round,pad=0.004,rounding_size=0.009",
                facecolor="#FFFBEB", edgecolor=N_AMBER, linewidth=1.3, zorder=5,
            )
            ax.add_patch(card)

            ax.text(x_l2 + 0.008, y0 + card_h_l2 * 0.82, f"{it['op_id']}  •  {plbl}", ha="left", va="center",
                    fontsize=7.0, fontweight="bold", color=N_INK, zorder=7)
            if p_str:
                ax.text(x_l2 + 0.008, y0 + card_h_l2 * 0.62, p_str, ha="left", va="center",
                        fontsize=6.1, color=N_SLATE, zorder=7)
            _draw_level2_glyph(ax, x_l2 + 0.010, y0 + card_h_l2 * 0.12, w_l2 * 0.52, card_h_l2 * 0.40, sk)
            ax.text(x_l2 + w_l2 - 0.008, y0 + card_h_l2 * 0.28, f"θ={theta:+.2f}", ha="right", va="center",
                    fontsize=7.0, fontweight="bold", color=tcol, zorder=7)

            # Wire parent L1 cards -> this L2 card!
            for pi, pid in enumerate(ps):
                if pid in node_anchors:
                    py_off = (0.14 if pi == 0 else -0.14) * card_h_l2 if len(ps) > 1 else 0.0
                    _bezier_arrow(
                        ax,
                        node_anchors[pid],
                        (x_l2 - 0.004, yc + py_off),
                        color=N_AMBER,
                        lw=1.35,
                        ls="-",
                        alpha=0.92,
                        zorder=3,
                        arrow_head=True,
                    )
            l2_anchors[it["op_id"]] = (x_l2 + w_l2 + 0.004, yc)

    # -------------------------------------------------------------------------
    # Stage 4: Weighted Linear Logit Summation -> Sigmoid Occupancy -> Output
    # -------------------------------------------------------------------------
    sum_y = 0.50
    sum_rx = 0.024
    sum_ry = sum_rx * (fig_w / fig_h)  # exact geometric circle at any figure aspect ratio!
    sum_circle = mpatches.Ellipse((x_sum, sum_y), 2 * sum_rx, 2 * sum_ry, facecolor="white", edgecolor=N_INK, linewidth=1.6, zorder=8)
    ax.add_patch(sum_circle)
    ax.text(x_sum, sum_y + 0.002, "Σ", ha="center", va="center", fontsize=14.5, fontweight="bold", color=N_INK, zorder=9)
    ax.text(x_sum, sum_y - sum_ry - 0.022, "Logit  η(b)\nη₀ + Σ θₖ φ̃ₖ(b)", ha="center", va="top",
            fontsize=6.5, fontweight="bold", color=N_SLATE, zorder=9)

    # Connect active L1 & L2 operators to Σ:
    # When L2 cards exist, route direct L1 -> Σ edges cleanly via an upper/lower bypass lane
    # outside the L2 bounding box (so direct readout lines NEVER pass behind yellow L2 cards!)
    l2_boxes_y = []
    if has_l2:
        for yc in placed_ys:
            l2_boxes_y.append((yc - card_h_l2 * 0.5 - 0.012, yc + card_h_l2 * 0.5 + 0.012))
    l2_y_hi = max(b[1] for b in l2_boxes_y) if l2_boxes_y else 0.5
    l2_y_lo = min(b[0] for b in l2_boxes_y) if l2_boxes_y else 0.5

    def _route_l1_to_sum(p0: tuple[float, float], p1: tuple[float, float], col: str, lw: float, ls: str, alpha: float) -> None:
        if not has_l2:
            _bezier_arrow(ax, p0, p1, color=col, lw=lw, ls=ls, alpha=alpha, rad_frac=0.45, zorder=2, arrow_head=False)
            return
        x0, y0 = p0
        x1, y1 = p1
        # Check if straight chord would cross or clip the L2 card column; route cleanly above/below L2 stack!
        y_mid_l2 = 0.5 * (l2_y_lo + l2_y_hi)
        if l2_y_lo - 0.10 < y0 < l2_y_hi + 0.10:
            if y0 >= y_mid_l2:
                y_lane = min(0.890, max(y0, l2_y_hi + 0.018 + (y0 - y_mid_l2) * 0.14))
            else:
                y_lane = max(0.080, min(y0, l2_y_lo - 0.018 - (y_mid_l2 - y0) * 0.14))
            x_enter = x_l2 - 0.016
            x_exit = x_l2 + w_l2 + 0.018
            verts = [
                (x0, y0),
                (x0 + 0.022, y0), (x_enter - 0.008, y_lane), (x_enter, y_lane),
                (x_l2 + w_l2 * 0.5, y_lane), (x_exit, y_lane), (x_exit, y_lane),
                (x_exit + 0.015, y_lane), (x1 - 0.020, y1), (x1, y1),
            ]
            codes = [
                MplPath.MOVETO,
                MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            ]
            ax.add_patch(mpatches.PathPatch(
                MplPath(verts, codes), facecolor="none", edgecolor=col, linewidth=lw,
                linestyle=ls, alpha=alpha, zorder=2,
            ))
        else:
            x_mid = x_l2 + w_l2 * 0.5
            y_pass = y0
            verts = [
                (x0, y0),
                (x_mid, y_pass), (x_l2 + w_l2 + 0.025, y_pass), (x1, y1),
            ]
            codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
            ax.add_patch(mpatches.PathPatch(
                MplPath(verts, codes), facecolor="none", edgecolor=col, linewidth=lw,
                linestyle=ls, alpha=alpha, zorder=2,
            ))

    for it in (l1_denovo + l1_priors):
        if it["op_id"] not in node_anchors:
            continue
        p_start = node_anchors[it["op_id"]]
        theta = float(it.get("theta", 0.0))
        col = N_TEAL if theta >= 0 else N_VERM
        ls = "-" if theta >= 0 else "--"
        lw = 0.65 + 2.35 * (abs(theta) / max_theta)
        alpha = 0.42 + 0.50 * (abs(theta) / max_theta)
        dy_rel = np.clip((p_start[1] - sum_y) * 0.06, -sum_ry * 0.72, sum_ry * 0.72)
        p_end = (x_sum - sum_rx - 0.002, sum_y + dy_rel)
        _route_l1_to_sum(p_start, p_end, col, lw, ls, alpha)

    for it in l2_ops:
        if it["op_id"] not in l2_anchors:
            continue
        p_start = l2_anchors[it["op_id"]]
        theta = float(it.get("theta", 0.0))
        col = N_TEAL if theta >= 0 else N_VERM
        ls = "-" if theta >= 0 else "--"
        lw = 0.85 + 2.25 * (abs(theta) / max_theta)
        alpha = 0.75 + 0.22 * (abs(theta) / max_theta)
        dy_rel = np.clip((p_start[1] - sum_y) * 0.06, -sum_ry * 0.65, sum_ry * 0.65)
        p_end = (x_sum - sum_rx - 0.002, sum_y + dy_rel)
        _bezier_arrow(ax, p_start, p_end, color=col, lw=lw, ls=ls, alpha=alpha, rad_frac=0.45, zorder=4, arrow_head=False)

    # Σ -> Sigmoid link box -> Output prediction box (clean horizontal entry!)
    sig_h = 0.22
    sig_y0 = sum_y + 0.035
    _draw_sigmoid_box(ax, x_sig, sig_y0, w_sig, sig_h, bias_b0=bias_b0, link=link)
    _bezier_arrow(ax, (x_sum + sum_rx + 0.003, sum_y), (x_sig - 0.005, sig_y0 + sig_h * 0.46),
                  color=N_INK, lw=1.6, alpha=0.95, rad_frac=0.48, zorder=7, arrow_head=True)

    out_h = 0.165
    out_y0 = sum_y - 0.245
    out_box = mpatches.FancyBboxPatch(
        (x_sig, out_y0), w_sig, out_h,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor="#F0FDF4", edgecolor=N_TEAL_DK, linewidth=1.4, zorder=4,
    )
    ax.add_patch(out_box)
    ax.text(x_sig + w_sig * 0.5, out_y0 + out_h * 0.72, output_label, ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=N_TEAL_DK, zorder=6)
    # Mini predicted openness profile sketch inside output box
    px_o = np.linspace(0.0, 1.0, 70)
    py_o = 0.16 + 0.65 * np.exp(-((px_o - 0.34) / 0.11) ** 2) + 0.20 * np.exp(-((px_o - 0.75) / 0.14) ** 2)
    ox = x_sig + 0.10 * w_sig + px_o * (0.80 * w_sig)
    oy = out_y0 + 0.08 * out_h + py_o * (0.34 * out_h)
    ax.fill_between(ox, out_y0 + 0.08 * out_h, oy, color=N_TEAL, alpha=0.25, zorder=5)
    ax.plot(ox, oy, color=N_TEAL_DK, lw=1.4, zorder=6)

    # Vertical arrow from Sigmoid box down to Output box
    ax.annotate(
        "",
        xy=(x_sig + w_sig * 0.5, out_y0 + out_h + 0.004),
        xytext=(x_sig + w_sig * 0.5, sig_y0 - 0.004),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.24", color=N_TEAL_DK, lw=1.6),
        zorder=6,
    )

    # Bottom clean legend strip
    leg_y = 0.028
    ax.plot([0.015, 0.985], [0.052, 0.052], color=N_SILVER, lw=0.7)
    leg_items = [
        (0.018, N_TEAL, "-", 2.2, "Activator / opener edge (θ > 0, width ∝ |θ|)"),
        (0.305, N_VERM, "--", 2.2, "Repressor / contrast edge (θ < 0, width ∝ |θ|)"),
        (0.595, N_AMBER, "-", 1.8, "Level-2 parent → syntax wiring"),
        (0.805, N_GRAY, "--", 1.2, "Sleep-pruned prior (deleted)"),
    ]
    for lx, lcol, lls, llw, ltxt in leg_items:
        ax.plot([lx, lx + 0.026], [leg_y, leg_y], color=lcol, ls=lls, lw=llw)
        ax.text(lx + 0.032, leg_y, ltxt, ha="left", va="center", fontsize=6.8, color=N_SLATE)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
    if out_p.suffix.lower() == ".png":
        fig.savefig(out_p.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_locus_mechanistic_anatomy(
    x_coords_bp: np.ndarray,
    group_names: Sequence[str],
    group_colors: Mapping[str, str],
    metaprofile_groups: Mapping[str, np.ndarray],
    metaprofile_y_true: np.ndarray,
    metaprofile_y_pred: np.ndarray,
    locus_examples: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    *,
    title: str = "Live Forward-Pass Anatomy: How the Interpretable Model Computes Predictions",
    observed_label: str = "Observed target",
    metaprofile_y_ai: Optional[np.ndarray] = None,
    tss_bp: float = 0.0,
    dpi: int = 300,
) -> Path:
    """Plot (a) global spatial metaprofile of signed contributions + (b, c, ...) live single-locus decompositions.

    Each item in `locus_examples` is a dict with:
      - `title`: str (e.g. "Unseen held-out locus: GENE_X (r = 0.88)")
      - `subtitle`: str (optional biological takeaway)
      - `y_true`: [B] array
      - `y_pred_G`: [B] array
      - `y_pred_AI`: optional [B] array
      - `group_contribs`: dict[group_name -> [B] array of signed logit contributions theta*z]
      - `annotations`: optional list of (x_bp, text, color) callouts on the contribution plot
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.labelcolor": N_INK,
        "text.color": N_INK,
        "pdf.fonttype": 42,
    })

    x = np.asarray(x_coords_bp, dtype=np.float64)
    n_ex = len(locus_examples)
    fig = plt.figure(figsize=(14.4, 3.8 + 3.25 * max(1, n_ex)), dpi=dpi)
    fig.patch.set_facecolor("white")

    # Outer GridSpec: row 0 = Panel a (2 side-by-side metaprofile plots), rows 1..n_ex = live loci
    outer = fig.add_gridspec(1 + n_ex, 1, height_ratios=[1.15] + [1.18] * n_ex, hspace=0.40)

    fig.suptitle(title, x=0.055, y=0.992, ha="left", fontsize=11.6, fontweight="bold", color=N_INK)

    # -------------------------------------------------------------------------
    # Panel a: Cohort Spatial Metaprofile (left: accessibility; right: signed logit contributions)
    # -------------------------------------------------------------------------
    gs_a = outer[0].subgridspec(1, 2, wspace=0.22)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])

    ax_a1.axvline(tss_bp, color=N_GRAY, ls=":", lw=0.9, zorder=1)
    ax_a1.fill_between(x, 0, metaprofile_y_true, color="#CBD5E1", alpha=0.55, label=observed_label, zorder=2)
    ax_a1.plot(x, metaprofile_y_true, color=N_INK, lw=1.4, zorder=3)
    ax_a1.plot(x, metaprofile_y_pred, color=N_TEAL_DK, lw=2.0, label="Interpretable Model G", zorder=4)
    if metaprofile_y_ai is not None:
        ax_a1.plot(x, metaprofile_y_ai, color=N_BLUE, lw=1.3, ls="--", label="Black-Box CNN", zorder=3)
    ax_a1.set_xlim(x[0], x[-1])
    ax_a1.set_ylim(0, max(float(np.max(metaprofile_y_true)), float(np.max(metaprofile_y_pred))) * 1.18)
    ax_a1.set_ylabel("Mean chromatin openness", fontsize=8.3)
    ax_a1.set_xlabel("Position relative to TSS (bp)", fontsize=8.0)
    ax_a1.set_title("Cohort mean profile across held-out test loci", fontsize=8.8, loc="left", pad=6)
    ax_a1.legend(frameon=False, fontsize=7.0, loc="upper right")
    ax_a1.spines["top"].set_visible(False); ax_a1.spines["right"].set_visible(False)
    ax_a1.tick_params(direction="out", length=3, width=0.8, labelsize=7.5)
    ax_a1.text(-0.11, 1.07, "a", transform=ax_a1.transAxes, fontsize=12.5, fontweight="bold", color=N_INK)

    ax_a2.axvline(tss_bp, color=N_GRAY, ls=":", lw=0.9, zorder=1)
    ax_a2.axhline(0.0, color=N_INK, lw=0.75, zorder=2)
    for gname in group_names:
        arr = np.asarray(metaprofile_groups[gname], dtype=np.float64)
        col = group_colors.get(gname, N_SLATE)
        ls = "--" if float(np.mean(arr)) < 0 and np.max(arr) < 0.05 else "-"
        ax_a2.plot(x, arr, color=col, lw=1.7, ls=ls, label=gname, zorder=3)
    ax_a2.set_xlim(x[0], x[-1])
    all_meta_vals = np.concatenate([np.asarray(metaprofile_groups[gn], dtype=np.float64) for gn in group_names])
    m_lo, m_hi = float(np.min(all_meta_vals)), float(np.max(all_meta_vals))
    ax_a2.set_ylim(m_lo - 0.14 * (m_hi - m_lo + 0.2), m_hi + 0.42 * (m_hi - m_lo + 0.2))
    ax_a2.set_ylabel("Mean signed logit Δη (θ·φ̃)", fontsize=8.3)
    ax_a2.set_xlabel("Position relative to TSS (bp)", fontsize=8.0)
    ax_a2.set_title("How each mechanism builds the NDR peak & closes gene body", fontsize=8.8, loc="left", pad=6)
    ax_a2.legend(frameon=True, facecolor="white", edgecolor=N_SILVER, fontsize=6.3, ncol=2, loc="upper right")
    ax_a2.spines["top"].set_visible(False); ax_a2.spines["right"].set_visible(False)
    ax_a2.tick_params(direction="out", length=3, width=0.8, labelsize=7.5)
    ax_a2.grid(axis="y", color="#EEF2F6", lw=0.6)

    # -------------------------------------------------------------------------
    # Panels b, c, ...: Live Single-Locus Base-by-Base Forward-Pass Decomposition
    # -------------------------------------------------------------------------
    panel_letters = "bcdefgh"
    bin_w = float(np.median(np.diff(x))) * 0.88 if len(x) > 1 else 40.0

    for idx_ex, ex in enumerate(locus_examples):
        gs_ex = outer[1 + idx_ex].subgridspec(2, 1, height_ratios=[0.95, 1.25], hspace=0.08)
        ax_top = fig.add_subplot(gs_ex[0, 0])
        ax_bot = fig.add_subplot(gs_ex[1, 0], sharex=ax_top)

        yt = np.asarray(ex["y_true"], dtype=np.float64)
        yg = np.asarray(ex["y_pred_G"], dtype=np.float64)
        ya = ex.get("y_pred_AI")

        ax_top.axvline(tss_bp, color=N_GRAY, ls=":", lw=0.85, zorder=1)
        ax_top.fill_between(x, 0, yt, color="#CBD5E1", alpha=0.55, label=observed_label, zorder=2)
        ax_top.plot(x, yt, color=N_INK, lw=1.2, zorder=3)
        ax_top.plot(x, yg, color=N_TEAL_DK, lw=2.0, label="Interpretable Model G", zorder=5)
        if ya is not None:
            ax_top.plot(x, np.asarray(ya, dtype=np.float64), color=N_BLUE, lw=1.25, ls="--", label="Black-Box CNN", zorder=4)

        ax_top.set_ylim(0.0, 1.05)
        ax_top.set_yticks([0.0, 0.5, 1.0])
        ax_top.set_ylabel("Openness", fontsize=7.8)
        ax_top.set_title(ex["title"], fontsize=9.0, fontweight="bold", loc="left", pad=5, color=N_INK)
        if ex.get("subtitle"):
            ax_top.text(0.995, 1.05, ex["subtitle"], transform=ax_top.transAxes, ha="right", va="bottom",
                        fontsize=7.0, style="italic", color=N_SLATE)
        if idx_ex == 0:
            ax_top.legend(frameon=False, fontsize=6.9, ncol=3, loc="upper right")
        ax_top.spines["top"].set_visible(False); ax_top.spines["right"].set_visible(False)
        ax_top.tick_params(labelbottom=False, direction="out", length=2.8, width=0.75, labelsize=7.3)
        ax_top.text(-0.055, 1.08, panel_letters[idx_ex], transform=ax_top.transAxes, fontsize=12.5, fontweight="bold", color=N_INK)

        # Bottom sub-panel: Stacked signed bar decomposition (positive openers above 0, negative closers below 0)
        ax_bot.axvline(tss_bp, color=N_GRAY, ls=":", lw=0.85, zorder=1)
        ax_bot.axhline(0.0, color=N_INK, lw=0.85, zorder=3)

        pos_cum = np.zeros_like(x)
        neg_cum = np.zeros_like(x)
        g_contribs = ex["group_contribs"]
        for gname in group_names:
            c_arr = np.asarray(g_contribs[gname], dtype=np.float64)
            col = group_colors.get(gname, N_SLATE)
            p_part = np.maximum(c_arr, 0.0)
            n_part = np.minimum(c_arr, 0.0)
            if np.any(p_part > 1e-6):
                ax_bot.bar(x, p_part, bottom=pos_cum, width=bin_w, color=col, edgecolor="white", linewidth=0.25,
                           label=gname, zorder=2)
                pos_cum += p_part
            if np.any(n_part < -1e-6):
                lbl_n = gname if not np.any(p_part > 1e-6) else "_nolegend_"
                ax_bot.bar(x, n_part, bottom=neg_cum, width=bin_w, color=col, edgecolor="white", linewidth=0.25,
                           label=lbl_n, zorder=2)
                neg_cum += n_part

        # Net summed logit curve overlaid in dark ink
        net_eta = pos_cum + neg_cum
        ax_bot.plot(x, net_eta, color=N_INK, lw=1.25, marker="o", markersize=2.2, label="Net Δη(b)", zorder=5)

        y_lo = min(-0.95, float(np.min(neg_cum)) * 1.62)
        y_hi = max(1.10, float(np.max(pos_cum)) * 1.38)
        ax_bot.set_ylim(y_lo, y_hi)
        ax_bot.set_xlim(x[0] - bin_w * 0.6, x[-1] + bin_w * 0.6)
        ax_bot.set_ylabel("Signed logit\nΔη = θ·φ̃", fontsize=7.6)
        if idx_ex == n_ex - 1:
            ax_bot.set_xlabel("Position relative to TSS (bp)", fontsize=8.2)
        ax_bot.spines["top"].set_visible(False); ax_bot.spines["right"].set_visible(False)
        ax_bot.tick_params(direction="out", length=2.8, width=0.75, labelsize=7.3)
        ax_bot.grid(axis="y", color="#EEF2F6", lw=0.6)

        if idx_ex == 0:
            ax_bot.legend(frameon=True, facecolor="white", edgecolor=N_SILVER, fontsize=6.3, ncol=4, loc="upper right")

        # Smart non-overlapping horizontal spacing for nearby callout annotations
        placed_pos_x: list[float] = []
        placed_neg_x: list[float] = []
        for ann_x, ann_txt, ann_col in sorted(ex.get("annotations", []), key=lambda t: t[0]):
            bi = int(np.argmin(np.abs(x - ann_x)))
            is_neg = float(neg_cum[bi]) < -0.25 and ("−" in ann_txt or "-" in ann_txt or "RUN" in ann_txt or "DoG" in ann_txt)
            tx = float(x[bi])
            plist = placed_neg_x if is_neg else placed_pos_x
            for prev_x in plist:
                if abs(tx - prev_x) < 260.0:
                    tx = prev_x + 270.0 if tx >= prev_x else prev_x - 270.0
            tx = float(np.clip(tx, x[0] + 140.0, x[-1] - 140.0))
            plist.append(tx)
            ty = float(neg_cum[bi]) - 0.13 * (y_hi - y_lo) if is_neg else float(pos_cum[bi]) + 0.10 * (y_hi - y_lo)
            ty = float(np.clip(ty, y_lo * 0.84, y_hi * 0.86))
            ay = float(neg_cum[bi]) if is_neg else float(pos_cum[bi])
            ax_bot.annotate(
                ann_txt,
                xy=(x[bi], ay),
                xytext=(tx, ty),
                ha="center",
                va="top" if is_neg else "bottom",
                fontsize=6.5,
                fontweight="bold",
                color=ann_col,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=ann_col, lw=0.7, alpha=0.94),
                arrowprops=dict(arrowstyle="-|>", color=ann_col, lw=0.8),
                zorder=8,
            )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
    if out_p.suffix.lower() == ".png":
        fig.savefig(out_p.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_p
