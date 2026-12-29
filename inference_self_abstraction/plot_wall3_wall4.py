"""Generate publication-grade 300-DPI 4-panel figure closing Wall 3 (3-State Mechanistic
Identifiability -> Blind 3D PDB Contacts) and Wall 4 (Zero-Label Inference-Time Collision Routing)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
with open(BASE / "results" / "wall3_3state_pdb_itsa_results.json") as f:
    w3 = json.load(f)
with open(BASE / "results" / "wall4_zero_label_routing_results.json") as f:
    w4 = json.load(f)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

C_GRAY = "#6C757D"
C_RED = "#D55E00"
C_AMBER = "#E69F00"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_DARK = "#2B2D42"

fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=300)
fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.08, wspace=0.25, hspace=0.34)
fig.suptitle(
    "Closing Walls 3 & 4: 3-State Mechanistic PDB Identifiability & Zero-Label Collision Routing",
    fontsize=13.5, fontweight="bold", y=0.965,
)

# ==============================================================================
# PANEL A: Wall 3 — Blind 3D PDB Contact Precision (<8 A, |i-j|>=6, ZERO PDB labels!)
# ==============================================================================
ax = axes[0, 0]
prots = ["GRB2_SH3", "PDZ3", "GB1"]
p_labels = ["GRB2-SH3\n(2VWF.pdb, 62k)\nmean-shift Top-20", "PDZ3\n(1BE9.pdb, 5k)\nvar-epist Top-20", "GB1\n(2QMT.pdb, 60k)\nvar-epist Top-20"]
audit_keys = ["pdb_contact_audit_mean_shift", "pdb_contact_audit_var_epistasis", "pdb_contact_audit_var_epistasis"]

v_bg = [100.0 * w3["proteins"][p]["methods"]["ITSA_2State_Pairs"][ak]["bg_contact_rate"] for p, ak in zip(prots, audit_keys)]
v_2s = [100.0 * w3["proteins"][p]["methods"]["ITSA_2State_Pairs"][ak]["top20_ranked"]["precision"] for p, ak in zip(prots, audit_keys)]
v_hb = [100.0 * w3["proteins"][p]["methods"]["ITSA_2State_Plus_HubPeel"][ak]["top20_ranked"]["precision"] for p, ak in zip(prots, audit_keys)]
v_3s = [100.0 * w3["proteins"][p]["methods"]["ITSA_3State_Mechanistic"][ak]["top20_ranked"]["precision"] for p, ak in zip(prots, audit_keys)]
p_3s = [w3["proteins"][p]["methods"]["ITSA_3State_Mechanistic"][ak]["top20_ranked"]["fisher_p"] for p, ak in zip(prots, audit_keys)]

x = np.arange(len(prots))
w = 0.20
b0 = ax.bar(x - 1.5 * w, v_bg, width=w, color=C_GRAY, alpha=0.75, label="Random Pair Background (<8 Å)")
b1 = ax.bar(x - 0.5 * w, v_2s, width=w, color=C_RED, alpha=0.90, label="ITSA 2-State + Pairs (Old Wall 3)")
b2 = ax.bar(x + 0.5 * w, v_hb, width=w, color=C_AMBER, alpha=0.90, label="ITSA 2-State + HubPeel")
b3 = ax.bar(x + 1.5 * w, v_3s, width=w, color=C_TEAL, alpha=0.95, label="ITSA 3-State Mechanistic (New)")

for bar, val in zip(b1, v_2s):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=8.0, color=C_RED, fontweight="bold")
for bar, val, pv in zip(b3, v_3s, p_3s):
    pstr = f"p={pv:.1e}" if pv < 0.01 else f"p={pv:.3f}"
    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}%\n({pstr})", ha="center", va="bottom", fontsize=7.6, color=C_TEAL, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(p_labels, fontsize=8.6)
ax.set_ylim(0, 110)
ax.set_ylabel("Blind 3D PDB Contact Precision (<8 Å, %)")
ax.set_title("A. Wall 3: 3-State Physics Flips Blind 3D PDB Contact Recovery")
ax.legend(loc="upper left", fontsize=8.0)
ax.text(
    0.98, 0.96,
    "ZERO PDB supervision!\n• GRB2: 15% -> 50% (3.3×)\n• PDZ3: 25% -> 55% (2.2×)\n• Permuted Null: 0/3 FP (0%)",
    transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CED4DA"),
)

# ==============================================================================
# PANEL B: Wall 3 — Causal Unseen-Double Rare RMSE & Blind Ligand-Interface AUROC
# ==============================================================================
ax = axes[0, 1]
rare_2s = [w3["proteins"][p]["methods"]["ITSA_2State_Pairs"]["rare_rmse"] for p in prots]
rare_3s = [w3["proteins"][p]["methods"]["ITSA_3State_Mechanistic"]["rare_rmse"] for p in prots]
lig_auc = [w3["proteins"][p]["methods"]["ITSA_3State_Mechanistic"]["blind_ligand_interface_audit"]["auroc"] for p in prots]

pos_l = np.array([0.0, 1.0, 2.0])
wl = 0.34
r1 = ax.bar(pos_l - wl / 2, rare_2s, width=wl, color=C_RED, alpha=0.85, label="2-State Rare-Epistatic RMSE")
r2 = ax.bar(pos_l + wl / 2, rare_3s, width=wl, color=C_TEAL, alpha=0.92, label="3-State Rare-Epistatic RMSE")
for bar, val in zip(r1, rare_2s):
    ax.text(bar.get_x() + bar.get_width() / 2 - 0.04, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8)
for bar, val in zip(r2, rare_3s):
    ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)

ax.axvline(2.75, color="#ADB5BD", linestyle=":", linewidth=1.2)
pos_r = np.array([3.4, 4.3, 5.2])
b_lig = ax.bar(pos_r, lig_auc, width=0.58, color=C_BLUE, alpha=0.88, hatch="//", edgecolor="#222222", linewidth=0.6, label="Blind Ligand-Interface AUROC (<6 Å)")
ax.plot([3.0, 5.6], [0.5, 0.5], color=C_GRAY, linestyle="--", linewidth=1.1)
for bar, val in zip(b_lig, lig_auc):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_BLUE)

ax.set_xticks(list(pos_l) + list(pos_r))
ax.set_xticklabels(["GRB2\n(62k)", "PDZ3\n(5k)", "GB1\n(60k)", "GRB2\nLig B", "PDZ3\nLig B", "GB1\nFc A"], fontsize=8.4)
ax.set_ylim(0, 1.18)
ax.set_ylabel("Rare Epistatic RMSE (Left) / Blind AUROC (Right)")
ax.set_title("B. Wall 3: Rare-Epistasis Drop & Blind Ligand-Interface Discovery")
ax.legend(loc="upper right", fontsize=8.0)
ax.text(
    0.02, 0.96,
    "Causal R²: GRB2 0.856, GB1 0.944\n(PDZ3 small-N trade-off: 0.704 vs 0.726)",
    transform=ax.transAxes, ha="left", va="top", fontsize=7.9,
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8E7", edgecolor="#E69F00"),
)

# ==============================================================================
# PANEL C: Wall 4 — Real Human K562 lentiMPRA Zero-Label Compute-vs-R2 Pareto
# ==============================================================================
ax = axes[1, 0]
d2 = w4["domain2_k562_lentimpra"]["routers"]
styles = [
    ("Random_Routing", "Random Routing", C_GRAY, "--", "o"),
    ("Magnitude_Routing", "Magnitude |f_crystal|", C_AMBER, "-.", "s"),
    ("Epistemic_Only", "Epistemic Committee Only", C_BLUE, ":", "^"),
    ("ZeroLabel_ITSA_CollisionRouter", "Zero-Label ITSA CollisionRouter", C_TEAL, "-", "D"),
    ("Oracle_UpperBound", "Oracle Error Upper Bound", C_DARK, "--", None),
]
for key, lab, col, ls, mk in styles:
    pts = d2[key]["curve"]
    xs = [100.0 * p["budget"] for p in pts]
    ys = [p["r2"] for p in pts]
    lw = 2.6 if key == "ZeroLabel_ITSA_CollisionRouter" else 1.6
    ax.plot(xs, ys, label=f"{lab} (AURC={d2[key]['aurc_r2']:.3f})", color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw)

ax.set_xlim(0, 100)
ax.set_ylim(0.22, 0.55)
ax.set_xlabel("% Test Sequences Escalated to Heavy CNN (93.7× Compute)")
ax.set_ylabel("Official Fold-10 Held-Out Test $R^2$")
ax.set_title("C. Wall 4: Real Human K562 Zero-Label Collision Routing")
ax.legend(loc="lower right", fontsize=8.0)
ax.text(
    0.98, 0.96,
    "Zero labels at routing time!\nBeats ALL zero-label baselines:\n@20% budget: R²=0.266 vs 0.254 Random\n& lowest cat err (7.9%) / top10 RMSE",
    transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
    bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8F9FA", edgecolor="#CED4DA"),
)

# ==============================================================================
# PANEL D: Wall 4 — Real Mozart/Haydn Music Token Routing + PWM500 Rare-Switch Routing
# ==============================================================================
ax = axes[1, 1]
d3 = w4["domain3_mozart_haydn_music"]["routers"]
styles_m = [
    ("Random_Routing", "Random Token Routing", C_GRAY, "--", "o"),
    ("Entropy_Only", "Predictive Entropy Only", C_AMBER, "-.", "s"),
    ("Autoseed_Crater_Only", "Signed Autoseed Crater Only", C_BLUE, ":", "^"),
    ("ZeroLabel_ITSA_CollisionRouter", "Zero-Label ITSA CollisionRouter", C_TEAL, "-", "D"),
]
for key, lab, col, ls, mk in styles_m:
    pts = d3[key]["curve"]
    xs = [100.0 * p["budget"] for p in pts]
    ys = [p["bpe"] for p in pts]
    lw = 2.6 if key == "ZeroLabel_ITSA_CollisionRouter" else 1.6
    ax.plot(xs, ys, label=f"{lab} (@30%: {100*d3[key]['gain_captured_at_30pct']:.1f}% gain)", color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw)

ax.set_xlim(0, 100)
ax.set_ylim(3.275, 3.368)
ax.set_xlabel("% Test Tokens Escalated to 43.7k GRU LM (172.7× Params)")
ax.set_ylabel("Held-Out Test NLL (bits/event, Lower = Better)")
ax.set_title("D. Wall 4: Mozart & Haydn Zero-Label Token Routing (18.5k Tokens)")
ax.legend(loc="upper right", fontsize=7.9)
ax.text(
    0.02, 0.06,
    "Music @30% budget: 48.9% of full GRU gain\n(1.58× vs Random 30.9%, 1.42× vs Entropy 34.4%)\nPWM500 Epistatic Detection AUROC: 0.612 vs 0.533\n@30% budget rare_RMSE=1.322 (beats 100% heavy 1.331!)",
    transform=ax.transAxes, ha="left", va="bottom", fontsize=7.8,
    bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8F9FA", edgecolor="#CED4DA"),
)

out_png = BASE / "figures" / "wall3_wall4_mechanistic_and_zerolabel.png"
out_pdf = BASE / "figures" / "wall3_wall4_mechanistic_and_zerolabel.pdf"
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
plt.close(fig)
print(f"Saved {out_png} and {out_pdf}")
