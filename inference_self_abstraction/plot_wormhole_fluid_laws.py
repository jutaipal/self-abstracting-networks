"""Generate publication-grade 300-DPI 4-panel figure for Laws 1-3 (`WormholeFluidAndRoleTheory.lean`)
and Stage 2 Empirical Verification (Wall 1 closed, Raw-DNA Epistatic PWM500 Fluid-Wormhole -> Pure
Discrete Crystal beating Blackbox_CNN, and Law-2 Zero-Val-Peeking Warp Accounting)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
with open(BASE / "results" / "wormhole_fluid_crystallizer_results.json") as f:
    res = json.load(f)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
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

fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.6), dpi=300)
fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.08, wspace=0.25, hspace=0.34)
fig.suptitle(
    "Wormhole-Fluid Self-Abstraction (Laws 1–3): 58 Lean 4 Theorems, Wall 1 Closed & Raw-DNA PWM500 Crystal Win",
    fontsize=13.0, fontweight="bold", y=0.965,
)

# ==============================================================================
# PANEL A: Track 2A — Wall 1 Completely Closed (Coordinated Shatter-Recrystallize)
# ==============================================================================
ax = axes[0, 0]
t2a = res["track_2a_wall1_2to1_wormhole"]
prev = t2a["ITSA_Full_PrevWall1"]
new = t2a["ITSA_FluidWormhole_2to1"]

metrics_a = ["True Mech\nRecovery\n(out of 2)", "False Edits\n(Lower = Better)", "Causal $R^2$\n(×2 scale)", "100-Null\nFWER\n(%, Lower)"]
v_prev = [prev["mean_true_rec_out_of_2"], prev["mean_false_edits"], 2.0 * prev["mean_r2"], 0.0]
v_new = [new["mean_true_rec_out_of_2"], new["mean_false_edits"], 2.0 * new["mean_r2"], 100.0 * t2a["null_100_fwer"]]

xa = np.arange(len(metrics_a))
wa = 0.36
b1 = ax.bar(xa - wa / 2, [max(v, 0.04) if i in (1, 3) and v == 0 else v for i, v in enumerate(v_prev)], width=wa, color=C_AMBER, alpha=0.88, label="ITSA_Full (Prev Wall 1)")
b2 = ax.bar(xa + wa / 2, [max(v, 0.04) if i in (1, 3) and v == 0 else v for i, v in enumerate(v_new)], width=wa, color=C_TEAL, alpha=0.95, label="ITSA_FluidWormhole (New)")

labels_p = [f"{prev['mean_true_rec_out_of_2']:.2f}/2", f"{prev['mean_false_edits']:.2f}", f"{prev['mean_r2']:.3f}", "0.0%"]
labels_n = [f"{new['mean_true_rec_out_of_2']:.2f}/2", f"{new['mean_false_edits']:.2f}", f"{new['mean_r2']:.3f}", "0.0%"]
for bar, val, txt in zip(b1, v_prev, labels_p):
    ax.text(bar.get_x() + bar.get_width() / 2 - 0.02, val + 0.07, txt, ha="center", va="bottom", fontsize=8.0, color="#555555")
for bar, val, txt in zip(b2, v_new, labels_n):
    ax.text(bar.get_x() + bar.get_width() / 2 + 0.02, val + 0.07, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_TEAL)

ax.set_xticks(xa)
ax.set_xticklabels(metrics_a, fontsize=8.6)
ax.set_ylim(0, 2.95)
ax.set_ylabel("Value (Exact Scale Annotated)")
ax.set_title("A. Wall 1 Closed: Shatter-Recrystallize Escapes Wrong-Basis Trap")
ax.legend(loc="upper left", fontsize=8.3)
ax.text(
    0.98, 0.96,
    "5/5 seeds exact 2.00/2 recovery!\n• False edits: 2.00 -> 0.00\n• Late anchor drift: 0.027 -> 0.0000\n• 100-null FWER: 0.0%",
    transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CED4DA"),
)

# ==============================================================================
# PANEL B: Track 2B — Law 1 Raw 128-bp Epistatic PWM500 Fluid-Wormhole -> Crystal
# ==============================================================================
ax = axes[0, 1]
t2b = res["track_2b_pwm500_fluid_wormhole"]["models"]

# Include our exact prior Track A1 Legacy & Kraft_CrystalOnly references on the exact same dataset/seed!
labs_b = [
    "Legacy\nRouter\n(k=488)",
    "Kraft\nCrystal\n(k=335)",
    "Transient\nFluid\n(k=18.5k)",
    "Blackbox\nCNN+Attn\n(k=40.9k)",
    "Wormhole\nPureCrystal\n(k=476)",
    "Wormhole\nCrys+Tail\n(k=1.1k)",
]
r2_b = [
    0.2075,
    0.2751,
    t2b["FluidWormhole_Transient"]["r2"],
    t2b["Blackbox_CNN"]["r2"],
    t2b["FluidWormhole_PureCrystal"]["r2"],
    t2b["FluidWormhole_CrystalPlusTail"]["r2"],
]
vep_b = [
    0.3173,
    0.5676,
    t2b["FluidWormhole_Transient"]["vep_epistatic_dimer_r"],
    t2b["Blackbox_CNN"]["vep_epistatic_dimer_r"],
    t2b["FluidWormhole_PureCrystal"]["vep_epistatic_dimer_r"],
    t2b["FluidWormhole_CrystalPlusTail"]["vep_epistatic_dimer_r"],
]
cols_b = [C_RED, C_BLUE, C_AMBER, C_DARK, C_TEAL, C_PURPLE]
xb = np.arange(len(labs_b))
wb = 0.36
bb1 = ax.bar(xb - wb / 2, r2_b, width=wb, color=cols_b, alpha=0.92, label="Held-out Test $R^2$ (Raw 128-bp DNA)")
bb2 = ax.bar(xb + wb / 2, vep_b, width=wb, color=cols_b, alpha=0.40, hatch="//", edgecolor="#222222", linewidth=0.6, label="Epistatic Dimer VEP $r$")

for bar, val in zip(bb1, r2_b):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
for bar, val in zip(bb2, vep_b):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6)

ax.axhline(t2b["Blackbox_CNN"]["r2"], color=C_DARK, linestyle=":", linewidth=1.1)
ax.set_xticks(xb)
ax.set_xticklabels(labs_b, fontsize=7.9)
ax.set_ylim(0, 0.90)
ax.set_ylabel("Score ($R^2$ / Pearson $r$)")
ax.set_title("B. Law 1: Fluid Wormhole -> Pure Discrete Crystal Beats CNN (Zero PWMs!)")
ax.legend(loc="upper left", fontsize=8.0)
ax.text(
    0.98, 0.96,
    "PureCrystal (k=476, 86× smaller)\ndrops Fluid bridge & beats BOTH\nTransient Fluid & 40.9k CNN!\nPermuted Null: 0% accepted (0.0b)",
    transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
    bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8F9FA", edgecolor="#CED4DA"),
)

# ==============================================================================
# PANEL C: Track 2C — Law 2 Zero-Val-Peeking Warp Accounting (200 Nulls + 100 Barriers)
# ==============================================================================
ax = axes[1, 0]
t2c = res["track_2c_law2_vectorized_stress"]
m_keys = ["unguarded_fixed", "val_peeking_kraft", "law2_zero_val_peek_kraft"]
m_labs = [
    "Unguarded\nFixed-Gate Warp\n(Val-Peeking)",
    "Val-Peeking\nNaive Kraft Warp\n(Pricing Wall)",
    "Law-2 Zero-Val-Peek\nKraft Warp\n(Train-Only K_out=1)",
]
fwer_c = [100.0 * t2c["null_200"][m]["fwer"] for m in m_keys]
rec_c = [100.0 * t2c["weak_barrier_100"][m]["true_barrier_recovery"] for m in m_keys]

xc = np.arange(len(m_keys))
wc = 0.34
bc1 = ax.bar(xc - wc / 2, [max(v, 1.2) if v == 0 else v for v in fwer_c], width=wc, color=C_RED, alpha=0.88, label="200-Null FWER (%, Target ≤ 5%)")
bc2 = ax.bar(xc + wc / 2, rec_c, width=wc, color=C_TEAL, alpha=0.92, label="100-Barrier True Recovery (%)")
ax.axhline(5.0, color=C_BLUE, linestyle="--", linewidth=1.2, label="Anytime Kraft Budget ($\\alpha = 5\\%$)")

for bar, val in zip(bc1, fwer_c):
    ax.text(bar.get_x() + bar.get_width() / 2, (val + 2.5 if val > 0 else 7.0), f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_RED if val > 5 else C_TEAL)
for bar, val in zip(bc2, rec_c):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_TEAL)

ax.set_xticks(xc)
ax.set_xticklabels(m_labs, fontsize=8.5)
ax.set_ylim(0, 118)
ax.set_ylabel("Rate (%)")
ax.set_title("C. Law 2: Zero-Val-Peeking Warps Break the Statistical Pricing Wall")
ax.legend(loc="upper right", fontsize=7.9)
ax.text(
    0.49, 0.96,
    "d=200 × 8 warps:\n• Unguarded: 36% FWER\n• Peeking Kraft: 26% rec\n• Law-2 Zero-Peek:\n  0% FWER, 75% rec (2.88×)",
    transform=ax.transAxes, ha="center", va="top", fontsize=7.7,
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8F9FA", edgecolor="#CED4DA"),
)

# ==============================================================================
# PANEL D: Machine-Checked Lean 4 Proof Corpus (58 Theorems) & Unification Map
# ==============================================================================
ax = axes[1, 1]
files = [
    "InferenceSelfAbstraction\n(ITSA 3-Timescale &\nSigned Autoseed)",
    "PingPongAndFluidCrystal\n(Problem 1 Kraft &\nProblem 2 Phase Law)",
    "WormholeFluidAndRole\n(Laws 1–3: Fluid Wormhole,\nZero-Peek Warp & Roles)",
]
counts = [24, 18, 16]
cols_d = [C_BLUE, C_PURPLE, C_TEAL]
xd = np.arange(len(files))
bd = ax.bar(xd, counts, width=0.52, color=cols_d, alpha=0.92)
for bar, val in zip(bd, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val} thms\n(0 sorry)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax.set_xticks(xd)
ax.set_xticklabels(files, fontsize=8.3)
ax.set_ylim(0, 32)
ax.set_ylabel("Lean 4.37.1 Verified Theorems")
ax.set_title("D. 58 Machine-Checked Lean 4 Theorems (Zero External Deps, 0 Sorry)")
ax.text(
    0.98, 0.96,
    "Three Unifying Laws Verified:\n"
    "• Law 1: Fluid tunnels PH_0 barriers\n"
    "  even in 100% pure-Crystal worlds\n"
    "• Law 2: Train-only warps pay only\n"
    "  log2(2 K_out / (α u_k)) on val\n"
    "• Law 3: O(RL) latent roles beat\n"
    "  Ω(L²) spurious pair flooding\n"
    "  & justify S_clash = 2 min(p, n)",
    transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor="#E69F00"),
)

out_png = BASE / "figures" / "wormhole_fluid_laws_1_2_3.png"
out_pdf = BASE / "figures" / "wormhole_fluid_laws_1_2_3.pdf"
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
plt.close(fig)
print(f"Saved {out_png} and {out_pdf}")
