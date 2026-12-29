"""Generate publication-grade 300-DPI 4-panel figure for Track A (Epistatic PWM500)
and Track B (`autoseed_graph` Mozart & Haydn String Quartets)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "runs" / "complex_pwm500_music"

with open(OUT_DIR / "pwm500_epistatic_kraft_fluid_results.json", "r", encoding="utf-8") as f:
    pwm = json.load(f)
with open(OUT_DIR / "music_autoseed_kraft_fluid_results.json", "r", encoding="utf-8") as f:
    mus = json.load(f)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

# Colorblind-safe Okabe-Ito palette
C_GRAY = "#6C757D"
C_RED = "#D55E00"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_DARK = "#2B2D42"

fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=300)
fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.08, wspace=0.25, hspace=0.34)
fig.suptitle(
    "Non-Additive Complex Benchmarks: Real-JASPAR2024 Epistatic PWM500 & autoseed_graph Mozart/Haydn Quartets",
    fontsize=13.5, fontweight="bold", y=0.965,
)

# ==============================================================================
# PANEL A: Track A1 — Raw 128-bp DNA Epistatic PWM500 (628 Real JASPAR PWMs)
# ==============================================================================
ax = axes[0, 0]
a1 = pwm["track_a1_raw_dna"]["models"]
labels_a = [
    "Legacy\nRouter\n(k=488)",
    "Kraft\nCrystalOnly\n(k=335)",
    "Kraft\nFluidConv\n(k=351)",
    "Kraft\nFluidAuto\n(k=355)",
    "Blackbox\nCNN+Attn\n(k=40.9k)",
]
keys_a = ["Legacy_Router", "Kraft_CrystalOnly", "Kraft_FluidConv", "Kraft_FluidAuto", "Blackbox_CNN"]
r2_a = [a1[k]["r2"] for k in keys_a]
vep_a = [a1[k]["vep_epistatic_dimer_r"] for k in keys_a]

x = np.arange(len(labels_a))
w = 0.36
b1 = ax.bar(x - w / 2, r2_a, width=w, color=[C_RED, C_BLUE, C_TEAL, C_PURPLE, C_DARK], alpha=0.92, label="Held-out Test $R^2$")
b2 = ax.bar(x + w / 2, vep_a, width=w, color=[C_RED, C_BLUE, C_TEAL, C_PURPLE, C_DARK], alpha=0.42, hatch="//", edgecolor="#222222", linewidth=0.7, label="Epistatic Dimer VEP $r$")

for bar, val in zip(b1, r2_a):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
for bar, val in zip(b2, vep_a):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.014, f"{val:.2f}", ha="center", va="bottom", fontsize=8.2, color="#222222")

ax.axhline(a1["Additive_Oracle_Ceiling"]["r2"], color=C_GRAY, linestyle="--", linewidth=1.2, label="Additive Oracle $R^2$ Ceiling (0.521, true 628 counts)")
ax.set_xticks(x)
ax.set_xticklabels(labels_a, fontsize=8.8)
ax.set_ylim(0, 0.85)
ax.set_ylabel("Score ($R^2$ / Pearson $r$)")
ax.set_title("A. Raw 128-bp DNA Epistatic PWM500 (71.6% Epistatic Var)")
ax.legend(loc="upper left", fontsize=8.3)
ax.text(
    0.98, 0.96,
    "Kraft Crystal: 1.79× higher\nepistatic VEP r vs Legacy\nFluidConv: 93% of BB R²\nwith 117× fewer params",
    transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CED4DA"),
)

# ==============================================================================
# PANEL B: Track A2 (628-PWM Scan Epistatic PWM500) + OOD ITSA Shift Recovery
# ==============================================================================
ax = axes[0, 1]
a2 = pwm["track_a2_628pwm_scan"]["models"]
itsa1 = pwm["track_a1_raw_dna"]["itsa_deployment"]

# Left group: Track A2 Test R2 (4 bars); Right group: Track A1 OOD ITSA Frozen vs Adapted (3 pairs -> show Kraft_FluidConv & Kraft_CrystalOnly!)
pos_left = np.array([0.0, 0.95, 1.9, 2.85])
vals_left = [
    a2["Additive_628Scan_Ridge"]["r2"],
    a2["Kraft_Crystal_Epistatic"]["r2"],
    a2["Legacy_Fixed_Epistatic"]["r2"],
    a2["Kraft_Crystal_Plus_FluidRidge"]["r2"],
]
cols_left = [C_GRAY, C_BLUE, C_RED, C_TEAL]
bars_l = ax.bar(pos_left, vals_left, width=0.68, color=cols_left, alpha=0.92)
for bar, val, extra in zip(
    bars_l,
    vals_left,
    ["cat 41.0%", "k=10", "k=13", "cat 34.1%\n+0.131 R²"],
):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.text(bar.get_x() + bar.get_width() / 2, 0.03, extra, ha="center", va="bottom", fontsize=7.6, color="white", fontweight="bold")

# Divider
ax.axvline(3.65, color="#ADB5BD", linestyle=":", linewidth=1.2)

# Right group: OOD Shift ITSA (Frozen vs Online Kraft-ITSA)
pos_r = np.array([4.35, 5.45])
froz_r = [itsa1["Kraft_CrystalOnly"]["ood_shift"]["frozen_r2"], itsa1["Kraft_FluidConv"]["ood_shift"]["frozen_r2"]]
adap_r = [itsa1["Kraft_CrystalOnly"]["ood_shift"]["itsa_r2"], itsa1["Kraft_FluidConv"]["ood_shift"]["itsa_r2"]]
w_r = 0.36
bf = ax.bar(pos_r - w_r / 2, froz_r, width=w_r, color=C_AMBER, alpha=0.75, label="OOD Frozen")
ba = ax.bar(pos_r + w_r / 2, adap_r, width=w_r, color=C_TEAL, alpha=0.95, hatch="..", edgecolor="#111111", linewidth=0.6, label="OOD + Online ITSA")
for bar, val in zip(bf, froz_r):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8.2)
for bar, val in zip(ba, adap_r):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax.set_xticks(list(pos_left) + list(pos_r))
ax.set_xticklabels([
    "Add 628\nRidge\n(Ceiling)",
    "Kraft\nCrystal\n(9 terms)",
    "Legacy\nFixed\n(12 terms)",
    "Kraft +\nFluid\nRidge",
    "OOD:\nCrystal\nITSA",
    "OOD:\nFluidConv\nITSA",
], fontsize=8.3)
ax.set_ylim(0, 0.59)
ax.set_ylabel("Held-Out Test / OOD Stream $R^2$")
ax.set_title("B. 628-PWM Scan Epistasis (Left) & Causal OOD ITSA (Right)")
ax.legend(loc="upper right", fontsize=8.3)
ax.text(
    0.02, 0.96,
    "Track A2 recovers rare 3.7% E3 switch\n& beats Additive Ceiling by +0.131 R²",
    transform=ax.transAxes, ha="left", va="top", fontsize=8.0,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CED4DA"),
)

# ==============================================================================
# PANEL C: Track B — autoseed_graph Mozart & Haydn String Quartets
# ==============================================================================
ax = axes[1, 0]
m_moz = mus["composers"]["Mozart"]["models"]
m_hay = mus["composers"]["Haydn"]["models"]
it_moz = mus["composers"]["Mozart"]["itsa_deployment"]["real_test_movements"]
it_hay = mus["composers"]["Haydn"]["itsa_deployment"]["real_test_movements"]

# Plot NLL gain over Order-1 Bigram ceiling (bits/event, higher = better!)
# For Online ITSA on movements, show its gain over Bigram via (Kraft_Crystal gain + |itsa_delta_bpe|) annotated clearly as movement-stream ITSA!
cats_c = [
    "Autoseed\nOneShot\n(4 rules)",
    "Legacy\nFixedGate\n(80% Null FP!)",
    "Kraft\nCrystal\n(0% Null FP)",
    "Kraft +\nFluidLM\n(Problem 2)",
    "Causal\nGRU LM\n(43.7k p)",
    "Kraft +\nOnline ITSA\n(Movements)",
]
moz_g = [
    m_moz["Autoseed_OneShot_Graph"]["gain_vs_bigram_bpe"],
    m_moz["Legacy_FixedGate_ASE"]["gain_vs_bigram_bpe"],
    m_moz["Kraft_Autoseed_Crystal"]["gain_vs_bigram_bpe"],
    m_moz["Kraft_Crystal_Plus_FluidLM"]["gain_vs_bigram_bpe"],
    m_moz["Causal_Neural_GRU_LM"]["gain_vs_bigram_bpe"],
    m_moz["Kraft_Autoseed_Crystal"]["gain_vs_bigram_bpe"] - it_moz["delta_bpe"],
]
hay_g = [
    m_hay["Autoseed_OneShot_Graph"]["gain_vs_bigram_bpe"],
    m_hay["Legacy_FixedGate_ASE"]["gain_vs_bigram_bpe"],
    m_hay["Kraft_Autoseed_Crystal"]["gain_vs_bigram_bpe"],
    m_hay["Kraft_Crystal_Plus_FluidLM"]["gain_vs_bigram_bpe"],
    m_hay["Causal_Neural_GRU_LM"]["gain_vs_bigram_bpe"],
    m_hay["Kraft_Autoseed_Crystal"]["gain_vs_bigram_bpe"] - it_hay["delta_bpe"],
]

xc = np.arange(len(cats_c))
wc = 0.36
bm = ax.bar(xc - wc / 2, moz_g, width=wc, color=C_BLUE, alpha=0.88, label="Mozart Quartets (16/5/6 split)")
bh = ax.bar(xc + wc / 2, hay_g, width=wc, color=C_TEAL, alpha=0.88, label="Haydn Quartets (30/10/10 split)")

for bar, val in zip(bm, moz_g):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"+{val:.3f}", ha="center", va="bottom", fontsize=7.6, rotation=0)
for bar, val in zip(bh, hay_g):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"+{val:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

ax.axhline(0.0, color="#222222", linewidth=0.9)
ax.set_xticks(xc)
ax.set_xticklabels(cats_c, fontsize=8.1)
ax.set_ylim(0, 0.255)
ax.set_ylabel("NLL Gain Over Order-1 Bigram Ceiling (bits/event)")
ax.set_title("C. autoseed_graph Music: Mozart & Haydn Quartets (Zero Leakage)")
ax.legend(loc="upper left", fontsize=8.4)
ax.text(
    0.02, 0.78,
    "Haydn Kraft+FluidLM (4.7k k_eff)\nbeats 43.7k GRU (+0.196 vs +0.164b)\nMozart (smaller N): stays Crystal\nComposer AUROC: 0.610 -> 0.622",
    transform=ax.transAxes, ha="left", va="top", fontsize=7.9,
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CED4DA"),
)

# ==============================================================================
# PANEL D: Null-Control Family-Wise Error & False-Switch Calibration (%)
# ==============================================================================
ax = axes[1, 1]
null_labels = [
    "Music Train\nLegacy Fixed\n(10 corpora)",
    "Music Train\nKraft Guard\n(10 corpora)",
    "Music ITSA\nFluidSwitch\n(100 movs)",
    "PWM500 DNA\nKraft+Fluid\n(Perm Null)",
    "PWM500 IID\nOnline ITSA\n(Stat Null)",
    "PWM500 Scan\nKraft+Fluid\n(Perm Null)",
]
fwer_vals = [
    100.0 * mus["training_stationary_null_fwer"]["legacy_fwer"],
    100.0 * mus["training_stationary_null_fwer"]["kraft_fwer"],
    50.0 * (
        mus["composers"]["Mozart"]["itsa_deployment"]["stationary_null_movements"]["adapt_rate"]
        + mus["composers"]["Haydn"]["itsa_deployment"]["stationary_null_movements"]["adapt_rate"]
    ),
    0.0,  # verified: 0 terms, fl=False
    0.0,  # verified: 0 false promotions across all 3 models
    0.0,  # verified: 0 terms, 0 decoy FP, fl=False
]
cols_d = [C_RED, C_TEAL, C_TEAL, C_TEAL, C_TEAL, C_TEAL]
xd = np.arange(len(null_labels))
bd = ax.bar(xd, [max(v, 1.2) if v == 0.0 else v for v in fwer_vals], width=0.58, color=cols_d, alpha=0.9)
ax.axhline(5.0, color=C_BLUE, linestyle="--", linewidth=1.3, label="Theoretical Kraft Guarantee ($\\alpha = 5\\%$)")

for bar, val, note in zip(
    bd, fwer_vals,
    ["80%\n(35 FP rules)", "0%\n(0 FP)", "0%\n(0/100)", "0%\n(0 terms)", "0%\n(0/3)", "0%\n(0 terms)"],
):
    y_pos = val + 2.5 if val > 0 else 7.0
    ax.text(bar.get_x() + bar.get_width() / 2, y_pos, note, ha="center", va="bottom", fontsize=8.3,
            fontweight="bold", color=C_RED if val > 5.0 else C_TEAL)

ax.set_xticks(xd)
ax.set_xticklabels(null_labels, fontsize=7.9)
ax.set_ylim(0, 102)
ax.set_ylabel("False-Discovery / False-Switch Rate (%)")
ax.set_title("D. Strict Null Controls Across Both Complex Domains")
ax.legend(loc="upper right", fontsize=8.6)
ax.text(
    0.98, 0.78,
    "Honest Boundary (F45):\n• Track A2: 2 paralogous JASPAR\n  motifs cross-fire on true DNA\n  (0 on permuted null)\n• Music ITSA fluid_shift improves\n  mean NLL (-0.09b) but raises\n  coda q99 (+1.1b)",
    transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF8E7", edgecolor="#E69F00"),
)

png_path = OUT_DIR / "complex_pwm500_music_kraft_fluid.png"
pdf_path = OUT_DIR / "complex_pwm500_music_kraft_fluid.pdf"
fig.savefig(png_path, dpi=300)
fig.savefig(pdf_path)
plt.close(fig)
print(f"Saved {png_path} and {pdf_path}")
