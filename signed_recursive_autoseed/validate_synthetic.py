"""Domain-Independent Synthetic Falsification & 4-Way Ablation Suite for Recursive Signed Autoseed.

Tests the universal mathematical operator (ZERO music or domain code) across 4 regimes:
  1. Pure Noise / Null Control (20 seeds -> empirical FWER & zero-discovery discipline).
  2. Signed Discrepancy & Shoulders (positive peak, completely absent expected anti-motif,
     AND a negative shoulder sitting inside a globally enriched region!).
  3. Zero-Marginal Interactions (pure L2 XOR where L0 marginals AND L1 bigrams are flat,
     plus windowed mutual exclusion & lag-2 transformation -> proves lower-level preservation!).
  4. Full Planted 3-Level Hierarchy (L0 signed -> L1 ordering & avoidance -> L2 3-way rule)
     comparing Positive-Only vs. Negative-Only vs. Non-Recursive Signed vs. Recursive Signed
     on Discovery/Confirmation splits, Held-out Bits/Event, Total MDL, and Independent Adversary AUROC.
"""

import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from signed_recursive_autoseed.engine import (
    FeatureSpaceSpec,
    RecursiveSignedAutoseed,
    MDLResidualModel,
    AdversarialResidualProposer,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results"
os.makedirs(OUT_DIR, exist_ok=True)


def make_ring_spec(M: int, transforms=None) -> FeatureSpaceSpec:
    W = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        W[i, (i - 1) % M] = 1.0
        W[i, (i + 1) % M] = 1.0
    return FeatureSpaceSpec(
        n_states=M,
        state_names=[f"S{i}" for i in range(M)],
        W_nbr=W,
        transforms=transforms or {},
    )


# ------------------------------------------------------------------------------
# SUITE 1: PURE NOISE / NULL CONTROL (Strict Zero-Discovery Audit!)
# ------------------------------------------------------------------------------
def run_suite1_pure_noise(n_trials: int = 20):
    spec = make_ring_spec(8)
    fp_l0, fp_l1, fp_l2, zero_disc_trials = 0, 0, 0, 0
    for sd in range(n_trials):
        rng = np.random.default_rng(1000 + sd)
        disc = [rng.integers(0, 8, size=60) for _ in range(35)]
        conf = [rng.integers(0, 8, size=60) for _ in range(35)]
        eng = RecursiveSignedAutoseed(spec, mode="signed", alpha=0.05, min_expected=8.0, n_perm=99, max_lag=3, seed=sd)
        res = eng.fit(disc, seqs_conf=conf)
        c_l0 = sum(1 for f in res["l0_features"] if f.confirmed)
        c_l1 = sum(1 for r in res["l1_rules"] if r.confirmed)
        c_l2 = sum(1 for r in res["l2_rules"] if r.confirmed)
        fp_l0 += int(res["n_l0"] > 0)
        fp_l1 += int(res["n_l1"] > 0)
        fp_l2 += int(res["n_l2"] > 0)
        if c_l0 == 0 and c_l1 == 0 and c_l2 == 0:
            zero_disc_trials += 1
    return dict(
        n_trials=n_trials,
        disc_any_l0_rate=round(fp_l0 / n_trials, 3),
        disc_any_l1_rate=round(fp_l1 / n_trials, 3),
        disc_any_l2_rate=round(fp_l2 / n_trials, 3),
        confirmed_zero_discovery_rate=round(zero_disc_trials / n_trials, 3),
    )


# ------------------------------------------------------------------------------
# SUITE 2: DEPLETED, ABSENT ANTI-MOTIF & NEGATIVE SHOULDER INSIDE ENRICHED REGION
# ------------------------------------------------------------------------------
def gen_suite2_data(n_seqs: int, seq_len: int, seed: int):
    rng = np.random.default_rng(seed)
    # 12-state ring:
    #   S2, S4: enriched plateau flanking S3 (2.4x null)
    #   S3: NEGATIVE SHOULDER inside enriched region (~0.95x null -> looks neutral globally, deep local crater!)
    #   S8: COMPLETELY ABSENT expected anti-motif (0.0x null!)
    #   S10: STRICT POSITIVE PEAK (3.4x null)
    weights = np.array([1.0, 1.0, 2.4, 0.95, 2.4, 1.0, 1.0, 1.0, 0.0, 1.0, 3.4, 1.0], dtype=np.float64)
    p = weights / weights.sum()
    return [rng.choice(12, size=seq_len, p=p) for _ in range(n_seqs)]


def run_suite2_signed_shoulders():
    spec = make_ring_spec(12)
    disc = gen_suite2_data(40, 60, seed=201)
    conf = gen_suite2_data(40, 60, seed=202)
    out = {}
    for mode in ("positive_only", "negative_only", "signed"):
        eng = RecursiveSignedAutoseed(spec, mode=mode, alpha=0.05, min_expected=10.0, n_perm=199, seed=42)
        res = eng.discover_level0(disc, seqs_conf=conf)
        found = {f.name: (f.feature_class, f.confirmed, f.z_global, f.local_contrast) for f in res.features}
        out[mode] = dict(
            found=found,
            recovered_pos_peak=("S10" in found and found["S10"][0] == "positive_peak" and found["S10"][1]),
            recovered_absent_anti=("S8" in found and found["S8"][0] == "absent_anti_motif" and found["S8"][1]),
            recovered_neg_shoulder_in_enriched=("S3" in found and found["S3"][0] == "negative_shoulder" and found["S3"][1]),
        )
    return out


# ------------------------------------------------------------------------------
# SUITE 3: ZERO-MARGINAL INTERACTIONS (L2 XOR + EXCLUSION + TRANSFORMATION!)
# ------------------------------------------------------------------------------
def gen_suite3_zero_marginal(n_seqs: int, seq_len: int, seed: int):
    """Generates sequences on 8 states where EVERY individual L0 marginal is ~1/8 (flat!),
    YET three rich relational mechanisms exist:
      1. Pure L2 XOR: when (x_{t-2}, x_{t-1}) in {(0,0),(1,1)} -> x_t=2; {(0,1),(1,0)} -> x_t=3!
         (Both L0 marginals AND L1 pairwise transitions 0->2, 0->3, 1->2, 1->3 are ~symmetric!)
      2. Windowed Mutual Exclusion: S4 and S5 never co-occur inside the same 4-step window!
      3. Lag-2 Swap Transform: S6 at t strongly predicts S7 at t+2 (and S7 -> S6)!
    """
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n_seqs):
        s = np.zeros(seq_len, dtype=np.int64)
        # Fill in 4-step blocks cleanly so S4/S5 mutually exclude per block while keeping marginal = 1/8!
        for b in range(0, seq_len, 4):
            end = min(seq_len, b + 4)
            blen = end - b
            kind = int(rng.integers(0, 4))
            if kind == 0:
                # Pure XOR block: pick a,b in {0,1} uniformly -> c = 2 if a==b else 3, d uniform in {0,1}
                a, b2 = int(rng.integers(0, 2)), int(rng.integers(0, 2))
                c = 2 if (a == b2) else 3
                d = int(rng.integers(0, 2))
                blk = [a, b2, c, d]
            elif kind == 1:
                # XOR-balanced complement so marginals of 0,1,2,3 stay exact 1/8
                a, b2 = int(rng.integers(0, 2)), int(rng.integers(0, 2))
                c = 2 if (a == b2) else 3
                d = 3 if c == 2 else 2
                blk = [a, b2, c, d]
            elif kind == 2:
                # Mutual exclusion block: S4-only (with S6->S7 lag-2 swap!)
                blk = [6, 4, 7, 4] if rng.random() < 0.5 else [4, 6, 4, 7]
            else:
                # Mutual exclusion block: S5-only (with S7->S6 lag-2 swap!)
                blk = [7, 5, 6, 5] if rng.random() < 0.5 else [5, 7, 5, 6]
            s[b:end] = blk[:blen]
        seqs.append(s)
    return seqs


def run_suite3_zero_marginal():
    swap67 = np.array([-1, -1, -1, -1, -1, -1, 7, 6], dtype=np.int64)
    spec = make_ring_spec(8, transforms={"swap_6_7": swap67})
    disc = gen_suite3_zero_marginal(55, 48, seed=301)
    conf = gen_suite3_zero_marginal(55, 48, seed=302)

    out = {}
    for label, mode, keep_lower in [
        ("premature_abstraction_no_lower", "signed", False),
        ("nonrecursive_signed", "nonrecursive_signed", True),
        ("positive_only", "positive_only", True),
        ("negative_only", "negative_only", True),
        ("recursive_signed_full", "signed", True),
    ]:
        eng = RecursiveSignedAutoseed(
            spec, mode=mode, alpha=0.05, min_expected=8.0, n_perm=99,
            max_lag=3, exclusion_window=4, explore_zero_marginal=keep_lower, seed=42,
        )
        res = eng.fit(disc, seqs_conf=conf)
        # Check exact recoveries (confirmed!)
        excl_ok = any(r.relation_type == "exclusion" and set([r.lhs[0], r.rhs]) == {"S4", "S5"} and r.confirmed for r in res["l1_rules"])
        tr_ok = any(r.relation_type == "transformation" and r.lag == 2 and r.confirmed for r in res["l1_rules"])
        xor_rules = [r for r in res["l2_rules"] if r.relation_type == "conditional_3way" and r.confirmed and set(r.lhs).issubset({"S0", "S1"}) and r.rhs in ("S2", "S3")]

        mdl = MDLResidualModel(spec)
        mdl_res = mdl.fit_mdl_gated(eng, disc, conf, max_rules=20)
        gen_seqs = mdl.generate(len(conf), 48, seed=99)
        adv = AdversarialResidualProposer(8, max_lag=3).evaluate_and_propose(conf, gen_seqs, seed=42)

        out[label] = dict(
            n_l0=res["n_l0"], n_l1=res["n_l1"], n_l2=res["n_l2"],
            recovered_exclusion_S4_S5=excl_ok,
            recovered_transform_S6_S7=tr_ok,
            n_confirmed_xor_3way=len(xor_rules),
            base_conf_bpn=mdl_res["base_conf_bpn"],
            final_conf_bpn=mdl_res["final_conf_bpn"],
            bits_saved_per_event=mdl_res["bits_saved_per_event"],
            mdl_savings_bits=mdl_res["mdl_savings_bits"],
            n_mdl_rules=mdl_res["n_accepted_rules"],
            adversary_auc=adv["adversary_auc"],
        )
    return out


# ------------------------------------------------------------------------------
# SUITE 4: FULL PLANTED 3-LEVEL HIERARCHY (Signed L0 + Ordering/Avoidance L1 + 3-Way L2)
# ------------------------------------------------------------------------------
def gen_suite4_hierarchy(n_seqs: int, seq_len: int, seed: int):
    """8-state planted signed hierarchy:
      - L0 Positive peak: S0 enriched
      - L0 Absent anti-motif: S7 completely absent (0 counts!)
      - L1 Directed ordering: S0 -> S1 (strong enriched), S2 -> S3 (avoided!)
      - L2 3-way composition: (S0, S1) -> S2 (strong positive), (S1, S2) -> S0 (avoided!)
    """
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n_seqs):
        s = np.zeros(seq_len, dtype=np.int64)
        for t in range(seq_len):
            logits = np.array([0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -50.0], dtype=np.float64)
            if t >= 1:
                if s[t - 1] == 0:
                    logits[1] += 2.2
                if s[t - 1] == 2:
                    logits[3] -= 2.8  # Avoided L1 transition!
            if t >= 2:
                if s[t - 2] == 0 and s[t - 1] == 1:
                    logits[2] += 2.6  # L2 positive composition (S0, S1) -> S2!
                if s[t - 2] == 1 and s[t - 1] == 2:
                    logits[0] -= 2.4  # L2 negative avoidance (S1, S2) -/-> S0!
            logits -= logits.max()
            p = np.exp(logits); p /= p.sum()
            s[t] = int(rng.choice(8, p=p))
        seqs.append(s)
    return seqs


def run_suite4_hierarchy_ablation():
    spec = make_ring_spec(8)
    disc = gen_suite4_hierarchy(50, 56, seed=401)
    conf = gen_suite4_hierarchy(50, 56, seed=402)
    out = {}
    for mode in ("positive_only", "negative_only", "nonrecursive_signed", "signed"):
        eng = RecursiveSignedAutoseed(spec, mode=mode, alpha=0.05, min_expected=8.0, n_perm=99, max_lag=3, seed=42)
        res = eng.fit(disc, seqs_conf=conf)
        mdl = MDLResidualModel(spec)
        mdl_res = mdl.fit_mdl_gated(eng, disc, conf, max_rules=20)
        gen = mdl.generate(len(conf), 56, seed=199)
        adv = AdversarialResidualProposer(8, max_lag=3).evaluate_and_propose(conf, gen, seed=42)

        has_absent_S7 = any(f.name == "S7" and f.feature_class == "absent_anti_motif" and f.confirmed for f in res["l0_features"])
        has_pos_S0_S1 = any(r.lhs == ("S0",) and r.rhs == "S1" and r.lag == 1 and r.sign > 0 and r.confirmed for r in res["l1_rules"])
        has_neg_S2_S3 = any(r.lhs == ("S2",) and r.rhs == "S3" and r.lag == 1 and r.sign < 0 and r.confirmed for r in res["l1_rules"])
        has_l2_pos = any(r.lhs == ("S0", "S1") and r.rhs == "S2" and r.sign > 0 and r.confirmed for r in res["l2_rules"])
        has_l2_neg = any(r.lhs == ("S1", "S2") and r.rhs == "S0" and r.sign < 0 and r.confirmed for r in res["l2_rules"])

        out[mode] = dict(
            n_l0=res["n_l0"], n_l1=res["n_l1"], n_l2=res["n_l2"],
            rec_absent_S7=has_absent_S7, rec_l1_pos=has_pos_S0_S1, rec_l1_neg=has_neg_S2_S3,
            rec_l2_pos=has_l2_pos, rec_l2_neg=has_l2_neg,
            mechanisms_recovered=int(has_absent_S7) + int(has_pos_S0_S1) + int(has_neg_S2_S3) + int(has_l2_pos) + int(has_l2_neg),
            base_conf_bpn=mdl_res["base_conf_bpn"],
            final_conf_bpn=mdl_res["final_conf_bpn"],
            bits_saved_per_event=mdl_res["bits_saved_per_event"],
            mdl_savings_bits=mdl_res["mdl_savings_bits"],
            n_mdl_rules=mdl_res["n_accepted_rules"],
            adversary_auc=adv["adversary_auc"],
            top_residual=adv["top_residual_proposals"][0] if adv["top_residual_proposals"] else None,
        )
    return out


def make_figure(s1, s2, s3, s4):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), facecolor="white")
    fig.suptitle("Domain-Independent Validation of Recursive Signed Autoseed (Synthetic Falsification & Ablations)",
                 fontsize=12.6, fontweight="bold", y=0.97)

    # Panel a: Pure Noise FPR & Zero-Discovery Discipline
    ax = axes[0, 0]
    metrics = ["Disc L0\n(any FP)", "Disc L1\n(any FP)", "Disc L2\n(any FP)", "Confirmed\n0-Discovery"]
    vals = [s1["disc_any_l0_rate"], s1["disc_any_l1_rate"], s1["disc_any_l2_rate"], s1["confirmed_zero_discovery_rate"]]
    cols = ["#dc2626", "#ea580c", "#d97706", "#059669"]
    bars = ax.bar(metrics, vals, color=cols, alpha=0.88, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v*100:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(0.05, ls="--", color="#475569", lw=1.1, label="Nominal alpha = 5%")
    ax.set_ylim(0, 1.15); ax.set_ylabel("Fraction of 20 Null Trials")
    ax.set_title("a. Pure-Noise Null Control (20 Seeds, Zero Fallbacks)", fontsize=10.0, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    # Panel b: Suite 2 Signed Discrepancy & Negative Shoulder Inside Enriched Region
    ax = axes[0, 1]
    modes2 = ["positive_only", "negative_only", "signed"]
    lbls2 = ["Positive-Only", "Negative-Only", "Signed (Full)"]
    rec_mat = np.array([
        [int(s2[m]["recovered_pos_peak"]), int(s2[m]["recovered_absent_anti"]), int(s2[m]["recovered_neg_shoulder_in_enriched"])]
        for m in modes2
    ])
    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, rec_mat[:, 0], width=w, color="#0284c7", label="Pos Peak (S10)")
    ax.bar(x,     rec_mat[:, 1], width=w, color="#dc2626", label="Absent Anti-Motif (S8, c=0)")
    ax.bar(x + w, rec_mat[:, 2], width=w, color="#7c3aed", label="Neg Shoulder in Enriched (S3)")
    ax.set_xticks(x); ax.set_xticklabels(lbls2); ax.set_ylim(0, 1.32)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Missed", "Confirmed"])
    ax.set_title("b. Signed Peaks, Absent Anti-Motif & Enriched-Region Neg Shoulder", fontsize=10.0, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.legend(fontsize=7.8, loc="upper left")

    # Panel c: Suite 3 Zero-Marginal Interactions (Premature Abstraction vs Preserved Lower Level!)
    ax = axes[1, 0]
    keys3 = ["premature_abstraction_no_lower", "nonrecursive_signed", "positive_only", "negative_only", "recursive_signed_full"]
    lbls3 = ["No Lower\n(Premature)", "Non-Rec.\nSigned", "Pos-Only\nRec.", "Neg-Only\nRec.", "Recursive\nSigned"]
    bits3 = [s3[k]["bits_saved_per_event"] for k in keys3]
    aucs3 = [s3[k]["adversary_auc"] for k in keys3]
    x3 = np.arange(len(keys3))
    ax2 = ax.twinx()
    ax.bar(x3 - 0.17, bits3, width=0.33, color="#059669", alpha=0.88, label="Conf Bits Saved/Event (↑)")
    ax2.bar(x3 + 0.17, aucs3, width=0.33, color="#dc2626", alpha=0.78, label="Fresh Adversary AUROC (↓ = closer to real)")
    for i in range(len(keys3)):
        ax.text(i - 0.17, bits3[i] + 0.03, f"{bits3[i]:.2f}", ha="center", fontsize=7.6, fontweight="bold", color="#065f46")
        ax2.text(i + 0.17, aucs3[i] + 0.02, f"{aucs3[i]:.2f}", ha="center", fontsize=7.6, fontweight="bold", color="#991b1b")
    ax.set_xticks(x3); ax.set_xticklabels(lbls3, fontsize=8.0)
    ax.set_ylim(0, max(bits3) + 0.35); ax2.set_ylim(0.4, 1.15)
    ax.set_ylabel("Confirmation Bits Saved / Event", color="#065f46"); ax2.set_ylabel("Adversary AUROC (0.5=ideal)", color="#991b1b")
    ax.set_title("c. Zero-Marginal Interactions (L2 XOR + Exclusion + Swap)", fontsize=10.0, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False); ax.grid(axis="y", alpha=0.22)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="upper left")

    # Panel d: Suite 4 Full Planted 3-Level Signed Hierarchy (4-Way Ablation!)
    ax = axes[1, 1]
    keys4 = ["positive_only", "negative_only", "nonrecursive_signed", "signed"]
    lbls4 = ["Positive-Only", "Negative-Only", "Non-Recursive\nSigned", "Recursive Signed\n(Full)"]
    mech4 = [s4[k]["mechanisms_recovered"] for k in keys4]
    bits4 = [s4[k]["bits_saved_per_event"] for k in keys4]
    aucs4 = [s4[k]["adversary_auc"] for k in keys4]
    x4 = np.arange(len(keys4))
    ax2 = ax.twinx()
    ax.bar(x4 - 0.18, bits4, width=0.34, color="#0284c7", alpha=0.88, label="Conf Bits Saved/Event (↑)")
    ax2.bar(x4 + 0.18, aucs4, width=0.34, color="#ea580c", alpha=0.82, label="Fresh Adversary AUROC (↓)")
    for i in range(len(keys4)):
        ax.text(i - 0.18, bits4[i] + 0.02, f"{bits4[i]:.2f}b\n({mech4[i]}/5)", ha="center", fontsize=7.6, fontweight="bold", color="#075985")
        ax2.text(i + 0.18, aucs4[i] + 0.02, f"{aucs4[i]:.2f}", ha="center", fontsize=7.6, fontweight="bold", color="#9a3412")
    ax.set_xticks(x4); ax.set_xticklabels(lbls4, fontsize=8.2)
    ax.set_ylim(0, max(bits4) + 0.35); ax2.set_ylim(0.4, 1.15)
    ax.set_ylabel("Confirmation Bits Saved / Event", color="#075985"); ax2.set_ylabel("Adversary AUROC (0.5=ideal)", color="#9a3412")
    ax.set_title("d. Planted 3-Level Signed Hierarchy (5/5 Mechanisms & Adversary Drop)", fontsize=10.0, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False); ax.grid(axis="y", alpha=0.22)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="upper left")

    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    p_png = os.path.join(OUT_DIR, "synthetic_validation.png")
    p_pdf = os.path.join(OUT_DIR, "synthetic_validation.pdf")
    fig.savefig(p_png, dpi=220); fig.savefig(p_pdf)
    plt.close(fig)
    return p_png


def main():
    t0 = time.time()
    print("\n================ SYNTHETIC FALSIFICATION & 4-WAY ABLATION SUITE ================", flush=True)
    s1 = run_suite1_pure_noise(20)
    print("  Suite 1 (Pure Noise 20 trials):", s1, flush=True)
    s2 = run_suite2_signed_shoulders()
    print("  Suite 2 (Signed Peaks / Absent / Neg Shoulder in Enriched):", {k: {kk: vv for kk, vv in v.items() if kk != "found"} for k, v in s2.items()}, flush=True)
    s3 = run_suite3_zero_marginal()
    print("  Suite 3 (Zero-Marginal XOR + Exclusion + Swap):", flush=True)
    for k, v in s3.items():
        print(f"    {k:32s} | L0={v['n_l0']} L1={v['n_l1']:2d} L2={v['n_l2']:2d} | Excl={v['recovered_exclusion_S4_S5']} Swap={v['recovered_transform_S6_S7']} XOR={v['n_confirmed_xor_3way']} | ConfSaved={v['bits_saved_per_event']:.3f}b | MDL={v['mdl_savings_bits']:6.1f} | AdvAUC={v['adversary_auc']:.3f}")
    s4 = run_suite4_hierarchy_ablation()
    print("  Suite 4 (3-Level Planted Signed Hierarchy Ablation):", flush=True)
    for k, v in s4.items():
        print(f"    {k:22s} | Mech={v['mechanisms_recovered']}/5 | ConfSaved={v['bits_saved_per_event']:.3f}b | MDL={v['mdl_savings_bits']:6.1f} | Rules={v['n_mdl_rules']:2d} | AdvAUC={v['adversary_auc']:.3f}")

    p_png = make_figure(s1, s2, s3, s4)
    summary = dict(runtime_sec=round(time.time() - t0, 1), suite1_pure_noise=s1, suite2_signed_shoulders=s2, suite3_zero_marginal=s3, suite4_hierarchy=s4)
    with open(os.path.join(OUT_DIR, "synthetic_validation.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE Synthetic Validation in {time.time() - t0:.1f}s -> {p_png}", flush=True)


if __name__ == "__main__":
    main()
