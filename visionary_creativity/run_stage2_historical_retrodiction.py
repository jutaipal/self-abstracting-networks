"""Stage 2: Zero-Leakage Historical Retrodiction & Chronological Era Exhaustion Assessment.

Tests TWO sharp falsifiable questions across 250 years of Classical Music (1678-1957)
and 115 years of English Literature (1811-1926):

  Question 1 (Historical Retrodiction — Zero Future Leakage):
    Trained STRICTLY on past eras, do our 4 Visionary Autoseed Operators (Taboo Inversion,
    Orthogonal Eigen-Tilt, PMI-Negative Bridging, Residual 'What Remains' Lift) blindly predict
    the direction of UNSEEN future visionary styles (Debussy/Sibelius; Hemingway) significantly
    better than:
      - 200 matched isotropic random perturbations (exact empirical p-value!),
      - Linear Era Extrapolation (Baroque->Classical velocity projected forward), and
      - Anti-Visionary Cliché Amplification (boosting Past's existing peaks)?
    Evaluated by BOTH cosine alignment with Delta_true AND held-out NLL reduction on unseen Future works!

  Question 2 (Chronological Exhaustion vs. Adjacent-Possible Expansion):
    Across chronological eras (Baroque -> Classical -> High Romantic -> Late Romantic ->
    Impressionist/Nordic; and Austen -> Brontes -> Kipling -> Hemingway), is the motif/combinatorial
    space approaching EXHAUSTION (declining marginal novelty per era, shrinking hole pool), OR do
    visionary ruptures re-open new adjacent-possible territory?
"""
import glob
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-text-detect")

from visionary_creativity.core import (
    discover_signed_autoseed_k3,
    pmi_matrix_lags,
)
from run_track_ad_10composer_urstyles_and_circular_shorts import parse_midi_file, MIDI_CANON
from run_stylo_ase_and_poe_gen import STYLE16_VOCAB, text_to_style16

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage2_retrodiction_exhaustion")
os.makedirs(OUT_DIR, exist_ok=True)


VOICING_VOCAB = ["S1", "OCT", "DY3", "DY5", "DY6", "DYD", "MAJ3", "MAJ4", "MIN3", "MIN4", "DOM7_DIM", "AUG_SUS_THK"]
V_MAP = {
    "S1": 0, "OCT": 1, "DY3": 2, "DY5": 3, "DY6": 4, "DYD": 5,
    "MAJ3": 6, "MAJ4": 7, "MIN3": 8, "MIN4": 9, "DOM7": 10, "DIM": 10,
    "AUG": 11, "SUS": 11, "THK5+": 11, "OTH3": 11, "OTH4": 11,
}
MEL_VOCAB = ["LEAP-", "SKIP-", "STEP-", "SEMI-", "REP", "SEMI+", "STEP+", "SKIP+", "P5+", "LEAP+"]


def bin_iv(iv):
    if iv <= -5: return 0
    if iv <= -3: return 1
    if iv == -2: return 2
    if iv == -1: return 3
    if iv == 0:  return 4
    if iv == 1:  return 5
    if iv == 2:  return 6
    if iv <= 4:  return 7
    if iv <= 7:  return 8
    return 9


def load_all_corpora():
    by_comp_h, by_comp_m = defaultdict(list), defaultdict(list)
    for comp in ["Vivaldi", "Bach", "Mozart", "Beethoven", "Chopin", "Wagner", "Brahms", "Tchaikovsky", "Debussy", "Sibelius"]:
        for p in sorted(glob.glob(os.path.join(MIDI_CANON, comp, "*.mid"))):
            d = parse_midi_file(p, comp)
            if d is None or len(d["ch_seq"]) < 60:
                continue
            by_comp_h[comp].append(np.array([V_MAP.get(c, 11) for c in d["ch_seq"]], dtype=np.int64))
            by_comp_m[comp].append(np.array([bin_iv(iv) for iv in d["top_iv"]], dtype=np.int64))

    AUTHORS_DIR = "/home/agy/.gemini/antigravity-cli/scratch/autoseed-text-detect/data/authors"
    groups = {
        "Austen":    ["austen_sense.txt", "austen_pride.txt", "austen_emma.txt"],
        "Brontes":   ["cbronte_jane_eyre.txt", "ebronte_wuthering.txt", "abronte_wildfell.txt", "cbronte_villette.txt"],
        "Kipling":   ["kipling_jungle.txt", "kipling_barrack.txt"],
        "Hemingway": ["hemingway_in_our_time.txt", "hemingway_sun.txt"],
    }
    by_auth = defaultdict(list)
    for auth, files in groups.items():
        for fn in files:
            path = os.path.join(AUTHORS_DIR, fn)
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                txt = re.sub(r"\s+", " ", f.read()).strip()
            for start in range(1000, len(txt) - 2500, 2600):
                seq = text_to_style16(txt[start:start + 2500], max_len=320)
                if len(seq) >= 120:
                    by_auth[auth].append(seq)
            if len(by_auth[auth]) > 160:
                by_auth[auth] = by_auth[auth][:160]
    return by_comp_h, by_comp_m, by_auth


def seqs_to_lograte_k3(seqs, V):
    """Smooth log-probability tensor over V^3 3-mers + conditional transition tensor P(c|a,b)."""
    obs = np.zeros((V, V, V), dtype=np.float64)
    for s in seqs:
        if len(s) >= 3:
            np.add.at(obs, (s[:-2], s[1:-1], s[2:]), 1.0)
    p3 = (obs + 0.5) / (obs.sum() + 0.5 * (V ** 3))
    p_cond = (obs + 0.25) / (obs.sum(axis=2, keepdims=True) + 0.25 * V)
    return np.log(p3), p_cond, obs


def eval_nll_shift(future_seqs, base_log_p_cond, delta_tensor, step_scale=0.35):
    """Evaluate exact held-out NLL (bits/token) on unseen Future works when steering
    Past's conditional 3-mer model by `step_scale * normalized(delta_tensor)`."""
    V = base_log_p_cond.shape[0]
    d = delta_tensor.copy()
    d = d - d.mean(axis=2, keepdims=True)
    rms = float(np.sqrt(np.mean(d ** 2))) + 1e-9
    logits = base_log_p_cond + step_scale * (d / rms)
    logits -= logits.max(axis=2, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=2, keepdims=True)
    log2p = np.log2(np.maximum(probs, 1e-12))

    tot_nll, tot_n = 0.0, 0
    for s in future_seqs:
        if len(s) >= 3:
            tot_nll += float(-np.sum(log2p[s[:-2], s[1:-1], s[2:]]))
            tot_n += len(s) - 2
    return tot_nll / max(tot_n, 1)


def run_blind_retrodiction(
    name: str,
    past_seqs: list,
    future_seqs: list,
    V: int,
    earlier_seqs: list | None = None,
    later_past_seqs: list | None = None,
    n_iso_draws: int = 200,
    seed: int = 42,
) -> dict:
    """ZERO-LEAKAGE BLIND RETRODICTION:
    All visionary proposals are computed strictly from `past_seqs` alone!
    `future_seqs` is touched ONLY to score cosine alignment and held-out NLL gain."""
    disc_past = discover_signed_autoseed_k3(past_seqs, V, min_obs=5, lam_min=5.0)
    logp_past, pcond_past, obs_past = seqs_to_lograte_k3(past_seqs, V)
    logp_fut, _, _ = seqs_to_lograte_k3(future_seqs, V)

    # Support mask: evaluate alignment over the realizable support where Past had expected count >= 2
    # (prevents evaluating against zero-count impossible corners)
    supp = (disc_past["exp"] >= 2.0) | (obs_past >= 2.0)
    delta_true = (logp_fut - logp_past)
    dt_vec = delta_true[supp] - delta_true[supp].mean()
    dt_norm = float(np.linalg.norm(dt_vec)) + 1e-12

    base_log_pcond = np.log(np.maximum(pcond_past, 1e-12))
    base_fut_nll = eval_nll_shift(future_seqs, base_log_pcond, np.zeros((V, V, V)), step_scale=0.0)

    # --- BUILD THE 4 BLIND VISIONARY PROPOSAL TENSORS (STRICTLY FROM PAST!) ---
    z_p = disc_past["z"]
    exp_p = disc_past["exp"]

    # 1. Taboo Inversion: push UP support-floored negative holes (z <= -2.0, exp >= 5) & damp clichés (z >= +3.0)
    d_taboo = np.zeros((V, V, V), dtype=np.float64)
    d_taboo[(z_p <= -1.8) & (exp_p >= 4.0)] = np.clip(-z_p[(z_p <= -1.8) & (exp_p >= 4.0)], 0.0, 8.0)
    d_taboo[z_p >= 3.0] = -0.5 * np.clip(z_p[z_p >= 3.0], 0.0, 8.0)

    # 2. PMI-Negative Combinatorial Bridge: boost 3-mers containing negatively-coupled familiar pairs!
    pmi_p, _, u_p = pmi_matrix_lags(past_seqs, V, lags=(1, 2))
    fam = (u_p / max(u_p.sum(), 1.0)) >= 0.01
    pair_boost = np.zeros((V, V), dtype=np.float64)
    for a in range(V):
        for b in range(V):
            if fam[a] and fam[b] and pmi_p[a, b] < -0.15:
                pair_boost[a, b] = min(3.0, -pmi_p[a, b])
    d_pmi = pair_boost[:, :, None] + pair_boost[None, :, :] + 0.5 * pair_boost[:, None, :]

    # 3. Residual ("What Remains") Lift: damp all salient positive peaks (z >= +2.0) and lift neutral diffuse residual!
    d_res = np.where(z_p >= 2.0, -1.5, np.where((np.abs(z_p) < 1.8) & (exp_p >= 2.0), +1.0, 0.0))

    # 4. Orthogonal Eigen-Tilt: per-document bigram PCA on Past, pick lowest-variance non-degenerate PCs!
    doc_bgs = []
    for s in past_seqs:
        bg = np.zeros((V, V), dtype=np.float64)
        if len(s) > 1:
            np.add.at(bg, (s[:-1], s[1:]), 1.0)
            bg /= max(bg.sum(), 1.0)
        doc_bgs.append(bg.ravel())
    X_bg = np.stack(doc_bgs)
    nc = min(12, len(past_seqs) - 1, X_bg.shape[1])
    pca = PCA(n_components=nc).fit(X_bg)
    # Use upper-mid orthogonal components (PCs 3..min(7, nc)) directed AWAY from the past centroid skew
    lo_idx = min(3, nc - 1); hi_idx = min(8, nc)
    # Sign-free magnitude of orthogonal variance: where Past works diverge from the mean
    ortho_energy = np.mean(np.abs(pca.components_[lo_idx:hi_idx]), axis=0).reshape(V, V)
    d_ortho = np.broadcast_to(ortho_energy[None, :, :] - ortho_energy.mean(), (V, V, V)).copy()

    # 5. Combined Visionary Operator (normalized sum of Taboo + PMI + Residual)
    def norm_t(T):
        v = T[supp]
        return T / (float(np.std(v)) + 1e-9)
    d_combined = norm_t(d_taboo) + norm_t(d_pmi) + norm_t(d_res)

    # Controls:
    # A. Anti-Visionary Cliché Amplification (boost Past's positive peaks!)
    d_cliche = np.where(z_p >= 2.0, np.clip(z_p, 0.0, 8.0), 0.0)
    # B. Linear Era Extrapolation (if earlier/later past sub-eras supplied!)
    d_linear = None
    if earlier_seqs is not None and later_past_seqs is not None:
        lp_e, _, _ = seqs_to_lograte_k3(earlier_seqs, V)
        lp_l, _, _ = seqs_to_lograte_k3(later_past_seqs, V)
        d_linear = lp_l - lp_e

    # C. 200 Matched Isotropic Random Perturbations -> exact empirical null distribution!
    rng = np.random.default_rng(seed)
    iso_cos, iso_nll_gain = [], []
    for _ in range(n_iso_draws):
        r = rng.normal(0.0, 1.0, size=(V, V, V))
        rv = r[supp] - r[supp].mean()
        iso_cos.append(float(np.dot(rv, dt_vec) / ((np.linalg.norm(rv) + 1e-12) * dt_norm)))
        iso_nll_gain.append(base_fut_nll - eval_nll_shift(future_seqs, base_log_pcond, r, step_scale=0.30))
    iso_cos = np.array(iso_cos)
    iso_nll_gain = np.array(iso_nll_gain)

    def score_prop(T):
        v = T[supp] - T[supp].mean()
        cos_val = float(np.dot(v, dt_vec) / ((np.linalg.norm(v) + 1e-12) * dt_norm))
        # Also test optimal small step in {0.15, 0.30, 0.50}? No — fix step_scale=0.30 identically for ALL methods (zero tuning!)
        nll_new = eval_nll_shift(future_seqs, base_log_pcond, T, step_scale=0.30)
        gain = base_fut_nll - nll_new
        p_cos = float((np.sum(iso_cos >= cos_val) + 1) / (n_iso_draws + 1))
        p_nll = float((np.sum(iso_nll_gain >= gain) + 1) / (n_iso_draws + 1))
        z_cos = float((cos_val - iso_cos.mean()) / (iso_cos.std() + 1e-9))
        return dict(
            cos_align=round(cos_val, 4),
            cos_z_vs_iso=round(z_cos, 2),
            cos_p_emp=round(p_cos, 4),
            nll_gain_bits=round(gain, 4),
            nll_p_emp=round(p_nll, 4),
        )

    methods = {
        "Op1_TabooInversion": score_prop(d_taboo),
        "Op2_PMINegBridge":   score_prop(d_pmi),
        "Op3_ResidualLift":   score_prop(d_res),
        "Op4_OrthoEigen":     score_prop(d_ortho),
        "Op_CombinedVision":  score_prop(d_combined),
        "Ctrl_ClicheAmplify": score_prop(d_cliche),
    }
    if d_linear is not None:
        methods["Ctrl_LinearEraVel"] = score_prop(d_linear)
    methods["Ctrl_IsotropicNull"] = dict(
        cos_align=round(float(iso_cos.mean()), 4),
        cos_sd=round(float(iso_cos.std()), 4),
        nll_gain_bits=round(float(iso_nll_gain.mean()), 4),
        nll_sd=round(float(iso_nll_gain.std()), 4),
    )

    return dict(
        case=name,
        n_past=len(past_seqs),
        n_future=len(future_seqs),
        base_future_nll_bits=round(base_fut_nll, 4),
        support_cells=int(supp.sum()),
        methods=methods,
    )


def analyze_chronological_era_exhaustion(era_list, V, domain_name):
    """Tracks era-by-era exhaustion vs. adjacent-possible expansion across historical time!"""
    seen_k3 = set()
    seen_peaks = set()
    rows = []
    cum_seqs = []
    for era_name, year, seqs in era_list:
        d_era = discover_signed_autoseed_k3(seqs, V, min_obs=3, lam_min=4.0)
        cum_seqs.extend(seqs)
        d_cum = discover_signed_autoseed_k3(cum_seqs, V, min_obs=3, lam_min=5.0)

        era_k3 = {(a, b, c) for a in range(V) for b in range(V) for c in range(V) if d_era["obs"][a, b, c] >= 3}
        new_k3 = era_k3 - seen_k3
        era_peaks = {k for k, _ in d_era["pos_peaks"]}
        new_peaks = era_peaks - seen_peaks

        # Era conditional entropy H(x_t | x_{t-1}) -> does each era simplify or expand structural entropy?
        p_t = d_era["p_trans"]
        u = d_era["obs"].sum(axis=(1, 2)); u = u / max(u.sum(), 1.0)
        h_cond = float(-np.sum(u[:, None] * p_t * np.log2(p_t + 1e-12)))

        # Remaining realizable forbidden holes in cumulative space so far
        n_exp_cum = int((d_cum["exp"] >= 5.0).sum())
        n_holes_cum = int(((d_cum["exp"] >= 5.0) & (d_cum["z"] <= -2.5)).sum())

        rows.append(dict(
            era=era_name,
            year=year,
            n_docs=len(seqs),
            era_unique_k3=len(era_k3),
            new_k3_discovered=len(new_k3),
            new_k3_per_doc=round(len(new_k3) / max(len(seqs), 1), 2),
            cum_k3_cov_pct=round(len(seen_k3 | era_k3) / float(V ** 3) * 100.0, 1),
            era_pos_peaks=len(era_peaks),
            new_peaks_born=len(new_peaks),
            new_peaks_per_10docs=round(10.0 * len(new_peaks) / max(len(seqs), 1), 2),
            era_cond_entropy_bits=round(h_cond, 3),
            cum_expected_cells=n_exp_cum,
            cum_remaining_holes=n_holes_cum,
            cum_hole_frac_pct=round(100.0 * n_holes_cum / max(n_exp_cum, 1), 1),
        ))
        seen_k3 |= era_k3
        seen_peaks |= era_peaks
    return dict(domain=domain_name, V=V, eras=rows)


def plot_stage2(retro_cases, era_curves, out_png):
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.0), dpi=160)
    fig.suptitle("Stage 2 — Zero-Leakage Historical Retrodiction & Chronological Era Exhaustion Assessment", fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: Cosine Alignment with Unseen Future Style Shift (Visionary Operators vs Controls!)
    ax = axes[0, 0]
    m_keys = ["Op1_TabooInversion", "Op2_PMINegBridge", "Op3_ResidualLift", "Op_CombinedVision", "Ctrl_LinearEraVel", "Ctrl_ClicheAmplify"]
    m_cols = ["#059669", "#0d9488", "#d97706", "#2563eb", "#7c3aed", "#dc2626"]
    m_lbls = ["Taboo Invert", "PMI-Neg Bridge", "Residual Lift", "Combined Vision", "Linear Era Vel", "Cliché Amplify"]
    x = np.arange(len(retro_cases))
    w = 0.13
    for j, (mk, mc, ml) in enumerate(zip(m_keys, m_cols, m_lbls)):
        vals = [c["methods"].get(mk, {}).get("cos_align", 0.0) for c in retro_cases]
        ax.bar(x + (j - 2.5) * w, vals, width=w, color=mc, label=ml)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([c["case"].replace(" -> ", "\n-> ") for c in retro_cases], fontsize=7.8)
    ax.set_ylabel("Cosine Alignment with Unseen Future Shift", fontweight="bold")
    ax.set_title("A. Zero-Leakage Retrodiction: Alignment to Unseen Future Styles", fontweight="bold")
    ax.legend(fontsize=7.3, ncol=3, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Held-Out Future NLL Gain (bits/token saved on unseen future works!)
    ax = axes[0, 1]
    for j, (mk, mc, ml) in enumerate(zip(m_keys, m_cols, m_lbls)):
        vals = [c["methods"].get(mk, {}).get("nll_gain_bits", 0.0) for c in retro_cases]
        ax.bar(x + (j - 2.5) * w, vals, width=w, color=mc, label=ml)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([c["case"].replace(" -> ", "\n-> ") for c in retro_cases], fontsize=7.8)
    ax.set_ylabel("Held-Out Future NLL Gain (bits/event, higher = better)", fontweight="bold")
    ax.set_title("B. Zero-Leakage Retrodiction: Bits Saved on Unseen Future Corpus", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Music Chronological Era Exhaustion vs. Adjacent-Possible Expansion (1678 -> 1957)
    ax = axes[1, 0]
    mh = era_curves["music_harmony"]["eras"]
    mm = era_curves["music_melody"]["eras"]
    yrs = [r["year"] for r in mh]
    ax.plot(yrs, [r["cum_k3_cov_pct"] for r in mh], "o-", color="#7c3aed", lw=2.2, label="Harmony Cumulative V^3 Coverage (%)")
    ax.plot(yrs, [r["cum_k3_cov_pct"] for r in mm], "s-", color="#059669", lw=2.2, label="Melody Cumulative V^3 Coverage (%)")
    ax2 = ax.twinx()
    ax2.bar([y - 6 for y in yrs], [r["new_peaks_per_10docs"] for r in mh], width=11, alpha=0.32, color="#7c3aed", label="New Harm Peaks / 10 works")
    ax2.bar([y + 6 for y in yrs], [r["new_peaks_per_10docs"] for r in mm], width=11, alpha=0.32, color="#059669", label="New Mel Peaks / 10 works")
    ax.set_xticks(yrs); ax.set_xticklabels([f"{r['era']}\n({r['year']})" for r in mh], fontsize=7.8)
    ax.set_ylabel("Cumulative Motif Space Covered (%)", fontweight="bold")
    ax2.set_ylabel("New Autoseed Peaks Born / 10 Works", fontweight="bold")
    ax.set_title("C. Music Chronological Exhaustion Audit (1678–1957)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6); ax2.legend(loc="upper right", fontsize=7.6)
    ax.grid(alpha=0.25)

    # Panel D: Literature Chronological Era Exhaustion (1811 -> 1926) + Remaining Holes Across All Domains
    ax = axes[1, 1]
    lt = era_curves["literature_prose"]["eras"]
    lyrs = [r["year"] for r in lt]
    ax.plot(lyrs, [r["cum_k3_cov_pct"] for r in lt], "o-", color="#2563eb", lw=2.2, label="Prose Syntax Cumulative V^3 Coverage (%)")
    ax.plot(lyrs, [r["cum_hole_frac_pct"] for r in lt], "D--", color="#dc2626", lw=2.0, label="Remaining Depleted Hole Pool (%)")
    ax2 = ax.twinx()
    ax2.bar(lyrs, [r["new_peaks_per_10docs"] for r in lt], width=12, alpha=0.30, color="#d97706", label="New Syntax Peaks / 10 passages")
    ax.set_xticks(lyrs); ax.set_xticklabels([f"{r['era']}\n({r['year']})" for r in lt], fontsize=8.0)
    ax.set_ylabel("Coverage / Remaining Holes (%)", fontweight="bold")
    ax2.set_ylabel("New Peaks Born / 10 Passages", fontweight="bold")
    ax.set_title("D. Literature Chronological Exhaustion Audit (1811–1926)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6); ax2.legend(loc="lower right", fontsize=7.6)
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    t0 = time.time()
    print("=== STAGE 2: ZERO-LEAKAGE HISTORICAL RETRODICTION & ERA EXHAUSTION ===", flush=True)
    by_h, by_m, by_a = load_all_corpora()

    baroque_h = by_h["Vivaldi"] + by_h["Bach"]
    baroque_m = by_m["Vivaldi"] + by_m["Bach"]
    class_h   = by_h["Mozart"]
    class_m   = by_m["Mozart"]
    rom_h     = by_h["Beethoven"] + by_h["Chopin"] + by_h["Wagner"] + by_h["Brahms"] + by_h["Tchaikovsky"]
    rom_m     = by_m["Beethoven"] + by_m["Chopin"] + by_m["Wagner"] + by_m["Brahms"] + by_m["Tchaikovsky"]
    mod_h     = by_h["Debussy"] + by_h["Sibelius"]
    mod_m     = by_m["Debussy"] + by_m["Sibelius"]

    retro_cases = [
        run_blind_retrodiction(
            "R1: Pre-1800 -> Romantic (Harm)",
            baroque_h + class_h, rom_h, len(VOICING_VOCAB),
            earlier_seqs=baroque_h, later_past_seqs=class_h, seed=101
        ),
        run_blind_retrodiction(
            "R2: Pre-1860 -> Debussy/Sib (Harm)",
            baroque_h + class_h + rom_h, mod_h, len(VOICING_VOCAB),
            earlier_seqs=baroque_h + class_h, later_past_seqs=rom_h, seed=102
        ),
        run_blind_retrodiction(
            "R3: Pre-1860 -> Debussy/Sib (Mel)",
            baroque_m + class_m + rom_m, mod_m, len(MEL_VOCAB),
            earlier_seqs=baroque_m + class_m, later_past_seqs=rom_m, seed=103
        ),
        run_blind_retrodiction(
            "R4: Pre-1860 -> Hemingway (Prose)",
            by_a["Austen"] + by_a["Brontes"], by_a["Hemingway"], len(STYLE16_VOCAB),
            earlier_seqs=by_a["Austen"], later_past_seqs=by_a["Brontes"], seed=104
        ),
    ]

    # Chronological Era Exhaustion Assessment
    music_eras_h = [
        ("Baroque",      1710, by_h["Vivaldi"] + by_h["Bach"]),
        ("Classical",    1790, by_h["Mozart"] + by_h["Beethoven"]),
        ("HighRom",      1845, by_h["Chopin"] + by_h["Wagner"]),
        ("LateRom",      1875, by_h["Brahms"] + by_h["Tchaikovsky"]),
        ("Impr/Nordic",  1905, by_h["Debussy"] + by_h["Sibelius"]),
    ]
    music_eras_m = [
        ("Baroque",      1710, by_m["Vivaldi"] + by_m["Bach"]),
        ("Classical",    1790, by_m["Mozart"] + by_m["Beethoven"]),
        ("HighRom",      1845, by_m["Chopin"] + by_m["Wagner"]),
        ("LateRom",      1875, by_m["Brahms"] + by_m["Tchaikovsky"]),
        ("Impr/Nordic",  1905, by_m["Debussy"] + by_m["Sibelius"]),
    ]
    lit_eras = [
        ("Austen",    1813, by_a["Austen"]),
        ("Brontes",   1850, by_a["Brontes"]),
        ("Kipling",   1893, by_a["Kipling"]),
        ("Hemingway", 1925, by_a["Hemingway"]),
    ]
    era_curves = dict(
        music_harmony=analyze_chronological_era_exhaustion(music_eras_h, len(VOICING_VOCAB), "Music Harmony"),
        music_melody=analyze_chronological_era_exhaustion(music_eras_m, len(MEL_VOCAB), "Music Melody"),
        literature_prose=analyze_chronological_era_exhaustion(lit_eras, len(STYLE16_VOCAB), "English Prose"),
    )

    out_png = os.path.join(OUT_DIR, "stage2_retrodiction_and_era_exhaustion.png")
    plot_stage2(retro_cases, era_curves, out_png)

    out_json = os.path.join(OUT_DIR, "stage2_retrodiction_and_era_exhaustion.json")
    with open(out_json, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 2), retrodiction=retro_cases, era_exhaustion=era_curves), f, indent=2)

    print(f"\n=== STAGE 2 COMPLETE ({time.time() - t0:.1f}s) -> {out_png} ===", flush=True)
    for c in retro_cases:
        print(f"\n[{c['case']}] (Base Future NLL={c['base_future_nll_bits']:.3f} b, Supp={c['support_cells']})")
        for mk, mv in c["methods"].items():
            if mk == "Ctrl_IsotropicNull":
                print(f"  {mk:20s} | cos={mv['cos_align']:+.4f} +/- {mv['cos_sd']:.4f} | dNLL={mv['nll_gain_bits']:+.4f} +/- {mv['nll_sd']:.4f}b")
            else:
                print(f"  {mk:20s} | cos={mv['cos_align']:+.4f} (z={mv['cos_z_vs_iso']:+5.2f}, p={mv['cos_p_emp']:.4f}) | dNLL={mv['nll_gain_bits']:+.4f}b (p={mv['nll_p_emp']:.4f})")

    print("\n[Chronological Era Exhaustion Tables]")
    for k, ec in era_curves.items():
        print(f"  -- {ec['domain']} (V={ec['V']}, V^3={ec['V']**3}) --")
        for r in ec["eras"]:
            print(f"    {r['era']:12s} ({r['year']}) n={r['n_docs']:3d} | NewK3={r['new_k3_discovered']:3d} ({r['new_k3_per_doc']:4.1f}/doc) | CumCov={r['cum_k3_cov_pct']:4.1f}% | NewPks={r['new_peaks_born']:2d} ({r['new_peaks_per_10docs']:4.2f}/10d) | HolesLeft={r['cum_remaining_holes']:3d} ({r['cum_hole_frac_pct']:4.1f}%) | H_cond={r['era_cond_entropy_bits']:.2f}b")


if __name__ == "__main__":
    main()
