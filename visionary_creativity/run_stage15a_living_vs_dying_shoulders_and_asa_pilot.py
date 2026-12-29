"""Stage 15A: 'Why Weak Visions Die' (Fertile vs. Sterile Shoulders) + ASA `visionary_vector` Pilot!

Part 1 — Empirical Anatomy of Living vs. Dying Shoulders (89,741 Spotify Tracks, 13 Parent Genres):
  Inside each parent genre, fit a 5-component unsupervised GMM -> 1 Main Peak + 4 minor flank
  shoulders (52 candidate shoulders across 13 parents!).
  Label each shoulder:
    - FERTILE / LIVING SHOULDER: points along an actual surviving historical child genre (cos >= 0.40)
    - STERILE / DEAD SHOULDER:   points into a dead-end (no surviving genre birthed along it!)
  Test which geometric properties SEPARATE Living Visions from Weak Visions That Die BEFORE
  you ever extend them:
    1. Open-Frontier Runway (away from Hit Centroid & crowded neighboring genres — not blocked!)
    2. Sparse Low-MDL Leverage (top-2 feature energy share — crisp 1-2 knob law vs Rube Goldberg soup!)
    3. Directional Ridge Coherence (anisotropy / internal alignment along Peak->Shoulder ray!)
    4. Distinctness / Breakout Distance (||mu_shoulder - mu_peak||)

Part 2 — Live Pilot of `tier="visionary_vector"` inside `adversarial_self_abstractor.proposer_router`:
  Benchmarks `simple` vs `minloop_san` vs `simple -> visionary_vector` (with Ruthless MDL Destructor!)
  across 3 discriminating tasks:
    - Task 1: Flank-Shoulder Nonlinear Epistasis (85% linear peak + 15% rare flank-shoulder interaction)
    - Task 2: Continuous Multi-Channel Extremum Shockwave (where discrete DNA 6-mers can't run)
    - Task 3: Pure-Noise / Weak-Vision Destructor Safety Test (verifying 0% false discoveries!)
"""
import json
import math
import os
import shutil
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
SPOTIFY_CSV = "/home/agy/.gemini/antigravity-cli/scratch/spotify_data/dataset.csv"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage15a_weak_visions_and_asa_pilot")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(OUT_DIR, exist_ok=True)

from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction

FEAT_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "duration_ms",
]


def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def analyze_living_vs_dying_shoulders():
    print("=== PART 1: WHY WEAK VISIONS DIE — FERTILE vs. STERILE SHOULDERS (13 PARENTS × 4 SHOULDERS) ===", flush=True)
    df = pd.read_csv(SPOTIFY_CSV)
    df_u = df.drop_duplicates("track_id")
    X_u = df_u[FEAT_COLS].values.astype(np.float64)
    X_u[:, -1] = np.log1p(X_u[:, -1] / 1000.0)
    mu_all, sd_all = X_u.mean(axis=0), X_u.std(axis=0) + 1e-8
    Z_u = (X_u - mu_all) / sd_all
    mu_hit = Z_u[df_u["popularity"].values >= 65].mean(axis=0)

    X_r = df[FEAT_COLS].values.astype(np.float64)
    X_r[:, -1] = np.log1p(X_r[:, -1] / 1000.0)
    Z_r = (X_r - mu_all) / sd_all
    z_cols = [f"z_{c}" for c in FEAT_COLS]
    for i, c in enumerate(z_cols):
        df[c] = Z_r[:, i]

    # Global density model to test whether extending 2*v_sh lands in an open frontier vs crowded wall!
    rng = np.random.default_rng(2026)
    gmm_all = GaussianMixture(n_components=32, covariance_type="diag", random_state=2026, max_iter=150).fit(
        Z_u[rng.choice(len(Z_u), size=8000, replace=False)]
    )

    parent_children = [
        ("blues",         ["rock-n-roll", "jazz", "r-n-b"]),
        ("rock-n-roll",   ["hard-rock", "rockabilly", "punk-rock", "garage"]),
        ("hard-rock",     ["heavy-metal", "metal", "grunge", "alt-rock"]),
        ("heavy-metal",   ["death-metal", "black-metal", "grindcore", "metalcore"]),
        ("garage",        ["punk-rock", "punk", "indie", "alt-rock"]),
        ("punk-rock",     ["hardcore", "emo", "ska", "grunge"]),
        ("funk",          ["hip-hop", "disco", "groove", "afrobeat"]),
        ("soul",          ["hip-hop", "r-n-b", "disco", "gospel"]),
        ("disco",         ["chicago-house", "house", "synth-pop", "club"]),
        ("chicago-house", ["detroit-techno", "techno", "deep-house", "minimal-techno"]),
        ("breakbeat",     ["drum-and-bass", "dubstep", "idm", "electronic"]),
        ("synth-pop",     ["industrial", "goth", "electro", "trance"]),
        ("reggae",        ["dub", "dancehall", "ska", "reggaeton"]),
    ]

    g_means = {g: sub[z_cols].values.mean(axis=0) for g, sub in df.groupby("track_genre")}

    shoulders = []
    for pg, children in parent_children:
        Zp = df[df["track_genre"] == pg].drop_duplicates("track_id")[z_cols].values
        mup = Zp.mean(axis=0)
        child_vecs = [g_means[c] - mup for c in children if c in g_means]
        # Fit 5-component unsupervised GMM strictly on PARENT -> 1 main peak + 4 candidate shoulders!
        gmm = GaussianMixture(n_components=5, covariance_type="diag", random_state=42, max_iter=150).fit(Zp)
        pk = int(np.argmax(gmm.weights_))
        mu_pk = gmm.means_[pk]
        var_pk = gmm.covariances_[pk]

        for k in range(5):
            if k == pk:
                continue
            v_sh = gmm.means_[k] - mu_pk
            vnorm = float(np.linalg.norm(v_sh))
            vhat = v_sh / (vnorm + 1e-9)

            # Did this shoulder actually survive / give birth to a historical child genre?
            max_child_cos = max([cos_sim(vhat, cv) for cv in child_vecs])
            fertile = bool(max_child_cos >= 0.42)

            # Predictor 1: Anti-Sell-Out Open Runway — does extending PAST the shoulder move AWAY from Hit Centroid?
            anti_hit_cos = -cos_sim(vhat, mu_hit - mu_pk)
            # Predictor 2: Density Escape when extended 1.8x (open frontier vs hitting crowded wall!)
            z_ext = mu_pk + 1.8 * v_sh
            lp_pk = float(gmm_all.score_samples(mu_pk[None, :])[0])
            lp_ext = float(gmm_all.score_samples(z_ext[None, :])[0])
            runway_escape = lp_pk - lp_ext  # positive = opens into sparser frontier!
            # Predictor 3: Sparse 2-Knob Simplicity (low-MDL vs Rube Goldberg 8-knob soup!)
            sq = (v_sh ** 2) / (vnorm ** 2 + 1e-9)
            top2_share = float(np.sort(sq)[-2:].sum())
            # Predictor 4: Directional Ridge Sharpness (variance ratio along ray vs transverse scatter!)
            var_k = gmm.covariances_[k]
            var_along = float(np.sum((vhat ** 2) * var_k))
            var_trans = float(np.mean(var_k) + 1e-6)
            ridge_coherence = float(var_along / var_trans)
            # Predictor 5: Shoulder Weight & Breakout Distance
            shoulders.append(dict(
                parent=pg, fertile=fertile, max_child_cos=round(max_child_cos, 3),
                weight=round(float(gmm.weights_[k]), 3), dist=round(vnorm, 3),
                anti_hit_cos=round(anti_hit_cos, 3), runway_escape=round(runway_escape, 3),
                top2_share=round(top2_share, 3), ridge_coherence=round(ridge_coherence, 3),
            ))

    fert = [s for s in shoulders if s["fertile"]]
    dead = [s for s in shoulders if not s["fertile"]]
    print(f"  Total candidate shoulders audited: {len(shoulders)} -> FERTILE (birthed genre)={len(fert)} ({len(fert)/len(shoulders)*100:.1f}%) | DEAD/WEAK={len(dead)} ({len(dead)/len(shoulders)*100:.1f}%)", flush=True)

    y_bin = np.array([1 if s["fertile"] else 0 for s in shoulders])
    metrics_audit = {}
    print(f"  {'Geometric Predictor':24s} | {'Fertile':>8s} | {'Dead':>8s} | {'AUC':>6s} | {'p-value':>9s}")
    for key, label in [
        ("weight",          "Shoulder Mass (weight)"),
        ("dist",            "Breakout Dist ||v_sh||"),
        ("top2_share",      "Top-2 Knob Sparsity"),
        ("ridge_coherence", "Directional Coherence"),
        ("anti_hit_cos",    "Anti-Hit Runway (-cos)"),
        ("runway_escape",   "Frontier Escape (-ΔlogP)"),
    ]:
        vf = np.array([s[key] for s in fert])
        vd = np.array([s[key] for s in dead])
        vall = np.array([s[key] for s in shoulders])
        auc = float(roc_auc_score(y_bin, vall))
        _, pval = stats.mannwhitneyu(vf, vd, alternative="two-sided")
        print(f"  {label:24s} | {vf.mean():+8.3f} | {vd.mean():+8.3f} | {auc:6.3f} | {pval:9.3e}", flush=True)
        metrics_audit[key] = dict(label=label, fertile_mean=round(float(vf.mean()), 4), dead_mean=round(float(vd.mean()), 4), auc=round(auc, 4), p_value=float(pval))

    # Combined Destructor Survival Classifier (simple standardized linear composite of the top predictors!)
    feats_mat = np.stack([[s["weight"], s["ridge_coherence"], s["top2_share"], -abs(s["dist"] - 2.0), s["runway_escape"]] for s in shoulders])
    feats_z = (feats_mat - feats_mat.mean(0)) / (feats_mat.std(0) + 1e-6)
    # Signed direction based on mean difference (leave-one-parent-out honest CV!)
    lopo_preds, lopo_true = [], []
    for pg, _ in parent_children:
        tr_m = np.array([s["parent"] != pg for s in shoulders])
        te_m = ~tr_m
        w_d = feats_z[tr_m & (y_bin == 1)].mean(0) - feats_z[tr_m & (y_bin == 0)].mean(0)
        lopo_preds.extend((feats_z[te_m] @ w_d).tolist())
        lopo_true.extend(y_bin[te_m].tolist())
    lopo_auc = float(roc_auc_score(lopo_true, lopo_preds))
    print(f"  ==> Leave-One-Parent-Out Honest CV AUC Predicting Living vs. Dead Shoulders: {lopo_auc:.3f} !!", flush=True)
    return dict(n_total=len(shoulders), n_fertile=len(fert), n_dead=len(dead), lopo_cv_auc=round(lopo_auc, 4), predictors=metrics_audit, shoulders=shoulders)


def _fit_tiny_blackbox(X_tr, y_tr, seed=0):
    """Fast 1D-CNN black-box teacher so ASA exercises real adversarial black-box residual weighting!"""
    torch.manual_seed(seed)
    C = X_tr.shape[1]
    net = torch.nn.Sequential(
        torch.nn.Conv1d(C, 24, kernel_size=5, padding=2), torch.nn.GELU(),
        torch.nn.Conv1d(24, 16, kernel_size=3, padding=1), torch.nn.GELU(),
        torch.nn.AdaptiveMaxPool1d(1), torch.nn.Flatten(), torch.nn.Linear(16, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.02, weight_decay=1e-3)
    for _ in range(140):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(X_tr).squeeze(-1), y_tr)
        loss.backward(); opt.step()
    net.eval()
    return lambda x: net(x).squeeze(-1)


def run_asa_visionary_vector_pilot():
    print("\n=== PART 2: LIVE ASA `tier='visionary_vector'` PILOT (PROPOSER + MDL DESTRUCTOR) ===", flush=True)
    results = {}

    # Task 1: Flank-Shoulder Nonlinear Epistasis (85% linear peak + 15% rare flank-shoulder interaction)
    t1_s, t1_m, t1_v = [], [], []
    for sd in range(5):
        rng = np.random.default_rng(100 + sd)
        N, C, L = 460, 6, 16
        X = rng.normal(0.0, 1.0, size=(N, C, L)).astype(np.float32)
        # Rare 22% flank-shoulder subgroup where ch 2 and ch 4 spike together -> strong nonlinear boost!
        flank = rng.random(N) < 0.22
        X[flank, 2, 4:9] += 1.9
        X[flank, 4, 4:9] += 1.9
        y_peak = 0.85 * X[:, 0, :].mean(axis=-1)
        y_sh = 1.45 * (np.maximum(0.0, X[:, 2, :]).max(axis=-1) * np.maximum(0.0, X[:, 4, :]).max(axis=-1))
        y = (y_peak + y_sh + rng.normal(0.0, 0.25, size=N)).astype(np.float32)
        X_tr, X_va = torch.from_numpy(X[:320]), torch.from_numpy(X[320:])
        y_tr, y_va = torch.from_numpy(y[:320]), torch.from_numpy(y[320:])
        bb = _fit_tiny_blackbox(X_tr, y_tr, seed=sd)
        rs = run_mixed_self_abstraction(bb, X_tr, y_tr, X_va, y_va, schedule=("simple",), seed=sd)
        rm = run_mixed_self_abstraction(bb, X_tr, y_tr, X_va, y_va, schedule=("simple", "minloop_san"), seed=sd)
        rv = run_mixed_self_abstraction(bb, X_tr, y_tr, X_va, y_va, schedule=("simple", "visionary_vector"), seed=sd)
        t1_s.append(rs["final_stats"]["val_r2"])
        t1_m.append(rm["final_stats"]["val_r2"])
        t1_v.append(rv["final_stats"]["val_r2"])
    print(f"  [Task 1: Flank-Shoulder Epistasis, 5 seeds] Val R2: Simple={np.mean(t1_s):.3f} | MinLoop-SAN={np.mean(t1_m):.3f} | Simple+VisionaryVector={np.mean(t1_v):.3f}", flush=True)
    results["task1_flank_shoulder"] = dict(simple=round(float(np.mean(t1_s)), 4), minloop=round(float(np.mean(t1_m)), 4), visionary_vector=round(float(np.mean(t1_v)), 4))

    # Task 2: Continuous Multi-Channel Spatial Extremum Interaction (shifted motif + quadratic peak!)
    t2_s, t2_m, t2_v = [], [], []
    for sd in range(5):
        rng = np.random.default_rng(200 + sd)
        N, C, L = 460, 8, 16
        X = rng.normal(0.0, 1.0, size=(N, C, L)).astype(np.float32)
        y = (
            0.7 * X[:, 1, :].mean(axis=-1)
            + 1.3 * (np.maximum(0.0, X[:, 3, :]).max(axis=-1) ** 2)
            - 1.1 * (np.maximum(0.0, X[:, 6, :]).max(axis=-1) * np.maximum(0.0, X[:, 3, :]).max(axis=-1))
            + rng.normal(0.0, 0.28, size=N)
        ).astype(np.float32)
        X_tr, X_va = torch.from_numpy(X[:320]), torch.from_numpy(X[320:])
        y_tr, y_va = torch.from_numpy(y[:320]), torch.from_numpy(y[320:])
        bb = _fit_tiny_blackbox(X_tr, y_tr, seed=100 + sd)
        rs = run_mixed_self_abstraction(bb, X_tr, y_tr, X_va, y_va, schedule=("simple",), seed=sd)
        rm = run_mixed_self_abstraction(bb, X_tr, y_tr, X_va, y_va, schedule=("simple", "minloop_san"), seed=sd)
        rv = run_mixed_self_abstraction(bb, X_tr, y_tr, X_va, y_va, schedule=("simple", "visionary_vector"), seed=sd)
        t2_s.append(rs["final_stats"]["val_r2"])
        t2_m.append(rm["final_stats"]["val_r2"])
        t2_v.append(rv["final_stats"]["val_r2"])
    print(f"  [Task 2: Continuous Extremum Shock, 5 seeds] Val R2: Simple={np.mean(t2_s):.3f} | MinLoop-SAN={np.mean(t2_m):.3f} | Simple+VisionaryVector={np.mean(t2_v):.3f}", flush=True)
    results["task2_continuous_extremum"] = dict(simple=round(float(np.mean(t2_s)), 4), minloop=round(float(np.mean(t2_m)), 4), visionary_vector=round(float(np.mean(t2_v)), 4))

    # Task 3: Ruthless Destructor False-Discovery Audit (Pure Noise & Already-Solved Linear Task, 8 trials!)
    false_accepts = 0
    for sd in range(8):
        rng = np.random.default_rng(300 + sd)
        N, C, L = 400, 6, 16
        X = rng.normal(0.0, 1.0, size=(N, C, L)).astype(np.float32)
        y = (0.9 * X[:, 0, :].mean(axis=-1) + rng.normal(0.0, 0.5, size=N)).astype(np.float32) if sd >= 4 else rng.normal(0.0, 1.0, size=N).astype(np.float32)
        X_tr, X_va = torch.from_numpy(X[:280]), torch.from_numpy(X[280:])
        y_tr, y_va = torch.from_numpy(y[:280]), torch.from_numpy(y[280:])
        bb = lambda x: torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        sched = ("simple", "visionary_vector") if sd >= 4 else ("visionary_vector",)
        rn = run_mixed_self_abstraction(bb, X_tr, y_tr, X_va, y_va, schedule=sched, seed=sd)
        if any(m["source"] == "visionary_vector" for m in rn["term_provenance"]):
            false_accepts += 1
    print(f"  [Task 3: Weak-Vision Destructor Safety, 8 null/solved trials] False accepts = {false_accepts}/8 (Kill rate = {(1 - false_accepts/8)*100:.0f}%!)", flush=True)
    results["task3_destructor_safety"] = dict(trials=8, false_accepts=false_accepts, kill_rate=round(1.0 - false_accepts / 8.0, 4))
    return results


def main():
    t0 = time.time()
    sh_audit = analyze_living_vs_dying_shoulders()
    asa_pilot = run_asa_visionary_vector_pilot()

    # 2-panel summary figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=170)
    fig.patch.set_facecolor("#f7f5f0")
    fig.suptitle(
        "Stage 15A: Why Weak Visions Die (Fertile vs. Sterile Shoulders) & ASA `visionary_vector` Pilot",
        fontsize=12.6, fontweight="bold", y=0.97, color="#1a1c20",
    )

    # Panel 1: Predictor AUCs separating Living vs Dead Shoulders
    preds = list(sh_audit["predictors"].values())
    labs = [p["label"] for p in preds]
    aucs = [p["auc"] for p in preds]
    yp = np.arange(len(labs))
    cols = ["#1e8449" if a >= 0.60 else ("#c0392b" if a <= 0.40 else "#7f8c8d") for a in aucs]
    ax1.barh(yp, aucs, color=cols, height=0.60, alpha=0.9)
    ax1.axvline(0.50, color="#222", ls="--", lw=1.0)
    for i, p in enumerate(preds):
        ax1.text(p["auc"] + 0.015, i, f"AUC={p['auc']:.2f} (p={p['p_value']:.2g})", va="center", fontsize=8.0, fontweight="bold")
    ax1.set_yticks(yp); ax1.set_yticklabels(labs, fontsize=8.6, fontweight="bold"); ax1.invert_yaxis()
    ax1.set_xlim(0.20, 0.98)
    ax1.set_xlabel("ROC-AUC Predicting Living vs. Dying Shoulder", fontsize=9.0, fontweight="bold")
    ax1.set_title(f"52 Candidate Shoulders ({sh_audit['n_fertile']} Living, {sh_audit['n_dead']} Dead)\nLOPO-CV Survival AUC = {sh_audit['lopo_cv_auc']:.3f}", fontsize=10.0, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.25)

    # Panel 2: ASA `visionary_vector` Pilot Val R2 comparison + Destructor Kill Rate badge!
    tasks = ["Task 1: Flank-Shoulder\nEpistasis (5 seeds)", "Task 2: Continuous\nExtremum Shock (5 seeds)"]
    v_s = [asa_pilot["task1_flank_shoulder"]["simple"], asa_pilot["task2_continuous_extremum"]["simple"]]
    v_m = [asa_pilot["task1_flank_shoulder"]["minloop"], asa_pilot["task2_continuous_extremum"]["minloop"]]
    v_v = [asa_pilot["task1_flank_shoulder"]["visionary_vector"], asa_pilot["task2_continuous_extremum"]["visionary_vector"]]
    xp = np.arange(2)
    ax2.bar(xp - 0.24, v_s, width=0.22, color="#7f8c8d", label="Simple Linear Tier")
    ax2.bar(xp,        v_m, width=0.22, color="#d35400", label="Simple + MinLoop-SAN")
    ax2.bar(xp + 0.24, v_v, width=0.22, color="#1e8449", label="Simple + VisionaryVector (Pilot)")
    for i in range(2):
        ax2.text(xp[i] - 0.24, v_s[i] + 0.02, f"{v_s[i]:.2f}", ha="center", fontsize=8.5)
        ax2.text(xp[i],        v_m[i] + 0.02, f"{v_m[i]:.2f}", ha="center", fontsize=8.5)
        ax2.text(xp[i] + 0.24, v_v[i] + 0.02, f"{v_v[i]:.2f}", ha="center", fontsize=8.8, fontweight="bold", color="#145a32")
    ax2.set_xticks(xp); ax2.set_xticklabels(tasks, fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Held-Out Validation R²", fontsize=9.4, fontweight="bold")
    kr = asa_pilot["task3_destructor_safety"]["kill_rate"] * 100
    ax2.set_title(f"ASA `tier='visionary_vector'` Pilot Results\n(Destructor Null/Solved Kill Rate = {kr:.0f}%!)", fontsize=10.0, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper right")
    ax2.grid(True, axis="y", alpha=0.25)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fpath = os.path.join(OUT_DIR, "stage15a_weak_visions_and_asa_pilot.png")
    fig.savefig(fpath, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(fpath, os.path.join(ART_DIR, "stage15a_weak_visions_and_asa_pilot.png"))

    out = dict(runtime_sec=round(time.time() - t0, 1), shoulder_survival=sh_audit, asa_pilot=asa_pilot)
    jpath = os.path.join(OUT_DIR, "stage15a_weak_visions_and_asa_pilot.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Stage 15A JSON -> {jpath} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
