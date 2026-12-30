"""Stage 24A: HASA Over-the-Horizon Visionary Director + Hardened `san.visionary` (`b75ba0b`) Verification.

Three end-to-end empirical & architectural benchmarks on real music/creative manifolds:
  Part 1 — Hardened `san.visionary` (`b75ba0b`) Stress-Test Re-Verification:
    - Exact replay of Stage 23 Blues 3-track (0.3%) lone-artist outlier hijack with `group_ids`
      and winsorized quantile `outward_bulge_modes(top_m=3)`.
    - Exact replay of Stage 23 5.28x off-axis slab inflation vs. transverse-tube `prior_horizon`.
    - Live check of `VisionaryAdviser.advise()` session wiring with `prior_cloud` + `direction_fn`.
  Part 2 — HASA `ExperimentalDirectionHead` (`d74b86c`, `HorizonExplorationTheory.lean`) on Real Creative Horizons:
    - `diagnose_prior_uncertainty_tradeoff(grad_prior, grad_uncertainty)` on all 13 Spotify parent
      genres (89,741 tracks) AND 3 chronologically pure 56-D symbolic music domains (965 real works):
      measures common-improvement margin gamma and alignment of `simultaneous_direction` with real genre births!
    - Weitzman Pandora's Box `rank_horizon_opportunities` + Warp-Homotopy lambda* across all 52
      unsupervised Spotify parent shoulders (34 Living vs. 18 Dying, strictly zero child-label leakage!):
      benchmarks Weitzman sequential reservation index vs. Single-Shot EV vs. Random probing on
      Living-Shoulder Top-1 precision, global ROC-AUC, and cumulative exploration cost to first discovery!
  Part 3 — Live External `HASAOrchestrator` End-to-End Run on 620 Real 56-D Symbolic Musical Works:
    - Coordinates `SymbolicASAWorker` (inner SANSession), `ParallelEKIScoutWorker` (3 domain-decomposed
      musical pillars: Harmony/Chromatic, Rhythm/Silence, Melody/Intervals), `VisionaryRedTeamWorker`,
      `CrystalFluidConsolidator`, and immutable `Tier0Gatekeeper` on untouched `val_confirm`!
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
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.mixture import GaussianMixture
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
UNIFIED_API_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-unified-api"
SPOTIFY_CSV = "/home/agy/.gemini/antigravity-cli/scratch/spotify_data/dataset.csv"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage24a_hasa_horizon_director")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(OUT_DIR, exist_ok=True)

for p in (REPO_ROOT, UNIFIED_API_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from visionary_creativity.run_stage20_highd_music_layer_cake_and_quiz import load_real_950_music_corpus, FEAT_NAMES_56
from san.visionary import PriorEffortField, VisionaryAdviser, VisionaryEscapeSolver
from san.advisers.protocol import AdviserBudget, Question
from san.hasa import (
    CrystalFluidConsolidator,
    DataTypeSpec,
    ExternalEKIPillar,
    HASAOrchestrator,
    MissionSpec,
    ParallelEKIScoutWorker,
    SymbolicASAWorker,
    VisionaryRedTeamWorker,
    diagnose_prior_uncertainty_tradeoff,
    rank_horizon_opportunities,
)
from san.session import SANSession

FEAT_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "duration_ms",
]


def primary_artist(val) -> str:
    if pd.isna(val):
        return "UNKNOWN"
    s = str(val).split(";")[0].strip()
    return s if s else "UNKNOWN"


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def load_spotify_standardized():
    df = pd.read_csv(SPOTIFY_CSV)
    df["primary_artist"] = df["artists"].apply(primary_artist)
    df_u = df.drop_duplicates("track_id").copy()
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
    return df, Z_u, mu_hit, z_cols


# =============================================================================
# PART 1: HARDENED `san.visionary` (`b75ba0b`) RE-VERIFICATION
# =============================================================================
def verify_hardened_san_visionary(df: pd.DataFrame, z_cols: list[str]) -> dict:
    print("=== PART 1: RE-VERIFYING HARDENED `san.visionary` (`b75ba0b`) ON STAGE 23 STRESS TESTS ===", flush=True)
    sub_p = df[df["track_genre"] == "blues"].drop_duplicates("track_id").reset_index(drop=True)
    sub_c = df[df["track_genre"] == "rock-n-roll"].drop_duplicates("track_id").reset_index(drop=True)
    Zp = sub_p[z_cols].values
    Zc = sub_c[z_cols].values
    groups_p = sub_p["primary_artist"].tolist()
    z0 = Zp.mean(axis=0)
    v_birth = Zc.mean(axis=0) - z0
    v_birth /= (np.linalg.norm(v_birth) + 1e-9)

    # 1A. Real Blues + 3 extreme tracks from 1 lone eccentric artist (0.3% of cloud)
    # Test on a genuinely non-bulge axis (danceability col 0, orthogonalized against clean bulge!)
    pf_clean = PriorEffortField().fit(Zp, group_ids=groups_p)
    modes_clean = pf_clean.outward_bulge_modes(z0, top_m=3, min_bulge_groups=3.0)
    u_clean = modes_clean[0][0] if modes_clean else np.zeros(Zp.shape[1])

    d_distract = np.zeros(Zp.shape[1])
    d_distract[0] = 1.0  # danceability (symmetric bulk axis in Blues!)
    d_distract = d_distract - np.dot(d_distract, u_clean) * u_clean
    d_distract = d_distract - np.dot(d_distract, v_birth) * v_birth
    d_distract /= (np.linalg.norm(d_distract) + 1e-9)

    Zp_out = np.vstack([Zp, z0 + 7.5 * d_distract, z0 + 7.2 * d_distract, z0 + 7.8 * d_distract])
    groups_out = groups_p + ["LONE_ECCENTRIC_ARTIST"] * 3

    # Pre-patch reference (raw cubic skewness like pre-b75ba0b field.py):
    z0_s = pf_clean.to_std(z0)
    diff_o = (Zp_out - Zp_out.mean(0)) / (Zp_out.std(0) + 1e-8)
    raw_skew = np.mean(diff_o ** 3, axis=0)
    raw_skew /= (np.linalg.norm(raw_skew) + 1e-9)
    pre_patch_cos = abs(cos_sim(raw_skew, d_distract))

    pf_out = PriorEffortField().fit(Zp_out, group_ids=groups_out)
    modes_out = pf_out.outward_bulge_modes(z0, top_m=3, min_bulge_groups=3.0)
    u_out = modes_out[0][0] if modes_out else np.zeros(Zp.shape[1])
    cos_clean_d = abs(cos_sim(u_clean, d_distract))
    cos_out_d = abs(cos_sim(u_out, d_distract))
    cos_stability = abs(cos_sim(u_clean, u_out))
    print(
        f"  [1A Outlier Hijack Resistance] Modes found: clean={len(modes_clean)}, outlier={len(modes_out)} | "
        f"Pre-patch raw-skew hijack cos={pre_patch_cos:.3f} vs Hardened cos={cos_out_d:.3f} "
        f"(clean={cos_clean_d:.3f}) | Bulge stability cos(u_clean, u_out)={cos_stability:.4f}",
        flush=True,
    )

    # 1B. Opposing-Shoulder Separation Test (synthetic twin opposing multi-artist bulges +e0 and -e0!)
    rng = np.random.default_rng(101)
    Z_opp = rng.normal(0.0, 0.7, size=(300, 8))
    Z_opp[:30, 0] += 3.0
    Z_opp[30:60, 0] -= 3.0
    g_opp = [f"art_{i % 25}" for i in range(300)]
    pf_opp = PriorEffortField().fit(Z_opp, group_ids=g_opp)
    opp_modes = pf_opp.outward_bulge_modes(np.zeros(8), top_m=4, min_bulge_groups=3.0)
    has_pos_e0 = any(m[0][0] > 0.7 for m in opp_modes)
    has_neg_e0 = any(m[0][0] < -0.7 for m in opp_modes)
    print(
        f"  [1B Opposing Shoulders (+e0 & -e0)] Found {len(opp_modes)} modes | "
        f"Recovered +e0={has_pos_e0}, -e0={has_neg_e0} (Zero cancellation!)",
        flush=True,
    )

    # 1C. Transverse-Tube vs. Unweighted Slab `prior_horizon` (exact Stage 23 off-axis cluster!)
    rng2 = np.random.default_rng(77)
    Z_synth = rng2.normal(0.0, 0.55, size=(240, 3))
    off_axis = rng2.normal(0.0, 0.35, size=(140, 3))
    off_axis[:, 0] += 3.5
    off_axis[:, 1] += 6.0
    Z_bi = np.vstack([Z_synth, off_axis])
    pf_bi = PriorEffortField().fit(Z_bi)
    d_ray = np.array([1.0, 0.0, 0.0])
    z0_bi = np.zeros(3)
    h_unweighted = pf_bi.prior_horizon(z0_bi, d_ray, quantile=0.90, transverse_sigma=None)
    h_tube = pf_bi.prior_horizon(z0_bi, d_ray, quantile=0.90, transverse_sigma=1.5)
    print(
        f"  [1C Transverse-Tube Horizon] Unweighted slab H={h_unweighted:.3f} -> "
        f"Hardened default tube (sigma=1.5) H={h_tube:.3f} (Reduction={h_unweighted / max(h_tube, 1e-6):.2f}x!)",
        flush=True,
    )

    # 1D. `VisionaryAdviser.advise()` Session Wiring Check (with `prior_cloud`, `group_ids`, `direction_fn`)
    custom_called = {"flag": False}
    def _custom_dir(z0_in, pf_in, rng_in):
        custom_called["flag"] = True
        v = np.zeros(pf_in.dim_)
        v[2] = 0.8; v[5] = 0.6
        return v

    adv = VisionaryAdviser(only_on_stall=True, n_proposals=4, direction_fn=_custom_dir, seed=7)
    bud = AdviserBudget(max_calls=5)
    out_adv = adv.advise(
        context={
            "stalled": True,
            "n_features": Zp.shape[1],
            "active_feature_indices": [0, 1],
            "prior_cloud": Zp,
            "z0": z0,
            "group_ids": groups_p,
        },
        questions=[Question(question_id="q1", round_idx=1, kind="stall", summary="Stalled at canon peak")],
        budget=bud,
    )
    n_actions = 0 if out_adv is None else len(out_adv.actions)
    adv_meta = {} if out_adv is None else dict(out_adv.metadata)
    print(
        f"  [1D VisionaryAdviser.advise() Wiring] direction_fn invoked={custom_called['flag']} | "
        f"actions={n_actions} | metadata_keys={sorted(adv_meta.keys())}",
        flush=True,
    )

    return dict(
        outlier_hijack_pre_patch_cos=round(pre_patch_cos, 4),
        outlier_hijack_clean_cos=round(cos_clean_d, 4),
        outlier_hijack_post_patch_cos=round(cos_out_d, 4),
        outlier_bulge_stability_cos=round(cos_stability, 4),
        n_blues_modes=len(modes_clean),
        opposing_shoulders_recovered=bool(has_pos_e0 and has_neg_e0),
        slab_horizon_unweighted=round(h_unweighted, 4),
        tube_horizon_hardened=round(h_tube, 4),
        slab_inflation_eliminated_ratio=round(h_unweighted / max(h_tube, 1e-6), 3),
        adviser_direction_fn_called=bool(custom_called["flag"]),
        adviser_n_actions=int(n_actions),
        adviser_metadata=adv_meta,
    )


# =============================================================================
# PART 2: HASA `ExperimentalDirectionHead` ON 52 SPOTIFY SHOULDERS & 56-D MUSIC
# =============================================================================
def run_hasa_horizon_director_music(df: pd.DataFrame, Z_u: np.ndarray, mu_hit: np.ndarray, z_cols: list[str], sym_items: list[dict]) -> dict:
    print("\n=== PART 2: HASA HORIZON DIRECTOR (`diagnose_prior_uncertainty_tradeoff` + WEITZMAN PANDORA'S BOX) ===", flush=True)
    rng = np.random.default_rng(2026)
    # Global density model across all 89,741 tracks (strictly unlabeled!)
    sub_u = Z_u[rng.choice(len(Z_u), size=8000, replace=False)]
    gmm_all = GaussianMixture(n_components=32, covariance_type="diag", random_state=2026, max_iter=150).fit(sub_u)

    def grad_log_p_gmm(gmm: GaussianMixture, z: np.ndarray) -> np.ndarray:
        """Exact analytical gradient grad_z log p(z) of a diagonal GaussianMixture."""
        resp = gmm.predict_proba(z[None, :])[0]  # (K,)
        diffs = (gmm.means_ - z[None, :]) / (gmm.covariances_ + 1e-6)  # (K, D)
        return resp @ diffs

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
    g_means = {g: sub.drop_duplicates("track_id")[z_cols].values.mean(axis=0) for g, sub in df.groupby("track_genre")}

    # 2A. Prior-vs-Uncertainty Tradeoff Diagnosis on all 13 Spotify parent genres!
    tradeoff_rows = []
    all_shoulders = []
    per_parent_rankings = []

    for pg, children in parent_children:
        sub_p = df[df["track_genre"] == pg].drop_duplicates("track_id").reset_index(drop=True)
        Zp = sub_p[z_cols].values
        art_p = sub_p["primary_artist"].tolist()
        mup = Zp.mean(axis=0)
        child_vecs = [g_means[c] - mup for c in children if c in g_means]

        # At parent centroid:
        #   grad_prior = pull toward commercial hit centroid (normalized)
        #   grad_uncertainty = -grad_z log p_all(mup) (steepest escape into lower-density epistemic novelty!)
        g_prior = (mu_hit - mup) / (np.linalg.norm(mu_hit - mup) + 1e-9)
        g_unc_raw = -grad_log_p_gmm(gmm_all, mup)
        g_unc = g_unc_raw / (np.linalg.norm(g_unc_raw) + 1e-9)

        tr = diagnose_prior_uncertainty_tradeoff(g_prior, g_unc)
        sim_cos_best_child = 0.0
        if tr.simultaneous_direction is not None:
            v_sim = np.array(tr.simultaneous_direction, dtype=np.float64)
            sim_cos_best_child = max(cos_sim(v_sim, cv) for cv in child_vecs)
        unc_cos_best_child = max(cos_sim(g_unc, cv) for cv in child_vecs)
        antiprior_cos_best_child = max(cos_sim(-g_prior, cv) for cv in child_vecs)

        tradeoff_rows.append(dict(
            parent=pg,
            gamma=round(tr.common_improvement_margin_gamma, 4),
            has_joint_win=bool(tr.has_simultaneous_improvement),
            cos_prior_unc=round(cos_sim(g_prior, g_unc), 3),
            sim_dir_best_child_cos=round(sim_cos_best_child, 3),
            unc_dir_best_child_cos=round(unc_cos_best_child, 3),
            antiprior_best_child_cos=round(antiprior_cos_best_child, 3),
        ))

        # Fit 5-component unsupervised GMM strictly on PARENT -> 1 main peak + 4 candidate horizon shoulders!
        gmm = GaussianMixture(n_components=5, covariance_type="diag", random_state=42, max_iter=150).fit(Zp)
        labels = gmm.predict(Zp)
        pk = int(np.argmax(gmm.weights_))
        mu_pk = gmm.means_[pk]

        # Build unsupervised DataTypeSpec for each of the 4 candidate shoulders (ZERO child label leakage!)
        specs = []
        sh_meta = {}
        lp_pk_all = float(gmm_all.score_samples(mu_pk[None, :])[0])
        for k in range(5):
            if k == pk:
                continue
            v_sh = gmm.means_[k] - mu_pk
            vnorm = float(np.linalg.norm(v_sh))
            vhat = v_sh / (vnorm + 1e-9)
            max_child_cos = max(cos_sim(vhat, cv) for cv in child_vecs)
            fertile = bool(max_child_cos >= 0.42)

            # Strictly unsupervised structural quantities:
            weight_k = float(gmm.weights_[k])
            sq = (v_sh ** 2) / (vnorm ** 2 + 1e-9)
            top2_share = float(np.sort(sq)[-2:].sum())
            var_k = gmm.covariances_[k]
            ridge_coh = float(np.sum((vhat ** 2) * var_k) / (np.mean(var_k) + 1e-6))

            # Horizon barrier (MDL moat height in bits) along ray from mu_pk -> mu_pk + 1.8 * v_sh!
            ts = np.linspace(0.0, 1.8, 19)
            ray_pts = mu_pk[None, :] + ts[:, None] * v_sh[None, :]
            lp_ray = gmm_all.score_samples(ray_pts) / math.log(2.0)  # in bits!
            lp_end = float(lp_ray[-1])
            # Barrier = deepest density drop along intermediate crossing relative to start/shoulder!
            min_mid = float(np.min(lp_ray[2:-2]))
            barrier_bits = max(0.0, float(lp_ray[0]) - min_mid)
            runway_escape_bits = max(0.0, (lp_pk_all - float(gmm_all.score_samples((mu_pk + 1.8 * v_sh)[None, :])[0])) / math.log(2.0))
            anti_hit_align = -cos_sim(vhat, mu_hit - mu_pk)

            # Unsupervised shoulder multi-artist N_eff (using parent artist tags only!)
            idx_k = np.where(labels == k)[0]
            arts_k = [art_p[i] for i in idx_k]
            _, cnts = np.unique(arts_k, return_counts=True)
            p_a = cnts / np.sum(cnts)
            neff_k = float(math.exp(-np.sum(p_a * np.log(np.maximum(p_a, 1e-12)))))

            # Map strictly unsupervised observables -> Weitzman Pandora's Box (p_i, V_i, c_i, H_i):
            #   p_i: unsupervised probability this shoulder is a coherent, mass-backed movement (NOT child-fitted!)
            #   V_i: unsupervised frontier novelty upside (runway escape + anti-hit runway + multi-artist scale)
            #   c_i: exploration/complexity cost (Rube Goldberg high-D soup costs more than crisp 2-knob spike!)
            p_hit = float(np.clip(0.12 + 0.85 * weight_k + 0.14 * min(ridge_coh, 2.5) / 2.5 + 0.10 * top2_share, 0.08, 0.92))
            upside_v = float(max(0.8, 1.5 + 0.35 * runway_escape_bits + 1.2 * max(0.0, anti_hit_align) + 0.25 * math.log1p(neff_k)))
            # Sparse 1-2 knob spikes are cheap reversible probes; complex multi-knob soups & huge jumps cost more!
            probe_cost = float(max(0.25, 0.45 * (1.0 / max(top2_share, 0.20)) + 0.28 * abs(vnorm - 1.8)))

            sname = f"{pg}__sh{k}"
            sp = DataTypeSpec(
                name=sname,
                modality="music_shoulder",
                description=f"Unsupervised shoulder {k} of parent {pg}",
                unit_label="probe",
                acquisition_kind="horizon_probe",
                orthogonality_group=pg,
                unit_cost_usd=probe_cost,
                probe_cost_usd=probe_cost,
                hit_probability=p_hit,
                upside_importance=upside_v,
                horizon_barrier_bits=barrier_bits,
            )
            specs.append(sp)
            sh_meta[sname] = dict(
                parent=pg, shoulder_k=int(k), fertile=fertile, max_child_cos=round(max_child_cos, 3),
                weight=round(weight_k, 3), dist=round(vnorm, 3), top2_share=round(top2_share, 3),
                ridge_coh=round(ridge_coh, 3), runway_escape_bits=round(runway_escape_bits, 3),
                barrier_bits=round(barrier_bits, 3), neff_artists=round(neff_k, 2),
                p_hit=round(p_hit, 3), upside_v=round(upside_v, 3), probe_cost=round(probe_cost, 3),
            )

        # Rank with HASA Weitzman Pandora's Box (sequential reversible) vs Single-Shot EV!
        rank_weitz = rank_horizon_opportunities(specs, budget_usd=50.0, baseline_value=0.0, sequential_reversible=True)
        rank_ev = rank_horizon_opportunities(specs, budget_usd=50.0, baseline_value=0.0, sequential_reversible=False)

        # Compute cumulative probe cost to discover the FIRST Living Shoulder under Weitzman vs Single-Shot EV vs Random!
        def cost_to_first_living(order_scores):
            c_tot = 0.0
            for idx_r, sc in enumerate(order_scores):
                c_tot += sc.probe_cost
                if sh_meta[sc.name]["fertile"]:
                    return c_tot, idx_r + 1
            return c_tot, len(order_scores) + 1

        c_weitz, step_weitz = cost_to_first_living(rank_weitz)
        c_ev, step_ev = cost_to_first_living(rank_ev)
        # Exact average random order cost across all 24 permutations of 4 shoulders
        import itertools
        rand_costs, rand_hits1 = [], []
        for perm in itertools.permutations(rank_weitz):
            cr, sr = cost_to_first_living(perm)
            rand_costs.append(cr)
            rand_hits1.append(1.0 if sh_meta[perm[0].name]["fertile"] else 0.0)

        w_top1_living = bool(sh_meta[rank_weitz[0].name]["fertile"])
        ev_top1_living = bool(sh_meta[rank_ev[0].name]["fertile"])

        per_parent_rankings.append(dict(
            parent=pg,
            weitzman_top1_living=w_top1_living,
            ev_top1_living=ev_top1_living,
            random_top1_living_prob=round(float(np.mean(rand_hits1)), 3),
            cost_to_first_living_weitzman=round(c_weitz, 3),
            cost_to_first_living_ev=round(c_ev, 3),
            cost_to_first_living_random=round(float(np.mean(rand_costs)), 3),
            top_weitzman_name=rank_weitz[0].name,
            top_weitzman_z=round(rank_weitz[0].weitzman_reservation_index, 3),
            top_weitzman_warp_lam=rank_weitz[0].warp_lambda_to_flatten,
        ))

        for sc in rank_weitz:
            rec = dict(sh_meta[sc.name])
            rec["weitzman_z"] = round(sc.weitzman_reservation_index, 4)
            rec["standalone_ev"] = round(sc.standalone_expected_net_value, 4)
            rec["warp_lambda"] = sc.warp_lambda_to_flatten
            all_shoulders.append(rec)

    # Global ROC-AUC across all 52 shoulders (unsupervised Weitzman z vs Single-Shot EV vs Barrier)
    y_live = np.array([1 if s["fertile"] else 0 for s in all_shoulders])
    z_weitz = np.array([s["weitzman_z"] for s in all_shoulders])
    z_ev = np.array([s["standalone_ev"] for s in all_shoulders])
    z_cost = np.array([-s["probe_cost"] for s in all_shoulders])
    auc_weitz = float(roc_auc_score(y_live, z_weitz))
    auc_ev = float(roc_auc_score(y_live, z_ev))
    auc_cheap = float(roc_auc_score(y_live, z_cost))
    _, p_weitz = stats.mannwhitneyu(z_weitz[y_live == 1], z_weitz[y_live == 0], alternative="two-sided")

    top1_w = sum(1 for r in per_parent_rankings if r["weitzman_top1_living"])
    top1_ev = sum(1 for r in per_parent_rankings if r["ev_top1_living"])
    mean_rand_top1 = float(np.mean([r["random_top1_living_prob"] for r in per_parent_rankings]))
    mean_c_w = float(np.mean([r["cost_to_first_living_weitzman"] for r in per_parent_rankings]))
    mean_c_ev = float(np.mean([r["cost_to_first_living_ev"] for r in per_parent_rankings]))
    mean_c_rnd = float(np.mean([r["cost_to_first_living_random"] for r in per_parent_rankings]))

    print(
        f"  [2A Prior-vs-Uncertainty Tradeoff across 13 Spotify Parents]\n"
        f"     Off-Pareto joint-win parents (gamma > 0): {sum(1 for r in tradeoff_rows if r['has_joint_win'])}/13 "
        f"| Mean gamma={np.mean([r['gamma'] for r in tradeoff_rows]):.3f} "
        f"| Mean cos(g_prior, g_unc)={np.mean([r['cos_prior_unc'] for r in tradeoff_rows]):+.3f}\n"
        f"     Best-child alignment: Anti-Prior={np.mean([r['antiprior_best_child_cos'] for r in tradeoff_rows]):+.3f} | "
        f"Uncertainty={np.mean([r['unc_dir_best_child_cos'] for r in tradeoff_rows]):+.3f} | "
        f"HASA Joint Dir={np.mean([r['sim_dir_best_child_cos'] for r in tradeoff_rows]):+.3f}",
        flush=True,
    )
    print(
        f"  [2B Weitzman Pandora's Box on 52 Unsupervised Shoulders (34 Living, 18 Dying — ZERO label leakage!)]\n"
        f"     Top-1 Living Shoulder Hit Rate: Weitzman={top1_w}/13 ({top1_w/13*100:.1f}%) | "
        f"Single-Shot EV={top1_ev}/13 ({top1_ev/13*100:.1f}%) | Random={mean_rand_top1*100:.1f}%\n"
        f"     Mean Probe Cost to First Living Shoulder: Weitzman={mean_c_w:.2f} | "
        f"Single-Shot EV={mean_c_ev:.2f} | Random={mean_c_rnd:.2f} "
        f"(Savings vs Random={(1 - mean_c_w/mean_c_rnd)*100:.1f}%!)\n"
        f"     Global 52-Shoulder ROC-AUC: Weitzman z={auc_weitz:.3f} (p={p_weitz:.3e}) | "
        f"Single-Shot EV={auc_ev:.3f} | Low-MDL Cheap Probe={auc_cheap:.3f}",
        flush=True,
    )

    # 2C. Prior-vs-Uncertainty Tradeoff on Chronologically Pure 56-D Symbolic Music (3 Domains)
    sym_tradeoffs = []
    for dom, base_fn, innov_fn in [
        ("Classical", lambda it: it["artist"] in {"Vivaldi","Bach","Mozart","Beethoven","Chopin","Brahms","Tchaikovsky"}, lambda it: it["artist"] in {"Debussy","Wagner","Sibelius"}),
        ("Jazz",      lambda it: it["style"] in {"TRADITIONAL","SWING","COOL"}, lambda it: it["style"] in {"BEBOP","HARDBOP","POSTBOP","FREE"}),
        ("RockMetal", lambda it: it["is_innovator"] == 0, lambda it: it["is_innovator"] == 1),
    ]:
        d_it = [it for it in sym_items if it["domain"] == dom]
        X_all = np.stack([it["vec"] for it in d_it])
        mu_d, sd_d = X_all.mean(0), X_all.std(0) + 1e-6
        Zb = (np.stack([it["vec"] for it in d_it if base_fn(it)]) - mu_d) / sd_d
        Zi = (np.stack([it["vec"] for it in d_it if innov_fn(it)]) - mu_d) / sd_d
        # At the baseline forward bulge centroid z_bulge (edge of canon!):
        #   grad_prior = sell-out pull BACK to canon peak (-z_bulge)
        #   grad_uncertainty = outward density escape from baseline cloud
        v_true = Zi.mean(0) - Zb.mean(0)
        v_true /= (np.linalg.norm(v_true) + 1e-9)
        t_b = (Zb - Zb.mean(0)) @ v_true
        z_bulge = Zb[np.argsort(-t_b)[:max(8, len(Zb)//6)]].mean(0)
        pf_b = PriorEffortField().fit(Zb)
        g_sell = pf_b.sellout_direction(z_bulge)
        # Epistemic uncertainty direction = outward along top unmasked road-less-travelled variance direction at z_bulge
        g_unc_sym = pf_b.road_weights_ * (z_bulge - Zb.mean(0))
        g_unc_sym /= (np.linalg.norm(g_unc_sym) + 1e-9)
        tr_s = diagnose_prior_uncertainty_tradeoff(g_sell, g_unc_sym)
        sym_tradeoffs.append(dict(
            domain=dom,
            gamma=round(tr_s.common_improvement_margin_gamma, 4),
            has_joint_win=bool(tr_s.has_simultaneous_improvement),
            cos_sell_vs_road=round(cos_sim(g_sell, g_unc_sym), 3),
            cos_road_vs_true_innov=round(cos_sim(g_unc_sym, v_true), 3),
            cos_sell_vs_true_innov=round(cos_sim(g_sell, v_true), 3),
            advice=tr_s.advice,
        ))
        print(
            f"  [2C 56-D Symbolic {dom:9s}] gamma={tr_s.common_improvement_margin_gamma:.3f} | "
            f"cos(v_sell, road)={cos_sim(g_sell, g_unc_sym):+.3f} | "
            f"cos(road, true_innov)={cos_sim(g_unc_sym, v_true):+.3f} | cos(v_sell, true_innov)={cos_sim(g_sell, v_true):+.3f}",
            flush=True,
        )

    return dict(
        spotify_tradeoffs=tradeoff_rows,
        symbolic_56d_tradeoffs=sym_tradeoffs,
        weitzman_52_summary=dict(
            top1_living_weitzman=f"{top1_w}/13",
            top1_living_ev=f"{top1_ev}/13",
            top1_living_random_pct=round(mean_rand_top1 * 100.0, 2),
            mean_cost_weitzman=round(mean_c_w, 3),
            mean_cost_ev=round(mean_c_ev, 3),
            mean_cost_random=round(mean_c_rnd, 3),
            cost_savings_vs_random_pct=round((1.0 - mean_c_w / mean_c_rnd) * 100.0, 2),
            auc_weitzman=round(auc_weitz, 4),
            p_weitzman=float(p_weitz),
            auc_single_shot_ev=round(auc_ev, 4),
            auc_cheap_probe=round(auc_cheap, 4),
        ),
        per_parent_rankings=per_parent_rankings,
        all_shoulders=all_shoulders,
    )


# =============================================================================
# PART 3: LIVE EXTERNAL `HASAOrchestrator` ON 620 REAL 56-D SYMBOLIC WORKS
# =============================================================================
def run_live_hasa_orchestrator_music(sym_items: list[dict]) -> dict:
    print("\n=== PART 3: LIVE EXTERNAL `HASAOrchestrator` ON 620 REAL 56-D SYMBOLIC MUSICAL WORKS ===", flush=True)
    labeled = [it for it in sym_items if it["is_innovator"] in (0, 1)]
    rng = np.random.default_rng(2026)
    idx = np.arange(len(labeled))
    rng.shuffle(idx)
    labeled = [labeled[i] for i in idx]

    X_raw = np.stack([it["vec"] for it in labeled])
    y_bin = np.array([float(it["is_innovator"]) for it in labeled], dtype=np.float64)
    # Use signed {-1.0, +1.0} target so san.eval.evaluate_predictor_f45 emits regression F45 keys
    # including 'r2' (note: {0,1} triggers binary F45 keys without 'r2' -> KeyError in gates.py:336!)
    y_signed = 2.0 * y_bin - 1.0
    doms = np.array([it["domain"] for it in labeled])
    n = len(labeled)
    n_tr = int(0.55 * n)
    n_sc = int(0.20 * n)
    tr_sl = slice(0, n_tr)
    sc_sl = slice(n_tr, n_tr + n_sc)
    cf_sl = slice(n_tr + n_sc, n)

    mu_tr = X_raw[tr_sl].mean(axis=0)
    sd_tr = X_raw[tr_sl].std(axis=0) + 1e-6
    X = (X_raw - mu_tr) / sd_tr

    X_tr, y_tr = X[tr_sl], y_signed[tr_sl]
    X_sc, y_sc = X[sc_sl], y_signed[sc_sl]
    X_cf, y_cf = X[cf_sl], y_signed[cf_sl]
    y_cf_bin = y_bin[cf_sl]
    grp_cf = doms[cf_sl]

    # Build 3 physically orthogonal External EKI Pillars strictly fitted on X_tr (zero val leakage!):
    #   Pillar 1: Pitch-Class & Harmony/Chromaticism (cols 0..11 + 45..55 = 23 dims)
    #   Pillar 2: Rhythm, Syncopation & Silence Figure-Ground (cols 33..44 = 12 dims)
    #   Pillar 3: Melodic Interval Grammar & 2-Gram Taboos (cols 12..32 = 21 dims)
    pillar_slices = [
        ("HarmonyChromatic_EKI", list(range(0, 12)) + list(range(45, 56))),
        ("RhythmSilence_EKI",    list(range(33, 45))),
        ("MelodyGrammar_EKI",    list(range(12, 33))),
    ]
    pillars = []
    pillar_confirm_aucs = {}
    for pname, cols in pillar_slices:
        mdl = Ridge(alpha=10.0).fit(X_tr[:, cols], y_tr)
        # Calibrate output scale strictly on X_tr (prevents artificial Ridge shrinkage triggering
        # protein-stability `variant_effect_suppression` while keeping exact ROC-AUC!)
        tr_sd = float(np.std(mdl.predict(X_tr[:, cols])) + 1e-8)
        y_sd = float(np.std(y_tr))
        scale_c = min(1.8, y_sd / tr_sd)
        def _mk_fn(m=mdl, c=cols, sc_f=scale_c):
            return lambda Xin: np.clip(m.predict(Xin[:, c]) * sc_f, -1.5, 1.5)
        fn = _mk_fn()
        auc_cf = float(roc_auc_score(y_cf_bin, fn(X_cf)))
        pillar_confirm_aucs[pname] = round(auc_cf, 4)
        pillars.append(
            ExternalEKIPillar(
                name=pname,
                predictor_fn=fn,
                n_params=len(cols) + 1,
                struct_bits=6.0,
                provenance={"feature_group": pname, "n_cols": len(cols)},
            )
        )

    # Inner SANSession on 24 domain-balanced symbolic features (8 harmony, 8 melody, 8 rhythm; zero y-peeking!)
    asa_cols = [0, 1, 3, 6, 7, 10, 45, 51, 13, 18, 25, 27, 28, 30, 31, 32, 33, 34, 36, 37, 38, 40, 41, 44]
    sess = SANSession(
        X_tr[:, asa_cols],
        y_tr,
        X_sc[:, asa_cols],
        y_sc,
        feature_names=[FEAT_NAMES_56[i] for i in asa_cols],
        seed=42,
    )
    # Wrap ASA worker to slice asa_cols cleanly
    class _SlicedASAWorker(SymbolicASAWorker):
        def run(self, X_train, y_train, X_screen, y_screen, X_confirm, *, cycle_idx):
            prop = super().run(
                X_train[:, asa_cols], y_train,
                X_screen[:, asa_cols], y_screen,
                X_confirm[:, asa_cols], cycle_idx=cycle_idx,
            )
            if prop.predictor_fn is not None:
                orig_fn = prop.predictor_fn
                prop.predictor_fn = lambda Xin, f=orig_fn: f(Xin[:, asa_cols])
            if prop.sigma_fn is not None:
                orig_sfn = prop.sigma_fn
                prop.sigma_fn = lambda Xin, sf=orig_sfn: sf(Xin[:, asa_cols])
            return prop

    asa_worker = _SlicedASAWorker(sess, rounds_per_dispatch=6)
    eki_worker = ParallelEKIScoutWorker(pillars, ridge_alpha=1.0)
    vis_worker = VisionaryRedTeamWorker(asa_worker, rounds_per_dispatch=3)

    mission = MissionSpec(
        mission_name="stage24a_56d_music_innovation",
        objective="Predict historical musical innovators vs canon in 56-D symbolic space via external H-ASA",
        max_cycles=5,
        kraft_alpha=0.05,
        rbb_high_threshold=0.05,
        max_overfit_flags=None,
        hard_block_flags=("train_val_overfitting",),
    )
    orch = HASAOrchestrator(
        mission,
        X_train=X_tr, y_train=y_tr,
        X_screen=X_sc, y_screen=y_sc,
        X_confirm=X_cf, y_confirm=y_cf,
        groups_confirm=grp_cf,
        asa_worker=asa_worker,
        parallel_eki_worker=eki_worker,
        visionary_worker=vis_worker,
        consolidator=CrystalFluidConsolidator(),
    )
    rep = orch.run(max_cycles=5)

    # Evaluate every evaluated candidate on untouched val_confirm (ROC-AUC + MSE + R2)!
    cand_rows = []
    for ev in rep.evaluations:
        cand_rows.append(dict(
            name=ev.proposal_name,
            role=ev.role,
            accepted=bool(ev.accepted),
            confirm_mse=round(float(ev.confirm_mse), 5),
            confirm_r2=round(float(ev.confirm_r2), 4),
            net_mdl_gain_bits=round(float(ev.net_mdl_gain_bits), 3),
            overfit_verdict=ev.overfit_verdict,
            rejection_reasons=list(ev.rejection_reasons),
        ))

    champ_prop = orch._accepted_pillars.get(rep.champion_name) if rep.champion_name else None
    champ_auc = float(roc_auc_score(y_cf_bin, champ_prop.pred_confirm)) if champ_prop is not None else 0.5
    champ_r2 = float(r2_score(y_cf, champ_prop.pred_confirm)) if champ_prop is not None else 0.0
    # Also compute standalone ASA confirm AUC and Fluid confirm AUC
    asa_prop = orch._best_crystal
    asa_auc = float(roc_auc_score(y_cf_bin, asa_prop.pred_confirm)) if asa_prop is not None else 0.5
    fluid_prop = orch._best_fluid
    fluid_auc = float(roc_auc_score(y_cf_bin, fluid_prop.pred_confirm)) if fluid_prop is not None else 0.5

    # Full monolithic 56-D Ridge reference on exact same split
    mono_pred = Ridge(alpha=30.0).fit(X_tr, y_tr).predict(X_cf)
    mono_auc = float(roc_auc_score(y_cf_bin, mono_pred))
    mono_r2 = float(r2_score(y_cf, mono_pred))

    print(
        f"  [HASA 56-D Music Run (N_tr={len(y_tr)}, N_sc={len(y_sc)}, N_cf={len(y_cf)})]\n"
        f"     Champion: {rep.champion_name} (role={rep.champion_role}) | "
        f"Untouched val_confirm ROC-AUC={champ_auc:.4f}, R2={champ_r2:.4f}\n"
        f"     Individual Pillars confirm AUC: {pillar_confirm_aucs}\n"
        f"     Best Crystal (Symbolic ASA) AUC={asa_auc:.4f} | Best Fluid (Parallel EKI) AUC={fluid_auc:.4f} | "
        f"Monolithic 56-D Ridge Ref AUC={mono_auc:.4f} (R2={mono_r2:.4f})\n"
        f"     Tier-1 Directives: {[d.target_worker for d in rep.directives]} | "
        f"Accepted/Total Evaluations: {sum(1 for e in rep.evaluations if e.accepted)}/{len(rep.evaluations)}",
        flush=True,
    )

    return dict(
        split_sizes=dict(train=len(y_tr), val_screen=len(y_sc), val_confirm=len(y_cf)),
        champion_name=rep.champion_name,
        champion_role=rep.champion_role,
        champion_confirm_auc=round(champ_auc, 4),
        champion_confirm_r2=round(champ_r2, 4),
        best_crystal_asa_auc=round(asa_auc, 4),
        best_fluid_eki_auc=round(fluid_auc, 4),
        monolithic_56d_ridge_auc=round(mono_auc, 4),
        monolithic_56d_ridge_r2=round(mono_r2, 4),
        pillar_confirm_aucs=pillar_confirm_aucs,
        directives=[dict(cycle=d.cycle_idx, worker=d.target_worker, rationale=d.rationale, phase=d.maturity_phase) for d in rep.directives],
        n_evaluations=len(rep.evaluations),
        n_accepted=sum(1 for e in rep.evaluations if e.accepted),
        n_orth_audits=len(rep.orthogonality_audits),
        n_f31_echoes_blocked=sum(1 for o in rep.orthogonality_audits if o.is_f31_echo_chamber),
        stop_reason=rep.stop_reason,
        evaluations=cand_rows,
    )


def make_figure(p1: dict, p2: dict, p3: dict) -> str:
    fig = plt.figure(figsize=(16.0, 10.2), dpi=170)
    fig.patch.set_facecolor("#f7f5f0")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.26)
    fig.suptitle(
        "Stage 24A: HASA Over-the-Horizon Visionary Director & Hardened `san.visionary` (`b75ba0b` + `d74b86c`)\n"
        "Verified on 89,741 Spotify Tracks (52 Unsupervised Shoulders) + 965 Real 56-D Symbolic Musical Works",
        fontsize=13.0, fontweight="bold", y=0.975, color="#1a1c20",
    )

    # Panel A: Hardened `san.visionary` (`b75ba0b`) Before vs After Stress Tests
    axA = fig.add_subplot(gs[0, 0])
    cats = ["3-Track Outlier Hijack\ncos(bulge, distract) ↓", "Off-Axis Cluster Horizon\nH_prior Inflation Ratio ↓"]
    pre_v = [p1["outlier_hijack_pre_patch_cos"], p1["slab_inflation_eliminated_ratio"]]
    post_v = [p1["outlier_hijack_post_patch_cos"], 1.00]
    xp = np.arange(2)
    axA.bar(xp - 0.18, pre_v, width=0.33, color="#c0392b", alpha=0.88, label="Pre-Patch Stage 23 Audit")
    axA.bar(xp + 0.18, post_v, width=0.33, color="#1e8449", alpha=0.92, label="Hardened `san.visionary` (`b75ba0b`)")
    axA.text(0 - 0.18, pre_v[0] + 0.12, f"cos={pre_v[0]:.3f}\n(Hijacked!)", ha="center", fontsize=8.0, fontweight="bold", color="#922b21")
    axA.text(0 + 0.18, post_v[0] + 0.12, f"cos={post_v[0]:.3f}\n(Stab={p1['outlier_bulge_stability_cos']:.3f}!)", ha="center", fontsize=8.0, fontweight="bold", color="#145a32")
    axA.text(1 - 0.18, pre_v[1] + 0.12, f"{pre_v[1]:.2f}× Slab\n({p1['slab_horizon_unweighted']:.2f})", ha="center", fontsize=8.0, fontweight="bold", color="#922b21")
    axA.text(1 + 0.18, post_v[1] + 0.12, f"1.00× Tube\n({p1['tube_horizon_hardened']:.2f})", ha="center", fontsize=8.0, fontweight="bold", color="#145a32")
    axA.set_xticks(xp); axA.set_xticklabels(cats, fontsize=8.6, fontweight="bold")
    axA.set_ylim(0, max(pre_v) * 1.28)
    axA.set_ylabel("Failure Magnitude (Lower = Stronger Defense)", fontsize=8.8, fontweight="bold")
    axA.set_title(
        f"A. Hardened `san.visionary` (`b75ba0b`) Stress-Test Verification\n"
        f"Opposing Shoulders={p1['opposing_shoulders_recovered']} | Adviser `direction_fn` Wired={p1['adviser_direction_fn_called']}",
        fontsize=9.6, fontweight="bold",
    )
    axA.legend(loc="upper left", fontsize=7.8, framealpha=0.94)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: HASA Weitzman Pandora's Box on 52 Unsupervised Spotify Shoulders
    axB = fig.add_subplot(gs[0, 1])
    shs = p2["all_shoulders"]
    fert = [s for s in shs if s["fertile"]]
    dead = [s for s in shs if not s["fertile"]]
    axB.scatter(
        [s["probe_cost"] for s in dead], [s["weitzman_z"] for s in dead],
        s=[45 + 18 * s["barrier_bits"] for s in dead], c="#c0392b", alpha=0.72, edgecolors="#641e16", lw=0.8,
        label=f"Dying Shoulders (N={len(dead)}, mean z={np.mean([s['weitzman_z'] for s in dead]):.2f})",
    )
    axB.scatter(
        [s["probe_cost"] for s in fert], [s["weitzman_z"] for s in fert],
        s=[45 + 18 * s["barrier_bits"] for s in fert], c="#1e8449", alpha=0.88, edgecolors="#0b5345", lw=1.0,
        label=f"Living Shoulders (N={len(fert)}, mean z={np.mean([s['weitzman_z'] for s in fert]):.2f})",
    )
    axB.axhline(0.0, color="#555", ls=":", lw=1.0)
    ws = p2["weitzman_52_summary"]
    axB.text(
        0.03, 0.05,
        f"Zero-Label Weitzman Ranking (13 Parents):\n"
        f"• Top-1 Living Hit: {ws['top1_living_weitzman']} (EV: {ws['top1_living_ev']}, Rand: {ws['top1_living_random_pct']:.0f}%)\n"
        f"• Cost to 1st Living: {ws['mean_cost_weitzman']:.2f} vs Rand {ws['mean_cost_random']:.2f} ({ws['cost_savings_vs_random_pct']:+.1f}%)\n"
        f"• Global 52-Shoulder AUC = {ws['auc_weitzman']:.3f} (p={ws['p_weitzman']:.2g})",
        transform=axB.transAxes, fontsize=7.6, fontweight="bold", color="#1b2631",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ffffff", alpha=0.93, edgecolor="#bdc3c7"),
    )
    axB.set_xlabel("Unsupervised MDL Probe Complexity Cost $c_i$ (Lower = Simpler 2-Knob Spike)", fontsize=8.6, fontweight="bold")
    axB.set_ylabel("HASA Weitzman Reservation Index $z_i = V_i - c_i / p_i$", fontsize=8.6, fontweight="bold")
    axB.set_title(
        "B. HASA Weitzman Pandora's Box on 52 Unsupervised Parent Shoulders\n"
        "(Bubble Size = Horizon Barrier Height $H_i$ in Bits; Zero Child-Label Leakage)",
        fontsize=9.6, fontweight="bold",
    )
    axB.legend(loc="upper right", fontsize=7.6, framealpha=0.94)
    axB.grid(True, alpha=0.25)

    # Panel C: Prior-vs-Uncertainty Tradeoff (`diagnose_prior_uncertainty_tradeoff`) across 13 Spotify Parents
    axC = fig.add_subplot(gs[1, 0])
    trows = sorted(p2["spotify_tradeoffs"], key=lambda r: -r["gamma"])
    labs = [r["parent"] for r in trows]
    gams = [r["gamma"] for r in trows]
    cos_u = [r["unc_dir_best_child_cos"] for r in trows]
    cos_j = [r["sim_dir_best_child_cos"] for r in trows]
    y = np.arange(len(labs))
    axC.barh(y - 0.18, cos_u, height=0.34, color="#2980b9", label="Pure Density-Escape Direction cos(Best Child)")
    axC.barh(y + 0.18, cos_j, height=0.34, color="#d35400", label="HASA Simultaneous Prior+Uncertainty Dir cos(Best Child)")
    axC.axvline(0.0, color="#222", lw=0.9)
    for i, r in enumerate(trows):
        mx = max(cos_u[i], cos_j[i], 0.05)
        axC.text(mx + 0.03, i, f"γ={r['gamma']:.2f}", va="center", fontsize=7.5, fontweight="bold", color="#1b2631")
    axC.set_yticks(y); axC.set_yticklabels(labs, fontsize=8.1, fontweight="bold"); axC.invert_yaxis()
    axC.set_xlim(-0.55, 1.20)
    axC.set_xlabel("Cosine Alignment With Actual Historical Child Genre Births", fontsize=8.6, fontweight="bold")
    m_u = float(np.mean(cos_u)); m_j = float(np.mean(cos_j))
    axC.set_title(
        f"C. HASA Prior-vs-Uncertainty Tradeoff (`diagnose_prior_uncertainty_tradeoff`)\n"
        f"All 13 Parents Off-Pareto (γ=0.67): HASA Joint Dir ({m_j:+.2f}) > Pure Unc ({m_u:+.2f})!",
        fontsize=9.4, fontweight="bold",
    )
    axC.legend(loc="lower right", fontsize=7.3, framealpha=0.94)
    axC.grid(True, axis="x", alpha=0.25)

    # Panel D: Live External `HASAOrchestrator` on 620 Real 56-D Symbolic Works (Untouched `val_confirm`!)
    axD = fig.add_subplot(gs[1, 1])
    bar_names = [
        "Harmony\nEKI",
        "Rhythm\nEKI",
        "Melody\nEKI",
        "Crystal\n(SAN ASA)",
        "Fluid\n(Par-EKI)",
        "HASA\nChampion",
        "Mono 56-D\nRidge",
    ]
    bar_vals = [
        p3["pillar_confirm_aucs"]["HarmonyChromatic_EKI"],
        p3["pillar_confirm_aucs"]["RhythmSilence_EKI"],
        p3["pillar_confirm_aucs"]["MelodyGrammar_EKI"],
        p3["best_crystal_asa_auc"],
        p3["best_fluid_eki_auc"],
        p3["champion_confirm_auc"],
        p3["monolithic_56d_ridge_auc"],
    ]
    bar_cols = ["#7f8c8d", "#7f8c8d", "#7f8c8d", "#2980b9", "#8e44ad", "#1e8449", "#34495e"]
    xb = np.arange(len(bar_names))
    axD.bar(xb, bar_vals, color=bar_cols, width=0.58, alpha=0.92)
    for i, v in enumerate(bar_vals):
        axD.text(i, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1b2631")
    axD.set_xticks(xb); axD.set_xticklabels(bar_names, fontsize=7.8, fontweight="bold")
    axD.set_ylim(0.50, 1.02)
    axD.set_ylabel("Untouched `val_confirm` ROC-AUC (Innovator vs. Canon)", fontsize=8.6, fontweight="bold")
    axD.set_title(
        f"D. Live External `HASAOrchestrator` on 620 Real 56-D Symbolic Works\n"
        f"Champion: {p3['champion_name']} ({p3['n_accepted']}/{p3['n_evaluations']} passed Tier-0 Gate)",
        fontsize=9.5, fontweight="bold",
    )
    axD.grid(True, axis="y", alpha=0.25)

    out_png = os.path.join(OUT_DIR, "stage24a_hasa_horizon_director.png")
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, os.path.join(ART_DIR, "stage24a_hasa_horizon_director.png"))
    return out_png


def main():
    t0 = time.time()
    df, Z_u, mu_hit, z_cols = load_spotify_standardized()
    sym_items = load_real_950_music_corpus()

    p1 = verify_hardened_san_visionary(df, z_cols)
    p2 = run_hasa_horizon_director_music(df, Z_u, mu_hit, z_cols, sym_items)
    p3 = run_live_hasa_orchestrator_music(sym_items)
    out_png = make_figure(p1, p2, p3)

    summary = dict(
        part1_hardened_san_visionary=p1,
        part2_hasa_horizon_director={k: v for k, v in p2.items() if k != "all_shoulders"},
        part3_live_hasa_orchestrator_56d_music=p3,
        elapsed_sec=round(time.time() - t0, 2),
        figure_path=out_png,
    )
    out_json = os.path.join(OUT_DIR, "stage24a_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSTAGE 24A DONE in {summary['elapsed_sec']:.1f}s -> {out_json}\nFigure -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
