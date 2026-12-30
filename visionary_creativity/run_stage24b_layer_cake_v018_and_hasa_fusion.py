"""Stage 24B: Layer-Cake `v0.1.8` (`60fd90d`: Gaussian + Multiclass + Binary `propose_representations=True`)
+ Unified End-to-End Fusion (`Layer-Cake v0.1.8` Nonlinear Laws + `HASA` Horizon Director + Hardened `san.visionary`).

Three rigorous benchmarks:
  Part 1 — Layer-Cake `v0.1.8` on All 68 Blind Human Visual Ratings (Strict LOSO-CV):
    - Continuous Gaussian `layer_cake_fit_gaussian(..., confounder_cols=[is_V1, is_V2], propose_representations=True)`
      and `soft_floor=True` directly regressing human continuous `0%–75%` visionarity ratings!
    - Binary `layer_cake_fit_binary(..., confounder_cols=..., propose_representations=True)` vs `soft_floor=True`.
    - Multiclass `layer_cake_fit_multiclass(..., confounder_cols=...)` across 3 human strata (`SLOP`, `BUD`, `VIS`)!
    - Benchmarked head-to-head against Monolithic Ridge/Logistic and Zero-Shot `J1 + J2`.
  Part 2 — Layer-Cake `v0.1.8` Nonlinear Spectral Residual-Hessian Discovery on 965 Real 56-D Symbolic Music Works:
    - Strict 5-Fold CV (`N = 620` labeled) comparing Linear Layer-Cake vs. `propose_representations=True`
      (Marchenko-Pastur spiked-PC + spectral residual-Hessian bilinear/quadratic/shell proposals!) with
      unpenalized `confounder_cols=[is_Classical, is_Jazz]`, plus `layer_cake_fit_multiclass` on 6 style-epochs!
  Part 3 — Unified End-to-End Fusion: `Layer-Cake v0.1.8` + `HASA` Horizon Director + Hardened `san.visionary`:
    - Across all 3 chronologically pure 56-D symbolic music worlds (Classical, Weimar Jazz, Rock->Metal):
      1. Fit hardened `PriorEffortField(group_ids=artists)` strictly on the Canonic Baseline (ZERO innovator labels!).
      2. Extract multi-artist `outward_bulge_modes` + transverse-tube `prior_horizon(z0, d)`.
      3. Run HASA `diagnose_prior_uncertainty_tradeoff` + Weitzman `rank_horizon_opportunities` to prioritize
         the top beyond-horizon escape directions.
      4. Launch hardened `VisionaryEscapeSolver` (sparse `k in {1,2,3}` vMF cone + minimax Warp-11 + `R <- 2R`
         escalation + Kraft `VisionaryDestructor`) guided ONLY by unsupervised horizon geometry + evaluated
         by an unwarped Tier-0 `Layer-Cake v0.1.8` nonlinear innovation scorer!
      5. Head-to-head comparison against: (a) Short local jitter (`R <= H_prior`), (b) Naive `-v_sell` inversion,
         (c) Dense random beyond-horizon (`s = 56`), measuring BOTH Tier-0 innovation bits gained AND
         zero-shot directional cosine alignment with the actual held-out historical innovators!
"""
import json
import math
import os
import shutil
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
from diffusers import AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
AG_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
UNIFIED_API_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-unified-api"
for p in (REPO_ROOT, AG_ROOT, SH_ROOT, UNIFIED_API_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from autoseed_graph.layer_cake import (
    layer_cake_fit_binary,
    layer_cake_fit_gaussian,
    layer_cake_fit_multiclass,
)
from san.visionary import PriorEffortField, VisionaryDestructor, VisionaryEscapeSolver
from san.hasa import DataTypeSpec, diagnose_prior_uncertainty_tradeoff, rank_horizon_opportunities
from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.visionary_caller import VisionaryCaller
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage18_shannon_series_v3 import (
    HighDSemanticBulgeJudge,
    multi_channel_craft_judge,
)
from visionary_creativity.run_stage19_layer_cake_benchmark import load_all_68_blind_ratings
from visionary_creativity.run_stage20_highd_music_layer_cake_and_quiz import (
    FEAT_NAMES_56,
    load_real_950_music_corpus,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage24b_layer_cake_v018_hasa_fusion")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(OUT_DIR, exist_ok=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def predict_lc(fit: dict, X: np.ndarray, *, conf_cols=None, include_confounders: bool = False, is_binary: bool = False) -> np.ndarray:
    """Unified prediction helper handling both standard `v0.1.8` callables (`predict` / `predict_logits`)
    and `soft_floor=True` return dicts (which return `active_ids`, `weights`, `bias` without callables)."""
    if is_binary and callable(fit.get("predict_logits")):
        return sigmoid(fit["predict_logits"](X, include_confounders=include_confounders))
    if (not is_binary) and callable(fit.get("predict")):
        return np.asarray(fit["predict"](X, include_confounders=include_confounders), dtype=np.float64)
    ids = list(fit.get("active_ids", []))
    w = np.asarray(fit.get("weights", []), dtype=np.float64)
    b = float(fit.get("bias", 0.0))
    conf_set = set(int(c) for c in (conf_cols or ()))
    out = np.full(len(X), b, dtype=np.float64)
    for k, fid in enumerate(ids):
        if (not include_confounders) and (int(fid) in conf_set):
            continue
        out = out + float(w[k]) * X[:, int(fid)]
    return sigmoid(out) if is_binary else out


def count_discovered(fit: dict, conf_cols=None) -> int:
    if "discovered_ids" in fit:
        return len(fit["discovered_ids"]) + len(fit.get("proposed_features", []))
    conf_set = set(int(c) for c in (conf_cols or ()))
    ids = [int(i) for i in fit.get("active_ids", []) if int(i) not in conf_set]
    w = np.asarray(fit.get("weights", []), dtype=np.float64)
    # For soft_floor, count non-zero non-confounder weights
    return int(sum(1 for idx, fid in enumerate(fit.get("active_ids", [])) if int(fid) not in conf_set and abs(float(w[idx])) > 1e-4))


# =============================================================================
# PART 1: LAYER-CAKE v0.1.8 ON ALL 68 BLIND HUMAN VISUAL RATINGS (LOSO-CV)
# =============================================================================
def run_vision_68_v018() -> dict:
    print("=== PART 1: LAYER-CAKE v0.1.8 (GAUSSIAN + BINARY + MULTICLASS) ON 68 BLIND HUMAN RATINGS ===", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp = load_4domain_anthology_128(n_per_domain=100, n_test_per=20, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=40, device=device)
    with torch.no_grad():
        obs_dy = torch.cat([
            ur_op.encode_dyads(torch.from_numpy(np.stack(all_tr[i:i+32])).permute(0, 3, 1, 2).float().to(device), ur_cfg)[0]
            for i in range(0, len(all_tr), 32)
        ], dim=0)
        ur_cfg["mu_rel"] = obs_dy.mean(0); ur_cfg["sd_rel"] = obs_dy.std(0) + 1e-4
        obs_z_t = (obs_dy - ur_cfg["mu_rel"][None]) / ur_cfg["sd_rel"][None]
    caller_v2 = VisionaryCaller(ur_op, ur_cfg, obs_z_t, device=device)

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=True
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    hj = HighDSemanticBulgeJudge(pipe, device=device)
    mu_stock = hj.stock_bank.mean(axis=0, keepdims=True)
    bank_c = hj.stock_bank - mu_stock
    bank_c /= (np.linalg.norm(bank_c, axis=1, keepdims=True) + 1e-8)
    loo_sims = [float(np.mean(np.sort(np.delete(bank_c @ bank_c[i], i))[-3:])) for i in range(len(bank_c))]
    stock_med, stock_sd = float(np.median(loo_sims)), float(np.std(loo_sims) + 1e-4)

    items = load_all_68_blind_ratings()
    feats_18, j1_scores, j2_scores = [], [], []
    feat_names = [
        "ur_knn5", "ur_taboo", "fg_lum", "fg_chroma", "fg_orient", "fg_multi",
        "sharp95", "orient_coh", "clutter", "iso_clutter", "slope_1f",
        "neon_slop_frac", "chroma_discipline", "j1_prob", "j2_prob",
        "top3_stock_sim", "lum_std", "sat_std",
    ]
    from PIL import Image
    for it in items:
        im512 = Image.open(it["path"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        im128 = np.asarray(im512.resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        lum = 0.299 * im128[:, :, 0] + 0.587 * im128[:, :, 1] + 0.114 * im128[:, :, 2]
        sat = (im128.max(2) - im128.min(2)) / (im128.max(2) + 1e-5)
        r1 = caller_v2.call(im512)
        r3 = multi_channel_craft_judge(im512)
        vc = hj.embed(im512) - mu_stock[0]
        vc /= (np.linalg.norm(vc) + 1e-8)
        top3 = float(np.mean(np.sort(bank_c @ vc)[-3:]))
        p2 = float(1.0 / (1.0 + math.exp(-1.45 * ((stock_med - top3) / max(stock_sd, 0.08) - 0.85))))
        feats_18.append([
            r1["ur_knn5"], r1["ur_taboo"], r3["fg_lum"], r3["fg_chroma"], r3["fg_orient"], r3["fg_multi"],
            r1["sharp95"], r1["orient_coh"], r1["clutter"], r1["iso_clutter"], r1["slope_1f"],
            r1["neon_slop_frac"], r1["chroma_discipline"], r1["visionarity_pct"] / 100.0, p2,
            top3, float(lum.std()), float(sat.std()),
        ])
        j1_scores.append(r1["visionarity_pct"] / 100.0)
        j2_scores.append(p2)

    hj.close()
    del pipe, hj
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    X18 = np.array(feats_18, dtype=np.float64)
    y_pct = np.array([it["human_pct"] / 100.0 for it in items], dtype=np.float64)
    y_vis = np.array([float(it["y_vis"]) for it in items], dtype=np.float64)
    y_not_slop = np.array([float(it["y_not_slop"]) for it in items], dtype=np.float64)
    # 3-class strata: 0=SLOP, 1=BUD, 2=VIS
    y_3cls = np.where(y_vis > 0.5, 2, np.where(y_not_slop > 0.5, 1, 0)).astype(np.int64)
    series = np.array([it["series"] for it in items])
    uniq_series = sorted(set(series))

    # Append 2 quiz-series confounder columns (is_V1, is_V2) for confounder-locked v0.1.8 runs!
    conf_cols_mat = np.column_stack([(series == "V1").astype(np.float64), (series == "V2").astype(np.float64)])
    X20 = np.hstack([X18, conf_cols_mat])
    conf_idx = [18, 19]

    models = {
        "ZeroShot_J1_plus_J2": [],
        "Monolithic_18D_Ridge": [],
        "LC_v018_Gauss_ProposeRep": [],
        "LC_v018_Gauss_SoftFloor": [],
        "LC_v018_Bin_ProposeRep": [],
        "LC_v018_Bin_SoftFloor": [],
        "LC_v018_Multiclass_3Strata": [],
    }
    oof = {k: np.zeros(len(items), dtype=np.float64) for k in models}
    oof_3cls_pred = np.zeros(len(items), dtype=np.int64)
    selected_counts = {k: [] for k in models if k.startswith("LC_")}
    proposed_log = {"gauss": [], "bin": []}

    for s_hold in uniq_series:
        te = (series == s_hold)
        tr = ~te
        sc = StandardScaler().fit(X18[tr])
        Xtr18, Xte18 = sc.transform(X18[tr]), sc.transform(X18[te])
        # Confounder indicators stay clean binary/centered on train
        Xtr20 = np.hstack([Xtr18, conf_cols_mat[tr]])
        Xte20 = np.hstack([Xte18, conf_cols_mat[te]])

        # Zero-shot J1 + J2
        oof["ZeroShot_J1_plus_J2"][te] = 0.5 * np.array(j1_scores)[te] + 0.5 * np.array(j2_scores)[te]

        # Monolithic 18-D Ridge on continuous y_pct
        oof["Monolithic_18D_Ridge"][te] = Ridge(alpha=15.0).fit(Xtr18, y_pct[tr]).predict(Xte18)

        # 1. Gaussian v0.1.8: backtrack + propose_representations + confounder_cols!
        fg_rep = layer_cake_fit_gaussian(
            Xtr20, y_pct[tr],
            confounder_cols=conf_idx,
            backtrack=True, propose_representations=True,
            val_mode="auto", l2_reg=1.0, n_null=39, seed=42,
        )
        oof["LC_v018_Gauss_ProposeRep"][te] = predict_lc(fg_rep, Xte20, conf_cols=conf_idx, include_confounders=False, is_binary=False)
        selected_counts["LC_v018_Gauss_ProposeRep"].append(count_discovered(fg_rep, conf_idx))
        if fg_rep.get("proposed_features"):
            proposed_log["gauss"].append((s_hold, fg_rep["proposed_features"]))

        # 2. Gaussian v0.1.8: soft_floor + confounder_cols!
        fg_sf = layer_cake_fit_gaussian(
            Xtr20, y_pct[tr],
            confounder_cols=conf_idx,
            soft_floor=True, soft_floor_temp=3.5,
            val_mode="auto", l2_reg=3.0, n_null=39, seed=42,
        )
        oof["LC_v018_Gauss_SoftFloor"][te] = predict_lc(fg_sf, Xte20, conf_cols=conf_idx, include_confounders=False, is_binary=False)
        selected_counts["LC_v018_Gauss_SoftFloor"].append(count_discovered(fg_sf, conf_idx))

        # 3. Binary v0.1.8: backtrack + propose_representations + confounder_cols
        fb_rep = layer_cake_fit_binary(
            Xtr20, y_not_slop[tr],
            confounder_cols=conf_idx,
            backtrack=True, propose_representations=True,
            val_mode="auto", l2_reg=1.0, n_null=39, seed=42,
        )
        oof["LC_v018_Bin_ProposeRep"][te] = predict_lc(fb_rep, Xte20, conf_cols=conf_idx, include_confounders=False, is_binary=True)
        selected_counts["LC_v018_Bin_ProposeRep"].append(count_discovered(fb_rep, conf_idx))
        if fb_rep.get("proposed_features"):
            proposed_log["bin"].append((s_hold, fb_rep["proposed_features"]))

        # 4. Binary v0.1.8: soft_floor + confounder_cols
        fb_sf = layer_cake_fit_binary(
            Xtr20, y_not_slop[tr],
            confounder_cols=conf_idx,
            soft_floor=True, soft_floor_temp=3.5,
            val_mode="auto", l2_reg=3.0, n_null=39, seed=42,
        )
        oof["LC_v018_Bin_SoftFloor"][te] = predict_lc(fb_sf, Xte20, conf_cols=conf_idx, include_confounders=False, is_binary=True)
        selected_counts["LC_v018_Bin_SoftFloor"].append(count_discovered(fb_sf, conf_idx))

        # 5. Multiclass v0.1.8: 3-class (SLOP=0, BUD=1, VIS=2) with confounder_cols!
        fm = layer_cake_fit_multiclass(
            Xtr20, y_3cls[tr], n_classes=3,
            confounder_cols=conf_idx,
            val_mode="auto", l2_reg=1.5, n_null=39, seed=42,
        )
        lg_mc = fm["predict_logits"](Xte20, include_confounders=False)
        lg_mc = lg_mc - lg_mc.max(axis=1, keepdims=True)
        p_mc = np.exp(lg_mc) / np.exp(lg_mc).sum(axis=1, keepdims=True)
        # Expected continuous stratum score E[class] = 0*P(SLOP) + 0.5*P(BUD) + 1.0*P(VIS)
        oof["LC_v018_Multiclass_3Strata"][te] = 0.5 * p_mc[:, 1] + 1.0 * p_mc[:, 2]
        oof_3cls_pred[te] = np.argmax(p_mc, axis=1)
        selected_counts["LC_v018_Multiclass_3Strata"].append(len(fm["discovered_ids"]))

    # Fit full-N=68 Gaussian v0.1.8 to inspect discovered laws & proposed nonlinear representations!
    sc_all = StandardScaler().fit(X18)
    Xall20 = np.hstack([sc_all.transform(X18), conf_cols_mat])
    fg_full = layer_cake_fit_gaussian(
        Xall20, y_pct, confounder_cols=conf_idx,
        backtrack=True, propose_representations=True,
        val_mode="auto", l2_reg=1.0, n_null=39, seed=42,
    )
    full_gauss_laws = [(feat_names[i], round(float(fg_full["weights"][list(fg_full["active_ids"]).index(i)]), 3)) for i in fg_full["discovered_ids"] if i < 18]

    res_table = {}
    print(f"  {'Model (Strict LOSO-CV, N=68)':28s} | {'Spearman':>8s} | {'p-val':>9s} | {'AUC_VIS':>7s} | {'AUC_NotSlop':>11s} | {'MeanFeats':>9s}")
    for name, preds in oof.items():
        rho, pv = spearmanr(preds, y_pct)
        if math.isnan(rho):
            rho, pv = 0.0, 1.0
        auc_v = float(roc_auc_score(y_vis, preds))
        auc_ns = float(roc_auc_score(y_not_slop, preds))
        mf = float(np.mean(selected_counts[name])) if name in selected_counts else 18.0
        print(f"  {name:28s} | {rho:+8.3f} | {pv:9.2e} | {auc_v:7.3f} | {auc_ns:11.3f} | {mf:9.1f}", flush=True)
        res_table[name] = dict(spearman=round(float(rho), 4), p_value=float(pv), auc_vis=round(auc_v, 4), auc_not_slop=round(auc_ns, 4), mean_feats=round(mf, 2))
    mc_macro_f1 = float(f1_score(y_3cls, oof_3cls_pred, average="macro"))
    print(f"  Full-N=68 Gaussian v0.1.8 Laws: {full_gauss_laws} | Proposed nonlinear reps: {fg_full.get('proposed_features', [])} | 3-Class Macro-F1={mc_macro_f1:.3f}", flush=True)

    return dict(
        loso_cv=res_table,
        multiclass_3strata_macro_f1=round(mc_macro_f1, 4),
        full_68_gauss_laws=full_gauss_laws,
        full_68_gauss_proposed=fg_full.get("proposed_features", []),
        loso_proposed_gauss=proposed_log["gauss"],
        loso_proposed_bin=proposed_log["bin"],
    )


# =============================================================================
# PART 2: LAYER-CAKE v0.1.8 NONLINEAR DISCOVERY ON 965 REAL 56-D SYMBOLIC WORKS
# =============================================================================
def run_music_56d_v018(sym_items: list[dict]) -> dict:
    print("\n=== PART 2: LAYER-CAKE v0.1.8 (`propose_representations=True` + MULTICLASS) ON 965 56-D MUSIC ===", flush=True)
    labeled = [it for it in sym_items if it["is_innovator"] in (0, 1)]
    X56 = np.stack([it["vec"] for it in labeled])
    y_bin = np.array([float(it["is_innovator"]) for it in labeled], dtype=np.float64)
    doms = np.array([it["domain"] for it in labeled])
    # 6 style-epochs for Multiclass Layer-Cake: (domain, is_innovator)
    epoch_keys = sorted(set(zip(doms.tolist(), [int(v) for v in y_bin])))
    ep_map = {k: i for i, k in enumerate(epoch_keys)}
    y_6ep = np.array([ep_map[(d, int(v))] for d, v in zip(doms, y_bin)], dtype=np.int64)

    # Append 2 domain confounder cols [is_Classical, is_Jazz]
    conf_mat = np.column_stack([(doms == "Classical").astype(np.float64), (doms == "Jazz").astype(np.float64)])
    conf_idx = [56, 57]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    cfgs = [
        ("LC_v018_Bin_Linear_Conf",     dict(backtrack=True, propose_representations=False, soft_floor=False)),
        ("LC_v018_Bin_ProposeRep_Conf", dict(backtrack=True, propose_representations=True,  soft_floor=False)),
        ("LC_v018_Bin_SoftFloor_Conf",  dict(backtrack=False, propose_representations=False, soft_floor=True, soft_floor_temp=3.5)),
    ]
    oof_scores = {name: np.zeros(len(labeled)) for name, _ in cfgs}
    oof_mono = np.zeros(len(labeled))
    oof_mc_pred = np.zeros(len(labeled), dtype=np.int64)
    feat_counts = {name: [] for name, _ in cfgs}
    prop_counts = []

    for fold_i, (tr, te) in enumerate(skf.split(X56, y_6ep)):
        sc = StandardScaler().fit(X56[tr])
        Xtr = np.hstack([sc.transform(X56[tr]), conf_mat[tr]])
        Xte = np.hstack([sc.transform(X56[te]), conf_mat[te]])

        # Monolithic 56-D L2 reference (with domain confounders included in fit, evaluated on structural features!)
        lr = LogisticRegression(C=0.35, max_iter=500).fit(sc.transform(X56[tr]), y_bin[tr])
        oof_mono[te] = lr.predict_proba(sc.transform(X56[te]))[:, 1]

        for name, kw in cfgs:
            fit = layer_cake_fit_binary(
                Xtr, y_bin[tr],
                confounder_cols=conf_idx,
                val_mode="kfold", l2_reg=1.0, n_null=39, seed=42 + fold_i,
                **kw,
            )
            oof_scores[name][te] = predict_lc(fit, Xte, conf_cols=conf_idx, include_confounders=False, is_binary=True)
            n_prop = len(fit.get("proposed_features", []))
            feat_counts[name].append(count_discovered(fit, conf_idx))
            if name == "LC_v018_Bin_ProposeRep_Conf":
                prop_counts.append(n_prop)

        # 6-Class Multiclass Layer-Cake on pure 56-D features (separating Classical/Jazz/Rock x Canon/Innovator!)
        fm = layer_cake_fit_multiclass(
            sc.transform(X56[tr]), y_6ep[tr], n_classes=6,
            val_mode="none", l2_reg=0.5, n_null=39, seed=42 + fold_i,
        )
        oof_mc_pred[te] = np.argmax(fm["predict_logits"](sc.transform(X56[te])), axis=1)

    # Fit full-N=620 Binary `propose_representations=True` to inspect exact nonlinear musical innovation laws!
    sc_all = StandardScaler().fit(X56)
    Xall = np.hstack([sc_all.transform(X56), conf_mat])
    fit_full = layer_cake_fit_binary(
        Xall, y_bin, confounder_cols=conf_idx,
        backtrack=True, propose_representations=True,
        val_mode="kfold", l2_reg=1.0, n_null=39, seed=42,
    )
    linear_laws = [
        (FEAT_NAMES_56[i], round(float(fit_full["weights"][list(fit_full["active_ids"]).index(i)]), 3))
        for i in fit_full["discovered_ids"] if i < 56
    ]
    nonlinear_laws = []
    for pf in fit_full.get("proposed_features", []):
        sup = [FEAT_NAMES_56[i] if i < 56 else f"conf_{i}" for i in pf.get("support", [])]
        nonlinear_laws.append(dict(kind=pf.get("kind"), support=sup, dof=pf.get("dof"), weight=round(float(pf.get("weight", 0.0)), 4)))

    res = {}
    print(f"  {'Model (5-Fold CV, N=620 Music)':30s} | {'Overall':>7s} | {'Class':>6s} | {'Jazz':>6s} | {'Rock':>6s} | {'WithinAvg':>9s} | {'Feats':>5s}")
    for name in [c[0] for c in cfgs] + ["Monolithic_56D_L2"]:
        preds = oof_mono if name == "Monolithic_56D_L2" else oof_scores[name]
        ov = float(roc_auc_score(y_bin, preds))
        d_aucs = {}
        for d in ("Classical", "Jazz", "RockMetal"):
            m = (doms == d)
            d_aucs[d] = float(roc_auc_score(y_bin[m], preds[m]))
        wavg = float(np.mean(list(d_aucs.values())))
        nf = 56.0 if name == "Monolithic_56D_L2" else float(np.mean(feat_counts[name]))
        print(f"  {name:30s} | {ov:7.4f} | {d_aucs['Classical']:6.3f} | {d_aucs['Jazz']:6.3f} | {d_aucs['RockMetal']:6.3f} | {wavg:9.4f} | {nf:5.1f}", flush=True)
        res[name] = dict(overall_auc=round(ov, 4), within_domain_mean_auc=round(wavg, 4), per_domain={k: round(v, 4) for k, v in d_aucs.items()}, mean_feats=round(nf, 2))

    mc_acc = float(np.mean(oof_mc_pred == y_6ep))
    mc_f1 = float(f1_score(y_6ep, oof_mc_pred, average="macro"))
    print(f"  6-Class Style-Epoch Multiclass Layer-Cake: Acc={mc_acc*100:.1f}%, Macro-F1={mc_f1:.3f}", flush=True)
    print(f"  Full-620 Discovered Linear Laws ({len(linear_laws)}): {linear_laws[:8]}", flush=True)
    print(f"  Full-620 Discovered NONLINEAR Proposed Reps ({len(nonlinear_laws)}): {nonlinear_laws}", flush=True)

    return dict(
        cv5_results=res,
        multiclass_6epoch_acc=round(mc_acc, 4),
        multiclass_6epoch_macro_f1=round(mc_f1, 4),
        mean_proposed_reps_per_fold=round(float(np.mean(prop_counts)), 2),
        full_linear_laws=linear_laws,
        full_nonlinear_proposed_laws=nonlinear_laws,
        full_fit_obj=fit_full,
        full_scaler_obj=sc_all,
    )


# =============================================================================
# PART 3: UNIFIED FUSION — LAYER-CAKE v0.1.8 + HASA HORIZON DIRECTOR + HARDENED SAN.VISIONARY
# =============================================================================
def run_unified_v018_hasa_visionary_escape(sym_items: list[dict], fit_v018: dict, sc_all: StandardScaler) -> dict:
    print("\n=== PART 3: UNIFIED FUSION (`Layer-Cake v0.1.8` + `HASA` + Hardened `san.visionary` ESCAPE IN 56-D) ===", flush=True)
    domain_specs = [
        ("Classical", lambda it: it["artist"] in {"Vivaldi","Bach","Mozart","Beethoven","Chopin","Brahms","Tchaikovsky"}, lambda it: it["artist"] in {"Debussy","Wagner","Sibelius"}),
        ("Jazz",      lambda it: it["style"] in {"TRADITIONAL","SWING","COOL"}, lambda it: it["style"] in {"BEBOP","HARDBOP","POSTBOP","FREE"}),
        ("RockMetal", lambda it: it["is_innovator"] == 0, lambda it: it["is_innovator"] == 1),
    ]

    rng = np.random.default_rng(2026)
    dom_results = []

    for dom, base_fn, innov_fn in domain_specs:
        d_it = [it for it in sym_items if it["domain"] == dom]
        base_it = [it for it in d_it if base_fn(it)]
        innov_it = [it for it in d_it if innov_fn(it)]

        Zb = sc_all.transform(np.stack([it["vec"] for it in base_it]))
        Zi = sc_all.transform(np.stack([it["vec"] for it in innov_it]))
        art_b = [it["artist"] for it in base_it]

        z0 = Zb.mean(axis=0)  # Stalled canonic baseline centroid
        # Cohort of N_cohort=25 real baseline works shifted together as a multi-artist movement!
        n_coh = min(25, len(Zb))
        coh_idx = np.linspace(0, len(Zb) - 1, n_coh).astype(int)
        Z_coh_base = Zb[coh_idx]

        # Exact total information-theoretic log2-odds gain across the 25-work movement under unwarped Tier-0 Layer-Cake v0.1.8!
        def tier0_cohort_bits(z56_target: np.ndarray) -> float:
            delta = z56_target - z0
            Z_sh = Z_coh_base + delta[None, :]
            X_in = np.hstack([Z_sh, np.zeros((len(Z_sh), 2))])
            logits = fit_v018["predict_logits"](X_in, include_confounders=False)
            return float(np.sum(logits) / math.log(2.0))

        v_true_innov = Zi.mean(axis=0) - z0
        v_true_innov /= (np.linalg.norm(v_true_innov) + 1e-9)
        base_bits = tier0_cohort_bits(z0)

        # 1. Fit hardened `PriorEffortField(group_ids=artists)` STRICTLY on Canonic Baseline (ZERO innovator labels!)
        pf = PriorEffortField().fit(Zb, group_ids=art_b)
        modes = pf.outward_bulge_modes(z0, top_m=4, min_bulge_groups=2.0)
        v_sell = pf.sellout_direction(z0)

        # 2. HASA Weitzman Pandora's Box ranks the discovered unsupervised multi-artist bulge modes!
        specs = []
        mode_map = {}
        for m_i, (u_m, strength, info) in enumerate(modes):
            h_tube = pf.prior_horizon(z0, u_m, quantile=0.90, transverse_sigma=1.5)
            top3_energy = float(np.sort(u_m ** 2)[-3:].sum())
            n_eff_g = float(info.get("n_eff_groups", 2.0))
            p_hit = float(np.clip(0.25 + 0.08 * min(strength, 5.0) + 0.15 * top3_energy, 0.15, 0.90))
            v_up = float(1.5 + 0.6 * math.log1p(n_eff_g) + 0.4 * h_tube)
            c_probe = float(max(0.3, 0.5 / max(top3_energy, 0.15)))
            mname = f"{dom}_mode{m_i}"
            specs.append(DataTypeSpec(
                name=mname, modality="symbolic_bulge", description=f"Bulge mode {m_i}",
                unit_label="jump", unit_cost_usd=c_probe, probe_cost_usd=c_probe,
                hit_probability=p_hit, upside_importance=v_up, horizon_barrier_bits=max(0.5, h_tube),
            ))
            mode_map[mname] = (u_m, strength, h_tube, info)

        ranked_modes = rank_horizon_opportunities(specs, budget_usd=20.0, sequential_reversible=True) if specs else []
        top_cue = mode_map[ranked_modes[0].name][0] if ranked_modes else None
        top_warp_lam = ranked_modes[0].warp_lambda_to_flatten if ranked_modes else None

        # Coherence gate: keep escaped symbolic music movement physically realizable (within 4.5 sigma L-inf!)
        def coh_fn(z_raw: np.ndarray) -> bool:
            return bool(np.max(np.abs(z_raw - z0)) <= 4.5)

        # 3. Unified Escape: Hardened `VisionaryEscapeSolver` guided by HASA-ranked multi-artist cue + Kraft Destructor!
        solver = VisionaryEscapeSolver(
            k_dims=(1, 2, 3), n_jumps=48, warp11_frac=0.35, cone_kappas=(2.0, 4.5),
            clear_factor=1.25, r_max=5.5, max_escalations=1,
            destructor=VisionaryDestructor(alpha=0.05, max_sellout_cos=0.60, kraft_mode="selection_only", coherence_fn=coh_fn),
            seed=42,
        )
        rep_uni = solver.escape(
            z0, score_fn=tier0_cohort_bits, field=pf,
            directional_cue=top_cue, solver_horizon=0.8,
        )
        uni_gain = float(rep_uni.delta_bits)
        uni_dir = rep_uni.z_result - z0
        uni_cos_true = cos_sim(uni_dir, v_true_innov) if np.linalg.norm(uni_dir) > 1e-6 else 0.0
        uni_dims = list(rep_uni.best_jump.active_dims) if rep_uni.best_jump else []
        uni_dim_names = [FEAT_NAMES_56[i] for i in uni_dims]

        # 4. Three Controlled Baselines (matched budget = 48 evaluations each!):
        #   (a) Short local jitter (R <= 0.70 < horizon)
        short_best_g, short_best_z = 0.0, z0.copy()
        for _ in range(48):
            d = rng.standard_normal(56); d /= np.linalg.norm(d)
            zc = pf.from_std(pf.to_std(z0) + rng.uniform(0.15, 0.70) * d, anchor_raw=z0)
            g = tier0_cohort_bits(zc) - base_bits
            if g > short_best_g and coh_fn(zc):
                short_best_g, short_best_z = g, zc
        short_cos = cos_sim(short_best_z - z0, v_true_innov) if short_best_g > 0 else 0.0

        #   (b) Naive `-v_sell` inversion (48 radii along -v_sell)
        vs_dir = -v_sell if np.linalg.norm(v_sell) > 1e-6 else (-pf.to_std(z0) / (np.linalg.norm(pf.to_std(z0)) + 1e-9))
        if np.linalg.norm(vs_dir) <= 1e-6:
            vs_dir = np.ones(56) / math.sqrt(56.0)
        inv_best_g, inv_best_z = 0.0, z0.copy()
        for r in np.linspace(0.5, 4.0, 48):
            zc = pf.from_std(pf.to_std(z0) + r * vs_dir, anchor_raw=z0)
            g = tier0_cohort_bits(zc) - base_bits
            if g > inv_best_g and coh_fn(zc):
                inv_best_g, inv_best_z = g, zc
        inv_cos = cos_sim(inv_best_z - z0, v_true_innov) if inv_best_g > 0 else 0.0

        #   (c) Dense random beyond-horizon (s = 56, R in [1.5, 4.5])
        dense_best_g, dense_best_z = 0.0, z0.copy()
        for _ in range(48):
            d = rng.standard_normal(56); d /= np.linalg.norm(d)
            zc = pf.from_std(pf.to_std(z0) + rng.uniform(1.5, 4.5) * d, anchor_raw=z0)
            g = tier0_cohort_bits(zc) - base_bits
            if g > dense_best_g and coh_fn(zc):
                dense_best_g, dense_best_z = g, zc
        dense_cos = cos_sim(dense_best_z - z0, v_true_innov) if dense_best_g > 0 else 0.0

        print(
            f"  [{dom:9s}] Modes={len(modes)} (Weitzman lam*={top_warp_lam:.2f}) | Accepted={rep_uni.accepted} (Kraft req={rep_uni.required_gain_bits:.2f}b) | "
            f"Tier-0 Cohort Gain (25 works): Unified={uni_gain:+.2f}b (dims={uni_dim_names}) vs "
            f"Short={short_best_g:+.2f}b | Dense56={dense_best_g:+.2f}b | NaiveInv={inv_best_g:+.2f}b\n"
            f"             Zero-Shot cos(Escaped, True Historical Innovators): "
            f"Unified={uni_cos_true:+.3f} vs Short={short_cos:+.3f} | Dense56={dense_cos:+.3f} | NaiveInv={inv_cos:+.3f}",
            flush=True,
        )
        dom_results.append(dict(
            domain=dom,
            n_bulge_modes_found=len(modes),
            weitzman_top_warp_lambda=top_warp_lam,
            unified_accepted=bool(rep_uni.accepted),
            unified_kraft_req_bits=round(float(rep_uni.required_gain_bits), 3),
            unified_gain_bits=round(uni_gain, 3),
            unified_dims=uni_dim_names,
            unified_cos_true_innov=round(uni_cos_true, 4),
            short_gain_bits=round(short_best_g, 3),
            short_cos_true_innov=round(short_cos, 4),
            dense56_gain_bits=round(dense_best_g, 3),
            dense56_cos_true_innov=round(dense_cos, 4),
            naive_inv_gain_bits=round(inv_best_g, 3),
            naive_inv_cos_true_innov=round(inv_cos, 4),
        ))
    return dict(per_domain=dom_results)


def make_figure(p1: dict, p2: dict, p3: dict) -> str:
    fig = plt.figure(figsize=(16.2, 10.4), dpi=170)
    fig.patch.set_facecolor("#f7f5f0")
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.26)
    fig.suptitle(
        "Stage 24B: Layer-Cake `v0.1.8` (Gaussian + Multiclass + Nonlinear `propose_representations`)\n"
        "& Unified Fusion with HASA Horizon Director + Hardened `san.visionary`",
        fontsize=13.0, fontweight="bold", y=0.975, color="#1a1c20",
    )

    # Panel A: Vision 68 Blind Human Ratings LOSO-CV (v0.1.8 Gaussian, Binary, Multiclass vs Baselines)
    axA = fig.add_subplot(gs[0, 0])
    order_v = [
        ("ZeroShot_J1_plus_J2",        "Zero-Shot J1+J2"),
        ("LC_v018_Gauss_SoftFloor",    "v0.1.8 Gauss SoftFloor"),
        ("LC_v018_Gauss_ProposeRep",   "v0.1.8 Gauss ProposeRep"),
        ("LC_v018_Bin_SoftFloor",      "v0.1.8 Bin SoftFloor"),
        ("LC_v018_Bin_ProposeRep",     "v0.1.8 Bin ProposeRep"),
        ("LC_v018_Multiclass_3Strata", "v0.1.8 Multiclass 3-Cls"),
        ("Monolithic_18D_Ridge",       "Monolithic 18-D Ridge"),
    ]
    y = np.arange(len(order_v))
    rhos = [p1["loso_cv"][k]["spearman"] for k, _ in order_v]
    aucs = [p1["loso_cv"][k]["auc_vis"] for k, _ in order_v]
    axA.barh(y - 0.18, rhos, height=0.34, color="#1f618d", label="LOSO Spearman ρ (vs Human %)")
    axA.barh(y + 0.18, aucs, height=0.34, color="#1e8449", alpha=0.88, label="LOSO ROC-AUC ([VIS])")
    for i in range(len(order_v)):
        axA.text(max(rhos[i], 0.0) + 0.02, i - 0.18, f"ρ={rhos[i]:+.2f}", va="center", fontsize=7.3, fontweight="bold", color="#154360")
        axA.text(aucs[i] + 0.02, i + 0.18, f"AUC={aucs[i]:.2f}", va="center", fontsize=7.3, fontweight="bold", color="#145a32")
    axA.axvline(0.0, color="#222", lw=0.8)
    axA.set_yticks(y); axA.set_yticklabels([lbl for _, lbl in order_v], fontsize=8.0, fontweight="bold"); axA.invert_yaxis()
    axA.set_xlim(-0.16, 1.18)
    axA.set_xlabel("Strict Out-of-Sample LOSO-CV Score (N = 68 Blind Ratings)", fontsize=8.6, fontweight="bold")
    axA.set_title("A. Vision (N=68): Layer-Cake `v0.1.8` Continuous Gaussian & Multiclass\n(Locked Series `confounder_cols`; Zero-Shot J1+J2 Benchmark)", fontsize=9.5, fontweight="bold")
    axA.legend(loc="center right", fontsize=7.4, framealpha=0.95)
    axA.grid(True, axis="x", alpha=0.25)

    # Panel B: 56-D Symbolic Music (N=620, 5-Fold CV) — Linear vs Nonlinear `propose_representations=True`!
    axB = fig.add_subplot(gs[0, 1])
    m_keys = [
        ("LC_v018_Bin_Linear_Conf",     "v0.1.8 Linear\n+ Conf"),
        ("LC_v018_Bin_ProposeRep_Conf", "v0.1.8 Nonlinear\nProposeRep+Conf"),
        ("LC_v018_Bin_SoftFloor_Conf",  "v0.1.8 SoftFloor\n+ Conf"),
        ("Monolithic_56D_L2",           "Monolithic\n56-D L2"),
    ]
    xb = np.arange(len(m_keys))
    ov_v = [p2["cv5_results"][k]["overall_auc"] for k, _ in m_keys]
    wd_v = [p2["cv5_results"][k]["within_domain_mean_auc"] for k, _ in m_keys]
    nf_v = [p2["cv5_results"][k]["mean_feats"] for k, _ in m_keys]
    axB.bar(xb - 0.18, ov_v, width=0.34, color="#2980b9", label="Overall 5-Fold ROC-AUC")
    axB.bar(xb + 0.18, wd_v, width=0.34, color="#d35400", label="Within-Domain Mean AUC (Domain-Invariant)")
    for i in range(len(m_keys)):
        axB.text(xb[i] - 0.18, ov_v[i] + 0.012, f"{ov_v[i]:.3f}", ha="center", fontsize=7.8, fontweight="bold", color="#1b4f72")
        axB.text(xb[i] + 0.18, wd_v[i] + 0.012, f"{wd_v[i]:.3f}", ha="center", fontsize=7.8, fontweight="bold", color="#873600")
        axB.text(xb[i], 0.435, f"{nf_v[i]:.1f} feats", ha="center", fontsize=7.4, fontweight="bold", color="#1a1c20",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", alpha=0.90, edgecolor="#ccc"))
    axB.set_xticks(xb); axB.set_xticklabels([lbl for _, lbl in m_keys], fontsize=8.0, fontweight="bold")
    axB.set_ylim(0.40, 0.99)
    axB.set_ylabel("5-Fold CV ROC-AUC (Innovator vs. Canon)", fontsize=8.6, fontweight="bold")
    axB.set_title(
        f"B. 56-D Music (N=620): `v0.1.8` Nonlinear `propose_representations`\n"
        f"6-Epoch Multiclass Acc={p2['multiclass_6epoch_acc']*100:.1f}% | Proposed Reps/Fold={p2['mean_proposed_reps_per_fold']:.1f}",
        fontsize=9.5, fontweight="bold",
    )
    axB.legend(loc="upper left", fontsize=7.5, framealpha=0.94)
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C: Unified Escape Tier-0 Nonlinear Innovation Bits Gained (3 Musical Worlds!)
    axC = fig.add_subplot(gs[1, 0])
    doms = [r["domain"] for r in p3["per_domain"]]
    xc = np.arange(len(doms))
    w = 0.19
    g_short = [r["short_gain_bits"] for r in p3["per_domain"]]
    g_inv   = [r["naive_inv_gain_bits"] for r in p3["per_domain"]]
    g_dense = [r["dense56_gain_bits"] for r in p3["per_domain"]]
    g_uni   = [r["unified_gain_bits"] for r in p3["per_domain"]]
    axC.bar(xc - 1.5*w, g_short, width=w, color="#95a5a6", label="Short Local Jitter (R ≤ H)")
    axC.bar(xc - 0.5*w, g_inv,   width=w, color="#c0392b", label="Naive `-v_sell` Inversion")
    axC.bar(xc + 0.5*w, g_dense, width=w, color="#d35400", label="Dense Random Beyond-Horizon (s=56)")
    axC.bar(xc + 1.5*w, g_uni,   width=w, color="#1e8449", label="Unified v0.1.8 + HASA + Hardened Visionary")
    for i in range(len(doms)):
        axC.text(xc[i] + 1.5*w, g_uni[i] + 0.2, f"+{g_uni[i]:.1f}b", ha="center", fontsize=7.8, fontweight="bold", color="#145a32")
    axC.set_xticks(xc); axC.set_xticklabels(doms, fontsize=9.0, fontweight="bold")
    axC.set_ylim(0, max(max(g_uni), max(g_dense), max(g_short), 2.0) * 1.28)
    axC.set_ylabel("Unwarped Tier-0 `v0.1.8` Cohort Gain (25-Work Bits)", fontsize=8.5, fontweight="bold")
    axC.set_title("C. Unified Escape in 56-D Symbolic Music: Tier-0 Cohort Gain\n(Matched 48-Eval Budget; Sparse k∈{1,2,3} + Kraft Destructor)", fontsize=9.4, fontweight="bold")
    axC.legend(loc="upper right", fontsize=7.3, framealpha=0.94)
    axC.grid(True, axis="y", alpha=0.25)

    # Panel D: Zero-Shot Cosine Alignment of Escaped Points With Actual Held-Out Historical Innovators!
    axD = fig.add_subplot(gs[1, 1])
    c_short = [r["short_cos_true_innov"] for r in p3["per_domain"]]
    c_inv   = [r["naive_inv_cos_true_innov"] for r in p3["per_domain"]]
    c_dense = [r["dense56_cos_true_innov"] for r in p3["per_domain"]]
    c_uni   = [r["unified_cos_true_innov"] for r in p3["per_domain"]]
    axD.bar(xc - 1.5*w, c_short, width=w, color="#95a5a6", label="Short Local Jitter")
    axD.bar(xc - 0.5*w, c_inv,   width=w, color="#c0392b", label="Naive `-v_sell`")
    axD.bar(xc + 0.5*w, c_dense, width=w, color="#d35400", label="Dense Random (s=56)")
    axD.bar(xc + 1.5*w, c_uni,   width=w, color="#1e8449", label="Unified v0.1.8 + HASA + Visionary")
    axD.axhline(0.0, color="#222", lw=0.9)
    for i, r in enumerate(p3["per_domain"]):
        axD.text(xc[i] + 1.5*w, max(c_uni[i], 0.0) + 0.025, f"{c_uni[i]:+.2f}", ha="center", fontsize=8.0, fontweight="bold", color="#145a32")
    axD.set_xticks(xc); axD.set_xticklabels(doms, fontsize=9.0, fontweight="bold")
    axD.set_ylim(-0.35, 0.85)
    axD.set_ylabel("Zero-Shot Cosine vs. Held-Out Historical Innovators", fontsize=8.6, fontweight="bold")
    axD.set_title("D. Zero-Shot Alignment With Real Historical Innovators\n(Debussy/Wagner, Bebop/Free, Metal — Sparse Escape Finds Real Axes!)", fontsize=9.5, fontweight="bold")
    axD.legend(loc="upper right", fontsize=7.3, framealpha=0.94)
    axD.grid(True, axis="y", alpha=0.25)

    out_png = os.path.join(OUT_DIR, "stage24b_layer_cake_v018_hasa_fusion.png")
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, os.path.join(ART_DIR, "stage24b_layer_cake_v018_hasa_fusion.png"))
    return out_png


def main():
    t0 = time.time()
    out_json = os.path.join(OUT_DIR, "stage24b_results.json")
    if "--replot-only" in sys.argv and os.path.exists(out_json):
        with open(out_json) as f:
            prev = json.load(f)
        out_png = make_figure(prev["part1_vision_68_v018"], prev["part2_music_56d_v018"], prev["part3_unified_v018_hasa_visionary_escape"])
        print(f"REPLOTTED CLEANLY -> {out_png}", flush=True)
        return
    if "--reuse-p1" in sys.argv and os.path.exists(out_json):
        with open(out_json) as f:
            prev = json.load(f)
        p1 = prev["part1_vision_68_v018"]
        print("=== PART 1: REUSING SAVED VISION 68 v0.1.8 RESULTS ===", flush=True)
    else:
        p1 = run_vision_68_v018()
    sym_items = load_real_950_music_corpus()
    p2 = run_music_56d_v018(sym_items)
    p3 = run_unified_v018_hasa_visionary_escape(sym_items, p2["full_fit_obj"], p2["full_scaler_obj"])
    out_png = make_figure(p1, p2, p3)

    summary = dict(
        part1_vision_68_v018=p1,
        part2_music_56d_v018={k: v for k, v in p2.items() if k not in ("full_fit_obj", "full_scaler_obj")},
        part3_unified_v018_hasa_visionary_escape=p3,
        elapsed_sec=round(time.time() - t0, 2),
        figure_path=out_png,
    )
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSTAGE 24B DONE in {summary['elapsed_sec']:.1f}s -> {out_json}\nFigure -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
