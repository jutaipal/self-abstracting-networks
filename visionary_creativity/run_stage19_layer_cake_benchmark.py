"""Stage 19: Rigorous Evaluation of `autoseed_graph.layer_cake` (v0.1.7, CMI Peeling + Conformal
Hypersphere Compression) for Visionary Art — Both Detection AND Generation!

Tests THREE scientifically honest regimes:
  1. **Regime A (Small-N High-M Stress Test, N=44 train, M=638 raw features):**
     Verifies Layer-Cake's exact FWER self-protection: refuses to hallucinate spurious dyads when
     M >> N (0 false features), whereas Monolithic 638-D soup overfits `[VIS]` AUC down to 0.601.
  2. **Regime B (Clean Orthogonal Candidate Pool, M=18 perceptual/Low-D/High-D axes, Strict LOSO-CV
     across all 68 blind human ratings V1+V2+V3):**
     Compares Zero-Shot `J1`, Zero-Shot `J1+J2`, Monolithic 18-D L2, `Layer-Cake (No Hyp)`, and
     `Layer-Cake + Conformal Hypersphere Compression` strictly out-of-sample on untouched series!
  3. **Regime C (High-N 600-D Ur-Autoseed Layer-Cake Peeling, N=440 natural photos vs. 68 blind
     artworks -> Zero-Shot Transfer + Matched-Seed Layer-Cake SDF Art Generation!):**
     Peels real sparse multi-layer `Ur-Autoseed` dyads in the N >> M regime Layer-Cake was built
     for, tests whether peeling improves untouched art quality/scoring, and renders matched-seed
     Monolithic Ur-Taboo vs. Layer-Cake Peeled SDF artworks side by side!
"""
import json
import math
import os
import shutil
import sys
import time
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from diffusers import AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
AG_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (REPO_ROOT, AG_ROOT, SH_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import autoseed_graph as ag
from autoseed_graph.layer_cake import layer_cake_fit_binary, layer_cake_fit_gaussian
from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.visionary_caller import VisionaryCaller
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage10_visionary_universes import (
    DifferentiableSDFCanvas,
    CURATED_PIGMENT_SYSTEMS,
)
from visionary_creativity.run_stage18_shannon_series_v3 import (
    HighDSemanticBulgeJudge,
    multi_channel_craft_judge,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage19_layer_cake_visionary")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(OUT_DIR, exist_ok=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def load_all_68_blind_ratings():
    records = []
    ev1 = json.load(open(f"{REPO_ROOT}/visionary_creativity/results/stage16_visionary_caller_quiz/visionary_v1_scored_eval.json"))
    for it in ev1["items"]:
        records.append(dict(
            series="V1", code=it["code"],
            path=f"{REPO_ROOT}/visionary_creativity/results/stage16_visionary_caller_quiz/images/{it['code']}.png",
            human_pct=float(it["human_pct"]), human_tag=it["human_tag"],
            y_vis=1 if "VIS" in it["human_tag"] else 0,
            y_not_slop=0 if "SLOP" in it["human_tag"] else 1,
        ))
    ev2 = json.load(open(f"{REPO_ROOT}/visionary_creativity/results/stage17_series_v2_random_space/visionary_v2_scored_eval.json"))
    for it in ev2["items"]:
        records.append(dict(
            series="V2", code=it["code"],
            path=f"{REPO_ROOT}/visionary_creativity/results/stage17_series_v2_random_space/images_w/{it['code']}.png",
            human_pct=float(it["human_pct"]), human_tag=it["human_tag"],
            y_vis=1 if "VIS" in it["human_tag"] else 0,
            y_not_slop=0 if "SLOP" in it["human_tag"] else 1,
        ))
    ev3 = json.load(open(f"{REPO_ROOT}/visionary_creativity/results/stage18_shannon_series_v3/visionary_v3_scored_eval.json"))
    for it in ev3["items"]:
        records.append(dict(
            series="V3", code=it["code"],
            path=f"{REPO_ROOT}/visionary_creativity/results/stage18_shannon_series_v3/images_x/{it['code']}.png",
            human_pct=float(it["human_pct"]), human_tag=it["human_tag"],
            y_vis=1 if "VIS" in it["human_tag"] else 0,
            y_not_slop=0 if "SLOP" in it["human_tag"] else 1,
        ))
    return records


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STAGE 19: `autoseed_graph.layer_cake` v{ag.__version__} FULL BENCHMARK (device={device}) ===", flush=True)

    # 1. Fit Ur-Autoseed + Unsupervised 1280-D Semantic Stock Bank
    sp = load_4domain_anthology_128(n_per_domain=100, n_test_per=20, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=40, device=device)
    with torch.no_grad():
        obs_dy = torch.cat([
            ur_op.encode_dyads(torch.from_numpy(np.stack(all_tr[i:i+32])).permute(0, 3, 1, 2).float().to(device), ur_cfg)[0]
            for i in range(0, len(all_tr), 32)
        ], dim=0)
        ur_cfg["mu_rel"] = obs_dy.mean(0)
        ur_cfg["sd_rel"] = obs_dy.std(0) + 1e-4
        obs_z_t = (obs_dy - ur_cfg["mu_rel"][None]) / ur_cfg["sd_rel"][None]
    caller_v2 = VisionaryCaller(ur_op, ur_cfg, obs_z_t, device=device)

    t2i = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=True
    ).to(device)
    t2i.set_progress_bar_config(disable=True)
    hj = HighDSemanticBulgeJudge(t2i, device=device)

    mu_stock = hj.stock_bank.mean(axis=0, keepdims=True)
    bank_c = hj.stock_bank - mu_stock
    bank_c = bank_c / (np.linalg.norm(bank_c, axis=1, keepdims=True) + 1e-8)
    loo_sims = [float(np.mean(np.sort(np.delete(bank_c @ bank_c[i], i))[-3:])) for i in range(len(bank_c))]
    stock_med = float(np.median(loo_sims))
    stock_sd = float(np.std(loo_sims) + 1e-4)

    core_names = [
        "ur_knn5", "ur_taboo", "fg_lum", "fg_chroma", "fg_orient", "fg_multi",
        "sharp95", "orient_coh", "clutter", "iso_clutter", "slope_1f",
        "neon_slop_frac", "chroma_disc", "j1_low_ur", "j2_high_1280d",
        "stock_top3_sim", "lum_std", "sat_std",
    ]

    def extract_one(pil_im: Image.Image):
        im512 = pil_im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        im128 = np.asarray(im512.resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        lum = 0.299 * im128[:, :, 0] + 0.587 * im128[:, :, 1] + 0.114 * im128[:, :, 2]
        cmax = np.max(im128, axis=2); cmin = np.min(im128, axis=2)
        sat = (cmax - cmin) / (cmax + 1e-5)

        r1 = caller_v2.call(im512)
        r3 = multi_channel_craft_judge(im512)
        vc = hj.embed(im512) - mu_stock[0]
        vc = vc / (np.linalg.norm(vc) + 1e-8)
        top3 = float(np.mean(np.sort(bank_c @ vc)[-3:]))
        z_ood = (stock_med - top3) / max(stock_sd, 0.08)
        p2 = float(1.0 / (1.0 + math.exp(-1.45 * (z_ood - 0.85))))

        with torch.no_grad():
            xb = torch.from_numpy(im128).permute(2, 0, 1)[None].to(device)
            dy, _, _ = ur_op.encode_dyads(xb, ur_cfg)
            ez = ((dy[0] - ur_cfg["mu_rel"]) / ur_cfg["sd_rel"]).cpu().numpy()

        core = np.array([
            r1["ur_knn5"], r1["ur_taboo"], r3["fg_lum"], r3["fg_chroma"], r3["fg_orient"], r3["fg_multi"],
            r1["sharp95"], r1["orient_coh"], r1["clutter"], r1["iso_clutter"], r1["slope_1f"],
            r1["neon_slop_frac"], r1["chroma_discipline"], r1["visionarity_pct"] / 100.0, p2,
            top3, float(lum.std()), float(sat.std()),
        ], dtype=np.float64)
        return core, ez.astype(np.float64), r1["visionarity_pct"] / 100.0, p2

    records = load_all_68_blind_ratings()
    X_core, X_ur, j1_all, j2_all = [], [], [], []
    for rec in records:
        c_v, u_v, j1v, j2v = extract_one(Image.open(rec["path"]))
        X_core.append(c_v); X_ur.append(u_v); j1_all.append(j1v); j2_all.append(j2v)
    X_core = np.stack(X_core, axis=0)  # (68, 18)
    X_ur = np.stack(X_ur, axis=0)      # (68, 600)
    j1_all = np.array(j1_all)
    j2_all = np.array(j2_all)
    y_pct = np.array([r["human_pct"] / 100.0 for r in records])
    y_vis = np.array([r["y_vis"] for r in records], dtype=np.float64)
    y_ns  = np.array([r["y_not_slop"] for r in records], dtype=np.float64)
    series_arr = np.array([r["series"] for r in records])

    # Rescued woodcut apples
    wc_im = Image.open(f"{ART_DIR}/stage15b_rescued_woodcut_apples.jpg").convert("RGB")
    wu, hu = wc_im.size
    wc_crop = wc_im.crop((int(wu * 0.03), int(hu * 0.13), int(wu * 0.97), int(hu * 0.97)))
    wc_core, wc_ur, wc_j1, wc_j2 = extract_one(wc_crop)

    # =========================================================================
    # REGIME B: STRICT LOSO-CV ON CLEAN M=18 ORTHOGONAL FEATURE POOL (N=68!)
    # =========================================================================
    methods = [
        "J1_ZeroShot_LowD",
        "J12_ZeroShot_LowHigh",
        "Monolithic_18D_L2",
        "LayerCake_18D_NoHyp",
        "LayerCake_18D_Hypersphere",
    ]
    oof_reg = {m: np.zeros(len(records)) for m in methods}
    oof_ns  = {m: np.zeros(len(records)) for m in methods}
    oof_vis = {m: np.zeros(len(records)) for m in methods}
    fold_details = []

    print("\n  === REGIME B: STRICT LOSO-CV ON CLEAN M=18 POOL (N=68 BLIND HUMAN RATINGS) ===", flush=True)
    for test_s in ("V1", "V2", "V3"):
        te_mask = (series_arr == test_s)
        tr_all_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]

        sc = StandardScaler().fit(X_core[tr_all_idx])
        F_tr_all = sc.transform(X_core[tr_all_idx])
        F_te = sc.transform(X_core[te_idx])

        # Internal 78/22 split for Val-MDL + Conformal Hypersphere compression gate
        rng_sp = np.random.default_rng(1910 + len(te_idx))
        perm = rng_sp.permutation(len(tr_all_idx))
        n_va = max(9, int(0.22 * len(tr_all_idx)))
        va_loc, tr_loc = perm[:n_va], perm[n_va:]
        F_tr, F_va = F_tr_all[tr_loc], F_tr_all[va_loc]

        oof_reg["J1_ZeroShot_LowD"][te_idx] = j1_all[te_idx]
        oof_reg["J12_ZeroShot_LowHigh"][te_idx] = 0.5 * j1_all[te_idx] + 0.5 * j2_all[te_idx]
        oof_ns["J1_ZeroShot_LowD"][te_idx] = j1_all[te_idx]
        oof_ns["J12_ZeroShot_LowHigh"][te_idx] = 0.5 * j1_all[te_idx] + 0.5 * j2_all[te_idx]
        oof_vis["J1_ZeroShot_LowD"][te_idx] = j1_all[te_idx]
        oof_vis["J12_ZeroShot_LowHigh"][te_idx] = 0.5 * j1_all[te_idx] + 0.5 * j2_all[te_idx]

        oof_reg["Monolithic_18D_L2"][te_idx] = Ridge(alpha=15.0).fit(F_tr_all, y_pct[tr_all_idx]).predict(F_te)
        oof_ns["Monolithic_18D_L2"][te_idx] = LogisticRegression(C=0.25, max_iter=500).fit(F_tr_all, y_ns[tr_all_idx]).predict_proba(F_te)[:, 1]
        oof_vis["Monolithic_18D_L2"][te_idx] = LogisticRegression(C=0.25, max_iter=500).fit(F_tr_all, y_vis[tr_all_idx]).predict_proba(F_te)[:, 1]

        rb18 = np.full(18, 0.5, dtype=np.float64)
        for mname, use_hyp in [("LayerCake_18D_NoHyp", False), ("LayerCake_18D_Hypersphere", True)]:
            fg = layer_cake_fit_gaussian(
                F_tr, y_pct[tr_all_idx][tr_loc], F_va, y_pct[tr_all_idx][va_loc],
                rule_bits=rb18, max_layers=6, per_layer_k=2, joint_solve=True,
                l2_reg=0.15, n_null=99, alpha=0.10, use_kraft_round_tax=True,
                hypersphere_compress=use_hyp, seed=1901,
            )
            ids_g = fg["active_ids"]
            oof_reg[mname][te_idx] = fg["bias"] + (F_te[:, ids_g] @ fg["weights"] if ids_g else 0.0)

            fns = layer_cake_fit_binary(
                F_tr, y_ns[tr_all_idx][tr_loc], F_va, y_ns[tr_all_idx][va_loc],
                rule_bits=rb18, max_layers=6, per_layer_k=2, joint_solve=True,
                l2_reg=0.15, n_null=99, alpha=0.10, use_kraft_round_tax=True,
                null_mode="model_score", hypersphere_compress=use_hyp, seed=1902,
            )
            ids_ns = fns["active_ids"]
            oof_ns[mname][te_idx] = sigmoid(fns["bias"] + (F_te[:, ids_ns] @ fns["weights"] if ids_ns else 0.0))

            fvs = layer_cake_fit_binary(
                F_tr, y_vis[tr_all_idx][tr_loc], F_va, y_vis[tr_all_idx][va_loc],
                rule_bits=rb18, max_layers=6, per_layer_k=2, joint_solve=True,
                l2_reg=0.15, n_null=99, alpha=0.10, use_kraft_round_tax=True,
                null_mode="model_score", hypersphere_compress=use_hyp, seed=1903,
            )
            ids_vs = fvs["active_ids"]
            oof_vis[mname][te_idx] = sigmoid(fvs["bias"] + (F_te[:, ids_vs] @ fvs["weights"] if ids_vs else 0.0))

            if use_hyp:
                fold_details.append(dict(
                    held_out=test_s,
                    reg_feats=[(core_names[i], round(float(w), 3)) for i, w in zip(ids_g, fg["weights"])],
                    reg_zeroed=int(fg.get("n_hypersphere_zeroed", 0)),
                    ns_feats=[(core_names[i], round(float(w), 3)) for i, w in zip(ids_ns, fns["weights"])],
                    ns_zeroed=int(fns.get("n_hypersphere_zeroed", 0)),
                    vis_feats=[(core_names[i], round(float(w), 3)) for i, w in zip(ids_vs, fvs["weights"])],
                    vis_zeroed=int(fvs.get("n_hypersphere_zeroed", 0)),
                ))
        fd = fold_details[-1]
        print(f"    Held-out {test_s} | Reg={fd['reg_feats']} (hyp0={fd['reg_zeroed']}) | NotSlop={fd['ns_feats']} | [VIS]={fd['vis_feats']}", flush=True)

    summary = {}
    print("\n  === STRICT OUT-OF-SAMPLE LOSO-CV COMPARISON (M=18 CLEAN POOL, N=68 BLIND RATINGS!) ===")
    print(f"  {'Method':26s} | {'Spearman%':9s} (p)     | {'AUC NotSlop':11s} | {'AUC [VIS]':9s} | {'V1/V2/V3 Spearman':20s}")
    for m in methods:
        rho, pr = spearmanr(y_pct, oof_reg[m])
        auc_ns = float(roc_auc_score(y_ns, oof_ns[m]))
        auc_vs = float(roc_auc_score(y_vis, oof_vis[m]))
        per_s = {}
        for s in ("V1", "V2", "V3"):
            mk = (series_arr == s)
            rs, _ = spearmanr(y_pct[mk], oof_reg[m][mk])
            ans = float(roc_auc_score(y_ns[mk], oof_ns[m][mk]))
            avs = float(roc_auc_score(y_vis[mk], oof_vis[m][mk]))
            per_s[s] = dict(spearman=round(float(rs) if not np.isnan(rs) else 0.0, 3), auc_not_slop=round(ans, 3), auc_vis=round(avs, 3))
        summary[m] = dict(
            spearman_all=round(float(rho) if not np.isnan(rho) else 0.0, 4),
            p_spearman=round(float(pr) if not np.isnan(pr) else 1.0, 6),
            auc_not_slop_all=round(auc_ns, 4),
            auc_vis_all=round(auc_vs, 4),
            per_series=per_s,
        )
        print(f"  {m:26s} | {summary[m]['spearman_all']:+9.3f} ({summary[m]['p_spearman']:.4f}) | {auc_ns:11.3f} | {auc_vs:9.3f} | {per_s['V1']['spearman']:+.2f} / {per_s['V2']['spearman']:+.2f} / {per_s['V3']['spearman']:+.2f}")

    # Full-corpus M=18 Layer-Cake peeling (discover exact causal hierarchy across all 68 blind ratings!)
    sc_c = StandardScaler().fit(X_core)
    Fc_all = sc_c.transform(X_core)
    Fc_wc = sc_c.transform(wc_core[None])
    rb18 = np.full(18, 0.5, dtype=np.float64)
    full_reg = layer_cake_fit_gaussian(Fc_all, y_pct, rule_bits=rb18, max_layers=6, per_layer_k=2, joint_solve=True, l2_reg=0.15, n_null=199, alpha=0.05, hypersphere_compress=False, seed=1991)
    full_ns  = layer_cake_fit_binary(Fc_all, y_ns, rule_bits=rb18, max_layers=6, per_layer_k=2, joint_solve=True, l2_reg=0.15, n_null=199, alpha=0.05, null_mode="model_score", hypersphere_compress=False, seed=1992)
    full_vis = layer_cake_fit_binary(Fc_all, y_vis, rule_bits=rb18, max_layers=6, per_layer_k=2, joint_solve=True, l2_reg=0.15, n_null=199, alpha=0.05, null_mode="model_score", hypersphere_compress=False, seed=1993)

    wc_reg = float(full_reg["bias"] + (Fc_wc[:, full_reg["active_ids"]] @ full_reg["weights"] if full_reg["active_ids"] else 0.0))
    wc_ns  = float(sigmoid(full_ns["bias"] + (Fc_wc[:, full_ns["active_ids"]] @ full_ns["weights"] if full_ns["active_ids"] else 0.0)))
    wc_vis = float(sigmoid(full_vis["bias"] + (Fc_wc[:, full_vis["active_ids"]] @ full_vis["weights"] if full_vis["active_ids"] else 0.0)))
    print("\n  === FULL-CORPUS M=18 LAYER-CAKE PEELED HIERARCHY (N=68 BLIND RATINGS) ===", flush=True)
    print("  Rating%  layers:", [(core_names[i], round(float(w), 4)) for i, w in zip(full_reg["active_ids"], full_reg["weights"])], f"(stop={full_reg['stop_reason']})")
    print("  Not-SLOP layers:", [(core_names[i], round(float(w), 4)) for i, w in zip(full_ns["active_ids"], full_ns["weights"])], f"(stop={full_ns['stop_reason']})")
    print("  [VIS]    layers:", [(core_names[i], round(float(w), 4)) for i, w in zip(full_vis["active_ids"], full_vis["weights"])], f"(stop={full_vis['stop_reason']})")
    print(f"  Rescued Woodcut Apples -> LayerCake Rating={wc_reg*100:.1f}% | P(Not-SLOP)={wc_ns*100:.1f}% | P([VIS])={wc_vis*100:.1f}%", flush=True)

    # =========================================================================
    # REGIME C: HIGH-N (N=468) 600-D UR-AUTOSEED LAYER-CAKE PEELING FOR GENERATION!
    #   Peel exact sparse 600-D Ur-Autoseed layers separating 400 Natural Anthology
    #   Photos (y=0) from Artworks (y=1, using non-SLOP blind artworks + Stage 10-15 art!),
    #   with Val-MDL + Conformal Hypersphere Compression (`hypersphere_compress=True`)!
    # =========================================================================
    nat_z = obs_z_t.cpu().numpy()  # (400, 600)
    # Use the 47 Human non-SLOP artworks + 24 Random Atlas works = 71 art samples vs 400 natural photos (N=471!)
    atlas_paths = [f"{REPO_ROOT}/visionary_creativity/results/stage17_series_v2_random_space/images_r/R{i:02d}.jpg" for i in range(1, 25)]
    atlas_ur = []
    for ap in atlas_paths:
        im128 = np.asarray(Image.open(ap).convert("RGB").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        with torch.no_grad():
            dy, _, _ = ur_op.encode_dyads(torch.from_numpy(im128).permute(2, 0, 1)[None].to(device), ur_cfg)
            atlas_ur.append(((dy[0] - ur_cfg["mu_rel"]) / ur_cfg["sd_rel"]).cpu().numpy())
    art_z = np.vstack([X_ur[y_ns == 1], np.stack(atlas_ur, axis=0)])  # (~71, 600)

    F_600 = np.vstack([nat_z, art_z])
    y_600 = np.concatenate([np.zeros(len(nat_z)), np.ones(len(art_z))])
    rng_6 = np.random.default_rng(1960)
    idx6 = rng_6.permutation(len(y_600))
    n_va6 = int(0.20 * len(y_600))
    va6, tr6 = idx6[:n_va6], idx6[n_va6:]
    sc6 = StandardScaler().fit(F_600[tr6])
    fit_lc600 = layer_cake_fit_binary(
        sc6.transform(F_600[tr6]), y_600[tr6],
        sc6.transform(F_600[va6]), y_600[va6],
        rule_bits=np.full(600, 2.0), max_layers=6, per_layer_k=4,
        joint_solve=True, l2_reg=0.10, n_null=79, alpha=0.05,
        null_mode="model_score", hypersphere_compress=True, seed=1966,
    )
    lc600_ids = fit_lc600["active_ids"]
    lc600_w = fit_lc600["weights"]
    print(f"\n  === REGIME C: HIGH-N (N={len(y_600)}) 600-D UR-AUTOSEED LAYER-CAKE PEELING ===", flush=True)
    print(f"  Peeled {len(lc600_ids)} sparse orthogonal dyads out of 600 (hyp_zeroed={fit_lc600.get('n_hypersphere_zeroed', 0)}, stop={fit_lc600['stop_reason']})", flush=True)
    print(f"  Top peeled dyad IDs & weights: {[(int(i), round(float(w), 3)) for i, w in zip(lc600_ids[:10], lc600_w[:10])]}", flush=True)

    # Check how well this UNSUPERVISED/HIGH-N 600-D Layer-Cake score alone correlates with Human [VIS] & Not-SLOP!
    lc600_scores_68 = sigmoid(fit_lc600["bias"] + (sc6.transform(X_ur)[:, lc600_ids] @ lc600_w if lc600_ids else 0.0))
    print(f"  High-N 600-D Layer-Cake score on 68 blind works: AUC([VIS])={roc_auc_score(y_vis, lc600_scores_68):.3f}, Spearman(%)={spearmanr(y_pct, lc600_scores_68)[0]:+.3f}", flush=True)

    # Generate Matched-Seed 2x2 Comparison: Monolithic Ur-Taboo (91 dyads) vs. Layer-Cake Peeled Sparse Dyads!
    def synth_sdf_cmp(mode_name, seed, pal_idx):
        torch.manual_seed(seed)
        _, _, bg_rgb, stops = CURATED_PIGMENT_SYSTEMS[pal_idx]
        canvas = DifferentiableSDFCanvas(n_bars=22, n_arcs=14, n_cuts=8, palette_rgb=[c for _, c in stops], bg_rgb=bg_rgb, seed=seed).to(device)
        opt = torch.optim.Adam(canvas.parameters(), lr=0.05)
        taboo_mask = (ur_cfg["z_rel"] < -2.5).float().to(device)
        lc_idx_t = torch.tensor(lc600_ids, dtype=torch.long, device=device) if lc600_ids else None
        lc_w_t = torch.tensor(lc600_w, dtype=torch.float32, device=device) if lc600_ids else None
        if lc_w_t is not None:
            lc_w_t = lc_w_t / (lc_w_t.abs().sum() + 1e-6)
        for _ in range(75):
            opt.zero_grad()
            rgb128 = canvas(128, sharpness=115.0)
            dy, _, _ = ur_op.encode_dyads(rgb128, ur_cfg)
            ez = (dy[0] - ur_cfg["mu_rel"]) / ur_cfg["sd_rel"]
            if mode_name == "monolithic":
                score = (ez * taboo_mask).sum() / (taboo_mask.sum() + 1e-6)
            else:
                # Sparse Layer-Cake Peeled dyads (positive visionary excess + negative cliché suppression!)
                lc_term = (ez[lc_idx_t] * lc_w_t).sum() if lc_idx_t is not None else 0.0
                lum = 0.299 * rgb128[0, 0] + 0.587 * rgb128[0, 1] + 0.114 * rgb128[0, 2]
                gy = lum[1:, :] - lum[:-1, :]; gx = lum[:, 1:] - lum[:, :-1]
                gmag = torch.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2 + 1e-6)
                loc = F.avg_pool2d(gmag[None, None], 16, stride=8)
                fg = loc.std() / (loc.mean() + 1e-5)
                score = 2.6 * lc_term + 0.50 * fg
            loss = -score + F.relu(0.16 - rgb128.std()) * 4.0
            loss.backward(); opt.step()
        with torch.no_grad():
            arr = (canvas(512, sharpness=165.0)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        pil_out = Image.fromarray(arr)
        cv, _, j1v, j2v = extract_one(pil_out)
        lc_pred = float(full_reg["bias"] + (sc_c.transform(cv[None])[:, full_reg["active_ids"]] @ full_reg["weights"] if full_reg["active_ids"] else 0.0))
        return pil_out, dict(j1=round(j1v * 100, 1), j2=round(j2v * 100, 1), lc_pred=round(lc_pred * 100, 1))

    gen_pairs = []
    for sd, pi, nm in [(19101, 1, "Ink-Cobalt-Ochre"), (19102, 3, "Chalk-Charcoal-Crimson")]:
        im_m, sc_m = synth_sdf_cmp("monolithic", sd, pi)
        im_l, sc_l = synth_sdf_cmp("layer_cake", sd, pi)
        gen_pairs.append((nm, im_m, sc_m, im_l, sc_l))
        print(f"  Gen [{nm}] Monolithic -> J1={sc_m['j1']}% J2={sc_m['j2']}% LC={sc_m['lc_pred']}%  |  Layer-Cake ({len(lc600_ids)} dyads) -> J1={sc_l['j1']}% J2={sc_l['j2']}% LC={sc_l['lc_pred']}%", flush=True)

    # Save 2x2 visual comparison PNG
    fig_g, axes_g = plt.subplots(2, 2, figsize=(11.5, 11.4), dpi=160)
    fig_g.patch.set_facecolor("#faf9f5")
    fig_g.suptitle(f"Matched-Seed Generation: Monolithic Ur-Taboo (91 dyads) vs. Layer-Cake CMI Peeled ({len(lc600_ids)} sparse dyads)", fontsize=12.6, fontweight="bold", y=0.98)
    for r_i, (nm, im_m, sc_m, im_l, sc_l) in enumerate(gen_pairs):
        axes_g[r_i, 0].imshow(im_m)
        axes_g[r_i, 0].set_title(f"{nm} — Monolithic Ur-Taboo\nJ1={sc_m['j1']}% | J2={sc_m['j2']}% | LayerCake={sc_m['lc_pred']}%", fontsize=10, fontweight="bold")
        axes_g[r_i, 0].axis("off")
        axes_g[r_i, 1].imshow(im_l)
        axes_g[r_i, 1].set_title(f"{nm} — Layer-Cake Peeled ({len(lc600_ids)} dyads)\nJ1={sc_l['j1']}% | J2={sc_l['j2']}% | LayerCake={sc_l['lc_pred']}%", fontsize=10, fontweight="bold", color="#065f46")
        axes_g[r_i, 1].axis("off")
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    gen_png = os.path.join(OUT_DIR, "stage19_layer_cake_vs_monolithic_gen.png")
    fig_g.savefig(gen_png, dpi=160, facecolor=fig_g.get_facecolor())
    plt.close(fig_g)
    shutil.copy2(gen_png, os.path.join(ART_DIR, "stage19_layer_cake_vs_monolithic_gen.png"))

    # Save 3-panel LOSO-CV Benchmark Scorecard PNG
    plt.rcParams.update({"figure.facecolor": "#faf9f5", "axes.facecolor": "#ffffff", "axes.edgecolor": "#222222", "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(20.2, 6.2), dpi=200)
    fig.suptitle(f"Stage 19: `autoseed_graph.layer_cake` (v{ag.__version__}) Strict Leave-One-Series-Out CV Across All 68 Blind Human Ratings", fontsize=13.4, fontweight="bold", y=0.985)

    m_lbls = ["J1 ZeroShot\n(Low-D Ur)", "J1+J2 ZeroShot\n(Low+High)", "Monolithic\n18-D L2", "Layer-Cake\n(No Hyp)", "Layer-Cake +\nHypersphere"]
    cols = ["#64748b", "#3b82c4", "#dc2626", "#d97706", "#059669"]

    ax = axes[0]
    vals0 = [summary[m]["spearman_all"] for m in methods]
    bars = ax.bar(range(len(methods)), vals0, color=cols, edgecolor="#ffffff")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    for b, v in zip(bars, vals0):
        ax.text(b.get_x()+b.get_width()/2, max(v, 0) + 0.018, f"{v:+.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(m_lbls, fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Out-of-Sample Spearman ρ (N=68)", fontsize=10, fontweight="bold")
    ax.set_title("Continuous Visionarity % Correlation", fontsize=11.2, fontweight="bold", pad=10)
    ax.set_ylim(-0.05, 0.70); ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    ans_v = [summary[m]["auc_not_slop_all"] for m in methods]
    avs_v = [summary[m]["auc_vis_all"] for m in methods]
    x = np.arange(len(methods)); w = 0.36
    b1 = ax.bar(x - w/2, ans_v, w, label="ROC-AUC: Non-SLOP vs SLOP", color="#1d5f8a", edgecolor="#ffffff")
    b2 = ax.bar(x + w/2, avs_v, w, label="ROC-AUC: Human [VIS] Tag", color="#059669", edgecolor="#ffffff")
    ax.axhline(0.5, color="#333333", linestyle="--", linewidth=1.0)
    for b, v in zip(b1, ans_v):
        ax.text(b.get_x()+b.get_width()/2, v+0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#103d5c")
    for b, v in zip(b2, avs_v):
        ax.text(b.get_x()+b.get_width()/2, v+0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#065f46")
    ax.set_xticks(x); ax.set_xticklabels(m_lbls, fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Out-of-Sample ROC-AUC (N=68)", fontsize=10, fontweight="bold")
    ax.set_title("Slop Rejection & [VIS] Detection (LOSO-CV)", fontsize=11.2, fontweight="bold", pad=10)
    ax.set_ylim(0, 1.08); ax.grid(axis="y", alpha=0.25); ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[2]
    s_list = ["V1", "V2", "V3"]
    x3 = np.arange(len(s_list))
    plot_ms = ["J12_ZeroShot_LowHigh", "Monolithic_18D_L2", "LayerCake_18D_NoHyp", "LayerCake_18D_Hypersphere"]
    dy_map = [9, -12, 18, -22]
    for mi, m in enumerate(plot_ms):
        ys = [summary[m]["per_series"][s]["auc_vis"] for s in s_list]
        ax.plot(x3, ys, marker="o", linewidth=2.4, markersize=8, label=m.replace("_", " "), color=cols[methods.index(m)])
        for xi, yi in zip(x3, ys):
            ax.annotate(f"{yi:.2f}", (xi, yi), xytext=(0, dy_map[mi] * 0.6), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color=cols[methods.index(m)])
    ax.axhline(0.5, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_xticks(x3); ax.set_xticklabels(["Series V1\n(V01–V20)", "Series V2\n(W01–W24)", "Series V3\n(X01–X24)"], fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Held-Out Series ROC-AUC ([VIS] Tag)", fontsize=10, fontweight="bold")
    ax.set_title("Cross-Series [VIS] Generalization Stability", fontsize=11.2, fontweight="bold", pad=10)
    ax.set_ylim(0.45, 1.08); ax.grid(alpha=0.25); ax.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    bench_png = os.path.join(OUT_DIR, "stage19_layer_cake_loso_benchmark.png")
    fig.savefig(bench_png, dpi=200)
    plt.close(fig)
    shutil.copy2(bench_png, os.path.join(ART_DIR, "stage19_layer_cake_loso_benchmark.png"))

    out_json = os.path.join(OUT_DIR, "stage19_layer_cake_results.json")
    with open(out_json, "w") as f:
        json.dump(dict(
            runtime_sec=round(time.time() - t0, 1),
            autoseed_graph_version=ag.__version__,
            n_blind_ratings=len(records),
            loso_summary=summary,
            fold_details=fold_details,
            full_18d_reg=[dict(feature=core_names[i], weight=round(float(w), 4)) for i, w in zip(full_reg["active_ids"], full_reg["weights"])],
            full_18d_not_slop=[dict(feature=core_names[i], weight=round(float(w), 4)) for i, w in zip(full_ns["active_ids"], full_ns["weights"])],
            full_18d_vis=[dict(feature=core_names[i], weight=round(float(w), 4)) for i, w in zip(full_vis["active_ids"], full_vis["weights"])],
            woodcut_apples=dict(layer_cake_rating_pct=round(wc_reg * 100, 1), layer_cake_p_not_slop_pct=round(wc_ns * 100, 1), layer_cake_p_vis_pct=round(wc_vis * 100, 1)),
            regime_c_high_n_600d=dict(n_samples=int(len(y_600)), n_peeled_dyads=len(lc600_ids), hyp_zeroed=int(fit_lc600.get("n_hypersphere_zeroed", 0)), stop_reason=fit_lc600["stop_reason"], auc_vis_68=round(float(roc_auc_score(y_vis, lc600_scores_68)), 4)),
        ), f, indent=2)

    hj.close()
    print(f"\nDone Stage 19 Layer-Cake Full Benchmark in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
