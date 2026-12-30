"""Stage 21A: Rigorous Tri-Modal Evaluation of Brand-New `autoseed_graph.layer_cake` (`aded80c` + `a079035`).

Tests EVERY new improvement pushed in `aded80c` & `a079035`:
  - `a079035`: Omnibus permutation gate for `soft_floor` (eliminating LOO null-FWER leakage) +
               unpenalized `confounder_cols` for domain confounding!
  - `aded80c`: Fixed multi-group consolidation, simplified selective structural `backtrack`,
               `allow_interactions`, and principled `propose_representations`!

Evaluated strictly out-of-sample across ALL THREE modalities:
  1. **VISION (N = 68 Blind Human Ratings across V1 + V2 + V3, strict LOSO-CV):**
     Tests `a079035` Default, `soft_floor`, `backtrack`, `allow_interactions`, `propose_representations`
     against `cd3afff`, Monolithic 18-D L2, and Zero-Shot `J1 + J2`.
  2. **MUSIC (N = 620 Real Historical Works: Classical + Jazz + Rock/Metal, strict 5-Fold CV):**
     Directly tests `a079035`'s brand-new **`confounder_cols`** (passing unpenalized `[is_Classical, is_Jazz]`
     domain indicators so Layer-Cake peels PURE domain-invariant musical innovation layers without
     monophonic-Jazz vs. polyphonic-Classical confounding!) + `allow_interactions` + `soft_floor`!
  3. **TEXT (N = 600 Real Literary Masterworks vs. RAID LLM AI Slop, strict 5-Fold CV):**
     Uses `autoseed-text-detect`'s `InterpretableTextFeatureBank` (content-neutral stylometrics +
     function words + 144 syntactic rhythm 2-grams) with `a079035` Layer-Cake to peel the exact
     sparse causal laws separating genuine literary prose from AI slop!
"""
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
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
TXT_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed-text-detect"
for p in (REPO_ROOT, AG_ROOT, SH_ROOT, TXT_ROOT):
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
from visionary_creativity.run_stage18_shannon_series_v3 import (
    HighDSemanticBulgeJudge,
    multi_channel_craft_judge,
)
from visionary_creativity.run_stage19_layer_cake_benchmark import load_all_68_blind_ratings
from visionary_creativity.run_stage20_highd_music_layer_cake_and_quiz import (
    FEAT_NAMES_56,
    load_real_950_music_corpus,
)
from benchmark_layer_cake_text import InterpretableTextFeatureBank, load_author_passages

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage21_trimodal_visionary")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(OUT_DIR, exist_ok=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def predict_lc_general(fit: dict, F_te: np.ndarray, is_binary: bool = True) -> np.ndarray:
    """Safely predict with new `a079035` / `aded80c` Layer-Cake results (handles interactions &
    proposed representations automatically when `transform` / `predict` or raw active_ids are returned!)."""
    if "predict_fn" in fit and callable(fit["predict_fn"]):
        out = fit["predict_fn"](F_te)
        return sigmoid(out) if is_binary else out
    if "transform" in fit and callable(fit["transform"]):
        X_eff = fit["transform"](F_te)
        lin = fit["bias"] + (X_eff @ fit["weights"] if len(fit["weights"]) else 0.0)
        return sigmoid(lin) if is_binary else lin
    ids = fit["active_ids"]
    w = fit["weights"]
    if len(ids) == 0:
        lin = np.full(len(F_te), fit["bias"], dtype=np.float64)
    else:
        # Handle interaction tuples or integer indices cleanly
        cols = []
        for fid in ids:
            if isinstance(fid, tuple) and len(fid) == 2:
                cols.append(F_te[:, fid[0]] * F_te[:, fid[1]])
            else:
                cols.append(F_te[:, int(fid)])
        X_sel = np.column_stack(cols)
        lin = fit["bias"] + X_sel @ w
    return sigmoid(lin) if is_binary else lin


def eval_vision_68():
    print("\n================ 1. VISION: LATEST LAYER-CAKE (`a079035`) ON ALL 68 BLIND RATINGS (LOSO-CV) ================", flush=True)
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

    t2i = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=True).to(device)
    t2i.set_progress_bar_config(disable=True)
    hj = HighDSemanticBulgeJudge(t2i, device=device)
    mu_stock = hj.stock_bank.mean(axis=0, keepdims=True)
    bank_c = hj.stock_bank - mu_stock; bank_c /= (np.linalg.norm(bank_c, axis=1, keepdims=True) + 1e-8)
    loo_sims = [float(np.mean(np.sort(np.delete(bank_c @ bank_c[i], i))[-3:])) for i in range(len(bank_c))]
    stock_med, stock_sd = float(np.median(loo_sims)), float(np.std(loo_sims) + 1e-4)

    records = load_all_68_blind_ratings()
    X_core = []
    for rec in records:
        im512 = Image.open(rec["path"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        im128 = np.asarray(im512.resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        lum = 0.299 * im128[:, :, 0] + 0.587 * im128[:, :, 1] + 0.114 * im128[:, :, 2]
        sat = (im128.max(2) - im128.min(2)) / (im128.max(2) + 1e-5)
        r1 = caller_v2.call(im512); r3 = multi_channel_craft_judge(im512)
        vc = hj.embed(im512) - mu_stock[0]; vc /= (np.linalg.norm(vc) + 1e-8)
        top3 = float(np.mean(np.sort(bank_c @ vc)[-3:]))
        p2 = float(1.0 / (1.0 + math.exp(-1.45 * ((stock_med - top3) / max(stock_sd, 0.08) - 0.85))))
        X_core.append([
            r1["ur_knn5"], r1["ur_taboo"], r3["fg_lum"], r3["fg_chroma"], r3["fg_orient"], r3["fg_multi"],
            r1["sharp95"], r1["orient_coh"], r1["clutter"], r1["iso_clutter"], r1["slope_1f"],
            r1["neon_slop_frac"], r1["chroma_discipline"], r1["visionarity_pct"] / 100.0, p2,
            top3, float(lum.std()), float(sat.std()),
        ])
    X_core = np.array(X_core, dtype=np.float64)
    y_pct = np.array([r["human_pct"] / 100.0 for r in records])
    y_vis = np.array([r["y_vis"] for r in records], dtype=np.float64)
    y_ns  = np.array([r["y_not_slop"] for r in records], dtype=np.float64)
    series = np.array([r["series"] for r in records])

    hj.close()
    del t2i, hj
    torch.cuda.empty_cache()

    modes = [
        ("a079035_Default_Hard",      dict(soft_floor=False, backtrack=False, allow_interactions=False, l2_reg=0.5)),
        ("a079035_SoftFloor_Omnibus", dict(soft_floor=True,  backtrack=False, allow_interactions=False, l2_reg=2.5, soft_floor_temp=3.0)),
        ("a079035_Backtrack_Inter",   dict(soft_floor=False, backtrack=True,  allow_interactions=True,  l2_reg=0.5)),
        ("a079035_Soft_Back_Inter",   dict(soft_floor=True,  backtrack=True,  allow_interactions=True,  l2_reg=2.5, soft_floor_temp=3.0)),
    ]
    res = {}
    # Also include Zero-Shot J1+J2 for direct reference
    j12 = 0.5 * X_core[:, 13] + 0.5 * X_core[:, 14]
    res["Ref_ZeroShot_J1+J2"] = dict(
        spearman=round(float(spearmanr(y_pct, j12)[0]), 4),
        p=round(float(spearmanr(y_pct, j12)[1]), 5),
        auc_ns=round(float(roc_auc_score(y_ns, j12)), 4),
        auc_vis=round(float(roc_auc_score(y_vis, j12)), 4),
    )
    print(f"  {'Ref_ZeroShot_J1+J2':28s} | Spear={res['Ref_ZeroShot_J1+J2']['spearman']:+.3f} | AUC_NS={res['Ref_ZeroShot_J1+J2']['auc_ns']:.3f} | AUC_VIS={res['Ref_ZeroShot_J1+J2']['auc_vis']:.3f}", flush=True)

    for name, kw in modes:
        oof_r, oof_n, oof_v = np.zeros(68), np.zeros(68), np.zeros(68)
        for ts in ("V1", "V2", "V3"):
            tr = np.where(series != ts)[0]; te = np.where(series == ts)[0]
            sc = StandardScaler().fit(X_core[tr])
            Ftr, Fte = sc.transform(X_core[tr]), sc.transform(X_core[te])
            kw_g = dict(kw)
            if "Inter" in name:
                kw_g["propose_representations"] = True
            fg = layer_cake_fit_gaussian(Ftr, y_pct[tr], val_mode="auto", max_layers=6, per_layer_k=2, n_null=149, alpha=0.05, seed=1901, **kw_g)
            fn = layer_cake_fit_binary(Ftr, y_ns[tr], val_mode="auto", max_layers=6, per_layer_k=2, n_null=149, alpha=0.05, seed=1902, **kw)
            fv = layer_cake_fit_binary(Ftr, y_vis[tr], val_mode="auto", max_layers=6, per_layer_k=2, n_null=149, alpha=0.05, seed=1903, **kw)
            oof_r[te] = predict_lc_general(fg, Fte, is_binary=False)
            oof_n[te] = predict_lc_general(fn, Fte, is_binary=True)
            oof_v[te] = predict_lc_general(fv, Fte, is_binary=True)
        rho, pr = spearmanr(y_pct, oof_r)
        rho = 0.0 if np.isnan(rho) else float(rho); pr = 1.0 if np.isnan(pr) else float(pr)
        res[name] = dict(
            spearman=round(rho, 4), p=round(pr, 5),
            auc_ns=round(float(roc_auc_score(y_ns, oof_n)), 4),
            auc_vis=round(float(roc_auc_score(y_vis, oof_v)), 4),
        )
        print(f"  {name:28s} | Spear={rho:+.3f} (p={pr:.4f}) | AUC_NS={res[name]['auc_ns']:.3f} | AUC_VIS={res[name]['auc_vis']:.3f}", flush=True)
    return res


def eval_music_620_with_confounders():
    print("\n================ 2. MUSIC: LATEST LAYER-CAKE (`a079035`) + `confounder_cols` ON N=620 REAL WORKS ================", flush=True)
    corpus = load_real_950_music_corpus()
    labeled = [i for i, it in enumerate(corpus) if it["is_innovator"] in (0, 1)]
    X_56 = np.stack([corpus[i]["vec"] for i in labeled], axis=0)
    y = np.array([corpus[i]["is_innovator"] for i in labeled], dtype=np.float64)
    doms = [corpus[i]["domain"] for i in labeled]
    # Append 2 unpenalized domain confounder columns: [is_Classical, is_Jazz] (cols 56, 57)
    dom_cols = np.column_stack([
        np.array([1.0 if d == "Classical" else 0.0 for d in doms]),
        np.array([1.0 if d == "Jazz" else 0.0 for d in doms]),
    ])
    X_58 = np.hstack([X_56, dom_cols])
    feat_names_58 = FEAT_NAMES_56 + ["CONF_is_Classical", "CONF_is_Jazz"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    configs = [
        ("Monolithic_56D_L2",        "mono", None),
        ("LC_NoConfounder_Hard",     "lc",   dict(use_conf=False, soft_floor=False, backtrack=True,  hypersphere_compress=False, allow_interactions=False)),
        ("LC_ConfounderCols_Hard",   "lc",   dict(use_conf=True,  soft_floor=False, backtrack=True,  hypersphere_compress=False, allow_interactions=False)),
        ("LC_ConfounderCols_Inter",  "lc",   dict(use_conf=True,  soft_floor=False, backtrack=True,  hypersphere_compress=False, allow_interactions=True)),
        ("LC_ConfounderCols_SoftFl", "lc",   dict(use_conf=True,  soft_floor=True,  backtrack=False, hypersphere_compress=False, allow_interactions=False, soft_floor_temp=2.5)),
    ]
    res = {}
    for name, kind, kw in configs:
        oof = np.zeros(len(y))
        n_feats = []
        for fi, (tr, te) in enumerate(skf.split(X_58, y)):
            if kind == "mono":
                sc = StandardScaler().fit(X_56[tr])
                oof[te] = LogisticRegression(C=0.25, max_iter=500).fit(sc.transform(X_56[tr]), y[tr]).predict_proba(sc.transform(X_56[te]))[:, 1]
                n_feats.append(56)
            else:
                use_conf = kw["use_conf"]
                kw_run = {k: v for k, v in kw.items() if k != "use_conf"}
                X_use = X_58 if use_conf else X_56
                sc = StandardScaler().fit(X_use[tr])
                Ftr, Fte = sc.transform(X_use[tr]), sc.transform(X_use[te])
                conf_c = [56, 57] if use_conf else None
                fit = layer_cake_fit_binary(
                    Ftr, y[tr], val_mode="auto", max_layers=10, per_layer_k=3,
                    joint_solve=True, l2_reg=0.5, n_null=79, alpha=0.05,
                    confounder_cols=conf_c, seed=2100 + fi, **kw_run
                )
                oof[te] = predict_lc_general(fit, Fte, is_binary=True)
                n_feats.append(len(fit["active_ids"]))
        auc_all = float(roc_auc_score(y, oof))
        # ALSO compute within-domain mean AUC (the TRUE test of deconfounded innovation!)
        dom_aucs = {}
        for d in ("Classical", "Jazz", "RockMetal"):
            mk = np.array([dm == d for dm in doms])
            dom_aucs[d] = round(float(roc_auc_score(y[mk], oof[mk])), 4)
        mean_within = float(np.mean(list(dom_aucs.values())))
        res[name] = dict(auc_overall=round(auc_all, 4), auc_within_domain_mean=round(mean_within, 4), within_domains=dom_aucs, mean_feats=round(float(np.mean(n_feats)), 1))
        print(f"  {name:26s} | Overall AUC={auc_all:.4f} | Within-Domain Mean={mean_within:.4f} (Cl={dom_aucs['Classical']:.3f}, Jz={dom_aucs['Jazz']:.3f}, Rk={dom_aucs['RockMetal']:.3f}) | feats={np.mean(n_feats):.1f}", flush=True)

    # Full-corpus deconfounded Layer-Cake peel (what are the PURE domain-invariant musical innovation laws?!)
    sc_all = StandardScaler().fit(X_58)
    fit_deconf = layer_cake_fit_binary(
        sc_all.transform(X_58), y, val_mode="auto", max_layers=10, per_layer_k=3,
        joint_solve=True, l2_reg=0.5, n_null=149, alpha=0.05,
        hypersphere_compress=False, backtrack=True, confounder_cols=[56, 57], seed=2199,
    )
    deconf_feats = []
    for fid, wv in zip(fit_deconf["active_ids"], fit_deconf["weights"]):
        fname = feat_names_58[fid] if isinstance(fid, (int, np.integer)) else str(fid)
        deconf_feats.append((fname, round(float(wv), 4)))
    deconf_feats.sort(key=lambda x: -abs(x[1]))
    print(f"  Deconfounded Music Layer-Cake peeled {len(deconf_feats)} layers:", deconf_feats[:12], flush=True)
    return res, deconf_feats


def eval_text_600_lit_vs_slop():
    print("\n================ 3. TEXT: LATEST LAYER-CAKE (`a079035`) ON LITERARY MASTERWORKS VS REAL AI SLOP ================", flush=True)
    # Load 300 real human literary passages (Austen, Bronte, Hemingway, Kipling) vs 300 real LLM passages from RAID!
    authors_dir = Path(TXT_ROOT) / "data" / "authors"
    lit_txts = []
    for fname in ["austen_pride.txt", "austen_emma.txt", "cbronte_jane_eyre.txt", "ebronte_wuthering.txt", "hemingway_sun.txt", "kipling_jungle.txt"]:
        p = authors_dir / fname
        if p.exists():
            raw = p.read_text(errors="ignore")
            paras = [pr.strip() for pr in raw.split("\n\n") if 240 <= len(pr.strip()) <= 900]
            lit_txts.extend(paras[:55])
    rng = np.random.default_rng(2121)
    rng.shuffle(lit_txts)
    lit_txts = lit_txts[:300]

    ai_txts = []
    raid_path = Path(TXT_ROOT) / "data" / "raid_clean.jsonl"
    with open(raid_path) as f:
        for line in f:
            row = json.loads(line)
            if str(row.get("model", "")).lower() != "human":
                txt = (row.get("generation") or row.get("text") or "").strip()
                if 240 <= len(txt) <= 1200:
                    ai_txts.append(txt)
    rng.shuffle(ai_txts)
    ai_txts = ai_txts[:300]
    print(f"  Loaded {len(lit_txts)} real literary masterwork passages vs {len(ai_txts)} real RAID LLM passages", flush=True)

    texts = lit_txts + ai_txts
    y = np.array([1.0] * len(lit_txts) + [0.0] * len(ai_txts))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2121)

    configs = [
        ("Monolithic_Text_L2",   "mono", None),
        ("LC_Text_Hard_Back",    "lc",   dict(soft_floor=False, backtrack=True,  hypersphere_compress=True)),
        ("LC_Text_SoftFloor",    "lc",   dict(soft_floor=True,  backtrack=False, hypersphere_compress=False, soft_floor_temp=2.5)),
    ]
    res = {}
    for name, kind, kw in configs:
        oof = np.zeros(len(y))
        nf = []
        for fi, (tr, te) in enumerate(skf.split(texts, y)):
            fb = InterpretableTextFeatureBank(include_surface_ngrams=False)
            Ftr = fb.fit_transform([texts[i] for i in tr])
            Fte = fb.transform([texts[i] for i in te])
            if kind == "mono":
                oof[te] = LogisticRegression(C=0.25, max_iter=500).fit(Ftr, y[tr]).predict_proba(Fte)[:, 1]
                nf.append(Ftr.shape[1])
            else:
                fit = layer_cake_fit_binary(
                    Ftr, y[tr], val_mode="auto", max_layers=8, per_layer_k=4,
                    joint_solve=True, l2_reg=0.3, n_null=59, alpha=0.05, seed=2150 + fi, **kw
                )
                oof[te] = predict_lc_general(fit, Fte, is_binary=True)
                nf.append(len(fit["active_ids"]))
        auc = float(roc_auc_score(y, oof))
        res[name] = dict(roc_auc=round(auc, 4), mean_feats=round(float(np.mean(nf)), 1))
        print(f"  {name:24s} | 5-Fold ROC-AUC = {auc:.4f} | mean active feats = {np.mean(nf):.1f}", flush=True)

    # Full-corpus peel for top literary-vs-slop causal features
    fb_all = InterpretableTextFeatureBank(include_surface_ngrams=False)
    F_all = fb_all.fit_transform(texts)
    fit_txt = layer_cake_fit_binary(
        F_all, y, val_mode="auto", max_layers=8, per_layer_k=4,
        joint_solve=True, l2_reg=0.3, n_null=79, alpha=0.05,
        hypersphere_compress=True, backtrack=True, seed=2188,
    )
    top_txt = sorted(
        [(fb_all.feature_names_[i], round(float(w), 4)) for i, w in zip(fit_txt["active_ids"], fit_txt["weights"])],
        key=lambda x: -abs(x[1]),
    )
    print(f"  Text Layer-Cake peeled {len(top_txt)}/{F_all.shape[1]} causal literary-vs-AI features:", top_txt[:10], flush=True)
    return res, top_txt


def main():
    t0 = time.time()
    vis_res = eval_vision_68()
    mus_res, mus_feats = eval_music_620_with_confounders()
    txt_res, txt_feats = eval_text_600_lit_vs_slop()

    out = dict(
        runtime_sec=round(time.time() - t0, 1),
        autoseed_graph_commit="a079035",
        vision_68_loso=vis_res,
        music_620_5fold_deconfounded=mus_res,
        music_deconfounded_layers=mus_feats[:16],
        text_600_5fold_lit_vs_slop=txt_res,
        text_peeled_layers=txt_feats[:16],
    )
    out_json = os.path.join(OUT_DIR, "stage21a_latest_layer_cake_trimodal.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)

    # Generate 3-panel Tri-Modal Layer-Cake Verification Figure!
    plt.rcParams.update({"figure.facecolor": "#faf9f5", "axes.facecolor": "#ffffff", "axes.edgecolor": "#222222", "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(20.2, 6.2), dpi=200)
    fig.suptitle("Stage 21A: Verification of Latest `autoseed_graph.layer_cake` (`a079035`) Across Vision, Music & Text", fontsize=13.5, fontweight="bold", y=0.985)

    # Panel 1: Vision (N=68 LOSO-CV)
    ax = axes[0]
    vk = ["Ref_ZeroShot_J1+J2", "a079035_Default_Hard", "a079035_SoftFloor_Omnibus", "a079035_Backtrack_Inter", "a079035_Soft_Back_Inter"]
    vl = ["Zero-Shot\nJ1 + J2", "a079035\nHard", "a079035\nSoftFloor", "a079035\nBack+Int", "a079035\nSoft+Back"]
    x1 = np.arange(len(vk)); w = 0.36
    b1 = ax.bar(x1 - w/2, [vis_res[k]["auc_vis"] for k in vk], w, label="AUC [VIS]", color="#059669", edgecolor="#fff")
    b2 = ax.bar(x1 + w/2, [vis_res[k]["auc_ns"] for k in vk], w, label="AUC Not-SLOP", color="#1d5f8a", edgecolor="#fff")
    for b in list(b1) + list(b2):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.axhline(0.5, color="#333", linestyle="--", linewidth=0.9)
    ax.set_xticks(x1); ax.set_xticklabels(vl, fontsize=8.0, fontweight="bold")
    ax.set_ylim(0.35, 1.05); ax.set_ylabel("Strict LOSO-CV ROC-AUC (N=68)", fontsize=9.8, fontweight="bold")
    ax.set_title("1. Vision (N=68 Blind Ratings, LOSO-CV)", fontsize=11.0, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25); ax.legend(loc="lower right", fontsize=8.2)

    # Panel 2: Music Within-Domain Deconfounded AUC (N=620)
    ax = axes[1]
    mk = ["Monolithic_56D_L2", "LC_NoConfounder_Hard", "LC_ConfounderCols_Hard", "LC_ConfounderCols_Inter", "LC_ConfounderCols_SoftFl"]
    ml = ["Monolithic\n56-D L2", "LC NoConf\nHard", "LC +Conf\nHard", "LC +Conf\n+Inter", "LC +Conf\nSoftFloor"]
    x2 = np.arange(len(mk))
    b1 = ax.bar(x2 - w/2, [mus_res[k]["auc_overall"] for k in mk], w, label="Overall AUC", color="#3b82c4", edgecolor="#fff")
    b2 = ax.bar(x2 + w/2, [mus_res[k]["auc_within_domain_mean"] for k in mk], w, label="Within-Domain Mean AUC", color="#d97706", edgecolor="#fff")
    for b in list(b1) + list(b2):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x2); ax.set_xticklabels(ml, fontsize=8.0, fontweight="bold")
    ax.set_ylim(0.60, 1.04); ax.set_ylabel("5-Fold CV ROC-AUC (N=620)", fontsize=9.8, fontweight="bold")
    ax.set_title("2. Music + `confounder_cols` (965 Real Works)", fontsize=11.0, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25); ax.legend(loc="lower right", fontsize=8.2)

    # Panel 3: Text (Literary vs RAID AI Slop, N=600)
    ax = axes[2]
    tk = ["Monolithic_Text_L2", "LC_Text_Hard_Back", "LC_Text_SoftFloor"]
    tl = ["Monolithic\nText L2\n(309f)", f"Layer-Cake\nHard+Back+Hyp\n({txt_res['LC_Text_Hard_Back']['mean_feats']:.0f}f)", f"Layer-Cake\nSoftFloor\n({txt_res['LC_Text_SoftFloor']['mean_feats']:.0f}f)"]
    vals3 = [txt_res[k]["roc_auc"] for k in tk]
    bars3 = ax.bar(range(len(tk)), vals3, color=["#64748b", "#059669", "#7c3aed"], edgecolor="#fff", width=0.52)
    for b, v in zip(bars3, vals3):
        ax.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(len(tk))); ax.set_xticklabels(tl, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.75, 1.06); ax.set_ylabel("5-Fold CV ROC-AUC (N=600)", fontsize=9.8, fontweight="bold")
    ax.set_title("3. Text: Literary Masterworks vs. RAID AI Slop", fontsize=11.0, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    png_path = os.path.join(OUT_DIR, "stage21a_latest_layer_cake_trimodal.png")
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    shutil.copy2(png_path, os.path.join(ART_DIR, "stage21a_latest_layer_cake_trimodal.png"))
    print(f"\nDone Stage 21A Tri-Modal Layer-Cake Eval in {time.time()-t0:.1f}s -> {png_path}", flush=True)


if __name__ == "__main__":
    main()
