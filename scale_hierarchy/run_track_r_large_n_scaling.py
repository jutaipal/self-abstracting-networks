r"""Track R — Larger-N Zero-Homology Scaling Benchmark (Up to N_train = 2,400 Oxford-IIIT Pets!):
Tests how `CNN-Std` (241,089 sup), `CNN-Compact` (22,501 sup), `RI-MWS Raw` (85 sup / 85 total),
`MM-MWS-AS MDL` (17 sup / 380 unsup / 397 total), and `Gray-Box Helper` (`CNN-Std + MWS Gate`)
scale across a 24x range of training data (`N_train in {100, 300, 700, 1200, 2400}`), evaluated on
ALL 795 completely unseen-breed locked test images (399 unseen cats incl. ~100 hairless Sphynx +
396 unseen dogs):
  - Does `CNN-Std` pull further ahead on clean unseen breeds at N=2,400?
  - Does `Gray-Box Helper (CNN + MWS)` STILL provide orthogonal additive gain at N=2,400?
  - Does `MM-MWS-AS MDL` still slash catastrophic errors on unseen breeds, hairless Sphynx,
    90-deg rotation, and PGD attacks even when `CNN-Std` has 5x more training data than Track L?
"""
import io
import json
import math
import os
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mws_smooth_autoseed import RotationInvariantMWS2D, extract_embedding_mode_features
from run_track_d_sim2_robustness import SmallPetCNN, predict_cnn, craft_pgd_attacks, apply_fog, apply_rotation
from run_track_e_vision_asa import CompactPetCNN, fit_tuned_whitebox, mdl_prune_features
from run_track_k_multimode_mws_and_prints import discover_multimode_shoulder_autoseed
from run_track_l_san_benchmark import full_san_metrics

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_r_results"
os.makedirs(OUT_DIR, exist_ok=True)

UNSEEN_CATS = {"sphynx", "siamese", "bengal", "persian"}
UNSEEN_DOGS = {"pug", "beagle", "newfoundland", "great_pyrenees"}


def load_full_zero_homology_oxford(size=128, seed=2026):
    tbl = pq.read_table(PET_PARQUET, columns=["image", "image_id", "label_cat_dog"])
    ids = tbl["image_id"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    img_col = tbl["image"].to_pylist()

    def breed_of(iid):
        return "_".join(iid.lower().split("_")[:-1])

    def decode(idx):
        b = img_col[idx]["bytes"] if isinstance(img_col[idx], dict) else img_col[idx]
        im = Image.open(io.BytesIO(b)).convert("L").resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

    seen_c, seen_d, uns_c, uns_d = [], [], [], []
    for i, (iid, d) in enumerate(zip(ids, is_dog)):
        br = breed_of(iid)
        if d == 0:
            (uns_c if br in UNSEEN_CATS else seen_c).append((i, br))
        else:
            (uns_d if br in UNSEEN_DOGS else seen_d).append((i, br))

    rng = np.random.default_rng(seed)
    rng.shuffle(seen_c); rng.shuffle(seen_d)
    rng.shuffle(uns_c); rng.shuffle(uns_d)

    # Reserve clean Val (100 cat + 185 dog = 285) and Homologous Test (89 cat + 111 dog = 200) -> 2,400 Seen Train!
    val_pairs = seen_c[:100] + seen_d[:185]
    hom_pairs = seen_c[100:189] + seen_d[185:296]
    tr_c_pairs = seen_c[189:]   # 600 seen cats!
    tr_d_pairs = seen_d[296:]   # 1,800 seen dogs! -> 2,400 total seen train!

    def build_split(c_list, d_list):
        xs = [decode(i) for i, _ in c_list] + [decode(i) for i, _ in d_list]
        ys = np.array([1] * len(c_list) + [0] * len(d_list), dtype=np.int64)
        brs = [b for _, b in c_list] + [b for _, b in d_list]
        return xs, ys, brs

    X_tr_c = [decode(i) for i, _ in tr_c_pairs]
    X_tr_d = [decode(i) for i, _ in tr_d_pairs]
    X_va, y_va, _ = build_split(seen_c[:100], seen_d[:185])
    X_hm, y_hm, _ = build_split(seen_c[100:189], seen_d[185:296])
    X_un, y_un, br_un = build_split(uns_c, uns_d)
    return X_tr_c, X_tr_d, X_va, y_va, X_hm, y_hm, X_un, y_un, br_un


def train_cnn_weighted(model_cls, X_tr, y_tr, X_va, y_va, epochs=40, bs=48, lr=1.2e-3, device="cuda", seed=42):
    """Class-balanced BCEWithLogitsLoss so unbalanced N=2,400 (600 cat + 1800 dog) trains without prior collapse!"""
    torch.manual_seed(seed); np.random.seed(seed)
    m = model_cls().to(device)
    n_pos = max(int(y_tr.sum()), 1)
    n_neg = max(int(len(y_tr) - n_pos), 1)
    pos_w = torch.tensor([n_neg / float(n_pos)], device=device)

    Xt = torch.from_numpy(np.stack(X_tr)[:, None, :, :]).float().to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    Xv = torch.from_numpy(np.stack(X_va)[:, None, :, :]).float().to(device)
    yv = torch.from_numpy(y_va.astype(np.float32)).to(device)

    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_vl, best_st = 999.0, None
    n = Xt.shape[0]
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            xb, yb = Xt[perm[i:i + bs]], yt[perm[i:i + bs]]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(m(xb), yb, pos_weight=pos_w).backward()
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            vl = float(F.binary_cross_entropy_with_logits(m(Xv), yv, pos_weight=pos_w).item())
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    m.eval()
    return m


def fit_balanced_linear(X_tr, y_tr, X_va, y_va, Cs=(0.01, 0.03, 0.08, 0.2, 0.5, 1.0)):
    sc = StandardScaler().fit(X_tr)
    Ztr, Zva = sc.transform(X_tr), sc.transform(X_va)
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(Ztr, y_tr)
        pv = clf.predict_proba(Zva)[:, 1]
        nl = float(log_loss(y_va, np.clip(pv, 1e-6, 1 - 1e-6)))
        if best is None or nl < best["val_nll"]:
            best = dict(clf=clf, sc=sc, C=C, val_nll=nl, lt_val=clf.decision_function(Zva))
    return best


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK R: LARGER-N ZERO-HOMOLOGY SCALING BENCHMARK (N = 100 .. 2,400) ================", flush=True)

    X_tr_c, X_tr_d, X_va, y_va, X_hm, y_hm, X_un, y_un, br_un = load_full_zero_homology_oxford(size=128, seed=2026)
    print(f"  Full Zero-Homology Split: TrainPool=({len(X_tr_c)} cats + {len(X_tr_d)} dogs = {len(X_tr_c)+len(X_tr_d)}) | "
          f"Val={len(X_va)} | HomolTest={len(X_hm)} | UnseenBreedTest={len(X_un)} (incl. {sum(b=='sphynx' for b in br_un)} Sphynx!)", flush=True)

    mws = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)

    # Discover unsupervised MM-MWS-AS excess modes once on 240 unlabelled seen-breed training cats (strictly train-only!)
    t_d0 = time.time()
    disc = discover_multimode_shoulder_autoseed(X_tr_c[:240], mws, n_null_reps=49, alpha=0.02, device=device, seed=42)
    t_disc = time.time() - t_d0
    print(f"  [MM-MWS-AS Unsupervised Discovery] {disc['n_modes']} modes ({disc['n_modes']*27 + 56} unsup params) [{t_disc:.1f}s]", flush=True)

    # Pre-extract MWS features for all splits cleanly (0 NN!)
    _, F_tr_c_a, F_tr_c_r = extract_embedding_mode_features(X_tr_c, mws, disc, device=device)
    _, F_tr_d_a, F_tr_d_r = extract_embedding_mode_features(X_tr_d, mws, disc, device=device)
    _, F_va_a, F_va_r     = extract_embedding_mode_features(X_va,   mws, disc, device=device)
    _, F_hm_a, F_hm_r     = extract_embedding_mode_features(X_hm,   mws, disc, device=device)
    _, F_un_a, F_un_r     = extract_embedding_mode_features(X_un,   mws, disc, device=device)

    # Scaling ladder: N_train = 100 (50/50), 300 (150/150), 700 (350/350), 1200 (600/600), 2400 (600/1800 full!)
    ladder = [(100, 50, 50), (300, 150, 150), (700, 350, 350), (1200, 600, 600), (2400, 600, 1800)]
    scaling = {}
    full_models = {}

    for N_tot, nc, nd in ladder:
        print(f"\n--- Scaling Point N_train = {N_tot} ({nc} cats + {nd} dogs) ---", flush=True)
        seeds = (42, 101) if N_tot < 2400 else (42, 101)
        res_s = {k: [] for k in ("cnn_std", "cnn_cmp", "mws_raw", "mws_mdl", "helper")}

        for sd in seeds:
            rng = np.random.default_rng(sd)
            ic = rng.choice(len(X_tr_c), size=nc, replace=False) if nc < len(X_tr_c) else np.arange(len(X_tr_c))
            idg = rng.choice(len(X_tr_d), size=nd, replace=False) if nd < len(X_tr_d) else np.arange(len(X_tr_d))
            Xn = [X_tr_c[i] for i in ic] + [X_tr_d[i] for i in idg]
            yn = np.array([1] * nc + [0] * nd, dtype=np.int64)
            Fan = np.vstack([F_tr_c_a[ic], F_tr_d_a[idg]])
            Frn = np.vstack([F_tr_c_r[ic], F_tr_d_r[idg]])

            c_std = train_cnn_weighted(SmallPetCNN, Xn, yn, X_va, y_va, epochs=38, device=device, seed=sd)
            c_cmp = train_cnn_weighted(CompactPetCNN, Xn, yn, X_va, y_va, epochs=38, device=device, seed=sd)
            f_raw = fit_balanced_linear(Frn, yn, F_va_r, y_va)
            sel_m, _, _ = mdl_prune_features(Fan, yn, F_va_a, y_va)
            f_mdl = fit_balanced_linear(Fan[:, sel_m], yn, F_va_a[:, sel_m], y_va)

            # Tune Gray-Box Helper blend weight strictly on Val NLL!
            pv_std = predict_cnn(c_std, device, X_va)
            lt_cv = np.log(np.clip(pv_std, 1e-6, 1 - 1e-6) / np.clip(1 - pv_std, 1e-6, 1 - 1e-6))
            best_w, best_nl = 0.65, 999.0
            for wc in np.linspace(0.25, 0.90, 14):
                ph = 1.0 / (1.0 + np.exp(-np.clip(wc * lt_cv + (1 - wc) * f_raw["lt_val"], -20, 20)))
                nl = float(log_loss(y_va, np.clip(ph, 1e-6, 1 - 1e-6)))
                if nl < best_nl:
                    best_nl, best_w = nl, float(wc)

            # Evaluate on ALL 795 Unseen-Breed Locked Test Images!
            p_std = predict_cnn(c_std, device, X_un)
            p_cmp = predict_cnn(c_cmp, device, X_un)
            lt_r = f_raw["clf"].decision_function(f_raw["sc"].transform(F_un_r))
            lt_m = f_mdl["clf"].decision_function(f_mdl["sc"].transform(F_un_a[:, sel_m]))
            p_r = 1.0 / (1.0 + np.exp(-np.clip(lt_r, -20, 20)))
            p_m = 1.0 / (1.0 + np.exp(-np.clip(lt_m, -20, 20)))
            lt_c = np.log(np.clip(p_std, 1e-6, 1 - 1e-6) / np.clip(1 - p_std, 1e-6, 1 - 1e-6))
            p_h = 1.0 / (1.0 + np.exp(-np.clip(best_w * lt_c + (1 - best_w) * lt_r, -20, 20)))

            for k, pr in [("cnn_std", p_std), ("cnn_cmp", p_cmp), ("mws_raw", p_r), ("mws_mdl", p_m), ("helper", p_h)]:
                res_s[k].append(full_san_metrics(y_un, pr))

            if N_tot == 2400 and sd == 42:
                full_models = dict(c_std=c_std, c_cmp=c_cmp, f_raw=f_raw, f_mdl=f_mdl, sel_m=sel_m, best_w=best_w,
                                   tau_dis=float(np.quantile(np.abs(pv_std - (1.0 / (1.0 + np.exp(-np.clip(f_mdl["lt_val"], -20, 20))))), 0.90)))

        scaling[str(N_tot)] = {}
        for k in res_s:
            scaling[str(N_tot)][k] = dict(
                auc=[round(float(np.mean([d["auc"] for d in res_s[k]])), 4), round(float(np.std([d["auc"] for d in res_s[k]])), 4)],
                nll=[round(float(np.mean([d["nll"] for d in res_s[k]])), 4), round(float(np.std([d["nll"] for d in res_s[k]])), 4)],
                cat85=[round(float(np.mean([d["cat_err_85"] for d in res_s[k]])), 4), round(float(np.std([d["cat_err_85"] for d in res_s[k]])), 4)],
            )
        sN = scaling[str(N_tot)]
        print(f"  [N={N_tot:4d}] Unseen-Breed AUC (795 imgs): CNN-Std={sN['cnn_std']['auc'][0]:.3f} | CNN-Cmp={sN['cnn_cmp']['auc'][0]:.3f} | "
              f"MWS-Raw={sN['mws_raw']['auc'][0]:.3f} | MWS-MDL={sN['mws_mdl']['auc'][0]:.3f} | Helper={sN['helper']['auc'][0]:.3f}  ||  "
              f"Cat85: CNN={sN['cnn_std']['cat85'][0]*100:.1f}% vs MDL={sN['mws_mdl']['cat85'][0]*100:.1f}% vs Hlp={sN['helper']['cat85'][0]*100:.1f}%", flush=True)

    # Full Shift & Rare-Breed Audit at N_train = 2,400!
    print("\n--- N_train = 2,400 FULL SHIFT, SPHYNX & CATASTROPHIC ERROR AUDIT (795 Unseen-Breed Test) ---", flush=True)
    fm = full_models
    scorecard_2400 = {}
    tsv_rows = []

    def eval_2400(imgs, y_gt, tag):
        _, Xa, Xr = extract_embedding_mode_features(imgs, mws, disc, device=device)
        p_std = predict_cnn(fm["c_std"], device, imgs)
        p_cmp = predict_cnn(fm["c_cmp"], device, imgs)
        lt_r = fm["f_raw"]["clf"].decision_function(fm["f_raw"]["sc"].transform(Xr))
        lt_m = fm["f_mdl"]["clf"].decision_function(fm["f_mdl"]["sc"].transform(Xa[:, fm["sel_m"]]))
        p_r = 1.0 / (1.0 + np.exp(-np.clip(lt_r, -20, 20)))
        p_m = 1.0 / (1.0 + np.exp(-np.clip(lt_m, -20, 20)))
        lt_c = np.log(np.clip(p_std, 1e-6, 1 - 1e-6) / np.clip(1 - p_std, 1e-6, 1 - 1e-6))
        p_g = 1.0 / (1.0 + np.exp(-np.clip(fm["best_w"] * lt_c + (1 - fm["best_w"]) * lt_r, -20, 20)))
        p_h = np.where(np.abs(p_std - p_m) > fm["tau_dis"], p_m, p_g)

        out = {}
        for k, pr in [("cnn_std", p_std), ("cnn_cmp", p_cmp), ("mws_raw", p_r), ("mws_mdl", p_m), ("helper", p_h)]:
            out[k] = full_san_metrics(y_gt, pr)
            tsv_rows.append(dict(condition=tag, model=k, **out[k]))
        scorecard_2400[tag] = out
        print(f"  [{tag:18s}] AUC: CNN={out['cnn_std']['auc']:.3f} Raw={out['mws_raw']['auc']:.3f} MDL={out['mws_mdl']['auc']:.3f} Hlp={out['helper']['auc']:.3f} || "
              f"Cat85: CNN={out['cnn_std']['cat_err_85']*100:4.1f}% Raw={out['mws_raw']['cat_err_85']*100:4.1f}% MDL={out['mws_mdl']['cat_err_85']*100:4.1f}% Hlp={out['helper']['cat_err_85']*100:4.1f}%", flush=True)
        return p_std, p_cmp, p_r, p_m, p_h

    eval_2400(X_hm, y_hm, "Homologous_Clean")
    p_un_all = eval_2400(X_un, y_un, "UnseenBreed_Clean")

    sph_idx = [i for i, b in enumerate(br_un) if b == "sphynx"]
    sph_stats = {}
    for k, pr in zip(["cnn_std", "cnn_cmp", "mws_raw", "mws_mdl", "helper"], p_un_all):
        ps = pr[sph_idx]
        sph_stats[k] = dict(n=len(sph_idx), recall=round(float((ps >= 0.5).mean()), 3), cat_err_85=round(float((ps < 0.15).mean()), 3))
    print(f"  [Unseen Hairless Sphynx @ N=2400 (n={len(sph_idx)})] "
          + " | ".join(f"{k}: rec={v['recall']:.2f} cat85={v['cat_err_85']*100:.1f}%" for k, v in sph_stats.items()), flush=True)

    # Shift suite on 300-image stratified subset of Unseen-Breed Test (fast PGD + Fog + Rot!)
    sub_idx = list(range(0, 150)) + list(range(len(y_un) - 150, len(y_un)))
    X_sub = [X_un[i] for i in sub_idx]; y_sub = y_un[sub_idx]
    eval_2400(apply_fog(X_sub, 0.55, seed=156), y_sub, "Unseen_Fog_0.55")
    eval_2400(apply_rotation(X_sub, 90), y_sub, "Unseen_Rot_90")
    eval_2400(craft_pgd_attacks(fm["c_std"], device, X_sub, y_sub, eps=0.02, steps=10), y_sub, "Unseen_PGD_0.02")
    eval_2400(craft_pgd_attacks(fm["c_std"], device, X_sub, y_sub, eps=0.04, steps=10), y_sub, "Unseen_PGD_0.04")

    # Honest parameter accounting table
    n_sup_mdl = int(len(fm["sel_m"]) + 1)
    n_unsup_mdl = int(disc["n_modes"] * 27 + 56)
    param_table = dict(
        cnn_std=dict(sup=241089, unsup=0, total=241089),
        cnn_cmp=dict(sup=22501, unsup=0, total=22501),
        mws_raw=dict(sup=int(F_va_r.shape[1] + 1), unsup=0, total=int(F_va_r.shape[1] + 1)),
        mws_mdl=dict(sup=n_sup_mdl, unsup=n_unsup_mdl, total=n_sup_mdl + n_unsup_mdl),
    )

    tsv_p = os.path.join(OUT_DIR, "LARGE_N_SCALING_SCOREBOARD.tsv")
    cols = ["condition", "model", "auc", "acc", "nll", "tail95_nll", "brier", "ece", "cat_err_85", "cat_err_95"]
    with open(tsv_p, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in tsv_rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")

    summary = dict(
        elapsed_sec=round(time.time() - t0, 1),
        n_unseen_test=len(X_un),
        param_accounting=param_table,
        scaling=scaling,
        scorecard_2400=scorecard_2400,
        sphynx_2400=sph_stats,
    )
    with open(os.path.join(OUT_DIR, "track_r_large_n_scaling.json"), "w") as f:
        json.dump(summary, f, indent=2)

    make_track_r_figure(summary)


def make_track_r_figure(data):
    sc_l = data["scaling"]
    s24 = data["scorecard_2400"]
    sph = data["sphynx_2400"]
    pa = data["param_accounting"]

    fig = plt.figure(figsize=(15.6, 10.2), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track R: Larger-N Zero-Homology Scaling (N_train = 100 → 2,400) & Honest Parameter Accounting",
        fontsize=12.1, fontweight="bold", color="#0f172a", y=0.976,
    )
    fig.text(
        0.5, 0.946,
        f"Evaluated on ALL {data['n_unseen_test']} Unseen-Breed Test Images (incl. {sph['cnn_std']['n']} Hairless Sphynx) · Separating Supervised vs. Unsupervised Parameters",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    gs = fig.add_gridspec(2, 3, left=0.055, right=0.975, top=0.835, bottom=0.070, wspace=0.28, hspace=0.36)
    styles = [
        ("cnn_std", f"CNN-Std ({pa['cnn_std']['sup']:,} sup)", "#dc2626", "o", "-"),
        ("cnn_cmp", f"CNN-Cmp ({pa['cnn_cmp']['sup']:,} sup)", "#f97316", "v", "--"),
        ("mws_raw", f"RI-MWS Raw ({pa['mws_raw']['sup']} sup / {pa['mws_raw']['total']} tot)", "#0284c7", "^", "-"),
        ("mws_mdl", f"MM-MWS-AS ({pa['mws_mdl']['sup']} sup + {pa['mws_mdl']['unsup']} unsup)", "#1d4ed8", "s", "-."),
        ("helper",  "Helper (CNN + MWS Gate)", "#059669", "D", "-"),
    ]
    ns = [100, 300, 700, 1200, 2400]

    # Panel A: Unseen-Breed AUC Scaling Curve (N = 100 -> 2,400!)
    ax1 = fig.add_subplot(gs[0, 0])
    for k, lbl, col, mk, ls in styles:
        ys = [sc_l[str(n)][k]["auc"][0] for n in ns]
        es = [sc_l[str(n)][k]["auc"][1] for n in ns]
        ax1.errorbar(ns, ys, yerr=es, marker=mk, color=col, ls=ls, lw=2.0, capsize=3, markersize=5.2, label=lbl)
    ax1.set_xscale("log"); ax1.set_xticks(ns); ax1.set_xticklabels([str(n) for n in ns], fontsize=7.8)
    ax1.set_xlabel("Training Examples (N_train, log scale)", fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("Unseen-Breed ROC-AUC (795 imgs)", fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0.55, 0.96); ax1.set_title("A. Unseen-Breed Scaling (N=100 → 2,400)", fontsize=9.0, fontweight="bold", pad=6)
    ax1.grid(True, ls="--", alpha=0.3); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: Unseen-Breed Catastrophic Error Scaling Curve (N = 100 -> 2,400!)
    ax2 = fig.add_subplot(gs[0, 1])
    for k, lbl, col, mk, ls in styles:
        ys = [sc_l[str(n)][k]["cat85"][0] * 100.0 for n in ns]
        ax2.plot(ns, ys, marker=mk, color=col, ls=ls, lw=2.0, markersize=5.2, label=lbl)
    ax2.set_xscale("log"); ax2.set_xticks(ns); ax2.set_xticklabels([str(n) for n in ns], fontsize=7.8)
    ax2.set_xlabel("Training Examples (N_train, log scale)", fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Catastrophic Error % (|y-p|>0.85, ↓ safer)", fontsize=8.0, fontweight="bold")
    ax2.set_title("B. Clean Unseen-Breed Catastrophic Errors", fontsize=9.0, fontweight="bold", pad=6)
    ax2.grid(True, ls="--", alpha=0.3); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Panel C: Unseen Hairless Sphynx Recall & CatErr at N = 2,400!
    ax3 = fig.add_subplot(gs[0, 2])
    ms5 = ["cnn_std", "cnn_cmp", "mws_raw", "mws_mdl", "helper"]
    lbl5 = ["CNN-Std", "CNN-Cmp", "MWS-Raw", "MWS-MDL", "Helper"]
    col5 = ["#dc2626", "#f97316", "#0284c7", "#1d4ed8", "#059669"]
    recs = [sph[k]["recall"] * 100.0 for k in ms5]
    cats = [sph[k]["cat_err_85"] * 100.0 for k in ms5]
    x3 = np.arange(5)
    b1 = ax3.bar(x3 - 0.18, recs, 0.34, color=col5, edgecolor="#0f172a", lw=0.55)
    b2 = ax3.bar(x3 + 0.18, cats, 0.34, color="#94a3b8", edgecolor="#0f172a", lw=0.55, hatch="//")
    for b in b1:
        ax3.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for b in b2:
        ax3.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=6.8, color="#334155")
    from matplotlib.patches import Patch
    ax3.legend(handles=[Patch(facecolor="#475569", edgecolor="#0f172a", label="Solid: Sphynx Recall % (↑)"),
                        Patch(facecolor="#94a3b8", edgecolor="#0f172a", hatch="//", label="Hatched: CatErr85 % (↓)")],
               loc="upper right", fontsize=6.7, frameon=True)
    ax3.set_xticks(x3); ax3.set_xticklabels(lbl5, fontsize=7.4); ax3.set_ylim(0, 118)
    ax3.set_ylabel("Percentage (%)", fontsize=8.0, fontweight="bold")
    ax3.set_title(f"C. Hairless Sphynx @ N=2,400 (n={sph['cnn_std']['n']})", fontsize=9.0, fontweight="bold", pad=6)
    ax3.grid(axis="y", ls="--", alpha=0.3); ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    # Panel D: N=2,400 Shift AUC across Conditions
    ax4 = fig.add_subplot(gs[1, 0])
    conds = ["Homol.\nClean", "Unseen\nClean", "Unseen\nFog 0.55", "Unseen\nRot 90°", "Unseen\nPGD 0.02"]
    ckeys = ["Homologous_Clean", "UnseenBreed_Clean", "Unseen_Fog_0.55", "Unseen_Rot_90", "Unseen_PGD_0.02"]
    x4 = np.arange(len(conds)); w4 = 0.16
    for si, (k, _, col, _, _) in enumerate(styles):
        vs = [s24[ck][k]["auc"] for ck in ckeys]
        ax4.bar(x4 + (si - 2.0) * w4, vs, w4, color=col, edgecolor="#0f172a", lw=0.45)
    ax4.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax4.set_xticks(x4); ax4.set_xticklabels(conds, fontsize=7.3); ax4.set_ylim(0, 1.08)
    ax4.set_ylabel("ROC-AUC @ N=2,400 (↑)", fontsize=8.0, fontweight="bold")
    ax4.set_title("D. N=2,400 Generalisation & Shift AUC", fontsize=9.0, fontweight="bold", pad=6)
    ax4.grid(axis="y", ls="--", alpha=0.3); ax4.spines["top"].set_visible(False); ax4.spines["right"].set_visible(False)

    # Panel E: N=2,400 Catastrophic Error across Conditions
    ax5 = fig.add_subplot(gs[1, 1])
    for si, (k, _, col, _, _) in enumerate(styles):
        vs = [s24[ck][k]["cat_err_85"] * 100.0 for ck in ckeys]
        ax5.bar(x4 + (si - 2.0) * w4, vs, w4, color=col, edgecolor="#0f172a", lw=0.45)
    ax5.set_xticks(x4); ax5.set_xticklabels(conds, fontsize=7.3); ax5.set_ylim(0, 108)
    ax5.set_ylabel("Catastrophic Error % @ N=2,400 (↓)", fontsize=8.0, fontweight="bold")
    ax5.set_title("E. N=2,400 Catastrophic Error Rate", fontsize=9.0, fontweight="bold", pad=6)
    ax5.grid(axis="y", ls="--", alpha=0.3); ax5.spines["top"].set_visible(False); ax5.spines["right"].set_visible(False)

    # Panel F: Honest Parameter Budget (Log Scale: Supervised vs Unsupervised!)
    ax6 = fig.add_subplot(gs[1, 2])
    ms4 = ["cnn_std", "cnn_cmp", "mws_mdl", "mws_raw"]
    lbl4 = ["CNN-Std", "CNN-Cmp", "MM-MWS-AS", "RI-MWS Raw"]
    sups = [pa[k]["sup"] for k in ms4]
    tots = [pa[k]["total"] for k in ms4]
    x6 = np.arange(4)
    b_t = ax6.bar(x6 - 0.18, tots, 0.34, color="#94a3b8", edgecolor="#0f172a", lw=0.55, label="Total data-derived params")
    b_s = ax6.bar(x6 + 0.18, sups, 0.34, color=["#dc2626", "#f97316", "#1d4ed8", "#0284c7"], edgecolor="#0f172a", lw=0.55, label="Supervised (label) params")
    ax6.set_yscale("log"); ax6.set_ylim(5, 1.2e6)
    def fmt_k(v):
        return f"{v/1000:.1f}k" if v >= 1000 else str(int(v))

    for b in b_t:
        ax6.text(b.get_x() + b.get_width()/2, b.get_height() * 1.24, fmt_k(b.get_height()), ha="center", va="bottom", fontsize=6.7, color="#334155")
    for b in b_s:
        ax6.text(b.get_x() + b.get_width()/2, b.get_height() * 1.24, fmt_k(b.get_height()), ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax6.set_xticks(x6); ax6.set_xticklabels(lbl4, fontsize=7.5)
    ax6.set_ylabel("Parameter Count (log scale)", fontsize=8.0, fontweight="bold")
    ax6.set_title("F. Honest Parameter Accounting (Sup vs. Total)", fontsize=9.0, fontweight="bold", pad=6)
    ax6.legend(loc="upper right", fontsize=6.8, frameon=True)
    ax6.grid(axis="y", ls="--", alpha=0.3); ax6.spines["top"].set_visible(False); ax6.spines["right"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 0.916), ncol=5, fontsize=7.7, frameon=True, framealpha=0.96)

    pdf_p = os.path.join(OUT_DIR, "track_r_large_n_scaling.pdf")
    png_p = os.path.join(OUT_DIR, "track_r_large_n_scaling.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
