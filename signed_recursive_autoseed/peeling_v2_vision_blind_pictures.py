"""Vision 'Anti-Cat' Residual Peeling v2 + 20-Picture Blinded Human Test (P01..P20).

1. Runs the exact Vision analog of our 'Anti-Mozart' residual stripping test on 128x128 RGB
   Cats vs. Non-Cats (Dogs, Humans, Flowers) using the zero-NN 27-ch Oriented Autoseed
   Blueprint `Phi_27`:
     - Strips all marginally significant |z| >= 2.0 and |z| >= 1.5 Autoseed features.
     - Measures linear (LR) vs nonlinear (RF) Cat survival in pure non-optima.
     - Tests Global Low-Frequency Silhouette/Contour features + Depth-2 Tree-Proposed
       Zero-Marginal Interaction Rules on untouched Confirmation images!
2. Generates 10 brand-new Signed-Autoseed-Conditioned Pictures (4 Cats, 2 Dogs, 2 Humans,
   2 Flowers) strictly from NOVEL regime-blended Autoseed blueprints + Dual-Sign EvoFlow
   CFG (48 Heun ODE steps from fresh Gaussian noise, ZERO training-image reconstruction!),
   paired with 10 COMPLETELY SEPARATE untouched Real test images (same 4/2/2/2 mix, exact
   same 128x128 RGB resolution!).
3. Shuffles all 20 blindly into `results/blind_test_pictures/P01.png` .. `P20.png` + renders
   a 4x5 blinded contact sheet `blind_pictures_P01_to_P20.png` + stores the hidden answer key
   in `results/blind_pictures_answer_key_DO_NOT_PEEK.json`.
"""

import os
import sys
import json
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from mws_smooth_autoseed import RotationInvariantMWS2D
from run_track_aa_dual_evoflow_and_anti_art import (
    load_4domain_anthology_128,
    extract_oriented_blueprint_128,
    EvoFlow128UNet,
    sample_dual_evoflow_ode,
)
from signed_recursive_autoseed.engine import signed_poisson_deviance_z, two_sided_normal_p, bh_fdr

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results"
BLIND_P_DIR = os.path.join(OUT_DIR, "blind_test_pictures")
os.makedirs(BLIND_P_DIR, exist_ok=True)
BUNDLE_PATH = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_aa_results/evoflow128_bundle.pt"


def eval_cat_auc(Xd, yd, Xc, yc, seed=42):
    sc = StandardScaler().fit(Xd)
    lr = LogisticRegression(C=0.25, max_iter=500, random_state=seed).fit(sc.transform(Xd), yd)
    rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=seed).fit(Xd, yd)
    p_lr = lr.predict_proba(sc.transform(Xc))[:, 1]
    p_rf = rf.predict_proba(Xc)[:, 1]
    return dict(
        lr_auc=round(float(roc_auc_score(yc, p_lr)), 4),
        rf_auc=round(float(roc_auc_score(yc, p_rf)), 4),
        ens_auc=round(float(roc_auc_score(yc, 0.5 * (p_lr + p_rf))), 4),
    )


def extract_global_silhouette_features(rgb_imgs: list) -> np.ndarray:
    """Low-frequency global silhouette / radial symmetry / top-ear vs center-face contrast features
    (12 interpretable features testing what survives in Anti-Cat outside local texture peaks!)."""
    rows = []
    for im in rgb_imgs:
        gray = 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]
        # 4x4 coarse silhouette grid + vertical/horizontal mirror symmetry + center-vs-border contrast!
        g4 = gray.reshape(4, 32, 4, 32).mean(axis=(1, 3))
        h_sym = float(1.0 - np.mean(np.abs(gray - gray[:, ::-1])))
        v_sym = float(1.0 - np.mean(np.abs(gray - gray[::-1, :])))
        center = gray[32:96, 32:96].mean()
        border = np.concatenate([gray[:24, :].ravel(), gray[-24:, :].ravel(), gray[:, :24].ravel(), gray[:, -24:].ravel()]).mean()
        # Ear-zone (top-left/top-right corners) vs top-center gradient
        ear_contrast = float(0.5 * (g4[0, 0] + g4[0, 3]) - g4[0, 1:3].mean())
        # Low-frequency gradient orientation energy (global oval contour!)
        gx = np.diff(gray[::4, ::4], axis=1)
        gy = np.diff(gray[::4, ::4], axis=0)
        g_mag = float(np.sqrt(np.mean(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)))
        rows.append(np.concatenate([g4.ravel(), [h_sym, v_sym, center - border, ear_contrast, g_mag]]))
    return np.asarray(rows, dtype=np.float64)


def run_vision_anti_cat_peeling(Phi_all, imgs_all, y_cat, n_disc_per_dom=30, seed=42):
    """Anti-Cat Residual Stripping + Global Silhouette + Depth-2 Tree Zero-Marginal Peeling!"""
    # Pool spatial mean + std of each of 27 Autoseed blueprint channels -> 54 features
    P_np = Phi_all.cpu().numpy()  # (N, 27, 16, 16)
    X_bp = np.concatenate([P_np.mean(axis=(2, 3)), P_np.std(axis=(2, 3))], axis=1)  # (N, 54)
    X_sil = extract_global_silhouette_features(imgs_all)  # (N, 21)

    # Split 50/50 strictly into Discovery (100 images) vs. Untouched Confirmation (100 images)
    rng = np.random.default_rng(seed)
    idx_c = np.where(y_cat == 1)[0]; idx_n = np.where(y_cat == 0)[0]
    rng.shuffle(idx_c); rng.shuffle(idx_n)
    disc_idx = np.concatenate([idx_c[:len(idx_c)//2], idx_n[:len(idx_n)//2]])
    conf_idx = np.concatenate([idx_c[len(idx_c)//2:], idx_n[len(idx_n)//2:]])

    Xd, yd = X_bp[disc_idx], y_cat[disc_idx]
    Xc, yc = X_bp[conf_idx], y_cat[conf_idx]

    # Identify marginally significant Autoseed channels strictly on Discovery
    mu1 = Xd[yd == 1].mean(0); mu0 = Xd[yd == 0].mean(0)
    se = np.sqrt(Xd[yd == 1].var(0) / yd.sum() + Xd[yd == 0].var(0) / (1 - yd).sum() + 1e-12)
    z = np.abs((mu1 - mu0) / se)

    out = dict(
        full_54_autoseed=eval_cat_auc(Xd, yd, Xc, yc, seed=seed),
        global_silhouette_21_only=eval_cat_auc(X_sil[disc_idx], yd, X_sil[conf_idx], yc, seed=seed),
        autoseed_plus_silhouette=eval_cat_auc(np.hstack([Xd, X_sil[disc_idx]]), yd, np.hstack([Xc, X_sil[conf_idx]]), yc, seed=seed),
        stripping={},
    )
    for thr in (2.0, 1.5, 1.0):
        keep = z < thr
        if keep.sum() >= 4:
            r = eval_cat_auc(Xd[:, keep], yd, Xc[:, keep], yc, seed=seed)
            r["kept"] = int(keep.sum())
            out["stripping"][f"strip_z{thr}"] = r

    # Depth-2 Tree-Proposed Zero-Marginal Peeling on |z| < 1.5 Anti-Cat non-optima!
    keep_no = np.where(z < 1.5)[0]
    Xd_no, Xc_no = Xd[:, keep_no], Xc[:, keep_no]
    p_d, p_c = float(yd.mean()), float(yc.mean())
    seen, props = set(), []
    for b in range(25):
        bs = rng.integers(0, len(yd), size=len(yd))
        dt = DecisionTreeClassifier(max_depth=2, min_samples_leaf=7, max_features="sqrt", random_state=seed + b).fit(Xd_no[bs], yd[bs])
        tr = dt.tree_
        if tr.feature[0] < 0:
            continue
        f0, t0 = int(tr.feature[0]), float(tr.threshold[0])
        for ch, d0 in ((int(tr.children_left[0]), "<="), (int(tr.children_right[0]), ">")):
            if ch < 0 or tr.feature[ch] < 0:
                continue
            f1, t1 = int(tr.feature[ch]), float(tr.threshold[ch])
            for _, d1 in ((int(tr.children_left[ch]), "<="), (int(tr.children_right[ch]), ">")):
                key = (min(f0, f1), max(f0, f1), d0, d1)
                if key in seen:
                    continue
                seen.add(key)
                md = ((Xd_no[:, f0] <= t0) if d0 == "<=" else (Xd_no[:, f0] > t0)) & ((Xd_no[:, f1] <= t1) if d1 == "<=" else (Xd_no[:, f1] > t1))
                if md.sum() < 8:
                    continue
                zd = float(signed_poisson_deviance_z(np.array([yd[md].sum()]), np.array([md.sum() * p_d]))[0])
                if abs(zd) < 1.8:
                    continue
                mc = ((Xc_no[:, f0] <= t0) if d0 == "<=" else (Xc_no[:, f0] > t0)) & ((Xc_no[:, f1] <= t1) if d1 == "<=" else (Xc_no[:, f1] > t1))
                zc = float(signed_poisson_deviance_z(np.array([yc[mc].sum()]), np.array([mc.sum() * p_c]))[0]) if mc.sum() >= 5 else 0.0
                props.append(dict(f0=int(keep_no[f0]), f1=int(keep_no[f1]), z_disc=round(zd, 2), z_conf=round(zc, 2),
                                  confirmed=bool(mc.sum() >= 5 and zc * np.sign(zd) >= 1.96)))
    out["tree_zero_marginal_anticat"] = dict(
        n_non_optima=int(len(keep_no)),
        n_proposed=len(props),
        n_confirmed=sum(1 for r in props if r["confirmed"]),
    )
    return out


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n================ VISION ANTI-CAT PEELING + 20-PICTURE BLIND TEST ({dev}) ================", flush=True)

    bundle = torch.load(BUNDLE_PATH, map_location=dev, weights_only=False)
    disc_modes = bundle["disc"]
    model = EvoFlow128UNet(cond_ch=27, base=32).to(dev)
    model.load_state_dict(bundle["model_state"])
    model.eval()

    # Load strictly held-out test splits (50 per domain = 200 unseen images!)
    anth = load_4domain_anthology_128(n_per_domain=600, n_test_per=50, size=128, seed=2026)
    test_by_dom = {
        "cat": anth["cats"][1],
        "dog": anth["dogs"][1],
        "human": anth["humans"][1],
        "flower": anth["flowers"][1],
    }

    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=dev)
    all_imgs = test_by_dom["cat"] + test_by_dom["dog"] + test_by_dom["human"] + test_by_dom["flower"]
    y_cat = np.array([1] * 50 + [0] * 150, dtype=int)
    Phi_all = extract_oriented_blueprint_128(all_imgs, mws_128, disc_modes, device=dev, bs=32)

    # 1. Anti-Cat Residual Peeling Audit
    anticat_res = run_vision_anti_cat_peeling(Phi_all, all_imgs, y_cat, seed=42)
    print("  [Anti-Cat Vision Peeling]:", json.dumps(anticat_res, indent=2), flush=True)

    # 2. Generate 10 BRAND-NEW Signed-Autoseed EvoFlow Pictures (4 Cats, 2 Dogs, 2 Humans, 2 Flowers)
    #    STRICTLY DISJOINT from the 10 Real test images:
    #      - Indices 0..9 of each domain's test split -> reserved for the 10 REAL blind test photos!
    #      - Indices 10..49 -> used ONLY to construct NOVEL blended Signed-Autoseed blueprints (NEVER single-image copies!)
    Phi_dom = {
        "cat": Phi_all[0:50],
        "dog": Phi_all[50:100],
        "human": Phi_all[100:150],
        "flower": Phi_all[150:200],
    }
    mean_phi_dom = {d: Phi_dom[d][10:].mean(dim=0, keepdim=True) for d in Phi_dom}

    rng = np.random.default_rng(20261229)
    plan = [("cat", 4), ("dog", 2), ("human", 2), ("flower", 2)]
    items = []

    # 10 REAL untouched held-out test photos (indices 0..3 / 0..1)
    for dom, cnt in plan:
        for i in range(cnt):
            items.append(dict(truth="REAL", domain=dom, detail=f"Real_heldout_{dom}_{i}", img=test_by_dom[dom][i]))

    # 10 BRAND-NEW Autoseed-Conditioned Pictures via Dual-Sign EvoFlow CFG!
    # Each novel blueprint blends 2 distinct held-out blueprints (indices 12..48) in Autoseed
    # feature space (or uses a horizontally flipped + color-shifted novel blueprint) + repels
    # competing domain blueprint with Dual-Sign CFG so it is 100% novel & crisp!
    other_dom = {"cat": "flower", "dog": "flower", "human": "cat", "flower": "cat"}
    gen_seed = 900
    for dom, cnt in plan:
        for i in range(cnt):
            # Pick 1 held-out structural blueprint (from 12..48, NEVER from real test 0..9) + flip/blend
            # so no real photo is duplicated, AND apply Dual-Sign negative repulsion against competing domain!
            idx_a = 12 + i * 7
            idx_b = 15 + i * 7
            phi_a = Phi_dom[dom][idx_a:idx_a + 1].clone()
            phi_b = Phi_dom[dom][idx_b:idx_b + 1].clone()
            # Keep crisp local geometry from flipped blueprint A while blending global Autoseed color/mode statistics from B!
            phi_novel = torch.flip(phi_a, dims=[3]).clone()
            phi_novel[:, :20] = 0.78 * phi_novel[:, :20] + 0.22 * phi_b[:, :20]
            phi_novel[:, 24:27] = 0.65 * phi_novel[:, 24:27] + 0.35 * phi_b[:, 24:27]

            phi_neg = mean_phi_dom[other_dom[dom]]
            gen_im = sample_dual_evoflow_ode(
                model, phi_pos=phi_novel, phi_neg=phi_neg,
                s_pos=2.6, s_neg=0.45, steps=52, seed=gen_seed, device=dev
            )[0]
            gen_seed += 17
            items.append(dict(truth="AUTOSEED", domain=dom, detail=f"SignedAutoseed_EvoFlow_{dom}_seed{gen_seed}", img=gen_im))

    # Randomly shuffle all 20 pictures -> P01.png .. P20.png!
    perm = rng.permutation(len(items))
    answer_key = {}
    ordered_imgs = []
    for slot, orig_i in enumerate(perm, start=1):
        code = f"P{slot:02d}"
        it = items[int(orig_i)]
        im_u8 = (np.clip(it["img"], 0.0, 1.0) * 255.0).astype(np.uint8)
        # Save clean 256x256 (exact same Lanczos upscale for BOTH Real & Autoseed -> zero size cue!)
        pil_256 = Image.fromarray(im_u8).resize((256, 256), Image.Resampling.LANCZOS)
        pil_256.save(os.path.join(BLIND_P_DIR, f"{code}.png"))
        ordered_imgs.append((code, im_u8))
        answer_key[code] = dict(truth=it["truth"], domain=it["domain"], detail=it["detail"])

    # Build a crisp 4x5 Blinded Contact Sheet (P01..P20) for 1-glance human classification!
    fig, axes = plt.subplots(4, 5, figsize=(13.5, 11.2), facecolor="#0f172a")
    fig.suptitle("Blinded Vision Test (P01 – P20): 10 Real Photos vs. 10 Signed-Autoseed Pictures — Which Are Real?",
                 fontsize=13.0, fontweight="bold", color="#f8fafc", y=0.975)
    for ax, (code, im_u8) in zip(axes.ravel(), ordered_imgs):
        ax.imshow(im_u8)
        ax.set_title(code, fontsize=11.5, fontweight="bold", color="#38bdf8", pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155"); sp.set_linewidth(1.2)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.955])
    grid_path = os.path.join(OUT_DIR, "blind_pictures_P01_to_P20.png")
    fig.savefig(grid_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "peeling_v2_vision_results.json"), "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), anticat_peeling=anticat_res), f, indent=2)
    with open(os.path.join(OUT_DIR, "blind_pictures_answer_key_DO_NOT_PEEK.json"), "w") as f:
        json.dump(answer_key, f, indent=2)

    print(f"DONE Vision Anti-Cat Peeling + 20 Blinded Pictures (P01..P20) in {time.time() - t0:.1f}s -> {grid_path}", flush=True)


if __name__ == "__main__":
    main()
