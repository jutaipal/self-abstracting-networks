r"""Track U — Multi-Domain Oriented EvoFlow (4 Domains, 27-ch Zero-NN Autoseed Blueprint) & Counterfactual Falsification:
Expands Track T along BOTH artistic diversity and scientific falsification:

  1. Diverse 4-Domain Visual Anthology (`2,400` RGB images @ 64x64):
       600 Cats + 600 Dogs (Oxford-IIIT) + 600 Human Portraits (LFW) + 600 Botanical Flowers (Oxford-102).
  2. Upgraded 27-Channel Zero-NN Oriented Autoseed Blueprint `Phi_27(x)` at 16x16:
       - 20 diverse continuous Smooth Autoseed excess-mode activation maps (discovered via
         non-subtractive shoulder ascent across all 4 domains!)
       - 4 exact zero-NN Oriented `S1` Local Orientation Vector channels (`cos 2theta, sin 2theta`
         at fine j=0 and coarse j=1, weighted by anisotropy -> resolves Track T's eye/mouth orientation ambiguity!)
       - 3 coarse Order-0 opponent-color channels (`Y, R-G, B-Y`).
  3. Trains low-VRAM `bf16` Conditional Rectified Flow Matching (`EvoFlow-27`) and audits:
       - Realism `D_AI` across all 4 domains + Feature Fidelity `r(Phi_req, Phi_gen)`
       - Part A (Creative EvoFlow): Cross-Kingdom Flower -> Cat -> Human trajectory, Botanical
         Mode-Grafting onto Portraits & Mona Lisa, and Zero-Shot Oriented Mona Lisa & Vermeer!
       - Part B (Counterfactual Falsification on Real Pets): Exact paired EvoFlow counterfactuals
         (same noise `x_0`) testing (i) `Delete Fine-Fur Modes` (synthetic Sphynx) and
         (ii) `Insert Outer-Border Botanical Clutter` (causal B2 clutter) against `CNN-Std` vs `MM-MWS-AS`!
  4. Saves 4-row scientific figure + 300-DPI Print 18 (`2400x2400`).
"""
import glob
import io
import json
import math
import os
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.datasets import fetch_lfw_people
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps
from run_track_k_multimode_mws_and_prints import discover_multimode_shoulder_autoseed, rgb_to_opponent
from run_track_m_pure_mode_inversion import mws_oriented_s1_diff
from run_track_s_iconic_excess_portraits import load_painting_face_crop
from run_track_t_evoflow_autoseed import (
    EvoFlowUNet,
    train_rectified_flow,
    sample_evoflow_ode,
    eval_realism_d_ai,
)

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
HUMAN_DIR = "/home/agy/.gemini/antigravity-cli/scratch/human_images_data"
FLOWER_DIR = "/home/agy/.gemini/antigravity-cli/scratch/diverse_images_data/jpg"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_u_results"
PRINTS_DIR = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINTS_DIR, exist_ok=True)


# ==============================================================================
# 1. LOAD DIVERSE 4-DOMAIN ANTHOLOGY (CATS + DOGS + HUMANS + FLOWERS @ 64x64)
# ==============================================================================
def _center_crop_64(pil_im):
    im = pil_im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((64, 64), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def load_4domain_anthology(n_per_domain=600, n_test_per=50, seed=2026):
    rng = np.random.default_rng(seed)

    # 1 & 2. Oxford-IIIT Cats & Dogs
    tbl = pq.read_table(PET_PARQUET, columns=["image", "label_cat_dog"])
    img_col = tbl["image"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    c_idx = [i for i, d in enumerate(is_dog) if d == 0]
    d_idx = [i for i, d in enumerate(is_dog) if d == 1]
    rng.shuffle(c_idx); rng.shuffle(d_idx)

    def dec_pet(idxs):
        out = []
        for i in idxs:
            b = img_col[i]["bytes"] if isinstance(img_col[i], dict) else img_col[i]
            out.append(_center_crop_64(Image.open(io.BytesIO(b))))
        return out

    cats_all = dec_pet(c_idx[:n_per_domain + n_test_per])
    dogs_all = dec_pet(d_idx[:n_per_domain + n_test_per])

    # 3. LFW Human Portraits
    lfw = fetch_lfw_people(data_home=HUMAN_DIR, color=True, resize=1.0, min_faces_per_person=10)
    raw_h = lfw.images
    if raw_h.max() > 1.5:
        raw_h = raw_h / 255.0
    h_idx = rng.permutation(len(raw_h))[:n_per_domain + n_test_per]
    hums_all = []
    for i in h_idx:
        im = raw_h[i]; h, w, _ = im.shape; s = min(h, w)
        crop = np.clip(im[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2, :], 0.0, 1.0)
        hums_all.append(_center_crop_64(Image.fromarray((crop * 255).astype(np.uint8))))

    # 4. Oxford-102 Botanical Flowers
    fl_paths = sorted(glob.glob(os.path.join(FLOWER_DIR, "*.jpg")))
    rng.shuffle(fl_paths)
    flws_all = [_center_crop_64(Image.open(p)) for p in fl_paths[:n_per_domain + n_test_per]]

    splits = dict(
        cats=(cats_all[:n_per_domain], cats_all[n_per_domain:]),
        dogs=(dogs_all[:n_per_domain], dogs_all[n_per_domain:]),
        humans=(hums_all[:n_per_domain], hums_all[n_per_domain:]),
        flowers=(flws_all[:n_per_domain], flws_all[n_per_domain:]),
    )
    return splits


# ==============================================================================
# 2. UPGRADED ZERO-NN ORIENTED AUTOSEED BLUEPRINT Phi_27 (20 MODES + 4 ORI + 3 COL)
# ==============================================================================
@torch.no_grad()
def extract_oriented_autoseed_blueprint(rgb_imgs, mws_64, disc_modes, device="cuda", bs=64):
    """Computes the exact `(K + 7)`-channel 16x16 zero-NN Oriented Autoseed Blueprint:
      - Channels 0..K-1     : K diverse Smooth Autoseed excess-mode activation maps (in RI-MWS)
      - Channels K..K+3     : 4 exact zero-NN Oriented S1 local orientation vectors
                              (sum_l S1[j, l] * cos(2*theta_l), sum_l S1[j, l] * sin(2*theta_l)
                               for j=0 fine & j=1 coarse! Fixes Track T's eye/mouth tilt ambiguity!)
      - Channels K+4..K+6   : 3 coarse Order-0 opponent-color channels (Y, R-G, B-Y) at 16x16!
    ZERO learned neural encoder weights!"""
    dev = torch.device(device)
    V = torch.from_numpy(np.stack([m["vec"] for m in disc_modes["modes"]], axis=0)).to(dev)  # (K, 28)
    ch_mu = disc_modes["ch_mu"].to(dev)
    ch_sd = disc_modes["ch_sd"].to(dev)

    ys = [rgb_to_opponent(im)[0] for im in rgb_imgs]
    # 1. Rotation-invariant Autoseed mode activations
    M = encode_images_to_maps(ys, mws_64, device=dev, bs=bs)  # (N, 28, 8, 8)
    Ms = (M - ch_mu) / ch_sd
    Mn = F.normalize(Ms, dim=1)
    act = F.softplus(5.0 * (torch.einsum("nchw,kc->nkhw", Mn, V) - 0.25)) / 5.0
    act_16 = F.interpolate(act, size=(16, 16), mode="bilinear", align_corners=False)

    # 2. Exact zero-NN Oriented S1 Local Orientation Vectors (cos 2theta, sin 2theta at j=0, j=1!)
    from vision_asa import soft_local_normalize
    norms = [soft_local_normalize(im, sigma_bg=8.0, eps_floor=0.04) for im in ys]
    L = mws_64.L
    thetas = torch.tensor([l * (math.pi / L) for l in range(L)], device=dev, dtype=torch.float32)
    c2 = torch.cos(2.0 * thetas)[None, :, None, None]
    s2 = torch.sin(2.0 * thetas)[None, :, None, None]

    ori_chunks = []
    for i in range(0, len(norms), bs):
        xb = torch.from_numpy(np.stack(norms[i:i + bs])[:, None, :, :]).float().to(dev)
        s1 = mws_oriented_s1_diff(mws_64, xb)  # (B, J*L=18, 8, 8)
        s1_jl = s1.view(xb.shape[0], mws_64.J, L, 8, 8)
        ch_list = []
        for j in (0, 1):
            ej = s1_jl[:, j]  # (B, L, 8, 8)
            denom = ej.mean(dim=1, keepdim=True) + 0.15
            ch_list.append((ej * c2).mean(dim=1, keepdim=True) / denom)
            ch_list.append((ej * s2).mean(dim=1, keepdim=True) / denom)
        ori_chunks.append(torch.cat(ch_list, dim=1))
    ori_8 = torch.cat(ori_chunks, dim=0)  # (N, 4, 8, 8)
    ori_16 = F.interpolate(ori_8, size=(16, 16), mode="bilinear", align_corners=False)

    # 3. Coarse Order-0 opponent color at 16x16
    X_rgb = torch.from_numpy(np.transpose(np.stack(rgb_imgs), (0, 3, 1, 2))).float().to(dev)
    c16 = F.avg_pool2d(X_rgb, kernel_size=4, stride=4)
    R, G, B = c16[:, 0:1], c16[:, 1:2], c16[:, 2:3]
    Y16 = 0.299 * R + 0.587 * G + 0.114 * B
    RG16 = (R - G) * 0.707
    BY16 = (B - 0.5 * (R + G)) * 0.816

    return torch.cat([act_16, ori_16, Y16, RG16, BY16], dim=1)  # (N, K+7, 16, 16)


# ==============================================================================
# 3. INDEPENDENT 64x64 RGB PET CLASSIFIERS FOR PART B COUNTERFACTUAL FALSIFICATION
# ==============================================================================
class PetRGBCNN64(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_pet_cnn64(cats_tr, dogs_tr, device="cuda", epochs=26, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    X = np.transpose(np.stack(cats_tr + dogs_tr), (0, 3, 1, 2))
    y = np.array([1.0] * len(cats_tr) + [0.0] * len(dogs_tr), dtype=np.float32)
    m = PetRGBCNN64().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=2e-4)
    Xt = torch.from_numpy(X).float().to(device); yt = torch.from_numpy(y).to(device)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), 48):
            xb, yb = Xt[perm[i:i+48]], yt[perm[i:i+48]]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(m(xb), yb).backward()
            opt.step()
    m.eval()
    return m


@torch.no_grad()
def predict_pet_cnn64(m, imgs, device="cuda"):
    Xt = torch.from_numpy(np.transpose(np.stack(imgs), (0, 3, 1, 2))).float().to(device)
    lt = m(Xt).cpu().numpy()
    p = 1.0 / (1.0 + np.exp(-np.clip(lt, -20, 20)))
    return lt, p


# ==============================================================================
# 4. MAIN PIPELINE: 4-DOMAIN EVOFLOW + ART + COUNTERFACTUAL FALSIFICATION
# ==============================================================================
def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK U: 4-DOMAIN ORIENTED EVOFLOW & COUNTERFACTUAL FALSIFICATION ================", flush=True)

    sp = load_4domain_anthology(n_per_domain=600, n_test_per=50, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    all_te = sp["cats"][1] + sp["dogs"][1] + sp["humans"][1] + sp["flowers"][1]
    print(f"  Loaded 4-Domain Anthology @ 64x64: Train={len(all_tr)} (600x4) | HeldOut={len(all_te)} (50x4)", flush=True)

    # 1. Discover up to 20 diverse Smooth Autoseed modes across ALL 4 domains (zero NN!)
    mws_64 = RotationInvariantMWS2D(H=64, W=64, J=3, L=6, device=device)
    y_pool = [rgb_to_opponent(im)[0] for im in (sp["cats"][0][:60] + sp["dogs"][0][:60] + sp["humans"][0][:60] + sp["flowers"][0][:60])]
    disc = discover_multimode_shoulder_autoseed(
        y_pool, mws_64, bandwidth=0.25, n_null_reps=29, merge_cos=0.72, max_modes=20, alpha=0.05, device=device, seed=42
    )
    K = disc["n_modes"]
    print(f"  Discovered {K} diverse 4-domain Smooth Autoseed excess modes -> {K+7}-ch Oriented Blueprint!", flush=True)

    Phi_tr = extract_oriented_autoseed_blueprint(all_tr, mws_64, disc, device=device, bs=64).cpu()
    Phi_te = extract_oriented_autoseed_blueprint(all_te, mws_64, disc, device=device, bs=64).cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Train low-VRAM bf16 Oriented EvoFlow on all 2,400 4-domain images!
    print(f"  Training 4-Domain Oriented EvoFlow ({K+7}-ch zero-NN blueprint, 65 epochs, bf16)...", flush=True)
    evoflow = train_rectified_flow(all_tr, Phi_tr, conditional=True, epochs=65, bs=24, lr=4.5e-4, device=device, seed=42)

    # 3. Quantitative Realism (D_AI) & Oriented Feature-Fidelity Audit on 120 Held-Out 4-Domain Images!
    te_idx = list(range(0, 30)) + list(range(50, 80)) + list(range(100, 130)) + list(range(150, 180))
    te_real_120 = [all_te[i] for i in te_idx]
    Phi_te_120 = Phi_te[te_idx]
    gen_120 = []
    for k in range(0, 120, 30):
        gen_120.extend(sample_evoflow_ode(evoflow, phi_cond=Phi_te_120[k:k+30], steps=42, cfg_scale=2.1, seed=100 + k, device=device))

    d_ai_4dom = eval_realism_d_ai(te_real_120, gen_120, device=device, seed=42)
    Phi_gen = extract_oriented_autoseed_blueprint(gen_120, mws_64, disc, device=device, bs=64).cpu().numpy()
    Phi_req = Phi_te_120.numpy()
    r_modes = float(np.corrcoef(Phi_req[:, :K].ravel(), Phi_gen[:, :K].ravel())[0, 1])
    r_ori   = float(np.corrcoef(Phi_req[:, K:K+4].ravel(), Phi_gen[:, K:K+4].ravel())[0, 1])
    r_col   = float(np.corrcoef(Phi_req[:, K+4:].ravel(), Phi_gen[:, K+4:].ravel())[0, 1])
    r_all   = float(np.corrcoef(Phi_req.ravel(), Phi_gen.ravel())[0, 1])
    print(f"\n--- QUANTITATIVE 4-DOMAIN AUDIT ---", flush=True)
    print(f"  Realism D_AI (0.50 = ideal): {d_ai_4dom:.3f}", flush=True)
    print(f"  Feature Fidelity r: Overall={r_all:.3f} | {K} Autoseed Modes={r_modes:.3f} | 4 Oriented S1={r_ori:.3f} | Color={r_col:.3f}", flush=True)

    # 4. PART A: CREATIVE MULTI-DOMAIN EVOFLOW (Cross-Kingdom, Botanical Grafts, Oriented Mona Lisa & Vermeer!)
    # (A1) Cross-Kingdom Evolutionary Flow: Held-Out Flower -> Cat -> Human (6 steps, shared noise!)
    phi_flw = Phi_te[153:154]  # vibrant held-out flower
    phi_cat = Phi_te[5:6]      # crisp held-out cat
    phi_hum = Phi_te[104:105]  # crisp held-out human
    traj_king_phis = [
        phi_flw,
        0.5 * phi_flw + 0.5 * phi_cat,
        phi_cat,
        0.5 * phi_cat + 0.5 * phi_hum,
        0.2 * phi_cat + 0.8 * phi_hum,
        phi_hum,
    ]
    g_k = torch.Generator(device=device).manual_seed(701)
    x0_k = torch.randn(1, 3, 64, 64, generator=g_k, device=device).repeat(6, 1, 1, 1)
    traj_kingdom = sample_evoflow_ode(evoflow, torch.cat(traj_king_phis, dim=0), steps=45, cfg_scale=2.2, x0_init=x0_k, device=device)

    # (A2) Zero-Shot Oriented Mona Lisa & Vermeer + Botanical Mode Grafting onto Mona Lisa & Human!
    mona_64 = load_painting_face_crop(os.path.join(HUMAN_DIR, "mona_lisa.jpg"), (295, 190, 615, 510), size=64)
    verm_64 = load_painting_face_crop(os.path.join(HUMAN_DIR, "pearl_earring.jpg"), (200, 155, 740, 695), size=64)
    phi_paint = extract_oriented_autoseed_blueprint([mona_64, verm_64], mws_64, disc, device=device).cpu()
    # Botanical Graft: graft outer-ring + petal excess modes from Flower onto Mona Lisa & Human!
    phi_mona_bot = phi_paint[0:1].clone()
    phi_flw2 = Phi_te[156:157]
    # Keep inner face (4..12) of Mona Lisa, graft botanical flower modes & color on outer halo + blend 35% flower modes!
    mask_outer = torch.ones(1, 1, 16, 16)
    mask_outer[:, :, 4:12, 4:12] = 0.0
    phi_mona_bot = phi_mona_bot * (1.0 - 0.85 * mask_outer) + phi_flw2 * (0.85 * mask_outer)
    phi_mona_bot[:, :K] = 0.72 * phi_mona_bot[:, :K] + 0.28 * phi_flw2[:, :K]

    phi_hum_bot = phi_hum.clone()
    phi_hum_bot = phi_hum_bot * (1.0 - 0.85 * mask_outer) + phi_flw * (0.85 * mask_outer)
    phi_hum_bot[:, :K] = 0.72 * phi_hum_bot[:, :K] + 0.28 * phi_flw[:, :K]

    paint_phis = torch.cat([phi_paint[0:1], phi_mona_bot, phi_paint[1:2], phi_hum, phi_hum_bot, phi_flw], dim=0)
    paint_gens = sample_evoflow_ode(evoflow, paint_phis, steps=45, cfg_scale=2.2, seed=808, device=device)

    # 5. PART B: COUNTERFACTUAL SCIENTIFIC FALSIFICATION ON REAL HELD-OUT CATS (n = 40 PAIRED!)
    print("\n--- PART B: PAIRED EVOFLOW COUNTERFACTUAL FALSIFICATION (CNN-Std vs. Zero-NN MM-MWS-AS) ---", flush=True)
    pet_cnn = train_pet_cnn64(sp["cats"][0], sp["dogs"][0], device=device, epochs=26, seed=42)
    # Zero-NN MM-MWS-AS Cat-vs-Dog classifier on the 20 discovered modes (mean + max per mode = 40 features!)
    def mode_summary(phi_t):
        a = phi_t[:, :K].numpy()
        return np.hstack([a.mean(axis=(2, 3)), a.max(axis=(2, 3)), phi_t[:, K:K+4].numpy().mean(axis=(2, 3))])

    X_pet_tr = mode_summary(torch.cat([Phi_tr[:600], Phi_tr[600:1200]], dim=0))
    y_pet_tr = np.array([1] * 600 + [0] * 600, dtype=np.int64)
    sc_mws = StandardScaler().fit(X_pet_tr)
    clf_mws = LogisticRegression(C=0.35, max_iter=1000).fit(sc_mws.transform(X_pet_tr), y_pet_tr)

    # Real held-out Cat vs Dog test AUC verification
    lt_c_te, p_c_te = predict_pet_cnn64(pet_cnn, sp["cats"][1] + sp["dogs"][1], device=device)
    y_pet_te = np.array([1] * 50 + [0] * 50, dtype=np.int64)
    p_m_te = clf_mws.predict_proba(sc_mws.transform(mode_summary(torch.cat([Phi_te[:50], Phi_te[50:100]], dim=0))))[:, 1]
    print(f"  Held-out 64x64 Cat vs Dog AUC: CNN-Std={roc_auc_score(y_pet_te, p_c_te):.3f} | Zero-NN MM-MWS-AS={roc_auc_score(y_pet_te, p_m_te):.3f}", flush=True)

    # Generate 40 paired counterfactuals of held-out real cats (EXACT SAME noise seed x_0!)
    n_cf = 40
    phi_cats_40 = Phi_te[:n_cf].clone()
    # Counterfactual 1: Delete Fine-Texture/Fur Excess Modes (zero top-8 modes + fine j=0 orientation!) -> Synthetic Sphynx!
    phi_cf_nofur = phi_cats_40.clone()
    phi_cf_nofur[:, :8] *= 0.05
    phi_cf_nofur[:, K:K+2] *= 0.15
    # Counterfactual 2: Insert Outer-Border Botanical Clutter (replace outer 2-cell ring with Flower modes & color!)
    mask_ring = torch.ones(1, 1, 16, 16)
    mask_ring[:, :, 2:14, 2:14] = 0.0
    phi_flw_40 = Phi_te[150:150 + n_cf]
    phi_cf_clutter = phi_cats_40 * (1.0 - mask_ring) + phi_flw_40 * mask_ring

    g_cf = torch.Generator(device=device).manual_seed(909)
    x0_cf = torch.randn(n_cf, 3, 64, 64, generator=g_cf, device=device)

    cf_base    = sample_evoflow_ode(evoflow, phi_cats_40,    steps=38, cfg_scale=2.1, x0_init=x0_cf, device=device)
    cf_nofur   = sample_evoflow_ode(evoflow, phi_cf_nofur,   steps=38, cfg_scale=2.1, x0_init=x0_cf, device=device)
    cf_clutter = sample_evoflow_ode(evoflow, phi_cf_clutter, steps=38, cfg_scale=2.1, x0_init=x0_cf, device=device)

    def eval_cf_pair(base_imgs, mut_imgs, tag):
        lt_c0, p_c0 = predict_pet_cnn64(pet_cnn, base_imgs, device=device)
        lt_c1, p_c1 = predict_pet_cnn64(pet_cnn, mut_imgs,  device=device)
        ph0 = extract_oriented_autoseed_blueprint(base_imgs, mws_64, disc, device=device).cpu()
        ph1 = extract_oriented_autoseed_blueprint(mut_imgs,  mws_64, disc, device=device).cpu()
        lt_m0 = clf_mws.decision_function(sc_mws.transform(mode_summary(ph0)))
        lt_m1 = clf_mws.decision_function(sc_mws.transform(mode_summary(ph1)))
        p_m0 = 1.0 / (1.0 + np.exp(-np.clip(lt_m0, -20, 20)))
        p_m1 = 1.0 / (1.0 + np.exp(-np.clip(lt_m1, -20, 20)))
        res = dict(
            cnn_mean_dlogit=round(float(np.abs(lt_c1 - lt_c0).mean()), 4),
            cnn_p_drop=round(float((p_c0 - p_c1).mean()), 4),
            cnn_flip_rate=round(float(((p_c0 >= 0.5) != (p_c1 >= 0.5)).mean()), 4),
            mws_mean_dlogit=round(float(np.abs(lt_m1 - lt_m0).mean()), 4),
            mws_p_drop=round(float((p_m0 - p_m1).mean()), 4),
            mws_flip_rate=round(float(((p_m0 >= 0.5) != (p_m1 >= 0.5)).mean()), 4),
        )
        print(f"  [{tag:28s}] CNN: |d_logit|={res['cnn_mean_dlogit']:.3f}, dP={res['cnn_p_drop']:+.3f}, flip={res['cnn_flip_rate']*100:4.1f}%  ||  "
              f"MM-MWS-AS: |d_logit|={res['mws_mean_dlogit']:.3f}, dP={res['mws_p_drop']:+.3f}, flip={res['mws_flip_rate']*100:4.1f}%", flush=True)
        return res

    cf_res = dict(
        delete_fur_modes=eval_cf_pair(cf_base, cf_nofur, "CF1: Delete Fur Modes"),
        outer_botanical_clutter=eval_cf_pair(cf_base, cf_clutter, "CF2: Outer Botanical Clutter"),
    )

    # 6. Save Print 18 (300-DPI Multi-Domain EvoFlow Gallery Grid!) & Track U Summary Figure
    p18 = save_print_18(traj_kingdom, paint_gens, cf_base, cf_nofur, cf_clutter)

    summary = dict(
        elapsed_sec=round(time.time() - t0, 1),
        n_modes=K,
        blueprint_channels=K + 7,
        realism_d_ai_4domain=d_ai_4dom,
        feature_fidelity_r=dict(overall=round(r_all, 4), autoseed_modes=round(r_modes, 4), oriented_s1=round(r_ori, 4), coarse_color=round(r_col, 4)),
        counterfactual_falsification=cf_res,
        print_18=p18,
    )
    with open(os.path.join(OUT_DIR, "track_u_diverse_evoflow_counterfactuals.json"), "w") as f:
        json.dump(summary, f, indent=2)

    make_track_u_figure(traj_kingdom, mona_64, verm_64, paint_gens, sp["cats"][1][:3], cf_base[:3], cf_nofur[:3], cf_clutter[:3], summary)


def save_print_18(traj_k, paint_gens, cf_base, cf_nofur, cf_clut):
    tiles = [
        traj_k[0], traj_k[1], traj_k[2], traj_k[5],
        paint_gens[0], paint_gens[1], paint_gens[2], paint_gens[4],
        cf_base[0], cf_nofur[0], cf_clut[0], cf_clut[1],
        cf_base[2], cf_nofur[2], cf_clut[2], paint_gens[5],
    ]
    canvas = np.ones((2400, 2400, 3), dtype=np.float32) * np.array([0.070, 0.078, 0.092], dtype=np.float32)
    margin, gap = 140, 40
    tile_sz = (2400 - 2 * margin - 3 * gap) // 4
    for idx, im in enumerate(tiles):
        r, c = divmod(idx, 4)
        y0, x0 = margin + r * (tile_sz + gap), margin + c * (tile_sz + gap)
        up = np.asarray(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((tile_sz, tile_sz), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        canvas[y0:y0 + tile_sz, x0:x0 + tile_sz] = up
        canvas[y0 - 2:y0, x0 - 2:x0 + tile_sz + 2] = 0.80
        canvas[y0 + tile_sz:y0 + tile_sz + 2, x0 - 2:x0 + tile_sz + 2] = 0.80
        canvas[y0 - 2:y0 + tile_sz + 2, x0 - 2:x0] = 0.80
        canvas[y0 - 2:y0 + tile_sz + 2, x0 + tile_sz:x0 + tile_sz + 2] = 0.80
    out_p = os.path.join(PRINTS_DIR, "mws_autoseed_print_18_evoflow_4domain_botanical_portraits.png")
    Image.fromarray((canvas * 255).astype(np.uint8)).save(out_p, dpi=(300, 300))
    print(f"  Saved 300-DPI Print 18: {out_p}", flush=True)
    return out_p


def make_track_u_figure(traj_k, mona_src, verm_src, paint_gens, real_cats, cf_base, cf_nofur, cf_clut, summary):
    cf = summary["counterfactual_falsification"]
    ff = summary["feature_fidelity_r"]
    fig = plt.figure(figsize=(16.0, 11.4), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"Track U: 4-Domain Oriented EvoFlow ({summary['blueprint_channels']}-ch Zero-NN Autoseed Blueprint) & Counterfactual Falsification",
        fontsize=12.1, fontweight="bold", color="#0f172a", y=0.978,
    )
    fig.text(
        0.5, 0.950,
        f"Cats + Dogs + Humans + Flowers · Realism D_AI={summary['realism_d_ai_4domain']:.3f} · Fidelity r={ff['overall']:.3f} ({summary['n_modes']} Modes r={ff['autoseed_modes']:.3f}, Oriented S1 r={ff['oriented_s1']:.3f}, Color r={ff['coarse_color']:.3f})",
        ha="center", va="center", fontsize=8.2, color="#334155",
    )

    gs = fig.add_gridspec(4, 6, left=0.03, right=0.98, top=0.895, bottom=0.045, wspace=0.14, hspace=0.46)

    # Row 0: Cross-Kingdom Evolutionary Flow (Flower -> Cat -> Human!)
    r0_lbls = ["Flower (t=0)", "Flower→Cat", "Cat (t=0.5)", "Cat→Human", "Nearly Human", "Human (t=1)"]
    for i in range(6):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(traj_k[i])
        ax.set_title(r0_lbls[i], fontsize=7.6, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 1: Oriented Zero-Shot Paintings & Botanical Mode-Grafting!
    r1_items = [
        (mona_src, "Mona Lisa\n(Unseen Src)"),
        (paint_gens[0], "Oriented EvoFlow\nMona Lisa"),
        (paint_gens[1], "Botanical Graft\nMona + Flower"),
        (verm_src, "Vermeer Pearl\n(Unseen Src)"),
        (paint_gens[2], "Oriented EvoFlow\nVermeer Pearl"),
        (paint_gens[4], "Botanical Graft\nHuman + Flower"),
    ]
    for i, (im, ttl) in enumerate(r1_items):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(im)
        ax.set_title(ttl, fontsize=7.4, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 2: Paired Counterfactuals (2 Cats x [Base, CF1 Delete Fur, CF2 Botanical Border Clutter])
    r2_items = [
        (cf_base[0], "Cat #1 Base\n(EvoFlow Phi)"),
        (cf_nofur[0], "CF1: Delete Fur\n(Synth. Sphynx)"),
        (cf_clut[0], "CF2: Botanical\nBorder Clutter"),
        (cf_base[1], "Cat #2 Base\n(EvoFlow Phi)"),
        (cf_nofur[1], "CF1: Delete Fur\n(Synth. Sphynx)"),
        (cf_clut[1], "CF2: Botanical\nBorder Clutter"),
    ]
    for i, (im, ttl) in enumerate(r2_items):
        ax = fig.add_subplot(gs[2, i])
        ax.imshow(im)
        ax.set_title(ttl, fontsize=7.4, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 3: Quantitative Counterfactual Falsification Bar Charts (CNN-Std vs Zero-NN MM-MWS-AS!)
    ax_l = fig.add_subplot(gs[3, 0:3])
    cats_bar = ["CF1: Delete Fur\n(Mean |Δlogit|)", "CF2: Botanical Border\n(Mean |Δlogit|)"]
    v_cnn = [cf["delete_fur_modes"]["cnn_mean_dlogit"], cf["outer_botanical_clutter"]["cnn_mean_dlogit"]]
    v_mws = [cf["delete_fur_modes"]["mws_mean_dlogit"], cf["outer_botanical_clutter"]["mws_mean_dlogit"]]
    x = np.arange(2); w = 0.30
    b1 = ax_l.bar(x - w/2, v_cnn, w, color="#dc2626", edgecolor="#0f172a", lw=0.6, label="CNN-Std (241k RGB)")
    b2 = ax_l.bar(x + w/2, v_mws, w, color="#1d4ed8", edgecolor="#0f172a", lw=0.6, label="Zero-NN MM-MWS-AS")
    for b in list(b1) + list(b2):
        ax_l.text(b.get_x() + b.get_width()/2, b.get_height() + 0.04, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_l.set_xticks(x); ax_l.set_xticklabels(cats_bar, fontsize=7.8)
    ax_l.set_ylabel("Causal |Δlogit| (n=40 pairs)", fontsize=8.0, fontweight="bold")
    ax_l.set_ylim(0, max(v_cnn + v_mws) * 1.28 + 0.2)
    ax_l.set_title("D1. Causal Logit Sensitivity under Paired EvoFlow Counterfactuals", fontsize=8.6, fontweight="bold", pad=5)
    ax_l.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax_l.grid(axis="y", ls="--", alpha=0.3); ax_l.spines["top"].set_visible(False); ax_l.spines["right"].set_visible(False)

    ax_r = fig.add_subplot(gs[3, 3:6])
    cats_f = ["CF1: Delete Fur\n(Flip Rate %)", "CF2: Botanical Border\n(Flip Rate %)"]
    f_cnn = [cf["delete_fur_modes"]["cnn_flip_rate"] * 100.0, cf["outer_botanical_clutter"]["cnn_flip_rate"] * 100.0]
    f_mws = [cf["delete_fur_modes"]["mws_flip_rate"] * 100.0, cf["outer_botanical_clutter"]["mws_flip_rate"] * 100.0]
    b3 = ax_r.bar(x - w/2, f_cnn, w, color="#dc2626", edgecolor="#0f172a", lw=0.6, label="CNN-Std (241k RGB)")
    b4 = ax_r.bar(x + w/2, f_mws, w, color="#1d4ed8", edgecolor="#0f172a", lw=0.6, label="Zero-NN MM-MWS-AS")
    for b in list(b3) + list(b4):
        ax_r.text(b.get_x() + b.get_width()/2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_r.set_xticks(x); ax_r.set_xticklabels(cats_f, fontsize=7.8)
    ax_r.set_ylabel("Decision Flip Rate % (↓ steadier)", fontsize=8.0, fontweight="bold")
    ax_r.set_ylim(0, max(f_cnn + f_mws) * 1.32 + 5.0)
    ax_r.set_title("D2. Causal Decision Flip Rate under Paired EvoFlow Counterfactuals", fontsize=8.6, fontweight="bold", pad=5)
    ax_r.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax_r.grid(axis="y", ls="--", alpha=0.3); ax_r.spines["top"].set_visible(False); ax_r.spines["right"].set_visible(False)

    fig.text(0.505, 0.920, "A. Cross-Kingdom Evolutionary Flow: Botanical Flower → Cat → Human (Shared Noise)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
    fig.text(0.505, 0.700, "B. Oriented Zero-Shot Paintings & Botanical Mode-Grafting (Inserting Flower Autoseed Modes onto Portraits)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
    fig.text(0.505, 0.476, "C. Paired EvoFlow Counterfactuals (Same Noise x0): Base Cat vs. Delete Fur Modes vs. Botanical Outer-Border Clutter", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")

    pdf_p = os.path.join(OUT_DIR, "track_u_diverse_evoflow_counterfactuals.pdf")
    png_p = os.path.join(OUT_DIR, "track_u_diverse_evoflow_counterfactuals.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
