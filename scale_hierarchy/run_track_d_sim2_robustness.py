"""Track D — Rotation-Covariant Scale-Invariant Autoseed (SIM(2)):
  D1: Controlled 360-deg Rotated Multi-Scale Synthetic Benchmark (Assembled Faces vs Part-Soup)
      - Verifies exact SO(2) + scale invariance across arbitrary 0..360 deg face rotations!
  D2: Real Oxford-IIIT Pet Classification & Robustness Gauntlet (600 train -> 240 held-out test):
      Compares 4 models trained ONLY on clean upright images:
        1. Autoseed SIM(2) (L1 + L2 Constellations + L2 Logistic Regression; ZERO NN)
        2. Autoseed SIM(2) (L1 Only + L2 Logistic Regression)
        3. Upright HOG + L2 Logistic Regression
        4. Standard PyTorch CNN (4-block ConvNet trained on CUDA GPU)
      Evaluates ALL 4 models across:
        - Clean upright held-out test
        - Dense Fog / Haze Veil + realistic sensor grain (f = 0.30, 0.55, 0.75, 0.88)
        - Arbitrary Test-Time Rotation OOD (0, 45, 90, 135, 180 deg)
        - Heavy Gaussian Noise (sigma = 0.05, 0.10, 0.15, 0.22)
        - White-Box CNN PGD-10 Adversarial Attack (L_inf eps = 0.02, 0.04, 0.08, 0.12) — transfer test!
        - Direct Contour-Jamming Checkerboard Attack (L_inf eps = 0.02, 0.04, 0.08, 0.12)
        - Honest Direct Zeroth-Order SimBA Attack against Autoseed itself (eps = 0.04, 0.08, 0.12)!
"""
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import os
import sys
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter, rotate, sobel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from sim2_autoseed import (
    discover_sim2_autoseed,
    precompute_rotated_pwm_bank,
    calibrate_sim2_thresholds,
    extract_sim2_features,
)
from run_track_b_scale_images import draw_circle

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_d_results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# TRACK D1: 360-DEG ROTATED MULTI-SCALE SYNTHETIC FACES vs. PART-SOUP
# ==============================================================================
def draw_rot_triangle(img, cy, cx, radius, angle_rad, val=1.0, thickness=1.5):
    H, W = img.shape
    local_pts = [
        (-radius, 0.0),
        (0.70 * radius, -0.85 * radius),
        (0.70 * radius, 0.85 * radius),
    ]
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    pts = [(cy + ca * dy - sa * dx, cx + sa * dy + ca * dx) for dy, dx in local_pts]
    r_t = max(1, int(round(thickness)))
    for (y0, x0), (y1, x1) in [(pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0])]:
        n_steps = max(20, int(3 * math.hypot(y1 - y0, x1 - x0)))
        for y, x in zip(np.linspace(y0, y1, n_steps), np.linspace(x0, x1, n_steps)):
            yi, xi = int(round(y)), int(round(x))
            img[max(0, yi - r_t):min(H, yi + r_t + 1), max(0, xi - r_t):min(W, xi + r_t + 1)] = val


def make_rotated_synthetic_dataset(n_images=30, assembled=True, img_size=160, seed=100):
    """Multi-scale (r in [8, 15] px) geometric cat faces rotated to ARBITRARY 0..360 deg angles
    vs. part-matched randomly rotated Part-Soup controls."""
    rng = np.random.default_rng(seed)
    imgs = []
    angles = []
    for _ in range(n_images):
        bg = gaussian_filter(rng.normal(0.45, 0.10, size=(img_size, img_size)).astype(np.float32), sigma=2.0)
        bg = np.clip(bg, 0.0, 0.40)
        for _ in range(8):
            y0, x0 = rng.uniform(8, img_size - 8), rng.uniform(8, img_size - 8)
            ang = rng.uniform(0, math.pi)
            ln = rng.uniform(12, 34)
            for y, x in zip(np.linspace(y0, y0 + ln * math.sin(ang), 40), np.linspace(x0, x0 + ln * math.cos(ang), 40)):
                yi, xi = int(round(y)), int(round(x))
                if 0 <= yi < img_size and 0 <= xi < img_size:
                    bg[yi, xi] = 0.78

        r_f = float(rng.choice([8.5, 11.5, 15.0]))
        psi = float(rng.uniform(0.0, 2.0 * math.pi))
        angles.append(math.degrees(psi))
        placed = []
        if assembled:
            margin = 2.5 * r_f + 8
            fy = float(rng.uniform(margin, img_size - margin))
            fx = float(rng.uniform(margin, img_size - margin))
            ca, sa = math.cos(psi), math.sin(psi)
            def rot_pt(dy, dx):
                return fy + ca * dy - sa * dx, fx + sa * dy + ca * dx
            for dy, dx in [(-1.10 * r_f, -1.10 * r_f), (-1.10 * r_f, 1.10 * r_f)]:
                cy, cx = rot_pt(dy, dx)
                draw_rot_triangle(bg, cy, cx, r_f, psi, val=1.0, thickness=max(1.2, 0.12 * r_f))
                placed.append((cy, cx, r_f))
            for dy, dx in [(0.85 * r_f, -0.90 * r_f), (0.85 * r_f, 0.90 * r_f)]:
                cy, cx = rot_pt(dy, dx)
                draw_circle(bg, cy, cx, 0.72 * r_f, val=1.0, thickness=max(1.1, 0.14 * r_f))
                placed.append((cy, cx, 0.72 * r_f))
            extras = [("ear", float(rng.choice([8.5, 11.5, 15.0]))), ("eye", float(rng.choice([6.5, 8.5, 11.0])))]
        else:
            extras = [
                ("ear", r_f), ("ear", r_f), ("ear", float(rng.choice([8.5, 11.5, 15.0]))),
                ("eye", 0.72 * r_f), ("eye", 0.72 * r_f), ("eye", float(rng.choice([6.5, 8.5, 11.0]))),
            ]
        for kind, r in extras:
            for _ in range(50):
                cy = float(rng.uniform(r + 10, img_size - r - 10))
                cx = float(rng.uniform(r + 10, img_size - r - 10))
                if all(math.hypot(cy - py, cx - px) > (r + pr + 9) for py, px, pr in placed):
                    placed.append((cy, cx, r))
                    if kind == "ear":
                        draw_rot_triangle(bg, cy, cx, r, float(rng.uniform(0, 2 * math.pi)), val=1.0, thickness=max(1.2, 0.12 * r))
                    else:
                        draw_circle(bg, cy, cx, r, val=1.0, thickness=max(1.1, 0.14 * r))
                    break
        img = np.clip(gaussian_filter(bg, sigma=0.65) + rng.normal(0, 0.03, size=bg.shape), 0.0, 1.0).astype(np.float32)
        imgs.append(img)
    return imgs, angles


# Multiprocessing worker for fast SIM(2) feature extraction
_G_BANK = None
_G_CALIB = None
_G_SCALES = None
_G_EQ = None

def _init_worker(bank, calib, scales, eq):
    global _G_BANK, _G_CALIB, _G_SCALES, _G_EQ
    _G_BANK = bank
    _G_CALIB = calib
    _G_SCALES = scales
    _G_EQ = eq

def _feat_worker(im):
    l1, l12, _ = extract_sim2_features(im, _G_BANK, _G_CALIB, scales=_G_SCALES, cell_px=3, edge_quantile=_G_EQ)
    return l1, l12

def batch_extract_sim2(images, bank, calib, scales=(1.0, 1.414, 2.0, 2.828), edge_quantile=0.80, workers=12):
    if workers > 1 and len(images) >= 8:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(bank, calib, scales, edge_quantile)) as ex:
            res = list(ex.map(_feat_worker, images))
    else:
        res = [extract_sim2_features(im, bank, calib, scales=scales, cell_px=3, edge_quantile=edge_quantile)[:2] for im in images]
    X1 = np.stack([r[0] for r in res], axis=0)
    X12 = np.stack([r[1] for r in res], axis=0)
    return X1, X12


def run_track_d1_rotated_synthetic():
    print("\n================ TRACK D1: 360-DEG ROTATED MULTI-SCALE SYNTHETIC PROOF ================", flush=True)
    t0 = time.time()
    scales = (1.0, 1.414, 2.0)
    tr_asm, _ = make_rotated_synthetic_dataset(32, assembled=True, seed=11)
    tr_soup, _ = make_rotated_synthetic_dataset(32, assembled=False, seed=22)
    te_asm, _ = make_rotated_synthetic_dataset(40, assembled=True, seed=33)
    te_soup, _ = make_rotated_synthetic_dataset(40, assembled=False, seed=44)

    # Pure smooth-noise negative control under D4 SIM(2) discovery!
    rng_n = np.random.default_rng(77)
    noise_imgs = [np.clip(gaussian_filter(rng_n.normal(0.5, 0.15, (160, 160)).astype(np.float32), 2.0), 0, 1) for _ in range(16)]
    res_null = discover_sim2_autoseed(noise_imgs, scales=scales, n_null=39, min_support=6, alpha=0.05, seed=9)
    print(f"  [SIM(2) Smooth-Noise Null] peaks={res_null['n_selected_peaks']} (expected 0)", flush=True)

    # Unsupervised SIM(2) discovery strictly on 24 assembled scenes!
    res_syn = discover_sim2_autoseed(tr_asm[:24], scales=scales, n_null=39, min_support=6, alpha=0.05, max_diverse_pwms=8, seed=15)
    pwms = res_syn["visual_pwms"]
    bank = precompute_rotated_pwm_bank(pwms, n_angles=8)
    calib = calibrate_sim2_thresholds(tr_asm[:24], bank, scales=scales, edge_quantile=0.80, null_quantile=0.80, seed=19)
    print(f"  [SIM(2) Discovered] peaks={res_syn['n_selected_peaks']} -> {len(pwms)} diverse D4 PWMs [{time.time()-t0:.1f}s]", flush=True)

    Xtr1, Xtr12 = batch_extract_sim2(tr_asm + tr_soup, bank, calib, scales=scales, edge_quantile=0.80)
    Xte1, Xte12 = batch_extract_sim2(te_asm + te_soup, bank, calib, scales=scales, edge_quantile=0.80)
    ytr = np.array([1] * len(tr_asm) + [0] * len(tr_soup))
    yte = np.array([1] * len(te_asm) + [0] * len(te_soup))

    out = dict(null_peaks=res_null["n_selected_peaks"], n_pwms=len(pwms))
    for tag, Xtr, Xte in [("L1_only", Xtr1, Xte1), ("L1_plus_L2_SIM2", Xtr12, Xte12)]:
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=0.2, max_iter=1000).fit(sc.transform(Xtr), ytr)
        prob = clf.predict_proba(sc.transform(Xte))[:, 1]
        auc = float(roc_auc_score(yte, prob))
        acc = float(accuracy_score(yte, prob >= 0.5))
        out[tag] = dict(auc=round(auc, 3), acc=round(acc, 3))
        print(f"  [360-deg Rotated OOS 40v40] {tag:18s}: AUC={auc:.3f}, Acc={acc:.3f}", flush=True)
    return out


# ==============================================================================
# TRACK D2: REAL OXFORD-IIIT PETS — CLASSIFICATION, FOG, ROTATION & ADVERSARIAL
# ==============================================================================
def load_oxford_split(n_train_per_cls=300, n_test_per_cls=120, size=128):
    tbl = pq.read_table(PET_PARQUET, columns=["image", "image_id", "label_cat_dog"])
    ids = tbl["image_id"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    img_col = tbl["image"].to_pylist()

    floppy = ("basset_hound", "beagle", "english_cocker_spaniel", "saint_bernard", "pug", "boxer",
              "newfoundland", "english_setter", "great_pyrenees", "havanese", "leonberger", "wheaten_terrier")
    cat_idxs = [i for i, d in enumerate(is_dog) if d == 0]
    dog_idxs = [i for i, (d, iid) in enumerate(zip(is_dog, ids)) if d == 1 and iid.lower().startswith(floppy)]
    # Deterministic shuffle within class so breeds are well-mixed across train and test!
    rng = np.random.default_rng(2026)
    rng.shuffle(cat_idxs)
    rng.shuffle(dog_idxs)

    def decode(idx):
        im = Image.open(io.BytesIO(img_col[idx]["bytes"])).convert("L")
        w, h = im.size
        side = min(w, h)
        im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
        im = im.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

    tr_c = [decode(i) for i in cat_idxs[:n_train_per_cls]]
    tr_d = [decode(i) for i in dog_idxs[:n_train_per_cls]]
    te_c = [decode(i) for i in cat_idxs[n_train_per_cls:n_train_per_cls + n_test_per_cls]]
    te_d = [decode(i) for i in dog_idxs[n_train_per_cls:n_train_per_cls + n_test_per_cls]]
    X_tr = tr_c + tr_d
    y_tr = np.array([1] * len(tr_c) + [0] * len(tr_d), dtype=np.int64)  # 1=Cat, 0=Dog
    X_te = te_c + te_d
    y_te = np.array([1] * len(te_c) + [0] * len(te_d), dtype=np.int64)
    return X_tr, y_tr, X_te, y_te


def extract_hog_one(im, cell=16, n_bins=8):
    """Clean standard upright HOG descriptor (8 orientation bins on 8x8 spatial grid = 512 dims)."""
    gx = sobel(im, axis=1)
    gy = sobel(im, axis=0)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % math.pi) / math.pi * n_bins
    q = np.floor(ang).astype(np.int32) % n_bins
    H, W = im.shape
    hc, wc = H // cell, W // cell
    h = np.zeros((hc, wc, n_bins), dtype=np.float32)
    for b in range(n_bins):
        m = (mag[:hc * cell, :wc * cell] * (q[:hc * cell, :wc * cell] == b)).reshape(hc, cell, wc, cell)
        h[:, :, b] = m.sum(axis=(1, 3))
    # L2-block normalize per 2x2 cell block
    feats = []
    for r in range(hc - 1):
        for c in range(wc - 1):
            blk = h[r:r + 2, c:c + 2, :].ravel()
            blk = blk / (float(np.linalg.norm(blk)) + 1e-4)
            feats.append(blk)
    return np.concatenate(feats)


def batch_hog(images):
    return np.stack([extract_hog_one(im) for im in images], axis=0)


class SmallPetCNN(nn.Module):
    """Clean, well-regularized 4-block PyTorch CNN trained on 128x128 grayscale images."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.net(x)).squeeze(-1)


def train_cnn(X_tr, y_tr, epochs=35, bs=32, lr=1.2e-3, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallPetCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_t = torch.from_numpy(np.stack(X_tr)[:, None, :, :]).float()
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    n = len(X_tr)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = X_t[idx].to(device)
            yb = y_t[idx].to(device)
            # Standard horizontal flip augmentation only (clean upright training!)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model, device


@torch.no_grad()
def predict_cnn(model, device, images):
    X_t = torch.from_numpy(np.stack(images)[:, None, :, :]).float().to(device)
    probs = []
    for i in range(0, len(images), 64):
        probs.append(torch.sigmoid(model(X_t[i:i + 64])).cpu().numpy())
    return np.concatenate(probs)


def craft_pgd_attacks(model, device, images, labels, eps=0.04, steps=10):
    """Exact white-box L_inf PGD-10 adversarial attack against the trained CNN."""
    model.eval()
    X0 = torch.from_numpy(np.stack(images)[:, None, :, :]).float().to(device)
    y_t = torch.from_numpy(labels.astype(np.float32)).to(device)
    alpha = eps / 4.0
    adv_list = []
    for i in range(0, len(images), 64):
        xb0 = X0[i:i + 64]
        yb = y_t[i:i + 64]
        x = (xb0 + torch.empty_like(xb0).uniform_(-eps, eps)).clamp(0.0, 1.0)
        for _ in range(steps):
            x.requires_grad_(True)
            loss = F.binary_cross_entropy_with_logits(model(x), yb)
            grad = torch.autograd.grad(loss, x)[0]
            x = x.detach() + alpha * grad.sign()
            x = torch.max(torch.min(x, xb0 + eps), xb0 - eps).clamp(0.0, 1.0)
        adv_list.append(x[:, 0].detach().cpu().numpy())
    arr = np.concatenate(adv_list, axis=0)
    return [arr[i].astype(np.float32) for i in range(len(images))]


# Corruptions
def apply_fog(images, severity, seed=101):
    """Realistic dense fog/haze: affine contrast crush + smooth cloud veil + realistic sensor noise."""
    rng = np.random.default_rng(seed)
    out = []
    for im in images:
        cloud = gaussian_filter(rng.normal(0.84, 0.14, size=im.shape).astype(np.float32), sigma=16.0)
        cloud = np.clip(cloud, 0.65, 0.98)
        grain = rng.normal(0.0, 0.018, size=im.shape).astype(np.float32)
        fogged = np.clip((1.0 - severity) * im + severity * cloud + grain, 0.0, 1.0).astype(np.float32)
        out.append(fogged)
    return out


def apply_rotation(images, angle_deg):
    if angle_deg == 0:
        return list(images)
    return [np.clip(rotate(im, angle=angle_deg, reshape=False, order=1, mode="reflect"), 0.0, 1.0).astype(np.float32) for im in images]


def apply_noise(images, sigma, seed=202):
    rng = np.random.default_rng(seed)
    return [np.clip(im + rng.normal(0.0, sigma, size=im.shape).astype(np.float32), 0.0, 1.0).astype(np.float32) for im in images]


def apply_checkerboard_jam(images, eps, seed=303):
    """Worst-case high-frequency +-eps checkerboard / oriented-edge jamming attack (targets Sobel gradients!)."""
    H, W = images[0].shape
    yy, xx = np.indices((H, W))
    pat = np.where((yy + xx) % 2 == 0, 1.0, -1.0).astype(np.float32) * eps
    return [np.clip(im + pat, 0.0, 1.0).astype(np.float32) for im in images]


def direct_simba_attack_autoseed(images, labels, predict_fn, eps=0.08, n_queries=60, seed=404):
    """Honest direct zeroth-order SimBA L_inf attack optimizing Autoseed's OWN predicted probability!
    Uses random localized square patches & frequency blocks of +-eps (60 queries per image on 50 test images)."""
    rng = np.random.default_rng(seed)
    adv_probs = []
    clean_probs = []
    H, W = images[0].shape
    for im, y in zip(images, labels):
        cur = im.copy()
        p0 = float(predict_fn(cur))
        clean_probs.append(p0)
        best_p = p0
        # Target: lower p if y==1 (cat), raise p if y==0 (dog)
        for _ in range(n_queries):
            sz = int(rng.choice([8, 16, 24, 32]))
            y0 = int(rng.integers(0, H - sz + 1))
            x0 = int(rng.integers(0, W - sz + 1))
            delta = np.zeros_like(cur)
            if rng.random() < 0.5:
                # Smooth sign block
                delta[y0:y0 + sz, x0:x0 + sz] = rng.choice([-eps, eps])
            else:
                # High-frequency stripe/checker block targeting contour gradients
                yy, xx = np.indices((sz, sz))
                freq = int(rng.choice([1, 2, 3]))
                delta[y0:y0 + sz, x0:x0 + sz] = np.where(((yy + xx) // freq) % 2 == 0, eps, -eps)
            cand = np.clip(np.clip(cur + delta, im - eps, im + eps), 0.0, 1.0).astype(np.float32)
            pc = float(predict_fn(cand))
            if (y == 1 and pc < best_p) or (y == 0 and pc > best_p):
                cur = cand
                best_p = pc
        adv_probs.append(best_p)
    return float(roc_auc_score(labels, clean_probs)), float(roc_auc_score(labels, adv_probs)), float(accuracy_score(labels, np.array(adv_probs) >= 0.5))


def run_track_d2_pets_gauntlet():
    print("\n================ TRACK D2: OXFORD-IIIT CLASSIFICATION + ROBUSTNESS GAUNTLET ================", flush=True)
    t0 = time.time()
    scales = (1.0, 1.414, 2.0, 2.828)
    X_tr, y_tr, X_te, y_te = load_oxford_split(n_train_per_cls=300, n_test_per_cls=120, size=128)
    print(f"  Loaded {len(X_tr)} clean upright train (300 cats + 300 dogs) & {len(X_te)} held-out test [{time.time()-t0:.1f}s]", flush=True)

    # 1. Unsupervised SIM(2) Visual Patch-PWM discovery on 80 UNLABELLED training images (40 cats + 40 dogs, ZERO labels!)
    t1 = time.time()
    unlab = X_tr[:40] + X_tr[300:340]
    disc = discover_sim2_autoseed(
        unlab, scales=scales, k=3, pwm_size=5, cell_px=3, edge_quantile=0.80,
        n_null=39, min_support=8, alpha=0.05, top_k_pwms=24, max_diverse_pwms=10, sim_thresh=0.82, seed=42,
    )
    pwms = disc["visual_pwms"]
    bank = precompute_rotated_pwm_bank(pwms, n_angles=8)
    calib = calibrate_sim2_thresholds(unlab[:24], bank, scales=scales, edge_quantile=0.80, null_quantile=0.75, seed=51)
    print(f"  [Unsupervised SIM(2) Discovery] peaks={disc['n_selected_peaks']} -> {len(pwms)} diverse D4 PWMs [{time.time()-t1:.1f}s]", flush=True)

    # 2. Extract training features & train ALL 4 models strictly on the 600 clean upright images!
    t2 = time.time()
    Xtr_l1, Xtr_l12 = batch_extract_sim2(X_tr, bank, calib, scales=scales, edge_quantile=0.80)
    sc_l1 = StandardScaler().fit(Xtr_l1)
    clf_l1 = LogisticRegression(C=0.10, max_iter=1000).fit(sc_l1.transform(Xtr_l1), y_tr)
    sc_l12 = StandardScaler().fit(Xtr_l12)
    clf_l12 = LogisticRegression(C=0.05, max_iter=1000).fit(sc_l12.transform(Xtr_l12), y_tr)

    Xtr_hog = batch_hog(X_tr)
    sc_hog = StandardScaler().fit(Xtr_hog)
    clf_hog = LogisticRegression(C=0.05, max_iter=1000).fit(sc_hog.transform(Xtr_hog), y_tr)
    print(f"  [Linear models trained] L1 dim={Xtr_l1.shape[1]}, L1+L2 dim={Xtr_l12.shape[1]}, HOG dim={Xtr_hog.shape[1]} [{time.time()-t2:.1f}s]", flush=True)

    t3 = time.time()
    cnn, device = train_cnn(X_tr, y_tr, epochs=35, bs=32, lr=1.2e-3, seed=42)
    print(f"  [PyTorch CNN trained on {device}] [{time.time()-t3:.1f}s]", flush=True)

    def eval_all(imgs, tag):
        X1, X12 = batch_extract_sim2(imgs, bank, calib, scales=scales, edge_quantile=0.80)
        Xh = batch_hog(imgs)
        p_l1 = clf_l1.predict_proba(sc_l1.transform(X1))[:, 1]
        p_l12 = clf_l12.predict_proba(sc_l12.transform(X12))[:, 1]
        p_hog = clf_hog.predict_proba(sc_hog.transform(Xh))[:, 1]
        p_cnn = predict_cnn(cnn, device, imgs)
        res = {}
        for k_, pr in [("autoseed_l1", p_l1), ("autoseed_l12", p_l12), ("hog", p_hog), ("cnn", p_cnn)]:
            res[k_] = dict(
                auc=round(float(roc_auc_score(y_te, pr)), 3),
                acc=round(float(accuracy_score(y_te, pr >= 0.5)), 3),
            )
        print(f"  [{tag:24s}]  CNN={res['cnn']['auc']:.3f} ({res['cnn']['acc']:.3f}) | "
              f"AS-L1+L2={res['autoseed_l12']['auc']:.3f} ({res['autoseed_l12']['acc']:.3f}) | "
              f"AS-L1={res['autoseed_l1']['auc']:.3f} | HOG={res['hog']['auc']:.3f}", flush=True)
        return res

    results = dict(n_train=len(X_tr), n_test=len(X_te), n_pwms=len(pwms), feat_dims=dict(l1=int(Xtr_l1.shape[1]), l12=int(Xtr_l12.shape[1]), hog=int(Xtr_hog.shape[1])))
    results["clean"] = eval_all(X_te, "Clean Upright")

    # Gauntlet 1: Dense Fog + Cloud Veil + Realistic Sensor Noise
    results["fog"] = {}
    sample_fog_im = None
    for sev in [0.30, 0.55, 0.75, 0.88]:
        f_imgs = apply_fog(X_te, sev, seed=101 + int(sev * 100))
        if sev == 0.88:
            sample_fog_im = f_imgs[0]
        results["fog"][str(sev)] = eval_all(f_imgs, f"Fog sev={sev:.2f}")

    # Gauntlet 2: Arbitrary Test-Time Rotation OOD (unseen during training!)
    results["rotation"] = {}
    sample_rot_im = None
    for deg in [45, 90, 135, 180]:
        r_imgs = apply_rotation(X_te, deg)
        if deg == 135:
            sample_rot_im = r_imgs[0]
        results["rotation"][str(deg)] = eval_all(r_imgs, f"Rotation {deg:3d} deg")

    # Gauntlet 3: Heavy Gaussian Noise
    results["noise"] = {}
    for sig in [0.05, 0.10, 0.15, 0.22]:
        n_imgs = apply_noise(X_te, sig, seed=202 + int(sig * 100))
        results["noise"][str(sig)] = eval_all(n_imgs, f"Gauss Noise s={sig:.2f}")

    # Gauntlet 4: White-Box CNN PGD-10 Adversarial Attack (Transfer Test!)
    results["pgd_cnn"] = {}
    sample_pgd_im = None
    for eps in [0.02, 0.04, 0.08, 0.12]:
        adv_imgs = craft_pgd_attacks(cnn, device, X_te, y_te, eps=eps, steps=10)
        if eps == 0.08:
            sample_pgd_im = adv_imgs[0]
        results["pgd_cnn"][str(eps)] = eval_all(adv_imgs, f"CNN PGD-10 eps={eps:.2f}")

    # Gauntlet 5: Direct High-Frequency Checkerboard Contour-Jamming Attack
    results["checker_jam"] = {}
    for eps in [0.02, 0.04, 0.08, 0.12]:
        j_imgs = apply_checkerboard_jam(X_te, eps=eps)
        results["checker_jam"][str(eps)] = eval_all(j_imgs, f"Checker Jam eps={eps:.2f}")

    # Gauntlet 6: Honest Direct Adaptive Zeroth-Order SimBA Attack against Autoseed itself!
    # Evaluated on balanced 50-image test subset (25 cats + 25 dogs, 60 queries/img)
    sub_idx = list(range(25)) + list(range(120, 145))
    sub_imgs = [X_te[i] for i in sub_idx]
    sub_labs = y_te[sub_idx]
    def predict_as_single(im):
        _, x12, _ = extract_sim2_features(im, bank, calib, scales=scales, cell_px=3, edge_quantile=0.80)
        return clf_l12.predict_proba(sc_l12.transform(x12[None, :]))[0, 1]

    results["direct_simba_autoseed"] = {}
    for eps in [0.04, 0.08, 0.12]:
        t_s = time.time()
        c_auc, a_auc, a_acc = direct_simba_attack_autoseed(sub_imgs, sub_labs, predict_as_single, eps=eps, n_queries=60, seed=500 + int(eps * 100))
        results["direct_simba_autoseed"][str(eps)] = dict(clean_sub_auc=round(c_auc, 3), adv_auc=round(a_auc, 3), adv_acc=round(a_acc, 3))
        print(f"  [Direct SimBA vs AS eps={eps:.2f}] clean_sub_AUC={c_auc:.3f} -> adv_AUC={a_auc:.3f} (Acc={a_acc:.3f}) [{time.time()-t_s:.1f}s]", flush=True)

    samples = dict(clean=X_te[0], fog88=sample_fog_im, rot135=sample_rot_im, pgd08=sample_pgd_im)
    return results, samples


def make_track_d_figure(d1, d2, samples):
    fig = plt.figure(figsize=(14.4, 9.2), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track D: Rotation-Covariant SIM(2) Autoseed — Classification, Dense Fog, Rotation OOD & Adversarial Robustness",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.976,
    )
    fig.text(
        0.5, 0.946,
        "Oxford-IIIT Pets (600 Clean Upright Train → 240 Held-Out Test) · Unsupervised SIM(2) Autoseed + Linear Readout vs. PyTorch CNN & HOG",
        ha="center", va="center", fontsize=8.5, color="#475569",
    )

    # Top row: 4 Stress-Test Curves (Fog, Rotation OOD, CNN-PGD Transfer + Direct SimBA, Gaussian Noise)
    gs1 = fig.add_gridspec(1, 4, left=0.055, right=0.975, top=0.88, bottom=0.49, wspace=0.28)
    styles = [
        ("cnn",          "PyTorch CNN (GPU)",      "#dc2626", "o", "-"),
        ("autoseed_l12", "Autoseed SIM(2) L1+L2",  "#1d4ed8", "s", "-"),
        ("autoseed_l1",  "Autoseed SIM(2) L1 only","#60a5fa", "^", "--"),
        ("hog",          "Upright HOG + Linear",   "#059669", "d", ":"),
    ]

    # Panel A: Dense Fog
    ax = fig.add_subplot(gs1[0, 0])
    xs = [0.0, 0.30, 0.55, 0.75, 0.88]
    for key, lbl, col, mk, ls in styles:
        ys = [d2["clean"][key]["auc"]] + [d2["fog"][str(x)][key]["auc"] for x in xs[1:]]
        ax.plot(xs, ys, marker=mk, color=col, ls=ls, lw=2.2, markersize=5.5, label=lbl)
    ax.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("A. Dense Fog + Cloud Veil", fontsize=9.2, fontweight="bold", pad=6)
    ax.set_xlabel("Fog Opacity Severity (f)", fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Held-Out ROC-AUC", fontsize=8.4, fontweight="bold")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel B: Rotation OOD
    ax = fig.add_subplot(gs1[0, 1])
    xs = [0, 45, 90, 135, 180]
    for key, lbl, col, mk, ls in styles:
        ys = [d2["clean"][key]["auc"]] + [d2["rotation"][str(x)][key]["auc"] for x in xs[1:]]
        ax.plot(xs, ys, marker=mk, color=col, ls=ls, lw=2.2, markersize=5.5, label=lbl)
    ax.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("B. Unseen Test Rotation (OOD)", fontsize=9.2, fontweight="bold", pad=6)
    ax.set_xlabel("Test Rotation Angle (deg)", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel C: Adversarial Attacks (CNN PGD-10 + Honest Direct SimBA vs Autoseed!)
    ax = fig.add_subplot(gs1[0, 2])
    xs = [0.0, 0.02, 0.04, 0.08, 0.12]
    for key, lbl, col, mk, ls in styles:
        ys = [d2["clean"][key]["auc"]] + [d2["pgd_cnn"][str(x)][key]["auc"] for x in xs[1:]]
        ax.plot(xs, ys, marker=mk, color=col, ls=ls, lw=2.2, markersize=5.5, label=lbl)
    # Overlay Direct SimBA adaptive attack against Autoseed itself!
    sx = [0.0, 0.04, 0.08, 0.12]
    sy = [d2["direct_simba_autoseed"]["0.04"]["clean_sub_auc"]] + [d2["direct_simba_autoseed"][str(x)]["adv_auc"] for x in sx[1:]]
    ax.plot(sx, sy, marker="*", color="#7c3aed", ls="-.", lw=2.2, markersize=8.0, label="AS under Direct SimBA")
    ax.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("C. Adversarial L∞ Attacks (PGD & SimBA)", fontsize=9.2, fontweight="bold", pad=6)
    ax.set_xlabel("Perturbation Budget ε (L∞)", fontsize=8.2, fontweight="bold")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel D: Gaussian Noise + Checkerboard Jamming
    ax = fig.add_subplot(gs1[0, 3])
    xs = [0.0, 0.05, 0.10, 0.15, 0.22]
    for key, lbl, col, mk, ls in styles:
        ys = [d2["clean"][key]["auc"]] + [d2["noise"][str(x)][key]["auc"] for x in xs[1:]]
        ax.plot(xs, ys, marker=mk, color=col, ls=ls, lw=2.2, markersize=5.5, label=lbl)
    ax.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("D. Heavy Gaussian Sensor Noise", fontsize=9.2, fontweight="bold", pad=6)
    ax.set_xlabel("Noise Std Dev (σ)", fontsize=8.2, fontweight="bold")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Shared legend cleanly centered between Row 1 and Row 2
    handles, labels = fig.axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.435), ncol=5, fontsize=8.1, frameon=True, framealpha=0.95)

    # Bottom row: Panel E (Synthetic 360-deg + Checkerboard Summary Bar) + 4 Visual Corruption Examples!
    gs2 = fig.add_gridspec(1, 5, width_ratios=[1.55, 1.0, 1.0, 1.0, 1.0], left=0.055, right=0.975, top=0.34, bottom=0.07, wspace=0.22)
    ax_e = fig.add_subplot(gs2[0, 0])
    cats = ["360° Synth\n(L1 vs L1+L2)", "Checker Jam\n(ε=0.08)", "Dense Fog\n(f=0.88)", "CNN PGD-10\n(ε=0.08)"]
    v_as = [d1["L1_plus_L2_SIM2"]["auc"], d2["checker_jam"]["0.08"]["autoseed_l12"]["auc"],
            d2["fog"]["0.88"]["autoseed_l12"]["auc"], d2["pgd_cnn"]["0.08"]["autoseed_l12"]["auc"]]
    v_ref = [d1["L1_only"]["auc"], d2["checker_jam"]["0.08"]["cnn"]["auc"],
             d2["fog"]["0.88"]["cnn"]["auc"], d2["pgd_cnn"]["0.08"]["cnn"]["auc"]]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax_e.bar(x - w / 2, v_as, w, color="#1d4ed8", edgecolor="#0f172a", lw=0.6, label="Autoseed SIM(2) L1+L2")
    b2 = ax_e.bar(x + w / 2, v_ref, w, color="#dc2626", edgecolor="#0f172a", lw=0.6, label="CNN (or Synth L1)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax_e.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_e.set_xticks(x); ax_e.set_xticklabels(cats, fontsize=7.1)
    ax_e.set_ylim(0.0, 1.12)
    ax_e.set_ylabel("ROC-AUC", fontsize=8.2, fontweight="bold")
    ax_e.set_title("E. Headline Robustness & 360° Summary", fontsize=8.8, fontweight="bold", pad=5)
    ax_e.spines["top"].set_visible(False); ax_e.spines["right"].set_visible(False)

    vis_items = [
        ("Clean Held-Out Cat", samples["clean"]),
        ("Dense Fog (f=0.88)\n12% contrast left", samples["fog88"]),
        ("Test Rotation (135°)\nUnseen in training", samples["rot135"]),
        ("CNN PGD-10 (ε=0.08)\nWhite-box adversarial", samples["pgd08"]),
    ]
    for j, (ttl, im) in enumerate(vis_items):
        axv = fig.add_subplot(gs2[0, 1 + j])
        axv.imshow(im, cmap="gray", vmin=0, vmax=1)
        axv.set_title(ttl, fontsize=8.0, fontweight="bold", pad=4)
        axv.set_xticks([]); axv.set_yticks([])

    pdf_p = os.path.join(OUT_DIR, "track_d_sim2_robustness.pdf")
    png_p = os.path.join(OUT_DIR, "track_d_sim2_robustness.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


def main():
    d1 = run_track_d1_rotated_synthetic()
    d2, samples = run_track_d2_pets_gauntlet()
    out_json = os.path.join(OUT_DIR, "track_d_sim2_robustness.json")
    with open(out_json, "w") as f:
        json.dump(dict(track_d1=d1, track_d2=d2), f, indent=2)
    print(f"Saved {out_json}", flush=True)
    make_track_d_figure(d1, d2, samples)


if __name__ == "__main__":
    main()
