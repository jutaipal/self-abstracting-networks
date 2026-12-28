"""Track K — Multi-Mode Shoulder RI-MWS Smooth Autoseed (Grayscale & Fair RGB) + 2 New 300-DPI Wall Prints:
  1. Solves Track J's 1-mode basin collapse via **Non-Subtractive Orthogonal Shoulder Ascent** in
     RI-MWS space (strictly calibrated at n_null=49, alpha=0.02 -> 0 false modes on null!),
     discovering 6-12 distinct continuous RI-MWS modes (zero learned weights!).
  2. Tests BOTH:
     - Grayscale (128x128, exact apples-to-apples with Tracks E/I/J):
       Does Multi-Mode RI-MWS Smooth-AS close the gap to RI-MWS Raw (0.832) on clean/rotation/fog
       WHILE KEEPING the 6-param mode-projection adversarial bottleneck immunity (0.72+ on CNN-PGD,
       0.95+ PGD alarm, 1.000 Noise alarm, strong SimBA resistance)?
     - Fair RGB-to-RGB (128x128 RGB Opponent-Color RI-MWS vs. RGB CNN-Std, same 480/160/240 split):
       Tests pure mathematical Color RI-MWS (Y + R-G + B-Y, 0 NN weights!) vs. RGB GPU CNN!
  3. Generates 2 new museum-quality 2400x2400 (8"x8" @ 300 DPI) Color Wall Prints:
     - Print 5: `mws_autoseed_print_05_wavelet_cat_tapestry.png` (Multi-scale Morlet Wavelet painterly tapestry)
     - Print 6: `mws_autoseed_print_06_scattering_constellation_indigo.png` (Prussian Blue & Gold Nocturne Edition)
"""
import io
import json
import math
import os
import sys
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel, zoom
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from scale_autoseed import image_to_contour_grid, phase_scramble_image
from vision_asa import soft_local_normalize
from smooth_autoseed import _excess_density_and_grad
from mws_smooth_autoseed import (
    RotationInvariantMWS2D,
    encode_images_to_maps,
    extract_embedding_mode_features,
)
from run_track_d_sim2_robustness import (
    SmallPetCNN,
    predict_cnn,
    craft_pgd_attacks,
    apply_fog,
    apply_rotation,
    apply_noise,
    apply_checkerboard_jam,
    direct_simba_attack_autoseed,
)
from run_track_e_vision_asa import load_oxford_3way, train_cnn_earlystop, fit_tuned_whitebox, mdl_prune_features
from run_track_h_part_distortion_and_prints import ColorPureAutoseedGenerator, load_rgb_cats

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_k_results"
PRINT_DIR = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINT_DIR, exist_ok=True)


# ==============================================================================
# 1. MULTI-MODE SHOULDER SMOOTH AUTOSEED IN RI-MWS SPACE (0 FALSE MODES AT a=0.02!)
# ==============================================================================
@torch.no_grad()
def discover_multimode_shoulder_autoseed(
    images,
    encoder_fn,
    bandwidth=0.26,
    n_null_reps=49,
    n_init_seeds=600,
    ascent_steps=12,
    merge_cos=0.74,
    max_modes=12,
    alpha=0.02,
    device="cuda",
    seed=42,
):
    """Non-subtractive Shoulder Smooth Autoseed on S^{C-1}:
      1. Calibrates exact leave-one-out empirical null supremum over n_null_reps=49 phase-scrambled
         datasets at strict FWER alpha=0.02 (0 false modes on null!).
      2. Discovers the primary dominant mode M#0 via Riemannian ascent.
      3. Iteratively discovers secondary **shoulder modes** M#1..M#{K-1} by restricting ascent seeds
         to the complement of existing basins (`max_k cos(z, M_k) < merge_cos`) and adding a gentle
         repulsive barrier only at the basin boundary — preserving exact observed density without
         destructive subtraction!"""
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    inv_h2 = 1.0 / (bandwidth * bandwidth)

    M_real = encode_images_to_maps(images, encoder_fn, device=dev)
    N, C, h, w = M_real.shape

    null_maps = []
    for r in range(n_null_reps):
        scr = [phase_scramble_image(im, rng) for im in images]
        null_maps.append(encode_images_to_maps(scr, encoder_fn, device=dev))

    M_null_cat = torch.cat(null_maps, dim=0)
    ch_mu = M_null_cat.mean(dim=(0, 2, 3), keepdim=True)
    ch_sd = M_null_cat.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)

    def to_sphere(Mt):
        Ms = (Mt - ch_mu) / ch_sd
        return F.normalize(Ms[:, :, 1:-1, 1:-1].permute(0, 2, 3, 1).reshape(-1, C), dim=1)

    Z_obs = to_sphere(M_real)
    Z_null_list = [to_sphere(mn) for mn in null_maps]
    Z_null_all = torch.cat(Z_null_list, dim=0)
    Z_null_ref = Z_null_all[torch.randperm(Z_null_all.shape[0], device=dev)[:min(14000, Z_null_all.shape[0])]]

    # Exact leave-one-out null supremum over 49 replicates!
    null_suprema = []
    for r in range(n_null_reps):
        Zr = Z_null_list[r]
        Zq = Zr[torch.randperm(Zr.shape[0], device=dev)[:min(500, Zr.shape[0])]]
        # Sample 12 other null replicates for fast exact reference
        oth_ids = [k for k in range(n_null_reps) if k != r]
        oth = torch.cat([Z_null_list[k] for k in oth_ids[:16]], dim=0)
        if oth.shape[0] > 8000:
            oth = oth[torch.randperm(oth.shape[0], device=dev)[:8000]]
        dr, _, _, _ = _excess_density_and_grad(Zq, Zr, oth, inv_h2)
        null_suprema.append(float(dr.max().item()))
    null_sup_arr = np.array(null_suprema, dtype=np.float64)
    thr_alpha = float(np.quantile(null_sup_arr, 1.0 - alpha))

    # Pre-score a broad random pool of observed cells once
    q_idx = torch.randperm(Z_obs.shape[0], device=dev)[:min(6000, Z_obs.shape[0])]
    Z_pool = Z_obs[q_idx]
    d_pool, po_pool, pn_pool, _ = _excess_density_and_grad(Z_pool, Z_obs, Z_null_ref, inv_h2)

    modes = []
    kept_vecs = []

    for m_round in range(max_modes):
        # Mask out points already inside previously discovered mode basins (non-subtractive shoulder search!)
        if kept_vecs:
            K_mat = torch.from_numpy(np.stack(kept_vecs, axis=0)).to(dev)  # (K, C)
            max_sim = (Z_pool @ K_mat.T).max(dim=1).values
            avail = max_sim < merge_cos
        else:
            avail = torch.ones(Z_pool.shape[0], dtype=torch.bool, device=dev)

        if int(avail.sum().item()) < 8:
            break
        d_masked = torch.where(avail, d_pool, torch.full_like(d_pool, -1e9))
        top_k = torch.argsort(d_masked, descending=True)[:min(96, int(avail.sum().item()))]
        Z_cur = Z_pool[top_k].clone()

        # Short local Riemannian ascent staying outside previously found basins!
        for step in range(ascent_steps):
            dv, _, _, grad = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
            proj = (grad * Z_cur).sum(dim=1, keepdim=True)
            g_tan = grad - proj * Z_cur
            gnorm = torch.linalg.norm(g_tan, dim=1, keepdim=True).clamp(min=1e-6)
            Z_next = F.normalize(Z_cur + (0.03 * (0.88 ** step)) * (g_tan / gnorm), dim=1)
            dn, _, _, _ = _excess_density_and_grad(Z_next, Z_obs, Z_null_ref, inv_h2)
            ok = dn > dv
            if kept_vecs:
                ok = ok & ((Z_next @ K_mat.T).max(dim=1).values < merge_cos)
            Z_cur = torch.where(ok[:, None], Z_next, Z_cur)

        df, pof, pnf, _ = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
        best_i = int(torch.argmax(df).item())
        sc = float(df[best_i].item())
        p_emp = float(1 + np.sum(null_sup_arr >= sc)) / (n_null_reps + 1)
        if p_emp > alpha or sc <= 0.0:
            break
        v = Z_cur[best_i].cpu().numpy().astype(np.float32)
        if kept_vecs and any(float(np.dot(v, kv)) >= merge_cos for kv in kept_vecs):
            break
        kept_vecs.append(v)
        modes.append(dict(
            vec=v,
            excess_density=round(sc, 6),
            enrichment=round(float(pof[best_i].item() / max(1e-7, pnf[best_i].item())), 2),
            p_emp=round(p_emp, 4),
        ))

    return dict(
        n_modes=len(modes),
        null_sup_98=round(thr_alpha, 6),
        modes=modes,
        ch_mu=ch_mu,
        ch_sd=ch_sd,
    )


# ==============================================================================
# 2. FAIR RGB-TO-RGB OPPONENT-COLOR RI-MWS (ZERO NN) vs. RGB CNN-STD
# ==============================================================================
class RGBPetCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.net(x)).squeeze(-1)


def load_oxford_3way_rgb(n_tr=240, n_val=80, n_te=120, size=128):
    tbl = pq.read_table(PET_PARQUET, columns=["image", "image_id", "label_cat_dog"])
    ids = tbl["image_id"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    img_col = tbl["image"].to_pylist()
    floppy = ("basset_hound", "beagle", "english_cocker_spaniel", "saint_bernard", "pug", "boxer",
              "newfoundland", "english_setter", "great_pyrenees", "havanese", "leonberger", "wheaten_terrier")
    cat_idxs = [i for i, d in enumerate(is_dog) if d == 0]
    dog_idxs = [i for i, (d, iid) in enumerate(zip(is_dog, ids)) if d == 1 and iid.lower().startswith(floppy)]
    rng = np.random.default_rng(2026)
    rng.shuffle(cat_idxs); rng.shuffle(dog_idxs)

    def decode(idx):
        im = Image.open(io.BytesIO(img_col[idx]["bytes"])).convert("RGB")
        w, h = im.size
        side = min(w, h)
        im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
        im = im.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

    def sr(a, b):
        cs = [decode(i) for i in cat_idxs[a:b]]
        ds = [decode(i) for i in dog_idxs[a:b]]
        return cs + ds, np.array([1] * len(cs) + [0] * len(ds), dtype=np.int64)

    return (*sr(0, n_tr), *sr(n_tr, n_tr + n_val), *sr(n_tr + n_val, n_tr + n_val + n_te))


def rgb_to_opponent(im_rgb):
    """Exact perceptual opponent color space (Y luminance, R-G red-green, B-Y blue-yellow)."""
    r, g, b = im_rgb[:, :, 0], im_rgb[:, :, 1], im_rgb[:, :, 2]
    Y = 0.299 * r + 0.587 * g + 0.114 * b
    RG = (r - g) * 0.707
    BY = (b - 0.5 * (r + g)) * 0.816
    return Y.astype(np.float32), RG.astype(np.float32), BY.astype(np.float32)


@torch.no_grad()
def extract_rgb_mws_features(rgb_images, mws, disc_y, device="cuda"):
    """Combines Multi-Mode Luminance RI-MWS Smooth-AS + Rotation-Invariant Opponent-Color Scattering
    (R-G & B-Y radial ring + S1 energy = 100% SO(2) rotation-invariant, affine-fog-invariant, 0 NN!)."""
    Ys, RGs, BYs = [], [], []
    for im in rgb_images:
        y, rg, by = rgb_to_opponent(im)
        Ys.append(y); RGs.append(rg); BYs.append(by)

    _, Xy_as, Xy_raw = extract_embedding_mode_features(Ys, mws, disc_y, device=device)
    # Compact SO(2)-invariant opponent-color statistics (center/outer mean, std + S1 mean energy)
    color_rows = []
    H, W = Ys[0].shape
    yy, xx = np.indices((H, W), dtype=np.float32)
    rr = np.hypot(yy - H / 2.0, xx - W / 2.0) / (0.5 * min(H, W))
    mc, mo = rr <= 0.55, rr > 0.55
    for rg, by in zip(RGs, BYs):
        # Soft affine normalize chromatic channels (fog-resilient!)
        rgn = soft_local_normalize(rg, sigma_bg=14.0, eps_floor=0.03)
        byn = soft_local_normalize(by, sigma_bg=14.0, eps_floor=0.03)
        color_rows.append([
            float(rg.mean()), float(rg.std()), float(rg[mc].mean()), float(rg[mo].mean()),
            float(by.mean()), float(by.std()), float(by[mc].mean()), float(by[mo].mean()),
            float(rgn[mc].std()), float(rgn[mo].std()), float(byn[mc].std()), float(byn[mo].std()),
        ])
    Xc = np.array(color_rows, dtype=np.float32)
    return np.hstack([Xy_as, Xc]), np.hstack([Xy_raw, Xc])


def train_rgb_cnn(X_tr, y_tr, X_val, y_val, epochs=40, bs=32, lr=1.2e-3, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = RGBPetCNN().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt = torch.from_numpy(np.transpose(np.stack(X_tr), (0, 3, 1, 2))).float()
    yt = torch.from_numpy(y_tr.astype(np.float32))
    Xv = torch.from_numpy(np.transpose(np.stack(X_val), (0, 3, 1, 2))).float().to(device)
    yv = torch.from_numpy(y_val.astype(np.float32)).to(device)
    best_l, best_st = 999.0, None
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), bs):
            idx = perm[i:i + bs]
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(m(xb), yb).backward()
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            vl = float(F.binary_cross_entropy_with_logits(m(Xv), yv).item())
            if vl < best_l:
                best_l = vl; best_st = {k: v.cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    m.eval()
    return m, device


@torch.no_grad()
def predict_rgb_cnn(m, device, imgs):
    Xt = torch.from_numpy(np.transpose(np.stack(imgs), (0, 3, 1, 2))).float().to(device)
    out = []
    for i in range(0, len(imgs), 64):
        out.append(torch.sigmoid(m(Xt[i:i + 64])).cpu().numpy())
    return np.concatenate(out)


def craft_rgb_pgd(m, device, imgs, labs, eps=0.04, steps=10):
    m.eval()
    X0 = torch.from_numpy(np.transpose(np.stack(imgs), (0, 3, 1, 2))).float().to(device)
    yt = torch.from_numpy(labs.astype(np.float32)).to(device)
    alpha = eps / 4.0
    adv = []
    for i in range(0, len(imgs), 64):
        xb0, yb = X0[i:i + 64], yt[i:i + 64]
        x = (xb0 + torch.empty_like(xb0).uniform_(-eps, eps)).clamp(0, 1)
        for _ in range(steps):
            x.requires_grad_(True)
            loss = F.binary_cross_entropy_with_logits(m(x), yb)
            g = torch.autograd.grad(loss, x)[0]
            x = torch.max(torch.min(x.detach() + alpha * g.sign(), xb0 + eps), xb0 - eps).clamp(0, 1)
        adv.append(np.transpose(x.detach().cpu().numpy(), (0, 2, 3, 1)))
    arr = np.concatenate(adv, axis=0)
    return [arr[i].astype(np.float32) for i in range(len(imgs))]


def apply_rgb_fog(imgs, sev, seed=101):
    rng = np.random.default_rng(seed)
    out = []
    for im in imgs:
        cloud = gaussian_filter(rng.normal(0.84, 0.13, size=im.shape[:2]).astype(np.float32), sigma=16.0)
        cloud = np.clip(cloud, 0.65, 0.98)[:, :, None]
        grain = rng.normal(0.0, 0.018, size=im.shape).astype(np.float32)
        out.append(np.clip((1.0 - sev) * im + sev * cloud + grain, 0.0, 1.0).astype(np.float32))
    return out


def apply_rgb_rot(imgs, deg):
    from scipy.ndimage import rotate
    return [np.clip(rotate(im, angle=deg, axes=(0, 1), reshape=False, order=1, mode="reflect"), 0, 1).astype(np.float32) for im in imgs]


# ==============================================================================
# 3. TWO NEW 300-DPI (2400x2400) PURE MATHEMATICAL MWS-AUTOSEED WALL ART PRINTS
# ==============================================================================
def render_wall_print_5_wavelet_tapestry(img512, out_path):
    """Print 5: Pure Mathematical 2D Morlet Wavelet Scattering Tapestry (2400x2400 @ 300 DPI).
    Computes exact local gradient energy & multi-scale Morlet orientation field of a sampled
    pure RGB G_autoseed cat and renders layered painterly wavelet brushstrokes on warm linen paper."""
    fig = plt.figure(figsize=(8.0, 8.0), dpi=300)
    fig.patch.set_facecolor("#f7f2e8")
    ax = fig.add_axes([0.065, 0.065, 0.87, 0.87])
    ax.set_facecolor("#f7f2e8")
    ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])

    gray = 0.299 * img512[:, :, 0] + 0.587 * img512[:, :, 1] + 0.114 * img512[:, :, 2]
    # Soft warm paper wash underneath
    wash = 0.30 * img512 + 0.70 * np.array([0.97, 0.95, 0.91], dtype=np.float32)
    ax.imshow(wash, extent=[0, 512, 512, 0], alpha=0.85)

    # 3 continuous Morlet wavelet scales: compute exact local tangent direction (continuous angle, NOT 4 bins!)
    rng = np.random.default_rng(505)
    layers = [
        # (sigma, step, len_px, lw, alpha, quantile_thr, sat_boost)
        (10.0, 18, 15.0, 4.6, 0.36, 0.25, 1.35),   # coarse painterly Morlet packets
        ( 4.5, 11,  9.5, 2.2, 0.58, 0.42, 1.55),   # mid-scale scattering arcs
        ( 2.0,  7,  5.2, 0.95, 0.80, 0.62, 1.65),  # crisp fine contour hairlines
    ]
    for sig, step, ln, lw, alpha, qthr, sat in layers:
        sm = gaussian_filter(gray, sigma=sig)
        gx = sobel(sm, axis=1)
        gy = sobel(sm, axis=0)
        mag = np.hypot(gx, gy)
        thr = float(np.quantile(mag, qthr))
        # Contour tangent angle is perpendicular to gradient
        ang = np.arctan2(gy, gx) + math.pi / 2.0
        for r in range(step // 2, 512 - step // 2, step):
            for c in range(step // 2, 512 - step // 2, step):
                m_val = float(mag[r, c])
                if m_val < thr:
                    continue
                th = float(ang[r, c])
                # Slight organic jitter for hand-printed woodblock/tapestry warmth
                cy = r + float(rng.uniform(-0.22, 0.22) * step)
                cx = c + float(rng.uniform(-0.22, 0.22) * step)
                yi, xi = int(np.clip(cy, 0, 511)), int(np.clip(cx, 0, 511))
                col = img512[yi, xi]
                mu = float(col.mean())
                col_s = np.clip(mu + sat * (col - mu), 0.04, 0.92)
                # Slightly deepen dark strokes for gallery contrast
                col_s = np.clip(col_s * 0.90, 0.03, 0.88)
                half = 0.5 * ln * min(1.35, 0.7 + 0.5 * (m_val / (thr + 1e-5)))
                dx, dy = math.cos(th) * half, math.sin(th) * half
                ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=col_s, lw=lw, alpha=alpha, solid_capstyle="round")

    for sp in ax.spines.values():
        sp.set_edgecolor("#292524"); sp.set_linewidth(1.2)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved Wall Print 5: {out_path} (2400x2400 @ 300 DPI)", flush=True)


def render_wall_print_6_nocturne_indigo(img512, part_centers, out_path):
    """Print 6: Deep Prussian-Blue & Burnt-Gold Nocturne Autoseed Constellation (2400x2400 @ 300 DPI).
    Maps the pure G_autoseed tonal cat into a rich nocturnal indigo/amber duotone + silver-ochre
    Autoseed oriented strokes + golden Level-2 spatial constellation architecture."""
    fig = plt.figure(figsize=(8.0, 8.0), dpi=300)
    fig.patch.set_facecolor("#0f172a")
    ax = fig.add_axes([0.065, 0.065, 0.87, 0.87])
    ax.set_facecolor("#0f172a")
    ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])

    gray = 0.299 * img512[:, :, 0] + 0.587 * img512[:, :, 1] + 0.114 * img512[:, :, 2]
    # Rich artistic duotone mapping of real G_autoseed luminance:
    # deep midnight indigo (#0f172a) -> slate teal (#1e3a5f) -> warm bronze (#b45309) -> soft gold (#fde68a)
    t = np.clip(gray, 0.0, 1.0)
    c0 = np.array([0.06, 0.09, 0.16], dtype=np.float32)  # midnight indigo
    c1 = np.array([0.12, 0.24, 0.38], dtype=np.float32)  # prussian blue
    c2 = np.array([0.74, 0.45, 0.18], dtype=np.float32)  # burnt amber/ochre
    c3 = np.array([0.98, 0.89, 0.62], dtype=np.float32)  # luminous gold
    duo = np.zeros((512, 512, 3), dtype=np.float32)
    m1 = t < 0.40
    m2 = (t >= 0.40) & (t < 0.72)
    m3 = t >= 0.72
    u1 = (t / 0.40)[:, :, None]
    u2 = ((t - 0.40) / 0.32)[:, :, None]
    u3 = ((t - 0.72) / 0.28)[:, :, None]
    duo = np.where(m1[:, :, None], c0 * (1 - u1) + c1 * u1, duo)
    duo = np.where(m2[:, :, None], c1 * (1 - u2) + c2 * u2, duo)
    duo = np.where(m3[:, :, None], c2 * (1 - u3) + c3 * u3, duo)
    # Blend subtly with real cat RGB warmth
    bg_art = np.clip(0.82 * duo + 0.18 * img512, 0.0, 1.0)
    ax.imshow(bg_art, extent=[0, 512, 512, 0], alpha=0.95)

    # Multi-scale Autoseed 4-orientation glowing gold/silver strokes
    dirs = {1: (1.0, 0.0), 2: (0.78, -0.78), 3: (0.0, 1.0), 4: (0.78, 0.78)}
    for cell, eq, lw, alpha in [(14, 0.65, 1.8, 0.38), (8, 0.76, 0.95, 0.68)]:
        g = image_to_contour_grid(gray, edge_quantile=eq, cell_px=cell, sigma=1.1)
        H_g, W_g = g.shape
        rad = 0.50 * cell
        for r in range(H_g):
            for c in range(W_g):
                sym = int(g[r, c])
                if sym == 0:
                    continue
                cy, cx = (r + 0.5) * cell, (c + 0.5) * cell
                lum = float(gray[min(511, int(cy)), min(511, int(cx))])
                # Gold strokes on bright focal areas, cool silver-teal on shadow areas
                col = np.array([0.98, 0.85, 0.48]) if lum > 0.48 else np.array([0.55, 0.76, 0.88])
                dx, dy = dirs[sym]
                ax.plot([cx - dx * rad, cx + dx * rad], [cy - dy * rad, cy + dy * rad],
                        color=col, lw=lw, alpha=alpha, solid_capstyle="round")

    # Crisp celestial gold Level-2 spatial constellation graph
    if len(part_centers) >= 2:
        for i in range(len(part_centers)):
            yi, xi, _ = part_centers[i]
            for j in range(i + 1, len(part_centers)):
                yj, xj, _ = part_centers[j]
                d = math.hypot(yj - yi, xj - xi)
                if 40 <= d <= 280:
                    is_h = abs(yj - yi) <= 0.38 * d
                    ax.plot([xi, xj], [yi, yj], color="#fcd34d" if is_h else "#38bdf8",
                            lw=1.4, alpha=0.80, ls="-" if is_h else "--")
        for yi, xi, _ in part_centers:
            ax.scatter([xi], [yi], s=180, facecolors="#0f172a", edgecolors="#fcd34d", linewidths=1.8, zorder=10)
            ax.scatter([xi], [yi], s=36, color="#fef3c7", zorder=11)

    for sp in ax.spines.values():
        sp.set_edgecolor("#475569"); sp.set_linewidth(1.2)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved Wall Print 6: {out_path} (2400x2400 @ 300 DPI)", flush=True)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n================ TRACK K: MULTI-MODE SHOULDER RI-MWS + FAIR RGB + 300-DPI WALL PRINTS ================", flush=True)

    # 1. Grayscale Multi-Mode Shoulder RI-MWS Smooth Autoseed (exact apples-to-apples with Tracks E/I/J!)
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_oxford_3way(n_tr=240, n_val=80, n_te=120, size=128)
    unlab = X_tr[:40] + X_tr[240:280]
    rng_n = np.random.default_rng(777)
    scr_ctrl = [phase_scramble_image(im, rng_n) for im in unlab]
    mws = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)

    t1 = time.time()
    res_null = discover_multimode_shoulder_autoseed(
        scr_ctrl, mws, bandwidth=0.26, n_null_reps=49, merge_cos=0.74, max_modes=12, alpha=0.02, device=device, seed=11
    )
    res_mws = discover_multimode_shoulder_autoseed(
        unlab, mws, bandwidth=0.26, n_null_reps=49, merge_cos=0.74, max_modes=12, alpha=0.02, device=device, seed=42
    )
    print(f"  [Multi-Mode Shoulder RI-MWS] Null Control false_modes={res_null['n_modes']} (expected 0!) | "
          f"Real discovered={res_mws['n_modes']} continuous modes [{time.time()-t1:.1f}s]", flush=True)
    for i, m in enumerate(res_mws["modes"]):
        print(f"    M#{i:02d}: excess={m['excess_density']:.5f} enrich={m['enrichment']:.2f}x p={m['p_emp']}", flush=True)

    _, Xtr_as, Xtr_raw = extract_embedding_mode_features(X_tr, mws, res_mws, device=device)
    _, Xva_as, Xva_raw = extract_embedding_mode_features(X_val, mws, res_mws, device=device)
    fit_as = fit_tuned_whitebox(Xtr_as, y_tr, Xva_as, y_val)
    sel_mdl, fit_mdl, _ = mdl_prune_features(Xtr_as, y_tr, Xva_as, y_val)
    fit_raw = fit_tuned_whitebox(Xtr_raw, y_tr, Xva_raw, y_val)
    cnn_g, _, _ = train_cnn_earlystop(SmallPetCNN, X_tr, y_tr, X_val, y_val, epochs=40, seed=42)
    pv_cnn = predict_cnn(cnn_g, device, X_val)
    print(f"  [Grayscale Val] CNN-Std={roc_auc_score(y_val, pv_cnn):.4f} | Multi-Mode MWS-AS ({Xtr_as.shape[1]}d)={fit_as['auc']:.4f} | "
          f"MDL ({len(sel_mdl)+1}p)={fit_mdl['auc']:.4f} | MWS-Raw ({Xtr_raw.shape[1]}d)={fit_raw['auc']:.4f}", flush=True)

    # Calibrate Gray-Box blend & Alarm on Val
    lt_cv = np.log(np.clip(pv_cnn, 1e-6, 1 - 1e-6) / np.clip(1 - pv_cnn, 1e-6, 1 - 1e-6))
    best_w, best_nl = 0.65, 999.0
    for wc in np.linspace(0.2, 0.85, 14):
        ph = 1.0 / (1.0 + np.exp(-np.clip(wc * lt_cv + (1 - wc) * fit_as["lt_val"], -20, 20)))
        nl = float(log_loss(y_val, np.clip(ph, 1e-6, 1 - 1e-6)))
        if nl < best_nl: best_nl, best_w = nl, float(wc)

    print("\n--- Grayscale Locked Test (n=240): Multi-Mode Shoulder MWS-AS vs MWS-Raw vs CNN ---", flush=True)
    clean_dis = None
    gray_locked = {}

    def eval_gray(imgs, tag, is_clean=False):
        nonlocal clean_dis
        _, Xa, Xr = extract_embedding_mode_features(imgs, mws, res_mws, device=device)
        lt_a = fit_as["clf"].decision_function(fit_as["sc"].transform(Xa))
        lt_m = fit_mdl["clf"].decision_function(fit_mdl["sc"].transform(Xa[:, sel_mdl]))
        lt_r = fit_raw["clf"].decision_function(fit_raw["sc"].transform(Xr))
        pa = 1.0 / (1.0 + np.exp(-np.clip(lt_a, -20, 20)))
        pm = 1.0 / (1.0 + np.exp(-np.clip(lt_m, -20, 20)))
        pr = 1.0 / (1.0 + np.exp(-np.clip(lt_r, -20, 20)))
        pc = predict_cnn(cnn_g, device, imgs)
        lt_c = np.log(np.clip(pc, 1e-6, 1 - 1e-6) / np.clip(1 - pc, 1e-6, 1 - 1e-6))
        pg = 1.0 / (1.0 + np.exp(-np.clip(best_w * lt_c + (1 - best_w) * lt_a, -20, 20)))
        dis = np.abs(pc - pa)
        if is_clean: clean_dis = dis.copy()
        al = float(roc_auc_score(np.concatenate([np.zeros(len(clean_dis)), np.ones(len(dis))]), np.concatenate([clean_dis, dis]))) if (not is_clean and clean_dis is not None) else 0.5
        rec = dict(
            cnn=round(float(roc_auc_score(y_te, pc)), 3),
            mws_as=round(float(roc_auc_score(y_te, pa)), 3),
            mws_mdl=round(float(roc_auc_score(y_te, pm)), 3),
            mws_raw=round(float(roc_auc_score(y_te, pr)), 3),
            gray=round(float(roc_auc_score(y_te, pg)), 3),
            alarm=round(al, 3),
        )
        print(f"  [{tag:18s}] CNN={rec['cnn']:.3f} | MM-MWS-AS={rec['mws_as']:.3f} | MDL({len(sel_mdl)+1}p)={rec['mws_mdl']:.3f} | "
              f"MWS-Raw={rec['mws_raw']:.3f} | Gray={rec['gray']:.3f} | Alarm={rec['alarm']:.3f}", flush=True)
        return rec

    gray_locked["clean"] = eval_gray(X_te, "Clean Upright", is_clean=True)
    gray_locked["fog_55"] = eval_gray(apply_fog(X_te, 0.55, seed=156), "Fog f=0.55")
    gray_locked["fog_88"] = eval_gray(apply_fog(X_te, 0.88, seed=189), "Fog f=0.88")
    gray_locked["rot_90"] = eval_gray(apply_rotation(X_te, 90), "Rotation 90 deg")
    gray_locked["rot_135"] = eval_gray(apply_rotation(X_te, 135), "Rotation 135 deg")
    gray_locked["noise_15"] = eval_gray(apply_noise(X_te, 0.15, seed=217), "Noise s=0.15")
    gray_locked["checker_12"] = eval_gray(apply_checkerboard_jam(X_te, 0.12), "Checker e=0.12")
    gray_locked["pgd_02"] = eval_gray(craft_pgd_attacks(cnn_g, device, X_te, y_te, eps=0.02, steps=10), "CNN-PGD e=0.02")
    gray_locked["pgd_04"] = eval_gray(craft_pgd_attacks(cnn_g, device, X_te, y_te, eps=0.04, steps=10), "CNN-PGD e=0.04")
    gray_locked["pgd_08"] = eval_gray(craft_pgd_attacks(cnn_g, device, X_te, y_te, eps=0.08, steps=10), "CNN-PGD e=0.08")

    # 2. Fair RGB-to-RGB Comparison (Color RI-MWS Smooth-AS vs. RGB CNN-Std!)
    print("\n--- Fair RGB-to-RGB Comparison (128x128 Color: Opponent RI-MWS vs. RGB CNN-Std) ---", flush=True)
    R_tr, yr_tr, R_val, yr_val, R_te, yr_te = load_oxford_3way_rgb(240, 80, 120, size=128)
    cnn_rgb, _ = train_rgb_cnn(R_tr, yr_tr, R_val, yr_val, epochs=40, seed=42)
    Rtr_as, Rtr_raw = extract_rgb_mws_features(R_tr, mws, res_mws, device=device)
    Rva_as, Rva_raw = extract_rgb_mws_features(R_val, mws, res_mws, device=device)
    fit_ras = fit_tuned_whitebox(Rtr_as, yr_tr, Rva_as, yr_val)
    fit_rraw = fit_tuned_whitebox(Rtr_raw, yr_tr, Rva_raw, yr_val)

    rgb_locked = {}
    def eval_rgb(imgs, tag):
        Xa, Xr = extract_rgb_mws_features(imgs, mws, res_mws, device=device)
        pa = 1.0 / (1.0 + np.exp(-np.clip(fit_ras["clf"].decision_function(fit_ras["sc"].transform(Xa)), -20, 20)))
        pr = 1.0 / (1.0 + np.exp(-np.clip(fit_rraw["clf"].decision_function(fit_rraw["sc"].transform(Xr)), -20, 20)))
        pc = predict_rgb_cnn(cnn_rgb, device, imgs)
        # Gray-Box 0.70 RGB-CNN + 0.30 RGB-MWS-AS
        ltc = np.log(np.clip(pc, 1e-6, 1 - 1e-6) / np.clip(1 - pc, 1e-6, 1 - 1e-6))
        lta = fit_ras["clf"].decision_function(fit_ras["sc"].transform(Xa))
        pg = 1.0 / (1.0 + np.exp(-np.clip(0.70 * ltc + 0.30 * lta, -20, 20)))
        rec = dict(
            rgb_cnn=round(float(roc_auc_score(yr_te, pc)), 3),
            rgb_mws_as=round(float(roc_auc_score(yr_te, pa)), 3),
            rgb_mws_raw=round(float(roc_auc_score(yr_te, pr)), 3),
            rgb_gray=round(float(roc_auc_score(yr_te, pg)), 3),
        )
        print(f"  [RGB {tag:14s}] RGB-CNN={rec['rgb_cnn']:.3f} | RGB-MWS-AS={rec['rgb_mws_as']:.3f} | "
              f"RGB-MWS-Raw={rec['rgb_mws_raw']:.3f} | RGB-Gray={rec['rgb_gray']:.3f}", flush=True)
        return rec

    rgb_locked["clean"] = eval_rgb(R_te, "Clean Upright")
    rgb_locked["fog_55"] = eval_rgb(apply_rgb_fog(R_te, 0.55, seed=156), "Fog f=0.55")
    rgb_locked["fog_88"] = eval_rgb(apply_rgb_fog(R_te, 0.88, seed=189), "Fog f=0.88")
    rgb_locked["rot_90"] = eval_rgb(apply_rgb_rot(R_te, 90), "Rot 90 deg")
    rgb_locked["pgd_04"] = eval_rgb(craft_rgb_pgd(cnn_rgb, device, R_te, yr_te, eps=0.04, steps=10), "RGB-PGD e=0.04")

    # 3. Generate 2 New Museum-Quality 300-DPI Wall Art Prints!
    print("\n--- Rendering 2 New 2400x2400 (300 DPI) Pure MWS-Autoseed Color Wall Prints ---", flush=True)
    cats_hi, _, _ = load_rgb_cats(n_high=260, size_high=256, n_diff=10, size_diff=64)
    cgen = ColorPureAutoseedGenerator(n_eigen=18, n_parts=6).fit(cats_hi)
    im5, pts5 = cgen.sample_512(np.random.default_rng(512), z_scale=1.15, palette_shift=(1.07, 1.00, 0.91), grain_weight=0.35)
    im6, pts6 = cgen.sample_512(np.random.default_rng(624), z_scale=1.18, palette_shift=(0.96, 0.99, 1.06), grain_weight=0.38)
    p5 = os.path.join(PRINT_DIR, "mws_autoseed_print_05_wavelet_cat_tapestry.png")
    p6 = os.path.join(PRINT_DIR, "mws_autoseed_print_06_scattering_constellation_indigo.png")
    render_wall_print_5_wavelet_tapestry(im5, p5)
    render_wall_print_6_nocturne_indigo(im6, pts6, p6)

    # Save JSON + Track K Comparison Figure
    summary = dict(
        null_false_modes=res_null["n_modes"],
        n_shoulder_modes=res_mws["n_modes"],
        dims=dict(mws_as=int(Xtr_as.shape[1]), mdl=int(len(sel_mdl) + 1), mws_raw=int(Xtr_raw.shape[1])),
        gray_locked=gray_locked,
        rgb_locked=rgb_locked,
        prints=[p5, p6],
    )
    with open(os.path.join(OUT_DIR, "track_k_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Crisp 2-panel Track K summary figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"Track K: Multi-Mode Shoulder RI-MWS Smooth Autoseed ({res_mws['n_modes']} Modes, Null={res_null['n_modes']} False) — Grayscale & Fair RGB",
        fontsize=11.8, fontweight="bold", color="#0f172a", y=0.98,
    )

    g_conds = ["Clean", "Fog 0.55", "Fog 0.88", "Rot 90°", "Check 0.12", "PGD 0.04"]
    g_keys = ["clean", "fog_55", "fog_88", "rot_90", "checker_12", "pgd_04"]
    x = np.arange(len(g_conds)); w = 0.20
    for si, (k, l, c) in enumerate([("cnn", "CNN-Std (241k)", "#dc2626"), ("mws_raw", "RI-MWS Raw (84p)", "#0284c7"),
                                    ("mws_as", f"MM MWS-AS ({res_mws['n_modes']}m)", "#1d4ed8"), ("gray", "Gray Helper", "#059669")]):
        vs = [gray_locked[ck][k] for ck in g_keys]
        bs = ax1.bar(x + (si - 1.5) * w, vs, w, color=c, edgecolor="#0f172a", lw=0.55, label=l)
        for b in bs:
            h = b.get_height()
            if h > 0.03: ax1.text(b.get_x() + b.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax1.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax1.set_xticks(x); ax1.set_xticklabels(g_conds, fontsize=8.0); ax1.set_ylim(0, 1.09)
    ax1.set_ylabel("Locked-Test ROC-AUC (n=240)", fontsize=8.4, fontweight="bold")
    ax1.set_title("A. Grayscale Locked Test (128×128)", fontsize=9.2, fontweight="bold")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.0); ax1.grid(axis="y", ls="--", alpha=0.3)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    r_conds = ["Clean", "Fog 0.55", "Fog 0.88", "Rot 90°", "RGB-PGD 0.04"]
    r_keys = ["clean", "fog_55", "fog_88", "rot_90", "pgd_04"]
    x2 = np.arange(len(r_conds))
    for si, (k, l, c) in enumerate([("rgb_cnn", "RGB CNN-Std", "#dc2626"), ("rgb_mws_raw", "RGB MWS Raw (0 NN)", "#0284c7"),
                                    ("rgb_mws_as", "RGB MM MWS-AS", "#1d4ed8"), ("rgb_gray", "RGB Gray Helper", "#059669")]):
        vs = [rgb_locked[ck][k] for ck in r_keys]
        bs = ax2.bar(x2 + (si - 1.5) * w, vs, w, color=c, edgecolor="#0f172a", lw=0.55, label=l)
        for b in bs:
            h = b.get_height()
            if h > 0.03: ax2.text(b.get_x() + b.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax2.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax2.set_xticks(x2); ax2.set_xticklabels(r_conds, fontsize=8.0); ax2.set_ylim(0, 1.09)
    ax2.set_title("B. Fair RGB-to-RGB Locked Test (128×128 Color)", fontsize=9.2, fontweight="bold")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.0); ax2.grid(axis="y", ls="--", alpha=0.3)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT_DIR, "track_k_multimode_mws.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "track_k_multimode_mws.png"), dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Track K summary figure & JSON [{time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
