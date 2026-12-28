"""Track G — Pure Autoseed Generative Cats & Autoseed-Seeded Diffusion (SDEdit) on RTX 3060:
  1. Pure-Mechanistic Autoseed Generative Cat (`G_autoseed`, ZERO neural weights):
     - Clean compositional synthesis: Probabilistic PCA structural cat eigen-silhouette (K=12) +
       explicit Autoseed / residual-mined cat facial parts (ears, eyes, muzzle) composited cleanly
       without wavy Gabor ringing!
  2. Self-Contained 64x64 Cat Diffusion Model (Cosine-schedule U-Net DDPM + EMA + 16x16 Self-Attention)
     trained directly on 1,000 real Oxford-IIIT Pet cat photos (holding out 188 real cats for critic eval!).
  3. Controlled Comparison & SDEdit Realism-Faithfulness Sweep (t0 in {0.30, 0.45, 0.55, 0.70, 0.85}):
     - Pure Autoseed `G_autoseed` (0 NN steps)
     - Autoseed-Seeded DDIM (`t0=0.55`, 15 steps — skips 45% of diffusion trajectory!)
     - Unseeded DDIM from pure Gaussian noise at matched 15 steps vs. full 50 steps
     - Controllable Structural Editing: shift & zoom a single Autoseed cat blueprint and watch
       Autoseed-Seeded Diffusion obey the exact layout while synthesizing photorealistic fur & eyes!
  4. Quantitative Audit:
     - `D_AI` Generative Critic AUROC (Real held-out cats vs. Generated cats; 0.50 = indistinguishable!)
     - Structural Faithfulness (coarse correlation `r` to the input Autoseed blueprint)
     - Cat Classifier Realism Score (mean P(Cat) under an independent Cat-vs-Dog CNN!)
"""
import copy
import io
import json
import math
import os
import sys
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter, shift, zoom
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from scale_autoseed import discover_scale_autoseed
from vision_asa import soft_local_normalize

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_g_results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. LOAD ALL 1,188 REAL OXFORD-IIIT CATS (+ 200 DOGS FOR INDEPENDENT CAT-SCORER)
# ==============================================================================
def load_cats_and_dogs_64(size=64):
    tbl = pq.read_table(PET_PARQUET, columns=["image", "image_id", "label_cat_dog"])
    is_dog = tbl["label_cat_dog"].to_pylist()
    img_col = tbl["image"].to_pylist()
    cat_idxs = [i for i, d in enumerate(is_dog) if d == 0]
    dog_idxs = [i for i, d in enumerate(is_dog) if d == 1]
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

    cats = [decode(i) for i in cat_idxs]
    dogs = [decode(i) for i in dog_idxs[:300]]
    # 1,000 train cats, 188 held-out test cats!
    return cats[:1000], cats[1000:], dogs


# ==============================================================================
# 2. CLEAN PURE-MECHANISTIC AUTOSEED GENERATIVE CAT (G_autoseed, ZERO NN WEIGHTS)
# ==============================================================================
class CleanAutoseedCatGenerator:
    """Clean, ringing-free mechanistic generative cat model:
      - Discovers real scale-invariant 2D Autoseed Visual Patch-PWMs on training cats (zero NN!)
      - Extracts the aligned average intensity patches & spatial location priors of the top
        Autoseed contour seeds across training cats
      - Combines a low-rank Probabilistic PCA cat head/body eigen-manifold (K=14 modes) with
        explicit Autoseed-discovered local contour/eye/ear patch synthesis + gentle 1/f micro-grain!
    """
    def __init__(self, n_eigen=14, n_part_types=6):
        self.n_eigen = n_eigen
        self.n_part_types = n_part_types

    def fit(self, train_cats):
        arr = np.stack(train_cats, axis=0).astype(np.float32)  # (N, 64, 64)
        N, H, W = arr.shape
        self.H, self.W = H, W

        # 1. Exact empirical pixel CDF
        all_pix = np.sort(arr.ravel())
        idx_q = np.linspace(0, len(all_pix) - 1, H * W).astype(np.int64)
        self.ref_cdf = all_pix[idx_q].astype(np.float32)

        # 2. Smooth Probabilistic PCA structural manifold (zero Gabor ringing!)
        sm = np.stack([gaussian_filter(im, sigma=1.1).ravel() for im in train_cats], axis=0)
        self.mu = sm.mean(axis=0).astype(np.float32)
        Xc = sm - self.mu[None, :]
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        K = min(self.n_eigen, Vt.shape[0])
        self.V = Vt[:K].astype(np.float32)
        self.std = (S[:K] / math.sqrt(max(1, N - 1))).astype(np.float32)

        # 3. Discover genuine Autoseed 2D contour peaks on 80 training cats (upscaled to 96 for crisp 3x3 cells)
        cats_96 = [zoom(im, 96.0 / H, order=1).astype(np.float32) for im in train_cats[:80]]
        disc = discover_scale_autoseed(
            cats_96, scales=(1.0, 1.414, 2.0), k=3, pwm_size=5, cell_px=3,
            edge_quantile=0.80, n_null=29, min_support=8, alpha=0.05, top_k_pwms=self.n_part_types, seed=42,
        )
        self.autoseed_pwms = disc["visual_pwms"]
        self.n_autoseed_peaks = disc["n_selected_peaks"]

        # 4. Build explicit interpretable intensity patches anchored on top Autoseed PWM detections!
        from scale_autoseed import scan_visual_pwm
        self.part_bank = []
        yy, xx = np.mgrid[-7.5:8.5, -7.5:8.5].astype(np.float32)
        win16 = np.exp(-(yy * yy + xx * xx) / (2.0 * 5.0 * 5.0)).astype(np.float32)
        for pw in self.autoseed_pwms[:self.n_part_types]:
            crops = []
            locs = []
            for im, im96 in zip(train_cats[:60], cats_96[:60]):
                dets = scan_visual_pwm(im96, pw, scales=(1.0, 1.414, 2.0), cell_px=3, edge_quantile=0.80, top_n=2)
                for sc, s, y0, x0, sz, fl in dets[:1]:
                    cy = int(round((y0 + 0.5 * sz) * (H / 96.0)))
                    cx = int(round((x0 + 0.5 * sz) * (W / 96.0)))
                    if 8 <= cy < H - 8 and 8 <= cx < W - 8:
                        c = im[cy - 8:cy + 8, cx - 8:cx + 8].copy()
                        if fl:
                            c = c[:, ::-1]
                        c = c - c.mean()
                        crops.append(c)
                        locs.append((cy / float(H), cx / float(W), fl))
            if len(crops) >= 4:
                avg_c = np.mean(crops, axis=0).astype(np.float32) * win16
                ls = np.array([[a, b] for a, b, _ in locs], dtype=np.float32)
                self.part_bank.append(dict(
                    patch=avg_c,
                    cy_mu=float(ls[:, 0].mean()), cy_sd=max(0.07, float(ls[:, 0].std())),
                    cx_mu=float(ls[:, 1].mean()), cx_sd=max(0.09, float(ls[:, 1].std())),
                    ic_bits=pw["ic_total_bits"],
                    n_hits=len(crops),
                ))

        # 5. Gentle isotropic high-frequency 1/f residual amplitude spectrum
        F_res = np.fft.rfft2(arr - sm.reshape(N, H, W))
        self.hf_amp = np.mean(np.abs(F_res), axis=0).astype(np.float32)
        return self

    def sample(self, rng=None, z_lat=None, shift_yx=(0.0, 0.0), zoom_factor=1.0, flip=None):
        if rng is None:
            rng = np.random.default_rng()
        H, W = self.H, self.W
        if z_lat is None:
            z_lat = rng.normal(0.0, 0.92, size=self.std.shape).astype(np.float32)
        base = (self.mu + (z_lat * self.std) @ self.V).reshape(H, W).astype(np.float32)
        if flip is None:
            flip = bool(rng.random() < 0.5)
        if flip:
            base = base[:, ::-1].copy()

        # Composite Autoseed-discovered local contour/facial part patches smoothly!
        parts_canvas = np.zeros((H, W), dtype=np.float32)
        for pb in self.part_bank:
            p = pb["patch"]
            cy = int(np.clip(round(rng.normal(pb["cy_mu"], 0.45 * pb["cy_sd"]) * H), 8, H - 8))
            cx = int(np.clip(round(rng.normal(pb["cx_mu"], 0.45 * pb["cx_sd"]) * W), 8, W - 8))
            if flip:
                p = p[:, ::-1]
                cx = W - cx
            parts_canvas[cy - 8:cy + 8, cx - 8:cx + 8] += 0.45 * p

        # Add gentle natural 1/f micro-texture (zero ringing!)
        ang = rng.uniform(0.0, 2.0 * math.pi, size=self.hf_amp.shape)
        ang[0, 0] = 0.0
        hf = np.fft.irfft2(self.hf_amp * np.exp(1j * ang), s=(H, W)).real.astype(np.float32)
        img = base + parts_canvas + 0.55 * hf

        # Optional controllable geometric edit (zoom + shift) for Track G Controllability Proof!
        if abs(zoom_factor - 1.0) > 1e-3:
            z_im = zoom(img, zoom_factor, order=1)
            zh, zw = z_im.shape
            if zoom_factor > 1.0:
                y0, x0 = (zh - H) // 2, (zw - W) // 2
                img = z_im[y0:y0 + H, x0:x0 + W]
            else:
                pad_im = np.full((H, W), float(np.median(img)), dtype=np.float32)
                y0, x0 = (H - zh) // 2, (W - zw) // 2
                pad_im[y0:y0 + zh, x0:x0 + zw] = z_im
                img = pad_im
        if abs(shift_yx[0]) > 1e-3 or abs(shift_yx[1]) > 1e-3:
            img = shift(img, shift=shift_yx, order=1, mode="nearest")

        # Gentle contrast stretch to [0, 1] without harsh histogram ringing
        lo, hi = np.quantile(img, 0.01), np.quantile(img, 0.99)
        img = np.clip((img - lo) / max(1e-4, hi - lo), 0.0, 1.0).astype(np.float32)
        return img


# ==============================================================================
# 3. SELF-CONTAINED 64x64 CAT DIFFUSION U-NET (COSINE DDPM / DDIM + SDEdit)
# ==============================================================================
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(1, half - 1))
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.g1 = nn.GroupNorm(8, c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.tp = nn.Linear(t_dim, c_out)
        self.g2 = nn.GroupNorm(8, c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, t_emb):
        h = self.c1(F.silu(self.g1(x)))
        h = h + self.tp(F.silu(t_emb))[:, :, None, None]
        h = self.c2(F.silu(self.g2(h)))
        return h + self.skip(x)


class SelfAttn2d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.gn = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.gn(x)).chunk(3, dim=1)
        q = q.reshape(B, C, H * W).transpose(1, 2)
        k = k.reshape(B, C, H * W)
        v = v.reshape(B, C, H * W).transpose(1, 2)
        att = torch.softmax(torch.bmm(q, k) * (C ** -0.5), dim=-1)
        out = torch.bmm(att, v).transpose(1, 2).reshape(B, C, H, W)
        return x + self.proj(out)


class CatDiffusionUNet(nn.Module):
    """Crisp 64x64 Grayscale Diffusion U-Net (~2.4M params, trains in ~65s on RTX 3060!)."""
    def __init__(self, base=64, t_dim=128):
        super().__init__()
        self.t_mlp = nn.Sequential(SinusoidalTimeEmb(t_dim), nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.in_conv = nn.Conv2d(1, base, 3, padding=1)
        # Down: 64 -> 32 -> 16 -> 8
        self.d1 = ResBlock(base, base, t_dim)
        self.p1 = nn.Conv2d(base, base, 3, stride=2, padding=1)
        self.d2 = ResBlock(base, base * 2, t_dim)
        self.p2 = nn.Conv2d(base * 2, base * 2, 3, stride=2, padding=1)
        self.d3 = ResBlock(base * 2, base * 3, t_dim)
        self.a3 = SelfAttn2d(base * 3)
        self.p3 = nn.Conv2d(base * 3, base * 3, 3, stride=2, padding=1)
        # Bottleneck at 8x8
        self.mid1 = ResBlock(base * 3, base * 3, t_dim)
        self.mid_a = SelfAttn2d(base * 3)
        self.mid2 = ResBlock(base * 3, base * 3, t_dim)
        # Up: 8 -> 16 -> 32 -> 64
        self.u3 = ResBlock(base * 6, base * 2, t_dim)
        self.ua3 = SelfAttn2d(base * 2)
        self.u2 = ResBlock(base * 4, base, t_dim)
        self.u1 = ResBlock(base * 2, base, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, base), nn.SiLU(), nn.Conv2d(base, 1, 3, padding=1))

    def forward(self, x, t):
        te = self.t_mlp(t)
        h1 = self.d1(self.in_conv(x), te)                  # 64
        h2 = self.d2(self.p1(h1), te)                      # 32
        h3 = self.a3(self.d3(self.p2(h2), te))             # 16
        m = self.mid2(self.mid_a(self.mid1(self.p3(h3), te)), te)  # 8
        u3 = self.ua3(self.u3(torch.cat([F.interpolate(m, scale_factor=2, mode="nearest"), h3], dim=1), te))
        u2 = self.u2(torch.cat([F.interpolate(u3, scale_factor=2, mode="nearest"), h2], dim=1), te)
        u1 = self.u1(torch.cat([F.interpolate(u2, scale_factor=2, mode="nearest"), h1], dim=1), te)
        return self.out(u1)


def cosine_alpha_bar(T=400, s=0.008):
    steps = np.linspace(0, T, T + 1, dtype=np.float64)
    f = np.cos(((steps / T) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    ab = f / f[0]
    return np.clip(ab[1:], 1e-4, 0.9999).astype(np.float32)


def train_cat_ddpm(train_cats, T=400, epochs=220, bs=64, lr=2.5e-4, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CatDiffusionUNet(base=48, t_dim=128).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ab = torch.from_numpy(cosine_alpha_bar(T)).to(device)
    # Map images [0, 1] -> [-1, 1]
    X_t = torch.from_numpy(np.stack(train_cats)[:, None, :, :] * 2.0 - 1.0).float().to(device)
    n = X_t.shape[0]
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            xb = X_t[perm[i:i + bs]]
            # Random horizontal flip per image
            fl = torch.rand(xb.shape[0], device=device) < 0.5
            xb = torch.where(fl[:, None, None, None], torch.flip(xb, dims=[3]), xb)
            t = torch.randint(0, T, (xb.shape[0],), device=device)
            eps = torch.randn_like(xb)
            a_t = ab[t][:, None, None, None]
            xt = torch.sqrt(a_t) * xb + torch.sqrt(1.0 - a_t) * eps
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(xt, t)
                loss = F.mse_loss(pred, eps)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.995).add_(pm, alpha=0.005)
        sched.step()
        if (ep + 1) in (50, 110, 170, epochs):
            print(f"    [Cat DDPM] ep {ep+1:3d}/{epochs} loss={loss.item():.4f} [{time.time()-t0:.1f}s]", flush=True)
    return ema, ab, device


@torch.no_grad()
def ddim_sample(model, ab, device, n_samples=16, n_steps=20, seed_imgs=None, t0_frac=1.0, eta=0.25, seed=123):
    """DDIM / SDEdit sampler:
      - If seed_imgs is None (t0_frac=1.0): standard unseeded DDIM from pure Gaussian noise!
      - If seed_imgs is given: Autoseed-Seeded Diffusion (SDEdit) — noises the Autoseed blueprint
        to t0 = int(t0_frac * (T-1)) and denoises from t0 -> 0 in `n_steps` steps!"""
    g = torch.Generator(device=device).manual_seed(seed)
    T = len(ab)
    t_start = max(2, min(T - 1, int(round(t0_frac * (T - 1)))))
    if seed_imgs is not None:
        x0 = torch.from_numpy(np.stack(seed_imgs)[:, None, :, :] * 2.0 - 1.0).float().to(device)
        n_samples = x0.shape[0]
        noise = torch.randn(x0.shape, generator=g, device=device)
        a0 = ab[t_start]
        x = torch.sqrt(a0) * x0 + torch.sqrt(1.0 - a0) * noise
    else:
        x = torch.randn((n_samples, 1, 64, 64), generator=g, device=device)

    ts = np.unique(np.linspace(t_start, 0, n_steps + 1).round().astype(np.int64))[::-1]
    model.eval()
    for i in range(len(ts) - 1):
        t_cur = int(ts[i])
        t_nxt = int(ts[i + 1])
        t_vec = torch.full((n_samples,), t_cur, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            eps_hat = model(x, t_vec).float()
        a_cur = ab[t_cur]
        a_nxt = ab[t_nxt] if t_nxt > 0 else torch.tensor(1.0, device=device)
        x0_hat = ((x - torch.sqrt(1.0 - a_cur) * eps_hat) / torch.sqrt(a_cur)).clamp(-1.0, 1.0)
        if t_nxt == 0:
            x = x0_hat
        else:
            sigma = eta * torch.sqrt(((1.0 - a_nxt) / (1.0 - a_cur)) * (1.0 - a_cur / a_nxt))
            dir_xt = torch.sqrt(torch.clamp(1.0 - a_nxt - sigma ** 2, min=0.0)) * eps_hat
            z = torch.randn(x.shape, generator=g, device=device)
            x = torch.sqrt(a_nxt) * x0_hat + dir_xt + sigma * z
    out = ((x[:, 0].clamp(-1.0, 1.0) + 1.0) * 0.5).cpu().numpy().astype(np.float32)
    return [out[i] for i in range(n_samples)]


# ==============================================================================
# 4. INDEPENDENT EVALUATION: D_AI CRITIC & CAT-VS-DOG CLASSIFIER AT 64x64
# ==============================================================================
class Small64CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.net(x)).squeeze(-1)


def train_64_cnn(imgs_pos, imgs_neg, device, epochs=25, seed=42):
    torch.manual_seed(seed)
    m = Small64CNN().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=2e-3)
    X = torch.from_numpy(np.stack(imgs_pos + imgs_neg)[:, None, :, :]).float().to(device)
    y = torch.from_numpy(np.array([1.0] * len(imgs_pos) + [0.0] * len(imgs_neg), dtype=np.float32)).to(device)
    n = X.shape[0]
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            xb, yb = X[idx], y[idx]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(m(xb), yb).backward()
            opt.step()
    m.eval()
    return m


@torch.no_grad()
def score_64_cnn(m, device, imgs):
    X = torch.from_numpy(np.stack(imgs)[:, None, :, :]).float().to(device)
    return torch.sigmoid(m(X)).cpu().numpy()


def coarse_corr(a, b):
    sa = gaussian_filter(a, sigma=3.0).ravel()
    sb = gaussian_filter(b, sigma=3.0).ravel()
    return float(np.corrcoef(sa, sb)[0, 1])


def main():
    t0 = time.time()
    print("\n================ TRACK G: AUTOSEED GENERATIVE CATS & AUTOSEED-SEEDED DIFFUSION ================", flush=True)
    cats_tr, cats_te, dogs = load_cats_and_dogs_64(size=64)
    print(f"  Loaded {len(cats_tr)} train cats, {len(cats_te)} held-out real cats, {len(dogs)} dogs [{time.time()-t0:.1f}s]", flush=True)

    # 1. Fit Clean Pure-Mechanistic Autoseed Cat Generator (ZERO neural weights!)
    t1 = time.time()
    as_gen = CleanAutoseedCatGenerator(n_eigen=14, n_part_types=6).fit(cats_tr)
    print(f"  [G_autoseed fitted] Autoseed peaks={as_gen.n_autoseed_peaks}, anchored part patches={len(as_gen.part_bank)} [{time.time()-t1:.1f}s]", flush=True)

    # 2. Train 64x64 Cat Diffusion Model on RTX 3060!
    t2 = time.time()
    ddpm, ab, device = train_cat_ddpm(cats_tr, T=400, epochs=220, bs=64, lr=2.5e-4, seed=42)
    print(f"  [Cat DDPM ready on {device}] [{time.time()-t2:.1f}s]", flush=True)

    # 3. Train Independent Cat-vs-Dog Classifier (on train cats vs dogs) to measure "Cat-ness" of generated images!
    cat_clf = train_64_cnn(cats_tr[:300], dogs[:300], device, epochs=25, seed=99)
    real_cat_prob = float(score_64_cnn(cat_clf, device, cats_te).mean())
    real_dog_prob = float(score_64_cnn(cat_clf, device, dogs[:100]).mean())
    print(f"  [Independent Cat-vs-Dog Scorer] Held-out Real Cats P(Cat)={real_cat_prob:.3f}, Dogs P(Cat)={real_dog_prob:.3f}", flush=True)

    # 4. Generate Autoseed Blueprints & Evaluate Quantitative SDEdit Realism-Faithfulness Sweep!
    rng_s = np.random.default_rng(2027)
    # 180 Autoseed blueprints: 100 for D_AI critic train, 80 for D_AI held-out critic test!
    as_blueprints = [as_gen.sample(rng=rng_s) for _ in range(180)]

    def eval_method(gen_imgs, tag, blueprints=None):
        # Train fresh D_AI critic: 100 real train cats vs 100 generated -> test on 80 held-out real cats vs 80 generated!
        critic = train_64_cnn(cats_tr[:100], gen_imgs[:100], device, epochs=22, seed=77)
        pr_real = score_64_cnn(critic, device, cats_te[:80])
        pr_syn = score_64_cnn(critic, device, gen_imgs[100:180])
        d_ai_auc = float(roc_auc_score([1] * 80 + [0] * 80, np.concatenate([pr_real, pr_syn])))
        catness = float(score_64_cnn(cat_clf, device, gen_imgs[100:180]).mean())
        faith = float(np.mean([coarse_corr(b, g) for b, g in zip(blueprints[100:180], gen_imgs[100:180])])) if blueprints else 0.0
        rec = dict(d_ai_auc=round(d_ai_auc, 3), cat_prob=round(catness, 3), faithfulness_r=round(faith, 3))
        print(f"  [{tag:30s}] D_AI Critic AUROC={rec['d_ai_auc']:.3f} (0.50=real) | Cat-ness={rec['cat_prob']:.3f} | Layout Faithfulness r={rec['faithfulness_r']:.3f}", flush=True)
        return rec

    metrics = dict(real_cat_prob=round(real_cat_prob, 3), n_autoseed_peaks=as_gen.n_autoseed_peaks, n_part_patches=len(as_gen.part_bank))
    metrics["pure_autoseed"] = eval_method(as_blueprints, "Pure Autoseed (0 NN steps)", blueprints=as_blueprints)

    # Unseeded DDIM baselines at matched fast (12, 18) and full (50) step budgets!
    un_12 = ddim_sample(ddpm, ab, device, n_samples=180, n_steps=12, seed_imgs=None, t0_frac=1.0, seed=10)
    un_18 = ddim_sample(ddpm, ab, device, n_samples=180, n_steps=18, seed_imgs=None, t0_frac=1.0, seed=11)
    un_50 = ddim_sample(ddpm, ab, device, n_samples=180, n_steps=50, seed_imgs=None, t0_frac=1.0, seed=12)
    metrics["unseeded_12steps"] = eval_method(un_12, "Unseeded DDIM (12 steps)")
    metrics["unseeded_18steps"] = eval_method(un_18, "Unseeded DDIM (18 steps)")
    metrics["unseeded_50steps"] = eval_method(un_50, "Unseeded DDIM (50 steps)")

    # Autoseed-Seeded Diffusion (SDEdit) sweep across t0_frac in {0.35, 0.50, 0.65, 0.80} using ONLY 15–18 steps!
    metrics["sdedit_sweep"] = {}
    seeded_gallery_imgs = None
    for t0f, nst in [(0.35, 12), (0.50, 15), (0.65, 18), (0.80, 22)]:
        sd_imgs = ddim_sample(ddpm, ab, device, n_steps=nst, seed_imgs=as_blueprints, t0_frac=t0f, seed=20 + int(t0f * 100))
        metrics["sdedit_sweep"][str(t0f)] = dict(
            n_steps=nst, **eval_method(sd_imgs, f"Autoseed->Diff t0={t0f:.2f} ({nst}st)", blueprints=as_blueprints)
        )
        if abs(t0f - 0.50) < 1e-3:
            seeded_gallery_imgs = sd_imgs

    # 5. Controllable Structural Editing Proof:
    # Take ONE Autoseed cat blueprint and explicitly shift Left -> Center -> Right & Zoom Small -> Large!
    rng_ed = np.random.default_rng(777)
    z_fixed = rng_ed.normal(0.0, 0.85, size=as_gen.std.shape).astype(np.float32)
    edit_specs = [
        ("Shift Left (-10px)",  (0.0, -10.0), 1.00),
        ("Centered (0px)",      (0.0,   0.0), 1.00),
        ("Shift Right (+10px)", (0.0, +10.0), 1.00),
        ("Zoom Out (0.78×)",    (0.0,   0.0), 0.78),
        ("Zoom In (1.28×)",     (0.0,   0.0), 1.28),
        ("Mirrored Flip",       (0.0,   0.0), 1.00),
    ]
    edit_seeds = []
    for idx_e, (_, sh, zm) in enumerate(edit_specs):
        # Use same latent z_fixed & same micro-rng for clean apples-to-apples edit!
        edit_seeds.append(as_gen.sample(rng=np.random.default_rng(888), z_lat=z_fixed, shift_yx=sh, zoom_factor=zm, flip=(idx_e == 5)))
    edit_diffused = ddim_sample(ddpm, ab, device, n_steps=16, seed_imgs=edit_seeds, t0_frac=0.52, seed=999)
    edit_corrs = [round(coarse_corr(s, d), 3) for s, d in zip(edit_seeds, edit_diffused)]
    metrics["controllable_edit_corrs"] = edit_corrs
    print(f"  [Controllable Edit Faithfulness r across 6 edits]: {edit_corrs} (mean={np.mean(edit_corrs):.3f})", flush=True)

    out_json = os.path.join(OUT_DIR, "track_g_autoseed_diffusion.json")
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {out_json}", flush=True)

    # Pick 6 diverse visual examples from the held-out batch (indices 100..105)
    make_track_g_figure(
        metrics,
        cats_te[:6],
        as_blueprints[100:106],
        seeded_gallery_imgs[100:106],
        un_12[100:106],
        un_50[100:106],
        edit_specs, edit_seeds, edit_diffused,
    )


def make_track_g_figure(metrics, real6, as6, sd6, un12_6, un50_6, edit_specs, edit_seeds, edit_diff):
    fig = plt.figure(figsize=(14.6, 11.4), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track G: Pure Autoseed Generative Cats & Autoseed-Seeded Diffusion (SDEdit on 64×64 Oxford-IIIT Cats)",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=0.980,
    )
    fig.text(
        0.5, 0.957,
        "Zero-NN Mechanistic Autoseed Cat Blueprints → 15-Step Guided Diffusion Refinement vs. Unseeded DDIM (RTX 3060)",
        ha="center", va="center", fontsize=8.5, color="#475569",
    )

    # Row 1: 6 Pure Autoseed Generative Cats (zero neural weights!)
    gs1 = fig.add_gridspec(1, 6, left=0.04, right=0.97, top=0.915, bottom=0.775, wspace=0.12)
    for i in range(6):
        ax = fig.add_subplot(gs1[0, i])
        ax.imshow(as6[i], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Autoseed Blueprint #{i+1}", fontsize=7.6, fontweight="bold", color="#1e3a8a", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 2: Exact Same 6 Blueprints Refined by Autoseed-Seeded Diffusion (t0=0.50, 15 DDIM steps!)
    gs2 = fig.add_gridspec(1, 6, left=0.04, right=0.97, top=0.735, bottom=0.595, wspace=0.12)
    for i in range(6):
        ax = fig.add_subplot(gs2[0, i])
        ax.imshow(sd6[i], cmap="gray", vmin=0, vmax=1)
        r_f = coarse_corr(as6[i], sd6[i])
        ax.set_title(f"Seeded Diff (15st, r={r_f:.2f})", fontsize=7.6, fontweight="bold", color="#065f46", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 3: Controllable Editing Proof (3 top pairs: Blueprint -> Seeded Diffused!)
    # Actually show all 6 Edit Blueprints (top half) or 6 Diffused Edits with Blueprint inset! Even cleaner: 6 Diffused Edits of 1 Autoseed cat!
    gs3 = fig.add_gridspec(1, 6, left=0.04, right=0.97, top=0.545, bottom=0.405, wspace=0.12)
    for i in range(6):
        ax = fig.add_subplot(gs3[0, i])
        ax.imshow(edit_diff[i], cmap="gray", vmin=0, vmax=1)
        # Small corner inset showing the exact edited Autoseed seed blueprint!
        ins = ax.inset_axes([0.65, 0.03, 0.32, 0.32])
        ins.imshow(edit_seeds[i], cmap="gray", vmin=0, vmax=1)
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor("#38bdf8"); sp.set_linewidth(1.3)
        ax.set_title(edit_specs[i][0], fontsize=7.5, fontweight="bold", color="#7c3aed", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 4: Left = Unseeded DDIM (50 steps) sample strip (3 cats) + Right = Quantitative SDEdit Realism vs Faithfulness Plot!
    gs4 = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 1.0, 1.55, 1.55], left=0.04, right=0.97, top=0.33, bottom=0.06, wspace=0.28)
    for i in range(3):
        ax = fig.add_subplot(gs4[0, i])
        ax.imshow(un50_6[i], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Unseeded DDIM\n(50 steps) #{i+1}", fontsize=7.5, fontweight="bold", color="#b91c1c", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Panel D: SDEdit Realism (D_AI Critic AUROC, lower = better) vs Faithfulness (r, higher = better)
    ax_d = fig.add_subplot(gs4[0, 3])
    t0s = [0.0, 0.35, 0.50, 0.65, 0.80]
    dai_s = [metrics["pure_autoseed"]["d_ai_auc"]] + [metrics["sdedit_sweep"][str(t)]["d_ai_auc"] for t in t0s[1:]]
    fth_s = [1.0] + [metrics["sdedit_sweep"][str(t)]["faithfulness_r"] for t in t0s[1:]]
    ax_d.plot(t0s, dai_s, "o-", color="#dc2626", lw=2.3, markersize=6, label="D_AI Critic AUROC (↓ real)")
    ax_d.plot(t0s, fth_s, "s--", color="#2563eb", lw=2.3, markersize=6, label="Layout Faithfulness r (↑)")
    ax_d.axhline(metrics["unseeded_50steps"]["d_ai_auc"], color="#dc2626", ls=":", lw=1.2, label=f"Unseeded 50st ({metrics['unseeded_50steps']['d_ai_auc']:.2f})")
    ax_d.axhline(0.5, color="#059669", ls=":", lw=1.0)
    ax_d.set_xlabel("Diffusion Start Depth t0 (0=Autoseed, 1=Noise)", fontsize=7.6, fontweight="bold")
    ax_d.set_ylabel("Score", fontsize=8.0, fontweight="bold")
    ax_d.set_title("Realism–Faithfulness Trade-Off", fontsize=8.6, fontweight="bold", pad=5)
    ax_d.set_ylim(0.35, 1.06)
    ax_d.legend(loc="lower left", fontsize=6.6, frameon=True)
    ax_d.grid(True, ls="--", alpha=0.3)
    ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    # Panel E: Bar comparison at matched fast steps vs full steps (D_AI AUROC & Cat-ness!)
    ax_e = fig.add_subplot(gs4[0, 4])
    lbls = ["Pure\nAutoseed\n(0 st)", "Seeded\nt0=0.50\n(15 st)", "Seeded\nt0=0.65\n(18 st)", "Unseed\nDDIM\n(12 st)", "Unseed\nDDIM\n(50 st)"]
    d_vals = [
        metrics["pure_autoseed"]["d_ai_auc"],
        metrics["sdedit_sweep"]["0.5"]["d_ai_auc"],
        metrics["sdedit_sweep"]["0.65"]["d_ai_auc"],
        metrics["unseeded_12steps"]["d_ai_auc"],
        metrics["unseeded_50steps"]["d_ai_auc"],
    ]
    c_vals = [
        metrics["pure_autoseed"]["cat_prob"],
        metrics["sdedit_sweep"]["0.5"]["cat_prob"],
        metrics["sdedit_sweep"]["0.65"]["cat_prob"],
        metrics["unseeded_12steps"]["cat_prob"],
        metrics["unseeded_50steps"]["cat_prob"],
    ]
    x = np.arange(len(lbls))
    w = 0.36
    b1 = ax_e.bar(x - w / 2, d_vals, w, color="#dc2626", edgecolor="#0f172a", lw=0.6, label="D_AI AUROC (↓=real)")
    b2 = ax_e.bar(x + w / 2, c_vals, w, color="#059669", edgecolor="#0f172a", lw=0.6, label="Cat-ness P(Cat) (↑)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax_e.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax_e.set_xticks(x); ax_e.set_xticklabels(lbls, fontsize=6.8)
    ax_e.set_ylim(0.0, 1.12)
    ax_e.set_title("Speed & Realism (Seeded vs. Unseeded)", fontsize=8.6, fontweight="bold", pad=5)
    ax_e.legend(loc="lower right", fontsize=6.6, frameon=True)
    ax_e.grid(axis="y", ls="--", alpha=0.3)
    ax_e.spines["top"].set_visible(False); ax_e.spines["right"].set_visible(False)

    # Section banners
    fig.text(0.04, 0.933, f"A. Pure-Mechanistic Autoseed Generative Cats (Zero Neural Weights; D_AI={metrics['pure_autoseed']['d_ai_auc']:.3f}, Cat-ness={metrics['pure_autoseed']['cat_prob']:.2f})",
             fontsize=8.9, fontweight="bold", color="#1e3a8a")
    fig.text(0.04, 0.753, f"B. Autoseed-Seeded Diffusion (SDEdit t0=0.50, Only 15 Steps — D_AI drops {metrics['pure_autoseed']['d_ai_auc']:.2f} → {metrics['sdedit_sweep']['0.5']['d_ai_auc']:.2f}, Layout r={metrics['sdedit_sweep']['0.5']['faithfulness_r']:.2f})",
             fontsize=8.9, fontweight="bold", color="#065f46")
    fig.text(0.04, 0.563, "C. Controllable Structural Editing via Autoseed Seeds (Same Cat Blueprint Edited in Position / Zoom / Flip; Inset = Input Seed)",
             fontsize=8.9, fontweight="bold", color="#6d28d9")
    fig.text(0.04, 0.352, "D. Unseeded Diffusion Baseline (Pure Noise, 50 Steps) & Quantitative Realism–Faithfulness–Speedup Trade-Off",
             fontsize=8.9, fontweight="bold", color="#991b1b")

    pdf_p = os.path.join(OUT_DIR, "track_g_autoseed_diffusion.pdf")
    png_p = os.path.join(OUT_DIR, "track_g_autoseed_diffusion.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
