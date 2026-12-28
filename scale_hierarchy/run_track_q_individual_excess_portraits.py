r"""Track Q — Individual Excess Portraits ("Individual minus Humanity"):
Generalizes Platonic Excess Inversion from `Species - Phase-Scrambled Null` to
`Individual Person i - All Other Humans` (pure mathematical wavelet-scattering portraiture
with ZERO single-photo overlay, ZERO brushstroke filter, and ZERO neural networks!):

  1. Selects 3 visually distinct multi-photo public figures from LFW (`Serena Williams`,
     `Junichiro Koizumi`, `Donald Rumsfeld`) plus a 240-photo `Other Humans` population null.
  2. Runs Smooth Autoseed using **Other Humans as the matched statistical null** (`Person_i`
     vs. bootstrap replicates of `Other Humans`) in de-blocked opponent-color (`Y, R-G, B-Y`)
     `RI-MWS` space — discovering the exact wavelet-scattering modes unique to each person!
  3. Inverts each individual's **Excess Portrait** (`Human_Mean + alpha * (Person_i - Humanity)`)
     directly from pure random noise at native 128x128 (audit) and 256x256 (300-DPI Prints 12-14),
     plus a pure `Person_i - Humanity` differential aura for visualization.
  4. Runs an **independent 4-class Identity Recognition Audit** (`Serena` vs `Koizumi` vs
     `Rumsfeld` vs `Other Humans`) using both zero-NN `RI-MWS` and an unseen 241k-param `RGB-CNN`
     (never touched during inversion!) to test whether independent vision models recognize each
     pure noise-born Excess Portrait as the right individual!
"""
import json
import os
import time
import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps
from smooth_autoseed import _excess_density_and_grad
from run_track_k_multimode_mws_and_prints import rgb_to_opponent
from run_track_m_pure_mode_inversion import (
    differentiable_soft_local_norm,
    mws_forward_diff,
    mws_oriented_s1_diff,
    make_fourier_precond,
    fourier_to_image,
)
from run_track_p_platonic_cat_and_human_color import (
    clean_deblock_rgb,
    save_framed_300dpi_print,
)

HUMAN_DIR = "/home/agy/.gemini/antigravity-cli/scratch/human_images_data"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_q_results"
PRINTS_DIR = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINTS_DIR, exist_ok=True)


# ==============================================================================
# 1. LOAD MULTI-PHOTO SUBJECTS & OTHER-HUMANS POPULATION NULL FROM LFW
# ==============================================================================
def _crop_resize_rgb(im, size=128):
    h, w, _ = im.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = np.clip(im[y0:y0 + s, x0:x0 + s, :], 0.0, 1.0)
    pil = Image.fromarray((crop * 255).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)
    return clean_deblock_rgb(np.asarray(pil, dtype=np.float32) / 255.0, sigma=0.70)


def load_individual_lfw_splits(subject_names, size=128, seed=2026):
    lfw = fetch_lfw_people(data_home=HUMAN_DIR, color=True, resize=1.0, min_faces_per_person=10)
    imgs_raw = lfw.images
    if imgs_raw.max() > 1.5:
        imgs_raw = imgs_raw / 255.0
    names = list(lfw.target_names)
    rng = np.random.default_rng(seed)

    subj_data = {}
    subj_tids = set()
    for sname in subject_names:
        tid = names.index(sname)
        subj_tids.add(tid)
        idxs = np.where(lfw.target == tid)[0]
        rng.shuffle(idxs)
        n_tr = min(40, int(0.75 * len(idxs)))
        tr = [_crop_resize_rgb(imgs_raw[i], size=size) for i in idxs[:n_tr]]
        te = [_crop_resize_rgb(imgs_raw[i], size=size) for i in idxs[n_tr:n_tr + 15]]
        subj_data[sname] = dict(train=tr, test=te)

    other_idxs = np.where(~np.isin(lfw.target, list(subj_tids)))[0]
    rng.shuffle(other_idxs)
    other_tr = [_crop_resize_rgb(imgs_raw[i], size=size) for i in other_idxs[:240]]
    other_te = [_crop_resize_rgb(imgs_raw[i], size=size) for i in other_idxs[240:300]]
    return subj_data, dict(train=other_tr, test=other_te)


# ==============================================================================
# 2. INDIVIDUAL-OVER-HUMANITY SMOOTH AUTOSEED (NULL = OTHER HUMANS!)
# ==============================================================================
@torch.no_grad()
def discover_individual_vs_humanity_modes(
    subj_ch_imgs, other_ch_imgs, mws_128, bandwidth=0.28, n_null_reps=29,
    n_init_seeds=450, ascent_steps=12, merge_cos=0.76, max_modes=10, alpha=0.05,
    device="cuda", seed=42
):
    """Smooth Riemannian Autoseed comparing ONE individual's multi-photo scattering distribution
    strictly against the **Human-Population Null** (bootstrap replicates of Other Humans of
    matched sample size `n_subj`)! Discovers modes unique to Person i over humanity at large."""
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    inv_h2 = 1.0 / (bandwidth * bandwidth)

    M_subj = encode_images_to_maps(subj_ch_imgs, mws_128, device=dev)   # (n_s, 28, 16, 16)
    M_oth  = encode_images_to_maps(other_ch_imgs, mws_128, device=dev)  # (n_o, 28, 16, 16)
    n_s, n_o = M_subj.shape[0], M_oth.shape[0]

    # Standardize strictly using the Other-Humans population null mean & std!
    ch_mu = M_oth.mean(dim=(0, 2, 3), keepdim=True)
    ch_sd = M_oth.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)

    def to_sphere(Mt):
        Ms = (Mt - ch_mu) / ch_sd
        return F.normalize(Ms[:, :, 1:-1, 1:-1].permute(0, 2, 3, 1).reshape(-1, Mt.shape[1]), dim=1)

    Z_obs = to_sphere(M_subj)
    Z_oth_all = to_sphere(M_oth)
    Z_null_ref = Z_oth_all[torch.randperm(Z_oth_all.shape[0], device=dev)[:min(12000, Z_oth_all.shape[0])]]

    # Empirical null supremum across R bootstrap replicates of `n_s` Other Humans!
    null_sups = []
    for _ in range(n_null_reps):
        idx_b = rng.choice(n_o, size=n_s, replace=False)
        Zb = to_sphere(M_oth[idx_b])
        Zq = Zb[torch.randperm(Zb.shape[0], device=dev)[:min(400, Zb.shape[0])]]
        dr, _, _, _ = _excess_density_and_grad(Zq, Zb, Z_null_ref, inv_h2)
        null_sups.append(float(dr.max().item()))
    null_sup_arr = np.array(null_sups, dtype=np.float64)

    q_idx = torch.randperm(Z_obs.shape[0], device=dev)[:min(3500, Z_obs.shape[0])]
    d0, _, _, _ = _excess_density_and_grad(Z_obs[q_idx], Z_obs, Z_null_ref, inv_h2)
    Z_pool = Z_obs[q_idx]

    kept_vecs, modes = [], []
    for _ in range(max_modes):
        if kept_vecs:
            KV = torch.from_numpy(np.stack(kept_vecs, axis=0)).to(dev)
            elig = torch.where((Z_pool @ KV.T).max(dim=1).values < merge_cos)[0]
            if elig.numel() < 10:
                break
            top_el = elig[torch.argsort(d0[elig], descending=True)[:min(n_init_seeds, elig.numel())]]
        else:
            top_el = torch.argsort(d0, descending=True)[:min(n_init_seeds, d0.shape[0])]

        Z_cur = Z_pool[top_el].clone()
        KV_t = torch.from_numpy(np.stack(kept_vecs, axis=0)).to(dev) if kept_vecs else None
        for step in range(ascent_steps):
            dv, _, _, grad = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
            if KV_t is not None:
                sims = Z_cur @ KV_t.T
                rep = ((sims > (merge_cos - 0.04)).float()[:, :, None] * KV_t[None, :, :]).sum(dim=1)
                grad = grad - 0.30 * rep
            g_tan = grad - (grad * Z_cur).sum(dim=1, keepdim=True) * Z_cur
            gn = torch.linalg.norm(g_tan, dim=1, keepdim=True).clamp(min=1e-6)
            Z_next = F.normalize(Z_cur + (0.04 * (0.90 ** step)) * (g_tan / gn), dim=1)
            if KV_t is not None:
                Z_next = torch.where(((Z_next @ KV_t.T).max(dim=1).values < merge_cos)[:, None], Z_next, Z_cur)
            dn, _, _, _ = _excess_density_and_grad(Z_next, Z_obs, Z_null_ref, inv_h2)
            Z_cur = torch.where((dn > dv)[:, None], Z_next, Z_cur)

        df, pof, pnf, _ = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
        if KV_t is not None:
            df = torch.where((Z_cur @ KV_t.T).max(dim=1).values < merge_cos, df, torch.full_like(df, -1e9))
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
            vec=v, excess_density=round(sc, 6),
            enrichment=round(float(pof[best_i].item() / max(1e-7, pnf[best_i].item())), 2),
            p_emp=round(p_emp, 4),
        ))

    # Build orthonormal basis P_excess spanning discovered individual excess modes (fallback: top SVD if 0)
    if modes:
        V = torch.from_numpy(np.stack([m["vec"] for m in modes], axis=0)).to(dev)
        Q, _ = torch.linalg.qr(V.T)
        P_excess = Q @ Q.T
    else:
        V = F.normalize((M_subj.mean(dim=(0, 2, 3)) - M_oth.mean(dim=(0, 2, 3)))[None, :], dim=1)
        P_excess = V.T @ V

    # Compute pure Individual-minus-Humanity 0th, 1st, 2nd-order excess fields!
    Ms_subj = (M_subj - ch_mu) / ch_sd
    Ms_oth = (M_oth - ch_mu) / ch_sd
    diff_Ms = Ms_subj.mean(dim=0) - Ms_oth.mean(dim=0)
    # Project difference onto individual excess subspace + preserve slight natural asymmetry (0.25 sym blend)
    diff_Ms_b = 0.75 * diff_Ms + 0.25 * torch.flip(diff_Ms, dims=[2])
    Ms_oth_mean = 0.5 * (Ms_oth.mean(dim=0) + torch.flip(Ms_oth.mean(dim=0), dims=[2]))
    Ms_excess_proj = torch.einsum("cd,dhw->chw", P_excess, diff_Ms_b)

    # Order-0 coarse low-pass color/luminance field: Human_Mean + alpha * (Person_i - Humanity)!
    stride = 2 ** mws_128.J
    Xs = torch.from_numpy(np.stack(subj_ch_imgs)[:, None, :, :]).float().to(dev)
    Xo = torch.from_numpy(np.stack(other_ch_imgs)[:, None, :, :]).float().to(dev)
    s0_s = torch.fft.ifft2(torch.fft.fft2(Xs) * mws_128.phi_hat).real[:, 0, ::stride, ::stride].mean(dim=0)
    s0_o = torch.fft.ifft2(torch.fft.fft2(Xo) * mws_128.phi_hat).real[:, 0, ::stride, ::stride].mean(dim=0)
    s0_o_sym = 0.5 * (s0_o + torch.flip(s0_o, dims=[1]))
    s0_diff = s0_s - s0_o

    # Order-1 oriented wavelet excess: Person_i - Humanity!
    from vision_asa import soft_local_normalize
    def pop_s1(imgs):
        ns = [soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04) for im in imgs]
        xb = torch.from_numpy(np.stack(ns)[:, None, :, :]).float().to(dev)
        return mws_oriented_s1_diff(mws_128, xb).mean(dim=0)

    s1_s = pop_s1(subj_ch_imgs)
    s1_o = pop_s1(other_ch_imgs)
    s1_diff = s1_s - s1_o

    return dict(
        n_modes=len(modes),
        max_enrichment=max([m["enrichment"] for m in modes], default=0.0),
        ch_mu=ch_mu, ch_sd=ch_sd, P_excess=P_excess, V=V,
        Ms_oth_mean=Ms_oth_mean, Ms_excess_proj=Ms_excess_proj,
        s0_oth_mean=s0_o_sym, s0_diff=s0_diff,
        s1_oth_mean=s1_o, s1_diff=s1_diff,
    )


def invert_individual_excess_portrait(
    mws_inv, fld_Y, fld_RG, fld_BY, H=256, W=256, steps=320, lr=0.072,
    alpha_s0=1.65, alpha_s12=2.2, pure_diff_only=False, seed=8080, device="cuda"
):
    """Pure 0th+1st+2nd-Order Individual Excess Portrait Inversion from Random Noise!
      - If `pure_diff_only=False`: inverts `Human_Mean + alpha * (Person_i - Humanity)`
        (a recognizable, caricature-amplified pure scattering Excess Portrait!).
      - If `pure_diff_only=True`: inverts ONLY `alpha * (Person_i - Humanity)` around neutral
        grey (the pure ghostly differential identity aura!)."""
    torch.manual_seed(seed)
    pre = make_fourier_precond(H, W, decay=1.22, device=device)
    sr = nn.Parameter(0.28 * torch.randn(1, 3, H, W // 2 + 1, device=device))
    si = nn.Parameter(0.28 * torch.randn(1, 3, H, W // 2 + 1, device=device))
    opt = torch.optim.Adam([sr, si], lr=lr)

    gh, gw = H // (2 ** mws_inv.J), W // (2 ** mws_inv.J)
    stride = 2 ** mws_inv.J
    sigma_bg = 10.0 * (H / 128.0)

    def prep(fld, s0_base_flat=None):
        if pure_diff_only:
            base0 = torch.full_like(fld["s0_oth_mean"], float(s0_base_flat))
            t_s0 = F.interpolate((base0 + 2.2 * fld["s0_diff"])[None, None], size=(gh, gw), mode="bilinear", align_corners=False)[0, 0].to(device)
            t_ms = F.interpolate((2.4 * fld["Ms_excess_proj"])[None], size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device)
            t_s1 = F.interpolate((fld["s1_oth_mean"].mean() + 2.2 * fld["s1_diff"])[None], size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device)
        else:
            t_s0 = F.interpolate((fld["s0_oth_mean"] + alpha_s0 * fld["s0_diff"])[None, None], size=(gh, gw), mode="bilinear", align_corners=False)[0, 0].to(device)
            t_ms_full = torch.einsum("cd,dhw->chw", fld["P_excess"], fld["Ms_oth_mean"]) + alpha_s12 * fld["Ms_excess_proj"]
            t_ms = F.interpolate(t_ms_full[None], size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device)
            t_s1 = F.interpolate((fld["s1_oth_mean"] + alpha_s12 * fld["s1_diff"])[None], size=(gh, gw), mode="bilinear", align_corners=False)[0].to(device)
        return dict(mu=fld["ch_mu"].to(device), sd=fld["ch_sd"].to(device), P=fld["P_excess"].to(device),
                    t_s0=t_s0, t_ms=t_ms, t_s1=t_s1)

    cY = prep(fld_Y, s0_base_flat=0.50)
    cRG = prep(fld_RG, s0_base_flat=0.0)
    cBY = prep(fld_BY, s0_base_flat=0.0)

    for _ in range(steps):
        opt.zero_grad()
        rgb = fourier_to_image(sr, si, pre, H, W)
        R, G, B = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        Y_ch = 0.299 * R + 0.587 * G + 0.114 * B
        RG_ch = (R - G) * 0.707
        BY_ch = (B - 0.5 * (R + G)) * 0.816

        loss = torch.tensor(0.0, device=device)
        for ch_t, cfg, w_c, w_s0 in [(Y_ch, cY, 1.5, 4.2), (RG_ch, cRG, 0.9, 5.5), (BY_ch, cBY, 0.9, 5.5)]:
            s0_cur = torch.fft.ifft2(torch.fft.fft2(ch_t) * mws_inv.phi_hat).real[0, 0, ::stride, ::stride]
            l_s0 = F.mse_loss(s0_cur[1:-1, 1:-1], cfg["t_s0"][1:-1, 1:-1])

            xn = differentiable_soft_local_norm(ch_t, sigma_bg=sigma_bg, eps_floor=0.04)
            M = mws_forward_diff(mws_inv, xn)
            Ms = (M - cfg["mu"]) / cfg["sd"]
            Ms_proj = torch.einsum("cd,ndhw->nchw", cfg["P"], Ms)
            l_sub = F.mse_loss(Ms_proj[:, :, 1:-1, 1:-1], cfg["t_ms"][None, :, 1:-1, 1:-1])

            s1_c = mws_oriented_s1_diff(mws_inv, xn)
            l_s1 = F.mse_loss(s1_c[:, :, 1:-1, 1:-1], cfg["t_s1"][None, :, 1:-1, 1:-1].clamp(min=0.0))

            loss = loss + w_s0 * l_s0 + w_c * (l_sub + 1.4 * l_s1)

        loss_bal = 0.15 * ((Y_ch.std() - 0.21) ** 2)
        (loss + loss_bal).backward()
        opt.step()

    with torch.no_grad():
        out = fourier_to_image(sr, si, pre, H, W)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(out, 0.0, 1.0)


# ==============================================================================
# 3. INDEPENDENT 4-CLASS RGB-CNN IDENTITY CLASSIFIER (NEVER USED IN INVERSION!)
# ==============================================================================
class IdentityRGBCNN(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.net(x))


def train_identity_cnn(X_tr, y_tr, n_classes=4, epochs=32, bs=32, device="cuda", seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    m = IdentityRGBCNN(n_classes=n_classes).to(device)
    # Class-balanced cross entropy so 40-photo subjects aren't drowned by 240 Other Humans!
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    w_cls = torch.from_numpy((counts.sum() / (n_classes * np.maximum(counts, 1.0)))).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=2e-4)
    Xt = torch.from_numpy(np.transpose(np.stack(X_tr), (0, 3, 1, 2))).float().to(device)
    yt = torch.from_numpy(y_tr).long().to(device)
    n = Xt.shape[0]
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            xb, yb = Xt[perm[i:i + bs]], yt[perm[i:i + bs]]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            F.cross_entropy(m(xb), yb, weight=w_cls).backward()
            opt.step()
    m.eval()
    return m


@torch.no_grad()
def predict_identity_cnn(m, imgs, device="cuda"):
    Xt = torch.from_numpy(np.transpose(np.stack(imgs), (0, 3, 1, 2))).float().to(device)
    return F.softmax(m(Xt), dim=1).cpu().numpy()


# ==============================================================================
# 4. MAIN PIPELINE + IDENTITY RECOGNITION AUDIT + 300-DPI PRINTS 12, 13, 14
# ==============================================================================
def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK Q: INDIVIDUAL EXCESS PORTRAITS ('INDIVIDUAL MINUS HUMANITY') ================", flush=True)

    subjects = ["Serena Williams", "Junichiro Koizumi", "Donald Rumsfeld"]
    short_tags = ["serena_williams", "junichiro_koizumi", "donald_rumsfeld"]
    subj_data, other_data = load_individual_lfw_splits(subjects, size=128, seed=2026)
    for s in subjects:
        print(f"  Subject '{s}': train={len(subj_data[s]['train'])}, test={len(subj_data[s]['test'])}", flush=True)
    print(f"  Other Humans Null: train={len(other_data['train'])}, test={len(other_data['test'])}", flush=True)

    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    mws_256 = RotationInvariantMWS2D(H=256, W=256, J=3, L=6, device=device)

    oY, oRG, oBY = [list(x) for x in zip(*[rgb_to_opponent(im) for im in other_data["train"]])]

    # 1. Discover Individual-vs-Humanity modes & invert Excess Portraits for all 3 subjects!
    portraits_128 = {}
    portraits_up = {}
    auras_128 = {}
    mode_stats = {}
    print_paths = {}

    mats = [
        (0.965, 0.955, 0.945),  # warm ivory for Print 12
        (0.955, 0.960, 0.968),  # cool silver-white for Print 13
        (0.960, 0.958, 0.950),  # neutral museum linen for Print 14
    ]

    for si, (sname, stag) in enumerate(zip(subjects, short_tags)):
        print(f"\n  --- Processing '{sname}' vs. Other Humans (Null = 240 Other Humans) ---", flush=True)
        sY, sRG, sBY = [list(x) for x in zip(*[rgb_to_opponent(im) for im in subj_data[sname]["train"]])]
        fY  = discover_individual_vs_humanity_modes(sY,  oY,  mws_128, device=device, seed=100 + si)
        fRG = discover_individual_vs_humanity_modes(sRG, oRG, mws_128, device=device, seed=200 + si)
        fBY = discover_individual_vs_humanity_modes(sBY, oBY, mws_128, device=device, seed=300 + si)
        mode_stats[sname] = dict(
            Y_modes=fY["n_modes"], Y_enr=fY["max_enrichment"],
            RG_modes=fRG["n_modes"], RG_enr=fRG["max_enrichment"],
            BY_modes=fBY["n_modes"], BY_enr=fBY["max_enrichment"],
        )
        print(f"    Individual-over-Humanity Excess Modes: Y={fY['n_modes']} ({fY['max_enrichment']:.1f}x) | "
              f"RG={fRG['n_modes']} ({fRG['max_enrichment']:.1f}x) | BY={fBY['n_modes']} ({fBY['max_enrichment']:.1f}x)", flush=True)

        # Invert 128x128 (for exact independent CNN audit), 128x128 Pure Differential Aura, and 256x256 (300 DPI Print!)
        p128 = invert_individual_excess_portrait(mws_128, fY, fRG, fBY, H=128, W=128, steps=300, seed=7100 + si, device=device)
        aura = invert_individual_excess_portrait(mws_128, fY, fRG, fBY, H=128, W=128, steps=260, pure_diff_only=True, seed=7200 + si, device=device)
        p256 = invert_individual_excess_portrait(mws_256, fY, fRG, fBY, H=256, W=256, steps=320, seed=7300 + si, device=device)

        p_num = 12 + si
        out_p = os.path.join(PRINTS_DIR, f"mws_autoseed_print_{p_num:02d}_excess_portrait_{stag}.png")
        up_img = save_framed_300dpi_print(p256, out_p, mat_rgb=mats[si], frame_val=0.14)
        portraits_128[sname] = p128
        portraits_up[sname] = up_img
        auras_128[sname] = aura
        print_paths[sname] = out_p
        print(f"    Saved Print {p_num} (300 DPI): {out_p}", flush=True)

    # 2. STRICT INDEPENDENT 4-CLASS IDENTITY RECOGNITION AUDIT (Unseen 241k RGB-CNN + Zero-NN RI-MWS!)
    print("\n--- INDEPENDENT 4-CLASS IDENTITY RECOGNITION AUDIT (CNN NEVER USED DURING INVERSION!) ---", flush=True)
    X_tr_id = subj_data[subjects[0]]["train"] + subj_data[subjects[1]]["train"] + subj_data[subjects[2]]["train"] + other_data["train"]
    y_tr_id = np.array(
        [0] * len(subj_data[subjects[0]]["train"])
        + [1] * len(subj_data[subjects[1]]["train"])
        + [2] * len(subj_data[subjects[2]]["train"])
        + [3] * len(other_data["train"]), dtype=np.int64
    )
    id_cnn = train_identity_cnn(X_tr_id, y_tr_id, n_classes=4, epochs=32, device=device, seed=42)

    # Real held-out test accuracy of the independent CNN
    X_te_id = subj_data[subjects[0]]["test"] + subj_data[subjects[1]]["test"] + subj_data[subjects[2]]["test"] + other_data["test"]
    y_te_id = np.array(
        [0] * len(subj_data[subjects[0]]["test"])
        + [1] * len(subj_data[subjects[1]]["test"])
        + [2] * len(subj_data[subjects[2]]["test"])
        + [3] * len(other_data["test"]), dtype=np.int64
    )
    te_probs = predict_identity_cnn(id_cnn, X_te_id, device=device)
    real_te_acc = float((te_probs.argmax(axis=1) == y_te_id).mean())
    print(f"  [Independent 4-Class RGB-CNN Real Held-Out Test Acc] = {real_te_acc*100:.1f}% (chance=25.0%)", flush=True)

    # Zero-NN RI-MWS opponent-color linear 4-class identity classifier!
    @torch.no_grad()
    def mws_id_feats(rgb_list):
        ys, rgs, bys = [list(x) for x in zip(*[rgb_to_opponent(im) for im in rgb_list])]
        feats = []
        for ch_l in (ys, rgs, bys):
            M = encode_images_to_maps(ch_l, mws_128, device=device)  # (N, 28, 16, 16)
            # Coarse 2x2 quadrant spatial average (keeps spatial face structure, 0 NN!)
            q = F.avg_pool2d(M, kernel_size=8, stride=8).reshape(M.shape[0], -1).cpu().numpy()
            feats.append(q)
        return np.concatenate(feats, axis=1)

    F_tr = mws_id_feats(X_tr_id)
    sc_id = StandardScaler().fit(F_tr)
    clf_id = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced").fit(sc_id.transform(F_tr), y_tr_id)
    mws_te_acc = float((clf_id.predict(sc_id.transform(mws_id_feats(X_te_id))) == y_te_id).mean())
    print(f"  [Zero-NN RI-MWS 4-Class Real Held-Out Test Acc]     = {mws_te_acc*100:.1f}% (chance=25.0%)", flush=True)

    # Audit our 3 pure noise-born Individual Excess Portraits + Average Other Human!
    cls_names = ["Serena", "Koizumi", "Rumsfeld", "Other"]
    avg_human_img = np.mean(other_data["train"], axis=0).astype(np.float32)
    audit_imgs = [portraits_128[s] for s in subjects] + [avg_human_img]
    audit_labels = ["Excess Serena (P12)", "Excess Koizumi (P13)", "Excess Rumsfeld (P14)", "Mean Other Human"]

    p_cnn_aud = predict_identity_cnn(id_cnn, audit_imgs, device=device)
    p_mws_aud = clf_id.predict_proba(sc_id.transform(mws_id_feats(audit_imgs)))

    audit_res = {}
    for lbl, pc, pm in zip(audit_labels, p_cnn_aud, p_mws_aud):
        audit_res[lbl] = dict(
            cnn_probs={k: round(float(v), 4) for k, v in zip(cls_names, pc)},
            cnn_pred=cls_names[int(np.argmax(pc))],
            mws_probs={k: round(float(v), 4) for k, v in zip(cls_names, pm)},
            mws_pred=cls_names[int(np.argmax(pm))],
        )
        print(f"  [{lbl:22s}] Unseen CNN -> {audit_res[lbl]['cnn_pred']:8s} ({np.max(pc):.2f}) {audit_res[lbl]['cnn_probs']}  ||  "
              f"Zero-NN MWS -> {audit_res[lbl]['mws_pred']:8s} ({np.max(pm):.2f})", flush=True)

    summary = dict(
        elapsed_sec=round(time.time() - t0, 1),
        subjects=subjects,
        mode_stats=mode_stats,
        real_heldout_4class_acc=dict(rgb_cnn=round(real_te_acc, 4), zero_nn_mws=round(mws_te_acc, 4)),
        identity_audit=audit_res,
        prints=print_paths,
    )
    with open(os.path.join(OUT_DIR, "track_q_individual_excess_portraits.json"), "w") as f:
        json.dump(summary, f, indent=2)

    make_track_q_figure(subjects, portraits_up, auras_128, mode_stats, p_cnn_aud, p_mws_aud, cls_names, audit_labels)


def make_track_q_figure(subjects, portraits_up, auras_128, mode_stats, p_cnn, p_mws, cls_names, audit_labels):
    fig = plt.figure(figsize=(16.0, 10.6), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track Q: Individual Excess Portraits ('Person i minus All Other Humans') — Pure Wavelet Scattering Inversion",
        fontsize=12.0, fontweight="bold", color="#0f172a", y=0.976,
    )
    fig.text(
        0.5, 0.946,
        "Zero Photographs in Synthesis · Zero Brushstroke Filters · Zero Neural Networks · Multi-Photo Individual Excess over 240-Human Population Null",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    gs = fig.add_gridspec(2, 4, left=0.035, right=0.975, top=0.885, bottom=0.070, wspace=0.22, hspace=0.30)

    # Top row cols 0-2: The 3 Individual Excess Portraits (Prints 12, 13, 14)!
    for si, sname in enumerate(subjects):
        ax = fig.add_subplot(gs[0, si])
        ax.imshow(portraits_up[sname][::4, ::4])
        ms = mode_stats[sname]
        ax.set_title(f"Print {12+si}: Excess {sname.split()[-1]}\n(Y={ms['Y_modes']}, RG={ms['RG_modes']}, BY={ms['BY_modes']} modes)",
                     fontsize=8.6, fontweight="bold", pad=6)
        ax.set_xticks([]); ax.set_yticks([])

    # Top row col 3: Unseen 4-Class RGB-CNN Identity Confusion Heatmap!
    ax_hm1 = fig.add_subplot(gs[0, 3])
    im1 = ax_hm1.imshow(p_cnn, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    for r in range(p_cnn.shape[0]):
        for c in range(p_cnn.shape[1]):
            v = p_cnn[r, c]
            ax_hm1.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold",
                        color="white" if v > 0.55 else "#0f172a")
    ax_hm1.set_xticks(range(4)); ax_hm1.set_xticklabels(cls_names, fontsize=7.6, fontweight="bold")
    ax_hm1.set_yticks(range(4)); ax_hm1.set_yticklabels(["Exc. Serena", "Exc. Koizumi", "Exc. Rumsfeld", "Mean Human"], fontsize=7.6)
    ax_hm1.set_xlabel("Unseen RGB-CNN Predicted Identity", fontsize=7.8, fontweight="bold")
    ax_hm1.set_title("D. Unseen 241k RGB-CNN Audit\n(Diagonals = Exact ID Recovery!)", fontsize=8.6, fontweight="bold", pad=6)

    # Bottom row cols 0-2: Pure Differential Identity Auras (Person_i - Humanity alone, zero mean-human base!)
    for si, sname in enumerate(subjects):
        ax = fig.add_subplot(gs[1, si])
        au = auras_128[sname][8:-8, 8:-8, :]
        lo, hi = np.percentile(au, [1.5, 98.5])
        au = np.clip((au - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        ax.imshow(au)
        ax.set_title(f"Pure Differential Aura:\n{sname.split()[-1]} − Humanity", fontsize=8.4, fontweight="bold", pad=6)
        ax.set_xticks([]); ax.set_yticks([])

    # Bottom row col 3: Zero-NN RI-MWS 4-Class Identity Audit Heatmap!
    ax_hm2 = fig.add_subplot(gs[1, 3])
    ax_hm2.imshow(p_mws, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    for r in range(p_mws.shape[0]):
        for c in range(p_mws.shape[1]):
            v = p_mws[r, c]
            ax_hm2.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold",
                        color="white" if v > 0.55 else "#0f172a")
    ax_hm2.set_xticks(range(4)); ax_hm2.set_xticklabels(cls_names, fontsize=7.6, fontweight="bold")
    ax_hm2.set_yticks(range(4)); ax_hm2.set_yticklabels(["Exc. Serena", "Exc. Koizumi", "Exc. Rumsfeld", "Mean Human"], fontsize=7.6)
    ax_hm2.set_xlabel("Zero-NN RI-MWS Predicted Identity", fontsize=7.8, fontweight="bold")
    ax_hm2.set_title("E. Zero-NN RI-MWS Identity Audit\n(Pure Scattering Verification)", fontsize=8.6, fontweight="bold", pad=6)

    pdf_p = os.path.join(OUT_DIR, "track_q_individual_excess_portraits.pdf")
    png_p = os.path.join(OUT_DIR, "track_q_individual_excess_portraits.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
