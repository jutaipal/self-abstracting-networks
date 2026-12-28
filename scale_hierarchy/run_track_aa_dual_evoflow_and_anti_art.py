r"""Track AA — Dual-Sign (Positive + Negative) 128x128 Oriented EvoFlow & Zero-NN Forbidden-Hole Anti-Image Art:

Unifies Positive Autoseed EvoFlow (Track U) with Autoseed-Anomaly Negative Discovery (Tracks X-Y)
to test two distinct negative generative regimes AND produce six museum-ready square 2400x2400
(300 DPI) color prints in the classic framed wall-art style (Prints 19-24):

  1. Upgraded 128x128 Dual-Sign Oriented EvoFlow (`EvoFlow128UNet` with 16x16 bottleneck self-attention):
       - Trained on 2,400 RGB 128x128 images across 4 domains (600 Cats, 600 Dogs, 600 Humans, 600 Flowers)
         conditioned on the exact 27-channel zero-NN Oriented Autoseed Blueprint `Phi_27` at native 16x16
         (20 Smooth Autoseed excess modes + 4 oriented S1 angle vectors + 3 coarse opponent-color channels).
       - 15% conditioning dropout yields exact unconditional velocity `v_theta(x_t, t | 0)` for Dual-Sign CFG:
           v_dual(x_t, t) = v(0) + s_+ * (v(c^+) - v(0)) - s_- * w_-(t) * (v(c^-) - v(0))

  2. Quantitative Experiment A — Obstacle-Avoiding EvoFlow ("Prevent flow via forbidden objects"):
       - Morphs Flower -> Human through a Cat-contaminated corridor AND directly Flower <-> Human / Cat <-> Flower,
         comparing unconstrained Positive EvoFlow (`s_- = 0`) vs Negative-Repelled EvoFlow (`c^- = Cat` or `Human`).
       - Audited by an independent 4-class 128x128 RGB CNN measuring exact forbidden-class intrusion `P(Cat)`
         and endpoint fidelity across every step of the morph bridge!

  3. Quantitative Experiment B — Negative-Flow Anti-Portraits (`Anti-Cat`, `Anti-Human`, `Anti-Mona Lisa`, `Anti-Flower`):
       - Integrates EvoFlow strictly AWAY from a target blueprint (`s_+ = 0, s_- > 0`) on the learned 4-domain
         color manifold; audits target probability suppression and Autoseed-mode anti-correlation (`r < 0`).

  4. Quantitative Experiment C — Pure Zero-NN Forbidden-Hole Anti-Image Art (256x256 -> 2400x2400):
       - The exact negative twin of Prints 10 & 11 (Platonic Excess Cat & Human) with ZERO neural weights!
       - Discovers statistically depleted Autoseed-Anomaly forbidden holes (`f_pop(v) - f_null(v) << 0`) on the
         natural RI-MWS hypersphere `S^27`, then synthesizes 256x256 opponent-color images strictly from random
         noise that preserve natural 1/f power spectrum & rich color while actively suppressing all positive
         natural motifs and maximizing alignment with the depleted forbidden-hole anti-motifs!

  5. Deliverables:
       - Scientific verification figure: `track_aa_results/track_aa_dual_evoflow_and_anti_art.png` & `.pdf`
       - Metrics JSON: `track_aa_results/track_aa_dual_evoflow_and_anti_art.json`
       - Six large square 2400x2400 (300 DPI) framed color wall prints (Prints 19-24).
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
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps
from run_track_k_multimode_mws_and_prints import discover_multimode_shoulder_autoseed, rgb_to_opponent
from run_track_m_pure_mode_inversion import (
    mws_forward_diff,
    mws_oriented_s1_diff,
    differentiable_soft_local_norm,
    make_fourier_precond,
    fourier_to_image,
    bandlimited_upsample_2d,
)
from run_track_p_platonic_cat_and_human_color import clean_deblock_rgb, save_framed_300dpi_print
from run_track_s_iconic_excess_portraits import load_painting_face_crop
from vision_asa import soft_local_normalize

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
HUMAN_DIR   = "/home/agy/.gemini/antigravity-cli/scratch/human_images_data"
FLOWER_DIR  = "/home/agy/.gemini/antigravity-cli/scratch/diverse_images_data/jpg"
OUT_DIR     = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_aa_results"
PRINTS_DIR  = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINTS_DIR, exist_ok=True)


# ==============================================================================
# 1. LOAD 4-DOMAIN ANTHOLOGY AT 128x128 RGB
# ==============================================================================
def _center_crop_resize(pil_im, size=128):
    im = pil_im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize(
        (size, size), Image.Resampling.LANCZOS
    )
    return np.asarray(im, dtype=np.float32) / 255.0


def load_4domain_anthology_128(n_per_domain=600, n_test_per=50, size=128, seed=2026):
    rng = np.random.default_rng(seed)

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
            out.append(_center_crop_resize(Image.open(io.BytesIO(b)), size=size))
        return out

    cats_all = dec_pet(c_idx[:n_per_domain + n_test_per])
    dogs_all = dec_pet(d_idx[:n_per_domain + n_test_per])

    lfw = fetch_lfw_people(data_home=HUMAN_DIR, color=True, resize=1.0, min_faces_per_person=10)
    raw_h = lfw.images
    if raw_h.max() > 1.5:
        raw_h = raw_h / 255.0
    h_idx = rng.permutation(len(raw_h))[:n_per_domain + n_test_per]
    hums_all = []
    for i in h_idx:
        im = raw_h[i]; h, w, _ = im.shape; s = min(h, w)
        crop = np.clip(im[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2, :], 0.0, 1.0)
        hums_all.append(_center_crop_resize(Image.fromarray((crop * 255).astype(np.uint8)), size=size))

    fl_paths = sorted(glob.glob(os.path.join(FLOWER_DIR, "*.jpg")))
    rng.shuffle(fl_paths)
    flws_all = [_center_crop_resize(Image.open(p), size=size) for p in fl_paths[:n_per_domain + n_test_per]]

    return dict(
        cats=(cats_all[:n_per_domain], cats_all[n_per_domain:]),
        dogs=(dogs_all[:n_per_domain], dogs_all[n_per_domain:]),
        humans=(hums_all[:n_per_domain], hums_all[n_per_domain:]),
        flowers=(flws_all[:n_per_domain], flws_all[n_per_domain:]),
    )


# ==============================================================================
# 2. ZERO-NN NATIVE 16x16 ORIENTED AUTOSEED BLUEPRINT Phi_27 FOR 128x128 RGB
# ==============================================================================
@torch.no_grad()
def extract_oriented_blueprint_128(rgb_imgs, mws_128, disc_modes, device="cuda", bs=48):
    """Exact (K + 7)-ch native 16x16 zero-NN Oriented Autoseed Blueprint for 128x128 RGB:
      - 0..K-1     : K Smooth Autoseed excess-mode activation maps (native 16x16 from mws_128)
      - K..K+3     : 4 zero-NN Oriented S1 local orientation vectors (cos 2th, sin 2th at j=0,1)
      - K+4..K+6   : 3 coarse Order-0 opponent-color channels (Y, R-G, B-Y) at 16x16.
    """
    dev = torch.device(device)
    V = torch.from_numpy(np.stack([m["vec"] for m in disc_modes["modes"]], axis=0)).to(dev)
    ch_mu = disc_modes["ch_mu"].to(dev)
    ch_sd = disc_modes["ch_sd"].to(dev)

    ys = [rgb_to_opponent(im)[0] for im in rgb_imgs]
    M = encode_images_to_maps(ys, mws_128, device=dev, bs=bs)  # (N, 28, 16, 16)
    Ms = (M - ch_mu) / ch_sd
    Mn = F.normalize(Ms, dim=1)
    act_16 = F.softplus(5.0 * (torch.einsum("nchw,kc->nkhw", Mn, V) - 0.25)) / 5.0

    norms = [soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04) for im in ys]
    L = mws_128.L
    thetas = torch.tensor([l * (math.pi / L) for l in range(L)], device=dev, dtype=torch.float32)
    c2 = torch.cos(2.0 * thetas)[None, :, None, None]
    s2 = torch.sin(2.0 * thetas)[None, :, None, None]

    ori_chunks = []
    for i in range(0, len(norms), bs):
        xb = torch.from_numpy(np.stack(norms[i:i + bs])[:, None, :, :]).float().to(dev)
        s1 = mws_oriented_s1_diff(mws_128, xb)  # (B, J*L, 16, 16)
        s1_jl = s1.view(xb.shape[0], mws_128.J, L, 16, 16)
        ch_list = []
        for j in (0, 1):
            ej = s1_jl[:, j]
            denom = ej.mean(dim=1, keepdim=True) + 0.15
            ch_list.append((ej * c2).mean(dim=1, keepdim=True) / denom)
            ch_list.append((ej * s2).mean(dim=1, keepdim=True) / denom)
        ori_chunks.append(torch.cat(ch_list, dim=1))
    ori_16 = torch.cat(ori_chunks, dim=0)

    X_rgb = torch.from_numpy(np.transpose(np.stack(rgb_imgs), (0, 3, 1, 2))).float().to(dev)
    c16 = F.avg_pool2d(X_rgb, kernel_size=8, stride=8)
    R, G, B = c16[:, 0:1], c16[:, 1:2], c16[:, 2:3]
    Y16  = 0.299 * R + 0.587 * G + 0.114 * B
    RG16 = (R - G) * 0.707
    BY16 = (B - 0.5 * (R + G)) * 0.816

    return torch.cat([act_16, ori_16, Y16, RG16, BY16], dim=1)


# ==============================================================================
# 3. UPGRADED 128x128 DUAL-SIGN EVOFLOW U-NET WITH 16x16 SELF-ATTENTION
# ==============================================================================
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
        ang = t[:, None] * freqs[None, :] * 100.0
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim=128):
        super().__init__()
        self.n1 = nn.GroupNorm(8, c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, c_out)
        self.n2 = nn.GroupNorm(8, c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, t_emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t_proj(F.silu(t_emb))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class SelfAttn2D(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, c * 3, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, hd, d, N)
        q = q.permute(0, 1, 3, 2)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        out = F.scaled_dot_product_attention(q, k, v)  # (B, hd, N, d)
        out = out.permute(0, 1, 3, 2).contiguous().view(B, C, H, W)
        return x + self.proj(out)


class EvoFlow128UNet(nn.Module):
    """128x128 Conditional Rectified Flow U-Net conditioned on native 16x16 Autoseed Blueprints."""
    def __init__(self, cond_ch=27, base=48):
        super().__init__()
        self.cond_ch = cond_ch
        self.t_mlp = nn.Sequential(SinusoidalTimeEmb(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))

        self.in_conv = nn.Conv2d(3 + cond_ch, base, 3, padding=1)
        self.d1 = ResBlock(base, base, 128)                                  # 128x128
        self.down1 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)       # 64x64
        self.d2 = ResBlock(base * 2, base * 2, 128)
        self.down2 = nn.Conv2d(base * 2, base * 3, 4, stride=2, padding=1)   # 32x32
        self.d3 = ResBlock(base * 3, base * 3, 128)
        self.down3 = nn.Conv2d(base * 3, base * 4, 4, stride=2, padding=1)   # 16x16

        self.mid_proj = nn.Conv2d(base * 4 + cond_ch, base * 4, 1)
        self.mid1 = ResBlock(base * 4, base * 4, 128)
        self.mid_attn = SelfAttn2D(base * 4, heads=4)
        self.mid2 = ResBlock(base * 4, base * 4, 128)

        self.up3 = nn.ConvTranspose2d(base * 4, base * 3, 4, stride=2, padding=1)  # 32x32
        self.u3 = ResBlock(base * 6, base * 3, 128)
        self.up2 = nn.ConvTranspose2d(base * 3, base * 2, 4, stride=2, padding=1)  # 64x64
        self.u2 = ResBlock(base * 4, base * 2, 128)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)      # 128x128
        self.u1 = ResBlock(base * 2, base, 128)
        self.out_n = nn.GroupNorm(8, base)
        self.out_c = nn.Conv2d(base, 3, 3, padding=1)

    def forward(self, x_t, t, phi=None):
        te = self.t_mlp(t)
        if phi is None:
            phi = torch.zeros(x_t.shape[0], self.cond_ch, 16, 16, device=x_t.device, dtype=x_t.dtype)
        phi_128 = F.interpolate(phi, size=(128, 128), mode="bilinear", align_corners=False)
        h0 = self.in_conv(torch.cat([x_t, phi_128], dim=1))
        h1 = self.d1(h0, te)
        h2 = self.d2(self.down1(h1), te)
        h3 = self.d3(self.down2(h2), te)
        hb = self.down3(h3)
        hm = self.mid2(self.mid_attn(self.mid1(self.mid_proj(torch.cat([hb, phi], dim=1)), te)), te)
        hu3 = self.u3(torch.cat([self.up3(hm), h3], dim=1), te)
        hu2 = self.u2(torch.cat([self.up2(hu3), h2], dim=1), te)
        hu1 = self.u1(torch.cat([self.up1(hu2), h1], dim=1), te)
        return self.out_c(F.silu(self.out_n(hu1)))


def train_evoflow128(X_imgs, Phi_cond, epochs=45, bs=32, lr=6.5e-4, device="cuda", seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device)
    model = EvoFlow128UNet(cond_ch=Phi_cond.shape[1], base=32).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X1_cpu = torch.from_numpy(np.transpose(np.stack(X_imgs), (0, 3, 1, 2))).float() * 2.0 - 1.0
    Phi_cpu = Phi_cond.detach().cpu()
    n = X1_cpu.shape[0]
    use_amp = (dev.type == "cuda")

    t_start = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot_l = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x1 = X1_cpu[idx].to(dev, non_blocking=True)
            ph = Phi_cpu[idx].to(dev, non_blocking=True)
            if torch.rand(1).item() < 0.5:
                x1 = torch.flip(x1, dims=[3])
                ph = torch.flip(ph, dims=[3])
            # 15% unconditional dropout for sharp Dual-Sign CFG
            drop = (torch.rand(x1.shape[0], 1, 1, 1, device=dev) < 0.15).float()
            ph = ph * (1.0 - drop)
            x0 = torch.randn_like(x1)
            t = torch.sigmoid(torch.randn(x1.shape[0], device=dev) * 0.85)
            tb = t[:, None, None, None]
            xt = (1.0 - tb) * x0 + tb * x1
            v_tgt = x1 - x0
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                v_pred = model(xt, t, ph)
                loss = F.mse_loss(v_pred, v_tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_l += float(loss.item()) * x1.shape[0]
        sched.step()
        if (ep + 1) in (1, 5, 10, 15, 25, 35, epochs):
            print(f"    [EvoFlow128] ep {ep+1:2d}/{epochs} | loss={tot_l/n:.4f} | elapsed={time.time()-t_start:.1f}s", flush=True)
    model.eval()
    return model


@torch.no_grad()
def sample_dual_evoflow_ode(
    model,
    phi_pos=None,
    phi_neg=None,
    s_pos=2.2,
    s_neg=0.0,
    steps=48,
    x0_init=None,
    n_samples=1,
    neg_t_end=0.82,
    apg_eta=0.08,
    seed=123,
    device="cuda",
):
    """Dual-Sign Guided Rectified Flow ODE (Heun 2nd-order midpoint solver) with
    Adaptive-Projected Negative Guidance (APG):
      v_base = v(0) + s_pos * (v(c^+) - v(0))
      dv_neg = v(c^-) - v(0)
      dv_neg_perp = dv_neg - proj_{v_base}(dv_neg)
      v = v_base - s_neg * w_-(t) * (dv_neg_perp + apg_eta * dv_neg_par)
    Removing the parallel luminance-inversion component prevents black/white clipping
    so negative repulsion steers smoothly ALONG the natural color manifold!
    """
    dev = torch.device(device)
    model.eval()
    B = (phi_pos.shape[0] if phi_pos is not None else (phi_neg.shape[0] if phi_neg is not None else n_samples))
    if x0_init is None:
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(B, 3, 128, 128, generator=g, device=dev)
    else:
        x = x0_init.to(dev).clone()

    ph_p = phi_pos.to(dev) if phi_pos is not None else None
    ph_n = phi_neg.to(dev) if phi_neg is not None else None
    zeros = torch.zeros(B, model.cond_ch, 16, 16, device=dev)
    use_amp = (dev.type == "cuda")

    def vel(x_cur, t_scalar):
        tv = torch.full((B,), float(t_scalar), device=dev)
        if s_neg > 0.0 and ph_n is not None:
            if t_scalar <= neg_t_end:
                w_neg = 1.0
            else:
                frac = min(1.0, (t_scalar - neg_t_end) / max(1.0 - neg_t_end, 1e-4))
                w_neg = 0.5 * (1.0 + math.cos(math.pi * frac))
        else:
            w_neg = 0.0

        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            v0 = model(x_cur, tv, zeros).float()
            v_base = v0
            if ph_p is not None and s_pos != 0.0:
                vp = model(x_cur, tv, ph_p).float()
                v_base = v_base + s_pos * (vp - v0)
            v = v_base
            if ph_n is not None and s_neg > 0.0 and w_neg > 0.0:
                vn = model(x_cur, tv, ph_n).float()
                dv = vn - v0
                # APG orthogonal decomposition: keep structural detour, damp brightness-flip blowout!
                dot = (dv * v_base).sum(dim=(1, 2, 3), keepdim=True)
                vnorm2 = (v_base * v_base).sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-4)
                dv_par = (dot / vnorm2) * v_base
                dv_perp = dv - dv_par
                dv_apg = dv_perp + apg_eta * dv_par
                # Cap repulsion magnitude relative to manifold velocity to stay on-manifold
                dv_rms = dv_apg.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp(min=1e-4)
                vb_rms = v_base.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp(min=0.25)
                dv_apg = dv_apg * (0.85 * vb_rms / dv_rms).clamp(max=1.0)
                v = v_base - (s_neg * w_neg) * dv_apg
        return v

    dt = 1.0 / steps
    for k in range(steps):
        t0 = k * dt
        t1 = (k + 1) * dt
        v1 = vel(x, t0)
        x_mid = x + dt * v1
        v2 = vel(x_mid, t1)
        x = x + 0.5 * dt * (v1 + v2)

    imgs = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5).permute(0, 2, 3, 1).cpu().numpy()
    return [imgs[i] for i in range(B)]


def make_blueprint_complement(phi_target, phi_global, K, chroma_flip=0.85):
    """Exact Autoseed Blueprint Complement on the natural manifold:
      - 0..K-1   : Invert active vs absent Autoseed excess modes around global mean (clamped >= 0)
      - K..K+3   : Rotate all local S1 orientations by 90 deg (negate cos 2th, sin 2th!)
      - K+4      : Preserve balanced natural luminance around global mean (prevents black/white clipping!)
      - K+5..K+6 : Invert opponent chroma (R-G, B-Y) around neutral!
    """
    comp = phi_target.clone()
    comp[:, :K] = (1.85 * phi_global[:, :K] - 1.35 * phi_target[:, :K]).clamp(min=0.0, max=1.5)
    comp[:, K:K+4] = -phi_target[:, K:K+4]
    comp[:, K+4:K+5] = (phi_global[:, K+4:K+5] - 0.35 * (phi_target[:, K+4:K+5] - phi_global[:, K+4:K+5])).clamp(0.14, 0.86)
    comp[:, K+5:K+7] = phi_global[:, K+5:K+7] - chroma_flip * (phi_target[:, K+5:K+7] - phi_global[:, K+5:K+7])
    return comp


def project_out_forbidden_modes(phi_bridge, phi_forbid, phi_global, K, beta=1.15):
    """Remove forbidden object's excess Autoseed modes & orientation signature from a bridge blueprint
    while preserving natural luminance & endpoint color!"""
    out = phi_bridge.clone()
    excess_modes = (phi_forbid[:, :K] - phi_global[:, :K]).clamp(min=0.0)
    out[:, :K] = (out[:, :K] - beta * excess_modes).clamp(min=0.0)
    out[:, K:K+4] = out[:, K:K+4] - 0.55 * (phi_forbid[:, K:K+4] - phi_global[:, K:K+4])
    return out


# ==============================================================================
# 4. INDEPENDENT 4-CLASS 128x128 RGB CNN AUDITOR (CAT / DOG / HUMAN / FLOWER)
# ==============================================================================
class FourDomainCNN128(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 192, 3, stride=2, padding=1), nn.BatchNorm2d(192), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(192, 4),
        )

    def forward(self, x):
        return self.net(x)


def train_4domain_auditor(splits, device="cuda", epochs=22, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    X = splits["cats"][0] + splits["dogs"][0] + splits["humans"][0] + splits["flowers"][0]
    y = ([0] * len(splits["cats"][0]) + [1] * len(splits["dogs"][0]) +
         [2] * len(splits["humans"][0]) + [3] * len(splits["flowers"][0]))
    Xt = torch.from_numpy(np.transpose(np.stack(X), (0, 3, 1, 2))).float()
    yt = torch.tensor(y, dtype=torch.long)
    dev = torch.device(device)
    m = FourDomainCNN128().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=2e-4)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 48):
            xb = Xt[perm[i:i+48]].to(dev); yb = yt[perm[i:i+48]].to(dev)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            F.cross_entropy(m(xb), yb).backward()
            opt.step()
    m.eval()
    return m


@torch.no_grad()
def audit_4domain_probs(m, imgs, device="cuda"):
    Xt = torch.from_numpy(np.transpose(np.stack(imgs), (0, 3, 1, 2))).float().to(device)
    logits = m(Xt)
    probs = F.softmax(logits, dim=-1).cpu().numpy()
    return probs  # (N, 4): [Cat, Dog, Human, Flower]


# ==============================================================================
# 5. PURE ZERO-NN FORBIDDEN-HOLE ANTI-IMAGE ART (256x256 -> 2400x2400)
# ==============================================================================
@torch.no_grad()
def discover_depleted_holes_on_sphere(ch_imgs, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device="cuda", seed=42):
    """Autoseed-Anomaly in continuous RI-MWS hypersphere space S^27 (ZERO NN!):
    Finds directions on the hypersphere that are:
      - INSIDE the natural image power-spectrum support (high phase-scrambled null density f_null),
      - YET systematically DEPLETED in the real target class (`f_real(v) - f_null(v) << 0`)!
    Returns both the top depleted forbidden-hole unit vectors `V_neg` AND the top enriched
    positive unit vectors `V_pos` (plus channel mean/std)."""
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    M_real = encode_images_to_maps(ch_imgs, mws_128, device=dev)  # (N, 28, 16, 16)
    ch_mu = M_real.mean(dim=(0, 2, 3), keepdim=True)
    ch_sd = M_real.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)
    Mn_real = F.normalize((M_real - ch_mu) / ch_sd, dim=1)[:, :, 2:-2, 2:-2].permute(0, 2, 3, 1).reshape(-1, 28)

    # Phase-scrambled structural null (exact same 2D power spectrum!)
    null_vecs = []
    for r in range(n_null_reps):
        scr = []
        for im in ch_imgs[:40]:
            F_im = np.fft.fft2(im)
            ang = rng.uniform(0, 2 * np.pi, size=im.shape)
            # Hermitian-symmetric random phase
            ph = np.fft.fft2(rng.standard_normal(im.shape))
            ph = ph / (np.abs(ph) + 1e-8)
            rec = np.fft.ifft2(np.abs(F_im) * ph).real.astype(np.float32)
            scr.append(rec)
        M_n = encode_images_to_maps(scr, mws_128, device=dev)
        Mn_n = F.normalize((M_n - ch_mu) / ch_sd, dim=1)[:, :, 2:-2, 2:-2].permute(0, 2, 3, 1).reshape(-1, 28)
        null_vecs.append(Mn_n)
    Mn_null = torch.cat(null_vecs, dim=0)

    # Subsample candidate pool from BOTH real (for positive peaks) and null (for forbidden holes!)
    idx_r = torch.randperm(Mn_real.shape[0], device=dev)[:2500]
    idx_n = torch.randperm(Mn_null.shape[0], device=dev)[:2500]
    R_sub = Mn_real[idx_r]
    N_sub = Mn_null[idx_n]
    inv_h2 = 1.0 / (bandwidth * bandwidth)

    def eval_excess(Q):
        sim_r = Q @ R_sub.T
        sim_n = Q @ N_sub.T
        fr = torch.exp(-(1.0 - sim_r) * inv_h2).mean(dim=1)
        fn = torch.exp(-(1.0 - sim_n) * inv_h2).mean(dim=1)
        return fr - fn, fr, fn

    ex_n, fr_n, fn_n = eval_excess(N_sub)
    ex_r, fr_r, fn_r = eval_excess(R_sub)

    # Greedy distinct top-K DEPLETED holes (most negative f_real - f_null where f_null is substantial!)
    hole_score = -ex_n  # higher = deeper depleted crater in real images relative to phase null!
    order_neg = torch.argsort(hole_score, descending=True)
    V_neg, scores_neg = [], []
    for idx in order_neg.tolist():
        cand = N_sub[idx]
        if all(float(torch.dot(cand, prev).item()) < 0.72 for prev in V_neg):
            V_neg.append(cand)
            scores_neg.append(float(hole_score[idx].item()))
            if len(V_neg) >= top_k:
                break

    # Greedy distinct top-K ENRICHED positive peaks (to actively suppress!)
    order_pos = torch.argsort(ex_r, descending=True)
    V_pos = []
    for idx in order_pos.tolist():
        cand = R_sub[idx]
        if all(float(torch.dot(cand, prev).item()) < 0.72 for prev in V_pos):
            V_pos.append(cand)
            if len(V_pos) >= top_k:
                break

    return dict(
        V_neg=torch.stack(V_neg, dim=0),  # (K, 28)
        V_pos=torch.stack(V_pos, dim=0),  # (K, 28)
        ch_mu=ch_mu,
        ch_sd=ch_sd,
        mean_hole_depth=float(np.mean(scores_neg)),
    )


def invert_zeronn_forbidden_hole_anti_image(
    mws_inv, hole_Y, hole_RG, hole_BY,
    H=256, W=256, steps=380, lr=0.065, seed=7001, device="cuda",
):
    """Pure ZERO-NN Mathematical Inversion of Autoseed-Anomaly Forbidden Holes!
    Starts strictly from random noise in Fourier 1/f-preconditioned opponent-color space and:
      1. MAXIMIZES alignment with discovered statistically depleted forbidden-hole anti-motifs V_neg,
      2. ACTIVELY SUPPRESSES all positively enriched biological motifs V_pos (pushing cosine < -0.15),
      3. Preserves rich, painterly multi-scale natural luminance & opponent-color dynamic range!
    Produces eerie, lush 'impossible non-objects' visualizing the depleted holes of natural vision.
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    pre = make_fourier_precond(H, W, decay=1.18, device=dev)
    sr = nn.Parameter(torch.randn(1, 3, H, W // 2 + 1, device=dev) * 0.24)
    si = nn.Parameter(torch.randn(1, 3, H, W // 2 + 1, device=dev) * 0.24)
    opt = torch.optim.Adam([sr, si], lr=lr)

    # Spatially varying harmonic weight map across the canvas so multiple distinct forbidden-hole
    # anti-motifs weave together organically across the 256x256 square (never monotonous wallpaper!)
    S = H // (2 ** mws_inv.J)  # 32 for H=256, J=3
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, S, device=dev),
        torch.linspace(-1.0, 1.0, S, device=dev),
        indexing="ij",
    )
    rr = torch.sqrt(xx * xx + yy * yy)
    ang = torch.atan2(yy, xx)

    def spatial_hole_weights(K, phase_shift=0.0):
        ws = []
        for k in range(K):
            phi_k = phase_shift + k * (2.0 * math.pi / K)
            # Smooth radial-angular organic territory per forbidden-hole anti-motif
            field = 0.55 + 0.45 * torch.cos(2.0 * ang + phi_k + 2.4 * rr) * torch.exp(-0.35 * rr * rr)
            ws.append(field)
        W_sp = torch.stack(ws, dim=0)  # (K, S, S)
        return F.softmax(2.8 * W_sp, dim=0)[None, :, :, :]  # (1, K, S, S)

    W_Y  = spatial_hole_weights(hole_Y["V_neg"].shape[0],  phase_shift=0.0)
    W_RG = spatial_hole_weights(hole_RG["V_neg"].shape[0], phase_shift=1.1)
    W_BY = spatial_hole_weights(hole_BY["V_neg"].shape[0], phase_shift=2.3)

    sigma_bg = 12.0 if H >= 256 else 8.0
    cfgs = [
        (hole_Y,  W_Y,  1.00),
        (hole_RG, W_RG, 0.72),
        (hole_BY, W_BY, 0.72),
    ]

    for step in range(steps):
        opt.zero_grad()
        img = fourier_to_image(sr, si, pre, H, W)  # (1, 3, H, W) in [0, 1]
        R, G, B = img[:, 0:1], img[:, 1:2], img[:, 2:3]
        Y  = 0.299 * R + 0.587 * G + 0.114 * B
        RG = (R - G) * 0.707
        BY = (B - 0.5 * (R + G)) * 0.816

        loss_total = 0.0
        for ch_t, (hcfg, W_sp, w_ch) in zip([Y, RG, BY], cfgs):
            xn = differentiable_soft_local_norm(ch_t, sigma_bg=sigma_bg, eps_floor=0.04)
            M = mws_forward_diff(mws_inv, xn)
            Ms = (M - hcfg["ch_mu"]) / hcfg["ch_sd"]
            Mn = F.normalize(Ms, dim=1)  # (1, 28, S, S)

            # 1. Maximize alignment with spatially-woven FORBIDDEN HOLES V_neg
            sim_neg = torch.einsum("nchw,kc->nkhw", Mn, hcfg["V_neg"])
            l_hole = -((sim_neg * W_sp).sum(dim=1)[:, 2:-2, 2:-2].mean())

            # 2. Actively SUPPRESS all positively enriched biological motifs V_pos!
            sim_pos = torch.einsum("nchw,kc->nkhw", Mn, hcfg["V_pos"])
            l_suppress = F.relu(sim_pos[:, :, 2:-2, 2:-2] + 0.12).pow(2).mean()

            loss_total = loss_total + w_ch * (1.35 * l_hole + 2.20 * l_suppress)

        # Rich natural tonal & chromatic contrast (never muddy gray, never clipped neon)
        loss_bal = (
            0.35 * ((Y.std() - 0.23) ** 2 + (Y.mean() - 0.48) ** 2)
            + 0.25 * ((RG.std() - 0.115) ** 2 + (BY.std() - 0.125) ** 2)
        )
        (loss_total + loss_bal).backward()
        opt.step()

    with torch.no_grad():
        out_rgb = fourier_to_image(sr, si, pre, H, W)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(out_rgb, 0.0, 1.0)


def save_evoflow_square_print(img_128_rgb, out_path, mat_rgb=(0.962, 0.955, 0.942), frame_val=0.14):
    """Render a 128x128 color EvoFlow artwork into the exact 2400x2400 @ 300 DPI square museum-framed
    wall print style (2160x2160 image + crisp hairline frame + warm archival mat)."""
    im_pil = Image.fromarray((np.clip(img_128_rgb, 0.0, 1.0) * 255).astype(np.uint8))
    up = np.asarray(im_pil.resize((2160, 2160), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    # Subtle micro-contrast preservation without blowing out highlights
    lo, hi = np.percentile(up, [0.5, 99.5])
    up = np.clip((up - lo) / max(hi - lo, 1e-5), 0.0, 1.0)

    canvas = np.ones((2400, 2400, 3), dtype=np.float32) * np.array(mat_rgb, dtype=np.float32)
    canvas[120:2280, 120:2280] = up
    canvas[118:120, 118:2282] = frame_val; canvas[2280:2282, 118:2282] = frame_val
    canvas[118:2282, 118:120] = frame_val; canvas[118:2282, 2280:2282] = frame_val
    Image.fromarray((canvas * 255).astype(np.uint8)).save(out_path, dpi=(300, 300))
    return up


# ==============================================================================
# 6. MAIN PIPELINE: TRAIN, AUDIT, SYNTHESIZE PRINTS 19-24 & VERIFY
# ==============================================================================
def main():
    t0 = time.time()
    torch.manual_seed(42); np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK AA: DUAL-SIGN 128px EVOFLOW & ZERO-NN FORBIDDEN-HOLE ANTI-ART ================", flush=True)

    sp = load_4domain_anthology_128(n_per_domain=600, n_test_per=50, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    all_te = sp["cats"][1] + sp["dogs"][1] + sp["humans"][1] + sp["flowers"][1]
    print(f"  Loaded 4-Domain 128x128 RGB Anthology: Train={len(all_tr)} | Test={len(all_te)}", flush=True)

    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    mws_256 = RotationInvariantMWS2D(H=256, W=256, J=3, L=6, device=device)
    bundle_path = os.path.join(OUT_DIR, "evoflow128_bundle.pt")

    if os.path.exists(bundle_path):
        print(f"  Loading matched EvoFlow128 + Autoseed-modes bundle -> {bundle_path}", flush=True)
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        disc = bundle["disc"]
        K = disc["n_modes"]
    else:
        y_pool = [rgb_to_opponent(im)[0] for im in (sp["cats"][0][:20] + sp["dogs"][0][:20] + sp["humans"][0][:20] + sp["flowers"][0][:20])]
        disc = discover_multimode_shoulder_autoseed(
            y_pool, mws_128, bandwidth=0.25, n_null_reps=29, merge_cos=0.78, max_modes=20, alpha=0.05, device=device, seed=42
        )
        K = disc["n_modes"]
        print(f"  Discovered {K} diverse 4-domain Smooth Autoseed modes -> {K+7}-ch native 16x16 Blueprint!", flush=True)

    Phi_tr = extract_oriented_blueprint_128(all_tr, mws_128, disc, device=device, bs=32).cpu()
    Phi_te = extract_oriented_blueprint_128(all_te, mws_128, disc, device=device, bs=32).cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Train independent 4-class 128x128 RGB CNN auditor
    print("  Training independent 4-class 128x128 RGB CNN auditor...", flush=True)
    auditor = train_4domain_auditor(sp, device=device, epochs=22, seed=42)
    te_probs = audit_4domain_probs(auditor, all_te, device=device)
    te_true = np.array([0]*50 + [1]*50 + [2]*50 + [3]*50)
    auditor_acc = float((te_probs.argmax(axis=1) == te_true).mean())
    print(f"    Auditor held-out 4-class accuracy = {auditor_acc:.3f}", flush=True)

    # 3. Load or train 128x128 Dual-Sign Oriented EvoFlow (saved TOGETHER with disc modes!)
    if os.path.exists(bundle_path):
        evoflow = EvoFlow128UNet(cond_ch=K + 7, base=32).to(device)
        evoflow.load_state_dict(bundle["model_state"])
        evoflow.eval()
    else:
        print(f"  Training 128x128 Dual-Sign Oriented EvoFlow ({K+7}-ch, 45 epochs, bf16)...", flush=True)
        evoflow = train_evoflow128(all_tr, Phi_tr, epochs=45, bs=32, lr=6.5e-4, device=device, seed=42)
        disc_cpu = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in disc.items()}
        torch.save(dict(model_state=evoflow.state_dict(), disc=disc_cpu), bundle_path)

    # Quick quantitative feature fidelity audit on 40 held-out 4-domain images (chunked bs=10)
    te_40_idx = list(range(0, 10)) + list(range(50, 60)) + list(range(100, 110)) + list(range(150, 160))
    Phi_te_40 = Phi_te[te_40_idx]
    gen_40 = []
    for k0 in range(0, 40, 10):
        gen_40.extend(sample_dual_evoflow_ode(evoflow, phi_pos=Phi_te_40[k0:k0+10], s_pos=2.2, s_neg=0.0, steps=44, seed=901 + k0, device=device))
    Phi_gen_40 = extract_oriented_blueprint_128(gen_40, mws_128, disc, device=device, bs=16).cpu().numpy()
    r_overall = float(np.corrcoef(Phi_te_40.numpy().ravel(), Phi_gen_40.ravel())[0, 1])
    gen_40_acc = float((audit_4domain_probs(auditor, gen_40, device=device).argmax(axis=1) == np.array([0]*10 + [1]*10 + [2]*10 + [3]*10)).mean())
    print(f"  128x128 EvoFlow Audit: Blueprint Fidelity r = {r_overall:.3f} | Class Recovery Acc = {gen_40_acc:.3f}", flush=True)

    # ==========================================================================
    # PART A: POSITIVE 128x128 GALLERY ART (PRINT 19: BOTANICAL MONA LISA)
    # ==========================================================================
    mona_128 = load_painting_face_crop(os.path.join(HUMAN_DIR, "mona_lisa.jpg"), (295, 190, 615, 510), size=128)
    verm_128 = load_painting_face_crop(os.path.join(HUMAN_DIR, "pearl_earring.jpg"), (200, 155, 740, 695), size=128)
    phi_paint = extract_oriented_blueprint_128([mona_128, verm_128], mws_128, disc, device=device).cpu()

    # Select crisp vibrant held-out exemplars via auditor confidence!
    p_cats = audit_4domain_probs(auditor, sp["cats"][1], device=device)[:, 0]
    p_hums = audit_4domain_probs(auditor, sp["humans"][1], device=device)[:, 2]
    p_flws = audit_4domain_probs(auditor, sp["flowers"][1], device=device)[:, 3]
    best_cat_i = int(np.argmax(p_cats))
    best_hum_i = int(np.argmax(p_hums))
    # Pick a richly colorful vibrant flower (high confidence + high chroma)
    flw_chroma = np.array([np.std(im[:, :, 0] - im[:, :, 1]) + np.std(im[:, :, 2] - 0.5*(im[:, :, 0]+im[:, :, 1])) for im in sp["flowers"][1]])
    best_flw_i = int(np.argmax(p_flws * (0.5 + flw_chroma)))

    phi_cat_ex = Phi_te[best_cat_i:best_cat_i+1]
    phi_hum_ex = Phi_te[100 + best_hum_i:100 + best_hum_i+1]
    phi_flw_ex = Phi_te[150 + best_flw_i:150 + best_flw_i+1]

    # Mean class prototypes for broad semantic repulsion!
    phi_cat_mean = Phi_tr[0:600].mean(dim=0, keepdim=True)
    phi_hum_mean = Phi_tr[1200:1800].mean(dim=0, keepdim=True)
    phi_flw_mean = Phi_tr[1800:2400].mean(dim=0, keepdim=True)

    # Botanical Mona Lisa: crisp Mona Lisa inner face + vibrant flower outer halo
    mask_outer = torch.ones(1, 1, 16, 16)
    mask_outer[:, :, 4:12, 4:12] = 0.0
    # Smooth border blend
    mask_outer = F.avg_pool2d(mask_outer, kernel_size=3, stride=1, padding=1)
    phi_mona_bot = phi_paint[0:1] * (1.0 - 0.88 * mask_outer) + phi_flw_ex * (0.88 * mask_outer)
    gen_mona_bot = sample_dual_evoflow_ode(evoflow, phi_pos=phi_mona_bot, s_pos=2.4, s_neg=0.0, steps=54, seed=2019, device=device)[0]
    gen_mona_pos = sample_dual_evoflow_ode(evoflow, phi_pos=phi_paint[0:1], s_pos=2.4, s_neg=0.0, steps=54, seed=2019, device=device)[0]

    # ==========================================================================
    # PART B: OBSTACLE-AVOIDING EVOFLOW ("PREVENT FLOW VIA FORBIDDEN OBJECTS")
    # ==========================================================================
    # 5-step bridge: Flower -> Human routed through a Cat-contaminated corridor!
    # Unconstrained (`s_neg=0`) drifts right through Cat; Repelled (`c^- = phi_cat_ex`, `s_neg=2.0`)
    # steers strictly AROUND Cat while landing cleanly on Human!
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    bridge_phis = []
    for a in alphas:
        # Bell-shaped Cat obstacle sitting squarely across the middle of the Flower->Human path
        cat_bump = 0.55 * math.sin(math.pi * a)
        base = (1.0 - a) * phi_flw_ex + a * phi_hum_ex
        bridge_phis.append((base + cat_bump * phi_cat_ex) / (1.0 + cat_bump))
    phi_global_mean = Phi_tr.mean(dim=0, keepdim=True)
    Phi_bridge = torch.cat(bridge_phis, dim=0)
    Phi_forbid_cat = phi_cat_ex.repeat(len(alphas), 1, 1, 1)
    Phi_bridge_proj = project_out_forbidden_modes(Phi_bridge, Phi_forbid_cat, phi_global_mean, K=K, beta=1.25)

    g_b = torch.Generator(device=device).manual_seed(3020)
    x0_b = torch.randn(1, 3, 128, 128, generator=g_b, device=device).repeat(len(alphas), 1, 1, 1)

    bridge_unconstrained = sample_dual_evoflow_ode(
        evoflow, phi_pos=Phi_bridge, phi_neg=None, s_pos=2.3, s_neg=0.0, steps=52, x0_init=x0_b, device=device
    )
    bridge_avoid_cat = sample_dual_evoflow_ode(
        evoflow, phi_pos=Phi_bridge_proj, phi_neg=Phi_forbid_cat, s_pos=2.3, s_neg=1.35, steps=52, x0_init=x0_b, neg_t_end=0.80, apg_eta=0.06, device=device
    )
    probs_uncon = audit_4domain_probs(auditor, bridge_unconstrained, device=device)  # (5, 4)
    probs_avoid = audit_4domain_probs(auditor, bridge_avoid_cat, device=device)      # (5, 4)

    # Also test across 12 random held-out Flower->Human corridors to quantify statistical robustness!
    uncon_cat_p, avoid_cat_p, avoid_end_p = [], [], []
    for k in range(12):
        pf = Phi_te[150 + k:151 + k]
        ph = Phi_te[100 + k:101 + k]
        pc = Phi_te[k:k + 1]
        pmid = (0.5 * pf + 0.5 * ph + 0.55 * pc) / 1.55
        pmid_proj = project_out_forbidden_modes(pmid, pc, phi_global_mean, K=K, beta=1.25)
        gk = torch.Generator(device=device).manual_seed(4100 + k)
        xk = torch.randn(1, 3, 128, 128, generator=gk, device=device)
        im_u = sample_dual_evoflow_ode(evoflow, phi_pos=pmid, s_pos=2.3, s_neg=0.0, steps=42, x0_init=xk, device=device)[0]
        im_a = sample_dual_evoflow_ode(evoflow, phi_pos=pmid_proj, phi_neg=pc, s_pos=2.3, s_neg=1.35, steps=42, x0_init=xk, neg_t_end=0.80, apg_eta=0.06, device=device)[0]
        pu = audit_4domain_probs(auditor, [im_u], device=device)[0]
        pa = audit_4domain_probs(auditor, [im_a], device=device)[0]
        uncon_cat_p.append(float(pu[0]))
        avoid_cat_p.append(float(pa[0]))
        avoid_end_p.append(float(pa[2] + pa[3]))  # Flower+Human mass preserved!

    print("\n--- QUANTITATIVE AUDIT A: OBSTACLE-AVOIDING EVOFLOW (FORBID CAT ON FLOWER->HUMAN BRIDGE) ---", flush=True)
    print(f"  Midpoint P(Cat) across 12 bridges: Unconstrained={np.mean(uncon_cat_p):.3f} -> Negative-Repelled={np.mean(avoid_cat_p):.3f} "
          f"(reduction = {100*(1 - np.mean(avoid_cat_p)/max(np.mean(uncon_cat_p), 1e-6)):.1f}%)", flush=True)
    print(f"  Midpoint P(Flower+Human) preserved under repulsion: {np.mean(avoid_end_p):.3f}", flush=True)

    # ==========================================================================
    # PART C: ON-MANIFOLD NEGATIVE-FLOW ANTI-PORTRAITS (BLUEPRINT COMPLEMENT + APG)
    # ==========================================================================
    phi_cat_tgt  = 0.55 * phi_cat_ex + 0.45 * phi_cat_mean
    phi_hum_tgt  = 0.55 * phi_hum_ex + 0.45 * phi_hum_mean
    phi_flw_tgt  = 0.55 * phi_flw_ex + 0.45 * phi_flw_mean
    phi_mona_tgt = phi_paint[0:1]

    anti_cat_evoflow  = sample_dual_evoflow_ode(
        evoflow, phi_pos=make_blueprint_complement(phi_cat_tgt, phi_global_mean, K),
        phi_neg=phi_cat_tgt, s_pos=2.1, s_neg=1.25, steps=54, neg_t_end=0.80, apg_eta=0.06, seed=5021, device=device
    )[0]
    anti_hum_evoflow  = sample_dual_evoflow_ode(
        evoflow, phi_pos=make_blueprint_complement(phi_hum_tgt, phi_global_mean, K),
        phi_neg=phi_hum_tgt, s_pos=2.1, s_neg=1.25, steps=54, neg_t_end=0.80, apg_eta=0.06, seed=5022, device=device
    )[0]
    anti_mona_evoflow = sample_dual_evoflow_ode(
        evoflow, phi_pos=make_blueprint_complement(phi_mona_tgt, phi_global_mean, K),
        phi_neg=phi_mona_tgt, s_pos=2.1, s_neg=1.25, steps=54, neg_t_end=0.80, apg_eta=0.06, seed=5023, device=device
    )[0]
    anti_flw_evoflow  = sample_dual_evoflow_ode(
        evoflow, phi_pos=make_blueprint_complement(phi_flw_tgt, phi_global_mean, K),
        phi_neg=phi_flw_tgt, s_pos=2.1, s_neg=1.25, steps=54, neg_t_end=0.80, apg_eta=0.06, seed=5024, device=device
    )[0]

    # Audit Anti-Portraits quantitatively (target probability & mode correlation!)
    p_anti = audit_4domain_probs(auditor, [anti_cat_evoflow, anti_hum_evoflow, anti_mona_evoflow, anti_flw_evoflow], device=device)
    Phi_anti_gen = extract_oriented_blueprint_128([anti_cat_evoflow, anti_hum_evoflow, anti_mona_evoflow, anti_flw_evoflow], mws_128, disc, device=device).cpu().numpy()
    r_anti_cat  = float(np.corrcoef(Phi_anti_gen[0, :K].ravel(), phi_cat_ex[0, :K].numpy().ravel())[0, 1])
    r_anti_hum  = float(np.corrcoef(Phi_anti_gen[1, :K].ravel(), phi_hum_ex[0, :K].numpy().ravel())[0, 1])
    r_anti_mona = float(np.corrcoef(Phi_anti_gen[2, :K].ravel(), phi_paint[0, :K].numpy().ravel())[0, 1])
    print("\n--- QUANTITATIVE AUDIT B: NEGATIVE-FLOW ANTI-PORTRAITS ---", flush=True)
    print(f"  Anti-Cat  : P(Cat)={p_anti[0,0]:.4f} | Mode corr vs Cat  = {r_anti_cat:+.3f}", flush=True)
    print(f"  Anti-Human: P(Hum)={p_anti[1,2]:.4f} | Mode corr vs Hum  = {r_anti_hum:+.3f}", flush=True)
    print(f"  Anti-Mona : P(Hum)={p_anti[2,2]:.4f} | Mode corr vs Mona = {r_anti_mona:+.3f}", flush=True)
    print(f"  Anti-Flw  : P(Flw)={p_anti[3,3]:.4f}", flush=True)

    # ==========================================================================
    # PART D: PURE ZERO-NN FORBIDDEN-HOLE ANTI-IMAGE ART (256x256 -> 2400x2400)
    # ==========================================================================
    # Free EvoFlow & Auditor from GPU before Zero-NN 256x256 hole discovery & inversion
    evoflow.cpu(); auditor.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n  Discovering Autoseed-Anomaly Depleted Forbidden Holes on S^27 (Cats & Humans, ZERO NN)...", flush=True)
    cats_clean = [clean_deblock_rgb(im, 0.70) for im in sp["cats"][0][:120]]
    hums_clean = [clean_deblock_rgb(im, 0.70) for im in sp["humans"][0][:120]]
    cY, cRG, cBY = [list(x) for x in zip(*[rgb_to_opponent(im) for im in cats_clean])]
    hY, hRG, hBY = [list(x) for x in zip(*[rgb_to_opponent(im) for im in hums_clean])]

    hole_cY  = discover_depleted_holes_on_sphere(cY,  mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=801)
    hole_cRG = discover_depleted_holes_on_sphere(cRG, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=802)
    hole_cBY = discover_depleted_holes_on_sphere(cBY, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=803)

    hole_hY  = discover_depleted_holes_on_sphere(hY,  mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=901)
    hole_hRG = discover_depleted_holes_on_sphere(hRG, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=902)
    hole_hBY = discover_depleted_holes_on_sphere(hBY, mws_128, bandwidth=0.30, n_null_reps=19, top_k=6, device=device, seed=903)
    print(f"    Mean depleted hole depth: Cat(Y)={hole_cY['mean_hole_depth']:.4f} | Human(Y)={hole_hY['mean_hole_depth']:.4f}", flush=True)

    print("  Inverting Zero-NN Forbidden-Hole Anti-Cat (256x256 -> Print 23)...", flush=True)
    zeronn_anti_cat_256 = invert_zeronn_forbidden_hole_anti_image(
        mws_256, hole_cY, hole_cRG, hole_cBY, H=256, W=256, steps=280, lr=0.072, seed=7023, device=device
    )
    print("  Inverting Zero-NN Forbidden-Hole Anti-Human (256x256 -> Print 24)...", flush=True)
    zeronn_anti_hum_256 = invert_zeronn_forbidden_hole_anti_image(
        mws_256, hole_hY, hole_hRG, hole_hBY, H=256, W=256, steps=280, lr=0.072, seed=7024, device=device
    )

    # Audit Zero-NN Anti-Images: compare cosine alignment to V_neg (holes) vs V_pos (enriched motifs)
    def audit_zeronn_hole_alignment(im256, hY_cfg):
        im128 = np.asarray(Image.fromarray((im256 * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        y_ch = rgb_to_opponent(im128)[0]
        M = encode_images_to_maps([y_ch], mws_128, device=device)
        Mn = F.normalize((M - hY_cfg["ch_mu"]) / hY_cfg["ch_sd"], dim=1)[:, :, 2:-2, 2:-2]
        sim_neg = float(torch.einsum("nchw,kc->nkhw", Mn, hY_cfg["V_neg"]).max(dim=1).values.mean().item())
        sim_pos = float(torch.einsum("nchw,kc->nkhw", Mn, hY_cfg["V_pos"]).max(dim=1).values.mean().item())
        return sim_neg, sim_pos, im128

    cat_h_neg, cat_h_pos, zeronn_anti_cat_128 = audit_zeronn_hole_alignment(zeronn_anti_cat_256, hole_cY)
    hum_h_neg, hum_h_pos, zeronn_anti_hum_128 = audit_zeronn_hole_alignment(zeronn_anti_hum_256, hole_hY)
    # Compare with real Cat / Human images!
    real_c_neg, real_c_pos, _ = audit_zeronn_hole_alignment(sp["cats"][1][best_cat_i], hole_cY)
    real_h_neg, real_h_pos, _ = audit_zeronn_hole_alignment(sp["humans"][1][best_hum_i], hole_hY)
    print("\n--- QUANTITATIVE AUDIT C: ZERO-NN FORBIDDEN-HOLE ANTI-IMAGE ALIGNMENT ---", flush=True)
    print(f"  Zero-NN Anti-Cat  : Hole-Align={cat_h_neg:+.3f} vs Pos-Align={cat_h_pos:+.3f} (Real Cat: Hole={real_c_neg:+.3f}, Pos={real_c_pos:+.3f})", flush=True)
    print(f"  Zero-NN Anti-Human: Hole-Align={hum_h_neg:+.3f} vs Pos-Align={hum_h_pos:+.3f} (Real Hum: Hole={real_h_neg:+.3f}, Pos={real_h_pos:+.3f})", flush=True)

    # ==========================================================================
    # SAVE ALL 6 LARGE SQUARE 2400x2400 @ 300-DPI MUSEUM-FRAMED PRINTS (19-24)
    # ==========================================================================
    p19 = os.path.join(PRINTS_DIR, "mws_autoseed_print_19_evoflow128_botanical_mona_lisa.png")
    p20 = os.path.join(PRINTS_DIR, "mws_autoseed_print_20_evoflow128_flower_human_avoid_cat.png")
    p21 = os.path.join(PRINTS_DIR, "mws_autoseed_print_21_evoflow128_anti_cat.png")
    p22 = os.path.join(PRINTS_DIR, "mws_autoseed_print_22_evoflow128_anti_mona_lisa.png")
    p23 = os.path.join(PRINTS_DIR, "mws_autoseed_print_23_zeronn_forbidden_hole_anti_cat.png")
    p24 = os.path.join(PRINTS_DIR, "mws_autoseed_print_24_zeronn_forbidden_hole_anti_human.png")

    save_evoflow_square_print(gen_mona_bot,        p19, mat_rgb=(0.965, 0.958, 0.944))
    save_evoflow_square_print(bridge_avoid_cat[2], p20, mat_rgb=(0.962, 0.958, 0.948))
    save_evoflow_square_print(anti_cat_evoflow,    p21, mat_rgb=(0.956, 0.960, 0.966))
    save_evoflow_square_print(anti_mona_evoflow,   p22, mat_rgb=(0.960, 0.956, 0.964))
    save_framed_300dpi_print(zeronn_anti_cat_256,  p23, mat_rgb=(0.954, 0.958, 0.965))
    save_framed_300dpi_print(zeronn_anti_hum_256,  p24, mat_rgb=(0.964, 0.956, 0.954))
    print(f"\n  Saved 6 large square 2400x2400 @ 300 DPI framed prints in {PRINTS_DIR}", flush=True)

    # ==========================================================================
    # SCIENTIFIC VERIFICATION & VISUAL COMPARISON FIGURE
    # ==========================================================================
    fig = plt.figure(figsize=(16.0, 12.2), facecolor="white")
    gs = fig.add_gridspec(3, 6, hspace=0.38, wspace=0.18, top=0.91, bottom=0.05, left=0.04, right=0.98)
    fig.suptitle(
        "Track AA — Dual-Sign 128x128 Oriented EvoFlow (Obstacle Avoidance + Anti-Portraits) & Zero-NN Forbidden-Hole Anti-Art",
        fontsize=13.5, fontweight="bold", y=0.965
    )

    # Row 1: Unconstrained Flower->Human (Cat-contaminated corridor) vs Negative-Repelled (Forbid Cat) + Probability Curve
    for i in range(5):
        ax = fig.add_subplot(gs[0, i])
        # Stack unconstrained (top) and avoid-cat (bottom) inside one vertical comparison cell!
        combo = np.concatenate([bridge_unconstrained[i], np.ones((4, 128, 3), dtype=np.float32), bridge_avoid_cat[i]], axis=0)
        ax.imshow(combo)
        ax.set_title(f"a={alphas[i]:.2f}\nUncon P(Cat)={probs_uncon[i,0]:.2f}\nAvoid P(Cat)={probs_avoid[i,0]:.2f}", fontsize=8.2)
        ax.axis("off")
        if i == 0:
            ax.text(-8, 64, "Uncon\n(s-=0)", fontsize=8.5, fontweight="bold", ha="right", va="center", color="#b91c1c")
            ax.text(-8, 196, "Forbid\nCat", fontsize=8.5, fontweight="bold", ha="right", va="center", color="#0f766e")

    ax_p = fig.add_subplot(gs[0, 5])
    ax_p.plot(alphas, probs_uncon[:, 0], "o-", color="#dc2626", lw=2.2, label="Unconstrained P(Cat)")
    ax_p.plot(alphas, probs_avoid[:, 0], "s-", color="#0f766e", lw=2.2, label="Repelled P(Cat)")
    ax_p.plot(alphas, probs_avoid[:, 2] + probs_avoid[:, 3], "^--", color="#4338ca", lw=1.6, label="Repelled P(Flw+Hum)")
    ax_p.set_ylim(-0.04, 1.08); ax_p.set_xlabel("Bridge Alpha (Flower -> Human)", fontsize=8.5)
    ax_p.set_title(f"12-Bridge Mean P(Cat):\n{np.mean(uncon_cat_p):.2f} -> {np.mean(avoid_cat_p):.2f}", fontsize=9.0, fontweight="bold")
    ax_p.legend(fontsize=7.2, loc="center right"); ax_p.grid(alpha=0.25)

    # Row 2: Positive vs Negative-Flow Anti-Portraits (EvoFlow 128x128)
    row2_items = [
        (gen_mona_pos,      "Positive EvoFlow 128\nMona Lisa (Zero-Shot)"),
        (gen_mona_bot,      "Print 19: Positive EvoFlow\nBotanical Mona Lisa"),
        (anti_mona_evoflow, f"Print 22: Negative EvoFlow\nAnti-Mona (r={r_anti_mona:+.2f})"),
        (anti_cat_evoflow,  f"Print 21: Negative EvoFlow\nAnti-Cat (P={p_anti[0,0]:.3f})"),
        (anti_hum_evoflow,  f"Negative EvoFlow\nAnti-Human (P={p_anti[1,2]:.3f})"),
        (anti_flw_evoflow,  f"Negative EvoFlow\nAnti-Flower (P={p_anti[3,3]:.3f})"),
    ]
    for i, (im, ttl) in enumerate(row2_items):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(im); ax.set_title(ttl, fontsize=8.4); ax.axis("off")

    # Row 3: Zero-NN Forbidden-Hole Anti-Images vs Real Exemplars + Quantitative Alignment Bar Chart
    row3_items = [
        (sp["cats"][1][best_cat_i],   f"Real Held-Out Cat\nHole={real_c_neg:+.2f} | Pos={real_c_pos:+.2f}"),
        (zeronn_anti_cat_256[14:-14, 14:-14], f"Print 23: Zero-NN Anti-Cat\nHole={cat_h_neg:+.2f} | Pos={cat_h_pos:+.2f}"),
        (sp["humans"][1][best_hum_i], f"Real Held-Out Human\nHole={real_h_neg:+.2f} | Pos={real_h_pos:+.2f}"),
        (zeronn_anti_hum_256[14:-14, 14:-14], f"Print 24: Zero-NN Anti-Human\nHole={hum_h_neg:+.2f} | Pos={hum_h_pos:+.2f}"),
        (bridge_avoid_cat[2],         "Print 20: Flower->Human\nMidpoint (Cat Forbidden!)"),
    ]
    for i, (im, ttl) in enumerate(row3_items):
        ax = fig.add_subplot(gs[2, i])
        ax.imshow(im); ax.set_title(ttl, fontsize=8.4); ax.axis("off")

    ax_b = fig.add_subplot(gs[2, 5])
    cats_lbl = ["Real Cat", "Zero-NN\nAnti-Cat", "Real Hum", "Zero-NN\nAnti-Hum"]
    x_pos = np.arange(4); w = 0.36
    ax_b.bar(x_pos - w/2, [real_c_pos, cat_h_pos, real_h_pos, hum_h_pos], width=w, color="#0284c7", label="Pos Motif Align")
    ax_b.bar(x_pos + w/2, [real_c_neg, cat_h_neg, real_h_neg, hum_h_neg], width=w, color="#b91c1c", label="Forbidden-Hole Align")
    ax_b.axhline(0.0, color="#334155", lw=0.8)
    ax_b.set_xticks(x_pos); ax_b.set_xticklabels(cats_lbl, fontsize=7.6)
    ax_b.set_title("Zero-NN Sign Inversion\n(Pos Motifs -> Holes)", fontsize=9.0, fontweight="bold")
    ax_b.legend(fontsize=7.2); ax_b.grid(axis="y", alpha=0.25)

    fig_png = os.path.join(OUT_DIR, "track_aa_dual_evoflow_and_anti_art.png")
    fig_pdf = os.path.join(OUT_DIR, "track_aa_dual_evoflow_and_anti_art.pdf")
    fig.savefig(fig_png, dpi=180); fig.savefig(fig_pdf)
    plt.close(fig)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        evoflow128_blueprint_ch=K + 7,
        evoflow128_fidelity_r=round(r_overall, 4),
        evoflow128_class_recovery_acc=round(gen_40_acc, 4),
        auditor_heldout_acc=round(auditor_acc, 4),
        obstacle_avoidance_12bridges=dict(
            unconstrained_cat_prob=round(float(np.mean(uncon_cat_p)), 4),
            repelled_cat_prob=round(float(np.mean(avoid_cat_p)), 4),
            relative_cat_reduction_pct=round(float(100.0 * (1.0 - np.mean(avoid_cat_p) / max(np.mean(uncon_cat_p), 1e-6))), 2),
            preserved_flower_plus_human_prob=round(float(np.mean(avoid_end_p)), 4),
        ),
        negative_evoflow_anti_portraits=dict(
            anti_cat_p_cat=round(float(p_anti[0, 0]), 4),
            anti_cat_mode_r=round(r_anti_cat, 4),
            anti_human_p_human=round(float(p_anti[1, 2]), 4),
            anti_human_mode_r=round(r_anti_hum, 4),
            anti_mona_p_human=round(float(p_anti[2, 2]), 4),
            anti_mona_mode_r=round(r_anti_mona, 4),
            anti_flower_p_flower=round(float(p_anti[3, 3]), 4),
        ),
        zeronn_forbidden_hole_inversion=dict(
            cat_hole_align=round(cat_h_neg, 4), cat_pos_align=round(cat_h_pos, 4),
            real_cat_hole_align=round(real_c_neg, 4), real_cat_pos_align=round(real_c_pos, 4),
            hum_hole_align=round(hum_h_neg, 4), hum_pos_align=round(hum_h_pos, 4),
            real_hum_hole_align=round(real_h_neg, 4), real_hum_pos_align=round(real_h_pos, 4),
        ),
        prints_300dpi=[p19, p20, p21, p22, p23, p24],
    )
    with open(os.path.join(OUT_DIR, "track_aa_dual_evoflow_and_anti_art.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE Track AA in {time.time() - t0:.1f}s -> {fig_png}", flush=True)


if __name__ == "__main__":
    main()
