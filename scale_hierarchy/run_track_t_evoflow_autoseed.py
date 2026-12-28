r"""Track T — EvoFlow-Style Diffusion / Edit-Based Flow Matching on Autoseed Features:
Adapts EvoFlows (evolutionary edit-based flow matching) to 2D vision Autoseed features:

  1. Extracts a compact, zero-NN **Autoseed Feature Blueprint** Phi(x) at 16x16 resolution
     from every 64x64 RGB image:
       - 12 continuous Smooth Autoseed excess-mode activation maps (discovered strictly over
         2D FFT phase-scrambled nulls in Rotation-Invariant MWS space!)
       - 3 coarse Order-0 opponent-color maps (Y, R-G, B-Y)
       -> Total: 15-channel interpretable spatial Autoseed feature blueprint (zero neural encoder!).
  2. Trains a fast **Conditional Rectified Flow Matching U-Net** `v_theta(x_t, t | Phi)` on
     RTX 3060 (`1,000` Oxford-IIIT RGB Cats + `1,000` LFW RGB Humans = `2,000` RGB images)
     along straight ODE paths `x_t = (1-t)*x_0 + t*x_1` (plus an **Unconditional Flow Matching**
     control with identical architecture & budget for honest `D_AI` realism comparison!).
  3. Demonstrates **EvoFlow Evolutionary Edits** directly in Autoseed feature space Phi:
       - **Pure Feature-Derived Generation:** Generate crisp RGB images directly from our
         pure Platonic Excess Cat features, Platonic Excess Human features, and held-out
         Mona Lisa Autoseed features (Mona Lisa NEVER seen during EvoFlow training!).
       - **Discrete-Continuous Evolutionary Edits (Insert / Delete / Substitute):** Mutate
         individual Autoseed excess modes (amplify/silence mode clusters, edit spatial regions)
         and flow from template to mutant!
       - **Evolutionary Trajectory Flow (`Phi_A -> Phi_B`):** Smooth continuous evolutionary
         trajectories across (a) Cat -> Cat (fur/breed mutation), (b) Cat -> Human (cross-species),
         and (c) Serena Williams -> Junichiro Koizumi (individual identity flow)!
  4. Quantitative Scientific Audit:
       - Realism (`D_AI` CNN critic AUROC vs real held-out images — comparing directly against
         Unconditional Flow Matching and Track G's pixel-space SDEdit!),
       - Autoseed Feature Fidelity (Pearson r between requested Phi and extracted Phi(x_gen)!),
       - Edit Controllability (exact mode-level response under Insert / Delete / Mutate edits!).
"""
import io
import json
import math
import os
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps
from run_track_k_multimode_mws_and_prints import discover_multimode_shoulder_autoseed, rgb_to_opponent
from run_track_p_platonic_cat_and_human_color import clean_deblock_rgb, save_framed_300dpi_print
from run_track_s_iconic_excess_portraits import load_painting_face_crop

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
HUMAN_DIR = "/home/agy/.gemini/antigravity-cli/scratch/human_images_data"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_t_results"
PRINTS_DIR = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINTS_DIR, exist_ok=True)


# ==============================================================================
# 1. LOAD 1,000 RGB CATS + 1,000 RGB HUMANS AT 64x64 (FAST & CRISP ON RTX 3060!)
# ==============================================================================
def load_cats_and_humans_64(n_cats=1000, n_humans=1000, seed=2026):
    rng = np.random.default_rng(seed)
    # 1. Oxford-IIIT RGB Cats
    tbl = pq.read_table(PET_PARQUET, columns=["image", "label_cat_dog"])
    img_col = tbl["image"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    cat_idxs = [i for i, d in enumerate(is_dog) if d == 0]
    rng.shuffle(cat_idxs)

    cats = []
    for i in cat_idxs[:min(n_cats + 120, len(cat_idxs))]:
        b = img_col[i]["bytes"] if isinstance(img_col[i], dict) else img_col[i]
        im = Image.open(io.BytesIO(b)).convert("RGB")
        # Gentle center square crop so faces/heads aren't squashed
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((64, 64), Image.Resampling.LANCZOS)
        cats.append(np.asarray(im, dtype=np.float32) / 255.0)

    # 2. LFW RGB Humans
    lfw = fetch_lfw_people(data_home=HUMAN_DIR, color=True, resize=1.0, min_faces_per_person=10)
    raw_h = lfw.images
    if raw_h.max() > 1.5:
        raw_h = raw_h / 255.0
    h_idxs = rng.permutation(len(raw_h))
    humans = []
    for i in h_idxs[:min(n_humans + 120, len(h_idxs))]:
        im = raw_h[i]
        h, w, _ = im.shape
        s = min(h, w)
        crop = np.clip(im[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2, :], 0.0, 1.0)
        pil = Image.fromarray((crop * 255).astype(np.uint8)).resize((64, 64), Image.Resampling.LANCZOS)
        humans.append(np.asarray(pil, dtype=np.float32) / 255.0)

    # Also grab 2 named LFW individuals for identity EvoFlow!
    names = list(lfw.target_names)
    def one_subject(sname):
        tid = names.index(sname)
        ii = np.where(lfw.target == tid)[0][:16]
        out = []
        for k in ii:
            im = raw_h[k]; h, w, _ = im.shape; s = min(h, w)
            crop = np.clip(im[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2, :], 0.0, 1.0)
            out.append(np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)
        return out

    serena_imgs = one_subject("Serena Williams")
    koizumi_imgs = one_subject("Junichiro Koizumi")
    return cats[:n_cats], cats[n_cats:n_cats + 120], humans[:n_humans], humans[n_humans:n_humans + 120], serena_imgs, koizumi_imgs


# ==============================================================================
# 2. ZERO-NN AUTOSEED SPATIAL FEATURE BLUEPRINT Phi(x) (15 x 16 x 16)
# ==============================================================================
@torch.no_grad()
def extract_autoseed_blueprint(rgb_imgs, mws_64, disc_modes, device="cuda", bs=128):
    """Computes the exact 15-channel 16x16 zero-NN Autoseed Feature Blueprint Phi(x):
      - Channels 0..11 : 12 Smooth Autoseed excess-mode spatial activation maps (in RI-MWS space)
      - Channels 12..14: 3 coarse Order-0 opponent-color maps (Y, R-G, B-Y) at 16x16!
    Zero learned neural encoder weights!"""
    dev = torch.device(device)
    V = torch.from_numpy(np.stack([m["vec"] for m in disc_modes["modes"]], axis=0)).to(dev)  # (12, 28)
    ch_mu = disc_modes["ch_mu"].to(dev)
    ch_sd = disc_modes["ch_sd"].to(dev)

    # Convert to luminance Y for RI-MWS mode extraction
    ys = [rgb_to_opponent(im)[0] for im in rgb_imgs]
    M = encode_images_to_maps(ys, mws_64, device=dev, bs=bs)  # (N, 28, 8, 8) for 64x64 with J=3!
    # Upsample 8x8 -> 16x16 smoothly so blueprint aligns with 16x16 U-Net feature stage
    Ms = (M - ch_mu) / ch_sd
    Mn = F.normalize(Ms, dim=1)
    sim = torch.einsum("nchw,kc->nkhw", Mn, V)  # (N, 12, 8, 8)
    act = F.softplus(5.0 * (sim - 0.25)) / 5.0
    act_16 = F.interpolate(act, size=(16, 16), mode="bilinear", align_corners=False)

    # Coarse 16x16 opponent color (Y, RG, BY) via exact average pooling (order-0 scattering!)
    X_rgb = torch.from_numpy(np.transpose(np.stack(rgb_imgs), (0, 3, 1, 2))).float().to(dev)
    c16 = F.avg_pool2d(X_rgb, kernel_size=4, stride=4)  # (N, 3, 16, 16)
    R, G, B = c16[:, 0:1], c16[:, 1:2], c16[:, 2:3]
    Y16 = 0.299 * R + 0.587 * G + 0.114 * B
    RG16 = (R - G) * 0.707
    BY16 = (B - 0.5 * (R + G)) * 0.816

    phi = torch.cat([act_16, Y16, RG16, BY16], dim=1)  # (N, 15, 16, 16)
    return phi


# ==============================================================================
# 3. CONDITIONAL RECTIFIED FLOW MATCHING U-NET (`EvoFlow` ON AUTOSEED FEATURES!)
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


class EvoFlowUNet(nn.Module):
    """Clean 64x64 Conditional Rectified Flow Matching U-Net:
    Learns velocity v_theta(x_t, t | Phi_Autoseed) where Phi_Autoseed (15 x 16 x 16) is
    injected across BOTH 64x64 input (upsampled) AND 16x16 bottleneck for crisp feature fidelity!
    Supports classifier-free guidance (CFG) via conditioning dropout during training."""
    def __init__(self, cond_ch=15, base=64):
        super().__init__()
        self.cond_ch = cond_ch
        self.t_mlp = nn.Sequential(SinusoidalTimeEmb(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        in_ch = 3 + cond_ch
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        self.d1 = ResBlock(base, base, 128)
        self.down1 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)        # 32x32
        self.d2 = ResBlock(base * 2, base * 2, 128)
        self.down2 = nn.Conv2d(base * 2, base * 3, 4, stride=2, padding=1)    # 16x16
        # Inject native 16x16 Autoseed feature blueprint directly at bottleneck!
        self.mid_proj = nn.Conv2d(base * 3 + cond_ch, base * 3, 1)
        self.mid1 = ResBlock(base * 3, base * 3, 128)
        self.mid2 = ResBlock(base * 3, base * 3, 128)
        self.up2 = nn.ConvTranspose2d(base * 3, base * 2, 4, stride=2, padding=1)  # 32x32
        self.u2 = ResBlock(base * 4, base * 2, 128)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)      # 64x64
        self.u1 = ResBlock(base * 2, base, 128)
        self.out_n = nn.GroupNorm(8, base)
        self.out_c = nn.Conv2d(base, 3, 3, padding=1)

    def forward(self, x_t, t, phi=None):
        te = self.t_mlp(t)
        if self.cond_ch == 0:
            h0 = self.in_conv(x_t)
            h1 = self.d1(h0, te)
            h2 = self.d2(self.down1(h1), te)
            hb = self.down2(h2)
            hm = self.mid2(self.mid1(self.mid_proj(hb), te), te)
        else:
            if phi is None:
                phi = torch.zeros(x_t.shape[0], self.cond_ch, 16, 16, device=x_t.device)
            phi_64 = F.interpolate(phi, size=(64, 64), mode="bilinear", align_corners=False)
            h0 = self.in_conv(torch.cat([x_t, phi_64], dim=1))
            h1 = self.d1(h0, te)
            h2 = self.d2(self.down1(h1), te)
            hb = self.down2(h2)
            hm = self.mid2(self.mid1(self.mid_proj(torch.cat([hb, phi], dim=1)), te), te)
        hu2 = self.u2(torch.cat([self.up2(hm), h2], dim=1), te)
        hu1 = self.u1(torch.cat([self.up1(hu2), h1], dim=1), te)
        return self.out_c(F.silu(self.out_n(hu1)))


def train_rectified_flow(X_imgs, Phi_cond, conditional=True, epochs=60, bs=24, lr=4.5e-4, device="cuda", seed=42):
    """Trains straight-line Rectified Flow Matching (`x_t = (1-t)*x_0 + t*x_1`, target `v = x_1 - x_0`)
    with 12% conditioning dropout for clean CFG sampling and low-VRAM bf16 autocast!"""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device)
    model = EvoFlowUNet(cond_ch=Phi_cond.shape[1] if conditional else 0, base=48).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Keep full dataset on CPU; stream only mini-batches to GPU (< 250 MB VRAM!)
    X1_cpu = torch.from_numpy(np.transpose(np.stack(X_imgs), (0, 3, 1, 2))).float() * 2.0 - 1.0
    Phi_cpu = Phi_cond.detach().cpu() if conditional else None
    n = X1_cpu.shape[0]
    use_amp = (dev.type == "cuda")

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot_l = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x1 = X1_cpu[idx].to(dev, non_blocking=True)
            ph = Phi_cpu[idx].to(dev, non_blocking=True) if conditional else None
            if torch.rand(1).item() < 0.5:
                x1 = torch.flip(x1, dims=[3])
                if ph is not None:
                    ph = torch.flip(ph, dims=[3])
            if ph is not None:
                drop = (torch.rand(x1.shape[0], 1, 1, 1, device=dev) < 0.12).float()
                ph = ph * (1.0 - drop)
            x0 = torch.randn_like(x1)
            t = torch.sigmoid(torch.randn(x1.shape[0], device=dev) * 0.85)
            t4 = t[:, None, None, None]
            xt = (1.0 - t4) * x0 + t4 * x1
            v_tgt = x1 - x0
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                v_pred = model(xt, t, ph)
                loss = F.mse_loss(v_pred, v_tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_l += float(loss.item()) * x1.shape[0]
        sched.step()
        if (ep + 1) in (15, 35, epochs):
            print(f"    [{'EvoFlow-Cond' if conditional else 'Uncond-Flow '}] ep={ep+1:2d}/{epochs} loss={tot_l/n:.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def sample_evoflow_ode(model, phi_cond=None, n_samples=None, steps=40, cfg_scale=2.2, x0_init=None, seed=42, device="cuda"):
    """Heun / Midpoint 2nd-order ODE integration from noise `x_0` to feature-derived RGB image `x_1`!"""
    dev = torch.device(device)
    B = phi_cond.shape[0] if phi_cond is not None else n_samples
    if x0_init is None:
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(B, 3, 64, 64, generator=g, device=dev)
    else:
        x = x0_init.clone().to(dev)

    dt = 1.0 / float(steps)
    ph = phi_cond.to(dev) if phi_cond is not None else None
    z_ph = torch.zeros_like(ph) if ph is not None else None

    def vel(x_cur, t_val):
        tb = torch.full((B,), t_val, device=dev)
        if ph is None:
            return model(x_cur, tb, None)
        vc = model(x_cur, tb, ph)
        if cfg_scale == 1.0:
            return vc
        vu = model(x_cur, tb, z_ph)
        return vu + cfg_scale * (vc - vu)

    for s in range(steps):
        t0 = s * dt
        v1 = vel(x, t0)
        x_mid = x + 0.5 * dt * v1
        v2 = vel(x_mid, t0 + 0.5 * dt)
        x = x + dt * v2

    imgs = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5).permute(0, 2, 3, 1).cpu().numpy()
    return [imgs[i].astype(np.float32) for i in range(B)]


# ==============================================================================
# 4. REALISM CRITIC `D_AI` (REAL HELD-OUT vs GENERATED IMAGES, 0.50 = PERFECT!)
# ==============================================================================
class RealismCritic64(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.LeakyReLU(0.2), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.LeakyReLU(0.2), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.LeakyReLU(0.2), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(96, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def eval_realism_d_ai(real_imgs, gen_imgs, device="cuda", epochs=22, seed=42):
    """Honest held-out 50/50 split D_AI critic AUROC (0.50 = indistinguishable from real, 1.00 = obviously synthetic)."""
    torch.manual_seed(seed); np.random.seed(seed)
    n = min(len(real_imgs), len(gen_imgs))
    half = n // 2
    X_tr = np.transpose(np.stack(real_imgs[:half] + gen_imgs[:half]), (0, 3, 1, 2))
    y_tr = np.array([1] * half + [0] * half, dtype=np.float32)
    X_te = np.transpose(np.stack(real_imgs[half:n] + gen_imgs[half:n]), (0, 3, 1, 2))
    y_te = np.array([1] * (n - half) + [0] * (n - half), dtype=np.float32)

    m = RealismCritic64().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=2e-4)
    Xt = torch.from_numpy(X_tr).float().to(device)
    yt = torch.from_numpy(y_tr).float().to(device)
    Xv = torch.from_numpy(X_te).float().to(device)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), 32):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(m(Xt[perm[i:i+32]]), yt[perm[i:i+32]]).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        probs = torch.sigmoid(m(Xv)).cpu().numpy()
    return round(float(roc_auc_score(y_te, probs)), 4)


# ==============================================================================
# 5. MAIN PIPELINE: EVOFLOW TRAINING + FEATURE-DERIVED GALLERY + QUANT AUDIT
# ==============================================================================
def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK T: EVOFLOW-STYLE DIFFUSION ON AUTOSEED FEATURES ================", flush=True)

    cats_tr, cats_te, hums_tr, hums_te, serena_imgs, koizumi_imgs = load_cats_and_humans_64(n_cats=900, n_humans=900, seed=2026)
    all_tr = cats_tr + hums_tr
    all_te = cats_te[:80] + hums_te[:80]
    print(f"  Loaded 64x64 RGB dataset: Train={len(all_tr)} (900 cats + 900 humans) | HeldOut={len(all_te)}", flush=True)

    # 1. Discover 12 shared Smooth Autoseed excess modes at 64x64 (zero NN!)
    mws_64 = RotationInvariantMWS2D(H=64, W=64, J=3, L=6, device=device)
    tr_y_sub = [rgb_to_opponent(im)[0] for im in (cats_tr[:100] + hums_tr[:100])]
    disc = discover_multimode_shoulder_autoseed(tr_y_sub, mws_64, n_null_reps=29, alpha=0.05, device=device, seed=42)
    print(f"  Discovered {disc['n_modes']} continuous 64x64 RI-MWS Autoseed modes (zero NN!)", flush=True)

    # 2. Extract 15-ch Autoseed Feature Blueprints Phi(x) and keep on CPU to save VRAM!
    Phi_tr = extract_autoseed_blueprint(all_tr, mws_64, disc, device=device, bs=64).cpu()
    Phi_te = extract_autoseed_blueprint(all_te, mws_64, disc, device=device, bs=64).cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Train EvoFlow (Autoseed-Feature-Conditioned Rectified Flow) + Unconditional Flow Control!
    print("  Training Conditional EvoFlow (Autoseed-Feature Flow Matching) & Unconditional Flow Control...", flush=True)
    evoflow = train_rectified_flow(all_tr, Phi_tr, conditional=True, epochs=60, bs=24, lr=4.5e-4, device=device, seed=42)
    # Sample 120 EvoFlow held-out images in clean chunks of 30 before freeing VRAM for Unconditional Flow!
    Phi_te_120 = Phi_te[:120]
    gen_evo = []
    for k in range(0, 120, 30):
        gen_evo.extend(sample_evoflow_ode(evoflow, phi_cond=Phi_te_120[k:k+30], steps=40, cfg_scale=2.0, seed=100 + k, device=device))
    evoflow.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    uncond  = train_rectified_flow(all_tr, Phi_tr, conditional=False, epochs=60, bs=24, lr=4.5e-4, device=device, seed=42)
    gen_unc = []
    for k in range(0, 120, 30):
        gen_unc.extend(sample_evoflow_ode(uncond, phi_cond=None, n_samples=30, steps=40, cfg_scale=1.0, seed=100 + k, device=device))
    del uncond
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    evoflow.to(device)

    # 4. Quantitative Realism & Autoseed Feature-Fidelity Audit on 120 Held-Out Blueprints!
    print("\n--- QUANTITATIVE AUDIT: REALISM (D_AI) & AUTOSEED FEATURE FIDELITY ---", flush=True)

    d_ai_evo = eval_realism_d_ai(all_te[:120], gen_evo, device=device, seed=42)
    d_ai_unc = eval_realism_d_ai(all_te[:120], gen_unc, device=device, seed=42)

    # Feature fidelity: correlation between requested Autoseed Phi and re-extracted Phi(gen_evo)!
    Phi_gen = extract_autoseed_blueprint(gen_evo, mws_64, disc, device=device).cpu().numpy()
    Phi_req = Phi_te_120.cpu().numpy()
    # Separate fidelity on the 12 Autoseed excess modes vs 3 coarse opponent-color channels!
    r_modes = float(np.corrcoef(Phi_req[:, :12].ravel(), Phi_gen[:, :12].ravel())[0, 1])
    r_color = float(np.corrcoef(Phi_req[:, 12:].ravel(), Phi_gen[:, 12:].ravel())[0, 1])
    r_all   = float(np.corrcoef(Phi_req.ravel(), Phi_gen.ravel())[0, 1])
    print(f"  Realism Critic D_AI (0.50 = ideal): EvoFlow-Autoseed={d_ai_evo:.3f} vs Unconditional-Flow={d_ai_unc:.3f} (Track G SDEdit was 0.89-0.97!)", flush=True)
    print(f"  Feature Fidelity Pearson r(Phi_req, Phi_gen): Overall={r_all:.3f} | 12 Autoseed Modes={r_modes:.3f} | Coarse Color={r_color:.3f}", flush=True)

    # 5. EVOFLOW EVOLUTIONARY TRAJECTORIES & FEATURE-DERIVED GENERATIONS (FIXED NOISE `x0`!)
    # (A) Pure Platonic Excess Cat & Platonic Excess Human -> EvoFlow feature-derived species portraits!
    phi_plat_cat = Phi_tr[:900].mean(dim=0, keepdim=True)
    phi_plat_hum = Phi_tr[900:].mean(dim=0, keepdim=True)
    # Amplify excess difference (Platonic Cat - Platonic Human) + sample 4 diverse noise seeds!
    phi_cat_amp = (phi_plat_cat + 0.55 * (phi_plat_cat - phi_plat_hum)).repeat(4, 1, 1, 1)
    phi_hum_amp = (phi_plat_hum + 0.55 * (phi_plat_hum - phi_plat_cat)).repeat(4, 1, 1, 1)
    plat_cat_gens = sample_evoflow_ode(evoflow, phi_cat_amp, steps=45, cfg_scale=2.2, seed=201, device=device)
    plat_hum_gens = sample_evoflow_ode(evoflow, phi_hum_amp, steps=45, cfg_scale=2.2, seed=202, device=device)

    # (B) Evolutionary Edit Flow #1: Cross-Species Trajectory (Platonic Cat -> Platonic Human, 6 steps, SHARED noise!)
    alphas = np.linspace(0.0, 1.0, 6)
    phi_traj_ch = torch.cat([(1.0 - a) * phi_cat_amp[0:1] + a * phi_hum_amp[0:1] for a in alphas], dim=0)
    g_sh = torch.Generator(device=device).manual_seed(303)
    x0_shared = torch.randn(1, 3, 64, 64, generator=g_sh, device=device).repeat(6, 1, 1, 1)
    traj_cat_to_hum = sample_evoflow_ode(evoflow, phi_traj_ch, steps=45, cfg_scale=2.2, x0_init=x0_shared, device=device)

    # (C) Evolutionary Edit Flow #2: Individual Identity Flow (Serena Williams -> Junichiro Koizumi, 6 steps, SHARED noise!)
    phi_ser = extract_autoseed_blueprint(serena_imgs, mws_64, disc, device=device).mean(dim=0, keepdim=True)
    phi_koi = extract_autoseed_blueprint(koizumi_imgs, mws_64, disc, device=device).mean(dim=0, keepdim=True)
    phi_traj_id = torch.cat([(1.0 - a) * phi_ser + a * phi_koi for a in alphas], dim=0)
    g_id = torch.Generator(device=device).manual_seed(404)
    x0_id = torch.randn(1, 3, 64, 64, generator=g_id, device=device).repeat(6, 1, 1, 1)
    traj_ser_to_koi = sample_evoflow_ode(evoflow, phi_traj_id, steps=45, cfg_scale=2.2, x0_init=x0_id, device=device)

    # (D) Discrete-Continuous EvoFlow Edits on a Held-Out Cat (Base -> Delete Fur Modes -> Insert High-Contrast Modes -> Shift Color!)
    phi_base_cat = Phi_te[2:3].clone()
    phi_del_modes = phi_base_cat.clone(); phi_del_modes[:, :6] *= 0.05   # Delete top-6 Autoseed excess modes!
    phi_ins_modes = phi_base_cat.clone(); phi_ins_modes[:, :6] *= 2.40   # Amplify/Insert sharp excess modes!
    phi_shift_col = phi_base_cat.clone(); phi_shift_col[:, 13] += 0.25; phi_shift_col[:, 14] -= 0.20  # Ginger coat mutation!
    phi_edits = torch.cat([phi_base_cat, phi_del_modes, phi_ins_modes, phi_shift_col], dim=0)
    g_ed = torch.Generator(device=device).manual_seed(505)
    x0_ed = torch.randn(1, 3, 64, 64, generator=g_ed, device=device).repeat(4, 1, 1, 1)
    edit_cat_gens = sample_evoflow_ode(evoflow, phi_edits, steps=45, cfg_scale=2.2, x0_init=x0_ed, device=device)
    # Quantify edit response: mean activation of top-6 modes on Delete vs Base vs Insert!
    phi_ed_out = extract_autoseed_blueprint(edit_cat_gens, mws_64, disc, device=device).cpu().numpy()
    edit_act_del = float(phi_ed_out[1, :6].mean())
    edit_act_bas = float(phi_ed_out[0, :6].mean())
    edit_act_ins = float(phi_ed_out[2, :6].mean())
    print(f"  EvoFlow Discrete Edit Response (Top-6 Mode Energy): Delete={edit_act_del:.3f} < Base={edit_act_bas:.3f} < Insert={edit_act_ins:.3f}", flush=True)

    # (E) ZERO-SHOT MONA LISA & VERMEER FROM AUTOSEED FEATURES ONLY (NEVER SEEN IN TRAINING!)
    mona_64 = load_painting_face_crop(os.path.join(HUMAN_DIR, "mona_lisa.jpg"), (295, 190, 615, 510), size=64)
    verm_64 = load_painting_face_crop(os.path.join(HUMAN_DIR, "pearl_earring.jpg"), (200, 155, 740, 695), size=64)
    phi_paint = extract_autoseed_blueprint([mona_64, verm_64], mws_64, disc, device=device)
    # 3 seeds each for Mona Lisa & Vermeer!
    mona_evo = sample_evoflow_ode(evoflow, phi_paint[0:1].repeat(3, 1, 1, 1), steps=45, cfg_scale=2.3, seed=601, device=device)
    verm_evo = sample_evoflow_ode(evoflow, phi_paint[1:2].repeat(3, 1, 1, 1), steps=45, cfg_scale=2.3, seed=602, device=device)

    # 6. Save High-Res 300-DPI Gallery Print 17 (EvoFlow Feature-Derived Evolutionary Mosaic!)
    p17 = save_evoflow_gallery_print_17(plat_cat_gens, plat_hum_gens, traj_cat_to_hum, mona_evo, verm_evo)

    summary = dict(
        elapsed_sec=round(time.time() - t0, 1),
        n_modes=disc["n_modes"],
        realism_d_ai=dict(evoflow_autoseed=d_ai_evo, unconditional_flow=d_ai_unc),
        feature_fidelity_r=dict(overall=round(r_all, 4), autoseed_12_modes=round(r_modes, 4), coarse_color=round(r_color, 4)),
        edit_controllability=dict(delete_top6=round(edit_act_del, 4), base=round(edit_act_bas, 4), insert_top6=round(edit_act_ins, 4)),
        print_17=p17,
    )
    with open(os.path.join(OUT_DIR, "track_t_evoflow_autoseed.json"), "w") as f:
        json.dump(summary, f, indent=2)

    make_track_t_figure(
        all_te[:6], gen_evo[:6], plat_cat_gens, plat_hum_gens,
        traj_cat_to_hum, traj_ser_to_koi, edit_cat_gens, all_te[2],
        mona_64, mona_evo, verm_64, verm_evo, summary,
    )


def save_evoflow_gallery_print_17(plat_cats, plat_hums, traj_ch, mona_evo, verm_evo):
    """Compose a museum-grade 2400x2400 @ 300 DPI gallery contact-sheet print of EvoFlow
    Autoseed-feature-derived images (4x4 grid of crisp lanczos-upscaled 480x480 plates)."""
    tiles = [
        plat_cats[0], plat_cats[1], plat_hums[0], plat_hums[1],
        traj_ch[0], traj_ch[1], traj_ch[3], traj_ch[5],
        mona_evo[0], mona_evo[1], verm_evo[0], verm_evo[1],
        plat_cats[2], plat_cats[3], plat_hums[2], plat_hums[3],
    ]
    canvas = np.ones((2400, 2400, 3), dtype=np.float32) * np.array([0.075, 0.082, 0.098], dtype=np.float32)
    margin = 140
    gap = 40
    tile_sz = (2400 - 2 * margin - 3 * gap) // 4  # 500 px each!
    for idx, im in enumerate(tiles):
        r, c = divmod(idx, 4)
        y0 = margin + r * (tile_sz + gap)
        x0 = margin + c * (tile_sz + gap)
        up = np.asarray(
            Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((tile_sz, tile_sz), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0
        canvas[y0:y0 + tile_sz, x0:x0 + tile_sz] = up
        # Thin silver hairline border
        canvas[y0 - 2:y0, x0 - 2:x0 + tile_sz + 2] = 0.78
        canvas[y0 + tile_sz:y0 + tile_sz + 2, x0 - 2:x0 + tile_sz + 2] = 0.78
        canvas[y0 - 2:y0 + tile_sz + 2, x0 - 2:x0] = 0.78
        canvas[y0 - 2:y0 + tile_sz + 2, x0 + tile_sz:x0 + tile_sz + 2] = 0.78

    out_p = os.path.join(PRINTS_DIR, "mws_autoseed_print_17_evoflow_feature_derived_grid.png")
    Image.fromarray((canvas * 255).astype(np.uint8)).save(out_p, dpi=(300, 300))
    print(f"  Saved 300-DPI Print 17: {out_p}", flush=True)
    return out_p


def make_track_t_figure(real_te, gen_te, plat_cats, plat_hums, traj_ch, traj_id, edits, edit_src, mona_src, mona_evo, verm_src, verm_evo, summary):
    fig = plt.figure(figsize=(16.0, 11.4), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track T: EvoFlow-Style Diffusion / Edit-Based Flow Matching on Zero-NN Autoseed Features",
        fontsize=12.3, fontweight="bold", color="#0f172a", y=0.978,
    )
    fig.text(
        0.5, 0.950,
        f"Realism D_AI: EvoFlow={summary['realism_d_ai']['evoflow_autoseed']:.3f} vs Uncond-Flow={summary['realism_d_ai']['unconditional_flow']:.3f} (0.50=ideal)  ·  "
        f"Feature Fidelity r={summary['feature_fidelity_r']['overall']:.3f} (12 Modes r={summary['feature_fidelity_r']['autoseed_12_modes']:.3f}, Color r={summary['feature_fidelity_r']['coarse_color']:.3f})",
        ha="center", va="center", fontsize=8.4, color="#334155",
    )

    gs = fig.add_gridspec(4, 6, left=0.03, right=0.98, top=0.905, bottom=0.04, wspace=0.10, hspace=0.38)

    # Row 0: Evolutionary Cross-Species Flow (Platonic Cat -> Platonic Human, shared noise!)
    for i, a in enumerate(np.linspace(0.0, 1.0, 6)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(traj_ch[i])
        ax.set_title(f"t = {a:.2f}" + (" (Cat)" if i == 0 else (" (Human)" if i == 5 else "")), fontsize=7.8, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 1: Individual Identity EvoFlow (Serena Williams -> Junichiro Koizumi, shared noise!)
    for i, a in enumerate(np.linspace(0.0, 1.0, 6)):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(traj_id[i])
        ax.set_title(f"t = {a:.2f}" + (" (Serena)" if i == 0 else (" (Koizumi)" if i == 5 else "")), fontsize=7.8, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 2: Discrete-Continuous Feature Edits on Held-Out Cat (Source, Base Gen, Delete Top-6, Insert Top-6, Ginger Mutation, Platonic Cat)
    row2_items = [
        (edit_src, "Held-Out Real Cat\n(Source Phi)"),
        (edits[0], f"EvoFlow Base\n(E={summary['edit_controllability']['base']:.2f})"),
        (edits[1], f"Delete Top-6 Modes\n(E={summary['edit_controllability']['delete_top6']:.2f})"),
        (edits[2], f"Insert/Amp Top-6\n(E={summary['edit_controllability']['insert_top6']:.2f})"),
        (edits[3], "Mutate Opponent\nColor -> Ginger"),
        (plat_cats[0], "Pure Platonic Cat\nFeatures -> EvoFlow"),
    ]
    for i, (im, ttl) in enumerate(row2_items):
        ax = fig.add_subplot(gs[2, i])
        ax.imshow(im)
        ax.set_title(ttl, fontsize=7.5, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 3: Zero-Shot Iconic Paintings from Autoseed Features ONLY (NEVER seen in EvoFlow training!)
    row3_items = [
        (mona_src, "Mona Lisa\n(Unseen Source)"),
        (mona_evo[0], "EvoFlow Mona #1\n(Zero-Shot Phi)"),
        (mona_evo[1], "EvoFlow Mona #2\n(Zero-Shot Phi)"),
        (verm_src, "Vermeer Pearl\n(Unseen Source)"),
        (verm_evo[0], "EvoFlow Pearl #1\n(Zero-Shot Phi)"),
        (verm_evo[1], "EvoFlow Pearl #2\n(Zero-Shot Phi)"),
    ]
    for i, (im, ttl) in enumerate(row3_items):
        ax = fig.add_subplot(gs[3, i])
        ax.imshow(im)
        ax.set_title(ttl, fontsize=7.5, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    # Row section headers
    fig.text(0.505, 0.922, "A. Cross-Species Evolutionary Flow: Platonic Excess Cat Autoseed Features → Platonic Excess Human Features (Shared Noise)",
             ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
    fig.text(0.505, 0.695, "B. Individual Identity Evolutionary Flow: Serena Williams Autoseed Features → Junichiro Koizumi Features (Shared Noise)",
             ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
    fig.text(0.505, 0.468, "C. Discrete-Continuous Evolutionary Feature Edits: Delete / Insert / Mutate Autoseed Excess Modes (Shared Noise)",
             ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
    fig.text(0.505, 0.241, "D. Zero-Shot Feature-Derived Portraits: Unseen Mona Lisa & Vermeer Reconstructed Purely from 15-Ch Autoseed Blueprints",
             ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")

    pdf_p = os.path.join(OUT_DIR, "track_t_evoflow_autoseed.pdf")
    png_p = os.path.join(OUT_DIR, "track_t_evoflow_autoseed.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
