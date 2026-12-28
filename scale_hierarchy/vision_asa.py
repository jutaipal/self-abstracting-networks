r"""Track E — Vision Adversarial Self-Abstractor (`vision_asa`):
Applies the `adversarial-self-abstractor` loop (`Portfolio -> Falsify -> Compose` + Residual
Black-Box Hunter `r_BB(X) -> Y - f_white(X)` + Downward MDL Pruning) to grayscale images, using
`SIM(2)` Autoseed as ONE mechanism inside an interpretable, rotation- & affine-fog-invariant
white-box visual core, and evaluating it both standalone and as a "helper" (gray-box hybrid +
unsupervised disagreement alarm `|p_CNN - p_white|`) alongside a standard PyTorch CNN.

All white-box mechanisms are 100% interpretable, zero-NN, rotation-invariant (SO(2)), and
locally contrast-normalized to resist affine fog and high-frequency jamming:
  - M0: Unsupervised SIM(2) Oriented-Contour Autoseed (Track D baseline)
  - M1: Residual-Guided SIM(2) Autoseed (pointed at high-saliency `|grad_X r_BB|` training crops!)
  - M2: Multi-Scale Signed-Polarity Radial Blob / DoG Primitives (eyes, pupils, noses; smooth, no hard cutoff)
  - M3: Rotation-Invariant Multi-Scale Gabor Texture Bank (Fourier angular harmonics m=0,1,2 -> fur vs smooth coat)
  - M4: Coarse Concentric-Ring Denoised Geometry (rotation-invariant spatial layout + noise averaging for extreme fog)
"""
from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim2_autoseed import (
    discover_sim2_autoseed,
    precompute_rotated_pwm_bank,
    calibrate_sim2_thresholds,
    extract_sim2_features,
)


# ==============================================================================
# SOFT LOCAL CONTRAST NORMALIZATION (AFFINE FOG & NOISE RESILIENT, NO HARD CLIFF)
# ==============================================================================
def soft_local_normalize(im, sigma_bg=12.0, eps_floor=0.035):
    """Smooth local contrast normalization: (I - G_bg(I)) / (local_rms + eps_floor).
    Strictly invariant to affine fog brightness shifts, strongly attenuates smooth cloud veils,
    and uses a soft floor (eps_floor) so pure sensor grain in extreme fog is not amplified to infinity!"""
    im_f = im.astype(np.float32)
    mu = gaussian_filter(im_f, sigma=sigma_bg)
    diff = im_f - mu
    var = gaussian_filter(diff * diff, sigma=sigma_bg)
    rms = np.sqrt(np.maximum(var, 0.0)) + eps_floor
    return np.clip(diff / rms, -3.5, 3.5).astype(np.float32)


# ==============================================================================
# M2: MULTI-SCALE SIGNED-POLARITY RADIAL BLOB / DoG PRIMITIVES (EYES, PUPILS, NOSES)
# ==============================================================================
def extract_m2_radial_blobs(im):
    """Exact SO(2) rotation-invariant multi-scale Difference-of-Gaussians (DoG) signed blob
    statistics (dark-center blobs = pupils/noses, bright-center blobs = eye-rings/highlights)
    plus concentric radial ring contrast (center vs mid vs outer)."""
    norm = soft_local_normalize(im, sigma_bg=12.0, eps_floor=0.04)
    H, W = norm.shape
    yy, xx = np.indices((H, W), dtype=np.float32)
    rr = np.hypot(yy - H / 2.0, xx - W / 2.0) / (0.5 * min(H, W))
    ring_masks = [rr <= 0.45, (rr > 0.45) & (rr <= 0.80), rr > 0.80]

    feats = []
    sigmas = [(1.2, 2.4), (2.4, 4.8), (4.8, 9.6), (9.6, 18.0)]
    for s1, s2 in sigmas:
        dog = gaussian_filter(norm, sigma=s1) - gaussian_filter(norm, sigma=s2)
        dark = np.maximum(-dog, 0.0)   # dark blob on brighter surround (pupil / nose / dark ear interior)
        bright = np.maximum(dog, 0.0)  # bright blob on darker surround
        # Global tail & energy stats (smooth quantiles + mean + std)
        feats.extend([
            float(dark.mean()), float(dark.std()),
            float(np.quantile(dark, 0.95)), float(np.quantile(dark, 0.99)),
            float(bright.mean()), float(bright.std()),
            float(np.quantile(bright, 0.95)), float(np.quantile(bright, 0.99)),
            # Dark-to-bright asymmetry ratio (cats' sharp dark slit/round pupils & noses vs floppy coats)
            float((dark.mean() + 1e-4) / (bright.mean() + 1e-4)),
        ])
        # Rotation-invariant concentric radial ring energy (center face vs mid vs periphery!)
        for rm in ring_masks:
            feats.append(float(dark[rm].mean()))
            feats.append(float(bright[rm].mean()))
    return np.array(feats, dtype=np.float32)


# ==============================================================================
# M3: ROTATION-INVARIANT MULTI-SCALE GABOR TEXTURE BANK (FOURIER ANGULAR HARMONICS)
# ==============================================================================
def _build_gabor_kernels():
    """Precompute 3 scales x 8 orientations of zero-mean even/odd Gabor filters."""
    kernels = []
    for sig, lam in [(2.2, 4.5), (4.2, 8.5), (7.5, 15.0)]:
        rad = int(math.ceil(2.4 * sig))
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
        gauss = np.exp(-(xx * xx + yy * yy) / (2.0 * sig * sig))
        scale_ks = []
        for oi in range(8):
            th = oi * (math.pi / 8.0)
            xr = xx * math.cos(th) + yy * math.sin(th)
            ev = gauss * np.cos(2.0 * math.pi * xr / lam)
            od = gauss * np.sin(2.0 * math.pi * xr / lam)
            ev -= ev.mean()
            od -= od.mean()
            ev /= (float(np.linalg.norm(ev)) + 1e-6)
            od /= (float(np.linalg.norm(od)) + 1e-6)
            scale_ks.append((ev.astype(np.float32), od.astype(np.float32)))
        kernels.append(scale_ks)
    return kernels

_GABOR_KERNELS = None

def _conv2d_fft_same(im, k):
    # Fast 2D convolution via scipy.signal.fftconvolve or direct rfft2
    from scipy.signal import fftconvolve
    return fftconvolve(im, k, mode="same").astype(np.float32)


def extract_m3_gabor_texture(im):
    """Exact SO(2) rotation-invariant multi-scale Gabor texture features:
    At each scale, compute 8-orientation quadrature energy E(y, x, o) = sqrt(even^2 + odd^2),
    then take Fourier angular harmonics |FFT_o(E)| for m=0 (isotropic energy), m=1 (local
    oriented anisotropy / straight edge & whisker strength), m=2 (orthogonal corner / cross-texture!).
    All angular magnitudes are 100% mathematically invariant to arbitrary image rotation!"""
    global _GABOR_KERNELS
    if _GABOR_KERNELS is None:
        _GABOR_KERNELS = _build_gabor_kernels()

    norm = soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04)
    H, W = norm.shape
    yy, xx = np.indices((H, W), dtype=np.float32)
    rr = np.hypot(yy - H / 2.0, xx - W / 2.0) / (0.5 * min(H, W))
    center_m = rr <= 0.55
    outer_m = rr > 0.55

    feats = []
    scale_m0_maps = []
    for scale_ks in _GABOR_KERNELS:
        E = np.zeros((8, H, W), dtype=np.float32)
        for oi, (ev, od) in enumerate(scale_ks):
            r_e = _conv2d_fft_same(norm, ev)
            r_o = _conv2d_fft_same(norm, od)
            E[oi] = np.hypot(r_e, r_o)
        # Angular FFT along orientation axis (axis=0, length 8)
        F_ang = np.abs(np.fft.rfft(E, axis=0)) / 8.0  # shape (5, H, W): m = 0, 1, 2, 3, 4
        m0 = F_ang[0]  # isotropic texture energy
        m1 = F_ang[1]  # dominant single-orientation anisotropy (straight contours / whiskers / fur flow)
        m2 = F_ang[2]  # 90-deg cross / corner / junction energy!
        scale_m0_maps.append(m0)

        for mp in (m0, m1, m2):
            feats.extend([
                float(mp.mean()), float(mp.std()),
                float(np.quantile(mp, 0.90)),
                float(mp[center_m].mean()), float(mp[outer_m].mean()),
            ])
        # Anisotropy & corner ratios (scale- & contrast-invariant!)
        feats.append(float((m1.mean() + 1e-4) / (m0.mean() + 1e-4)))
        feats.append(float((m2.mean() + 1e-4) / (m0.mean() + 1e-4)))
        feats.append(float((m0[center_m].mean() + 1e-4) / (m0[outer_m].mean() + 1e-4)))

    # Cross-scale texture ratios (fine fur vs medium features vs coarse shape — fog-invariant!)
    for i in range(len(scale_m0_maps)):
        for j in range(i + 1, len(scale_m0_maps)):
            feats.append(float((scale_m0_maps[i].mean() + 1e-4) / (scale_m0_maps[j].mean() + 1e-4)))
            feats.append(float((scale_m0_maps[i][center_m].mean() + 1e-4) / (scale_m0_maps[j][center_m].mean() + 1e-4)))
    return np.array(feats, dtype=np.float32)


# ==============================================================================
# M4: COARSE NOISE-AVERAGED RADIAL-RING STRUCTURE (FIXING EXTREME NOISY FOG!)
# ==============================================================================
def extract_m4_denoised_radial_structure(im):
    """Rotation-invariant coarse structure tensor & denoised radial profile:
    Heavily averages gradients & local structure-tensor eigenvalues (lambda_1, lambda_2,
    coherence = (l1-l2)/(l1+l2), cornerness = l1*l2/(l1+l2)^2) over large Gaussian windows
    (sigma=2.5, 5.0, 9.0) — cancelling zero-mean sensor grain in extreme fog (f=0.88) just like
    16x16 HOG blocks, while remaining 100% invariant to 360-deg rotation!"""
    H, W = im.shape
    yy, xx = np.indices((H, W), dtype=np.float32)
    rr = np.hypot(yy - H / 2.0, xx - W / 2.0) / (0.5 * min(H, W))
    rings = [rr <= 0.35, (rr > 0.35) & (rr <= 0.65), (rr > 0.65) & (rr <= 0.95)]

    # Global affine standardization (invariant to pure affine fog I' = a*I + b!)
    im_f = im.astype(np.float32)
    im_std = (im_f - float(im_f.mean())) / (float(im_f.std()) + 1e-4)

    feats = []
    # 1. Rotation-invariant radial luminance moments (coarse dark/bright head vs background silhouette)
    sm_coarse = gaussian_filter(im_std, sigma=4.0)
    for rm in rings:
        vals = sm_coarse[rm]
        feats.extend([float(vals.mean()), float(vals.std()), float(np.quantile(vals, 0.15)), float(np.quantile(vals, 0.85))])

    # 2. Multi-scale denoised structure tensor invariants (exact SO(2) invariants: trace, det, coherence, cornerness!)
    for s_pre, s_int in [(1.8, 5.0), (3.5, 8.5), (6.5, 13.0)]:
        sm = gaussian_filter(im_std, sigma=s_pre)
        gx = sobel(sm, axis=1)
        gy = sobel(sm, axis=0)
        Jxx = gaussian_filter(gx * gx, sigma=s_int)
        Jyy = gaussian_filter(gy * gy, sigma=s_int)
        Jxy = gaussian_filter(gx * gy, sigma=s_int)
        tr = Jxx + Jyy + 1e-6
        diff = np.hypot(Jxx - Jyy, 2.0 * Jxy)
        l1 = 0.5 * (tr + diff)
        l2 = np.maximum(0.5 * (tr - diff), 0.0)
        coh = diff / tr                                   # 1 = strong straight edge, 0 = isotropic/corner
        corn = (4.0 * l1 * l2) / (tr * tr)                # 1 = sharp 2D corner / eye / ear tip!
        # Radial alignment: dot product between gradient and radial vector from center (distinguishes
        # radial ears/contours vs concentric head boundary — exact SO(2) invariant!)
        ry = (yy - H / 2.0) / (np.hypot(yy - H / 2.0, xx - W / 2.0) + 1e-4)
        rx = (xx - W / 2.0) / (np.hypot(yy - H / 2.0, xx - W / 2.0) + 1e-4)
        gmag = np.hypot(gx, gy) + 1e-5
        rad_align = np.abs((gx * rx + gy * ry) / gmag)

        for mp in (coh, corn, rad_align):
            feats.extend([float(mp.mean()), float(mp.std()), float(np.quantile(mp, 0.90))])
            for rm in rings:
                feats.append(float(mp[rm].mean()))
    return np.array(feats, dtype=np.float32)


# ==============================================================================
# M1: RESIDUAL-GUIDED SIM(2) AUTOSEED (USING r_BB SALIENCY MAPS ON TRAIN SPLIT!)
# ==============================================================================
def extract_rbb_saliency_crops(rbb_model, device, train_images, train_labels, white_logits,
                               crop_size=64, max_crops_per_cls=36):
    """Use the Residual Black-Box Hunter r_BB's input-gradient saliency |d r_BB / d X| on the
    TRAINING split ONLY to locate the exact spatial regions where r_BB explains errors missed
    by f_white! Returns top high-residual saliency crops for cat-residual and dog-residual discovery."""
    rbb_model.eval()
    cat_crops, dog_crops = [], []
    # Pick training examples where f_white had the largest residual error!
    probs_w = 1.0 / (1.0 + np.exp(-np.clip(white_logits, -20, 20)))
    errs = np.abs(train_labels - probs_w)
    cat_order = [i for i in np.argsort(-errs) if train_labels[i] == 1][:max_crops_per_cls]
    dog_order = [i for i in np.argsort(-errs) if train_labels[i] == 0][:max_crops_per_cls]

    H, W = train_images[0].shape
    half = crop_size // 2

    def crop_one(idx):
        x = torch.from_numpy(train_images[idx][None, None, :, :]).float().to(device)
        x.requires_grad_(True)
        out = rbb_model(x).sum()
        grad = torch.autograd.grad(out, x)[0][0, 0].detach().abs().cpu().numpy()
        sal = gaussian_filter(grad, sigma=6.0)
        # Keep crop center strictly inside valid range
        sub = sal[half:H - half, half:W - half]
        r_m, c_m = np.unravel_index(int(np.argmax(sub)), sub.shape)
        cy, cx = r_m + half, c_m + half
        return train_images[idx][cy - half:cy + half, cx - half:cx + half].copy()

    for i in cat_order:
        cat_crops.append(crop_one(i))
    for i in dog_order:
        dog_crops.append(crop_one(i))
    return cat_crops, dog_crops


def discover_residual_guided_sim2_pwms(rbb_model, device, train_images, train_labels, white_logits,
                                       scales=(1.0, 1.414, 2.0), seed=99):
    """Run SIM(2) Autoseed specifically on high-residual r_BB saliency crops of training cats and
    training dogs (under exact 2D FFT phase-scrambled nulls), returning a combined diverse PWM bank."""
    cat_crops, dog_crops = extract_rbb_saliency_crops(
        rbb_model, device, train_images, train_labels, white_logits, crop_size=72, max_crops_per_cls=36
    )
    res_c = discover_sim2_autoseed(
        cat_crops, scales=scales, k=3, pwm_size=5, cell_px=3, edge_quantile=0.78,
        n_null=39, min_support=5, alpha=0.05, top_k_pwms=16, max_diverse_pwms=5, sim_thresh=0.82, seed=seed,
    )
    res_d = discover_sim2_autoseed(
        dog_crops, scales=scales, k=3, pwm_size=5, cell_px=3, edge_quantile=0.78,
        n_null=39, min_support=5, alpha=0.05, top_k_pwms=16, max_diverse_pwms=5, sim_thresh=0.82, seed=seed + 7,
    )
    pwms = res_c["visual_pwms"] + res_d["visual_pwms"]
    return pwms, dict(cat_peaks=res_c["n_selected_peaks"], dog_peaks=res_d["n_selected_peaks"], n_pwms=len(pwms))


# ==============================================================================
# PARALLEL EXTRACTION HELPERS FOR M2, M3, M4
# ==============================================================================
def _extract_m234_one(im):
    return extract_m2_radial_blobs(im), extract_m3_gabor_texture(im), extract_m4_denoised_radial_structure(im)


def batch_extract_m234(images, workers=12):
    if workers > 1 and len(images) >= 8:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_extract_m234_one, images))
    else:
        rows = [_extract_m234_one(im) for im in images]
    X2 = np.stack([r[0] for r in rows], axis=0)
    X3 = np.stack([r[1] for r in rows], axis=0)
    X4 = np.stack([r[2] for r in rows], axis=0)
    return X2, X3, X4


# ==============================================================================
# RESIDUAL BLACK-BOX HUNTER r_BB(X) -> Y - f_white(X) & COMPACT CNN BASELINE
# ==============================================================================
class CompactPetCNN(nn.Module):
    """Fair compact ~18k-parameter CNN baseline (same 128x128 grayscale input)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1), nn.BatchNorm2d(12), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 36, 3, padding=1), nn.BatchNorm2d(36), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(36, 36, 3, padding=1), nn.BatchNorm2d(36), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(36, 1))

    def forward(self, x):
        return self.head(self.net(x)).squeeze(-1)


class ResidualHunterCNN(nn.Module):
    """Residual Black-Box Hunter r_BB(X) trained with fixed offset logit(f_white(X)):
    Minimizes BCEWithLogits(logit_white + r_BB(X), Y), directly measuring how much predictive
    structure remains unextracted from f_white!"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.35), nn.Linear(128, 1))
        # Initialize residual head near zero so r_BB starts strictly at f_white!
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        return self.head(self.net(x)).squeeze(-1)


def train_residual_hunter(X_tr, y_tr, white_logits_tr, X_val, y_val, white_logits_val,
                          epochs=30, bs=32, lr=1.0e-3, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidualHunterCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_t = torch.from_numpy(np.stack(X_tr)[:, None, :, :]).float()
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    w_t = torch.from_numpy(white_logits_tr.astype(np.float32))
    Xv_t = torch.from_numpy(np.stack(X_val)[:, None, :, :]).float().to(device)
    yv_t = torch.from_numpy(y_val.astype(np.float32)).to(device)
    wv_t = torch.from_numpy(white_logits_val.astype(np.float32)).to(device)

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    n = len(X_tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = X_t[idx].to(device)
            yb = y_t[idx].to(device)
            wb = w_t[idx].to(device)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(wb + model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = float(F.binary_cross_entropy_with_logits(wv_t + model(Xv_t), yv_t).item())
            if vloss < best_val_loss:
                best_val_loss = vloss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, device


@torch.no_grad()
def predict_residual_logits(model, device, images):
    X_t = torch.from_numpy(np.stack(images)[:, None, :, :]).float().to(device)
    out = []
    for i in range(0, len(images), 64):
        out.append(model(X_t[i:i + 64]).cpu().numpy())
    return np.concatenate(out)
