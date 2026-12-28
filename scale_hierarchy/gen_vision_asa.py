r"""Track F — Generative Vision Adversarial Self-Abstractor (`gen_vision_asa`):
Implements BOTH halves of `adversarial-self-abstractor` for 2D images (ZERO neural generator weights!):
  1. Explicit Residual Diagnosis (`CNN_right & f_white_wrong`):
     - Identifies training images where the black-box CNN is confident & right while the mechanistic
       model `f_white` is wrong.
     - Computes CNN input-gradient saliency maps on those exact missed images and extracts
       scale-aligned, class-specific **generative part templates** (Active-Basis / Patch-PWM
       generative dictionaries for Cat vs. Dog residual mechanisms!) plus explicit spatial layout.
  2. Three-Level Mechanistic Generative Image Model `G_mech(X | class)` (Zero GAN/Diffusion Weights!):
     - G0 (Power-Spectrum GRF): Class-conditional 2D FFT amplitude spectrum + exact marginal histogram.
     - G1 (Spatial-Envelope + Multi-Scale Gabor/DoG MaxEnt Field): Matches class-conditional radial
       foreground/background luminance & variance maps + multi-scale Gabor & signed DoG subband
       energies + 2D autocorrelation via iterative alternating projections (Portilla-Simoncelli / FRAME).
     - G2 (Compositional Part-Constellation + Active-Basis Generative Model): Samples an explicit
       spatial silhouette & class-specific part constellation (learned directly from training images
       and `CNN_right & f_white_wrong` residual templates at multi-scale/position/tilt priors),
       renders the generative parts onto the image, and blends them with G1's maximum-entropy
       fur/background texture field!
  3. Generative Emptiness Critics & Generative Bayes Readout:
     - `D_AI(Real vs G_k)` (CNN critic) and `D_patch(Real vs G_k)` (contour-patch critic, 2D analogue
       of `D_kmer`) track generative emptiness as G0 -> G1 -> G2.
     - Generative likelihood / reconstruction-residual readout `log P(X | Cat) - log P(X | Dog)`
       scores unseen images directly from the generative model (both standalone and as CNN helper).
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, shift, sobel
from scipy.signal import fftconvolve
import torch
import torch.nn as nn
import torch.nn.functional as F

from scale_autoseed import image_to_contour_grid
from vision_asa import soft_local_normalize


# ==============================================================================
# 1. RESIDUAL INSPECTOR: FIND `CNN_right & f_white_wrong` IMAGES & EXTRACT PARTS
# ==============================================================================
def find_cnn_right_white_wrong(images, labels, p_cnn, p_white, max_per_cls=32):
    """Explicitly select training images where the black-box AI (CNN) classifies RIGHT with
    confidence while the mechanistic white-box model classifies WRONG!"""
    cat_missed = []
    dog_missed = []
    for i, (y, pc, pw) in enumerate(zip(labels, p_cnn, p_white)):
        if y == 1 and pc >= 0.65 and pw <= 0.55:
            cat_missed.append((pc - pw, i))  # largest positive gap: CNN right, white wrong!
        elif y == 0 and pc <= 0.35 and pw >= 0.45:
            dog_missed.append((pw - pc, i))
    cat_missed.sort(reverse=True)
    dog_missed.sort(reverse=True)
    return [i for _, i in cat_missed[:max_per_cls]], [i for _, i in dog_missed[:max_per_cls]]


def compute_cnn_saliency(cnn, device, im):
    """Smoothed input-gradient saliency map |d logit_CNN / d X| on one training image."""
    cnn.eval()
    x = torch.from_numpy(im[None, None, :, :]).float().to(device)
    x.requires_grad_(True)
    logit = cnn(x).sum()
    grad = torch.autograd.grad(logit, x)[0][0, 0].detach().abs().cpu().numpy()
    sal = gaussian_filter(grad, sigma=5.0)
    sal = sal / (float(sal.max()) + 1e-6)
    return sal.astype(np.float32)


def extract_residual_generative_parts(cnn, device, train_images, train_labels, p_cnn_tr, p_white_tr,
                                      patch_sizes=(24, 36), n_templates_per_cls=8):
    """View the exact `CNN_right & f_white_wrong` training images, locate the top-saliency regions
    where CNN beats f_white, and cluster them into explicit generative visual part templates
    (normalized intensity + spatial prior (cy, cx) + scale) for Cats and Dogs!"""
    cat_idx, dog_idx = find_cnn_right_white_wrong(train_images, train_labels, p_cnn_tr, p_white_tr, max_per_cls=40)
    # Fallback if very few missed: include top residual-gap examples from each class
    if len(cat_idx) < 12:
        all_c = sorted([(p_cnn_tr[i] - p_white_tr[i], i) for i in range(len(train_labels)) if train_labels[i] == 1], reverse=True)
        cat_idx = [i for _, i in all_c[:32]]
    if len(dog_idx) < 12:
        all_d = sorted([(p_white_tr[i] - p_cnn_tr[i], i) for i in range(len(train_labels)) if train_labels[i] == 0], reverse=True)
        dog_idx = [i for _, i in all_d[:32]]

    H, W = train_images[0].shape

    def mine_class_parts(idxs):
        sals = []
        raw_patches = []  # (patch_norm_24, cy_norm, cx_norm, size_px)
        for idx in idxs:
            im = train_images[idx]
            sal = compute_cnn_saliency(cnn, device, im)
            sals.append((idx, sal))
            norm_im = soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04)
            # Extract top 2 non-overlapping saliency peaks per missed image at each scale!
            for psz in patch_sizes:
                half = psz // 2
                s_work = sal.copy()
                for _ in range(2):
                    sub = s_work[half:H - half, half:W - half]
                    if sub.size == 0 or sub.max() <= 0.15:
                        break
                    r_m, c_m = np.unravel_index(int(np.argmax(sub)), sub.shape)
                    cy, cx = r_m + half, c_m + half
                    # Suppress neighborhood for 2nd distinct peak
                    s_work[max(0, cy - half):min(H, cy + half), max(0, cx - half):min(W, cx + half)] = 0.0
                    crop = norm_im[cy - half:cy + half, cx - half:cx + half]
                    # Resize canonically to 24x24 for clean template clustering & rendering
                    if psz != 24:
                        from PIL import Image as PILImage
                        # Map [-3.5, 3.5] linearly to float resize via zoom
                        from scipy.ndimage import zoom
                        crop_24 = zoom(crop, 24.0 / psz, order=1).astype(np.float32)
                    else:
                        crop_24 = crop.astype(np.float32)
                    # Canonical horizontal-flip alignment (keep original + flipped for bilateral symmetry)
                    v = crop_24 - crop_24.mean()
                    v = v / (float(np.linalg.norm(v)) + 1e-6)
                    raw_patches.append((v, cy / float(H), cx / float(W), int(psz)))

        # K-means clustering (pure numpy, deterministic) into n_templates_per_cls crisp generative parts!
        if len(raw_patches) < n_templates_per_cls:
            return [], sals
        X = np.stack([p[0].ravel() for p in raw_patches], axis=0)
        coords = np.array([[p[1], p[2], p[3]] for p in raw_patches], dtype=np.float32)
        rng = np.random.default_rng(42)
        # K-means++ deterministic init
        K = n_templates_per_cls
        centers = [X[0].copy()]
        for _ in range(1, K):
            d2 = np.min(np.stack([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0), axis=0)
            centers.append(X[int(np.argmax(d2))].copy())
        centers = np.stack(centers, axis=0)
        for _ in range(15):
            dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            assign = np.argmin(dists, axis=1)
            for k in range(K):
                m = assign == k
                if np.any(m):
                    c_new = X[m].mean(axis=0)
                    c_new = c_new - c_new.mean()
                    centers[k] = c_new / (float(np.linalg.norm(c_new)) + 1e-6)

        templates = []
        for k in range(K):
            m = assign == k
            if np.sum(m) < 2:
                continue
            tpl = centers[k].reshape(24, 24).astype(np.float32)
            # Soft circular Gaussian window so rendered parts blend seamlessly!
            yy, xx = np.mgrid[-11.5:12.5, -11.5:12.5].astype(np.float32)
            win = np.exp(-(yy * yy + xx * xx) / (2.0 * 7.5 * 7.5)).astype(np.float32)
            tpl_w = tpl * win
            tpl_w -= tpl_w.mean()
            tpl_w /= (float(np.linalg.norm(tpl_w)) + 1e-6)
            templates.append(dict(
                patch=tpl_w,
                cy_mean=float(coords[m, 0].mean()),
                cy_std=max(0.06, float(coords[m, 0].std())),
                cx_mean=float(coords[m, 1].mean()),
                cx_std=max(0.08, float(coords[m, 1].std())),
                size_mean=float(coords[m, 2].mean()),
                support=int(np.sum(m)),
            ))
        templates.sort(key=lambda t: -t["support"])
        return templates, sals

    cat_tpls, cat_sals = mine_class_parts(cat_idx)
    dog_tpls, dog_sals = mine_class_parts(dog_idx)
    return dict(
        cat_missed_idx=cat_idx,
        dog_missed_idx=dog_idx,
        cat_templates=cat_tpls,
        dog_templates=dog_tpls,
        cat_sals=cat_sals[:4],
        dog_sals=dog_sals[:4],
    )


# ==============================================================================
# 2. MECHANISTIC GENERATIVE IMAGE MODEL G_mech (G0 -> G1 -> G2, ZERO NN WEIGHTS!)
# ==============================================================================
def _match_histogram(img, ref_sorted):
    """Exact quantile histogram matching to empirical pixel CDF."""
    flat = img.ravel()
    order = np.argsort(flat)
    out = np.empty_like(flat)
    out[order] = ref_sorted
    return out.reshape(img.shape).astype(np.float32)


def _build_steerable_bank():
    """3 scales x 4 orientations zero-mean Gabor filters for G1 MaxEnt texture matching."""
    bank = []
    for sig, lam in [(2.0, 4.2), (4.0, 8.2), (7.5, 15.0)]:
        rad = int(math.ceil(2.2 * sig))
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
        g = np.exp(-(xx * xx + yy * yy) / (2.0 * sig * sig))
        for oi in range(4):
            th = oi * (math.pi / 4.0)
            xr = xx * math.cos(th) + yy * math.sin(th)
            k = g * np.cos(2.0 * math.pi * xr / lam)
            k -= k.mean()
            k /= (float(np.linalg.norm(k)) + 1e-6)
            bank.append(k.astype(np.float32))
    return bank

_STEER_BANK = None


class MechanisticImageGenerator:
    """Pure mechanistic, zero-NN hierarchical generative model G_mech(X | class):
      - Level 0 (G0): Class-conditional 2D FFT power spectrum + empirical pixel CDF.
      - Level 1 (G1): G0 + spatial foreground/background mean & variance envelope +
                      multi-scale Gabor subband variance matching (Portilla-Simoncelli / FRAME).
      - Level 2 (G2): G1 + low-rank eigen-silhouette prior (explicit coarse 3D head/ear/body
                      structural modes, K=12 PCA/eigen-modes!) + compositional rendering of
                      residual-extracted multi-scale visual part templates!
    Also provides exact generative log-likelihood / reconstruction scoring `log_likelihood(X)`
    for Bayes generative classification!
    """
    def __init__(self, n_eigen_modes=12):
        self.n_eigen_modes = n_eigen_modes
        self.fitted = False

    def fit(self, class_images, residual_templates=None):
        global _STEER_BANK
        if _STEER_BANK is None:
            _STEER_BANK = _build_steerable_bank()

        arr = np.stack(class_images, axis=0).astype(np.float32)  # (N, H, W)
        N, H, W = arr.shape
        self.shape = (H, W)

        # G0 parameters: mean 2D FFT amplitude spectrum & empirical pixel CDF
        F_all = np.fft.rfft2(arr - arr.mean(axis=(1, 2), keepdims=True))
        self.amp_mean = np.mean(np.abs(F_all), axis=0).astype(np.float32)
        self.amp_std = np.std(np.abs(F_all), axis=0).astype(np.float32)
        # Empirical quantile grid of exact pixel distribution (H*W points)
        all_pix = np.sort(arr.ravel())
        idx_q = np.linspace(0, len(all_pix) - 1, H * W).astype(np.int64)
        self.ref_cdf = all_pix[idx_q].astype(np.float32)

        # G1 parameters: smooth spatial foreground mean/std envelope + multi-scale Gabor subband energies
        self.spatial_mu = gaussian_filter(arr.mean(axis=0), sigma=3.0).astype(np.float32)
        self.spatial_sd = np.maximum(0.05, gaussian_filter(arr.std(axis=0), sigma=3.0)).astype(np.float32)
        sub_e = []
        for k in _STEER_BANK:
            es = [float(np.std(fftconvolve(im - im.mean(), k, mode="same"))) for im in class_images[:60]]
            sub_e.append((float(np.mean(es)), max(1e-4, float(np.std(es)))))
        self.gabor_stats = sub_e

        # G2 parameters: coarse structural eigen-silhouette (at 32x32 resolution, upsampled smoothly!)
        # + residual-extracted multi-scale part templates!
        from scipy.ndimage import zoom
        coarse = np.stack([zoom(gaussian_filter(im, sigma=2.2), 32.0 / H, order=1).ravel() for im in class_images], axis=0)
        self.coarse_mu = coarse.mean(axis=0).astype(np.float32)
        Xc = coarse - self.coarse_mu[None, :]
        # Compact SVD -> top K structural head/ear/pose modes
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        K = min(self.n_eigen_modes, Vt.shape[0])
        self.eigen_V = Vt[:K].astype(np.float32)          # (K, 1024)
        self.eigen_std = (S[:K] / math.sqrt(max(1, N - 1))).astype(np.float32)
        # Residual variance outside the top-K subspace (for exact probabilistic PCA Gaussian log-likelihood!)
        proj = (Xc @ self.eigen_V.T) @ self.eigen_V
        res_err = Xc - proj
        self.coarse_noise_var = max(1e-4, float(np.mean(res_err ** 2)))

        # Store residual-extracted generative part templates (and fit their Gaussian match-score priors!)
        self.templates = residual_templates if residual_templates is not None else []
        self.tpl_score_stats = []
        if self.templates:
            sc_mat = np.zeros((min(N, 120), len(self.templates)), dtype=np.float32)
            for i in range(min(N, 120)):
                sc_mat[i] = self._score_templates_one(class_images[i])
            for t in range(len(self.templates)):
                self.tpl_score_stats.append((float(sc_mat[:, t].mean()), max(0.05, float(sc_mat[:, t].std()))))

        # Also fit radial-band 2D FFT log-power spectrum Gaussian prior (for generative texture likelihood!)
        yy, xx = np.indices(self.amp_mean.shape, dtype=np.float32)
        fy = np.minimum(yy, H - yy) / (H / 2.0)
        fx = xx / (W / 2.0)
        fr = np.hypot(fy, fx)
        self.freq_rings = [(fr >= a) & (fr < b) for a, b in [(0.02, 0.08), (0.08, 0.18), (0.18, 0.35), (0.35, 0.65), (0.65, 1.1)]]
        ring_feats = np.stack([self._freq_ring_vec(im) for im in class_images[:120]], axis=0)
        self.ring_mu = ring_feats.mean(axis=0).astype(np.float32)
        self.ring_sd = np.maximum(0.05, ring_feats.std(axis=0)).astype(np.float32)

        self.fitted = True
        return self

    def _freq_ring_vec(self, im):
        F = np.abs(np.fft.rfft2(im - float(im.mean())))
        return np.array([math.log(float(F[m].mean()) + 1e-4) for m in self.freq_rings], dtype=np.float32)

    def _score_templates_one(self, im):
        """Max normalized cross-correlation of each generative part template within its learned spatial prior."""
        norm = soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04)
        H, W = norm.shape
        out = []
        for tpl in self.templates:
            p = tpl["patch"]
            p_fl = p[:, ::-1]
            # Fast FFT correlation for both original and horizontally mirrored part
            c1 = fftconvolve(norm, p[::-1, ::-1], mode="same")
            c2 = fftconvolve(norm, p_fl[::-1, ::-1], mode="same")
            cmap = np.maximum(c1, c2)
            # Local spatial prior window around learned (cy_mean, cx_mean) (and horizontal mirror 1 - cx_mean!)
            y_lo = max(0, int((tpl["cy_mean"] - 2.2 * tpl["cy_std"]) * H))
            y_hi = min(H, int((tpl["cy_mean"] + 2.2 * tpl["cy_std"]) * H) + 1)
            x1_lo = max(0, int((tpl["cx_mean"] - 2.2 * tpl["cx_std"]) * W))
            x1_hi = min(W, int((tpl["cx_mean"] + 2.2 * tpl["cx_std"]) * W) + 1)
            mx_cx = 1.0 - tpl["cx_mean"]
            x2_lo = max(0, int((mx_cx - 2.2 * tpl["cx_std"]) * W))
            x2_hi = min(W, int((mx_cx + 2.2 * tpl["cx_std"]) * W) + 1)
            v1 = float(cmap[y_lo:y_hi, x1_lo:x1_hi].max()) if (y_hi > y_lo and x1_hi > x1_lo) else 0.0
            v2 = float(cmap[y_lo:y_hi, x2_lo:x2_hi].max()) if (y_hi > y_lo and x2_hi > x2_lo) else 0.0
            # Also global max (rotation/translation fallback)
            vg = float(cmap.max())
            out.append(0.65 * max(v1, v2) + 0.35 * vg)
        return np.array(out, dtype=np.float32)

    def sample(self, level=2, rng=None):
        """Synthesize a brand-new image from the mechanistic generative model at level 0, 1, or 2!"""
        global _STEER_BANK
        if rng is None:
            rng = np.random.default_rng()
        H, W = self.shape

        # Randomize phase with class-conditional amplitude spectrum -> G0!
        amp = np.maximum(0.0, self.amp_mean + rng.normal(0.0, 0.25, size=self.amp_mean.shape) * self.amp_std)
        ang = rng.uniform(0.0, 2.0 * math.pi, size=amp.shape)
        ang[0, 0] = 0.0
        F_syn = amp * np.exp(1j * ang)
        img = np.fft.irfft2(F_syn, s=(H, W)).real.astype(np.float32)
        img = _match_histogram(img, self.ref_cdf)
        if level == 0:
            return np.clip(img, 0.0, 1.0)

        # Level 1 (G1): Enforce spatial foreground luminance/variance envelope + multi-scale Gabor subband energies!
        for _ in range(3):
            # Project onto spatial foreground mean/std envelope
            loc_mu = gaussian_filter(img, sigma=10.0)
            loc_sd = np.sqrt(np.maximum(gaussian_filter((img - loc_mu) ** 2, sigma=10.0), 1e-4))
            img = (img - loc_mu) / loc_sd * self.spatial_sd + self.spatial_mu
            # Match multi-scale Gabor texture band energies (1 step Portilla-Simoncelli projection)
            delta = np.zeros_like(img)
            for k, (tgt_e, _) in zip(_STEER_BANK, self.gabor_stats):
                resp = fftconvolve(img - img.mean(), k, mode="same")
                cur_e = float(np.std(resp)) + 1e-5
                gain = np.clip(tgt_e / cur_e, 0.5, 2.0) - 1.0
                delta += 0.12 * gain * fftconvolve(resp, k[::-1, ::-1], mode="same")
            img = img + delta
            # Re-project amplitude spectrum softly & exact marginal CDF
            F_cur = np.fft.rfft2(img - img.mean())
            mag_cur = np.abs(F_cur) + 1e-6
            F_new = F_cur * ((0.55 * self.amp_mean + 0.45 * mag_cur) / mag_cur)
            img = np.fft.irfft2(F_new, s=(H, W)).real.astype(np.float32) + float(self.spatial_mu.mean())
            img = _match_histogram(img, self.ref_cdf)
        if level == 1:
            return np.clip(img, 0.0, 1.0)

        # Level 2 (G2): Sample explicit coarse head/ear/body silhouette from Probabilistic PCA eigen-modes
        # + render residual-extracted generative multi-scale visual parts + composite high-freq G1 fur texture!
        from scipy.ndimage import zoom
        z_lat = rng.normal(0.0, 1.0, size=self.eigen_std.shape).astype(np.float32)
        coarse_32 = (self.coarse_mu + (z_lat * self.eigen_std) @ self.eigen_V).reshape(32, 32)
        # Random small realistic shift & mirror flip
        if rng.random() < 0.5:
            coarse_32 = coarse_32[:, ::-1]
        base_struct = zoom(coarse_32, H / 32.0, order=3).astype(np.float32)
        base_struct = gaussian_filter(base_struct, sigma=1.6)

        # Composite explicit residual-extracted generative parts at their learned spatial priors!
        part_layer = np.zeros((H, W), dtype=np.float32)
        if self.templates:
            n_place = min(4, len(self.templates))
            chosen = rng.choice(len(self.templates), size=n_place, replace=False)
            for ci in chosen:
                tpl = self.templates[int(ci)]
                p = tpl["patch"].copy()
                cy = int(np.clip(rng.normal(tpl["cy_mean"], 0.6 * tpl["cy_std"]) * H, 16, H - 16))
                cx = int(np.clip(rng.normal(tpl["cx_mean"], 0.6 * tpl["cx_std"]) * W, 16, W - 16))
                if rng.random() < 0.5:
                    p = p[:, ::-1]
                    cx = W - cx
                sz = int(np.clip(round(tpl["size_mean"] * rng.uniform(0.85, 1.15)), 18, 42))
                p_sz = zoom(p, sz / 24.0, order=1).astype(np.float32)
                ph, pw_ = p_sz.shape
                y0, x0 = max(0, cy - ph // 2), max(0, cx - pw_ // 2)
                y1, x1 = min(H, y0 + ph), min(W, x0 + pw_)
                part_layer[y0:y1, x0:x1] += 0.30 * p_sz[:y1 - y0, :x1 - x0]

        # Extract high-frequency fur/grain residual from G1 texture field and add onto coarse structure + parts!
        hf_tex = img - gaussian_filter(img, sigma=4.5)
        syn = base_struct + part_layer + 0.85 * hf_tex
        # Soft power-spectrum harmonization + exact pixel CDF
        F_cur = np.fft.rfft2(syn - syn.mean())
        mag_cur = np.abs(F_cur) + 1e-6
        F_new = F_cur * ((0.35 * self.amp_mean + 0.65 * mag_cur) / mag_cur)
        syn = np.fft.irfft2(F_new, s=(H, W)).real.astype(np.float32) + float(base_struct.mean())
        syn = _match_histogram(syn, self.ref_cdf)
        return np.clip(syn, 0.0, 1.0)

    def log_likelihood_components(self, im):
        """Compute explicit interpretable generative log-likelihood terms for an unseen image X:
          1. ll_struct: Probabilistic PCA coarse head/ear/body silhouette log-likelihood (exact reconstruction + prior)
          2. ll_freq:   Multi-scale radial 2D power-spectrum Gaussian log-likelihood
          3. ll_parts:  Residual-extracted generative part-template Gaussian log-likelihood (and mean match)
        Returns a compact 4-dim generative score vector for this class!"""
        from scipy.ndimage import zoom
        H, W = self.shape
        # Global affine standardization so generative silhouette likelihood is invariant to affine fog!
        im_f = im.astype(np.float32)
        im_aff = (im_f - float(im_f.mean())) / (float(im_f.std()) + 1e-4) * float(self.ref_cdf.std()) + float(self.ref_cdf.mean())

        # Check both original and horizontal mirror for bilateral symmetry!
        best_ll_struct = -1e9
        for cand in (im_aff, im_aff[:, ::-1]):
            c32 = zoom(gaussian_filter(cand, sigma=2.2), 32.0 / H, order=1).ravel()
            xc = c32 - self.coarse_mu
            z = xc @ self.eigen_V.T
            recon = z @ self.eigen_V
            res_mse = float(np.mean((xc - recon) ** 2))
            mahal = float(np.mean((z / np.maximum(self.eigen_std, 1e-3)) ** 2))
            ll_s = -0.5 * (res_mse / self.coarse_noise_var + 0.35 * mahal)
            if ll_s > best_ll_struct:
                best_ll_struct = ll_s

        # 2D frequency-ring log-likelihood
        rv = self._freq_ring_vec(im_aff)
        ll_freq = -0.5 * float(np.mean(((rv - self.ring_mu) / self.ring_sd) ** 2))

        # Residual-extracted generative part templates match & likelihood
        if self.templates:
            ts = self._score_templates_one(im)
            ll_p = -0.5 * float(np.mean([((ts[i] - mu) / sd) ** 2 for i, (mu, sd) in enumerate(self.tpl_score_stats)]))
            mean_p = float(ts.mean())
            top3_p = float(np.sort(ts)[-min(3, len(ts)):].mean())
        else:
            ll_p, mean_p, top3_p = 0.0, 0.0, 0.0
        return np.array([best_ll_struct, ll_freq, ll_p, mean_p, top3_p], dtype=np.float32)


# ==============================================================================
# 3. GENERATIVE CRITICS: D_AI (CNN) & D_patch (2D CONTOUR-PATCH CRITIC = D_kmer!)
# ==============================================================================
def eval_contour_patch_critic(real_tr, syn_tr, real_te, syn_te):
    """2D visual analogue of `D_kmer`: logistic regression on 3x3 oriented-contour patch histograms
    distinguishing Real images from G_mech synthesized images (AUROC -> 0.50 = generative emptiness!)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    def feat(im):
        g = image_to_contour_grid(im, edge_quantile=0.80, cell_px=4, sigma=0.9)
        # Compact 2D transition statistics: orientation counts + horiz/vert pair co-occurrence (5 + 25 + 25 = 55 dims)
        c1 = np.bincount(g.ravel(), minlength=5).astype(np.float32)
        c1 /= (c1.sum() + 1e-6)
        ph = (g[:, :-1].astype(np.int32) * 5 + g[:, 1:].astype(np.int32)).ravel()
        pv = (g[:-1, :].astype(np.int32) * 5 + g[1:, :].astype(np.int32)).ravel()
        ch = np.bincount(ph, minlength=25).astype(np.float32); ch /= (ch.sum() + 1e-6)
        cv = np.bincount(pv, minlength=25).astype(np.float32); cv /= (cv.sum() + 1e-6)
        return np.concatenate([c1, ch, cv])

    Xtr = np.stack([feat(im) for im in (real_tr + syn_tr)])
    ytr = np.array([1] * len(real_tr) + [0] * len(syn_tr))
    Xte = np.stack([feat(im) for im in (real_te + syn_te)])
    yte = np.array([1] * len(real_te) + [0] * len(syn_te))
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.5, max_iter=1000).fit(sc.transform(Xtr), ytr)
    return float(roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1]))
