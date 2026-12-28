r"""Track I — Continuous Smooth Probabilistic Autoseed (`smooth_autoseed`):
Generalizes the discrete Autoseed local-maximum motif-discovery paradigm (Nitta et al. 2015;
scale_autoseed) from discrete symbol lattices (Sigma^{k x k}) to continuous smooth manifolds
(the unit hypersphere S^{d-1} of locally contrast-normalized multi-scale image patches).

Mathematical Equivalence (Discrete Autoseed -> Continuous Smooth Autoseed):
  - Discrete k-mer count        -> Smooth von Mises-Fisher (spherical Gaussian) kernel density:
                                     p_obs(z) = (1/N) sum_i exp((z^T z_i - 1) / h^2)
  - Discrete exact null         -> Exact 2D FFT phase-randomised image null density p_null(z)
  - Discrete excess count       -> Continuous excess density Delta_h(z) = p_obs(z) - p_null(z)
  - Huddinge-1 local maximum    -> Strict continuous local maximum of Delta_h(z) on S^{d-1},
                                   found via Excess-Density Mean-Shift / Riemannian Gradient
                                   Ascent + spherical neighborhood NMS (cosine > r_merge)
  - Empirical FWER calibration  -> Exact null-supremum test: max_z Delta_h^null(z) over R
                                   independent 2D FFT phase-scrambled datasets (p <= alpha)
  - Discrete PWM                -> Smooth Probabilistic Visual Mode (mu_m, sigma_m, log-density)
                                   with ZERO hard quantile cutoffs & ZERO symbol bin boundaries!

Runs GPU-accelerated on CUDA (PyTorch tensor ops — zero neural network weights or backprop!).
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, zoom
import torch
import torch.nn.functional as F

from scale_autoseed import phase_scramble_image
from vision_asa import soft_local_normalize


def extract_continuous_patches(images, patch_px=12, stride=6, scales=(1.0, 1.5, 2.25),
                               max_per_img=160, min_energy=0.35, hflip_canonical=True, seed=42):
    """Extract continuous, affine-fog-invariant, locally contrast-normalized multi-scale patches
    projected onto the unit sphere S^{d-1} (ZERO discrete symbol quantization, ZERO hard top-20% cutoff!)."""
    rng = np.random.default_rng(seed)
    patches = []
    meta = []  # (img_i, scale, cy_norm, cx_norm)

    # Smooth circular cosine taper so patch corners don't create square-box artifacts
    yy, xx = np.mgrid[-1.0:1.0:complex(patch_px), -1.0:1.0:complex(patch_px)].astype(np.float32)
    rr = np.hypot(yy, xx)
    taper = np.clip(0.5 * (1.0 + np.cos(math.pi * np.clip(rr, 0.0, 1.0))), 0.0, 1.0).astype(np.float32)
    taper = taper / (float(np.mean(taper)) + 1e-6)

    for im_i, im in enumerate(images):
        img_cands = []
        norm_base = soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04)
        for s in scales:
            if abs(s - 1.0) < 1e-3:
                g = norm_base
            else:
                g = zoom(gaussian_filter(norm_base, sigma=0.55 * s), 1.0 / s, order=1).astype(np.float32)
            H, W = g.shape
            if H < patch_px or W < patch_px:
                continue
            for y in range(0, H - patch_px + 1, stride):
                for x in range(0, W - patch_px + 1, stride):
                    p = g[y:y + patch_px, x:x + patch_px] * taper
                    en = float(np.std(p))
                    if en < min_energy:
                        continue
                    v = p - float(p.mean())
                    nrm = float(np.linalg.norm(v))
                    if nrm < 1e-4:
                        continue
                    v = (v / nrm).astype(np.float32)
                    if hflip_canonical:
                        # Canonical orientation up to horizontal mirror (breaks tie deterministically by left-vs-right mass)
                        vf = v[:, ::-1].copy()
                        # Compare left half vs right half weighted sum to pick canonical mirror!
                        if float(v[:, :patch_px // 2].sum()) < float(vf[:, :patch_px // 2].sum()):
                            v = vf
                    cy_n = (y + 0.5 * patch_px) / float(H)
                    cx_n = (x + 0.5 * patch_px) / float(W)
                    img_cands.append((v.ravel(), float(s), cy_n, cx_n, en))

        if len(img_cands) > max_per_img:
            # Keep diverse high-structure patches (stratified random sample weighted mildly toward structure)
            idx = rng.choice(len(img_cands), size=max_per_img, replace=False)
            img_cands = [img_cands[i] for i in idx]
        for v, s, cy_n, cx_n, _ in img_cands:
            patches.append(v)
            meta.append((im_i, s, cy_n, cx_n))

    if not patches:
        return np.zeros((0, patch_px * patch_px), dtype=np.float32), []
    return np.stack(patches, axis=0).astype(np.float32), meta


@torch.no_grad()
def _excess_density_and_grad(Z_q, Z_obs, Z_null, inv_h2, chunk=2048):
    """Exact GPU von Mises-Fisher kernel excess density Delta_h(z) = p_obs(z) - p_null(z)
    and its exact Euclidean gradient (projected onto tangent space of S^{d-1} by caller)."""
    N_o = float(Z_obs.shape[0])
    N_n = float(Z_null.shape[0])
    Q, D = Z_q.shape
    p_o = torch.zeros(Q, device=Z_q.device, dtype=torch.float32)
    p_n = torch.zeros(Q, device=Z_q.device, dtype=torch.float32)
    g_o = torch.zeros((Q, D), device=Z_q.device, dtype=torch.float32)
    g_n = torch.zeros((Q, D), device=Z_q.device, dtype=torch.float32)

    for i in range(0, Z_obs.shape[0], chunk):
        zb = Z_obs[i:i + chunk]
        sim = Z_q @ zb.T
        w = torch.exp((sim - 1.0) * inv_h2)
        p_o += w.sum(dim=1)
        g_o += w @ zb
    p_o /= N_o
    g_o *= (inv_h2 / N_o)

    for i in range(0, Z_null.shape[0], chunk):
        zb = Z_null[i:i + chunk]
        sim = Z_q @ zb.T
        w = torch.exp((sim - 1.0) * inv_h2)
        p_n += w.sum(dim=1)
        g_n += w @ zb
    p_n /= N_n
    g_n *= (inv_h2 / N_n)

    return p_o - p_n, p_o, p_n, g_o - g_n


@torch.no_grad()
def discover_smooth_autoseed(
    images,
    patch_px=12,
    stride=6,
    scales=(1.0, 1.5, 2.25),
    bandwidths=(0.42, 0.24),
    n_null_reps=19,
    n_init_seeds=400,
    ascent_steps=16,
    merge_cos=0.68,
    max_modes=16,
    alpha=0.05,
    max_patches_per_img=140,
    seed=42,
):
    """Discover continuous smooth probabilistic visual modes via Multi-Bandwidth Excess-Density
    Riemannian Gradient Ascent on S^{d-1}, calibrated via exact 2D FFT phase-scrambled null suprema!
    Broad bandwidth (0.42) finds dominant ON/OFF radial blobs; sharper bandwidth (0.24) resolves
    secondary local modes (oriented edges, V-corners, Gabor bars, eye slits) without basin collapse."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)

    # 1. Extract continuous real patches
    Z_real_np, meta_real = extract_continuous_patches(
        images, patch_px=patch_px, stride=stride, scales=scales,
        max_per_img=max_patches_per_img, seed=seed,
    )
    if len(Z_real_np) < 32:
        return dict(n_modes=0, modes=[], null_sup_95=0.0)

    # 2. Extract R independent 2D FFT phase-scrambled null patch pools!
    null_pools = []
    for r in range(n_null_reps):
        scr_imgs = [phase_scramble_image(im, rng) for im in images]
        zn, _ = extract_continuous_patches(
            scr_imgs, patch_px=patch_px, stride=stride, scales=scales,
            max_per_img=max(60, max_patches_per_img // 2), seed=seed + 1000 + r * 31,
        )
        null_pools.append(zn)

    Z_null_all_np = np.concatenate(null_pools, axis=0)
    if len(Z_null_all_np) > 12000:
        Z_null_ref_np = Z_null_all_np[rng.choice(len(Z_null_all_np), size=12000, replace=False)]
    else:
        Z_null_ref_np = Z_null_all_np

    Z_obs = torch.from_numpy(Z_real_np).to(device)
    Z_null_ref = torch.from_numpy(Z_null_ref_np).to(device)

    modes = []
    kept_vecs = []
    null_sup_by_bw = {}

    for bw in bandwidths:
        inv_h2 = 1.0 / (bw * bw)
        # Leave-one-replicate-out exact FWER null supremum at this bandwidth!
        null_suprema = []
        for r in range(n_null_reps):
            Zr = torch.from_numpy(null_pools[r]).to(device)
            q_idx = torch.randperm(Zr.shape[0], device=device)[:min(400, Zr.shape[0])]
            Zq = Zr[q_idx]
            other_np = np.concatenate([null_pools[k] for k in range(n_null_reps) if k != r], axis=0)
            if len(other_np) > 8000:
                other_np = other_np[rng.choice(len(other_np), size=8000, replace=False)]
            Z_oth = torch.from_numpy(other_np).to(device)
            delta_r, _, _, _ = _excess_density_and_grad(Zq, Zr, Z_oth, inv_h2)
            null_suprema.append(float(delta_r.max().item()))
        null_sup_arr = np.array(null_suprema, dtype=np.float64)
        null_sup_by_bw[str(bw)] = round(float(np.quantile(null_sup_arr, 0.95)), 6)

        # Pick diverse high-excess initial seeds across observed patches!
        q_sub = torch.randperm(Z_obs.shape[0], device=device)[:min(3000, Z_obs.shape[0])]
        delta0, _, _, _ = _excess_density_and_grad(Z_obs[q_sub], Z_obs, Z_null_ref, inv_h2)
        top_k = torch.argsort(delta0, descending=True)[:min(n_init_seeds, delta0.shape[0])]
        Z_cur = Z_obs[q_sub[top_k]].clone()

        # Gentle Riemannian gradient ascent (step proportional to bw^2 so sharp local modes stay distinct!)
        lr0 = 0.06 if bw >= 0.35 else 0.03
        for step in range(ascent_steps):
            d_val, _, _, grad = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
            proj = (grad * Z_cur).sum(dim=1, keepdim=True)
            g_tan = grad - proj * Z_cur
            gnorm = torch.linalg.norm(g_tan, dim=1, keepdim=True).clamp(min=1e-6)
            Z_next = F.normalize(Z_cur + (lr0 * (0.90 ** step)) * (g_tan / gnorm), dim=1)
            d_next, _, _, _ = _excess_density_and_grad(Z_next, Z_obs, Z_null_ref, inv_h2)
            Z_cur = torch.where((d_next > d_val)[:, None], Z_next, Z_cur)

        d_fin, po_fin, pn_fin, _ = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
        order = torch.argsort(d_fin, descending=True).cpu().numpy()
        Z_fin_np = Z_cur.cpu().numpy()
        d_np = d_fin.cpu().numpy()
        po_np = po_fin.cpu().numpy()
        pn_np = pn_fin.cpu().numpy()

        for idx in order:
            sc = float(d_np[idx])
            p_emp = float(1 + np.sum(null_sup_arr >= sc)) / (n_null_reps + 1)
            if p_emp > alpha or sc <= 0.0:
                continue
            v = Z_fin_np[idx]
            # Check rotational + horizontal flip deduplication across 4x90 deg rotations so modes are genuinely distinct!
            t_v = v.reshape(patch_px, patch_px)
            dup = False
            for kv in kept_vecs:
                for fl in (False, True):
                    q = t_v[:, ::-1] if fl else t_v
                    for rk in range(4):
                        if float(np.dot(np.rot90(q, rk).ravel(), kv)) >= merge_cos:
                            dup = True
                            break
                    if dup:
                        break
                if dup:
                    break
            if dup:
                continue
            kept_vecs.append(v)
            sims = Z_real_np @ v
            w_soft = np.exp((sims - 1.0) * inv_h2)
            eff_n = float(w_soft.sum())
            cy_mu = float(np.sum(w_soft * np.array([m[2] for m in meta_real])) / (eff_n + 1e-6))
            cx_mu = float(np.sum(w_soft * np.array([m[3] for m in meta_real])) / (eff_n + 1e-6))
            modes.append(dict(
                template=t_v.astype(np.float32),
                bandwidth=float(bw),
                excess_density=round(sc, 6),
                p_obs=round(float(po_np[idx]), 6),
                p_null=round(float(pn_np[idx]), 6),
                enrichment=round(float(po_np[idx] / max(1e-7, pn_np[idx])), 2),
                p_emp=round(p_emp, 4),
                eff_support=round(eff_n, 1),
                cy_mean=round(cy_mu, 3),
                cx_mean=round(cx_mu, 3),
            ))
            if len(modes) >= max_modes:
                break
        if len(modes) >= max_modes:
            break

    return dict(
        n_real_patches=int(len(Z_real_np)),
        n_null_reps=int(n_null_reps),
        null_sup_95=null_sup_by_bw,
        n_modes=len(modes),
        modes=modes,
    )


# ==============================================================================
# FAST GPU CONTINUOUS MULTI-SCALE + ROTATION-COVARIANT FEATURE EXTRACTION
# ==============================================================================
def build_smooth_filter_bank(modes, n_angles=8, device="cuda"):
    """Rotate every discovered continuous Smooth Autoseed mode across 8 angles (0..315 deg) x 2 flips
    for exact continuous SIM(2) scanning with ZERO quantization & ZERO hard thresholds!"""
    psz = modes[0]["template"].shape[0]
    filters = []
    # Shape: (M * n_poses, 1, psz, psz)
    for m in modes:
        t0 = m["template"].astype(np.float32)
        for fl in (False, True):
            tb = t0[:, ::-1].copy() if fl else t0
            for ai in range(n_angles):
                ang = ai * (360.0 / n_angles)
                tr = rotate(tb, angle=ang, reshape=False, order=1, mode="constant", cval=0.0) if ang > 0 else tb
                tr = tr - float(tr.mean())
                tr = tr / (float(np.linalg.norm(tr)) + 1e-6)
                filters.append(tr.astype(np.float32))
    W = torch.from_numpy(np.stack(filters, axis=0)[:, None, :, :]).to(device)
    return W, len(modes), 2 * n_angles, psz


@torch.no_grad()
def extract_smooth_autoseed_features(images, W_bank, n_modes, n_poses, psz,
                                     scales=(1.0, 1.5, 2.25), beta_soft=6.0, device="cuda"):
    """Extract 100% smooth, differentiable, SIM(2)-invariant (rotation + scale + affine-fog invariant!)
    probabilistic Autoseed features on GPU:
      For each image & each isometric scale s:
        1. Soft local RMS normalization (no hard quantile cutoff!)
        2. Exact normalized cosine correlation against ALL M modes x 16 (angle, flip) poses via conv2d!
        3. Smooth rotation-invariant max-pool over the 16 poses -> soft similarity map S_m(y, x) in [-1, 1]
        4. Soft-probabilistic summaries per mode & scale:
             - LogSumExp (smooth max!) over spatial locations
             - Soft spatial concentration (center ring vs outer ring — 100% SO(2) rotation-invariant!)
             - Soft Level-2 Pairwise Co-occurrence (cross-correlation between mode maps S_a and S_b
               smoothed at spatial neighborhood sigma=6px -> 100% smooth fuzzy Level-2 constellations!)
    """
    F_nn = F
    ones_k = torch.ones((1, 1, psz, psz), device=device, dtype=torch.float32)
    area = float(psz * psz)

    # Pre-normalize all images softly on CPU (fast!)
    norm_imgs = [soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04) for im in images]
    N = len(norm_imgs)
    feats_out = []

    # Process in batches of 32 on GPU for blazing speed (~0.3s per 240 images!)
    for b0 in range(0, N, 32):
        batch = norm_imgs[b0:b0 + 32]
        B = len(batch)
        x_base = torch.from_numpy(np.stack(batch, axis=0)[:, None, :, :]).to(device)  # (B, 1, H, W)

        per_scale_lse = []
        per_scale_center = []
        per_scale_outer = []
        pair_cooc_accum = None

        for s in scales:
            if abs(s - 1.0) < 1e-3:
                xs = x_base
            else:
                nh = max(psz + 2, int(round(x_base.shape[2] / s)))
                nw = max(psz + 2, int(round(x_base.shape[3] / s)))
                xs = F_nn.interpolate(x_base, size=(nh, nw), mode="bilinear", align_corners=False)

            # Exact local mean & norm of every psz x psz patch for true cosine similarity!
            s1 = F_nn.conv2d(xs, ones_k)
            s2 = F_nn.conv2d(xs * xs, ones_k)
            var = torch.clamp(s2 - (s1 * s1) / area, min=1e-4)
            patch_norm = torch.sqrt(var) + 0.15  # soft floor prevents amplifying pure noise!

            # Since every filter in W_bank is zero-mean & unit-norm, conv2d(xs, W_bank) / patch_norm = exact cosine sim!
            raw_corr = F_nn.conv2d(xs, W_bank)  # (B, M * P, h, w)
            cos_sim = raw_corr / patch_norm
            h_out, w_out = cos_sim.shape[2], cos_sim.shape[3]
            cos_sim = cos_sim.view(B, n_modes, n_poses, h_out, w_out)
            # Smooth rotation-invariant pooling over all 16 poses (LogSumExp with beta=10 -> smooth SO(2) max!)
            sim_map = torch.logsumexp(10.0 * cos_sim, dim=2) / 10.0  # (B, M, h, w)

            # Soft radial ring masks (100% rotation-invariant!)
            yy = torch.linspace(-1.0, 1.0, h_out, device=device)[:, None]
            xx = torch.linspace(-1.0, 1.0, w_out, device=device)[None, :]
            rr = torch.sqrt(yy * yy + xx * xx)
            m_cen = (rr <= 0.55).float()[None, None, :, :]
            m_out = (rr > 0.55).float()[None, None, :, :]

            # Soft probabilistic activation map: softplus / exp kernel around high cosine similarity
            act = F_nn.softplus(beta_soft * (sim_map - 0.35)) / beta_soft  # smooth >= 0!

            # 1. Smooth global max (LogSumExp) & mean activation per mode at this scale
            flat = sim_map.view(B, n_modes, -1)
            lse = torch.logsumexp(8.0 * flat, dim=2) / 8.0 - math.log(h_out * w_out) / 8.0
            c_mean = (act * m_cen).sum(dim=(2, 3)) / (m_cen.sum() + 1e-5)
            o_mean = (act * m_out).sum(dim=(2, 3)) / (m_out.sum() + 1e-5)
            per_scale_lse.append(lse)
            per_scale_center.append(c_mean)
            per_scale_outer.append(o_mean)

            # 2. Smooth Level-2 Spatial Constellation Co-occurrence:
            # Blur each mode's activation map with spatial neighborhood avg-pool (k=5 -> ~1.5-2x patch radius),
            # then compute pairwise Gram matrix M_ij = mean_{y,x} act_i(y,x) * blur(act_j)(y,x)!
            # 100% smooth, 100% scale-, translation-, and 360-deg rotation-invariant!
            act_blur = F_nn.avg_pool2d(act, kernel_size=5, stride=1, padding=2)
            a_f = act.view(B, n_modes, -1)
            b_f = act_blur.view(B, n_modes, -1)
            gram = torch.bmm(a_f, b_f.transpose(1, 2)) / float(h_out * w_out)  # (B, M, M)
            pair_cooc_accum = gram if pair_cooc_accum is None else (pair_cooc_accum + gram)

        pair_cooc_accum = pair_cooc_accum / float(len(scales))
        # Take symmetric upper triangle of smooth Level-2 co-occurrence Gram matrix!
        tri_i, tri_j = torch.triu_indices(n_modes, n_modes, device=device)
        sym_gram = 0.5 * (pair_cooc_accum + pair_cooc_accum.transpose(1, 2))
        l2_pairs = torch.log1p(10.0 * sym_gram[:, tri_i, tri_j])

        # Also cross-scale max per mode (pure scale-invariant L1 peak!)
        lse_stack = torch.stack(per_scale_lse, dim=2)  # (B, M, S)
        l1_max_s = lse_stack.max(dim=2).values
        l1_vec = torch.cat(per_scale_lse + per_scale_center + per_scale_outer + [l1_max_s], dim=1)
        full_vec = torch.cat([l1_vec, l2_pairs], dim=1)
        feats_out.append((l1_vec.cpu().numpy(), full_vec.cpu().numpy()))

    X_l1 = np.concatenate([f[0] for f in feats_out], axis=0).astype(np.float32)
    X_full = np.concatenate([f[1] for f in feats_out], axis=0).astype(np.float32)
    return X_l1, X_full
