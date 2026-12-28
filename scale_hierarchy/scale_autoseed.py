r"""Scale-Invariant 2D Isometric Autoseed (`scale_autoseed`):
Generalises the Autoseed local-maximum motif-discovery paradigm (Nitta et al. 2015 eLife;
autoseed_graph) to continuous 2D images across isometric scales s in {1, sqrt(2), 2, 2*sqrt(2), 4}.

Pipeline (pure statistical motif discovery — zero neural networks, zero gradient descent):
  1. Illumination- & color-invariant oriented contour alphabet:
       - Compute Gaussian-smoothed Sobel gradients (gx, gy, mag) at every isometric pyramid scale s.
       - Apply adaptive contour thresholding (top q% edge pixels per scale plane).
       - Pool into coarse cells (cell_px x cell_px) keeping dominant orientation symbol in {0..4}:
           0 = background, 1 = horiz (0 deg), 2 = diag / (45 deg), 3 = vert (90 deg), 4 = diag \ (135 deg).
  2. Exact 2D FFT Phase-Randomised Image Null (power-spectrum & smooth-isocontour preserving!):
       - Randomises Fourier phases while preserving exact 2D amplitude spectrum |F(u, v)| of every
         input image, then runs the IDENTICAL isometric Gaussian pyramid + contour extraction.
       - Preserves exact spatial smoothness, edge density, straight-line lengths, AND smooth random
         contour curvature (eliminating false peaks on pure Gaussian noise & phase-scrambled images!).
       - ONLY genuine phase-coherent 2D geometric parts (sharp V-tips/ears, circular eyes, corners,
         symmetric silhouettes) exceed this null!
  3. Scale-invariant Autoseed local maxima (3x3 core patches across all scales):
       - Canonicalises patches under horizontal flip (pooling mirror-symmetric parts like left/right
         cat ears, swapping '/' <-> '\').
       - Uses exact 2D Huddinge-1 local-maximum filtering (1-cell substitution + 1-cell shift in x/y)
         calibrated via empirical-null max-statistics at FWER alpha = 0.05.
  4. Isometric Visual Patch-PWM Extension (3x3 core -> 5x5 fuzzy visual template):
       - Anchors all matched physical (image, scale, y, x) occurrences of each local-maximum seed
         across ALL scales, builds the full (pwm_size x pwm_size x 5) probabilistic Visual Patch-PWM
         P[dy, dx, b] and log-odds score matrix W[dy, dx, b] = log2((P + eps) / (P_bg + eps)).
       - Applies cross-scale physical bounding-box NMS (cross-scale vertical-shard pruning) so one
         physical object part is detected once at its optimal isometric scale s*.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np
from scipy.ndimage import gaussian_filter, sobel, zoom


# Horizontal flip swaps '/' (2) <-> '\' (4), keeps bg(0), horiz(1), vert(3)
_HFLIP_SYM = np.array([0, 1, 4, 3, 2], dtype=np.uint8)


def canonical_patch_hflip(patch):
    """Canonical key of a 2D uint8 orientation patch up to horizontal reflection."""
    b1 = patch.tobytes()
    flipped = _HFLIP_SYM[patch[:, ::-1]]
    b2 = flipped.tobytes()
    if b1 <= b2:
        return b1, False
    return b2, True


def phase_scramble_image(gray, rng):
    """Exact 2D FFT phase randomisation preserving 100% of 2D power spectrum & mean/std."""
    mu = float(gray.mean())
    sd = float(gray.std())
    F = np.fft.rfft2(gray.astype(np.float32) - mu)
    mag = np.abs(F)
    ang = rng.uniform(0.0, 2.0 * np.pi, size=F.shape)
    # Enforce Hermitian real symmetry at DC and Nyquist frequencies
    ang[0, 0] = 0.0
    if gray.shape[0] % 2 == 0:
        ang[gray.shape[0] // 2, 0] = 0.0
    if gray.shape[1] % 2 == 0:
        ang[0, -1] = 0.0
        if gray.shape[0] % 2 == 0:
            ang[gray.shape[0] // 2, -1] = 0.0
    F_scr = mag * np.exp(1j * ang)
    scr = np.fft.irfft2(F_scr, s=gray.shape).real.astype(np.float32)
    s_sd = float(scr.std())
    if s_sd > 1e-6 and sd > 1e-6:
        scr = (scr - float(scr.mean())) * (sd / s_sd) + mu
    return np.clip(scr, 0.0, 1.0)


def image_to_contour_grid(gray, edge_quantile=0.80, cell_px=3, sigma=0.9):
    r"""Convert a 2D float grayscale image [0, 1] into a 5-symbol oriented-contour cell grid:
      0 = background, 1 = horiz (-), 2 = diag (/), 3 = vert (|), 4 = diag (\)."""
    sm = gaussian_filter(gray.astype(np.float32), sigma=sigma)
    gx = sobel(sm, axis=1)
    gy = sobel(sm, axis=0)
    mag = np.hypot(gx, gy)

    theta = (np.arctan2(gy, gx) + math.pi / 2.0) % math.pi
    q = (np.floor((theta + math.pi / 8.0) / (math.pi / 4.0)).astype(np.int32)) % 4

    nz = mag[mag > 1e-4]
    H, W = gray.shape
    hc, wc = H // cell_px, W // cell_px
    if nz.size < 16 or hc < 3 or wc < 3:
        return np.zeros((max(1, hc), max(1, wc)), dtype=np.uint8)
    thr = float(np.quantile(nz, edge_quantile))
    active = mag >= max(thr, 1e-3)

    H_trim, W_trim = hc * cell_px, wc * cell_px
    mag_t = (mag[:H_trim, :W_trim] * active[:H_trim, :W_trim]).reshape(hc, cell_px, wc, cell_px)
    q_t = q[:H_trim, :W_trim].reshape(hc, cell_px, wc, cell_px)

    ch = np.zeros((hc, wc, 4), dtype=np.float32)
    for b in range(4):
        ch[:, :, b] = (mag_t * (q_t == b)).sum(axis=(1, 3))
    best_b = np.argmax(ch, axis=2)
    best_v = np.max(ch, axis=2)
    return np.where(best_v > 0.0, best_b + 1, 0).astype(np.uint8)


def build_isometric_pyramid(gray, scales=(1.0, 1.414, 2.0, 2.828, 4.0),
                            edge_quantile=0.80, cell_px=3, min_grid=7):
    """Build isometric Gaussian scale pyramid of 5-symbol oriented-contour grids."""
    pyr = []
    for s in scales:
        if abs(s - 1.0) < 1e-3:
            img_s = gray.astype(np.float32)
        else:
            blurred = gaussian_filter(gray.astype(np.float32), sigma=0.55 * s)
            img_s = zoom(blurred, 1.0 / s, order=1)
        grid = image_to_contour_grid(img_s, edge_quantile=edge_quantile, cell_px=cell_px)
        if grid.shape[0] >= min_grid and grid.shape[1] >= min_grid:
            pyr.append(dict(scale=float(s), grid=grid, cell_px=cell_px))
    return pyr


def _extract_k_patches(grid, k=3, min_active=3, min_orientations=2):
    H, W = grid.shape
    if H < k or W < k:
        return []
    hits = []
    for y in range(H - k + 1):
        for x in range(W - k + 1):
            p = grid[y:y + k, x:x + k]
            nz = p[p > 0]
            if nz.size < min_active:
                continue
            mask_b = 0
            for v in nz.tolist():
                mask_b |= (1 << v)
            if mask_b.bit_count() < min_orientations:
                continue
            ck, fl = canonical_patch_hflip(p)
            hits.append((ck, y, x, fl))
    return hits


def _score_pyramids(pyrs, k=3, min_active=3, min_orientations=2, record_locs=False):
    counts = Counter()
    img_presence = defaultdict(set)
    scale_hist = defaultdict(Counter)
    locs = defaultdict(list) if record_locs else None
    for im_i, pyr in enumerate(pyrs):
        for lv_i, lv in enumerate(pyr):
            grid = lv["grid"]
            s = lv["scale"]
            hits = _extract_k_patches(grid, k=k, min_active=min_active, min_orientations=min_orientations)
            used_by_key = defaultdict(set)
            for ck, y, x, fl in hits:
                ty, tx = y // 2, x // 2
                if (ty, tx) in used_by_key[ck]:
                    continue
                used_by_key[ck].add((ty, tx))
                counts[ck] += 1
                img_presence[ck].add(im_i)
                scale_hist[ck][s] += 1
                if record_locs:
                    locs[ck].append((im_i, lv_i, s, y, x, fl))
    return counts, img_presence, scale_hist, locs


def _null_worker(args):
    images, scales, edge_quantile, cell_px, k, min_active, min_orientations, seed_r = args
    rng = np.random.default_rng(seed_r)
    null_pyrs = [
        build_isometric_pyramid(phase_scramble_image(im, rng), scales=scales,
                                edge_quantile=edge_quantile, cell_px=cell_px)
        for im in images
    ]
    nc, _, _, _ = _score_pyramids(null_pyrs, k=k, min_active=min_active, min_orientations=min_orientations, record_locs=False)
    return nc


def _huddinge1_sub_neighbours(key_bytes, k=3, obs_keys=None):
    p = np.frombuffer(key_bytes, dtype=np.uint8).reshape(k, k)
    nbs = set()
    p_mod = p.copy()
    for r in range(k):
        for c in range(k):
            orig = p[r, c]
            for s in range(5):
                if s != orig:
                    p_mod[r, c] = s
                    ck, _ = canonical_patch_hflip(p_mod)
                    if ck != key_bytes and (obs_keys is None or ck in obs_keys):
                        nbs.add(ck)
            p_mod[r, c] = orig
    return nbs


def _slab_index_shifts(obs_keys, k=3):
    right_slabs = defaultdict(set)
    left_slabs = defaultdict(set)
    bot_slabs = defaultdict(set)
    top_slabs = defaultdict(set)
    for ck in obs_keys:
        p = np.frombuffer(ck, dtype=np.uint8).reshape(k, k)
        pf = _HFLIP_SYM[p[:, ::-1]]
        for q in (p, pf):
            right_slabs[q[:, 1:].tobytes()].add(ck)
            left_slabs[q[:, :-1].tobytes()].add(ck)
            bot_slabs[q[1:, :].tobytes()].add(ck)
            top_slabs[q[:-1, :].tobytes()].add(ck)

    shift_nb = defaultdict(set)
    for slab, ks_r in right_slabs.items():
        ks_l = left_slabs.get(slab)
        if ks_l:
            for a in ks_r:
                for b in ks_l:
                    if a != b:
                        shift_nb[a].add(b)
                        shift_nb[b].add(a)
    for slab, ks_b in bot_slabs.items():
        ks_t = top_slabs.get(slab)
        if ks_t:
            for a in ks_b:
                for b in ks_t:
                    if a != b:
                        shift_nb[a].add(b)
                        shift_nb[b].add(a)
    return shift_nb


def discover_scale_autoseed(
    images,
    scales=(1.0, 1.414, 2.0, 2.828, 4.0),
    k=3,
    pwm_size=5,
    cell_px=3,
    edge_quantile=0.80,
    min_active=3,
    min_orientations=2,
    n_null=39,
    min_support=4,
    alpha=0.05,
    top_k_pwms=8,
    workers=12,
    seed=42,
):
    """Discover scale-invariant 2D Visual Patch-PWMs across a collection of grayscale images,
    calibrated via exact 2D FFT phase-randomised null pyramids + Huddinge-1 local maxima."""
    pyramids = [
        build_isometric_pyramid(im, scales=scales, edge_quantile=edge_quantile, cell_px=cell_px)
        for im in images
    ]
    obs_counts, obs_imgs, obs_scales, obs_locs = _score_pyramids(
        pyramids, k=k, min_active=min_active, min_orientations=min_orientations, record_locs=True
    )
    if not obs_counts:
        return dict(n_images=len(images), n_observed_keys=0, n_selected_peaks=0, selected=[], visual_pwms=[])

    # Parallel exact 2D FFT phase-scrambled null pyramids
    tasks = [
        (images, scales, edge_quantile, cell_px, k, min_active, min_orientations, int(seed) + 1000 + r * 31)
        for r in range(n_null)
    ]
    if workers > 1 and n_null > 1:
        with ProcessPoolExecutor(max_workers=min(workers, n_null)) as ex:
            null_rows = list(ex.map(_null_worker, tasks))
    else:
        null_rows = [_null_worker(t) for t in tasks]

    null_sum = Counter()
    for nc in null_rows:
        null_sum.update(nc)

    D = float(n_null)
    tot_sum = Counter(obs_counts)
    tot_sum.update(null_sum)

    null_maxima = []
    for nc in null_rows:
        mx = 0
        for ck, v in nc.items():
            ex = (n_null + 1) * v - tot_sum[ck]
            if ex > mx:
                mx = ex
        null_maxima.append(mx)

    obs_exc_int = {}
    pos_keys = set()
    for ck, v in obs_counts.items():
        ex = (n_null + 1) * v - tot_sum[ck]
        if ex > 0:
            obs_exc_int[ck] = ex
            pos_keys.add(ck)

    if not pos_keys:
        return dict(n_images=len(images), n_observed_keys=len(obs_counts), n_selected_peaks=0, selected=[], visual_pwms=[])

    shift_nb = _slab_index_shifts(pos_keys, k=k)
    peaks = []
    null_max_arr = np.array(null_maxima, dtype=np.int64)
    for ck in pos_keys:
        if obs_counts[ck] < min_support:
            continue
        sc = obs_exc_int[ck]
        is_max = True
        for nb in shift_nb.get(ck, ()):
            if obs_exc_int.get(nb, 0) > sc or (obs_exc_int.get(nb, 0) == sc and nb < ck):
                is_max = False
                break
        if not is_max:
            continue
        for nb in _huddinge1_sub_neighbours(ck, k=k, obs_keys=pos_keys):
            if obs_exc_int.get(nb, 0) > sc or (obs_exc_int.get(nb, 0) == sc and nb < ck):
                is_max = False
                break
        if not is_max:
            continue
        p_emp = float(1 + np.sum(null_max_arr >= sc)) / (n_null + 1)
        if p_emp <= alpha:
            mu = null_sum.get(ck, 0) / D
            peaks.append(dict(
                key_bytes=ck,
                patch=np.frombuffer(ck, dtype=np.uint8).reshape(k, k).tolist(),
                observed=int(obs_counts[ck]),
                expected=round(mu, 3),
                excess=round(obs_counts[ck] - mu, 3),
                p=round(p_emp, 4),
                n_images=len(obs_imgs[ck]),
                scale_counts={str(round(s, 2)): int(c) for s, c in sorted(obs_scales[ck].items())},
            ))

    peaks.sort(key=lambda x: (-x["excess"], x["p"]))

    bg_counts = np.zeros(5, dtype=np.float64)
    for pyr in pyramids:
        for lv in pyr:
            vals, cnts = np.unique(lv["grid"], return_counts=True)
            for v, c in zip(vals, cnts):
                bg_counts[int(v)] += float(c)
    p_bg = (bg_counts + 1.0) / (bg_counts.sum() + 5.0)

    pad = (pwm_size - k) // 2
    visual_pwms = []
    for pk in peaks[:top_k_pwms]:
        ck = pk["key_bytes"]
        locs = obs_locs[ck]
        pwm_cnt = np.zeros((pwm_size, pwm_size, 5), dtype=np.float64)
        n_used = 0
        for im_i, lv_i, s, y, x, fl in locs:
            g = pyramids[im_i][lv_i]["grid"]
            y0, x0 = y - pad, x - pad
            if y0 < 0 or x0 < 0 or y0 + pwm_size > g.shape[0] or x0 + pwm_size > g.shape[1]:
                continue
            win = g[y0:y0 + pwm_size, x0:x0 + pwm_size]
            if fl:
                win = _HFLIP_SYM[win[:, ::-1]]
            for r in range(pwm_size):
                for c in range(pwm_size):
                    pwm_cnt[r, c, int(win[r, c])] += 1.0
            n_used += 1
        if n_used == 0:
            continue
        P = (pwm_cnt + 0.5) / (n_used + 2.5)
        W = np.log2(P / p_bg[None, None, :])
        ic_cell = np.sum(P * np.log2(P / p_bg[None, None, :]), axis=2)
        visual_pwms.append(dict(
            core_patch=pk["patch"],
            observed=pk["observed"],
            expected=pk["expected"],
            excess=pk["excess"],
            p=pk["p"],
            n_images=pk["n_images"],
            scale_counts=pk["scale_counts"],
            n_pwm_instances=n_used,
            pwm_prob=np.round(P, 3).tolist(),
            pwm_log_odds=np.round(W, 3).tolist(),
            ic_total_bits=round(float(ic_cell.sum()), 2),
            p_bg=np.round(p_bg, 4).tolist(),
        ))

    return dict(
        n_images=len(images),
        n_observed_keys=len(obs_counts),
        n_selected_peaks=len(peaks),
        selected=[{k_: v_ for k_, v_ in p.items() if k_ != "key_bytes"} for p in peaks[:25]],
        visual_pwms=visual_pwms,
    )


def scan_visual_pwm(gray, pwm_dict, scales=(1.0, 1.414, 2.0, 2.828, 4.0),
                    cell_px=3, edge_quantile=0.80, top_n=5, iou_thresh=0.35):
    """Scan a frozen Visual Patch-PWM across ALL isometric scales of a held-out image,
    with cross-scale physical bounding-box NMS (cross-scale vertical-shard deduplication)."""
    W = np.array(pwm_dict["pwm_log_odds"], dtype=np.float32)
    W_flip = W[:, ::-1, :][:, :, _HFLIP_SYM]
    psz = W.shape[0]
    pyr = build_isometric_pyramid(gray, scales=scales, edge_quantile=edge_quantile, cell_px=cell_px, min_grid=psz)

    raw_dets = []
    for lv in pyr:
        g = lv["grid"]
        s = lv["scale"]
        H, Wg = g.shape
        if H < psz or Wg < psz:
            continue
        for fl, Wuse in ((False, W), (True, W_flip)):
            sc_map = np.zeros((H - psz + 1, Wg - psz + 1), dtype=np.float32)
            for dr in range(psz):
                for dc in range(psz):
                    sc_map += Wuse[dr, dc, g[dr:dr + H - psz + 1, dc:dc + Wg - psz + 1]]
            flat_idx = np.argsort(sc_map.ravel())[::-1][:max(8, top_n * 3)]
            w_out = sc_map.shape[1]
            size_px = psz * cell_px * s
            for fi in flat_idx:
                r, c = divmod(int(fi), w_out)
                raw_dets.append((float(sc_map[r, c]), float(s), float(r * cell_px * s), float(c * cell_px * s), float(size_px), fl))

    raw_dets.sort(key=lambda x: -x[0])
    kept = []
    for det in raw_dets:
        _, _, y1, x1, sz1, _ = det
        ok = True
        for _, _, y2, x2, sz2, _ in kept:
            iy = max(0.0, min(y1 + sz1, y2 + sz2) - max(y1, y2))
            ix = max(0.0, min(x1 + sz1, x2 + sz2) - max(x1, x2))
            inter = iy * ix
            union = sz1 * sz1 + sz2 * sz2 - inter
            if union > 0 and (inter / union) >= iou_thresh:
                ok = False
                break
        if ok:
            kept.append(det)
            if len(kept) >= top_n:
                break
    return kept
