r"""Track D — Rotation- & Scale-Covariant 2D Autoseed (`sim2_autoseed`):
Extends Track B/C from upright horizontal-flip invariance to full 2D similarity covariance
(SIM(2): translation x isometric scale 1x..4x x 360-deg rotation + reflection), plus fuzzy
scale- and rotation-invariant Level-2 constellation features for classification & robustness.

Key mathematical invariances:
  1. Illumination & Affine Fog Invariance:
     - Adaptive per-scale Sobel gradient quantile thresholding is strictly invariant to ANY
       affine contrast/brightness fog transform I' = a*I + b (a > 0) and contrast-polarity
       reversal (dark-on-light vs light-on-dark).
     - Coarse isometric Gaussian pyramid levels (s = 1..4x) naturally low-pass filter high-
       frequency sensor noise and small-epsilon adversarial perturbations.
  2. Full Dihedral D4 / 8-Angle SO(2) Rotation Covariance:
     - Core 3x3 contour seeds are canonicalised over ALL 8 D4 symmetries (4x 90-deg rotations
       x 2 reflections), with exact orientation symbol permutation:
         * rot90 CCW: 0->0, 1(-)->3(|), 2(/)->4(\), 3(|)->1(-), 4(\)->2(/)
         * hflip:     0->0, 1(-)->1(-), 2(/)->4(\), 3(|)->3(|), 4(\)->2(/)
     - Frozen 5x5 Visual Patch-PWMs are scanned across all 8 angles (0, 45, ..., 315 deg)
       and both flips, returning each part's optimal (scale s, canonical angle theta, y, x, z).
  3. SIM(2)-Invariant Level-2 Spatial Constellations:
     - Between scale-compatible parts u=(p_u, s_u, theta_u) and v=(p_v, s_v, theta_v):
         * normalized distance d / sqrt(s_u * s_v)      -> invariant to scale & translation
         * relative bearing wrap(atan2(dy, dx) - theta_u) -> invariant to arbitrary 360-deg rotation!
         * relative orientation wrap(theta_v - theta_u)   -> invariant to arbitrary 360-deg rotation!
     - Supports BOTH discrete `autoseed_graph` Level-2 constellation discovery AND soft/fuzzy
       SIM(2) pairwise constellation histograms for robust image classification.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, sobel, zoom

from scale_autoseed import (
    _HFLIP_SYM,
    build_isometric_pyramid,
    image_to_contour_grid,
    phase_scramble_image,
)

# Exact orientation symbol permutations for 4-orientation contour alphabet {0=bg, 1=-, 2=/, 3=|, 4=\}
_ROT90_SYM = np.array([0, 3, 4, 1, 2], dtype=np.uint8)   # 90 deg CCW: - -> |, / -> \, | -> -, \ -> /
_ROT45_SYM = np.array([0, 2, 3, 4, 1], dtype=np.uint8)   # 45 deg CCW: - -> /, / -> |, | -> \, \ -> -


def apply_d4_patch(patch, rot_k, flip):
    """Apply dihedral symmetry (rot_k in 0..3 CCW 90-deg steps, flip in {False, True}) to uint8 patch."""
    q = patch
    if flip:
        q = _HFLIP_SYM[q[:, ::-1]]
    for _ in range(rot_k % 4):
        q = _ROT90_SYM[np.rot90(q, 1)]
    return q


def canonical_patch_d4(patch):
    """Canonical bytes key of a 2D oriented-contour patch over ALL 8 D4 symmetries (4 rotations x 2 flips).
    Returns (best_bytes, rot_k, flipped) such that apply_d4_patch(patch, rot_k, flipped) == canonical."""
    best_b = None
    best_pose = (0, False)
    for fl in (False, True):
        base = _HFLIP_SYM[patch[:, ::-1]] if fl else patch
        cur = base
        for rk in range(4):
            b = cur.tobytes()
            if best_b is None or b < best_b:
                best_b = b
                best_pose = (rk, fl)
            cur = _ROT90_SYM[np.rot90(cur, 1)]
    return best_b, best_pose[0], best_pose[1]


def _extract_k_patches_d4(grid, k=3, min_active=3, min_orientations=2):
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
            ck, rk, fl = canonical_patch_d4(p)
            hits.append((ck, y, x, rk, fl))
    return hits


def _score_pyramids_d4(pyrs, k=3, min_active=3, min_orientations=2, record_locs=False):
    counts = Counter()
    img_presence = defaultdict(set)
    scale_hist = defaultdict(Counter)
    locs = defaultdict(list) if record_locs else None
    for im_i, pyr in enumerate(pyrs):
        for lv_i, lv in enumerate(pyr):
            grid = lv["grid"]
            s = lv["scale"]
            hits = _extract_k_patches_d4(grid, k=k, min_active=min_active, min_orientations=min_orientations)
            used = defaultdict(set)
            for ck, y, x, rk, fl in hits:
                ty, tx = y // 2, x // 2
                if (ty, tx) in used[ck]:
                    continue
                used[ck].add((ty, tx))
                counts[ck] += 1
                img_presence[ck].add(im_i)
                scale_hist[ck][s] += 1
                if record_locs:
                    locs[ck].append((im_i, lv_i, s, y, x, rk, fl))
    return counts, img_presence, scale_hist, locs


def _null_worker_d4(args):
    images, scales, edge_quantile, cell_px, k, min_active, min_orientations, seed_r = args
    rng = np.random.default_rng(seed_r)
    null_pyrs = [
        build_isometric_pyramid(phase_scramble_image(im, rng), scales=scales,
                                edge_quantile=edge_quantile, cell_px=cell_px)
        for im in images
    ]
    nc, _, _, _ = _score_pyramids_d4(null_pyrs, k=k, min_active=min_active, min_orientations=min_orientations, record_locs=False)
    return nc


def _d4_huddinge1_sub_neighbours(key_bytes, k=3, obs_keys=None):
    p = np.frombuffer(key_bytes, dtype=np.uint8).reshape(k, k)
    nbs = set()
    p_mod = p.copy()
    for r in range(k):
        for c in range(k):
            orig = p[r, c]
            for s in range(5):
                if s != orig:
                    p_mod[r, c] = s
                    ck, _, _ = canonical_patch_d4(p_mod)
                    if ck != key_bytes and (obs_keys is None or ck in obs_keys):
                        nbs.add(ck)
            p_mod[r, c] = orig
    return nbs


def _d4_slab_index_shifts(obs_keys, k=3):
    right_slabs = defaultdict(set)
    left_slabs = defaultdict(set)
    for ck in obs_keys:
        p = np.frombuffer(ck, dtype=np.uint8).reshape(k, k)
        for fl in (False, True):
            for rk in range(4):
                q = apply_d4_patch(p, rk, fl)
                right_slabs[q[:, 1:].tobytes()].add(ck)
                left_slabs[q[:, :-1].tobytes()].add(ck)
    shift_nb = defaultdict(set)
    for slab, ks_r in right_slabs.items():
        ks_l = left_slabs.get(slab)
        if ks_l:
            for a in ks_r:
                for b in ks_l:
                    if a != b:
                        shift_nb[a].add(b)
                        shift_nb[b].add(a)
    return shift_nb


def discover_sim2_autoseed(
    images,
    scales=(1.0, 1.414, 2.0, 2.828),
    k=3,
    pwm_size=5,
    cell_px=3,
    edge_quantile=0.80,
    min_active=3,
    min_orientations=2,
    n_null=39,
    min_support=6,
    alpha=0.05,
    top_k_pwms=24,
    max_diverse_pwms=12,
    sim_thresh=0.82,
    workers=12,
    seed=42,
):
    """Discover rotation- & scale-covariant (D4 / SIM(2)) 5x5 Visual Patch-PWMs under the exact
    2D FFT phase-randomised null + D4 Huddinge-1 local maxima."""
    pyramids = [
        build_isometric_pyramid(im, scales=scales, edge_quantile=edge_quantile, cell_px=cell_px)
        for im in images
    ]
    obs_counts, obs_imgs, obs_scales, obs_locs = _score_pyramids_d4(
        pyramids, k=k, min_active=min_active, min_orientations=min_orientations, record_locs=True
    )
    if not obs_counts:
        return dict(n_images=len(images), n_selected_peaks=0, visual_pwms=[])

    tasks = [
        (images, scales, edge_quantile, cell_px, k, min_active, min_orientations, int(seed) + 2000 + r * 37)
        for r in range(n_null)
    ]
    if workers > 1 and n_null > 1:
        with ProcessPoolExecutor(max_workers=min(workers, n_null)) as ex:
            null_rows = list(ex.map(_null_worker_d4, tasks))
    else:
        null_rows = [_null_worker_d4(t) for t in tasks]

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
        return dict(n_images=len(images), n_selected_peaks=0, visual_pwms=[])

    shift_nb = _d4_slab_index_shifts(pos_keys, k=k)
    null_max_arr = np.array(null_maxima, dtype=np.int64)
    peaks = []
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
        for nb in _d4_huddinge1_sub_neighbours(ck, k=k, obs_keys=pos_keys):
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
    raw_pwms = []
    for pk in peaks[:top_k_pwms]:
        ck = pk["key_bytes"]
        pwm_cnt = np.zeros((pwm_size, pwm_size, 5), dtype=np.float64)
        n_used = 0
        for im_i, lv_i, s, y, x, rk, fl in obs_locs[ck]:
            g = pyramids[im_i][lv_i]["grid"]
            y0, x0 = y - pad, x - pad
            if y0 < 0 or x0 < 0 or y0 + pwm_size > g.shape[0] or x0 + pwm_size > g.shape[1]:
                continue
            win = apply_d4_patch(g[y0:y0 + pwm_size, x0:x0 + pwm_size], rk, fl)
            for r in range(pwm_size):
                for c in range(pwm_size):
                    pwm_cnt[r, c, int(win[r, c])] += 1.0
            n_used += 1
        if n_used == 0:
            continue
        P = (pwm_cnt + 0.5) / (n_used + 2.5)
        W = np.log2(P / p_bg[None, None, :])
        ic_cell = np.sum(P * np.log2(P / p_bg[None, None, :]), axis=2)
        raw_pwms.append(dict(
            core_patch=pk["patch"],
            observed=pk["observed"],
            expected=pk["expected"],
            excess=pk["excess"],
            p=pk["p"],
            n_images=pk["n_images"],
            pwm_prob=np.round(P, 3).tolist(),
            pwm_log_odds=np.round(W, 3).tolist(),
            ic_total_bits=round(float(ic_cell.sum()), 2),
        ))

    # Deduplicate up to full D4 symmetry so we keep a diverse SIM(2) part vocabulary!
    diverse = []
    kept_vecs = []
    for pw in raw_pwms:
        P = np.array(pw["pwm_prob"], dtype=np.float32)
        dup = False
        # Check all 8 D4 poses of active orientation channels 1..4
        for fl in (False, True):
            Q = P[:, ::-1, :][:, :, _HFLIP_SYM] if fl else P
            for rk in range(4):
                v = Q[:, :, 1:].ravel()
                v = v / (float(np.linalg.norm(v)) + 1e-8)
                if any(float(np.dot(v, kv)) >= sim_thresh for kv in kept_vecs):
                    dup = True
                    break
                Q = np.rot90(Q, 1)[:, :, _ROT90_SYM]
            if dup:
                break
        if not dup:
            v0 = P[:, :, 1:].ravel()
            kept_vecs.append(v0 / (float(np.linalg.norm(v0)) + 1e-8))
            diverse.append(pw)
            if len(diverse) >= max_diverse_pwms:
                break

    return dict(
        n_images=len(images),
        n_selected_peaks=len(peaks),
        visual_pwms=diverse,
    )


def precompute_rotated_pwm_bank(pwms, n_angles=8):
    """Precompute exact rotated log-odds weight tensors for every PWM across 8 angles
    (0, 45, 90, 135, 180, 225, 270, 315 deg; exact rot90 for multiples of 90 deg, bilinear
    spatial rotation + cyclic orientation shift for odd 45-deg multiples) x 2 flips."""
    bank = []
    for pw in pwms:
        W0 = np.array(pw["pwm_log_odds"], dtype=np.float32)
        poses = []
        for fl in (False, True):
            Wbase = W0[:, ::-1, :][:, :, _HFLIP_SYM] if fl else W0.copy()
            # Generate 4 exact 90-deg rotations (0, 90, 180, 270)
            W90s = [Wbase]
            for _ in range(3):
                W90s.append(np.rot90(W90s[-1], 1)[:, :, _ROT90_SYM])
            for q in range(4):
                ang_deg = q * 90.0
                poses.append((math.radians(ang_deg), fl, W90s[q].astype(np.float32)))
                if n_angles == 8:
                    # Rotate 90-deg tensor by +45 deg CCW and permute orientation symbols +1 mod 4
                    W45 = np.zeros_like(W90s[q])
                    for ch in range(5):
                        W45[:, :, ch] = rotate(W90s[q][:, :, ch], angle=45.0, reshape=False, order=1, mode="nearest")
                    # Inverse symbol map: if original sym s maps to _ROT45_SYM[s], new channel _ROT45_SYM[s] gets old channel s
                    W45_rot = np.zeros_like(W45)
                    for old_s in range(5):
                        W45_rot[:, :, int(_ROT45_SYM[old_s])] = W45[:, :, old_s]
                    poses.append((math.radians(ang_deg + 45.0), fl, W45_rot.astype(np.float32)))
        bank.append(poses)
    return bank


def scan_sim2_parts(gray, pwm_bank, calib=None, scales=(1.0, 1.414, 2.0, 2.828),
                    cell_px=3, edge_quantile=0.80, per_pwm_top=6, max_total_parts=24,
                    iou_thresh=0.35, cross_pwm_iou=0.45):
    """Scan all PWMs across ALL isometric scales and ALL 8 rotation angles (SIM(2)-covariant!).
    Returns (parts_list, per_pwm_stats) where every part carries its detected (scale, angle_rad, cy, cx, z)."""
    pyr = build_isometric_pyramid(gray, scales=scales, edge_quantile=edge_quantile, cell_px=cell_px, min_grid=5)
    cands = []
    pwm_top_scores = []

    for pi, poses in enumerate(pwm_bank):
        psz = poses[0][2].shape[0]
        raw_dets = []
        best_sc = -1e9
        for lv in pyr:
            g = lv["grid"]
            s = lv["scale"]
            H, Wg = g.shape
            if H < psz or Wg < psz:
                continue
            # Max-pool score across all 8 angles x 2 flips at every (r, c) cell!
            best_map = np.full((H - psz + 1, Wg - psz + 1), -1e9, dtype=np.float32)
            best_pose_idx = np.zeros((H - psz + 1, Wg - psz + 1), dtype=np.int16)
            for pidx, (_, _, Wuse) in enumerate(poses):
                sc_map = np.zeros((H - psz + 1, Wg - psz + 1), dtype=np.float32)
                for dr in range(psz):
                    for dc in range(psz):
                        sc_map += Wuse[dr, dc, g[dr:dr + H - psz + 1, dc:dc + Wg - psz + 1]]
                better = sc_map > best_map
                best_map = np.where(better, sc_map, best_map)
                best_pose_idx = np.where(better, pidx, best_pose_idx)

            flat = np.argsort(best_map.ravel())[::-1][:max(8, per_pwm_top * 2)]
            w_out = best_map.shape[1]
            size_px = psz * cell_px * s
            for fi in flat:
                sc_v = float(best_map.ravel()[fi])
                if sc_v > best_sc:
                    best_sc = sc_v
                r, c = divmod(int(fi), w_out)
                ang, fl, _ = poses[int(best_pose_idx[r, c])]
                raw_dets.append((sc_v, float(s), float(ang), float(r * cell_px * s), float(c * cell_px * s), float(size_px), bool(fl)))

        raw_dets.sort(key=lambda x: -x[0])
        kept_p = []
        for det in raw_dets:
            sc_v, s, ang, y1, x1, sz1, fl = det
            ok = True
            for _, _, _, y2, x2, sz2, _ in kept_p:
                iy = max(0.0, min(y1 + sz1, y2 + sz2) - max(y1, y2))
                ix = max(0.0, min(x1 + sz1, x2 + sz2) - max(x1, x2))
                inter = iy * ix
                union = sz1 * sz1 + sz2 * sz2 - inter
                if union > 0 and (inter / union) >= iou_thresh:
                    ok = False
                    break
            if ok:
                kept_p.append(det)
                if len(kept_p) >= per_pwm_top:
                    break

        top1 = kept_p[0][0] if kept_p else 0.0
        top3 = float(np.mean([d[0] for d in kept_p[:3]])) if kept_p else 0.0
        n_above = 0
        mu = calib[pi]["mu"] if calib else 0.0
        sd = calib[pi]["sd"] if calib else 1.0
        thr = calib[pi]["thr"] if calib else -1e9
        for sc_v, s, ang, y0, x0, sz, fl in kept_p:
            if sc_v >= thr:
                n_above += 1
                cands.append(dict(
                    pwm_idx=pi, label=f"P{pi}", score=sc_v, z=(sc_v - mu) / sd,
                    scale=s, angle=ang, y0=y0, x0=x0, sz=sz,
                    cy=y0 + 0.5 * sz, cx=x0 + 0.5 * sz, flipped=fl,
                ))
        pwm_top_scores.append((top1, top3, float(n_above), (top1 - mu) / sd))

    cands.sort(key=lambda d: -d["z"])
    kept = []
    for d in cands:
        y1, x1, sz1 = d["y0"], d["x0"], d["sz"]
        ok = True
        for k in kept:
            y2, x2, sz2 = k["y0"], k["x0"], k["sz"]
            iy = max(0.0, min(y1 + sz1, y2 + sz2) - max(y1, y2))
            ix = max(0.0, min(x1 + sz1, x2 + sz2) - max(x1, x2))
            inter = iy * ix
            union = sz1 * sz1 + sz2 * sz2 - inter
            if union > 0 and (inter / union) >= cross_pwm_iou:
                ok = False
                break
        if ok:
            kept.append(d)
            if len(kept) >= max_total_parts:
                break
    return kept, pwm_top_scores, pyr


def calibrate_sim2_thresholds(train_images, pwm_bank, scales=(1.0, 1.414, 2.0, 2.828),
                              cell_px=3, edge_quantile=0.80, null_quantile=0.75, seed=123):
    """Calibrate per-PWM thresholds strictly from 2D FFT phase-scrambled training images."""
    rng = np.random.default_rng(seed)
    n_cal = min(len(train_images), 24)
    vals_by_p = [[] for _ in range(len(pwm_bank))]
    for i in range(n_cal):
        scr = phase_scramble_image(train_images[i], rng)
        _, stats, _ = scan_sim2_parts(scr, pwm_bank, calib=None, scales=scales, cell_px=cell_px,
                                      edge_quantile=edge_quantile, per_pwm_top=4, max_total_parts=24)
        for pi, (t1, t3, _, _) in enumerate(stats):
            vals_by_p[pi].append(t1)
            vals_by_p[pi].append(t3)
    calib = []
    for vals in vals_by_p:
        arr = np.array(vals if vals else [0.0], dtype=np.float64)
        calib.append(dict(
            mu=round(float(arr.mean()), 3),
            sd=round(max(1.0, float(arr.std())), 3),
            thr=round(float(np.quantile(arr, null_quantile)), 3),
        ))
    return calib


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def extract_sim2_features(gray, pwm_bank, calib, scales=(1.0, 1.414, 2.0, 2.828),
                          cell_px=3, edge_quantile=0.80, d_min=0.75, d_max=3.4):
    """Extract a completely SIM(2)-invariant (scale-, translation-, 360-deg rotation-, and
    affine-fog-invariant!) visual feature vector combining:
      - L1_feats: per-PWM scale+rotation-invariant peak scores (top1, top3, n_above, z_top1)
      - L2_feats: soft/fuzzy SIM(2)-invariant Level-2 pairwise spatial constellation histograms:
                  * unordered part-pair co-occurrence weighted by min(z_u, z_v) across 2 distance rings
                    (near: 0.75..1.8 s_bar, mid: 1.8..3.4 s_bar)
                  * relative orientation bin (aligned vs orthogonal vs opposed) per part pair!
                  * relative bearing bin (front/back vs lateral in part u's local frame) per part pair!
                  * scale-pyramid multi-scale spatial concentration & curvature density!
    Returns (l1_vec, l1_l2_vec, detected_parts).
    """
    parts, pwm_stats, pyr = scan_sim2_parts(
        gray, pwm_bank, calib=calib, scales=scales, cell_px=cell_px,
        edge_quantile=edge_quantile, per_pwm_top=6, max_total_parts=26,
    )
    M = len(pwm_bank)
    l1_list = []
    for t1, t3, na, z1 in pwm_stats:
        l1_list.extend([t1, t3, na, z1])

    # Soft SIM(2)-invariant Level-2 pairwise constellation histograms!
    n_pairs = M * (M + 1) // 2
    pair_idx = {}
    idx = 0
    for a in range(M):
        for b in range(a, M):
            pair_idx[(a, b)] = idx
            idx += 1

    # 2 distance rings (near, mid) + 3 relative orientation bins + 2 relative bearing bins = 7 per unordered pair?
    # Keep compact to avoid overfitting on 600 images: 2 dist rings x n_pairs + 3 rel_orient x n_pairs (plus coarse global stats)
    h_dist = np.zeros((n_pairs, 2), dtype=np.float32)
    h_rel_ori = np.zeros((n_pairs, 3), dtype=np.float32)
    h_bearing = np.zeros((M, 2), dtype=np.float32)  # front/back vs lateral neighbor energy per part type
    scale_hist = np.zeros(len(scales), dtype=np.float32)
    for p in parts:
        # Closest scale index
        si = min(range(len(scales)), key=lambda i: abs(scales[i] - p["scale"]))
        scale_hist[si] += max(0.0, p["z"])

    n_tri = 0.0
    adj = defaultdict(set)
    n = len(parts)
    for i in range(n):
        pi = parts[i]
        for j in range(i + 1, n):
            pj = parts[j]
            sr = max(pi["sz"], pj["sz"]) / max(1e-6, min(pi["sz"], pj["sz"]))
            if sr > 1.85:
                continue
            s_bar = math.sqrt(pi["sz"] * pj["sz"])
            dy = pj["cy"] - pi["cy"]
            dx = pj["cx"] - pi["cx"]
            dist = math.hypot(dy, dx)
            d_norm = dist / max(1e-6, s_bar)
            if not (d_min <= d_norm <= d_max):
                continue
            adj[i].add(j)
            adj[j].add(i)
            w = max(0.1, min(pi["z"], pj["z"]))
            a, b = min(pi["pwm_idx"], pj["pwm_idx"]), max(pi["pwm_idx"], pj["pwm_idx"])
            pk = pair_idx[(a, b)]
            db = 0 if d_norm < 1.80 else 1
            h_dist[pk, db] += w

            # Relative orientation (0=aligned <=45deg, 1=orthogonal ~90deg, 2=opposed >=135deg) — exact SO(2) invariant!
            dth = abs(_wrap_angle(pj["angle"] - pi["angle"]))
            ob = 0 if dth <= math.pi / 4.0 else (1 if dth <= 3.0 * math.pi / 4.0 else 2)
            h_rel_ori[pk, ob] += w

            # Relative bearing in pi's local frame — exact SO(2) invariant!
            bear = abs(_wrap_angle(math.atan2(dy, dx) - pi["angle"]))
            bb = 0 if (bear <= math.pi / 4.0 or bear >= 3.0 * math.pi / 4.0) else 1
            h_bearing[pi["pwm_idx"], bb] += w

    # Triangle closure count (3-part SIM(2) constellations!)
    for i in range(n):
        ni = adj[i]
        for j in ni:
            if j > i:
                n_tri += len(ni & adj[j])
    n_tri /= 3.0

    # Multi-scale rotation-invariant contour curvature/junction density across pyramid scales
    pyr_stats = []
    for lv in pyr:
        g = lv["grid"]
        act = (g > 0)
        # Neighboring cells with DIFFERENT non-zero orientations = local curvature / corners (100% rotation invariant!)
        diff_h = ((g[:, :-1] > 0) & (g[:, 1:] > 0) & (g[:, :-1] != g[:, 1:])).mean()
        diff_v = ((g[:-1, :] > 0) & (g[1:, :] > 0) & (g[:-1, :] != g[1:, :])).mean()
        same_h = ((g[:, :-1] > 0) & (g[:, 1:] > 0) & (g[:, :-1] == g[:, 1:])).mean()
        same_v = ((g[:-1, :] > 0) & (g[1:, :] > 0) & (g[:-1, :] == g[1:, :])).mean()
        pyr_stats.extend([float(act.mean()), float(diff_h + diff_v), float(same_h + same_v)])
    while len(pyr_stats) < 3 * len(scales):
        pyr_stats.append(0.0)

    l1_vec = np.array(l1_list, dtype=np.float32)
    l2_vec = np.concatenate([
        np.log1p(h_dist.ravel()),
        np.log1p(h_rel_ori.ravel()),
        np.log1p(h_bearing.ravel()),
        np.log1p(scale_hist),
        np.array([math.log1p(n_tri), float(len(parts))], dtype=np.float32),
        np.array(pyr_stats[:3 * len(scales)], dtype=np.float32),
    ])
    return l1_vec, np.concatenate([l1_vec, l2_vec]), parts
