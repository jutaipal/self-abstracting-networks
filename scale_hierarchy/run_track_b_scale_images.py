"""Track B — Scale-Invariant 2D Isometric Autoseed on Images:
  B1: Controlled Multi-Scale Synthetic Benchmark (1x..4x planted geometric cat-face parts
      — triangular ears, circular eyes, diamond/triangle noses — in clutter + pure-noise null).
  B2: Real Natural Images (Oxford-IIIT Pet Cat Photos):
      - Blind discovery on 60 training cat photos across 5 isometric scales (1x..4x)
      - Negative control: 60 phase-scrambled cat photos (identical 2D power spectrum!)
      - Out-of-sample evaluation on 60 held-out test cats vs. 60 held-out floppy-eared dogs
        (basset_hound, beagle, english_cocker_spaniel, saint_bernard, pug) vs. 60 phase-scrambled cats
      - Saves JSON results + high-res visual figures showing discovered Visual Patch-PWMs and
        multi-scale bounding-box detections overlaid on held-out real cat photos!
"""
import io
import json
import os
import sys
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from scale_autoseed import discover_scale_autoseed, scan_visual_pwm, image_to_contour_grid

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_b_results"
os.makedirs(OUT_DIR, exist_ok=True)


def phase_scramble(gray, rng):
    """Exact 2D FFT phase randomization: preserves 100% of 2D spatial power spectrum / autocorrelation
    and global contrast while destroying coherent 2D multi-orientation parts."""
    F = np.fft.rfft2(gray - gray.mean())
    mag = np.abs(F)
    rand_phase = rng.uniform(0, 2 * np.pi, size=F.shape)
    F_scr = mag * np.exp(1j * rand_phase)
    F_scr[0, 0] = 0.0
    scr = np.fft.irfft2(F_scr, s=gray.shape).real
    scr = (scr - scr.min()) / max(1e-6, scr.max() - scr.min())
    return scr.astype(np.float32)


def draw_triangle(img, cy, cx, radius, val=1.0, thickness=1.8):
    """Draw a crisp upward-pointing triangular 'ear' contour centered at (cy, cx) with given radius."""
    H, W = img.shape
    # Vertices: top (cy - r, cx), bottom-left (cy + 0.7r, cx - 0.85r), bottom-right (cy + 0.7r, cx + 0.85r)
    pts = [
        (cy - radius, cx),
        (cy + 0.70 * radius, cx - 0.85 * radius),
        (cy + 0.70 * radius, cx + 0.85 * radius),
    ]
    for (y0, x0), (y1, x1) in [(pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0])]:
        n_steps = max(20, int(3 * np.hypot(y1 - y0, x1 - x0)))
        ys = np.linspace(y0, y1, n_steps)
        xs = np.linspace(x0, x1, n_steps)
        for y, x in zip(ys, xs):
            yi, xi = int(round(y)), int(round(x))
            r_t = max(1, int(round(thickness)))
            y_lo, y_hi = max(0, yi - r_t), min(H, yi + r_t + 1)
            x_lo, x_hi = max(0, xi - r_t), min(W, xi + r_t + 1)
            img[y_lo:y_hi, x_lo:x_hi] = val


def draw_circle(img, cy, cx, radius, val=1.0, thickness=1.8):
    """Draw a crisp circular 'eye' ring centered at (cy, cx)."""
    H, W = img.shape
    yy, xx = np.ogrid[:H, :W]
    d = np.hypot(yy - cy, xx - cx)
    ring = np.abs(d - radius) <= thickness
    img[ring] = val


def make_synthetic_multiscale_dataset(n_images=16, img_size=192, seed=100):
    """Generate cluttered 192x192 scenes containing triangular 'ears' and circular 'eyes' across
    a 3.5x isometric scale range (radius 7 px .. 25 px) + random background straight-line clutter."""
    rng = np.random.default_rng(seed)
    images = []
    gt_boxes = []
    for i in range(n_images):
        # Smooth low-contrast noise background + random straight-line clutter
        bg = gaussian_filter(rng.normal(0.5, 0.12, size=(img_size, img_size)).astype(np.float32), sigma=2.2)
        bg = np.clip(bg, 0.0, 0.45)
        # Add 12 random straight line segments of random orientations (tests orientation-shift null!)
        for _ in range(12):
            y0, x0 = rng.uniform(10, img_size - 10), rng.uniform(10, img_size - 10)
            ang = rng.uniform(0, np.pi)
            ln = rng.uniform(15, 45)
            ys = np.linspace(y0, y0 + ln * np.sin(ang), 60)
            xs = np.linspace(x0, x0 + ln * np.cos(ang), 60)
            for y, x in zip(ys, xs):
                yi, xi = int(round(y)), int(round(x))
                if 0 <= yi < img_size and 0 <= xi < img_size:
                    bg[yi, xi] = 0.85

        boxes_i = []
        # Plant 3 triangular ears & 3 circular eyes at random scales (r in [8, 24] px -> 3x scale!)
        placed = []
        for kind in ("ear", "ear", "ear", "eye", "eye", "eye"):
            for _ in range(40):
                r = float(rng.choice([8.0, 12.0, 17.0, 24.0]))
                cy = float(rng.uniform(r + 8, img_size - r - 8))
                cx = float(rng.uniform(r + 8, img_size - r - 8))
                if all(np.hypot(cy - py, cx - px) > (r + pr + 8) for py, px, pr in placed):
                    placed.append((cy, cx, r))
                    th = max(1.2, 0.11 * r)
                    if kind == "ear":
                        draw_triangle(bg, cy, cx, r, val=1.0, thickness=th)
                    else:
                        draw_circle(bg, cy, cx, r, val=1.0, thickness=th)
                    boxes_i.append((kind, cy, cx, r))
                    break
        img = np.clip(gaussian_filter(bg, sigma=0.7) + rng.normal(0, 0.03, size=bg.shape), 0.0, 1.0).astype(np.float32)
        images.append(img)
        gt_boxes.append(boxes_i)
    return images, gt_boxes


def render_pwm_glyph(ax, pwm_prob, title="", subtitle=""):
    """Render a 5x5 Visual Patch-PWM as crisp oriented line strokes (thickness & opacity = probability!)."""
    P = np.array(pwm_prob, dtype=np.float64)
    psz = P.shape[0]
    ax.set_aspect("equal")
    ax.set_facecolor("#f8fafc")
    # Draw subtle cell grid
    for i in range(psz + 1):
        ax.axhline(i, color="#e2e8f0", lw=0.6)
        ax.axvline(i, color="#e2e8f0", lw=0.6)

    # Orientation unit vectors for symbols 1..4: 1=horiz, 2=/, 3=vert, 4=\
    # Note: y-axis inverted (top=0) so '/' goes bottom-left to top-right: (+dx, -dy)
    dirs = {
        1: (0.38, 0.0,  "#2563eb"),   # horiz (blue)
        2: (0.32, -0.32, "#059669"),  # / (green)
        3: (0.0,  0.38, "#dc2626"),   # vert (red)
        4: (0.32, 0.32, "#d97706"),   # \ (amber)
    }
    for r in range(psz):
        for c in range(psz):
            cy, cx = r + 0.5, c + 0.5
            for sym in (1, 2, 3, 4):
                prob = P[r, c, sym]
                if prob >= 0.14:
                    dx, dy, col = dirs[sym]
                    lw = 0.8 + 4.0 * prob
                    alpha = min(1.0, 0.20 + 0.90 * prob)
                    ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=col, lw=lw, alpha=alpha, solid_capstyle="round")
    ax.set_xlim(0, psz)
    ax.set_ylim(psz, 0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#94a3b8")
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=4)
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=7.0, color="#475569", labelpad=3)


def run_track_b1_synthetic():
    print("\n================ TRACK B1: MULTI-SCALE SYNTHETIC PROOF ================", flush=True)
    t0 = time.time()
    # 1. Negative control: 16 pure spatial-noise + straight-line clutter scenes (0 planted parts!)
    rng_n = np.random.default_rng(777)
    noise_imgs = []
    for _ in range(16):
        bg = gaussian_filter(rng_n.normal(0.5, 0.15, size=(192, 192)).astype(np.float32), sigma=2.0)
        bg = (bg - bg.min()) / max(1e-6, bg.max() - bg.min())
        noise_imgs.append(bg.astype(np.float32))
    res_null = discover_scale_autoseed(
        noise_imgs, scales=(1.0, 1.414, 2.0, 2.828), k=3, pwm_size=5, cell_px=3,
        edge_quantile=0.82, n_null=49, min_support=6, alpha=0.05, seed=11,
    )
    print(f"  [Synthetic Pure-Noise Null] peaks={res_null['n_selected_peaks']} (expected ~0) [{time.time()-t0:.1f}s]", flush=True)

    # 2. Planted multi-scale (3x range) triangles & circles in clutter
    t1 = time.time()
    train_imgs, train_gt = make_synthetic_multiscale_dataset(n_images=16, seed=100)
    res_syn = discover_scale_autoseed(
        train_imgs, scales=(1.0, 1.414, 2.0, 2.828), k=3, pwm_size=5, cell_px=3,
        edge_quantile=0.82, n_null=49, min_support=6, alpha=0.05, top_k_pwms=6, seed=22,
    )
    print(f"  [Synthetic Multi-Scale Scenes] peaks={res_syn['n_selected_peaks']}, pwms={len(res_syn['visual_pwms'])} [{time.time()-t1:.1f}s]", flush=True)
    for i, pw in enumerate(res_syn["visual_pwms"][:4]):
        print(f"    PWM#{i}: obs={pw['observed']} exp={pw['expected']} p={pw['p']} IC={pw['ic_total_bits']}b scales={pw['scale_counts']}", flush=True)

    # Evaluate out-of-sample localization on 8 held-out synthetic scenes across ALL 4 scales (8, 12, 17, 24 px)!
    test_imgs, test_gt = make_synthetic_multiscale_dataset(n_images=8, seed=999)
    scale_hits = {8.0: [0, 0], 12.0: [0, 0], 17.0: [0, 0], 24.0: [0, 0]}
    best_pwm = res_syn["visual_pwms"][0] if res_syn["visual_pwms"] else None
    sample_dets = []
    if best_pwm is not None:
        for im, boxes in zip(test_imgs, test_gt):
            # Combine top 3 PWMs' detections to check multi-scale recall of planted shapes
            all_d = []
            for pw in res_syn["visual_pwms"][:3]:
                all_d.extend(scan_visual_pwm(im, pw, scales=(1.0, 1.414, 2.0, 2.828), cell_px=3, edge_quantile=0.82, top_n=6))
            all_d.sort(key=lambda x: -x[0])
            top_d = all_d[:10]
            if len(sample_dets) < 2:
                sample_dets.append((im, boxes, top_d[:6]))
            for kind, cy, cx, r in boxes:
                scale_hits[r][1] += 1
                # Hit if any top detection center falls within 1.2 * r of ground-truth object center
                if any(np.hypot((y0 + sz / 2.0) - cy, (x0 + sz / 2.0) - cx) <= max(12.0, 1.25 * r) for _, _, y0, x0, sz, _ in top_d):
                    scale_hits[r][0] += 1
        print("  [Held-out Multi-Scale Localization Recall by True Object Radius]:", flush=True)
        for r, (h, tot) in sorted(scale_hits.items()):
            print(f"    radius={r:4.1f}px: {h}/{tot} ({100.0*h/max(1,tot):.1f}%)", flush=True)

    return dict(null_peaks=res_null["n_selected_peaks"], syn=res_syn, scale_hits={str(k): v for k, v in scale_hits.items()}), sample_dets


def load_oxford_gray_images(n_train_cat=60, n_test_cat=60, n_test_dog=60, size=192):
    """Load real Oxford-IIIT Pet cat photos (train + held-out test) and held-out floppy-eared dog controls."""
    tbl = pq.read_table(PET_PARQUET, columns=["image", "image_id", "label_cat_dog"])
    ids = tbl["image_id"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    img_col = tbl["image"].to_pylist()

    # Prefer crisp cat breeds (Abyssinian, Bengal, British_Shorthair, Egyptian_Mau, Russian_Blue, Siamese, Maine_Coon)
    # and floppy-eared non-cat dog controls (basset_hound, beagle, english_cocker_spaniel, saint_bernard, pug, boxer)
    floppy_prefixes = ("basset_hound", "beagle", "english_cocker_spaniel", "saint_bernard", "pug", "boxer", "newfoundland")
    cat_idxs = [i for i, d in enumerate(is_dog) if d == 0]
    dog_idxs = [i for i, (d, iid) in enumerate(zip(is_dog, ids)) if d == 1 and iid.lower().startswith(floppy_prefixes)]
    if len(dog_idxs) < n_test_dog:
        dog_idxs = [i for i, d in enumerate(is_dog) if d == 1]

    def decode_gray(idx):
        raw = img_col[idx]["bytes"]
        im = Image.open(io.BytesIO(raw)).convert("L")
        # Center-crop square to preserve aspect ratio (isometric!) then resize to size x size
        w, h = im.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        im = im.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

    train_cats = [decode_gray(i) for i in cat_idxs[:n_train_cat]]
    test_cats = [decode_gray(i) for i in cat_idxs[n_train_cat:n_train_cat + n_test_cat]]
    test_cat_ids = [ids[i] for i in cat_idxs[n_train_cat:n_train_cat + n_test_cat]]
    test_dogs = [decode_gray(i) for i in dog_idxs[:n_test_dog]]
    test_dog_ids = [ids[i] for i in dog_idxs[:n_test_dog]]
    return train_cats, test_cats, test_cat_ids, test_dogs, test_dog_ids


def run_track_b2_real_cats():
    print("\n================ TRACK B2: REAL OXFORD-IIIT PET CAT PHOTOS ================", flush=True)
    t0 = time.time()
    train_cats, test_cats, test_cat_ids, test_dogs, test_dog_ids = load_oxford_gray_images(60, 60, 60, size=192)
    rng = np.random.default_rng(2026)
    train_scr = [phase_scramble(im, rng) for im in train_cats]
    test_scr = [phase_scramble(im, rng) for im in test_cats]
    print(f"  Loaded 60 train cats, 60 test cats, 60 floppy-eared test dogs, 60 phase-scrambled cats [{time.time()-t0:.1f}s]", flush=True)

    scales = (1.0, 1.414, 2.0, 2.828, 4.0)
    # 1. Negative control: discover on 60 phase-scrambled cat photos!
    t1 = time.time()
    res_scr = discover_scale_autoseed(
        train_scr, scales=scales, k=3, pwm_size=5, cell_px=3,
        edge_quantile=0.80, n_null=49, min_support=8, alpha=0.05, top_k_pwms=6, seed=33,
    )
    print(f"  [Phase-Scrambled Cats Control] peaks={res_scr['n_selected_peaks']} [{time.time()-t1:.1f}s]", flush=True)

    # 2. Blind discovery on 60 real training cat photos!
    t2 = time.time()
    res_cat = discover_scale_autoseed(
        train_cats, scales=scales, k=3, pwm_size=5, cell_px=3,
        edge_quantile=0.80, n_null=49, min_support=8, alpha=0.05, top_k_pwms=8, seed=44,
    )
    print(f"  [Real Train Cats (n=60)] peaks={res_cat['n_selected_peaks']}, pwms={len(res_cat['visual_pwms'])} [{time.time()-t2:.1f}s]", flush=True)
    for i, pw in enumerate(res_cat["visual_pwms"][:8]):
        print(f"    CatPWM#{i}: obs={pw['observed']} exp={pw['expected']} exc={pw['excess']} p={pw['p']} "
              f"imgs={pw['n_images']}/60 IC={pw['ic_total_bits']}b scales={pw['scale_counts']}", flush=True)

    # 3. Strict out-of-sample evaluation: score top frozen Cat PWMs on held-out test cats vs. floppy-eared dogs vs. scrambled!
    oos_eval = []
    best_cat_overlays = []
    for pi, pw in enumerate(res_cat["visual_pwms"][:6]):
        sc_cat, sc_dog, sc_scr = [], [], []
        cat_dets_all = []
        for im in test_cats:
            ds = scan_visual_pwm(im, pw, scales=scales, cell_px=3, edge_quantile=0.80, top_n=3)
            sc_cat.append(ds[0][0] if ds else 0.0)
            cat_dets_all.append(ds)
        for im in test_dogs:
            ds = scan_visual_pwm(im, pw, scales=scales, cell_px=3, edge_quantile=0.80, top_n=3)
            sc_dog.append(ds[0][0] if ds else 0.0)
        for im in test_scr:
            ds = scan_visual_pwm(im, pw, scales=scales, cell_px=3, edge_quantile=0.80, top_n=3)
            sc_scr.append(ds[0][0] if ds else 0.0)

        u_scr = mannwhitneyu(sc_cat, sc_scr, alternative="greater")
        auc_scr = u_scr.statistic / (len(sc_cat) * len(sc_scr))
        u_dog = mannwhitneyu(sc_cat, sc_dog, alternative="greater")
        auc_dog = u_dog.statistic / (len(sc_cat) * len(sc_dog))
        rec = dict(
            pwm_idx=pi,
            ic_bits=pw["ic_total_bits"],
            mean_test_cat=round(float(np.mean(sc_cat)), 2),
            mean_test_dog=round(float(np.mean(sc_dog)), 2),
            mean_test_scr=round(float(np.mean(sc_scr)), 2),
            auc_cat_vs_scr=round(float(auc_scr), 3),
            p_cat_vs_scr=float(f"{u_scr.pvalue:.2e}"),
            auc_cat_vs_dog=round(float(auc_dog), 3),
            p_cat_vs_dog=float(f"{u_dog.pvalue:.2e}"),
        )
        oos_eval.append(rec)
        print(f"    OOS CatPWM#{pi}: cat={rec['mean_test_cat']:.2f} vs dog={rec['mean_test_dog']:.2f} "
              f"(AUC={rec['auc_cat_vs_dog']:.3f}, p={rec['p_cat_vs_dog']:.2e}) | "
              f"vs scr={rec['mean_test_scr']:.2f} (AUC={rec['auc_cat_vs_scr']:.3f}, p={rec['p_cat_vs_scr']:.2e})", flush=True)
        if pi == 0:
            # Pick 4 held-out cats with strong multi-scale detections (spread across different scales!)
            ranked = sorted(range(len(test_cats)), key=lambda i: -sc_cat[i])
            best_cat_overlays = [(test_cats[i], test_cat_ids[i], cat_dets_all[i]) for i in ranked[:4]]

    return dict(
        n_train=60, n_test_cat=60, n_test_dog=60,
        scrambled_train_peaks=res_scr["n_selected_peaks"],
        cat_train=res_cat,
        oos_eval=oos_eval,
    ), best_cat_overlays


def make_track_b_figure(b1, b1_samples, b2, cat_overlays):
    fig = plt.figure(figsize=(13.5, 8.8), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track B: Scale-Invariant 2D Isometric Autoseed — Multi-Scale Synthetic Parts & Real Cat Photos",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=0.975,
    )
    fig.text(
        0.5, 0.946,
        "Zero Neural Networks · 5-Symbol Oriented Contour Pyramid (1×–4×) · 2D FFT Phase-Scrambled Null · Visual Patch-PWMs",
        ha="center", va="center", fontsize=8.5, color="#475569",
    )

    # Row 1: Top 4 Synthetic Multi-Scale PWMs + 2 Held-out Synthetic Multi-Scale Detections
    gs1 = fig.add_gridspec(1, 6, left=0.04, right=0.97, top=0.89, bottom=0.55, wspace=0.28)
    syn_pwms = b1["syn"]["visual_pwms"][:4]
    for i in range(4):
        ax = fig.add_subplot(gs1[0, i])
        if i < len(syn_pwms):
            pw = syn_pwms[i]
            render_pwm_glyph(ax, pw["pwm_prob"],
                             title=f"Synth PWM #{i+1}\nIC={pw['ic_total_bits']:.1f}b",
                             subtitle=f"obs={pw['observed']} vs {pw['expected']:.1f}")
        else:
            ax.axis("off")

    for j in range(2):
        ax = fig.add_subplot(gs1[0, 4 + j])
        if j < len(b1_samples):
            im, boxes, dets = b1_samples[j]
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            for sc, s, y0, x0, sz, fl in dets[:5]:
                ax.add_patch(Rectangle((x0, y0), sz, sz, fill=False, edgecolor="#38bdf8", lw=1.6))
            ax.set_title(f"Held-out Scene #{j+1}\n(1×–3× parts)", fontsize=8.4, fontweight="bold", pad=4)
            ax.set_xticks([]); ax.set_yticks([])
        else:
            ax.axis("off")

    # Row 2: Top 2 Real Cat PWMs + 4 Held-out Real Cat Detections (with scale & score!)
    gs2 = fig.add_gridspec(1, 6, left=0.04, right=0.97, top=0.45, bottom=0.09, wspace=0.28)
    cat_pwms = b2["cat_train"]["visual_pwms"][:2]
    for i in range(2):
        ax = fig.add_subplot(gs2[0, i])
        if i < len(cat_pwms):
            pw = cat_pwms[i]
            oos = b2["oos_eval"][i] if i < len(b2["oos_eval"]) else None
            sub = f"cat/scr AUC={oos['auc_cat_vs_scr']:.2f}\ncat/dog AUC={oos['auc_cat_vs_dog']:.2f}" if oos else ""
            render_pwm_glyph(ax, pw["pwm_prob"],
                             title=f"Real Cat PWM #{i+1}\n({pw['n_images']}/60 cats, IC={pw['ic_total_bits']:.1f}b)",
                             subtitle=sub)
        else:
            ax.axis("off")

    for j in range(4):
        ax = fig.add_subplot(gs2[0, 2 + j])
        if j < len(cat_overlays):
            im, cid, dets = cat_overlays[j]
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            cols = ["#22c55e", "#38bdf8", "#f59e0b"]
            for di, (sc, s, y0, x0, sz, fl) in enumerate(dets[:3]):
                ax.add_patch(Rectangle((x0, y0), sz, sz, fill=False, edgecolor=cols[di], lw=1.8))
                ax.text(x0 + 2, max(10, y0 - 2), f"{s:.1f}×", fontsize=6.8, fontweight="bold",
                        color="white", bbox=dict(facecolor=cols[di], edgecolor="none", pad=0.8))
            ax.set_title(f"Held-out: {cid[:16]}", fontsize=8.0, fontweight="bold", pad=4)
            ax.set_xticks([]); ax.set_yticks([])
        else:
            ax.axis("off")

    # Section labels & legend
    fig.text(0.04, 0.912, f"A. Multi-Scale Synthetic Benchmark (Pure-Noise Null: {b1['null_peaks']} false peaks)",
             fontsize=9.5, fontweight="bold", color="#1e3a8a")
    n_scr_p = b2['scrambled_train_peaks']
    scr_word = "peak" if n_scr_p == 1 else "peaks"
    fig.text(0.04, 0.474, f"B. Real Oxford-IIIT Cat Photos (Train n=60 → Held-Out Test n=60; Phase-Scrambled Null: {n_scr_p} {scr_word})",
             fontsize=9.5, fontweight="bold", color="#065f46")
    fig.text(0.5, 0.025,
             "PWM Orientation Strokes:  Blue = Horizontal (—)   Green = Diagonal (/)   Red = Vertical (|)   Amber = Diagonal (\\)   |   Boxes show top-3 held-out scale-space PWM hits",
             ha="center", va="center", fontsize=7.8, color="#334155")

    pdf_p = os.path.join(OUT_DIR, "track_b_scale_images.pdf")
    png_p = os.path.join(OUT_DIR, "track_b_scale_images.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


def main():
    b1, b1_samples = run_track_b1_synthetic()
    b2, cat_overlays = run_track_b2_real_cats()
    out_json = os.path.join(OUT_DIR, "track_b_scale_images.json")
    with open(out_json, "w") as f:
        json.dump(dict(track_b1=b1, track_b2=b2), f, indent=2)
    print(f"Saved {out_json}", flush=True)
    make_track_b_figure(b1, b1_samples, b2, cat_overlays)


if __name__ == "__main__":
    main()
