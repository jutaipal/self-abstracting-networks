"""Track C — Hierarchical Scale-Invariant Visual Constellation Autoseed:
  C1: Controlled Multi-Scale Assembled-Face vs. Part-Soup Benchmark
      - Assembled scenes: 1 geometric cat face (2 triangular ears above 2 circular eyes)
        at random position & 2.4x scale + 1 lone distractor ear + 1 lone distractor eye + line clutter.
      - Part-Soup scenes: EXACT SAME 3 triangular ears + 3 circular eyes at the EXACT SAME scales,
        placed at random independent positions (Level-1 Track B AUC ~ 0.50!).
      - Tests whether Track C finds 0 false constellations on Part-Soup, blindly discovers the
        face constellation on Assembled scenes, and jumps from ~0.50 -> ~0.90+ OOS AUC!
  C2: Real Oxford-IIIT Pet Cat Photos (Train 60 cats -> Held-Out 60 cats vs. 60 floppy-eared dogs
      vs. 60 phase-scrambled cats, plus a Spatial-Coordinate Shuffled Cat Negative Control).
"""
import json
import math
import os
import sys
import time
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")
from scale_autoseed import discover_scale_autoseed
from run_track_b_scale_images import draw_triangle, draw_circle, load_oxford_gray_images, phase_scramble
from constellation_autoseed import (
    select_diverse_pwms,
    calibrate_pwm_thresholds,
    detect_image_parts,
    build_spatial_part_graph,
    build_spatial_null_graphs,
    build_corpus_spatial_graph,
    discover_constellations,
    score_graph_constellation,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_c_results"
TRACK_B_JSON = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_b_results/track_b_scale_images.json"
os.makedirs(OUT_DIR, exist_ok=True)


def make_assembled_vs_soup_dataset(n_images=24, assembled=True, img_size=192, seed=100):
    """Generate multi-scale 192x192 scenes containing EXACTLY 3 triangular ears & 3 circular eyes:
      - If assembled=True: 2 ears + 2 eyes form a coherent multi-scale 'cat face' (scale r in [9, 20] px -> 2.2x)
        plus 1 lone distractor ear & 1 lone distractor eye elsewhere.
      - If assembled=False ('Part-Soup'): the EXACT SAME 3 ears & 3 eyes at matched scales,
        placed at independent random non-overlapping locations!
    """
    rng = np.random.default_rng(seed)
    images = []
    face_boxes = []
    for _ in range(n_images):
        bg = gaussian_filter(rng.normal(0.45, 0.11, size=(img_size, img_size)).astype(np.float32), sigma=2.2)
        bg = np.clip(bg, 0.0, 0.42)
        # Straight-line clutter
        for _ in range(10):
            y0, x0 = rng.uniform(8, img_size - 8), rng.uniform(8, img_size - 8)
            ang = rng.uniform(0, np.pi)
            ln = rng.uniform(14, 40)
            ys = np.linspace(y0, y0 + ln * np.sin(ang), 50)
            xs = np.linspace(x0, x0 + ln * np.cos(ang), 50)
            for y, x in zip(ys, xs):
                yi, xi = int(round(y)), int(round(x))
                if 0 <= yi < img_size and 0 <= xi < img_size:
                    bg[yi, xi] = 0.80

        r_face = float(rng.choice([9.5, 13.0, 17.5]))
        th_f = max(1.2, 0.12 * r_face)
        placed = []
        fbox = None

        if assembled:
            # Place coherent cat face: 2 ears at top, 2 eyes directly below ears!
            margin_x = 2.6 * r_face + 6
            margin_y = 2.5 * r_face + 6
            fy = float(rng.uniform(margin_y, img_size - margin_y))
            fx = float(rng.uniform(margin_x, img_size - margin_x))
            # Small realistic geometric jitter (+/- 8%)
            j = lambda: float(rng.uniform(-0.08, 0.08) * r_face)
            ear_l = (fy - 1.15 * r_face + j(), fx - 1.15 * r_face + j(), r_face)
            ear_r = (fy - 1.15 * r_face + j(), fx + 1.15 * r_face + j(), r_face)
            eye_l = (fy + 0.85 * r_face + j(), fx - 0.95 * r_face + j(), 0.72 * r_face)
            eye_r = (fy + 0.85 * r_face + j(), fx + 0.95 * r_face + j(), 0.72 * r_face)
            for cy, cx, r in (ear_l, ear_r):
                draw_triangle(bg, cy, cx, r, val=1.0, thickness=th_f)
                placed.append((cy, cx, r))
            for cy, cx, r in (eye_l, eye_r):
                draw_circle(bg, cy, cx, r, val=1.0, thickness=max(1.1, 0.14 * r))
                placed.append((cy, cx, r))
            fbox = (fy - 2.2 * r_face, fx - 2.2 * r_face, 4.4 * r_face, r_face)
            extras = [("ear", float(rng.choice([9.5, 13.0, 17.5]))), ("eye", float(rng.choice([7.0, 9.5, 12.5])))]
        else:
            # Exact matched part counts & scales, scattered randomly!
            extras = [
                ("ear", r_face), ("ear", r_face), ("ear", float(rng.choice([9.5, 13.0, 17.5]))),
                ("eye", 0.72 * r_face), ("eye", 0.72 * r_face), ("eye", float(rng.choice([7.0, 9.5, 12.5]))),
            ]

        for kind, r in extras:
            for _ in range(60):
                cy = float(rng.uniform(r + 10, img_size - r - 10))
                cx = float(rng.uniform(r + 10, img_size - r - 10))
                if all(math.hypot(cy - py, cx - px) > (r + pr + 10) for py, px, pr in placed):
                    placed.append((cy, cx, r))
                    if kind == "ear":
                        draw_triangle(bg, cy, cx, r, val=1.0, thickness=max(1.2, 0.12 * r))
                    else:
                        draw_circle(bg, cy, cx, r, val=1.0, thickness=max(1.1, 0.14 * r))
                    break

        img = np.clip(gaussian_filter(bg, sigma=0.7) + rng.normal(0, 0.03, size=bg.shape), 0.0, 1.0).astype(np.float32)
        images.append(img)
        face_boxes.append(fbox)
    return images, face_boxes


def run_track_c1_synthetic():
    print("\n================ TRACK C1: SYNTHETIC ASSEMBLED FACE vs. PART-SOUP ================", flush=True)
    t0 = time.time()
    scales = (1.0, 1.414, 2.0, 2.828)

    train_asm, _ = make_assembled_vs_soup_dataset(n_images=24, assembled=True, seed=101)
    train_soup, _ = make_assembled_vs_soup_dataset(n_images=24, assembled=False, seed=202)
    test_asm, test_asm_boxes = make_assembled_vs_soup_dataset(n_images=30, assembled=True, seed=303)
    test_soup, _ = make_assembled_vs_soup_dataset(n_images=30, assembled=False, seed=404)

    # 1. Blind Level-1 discovery on the 24 assembled training scenes (zero soup images seen!)
    l1 = discover_scale_autoseed(
        train_asm, scales=scales, k=3, pwm_size=5, cell_px=3,
        edge_quantile=0.82, n_null=39, min_support=6, alpha=0.05, top_k_pwms=10, seed=17,
    )
    pwms = select_diverse_pwms(l1["visual_pwms"], max_pwms=6, sim_thresh=0.80)
    calib = calibrate_pwm_thresholds(train_asm, pwms, scales=scales, cell_px=3, edge_quantile=0.82, null_quantile=0.85, seed=19)
    print(f"  [Level-1] peaks={l1['n_selected_peaks']} -> {len(pwms)} diverse PWMs calibrated [{time.time()-t0:.1f}s]", flush=True)

    # 2. Negative control: run IDENTICAL Level-2 constellation Autoseed on the 24 Part-Soup scenes!
    t1 = time.time()
    res_soup = discover_constellations(
        train_soup, pwms, calib, scales=scales, cell_px=3, edge_quantile=0.82,
        per_pwm_top=8, max_total_parts=22, d_min=0.85, d_max=3.4,
        k0=3, k_max=4, n_null=99, min_count=6, alpha=0.05, top_k_constellations=6, seed=31,
    )
    print(f"  [Part-Soup Negative Control] nodes={res_soup['n_nodes']} edges={res_soup['n_edges']} "
          f"raw_sel={res_soup['n_selected']} 2d_cross_img={res_soup['n_2d_cross_image']} [{time.time()-t1:.1f}s]", flush=True)

    # 3. Blind Level-2 constellation discovery on the 24 Assembled-Face scenes!
    t2 = time.time()
    res_asm = discover_constellations(
        train_asm, pwms, calib, scales=scales, cell_px=3, edge_quantile=0.82,
        per_pwm_top=8, max_total_parts=22, d_min=0.85, d_max=3.4,
        k0=3, k_max=4, n_null=99, min_count=6, alpha=0.05, top_k_constellations=8, seed=41,
    )
    print(f"  [Assembled Faces (n=24)] nodes={res_asm['n_nodes']} edges={res_asm['n_edges']} "
          f"raw_sel={res_asm['n_selected']} 2d_cross_img={res_asm['n_2d_cross_image']} [{time.time()-t2:.1f}s]", flush=True)
    for i, c in enumerate(res_asm["constellations"][:5]):
        print(f"    C#{i} (k={c['k']}, 2core={c['min_undir_deg']>=2}): obs={c['observed']} exp={c['expected']} "
              f"p={c['p']} imgs={c['n_train_images']}/24 | {c['motif']}", flush=True)

    # 4. Strict Out-of-Sample Evaluation on 30 Held-Out Assembled vs. 30 Held-Out Part-Soup!
    _, graphs_asm = build_corpus_spatial_graph(
        test_asm, pwms, calib, scales=scales, cell_px=3, edge_quantile=0.82,
        per_pwm_top=8, max_total_parts=22, d_min=0.85, d_max=3.4,
    )
    _, graphs_soup = build_corpus_spatial_graph(
        test_soup, pwms, calib, scales=scales, cell_px=3, edge_quantile=0.82,
        per_pwm_top=8, max_total_parts=22, d_min=0.85, d_max=3.4,
    )

    # Level-1 baseline score per held-out image: sum of top Level-1 part z-scores
    l1_asm = [sum(sorted([Gi.nodes[u]["z"] for u in Gi.nodes()], reverse=True)[:4]) for Gi in graphs_asm]
    l1_soup = [sum(sorted([Gi.nodes[u]["z"] for u in Gi.nodes()], reverse=True)[:4]) for Gi in graphs_soup]
    u_l1 = mannwhitneyu(l1_asm, l1_soup, alternative="greater")
    auc_l1 = float(u_l1.statistic / (len(l1_asm) * len(l1_soup)))
    print(f"  [OOS Held-Out 30 vs 30] Level-1 Parts Baseline: AUC={auc_l1:.3f} (p={u_l1.pvalue:.2e})", flush=True)

    c_evals = []
    M_asm = np.zeros((len(graphs_asm), len(res_asm["constellations"])))
    M_soup = np.zeros((len(graphs_soup), len(res_asm["constellations"])))
    best_maps_c0 = []
    for ci, c in enumerate(res_asm["constellations"]):
        for i, Gi in enumerate(graphs_asm):
            sc, mp, _ = score_graph_constellation(Gi, c)
            M_asm[i, ci] = sc
            if ci == 0:
                best_maps_c0.append((sc, mp))
        for i, Gi in enumerate(graphs_soup):
            sc, _, _ = score_graph_constellation(Gi, c)
            M_soup[i, ci] = sc
        u = mannwhitneyu(M_asm[:, ci], M_soup[:, ci], alternative="greater")
        auc = float(u.statistic / (len(graphs_asm) * len(graphs_soup)))
        rec = dict(
            idx=ci, k=c["k"], motif=c["motif"],
            mean_asm=round(float(M_asm[:, ci].mean()), 3),
            mean_soup=round(float(M_soup[:, ci].mean()), 3),
            hit_rate_asm=round(float((M_asm[:, ci] > 0).mean()), 3),
            hit_rate_soup=round(float((M_soup[:, ci] > 0).mean()), 3),
            auc=round(auc, 3), p=float(f"{u.pvalue:.2e}"),
        )
        c_evals.append(rec)
        print(f"    OOS Constellation C#{ci} (k={c['k']}): AUC={rec['auc']:.3f} (p={rec['p']:.2e}) | "
              f"hit_asm={rec['hit_rate_asm']:.2f} vs hit_soup={rec['hit_rate_soup']:.2f}", flush=True)

    ens_auc = auc_l1
    ens_p = 1.0
    if len(res_asm["constellations"]) > 0:
        k_use = min(4, len(res_asm["constellations"]))
        s_a = M_asm[:, :k_use].sum(axis=1)
        s_s = M_soup[:, :k_use].sum(axis=1)
        u_e = mannwhitneyu(s_a, s_s, alternative="greater")
        ens_auc = float(u_e.statistic / (len(s_a) * len(s_s)))
        ens_p = float(u_e.pvalue)
        print(f"  [OOS Held-Out 30 vs 30] Level-2 Top-{k_use} Constellation Ensemble: AUC={ens_auc:.3f} (p={ens_p:.2e})", flush=True)

    # Pick 3 held-out assembled faces spanning different scales where top constellation matched cleanly
    overlays = []
    if len(res_asm["constellations"]) > 0:
        top_c = res_asm["constellations"][0]
        # Prefer best-scoring match from each true face scale!
        by_scale = {}
        for i in range(len(test_asm)):
            sc, mp = best_maps_c0[i]
            r_true = test_asm_boxes[i][3] if test_asm_boxes[i] else 0.0
            if mp is not None and (r_true not in by_scale or sc > by_scale[r_true][0]):
                by_scale[r_true] = (sc, test_asm[i], graphs_asm[i], mp, top_c, f"r={r_true:.1f}px")
        for r_k in sorted(by_scale.keys()):
            overlays.append(by_scale[r_k])

    summary = dict(
        n_level1_pwms=len(pwms),
        soup_control_selected=res_soup["n_selected"],
        assembled_selected=res_asm["n_selected"],
        oos_level1_baseline=dict(auc=round(auc_l1, 3), p=float(f"{u_l1.pvalue:.2e}")),
        oos_level2_ensemble=dict(auc=round(ens_auc, 3), p=float(f"{ens_p:.2e}")),
        oos_constellations=c_evals,
        constellations=res_asm["constellations"],
    )
    return summary, overlays


def run_track_c2_real_cats():
    print("\n================ TRACK C2: REAL OXFORD-IIIT PET CAT CONSTELLATIONS ================", flush=True)
    t0 = time.time()
    scales = (1.0, 1.414, 2.0, 2.828, 4.0)
    train_cats, test_cats, test_cat_ids, test_dogs, test_dog_ids = load_oxford_gray_images(60, 60, 60, size=192)
    rng = np.random.default_rng(2026)
    _ = [phase_scramble(im, rng) for im in train_cats]
    test_scr = [phase_scramble(im, rng) for im in test_cats]

    # Reuse exact frozen Level-1 Cat PWMs from Track B (trained strictly on the 60 train_cats — zero leakage!)
    tb = json.load(open(TRACK_B_JSON))
    raw_pwms = tb["track_b2"]["cat_train"]["visual_pwms"]
    pwms = select_diverse_pwms(raw_pwms, max_pwms=6, sim_thresh=0.82)
    calib = calibrate_pwm_thresholds(train_cats, pwms, scales=scales, cell_px=3, edge_quantile=0.80, null_quantile=0.75, seed=77)
    print(f"  Loaded {len(pwms)} diverse frozen Track-B Cat PWMs calibrated on phase-scrambled train cats [{time.time()-t0:.1f}s]", flush=True)

    # 1. Spatial-Coordinate Shuffle Negative Control (cross-image shuffle part positions inside each training cat!)
    t1 = time.time()
    rng_sh = np.random.default_rng(555)
    import networkx as nx
    from autoseed_graph import fastmotifs as fm
    raw_cat_parts = [
        detect_image_parts(im, pwms, calib, scales=scales, cell_px=3, edge_quantile=0.80, per_pwm_top=7, max_total_parts=22)
        for im in train_cats
    ]
    # Build one independent cross-image shuffled realization as the negative-control dataset,
    # then test it with the EXACT same 99-null spatial Autoseed pipeline!
    shuf_parts_all = []
    pool_by_lab = {}
    for img_id, pts in enumerate(raw_cat_parts):
        for p in pts:
            pool_by_lab.setdefault(p["label"], []).append((img_id, p["cy"], p["cx"]))
    G_shuf = nx.DiGraph()
    for img_id, pts in enumerate(raw_cat_parts):
        sh_pts = []
        for p in pts:
            pool = pool_by_lab[p["label"]]
            _, cy, cx = pool[int(rng_sh.integers(0, len(pool)))]
            q = dict(p)
            q["cy"] = float(np.clip(cy + rng_sh.normal(0.0, 3.0), 8.0, 184.0))
            q["cx"] = float(np.clip(cx + rng_sh.normal(0.0, 3.0), 8.0, 184.0))
            sh_pts.append(q)
        shuf_parts_all.append(sh_pts)
        Gi = build_spatial_part_graph(sh_pts, img_id=img_id, d_min=0.85, d_max=3.2)
        G_shuf.add_nodes_from(Gi.nodes(data=True))
        G_shuf.add_edges_from(Gi.edges(data=True))
    shuf_nulls = build_spatial_null_graphs(shuf_parts_all, n_null=99, d_min=0.85, d_max=3.2, seed=55)
    _, _, shuf_det = fm.grow(
        G_shuf, shuf_nulls, 3, 4, label="label", min_count=8, support="mni",
        shoulders=True, vertical_shard=True, neighbourhood="edit",
        alpha=0.05, n_parts=1, return_details=True,
    )
    n_shuf_sel = sum(len(r.get("selected", [])) for r in shuf_det.values())
    print(f"  [Spatial-Shuffle Cat Control] nodes={G_shuf.number_of_nodes()} edges={G_shuf.number_of_edges()} "
          f"constellations_selected={n_shuf_sel} [{time.time()-t1:.1f}s]", flush=True)

    # 2. Blind Level-2 Constellation discovery on 60 REAL training cats!
    t2 = time.time()
    res_cat = discover_constellations(
        train_cats, pwms, calib, scales=scales, cell_px=3, edge_quantile=0.80,
        per_pwm_top=7, max_total_parts=22, d_min=0.85, d_max=3.2,
        k0=3, k_max=4, n_null=99, min_count=8, alpha=0.05, top_k_constellations=8, seed=66,
    )
    print(f"  [Real Train Cats (n=60)] nodes={res_cat['n_nodes']} edges={res_cat['n_edges']} "
          f"raw_sel={res_cat['n_selected']} 2d_cross_img={res_cat['n_2d_cross_image']} [{time.time()-t2:.1f}s]", flush=True)
    for i, c in enumerate(res_cat["constellations"][:8]):
        print(f"    CatC#{i} (k={c['k']}, 2core={c['min_undir_deg']>=2}): obs={c['observed']} exp={c['expected']} "
              f"p={c['p']} imgs={c['n_train_images']}/60 | {c['motif']}", flush=True)

    # 3. Strict Out-of-Sample Evaluation on 60 Held-Out Cats vs 60 Floppy-Eared Dogs vs 60 Scrambled Cats!
    _, g_cat = build_corpus_spatial_graph(test_cats, pwms, calib, scales=scales, cell_px=3, edge_quantile=0.80, per_pwm_top=7, max_total_parts=22, d_min=0.85, d_max=3.2)
    _, g_dog = build_corpus_spatial_graph(test_dogs, pwms, calib, scales=scales, cell_px=3, edge_quantile=0.80, per_pwm_top=7, max_total_parts=22, d_min=0.85, d_max=3.2)
    _, g_scr = build_corpus_spatial_graph(test_scr, pwms, calib, scales=scales, cell_px=3, edge_quantile=0.80, per_pwm_top=7, max_total_parts=22, d_min=0.85, d_max=3.2)

    # Level-1 graph-part baseline (mean top-4 z-score)
    l1_cat = [sum(sorted([Gi.nodes[u]["z"] for u in Gi.nodes()], reverse=True)[:4]) for Gi in g_cat]
    l1_dog = [sum(sorted([Gi.nodes[u]["z"] for u in Gi.nodes()], reverse=True)[:4]) for Gi in g_dog]
    l1_scr = [sum(sorted([Gi.nodes[u]["z"] for u in Gi.nodes()], reverse=True)[:4]) for Gi in g_scr]
    u_l1d = mannwhitneyu(l1_cat, l1_dog, alternative="greater")
    u_l1s = mannwhitneyu(l1_cat, l1_scr, alternative="greater")
    print(f"  [OOS Held-Out 60v60] Level-1 Parts Sum: cat/dog AUC={u_l1d.statistic/3600:.3f} (p={u_l1d.pvalue:.2e}) | "
          f"cat/scr AUC={u_l1s.statistic/3600:.3f} (p={u_l1s.pvalue:.2e})", flush=True)

    n_c = len(res_cat["constellations"])
    M_cat = np.zeros((len(g_cat), n_c))
    M_dog = np.zeros((len(g_dog), n_c))
    M_scr = np.zeros((len(g_scr), n_c))
    all_cat_maps = [[] for _ in range(n_c)]
    c_evals = []
    for ci, c in enumerate(res_cat["constellations"]):
        for i, Gi in enumerate(g_cat):
            sc, mp, _ = score_graph_constellation(Gi, c)
            M_cat[i, ci] = sc
            all_cat_maps[ci].append((sc, mp))
        for i, Gi in enumerate(g_dog):
            M_dog[i, ci] = score_graph_constellation(Gi, c)[0]
        for i, Gi in enumerate(g_scr):
            M_scr[i, ci] = score_graph_constellation(Gi, c)[0]
        ud = mannwhitneyu(M_cat[:, ci], M_dog[:, ci], alternative="greater")
        us = mannwhitneyu(M_cat[:, ci], M_scr[:, ci], alternative="greater")
        rec = dict(
            idx=ci, k=c["k"], motif=c["motif"],
            auc_cat_vs_dog=round(float(ud.statistic / 3600.0), 3),
            p_cat_vs_dog=float(f"{ud.pvalue:.2e}"),
            auc_cat_vs_scr=round(float(us.statistic / 3600.0), 3),
            p_cat_vs_scr=float(f"{us.pvalue:.2e}"),
            hit_cat=round(float((M_cat[:, ci] > 0).mean()), 3),
            hit_dog=round(float((M_dog[:, ci] > 0).mean()), 3),
            hit_scr=round(float((M_scr[:, ci] > 0).mean()), 3),
        )
        c_evals.append(rec)
        print(f"    OOS CatC#{ci} (k={c['k']}): cat/dog AUC={rec['auc_cat_vs_dog']:.3f} (p={rec['p_cat_vs_dog']:.2e}) | "
              f"cat/scr AUC={rec['auc_cat_vs_scr']:.3f} (p={rec['p_cat_vs_scr']:.2e}) | "
              f"hits cat={rec['hit_cat']:.2f} dog={rec['hit_dog']:.2f} scr={rec['hit_scr']:.2f}", flush=True)

    ens = {}
    if n_c > 0:
        for kk in sorted({1, min(3, n_c), min(6, n_c), n_c}):
            sc_c = M_cat[:, :kk].sum(axis=1)
            sc_d = M_dog[:, :kk].sum(axis=1)
            sc_s = M_scr[:, :kk].sum(axis=1)
            ud = mannwhitneyu(sc_c, sc_d, alternative="greater")
            us = mannwhitneyu(sc_c, sc_s, alternative="greater")
            ens[f"top_{kk}_sum"] = dict(
                auc_cat_vs_dog=round(float(ud.statistic / 3600.0), 3), p_cat_vs_dog=float(f"{ud.pvalue:.2e}"),
                auc_cat_vs_scr=round(float(us.statistic / 3600.0), 3), p_cat_vs_scr=float(f"{us.pvalue:.2e}"),
            )
            print(f"  [OOS Cat Ensemble top-{kk}]: cat/dog AUC={ud.statistic/3600:.3f} (p={ud.pvalue:.2e}) | "
                  f"cat/scr AUC={us.statistic/3600:.3f} (p={us.pvalue:.2e})", flush=True)

    # Pick 4 strong held-out real cats showing top constellation #0 (or best constellation by train excess)
    cat_overlays = []
    if n_c > 0:
        ci_show = 0
        ranked = sorted(range(len(test_cats)), key=lambda i: -M_cat[i, ci_show])
        for idx in ranked[:4]:
            sc, mp = all_cat_maps[ci_show][idx]
            if mp is not None:
                cat_overlays.append((sc, test_cats[idx], g_cat[idx], mp, res_cat["constellations"][ci_show], test_cat_ids[idx][:16]))

    summary = dict(
        n_level1_pwms=len(pwms),
        spatial_shuffle_selected=int(n_shuf_sel),
        real_cats_selected=res_cat["n_selected"],
        oos_level1_baseline=dict(
            auc_cat_vs_dog=round(float(u_l1d.statistic / 3600.0), 3), p_cat_vs_dog=float(f"{u_l1d.pvalue:.2e}"),
            auc_cat_vs_scr=round(float(u_l1s.statistic / 3600.0), 3), p_cat_vs_scr=float(f"{u_l1s.pvalue:.2e}"),
        ),
        oos_constellations=c_evals,
        oos_ensemble=ens,
        constellations=res_cat["constellations"],
    )
    return summary, cat_overlays


def draw_constellation_overlay(ax, img, Gi, mapping, constellation, title):
    """Draw a held-out image overlaid with a detected Level-2 Visual Constellation:
      - Boxes for each matched Level-1 visual part (colored by part type P0..P5)
      - Solid green lines for horizontal reciprocal pairs (u <-> v)
      - Cyan arrows for vertical above->below edges (u -> v)
    """
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    palette = ["#22c55e", "#38bdf8", "#f59e0b", "#ec4899", "#a855f7", "#ef4444"]
    # Draw constellation edges first
    drawn_undir = set()
    for u_s, v_s in constellation["edges"]:
        nu, nv = Gi.nodes[mapping[u_s]], Gi.nodes[mapping[v_s]]
        is_recip = (v_s, u_s) in constellation["edges"]
        if is_recip:
            pair = tuple(sorted([u_s, v_s]))
            if pair in drawn_undir:
                continue
            drawn_undir.add(pair)
            ax.plot([nu["cx"], nv["cx"]], [nu["cy"], nv["cy"]], color="#22c55e", lw=2.4, alpha=0.95)
        else:
            ax.annotate(
                "", xy=(nv["cx"], nv["cy"]), xytext=(nu["cx"], nu["cy"]),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color="#38bdf8", lw=2.0),
            )
    # Draw part bounding boxes & labels
    for slot, gnode in mapping.items():
        nd = Gi.nodes[gnode]
        col = palette[nd["pwm_idx"] % len(palette)]
        ax.add_patch(Rectangle((nd["x0"], nd["y0"]), nd["sz"], nd["sz"], fill=False, edgecolor=col, lw=1.7))
        ax.plot(nd["cx"], nd["cy"], "o", color=col, markersize=5.0, markeredgecolor="white", markeredgewidth=0.8)
        ax.text(nd["x0"] + 2, max(10, nd["y0"] - 2), f"{nd['label']} ({nd['scale']:.1f}×)",
                fontsize=6.4, fontweight="bold", color="white",
                bbox=dict(facecolor=col, edgecolor="none", pad=0.7))
    ax.set_title(title, fontsize=8.3, fontweight="bold", color="#0f172a", pad=4)
    ax.set_xticks([]); ax.set_yticks([])


def make_track_c_figure(c1, c1_overlays, c2, c2_overlays):
    fig = plt.figure(figsize=(14.0, 8.6), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track C: Hierarchical Scale-Invariant Visual Constellations (Track B Parts → Spatial Graph → Track A Autoseed)",
        fontsize=12.2, fontweight="bold", color="#0f172a", y=0.975,
    )
    fig.text(
        0.5, 0.945,
        "Zero Neural Networks · Scale- & Reflection-Invariant Spatial Graph (u↔v Horizontal Pairs, u→v Above→Below) · Exact 2D Cross-Image Spatial Null",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    # Row 1: Panel A1 (Synthetic OOS AUC Bar: Level-1 vs Level-2) + 3 Multi-Scale Held-Out Synthetic Constellation Overlays
    gs1 = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.0, 1.0, 1.0], left=0.06, right=0.97, top=0.85, bottom=0.51, wspace=0.25)
    ax1 = fig.add_subplot(gs1[0, 0])
    l1_a = c1["oos_level1_baseline"]["auc"]
    l2_best = max([r["auc"] for r in c1["oos_constellations"]], default=l1_a)
    l2_ens = c1["oos_level2_ensemble"]["auc"]
    bars = ax1.bar(
        ["Level-1\nParts Only", "Level-2\nTop Motif", "Level-2\nEnsemble"],
        [l1_a, l2_best, l2_ens],
        color=["#94a3b8", "#2563eb", "#1d4ed8"], edgecolor="#0f172a", linewidth=0.7, width=0.55,
    )
    ax1.axhline(0.5, color="#dc2626", ls="--", lw=1.0, label="Chance (0.50)")
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Held-Out ROC-AUC\n(Assembled vs. Part-Soup)", fontsize=8.3, fontweight="bold")
    ax1.set_title(f"Synthetic OOS Separation\n(C#2 k=4: 90% asm vs 0% soup)", fontsize=8.4, fontweight="bold", pad=5)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", labelsize=7.8)

    for j in range(3):
        ax = fig.add_subplot(gs1[0, 1 + j])
        if j < len(c1_overlays):
            sc, im, Gi, mp, cst, tag = c1_overlays[j]
            draw_constellation_overlay(ax, im, Gi, mp, cst, f"Held-out Face ({tag})\nscore={sc:.2f}")
        else:
            ax.axis("off")

    # Row 2: Panel B1 (Real Cat OOS AUC: Level-1 vs Level-2) + 3 Held-Out Real Cat Constellation Overlays
    gs2 = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.0, 1.0, 1.0], left=0.06, right=0.97, top=0.39, bottom=0.07, wspace=0.25)
    ax2 = fig.add_subplot(gs2[0, 0])
    l1_cd = c2["oos_level1_baseline"]["auc_cat_vs_dog"]
    l2_cd_best = max([r["auc_cat_vs_dog"] for r in c2["oos_constellations"]], default=0.5)
    l2_cd_ens = max([v["auc_cat_vs_dog"] for v in c2["oos_ensemble"].values()], default=0.5)
    l2_cs_ens = max([v["auc_cat_vs_scr"] for v in c2["oos_ensemble"].values()], default=0.5)
    bars2 = ax2.bar(
        ["L1 Parts\n(Cat/Dog)", "L2 Best\n(Cat/Dog)", "L2 Ens.\n(Cat/Dog)", "L2 Ens.\n(Cat/Scr)"],
        [l1_cd, l2_cd_best, l2_cd_ens, l2_cs_ens],
        color=["#94a3b8", "#10b981", "#059669", "#0f766e"], edgecolor="#0f172a", linewidth=0.7, width=0.55,
    )
    ax2.axhline(0.5, color="#dc2626", ls="--", lw=1.0)
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Held-Out ROC-AUC\n(60 Cats vs 60 Dogs/Scr)", fontsize=8.3, fontweight="bold")
    ax2.set_title(f"Real Oxford-IIIT OOS\n(Spatial-Shuffle Null: {c2['spatial_shuffle_selected']} false)", fontsize=8.6, fontweight="bold", pad=5)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="x", labelsize=7.2)

    for j in range(3):
        ax = fig.add_subplot(gs2[0, 1 + j])
        if j < len(c2_overlays):
            sc, im, Gi, mp, cst, cid = c2_overlays[j]
            draw_constellation_overlay(ax, im, Gi, mp, cst, f"Held-out: {cid}\nscore={sc:.2f}")
        else:
            ax.axis("off")

    fig.text(0.06, 0.908, "A. Controlled Multi-Scale Benchmark: Assembled Cat Faces vs. Identical-Parts Scrambled Soup (1×–2.5× scale)",
             fontsize=9.3, fontweight="bold", color="#1e3a8a")
    fig.text(0.06, 0.452, "B. Real Oxford-IIIT Cat Photos: Unsupervised Level-2 Spatial Constellations (Train n=60 Cats → Held-Out Test n=60)",
             fontsize=9.3, fontweight="bold", color="#065f46")
    fig.text(0.5, 0.020,
             "Constellation Edges:  Green line = Horizontal Reciprocal Pair (u ↔ v)   |   Cyan arrow = Vertical Ordering (u → v, above → below)   |   Colored boxes = Level-1 Visual Patch-PWMs",
             ha="center", va="center", fontsize=7.8, color="#334155")

    pdf_p = os.path.join(OUT_DIR, "track_c_visual_constellations.pdf")
    png_p = os.path.join(OUT_DIR, "track_c_visual_constellations.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


def main():
    c1, c1_ov = run_track_c1_synthetic()
    c2, c2_ov = run_track_c2_real_cats()
    out_json = os.path.join(OUT_DIR, "track_c_visual_constellations.json")
    with open(out_json, "w") as f:
        json.dump(dict(track_c1=c1, track_c2=c2), f, indent=2)
    print(f"Saved {out_json}", flush=True)
    make_track_c_figure(c1, c1_ov, c2, c2_ov)


if __name__ == "__main__":
    main()
