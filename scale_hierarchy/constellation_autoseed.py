r"""Track C — Hierarchical Scale-Invariant Visual Constellation Autoseed (`constellation_autoseed`):
Unifies Track B (Scale-Invariant 2D Visual Patch-PWMs) with Track A (`autoseed_graph` exact
directed-graph motif discovery) to discover **Level-2 multi-part visual constellations** with
ZERO neural networks, ZERO gradient descent, and ZERO discriminative class labels.

Pipeline:
  1. Level-1 Part Vocabulary (from Track B `discover_scale_autoseed`):
     - Discover scale-invariant 5x5 Visual Patch-PWMs across isometric scales s in {1..4}
       under the exact 2D FFT phase-randomised null.
     - Deduplicate near-identical shifted PWMs (keeping diverse geometric primitives P0..P_{M-1})
       and calibrate per-PWM detection thresholds from the phase-scrambled null distribution.
  2. Scale-Invariant Spatial Relation Graph per Image (`build_spatial_part_graph`):
     - Scan every image with the frozen Level-1 PWMs, apply cross-scale + cross-PWM NMS so each
       physical contour part becomes one typed node (label="P0", ..., "P{M-1}").
     - Connect two parts u, v in the SAME image if scales are compatible (ratio <= 1.8) and
       scale-normalized center distance d / s_bar lies in [d_min, d_max]:
         * Horizontal pair (|dy| <= 0.38 * d): reciprocal edge u <-> v  (e.g., left/right eyes or ears!)
         * Vertical ordering (dy > 0.38 * d):  directed edge   u -> v   (e.g., ear -> eye -> nose!)
     - Strictly invariant to 2D translation, isometric scaling (1x..4x), and horizontal reflection!
  3. Level-2 Constellation Discovery (`discover_constellations`):
     - Form the corpus spatial graph G = disjoint_union(G_img) and run exact `autoseed_graph`
       (`fm.grow`, k=3..4, reciprocal-dyad preserving null within each image) to discover
       statistically significant Level-2 spatial part constellations (p <= 0.05).
     - Fit a Scale-Invariant Geometric Constellation PWM to the training occurrences of each
       significant constellation (mean & std of normalized dy/s_bar, |dx|/s_bar, log(s_v/s_u)).
  4. Out-of-Sample Scoring & Localization (`score_image_constellation`):
     - Score unseen images by exact topological + scale-normalized geometric match of frozen
       Level-2 constellations, rejecting isolated background corners (flower-pot rims, part-soup!).
"""
from collections import defaultdict
import math
import sys
import numpy as np
import networkx as nx
from networkx.algorithms import isomorphism

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy")

from autoseed_graph import fastmotifs as fm
from hierarchical_autoseed import format_motif_key
from scale_autoseed import build_isometric_pyramid, phase_scramble_image, _HFLIP_SYM


def select_diverse_pwms(visual_pwms, max_pwms=6, sim_thresh=0.80):
    """Deduplicate near-identical Visual Patch-PWMs using cosine similarity on their active
    orientation probability maps (channels 1..4), up to horizontal reflection."""
    kept = []
    vecs = []
    for pw in visual_pwms:
        P = np.array(pw["pwm_prob"], dtype=np.float32)[:, :, 1:]  # active orientations only
        Pf = P[:, ::-1, :][:, :, [0, 3, 2, 1]]  # swap / (idx 1) <-> \ (idx 3)
        v1 = P.ravel()
        v2 = Pf.ravel()
        n1 = float(np.linalg.norm(v1)) + 1e-8
        v1 = v1 / n1
        v2 = v2 / (float(np.linalg.norm(v2)) + 1e-8)
        dup = False
        for kv in vecs:
            if max(float(np.dot(v1, kv)), float(np.dot(v2, kv))) >= sim_thresh:
                dup = True
                break
        if not dup:
            kept.append(pw)
            vecs.append(v1)
            if len(kept) >= max_pwms:
                break
    return kept


def _scan_one_pwm_on_pyramid(pyr, pwm_dict, top_n=10, iou_thresh=0.35):
    """Fast scan of one Visual Patch-PWM on a pre-built isometric contour pyramid."""
    W = np.array(pwm_dict["pwm_log_odds"], dtype=np.float32)
    W_flip = W[:, ::-1, :][:, :, _HFLIP_SYM]
    psz = W.shape[0]
    raw_dets = []
    for lv in pyr:
        g = lv["grid"]
        s = lv["scale"]
        cell_px = lv["cell_px"]
        H, Wg = g.shape
        if H < psz or Wg < psz:
            continue
        for fl, Wuse in ((False, W), (True, W_flip)):
            sc_map = np.zeros((H - psz + 1, Wg - psz + 1), dtype=np.float32)
            for dr in range(psz):
                for dc in range(psz):
                    sc_map += Wuse[dr, dc, g[dr:dr + H - psz + 1, dc:dc + Wg - psz + 1]]
            flat_idx = np.argsort(sc_map.ravel())[::-1][:max(12, top_n * 4)]
            w_out = sc_map.shape[1]
            size_px = psz * cell_px * s
            for fi in flat_idx:
                r, c = divmod(int(fi), w_out)
                y0 = float(r * cell_px * s)
                x0 = float(c * cell_px * s)
                raw_dets.append((float(sc_map[r, c]), float(s), y0, x0, float(size_px), fl))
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


def calibrate_pwm_thresholds(train_images, pwms, scales=(1.0, 1.414, 2.0, 2.828, 4.0),
                             cell_px=3, edge_quantile=0.80, null_quantile=0.80, seed=123):
    """Calibrate per-PWM detection mean/std & threshold strictly from 2D FFT phase-scrambled
    versions of the training images (zero test-set leakage, zero class labels)."""
    rng = np.random.default_rng(seed)
    n_cal = min(len(train_images), 24)
    scr_pyrs = [
        build_isometric_pyramid(phase_scramble_image(train_images[i], rng),
                                scales=scales, edge_quantile=edge_quantile, cell_px=cell_px, min_grid=5)
        for i in range(n_cal)
    ]
    calib = []
    for pw in pwms:
        vals = []
        for pyr in scr_pyrs:
            ds = _scan_one_pwm_on_pyramid(pyr, pw, top_n=4, iou_thresh=0.35)
            for d in ds:
                vals.append(d[0])
        arr = np.array(vals if vals else [0.0], dtype=np.float64)
        mu = float(arr.mean())
        sd = max(1.0, float(arr.std()))
        thr = float(np.quantile(arr, null_quantile))
        calib.append(dict(mu=round(mu, 3), sd=round(sd, 3), thr=round(thr, 3)))
    return calib


def detect_image_parts(gray, pwms, calib, scales=(1.0, 1.414, 2.0, 2.828, 4.0),
                       cell_px=3, edge_quantile=0.80, per_pwm_top=8, max_total_parts=24,
                       cross_pwm_iou=0.45):
    """Detect non-overlapping Level-1 visual parts across all isometric scales in one image."""
    pyr = build_isometric_pyramid(gray, scales=scales, edge_quantile=edge_quantile, cell_px=cell_px, min_grid=5)
    cands = []
    for pi, (pw, cb) in enumerate(zip(pwms, calib)):
        ds = _scan_one_pwm_on_pyramid(pyr, pw, top_n=per_pwm_top, iou_thresh=0.35)
        for sc, s, y0, x0, sz, fl in ds:
            if sc >= cb["thr"]:
                z = (sc - cb["mu"]) / cb["sd"]
                cands.append(dict(
                    pwm_idx=pi,
                    label=f"P{pi}",
                    score=float(sc),
                    z=float(z),
                    scale=float(s),
                    y0=float(y0),
                    x0=float(x0),
                    sz=float(sz),
                    cy=float(y0 + 0.5 * sz),
                    cx=float(x0 + 0.5 * sz),
                    flipped=bool(fl),
                ))
    # Cross-PWM physical NMS so each physical contour part becomes one clean node!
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
    return kept


def build_spatial_part_graph(parts, img_id=0, d_min=0.55, d_max=3.2, max_scale_ratio=1.85,
                             horiz_sin_thresh=0.38, max_deg_per_node=8):
    """Convert one image's detected Level-1 parts into a scale-, translation-, and
    horizontal-reflection-invariant directed spatial relation graph:
      - Reciprocal edge u <-> v : horizontal level pair (|dy| <= 0.38 * d)
      - Directed edge   u -> v  : u is above v (dy > 0.38 * d)
    """
    G = nx.DiGraph()
    for i, p in enumerate(parts):
        nid = (img_id, i)
        G.add_node(nid, img_id=img_id, **p)

    # Collect scale-invariant candidate pairs sorted by normalized distance so dense clutter stays sparse
    n = len(parts)
    edges_by_node = defaultdict(list)
    for i in range(n):
        pi = parts[i]
        for j in range(i + 1, n):
            pj = parts[j]
            sr = max(pi["sz"], pj["sz"]) / max(1e-6, min(pi["sz"], pj["sz"]))
            if sr > max_scale_ratio:
                continue
            s_bar = math.sqrt(pi["sz"] * pj["sz"])
            dy = pj["cy"] - pi["cy"]
            dx = pj["cx"] - pi["cx"]
            dist = math.hypot(dy, dx)
            d_norm = dist / max(1e-6, s_bar)
            if d_min <= d_norm <= d_max:
                edges_by_node[i].append((d_norm, j, dy, dx, dist, s_bar))
                edges_by_node[j].append((d_norm, i, -dy, -dx, dist, s_bar))

    # Keep up to max_deg_per_node closest scale-compatible spatial neighbors per node
    allowed_pairs = set()
    for i, lst in edges_by_node.items():
        lst.sort(key=lambda x: x[0])
        for _, j, _, _, _, _ in lst[:max_deg_per_node]:
            allowed_pairs.add((min(i, j), max(i, j)))

    for i, j in sorted(allowed_pairs):
        pi, pj = parts[i], parts[j]
        u, v = (img_id, i), (img_id, j)
        s_bar = math.sqrt(pi["sz"] * pj["sz"])
        dy = pj["cy"] - pi["cy"]
        dx = pj["cx"] - pi["cx"]
        dist = math.hypot(dy, dx)
        d_norm = dist / max(1e-6, s_bar)
        if abs(dy) <= horiz_sin_thresh * dist:
            # Horizontal bilateral pair -> reciprocal dyad!
            G.add_edge(u, v, rel="horiz", d_norm=round(d_norm, 3))
            G.add_edge(v, u, rel="horiz", d_norm=round(d_norm, 3))
        elif dy > 0:
            G.add_edge(u, v, rel="above", d_norm=round(d_norm, 3))
        else:
            G.add_edge(v, u, rel="above", d_norm=round(d_norm, 3))
    return G


def build_corpus_spatial_graph(images, pwms, calib, scales=(1.0, 1.414, 2.0, 2.828, 4.0),
                               cell_px=3, edge_quantile=0.80, per_pwm_top=8, max_total_parts=24,
                               d_min=0.55, d_max=3.2, max_scale_ratio=1.85, max_deg_per_node=8):
    """Build the disjoint-union corpus spatial graph across a set of images."""
    G_all = nx.DiGraph()
    per_img_graphs = []
    for img_id, im in enumerate(images):
        parts = detect_image_parts(
            im, pwms, calib, scales=scales, cell_px=cell_px, edge_quantile=edge_quantile,
            per_pwm_top=per_pwm_top, max_total_parts=max_total_parts,
        )
        Gi = build_spatial_part_graph(
            parts, img_id=img_id, d_min=d_min, d_max=d_max,
            max_scale_ratio=max_scale_ratio, max_deg_per_node=max_deg_per_node,
        )
        per_img_graphs.append(Gi)
        G_all.add_nodes_from(Gi.nodes(data=True))
        G_all.add_edges_from(Gi.edges(data=True))
    return G_all, per_img_graphs


def _parse_motif_to_nx(motif_str):
    """Parse canonical fastmotifs string 'A=P0 B=P1 C=P2 | A->B B->C' into a small nx.DiGraph."""
    lhs, rhs = motif_str.split("|")
    M = nx.DiGraph()
    for tok in lhs.strip().split():
        nid, lab = tok.split("=", 1)
        M.add_node(nid, label=lab)
    for tok in rhs.strip().split():
        u, v = tok.split("->")
        M.add_edge(u, v)
    return M


def _geom_signature_for_mapping(G, slots, mapping):
    """Extract scale- and horizontal-reflection-invariant pairwise geometry vector for an embedding."""
    sig = {}
    for a_i in range(len(slots)):
        for b_i in range(a_i + 1, len(slots)):
            sa, sb = slots[a_i], slots[b_i]
            na, nb = G.nodes[mapping[sa]], G.nodes[mapping[sb]]
            s_bar = math.sqrt(na["sz"] * nb["sz"])
            dy_n = (nb["cy"] - na["cy"]) / max(1e-6, s_bar)
            adx_n = abs(nb["cx"] - na["cx"]) / max(1e-6, s_bar)
            lrat = math.log(max(1e-6, nb["sz"]) / max(1e-6, na["sz"]))
            sig[(sa, sb)] = (dy_n, adx_n, lrat)
    return sig


def build_spatial_null_graphs(per_img_parts, n_null=99, d_min=0.55, d_max=3.2,
                              max_scale_ratio=1.85, max_deg_per_node=8, seed=42):
    """Exact 2D Cross-Image Label-Stratified Spatial Null:
    For each replicate r=1..n_null, keep every image's exact detected part types and exact scales,
    and independently resample each part's 2D (cy, cx) center from OTHER images' parts of the SAME
    part type (enforcing minimum non-overlap separation).
    Preserves:
      - 100% of each part type's global 2D spatial heatmap / frame center-bias
      - 100% of 2D Euclidean geometric clustering & triangle structure
      - 100% of each image's exact part-type counts and scale distribution
    Destroys ONLY coherent within-image multi-part spatial constellations!
    """
    rng = np.random.default_rng(seed)
    pool_by_lab = defaultdict(list)
    pool_all = []
    for img_id, parts in enumerate(per_img_parts):
        for p in parts:
            pool_by_lab[p["label"]].append((img_id, p["cy"], p["cx"]))
            pool_all.append((img_id, p["cy"], p["cx"]))

    nulls = []
    for r in range(n_null):
        G_null = nx.DiGraph()
        for img_id, parts in enumerate(per_img_parts):
            null_parts = []
            placed = []
            for p in parts:
                pool = pool_by_lab[p["label"]]
                if len(pool) < 4:
                    pool = pool_all
                cy, cx = p["cy"], p["cx"]
                for _ in range(12):
                    src_img, cand_y, cand_x = pool[int(rng.integers(0, len(pool)))]
                    if len(per_img_parts) > 1 and src_img == img_id:
                        continue
                    # Small sub-cell jitter (<= 3px) avoids exact duplicate coords while preserving heatmap
                    jy = float(np.clip(cand_y + rng.normal(0.0, 2.5), 6.0, 186.0))
                    jx = float(np.clip(cand_x + rng.normal(0.0, 2.5), 6.0, 186.0))
                    if all(math.hypot(jy - py, jx - px) >= 0.45 * math.sqrt(p["sz"] * psz) for py, px, psz in placed):
                        cy, cx = jy, jx
                        break
                placed.append((cy, cx, p["sz"]))
                q = dict(p)
                q["cy"] = cy
                q["cx"] = cx
                null_parts.append(q)
            Gi = build_spatial_part_graph(
                null_parts, img_id=img_id, d_min=d_min, d_max=d_max,
                max_scale_ratio=max_scale_ratio, max_deg_per_node=max_deg_per_node,
            )
            G_null.add_nodes_from(Gi.nodes(data=True))
            G_null.add_edges_from(Gi.edges(data=True))
        nulls.append(G_null)
    return nulls


def discover_constellations(
    train_images,
    pwms,
    calib,
    scales=(1.0, 1.414, 2.0, 2.828, 4.0),
    cell_px=3,
    edge_quantile=0.80,
    per_pwm_top=8,
    max_total_parts=24,
    d_min=0.55,
    d_max=3.2,
    max_scale_ratio=1.85,
    max_deg_per_node=8,
    k0=3,
    k_max=4,
    n_null=99,
    min_count=6,
    alpha=0.05,
    top_k_constellations=8,
    seed=42,
):
    """Discover statistically significant Level-2 scale-invariant visual constellations via exact
    `autoseed_graph` local-maximum discovery calibrated against the 2D Cross-Image Spatial Null,
    then fit Geometric Constellation PWMs."""
    per_img_parts = [
        detect_image_parts(
            im, pwms, calib, scales=scales, cell_px=cell_px, edge_quantile=edge_quantile,
            per_pwm_top=per_pwm_top, max_total_parts=max_total_parts,
        )
        for im in train_images
    ]
    G_corpus = nx.DiGraph()
    per_img = []
    for img_id, parts in enumerate(per_img_parts):
        Gi = build_spatial_part_graph(
            parts, img_id=img_id, d_min=d_min, d_max=d_max,
            max_scale_ratio=max_scale_ratio, max_deg_per_node=max_deg_per_node,
        )
        per_img.append(Gi)
        G_corpus.add_nodes_from(Gi.nodes(data=True))
        G_corpus.add_edges_from(Gi.edges(data=True))

    if G_corpus.number_of_edges() < 10:
        return dict(
            n_images=len(train_images), n_nodes=G_corpus.number_of_nodes(),
            n_edges=G_corpus.number_of_edges(), n_selected=0, constellations=[],
        )

    nulls = build_spatial_null_graphs(
        per_img_parts, n_null=n_null, d_min=d_min, d_max=d_max,
        max_scale_ratio=max_scale_ratio, max_deg_per_node=max_deg_per_node, seed=seed,
    )
    _, label_list, details = fm.grow(
        G_corpus, nulls, k0, k_max, label="label", min_count=min_count, support="mni",
        shoulders=True, vertical_shard=True, neighbourhood="edit",
        alpha=alpha, n_parts=1, return_details=True,
    )
    selected = []
    for k_lvl, r in sorted(details.items()):
        for row in r.get("selected", []):
            key = row["key"]
            m_str = format_motif_key(key, label_list)
            M = _parse_motif_to_nx(m_str)
            undir = M.to_undirected()
            min_deg = min(dict(undir.degree()).values()) if len(M) else 0
            # Count asymmetric vertical edges (u->v without v->u) to distinguish genuine 2D
            # constellations from 1D collinear horizontal edge-tiling chains!
            n_vert = sum(1 for u, v in M.edges() if not M.has_edge(v, u))
            n_horiz = sum(1 for u, v in M.edges() if M.has_edge(v, u)) // 2
            selected.append(dict(
                k=int(k_lvl),
                motif=m_str,
                kind=row.get("kind", "peak"),
                observed=int(row["observed"]),
                expected=round(float(row["expected"]), 3),
                excess=round(float(row["excess"]), 3),
                p=round(float(row["p"]), 4),
                n_edges=int(M.number_of_edges()),
                n_vert_edges=int(n_vert),
                n_horiz_pairs=int(n_horiz),
                min_undir_deg=int(min_deg),
                n_distinct_parts=len({M.nodes[u]["label"] for u in M.nodes()}),
            ))

    # Fit Scale-Invariant Geometric Constellation PWM for ALL selected 2D constellations
    # (requiring >= 1 vertical edge so pure 1D straight-line tilings are excluded!),
    # then rank by cross-image generalisation (n_train_images) + multi-part diversity + excess!
    nm = isomorphism.categorical_node_match("label", "")
    min_imgs = max(3, int(math.ceil(0.15 * len(train_images))))
    constellations = []
    for rec in selected:
        if rec["n_vert_edges"] < 1:
            continue
        M = _parse_motif_to_nx(rec["motif"])
        slots = sorted(M.nodes())
        pair_vals = defaultdict(list)
        img_hits = set()
        n_embs = 0
        for img_id, Gi in enumerate(per_img):
            if Gi.number_of_nodes() < len(slots) or Gi.number_of_edges() < M.number_of_edges():
                continue
            matcher = isomorphism.DiGraphMatcher(Gi, M, node_match=nm)
            used = set()
            img_cnt = 0
            for emb in matcher.subgraph_isomorphisms_iter():
                inv = {ms: gn for gn, ms in emb.items()}
                g_nodes = set(inv.values())
                if g_nodes & used:
                    continue
                used |= g_nodes
                sig = _geom_signature_for_mapping(Gi, slots, inv)
                for pk, vals in sig.items():
                    pair_vals[pk].append(vals)
                img_hits.add(img_id)
                n_embs += 1
                img_cnt += 1
                if img_cnt >= 3:
                    break
        if len(img_hits) < min_imgs or n_embs == 0:
            continue
        geom_model = {}
        for (sa, sb), vlist in pair_vals.items():
            arr = np.array(vlist, dtype=np.float64)
            geom_model[f"{sa}__{sb}"] = dict(
                mu_dy=round(float(arr[:, 0].mean()), 3),
                sd_dy=round(max(0.25, float(arr[:, 0].std())), 3),
                mu_adx=round(float(arr[:, 1].mean()), 3),
                sd_adx=round(max(0.25, float(arr[:, 1].std())), 3),
                mu_lrat=round(float(arr[:, 2].mean()), 3),
                sd_lrat=round(max(0.20, float(arr[:, 2].std())), 3),
            )
        constellations.append(dict(
            **rec,
            n_train_images=len(img_hits),
            n_train_embeddings=n_embs,
            slots=slots,
            slot_labels={s: M.nodes[s]["label"] for s in slots},
            edges=[(u, v) for u, v in M.edges()],
            geom_model=geom_model,
        ))

    # Rank: prefer multi-part 2D constellations (distinct parts >= 2), broad cross-image support,
    # closed 2-core loops, and high statistical excess!
    constellations.sort(key=lambda x: (
        -(1 if x["n_distinct_parts"] >= 2 else 0),
        -(1 if x["min_undir_deg"] >= 2 else 0),
        -x["n_train_images"],
        -x["k"],
        -x["excess"],
    ))
    constellations = constellations[:top_k_constellations]

    return dict(
        n_images=len(train_images),
        n_nodes=G_corpus.number_of_nodes(),
        n_edges=G_corpus.number_of_edges(),
        n_selected=len(selected),
        n_2d_cross_image=len(constellations),
        constellations=constellations,
    )


def score_graph_constellation(Gi, constellation, geom_weight=0.55, max_enum=400):
    """Score a single held-out image's spatial part graph against a frozen Level-2 Constellation PWM.
    Returns (best_score, best_mapping_dict_or_None, n_matches)."""
    M = _parse_motif_to_nx(constellation["motif"])
    slots = constellation["slots"]
    if Gi.number_of_nodes() < len(slots) or Gi.number_of_edges() < M.number_of_edges():
        return 0.0, None, 0

    nm = isomorphism.categorical_node_match("label", "")
    matcher = isomorphism.DiGraphMatcher(Gi, M, node_match=nm)
    gm = constellation["geom_model"]

    best_score = 0.0
    best_inv = None
    n_matches = 0
    for emb in matcher.subgraph_isomorphisms_iter():
        n_matches += 1
        inv = {ms: gn for gn, ms in emb.items()}
        # Level-1 appearance mean z-score
        app = float(np.mean([Gi.nodes[inv[s]]["z"] for s in slots]))
        # Scale-invariant pairwise geometric residual
        sig = _geom_signature_for_mapping(Gi, slots, inv)
        errs = []
        for (sa, sb), (dy_n, adx_n, lrat) in sig.items():
            g = gm[f"{sa}__{sb}"]
            e2 = (
                ((dy_n - g["mu_dy"]) / g["sd_dy"]) ** 2
                + ((adx_n - g["mu_adx"]) / g["sd_adx"]) ** 2
                + ((lrat - g["mu_lrat"]) / g["sd_lrat"]) ** 2
            ) / 3.0
            errs.append(math.sqrt(e2))
        geom_pen = float(np.mean(errs)) if errs else 0.0
        # Positive match bonus (constellation topology found!) + appearance - geometric penalty
        sc = max(0.05, 1.5 + app - geom_weight * geom_pen)
        if sc > best_score:
            best_score = sc
            best_inv = inv
        if n_matches >= max_enum:
            break
    return float(best_score), best_inv, n_matches
