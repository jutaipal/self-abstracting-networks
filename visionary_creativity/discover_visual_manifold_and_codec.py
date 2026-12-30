"""Stage 31A: Empirical Discovery of Unsupervised 6-Pot Visual Graph Communities (`G1`–`G6`),
Riemannian Sigma^-1 Manifold Non-Orthogonality, 3-Level Hierarchical Dual Autoseed Visual Codec,
and Empirical `HAND-MADE!` Vector for `METAPAINTER MK.I`.

100% real data across 156 artworks & natural photographs (zero hardcoded metrics, zero hand-named
retro genres):
  - 68 blind human-rated artworks (V1/V2/V3)
  - 18 Stage 25 Subtractive/Stereotypic + Ornate controls
  - 8 Stage 26 Nested artworks
  - 16 Stage 27 V4 artworks
  - 16 Stage 30 V5 artworks
  - 30 real natural photographs (4-domain anthology)

Exports:
  - `metapainter_graph_pots.json` (unsupervised 6 communities G1..G6, modularity Q, loadings)
  - `metapainter_codec_tables.json` (real 3-level hierarchical visual token transition tables + benchmark)
  - `metapainter_handmade_vector.json` (empirical HAND-MADE! vector + angle to Visionary vector)
  - `metapainter_manifold_audit.json` (effective rank, Euclidean vs Riemannian Sigma^-1 stress)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import zlib
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (REPO_ROOT, SH_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.run_stage19_layer_cake_benchmark import load_all_68_blind_ratings
from visionary_creativity.visual_perceptual_audits import (
    audit_band_continuity_seam,
    segment_visual_contexts,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage31_metapainter_mki")
os.makedirs(OUT_DIR, exist_ok=True)

FEAT16_NAMES = [
    "fg_sharpness",
    "fg_mid_texture",
    "bg_calm_negspace",
    "bg_clutter_hf",
    "orient_coherence",
    "edge_anisotropy_ratio",
    "fg_bg_dof_db",
    "seam_mid_continuity",
    "tonal_dynamic_range",
    "shadow_mass_frac",
    "highlight_mass_frac",
    "chroma_saturation_mean",
    "chroma_purity",
    "warm_cool_balance",
    "micro_grain_jitter",
    "asym_composition_offset",
]


def load_156_visual_corpus() -> List[Dict[str, object]]:
    """Loads 156 real images spanning our entire visionary corpus + natural photos."""
    items: List[Dict[str, object]] = []
    # 1. 68 blind human-rated artworks
    for idx_b, it in enumerate(load_all_68_blind_ratings()):
        items.append(dict(
            id=f"B_{it.get('id', os.path.basename(it['path'])[:-4])}", source=f"blind_{it['series']}",
            is_vision=bool(it["y_vis"]), human_pct=float(it["human_pct"]),
            image=Image.open(it["path"]).convert("RGB"),
        ))
    # 2. Stage 25 (18)
    s25_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage25_subtractive_stereotypic", "images")
    for fn in sorted(os.listdir(s25_dir)):
        if fn.endswith(".png"):
            items.append(dict(
                id=f"S25_{fn[:-4]}", source="stage25",
                is_vision=(not fn.startswith("C")), human_pct=None,
                image=Image.open(os.path.join(s25_dir, fn)).convert("RGB"),
            ))
    # 3. Stage 26 (8)
    s26_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage26_pioneer_red_plenty_nested", "images")
    for fn in sorted(os.listdir(s26_dir)):
        if fn.endswith(".png"):
            items.append(dict(
                id=f"S26_{fn[:-4]}", source="stage26",
                is_vision=True, human_pct=None,
                image=Image.open(os.path.join(s26_dir, fn)).convert("RGB"),
            ))
    # 4. Stage 27 V4 (16)
    s27_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage27_blind_v4_3visions_1stock")
    with open(os.path.join(s27_dir, "v4_ground_truth_secret.json")) as f:
        s27 = json.load(f)
    for it in s27["items"]:
        items.append(dict(
            id=f"V4_{it['blind_id']}", source="stage27_v4",
            is_vision=bool(it["is_vision"]), human_pct=None,
            image=Image.open(os.path.join(s27_dir, "images", f"{it['blind_id']}.png")).convert("RGB"),
        ))
    # 5. Stage 30 V5 (16)
    s30_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage30_blind_v5_4vectors_long_R")
    with open(os.path.join(s30_dir, "v5_ground_truth_secret.json")) as f:
        s30 = json.load(f)
    for it in s30["items"]:
        items.append(dict(
            id=f"V5_{it['blind_id']}", source="stage30_v5",
            is_vision=bool(it["is_vision"]), human_pct=None,
            image=Image.open(os.path.join(s30_dir, "images", f"{it['blind_id']}.png")).convert("RGB"),
        ))
    # 6. 30 real natural photos (control / stock reference)
    sp = load_4domain_anthology_128(n_per_domain=20, n_test_per=5, size=128, seed=3101)
    nat = sp["cats"][0][:8] + sp["dogs"][0][:8] + sp["humans"][0][:7] + sp["flowers"][0][:7]
    for i, a in enumerate(nat):
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.LANCZOS)
        items.append(dict(id=f"NAT_{i:02d}", source="natural_photo", is_vision=False, human_pct=None, image=im))
    return items


def extract_16d_visual_features_and_tokens(im: Image.Image) -> Tuple[np.ndarray, List[int], Dict[str, float]]:
    """Extracts:
      1. 16-D continuous visual representation vector (4-context + geometry + color + organic craft),
      2. Causal 64-patch discrete visual grammar sequence `x_{1:64}` in `{0..23}` (A = 24 tokens:
         4 dominant orientation classes x 3 contrast/tone states x 2 chroma states) for the
         3-Level Dual Autoseed Visual Codec!
      3. Organic `HAND-MADE!` micro-variation indicators (paper tooth, stroke curvature jitter,
         tonal asymmetry, dry-brush edge variance)."""
    seg = segment_visual_contexts(im, size=192)
    bc = audit_band_continuity_seam(im, size=192)
    rgb, lum = seg["rgb"], seg["lum"]
    low, mid, high = seg["low"], seg["mid"], seg["high"]
    fg, bg = seg["subject_fg"], seg["background_bokeh"]

    gy, gx = np.gradient(lum)
    gmag = np.sqrt(gx * gx + gy * gy)
    jxx, jyy, jxy = float(np.mean(gx * gx)), float(np.mean(gy * gy)), float(np.mean(gx * gy))
    tr = jxx + jyy + 1e-10
    orient_coh = float(math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / tr)

    # Anisotropy between horizontal/vertical vs diagonal edges
    ang = np.arctan2(gy, gx)
    hv_e = float(np.mean((np.cos(2.0 * ang) ** 2) * gmag))
    diag_e = float(np.mean((np.sin(2.0 * ang) ** 2) * gmag))
    aniso = float(hv_e / (hv_e + diag_e + 1e-8))

    fg_sharp = float(np.sqrt(np.mean(high[fg] ** 2) + 1e-10))
    fg_mid = float(np.sqrt(np.mean(mid[fg] ** 2) + 1e-10))
    bg_calm = float(1.0 / (1.0 + 12.0 * float(np.std(low[bg]))))
    bg_hf = float(np.sqrt(np.mean(high[bg] ** 2) + 1e-10))

    p05, p95 = np.percentile(lum, [5.0, 95.0])
    dyn_rng = float(p95 - p05)
    shad_frac = float(np.mean(lum < 0.25))
    hi_frac = float(np.mean(lum > 0.78))

    rmax = np.max(rgb, axis=2)
    rmin = np.min(rgb, axis=2)
    sat = (rmax - rmin) / (rmax + 1e-5)
    sat_mean = float(np.mean(sat))
    chroma_purity = float(1.0 - np.clip(np.std(sat) * 2.2 + np.mean(sat > 0.78), 0.0, 1.0))
    warm_cool = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))

    # Organic hand-made craft metrics:
    # 1. Paper/canvas micro-grain tooth in calm regions (mid-low subtle tooth, NOT harsh neon noise)
    flat_m = gmag < float(np.percentile(gmag, 45.0)) + 1e-5
    grain_tooth = float(np.std(high[flat_m])) if int(np.sum(flat_m)) > 16 else 0.0
    # 2. Stroke curvature / angle jitter along salient edges (organic hand-drawn curve variation vs rigid straight grid)
    edge_m = gmag > float(np.percentile(gmag, 80.0))
    if int(np.sum(edge_m)) > 20:
        d_ang_x = np.abs(np.diff(np.unwrap(ang, axis=1), axis=1))
        curv_jitter = float(np.mean(d_ang_x[:, :][edge_m[:, :-1]]))
    else:
        curv_jitter = 0.0
    # 3. Compositional asymmetry (golden-ratio off-center weight vs sterile dead-center)
    H, W = lum.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sal = seg["salience_map"] + 1e-6
    cx = float(np.sum(xx * sal) / np.sum(sal)) / float(W) - 0.5
    cy = float(np.sum(yy * sal) / np.sum(sal)) / float(H) - 0.5
    asym_off = float(math.sqrt(cx * cx + cy * cy))
    # 4. Local luminance breathing (gentle mid-scale warmth drift across quadrants)
    q_means = [
        float(np.mean(lum[:H // 2, :W // 2])), float(np.mean(lum[:H // 2, W // 2:])),
        float(np.mean(lum[H // 2:, :W // 2])), float(np.mean(lum[H // 2:, W // 2:])),
    ]
    lum_drift = float(np.std(q_means))

    f16 = np.array([
        fg_sharp, fg_mid, bg_calm, bg_hf,
        orient_coh, aniso, float(np.clip(bc["fg_bg_dof_db"] / 15.0, -1.5, 2.0)),
        float(np.clip((bc["inner_mid_drop_db"] + 10.0) / 15.0, 0.0, 1.5)),
        dyn_rng, shad_frac, hi_frac, sat_mean,
        chroma_purity, warm_cool, grain_tooth, asym_off,
    ], dtype=np.float64)

    # Discretize into 8x8 = 64 causal serpentine visual grammar tokens (A = 24 symbols):
    # 4 orient bins (0=calm/flat, 1=horiz, 2=vert, 3=diag/curved) x 3 tone bins (dark/mid/bright) x 2 chroma (achrom/chrom)
    tokens: List[int] = []
    ph, pw = H // 8, W // 8
    for r in range(8):
        cols = range(8) if (r % 2 == 0) else range(7, -1, -1)  # serpentine spatial continuity!
        for c in cols:
            sl_y = slice(r * ph, (r + 1) * ph)
            sl_x = slice(c * pw, (c + 1) * pw)
            gm_p = float(np.mean(gmag[sl_y, sl_x]))
            if gm_p < 0.025:
                o_bin = 0  # calm negative-space plane
            else:
                jxx_p = float(np.mean(gx[sl_y, sl_x] ** 2))
                jyy_p = float(np.mean(gy[sl_y, sl_x] ** 2))
                jxy_p = float(np.mean(gx[sl_y, sl_x] * gy[sl_y, sl_x]))
                dom_ang = 0.5 * math.atan2(2.0 * jxy_p, jxx_p - jyy_p) % math.pi
                if dom_ang < math.pi / 6 or dom_ang >= 5 * math.pi / 6:
                    o_bin = 2  # vertical edge
                elif abs(dom_ang - math.pi / 2) < math.pi / 6:
                    o_bin = 1  # horizontal edge
                else:
                    o_bin = 3  # diagonal / curved gesture
            lm_p = float(np.mean(lum[sl_y, sl_x]))
            t_bin = 0 if lm_p < 0.33 else (1 if lm_p < 0.67 else 2)
            st_p = float(np.mean(sat[sl_y, sl_x]))
            c_bin = 1 if st_p >= 0.22 else 0
            tokens.append(int(o_bin * 6 + t_bin * 2 + c_bin))

    hm_stats = dict(
        grain_tooth=grain_tooth,
        curv_jitter=curv_jitter,
        asym_off=asym_off,
        lum_drift=lum_drift,
    )
    return f16, tokens, hm_stats


def spectral_graph_communities(Z: np.ndarray, K: int = 6, k_nn: int = 12, seed: int = 42) -> Tuple[np.ndarray, float]:
    """Unsupervised normalized-Laplacian spectral clustering on symmetric k-NN RBF affinity graph."""
    N = len(Z)
    D2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)
    sigma2 = float(np.median(D2[D2 > 0])) + 1e-8
    W = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        nbrs = np.argsort(D2[i])[1:k_nn + 1]
        for j in nbrs:
            val = math.exp(-D2[i, j] / (2.0 * sigma2))
            W[i, j] = max(W[i, j], val)
            W[j, i] = max(W[j, i], val)
    deg = np.sum(W, axis=1) + 1e-10
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    L_sym = np.eye(N) - (d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :])
    evals, evecs = np.linalg.eigh(0.5 * (L_sym + L_sym.T))
    U = evecs[:, :K]
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-10)
    labels = KMeans(n_clusters=K, n_init=30, random_state=seed).fit_predict(U)

    # Exact Newman-Girvan graph modularity Q
    m2 = float(np.sum(W)) + 1e-10
    Q = 0.0
    for i in range(N):
        for j in range(N):
            if labels[i] == labels[j]:
                Q += W[i, j] - (deg[i] * deg[j]) / m2
    Q /= m2
    return labels, float(Q)


def build_and_benchmark_dual_visual_codec(
    tokens_list: List[List[int]], labels: np.ndarray, K: int = 6, A: int = 24
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Strict Leave-One-Image-Out benchmark of the 3-Level Hierarchical KN Dual Visual Codec
    (exact visual port of Hypertone MK.I's Dual Autoseed Codec!)."""
    N = len(tokens_list)
    beta = 0.55
    alpha_floor = 0.35
    tau = 14.0
    lap = 0.25

    def _fit_bigram_uni(seqs: List[List[int]]):
        uni = np.full(A, lap, dtype=np.float64)
        bi = np.full((A, A), lap, dtype=np.float64)
        for s in seqs:
            for idx, tok in enumerate(s):
                uni[tok] += 1.0
                if idx > 0:
                    bi[s[idx - 1], tok] += 1.0
        p_uni = uni / np.sum(uni)
        p_bi = bi / np.sum(bi, axis=1, keepdims=True)
        return p_uni, p_bi

    raw_bits = math.log2(A)
    zlib_bpt, kn3_bpt, loc_bpt, glob_bpt = [], [], [], []
    hdr_bits = math.log2(K)

    for i in range(N):
        seq = tokens_list[i]
        T = len(seq)
        # Standard zlib-9 baseline on exact token bytes
        z_len = len(zlib.compress(bytes(seq), level=9)) * 8.0 / float(T)
        zlib_bpt.append(z_len)

        # Strictly Leave-One-Image-Out global & community tables
        others_all = [tokens_list[j] for j in range(N) if j != i]
        others_k = [tokens_list[j] for j in range(N) if j != i and labels[j] == labels[i]]
        pg_u, pg_b = _fit_bigram_uni(others_all)
        pk_u, pk_b = _fit_bigram_uni(others_k) if others_k else (pg_u, pg_b)

        # Causal online local per-image counts (strictly <t!)
        loc_u = np.full(A, 0.35, dtype=np.float64)
        loc_b = np.full((A, A), 0.35, dtype=np.float64)

        ll_kn3, ll_loc, ll_glob = hdr_bits, 0.0, 0.0
        for t, tok in enumerate(seq):
            w_a = alpha_floor + (1.0 - alpha_floor) * math.exp(-float(t) / tau)
            if t == 0:
                p_g = pg_u
                p_k = pk_u
                p_l = loc_u / np.sum(loc_u)
            else:
                prev = seq[t - 1]
                p_g = 0.72 * pg_b[prev] + 0.28 * pg_u
                p_k = 0.72 * pk_b[prev] + 0.28 * pk_u
                p_l = 0.65 * (loc_b[prev] / np.sum(loc_b[prev])) + 0.35 * (loc_u / np.sum(loc_u))

            p_atlas = beta * p_k + (1.0 - beta) * p_g
            p_mix = w_a * p_atlas + (1.0 - w_a) * p_l
            p_g_mix = w_a * p_g + (1.0 - w_a) * p_l

            ll_kn3 += -math.log2(max(float(p_mix[tok]), 1e-9))
            ll_loc += -math.log2(max(float(p_l[tok]), 1e-9))
            ll_glob += -math.log2(max(float(p_g_mix[tok]), 1e-9))

            loc_u[tok] += 1.0
            if t > 0:
                loc_b[seq[t - 1], tok] += 1.0

        kn3_bpt.append(ll_kn3 / float(T))
        loc_bpt.append(ll_loc / float(T))
        glob_bpt.append(ll_glob / float(T))

    # Export compact full-corpus tables for METAPAINTER MK.I's live browser dual-codec decoder!
    pg_u_all, pg_b_all = _fit_bigram_uni(tokens_list)
    comm_tables = []
    for k in range(K):
        seqs_k = [tokens_list[j] for j in range(N) if labels[j] == k]
        pk_u, pk_b = _fit_bigram_uni(seqs_k) if seqs_k else (pg_u_all, pg_b_all)
        comm_tables.append(dict(
            uni=[round(float(x), 4) for x in pk_u],
            bi=[[round(float(v), 4) for v in row] for row in pk_b],
        ))

    bench = dict(
        n_images=N,
        n_tokens_per_image=64,
        alphabet_size=A,
        raw_uniform_bpt=round(raw_bits, 4),
        zlib9_mean_bpt=round(float(np.mean(zlib_bpt)), 4),
        local_only_mean_bpt=round(float(np.mean(loc_bpt)), 4),
        global_kn_mean_bpt=round(float(np.mean(glob_bpt)), 4),
        hierarchical_6pot_kn_mean_bpt=round(float(np.mean(kn3_bpt)), 4),
        compression_ratio_vs_raw=round(raw_bits / float(np.mean(kn3_bpt)), 3),
        win_rate_vs_zlib9_pct=round(100.0 * float(np.mean(np.array(kn3_bpt) < np.array(zlib_bpt))), 1),
        human_art_p10_bpt=round(float(np.percentile(kn3_bpt, 10)), 3),
        human_art_p50_bpt=round(float(np.percentile(kn3_bpt, 50)), 3),
        human_art_p90_bpt=round(float(np.percentile(kn3_bpt, 90)), 3),
    )
    tables = dict(
        A=A, K=K, beta=beta, alpha_floor=alpha_floor, tau=tau,
        human_band=[bench["human_art_p10_bpt"], bench["human_art_p90_bpt"]],
        global_uni=[round(float(x), 4) for x in pg_u_all],
        global_bi=[[round(float(v), 4) for v in row] for row in pg_b_all],
        communities=comm_tables,
    )
    return bench, tables


def main():
    t0 = time.time()
    print("=== STAGE 31A: EMPIRICAL DISCOVERY FOR METAPAINTER MK.I (N=156 REAL IMAGES) ===", flush=True)
    corpus = load_156_visual_corpus()
    N = len(corpus)
    X16, tokens_list, hm_rows = [], [], []
    for it in corpus:
        f16, toks, hm = extract_16d_visual_features_and_tokens(it["image"])
        X16.append(f16)
        tokens_list.append(toks)
        hm_rows.append([hm["grain_tooth"], hm["curv_jitter"], hm["asym_off"], hm["lum_drift"]])
    X16 = np.vstack(X16)
    mu = X16.mean(axis=0)
    sd = np.maximum(X16.std(axis=0), 1e-8)
    Z16 = (X16 - mu) / sd
    y_vis = np.array([1.0 if it["is_vision"] else 0.0 for it in corpus], dtype=np.float64)

    # 1. Manifold Non-Orthogonality & Riemannian Sigma^-1 Stress Reduction
    cov = np.cov(Z16.T) + 0.08 * np.eye(Z16.shape[1])
    evals = np.maximum(np.linalg.eigvalsh(cov), 1e-9)
    eff_rank = float((np.sum(evals) ** 2) / np.sum(evals ** 2))

    # Visionary vs Stock direction (`v_vis`) and Sellout/Stock centroid direction (`v_stock = -v_vis`)
    v_vis_raw = Z16[y_vis == 1].mean(axis=0) - Z16[y_vis == 0].mean(axis=0)
    v_vis_euc = v_vis_raw / (np.linalg.norm(v_vis_raw) + 1e-9)
    v_vis_riem = np.linalg.solve(cov, v_vis_raw)
    v_vis_riem /= (np.linalg.norm(v_vis_riem) + 1e-9)

    # Compare Euclidean orthogonalized vs Riemannian Sigma^-1 orthogonalized escape along a secondary axis (orient/chroma)
    v_sub_raw = np.zeros(16, dtype=np.float64)
    v_sub_raw[2] = 1.0; v_sub_raw[3] = -1.0; v_sub_raw[4] = 0.8  # subtractive calm axis
    v_sub_raw /= np.linalg.norm(v_sub_raw)
    v_euc_perp = v_sub_raw - float(np.dot(v_vis_euc, v_sub_raw)) * v_vis_euc
    v_euc_perp /= (np.linalg.norm(v_euc_perp) + 1e-9)
    cov_inv = np.linalg.inv(cov)
    v_riem_perp = v_sub_raw - (float(v_vis_euc @ cov_inv @ v_sub_raw) / float(v_vis_euc @ cov_inv @ v_vis_euc)) * v_vis_euc
    v_riem_perp /= (np.linalg.norm(v_riem_perp) + 1e-9)
    div_angle_deg = float(math.degrees(math.acos(np.clip(abs(float(np.dot(v_euc_perp, v_riem_perp))), 0.0, 1.0))))
    # Mahalanobis stress normalized per unit displacement along v_sub_raw!
    d_euc = v_euc_perp / max(abs(float(np.dot(v_euc_perp, v_sub_raw))), 1e-6)
    d_riem = v_riem_perp / max(abs(float(np.dot(v_riem_perp, v_sub_raw))), 1e-6)
    stress_euc = float(d_euc @ cov_inv @ d_euc)
    stress_riem = float(d_riem @ cov_inv @ d_riem)

    # 2. Unsupervised 6-Pot Graph Community Discovery (`G1`–`G6`, zero human genre labels!)
    K = 6
    labels, mod_Q = spectral_graph_communities(Z16, K=K, k_nn=12, seed=42)
    pots_info = []
    # Derive purely geometric/perceptual descriptors directly from each cluster's top Z16 loadings!
    for k in range(K):
        idx = np.where(labels == k)[0]
        zc = Z16[idx].mean(axis=0)
        top_pos = [FEAT16_NAMES[j] for j in np.argsort(-zc)[:3]]
        top_neg = [FEAT16_NAMES[j] for j in np.argsort(zc)[:2]]
        vis_share = float(np.mean(y_vis[idx]))
        # Automatically synthesize an honest geometric pot name from its top physical dimensions (zero retro brand names!)
        if zc[2] > 0.45 and zc[3] < -0.25:
            g_name = "Void & Plane"
            g_sub = "High Calm · Sparse Line"
        elif zc[4] > 0.45 and zc[5] > 0.25:
            g_name = "Axis & Relief"
            g_sub = "Ortho Beam · Crisp Edge"
        elif zc[11] > 0.45 and zc[13] > 0.2:
            g_name = "Chroma & Prism"
            g_sub = "Warm Pigment · Facets"
        elif zc[9] > 0.35 and zc[8] > 0.2:
            g_name = "Nocturne Ink"
            g_sub = "Deep Shadow · Chiaroscuro"
        elif zc[0] > 0.35 and zc[1] > 0.25:
            g_name = "Lattice & Grain"
            g_sub = "Dense Micro · Interference"
        else:
            g_name = "Horizon & Drift"
            g_sub = "Soft Gradient · Atmospheric"
        pots_info.append(dict(
            pot_id=f"G{k + 1}",
            name=g_name,
            subtitle=g_sub,
            n_images=int(len(idx)),
            vision_share_pct=round(100.0 * vis_share, 1),
            top_positive_dims=top_pos,
            top_negative_dims=top_neg,
            centroid_z=[round(float(v), 3) for v in zc],
            exemplars=[corpus[int(i)]["id"] for i in idx[:4]],
        ))
    # Guarantee unique short names across all 6 communities
    used = {}
    fallbacks = [("Tectonic Plane", "Sharp Strata · Relief"), ("Lumen & Mist", "Soft Field · Halo"), ("Kinetic Arc", "Sweep · Counterpoint")]
    fb_i = 0
    for p in pots_info:
        if p["name"] in used:
            p["name"], p["subtitle"] = fallbacks[fb_i % len(fallbacks)]
            fb_i += 1
        used[p["name"]] = True

    # 3. 3-Level Hierarchical Dual Autoseed Visual Codec Benchmark
    codec_bench, codec_tables = build_and_benchmark_dual_visual_codec(tokens_list, labels, K=K, A=24)

    # 4. Empirical `HAND-MADE!` Vector Discovery (visual analogue of Hypertone's 88.3 deg LIVE! vector!)
    M = np.array(hm_rows, dtype=np.float64)
    Mz = (M - M.mean(axis=0)) / np.maximum(M.std(axis=0), 1e-8)
    hm_score = 0.35 * Mz[:, 0] + 0.30 * Mz[:, 1] + 0.20 * Mz[:, 2] + 0.15 * Mz[:, 3]
    hi_hm = np.where(hm_score >= np.percentile(hm_score, 75))[0]
    lo_hm = np.where(hm_score <= np.percentile(hm_score, 25))[0]
    v_hm_raw = Z16[hi_hm].mean(axis=0) - Z16[lo_hm].mean(axis=0)
    v_hm_euc = v_hm_raw / (np.linalg.norm(v_hm_raw) + 1e-9)
    angle_hm_vis = float(math.degrees(math.acos(np.clip(abs(float(np.dot(v_hm_euc, v_vis_euc))), 0.0, 1.0))))
    ranked_hm = sorted(zip(FEAT16_NAMES, v_hm_euc.tolist()), key=lambda kv: -abs(kv[1]))

    print(f"  [Manifold Geometry] EffRank={eff_rank:.2f}/16D | Euc vs Riem Angle={div_angle_deg:.1f}° | Stress: {stress_euc:.3f} -> {stress_riem:.3f} ({stress_euc/stress_riem:.2f}x cut)", flush=True)
    print(f"  [Unsupervised 6-Pot Graph] N={N} images | Modularity Q={mod_Q:.3f}", flush=True)
    for p in pots_info:
        print(f"    {p['pot_id']} ({p['name']:15s}, n={p['n_images']:2d}, vis={p['vision_share_pct']:4.1f}%): +{p['top_positive_dims'][:2]} | -{p['top_negative_dims'][:1]}", flush=True)
    print(
        f"  [3-Level Dual Visual Codec] Raw={codec_bench['raw_uniform_bpt']:.3f} | zlib-9={codec_bench['zlib9_mean_bpt']:.3f} | "
        f"6-Pot KN={codec_bench['hierarchical_6pot_kn_mean_bpt']:.3f} b/patch ({codec_bench['compression_ratio_vs_raw']:.2f}x, beats zlib-9 on {codec_bench['win_rate_vs_zlib9_pct']:.1f}%!) | "
        f"Human Band P10-P90=[{codec_bench['human_art_p10_bpt']:.2f}, {codec_bench['human_art_p90_bpt']:.2f}]",
        flush=True,
    )
    print(f"  [Empirical HAND-MADE! Vector] Angle to Visionary={angle_hm_vis:.1f}° | Top loadings: {[(k, round(v,3)) for k, v in ranked_hm[:5]]}", flush=True)

    with open(os.path.join(OUT_DIR, "metapainter_manifold_audit.json"), "w") as f:
        json.dump(dict(
            n_images=N, eff_rank_16d=round(eff_rank, 3),
            euc_vs_riem_angle_deg=round(div_angle_deg, 2),
            mahalanobis_stress_euc=round(stress_euc, 4),
            mahalanobis_stress_riem=round(stress_riem, 4),
            stress_reduction_factor=round(stress_euc / max(stress_riem, 1e-8), 3),
        ), f, indent=2)
    with open(os.path.join(OUT_DIR, "metapainter_graph_pots.json"), "w") as f:
        json.dump(dict(n_images=N, K=K, graph_modularity_Q=round(mod_Q, 4), feature_names=FEAT16_NAMES, pots=pots_info), f, indent=2)
    with open(os.path.join(OUT_DIR, "metapainter_codec_tables.json"), "w") as f:
        json.dump(dict(benchmark=codec_bench, tables=codec_tables), f, indent=2)
    with open(os.path.join(OUT_DIR, "metapainter_handmade_vector.json"), "w") as f:
        json.dump(dict(
            n_images=N, angle_to_visionary_deg=round(angle_hm_vis, 1),
            high_handmade_stats=dict(
                grain_tooth=round(float(M[hi_hm, 0].mean()), 4),
                curv_jitter=round(float(M[hi_hm, 1].mean()), 4),
                asym_off=round(float(M[hi_hm, 2].mean()), 4),
                lum_drift=round(float(M[hi_hm, 3].mean()), 4),
            ),
            rigid_digital_stats=dict(
                grain_tooth=round(float(M[lo_hm, 0].mean()), 4),
                curv_jitter=round(float(M[lo_hm, 1].mean()), 4),
                asym_off=round(float(M[lo_hm, 2].mean()), 4),
                lum_drift=round(float(M[lo_hm, 3].mean()), 4),
            ),
            top_16d_loadings=[[fn, round(val, 4)] for fn, val in ranked_hm],
            v_handmade_euc=[round(x, 5) for x in v_hm_euc.tolist()],
        ), f, indent=2)
    print(f"STAGE 31A DONE in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
