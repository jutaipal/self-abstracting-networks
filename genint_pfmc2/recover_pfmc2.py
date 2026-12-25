"""CNN-attribution-to-PFMC2 v0.3 recovery pipeline.

Recovers both:
  1. Rows 1-4 (4 x W PFM) de novo from 1st-order CNN gradient*input attributions + 1-bp ISM calibration.
  2. Row 17 (pfm_position, phi_deg, r_A, z_A) and Row 24 effective steric envelope from 2nd-order
     background-marginalized pairwise spacing x orientation epistasis E_ij(s1, s2, dp) via differentiable
     3D B-DNA inverse geometry optimization.
  3. Explicit identifiability / helical-phase gate so additive-only CNNs (no 3D geometry) output ND rather
     than hallucinated angles.
  4. Valid 27-row `.pfmc2` v0.3 files with Row 21 `evidence_flag = 4` (predicted) and Rows 5-16 strictly `ND`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TFIN3D_PFMC2_DIR = Path('/home/antigravity/jutaipal/TFin3D/pfmc2')
if str(TFIN3D_PFMC2_DIR) not in sys.path:
    sys.path.insert(0, str(TFIN3D_PFMC2_DIR))

from generate_pfmc2 import _write_pfmc2  # noqa: E402
from steric_envelope import B_RISE, B_TWIST, StericEnvelope  # noqa: E402
from steric_kernel import build_steric_kernels, parse_pfmc2_file  # noqa: E402

from genint_pfmc2.genint_pfmc2 import (  # noqa: E402
    BASES,
    MotifModel,
    build_clean_3d_kernels,
    calibrate_thresholds,
    load_panel,
)
from genint_pfmc2.train_cnn import (  # noqa: E402
    RegulatoryDilatedCNN,
    pearson_r,
    predict_batched,
    seqs_to_onehot_tensor,
)


def circular_abs_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _align_pfm_pair(p_pred: np.ndarray, p_true: np.ndarray) -> dict[str, float | int]:
    """Find best shift & strand alignment between predicted PFM (4, Wp) and true PFM (4, Wt)."""
    wp, wt = p_pred.shape[1], p_true.shape[1]
    c_t = p_true - 0.25
    best = dict(corr=-2.0, shift=0, rc=0, ic_cos=0.0)
    for rc in (0, 1):
        pp = p_pred if rc == 0 else p_pred[::-1, ::-1]
        c_p = pp - 0.25
        for sh in range(-wp + 4, wt - 3):
            # sh = index in true PFM where pred col 0 lands
            lo_t = max(0, sh)
            hi_t = min(wt, sh + wp)
            lo_p = lo_t - sh
            hi_p = hi_t - sh
            ov = hi_t - lo_t
            if ov < min(6, wp, wt):
                continue
            a = c_p[:, lo_p:hi_p]
            b = c_t[:, lo_t:hi_t]
            # Penalize missing high-IC columns outside overlap by padding zero-centered
            pad_a = np.zeros_like(c_t)
            pad_a[:, lo_t:hi_t] = a
            num = float(np.sum(pad_a * c_t))
            den = float(np.linalg.norm(pad_a) * np.linalg.norm(c_t) + 1e-12)
            corr = num / den
            if corr > best['corr']:
                # Also compute IC-weighted cosine on overlap
                ic_t = np.maximum(0.0, 2.0 + np.sum(p_true[:, lo_t:hi_t] * np.log2(np.maximum(p_true[:, lo_t:hi_t], 1e-9)), axis=0))
                w_a = (a * ic_t[None, :]).ravel()
                w_b = (b * ic_t[None, :]).ravel()
                ic_cos = float(np.dot(w_a, w_b) / (np.linalg.norm(w_a) * np.linalg.norm(w_b) + 1e-12))
                best = dict(corr=corr, shift=sh, rc=rc, ic_cos=ic_cos, overlap=ov)
    return best


def _transform_pose_to_true_frame(
    pos_pred: float,
    phi_pred: float,
    width_pred: int,
    shift_to_true: int,
    rc_to_true: int,
) -> tuple[float, float]:
    """Map Row 17 (pfm_position, phi_deg) from a shifted/RC de novo PFM frame into the true PFM frame."""
    if rc_to_true == 0:
        # True base 1 is at offset (-shift_to_true) in pred frame -> pred col 0 lands at true col (shift_to_true)
        pos_t = pos_pred + shift_to_true
        phi_t = (phi_pred + shift_to_true * B_TWIST) % 360.0
    else:
        # Pred RC col 0 lands at true col (shift_to_true); pred on strand 1 at pos0=shift_to_true
        pos_t = shift_to_true + width_pred - pos_pred + 1.0
        phi_t = ((shift_to_true + width_pred - 1.0) * B_TWIST - phi_pred + 180.0) % 360.0
    return float(pos_t), float(phi_t)


def discover_denovo_pfms_from_attributions(
    net: RegulatoryDilatedCNN,
    seqs: np.ndarray,
    true_models: list[MotifModel],
    n_attr_seqs: int = 800,
    seqlet_len: int = 14,
    n_ism_bg: int = 16,
    seed: int = 777,
) -> dict:
    """Stage 1: Recover Rows 1-4 PFMs strictly from CNN gradient*input attributions + 1-bp ISM calibration.

    Steps:
      1. Compute gradient*input attributions on held-out sequences.
      2. Extract high-attribution non-overlapping seqlets (local maxima of smoothed importance).
      3. Cluster seqlets by shift/RC-invariant CWM cosine similarity (TF-MoDISco-lite in pure NumPy).
      4. Refine each discovered motif via 1-bp ISM across independent random backgrounds.
      5. Post-hoc Hungarian matching to ground-truth motifs for evaluation only.
    """
    net.eval()
    rng = np.random.default_rng(seed)
    sub_seqs = seqs[:n_attr_seqs]
    L = sub_seqs.shape[1]

    # 1. Batched gradient * input attribution
    attr_list = []
    for i in range(0, len(sub_seqs), 128):
        x = seqs_to_onehot_tensor(sub_seqs[i:i + 128]).requires_grad_(True)
        out = net(x).sum()
        grad = torch.autograd.grad(out, x)[0]
        # Contribution score: (grad - mean_b(grad)) * x (hypothetical-centered grad * input)
        g_cent = grad - grad.mean(dim=1, keepdim=True)
        attr_list.append((g_cent * x).detach().cpu().numpy())
    attrs = np.concatenate(attr_list, axis=0)  # (N, 4, L)
    pos_imp = attrs.sum(axis=1)                # (N, L)

    # 2. Extract non-overlapping high-attribution seqlets
    kernel = np.ones(5, dtype=np.float32) / 5.0
    half = seqlet_len // 2
    seqlets = []  # (score, cwm (4, seqlet_len), seq_oh (4, seqlet_len))
    for n in range(len(sub_seqs)):
        sm = np.convolve(pos_imp[n], kernel, mode='same')
        used = np.zeros(L, dtype=bool)
        for _ in range(4):
            # Mask edges and already-extracted peaks
            cand = sm.copy()
            cand[:half] = -1e9
            cand[L - (seqlet_len - half):] = -1e9
            cand[used] = -1e9
            pk = int(np.argmax(cand))
            if cand[pk] < 0.045:
                break
            lo = pk - half
            hi = lo + seqlet_len
            cwm = attrs[n, :, lo:hi].copy()
            seg = sub_seqs[n, lo:hi]
            oh = np.eye(4, dtype=np.float32)[seg].T
            score = float(np.sum(np.maximum(cwm, 0.0)))
            if score >= 0.35:
                seqlets.append((score, cwm, oh))
            used[max(0, lo - 2):min(L, hi + 2)] = True

    seqlets.sort(key=lambda t: t[0], reverse=True)

    # 3. Greedy shift/RC-invariant seqlet clustering
    def _best_cwm_align(a: np.ndarray, b: np.ndarray, max_sh: int = 4) -> tuple[float, int, int]:
        # Returns (best_cos, shift_of_a_into_b, rc_flag)
        na = float(np.linalg.norm(a) + 1e-9)
        nb = float(np.linalg.norm(b) + 1e-9)
        best_c, best_sh, best_rc = -1.0, 0, 0
        W = a.shape[1]
        for rc in (0, 1):
            aa = a if rc == 0 else a[::-1, ::-1]
            for sh in range(-max_sh, max_sh + 1):
                lo_b = max(0, sh)
                hi_b = min(W, W + sh)
                lo_a = lo_b - sh
                hi_a = hi_b - sh
                cos = float(np.sum(aa[:, lo_a:hi_a] * b[:, lo_b:hi_b]) / (na * nb))
                if cos > best_c:
                    best_c, best_sh, best_rc = cos, sh, rc
        return best_c, best_sh, best_rc

    clusters: list[dict] = []
    # Cap seqlets for crisp speed (top 900 highest-attribution seqlets)
    for score, cwm, oh in seqlets[:900]:
        best_idx, best_cos, best_sh, best_rc = -1, 0.0, 0, 0
        for ci, cl in enumerate(clusters):
            cos, sh, rc = _best_cwm_align(cwm, cl['mean_cwm'], max_sh=4)
            if cos > best_cos:
                best_cos, best_idx, best_sh, best_rc = cos, ci, sh, rc
        if best_idx >= 0 and best_cos >= 0.50:
            cl = clusters[best_idx]
            aa = cwm if best_rc == 0 else cwm[::-1, ::-1]
            oo = oh if best_rc == 0 else oh[::-1, ::-1]
            W = seqlet_len
            lo_b = max(0, best_sh)
            hi_b = min(W, W + best_sh)
            lo_a = lo_b - best_sh
            hi_a = hi_b - best_sh
            cl['sum_cwm'][:, lo_b:hi_b] += aa[:, lo_a:hi_a]
            cl['sum_oh'][:, lo_b:hi_b] += oo[:, lo_a:hi_a]
            cl['count_col'][lo_b:hi_b] += 1.0
            cl['n'] += 1
            cl['mean_cwm'] = cl['sum_cwm'] / np.maximum(cl['count_col'][None, :], 1.0)
        elif len(clusters) < 28:
            clusters.append(
                dict(
                    sum_cwm=cwm.copy(),
                    sum_oh=oh.copy(),
                    count_col=np.ones(seqlet_len, dtype=np.float64),
                    mean_cwm=cwm.copy(),
                    n=1,
                )
            )

    # Filter well-supported clusters and merge any duplicates
    clusters = [c for c in clusters if c['n'] >= 15]
    clusters.sort(key=lambda c: c['n'], reverse=True)
    merged: list[dict] = []
    for cl in clusters:
        dup = False
        for mcl in merged:
            cos, _, _ = _best_cwm_align(cl['mean_cwm'], mcl['mean_cwm'], max_sh=5)
            if cos >= 0.62:
                dup = True
                break
        if not dup:
            merged.append(cl)

    # 4. Trim & 1-bp ISM calibration on clean random backgrounds
    bg_pool = rng.integers(0, 4, size=(n_ism_bg * 4, L), dtype=np.int64)
    bg_preds = predict_batched(net, bg_pool)
    clean_bgs = bg_pool[np.abs(bg_preds) < 0.12][:n_ism_bg]
    if len(clean_bgs) < 4:
        clean_bgs = bg_pool[:n_ism_bg]

    recovered_clusters = []
    for ci, cl in enumerate(merged[:12]):
        raw_p = (cl['sum_oh'] + 0.5) / (cl['sum_oh'].sum(axis=0, keepdims=True) + 2.0)
        ic = np.maximum(0.0, 2.0 + np.sum(raw_p * np.log2(np.maximum(raw_p, 1e-9)), axis=0))
        active_cols = np.where(ic >= 0.30)[0]
        if len(active_cols) < 6:
            continue
        lo, hi = int(active_cols[0]), int(active_cols[-1]) + 1
        trimmed_p = raw_p[:, lo:hi]
        W = hi - lo
        cons = np.argmax(trimmed_p, axis=0)

        # 1-bp ISM around consensus embedded in clean random backgrounds
        p0 = L // 2 - W // 2
        ref_seqs = clean_bgs.copy()
        ref_seqs[:, p0:p0 + W] = cons[None, :]
        ref_y = predict_batched(net, ref_seqs)
        mean_ref_y = float(ref_y.mean())

        # Build all 4*W single-base mutants across clean_bgs
        mut_list = []
        for j in range(W):
            for b in range(4):
                m_s = ref_seqs.copy()
                m_s[:, p0 + j] = b
                mut_list.append(m_s)
        mut_all = np.concatenate(mut_list, axis=0)
        mut_y = predict_batched(net, mut_all).reshape(W, 4, len(clean_bgs)).mean(axis=2)  # (W, 4)
        ism_delta = (mut_y - mean_ref_y).T  # (4, W), <= 0 for deleterious mutations

        # Convert ISM functional effect into calibrated PFM probabilities (combining empirical counts + ISM)
        # Scale tau so strong motif disruption (-0.7) gives log-odds ~ -4.5 (Boltzmann factor)
        logits = 7.5 * ism_delta
        logits -= logits.max(axis=0, keepdims=True)
        ism_p = np.exp(logits)
        ism_p /= ism_p.sum(axis=0, keepdims=True)
        # Blend 50/50 in log-space with aligned high-attribution seqlet empirical frequencies
        blend_log = 0.5 * np.log(np.maximum(trimmed_p, 1e-6)) + 0.5 * np.log(np.maximum(ism_p, 1e-6))
        blend_log -= blend_log.max(axis=0, keepdims=True)
        cal_p = np.exp(blend_log)
        cal_p /= cal_p.sum(axis=0, keepdims=True)

        recovered_clusters.append(
            dict(
                cluster_id=ci,
                n_seqlets=int(cl['n']),
                width=W,
                consensus=''.join(BASES[b] for b in np.argmax(cal_p, axis=0)),
                emp_probs=trimmed_p,
                ism_probs=ism_p,
                probs=cal_p,
                mean_ref_y=mean_ref_y,
            )
        )

    # 5. Post-hoc greedy 1-to-1 matching to true motifs (for evaluation & anchor identification only)
    M = len(true_models)
    K = len(recovered_clusters)
    pairs = []
    for ki in range(K):
        for mi in range(M):
            al = _align_pfm_pair(recovered_clusters[ki]['probs'], true_models[mi].probs)
            pairs.append((al['corr'], ki, mi, al))
    pairs.sort(key=lambda t: t[0], reverse=True)
    matched_k, matched_m = set(), set()
    matches = {}
    for corr, ki, mi, al in pairs:
        if ki in matched_k or mi in matched_m:
            continue
        if corr < 0.45:
            continue
        matched_k.add(ki)
        matched_m.add(mi)
        matches[mi] = dict(cluster_idx=ki, **al, cluster=recovered_clusters[ki])

    return dict(
        n_seqlets=len(seqlets),
        n_clusters=K,
        n_matched=len(matches),
        matches=matches,
        clusters=recovered_clusters,
    )


def extract_cnn_epistasis_tensor(
    net: RegulatoryDilatedCNN,
    motif_probs: list[np.ndarray],
    seq_len: int = 80,
    gaps: tuple[int, ...] = tuple(range(-2, 12)),
    far_gap: int = 22,
    n_bg: int = 16,
    seed: int = 2026,
) -> dict:
    """Stage 2: Compute background-marginalized 2nd-order spacing x orientation epistasis E_ij(s1, s2, dp).

    For each unordered motif pair (m1 <= m2) and all 4 orientations (s1, s2), scans edge-to-edge gaps
    in `gaps` (both m2 downstream of m1 and m2 upstream of m1) plus `far_gap` baseline.
    Returns flat lists of query tuples `(m1, s1, m2, s2, dp, epistasis, o1, o2)` and 3D identifiability stats.
    """
    net.eval()
    rng = np.random.default_rng(seed)
    M = len(motif_probs)
    widths = [p.shape[1] for p in motif_probs]
    cons_fwd = [np.argmax(p, axis=0) for p in motif_probs]
    cons_rev = [3 - c[::-1] for c in cons_fwd]
    cons = [[cons_fwd[m], cons_rev[m]] for m in range(M)]
    lp_fwd = [2.0 * np.log(np.maximum(p, 1e-6)) for p in motif_probs]
    lp_rev = [lp[::-1, ::-1].copy() for lp in lp_fwd]
    lps = [[lp_fwd[m], lp_rev[m]] for m in range(M)]

    # Draw clean random backgrounds with near-zero baseline CNN prediction (no accidental motifs!)
    bg_cand = rng.integers(0, 4, size=(n_bg * 8, seq_len), dtype=np.int64)
    bg_y = predict_batched(net, bg_cand)
    keep = np.where(np.abs(bg_y) < 0.08)[0]
    if len(keep) < n_bg:
        keep = np.argsort(np.abs(bg_y))[:n_bg]
    bgs = bg_cand[keep[:n_bg]]
    y_bg = float(bg_y[keep[:n_bg]].mean())

    # Single-site marginalization y(m, s, pos) at center
    single_y = np.zeros((M, 2), dtype=np.float64)
    for m in range(M):
        w = widths[m]
        p0 = seq_len // 2 - w // 2
        for s in (0, 1):
            arr = bgs.copy()
            arr[:, p0:p0 + w] = cons[m][s][None, :]
            single_y[m, s] = float(predict_batched(net, arr).mean()) - y_bg

    # Build all pairwise query sequences in one fast batched sweep
    configs: list[tuple[int, int, int, int, int, bool]] = []  # (m1, s1, m2, s2, dp, is_far)
    seq_batches: list[np.ndarray] = []

    def _embed_pair(m1: int, s1: int, m2: int, s2: int, dp: int) -> np.ndarray:
        w1, w2 = widths[m1], widths[m2]
        lo_rel = min(0, dp)
        hi_rel = max(w1, dp + w2)
        span = hi_rel - lo_rel
        p1 = (seq_len - span) // 2 - lo_rel
        p2 = p1 + dp
        arr = bgs.copy()
        # Check if overlapping (gap < 0)
        ov_lo = max(p1, p2)
        ov_hi = min(p1 + w1, p2 + w2)
        arr[:, p1:p1 + w1] = cons[m1][s1][None, :]
        arr[:, p2:p2 + w2] = cons[m2][s2][None, :]
        if ov_lo < ov_hi:
            # Resolve 1-2 overlapping bases by MAP product of the two PWMs
            comb = lps[m1][s1][:, ov_lo - p1:ov_hi - p1] + lps[m2][s2][:, ov_lo - p2:ov_hi - p2]
            arr[:, ov_lo:ov_hi] = np.argmax(comb, axis=0)[None, :]
        return arr

    for m1 in range(M):
        w1 = widths[m1]
        for m2 in range(m1, M):
            w2 = widths[m2]
            # Candidate offsets: downstream (w1 + gap) and upstream (-(w2 + gap)) + far baseline
            dp_set = []
            for g in gaps:
                dp_set.append((w1 + g, False))
                dp_set.append((-(w2 + g), False))
            dp_set.append((w1 + far_gap, True))
            # Deduplicate exact dp values
            seen_dp = set()
            unique_dps = []
            for dp, is_far in dp_set:
                if dp not in seen_dp:
                    seen_dp.add(dp)
                    unique_dps.append((dp, is_far))
            for s1 in (0, 1):
                for s2 in (0, 1):
                    for dp, is_far in unique_dps:
                        configs.append((m1, s1, m2, s2, dp, is_far))
                        seq_batches.append(_embed_pair(m1, s1, m2, s2, dp))

    all_seqs = np.concatenate(seq_batches, axis=0)
    all_preds = predict_batched(net, all_seqs, batch_size=1024).reshape(len(configs), n_bg).mean(axis=1)

    # Extract far-spacing baseline per (m1, s1, m2, s2) to subtract global assay saturation/non-linearity
    far_epi: dict[tuple[int, int, int, int], float] = {}
    for idx, (m1, s1, m2, s2, dp, is_far) in enumerate(configs):
        raw_e = float(all_preds[idx]) - y_bg - single_y[m1, s1] - single_y[m2, s2]
        if is_far:
            far_epi[(m1, s1, m2, s2)] = raw_e

    records = []
    close_vals = []
    orient_diffs = []
    by_key: dict[tuple[int, int, int, int, int], float] = {}
    for idx, (m1, s1, m2, s2, dp, is_far) in enumerate(configs):
        if is_far:
            continue
        raw_e = float(all_preds[idx]) - y_bg - single_y[m1, s1] - single_y[m2, s2]
        e_corr = raw_e - far_epi.get((m1, s1, m2, s2), 0.0)
        # Skip severely overlapping cases where MAP base collision broke one of the motifs
        ov = min(widths[m1], dp + widths[m2]) - max(0, dp)
        if ov > 0:
            # Verify both motifs still score reasonably well at the overlap by keeping only ov <= 0 for pure 3D fit
            continue
        o1 = float(np.clip(single_y[m1, s1], 0.05, 0.995))
        o2 = float(np.clip(single_y[m2, s2], 0.05, 0.995))
        records.append((m1, s1, m2, s2, dp, e_corr, o1, o2))
        close_vals.append(e_corr)
        by_key[(m1, s1, m2, s2, dp)] = e_corr

    # Orientation-specificity diagnostic: compare ++ vs +- at identical dp
    for (m1, s1, m2, s2, dp), val in by_key.items():
        if s1 == 0 and s2 == 0 and (m1, 0, m2, 1, dp) in by_key:
            orient_diffs.append(abs(val - by_key[(m1, 0, m2, 1, dp)]))

    close_arr = np.asarray(close_vals, dtype=np.float64)
    epi_rms = float(np.sqrt(np.mean(close_arr ** 2))) if len(close_arr) else 0.0
    epi_max = float(np.max(np.abs(close_arr))) if len(close_arr) else 0.0
    orient_asym = float(np.mean(orient_diffs)) if orient_diffs else 0.0
    # Strict identifiability gate: requires clear short-range epistasis AND orientation dependence
    identifiable = bool(epi_rms >= 0.05 and orient_asym >= 0.03)

    return dict(
        records=records,
        single_y=single_y,
        y_bg=y_bg,
        widths=widths,
        diagnostics=dict(
            n_pairs_evaluated=len(records),
            epistasis_rms=epi_rms,
            epistasis_max_abs=epi_max,
            orientation_asymmetry=orient_asym,
            identifiable=identifiable,
        ),
    )


def differentiable_boltzmann_epistasis(
    pos: torch.Tensor,         # (M,)
    phi_rad: torch.Tensor,     # (M,)
    r_A: torch.Tensor,         # (M,)
    rg_A: torch.Tensor,        # (M,)
    widths: torch.Tensor,      # (M,)
    m1: torch.Tensor,          # (E,) long
    s1: torch.Tensor,          # (E,) float (0 or 1)
    m2: torch.Tensor,          # (E,) long
    s2: torch.Tensor,          # (E,) float (0 or 1)
    dp: torch.Tensor,          # (E,) float
    o1: torch.Tensor,          # (E,) float in (0, 1)
    o2: torch.Tensor,          # (E,) float in (0, 1)
    rg_scale: torch.Tensor,
    j_clash: torch.Tensor,
    j_coop: torch.Tensor,
    coop_readout: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable B-DNA 3D COM + 2-site Boltzmann epistasis forward model (matches steric_kernel.py)."""
    twist_rad = math.radians(B_TWIST)

    def _xyz(idx: torch.Tensor, s: torch.Tensor, p0: torch.Tensor) -> torch.Tensor:
        w = widths[idx]
        p = pos[idx]
        ph = phi_rad[idx]
        r = r_A[idx]
        z_f = (p0 + p - 1.0) * B_RISE
        z_r = (p0 + w - p) * B_RISE
        z = (1.0 - s) * z_f + s * z_r

        phi_f = p0 * twist_rad + ph
        phi_r = (p0 + w - 1.0) * twist_rad - ph + math.pi
        phi = (1.0 - s) * phi_f + s * phi_r
        return torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], dim=-1)

    xyz1 = _xyz(m1, s1, torch.zeros_like(dp))
    xyz2 = _xyz(m2, s2, dp)
    dist = torch.sqrt(torch.sum((xyz1 - xyz2) ** 2, dim=-1) + 1e-6)
    clear = dist - rg_scale * (rg_A[m1] + rg_A[m2])

    clash = torch.sigmoid(-clear / 2.0)
    grazing = (1.0 - clash) * torch.sigmoid((6.5 - clear) / 1.5)

    # Closed-form 4-microstate grand-canonical partition function
    a1 = o1 / (1.0 - o1)
    a2 = o2 / (1.0 - o2)
    boltz_pair = torch.exp(torch.clamp(-j_clash * clash + j_coop * grazing, min=-25.0, max=12.0))
    w12 = a1 * a2 * boltz_pair
    Z = 1.0 + a1 + a2 + w12
    y12 = (a1 + a2 + (2.0 + coop_readout * grazing) * w12) / Z
    return y12 - o1 - o2


def solve_3d_geometry_from_epistasis(
    epi_data: dict,
    anchor_poses: dict[int, dict[str, float]],
    known_rg_scale: float | None = 1.50,
    n_restarts: int = 6,
    seed: int = 123,
) -> dict:
    """Stage 3: Differentiable inverse-geometry recovery of (pfm_position, phi_deg, r_A, rg_A).

    Anchor motifs (`m in anchor_poses`) have fixed (pfm_position, phi_deg, r_A, rg_A); unknown motifs are
    solved strictly from the CNN's 2nd-order epistasis tensor. Biophysical coupling parameters
    (j_clash, j_coop, coop_readout) are learned from the epistasis data (not hardcoded to simulator values).
    """
    torch.manual_seed(seed)
    recs = epi_data['records']
    widths_list = epi_data['widths']
    M = len(widths_list)
    unknown_ids = [m for m in range(M) if m not in anchor_poses]

    if not epi_data['diagnostics']['identifiable']:
        return dict(
            identifiable=False,
            poses={
                m: (
                    dict(**anchor_poses[m], is_anchor=True)
                    if m in anchor_poses
                    else dict(pfm_position=None, phi_deg=None, r_A=None, rg_A=None, is_anchor=False)
                )
                for m in range(M)
            },
            fit_rmse=None,
            fit_r=None,
        )

    m1_t = torch.tensor([r[0] for r in recs], dtype=torch.long)
    s1_t = torch.tensor([r[1] for r in recs], dtype=torch.float32)
    m2_t = torch.tensor([r[2] for r in recs], dtype=torch.long)
    s2_t = torch.tensor([r[3] for r in recs], dtype=torch.float32)
    dp_t = torch.tensor([r[4] for r in recs], dtype=torch.float32)
    e_obs = torch.tensor([r[5] for r in recs], dtype=torch.float32)
    o1_t = torch.tensor([r[6] for r in recs], dtype=torch.float32)
    o2_t = torch.tensor([r[7] for r in recs], dtype=torch.float32)
    widths_t = torch.tensor(widths_list, dtype=torch.float32)

    # Step 3a: Calibrate biophysical coupling constants (j_clash, j_coop, coop_readout) on anchor-anchor pairs
    # if >= 2 anchors exist; otherwise jointly optimize them with all unknown poses.
    anchor_set = set(anchor_poses.keys())
    aa_mask = torch.tensor([(r[0] in anchor_set and r[2] in anchor_set) for r in recs], dtype=torch.bool)

    log_jc = torch.nn.Parameter(torch.tensor(math.log(8.0)))
    log_jg = torch.nn.Parameter(torch.tensor(math.log(1.5)))
    log_cr = torch.nn.Parameter(torch.tensor(math.log(0.5)))
    log_rgs = torch.nn.Parameter(torch.tensor(math.log(known_rg_scale or 1.4)))

    base_pos = torch.tensor([anchor_poses[m]['pfm_position'] if m in anchor_poses else 0.5 * (widths_list[m] + 1.0) for m in range(M)], dtype=torch.float32)
    base_phi = torch.tensor([math.radians(anchor_poses[m]['phi_deg']) if m in anchor_poses else 0.0 for m in range(M)], dtype=torch.float32)
    base_r = torch.tensor([anchor_poses[m]['r_A'] if m in anchor_poses else 13.5 for m in range(M)], dtype=torch.float32)
    base_rg = torch.tensor([anchor_poses[m]['rg_A'] if m in anchor_poses else 11.2 for m in range(M)], dtype=torch.float32)

    if int(aa_mask.sum().item()) >= 40:
        opt_c = torch.optim.Adam([log_jc, log_jg, log_cr] + ([] if known_rg_scale else [log_rgs]), lr=0.05)
        for _ in range(180):
            opt_c.zero_grad()
            pred = differentiable_boltzmann_epistasis(
                base_pos, base_phi, base_r, base_rg, widths_t,
                m1_t[aa_mask], s1_t[aa_mask], m2_t[aa_mask], s2_t[aa_mask],
                dp_t[aa_mask], o1_t[aa_mask], o2_t[aa_mask],
                torch.exp(log_rgs).clamp(0.7, 2.2),
                torch.exp(log_jc).clamp(1.0, 25.0),
                torch.exp(log_jg).clamp(0.05, 6.0),
                torch.exp(log_cr).clamp(0.01, 2.0),
            )
            loss = F.mse_loss(pred, e_obs[aa_mask])
            loss.backward()
            opt_c.step()

    rg_scale_fixed = torch.exp(log_rgs).detach().clamp(0.7, 2.2)
    jc_init = float(torch.exp(log_jc).detach().clamp(1.0, 25.0))
    jg_init = float(torch.exp(log_jg).detach().clamp(0.05, 6.0))
    cr_init = float(torch.exp(log_cr).detach().clamp(0.01, 2.0))

    # Step 3b: Coarse 1D-per-unknown grid search against anchors (when >= 2 anchors exist) to find global basin!
    init_poses: dict[int, tuple[float, float, float]] = {}
    if len(anchor_poses) >= 2:
        phi_grid = np.linspace(0.0, 330.0, 12)
        for u in unknown_ids:
            u_mask = torch.tensor(
                [((r[0] == u and r[2] in anchor_set) or (r[2] == u and r[0] in anchor_set) or (r[0] == u and r[2] == u)) for r in recs],
                dtype=torch.bool,
            )
            if int(u_mask.sum().item()) == 0:
                init_poses[u] = (0.5 * (widths_list[u] + 1.0), 0.0, 13.5)
                continue
            w_u = widths_list[u]
            best_loss = float('inf')
            best_cfg = (0.5 * (w_u + 1.0), 0.0, 13.5)
            with torch.no_grad():
                for p_frac in (0.20, 0.45, 0.70, 0.90):
                    p_cand = 1.0 + p_frac * (w_u - 1.0)
                    for r_cand in (10.5, 14.5, 18.5):
                        for phi_cand in phi_grid:
                            p_v = base_pos.clone(); p_v[u] = p_cand
                            ph_v = base_phi.clone(); ph_v[u] = math.radians(phi_cand)
                            r_v = base_r.clone(); r_v[u] = r_cand
                            pred = differentiable_boltzmann_epistasis(
                                p_v, ph_v, r_v, base_rg, widths_t,
                                m1_t[u_mask], s1_t[u_mask], m2_t[u_mask], s2_t[u_mask],
                                dp_t[u_mask], o1_t[u_mask], o2_t[u_mask],
                                rg_scale_fixed, torch.tensor(jc_init), torch.tensor(jg_init), torch.tensor(cr_init),
                            )
                            l_val = float(F.mse_loss(pred, e_obs[u_mask]).item())
                            if l_val < best_loss:
                                best_loss = l_val
                                best_cfg = (p_cand, phi_cand, r_cand)
            init_poses[u] = best_cfg

    # Step 3c: Joint multi-start differentiable optimization over all unknown TFs (+ coupling fine-tuning)
    best_total_loss = float('inf')
    best_result = None
    rng = np.random.default_rng(seed)
    n_runs = 2 if len(anchor_poses) >= 2 else n_restarts

    for run_idx in range(n_runs):
        u_pos = torch.nn.Parameter(torch.zeros(len(unknown_ids)))
        u_cosphi = torch.nn.Parameter(torch.zeros(len(unknown_ids)))
        u_sinphi = torch.nn.Parameter(torch.zeros(len(unknown_ids)))
        u_r = torch.nn.Parameter(torch.zeros(len(unknown_ids)))
        u_rg = torch.nn.Parameter(torch.full((len(unknown_ids),), 11.2))
        p_jc = torch.nn.Parameter(torch.tensor(math.log(jc_init)))
        p_jg = torch.nn.Parameter(torch.tensor(math.log(jg_init)))
        p_cr = torch.nn.Parameter(torch.tensor(math.log(cr_init)))

        with torch.no_grad():
            for k, u in enumerate(unknown_ids):
                if u in init_poses and run_idx == 0:
                    p0, phi0, r0 = init_poses[u]
                elif u in init_poses:
                    p0, phi0, r0 = init_poses[u]
                    phi0 = (phi0 + rng.uniform(-25.0, 25.0)) % 360.0
                    p0 = float(np.clip(p0 + rng.uniform(-0.8, 0.8), 1.0, widths_list[u]))
                else:
                    p0 = float(rng.uniform(1.5, widths_list[u] - 0.5))
                    phi0 = float(rng.uniform(0.0, 360.0))
                    r0 = float(rng.uniform(10.0, 18.0))
                u_pos[k] = p0
                u_cosphi[k] = math.cos(math.radians(phi0))
                u_sinphi[k] = math.sin(math.radians(phi0))
                u_r[k] = r0

        params = [u_pos, u_cosphi, u_sinphi, u_r, u_rg, p_jc, p_jg, p_cr]
        opt = torch.optim.Adam(params, lr=0.06)

        def _assemble():
            pos_full = base_pos.clone()
            phi_full = base_phi.clone()
            r_full = base_r.clone()
            rg_full = base_rg.clone()
            for k, u in enumerate(unknown_ids):
                pos_full[u] = u_pos[k].clamp(0.5, widths_list[u] + 0.5)
                phi_full[u] = torch.atan2(u_sinphi[k], u_cosphi[k])
                r_full[u] = u_r[k].clamp(7.0, 24.0)
                rg_full[u] = u_rg[k].clamp(9.0, 14.0)
            return pos_full, phi_full, r_full, rg_full

        for step in range(420):
            if step == 260:
                for g in opt.param_groups:
                    g['lr'] = 0.015
            opt.zero_grad()
            pos_f, phi_f, r_f, rg_f = _assemble()
            pred = differentiable_boltzmann_epistasis(
                pos_f, phi_f, r_f, rg_f, widths_t,
                m1_t, s1_t, m2_t, s2_t, dp_t, o1_t, o2_t,
                rg_scale_fixed,
                torch.exp(p_jc).clamp(1.0, 25.0),
                torch.exp(p_jg).clamp(0.05, 6.0),
                torch.exp(p_cr).clamp(0.01, 2.0),
            )
            # Mild physical regularizer on rg_A (~11.2 A) and unit-norm (cos, sin)
            unit_reg = 1e-3 * torch.mean((u_cosphi ** 2 + u_sinphi ** 2 - 1.0) ** 2)
            rg_reg = 2e-3 * torch.mean((u_rg - 11.2) ** 2)
            loss = F.mse_loss(pred, e_obs) + unit_reg + rg_reg
            loss.backward()
            opt.step()

        with torch.no_grad():
            pos_f, phi_f, r_f, rg_f = _assemble()
            pred = differentiable_boltzmann_epistasis(
                pos_f, phi_f, r_f, rg_f, widths_t,
                m1_t, s1_t, m2_t, s2_t, dp_t, o1_t, o2_t,
                rg_scale_fixed,
                torch.exp(p_jc).clamp(1.0, 25.0),
                torch.exp(p_jg).clamp(0.05, 6.0),
                torch.exp(p_cr).clamp(0.01, 2.0),
            )
            mse_val = float(F.mse_loss(pred, e_obs).item())
            if mse_val < best_total_loss:
                best_total_loss = mse_val
                best_result = dict(
                    pos=pos_f.cpu().numpy(),
                    phi_deg=(np.degrees(phi_f.cpu().numpy()) % 360.0),
                    r_A=r_f.cpu().numpy(),
                    rg_A=rg_f.cpu().numpy(),
                    pred=pred.cpu().numpy(),
                    couplings=dict(
                        rg_scale=float(rg_scale_fixed.item()),
                        j_clash=float(torch.exp(p_jc).clamp(1.0, 25.0).item()),
                        j_coop=float(torch.exp(p_jg).clamp(0.05, 6.0).item()),
                        coop_readout=float(torch.exp(p_cr).clamp(0.01, 2.0).item()),
                    ),
                )

    fit_r = pearson_r(e_obs.numpy(), best_result['pred'])
    fit_rmse = float(math.sqrt(best_total_loss))
    coherent_3d = bool(fit_r >= 0.50)

    poses = {}
    for m in range(M):
        if coherent_3d or (m in anchor_poses):
            poses[m] = dict(
                pfm_position=float(best_result['pos'][m]),
                phi_deg=float(best_result['phi_deg'][m]),
                r_A=float(best_result['r_A'][m]),
                rg_A=float(best_result['rg_A'][m]),
                is_anchor=(m in anchor_poses),
            )
        else:
            poses[m] = dict(
                pfm_position=None,
                phi_deg=None,
                r_A=None,
                rg_A=None,
                is_anchor=False,
            )
    return dict(
        identifiable=coherent_3d,
        pre_fit_identifiable=True,
        poses=poses,
        fit_rmse=fit_rmse,
        fit_r=fit_r,
        couplings=best_result['couplings'],
    )


def write_recovered_pfmc2_files(
    out_dir: Path,
    models: list[MotifModel],
    recovered_probs: list[np.ndarray],
    poses: dict[int, dict],
    identifiable: bool,
) -> list[Path]:
    """Serialize recovered motifs as valid 27-row PFMC2 v0.3 files with Row 21 evidence_flag=4 and ND contacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for m_idx, m in enumerate(models):
        p = recovered_probs[m_idx]
        W = p.shape[1]
        matrix = (p * 1000.0).tolist()
        rows12 = [['ND'] * W for _ in range(12)]
        pose = poses[m_idx]
        if identifiable and pose['pfm_position'] is not None:
            pos_val = pose['pfm_position']
            phi_val = pose['phi_deg'] % 360.0
            r_val = pose['r_A']
            rg_val = pose['rg_A']
            z_val = (pos_val - 1.0) * B_RISE
            geom = dict(pfm_position=pos_val, phi=phi_val, r=r_val, z=z_val)
            half_z_bp = 0.85 * rg_val / B_RISE
            phi_half = min(180.0, math.degrees(math.asin(min(1.0, 0.85 * rg_val / max(r_val, 1.0)))))
            env = StericEnvelope(
                n_heavy_atoms=0,  # 0 indicates CNN-inferred effective steric envelope (not crystal atom count)
                rg_A=rg_val,
                r90_A=1.45 * rg_val,
                z_min_bp=pos_val - half_z_bp,
                z_max_bp=pos_val + half_z_bp,
                r_min_A=max(0.0, r_val - 0.85 * rg_val),
                r_max_A=r_val + 0.85 * rg_val,
                phi_half_span_deg=phi_half,
            )
            ev_flag = 1 if pose['is_anchor'] else 4
            com_flag = 0 if pose['is_anchor'] else 1
        else:
            geom = None
            env = None
            ev_flag = 4
            com_flag = 1

        fpath = out_dir / f"{m.record.name}_recovered.pfmc2"
        _write_pfmc2(
            path=fpath,
            matrix=matrix,
            rows=rows12,
            geom=geom,
            motif=dict(study='CNN_recovered', motif_ID=m.record.name),
            pmid='ND',
            pdb='ND',
            contact_prog_line='CNN_attribution_ISM\t0.1.0',
            model_num=0,
            motif_chain='ND',
            partner_chain='ND',
            protein_chain='ND',
            anchor_offset=0,
            evidence_flag=ev_flag,
            frac_flag=1,
            com_flag=com_flag,
            geom_prog_line='genint_pfmc2_inverse\t0.1.0',
            steric_envelope=env,
            groove_occlusion=None,
        )
        written.append(fpath)
    return written


def evaluate_pose_recovery(
    models: list[MotifModel],
    poses: dict[int, dict],
    target_indices: list[int],
    frame_transforms: dict[int, tuple[int, int, int]] | None = None,
) -> dict:
    """Compare recovered Row 17 (pfm_position, phi_deg, r_A) against ground-truth TFin3D coordinates."""
    rows = []
    for m in target_indices:
        r_true = models[m].record
        p_rec = poses[m]
        if p_rec['pfm_position'] is None:
            rows.append(dict(name=r_true.name, identifiable=False))
            continue
        pos_hat = p_rec['pfm_position']
        phi_hat = p_rec['phi_deg']
        if frame_transforms is not None and m in frame_transforms:
            w_p, sh, rc = frame_transforms[m]
            pos_hat, phi_hat = _transform_pose_to_true_frame(pos_hat, phi_hat, w_p, sh, rc)
        d_pos = abs(pos_hat - r_true.pfm_position)
        d_phi = circular_abs_diff_deg(phi_hat, r_true.phi_deg)
        d_phi_mod180 = min(d_phi, abs(180.0 - d_phi))
        d_r = abs(p_rec['r_A'] - r_true.r_A)
        rows.append(
            dict(
                name=r_true.name,
                true_pos=round(r_true.pfm_position, 3),
                rec_pos=round(pos_hat, 3),
                abs_err_pos_bp=round(d_pos, 3),
                true_phi=round(r_true.phi_deg, 2),
                rec_phi=round(phi_hat, 2),
                abs_err_phi_deg=round(d_phi, 2),
                abs_err_phi_mod180_deg=round(d_phi_mod180, 2),
                true_r_A=round(r_true.r_A, 2),
                rec_r_A=round(p_rec['r_A'], 2),
                abs_err_r_A=round(d_r, 2),
            )
        )
    valid = [r for r in rows if 'abs_err_phi_deg' in r]
    summary = (
        dict(
            n_targets=len(valid),
            mae_pos_bp=round(float(np.mean([r['abs_err_pos_bp'] for r in valid])), 3),
            median_err_pos_bp=round(float(np.median([r['abs_err_pos_bp'] for r in valid])), 3),
            mae_phi_deg=round(float(np.mean([r['abs_err_phi_deg'] for r in valid])), 2),
            median_err_phi_deg=round(float(np.median([r['abs_err_phi_deg'] for r in valid])), 2),
            mae_phi_mod180_deg=round(float(np.mean([r['abs_err_phi_mod180_deg'] for r in valid])), 2),
            mae_r_A=round(float(np.mean([r['abs_err_r_A'] for r in valid])), 2),
        )
        if valid
        else dict(n_targets=0, identifiable=False)
    )
    return dict(summary=summary, per_tf=rows)


def run_recovery_pipeline(run_dir: Path | str) -> dict:
    run_path = Path(run_dir)
    ckpt = torch.load(run_path / 'cnn_checkpoint.pt', map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    net = RegulatoryDilatedCNN(channels=cfg['channels'], stem_kernel=cfg['stem_kernel'])
    net.load_state_dict(ckpt['state_dict'])
    net.eval()

    models = load_panel()
    calibrate_thresholds(models, seq_len=cfg['seq_len'], seed=12345)
    M = len(models)

    t0 = time.time()
    print(f"\n=== Running CNN -> PFMC2 recovery on {run_path} (mode={cfg['mode']}) ===")

    # 1. De novo PFM discovery from 1st-order CNN attributions + ISM
    pfm_res = discover_denovo_pfms_from_attributions(net, ckpt['test_seqs'], models)
    pfm_summary = []
    for m_idx, m in enumerate(models):
        if m_idx in pfm_res['matches']:
            mt = pfm_res['matches'][m_idx]
            pfm_summary.append(
                dict(
                    name=m.record.name,
                    matched=True,
                    true_cons=''.join(BASES[b] for b in np.argmax(m.probs, axis=0)),
                    rec_cons=mt['cluster']['consensus'],
                    pfm_corr=round(mt['corr'], 4),
                    ic_cos=round(mt['ic_cos'], 4),
                    shift=int(mt['shift']),
                    rc=int(mt['rc']),
                    n_seqlets=int(mt['cluster']['n_seqlets']),
                )
            )
        else:
            pfm_summary.append(dict(name=m.record.name, matched=False))
    print(f"  Stage 1 (De novo PFMs): matched {pfm_res['n_matched']}/{M} | mean PFM corr={np.mean([x['pfm_corr'] for x in pfm_summary if x['matched']]):.4f} ({time.time()-t0:.1f}s)")

    # 2. Oracle-PFM epistasis extraction & 3D geometry inversion (50% anchors AND 1-anchor global recovery)
    t1 = time.time()
    epi_oracle = extract_cnn_epistasis_tensor(net, [m.probs for m in models], seq_len=cfg['seq_len'])
    print(f"  Stage 2a (Oracle-PFM epistasis): rms={epi_oracle['diagnostics']['epistasis_rms']:.4f}, orient_asym={epi_oracle['diagnostics']['orientation_asymmetry']:.4f}, identifiable={epi_oracle['diagnostics']['identifiable']} ({time.time()-t1:.1f}s)")

    anchors_50 = {
        i: dict(pfm_position=m.record.pfm_position, phi_deg=m.record.phi_deg, r_A=m.record.r_A, rg_A=m.rg_A)
        for i, m in enumerate(models) if m.role == 'anchor'
    }
    hidden_50 = [i for i, m in enumerate(models) if m.role == 'hidden']

    anchors_1 = {
        7: dict(pfm_position=models[7].record.pfm_position, phi_deg=models[7].record.phi_deg, r_A=models[7].record.r_A, rg_A=models[7].rg_A)
    }
    hidden_1 = [i for i in range(M) if i != 7]

    inv_oracle_50 = solve_3d_geometry_from_epistasis(epi_oracle, anchors_50, known_rg_scale=cfg['rg_scale'])
    eval_oracle_50 = evaluate_pose_recovery(models, inv_oracle_50['poses'], hidden_50)

    inv_oracle_1 = solve_3d_geometry_from_epistasis(epi_oracle, anchors_1, known_rg_scale=cfg['rg_scale'], n_restarts=10)
    eval_oracle_1 = evaluate_pose_recovery(models, inv_oracle_1['poses'], hidden_1)

    print(f"  Stage 3a (Oracle-PFM, 50% anchors): {eval_oracle_50['summary']} | epistasis fit_r={inv_oracle_50['fit_r']}")
    print(f"  Stage 3b (Oracle-PFM,  1 anchor  ): {eval_oracle_1['summary']} | epistasis fit_r={inv_oracle_1['fit_r']}")

    # 3. Full End-to-End De-Novo CNN-PFM -> 2nd-order Epistasis -> PFMC2 v0.3 recovery!
    e2e_result = None
    if pfm_res['n_matched'] == M:
        t2 = time.time()
        denovo_probs = []
        frame_xform = {}
        anchors_dn = {}
        for i in range(M):
            mt = pfm_res['matches'][i]
            p_dn = mt['cluster']['probs']
            w_dn, sh, rc = p_dn.shape[1], int(mt['shift']), int(mt['rc'])
            denovo_probs.append(p_dn)
            frame_xform[i] = (w_dn, sh, rc)
            if models[i].role == 'anchor':
                # Express anchor's true crystal pose in its aligned de novo PFM frame
                r_t = models[i].record
                if rc == 0:
                    pos_dn = r_t.pfm_position - sh
                    phi_dn = (r_t.phi_deg - sh * B_TWIST) % 360.0
                else:
                    pos_dn = sh + w_dn - r_t.pfm_position + 1.0
                    phi_dn = ((sh + w_dn - 1.0) * B_TWIST - r_t.phi_deg + 180.0) % 360.0
                anchors_dn[i] = dict(pfm_position=pos_dn, phi_deg=phi_dn, r_A=r_t.r_A, rg_A=models[i].rg_A)

        epi_dn = extract_cnn_epistasis_tensor(net, denovo_probs, seq_len=cfg['seq_len'], seed=3030)
        inv_dn = solve_3d_geometry_from_epistasis(epi_dn, anchors_dn, known_rg_scale=cfg['rg_scale'])
        eval_dn = evaluate_pose_recovery(models, inv_dn['poses'], hidden_50, frame_transforms=frame_xform)

        # Write valid .pfmc2 v0.3 files and verify round-trip parsing + downstream 3D clash AUROC
        pfmc2_dir = run_path / 'recovered_pfmc2'
        written = write_recovered_pfmc2_files(pfmc2_dir, models, denovo_probs, inv_dn['poses'], inv_dn['identifiable'])

        downstream_clash = None
        if inv_dn['identifiable']:
            # Round-trip parse all written v0.3 .pfmc2 files with TFin3D steric_kernel.py!
            parsed_recs = [parse_pfmc2_file(fp) for fp in written]
            # Evaluate clash kernel accuracy on hidden-vs-all non-overlapping pairs in the true frame
            true_ker = build_clean_3d_kernels(models, max_dp=24, rg_scale=cfg['rg_scale'])
            # Build recovered records transformed into true frame for direct dp-aligned comparison
            from steric_kernel import Pfmc2Record
            rec_true_frame = []
            for i, m in enumerate(models):
                w_dn, sh, rc = frame_xform[i]
                pos_t, phi_t = _transform_pose_to_true_frame(
                    inv_dn['poses'][i]['pfm_position'], inv_dn['poses'][i]['phi_deg'], w_dn, sh, rc
                )
                rec_true_frame.append(
                    Pfmc2Record(
                        name=m.record.name, counts=m.record.counts, width=m.record.width,
                        pfm_position=pos_t, phi_deg=phi_t, r_A=inv_dn['poses'][i]['r_A'],
                        z_A=(pos_t - 1.0) * B_RISE,
                        major_base_hb=np.zeros(m.record.width), minor_base_hb=np.zeros(m.record.width),
                        format_version='0.3', envelope=None, occlusion=None, family=m.record.family,
                    )
                )
            rec_ker = build_steric_kernels(rec_true_frame, max_dp=24, mode='v02_sphere', rg_scale=cfg['rg_scale'])
            # Compare C_true vs C_rec across all non-overlapping hidden-involving pairs
            y_t, y_p = [], []
            for m1 in hidden_50:
                for m2 in range(M):
                    w1, w2 = models[m1].record.width, models[m2].record.width
                    for s1 in (0, 1):
                        for s2 in (0, 1):
                            c1, c2 = s1 * M + m1, s2 * M + m2
                            for dp in range(-24, 25):
                                ov = min(w1, dp + w2) - max(0, dp)
                                if ov <= 0:
                                    y_t.append(float(true_ker['clash'][c1, c2, dp + 24]))
                                    y_p.append(float(rec_ker['clash'][c1, c2, dp + 24]))
            y_t = np.asarray(y_t); y_p = np.asarray(y_p)
            y_bin = (y_t >= 0.5).astype(int)
            # Compute AUROC directly via rank statistics
            pos_s = y_p[y_bin == 1]; neg_s = y_p[y_bin == 0]
            auroc = float(np.mean((pos_s[:, None] > neg_s[None, :]) + 0.5 * (pos_s[:, None] == neg_s[None, :]))) if len(pos_s) and len(neg_s) else 0.0
            downstream_clash = dict(
                n_pairs=int(len(y_t)),
                clash_pearson_r=round(pearson_r(y_t, y_p), 4),
                clash_auroc=round(auroc, 4),
                clash_acc=round(float(np.mean((y_p >= 0.5) == (y_t >= 0.5))), 4),
                n_v03_files_parsed=len(parsed_recs),
            )

        e2e_result = dict(
            diagnostics=epi_dn['diagnostics'],
            fit_r=inv_dn['fit_r'],
            fit_rmse=inv_dn['fit_rmse'],
            couplings=inv_dn.get('couplings'),
            pose_recovery=eval_dn,
            downstream_clash=downstream_clash,
            elapsed_sec=round(time.time() - t2, 2),
        )
        print(f"  Stage 3c (End-to-End De-Novo CNN -> PFMC2): {eval_dn['summary']} | clash_eval={downstream_clash}")

    out = dict(
        mode=cfg['mode'],
        pfm_discovery=dict(
            n_seqlets=pfm_res['n_seqlets'],
            n_clusters=pfm_res['n_clusters'],
            n_matched=pfm_res['n_matched'],
            per_tf=pfm_summary,
        ),
        oracle_pfm_epistasis=epi_oracle['diagnostics'],
        oracle_pfm_50pct_anchors=dict(
            identifiable=inv_oracle_50['identifiable'],
            fit_r=inv_oracle_50['fit_r'],
            fit_rmse=inv_oracle_50['fit_rmse'],
            couplings=inv_oracle_50.get('couplings'),
            pose_recovery=eval_oracle_50,
        ),
        oracle_pfm_1_anchor=dict(
            identifiable=inv_oracle_1['identifiable'],
            fit_r=inv_oracle_1['fit_r'],
            fit_rmse=inv_oracle_1['fit_rmse'],
            couplings=inv_oracle_1.get('couplings'),
            pose_recovery=eval_oracle_1,
        ),
        end_to_end_denovo_pfmc2=e2e_result,
    )
    (run_path / 'recovery_summary.json').write_text(json.dumps(out, indent=2) + '\n')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    args = ap.parse_args()
    run_recovery_pipeline(args.run_dir)
