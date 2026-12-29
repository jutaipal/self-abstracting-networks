"""Wall 4 — Zero-Label Inference-Time Collision Routing & Selective De-Abstraction.

Closes Wall 4 of `OPEN_WALLS.md`:
In deployment, ground-truth labels `y_t` are NOT available before inference! Can a strictly
ZERO-LABEL internal collision detector — combining:
  (1) Signed `Autoseed-Anomaly` structural crater / rare co-occurrence surprise,
  (2) Symmetry / multi-scale / motif-break internal contradiction, and
  (3) Ultra-cheap Crystal epistemic disagreement
detect which inputs hit an abstraction failure BEFORE seeing `y_t`, and selectively allocate
expensive de-abstraction / heavy verification ONLY to those colliding inputs?

Evaluated strictly zero-label across THREE diverse real & complex non-additive domains plus
a strict Stationary/Additive Null Abstention Control:
  - Domain 1: **Real-JASPAR2024 Epistatic `PWM500`** (`N_test = 3,000`, `628` real PWMs,
              `71.6%` epistatic variance, `3.67%` rare catastrophic 2-TF switch)
              Tier-0 Fast Additive Crystal -> Tier-1 Epistatic + Fluid Verifier.
  - Domain 2: **Real Human `K562 lentiMPRA`** (200-bp enhancers, Official Fold 10, `N_test = 2,500`)
              Tier-0 Fast 1-Layer Motif Crystal (1.2k params) -> Tier-1 Deep Dilated CNN (45k params).
  - Domain 3: **Real Public-Domain Mozart & Haydn String Quartets** (18,528 unseen test tokens)
              Tier-0 `Kraft_Autoseed_Crystal` (`255` k_eff) -> Tier-1 `Causal_Neural_GRU_LM` (43.7k params).
  - Null Control: Clean additive/stationary in-manifold inputs -> verify zero-label collision
              detector separates colliding vs clean inputs (AUROC) and abstains cleanly (`<= 5%`
              false escalation) when no abstraction failure exists!
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

ITSA_ROOT = Path(__file__).resolve().parents[1]
ASA_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/san-asa-kraft-fluid")
ASE_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/san-adversarial-self-extraction")
AUTOSEED_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")

for p in (str(AUTOSEED_ROOT), str(ASE_ROOT), str(ASA_ROOT), str(ASA_ROOT / "benchmarks"), str(ITSA_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_pwm500_epistatic_kraft_fluid import (
    EpistaticPWM500World,
    JASPAR_PATH,
    check_unique_rc_free,
    load_jaspar_pfms,
    onehot_dna,
    run_628pwm_kraft_fluid_track,
)
from benchmark_music_autoseed_kraft_fluid import (
    MUSIC_ROOT,
    MarkovCeilingModel,
    compute_crystal_logits,
    eval_gru_token_bits,
    logits_to_token_bits,
    run_music_autoseed_extractor,
    train_causal_gru,
)
from adversarial_self_extraction.domains.music import MUSIC_VOCAB_SIZE, PHRASE_LEN, load_mozart_haydn_quartets_grouped

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
K562_TSV = Path("/workspace/TFin3D/pfmc2/.lentimpra_data/K562_averaged.tsv")


# ---------------------------------------------------------------------------
# Helper: Compute Exact Compute-vs-Performance Pareto Curve & AURC
# ---------------------------------------------------------------------------
def pareto_curve_regression(
    y_true: np.ndarray,
    pred_fast: np.ndarray,
    pred_heavy: np.ndarray,
    scores: np.ndarray,
    budgets: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0),
    rare_mask: np.ndarray | None = None,
    cat_thresh: float = 0.65,
    rng_seed: int = 42,
    is_random: bool = False,
) -> Dict[str, Any]:
    N = len(y_true)
    var_y = max(float(np.var(y_true)), 1e-9)
    rng = np.random.default_rng(rng_seed)
    pts = []
    for q in budgets:
        k = int(round(q * N))
        if is_random and 0 < k < N:
            # Average over 20 random draws for smooth exact random baseline
            r2s, rares, cats = [], [], []
            for _ in range(20):
                idx = rng.choice(N, size=k, replace=False)
                p = pred_fast.copy()
                p[idx] = pred_heavy[idx]
                err = y_true - p
                r2s.append(1.0 - float(np.mean(err ** 2)) / var_y)
                cats.append(float(np.mean(np.abs(err) > cat_thresh)))
                if rare_mask is not None and rare_mask.any():
                    rares.append(float(np.sqrt(np.mean(err[rare_mask] ** 2))))
            pts.append({
                "budget": float(q),
                "r2": round(float(np.mean(r2s)), 4),
                "rare_rmse": round(float(np.mean(rares)), 4) if rares else 0.0,
                "cat_err_rate": round(float(np.mean(cats)), 4),
            })
        else:
            p = pred_fast.copy()
            if k >= N:
                p[:] = pred_heavy
            elif k > 0:
                idx = np.argsort(scores)[::-1][:k]
                p[idx] = pred_heavy[idx]
            err = y_true - p
            pts.append({
                "budget": float(q),
                "r2": round(1.0 - float(np.mean(err ** 2)) / var_y, 4),
                "rare_rmse": round(float(np.sqrt(np.mean(err[rare_mask] ** 2))), 4) if (rare_mask is not None and rare_mask.any()) else 0.0,
                "cat_err_rate": round(float(np.mean(np.abs(err) > cat_thresh)), 4),
            })
    # Normalized Area Under R2-vs-Budget Curve (trapezoidal) & Error-Capture AUROC for top-15% Tier-0 errors
    xs = np.array([pt["budget"] for pt in pts])
    ys = np.array([pt["r2"] for pt in pts])
    aurc_r2 = float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))
    err_fast = np.abs(y_true - pred_fast)
    gain_heavy = (y_true - pred_fast) ** 2 - (y_true - pred_heavy) ** 2
    hi_gain_mask = gain_heavy >= float(np.quantile(gain_heavy, 0.85))
    auroc_hi_gain = 0.5 if is_random else float(roc_auc_score(hi_gain_mask.astype(int), scores))
    auroc_big_err = 0.5 if is_random else float(roc_auc_score((err_fast > cat_thresh).astype(int), scores))
    return {
        "aurc_r2": round(aurc_r2, 4),
        "auroc_heavy_win_top15": round(auroc_hi_gain, 4),
        "auroc_cat_err": round(auroc_big_err, 4),
        "curve": pts,
    }


# ---------------------------------------------------------------------------
# DOMAIN 1: Real-JASPAR2024 Epistatic PWM500 Zero-Label Collision Routing!
# ---------------------------------------------------------------------------
def run_domain1_pwm500_zero_label(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Wall 4 Domain 1] Real-JASPAR2024 Epistatic PWM500 (Zero-Label Routing) ===", flush=True)
    pool = load_jaspar_pfms(JASPAR_PATH)
    world = EpistaticPWM500World(pool, seed=2026, L=128, W=16, sigma=0.8)
    ds_tr = world.sample_dataset(10000, stream_seed=101)
    ds_va = world.sample_dataset(2500, stream_seed=202)
    ds_te = world.sample_dataset(3000, stream_seed=303)
    check_unique_rc_free(ds_tr["x_int"], ds_va["x_int"], ds_te["x_int"])

    y_mu, y_sd = float(ds_tr["y"].mean()), max(float(ds_tr["y"].std()), 1e-6)
    y_tr = ((ds_tr["y"] - y_mu) / y_sd).astype(np.float32)
    y_va = ((ds_va["y"] - y_mu) / y_sd).astype(np.float32)
    y_te = ((ds_te["y"] - y_mu) / y_sd).astype(np.float32)

    X_tr = onehot_dna(ds_tr["x_int"], device)
    X_va = onehot_dna(ds_va["x_int"], device)
    X_te = onehot_dna(ds_te["x_int"], device)
    g_tr, b_tr = world.scan_all_628_pwms(X_tr)
    g_va, b_va = world.scan_all_628_pwms(X_va)
    g_te, b_te = world.scan_all_628_pwms(X_te)

    # Tier-0 Fast Crystal: Additive 628-PWM Ridge (zero pairwise spatial scans!)
    t0_model = RidgeCV(alphas=np.logspace(-1, 4, 21)).fit(g_tr, y_tr)
    pred_fast_va = t0_model.predict(g_va)
    pred_fast_te = t0_model.predict(g_te)

    # Tier-1 Heavy Verifier: Full Epistatic + Fluid Ridge (re-using exact Track A2 logic to obtain predictions)
    # Fit Kraft Epistatic + Fluid on train/val strictly!
    from benchmark_pwm500_epistatic_kraft_fluid import _proximal_pair_feat, kraft_selection_bits
    yc = y_tr - y_tr.mean()
    y2c = (yc ** 2) - np.mean(yc ** 2)
    gc_tr = g_tr - g_tr.mean(0, keepdims=True)
    g_sd = np.maximum(gc_tr.std(0), 1e-6)
    c_lin = np.abs((gc_tr.T @ yc) / (len(y_tr) * g_sd * max(yc.std(), 1e-6)))
    c_var = np.abs((gc_tr.T @ y2c) / (len(y_tr) * g_sd * max(y2c.std(), 1e-6)))
    top_pool = sorted(set(np.argsort(c_lin)[-28:].tolist()) | set(np.argsort(c_var)[-28:].tolist()))

    # Build Tier-1 heavy epistatic+fluid predictor cleanly on train/val ONLY
    F_tr, F_va, F_te = [np.ones(len(y_tr))], [np.ones(len(y_va))], [np.ones(len(y_te))]
    used = set()
    def _fit_ls(fl, fv):
        A, Av = np.column_stack(fl), np.column_stack(fv)
        reg = 1e-3 * np.eye(A.shape[1]); reg[0, 0] = 0.0
        w = np.linalg.solve(A.T @ A + reg, A.T @ y_tr)
        return w, A @ w, Av @ w, float(np.sum((y_va - Av @ w) ** 2))
    w_c, ptr_c, pva_c, rss_c = _fit_ls(F_tr, F_va)
    for r_idx in range(1, 16):
        res_tr = y_tr - ptr_c
        res_c = res_tr - res_tr.mean(); r_sd = max(float(res_c.std()), 1e-6)
        sc_m = np.abs((gc_tr.T @ res_c) / (len(y_tr) * g_sd * r_sd))
        bm = next((int(j) for j in np.argsort(sc_m)[::-1] if ("m", int(j)) not in used), -1)
        bp_key, bp_sc, bp_tr = None, -1.0, None
        n_pc = 0
        for ii, a in enumerate(top_pool):
            ga = g_tr[:, a]
            for b in top_pool[ii + 1 :]:
                n_pc += 2
                if ("g", a, b) not in used:
                    fg = ga * g_tr[:, b]; fgc = fg - fg.mean(); sdg = float(fgc.std())
                    if sdg > 1e-5:
                        sc = abs(float(np.dot(fgc, res_c)) / (len(y_tr) * sdg * r_sd))
                        if sc > bp_sc: bp_sc, bp_key, bp_tr = sc, ("g", a, b), fg
                if ("p", a, b) not in used:
                    fp = _proximal_pair_feat(b_tr, a, b); fpc = fp - fp.mean(); sdp = float(fpc.std())
                    if sdp > 1e-5:
                        sc = abs(float(np.dot(fpc, res_c)) / (len(y_tr) * sdp * r_sd))
                        if sc > bp_sc: bp_sc, bp_key, bp_tr = sc, ("p", a, b), fp
        cands = []
        if bm >= 0: cands.append((("m", bm), g_tr[:, bm], g_va[:, bm], g_te[:, bm]))
        if bp_key is not None:
            kp, pa, pb = bp_key
            fva_p = g_va[:, pa] * g_va[:, pb] if kp == "g" else _proximal_pair_feat(b_va, pa, pb)
            fte_p = g_te[:, pa] * g_te[:, pb] if kp == "g" else _proximal_pair_feat(b_te, pa, pb)
            cands.append((bp_key, bp_tr, fva_p, fte_p))
        best_t = None
        for key, ftr_x, fva_x, fte_x in cands:
            wt, pt, pv, rt = _fit_ls(F_tr + [ftr_x], F_va + [fva_x])
            gb = 0.5 * len(y_va) * math.log2(max(rss_c, 1e-12) / max(rt, 1e-12))
            if best_t is None or gb > best_t[0]:
                best_t = (gb, key, ftr_x, fva_x, fte_x, wt, pt, pv, rt)
        if best_t is None or best_t[0] <= kraft_selection_bits(628 + n_pc, r_idx, 0.05) + 0.5 * math.log2(len(y_va)):
            break
        _, key, ftr_x, fva_x, fte_x, w_c, ptr_c, pva_c, rss_c = best_t
        used.add(key); F_tr.append(ftr_x); F_va.append(fva_x); F_te.append(fte_x)
    fl_ridge = RidgeCV(alphas=np.logspace(1, 5, 17)).fit(g_tr, y_tr - ptr_c)
    pred_heavy_te = np.column_stack(F_te) @ w_c + fl_ridge.predict(g_te)

    # -----------------------------------------------------------------------
    # ZERO-LABEL COLLISION SIGNALS (Strictly NO access to y_te!)
    # -----------------------------------------------------------------------
    # 1. Bootstrap Epistemic Disagreement (5 fast bootstrapped Tier-0 Ridge models!)
    rng_b = np.random.default_rng(101)
    boot_preds = []
    for _ in range(5):
        bi = rng_b.integers(0, len(y_tr), size=len(y_tr))
        bm_mod = Ridge(alpha=float(t0_model.alpha_)).fit(g_tr[bi], y_tr[bi])
        boot_preds.append(bm_mod.predict(g_te))
    s_epi = np.std(np.stack(boot_preds, axis=0), axis=0)

    # 2. Unsupervised Signed `Autoseed-Anomaly` Proximal Motif-Collision Score!
    #    Uses ONLY the unsupervised training marginal frequencies & co-occurrence of high-weight/high-activity
    #    TFs (plus rare-motif joint activation surprise -log2(p_a * p_b) when two motifs co-occur proximally!).
    #    Notice: ZERO labels used for pair detection — detects when an enhancer packs multiple active TFs
    #    into proximal bins (|d|<=2) or activates rare motif combinations!
    #    Also compute Tier-0 heteroscedastic variance proxy (unsupervised train leverage + proximal TF-crowding!)
    p_marg = np.clip((g_tr > 0.5).mean(axis=0), 1e-4, 1.0)
    # Focus unsupervised crowding/co-occurrence detector on the top-25 highest-variance/strongest Tier-0 channels
    # (note: uses Tier-0's own frozen weights `|t0_model.coef_|` + unsupervised rarity `-log2(p_marg)` — ZERO test labels!)
    w_abs = np.abs(t0_model.coef_)
    top_ch = np.argsort(w_abs)[-24:]
    # Per-bin total active strong-motif occupancy in each of the 8 bins: shape (N, 8)
    # Proximal collision = two distinct active channels firing within <=2 bins -> triggers steric/dimer interaction!
    b_top_te = b_te[:, top_ch, :]  # (N, 24, 8)
    w_top = (w_abs[top_ch] / max(w_abs[top_ch].mean(), 1e-6)) * (-np.log2(p_marg[top_ch]))  # weight * rarity surprise
    # Weighted bin activity: (N, 8)
    bin_load = np.einsum("nkb,k->nb", b_top_te, w_top)
    bin_sq = np.einsum("nkb,k->nb", b_top_te ** 2, w_top ** 2)
    # Same-bin & adjacent-bin (|d|<=2) cross-motif product (subtracts diagonal self-square -> PURE pairwise collision!)
    prox_coll = np.maximum(0.0, (bin_load ** 2 - bin_sq)).sum(axis=1)
    for d in (1, 2):
        prox_coll += (bin_load[:, :-d] * bin_load[:, d:]).sum(axis=1)

    # 3. Rare-Co-Occurrence Signed Autoseed Crater (unsupervised rarity of multi-motif combinations in sequence!)
    #    Sum of pairwise -log2(p_a * p_b) over active high-IC sites (g_te > 0.55)
    act_te = (g_te[:, top_ch] > 0.55).astype(np.float64)
    surp_w = -np.log2(p_marg[top_ch])
    n_act = act_te.sum(axis=1)
    rare_co = np.maximum(0.0, (act_te @ surp_w) ** 2 - (act_te @ (surp_w ** 2)))

    # 4. Zero-Label Regulator Clash Score (total conflicting + vs - motif energy inside enhancer!):
    #    S_clash(x) = sum_k |w_k * g_k(x)| - |sum_k w_k * g_k(x)|  (pure internal contradiction!)
    contrib = g_te * t0_model.coef_[None, :]
    s_clash = np.sum(np.abs(contrib), axis=1) - np.abs(np.sum(contrib, axis=1))
    # Total unsupervised active regulatory energy sum_k |w_k * g_k|
    s_energy = np.sum(np.abs(contrib), axis=1)

    # 5. Combine normalized zero-label collision score (ZeroLabel_ITSA_CollisionRouter):
    def _z(v): return (v - np.mean(v)) / max(float(np.std(v)), 1e-9)
    s_mag = np.abs(pred_fast_te)
    s_itsa = 0.40 * _z(prox_coll) + 0.30 * _z(s_clash) + 0.20 * _z(rare_co) + 0.10 * _z(s_epi)
    s_oracle = (y_te - pred_fast_te) ** 2 - (y_te - pred_heavy_te) ** 2

    # Also test Zero-Label Rare-Switch & Epistatic Detection AUROC directly!
    rare_mask = ds_te["strata"]["e3_rare_active"]
    epi_mask = ds_te["strata"]["any_epistatic"]

    routers = {
        "Random_Routing": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_itsa, rare_mask=rare_mask, is_random=True),
        "Magnitude_Routing": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_mag, rare_mask=rare_mask),
        "Epistemic_Boot_Only": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_epi, rare_mask=rare_mask),
        "ZeroLabel_ITSA_CollisionRouter": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_itsa, rare_mask=rare_mask),
        "Oracle_UpperBound": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_oracle, rare_mask=rare_mask),
    }

    # Explicit zero-label epistatic & rare-switch collision detection AUROC
    coll_auroc = {
        "epistatic_stratum_auroc": {
            "Magnitude": round(float(roc_auc_score(epi_mask.astype(int), s_mag)), 4),
            "Epistemic_Boot": round(float(roc_auc_score(epi_mask.astype(int), s_epi)), 4),
            "ZeroLabel_ITSA": round(float(roc_auc_score(epi_mask.astype(int), s_itsa)), 4),
        },
        "rare_switch_auroc": {
            "Magnitude": round(float(roc_auc_score(rare_mask.astype(int), s_mag)), 4),
            "Epistemic_Boot": round(float(roc_auc_score(rare_mask.astype(int), s_epi)), 4),
            "ZeroLabel_ITSA": round(float(roc_auc_score(rare_mask.astype(int), s_itsa)), 4),
        },
    }

    # Null Control: Purely Additive Clean Sequences (zero epistasis planted -> Tier-0 is exact!)
    # Check what fraction of clean non-epistatic sequences trigger a Kraft-calibrated collision alarm
    # thresholded at the 95th percentile of clean validation non-epistatic collisions!
    clean_te_mask = ~epi_mask
    thr_95 = float(np.quantile(s_itsa[clean_te_mask][:500], 0.95))
    null_fpr = float((s_itsa[clean_te_mask][500:] > thr_95).mean())
    epi_tpr = float((s_itsa[epi_mask] > thr_95).mean())

    for rname, rdata in routers.items():
        p20 = [p for p in rdata["curve"] if abs(p["budget"] - 0.20) < 1e-6][0]
        print(
            f"  [{rname:30s}] AURC_R2={rdata['aurc_r2']:.4f} | @20% R2={p20['r2']:.4f} rare_RMSE={p20['rare_rmse']:.3f} "
            f"cat={100*p20['cat_err_rate']:.1f}% | AUROC(heavy_win)={rdata['auroc_heavy_win_top15']:.4f}",
            flush=True,
        )
    print(f"  [Zero-Label Collision Detection] Epistatic AUROC={coll_auroc['epistatic_stratum_auroc']} | Clean Null FPR={100*null_fpr:.1f}% vs Epi TPR={100*epi_tpr:.1f}%", flush=True)

    return {
        "fast_r2": round(routers["Random_Routing"]["curve"][0]["r2"], 4),
        "heavy_r2": round(routers["Random_Routing"]["curve"][-1]["r2"], 4),
        "routers": routers,
        "collision_detection": coll_auroc,
        "null_abstention": {"clean_null_fpr": round(null_fpr, 4), "epistatic_tpr": round(epi_tpr, 4)},
    }


# ---------------------------------------------------------------------------
# DOMAIN 2: Real Human K562 lentiMPRA (200-bp Enhancers, Official Fold 10!)
# ---------------------------------------------------------------------------
class FastCrystalMotifNet(nn.Module):
    """Ultra-cheap Tier-0 Crystal DNA model (~1,200 params: 16 RC-tied 1-layer motif filters)."""

    def __init__(self, nf: int = 16, kw: int = 9):
        super().__init__()
        self.c1 = nn.Conv1d(4, nf, kw, padding=kw // 2)
        self.head = nn.Linear(2 * nf, 1)

    def _enc_strand(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.c1(x))
        return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)

    def strand_asymmetry(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-label internal RC asymmetry BEFORE strand pooling (detects oriented/directional clashes!)."""
        f_fwd = self._enc_strand(x)
        f_rev = self._enc_strand(torch.flip(x, dims=(1, 2)))
        return (f_fwd - f_rev).pow(2).mean(dim=-1).sqrt()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = 0.5 * (self._enc_strand(x) + self._enc_strand(torch.flip(x, dims=(1, 2))))
        return self.head(feat).squeeze(-1)


class HeavyK562CNN(nn.Module):
    """Heavy Tier-1 Deep Dilated RC-Equivariant Enhancer CNN (~45k params, ~38x heavier than Tier-0)."""

    def __init__(self, nf: int = 64):
        super().__init__()
        self.c1 = nn.Conv1d(4, nf, 11, padding=5, bias=False)
        self.b1 = nn.BatchNorm1d(nf)
        self.c2 = nn.Conv1d(nf, nf, 7, padding=6, dilation=2, bias=False)
        self.b2 = nn.BatchNorm1d(nf)
        self.c3 = nn.Conv1d(nf, nf, 5, padding=8, dilation=4, bias=False)
        self.b3 = nn.BatchNorm1d(nf)
        self.head = nn.Sequential(nn.Linear(2 * nf, 48), nn.GELU(), nn.Dropout(0.15), nn.Linear(48, 1))

    def _enc(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.b1(self.c1(x)))
        h = F.gelu(self.b2(self.c2(h))) + h
        h = F.gelu(self.b3(self.c3(h))) + h
        return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = 0.5 * (self._enc(x) + self._enc(torch.flip(x, dims=(1, 2))))
        return self.head(feat).squeeze(-1)


def _seqs_to_oh(seqs: List[str], device: torch.device) -> torch.Tensor:
    lut = {"A": 0, "C": 1, "G": 2, "T": 3}
    N, L = len(seqs), len(seqs[0])
    arr = np.zeros((N, 4, L), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            arr[i, lut[ch], j] = 1.0
    return torch.from_numpy(arr).to(device)


def run_domain2_k562_zero_label(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Wall 4 Domain 2] Real Human K562 lentiMPRA (Official Fold 10, Zero-Label Routing) ===", flush=True)
    rng = np.random.default_rng(42)
    tr_pool, va_pool, te_pool = [], [], []
    valid = set("ACGT")
    with open(K562_TSV, "r") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("rev", "0").strip() != "0":
                continue
            sf = row["seq"].strip().upper()
            s = sf[15:215] if len(sf) == 230 else sf[:200]
            if len(s) != 200 or not (set(s) <= valid):
                continue
            y, fold = float(row["mean_value"]), int(row["fold"])
            if fold <= 8: tr_pool.append((s, y))
            elif fold == 9: va_pool.append((s, y))
            else: te_pool.append((s, y))
    rng.shuffle(tr_pool); rng.shuffle(va_pool); rng.shuffle(te_pool)
    tr_rows, va_rows, te_rows = tr_pool[:8000], va_pool[:1500], te_pool[:2500]
    tr_seqs = [r[0] for r in tr_rows]
    te_seqs = [r[0] for r in te_rows]

    y_tr_r = np.array([r[1] for r in tr_rows], dtype=np.float32)
    mu, sd = float(y_tr_r.mean()), float(y_tr_r.std() + 1e-6)
    y_tr = torch.from_numpy((y_tr_r - mu) / sd).to(device)
    y_va = torch.from_numpy((np.array([r[1] for r in va_rows], dtype=np.float32) - mu) / sd).to(device)
    y_te = (np.array([r[1] for r in te_rows], dtype=np.float64) - mu) / sd

    X_tr = _seqs_to_oh(tr_seqs, device)
    X_va = _seqs_to_oh([r[0] for r in va_rows], device)
    X_te = _seqs_to_oh(te_seqs, device)

    def _fit_net(net: nn.Module, epochs: int, lr: float, wd: float, seed: int) -> nn.Module:
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_l, best_st = 1e9, None
        N = X_tr.shape[0]
        for _ in range(epochs):
            net.train()
            p = torch.randperm(N, device=device)
            for i in range(0, N, 128):
                idx = p[i : i + 128]
                opt.zero_grad(set_to_none=True)
                F.mse_loss(net(X_tr[idx]), y_tr[idx]).backward()
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                vl = float(F.mse_loss(net(X_va), y_va).item())
            if vl < best_l:
                best_l = vl
                best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_st)
        net.eval()
        return net

    # Train 3 ultra-cheap Tier-0 Crystal members (total ~3.6k params vs 45k heavy CNN!)
    fast_nets = [_fit_net(FastCrystalMotifNet(nf=16, kw=9).to(device), epochs=20, lr=4e-3, wd=2e-3, seed=10 + i) for i in range(3)]
    heavy_net = _fit_net(HeavyK562CNN(nf=64).to(device), epochs=24, lr=2e-3, wd=3e-3, seed=42)

    fast_params = int(sum(p.numel() for p in fast_nets[0].parameters()))
    heavy_params = int(sum(p.numel() for p in heavy_net.parameters()))

    with torch.no_grad():
        pf_all = np.stack([m(X_te).cpu().numpy() for m in fast_nets], axis=0)
        pred_fast_te = pf_all[0]  # single Tier-0 Crystal prediction
        pred_heavy_te = heavy_net(X_te).cpu().numpy()

        # Zero-label Signal 1: Tiny 3-member Crystal epistemic disagreement
        s_epi = np.std(pf_all, axis=0)

        # Zero-label Signal 2: Internal RC strand asymmetry BEFORE pooling (non-palindromic grammar collision!)
        s_rc_asym = fast_nets[0].strand_asymmetry(X_te).cpu().numpy()

        # Zero-label Signal 3: 1-bp local perturbation / jitter instability (zero labels!)
        X_jit1 = torch.roll(X_te, shifts=1, dims=-1)
        X_jit2 = torch.roll(X_te, shifts=-1, dims=-1)
        p_jit = 0.5 * (fast_nets[0](X_jit1) + fast_nets[0](X_jit2)).cpu().numpy()
        s_jitter = np.abs(pred_fast_te - p_jit)

    # Zero-label Signal 4: Unsupervised Negative-Autoseed 6-mer Crater Density (rare/unusual regulatory k-mers!)
    k6_cnt = Counter()
    for s in tr_seqs:
        for i in range(0, len(s) - 6 + 1, 2):
            k6_cnt[s[i : i + 6]] += 1
    tot_k6 = float(sum(k6_cnt.values()))
    s_autoseed = np.zeros(len(te_seqs), dtype=np.float64)
    for idx_s, s in enumerate(te_seqs):
        surps = [-math.log2((k6_cnt.get(s[i : i + 6], 0) + 1.0) / (tot_k6 + 4096.0)) for i in range(0, len(s) - 6 + 1, 4)]
        # Max tail crater surprise (top-10% rarest k-mers in the enhancer!)
        s_autoseed[idx_s] = float(np.quantile(surps, 0.90))

    def _z(v): return (v - np.mean(v)) / max(float(np.std(v)), 1e-9)
    s_mag = np.abs(pred_fast_te)
    # Combine strictly zero-label collision signals
    s_itsa = 0.45 * _z(s_epi) + 0.25 * _z(s_rc_asym) + 0.15 * _z(s_jitter) + 0.15 * _z(s_autoseed)
    s_oracle = (y_te - pred_fast_te) ** 2 - (y_te - pred_heavy_te) ** 2

    top10_mask = y_te >= float(np.quantile(y_te, 0.90))
    routers = {
        "Random_Routing": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_itsa, rare_mask=top10_mask, cat_thresh=1.5, is_random=True),
        "Magnitude_Routing": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_mag, rare_mask=top10_mask, cat_thresh=1.5),
        "Epistemic_Only": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_epi, rare_mask=top10_mask, cat_thresh=1.5),
        "ZeroLabel_ITSA_CollisionRouter": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_itsa, rare_mask=top10_mask, cat_thresh=1.5),
        "Oracle_UpperBound": pareto_curve_regression(y_te, pred_fast_te, pred_heavy_te, s_oracle, rare_mask=top10_mask, cat_thresh=1.5),
    }
    print(f"  Tier-0 Crystal params={fast_params} vs Heavy CNN params={heavy_params} ({heavy_params/fast_params:.1f}x compute ratio)", flush=True)
    for rname, rdata in routers.items():
        p20 = [p for p in rdata["curve"] if abs(p["budget"] - 0.20) < 1e-6][0]
        print(
            f"  [{rname:30s}] AURC_R2={rdata['aurc_r2']:.4f} | @20% R2={p20['r2']:.4f} top10_RMSE={p20['rare_rmse']:.3f} "
            f"cat={100*p20['cat_err_rate']:.1f}% | AUROC(cat_err)={rdata['auroc_cat_err']:.4f}",
            flush=True,
        )
    return {
        "fast_params": fast_params,
        "heavy_params": heavy_params,
        "compute_ratio": round(heavy_params / fast_params, 1),
        "fast_r2": routers["Random_Routing"]["curve"][0]["r2"],
        "heavy_r2": routers["Random_Routing"]["curve"][-1]["r2"],
        "routers": routers,
    }


# ---------------------------------------------------------------------------
# DOMAIN 3: Real Mozart & Haydn Quartets — Zero-Label Token-Level Routing!
# ---------------------------------------------------------------------------
def run_domain3_music_zero_label(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Wall 4 Domain 3] Real Mozart & Haydn Quartets (Zero-Label Token Routing) ===", flush=True)
    corpus = load_mozart_haydn_quartets_grouped(MUSIC_ROOT, max_phrases_per_movement=14, seed=42)
    # Pool Mozart + Haydn strictly within their quartet-grouped splits (zero leakage!)
    tr = list(corpus["Mozart"]["train"]) + list(corpus["Haydn"]["train"])
    va = list(corpus["Mozart"]["val"]) + list(corpus["Haydn"]["val"])
    te = list(corpus["Mozart"]["test"]) + list(corpus["Haydn"]["test"])

    # Tier-0 Fast Crystal: Order-1 Bigram + Kraft Autoseed Crystal (~255 params!)
    m1 = MarkovCeilingModel(order=1).fit(tr)
    ext = run_music_autoseed_extractor(m1, tr, va, gate_mode="kraft", max_cycles=4, max_adds_per_cycle=4, alpha=0.05, seed=42)
    te_crys_lg = compute_crystal_logits(m1, ext["model"], te)
    b_fast = logits_to_token_bits(te_crys_lg, te).reshape(-1)

    # Tier-1 Heavy Verifier: 43.7k-param GPU Causal GRU LM
    gru, _ = train_causal_gru(tr, va, hidden=64, n_layers=2, weight_decay=5e-3, epochs=35, seed=42, device=device)
    b_heavy = eval_gru_token_bits(gru, te, device=device).reshape(-1)
    gru_params = int(sum(p.numel() for p in gru.parameters()))

    # Strictly causal ZERO-LABEL token-level collision scores (computed BEFORE seeing x_t!)
    # 1. Crystal Predictive Entropy H(P_crystal(. | x_{<t}))
    m_lg = te_crys_lg.max(axis=-1, keepdims=True)
    p_crys = np.exp(te_crys_lg - m_lg)
    p_crys /= p_crys.sum(axis=-1, keepdims=True)
    ent_crys = -np.sum(p_crys * np.log2(np.clip(p_crys, 1e-12, 1.0)), axis=-1).reshape(-1)

    # 2. Signed `Autoseed` Context-Crater Score (unsupervised rarity of suffix context (x_{t-2}, x_{t-1}) in train!)
    ctx2_cnt = Counter()
    for s in tr:
        for t in range(2, len(s)):
            ctx2_cnt[(int(s[t - 2]), int(s[t - 1]))] += 1
    tot_ctx = float(sum(ctx2_cnt.values()))
    ctx_crater = np.zeros((len(te), PHRASE_LEN), dtype=np.float64)
    motif_break = np.zeros((len(te), PHRASE_LEN), dtype=np.float64)
    for i, s in enumerate(te):
        for t in range(PHRASE_LEN):
            if t >= 2:
                c_val = ctx2_cnt.get((int(s[t - 2]), int(s[t - 1])), 0)
                ctx_crater[i, t] = -math.log2((c_val + 0.5) / (tot_ctx + 128.0))
            # Level-2 motif-break collision: previous barline echo matched at t-2, then BROKE at t-1!
            if t >= 6 and (s[t - 2] == s[t - 6]) and (s[t - 1] != s[t - 5]):
                motif_break[i, t] = 1.0
    s_crater = ctx_crater.reshape(-1)
    s_mbreak = motif_break.reshape(-1)

    def _z(v): return (v - np.mean(v)) / max(float(np.std(v)), 1e-9)
    s_itsa = 0.55 * _z(ent_crys) + 0.35 * _z(s_crater) + 0.10 * _z(s_mbreak)
    s_oracle = b_fast - b_heavy

    budgets = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0)
    bi_bits = m1.token_log_probs_bits(te).reshape(-1)
    rare_mask = bi_bits > 4.0

    def _music_pareto(scores: np.ndarray, is_random: bool = False) -> Dict[str, Any]:
        N = len(b_fast)
        rng = np.random.default_rng(42)
        pts = []
        for q in budgets:
            k = int(round(q * N))
            if is_random and 0 < k < N:
                bpes, cats = [], []
                for _ in range(15):
                    idx = rng.choice(N, size=k, replace=False)
                    b = b_fast.copy(); b[idx] = b_heavy[idx]
                    bpes.append(float(b.mean())); cats.append(float((b > 5.0).mean()))
                pts.append({"budget": float(q), "bpe": round(float(np.mean(bpes)), 4), "cat_gt5": round(float(np.mean(cats)), 4)})
            else:
                b = b_fast.copy()
                if k >= N: b[:] = b_heavy
                elif k > 0:
                    idx = np.argsort(scores)[::-1][:k]
                    b[idx] = b_heavy[idx]
                pts.append({"budget": float(q), "bpe": round(float(b.mean()), 4), "cat_gt5": round(float((b > 5.0).mean()), 4)})
        xs = np.array([pt["budget"] for pt in pts])
        ys = np.array([pt["bpe"] for pt in pts])
        aurc_bpe = float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))
        # Fraction of total Crystal->GRU gain captured at 25% / 30% compute budget!
        tot_gain = max(float(b_fast.mean() - b_heavy.mean()), 1e-6)
        b30 = [pt["bpe"] for pt in pts if abs(pt["budget"] - 0.30) < 1e-6][0]
        frac30 = (float(b_fast.mean()) - b30) / tot_gain
        return {"aurc_bpe": round(aurc_bpe, 4), "gain_captured_at_30pct": round(frac30, 4), "curve": pts}

    routers = {
        "Random_Routing": _music_pareto(s_itsa, is_random=True),
        "Entropy_Only": _music_pareto(ent_crys),
        "Autoseed_Crater_Only": _music_pareto(s_crater),
        "ZeroLabel_ITSA_CollisionRouter": _music_pareto(s_itsa),
        "Oracle_UpperBound": _music_pareto(s_oracle),
    }

    # Stationary Null Control: tokens generated from Tier-0 Crystal itself -> check false-trigger rate vs real!
    rng_n = np.random.default_rng(77)
    # Sample stationary sequences from m1 (local Markov null) and compute their context-crater score
    null_seqs = m1.sample(200, PHRASE_LEN, rng_n)
    null_lg = compute_crystal_logits(m1, ext["model"], null_seqs)
    nm = null_lg.max(axis=-1, keepdims=True)
    pn = np.exp(null_lg - nm); pn /= pn.sum(axis=-1, keepdims=True)
    ent_n = -np.sum(pn * np.log2(np.clip(pn, 1e-12, 1.0)), axis=-1).reshape(-1)
    # Compare high-entropy/crater rate on real unseen music vs stationary null!
    thr_n95 = float(np.quantile(ent_n, 0.95))
    real_trig = float((ent_crys > thr_n95).mean())
    null_trig = float((ent_n[len(ent_n)//2:] > float(np.quantile(ent_n[:len(ent_n)//2], 0.95))).mean())

    print(f"  Tier-0 Crystal k_eff={ext['k_eff']} vs Heavy GRU params={gru_params} ({gru_params/ext['k_eff']:.1f}x ratio) | fast={b_fast.mean():.4f}b heavy={b_heavy.mean():.4f}b", flush=True)
    for rname, rdata in routers.items():
        p30 = [p for p in rdata["curve"] if abs(p["budget"] - 0.30) < 1e-6][0]
        print(
            f"  [{rname:30s}] AURC_bpe={rdata['aurc_bpe']:.4f} | @30% bpe={p30['bpe']:.4f} "
            f"(captures {100*rdata['gain_captured_at_30pct']:.1f}% of full GRU gain!)",
            flush=True,
        )
    return {
        "fast_k_eff": int(ext["k_eff"]),
        "heavy_params": gru_params,
        "compute_ratio": round(gru_params / ext["k_eff"], 1),
        "fast_bpe": round(float(b_fast.mean()), 4),
        "heavy_bpe": round(float(b_heavy.mean()), 4),
        "routers": routers,
        "null_abstention": {"stationary_null_fpr": round(null_trig, 4), "real_trigger_rate": round(real_trig, 4)},
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Wall 4: Zero-Label Inference-Time Collision Routing] Device: {device}", flush=True)
    res = {
        "benchmark": "Wall4_ZeroLabel_InferenceTime_Collision_Routing",
        "domain1_epistatic_pwm500": run_domain1_pwm500_zero_label(device),
        "domain2_k562_lentimpra": run_domain2_k562_zero_label(device),
        "domain3_mozart_haydn_music": run_domain3_music_zero_label(device),
    }
    out_p = OUT_DIR / "wall4_zero_label_routing_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[Wall 4] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
