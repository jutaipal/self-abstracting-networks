#!/usr/bin/env python3
"""Blind Zero-Domain-Hint 3-Domain Benchmark of the Per-Layer Auto-Abstraction Gate.

Tests the exact same `PerLayerAutoAbstractionGate` + `measure_positional_coupling`
decision rule AT EVERY LAYER (with lossless raw-token pass-through!) across three
contrasting domains, comparing three policies head-to-head:
  - `Force_Exact_Only` : never abstracts to PWM (exact shards + long-range dyadic lags only)
  - `Force_PWM_Only`   : forces every layer into a product-measure PWM (testing over-abstraction!)
  - `Auto_Gate_PerLayer`: decides per layer on Two-Part Val MDL (`Exact` vs `PWM` vs `Dyadic`)

Domains:
  A. Real Yeast Promoter DNA (`deboer_glu.txt.gz`, intact 80-bp Train=4849/Val=1625/Test=1559):
     Degenerate TF binding pockets -> Auto-Gate should pick PWM automatically!
  B. Real Classical Music (Mozart String Quartets, strict whole-quartet split, next-note interval):
     Exact voice-leading + long-range single-note correlations (lags 1,2,4,8,16) ->
     Force_PWM_Only should hurt predictive power while Auto-Gate refuses PWM at every layer!
  C. Hybrid RNA-like World (Degenerate 8-bp RBP Motif + Long-Range Coupled Watson-Crick Stem):
     Auto-Gate should pick PWM on the degenerate layer AND Dyadic_Coupled on the stem layer,
     strictly beating BOTH Force_Exact_Only AND Force_PWM_Only simultaneously!
"""
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from adversarial_self_abstractor.feature_keeper import (
    FeatureKeeperProposerBridge,
    PerLayerAutoAbstractionGate,
    measure_positional_coupling,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_curated_pd_corpus

OUT_PATH = Path(__file__).parent / "results" / "exp_auto_abstraction_gate_results.json"
YEAST_PATH = Path("/tmp/yeast_real_data/deboer_glu.txt.gz")
ACGT = "ACGT"
RC_TRANS = str.maketrans("ACGT", "TGCA")
BASE_MAP = np.full(128, -1, dtype=np.int8)
for ch, i in zip(ACGT, range(4)):
    BASE_MAP[ord(ch)] = i


def _gauss_nll_bits(y: np.ndarray, pred: np.ndarray) -> float:
    mse = float(np.mean((y - pred) ** 2)) + 1e-12
    return 0.5 * len(y) * math.log2(2.0 * math.pi * math.e * mse)


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1.0 - np.mean((y - pred) ** 2) / (np.var(y) + 1e-12))


def _solve_ridge(X_tr, y_tr, X_va, y_va, alphas=(1.0, 5.0, 20.0, 80.0, 300.0)):
    best_m, best_mse = None, 1e18
    for a in alphas:
        m = Ridge(alpha=a).fit(X_tr, y_tr)
        mse = float(np.mean((y_va - m.predict(X_va)) ** 2))
        if mse < best_mse:
            best_mse, best_m = mse, m
    return best_m, best_mse


def _grow_pwm_10bp_and_aligned(shard_seq: str, sign_dir: float, tr_ints: np.ndarray, resid: np.ndarray, rc: bool = True):
    """Expand 6-mer shard into 10-bp PWM + return aligned windows for `measure_positional_coupling`."""
    W = 10
    s_fwd = np.array([BASE_MAP[ord(c)] for c in shard_seq], dtype=np.int64)
    s_rev = np.array([BASE_MAP[ord(c)] for c in shard_seq.translate(RC_TRANS)[::-1]], dtype=np.int64)
    w_seq = np.maximum(0.0, sign_dir * resid)
    if w_seq.sum() < 1e-6:
        w_seq = np.ones(len(tr_ints), dtype=np.float64)

    counts = np.full((4, W), 0.25, dtype=np.float64)
    for j in range(6):
        counts[s_fwd[j], 2 + j] += 2.5

    win = sliding_window_view(tr_ints, window_shape=W, axis=1)
    core = win[:, :, 2:8]
    mm_f = np.sum(core != s_fwd[None, None, :], axis=-1)
    hf = ((mm_f == 0).astype(np.float64) + 0.35 * (mm_f == 1).astype(np.float64)) * w_seq[:, None]
    nz_n, nz_p = np.where(hf > 0)
    aligned_list = []
    if len(nz_n) > 0:
        sub = win[nz_n, nz_p]
        aligned_list.append(sub[: min(len(sub), 300)])
        for j in range(W):
            np.add.at(counts[:, j], sub[:, j], hf[nz_n, nz_p])

    if rc:
        mm_r = np.sum(core != s_rev[None, None, :], axis=-1)
        hr = ((mm_r == 0).astype(np.float64) + 0.35 * (mm_r == 1).astype(np.float64)) * w_seq[:, None]
        nz_n, nz_p = np.where(hr > 0)
        if len(nz_n) > 0:
            sub = 3 - win[nz_n, nz_p][:, ::-1]
            aligned_list.append(sub[: min(len(sub), 300)])
            for j in range(W):
                np.add.at(counts[:, j], sub[:, j], hr[nz_n, nz_p])

    probs = counts / counts.sum(axis=0, keepdims=True)
    lo = np.log(probs / 0.25)
    lo -= lo.mean(axis=0, keepdims=True)
    aligned = np.vstack(aligned_list) if aligned_list else np.zeros((0, W), dtype=np.int64)
    return lo.astype(np.float64), aligned


def _score_pwm_fermi(ints: np.ndarray, lo: np.ndarray, rc: bool = True) -> np.ndarray:
    """Fast pure-NumPy Fermi-Dirac Boltzmann occupancy scan of a (4, W) log-odds PWM
    with dimensionless self-calibrated threshold (0.65 * consensus max log-odds)."""
    N, L = ints.shape
    W = lo.shape[1]
    thr = 0.65 * float(np.sum(np.max(lo, axis=0)))
    win = sliding_window_view(ints, window_shape=W, axis=1)  # (N, L-W+1, W)
    sc_f = np.zeros((N, win.shape[1]), dtype=np.float64)
    for j in range(W):
        sc_f += lo[win[:, :, j], j]
    occ = np.sum(1.0 / (1.0 + np.exp(-np.clip(sc_f - thr, -20.0, 20.0))), axis=1)
    if rc:
        lo_rc = lo[::-1, ::-1]
        sc_r = np.zeros((N, win.shape[1]), dtype=np.float64)
        for j in range(W):
            sc_r += lo_rc[win[:, :, j], j]
        occ = occ + np.sum(1.0 / (1.0 + np.exp(-np.clip(sc_r - thr, -20.0, 20.0))), axis=1)
    return np.log1p(occ)


# =============================================================================
# DOMAIN A: REAL YEAST PROMOTER DNA (Degenerate TF Binding -> Expect PWM!)
# =============================================================================

def run_domain_a_yeast_dna():
    print("\n================ DOMAIN A: REAL YEAST PROMOTER DNA (Intact 80-bp, Zero Domain Hints) ================")
    tr_s, tr_y, va_s, va_y, te_s, te_y = [], [], [], [], [], []
    seen = set()
    with gzip.open(YEAST_PATH, "rt") as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 2 or len(p[0]) != 110:
                continue
            v = p[0].upper()[17:97]
            if len(v) != 80 or not set(v).issubset(set(ACGT)):
                continue
            r = v.translate(RC_TRANS)[::-1]
            c = v if v <= r else r
            if c in seen:
                continue
            seen.add(c)
            b = int(hashlib.sha256(c.encode("ascii")).hexdigest(), 16) % 10
            if b < 6:
                tr_s.append(v); tr_y.append(float(p[1]))
            elif b < 8:
                va_s.append(v); va_y.append(float(p[1]))
            else:
                te_s.append(v); te_y.append(float(p[1]))
    tr_y, va_y, te_y = np.array(tr_y), np.array(va_y), np.array(te_y)

    def to_ints(seqs):
        return np.stack([BASE_MAP[np.frombuffer(s.encode("ascii"), dtype=np.uint8)] for s in seqs]).astype(np.int64)

    tr_i, va_i, te_i = to_ints(tr_s), to_ints(va_s), to_ints(te_s)

    # Canonical 6-mers + Huddinge-1 neighbors
    id_of, cseqs = {}, []
    cmap = np.zeros(4096, dtype=np.int32)
    for x in range(4096):
        s = "".join(ACGT[(x >> (2 * (5 - j))) & 3] for j in range(6))
        r = s.translate(RC_TRANS)[::-1]
        c = s if s <= r else r
        if c not in id_of:
            id_of[c] = len(cseqs); cseqs.append(c)
        cmap[x] = id_of[c]
    nbrs = [set() for _ in range(len(cseqs))]
    for i, s in enumerate(cseqs):
        for pos in range(6):
            for ch in ACGT:
                if ch != s[pos]:
                    t = s[:pos] + ch + s[pos + 1:]
                    r = t.translate(RC_TRANS)[::-1]
                    nbrs[i].add(id_of[t if t <= r else r])
        for ch in ACGT:
            for t in (s[1:] + ch, ch + s[:-1]):
                r = t.translate(RC_TRANS)[::-1]
                nbrs[i].add(id_of[t if t <= r else r])
        nbrs[i].discard(i)

    def enc6(ints):
        N, L = ints.shape
        codes = np.zeros((N, L - 5), dtype=np.int32)
        for j in range(6):
            codes = (codes << 2) | ints[:, j:L - 5 + j].astype(np.int32)
        X = np.zeros((N, len(cseqs)), dtype=np.float32)
        np.add.at(X, (np.repeat(np.arange(N), L - 5), cmap[codes].ravel()), 1.0)
        return np.sqrt(X).astype(np.float64)

    X6_tr, X6_va, X6_te = enc6(tr_i), enc6(va_i), enc6(te_i)
    bridge = FeatureKeeperProposerBridge(task="regression", n_null=39, alpha=0.05)
    gate = PerLayerAutoAbstractionGate(min_abstraction_gain_bits=1.0)

    results = {}
    for policy in ("Force_Exact_Only", "Force_PWM_Only", "Auto_Gate_PerLayer"):
        F_tr_cols, F_va_cols, F_te_cols = [], [], []
        used = set()
        pred_tr = np.full(len(tr_y), tr_y.mean())
        pred_va = np.full(len(va_y), tr_y.mean())
        pred_te = np.full(len(te_y), tr_y.mean())
        choices = []
        base_va_nll = _gauss_nll_bits(va_y, pred_va)

        for layer in range(1, 9):
            scr = bridge.screen_candidates(tr_y, pred_tr, X6_tr, feature_names=cseqs, round_idx=layer, top_k=30, seed=42)
            # Pick top Huddinge-local-max unused shard
            win_id = None
            for idx in scr["accepted_ids"]:
                if idx not in used:
                    win_id = idx
                    break
            if win_id is None:
                break
            used.add(win_id); used.update(nbrs[win_id])
            res_tr = tr_y - pred_tr
            sgn = 1.0 if float(np.dot(res_tr, X6_tr[:, win_id] - X6_tr[:, win_id].mean())) >= 0 else -1.0

            # Build exact candidate (cost: 16 bits)
            ex_tr, ex_va, ex_te = X6_tr[:, win_id:win_id+1], X6_va[:, win_id:win_id+1], X6_te[:, win_id:win_id+1]
            # Build PWM candidate (cost: 60 bits: 10 pos x 3 dof x 2b quantized)
            lo, aligned = _grow_pwm_10bp_and_aligned(cseqs[win_id], sgn, tr_i, res_tr, rc=True)
            pw_tr = _score_pwm_fermi(tr_i, lo, rc=True)[:, None]
            pw_va = _score_pwm_fermi(va_i, lo, rc=True)[:, None]
            pw_te = _score_pwm_fermi(te_i, lo, rc=True)[:, None]
            coup = measure_positional_coupling(aligned, vocab_size=4, n_null=29, seed=42 + layer)

            def eval_cand(c_tr, c_va, c_te):
                Xtr = np.hstack(F_tr_cols + [c_tr]) if F_tr_cols else c_tr
                Xva = np.hstack(F_va_cols + [c_va]) if F_va_cols else c_va
                Xte = np.hstack(F_te_cols + [c_te]) if F_te_cols else c_te
                m, _ = _solve_ridge(Xtr, tr_y, Xva, va_y)
                p_tr_c, p_va_c, p_te_c = m.predict(Xtr), m.predict(Xva), m.predict(Xte)
                return _gauss_nll_bits(va_y, p_va_c), (p_tr_c, p_va_c, p_te_c)

            nll_ex, pack_ex = eval_cand(ex_tr, ex_va, ex_te)
            nll_pw, pack_pw = eval_cand(pw_tr, pw_va, pw_te)

            if policy == "Force_Exact_Only":
                cands = {"exact": (nll_ex, 16.0)}
            elif policy == "Force_PWM_Only":
                cands = {"pwm": (nll_pw, 60.0)}
            else:
                cands = {"exact": (nll_ex, 16.0), "pwm": (nll_pw, 60.0)}

            dec = gate.select(cands, baseline_val_nll_bits=base_va_nll, coupling_info=coup)
            if not dec["accepted"]:
                break
            ch = dec["chosen"]
            if ch == "pwm":
                F_tr_cols.append(pw_tr); F_va_cols.append(pw_va); F_te_cols.append(pw_te)
                pred_tr, pred_va, pred_te = pack_pw
                base_va_nll = nll_pw
            else:
                F_tr_cols.append(ex_tr); F_va_cols.append(ex_va); F_te_cols.append(ex_te)
                pred_tr, pred_va, pred_te = pack_ex
                base_va_nll = nll_ex
            choices.append(f"L{layer}:{ch}({cseqs[win_id]},dPWM={dec['delta_pwm_vs_exact_bits']})")

        results[policy] = dict(
            n_layers=len(choices),
            n_pwm=sum(1 for c in choices if ":pwm(" in c),
            n_exact=sum(1 for c in choices if ":exact(" in c),
            val_r2=round(_r2(va_y, pred_va), 4),
            test_r2=round(_r2(te_y, pred_te), 4),
            choices=choices,
        )
        r = results[policy]
        print(f"  {policy:20s} | L={r['n_layers']} (PWM={r['n_pwm']}, Exact={r['n_exact']}) | Val R2={r['val_r2']:.4f} | Test R2={r['test_r2']:.4f}")
        if policy == "Auto_Gate_PerLayer":
            print(f"    Per-layer decisions: {choices}")
    return results


# =============================================================================
# DOMAIN B: REAL CLASSICAL MUSIC (Mozart — Long-Range Single-Note & Coupled Syntax!)
# =============================================================================

def run_domain_b_mozart_music():
    print("\n================ DOMAIN B: REAL MOZART STRING QUARTETS (Next-Note Melodic Interval) ================")
    splits, _ = load_curated_pd_corpus("Mozart")
    V = 11
    def flatten(mvs, max_lag=16):
        ctxs, ys = [], []
        for m in mvs:
            iv = np.clip(np.asarray(m.iv, dtype=np.int64), -5, 5) + 5
            if len(iv) <= max_lag:
                continue
            n = len(iv) - max_lag
            C = np.empty((n, max_lag), dtype=np.int64)
            for d in range(1, max_lag + 1):
                C[:, d - 1] = iv[max_lag - d:len(iv) - d]
            ctxs.append(C); ys.append(iv[max_lag:])
        return np.vstack(ctxs), np.concatenate(ys)

    ctx_tr, y_tr = flatten(splits["train"])
    ctx_va, y_va = flatten(splits["val"])
    ctx_te, y_te = flatten(splits["test"])
    N_tr, N_va = len(y_tr), len(y_va)
    ar_tr, ar_va, ar_te = np.arange(N_tr), np.arange(N_va), np.arange(len(y_te))

    def eval_softmax(F_tr, F_va, F_te, targets):
        K = F_tr.shape[1]
        cnts = np.bincount(y_tr, minlength=V).astype(np.float64) + 0.5
        b0 = np.log(cnts / cnts.sum()); b0 -= b0.mean()
        if K == 0:
            p_va = np.exp(b0 - b0.max()); p_va /= p_va.sum()
            p_te = p_va
            return (
                float(-np.sum(np.log2(p_va[y_va]))),
                float(-np.mean(np.log2(p_te[y_te]))),
                np.broadcast_to(b0[None, :], (N_tr, V)).copy(),
            )
        def fg(params):
            w, b = params[:K], params[K:]
            lg = np.broadcast_to(b[None, :], (N_tr, V)).copy()
            for j in range(K):
                lg[:, targets[j]] += w[j] * F_tr[:, j]
            mx = lg.max(axis=1, keepdims=True)
            ex = np.exp(lg - mx); p = ex / ex.sum(axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(ex.sum(axis=1))
            loss = float(np.mean(lse - lg[ar_tr, y_tr])) + 1e-4 * float(np.dot(w, w))
            diff = p; diff[ar_tr, y_tr] -= 1.0; diff /= float(N_tr)
            gw = np.array([float(np.dot(F_tr[:, j], diff[:, targets[j]])) + 2e-4 * w[j] for j in range(K)])
            return loss, np.concatenate([gw, diff.sum(axis=0)])
        opt = minimize(fg, np.concatenate([np.zeros(K), b0]), jac=True, method="L-BFGS-B", options={"maxiter": 60})
        w, b = opt.x[:K], opt.x[K:]
        def _lg(F, N):
            lg = np.broadcast_to(b[None, :], (N, V)).copy()
            for j in range(K):
                lg[:, targets[j]] += w[j] * F[:, j]
            return lg
        lg_tr, lg_va, lg_te = _lg(F_tr, N_tr), _lg(F_va, N_va), _lg(F_te, len(y_te))
        def _nll(lg, y):
            mx = lg.max(axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(np.sum(np.exp(lg - mx), axis=1))
            return float(np.sum(lse - lg[np.arange(len(y)), y]) / math.log(2.0))
        return _nll(lg_va, y_va), _nll(lg_te, y_te) / float(len(y_te)), lg_tr

    # Precompute candidate pools:
    # 1) Exact 3-note contiguous contexts (lags 1,2,3) + their product-measure PWM expansions!
    # 2) Long-range single-note dyadic lags d in {1, 2, 4, 8, 16} (lossless raw-token pass-through!)
    dyadic_lags = (1, 2, 4, 8, 16)
    dy_defs, dy_tr, dy_va, dy_te = [], [], [], []
    for d in dyadic_lags:
        for v in range(V):
            m_tr = (ctx_tr[:, d - 1] == v).astype(np.float64)
            if m_tr.sum() >= 40:
                dy_defs.append((d, v))
                dy_tr.append(m_tr)
                dy_va.append((ctx_va[:, d - 1] == v).astype(np.float64))
                dy_te.append((ctx_te[:, d - 1] == v).astype(np.float64))
    DY_tr, DY_va, DY_te = np.stack(dy_tr, axis=1), np.stack(dy_va, axis=1), np.stack(dy_te, axis=1)

    # Top frequent 3-note exact contexts (lags 1,2,3)
    c3_tr = ctx_tr[:, 0] * 121 + ctx_tr[:, 1] * 11 + ctx_tr[:, 2]
    c3_va = ctx_va[:, 0] * 121 + ctx_va[:, 1] * 11 + ctx_va[:, 2]
    c3_te = ctx_te[:, 0] * 121 + ctx_te[:, 1] * 11 + ctx_te[:, 2]
    cnt3 = np.bincount(c3_tr, minlength=1331)
    top3_codes = np.where(cnt3 >= 35)[0]
    EX3_tr = np.stack([(c3_tr == code).astype(np.float64) for code in top3_codes], axis=1)
    EX3_va = np.stack([(c3_va == code).astype(np.float64) for code in top3_codes], axis=1)
    EX3_te = np.stack([(c3_te == code).astype(np.float64) for code in top3_codes], axis=1)

    def build_music_pwm_3note(code: int, target_c: int, r_vec: np.ndarray):
        """Product-measure PWM over 3-note context (lags 1,2,3) grown from exact + 1-mismatch neighbors."""
        t0, rem = divmod(int(code), 121)
        t1, t2 = divmod(rem, 11)
        seed_arr = np.array([t0, t1, t2], dtype=np.int64)
        win3 = ctx_tr[:, :3]
        mm = np.sum(win3 != seed_arr[None, :], axis=1)
        w_pos = np.maximum(0.0, r_vec) * ((mm == 0).astype(np.float64) + 0.35 * (mm == 1).astype(np.float64))
        aligned = win3[mm <= 1]
        counts = np.full((V, 3), 0.25, dtype=np.float64)
        for j in range(3):
            counts[seed_arr[j], j] += 2.0
            np.add.at(counts[:, j], win3[:, j], w_pos)
        probs = counts / counts.sum(axis=0, keepdims=True)
        lo = np.log(probs / (1.0 / V)); lo -= lo.mean(axis=0, keepdims=True)
        def _sc(ctx):
            s = lo[ctx[:, 0], 0] + lo[ctx[:, 1], 1] + lo[ctx[:, 2], 2]
            return 1.0 / (1.0 + np.exp(-np.clip(s - 2.0, -20.0, 20.0)))
        return _sc(ctx_tr), _sc(ctx_va), _sc(ctx_te), aligned[:300]

    Y_oh = np.zeros((N_tr, V), dtype=np.float64); Y_oh[ar_tr, y_tr] = 1.0
    gate = PerLayerAutoAbstractionGate(min_abstraction_gain_bits=1.0)
    results = {}

    for policy in ("Force_PWM_Only", "Force_Exact_Only", "Auto_Gate_PerLayer"):
        F_tr_l, F_va_l, F_te_l, targets = [], [], [], []
        used_ex, used_dy = set(), set()
        va_nll, te_b, lg_tr = eval_softmax(np.zeros((N_tr, 0)), np.zeros((N_va, 0)), np.zeros((len(y_te), 0)), [])
        base_te_b = te_b
        choices = []

        for layer in range(1, 11):
            ex = np.exp(lg_tr - lg_tr.max(axis=1, keepdims=True))
            p_tr = ex / ex.sum(axis=1, keepdims=True)
            R = Y_oh - p_tr

            # Screen top 3-note context shard
            G3 = EX3_tr.T @ R
            F3 = EX3_tr.T @ (p_tr * (1.0 - p_tr)) + 1e-8
            cmi3 = (G3 * G3) / (2.0 * F3 * math.log(2.0))
            for k in used_ex:
                cmi3[k] = -1.0
            i3, t3 = divmod(int(np.argmax(cmi3)), V)

            # Screen top long-range dyadic single-note lag rule
            Gd = DY_tr.T @ R
            Fd = DY_tr.T @ (p_tr * (1.0 - p_tr)) + 1e-8
            cmid = (Gd * Gd) / (2.0 * Fd * math.log(2.0))
            for k in used_dy:
                cmid[k] = -1.0
            id_, td = divmod(int(np.argmax(cmid)), V)

            # Build all 3 competing candidates on this layer!
            # Exact 3-note cost ~16b; Product PWM 3-note cost = 3*(V-1)*2 = 60b; Dyadic lag cost ~12b
            pw_tr, pw_va, pw_te, aligned = build_music_pwm_3note(top3_codes[i3], t3, R[:, t3])
            coup = measure_positional_coupling(aligned, vocab_size=V, n_null=29, seed=100 + layer)

            def try_add(c_tr, c_va, c_te, tc):
                Xtr = np.hstack(F_tr_l + [c_tr[:, None]]) if F_tr_l else c_tr[:, None]
                Xva = np.hstack(F_va_l + [c_va[:, None]]) if F_va_l else c_va[:, None]
                Xte = np.hstack(F_te_l + [c_te[:, None]]) if F_te_l else c_te[:, None]
                return eval_softmax(Xtr, Xva, Xte, targets + [tc])

            nll_pw, te_pw, lg_pw = try_add(pw_tr, pw_va, pw_te, t3)
            nll_ex, te_ex, lg_ex = try_add(EX3_tr[:, i3], EX3_va[:, i3], EX3_te[:, i3], t3)
            nll_dy, te_dy, lg_dy = try_add(DY_tr[:, id_], DY_va[:, id_], DY_te[:, id_], td)

            if policy == "Force_PWM_Only":
                cands = {"pwm": (nll_pw, 60.0)}
            elif policy == "Force_Exact_Only":
                cands = {"exact": (nll_ex, 16.0), "dyadic": (nll_dy, 12.0)}
            else:
                cands = {"pwm": (nll_pw, 60.0), "exact": (nll_ex, 16.0), "dyadic": (nll_dy, 12.0)}

            dec = gate.select(cands, baseline_val_nll_bits=va_nll, coupling_info=coup)
            if not dec["accepted"]:
                break
            ch = dec["chosen"]
            if ch == "pwm":
                F_tr_l.append(pw_tr[:, None]); F_va_l.append(pw_va[:, None]); F_te_l.append(pw_te[:, None])
                targets.append(t3); used_ex.add((i3, t3))
                va_nll, te_b, lg_tr = nll_pw, te_pw, lg_pw
                choices.append(f"L{layer}:pwm(coup={coup['is_coupled']})")
            elif ch == "exact":
                F_tr_l.append(EX3_tr[:, i3:i3+1]); F_va_l.append(EX3_va[:, i3:i3+1]); F_te_l.append(EX3_te[:, i3:i3+1])
                targets.append(t3); used_ex.add((i3, t3))
                va_nll, te_b, lg_tr = nll_ex, te_ex, lg_ex
                choices.append(f"L{layer}:exact(coup={coup['is_coupled']})")
            else:
                F_tr_l.append(DY_tr[:, id_:id_+1]); F_va_l.append(DY_va[:, id_:id_+1]); F_te_l.append(DY_te[:, id_:id_+1])
                targets.append(td); used_dy.add((id_, td))
                va_nll, te_b, lg_tr = nll_dy, te_dy, lg_dy
                choices.append(f"L{layer}:dyadic(lag={dy_defs[id_][0]})")

        results[policy] = dict(
            n_layers=len(choices),
            n_pwm=sum(1 for c in choices if ":pwm(" in c),
            n_exact=sum(1 for c in choices if ":exact(" in c),
            n_dyadic=sum(1 for c in choices if ":dyadic(" in c),
            base_test_b_per_note=round(base_te_b, 4),
            test_b_per_note=round(te_b, 4),
            test_bits_saved=round((base_te_b - te_b) * len(y_te), 1),
            choices=choices,
        )
        r = results[policy]
        print(f"  {policy:20s} | L={r['n_layers']:2d} (PWM={r['n_pwm']}, Exact={r['n_exact']}, Dyadic={r['n_dyadic']}) | Test={r['test_b_per_note']:.4f} b/note (+{r['test_bits_saved']:.1f}b)")
        if policy == "Auto_Gate_PerLayer":
            print(f"    Per-layer decisions: {choices}")
    return results


# =============================================================================
# DOMAIN C: HYBRID RNA WORLD (Degenerate 8-bp Motif + Long-Range Coupled Stem!)
# =============================================================================

def run_domain_c_hybrid_rna():
    print("\n================ DOMAIN C: HYBRID RNA (Degenerate 8-bp Motif + Long-Range Coupled WC Stem) ================")
    rng = np.random.default_rng(2026)
    N_tr, N_va, N_te, L = 2000, 600, 600, 50
    N_tot = N_tr + N_va + N_te
    ints = rng.integers(0, 4, size=(N_tot, L), dtype=np.int64)

    # Plant 1) Degenerate 8-bp RBP motif (`GGA[A/G]C[C/T]TA`) in 45% of sequences (independent mismatches!)
    motif_probs = np.array([
        [0.05, 0.05, 0.85, 0.05],  # G
        [0.05, 0.05, 0.85, 0.05],  # G
        [0.80, 0.05, 0.10, 0.05],  # A
        [0.45, 0.05, 0.45, 0.05],  # A/G degenerate!
        [0.05, 0.85, 0.05, 0.05],  # C
        [0.05, 0.45, 0.05, 0.45],  # C/T degenerate!
        [0.05, 0.05, 0.05, 0.85],  # T
        [0.80, 0.05, 0.10, 0.05],  # A
    ])
    has_motif = (rng.random(N_tot) < 0.45).astype(np.float64)
    for i in range(N_tot):
        if has_motif[i] > 0.5:
            pos = int(rng.integers(2, 20))
            for j in range(8):
                ints[i, pos + j] = rng.choice(4, p=motif_probs[j])

    # Plant 2) Long-range coupled Watson-Crick stem at lag d=10 (3 consecutive WC base-pairs:
    # x[p+j] + x[p+10+j] == 3 for j=0,1,2 — strictly UNIFORM marginals -> PWM is 100% blind!)
    has_stem = (rng.random(N_tot) < 0.45).astype(np.float64)
    for i in range(N_tot):
        if has_stem[i] > 0.5:
            pos = int(rng.integers(28, L - 13))
            b = rng.integers(0, 4, size=3)
            ints[i, pos:pos + 3] = b
            ints[i, pos + 10:pos + 13] = 3 - b

    y = 2.2 * has_motif + 2.4 * has_stem + 0.5 * rng.standard_normal(N_tot)
    tr_i, va_i, te_i = ints[:N_tr], ints[N_tr:N_tr+N_va], ints[N_tr+N_va:]
    tr_y, va_y, te_y = y[:N_tr], y[N_tr:N_tr+N_va], y[N_tr+N_va:]

    # Build candidate pools (ZERO domain hints):
    # 1) All 6-mer shards (for Exact & PWM)
    cseqs = ["".join(ACGT[(x >> (2 * (5 - j))) & 3] for j in range(6)) for x in range(4096)]
    def enc6_dir(arr):
        N, LL = arr.shape
        codes = np.zeros((N, LL - 5), dtype=np.int32)
        for j in range(6):
            codes = (codes << 2) | arr[:, j:LL - 5 + j].astype(np.int32)
        X = np.zeros((N, 4096), dtype=np.float32)
        np.add.at(X, (np.repeat(np.arange(N), LL - 5), codes.ravel()), 1.0)
        return np.sqrt(X).astype(np.float64)

    X6_tr, X6_va, X6_te = enc6_dir(tr_i), enc6_dir(va_i), enc6_dir(te_i)
    keep6 = np.where((X6_tr > 0).sum(axis=0) >= 15)[0]
    X6_tr, X6_va, X6_te = X6_tr[:, keep6], X6_va[:, keep6], X6_te[:, keep6]
    names6 = [cseqs[k] for k in keep6]

    # 2) Long-range relational dyadic pair-coupling detectors across lags d in {4, 6, 8, 10, 12, 16}:
    #    both identity match (x[i]==x[i+d]) and complement match (x[i]+x[i+d]==3) over 3-bp run!
    dy_lags = (4, 6, 8, 10, 12, 16)
    dy_names, dy_tr, dy_va, dy_te = [], [], [], []
    def _rel_feats(arr):
        cols = []
        for d in dy_lags:
            eq = (arr[:, :-d] == arr[:, d:]).astype(np.float64)
            wc = ((arr[:, :-d] + arr[:, d:]) == 3).astype(np.float64)
            # 3-bp consecutive stem match count
            eq3 = (eq[:, :-2] * eq[:, 1:-1] * eq[:, 2:]).sum(axis=1)
            wc3 = (wc[:, :-2] * wc[:, 1:-1] * wc[:, 2:]).sum(axis=1)
            cols.append(np.sqrt(eq3))
            cols.append(np.sqrt(wc3))
        return np.stack(cols, axis=1)
    for d in dy_lags:
        dy_names.extend([f"dyadic_eq3_d{d}", f"dyadic_wc3_d{d}"])
    DY_tr, DY_va, DY_te = _rel_feats(tr_i), _rel_feats(va_i), _rel_feats(te_i)

    # Verify positional coupling diagnostic directly on planted stem windows!
    stem_wins = np.stack([np.concatenate([ints[i, 28:31], ints[i, 38:41]]) for i in range(N_tot) if has_stem[i] > 0.5][:300])
    # Wait: pick exact planted stem positions (use lag-10 matching 3-bp windows from Train!)
    wc_all = ((tr_i[:, :-10] + tr_i[:, 10:]) == 3)
    wc3_m = wc_all[:, :-2] & wc_all[:, 1:-1] & wc_all[:, 2:]
    sn, sp = np.where(wc3_m)
    stem_aligned = np.stack([np.concatenate([tr_i[n, p:p+3], tr_i[n, p+10:p+13]]) for n, p in zip(sn[:300], sp[:300])])
    stem_coup = measure_positional_coupling(stem_aligned, vocab_size=4, n_null=29, seed=42)

    bridge = FeatureKeeperProposerBridge(task="regression", n_null=39, alpha=0.05)
    gate = PerLayerAutoAbstractionGate(min_abstraction_gain_bits=1.0)
    results = {"stem_coupling_diagnostic": stem_coup}

    for policy in ("Force_Exact_Only", "Force_PWM_Only", "Auto_Gate_PerLayer"):
        F_tr_c, F_va_c, F_te_c = [], [], []
        used6, used_dy = set(), set()
        pred_tr = np.full(N_tr, tr_y.mean())
        pred_va = np.full(N_va, tr_y.mean())
        pred_te = np.full(N_te, tr_y.mean())
        base_va_nll = _gauss_nll_bits(va_y, pred_va)
        choices = []

        for layer in range(1, 6):
            scr6 = bridge.screen_candidates(tr_y, pred_tr, X6_tr, feature_names=names6, round_idx=layer, top_k=10, seed=42)
            scrd = bridge.screen_candidates(tr_y, pred_tr, DY_tr, feature_names=dy_names, round_idx=layer, top_k=5, seed=42)

            id6 = next((i for i in scr6["accepted_ids"] if i not in used6), None)
            idd = next((i for i in scrd["accepted_ids"] if i not in used_dy), None)
            if id6 is None and idd is None:
                break

            def eval_c(c_tr, c_va, c_te):
                Xtr = np.hstack(F_tr_c + [c_tr]) if F_tr_c else c_tr
                Xva = np.hstack(F_va_c + [c_va]) if F_va_c else c_va
                Xte = np.hstack(F_te_c + [c_te]) if F_te_c else c_te
                m, _ = _solve_ridge(Xtr, tr_y, Xva, va_y)
                return _gauss_nll_bits(va_y, m.predict(Xva)), (m.predict(Xtr), m.predict(Xva), m.predict(Xte))

            cands, packs, cols = {}, {}, {}
            coup_l = None
            if id6 is not None:
                res_tr = tr_y - pred_tr
                sgn = 1.0 if float(np.dot(res_tr, X6_tr[:, id6] - X6_tr[:, id6].mean())) >= 0 else -1.0
                lo, aligned = _grow_pwm_10bp_and_aligned(names6[id6], sgn, tr_i, res_tr, rc=False)
                coup_l = measure_positional_coupling(aligned, vocab_size=4, n_null=29, seed=42 + layer)
                pw_tr = _score_pwm_fermi(tr_i, lo, rc=False)[:, None]
                pw_va = _score_pwm_fermi(va_i, lo, rc=False)[:, None]
                pw_te = _score_pwm_fermi(te_i, lo, rc=False)[:, None]
                if policy != "Force_PWM_Only":
                    nll_e, pk_e = eval_c(X6_tr[:, id6:id6+1], X6_va[:, id6:id6+1], X6_te[:, id6:id6+1])
                    cands["exact"] = (nll_e, 16.0); packs["exact"] = pk_e
                    cols["exact"] = (X6_tr[:, id6:id6+1], X6_va[:, id6:id6+1], X6_te[:, id6:id6+1])
                if policy != "Force_Exact_Only":
                    nll_p, pk_p = eval_c(pw_tr, pw_va, pw_te)
                    cands["pwm"] = (nll_p, 60.0); packs["pwm"] = pk_p
                    cols["pwm"] = (pw_tr, pw_va, pw_te)
            if idd is not None and policy != "Force_PWM_Only":
                nll_d, pk_d = eval_c(DY_tr[:, idd:idd+1], DY_va[:, idd:idd+1], DY_te[:, idd:idd+1])
                cands["dyadic"] = (nll_d, 14.0); packs["dyadic"] = pk_d
                cols["dyadic"] = (DY_tr[:, idd:idd+1], DY_va[:, idd:idd+1], DY_te[:, idd:idd+1])

            if not cands:
                break
            dec = gate.select(cands, baseline_val_nll_bits=base_va_nll, coupling_info=coup_l)
            if not dec["accepted"]:
                break
            ch = dec["chosen"]
            F_tr_c.append(cols[ch][0]); F_va_c.append(cols[ch][1]); F_te_c.append(cols[ch][2])
            pred_tr, pred_va, pred_te = packs[ch]
            base_va_nll = cands[ch][0]
            if ch == "dyadic":
                used_dy.add(idd)
                choices.append(f"L{layer}:dyadic({dy_names[idd]})")
            else:
                used6.add(id6)
                choices.append(f"L{layer}:{ch}({names6[id6]})")

        results[policy] = dict(
            n_layers=len(choices),
            val_r2=round(_r2(va_y, pred_va), 4),
            test_r2=round(_r2(te_y, pred_te), 4),
            choices=choices,
        )
        r = results[policy]
        print(f"  {policy:20s} | L={r['n_layers']} | Val R2={r['val_r2']:.4f} | Test R2={r['test_r2']:.4f} | {choices}")
    print(f"  Stem coupling check: is_coupled={stem_coup['is_coupled']}, peak_pair={stem_coup['peak_pair']}, peak_MI={stem_coup['peak_mi_bits']}b vs floor={stem_coup['mi_floor_bits']}b -> {stem_coup['suggested_family']}")
    return results


def main():
    t0 = time.time()
    summary = {
        "domain_a_yeast_dna": run_domain_a_yeast_dna(),
        "domain_b_mozart_music": run_domain_b_mozart_music(),
        "domain_c_hybrid_rna": run_domain_c_hybrid_rna(),
        "runtime_sec": round(time.time() - t0, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved 3-domain Auto-Abstraction Gate benchmark to {OUT_PATH} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
