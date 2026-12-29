"""Experiment 1: Exhaustive 2^10 = 1,024-Model Causal Music Compression Lattice.

Tests Astra's expanded Kolmogorov theory on verified pre-1931 PD Mozart & Haydn string quartets:
  1. Exact strictly-causal lossless two-part MDL: L(S) = m(S) + r(S) across all 1,024 models.
  2. Empirical Kolmogorov structure function h_x(k) = min_{m(S) <= k} r(S).
  3. Exact Pareto frontier vs. lower convex hull -> linear-price skipped optima (Cutoff.lean).
  4. Exact Hamming-1 local minima & minimax barrier heights H(a, a*) (SearchBarrier.lean, Gates.lean):
       - Unrestricted Hamming-1 edit graph
       - Capacity-constrained fixed-slot (<=K) and fixed-model-bit (<=B) slices (exchange/README.md)
       - Sample-size scaling from single movement -> quartet -> full corpus (rare_break_even)
  5. Astra's Lower-Envelope Certified Stopping Scan (CertifiedSearch.lean) + wrong-prior control.
  6. Structure-preserving null controls (note-shuffled & bar-shuffled test movements).
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import minimize

from common import (
    DIATONIC_MAJOR,
    DIATONIC_MINOR,
    N_BEAT,
    N_DUR,
    N_HARM,
    N_IV,
    N_PC,
    MovementScore,
    causal_beat_and_bar,
    certified_stopping_scan,
    find_local_minima,
    greedy_descent,
    load_curated_pd_corpus,
    minimax_barrier_height,
    pareto_and_convex_hull,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

FACTOR_NAMES = [
    "F0_harm1",       # 0: harm_{t-1} -> harm_t
    "F1_harm_beat",   # 1: (harm_{t-1}, causal_beat_q) -> harm_t
    "F2_dur1",        # 2: dur_{t-1} -> dur_t
    "F3_meter_dur",   # 3: (meter_cls, causal_beat_q, dur_{t-1}) -> dur_t
    "F4_iv1",         # 4: iv_{t-1} -> iv_t
    "F5_step_rev",    # 5: (sign(iv_{t-1}), |iv_{t-1}|_cls) -> iv_t
    "F6_harm_mel",    # 6: (harm_t, causal_pc_{t-1}) -> iv_t
    "F7_mode_diat",   # 7: (is_minor, prev_diat, causal_pc_{t-1}) -> iv_t
    "F8_motif_copy",  # 8: causal within-movement exact (iv,dur) 2/3-gram copy -> (dur_t, iv_t)
    "F9_transp_seq",  # 9: causal within-movement 3-note contour match -> iv_t
]
N_FACTORS = len(FACTOR_NAMES)

# Stream memberships for exact factorization of the 1,024 subsets
HARM_IDX = [0, 1]
DUR_IDX = [2, 3, 8]
IV_IDX = [4, 5, 6, 7, 8, 9]

QUANT_STEP = 1.0 / 16.0  # 1/16 nat quantization grid for explicit decodable parameters


def quantize_table(arr: np.ndarray, step: float = QUANT_STEP, max_abs: float = 6.0) -> Tuple[np.ndarray, float]:
    """Quantizes a log-odds table onto a finite integer grid and computes its exact lossless code length.

    Uses exact empirical-prefix + integer-magnitude code (explicitly accounting for codebook + symbols).
    """
    clipped = np.clip(arr, -max_abs, max_abs)
    q_int = np.round(clipped / step).astype(np.int32)
    q_val = q_int.astype(np.float64) * step

    # Exact prefix-free code length for transmitting the integer array q_int:
    # 1 bit for zero vs nonzero; if nonzero: sign bit + Elias gamma code for |q_int|
    flat = q_int.ravel()
    total_bits = 0.0
    for v in flat:
        if v == 0:
            total_bits += 1.0
        else:
            mag = abs(int(v))
            # 1 (nonzero flag) + 1 (sign) + (2*floor(log2(mag)) + 1) Elias gamma
            total_bits += 2.0 + 2.0 * math.floor(math.log2(mag)) + 1.0
    return q_val, float(total_bits)


def _step_bucket(iv_val: int) -> int:
    a = abs(iv_val)
    if a == 0:
        return 0
    s = 1 if iv_val > 0 else 0
    if a <= 2:
        b = 1
    elif a <= 4:
        b = 2
    else:
        b = 3
    return 1 + s * 3 + (b - 1)  # in [0..6], 7 states


def prepare_causal_movement(mv: MovementScore) -> dict:
    """Builds strictly causal arrays for one movement with zero lookahead."""
    L = len(mv.iv)
    iv_idx = np.clip(mv.iv.astype(np.int32) + 12, 0, N_IV - 1)
    dur_q = np.clip(mv.dur_q.astype(np.int32), 0, N_DUR - 1)
    harm = np.clip(mv.harm.astype(np.int32), 0, N_HARM - 1)
    beat_q, bar_idx = causal_beat_and_bar(dur_q, mv.meter_beats)
    mcls = 0 if mv.meter_beats <= 2.5 else (1 if mv.meter_beats <= 3.5 else 2)
    mode = 1 if mv.is_minor else 0
    diat = DIATONIC_MINOR if mv.is_minor else DIATONIC_MAJOR

    # Causal pitch class reconstructed purely from initial pc[0] + cumulative decoded intervals
    pc_causal = np.zeros(L, dtype=np.int32)
    pc_causal[0] = int(mv.pc[0]) % 12
    for t in range(1, L):
        pc_causal[t] = (pc_causal[t - 1] + (int(iv_idx[t]) - 12)) % 12

    # Previous states (index 0 uses safe start sentinel = 0)
    prev_harm = np.zeros(L, dtype=np.int32)
    prev_harm[1:] = harm[:-1]
    prev_dur = np.zeros(L, dtype=np.int32)
    prev_dur[1:] = dur_q[:-1]
    prev_iv = np.full(L, 12, dtype=np.int32)
    prev_iv[1:] = iv_idx[:-1]
    prev_pc = np.zeros(L, dtype=np.int32)
    prev_pc[0] = pc_causal[0]
    prev_pc[1:] = pc_causal[:-1]
    prev_diat = np.array([1 if int(p) in diat else 0 for p in prev_pc], dtype=np.int32)
    prev_step_bkt = np.array([_step_bucket(int(v) - 12) for v in prev_iv], dtype=np.int32)

    # Strictly causal within-movement exact (iv, dur) 2-gram / 3-gram self-copy pointer (F8)
    # At time t, only pairs ending at <= t-1 are indexed; look up what followed the most recent match!
    copy_iv_pred = np.full(L, -1, dtype=np.int32)
    copy_dur_pred = np.full(L, -1, dtype=np.int32)
    copy_len = np.zeros(L, dtype=np.int32)  # 0=none, 1=2-gram hit, 2=3-gram hit
    last2: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
    last3: Dict[Tuple[int, int, int, int, int, int], Tuple[int, int]] = {}
    for t in range(L):
        hit = None
        cl = 0
        if t >= 3:
            k3 = (int(iv_idx[t - 3]), int(dur_q[t - 3]),
                  int(iv_idx[t - 2]), int(dur_q[t - 2]),
                  int(iv_idx[t - 1]), int(dur_q[t - 1]))
            if k3 in last3:
                hit = last3[k3]
                cl = 2
        if hit is None and t >= 2:
            k2 = (int(iv_idx[t - 2]), int(dur_q[t - 2]),
                  int(iv_idx[t - 1]), int(dur_q[t - 1]))
            if k2 in last2:
                hit = last2[k2]
                cl = 1
        if hit is not None:
            copy_iv_pred[t] = hit[0]
            copy_dur_pred[t] = hit[1]
            copy_len[t] = cl
        # Causal update AFTER predicting t
        if t >= 2:
            k2 = (int(iv_idx[t - 2]), int(dur_q[t - 2]),
                  int(iv_idx[t - 1]), int(dur_q[t - 1]))
            last2[k2] = (int(iv_idx[t]), int(dur_q[t]))
        if t >= 3:
            k3 = (int(iv_idx[t - 3]), int(dur_q[t - 3]),
                  int(iv_idx[t - 2]), int(dur_q[t - 2]),
                  int(iv_idx[t - 1]), int(dur_q[t - 1]))
            last3[k3] = (int(iv_idx[t]), int(dur_q[t]))

    # Strictly causal within-movement 3-interval contour/transposition recurrence (F9)
    # Matches exact 3-interval vector (transposition-invariant!) anywhere earlier in the movement
    seq_iv_pred = np.full(L, -1, dtype=np.int32)
    last_iv3: Dict[Tuple[int, int, int], int] = {}
    for t in range(L):
        if t >= 3:
            k_iv3 = (int(iv_idx[t - 3]), int(iv_idx[t - 2]), int(iv_idx[t - 1]))
            if k_iv3 in last_iv3:
                seq_iv_pred[t] = last_iv3[k_iv3]
            last_iv3[k_iv3] = int(iv_idx[t])

    # Score starting from t=1 (t=0 is movement header / initial pc)
    sl = slice(1, L)
    return dict(
        movement_id=mv.movement_id,
        work_id=mv.work_id,
        n_notes=L - 1,
        harm=harm[sl],
        dur=dur_q[sl],
        iv=iv_idx[sl],
        prev_harm=prev_harm[sl],
        prev_dur=prev_dur[sl],
        prev_iv=prev_iv[sl],
        prev_pc=prev_pc[sl],
        prev_diat=prev_diat[sl],
        prev_step_bkt=prev_step_bkt[sl],
        beat_q=beat_q[sl],
        mcls=np.full(L - 1, mcls, dtype=np.int32),
        mode=np.full(L - 1, mode, dtype=np.int32),
        copy_iv_pred=copy_iv_pred[sl],
        copy_dur_pred=copy_dur_pred[sl],
        copy_len=copy_len[sl],
        seq_iv_pred=seq_iv_pred[sl],
    )


def concat_split(mvs: List[MovementScore]) -> dict:
    prepped = [prepare_causal_movement(m) for m in mvs]
    keys = [k for k in prepped[0].keys() if isinstance(prepped[0][k], np.ndarray)]
    out = {k: np.concatenate([p[k] for p in prepped]) for k in keys}
    out["n_notes"] = int(len(out["iv"]))
    out["per_mv"] = prepped
    return out


def make_null_movements(mvs: List[MovementScore], mode: str, seed: int = 2026) -> List[MovementScore]:
    """Structure-preserving null controls:
      - 'note_shuffle': permutes (iv, dur_q, harm) jointly across notes within each movement
                        (preserves exact unigram distribution, breaks all sequential/motivic order)
      - 'bar_shuffle':  permutes whole bars within each movement
                        (preserves local intra-bar patterns, breaks inter-bar/long-range structure)
    """
    rng = np.random.default_rng(seed)
    out = []
    for m in mvs:
        L = len(m.iv)
        if mode == "note_shuffle":
            perm = rng.permutation(L)
        elif mode == "bar_shuffle":
            by_bar = defaultdict(list)
            for i in range(L):
                by_bar[int(m.bar_idx[i])].append(i)
            bars = list(by_bar.keys())
            rng.shuffle(bars)
            perm = np.array([i for b in bars for i in by_bar[b]], dtype=np.int32)
        else:
            raise ValueError(mode)
        iv_s = m.iv[perm].copy()
        pc_s = np.zeros(L, dtype=np.int16)
        pc_s[0] = m.pc[0]
        for t in range(1, L):
            pc_s[t] = (pc_s[t - 1] + iv_s[t]) % 12
        out.append(MovementScore(
            composer=m.composer, work_id=m.work_id, movement_id=m.movement_id,
            edition=m.edition, is_minor=m.is_minor, meter_beats=m.meter_beats,
            iv=iv_s, pc=pc_s, midi=m.midi[perm].copy(), dur_q=m.dur_q[perm].copy(),
            beat_q=m.beat_q[perm].copy(), harm=m.harm[perm].copy(),
            bass_pc=m.bass_pc[perm].copy(), bar_idx=m.bar_idx[perm].copy(),
        ))
    return out


class FactorLibrary:
    """Fits and quantizes the 10 musical log-odds residual tables strictly on Train works."""

    def __init__(self, train_data: dict, alpha: float = 2.0):
        self.alpha = alpha
        self.table_bits: Dict[int, float] = {}
        self._fit_all(train_data)

    def _fit_cond_log_odds(
        self,
        ctx_idx: np.ndarray,
        n_ctx: int,
        y: np.ndarray,
        n_y: int,
        base_logp: np.ndarray,
        alpha: float,
    ) -> Tuple[np.ndarray, float]:
        counts = np.full((n_ctx, n_y), alpha, dtype=np.float64)
        np.add.at(counts, (ctx_idx, y), 1.0)
        logp = np.log(counts / counts.sum(axis=1, keepdims=True))
        delta = logp - base_logp[None, :]
        # Zero-center each row for identifiability
        delta -= delta.mean(axis=1, keepdims=True)
        return quantize_table(delta)

    def _fit_all(self, d: dict):
        # Base unigram distributions (always present, quantized)
        c_h = np.bincount(d["harm"], minlength=N_HARM).astype(np.float64) + 1.0
        c_d = np.bincount(d["dur"], minlength=N_DUR).astype(np.float64) + 1.0
        c_v = np.bincount(d["iv"], minlength=N_IV).astype(np.float64) + 1.0
        lp_h0 = np.log(c_h / c_h.sum())
        lp_d0 = np.log(c_d / c_d.sum())
        lp_v0 = np.log(c_v / c_v.sum())

        self.base_h, b_h0 = quantize_table(lp_h0 - lp_h0.mean())
        self.base_d, b_d0 = quantize_table(lp_d0 - lp_d0.mean())
        self.base_v, b_v0 = quantize_table(lp_v0 - lp_v0.mean())
        self.base_bits = float(b_h0 + b_d0 + b_v0 + N_FACTORS)  # +10 bits for subset bitmask

        # F0: harm_{t-1} -> harm_t
        self.t_f0, self.table_bits[0] = self._fit_cond_log_odds(
            d["prev_harm"], N_HARM, d["harm"], N_HARM, self.base_h, alpha=self.alpha
        )
        # F1: (harm_{t-1}, beat_q) -> harm_t
        ctx1 = d["prev_harm"] * N_BEAT + d["beat_q"]
        self.t_f1, self.table_bits[1] = self._fit_cond_log_odds(
            ctx1, N_HARM * N_BEAT, d["harm"], N_HARM, self.base_h, alpha=self.alpha
        )
        # F2: dur_{t-1} -> dur_t
        self.t_f2, self.table_bits[2] = self._fit_cond_log_odds(
            d["prev_dur"], N_DUR, d["dur"], N_DUR, self.base_d, alpha=self.alpha
        )
        # F3: (mcls, beat_q, dur_{t-1}) -> dur_t
        ctx3 = (d["mcls"] * N_BEAT + d["beat_q"]) * N_DUR + d["prev_dur"]
        self.t_f3, self.table_bits[3] = self._fit_cond_log_odds(
            ctx3, 3 * N_BEAT * N_DUR, d["dur"], N_DUR, self.base_d, alpha=self.alpha
        )
        # F4: iv_{t-1} -> iv_t
        self.t_f4, self.table_bits[4] = self._fit_cond_log_odds(
            d["prev_iv"], N_IV, d["iv"], N_IV, self.base_v, alpha=self.alpha
        )
        # F5: step_bucket(iv_{t-1}) -> iv_t (compact contour/leap-recovery)
        self.t_f5, self.table_bits[5] = self._fit_cond_log_odds(
            d["prev_step_bkt"], 7, d["iv"], N_IV, self.base_v, alpha=self.alpha
        )
        # F6: (harm_t, prev_pc) -> iv_t
        ctx6 = d["harm"] * N_PC + d["prev_pc"]
        self.t_f6, self.table_bits[6] = self._fit_cond_log_odds(
            ctx6, N_HARM * N_PC, d["iv"], N_IV, self.base_v, alpha=self.alpha
        )
        # F7: (mode, prev_diat, prev_pc) -> iv_t
        ctx7 = (d["mode"] * 2 + d["prev_diat"]) * N_PC + d["prev_pc"]
        self.t_f7, self.table_bits[7] = self._fit_cond_log_odds(
            ctx7, 2 * 2 * N_PC, d["iv"], N_IV, self.base_v, alpha=self.alpha
        )
        # F8: causal exact motif copy -> 4 scalar quantized boost params (2-gram/3-gram x dur/iv)
        # Estimate hit log-odds on train
        boosts = []
        for cl in (1, 2):
            m = d["copy_len"] == cl
            if m.sum() > 10:
                hit_d = float(np.mean(d["dur"][m] == d["copy_dur_pred"][m]))
                hit_v = float(np.mean(d["iv"][m] == d["copy_iv_pred"][m]))
                p0_d = 1.0 / N_DUR
                p0_v = 1.0 / N_IV
                bd = math.log(max(hit_d, 1e-3) / (1.0 - min(hit_d, 0.999))) - math.log(p0_d / (1.0 - p0_d))
                bv = math.log(max(hit_v, 1e-3) / (1.0 - min(hit_v, 0.999))) - math.log(p0_v / (1.0 - p0_v))
            else:
                bd, bv = 0.0, 0.0
            boosts.extend([bd, bv])
        self.t_f8, self.table_bits[8] = quantize_table(np.array(boosts, dtype=np.float64))

        # F9: causal 3-interval contour/transposition recurrence -> 1 scalar quantized boost param
        m9 = d["seq_iv_pred"] >= 0
        if m9.sum() > 10:
            hit9 = float(np.mean(d["iv"][m9] == d["seq_iv_pred"][m9]))
            p0_v = 1.0 / N_IV
            b9 = math.log(max(hit9, 1e-3) / (1.0 - min(hit9, 0.999))) - math.log(p0_v / (1.0 - p0_v))
        else:
            b9 = 0.0
        self.t_f9, self.table_bits[9] = quantize_table(np.array([b9], dtype=np.float64))

    def eval_factor_logits(self, d: dict) -> Dict[str, Tuple[np.ndarray, List[np.ndarray]]]:
        """Precomputes per-note logit delta arrays for each stream & its candidate factors."""
        N = d["n_notes"]
        # Harm stream: factors [0, 1]
        h_base = np.broadcast_to(self.base_h[None, :], (N, N_HARM)).copy()
        h_f0 = self.t_f0[d["prev_harm"]]
        h_f1 = self.t_f1[d["prev_harm"] * N_BEAT + d["beat_q"]]

        # Dur stream: factors [2, 3, 8]
        d_base = np.broadcast_to(self.base_d[None, :], (N, N_DUR)).copy()
        d_f2 = self.t_f2[d["prev_dur"]]
        d_f3 = self.t_f3[(d["mcls"] * N_BEAT + d["beat_q"]) * N_DUR + d["prev_dur"]]
        d_f8 = np.zeros((N, N_DUR), dtype=np.float64)
        idx1 = np.where(d["copy_len"] == 1)[0]
        if len(idx1):
            d_f8[idx1, d["copy_dur_pred"][idx1]] = self.t_f8[0]
        idx2 = np.where(d["copy_len"] == 2)[0]
        if len(idx2):
            d_f8[idx2, d["copy_dur_pred"][idx2]] = self.t_f8[2]

        # IV stream: factors [4, 5, 6, 7, 8, 9]
        v_base = np.broadcast_to(self.base_v[None, :], (N, N_IV)).copy()
        v_f4 = self.t_f4[d["prev_iv"]]
        v_f5 = self.t_f5[d["prev_step_bkt"]]
        v_f6 = self.t_f6[d["harm"] * N_PC + d["prev_pc"]]
        v_f7 = self.t_f7[(d["mode"] * 2 + d["prev_diat"]) * N_PC + d["prev_pc"]]
        v_f8 = np.zeros((N, N_IV), dtype=np.float64)
        if len(idx1):
            v_f8[idx1, d["copy_iv_pred"][idx1]] = self.t_f8[1]
        if len(idx2):
            v_f8[idx2, d["copy_iv_pred"][idx2]] = self.t_f8[3]
        v_f9 = np.zeros((N, N_IV), dtype=np.float64)
        idx9 = np.where(d["seq_iv_pred"] >= 0)[0]
        if len(idx9):
            v_f9[idx9, d["seq_iv_pred"][idx9]] = self.t_f9[0]

        return {
            "harm": (h_base, [h_f0, h_f1]),
            "dur":  (d_base, [d_f2, d_f3, d_f8]),
            "iv":   (v_base, [v_f4, v_f5, v_f6, v_f7, v_f8, v_f9]),
        }


def _stream_nll_bits(logits: np.ndarray, y: np.ndarray) -> float:
    """Exact strictly normalized Shannon/arithmetic code length in bits."""
    # Numerically stable log-softmax
    m = np.max(logits, axis=1, keepdims=True)
    shifted = logits - m
    lse = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    chosen = logits[np.arange(len(y)), y]
    nll_nats = float(np.sum(lse - chosen))
    return nll_nats / math.log(2.0)


def fit_stream_subsets(
    train_base: np.ndarray,
    train_deltas: List[np.ndarray],
    train_y: np.ndarray,
    eval_sets: Dict[str, Tuple[np.ndarray, List[np.ndarray], np.ndarray]],
) -> Tuple[Dict[int, Dict[str, float]], Dict[int, np.ndarray]]:
    """For all 2^K subsets of a stream, fits exact quantized PoE weights on Train and evaluates bits."""
    K = len(train_deltas)
    N_tr = len(train_y)
    ar_tr = np.arange(N_tr)

    # Pre-verify normalization once on base
    probs_check = np.exp(train_base[:10] - np.max(train_base[:10], axis=1, keepdims=True))
    probs_check /= probs_check.sum(axis=1, keepdims=True)
    assert np.allclose(probs_check.sum(axis=1), 1.0, atol=1e-12)

    results: Dict[int, Dict[str, float]] = {}
    weights_out: Dict[int, np.ndarray] = {}

    for submask in range(1 << K):
        active = [i for i in range(K) if (submask >> i) & 1]
        if not active:
            w_q = np.zeros(0, dtype=np.float64)
            w_bits = 0.0
        else:
            tr_ds = [train_deltas[i] for i in active]

            def loss_and_grad(w: np.ndarray):
                lg = train_base.copy()
                for wi, di in zip(w, tr_ds):
                    lg += wi * di
                mx = np.max(lg, axis=1, keepdims=True)
                ex = np.exp(lg - mx)
                s = np.sum(ex, axis=1, keepdims=True)
                p = ex / s
                nll = float(np.sum(mx[:, 0] + np.log(s[:, 0]) - lg[ar_tr, train_y])) / N_tr
                # Tiny L2 regularization (1e-4) strictly for numerical stability on collinear factors
                nll += 1e-4 * float(np.sum(w * w))
                grad = np.zeros_like(w)
                for j, dj in enumerate(tr_ds):
                    exp_dj = np.sum(p * dj, axis=1)
                    obs_dj = dj[ar_tr, train_y]
                    grad[j] = float(np.sum(exp_dj - obs_dj)) / N_tr + 2e-4 * w[j]
                return nll, grad

            w0 = np.full(len(active), 0.7 / max(1, len(active)), dtype=np.float64)
            bounds = [(0.0, 2.5)] * len(active)
            opt = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 40, "ftol": 1e-7})
            # Explicitly quantize fitted weights to 1/32 precision (7 bits each in [0, 2.5])
            w_q = np.round(opt.x * 32.0) / 32.0
            w_bits = 7.0 * len(active)

        weights_out[submask] = w_q
        row = {"weight_bits": float(w_bits)}
        # Evaluate Train and every eval split
        lg_tr = train_base.copy()
        for wi, idx in zip(w_q, active):
            lg_tr += wi * train_deltas[idx]
        row["train"] = _stream_nll_bits(lg_tr, train_y)

        for name, (ebase, edeltas, ey) in eval_sets.items():
            lg = ebase.copy()
            for wi, idx in zip(w_q, active):
                lg += wi * edeltas[idx]
            row[name] = _stream_nll_bits(lg, ey)
        results[submask] = row

    return results, weights_out


def assemble_full_lattice(
    lib: FactorLibrary,
    stream_res: Dict[str, Dict[int, Dict[str, float]]],
    split_names: List[str],
    param_bit_scale: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Assembles exact (m(S), r(S)) across all 2^10 = 1,024 subsets."""
    N = 1 << N_FACTORS
    model_bits = np.zeros(N, dtype=np.float64)
    resid_bits = {sp: np.zeros(N, dtype=np.float64) for sp in split_names}

    for mask in range(N):
        # Extract submasks for each stream
        hm = sum(((mask >> f) & 1) << j for j, f in enumerate(HARM_IDX))
        dm = sum(((mask >> f) & 1) << j for j, f in enumerate(DUR_IDX))
        vm = sum(((mask >> f) & 1) << j for j, f in enumerate(IV_IDX))

        t_bits = lib.base_bits
        for f in range(N_FACTORS):
            if (mask >> f) & 1:
                t_bits += lib.table_bits[f]
        w_bits = (
            stream_res["harm"][hm]["weight_bits"]
            + stream_res["dur"][dm]["weight_bits"]
            + stream_res["iv"][vm]["weight_bits"]
        )
        model_bits[mask] = param_bit_scale * (t_bits + w_bits)

        for sp in split_names:
            resid_bits[sp][mask] = (
                stream_res["harm"][hm][sp]
                + stream_res["dur"][dm][sp]
                + stream_res["iv"][vm][sp]
            )
    return model_bits, resid_bits


def mask_to_names(mask: int) -> List[str]:
    return [FACTOR_NAMES[i] for i in range(N_FACTORS) if (mask >> i) & 1]


def audit_landscape(
    model_bits: np.ndarray,
    resid_bits: np.ndarray,
    label: str,
) -> dict:
    """Runs Astra's complete landscape, barrier, Pareto/nonconvex, and fixed-budget audit."""
    total = model_bits + resid_bits
    g_idx = int(np.argmin(total))
    g_val = float(total[g_idx])

    # 1. Unrestricted Hamming-1 local minima
    mins1 = find_local_minima(total, N_FACTORS, radius=1)
    trapped1 = [m for m in mins1 if float(total[m]) > g_val + 1e-6]
    greedy_end, greedy_trace = greedy_descent(total, N_FACTORS, start=0, radius=1)

    trapped_details = []
    for lm in trapped1:
        h1, dst1, path1 = minimax_barrier_height(total, N_FACTORS, start=lm, target=g_idx, radius=1)
        h_any, dst_any, _ = minimax_barrier_height(total, N_FACTORS, start=lm, target=None, radius=1)
        h2, _, _ = minimax_barrier_height(total, N_FACTORS, start=lm, target=g_idx, radius=2)
        trapped_details.append(dict(
            mask=int(lm),
            factors=mask_to_names(lm),
            total_bits=float(total[lm]),
            excess_over_global=float(total[lm] - g_val),
            barrier_to_global_r1=float(h1),
            barrier_to_any_better_r1=float(h_any),
            barrier_to_global_r2=float(h2),
            path_r1=[int(x) for x in path1],
        ))

    # 2. Capacity-constrained fixed-slot slices (popcount <= K, Astra exchange/README.md)
    popcounts = np.array([bin(m).count("1") for m in range(1 << N_FACTORS)])
    slot_audits = {}
    for K in (2, 3, 4, 5):
        allowed = popcounts <= K
        sub_costs = np.where(allowed, total, np.inf)
        sub_g = int(np.argmin(sub_costs))
        sub_mins = find_local_minima(total, N_FACTORS, radius=1, allowed_mask=allowed)
        sub_trapped = [m for m in sub_mins if float(total[m]) > float(total[sub_g]) + 1e-6]
        g_end_k, _ = greedy_descent(total, N_FACTORS, start=0, radius=1, allowed_mask=allowed)
        max_bar_k = 0.0
        for lm in sub_trapped:
            hb, _, _ = minimax_barrier_height(total, N_FACTORS, start=lm, target=sub_g, radius=1, allowed_mask=allowed)
            if hb < math.inf:
                max_bar_k = max(max_bar_k, hb)
        slot_audits[f"K_le_{K}"] = dict(
            global_mask=int(sub_g),
            global_factors=mask_to_names(sub_g),
            global_bits=float(total[sub_g]),
            greedy_mask=int(g_end_k),
            greedy_excess=float(total[g_end_k] - total[sub_g]),
            n_local_minima=len(sub_mins),
            n_trapped=len(sub_trapped),
            max_barrier_r1=float(max_bar_k),
        )

    # 3. Fixed model-bit budget slices (m(S) <= B, Kolmogorov structure function budget)
    budget_audits = {}
    for frac in (0.15, 0.30, 0.50, 0.70):
        B = float(np.quantile(model_bits, frac))
        allowed = model_bits <= B + 1e-9
        sub_costs = np.where(allowed, resid_bits, np.inf)  # minimize r(S) s.t. m(S) <= B
        sub_g = int(np.argmin(sub_costs))
        sub_mins = find_local_minima(resid_bits, N_FACTORS, radius=1, allowed_mask=allowed)
        sub_trapped = [m for m in sub_mins if float(resid_bits[m]) > float(resid_bits[sub_g]) + 1e-6]
        g_end_b, _ = greedy_descent(resid_bits, N_FACTORS, start=0, radius=1, allowed_mask=allowed)
        hb_g, _, _ = (
            minimax_barrier_height(resid_bits, N_FACTORS, start=g_end_b, target=sub_g, radius=1, allowed_mask=allowed)
            if g_end_b != sub_g else (0.0, sub_g, [sub_g])
        )
        budget_audits[f"B_q{int(frac*100)}"] = dict(
            budget_bits=round(B, 1),
            global_mask=int(sub_g),
            global_factors=mask_to_names(sub_g),
            global_resid=float(resid_bits[sub_g]),
            greedy_mask=int(g_end_b),
            greedy_factors=mask_to_names(g_end_b),
            greedy_excess_bits=float(resid_bits[g_end_b] - resid_bits[sub_g]),
            greedy_barrier_r1=float(hb_g),
            n_local_minima=len(sub_mins),
            n_trapped=len(sub_trapped),
        )

    # 4. Exact Pareto front & lower convex hull (Astra Cutoff.lean)
    pf = pareto_and_convex_hull(model_bits, resid_bits)

    return dict(
        label=label,
        n_models=int(len(total)),
        empty_bits=float(total[0]),
        global_mask=int(g_idx),
        global_factors=mask_to_names(g_idx),
        global_model_bits=float(model_bits[g_idx]),
        global_resid_bits=float(resid_bits[g_idx]),
        global_total_bits=float(g_val),
        greedy_mask=int(greedy_end),
        greedy_factors=mask_to_names(greedy_end),
        greedy_excess_bits=float(total[greedy_end] - g_val),
        n_local_minima_r1=len(mins1),
        n_trapped_r1=len(trapped1),
        trapped_details=trapped_details,
        slot_budget_audits=slot_audits,
        model_bit_budget_audits=budget_audits,
        pareto_count=len(pf["pareto"]),
        hull_count=len(pf["hull"]),
        skipped_by_all_linear_prices_count=len(pf["skipped"]),
        skipped_frac=float(len(pf["skipped"]) / max(1, len(pf["pareto"]))),
        pareto_points=[
            dict(mask=int(i), m=round(float(model_bits[i]), 2), r=round(float(resid_bits[i]), 2),
                 on_hull=(i in set(pf["hull"])), factors=mask_to_names(i))
            for i in pf["pareto"]
        ],
    )


def run_certified_search_audit(
    model_bits: np.ndarray,
    resid_bits: np.ndarray,
    stream_res: Dict[str, Dict[int, Dict[str, float]]],
    split_name: str,
) -> dict:
    """Tests Astra's CertifiedSearch.lean lower-envelope stopping scan using exact stream block caps.

    Because total residual r(S) = r_harm(hm) + r_dur(dm) + r_iv(vm), we construct sound block caps
    D_block(a, b) = sum_{stream in {harm,dur,iv}} max_drop_stream(a_s, b_s)
    using per-factor activation bounds (strictly sound!) AND compare against a miscalibrated
    (optimistic / wrong-prior) bound to reproduce Astra's wrong-prior failure control!
    """
    # Compute exact per-factor sound max single-step drop (turning factor f ON or OFF)
    # Using exact empirical worst-case drop per factor across the lattice (sound Lipschitz bound)
    max_on_drop = np.zeros(N_FACTORS, dtype=np.float64)
    max_off_drop = np.zeros(N_FACTORS, dtype=np.float64)
    for mask in range(1 << N_FACTORS):
        ra = float(resid_bits[mask])
        for f in range(N_FACTORS):
            nb = mask ^ (1 << f)
            rb = float(resid_bits[nb])
            drop = max(0.0, ra - rb)
            if ((nb >> f) & 1) == 1:
                if drop > max_on_drop[f]:
                    max_on_drop[f] = drop
            else:
                if drop > max_off_drop[f]:
                    max_off_drop[f] = drop

    def sound_cap(a: int, b: int) -> float:
        diff_on = b & (~a)
        diff_off = a & (~b)
        d = 0.0
        for f in range(N_FACTORS):
            if (diff_on >> f) & 1:
                d += max_on_drop[f]
            elif (diff_off >> f) & 1:
                d += max_off_drop[f]
        return d

    # Wrong-prior (optimistic 0.4x) cap to verify failure when bound is unsound
    def wrong_cap(a: int, b: int) -> float:
        return 0.4 * sound_cap(a, b)

    # Scan in ascending model-bit order (natural Kolmogorov complexity order!)
    asc_order = list(np.argsort(model_bits))
    out = {}
    for tol in (0.0, 20.0, 100.0):
        out[f"sound_tol_{int(tol)}"] = certified_stopping_scan(
            model_bits, resid_bits, sound_cap, asc_order, tol_bits=tol
        )
    out["wrong_prior_0.4x_tol_0"] = certified_stopping_scan(
        model_bits, resid_bits, wrong_cap, asc_order, tol_bits=0.0
    )
    return out


def run_composer(composer: str) -> dict:
    t0 = time.time()
    print(f"\n================ EXPERIMENT 1: {composer} ================")
    splits, corp_rep = load_curated_pd_corpus(composer)
    tr = concat_split(splits["train"])
    va = concat_split(splits["val"])
    te = concat_split(splits["test"])
    te_bar_null = concat_split(make_null_movements(splits["test"], "bar_shuffle", seed=2026))
    te_note_null = concat_split(make_null_movements(splits["test"], "note_shuffle", seed=2027))

    # Also build sample-size scaling subsets of Val/Test (1 mvt, 3 mvts, 8 mvts) for rare_break_even
    te_1mvt = concat_split(splits["test"][:1])
    te_3mvt = concat_split(splits["test"][:3])
    te_8mvt = concat_split(splits["test"][:8])

    lib = FactorLibrary(tr, alpha=2.0)
    print(f"Base bits: {lib.base_bits:.1f} | Factor table bits:")
    for i, name in enumerate(FACTOR_NAMES):
        print(f"  {name:15s}: {lib.table_bits[i]:8.1f} bits")

    tr_lg = lib.eval_factor_logits(tr)
    eval_datas = {
        "val": va,
        "test": te,
        "test_bar_null": te_bar_null,
        "test_note_null": te_note_null,
        "test_1mvt": te_1mvt,
        "test_3mvt": te_3mvt,
        "test_8mvt": te_8mvt,
    }
    eval_lgs = {k: lib.eval_factor_logits(v) for k, v in eval_datas.items()}

    stream_res = {}
    for st, y_key in (("harm", "harm"), ("dur", "dur"), ("iv", "iv")):
        ev_map = {
            name: (eval_lgs[name][st][0], eval_lgs[name][st][1], eval_datas[name][y_key])
            for name in eval_datas
        }
        stream_res[st], _ = fit_stream_subsets(
            tr_lg[st][0], tr_lg[st][1], tr[y_key], ev_map
        )

    split_names = ["train"] + list(eval_datas.keys())
    model_bits, resid_bits = assemble_full_lattice(lib, stream_res, split_names, param_bit_scale=1.0)

    # Full audits on Val, Untouched Test, Nulls, and Sample-Size Scaling
    audits = {}
    for sp in ("val", "test", "test_bar_null", "test_note_null", "test_1mvt", "test_3mvt", "test_8mvt"):
        audits[sp] = audit_landscape(model_bits, resid_bits[sp], f"{composer}_{sp}")
        a = audits[sp]
        print(
            f"  [{sp:14s}] N={eval_datas[sp]['n_notes']:5d} | "
            f"Global={a['global_total_bits']:9.1f}b (m={a['global_model_bits']:6.1f}, r={a['global_resid_bits']:9.1f}) | "
            f"r1_mins={a['n_local_minima_r1']} (trapped={a['n_trapped_r1']}) | "
            f"Pareto={a['pareto_count']} (Hull={a['hull_count']}, Skipped={a['skipped_by_all_linear_prices_count']}={a['skipped_frac']*100:.1f}%) | "
            f"Factors={a['global_factors']}"
        )

    # Lambda / bit-precision sweep (testing robustness of local minima across penalty scales)
    lambda_sweep = []
    for lam in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        tot = lam * model_bits + resid_bits["test"]
        mins = find_local_minima(tot, N_FACTORS, radius=1)
        g = int(np.argmin(tot))
        trapped = [m for m in mins if float(tot[m]) > float(tot[g]) + 1e-6]
        g_end, _ = greedy_descent(tot, N_FACTORS, start=0, radius=1)
        max_bar = 0.0
        for lm in trapped:
            hb, _, _ = minimax_barrier_height(tot, N_FACTORS, start=lm, target=g, radius=1)
            max_bar = max(max_bar, hb)
        lambda_sweep.append(dict(
            lam=lam,
            global_mask=int(g),
            global_factors=mask_to_names(g),
            n_local_minima_r1=len(mins),
            n_trapped_r1=len(trapped),
            greedy_excess_bits=float(tot[g_end] - tot[g]),
            max_barrier_r1=float(max_bar),
        ))

    # Certified stopping scan on Test
    cert = run_certified_search_audit(model_bits, resid_bits["test"], stream_res, "test")
    print(
        f"  [CertifiedScan ] Sound(tol=0): evals={cert['sound_tol_0']['n_evals']}/1024 "
        f"(pruned {cert['sound_tol_0']['pruned_frac']*100:.1f}%, regret={cert['sound_tol_0']['regret_bits']:.2f}b, H={cert['sound_tol_0']['certificate_H']:.2f}b) | "
        f"WrongPrior(0.4x): evals={cert['wrong_prior_0.4x_tol_0']['n_evals']}/1024, regret={cert['wrong_prior_0.4x_tol_0']['regret_bits']:.1f}b!"
    )

    # Save full lattice arrays for plotting
    np.savez_compressed(
        os.path.join(OUT_DIR, f"exp1_{composer.lower()}_lattice.npz"),
        model_bits=model_bits,
        resid_val=resid_bits["val"],
        resid_test=resid_bits["test"],
        resid_bar_null=resid_bits["test_bar_null"],
        resid_note_null=resid_bits["test_note_null"],
        resid_1mvt=resid_bits["test_1mvt"],
        resid_3mvt=resid_bits["test_3mvt"],
    )

    return dict(
        composer=composer,
        corpus_report=corp_rep,
        factor_names=FACTOR_NAMES,
        base_bits=lib.base_bits,
        factor_table_bits={FACTOR_NAMES[i]: round(lib.table_bits[i], 2) for i in range(N_FACTORS)},
        audits=audits,
        lambda_sweep=lambda_sweep,
        certified_scan=cert,
        runtime_sec=round(time.time() - t0, 2),
    )


def main():
    out = {}
    for comp in ("Mozart", "Haydn"):
        out[comp] = run_composer(comp)
    path = os.path.join(OUT_DIR, "exp1_feature_lattice_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 1 results to {path}")


if __name__ == "__main__":
    main()
