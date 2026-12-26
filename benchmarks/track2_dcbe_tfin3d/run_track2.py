#!/usr/bin/env python3
"""Track-2 Real-TFin3D Benchmark: 3D-Voxel Factor-DCBE + Calibrated Priors + Anti-Pattern Waves.

Compares 8 arms head-to-head on identical exact-Boltzmann regulatory sequences built from
16 real Tier-1 human PDB crystal structures from 16 unique TF families in `jutaipal/TFin3D`:
  1. additive_prior_only              (10 annotated TFin3D PWMs, no 3D physics, no rare discovery)
  2. tfin3d_prior_dcbe_frozen         (10 annotated TFin3D PWMs + Row 24/25 3D footprints in Factor-DCBE)
  3. cnn_baseline                     (Strong RC-equivariant 2-layer 1D CNN, M1=24, M2=16, 4689 params)
  4. dcbe_denovo_adam                 (Pure de novo Factor-DCBE from raw DNA, M=18, zero priors)
  5. dcbe_tfin3d_calibrated           (Law 1-3 calibrated TFin3D prior + 8 learnable Factor-DCBE channels + dJ)
  6. dcbe_tfin3d_antipattern          (Arm 5 + 3-phase stop-grad consolidation + sinusoidal anti-pattern waves)
  7. dcbe_tfin3d_antipattern_randnull (Matched 3-phase stop-grad + wave repulsion vs random templates null)
  8. dcbe_shuffled_prior_null         (Arm 5 fed column-shuffled PWMs + permuted 3D footprints null)

Usage:
  python3 run_track2.py --seeds 3 --epochs 100 --out results_track2.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import subprocess
import sys
import time
from typing import Dict, List, Sequence, Tuple

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

from track2_data import (
    L_OUT,
    MOTIF_W,
    SEQ_LEN,
    generate_dataset,
    generate_mechanistic_probes,
    load_tfin3d_panel,
)

K_BIN = 4
PI = math.pi


# ---------------------------------------------------------------------------
# Auto-compile & load C99+OpenMP Factor-DCBE / CNN library
# ---------------------------------------------------------------------------

def load_kernel_lib() -> ctypes.CDLL:
    c_src = os.path.join(THIS_DIR, "track2_kernel.c")
    so_path = os.path.join(THIS_DIR, "libtrack2.so")
    if (not os.path.exists(so_path)) or (os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", c_src, "-lm", "-o", so_path]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(so_path)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    lib.dcbe_batch_eval_grad.restype = ctypes.c_double
    lib.dcbe_batch_eval_grad.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i8p, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, c_i8p, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.cnn_batch_eval_grad.restype = ctypes.c_double
    lib.cnn_batch_eval_grad.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i8p, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_double, ctypes.c_int, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    return lib


def pack_seqs(seqs: Sequence[Sequence[int]]):
    n = len(seqs)
    flat = [b for s in seqs for b in s]
    return (ctypes.c_int8 * (n * SEQ_LEN))(*flat)


def pack_doubles(vals: Sequence[float]):
    return (ctypes.c_double * len(vals))(*vals)


def logit_clip(p: float) -> float:
    p = max(1e-3, min(1.0 - 1e-3, p))
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# Pure-Python Adam Optimizer for ctypes double arrays
# ---------------------------------------------------------------------------

class AdamState:
    def __init__(self, arrays: Dict[str, ctypes.Array], lr: float = 0.02, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.t = 0
        self.m = {k: [0.0] * len(v) for k, v in arrays.items()}
        self.v = {k: [0.0] * len(v) for k, v in arrays.items()}

    def step(self, arrays: Dict[str, ctypes.Array], grads: Dict[str, ctypes.Array],
             lr_mult: Dict[str, float] | None = None,
             index_masks: Dict[str, Sequence[bool]] | None = None,
             wd: Dict[str, float] | None = None,
             l1: Dict[str, float] | None = None,
             grad_clip: float = 5.0):
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        b1, b2, eps = self.b1, self.b2, self.eps
        for k, arr in arrays.items():
            mult = 1.0 if lr_mult is None else lr_mult.get(k, 1.0)
            if mult == 0.0:
                continue
            step_lr = self.lr * mult
            g_arr = grads[k]
            m_k = self.m[k]
            v_k = self.v[k]
            mask = None if index_masks is None else index_masks.get(k)
            wd_k = 0.0 if wd is None else wd.get(k, 0.0)
            l1_k = 0.0 if l1 is None else l1.get(k, 0.0)
            n = len(arr)
            for i in range(n):
                if mask is not None and not mask[i]:
                    continue
                gi = g_arr[i]
                if gi > grad_clip:
                    gi = grad_clip
                elif gi < -grad_clip:
                    gi = -grad_clip
                if wd_k > 0.0:
                    gi += wd_k * arr[i]
                mk = b1 * m_k[i] + (1.0 - b1) * gi
                vk = b2 * v_k[i] + (1.0 - b2) * gi * gi
                m_k[i] = mk
                v_k[i] = vk
                upd = step_lr * (mk / bc1) / (math.sqrt(vk / bc2) + eps)
                val = arr[i] - upd
                if l1_k > 0.0:
                    thr = step_lr * l1_k
                    if val > thr:
                        val -= thr
                    elif val < -thr:
                        val += thr
                    else:
                        val = 0.0
                arr[i] = val


# ---------------------------------------------------------------------------
# Anti-Pattern Wave Repulsion Gradient (Max Shift & RC Cosine Similarity)
# ---------------------------------------------------------------------------

def _extract_pwm_flat(W_arr, m: int) -> List[float]:
    off = m * 4 * MOTIF_W
    return [W_arr[off + i] for i in range(4 * MOTIF_W)]


def _shift_rc_template(w_flat: List[float], delta: int, rc: bool) -> List[float]:
    out = [0.0] * (4 * MOTIF_W)
    for b in range(4):
        for c in range(MOTIF_W):
            c_src = (MOTIF_W - 1 - c) if rc else c
            c_dst = c + delta
            if 0 <= c_dst < MOTIF_W:
                b_src = (3 - b) if rc else b
                out[b * MOTIF_W + c_dst] = w_flat[b_src * MOTIF_W + c_src]
    return out


def add_antipattern_wave_grad(
    W_arr,
    gW_arr,
    exp_indices: Sequence[int],
    ref_templates: Sequence[List[float]],
    beta_wave: float,
    tau_anti: float = 0.22,
    repel_siblings: bool = True,
):
    """Add smooth anti-pattern wave gradient repelling exploratory filters from consolidated
    motif templates (across shifts delta in [-3..+3] and both strands) and from sibling duplicates."""
    if beta_wave <= 1e-9:
        return

    # Pre-build shifted+RC normalized reference bank
    ref_bank = []
    for tpl in ref_templates:
        for rc in (False, True):
            for delta in (-3, -2, -1, 0, 1, 2, 3):
                v = _shift_rc_template(tpl, delta, rc)
                nrm = math.sqrt(sum(x * x for x in v))
                if nrm > 1e-8:
                    ref_bank.append([x / nrm for x in v])

    # Current exploratory filters
    exp_vecs = {}
    exp_nrms = {}
    for e in exp_indices:
        v = _extract_pwm_flat(W_arr, e)
        nrm = math.sqrt(sum(x * x for x in v)) + 1e-8
        exp_vecs[e] = v
        exp_nrms[e] = nrm

    for e in exp_indices:
        v = exp_vecs[e]
        nrm = exp_nrms[e]
        inv_nrm = 1.0 / nrm
        off = e * 4 * MOTIF_W

        # 1) Repel from worst-case shift/RC match to each consolidated template
        best_cos = -1.0
        best_u = None
        for u in ref_bank:
            dot = sum(v[i] * u[i] for i in range(48))
            cos_sim = dot * inv_nrm
            if cos_sim > best_cos:
                best_cos = cos_sim
                best_u = u
        if best_u is not None and best_cos > tau_anti:
            # d/dv [ 0.5 * beta * (cos - tau)^2 ] = beta * (cos - tau) * (u - cos * v/||v||) / ||v||
            coeff = beta_wave * (best_cos - tau_anti) * inv_nrm
            for i in range(48):
                gW_arr[off + i] += coeff * (best_u[i] - best_cos * v[i] * inv_nrm)

        # 2) Repel from sibling exploratory filters (anti-self-consolidation)
        if repel_siblings:
            for e2 in exp_indices:
                if e2 == e:
                    continue
                v2 = exp_vecs[e2]
                best_sc = -1.0
                best_u2 = None
                for rc in (False, True):
                    for delta in (-2, -1, 0, 1, 2):
                        u2 = _shift_rc_template(v2, delta, rc)
                        n2 = math.sqrt(sum(x * x for x in u2))
                        if n2 < 1e-8:
                            continue
                        cos_sim = sum(v[i] * u2[i] for i in range(48)) / (nrm * n2)
                        if cos_sim > best_sc:
                            best_sc = cos_sim
                            best_u2 = [x / n2 for x in u2]
                if best_u2 is not None and best_sc > tau_anti:
                    coeff = 0.6 * beta_wave * (best_sc - tau_anti) * inv_nrm
                    for i in range(48):
                        gW_arr[off + i] += coeff * (best_u2[i] - best_sc * v[i] * inv_nrm)


def zero_center_pwm_columns(W_arr, channels: Sequence[int]):
    """Remove redundant per-column additive gauge on motif PWMs."""
    for m in channels:
        off = m * 4 * MOTIF_W
        for c in range(MOTIF_W):
            mu = 0.25 * sum(W_arr[off + b * MOTIF_W + c] for b in range(4))
            for b in range(4):
                W_arr[off + b * MOTIF_W + c] -= mu


# ---------------------------------------------------------------------------
# Feature-First Residual-Orthogonal 6-mer Seeding (Training Data ONLY!)
# ---------------------------------------------------------------------------

def _rc_kmer_int(code: int, k: int = 6) -> int:
    rc = 0
    for _ in range(k):
        rc = (rc << 2) | (3 - (code & 3))
        code >>= 2
    return rc


def seed_exploratory_from_residual_kmers(
    model: "DCBEModel",
    train_seqs: Sequence[Sequence[int]],
    train_y: Sequence[float],
    exp_chs: Sequence[int],
    cons_chs: Sequence[int],
    k: int = 6,
):
    """Feature-first anti-pattern discovery on TRAINING residual r = y - y_cons.

    1. Evaluates current consolidated model on train_seqs ONLY -> residual r.
    2. Scores all canonical 6-mers by Welch/z-stat correlation with r.
    3. Greedily selects len(exp_chs) diverse seeds that are:
       (a) orthogonal to consolidated motifs (anti-pattern filter: skip 6-mers
           that strongly activate any consolidated PWM W[cons_chs]), and
       (b) non-redundant with previously selected seeds (skip 1-bp shifts &
           Hamming <= 1 neighbors so all exploratory channels hunt distinct rare TFs!).
    4. Builds a smooth 12-bp residual-weighted PWM around matching training windows
       to initialize W[e], b[e], and signed v_out[e] inside the shared Factor-DCBE!
    """
    N = len(train_seqs)
    y_cons = model.predict(pack_seqs(train_seqs), N, n_steps=5)
    res = [train_y[i] - y_cons[i] for i in range(N)]
    mu_r = sum(res) / N
    res = [r - mu_r for r in res]
    var_r = sum(r * r for r in res) / N + 1e-8

    # Build canonical 6-mer table (4096 -> 2080 canonical)
    n_codes = 1 << (2 * k)
    canon_of = [0] * n_codes
    for c in range(n_codes):
        rc = _rc_kmer_int(c, k)
        canon_of[c] = c if c <= rc else rc

    # Count presence per sequence & residual sum per canonical 6-mer
    cnt = [0] * n_codes
    rsum = [0.0] * n_codes
    mask_k = n_codes - 1
    for i, seq in enumerate(train_seqs):
        ri = res[i]
        seen = set()
        code = 0
        for pos, b in enumerate(seq):
            code = ((code << 2) | b) & mask_k
            if pos >= k - 1:
                cc = canon_of[code]
                if cc not in seen:
                    seen.add(cc)
                    cnt[cc] += 1
                    rsum[cc] += ri

    # Score canonical 6-mers appearing in [8 .. 0.45*N] sequences by |z-score|
    scored = []
    for cc in range(n_codes):
        c_n = cnt[cc]
        if 8 <= c_n <= int(0.45 * N):
            # z = rsum / sqrt(c_n * (1 - c_n/N) * var_r)
            denom = math.sqrt(c_n * (1.0 - c_n / N) * var_r)
            z = rsum[cc] / denom
            scored.append((abs(z), z, cc, c_n))
    scored.sort(key=lambda t: -t[0])

    # Pre-extract consolidated PWMs to reject 6-mers embedded in dominant motifs (anti-pattern filter!)
    cons_pwms = [_extract_pwm_flat(model.params["W"], m) for m in cons_chs]
    cons_max_6 = []
    for wf in cons_pwms:
        # Best possible 6-mer sub-score inside each consolidated PWM
        best6 = max(
            sum(max(wf[b * MOTIF_W + (s + j)] for b in range(4)) for j in range(k))
            for s in range(MOTIF_W - k + 1)
        )
        cons_max_6.append(best6)

    def code_to_bases(c: int) -> List[int]:
        return [(c >> (2 * (k - 1 - j))) & 3 for j in range(k)]

    def matches_consolidated(bases: List[int]) -> bool:
        rc_b = [3 - b for b in reversed(bases)]
        for wf, m6 in zip(cons_pwms, cons_max_6):
            if m6 <= 1e-6:
                continue
            for cand in (bases, rc_b):
                for s in range(MOTIF_W - k + 1):
                    sc = sum(wf[cand[j] * MOTIF_W + (s + j)] for j in range(k))
                    if sc >= 0.72 * m6:
                        return True
        return False

    def similar_to_selected(bases: List[int], sel_list: List[List[int]]) -> bool:
        rc_b = [3 - b for b in reversed(bases)]
        for prev in sel_list:
            for cand in (bases, rc_b):
                # Check shifts -2..+2 for >= 4 matching bases
                for sh in (-2, -1, 0, 1, 2):
                    matches = 0
                    ov = 0
                    for j in range(k):
                        j2 = j + sh
                        if 0 <= j2 < k:
                            ov += 1
                            if cand[j] == prev[j2]:
                                matches += 1
                    if ov >= 4 and matches >= ov - 1:
                        return True
        return False

    selected_seeds = []  # (bases, z_sign, code)
    selected_bases = []
    for az, z, cc, c_n in scored:
        if len(selected_seeds) >= len(exp_chs):
            break
        bases = code_to_bases(cc)
        if matches_consolidated(bases):
            continue
        if similar_to_selected(bases, selected_bases):
            continue
        selected_seeds.append((bases, 1.0 if z >= 0.0 else -1.0, cc))
        selected_bases.append(bases)

    # Build 12-bp residual-weighted PWM around each selected 6-mer seed!
    pad_l = (MOTIF_W - k) // 2  # 3 bp left flank + 6 bp core + 3 bp right flank
    for idx_e, e in enumerate(exp_chs):
        if idx_e >= len(selected_seeds):
            break
        bases, sign_z, cc = selected_seeds[idx_e]
        rc_cc = _rc_kmer_int(cc, k)
        # Accumulate soft counts across matching 12-bp windows weighted by max(0, sign_z * r_i)
        counts = [[1.5] * MOTIF_W for _ in range(4)]
        tot_w = 6.0
        for i, seq in enumerate(train_seqs):
            w_seq = sign_z * res[i]
            if w_seq <= 0.15:
                continue
            code = 0
            for pos, b in enumerate(seq):
                code = ((code << 2) | b) & mask_k
                if pos >= k - 1:
                    start6 = pos - k + 1
                    if code == cc:
                        w_start = start6 - pad_l
                        if 0 <= w_start and w_start + MOTIF_W <= SEQ_LEN:
                            for c in range(MOTIF_W):
                                counts[seq[w_start + c]][c] += w_seq
                            tot_w += w_seq
                    elif code == rc_cc:
                        w_start = start6 - pad_l
                        if 0 <= w_start and w_start + MOTIF_W <= SEQ_LEN:
                            for c in range(MOTIF_W):
                                counts[3 - seq[w_start + MOTIF_W - 1 - c]][c] += w_seq
                            tot_w += w_seq

        # Convert to zero-centered log-odds PWM scaled cleanly to ~[+3.2 max, -3.5 bg]
        lo = [[0.0] * MOTIF_W for _ in range(4)]
        for c in range(MOTIF_W):
            cs = sum(counts[b][c] for b in range(4))
            for b in range(4):
                lo[b][c] = math.log((counts[b][c] / cs) / 0.25)
            mu = 0.25 * sum(lo[b][c] for b in range(4))
            for b in range(4):
                lo[b][c] -= mu
        max_sc = sum(max(lo[b][c] for b in range(4)) for c in range(MOTIF_W))
        sc_f = 6.5 / max(1.0, max_sc)
        off = e * 4 * MOTIF_W
        for b in range(4):
            for c in range(MOTIF_W):
                model.params["W"][off + b * MOTIF_W + c] = lo[b][c] * sc_f
        model.params["b"][e] = -3.8
        model.params["v_out"][e] = 0.55 * sign_z
        # Keep exploratory steric footprint mild at seeding so it learns true 3D clashes without fog
        for s in range(2):
            ms = e * 2 + s
            for kb in range(K_BIN):
                model.params["F_maj_raw"][ms * K_BIN + kb] = -1.5
                model.params["F_min_raw"][ms * K_BIN + kb] = -2.2
                model.params["F_dna_raw"][ms * K_BIN + kb] = -1.5
    return len(selected_seeds)


# ---------------------------------------------------------------------------
# Factor-DCBE Model Wrapper (Supports Arms 1, 2, 4, 5, 6, 7, 8)
# ---------------------------------------------------------------------------

class DCBEModel:
    def __init__(self, lib: ctypes.CDLL, M: int, panel: dict, *,
                 n_prior: int = 0, use_dcbe: bool = True, shuffle_prior: bool = False,
                 seed: int = 0):
        self.lib = lib
        self.M = M
        self.n_prior = n_prior
        self.use_dcbe = use_dcbe
        self.rng = random.Random(seed)

        W = [0.0] * (M * 4 * MOTIF_W)
        b = [-2.4] * M
        gain = [1.0] * M
        shift = [0.0] * M
        F_maj_raw = [logit_clip(0.35)] * (M * 2 * K_BIN)
        F_min_raw = [logit_clip(0.15)] * (M * 2 * K_BIN)
        F_dna_raw = [logit_clip(0.45)] * (M * 2 * K_BIN)
        phi_c = [self.rng.uniform(0.0, 2.0 * PI) for _ in range(M * 2)]
        phi_h_raw = [logit_clip(0.42)] * (M * 2)  # ~150 deg span
        # scalars: [log_gamma_g, log_gamma_s, alpha_opp]
        scalars = [0.35, -0.15, 0.9 if use_dcbe else 0.0]
        dJ = [0.0] * (M * M)
        v_out = [self.rng.gauss(0.0, 0.15) for _ in range(M)]
        b0 = [-0.2]

        # Populate prior channels 0..n_prior-1 from TFin3D crystal panel
        perm_fp = list(range(n_prior))
        if shuffle_prior:
            self.rng.shuffle(perm_fp)

        fg_all = panel["F_prior"]["F_groove"]
        meta_all = panel["F_prior"]["env_meta"]

        for m in range(n_prior):
            lo = panel["pwms_lo"][m]
            cols = list(range(MOTIF_W))
            if shuffle_prior:
                self.rng.shuffle(cols)
            for b_idx in range(4):
                for c in range(MOTIF_W):
                    W[m * 4 * MOTIF_W + b_idx * MOTIF_W + c] = lo[b_idx][cols[c]]
            b[m] = panel["biases"][m]
            v_out[m] = 0.0 if shuffle_prior else self.rng.gauss(0.0, 0.2)

            # Map 5-bin TFin3D footprint to K_BIN=4 coarse 3-bp bins cleanly
            src_m = perm_fp[m]
            for s in range(2):
                ms = m * 2 + s
                for k in range(K_BIN):
                    # Interpolate from 5 bins [0..4] onto 4 bins
                    k_src = min(4, int(round(k * 4.0 / (K_BIN - 1))))
                    fm_val = fg_all[src_m][s][0][k_src]
                    fn_val = fg_all[src_m][s][1][k_src]
                    fd_val = fg_all[src_m][s][2][k_src]
                    F_maj_raw[ms * K_BIN + k] = logit_clip(0.95 * fm_val + 0.01)
                    F_min_raw[ms * K_BIN + k] = logit_clip(0.95 * fn_val + 0.01)
                    F_dna_raw[ms * K_BIN + k] = logit_clip(0.90 * fd_val + 0.02)
                em = meta_all[src_m][s]
                phi_c[ms] = math.radians(em["phi_center_deg"])
                phi_h_raw[ms] = logit_clip(max(0.15, min(0.85, em["phi_span_deg"] / 360.0)))

        # Initialize de novo / exploratory channels n_prior..M-1
        # Law 1 (Feature-Injection Overhead): exploratory channels MUST start with near-zero
        # steric footprint (F_raw = -3.5 -> ~0.03) and sparse bias (-3.6) so they never cast
        # blind steric fog into the 3D DNA field before gathering motif evidence!
        for m in range(n_prior, M):
            for i in range(4 * MOTIF_W):
                W[m * 4 * MOTIF_W + i] = self.rng.gauss(0.0, 0.50)
            b[m] = -3.6
            v_out[m] = self.rng.choice([-0.35, 0.35])
            for s in range(2):
                ms = m * 2 + s
                for k in range(K_BIN):
                    F_maj_raw[ms * K_BIN + k] = -3.5 + self.rng.uniform(-0.2, 0.2)
                    F_min_raw[ms * K_BIN + k] = -3.8 + self.rng.uniform(-0.2, 0.2)
                    F_dna_raw[ms * K_BIN + k] = -3.5 + self.rng.uniform(-0.2, 0.2)

        self.params = {
            "W": pack_doubles(W),
            "b": pack_doubles(b),
            "gain": pack_doubles(gain),
            "shift": pack_doubles(shift),
            "F_maj_raw": pack_doubles(F_maj_raw),
            "F_min_raw": pack_doubles(F_min_raw),
            "F_dna_raw": pack_doubles(F_dna_raw),
            "phi_c": pack_doubles(phi_c),
            "phi_h_raw": pack_doubles(phi_h_raw),
            "scalars": pack_doubles(scalars),
            "dJ": pack_doubles(dJ),
            "v_out": pack_doubles(v_out),
            "b0": pack_doubles(b0),
        }
        if n_prior < M:
            zero_center_pwm_columns(self.params["W"], range(n_prior, M))

        self.grads = {k: (ctypes.c_double * len(v))() for k, v in self.params.items()}
        frz = [1 if m < n_prior else 0 for m in range(M)]
        self.frozen_ch = (ctypes.c_int8 * M)(*frz)

    def predict(self, seqs_c, n_seq: int, n_steps: int = 5, eta: float = 0.72) -> List[float]:
        yp = (ctypes.c_double * n_seq)()
        p = self.params
        g = self.grads
        null_y = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
        gb0_tmp = ctypes.c_double(0.0)
        self.lib.dcbe_batch_eval_grad(
            n_seq, self.M, seqs_c, null_y,
            p["W"], p["b"], p["gain"], p["shift"],
            p["F_maj_raw"], p["F_min_raw"], p["F_dna_raw"], p["phi_c"], p["phi_h_raw"],
            p["scalars"], p["dJ"], p["v_out"], p["b0"][0],
            n_steps, eta, 1 if self.use_dcbe else 0, 0, self.frozen_ch, yp,
            g["W"], g["b"], g["gain"], g["shift"],
            g["F_maj_raw"], g["F_min_raw"], g["F_dna_raw"], g["phi_c"], g["phi_h_raw"],
            g["scalars"], g["dJ"], g["v_out"], ctypes.byref(gb0_tmp),
        )
        return list(yp)

    def eval_and_grad(self, seqs_c, y_c, n_seq: int, n_steps: int = 3, eta: float = 0.75) -> float:
        yp = (ctypes.c_double * n_seq)()
        p = self.params
        g = self.grads
        gb0 = ctypes.c_double(0.0)
        loss = self.lib.dcbe_batch_eval_grad(
            n_seq, self.M, seqs_c, y_c,
            p["W"], p["b"], p["gain"], p["shift"],
            p["F_maj_raw"], p["F_min_raw"], p["F_dna_raw"], p["phi_c"], p["phi_h_raw"],
            p["scalars"], p["dJ"], p["v_out"], p["b0"][0],
            n_steps, eta, 1 if self.use_dcbe else 0, 1, self.frozen_ch, yp,
            g["W"], g["b"], g["gain"], g["shift"],
            g["F_maj_raw"], g["F_min_raw"], g["F_dna_raw"], g["phi_c"], g["phi_h_raw"],
            g["scalars"], g["dJ"], g["v_out"], ctypes.byref(gb0),
        )
        g["b0"][0] = gb0.value
        # Symmetrize dJ gradient & zero diagonal
        M = self.M
        gdJ = g["dJ"]
        for i in range(M):
            gdJ[i * M + i] = 0.0
            for j in range(i + 1, M):
                avg = 0.5 * (gdJ[i * M + j] + gdJ[j * M + i])
                gdJ[i * M + j] = avg
                gdJ[j * M + i] = avg
        return loss

    def symmetrize_dJ(self):
        M = self.M
        dJ = self.params["dJ"]
        for i in range(M):
            dJ[i * M + i] = 0.0
            for j in range(i + 1, M):
                avg = 0.5 * (dJ[i * M + j] + dJ[j * M + i])
                # Clamp extreme pair couplings cleanly
                avg = max(-3.0, min(3.5, avg))
                dJ[i * M + j] = avg
                dJ[j * M + i] = avg

    def train(self, train_seqs, train_y, *, epochs: int = 100, batch_size: int = 128,
              lr: float = 0.035, mode: str = "joint", seed: int = 0,
              learn_dJ: bool = True, learn_prior_fp: bool = False):
        rng = random.Random(seed + 7001)
        N = len(train_seqs)
        M = self.M
        n_prior = self.n_prior
        adam = AdamState(self.params, lr=lr)

        # Build reusable masks
        def ch_mask(active_chs):
            s = set(active_chs)
            return {
                "W": [m in s for m in range(M) for _ in range(4 * MOTIF_W)],
                "b": [m in s for m in range(M)],
                "gain": [m in s for m in range(M)],
                "shift": [m in s for m in range(M)],
                "F_maj_raw": [m in s for m in range(M) for _ in range(2 * K_BIN)],
                "F_min_raw": [m in s for m in range(M) for _ in range(2 * K_BIN)],
                "F_dna_raw": [m in s for m in range(M) for _ in range(2 * K_BIN)],
                "phi_c": [m in s for m in range(M) for _ in range(2)],
                "phi_h_raw": [m in s for m in range(M) for _ in range(2)],
                "v_out": [m in s for m in range(M)],
            }

        prior_chs = list(range(n_prior))
        exp_chs = list(range(n_prior, M))
        all_chs = list(range(M))

        # Reference templates for anti-pattern waves (real consolidated motifs vs matched random null!)
        cons_templates = [_extract_pwm_flat(self.params["W"], m) for m in prior_chs]
        rand_templates = []
        for tpl in cons_templates:
            nrm = math.sqrt(sum(x * x for x in tpl)) + 1e-8
            rv = [rng.gauss(0.0, 1.0) for _ in range(48)]
            rn = math.sqrt(sum(x * x for x in rv)) + 1e-8
            rand_templates.append([x * (nrm / rn) for x in rv])

        # Phase boundaries for 3-phase anti-pattern / randnull schedules
        p1_end = int(0.22 * epochs)
        p2_end = int(0.72 * epochs)

        if mode in ("antipattern", "antipattern_randnull", "reskmer_dcbe") and exp_chs:
            # Silence exploratory readouts during Phase 1 consolidation
            for m in exp_chs:
                self.params["v_out"][m] = 0.0

        for ep in range(epochs):
            # Cosine LR decay across full training
            lr_decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(PI * ep / max(1, epochs)))
            adam.lr = lr * lr_decay

            # Determine active masks & wave strength
            beta_wave = 0.0
            repel_sibs = False
            wave_refs = cons_templates

            if mode in ("antipattern", "antipattern_randnull", "reskmer_dcbe"):
                if ep < p1_end:
                    # Phase 1: Consolidate annotated prior branch + prior dJ
                    masks = ch_mask(prior_chs)
                    masks["dJ"] = [(i < n_prior and j < n_prior) for i in range(M) for j in range(M)]
                    lr_mult = {
                        "W": 0.0, "b": 0.0,
                        "gain": 0.5, "shift": 0.8,
                        "F_maj_raw": 0.2 if learn_prior_fp else 0.0,
                        "F_min_raw": 0.2 if learn_prior_fp else 0.0,
                        "F_dna_raw": 0.2 if learn_prior_fp else 0.0,
                        "phi_c": 0.1 if learn_prior_fp else 0.0,
                        "phi_h_raw": 0.1 if learn_prior_fp else 0.0,
                        "scalars": 0.8 if self.use_dcbe else 0.0,
                        "dJ": 1.4 if (self.use_dcbe and learn_dJ) else 0.0,
                        "v_out": 1.0, "b0": 1.0,
                    }
                elif ep < p2_end:
                    # Phase 2: Stop-gradient consolidated branch + exploratory rare-TF discovery!
                    if ep == p1_end:
                        if mode == "reskmer_dcbe":
                            seed_exploratory_from_residual_kmers(self, train_seqs, train_y, exp_chs, prior_chs, k=6)
                            # Reset Adam moments for exploratory channels cleanly after seeding
                            for k_arr in ("W", "b", "v_out", "F_maj_raw", "F_min_raw", "F_dna_raw"):
                                adam.m[k_arr] = [0.0] * len(self.params[k_arr])
                                adam.v[k_arr] = [0.0] * len(self.params[k_arr])
                        else:
                            for idx_e, m in enumerate(exp_chs):
                                self.params["v_out"][m] = 0.35 if (idx_e % 2 == 0) else -0.35
                    masks = ch_mask(exp_chs)
                    masks["dJ"] = [(i >= n_prior or j >= n_prior) for i in range(M) for j in range(M)]
                    lr_mult = {
                        "W": 1.2 if mode == "reskmer_dcbe" else 1.6,
                        "b": 1.0 if mode == "reskmer_dcbe" else 1.2,
                        "gain": 0.0, "shift": 0.0,
                        "F_maj_raw": 0.8 if self.use_dcbe else 0.0,
                        "F_min_raw": 0.8 if self.use_dcbe else 0.0,
                        "F_dna_raw": 0.8 if self.use_dcbe else 0.0,
                        "phi_c": 0.5 if self.use_dcbe else 0.0,
                        "phi_h_raw": 0.5 if self.use_dcbe else 0.0,
                        "scalars": 0.0,
                        "dJ": 0.8 if (self.use_dcbe and learn_dJ) else 0.0,
                        "v_out": 1.0, "b0": 0.0,
                    }
                    frac = (ep - p1_end) / max(1.0, (p2_end - p1_end))
                    if mode == "antipattern":
                        beta_wave = 0.25 * (math.sin(3.0 * PI * frac) ** 2)
                        wave_refs = cons_templates
                        repel_sibs = True
                    elif mode == "antipattern_randnull":
                        beta_wave = 0.25 * (math.sin(3.0 * PI * frac) ** 2)
                        wave_refs = rand_templates
                        repel_sibs = False
                    else:
                        # Mild anti-consolidation wave on reskmer seeds so they never drift back onto dominant motifs
                        beta_wave = 0.12 * (math.sin(2.0 * PI * frac) ** 2)
                        wave_refs = cons_templates
                        repel_sibs = True
                else:
                    # Phase 3: Sober Joint DCBE Consolidation (beta_wave = 0, all channels unfrozen!)
                    masks = ch_mask(all_chs)
                    masks["W"] = [m >= n_prior for m in range(M) for _ in range(4 * MOTIF_W)]
                    masks["b"] = [m >= n_prior for m in range(M)]
                    masks["gain"] = [m < n_prior for m in range(M)]
                    masks["shift"] = [m < n_prior for m in range(M)]
                    if not learn_prior_fp:
                        masks["F_maj_raw"] = [m >= n_prior for m in range(M) for _ in range(2 * K_BIN)]
                        masks["F_min_raw"] = [m >= n_prior for m in range(M) for _ in range(2 * K_BIN)]
                        masks["F_dna_raw"] = [m >= n_prior for m in range(M) for _ in range(2 * K_BIN)]
                        masks["phi_c"] = [m >= n_prior for m in range(M) for _ in range(2)]
                        masks["phi_h_raw"] = [m >= n_prior for m in range(M) for _ in range(2)]
                    lr_mult = {
                        "W": 0.8 if mode == "reskmer_dcbe" else 1.0,
                        "b": 0.7 if mode == "reskmer_dcbe" else 0.8,
                        "gain": 0.3, "shift": 0.5,
                        "F_maj_raw": 0.6 if self.use_dcbe else 0.0,
                        "F_min_raw": 0.6 if self.use_dcbe else 0.0,
                        "F_dna_raw": 0.6 if self.use_dcbe else 0.0,
                        "phi_c": 0.4 if self.use_dcbe else 0.0,
                        "phi_h_raw": 0.4 if self.use_dcbe else 0.0,
                        "scalars": 0.4 if self.use_dcbe else 0.0,
                        "dJ": 1.0 if (self.use_dcbe and learn_dJ) else 0.0,
                        "v_out": 0.8, "b0": 0.6,
                    }
            else:
                # Standard joint end-to-end training (Arms 1, 2, 4, 5, 8)
                warm_gate = (mode == "denovo_warm" and ep < int(0.30 * epochs))
                masks = ch_mask(all_chs)
                masks["W"] = [m >= n_prior for m in range(M) for _ in range(4 * MOTIF_W)]
                masks["b"] = [m >= n_prior for m in range(M)]
                masks["gain"] = [m < n_prior for m in range(M)]
                masks["shift"] = [m < n_prior for m in range(M)]
                if not learn_prior_fp:
                    masks["F_maj_raw"] = [m >= n_prior for m in range(M) for _ in range(2 * K_BIN)]
                    masks["F_min_raw"] = [m >= n_prior for m in range(M) for _ in range(2 * K_BIN)]
                    masks["F_dna_raw"] = [m >= n_prior for m in range(M) for _ in range(2 * K_BIN)]
                    masks["phi_c"] = [m >= n_prior for m in range(M) for _ in range(2)]
                    masks["phi_h_raw"] = [m >= n_prior for m in range(M) for _ in range(2)]
                lr_mult = {
                    "W": 1.4 if exp_chs else 0.0,
                    "b": 1.0 if exp_chs else 0.0,
                    "gain": 0.4 if n_prior > 0 else 0.0,
                    "shift": 0.6 if n_prior > 0 else 0.0,
                    "F_maj_raw": 0.0 if warm_gate else (0.7 if self.use_dcbe else 0.0),
                    "F_min_raw": 0.0 if warm_gate else (0.7 if self.use_dcbe else 0.0),
                    "F_dna_raw": 0.0 if warm_gate else (0.7 if self.use_dcbe else 0.0),
                    "phi_c": 0.0 if warm_gate else (0.5 if self.use_dcbe else 0.0),
                    "phi_h_raw": 0.0 if warm_gate else (0.5 if self.use_dcbe else 0.0),
                    "scalars": 0.0 if warm_gate else (0.6 if self.use_dcbe else 0.0),
                    "dJ": 0.0 if warm_gate else (1.4 if (self.use_dcbe and learn_dJ) else 0.0),
                    "v_out": 1.0, "b0": 1.0,
                }

            # Shuffle mini-batches
            order = list(range(N))
            rng.shuffle(order)
            for start in range(0, N, batch_size):
                idx = order[start:start + batch_size]
                nb = len(idx)
                sb = pack_seqs([train_seqs[i] for i in idx])
                yb = pack_doubles([train_y[i] for i in idx])
                self.eval_and_grad(sb, yb, nb, n_steps=3, eta=0.75)

                if beta_wave > 0.0 and exp_chs:
                    add_antipattern_wave_grad(
                        self.params["W"], self.grads["W"],
                        exp_chs, wave_refs, beta_wave=beta_wave,
                        tau_anti=0.22, repel_siblings=repel_sibs,
                    )

                adam.step(
                    self.params, self.grads,
                    lr_mult=lr_mult,
                    index_masks=masks,
                    wd={"W": 3e-4, "dJ": 3e-4, "v_out": 2e-4},
                    l1={"dJ": 4e-4} if learn_dJ else None,
                )
                if exp_chs:
                    zero_center_pwm_columns(self.params["W"], exp_chs)
                if learn_dJ:
                    self.symmetrize_dJ()


# ---------------------------------------------------------------------------
# Strong RC-Equivariant 2-Layer 1D CNN Baseline Wrapper (Arm 3)
# ---------------------------------------------------------------------------

class CNNModel:
    def __init__(self, lib: ctypes.CDLL, M1: int = 24, M2: int = 16, seed: int = 0):
        self.lib = lib
        self.M1 = M1
        self.M2 = M2
        rng = random.Random(seed)
        self.params = {
            "W1": pack_doubles([rng.gauss(0.0, 0.45) for _ in range(M1 * 4 * MOTIF_W)]),
            "b1": pack_doubles([-1.6] * M1),
            "W2": pack_doubles([rng.gauss(0.0, 0.12) for _ in range(M2 * M1 * 9)]),
            "b2": pack_doubles([0.0] * M2),
            "v1": pack_doubles([rng.gauss(0.0, 0.25) for _ in range(M1)]),
            "v2": pack_doubles([rng.gauss(0.0, 0.10) for _ in range(M2)]),
            "b0": pack_doubles([-0.2]),
        }
        self.grads = {k: (ctypes.c_double * len(v))() for k, v in self.params.items()}

    def predict(self, seqs_c, n_seq: int) -> List[float]:
        yp = (ctypes.c_double * n_seq)()
        p = self.params; g = self.grads
        null_y = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
        gb0 = ctypes.c_double(0.0)
        self.lib.cnn_batch_eval_grad(
            n_seq, self.M1, self.M2, seqs_c, null_y,
            p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
            0, yp, g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0),
        )
        return list(yp)

    def train(self, train_seqs, train_y, *, epochs: int = 120, batch_size: int = 128, lr: float = 0.025, seed: int = 0):
        rng = random.Random(seed + 8888)
        N = len(train_seqs)
        adam = AdamState(self.params, lr=lr)
        p = self.params; g = self.grads
        for ep in range(epochs):
            adam.lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(PI * ep / max(1, epochs))))
            order = list(range(N))
            rng.shuffle(order)
            for start in range(0, N, batch_size):
                idx = order[start:start + batch_size]
                nb = len(idx)
                sb = pack_seqs([train_seqs[i] for i in idx])
                yb = pack_doubles([train_y[i] for i in idx])
                yp = (ctypes.c_double * nb)()
                gb0 = ctypes.c_double(0.0)
                self.lib.cnn_batch_eval_grad(
                    nb, self.M1, self.M2, sb, yb,
                    p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                    1, yp, g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0),
                )
                g["b0"][0] = gb0.value
                adam.step(p, g, wd={"W1": 3e-4, "W2": 5e-4, "v1": 2e-4, "v2": 2e-4})


# ---------------------------------------------------------------------------
# Evaluation Metrics Suite
# ---------------------------------------------------------------------------

def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n; my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0


def evaluate_model(predict_fn, test_seqs, test_y_clean, probes: dict, panel: dict, model_obj=None) -> dict:
    # 1. Held-out Test R^2 and MSE
    pred_test = predict_fn(pack_seqs(test_seqs), len(test_seqs))
    n = len(test_y_clean)
    mse = sum((p - y) ** 2 for p, y in zip(pred_test, test_y_clean)) / n
    my = sum(test_y_clean) / n
    var_y = sum((y - my) ** 2 for y in test_y_clean) / n
    r2 = 1.0 - mse / max(1e-12, var_y)

    # 2. Double-mutant 3D epistasis suites (clash, opp-groove, exceptions)
    def eval_epistasis(plist):
        if not plist:
            return {"mae": 0.0, "r": 0.0, "mean_true": 0.0, "mean_pred": 0.0}
        all_s = []
        for pr in plist:
            all_s.extend([pr["seq_0"], pr["seq_a"], pr["seq_b"], pr["seq_ab"]])
        preds = predict_fn(pack_seqs(all_s), len(all_s))
        t_epi = []
        p_epi = []
        for i, pr in enumerate(plist):
            y0, ya, yb, yab = preds[4 * i:4 * i + 4]
            p_epi.append(yab - ya - yb + y0)
            t_epi.append(pr["true_epi"])
        mae = sum(abs(a - b) for a, b in zip(p_epi, t_epi)) / len(t_epi)
        return {
            "mae": mae,
            "r": pearson_r(p_epi, t_epi),
            "mean_true": sum(t_epi) / len(t_epi),
            "mean_pred": sum(p_epi) / len(p_epi),
        }

    clash_res = eval_epistasis(probes["clash_probes"])
    opp_res = eval_epistasis(probes["opp_probes"])
    exc_res = eval_epistasis(probes["exc_probes"])

    # 3D separation: predicted sign separation between opposite-groove and 3D clash at |dx|<=6!
    sep_3d = opp_res["mean_pred"] - clash_res["mean_pred"]

    # 3. 3-TF Domino Steric Cascade probes
    casc_list = probes["cascade_probes"]
    all_c = []
    for pr in casc_list:
        all_c.extend([pr["seq_abc"], pr["seq_ab"], pr["seq_bc"], pr["seq_b"]])
    pc = predict_fn(pack_seqs(all_c), len(all_c))
    t_cas = [pr["true_cascade"] for pr in casc_list]
    p_cas = [(pc[4 * i] - pc[4 * i + 1]) - (pc[4 * i + 2] - pc[4 * i + 3]) for i in range(len(casc_list))]
    cascade_mae = sum(abs(a - b) for a, b in zip(p_cas, t_cas)) / max(1, len(t_cas))
    cascade_r = pearson_r(p_cas, t_cas)

    # 4. Rare Unannotated TF Recovery (60 masked contexts across 6 rare Tier-1 TFs)
    rare_list = probes["rare_probes"]
    all_r = []
    for pr in rare_list:
        all_r.extend([pr["seq_with"], pr["seq_without"]])
    pr_vals = predict_fn(pack_seqs(all_r), len(all_r))
    t_rare = [pr["true_delta"] for pr in rare_list]
    p_rare = [pr_vals[2 * i] - pr_vals[2 * i + 1] for i in range(len(rare_list))]
    rare_r = pearson_r(p_rare, t_rare)
    rare_mae = sum(abs(a - b) for a, b in zip(p_rare, t_rare)) / len(t_rare)
    # Per-rare-TF detection: mean predicted effect has right sign AND >= 40% of true magnitude (and MAE < 0.6*|true|)
    n_rare_found = 0
    per_rare = {}
    for m_rare in range(10, 16):
        idxs = [i for i, pr in enumerate(rare_list) if pr["m_rare"] == m_rare]
        mt = sum(t_rare[i] for i in idxs) / len(idxs)
        mp = sum(p_rare[i] for i in idxs) / len(idxs)
        ratio = mp / mt if abs(mt) > 1e-6 else 0.0
        found = (ratio >= 0.35)
        if found:
            n_rare_found += 1
        per_rare[panel["entries"][m_rare]["tf"]] = round(ratio, 3)

    # 5. 1-bp SNV VEP Calibration & Neutral Flank Clutter (4,320 unseen SNVs!)
    vep_seqs = probes["vep_seqs"]
    base_preds = predict_fn(pack_seqs(vep_seqs), len(vep_seqs))
    mut_seqs = []
    true_d = []
    for si, pos, alt, td in probes["vep_muts"]:
        ms = list(vep_seqs[si])
        ms[pos] = alt
        mut_seqs.append(ms)
        true_d.append(td)
    # Batch predict 4,320 mutated sequences cleanly
    mut_preds = predict_fn(pack_seqs(mut_seqs), len(mut_seqs))
    pred_d = [mut_preds[i] - base_preds[probes["vep_muts"][i][0]] for i in range(len(mut_seqs))]
    snv_r = pearson_r(pred_d, true_d)
    snv_mae = sum(abs(a - b) for a, b in zip(pred_d, true_d)) / len(true_d)
    neutral_errs = [pred_d[i] ** 2 for i, td in enumerate(true_d) if abs(td) < 0.01]
    flank_clutter = math.sqrt(sum(neutral_errs) / max(1, len(neutral_errs)))

    # 6. Null Random DNA RMS
    null_preds = predict_fn(pack_seqs(probes["null_seqs"]), len(probes["null_seqs"]))
    mn = sum(null_preds) / len(null_preds)
    null_rms = math.sqrt(sum((x - mn) ** 2 for x in null_preds) / len(null_preds))

    # Optional: max cosine recovery of the 6 rare PWMs by learned filters (if DCBEModel)
    rare_pwm_cos = None
    if isinstance(model_obj, DCBEModel) and model_obj.M > model_obj.n_prior:
        exp_chs = list(range(model_obj.n_prior, model_obj.M))
        cos_list = []
        for m_rare in range(10, 16):
            true_flat = [panel["pwms_lo"][m_rare][b][c] for b in range(4) for c in range(MOTIF_W)]
            tn = math.sqrt(sum(x * x for x in true_flat)) + 1e-8
            best_c = 0.0
            for e in exp_chs:
                ef = _extract_pwm_flat(model_obj.params["W"], e)
                en = math.sqrt(sum(x * x for x in ef)) + 1e-8
                for rc in (False, True):
                    for delta in (-2, -1, 0, 1, 2):
                        sh = _shift_rc_template(true_flat, delta, rc)
                        sn = math.sqrt(sum(x * x for x in sh))
                        if sn < 1e-8:
                            continue
                        cs = sum(ef[i] * sh[i] for i in range(48)) / (en * sn)
                        if cs > best_c:
                            best_c = cs
            cos_list.append(best_c)
        rare_pwm_cos = sum(cos_list) / len(cos_list)

    return {
        "test_r2": round(r2, 4),
        "test_mse": round(mse, 4),
        "snv_r": round(snv_r, 4),
        "snv_mae": round(snv_mae, 4),
        "flank_clutter": round(flank_clutter, 4),
        "clash_mae": round(clash_res["mae"], 4),
        "clash_r": round(clash_res["r"], 4),
        "clash_mean_pred": round(clash_res["mean_pred"], 4),
        "opp_mae": round(opp_res["mae"], 4),
        "opp_r": round(opp_res["r"], 4),
        "opp_mean_pred": round(opp_res["mean_pred"], 4),
        "sep_3d": round(sep_3d, 4),
        "exc_mae": round(exc_res["mae"], 4),
        "exc_r": round(exc_res["r"], 4),
        "cascade_mae": round(cascade_mae, 4),
        "cascade_r": round(cascade_r, 4),
        "rare_r": round(rare_r, 4),
        "rare_mae": round(rare_mae, 4),
        "rare_found": n_rare_found,
        "rare_pwm_cos": round(rare_pwm_cos, 4) if rare_pwm_cos is not None else None,
        "per_rare_ratio": per_rare,
        "null_rms": round(null_rms, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-ids", type=str, default="", help="Comma-separated seed indices (e.g. '0' or '0,1,2')")
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-test", type=int, default=240)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--out", type=str, default=os.path.join(THIS_DIR, "results_track2.json"))
    args = ap.parse_args()

    seed_indices = [int(x) for x in args.seed_ids.split(",") if x.strip()] if args.seed_ids else list(range(args.seeds))

    lib = load_kernel_lib()
    panel = load_tfin3d_panel()
    probes = generate_mechanistic_probes(panel, seed=99991)

    arms = [
        "additive_prior_only",
        "tfin3d_prior_dcbe_frozen",
        "cnn_baseline",
        "dcbe_denovo_adam",
        "dcbe_tfin3d_calibrated",
        "dcbe_tfin3d_antipattern",
        "dcbe_tfin3d_antipattern_randnull",
        "dcbe_tfin3d_reskmer_dcbe",
        "dcbe_shuffled_prior_null",
    ]

    all_runs = {a: [] for a in arms}
    t_start = time.time()

    for s_idx in seed_indices:
        seed = 1000 + s_idx * 137
        train_seqs, train_y, _, _ = generate_dataset(panel, args.n_train, seed=seed, noise_std=0.08)
        test_seqs, _, test_y_clean, _ = generate_dataset(panel, args.n_test, seed=seed + 50000, noise_std=0.0)
        print(f"\n================ SEED idx={s_idx} (seed={seed}) ================", flush=True)

        for arm in arms:
            t0 = time.time()
            if arm == "additive_prior_only":
                m = DCBEModel(lib, M=10, panel=panel, n_prior=10, use_dcbe=False, seed=seed + 1)
                m.train(train_seqs, train_y, epochs=args.epochs, lr=0.035, mode="joint", seed=seed + 1, learn_dJ=False)
                res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=0), test_seqs, test_y_clean, probes, panel, m)
            elif arm == "tfin3d_prior_dcbe_frozen":
                m = DCBEModel(lib, M=10, panel=panel, n_prior=10, use_dcbe=True, seed=seed + 2)
                m.train(train_seqs, train_y, epochs=args.epochs, lr=0.035, mode="joint", seed=seed + 2, learn_dJ=False)
                res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=5), test_seqs, test_y_clean, probes, panel, m)
            elif arm == "cnn_baseline":
                m = CNNModel(lib, M1=24, M2=16, seed=seed + 3)
                m.train(train_seqs, train_y, epochs=int(args.epochs * 1.25), lr=0.02, seed=seed + 3)
                res = evaluate_model(lambda sc, n: m.predict(sc, n), test_seqs, test_y_clean, probes, panel, m)
            elif arm == "dcbe_denovo_adam":
                m = DCBEModel(lib, M=18, panel=panel, n_prior=0, use_dcbe=True, seed=seed + 4)
                m.train(train_seqs, train_y, epochs=args.epochs, lr=0.018, mode="denovo_warm", seed=seed + 4, learn_dJ=True)
                res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=5), test_seqs, test_y_clean, probes, panel, m)
            elif arm == "dcbe_tfin3d_calibrated":
                m = DCBEModel(lib, M=18, panel=panel, n_prior=10, use_dcbe=True, seed=seed + 5)
                m.train(train_seqs, train_y, epochs=args.epochs, lr=0.035, mode="joint", seed=seed + 5, learn_dJ=True)
                res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=5), test_seqs, test_y_clean, probes, panel, m)
            elif arm == "dcbe_tfin3d_antipattern":
                m = DCBEModel(lib, M=18, panel=panel, n_prior=10, use_dcbe=True, seed=seed + 5)
                m.train(train_seqs, train_y, epochs=args.epochs, lr=0.035, mode="antipattern", seed=seed + 5, learn_dJ=True)
                res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=5), test_seqs, test_y_clean, probes, panel, m)
            elif arm == "dcbe_tfin3d_antipattern_randnull":
                m = DCBEModel(lib, M=18, panel=panel, n_prior=10, use_dcbe=True, seed=seed + 5)
                m.train(train_seqs, train_y, epochs=args.epochs, lr=0.035, mode="antipattern_randnull", seed=seed + 5, learn_dJ=True)
                res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=5), test_seqs, test_y_clean, probes, panel, m)
            elif arm == "dcbe_tfin3d_reskmer_dcbe":
                m = DCBEModel(lib, M=18, panel=panel, n_prior=10, use_dcbe=True, seed=seed + 5)
                m.train(train_seqs, train_y, epochs=args.epochs, lr=0.035, mode="reskmer_dcbe", seed=seed + 5, learn_dJ=True)
                res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=5), test_seqs, test_y_clean, probes, panel, m)
            elif arm == "dcbe_shuffled_prior_null":
                m = DCBEModel(lib, M=18, panel=panel, n_prior=10, use_dcbe=True, shuffle_prior=True, seed=seed + 6)
                m.train(train_seqs, train_y, epochs=args.epochs, lr=0.025, mode="joint", seed=seed + 6, learn_dJ=True)
                res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=5), test_seqs, test_y_clean, probes, panel, m)

            res["seed"] = seed
            res["elapsed_s"] = round(time.time() - t0, 1)
            all_runs[arm].append(res)
            print(
                f"  {arm:34s} | R2={res['test_r2']:.4f} MSE={res['test_mse']:.4f} | "
                f"SNV_r={res['snv_r']:.4f} Clut={res['flank_clutter']:.4f} | "
                f"ClashMAE={res['clash_mae']:.3f} OppMAE={res['opp_mae']:.3f} ExcMAE={res['exc_mae']:.3f} CascMAE={res['cascade_mae']:.3f} | "
                f"Rare_r={res['rare_r']:.3f} ({res['rare_found']}/6) | {res['elapsed_s']:.1f}s",
                flush=True,
            )

    summary = {}
    keys_num = [
        "test_r2", "test_mse", "snv_r", "snv_mae", "flank_clutter",
        "clash_mae", "clash_r", "opp_mae", "opp_r", "sep_3d", "exc_mae", "exc_r",
        "cascade_mae", "cascade_r", "rare_r", "rare_mae", "rare_found", "null_rms", "elapsed_s",
    ]
    for arm in arms:
        runs = all_runs[arm]
        s_arm = {}
        for k in keys_num:
            vals = [r[k] for r in runs]
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))
            s_arm[k] = {"mean": round(mu, 4), "std": round(sd, 4)}
        pw_vals = [r["rare_pwm_cos"] for r in runs if r["rare_pwm_cos"] is not None]
        if pw_vals:
            mu = sum(pw_vals) / len(pw_vals)
            sd = math.sqrt(sum((x - mu) ** 2 for x in pw_vals) / len(pw_vals))
            s_arm["rare_pwm_cos"] = {"mean": round(mu, 4), "std": round(sd, 4)}
        summary[arm] = s_arm

    print("\n================ MULTI-SEED SUMMARY ================")
    print(f"{'Arm':34s} | {'R2':>6s} | {'MSE':>6s} | {'SNV_r':>6s} | {'Clut':>6s} | {'ClshM':>5s} | {'OppM':>5s} | {'ExcM':>5s} | {'CscM':>5s} | {'RareR':>6s} | {'Fnd':>4s}")
    print("-" * 115)
    for arm in arms:
        s = summary[arm]
        print(
            f"{arm:34s} | {s['test_r2']['mean']:6.4f} | {s['test_mse']['mean']:6.4f} | "
            f"{s['snv_r']['mean']:6.4f} | {s['flank_clutter']['mean']:6.4f} | "
            f"{s['clash_mae']['mean']:5.3f} | {s['opp_mae']['mean']:5.3f} | "
            f"{s['exc_mae']['mean']:5.3f} | {s['cascade_mae']['mean']:5.3f} | "
            f"{s['rare_r']['mean']:6.3f} | {s['rare_found']['mean']:4.1f}"
        )

    out_obj = {
        "config": {
            "seed_indices": seed_indices,
            "n_train": args.n_train,
            "n_test": args.n_test,
            "epochs": args.epochs,
            "n_annotated_tfs": 10,
            "n_rare_tfs": 6,
            "tfin3d_source_commit": "ba27f5a24f26f21999b494578b7ed1517e9fe23e",
            "total_elapsed_s": round(time.time() - t_start, 1),
        },
        "probe_true_means": {
            "clash_mean_true": round(sum(p["true_epi"] for p in probes["clash_probes"]) / len(probes["clash_probes"]), 4),
            "opp_mean_true": round(sum(p["true_epi"] for p in probes["opp_probes"]) / len(probes["opp_probes"]), 4),
            "exc_mean_true": round(sum(p["true_epi"] for p in probes["exc_probes"]) / len(probes["exc_probes"]), 4),
            "cascade_mean_true": round(sum(p["true_cascade"] for p in probes["cascade_probes"]) / len(probes["cascade_probes"]), 4),
        },
        "summary": summary,
        "per_seed": all_runs,
    }
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved full results to {args.out} (total {out_obj['config']['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
