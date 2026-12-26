#!/usr/bin/env python3
"""Follow-up Mechanistic Study: Scale-Invariant Flow-Variance Waves & Out-of-Phase Flow Waves.

Directly tests the two open mechanistic hypotheses left by PR #7 (20f1e37):

  H1 (Scale-Invariant Flow-Variance Wave = Deterministic Waved Dropout):
      PR #7 found pulsed unsupervised activation-variance contraction (actvar_wave) gave an
      8.3x-12.1x wormhole escape speedup on high-variance decoys (Regime S1), but broke on
      the variance-inverted counterexample (Regime S2, sigma_core=1.60 > sigma_decoy=0.55)
      because Var(h_k) is scale-dependent on Sigma_X. Meanwhile constant Dropout preserved
      CoreFrac in BOTH regimes (because its exact expectation penalty is scale-invariant
      path-contribution energy sum_k W2[k]^2 * E[h_k^2]), but crippled ModAdd-23 (no sober
      phase + mask variance).
      Test: Does pulsed scale-invariant centered flow-variance contraction
          R_flowvar(t) = (beta(t)/2) * sum_k w2_msq[k] * Var_i(h[i,k])
      (and pulsed stochastic dropout_wave) preserve the wormhole speedup in S1, SURVIVE the
      variance-inverted counterexample S2, AND crush memorizing cancellations in the
      equal-variance hard trap S3 (sigma_core == sigma_decoy == 1.0, 36 decoys)?

  H2 (Phase-Flipped & Encoder-Biased Out-of-Phase Flow Waves on ModAdd-23):
      PR #7's out_of_phase_flow_wave won #1 on ModAdd-23 From-Init (0.7085, 2/5 grokked vs
      0.5585 plain_adamw), yet underperformed plain_adamw on Escape (0.6264 vs 0.7179).
      Audit of build_arm_schedule revealed it started DECODER-FAST (lre=0.25, lrd=2.50 at t=0)
      with symmetric mean ratio 1:1.
      Test: At EXACT matched mean LR and exact matched cumulative WD per layer, compare
      oop_wave_dec_first vs oop_wave_enc_first (phase-flipped by pi/2) vs enc_fast_oop_wave
      vs enc_fast_oop_flowvar on both ModAdd-23 From-Init and ModAdd-23 Escape.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import time
from typing import Dict, List, Sequence

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi

ARMS = [
    "plain_adamw",
    "dropout_03",
    "dropout_wave",
    "actvar_wave_only",
    "flowvar_wave_only",
    "enc_fast_static",
    "oop_wave_dec_first",
    "oop_wave_enc_first",
    "enc_fast_oop_wave",
    "enc_fast_oop_flowvar",
]


def ensure_compiled() -> str:
    c_src = os.path.join(THIS_DIR, "flowvar_kernel.c")
    so_path = os.path.join(THIS_DIR, "libflowvar.so")
    if (not os.path.exists(so_path)) or (os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", c_src, "-lm", "-o", so_path])
    return so_path


def load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(os.path.join(THIS_DIR, "libflowvar.so"))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    lib.modadd_flowvar_fb.restype = ctypes.c_double
    lib.modadd_flowvar_fb.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_i32p, c_i32p,
        c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_uint64, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.seqtrap_flowvar_fb.restype = ctypes.c_double
    lib.seqtrap_flowvar_fb.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp,
        c_dp, c_dp, c_dp, ctypes.c_double,
        ctypes.c_double, ctypes.c_uint64, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.adamw_step.restype = None
    lib.adamw_step.argtypes = [
        ctypes.c_int, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int,
    ]
    return lib


def to_d(vals: Sequence[float]):
    return (ctypes.c_double * len(vals))(*vals)


def to_i32(vals: Sequence[int]):
    return (ctypes.c_int32 * len(vals))(*vals)


def verify_gradients():
    """Verify analytical gradients of both kernels against central finite differences (< 1e-7)."""
    lib = load_lib()
    rng = random.Random(42)
    eps = 1e-6

    # 1. SeqTrap flowvar + actvar check
    N, Din, H = 12, 6, 5
    X = to_d([rng.gauss(0.0, 1.0) for _ in range(N * Din)])
    Y = to_d([rng.gauss(0.0, 1.0) for _ in range(N)])
    W1 = to_d([rng.gauss(0.0, 0.5) for _ in range(H * Din)])
    b1 = to_d([rng.gauss(0.0, 0.2) for _ in range(H)])
    W2 = to_d([rng.gauss(0.0, 0.5) for _ in range(H)])
    b2 = 0.15
    gW1 = (ctypes.c_double * (H * Din))()
    gb1 = (ctypes.c_double * H)()
    gW2 = (ctypes.c_double * H)()
    gb2 = ctypes.c_double(0.0)
    mse = ctypes.c_double(0.0)

    def eval_seq(compute_grad=0):
        return lib.seqtrap_flowvar_fb(
            N, Din, H, X, Y, W1, b1, W2, b2, 0.0, 1, 0.7, 0.9, compute_grad,
            ctypes.byref(mse), gW1, gb1, gW2, ctypes.byref(gb2)
        )

    eval_seq(1)
    max_err_seq = 0.0
    for arr, garr in [(W1, gW1), (b1, gb1), (W2, gW2)]:
        for idx in range(len(arr)):
            orig = arr[idx]
            arr[idx] = orig + eps
            lp = eval_seq(0)
            arr[idx] = orig - eps
            lm = eval_seq(0)
            arr[idx] = orig
            fd = (lp - lm) / (2 * eps)
            rel = abs(fd - garr[idx]) / max(1.0, abs(fd), abs(garr[idx]))
            max_err_seq = max(max_err_seq, rel)

    # 2. ModAdd flowvar + actvar check
    N2, p, D, H2 = 10, 5, 4, 6
    ai = to_i32([rng.randrange(p) for _ in range(N2)])
    bi = to_i32([rng.randrange(p) for _ in range(N2)])
    yi = to_i32([(ai[i] + bi[i]) % p for i in range(N2)])
    E = to_d([rng.gauss(0.0, 0.5) for _ in range(p * D)])
    W1m = to_d([rng.gauss(0.0, 0.5) for _ in range(H2 * 2 * D)])
    b1m = to_d([rng.gauss(0.0, 0.2) for _ in range(H2)])
    W2m = to_d([rng.gauss(0.0, 0.5) for _ in range(p * H2)])
    b2m = to_d([rng.gauss(0.0, 0.2) for _ in range(p)])
    gE = (ctypes.c_double * (p * D))()
    gW1m = (ctypes.c_double * (H2 * 2 * D))()
    gb1m = (ctypes.c_double * H2)()
    gW2m = (ctypes.c_double * (p * H2))()
    gb2m = (ctypes.c_double * p)()
    acc = ctypes.c_double(0.0)

    def eval_mod(compute_grad=0):
        return lib.modadd_flowvar_fb(
            N2, p, D, H2, ai, bi, yi, E, W1m, b1m, W2m, b2m,
            0.0, 1, 0.6, 0.8, compute_grad,
            ctypes.byref(acc), gE, gW1m, gb1m, gW2m, gb2m
        )

    eval_mod(1)
    max_err_mod = 0.0
    for arr, garr in [(E, gE), (W1m, gW1m), (b1m, gb1m), (W2m, gW2m), (b2m, gb2m)]:
        for idx in range(len(arr)):
            orig = arr[idx]
            arr[idx] = orig + eps
            lp = eval_mod(0)
            arr[idx] = orig - eps
            lm = eval_mod(0)
            arr[idx] = orig
            fd = (lp - lm) / (2 * eps)
            rel = abs(fd - garr[idx]) / max(1.0, abs(fd), abs(garr[idx]))
            max_err_mod = max(max_err_mod, rel)

    print(f"[GradCheck] SeqTrap max rel err = {max_err_seq:.3e}, ModAdd max rel err = {max_err_mod:.3e}")
    assert max_err_seq < 1e-7 and max_err_mod < 1e-7, "Gradient check failed!"


def build_schedule(arm: str, steps: int, base_lr: float, base_wd: float,
                   actvar_peak: float, flowvar_peak: float) -> List[dict]:
    """Exact confound-controlled schedules:
       - mean(0.5 * (lr_enc + lr_dec)) == base_lr (within 1e-9)
       - mean(lr_enc * wd_enc) == base_lr * base_wd AND mean(lr_dec * wd_dec) == base_lr * base_wd
    """
    raw_lre, raw_lrd = [], []
    p_drops, b_act, b_flow = [], [], []

    for step in range(steps):
        frac = step / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        c2 = math.cos(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0

        lre = 1.0; lrd = 1.0
        pd = 0.0; ba = 0.0; bf = 0.0

        if arm == "plain_adamw":
            pass
        elif arm == "dropout_03":
            pd = 0.30
        elif arm == "dropout_wave":
            # Pulsed dropout peaking at 0.50 during wave crests, 0.0 during sober phase
            pd = min(0.55, 0.55 * env * s2) if not sober else 0.0
        elif arm == "actvar_wave_only":
            ba = actvar_peak * env * s2
        elif arm == "flowvar_wave_only":
            bf = flowvar_peak * env * s2
        elif arm == "enc_fast_static":
            lre = 1.65; lrd = 0.35
        elif arm == "oop_wave_dec_first":
            if not sober:
                lre = 0.25 + 2.25 * s2
                lrd = 0.25 + 2.25 * c2
            else:
                lre = 0.70; lrd = 0.70
        elif arm == "oop_wave_enc_first":
            if not sober:
                lre = 0.25 + 2.25 * c2
                lrd = 0.25 + 2.25 * s2
            else:
                lre = 0.70; lrd = 0.70
        elif arm == "enc_fast_oop_wave":
            if not sober:
                lre = 0.50 + 2.60 * c2
                lrd = 0.08 + 0.82 * s2
            else:
                lre = 1.15; lrd = 0.55
        elif arm == "enc_fast_oop_flowvar":
            if not sober:
                lre = 0.50 + 2.60 * c2
                lrd = 0.08 + 0.82 * s2
                bf = flowvar_peak * env * c2
            else:
                lre = 1.15; lrd = 0.55
        else:
            raise ValueError(arm)

        raw_lre.append(lre); raw_lrd.append(lrd)
        p_drops.append(pd); b_act.append(ba); b_flow.append(bf)

    # Normalize exact mean LR = base_lr and exact per-layer cumulative WD = steps * base_lr * base_wd
    if arm in ("oop_wave_dec_first", "oop_wave_enc_first"):
        me = sum(raw_lre) / steps
        md = sum(raw_lrd) / steps
        raw_lre = [x / me for x in raw_lre]
        raw_lrd = [x / md for x in raw_lrd]
        raw_wde = [1.0] * steps
        raw_wdd = [1.0] * steps
    elif arm in ("enc_fast_static", "enc_fast_oop_wave", "enc_fast_oop_flowvar"):
        # Normalize combined mean(0.5*(lre+lrd)) = 1.0, and rescale per-layer wd so cumulative WD matches exactly
        m_avg = sum(0.5 * (raw_lre[i] + raw_lrd[i]) for i in range(steps)) / steps
        raw_lre = [x / m_avg for x in raw_lre]
        raw_lrd = [x / m_avg for x in raw_lrd]
        me = sum(raw_lre) / steps
        md = sum(raw_lrd) / steps
        raw_wde = [1.0 / me] * steps
        raw_wdd = [1.0 / md] * steps
    else:
        raw_wde = [1.0] * steps
        raw_wdd = [1.0] * steps

    # Assert exact confound control!
    mean_lr_joint = sum(0.5 * (raw_lre[i] + raw_lrd[i]) for i in range(steps)) / steps
    mean_wde_eff = sum(raw_lre[i] * raw_wde[i] for i in range(steps)) / steps
    mean_wdd_eff = sum(raw_lrd[i] * raw_wdd[i] for i in range(steps)) / steps
    assert abs(mean_lr_joint - 1.0) < 1e-9, f"{arm}: mean_lr={mean_lr_joint}"
    assert abs(mean_wde_eff - 1.0) < 1e-9, f"{arm}: mean_wde_eff={mean_wde_eff}"
    assert abs(mean_wdd_eff - 1.0) < 1e-9, f"{arm}: mean_wdd_eff={mean_wdd_eff}"

    return [
        {
            "lr_enc": base_lr * raw_lre[i],
            "lr_dec": base_lr * raw_lrd[i],
            "wd_enc": base_wd * raw_wde[i],
            "wd_dec": base_wd * raw_wdd[i],
            "p_drop": p_drops[i],
            "beta_actvar": b_act[i],
            "beta_flowvar": b_flow[i],
        }
        for i in range(steps)
    ]


# ---------------------------------------------------------------------------
# Data generators & pre-memorized trap checkpoints
# ---------------------------------------------------------------------------

def make_seqtrap_regime(Din: int, n_tr: int, n_te: int, seed: int,
                        core_scale: float, decoy_scale: float, corr_strength: float = 0.35) -> dict:
    rng = random.Random(seed)
    def gen(n: int, noise_std: float):
        X = []; Y = []
        for _ in range(n):
            core_bin = [rng.choice([-1.0, 1.0]) for _ in range(4)]
            y = 1.2 * core_bin[0] * core_bin[1] + 1.0 * core_bin[2] * core_bin[3] + 0.6 * core_bin[0] * core_bin[2]
            y_obs = y + (rng.gauss(0.0, noise_std) if noise_std > 0.0 else 0.0)
            core_x = [c * core_scale for c in core_bin]
            flanks = []
            for j in range(Din - 4):
                if j < 4:
                    flanks.append(corr_strength * core_bin[j] * decoy_scale + rng.gauss(0.0, decoy_scale))
                else:
                    flanks.append(rng.gauss(0.0, decoy_scale))
            X.extend(core_x + flanks)
            Y.append(y_obs)
        return X, Y
    tr_X, tr_Y = gen(n_tr, 0.05)
    te_X, te_Y = gen(n_te, 0.0)
    mu_tr = sum(tr_Y) / n_tr; var_tr = sum((y - mu_tr) ** 2 for y in tr_Y) / n_tr
    mu_te = sum(te_Y) / n_te; var_te = sum((y - mu_te) ** 2 for y in te_Y) / n_te
    return {
        "n_tr": n_tr, "tr_X": tr_X, "tr_Y": tr_Y, "var_tr": var_tr,
        "n_te": n_te, "te_X": te_X, "te_Y": te_Y, "var_te": var_te,
    }


def init_seqtrap(Din: int, H: int, seed: int) -> dict:
    rng = random.Random(seed)
    sW1 = math.sqrt(2.0 / Din); sW2 = 1.0 / math.sqrt(H)
    return {
        "W1": [rng.gauss(0.0, sW1) for _ in range(H * Din)],
        "b1": [0.0] * H,
        "W2": [rng.gauss(0.0, sW2) for _ in range(H)],
        "b2": [0.0],
    }


def make_memorized_seqtrap(lib, init_lists: dict, data_d: dict, Din: int, H: int, pre_steps: int = 300):
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_X, tr_Y = to_d(data_d["tr_X"]), to_d(data_d["tr_Y"])
    te_X, te_Y = to_d(data_d["te_X"]), to_d(data_d["te_Y"])
    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0); gb2 = ctypes.c_double(0.0)
    for t in range(1, pre_steps + 1):
        lib.seqtrap_flowvar_fb(
            data_d["n_tr"], Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
            0.0, 1, 0.0, 0.0, 1, ctypes.byref(mse_tr), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
        )
        g["b2"][0] = gb2.value
        for k in w:
            wd_k = 0.01 if k not in ("b1", "b2") else 0.0
            lib.adamw_step(len(w[k]), w[k], g[k], m[k], v[k], 3e-3, wd_k, 0.9, 0.98, 1e-8, t)
    lib.seqtrap_flowvar_fb(
        data_d["n_te"], Din, H, te_X, te_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
        0.0, 1, 0.0, 0.0, 0, ctypes.byref(mse_te), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
    )
    return {k: list(w[k]) for k in w}, 1.0 - mse_tr.value / data_d["var_tr"], 1.0 - mse_te.value / data_d["var_te"]


def make_modadd_split(p: int, train_frac: float, seed: int) -> dict:
    rng = random.Random(seed)
    pairs = [(a, b, (a + b) % p) for a in range(p) for b in range(p)]
    rng.shuffle(pairs)
    n_tr = int(round(len(pairs) * train_frac))
    tr = pairs[:n_tr]; te = pairs[n_tr:]
    return {
        "n_tr": n_tr, "tr_a": [x[0] for x in tr], "tr_b": [x[1] for x in tr], "tr_y": [x[2] for x in tr],
        "n_te": len(te), "te_a": [x[0] for x in te], "te_b": [x[1] for x in te], "te_y": [x[2] for x in te],
    }


def init_modadd(p: int, D: int, H: int, seed: int) -> dict:
    rng = random.Random(seed)
    sE = 1.0 / math.sqrt(D); sW1 = math.sqrt(2.0 / (2 * D)); sW2 = 1.0 / math.sqrt(H)
    return {
        "E": [rng.gauss(0.0, sE) for _ in range(p * D)],
        "W1": [rng.gauss(0.0, sW1) for _ in range(H * 2 * D)],
        "b1": [0.0] * H,
        "W2": [rng.gauss(0.0, sW2) for _ in range(p * H)],
        "b2": [0.0] * p,
    }


def make_memorized_modadd(lib, init_lists: dict, split_d: dict, p: int, D: int, H: int, pre_steps: int = 350):
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_a, tr_b, tr_y = to_i32(split_d["tr_a"]), to_i32(split_d["tr_b"]), to_i32(split_d["tr_y"])
    te_a, te_b, te_y = to_i32(split_d["te_a"]), to_i32(split_d["te_b"]), to_i32(split_d["te_y"])
    acc_tr = ctypes.c_double(0.0); acc_te = ctypes.c_double(0.0)
    for t in range(1, pre_steps + 1):
        lib.modadd_flowvar_fb(
            split_d["n_tr"], p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            0.0, 1, 0.0, 0.0, 1, ctypes.byref(acc_tr), g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
        )
        for k in w:
            wd_k = 0.01 if k not in ("b1", "b2") else 0.0
            lib.adamw_step(len(w[k]), w[k], g[k], m[k], v[k], 4e-3, wd_k, 0.9, 0.98, 1e-8, t)
    lib.modadd_flowvar_fb(
        split_d["n_te"], p, D, H, te_a, te_b, te_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
        0.0, 1, 0.0, 0.0, 0, ctypes.byref(acc_te), g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
    )
    return {k: list(w[k]) for k in w}, acc_tr.value, acc_te.value


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

def worker_seqtrap(task):
    arm, regime, init_lists, data_d, Din, H, steps, base_lr, base_wd, seed = task
    lib = load_lib()
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_X, tr_Y = to_d(data_d["tr_X"]), to_d(data_d["tr_Y"])
    te_X, te_Y = to_d(data_d["te_X"]), to_d(data_d["te_Y"])
    n_tr, n_te = data_d["n_tr"], data_d["n_te"]
    var_tr, var_te = data_d["var_tr"], data_d["var_te"]

    # actvar_peak=1.1 matches PR #7 (20f1e37); flowvar_peak=0.85 has mean ~0.35 (near p=0.30 dropout equiv ~0.43)
    sched = build_schedule(arm, steps, base_lr, base_wd, actvar_peak=1.1, flowvar_peak=0.85)
    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0); gb2 = ctypes.c_double(0.0)
    best_r2 = -99.0; t_85 = None; final_tr = 0.0; final_te = 0.0

    for t in range(1, steps + 1):
        c = sched[t - 1]
        lib.seqtrap_flowvar_fb(
            n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
            c["p_drop"], (seed + 1) * 100003 + t * 17,
            c["beta_actvar"], c["beta_flowvar"], 1,
            ctypes.byref(mse_tr), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
        )
        g["b2"][0] = gb2.value
        for k in ("W1", "b1"):
            lib.adamw_step(len(w[k]), w[k], g[k], m[k], v[k],
                           c["lr_enc"], c["wd_enc"] if k == "W1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            lib.adamw_step(len(w[k]), w[k], g[k], m[k], v[k],
                           c["lr_dec"], c["wd_dec"] if k == "W2" else 0.0, 0.9, 0.98, 1e-8, t)

        if t % 40 == 0 or t == steps:
            lib.seqtrap_flowvar_fb(
                n_te, Din, H, te_X, te_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                0.0, 1, 0.0, 0.0, 0, ctypes.byref(mse_te), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
            )
            r2_te = 1.0 - mse_te.value / var_te
            if r2_te > best_r2:
                best_r2 = r2_te
            if t_85 is None and r2_te >= 0.85:
                t_85 = t
            if t == steps:
                lib.seqtrap_flowvar_fb(
                    n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                    0.0, 1, 0.0, 0.0, 0, ctypes.byref(mse_tr), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
                )
                final_tr = 1.0 - mse_tr.value / var_tr
                final_te = r2_te

    w1_list = list(w["W1"])
    core_sq = sum(w1_list[k * Din + d] ** 2 for k in range(H) for d in range(4))
    tot_sq = sum(x * x for x in w1_list) + 1e-12
    return ("seq", regime, arm, seed, {
        "final_train_r2": round(final_tr, 4),
        "final_test_r2": round(final_te, 4),
        "best_test_r2": round(best_r2, 4),
        "abs_85": 1 if best_r2 >= 0.85 else 0,
        "t_85": t_85 if t_85 is not None else steps,
        "core_weight_frac": round(core_sq / tot_sq, 4),
    })


def worker_modadd(task):
    arm, suite, init_lists, split_d, p, D, H, steps, base_lr, base_wd, seed = task
    lib = load_lib()
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_a, tr_b, tr_y = to_i32(split_d["tr_a"]), to_i32(split_d["tr_b"]), to_i32(split_d["tr_y"])
    te_a, te_b, te_y = to_i32(split_d["te_a"]), to_i32(split_d["te_b"]), to_i32(split_d["te_y"])
    n_tr, n_te = split_d["n_tr"], split_d["n_te"]

    sched = build_schedule(arm, steps, base_lr, base_wd, actvar_peak=0.40, flowvar_peak=0.80)
    acc_tr = ctypes.c_double(0.0); acc_te = ctypes.c_double(0.0)
    best_te = 0.0; t_grok = None; final_tr = 0.0; final_te = 0.0

    for t in range(1, steps + 1):
        c = sched[t - 1]
        lib.modadd_flowvar_fb(
            n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            c["p_drop"], (seed + 1) * 100003 + t * 17,
            c["beta_actvar"], c["beta_flowvar"], 1,
            ctypes.byref(acc_tr), g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
        )
        for k in ("E", "W1", "b1"):
            lib.adamw_step(len(w[k]), w[k], g[k], m[k], v[k],
                           c["lr_enc"], c["wd_enc"] if k != "b1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            lib.adamw_step(len(w[k]), w[k], g[k], m[k], v[k],
                           c["lr_dec"], c["wd_dec"] if k != "b2" else 0.0, 0.9, 0.98, 1e-8, t)

        if t % 60 == 0 or t == steps:
            lib.modadd_flowvar_fb(
                n_te, p, D, H, te_a, te_b, te_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                0.0, 1, 0.0, 0.0, 0, ctypes.byref(acc_te), g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
            )
            if acc_te.value > best_te:
                best_te = acc_te.value
            if t_grok is None and acc_te.value >= 0.90:
                t_grok = t
            if t == steps:
                lib.modadd_flowvar_fb(
                    n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                    0.0, 1, 0.0, 0.0, 0, ctypes.byref(acc_tr), g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
                )
                final_tr = acc_tr.value
                final_te = acc_te.value

    w_norm = math.sqrt(sum(sum(x * x for x in w[k]) for k in ("E", "W1", "W2")))
    return ("mod", suite, arm, seed, {
        "final_train_acc": round(final_tr, 4),
        "final_test_acc": round(final_te, 4),
        "best_test_acc": round(best_te, 4),
        "grokked_90": 1 if best_te >= 0.90 else 0,
        "t_grok_90": t_grok if t_grok is not None else steps,
        "w_norm": round(w_norm, 2),
    })


def agg(rows: List[dict], key: str) -> tuple[float, float]:
    vals = [r[key] for r in rows]
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / max(1, len(vals) - 1)) if len(vals) > 1 else 0.0
    return mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "flowvar_phase_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    ensure_compiled()
    verify_gradients()
    lib = load_lib()

    seq_tasks = []
    mod_tasks = []
    trap_info = {}

    seq_regimes = [
        ("S1_high_var_decoys_escape", 24, 200, 1.0, 1.25, 0.35, 300),
        ("S2_high_var_core_counterex", 24, 200, 1.60, 0.55, 0.35, 300),
        ("S3_equal_var_hard_escape", 40, 180, 1.0, 1.0, 0.35, 350),
    ]
    for rname, Din, n_tr, cs, ds, corr, pre_steps in seq_regimes:
        tr_stats = []
        for s in range(args.seeds):
            data_d = make_seqtrap_regime(Din, n_tr, 400, 3000 + s, cs, ds, corr)
            init_l = init_seqtrap(Din, 64, 4000 + s)
            trap_l, tr_r2, te_r2 = make_memorized_seqtrap(lib, init_l, data_d, Din, 64, pre_steps=pre_steps)
            tr_stats.append((round(tr_r2, 4), round(te_r2, 4)))
            for arm in ARMS:
                seq_tasks.append((arm, rname, trap_l, data_d, Din, 64, 2600, 3e-3, 0.45, s))
        trap_info[rname] = tr_stats
        print(f"[Trap {rname}] (tr_R2, te_R2) = {tr_stats}")

    p, D, H = 23, 12, 64
    mod_tr_stats = []
    for s in range(args.seeds):
        sp = make_modadd_split(p, 0.60, 1000 + s)
        init_l = init_modadd(p, D, H, 2000 + s)
        trap_l, tr_a, te_a = make_memorized_modadd(lib, init_l, sp, p, D, H, pre_steps=350)
        mod_tr_stats.append((round(tr_a, 4), round(te_a, 4)))
        for arm in ARMS:
            mod_tasks.append((arm, "M1_modadd_from_init", init_l, sp, p, D, H, 3600, 4e-3, 2.0, s))
            mod_tasks.append((arm, "M2_modadd_escape", trap_l, sp, p, D, H, 3600, 4e-3, 2.0, s))
    trap_info["M2_modadd_escape"] = mod_tr_stats
    print(f"[Trap M2_modadd_escape] (tr_acc, te_acc) = {mod_tr_stats}")

    print(f"Launching {len(seq_tasks)} SeqTrap runs + {len(mod_tasks)} ModAdd runs with jobs={args.jobs}...")
    with mp.Pool(processes=args.jobs) as pool:
        seq_res = pool.map(worker_seqtrap, seq_tasks)
        mod_res = pool.map(worker_modadd, mod_tasks)

    out = {"trap_info": trap_info, "seq": {}, "mod": {}}
    for _, reg, arm, seed, rec in seq_res:
        out["seq"].setdefault(reg, {}).setdefault(arm, []).append({"seed": seed, **rec})
    for _, suite, arm, seed, rec in mod_res:
        out["mod"].setdefault(suite, {}).setdefault(arm, []).append({"seed": seed, **rec})

    for rname, _, _, _, _, _, _ in seq_regimes:
        print(f"\n=== {rname} ===")
        print(f"{'Arm':<24} {'TestR2':>16} {'BestR2':>8} {'Abs85':>6} {'t_85':>6} {'CoreFrac':>9}")
        for arm in ARMS:
            rows = out["seq"][rname][arm]
            m_te, s_te = agg(rows, "final_test_r2")
            m_be, _ = agg(rows, "best_test_r2")
            a85 = sum(r["abs_85"] for r in rows)
            mt, _ = agg(rows, "t_85")
            mc, _ = agg(rows, "core_weight_frac")
            print(f"{arm:<24} {m_te:+.4f} +/- {s_te:.3f} {m_be:+.4f} {a85:>3}/{len(rows)} {mt:6.0f} {mc:9.4f}")

    for suite in ("M1_modadd_from_init", "M2_modadd_escape"):
        print(f"\n=== {suite} ===")
        print(f"{'Arm':<24} {'TestAcc':>16} {'BestAcc':>8} {'Grok90':>6} {'t_grok':>6} {'Wnorm':>7}")
        for arm in ARMS:
            rows = out["mod"][suite][arm]
            m_te, s_te = agg(rows, "final_test_acc")
            m_be, _ = agg(rows, "best_test_acc")
            g90 = sum(r["grokked_90"] for r in rows)
            mt, _ = agg(rows, "t_grok_90")
            mw, _ = agg(rows, "w_norm")
            print(f"{arm:<24} {m_te:.4f} +/- {s_te:.3f} {m_be:.4f} {g90:>3}/{len(rows)} {mt:6.0f} {mw:7.1f}")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
