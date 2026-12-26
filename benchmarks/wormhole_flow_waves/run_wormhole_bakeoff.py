#!/usr/bin/env python3
"""Track-1 Wormhole & Flow-Rate Wave Bakeoff (11 Arms, Exact Matched Mean LR & WD, 4-Core Parallel).

Strictly controls the average learning rate confound: every wave arm is normalized so
its exact time-averaged step size mean(lr_t) == 1.000 * base_lr AND its exact cumulative
weight decay sum(wd_eff_t) == total_steps * base_lr * base_wd (except Shrink-and-Perturb
and Grokfast which follow their published definitions).

Arms:
  1. plain_adamw              (constant base_lr, constant base_wd)
  2. dropout_03               (Bernoulli Dropout p=0.30, constant base_lr/base_wd)
  3. shrink_perturb_null      (Ash & Adams 2020 periodic Shrink-and-Perturb forgetting null)
  4. grokfast_ema             (Lee et al. 2024 slow-gradient EMA amplification)
  5. constant_push_pull       (constant simultaneous Pull correlation + Push anti-correlation)
  6. scalar_catapult_lr_wave  (exact mean-matched cyclic lr(t) wave 0.15x..2.8x, fixed wd_eff)
  7. sleep_wd_wave            (constant base_lr, exact mean-matched cyclic forgetting wave wd(t))
  8. enc_fast_static_ratio    (Phys. Rev. E 2025 static encoder-fast / decoder-slow, mean=1.0x)
  9. out_of_phase_flow_wave   (out-of-phase lr_enc(t) vs lr_dec(t) waves, both exact mean=1.0x)
 10. push_pull_flow_wave      (Arm 9 + pulsed Push-Pull flow during encoder crests -> sober cooling)
 11. push_pull_rand_null      (EXACT matched null: Arm 10 with randomly permuted pull labels)

Two complementary Track-1 memorization-to-abstraction testbeds (each tested BOTH from-init
AND escaping from an IDENTICAL pre-memorized trap checkpoint):
  - Testbed A (ModAdd-29): (a + b) mod 29 at 45% train (378 train / 463 test pairs), D=24, H=64.
  - Testbed B (SeqTrap-24): 4-feature nonlinear epistasis embedded in 20 high-variance
    correlated decoy flanks (N_train=200, N_test=400), Din=24, H=64.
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
    "shrink_perturb_null",
    "grokfast_ema",
    "constant_push_pull",
    "scalar_catapult_lr_wave",
    "sleep_wd_wave",
    "enc_fast_static_ratio",
    "out_of_phase_flow_wave",
    "anti_corr_push_only_wave",
    "push_pull_flow_wave",
    "push_pull_rand_null",
]


def ensure_compiled():
    c_src = os.path.join(THIS_DIR, "wormhole_kernel.c")
    so_path = os.path.join(THIS_DIR, "libwormhole.so")
    if (not os.path.exists(so_path)) or (os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", c_src, "-lm", "-o", so_path])
    return so_path


def load_lib() -> ctypes.CDLL:
    so_path = os.path.join(THIS_DIR, "libwormhole.so")
    lib = ctypes.CDLL(so_path)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    lib.modadd_forward_backward.restype = ctypes.c_double
    lib.modadd_forward_backward.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_i32p, c_i32p, c_i32p,
        c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_uint64, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.seqtrap_forward_backward.restype = ctypes.c_double
    lib.seqtrap_forward_backward.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, c_i32p, ctypes.c_int,
        c_dp, c_dp, c_dp, ctypes.c_double,
        ctypes.c_double, ctypes.c_uint64, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.adamw_grokfast_step.restype = None
    lib.adamw_grokfast_step.argtypes = [
        ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ]
    return lib


def to_d(vals: Sequence[float]):
    return (ctypes.c_double * len(vals))(*vals)


def to_i32(vals: Sequence[int]):
    return (ctypes.c_int32 * len(vals))(*vals)


def clone_d(arr) -> ctypes.Array:
    out = (ctypes.c_double * len(arr))()
    ctypes.memmove(out, arr, ctypes.sizeof(arr))
    return out


# ---------------------------------------------------------------------------
# Precomputed Exact Mean-Matched Schedules (Zero Average-LR / Cumulative-WD Confound!)
# ---------------------------------------------------------------------------

def build_arm_schedule(arm: str, total_steps: int, base_lr: float, base_wd: float,
                       pull_scale: float, push_scale: float) -> List[dict]:
    """Precompute exact per-step schedules normalized so mean(lr_t) == base_lr and
    mean(lr_t * wd_t) == base_lr * base_wd (exact confound control!)."""
    raw_lre = []
    raw_lrd = []
    raw_wde = []
    raw_wdd = []
    p_drops = []
    bpulls = []
    bpushes = []
    gfa = 0.0
    gfl = 0.0
    use_rand = (arm == "push_pull_rand_null")
    sp_steps = set()

    for step in range(total_steps):
        frac = step / max(1.0, float(total_steps - 1))
        sober = frac >= 0.80
        w_phase = (frac / 0.80) * 6.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        c2 = math.cos(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.80) ** 2) if not sober else 0.0

        lre = 1.0; lrd = 1.0; wde = 1.0; wdd = 1.0
        pd = 0.0; bpu = 0.0; bps = 0.0

        if arm == "plain_adamw":
            pass
        elif arm == "dropout_03":
            pd = 0.30
        elif arm == "shrink_perturb_null":
            if (not sober) and step > 0 and (step % max(1, total_steps // 6) == 0):
                sp_steps.add(step)
        elif arm == "grokfast_ema":
            gfa = 0.98; gfl = 2.0
        elif arm == "constant_push_pull":
            bpu = pull_scale; bps = push_scale
        elif arm == "scalar_catapult_lr_wave":
            # Sharp cyclic catapult wave (high crests up to ~3.0x, low troughs ~0.2x),
            # with wd_eff held constant per step (wde = 1 / lre after normalization!)
            val = (0.20 + 2.80 * env * (s2 ** 2)) if not sober else 0.50
            lre = val; lrd = val
        elif arm == "sleep_wd_wave":
            # Constant step size lr=1.0, cyclic synaptic downscaling wave wd(t) -> sober phase!
            wval = (0.15 + 3.20 * env * (s2 ** 2)) if not sober else 0.40
            wde = wval; wdd = wval
        elif arm == "enc_fast_static_ratio":
            # Phys. Rev. E 2025 static encoder-fast / decoder-slow, exact mean(lre,lrd) = 1.0!
            lre = 1.65; lrd = 0.35
        elif arm == "out_of_phase_flow_wave":
            if not sober:
                lre = 0.25 + 2.25 * s2
                lrd = 0.25 + 2.25 * c2
            else:
                lre = 0.70; lrd = 0.70
        elif arm == "anti_corr_push_only_wave":
            if not sober:
                lre = 0.25 + 2.25 * s2
                lrd = 0.25 + 2.25 * c2
                bps = push_scale * 2.2 * env * s2
            else:
                lre = 0.70; lrd = 0.70
        elif arm in ("push_pull_flow_wave", "push_pull_rand_null"):
            if not sober:
                lre = 0.25 + 2.25 * s2
                lrd = 0.25 + 2.25 * c2
                bpu = pull_scale * 2.2 * env * s2
                bps = push_scale * 2.2 * env * s2
            else:
                lre = 0.70; lrd = 0.70

        raw_lre.append(lre); raw_lrd.append(lrd)
        raw_wde.append(wde); raw_wdd.append(wdd)
        p_drops.append(pd); bpulls.append(bpu); bpushes.append(bps)

    # Exact mean-matching normalization!
    # Because decoupled AdamW decays by lr_t * wd_t, keeping wd_t == base_wd constant while
    # normalizing mean(lr_t) == base_lr AUTOMATICALLY matches BOTH exact mean(lr_t) AND
    # exact cumulative weight decay sum(lr_t * wd_t) == T * base_lr * base_wd without
    # creating extreme wd spikes during low-LR troughs!
    if arm in ("scalar_catapult_lr_wave", "out_of_phase_flow_wave",
               "anti_corr_push_only_wave", "push_pull_flow_wave", "push_pull_rand_null"):
        me = sum(raw_lre) / total_steps
        md = sum(raw_lrd) / total_steps
        raw_lre = [x / me for x in raw_lre]
        raw_lrd = [x / md for x in raw_lrd]
        raw_wde = [1.0] * total_steps
        raw_wdd = [1.0] * total_steps
    elif arm == "sleep_wd_wave":
        mw = sum(raw_wde) / total_steps
        raw_wde = [x / mw for x in raw_wde]
        raw_wdd = [x / mw for x in raw_wdd]
    elif arm == "enc_fast_static_ratio":
        # Match exact per-layer cumulative weight decay = T * base_lr * base_wd
        raw_wde = [1.0 / x for x in raw_lre]
        raw_wdd = [1.0 / x for x in raw_lrd]

    sched = []
    for step in range(total_steps):
        sched.append({
            "lr_enc": base_lr * raw_lre[step],
            "lr_dec": base_lr * raw_lrd[step],
            "wd_enc": base_wd * raw_wde[step],
            "wd_dec": base_wd * raw_wdd[step],
            "p_drop": p_drops[step],
            "beta_pull": bpulls[step],
            "beta_push": bpushes[step],
            "gf_alpha": gfa,
            "gf_lam": gfl,
            "do_sp": (step in sp_steps),
            "use_rand_pull": use_rand,
        })
    return sched


# ---------------------------------------------------------------------------
# TESTBED A: ModAdd-29 (a + b) mod 29 at 45% train (378 train / 463 test)
# ---------------------------------------------------------------------------

def make_modadd_split(p: int, train_frac: float, seed: int):
    rng = random.Random(seed)
    pairs = [(a, b, (a + b) % p) for a in range(p) for b in range(p)]
    rng.shuffle(pairs)
    n_tr = int(round(len(pairs) * train_frac))
    tr = pairs[:n_tr]; te = pairs[n_tr:]
    rand_y = [x[2] for x in tr]
    rng.shuffle(rand_y)
    return {
        "n_tr": n_tr, "tr_a": [x[0] for x in tr], "tr_b": [x[1] for x in tr],
        "tr_y": [x[2] for x in tr], "tr_y_rand": rand_y,
        "n_te": len(te), "te_a": [x[0] for x in te], "te_b": [x[1] for x in te],
        "te_y": [x[2] for x in te],
    }


def init_modadd_lists(p: int, D: int, H: int, seed: int) -> dict:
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
    null_ema = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    for t in range(1, pre_steps + 1):
        lib.modadd_forward_backward(
            split_d["n_tr"], p, D, H, tr_a, tr_b, tr_y, tr_y,
            w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            0.0, 1, 0.0, 0.0, 1, ctypes.byref(acc_tr), g["E"], g["W1"], g["b1"], g["W2"], g["b2"],
        )
        for k in w:
            wd_k = 0.05 if k not in ("b1", "b2") else 0.0
            lib.adamw_grokfast_step(len(w[k]), w[k], g[k], m[k], v[k], null_ema,
                                    2.5e-3, wd_k, 0.9, 0.98, 1e-8, t, 0.0, 0.0)
    lib.modadd_forward_backward(
        split_d["n_te"], p, D, H, te_a, te_b, te_y, te_y,
        w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
        0.0, 1, 0.0, 0.0, 0, ctypes.byref(acc_te), g["E"], g["W1"], g["b1"], g["W2"], g["b2"],
    )
    return {k: list(w[k]) for k in w}, acc_tr.value, acc_te.value


def worker_modadd(task):
    arm, suite_name, init_lists, split_d, p, D, H, steps, base_lr, base_wd, seed = task
    lib = load_lib()
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    ema = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_a, tr_b, tr_y, tr_yr = to_i32(split_d["tr_a"]), to_i32(split_d["tr_b"]), to_i32(split_d["tr_y"]), to_i32(split_d["tr_y_rand"])
    te_a, te_b, te_y = to_i32(split_d["te_a"]), to_i32(split_d["te_b"]), to_i32(split_d["te_y"])
    n_tr, n_te = split_d["n_tr"], split_d["n_te"]

    sched = build_arm_schedule(arm, steps, base_lr, base_wd, pull_scale=1.2, push_scale=1.0)
    rng = random.Random(seed + 555)
    acc_tr = ctypes.c_double(0.0); acc_te = ctypes.c_double(0.0)
    t_grok_90 = None; best_te = 0.0; final_tr = 0.0; final_te = 0.0
    s_init = {"E": 1.0 / math.sqrt(D), "W1": math.sqrt(2.0 / (2 * D)), "b1": 0.0, "W2": 1.0 / math.sqrt(H), "b2": 0.0}

    for t in range(1, steps + 1):
        ctrl = sched[t - 1]
        if ctrl["do_sp"]:
            for k in w:
                arr = w[k]; sc = s_init[k]
                for i in range(len(arr)):
                    arr[i] = 0.78 * arr[i] + (0.22 * rng.gauss(0.0, sc) if sc > 0.0 else 0.0)
        pg = tr_yr if ctrl["use_rand_pull"] else tr_y
        lib.modadd_forward_backward(
            n_tr, p, D, H, tr_a, tr_b, tr_y, pg,
            w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            ctrl["p_drop"], (seed * 1000003 + t) & 0xFFFFFFFFFFFFFFFF,
            ctrl["beta_pull"], ctrl["beta_push"], 1,
            ctypes.byref(acc_tr), g["E"], g["W1"], g["b1"], g["W2"], g["b2"],
        )
        for k in ("E", "W1", "b1"):
            wd_k = ctrl["wd_enc"] if k != "b1" else 0.0
            lib.adamw_grokfast_step(len(w[k]), w[k], g[k], m[k], v[k], ema[k],
                                    ctrl["lr_enc"], wd_k, 0.9, 0.98, 1e-8, t, ctrl["gf_alpha"], ctrl["gf_lam"])
        for k in ("W2", "b2"):
            wd_k = ctrl["wd_dec"] if k != "b2" else 0.0
            lib.adamw_grokfast_step(len(w[k]), w[k], g[k], m[k], v[k], ema[k],
                                    ctrl["lr_dec"], wd_k, 0.9, 0.98, 1e-8, t, ctrl["gf_alpha"], ctrl["gf_lam"])

        if t % 50 == 0 or t == steps:
            lib.modadd_forward_backward(
                n_te, p, D, H, te_a, te_b, te_y, te_y,
                w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                0.0, 1, 0.0, 0.0, 0, ctypes.byref(acc_te), g["E"], g["W1"], g["b1"], g["W2"], g["b2"],
            )
            va = acc_te.value
            if va > best_te: best_te = va
            if t_grok_90 is None and va >= 0.90: t_grok_90 = t
            if t == steps:
                lib.modadd_forward_backward(
                    n_tr, p, D, H, tr_a, tr_b, tr_y, tr_y,
                    w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                    0.0, 1, 0.0, 0.0, 0, ctypes.byref(acc_tr), g["E"], g["W1"], g["b1"], g["W2"], g["b2"],
                )
                final_tr = acc_tr.value; final_te = va

    w_norm = math.sqrt(sum(sum(x * x for x in w[k]) for k in w))
    return (suite_name, arm, {
        "final_train_acc": round(final_tr, 4),
        "final_test_acc": round(final_te, 4),
        "best_test_acc": round(best_te, 4),
        "grokked_90": 1 if (t_grok_90 is not None) else 0,
        "t_grok_90": t_grok_90 if t_grok_90 is not None else steps,
        "w_norm": round(w_norm, 2),
    })


# ---------------------------------------------------------------------------
# TESTBED B: SeqTrap-24 (4 core nonlinear epistasis + 20 correlated decoy flanks)
# ---------------------------------------------------------------------------

def make_seqtrap_data(Din: int, n_tr: int, n_te: int, seed: int) -> dict:
    rng = random.Random(seed)
    def gen(n: int, noise_std: float):
        X = []; Y = []
        for _ in range(n):
            core = [rng.choice([-1.0, 1.0]) for _ in range(4)]
            y = 1.2 * core[0] * core[1] + 1.0 * core[2] * core[3] + 0.6 * core[0] * core[2]
            y_obs = y + (rng.gauss(0.0, noise_std) if noise_std > 0.0 else 0.0)
            flanks = []
            for j in range(Din - 4):
                if j < 4:
                    flanks.append(0.55 * core[j] + rng.gauss(0.0, 1.15))
                else:
                    flanks.append(rng.gauss(0.0, 1.25))
            X.extend(core + flanks)
            Y.append(y_obs)
        return X, Y
    tr_X, tr_Y = gen(n_tr, 0.05)
    te_X, te_Y = gen(n_te, 0.0)
    sy = sorted(tr_Y)
    q1, q2, q3 = sy[n_tr // 4], sy[n_tr // 2], sy[(3 * n_tr) // 4]
    grp = [0 if y <= q1 else (1 if y <= q2 else (2 if y <= q3 else 3)) for y in tr_Y]
    grp_r = list(grp); rng.shuffle(grp_r)
    mu_tr = sum(tr_Y) / n_tr; var_tr = sum((y - mu_tr) ** 2 for y in tr_Y) / n_tr
    mu_te = sum(te_Y) / n_te; var_te = sum((y - mu_te) ** 2 for y in te_Y) / n_te
    return {
        "n_tr": n_tr, "tr_X": tr_X, "tr_Y": tr_Y, "grp": grp, "grp_r": grp_r, "var_tr": var_tr,
        "n_te": n_te, "te_X": te_X, "te_Y": te_Y, "var_te": var_te,
    }


def init_seqtrap_lists(Din: int, H: int, seed: int) -> dict:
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
    tr_X, tr_Y, grp = to_d(data_d["tr_X"]), to_d(data_d["tr_Y"]), to_i32(data_d["grp"])
    te_X, te_Y = to_d(data_d["te_X"]), to_d(data_d["te_Y"])
    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0); gb2 = ctypes.c_double(0.0)
    null_ema = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    for t in range(1, pre_steps + 1):
        lib.seqtrap_forward_backward(
            data_d["n_tr"], Din, H, tr_X, tr_Y, grp, 4,
            w["W1"], w["b1"], w["W2"], w["b2"][0],
            0.0, 1, 0.0, 0.0, 1, ctypes.byref(mse_tr), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2),
        )
        g["b2"][0] = gb2.value
        for k in w:
            wd_k = 0.01 if k not in ("b1", "b2") else 0.0
            lib.adamw_grokfast_step(len(w[k]), w[k], g[k], m[k], v[k], null_ema,
                                    3e-3, wd_k, 0.9, 0.98, 1e-8, t, 0.0, 0.0)
    lib.seqtrap_forward_backward(
        data_d["n_te"], Din, H, te_X, te_Y, grp, 4,
        w["W1"], w["b1"], w["W2"], w["b2"][0],
        0.0, 1, 0.0, 0.0, 0, ctypes.byref(mse_te), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2),
    )
    return {k: list(w[k]) for k in w}, 1.0 - mse_tr.value / data_d["var_tr"], 1.0 - mse_te.value / data_d["var_te"]


def worker_seqtrap(task):
    arm, suite_name, init_lists, data_d, Din, H, steps, base_lr, base_wd, seed = task
    lib = load_lib()
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    ema = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_X, tr_Y = to_d(data_d["tr_X"]), to_d(data_d["tr_Y"])
    grp, grp_r = to_i32(data_d["grp"]), to_i32(data_d["grp_r"])
    te_X, te_Y = to_d(data_d["te_X"]), to_d(data_d["te_Y"])
    n_tr, n_te = data_d["n_tr"], data_d["n_te"]
    var_tr, var_te = data_d["var_tr"], data_d["var_te"]

    sched = build_arm_schedule(arm, steps, base_lr, base_wd, pull_scale=0.5, push_scale=0.8)
    rng = random.Random(seed + 777)
    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0); gb2 = ctypes.c_double(0.0)
    best_r2 = -99.0; t_r2_85 = None; final_tr = 0.0; final_te = 0.0
    s_init = {"W1": math.sqrt(2.0 / Din), "b1": 0.0, "W2": 1.0 / math.sqrt(H), "b2": 0.0}

    for t in range(1, steps + 1):
        ctrl = sched[t - 1]
        if ctrl["do_sp"]:
            for k in w:
                arr = w[k]; sc = s_init[k]
                for i in range(len(arr)):
                    arr[i] = 0.78 * arr[i] + (0.22 * rng.gauss(0.0, sc) if sc > 0.0 else 0.0)
        pg = grp_r if ctrl["use_rand_pull"] else grp
        lib.seqtrap_forward_backward(
            n_tr, Din, H, tr_X, tr_Y, pg, 4,
            w["W1"], w["b1"], w["W2"], w["b2"][0],
            ctrl["p_drop"], (seed * 1000003 + t) & 0xFFFFFFFFFFFFFFFF,
            ctrl["beta_pull"], ctrl["beta_push"], 1,
            ctypes.byref(mse_tr), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2),
        )
        g["b2"][0] = gb2.value
        lib.adamw_grokfast_step(len(w["W1"]), w["W1"], g["W1"], m["W1"], v["W1"], ema["W1"],
                                ctrl["lr_enc"], ctrl["wd_enc"], 0.9, 0.98, 1e-8, t, ctrl["gf_alpha"], ctrl["gf_lam"])
        lib.adamw_grokfast_step(len(w["b1"]), w["b1"], g["b1"], m["b1"], v["b1"], ema["b1"],
                                ctrl["lr_enc"], 0.0, 0.9, 0.98, 1e-8, t, ctrl["gf_alpha"], ctrl["gf_lam"])
        lib.adamw_grokfast_step(len(w["W2"]), w["W2"], g["W2"], m["W2"], v["W2"], ema["W2"],
                                ctrl["lr_dec"], ctrl["wd_dec"], 0.9, 0.98, 1e-8, t, ctrl["gf_alpha"], ctrl["gf_lam"])
        lib.adamw_grokfast_step(1, w["b2"], g["b2"], m["b2"], v["b2"], ema["b2"],
                                ctrl["lr_dec"], 0.0, 0.9, 0.98, 1e-8, t, ctrl["gf_alpha"], ctrl["gf_lam"])

        if t % 50 == 0 or t == steps:
            lib.seqtrap_forward_backward(
                n_te, Din, H, te_X, te_Y, grp, 4,
                w["W1"], w["b1"], w["W2"], w["b2"][0],
                0.0, 1, 0.0, 0.0, 0, ctypes.byref(mse_te), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2),
            )
            r2 = 1.0 - mse_te.value / var_te
            if r2 > best_r2: best_r2 = r2
            if t_r2_85 is None and r2 >= 0.85: t_r2_85 = t
            if t == steps:
                lib.seqtrap_forward_backward(
                    n_tr, Din, H, tr_X, tr_Y, grp, 4,
                    w["W1"], w["b1"], w["W2"], w["b2"][0],
                    0.0, 1, 0.0, 0.0, 0, ctypes.byref(mse_tr), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2),
                )
                final_tr = 1.0 - mse_tr.value / var_tr; final_te = r2

    core_sq = 0.0; tot_sq = 1e-12; W1 = w["W1"]
    for k in range(H):
        for d in range(Din):
            val = W1[k * Din + d] ** 2
            tot_sq += val
            if d < 4: core_sq += val
    return (suite_name, arm, {
        "final_train_r2": round(final_tr, 4),
        "final_test_r2": round(final_te, 4),
        "best_test_r2": round(best_r2, 4),
        "abstracted_85": 1 if (t_r2_85 is not None) else 0,
        "t_r2_85": t_r2_85 if t_r2_85 is not None else steps,
        "core_weight_frac": round(core_sq / tot_sq, 4),
    })


def aggregate(runs_by_arm: Dict[str, List[dict]], keys: Sequence[str]) -> dict:
    out = {}
    for arm, runs in runs_by_arm.items():
        s = {}
        for k in keys:
            vals = [r[k] for r in runs]
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))
            s[k] = {"mean": round(mu, 4), "std": round(sd, 4)}
        out[arm] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--mod-steps", type=int, default=3600)
    ap.add_argument("--seq-steps", type=int, default=2600)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=str, default=os.path.join(THIS_DIR, "results_wormhole.json"))
    args = ap.parse_args()

    ensure_compiled()
    lib = load_lib()
    t0 = time.time()

    # Verify exact confound control on mean LR and cumulative WD!
    for arm in ("plain_adamw", "scalar_catapult_lr_wave", "sleep_wd_wave", "enc_fast_static_ratio",
                "out_of_phase_flow_wave", "anti_corr_push_only_wave", "push_pull_flow_wave", "push_pull_rand_null"):
        sc = build_arm_schedule(arm, args.mod_steps, 4.0e-3, 2.0, 1.2, 1.0)
        mean_lre = sum(x["lr_enc"] for x in sc) / len(sc)
        mean_lrd = sum(x["lr_dec"] for x in sc) / len(sc)
        mean_wde = sum(x["lr_enc"] * x["wd_enc"] for x in sc) / len(sc)
        mean_wdd = sum(x["lr_dec"] * x["wd_dec"] for x in sc) / len(sc)
        assert abs(mean_wde - 8.0e-3) < 1e-6, f"WD confound on {arm}: {mean_wde}"
        assert abs(mean_wdd - 8.0e-3) < 1e-6, f"WD confound on {arm}: {mean_wdd}"
        assert abs(0.5 * (mean_lre + mean_lrd) - 4.0e-3) < 1e-6, f"LR confound on {arm}"
    print("Confound check PASSED: exact matched mean LR and exact matched cumulative WD across all wave arms!", flush=True)

    suites = {
        "modadd_from_init": {a: [] for a in ARMS},
        "modadd_escape_trap": {a: [] for a in ARMS},
        "seqtrap_from_init": {a: [] for a in ARMS},
        "seqtrap_escape_trap": {a: [] for a in ARMS},
    }
    trap_stats = {"modadd": [], "seqtrap": []}

    p, D, H_mod = 23, 12, 64
    Din, H_seq = 24, 64
    mod_tasks = []
    seq_tasks = []

    for s_idx in range(args.seeds):
        seed = 2000 + s_idx * 97
        sp_m = make_modadd_split(p, train_frac=0.60, seed=seed)
        w0_m = init_modadd_lists(p, D, H_mod, seed=seed + 11)
        wt_m, tr_a0, te_a0 = make_memorized_modadd(lib, w0_m, sp_m, p, D, H_mod, pre_steps=250)
        trap_stats["modadd"].append({"seed": seed, "train_acc": round(tr_a0, 4), "test_acc": round(te_a0, 4)})
        for arm in ARMS:
            mod_tasks.append((arm, "modadd_from_init", w0_m, sp_m, p, D, H_mod, args.mod_steps, 4.0e-3, 2.0, seed + 101))
            mod_tasks.append((arm, "modadd_escape_trap", wt_m, sp_m, p, D, H_mod, args.mod_steps, 4.0e-3, 2.0, seed + 202))

        dt_s = make_seqtrap_data(Din, n_tr=200, n_te=400, seed=seed + 500)
        w0_s = init_seqtrap_lists(Din, H_seq, seed=seed + 511)
        wt_s, tr_r0, te_r0 = make_memorized_seqtrap(lib, w0_s, dt_s, Din, H_seq, pre_steps=300)
        trap_stats["seqtrap"].append({"seed": seed, "train_r2": round(tr_r0, 4), "test_r2": round(te_r0, 4)})
        for arm in ARMS:
            seq_tasks.append((arm, "seqtrap_from_init", w0_s, dt_s, Din, H_seq, args.seq_steps, 3.0e-3, 0.45, seed + 601))
            seq_tasks.append((arm, "seqtrap_escape_trap", wt_s, dt_s, Din, H_seq, args.seq_steps, 3.0e-3, 0.45, seed + 702))

    print(f"Prepared {len(mod_tasks)} ModAdd-23 runs + {len(seq_tasks)} SeqTrap-24 runs across {args.jobs} cores...", flush=True)
    print("Trap checkpoints ModAdd:", [(x["train_acc"], x["test_acc"]) for x in trap_stats["modadd"]], flush=True)
    print("Trap checkpoints SeqTrap:", [(x["train_r2"], x["test_r2"]) for x in trap_stats["seqtrap"]], flush=True)

    with mp.Pool(processes=args.jobs) as pool:
        for sname, arm, res in pool.imap_unordered(worker_modadd, mod_tasks):
            suites[sname][arm].append(res)
        print(f"Finished {len(mod_tasks)} ModAdd-23 runs in {time.time() - t0:.1f}s!", flush=True)
        t1 = time.time()
        for sname, arm, res in pool.imap_unordered(worker_seqtrap, seq_tasks):
            suites[sname][arm].append(res)
        print(f"Finished {len(seq_tasks)} SeqTrap-24 runs in {time.time() - t1:.1f}s!", flush=True)

    mod_keys = ["final_train_acc", "final_test_acc", "best_test_acc", "grokked_90", "t_grok_90", "w_norm"]
    seq_keys = ["final_train_r2", "final_test_r2", "best_test_r2", "abstracted_85", "t_r2_85", "core_weight_frac"]
    summaries = {
        "modadd_from_init": aggregate(suites["modadd_from_init"], mod_keys),
        "modadd_escape_trap": aggregate(suites["modadd_escape_trap"], mod_keys),
        "seqtrap_from_init": aggregate(suites["seqtrap_from_init"], seq_keys),
        "seqtrap_escape_trap": aggregate(suites["seqtrap_escape_trap"], seq_keys),
    }

    for title, sname in [
        ("TESTBED A1: ModAdd-23 (60% train, exact matched LR & WD) — FROM INIT", "modadd_from_init"),
        ("TESTBED A2: ModAdd-23 (60% train, exact matched LR & WD) — ESCAPE FROM MEMORIZED TRAP", "modadd_escape_trap"),
    ]:
        print(f"\n=== {title} ===")
        print(f"{'Arm':26s} | {'TrainAcc':>8s} | {'TestAcc':>13s} | {'BestTe':>6s} | {'Grok90':>6s} | {'t_grok':>7s} | {'||W||':>6s}")
        print("-" * 88)
        for a in ARMS:
            s = summaries[sname][a]
            print(f"{a:26s} | {s['final_train_acc']['mean']:8.4f} | {s['final_test_acc']['mean']:6.4f}±{s['final_test_acc']['std']:5.3f} | "
                  f"{s['best_test_acc']['mean']:6.4f} | {s['grokked_90']['mean']:6.2f} | {s['t_grok_90']['mean']:7.0f} | {s['w_norm']['mean']:6.1f}")

    for title, sname in [
        ("TESTBED B1: SeqTrap-24 (4 core + 20 decoys, matched LR & WD) — FROM INIT", "seqtrap_from_init"),
        ("TESTBED B2: SeqTrap-24 (4 core + 20 decoys, matched LR & WD) — ESCAPE FROM MEMORIZED TRAP", "seqtrap_escape_trap"),
    ]:
        print(f"\n=== {title} ===")
        print(f"{'Arm':26s} | {'TrainR2':>8s} | {'TestR2':>13s} | {'BestR2':>6s} | {'Abs85':>5s} | {'t_85':>6s} | {'CoreFrac':>8s}")
        print("-" * 88)
        for a in ARMS:
            s = summaries[sname][a]
            print(f"{a:26s} | {s['final_train_r2']['mean']:8.4f} | {s['final_test_r2']['mean']:+6.4f}±{s['final_test_r2']['std']:5.3f} | "
                  f"{s['best_test_r2']['mean']:+6.4f} | {s['abstracted_85']['mean']:5.2f} | {s['t_r2_85']['mean']:6.0f} | {s['core_weight_frac']['mean']:8.4f}")

    out_obj = {
        "config": {
            "seeds": args.seeds,
            "modadd": {"p": p, "train_frac": 0.60, "D": D, "H": H_mod, "steps": args.mod_steps, "base_lr": 4.0e-3, "base_wd": 2.0},
            "seqtrap": {"Din": Din, "n_core": 4, "n_decoy": 20, "n_train": 200, "n_test": 400, "H": H_seq, "steps": args.seq_steps, "base_lr": 3.0e-3, "base_wd": 0.45},
            "confound_control": "exact mean(lr_t) == base_lr and exact sum(lr_t * wd_t) == T * base_lr * base_wd across all wave arms",
            "total_elapsed_s": round(time.time() - t0, 1),
        },
        "trap_checkpoints": trap_stats,
        "summaries": summaries,
        "per_seed": suites,
    }
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved full results to {args.out} ({out_obj['config']['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
