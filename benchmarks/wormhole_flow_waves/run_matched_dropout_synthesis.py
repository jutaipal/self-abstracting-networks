#!/usr/bin/env python3
"""Track-1 Confound-Controlled 2x3 Factorial Synthesis:
   Matched-Mean Dropout (Constant vs. Anneal vs. Wave) x Flow-Rate Asymmetry (Plain vs. enc_fast vs. oop_enc_first).

Eliminates the average-dropout-rate confound from run_flowvar_and_phase_study.py:
  Every dropout arm is normalized and assert-verified to have the EXACT SAME
  time-averaged dropout rate mean(p_drop) == 0.18 across the full training run!
  Every flow-rate arm is normalized and assert-verified to have the EXACT SAME
  mean(0.5*(lr_enc + lr_dec)) == base_lr AND exact per-layer cumulative WD
  mean(lr_enc * wd_enc) == mean(lr_dec * wd_dec) == base_lr * base_wd!

This isolates three distinct hypotheses cleanly:
  1. Sober phase / annealing vs. constant dropout: dropout_anneal_matched vs. dropout_const_matched (same mean p=0.18)
  2. True wave oscillation vs. smooth annealing:   dropout_wave_matched   vs. dropout_anneal_matched (same mean p=0.18 + same sober phase!)
  3. Additive synthesis with flow-rate asymmetry:  enc_fast + {const, anneal, wave} and oop_enc_first + wave
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import time
from typing import List

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi

import sys
sys.path.insert(0, THIS_DIR)
from run_flowvar_and_phase_study import (
    ensure_compiled,
    load_lib,
    to_d,
    to_i32,
    make_seqtrap_regime,
    init_seqtrap,
    make_memorized_seqtrap,
    make_modadd_split,
    init_modadd,
    make_memorized_modadd,
    agg,
)

ARMS = [
    "plain_adamw",
    "dropout_const_matched",      # constant p_drop == 0.18
    "dropout_anneal_matched",     # smooth decay -> 0 at frac=0.78, EXACT mean p_drop == 0.18
    "dropout_wave_matched",       # oscillating sin^2 wave -> 0 at frac=0.78, EXACT mean p_drop == 0.18
    "enc_fast_static",            # Phys. Rev. E 2025 lre=1.65, lrd=0.35, p=0
    "enc_fast_dropout_const",     # enc_fast + constant p_drop == 0.18
    "enc_fast_dropout_anneal",    # enc_fast + smooth annealed p_drop (mean == 0.18)
    "enc_fast_dropout_wave",      # enc_fast + waved p_drop (mean == 0.18)
    "oop_enc_first_dropout_wave", # enc-first out-of-phase LR wave + in-phase waved dropout (mean == 0.18)
]

TARGET_MEAN_PDROP = 0.18


def normalize_pdrop(raw_p: List[float], target_mean: float, cap: float = 0.65) -> List[float]:
    """Scale raw_p so mean(p) == target_mean exactly while respecting [0, cap]."""
    if target_mean <= 0.0:
        return [0.0] * len(raw_p)
    lo, hi = 0.0, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        m = sum(min(cap, mid * x) for x in raw_p) / len(raw_p)
        if m < target_mean:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    out = [min(cap, scale * x) for x in raw_p]
    actual = sum(out) / len(out)
    assert abs(actual - target_mean) < 1e-6, f"p_drop norm failed: {actual} vs {target_mean}"
    return out


def build_matched_schedule(arm: str, steps: int, base_lr: float, base_wd: float) -> List[dict]:
    raw_lre, raw_lrd, raw_p = [], [], []
    for step in range(steps):
        frac = step / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        c2 = math.cos(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0

        lre = 1.0; lrd = 1.0; pd = 0.0
        if arm == "plain_adamw":
            pass
        elif arm == "dropout_const_matched":
            pd = 1.0
        elif arm == "dropout_anneal_matched":
            pd = env
        elif arm == "dropout_wave_matched":
            pd = env * s2
        elif arm == "enc_fast_static":
            lre = 1.65; lrd = 0.35
        elif arm == "enc_fast_dropout_const":
            lre = 1.65; lrd = 0.35; pd = 1.0
        elif arm == "enc_fast_dropout_anneal":
            lre = 1.65; lrd = 0.35; pd = env
        elif arm == "enc_fast_dropout_wave":
            lre = 1.65; lrd = 0.35; pd = env * s2
        elif arm == "oop_enc_first_dropout_wave":
            if not sober:
                lre = 0.50 + 2.60 * c2
                lrd = 0.08 + 0.82 * s2
                pd = env * c2  # dropout crests synchronized with fast-encoder reorganization!
            else:
                lre = 1.15; lrd = 0.55; pd = 0.0
        else:
            raise ValueError(arm)

        raw_lre.append(lre); raw_lrd.append(lrd); raw_p.append(pd)

    # Exact matched dropout rate across all dropout arms
    if any(x > 0.0 for x in raw_p):
        p_drops = normalize_pdrop(raw_p, TARGET_MEAN_PDROP, cap=0.65)
    else:
        p_drops = [0.0] * steps

    # Exact matched joint mean LR == 1.0 and per-layer cumulative WD == 1.0
    m_avg = sum(0.5 * (raw_lre[i] + raw_lrd[i]) for i in range(steps)) / steps
    raw_lre = [x / m_avg for x in raw_lre]
    raw_lrd = [x / m_avg for x in raw_lrd]
    me = sum(raw_lre) / steps
    md = sum(raw_lrd) / steps
    raw_wde = [1.0 / me] * steps
    raw_wdd = [1.0 / md] * steps

    # Strict confound assertions
    assert abs(sum(0.5 * (raw_lre[i] + raw_lrd[i]) for i in range(steps)) / steps - 1.0) < 1e-9
    assert abs(sum(raw_lre[i] * raw_wde[i] for i in range(steps)) / steps - 1.0) < 1e-9
    assert abs(sum(raw_lrd[i] * raw_wdd[i] for i in range(steps)) / steps - 1.0) < 1e-9

    return [
        {
            "lr_enc": base_lr * raw_lre[i],
            "lr_dec": base_lr * raw_lrd[i],
            "wd_enc": base_wd * raw_wde[i],
            "wd_dec": base_wd * raw_wdd[i],
            "p_drop": p_drops[i],
        }
        for i in range(steps)
    ]


def worker_seq(task):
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

    sched = build_matched_schedule(arm, steps, base_lr, base_wd)
    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0); gb2 = ctypes.c_double(0.0)
    best_r2 = -99.0; t_85 = None; final_tr = 0.0; final_te = 0.0

    for t in range(1, steps + 1):
        c = sched[t - 1]
        lib.seqtrap_flowvar_fb(
            n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
            c["p_drop"], (seed + 1) * 100003 + t * 17, 0.0, 0.0, 1,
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


def worker_mod(task):
    arm, suite, init_lists, split_d, p, D, H, steps, base_lr, base_wd, seed = task
    lib = load_lib()
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_a, tr_b, tr_y = to_i32(split_d["tr_a"]), to_i32(split_d["tr_b"]), to_i32(split_d["tr_y"])
    te_a, te_b, te_y = to_i32(split_d["te_a"]), to_i32(split_d["te_b"]), to_i32(split_d["te_y"])
    n_tr, n_te = split_d["n_tr"], split_d["n_te"]

    sched = build_matched_schedule(arm, steps, base_lr, base_wd)
    acc_tr = ctypes.c_double(0.0); acc_te = ctypes.c_double(0.0)
    best_te = 0.0; t_grok = None; final_tr = 0.0; final_te = 0.0

    for t in range(1, steps + 1):
        c = sched[t - 1]
        lib.modadd_flowvar_fb(
            n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            c["p_drop"], (seed + 1) * 100003 + t * 17, 0.0, 0.0, 1,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "matched_dropout_synthesis_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    ensure_compiled()
    lib = load_lib()

    # Pre-verify all arm schedules
    for arm in ARMS:
        sc = build_matched_schedule(arm, 2600, 3e-3, 0.45)
        mp_d = sum(x["p_drop"] for x in sc) / len(sc)
        max_p = max(x["p_drop"] for x in sc)
        print(f"[Sched] {arm:<28} mean_p={mp_d:.4f} max_p={max_p:.4f}", flush=True)

    seq_regimes = [
        ("S1_high_var_decoys_escape", 24, 200, 1.0, 1.25, 0.35, 300),
        ("S2_high_var_core_counterex", 24, 200, 1.60, 0.55, 0.35, 300),
        ("S3_equal_var_hard_escape", 40, 180, 1.0, 1.0, 0.35, 350),
    ]
    seq_tasks, mod_tasks = [], []
    for rname, Din, n_tr, cs, ds, corr, pre_steps in seq_regimes:
        for s in range(args.seeds):
            data_d = make_seqtrap_regime(Din, n_tr, 400, 3000 + s, cs, ds, corr)
            init_l = init_seqtrap(Din, 64, 4000 + s)
            trap_l, _, _ = make_memorized_seqtrap(lib, init_l, data_d, Din, 64, pre_steps=pre_steps)
            for arm in ARMS:
                seq_tasks.append((arm, rname, trap_l, data_d, Din, 64, 2600, 3e-3, 0.45, s))

    p, D, H = 23, 12, 64
    for s in range(args.seeds):
        sp = make_modadd_split(p, 0.60, 1000 + s)
        init_l = init_modadd(p, D, H, 2000 + s)
        trap_l, _, _ = make_memorized_modadd(lib, init_l, sp, p, D, H, pre_steps=350)
        for arm in ARMS:
            mod_tasks.append((arm, "M2_modadd_escape", trap_l, sp, p, D, H, 3600, 4e-3, 2.0, s))

    print(f"Launching {len(seq_tasks)} SeqTrap + {len(mod_tasks)} ModAdd runs (jobs={args.jobs})...", flush=True)
    with mp.Pool(processes=args.jobs) as pool:
        seq_res = pool.map(worker_seq, seq_tasks)
        mod_res = pool.map(worker_mod, mod_tasks)

    out = {"target_mean_pdrop": TARGET_MEAN_PDROP, "seq": {}, "mod": {}}
    for _, reg, arm, seed, rec in seq_res:
        out["seq"].setdefault(reg, {}).setdefault(arm, []).append({"seed": seed, **rec})
    for _, suite, arm, seed, rec in mod_res:
        out["mod"].setdefault(suite, {}).setdefault(arm, []).append({"seed": seed, **rec})

    for rname, *_ in seq_regimes:
        print(f"\n=== {rname} ===")
        print(f"{'Arm':<28} {'TestR2':>16} {'BestR2':>8} {'Abs85':>6} {'t_85':>6} {'CoreFrac':>9}")
        for arm in ARMS:
            rows = out["seq"][rname][arm]
            m_te, s_te = agg(rows, "final_test_r2")
            m_be, _ = agg(rows, "best_test_r2")
            a85 = sum(r["abs_85"] for r in rows)
            mt, _ = agg(rows, "t_85")
            mc, _ = agg(rows, "core_weight_frac")
            print(f"{arm:<28} {m_te:+.4f} +/- {s_te:.3f} {m_be:+.4f} {a85:>3}/{len(rows)} {mt:6.0f} {mc:9.4f}")

    print("\n=== M2_modadd_escape ===")
    print(f"{'Arm':<28} {'TestAcc':>16} {'BestAcc':>8} {'Grok90':>6} {'t_grok':>6} {'Wnorm':>7}")
    for arm in ARMS:
        rows = out["mod"]["M2_modadd_escape"][arm]
        m_te, s_te = agg(rows, "final_test_acc")
        m_be, _ = agg(rows, "best_test_acc")
        g90 = sum(r["grokked_90"] for r in rows)
        mt, _ = agg(rows, "t_grok_90")
        mw, _ = agg(rows, "w_norm")
        print(f"{arm:<28} {m_te:.4f} +/- {s_te:.3f} {m_be:.4f} {g90:>3}/{len(rows)} {mt:6.0f} {mw:7.1f}")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
