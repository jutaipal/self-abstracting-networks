#!/usr/bin/env python3
"""Track-1 Theory Test v2: Decoupled-Forgetting & Closed-Loop Non-Reciprocal Flow Waves.

Directly tests our theoretical hypothesis on ModAdd-23 (8,000 steps, 8 seeds, BOTH From-Init
and Pre-Memorized Trap-Escape = 96 complete runs) under strict step-by-step confound control:
  - Exact instantaneous average LR:  0.5 * (lr_enc(t) + lr_dec(t)) == base_lr  at EVERY step t
  - Exact per-layer decoupled WD:    lr_enc(t) * wd_enc(t) == lr_dec(t) * wd_dec(t) == base_lr * base_wd
    (except Arm 2 `out_of_phase_coupled_wd`, included specifically as a coupled-WD ablation).

Arms (6):
  1. plain_adamw                : baseline (lr_enc = lr_dec = 1.0, wd_step = 1.0)
  2. out_of_phase_coupled_wd    : open-loop sinusoid, WD coupled to LR (PR #7 formulation)
  3. out_of_phase_decoupled_wd  : open-loop sinusoid, constant per-layer decoupled WD
  4. enc_fast_static_decoupled  : Phys. Rev. E 2025 static fast encoder (1.65 / 0.35), decoupled WD
  5. closed_loop_flow_wave      : non-reciprocal state-dependent feedback oscillator:
                                  saturated plateau (loss_ema -> 0) => surges encoder plasticity
                                  (lr_enc up to 1.72, lr_dec down to 0.28) with unimpeded decoder WD;
                                  active re-learning (loss_ema rises) => shifts smoothly to decoder
                                  consolidation (lr_enc = 0.60, lr_dec = 1.40).
  6. closed_loop_reversed_null  : exact sign-flipped falsification control (-u(t)): surges decoder
                                  when saturated, encoder when loss is high.
"""

from __future__ import annotations

import ctypes
import json
import math
import multiprocessing as mp
import os
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

from run_wormhole_bakeoff import (
    aggregate,
    ensure_compiled,
    init_modadd_lists,
    load_lib,
    make_memorized_modadd,
    make_modadd_split,
    to_d,
    to_i32,
)

PI = math.pi
ARMS_V2 = [
    "plain_adamw",
    "out_of_phase_coupled_wd",
    "out_of_phase_decoupled_wd",
    "enc_fast_static_decoupled",
    "dec_fast_static_decoupled",
    "closed_loop_flow_wave",
    "closed_loop_reversed_null",
]


def worker_modadd_v2(task):
    arm, mode_name, init_lists, split_d, p, D, H, steps, base_lr, base_wd, seed = task
    lib = load_lib()
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    null_ema = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))

    tr_a, tr_b, tr_y = to_i32(split_d["tr_a"]), to_i32(split_d["tr_b"]), to_i32(split_d["tr_y"])
    te_a, te_b, te_y = to_i32(split_d["te_a"]), to_i32(split_d["te_b"]), to_i32(split_d["te_y"])
    n_tr, n_te = split_d["n_tr"], split_d["n_te"]

    acc_tr = ctypes.c_double(0.0)
    acc_te = ctypes.c_double(0.0)

    best_te = 0.0
    t_grok_90 = None
    t_grok_95 = None
    final_tr = 0.0
    final_te = 0.0
    loss_ema = 3.0 if mode_name == "from_init" else 0.001

    sum_lr_avg = 0.0
    sum_wd_enc = 0.0
    sum_wd_dec = 0.0
    period = 400.0

    for t in range(1, steps + 1):
        # Forward + backward on ModAdd-23 (returns cross-entropy loss directly)
        cur_loss = lib.modadd_forward_backward(
            n_tr, p, D, H, tr_a, tr_b, tr_y, tr_y,
            w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            0.0, (seed * 1000003 + t) & 0xFFFFFFFFFFFFFFFF,
            0.0, 0.0, 1,
            ctypes.byref(acc_tr),
            g["E"], g["W1"], g["b1"], g["W2"], g["b2"],
        )
        loss_ema = 0.90 * loss_ema + 0.10 * cur_loss

        # Compute exact step-by-step (lr_enc, lr_dec, wd_enc, wd_dec)
        frac = (t - 1) / max(1.0, float(steps - 1))
        sober = frac >= 0.85
        phase = 2.0 * PI * (t - 1) / period

        u = 0.0
        decouple_wd = True
        if arm == "plain_adamw":
            u = 0.0
        elif arm == "out_of_phase_coupled_wd":
            u = 0.72 * math.sin(phase) if not sober else 0.0
            decouple_wd = False
        elif arm == "out_of_phase_decoupled_wd":
            u = 0.72 * math.sin(phase) if not sober else 0.0
            decouple_wd = True
        elif arm == "enc_fast_static_decoupled":
            u = 0.65 if not sober else 0.0
            decouple_wd = True
        elif arm == "dec_fast_static_decoupled":
            u = -0.65 if not sober else 0.0
            decouple_wd = True
        elif arm in ("closed_loop_flow_wave", "closed_loop_reversed_null"):
            if not sober:
                sat = math.exp(-loss_ema / 0.03)  # ~1 when memorized, ~0 when actively learning
                wave_pulse = 0.50 + 0.50 * math.sin(phase)
                u_raw = 0.72 * (sat * wave_pulse - 0.55 * (1.0 - sat))
                u = u_raw if arm == "closed_loop_flow_wave" else -u_raw
            else:
                u = 0.0
            decouple_wd = True

        lre = base_lr * (1.0 + u)
        lrd = base_lr * (1.0 - u)
        if decouple_wd:
            wde = base_wd / (1.0 + u)
            wdd = base_wd / (1.0 - u)
        else:
            wde = base_wd
            wdd = base_wd

        sum_lr_avg += 0.5 * (lre + lrd)
        sum_wd_enc += lre * wde
        sum_wd_dec += lrd * wdd

        lib.adamw_grokfast_step(len(w["E"]), w["E"], g["E"], m["E"], v["E"], null_ema, lre, wde, 0.9, 0.98, 1e-8, t, 0.0, 0.0)
        lib.adamw_grokfast_step(len(w["W1"]), w["W1"], g["W1"], m["W1"], v["W1"], null_ema, lre, wde, 0.9, 0.98, 1e-8, t, 0.0, 0.0)
        lib.adamw_grokfast_step(len(w["b1"]), w["b1"], g["b1"], m["b1"], v["b1"], null_ema, lre, 0.0, 0.9, 0.98, 1e-8, t, 0.0, 0.0)
        lib.adamw_grokfast_step(len(w["W2"]), w["W2"], g["W2"], m["W2"], v["W2"], null_ema, lrd, wdd, 0.9, 0.98, 1e-8, t, 0.0, 0.0)
        lib.adamw_grokfast_step(len(w["b2"]), w["b2"], g["b2"], m["b2"], v["b2"], null_ema, lrd, 0.0, 0.9, 0.98, 1e-8, t, 0.0, 0.0)

        if t % 100 == 0 or t == steps:
            lib.modadd_forward_backward(
                n_te, p, D, H, te_a, te_b, te_y, te_y,
                w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                0.0, 1, 0.0, 0.0, 0,
                ctypes.byref(acc_te),
                g["E"], g["W1"], g["b1"], g["W2"], g["b2"],
            )
            at = acc_te.value
            if at > best_te:
                best_te = at
            if t_grok_90 is None and at >= 0.90:
                t_grok_90 = t
            if t_grok_95 is None and at >= 0.95:
                t_grok_95 = t
            if t == steps:
                final_tr = acc_tr.value
                final_te = at

    # Assert exact confound control on every single run!
    assert abs(sum_lr_avg / steps - base_lr) < 1e-10, f"LR mismatch on {arm}"
    if decouple_wd:
        target_wd = steps * base_lr * base_wd
        assert abs(sum_wd_enc - target_wd) < 1e-6, f"WD enc mismatch on {arm}"
        assert abs(sum_wd_dec - target_wd) < 1e-6, f"WD dec mismatch on {arm}"

    wnorm = math.sqrt(sum(sum(x * x for x in w[k]) for k in ("E", "W1", "W2")))
    return (mode_name, arm, {
        "final_train_acc": round(final_tr, 4),
        "final_test_acc": round(final_te, 4),
        "best_test_acc": round(best_te, 4),
        "grokked_90": 1 if (t_grok_90 is not None) else 0,
        "grokked_95": 1 if (t_grok_95 is not None) else 0,
        "t_grok_90": t_grok_90 if t_grok_90 is not None else steps,
        "t_grok_95": t_grok_95 if t_grok_95 is not None else steps,
        "weight_norm": round(wnorm, 2),
    })


def main():
    ensure_compiled()
    lib = load_lib()
    t0 = time.time()
    p, D, H, train_frac = 23, 12, 64, 0.60
    steps, seeds = 6500, 6
    base_lr, base_wd = 4.0e-3, 2.0

    only_arm = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[1] == "--merge-arm" else None
    run_arms = [only_arm] if only_arm else list(ARMS_V2)

    out_path = os.path.join(THIS_DIR, "flow_wave_v2_results.json")
    if only_arm and os.path.exists(out_path):
        prev = json.load(open(out_path))
        results = prev["per_seed"]
        for m in ("from_init", "trap_escape"):
            results[m][only_arm] = []
        traps = prev["traps"]
    else:
        traps = []
        results = {
            "from_init": {a: [] for a in ARMS_V2},
            "trap_escape": {a: [] for a in ARMS_V2},
        }

    tasks = []
    for s_idx in range(seeds):
        seed = 2000 + s_idx * 101
        split = make_modadd_split(p, train_frac, seed)
        w0 = init_modadd_lists(p, D, H, seed + 17)
        wt, tr0, te0 = make_memorized_modadd(lib, w0, split, p, D, H, pre_steps=450)
        if not only_arm:
            traps.append({"seed": seed, "train_acc": round(tr0, 4), "test_acc": round(te0, 4)})
        for arm in run_arms:
            tasks.append((arm, "from_init", w0, split, p, D, H, steps, base_lr, base_wd, seed + 100))
            tasks.append((arm, "trap_escape", wt, split, p, D, H, steps, base_lr, base_wd, seed + 100))

    with mp.get_context("spawn").Pool(processes=4) as pool:
        for mode_name, arm, res in pool.imap_unordered(worker_modadd_v2, tasks):
            results[mode_name][arm].append(res)

    keys = ["final_train_acc", "final_test_acc", "best_test_acc", "grokked_90", "grokked_95", "t_grok_90", "t_grok_95", "weight_norm"]
    ordered_arms = [a for a in ARMS_V2 if results["from_init"].get(a)]
    summaries = {m: aggregate({a: results[m][a] for a in ordered_arms}, keys) for m in ("from_init", "trap_escape")}

    print(f"\nModAdd-23 Flow-Wave v2 ({seeds} seeds, {steps} steps, exact step-matched LR & decoupled WD) | trap test_acc={[x['test_acc'] for x in traps]}")
    for mode_name in ("from_init", "trap_escape"):
        print(f"\n=== ModAdd-23: {mode_name} ===")
        print(f"{'Arm':28s} | {'Train':>6s} | {'TestAcc':>13s} | {'Best':>6s} | {'G90':>5s} | {'G95':>5s} | {'t_90':>6s} | {'t_95':>6s} | {'||W||':>6s}")
        print("-" * 102)
        for a in ordered_arms:
            s = summaries[mode_name][a]
            print(
                f"{a:28s} | {s['final_train_acc']['mean']:6.4f} | "
                f"{s['final_test_acc']['mean']:6.4f}±{s['final_test_acc']['std']:5.3f} | "
                f"{s['best_test_acc']['mean']:6.4f} | "
                f"{s['grokked_90']['mean']:5.2f} | {s['grokked_95']['mean']:5.2f} | "
                f"{s['t_grok_90']['mean']:6.0f} | {s['t_grok_95']['mean']:6.0f} | "
                f"{s['weight_norm']['mean']:6.2f}"
            )

    with open(out_path, "w") as f:
        json.dump({
            "config": {"p": p, "D": D, "H": H, "train_frac": train_frac, "steps": steps, "seeds": seeds, "base_lr": base_lr, "base_wd": base_wd},
            "elapsed_s": round(time.time() - t0, 1),
            "traps": traps,
            "summaries": summaries,
            "per_seed": {m: {a: results[m][a] for a in ordered_arms} for m in ("from_init", "trap_escape")},
        }, f, indent=2)
    print(f"\nSaved ModAdd-23 flow-wave v2 results to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
