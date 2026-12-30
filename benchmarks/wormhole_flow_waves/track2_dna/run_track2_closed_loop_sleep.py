#!/usr/bin/env python3
"""Track-2 Real-DNA Closed-Loop (State-Triggered) Wake -> Flow-Wave Sleep -> Sober Test.

Tests the exact hypothesis from the Track-1/Track-2 scope-boundary analysis:
  1. Sober Wake phase: train RC-CNN with plain AdamW (p=0, symmetric LR) until state trigger
     fires (train_R2 >= 0.55 AND generalization gap train_R2 - val_R2 >= 0.08, capped at 100 ep).
  2. Post-Wake Sleep -> Sober phase (90 epochs) from that IDENTICAL Wake checkpoint across 7
     strictly confound-controlled arms (exact matched mean LR, per-layer cumulative WD, and
     mean(p_drop) == 0.1800 across all dropout arms).
  3. Evaluated on held-out Test set + 4,320 unseen 1-bp SNV VEP probes, neutral flank clutter,
     3D clash, opposite-groove, exceptions, 3-TF cascade, and 6 unannotated rare human TFs.
     (Validation set used strictly for trigger monitoring; Test & probes strictly untouched!)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from typing import List

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi
sys.path.insert(0, THIS_DIR)

from track2_data import (
    MOTIF_W,
    load_tfin3d_panel,
    generate_dataset,
    generate_mechanistic_probes,
)
from run_track2_dna_flowwave import (
    ensure_compiled,
    load_lib,
    pack_seqs,
    pack_doubles,
    normalize_pdrop,
    evaluate_cnn,
    agg,
)

ARMS = [
    "wake_plain_adamw",
    "wake_dropout_const",
    "wake_dropout_anneal",
    "wake_dropout_wave",
    "wake_enc_fast_static",
    "wake_enc_fast_dropout_wave",
    "wake_oop_enc_first_wave",
]

TARGET_MEAN_PDROP = 0.18
WD_BASE = {"W1": 0.005, "b1": 0.0, "W2": 0.008, "b2": 0.0, "v1": 0.004, "v2": 0.004, "b0": 0.0}


def r2_eval(lib, p, M1, M2, seqs, y) -> float:
    n = len(seqs)
    yp = (ctypes.c_double * n)()
    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    gb0 = ctypes.c_double(0.0)
    lib.cnn_flowwave_eval_grad(
        n, M1, M2, pack_seqs(seqs), null_d,
        p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
        0.0, 1, 0, yp, null_d, null_d, null_d, null_d, null_d, null_d, ctypes.byref(gb0),
    )
    mse = sum((a - b) ** 2 for a, b in zip(yp, y)) / n
    my = sum(y) / n
    var = sum((b - my) ** 2 for b in y) / n
    return 1.0 - mse / max(1e-12, var)


def run_sober_wake(lib, train_seqs, train_y, val_seqs, val_y, seed: int, max_wake_ep: int = 100):
    """Train sober plain AdamW until state trigger: train_R2 >= 0.55 and (train_R2 - val_R2) >= 0.08."""
    M1, M2 = 24, 16
    rng = random.Random(seed + 42)
    p = {
        "W1": pack_doubles([rng.gauss(0.0, 0.45) for _ in range(M1 * 4 * MOTIF_W)]),
        "b1": pack_doubles([-1.6] * M1),
        "W2": pack_doubles([rng.gauss(0.0, 0.12) for _ in range(M2 * M1 * 9)]),
        "b2": pack_doubles([0.0] * M2),
        "v1": pack_doubles([rng.gauss(0.0, 0.25) for _ in range(M1)]),
        "v2": pack_doubles([rng.gauss(0.0, 0.10) for _ in range(M2)]),
        "b0": pack_doubles([-0.2]),
    }
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    rng_shuf = random.Random(seed + 8888)
    N = len(train_seqs)
    step_t = 0
    gb0 = ctypes.c_double(0.0)
    trig_ep = max_wake_ep
    tr_r2 = 0.0; va_r2 = 0.0

    for ep in range(1, max_wake_ep + 1):
        order = list(range(N))
        rng_shuf.shuffle(order)
        for start in range(0, N, 128):
            step_t += 1
            idx = order[start:start + 128]; nb = len(idx)
            yp = (ctypes.c_double * nb)()
            lib.cnn_flowwave_eval_grad(
                nb, M1, M2, pack_seqs([train_seqs[i] for i in idx]), pack_doubles([train_y[i] for i in idx]),
                p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                0.0, 1, 1, yp, g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0),
            )
            g["b0"][0] = gb0.value
            for k in p:
                lib.adamw_vec_step(len(p[k]), p[k], g[k], m[k], v[k], 0.02, WD_BASE[k], 0.9, 0.999, 1e-8, step_t)
        if ep >= 60 and ep % 10 == 0:
            tr_r2 = r2_eval(lib, p, M1, M2, train_seqs, train_y)
            va_r2 = r2_eval(lib, p, M1, M2, val_seqs, val_y)
            if tr_r2 >= 0.55 and (tr_r2 - va_r2) >= 0.08:
                trig_ep = ep
                break
    else:
        tr_r2 = r2_eval(lib, p, M1, M2, train_seqs, train_y)
        va_r2 = r2_eval(lib, p, M1, M2, val_seqs, val_y)

    ckpt = {k: list(p[k]) for k in p}
    return ckpt, {"trig_ep": trig_ep, "wake_train_r2": round(tr_r2, 4), "wake_val_r2": round(va_r2, 4)}


def build_postwake_schedule(arm: str, epochs: int, base_lr: float = 0.015) -> List[dict]:
    cos_base = [0.25 + 0.75 * 0.5 * (1.0 + math.cos(PI * ep / max(1, epochs))) for ep in range(epochs)]
    mean_cos = sum(cos_base) / epochs
    raw_lre, raw_lrd, raw_p = [], [], []
    for ep in range(epochs):
        frac = ep / max(1.0, float(epochs - 1))
        sober = frac >= 0.75
        w_phase = (frac / 0.75) * 4.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        c2 = math.cos(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.75) ** 2) if not sober else 0.0
        cb = cos_base[ep]

        lre = cb; lrd = cb; pd = 0.0
        if arm == "wake_plain_adamw":
            pass
        elif arm == "wake_dropout_const":
            pd = 1.0
        elif arm == "wake_dropout_anneal":
            pd = env
        elif arm == "wake_dropout_wave":
            pd = env * s2
        elif arm == "wake_enc_fast_static":
            lre = 1.55 * cb; lrd = 0.45 * cb
        elif arm == "wake_enc_fast_dropout_wave":
            lre = 1.55 * cb; lrd = 0.45 * cb; pd = env * s2
        elif arm == "wake_oop_enc_first_wave":
            if not sober:
                lre = cb * (0.25 + 2.25 * c2)
                lrd = cb * (0.25 + 2.25 * s2)
            else:
                lre = cb * 0.70; lrd = cb * 0.70
        else:
            raise ValueError(arm)

        raw_lre.append(lre); raw_lrd.append(lrd); raw_p.append(pd)

    p_drops = normalize_pdrop(raw_p, TARGET_MEAN_PDROP, cap=0.65) if any(x > 0.0 for x in raw_p) else [0.0] * epochs

    m_avg = sum(0.5 * (raw_lre[i] + raw_lrd[i]) for i in range(epochs)) / epochs
    raw_lre = [x * (mean_cos / m_avg) for x in raw_lre]
    raw_lrd = [x * (mean_cos / m_avg) for x in raw_lrd]
    me = sum(raw_lre) / epochs
    md = sum(raw_lrd) / epochs
    wde_mult = mean_cos / me
    wdd_mult = mean_cos / md

    assert abs(sum(0.5 * (raw_lre[i] + raw_lrd[i]) for i in range(epochs)) / epochs - mean_cos) < 1e-9
    assert abs(sum(raw_lre[i] * wde_mult for i in range(epochs)) / epochs - mean_cos) < 1e-9
    assert abs(sum(raw_lrd[i] * wdd_mult for i in range(epochs)) / epochs - mean_cos) < 1e-9

    return [
        {"lr_enc": base_lr * raw_lre[i], "lr_dec": base_lr * raw_lrd[i],
         "wde_mult": wde_mult, "wdd_mult": wdd_mult, "p_drop": p_drops[i]}
        for i in range(epochs)
    ]


def worker_postwake(task):
    arm, s_idx, seed, ckpt, train_seqs, train_y, test_seqs, test_y_clean, probes, panel, sleep_ep = task
    lib = load_lib()
    M1, M2 = 24, 16
    p = {k: pack_doubles(ckpt[k]) for k in ckpt}
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in p.items()}

    sched = build_postwake_schedule(arm, sleep_ep, base_lr=0.015)
    N = len(train_seqs)
    rng_shuf = random.Random(seed + 19999)
    step_t = 0
    gb0 = ctypes.c_double(0.0)

    for ep in range(sleep_ep):
        c = sched[ep]
        order = list(range(N))
        rng_shuf.shuffle(order)
        for start in range(0, N, 128):
            step_t += 1
            idx = order[start:start + 128]; nb = len(idx)
            yp = (ctypes.c_double * nb)()
            lib.cnn_flowwave_eval_grad(
                nb, M1, M2, pack_seqs([train_seqs[i] for i in idx]), pack_doubles([train_y[i] for i in idx]),
                p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                c["p_drop"], (seed + 1) * 100003 + step_t * 37, 1, yp,
                g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0),
            )
            g["b0"][0] = gb0.value
            for k in ("W1", "b1"):
                lib.adamw_vec_step(len(p[k]), p[k], g[k], m[k], v[k],
                                   c["lr_enc"], WD_BASE[k] * c["wde_mult"], 0.9, 0.999, 1e-8, step_t)
            for k in ("W2", "b2", "v1", "v2", "b0"):
                lib.adamw_vec_step(len(p[k]), p[k], g[k], m[k], v[k],
                                   c["lr_dec"], WD_BASE[k] * c["wdd_mult"], 0.9, 0.999, 1e-8, step_t)

    metrics = evaluate_cnn(lib, p, M1, M2, test_seqs, test_y_clean, probes, panel)
    metrics["final_train_r2"] = round(r2_eval(lib, p, M1, M2, train_seqs, train_y), 4)
    return (arm, s_idx, metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sleep-epochs", type=int, default=90)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "track2_closed_loop_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    ensure_compiled()
    lib = load_lib()
    panel = load_tfin3d_panel()
    probes = generate_mechanistic_probes(panel, seed=99991)

    wake_logs = []
    wake_eval_rows = []
    tasks = []
    for s_idx in range(args.seeds):
        seed = 1000 + s_idx * 137
        tr_s, tr_y, _, _ = generate_dataset(panel, 800, seed=seed, noise_std=0.08)
        va_s, _, va_y, _ = generate_dataset(panel, 200, seed=seed + 30000, noise_std=0.0)
        te_s, _, te_y_clean, _ = generate_dataset(panel, 240, seed=seed + 50000, noise_std=0.0)
        ckpt, winfo = run_sober_wake(lib, tr_s, tr_y, va_s, va_y, seed=seed, max_wake_ep=100)
        w_p = {k: pack_doubles(ckpt[k]) for k in ckpt}
        w_eval = evaluate_cnn(lib, w_p, 24, 16, te_s, te_y_clean, probes, panel)
        w_eval["final_train_r2"] = winfo["wake_train_r2"]
        wake_logs.append({"seed_idx": s_idx, **winfo, "wake_test_r2": w_eval["test_r2"]})
        wake_eval_rows.append({"seed_idx": s_idx, **w_eval})
        print(f"[Wake seed {s_idx}] triggered ep={winfo['trig_ep']} train_R2={winfo['wake_train_r2']:+.4f} "
              f"val_R2={winfo['wake_val_r2']:+.4f} test_R2={w_eval['test_r2']:+.4f} clutter={w_eval['flank_clutter']:.4f}", flush=True)
        for arm in ARMS:
            tasks.append((arm, s_idx, seed, ckpt, tr_s, tr_y, te_s, te_y_clean, probes, panel, args.sleep_epochs))

    print(f"Launching {len(tasks)} post-wake Sleep->Sober runs (jobs={args.jobs})...", flush=True)
    with mp.Pool(processes=args.jobs) as pool:
        results = pool.map(worker_postwake, tasks)

    by_arm = {"wake_checkpoint_epT": wake_eval_rows}
    for a in ARMS:
        by_arm[a] = []
    for arm, s_idx, rec in results:
        by_arm[arm].append({"seed_idx": s_idx, **rec})

    print(f"\n=== Track-2 Real-DNA Closed-Loop Wake -> Flow-Wave Sleep -> Sober ({args.seeds} seeds, {args.sleep_epochs} post-wake ep) ===")
    print(f"{'Arm':<28} {'TrainR2':>8} {'TestR2':>15} {'SNV_r':>7} {'Clutter':>8} {'Clash_r':>8} {'Opp_r':>7} {'Rare_r':>7} {'Rare/6':>6}")
    for arm in ["wake_checkpoint_epT"] + ARMS:
        rows = by_arm[arm]
        mtr, _ = agg(rows, "final_train_r2")
        mr2, sr2 = agg(rows, "test_r2")
        msnv, _ = agg(rows, "snv_r")
        mcl, _ = agg(rows, "flank_clutter")
        mch, _ = agg(rows, "clash_r")
        mop, _ = agg(rows, "opp_r")
        mrr, _ = agg(rows, "rare_r")
        mrf, _ = agg(rows, "rare_found")
        print(f"{arm:<28} {mtr:+8.4f} {mr2:+.4f} +/- {sr2:.3f} {msnv:+.4f} {mcl:8.4f} {mch:+.4f} {mop:+.4f} {mrr:+.4f} {mrf:6.2f}")

    out = {"wake_logs": wake_logs, "target_mean_pdrop": TARGET_MEAN_PDROP, "runs": by_arm}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
