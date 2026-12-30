#!/usr/bin/env python3
"""Track-2 Real-DNA Test of Physarum/Kirchhoff Conductance Flow & Dual Small-World Relaxation
   on 16 Tier-1 Human PDB Crystal TFs (60-bp DNA, 4,320 unseen 1-bp SNVs).

Transfers the Track-1 phase-transition breakthrough (sw_plus_physarum: S1 +0.987, S2 +0.996,
S3 +0.721/+0.774 [+225% over AdamW!], M2 5/5 grokked) directly onto real 60-bp human TF DNA
motif filters W1[M1 x 4 x 12] and interaction filters W2[M2 x M1 x 9]:

  1. Column-Group Physarum Conductance Flow on 12-bp DNA Motif Filters W1[m, :, c]:
       n_{m,c} = ||W1[m, :, c]||_2   (position-wise motif specificity norm)
       g_{m,c} = (n_{m,c} / max_{c'} n_{m,c'})^p
       W1[m, :, c] <- W1[m, :, c] * (1 - gamma(t) * (1 - g_{m,c}))
     Core motif positions (g -> 1) pay ZERO shrinkage; noisy flanking positions (g -> 0) retract
     smoothly to zero without hand-coding motif width!
  2. Edge-Group Physarum Conductance Flow on Interaction Filters W2[j, m, k]:
       Prunes weak spurious cross-motif interaction edges while conserving true 3D clash /
       opposite-groove / cooperative pairs!
  3. Matched L1 Null Control (wake_enc_fast_l1_null):
       Standard uniform L1 soft-thresholding on W1/W2 tuned to comparable edge sparsity,
       testing whether Physarum's zero-bias conductance beats plain L1 shrinkage!
  4. Dual Bipartite Synthesis (wake_enc_fast_sw_physarum & wake_enc_fast_physarum_drop):
       Combines Physarum edge-conductance flow with Small-World Connection Laplacian and
       Waved Spatial Channel Dropout!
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
    evaluate_cnn,
    agg,
)
from run_track2_closed_loop_sleep import (
    WD_BASE,
    r2_eval,
    run_sober_wake,
    build_postwake_schedule,
)
from run_track2_connection_laplacian import apply_connection_laplacian

ARMS = [
    "wake_plain_adamw",
    "wake_enc_fast_drop_wave",       # Prior Track-2 real-DNA champion (+0.6274, SNV +0.492, Rare 3.33)
    "wake_enc_fast_l1_null",         # Matched L1 soft-thresholding null (shrinks ALL positions equally!)
    "wake_enc_fast_physarum",        # Physarum column/edge conductance flow on W1 & W2 (ZERO dropout!)
    "wake_enc_fast_physarum_drop",   # Physarum conductance flow + waved spatial dropout
    "wake_enc_fast_sw_physarum",     # Dual Bipartite: Small-World Connection Lap + Physarum flow
    "wake_enc_fast_sw_phys_drop",    # Full Dual Bipartite + Waved spatial dropout
]


def apply_dna_physarum(W1_arr, W2_arr, M1: int, M2: int, gamma: float, power: float = 1.5):
    """Zero-bias Kirchhoff/Physarum conductance relaxation on W1 columns & W2 edges."""
    if gamma <= 0.0:
        return
    # 1. Column-group Physarum on each 4x12 motif filter W1[m] (preserving core bp, retracting flank noise!)
    for m in range(M1):
        base = m * 4 * MOTIF_W
        norms = []
        for c in range(MOTIF_W):
            s = 0.0
            for b in range(4):
                v = W1_arr[base + b * MOTIF_W + c]
                s += v * v
            norms.append(math.sqrt(s))
        mx = max(norms)
        if mx < 1e-9:
            continue
        inv_mx = 1.0 / mx
        for c in range(MOTIF_W):
            g = (norms[c] * inv_mx) ** power
            fac = 1.0 - gamma * (1.0 - g)
            for b in range(4):
                W1_arr[base + b * MOTIF_W + c] *= fac

    # 2. Edge-level Physarum on each Layer-2 interaction filter W2[j] (M1 * 9 edges)
    n_j = M1 * 9
    for j in range(M2):
        base = j * n_j
        mx = 0.0
        for i in range(n_j):
            a = abs(W2_arr[base + i])
            if a > mx:
                mx = a
        if mx < 1e-9:
            continue
        inv_mx = 1.0 / mx
        for i in range(n_j):
            g = (abs(W2_arr[base + i]) * inv_mx) ** power
            W2_arr[base + i] *= (1.0 - 1.2 * gamma * (1.0 - g))


def apply_dna_l1_null(W1_arr, W2_arr, M1: int, M2: int, lam: float):
    """Standard L1 soft-thresholding null (shrinks strong & weak weights alike)."""
    if lam <= 0.0:
        return
    for i in range(M1 * 4 * MOTIF_W):
        v = W1_arr[i]
        W1_arr[i] = math.copysign(max(0.0, abs(v) - lam), v)
    for i in range(M2 * M1 * 9):
        v = W2_arr[i]
        W2_arr[i] = math.copysign(max(0.0, abs(v) - 0.5 * lam), v)


def filter_sparsity(W1_arr, M1: int) -> float:
    """Mean Hoyer sparsity of column norms across the M1 12-bp motif filters."""
    sqrt_w = math.sqrt(MOTIF_W)
    tot = 0.0
    for m in range(M1):
        base = m * 4 * MOTIF_W
        norms = [math.sqrt(sum(W1_arr[base + b * MOTIF_W + c] ** 2 for b in range(4))) for c in range(MOTIF_W)]
        l1 = sum(norms)
        l2 = math.sqrt(sum(x * x for x in norms)) + 1e-12
        tot += max(0.0, min(1.0, (sqrt_w - l1 / l2) / (sqrt_w - 1.0)))
    return round(tot / M1, 4)


def worker_arm(task):
    arm, s_idx, seed, ckpt, train_seqs, train_y, test_seqs, test_y_clean, probes, panel, sleep_ep = task
    lib = load_lib()
    M1, M2 = 24, 16
    p = {k: pack_doubles(ckpt[k]) for k in ckpt}
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in p.items()}

    use_drop = arm in ("wake_enc_fast_drop_wave", "wake_enc_fast_physarum_drop", "wake_enc_fast_sw_phys_drop")
    use_phys = arm in ("wake_enc_fast_physarum", "wake_enc_fast_physarum_drop",
                       "wake_enc_fast_sw_physarum", "wake_enc_fast_sw_phys_drop")
    use_sw = arm in ("wake_enc_fast_sw_physarum", "wake_enc_fast_sw_phys_drop")
    use_l1 = (arm == "wake_enc_fast_l1_null")

    base_sched_arm = "wake_plain_adamw" if arm == "wake_plain_adamw" else (
        "wake_enc_fast_dropout_wave" if use_drop else "wake_enc_fast_static"
    )
    sched = build_postwake_schedule(base_sched_arm, sleep_ep, base_lr=0.015)

    N = len(train_seqs)
    rng_shuf = random.Random(seed + 19999)
    rng_lap = random.Random(seed + 77777)
    step_t = 0
    gb0 = ctypes.c_double(0.0)

    for ep in range(sleep_ep):
        c = sched[ep]
        frac = ep / max(1.0, float(sleep_ep - 1))
        sober = frac >= 0.75
        w_phase = (frac / 0.75) * 4.0 * PI if not sober else 0.0
        wave = (max(0.0, 1.0 - (frac / 0.75) ** 2) * (math.sin(w_phase) ** 2)) if not sober else 0.0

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

        if wave > 0.0:
            if use_phys:
                apply_dna_physarum(p["W1"], p["W2"], M1, M2, 0.08 * wave, power=1.5)
            if use_l1:
                apply_dna_l1_null(p["W1"], p["W2"], M1, M2, 0.012 * wave)
            if use_sw:
                apply_connection_laplacian(p["W1"], p["b1"], p["v1"], M1, "sw_conn_lap", 0.03 * wave, rng_lap)

    metrics = evaluate_cnn(lib, p, M1, M2, test_seqs, test_y_clean, probes, panel)
    metrics["final_train_r2"] = round(r2_eval(lib, p, M1, M2, train_seqs, train_y), 4)
    metrics["motif_col_sparsity"] = filter_sparsity(p["W1"], M1)
    return (arm, s_idx, metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sleep-epochs", type=int, default=90)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "track2_physarum_sw_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    ensure_compiled()
    lib = load_lib()
    panel = load_tfin3d_panel()
    probes = generate_mechanistic_probes(panel, seed=99991)

    tasks = []
    for s_idx in range(args.seeds):
        seed = 1000 + s_idx * 137
        tr_s, tr_y, _, _ = generate_dataset(panel, 800, seed=seed, noise_std=0.08)
        va_s, _, va_y, _ = generate_dataset(panel, 200, seed=seed + 30000, noise_std=0.0)
        te_s, _, te_y_clean, _ = generate_dataset(panel, 240, seed=seed + 50000, noise_std=0.0)
        ckpt, winfo = run_sober_wake(lib, tr_s, tr_y, va_s, va_y, seed=seed, max_wake_ep=100)
        print(f"[Wake seed {s_idx}] ep={winfo['trig_ep']} tr_R2={winfo['wake_train_r2']:+.4f} va_R2={winfo['wake_val_r2']:+.4f}", flush=True)
        for arm in ARMS:
            tasks.append((arm, s_idx, seed, ckpt, tr_s, tr_y, te_s, te_y_clean, probes, panel, args.sleep_epochs))

    print(f"Launching {len(tasks)} Track-2 Real-DNA Physarum + Dual Small-World runs (jobs={args.jobs})...", flush=True)
    with mp.Pool(processes=args.jobs) as pool:
        results = pool.map(worker_arm, tasks)

    by_arm = {a: [] for a in ARMS}
    for arm, s_idx, rec in results:
        by_arm[arm].append({"seed_idx": s_idx, **rec})

    print(f"\n=== Track-2 Real-DNA Physarum Conductance & Dual Small-World ({args.seeds} seeds, 16 Tier-1 Human PDB TFs) ===")
    print(f"{'Arm':<28} {'TestR2':>15} {'SNV_r':>7} {'Clutter':>8} {'Clash_r':>8} {'Opp_r':>7} {'Rare_r':>7} {'Rare/6':>6} {'ColSp':>6}")
    for arm in ARMS:
        rows = by_arm[arm]
        mr2, sr2 = agg(rows, "test_r2")
        msnv, _ = agg(rows, "snv_r")
        mcl, _ = agg(rows, "flank_clutter")
        mch, _ = agg(rows, "clash_r")
        mop, _ = agg(rows, "opp_r")
        mrr, _ = agg(rows, "rare_r")
        mrf, _ = agg(rows, "rare_found")
        msp, _ = agg(rows, "motif_col_sparsity")
        print(f"{arm:<28} {mr2:+.4f} +/- {sr2:.3f} {msnv:+.4f} {mcl:8.4f} {mch:+.4f} {mop:+.4f} {mrr:+.4f} {mrf:6.2f} {msp:6.3f}")

    with open(args.out, "w") as f:
        json.dump({"runs": by_arm}, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
