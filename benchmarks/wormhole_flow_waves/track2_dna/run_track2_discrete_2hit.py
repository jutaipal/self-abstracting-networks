#!/usr/bin/env python3
"""Track-2 Real-DNA Test of Discrete Two-Pass 2-Hit Coincidence Detection & Zero-Bias Proximal Physarum
   on 16 Tier-1 Human PDB Crystal TFs (60-bp DNA, 4,320 unseen 1-bp SNVs).

Tests our exact discrete 2-hit hypothesis directly on real 60-bp human TF DNA sequences:
  - Split each minibatch into two disjoint passes (Pass A, Pass B) -> g^(A), g^(B).
  - Discrete 2-Hit Coincidence Gate:
      * If sign(g^(A)) == sign(g^(B)): 2-hit confirmed hypothesis -> full update passes!
      * If sign(g^(A)) != sign(g^(B)): 1-hit conflict (flank noise) -> gate update to 0 and
        optionally apply targeted proximal retraction ONLY on unconfirmed 1-hit weights!
  - Zero-Bias Proximal Physarum on 12-bp DNA motif columns & Layer-2 interaction edges:
      w <- sign(w) * max(0, |w| - lam(t) * (1 - g))
    Exact 0.0000 dead-zone on noisy flanking columns (g -> 0), ZERO threshold on core motif
    columns (g -> 1)!

Directly compared from IDENTICAL 100-epoch sober Wake checkpoints against our recorded
Track-2 best performers (wake_plain_adamw, wake_enc_fast_drop_wave, wake_enc_fast_physarum_drop).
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
from run_track2_physarum_sw import filter_sparsity

ARMS = [
    "wake_plain_adamw",              # Baseline (+0.5710, SNV +0.426, Clutter 0.209, Rare/6 2.67)
    "wake_enc_fast_drop_wave",       # Recorded Rare/6 champ (+0.6274, SNV +0.492, Rare/6 3.33)
    "wake_enc_fast_prox_phys",       # Zero-Bias Proximal Physarum (zero dropout!)
    "wake_twopass_2hit_only",        # Pure Discrete Two-Pass 2-Hit Coincidence Detection (zero L1/drop!)
    "wake_twopass_2hit_prox_phys",   # Discrete Two-Pass 2-Hit + Zero-Bias Proximal Physarum (zero drop!)
    "wake_twopass_2hit_prox_drop",   # Discrete Two-Pass 2-Hit + Zero-Bias Prox-Phys + Waved Dropout
]


def apply_dna_prox_physarum(W1_arr, W2_arr, M1: int, M2: int, lam: float, power: float = 1.5):
    """Zero-bias Proximal Physarum: exact 0.0000 dead-zone on noisy flanking columns/edges,
       ZERO threshold on each filter's strong core positions (1 - g_max == 0)."""
    if lam <= 0.0:
        return
    for m in range(M1):
        base = m * 4 * MOTIF_W
        norms = [math.sqrt(sum(W1_arr[base + b * MOTIF_W + c] ** 2 for b in range(4))) for c in range(MOTIF_W)]
        mx = max(norms)
        if mx < 1e-9:
            continue
        inv_mx = 1.0 / mx
        for c in range(MOTIF_W):
            nc = norms[c]
            if nc < 1e-12:
                continue
            g = (nc * inv_mx) ** power
            thr = lam * (1.0 - g)
            scale = max(0.0, nc - thr) / nc
            for b in range(4):
                W1_arr[base + b * MOTIF_W + c] *= scale

    n_j = M1 * 9
    for j in range(M2):
        base = j * n_j
        mx = max(abs(W2_arr[base + i]) for i in range(n_j))
        if mx < 1e-9:
            continue
        inv_mx = 1.0 / mx
        for i in range(n_j):
            v = W2_arr[base + i]
            g = (abs(v) * inv_mx) ** power
            thr = 0.5 * lam * (1.0 - g)
            W2_arr[base + i] = math.copysign(max(0.0, abs(v) - thr), v)


def merge_twopass_dna(g_out, gA, gB, W_arr, n_len: int, conflict_shrink: float, do_shrink: bool):
    """Discrete 2-Hit Coincidence Gate across Pass A and Pass B."""
    for i in range(n_len):
        a = gA[i]; b = gB[i]
        if a * b > 0.0:
            g_out[i] = 0.5 * (a + b)
        else:
            g_out[i] = 0.0
            if do_shrink and conflict_shrink > 0.0:
                v = W_arr[i]
                W_arr[i] = math.copysign(max(0.0, abs(v) - conflict_shrink), v)


def worker_arm(task):
    arm, s_idx, seed, ckpt, train_seqs, train_y, test_seqs, test_y_clean, probes, panel, sleep_ep = task
    lib = load_lib()
    M1, M2 = 24, 16
    p = {k: pack_doubles(ckpt[k]) for k in ckpt}
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    gA = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    gB = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in p.items()}

    use_drop = arm in ("wake_enc_fast_drop_wave", "wake_twopass_2hit_prox_drop")
    use_prox = arm in ("wake_enc_fast_prox_phys", "wake_twopass_2hit_prox_phys", "wake_twopass_2hit_prox_drop")
    use_twopass = arm in ("wake_twopass_2hit_only", "wake_twopass_2hit_prox_phys", "wake_twopass_2hit_prox_drop")

    base_sched_arm = "wake_plain_adamw" if arm == "wake_plain_adamw" else (
        "wake_enc_fast_dropout_wave" if use_drop else "wake_enc_fast_static"
    )
    sched = build_postwake_schedule(base_sched_arm, sleep_ep, base_lr=0.015)

    N = len(train_seqs)
    rng_shuf = random.Random(seed + 19999)
    step_t = 0
    gb0 = ctypes.c_double(0.0); gb0A = ctypes.c_double(0.0); gb0B = ctypes.c_double(0.0)

    for ep in range(sleep_ep):
        c = sched[ep]
        frac = ep / max(1.0, float(sleep_ep - 1))
        sober = frac >= 0.75
        w_phase = (frac / 0.75) * 4.0 * PI if not sober else 0.0
        wave = (max(0.0, 1.0 - (frac / 0.75) ** 2) * (math.sin(w_phase) ** 2)) if not sober else 0.0

        order = list(range(N))
        rng_shuf.shuffle(order)
        # Use batch_size=200 for two-pass so each pass has 100 DNA sequences (low-variance 2-hit test!)
        bs = 200 if (use_twopass and not sober) else 128
        for start in range(0, N, bs):
            step_t += 1
            idx = order[start:start + bs]
            nb = len(idx)
            if use_twopass and (not sober) and nb >= 8:
                mid = nb // 2
                ia, ib = idx[:mid], idx[mid:]
                ypA = (ctypes.c_double * len(ia))(); ypB = (ctypes.c_double * len(ib))()
                lib.cnn_flowwave_eval_grad(
                    len(ia), M1, M2, pack_seqs([train_seqs[i] for i in ia]), pack_doubles([train_y[i] for i in ia]),
                    p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                    c["p_drop"], (seed + 1) * 100003 + step_t * 37, 1, ypA,
                    gA["W1"], gA["b1"], gA["W2"], gA["b2"], gA["v1"], gA["v2"], ctypes.byref(gb0A),
                )
                lib.cnn_flowwave_eval_grad(
                    len(ib), M1, M2, pack_seqs([train_seqs[i] for i in ib]), pack_doubles([train_y[i] for i in ib]),
                    p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                    c["p_drop"], (seed + 1) * 100003 + step_t * 37 + 13, 1, ypB,
                    gB["W1"], gB["b1"], gB["W2"], gB["b2"], gB["v1"], gB["v2"], ctypes.byref(gb0B),
                )
                gA["b0"][0] = gb0A.value; gB["b0"][0] = gb0B.value
                c_sh = (0.0025 * wave) if arm == "wake_twopass_2hit_only" else (0.0012 * wave)
                for k in p:
                    merge_twopass_dna(g[k], gA[k], gB[k], p[k], len(p[k]), c_sh, do_shrink=(k in ("W1", "W2")))
            else:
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

        if use_prox and wave > 0.0:
            apply_dna_prox_physarum(p["W1"], p["W2"], M1, M2, 0.035 * wave, power=1.5)

    metrics = evaluate_cnn(lib, p, M1, M2, test_seqs, test_y_clean, probes, panel)
    metrics["final_train_r2"] = round(r2_eval(lib, p, M1, M2, train_seqs, train_y), 4)
    metrics["motif_col_sparsity"] = filter_sparsity(p["W1"], M1)
    return (arm, s_idx, metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sleep-epochs", type=int, default=90)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "track2_discrete_2hit_results.json"))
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

    print(f"Launching {len(tasks)} Track-2 Real-DNA Discrete 2-Hit & Proximal-Physarum runs (jobs={args.jobs})...", flush=True)
    with mp.Pool(processes=args.jobs) as pool:
        results = pool.map(worker_arm, tasks)

    by_arm = {a: [] for a in ARMS}
    for arm, s_idx, rec in results:
        by_arm[arm].append({"seed_idx": s_idx, **rec})

    print(f"\n=== Track-2 Real-DNA Discrete 2-Hit Coincidence & Zero-Bias Proximal Physarum ({args.seeds} seeds) ===")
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
