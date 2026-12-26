#!/usr/bin/env python3
"""Track-2 Real-DNA Test of Connection Graph-Laplacian Relaxation (Singer & Wu 2012)
   and Small-World Graph-Laplacian Relaxation on 16 Tier-1 Human PDB Crystal TFs.

Extends the Track-1 Small-World Graph-Laplacian discovery (S1 +0.957, S2 +0.995, S3 +0.437,
beating both empty-graph matched WD and complete-graph K_H nulls) to real 60-bp DNA 1D CNN
motif filters W1[M1 x 4 x 12], where equivalent motif detectors live up to the DNA symmetry
group G_sym = Z_2 (reverse complement) x shift (delta in -2..+2):

  Connection Graph Laplacian (Singer & Wu 2012):
    For each pair of motif filters (m, m'), find the optimal symmetry alignment g* = (delta*, rc*)
    maximizing cosine(W1[m], T_{g}(W1[m'])). Connect (m, m') in G_+ iff aligned cosine > tau AND
    readout signs align. Then relax along the Connection Laplacian:
      W1[m] <- (1 - gamma(t)) W1[m] + gamma(t) * sum_{m'} (A_pos[m,m']/d_m) * T_{g*}(W1[m'])
    while leaving isolated/rare TF filters (d_m == 0) completely untouched!

Strict Controls (all starting from IDENTICAL 100-epoch sober Wake checkpoints):
  1. wake_plain_adamw          (continued sober baseline)
  2. wake_enc_fast_static      (prior Track-2 Test R2 leader: +0.6301)
  3. wake_enc_fast_drop_wave   (prior Track-2 SNV_r / Rare leader: +0.6274, SNV +0.492)
  4. wake_enc_fast_wd_null     (empty-graph L = I shrinkage pulse null with exact same gamma(t))
  5. wake_enc_fast_conn_lap    (Connection Graph-Laplacian relaxation on G_+^{RC-shift})
  6. wake_enc_fast_sw_conn_lap (Small-World Connection Laplacian: 0.75 G_+^{RC-shift} + 0.25 aligned expander)
  7. wake_enc_fast_rand_null   (exact topology null: random edges with random alignments & same gamma(t))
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
from typing import List, Tuple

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

ARMS = [
    "wake_plain_adamw",
    "wake_enc_fast_static",
    "wake_enc_fast_drop_wave",
    "wake_enc_fast_wd_null",
    "wake_enc_fast_conn_lap",
    "wake_enc_fast_sw_conn_lap",
    "wake_enc_fast_rand_null",
]


def transform_filter(w_flat: List[float], delta: int, rc: bool) -> List[float]:
    """Transport a 4x12 motif filter by shift delta and optional reverse complement."""
    out = [0.0] * (4 * MOTIF_W)
    for b in range(4):
        for c in range(MOTIF_W):
            if rc:
                sb = 3 - b
                sc = MOTIF_W - 1 - c
            else:
                sb = b
                sc = c
            tc = sc + delta
            if 0 <= tc < MOTIF_W:
                out[b * MOTIF_W + tc] = w_flat[sb * MOTIF_W + c]
    return out


def zero_mean_col(w_flat: List[float]) -> List[float]:
    out = list(w_flat)
    for c in range(MOTIF_W):
        mu = 0.25 * (out[0 * MOTIF_W + c] + out[1 * MOTIF_W + c] + out[2 * MOTIF_W + c] + out[3 * MOTIF_W + c])
        for b in range(4):
            out[b * MOTIF_W + c] -= mu
    return out


def filter_cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) + 1e-12
    nb = math.sqrt(sum(y * y for y in b)) + 1e-12
    return dot / (na * nb)


def best_sym_align(wa: List[float], wb: List[float]) -> Tuple[float, int, bool, List[float]]:
    best_c = -2.0; best_d = 0; best_rc = False; best_tb = wb
    for rc in (False, True):
        for delta in (-2, -1, 0, 1, 2):
            tb = transform_filter(wb, delta, rc)
            cs = filter_cosine(wa, tb)
            if cs > best_c:
                best_c = cs; best_d = delta; best_rc = rc; best_tb = tb
    return best_c, best_d, best_rc, best_tb


def apply_connection_laplacian(W1_arr, b1_arr, v1_arr, M1: int, mode: str, gamma: float, rng: random.Random):
    if gamma <= 0.0:
        return
    if mode == "wd_null":
        s = 1.0 - gamma
        for i in range(M1 * 4 * MOTIF_W):
            W1_arr[i] *= s
        return

    # Extract centered filters for alignment comparison
    raw_f = [[W1_arr[m * 4 * MOTIF_W + i] for i in range(4 * MOTIF_W)] for m in range(M1)]
    cen_f = [zero_mean_col(f) for f in raw_f]

    # Build sparse Connection Graph G_+^{RC-shift} (top-3 aligned neighbors with cos > 0.35 & same v1 sign)
    W_new = [list(f) for f in raw_f]
    b_new = [b1_arr[m] for m in range(M1)]

    if mode in ("conn_lap", "sw_conn_lap"):
        for m in range(M1):
            cands = []
            for mp_i in range(M1):
                if mp_i == m:
                    continue
                if (v1_arr[m] * v1_arr[mp_i]) < 0.0:
                    continue
                cs, d_opt, rc_opt, _ = best_sym_align(cen_f[m], cen_f[mp_i])
                if cs > 0.35:
                    cands.append((cs - 0.35, mp_i, d_opt, rc_opt))
            cands.sort(reverse=True)
            cands = cands[:3]
            if cands:
                deg = sum(x[0] for x in cands)
                g_loc = gamma if mode == "conn_lap" else 0.75 * gamma
                avg_w = [0.0] * (4 * MOTIF_W)
                avg_b = 0.0
                for wt, mp_i, d_opt, rc_opt in cands:
                    p_wt = wt / deg
                    tw = transform_filter(raw_f[mp_i], d_opt, rc_opt)
                    for i in range(4 * MOTIF_W):
                        avg_w[i] += p_wt * tw[i]
                    avg_b += p_wt * b1_arr[mp_i]
                for i in range(4 * MOTIF_W):
                    W_new[m][i] = (1.0 - g_loc) * raw_f[m][i] + g_loc * avg_w[i]
                b_new[m] = (1.0 - g_loc) * b1_arr[m] + g_loc * avg_b

    if mode in ("sw_conn_lap", "rand_null"):
        # Sparse random expander edges (degree 2): aligned transport in sw_conn_lap, random in rand_null
        g_exp = (0.25 * gamma) if mode == "sw_conn_lap" else gamma
        base_f = [list(f) for f in W_new]
        base_b = list(b_new)
        for m in range(M1):
            nbrs = rng.sample([j for j in range(M1) if j != m], 2)
            avg_w = [0.0] * (4 * MOTIF_W)
            avg_b = 0.0
            for mp_i in nbrs:
                if mode == "sw_conn_lap":
                    _, d_opt, rc_opt, _ = best_sym_align(zero_mean_col(base_f[m]), zero_mean_col(base_f[mp_i]))
                    tw = transform_filter(base_f[mp_i], d_opt, rc_opt)
                else:
                    tw = transform_filter(base_f[mp_i], rng.randint(-2, 2), rng.choice([False, True]))
                for i in range(4 * MOTIF_W):
                    avg_w[i] += 0.5 * tw[i]
                avg_b += 0.5 * base_b[mp_i]
            for i in range(4 * MOTIF_W):
                W_new[m][i] = (1.0 - g_exp) * base_f[m][i] + g_exp * avg_w[i]
            b_new[m] = (1.0 - g_exp) * base_b[m] + g_exp * avg_b

    for m in range(M1):
        for i in range(4 * MOTIF_W):
            W1_arr[m * 4 * MOTIF_W + i] = W_new[m][i]
        b1_arr[m] = b_new[m]


def worker_arm(task):
    arm, s_idx, seed, ckpt, train_seqs, train_y, test_seqs, test_y_clean, probes, panel, sleep_ep = task
    lib = load_lib()
    M1, M2 = 24, 16
    p = {k: pack_doubles(ckpt[k]) for k in ckpt}
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in p.items()}

    base_sched_arm = "wake_plain_adamw" if arm == "wake_plain_adamw" else (
        "wake_enc_fast_dropout_wave" if arm == "wake_enc_fast_drop_wave" else "wake_enc_fast_static"
    )
    sched = build_postwake_schedule(base_sched_arm, sleep_ep, base_lr=0.015)

    lap_mode = None
    if arm == "wake_enc_fast_wd_null": lap_mode = "wd_null"
    elif arm == "wake_enc_fast_conn_lap": lap_mode = "conn_lap"
    elif arm == "wake_enc_fast_sw_conn_lap": lap_mode = "sw_conn_lap"
    elif arm == "wake_enc_fast_rand_null": lap_mode = "rand_null"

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
        lap_wave = (max(0.0, 1.0 - (frac / 0.75) ** 2) * (math.sin(w_phase) ** 2)) if not sober else 0.0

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

        # Apply Connection Graph-Laplacian relaxation pulse once per epoch during Sleep phase
        if lap_mode is not None and lap_wave > 0.0:
            apply_connection_laplacian(p["W1"], p["b1"], p["v1"], M1, lap_mode, 0.06 * lap_wave, rng_lap)

    metrics = evaluate_cnn(lib, p, M1, M2, test_seqs, test_y_clean, probes, panel)
    metrics["final_train_r2"] = round(r2_eval(lib, p, M1, M2, train_seqs, train_y), 4)
    return (arm, s_idx, metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sleep-epochs", type=int, default=90)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "track2_connection_lap_results.json"))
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

    print(f"Launching {len(tasks)} Track-2 Connection Graph-Laplacian runs (jobs={args.jobs})...", flush=True)
    with mp.Pool(processes=args.jobs) as pool:
        results = pool.map(worker_arm, tasks)

    by_arm = {a: [] for a in ARMS}
    for arm, s_idx, rec in results:
        by_arm[arm].append({"seed_idx": s_idx, **rec})

    print(f"\n=== Track-2 Real-DNA Connection Graph-Laplacian Relaxation ({args.seeds} seeds, 16 Tier-1 Human PDB TFs) ===")
    print(f"{'Arm':<28} {'TrainR2':>8} {'TestR2':>15} {'SNV_r':>7} {'Clutter':>8} {'Clash_r':>8} {'Opp_r':>7} {'Rare_r':>7} {'Rare/6':>6}")
    for arm in ARMS:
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

    out = {"runs": by_arm}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
