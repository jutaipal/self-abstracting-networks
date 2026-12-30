#!/usr/bin/env python3
"""
Track-2 Cortical Minicolumn (M1 = 64, M1/K = 4.0) Synthesis Pilot (5 Seeds):
Directly tests whether combining our top overnight runners-up at M1 = 64 can break
the accuracy-vs-rare trade-off (simultaneously achieving Test R^2 >= 0.68, SNV r >= 0.53,
AND Rare/6 >= 3.60):
  1. `wake_enc_fast_physarum_drop`        (Overnight #1 Test R^2=+0.6806, SNV=+0.5311, Rare/6=2.60)
  2. `wake_enc_fast_sw_2hit_prox_drop`    (Overnight #1 Rare/6=3.60, Clash=+0.2922, Test R^2=+0.6661)
  3. `wake_m64_physarum_2hit_drop`        (NEW! Full-strength Physarum lam=0.08 + 2-hit shielding + DropWave)
  4. `wake_m64_physarum_2hit_lat_drop`    (NEW! + Waved Spatial Lateral Inhibitory Feedback)
  5. `wake_m64_sw_physarum_2hit_drop`     (NEW! Full-strength Physarum lam=0.08 + 2-hit shielding + SW ConnLap + DropWave)
  6. `wake_m64_sw_physarum_2hit_lat_drop` (NEW! All 4 winning mechanisms combined!)
"""

from __future__ import annotations

import ctypes
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TRACK2_DIR = os.path.join(THIS_DIR, "track2_dna")
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, TRACK2_DIR)

from run_flowvar_and_phase_study import agg
from run_graph_wave_relax_study import ensure_compiled as ensure_gw_compiled, load_gw_lib
from run_overnight_master import (
    ensure_ov_compiled, load_ov_lib, run_wake_width, evaluate_cnn_ov, r2_eval_ov,
    apply_twohalf_dna_2hit_prox,
)
from track2_data import MOTIF_W, load_tfin3d_panel, generate_dataset, generate_mechanistic_probes
from run_track2_dna_flowwave import pack_seqs, pack_doubles
from run_track2_closed_loop_sleep import WD_BASE, build_postwake_schedule
from run_track2_physarum_sw import apply_dna_physarum

PI = math.pi
ARMS = [
    "wake_enc_fast_physarum_drop",
    "wake_enc_fast_sw_2hit_prox_drop",
    "wake_m64_physarum_2hit_drop",
    "wake_m64_physarum_2hit_lat_drop",
    "wake_m64_sw_physarum_2hit_drop",
    "wake_m64_sw_physarum_2hit_lat_drop",
]


def worker(task):
    M1, M2, arm, s_idx, seed, ckpt, train_seqs, train_y, test_seqs, test_y_clean, probes, panel, sleep_ep = task
    ov = load_ov_lib(); gw = load_gw_lib()
    p = {k: pack_doubles(ckpt[k]) for k in ckpt}
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    gA = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    gB = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in p.items()}

    sched = build_postwake_schedule("wake_enc_fast_dropout_wave", sleep_ep, base_lr=0.015)
    use_sw = arm in ("wake_enc_fast_sw_2hit_prox_drop", "wake_m64_sw_physarum_2hit_drop", "wake_m64_sw_physarum_2hit_lat_drop")
    use_lat = arm in ("wake_m64_physarum_2hit_lat_drop", "wake_m64_sw_physarum_2hit_lat_drop")
    use_full_2hit = arm in ("wake_m64_physarum_2hit_drop", "wake_m64_physarum_2hit_lat_drop",
                            "wake_m64_sw_physarum_2hit_drop", "wake_m64_sw_physarum_2hit_lat_drop")

    N = len(train_seqs); rng_shuf = random.Random(seed + 19999); rng_h = random.Random(seed + 33333)
    step_t = 0; gb0 = ctypes.c_double(0.0)

    for ep in range(sleep_ep):
        c = sched[ep]
        frac = ep / max(1.0, float(sleep_ep - 1))
        sober = frac >= 0.75
        u = (frac / 0.75) if not sober else 1.0
        env = max(0.0, 1.0 - u * u) if not sober else 0.0
        wave = (env * (math.sin(u * 4.0 * PI) ** 2)) if not sober else 0.0
        lat_g = (1.35 * wave) if use_lat else 0.0

        order = list(range(N)); rng_shuf.shuffle(order)
        for start in range(0, N, 128):
            step_t += 1
            idx = order[start:start + 128]; nb = len(idx)
            yp = (ctypes.c_double * nb)()
            ov.cnn_ov_eval_grad(nb, M1, M2, pack_seqs([train_seqs[i] for i in idx]), pack_doubles([train_y[i] for i in idx]),
                                p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                                c["p_drop"], 0.0, 0.0, lat_g, (seed + 1) * 100003 + step_t * 37, 1, yp,
                                g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0))
            g["b0"][0] = gb0.value
            for k in ("W1", "b1"):
                gw.adamw_gw_step(len(p[k]), p[k], g[k], m[k], v[k], c["lr_enc"], WD_BASE[k] * c["wde_mult"], 0.9, 0.999, 1e-8, step_t)
            for k in ("W2", "b2", "v1", "v2", "b0"):
                gw.adamw_gw_step(len(p[k]), p[k], g[k], m[k], v[k], c["lr_dec"], WD_BASE[k] * c["wdd_mult"], 0.9, 0.999, 1e-8, step_t)

        if wave > 0.0:
            if arm == "wake_enc_fast_physarum_drop":
                apply_dna_physarum(p["W1"], p["W2"], M1, M2, 0.08 * wave, power=1.5)
            elif arm == "wake_enc_fast_sw_2hit_prox_drop":
                if ep % 2 == 0:
                    apply_twohalf_dna_2hit_prox(ov, p, gA, gB, M1, M2, train_seqs, train_y, rng_h, 0.055 * wave)
            elif use_full_2hit:
                # Full-strength 0.10*wave every epoch (2-hit shielded so rare TFs stay intact while flanks get crushed!)
                apply_twohalf_dna_2hit_prox(ov, p, gA, gB, M1, M2, train_seqs, train_y, rng_h, 0.095 * wave)
            if use_sw:
                ov.dna_sw_conn_laplacian(M1, p["W1"], p["b1"], p["v1"], 0.045 * wave, 0.25, (seed + 7) * 99991 + ep * 13)

    metrics = evaluate_cnn_ov(ov, p, M1, M2, test_seqs, test_y_clean, probes, panel)
    metrics["final_train_r2"] = round(r2_eval_ov(ov, p, M1, M2, train_seqs, train_y), 4)
    return (arm, s_idx, metrics)


def main():
    t0 = time.time()
    ensure_ov_compiled(); ensure_gw_compiled()
    ov = load_ov_lib(); gw = load_gw_lib()
    panel = load_tfin3d_panel()
    probes = generate_mechanistic_probes(panel, seed=99991)

    tasks = []
    wake_logs = []
    for s_idx in range(5):
        seed = 1000 + s_idx * 137
        tr_s, tr_y, _, _ = generate_dataset(panel, 800, seed=seed, noise_std=0.08)
        va_s, _, va_y, _ = generate_dataset(panel, 200, seed=seed + 30000, noise_std=0.0)
        te_s, _, te_y, _ = generate_dataset(panel, 240, seed=seed + 50000, noise_std=0.0)
        ckpt, winfo = run_wake_width(ov, gw, 64, 16, tr_s, tr_y, va_s, va_y, seed=seed, max_ep=110)
        wake_logs.append({"seed_idx": s_idx, **winfo})
        print(f"[M64 Wake seed {s_idx}] {winfo}", flush=True)
        for arm in ARMS:
            tasks.append((64, 16, arm, s_idx, seed, ckpt, tr_s, tr_y, te_s, te_y, probes, panel, 90))

    with mp.Pool(6) as pool:
        res = pool.map(worker, tasks)

    by_arm = {}
    for arm, s_idx, rec in res:
        by_arm.setdefault(arm, []).append({"seed_idx": s_idx, **rec})

    print("\n=== M1=64 CORTICAL MINICOLUMN SYNTHESIS (5 Seeds) ===", flush=True)
    for arm in ARMS:
        rows = by_arm[arm]
        mte, ste = agg(rows, "test_r2"); msnv, _ = agg(rows, "snv_r"); mcl, _ = agg(rows, "flank_clutter")
        mch, _ = agg(rows, "clash_r"); mop, _ = agg(rows, "opp_r"); mrr, _ = agg(rows, "rare_r")
        mrf, _ = agg(rows, "rare_found"); msp, _ = agg(rows, "motif_col_sparsity")
        print(f"{arm:35s} | R2={mte:+.4f}±{ste:.3f} | SNV={msnv:+.4f} | Clut={mcl:.4f} | Clash={mch:+.4f} | Opp={mop:+.4f} | Rare_r={mrr:+.4f} | Rare/6={mrf:.2f} | ColSp={msp:.3f}", flush=True)

    out_p = os.path.join(THIS_DIR, "overnight_results", "m64_synthesis_results.json")
    with open(out_p, "w") as f:
        json.dump({"wake_logs": wake_logs, "results": by_arm, "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
    print(f"Saved -> {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
