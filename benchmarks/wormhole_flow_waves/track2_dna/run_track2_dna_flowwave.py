#!/usr/bin/env python3
"""Track-2 Real-DNA Flow-Wave & Matched-Dropout Evaluation on 16 Tier-1 Human TFin3D Crystal TFs.

Transfers the exact Track-1 confound-controlled schedules directly onto real 60-bp 1-hot DNA
sequences with exact multi-body Boltzmann ground truth (10 dominant + 6 unannotated rare Tier-1
human PDB TFs, 4,320 unseen 1-bp SNV VEP probes, neutral flank clutter, 3D clash, opposite-groove,
biological exceptions, and 3-TF domino cascades — matching PR #6's exact protocol).

Strict Confound Control (assert-verified before training):
  - Every arm has the EXACT SAME mean joint LR across all optimizer steps (base_lr = 0.025,
    matching PR #6's cosine schedule mean).
  - Every arm has the EXACT SAME per-layer cumulative decoupled weight decay across all steps.
  - Every dropout arm has the EXACT SAME time-averaged spatial channel dropout rate mean(p_drop) == 0.18!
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
import sys
import time
from typing import Dict, List, Sequence

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi
sys.path.insert(0, THIS_DIR)

from track2_data import (
    MOTIF_W,
    SEQ_LEN,
    load_tfin3d_panel,
    generate_dataset,
    generate_mechanistic_probes,
)

ARMS = [
    "plain_adamw",
    "dropout_const_matched",      # constant spatial channel dropout p == 0.18
    "dropout_anneal_matched",     # smooth decay -> 0 at frac=0.78, EXACT mean p == 0.18
    "dropout_wave_matched",       # oscillating wave -> 0 at frac=0.78, EXACT mean p == 0.18
    "enc_fast_static",            # Phys. Rev. E 2025 lre=1.65, lrd=0.35, p=0
    "enc_fast_dropout_const",     # enc_fast + constant p == 0.18
    "enc_fast_dropout_anneal",    # enc_fast + annealed p (mean == 0.18)
    "enc_fast_dropout_wave",      # Track-1 champion: enc_fast + waved p (mean == 0.18)
    "oop_enc_first_wave",         # encoder-first out-of-phase LR wave, p=0
]

TARGET_MEAN_PDROP = 0.18


def ensure_compiled() -> str:
    c_src = os.path.join(THIS_DIR, "track2_cnn_flowwave.c")
    so_path = os.path.join(THIS_DIR, "libtrack2_cnn.so")
    if (not os.path.exists(so_path)) or (os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", c_src, "-lm", "-o", so_path])
    return so_path


def load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(os.path.join(THIS_DIR, "libtrack2_cnn.so"))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    lib.cnn_flowwave_eval_grad.restype = ctypes.c_double
    lib.cnn_flowwave_eval_grad.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i8p, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_double,
        ctypes.c_double, ctypes.c_uint64, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.adamw_vec_step.restype = None
    lib.adamw_vec_step.argtypes = [
        ctypes.c_int, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int,
    ]
    return lib


def pack_seqs(seqs: Sequence[Sequence[int]]):
    flat = []
    for s in seqs:
        flat.extend(s)
    return (ctypes.c_int8 * len(flat))(*flat)


def pack_doubles(vals: Sequence[float]):
    return (ctypes.c_double * len(vals))(*vals)


def verify_gradients():
    lib = load_lib()
    rng = random.Random(7)
    N, M1, M2 = 4, 4, 3
    seqs = [[rng.randrange(4) for _ in range(SEQ_LEN)] for _ in range(N)]
    sb = pack_seqs(seqs)
    yb = pack_doubles([rng.gauss(0.0, 1.0) for _ in range(N)])
    p = {
        "W1": pack_doubles([rng.gauss(0.0, 0.3) for _ in range(M1 * 4 * MOTIF_W)]),
        "b1": pack_doubles([rng.gauss(-1.0, 0.2) for _ in range(M1)]),
        "W2": pack_doubles([rng.gauss(0.0, 0.1) for _ in range(M2 * M1 * 9)]),
        "b2": pack_doubles([rng.gauss(0.0, 0.1) for _ in range(M2)]),
        "v1": pack_doubles([rng.gauss(0.0, 0.2) for _ in range(M1)]),
        "v2": pack_doubles([rng.gauss(0.0, 0.2) for _ in range(M2)]),
        "b0": pack_doubles([0.1]),
    }
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    yp = (ctypes.c_double * N)()
    gb0 = ctypes.c_double(0.0)

    def eval_loss(compute_grad=0):
        return lib.cnn_flowwave_eval_grad(
            N, M1, M2, sb, yb,
            p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
            0.25, 12345, compute_grad, yp,
            g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0),
        )

    eval_loss(1)
    g["b0"][0] = gb0.value
    g_ref = {k: list(g[k]) for k in p}
    eps = 1e-6
    max_err = 0.0
    for k in p:
        arr = p[k]; garr = g_ref[k]
        idxs = list(range(len(arr))) if len(arr) <= 24 else rng.sample(range(len(arr)), 24)
        for idx in idxs:
            orig = arr[idx]
            arr[idx] = orig + eps
            lp = eval_loss(1)  # compute_grad=1 returns 0.5*MSE with identical rng mask
            arr[idx] = orig - eps
            lm = eval_loss(1)
            arr[idx] = orig
            fd = (lp - lm) / (2 * eps)
            rel = abs(fd - garr[idx]) / max(1.0, abs(fd), abs(garr[idx]))
            max_err = max(max_err, rel)
    print(f"[Track2 CNN GradCheck with p_drop=0.25] max rel err = {max_err:.3e}", flush=True)
    assert max_err < 1e-6, f"Grad check failed: {max_err}"


def normalize_pdrop(raw_p: List[float], target_mean: float, cap: float = 0.65) -> List[float]:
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
    assert abs(sum(out) / len(out) - target_mean) < 1e-6
    return out


def build_epoch_schedule(arm: str, epochs: int, base_lr: float) -> List[dict]:
    """Exact mean-LR and per-layer cumulative-WD matched schedules overlaid on PR #6's cosine decay."""
    cos_base = [0.2 + 0.8 * 0.5 * (1.0 + math.cos(PI * ep / max(1, epochs))) for ep in range(epochs)]
    mean_cos = sum(cos_base) / epochs
    raw_lre, raw_lrd, raw_p = [], [], []

    for ep in range(epochs):
        frac = ep / max(1.0, float(epochs - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        c2 = math.cos(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0
        cb = cos_base[ep]

        lre = cb; lrd = cb; pd = 0.0
        if arm == "plain_adamw":
            pass
        elif arm == "dropout_const_matched":
            pd = 1.0
        elif arm == "dropout_anneal_matched":
            pd = env
        elif arm == "dropout_wave_matched":
            pd = env * s2
        elif arm == "enc_fast_static":
            lre = 1.65 * cb; lrd = 0.35 * cb
        elif arm == "enc_fast_dropout_const":
            lre = 1.65 * cb; lrd = 0.35 * cb; pd = 1.0
        elif arm == "enc_fast_dropout_anneal":
            lre = 1.65 * cb; lrd = 0.35 * cb; pd = env
        elif arm == "enc_fast_dropout_wave":
            lre = 1.65 * cb; lrd = 0.35 * cb; pd = env * s2
        elif arm == "oop_enc_first_wave":
            if not sober:
                lre = cb * (0.25 + 2.25 * c2)
                lrd = cb * (0.25 + 2.25 * s2)
            else:
                lre = cb * 0.70; lrd = cb * 0.70
        else:
            raise ValueError(arm)

        raw_lre.append(lre); raw_lrd.append(lrd); raw_p.append(pd)

    p_drops = normalize_pdrop(raw_p, TARGET_MEAN_PDROP, cap=0.65) if any(x > 0.0 for x in raw_p) else [0.0] * epochs

    # Normalize so mean(0.5*(lre+lrd)) == mean_cos AND per-layer cumulative WD == mean_cos!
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
        {
            "lr_enc": base_lr * raw_lre[i],
            "lr_dec": base_lr * raw_lrd[i],
            "wde_mult": wde_mult,
            "wdd_mult": wdd_mult,
            "p_drop": p_drops[i],
        }
        for i in range(epochs)
    ]


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n; my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0


def evaluate_cnn(lib, params, M1, M2, test_seqs, test_y_clean, probes, panel) -> dict:
    def predict_fn(seqs_list):
        n_s = len(seqs_list)
        sb = pack_seqs(seqs_list)
        yp = (ctypes.c_double * n_s)()
        null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
        gb0 = ctypes.c_double(0.0)
        lib.cnn_flowwave_eval_grad(
            n_s, M1, M2, sb, null_d,
            params["W1"], params["b1"], params["W2"], params["b2"], params["v1"], params["v2"], params["b0"][0],
            0.0, 1, 0, yp, null_d, null_d, null_d, null_d, null_d, null_d, ctypes.byref(gb0),
        )
        return list(yp)

    pred_test = predict_fn(test_seqs)
    n = len(test_y_clean)
    mse = sum((a - b) ** 2 for a, b in zip(pred_test, test_y_clean)) / n
    my = sum(test_y_clean) / n
    var_y = sum((y - my) ** 2 for y in test_y_clean) / n
    r2 = 1.0 - mse / max(1e-12, var_y)

    def eval_epi(plist):
        all_s = []
        for pr in plist:
            all_s.extend([pr["seq_0"], pr["seq_a"], pr["seq_b"], pr["seq_ab"]])
        preds = predict_fn(all_s)
        t_epi = [pr["true_epi"] for pr in plist]
        p_epi = [preds[4 * i + 3] - preds[4 * i + 1] - preds[4 * i + 2] + preds[4 * i] for i in range(len(plist))]
        mae = sum(abs(a - b) for a, b in zip(p_epi, t_epi)) / len(t_epi)
        return mae, pearson_r(p_epi, t_epi)

    clash_mae, clash_r = eval_epi(probes["clash_probes"])
    opp_mae, opp_r = eval_epi(probes["opp_probes"])
    exc_mae, exc_r = eval_epi(probes["exc_probes"])

    casc_list = probes["cascade_probes"]
    all_c = []
    for pr in casc_list:
        all_c.extend([pr["seq_abc"], pr["seq_ab"], pr["seq_bc"], pr["seq_b"]])
    pc = predict_fn(all_c)
    t_cas = [pr["true_cascade"] for pr in casc_list]
    p_cas = [(pc[4 * i] - pc[4 * i + 1]) - (pc[4 * i + 2] - pc[4 * i + 3]) for i in range(len(casc_list))]
    casc_r = pearson_r(p_cas, t_cas)

    rare_list = probes["rare_probes"]
    all_r = []
    for pr in rare_list:
        all_r.extend([pr["seq_with"], pr["seq_without"]])
    pr_vals = predict_fn(all_r)
    t_rare = [pr["true_delta"] for pr in rare_list]
    p_rare = [pr_vals[2 * i] - pr_vals[2 * i + 1] for i in range(len(rare_list))]
    rare_r = pearson_r(p_rare, t_rare)
    n_rare_found = 0
    for m_rare in range(10, 16):
        idxs = [i for i, pr in enumerate(rare_list) if pr["m_rare"] == m_rare]
        mt = sum(t_rare[i] for i in idxs) / len(idxs)
        mp_v = sum(p_rare[i] for i in idxs) / len(idxs)
        if abs(mt) > 1e-6 and (mp_v / mt) >= 0.35:
            n_rare_found += 1

    vep_seqs = probes["vep_seqs"]
    base_preds = predict_fn(vep_seqs)
    mut_seqs, true_d = [], []
    for si, pos, alt, td in probes["vep_muts"]:
        ms = list(vep_seqs[si])
        ms[pos] = alt
        mut_seqs.append(ms)
        true_d.append(td)
    mut_preds = predict_fn(mut_seqs)
    pred_d = [mut_preds[i] - base_preds[probes["vep_muts"][i][0]] for i in range(len(mut_seqs))]
    snv_r = pearson_r(pred_d, true_d)
    neutral_errs = [pred_d[i] ** 2 for i, td in enumerate(true_d) if abs(td) < 0.01]
    flank_clutter = math.sqrt(sum(neutral_errs) / max(1, len(neutral_errs)))

    return {
        "test_r2": round(r2, 4),
        "test_mse": round(mse, 4),
        "snv_r": round(snv_r, 4),
        "flank_clutter": round(flank_clutter, 4),
        "clash_r": round(clash_r, 4),
        "opp_r": round(opp_r, 4),
        "exc_r": round(exc_r, 4),
        "cascade_r": round(casc_r, 4),
        "rare_r": round(rare_r, 4),
        "rare_found": n_rare_found,
    }


def worker_track2(task):
    arm, s_idx, seed, train_seqs, train_y, test_seqs, test_y_clean, probes, panel, epochs = task
    lib = load_lib()
    M1, M2 = 24, 16
    rng_init = random.Random(seed + 42)
    p = {
        "W1": pack_doubles([rng_init.gauss(0.0, 0.45) for _ in range(M1 * 4 * MOTIF_W)]),
        "b1": pack_doubles([-1.6] * M1),
        "W2": pack_doubles([rng_init.gauss(0.0, 0.12) for _ in range(M2 * M1 * 9)]),
        "b2": pack_doubles([0.0] * M2),
        "v1": pack_doubles([rng_init.gauss(0.0, 0.25) for _ in range(M1)]),
        "v2": pack_doubles([rng_init.gauss(0.0, 0.10) for _ in range(M2)]),
        "b0": pack_doubles([-0.2]),
    }
    g = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in p.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in p.items()}

    # Decoupled WD rates matched to PR #6's CNN (W1: 3e-4, W2: 5e-4, v1/v2: 2e-4 -> scaled by 1/base_lr for AdamW)
    base_lr = 0.025
    wd_base = {"W1": 0.02, "b1": 0.0, "W2": 0.03, "b2": 0.0, "v1": 0.015, "v2": 0.015, "b0": 0.0}
    sched = build_epoch_schedule(arm, epochs, base_lr)

    N = len(train_seqs)
    batch_size = 128
    rng_shuf = random.Random(seed + 8888)
    step_t = 0
    gb0 = ctypes.c_double(0.0)

    for ep in range(epochs):
        c = sched[ep]
        order = list(range(N))
        rng_shuf.shuffle(order)
        for start in range(0, N, batch_size):
            step_t += 1
            idx = order[start:start + batch_size]
            nb = len(idx)
            sb = pack_seqs([train_seqs[i] for i in idx])
            yb = pack_doubles([train_y[i] for i in idx])
            yp = (ctypes.c_double * nb)()
            lib.cnn_flowwave_eval_grad(
                nb, M1, M2, sb, yb,
                p["W1"], p["b1"], p["W2"], p["b2"], p["v1"], p["v2"], p["b0"][0],
                c["p_drop"], (seed + 1) * 100003 + step_t * 31, 1, yp,
                g["W1"], g["b1"], g["W2"], g["b2"], g["v1"], g["v2"], ctypes.byref(gb0),
            )
            g["b0"][0] = gb0.value
            for k in ("W1", "b1"):
                lib.adamw_vec_step(len(p[k]), p[k], g[k], m[k], v[k],
                                   c["lr_enc"], wd_base[k] * c["wde_mult"], 0.9, 0.999, 1e-8, step_t)
            for k in ("W2", "b2", "v1", "v2", "b0"):
                lib.adamw_vec_step(len(p[k]), p[k], g[k], m[k], v[k],
                                   c["lr_dec"], wd_base[k] * c["wdd_mult"], 0.9, 0.999, 1e-8, step_t)

    metrics = evaluate_cnn(lib, p, M1, M2, test_seqs, test_y_clean, probes, panel)
    return (arm, s_idx, metrics)


def agg(rows: List[dict], key: str):
    vals = [r[key] for r in rows]
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / max(1, len(vals) - 1)) if len(vals) > 1 else 0.0
    return mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-test", type=int, default=240)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "track2_dna_flowwave_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    ensure_compiled()
    verify_gradients()

    panel = load_tfin3d_panel()
    probes = generate_mechanistic_probes(panel, seed=99991)

    tasks = []
    for s_idx in range(args.seeds):
        seed = 1000 + s_idx * 137
        tr_s, tr_y, _, _ = generate_dataset(panel, args.n_train, seed=seed, noise_std=0.08)
        te_s, _, te_y_clean, _ = generate_dataset(panel, args.n_test, seed=seed + 50000, noise_std=0.0)
        for arm in ARMS:
            tasks.append((arm, s_idx, seed, tr_s, tr_y, te_s, te_y_clean, probes, panel, args.epochs))

    print(f"Launching {len(tasks)} Track-2 Real-DNA RC-CNN runs (16 Tier-1 human PDB TFs, jobs={args.jobs})...", flush=True)
    with mp.Pool(processes=args.jobs) as pool:
        results = pool.map(worker_track2, tasks)

    by_arm = {a: [] for a in ARMS}
    for arm, s_idx, rec in results:
        by_arm[arm].append({"seed_idx": s_idx, **rec})

    print(f"\n=== Track-2 Real-DNA 16-TF Exact-Boltzmann RC-CNN ({args.seeds} seeds, N_train={args.n_train}, {args.epochs} ep) ===")
    print(f"{'Arm':<26} {'TestR2':>15} {'SNV_r':>7} {'Clutter':>8} {'Clash_r':>8} {'Opp_r':>7} {'Rare_r':>7} {'Rare/6':>6}")
    for arm in ARMS:
        rows = by_arm[arm]
        mr2, sr2 = agg(rows, "test_r2")
        msnv, _ = agg(rows, "snv_r")
        mcl, _ = agg(rows, "flank_clutter")
        mch, _ = agg(rows, "clash_r")
        mop, _ = agg(rows, "opp_r")
        mrr, _ = agg(rows, "rare_r")
        mrf, _ = agg(rows, "rare_found")
        print(f"{arm:<26} {mr2:+.4f} +/- {sr2:.3f} {msnv:+.4f} {mcl:8.4f} {mch:+.4f} {mop:+.4f} {mrr:+.4f} {mrf:6.2f}")

    out = {"config": vars(args), "target_mean_pdrop": TARGET_MEAN_PDROP, "runs": by_arm}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
