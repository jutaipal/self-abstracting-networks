#!/usr/bin/env python3
"""Track-2 Full-Data (N=800) Cycle-0 Silence + Continuous Multi-Timescale Flow-Wave Benchmark.

Tests two direct predictions from our Track-1 Two-Stroke Flow-Wave discovery (PR #7) and
Track-2 P2/Cycle-0 diagnostic (PR #6) on the exact same 16 real Tier-1 human PDB TFs
(N_train = 800, N_test = 240, 90 epochs, seeds 1000, 1137, 1274, identical probes):

  1. reskmer_full_cycle0_discrete         : Keeps 100% of N_train = 800 for discovery + Phase 1-3
                                            discrete stop-grad square wave + z >= 2.8 seeding +
                                            label-free Cycle-0 random-DNA output-variance silence.
  2. reskmer_full_cycle0_flowwave         : Replaces the abrupt Phase-2/Phase-3 stop-grad switch
                                            with a continuous out-of-phase multi-timescale flow-rate
                                            wave across encoder (W, b, F, phi) vs readout/coupling
                                            (v_out, dJ, b0, gain, shift) after residual seeding:
                                            starts encoder-fast (1.65x) / readout-slow (0.35x) on
                                            active post-seeding residual, oscillates smoothly into
                                            a sober consolidation tail (exact matched mean LR).
  3. reskmer_full_cycle0_flowwave_rev_null: Matched reversed-phase control: starts readout-fast
                                            (1.65x) / encoder-slow (0.35x) right after seeding at
                                            exact matched average LR, testing whether the encoder-
                                            first phase ordering matters on real human TF DNA.

Usage:
  python3 run_track2_flowwave_full.py --seed-ids 0 --out fw_seed0.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Sequence

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

from track2_data import (
    MOTIF_W,
    SEQ_LEN,
    generate_dataset,
    generate_mechanistic_probes,
    load_tfin3d_panel,
)
from run_track2 import (
    AdamState,
    DCBEModel,
    K_BIN,
    PI,
    _extract_pwm_flat,
    add_antipattern_wave_grad,
    evaluate_model,
    load_kernel_lib,
    pack_doubles,
    pack_seqs,
    zero_center_pwm_columns,
)
from run_track2_p2_game import seed_exploratory_gated


def _apply_cycle0_null_silence(
    model: DCBEModel,
    active_exp: Sequence[int],
    rng: random.Random,
    lambda_null: float,
    n_null: int = 24,
):
    """Exact label-free Cycle-0 random-DNA output-variance silence gradient on exploratory channels."""
    if lambda_null <= 0.0 or not active_exp:
        return
    M = model.M
    saved_gW = list(model.grads["W"])
    saved_gb = list(model.grads["b"])
    saved_gv = list(model.grads["v_out"])
    saved_other = {
        k: list(model.grads[k])
        for k in model.grads
        if k not in ("W", "b", "v_out")
    }
    null_batch = [[rng.randrange(4) for _ in range(SEQ_LEN)] for _ in range(n_null)]
    null_c = pack_seqs(null_batch)
    null_preds = model.predict(null_c, n_null, n_steps=3)
    mu_null = sum(null_preds) / n_null
    model.eval_and_grad(null_c, pack_doubles([mu_null] * n_null), n_null, n_steps=3, eta=0.75)

    exp_set = set(active_exp)
    for k, arr in saved_other.items():
        dst = model.grads[k]
        for i in range(len(arr)):
            dst[i] = arr[i]
    gW, gb, gv = model.grads["W"], model.grads["b"], model.grads["v_out"]
    for m in range(M):
        if m in exp_set:
            gb[m] = saved_gb[m] + lambda_null * gb[m]
            gv[m] = saved_gv[m] + lambda_null * gv[m]
            off = m * 4 * MOTIF_W
            for i in range(4 * MOTIF_W):
                gW[off + i] = saved_gW[off + i] + lambda_null * gW[off + i]
        else:
            gb[m] = saved_gb[m]
            gv[m] = saved_gv[m]
            off = m * 4 * MOTIF_W
            for i in range(4 * MOTIF_W):
                gW[off + i] = saved_gW[off + i]


def train_full_cycle0(
    model: DCBEModel,
    train_seqs: Sequence[Sequence[int]],
    train_y: Sequence[float],
    *,
    schedule_mode: str = "discrete",
    epochs: int = 90,
    batch_size: int = 128,
    lr: float = 0.035,
    seed: int = 0,
    z_thresh: float = 2.8,
    lambda_null: float = 0.25,
) -> Dict:
    """Train Factor-DCBE on 100% of N_train = 800 sequences with z-gated residual seeding,
    Cycle-0 random-DNA variance silence, and either discrete 3-phase or continuous out-of-phase
    multi-timescale flow-rate waves."""
    rng = random.Random(seed + 7001)
    N = len(train_seqs)
    M = model.M
    n_prior = model.n_prior
    prior_chs = list(range(n_prior))
    exp_chs = list(range(n_prior, M))
    adam = AdamState(model.params, lr=lr)

    def ch_mask(active_chs):
        s = set(active_chs)
        return {
            "W": [m in s for m in range(M) for _ in range(4 * MOTIF_W)],
            "b": [m in s for m in range(M)],
            "gain": [m in s for m in range(M)],
            "shift": [m in s for m in range(M)],
            "F_maj_raw": [m in s for m in range(M) for _ in range(2 * K_BIN)],
            "F_min_raw": [m in s for m in range(M) for _ in range(2 * K_BIN)],
            "F_dna_raw": [m in s for m in range(M) for _ in range(2 * K_BIN)],
            "phi_c": [m in s for m in range(M) for _ in range(2)],
            "phi_h_raw": [m in s for m in range(M) for _ in range(2)],
            "v_out": [m in s for m in range(M)],
        }

    cons_templates = [_extract_pwm_flat(model.params["W"], m) for m in prior_chs]
    p1_end = int(0.22 * epochs)  # 19 epochs
    p2_end = int(0.72 * epochs)  # 64 epochs

    for m in exp_chs:
        model.params["v_out"][m] = 0.0

    seeded_chs: List[int] = []
    seed_z_map: Dict[int, float] = {}

    # Precompute exact matched-mean continuous flow-wave multipliers for epochs p1_end..epochs-1
    n_post = epochs - p1_end
    n_wave = int(0.80 * n_post)
    enc_mults = []
    dec_mults = []
    for k_ep in range(n_post):
        if k_ep < n_wave:
            # 2.5 full cycles: starts at cos(0)=+1 (encoder-fast for flowwave, readout-fast for rev_null)
            # and decays amplitude smoothly into the sober tail!
            frac_w = k_ep / max(1.0, float(n_wave - 1))
            env = 1.0 - 0.55 * frac_w
            u = 0.65 * env * math.cos(2.5 * 2.0 * PI * frac_w)
            if schedule_mode == "flowwave_rev_null":
                u = -u
        else:
            u = 0.0
        enc_mults.append(1.0 + u)
        dec_mults.append(1.0 - u)
    # Normalize so time-averaged encoder and decoder multipliers are BOTH exactly 1.0 across post-seeding epochs!
    me = sum(enc_mults) / n_post
    md = sum(dec_mults) / n_post
    enc_mults = [x / me for x in enc_mults]
    dec_mults = [x / md for x in dec_mults]

    for ep in range(epochs):
        lr_decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(PI * ep / max(1, epochs)))
        adam.lr = lr * lr_decay

        beta_wave = 0.0
        l1_map = {"dJ": 4e-4}
        wd_map = {"W": 4e-4, "dJ": 3e-4, "v_out": 2e-4}

        if ep < p1_end:
            # Phase 1: Consolidate 10 TFin3D prior channels on all 800 training sequences
            active_exp = []
            masks = ch_mask(prior_chs)
            masks["dJ"] = [(i < n_prior and j < n_prior) for i in range(M) for j in range(M)]
            lr_mult = {
                "W": 0.0, "b": 0.0,
                "gain": 0.5, "shift": 0.8,
                "F_maj_raw": 0.0, "F_min_raw": 0.0, "F_dna_raw": 0.0,
                "phi_c": 0.0, "phi_h_raw": 0.0,
                "scalars": 0.8, "dJ": 1.4, "v_out": 1.0, "b0": 1.0,
            }
        else:
            if ep == p1_end:
                seeded_chs, seed_z_map = seed_exploratory_gated(
                    model, train_seqs, train_y, exp_chs, prior_chs, k=6, z_thresh=z_thresh
                )
                for e in exp_chs:
                    adam.m["b"][e] = 0.0; adam.v["b"][e] = 0.0
                    adam.m["v_out"][e] = 0.0; adam.v["v_out"][e] = 0.0
                    for i in range(4 * MOTIF_W):
                        adam.m["W"][e * 4 * MOTIF_W + i] = 0.0
                        adam.v["W"][e * 4 * MOTIF_W + i] = 0.0
                    for i in range(2 * K_BIN):
                        for k_f in ("F_maj_raw", "F_min_raw", "F_dna_raw"):
                            adam.m[k_f][e * 2 * K_BIN + i] = 0.0
                            adam.v[k_f][e * 2 * K_BIN + i] = 0.0

            active_exp = seeded_chs
            active_set = set(seeded_chs)
            live_chs = prior_chs + seeded_chs
            live_set = set(live_chs)

            if schedule_mode == "discrete":
                if ep < p2_end:
                    masks = ch_mask(seeded_chs)
                    masks["dJ"] = [
                        ((i in active_set) or (j in active_set))
                        and (i in live_set and j in live_set)
                        for i in range(M) for j in range(M)
                    ]
                    lr_mult = {
                        "W": 1.2, "b": 1.0,
                        "gain": 0.0, "shift": 0.0,
                        "F_maj_raw": 0.8, "F_min_raw": 0.8, "F_dna_raw": 0.8,
                        "phi_c": 0.5, "phi_h_raw": 0.5,
                        "scalars": 0.0, "dJ": 0.8, "v_out": 1.0, "b0": 0.5,
                    }
                    frac = (ep - p1_end) / max(1.0, (p2_end - p1_end))
                    beta_wave = 0.12 * (math.sin(2.0 * PI * frac) ** 2)
                    l1_map = {"dJ": 4e-4, "v_out": 4e-3}
                else:
                    masks = ch_mask(live_chs)
                    masks["W"] = [m in active_set for m in range(M) for _ in range(4 * MOTIF_W)]
                    masks["b"] = [m in active_set for m in range(M)]
                    masks["gain"] = [m < n_prior for m in range(M)]
                    masks["shift"] = [m < n_prior for m in range(M)]
                    masks["F_maj_raw"] = [m in active_set for m in range(M) for _ in range(2 * K_BIN)]
                    masks["F_min_raw"] = [m in active_set for m in range(M) for _ in range(2 * K_BIN)]
                    masks["F_dna_raw"] = [m in active_set for m in range(M) for _ in range(2 * K_BIN)]
                    masks["phi_c"] = [m in active_set for m in range(M) for _ in range(2)]
                    masks["phi_h_raw"] = [m in active_set for m in range(M) for _ in range(2)]
                    masks["dJ"] = [(i in live_set and j in live_set) for i in range(M) for j in range(M)]
                    lr_mult = {
                        "W": 0.75, "b": 0.70,
                        "gain": 0.30, "shift": 0.50,
                        "F_maj_raw": 0.60, "F_min_raw": 0.60, "F_dna_raw": 0.60,
                        "phi_c": 0.40, "phi_h_raw": 0.40,
                        "scalars": 0.40, "dJ": 1.0, "v_out": 0.80, "b0": 0.60,
                    }
                    l1_map = {"dJ": 4e-4}
            else:
                # Continuous Multi-Timescale Out-of-Phase Flow-Rate Wave (flowwave vs flowwave_rev_null)
                # All live channels remain continuously differentiable (no abrupt stop-grad switching!),
                # while encoder (W, b, F, phi) and readout/coupling (v_out, dJ, b0, gain, shift)
                # alternate smoothly in out-of-phase plasticity waves!
                k_ep = ep - p1_end
                em = enc_mults[k_ep]
                dm = dec_mults[k_ep]
                masks = ch_mask(live_chs)
                masks["W"] = [m in active_set for m in range(M) for _ in range(4 * MOTIF_W)]
                masks["b"] = [m in active_set for m in range(M)]
                masks["gain"] = [m < n_prior for m in range(M)]
                masks["shift"] = [m < n_prior for m in range(M)]
                masks["F_maj_raw"] = [m in active_set for m in range(M) for _ in range(2 * K_BIN)]
                masks["F_min_raw"] = [m in active_set for m in range(M) for _ in range(2 * K_BIN)]
                masks["F_dna_raw"] = [m in active_set for m in range(M) for _ in range(2 * K_BIN)]
                masks["phi_c"] = [m in active_set for m in range(M) for _ in range(2)]
                masks["phi_h_raw"] = [m in active_set for m in range(M) for _ in range(2)]
                masks["dJ"] = [(i in live_set and j in live_set) for i in range(M) for j in range(M)]
                lr_mult = {
                    "W": 1.05 * em, "b": 0.90 * em,
                    "F_maj_raw": 0.75 * em, "F_min_raw": 0.75 * em, "F_dna_raw": 0.75 * em,
                    "phi_c": 0.45 * em, "phi_h_raw": 0.45 * em,
                    "gain": 0.30 * dm, "shift": 0.45 * dm,
                    "scalars": 0.35 * dm, "dJ": 0.95 * dm,
                    "v_out": 0.90 * dm, "b0": 0.60 * dm,
                }
                frac = k_ep / max(1.0, float(n_post - 1))
                beta_wave = 0.10 * (1.0 - frac) * (math.sin(2.0 * PI * frac) ** 2)
                l1_map = {"dJ": 4e-4, "v_out": 3e-3 * (1.0 - frac)}

        order = list(range(N))
        rng.shuffle(order)
        for start in range(0, N, batch_size):
            idx = order[start:start + batch_size]
            nb = len(idx)
            sb = pack_seqs([train_seqs[i] for i in idx])
            yb = pack_doubles([train_y[i] for i in idx])
            model.eval_and_grad(sb, yb, nb, n_steps=3, eta=0.75)

            _apply_cycle0_null_silence(model, active_exp, rng, lambda_null=lambda_null, n_null=24)

            if beta_wave > 0.0 and active_exp:
                add_antipattern_wave_grad(
                    model.params["W"], model.grads["W"],
                    active_exp, cons_templates, beta_wave=beta_wave,
                    tau_anti=0.22, repel_siblings=True,
                )

            adam.step(
                model.params, model.grads,
                lr_mult=lr_mult,
                index_masks=masks,
                wd=wd_map,
                l1=l1_map,
            )
            if active_exp:
                zero_center_pwm_columns(model.params["W"], active_exp)
            model.symmetrize_dJ()

    return {
        "n_seeded": len(seeded_chs),
        "seeded_z": {str(k): v for k, v in seed_z_map.items()},
    }


def _worker_arm(task):
    arm_name, sched_mode, seed, n_train, n_test, epochs, z_thresh, lambda_null, omp_threads = task
    if omp_threads is not None:
        os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    lib = load_kernel_lib()
    panel = load_tfin3d_panel()
    probes = generate_mechanistic_probes(panel, seed=99991)
    train_seqs, train_y, _, _ = generate_dataset(panel, n_train, seed=seed, noise_std=0.08)
    test_seqs, _, test_y_clean, _ = generate_dataset(panel, n_test, seed=seed + 50000, noise_std=0.0)
    t0 = time.time()
    m = DCBEModel(lib, M=18, panel=panel, n_prior=10, use_dcbe=True, seed=seed + 5)
    info = train_full_cycle0(
        m, train_seqs, train_y,
        schedule_mode=sched_mode,
        epochs=epochs, lr=0.035, seed=seed + 5,
        z_thresh=z_thresh, lambda_null=lambda_null,
    )
    res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=5), test_seqs, test_y_clean, probes, panel, m)
    res["seed"] = seed
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["seed_info"] = info
    return (arm_name, res)


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-ids", type=str, default="")
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-test", type=int, default=240)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--z-thresh", type=float, default=2.8)
    ap.add_argument("--lambda-null", type=float, default=0.25)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", type=str, default=os.path.join(THIS_DIR, "results_track2_flowwave_full.json"))
    args = ap.parse_args()

    seed_indices = [int(x) for x in args.seed_ids.split(",") if x.strip()] if args.seed_ids else list(range(args.seeds))
    # Pre-compile shared library once before spawning workers
    load_kernel_lib()

    arms = [
        ("reskmer_full_cycle0_discrete", "discrete"),
        ("reskmer_full_cycle0_flowwave", "flowwave"),
        ("reskmer_full_cycle0_flowwave_rev_null", "flowwave_rev_null"),
    ]
    all_runs: Dict[str, List[dict]] = {name: [] for name, _ in arms}
    t_start = time.time()

    omp_per_worker = 1 if args.jobs > 1 else None
    tasks = []
    for s_idx in seed_indices:
        seed = 1000 + s_idx * 137
        for arm_name, sched_mode in arms:
            tasks.append((
                arm_name, sched_mode, seed, args.n_train, args.n_test,
                args.epochs, args.z_thresh, args.lambda_null, omp_per_worker,
            ))

    if args.jobs > 1:
        with mp.get_context("spawn").Pool(processes=min(args.jobs, len(tasks))) as pool:
            for arm_name, res in pool.imap_unordered(_worker_arm, tasks):
                all_runs[arm_name].append(res)
                print(
                    f"  [seed={res['seed']}] {arm_name:38s} | R2={res['test_r2']:.4f} MSE={res['test_mse']:.4f} | "
                    f"SNV_r={res['snv_r']:.4f} Clut={res['flank_clutter']:.4f} Null={res['null_rms']:.3f} | "
                    f"Clash={res['clash_mae']:.3f}({res['clash_r']:+.2f}) Opp={res['opp_mae']:.3f}({res['opp_r']:+.2f}) "
                    f"Exc={res['exc_mae']:.3f}({res['exc_r']:+.2f}) Csc={res['cascade_mae']:.3f}({res['cascade_r']:+.2f}) | "
                    f"Rare={res['rare_r']:.3f} ({res['rare_found']}/6, cos={res['rare_pwm_cos']:.3f}) | "
                    f"Seeded={res['seed_info']['n_seeded']} | {res['elapsed_s']:.1f}s",
                    flush=True,
                )
    else:
        for t in tasks:
            arm_name, res = _worker_arm(t)
            all_runs[arm_name].append(res)
            print(
                f"  [seed={res['seed']}] {arm_name:38s} | R2={res['test_r2']:.4f} MSE={res['test_mse']:.4f} | "
                f"SNV_r={res['snv_r']:.4f} Clut={res['flank_clutter']:.4f} Null={res['null_rms']:.3f} | "
                f"Clash={res['clash_mae']:.3f}({res['clash_r']:+.2f}) Opp={res['opp_mae']:.3f}({res['opp_r']:+.2f}) "
                f"Exc={res['exc_mae']:.3f}({res['exc_r']:+.2f}) Csc={res['cascade_mae']:.3f}({res['cascade_r']:+.2f}) | "
                f"Rare={res['rare_r']:.3f} ({res['rare_found']}/6, cos={res['rare_pwm_cos']:.3f}) | "
                f"Seeded={res['seed_info']['n_seeded']} | {res['elapsed_s']:.1f}s",
                flush=True,
            )

    for arm_name, _ in arms:
        all_runs[arm_name].sort(key=lambda r: r["seed"])

    keys_num = [
        "test_r2", "test_mse", "snv_r", "snv_mae", "flank_clutter",
        "clash_mae", "clash_r", "opp_mae", "opp_r", "sep_3d", "exc_mae", "exc_r",
        "cascade_mae", "cascade_r", "rare_r", "rare_mae", "rare_found", "rare_pwm_cos", "null_rms", "elapsed_s",
    ]
    summary = {}
    for arm_name, _ in arms:
        runs = all_runs[arm_name]
        s_arm = {}
        for k in keys_num:
            vals = [r[k] for r in runs if r.get(k) is not None]
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))
            s_arm[k] = {"mean": round(mu, 4), "std": round(sd, 4)}
        summary[arm_name] = s_arm

    out_obj = {
        "config": {
            "seed_indices": seed_indices,
            "n_train": args.n_train,
            "n_test": args.n_test,
            "epochs": args.epochs,
            "z_thresh": args.z_thresh,
            "lambda_null": args.lambda_null,
            "total_elapsed_s": round(time.time() - t_start, 1),
        },
        "summary": summary,
        "per_seed": all_runs,
    }
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved full-data Cycle-0 + flow-wave results to {args.out} (total {out_obj['config']['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
