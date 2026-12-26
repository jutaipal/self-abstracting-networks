#!/usr/bin/env python3
"""
run_chess_waves.py — Pre-registered Falsifier Test of Continuous Multi-Scale
Interfering Spatial-Temporal Waves ("Chess Waves") vs. Discrete Chessboard,
Matched Random Soft-Dropout Control, and Plain Warm-Start DCBE.

Wave formula (continuous, multiple board sizes Lambda in {2, 4, 8} bp,
incommensurate temporal frequencies omega_m):
  M(p, t) = clip_[m_min, 1]( mu(t) + sum_m A_m(t) * cos(2*pi*p/Lambda_m - omega_m*t + phi_m) )
Smoothly annealed to M(p, t) = 1.0 during final sober consolidation epochs.

Tests TWO regimes (6 seeds each, matched Adam, C-accelerated libdivisive.so):
  Test A — De Novo Raw DNA Divisive Cavity Boltzmann DEQ (no U*V saddle):
    1. divisive_warm_adam          (current champion baseline)
    2. discrete_chessboard         (binary period-2 mask, previous negative)
    3. single_chess_wave           (continuous traveling wave, Lambda=2 only)
    4. multiscale_chess_waves      (interfering Lambda in {2, 4, 8} waves on lateral coupling)
    5. multiscale_waves_aff_and_lat(interfering Lambda in {2, 4, 8} waves on affinities + lateral)
    6. random_soft_drop_null       (matched mean & variance iid continuous mask — null control!)

  Test B — Factorised U*V Pitchfork Saddle Regime (fixed affinities, init=0.02, wd=0.008):
    1. baseline_uv
    2. discrete_chessboard
    3. single_chess_wave
    4. multiscale_chess_waves
    5. random_soft_drop_null       (matched mean & variance iid continuous mask — null control!)
    6. multiscale_waves_sleep_temp (multi-scale waves + sleep decay wave + small thermal trough)
"""

import ctypes
import json
import math
import os
import random

from run_benchmark import (
    L, K, P, N_TF, M_SITES, MAX_D, N_OFF,
    MOTIFS, ALPHAS, sigmoid, boltzmann_exact, make_clean_dataset, evaluate_model,
)
from run_diagnostic import true_affinities, AdamState, SpatialBoltzmannAdam
from run_denovo_divisive import LIB, ArrM, ArrMM, ArrTF, DeNovoDivisiveBoltzmannDEQ


def compute_spatial_mask(mode, ep, epochs, rng):
    """Return length-P continuous spatial modulation vector M[p] in [0.15, 1.0] (and optional decay scale)."""
    # Warmup first 30 epochs (for de novo) handled by caller; final 25 epochs sober M = 1.0
    if ep >= epochs - 25:
        return [1.0] * P, 1.0, 0.0

    # Progress through wave phase in [0, 1]
    t = ep
    env = 1.0 - 0.6 * (ep / max(1, epochs - 25))  # smoothly anneals amplitude

    if mode == "none":
        return [1.0] * P, 1.0, 0.0

    if mode == "discrete_chessboard":
        par = ep % 2
        return [0.0 if (p % 2) == par else 1.0 for p in range(P)], 1.0, 0.0

    if mode == "single_chess_wave":
        # Continuous traveling period-2 wave (single board size Lambda=2)
        amp = 0.40 * env
        w = 0.55
        return [max(0.15, min(1.0, 0.72 + amp * math.cos(2.0 * math.pi * p / 2.0 - w * t))) for p in range(P)], 1.0, 0.0

    if mode in ("multiscale_chess_waves", "multiscale_waves_aff_and_lat", "multiscale_waves_sleep_temp"):
        # Multiple board sizes Lambda in {2, 4, 8} bp with incommensurate frequencies (golden-ratio spaced)
        waves = [
            (2.0, 0.6180339, 0.0,   0.22 * env),  # fine chessboard (1-bp clash)
            (4.0, 0.3819660, 1.05,  0.22 * env),  # motif-footprint scale (4-bp steric / coop!)
            (8.0, 0.2360680, 2.10,  0.16 * env),  # sequence-context scale
        ]
        mask = []
        for p in range(P):
            val = 0.72
            for lam_s, om, phi, a in waves:
                val += a * math.cos(2.0 * math.pi * p / lam_s - om * t + phi)
            mask.append(max(0.15, min(1.0, val)))
        if mode == "multiscale_waves_sleep_temp":
            # Couple with slow sleep-decay wave + gentle thermal pulse in relaxed trough
            sw = math.cos(2.0 * math.pi * t / 18.0)
            wd_scale = 1.0 + sw
            noise = 0.025 * max(0.0, -sw) * env
            return mask, wd_scale, noise
        return mask, 1.0, 0.0

    if mode == "random_soft_drop_null":
        # Matched mean (~0.72) and variance (~0.044 * env^2) iid continuous mask (NO spatial wave structure!)
        # Sum of 3 cosines with amps (0.22, 0.22, 0.16)*env has std = sqrt((0.22^2+0.22^2+0.16^2)/2)*env = 0.247*env
        sd = 0.247 * env
        return [max(0.15, min(1.0, 0.72 + rng.gauss(0.0, sd))) for _ in range(P)], 1.0, 0.0

    raise ValueError(mode)


# ---------------------------------------------------------------------------
# Test A: De Novo Raw-DNA Divisive Cavity Boltzmann with Continuous Wave Masks
# ---------------------------------------------------------------------------
def train_denovo_dcbe_wave(mode, seqs, y_obs, seed=0, epochs=140, lr=0.03):
    net = DeNovoDivisiveBoltzmannDEQ(mode="warm", seed=200 + seed)
    rng = random.Random(300 + seed)
    opt_F = AdamState(len(net.F))
    opt_bf = AdamState(N_TF)
    opt_a = AdamState(N_TF)
    opt_bo = AdamState(1)
    opt_inh = AdamState(net.n_w)
    opt_coop = AdamState(net.n_w)

    n = len(seqs)
    idx = list(range(n))
    bs = 32
    steps, eta = 10, 0.5
    modulate_aff = (mode == "multiscale_waves_aff_and_lat")

    for ep in range(epochs):
        gamma = 0.0 if ep < 30 else 1.0
        if ep < 30:
            mask_p = [1.0] * P
            wd_scale, noise_lat = 1.0, 0.0
        else:
            mask_p, wd_scale, noise_lat = compute_spatial_mask(mode, ep - 30, epochs - 30, rng)

        rng.shuffle(idx)
        for st in range(0, n, bs):
            batch = idx[st:st + bs]
            m = len(batch)
            inv_m = 1.0 / m

            # Build modulated C_inh, C_coop: column j = t2*P + p2 scaled by mask_p[p2]
            c_inh = ArrMM()
            c_coop = ArrMM()
            if gamma > 0.0:
                for t1 in range(N_TF):
                    for t2 in range(N_TF):
                        base_w = (t1 * N_TF + t2) * N_OFF
                        for p1 in range(P):
                            row_off = (t1 * P + p1) * M_SITES
                            for p2 in range(P):
                                if t1 == t2 and p1 == p2:
                                    continue
                                mp = mask_p[p2]
                                if mp == 0.0:
                                    continue
                                q = base_w + (p2 - p1) + MAX_D
                                j = t2 * P + p2
                                c_inh[row_off + j] = mp * sigmoid(net.r_inh[q])
                                c_coop[row_off + j] = mp * 2.0 * math.tanh(net.r_coop[q])

            al_c = ArrTF(*net.alpha)
            gF = [0.0] * len(net.F)
            gbf = [0.0] * N_TF
            ga_out = [0.0] * N_TF
            gb_out = [0.0]
            gi_acc = ArrMM()
            gc_acc = ArrMM()
            z_fin = ArrM()
            ga_aff = ArrM()

            # Optional gentle affinity-channel wave modulation (centered near 1.0 so signs don't flip)
            aff_scale = [0.85 + 0.30 * (mp - 0.5) for mp in mask_p] if (modulate_aff and gamma > 0.0) else [1.0] * P

            for bi in batch:
                seq = seqs[bi]
                a = net._raw_affinities_c(seq)
                if modulate_aff and gamma > 0.0:
                    for i in range(M_SITES):
                        a[i] *= aff_scale[i % P]
                if gamma == 0.0:
                    pred = net.b_out[0]
                    z_loc = [sigmoid(a[i]) for i in range(M_SITES)]
                    for i in range(M_SITES):
                        pred += net.alpha[i // P] * z_loc[i]
                    err = 2.0 * (pred - y_obs[bi]) * inv_m
                    gb_out[0] += err
                    for i in range(M_SITES):
                        t, p = divmod(i, P)
                        zi = z_loc[i]
                        ga_out[t] += err * zi
                        dai = err * net.alpha[t] * zi * (1.0 - zi)
                        gbf[t] += dai
                        fb = t * 4 * K
                        gF[fb + seq[p]] += dai
                        gF[fb + 4 + seq[p + 1]] += dai
                        gF[fb + 8 + seq[p + 2]] += dai
                        gF[fb + 12 + seq[p + 3]] += dai
                else:
                    err = LIB.divisive_sample_grad(
                        M_SITES, P, steps, eta, a, c_inh, c_coop, al_c,
                        net.b_out[0], y_obs[bi], inv_m, z_fin, ga_aff, gi_acc, gc_acc
                    )
                    gb_out[0] += err
                    for i in range(M_SITES):
                        t, p = divmod(i, P)
                        ga_out[t] += err * z_fin[i]
                        dai = ga_aff[i] * aff_scale[p]
                        gbf[t] += dai
                        fb = t * 4 * K
                        gF[fb + seq[p]] += dai
                        gF[fb + 4 + seq[p + 1]] += dai
                        gF[fb + 8 + seq[p + 2]] += dai
                        gF[fb + 12 + seq[p + 3]] += dai

            opt_a.step(net.alpha, ga_out, lr=lr, wd=1e-4)
            opt_bo.step(net.b_out, gb_out, lr=lr)
            opt_F.step(net.F, gF, lr=lr, wd=1e-4)
            opt_bf.step(net.bf, gbf, lr=lr)

            if gamma > 0.0:
                gr_inh = [0.0] * net.n_w
                gr_coop = [0.0] * net.n_w
                for t1 in range(N_TF):
                    for t2 in range(N_TF):
                        base_w = (t1 * N_TF + t2) * N_OFF
                        for p1 in range(P):
                            row_off = (t1 * P + p1) * M_SITES
                            for p2 in range(P):
                                if t1 == t2 and p1 == p2:
                                    continue
                                mp = mask_p[p2]
                                if mp == 0.0:
                                    continue
                                q = base_w + (p2 - p1) + MAX_D
                                j = t2 * P + p2
                                ci = sigmoid(net.r_inh[q])
                                gr_inh[q] += gi_acc[row_off + j] * mp * ci * (1.0 - ci)
                                th = math.tanh(net.r_coop[q])
                                gr_coop[q] += gc_acc[row_off + j] * mp * 2.0 * (1.0 - th * th)
                opt_inh.step(net.r_inh, gr_inh, lr=lr, wd=1.5e-3 * wd_scale, noise=noise_lat, rng=rng)
                opt_coop.step(net.r_coop, gr_coop, lr=lr, wd=2.25e-3 * wd_scale, noise=noise_lat, rng=rng)
                for t in range(N_TF):
                    idx0 = (t * N_TF + t) * N_OFF + MAX_D
                    net.r_inh[idx0] = -20.0
                    net.r_coop[idx0] = 0.0
    return net


# ---------------------------------------------------------------------------
# Test B: Factorised U*V Pitchfork Saddle Regime (init=0.02, wd=0.008)
# ---------------------------------------------------------------------------
def train_uv_saddle_wave(mode, seqs, y_obs, seed=0, epochs=110, lr=0.03):
    net = SpatialBoltzmannAdam(mode="cold_deq", fixed_aff=True, factorised_uv=True, seed=seed)
    rng_init = random.Random(4200 + seed)
    net.U = [rng_init.gauss(0.0, 0.02) for _ in range(net.n_w)]
    net.V = [rng_init.gauss(0.0, 0.02) for _ in range(net.n_w)]
    for t in range(N_TF):
        idx0 = (t * N_TF + t) * N_OFF + MAX_D
        net.U[idx0] = 0.0
        net.V[idx0] = 0.0

    rng = random.Random(300 + seed)
    a_cached = [true_affinities(s) for s in seqs]
    opt_a = AdamState(N_TF)
    opt_bo = AdamState(1)
    opt_U = AdamState(net.n_w)
    opt_V = AdamState(net.n_w)
    n = len(seqs)
    idx = list(range(n))
    bs = 32
    base_wd = 0.008

    for ep in range(epochs):
        mask_p, wd_scale, noise_uv = compute_spatial_mask(mode, ep, epochs, rng)
        mean_m = sum(mask_p) / P
        # Normalize mask so average coupling strength matches unmasked (isolating spatial wave structure!)
        norm_scale = (1.0 / mean_m) if (mode != "none" and mean_m > 0.1) else 1.0
        eff_mask = [mp * norm_scale for mp in mask_p]

        rng.shuffle(idx)
        for st in range(0, n, bs):
            batch = idx[st:st + bs]
            m = len(batch)
            M, m_scale = net._effective_W_mat(gamma=1.0)
            if mode != "none":
                M_use = [[M[i][j] * eff_mask[j % P] for j in range(M_SITES)] for i in range(M_SITES)]
                # Re-cap for contraction safety
                cap = 3.5
                sc2 = 1.0
                for i in range(M_SITES):
                    rs = sum(abs(x) for x in M_use[i])
                    if rs > cap:
                        sc2 = min(sc2, cap / rs)
                for j in range(M_SITES):
                    cs = sum(abs(M_use[i][j]) for i in range(M_SITES))
                    if cs > cap:
                        sc2 = min(sc2, cap / cs)
                if sc2 < 1.0:
                    for i in range(M_SITES):
                        for j in range(M_SITES):
                            M_use[i][j] *= sc2
                M = M_use
                m_scale *= sc2

            ga_out = [0.0] * N_TF
            gb_out = [0.0]
            gM = [[0.0] * M_SITES for _ in range(M_SITES)]

            for bi in batch:
                a = a_cached[bi]
                z, z_in = net._forward_sites(a, M, gamma=1.0, pairwise_only=False)
                pred = net.b_out[0] + sum(net.alpha[i // P] * z[i] for i in range(M_SITES))
                err = 2.0 * (pred - y_obs[bi]) / m
                gb_out[0] += err
                gz = [err * net.alpha[i // P] for i in range(M_SITES)]
                sigp = [zi * (1.0 - zi) for zi in z]
                for i in range(M_SITES):
                    ga_out[i // P] += err * z[i]

                v = [sigp[i] * gz[i] for i in range(M_SITES)]
                for _ in range(35):
                    max_diff = 0.0
                    v_next = [0.0] * M_SITES
                    for j in range(M_SITES):
                        s = gz[j]
                        for i in range(M_SITES):
                            s += M[i][j] * v[i]
                        vj = sigp[j] * s
                        d = abs(vj - v[j])
                        if d > max_diff:
                            max_diff = d
                        v_next[j] = vj
                    v = v_next
                    if max_diff < 1e-7:
                        break
                for i in range(M_SITES):
                    vi = v[i]
                    if vi == 0.0:
                        continue
                    gmi = gM[i]
                    for j in range(M_SITES):
                        gmi[j] += vi * z_in[j]

            opt_a.step(net.alpha, ga_out, lr=lr, wd=1e-4)
            opt_bo.step(net.b_out, gb_out, lr=lr)
            gW = [0.0] * net.n_w
            for t1 in range(N_TF):
                for t2 in range(N_TF):
                    base_w = (t1 * N_TF + t2) * N_OFF
                    for p1 in range(P):
                        i = t1 * P + p1
                        gmi = gM[i]
                        for p2 in range(P):
                            if t1 == t2 and p1 == p2:
                                continue
                            gW[base_w + (p2 - p1) + MAX_D] += gmi[t2 * P + p2] * eff_mask[p2] * m_scale

            gU = [gW[q] * net.V[q] for q in range(net.n_w)]
            gV = [gW[q] * net.U[q] for q in range(net.n_w)]
            opt_U.step(net.U, gU, lr=lr, wd=base_wd * wd_scale, noise=noise_uv, rng=rng)
            opt_V.step(net.V, gV, lr=lr, wd=base_wd * wd_scale, noise=noise_uv, rng=rng)
            for t in range(N_TF):
                idx0 = (t * N_TF + t) * N_OFF + MAX_D
                net.U[idx0] = 0.0
                net.V[idx0] = 0.0

    active_w = sum(1 for q in range(net.n_w) if abs(net.U[q] * net.V[q]) > 0.1)
    return net, active_w


def agg(runs, keys):
    out = {}
    for m, lst in runs.items():
        out[m] = {}
        for k in keys:
            vals = [r[k] for r in lst]
            mu = sum(vals) / len(vals)
            se = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) * (len(vals) - 1)))
            out[m][k] = {"mean": round(mu, 4), "se": round(se, 4)}
    return out


def main():
    n_seeds = 6
    N_train, N_test = 280, 240

    modes_a = [
        ("divisive_warm_adam", "none"),
        ("discrete_chessboard", "discrete_chessboard"),
        ("single_chess_wave", "single_chess_wave"),
        ("multiscale_chess_waves", "multiscale_chess_waves"),
        ("multiscale_waves_aff_lat", "multiscale_waves_aff_and_lat"),
        ("random_soft_drop_null", "random_soft_drop_null"),
    ]
    modes_b = [
        ("baseline_uv", "none"),
        ("discrete_chessboard", "discrete_chessboard"),
        ("single_chess_wave", "single_chess_wave"),
        ("multiscale_chess_waves", "multiscale_chess_waves"),
        ("random_soft_drop_null", "random_soft_drop_null"),
        ("multiscale_waves_sleep", "multiscale_waves_sleep_temp"),
    ]
    runs_a = {name: [] for name, _ in modes_a}
    runs_b = {name: [] for name, _ in modes_b}
    act_b = {name: [] for name, _ in modes_b}

    for s in range(n_seeds):
        rng_data = random.Random(1000 + s * 37)
        tr_seqs, tr_ys, seen = make_clean_dataset(N_train, rng_data, noise_sd=0.15)
        te_seqs, te_ys, _ = make_clean_dataset(N_test, rng_data, noise_sd=0.0, forbid=seen)
        y_tr = [y[0] for y in tr_ys]
        y_te = [y[1] for y in te_ys]

        for name, mode in modes_a:
            net = train_denovo_dcbe_wave(mode, tr_seqs, y_tr, seed=s, epochs=140, lr=0.03)
            res = evaluate_model(net, te_seqs, y_te, seed=s)
            res["pwm_r"], _ = net.motif_recovery_r()
            runs_a[name].append(res)

        for name, mode in modes_b:
            net_b, aw = train_uv_saddle_wave(mode, tr_seqs, y_tr, seed=s, epochs=110, lr=0.03)
            res_b = evaluate_model(net_b, te_seqs, y_te, seed=s)
            runs_b[name].append(res_b)
            act_b[name].append(aw)

        print(f"Chess-waves finished seed {s+1}/{n_seeds}", flush=True)

    sum_a = agg(runs_a, ["test_mse", "snv_r", "flank_clutter_rms", "cascade_3tf_mae", "rare_tf3_ratio", "pwm_r"])
    sum_b = agg(runs_b, ["test_mse", "snv_r", "flank_clutter_rms", "cascade_3tf_mae", "rare_tf3_ratio"])
    for name, _ in modes_b:
        sum_b[name]["mean_active_W"] = round(sum(act_b[name]) / len(act_b[name]), 1)

    print("\n=== TEST A: De Novo Raw-DNA DCBE (No U*V Saddle, 6 seeds, Adam) ===", flush=True)
    hdr = f"{'Method':26s} | {'TestMSE':>8s} | {'SNV r':>7s} | {'Clutter':>7s} | {'3TF-Epi':>7s} | {'RareTF3':>7s} | {'PWM r':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for name, _ in modes_a:
        sm = sum_a[name]
        print(f"{name:26s} | {sm['test_mse']['mean']:8.4f} | {sm['snv_r']['mean']:7.4f} | "
              f"{sm['flank_clutter_rms']['mean']:7.4f} | {sm['cascade_3tf_mae']['mean']:7.4f} | "
              f"{sm['rare_tf3_ratio']['mean']:7.4f} | {sm['pwm_r']['mean']:6.3f}")

    print("\n=== TEST B: U*V Pitchfork Saddle Regime (init=0.02, wd=0.008, 6 seeds) ===", flush=True)
    hdr2 = f"{'Method':26s} | {'TestMSE':>8s} | {'SNV r':>7s} | {'Clutter':>7s} | {'3TF-Epi':>7s} | {'RareTF3':>7s} | {'ActW':>5s}"
    print(hdr2)
    print("-" * len(hdr2))
    for name, _ in modes_b:
        sm = sum_b[name]
        print(f"{name:26s} | {sm['test_mse']['mean']:8.4f} | {sm['snv_r']['mean']:7.4f} | "
              f"{sm['flank_clutter_rms']['mean']:7.4f} | {sm['cascade_3tf_mae']['mean']:7.4f} | "
              f"{sm['rare_tf3_ratio']['mean']:7.4f} | {sm['mean_active_W']:5.1f}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chess_waves_results.json")
    with open(out_path, "w") as f:
        json.dump({"n_seeds": n_seeds, "test_a_denovo_dcbe": sum_a, "test_b_uv_saddle": sum_b}, f, indent=2)


if __name__ == "__main__":
    main()
