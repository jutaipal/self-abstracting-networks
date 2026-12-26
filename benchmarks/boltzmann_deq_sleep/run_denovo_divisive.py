#!/usr/bin/env python3
"""
run_denovo_divisive.py — Decisive Track-1 De Novo Raw-DNA Test:
  Combines Divisive Cavity Boltzmann Equilibrium (which crushed MLP 2.5x on fixed
  affinities) with Chessboard Sublattice Masking + Brain-Wave Sleep, trained
  STRICTLY DE NOVO from raw 1-hot DNA sequences (ZERO supplied motifs or 3D rules!),
  against a matched-optimiser Adam 2-layer CNN and a shuffled-target null.

Uses C kernel libdivisive.so (compiled from divisive_kernel.c) via ctypes for
exact, ~50x faster forward/backward passes.

Models (6 seeds, Adam, identical train/test splits, N_train=280, N_test=240):
  1. unconstrained_cnn_adam      : 8-filter Conv + 16-unit MLP (matched Adam baseline!)
  2. divisive_cold_adam          : De novo Divisive Cavity Boltzmann DEQ (cold start)
  3. divisive_warm_adam          : Short-path warmup -> Divisive Cavity Boltzmann DEQ
  4. divisive_chessboard         : Warmup + Chessboard red-black sublattice masking
  5. divisive_chess_waves_sleep  : Warmup + Chessboard + Brain-wave decay/coupling +
                                   lateral thermal pulses + sober sleep consolidation
  6. divisive_shuffled_null      : Shuffled-target null control

Metrics:
  - test_mse, test_r, snv_r, flank_clutter_rms, cascade_3tf_mae, rare_tf3_ratio
  - de novo motif PWM recovery (exact best-permutation Pearson r across all 4 TFs)
  - de novo steric-exclusion discovery AUROC (learned C^- for |dp|<4 vs |dp|>=4)
"""

import ctypes
import itertools
import json
import math
import os
import random
import subprocess

from run_benchmark import (
    L, K, P, N_TF, M_SITES, MAX_D, N_OFF,
    MOTIFS, ALPHAS, sigmoid, boltzmann_exact, make_clean_dataset,
    evaluate_model, pearson_r,
)
from run_diagnostic import AdamState


def _load_c_kernel():
    here = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(here, "libdivisive.so")
    c_path = os.path.join(here, "divisive_kernel.c")
    if not os.path.exists(so_path) or os.path.getmtime(c_path) > os.path.getmtime(so_path):
        subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", c_path, "-lm", "-o", so_path])
    lib = ctypes.CDLL(so_path)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.divisive_forward.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, dp, dp, dp, dp]
    lib.divisive_forward.restype = None
    lib.divisive_sample_grad.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        dp, dp, dp, dp, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        dp, dp, dp, dp,
    ]
    lib.divisive_sample_grad.restype = ctypes.c_double
    return lib


LIB = _load_c_kernel()
ArrM = ctypes.c_double * M_SITES
ArrMM = ctypes.c_double * (M_SITES * M_SITES)
ArrTF = ctypes.c_double * N_TF


# ---------------------------------------------------------------------------
# Strong Matched-Optimiser Baseline: Unconstrained 2-Layer CNN trained with Adam
# ---------------------------------------------------------------------------
class UnconstrainedCNNAdam:
    def __init__(self, n_filt=8, hidden=16, seed=0):
        rng = random.Random(seed)
        self.nf = n_filt
        self.nh = hidden
        self.n_act = n_filt * P
        self.F = [rng.gauss(0.0, 0.35) for _ in range(n_filt * 4 * K)]
        self.bf = [0.0] * n_filt
        self.W1 = [rng.gauss(0.0, 1.0 / math.sqrt(self.n_act)) for _ in range(hidden * self.n_act)]
        self.b1 = [0.0] * hidden
        self.w2 = [rng.gauss(0.0, 1.0 / math.sqrt(hidden)) for _ in range(hidden)]
        self.b2 = [0.0]

    def _conv(self, seq):
        acts = []
        F = self.F
        for f in range(self.nf):
            fb = f * 4 * K
            bf = self.bf[f]
            for p in range(P):
                s = bf + F[fb + seq[p]] + F[fb + 4 + seq[p + 1]] + F[fb + 8 + seq[p + 2]] + F[fb + 12 + seq[p + 3]]
                acts.append(sigmoid(s))
        return acts

    def predict(self, seq):
        a = self._conv(seq)
        out = self.b2[0]
        W1 = self.W1
        n_act = self.n_act
        for j in range(self.nh):
            wb = j * n_act
            s = self.b1[j]
            for i in range(n_act):
                s += W1[wb + i] * a[i]
            out += self.w2[j] * math.tanh(s)
        return out

    def fit(self, seqs, y_obs, epochs=140, lr=0.025, wd=1e-4, seed=0):
        rng = random.Random(seed)
        opt_F = AdamState(len(self.F))
        opt_bf = AdamState(self.nf)
        opt_W1 = AdamState(len(self.W1))
        opt_b1 = AdamState(self.nh)
        opt_w2 = AdamState(self.nh)
        opt_b2 = AdamState(1)
        idx = list(range(len(seqs)))
        bs = 32
        n_act = self.n_act
        for _ in range(epochs):
            rng.shuffle(idx)
            for st in range(0, len(seqs), bs):
                batch = idx[st:st + bs]
                m = len(batch)
                gF = [0.0] * len(self.F)
                gbf = [0.0] * self.nf
                gW1 = [0.0] * len(self.W1)
                gb1 = [0.0] * self.nh
                gw2 = [0.0] * self.nh
                gb2 = [0.0]
                for bi in batch:
                    seq = seqs[bi]
                    a = self._conv(seq)
                    h = [0.0] * self.nh
                    pred = self.b2[0]
                    for j in range(self.nh):
                        wb = j * n_act
                        s = self.b1[j]
                        for i in range(n_act):
                            s += self.W1[wb + i] * a[i]
                        hj = math.tanh(s)
                        h[j] = hj
                        pred += self.w2[j] * hj
                    err = 2.0 * (pred - y_obs[bi]) / m
                    gb2[0] += err
                    ga = [0.0] * n_act
                    for j in range(self.nh):
                        gw2[j] += err * h[j]
                        dh = err * self.w2[j] * (1.0 - h[j] * h[j])
                        gb1[j] += dh
                        wb = j * n_act
                        for i in range(n_act):
                            gW1[wb + i] += dh * a[i]
                            ga[i] += dh * self.W1[wb + i]
                    for f in range(self.nf):
                        fb = f * 4 * K
                        base = f * P
                        for p in range(P):
                            ai = a[base + p]
                            da = ga[base + p] * ai * (1.0 - ai)
                            gbf[f] += da
                            gF[fb + seq[p]] += da
                            gF[fb + 4 + seq[p + 1]] += da
                            gF[fb + 8 + seq[p + 2]] += da
                            gF[fb + 12 + seq[p + 3]] += da
                opt_b2.step(self.b2, gb2, lr=lr)
                opt_w2.step(self.w2, gw2, lr=lr, wd=wd)
                opt_b1.step(self.b1, gb1, lr=lr)
                opt_W1.step(self.W1, gW1, lr=lr, wd=wd)
                opt_bf.step(self.bf, gbf, lr=lr)
                opt_F.step(self.F, gF, lr=lr, wd=wd)


# ---------------------------------------------------------------------------
# De Novo Divisive Cavity Boltzmann DEQ (C-accelerated)
# ---------------------------------------------------------------------------
class DeNovoDivisiveBoltzmannDEQ:
    def __init__(self, mode="warm", seed=0):
        self.mode = mode  # "cold", "warm", "chessboard", "chess_waves_sleep"
        rng = random.Random(seed)
        self.F = [rng.gauss(0.0, 0.45) for _ in range(N_TF * 4 * K)]
        self.bf = [-1.5] * N_TF
        self.alpha = [rng.gauss(0.0, 0.5) for _ in range(N_TF)]
        self.b_out = [0.0]
        self.n_w = N_TF * N_TF * N_OFF
        self.r_inh = [-2.4 + rng.gauss(0.0, 0.2) for _ in range(self.n_w)]
        self.r_coop = [rng.gauss(0.0, 0.1) for _ in range(self.n_w)]
        for t in range(N_TF):
            idx0 = (t * N_TF + t) * N_OFF + MAX_D
            self.r_inh[idx0] = -20.0
            self.r_coop[idx0] = 0.0

    def _raw_affinities_c(self, seq):
        a = ArrM()
        F = self.F
        for t in range(N_TF):
            fb = t * 4 * K
            bt = self.bf[t]
            base = t * P
            for p in range(P):
                a[base + p] = bt + F[fb + seq[p]] + F[fb + 4 + seq[p + 1]] + F[fb + 8 + seq[p + 2]] + F[fb + 12 + seq[p + 3]]
        return a

    def _build_mats_c(self, gamma=1.0, chess_parity=None):
        c_inh = ArrMM()
        c_coop = ArrMM()
        if gamma == 0.0:
            return c_inh, c_coop
        for t1 in range(N_TF):
            for t2 in range(N_TF):
                base_w = (t1 * N_TF + t2) * N_OFF
                for p1 in range(P):
                    i = t1 * P + p1
                    row_off = i * M_SITES
                    for p2 in range(P):
                        if t1 == t2 and p1 == p2:
                            continue
                        if chess_parity is not None and (p2 % 2) == chess_parity:
                            continue
                        off = (p2 - p1) + MAX_D
                        q = base_w + off
                        j = t2 * P + p2
                        c_inh[row_off + j] = gamma * sigmoid(self.r_inh[q])
                        c_coop[row_off + j] = gamma * 2.0 * math.tanh(self.r_coop[q])
        return c_inh, c_coop

    def predict(self, seq):
        a = self._raw_affinities_c(seq)
        c_inh, c_coop = self._build_mats_c(gamma=1.0)
        z_out = ArrM()
        LIB.divisive_forward(M_SITES, 14, 0.5, a, c_inh, c_coop, z_out)
        return self.b_out[0] + sum(self.alpha[i // P] * z_out[i] for i in range(M_SITES))

    def verify_gradients(self, seq, y_target):
        steps, eta = 10, 0.5
        a = self._raw_affinities_c(seq)
        c_inh, c_coop = self._build_mats_c(gamma=1.0)
        al_c = ArrTF(*self.alpha)
        z_fin = ArrM()
        ga_aff = ArrM()
        gi_m = ArrMM()
        gc_m = ArrMM()
        LIB.divisive_sample_grad(
            M_SITES, P, steps, eta, a, c_inh, c_coop, al_c,
            self.b_out[0], y_target, 1.0, z_fin, ga_aff, gi_m, gc_m
        )
        eps = 1e-5

        def eval_loss():
            a2 = self._raw_affinities_c(seq)
            ci2, cc2 = self._build_mats_c(gamma=1.0)
            z2 = ArrM()
            LIB.divisive_forward(M_SITES, steps, eta, a2, ci2, cc2, z2)
            pred = self.b_out[0] + sum(self.alpha[i // P] * z2[i] for i in range(M_SITES))
            return (pred - y_target) ** 2

        # 1. Check F[0]
        g_ana_f = sum(ga_aff[p] for p in range(P) if seq[p] == 0)
        orig = self.F[0]
        self.F[0] = orig + eps
        lp = eval_loss()
        self.F[0] = orig - eps
        lm = eval_loss()
        self.F[0] = orig
        g_num_f = (lp - lm) / (2 * eps)
        assert abs(g_ana_f - g_num_f) < 1e-5 * (1.0 + abs(g_num_f)), f"F grad: {g_ana_f} vs {g_num_f}"

        # 2. Check r_inh (t1=0, t2=1, dp=+1)
        q = (0 * N_TF + 1) * N_OFF + (MAX_D + 1)
        ci_q = sigmoid(self.r_inh[q])
        g_ana_i = sum(gi_m[(0 * P + p1) * M_SITES + (1 * P + p1 + 1)] for p1 in range(P - 1)) * ci_q * (1.0 - ci_q)
        orig = self.r_inh[q]
        self.r_inh[q] = orig + eps
        lp = eval_loss()
        self.r_inh[q] = orig - eps
        lm = eval_loss()
        self.r_inh[q] = orig
        g_num_i = (lp - lm) / (2 * eps)
        assert abs(g_ana_i - g_num_i) < 1e-5 * (1.0 + abs(g_num_i)), f"r_inh grad: {g_ana_i} vs {g_num_i}"

        # 3. Check r_coop (t1=0, t2=2, dp=+4)
        q2 = (0 * N_TF + 2) * N_OFF + (MAX_D + 4)
        th = math.tanh(self.r_coop[q2])
        g_ana_c = sum(gc_m[(0 * P + p1) * M_SITES + (2 * P + p1 + 4)] for p1 in range(P - 4)) * 2.0 * (1.0 - th * th)
        orig = self.r_coop[q2]
        self.r_coop[q2] = orig + eps
        lp = eval_loss()
        self.r_coop[q2] = orig - eps
        lm = eval_loss()
        self.r_coop[q2] = orig
        g_num_c = (lp - lm) / (2 * eps)
        assert abs(g_ana_c - g_num_c) < 1e-5 * (1.0 + abs(g_num_c)), f"r_coop grad: {g_ana_c} vs {g_num_c}"

    def fit(self, seqs, y_obs, epochs=140, lr=0.03, seed=0):
        rng = random.Random(seed)
        opt_F = AdamState(len(self.F))
        opt_bf = AdamState(N_TF)
        opt_a = AdamState(N_TF)
        opt_bo = AdamState(1)
        opt_inh = AdamState(self.n_w)
        opt_coop = AdamState(self.n_w)
        n = len(seqs)
        idx = list(range(n))
        bs = 32
        steps, eta = 10, 0.5

        for ep in range(epochs):
            gamma = 1.0
            chess_parity = None
            wd_lat = 1.5e-3
            noise_lat = 0.0

            if self.mode == "cold":
                gamma = 1.0
            elif self.mode == "warm":
                gamma = 0.0 if ep < 30 else 1.0
            elif self.mode == "chessboard":
                if ep < 30:
                    gamma = 0.0
                elif ep < epochs - 25:
                    gamma = 1.0
                    chess_parity = ep % 2
                else:
                    gamma = 1.0
            elif self.mode == "chess_waves_sleep":
                if ep < 30:
                    gamma = 0.0
                elif ep < epochs - 25:
                    wave = math.cos(2.0 * math.pi * (ep - 30) / 16.0)
                    gamma = 0.65 + 0.35 * wave
                    wd_lat = 1.5e-3 * (1.0 + wave)
                    if wave < 0.0:
                        chess_parity = ep % 2
                        noise_lat = 0.025 * (-wave) * (1.0 - ep / epochs)
                else:
                    gamma = 1.0
                    wd_lat = 2.0e-3

            rng.shuffle(idx)
            for st in range(0, n, bs):
                batch = idx[st:st + bs]
                m = len(batch)
                inv_m = 1.0 / m
                c_inh, c_coop = self._build_mats_c(gamma=gamma, chess_parity=chess_parity)
                al_c = ArrTF(*self.alpha)
                gF = [0.0] * len(self.F)
                gbf = [0.0] * N_TF
                ga_out = [0.0] * N_TF
                gb_out = [0.0]
                gi_acc = ArrMM()
                gc_acc = ArrMM()
                z_fin = ArrM()
                ga_aff = ArrM()

                for bi in batch:
                    seq = seqs[bi]
                    a = self._raw_affinities_c(seq)
                    if gamma == 0.0:
                        pred = self.b_out[0]
                        z_loc = [sigmoid(a[i]) for i in range(M_SITES)]
                        for i in range(M_SITES):
                            pred += self.alpha[i // P] * z_loc[i]
                        err = 2.0 * (pred - y_obs[bi]) * inv_m
                        gb_out[0] += err
                        for i in range(M_SITES):
                            t, p = divmod(i, P)
                            zi = z_loc[i]
                            ga_out[t] += err * zi
                            dai = err * self.alpha[t] * zi * (1.0 - zi)
                            gbf[t] += dai
                            fb = t * 4 * K
                            gF[fb + seq[p]] += dai
                            gF[fb + 4 + seq[p + 1]] += dai
                            gF[fb + 8 + seq[p + 2]] += dai
                            gF[fb + 12 + seq[p + 3]] += dai
                    else:
                        err = LIB.divisive_sample_grad(
                            M_SITES, P, steps, eta, a, c_inh, c_coop, al_c,
                            self.b_out[0], y_obs[bi], inv_m, z_fin, ga_aff, gi_acc, gc_acc
                        )
                        gb_out[0] += err
                        for i in range(M_SITES):
                            t, p = divmod(i, P)
                            ga_out[t] += err * z_fin[i]
                            dai = ga_aff[i]
                            gbf[t] += dai
                            fb = t * 4 * K
                            gF[fb + seq[p]] += dai
                            gF[fb + 4 + seq[p + 1]] += dai
                            gF[fb + 8 + seq[p + 2]] += dai
                            gF[fb + 12 + seq[p + 3]] += dai

                opt_a.step(self.alpha, ga_out, lr=lr, wd=1e-4)
                opt_bo.step(self.b_out, gb_out, lr=lr)
                opt_F.step(self.F, gF, lr=lr, wd=1e-4)
                opt_bf.step(self.bf, gbf, lr=lr)

                if gamma > 0.0:
                    gr_inh = [0.0] * self.n_w
                    gr_coop = [0.0] * self.n_w
                    for t1 in range(N_TF):
                        for t2 in range(N_TF):
                            base_w = (t1 * N_TF + t2) * N_OFF
                            for p1 in range(P):
                                row_off = (t1 * P + p1) * M_SITES
                                for p2 in range(P):
                                    if t1 == t2 and p1 == p2:
                                        continue
                                    if chess_parity is not None and (p2 % 2) == chess_parity:
                                        continue
                                    off = (p2 - p1) + MAX_D
                                    q = base_w + off
                                    j = t2 * P + p2
                                    ci = sigmoid(self.r_inh[q])
                                    gr_inh[q] += gi_acc[row_off + j] * gamma * ci * (1.0 - ci)
                                    th = math.tanh(self.r_coop[q])
                                    gr_coop[q] += gc_acc[row_off + j] * gamma * 2.0 * (1.0 - th * th)
                    opt_inh.step(self.r_inh, gr_inh, lr=lr, wd=wd_lat, noise=noise_lat, rng=rng)
                    opt_coop.step(self.r_coop, gr_coop, lr=lr, wd=wd_lat * 1.5, noise=noise_lat, rng=rng)
                    for t in range(N_TF):
                        idx0 = (t * N_TF + t) * N_OFF + MAX_D
                        self.r_inh[idx0] = -20.0
                        self.r_coop[idx0] = 0.0

    def motif_recovery_r(self):
        gt = []
        for mot in MOTIFS:
            v = [0.0] * (4 * K)
            for k in range(K):
                v[4 * k + mot[k]] = 1.0
            gt.append(v)
        learned = [self.F[t * 4 * K:(t + 1) * 4 * K] for t in range(N_TF)]
        best = -1.0
        best_perm = None
        for perm in itertools.permutations(range(N_TF)):
            score = sum(pearson_r(learned[perm[t]], gt[t]) for t in range(N_TF)) / N_TF
            if score > best:
                best = score
                best_perm = perm
        return best, best_perm

    def steric_auroc(self):
        pos, neg = [], []
        for t1 in range(N_TF):
            for t2 in range(N_TF):
                base_w = (t1 * N_TF + t2) * N_OFF
                for dp in range(-MAX_D, MAX_D + 1):
                    if t1 == t2 and dp == 0:
                        continue
                    val = sigmoid(self.r_inh[base_w + dp + MAX_D])
                    if abs(dp) < 4:
                        pos.append(val)
                    else:
                        neg.append(val)
        wins = 0.0
        for p_v in pos:
            for n_v in neg:
                if p_v > n_v:
                    wins += 1.0
                elif p_v == n_v:
                    wins += 0.5
        return wins / (len(pos) * len(neg))


def main():
    chk = DeNovoDivisiveBoltzmannDEQ(mode="cold", seed=123)
    chk.verify_gradients([0, 1, 2, 3, 0, 3, 0, 1, 2, 1], 1.7)
    print("C-kernel De Novo Divisive Cavity Boltzmann gradient check PASSED (<1e-5).", flush=True)

    n_seeds = 6
    N_train, N_test, epochs = 280, 240, 140
    names = [
        "unconstrained_cnn_adam",
        "divisive_cold_adam",
        "divisive_warm_adam",
        "divisive_chessboard",
        "divisive_chess_waves_sleep",
        "divisive_shuffled_null",
    ]
    all_runs = {m: [] for m in names}

    for s in range(n_seeds):
        rng_data = random.Random(1000 + s * 37)
        tr_seqs, tr_ys, seen = make_clean_dataset(N_train, rng_data, noise_sd=0.15)
        te_seqs, te_ys, _ = make_clean_dataset(N_test, rng_data, noise_sd=0.0, forbid=seen)
        y_tr = [y[0] for y in tr_ys]
        y_te = [y[1] for y in te_ys]

        cnn = UnconstrainedCNNAdam(n_filt=8, hidden=16, seed=200 + s)
        cnn.fit(tr_seqs, y_tr, epochs=epochs, lr=0.025, seed=300 + s)
        res_cnn = evaluate_model(cnn, te_seqs, y_te, seed=s)
        res_cnn["pwm_r"] = 0.0
        res_cnn["steric_auroc"] = 0.5
        all_runs["unconstrained_cnn_adam"].append(res_cnn)

        for name, mode in [
            ("divisive_cold_adam", "cold"),
            ("divisive_warm_adam", "warm"),
            ("divisive_chessboard", "chessboard"),
            ("divisive_chess_waves_sleep", "chess_waves_sleep"),
        ]:
            mod = DeNovoDivisiveBoltzmannDEQ(mode=mode, seed=200 + s)
            mod.fit(tr_seqs, y_tr, epochs=epochs, lr=0.03, seed=300 + s)
            res = evaluate_model(mod, te_seqs, y_te, seed=s)
            res["pwm_r"], _ = mod.motif_recovery_r()
            res["steric_auroc"] = mod.steric_auroc()
            all_runs[name].append(res)

        y_shuf = y_tr[:]
        random.Random(8800 + s).shuffle(y_shuf)
        null_m = DeNovoDivisiveBoltzmannDEQ(mode="warm", seed=200 + s)
        null_m.fit(tr_seqs, y_shuf, epochs=epochs, lr=0.03, seed=300 + s)
        res_n = evaluate_model(null_m, te_seqs, y_te, seed=s)
        res_n["pwm_r"], _ = null_m.motif_recovery_r()
        res_n["steric_auroc"] = null_m.steric_auroc()
        all_runs["divisive_shuffled_null"].append(res_n)

        print(f"Finished seed {s+1}/{n_seeds}", flush=True)

    metrics = ["test_mse", "test_r", "snv_r", "flank_clutter_rms", "cascade_3tf_mae",
               "rare_tf3_ratio", "pwm_r", "steric_auroc"]
    summary = {}
    for m in names:
        summary[m] = {}
        for k in metrics:
            vals = [r[k] for r in all_runs[m]]
            mu = sum(vals) / len(vals)
            se = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) * (len(vals) - 1)))
            summary[m][k] = {"mean": round(mu, 4), "se": round(se, 4)}

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "denovo_divisive_results.json")
    with open(out_path, "w") as f:
        json.dump({"n_seeds": n_seeds, "N_train": N_train, "N_test": N_test, "epochs": epochs,
                   "summary": summary, "per_seed": all_runs}, f, indent=2)

    print("\n=== DE NOVO RAW DNA: Divisive Cavity Boltzmann + Chessboard + Brain Waves (6 seeds, Adam) ===", flush=True)
    hdr = f"{'Model':26s} | {'TestMSE':>8s} | {'SNV r':>7s} | {'Clutter':>7s} | {'3TF-Epi':>7s} | {'RareTF3':>7s} | {'PWM r':>6s} | {'SterAUC':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for m in names:
        sm = summary[m]
        print(f"{m:26s} | {sm['test_mse']['mean']:8.4f} | {sm['snv_r']['mean']:7.4f} | "
              f"{sm['flank_clutter_rms']['mean']:7.4f} | {sm['cascade_3tf_mae']['mean']:7.4f} | "
              f"{sm['rare_tf3_ratio']['mean']:7.4f} | {sm['pwm_r']['mean']:6.3f} | {sm['steric_auroc']['mean']:7.4f}")


if __name__ == "__main__":
    main()
