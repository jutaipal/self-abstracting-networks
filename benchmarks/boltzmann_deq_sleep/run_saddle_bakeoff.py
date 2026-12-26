#!/usr/bin/env python3
"""
run_saddle_bakeoff.py — Controlled Tests of:
  1. Divisive Cavity Boltzmann Equilibrium vs. Additive Contractive DEQ vs. MLP
     (testing whether removing the global additive ||W||_1 cap breaks the 0.345 wall).
  2. Pitchfork Saddle Escape Bake-Off on factorised sparse couplings W = U * V
     (initialized deep in the saddle: |U|, |V| ~ 0.02) AND on the 2x2 coupled-sign
     reachability trap from self-abstracting-networks:
       - baseline_uv            (plain Adam + weight decay)
       - temperature_langevin   (annealed Langevin noise)
       - total_weight_waves     (oscillatory decay + global gain waves: "brain waves")
       - chessboard_dropout     (red-black alternating even/odd spatial sublattice mask)
       - waves_temp_sleep       (oscillatory brain waves + thermal troughs + sober sleep)
       - spectral_kick          (exact deterministic pitchfork eigenvector kick)

Pure Python standard library (zero external dependencies).
"""

import json
import math
import os
import random

from run_benchmark import (
    L, K, P, N_TF, M_SITES, MAX_D, N_OFF,
    MOTIFS, ALPHAS, sigmoid, boltzmann_exact, make_clean_dataset, evaluate_model,
)
from run_diagnostic import true_affinities, AdamState, FixedAffinityMLP, SpatialBoltzmannAdam


# ---------------------------------------------------------------------------
# Part 1: Divisive Cavity Boltzmann Equilibrium (unbounded repulsion, [0,1] stable!)
#   z_i* = sigmoid(a_i + sum_j C+_{ij} z_j*) * prod_{j!=i} (1 - C-_{ij} z_j*)
#   where C+_{ij} >= 0 (cooperativity) and C-_{ij} in [0, 1] (steric exclusion).
#   Trained with exact unrolled damped fixed-point BPTT (12 steps, eta=0.5).
# ---------------------------------------------------------------------------
class DivisiveCavityBoltzmann:
    def __init__(self, seed=0):
        rng = random.Random(seed)
        self.alpha = [rng.gauss(0.0, 0.5) for _ in range(N_TF)]
        self.b_out = [0.0]
        self.n_w = N_TF * N_TF * N_OFF
        # Raw logits for C- = sigmoid(r_inh) in (0, 1) and C+ = softplus(r_coop) or linear
        self.r_inh = [-2.5 + rng.gauss(0.0, 0.2) for _ in range(self.n_w)]
        self.r_coop = [rng.gauss(0.0, 0.1) for _ in range(self.n_w)]
        for t in range(N_TF):
            idx0 = (t * N_TF + t) * N_OFF + MAX_D
            self.r_inh[idx0] = -20.0
            self.r_coop[idx0] = 0.0

    def _build_mats(self):
        C_inh = [[0.0] * M_SITES for _ in range(M_SITES)]
        C_coop = [[0.0] * M_SITES for _ in range(M_SITES)]
        for t1 in range(N_TF):
            for t2 in range(N_TF):
                base_w = (t1 * N_TF + t2) * N_OFF
                for p1 in range(P):
                    i = t1 * P + p1
                    ri = C_inh[i]
                    rc = C_coop[i]
                    for p2 in range(P):
                        if t1 == t2 and p1 == p2:
                            continue
                        off = (p2 - p1) + MAX_D
                        ri[t2 * P + p2] = sigmoid(self.r_inh[base_w + off])
                        # Cap cooperativity mildly so positive feedback stays bounded
                        rc[t2 * P + p2] = 2.0 * math.tanh(self.r_coop[base_w + off])
        return C_inh, C_coop

    def _forward_trace(self, a, C_inh, C_coop, steps=12, eta=0.5):
        z = [sigmoid(x) for x in a]
        trace = [z]
        sigs = []
        prods = []
        for _ in range(steps):
            z_next = [0.0] * M_SITES
            s_vec = [0.0] * M_SITES
            u_vec = [0.0] * M_SITES
            for i in range(M_SITES):
                rc = C_coop[i]
                ri = C_inh[i]
                coop = a[i]
                unb = 1.0
                for j in range(M_SITES):
                    if i == j:
                        continue
                    zj = z[j]
                    coop += rc[j] * zj
                    unb *= (1.0 - ri[j] * zj)
                si = sigmoid(coop)
                s_vec[i] = si
                u_vec[i] = unb
                z_next[i] = (1.0 - eta) * z[i] + eta * (si * unb)
            sigs.append(s_vec)
            prods.append(u_vec)
            z = z_next
            trace.append(z)
        return trace, sigs, prods

    def predict(self, seq):
        a = true_affinities(seq)
        C_inh, C_coop = self._build_mats()
        trace, _, _ = self._forward_trace(a, C_inh, C_coop, steps=16, eta=0.5)
        z = trace[-1]
        return self.b_out[0] + sum(self.alpha[i // P] * z[i] for i in range(M_SITES))

    def fit(self, seqs, y_obs, epochs=110, lr=0.04, seed=0):
        rng = random.Random(seed)
        a_all = [true_affinities(s) for s in seqs]
        opt_a = AdamState(N_TF)
        opt_bo = AdamState(1)
        opt_inh = AdamState(self.n_w)
        opt_coop = AdamState(self.n_w)
        n = len(seqs)
        idx = list(range(n))
        bs = 32
        steps, eta = 10, 0.5

        for _ in range(epochs):
            rng.shuffle(idx)
            for st in range(0, n, bs):
                batch = idx[st:st + bs]
                m = len(batch)
                C_inh, C_coop = self._build_mats()
                ga_out = [0.0] * N_TF
                gb_out = [0.0]
                g_inh_mat = [[0.0] * M_SITES for _ in range(M_SITES)]
                g_coop_mat = [[0.0] * M_SITES for _ in range(M_SITES)]

                for bi in batch:
                    a = a_all[bi]
                    trace, sigs, prods = self._forward_trace(a, C_inh, C_coop, steps=steps, eta=eta)
                    z_fin = trace[-1]
                    pred = self.b_out[0] + sum(self.alpha[i // P] * z_fin[i] for i in range(M_SITES))
                    err = 2.0 * (pred - y_obs[bi]) / m
                    gb_out[0] += err
                    gz = [err * self.alpha[i // P] for i in range(M_SITES)]
                    for i in range(M_SITES):
                        ga_out[i // P] += err * z_fin[i]

                    # Backprop through damped equilibrium trace
                    for step_idx in range(steps - 1, -1, -1):
                        z_prev = trace[step_idx]
                        s_vec = sigs[step_idx]
                        u_vec = prods[step_idx]
                        gz_prev = [(1.0 - eta) * gz[i] for i in range(M_SITES)]
                        for i in range(M_SITES):
                            g_tgt = eta * gz[i]
                            if abs(g_tgt) < 1e-12:
                                continue
                            si = s_vec[i]
                            ui = u_vec[i]
                            # d/d(coop_i) = g_tgt * ui * si*(1-si)
                            g_coop_i = g_tgt * ui * si * (1.0 - si)
                            rc = C_coop[i]
                            ri = C_inh[i]
                            gc_row = g_coop_mat[i]
                            gi_row = g_inh_mat[i]
                            for j in range(M_SITES):
                                if i == j:
                                    continue
                                zj = z_prev[j]
                                gc_row[j] += g_coop_i * zj
                                gz_prev[j] += g_coop_i * rc[j]
                                denom = max(1e-6, 1.0 - ri[j] * zj)
                                # d(ui)/d(ri[j]*zj) = -ui / denom
                                g_prod_ij = -g_tgt * si * (ui / denom)
                                gi_row[j] += g_prod_ij * zj
                                gz_prev[j] += g_prod_ij * ri[j]
                        gz = gz_prev

                # Aggregate to translation-equivariant logits
                gr_inh = [0.0] * self.n_w
                gr_coop = [0.0] * self.n_w
                for t1 in range(N_TF):
                    for t2 in range(N_TF):
                        base_w = (t1 * N_TF + t2) * N_OFF
                        for p1 in range(P):
                            i = t1 * P + p1
                            for p2 in range(P):
                                if t1 == t2 and p1 == p2:
                                    continue
                                off = (p2 - p1) + MAX_D
                                q = base_w + off
                                ci = sigmoid(self.r_inh[q])
                                gr_inh[q] += g_inh_mat[i][t2 * P + p2] * ci * (1.0 - ci)
                                th = math.tanh(self.r_coop[q])
                                gr_coop[q] += g_coop_mat[i][t2 * P + p2] * 2.0 * (1.0 - th * th)

                opt_a.step(self.alpha, ga_out, lr=lr, wd=1e-4)
                opt_bo.step(self.b_out, gb_out, lr=lr)
                opt_inh.step(self.r_inh, gr_inh, lr=lr, wd=1e-3)
                opt_coop.step(self.r_coop, gr_coop, lr=lr, wd=2e-3)
                for t in range(N_TF):
                    idx0 = (t * N_TF + t) * N_OFF + MAX_D
                    self.r_inh[idx0] = -20.0
                    self.r_coop[idx0] = 0.0


# ---------------------------------------------------------------------------
# Part 2A: Pitchfork Saddle Escape Bake-Off on Factorised W = U * V (init 0.02!)
# ---------------------------------------------------------------------------
def train_uv_saddle_method(method, seqs, y_obs, seed=0, epochs=110, lr=0.03):
    """Train SpatialBoltzmannAdam(fixed_aff=True, factorised_uv=True) starting DEEP in pitchfork saddle."""
    net = SpatialBoltzmannAdam(mode="cold_deq", fixed_aff=True, factorised_uv=True, seed=seed)
    # Place U, V deep inside the pitchfork saddle (|U|, |V| ~ 0.02 -> |W| ~ 0.0004!)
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
    base_wd = 0.008  # nontrivial L1-equivalent shrinkage on U*V that creates a real saddle barrier!

    for ep in range(epochs):
        # Mechanism-specific dynamics
        gamma = 1.0
        cur_wd = base_wd
        noise_uv = 0.0
        chess_parity = None  # None = no mask; 0 or 1 = mask even/odd spatial positions

        if method == "baseline_uv":
            pass
        elif method == "temperature_langevin":
            # Smoothly annealed Langevin temperature (stops last 20 epochs for clean convergence)
            if ep < epochs - 20:
                noise_uv = 0.04 * (1.0 - ep / (epochs - 20))
        elif method == "total_weight_waves":
            # Brain-wave oscillatory weight decay & coupling gain wave (period 18 epochs)
            # Final 18 epochs sober consolidation at nominal gamma=1.0, cur_wd=base_wd
            if ep < epochs - 18:
                phi_w = 2.0 * math.pi * ep / 18.0
                cur_wd = base_wd * (1.0 + math.cos(phi_w))  # oscillates 0 .. 2*base_wd
                gamma = 0.65 + 0.35 * math.cos(phi_w)       # oscillates 0.3 .. 1.0
        elif method == "chessboard_dropout":
            # Alternating red-black spatial sublattice masking (even vs odd pos) for first 80% of training
            if ep < int(0.80 * epochs):
                chess_parity = ep % 2
        elif method == "waves_temp_sleep":
            # Brain waves + thermal pulses in low-decay troughs + sober high-decay consolidation crests
            if ep < epochs - 20:
                phi_w = 2.0 * math.pi * ep / 18.0
                wave = math.cos(phi_w)  # +1 crest (sober sleep), -1 trough (relaxed/drunken)
                cur_wd = base_wd * (1.0 + wave)
                gamma = 0.65 + 0.35 * wave
                if wave < 0.0:
                    noise_uv = 0.035 * (-wave) * (1.0 - ep / epochs)
        elif method == "spectral_kick":
            # Exact deterministic pitchfork eigenvector kick when |g_W| > wd and |U|, |V| stalled near 0
            pass

        rng.shuffle(idx)
        for st in range(0, n, bs):
            batch = idx[st:st + bs]
            m = len(batch)
            M, m_scale = net._effective_W_mat(gamma=gamma)
            # Apply chessboard spatial mask to M (silencing odd or even incoming positions)
            if chess_parity is not None:
                M_use = [[0.0] * M_SITES for _ in range(M_SITES)]
                for i in range(M_SITES):
                    for j in range(M_SITES):
                        if (j % P) % 2 != chess_parity:
                            M_use[i][j] = M[i][j] * 1.5  # keep expected coupling scale
                M = M_use

            ga_out = [0.0] * N_TF
            gb_out = [0.0]
            gM = [[0.0] * M_SITES for _ in range(M_SITES)]

            for bi in batch:
                a = a_cached[bi]
                z, z_in = net._forward_sites(a, M, gamma=gamma, pairwise_only=False)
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
            eff_g = gamma * m_scale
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
                            gW[base_w + (p2 - p1) + MAX_D] += gmi[t2 * P + p2] * eff_g

            # Exact deterministic spectral kick along unstable pitchfork eigenvector
            if method == "spectral_kick" and ep < epochs - 15:
                for q in range(net.n_w):
                    if abs(net.U[q]) < 0.08 and abs(net.V[q]) < 0.08 and abs(gW[q]) > base_wd:
                        sgn = -1.0 if gW[q] > 0.0 else 1.0  # want U*V to move opposite gW
                        net.U[q] = 0.15
                        net.V[q] = sgn * 0.15

            gU = [gW[q] * net.V[q] for q in range(net.n_w)]
            gV = [gW[q] * net.U[q] for q in range(net.n_w)]
            opt_U.step(net.U, gU, lr=lr, wd=cur_wd, noise=noise_uv, rng=rng)
            opt_V.step(net.V, gV, lr=lr, wd=cur_wd, noise=noise_uv, rng=rng)
            for t in range(N_TF):
                idx0 = (t * N_TF + t) * N_OFF + MAX_D
                net.U[idx0] = 0.0
                net.V[idx0] = 0.0

    # Also measure fraction of active weights (|U*V| > 0.1) to see sparsity vs saddle escape!
    active_w = sum(1 for q in range(net.n_w) if abs(net.U[q] * net.V[q]) > 0.1)
    return net, active_w


# ---------------------------------------------------------------------------
# Part 2B: Exact 2x2 Coupled-Sign Reachability Trap (from SAN README.md!)
#   Target T = [[1, 1], [1, 1]], weights M_wt = [[4, 1], [1, 4]], P = u v^T,
#   Loss = sum M_wt_ij (u_i v_j - 1)^2 + 0.05*(||u||^2 + ||v||^2)
#   Trapped local minimum: u = [0.75, -0.75], v = [0.75, -0.75] (Loss ~ 0.854)
#   Global optimum:        u = [0.98, +0.98], v = [0.98, +0.98] (Loss ~ 0.092)
# ---------------------------------------------------------------------------
def trap_loss_and_grad(u, v, lam=0.05, mask_diag=False, mask_off=False):
    wt = [[4.0, 1.0], [1.0, 4.0]]
    if mask_diag:
        wt[0][0] = wt[1][1] = 0.0
    if mask_off:
        wt[0][1] = wt[1][0] = 0.0
    loss = lam * (u[0]**2 + u[1]**2 + v[0]**2 + v[1]**2)
    gu = [2 * lam * u[0], 2 * lam * u[1]]
    gv = [2 * lam * v[0], 2 * lam * v[1]]
    for i in range(2):
        for j in range(2):
            e = u[i] * v[j] - 1.0
            loss += wt[i][j] * e * e
            g = 2.0 * wt[i][j] * e
            gu[i] += g * v[j]
            gv[j] += g * u[i]
    return loss, gu, gv


def run_2x2_trap_bakeoff(n_trials=30):
    methods = ["baseline_gd", "temperature_langevin", "total_weight_waves",
               "chessboard_sublattice", "waves_temp_sleep"]
    out = {}
    for meth in methods:
        escaped = 0
        final_losses = []
        for tr in range(n_trials):
            rng = random.Random(6000 + tr)
            # Start right inside the strict local minimum trap!
            u = [0.75 + rng.gauss(0.0, 0.03), -0.75 + rng.gauss(0.0, 0.03)]
            v = [0.75 + rng.gauss(0.0, 0.03), -0.75 + rng.gauss(0.0, 0.03)]
            steps = 600
            lr = 0.03
            for t in range(steps):
                lam = 0.05
                noise = 0.0
                m_diag = m_off = False
                if meth == "baseline_gd":
                    pass
                elif meth == "temperature_langevin":
                    if t < steps - 150:
                        noise = 0.14 * (1.0 - t / (steps - 150))
                elif meth == "total_weight_waves":
                    # Oscillate decay high enough in sleep crest to shrink trapped signs toward 0!
                    if t < steps - 150:
                        wave = math.cos(2.0 * math.pi * t / 60.0)
                        lam = 0.05 + 2.2 * max(0.0, wave)
                elif meth == "chessboard_sublattice":
                    # Alternate masking diagonal vs off-diagonal terms (red-black chessboard!)
                    if t < steps - 150:
                        if (t // 20) % 2 == 0:
                            m_diag = True   # temporarily turn off strong diagonal!
                        else:
                            m_off = True
                elif meth == "waves_temp_sleep":
                    if t < steps - 150:
                        wave = math.cos(2.0 * math.pi * t / 60.0)
                        lam = 0.05 + 2.2 * max(0.0, wave)
                        if wave > 0.0:
                            noise = 0.10 * wave
                _, gu, gv = trap_loss_and_grad(u, v, lam=lam, mask_diag=m_diag, mask_off=m_off)
                for i in range(2):
                    u[i] -= lr * gu[i] + (rng.gauss(0.0, noise) if noise > 0 else 0.0)
                    v[i] -= lr * gv[i] + (rng.gauss(0.0, noise) if noise > 0 else 0.0)
            loss_fin, _, _ = trap_loss_and_grad(u, v, lam=0.05)
            final_losses.append(loss_fin)
            if loss_fin < 0.25:
                escaped += 1
        out[meth] = {
            "escape_rate": round(escaped / n_trials, 4),
            "escaped_count": f"{escaped}/{n_trials}",
            "mean_final_loss": round(sum(final_losses) / n_trials, 4),
        }
    return out


def main():
    n_seeds = 4
    N_train, N_test = 280, 240

    # Part 1: Divisive Cavity Boltzmann vs MLP & Additive DEQ (4 seeds)
    div_runs = {"divisive_cavity_deq": []}
    # Part 2A: Pitchfork Saddle Escape Bake-Off on U*V (4 seeds)
    saddle_methods = ["baseline_uv", "temperature_langevin", "total_weight_waves",
                      "chessboard_dropout", "waves_temp_sleep", "spectral_kick"]
    sad_runs = {m: [] for m in saddle_methods}
    sad_active = {m: [] for m in saddle_methods}

    for s in range(n_seeds):
        rng_data = random.Random(1000 + s * 37)
        tr_seqs, tr_ys, seen = make_clean_dataset(N_train, rng_data, noise_sd=0.15)
        te_seqs, te_ys, _ = make_clean_dataset(N_test, rng_data, noise_sd=0.0, forbid=seen)
        y_tr = [y[0] for y in tr_ys]
        y_te = [y[1] for y in te_ys]

        # Part 1
        div_m = DivisiveCavityBoltzmann(seed=200 + s)
        div_m.fit(tr_seqs, y_tr, epochs=110, lr=0.04, seed=300 + s)
        div_runs["divisive_cavity_deq"].append(evaluate_model(div_m, te_seqs, y_te, seed=s))

        # Part 2A
        for meth in saddle_methods:
            net, act_w = train_uv_saddle_method(meth, tr_seqs, y_tr, seed=s, epochs=110, lr=0.03)
            sad_runs[meth].append(evaluate_model(net, te_seqs, y_te, seed=s))
            sad_active[meth].append(act_w)

        print(f"Finished seed {s+1}/{n_seeds}")

    def agg(runs):
        out = {}
        for m, lst in runs.items():
            out[m] = {}
            for k in ["test_mse", "snv_r", "flank_clutter_rms", "cascade_3tf_mae", "rare_tf3_ratio"]:
                vals = [r[k] for r in lst]
                mu = sum(vals) / len(vals)
                se = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) * (len(vals) - 1)))
                out[m][k] = {"mean": round(mu, 4), "se": round(se, 4)}
        return out

    div_sum = agg(div_runs)
    sad_sum = agg(sad_runs)
    for m in saddle_methods:
        sad_sum[m]["mean_active_W"] = round(sum(sad_active[m]) / len(sad_active[m]), 1)

    trap_sum = run_2x2_trap_bakeoff(n_trials=30)

    print("\n=== PART 1: Divisive Cavity Boltzmann DEQ (Fixed Affinities, 4 seeds; compare MLP=0.1824, AddDEQ=0.3455) ===")
    sm = div_sum["divisive_cavity_deq"]
    print(f"  divisive_cavity_deq : TestMSE={sm['test_mse']['mean']:.4f} +/- {sm['test_mse']['se']:.4f} | "
          f"SNV r={sm['snv_r']['mean']:.4f} | Clutter={sm['flank_clutter_rms']['mean']:.4f} | "
          f"3TF-Epi={sm['cascade_3tf_mae']['mean']:.4f} | RareTF3={sm['rare_tf3_ratio']['mean']:.4f}")

    print("\n=== PART 2A: Pitchfork Saddle Escape Bake-Off on U*V (init=0.02, wd=0.008, 4 seeds) ===")
    hdr = f"{'Method':22s} | {'TestMSE':>8s} | {'SNV r':>7s} | {'Clutter':>8s} | {'3TF-Epi':>8s} | {'RareTF3':>8s} | {'ActW':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for m in saddle_methods:
        sm = sad_sum[m]
        print(f"{m:22s} | {sm['test_mse']['mean']:8.4f} | {sm['snv_r']['mean']:7.4f} | "
              f"{sm['flank_clutter_rms']['mean']:8.4f} | {sm['cascade_3tf_mae']['mean']:8.4f} | "
              f"{sm['rare_tf3_ratio']['mean']:8.4f} | {sm['mean_active_W']:5.1f}")

    print("\n=== PART 2B: Exact 2x2 Coupled-Sign Reachability Trap Escape (30 trapped starts, opt=0.092, trap=0.854) ===")
    for m, v in trap_sum.items():
        print(f"  {m:24s}: escaped={v['escaped_count']:>6s} ({v['escape_rate']*100:5.1f}%) | mean_final_loss={v['mean_final_loss']:.4f}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saddle_bakeoff_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "part1_divisive_cavity": div_sum,
            "part2a_uv_pitchfork_bakeoff": sad_sum,
            "part2b_2x2_coupled_sign_trap": trap_sum,
        }, f, indent=2)


if __name__ == "__main__":
    main()
