#!/usr/bin/env python3
"""
run_diagnostic.py — Controlled follow-up diagnosing why Pilot 1 stalled at 3TF-Epi ~ 1.60.

Tests TWO clean controlled ablations (4 seeds each, pure Python):
  Part A (Fixed-affinity interaction isolation):
    Supplies exact motif affinities a_{t,p}(x) and trains ONLY the interaction layer
    with Adam: Unconstrained MLP vs. Pairwise-only Steric vs. Boltzmann DEQ (direct W)
    vs. Boltzmann DEQ (factorised U*V) vs. Alternating Sleep/Drunken DEQ.
    -> Isolates whether contractive cyclic DEQ genuinely beats pairwise steric & MLP
       on the 3-TF cascade (A -> -|B -> -|C) and 1-bp SNV clutter!

  Part B (De novo from raw DNA with Adam + non-stalled W):
    Re-runs full de novo sequence learning with Adam (eliminating the U*V pitchfork
    stall observed in Pilot 1), comparing Unconstrained CNN, Pairwise Steric,
    Cold-Start DEQ, Warm-Start DEQ, and Targeted-Sleep DEQ (relaxing/perturbing
    coupling gamma & W while keeping motif filters sharp).
"""

import json
import math
import os
import random

from run_benchmark import (
    L, K, P, N_TF, M_SITES, MAX_D, N_OFF,
    MOTIFS, ALPHAS, BETA_E, OFFSET_E,
    sigmoid, boltzmann_exact, plant, make_clean_dataset,
    evaluate_model, pearson_r,
)


def true_affinities(seq):
    a = [0.0] * M_SITES
    for t in range(N_TF):
        mot = MOTIFS[t]
        b = BETA_E[t]
        off = OFFSET_E[t]
        base = t * P
        for p in range(P):
            matches = (
                (1 if seq[p] == mot[0] else 0)
                + (1 if seq[p + 1] == mot[1] else 0)
                + (1 if seq[p + 2] == mot[2] else 0)
                + (1 if seq[p + 3] == mot[3] else 0)
            )
            a[base + p] = b * (matches - off)
    return a


class AdamState:
    def __init__(self, shape_n):
        self.m = [0.0] * shape_n
        self.v = [0.0] * shape_n
        self.t = 0

    def step(self, params, grads, lr=0.02, wd=0.0, b1=0.9, b2=0.999, eps=1e-8, noise=0.0, rng=None):
        self.t += 1
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for i in range(len(params)):
            g = grads[i] + wd * params[i]
            mi = b1 * self.m[i] + (1.0 - b1) * g
            vi = b2 * self.v[i] + (1.0 - b2) * (g * g)
            self.m[i] = mi
            self.v[i] = vi
            step_val = -lr * (mi / bc1) / (math.sqrt(vi / bc2) + eps)
            if noise > 0.0 and rng is not None:
                step_val += rng.gauss(0.0, noise)
            params[i] += step_val


# ---------------------------------------------------------------------------
# Part A: Interaction-only models on known affinities (MLP vs Pairwise vs DEQ)
# ---------------------------------------------------------------------------
class FixedAffinityMLP:
    def __init__(self, hidden=24, seed=0):
        rng = random.Random(seed)
        self.nh = hidden
        self.W1 = [rng.gauss(0.0, 1.0 / math.sqrt(M_SITES)) for _ in range(hidden * M_SITES)]
        self.b1 = [0.0] * hidden
        self.w2 = [rng.gauss(0.0, 1.0 / math.sqrt(hidden)) for _ in range(hidden)]
        self.b2 = [0.0]

    def predict(self, seq):
        a = [sigmoid(x) for x in true_affinities(seq)]
        out = self.b2[0]
        for j in range(self.nh):
            base = j * M_SITES
            s = self.b1[j]
            for i in range(M_SITES):
                s += self.W1[base + i] * a[i]
            out += self.w2[j] * math.tanh(s)
        return out

    def fit(self, seqs, y_obs, epochs=120, lr=0.02, seed=0):
        rng = random.Random(seed)
        a_all = [[sigmoid(x) for x in true_affinities(s)] for s in seqs]
        opt_W1 = AdamState(len(self.W1))
        opt_b1 = AdamState(len(self.b1))
        opt_w2 = AdamState(len(self.w2))
        opt_b2 = AdamState(1)
        idx = list(range(len(seqs)))
        bs = 32
        for _ in range(epochs):
            rng.shuffle(idx)
            for st in range(0, len(seqs), bs):
                batch = idx[st:st + bs]
                m = len(batch)
                gW1 = [0.0] * len(self.W1)
                gb1 = [0.0] * self.nh
                gw2 = [0.0] * self.nh
                gb2 = [0.0]
                for bi in batch:
                    a = a_all[bi]
                    h = [0.0] * self.nh
                    pred = self.b2[0]
                    for j in range(self.nh):
                        base = j * M_SITES
                        s = self.b1[j]
                        for i in range(M_SITES):
                            s += self.W1[base + i] * a[i]
                        hj = math.tanh(s)
                        h[j] = hj
                        pred += self.w2[j] * hj
                    err = 2.0 * (pred - y_obs[bi]) / m
                    gb2[0] += err
                    for j in range(self.nh):
                        gw2[j] += err * h[j]
                        dh = err * self.w2[j] * (1.0 - h[j] * h[j])
                        gb1[j] += dh
                        base = j * M_SITES
                        for i in range(M_SITES):
                            gW1[base + i] += dh * a[i]
                opt_W1.step(self.W1, gW1, lr=lr, wd=1e-4)
                opt_b1.step(self.b1, gb1, lr=lr)
                opt_w2.step(self.w2, gw2, lr=lr, wd=1e-4)
                opt_b2.step(self.b2, gb2, lr=lr)


class SpatialBoltzmannAdam:
    """Supports both fixed-affinity (Part A) and de novo raw-DNA (Part B) with Adam + direct W or U*V."""
    def __init__(self, mode="warm_deq", fixed_aff=False, factorised_uv=False, seed=0):
        self.mode = mode
        self.fixed_aff = fixed_aff
        self.factorised_uv = factorised_uv
        rng = random.Random(seed)
        self.F = [rng.gauss(0.0, 0.45) for _ in range(N_TF * 4 * K)]
        self.bf = [-1.5] * N_TF
        self.alpha = [rng.gauss(0.0, 0.5) for _ in range(N_TF)]
        self.b_out = [0.0]
        self.n_w = N_TF * N_TF * N_OFF
        if factorised_uv:
            self.U = [rng.gauss(0.0, 0.35) for _ in range(self.n_w)]
            self.V = [rng.gauss(0.0, 0.35) for _ in range(self.n_w)]
            self.W = None
        else:
            self.W = [rng.gauss(0.0, 0.1) for _ in range(self.n_w)]
            self.U = self.V = None
        for t in range(N_TF):
            idx0 = (t * N_TF + t) * N_OFF + MAX_D
            if factorised_uv:
                self.U[idx0] = 0.0
                self.V[idx0] = 0.0
            else:
                self.W[idx0] = 0.0

    def _w_val(self, idx):
        return self.U[idx] * self.V[idx] if self.factorised_uv else self.W[idx]

    def _effective_W_mat(self, gamma=1.0):
        M = [[0.0] * M_SITES for _ in range(M_SITES)]
        if gamma == 0.0:
            return M, 1.0
        for t1 in range(N_TF):
            for t2 in range(N_TF):
                base_w = (t1 * N_TF + t2) * N_OFF
                for p1 in range(P):
                    i = t1 * P + p1
                    row = M[i]
                    for p2 in range(P):
                        if t1 == t2 and p1 == p2:
                            continue
                        off = (p2 - p1) + MAX_D
                        row[t2 * P + p2] = gamma * self._w_val(base_w + off)
        cap = 3.5  # ||diag(sigma') M|| <= 0.25 * 3.5 = 0.875 < 1
        scale = 1.0
        for i in range(M_SITES):
            rs = sum(abs(x) for x in M[i])
            if rs > cap:
                scale = min(scale, cap / rs)
        for j in range(M_SITES):
            cs = sum(abs(M[i][j]) for i in range(M_SITES))
            if cs > cap:
                scale = min(scale, cap / cs)
        if scale < 1.0:
            for i in range(M_SITES):
                row = M[i]
                for j in range(M_SITES):
                    row[j] *= scale
        return M, scale

    def _raw_affinities(self, seq):
        if self.fixed_aff:
            return true_affinities(seq)
        a = [0.0] * M_SITES
        for t in range(N_TF):
            fbase = t * 4 * K
            bt = self.bf[t]
            base = t * P
            for p in range(P):
                s = bt
                for k in range(K):
                    s += self.F[fbase + 4 * k + seq[p + k]]
                a[base + p] = s
        return a

    def _forward_sites(self, a, M, gamma=1.0, pairwise_only=False):
        z0 = [sigmoid(x) for x in a]
        if gamma == 0.0:
            return z0, None
        if pairwise_only:
            z1 = [0.0] * M_SITES
            for i in range(M_SITES):
                row = M[i]
                s = a[i]
                for j in range(M_SITES):
                    s += row[j] * z0[j]
                z1[i] = sigmoid(s)
            return z1, z0
        z = z0[:]
        for _ in range(40):
            max_diff = 0.0
            z_next = [0.0] * M_SITES
            for i in range(M_SITES):
                row = M[i]
                s = a[i]
                for j in range(M_SITES):
                    s += row[j] * z[j]
                zi = sigmoid(s)
                d = abs(zi - z[i])
                if d > max_diff:
                    max_diff = d
                z_next[i] = zi
            z = z_next
            if max_diff < 1e-7:
                break
        return z, z

    def predict(self, seq):
        a = self._raw_affinities(seq)
        M, _ = self._effective_W_mat(gamma=1.0)
        z, _ = self._forward_sites(a, M, gamma=1.0, pairwise_only=(self.mode == "pairwise"))
        return self.b_out[0] + sum(self.alpha[i // P] * z[i] for i in range(M_SITES))

    def fit(self, seqs, y_obs, epochs=120, lr=0.03, wd_w=1e-3, seed=0):
        rng = random.Random(seed)
        a_cached = [true_affinities(s) for s in seqs] if self.fixed_aff else None
        opt_F = AdamState(len(self.F))
        opt_bf = AdamState(N_TF)
        opt_a = AdamState(N_TF)
        opt_bo = AdamState(1)
        if self.factorised_uv:
            opt_U = AdamState(self.n_w)
            opt_V = AdamState(self.n_w)
        else:
            opt_W = AdamState(self.n_w)

        n = len(seqs)
        idx = list(range(n))
        bs = 32
        pairwise_only = (self.mode == "pairwise")

        for ep in range(epochs):
            noise_w = 0.0
            cur_wd = wd_w
            if self.mode in ("pairwise", "cold_deq"):
                gamma = 1.0
            elif self.mode == "warm_deq":
                gamma = 0.0 if ep < int(0.30 * epochs) else 1.0
            elif self.mode == "sleep_drunken_deq":
                # Targeted Wake-Sleep: relax ONLY lateral coupling gamma & perturb lateral W
                # during drunken phases (keeping motif filters sharp!), alternate with sober DEQ + L1/L2 pruning!
                if ep < 25:
                    gamma = 0.0
                elif ep >= epochs - 30:
                    gamma = 1.0
                    cur_wd = wd_w * 2.0
                else:
                    phase = ((ep - 25) // 12) % 2
                    if phase == 0:
                        gamma = 1.0
                        cur_wd = wd_w * 2.0
                    else:
                        gamma = 0.2
                        noise_w = 0.03 * max(0.2, 1.0 - ep / epochs)
                        cur_wd = 0.0

            rng.shuffle(idx)
            for st in range(0, n, bs):
                batch = idx[st:st + bs]
                m = len(batch)
                M, m_scale = self._effective_W_mat(gamma=gamma)
                gF = [0.0] * len(self.F)
                gbf = [0.0] * N_TF
                ga_out = [0.0] * N_TF
                gb_out = [0.0]
                gM = [[0.0] * M_SITES for _ in range(M_SITES)] if gamma > 0 else None

                for bi in batch:
                    a = a_cached[bi] if self.fixed_aff else self._raw_affinities(seqs[bi])
                    z, z_in = self._forward_sites(a, M, gamma=gamma, pairwise_only=pairwise_only)
                    pred = self.b_out[0] + sum(self.alpha[i // P] * z[i] for i in range(M_SITES))
                    err = 2.0 * (pred - y_obs[bi]) / m
                    gb_out[0] += err
                    for i in range(M_SITES):
                        ga_out[i // P] += err * z[i]

                    if gamma == 0.0:
                        ga = [err * self.alpha[i // P] * z[i] * (1.0 - z[i]) for i in range(M_SITES)]
                        v = None
                    elif pairwise_only:
                        v = [err * self.alpha[i // P] * z[i] * (1.0 - z[i]) for i in range(M_SITES)]
                        ga = v[:]
                        if not self.fixed_aff:
                            for j in range(M_SITES):
                                s = 0.0
                                for i in range(M_SITES):
                                    s += v[i] * M[i][j]
                                ga[j] += s * z_in[j] * (1.0 - z_in[j])
                    else:
                        gz = [err * self.alpha[i // P] for i in range(M_SITES)]
                        sigp = [zi * (1.0 - zi) for zi in z]
                        v = [sigp[i] * gz[i] for i in range(M_SITES)]
                        for _ in range(40):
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
                        ga = v

                    if not self.fixed_aff:
                        seq = seqs[bi]
                        for i in range(M_SITES):
                            t, p = divmod(i, P)
                            dai = ga[i]
                            gbf[t] += dai
                            fbase = t * 4 * K
                            for k in range(K):
                                gF[fbase + 4 * k + seq[p + k]] += dai
                    if v is not None:
                        for i in range(M_SITES):
                            vi = v[i]
                            if vi == 0.0:
                                continue
                            gmi = gM[i]
                            for j in range(M_SITES):
                                gmi[j] += vi * z_in[j]

                opt_a.step(self.alpha, ga_out, lr=lr, wd=1e-4)
                opt_bo.step(self.b_out, gb_out, lr=lr)
                if not self.fixed_aff:
                    opt_F.step(self.F, gF, lr=lr, wd=1e-4)
                    opt_bf.step(self.bf, gbf, lr=lr)
                if gM is not None:
                    eff_g = gamma * m_scale
                    gW = [0.0] * self.n_w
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
                    if self.factorised_uv:
                        gU = [gW[q] * self.V[q] for q in range(self.n_w)]
                        gV = [gW[q] * self.U[q] for q in range(self.n_w)]
                        opt_U.step(self.U, gU, lr=lr, wd=cur_wd, noise=noise_w, rng=rng)
                        opt_V.step(self.V, gV, lr=lr, wd=cur_wd, noise=noise_w, rng=rng)
                        for t in range(N_TF):
                            idx0 = (t * N_TF + t) * N_OFF + MAX_D
                            self.U[idx0] = 0.0
                            self.V[idx0] = 0.0
                    else:
                        opt_W.step(self.W, gW, lr=lr, wd=cur_wd, noise=noise_w, rng=rng)
                        for t in range(N_TF):
                            self.W[(t * N_TF + t) * N_OFF + MAX_D] = 0.0


def summarize(all_runs):
    metrics = ["test_mse", "test_r", "snv_r", "flank_clutter_rms", "cascade_3tf_mae", "rare_tf3_ratio"]
    out = {}
    for m, runs in all_runs.items():
        out[m] = {}
        for k in metrics:
            vals = [r[k] for r in runs]
            mean = sum(vals) / len(vals)
            se = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) * (len(vals) - 1)))
            out[m][k] = {"mean": round(mean, 4), "se": round(se, 4)}
    return out


def print_table(title, summary):
    print(f"\n=== {title} ===")
    hdr = f"{'Model':24s} | {'TestMSE':>8s} | {'SNV r':>7s} | {'Clutter':>8s} | {'3TF-Epi':>8s} | {'RareTF3':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for m, sm in summary.items():
        print(f"{m:24s} | {sm['test_mse']['mean']:8.4f} | {sm['snv_r']['mean']:7.4f} | "
              f"{sm['flank_clutter_rms']['mean']:8.4f} | {sm['cascade_3tf_mae']['mean']:8.4f} | "
              f"{sm['rare_tf3_ratio']['mean']:8.4f}")


def main():
    n_seeds = 4
    N_train, N_test, epochs = 280, 240, 110

    # Part A: Known affinities (isolating interaction architecture)
    part_a_models = ["mlp_fixed_aff", "pairwise_fixed_aff", "deq_directW_fixed_aff", "deq_uv_fixed_aff", "sleep_deq_fixed_aff"]
    runs_a = {m: [] for m in part_a_models}

    # Part B: Full de novo from raw 1-hot DNA with Adam + direct W
    part_b_models = ["pairwise_adam", "cold_deq_adam", "warm_deq_adam", "sleep_drunken_deq_adam"]
    runs_b = {m: [] for m in part_b_models}

    for s in range(n_seeds):
        rng_data = random.Random(1000 + s * 37)
        tr_seqs, tr_ys, seen = make_clean_dataset(N_train, rng_data, noise_sd=0.15)
        te_seqs, te_ys, _ = make_clean_dataset(N_test, rng_data, noise_sd=0.0, forbid=seen)
        y_tr = [y[0] for y in tr_ys]
        y_te = [y[1] for y in te_ys]

        # Part A
        m_mlp = FixedAffinityMLP(hidden=24, seed=200 + s)
        m_mlp.fit(tr_seqs, y_tr, epochs=epochs, lr=0.02, seed=300 + s)
        runs_a["mlp_fixed_aff"].append(evaluate_model(m_mlp, te_seqs, y_te, seed=s))

        m_pw = SpatialBoltzmannAdam(mode="pairwise", fixed_aff=True, factorised_uv=False, seed=200 + s)
        m_pw.fit(tr_seqs, y_tr, epochs=epochs, lr=0.03, seed=300 + s)
        runs_a["pairwise_fixed_aff"].append(evaluate_model(m_pw, te_seqs, y_te, seed=s))

        m_deq = SpatialBoltzmannAdam(mode="cold_deq", fixed_aff=True, factorised_uv=False, seed=200 + s)
        m_deq.fit(tr_seqs, y_tr, epochs=epochs, lr=0.03, seed=300 + s)
        runs_a["deq_directW_fixed_aff"].append(evaluate_model(m_deq, te_seqs, y_te, seed=s))

        m_uv = SpatialBoltzmannAdam(mode="cold_deq", fixed_aff=True, factorised_uv=True, seed=200 + s)
        m_uv.fit(tr_seqs, y_tr, epochs=epochs, lr=0.03, seed=300 + s)
        runs_a["deq_uv_fixed_aff"].append(evaluate_model(m_uv, te_seqs, y_te, seed=s))

        m_slp = SpatialBoltzmannAdam(mode="sleep_drunken_deq", fixed_aff=True, factorised_uv=False, seed=200 + s)
        m_slp.fit(tr_seqs, y_tr, epochs=epochs, lr=0.03, seed=300 + s)
        runs_a["sleep_deq_fixed_aff"].append(evaluate_model(m_slp, te_seqs, y_te, seed=s))

        # Part B (de novo raw DNA with Adam + direct W)
        for name, mode in [("pairwise_adam", "pairwise"), ("cold_deq_adam", "cold_deq"),
                           ("warm_deq_adam", "warm_deq"), ("sleep_drunken_deq_adam", "sleep_drunken_deq")]:
            mod = SpatialBoltzmannAdam(mode=mode, fixed_aff=False, factorised_uv=False, seed=200 + s)
            mod.fit(tr_seqs, y_tr, epochs=epochs, lr=0.03, seed=300 + s)
            runs_b[name].append(evaluate_model(mod, te_seqs, y_te, seed=s))

        print(f"Diagnostic finished seed {s+1}/{n_seeds}")

    sum_a = summarize(runs_a)
    sum_b = summarize(runs_b)
    print_table("PART A: Fixed Affinities (Pure Interaction Layer Isolation, 4 seeds)", sum_a)
    print_table("PART B: De Novo Raw DNA with Adam + Direct W (4 seeds)", sum_b)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagnostic_results.json")
    with open(out_path, "w") as f:
        json.dump({"part_a_fixed_aff": sum_a, "part_b_denovo_adam": sum_b}, f, indent=2)


if __name__ == "__main__":
    main()
