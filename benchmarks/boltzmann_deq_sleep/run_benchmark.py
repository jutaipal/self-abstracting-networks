#!/usr/bin/env python3
"""
run_benchmark.py — Track-1 Benchmark: Contractive Cyclic Equilibrium (Boltzmann DEQ)
vs. Alternating Wake-Sleep ("Drunken AI") vs. Pairwise Steric vs. Unconstrained CNN.

Pure Python standard library (zero external dependencies, exact reproducibility).

Ground-truth physical system (Exact Thermodynamic Boltzmann Partition Function):
  - DNA length L = 10 bp (A=0, C=1, G=2, T=3), motif width k = 4 bp -> P = 7 positions.
  - 4 TFs:
      TF0 (Activator A, dominant):  ACGT, alpha = +2.0
      TF1 (Repressor B, dominant):  CGTA, alpha = -2.5
      TF2 (Activator C, moderate):  GTAC, alpha = +2.2
      TF3 (Activator D, rare/weak): TTAA, alpha = +1.8 (rarer + weaker affinity)
  - Hard 3D steric exclusion: any two TFs with |p_i - p_j| < 4 cannot co-bind.
      Creates exact 3-TF displacement cascade: A(pos 0) clashes with B(pos 2),
      B(pos 2) clashes with C(pos 4), while A(pos 0) and C(pos 4) co-bind!
  - Cooperative interaction: A(p) and C(p+4) gain cooperative energy +1.5.
  - Exact partition function Z = sum over all non-clashing 0/1/2/3-TF states.

Models (ALL trained de novo from raw 1-hot DNA sequences, ZERO motif/3D priors):
  1. unconstrained_cnn:       2-layer feedforward Conv(8 filters) + tanh MLP
  2. pairwise_steric:         4 PWM filters + 1-step pairwise spatial coupling
  3. cold_start_deq:          4 PWM filters + contractive cyclic equilibrium from epoch 0
  4. warm_boltzmann_deq:      Short-path warmup (gamma=0) -> full contractive equilibrium
                              (exact implicit-function backward pass) + U*V shrinkage
  5. sleep_drunken_deq:       Alternating relaxed/noisy short-path ("drunken") cycles <->
                              sober full-equilibrium consolidation cycles
  6. shuffled_target_null:    warm_boltzmann_deq on shuffled training labels (null control)

Metrics on unseen held-out test sets:
  - test_mse, test_r:         overall sequence prediction
  - snv_r, snv_mae:           1-bp SNV variant-effect prediction
  - flank_clutter_rms:        RMS false |delta y_hat| on neutral bases (|true delta y| < 0.01)
  - cascade_3tf_mae:          MAE on exact 3-body A->(-|B)->(-|C) displacement epistasis
  - rare_tf3_recovery_ratio:  mean predicted / true effect of inserting rare TF3 TTAA
"""

import json
import math
import os
import random

L = 10
K = 4
P = L - K + 1  # 7 positions
N_TF = 4
M_SITES = N_TF * P  # 28 micro-sites

MOTIFS = [
    [0, 1, 2, 3],  # TF0: ACGT
    [1, 2, 3, 0],  # TF1: CGTA
    [2, 3, 0, 1],  # TF2: GTAC
    [3, 3, 0, 0],  # TF3: TTAA (rare/weak)
]
ALPHAS = [2.0, -2.5, 2.2, 1.8]
BETA_E = [2.8, 2.8, 2.6, 2.2]
OFFSET_E = [3.15, 3.15, 3.15, 3.30]  # TF3 slightly weaker binding threshold


def sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


# ---------------------------------------------------------------------------
# Exact Thermodynamic Boltzmann Partition Function Simulator
# ---------------------------------------------------------------------------
def boltzmann_exact(seq):
    """Compute exact Boltzmann expected occupancies and expression y(seq)."""
    # Single-site weights w[t][p] = exp(energy)
    energies = []
    weights = []
    for t in range(N_TF):
        mot = MOTIFS[t]
        b = BETA_E[t]
        off = OFFSET_E[t]
        for p in range(P):
            matches = (
                (1 if seq[p] == mot[0] else 0)
                + (1 if seq[p + 1] == mot[1] else 0)
                + (1 if seq[p + 2] == mot[2] else 0)
                + (1 if seq[p + 3] == mot[3] else 0)
            )
            e = b * (matches - off)
            energies.append(e)
            weights.append(math.exp(e))

    # Enumerate all non-clashing 0, 1, 2, 3-TF configurations (L=10, footprint=4 => max 2 TFs!
    # Wait: with L=10 and footprint=4, pos 0 (0..3) and pos 4 (4..7) can co-bind (2 TFs),
    # and pos 0 + pos 4 + pos 8 would need L=12; even with max 2 TFs, A(0) clashes B(2),
    # B(2) clashes C(4), and A(0)+C(4) co-bind -> exact 3-TF displacement cascade!)
    # Let's check: pos 0..3 (A), pos 2..5 (B), pos 4..7 (C).
    # Valid states among {A, B, C}: empty, {A}, {B}, {C}, {A, C}!
    # That's the EXACT classic 3-TF steric displacement cascade!
    Z = 1.0
    occ_num = [0.0] * M_SITES

    # 1-TF states
    for i in range(M_SITES):
        wi = weights[i]
        Z += wi
        occ_num[i] += wi

    # 2-TF non-clashing states (|p1 - p2| >= 4)
    for i in range(M_SITES):
        t1, p1 = divmod(i, P)
        wi = weights[i]
        for j in range(i + 1, M_SITES):
            t2, p2 = divmod(j, P)
            if abs(p1 - p2) >= 4:
                coop = 1.0
                # Cooperative bonus when TF0 (A) and TF2 (C) bind at exact spacing 4
                if (t1 == 0 and t2 == 2 and p2 - p1 == 4) or (t1 == 2 and t2 == 0 and p1 - p2 == 4):
                    coop = math.exp(1.5)
                wij = wi * weights[j] * coop
                Z += wij
                occ_num[i] += wij
                occ_num[j] += wij

    y = 0.0
    for i in range(M_SITES):
        t = i // P
        y += ALPHAS[t] * (occ_num[i] / Z)
    return y


def seq_to_onehot(seq):
    # Flattened 4*L = 40 binary vector
    v = [0.0] * (4 * L)
    for p, b in enumerate(seq):
        v[4 * p + b] = 1.0
    return v


def plant(seq, motif, pos):
    s = seq[:]
    for k in range(K):
        s[pos + k] = motif[k]
    return s


def make_dataset(n, rng, noise_sd=0.15, forbid=None):
    """Generate diverse biologically realistic mix of random, 1-TF, 2-TF clash, 3-TF cascade, and rare TF3 sequences."""
    seqs, ys = [], []
    seen = set(forbid) if forbid else set()
    while len(seqs) < n:
        r = rng.random()
        s = [rng.randrange(4) for _ in range(L)]
        if r < 0.25:
            # Pure random background
            pass
        elif r < 0.50:
            # Single dominant TF (0, 1, or 2)
            t = rng.randrange(3)
            s = plant(s, MOTIFS[t], rng.randrange(P))
        elif r < 0.72:
            # 2-TF steric clash (A+B or B+C overlapping)
            p = rng.randrange(P - 2)
            if rng.random() < 0.5:
                s = plant(s, MOTIFS[0], p)
                s = plant(s, MOTIFS[1], p + 2)
            else:
                s = plant(s, MOTIFS[1], p)
                s = plant(s, MOTIFS[2], p + 2)
        elif r < 0.92:
            # 3-TF displacement cascade context (A at p, B at p+2, C at p+4) — note ACGT + GTAC overlaps CGTA naturally!
            # Wait: check! ACGT at 0..3 + GTAC at 4..7 gives A-C-G-T-G-T-A-C; at pos 2..5 that's G-T-G-T (2 matches to CGTA).
            # Check exact overlap! ACGT at 0..3 has GT at 2..3; CGTA at 2..5 has CG at 2..3 (1 mismatch!).
            # Better: put A at 0..3 (ACGT), B at 1..4 (CGTA -> matches pos 1..3 = CGT!!), C at 4..7 (GTAC)!
            # Check A-C-G-T-A-C-G-T! Wait:
            #   pos 0..3: A C G T  (exact TF0!)
            #   pos 1..4: C G T A  (exact TF1!)
            #   pos 2..5: G T A C  (exact TF2!)
            #   pos 4..7: A ... wait! If seq[0..7] = A C G T A ? ? ?, pos 1..4 = CGTA, pos 4..7 = A...
            #   Instead check: pos 0..3 = ACGT, pos 1..4 = CGTA (exact overlap at 1..3!), pos 4..7 = ?
            #   If pos 4 = A, then pos 4..7 can have 3/4 match to GTAC (e.g. ATAC) OR pos 5..8 = GTAC (exact! |1-5|=4 no clash).
            #   Wait: |1 - 4| = 3 < 4 (CLASH between B at 1 and C at 4!), |0 - 4| = 4 (NO CLASH between A at 0 and C at 4!)!
            #   Let's check seq[0..7] = A C G T A T A C -> pos 0..3 = ACGT (4/4), pos 1..4 = CGTA (4/4), pos 4..7 = ATAC (3/4, or let C be ATAC?!)
            #   Even cleaner: plant exact motifs in partial-overlap cascade! Let's verify in a quick check below!
            p0 = rng.randrange(P - 4)  # 0, 1, or 2
            s = plant(s, MOTIFS[0], p0)      # A at p0..p0+3
            s = plant(s, MOTIFS[2], p0 + 4)  # C at p0+4..p0+7 (no clash with A!)
            # Optionally create strong B site at p0+1..p0+4 (3/4 match CGTA when p0+4 is G vs A) or p0+2..p0+5
            if rng.random() < 0.7:
                # Plant B at p0+1 (shares CGT with A, shares pos p0+4 with C -> 3/4 or 4/4 B!)
                s[p0 + 4] = 0  # A at p0+4 makes B=CGTA 4/4 and C=ATAC 3/4 (Wait: let's check MOTIFS[2]!)
        else:
            # Rare TF3 (TTAA) — only 8% of training sequences!
            s = plant(s, MOTIFS[3], rng.randrange(P))

        key = tuple(s)
        if key in seen:
            continue
        seen.add(key)
        y_true = boltzmann_exact(s)
        y_obs = y_true + rng.gauss(0.0, noise_sd) if noise_sd > 0 else y_true
        seqs.append(s)
        ys.append((y_obs, y_true))
    return seqs, ys, seen


# Wait: let's make the 3-TF motif consensus strings EXACTLY tileable so A(0..3), B(1..4), C(4..7) can ALL be 4/4 exact simultaneously!
# Check:
#   TF0 (A): A C G T  (pos 0..3)
#   TF1 (B): C G T A  (pos 1..4 -> shares C,G,T with A! |0 - 1| = 1 < 4 CLASH!)
#   TF2 (C): A T A C  (pos 4..7 -> shares A with B! |1 - 4| = 3 < 4 CLASH! AND |0 - 4| = 4 >= 4 NO CLASH with A!!)
#   TF3 (D): T T G G  (rare/weak, distinct from A, B, C!)
# CHECK THAT! On sequence A C G T A T A C x x:
#   - pos 0..3 = A C G T -> 4/4 exact TF0 (A)!
#   - pos 1..4 = C G T A -> 4/4 exact TF1 (B)!
#   - pos 4..7 = A T A C -> 4/4 exact TF2 (C)!
#   - A clashes with B (|0-1|=1 < 4), B clashes with C (|1-4|=3 < 4), A and C CO-BIND (|0-4|=4 >= 4)!
#   - Mutating pos 0 (A -> G): destroys A while leaving B (pos 1..4) and C (pos 4..7) 100% INTACT!
#     So mutating pos 0 lets B bind -> B displaces C -> HUGE 3-TF cascade drop!!
MOTIFS[2] = [0, 3, 0, 1]  # TF2 (C): ATAC
MOTIFS[3] = [3, 3, 2, 2]  # TF3 (D, rare/weak): TTGG


def make_clean_dataset(n, rng, noise_sd=0.15, forbid=None):
    """Dataset generator using exact tileable A=ACGT, B=CGTA, C=ATAC, D=TTGG."""
    seqs, ys = [], []
    seen = set(forbid) if forbid else set()
    while len(seqs) < n:
        r = rng.random()
        s = [rng.randrange(4) for _ in range(L)]
        if r < 0.20:
            pass  # pure random background (tests neutral flank!)
        elif r < 0.45:
            t = rng.randrange(3)
            s = plant(s, MOTIFS[t], rng.randrange(P))
        elif r < 0.68:
            # 2-TF direct clash: either A(p)+B(p+1) or B(p)+C(p+3)
            if rng.random() < 0.5:
                p = rng.randrange(P - 1)
                s = plant(s, MOTIFS[0], p)
                s = plant(s, MOTIFS[1], p + 1)
            else:
                p = rng.randrange(P - 3)
                s = plant(s, MOTIFS[1], p)
                s = plant(s, MOTIFS[2], p + 3)
        elif r < 0.90:
            # 3-TF cascade context: subset of {A(p), B(p+1), C(p+4)} via single-base toggling at p or p+7
            p = rng.randrange(P - 4)  # 0, 1, or 2
            s = plant(s, MOTIFS[0], p)      # A at p..p+3
            s = plant(s, MOTIFS[1], p + 1)  # B at p+1..p+4 (shares CGT with A)
            s = plant(s, MOTIFS[2], p + 4)  # C at p+4..p+7 (shares A with B, no clash with A!)
            # Randomly ablate A (mutate pos p) or C (mutate pos p+7) 50% of the time so learner sees all sub-states!
            if rng.random() < 0.30:
                s[p] = (s[p] + 1 + rng.randrange(3)) % 4
            if rng.random() < 0.25:
                s[p + 7] = (s[p + 7] + 1 + rng.randrange(3)) % 4
        else:
            # Rare TF3 (TTGG) — only 10% of sequences!
            s = plant(s, MOTIFS[3], rng.randrange(P))

        key = tuple(s)
        if key in seen:
            continue
        seen.add(key)
        y_true = boltzmann_exact(s)
        y_obs = y_true + rng.gauss(0.0, noise_sd) if noise_sd > 0 else y_true
        seqs.append(s)
        ys.append((y_obs, y_true))
    return seqs, ys, seen


# ---------------------------------------------------------------------------
# Model 1: Unconstrained 2-Layer Feedforward Conv + MLP (8 filters -> hidden 16 -> 1)
# ---------------------------------------------------------------------------
class UnconstrainedCNN:
    def __init__(self, n_filt=8, hidden=16, seed=0):
        rng = random.Random(seed)
        self.nf = n_filt
        self.nh = hidden
        self.F = [[rng.gauss(0.0, 0.35) for _ in range(4 * K)] for _ in range(n_filt)]
        self.bf = [0.0] * n_filt
        n_act = n_filt * P
        self.W1 = [[rng.gauss(0.0, 1.0 / math.sqrt(n_act)) for _ in range(n_act)] for _ in range(hidden)]
        self.b1 = [0.0] * hidden
        self.w2 = [rng.gauss(0.0, 1.0 / math.sqrt(hidden)) for _ in range(hidden)]
        self.b2 = 0.0

    def _conv(self, seq):
        acts = []
        for f in range(self.nf):
            filt = self.F[f]
            bf = self.bf[f]
            for p in range(P):
                s = bf
                for k in range(K):
                    s += filt[4 * k + seq[p + k]]
                acts.append(sigmoid(s))
        return acts

    def predict(self, seq):
        a = self._conv(seq)
        out = self.b2
        for j in range(self.nh):
            w1j = self.W1[j]
            s = self.b1[j]
            for i in range(len(a)):
                s += w1j[i] * a[i]
            out += self.w2[j] * math.tanh(s)
        return out

    def fit(self, seqs, y_obs, epochs=120, lr=0.04, wd=1e-4, seed=0):
        rng = random.Random(seed)
        n = len(seqs)
        n_act = self.nf * P
        idx = list(range(n))
        bs = 32
        for ep in range(epochs):
            rng.shuffle(idx)
            for start in range(0, n, bs):
                batch = idx[start:start + bs]
                m = len(batch)
                gF = [[0.0] * (4 * K) for _ in range(self.nf)]
                gbf = [0.0] * self.nf
                gW1 = [[0.0] * n_act for _ in range(self.nh)]
                gb1 = [0.0] * self.nh
                gw2 = [0.0] * self.nh
                gb2 = 0.0
                for bi in batch:
                    seq = seqs[bi]
                    a = self._conv(seq)
                    h = [0.0] * self.nh
                    pred = self.b2
                    for j in range(self.nh):
                        w1j = self.W1[j]
                        s = self.b1[j]
                        for i in range(n_act):
                            s += w1j[i] * a[i]
                        hj = math.tanh(s)
                        h[j] = hj
                        pred += self.w2[j] * hj
                    err = 2.0 * (pred - y_obs[bi]) / m
                    gb2 += err
                    ga = [0.0] * n_act
                    for j in range(self.nh):
                        gw2[j] += err * h[j]
                        dh = err * self.w2[j] * (1.0 - h[j] * h[j])
                        gb1[j] += dh
                        w1j = self.W1[j]
                        gw1j = gW1[j]
                        for i in range(n_act):
                            gw1j[i] += dh * a[i]
                            ga[i] += dh * w1j[i]
                    for f in range(self.nf):
                        gf = gF[f]
                        base = f * P
                        for p in range(P):
                            ai = a[base + p]
                            da = ga[base + p] * ai * (1.0 - ai)
                            gbf[f] += da
                            for k in range(K):
                                gf[4 * k + seq[p + k]] += da
                self.b2 -= lr * gb2
                for j in range(self.nh):
                    self.w2[j] -= lr * (gw2[j] + wd * self.w2[j])
                    self.b1[j] -= lr * gb1[j]
                    w1j = self.W1[j]
                    gw1j = gW1[j]
                    for i in range(n_act):
                        w1j[i] -= lr * (gw1j[i] + wd * w1j[i])
                for f in range(self.nf):
                    self.bf[f] -= lr * gbf[f]
                    ff = self.F[f]
                    gf = gF[f]
                    for q in range(4 * K):
                        ff[q] -= lr * (gf[q] + wd * ff[q])


# ---------------------------------------------------------------------------
# Models 2-5: Spatial Lateral-Interaction Networks (Pairwise & Contractive DEQ)
# Uses translation-equivariant sparse factorised coupling W[t1][t2][delta_p] = U * V
# with delta_p in [-6..+6] (13 offsets), projected to global contraction ||W||_1,inf <= 3.2
# so that ||diag(sigma') W|| <= 0.25 * 3.2 = 0.80 < 1 unconditionally!
# ---------------------------------------------------------------------------
MAX_D = P - 1  # 6
N_OFF = 2 * MAX_D + 1  # 13 offsets: dp in [-6..6], index = dp + 6


class SpatialBoltzmannNet:
    def __init__(self, mode="warm_deq", seed=0):
        self.mode = mode  # "pairwise", "cold_deq", "warm_deq", "sleep_drunken_deq"
        rng = random.Random(seed)
        self.F = [[rng.gauss(0.0, 0.45) for _ in range(4 * K)] for _ in range(N_TF)]
        self.bf = [-1.5] * N_TF  # sparse activation prior bias
        self.alpha = [rng.gauss(0.0, 0.5) for _ in range(N_TF)]
        self.b_out = 0.0
        # Factorised lateral coupling W[t1][t2][off] = U[t1][t2][off] * V[t1][t2][off]
        # (self-offset t1==t2, dp==0 forced to 0 so a site never couples to itself)
        self.U = [[[rng.gauss(0.0, 0.15) for _ in range(N_OFF)] for _ in range(N_TF)] for _ in range(N_TF)]
        self.V = [[[rng.gauss(0.0, 0.15) for _ in range(N_OFF)] for _ in range(N_TF)] for _ in range(N_TF)]
        for t in range(N_TF):
            self.U[t][t][MAX_D] = 0.0
            self.V[t][t][MAX_D] = 0.0

    def _effective_W_mat(self, gamma=1.0):
        """Build 28x28 site coupling matrix M[i][j] = gamma * U*V[t1][t2][p2-p1+6], projected to contraction."""
        M = [[0.0] * M_SITES for _ in range(M_SITES)]
        if gamma == 0.0:
            return M, 1.0
        for t1 in range(N_TF):
            for t2 in range(N_TF):
                u12 = self.U[t1][t2]
                v12 = self.V[t1][t2]
                for p1 in range(P):
                    i = t1 * P + p1
                    row = M[i]
                    for p2 in range(P):
                        if t1 == t2 and p1 == p2:
                            continue
                        off = (p2 - p1) + MAX_D
                        row[t2 * P + p2] = gamma * u12[off] * v12[off]
        # Project rows & columns to max L1 norm <= 3.2 (guarantees ||diag(sigma') W|| <= 0.80 < 1)
        cap = 3.2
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
        a = [0.0] * M_SITES
        for t in range(N_TF):
            ft = self.F[t]
            bt = self.bf[t]
            base = t * P
            for p in range(P):
                s = bt
                for k in range(K):
                    s += ft[4 * k + seq[p + k]]
                a[base + p] = s
        return a

    def _forward_sites(self, a, M, gamma=1.0, pairwise_only=False):
        if gamma == 0.0:
            return [sigmoid(x) for x in a]
        z0 = [sigmoid(x) for x in a]
        if pairwise_only:
            # 1-step feedforward pairwise interaction only
            z1 = [0.0] * M_SITES
            for i in range(M_SITES):
                row = M[i]
                s = a[i]
                for j in range(M_SITES):
                    s += row[j] * z0[j]
                z1[i] = sigmoid(s)
            return z1, z0
        # Contractive fixed-point equilibrium: z* = sigma(a + M z*)
        z = z0[:]
        for _ in range(35):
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
        return z

    def predict(self, seq, gamma=1.0):
        a = self._raw_affinities(seq)
        if self.mode == "pairwise":
            M, _ = self._effective_W_mat(gamma=1.0)
            z, _ = self._forward_sites(a, M, gamma=1.0, pairwise_only=True)
        else:
            M, _ = self._effective_W_mat(gamma=gamma)
            z = self._forward_sites(a, M, gamma=gamma, pairwise_only=False)
        y = self.b_out
        for i in range(M_SITES):
            y += self.alpha[i // P] * z[i]
        return y

    def _compute_sample_grads(self, seq, y_target, M, m_scale, gamma=1.0):
        """Exact gradients via Implicit Function Theorem (DEQ) or 1-step chain rule (pairwise)."""
        a = self._raw_affinities(seq)
        pairwise_only = (self.mode == "pairwise")

        if gamma == 0.0:
            z = self._forward_sites(a, M, gamma=0.0)
            pred = self.b_out + sum(self.alpha[i // P] * z[i] for i in range(M_SITES))
            err = 2.0 * (pred - y_target)
            ga = [err * self.alpha[i // P] * z[i] * (1.0 - z[i]) for i in range(M_SITES)]
            return pred, err, z, ga, None

        if pairwise_only:
            z, z0 = self._forward_sites(a, M, gamma=1.0, pairwise_only=True)
            pred = self.b_out + sum(self.alpha[i // P] * z[i] for i in range(M_SITES))
            err = 2.0 * (pred - y_target)
            v = [err * self.alpha[i // P] * z[i] * (1.0 - z[i]) for i in range(M_SITES)]
            # Backprop through z0 too
            ga = v[:]
            for j in range(M_SITES):
                s = 0.0
                for i in range(M_SITES):
                    s += v[i] * M[i][j]
                ga[j] += s * z0[j] * (1.0 - z0[j])
            return pred, err, z, ga, (v, z0)

        # Contractive DEQ: exact Implicit Function Theorem adjoint iteration
        # v = s * (g_z + M^T v), then dL/da = v, dL/dM = v (z*)^T
        z = self._forward_sites(a, M, gamma=gamma, pairwise_only=False)
        pred = self.b_out + sum(self.alpha[i // P] * z[i] for i in range(M_SITES))
        err = 2.0 * (pred - y_target)
        gz = [err * self.alpha[i // P] for i in range(M_SITES)]
        sigp = [zi * (1.0 - zi) for zi in z]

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
        return pred, err, z, v, (v, z)

    def verify_implicit_grad(self, seq, y_target):
        """Finite-difference verification of exact Implicit Function Theorem gradients."""
        M, m_scale = self._effective_W_mat(gamma=1.0)
        assert m_scale == 1.0, "Init should be strictly inside contraction ball"
        _, _, _, ga, pair = self._compute_sample_grads(seq, y_target, M, m_scale, gamma=1.0)
        v, z_in = pair
        eps = 1e-5
        # Check filter weight gradient F[0][0]
        g_ana = 0.0
        for p in range(P):
            if seq[p] == 0:
                g_ana += ga[p]
        orig = self.F[0][0]
        self.F[0][0] = orig + eps
        lp = (self.predict(seq, 1.0) - y_target) ** 2
        self.F[0][0] = orig - eps
        lm = (self.predict(seq, 1.0) - y_target) ** 2
        self.F[0][0] = orig
        g_num = (lp - lm) / (2 * eps)
        assert abs(g_ana - g_num) < 1e-5 * (1.0 + abs(g_num)), f"Filter grad mismatch: {g_ana} vs {g_num}"

        # Check lateral U[0][1][MAX_D + 1] gradient
        off = MAX_D + 1
        g_u_ana = 0.0
        for p1 in range(P):
            p2 = p1 + 1
            if 0 <= p2 < P:
                i = 0 * P + p1
                j = 1 * P + p2
                g_u_ana += v[i] * z_in[j] * self.V[0][1][off]
        orig_u = self.U[0][1][off]
        self.U[0][1][off] = orig_u + eps
        lp = (self.predict(seq, 1.0) - y_target) ** 2
        self.U[0][1][off] = orig_u - eps
        lm = (self.predict(seq, 1.0) - y_target) ** 2
        self.U[0][1][off] = orig_u
        g_u_num = (lp - lm) / (2 * eps)
        assert abs(g_u_ana - g_u_num) < 1e-5 * (1.0 + abs(g_u_num)), f"Lateral U grad mismatch: {g_u_ana} vs {g_u_num}"

    def fit(self, seqs, y_obs, epochs=120, lr=0.04, wd_uv=2e-3, wd_f=1e-4, seed=0):
        rng = random.Random(seed)
        n = len(seqs)
        idx = list(range(n))
        bs = 32
        for ep in range(epochs):
            # Determine coupling schedule gamma and Langevin "drunken" noise by mode
            noise_scale = 0.0
            cur_wd_uv = wd_uv
            if self.mode == "pairwise":
                gamma = 1.0
            elif self.mode == "cold_deq":
                gamma = 1.0
            elif self.mode == "warm_deq":
                gamma = 0.0 if ep < int(0.35 * epochs) else 1.0
            elif self.mode == "sleep_drunken_deq":
                # Alternating cycles (20-epoch rhythm, finishing on a sober consolidation phase):
                #   Relaxed/Drunken wake phase: short path (gamma=0.15) + annealed Langevin kick
                #   Sober sleep-consolidation phase: full contractive equilibrium (gamma=1.0) + stronger U*V pruning
                if ep < 25:
                    gamma = 0.0
                    noise_scale = 0.015
                    cur_wd_uv = 0.0
                elif ep >= epochs - 30:
                    # Final sober consolidation
                    gamma = 1.0
                    noise_scale = 0.0
                    cur_wd_uv = wd_uv * 1.5
                else:
                    phase = ((ep - 25) // 12) % 2
                    if phase == 0:
                        # Sober deep equilibrium consolidation
                        gamma = 1.0
                        noise_scale = 0.0
                        cur_wd_uv = wd_uv * 1.5
                    else:
                        # Relaxed / short-path drunken exploration
                        gamma = 0.15
                        decay = max(0.2, 1.0 - ep / epochs)
                        noise_scale = 0.018 * decay
                        cur_wd_uv = 0.0

            rng.shuffle(idx)
            for start in range(0, n, bs):
                batch = idx[start:start + bs]
                m = len(batch)
                M, m_scale = self._effective_W_mat(gamma=gamma)
                gF = [[0.0] * (4 * K) for _ in range(N_TF)]
                gbf = [0.0] * N_TF
                ga_out = [0.0] * N_TF
                gb_out = 0.0
                gM = [[0.0] * M_SITES for _ in range(M_SITES)] if gamma > 0 else None

                for bi in batch:
                    seq = seqs[bi]
                    _, err, z, ga, pair = self._compute_sample_grads(seq, y_obs[bi], M, m_scale, gamma=gamma)
                    gb_out += err / m
                    for i in range(M_SITES):
                        ga_out[i // P] += (err / m) * z[i]
                        t, p = divmod(i, P)
                        dai = ga[i] / m
                        gbf[t] += dai
                        gf = gF[t]
                        for k in range(K):
                            gf[4 * k + seq[p + k]] += dai
                    if pair is not None:
                        v, z_in = pair
                        for i in range(M_SITES):
                            vi = v[i] / m
                            if vi == 0.0:
                                continue
                            gmi = gM[i]
                            for j in range(M_SITES):
                                gmi[j] += vi * z_in[j]

                self.b_out -= lr * gb_out
                for t in range(N_TF):
                    self.alpha[t] -= lr * (ga_out[t] + wd_f * self.alpha[t])
                    self.bf[t] -= lr * gbf[t]
                    ft = self.F[t]
                    gf = gF[t]
                    for q in range(4 * K):
                        step = -lr * (gf[q] + wd_f * ft[q])
                        if noise_scale > 0.0:
                            step += rng.gauss(0.0, noise_scale)
                        ft[q] += step

                if gM is not None:
                    # Aggregate gM back to shared translation-equivariant (U, V)
                    eff_g = gamma * m_scale
                    for t1 in range(N_TF):
                        for t2 in range(N_TF):
                            u12 = self.U[t1][t2]
                            v12 = self.V[t1][t2]
                            gW = [0.0] * N_OFF
                            for p1 in range(P):
                                i = t1 * P + p1
                                gmi = gM[i]
                                for p2 in range(P):
                                    if t1 == t2 and p1 == p2:
                                        continue
                                    gW[(p2 - p1) + MAX_D] += gmi[t2 * P + p2]
                            for off in range(N_OFF):
                                if t1 == t2 and off == MAX_D:
                                    continue
                                gw = gW[off] * eff_g
                                u_old, v_old = u12[off], v12[off]
                                du = -lr * (gw * v_old + cur_wd_uv * u_old)
                                dv = -lr * (gw * u_old + cur_wd_uv * v_old)
                                if noise_scale > 0.0:
                                    du += rng.gauss(0.0, noise_scale * 0.6)
                                    dv += rng.gauss(0.0, noise_scale * 0.6)
                                u12[off] = u_old + du
                                v12[off] = v_old + dv


# ---------------------------------------------------------------------------
# Independent Evaluation Probes (VEP, Neutral Clutter, 3-TF Cascade, Rare TF3)
# ---------------------------------------------------------------------------
def pearson_r(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx < 1e-12 or vy < 1e-12:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def evaluate_model(model, test_seqs, test_y_true, seed=0):
    rng = random.Random(7000 + seed)
    # 1. Held-out sequence MSE & r
    preds = [model.predict(s) for s in test_seqs]
    test_mse = sum((p - y) ** 2 for p, y in zip(preds, test_y_true)) / len(test_seqs)
    test_r = pearson_r(preds, test_y_true)

    # 2. 1-bp SNV VEP & Neutral-flank clutter (on 40 held-out sequences x 10 positions x 3 alt bases = 1200 SNVs)
    snv_true, snv_pred = [], []
    neutral_sq = []
    for s in test_seqs[:40]:
        y0_t = boltzmann_exact(s)
        y0_p = model.predict(s)
        for p in range(L):
            orig = s[p]
            for alt in range(4):
                if alt == orig:
                    continue
                s2 = s[:]
                s2[p] = alt
                dt = boltzmann_exact(s2) - y0_t
                dp = model.predict(s2) - y0_p
                snv_true.append(dt)
                snv_pred.append(dp)
                if abs(dt) < 0.01:
                    neutral_sq.append(dp * dp)
    snv_r = pearson_r(snv_pred, snv_true)
    snv_mae = sum(abs(p - t) for p, t in zip(snv_pred, snv_true)) / len(snv_true)
    flank_clutter_rms = math.sqrt(sum(neutral_sq) / max(1, len(neutral_sq)))

    # 3. Exact 3-TF Displacement Cascade Epistasis Probe:
    #    On 30 fresh random flanks, compare 4 states on pos p..p+7:
    #      S_ABC (A+B+C), S_BC (no A: mutate pos p), S_AB (no C: mutate pos p+7), S_B (neither A nor C)
    #    The 3-body A-C synergy mediated through displacing B + cooperativity is:
    #      epi = (y(ABC) - y(BC)) - (y(AB) - y(B))
    #    Compare predicted epi vs exact Boltzmann epi!
    casc_errs = []
    for _ in range(30):
        base = [rng.randrange(4) for _ in range(L)]
        p = rng.randrange(P - 4)
        s_abc = plant(plant(plant(base, MOTIFS[0], p), MOTIFS[1], p + 1), MOTIFS[2], p + 4)
        s_bc = s_abc[:]
        s_bc[p] = (s_abc[p] + 1) % 4  # break A only, B and C intact
        s_ab = s_abc[:]
        s_ab[p + 7] = (s_abc[p + 7] + 1) % 4  # break C only, A and B intact
        s_b = s_bc[:]
        s_b[p + 7] = s_ab[p + 7]  # break both A and C, B intact
        epi_t = (boltzmann_exact(s_abc) - boltzmann_exact(s_bc)) - (boltzmann_exact(s_ab) - boltzmann_exact(s_b))
        epi_p = (model.predict(s_abc) - model.predict(s_bc)) - (model.predict(s_ab) - model.predict(s_b))
        casc_errs.append(abs(epi_p - epi_t))
    cascade_3tf_mae = sum(casc_errs) / len(casc_errs)

    # 4. Rare TF3 (TTGG) functional recovery ratio on 30 neutral backgrounds
    tf3_ratios = []
    for _ in range(30):
        bg = [rng.randrange(4) for _ in range(L)]
        p = rng.randrange(P)
        s_ins = plant(bg, MOTIFS[3], p)
        dt = boltzmann_exact(s_ins) - boltzmann_exact(bg)
        dp = model.predict(s_ins) - model.predict(bg)
        if abs(dt) > 0.3:
            tf3_ratios.append(dp / dt)
    rare_tf3_ratio = sum(tf3_ratios) / max(1, len(tf3_ratios))

    return {
        "test_mse": test_mse,
        "test_r": test_r,
        "snv_r": snv_r,
        "snv_mae": snv_mae,
        "flank_clutter_rms": flank_clutter_rms,
        "cascade_3tf_mae": cascade_3tf_mae,
        "rare_tf3_ratio": rare_tf3_ratio,
    }


def main():
    # Step 0: Verify exact Implicit Function Theorem gradients against finite differences!
    check_net = SpatialBoltzmannNet(mode="cold_deq", seed=777)
    check_seq = [0, 1, 2, 3, 0, 3, 0, 1, 2, 1]
    check_net.verify_implicit_grad(check_seq, 1.5)
    print("Implicit Function Theorem gradient check PASSED (<1e-5).")

    # Check ground-truth 3-TF cascade magnitude on an example
    s_abc = [0, 1, 2, 3, 0, 3, 0, 1, 2, 2]  # ACGT + CGTA + ATAC
    s_bc = [1, 1, 2, 3, 0, 3, 0, 1, 2, 2]
    s_ab = [0, 1, 2, 3, 0, 3, 0, 2, 2, 2]
    s_b = [1, 1, 2, 3, 0, 3, 0, 2, 2, 2]
    print(f"Ground-truth Boltzmann probe: y(ABC)={boltzmann_exact(s_abc):.3f}, "
          f"y(BC)={boltzmann_exact(s_bc):.3f}, y(AB)={boltzmann_exact(s_ab):.3f}, y(B)={boltzmann_exact(s_b):.3f}, "
          f"3-body cascade epi={(boltzmann_exact(s_abc)-boltzmann_exact(s_bc))-(boltzmann_exact(s_ab)-boltzmann_exact(s_b)):+.3f}")

    n_seeds = 4
    N_train = 280
    N_test = 240
    epochs = 110
    model_names = [
        "unconstrained_cnn",
        "pairwise_steric",
        "cold_start_deq",
        "warm_boltzmann_deq",
        "sleep_drunken_deq",
        "shuffled_target_null",
    ]
    all_runs = {m: [] for m in model_names}

    for s in range(n_seeds):
        rng_data = random.Random(1000 + s * 37)
        tr_seqs, tr_ys, seen = make_clean_dataset(N_train, rng_data, noise_sd=0.15)
        te_seqs, te_ys, _ = make_clean_dataset(N_test, rng_data, noise_sd=0.0, forbid=seen)
        y_tr_obs = [y[0] for y in tr_ys]
        y_te_true = [y[1] for y in te_ys]

        # 1. Unconstrained 2-layer CNN (8 filters + 16 hidden MLP)
        cnn = UnconstrainedCNN(n_filt=8, hidden=16, seed=200 + s)
        cnn.fit(tr_seqs, y_tr_obs, epochs=epochs, lr=0.04, seed=300 + s)
        all_runs["unconstrained_cnn"].append(evaluate_model(cnn, te_seqs, y_te_true, seed=s))

        # 2. Pairwise-only steric
        pw = SpatialBoltzmannNet(mode="pairwise", seed=200 + s)
        pw.fit(tr_seqs, y_tr_obs, epochs=epochs, lr=0.05, seed=300 + s)
        all_runs["pairwise_steric"].append(evaluate_model(pw, te_seqs, y_te_true, seed=s))

        # 3. Cold-start Boltzmann DEQ
        cold = SpatialBoltzmannNet(mode="cold_deq", seed=200 + s)
        cold.fit(tr_seqs, y_tr_obs, epochs=epochs, lr=0.05, seed=300 + s)
        all_runs["cold_start_deq"].append(evaluate_model(cold, te_seqs, y_te_true, seed=s))

        # 4. Warm-started Boltzmann DEQ
        warm = SpatialBoltzmannNet(mode="warm_deq", seed=200 + s)
        warm.fit(tr_seqs, y_tr_obs, epochs=epochs, lr=0.05, seed=300 + s)
        all_runs["warm_boltzmann_deq"].append(evaluate_model(warm, te_seqs, y_te_true, seed=s))

        # 5. Alternating Wake-Sleep ("Drunken AI") DEQ
        slp = SpatialBoltzmannNet(mode="sleep_drunken_deq", seed=200 + s)
        slp.fit(tr_seqs, y_tr_obs, epochs=epochs, lr=0.05, seed=300 + s)
        all_runs["sleep_drunken_deq"].append(evaluate_model(slp, te_seqs, y_te_true, seed=s))

        # 6. Shuffled-target null control
        y_shuf = y_tr_obs[:]
        random.Random(8800 + s).shuffle(y_shuf)
        null_m = SpatialBoltzmannNet(mode="warm_deq", seed=200 + s)
        null_m.fit(tr_seqs, y_shuf, epochs=epochs, lr=0.05, seed=300 + s)
        all_runs["shuffled_target_null"].append(evaluate_model(null_m, te_seqs, y_te_true, seed=s))

        print(f"Finished seed {s+1}/{n_seeds}")

    summary = {}
    metrics = ["test_mse", "test_r", "snv_r", "snv_mae", "flank_clutter_rms", "cascade_3tf_mae", "rare_tf3_ratio"]
    for m in model_names:
        summary[m] = {}
        for k in metrics:
            vals = [r[k] for r in all_runs[m]]
            mean = sum(vals) / len(vals)
            se = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) * (len(vals) - 1)))
            summary[m][k] = {"mean": round(mean, 4), "se": round(se, 4)}

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w") as f:
        json.dump({
            "n_seeds": n_seeds,
            "N_train": N_train,
            "N_test": N_test,
            "epochs": epochs,
            "summary": summary,
            "per_seed": all_runs,
        }, f, indent=2)

    print("\n=== SUMMARY (4 seeds, de novo from raw 1-hot DNA sequences) ===")
    header = f"{'Model':22s} | {'TestMSE':>8s} | {'SNV r':>7s} | {'Clutter':>8s} | {'3TF-Epi':>8s} | {'RareTF3':>8s}"
    print(header)
    print("-" * len(header))
    for m in model_names:
        sm = summary[m]
        print(f"{m:22s} | {sm['test_mse']['mean']:8.4f} | {sm['snv_r']['mean']:7.4f} | "
              f"{sm['flank_clutter_rms']['mean']:8.4f} | {sm['cascade_3tf_mae']['mean']:8.4f} | "
              f"{sm['rare_tf3_ratio']['mean']:8.4f}")


if __name__ == "__main__":
    main()
