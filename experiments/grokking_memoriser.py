"""Residual Hasse memoriser for the grokking testbed (reuses grokking_wake_sleep.py).

logits(a, b) = abstractor(a, b) + memory(a, b). The abstractor is the MLP of
grokking_wake_sleep.py with the same split and initialisation per seed and the
same full-batch AdamW. The memoriser is a capacity-limited store over a
three-level Hasse lattice of input sets: rows {a = i}, columns {b = j} and single
training pairs. An entry (set, class c) adds a non-negative strength s to logit c
for every input in its set; pair entries exist only for training pairs, so on
validation/test inputs only row and column entries act.
Every MEM steps the store is rebuilt from its entries and all candidates:
  gain  training cross-entropy (nats) the entry saves given everything else:
        exact removal gain for stored entries, insertion gain at S0 for candidates;
  cost  KAPPA * (ln #sets at its level + ln p) nats (address + class);
  rows/columns also need >= SUPPORT training examples with label c.
The top cap*n entries with gain > cost are kept (new ones start at S0). When the
abstractor comes to predict a stored value, the entry's gain falls, it is freed and
its slot goes to another residual. Between rebuilds stored strengths are trained
quickly (Adam, lr MEM_LR, decoupled decay MEM_WD) so memory can fully fit what it
holds and stop pulling the abstractor towards it.
Methods: wd (abstractor alone, grid 1, 3), sleep (grokking_wake_sleep rewrite,
lam .6), memo (rows, columns, pairs) and memo_flat (pairs only), both with
abstractor wd WD_MEMO and capacity grid CAPS. wd=10 is omitted: it never fitted
the training set at frac .5 in grokking_wake_sleep.tsv.
Added after the first runs (a 25% memory locked in random pairs at the first
rebuild, and sleep erased the exceptions that memory kept):
  memo_rel    memo, but a pair must stand out: its net gain is reduced by the median
              insertion gain of the pairs not in memory, so while every pair is
              equally misfit nothing is stored (rows/columns already need support).
  memo_sleep  memo_rel plus the sleep rewrite (lam SLEEP_LAM, abstractor wd 1, as
              in sleep); at shared steps memory is rebuilt just after the rewrite.
Published baselines, added for comparison (both on top of AdamW wd 1, as sleep):
  nuc         nuclear-norm decay: after every AdamW step the singular values of E,
              W1 and W2 are soft-thresholded by LR*mu (proximal step), mu in NUC.
  grokfast    Grokfast-EMA (Lee et al. 2024): mu_g <- a*mu_g + (1-a)*g (mu_g starts
              at the first gradient), gradient g + lam*mu_g is passed to AdamW.
              (lam, a) in GF: the paper's modular-arithmetic (2, .98) and MLP (.2, .85)
              settings, plus (5, .98).
Alphabet swap of the sleep rewrite (added after wormhole_atoms.py, where phase atoms
paid for themselves and generic low-rank atoms never did):
  fsleep      as sleep (every --sleep steps, wd 1, whitened relative distortion +
              lam * cost / numel, dense scores lam), but the candidates keep the DC
              component and the K strongest Fourier modes of E along the token axis
              and of W2 along the class axis (K in KS, cost (2K+1) * other dimension);
              W1 and the biases are left dense. lam in FSLEEP.
  msleep      as fsleep, but frequencies are shared by E and W2 and chosen on the network's
              own training loss: backward elimination while removing a frequency raises
              the training cross-entropy by less than kappa * (2d + 2H) * 0.5 ln n nats
              (its coefficients' description length); kappa in MSLEEP.
  lsleep      control for msleep with the low-rank alphabet: the same elimination over
              the singular components of E and of W2 (cost kappa * (rows + cols) * 0.5 ln n
              each; each step tries the 8 weakest remaining components per matrix).
  dsleep      msleep without being told the group: before training, tied phase atoms are
              fitted to the training labels (wormhole_atoms.price_tied) and the strongest
              one is read as a relabelling of the tokens into Z_m, m in (p, p-1) (the
              discrete logarithm for multiplication); tokens that do not fit are
              exceptions. The group's Fourier basis in the relabelled coordinates replaces
              the natural one (mdl_basis_sleep); if no relabelling fits, no sleep happens.
              The result column 'note' records m or 'none'.
Conditions: clean; mul ((a*b) mod p in every split); noise (20% of training labels replaced by another class;
validation and test labels clean, as in the repo's CNN experiments); exception
(two rows a = r take a constant label c_r in every split: a supported particular).
Runs behind results/grokking_memoriser*.tsv (a one-seed pilot showed that with
d=32 the abstractor memorises noisy labels within ~400 steps, so the noise
condition uses a narrow embedding, d=8, that cannot memorise them all):
  OPENBLAS_NUM_THREADS=1 python experiments/grokking_memoriser.py --conds clean exception --jobs 2
  OPENBLAS_NUM_THREADS=1 python experiments/grokking_memoriser.py --conds noise --methods wd memo --d 8 \
      --tag grokking_memoriser_noise_d8 --jobs 2
and, for memo_rel and memo_sleep (results/grokking_memoriser_v2*.tsv, *_noise_d32*.tsv):
  OPENBLAS_NUM_THREADS=1 python experiments/grokking_memoriser.py --conds clean exception \
      --methods memo_rel memo_sleep --tag grokking_memoriser_v2 --jobs 2
  OPENBLAS_NUM_THREADS=1 python experiments/grokking_memoriser.py --conds noise \
      --methods wd sleep memo memo_rel memo_sleep --tag grokking_memoriser_noise_d32 --jobs 2
and the comparison with published baselines (results/grokking_baselines_*.tsv):
  OPENBLAS_NUM_THREADS=1 python experiments/grokking_memoriser.py --conds exception \
      --methods nuc grokfast --tag grokking_baselines_exc50 --jobs 2
  OPENBLAS_NUM_THREADS=1 python experiments/grokking_memoriser.py --conds clean --frac .3 \
      --methods nuc grokfast memo_sleep --tag grokking_baselines_clean30 --jobs 2
  OPENBLAS_NUM_THREADS=1 python experiments/grokking_memoriser.py --conds exception --frac .3 \
      --methods wd sleep memo_rel memo_sleep nuc grokfast --tag grokking_baselines_exc30 --jobs 2
and the out-of-sample check on 15 new seeds with the settings chosen on seeds 0-4:
  OPENBLAS_NUM_THREADS=1 python experiments/grokking_memoriser.py --conds clean --frac .3 \
      --methods wd sleep nuc --only-hp wd=1 nuc=10 --seed0 5 --seeds 15 \
      --tag grokking_baselines_clean30_seeds5to19 --jobs 2
and the description-length Fourier sleep (kappa chosen on seeds 0-4, then seeds 5-14),
its baselines at 20% and 10% data and the low-rank control (export OPENBLAS_NUM_THREADS=1):
  for F in 30 20 10; do python experiments/grokking_memoriser.py --conds clean --frac 0.$F \
      --methods msleep --seeds 5 --tag grokking_msleep_clean${F}_s0to4 --jobs 2; done
  for F in 20 10; do python experiments/grokking_memoriser.py --conds clean --frac 0.$F --methods sleep nuc \
      --only-hp nuc=10 --seeds 15 --tag grokking_baselines_clean$F --jobs 2
    python experiments/grokking_memoriser.py --conds clean --frac 0.$F --methods wd --only-hp wd=1 \
      --seeds 5 --tag grokking_baselines_clean${F}_wd --jobs 2; done
  for F in 30 20; do python experiments/grokking_memoriser.py --conds clean --frac 0.$F --methods msleep \
      --only-hp msleep=.1 --seed0 5 --seeds 10 --tag grokking_msleep_clean${F}_s5to14 --jobs 2; done
  python experiments/grokking_memoriser.py --conds clean --frac 0.2 --methods lsleep --seeds 5 \
      --tag grokking_lsleep_clean20_s0to4 --jobs 2
"""
import argparse, csv
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from grokking_wake_sleep import init, forward, adamw, sleep, split, fourier_top, loss_grad, NAMES, B1, B2, EPS, LR

S0, KAPPA, SUPPORT = 5., .25, 3          # insertion strength, cost scale, set support
MEM_LR, MEM_WD = 1e-2, .1                # fast memory; decay caps strength near 1/MEM_WD
NOISE, N_EXC, WD_MEMO, SLEEP_LAM = .2, 2, 3., .6
CAPS = (.05, .25)
NUC = (1., 3., 10.)                      # nuclear-norm decay; a one-seed pilot had .3 never best, 10 best at frac .3
GF = {.2: .85, 2.: .98, 5.: .98}         # Grokfast lam -> EMA alpha
FSLEEP, KS = (.2, .6, 1.8), (1, 2, 3, 4, 6, 8, 12)   # Fourier sleep: lam grid, numbers of kept frequencies
MSLEEP = (.03, .1, .3)                   # cost scale kappa; a one-seed pilot collapsed (all frequencies removed) at 1
LEVELS = ('row', 'col', 'pair')


def conditions(p, seed, cond, S):
    """Labels for one condition. Separate RNG stream, so split and init are unchanged."""
    rng = np.random.default_rng(seed + 1000)
    S = {k: (a, b, (a * b) % p if cond == 'mul' else y.copy()) for k, (a, b, y) in S.items()}   # 'mul': (a*b) mod p
    exc = {}
    if cond == 'exception':
        rows = rng.choice(p, N_EXC, replace=False); cls = rng.integers(0, p, N_EXC)
        exc = dict(zip(rows.tolist(), cls.tolist()))
        for a, b, y in S.values():
            for r, c in exc.items(): y[a == r] = c
    ytr = S['train'][2].copy(); bad = np.zeros(len(ytr), bool)
    if cond == 'noise':
        idx = rng.choice(len(ytr), int(round(NOISE * len(ytr))), replace=False)
        ytr[idx] = (ytr[idx] + rng.integers(1, p, len(idx))) % p; bad[idx] = True
    return S, ytr, bad, exc


class Memory:
    def __init__(self, a, b, p, cap, levels, rel=False):
        n = len(a); self.a, self.b, self.p, self.n, self.rel = a, b, p, n, rel
        self.K = int(round(cap * n)); self.levels = levels
        I = np.eye(p, dtype=np.float32); self.Oa, self.Ob = I[a], I[b]
        shape = {'row': (p, p), 'col': (p, p), 'pair': (n, p)}
        self.s = {l: np.zeros(shape[l], np.float32) for l in LEVELS}       # strengths
        self.on = {l: np.zeros(shape[l], bool) for l in LEVELS}
        self.m = {l: np.zeros(shape[l], np.float32) for l in LEVELS}       # Adam states
        self.v = {l: np.zeros(shape[l], np.float32) for l in LEVELS}
        self.cost = {'row': KAPPA * 2 * np.log(p), 'col': KAPPA * 2 * np.log(p),
                     'pair': KAPPA * (np.log(n) + np.log(p))}
        self.inserted = self.freed = 0

    def offsets(self, a=None, b=None):
        """Logit offsets: training set (pair entries included) if a is None, else rows/columns only."""
        if a is None: return self.s['row'][self.a] + self.s['col'][self.b] + self.s['pair']
        return self.s['row'][a] + self.s['col'][b]

    def rebuild(self, Z, y):
        """Z: abstractor logits on the training set; y: training labels."""
        n, p = Z.shape
        U = Z + self.offsets(); U = U - U.max(1, keepdims=True)
        P = np.exp(U); P /= P.sum(1, keepdims=True)
        Y = np.zeros((n, p), np.float32); Y[np.arange(n), y] = 1
        ins = S0 * Y - np.log1p(P * np.expm1(S0))                  # per example and class
        G = {}
        for l, O in (('row', self.Oa), ('col', self.Ob), ('pair', None)):
            s = self.s[l] if l == 'pair' else self.s[l][self.a if l == 'row' else self.b]
            rem = s * Y + np.log1p(-P * (1 - np.exp(-s)))           # 0 where s = 0
            if l == 'pair':
                gain = np.where(self.on[l], rem, ins); ok = Y > 0     # a pair stores its own label
            else:
                gain = np.where(self.on[l], O.T @ rem, O.T @ ins); ok = (O.T @ Y) >= SUPPORT
            G[l] = np.where(ok & (l in self.levels), gain - self.cost[l], -np.inf)
        if self.rel:   # a stored pair must stand out from the typical residual
            free = ~self.on['pair'].any(1)
            base = max(0., float(np.median(ins[np.arange(n), y][free]))) if free.any() else 0.
            G['pair'] = G['pair'] - base
        flat = np.concatenate([G[l].ravel() for l in LEVELS])
        k = min(self.K, int((flat > 0).sum())); keep = np.zeros(flat.size, bool)
        if k: keep[np.argpartition(-flat, k - 1)[:k]] = True
        off = 0
        for l in LEVELS:
            new = keep[off:off + G[l].size].reshape(G[l].shape); off += G[l].size
            add, drop = new & ~self.on[l], self.on[l] & ~new
            self.inserted += int(add.sum()); self.freed += int(drop.sum())
            self.s[l][add] = S0; self.s[l][drop] = 0
            for st in (self.m, self.v): st[l][add | drop] = 0
            self.on[l] = new

    def step(self, dZ, t):
        """Adam step on stored strengths; dZ is d(loss)/d(logits) on the training set."""
        g = {'row': self.Oa.T @ dZ, 'col': self.Ob.T @ dZ, 'pair': dZ}
        bc1, bc2 = 1 - B1 ** t, 1 - B2 ** t
        for l in LEVELS:
            if not self.on[l].any(): continue
            on = self.on[l]; gl = np.where(on, g[l], 0).astype(np.float32)
            self.m[l] *= B1; self.m[l] += (1 - B1) * gl
            self.v[l] *= B2; self.v[l] += (1 - B2) * gl ** 2
            self.s[l] *= 1 - MEM_LR * MEM_WD
            self.s[l] -= (MEM_LR / bc1) * self.m[l] / (np.sqrt(self.v[l] / bc2) + EPS)
            self.s[l] = np.where(on, np.maximum(self.s[l], 0), 0).astype(np.float32)

    def counts(self):
        return [int(self.on[l].sum()) for l in LEVELS]


def fourier_basis(p):
    """Orthonormal real Fourier basis of R^p (p odd): columns DC, then cos_k, sin_k for k = 1..(p-1)/2."""
    t = np.arange(p); B = [np.ones(p) / np.sqrt(p)]
    for k in range(1, (p - 1) // 2 + 1):
        B += [np.cos(2 * np.pi * k * t / p) * np.sqrt(2 / p), np.sin(2 * np.pi * k * t / p) * np.sqrt(2 / p)]
    return np.stack(B, 1)


def fourier_rewrite(W, G, lam, side):
    """Phase-alphabet analogue of grokking_wake_sleep.rewrite. side 'in': the columns of W
    (out x p) are group elements; 'out': its rows (p x in) are. Candidates keep the DC
    component and the K strongest frequencies; score = relative distortion whitened by the
    input second moment G + lam * (2K+1) * m / numel; the dense option scores lam."""
    W = W.astype(np.float64); p = W.shape[1] if side == 'in' else W.shape[0]; m = W.size // p
    G = G.astype(np.float64) + 1e-5 * max(G.diagonal().mean(), 1e-8) * np.eye(G.shape[0])
    L = np.linalg.cholesky(G); scale = max(((W @ L) ** 2).sum(), 1e-9)
    B = fourier_basis(p)
    C = W @ B if side == 'in' else B.T @ W
    e = (C ** 2).sum(0) if side == 'in' else (C ** 2).sum(1)
    order = np.argsort(-(e[1::2] + e[2::2]))                 # frequencies by energy
    best = [lam, W, 0, 0.]
    for K in KS:
        keep = np.zeros(p, bool); keep[0] = True
        for k in order[:K]: keep[1 + 2 * k] = keep[2 + 2 * k] = True
        Wk = (C * keep) @ B.T if side == 'in' else B @ (C * keep[:, None])
        err = float((((W - Wk) @ L) ** 2).sum() / scale)
        score = err + lam * (2 * K + 1) * m / W.size
        if score < best[0]: best = [score, Wk, K, err]
    return best[1:]


def fourier_sleep(P, a, b, Oa, Ob, lam):
    """Rewrite E (token axis) then W2 (class axis), each with its input statistics after earlier rewrites."""
    n = len(a)
    Wh, K1, e1 = fourier_rewrite(P['E'].T, np.diag((Oa.sum(0) + Ob.sum(0)) / (2 * n)), lam, 'in')
    P['E'] = np.ascontiguousarray(Wh.T, dtype=np.float32)
    R = np.maximum(np.concatenate((P['E'][a], P['E'][b]), 1) @ P['W1'].T + P['b1'], 0)
    Wh, K2, e2 = fourier_rewrite(P['W2'], R.T @ R / n, lam, 'out')
    P['W2'] = np.ascontiguousarray(Wh, dtype=np.float32)
    return f'E:{K1}:{e1:.3g} W2:{K2}:{e2:.3g}'


def mdl_fourier_sleep(P, a, b, y, kappa):
    """Description-length sleep on the shared frequencies of E (token axis) and W2 (class axis).
    Backward elimination: remove the frequency whose removal (from both matrices) raises the
    training cross-entropy least, while that rise in nats is below the description length of its
    coefficients, kappa * (2d + 2H) * 0.5 ln n. The DC component is always kept."""
    n = len(y); p, d = P['E'].shape; H = P['W2'].shape[1]
    cost = kappa * (2 * d + 2 * H) * .5 * np.log(n)
    B = fourier_basis(p); CE = B.T @ P['E'].astype(np.float64); CW = B.T @ P['W2'].astype(np.float64)
    keep = np.ones(p, bool)
    def ce(kp):
        Q = dict(P, E=(B @ (CE * kp[:, None])).astype(np.float32), W2=(B @ (CW * kp[:, None])).astype(np.float32))
        Z = forward(Q, a, b)[3].astype(np.float64); Z -= Z.max(1, keepdims=True)
        return float((np.log(np.exp(Z).sum(1)) - Z[np.arange(n), y]).sum())
    base = ce(keep)
    while True:
        best = None
        for k in range((p - 1) // 2):
            if not keep[1 + 2 * k]: continue
            kp = keep.copy(); kp[1 + 2 * k] = kp[2 + 2 * k] = False
            v = ce(kp)
            if best is None or v < best[0]: best = (v, k)
        if best is None or best[0] - base >= cost: break
        keep[1 + 2 * best[1]] = keep[2 + 2 * best[1]] = False; base = best[0]
    if not keep.all():
        P['E'] = np.ascontiguousarray(B @ (CE * keep[:, None]), dtype=np.float32)
        P['W2'] = np.ascontiguousarray(B @ (CW * keep[:, None]), dtype=np.float32)
    return int(keep[1::2].sum())


def mdl_lowrank_sleep(P, a, b, y, kappa, cand=8):
    """Control for mdl_fourier_sleep with the low-rank alphabet: backward elimination over the
    singular components of E and of W2 (not shared: they have no common index). A component
    is removed while the rise in training cross-entropy is below kappa * (rows + cols) * 0.5 ln n;
    each step tries the `cand` weakest remaining components of each matrix (to bound the cost)."""
    n = len(y)
    U1, s1, V1 = np.linalg.svd(P['E'].astype(np.float64), full_matrices=False)
    U2, s2, V2 = np.linalg.svd(P['W2'].astype(np.float64), full_matrices=False)
    c1 = kappa * sum(P['E'].shape) * .5 * np.log(n); c2 = kappa * sum(P['W2'].shape) * .5 * np.log(n)
    k1, k2 = np.ones(len(s1), bool), np.ones(len(s2), bool)
    def ce(m1, m2):
        Q = dict(P, E=((U1 * (s1 * m1)) @ V1).astype(np.float32), W2=((U2 * (s2 * m2)) @ V2).astype(np.float32))
        Z = forward(Q, a, b)[3].astype(np.float64); Z -= Z.max(1, keepdims=True)
        return float((np.log(np.exp(Z).sum(1)) - Z[np.arange(n), y]).sum())
    base = ce(k1, k2)
    while True:
        best = None
        for which, keep, cost, s in ((1, k1, c1, s1), (2, k2, c2, s2)):
            on = np.flatnonzero(keep); on = on[np.argsort(s[on])][:cand]
            for j in on:
                m = keep.copy(); m[j] = False
                v = ce(m, k2) if which == 1 else ce(k1, m)
                if best is None or v - base - cost < best[0]: best = (v - base - cost, which, j, v)
        if best is None or best[0] >= 0: break
        (k1 if best[1] == 1 else k2)[best[2]] = False; base = best[3]
    if not (k1.all() and k2.all()):
        P['E'] = np.ascontiguousarray((U1 * (s1 * k1)) @ V1, dtype=np.float32)
        P['W2'] = np.ascontiguousarray((U2 * (s2 * k2)) @ V2, dtype=np.float32)
    return int(k1.sum()), int(k2.sum())


def basis_from_labels(S, rS, p, m):
    """Orthonormal real basis of R^p: the Fourier basis of Z_m on the tokens S (token S[i] has
    group index rS[i]), then one unit vector per remaining token (exceptions, always kept).
    Returns (B, groups): groups are the removable column sets (cos/sin pairs; for even m the
    real character at j = m/2); the constant on S and the exception vectors are not removable."""
    cols, groups = [], []
    v = np.zeros(p); v[S] = 1 / np.sqrt(m); cols.append(v)
    for j in range(1, (m - 1) // 2 + 1):
        c = np.zeros(p); s = np.zeros(p)
        c[S] = np.cos(2 * np.pi * j * rS / m) * np.sqrt(2 / m); s[S] = np.sin(2 * np.pi * j * rS / m) * np.sqrt(2 / m)
        groups.append([len(cols), len(cols) + 1]); cols += [c, s]
    if m % 2 == 0:
        v = np.zeros(p); v[S] = np.cos(np.pi * rS) / np.sqrt(m); groups.append([len(cols)]); cols.append(v)
    for x in np.setdiff1d(np.arange(p), S):
        v = np.zeros(p); v[x] = 1.; cols.append(v)
    return np.stack(cols, 1), groups


def discover_basis(a, b, y, p, seed, restarts=12):
    """Symmetry discovery from the training labels: tied phase atoms (wormhole_atoms.price_tied on
    the centred one-hot tensor), strongest first. An atom's factor f is read as a relabelling: for
    an order m in (p, p-1), a token whose phase is within a quarter step of an m-th root of unity
    gets index r = round(m angle(f) / 2 pi) mod m; where two tokens share an index the worse fit
    becomes an exception. If m tokens remain with distinct indices, returns (B, groups, m)."""
    from wormhole_atoms import price_tied, raw_score
    n = len(y); G = -np.full((n, p), 1. / p); G[np.arange(n), y] += 1
    rng = np.random.default_rng(seed + 5000)
    atoms = [price_tied(G, a, b, p, rng, tie) for tie in (('same', 'same'), ('conj', 'same')) for _ in range(restarts)]
    for at in sorted(atoms, key=lambda x: raw_score(x, G, a, b), reverse=True):
        sgn = 1 if abs(np.vdot(at[1], at[2])) >= abs(np.vdot(np.conj(at[1]), at[2])) else -1   # g = f or conj(f)
        for m in (p, p - 1):
            r = np.round(np.angle(at[1]) * m / (2 * np.pi)).astype(int) % m
            r, agree = vote_labels(r, a, b, y, p, m, sgn)
            S = np.flatnonzero(agree >= .5)
            if len(S) == m and len(set(r[S])) == m:
                return (*basis_from_labels(S, r[S], p, m), m)
    return None


def vote_labels(r, a, b, y, p, m, sgn, iters=30):
    """Discrete synchronisation: every training triple (a, b, c) asks for r[c] = r[a] + sgn r[b]
    (mod m), so it votes for each of its three tokens given the other two; every token takes its
    majority value until nothing changes. Returns the indices and each token's vote agreement."""
    T = np.concatenate([y, a, b])
    for _ in range(iters):
        V = np.concatenate([(r[a] + sgn * r[b]) % m, (r[y] - sgn * r[b]) % m, (sgn * (r[y] - r[a])) % m])
        counts = np.zeros((p, m)); np.add.at(counts, (T, V), 1)
        new = np.where(counts.sum(1) > 0, counts.argmax(1), r)
        if np.array_equal(new, r): break
        r = new
    V = np.concatenate([(r[a] + sgn * r[b]) % m, (r[y] - sgn * r[b]) % m, (sgn * (r[y] - r[a])) % m])
    counts = np.zeros((p, m)); np.add.at(counts, (T, V), 1)
    return r, counts[np.arange(p), r] / np.maximum(counts.sum(1), 1)


def mdl_basis_sleep(P, a, b, y, kappa, B, groups):
    """mdl_fourier_sleep with a given basis B of the token/class space and removable column groups:
    remove the group with the smallest (loss rise - description length) while that is negative;
    description length kappa * |group| * (d + H) * 0.5 ln n."""
    n = len(y); p, d = P['E'].shape; H = P['W2'].shape[1]
    CE = B.T @ P['E'].astype(np.float64); CW = B.T @ P['W2'].astype(np.float64)
    keep = np.ones(p, bool); alive = list(range(len(groups)))
    def ce(kp):
        Q = dict(P, E=(B @ (CE * kp[:, None])).astype(np.float32), W2=(B @ (CW * kp[:, None])).astype(np.float32))
        Z = forward(Q, a, b)[3].astype(np.float64); Z -= Z.max(1, keepdims=True)
        return float((np.log(np.exp(Z).sum(1)) - Z[np.arange(n), y]).sum())
    base = ce(keep)
    while alive:
        best = None
        for gi in alive:
            kp = keep.copy(); kp[groups[gi]] = False; v = ce(kp)
            net = v - base - kappa * len(groups[gi]) * (d + H) * .5 * np.log(n)
            if best is None or net < best[0]: best = (net, gi, v)
        if best[0] >= 0: break
        keep[groups[best[1]]] = False; alive.remove(best[1]); base = best[2]
    if not keep.all():
        P['E'] = np.ascontiguousarray(B @ (CE * keep[:, None]), dtype=np.float32)
        P['W2'] = np.ascontiguousarray(B @ (CW * keep[:, None]), dtype=np.float32)
    return len(alive)


def loss_grad_mem(P, a, b, y, Oa, Ob, M):
    """As grokking_wake_sleep.loss_grad, with constant logit offsets M; also returns dZ."""
    X, H, R, Z = forward(P, a, b); n = len(y); d = P['E'].shape[1]
    U = Z + M; U = U - U.max(1, keepdims=True); lse = np.log(np.exp(U).sum(1, keepdims=True))
    loss = float(-(U - lse)[np.arange(n), y].mean())
    dZ = np.exp(U - lse); dZ[np.arange(n), y] -= 1; dZ /= n
    dH = (dZ @ P['W2']) * (H > 0); dX = dH @ P['W1']
    g = {'E': Oa.T @ dX[:, :d] + Ob.T @ dX[:, d:], 'W1': dH.T @ X, 'b1': dH.sum(0),
         'W2': dZ.T @ R, 'b2': dZ.sum(0)}
    return loss, g, dZ


def run(job):
    c, cond, seed, method, hp = job
    p, steps, every = c['p'], c['steps'], c['every']
    rng, S = split(p, seed, c['frac'])
    P = init(rng, p, c['d'], c['hidden'], np.float32)        # identical to grokking_wake_sleep
    S, y, bad, exc = conditions(p, seed, cond, S)
    a, b, _ = S['train']; I = np.eye(p, dtype=np.float32); Oa, Ob = I[a], I[b]
    wd = hp if method == 'wd' else 1. if method in ('sleep', 'memo_sleep', 'nuc', 'grokfast', 'fsleep', 'msleep', 'lsleep', 'dsleep') else WD_MEMO
    ema = {}                                                  # Grokfast gradient EMA
    disc = discover_basis(a, b, y, p, seed) if method == 'dsleep' else None
    note = ('none' if disc is None else f'm={disc[2]}') if method == 'dsleep' else ''
    lam = hp if method == 'sleep' else SLEEP_LAM if method == 'memo_sleep' else None
    mem = Memory(a, b, p, hp, ('pair',) if method == 'memo_flat' else LEVELS,
                 rel=method in ('memo_rel', 'memo_sleep')) if method.startswith('memo') else None
    M = np.zeros((len(y), p), np.float32)
    Mo = {k: np.zeros_like(v) for k, v in P.items()}; Vo = {k: np.zeros_like(v) for k, v in P.items()}
    first = {'train': None, 'val': None, 'test': None}; trace = []; streak = 0
    for t in range(1, steps + 1):
        if lam is not None and t % c['sleep'] == 0: sleep(P, a, b, Oa, Ob, lam, 'sleep')
        if method == 'fsleep' and t % c['sleep'] == 0: fourier_sleep(P, a, b, Oa, Ob, hp)
        if method == 'msleep' and t % c['sleep'] == 0: mdl_fourier_sleep(P, a, b, y, hp)
        if method == 'lsleep' and t % c['sleep'] == 0: mdl_lowrank_sleep(P, a, b, y, hp)
        if method == 'dsleep' and disc is not None and t % c['sleep'] == 0: mdl_basis_sleep(P, a, b, y, hp, *disc[:2])
        if mem is not None and t % c['mem'] == 0:
            mem.rebuild(forward(P, a, b)[3], y); M = mem.offsets()
        loss, g, dZ = loss_grad_mem(P, a, b, y, Oa, Ob, M)
        if method == 'grokfast':
            for k in NAMES:
                ema[k] = g[k].copy() if k not in ema else GF[hp] * ema[k] + (1 - GF[hp]) * g[k]
                g[k] = g[k] + hp * ema[k]
        adamw(P, g, Mo, Vo, t, wd)
        if method == 'nuc':
            for k in ('E', 'W1', 'W2'):
                u, s, vt = np.linalg.svd(P[k], full_matrices=False)
                P[k] = np.ascontiguousarray((u * np.maximum(s - LR * hp, 0)) @ vt, dtype=np.float32)
        if mem is not None and any(mem.counts()):
            mem.step(dZ, t); M = mem.offsets()
        if t % every == 0 or t == steps:
            acc, abs_acc = {}, {}
            for k, (ak, bk, yk) in S.items():
                Zk = forward(P, ak, bk)[3]
                off = 0 if mem is None else (M if k == 'train' else mem.offsets(ak, bk))
                lab = y if k == 'train' else yk
                acc[k] = float(((Zk + off).argmax(1) == lab).mean()); abs_acc[k] = float((Zk.argmax(1) == lab).mean())
            for k in first:
                if first[k] is None and acc[k] >= .99: first[k] = t
            cnt = mem.counts() if mem is not None else [0, 0, 0]
            trace.append((cond, seed, method, hp, t, loss, acc['train'], acc['val'], acc['test'], abs_acc['test'], *cnt))
            streak = streak + 1 if min(acc['val'], acc['test']) >= .99 else 0
            if c['patience'] and streak >= c['patience']: break
    stored = mem.on['pair'].any(1) if mem is not None else np.zeros(len(y), bool)
    recall = float((stored & bad).sum() / bad.sum()) if bad.any() else float('nan')
    precision = float((stored & bad).sum() / max(1, stored.sum())) if bad.any() else float('nan')
    exc_stored = sum(bool(mem.on['row'][r, cl]) for r, cl in exc.items()) if (mem is not None and exc) else float('nan')
    # abstractor alone on the noisy training pairs: does it predict their true label?
    Ztr = forward(P, a, b)[3].argmax(1)
    true_on_bad = float((Ztr[bad] == S['train'][2][bad]).mean()) if bad.any() else float('nan')
    row = (cond, seed, method, hp, wd, len(y), first['train'], first['val'], first['test'], t, *trace[-1][5:10],
           *trace[-1][10:], mem.inserted if mem else 0, mem.freed if mem else 0, recall, precision,
           true_on_bad, exc_stored, fourier_top(P['E']), note)
    return row, trace


def gradcheck(seed=0, p=7, d=3, h=5):
    rng, S = split(p, seed, .5); P = init(rng, p, d, h, np.float64)
    a, b, y = S['train']; I = np.eye(p); Oa, Ob = I[a], I[b]
    M0 = np.zeros((len(y), p))
    l0, g0 = loss_grad(P, a, b, y, Oa, Ob); l1, g1, _ = loss_grad_mem(P, a, b, y, Oa, Ob, M0)
    print('M=0 matches loss_grad:', l0 == l1 and all(np.array_equal(g0[k], g1[k]) for k in NAMES))
    M = np.random.default_rng(1).normal(size=(len(y), p)) * 2
    _, g, dZ = loss_grad_mem(P, a, b, y, Oa, Ob, M); worst = 0.
    for k in NAMES:
        for i in range(P[k].size):
            old = P[k].flat[i]
            P[k].flat[i] = old + 1e-5; lp = loss_grad_mem(P, a, b, y, Oa, Ob, M)[0]
            P[k].flat[i] = old - 1e-5; lm = loss_grad_mem(P, a, b, y, Oa, Ob, M)[0]
            P[k].flat[i] = old
            num = (lp - lm) / 2e-5; worst = max(worst, abs(num - g[k].flat[i]) / max(1e-8, abs(num) + abs(g[k].flat[i])))
    w2 = 0.   # d(loss)/d(offsets) = dZ, which Memory.step maps to rows, columns and pairs
    for i in range(M.size):
        old = M.flat[i]
        M.flat[i] = old + 1e-5; lp = loss_grad_mem(P, a, b, y, Oa, Ob, M)[0]
        M.flat[i] = old - 1e-5; lm = loss_grad_mem(P, a, b, y, Oa, Ob, M)[0]
        M.flat[i] = old
        num = (lp - lm) / 2e-5; w2 = max(w2, abs(num - dZ.flat[i]) / max(1e-8, abs(num) + abs(dZ.flat[i])))
    print('max relative gradient error: parameters', worst, 'offsets', w2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p', type=int, default=59); ap.add_argument('--d', type=int, default=32)
    ap.add_argument('--hidden', type=int, default=128); ap.add_argument('--frac', type=float, default=.5)
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--every', type=int, default=100)
    ap.add_argument('--sleep', type=int, default=500); ap.add_argument('--mem', type=int, default=100)
    ap.add_argument('--patience', type=int, default=5); ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--conds', nargs='+', default=['clean', 'noise', 'exception'])
    ap.add_argument('--methods', nargs='+', default=['wd', 'sleep', 'memo', 'memo_flat'])
    ap.add_argument('--jobs', type=int, default=1); ap.add_argument('--tag', default='grokking_memoriser')
    ap.add_argument('--gradcheck', action='store_true')
    ap.add_argument('--seed0', type=int, default=0, help='first seed (seeds seed0 .. seed0+seeds-1)')
    ap.add_argument('--only-hp', nargs='+', default=[], metavar='METHOD=VALUE', help='restrict a grid, e.g. nuc=10')
    a = ap.parse_args()
    if a.gradcheck: return gradcheck()
    grid = {'wd': (1., 3.), 'sleep': (.6,), 'memo': CAPS, 'memo_flat': CAPS, 'memo_rel': CAPS, 'memo_sleep': CAPS,
            'nuc': NUC, 'grokfast': tuple(GF), 'fsleep': FSLEEP, 'msleep': MSLEEP, 'lsleep': MSLEEP, 'dsleep': MSLEEP}
    for item in a.only_hp:
        m, v = item.split('='); grid[m] = tuple(h for h in grid[m] if np.isclose(h, float(v)))
    cfg = vars(a)
    jobs = [(cfg, cd, s, m, hp) for cd in a.conds for s in range(a.seed0, a.seed0 + a.seeds) for m in a.methods for hp in grid[m]]
    root = Path(__file__).resolve().parents[1] / 'results'
    with (root / f'{a.tag}.tsv').open('w') as f, (root / f'{a.tag}_trace.tsv').open('w') as g, Pool(a.jobs) as pool:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); t = csv.writer(g, delimiter='\t', lineterminator='\n')
        w.writerow('cond seed method hp wd n_train t_train t_val t_test stopped loss train_acc val_acc test_acc '
                   'test_acc_abstractor mem_row mem_col mem_pair inserted freed noise_recall noise_precision '
                   'abstractor_true_on_noisy exc_rows_stored fourier_top5 note'.split())
        t.writerow('cond seed method hp step loss train_acc val_acc test_acc test_acc_abstractor mem_row mem_col mem_pair'.split())
        for row, trace in pool.imap(run, jobs):
            w.writerow(row); t.writerows(trace); f.flush(); g.flush(); print(*row[:9], flush=True)


if __name__ == '__main__':
    main()
