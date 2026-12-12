"""Grokking testbed for wake/sleep rewriting: (a + b) mod p, full-batch NumPy.

Model: shared embedding E (p x d); x = [E[a], E[b]]; h = relu(W1 x + b1);
logits = W2 h + b2; mean cross-entropy. AdamW as torch.optim.AdamW (decoupled
decay on all parameters). Manual backprop, checked by --gradcheck.

Methods share data split, initialisation and wake schedule within a seed:
  wd      plain AdamW weight decay, grid WD (baseline).
  sleep   wd=1; every SLEEP steps each weight matrix (E^T, W1, W2; biases untouched)
          is replaced by the dense, sparse or rank-r+sparse approximation chosen by
          the criterion of adaptive_wake_sleep_conv.rewrite: relative distortion
          whitened by the layer's input second moment on the training set, plus
          lam*cost/numel; dense scores lam. Layers are rewritten in order, each with
          its input statistics after the earlier rewrites. Training then continues
          in the dense parameterisation with the same optimiser state (immediate
          re-expansion; no factor parameters, so no implicit nuclear-norm term).
          The conv-specific 'spatial' kind is omitted.
  shrink  control: identical, but each matrix is only rescaled to the Frobenius norm
          of the approximation sleep would choose (structure vs norm reduction).
Fixed test (25% of pairs) and validation (15%) sets; training sets are nested
subsets of the remaining 60%. Hyperparameters are selected on validation only.
A run stops early only after val and test accuracy have both stayed >= .99 for
--patience evaluations, so first-hit times (t_train, t_val, t_test) are unaffected.
Run: OPENBLAS_NUM_THREADS=1 python experiments/grokking_wake_sleep.py --jobs 2
"""
import argparse, csv
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular

# Grids after a one-seed pilot: wd=0.3 was slowest and wd=3 fastest, so 10 is added;
# lam=.05 always kept all matrices dense (= baseline), so 1.8 replaces it.
WD = (1., 3., 10.)
LAM = (.2, .6, 1.8)            # adaptive_wake_sleep_conv.LAM was (.05, .2, .6)
RANKS = (1, 2, 4, 6, 9, 12)    # adaptive_wake_sleep_conv ranks
# adaptive_wake_sleep_conv k grids were set for a 24x108 kernel (2592 weights);
# here they are rescaled to each matrix's size.
K_FRAC = np.array((64, 128, 256, 512, 1024, 1536)) / 2592
R_FRAC = np.array((0, 32, 96, 256)) / 2592
LR, B1, B2, EPS = 1e-3, .9, .98, 1e-8
NAMES = ('E', 'W1', 'b1', 'W2', 'b2')


def rewrite(W, G, lam):
    """NumPy port of adaptive_wake_sleep_conv.rewrite ('sparse' and 'output' kinds).
    W: (out, in) weight; G: (in, in) input second moment. Float64 internally."""
    W = W.astype(np.float64); N = W.size
    G = G.astype(np.float64) + 1e-5 * max(G.diagonal().mean(), 1e-8) * np.eye(W.shape[1])
    L = np.linalg.cholesky(G); scale = max(((W @ L) ** 2).sum(), 1e-9)
    w = np.sqrt(G.diagonal())
    best = [lam, W, 'dense', 0, 0, 0.]
    def consider(base, kind, r, k, cost):
        E = W - base; S = np.zeros_like(W)
        if k:
            idx = np.argpartition((np.abs(E) * w).ravel(), -k)[-k:]
            S.flat[idx] = E.flat[idx]
        err = float((((E - S) @ L) ** 2).sum() / scale)
        score = err + lam * cost / N
        if score < best[0]: best[:] = [score, base + S, kind, r, k, err]
    for f in K_FRAC:
        k = int(round(f * N)); consider(np.zeros_like(W), 'sparse', 0, k, 1.5 * k)
    u, s, vt = np.linalg.svd(W @ L, full_matrices=False)
    for r in RANKS:
        if r > min(W.shape): continue
        U = u[:, :r] * np.sqrt(s[:r])
        V = solve_triangular(L.T, (np.sqrt(s[:r])[:, None] * vt[:r]).T, lower=False).T
        for f in R_FRAC:
            k = int(round(f * N)); consider(U @ V, 'lowrank', r, k, U.size + V.size + 1.5 * k)
    return best[1:]


def init(rng, p, d, h, dtype):
    u = lambda fan, shape: rng.uniform(-1, 1, shape) / np.sqrt(fan)   # torch Linear default
    P = {'E': rng.normal(size=(p, d)), 'W1': u(2 * d, (h, 2 * d)), 'b1': u(2 * d, h),
         'W2': u(h, (p, h)), 'b2': u(h, p)}                             # torch Embedding: N(0,1)
    return {k: v.astype(dtype) for k, v in P.items()}


def forward(P, a, b):
    X = np.concatenate((P['E'][a], P['E'][b]), 1)
    H = X @ P['W1'].T + P['b1']; R = np.maximum(H, 0)
    return X, H, R, R @ P['W2'].T + P['b2']


def loss_grad(P, a, b, y, Oa, Ob):
    """Mean cross-entropy and gradients; Oa, Ob are one-hot (n, p) matrices of a, b."""
    X, H, R, Z = forward(P, a, b); n = len(y); d = P['E'].shape[1]
    Z = Z - Z.max(1, keepdims=True); lse = np.log(np.exp(Z).sum(1, keepdims=True))
    loss = float(-(Z - lse)[np.arange(n), y].mean())
    dZ = np.exp(Z - lse); dZ[np.arange(n), y] -= 1; dZ /= n
    dH = (dZ @ P['W2']) * (H > 0); dX = dH @ P['W1']
    g = {'E': Oa.T @ dX[:, :d] + Ob.T @ dX[:, d:], 'W1': dH.T @ X, 'b1': dH.sum(0),
         'W2': dZ.T @ R, 'b2': dZ.sum(0)}
    return loss, g


def adamw(P, g, M, V, t, wd):
    bc1, bc2 = 1 - B1 ** t, 1 - B2 ** t
    for k in NAMES:
        P[k] *= 1 - LR * wd
        M[k] *= B1; M[k] += (1 - B1) * g[k]
        V[k] *= B2; V[k] += (1 - B2) * g[k] ** 2
        P[k] -= (LR / bc1) * M[k] / (np.sqrt(V[k] / bc2) + EPS)


def sleep(P, a, b, Oa, Ob, lam, mode):
    n = len(a); info = []
    for name in ('E', 'W1', 'W2'):
        if name == 'E':   # E as a linear map from one-hot tokens: W = E^T, G = token frequencies
            W, G = P['E'].T, np.diag((Oa.sum(0) + Ob.sum(0)) / (2 * n))
        elif name == 'W1':
            X = np.concatenate((P['E'][a], P['E'][b]), 1); W, G = P['W1'], X.T @ X / n
        else:
            R = np.maximum(X @ P['W1'].T + P['b1'], 0); W, G = P['W2'], R.T @ R / n
        Wh, kind, r, k, err = rewrite(W, G, lam)
        if mode == 'shrink':
            Wh = W * (np.linalg.norm(Wh) / max(np.linalg.norm(W), 1e-12))
        Wh = Wh.astype(P[name].dtype)
        P[name] = np.ascontiguousarray(Wh.T if name == 'E' else Wh)
        info.append(f'{name}:{kind}:{r}:{k}:{err:.3g}')
    return ' '.join(info)


def fourier_top(E, k=5):
    """Fraction of (centred) embedding power in the k strongest nonzero frequencies."""
    pw = (np.abs(np.fft.rfft(E - E.mean(0), axis=0)) ** 2).sum(1)[1:]
    return float(np.sort(pw)[::-1][:k].sum() / pw.sum())


def eff_rank(E):
    s = np.linalg.svd(E - E.mean(0), compute_uv=False); return float(s.sum() ** 2 / (s ** 2).sum())


def split(p, seed, frac):
    rng = np.random.default_rng(seed); pairs = rng.permutation(p * p)
    nt, nv = int(.25 * p * p), int(.15 * p * p)
    sets = {'test': pairs[:nt], 'val': pairs[nt:nt + nv], 'train': pairs[nt + nv:][:int(round(frac * p * p))]}
    return rng, {k: (v // p, v % p, (v // p + v % p) % p) for k, v in sets.items()}


def run(job):
    a_, seed, frac, method, hp = job
    p, d, h, steps, every, slp = a_['p'], a_['d'], a_['hidden'], a_['steps'], a_['every'], a_['sleep']
    rng, S = split(p, seed, frac)
    P = init(rng, p, d, h, np.float32)          # same init for every method/fraction of a seed
    a, b, y = S['train']; I = np.eye(p, dtype=np.float32); Oa, Ob = I[a], I[b]
    M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
    wd = hp if method == 'wd' else 1.
    first = {'train': None, 'val': None, 'test': None}; trace = []; last = ''; streak = 0
    for t in range(1, steps + 1):
        if method != 'wd' and t % slp == 0: last = sleep(P, a, b, Oa, Ob, hp, method)
        loss, g = loss_grad(P, a, b, y, Oa, Ob); adamw(P, g, M, V, t, wd)
        if t % every == 0 or t == steps:
            acc = {k: float((forward(P, *S[k][:2])[3].argmax(1) == S[k][2]).mean()) for k in S}
            for k in first:
                if first[k] is None and acc[k] >= .99: first[k] = t
            norm = float(np.sqrt(sum((P[k].astype(np.float64) ** 2).sum() for k in NAMES)))
            trace.append((seed, p, frac, method, hp, t, loss, acc['train'], acc['val'], acc['test'],
                          norm, fourier_top(P['E']), eff_rank(P['E'])))
            streak = streak + 1 if min(acc['val'], acc['test']) >= .99 else 0
            if a_['patience'] and streak >= a_['patience']: break   # sustained generalisation
    row = (seed, p, frac, method, hp, len(y), first['train'], first['val'], first['test'], t,
           *trace[-1][6:], last)
    return row, trace


def gradcheck(seed=0, p=7, d=3, h=5):
    rng, S = split(p, seed, .5); P = init(rng, p, d, h, np.float64)
    a, b, y = S['train']; I = np.eye(p); Oa, Ob = I[a], I[b]
    _, g = loss_grad(P, a, b, y, Oa, Ob); worst = 0.
    for k in NAMES:
        for i in range(P[k].size):
            old = P[k].flat[i]
            P[k].flat[i] = old + 1e-6; lp = loss_grad(P, a, b, y, Oa, Ob)[0]
            P[k].flat[i] = old - 1e-6; lm = loss_grad(P, a, b, y, Oa, Ob)[0]
            P[k].flat[i] = old
            num = (lp - lm) / 2e-6
            worst = max(worst, abs(num - g[k].flat[i]) / max(1e-8, abs(num) + abs(g[k].flat[i])))
    print('max relative gradient error', worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p', type=int, default=59); ap.add_argument('--d', type=int, default=32)
    ap.add_argument('--hidden', type=int, default=128); ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--every', type=int, default=100); ap.add_argument('--sleep', type=int, default=500)
    ap.add_argument('--patience', type=int, default=5, help='evals with val,test>=.99 before stopping; 0=never')
    ap.add_argument('--fracs', type=float, nargs='+', default=[.3, .4, .5])
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--methods', nargs='+', default=['wd', 'sleep', 'shrink'])
    ap.add_argument('--tag', default='grokking_wake_sleep'); ap.add_argument('--gradcheck', action='store_true')
    a = ap.parse_args()
    if a.gradcheck: return gradcheck()
    assert max(a.fracs) <= .6
    cfg = vars(a)
    jobs = [(cfg, s, f, m, hp) for f in a.fracs for s in range(a.seeds) for m in a.methods
            for hp in (WD if m == 'wd' else LAM)]
    root = Path(__file__).resolve().parents[1] / 'results'; root.mkdir(exist_ok=True)
    with (root / f'{a.tag}.tsv').open('w') as f, (root / f'{a.tag}_trace.tsv').open('w') as g, Pool(a.jobs) as pool:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); t = csv.writer(g, delimiter='\t', lineterminator='\n')
        w.writerow('seed p frac method hp n_train t_train t_val t_test stopped loss train_acc val_acc '
                   'test_acc norm fourier_top5 eff_rank_E last_sleep'.split())
        t.writerow('seed p frac method hp step loss train_acc val_acc test_acc norm fourier_top5 eff_rank_E'.split())
        for row, trace in pool.imap(run, jobs):
            w.writerow(row); t.writerows(trace); f.flush(); g.flush()
            print(*row[:9], flush=True)


if __name__ == '__main__':
    main()
