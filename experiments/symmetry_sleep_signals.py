"""Sleep that discovers a hidden symmetry of continuous inputs and rewrites the network to respect it.

Data: signals on a cycle of N sensors whose order is scrambled by an unknown permutation. Each
signal is smooth stationary background noise plus one of K random unit-norm motifs (length L) at
a random cyclic position, scaled by AMP; the label is the motif. The task is shift-invariant in
the true sensor order, which the learner is not given.
Network: one hidden ReLU layer (H units) and a linear readout; full-batch AdamW in NumPy
(decoupled decay on weights only), manual backprop (checked by --gradcheck).
Sleep (once, at step --sleep): the cyclic sensor order is discovered from the training inputs
alone, without labels. A stationary covariance is circulant in the true order, so its
eigenvectors are Fourier characters; among the leading eigenvectors, the pair (u, v) whose
combination z = u + i v has the most uniform modulus (a unit-phase vector, as a character is)
is chosen, and sorting the sensors by the phase of z gives the cyclic order. Its fit is the
relative Frobenius error of the covariance after averaging along the recovered cyclic diagonals.
The rewrite keeps every weight but reads each hidden unit's input weights as a filter applied at
all N cyclic shifts in the discovered order, and averages the unit over the shifts (group
pooling, the Reynolds operator of the shift group). A template fitted to examples at particular
positions thereby becomes a detector at every position.
Methods: dense (no sleep), sym (discovered order), wrong (a random order: control; this is a
circular CNN with global pooling on the scrambled sensors), oracle (the true order, pooled from
step 0), reset (discovered order as sym, but the wake weights and optimiser state are discarded at
sleep and training restarts from the step-0 initialisation: forgetting what led to the abstraction).
'select' in the analysis picks dense or sym (and weight decay) per seed by the final
validation loss, so the symmetry must pay for itself on held-out data; the validation set has as
many examples as the training set. That pre-registered gate failed the 'where' control (an
overconfident dense net loses to an uninformative pooled one on raw cross-entropy), so the
column val_loss_cal (cross-entropy after one fitted temperature) was added afterwards for a
calibrated gate, tested on fresh 'where' seeds.
Tasks: 'what' (label = motif, shift-invariant) and 'where' (label = quarter of the cycle where the
motif starts; same inputs, so the input symmetry is not a symmetry of the task: negative control).
Run: OPENBLAS_NUM_THREADS=1 python experiments/symmetry_sleep_signals.py --jobs 2
"""
import argparse, csv
from multiprocessing import Pool
from pathlib import Path
import numpy as np

N, K, L, AMP, SMOOTH = 32, 4, 6, 1.5, 2.
H, LR, B1, B2, EPS = 64, 3e-3, .9, .999, 1e-8
WDS = (1e-3, 1e-1)
METHODS = ('dense', 'sym', 'wrong', 'oracle')


def make_data(seed, m, n_val=500, n_test=2000, task='what'):
    rng = np.random.default_rng([seed, 0])
    motifs = rng.normal(size=(K, L)); motifs /= np.linalg.norm(motifs, axis=1, keepdims=True)
    d = np.minimum(np.arange(N), N - np.arange(N))
    kern = np.exp(-.5 * (d / SMOOTH) ** 2); kern /= np.linalg.norm(kern)
    perm = rng.permutation(N)                                 # observed sensor j = true position perm[j]
    def sample(count, r):
        noise = np.real(np.fft.ifft(np.fft.fft(r.normal(size=(count, N)), axis=1) * np.fft.fft(kern), axis=1))
        y = r.integers(0, K, count); s = r.integers(0, N, count)
        cols = (s[:, None] + np.arange(L)) % N
        noise[np.arange(count)[:, None], cols] += AMP * motifs[y]
        return noise[:, perm], (y if task == 'what' else s // (N // K))   # 'where': quarter of the cycle
    return (sample(m, np.random.default_rng([seed, 1])), sample(n_val, np.random.default_rng([seed, 2])),
            sample(n_test, np.random.default_rng([seed, 3])), perm)


def discover_order(X, top=6):
    """Cyclic order of the observed sensors from the phases of the most character-like eigenpair."""
    C = np.cov(X, rowvar=False); w, V = np.linalg.eigh(C); V = V[:, np.argsort(-w)[:top]]
    best = None
    for i in range(top):
        for j in range(i + 1, top):
            z = V[:, i] + 1j * V[:, j]; mod = np.abs(z)
            u = mod.std() / mod.mean()
            if best is None or u < best[0]: best = (u, z)
    pos = refine_cycle(np.argsort(np.angle(best[1])), C)     # pos[t] = observed sensor at cyclic place t
    Co = C[np.ix_(pos, pos)]; idx = (np.arange(N)[None, :] - np.arange(N)[:, None]) % N
    diag = np.array([Co[idx == k].mean() for k in range(N)])
    fit = np.linalg.norm(Co - diag[idx]) / np.linalg.norm(Co)
    return pos, float(fit), float(best[0])


def refine_cycle(pos, C):
    """Local consistency for the phase order: 2-opt segment reversals while they raise the total
    correlation between cyclic neighbours (neighbours of a smooth signal correlate most)."""
    d = np.sqrt(np.diag(C)); R = C / np.outer(d, d); pos = pos.copy(); n = len(pos); improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n if i else n - 1):
                a, b, c_, e = pos[i], pos[i + 1], pos[j], pos[(j + 1) % n]
                if R[a, c_] + R[b, e] > R[a, b] + R[c_, e] + 1e-12:
                    pos[i + 1:j + 1] = pos[i + 1:j + 1][::-1]; improved = True
    return pos


def order_accuracy(pos, perm):
    """Fraction of cyclic neighbours in the discovered order that are neighbours in the true order."""
    tp = perm[pos]                                            # true positions along the discovered cycle
    return float(np.mean(np.minimum((tp - np.roll(tp, -1)) % N, (np.roll(tp, -1) - tp) % N) == 1))


def shift_index(pos):
    """idx[s, j]: observed sensor whose value moves to sensor j under a cyclic shift by s in order pos."""
    idx = np.empty((N, N), int); t = np.arange(N)
    for s in range(N): idx[s, pos[t]] = pos[(t - s) % N]
    return idx


def init(rng):
    u = lambda fan, shape: rng.uniform(-1, 1, shape) / np.sqrt(fan)
    return {'W1': u(N, (H, N)), 'b1': u(N, H), 'W2': u(H, (K, H)), 'b2': u(H, K)}


def loss_grad(P, X, y, idx=None):
    """Mean cross-entropy and gradients; idx None = dense hidden layer, else group-pooled."""
    n = len(y)
    if idx is None:
        pre = X @ P['W1'].T + P['b1']; Hh = np.maximum(pre, 0)
    else:
        Xs = X[:, idx]                                        # (n, N shifts, N sensors)
        pre = (Xs.reshape(-1, N) @ P['W1'].T).reshape(n, N, H) + P['b1']; Hh = np.maximum(pre, 0).mean(1)
    Z = Hh @ P['W2'].T + P['b2']; Z = Z - Z.max(1, keepdims=True); lse = np.log(np.exp(Z).sum(1, keepdims=True))
    loss = float(-(Z - lse)[np.arange(n), y].mean())
    dZ = np.exp(Z - lse); dZ[np.arange(n), y] -= 1; dZ /= n
    g = {'W2': dZ.T @ Hh, 'b2': dZ.sum(0)}; dH = dZ @ P['W2']
    if idx is None:
        dpre = dH * (pre > 0); g['W1'] = dpre.T @ X; g['b1'] = dpre.sum(0)
    else:
        dpre = (dH[:, None, :] / N) * (pre > 0); g['W1'] = dpre.reshape(-1, H).T @ Xs.reshape(-1, N); g['b1'] = dpre.sum((0, 1))
    return loss, g, Z


def adamw(P, g, M, V, t, wd):
    bc1, bc2 = 1 - B1 ** t, 1 - B2 ** t
    for k in P:
        if k in ('W1', 'W2'): P[k] *= 1 - LR * wd
        M[k] = B1 * M[k] + (1 - B1) * g[k]; V[k] = B2 * V[k] + (1 - B2) * g[k] ** 2
        P[k] -= (LR / bc1) * M[k] / (np.sqrt(V[k] / bc2) + EPS)


def evaluate(P, X, y, idx):
    loss, _, Z = loss_grad(P, X, y, idx)
    return loss, float((Z.argmax(1) == y).mean())


def calibrated_nll(P, X, y, idx):
    """Cross-entropy after one temperature is fitted on the same set (grid over log T), so that an
    overconfident model is judged by the information in its ranking, not by its confidence."""
    Z = loss_grad(P, X, y, idx)[2]; best = np.inf
    for logT in np.linspace(-3, 6, 181):
        S = Z / np.exp(logT); S = S - S.max(1, keepdims=True)
        best = min(best, float(-(S - np.log(np.exp(S).sum(1, keepdims=True)))[np.arange(len(y)), y].mean()))
    return best


def run(job):
    c, task, seed, m, method, wd = job
    (Xtr, ytr), (Xva, yva), (Xte, yte), perm = make_data(seed, m, n_val=m, task=task)
    P = init(np.random.default_rng([seed, 4]))                # same initialisation for every method
    M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
    idx = shift_index(np.argsort(perm)) if method == 'oracle' else None
    fit = uni = acc_order = float('nan'); t0 = 0
    for t in range(1, c['steps'] + 1):
        if t == c['sleep'] and method in ('sym', 'wrong', 'reset'):
            pos, fit, uni = discover_order(Xtr)
            if method == 'wrong': pos = np.random.default_rng([seed, 5]).permutation(N)
            acc_order = order_accuracy(pos, perm); idx = shift_index(pos)
            if method == 'reset':                             # forget the wake weights: fresh start in the new structure
                P = init(np.random.default_rng([seed, 4])); t0 = t - 1
                M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
        _, g, _ = loss_grad(P, Xtr, ytr, idx); adamw(P, g, M, V, t - t0, wd)
    tr = evaluate(P, Xtr, ytr, idx); va = evaluate(P, Xva, yva, idx); te = evaluate(P, Xte, yte, idx)
    return (task, seed, m, method, wd, *tr, *va, *te, acc_order, fit, uni, calibrated_nll(P, Xva, yva, idx))


def gradcheck():
    rng = np.random.default_rng(0); (X, y), _, _, perm = make_data(0, 16)
    P = {k: v.astype(np.float64) for k, v in init(rng).items()}
    for idx in (None, shift_index(np.argsort(perm))):
        _, g, _ = loss_grad(P, X, y, idx); worst = 0.
        for k in P:
            for i in rng.choice(P[k].size, min(40, P[k].size), replace=False):
                old = P[k].flat[i]
                P[k].flat[i] = old + 1e-6; lp = loss_grad(P, X, y, idx)[0]
                P[k].flat[i] = old - 1e-6; lm = loss_grad(P, X, y, idx)[0]; P[k].flat[i] = old
                num = (lp - lm) / 2e-6; worst = max(worst, abs(num - g[k].flat[i]) / max(1e-8, abs(num) + abs(g[k].flat[i])))
        print('dense' if idx is None else 'pooled', 'max relative gradient error', f'{worst:.2e}')
    pos, fit, uni = discover_order(make_data(0, 256)[0][0])
    print('discovery on 256 training inputs: neighbour accuracy', order_accuracy(pos, perm), 'fit', round(fit, 3), 'modulus spread', round(uni, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', type=int, nargs='+', default=[32, 64, 128, 256])
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--sleep', type=int, default=500); ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--methods', nargs='+', default=list(METHODS)); ap.add_argument('--tag', default='symmetry_sleep_signals')
    ap.add_argument('--tasks', nargs='+', default=['what', 'where'])
    ap.add_argument('--gradcheck', action='store_true')
    a = ap.parse_args()
    if a.gradcheck: return gradcheck()
    jobs = [(vars(a), task, s, m, meth, wd) for task in a.tasks for m in a.sizes for s in range(a.seed0, a.seed0 + a.seeds) for meth in a.methods for wd in WDS]
    root = Path(__file__).resolve().parents[1] / 'results'
    with (root / f'{a.tag}.tsv').open('w') as f, Pool(a.jobs) as pool:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow('task seed m method wd train_loss train_acc val_loss val_acc test_loss test_acc order_accuracy order_fit modulus_spread val_loss_cal'.split())
        for row in pool.imap(run, jobs):
            w.writerow(row); f.flush(); print(*row[:5], *(round(x, 3) for x in row[5:]), flush=True)


if __name__ == '__main__':
    main()
