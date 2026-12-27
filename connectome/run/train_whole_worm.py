"""Train size- and edge-matched whole-worm recurrent networks (279 neurons, 2194 edges)
following the exact digit-classification, Adam, magnitude-pruning and fixed-mask refit
protocol of train.py (six seeds 8101..8106). Saves models/wormwhole{seed}.npz."""
import sys
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.special import softmax
from pathlib import Path

N_NEURONS = 279
N_EDGES = 2194


def top_mask(w, k):
    x = np.abs(w)
    np.fill_diagonal(x, -np.inf)
    a = np.zeros_like(x, bool)
    a.flat[np.argpartition(x.ravel(), -k)[-k:]] = True
    return a


def fit(seed):
    rng = np.random.default_rng(seed)
    x, y = load_digits(return_X_y=True)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=3100)
    x = (x.reshape(-1, 8, 8) / 16).astype('f')

    def r(m, n):
        return (rng.normal(size=(m, n)) / np.sqrt(m)).astype('f')

    a = N_NEURONS
    u, w, v = r(8, a), r(a, a), r(a, 10)
    c, e = np.zeros(a, 'f'), np.zeros(10, 'f')
    pars = [u, w, v, c, e]

    def fwd(ix):
        h = [np.zeros((len(ix), a), 'f')]
        for row in x[ix].transpose(1, 0, 2):
            h.append(np.tanh(row @ u + h[-1] @ w + c))
        return h, softmax(h[-1] @ v + e, axis=1)

    def acc():
        return float((fwd(te)[1].argmax(1) == y[te]).mean())

    def optimize(epochs, mask_w=None):
        m = [np.zeros_like(k) for k in pars]
        s = [np.zeros_like(k) for k in pars]
        t = 0
        for _ in range(epochs):
            for ix in np.array_split(rng.permutation(tr), 16):
                h, g = fwd(ix)
                g[np.arange(len(ix)), y[ix]] -= 1
                g /= len(ix)
                dh = g @ v.T
                du, dw = np.zeros_like(u), np.zeros_like(w)
                dc = np.zeros_like(c)
                for j in range(8, 0, -1):
                    k = dh * (1 - h[j] ** 2)
                    du += x[ix, j - 1].T @ k
                    dw += h[j - 1].T @ k
                    dc += k.sum(0)
                    dh = k @ w.T
                t += 1
                lr = 0.001 * np.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
                for param, mm, ss, gr in zip(pars, m, s, [du, dw, h[-1].T @ g, dc, g.sum(0)]):
                    mm[:] = 0.9 * mm + 0.1 * gr
                    ss[:] = 0.999 * ss + 0.001 * gr ** 2
                    param -= lr * mm / (np.sqrt(ss) + 1e-8)
                if mask_w is not None:
                    w[:] *= mask_w

    init_w = w.copy()
    optimize(15)
    dense = acc()
    pre_w = w.copy()
    mw = top_mask(w, N_EDGES)
    w[:] *= mw
    cut = acc()
    optimize(10, mw)
    refit = acc()
    assert np.array_equal(w != 0, mw)
    out = Path('models') / f'wormwhole{seed}.npz'
    np.savez(out, initial=init_w, whole=pre_w, refit=w, acc=np.array([dense, cut, refit]))
    print(f'wormwhole {seed}: dense={dense:.4f} cut={cut:.4f} refit={refit:.4f}', flush=True)


if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[1:]] if len(sys.argv) > 1 else list(range(8101, 8107))
    for s in seeds:
        fit(s)
