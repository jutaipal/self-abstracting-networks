"""Compare directed structural patterns with each network's own degree null."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import softmax
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SHA = "bd05af64c7d8c14ff44988e0f009b45d1ebe7db0b7194fff341fc4885cc91d38"
HERE = Path(__file__).resolve().parent


def rnn(seed, width, epochs=10):
    """Simple tanh RNN. Read one 8-pixel row per step. Full BPTT and Adam."""
    x, y = load_digits(return_X_y=True)
    train, test = train_test_split(np.arange(len(y)), test_size=0.25,
                                   stratify=y, random_state=3100)
    x = (x.reshape(-1, 8, 8) / 16).astype(np.float32)
    rng = np.random.default_rng(seed)

    def rand(i, j):
        return (rng.normal(size=(i, j)) / np.sqrt(i)).astype(np.float32)

    params = [rand(8, width), rand(width, width), rand(width, 10),
              np.zeros(width, np.float32), np.zeros(10, np.float32)]
    u, w, v, b, c = params
    m, s = [[np.zeros_like(p) for p in params] for _ in range(2)]

    def forward(ix):
        h = [np.zeros((len(ix), width), np.float32)]
        for row in x[ix].transpose(1, 0, 2):
            h.append(np.tanh(row @ u + h[-1] @ w + b))
        return h, softmax(h[-1] @ v + c, axis=1)

    step = 0
    for _ in range(epochs):
        for ix in np.array_split(rng.permutation(train), 23):
            h, dp = forward(ix)
            dp[np.arange(len(ix)), y[ix]] -= 1
            dp /= len(ix)
            dh = dp @ v.T
            du, dw, db = np.zeros_like(u), np.zeros_like(w), np.zeros_like(b)
            for t in range(7, -1, -1):
                dz = dh * (1 - h[t + 1]**2)
                dw += h[t].T @ dz
                du += x[ix, t].T @ dz
                db += dz.sum(0)
                dh = dz @ w.T
            step += 1
            for p, a, z, g in zip(params, m, s, [du, dw, h[-1].T @ dp, db, dp.sum(0)]):
                a[:] = 0.9 * a + 0.1 * g
                z[:] = 0.999 * z + 0.001 * g**2
                p -= 0.002 * (a / (1 - 0.9**step)) / (np.sqrt(z / (1 - 0.999**step)) + 1e-8)
    return w, (forward(test)[1].argmax(1) == y[test]).mean()


def support(w, count):
    scores = np.abs(w)
    np.fill_diagonal(scores, -np.inf)
    out = np.zeros_like(w, dtype=bool)
    out.flat[np.argpartition(scores.ravel(), -count)[-count:]] = True
    return out


def counts(a):
    """Non-induced. With zero diagonal, every rectangle uses four distinct cells."""
    f = a.astype(float)
    common = (f @ f.T)[np.triu_indices(len(a), 1)]
    return int((a & a.T).sum() // 2), int((common * (common - 1) / 2).sum())


def rewire(a, rng, fixed):
    """Independent restarts, 20 proposals per movable edge, rejections count."""
    b = a.copy()
    moves = np.argwhere(a & ~a.T if fixed else a).tolist()
    n = len(moves)
    accept = 0
    if n > 1:
        for e, f in rng.integers(n, size=(20 * n, 2)).tolist():
            i, j = moves[e]
            k, l = moves[f]
            if i == l or k == j or b[i, l] or b[k, j]:
                continue
            if fixed and (b[l, i] or b[j, k]):
                continue
            b[i, j] = b[k, l] = False
            b[i, l] = b[k, j] = True
            moves[e][1], moves[f][1] = l, j
            accept += 1
    for axis in (0, 1):
        assert np.array_equal(a.sum(axis), b.sum(axis))
    assert not b.diagonal().any()
    if fixed:
        assert np.array_equal(a & a.T, b & b.T)
    return b, accept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, help='Varshney et al. ConnOrdered_040903.mat')
    args = parser.parse_args()
    if hashlib.sha256(args.file.read_bytes()).hexdigest() != SHA:
        raise ValueError('Expected the pinned source file, see CONNECTOME.md')
    a = loadmat(args.file)['A_init_t_ordered'].toarray() > 0
    assert a.shape == (279, 279) and a.sum() == 2194 and not a.diagonal().any()
    nets = [('worm', 0, '', a)]
    for seed in range(8101, 8106):
        w, acc = rnn(seed, len(a))
        nets.append(('rnn', seed, f'{acc:.6f}', support(w, a.sum())))
    with (HERE / 'graphs.tsv').open('w') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(['graph', 'seed', 'accuracy', 'null', 'draw', 'swaps',
                         'mutual_pairs', 'rectangles'])
        for name, seed, acc, graph in nets:
            observed = counts(graph)
            writer.writerow([name, seed, acc, 'observed', 0, 0, *observed])
            print(name, seed, acc, observed, flush=True)
            for fixed in (False, True):
                label = 'fixed_mutual' if fixed else 'degree'
                values = []
                for j in range(1, 33):
                    b, num = rewire(graph, np.random.default_rng([431, seed, int(fixed), j]), fixed)
                    values.append(counts(b))
                    writer.writerow([name, seed, acc, label, j, num, *values[-1]])
                print(label, np.mean(values, axis=0), observed / np.mean(values, axis=0), flush=True)


if __name__ == '__main__':
    main()
