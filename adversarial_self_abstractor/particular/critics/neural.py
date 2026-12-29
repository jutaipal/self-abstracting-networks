"""Controlled width and restart ablations and the two pinned arena critics."""
import csv
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.special import expit
from problem import SEEDS, CASES, draw, scores

for filename, digest in [
    ('discriminator_arena.py', '552a0163417ccfffa3edfac710d66250fe92de83158282be3fa9aac3e0bd4206'),
    ('generative_model.py', 'bb045669f0e6779c119471ddfd1813db57bcaf87a9102a5c224a06cfa4ca4362')
]:
    if sha256((Path(__file__).parent/'pinned'/filename).read_bytes()).hexdigest() != digest:
        raise ValueError('Unexpected arena revision for '+filename)

from pinned.discriminator_arena import MLPRawXYDiscriminator, DynamicResidualTargetedDiscriminator


class Reference:
    def predict_mean(self, X):
        return np.zeros(len(X))

    def predict_aleatoric_var(self, X):
        return np.full(len(X), 1 + .1**2/3)


def features(pair, d):
    x = pair.X[:, :d]
    return np.column_stack([np.vstack([x, x]), np.r_[pair.real, pair.fake], np.ones(len(x)*2)])


def checkpoints(train, d, width, seed, *, single=False):
    """Full-batch binary cross-entropy, 4 independent fits in parallel for width 8."""
    x = features(train, d)
    target = np.repeat([1., 0.], len(train.X))[None, :, None]
    rng = np.random.default_rng([seed, 19, width])
    copies = 4 if width == 8 and not single else 1
    a = rng.normal(0, np.sqrt(2/(d+1)), (copies, d+2, width))
    a[:, -1] = 0
    b = rng.normal(0, 1/np.sqrt(width), (copies, width, 1))
    c = np.zeros((copies, 1, 1))
    weights = [a, b, c]
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    for t in range(1, 81):
        h = np.maximum(0, x @ a)
        delta = (expit(h @ b + c) - target) / len(x)
        grad = [x.T @ ((delta @ b.transpose(0, 2, 1)) * (h > 0)),
                h.transpose(0, 2, 1) @ delta, delta.sum(axis=1, keepdims=True)]
        for i, w in enumerate(weights):
            m[i] = .9*m[i] + .1*grad[i]
            v[i] = .999*v[i] + .001*grad[i]**2
            w -= .02 * (m[i]/(1-.9**t)) / (np.sqrt(v[i]/(1-.999**t)) + 1e-8)
        if t in (20, 80):
            yield t, tuple(w.copy() for w in weights)


def predict(pair, d, weights):
    a, b, c = weights
    return expit(np.maximum(0, features(pair, d) @ a) @ b + c)[:, :, 0]


def run(out):
    out.writerow(['seed','case','truth','critic','updates','train_auc','test_auc','test_win','truth_nominated'])
    for seed in SEEDS:
        for case in CASES:
            truth, _, (tr, _, test) = draw(seed, case)
            key = [seed, case, '-'.join(map(str, truth))]
            for d, width, name in [(12,8,'small'), (12,32,'wide'), (6,32,'masked')]:
                for t, weights in checkpoints(tr, d, width, seed):
                    fit = predict(tr, d, weights)
                    held = predict(test, d, weights)
                    for label, reduce in [(name, lambda p: p[0])] + (
                            [('ensemble', lambda p: p.mean(axis=0))] if width == 8 else []):
                        train_auc = scores(*np.split(reduce(fit), 2))[0]
                        out.writerow(key+[label, t, train_auc, *scores(*np.split(reduce(held), 2)), ''])
            for name, cls in [('dynamic', DynamicResidualTargetedDiscriminator), ('raw', MLPRawXYDiscriminator)]:
                real, fake, diag = cls().fit_and_score(tr.X, tr.real, tr.fake, test.X,
                                                        test.real, test.fake, Reference(), seed)
                nom = int(truth in diag['synthesized_spec']['top_triples']) if name == 'dynamic' else ''
                out.writerow(key+[name, '', '', *scores(real, fake), nom])
        if seed % 8 == 3:
            print(seed, flush=True)


if __name__ == '__main__':
    with open('neural.csv', 'w', newline='') as f:
        run(csv.writer(f, lineterminator='\n'))
