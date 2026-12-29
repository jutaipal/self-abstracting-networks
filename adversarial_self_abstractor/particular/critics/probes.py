"""Directions stay on probation until a fresh paired test accepts one."""
import csv

import numpy as np
from scipy.special import bdtrc

from problem import CASES, SEEDS, TRIPLES, PREFIX, REST, draw, scores, error
from neural import checkpoints, predict


def products(p, ids):
    return np.prod(np.sign(p.X[:, TRIPLES[ids]]), axis=-1)


def swap(real, fake):
    """Exact one-sided swap within each X, conditional on discordant pairs."""
    w, l = int(np.sum(real > fake)), int(np.sum(real < fake))
    return float(bdtrc(w - 1, w + l, .5)) if w else 1.


def nominate(panel, tr, confirm):
    # Compute only the requested panel. Ties follow panel order.
    coef = products(tr, panel).T @ np.sign(tr.real) / len(tr.X)
    k = np.argmax(abs(coef))
    index, slope = panel[k], coef[k]
    f = products(confirm, index) * np.sign(slope)
    p = swap(f*np.sign(confirm.real), f*np.sign(confirm.fake))
    return index, slope, p


def panels(seed):
    rng = np.random.default_rng([seed, 7])
    independent = np.concatenate([rng.choice(len(TRIPLES), 20, replace=False) for _ in range(4)])
    # Identical first panel. Keep first appearances and fill repeats with fresh directions.
    ordered = np.array(list(dict.fromkeys(independent.tolist()+rng.permutation(len(TRIPLES)).tolist())))
    assert len(ordered) == len(TRIPLES) and np.array_equal(ordered[:20], independent[:20])
    return [('prefix', PREFIX), ('iid80', independent), ('disjoint80', ordered[:80]),
            ('full', np.arange(len(TRIPLES))), ('omitted', REST)]


def run(writer, early):
    writer.writerow('seed case n method distinct index slope p accept right wrong test_auc test_win mse tail max_error'.split())
    early.writerow('seed case early_auc early_p prefix_p omitted_p route late_auc late_p'.split())
    for seed in SEEDS:
        for case in CASES:
            truth, theta, (train, confirm, test) = draw(seed, case)
            net = checkpoints(train, 12, 32, seed)
            t, weights = next(net)
            assert t == 20
            er, ef = np.split(predict(confirm, 12, weights)[0], 2)
            for n in (16, 256):
                tr = train.rows(n)
                proposals = {name: (len(np.unique(ids)), *nominate(ids, tr, confirm))
                             for name, ids in panels(seed)}
                # Both nominees frozen using training data alone. Never refit on confirmation.
                prefix, extra = proposals['prefix'], proposals.pop('omitted')
                take_first = prefix[-1] <= .025
                proposals['fallback'] = prefix if take_first else (220, *extra[1:])
                route = 'keep' if take_first else ('open' if extra[-1] <= .025 else 'abstain')
                for method, (count, j, slope, p) in proposals.items():
                    accept = p <= .025
                    correct = tuple(TRIPLES[j]) == truth
                    right = accept and correct and slope > 0
                    f = products(test, j) * np.sign(slope)
                    metrics = scores(f*np.sign(test.real), f*np.sign(test.fake))
                    loss = error(theta, correct, slope if accept else 0.)
                    writer.writerow([seed, case, n, method, count, j, slope, format(p,'.9g'),
                                     int(accept), int(right), int(accept and not right), *metrics, *loss])
            t, last = next(net)
            assert t == 80
            lr, lf = np.split(predict(confirm, 12, last)[0], 2)
            early.writerow([seed, case, scores(er, ef)[0], format(swap(er, ef),'.9g'),
                            format(prefix[-1],'.9g'), format(extra[-1],'.9g'), route,
                            scores(lr, lf)[0], format(swap(lr, lf),'.9g')])


if __name__ == '__main__':
    with open('probes.csv','w',newline='') as out, open('checkpoint.csv','w',newline='') as ckpt:
        run(csv.writer(out, lineterminator='\n'), csv.writer(ckpt, lineterminator='\n'))
