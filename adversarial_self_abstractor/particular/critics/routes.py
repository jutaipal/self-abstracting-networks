"""Paired topology comparison with fresh seeds. No fitting on confirmation or test."""
from collections import defaultdict
import csv

import numpy as np
from neural import checkpoints, predict
from problem import Pairs, draw, scores


def permute(pair, order):
    return Pairs(pair.X[:, order], pair.real, pair.fake)


def fit(train, test, width, seed, views):
    train_scores = []
    test_scores = []
    for r, view in enumerate(views):
        d = len(view)
        x = permute(train, view)
        t, w = list(checkpoints(x, d, width, seed + 100000*r))[-1]
        assert t == 80
        train_scores.append(predict(x, d, w)[0])
        test_scores.append(predict(permute(test, view), d, w)[0])
    def metrics(arr):
        return scores(*np.split(np.mean(arr, axis=0), 2))
    return [metrics(train_scores)[0], *metrics(test_scores)]


def run(out):
    out.writerow('seed case truth critic train_auc test_auc test_win'.split())
    results = defaultdict(list)
    raw = np.arange(12)
    for seed in range(28200, 28232):
        for case in ['inside','outside','cross','null']:
            truth, _, (train, _, test) = draw(seed, 'inside' if case == 'cross' else case)
            if case == 'cross':
                order = raw.copy()
                j = truth[0]
                order[j], order[j+6] = j+6, j
                train, test = permute(train, order), permute(test, order)
                truth = tuple(sorted([j+6, *truth[1:]]))
                assert min(truth) < 6 <= max(truth)
            for name, width, views in [('wide',32,[raw]), ('restarts',16,[raw, raw]),
                                       ('halves',16,[raw[:6], raw[6:]])]:
                values = fit(train, test, width, seed, views)
                out.writerow([seed, case, '-'.join(map(str, truth)), name, *values])
                results[case,name].append(values)
    idx = np.random.default_rng(28232).integers(0,32,(10000,32))
    print('case method mean_train_auc mean_test_auc mean_test_win n_at_057')
    for (case,name), a in results.items():
        print(case, name, *np.mean(a,axis=0).round(6), int(sum(np.array(a)[:,1]>=.57)))
        if name == 'halves':
            delta = np.array(a)[:,1]-np.array(results[case,'restarts'])[:,1]
            print(case, 'halves_minus_restarts', round(delta.mean(),6),
                  *np.quantile(delta[idx].mean(axis=1),[.025,.975]).round(6))


if __name__ == '__main__':
    with open('routes.csv','w',newline='') as f:
        run(csv.writer(f, lineterminator='\n'))
