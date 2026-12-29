import csv
from collections import defaultdict
import numpy as np
from pilot import METHODS, CASES

for n in (16,128):
    with open(f'n{n}.csv') as f:
        rows = list(csv.DictReader(f))
    subsets = defaultdict(list)
    for r in rows:
        subsets[r['case'],r['method']].append(r)
    print('n case method proposed_collapses accepted exact_signed_target harmful lost_strong old_mse new_mse severe')
    for case in CASES:
        for method in METHODS:
            rr = subsets[case,method]
            assert [int(r['seed']) for r in rr]==list(range(31000,31256))
            means = [round(np.mean([float(r[k]) for r in rr]),5) for k in ['old_mse','new_mse']]
            print(n, case, method, *(sum(int(r[k]) for r in rr) for k in
                  ['collapse','accept','target','harm','lost']), *means, sum(int(r['severe']) for r in rr))
        if case in ('path','competing'):
            diff = np.array([float(a['new_mse'])-float(b['new_mse']) for a,b in
                            zip(subsets[case,'top4'],subsets[case,'matching'])])
            idx = np.random.default_rng(31256).integers(0,len(diff),(10000,len(diff)))
            print(n,case,'top4 minus matching',round(diff.mean(),6),
                  *np.quantile(diff[idx].mean(axis=1),[.025,.975]).round(6))
