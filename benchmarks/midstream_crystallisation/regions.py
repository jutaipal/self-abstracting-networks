"""Post hoc diagnostic. Can the new branch recover edges absent in the source?"""
import csv
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
import run


def evaluate(spec):
    seed, _, kind, _ = spec
    rows = []
    def observe(t, names, pred, truth, test, block, source):
        target = block != 0
        for region, mask in [('shared',target & source), ('novel',target & ~source),
                             ('spurious',source & ~target)]:
            chosen = mask & test
            if not chosen.any():
                continue
            err = (pred-truth)[:,chosen]
            for i, name in enumerate(names):
                if name in ('svd','init','pull','gate','base','shuffled'):
                    rows.append((kind,seed,t,region,name,chosen.sum(),
                                 '%.8g'%np.sqrt(np.mean(err[i]**2))))
    replay = run.run(spec,observe)
    with open(f'follow/{kind}512.tsv') as f:
        expected = [r for r in csv.reader(f,delimiter='\t') if r[0] == str(seed)]
    assert expected == [list(map(str,r)) for r in replay]
    return rows


if __name__ == '__main__':
    groups = defaultdict(list)
    with ProcessPoolExecutor(4) as pool, open('regions.tsv','w') as f:
        w = csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('kind seed step region arm cells rmse'.split())
        for rows in pool.map(evaluate, [(s,512,k,True) for k in ('weak','signal')
                                       for s in range(73101,73125)]):
            w.writerows(rows)
            for k,s,t,r,a,n,loss in rows:
                groups[k,t,r,a].append(float(loss))
    for key, values in groups.items():
        if key[-1] in ('svd','init','pull'):
            print(*key,len(values),round(np.mean(values),4))
