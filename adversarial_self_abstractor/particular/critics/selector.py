"""Budgeted route selection with a separate confirmation panel. No generator edit."""
import csv
from collections import defaultdict

import numpy as np
from neural import checkpoints, predict
from problem import draw, scores
from routes import permute


def run(out):
    col = 'seed case budget val_raw val_pair pick_pair test_raw test_pair selected averaged same_width selected_win regret'
    out.writerow(col.split())
    rows = defaultdict(list)
    raw = np.arange(12)
    for seed in range(29300, 29332):
        for case in ['inside','outside','cross','null']:
            truth, _, data = draw(seed, 'inside' if case=='cross' else case)
            if case == 'cross':
                order = raw.copy()
                j = truth[0]
                order[j], order[j+6] = j+6, j
                data = [permute(p, order) for p in data]
            cache = {}

            def train(width, view, offset=0):
                key = (width, tuple(view), offset)
                if key not in cache:
                    tr, val, te = [permute(p, view) for p in data]
                    t, w = list(checkpoints(tr, len(view), width, seed + offset, single=True))[-1]
                    assert t == 80
                    cache[key] = (predict(val,len(view),w)[0], predict(te,len(view),w)[0])
                return cache[key]

            def metric(values):
                return scores(*np.split(values, 2))

            for budget in (32, 64):
                general = train(budget//2, raw)
                first = train(budget//4, raw[:6])
                second = train(budget//4, raw[6:], 100000)
                pair = [(a+b)/2 for a, b in zip(first, second)]
                vg, vp = metric(general[0])[0], metric(pair[0])[0]
                choose = vp > vg
                chosen = pair if choose else general
                sel, win = metric(chosen[1])
                g, p = metric(general[1])[0], metric(pair[1])[0]
                avg = metric((general[1]+pair[1])/2)[0]
                wide = metric(train(budget, raw)[1])[0]
                values = [int(choose),g,p,sel,avg,wide,win,round(max(g,p)-sel,7)]
                out.writerow([seed, case, budget, vg, vp, *values])
                rows[case,budget].append(values)
    print('case budget pick_pair test_raw test_pair selected averaged same_width selected_win regret')
    idx = np.random.default_rng(29332).integers(0,32,(10000,32))
    for (case,budget), v in rows.items():
        v = np.array(v)
        print(case, budget, int(sum(v[:,0])), *v[:,1:].mean(axis=0).round(6))
        delta = v[:,3]-v[:,5]
        print('selected_minus_same_width', round(delta.mean(),6),
              *np.quantile(delta[idx].mean(axis=1),[.025,.975]).round(6))


if __name__ == '__main__':
    with open('selector.csv','w',newline='') as f:
        run(csv.writer(f, lineterminator='\n'))
