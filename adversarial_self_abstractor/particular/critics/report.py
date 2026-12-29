"""Audit paired results and make sensitivity calculations without updating the pilot."""
import csv
from collections import defaultdict
from itertools import product

import numpy as np

from problem import SEEDS, CASES, PREFIX, REST, TRIPLES, draw
from probes import swap, products


def read(file, count, cols):
    with open(file+'.csv') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count
    assert len({tuple(r[c] for c in cols) for r in rows}) == count
    assert {int(r['seed']) for r in rows} == set(SEEDS)
    return rows


def probability(ids, train, confirm, truth, level):
    corr = products(train, ids).T @ np.sign(train.real)
    ties = np.flatnonzero(abs(corr) == abs(corr).max())
    hit = reject = 0
    for k in ties:
        j = ids[k]
        f = products(confirm, j) * np.sign(corr[k])
        passed = swap(f*np.sign(confirm.real), f*np.sign(confirm.fake)) <= level
        reject += int(passed)
        hit += int(passed and tuple(TRIPLES[j]) == truth and corr[k] > 0)
    return hit/len(ties), reject/len(ties), len(ties)


def tie_check():
    with open('ties.csv', 'w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('seed case n prefix fallback full full05 ties'.split())
        for seed in SEEDS:
            s0, _, inside = draw(seed, 'inside')
            s1, _, outside = draw(seed, 'outside')
            assert np.array_equal(np.array(s0)+6, s1)
            for p, q in zip(inside, outside):
                assert np.array_equal(np.roll(p.X, 6, axis=1), q.X)
                assert np.array_equal(p.real, q.real) and np.array_equal(p.fake, q.fake)
            for n in (16, 256):
                for case, (train, conf, _), truth in [('inside', inside, s0), ('outside', outside, s1)]:
                    args = train.rows(n), conf, truth
                    first, accepted, _ = probability(PREFIX, *args, .025)
                    extra = probability(REST, *args, .025)[0]
                    all_ids = np.arange(len(TRIPLES))
                    full, _, ties = probability(all_ids, *args, .025)
                    full05 = probability(all_ids, *args, .05)[0]
                    if case == 'inside':
                        original = full, full05, ties
                    else:
                        assert (full, full05, ties) == original
                    out.writerow([seed, case, n, first, first + (1-accepted)*extra, full, full05, ties])


def witness():
    for m in (2, 4, 5):
        y = np.array(list(product([-.9, -1.1, .9, 1.1], repeat=m)))
        truth = np.prod(np.sign(y), axis=1)
        t = (m - y.sum(axis=1))/2
        score = 3 - 2*np.maximum(t+1, 0)
        for k in range(1, m):
            score += 4*(-1)**(k+1)*np.maximum(t-k, 0)
        assert np.all(truth * score >= 1 - .1*m - 1e-12)
        print('ReLU extremes', m, len(t), 'minimum margin', round(float(min(truth*score)), 6))


def summarize():
    neural = read('neural', 3200, ['seed','case','critic','updates'])
    probes = read('probes', 3200, ['seed','case','n','method'])
    ck = read('checkpoint', 320, ['seed','case'])
    ties = read('ties', 256, ['seed','case','n'])
    def avg(rows, k):
        return round(float(np.mean([float(r[k]) for r in rows])), 6)
    def count(rows, k):
        return sum(int(r[k]) for r in rows)
    def group(rows, *cols):
        by = defaultdict(list)
        for r in rows:
            by[tuple(r[c] for c in cols)].append(r)
        for key, g in by.items():
            assert [int(r['seed']) for r in g] == list(SEEDS)
            yield key, g
    print('case critic updates train_auc test_auc test_win n_at_057 n_nominated')
    auc = {}
    for key, rows in group(neural, 'case','critic','updates'):
        v = np.array([float(r['test_auc']) for r in rows])
        auc[key] = v
        print(*key, avg(rows,'train_auc') if key[2] else '-', avg(rows,'test_auc'),
              avg(rows,'test_win'), int(sum(v>=.57)), count(rows,'truth_nominated') if key[1]=='dynamic' else '-')
    print('case n method right wrong test_auc test_win mean_sq tail mean_max distinct')
    fall = {}
    for key, rows in group(probes, 'case','n','method'):
        assert count(rows,'right') + count(rows,'wrong') == count(rows,'accept')
        print(*key, count(rows,'right'), count(rows,'wrong'),
              *(avg(rows,k) for k in ['test_auc','test_win','mse','tail','max_error','distinct']))
        if key[1:] == ('256','fallback'):
            fall[key[0]] = rows
    print('case n average over ties, prefix fallback full full05 mean_ties')
    for key, rows in group(ties, 'case','n'):
        print(*key, *(avg(rows, k) for k in ['prefix','fallback','full','full05','ties']))
    print('case early_non_rejections early_non_rejections_then_correct early_non_rejections_then_late_reject prefix open abstain')
    for (case,), rows in group(ck,'case'):
        early = np.array([float(r['early_p'])>.025 for r in rows])
        correct = np.array([r['right']=='1' for r in fall[case]])
        late = np.array([float(r['late_p'])<=.025 for r in rows])
        for r, q in zip(rows, fall[case]):
            assert (r['route']=='abstain') == (q['accept']=='0')
        print(case, sum(early), sum(early & correct), sum(early & late),
              *(sum(r['route']==x for r in rows) for x in ['keep','open','abstain']))
    print('paired mean AUC difference and descriptive seed bootstrap, 10000 draws')
    idx = np.random.default_rng(27164).integers(0, 64, (10000, 64))
    def diff(label, x, y):
        delta = x-y
        print(label, *(round(float(a), 6) for a in (delta.mean(), *np.quantile(delta[idx].mean(axis=1), [.025,.975]))))
    diff('dynamic_in_minus_out', auc['inside','dynamic',''], auc['outside','dynamic',''])
    for c in CASES:
        for b in ['small','ensemble','masked']:
            diff(c+'_wide_minus_'+b, auc[c,'wide','80'], auc[c,b,'80'])
        diff(c+'_late_minus_early',auc[c,'wide','80'],auc[c,'wide','20'])


if __name__ == '__main__':
    witness()
    tie_check()
    summarize()
