import csv
from collections import defaultdict
from statistics import mean, median

cases = defaultdict(list)
with open("raw.csv") as f:
    for r in csv.DictReader(f):
        k = (r.pop('family'), r.pop('solver'))
        cases[k].append({a:int(b) for a,b in r.items()})
print('family method built passed identical test-perfect conditional-test-accuracy mean-observations triple-median min-max')
for key, rows in cases.items():
    assert sorted(r['seed'] for r in rows) == list(range(284001,284065))
    built = [r for r in rows if r['constructed']]
    ts = [r['triples'] for r in rows]
    print(*key, len(built), sum(r['veto_pass'] for r in rows), sum(r['same_clusters'] for r in rows),
          sum(r['test_correct']==256 for r in rows),
          round(mean(r['test_correct'] for r in built)/256,5) if built else 'NA',
          round(mean(r['observations'] for r in rows),1),median(ts),min(ts),max(ts))
