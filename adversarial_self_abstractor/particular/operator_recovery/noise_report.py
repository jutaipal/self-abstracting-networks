import csv
from collections import defaultdict
from statistics import mean, median
d=defaultdict(list)
with open('noisy.csv') as f:
    for r in csv.DictReader(f):
        k = tuple(r.pop(key) for key in ['family','strategy','policy'])
        d[k].append({a:int(b) for a,b in r.items()})
print("family strategy policy | cost mean median | fast all | same clusters | exact-test | conditional test stress")
for k,rs in d.items():
    assert [r['seed'] for r in rs]==list(range(285001,285065))
    costs=[r['total'] for r in rs]
    a=[r for r in rs if r['accepted_by']]
    print(*k,round(mean(costs),1),median(costs),sum(r['accepted_by']==1 for r in rs),len(a),
          sum(r['clusters'] for r in a),sum(r['test_correct']==256 for r in a),
          *[round(mean(r[name] for r in a)/256,4) if a else '-' for name in ('test_correct','stress_correct')])
