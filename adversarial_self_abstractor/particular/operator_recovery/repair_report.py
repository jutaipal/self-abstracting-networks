import csv
from statistics import mean
with open("repairs.csv") as f:
    data=list(csv.DictReader(f))
for k in range(3):
    rows=[r for r in data if int(r['regions'])==k]
    assert [int(r['seed']) for r in rows]==list(range(286001,286129))
    def total(key): return sum(int(r[key]) for r in rows)
    found=[r for r in rows if int(r["first"])]
    print('regions',k,'base fit',total('base_fit'),'witness',len(found),'accepted',total('passed'),'exact one-box',total('exact_region'))
    print('pre/post natural and trigger',*[round(total(c)/(256*len(rows)),5)
          for c in ['pre_natural','post_natural','pre_trigger','post_trigger']])
    print('mean base/search calls',total('base_calls')/128,total('search_calls')/128)
    if found:
        print('mean sweep/validation calls when triggered',*[round(mean(int(r[c]) for r in found),2) for c in ['sweep_calls','validation_calls']])
