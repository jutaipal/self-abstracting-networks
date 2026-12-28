import csv
from statistics import mean
with open("closure.csv") as f:
    data=list(csv.DictReader(f))
print('family method built witness approved exact avg_cost natural stress')
for k in ('none','one','adjacent','separated'):
    for p in ('first','retain'):
        rows=[r for r in data if r['family']==k and r['policy']==p]
        assert [int(r['seed']) for r in rows]==list(range(287001,287129))
        print(k,p,*[sum(int(r[c])>0 for r in rows) for c in ['base_fit','first','passed','exact']],
              round(mean(int(r['total']) for r in rows),2),
              *[round(mean(int(r[c]) for r in rows)/256,4) for c in ('test_correct','stress_correct')])
