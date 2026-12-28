import csv
import numpy as np

with open("raw.csv") as f:
    data = list(csv.DictReader(f))
for case in ("alias","free","null","perm"):
    rows = [r for r in data if r['case'] == case]
    def col(k):
        return np.array([float(r[k]) for r in rows])
    print(case,len(rows),'confirmed',int(col('accepted').sum()))
    if case not in ("alias","free"):
        continue
    print("joint / screened / retained",*[int(col(k).sum()) for k in ("joint","screen","retained")])
    for name in ("before","random","active"):
        err = col(name+"_excess")
        print(name,'correct',int(col(name+"_id").sum()),'rare excess',round(err.mean(),6),
              'natural excess',round(err.mean()/121,7))
    for k in ('_id','_excess'):
        d = col('active'+k) - col('random'+k)
        print(k,'paired difference / SE',round(d.mean(),6),round(d.std(ddof=1)/len(d)**.5,6),
              'positive / negative',int((d>0).sum()),int((d<0).sum()))
    print("confirmed but wrong",sum(int(r["accepted"]) and not int(r["retained"]) for r in rows))
