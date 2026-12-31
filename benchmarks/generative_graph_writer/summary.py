import csv
from collections import defaultdict
import numpy as np
from pathlib import Path

rows = list(csv.DictReader(Path('transfer.csv').open()))
out = defaultdict(list)
for r in rows:
    for kind in [r['kind'],'all']:
        out[(r['suite'],kind,r['policy'],r['budget'])].append(r)
with open('summary.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('suite kind policy budget n tried_true exact rmse catastrophic changed'.split())
    for key,group in sorted(out.items()):
        trials=[int(r['tried']) for r in group if r['tried']!='']
        w.writerow([*key,len(group),sum(trials) if trials else '',
                    sum(int(r['exact']) for r in group),
                    *[round(float(np.mean([float(r[k]) for r in group])),6)
                      for k in ('rmse','catastrophic')],
                    sum(r['selected']!='-1' for r in group)])
