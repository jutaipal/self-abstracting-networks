"""Compare static-only runs with the same spring. Post hoc, same evaluation set."""
import numpy as np
import csv
from pathlib import Path
from model import Model,prepare
from evaluate_polish import write

d=np.load('confirm.npz')
x,bg=prepare(d['x'])
y=d['y'].astype(float)
m=Model()
rows=[]
for name in ['spring','spring_drag','static','static_high']:
    params=np.load(name+'_1729.npz')
    p=m.predict(x,bg,[params[k] for k in ('a','delta','fc')])
    loss=(p-y)**2
    if name=='spring':
        ref=loss
    delta=loss-ref
    h=1.96*delta.std(ddof=1)/np.sqrt(len(delta))
    path=Path(name+'_1729.tsv')
    if path.exists():
        with path.open() as f:
            fracs=[float(line.split()[6]) for line in f.readlines()[2:]]
    else:
        with open('validation.tsv') as f:
            fracs=[float(row['frozen_fraction']) for row in csv.DictReader(f,delimiter='\t')
                   if row['method']==name and row['seed']=='1729' and int(row['epoch'])>0]
    assert len(fracs)==8
    rows.append(dict(name=name,epoch=int(params['epoch']),frozen_fraction=np.mean(fracs),
                     mse=loss.mean(),delta=delta.mean(),low=delta.mean()-h,high=delta.mean()+h))
write('static.tsv',rows)
