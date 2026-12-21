"""Select best epoch by validation MSE, preserve paired seed deltas."""
import json,csv,sys
from pathlib import Path
r=Path(sys.argv[1]);c=json.loads((r/'training_complete.json').read_text());rows=[]
for seed in c['seeds']:
    by={}
    for arm in c['arms']:
        e=[json.loads(l) for l in (r/f'seed_{seed}'/arm/'epochs.jsonl').read_text().splitlines()]
        best=min(e,key=lambda v:v['val_mse']);fin=e[-1];by[arm]=best['val_mse']
        steps=[v for v in e if v['epoch']>0];g=sum(v['active_grad_batches'] for v in steps)
        rows.append(dict(seed=seed,arm=arm,best_epoch=best['epoch'],best_mse=best['val_mse'],best_r2=best['val_r2'],last_mse=fin['val_mse'],hits=sum(v['hits'] for v in steps),active_grad_batches=g,mean_active_grad_ratio=sum(v['active_grad_batches']*v['mean_active_grad_ratio'] for v in steps)/max(1,g),mean_active_grad_cos=sum(v['active_grad_batches']*v['mean_active_grad_cos'] for v in steps)/max(1,g),seconds=sum(v['seconds'] for v in steps)))
    for row in rows:
        if row['seed']==seed:row['delta_mse_vs_task']=row['best_mse']-by['task']
with (r/'summary.tsv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
for row in rows:print(row)
