"""Within the fixed budget. View and restart position are confounded here."""
import json
from pathlib import Path
rows=[json.loads(p.read_text()) for p in sorted(Path('trial').glob('*_0.json'))]
for i in range(1,8):
    view=[d['rows'][i] for d in rows]
    baseline=[d['rows'][7+i] for d in rows]
    assert all(a['seed']==b['seed'] for a,b in zip(view,baseline))
    print(view[0]['id'],'matched raw test win/tie/loss',
        [sum((a['test']>b['test'])-(a['test']<b['test'])==k for a,b in zip(view,baseline))
         for k in (-1,0,1)],'passes',[a['accepted'] for a in view].count(True),
         'control passes',sum(b['accepted'] for b in baseline))
for d in rows:
    for k in ['1.05_raw','1.05_intrinsic']:
        r=d['rows'][d['plans'][k]]
        print(k,r['seed'],r['id'],'RMSE test / screen limit',r['test']/(d['rows'][0]['rmse']*1.05))
