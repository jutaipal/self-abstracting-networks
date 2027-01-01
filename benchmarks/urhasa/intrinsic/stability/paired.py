"""Secondary sensitivity. Add a premium alone to the native view screen."""
from report import compare
import json,sys
from pathlib import Path
from itertools import product
for folder in map(Path,sys.argv[1:]):
    data=[json.load(open(p)) for p in sorted(folder.glob('*.json'))]
    for d in data:
        rows=d['rows']
        for i,r in enumerate(rows[:8]):
            base=rows[0 if i==0 else i+7]
            delta=[a-b for a,b in zip(r['bits'],base['bits'])]
            r['relative']=4*max(delta)-sum(delta)
            assert r['relative']==max(sum(t) for t in product(delta,repeat=4))-sum(delta)
        for k in ['relative','premium']:
            feasible=[i for i in range(8) if rows[i]['rmse']<=1.05*rows[0]['rmse']]
            def score(i):
                r=rows[i]
                return r['residual']+r['native']+r[k],r['rmse'],r['seed']
            d['plans']['1.05_'+k]=min(feasible,key=score)
    for k in ['relative','premium']:
        print(folder,k,'vs native views',compare([d for d,p in zip(data,sorted(folder.glob('*.json')))
              if p.stem.endswith('_0')],k,'views_native',1.05))
