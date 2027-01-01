"""Post-hoc completed-worker cutoff. Charge full bank preparation to views."""
import json
from pathlib import Path
from san.hasa.urhasa.stability import choose
for folder in ['exact','results']:
    for limit in [1.,1.5,2.]:
        sets=[]
        for f in sorted(Path(folder).glob('*_0.json')):
            d=json.loads(f.read_text())
            arms=[]
            for indices,used in [([0,*range(8,15)],0.),(range(8),d['prep'])]:
                pool=[]
                for i in indices:
                    r=d['rows'][i]
                    used+=r['seconds']
                    if used>limit:break
                    pool.append(r)
                arms.append(pool)
            sets.append((arms,1.05*d['rows'][0]['rmse']))
        for mode in ['native','mean','robust']:
            out=[]
            for (a,b),e in sets:
                x,y=choose(a,e,'native'),choose(b,e,mode)
                if x and y:out.append((y['test']>x['test'])-(y['test']<x['test']))
            print(folder,limit,mode,'W T L absent',out.count(-1),out.count(0),out.count(1),12-len(out))
