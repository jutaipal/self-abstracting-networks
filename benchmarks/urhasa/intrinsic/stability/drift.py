"""Secondary diagnostic on frozen candidates. Do not retune thresholds."""
import json,sys
from pathlib import Path
from itertools import product
from statistics import median
from san.hasa.urhasa.conditional import drift
from mechanism_report import summary,pick
def replay(path):
    d=json.loads(path.read_text())
    for r in d['rows']:
        v=r['terms']
        r['drift']=drift(v)
        r['pooledDrift']=sum(abs(a-b+c-h) for _,(a,b,c,h) in v)
        r['modelDrift']=drift([('all',[sum(q[i] for _,q in v) for i in range(4)])])
        for _,(a,b,c,h) in v:
            assert abs(a-b)+abs(c-h)==max(2*(x+y)-a-b-c-h for x,y in product([a,b],[c,h]))
    for e in [.95,1.,1.05,1.2]:
        for k in ['drift','pooledDrift','modelDrift']:
            ids=[i for i,r in enumerate(d['rows']) if r['screen']<=e*d['rows'][0]['screen']]
            d['plans'][str(e)+'_'+k]=min(ids,key=lambda i:(d['rows'][i]['base']+d['rows'][i][k],
                                                      d['rows'][i]['screen'],i),default=None)
    return d
if __name__=='__main__':
    folder=Path(sys.argv[1])
    for shift in [0,1]:
        ds=[]
        for path in sorted(folder.glob(f'*_{shift}.json')):
            d=replay(path)
            ds.append(d)
            print(path.stem,[r['drift'] for r in d['rows']],[(r['view'],r['test'],r['accepted'])
                for k in ['native','drift'] for r in [pick(d,1.05,k)]])
        print('nonzero',sum(r['drift']>0 for d in ds for r in d['rows']))
        for e in [.95,1.,1.05,1.2]:
            for k in ['drift','pooledDrift','modelDrift']:
                print(shift,e,k,summary(ds,e,k))
