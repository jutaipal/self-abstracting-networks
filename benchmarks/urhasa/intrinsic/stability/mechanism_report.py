from pathlib import Path
import json,sys
from statistics import median
from collections import Counter
from itertools import product
def pick(d,e,k):
    i=d['plans'][str(e)+'_'+k]
    return None if i is None else d['rows'][i]
def summary(ds,e,k):
    c=Counter()
    for d in ds:
        a,b=pick(d,e,k),pick(d,e,'native')
        if a is None:
            c['missing']+=1
            continue
        c['W' if a['test']<b['test'] else 'L' if a['test']>b['test'] else 'T']+=1
        c['switch']+=a is not b
        c['accepted']+=a['accepted']
        c['under_e']+=a['test']<=e*d['rows'][0]['screen']
        c['beats_last']+=a['test']<d['persistence']
        c['large']+=a['cat']
    return dict(c)
def main(folder):
    sets=[json.loads(p.read_text())|{'key':p.stem} for p in sorted(folder.glob('*.json'))]
    assert len(sets)==16
    real=[d for d in sets if d['key'].endswith('_0')]
    null=[d for d in sets if d['key'].endswith('_1')]
    for d in sets:
        assert sum(r['n'] for r in d['rows'])==192
        for r in d['rows']:
            tot=0
            for name,(a,b,c,h) in r['terms']:
                tot+=max(u+v for u,v in product([0,2*a,a+b,2*b],[0,2*c,c+h,2*h]))
            assert tot==r['conditional'] and tot>=r['pooled']
    for d in real:
        print(d['key'],round(d['persistence'],5),[(k,r['view'],round(r['test'],6),r['accepted']) for k in
            ['native','conditional'] for r in [pick(d,1.05,k)]])
    for e in [.95,1.,1.05,1.2]:
        for k in ['native','conditional','average','context','pooled','rotated']:
            print(e,k,summary(real,e,k))
    for k in ['native','conditional']:
        print('null',k,summary(null,1.05,k))
    terms=[v for d in real for r in d['rows'] for _,v in r['terms']]
    print('terms',len(terms),'opposite signs',sum((a+b)*(c+h)<0 for a,b,c,h in terms))
    for k in ['fit_seconds','audit_seconds']:
        print(k,median(sum(r[k] for r in d['rows']) for d in real))
    for k in ['native','conditional']:
        rs=[pick(d,1.05,k) for d in real]
        print(k,'median q99 / persistence',median(r['q99']/d['persistence'] for r,d in zip(rs,real)),
              'mean coverage',sum(r['coverage'] for r in rs)/len(rs))
if __name__=='__main__':main(Path(sys.argv[1]))
