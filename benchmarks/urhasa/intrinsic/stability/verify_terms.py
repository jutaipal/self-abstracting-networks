import sys,json
from pathlib import Path
from mechanism import sources,data,trial
from san.hasa.urhasa.conditional import reserve,drift
from itertools import product
key,a,unit,digest=next(sources(Path(sys.argv[1])))
x,y,parts=data(a)
new=trial(x,y,parts,unit,17011,0)
new.update(digest=digest,unit=unit)
old=json.load(open('mechanisms/default_17011_0.json'))
for d in (old,new):
    d.pop('prep')
    for r in d['rows']:
        r.pop('fit_seconds')
        r.pop('audit_seconds')
assert json.dumps(old,sort_keys=True)==json.dumps(new,sort_keys=True)
n=0
for folder in ['mechanisms','bikes']:
    for p in Path(folder).glob('*.json'):
        d=json.load(open(p))
        assert sum(r['n'] for r in d['rows'])==192
        for r in d['rows']:
            for name,v in r['terms']:
                a,b,c,h=v
                assert reserve(v)==max(x+y for x,y in product([0,2*a,a+b,2*b],[0,2*c,c+h,2*h]))
                assert drift([(name,v)])==max(2*x+2*y-sum(v) for x,y in product([a,b],[c,h]))
                n+=1
print(n,'term records checked. Canonical AAA replay identical excluding clocks.')
