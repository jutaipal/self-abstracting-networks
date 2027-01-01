"""Conditional prefix codes over identical finite Boolean functions."""
import json,sys
from itertools import product
from collections import Counter
from pathlib import Path

def gamma(n):
    return 2*n.bit_length()-1

def compare(d,targets):
    N=1<<d
    universe=(1<<N)-1
    def mask(pred):
        return sum(1<<x for x in range(N) if pred(x))
    cubes=[mask(lambda x: x&m==v) for m in range(N) for v in range(N) if v&m==v]
    balls=[mask(lambda x: (x^c).bit_count()<=r) for c in range(N) for r in range(d+1)]
    mon=[mask(lambda x:x&m==m) for m in range(N)]
    def cover(t,pool):
        # Every singleton is present. Restrict to subsets, then greedily cover.
        valid=[x for x in pool if x&~t==0]
        rem=t
        chosen=[]
        while rem:
            k=max(valid,key=lambda x:(x&rem).bit_count())
            assert k&rem
            chosen.append(pool.index(k))
            rem &= ~k
        check=0
        for i in chosen: check|=pool[i]
        assert check==t
        return chosen
    out={}
    for t,parents in targets.items():
        # Three-bit language header reserved for eight alternatives, including direct
        # radius one, direct full, recursion, algebra, sets and geometry.
        codes={'literal':3+N}
        if d==5:
            if all(((t>>x)^(t>>(x^b)))&1==0 for b in (1,16) for x in range(N)):
                codes['local']=3+8
            codes['iterate']=3+gamma(1)+8
        witness={}
        for name,pool in [('sets',cubes),('geometry',balls),('algebra',mon)]:
            choices=[]
            for inv in (0,1):
                y=t^(universe if inv else 0)
                if name=='algebra':
                    ids=[]
                    # Monomials indexed by subset. Evaluation matrix is unit triangular.
                    for i,m in enumerate(mon):
                        if (y>>i)&1:
                            ids.append(i)
                            y^=m
                    assert y==0
                else: ids=cover(y,pool)
                choices.append((3+1+gamma(1+len(ids))+len(ids)*(len(pool)-1).bit_length(),inv,ids))
            n,inv,ids=min(choices)
            codes[name]=n
            witness[name]=[inv,ids]
        out[t]=dict(bits=codes,witness=witness)
    return out

if __name__=='__main__':
    rows={}
    for d,targets in [(3,dict.fromkeys(range(256))),(5,{int(k):v for k,v in
            json.load(open(sys.argv[1]))['preimages'].items()})]:
        rows[d]=compare(d,targets)
        tests=[r['bits'] for r in rows[d].values()]
        for k in tests[0]:
            print(d,k,'strictly beats best direct',sum(b.get(k,999)<min(b['literal'],b.get('local',999)) for b in tests),
                  'tied or best',sum(b.get(k,999)==min(b.values()) for b in tests))
        print(d,'math beats direct',sum(min(b[k] for k in ('algebra','sets','geometry'))<
               min(b['literal'],b.get('local',999)) for b in tests))
        print(d,'math beats recursion',sum(min(b[k] for k in ('algebra','sets','geometry'))<
               b.get('iterate',0) for b in tests))
    Path(sys.argv[2]).write_text(json.dumps(rows,separators=(',',':'))+'\n')
