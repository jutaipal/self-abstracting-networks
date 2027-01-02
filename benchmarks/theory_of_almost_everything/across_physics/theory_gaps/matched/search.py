"""Exact batch and worst-case tree extensions of the one/two-probe writer."""
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import json
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine

OUT=Path("results")
SEEDS=(862013,862041)


def save(name,data):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")


def worlds(key):
    l,u,h,r=8,15,2,0
    if key=="calibrated": l=12;u=12
    if key=="touch": h=4;r=1
    if key=="noisy": h=6;r=1
    if key=="narrow": u=9;h=4;r=1
    rows=[]
    for b,c in product(range(l,u+1),(0,1)):
        for fee in ((0,2) if key in ("fee","bypass","unmatched") else (0,)):
            ready,fresh=b,b-fee-h*c
            if key=="hidden": fresh=b
            if key=="padded": ready=fresh=b-h
            if key=="drift":
                for second in range(l,u+1):
                    rows.append((c,[ready,second-h*c]))
                continue
            arms=[ready,fresh]
            if key=="bypass":
                arms.append(b-fee)
            if key=="unmatched":
                arms.append(b)
            rows.append((c,arms))
    return rows,r


def synthesis(rows,r):
    values=np.array([v for _,v in rows],dtype=int)
    arms=["ready","fresh","bypass"]
    def read(q):
        if q is None: return None
        a,k=q
        col=values[:,arms.index(a)]
        return (col-r>=k).astype(int),(col+r>=k).astype(int)
    # Only universally constant observations are omitted.
    actions={(a,k):(lambda s,a=a,k=k:(a,k)) for a in arms[:values.shape[1]]
             for k in range(1,int(values.max())+r+1)}
    return Engine.probes(None,actions,{"complete":read},depth=1)


def mask(flags):
    return sum(1<<i for i,t in enumerate(flags) if t)


def solve(rows,r):
    labels=[c for c,_ in rows]
    probes=synthesis(rows,r)
    native=Engine.design(labels,probes,radius=0)
    keys=[p.word[0] for p in probes]
    n=len(rows)
    start=(1<<n)-1
    groups=[mask(v==c for v in labels) for c in (0,1)]
    # A row may survive both answers. A decision must work in both branches.
    replies=[(mask(p.low==0),mask(p.high==1)) for p in probes]
    pairs=[(i,j) for i,j in combinations(range(n),2) if labels[i]!=labels[j]]
    def covers(i,j,q):
        a,b=replies[q]
        return not any((u>>i)&1 and (u>>j)&1 for u in (a,b))
    options=[tuple(q for q in range(len(keys)) if covers(i,j,q)) for i,j in pairs]
    hit=[mask(q in s for s in options) for q in range(len(keys))]
    need=(1<<len(pairs))-1
    out=dict(rows=rows,radius=r,native_up_to_two=[keys[i] for i in native.indices],
             probes=len(probes))
    if () in options:
        i,j=pairs[options.index(())]
        f=[int(max(p.low[i],p.low[j])) for p in probes]
        assert set(Engine.compatible(labels,probes,f,radius=0))=={0,1}
        return dict(out,alias=[i,j],fixed=None,tree=None,depth=None)
    order=sorted(range(len(pairs)),key=lambda j:len(options[j]))
    @lru_cache(None)
    def batch(todo):
        if not todo: return ()
        # Any cover must take some query hitting this pair. All choices
        # stay available, and every step strictly shrinks the unmet set.
        j=next(i for i in order if todo>>i&1)
        return min(((k,)+batch(todo & ~hit[k]) for k in options[j]),key=lambda z:(len(z),z))
    fixed=batch(need)
    assert (len(fixed)<=2)==bool(native.indices)
    if native.indices: assert len(native.indices)==len(fixed)
    assert len(set(fixed))==len(fixed)
    @lru_cache(None)
    def tree(s):
        for c,g in enumerate(groups):
            if not (s&~g): return (0,c)
        ans=None
        for j,(a,b) in enumerate(replies):
            lo,hi=s&a,s&b
            if lo==s or hi==s: continue
            d0,t0=tree(lo)
            d1,t1=tree(hi)
            d=1+max(d0,d1)
            if ans is None or d<ans[0]:
                ans=(d,[keys[j],t0,t1])
        assert ans is not None
        return ans
    d,t=tree(start)
    def check(s,node):
        if isinstance(node,int):
            assert s and (s&~groups[node])==0
            return
        k,left,right=node
        a,b=replies[keys.index(k)]
        check(s&a,left)
        check(s&b,right)
    check(start,t)
    return dict(out,alias=None,fixed=[keys[i] for i in fixed],depth=d,tree=t)


def independent():
    # Raw functions on (baseline,cost) rows. No writer, DP or supplied
    # witness order. Exhaust every smaller fixed batch and tree depth.
    items=list(product(range(8,16),(0,1)))
    cols=list(dict.fromkeys(tuple(b-2*c*a>=k for b,c in items)
              for a in (0,1) for k in range(1,17)))
    cols=[q for q in cols if len(set(q))>1]
    def solves(batch):
        found={}
        for i,(_,c) in enumerate(items):
            row=tuple(q[i] for q in batch)
            if found.setdefault(row,c)!=c: return False
        return True
    counts=[]
    for n in range(8):
        counts.append(sum(solves(qs) for qs in combinations(cols,n)))
    def can(ix,d):
        if len({items[j][1] for j in ix})<=1: return True
        if not d: return False
        return any(all(can([j for j in ix if q[j]==v],d-1) for v in [False,True]) for q in cols)
    depths=[can(list(range(len(items))),d) for d in range(4)]
    assert not any(counts[:-1]) and counts[-1]>0 and depths==[False,False,False,True]
    return dict(batch_counts=counts,depth_works=depths)


def main():
    assert __debug__
    ans={}
    for key in ("calibrated","main","touch","noisy","narrow","hidden","padded","drift",
                "fee","bypass","unmatched"):
        t=solve(*worlds(key))
        print(key,len(t["fixed"]) if t["fixed"] else None,t["depth"])
        ans[key]=t
    assert len(ans["main"]["fixed"])==7 and ans["main"]["depth"]==3
    # Verify the complete-menu boundary against finite interval enumeration.
    checks=0
    for width,r,h in product(range(8),range(3),range(8)):
        overlap=any(abs(b-v)<=2*r and abs(b-h-v)<=2*r
                    for b,v in product(range(width+1),repeat=2))
        assert overlap==(h<=4*r and h<=width+2*r)
        checks+=1
    save("search.json",ans)
    save("audit.json",dict(independent(),boundary_checks=checks))


if __name__=="__main__":
    main()
