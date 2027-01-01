"""Charge optional semantic implementations. Shared field reader and Python excluded."""
import inspect
import decoders
from portfolio import names,cache,parents,banks,orbit,random,cost
ops=[getattr(decoders,k) for k in names]
fees=[8*len(inspect.getsource(f).encode()) for f in ops]
print('source bits',dict(zip(names,fees)))
for t,r in cache.items():
    for f in ops:
        if f==decoders.iterate:
            if t not in parents:continue
            args=(2,parents[t][0])
        else:args=r['witness'][f.__name__]
        assert sum(f(x,*args)<<x for x in range(32))==t
def price(ts,m):
    return cost(ts,m,0)+sum(v for i,v in enumerate(fees) if m>>i&1)
def choose(ts,pool):
    return min(pool,key=lambda m:(price(ts,m),m.bit_count(),m))
out=[]
for seed in range(8039,8060):
    ts=set().union(*banks.values())
    groups=sorted(set(map(orbit,ts)))
    random.Random(seed).shuffle(groups)
    g=set(groups[:len(groups)//2])
    train=[t for t in sorted(ts) if orbit(t) in g]
    test=sorted(ts-set(train))
    a=choose(train,range(16))
    b=choose(train,[0,1,2,4,8])
    row=[seed,len(test),a,price(test,a),b,price(test,b),price(test,0),price(test,15),
         *[price(test,m) for m in range(16)]]
    print(*row)
    out.append(row)
print('wins ties losses',*[sum((r[3]>r[5])-(r[3]<r[5])==v for r in out) for v in (-1,0,1)])
