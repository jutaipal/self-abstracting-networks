"""Search sees only past screen quotes. No labels or future scores here."""
from san.hasa.urhasa.intrinsic import (X,Q,S,R,D,H,P,T,cat,VIEWS,encode,decode,price)
from san.hasa.urhasa.library_mdl import library_words,unpack_library

FAMILIES=((Q,),(S,),(R,),(D,),(H,),(P,T))
BASE=(0,1,2,4,8,16,32,63)
NAMES=dict(zip(BASE,VIEWS,strict=True))

def recipe(m):
    return cat(X,*(u for j,group in enumerate(FAMILIES) if (m>>j)&1 for u in group))

ROOT={m:recipe(m) for m in range(64)}
PRICE={m:price(root) for m,root in ROOT.items()}
assert all(ROOT[m]==VIEWS[name] for m,name in NAMES.items())
for m,t in ROOT.items():
    assert all(decode(s)==t for s in encode(t))
    assert all(unpack_library(s)==[t] for s in library_words([t]))

def name(m):
    return NAMES.get(m,f'joint{m:02}')

def probes(method,ask):
    """Slots 0 and 7 are paired between methods, even when the order differs."""
    raw=ask(0,0)
    if method=='restart':
        for i in range(1,8):ask(0,i)
        return
    if method=='portfolio':
        for i,m in enumerate(BASE[1:],1):ask(m,i)
        return
    assert method=='sieve'
    current=ask(63,7)
    seen={0,63}
    cap=min(1.05*raw['rmse'],1.01*current['rmse'])
    pending={1<<j for j in range(6)}
    for i in range(1,7):
        m=current['mask']
        bit=min(pending,key=lambda b:(PRICE[m^b],b))
        assert bit&m
        pending.remove(bit)
        child=m^bit
        if child in seen:
            assert child==0 and i==6
            child=min((k for k in ROOT if k.bit_count()==2 and k not in seen),
                      key=lambda k:(PRICE[k],k))
        nxt=ask(child,i)
        seen.add(child)
        if nxt['rmse']<=cap or (current['rmse']>cap and nxt['rmse']<current['rmse']):
            current=nxt
    assert len(seen)==8

def pick(rows,rule='mdl',bill='model'):
    """Indices relative to the prefix inspected. Row zero is always raw."""
    raw=rows[0]
    valid=[i for i,r in enumerate(rows) if r['rmse']<=1.05*raw['rmse']]
    def key(i):
        r=rows[i]
        return r[bill]+r['rice'],r['rmse'],name(r['mask']),r['slot']
    if rule=='small':
        j=next((i for i,r in enumerate(rows) if r['mask']==63),None)
        if j is None:return 0
        good=[i for i in valid if rows[i]['rmse']<=1.01*rows[j]['rmse']]
        if not good:return min(valid,key=lambda i:(rows[i]['rmse'],key(i)))
        return min(good,key=lambda i:(rows[i]['mask'].bit_count(),key(i)))
    assert rule=='mdl'
    return min(valid,key=key)

def plans(method,rows,daily):
    out={method:pick(rows)}
    if method=='sieve':
        out['small']=pick(rows,'small')
    if method=='portfolio':
        out['raw']=0
        for i,r in enumerate(rows):
            if r['mask']==63:out['full']=i
    if daily and method!='restart':
        out[method+'_loaded']=pick(rows,bill='loaded')
    return out
