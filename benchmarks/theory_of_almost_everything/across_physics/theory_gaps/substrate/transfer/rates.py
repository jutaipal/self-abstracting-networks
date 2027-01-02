"""Exact finite searches over fixed predictors and componentwise prefixes."""
import struct
import numpy as np
import experiment as ex
import language as L


def decoded(x,b):
    width=L.SIZE>>b
    return ((x+L.ZERO)//width)*width+width//2-L.ZERO


def empirical(q,y):
    return [int(np.max(abs(decoded(q,b)-y))) for b in range(14)]


def envelope(r):
    return [r+((L.SIZE>>b)//2) for b in range(14)]


def cheapest(curve,e):
    # Prefix error on a finite record need not decrease monotonically.
    return next((b for b,v in enumerate(curve) if v<=e),None)


def contract(r,e):
    b=cheapest(envelope(r),e)
    if b is None:
        assert r>e
        return None
    width=L.SIZE>>b
    gap=2*(e-r)+1
    # Check the hypotheses of Transfer.minimum for every cheaper width.
    assert width*(1<<b)==L.SIZE and r+width//2<=e and 2*e<gap+2*r
    assert all((1<<a)*gap<L.SIZE for a in range(b))
    return b


def packet(model,widths):
    op=model['op']
    w=[v for i,v in enumerate(model['w']) if op>2 and (op-2)&(1<<i)]
    blob=struct.pack('>BHBBB'+'h'*len(w),op,model['r'],*(a*16+b for a,b in widths),*w)
    k,r,levels,c=L.unpack(blob)
    assert k==op and r==model['r'] and levels==widths
    assert [c.get(i,0) for i in range(6)]==model['w']
    return blob


def schedule(model,policy,levels=L.TOL):
    if policy=='empirical':
        levels=[(cheapest(model['observed'][0],e),cheapest(model['observed'][1],e)) for e in levels]
    else:
        assert policy in ('robust','zero')
        r=model['r'] if policy=='robust' else 0
        levels=[(contract(r,e),contract(0,e)) for e in levels]
    if any(a is None or b is None for a,b in levels):
        return None
    assert all(a>=b>=c for a,b,c in zip(*levels))
    return levels


def observed(models,x,y):
    now=x[:,:,0]
    here=empirical(now,now) if np.all((-L.ZERO<=now)&(now<L.ZERO)) else [10**9]*14
    return [dict(m,observed=[empirical(ex.predictions(x,m['op'],m['w']),y),here]) for m in models]


def price(m,widths,uses):
    blob=packet(m,widths)
    overhead,_=ex.source_bits()
    rates=[sum(pair) for pair in widths]
    total=overhead+len(blob)*8+uses*sum(rates)
    return dict(op=m['op'],r=m['r'],rates=rates,packet=blob.hex(),model_bits=len(blob)*8,
                uses=uses,bits=total)


def optimum(models,policy,uses=94):
    choices=[]
    for m in models:
        w=schedule(m,policy)
        if w is not None:
            p=price(m,w,uses)
            choices.append(((p['bits'],m['sse'],p['packet']),p))
    return min(choices)[1] if choices else None


def fixed(m,policy='zero',uses=94):
    w=schedule(m,policy)
    return None if w is None else price(m,w,uses)
