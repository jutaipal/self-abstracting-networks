"""SC discovery and family deletion with frozen weights. All charges are in LOAD_PROTOCOL."""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from san.hasa.urhasa.intrinsic import Layer1,encode,decode
from san.hasa.urhasa.compiled_layer import columns
from paired_search import ROOT,PRICE,FAMILIES
from sieve_wave import fit_sc

def nodes(t):
    return {t}.union(*(nodes(q) for q in t[1:]))

NODES=[len(nodes(ROOT[m])) for m in range(64)]
WORK=[3+NODES[m]+(1<<m.bit_count()) for m in range(64)]

def sse(y,p):
    delta=np.rint(y*1000).astype('int64')-np.rint(p*1000).astype('int64')
    assert np.max(np.abs(delta))<100000000 and len(delta)<900
    return int(delta@delta)

def rice(y,p):
    q=np.rint(y*10).astype('int64')-np.rint(p*10).astype('int64')
    u=np.where(q>=0,2*q,-2*q-1)
    return min(int(4+len(y)*(k+1)+(u>>k).sum()) for k in range(16))

def apply(z,intercept,terms):
    result=np.full(len(z),intercept,float)
    for op,idx,w,t in terms:
        a=z[:,idx[0]]
        if op=='hill2':a=a*a/(1+a*a)
        elif op=='pair_prod':a=a*z[:,idx[1]]
        elif op=='gate':a=a*(z[:,idx[1]]>t)
        else:assert op in ('lin','dormant')
        result+=w*a
    return result

@dataclass
class Form:
    source:int
    keep:int
    bits:int
    sse:int
    run:int
    program:int
    code:str
    exact:bool

    def line(self):
        return f'{self.keep},{self.bits},{self.sse},{self.run}'

    def record(self,job):
        return dict(job=job,source=self.source,keep=self.keep,bits=self.bits,sse=self.sse,
                     run=self.run,program=self.program,exact=int(self.exact),
                     sha=sha256(self.code.encode()).hexdigest())

def replay(bank,f):
    # Reconstruct using only the executable recipe and frozen term payload.
    recipe,bias,terms=json.loads(f.code)
    t=decode(recipe)
    assert t==ROOT[f.keep]
    return apply(bank.evaluate(t),bias,terms)

def discover(bank,j,m):
    assert j.part.max()==1
    z=bank.evaluate(ROOT[m])
    tr=j.part==0
    sc=j.part==1
    pred,model=fit_sc(z,tr,j.y[tr],j.day//7,j.seed)
    ports=columns(ROOT[m],bank)
    owner={t:1<<k for k,g in enumerate(FAMILIES) for t in g}
    terms=model['terms']
    use=[sum({owner.get(ports[i][0],0) for i in ids}) for op,ids,w,t in terms]
    results=[]
    seen=set()
    sub=m
    while True:
        # No unseen family can enter. Each submask is billed even when equivalent.
        take=tuple(i for i,a in enumerate(use) if a&sub==a)
        if take not in seen:
            seen.add(take)
            live=0
            for i in take:live|=use[i]
            assert live&sub==live
            smaller=columns(ROOT[live],bank)
            reduced=[]
            size=72
            for i in take:
                op,ids,w,t=terms[i]
                new=[smaller.index(ports[h]) for h in ids]
                reduced.append([op,new,w,t])
                size+=3+8*len(new)+64+64*int(t is not None)
            word=min(encode(ROOT[live]),key=len)
            assert len(word)==PRICE[live] and decode(word)==ROOT[live]
            val=apply(bank.evaluate(ROOT[live]),model['intercept'],reduced)
            exact=len(take)==len(terms)
            if exact:
                np.testing.assert_allclose(val,pred,rtol=1e-11,atol=1e-10)
                assert size==model['bits']
            length=size+len(word)
            code=json.dumps([word,model['intercept'],reduced],separators=(',',':'),allow_nan=False)
            r=Form(m,live,length+rice(j.y[sc],val[sc]),sse(j.y[sc],val[sc]),
                   1+NODES[live]+len(take),length,code,exact)
            assert r.bits<1000000 and r.run<128
            results.append(r)
        if sub==0:break
        sub=(sub-1)&m
    assert results[0].exact
    return results
