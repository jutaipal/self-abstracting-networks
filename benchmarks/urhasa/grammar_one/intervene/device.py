"""Instrument and data generator. Only transitions, integer readings and fits leave here."""
import json
import numpy as np
from fit import save
from exceptions.numerical import constant
from evaluate import tup
from sharing.check_blind import hidden
from sharing.simulator import scalar
from .freeze import OUT

SEEDS=range(87201,87205)
MODES=('load','aux','locked')


def read(name):
    return json.loads((OUT/(name+'.json')).read_text())


def ground():
    # Independent enumeration in the physical simulator, no fitted catalogue.
    out={}
    for g,s in hidden(4):
        x=sum((s[g[i]]^int(k>0 and g[i]==g[k-1]))<<(5*i+k)
              for i in range(4) for k in range(5))
        assert x not in out
        out[x]=(g,s)
    return out


def instrument(seed):
    rng=np.random.default_rng(seed)
    ids=rng.permutation(32)
    layout=rng.permutation(4).tolist()+[4]
    switches=rng.permutation(3)
    table=np.empty((3,32),int)
    for k in range(32):
        after=[(k>>1)|((k&1)<<4),((k<<1)&31)|(k>>4),k^7]
        table[switches,ids[k]]=ids[after]
    visible=dict(home=int(ids[0]),transitions=table.tolist())
    return visible,ids.tolist(),layout


def press(state,a):
    # A second implementation for deployment, using explicit register positions.
    r=list(state)
    if a==0:
        return r[1:]+r[:1]
    if a==1:
        return r[-1:]+r[:-1]
    assert a==2
    return [v^(j<3) for j,v in enumerate(r)]


def execute(seed,word):
    rng=np.random.default_rng(seed)
    ids=rng.permutation(32)
    layout=list(rng.permutation(4))+[4]
    wiring=list(rng.permutation(3))
    r=[0]*5
    for a in word:
        r=press(r,wiring.index(a))
    return int(ids[sum(x<<i for i,x in enumerate(r))]),[r[i] for i in layout]


def response(regime,flags,q,ordinary,apparent):
    i,j=divmod(q,5)
    if flags[i] or (j and flags[j-1]):
        return 0
    if regime=='load' and any(flags[:4]):
        return ordinary
    if regime=='aux' and flags[4] and not any(flags[:4]):
        return ordinary
    assert regime in MODES
    return apparent


def scale(seed,record):
    abc=np.array(record['abc'])
    rng=np.random.default_rng([seed,55])
    values=[]
    for q in range(20):
        t=record['fit']['tests']['u'+str(q//5)]
        term=tup(t['term'])
        f=int(rng.integers(3))
        v=[constant(abc,term[f],t['input']) if f else 0,constant(abc,term,t['input'])]
        # Cross-check the arithmetic at both settings against the simulator.
        for b in (0,1):
            assert v[b]==scalar(abc,t,(0,1,2,3),(b,)*4,None,f)
        values.append(v)
    return np.array(values,dtype=np.int64)


def calibration():
    # Two independent folds. Only anonymous clean or visibly inconsistent episodes.
    codes=sorted(ground())
    isolated=[x for x in codes if all((x^y).bit_count()!=2 for y in codes)]
    pairs=[[x,x^((1<<20)-1)] for x in isolated if x<1<<19][:2]
    fit=read('fits')['87101']
    value=scale(87101,fit)
    rng=np.random.default_rng(87111)
    arrays={}
    for f,pair in enumerate(pairs):
        rows=[(x,x^z) for x in pair for z in [0,*[1<<q for q in range(20)]]]
        rng.shuffle(rows)
        # Save all home responses. Follow-up array is a cache, charged on lookup.
        plain,shown=(np.array(v)[:,None]>>np.arange(20)&1 for v in zip(*rows))
        arrays['home'+str(f)]=value[np.arange(20),shown]
        for seed in SEEDS:
            metadata,ids,layout=instrument(seed)
            for reg,mode in enumerate(MODES):
                key=f'{seed}_{reg}_{f}'
                # Only calibration. No target two-error observation exists here.
                bits=np.empty((32,len(rows),20),np.int8)
                for k,token in enumerate(ids):
                    flags=[k>>p&1 for p in layout]
                    for q in range(20):
                        bits[token,:,q]=response(mode,flags,q,plain[:,q],shown[:,q])
                arrays[key]=value[np.arange(20),bits]
                assert np.array_equal(arrays[key][metadata['home']],arrays['home'+str(f)])
    np.savez_compressed(OUT/'calibration.npz',**arrays)
    save(OUT/'interfaces.json',{str(s):instrument(s)[0] for s in SEEDS})
    print('calibration',pairs,len(arrays),flush=True)


if __name__=='__main__':
    calibration()
