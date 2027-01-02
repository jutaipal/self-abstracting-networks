"""Prospective recorder and provenance falsification, separate from pulse design."""
from collections import Counter
import numpy as np
from fit import save
from .identify import OUT,read,boolean_program
from .instrument import decode,pack


def record(codes,taps,op):
    def one(x):
        v=x>>taps[0]&1
        for q in taps[1:]:
            v=op(v,x>>q&1)
        return v
    return np.array([one(int(x)) for x in codes])


def confusion(changed,flag):
    return dict(hits=int(flag[changed].sum()),misses=int((~flag[changed]).sum()),
                false=int(flag[~changed].sum()),true_clean=int((~flag[~changed]).sum()))


def run():
    h=read('history')
    f=h['functions'][0]
    program,fold=boolean_program([f>>i&1 for i in range(4)])
    assert program==h['reducer']
    results={}
    with np.load(OUT/'integers.npz') as t:
        codes=t['codes']
        for s,r in read('fits').items():
            if s=='88101':
                continue
            # A compact bit is written for every clean device before
            # generating pairs. Both communication endpoints use the same code.
            bits=decode(r,t[s+'_raw'])
            observed=pack(bits)
            saved=record(observed,h['taps'],fold)
            assert set(saved)=={0,1}
            for k in ('challenges','stress'):
                x,y=t[k].T
                before,after=(np.searchsorted(codes,z) for z in (x,y))
                changed=x!=y
                recomputed=record(observed[after],h['taps'],fold)
                flag=saved[before]!=recomputed
                current_only=saved[after]!=recomputed
                reports=dict(paired=confusion(changed,flag),
                             current=confusion(changed,current_only),bit=saved.tolist(),
                             triggered=np.flatnonzero(flag).tolist())
                if k in results:
                    assert reports==results[k]
                else:
                    results[k]=reports
        # Permute entire pre-event records within their baseline patterns.
        # One matched reassignment is shared by all tests of a common origin.
        rng=np.random.default_rng(88171)
        strata=((codes[:,None]>>(5*np.arange(4)))&1)@(1<<np.arange(4))
        order=np.tile(np.arange(len(codes)),(999,1))
        for g in np.unique(strata):
            ids=np.flatnonzero(strata==g)
            order[:,ids]=ids[np.argsort(rng.random((len(order),len(ids))),axis=1)]
        x,y=t['challenges'].T
        before,after=(np.searchsorted(codes,z) for z in (x,y))
        changed=x!=y
        flags=saved[order[:,before]]!=saved[after]
        tp=flags[:,changed].sum(1)
        fp=flags[:,~changed].sum(1)
        results['null']=dict(tp=tp.tolist(),fp=fp.tolist(),mean_tp=float(tp.mean()),
                         mean_fp=float(fp.mean()),p=(1+int(((tp==changed.sum())&(fp==0)).sum()))/1000)
    save(OUT/'record.json',results)
    print('record',results['challenges']['paired'],results['stress']['paired'],
          {k:v for k,v in results['null'].items() if type(v) is not list})


if __name__=='__main__':
    run()
