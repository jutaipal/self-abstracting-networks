"""Smallest direct witness against a ban on a shared group of all four operations."""
from itertools import combinations
import numpy as np
from fit import save
from sharing.simulator import scalar
from sharing.learn import response_table,decode
from .checkpoints import read
from .transfer import fresh
from .plan import OUT


def run():
    model=read('derived')['off']['model']
    x=np.array([w['row'] for w in model['worlds']])
    linked=np.array([len(set(w['group']))==1 for w in model['worlds']])
    options=[]
    for k in range(1,x.shape[1]+1):
        valid=[]
        for cols in combinations(range(x.shape[1]),k):
            r=x[:,cols]
            if not (r[linked,None]==r[None,~linked]).all(-1).any():
                valid.append(cols)
        options.append(len(valid))
        if valid:
            break
    assert options==[0,0,0,64]
    # The two positive rows are complements, hence a separating set for
    # either outcome separates both. No shorter adaptive positive path exists.
    assert np.all(x[linked].sum(0)==1)
    assert set(map(tuple,x))==set(map(tuple,1-x))
    ids=list(valid[0])
    pos=set(map(tuple,x[linked][:,ids].tolist()))
    setup=[model['actions'][j] for j in ids]
    tests=read('four_fit')
    reader=response_table()
    ledger=[]
    for s,abc in fresh():
        for w,expected in zip(model['worlds'],linked,strict=True):
            raw=[]
            bits=[]
            for j,i in setup:
                test=tests[str(s)]['tests']['u'+str(j)]
                value=scalar(abc,test,w['group'],w['state'],i)
                raw.append(int(value))
                bits.append(int(decode(test,value,reader)))
            result=tuple(bits) in pos
            assert result==expected
            ledger.append(dict(seed=s,case=w['id'],observations=raw,bits=bits,all_linked=result))
    print(options,setup,len(ledger),sum(r['all_linked'] for r in ledger))
    save(OUT/'witness.json',dict(counts=options,actions=setup,positive=sorted(pos),ledger=ledger))


if __name__=='__main__':
    run()
