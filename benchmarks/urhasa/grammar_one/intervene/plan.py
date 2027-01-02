"""Binary detection. No access to the instrument or test bank outputs."""
from functools import lru_cache
from itertools import combinations
import sys
import numpy as np
from exceptions.design import actions, read as earlier
from sharing.plan import verify
from fit import save
from .discover import OUT,read


def cover(masks,n):
    """Shortest fixed cover of the changes by distinguishable cases per setting."""
    full=(1<<n)-1
    paths={0:()}
    for i,m in enumerate(masks):
        for k,path in list(paths.items()):
            z=k|m
            if z not in paths or len(path)+1<len(paths[z]):
                paths[z]=path+(i,)
    return list(paths[full]) if full in paths else None


def choices(menu,n,words):
    # Canonical query for each distinct split. Full menu uses the cheapest
    # available program for a given difference mask.
    options={}
    for s,batch in enumerate(menu):
        for q,v in enumerate(batch):
            if v:
                item=(len(words[s]),s,q)
                options[v]=min(item,options.get(v,item))
    return [[s,q] for v,(k,s,q) in sorted(options.items())]


def certify(binary):
    @lru_cache(None)
    def call(n,labels):
        matrix=np.array([[(m>>i)&1 for m in labels] for i in range(n)]+[[0]*len(labels)])
        return verify(binary,list(range(len(labels))),
                      [dict(row=row.tolist(),label=int(i<n)) for i,row in enumerate(matrix)])
    return call


def design(y,codes,weights,effects,words,cert):
    # First row is the unchanged origin. Learn a truth table for each available
    # (program, sensor) from calibration alone.
    roots=[y]+[x for x in codes if (x^y).bit_count()==2]
    n=len(roots)-1
    if not n:
        return dict(roots=roots,depth=0,batch=[],order={'off':[],'on':[]})
    input_bits=((np.array(roots)[:,None]>>np.arange(20)&1)*2+
                (y>>np.arange(20)&1))
    response=effects[:,np.arange(20),input_bits].transpose(1,0,2)
    delta=response[1:]!=response[:1]
    masks=(delta.astype(int).transpose(1,2,0)@(1<<np.arange(n)))
    batches=np.bitwise_or.reduce(masks,axis=1).tolist()
    batch=cover(batches,n)
    if batch is None:
        return dict(roots=roots,depth=None,batch=None,indistinguishable=[
            x for i,x in enumerate(roots[1:]) if not delta[i].any()])
    tests=choices(masks.tolist(),n,words)
    splits=tuple(masks[s,q].item() for s,q in tests)
    proof=cert(n,splits)
    d=proof[0][0]
    assert d==proof[1][0]
    matrix=np.stack([response[:,s,q] for s,q in tests],axis=1)
    p=np.array([weights[x] for x in roots])
    result=actions(matrix,p/p.sum(),list(range(len(tests))),np.arange(n+1)>0,d)
    # Under this empirically checked structure every test can eliminate only
    # one hidden alternative, so the clean path orders all possible tests.
    assert sorted(splits)==[1<<i for i in range(n)]
    order={key:[tests[j] for j in r['paths'][0]] for key,r in result.items()}
    for key,r in result.items():
        assert all(path==r['paths'][0][:len(path)] for path in r['paths'])
    # Alternative menu if changes of setting (rather than readings) are costly.
    restricted=[row if j in batch else [0]*20 for j,row in enumerate(masks.tolist())]
    compact=choices(restricted,n,words)
    assert len(compact)==d
    return dict(roots=roots,depth=d,batch=batch,compact=compact,
                masks=batches,splits=splits,proof=proof,order=order,
                weighted={key:r['weighted'] for key,r in result.items()})


def run(binary):
    codes=earlier('model')['tables']
    weights=dict(zip(codes,earlier('deletions')['weights'],strict=True))
    info=read('search')
    programs=read('programs')
    cert=certify(binary)
    out={}
    with np.load(OUT/'effects.npz') as effects:
        for key in sorted(k for k in effects if k.endswith('_0')):
            panel=key[:-2]
            words=programs[key.split('_')[0]]['words']
            policy={}
            for y in codes:
                fold=int(y in info['devices'][key]['roots'])
                record=info['devices'][panel+'_'+str(fold)]
                plan=design(y,codes,weights,effects[panel+'_'+str(fold)],words,cert)
                assert not set(plan['roots'])&set(record['roots'])
                # Search-only plans know only their accepted witnesses.
                plan['fold']=fold
                plan['pairs']=[info['deltas'].index([j for j in range(20) if (x^y)>>j&1])
                               for x in plan['roots'][1:]]
                policy[y]=plan
            out[panel]=policy
            print(panel,'unsolved',sum(p['depth'] is None for p in policy.values()),
                  'max reads',max(p['depth'] or 0 for p in policy.values()),
                  'settings',max(len(p['batch'] or []) for p in policy.values()))
    save(OUT/'plans.json',out)


if __name__=='__main__':
    run(sys.argv[1])
