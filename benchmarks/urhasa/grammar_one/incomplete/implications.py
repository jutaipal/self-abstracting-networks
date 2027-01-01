"""Exploratory compression. Learn all unary conclusions from up to two positive facts."""
from itertools import combinations,permutations
import sys,json
import numpy as np
from fit import save
from sharing.blind import complete
from .plan import OUT,solver
from .space import ARR,ORDER,queries,worlds,prior
from .acquire import acquire,digest
from .prepare import Replay
from .score import certificate


CLAUSES=[(body,head) for size in range(3) for body in combinations(range(9),size)
         for head in range(9) if head not in body]


def violations(x):
    # Boolean truth tables for the language of implications.
    changed=(x[:,:,1:]!=x[:,:,:1]).reshape(len(x),9)
    return np.array([np.all(changed[:,body],axis=1)&~changed[:,head]
                     for body,head in CLAUSES]).T


def four(support,clauses):
    pair=np.array([[(k>>j)&1 for j in range(6)] for k in support]).reshape(-1,2,3)
    tables,_=complete(pair,4)
    tab=np.array(tables)
    valid=np.ones(len(tab),bool)
    for p in permutations(range(4),3):
        x=tab[:,list(p)][:,:,[0]+[i+1 for i in p]]
        valid&=~violations(x)[:,clauses].any(1)
    return tab[valid]


def plan(x,binary):
    q,seen=queries(x,True)
    bits,codes=worlds(x,True,q)
    mass,_=prior(x,q,bits)
    pool,reverse=np.unique(codes,return_inverse=True)
    # Collapse relabelings for each distinct schedule before combining them.
    failed=violations(ARR[pool][:,ORDER].reshape(-1,3,4)).reshape(len(pool),6,-1).any(1)
    signatures=np.zeros((len(bits),len(CLAUSES)),bool)
    for ids in reverse.reshape(codes.shape).T:
        signatures|=failed[ids]
    survivors,lab=np.unique(~signatures,axis=0,return_inverse=True)
    lab=lab.reshape(-1)
    panels=[four(seen,clauses) for clauses in survivors]
    # Confirm that different theories also give different four-site predictions.
    assert len(set(map(digest,panels)))==len(panels)
    idx=np.arange(len(bits))
    keep=[i for i in range(len(q)) if (lab!=lab[idx^(1<<i)]).any()]
    proj=bits[:,keep]@(1<<np.arange(len(keep)))
    reduced=np.zeros(2**len(keep),int)
    reduced[proj]=lab
    assert np.array_equal(reduced[proj],lab)
    weights=np.bincount(proj,weights=mass)
    policy=solver(binary,len(keep),reduced,weights)
    design=dict(questions=[[int(i),int(j)] for i,j in q],essential=keep,status='ready',
                fixed=len(keep),worst=int(policy[-1,0]),classes=len(survivors))
    return design,dict(paths=policy,labels=reduced,mass=weights),survivors,panels


def run(binary):
    inputs=json.loads((OUT/'severe_input.json').read_text())
    out={}
    for name,r in inputs.items():
        design,tree,active,panels=plan(np.array(r['visible']),binary)
        a=out[name]=dict(design=design,labels=tree['labels'].tolist(),
            policy=tree['paths'].tolist(),mass=tree['mass'].tolist(),
            conclusions=[np.flatnonzero(rule).tolist() for rule in active],
            sizes=list(map(len,panels)))
        for arm in ('off','on'):
            sensor=Replay()
            report,i=acquire(design,tree,sensor.read,arm)
            a[arm]=dict(report=report,readings=sensor.logs,sha=digest(panels[i]))
        # Only now reveal the hidden assignment for scoring.
        truth=Replay()
        target=sum(truth.read(*design['questions'][j])<<i for i,j in enumerate(design['essential']))
        a['bounds']=certificate(tree['labels'],target,design['fixed'])
        assert a['bounds']['lower']==design['worst']
        for arm in ('off','on'):
            assert a[arm]['report']['selected']==tree['labels'][target]
    goal=digest(json.loads((OUT/'recovered.json').read_text()))
    for name,a in out.items():
        k=a['on']['report']['selected']
        print(name,a['design']['fixed'],a['design']['worst'],a['sizes'],
              len(a['conclusions'][k]),[(a[m]['report']['count'],a[m]['sha']==goal) for m in ('off','on')])
    save(OUT/'implications.json',dict(clauses=CLAUSES,experiments=out))


if __name__=='__main__':
    run(sys.argv[1])
