"""Select blocks on missing schedules. No target scores enter the policy."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from fit import save
from incomplete.prepare import Replay
from exceptions.rules import tally,LEFT,RIGHT,EDGES
from exceptions.design import sample,contrasts,prior
from .freeze import OUT

BASE=(0,4,8)
SLOTS=[j for j in range(12) if j not in (1,6,11)]
PACKETS=np.array(list(combinations(SLOTS,5)))
MODES=['random','off','on','uncertain_off','uncertain_on','matched','shuffled','baseline','block']


def split():
    visible=sample()
    # Only the experiment manager knows which schedules were removed.
    train=(visible[:,BASE]==visible[:,:1]).all(1)
    return visible[train],np.flatnonzero(~train)


def weights(train):
    x=np.full((512,12),-1)
    x[:,SLOTS]=(np.arange(512)[:,None]>>np.arange(9))&1
    w,model=prior(train,x)
    eq,_=contrasts(train)
    model['frequency']=np.bincount(eq.ravel(),minlength=2).tolist()
    # All 32 possible answers to a five-reading experiment.
    cand=np.full((len(PACKETS),32,12),-1)
    idx=np.arange(len(PACKETS))[:,None]
    for j in range(5):
        cand[idx,np.arange(32),PACKETS[:,j,None]]=(np.arange(32)>>j)&1
    missed=np.vstack([tally(batch)[1]>0 for batch in np.array_split(cand.reshape(-1,12),24)])
    failed=missed.reshape(len(PACKETS),32,-1)
    values=x[:,PACKETS]@(1<<np.arange(5))
    pm=np.array([np.bincount(col,weights=w,minlength=32) for col in values.T])
    assert np.allclose(pm.sum(1),1)
    return dict(off=failed.mean(1),on=np.einsum('ij,ijk->ik',pm,failed)),model


@lru_cache(None)
def row_evidence(values):
    a,b=tally(np.array([values]))
    return a[0]>0,b[0]>0


def rule_ids(a,b):
    yes=a&~b
    trivial=np.r_[yes[:12],False]
    return tuple(map(int,np.flatnonzero(yes&~trivial[LEFT]&~trivial[RIGHT])))


def choose(mode,score,model,tie,ids,ask):
    # A single call to ask reveals exactly one additional integer.
    if mode=='block':
        return [ask(j) for j in SLOTS]
    if mode=='random':
        return [ask(j) for j in PACKETS[tie[0]]]
    if mode in ('off','on'):
        gain=score[mode][:,list(ids)].sum(1)
        ix=int(np.argmax(np.round(gain[tie],12)))
        return [ask(j) for j in PACKETS[tie[ix]]]
    output=[ask(j) for j in BASE]
    if mode=='baseline':
        return output
    features=[out[-1] for out in output]
    same=np.array([int(features[i]==features[j]) for i,j in EDGES])
    if mode in ('matched','shuffled'):
        gain=np.array(model['frequency'])[same]
    elif mode=='uncertain_on':
        p=np.array(model['conditional'])[same]
        gain=p*(1-p)
    else:
        assert mode=='uncertain_off'
        gain=np.ones(len(EDGES))
    ix=max(tie[tie<3],key=lambda i:gain[i])
    i,j=EDGES[ix]
    return output+[ask(4*i+j+1),ask(4*j+i+1)]


def run():
    train,held=split()
    score,model=weights(train)
    a,b=tally(train)
    clauses={}
    def intern(ids):
        return clauses.setdefault(ids,len(clauses))
    raw=Replay()
    def get(i,j):
        value=raw.read(i,j)
        return [int(i),int(j),int(raw.logs[-1][2]),int(value)]
    records={}
    for seed in range(86901,87001):
        rng=np.random.default_rng(seed)
        order=rng.permutation(held).tolist()
        ties=[rng.permutation(len(PACKETS)) for _ in order]
        trials={}
        for mode in MODES:
            yes,no=a.any(0),b.any(0)
            ids=rule_ids(yes,no)
            trajectory=[intern(ids)]
            log=[]
            for k,i in enumerate(order):
                def ask(j):
                    pos=(k+1)%len(order) if mode=='shuffled' and j not in BASE else k
                    return get(order[pos],j)
                observations=choose(mode,score,model,ties[k],ids,ask)
                evidence=[-1]*12
                for index,j,z,v in observations:
                    assert evidence[j]==-1
                    evidence[j]=v
                u,v=row_evidence(tuple(evidence))
                yes|=u
                no|=v
                ids=rule_ids(yes,no)
                trajectory.append(intern(ids))
                log.append(observations)
            trials[mode]=dict(path=trajectory,readings=log)
        records[str(seed)]=dict(order=order,arms=trials)
    save(OUT/'choices.json',dict(mixer=model,clauses=list(clauses),trials=records))
    print('orders',len(records),'evidence states',len(clauses),'calibration',model,flush=True)


if __name__=='__main__':
    run()
