"""Freeze the writer and score unseen tasks. Standard library + NumPy."""
from pathlib import Path
import csv
import json
import numpy as np
from arena import BAR, KINDS, Writer, evidence, problem

RULES = json.loads(Path('rules.json').read_text())['policies']
SUITES = [('same',3,False),('wider',5,False),('empty',5,True)]
REPS = 64
BAD = .15   # absolute error on expected response, fixed before opening results


def rank(g,train,seed):
    names,X,z,b = evidence(g,train)
    rng = np.random.default_rng(100000+seed)
    # Use the same random order to resolve exact ties across policies.
    tie = rng.permutation(len(z))
    values = {'random':np.zeros_like(z),'tangent':z,'finite':b,'average':(b+z)/2}
    for name,rule in RULES.items():
        values[name] = X @ np.array([rule.get(n,0.) for n in names])
    return {name:tie[np.argsort(-s[tie],kind='stable')] for name,s in values.items()}


def replay(seed,kind,suite,n,empty):
    g = Writer(n,empty)
    truth,(train,valid,test) = problem(seed,n,kind,empty)
    indices = rank(g,train,seed)
    # Rankings are now frozen. Compute all outcomes offline for paired comparisons.
    params = g.fit(train)
    gain = g.gain(valid,params)
    errors = g.test_errors(test,params)
    rmse = np.sqrt(np.mean(errors**2,axis=1))
    catastrophic = np.mean(np.abs(errors)>BAD,axis=1)
    target = -1 if truth is None else g.actions.index(truth)
    def record(name,budget,order):
        tried = order[:budget]
        best = int(tried[np.argmax(gain[tried])]) if budget else -1
        if best>=0 and gain[best]<=BAR:
            best = -1
        return [seed,suite,kind,name,budget,target,
                int(target in tried) if target>=0 else '',best,int(best==target),
                round(float(rmse[best]),8),round(float(catastrophic[best]),7)]
    for name,order in indices.items():
        for budget in (1,3):
            yield record(name,budget,order)
    yield record('full',len(g.actions),np.arange(len(g.actions)))
    yield record('base',0,np.array([],int))


def verify():
    # Renaming the inputs and exchanging the contexts should permute scores.
    g = Writer(5,False)
    _,(train,_,_) = problem(703,5,'local')
    x,c,y = train
    p = np.array([1,4,0,2,3])
    names,X,_,_ = evidence(g,train)
    _,Z,_,_ = evidence(g,(x[:,p],1-c,y))
    for ix,(i,j,k) in enumerate(g.actions):
        a,b = sorted((p[i],p[j])) if i>=0 else (-1,-1)
        jx = g.actions.index((a,b,1-k if k>=0 else -1))
        np.testing.assert_allclose(Z[ix],X[jx],atol=1e-9)
    # If only isolated inputs are seen, every attempted pair makes zero change.
    _,(train,_,_) = problem(704,5,'no_overlap')
    assert np.max(abs(g.compile(*train[:2])[1][~g.offset])) == 0
    # Compare a single edit to its explicit state sum and its derivative.
    p0,u,v,_ = g.compile(x,c)
    t = x[:,0]*x[:,1]*.7
    np.testing.assert_allclose(p0+g.delta(u[0],v[0],.7),(x.sum(1)+2*t)/(1+x.sum(1)+t))
    np.testing.assert_allclose(g.delta(u,v,1e-7)/1e-7,u,rtol=1e-6,atol=1e-8)
    assert list(replay(705,'offset','wider',5,False))==list(replay(705,'offset','wider',5,False))


if __name__=='__main__':
    verify()
    with open('transfer.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('seed suite kind policy budget truth tried selected exact rmse catastrophic'.split())
        for idx,(suite,n,empty) in enumerate(SUITES):
            for j,kind in enumerate(KINDS):
                for rep in range(REPS):
                    seed = 50000+10000*idx+100*j+rep
                    writer.writerows(replay(seed,kind,suite,n,empty))
