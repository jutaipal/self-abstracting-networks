"""Compare two frozen score vectors against a reference on disjoint validation and holdout groups."""
import numpy as np
from scipy.stats import rankdata
from rank_check import metrics
import argparse

def rankings(x):
    # Midranks of supplied scores. Final evaluation uses dense ranks.
    return (rankdata(x)-.5)/len(x)

def choose(y,presence,amount):
    a,b=rankings(presence),rankings(amount)
    grid=[]
    for i in range(21):
        w=i/20
        ap,rho=metrics(y,w*a+(1-w)*b)
        grid.append([w,ap,rho])
    grid=np.array(grid)
    # Minimax relative shortfall over the available validation grid.
    distance=grid[:,1:].max(0)-grid[:,1:]
    loss=distance/np.maximum(np.ptp(grid[:,1:],axis=0),1e-10)
    return grid[np.argmin(loss.max(1)),0]

def run(y,baseline,presence,amount,validation,heldout):
    assert np.isfinite(np.array([y,baseline,presence,amount])).all()
    assert not np.any(validation&heldout)
    w=choose(y[validation],presence[validation],amount[validation])
    p=presence[heldout]
    q=amount[heldout]
    predictions={'reference':baseline[heldout],'presence':p,'amount':q,
                 'compromise':w*rankings(p)+(1-w)*rankings(q)}
    return w,predictions

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',help='npz with count, reference, presence, amount, contig and split arrays (0 validation, 1 holdout)')
    d=np.load(ap.parse_args().data,allow_pickle=False)
    valid=d['split']==0
    test=d['split']==1
    assert valid.any() and test.any() and (valid|test).all()
    assert not np.intersect1d(d['contig'][valid],d['contig'][test]).size
    w,preds=run(d['count'],d['reference'],d['presence'],d['amount'],valid,test)
    print('validation weight',w)
    for k,p in preds.items():print(k,*metrics(d['count'][test],p))
