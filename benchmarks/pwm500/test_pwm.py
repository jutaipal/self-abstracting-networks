"""Inexpensive preflight. Supply the JASPAR file on the command line."""
import sys
import numpy as np
import torch
from data import Panel,M,check_splits
from metrics import recovery
from models import Net,objective,onehot,scan
from run import plan

def test(path):
    torch.set_num_threads(1)
    torch.manual_seed(48)
    p=Panel(path,41001)
    assert len(set(p.names))==628 and np.array_equal(np.bincount(p.kind),[128,490,10])
    assert np.all((p.weights!=0).any(axis=1)==(p.kind!=0))
    assert np.allclose(p.p.sum(1),1)
    train,y,obs=p.sample(32,1,'base')
    other=p.sample(32,2,'base')[0]
    for u,v in zip((train,y,obs),p.sample(32,1,'base')):np.testing.assert_array_equal(u,v)
    check_splits(train,other)
    try:check_splits(train,3-train[:,::-1])
    except ValueError:pass
    else:raise AssertionError('RC leak undetected')
    a,b,d=p.probes(3,'base')
    np.testing.assert_allclose(d,np.repeat(p.weights,3,axis=0),atol=2e-5)
    assert np.all(((a!=b).reshape(-1,16,16).any(2)).sum(1)<=1)
    assert np.max(abs(p.probes(3,'pairs')[2]-d))>1.
    perfect=recovery(p,p.weights,p.weights)
    assert perfect['weak95']==490 and perfect['strong']==10 and perfect['held_false95']==0
    assert recovery(p,p.weights,np.zeros_like(p.weights))['weak']==0
    f=torch.tensor(p.filters)
    x=onehot(torch.tensor(train[:4]))
    assert torch.allclose(scan(x,f),scan(x.flip((1,2)),f),atol=2e-5)
    for method in 'ABDEFGHI':
        m=Net(method,f,x)
        loss,_=objective(m,x,torch.tensor(y[:4]),f,1.,0)
        loss.backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters())
        with torch.no_grad():
            np.testing.assert_allclose(m(x[:1])[0],m(x)[0][:1],atol=2e-5)
    assert sum(len(t[-1]) for t in plan('main')[1])==135
    print('PASS generator, reverse complements, paired effects, recovery, gradients and batch invariance')
if __name__=='__main__':test(sys.argv[1])
