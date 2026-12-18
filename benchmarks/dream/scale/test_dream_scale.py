"""Numerical checks for alpha cache, scan legality, gradient, and column-TV leash."""
import torch as T
from dream_scale import PWMNet,bank_tensor,conv_max,scored,act
import numpy as np
T.manual_seed(8);T.set_num_threads(1)
rng=np.random.default_rng(9)
pfms=[rng.dirichlet([1,1,1,1],size=w).tolist() for w in (5,9,12)]
p,w=bank_tensor(pfms,'cpu');x=T.randint(0,4,(13,25));mono=T.stack([(x==j).sum(-1) for j in range(4)],-1).float()
fixed=conv_max(x,T.log(p*4),w)
m=PWMNet(p,w,'motif',0)
with T.no_grad():m.raw_alpha.copy_(T.tensor([-1.3,.4,1.5]))
cached=m.raw_features(fixed,mono)[:,:3]
direct=act(conv_max(x,T.log(m.p()*4),w))
T.testing.assert_close(cached,direct,atol=3e-4,rtol=1e-5)
l=PWMNet(p,w,'motif',.1)
with T.no_grad():l.delta.normal_(0,5)
q=l.p();tv=.5*(q-l.alpha_p()).abs().sum(-1)
assert tv.max()<=.100001
T.testing.assert_close(q.sum(-1),T.ones_like(q[:,:,0]))
assert q.min()>0
T.testing.assert_close(scored(x,q,w),conv_max(x,T.log(q*4),w),atol=2e-5,rtol=1e-5)
scored(x,q,w).sum().backward()
assert T.isfinite(l.delta.grad).all() and T.isfinite(l.raw_alpha.grad).all()
assert (l.delta.grad[~l.mask.expand_as(l.delta)]==0).all()
print('PASS: cached alpha, exact max score, gradient finite, normalized columns and TV <= 0.1')
