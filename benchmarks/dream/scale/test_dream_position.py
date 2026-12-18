"""Numerical checks for orientation coordinates and fixed positional features."""
import torch as T
from dream_position import hats,orientation_maps,feature_parts,FreeResidual
from dream_scale import bank_tensor,conv_max,act
T.manual_seed(91);T.set_num_threads(1)
x=T.randint(0,4,(9,80),dtype=T.uint8);wpfm=[T.rand(w,4).softmax(-1).tolist() for w in (5,9,13)]
p,w=bank_tensor(wpfm,'cpu');logw=T.log(p*4);h,valid=hats(w)
T.testing.assert_close(h.sum(-1),valid.float(),atol=1e-6,rtol=0)
f,r=orientation_maps(x,logw,w)
for m,W in enumerate(w.tolist()):
    for i in (0,10,80-W):
        win=x[:,i:i+W].long()
        rev=3-win.flip(-1)
        a=logw[m,T.arange(W)[None,:],win].sum(-1)
        b=logw[m,T.arange(W)[None,:],rev].sum(-1)
        T.testing.assert_close(f[:,m,i],a,atol=1e-6,rtol=1e-5)
        T.testing.assert_close(r[:,m,i],b,atol=1e-6,rtol=1e-5)
g,s,sums,mx=feature_parts(x,logw,w,h,valid)
T.testing.assert_close(g,act(conv_max(x,logw,w)),atol=1e-5,rtol=1e-5)
T.testing.assert_close(s,sums.reshape(len(x),2*len(w),5).sum(-1),atol=1e-4,rtol=1e-5)
m=FreeResidual(4,11);m.fc.weight.data.normal_();z=m(x);assert z.shape==(len(x),)
z.sum().backward();assert T.isfinite(m.conv.weight.grad).all()
print('PASS: valid windows, orientation relative to TSS, partition of unity, original max, occupancy decomposition, finite gradient')
