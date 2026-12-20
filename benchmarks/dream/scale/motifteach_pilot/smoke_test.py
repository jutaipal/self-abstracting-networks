"""Independent numerical checks of CNN convolution, contribution deletion and orthogonality."""
import torch
import torch.nn.functional as F
from pilot import CNN,ortho,encode,K,W
import numpy as np
torch.set_num_threads(2)
torch.manual_seed(3)
x=encode(np.random.default_rng(3).integers(0,4,(9,80),dtype=np.uint8))
m=CNN()
w=torch.cat((m.filters,m.filters.flip((1,2))),0)
a=F.conv1d(x,w,m.bias.repeat(2),padding=W//2)
b=F.linear(F.pad(x,(W//2,W//2)).unfold(2,W,1).transpose(1,2).contiguous().reshape(len(x),80,4*W),w.reshape(2*K,4*W),m.bias.repeat(2)).transpose(1,2)
torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
p,c=m(x,True)
with torch.no_grad():m.readout[19].zero_()
torch.testing.assert_close(m(x),p-c[:,19])
# Orthonormal mean-zero vectors vs identical vectors.
q,_=torch.linalg.qr(torch.cat((torch.ones(2*K,1),torch.randn(2*K,K)),1))
assert float(ortho(q[:,1:]))<1e-10
assert float(ortho(q[:,1:2].repeat(1,K)))>.9999
# Matmul second-order gradient was checked by pilot.py --smoke using actual package.
print("PASS matmul equals conv1d; exact contribution deletion; orthogonal and collapsed tests")
