"""Data-free nonlinear circuit compression with continuous synaptic gates.
A fixed reserve of hidden units is used; no claim of arbitrary graph evolution.
"""
import torch
from torch import nn
import math

torch.set_num_threads(1)
torch.manual_seed(7)
# Existing teacher has duplicated nonlinear features across outputs.
d, h, o = 12, 16, 4
base = torch.randn(4,d)/math.sqrt(d)
A = base.repeat_interleave(4,0)
B = torch.randn(o,h)/4

def teacher(x): return torch.tanh(x@A.T)@B.T

class Candidate(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.randn(h,d)/math.sqrt(d))
        self.b = nn.Parameter(torch.randn(o,h)/4)
        self.g = nn.Parameter(torch.ones(h))
    def forward(self,x):
        return (torch.tanh(x@self.a.T)*self.g.clamp(0,1))@self.b.T

net=Candidate(); opt=torch.optim.Adam(net.parameters(),lr=.01)
for t in range(6000):
    x=torch.randn(256,d)
    y=teacher(x)
    loss=(net(x)-y).square().mean()+.001*net.g.clamp(0,1).sum()
    opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        net.g.clamp_(0,1)
        # bound rescaling loophole between gates and output weights
        net.b.clamp_(-1,1)
    if t%1000==999: print(t+1, 'loss',round(loss.item(),6),'active',int((net.g>.01).sum()))
x=torch.randn(20000,d)
with torch.no_grad():
    print('gates',net.g.tolist())
    net.g[net.g<.01]=0
    k=int((net.g>0).sum())
    print('hidden',h,'->',k,'connections',h*(d+o),'->',k*(d+o),'RMSE',float((net(x)-teacher(x)).square().mean().sqrt()))
