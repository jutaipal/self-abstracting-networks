import math
import torch
from torch import nn
from torch.nn import functional as F
from data import M,C,W
import motifteach as mt

def onehot(x):
    return F.one_hot(x.long(),4).float().transpose(1,2).contiguous()

def scan(x,f):
    # One value per motif, either strand, including incidental matches.
    scores=F.conv1d(x,f).unflatten(1,(2,M)).amax(dim=(1,3))
    return torch.sigmoid(scores-.65*f[:M].amax(1).sum(1))

def unit(x):
    return F.normalize(x,dim=1,eps=1e-6)

def correlation(z):
    a=unit((z-z.mean(0)).T)
    return a@a.T

def redundancy(z,b):
    # Each feature's contribution is its activation times its vector of effects.
    # Normalize energy across the bank. Suppress co-firing AND parallel effects.
    a=z-z.mean(0)
    gram=(a.T@a/len(z))*(b@b.T)
    power=gram.diagonal().sum()
    return (gram-torch.diag_embed(gram.diagonal())).square().sum()/(power.square()+1e-9)

class Net(nn.Module):
    def __init__(self,method,f,anchor):
        super().__init__()
        self.method=method
        self.matrix=method in ('G','H','I')
        self.teach=method in ('E','H','I')
        self.ortho=method in ('F','I')
        self.register_buffer('anchor',anchor,persistent=False)
        self.conv=nn.Conv1d(4,M,W,bias=False)
        if method=='D':
            with torch.no_grad():
                self.conv.weight.copy_(.1*f[:M])
        self.head=nn.Linear(M,C)
        if self.matrix:
            self.private=nn.Parameter(torch.zeros(M,C))
        if method=='B':
            self.project=nn.Conv1d(M,64,1)
            self.attend=nn.MultiheadAttention(64,4,dropout=0,batch_first=True)
            self.out=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,C))
            self.pos=nn.Parameter(torch.randn(1,16,64)*.02)

    def encode(self,x):
        w=self.conv.weight
        w=w-w.mean(1,keepdim=True)
        f=torch.cat([w,w.flip((1,2))])
        s=F.conv1d(x,f).unflatten(1,(2,M))
        # Soft maximum over positions and strands
        z=(torch.logsumexp(4*s,dim=(1,3))-math.log(2*s.shape[-1]))*.25
        z=F.layer_norm(z,(M,))
        extra=0
        if self.method=='B':
            tokens=F.adaptive_avg_pool1d(F.silu(s.sum(1)),16)
            t=self.project(tokens).transpose(1,2)+self.pos
            a=self.attend(t,t,t,need_weights=False)[0]
            extra=self.out((a+t).mean(1))
        return z,extra

    def effective(self):
        b=self.head.weight.T
        if not self.matrix:return b
        ref,_=self.encode(self.anchor)
        corr=correlation(ref)
        eye=torch.eye(M,device=b.device)
        # Graph over detectors, scoring overlap and agreement across outputs.
        for _ in range(2):
            p=unit(b)
            w=torch.softmax(5*(corr+p@p.T)-1e4*eye,dim=1)
            # Residual channel i is z_i minus its peer prediction.
            b=(b+w@b)*.5+self.private-(w*corr).T@self.private
        return b

    def forward(self,x,b=None):
        z,extra=self.encode(x)
        if b is None:b=self.effective()
        return z@b+self.head.bias+extra,z,b

def objective(model,x,y,teacher,weight,step):
    teach=model.teach and weight>0 and step%4==0
    pred,z,b=model(x)
    loss=F.mse_loss(pred,y)
    if model.ortho and weight>0:
        loss=loss+weight*redundancy(z,b)
    profile=None
    if teach:
        # Compute higher derivatives on two examples only. Same b retains anchor gradient.
        tiny=x[:2].detach().requires_grad_(True)
        context=(step//4)%C
        score=model(tiny,b)[0][:,context].sum()
        grad=torch.autograd.grad(score,tiny,create_graph=True)[0]
        profile,hits=mt.pwm_profile_loss(tiny.detach(),(grad*tiny).sum(1),teacher,
                                          thr=.6,return_hits=True)
        loss=loss+.1*weight*profile
        profile=torch.stack((profile.detach(),hits.float().mean()))
    return loss,profile
