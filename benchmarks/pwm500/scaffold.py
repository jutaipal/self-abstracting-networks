"""Exploratory scaffold pilot. E/F differ only in parent-guided detector gradients.
Uses imperfect supplied motifs, not de novo discovery. No test feedback.
"""
import math
import torch
from torch.nn import functional as F
import fit, run, models
from data import M,W

class Net(models.Net):
    def __init__(self,method,f,anchor):
        super().__init__('A',f,anchor)
        self.arm=method
        if method in 'DEFG':
            with torch.no_grad():
                w=f[:M].clone()
                if method!='G':
                    w=.5*w+.5*torch.randn_like(w)*w.std()
                self.conv.weight.copy_(w)
        if method=='G': self.conv.weight.requires_grad_(False)
        self.register_buffer('parent',self.conv.weight.detach().clone())
    def pool(self,x,w):
        w=w-w.mean(1,keepdim=True)
        s=F.conv1d(x,torch.cat([w,w.flip((1,2))])).unflatten(1,(2,M))
        if self.arm=='A':
            return F.layer_norm((torch.logsumexp(4*s,dim=(1,3))-math.log(2*s.shape[-1]))*.25,(M,))
        # Sum likelihood ratios of column-normalised PWM probabilities.
        w=F.log_softmax(w,dim=1)+math.log(4)
        s=F.conv1d(x,torch.cat([w,w.flip((1,2))])).unflatten(1,(2,M))
        return torch.logsumexp(s,dim=(1,3))-math.log(2*s.shape[-1])
    def encode(self,x):
        return self.pool(x,self.conv.weight),0

def main():
    original=run.train
    def plan(stage):
        cfg=dict(batch=64,epochs=32,test=16384,val=2048,reps=32)
        if stage=='smoke':
            cfg.update(batch=8,epochs=2,test=64,val=32,reps=1)
            return cfg,[(41999,32,'base','ABDEFGC')]
        if stage=='pilot':
            cfg.update(epochs=8,test=4096,reps=8)
            return cfg,[(41999,4096,c,'ABDEFGC') for c in ('base','permutation')]
        if stage!='main':raise ValueError(stage)
        return cfg,[(s,n,c,'ABDEFGC') for s in range(42001,42006)
                    for n in (4096,16384) for c in ('base','permutation')]
    def train(job,method,config,train_x,train_y,val_x,val_y,filters,seed,timing,shuffle,observe):
        if method=='C':
            return original(job,method,config,train_x,train_y,val_x,val_y,filters,seed,timing,shuffle,observe)
        steps=config['epochs']*((len(train_x)+config['batch']-1)//config['batch'])
        def factory(_,f,a):return Net(method,f,a)
        def objective(model,x,y,teacher,weight,step):
            pred,z,b=model(x)
            loss=(pred-y).square().mean()
            if method not in 'EF':return loss,None
            t=step/max(1,steps-1)
            # E retains the initial parent; F uses the current detector.
            # Avoid mutable state outside checkpoints: F uses current detached detector.
            with torch.no_grad():
                p=model.pool(x,model.parent if method=='E' else model.conv.weight.detach())
                r=y-pred
                p=F.normalize((p-p.mean(0)).T,dim=1)
                r=F.normalize(r-r.mean(0),dim=0)
                evidence=(p@r).square().mean(1)
                gate=evidence/(evidence.mean()+1e-8)
            a=F.normalize((z-z.mean(0)).T,dim=1)
            r=F.normalize((y-pred).detach()-(y-pred).detach().mean(0),dim=0)
            discovery=-((a@r).square().mean(1)*gate).mean()
            return loss+(.5*(1-t))*discovery,None
        oldnet,oldobj=fit.Net,fit.objective
        fit.Net,fit.objective=factory,objective
        try:return original(job,'A',config,train_x,train_y,val_x,val_y,filters,seed,timing,shuffle,observe)
        finally:fit.Net,fit.objective=oldnet,oldobj
    run.plan,run.train=plan,train
    run.main()

if __name__=='__main__':main()
