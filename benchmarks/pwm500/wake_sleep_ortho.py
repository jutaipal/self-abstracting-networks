"""Extended wake-sleep discovery pilot; original benchmark files remain unchanged.
Run with the existing venv and run.py arguments (pilot stage).
Discovery uses signed cross-half residual agreement, bounded per detector.
No true motif labels or test data enter training.
"""
import math
import torch
import fit
import run

def alpha(method,t):
    if method=='A': return 1.
    if method=='J': return .5
    if method=='K': return .1 if t<.5 else .95
    if method=='L': return .1+.85*(1-math.cos(math.pi*t))/2
    if method=='M': return 1-.9*(1+math.cos(8*math.pi*t))/2
    if method=='N': return 1-.9*math.exp(-1.5*t)*(1+math.cos(8*math.pi*t))/2
    if method=='O': return alpha('M',t)
    if method=='P': return alpha('N',t)
    raise ValueError(method)

def discovery(z,r):
    # Residuals detached: discovery changes detectors, not prediction weights.
    # Standardise each half independently; retain signed agreement.
    def assoc(a,b):
        a=a-a.mean(0)
        b=b-b.mean(0)
        a=a/(a.square().mean(0)+1e-4).sqrt()
        b=b/(b.square().mean(0)+1e-4).sqrt()
        return a.T@b/len(a)
    k=len(z)//2
    if k<2 or len(z)-k<2: raise ValueError('batch too small')
    d=assoc(z[:k],r[:k])*assoc(z[k:],r[k:])
    return -torch.tanh(d/.05).mean()

def main():
    original=fit.objective
    original_train=run.train
    original_plan=run.plan
    def plan(stage):
        if stage!='pilot': raise ValueError('annealing pilot only')
        cfg,_=original_plan(stage)
        cfg.update(epochs=128)
        return cfg,[(s,4096,c,'AJKLMNOP') for s in (40999,41001,41002)
                    for c in ('base','permutation')]
    def train(job,method,config,train_x,train_y,val_x,val_y,filters,seed,timing,shuffle,observe):
        steps=config['epochs']*((len(train_x)+config['batch']-1)//config['batch'])
        def objective(model,x,y,teacher,weight,step):
            if method=='A': return original(model,x,y,teacher,weight,step)
            pred,z,b=model(x)
            p=(pred-y).square().mean()
            d=discovery(z,(y-pred).detach())
            if method in ('O','P'):
                # Feature-space correlation, not weighted contribution overlap.
                # Use a larger reference batch through the existing training anchor.
                ref,_=model.encode(model.anchor)
                u=torch.cat([z,ref],dim=0)
                u=torch.nn.functional.normalize((u-u.mean(0)).T,dim=1,eps=1e-6)
                gram=u@u.T
                off=gram-torch.diag_embed(gram.diagonal())
                d=d+off.square().mean()
            a=alpha(method,step/max(1,steps-1))
            # Match gradient RMS at detector weights, not loss magnitudes.
            w=model.conv.weight
            gp=torch.autograd.grad(p,w,retain_graph=True)[0]
            gd=torch.autograd.grad(d,w,retain_graph=True)[0]
            scale=(gp.square().mean().sqrt()/(gd.square().mean().sqrt()+1e-8)).clamp(max=100).detach()
            # Prediction head continues to receive its ordinary gradient.
            # Only detector gradients are mixed.
            def hook(g):
                return a*g+(1-a)*scale*gd
            # One-shot hook, removed during the ensuing backward.
            handle=None
            def once(g):
                handle.remove()
                return hook(g)
            handle=w.register_hook(once)
            return p,None
        fit.objective=objective
        try:
            return original_train(job,'A',config,train_x,train_y,val_x,val_y,filters,seed,timing,shuffle,observe)
        finally:
            fit.objective=original
    run.plan=plan
    run.train=train
    run.main()

if __name__=='__main__': main()
