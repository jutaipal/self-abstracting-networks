"""Exploratory complementary-subspace feedback; requires archived ratio_run.py."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import ratio_run as b

class Complement(b.Search):
    def __init__(self,x,y,val,mode):
        super().__init__(x,y,val)
        self.mode=mode
        h=self.x; u=y-y.mean(); a=h.T@torch.stack((u,u.square()-u.square().mean()),1); c=(h.T*u)@h
        m=a@a.T/a.square().sum().clamp_min(1e-10)+c@c.T/c.square().sum().clamp_min(1e-10)
        q=torch.linalg.eigh(m)[1][:,-64:]; self.P=q@q.T
        self.I=torch.eye(h.shape[1],device=h.device)
        # Fit ridge feedback in both complementary subspaces, never delete either.
        self.R=torch.linalg.solve(h.T@h+.1*len(y)*self.I,h.T)
    def bank(self,signals):
        if self.mode=='original': return super().bank(signals)
        k=self.k.repeat(4)
        def counts(a): return torch.minimum(((a+k)*.5).round().clamp_min(0),k)
        def scale(p): return (k/p.square().mean(0).clamp_min(1e-12)).sqrt()
        w=(self.R@(signals-signals.mean(0))).repeat_interleave(7,dim=1)
        for _ in range(8):
            p=self.x@w; target=2*counts(p*scale(p))-k
            if self.mode=='ridge': w=self.R@target
            elif self.mode=='damped': w=w+.5*(self.R@target-w)
            else:
                # Alternating residual corrections, each sees the other subspace's prediction.
                g=self.P@w; r=w-g
                g=g+.5*(self.P@self.R@(target-self.x@(g+r))-.1*g)
                r=r+.5*((self.I-self.P)@self.R@(target-self.x@(g+r))-.1*r)
                w=g+r
        scores=self.h@(w*scale(self.x@w)); self.columns+=w.shape[1]; self.checks.append(torch.isfinite(scores).all())
        return counts(scores).long()

@torch.no_grad()
def trial(seed,rule,device):
    fit,score=b.data(seed,rule,'wide',256,device)
    out={}
    for mode in ('original','ridge','damped','complement'):
        m=Complement(*fit,mode); m.roots(); p,_=m.decide('reversible')
        assert m.columns==84 and bool(torch.stack(m.checks).all())
        # Validation selects between the candidate and the constant, with a conservative paired guard.
        v=fit[2]; d=(v-fit[1].mean()).square()-(v-p[b.N:b.N+b.V]).square()
        guarded=p if d.mean()>3*d.std()/len(d)**.5 else torch.full_like(p,fit[1].mean())
        for name,z in ((mode,p),(mode+'_guard',guarded)):
            e=(z[b.N+b.V:b.N+b.V+b.T]-score[0][:b.T]).square()
            out[name]=[float(e.mean()),float(e[score[1]].mean())]
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cpu'); ap.add_argument('--seeds',type=int,default=4); ap.add_argument('--first',type=int,default=33001); ap.add_argument('--out',default='complement.jsonl'); a=ap.parse_args(); torch.set_num_threads(1)
    path=Path(a.out); assert not path.exists(), 'Choose a new output path'
    for seed in range(a.first,a.first+a.seeds):
        for rule in ('independent','nested','pure_noise','shuffle'):
            t=time.monotonic(); r=trial(seed,rule,a.device); row=dict(seed=seed,rule=rule,results=r)
            with path.open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
            print(seed,rule,round(time.monotonic()-t,2),flush=True)
