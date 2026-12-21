import ratio_run as b
import complement_run as c
import torch, numpy as np, json, argparse
from pathlib import Path
class Adaptive(c.Complement):
    def __init__(self,x,y,val,mode,seed):
        super().__init__(x,y,val,mode)
        if mode=='random':
            q=torch.linalg.qr(torch.tensor(b.rng(seed,99).normal(size=(256,64)),dtype=x.dtype,device=x.device)).Q
            self.P=q@q.T
        self.half=torch.arange(len(y),device=x.device)%2==0
    def bank(self,signals):
        if self.mode in ('original','ridge','damped','complement'): return super().bank(signals)
        k=self.k.repeat(4)
        def counts(a): return torch.minimum(((a+k)*.5).round().clamp_min(0),k)
        def scale(p): return (k/p.square().mean(0).clamp_min(1e-12)).sqrt()
        w=(self.R@(signals-signals.mean(0))).repeat_interleave(7,dim=1)
        for _ in range(8):
            p=self.x@w; target=2*counts(p*scale(p))-k; delta=target-p
            for P in (self.P,self.I-self.P) if self.mode in ('random','supervised') else (self.I,):
                a=P@(self.x[self.half].T@delta[self.half]); z=P@(self.x[~self.half].T@delta[~self.half]);
                gain=(2*(a*z).sum(0)/(a.square().sum(0)+z.square().sum(0)).clamp_min(1e-12)).clamp(0,1)
                w=w+gain*(P@(self.R@delta))
        scores=self.h@(w*scale(self.x@w)); self.columns+=w.shape[1]; self.checks.append(torch.isfinite(scores).all()); return counts(scores).long()
@torch.no_grad()
def trial(seed,rule):
    fit,score=b.data(seed,rule,'wide',256,'cpu'); x,y,v=fit
    # Split original validation, keep acceptance labels hidden from search.
    old=b.V; b.V=old//2
    out={}
    try:
        for mode in ('original','ridge','damped','adaptive','random','supervised'):
            m=Adaptive(x,y,v[:b.V],mode,seed); m.roots(); p,_=m.decide('reversible'); assert m.columns==84 and bool(torch.stack(m.checks).all())
            d=(v[b.V:]-y.mean()).square()-(v[b.V:]-p[b.N+b.V:b.N+old]).square(); accept=bool(d.mean()>3*d.std()/len(d)**.5)
            e=(p[b.N+old:b.N+old+b.T]-score[0][:b.T]).square(); eg=e if accept else (y.mean()-score[0][:b.T]).square()
            out[mode]=[float(e.mean()),float(e[score[1]].mean()),float(eg.mean()),accept]
    finally: b.V=old
    return out
if __name__=='__main__':
    torch.set_num_threads(1); ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--first',type=int,default=34001); ap.add_argument('--seeds',type=int,default=4); a=ap.parse_args()
    with Path(a.out).open('x') as f:
        for seed in range(a.first,a.first+a.seeds):
            for rule in ('independent','nested','pure_noise','shuffle'):
                row=dict(seed=seed,rule=rule,results=trial(seed,rule)); f.write(json.dumps(row,allow_nan=False)+'\n'); f.flush(); print(seed,rule,flush=True)
