import adaptive_run as a
import ratio_run as b
import torch, json, argparse
from pathlib import Path
class Independent(a.Adaptive):
    def bank(self,signals):
        if self.mode!='independent': return super().bank(signals)
        k=self.k.repeat(4)
        def counts(p): return torch.minimum(((p+k)*.5).round().clamp_min(0),k)
        def scale(p): return (k/p.square().mean(0).clamp_min(1e-12)).sqrt()
        xs=[self.x[self.half],self.x[~self.half]]
        rs=[torch.linalg.solve(x.T@x+.1*len(x)*self.I,x.T) for x in xs]
        ss=[signals[self.half],signals[~self.half]]
        ws=[(r@(s-s.mean(0))).repeat_interleave(7,1) for r,s in zip(rs,ss)]
        w=(self.R@(signals-signals.mean(0))).repeat_interleave(7,1)
        for _ in range(8):
            ds=[]
            for i,(x,r) in enumerate(zip(xs,rs)):
                p=x@ws[i]; d=r@(2*counts(p*scale(p))-k)-ws[i]; ds.append(d); ws[i]=ws[i]+.5*d
            gain=(2*(ds[0]*ds[1]).sum(0)/(ds[0].square().sum(0)+ds[1].square().sum(0)).clamp_min(1e-12)).clamp(0,1)
            p=self.x@w; w=w+gain*(self.R@(2*counts(p*scale(p))-k)-w)
        scores=self.h@(w*scale(self.x@w)); self.columns+=w.shape[1]; self.checks.append(torch.isfinite(scores).all()); return counts(scores).long()
@torch.no_grad()
def trial(seed,rule):
    fit,score=b.data(seed,rule,'wide',256,'cpu'); x,y,v=fit; old=b.V; b.V=old//2; out={}
    try:
        for mode in ('original','damped','adaptive','independent'):
            m=Independent(x,y,v[:b.V],mode,seed); m.roots(); p,_=m.decide('reversible'); assert m.columns==84 and bool(torch.stack(m.checks).all())
            d=(v[b.V:]-y.mean()).square()-(v[b.V:]-p[b.N+b.V:b.N+old]).square(); accept=bool(d.mean()>3*d.std()/len(d)**.5)
            e=(p[b.N+old:b.N+old+b.T]-score[0][:b.T]).square(); eg=e if accept else (y.mean()-score[0][:b.T]).square()
            out[mode]=[float(e.mean()),float(e[score[1]].mean()),float(eg.mean()),accept]
    finally: b.V=old
    return out
if __name__=='__main__':
    torch.set_num_threads(1); ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--first',type=int,default=35001); ap.add_argument('--seeds',type=int,default=4); args=ap.parse_args()
    with Path(args.out).open('x') as f:
        for seed in range(args.first,args.first+args.seeds):
            for rule in ('independent','nested','pure_noise','shuffle'):
                f.write(json.dumps(dict(seed=seed,rule=rule,results=trial(seed,rule)),allow_nan=False)+'\n'); f.flush(); print(seed,rule,flush=True)
