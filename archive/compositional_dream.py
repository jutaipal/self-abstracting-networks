import argparse, csv, numpy as np, torch
from torch import nn

torch.set_num_threads(1)
class Graph(nn.Module):
    def __init__(self, W, b, v, reserve=0, skip=False):
        super().__init__(); h,d=W.shape
        self.w=nn.Parameter(torch.cat([W,torch.randn(reserve,d)*.2])); self.b=nn.Parameter(torch.cat([b,torch.zeros(reserve)])); self.v=nn.Parameter(torch.cat([v,torch.zeros(reserve)])); self.s=nn.Parameter(torch.zeros(d)); self.c=nn.Parameter(torch.zeros(()))
        self.register_buffer('mw',torch.cat([(W!=0).float(),torch.ones(reserve,d)])); self.register_buffer('mb',torch.ones(h+reserve)); self.register_buffer('mv',torch.ones(h+reserve)); self.register_buffer('ms',torch.full((d,),float(skip))); self.register_buffer('mc',torch.tensor(float(skip)))
    def forward(self,x): return torch.relu(x@(self.w*self.mw).T+self.b*self.mb)@(self.v*self.mv)+x@(self.s*self.ms)+self.c*self.mc
    def masks(self): return [self.mw,self.mb,self.mv,self.ms,self.mc]
    def params(self): return [self.w,self.b,self.v,self.s,self.c]
    def cleanup(self):
        with torch.no_grad():
            dead=self.mv==0; self.mw[dead]=0; self.mb[dead]=0
    def count(self): return int(sum(m.sum() for m in self.masks()))
    def prune(self, fraction, x):
        # magnitude times RMS of presynaptic activation, with hidden gate cleanup
        with torch.no_grad():
            h=torch.relu(x@(self.w*self.mw).T+self.b*self.mb)
            scores=[self.w.abs()*x.square().mean(0).sqrt()*self.v.abs()[:,None],self.b.abs()*self.v.abs(),self.v.abs()*h.square().mean(0).sqrt(),self.s.abs()*x.square().mean(0).sqrt(),self.c.abs()]
            vals=torch.cat([s.flatten()[m.flatten()>0] for s,m in zip(scores,self.masks())]); k=max(1,int(len(vals)*fraction)); threshold=vals.kthvalue(k).values
            for s,m in zip(scores,self.masks()): m.mul_(s>threshold)
            self.cleanup()

def fit(g,x,y,steps,lr=.015):
    opt=torch.optim.Adam(g.parameters(),lr=lr)
    for _ in range(steps):
        opt.zero_grad(); loss=(g(x)-y).square().mean(); loss.backward(); opt.step()

def run(seed,steps):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); n=8; d=2*n
    pairs=np.array([(i,j) for i in range(n) for j in range(n)]); X=torch.zeros(n*n,d); X[torch.arange(n*n),pairs[:,0]]=1; X[torch.arange(n*n),n+pairs[:,1]]=1
    a=rng.normal(size=n); b=rng.normal(size=n); Y=torch.tensor(a[pairs[:,0]]+b[pairs[:,1]],dtype=torch.float32); Y=Y/Y.std()
    # balanced missing pairs, no labels supplied during dreaming
    perm=rng.permutation(n); held=np.array([(i,perm[(i+k)%n]) for i in range(n) for k in range(3)]); test=np.isin(np.arange(n*n),held[:,0]*n+held[:,1]); train=~test
    # intentionally lookup-style teacher, fit only its output weights from observed examples
    W=X[train].clone(); bias=-torch.ones(len(W)); H=torch.relu(X[train]@W.T+bias); v=torch.linalg.lstsq(H,Y[train]).solution
    teacher=Graph(W,bias,v); teacher.eval()
    with torch.no_grad(): T=teacher(X); support=(torch.relu(X@W.T+bias).amax(1)>.5)
    # discard teacher training subset from optimisation: use random legal inputs and teacher activation to infer support
    # all 64 legal states sampled exhaustively for small benchmark; no true labels in optimiser
    rows=[]
    def report(mode,g,round,fitmask):
        with torch.no_grad(): p=g(X); err=lambda z:float(z.square().mean().sqrt()); rows.append(dict(seed=seed,mode=mode,round=round,parameters=g.count(),teacher_rmse=err(p-T),supported_rmse=err((p-T)[support]),train_rmse=err((p-Y)[train]),heldout_rmse=err((p-Y)[test]),objective_rmse=err((p-T)[fitmask])))
    report('original',teacher,0,torch.ones(len(X),dtype=torch.bool))
    for dream in ['uniform','supported']:
        mask=torch.ones(len(X),dtype=torch.bool) if dream=='uniform' else support
        x=X[mask]; y=T[mask]
        for mode in ['pruning','hybrid','linear_only','new_only','nonlinear_only']:
            g=Graph(W.clone(),bias.clone(),v.clone(),reserve=12 if mode in ['hybrid','new_only','nonlinear_only'] else 0,skip=mode not in ['pruning','nonlinear_only'])
            if mode in ['linear_only','new_only','nonlinear_only']:
                with torch.no_grad():
                    g.mv[:len(W)].zero_(); g.cleanup()
            if mode=='hybrid':
                # protected parallel learner: freeze original contribution, fit new path to teacher, then crossfade
                alt=Graph(torch.empty(0,d),torch.empty(0),torch.empty(0),reserve=12,skip=True); fit(alt,x,y,steps)
                with torch.no_grad():
                    g.w[len(W):].copy_(alt.w); g.b[len(W):].copy_(alt.b); g.v[len(W):].copy_(alt.v*.5); g.s.copy_(alt.s*.5); g.c.copy_(alt.c*.5); g.v[:len(W)].mul_(.5)
            fit(g,x,y,steps); report(dream+'_'+mode,g,0,mask)
            for r in range(1,17):
                if g.count()<=1: break
                g.prune(.15,x); fit(g,x,y,max(50,steps//3)); report(dream+'_'+mode,g,r,mask)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=3); p.add_argument('--steps',type=int,default=300); p.add_argument('--out',default='compositional_results.tsv'); args=p.parse_args(); rows=[]
    for seed in range(args.seeds):
        rows+=run(seed,args.steps)
        with open(args.out,'w') as f: w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
        print('completed',seed,flush=True)
