"""MR004: 96 degenerate PWM families, gated expression, sparse pair interactions.
Feature-balanced paired and factorial tests, natural power-law training, support sweep.
"""
import argparse,json,math,copy,tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from mr001 import tensor
from mr003 import RCFree
torch.set_num_threads(2)
K,L,M=9,80,96
ABC=np.array(list("ACGT"))
def construct(seed):
    rng=np.random.default_rng(seed); motifs=rng.integers(0,4,(M,K))
    # distinct canonical consensuses, no near duplicates at generation
    for i in range(M):
        while any(min(np.sum(motifs[i]!=m),np.sum(motifs[i]!=3-m[::-1]))<3 for m in motifs[:i]):
            motifs[i]=rng.integers(0,4,K)
    pwm=np.full((M,4,K),.02)
    for i in range(M):
        pwm[i,motifs[i],np.arange(K)]=.94
        for j in rng.choice(K,2,replace=False):
            other=rng.choice(np.flatnonzero(np.arange(4)!=motifs[i,j]))
            pwm[i,motifs[i,j],j]=.54;pwm[i,other,j]=.42
    p=.5*np.arange(1,M+1)**(-1.35)
    beta=rng.choice([-1.,1.],M)*rng.uniform(2,4,M);beta[7::8]=0
    gate=rng.integers(0,3,M) # all, context 0, context 1
    pairs=np.array([(i,i+30) for i in range(8,24,2)])
    gamma=rng.choice([-1.,1.],len(pairs))*rng.uniform(2,4,len(pairs));gamma[-2:]=0
    return rng,pwm,p,beta,gate,pairs,gamma
def sample(r,pwm,i):
    return np.array([r.choice(4,p=pwm[i,:,j]) for j in range(K)])
def put(x,m,s,r):
    x[s:s+K]=m if r.random()<.5 else 3-m[::-1]
def gen(r,n,pwm,p,pairs):
    x=r.integers(0,4,(n,L),dtype=np.int16);c=r.integers(0,2,n)
    for i in range(n):
        h=list(np.flatnonzero(r.random(M)<p))
        # rare co-occurrence without changing the ground-truth response definition
        for j,(a,b) in enumerate(pairs):
            if r.random()<.014/(j+1)**.8:h.extend((a,b))
        h=list(dict.fromkeys(h))
        for j,s in zip(r.permutation(h),r.permutation(8)):
            put(x[i],sample(r,pwm,j),int(s)*10,r)
    return x,c
def filters(pwm):
    lo=np.log2(np.maximum(pwm,1e-5)/.25)
    # normalize to score zero at consensus; score is negative log-affinity deficit
    return torch.tensor(lo-lo.max(1,keepdims=True),dtype=torch.float32)
def affinity(x,f):
    with torch.no_grad():
        return torch.cat([torch.maximum(F.conv1d(z,f).amax(-1),F.conv1d(z,f.flip((1,2))).amax(-1)) for z in x.split(256)])
def truth(x,c,f,beta,gate,pairs,gamma):
    a=torch.sigmoid(3*(affinity(x,f)+1.5)).numpy()
    g=(gate[None,:]==0)|(gate[None,:]==c[:,None]+1)
    v=a*g
    return v@beta+(a[:,pairs[:,0]]*a[:,pairs[:,1]]*(c[:,None]==1))@gamma
def pairs_test(r,pwm,p,pairs):
    a,c=gen(r,M*32,pwm,p,pairs);b=a.copy()
    for i in range(len(a)):put(b[i],sample(r,pwm,i//32),int(r.integers(0,L-K+1)),r)
    q,c2=gen(r,len(pairs)*32,pwm,p,pairs);q10=q.copy();q01=q.copy();q11=q.copy()
    for i in range(len(q)):
        j=i//32;u,v=pairs[j];s,t=r.choice(np.arange(8)*10,2,replace=False)
        w=sample(r,pwm,u);z=sample(r,pwm,v)
        # fix orientation independently but match across all four variants
        if r.random()<.5:w=3-w[::-1]
        if r.random()<.5:z=3-z[::-1]
        q10[i,s:s+K]=q11[i,s:s+K]=w;q01[i,t:t+K]=q11[i,t:t+K]=z
    return [tensor(z) for z in (a,b,q,q10,q01,q11)],c,c2
def discover(x,y,budget):
    import tss_motif as tm
    with tempfile.TemporaryDirectory() as d:
        order=np.argsort(y); n=len(y)//3; paths=[Path(d)/"hi.seq",Path(d)/"lo.seq"]
        for path,ix in zip(paths,(order[-n:],order[:n])):
            path.write_text("\n".join("".join(ABC[z]) for z in x[ix])+"\n")
        pool=[]
        for sign in (0,1):
            q=tm.find_seeds(str(paths[sign]),str(paths[1-sign]),min_k=K,max_k=K,count_threshold=3,sort=None,threads=2)["seeds"]
            ix=np.flatnonzero((q["gap_length"]==0)&(q["excess"]>0))
            score=q["excess"][ix]/np.sqrt(q["signal"][ix]+q["background"][ix]+1)
            for i in ix[np.argsort(-score)[:budget]]:
                s=q["kmer"][i]; key=min(s,s.translate(str.maketrans("ACGT","TGCA"))[::-1])
                pool.append((float(q["excess"][i]/np.sqrt(q["signal"][i]+q["background"][i]+1)),key,sign))
        bank=[];seen=set()
        for _,key,sign in sorted(pool,reverse=True):
            if key not in seen:bank.append((key,sign));seen.add(key)
            if len(bank)==budget:break
        mats=[]
        for key,sign in bank:
            q=tm.build_motifs(str(paths[sign]),str(paths[1-sign]),[key],mismatches=1,threads=2)["motifs"][0]
            a=np.maximum(np.asarray(q["counts"],float)[:,5:5+K],0)+.25
            mats.append(a/a.sum(0))
    return filters(np.asarray(mats)),[v[0] for v in bank]
class ContextNet(nn.Module):
    def __init__(self,f=None,free=True,alpha=True):
        super().__init__();self.free=RCFree(K,96) if free else None
        self.register_buffer("f",f if f is not None else torch.empty(0,4,K))
        n=len(self.f);self.alpha=nn.Parameter(torch.full((n,),math.log(3.)),requires_grad=alpha)
        self.thr=nn.Parameter(torch.full((n,),-1.5),requires_grad=alpha)
        self.fixed=nn.Sequential(nn.Linear(2*n+1,96),nn.Softplus(),nn.Linear(96,1)) if n else None
        # context-specific unconstrained head, no supplied pair identities or gates
        self.free_head=nn.Sequential(nn.Linear(161,96),nn.Softplus(),nn.Linear(96,1)) if free else None
    def forward(self,x,c):
        c=c.float().reshape(-1,1);y=0
        if self.fixed is not None:
            a=torch.maximum(F.conv1d(x,self.f).amax(-1),F.conv1d(x,self.f.flip((1,2))).amax(-1))
            z=torch.sigmoid(self.alpha.exp().clamp(.1,40)*(a-self.thr))
            y=self.fixed(torch.cat([z,z*c,c],1)).squeeze(1)
        if self.free is not None:
            z=torch.maximum(self.free.strand(x),self.free.strand(x.flip((1,2))))
            y=y+self.free_head(torch.cat([z,c],1)).squeeze(1)
        return y
def predict(net,x,c):
    with torch.no_grad():return np.concatenate([net(z,cc).numpy() for z,cc in zip(x.split(256),torch.tensor(c).split(256))])
def fit(net,x,c,y,v,cv,yv,seed,epochs):
    rng=np.random.default_rng(seed);y=torch.tensor(y,dtype=torch.float32);c=torch.tensor(c)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001);best=(float("inf"),None,0)
    for ep in range(epochs):
        for i in np.array_split(rng.permutation(len(y)),math.ceil(len(y)/128)):
            opt.zero_grad();loss=F.mse_loss(net(x[i],c[i]),y[i]);loss.backward();opt.step()
        s=float(np.mean((predict(net,v,cv)-yv)**2))
        if s<best[0]-1e-5:best=(s,copy.deepcopy(net),ep+1)
        if ep+1-best[2]>=15:break
    return best[1],best[2]
def run(seed,n,noise,epochs):
    r,pwm,p,beta,gate,pairs,gamma=construct(seed);f=filters(pwm)
    x,c=gen(r,n+3500,pwm,p,pairs);xx=tensor(x);t=truth(xx,c,f,beta,gate,pairs,gamma);y=t+r.normal(0,noise,len(x))
    v=slice(n,n+1500);te=slice(n+1500,None)
    ab,c1,c2=pairs_test(r,pwm,p,pairs)
    ta,tb=[truth(z,c1,f,beta,gate,pairs,gamma) for z in ab[:2]]
    tq=[truth(z,c2,f,beta,gate,pairs,gamma) for z in ab[2:]]
    td=tb-ta;ti=tq[3]-tq[1]-tq[2]+tq[0]
    tr_a=torch.sigmoid(3*(affinity(xx[:n],f)+1.5)).numpy()
    support=(tr_a>.5).sum(0)
    df,bank=discover(x[:n],y[:n],96)
    # fit and record independent perturbation prediction, including contextual strata
    result=[]
    def record(name,fn,epoch):
        d=fn(ab[1],c1)-fn(ab[0],c1); q=[fn(z,c2) for z in ab[2:]];di=q[3]-q[1]-q[2]+q[0]
        rows=[]; interactions=[]
        for j in range(M):
            for context in (0,1):
                ix=(np.arange(M*32)//32==j)&(c1==context);a,b=td[ix],d[ix]
                rows.append(dict(rank=j+1,context=context,beta=float(beta[j]),gate=int(gate[j]),support=int(support[j]),n=int(ix.sum()),true=float(a.mean()),pred=float(b.mean()),mse=float(np.mean((a-b)**2)),energy=float(np.mean(a*a))))
        for j in range(len(pairs)):
            for context in (0,1):
                ix=(np.arange(len(pairs)*32)//32==j)&(c2==context);a,b=ti[ix],di[ix]
                interactions.append(dict(pair=pairs[j].tolist(),gamma=float(gamma[j]),context=context,n=int(ix.sum()),true=float(a.mean()),pred=float(b.mean()),mse=float(np.mean((a-b)**2)),energy=float(np.mean(a*a))))
        iid=float(np.mean((fn(xx[te],c[te])-t[te])**2))
        # aggregated skill per nominal rank bin on active-gate strata, null contrasts separately
        good=[v for v in rows if v["beta"] and (v["gate"]==0 or v["gate"]==v["context"]+1)]
        bins=[np.mean([1-v["mse"]/max(v["energy"],1e-6) for v in good if i<v["rank"]<=i+24]) for i in range(0,M,24)]
        result.append(dict(method=name,epoch=epoch,iid=iid,rows=rows,interactions=interactions,skill_bins=[float(z) for z in bins]))
        print(seed,n,noise,name,"IID",iid,"skill",bins,flush=True)
    for name,ff,free,alpha in (("rc_cnn",None,True,True),("discovered_pwm_only",df,False,True),("discovered_fixed_plus_free",df,True,False),("discovered_alpha_plus_free",df,True,True),("oracle_alpha_plus_free",f,True,True),("oracle_pwm_only",f,False,True)):
        torch.manual_seed(seed);net,ep=fit(ContextNet(ff,free,alpha),xx[:n],c[:n],y[:n],xx[v],c[v],y[v],seed,epochs)
        record(name,lambda x,c:predict(net,x,c),ep)
    # Known true PWM and context features, all pair products (not supplied true pair identities).
    def features(x,c):
        z=torch.sigmoid(3*(affinity(x,f)+1.5)).numpy();u,v=np.triu_indices(M,1)
        return np.column_stack([z,z*c[:,None],(z[:,u]*z[:,v])*c[:,None],c])
    a=features(xx[:n],c[:n]);vmat=features(xx[v],c[v])
    models=[Ridge(alpha=l).fit(a,y[:n]) for l in (1,5,20,80)]
    m=min(models,key=lambda z:np.mean((z.predict(vmat)-y[v])**2))
    record("oracle_pwm_all_pairs_ridge",lambda x,c:m.predict(features(x,c)),0)
    return dict(seed=seed,n=n,noise=noise,bank=bank,results=result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=42001);p.add_argument("--n",type=int,default=6000);p.add_argument("--noise",type=float,default=2.);p.add_argument("--epochs",type=int,default=60);p.add_argument("--out",default="mr004.json");a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.seed,a.n,a.noise,a.epochs),indent=2))
