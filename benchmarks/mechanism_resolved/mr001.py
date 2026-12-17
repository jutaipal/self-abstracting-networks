"""MR001: exact motif mechanism-resolved sequence regression, reproducible pilot."""
import argparse, copy, json, math, tempfile
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
K,L,M=7,80,48
V=4**K
ABC=np.array(list("ACGT"))
POW=4**np.arange(K-1,-1,-1)
def canon(x):
    x=np.asarray(x); z=x.copy(); r=np.zeros_like(z)
    for _ in range(K): r=4*r+3-z%4; z=z//4
    return np.minimum(x,r)
def word(i): return ''.join(ABC[(i//POW)%4])
def matrix(x):
    a=canon(np.lib.stride_tricks.sliding_window_view(x,K,axis=1)@POW)
    z=sparse.csr_matrix((np.ones(a.size,dtype=np.float32),(np.repeat(np.arange(len(x)),a.shape[1]),a.ravel())),shape=(len(x),V))
    z.data[:]=1
    return z
def tensor(x): return F.one_hot(torch.from_numpy(x.astype(np.int64)),4).permute(0,2,1).float()
def generate(r,n,motifs,prob):
    x=r.integers(0,4,(n,L),dtype=np.int16)
    for i in range(n):
        hits=np.flatnonzero(r.random(M)<prob)
        for j,s in zip(r.permutation(hits),r.permutation(8)):
            a=motifs[j]; a=a if r.random()<.5 else 3-a[::-1]
            p=s*10+int(r.integers(0,4)); x[i,p:p+K]=a
    return x
def data(seed):
    r=np.random.default_rng(seed)
    ids=np.sort(np.unique(canon(np.arange(V))))
    ids=r.choice(ids,M,replace=False); motifs=(ids[:,None]//POW)%4
    beta=r.choice([-1.,1.],M)*r.uniform(2,4,M); beta[5::6]=0
    prob=.5*np.arange(1,M+1)**(-1.25)
    x=generate(r,9500,motifs,prob); X=matrix(x); truth=X[:,ids]@beta; y=truth+r.normal(0,2,len(x))
    # intervention pairs share background and slot; evaluate actual occurrence, including collateral changes
    a=generate(r,M*64,motifs,prob); b=a.copy()
    for i in range(len(a)):
        j=i//64; p=int(r.integers(0,L-K+1)); m=motifs[j]
        b[i,p:p+K]=m if r.random()<.5 else 3-m[::-1]
    A,B=matrix(a),matrix(b); delta=(B[:,ids]-A[:,ids])@beta
    return ids,beta,prob,x,X,truth,y,a,b,A,B,delta
def discover(X,y,x,n,backend):
    if backend=="motifscan":
        import tss_motif as tm
        with tempfile.TemporaryDirectory() as d:
            order=np.argsort(y); lo=Path(d)/"lo.seq"; hi=Path(d)/"hi.seq"
            for p,ix in ((lo,order[:len(y)//3]),(hi,order[-len(y)//3:])):
                p.write_text("\n".join(''.join(ABC[row]) for row in x[ix])+"\n")
            ids=[]
            for sig,bg in ((hi,lo),(lo,hi)):
                q=tm.find_seeds(str(sig),str(bg),min_k=K,max_k=K,count_threshold=4,sort=None,threads=2)["seeds"]
                ok=np.flatnonzero((q["gap_length"]==0)&(q["excess"]>0))
                score=q["excess"][ok]/np.sqrt(q["signal"][ok]+q["background"][ok]+1)
                for i in ok[np.argsort(-score)[:n]]:
                    w=q["kmer"][i]; ids.append(int(canon(np.array([list("ACGT").index(c) for c in w])@POW)))
            return np.array(list(dict.fromkeys(ids)),dtype=int)[:2*n]
    # exact canonical k-mer score control, not motifscan
    c=np.asarray(X.sum(0)).ravel(); z=y-y.mean()
    score=np.abs(X.T@z)/np.sqrt(np.maximum(c*(1-c/len(y)),1))
    score[c<4]=-1
    return np.argsort(-score)[:2*n]
def fit_bank(X,y,ids,va,yv):
    ids=np.asarray(ids,dtype=int)
    if not len(ids): return lambda Z:np.full(Z.shape[0],y.mean()), None
    a=X[:,ids].toarray(); v=va[:,ids].toarray()
    models=[Ridge(alpha=l).fit(a,y) for l in (1,5,20,80)]
    model=min(models,key=lambda m:np.mean((m.predict(v)-yv)**2))
    return lambda Z:model.predict(Z[:,ids].toarray()),model
class Kernel(nn.Module):
    # Adaptation of experiments/wake_sleep_conv.py: low rank + sparse particular weights.
    def __init__(self,W,rank=None):
        super().__init__(); W=W.detach().clone()
        if rank is None: self.W=nn.Parameter(W); return
        u,s,v=torch.linalg.svd(W,full_matrices=False); self.U=nn.Parameter(u[:,:rank]*s[:rank].sqrt());self.V=nn.Parameter(s[:rank,None].sqrt()*v[:rank])
        e=W-self.U.detach()@self.V.detach(); idx=e.abs().flatten().topk(min(256,e.numel())).indices
        self.register_buffer("idx",idx);self.s=nn.Parameter(e.flatten()[idx]);self.shape=W.shape
    def weight(self):
        if hasattr(self,"W"): return self.W
        return self.U@self.V+self.s.new_zeros(math.prod(self.shape)).scatter(0,self.idx,self.s).reshape(self.shape)
class CNN(nn.Module):
    def __init__(self):
        super().__init__(); self.conv=nn.Conv1d(4,96,K);self.kernel=Kernel(torch.empty(64,96*3));nn.init.kaiming_uniform_(self.kernel.W,a=math.sqrt(5));self.bias=nn.Parameter(torch.zeros(64));self.head=nn.Sequential(nn.Linear(160,96),nn.Softplus(),nn.Linear(96,1))
    def forward(self,x):
        z=F.softplus(self.conv(x)); q=F.softplus(F.conv1d(z,self.kernel.weight().reshape(64,96,3),self.bias,padding=1))
        return self.head(torch.cat([z.amax(-1),q.amax(-1)],1)).squeeze(1)
    def rewrite(self,rank): self.kernel=Kernel(self.kernel.weight(),rank)
def pred(net,x):
    with torch.no_grad(): return np.concatenate([net(z).numpy() for z in x.split(128)])
def train(net,x,y,v,yv,seed,epochs,mode="dense",filt=None):
    rng=np.random.default_rng(seed); yt=torch.tensor(y,dtype=torch.float32); best=None; history=[]
    for ep in range(epochs):
        if mode=="rewrite" and ep in (4,12): net.rewrite(8)
        if mode=="rewrite" and ep==8: net.rewrite(None)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002)
        for j,ix in enumerate(np.array_split(rng.permutation(len(y)),math.ceil(len(y)/128))):
            z=x[ix]; opt.zero_grad(); use=filt is not None and j%4==0
            if use: z=z.detach().requires_grad_(True)
            yh=net(z); loss=F.mse_loss(yh,yt[ix])
            if use:
                import motifteach as mt
                g=torch.autograd.grad(yh.sum(),z,create_graph=True)[0]
                loss=loss+.5*mt.pwm_profile_loss(z,(g*z).sum(1),filt,thr=.6)
            loss.backward();opt.step()
        score=float(np.mean((pred(net,v)-yv)**2));history.append(score)
        if best is None or score<best[0]:best=(score,copy.deepcopy(net))
    return best[1],history
def evaluate(name,fn,fx,tx,truth,y,a,b,A,B,delta,ids,beta,prob,X,seed,bank=None):
    p=fn(fx,tx); d=fn(B,b)-fn(A,a)
    rows=[]
    for j in range(M):
        s=slice(j*64,(j+1)*64); t=delta[s]; v=d[s]; signal=float(np.mean(t*t))
        changes=(B[s][:,ids]-A[s][:,ids]).toarray(); clean=(changes[:,j]==1)&(np.count_nonzero(changes,axis=1)==1)
        cv=v[clean]; ct=t[clean]; clean_mse=float(np.mean((cv-ct)**2)) if len(cv) else None
        rows.append(dict(seed=seed,method=name,rank=j+1,motif=word(ids[j]),beta=float(beta[j]),implant_p=float(prob[j]),train_carriers=int(X[:,ids[j]].sum()),truth_delta=float(t.mean()),pred_delta=float(v.mean()),delta_mse=float(np.mean((v-t)**2)),delta_truth_energy=signal,relative_skill=float(1-np.mean((v-t)**2)/signal) if signal>1e-8 else None,clean_n=int(clean.sum()),clean_pred_delta=float(cv.mean()) if len(cv) else None,clean_delta_mse=clean_mse,clean_recovery=float(cv.mean()/beta[j]) if len(cv) and beta[j] else None,identity_selected=bool(ids[j] in bank) if bank is not None else None))
    return dict(method=name,seed=seed,iid_excess=float(np.mean((p-truth)**2)),iid_mse=float(np.mean((p-y)**2)),rows=rows)
def run(seed,backend,epochs):
    ids,beta,prob,x,X,t,y,a,b,A,B,d=data(seed)
    tr=slice(0,6000); va=slice(6000,7500); te=slice(7500,None)
    Xtr,Xva=X[tr],X[va]; xt,xv,xe=map(tensor,(x[tr],x[va],x[te])); at,bt=tensor(a),tensor(b); out=[]; trace={}
    def record(name,f,bank=None):
        out.append(evaluate(name,f,X[te],xe,t[te],y[te],at,bt,A,B,d,ids,beta,prob,Xtr,seed,bank));print(name,out[-1]["iid_excess"],flush=True)
    # Discovery uses first 4500 only; validation chooses shrinkage, not identities.
    bank=discover(Xtr[:4500],y[:4500],x[:4500],32,backend)
    ff,_=fit_bank(Xtr,y[tr],bank,Xva,y[va]);record("features_first_"+backend,lambda Z,z:ff(Z),bank)
    if backend=="motifscan":
        import tss_motif as tm
        import motifteach as mt
        # Build empirical multinomial PWMs separately for positive and negative expression.
        pfms=[]; pids=[]
        with tempfile.TemporaryDirectory() as tmp:
            order=np.argsort(y[:4500]); paths=[Path(tmp)/"hi.seq",Path(tmp)/"lo.seq"]
            for path,ix in zip(paths,(order[-1500:],order[:1500])):
                path.write_text("\n".join(''.join(ABC[row]) for row in x[ix])+"\n")
            for j,k in enumerate(bank):
                sign=int(np.asarray(Xtr[:4500,int(k)].T@(y[:4500]-y[:4500].mean())).item()<0)
                q=tm.build_motifs(str(paths[sign]),str(paths[1-sign]),[word(int(k))],mismatches=1,threads=2)["motifs"][0]
                c=np.maximum(np.asarray(q["counts"],dtype=float)[:,5:5+K],0)+1
                pfms.append(c);pids.append(k)
        filters=torch.tensor(mt.pwm_filters(pfms,width=K,strands=2,scale=1.),dtype=torch.float32)
        def pwm(z):
            with torch.no_grad():
                return np.concatenate([F.conv1d(a,filters).amax(-1).reshape(len(a),2,-1).amax(1).numpy() for a in z.split(128)])
        trainp,valp=pwm(xt),pwm(xv)
        candidates=[Ridge(alpha=l).fit(trainp,y[tr]) for l in (1,5,20,80)]
        best=min(candidates,key=lambda m:np.mean((m.predict(valp)-y[va])**2))
        record("features_first_pwm",lambda Z,z:best.predict(pwm(z)),pids)
    # Jointly refit after every growth step; same maximum 64 identities as one pass.
    rec=np.array([],dtype=int); residual=y[:4500].copy()
    for _ in range(4):
        proposal=discover(Xtr[:4500],residual,x[:4500],32,backend)
        rec=np.array(list(dict.fromkeys([*rec,*[k for k in proposal if k not in rec][:16]])),dtype=int)
        fit=Ridge(alpha=5).fit(Xtr[:4500,rec].toarray(),y[:4500]);residual=y[:4500]-fit.predict(Xtr[:4500,rec].toarray())
    f,_=fit_bank(Xtr,y[tr],rec,Xva,y[va]);record("recursive_"+backend,lambda Z,z:f(Z),rec)
    oracle,_=fit_bank(Xtr,y[tr],ids,Xva,y[va]);record("oracle",lambda Z,z:oracle(Z),ids)
    torch.manual_seed(seed); init=CNN(); base,h=train(copy.deepcopy(init),xt,y[tr],xv,y[va],seed,epochs);trace["cnn"]=h
    record("cnn",lambda Z,z:pred(base,z))
    wake,h=train(copy.deepcopy(init),xt,y[tr],xv,y[va],seed,epochs,"rewrite");trace["wake"]=h
    record("wake_sleep_rewrite",lambda Z,z:pred(wake,z))
    ordinary,h=train(copy.deepcopy(base),xt,y[tr],xv,y[va],seed+1,4);trace["continued"]=h
    record("cnn_continued",lambda Z,z:pred(ordinary,z))
    # Same training-only discovered feature bank for motifteach. Exact seed PFMs, not oracle motifs.
    try:
        import motifteach as mt
        m=[np.eye(4)[(int(k)//POW)%4].T*20+1 for k in bank[:24]]
        filters=torch.tensor(mt.pwm_filters(m,width=K,strands=2,scale=.1),dtype=torch.float32)
        taught,h=train(copy.deepcopy(base),xt,y[tr],xv,y[va],seed+1,4,filt=filters);trace["motifteach"]=h
        record("motifteach_"+backend,lambda Z,z:pred(taught,z))
    except ImportError as e: trace["motifteach_error"]=str(e)
    return dict(seed=seed,backend=backend,epochs=epochs,torch=torch.__version__,bank=[word(k) for k in bank],recursive_bank=[word(k) for k in rec],results=out,validation_trace=trace)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=41001);p.add_argument("--epochs",type=int,default=20);p.add_argument("--backend",choices=["motifscan","exact"],default="motifscan");p.add_argument("--out",default="mr001.json");a=p.parse_args()
    result=run(a.seed,a.backend,a.epochs);Path(a.out).write_text(json.dumps(result,indent=2))
