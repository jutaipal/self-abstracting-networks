"""Paired label-noise diagnostic. See README.md for preregistration."""
import argparse,copy,json,math,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import Ridge
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"mini_ag"))
import run as R
torch.set_num_threads(2)

def decompose(p1,p2,t):
    e1=p1-t;e2=p2-t
    return dict(risk=float(np.mean((e1**2+e2**2)/2)),
                noise_variance=float(np.mean((p1-p2)**2)/2),
                bias2_est=float(np.mean(e1*e2)))
def fit(seed,epochs,out):
    ids,beta,x,X,t,y,a,b,A,B,d=R.data(seed)
    tr=slice(0,6000);va=slice(6000,7500);te=slice(7500,None)
    xt,xv,xe=map(R.tensor,(x[tr],x[va],x[te]));at,bt=R.tensor(a),R.tensor(b)
    y1=y.copy();y2=y.copy();y2[tr]=t[tr]+np.random.default_rng(seed+1234567).normal(0,2,6000)
    ys=[y1,y2,t];yt=[torch.tensor(z[tr],dtype=torch.float32) for z in ys]
    eps1=y1[tr]-t[tr];eps2=y2[tr]-t[tr]
    support=np.asarray(X[tr][:,ids].sum(0)).ravel()
    active=sorted(np.flatnonzero(beta),key=lambda i:(support[i],i))
    groups=[active[i:i+10] for i in range(0,len(active),10)]
    clean=[]
    for j in range(R.M):
        sl=slice(j*64,(j+1)*64);ch=(B[sl][:,ids]-A[sl][:,ids]).toarray()
        clean.append(np.flatnonzero((ch[:,j]==1)&(np.count_nonzero(ch,axis=1)==1))+j*64)
    def effect_stats(ds):
        rows=[]
        for j,ix in enumerate(clean):
            if len(ix)==0: continue
            vals=[float(z[ix].mean()) for z in ds]
            rows.append(dict(j=j,support=int(support[j]),beta=float(beta[j]),n=len(ix),effect=vals,
                             pair=decompose(ds[0][ix],ds[1][ix],d[ix])))
        bins=[]
        for group in groups:
            ix=np.concatenate([clean[j] for j in group])
            # Equal-weight across mechanisms, not across carrier counts.
            rr=[q for q in rows if q["j"] in group]
            bins.append(dict(support=[int(support[group[0]]),int(support[group[-1]])],
                             recovered=[sum(.5<=q["effect"][i]/q["beta"]<=1.5 for q in rr) for i in range(len(ds))],
                             pair={k:float(np.mean([q["pair"][k] for q in rr])) for k in ("risk","noise_variance","bias2_est")}))
        null=[q for q in rows if q["beta"]==0]
        return dict(rows=rows,bins=bins,
                    null_rms=[float(np.sqrt(np.mean([np.mean(ds[i][clean[q["j"]]]**2) for q in null]))) for i in range(len(ds))])
    def record(ep,train,valid,test,ds):
        q=dict(epoch=ep,val_mse=[float(np.mean((v-y[va])**2)) for v in valid],
               iid_excess=[float(np.mean((v-t[te])**2)) for v in test],
               train_truth_mse=[float(np.mean((v-t[tr])**2)) for v in train],
               noise_cov=float(np.mean((eps1-eps2)*(train[0]-train[1]))/2),
               test_pair=decompose(test[0],test[1],t[te]),effects=effect_stats(ds))
        return q
    # Fixed architecture, same initialisation and training inputs/order.
    torch.manual_seed(seed);base=R.MiniAG();nets=[copy.deepcopy(base) for _ in range(3)]
    opts=[torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001) for m in nets]
    rng=np.random.default_rng(seed);hist=[]
    # Recursive feature control trained independently for each label draw.
    funcs=[]
    for yy in ys:
        sel=R.bank(X,yy,64,True);q=X[:,sel].toarray()
        mod=min([Ridge(alpha=l).fit(q[tr],yy[tr]) for l in (1,5,20,80)],
                key=lambda z:np.mean((z.predict(q[va])-y[va])**2))
        funcs.append((mod,sel,q))
    control=record(-1,[m.predict(q[tr]) for m,s,q in funcs],
                   [m.predict(q[va]) for m,s,q in funcs],
                   [m.predict(q[te]) for m,s,q in funcs],
                   [m.predict(B[:,s].toarray())-m.predict(A[:,s].toarray()) for m,s,q in funcs])
    for ep in range(epochs+1):
        if ep:
            for m in nets:m.train()
            for j,i in enumerate(np.array_split(rng.permutation(6000),math.ceil(6000/128))):
                z=xt[i];z=z.flip((1,2)) if rng.random()<.5 else z
                for m,opt,target in zip(nets,opts,yt):
                    torch.manual_seed(seed*100000+ep*1000+j)
                    opt.zero_grad();loss=F.mse_loss(m(z),target[i]);loss.backward();opt.step()
        row=record(ep,[R.predict(m,xt) for m in nets],[R.predict(m,xv) for m in nets],
                   [R.predict(m,xe) for m in nets],
                   [R.predict(m,bt)-R.predict(m,at) for m in nets])
        hist.append(row)
        print(seed,ep,"val",row["val_mse"],"noisevar",row["test_pair"]["noise_variance"],
              "cov",row["noise_cov"],"rarest",row["effects"]["bins"][0]["recovered"],flush=True)
        Path(out).write_text(json.dumps(dict(seed=seed,epochs=hist,recursive=control,
                         best_epochs=[min(hist,key=lambda v:v["val_mse"][i])["epoch"] for i in range(3)]),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=54101);p.add_argument("--epochs",type=int,default=40);p.add_argument("--out",default="noise_dynamics.json");a=p.parse_args();fit(a.seed,a.epochs,a.out)
