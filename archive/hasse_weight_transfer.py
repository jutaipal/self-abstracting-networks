"""Local neural boundary -> weighted Hasse graph -> ReLU graph.
Synthetic binary hidden responses of an invertible lower ReLU layer.
The top teacher is an exact-match ReLU memory bank, including noisy values.
Only teacher memories are used for fitting/validation. Truth is evaluation only.
Graph nodes are partial assignments, with * = 2, and edges forget one literal.
An upward sum transform is a factored zeta transform on this product poset.
"""
import argparse, csv, time, itertools, math
from pathlib import Path
import numpy as np
import torch

def zeta(a):
    for k in range(a.ndim):
        a=np.concatenate((a,np.take(a,[0],axis=k)+np.take(a,[1],axis=k)),axis=k)
    return a.ravel()

def features(h, nodes):
    return np.all((h[:,None,:]==nodes[None,:,:])|(nodes[None,:,:]==2),axis=2).astype(float)

def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))

def mdl_path(h,y,fit,val,nodes,mode,steps=18):
    d=h.shape[1]; shape=(2,)*d; k=(nodes!=2).sum(1); cost=k+2
    idx=tuple(h[fit].T); count=np.zeros(shape);count[idx]=1
    if mode=='flat':
        A=features(h[fit],nodes); counts=A.sum(0)
    else: counts=zeta(count)
    valid=(counts>=3)&(k<d)
    active=[]; residual=y[fit].copy(); best=None; trace=[]
    for step in range(steps):
        a=np.zeros(shape);a[idx]=residual
        sums=A.T@residual if mode=='flat' else zeta(a)
        gains=sums*sums/np.maximum(counts,1)/cost
        gains[~valid]=-np.inf;gains[active]=-np.inf
        # Deterministic tie breaking for equivalent graph and flat scores.
        j=int(np.argmax(np.round(gains,11)))
        if not np.isfinite(gains[j]) or gains[j]<1e-12:break
        active.append(j)
        F=features(h[fit],nodes[active]);w=np.linalg.lstsq(F,y[fit],rcond=None)[0]
        residual=y[fit]-F@w
        err=rmse(features(h[val],nodes[active])@w,y[val]);c=int(cost[active].sum())
        # Validation BIC-like surrogate, not true MDL. Noise floor is fixed.
        score=len(val)*np.log(max(err**2,1e-12))+c*np.log(len(val))
        trace.append((step+1,j,c,err,score))
        if best is None or score<best[0]:best=(score,active.copy())
    active=best[1];mem=np.r_[fit,val];w=np.linalg.lstsq(features(h[mem],nodes[active]),y[mem],rcond=None)[0]
    return nodes[active],w,trace

def transfer(h,y,mem,rules,w):
    """Execute paired cover-edge transfers, with exact residual preservation on support.
    Record edge similarity (child versus parent residual mean) and parent predictive gain.
    Unsupported branches have zero membership on the replay domain.
    """
    d=h.shape[1]; weights={tuple(h[i]):float(y[i]) for i in mem}; edges=[]; checks=[]
    def lift(p,t,rows,residual):
        free=[j for j,b in enumerate(p) if b==2]
        if not free:return
        # Choose a split with both branches as similar as possible to the parent.
        mu=float(residual[rows].mean())
        j=min(free,key=lambda j:sum(len(q)*(float(residual[q].mean())-mu)**2 for b in (0,1) if len(q:=rows[h[rows,j]==b])))
        for b in (0,1):
            q=rows[h[rows,j]==b]
            if not len(q):continue
            ch=list(p);ch[j]=b;ch=tuple(ch)
            lift(ch,t,q,residual)
            weights[ch]=weights.get(ch,0.)-t
            childmu=float(residual[q].mean());sim=1/(1+abs(childmu-mu));gain=len(rows)*mu*mu
            edges.append(( ''.join(map(str,ch)),''.join(map(str,p)),float(t),len(q),len(rows),sim,gain))
        weights[p]=weights.get(p,0.)+t
    def predict():
        terms=[(p,t) for p,t in weights.items() if abs(t)>1e-13]
        return features(h[mem],np.array([p for p,t in terms]))@np.array([t for p,t in terms])
    residual=y.copy()
    for p,t in zip(rules,w):
        rows=mem[np.all((h[mem]==p)|(p==2),axis=1)]
        if len(rows):lift(tuple(p),float(t),rows,residual)
        checks.append(float(np.max(abs(predict()-y[mem]))))
        residual[rows]-=t
    return max(checks,default=0),edges

def reconstruct(h,rules,w):
    # On binary local activity these threshold neurons implement the sets exactly.
    mat=np.where(rules==2,0,2*rules-1);b=(rules==0).sum(1)-(rules!=2).sum(1)+1
    return np.maximum(h@mat.T+b,0)@w

def direct(h,y,fit,val,test,seed):
    torch.manual_seed(seed);X=torch.tensor(h,dtype=torch.float32);Y=torch.tensor(y,dtype=torch.float32)
    net=torch.nn.Sequential(torch.nn.Linear(h.shape[1],24),torch.nn.ReLU(),torch.nn.Linear(24,12),torch.nn.ReLU(),torch.nn.Linear(12,1))
    opt=torch.optim.Adam(net.parameters(),lr=.01);best=float('inf');state=None;bad=0
    for step in range(2500):
        opt.zero_grad();loss=(net(X[fit]).flatten()-Y[fit]).square().mean();loss.backward();opt.step()
        if step%25==0:
            with torch.no_grad():e=(net(X[val]).flatten()-Y[val]).square().mean().item()
            if e<best-1e-7:best=e;state={k:v.detach().clone() for k,v in net.state_dict().items()};bad=0
            else:bad+=1
            if bad>=20:break
    net.load_state_dict(state)
    with torch.no_grad():p=net(X).flatten().numpy()
    return p,sum(p.numel() for p in net.parameters()),step+1

def run(seed,noise,d=10):
    r=np.random.default_rng(seed);h=((np.arange(2**d)[:,None]>>np.arange(d))&1).astype(int)
    # External coordinates are mixed; the teacher exposes the local boundary through its lower layer.
    Q=np.linalg.qr(r.normal(size=(d,d)))[0];x=h@Q;boundary=np.maximum(x@Q.T,0);assert np.max(abs(boundary-h))<1e-10
    # Ground-truth generator only: nested/overlapping sets with positive and negative weights.
    p=r.permutation(d);truth=[]
    for ix in [p[:2],p[2:5],p[5:9],np.r_[p[:2],p[9]]]:
        a=np.full(d,2);a[ix]=r.integers(0,2,len(ix));truth.append(a)
    truth[-1][p[:2]]=truth[0][p[:2]]
    true=features(h,np.array(truth))@np.array([1.4,-1.2,.8,.7]);true=(true-true.mean())/true.std()
    mem=r.permutation(len(h))[:240];test=np.setdiff1d(np.arange(len(h)),mem);fit=mem[:180];val=mem[180:]
    # A ReLU memory bank stores a hidden response pattern and one scalar per memory.
    values=true[mem]+r.normal(0,noise,len(mem));memory_mat=2*h[mem]-1;bias=(h[mem]==0).sum(1)-d+1
    y=np.maximum(boundary@memory_mat.T+bias,0)@values
    assert np.max(abs(y[mem]-values))<1e-10
    h=np.rint(boundary).astype(int);nodes=np.array(list(itertools.product(range(3),repeat=d)),dtype=np.int8)
    rows=[];trace=[]
    for mode in ('hasse','flat'):
        start=time.perf_counter();rules,w,history=mdl_path(h,y,fit,val,nodes,mode);elapsed=time.perf_counter()-start
        pred=reconstruct(h,rules,w);assert np.allclose(pred,features(h,rules)@w)
        # Cost counts sparse membership weights, bias, output weight; topology indices excluded.
        cost=int((rules!=2).sum()+2*len(rules))
        error,edges=transfer(h,y,mem,rules,w) if mode=='hasse' else (0,[])
        rows.append(dict(seed=seed,noise=noise,method=mode,parameters=cost,rmse=rmse(pred[test],true[test]),seconds=elapsed,rules=len(rules),preservation_error=error,cover_edges=len(edges)))
        if mode=='hasse':trace=edges
    start=time.perf_counter();pred,cost,steps=direct(h,y,fit,val,test,seed);rows.append(dict(seed=seed,noise=noise,method='direct_mlp',parameters=cost,rmse=rmse(pred[test],true[test]),seconds=time.perf_counter()-start,rules=0,preservation_error=0,cover_edges=0))
    rows.append(dict(seed=seed,noise=noise,method='memoriser',parameters=len(mem)*(d+2),rmse=rmse(y[test],true[test]),seconds=0,rules=len(mem),preservation_error=0,cover_edges=0))
    return rows,trace

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=3);ap.add_argument('--output',default='hasse_weight_transfer.tsv');a=ap.parse_args();torch.set_num_threads(1)
    allrows=[]
    for noise in (0,.1,.3):
        for seed in range(a.seeds):
            rows,edges=run(seed,noise);allrows+=rows;print(noise,seed,[(q['method'],q['parameters'],round(q['rmse'],5),round(q['seconds'],3)) for q in rows],flush=True)
            with open(a.output,'w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=allrows[0],delimiter='\t');wr.writeheader();wr.writerows(allrows)
            if noise==.1 and seed==0:
                with open(Path(a.output).with_name('hasse_cover_edges.tsv'),'w',newline='') as f:
                    wr=csv.writer(f,delimiter='\t');wr.writerow(['child','parent','transferred_weight','child_support','parent_support','similarity','parent_gain']);wr.writerows(edges)
