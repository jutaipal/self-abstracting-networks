"""A small urH-ASA search adapter. No flight law, anatomical partition or PI term."""
import numpy as np, gzip,json
from functools import lru_cache
from synth import TREES,NUM,compile_program,evaluate
from engine import ops
def save_book(path,book):
    raw=json.dumps(book,separators=(',',':'),allow_nan=False,default=lambda x:x.tolist()).encode()
    path.write_bytes(gzip.compress(raw,mtime=0))
def leaves(t):
    return [t] if isinstance(t,int) else sum((leaves(x) for x in t[1:]),[])
@lru_cache(None)
def trees(p,temporal):
    return [t for t in TREES if max(leaves(t))<p and (temporal or all(k not in ['lag','diff','mean2'] for k in ops(t)))]
def design(h,terms):
    if not terms:return h.reshape(len(h),-1)
    args=[h[:,:,i] for i in range(h.shape[2])]
    return np.column_stack([h.reshape(len(h),-1)]+[evaluate(t,args,NUM)[:,-1] for t in terms])
def zscale(x,ax):
    mean=x.mean(ax);scale=x.std(ax)
    return mean,np.where(scale<1e-8,1.,scale)
def choose(x,y,n):
    # Rank residual directions jointly across outputs after projecting out all lags.
    u,s,_=np.linalg.svd(x[:,:n],full_matrices=False)
    q=u[:,s>1e-7]
    d=x[:,n:]-q@(q.T@x[:,n:]);r=y-q@(q.T@y)
    pick=[]
    for _ in range(6):
        mag=np.linalg.norm(d,axis=0);ok=mag>1e-6
        if not ok.any():break
        scores=np.where(ok,np.linalg.norm(d.T@r,axis=1)/np.maximum(mag,1e-12),-1)
        j=int(np.argmax(scores))
        pick.append(j)
        v=d[:,j]/mag[j];d-=np.outer(v,v@d);r-=np.outer(v,v@r)
    return pick
def predict(m,h):
    x=design((h-m['center'])/m['scale'],m['terms'])
    return ((x-m['mean'])/m['sd']@m['coef'])*m['ys']+m['ym']
def fit(h,y,tr,va,verify=False):
    assert not np.any(tr&va) and tr.any() and va.any()
    assert np.isfinite(h).all() and np.isfinite(y).all()
    t=trees(min(6,h.shape[-1]),h.shape[1]>1)
    center,scale=zscale(h[tr],(0,1));x=(h-center)/scale
    ym,ys=zscale(y[tr],0);Y=(y-ym)/ys
    X=design(x[tr|va],t)
    train=tr[tr|va];valid=~train
    mean,sd=zscale(X[train],0);X=(X-mean)/sd
    n=h.shape[1]*h.shape[2]
    path=choose(X[train],Y[tr],n)
    trial=[]
    for k in sorted(set([0,min(2,len(path)),len(path)])):
        idx=np.r_[np.arange(n),np.array(path[:k],int)+n]
        U,s,V=np.linalg.svd(X[train][:,idx],full_matrices=False)
        B=U.T@Y[tr]
        for lam in (1e-5,.001,.03,.3):
            coef=V.T@((s/(s*s+lam*tr.sum()))[:,None]*B)
            loss=float(np.mean((X[valid][:,idx]@coef-Y[va])**2))
            m=dict(terms=[t[j] for j in path[:k]],center=center,scale=scale,ym=ym,ys=ys,coef=coef,
                   mean=mean[idx],sd=sd[idx],lam=lam,val=loss)
            trial.append(m)
    best=min(m['val'] for m in trial)
    winner=min((m for m in trial if m['val']<=best*1.005),key=lambda m:(len(m['terms']),m['val']))
    linear=min((m for m in trial if not m['terms']),key=lambda m:m['val'])
    if verify and winner['terms']:
        six=np.zeros((min(12,tr.sum()),h.shape[1],6));n=min(h.shape[-1],6)
        six[:,:,:n]=x[tr][:len(six),:,:n]
        winner['writer']=compile_program(winner['terms'],six)
    np.testing.assert_allclose(np.mean(((predict(winner,h[va])-y[va])/ys)**2),winner['val'],atol=1e-10)
    return winner,linear
def masks(group,domain,seed):
    rng=np.random.default_rng(seed)
    for test in np.unique(domain):
        te=domain==test
        candidates=rng.permutation(np.unique(group[~te]))
        va=np.isin(group,candidates[:max(1,len(candidates)//5)])
        tr=~(te|va)
        assert not (te&va).any() and len(np.unique(group[tr]))>=2
        yield test,tr,va,te
def interval(a,b,groups,seed=270617):
    # Each input is one MSE per movie. Resample whole experiments, keeping paired errors.
    g,j=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(seed)
    w=rng.multinomial(len(g),np.full(len(g),1/len(g)),4000)
    x=np.bincount(j,weights=a);y=np.bincount(j,weights=b)
    null=rng.choice([-1,1],size=(9999,len(g)))@(y-x)
    return dict(skill=1-x.sum()/y.sum(),ci=np.quantile(1-(w@x)/(w@y),[.025,.975]),
                groups=len(g),win=int((x<y).sum()),fraction=(1+int((null>=(y-x).sum()-1e-10).sum()))/10000)
