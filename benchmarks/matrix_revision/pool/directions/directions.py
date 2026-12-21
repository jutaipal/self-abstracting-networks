"""Run with one BLAS thread. See README.md."""
import sys,time,hashlib
import numpy as np
import pandas as pd
from scipy.sparse.linalg import cg,LinearOperator
from pathlib import Path

def yeast(path,seed):
    data=Path(path).read_bytes()
    assert hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()=='56bc003786e8b9c8a7789ebccfe2caf9c2e514b3'
    records={}
    for line in data.decode().splitlines():
        s,v=line.split('\t')
        if s.startswith('TGCATTTTTTTCAC') and s.endswith('GGTTACGGCTGTT') and set(s)<=set('ACGT'):
            records.setdefault(s[14:-13],float(v))
    assert len(records)==3330
    idx=np.arange(len(records))
    state=seed
    for i in range(len(idx)-1,0,-1):
        state=(1664525*state+1013904223)%2**32
        j=int((state+.5)*(i+1)/2**32)
        idx[i],idx[j]=idx[j],idx[i]
    seq=list(records)
    x=[]
    seen=set()
    hits=0
    table=str.maketrans('ACGT','TGCA')
    for k,i in enumerate(idx):
        s=seq[i]
        codes=np.array(list(s.encode()))
        a=np.searchsorted([65,67,71,84],codes)
        x.append(np.r_[len(s),np.bincount(16*a[:-2]+4*a[1:-1]+a[2:],minlength=64)])
        words={s[j:j+18] for j in range(len(s)-17)}
        if k<2700:
            seen.update(words)
            seen.update(w.translate(table)[::-1] for w in words)
        else:
            hits+=bool(seen & words)
    print('test inserts with shared 18-mer',seed,hits,flush=True)
    return np.array(x,float),np.array(list(records.values()))[idx],None,None

def synth(seed,n):
    g=np.random.default_rng(seed)
    x=g.normal(size=(n+400+1200,64))
    u=np.linalg.qr(g.normal(size=(64,4)))[0]
    b=np.array([.65,-.47,.28,-.19])
    root=120*np.tanh(g.normal(size=len(x)))
    clean=((x@u)**2-1)@b
    y=root+clean+g.normal(size=len(x))
    # Given nuisance readout, exact subtraction. No claim of nuisance discovery.
    return x,y-root,(u,b),clean

def score(x,m):
    return ((x@m)*x).sum(1)

def run(source,seed,n,data,perm,inspect=None):
    x,y,truth,clean=data
    y=y.copy()
    if perm:
        y[:n]=np.random.default_rng(seed+88000).permutation(y[:n])
    val=slice(n,n+400)
    test=slice(n+400,None)
    if truth is None:
        x=(x-x[:n].mean(0))/(x[:n].std(0)+1e-8)
    else:
        x=x-x[:n].mean(0)
    z=x[:n]
    d=z.shape[1]
    y=y-y[:n].mean()
    if clean is not None: clean=clean-data[1][:n].mean()
    start=time.perf_counter()
    gram=z.T@z/n
    def loss(pred):return np.mean((pred[val]-y[val])**2)
    grid=[.001,.01,.1,1,10,100]
    linear=min((x@np.linalg.solve(gram+c*np.eye(d),z.T@y[:n]/n) for c in grid),key=loss)
    r=y[:n]-linear[:n]
    base=time.perf_counter()-start
    def row(method,pred,m,seconds):
        if inspect is not None and method!="linear": inspect(method,m)
        target=y[test] if clean is None else clean[test]
        err=np.mean((pred[test]-target)**2)
        out=dict(source=source,seed=seed,n=n,perm=int(perm),method=method,mse=err,
                 r2=1-err/np.var(target),val=loss(pred),ms=1000*seconds)
        if truth is not None:
            u,b=truth
            effect=np.diag(u.T@m@u)
            truepart=(u*effect)@u.T
            out.update(recovered=np.sum((effect-b)**2<.5*b*b),
                weak=np.sum((effect[2:]-b[2:])**2<.5*b[2:]**2),
                false=2*np.sum((m-truepart)**2),total=2*np.sum(m*m),
                error=2*np.sum((m-(u*b)@u.T)**2))
            out.update({f'effect{i}':v for i,v in enumerate(effect)})
        return out
    yield row('linear',linear,np.zeros_like(gram),base)
    start=time.perf_counter()
    k=z.T@((r-r.mean())[:,None]*z)/n
    cost=time.perf_counter()-start
    for name,p in [('diag',0),('raw',1),('cube',3),('fifth',5)]:
        start=time.perf_counter()
        m=np.diag(k.diagonal()) if p==0 else np.linalg.matrix_power(k,p)
        s=score(x,m)
        s-=s[:n].mean()
        scale=(s[:n]@r)/(s[:n]@s[:n]+1e-12)
        yield row(name,linear+s*scale,m*scale,base+cost+time.perf_counter()-start)
    start=time.perf_counter()
    def calibrate(m,name,cost):
        s=score(x,m)
        s-=s[:n].mean()
        rv=y[val]-linear[val]
        scale=(s[val]@rv)/(s[val]@s[val]+1e-12)
        return row(name,linear+scale*s,scale*m,base+cost+time.perf_counter()-start)
    yield calibrate(k@k@k,'cube_val',cost)
    start=time.perf_counter()
    m=np.zeros_like(k)
    residual=r.copy()
    eye=np.eye(d)
    for j in range(4):
        h=z.T@((residual-residual.mean())[:,None]*z)/n
        f=eye-(h@h)/((h*h).sum()+1e-12)
        for _ in range(4):
            f=f@f
        step=h@(eye-f)
        s=score(z,step)
        s-=s.mean()
        scale=(s@residual)/(s@s+1e-12)
        m+=scale*step
        residual-=scale*s
        if j in (0,3):
            yield calibrate(m,'bounded' if j==0 else 'revise',0)
    start=time.perf_counter()
    # Conventional centered quadratic ridge in the full matrix space
    candidates=[]
    for c in grid:
        def apply(flat):
            s=score(z,flat.reshape(d,d))
            return (z.T@((s-s.mean())[:,None]*z)/n).ravel()+c*flat
        a=LinearOperator((d*d,d*d),matvec=apply,dtype=float)
        flat,status=cg(a,k.ravel(),rtol=1e-5,maxiter=1000)
        if status: raise RuntimeError((seed,c,status))
        m=flat.reshape(d,d)
        s=score(x,m)
        pred=linear+s-s[:n].mean()
        candidates.append((loss(pred),pred,m))
    _,pred,m=min(candidates,key=lambda v:v[0])
    yield row('quadratic_ridge',pred,m,base+time.perf_counter()-start)

if __name__=='__main__':
    mode=sys.argv[1]
    rows=[]
    cases={'pilot':range(1,4),'fresh':range(24001,24017),'yeast':range(27101,27104)}
    for seed in cases[mode]:
        for n in ([2300] if mode=='yeast' else [768,2300]):
            data=yeast(sys.argv[2],seed) if mode=='yeast' else synth(seed,n)
            for perm in [False,True]:
                rows.extend(run(mode,seed,n,data,perm))
            print(seed,n,flush=True)
            pd.DataFrame(rows).to_csv(mode+'.tsv',sep='\t',index=False,float_format='%.9g')
    pd.DataFrame(rows).groupby(['n','perm','method']).mean(numeric_only=True).drop(columns='seed').to_csv(mode+'_means.tsv',sep='\t',float_format='%.6g')
