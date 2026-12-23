"""python yeast.py /tmp/yeast. Same inserts and splits as directions/directions.py."""
from itertools import product
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd
def words(k):
    return [''.join(w) for w in product('ACGT',repeat=k)]
def data(path):
    raw=Path(path).read_bytes()
    assert hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()=='56bc003786e8b9c8a7789ebccfe2caf9c2e514b3'
    seq={}
    for line in raw.decode().splitlines():
        x,y=line.split('\t')
        if x.startswith('TGCATTTTTTTCAC') and x.endswith('GGTTACGGCTGTT') and set(x)<=set('ACGT'):
            seq.setdefault(x[14:-13],float(y))
    assert len(seq)==3330
    tri=[];tet=[]
    for s in seq:
        a=np.searchsorted([65,67,71,84],list(s.encode()))
        b=16*a[:-2]+4*a[1:-1]+a[2:]
        tri.append(np.bincount(b,minlength=64))
        tet.append(np.bincount(4*b[:-1]+a[3:],minlength=256))
    return list(seq),np.array(tri,float),np.array(tet,float),np.array(list(seq.values()))
def topology(g,p):
    g=(g>0).astype(float)
    p=(p>0).astype(float)
    forward=(p.T@g)/p.sum(0)[:,None]
    back=(p.T@g)/g.sum(0)[None,:]
    g-=g.mean(0);p-=p.mean(0)
    corr=(p.T@g)/np.sqrt((p*p).sum(0)[:,None]*(g*g).sum(0))
    rows=[]
    for i,w in enumerate(words(4)):
        for j,v in enumerate(words(3)):
            rows.append((w,v,int(v in w),forward[i,j],back[i,j],corr[i,j]))
    d=pd.DataFrame(rows,columns=['part','general','true','forward','reverse','pearson'])
    truth=d.true==1
    chosen=d.forward>.999999
    top=d.groupby('part').pearson.rank(ascending=False,method='min')<=2
    print('containment hits,total edges,proposed; Pearson top two hits,proposed',
        (chosen&truth).sum(),truth.sum(),chosen.sum(),(top&truth).sum(),top.sum())
    print(d[truth][['forward','reverse','pearson']].describe())
    d[truth|chosen|top].to_csv('yeast_edges.tsv',sep='\t',index=False,float_format='%.8g')
def split(seed,seq):
    ix=np.arange(len(seq))
    state=seed
    for i in range(len(ix)-1,0,-1):
        state=(1664525*state+1013904223)%2**32
        j=int((state+.5)*(i+1)/2**32)
        ix[i],ix[j]=ix[j],ix[i]
    seen=set()
    rc=str.maketrans('ACGT','TGCA')
    hits=0
    for j,i in enumerate(ix):
        s=seq[i]
        w={s[l:l+18] for l in range(len(s)-17)}
        if j<2700:
            seen.update(w)
            seen.update(z.translate(rc)[::-1] for z in w)
        else: hits+=bool(seen&w)
    print('test inserts sharing 18-mer',seed,hits)
    return ix
def experiment(seed,seq,g,p,y):
    ix=split(seed,seq)
    tr,va,te=slice(2300),slice(2300,2700),slice(2700,None)
    # Identical per-row permutation for every model, held-out labels untouched
    rng=np.random.default_rng(seed)
    labels=np.stack([y[ix]]+[np.r_[rng.permutation(y[ix][:2700]),y[ix][te]] for _ in range(32)],axis=1)
    labels-=labels[tr].mean(0)
    def norm(x):
        return (x-x[tr].mean(0))/(x[tr].std(0)+1e-8)
    def fit(x,target):
        grid=[.001,.01,.1,1,10,100]
        a=x[tr].T@x[tr]/2300
        b=x[tr].T@target[tr]/2300
        preds=np.stack([x@np.linalg.solve(a+c*np.eye(len(a)),b) for c in grid]+[np.zeros_like(target)])
        idx=np.argmin(((preds[:,va]-target[va])**2).mean(1),axis=0)
        return preds[idx,:,np.arange(len(idx))].T,np.array(grid+[np.inf])[idx]
    x=norm(np.column_stack((g.sum(1)+2,g))[ix])
    base,lam=fit(x,labels)
    # Within-prefix contrasts, then remove their linear projection on all general counts.
    w=p[ix].reshape(len(p),64,4)
    w=norm((w-w.mean(2,keepdims=True)).reshape(len(p),256))
    r=w-x@np.linalg.solve(x[tr].T@x[tr]+1e-6*np.eye(x.shape[1]),x[tr].T@w[tr])
    err=labels-base
    direct,l0=fit(norm(p[ix]),labels)
    extra,l1=fit(r,err)
    raw,l2=fit(w,err)
    # Matched negative control, preserve general signal and shuffle added rows in each split
    shuffled=np.concatenate([rng.permutation(r[s]) for s in [tr,va,te]])
    perm,l3=fit(shuffled,err)
    out=[]
    for method,pred,reg in [('general',base,lam),('four_only',direct,l0),('residual',base+extra,l1),('unadjusted',base+raw,l2),('shuffled',base+perm,l3)]:
        mse=((labels[te]-pred[te])**2).mean(0)
        for j,m in enumerate(mse):out.append((seed,j,method,reg[j],m,1-m/labels[te,j].var()))
    return out
if __name__=='__main__':
    seq,g,p,y=data(sys.argv[1])
    topology(g,p)
    rows=[]
    for seed in range(27101,27104):rows.extend(experiment(seed,seq,g,p,y))
    df=pd.DataFrame(rows,columns=['seed','shuffle','method','penalty','mse','r2'])
    df.to_csv('yeast.tsv',sep='\t',index=False,float_format='%.8g')
    print(df[df.shuffle==0].to_string(index=False))
    print(df.groupby([df.shuffle>0,'method'])[['mse','r2']].mean())
