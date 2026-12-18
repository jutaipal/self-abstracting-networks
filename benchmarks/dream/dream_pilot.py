#!/usr/bin/env python3
"""Small real-data DREAM yeast pilot; not official competition scoring.
Use the official demo_train.txt; demo_val.txt is identical as of 2026-12-18.
Filter to intact 110 bp constructs and use their 80 bp variable regions.
Hold out canonical sequence groups; select regularization on validation only.
"""
import argparse, json, time, tempfile
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
import tss_motif as tm


def load(path):
    left='TGCATTTTTTTCACATC'; right='GGTTACGGCTGTT'
    seq=[]; y=[]
    for line in open(path):
        s,v=line.split()[:2]
        if len(s)==110 and s.startswith(left) and s.endswith(right):
            s=s[len(left):-len(right)]
            if set(s)<=set('ACGT'):
                seq.append(s); y.append(float(v))
    return np.array(seq),np.array(y)


def onehot(seqs):
    lookup=np.full(256,-1,dtype=np.int8)
    for i,b in enumerate(b'ACGT'): lookup[b]=i
    return lookup[np.array([list(s.encode()) for s in seqs],dtype=np.uint8)]


def kmers(x, max_k):
    mats=[]
    for k in range(1,max_k+1):
        windows=np.lib.stride_tricks.sliding_window_view(x,k,axis=1)
        ids=windows @ (4**np.arange(k-1,-1,-1))
        n,L=ids.shape
        v=sparse.coo_matrix((np.ones(n*L,dtype=np.float32), (np.repeat(np.arange(n),L),ids.ravel())),shape=(n,4**k)).tocsr()
        mats.append(v)
    return sparse.hstack(mats,format='csr')


def motifs(seqs,y,train,thread):
    result=[]; info=[]
    for sign in [1,-1]:
        hi=np.quantile(sign*y[train],0.75); lo=np.quantile(sign*y[train],0.25)
        s=train[sign*y[train]>=hi]; b=train[sign*y[train]<=lo]
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); sig=d/'sig.fa'; bg=d/'bg.fa'
            for p,idx in [(sig,s),(bg,b)]:
                p.write_text(''.join(f'>{i}\n{seqs[i]}\n' for i in idx))
            r=tm.autoseed(str(sig),str(bg),top_n=30,threads=thread,best_match=False,known=False,adm=False,svg=False,fast=True)
        for m in r['motifs'][:20]:
            a=np.asarray(m['counts'],float)
            if a.ndim==2 and a.shape[0]==4 and a.shape[1]>=4 and np.all(a.sum(axis=0)>0):
                result.append(((a+0.5)/(a+0.5).sum(axis=0)).T)
                info.append(dict(sign=sign,seed=m['refined_seed'],width=a.shape[1]))
    return result,info


def features(x,ps):
    fs=[]
    for p in ps:
        w=np.lib.stride_tricks.sliding_window_view(x,len(p),axis=1)
        log=np.log(p/0.25); f=log[np.arange(len(p)),w].sum(axis=-1)
        rc=log[::-1,::-1][np.arange(len(p)),w].sum(axis=-1)
        for z in [f,rc]:
            fs.append(z.max(axis=1))
            fs.append(np.logaddexp.reduce(z,axis=1))
            # Positional dependence: separate maxima in three thirds.
            fs.extend(a.max(axis=1) for a in np.array_split(z,3,axis=1) if a.shape[1])
    return np.column_stack(fs) if fs else np.empty((len(x),0))


def metrics(y,p):
    return dict(pearson_r2=float(pearsonr(y,p).statistic**2),spearman=float(spearmanr(y,p).statistic),mse=float(np.mean((y-p)**2)))


def fit(name,X,y,tr,va,te):
    best=None
    for alpha in [0.1,1,10,100,1000,10000]:
        model=make_pipeline(StandardScaler(with_mean=not sparse.issparse(X)),Ridge(alpha=alpha,solver='lsqr',tol=1e-6))
        model.fit(X[tr],y[tr]); score=float(np.mean((y[va]-model.predict(X[va]))**2))
        if best is None or score<best[0]: best=(score,alpha,model)
    # Do not mine motifs / refit on validation; protocol is conservative and symmetric.
    res=dict(model=name,n_features=X.shape[1],alpha=best[1],validation_mse=best[0],**metrics(y[te],best[2].predict(X[te])))
    print(json.dumps(res),flush=True);return res


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('data');ap.add_argument('--out',default='dream_pilot.json');ap.add_argument('--seed',type=int,default=1729);ap.add_argument('--threads',type=int,default=4);a=ap.parse_args()
    t=time.monotonic();seq,y=load(a.data);x=onehot(seq)
    rc=lambda s:s.translate(str.maketrans('ACGT','TGCA'))[::-1]
    groups=np.array([min(s,rc(s)) for s in seq]); trval,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=a.seed).split(seq,groups=groups));tr0,va0=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=a.seed+1).split(seq[trval],groups=groups[trval]));tr,va=trval[tr0],trval[va0]
    assert len(set(groups[tr])&set(groups[te]))==len(set(groups[tr])&set(groups[va]))==len(set(groups[te])&set(groups[va]))==0
    print('split',len(tr),len(va),len(te),flush=True)
    mono=kmers(x,1); res=[fit('mononucleotide',mono,y,tr,va,te)]
    for k in [3,5]: res.append(fit(f'all_kmers_1_to_{k}',kmers(x,k),y,tr,va,te))
    ps,info=motifs(seq,y,tr,a.threads); print('motifs',info,flush=True)
    if ps:
        F=np.column_stack([mono.toarray(),features(x,ps)])
        res.append(fit('feature_first_PWMs_plus_mono',F,y,tr,va,te))
    report=dict(seed=a.seed,n_train=len(tr),n_validation=len(va),n_test=len(te),n_motifs=len(ps),motifs=info,results=res,seconds=time.monotonic()-t)
    Path(a.out).write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
