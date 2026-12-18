"""Controlled leakage and family memorisation; known-PWM stress test."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from scipy.special import expit
from numpy.lib.stride_tricks import sliding_window_view


def run(seed, audit_dir=None):
    r=np.random.default_rng(seed); d=24; L=100; K=9; n=1800
    motifs=r.integers(0,4,(d,K)); pwm=np.full((d,K,4),.025)
    for j in range(d):
        for k,b in enumerate(motifs[j]): pwm[j,k,b]=.925
        for k in r.choice(K,2,replace=False):
            b=motifs[j,k]; a=(b+r.integers(1,4))%4
            pwm[j,k]=.025; pwm[j,k,b]=.55; pwm[j,k,a]=.4
    w=np.log(pwm/pwm.max(2,keepdims=True)); beta=r.choice([-1.,1.],d)*r.uniform(2,4,d); beta[5::6]=0
    p=.6*np.arange(1,d+1)**-1.15+.007
    def sample(j): return np.array([r.choice(4,p=v) for v in pwm[j]])
    def gen(n):
        x=r.integers(0,4,(n,L),dtype=np.int8)
        for i in range(n):
            hits=np.flatnonzero(r.random(d)<p); slots=r.permutation(10)
            for j,s in zip(hits,slots):
                v=sample(j); x[i,10*s:10*s+K]=v if r.random()<.5 else 3-v[::-1]
        return x
    def affinity(x):
        a=sliding_window_view(x,K,axis=1); rc=3-a[:,:,::-1]
        return np.column_stack([np.exp(np.maximum(w[j,np.arange(K),a].sum(-1).max(1),w[j,np.arange(K),rc].sum(-1).max(1))) for j in range(d)])
    x=gen(n); v=gen(400); t=gen(500); perm=r.permutation(n); vi=perm[:400]; ti=perm[400:800]
    def copies(ids):
        a=x[ids].copy()
        for row in a:
            pos=r.choice(L,4,replace=False); row[pos]=(row[pos]+r.integers(1,4,4))%4
        return a
    vl=copies(vi); tl=copies(ti)
    a=gen(d*32); b=a.copy()
    for i in range(len(b)):
        j=i//32; pos=r.integers(0,L-K+1); b[i,pos:pos+K]=sample(j)
    raw={'train':x,'val_clean':v,'val_leak':vl,'test_clean':t,'test_leak':tl,'int0':a,'int1':b}
    A={k:affinity(q) for k,q in raw.items()}; true={k:q@beta for k,q in A.items()}
    # A family feature is assigned by sequence similarity, not by family labels.
    hit={}; sim={}; ambiguous={}
    for k,q in raw.items():
        if k=='train': hit[k]=np.arange(n); sim[k]=np.ones(n); ambiguous[k]=0; continue
        distances=cdist(q,x,'hamming'); best=distances.argmin(1); score=1-distances[np.arange(len(q)),best]
        hit[k]=np.where(score>=.8,best,-1); sim[k]=score; ambiguous[k]=int(np.sum((distances<=.2).sum(1)>1))
    assert np.array_equal(hit['val_leak'],vi) and np.array_equal(hit['test_leak'],ti)
    eps={k:r.normal(0,2,len(q)) for k,q in raw.items() if not k.startswith('int')}
    family=r.normal(0,1,n); f={'train':family,'val_leak':family[vi],'test_leak':family[ti],'val_clean':r.normal(size=len(v)),'test_clean':r.normal(size=len(t))}
    X=A['train']; mean=X.mean(0); Z=X-mean; gram=Z.T@Z; I=np.eye(d)
    td=(true['int1']-true['int0']).reshape(d,32); active=np.flatnonzero(beta!=0); rare=active[-5:]; null=np.flatnonzero(beta==0)
    rows=[]; start=time.perf_counter()
    for sd in [0.,4.]:
        y={k:true[k]+eps[k]+sd*f[k] for k in eps}; ym=y['train'].mean(); target=y['train']-ym
        candidates={}
        def add(name,lam,memory):
            coef=solve(gram+lam*I,Z.T@target,assume_a='pos'); intercept=ym-mean@coef
            residue=y['train']-(X@coef+intercept)
            pred={}
            for k,M in A.items():
                ids=hit[k]; mem=np.where(ids>=0,residue[np.maximum(ids,0)],0) if memory else 0
                pred[k]=M@coef+intercept+mem
            delta=(pred['int1']-pred['int0']).reshape(d,32); ratio=delta.mean(1)/np.where(abs(td.mean(1))>1e-12,td.mean(1),np.nan)
            recovery=(ratio>=.5)&(ratio<=1.5)
            def mse(k):return float(np.mean((pred[k]-y[k])**2))
            q=dict(parameter=lam,memory=memory,val_clean=mse('val_clean'),val_leak=mse('val_leak'),test_clean=mse('test_clean'),test_leak=mse('test_leak'),clean_excess=float(np.mean((pred['test_clean']-true['test_clean'])**2)),leak_excess=float(np.mean((pred['test_leak']-true['test_leak'])**2)),train_mse=mse('train'),train_noise_tracking=float(np.mean((pred['train']-true['train'])*(y['train']-true['train']))),recovery=int(recovery[active].sum()),rare_recovery=int(recovery[rare].sum()),rare_ratio=float(np.mean(ratio[rare])),null_mse=float(np.mean((delta[null]-td[null])**2)),ratios=[float(v) if np.isfinite(v) else None for v in ratio],coefs=coef.tolist())
            candidates.setdefault(name,[]).append(q)
        for lam in [.5,2,8,32]:
            add('motif_only',lam,False); add('motif_first',lam,True)
        for c in [.5,2,8,32,128,512]: add('joint_interpolator',c,True)
        # Motif-first may retain no residual; include exactly the same frozen motif-only fits.
        candidates['motif_first']+=candidates['motif_only']
        for method,cs in candidates.items():
            for val in ['val_clean','val_leak']:
                q=min(cs,key=lambda q:q[val]); rows.append(dict(family_sd=sd,method=method,selection=val,**q))
        rows.append(dict(family_sd=sd,method='candidate_grid',candidates=candidates))
    audit=None
    if audit_dir:
        out=Path(audit_dir); out.mkdir(parents=True,exist_ok=True)
        # Select training parents whose copies appear in near validation, so positives are known.
        ids=np.r_[vi[:100],perm[800:900]]; train=x[ids]; query=np.r_[v[:100],vl[:100]]
        def fasta(path,arr,prefix):
            path.write_text(''.join(f'>{prefix}{i}\n'+''.join('ACGT'[int(b)] for b in row)+'\n' for i,row in enumerate(arr)))
        fasta(out/'train.fa',train,'train_'); fasta(out/'query.fa',query,'query_')
        # Save full splits as well, for an external full hashFrag run.
        for k,q in raw.items(): fasta(out/(k+'_full.fa'),q,k+'_')
        audit={'train':200,'query':200,'known_near':100,'known_novel':100}
    return dict(seed=seed,active=active.tolist(),rare=rare.tolist(),beta=beta.tolist(),support=(X>.3).sum(0).tolist(),hits={k:int(np.sum(v>=0)) for k,v in hit.items()},max_similarity={k:float(v.max()) for k,v in sim.items()},ambiguous=ambiguous,rows=rows,audit=audit,fit_seconds=time.perf_counter()-start)

if __name__=='__main__':
    seed=int(sys.argv[1]); d=run(seed,'audit' if seed==43001 else None)
    Path(f'results_{seed}.json').write_text(json.dumps(d,indent=2)+'\n')
    for q in d['rows']:
        if 'selection' in q: print(q['family_sd'],q['method'],q['selection'],q['parameter'],q['memory'],*(round(q[k],4) for k in ['clean_excess','test_leak','rare_ratio','rare_recovery','train_noise_tracking']),flush=True)
