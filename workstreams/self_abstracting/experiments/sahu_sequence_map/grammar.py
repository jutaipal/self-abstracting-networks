"""R010: discover spacing grammar using previously learned motifscan PWMs.
Synthetic independent continuous activity experiment; no Sahu sequence claim."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[v]='2'
import csv,json,itertools,pathlib,sys
import numpy as np
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score
import umap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=pathlib.Path(__file__).parent
OUT=HERE/'grammar_r010'
OUT.mkdir(exist_ok=True)
WORDS=['CCGGAAGT','TGACTCA','CAGGTGGC','CACGTG','GGGCGGG']
# Two grammar rules with ranges, plus a matched no-grammar control.
RULES=[(0,1,3,5),(2,3,7,9)]
def generate(seed,n,null):
    r=np.random.default_rng(seed)
    X=r.integers(0,4,(n,170),dtype=np.int8);truth=np.zeros((n,2),bool)
    main=np.zeros((n,5),bool)
    for i in range(n):
        k=r.choice([0,1,2],p=[.12,.28,.60])
        if k==0:continue
        if k==1:ids=[int(r.integers(5))]
        else:ids=r.choice(5,2,replace=False).tolist()
        gap=int(r.integers(11))
        words=[np.array(['ACGT'.index(c) for c in WORDS[j]],np.int8) for j in ids]
        # Fixed independent random single-base variation (not sampled from fitted PWMs).
        for w in words:
            if r.random()<.12:
                j=int(r.integers(len(w)));w[j]=(w[j]+int(r.integers(1,4)))%4
        p=int(r.integers(5,130))
        X[i,p:p+len(words[0])]=words[0]
        if k==2:
            q=p+len(words[0])+gap;X[i,q:q+len(words[1])]=words[1]
            for j,(a,b,lo,hi) in enumerate(RULES):
                truth[i,j]=set(ids)=={a,b} and lo<=gap<=hi
        main[i,ids]=1
        if r.random()<.5:X[i]=3-X[i,::-1]
    gc=((X==1)|(X==2)).mean(1)
    mu=main@np.array([.9,.7,1.1,.5,.4])+2*(gc-.5)
    if not null:mu=mu+truth@np.array([2.0,2.0])
    y=mu+r.normal(0,1,n)
    return X,y,mu,truth,main
def site(X,m,exact=False):
    a=np.maximum(np.array(m['counts'],float),0)+.5
    L=a.shape[1];p=a/a.sum(0);w=np.log2(4*p);cons=p.argmax(0)
    out=np.zeros((len(X),X.shape[1]-L+1),bool)
    for i in range(out.shape[1]):
        t=X[:,i:i+L];rc=3-t[:,::-1]
        if exact:out[:,i]=np.all(t==cons,axis=1)|np.all(rc==cons,axis=1)
        else:
            out[:,i]=(w[t,np.arange(L)].sum(1)>=m['threshold']-1e-10)|(w[rc,np.arange(L)].sum(1)>=m['threshold']-1e-10)
    return out,L
def bank(X,cat,exact=False):
    S=[site(X,m,exact) for m in cat]
    mono=np.stack([a.sum(1) for a,L in S],axis=1).astype(float)
    cols=[];keys=[];co=[]
    for i,j in itertools.combinations_with_replacement(range(len(S)),2):
        a,L=S[i];b,M=S[j]
        z=[]
        for g in range(11):
            n=min(a.shape[1],b.shape[1]-L-g)
            h=np.any(a[:,:n]&b[:,L+g:L+g+n],axis=1)
            n=min(b.shape[1],a.shape[1]-M-g)
            h |=np.any(b[:,:n]&a[:,M+g:M+g+n],axis=1)
            z.append(h)
            cols.append(h);keys.append((i,j,g,g))
        for g in range(9):
            cols.append(np.any(z[g:g+3],axis=0));keys.append((i,j,g,g+2))
        co.append((mono[:,i]>0)&(mono[:,j]>0) if i!=j else mono[:,i]>1)
    gc=((X==1)|(X==2)).mean(1)
    base=np.column_stack([np.ones(len(X)),gc,mono,np.array(co).T])
    return base,np.array(cols).T.astype(float),keys,mono
def tests(B,F,y):
    # Residualize both response and each tested candidate against nuisance.
    # HC1 robust partial coefficient SE; approximate, not exact inference
    # when motif detection/nuisance model are imperfect.
    u,s,_=np.linalg.svd(B,full_matrices=False)
    Q=u[:,s>s[0]*1e-9]
    r=y-Q@(Q.T@y);V=F-Q@(Q.T@F)
    ss=np.sum(V*V,axis=0);valid=(F.sum(0)>=8)&(ss>1e-7)
    beta=np.divide(V.T@r,ss,out=np.zeros(len(ss)),where=valid)
    err=r[:,None]-V*beta
    vv=np.sum(V*V*err*err,axis=0)*len(y)/max(1,len(y)-Q.shape[1]-1)
    z=np.divide(beta*ss,np.sqrt(vv),out=np.zeros(len(ss)),where=valid&(vv>0))
    p=2*norm.sf(abs(z));p[~valid]=1
    return beta,p
def holm(p):
    ok=np.zeros(len(p),bool)
    for k,i in enumerate(np.argsort(p)):
        if p[i]>.05/(len(p)-k):break
        ok[i]=True
    return ok
def fitpred(A,C,y,mu):
    m=Ridge(alpha=1,fit_intercept=False).fit(A,y)
    return float(np.mean((m.predict(C)-mu)**2))
def retrieval(z,truth):
    idx=NearestNeighbors(n_neighbors=20).fit(z).kneighbors(return_distance=False)
    return [float(average_precision_score(y,y[idx].mean(1))) for y in truth.T]
def write(name,rows):
    if rows:
        with open(OUT/name,'w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def main():
    cat=[m for m in json.loads((HERE/'smoke_inclusive/motifs.json').read_text()) if m['confirmed']]
    # Keep every previously accepted PWM, including the gapped candidate.
    rows=[];details=[];coordinates=[]
    for seed,null in [(9200,False),(9201,False),(9202,False),(9203,True)]:
        data=[generate(seed*10+j,5000 if j<2 else 2500,null) for j in range(3)]
        np.savez_compressed(OUT/f'data_{seed}.npz',**{f'{k}_{j}':v for j,d in enumerate(data) for k,v in zip(['X','y','mu','truth','main'],d)})
        for exact in [False,True]:
            banks=[bank(d[0],cat,exact) for d in data]
            A,F,keys,mono=banks[0];B,G,_,_=banks[1];C,H,_,monoc=banks[2]
            ba,pa=tests(A,F,data[0][1]);bb,pb=tests(B,G,data[1][1])
            single=np.array([lo==hi for i,j,lo,hi in keys]);window=~single
            # One independent Holm family over all shortlisted single and pooled gaps.
            ids=np.flatnonzero(pa<.01);acc=np.zeros(len(keys),bool)
            acc[ids]=holm(pb[ids])&(ba[ids]*bb[ids]>0)
            for k,(i,j,lo,hi) in enumerate(keys):
                details.append(dict(seed=seed,null=int(null),bank='exact' if exact else 'PWM',motif1=cat[i]['seed'],motif2=cat[j]['seed'],gap_lo=lo,gap_hi=hi,discovery_n=int(F[:,k].sum()),confirm_n=int(G[:,k].sum()),eval_n=int(H[:,k].sum()),beta_discover=ba[k],p_discover=pa[k],beta_confirm=bb[k],p_confirm=pb[k],accepted=int(acc[k])))
            for mode,keep in [('monomers',np.zeros(len(keys),bool)),('confirmed_single',acc&single),('confirmed_windows',acc&window),('confirmed_all',acc),('all_ridge',np.ones(len(keys),bool))]:
                # Refit on discovery plus confirmation; eval untouched.
                tr=np.vstack([np.column_stack([A,F[:,keep]]),np.column_stack([B,G[:,keep]])])
                te=np.column_stack([C,H[:,keep]])
                risk=fitpred(tr,te,np.r_[data[0][1],data[1][1]],data[2][2])
                # Graph geometry uses counts and supported spacing indicators, not labels.
                f=np.column_stack([monoc,H[:,keep]])
                aps=retrieval(f,data[2][3])
                row=dict(seed=seed,null=int(null),bank='exact' if exact else 'PWM',method=mode,selected=int(keep.sum()),excess_mse=risk,full_rule1_ap=aps[0],full_rule2_ap=aps[1],map_rule1_ap='',map_rule2_ap='')
                if not exact and mode in ('monomers','confirmed_all') and seed==9200:
                    z=umap.UMAP(n_neighbors=20,min_dist=.25,random_state=seed,n_jobs=1).fit_transform(f)
                    ap=retrieval(z,data[2][3]);row.update(map_rule1_ap=ap[0],map_rule2_ap=ap[1])
                    coordinates.extend(dict(method=mode,row=i,x=float(u),y=float(v),rule1=int(t[0]),rule2=int(t[1])) for i,((u,v),t) in enumerate(zip(z,data[2][3])))
                rows.append(row)
            write('metrics.tsv',rows);write('candidate_tests.tsv',details);write('coordinates.tsv',coordinates)
            print(seed,null,'exact',exact,'accepted',int(acc.sum()),flush=True)
    if coordinates:
        fig,axs=plt.subplots(2,2,figsize=(10,8))
        for col,mode in enumerate(('monomers','confirmed_all')):
            d=[r for r in coordinates if r['method']==mode];z=np.array([[r['x'],r['y']] for r in d])
            for j in range(2):
                t=np.array([r[f'rule{j+1}'] for r in d],bool);ax=axs[j,col]
                ax.scatter(*z[~t].T,s=4,c='#aab4bf',alpha=.4);ax.scatter(*z[t].T,s=16,c='#b82b43',alpha=.9)
                ax.set_title(mode+' | rule '+str(j+1));ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle('Synthetic grammar | planted spacing mechanism in red');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=150)
if __name__=='__main__':main()
