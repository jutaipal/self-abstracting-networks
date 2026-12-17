"""R012: conditional paired sequence enrichment; NOT quantitative transcriptional synergy."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[v]='2'
import csv,json,itertools,pathlib
import numpy as np
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score
import umap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=pathlib.Path(__file__).parent
OUT=HERE/'sahu_r012';OUT.mkdir(exist_ok=True)
SEED=9100
def write(name,rows):
    if rows:
        with open(OUT/name,'w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def encode(ss):
    return np.array([[{'A':0,'C':1,'G':2,'T':3}[c] for c in s] for s in ss],np.int8)
def sites(X,m):
    a=np.maximum(np.array(m['counts'],float),0)+.5
    w=np.log2(4*a/a.sum(0));L=w.shape[1];best=np.full(len(X),-np.inf)
    h=np.zeros((len(X),X.shape[1]-L+1),bool)
    for i in range(h.shape[1]):
        t=X[:,i:i+L];v=np.maximum(w[t,np.arange(L)].sum(1),w[3-t[:,::-1],np.arange(L)].sum(1))
        best=np.maximum(best,v);h[:,i]=v>=m['threshold']-1e-10
    return best,h,L
def kmer(X,k):
    q=np.zeros((len(X),4**k),np.float32);powers=4**np.arange(k-1,-1,-1)
    for i in range(X.shape[1]-k+1):
        a=X[:,i:i+k];q[np.arange(len(X)),np.minimum(a@powers,(3-a[:,::-1])@powers)]+=1
    return q
def grammar(S,ids):
    cols=[];keys=[];co=[]
    for i,j in itertools.combinations_with_replacement(ids,2):
        _,a,L=S[i];_,b,M=S[j]
        co.append((a.any(1)&b.any(1)) if i!=j else a.sum(1)>1)
        z=[]
        for g in range(21):
            n=min(a.shape[1],b.shape[1]-L-g)
            h=np.any(a[:,:n]&b[:,L+g:L+g+n],axis=1)
            n=min(b.shape[1],a.shape[1]-M-g)
            h|=np.any(b[:,:n]&a[:,M+g:M+g+n],axis=1)
            z.append(h)
            if g<=10:cols.append(h);keys.append((i,j,g,g))
        for lo,hi in [(0,2),(3,5),(6,10),(11,20),(0,20)]:
            cols.append(np.any(z[lo:hi+1],axis=0));keys.append((i,j,lo,hi))
    return np.column_stack(co).astype(np.float32),np.column_stack(cols).astype(np.float32),keys
def diff(x):
    a,b=np.split(x,2);return a-b
def model(D,C=1):
    return LogisticRegression(C=C,fit_intercept=False,max_iter=400,solver='lbfgs').fit(np.vstack([D,-D]),np.r_[np.ones(len(D)),np.zeros(len(D))])
def test(B,F):
    # Approximate efficient score test with independently refitted nuisance model.
    # All pairs are oriented signal minus shuffle, use symmetric logistic likelihood.
    m=model(B);p=expit(B@m.coef_[0]);w=np.maximum(p*(1-p),1e-8)
    G=B.T@(w[:,None]*B);rhs=B.T@(w[:,None]*F)
    coef=np.linalg.pinv(G,rcond=1e-7)@rhs
    R=F-B@coef;u=R*(1-p)[:,None]
    score=u.sum(0);v=np.sum((u-u.mean(0))**2,axis=0)
    valid=(np.count_nonzero(F,axis=0)>=20)&(v>1e-8)&(np.sum(w[:,None]*R*R,axis=0)>1e-6)
    z=np.divide(score,np.sqrt(v),out=np.zeros_like(score),where=valid)
    pv=2*norm.sf(abs(z));pv[~valid]=1
    return z,pv
def holm(p):
    ok=np.zeros(len(p),bool)
    for k,i in enumerate(np.argsort(p)):
        if p[i]>.05/(len(p)-k):break
        ok[i]=True
    return ok
def ap(z):
    y=np.r_[np.ones(len(z)//2),np.zeros(len(z)//2)]
    ids=NearestNeighbors(n_neighbors=20).fit(z).kneighbors(return_distance=False)
    return float(average_precision_score(y,y[ids].mean(1)))
def metrics(m,D):
    z=D@m.coef_[0]
    return dict(pair_logloss=float(np.logaddexp(0,-z).mean()),pair_accuracy=float((z>0).mean()+.5*(z==0).mean()))
def main():
    cat=json.loads((HERE/'sahu_r011/motifs.json').read_text())
    cat=[m for m in cat if m['confirmed']]
    # Retain gapped PWMs in nuisance. Only ungapped seeds become elementary
    # grammar parents; avoids recursively treating already gapped features as monomers.
    ids=[i for i,m in enumerate(cat) if 'n' not in m['seed'].lower()]
    with open(HERE/'sahu_r011/splits.tsv') as f:raw=list(csv.DictReader(f,delimiter='\t'))
    sets=[]
    for name in ['discover','confirm','evaluate']:
        x=[r['sequence'] for r in raw if r['split']==name and r['label']=='1']
        y=[r['sequence'] for r in raw if r['split']==name and r['label']=='0']
        assert len(x)==len(y) and all(sorted(a)==sorted(b) or sorted(a)==sorted(b.translate(str.maketrans('ACGT','TGCA'))) for a,b in zip(x,y))
        sets.append(encode(x+y))
    banks=[];bg=[]
    for j,X in enumerate(sets):
        S=[sites(X,m) for m in cat]
        if j==0:bg=[np.sort(s[0][len(X)//2:]) for s in S]
        F=np.column_stack([-np.log10((1+len(b)-np.searchsorted(b,s[0],side='left'))/(1+len(b))) for s,b in zip(S,bg)])
        counts=np.column_stack([s[1].sum(1) for s in S])
        co,gram,keys=grammar(S,ids)
        nuisance=np.column_stack([F,counts,co]).astype(np.float64)
        composition=np.column_stack([kmer(X,k) for k in (2,3)]).astype(np.float64)
        banks.append((F,nuisance,composition,gram))
    # Fixed feature scaling from discovery; no outcome-driven evaluation tuning.
    def scaled(seq):
        scale=np.maximum(seq[0].std(0),.05)
        return [v/scale for v in seq]
    B=scaled([b[1] for b in banks]);C=scaled([b[2] for b in banks]);F=[b[3] for b in banks]
    rows=[];details=[];coords=[];masks={}
    for mode in ('motif','motif_plus_composition'):
        N=B if mode=='motif' else [np.column_stack([b,c]) for b,c in zip(B,C)]
        D=[diff(x) for x in N];G=[diff(x).astype(float) for x in F]
        za,pa=test(D[0],G[0]);zb,pb=test(D[1],G[1])
        shortlist=np.flatnonzero(pa<.01);acc=np.zeros(len(keys),bool)
        acc[shortlist]=holm(pb[shortlist])&(za[shortlist]*zb[shortlist]>0)
        masks[mode]=acc
        for k,(i,j,lo,hi) in enumerate(keys):
            details.append(dict(nuisance=mode,motif1=cat[i]['seed'],motif2=cat[j]['seed'],gap_lo=lo,gap_hi=hi,discover_discordant=int(np.count_nonzero(G[0][:,k])),confirm_discordant=int(np.count_nonzero(G[1][:,k])),z_discover=za[k],p_discover=pa[k],z_confirm=zb[k],p_confirm=pb[k],accepted=int(acc[k])))
        write('candidate_tests.tsv',details)
        for label,keep in [('baseline',np.zeros(len(keys),bool)),('confirmed',acc),('all_ridge',np.ones(len(keys),bool))]:
            # Fit after screening; fixed ridge C=1, grammar binary, not inverse-variance weighted.
            X=[np.column_stack([d,g[:,keep]]) for d,g in zip(D,G)]
            m=model(np.vstack(X[:2]));met=metrics(m,X[2])
            rows.append(dict(nuisance=mode,method=label,selected=int(keep.sum()),**met))
        write('prediction.tsv',rows)
        print(mode,'tested',len(keys),'shortlist',len(shortlist),'accepted',acc.sum(),flush=True)
    # No evaluation labels used in map construction; geometry is supervised on
    # independent discovery/confirmation. Include full score baseline as control.
    f0=banks[0][0];f=banks[2][0];scale=np.maximum(f0.std(0),.05)
    acc=masks['motif_plus_composition']
    maps={'motif':f,'motif_scaled':f/scale}
    if acc.any():maps['augmented']=np.column_stack([f,F[2][:,acc]])
    ka=kmer(sets[0],5);kc=kmer(sets[2],5)
    ka=ka/np.maximum(np.linalg.norm(ka,axis=1,keepdims=True),1e-8)
    kc=kc/np.maximum(np.linalg.norm(kc,axis=1,keepdims=True),1e-8)
    svd=TruncatedSVD(30,random_state=SEED).fit(ka);maps['kmer']=svd.transform(kc)
    scores=[];fig,axs=plt.subplots(1,len(maps),figsize=(4*len(maps),4),squeeze=False)
    for ax,(name,v) in zip(axs.ravel(),maps.items()):
        z=umap.UMAP(n_neighbors=20,min_dist=.25,random_state=SEED,n_jobs=1).fit_transform(v)
        scores.append(dict(method=name,dimensions=v.shape[1],full_ap=ap(v),map_ap=ap(z)))
        y=np.r_[np.ones(len(v)//2),np.zeros(len(v)//2)]
        ax.scatter(*z.T,c=y,s=4,cmap='coolwarm',alpha=.6);ax.set_title(name);ax.set_xticks([]);ax.set_yticks([])
        coords.extend(dict(method=name,row=i,label=int(y[i]),x=float(a),y=float(b)) for i,(a,b) in enumerate(z))
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=150)
    write('geometry.tsv',scores);write('coordinates.tsv',coords)
    (OUT/'catalogue.json').write_text(json.dumps(dict(parent_seeds=[cat[i]['seed'] for i in ids],keys=keys,confirmed={k:np.flatnonzero(v).tolist() for k,v in masks.items()}),indent=2))
if __name__=='__main__':main()
