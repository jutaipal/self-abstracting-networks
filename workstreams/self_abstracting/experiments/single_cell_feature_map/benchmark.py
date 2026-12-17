"""R008: depth-stratified feature-first maps on paired PBMC multiome.
Cell labels are used only after all representations have been constructed.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='2'
import argparse, csv, hashlib, json, pathlib, sys
import numpy as np
import scipy.sparse as sp
from scipy.stats import norm
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score
from sklearn.manifold import trustworthiness
import anndata as ad
import umap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def write(path,rows):
    if not rows:return
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

def hashfile(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def norm_rna(x,depth):
    z=x.multiply((1e4/np.maximum(depth,1))[:,None]).tocsr()
    z.data=np.log1p(z.data)
    return z

def tfidf(x,df):
    z=x.astype(np.float32).copy();z.data[:]=1
    n=np.asarray(z.sum(1)).ravel()
    z=z.multiply((1e4/np.maximum(n,1))[:,None]).multiply(df).tocsr()
    z.data=np.log1p(z.data)
    return z

def strata(depth,cuts):
    return np.searchsorted(cuts,np.log1p(depth),side='right')

def pair_stats(x,s):
    # Stratified fixed-margin covariance score. Hypergeometric variance
    # per stratum; normal approximation, only variance >= 5 tested.
    d=x.shape[1];num=np.zeros((d,d),np.float64);var=np.zeros_like(num);den=np.zeros_like(num)
    ss=np.zeros(d)
    for k in np.unique(s):
        a=x[s==k].astype(np.float32);n=len(a)
        if n<2:continue
        t=a.sum(0,dtype=np.float64);v=t*(n-t)
        num+=a.T@a-np.outer(t,t)/n
        var+=np.outer(v,v)/(n*n*(n-1))
        ss+=v/n
    z=(num-.5)/np.sqrt(np.maximum(var,1e-12))
    r=num/np.sqrt(np.maximum(np.outer(ss,ss),1e-12))
    p=norm.sf(z);p[var<5]=1
    np.fill_diagonal(p,1);np.fill_diagonal(r,0)
    return p,r

def many_stats(h,x,s):
    # fixed composite per candidate, self excluded by caller.
    h=h.astype(np.float64);x=x.astype(np.float64)
    num=np.zeros(x.shape[1]);var=num.copy()
    for k in np.unique(s):
        a=h[s==k];b=x[s==k];n=len(a)
        if n<2:continue
        t=a.sum();u=b.sum(0)
        num+=a@b-t*u/n
        var+=t*(n-t)*u*(n-u)/(n*n*(n-1))
    p=norm.sf((num-.5)/np.sqrt(np.maximum(var,1e-12)));p[var<5]=1
    return p

def holm(p):
    p=np.asarray(p);a=np.zeros(len(p),bool)
    for i,j in enumerate(np.argsort(p)):
        if p[j]>.05/(len(p)-i):break
        a[j]=True
    return a

def discover(a,b,sa,sb,mod):
    p,r=pair_stats(a,sa)
    mask=(p<1e-5)&(r>(.10 if mod=='rna' else .06))
    adj=[set(np.flatnonzero(row).tolist()) for row in mask]
    left=set(range(a.shape[1]));cores=[]
    # Distinct candidate cores. Highest connectivity first; choose
    # a clique of up to 6 members, no known biology used.
    while left and len(cores)<120:
        u=max(sorted(left),key=lambda j:len(adj[j]&left))
        g=[u];cand=adj[u]&left
        while cand and len(g)<6:
            v=max(sorted(cand),key=lambda j:(len(adj[j]&cand),r[u,j]))
            g.append(v);cand &= adj[v]
        left.difference_update(g)
        if len(g)>=2:cores.append(g)
    tests=[]
    for k,g in enumerate(cores):
        root=g[0]
        # Independent confirmation of core-anchor associations.
        for j in g[1:]:
            tests.append((k,j,'core',float(p[root,j]),float(many_stats(b[:,root],b[:,[j]],sb)[0])))
        # At least half the core detected: robust to ATAC sparsity.
        # Only non-core candidates tested against composite.
        ha=a[:,g].sum(1)>=max(1,int(np.ceil(len(g)/2)))
        hb=b[:,g].sum(1)>=max(1,int(np.ceil(len(g)/2)))
        for kind,h1,h2 in [('aggregate',ha,hb),('single',a[:,root],b[:,root])]:
            pv=many_stats(h1,a,sa)
            ids=np.flatnonzero(pv<1e-5);ids=np.array([j for j in ids if j not in g],dtype=int)
            if not len(ids):continue
            q=many_stats(h2,b[:,ids],sb)
            for j,qq in zip(ids,q):tests.append((k,int(j),kind,float(pv[j]),float(qq)))
    acc=holm([t[4] for t in tests])
    base=[{g[0]} for g in cores];agg=[set() for g in cores];single=[set() for g in cores]
    for (k,j,kind,_,__),ok in zip(tests,acc):
        if ok: {'core':base,'aggregate':agg,'single':single}[kind][k].add(j)
    ids=[k for k,g in enumerate(base) if len(g)>=2]
    base2=[sorted(base[k]) for k in ids]
    # Never discard independently supported core when expansion fails.
    # Limit large expanded sets? No: retain all confirmed associations.
    return base2,[sorted(base[k]|agg[k]) for k in ids],[sorted(base[k]|single[k]) for k in ids],cores,tests,acc.tolist(),ids

def module_scores(a,x,sa,sx,groups):
    # Depth-adjusted score: each binary indicator minus its discovery
    # stratum mean. Raw continuous residual mean, no causal claim.
    a=a.astype(np.float32);x=x.astype(np.float32)
    for k in np.unique(sa):
        mu=a[sa==k].mean(0);a[sa==k]-=mu;x[sx==k]-=mu
    return np.column_stack([a[:,g].mean(1) for g in groups]),np.column_stack([x[:,g].mean(1) for g in groups])

def balanced(a,x):
    s=1/np.maximum(a.std(0),.02);s/=s.min();return x*np.minimum(s,3)

def reduced(z,n=30,seed=8100,svd=False,fit=None):
    if fit is None:fit=z
    if svd:
        m=TruncatedSVD(min(n,fit.shape[1]-1),random_state=seed).fit(fit);return m.transform(z)
    m=PCA(min(n,fit.shape[1],fit.shape[0]),random_state=seed).fit(fit);return m.transform(z)

def layout(x,seed):
    return umap.UMAP(n_neighbors=20,min_dist=.25,metric='euclidean',random_state=seed,n_jobs=1).fit_transform(x)

def evaluate(z,y):
    idx=NearestNeighbors(n_neighbors=20).fit(z).kneighbors(return_distance=False)
    classes,labels=np.unique(y,return_inverse=True)
    truth=np.eye(len(classes),dtype=np.int8)[labels]
    score=truth[idx].mean(1);cnt=truth.sum(0);valid=cnt>=5
    ap=np.array([average_precision_score(truth[:,j],score[:,j]) for j in range(len(classes))])
    rare=valid&(cnt/len(y)<.02)
    return dict(macro_ap=float(ap[valid].mean()),rare_ap=float(ap[rare].mean()) if rare.any() else None,
                accuracy=float((score.argmax(1)==labels).mean())),[dict(label=str(c),n=int(n),ap=float(v)) for c,n,v in zip(classes,cnt,ap)]

def main():
    p=argparse.ArgumentParser();p.add_argument('--modality',choices=['rna','atac'],required=True);p.add_argument('--input',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=8100);args=p.parse_args()
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    adata=ad.read_h5ad(args.input);adata=adata[np.argsort(adata.obs_names)].copy()
    X=sp.csr_matrix(adata.X,dtype=np.float32);depth=np.asarray(X.sum(1)).ravel()
    if X.data.min()<0 or np.max(np.abs(X.data-np.rint(X.data)))>1e-4:raise ValueError('Expected raw counts')
    n,d=X.shape;rng=np.random.default_rng(args.seed);ix=rng.permutation(n);ia,ib,it=ix[:4000],ix[4000:7000],ix[7000:]
    if len(it)<100:raise ValueError('Too few evaluation cells')
    cuts=np.quantile(np.log1p(depth[ia]),[.2,.4,.6,.8]);s=strata(depth,cuts)
    det=np.asarray((X[ia]>0).mean(0)).ravel()
    eligible=(det>=.015)&(det<=.95)
    if args.modality=='rna':
        z=norm_rna(X,depth);m=np.asarray(z[ia].mean(0)).ravel();v=np.asarray(z[ia].power(2).mean(0)).ravel()-m*m
        rank=np.argsort(-(v/np.maximum(m,.1)))
        ids=rank[eligible[rank]][:2500];standard=ids
        A=z[ia][:,standard].toarray();T=z[it][:,standard].toarray()
        ref=reduced(T,fit=A)
        stdname='RNA_log_PCA30'
    else:
        rank=np.argsort(-det);ids=rank[eligible[rank]][:3000];standard=rank[det[rank]>=.005][:20000]
        idf=np.log1p(len(ia)/np.maximum(1,np.asarray((X[ia][:,standard]>0).sum(0)).ravel()))
        A=tfidf(X[ia][:,standard],idf);T=tfidf(X[it][:,standard],idf)
        ref0=reduced(T,n=31,fit=A,svd=True)
        # Standard LSI convention: remove component most correlated with log depth.
        corr=np.abs(np.corrcoef(ref0.T,np.log1p(depth[it]))[-1,:-1])
        ref=np.delete(ref0,int(np.nanargmax(corr)),axis=1)
        stdname='ATAC_TFIDF_LSI30'
    var=np.asarray(adata.var_names)[ids].astype(str)
    a=(X[ia][:,ids]>0).toarray();b=(X[ib][:,ids]>0).toarray();x=(X[it][:,ids]>0).toarray()
    sa,sb,sx=s[ia],s[ib],s[it]
    base,agg,single,cores,tests,accept,core_ids=discover(a,b,sa,sb,args.modality)
    info=dict(modality=args.modality,source_sha256=hashfile(args.input),shape=[n,d],seed=args.seed,splits=[len(ia),len(ib),len(it)],depth_cuts=cuts.tolist(),candidate_names=var.tolist(),standard_features=np.asarray(adata.var_names)[standard].astype(str).tolist(),base=base,aggregate=agg,single=single,cores=cores,core_ids=core_ids,tests=tests,accepted=accept)
    (out/'catalogue.json').write_text(json.dumps(info,default=lambda v:v.item()))
    print(args.modality,'shape',X.shape,'candidates',len(ids),'confirmed cores',len(base),'tests',len(tests),'accepted',sum(accept),flush=True)
    maps={stdname:ref,stdname+'_UMAP':layout(ref,args.seed),stdname+'_2D':ref[:,:2]}
    scorebanks={}
    if len(base)>=2:
        for key,groups in [('core',base),('aggregate',agg),('single',single)]:
            f0,f=module_scores(a,x,sa,sx,groups);scorebanks[key]=f
            maps[key+'_full']=f;maps[key+'_UMAP']=layout(f,args.seed)
            if key=='aggregate':
                fb=balanced(f0,f);maps['balanced_full']=fb;maps['balanced_UMAP']=layout(fb,args.seed)
                maps['balanced_PCA2']=reduced(fb,n=2,fit=balanced(f0,f0))
                sel=np.unique(np.concatenate(groups));sel0=a[:,sel].astype(float);selx=x[:,sel].astype(float)
                maps['selected_binary_PCA_UMAP']=layout(reduced(selx,fit=sel0),args.seed)
                maps['hybrid_UMAP']=layout(np.column_stack((fb/np.sqrt(np.mean(np.sum(fb*fb,axis=1))),ref/np.sqrt(np.mean(np.sum(ref*ref,axis=1))))),args.seed)
    # Label-free discovery and layout complete. Reference labels only here.
    y=np.asarray(adata.obs['cell_type'].astype(str))[it];bar=np.asarray(adata.obs_names)[it].astype(str)
    rows=[];detail=[];coords=[]
    for name,z in maps.items():
        met,per=evaluate(z,y);tw=trustworthiness(ref,z,n_neighbors=20) if z.shape[1]==2 else None
        rows.append(dict(method=name,dimensions=z.shape[1],trustworthiness_standard=tw,**met))
        detail.extend(dict(method=name,**r) for r in per)
        if z.shape[1]==2:
            coords.extend(dict(method=name,barcode=c,label=l,x=float(u),y=float(v)) for c,l,(u,v) in zip(bar,y,z))
    write(out/'metrics.tsv',rows);write(out/'per_type.tsv',detail);write(out/'coordinates.tsv',coords)
    np.savez_compressed(out/'feature_scores.npz',barcodes=bar,**scorebanks)
    write(out/'splits.tsv',[dict(barcode=str(adata.obs_names[j]),split=split) for split,ii in [('discover',ia),('confirm',ib),('evaluate',it)] for j in ii])
    names=[stdname+'_UMAP','core_UMAP','aggregate_UMAP','balanced_UMAP','balanced_PCA2','hybrid_UMAP'];names=[v for v in names if v in maps]
    classes=np.unique(y);palette=plt.get_cmap('tab20')
    fig,axs=plt.subplots(2,3,figsize=(14,9))
    for ax,name in zip(axs.flat,names):
        z=maps[name]
        for j,c in enumerate(classes):ax.scatter(*z[y==c].T,s=5,color=palette(j%20),alpha=.75,linewidths=0,label=c)
        met=next(r for r in rows if r['method']==name)
        ax.set_title(name+' | AP %.3f'%met['macro_ap']);ax.set_xticks([]);ax.set_yticks([])
    for ax in axs.flat[len(names):]:ax.axis('off')
    handles,labels=axs.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=5,fontsize=7,markerscale=2)
    fig.suptitle('PBMC multiome '+args.modality.upper()+' | reference cell types for evaluation only')
    fig.tight_layout(rect=(0,.10,1,.95));fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    # Module annotations: label-independent gene/peak membership and
    # label-conditioned mean scores for inspection only, no selection.
    anno=[]
    for k,g in enumerate(agg):
        f=scorebanks['aggregate'][:,k]
        top=max(classes,key=lambda c:float(f[y==c].mean()))
        anno.append(dict(module=k,size=len(g),top_reference_type=str(top),top_mean=float(f[y==top].mean()),members=';'.join(var[g])))
    write(out/'modules.tsv',anno)
    print(json.dumps(rows,indent=2),flush=True)
if __name__=='__main__':main()
