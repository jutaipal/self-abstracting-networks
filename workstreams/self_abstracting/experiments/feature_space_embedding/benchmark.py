"""R005: unsupervised confirmed co-occurrence feature embeddings. Python 3, numpy scipy sklearn matplotlib."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json,csv,inspect
from pathlib import Path
import numpy as np
from scipy.stats import hypergeom
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score
from sklearn.datasets import load_digits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent

def associations(x):
    n,d=x.shape; i,j=np.triu_indices(d,1); s=x.sum(0); a=(x.astype(np.int64).T@x.astype(np.int64))[i,j]
    p=hypergeom.sf(a-1,n,s[i],s[j]); v=s[i]*(n-s[i])*s[j]*(n-s[j]); phi=(n*a-s[i]*s[j])/np.sqrt(np.maximum(v.astype(float),1))
    return i,j,p,phi

def discover(a,b):
    i,j,p,r=associations(a); _,_,q,r2=associations(b); ids=np.flatnonzero((p<.001)&(r>.08)); ids=ids[np.argsort(q[ids])]; edges=[]
    for t,k in enumerate(ids):
        if q[k]>.05/(len(ids)-t): break
        if r2[k]>0: edges.append((int(i[k]),int(j[k])))
    # Greedy disjoint clique cover: deliberately not a general overlapping module detector.
    adj=[set() for _ in range(a.shape[1])]
    for u,v in edges: adj[u].add(v); adj[v].add(u)
    left=set(range(a.shape[1])); groups=[]
    while left:
        u=max(sorted(left),key=lambda z:len(adj[z]&left)); g=[u]; cand=adj[u]&left
        while cand:
            v=max(sorted(cand),key=lambda z:len(adj[z]&cand)); g.append(v); cand &= adj[v]
        left.difference_update(g)
        if len(g)>=2: groups.append(sorted(g))
    return groups,edges,len(ids)

def map_scores(x,groups): return np.column_stack([x[:,g].mean(1) for g in groups])
def embed(x,seed,method):
    if method=='pca': return PCA(2,random_state=seed).fit_transform(x)
    kw={'max_iter':500} if 'max_iter' in inspect.signature(TSNE).parameters else {'n_iter':500}
    return TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',random_state=seed,**kw).fit_transform(x.astype(np.float32))
def metrics(x,y):
    ids=NearestNeighbors(n_neighbors=20).fit(x).kneighbors(return_distance=False); score=y[ids].mean(1)
    ap=[average_precision_score(y[:,j],score[:,j]) for j in range(y.shape[1])]
    return ap,float(np.mean(ap)),float((score.argmax(1)==y.argmax(1)).mean()) if np.all(y.sum(1)==1) else None

def synth(seed,null=False):
    r=np.random.default_rng(seed); d=200; p=np.array([.40,.20,.10,.045,.02]); blocks=[list(range(j*8,(j+1)*8)) for j in range(5)]
    perm=r.permutation(d); blocks=[sorted(perm[g].tolist()) for g in blocks]; base=r.uniform(.12,.25,d)
    def draw(n):
        y=r.random((n,5))<p; x=r.random((n,d))<base
        if not null:
            for k,g in enumerate(blocks): x[:,g]=r.random((n,len(g)))<np.where(y[:,k,None],.82,base[g])
        return x.astype(np.uint8),y.astype(int)
    a,_=draw(5000);b,_=draw(5000);x,y=draw(1000)
    return a,b,x,y,blocks

def main():
    rows=[]; catalogs=[]; coords=[]
    for case,seed in [('synthetic',6200),('null',6200),('null',6201),('digits',6200)]:
        if case=='digits':
            X,Y=load_digits(return_X_y=True); r=np.random.default_rng(seed); ix=r.permutation(len(X)); X=(X>=8).astype(np.uint8);a,b,x=X[ix[:700]],X[ix[700:1400]],X[ix[1400:]];y=np.eye(10,dtype=int)[Y[ix[1400:]]];truth=[]
        else: a,b,x,y,truth=synth(seed,case=='null')
        groups,edges,nprop=discover(a,b);cat={'case':case,'seed':seed,'groups':groups,'edges':edges,'proposals':nprop,'truth':truth};catalogs.append(cat)
        (OUT/'catalogues.json').write_text(json.dumps(catalogs,indent=2))
        if case=='null' or len(groups)<2: continue
        sel=sorted(set(sum(groups,[]))); f=map_scores(x,groups)
        maps={'raw_PCA':embed(x,seed,'pca'),'raw_tSNE':embed(x,seed,'tsne'),'selected_tSNE':embed(x[:,sel],seed,'tsne'),'feature_PCA':embed(f,seed,'pca'),'feature_tSNE':embed(f,seed,'tsne'),'raw_full':x,'feature_full':f}
        for name,z in maps.items():
            ap,macro,acc=metrics(z,y);rows.append(dict(case=case,seed=seed,method=name,groups=len(groups),selected=len(sel),macro_ap=macro,rare_ap=ap[-1] if case=='synthetic' else '',accuracy=acc,per_feature_ap=json.dumps(ap)))
            if z.shape[1]==2:
                for i,(u,v) in enumerate(z): coords.append(dict(case=case,seed=seed,method=name,row=i,x=float(u),y=float(v),labels=''.join(map(str,y[i]))))
        if seed==6200:
            fig,axs=plt.subplots(2,3,figsize=(12,7.6)); names=['raw_PCA','raw_tSNE','selected_tSNE','feature_PCA','feature_tSNE']
            if case=='synthetic':
                # Display rare feature in color, others grey; overlaps remain in labels TSV.
                for ax,name in zip(axs.flat,names):
                    z=maps[name];ax.scatter(*z[y[:,-1]==0].T,s=5,c='#aab4bf',alpha=.38,linewidths=0);ax.scatter(*z[y[:,-1]==1].T,s=20,c='#b82b43',alpha=.9,linewidths=0); ax.set_title(name.replace('_',' '));ax.set_xticks([]);ax.set_yticks([])
                ax=axs.flat[-1];ap=np.array([metrics(maps[n],y)[0] for n in names]); ax.plot(np.arange(5),ap[1],marker='o',label='raw t-SNE');ax.plot(np.arange(5),ap[4],marker='o',label='feature t-SNE');ax.set_xticks(np.arange(5),['40%','20%','10%','4.5%','2%']);ax.set_ylim(0,1.05);ax.set_ylabel('20-neighbor average precision');ax.set_xlabel('Planted feature prevalence');ax.legend(fontsize=8);fig.suptitle('Synthetic overlapping mechanisms | rare 2% mechanism in red')
            else:
                for ax,name in zip(axs.flat,names):
                    z=maps[name];ax.scatter(*z.T,s=12,c=y.argmax(1),cmap='tab10',alpha=.8,linewidths=0);ax.set_title(name.replace('_',' '));ax.set_xticks([]);ax.set_yticks([])
                axs.flat[-1].axis('off');fig.suptitle('Handwritten digits | labels used only for evaluation and color')
            fig.tight_layout();fig.savefig(OUT/(case+'.png'),dpi=160);plt.close(fig)
        for name,data in [('metrics.tsv',rows),('coordinates.tsv',coords)]:
            with open(OUT/name,'w') as f: w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t');w.writeheader();w.writerows(data)
        print(case,seed,'groups',len(groups),'edges',len(edges),flush=True)
    (OUT/'catalogues.json').write_text(json.dumps(catalogs,indent=2))
if __name__=='__main__':main()
