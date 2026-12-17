"""R013: exploratory motif geometry and reversible group residuals on frozen R011 splits."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import csv,io,json,sys,zipfile,pathlib
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score

def pwm(X,m):
    a=np.maximum(np.array(m['counts'],float),0)+.5;w=np.log2(4*a/a.sum(0));L=w.shape[1]
    best=np.full(len(X),-np.inf)
    for i in range(X.shape[1]-L+1):
        t=X[:,i:i+L];best=np.maximum(best,np.maximum(w[t,np.arange(L)].sum(1),w[3-t[:,::-1],np.arange(L)].sum(1)))
    return best

def main():
    z=zipfile.ZipFile(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
    cat=[m for m in json.loads(z.read('motifs.json')) if m['confirmed']];names=[m['seed'] for m in cat]
    raw=list(csv.DictReader(io.StringIO(z.read('splits.tsv').decode()),delimiter='\t'));banks=[];bg=[]
    for j,split in enumerate(('discover','confirm','evaluate')):
        seqs=[r['sequence'] for y in ('1','0') for r in raw if r['split']==split and r['label']==y]
        X=np.array([list(s.encode()) for s in seqs],np.uint8);X=np.searchsorted(np.array([65,67,71,84]),X).astype(np.int8)
        V=np.column_stack([pwm(X,m) for m in cat]);n=len(X)//2
        if j==0:bg=[np.sort(V[n:,k]) for k in range(len(cat))]
        banks.append(np.column_stack([-np.log10((1+len(b)-np.searchsorted(b,V[:,k],side='left'))/(1+len(b))) for k,b in enumerate(bg)]))
    r=np.corrcoef(banks[0][:len(banks[0])//2].T);np.fill_diagonal(r,1);D=np.clip(1-r,0,2);np.fill_diagonal(D,0)
    Z=linkage(squareform(D,checks=False),method='complete')
    def evaluate(v,method,cut,groups):
        d=[a[:len(a)//2]-a[len(a)//2:] for a in v];tr=np.vstack(d[:2]);m=LogisticRegression(C=1,fit_intercept=False,max_iter=400).fit(np.vstack([tr,-tr]),np.r_[np.ones(len(tr)),np.zeros(len(tr))]);s=d[2]@m.coef_[0]
        x=v[2];y=np.r_[np.ones(len(x)//2),np.zeros(len(x)//2)];idx=NearestNeighbors(n_neighbors=20).fit(x).kneighbors(return_distance=False)
        return dict(method=method,cut=cut,groups=groups,dimensions=x.shape[1],rank=int(np.linalg.matrix_rank(x-x.mean(0))),neighbor_AP=float(average_precision_score(y,y[idx].mean(1))),pair_logloss=float(np.logaddexp(0,-s).mean()),pair_accuracy=float((s>0).mean()+.5*(s==0).mean()))
    rows=[evaluate(banks,'full',0,len(cat))];catalog={}
    for cut in (.95,.8,.6):
        cl=fcluster(Z,1-cut,criterion='distance');groups=[np.flatnonzero(cl==k) for k in np.unique(cl)];catalog[str(cut)]=[[names[j] for j in g] for g in groups]
        means=[np.column_stack([a[:,g].mean(1) for g in groups]) for a in banks]
        # Residuals are centered within group; retain only non-singletons.
        residuals=[np.column_stack([a[:,g]-a[:,g].mean(1,keepdims=True) for g in groups if len(g)>1]) for a in banks]
        rows.append(evaluate(means,'group_means',cut,len(groups)))
        for scale in (.5,1):rows.append(evaluate([np.column_stack([m,scale*r]) for m,r in zip(means,residuals)],'means_residual_'+str(scale),cut,len(groups)))
    (out/'results.json').write_text(json.dumps(dict(metrics=rows,groups=catalog,correlation_names=names,discovery_signal_correlation=r.tolist()),indent=2))
    print(json.dumps(dict(metrics=rows,groups=catalog),indent=2))
if __name__=='__main__':main()
