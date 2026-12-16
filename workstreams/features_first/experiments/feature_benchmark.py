import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import itertools, numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import load_diabetes,load_breast_cancer
from sklearn.metrics import r2_score,roc_auc_score
from sklearn.model_selection import train_test_split
from pathlib import Path

def dictionary(X, degree=3):
    terms=[t for d in range(1,degree+1) for t in itertools.combinations(range(X.shape[1]),d)]
    return np.column_stack([np.prod(X[:,t],axis=1) for t in terms]),terms

def screen(A,y,terms,mode='jump',cap=15,threshold=2.8):
    R=A-A.mean(0); r=y-y.mean(); norms=np.sum(R*R,axis=0); selected=[]
    ids={t:i for i,t in enumerate(terms)}
    parents=[[ids[t[:j]+t[j+1:]] for j in range(len(t))] if len(t)>1 else [] for t in terms]
    for _ in range(cap):
        n=len(r); dots=R.T@r; good=norms>1e-8
        gain=np.divide(dots*dots,norms,out=np.zeros_like(dots),where=good)
        score=np.sqrt(gain/np.maximum((r@r-gain)/(n-len(selected)-2),1e-12))
        score[~good]=-np.inf
        if mode=='hierarchy':
            sel=set(selected); score[[bool(ps) and not any(i in sel for i in ps) for ps in parents]]=-np.inf
        if mode=='main': score[[len(t)>1 for t in terms]]=-np.inf
        j=int(np.argmax(score))
        if score[j]<threshold: break
        q=R[:,j]/np.sqrt(norms[j]); r-=q*(q@r); R-=np.outer(q,q@R); norms=np.sum(R*R,axis=0); selected.append(j)
    return selected

def confirm(A,y,chosen,alpha=.05):
    if not chosen:return []
    X=np.column_stack([np.ones(len(y)),A[:,chosen]])
    if np.linalg.matrix_rank(X)<X.shape[1]:return []
    inv=np.linalg.inv(X.T@X); b=inv@X.T@y; r=y-X@b
    h=np.sum((X@inv)*X,axis=1); V=inv@(X.T@((r/np.maximum(1-h,1e-8))[:,None]**2*X))@inv
    p=2*tdist.sf(np.abs(b[1:])/np.sqrt(np.maximum(np.diag(V)[1:],1e-30)),len(y)-X.shape[1]); keep=[]
    for rank,j in enumerate(np.argsort(p)):
        if p[j]>alpha/(len(p)-rank):break
        keep.append(chosen[j])
    return keep

def predict_selected(A,y,B,sel):
    X=np.column_stack([np.ones(len(y)),A[:,sel]]); coef=np.linalg.lstsq(X,y,rcond=None)[0]
    return np.column_stack([np.ones(len(B)),B[:,sel]])@coef

def evaluate(X,y,tr,va,te,truth,task,rep,real=False,classification=False):
    scaler=StandardScaler().fit(X[tr]); x=scaler.transform(X) if real else X
    D,terms=dictionary(x); ds=StandardScaler().fit(D[tr]); D=ds.transform(D); fit=np.r_[tr,va]; out=[]
    def add(name,pred,sel=None):
        chosen=set(terms[i] for i in sel) if sel is not None else set()
        out.append(dict(task=task,rep=rep,method=name,score=roc_auc_score(y[te],pred) if classification else r2_score(y[te],pred),terms=len(sel) if sel is not None else np.nan,tp=len(chosen&truth) if truth is not None and sel is not None else np.nan,fp=len(chosen-truth) if truth is not None and sel is not None else np.nan,any_fp=bool(chosen-truth) if truth is not None and sel is not None else np.nan))
    for mode,name in [('jump','Jump + Holm'),('hierarchy','Hierarchy + Holm'),('main','Main + Holm')]:
        cand=screen(D[tr],y[tr],terms,mode); sel=confirm(D[va],y[va],cand); add(name,predict_selected(D[fit],y[fit],D[te],sel),sel)
        if mode=='jump':add('Jump uncorrected',predict_selected(D[fit],y[fit],D[te],cand),cand)
    l=LassoCV(cv=3,alphas=20,max_iter=2000,tol=.002).fit(D[fit],y[fit]); add('Polynomial Lasso',l.predict(D[te]),np.flatnonzero(abs(l.coef_)>1e-8))
    rf=RandomForestRegressor(n_estimators=30,min_samples_leaf=3,max_features=1.0,random_state=rep,n_jobs=2).fit(x[fit],y[fit]); add('Random forest',rf.predict(x[te]))
    return out

def main():
    rows=[]; p=12
    scenarios={'additive':{(0,):1.,(1,):.8,(2,):.5},'mixed':{(0,):1.,(1,):.6,(0,3):.8,(4,5):.9,(6,7,8):.7},'pure triple':{(0,1,2):1.,(3,4,5):.8},'weak interactions':{(0,):.65,(1,2):.28,(3,4,5):.28},'null':{}}
    for n in (400,1200):
        for name,coefs in scenarios.items():
            for rep in range(5):
                rng=np.random.default_rng(42+rep); X=rng.choice([-1.,1.],size=(n+1000,p)); y=rng.normal(size=len(X))
                for t,b in coefs.items():y+=b*np.prod(X[:,t],axis=1)
                rows+=evaluate(X,y,np.arange(int(.6*n)),np.arange(int(.6*n),n),np.arange(n,n+1000),set(coefs),f'{name} n={n}',rep)
            pd.DataFrame(rows).to_csv(Path(__file__).with_name('feature_benchmark_runs.csv'),index=False); print(name,n,flush=True)
    for name,dataset,classification in [('Diabetes',load_diabetes(),False),('Breast cancer',load_breast_cancer(),True)]:
        X,y=dataset.data[:,:10],dataset.target.astype(float)
        for rep in range(3):
            fit,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=rep,stratify=y if classification else None)
            tr,va=train_test_split(fit,test_size=.4,random_state=rep,stratify=y[fit] if classification else None)
            rows+=evaluate(X,y,tr,va,te,None,name,rep,True,classification)
        pd.DataFrame(rows).to_csv(Path(__file__).with_name('feature_benchmark_runs.csv'),index=False); print(name,flush=True)
    df=pd.DataFrame(rows); df.to_csv(Path(__file__).with_name('feature_benchmark_runs.csv'),index=False)
    summary=df.groupby(['task','method']).agg(score=('score','mean'),sd=('score','std'),terms=('terms','mean'),tp=('tp','mean'),fp=('fp','mean'),any_fp=('any_fp','mean')).reset_index(); summary.to_csv(Path(__file__).with_name('feature_benchmark_summary.csv'),index=False)
    print(summary.round(3).to_string(index=False))
if __name__=='__main__':main()
