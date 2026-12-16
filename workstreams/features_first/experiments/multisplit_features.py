"""Repeated independent confirmation of feature jumps. Run from repository root.
Requires feature_benchmark.py in the same directory. No test data used for selection.
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from feature_benchmark import dictionary, screen, confirm, predict_selected


def pvalues(x, y, selected):
    p = np.ones(x.shape[1]); a = np.column_stack([np.ones(len(y)), x[:, selected]])
    if not selected or len(y) <= a.shape[1] or np.linalg.matrix_rank(a) < a.shape[1]: return p
    inv = np.linalg.pinv(a.T@a); beta = inv@a.T@y; residual = y-a@beta
    h = np.sum((a@inv)*a, axis=1)
    v = inv@(a.T@((residual/np.maximum(1-h, 1e-8))[:, None]**2*a))@inv
    p[selected] = 2*t.sf(np.abs(beta[1:])/np.sqrt(np.maximum(np.diag(v)[1:], 1e-30)), len(y)-a.shape[1])
    return p


def split_select(x, y, terms, seed, splits=9, gamma=.5):
    rng = np.random.default_rng(seed); adjusted = []; first = None
    for _ in range(splits):
        ix = rng.permutation(len(y)); a,b = ix[:int(.6*len(y))],ix[int(.6*len(y)):]
        s = screen(x[a], y[a], terms); p = pvalues(x[b], y[b], s)
        if first is None: first = confirm(x[b],y[b],s)
        adjusted.append(np.minimum(1,p*max(len(s),1)))
    # Fixed quantile aggregation; unscreened p=1. No adaptive gamma search.
    k = int(np.ceil(gamma*splits)); agg = np.sort(adjusted,axis=0)[k-1]/gamma
    return first, np.flatnonzero(agg<=.05).tolist(), screen(x,y,terms)


def evaluate(x,y,xt,yt,truth,task,seed,classification=False):
    x,terms=dictionary(x); xt,_=dictionary(xt)
    sc=StandardScaler().fit(x); x=sc.transform(x); xt=sc.transform(xt)
    single,multi,raw=split_select(x,y,terms,seed)
    for method,s in [('single_holm',single),('multisplit',multi),('full_uncorrected',raw)]:
        pred=predict_selected(x,y,xt,s); found={terms[j] for j in s}
        yield dict(task=task,seed=seed,method=method,score=roc_auc_score(yt,pred) if classification else r2_score(yt,pred),terms=len(s),tp=len(found&truth) if truth is not None else np.nan,fp=len(found-truth) if truth is not None else np.nan,any_fp=int(bool(found-truth)) if truth is not None else np.nan)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reps',type=int,default=30); ap.add_argument('--output',default='results/multisplit_features.tsv'); args=ap.parse_args()
    rows=[]
    cases={'null':{},'weak':{(0,):.65,(1,2):.28,(3,4,5):.28},'mixed':{(0,):1.,(1,):.6,(0,3):.8,(4,5):.9,(6,7,8):.7},'triple':{(0,1,2):1.,(3,4,5):.8}}
    for seed in range(args.reps):
        rng=np.random.default_rng(2026+seed); x=rng.choice([-1.,1.],size=(1400,12)); noise=rng.normal(size=len(x))
        for task,truth in cases.items():
            y=noise.copy()
            for s,c in truth.items(): y+=c*np.prod(x[:,s],axis=1)
            rows.extend(evaluate(x[:400],y[:400],x[400:],y[400:],set(truth),task,seed))
        for name,data,classification in [('diabetes',load_diabetes(),False),('cancer10',load_breast_cancer(),True)]:
            x0,x1,y0,y1=train_test_split(data.data[:,:10],data.target,test_size=.25,random_state=seed,stratify=data.target if classification else None)
            sc=StandardScaler().fit(x0)
            rows.extend(evaluate(sc.transform(x0),y0,sc.transform(x1),y1,None,name,seed,classification))
    df=pd.DataFrame(rows); df.to_csv(args.output,sep='\t',index=False)
    print(df.groupby(['task','method'])[['score','terms','tp','fp','any_fp']].mean().round(3).to_string())

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
