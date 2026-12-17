"""MR002: balanced residual growth, matched bank sizes, same MR001 generator."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from mr001 import data,discover,fit_bank,evaluate,tensor,M,word

def ranked(X,y,pool,exclude=()):
    pool=np.array(list(dict.fromkeys(int(i) for i in pool if i not in exclude)),dtype=int)
    if not len(pool): return pool
    A=X[:,pool]; c=np.asarray(A.sum(0)).ravel()
    score=np.abs(A.T@(y-y.mean()))/np.sqrt(np.maximum(c*(1-c/len(y)),1))
    score[c<4]=-1
    return pool[np.argsort(-score,kind="stable")]
def grow(X,y,x,budget,backend):
    bank=np.array([],dtype=int); residual=y.copy()
    for _ in range(4):
        pool=discover(X,residual,x,64,backend)
        new=ranked(X,residual,pool,set(bank))[:budget//4]
        bank=np.r_[bank,new]
        fit=Ridge(alpha=5).fit(X[:,bank].toarray(),y)
        residual=y-fit.predict(X[:,bank].toarray())
    return bank
def run(seed):
    ids,beta,prob,x,X,t,y,a,b,A,B,d=data(seed)
    tr=slice(0,6000);va=slice(6000,7500);te=slice(7500,None)
    Xtr,Xva=X[tr],X[va]; D=Xtr[:4500]; yy=y[:4500]; xx=x[:4500]
    out=[]
    def record(name,bank):
        f,_=fit_bank(Xtr,y[tr],bank,Xva,y[va])
        e=evaluate(name,lambda Z,z:f(Z),X[te],None,t[te],y[te],None,None,A,B,d,ids,beta,prob,Xtr,seed,bank)
        e["bank"]=[word(k) for k in bank];out.append(e)
        rows=e["rows"]; active=[v for v in rows if v["beta"]]
        print(seed,name,"size",len(bank),"iid",e["iid_excess"],"identities",sum(v["identity_selected"] for v in active),"half",sum(v["clean_recovery"]>=.5 for v in active if v["clean_recovery"] is not None),"bins",[float(np.mean([v["clean_recovery"] for v in rows[i:i+12] if v["clean_recovery"] is not None])) for i in range(0,M,12)],flush=True)
    for backend in ("motifscan","exact"):
        pool=discover(D,yy,xx,64,backend)
        for budget in (32,64):
            record("onepass_"+backend+"_"+str(budget),ranked(D,yy,pool)[:budget])
            record("recursive_"+backend+"_"+str(budget),grow(D,yy,xx,budget,backend))
    record("oracle",ids)
    return dict(seed=seed,results=out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="mr002.json");a=p.parse_args()
    runs=[run(seed) for seed in (41001,41002,41003)]
    Path(a.out).write_text(json.dumps(runs,indent=2))
