import json,sys
import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
K,L,M=7,80,48
V=4**K; POW=4**np.arange(K-1,-1,-1)
def canon(x):
    x=np.asarray(x); z=x.copy(); r=np.zeros_like(z)
    for _ in range(K): r=4*r+3-z%4; z=z//4
    return np.minimum(x,r)
def matrix(x):
    a=canon(np.lib.stride_tricks.sliding_window_view(x,K,axis=1)@POW)
    z=sparse.csr_matrix((np.ones(a.size,dtype=np.float32),(np.repeat(np.arange(len(x)),a.shape[1]),a.ravel())),shape=(len(x),V)); z.data[:]=1
    return z
def generate(r,n,motifs,prob):
    x=r.integers(0,4,(n,L),dtype=np.int16)
    for i in range(n):
        hits=np.flatnonzero(r.random(M)<prob)
        for j,s in zip(r.permutation(hits),r.permutation(8)):
            a=motifs[j]; a=a if r.random()<.5 else 3-a[::-1]
            p=s*10+int(r.integers(0,4)); x[i,p:p+K]=a
    return x
def data(seed):
    r=np.random.default_rng(seed); ids=np.sort(np.unique(canon(np.arange(V))))
    ids=r.choice(ids,M,replace=False); motifs=(ids[:,None]//POW)%4
    beta=r.choice([-1.,1.],M)*r.uniform(2,4,M); beta[5::6]=0; prob=.5*np.arange(1,M+1)**(-1.25)
    x=generate(r,9500,motifs,prob); X=matrix(x); truth=X[:,ids]@beta; y=truth+r.normal(0,2,len(x))
    a=generate(r,M*64,motifs,prob); b=a.copy()
    for i in range(len(a)):
        j=i//64; p=int(r.integers(0,L-K+1)); m=motifs[j]; b[i,p:p+K]=m if r.random()<.5 else 3-m[::-1]
    A,B=matrix(a),matrix(b); return ids,beta,X,truth,y,A,B,(B[:,ids]-A[:,ids])@beta

def rank(X,y,bank=(),conditional=False):
    c=np.asarray(X.sum(0)).ravel(); z=y-y.mean(); var=c*(1-c/len(y)); num=X.T@z
    if conditional and len(bank):
        H=X[:,bank].toarray().astype(float); H-=H.mean(0); cross=np.asarray(X.T@H).T; G=H.T@H+5*np.eye(len(bank)); proj=np.linalg.solve(G,cross); var=var-np.sum(cross*proj,axis=0)
    s=np.abs(num)/np.sqrt(np.maximum(var,1)); s[c<4]=-1; s[list(bank)]=-1
    return np.argsort(-s,kind='stable')
def resid(X,y,b):
    if not len(b):return y-y.mean()
    a=X[:,b].toarray(); return y-Ridge(alpha=5).fit(a,y).predict(a)
def grow(X,y,budget,batch,conditional=False,prune=False):
    b=[]
    for _ in range((budget+(16 if prune else 0))//batch):
        b+=rank(X,resid(X,y,b),b,conditional)[:batch].tolist()
    if prune:
        a=X[:,b].toarray(); f=Ridge(alpha=5).fit(a,y); c=a.sum(0); score=np.abs(f.coef_)*np.sqrt(np.maximum(c*(1-c/len(y)),1)); b=np.array(b)[np.argsort(-score,kind='stable')[:budget]].tolist()
    return b

def evaluate(X,t,y,A,B,d,ids,beta,b):
    tr=X[:6000,b].toarray(); va=X[6000:7500,b].toarray(); te=X[7500:,b].toarray()
    models=[Ridge(alpha=l).fit(tr,y[:6000]) for l in (1,5,20,80)]; f=min(models,key=lambda m:np.mean((m.predict(va)-y[6000:7500])**2)); pred=f.predict(te); v=(B[:,b]-A[:,b])@f.coef_; changes=(B[:,ids]-A[:,ids]).toarray(); rows=[]
    for j in range(M):
        s=slice(j*64,(j+1)*64); clean=(changes[s,j]==1)&(np.count_nonzero(changes[s],axis=1)==1); cv=v[s][clean]; ct=d[s][clean]
        rows.append(dict(rank=j+1,identity=int(ids[j]),beta=float(beta[j]),support=int(X[:6000,ids[j]].sum()),selected=bool(ids[j] in b),clean_n=int(clean.sum()),recovery=float(cv.mean()/beta[j]) if len(cv) and beta[j] else None,clean_mse=float(np.mean((cv-ct)**2)) if len(cv) else None,delta_mse=float(np.mean((v[s]-d[s])**2))))
    act=[r for r in rows if r['beta']]; null=[r for r in rows if not r['beta']]; return dict(iid=float(np.mean((pred-t[7500:])**2)),bank=[int(i) for i in b],active=sum(r['selected'] for r in act),null=sum(r['selected'] for r in null),bins=[float(np.mean([r['recovery'] for r in act if i<r['rank']<=i+12 and r['recovery'] is not None])) for i in range(0,48,12)],null_mse=float(np.mean([r['clean_mse'] for r in null if r['clean_mse'] is not None])),rows=rows)
def run(seed):
    ids,beta,X,t,y,A,B,d=data(seed); D=X[:4500]; yy=y[:4500]; out={}
    for budget in (32,48,64):
        banks={'onepass':rank(D,yy)[:budget].tolist(),'recursive':grow(D,yy,budget,budget//4),'greedy4':grow(D,yy,budget,4),'conditional4':grow(D,yy,budget,4,True),'expand_prune':grow(D,yy,budget,4,True,True)}
        for name,b in banks.items():out[f'{name}_{budget}']=evaluate(X,t,y,A,B,d,ids,beta,b)
    out['oracle']=evaluate(X,t,y,A,B,d,ids,beta,ids.tolist()); return out
if __name__=='__main__':
    for seed in map(int,sys.argv[1:]):
        out=run(seed); open(f'mr003_{seed}.json','w').write(json.dumps(out)); print(seed,flush=True)
