"""Algebraic graph rewriting: contextual bilinear predictors.
Teacher is fitted only on wake observations. Sleep candidates use its coefficient
matrix; wake refits candidate coefficients on training data. Validation selects
models; independent noiseless test measures recovery of underlying function.
Run: OPENBLAS_NUM_THREADS=1 python algebraic_graph_rewrite.py
"""
import numpy as np, csv, pathlib
from collections import defaultdict
D,C=8,4
P=D*D*C
RANKS=(1,2,3,4)
KS=(0,2,4,8,16,32,64,128,256)

def design(rng,n):
    a=rng.normal(size=(C,n,D)); b=rng.normal(size=(C,n,D))
    return a,b,np.einsum('cni,cnj->cnij',a,b).reshape(C,n,D*D)

def predict(X,M):
    return np.einsum('cnp,cp->cn',X,M.reshape(D,C,D).transpose(1,0,2).reshape(C,-1))
def unpack(M): return M.reshape(D,C,D).transpose(1,0,2).reshape(C,-1)
def pack(B): return B.reshape(C,D,D).transpose(1,0,2).reshape(D,C*D)
def ls(X,y):
    if X.shape[1]==0:return np.zeros(0)
    return np.linalg.solve(X.T@X+0.02*np.eye(X.shape[1]),X.T@y)
def top(A,k):
    s=np.zeros(A.size,dtype=bool)
    if k:s[np.argsort(np.abs(A).ravel())[-k:]]=True
    return s.reshape(A.shape)
def svd(A,r):
    u,s,v=np.linalg.svd(A,full_matrices=False)
    return u[:,:r],s[:r,None]*v[:r]
def fit_sparse(X,y,mask,offset=None):
    m=unpack(mask); B=np.zeros((C,D*D)); yy=y if offset is None else y-predict(X,offset)
    for c in range(C): B[c,m[c]]=ls(X[c][:,m[c]],yy[c])
    return pack(B)
def refine(a,b,X,y,U,V,mask):
    # jointly optimize factor weights and residual coefficients by block descent
    r=U.shape[1]; S=np.zeros((D,C*D)); m=unpack(mask)
    for _ in range(6):
        vv=[]
        for c in range(C):
            Z=np.einsum('nr,nj->nrj',a[c]@U,b[c]).reshape(len(a[c]),-1)
            Xc=np.column_stack([Z,X[c][:,m[c]]]); beta=ls(Xc,y[c]); vv.append(beta[:r*D].reshape(r,D))
        V=np.concatenate(vv,axis=1)
        S=fit_sparse(X,y,mask,U@V)
        z=np.concatenate([np.einsum('ni,nr->nir',a[c],b[c]@V[:,c*D:(c+1)*D].T).reshape(len(a[c]),-1) for c in range(C)])
        U=ls(z,(y-predict(X,S)).ravel()).reshape(D,r)
        U,R=np.linalg.qr(U); V=R@V
    S=fit_sparse(X,y,mask,U@V)
    return U@V+S

def run(seed,kind,noise):
    rng=np.random.default_rng(seed+1234); U=rng.normal(size=(D,2)); V=rng.normal(size=(2,C*D)); L=U@V
    L/=np.sqrt(np.mean(L**2)*D*D); S=np.zeros_like(L); ix=rng.choice(P,8,replace=False); S.flat[ix]=rng.choice([-1,1],8)*.7
    if kind=='mixed': truth=L+S
    elif kind=='factor_only':truth=L
    elif kind=='sparse_only':truth=S
    else:truth=rng.normal(size=L.shape)/D
    a,b,X=design(rng,90); _,_,Xv=design(rng,120); _,_,Xt=design(rng,600)
    clean=predict(X,truth); y=clean+rng.normal(scale=noise,size=clean.shape); yv=predict(Xv,truth)+rng.normal(scale=noise,size=(C,120)); yt=predict(Xt,truth)
    teacher=pack(np.array([np.linalg.solve(X[c].T@X[c]+3*np.eye(D*D),X[c].T@y[c]) for c in range(C)]))
    uu,vv=svd(teacher,D); exact=np.max(np.abs(predict(Xt,teacher)-predict(Xt,uu@vv)))
    candidates=defaultdict(list)
    def add(name,M,k,r=0):
        cost=k+r*(D+C*D)
        val=np.mean((predict(Xv,M)-yv)**2); score=val+0.0005*cost
        err=np.sqrt(np.mean((predict(Xt,M)-yt)**2)); candidates[name].append((score,err,cost,r,k,val))
    add('teacher',teacher,P)
    for k in KS: add('pruning',fit_sparse(X,y,top(teacher,k)),k)
    for r in RANKS:
        for k in (0,2,4,8,16,32):
            res=np.zeros_like(teacher)
            for _ in range(8):
                u,v=svd(teacher-res,r); delta=teacher-u@v; mask=top(delta,k); res=delta*mask
            M=refine(a,b,X,y,u,v,mask)
            add('factor_only' if k==0 else 'factor_plus_residual',M,k,r)
    candidates['adaptive_rewrite']=candidates['factor_only']+candidates['factor_plus_residual']+candidates['pruning']+candidates['teacher']
    return [(seed,kind,noise,name,*min(vals,key=lambda v:v[0]),exact) for name,vals in candidates.items()]

if __name__=='__main__':
    rows=[row for seed in range(10) for kind in ('mixed','factor_only','sparse_only','unstructured') for noise in (.25,1.) for row in run(seed,kind,noise)]
    path=pathlib.Path(__file__).with_suffix('.tsv')
    with open(path,'w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(('seed','kind','noise','method','score','rmse','parameters','rank','residuals','val_mse','exact_error'));w.writerows(rows)
    for kind in ('mixed','factor_only','sparse_only','unstructured'):
        for noise in (.25,1.):
            print(kind,noise,[(m,*(np.round(np.mean([r[5:9] for r in rows if r[1:4]==(kind,noise,m)],axis=0),3))) for m in ('teacher','pruning','factor_only','factor_plus_residual','adaptive_rewrite')])
    print('max exact error',max(r[-1] for r in rows))
