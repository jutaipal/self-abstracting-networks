"""Sequential sufficient-statistic wake/sleep; exact factor+residual expansion.
Sleep has no individual training samples. Fixed feature map, multioutput linear head.
Run OPENBLAS_NUM_THREADS=1 python experiments/wake_sleep_shared_head.py
"""
import numpy as np
import csv
from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

RANKS=(1,2,4,8)
KS=(0,8,24,64)
PENALTIES=(0.,0.0001,0.0005,0.002)

def top(A,k):
    m=np.zeros(A.size,dtype=bool)
    if k: m[np.argsort(abs(A).ravel())[-k:]]=True
    return m.reshape(A.shape)

def svd(B,r):
    u,s,v=np.linalg.svd(B,full_matrices=False)
    return u[:,:r],s[:r,None]*v[:r]

def fit(G,H,U,V,S,k,steps):
    # G is regularized wake Gram, H is feature-target cross product.
    # All updates use sufficient statistics, not individual observations.
    d,c=H.shape;r=U.shape[1]
    for _ in range(steps):
        mask=top(np.linalg.solve(G,H)-U@V,k)
        for j in range(c):
            idx=np.flatnonzero(mask[:,j]); A=np.column_stack((U,np.eye(d)[:,idx]))
            w=np.linalg.solve(A.T@G@A+1e-8*np.eye(A.shape[1]),A.T@H[:,j])
            V[:,j]=w[:r]; S[:,j]=0;S[idx,j]=w[r:]
        U=np.linalg.solve(G,(H-G@S)@V.T)@np.linalg.pinv(V@V.T,rcond=1e-8)
        U,R=np.linalg.qr(U);V=R@V
    return U,V,S

def init(B,r,k):
    S=np.zeros_like(B)
    for _ in range(3):
        U,V=svd(B-S,r); D=B-U@V; S=D*top(D,k)
    return U,V,S

def score(G,H,B):return float(np.sum(B*(G@B-2*H)))
def run(seed,kind,noise):
    rng=np.random.default_rng(seed+100)
    if kind=='digits':
        X,y=load_digits(return_X_y=True);Y=np.eye(10)[y]
        it,ix=train_test_split(np.arange(len(X)),train_size=1000,random_state=seed,stratify=y)
        iv,iz=train_test_split(ix,test_size=.5,random_state=seed,stratify=y[ix]);
        mu=X[it].mean(0);sd=X[it].std(0)+.1; X=(X-mu)/sd
        W=rng.normal(size=(64,64))/8; X=np.column_stack([X,np.maximum(0,X@W)])
        X-=X[it].mean(0); X/=X[it].std(0)+.1
        Xt,Xv,Xz=X[it],X[iv],X[iz];Yt,Yv,Yz=Y[it],Y[iv],Y[iz]
    else:
        d,c=32,6;n=128
        U=rng.normal(size=(d,2));V=rng.normal(size=(2,c));B=U@V;B/=np.sqrt(np.mean(np.sum(B*B,axis=0)))
        S=np.zeros((d,c)); ids=rng.choice(d*c,12,replace=False);S.flat[ids]=rng.choice([-1,1],12)*.6
        if kind=='mixed':B+=S
        elif kind=='sparse':B=S
        else:B=rng.normal(size=(d,c))/np.sqrt(d)
        Xt,Xv,Xz=[rng.normal(size=(q,d)) for q in (n,160,1000)]
        Yt=Xt@B+rng.normal(scale=noise,size=(n,c));Yv=Xv@B+rng.normal(scale=noise,size=(160,c));Yz=Xz@B
    # Center target using wake data only; intercept counted equally.
    ym=Yt.mean(0);Yt=Yt-ym;Yv=Yv-ym;Yz=Yz-ym
    d,c=Xt.shape[1],Yt.shape[1];ranks=[r for r in RANKS if r<=c]; specs=[(r,k) for r in ranks for k in KS if r*(d+c)+k<=d*c]
    G=2*np.eye(d);H=np.zeros((d,c));states={};exact=0.
    for t,idx in enumerate(np.array_split(rng.permutation(len(Xt)),4)):
        G+=Xt[idx].T@Xt[idx];H+=Xt[idx].T@Yt[idx];B=np.linalg.solve(G,H)
        for r,k in specs:
            if t==0: states[r,k]=init(B,r,k)
            else:
                # Re-expand old solution into teacher + exact residual, then allow
                # a fresh structural proposal or preserve the previous basin.
                u,v,s=states[r,k];old=u@v+s;extra=B-old
                exact=max(exact,float(np.max(abs(old+extra-B))))
            states[r,k]=fit(G,H,*states[r,k],k,4)
    candidates={m:[] for m in ['ridge','pruning','retrospective','random_restarts','wake_sleep']}
    def add(m,A,p,r=0,k=0):
        val=float(np.mean((Xv@A-Yv)**2));rmse=float(np.sqrt(np.mean((Xz@A-Yz)**2)))
        acc=float(np.mean(np.argmax(Xz@A+ym,axis=1)==np.argmax(Yz+ym,axis=1))) if kind=='digits' else float('nan')
        candidates[m].append((val,p+c,rmse,acc,r,k))
    for alpha in (.1,2,10,50):
        add('ridge',np.linalg.solve(G+(alpha-2)*np.eye(d),H),d*c)
    for k in (0,8,24,64,128,256,512,d*c):
        if k>d*c:continue
        mask=top(B,k); A=np.zeros_like(B)
        for j in range(c):
            i=np.flatnonzero(mask[:,j]);A[i,j]=np.linalg.solve(G[np.ix_(i,i)],H[i,j])
        add('pruning',A,k,k=k)
    for r,k in specs:
        u,v,s=states[r,k];add('wake_sleep',u@v+s,r*(d+c)+k,r,k)
        u,v,s=fit(G,H,*init(B,r,k),k,16);add('retrospective',u@v+s,r*(d+c)+k,r,k)
        best=(float('inf'),None)
        for t in range(4):
            if t==0:u,v,s=init(B,r,k)
            else:u=np.linalg.qr(rng.normal(size=(d,r)))[0];v=u.T@B;s=np.zeros_like(B)
            u,v,s=fit(G,H,u,v,s,k,4);A=u@v+s;q=score(G,H,A)
            if q<best[0]:best=q,A
        add('random_restarts',best[1],r*(d+c)+k,r,k)
    # All selection on validation only, independent test not used.
    rows=[]
    for lam in PENALTIES:
        for m,vals in candidates.items():
            v,p,e,a,r,k=min(vals,key=lambda z:z[0]+lam*z[1]);rows.append((seed,kind,noise,lam,m,v,p,e,a,r,k,exact))
    return rows

def main():
    rows=[]
    for kind in ('mixed','sparse','unstructured','digits'):
        for noise in ((.25,1.) if kind!='digits' else (0.,)):
            for seed in range(5):rows.extend(run(seed,kind,noise))
    path=Path(__file__).resolve().parents[1]/'results'/'wake_sleep_shared_head.tsv';path.parent.mkdir(exist_ok=True)
    with path.open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(('seed','kind','noise','lambda','method','val_mse','parameters','test_rmse','accuracy','rank','residuals','exact_error'));w.writerows(rows)
    print('rows',len(rows),'max exact error',max(r[-1] for r in rows))
    for kind in ('mixed','sparse','unstructured','digits'):
        for noise in ((.25,1.) if kind!='digits' else (0.,)):
            print(kind,noise)
            for m in ('ridge','pruning','retrospective','random_restarts','wake_sleep'):
                a=np.array([r[6:9] for r in rows if r[1:5]==(kind,noise,.0001,m)]);print(m,np.round(a.mean(0),4))
if __name__=='__main__':main()
