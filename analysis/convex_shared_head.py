"""Usage: python analysis/convex_shared_head.py results/convex_shared_head.tsv
Convex low-rank + sparse baseline for experiments/wake_sleep_shared_head.py.
Solves  min_{L,S} tr(B'GB) - 2tr(B'H) + a||L||_* + b||S||_1,  B = L+S,
with FISTA on the same final sufficient statistics (G = 2I + X'X, H = X'Y).
Data generation is copied verbatim from run() so splits/seeds are identical.
Candidates: raw convex solution and a debiased refit on its rank/support.
"""
import numpy as np, csv, sys
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
PENALTIES=(0.,0.0001,0.0005,0.002)

def data(seed,kind,noise):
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
    ym=Yt.mean(0);Yt=Yt-ym;Yv=Yv-ym;Yz=Yz-ym
    return Xt,Yt,Xv,Yv,Xz,Yz,ym

def svt(A,t):
    u,s,v=np.linalg.svd(A,full_matrices=False);s=np.maximum(s-t,0);return (u*s)@v,u,s

def fista(G,H,a,b,L,S,iters=1500,tol=1e-9):
    step=1/(4*np.linalg.eigvalsh(G)[-1]);yL,yS,t=L.copy(),S.copy(),1.
    for _ in range(iters):
        g=2*(G@(yL+yS)-H)
        Ln,_,s=svt(yL-step*g,step*a)
        Sn=yS-step*g;Sn=np.sign(Sn)*np.maximum(abs(Sn)-step*b,0)
        tn=(1+np.sqrt(1+4*t*t))/2;m=(t-1)/tn
        yL,yS=Ln+m*(Ln-L),Sn+m*(Sn-S)
        dif=np.abs(Ln-L).max()+np.abs(Sn-S).max();L,S,t=Ln,Sn,tn
        if dif<tol:break
    return L,S

def debias(G,H,U,mask):
    d,c=H.shape;r=U.shape[1];B=np.zeros((d,c))
    for j in range(c):
        idx=np.flatnonzero(mask[:,j]);A=np.column_stack((U,np.eye(d)[:,idx]))
        if A.shape[1]==0:continue
        w=np.linalg.solve(A.T@G@A+1e-8*np.eye(A.shape[1]),A.T@H[:,j]);B[:,j]=A@w
    return B

def run(seed,kind,noise):
    Xt,Yt,Xv,Yv,Xz,Yz,ym=data(seed,kind,noise)
    d,c=Xt.shape[1],Yt.shape[1];G=2*np.eye(d)+Xt.T@Xt;H=Xt.T@Yt
    amax=np.linalg.norm(2*H,2);bmax=np.abs(2*H).max();cands={'convex':[],'convex_debiased':[]}
    def add(m,A,p,r,k):
        val=float(np.mean((Xv@A-Yv)**2));rmse=float(np.sqrt(np.mean((Xz@A-Yz)**2)))
        acc=float(np.mean(np.argmax(Xz@A+ym,axis=1)==np.argmax(Yz+ym,axis=1))) if kind=='digits' else float('nan')
        cands[m].append((val,p+c,rmse,acc,r,k))
    for fa in (.5,.25,.12,.06,.03,.015):
        L=np.zeros((d,c));S=np.zeros((d,c))  # warm start along b path
        for fb in (.5,.25,.12,.06,.03,.015):
            L,S=fista(G,H,fa*amax,fb*bmax,L,S)
            u,s,_=np.linalg.svd(L,full_matrices=False);r=int(np.sum(s>1e-6*max(1.,s[0])))
            mask=np.abs(S)>1e-8;k=int(mask.sum());p=r*(d+c)+k
            add('convex',L+S,p,r,k);add('convex_debiased',debias(G,H,u[:,:r],mask),p,r,k)
    rows=[]
    for lam in PENALTIES:
        for m,vals in cands.items():
            v,p,e,a,r,k=min(vals,key=lambda z:z[0]+lam*z[1]);rows.append((seed,kind,noise,lam,m,v,p,e,a,r,k,0.))
    return rows

if __name__=='__main__':
    rows=[]
    for kind in ('mixed','sparse','unstructured','digits'):
        for noise in ((.25,1.) if kind!='digits' else (0.,)):
            for seed in range(5):rows.extend(run(seed,kind,noise))
    with open(sys.argv[1],'w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(('seed','kind','noise','lambda','method','val_mse','parameters','test_rmse','accuracy','rank','residuals','exact_error'));w.writerows(rows)
