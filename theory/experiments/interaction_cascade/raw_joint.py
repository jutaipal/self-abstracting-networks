"""Joint raw-input alternating least squares, same factorized prediction family."""
import numpy as np
from experiment import features,fit_bank,D,J,R

def heads(data,u,v,w,lam=.3):
    out=[]
    for d in data:
        X,y=features(d,u,v,w)
        out.append(np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@y))
    return out

def als(A,u,v,w,steps=25):
    v=v.copy();w=w.copy()
    for _ in range(steps):
        H=heads(A,u,v,w); G=np.eye(D*R)*.3; g=np.zeros(D*R)
        for (x,z,t,y),h in zip(A,H):
            a=x@u; q=h[1:1+R]; M=h[1+R:].reshape(R,R)
            L=(q+(t@w)@M.T)*a[:,None]; F=np.einsum('ni,nj->nij',z,L).reshape(len(y),-1)
            G+=F.T@F;g+=F.T@(y-a*h[0])
        v=np.linalg.qr(np.linalg.solve(G,g).reshape(D,R))[0]
        H=heads(A,u,v,w); G=np.eye(D*R)*.3; g=np.zeros(D*R)
        for (x,z,t,y),h in zip(A,H):
            a=x@u;b=z@v;q=h[1:1+R];M=h[1+R:].reshape(R,R)
            L=(b@M)*a[:,None];F=np.einsum('ni,nj->nij',t,L).reshape(len(y),-1)
            G+=F.T@F;g+=F.T@(y-a*(h[0]+b@q))
        w=np.linalg.qr(np.linalg.solve(G,g).reshape(D,R))[0]
    return v,w

def joint_banks(A,B,u,starts):
    candidates=[]
    for v,w in starts:
        v,w=als(A,u,v,w);bank=[(u,v,w)]*J; h,r=fit_bank(A,B,bank)
        score=sum(len(b[-1])*x for b,x in zip(B,r))/sum(len(b[-1]) for b in B)
        candidates.append((score,bank))
    return min(candidates,key=lambda x:x[0])[1]
