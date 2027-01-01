import numpy as np
from scipy.stats import t,f
from controls import simulate

def interval(segments,alpha=2**-14):
    L=[]
    for x,y in segments:
        z=np.column_stack((x[1:],x[:-1],y[1:],y[:-1]))
        L.append(z)
    T=np.array([np.column_stack([np.ones(513),-np.linspace(-1,1,513)])]).reshape(-1,2)
    def quad(A):return (T@(A.T@A)*T).sum(axis=1)
    def stack(B):return np.concatenate([v-v.mean(0) for v in B])
    def residual(B):
        X,Y=np.hsplit(stack(B),2)
        v,_,r,_=np.linalg.lstsq(X,Y,rcond=None)
        return quad(Y-X@v),len(X)-3-r
    a,b=[residual([v[1::2]+sgn*v[:len(v)//2*2:2] for v in L]) for sgn in [1,-1]]
    F=f.isf(alpha/8,a[1],b[1])
    valid=(a[0]/b[0]<F)&(a[0]/b[0]>1/F)
    x,y=np.hsplit(stack(L),2)
    df=len(x)-4
    u=quad(x)
    h=((T@(x.T@y))*T).sum(axis=1)/u
    r=t.isf(alpha/8,df)*np.sqrt((quad(y)/u-h*h)/df)
    return [min((h-r)[valid]),max((h+r)[valid]),sum(valid)]
if __name__=='__main__':
    a=np.load("../local.npz")
    p=[(s.astype(int),d.astype(int),x,y) for j in range(4) for s,d,x,y in [a['ISCA'+str(j)]]]
    for seed in range(83300,83332):
        z=simulate(p,'source',.55,seed)
        A,B=[interval([(x[(s==i)&(d==0)], y[(s==i)&(d==0)]) for s,d,x,y in z[:3]]) for i in (0,1)]
        print(seed,np.round(A,3),np.round(B,3),round(max(A[0]-B[1],B[0]-A[1]),3))
