import numpy as np
from san.hasa.crossed_response import sign_probability
from controls import simulate
from benchmark import null_panel
def score(z,i=0):
    combined=[]
    for q,n in zip(z,[12,4,4]):
        s,d,x,y=q
        stats=[]
        for mask in [s+d==0,q[i]==1]:
            X,Y=x[mask],y[mask]
            idx=X.argsort(kind="stable")
            k=np.arange(len(X))%(2*n)
            g=np.empty(len(X),dtype=int)
            g[idx]=np.minimum(k,2*n-1-k)
            v=X-(np.bincount(g,X)/np.bincount(g))[g]
            w=np.bincount(g,v*v)
            b=np.bincount(g,v*Y)
            stats.append((w,b))
        (w,u),(v,b)=stats
        combined.extend((u*v-b*w)/(w+v))
    return sign_probability(combined)
if __name__=='__main__':
    a=np.load("../local.npz")
    p=[(s.astype(int),d.astype(int),x,y) for j in range(4) for s,d,x,y in [a['ISCA'+str(j)]]]
    for start in (72000,83300):
        ps=np.array([score(simulate(p,"source",.55,s)) for s in range(start,start+32)])
        print(start,sum(ps<=2**-14),ps.max(),ps)
