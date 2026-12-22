"""Oracle binary-feature interaction pilot; no sequence detector learning."""
import numpy as np
from scipy.stats import norm
def run(seed, null=False):
    g=np.random.default_rng(seed)
    d=40; i,j=np.triu_indices(d,1); k=len(i)
    beta=np.zeros(k)
    if not null: beta[g.choice(k,8,replace=False)]=g.choice([-2.,2.],8)
    def sample():
        x=g.random((4000,d))<.12
        z=(x[:,i]&x[:,j]).astype(float)
        return z,z@beta+g.normal(size=len(x))
    a,y=sample(); b,v=sample(); c,w=sample(); t,u=sample()
    def score(z,r):
        z=z-z.mean(0); r=r-r.mean()
        return z.T@r/(np.sqrt((z*z).sum(0))*r.std()+1e-12)
    s,h=score(a,y),score(b,v)
    masks=[abs(s)>2, (abs(s)>2)&(s*h>0)&(abs(h)>2),
           (abs(s)>2)&(s*h>0)&(abs(h)>norm.isf(.05/(2*max(1,(abs(s)>2).sum())))),np.ones(k,bool)]
    out=[]
    for m in masks:
        z=c[:,m]; coef=np.zeros(k)
        if m.any(): coef[m]=np.linalg.solve(z.T@z+np.eye(m.sum()),z.T@w)
        out.append([((abs(coef-beta)<abs(beta)*.707)&(beta!=0)).sum(),(m&(beta==0)).sum(),np.mean((t@(coef-beta))**2)])
    return np.array(out)
if __name__=='__main__':
    for null in (False,True):
        a=np.array([run(s,null) for s in range(51000,51020)])
        assert np.array_equal(run(51000,null),run(51000,null))
        print(null,a.mean(0))
