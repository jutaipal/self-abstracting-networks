import numpy as np
from scipy.stats import norm
from sklearn.linear_model import Lasso, Ridge

def run(seed,null=False):
 g=np.random.default_rng(seed); i,j=np.triu_indices(24,1); k=len(i); beta=np.zeros(k)
 if not null: beta[g.choice(k,8,False)]=g.choice([-1.,1.],8)*np.array([12,6,1,1,1,1,1,1])
 def sample(n):
  x=g.random((n,24))<.18; z=(x[:,i]&x[:,j]).astype(float); return z,z@beta+g.normal(size=n)
 a,y=sample(4000); b,v=sample(4000); c,w=sample(4000); t,u=sample(4000)
 def score(z,r):
  z=z-z.mean(0); return z.T@(r-r.mean())/(np.sqrt((z*z).sum(0))*r.std()+1e-12)
 out=[]
 def record(coef):
  weak=(abs(beta)==1); out.append([np.sum(weak&(abs(coef-beta)<.707)),np.sum((beta==0)&(abs(coef)>.5)),np.mean((t@(coef-beta))**2)])
 for rec in (False,True):
  m=np.zeros(k,bool); coef=np.zeros(k)
  for step in range(12 if rec else 1):
   s=score(a,y-a@coef); h=score(b,v-b@coef); hit=(abs(s)>2)&~m&(s*h>0)&(abs(h)>norm.isf(.05/(2*k*12)))
   if not hit.any(): break
   if rec:m[np.argmax(np.where(hit,abs(s),-1))]=True
   else:m|=hit
   z=c[:,m]; coef[m]=np.linalg.solve(z.T@z+np.eye(m.sum()),z.T@w)
  record(coef)
 x=np.vstack([a,c]); yy=np.r_[y,w]
 for cls,grid in [(Lasso,np.geomspace(.0003,.1,12)),(Ridge,np.geomspace(.1,1000,12))]:
  models=[cls(alpha=p,fit_intercept=False).fit(x,yy) for p in grid]; best=min(models,key=lambda m:np.mean((m.predict(b)-v)**2)); record(cls(alpha=best.alpha,fit_intercept=False).fit(np.vstack([x,b]),np.r_[yy,v]).coef_)
 return np.array(out)
if __name__=='__main__':
 for null in (False,True):
  a=np.array([run(s,null) for s in range(54000,54012)]); assert np.array_equal(a[0],run(54000,null)); print(null,a.mean(0),flush=True); np.save(str(null)+'.npy',a)
