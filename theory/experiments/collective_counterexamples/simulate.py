"""Numerical illustration, not proof, of the collective-edit detection window."""
import numpy as np
from scipy.stats import norm, chi2
r=np.random.default_rng(20261217)
print("m\tdelta\tkappa\tguided_power\tenergy_power\tguided_null\tenergy_null")
for m in (256,1024,4096,16384,65536):
    d=m**(-3/8); rho=1.; count=np.zeros(4); kapp=0; n=2000
    for k in range(0,n,25):
        s=r.choice([-1.,1.],(25,m)); w=rho*s+r.normal(size=s.shape)
        t=np.tanh(rho*w); q=(t*t).sum(1); g=r.normal(size=s.shape)
        y=d*s+g
        z=(t*y).sum(1)/np.sqrt(q); z0=(t*g).sum(1)/np.sqrt(q)
        u=(y*y).sum(1); u0=(g*g).sum(1)
        v=norm.ppf(.95); w0=chi2.ppf(.95,m)
        count+=np.array([(z>v).sum(),(u>w0).sum(),(z0>v).sum(),(u0>w0).sum()])
        kapp+=q.sum()/m
    print(m,d,kapp/n,*(count/n),sep="\t")
