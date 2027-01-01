"""Predict using Gaia observables only on test systems. No G.1 test inputs."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import brentq
from design import read,save
from compose import bind,join

SUN = 1.3271244e20/6.957e8/299792458./1000


def predict(data,locked,output):
    gaia = read(data/'gaia.csv')
    train = {r['id']:r for r in read(data/'training.csv')}
    assert set(train)=={r['id'] for r in gaia if r['group']=='new'}
    assert len(train)==33 and len(set(r['gaia'] for r in gaia))==len(gaia)==50
    x = np.array([[1,float(r['G'])+5*np.log10(float(r['parallax_mas']))-10,
                   float(r['BP'])-float(r['RP'])] for r in gaia])
    tr = np.array([r['group']=='new' for r in gaia])
    te = np.array([r['group']=='spy' for r in gaia])
    assert te.sum()==16 and not (tr & te).any() and (~(tr | te)).sum()==1
    targets = np.array([[float(train[r['id']][k]) for k in ('R','T','v_kms')]
                        for r in gaia if r['id'] in train])
    weights = np.linalg.lstsq(x[tr],np.log(targets),rcond=None)[0]
    r,t,direct = np.exp(x[te]@weights).T
    old = json.loads(locked.read_text())
    law = old['candidates'][old['chosen']]
    assert law['gamma']=='8/5' and law['cutoff'] and law['temperature']
    a,b = law['weights']
    link = bind('stellar_structure','velocity_shift')
    assert join(link)==('stellar_structure','velocity_shift')
    def radius(m,temp):
        return np.exp(a)*(temp/10000)**b*m**(-.5)*np.sqrt(1-(m/1.44)**(4/3))
    mass = np.array([brentq(lambda m:radius(m,temp)-rr,1e-6,1.44)
                     for rr,temp in zip(r,t,strict=True)])
    np.testing.assert_allclose(radius(mass,t),r,rtol=1e-10,atol=0)
    u = (r/.0112)**2
    cold = 1.433*(2/(u+np.sqrt(u*u+4)))**1.5
    np.testing.assert_allclose(.0112*np.sqrt((1.433/cold)**(2/3)-(cold/1.433)**(2/3)),r)
    predictions = dict(inverse=SUN*mass/r,cold=SUN*cold/r,constant_mass=SUN*.60/r,
                       direct=direct,median=np.full(len(t),np.median(targets[:,2])))
    save(output,dict(ids=[r['id'] for r in gaia if r['group']=='spy'],R=r,T=t,M=mass,
          absolute_G=x[te,1],colour=x[te,2],weights=weights,prior=law['weights'],
          sc=link.to_dict(),velocity_kms=predictions))


if __name__=='__main__':
    predict(*map(Path,sys.argv[1:]))
