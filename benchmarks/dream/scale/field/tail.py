"""Post hoc diagnostic for the tail identity. Keep the fitted models fixed."""
import csv
import numpy as np
from features import extract
from compress import components
from refresh import predict_update
from fit_field import N

d=np.load('holdout.npz')
a=extract(d['x'])
y=d['y'].astype(float)
p=a[:,0]+predict_update(d['x'],np.load('update.npz'))
m=components(a,np.load('modes.npz'))
p+=m[:,:10].sum(1)
tail=m[:,10:].sum(1)
freq=(np.load('stage.npy',mmap_mode='r')[:N,51:101]>=100).mean(0)
rare=(a[:,51:101][:,(freq>0)&(freq<=.01)]>=100).any(1)
with open('tail.tsv','w') as f:
    w=csv.writer(f,delimiter='\t',lineterminator='\n')
    w.writerow(['subset','n','alignment','energy','optimal_multiplier_in_sample','delta_mse'])
    for group,ix in [('all',np.ones(len(p),bool)),('rare',rare),('rest',~rare)]:
        r=(y-p)[ix]
        t=tail[ix]
        alignment=np.mean(r*t)
        energy=np.mean(t*t)
        delta=np.mean(r*r-(r-t)**2)
        np.testing.assert_allclose(delta,2*alignment-energy,atol=1e-12)
        w.writerow([group,ix.sum(),alignment,energy,alignment/energy,delta])
