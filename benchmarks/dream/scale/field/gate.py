"""Fit a shared sensitivity gate using the slope of the calibrated frozen score."""
import csv
import numpy as np
from fit_field import N,design,fit

def curve(f,c):
    a=np.asarray(f).reshape(-1,1)
    return a[:,0]+c[0]+design(a,'calibrate')@c[1:]

def slope(f,c):
    # Secant averaged over a one-unit neighbourhood of the frozen score.
    return curve(f+.5,c)-curve(f-.5,c)

def features(a,c,model):
    z=design(a,'additive')
    if model=='constant':
        return z
    d=slope(a[:,0],c)[:,None]
    gated=d*z[:,17:]
    if model=='tangent':
        return np.column_stack([z[:,:17],d,gated])
    if model=='both':
        return np.column_stack([z,d,gated])
    raise ValueError(model)

def infer(a,c,coef,model):
    return np.concatenate([coef[0]+features(a[i:i+4096],c,model)@coef[1:] for i in range(0,len(a),4096)])

if __name__=='__main__':
    a=np.load('stage.npy',mmap_mode='r')
    r=np.load('second.npz')['y']-a[:,0]
    c=np.load('heads.npz')['calibrate']
    u=np.load('update.npy')[N:]
    d=slope(a[N:,0],c)
    out={}
    with open('gate.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['model','columns','penalty','mse','plus_refresh','plus_gated_refresh'])
        for model in ('tangent','both'):
            coef,h=fit(a,r,model,lambda x,m:features(x,c,m))
            err=r[N:]-infer(a[N:],c,coef,model)
            out[model]=coef
            row=[model,len(coef)-1,h,*[np.mean((err-wt*u)**2) for wt in [0,1,d]]]
            w.writerow(row)
            print(row,flush=True)
    np.savez_compressed('gates.npz',**out)
