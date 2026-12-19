"""Frozen predictions and sufficient statistics for the new correction."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'field'))
from features import extract
from compress import components
from refresh import predict_update
from gate import infer,slope
from fit_field import predict

def signals(a,x):
    f=a[:,0]
    u=predict_update(x,np.load('update.npz'))
    with np.load('heads.npz') as heads, np.load('gates.npz') as gates:
        d=slope(f,heads['calibrate'])
        t=f+infer(a,heads['calibrate'],gates['tangent'],'tangent')+d*u
        random=f+predict(a,'random',heads['random'])+u
    m=components(a,np.load('modes.npz'))
    p=f+u+m[:,:10].sum(1)
    return np.column_stack([p,t,random,d,u,m[:,1:]])

def generate(x,a=None):
    return np.vstack([signals(extract(x[i:i+20000]) if a is None else a[i:i+20000],
                              x[i:i+20000]) for i in range(0,len(x),20000)])

if __name__=='__main__':
    x=np.load('rep_fit.npz')['x']
    a=np.load('rep_train_features.npy',mmap_mode='r')
    np.save('rep_fit_signals.npy',generate(x,a))
