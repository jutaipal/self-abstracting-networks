"""Predict from archived positional and spectral weights, no labels required.
The input must be an N-by-80 uint8 array encoding A,C,G,T as 0,1,2,3.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.special import ndtr
from replay import predict
from fast_pooled import FastPooled

def run(x,n=1000000,calibrated=True):
    model=json.loads(Path('fixed.json').read_text())
    raw=predict(x,model)
    with np.load('scaled_corrections.npz',allow_pickle=False) as z:
        for k,tilt in [(8,False),(6,True)]:
            raw+=FastPooled(x,k,tilt).forward(z[f'b{k}_{n}'])+z[f'm{k}_{n}']
    if not calibrated:return raw
    a,b,c,d=json.loads(Path('calibration.json').read_text())[f'spectrum{n//1000}']['fitted_cdf']
    return a+b*ndtr((raw-c)/d)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='x_eval.npy')
    p.add_argument('--out',default='replayed.npy')
    p.add_argument('--n',type=int,choices=(600000,1000000),default=1000000)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--check',action='store_true',help='compare with the previously frozen experiment predictions')
    a=p.parse_args();x=np.load(a.input,mmap_mode='r')
    pred=run(x,a.n,not a.raw)
    if a.check:
        k=f'spectrum{a.n//1000}_'+('raw' if a.raw else 'fit_cdf')
        with np.load('frozen_predictions.npz') as z:
            np.testing.assert_allclose(pred,z[k],rtol=1e-12,atol=1e-10)
        print('PASS frozen prediction replay:',k)
    np.save(a.out,pred)
