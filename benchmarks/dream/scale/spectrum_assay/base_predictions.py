"""Replay archived positional biological model; cache training and eval inputs
without accessing eval labels. Then replay frozen 300k spectrum correction."""
import time,json
from pathlib import Path
import numpy as np
from replay import predict
from fast_pooled import FastPooled

def main():
    t=time.monotonic()
    model=json.loads(Path('fixed.json').read_text())
    x=np.load('x_eval.npy',mmap_mode='r')
    p=predict(x,model)
    np.save('base_eval.npy',p)
    with np.load('corrections.npz',allow_pickle=False) as z:
        a=FastPooled(x,8).forward(z['residual'])+z['residual_bias']
        b=FastPooled(x,6,True).forward(z['position_slope'])+z['position_slope_bias']
    np.save('spectrum300_eval.npy',p+a+b)
    y=np.load('y_validation.npy').astype(float)
    base_mse=np.mean((p[:len(y)]-y)**2);spec_mse=np.mean((p[:len(y)]+a[:len(y)]+b[:len(y)]-y)**2)
    assert np.isclose(base_mse,3.2667956,rtol=0,atol=1e-6)
    assert np.isclose(spec_mse,3.0930235,rtol=0,atol=1e-6)
    print('Archived validation reproduced',base_mse,spec_mse,'seconds',round(time.monotonic()-t,1),flush=True)
    x=np.load('x_train.npy',mmap_mode='r')
    out=np.lib.format.open_memmap('base_train.npy',mode='w+',dtype=np.float64,shape=(len(x),))
    for i in range(0,len(x),100000):
        z=x[i:i+100000]
        out[i:i+len(z)]=predict(z,model)
        out.flush()
        print('base fit replay',i+len(z),'/',len(x),'seconds',round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()
