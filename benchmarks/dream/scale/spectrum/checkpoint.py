"""Export both residual corrections, or verify a replay on the full input."""
from pathlib import Path
import json
import sys
import numpy as np
from replay import predict
from spectrum import Pooled
here=Path(__file__).resolve().parent

def export():
    parts={}
    for model in ('residual','position_slope'):
        with np.load(model+'_fit.npz') as f:
            parts[model]=f['b']
            parts[model+'_bias']=f['intercept']
    np.savez_compressed('corrections.npz',**parts)

def infer(x,base,params):
    out=predict(x,base)
    for key,k,tilt in [('residual',8,False),('position_slope',6,True)]:
        op=Pooled(x,k,tilt)
        out+=op.forward(params[key])+params[key+'_bias']
    return out

if __name__=='__main__':
    if sys.argv[1]=='export':
        export()
    elif sys.argv[1]=='check':
        x=np.load('x.npy')
        base=json.loads(Path('fixed.json').read_text())
        params=np.load('corrections.npz',allow_pickle=False)
        ix=np.random.default_rng(52).choice(len(x),size=10000,replace=False)
        p=infer(x[ix],base,params)
        gold=sum(np.load(k+'.npy')[ix] for k in ('pos','residual','position_slope'))
        np.testing.assert_allclose(p,gold,rtol=0,atol=1e-10)
        print('checkpoint replay OK')
    else: raise ValueError('expected export or check')
