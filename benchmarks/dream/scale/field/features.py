"""Decompose the original checkpoint into additive, spatial and spectral parts."""
from pathlib import Path
import ctypes as ct
import json
import sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'spectrum'))
from spectrum import Pooled

def unpack(x,base):
    x=np.require(x,dtype=np.uint8,requirements=['C'])
    assert x.shape[1:]==(80,) and x.max()<4
    p=base['source_model']['pfm_effective']
    widths=np.array(list(map(len,p)),dtype=np.int32)
    scores=np.ascontiguousarray(np.log(4*np.vstack(p)),dtype=np.float64)
    b=np.ascontiguousarray(base['readout_coeff'],dtype=np.float64)
    assert len(p)==50 and widths.min()>0 and widths.max()<=80
    assert scores.shape==(sum(widths),4) and b.shape==(1234,)
    out=np.zeros((len(x),162))
    fn=ct.CDLL(str(here/'extract.so')).unpack
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5
    fn.restype=None
    fn(len(x),50,*(v.ctypes.data for v in [x,widths,scores,b,out]))
    return out

def decompose(x,base,params):
    raw=unpack(x,base)
    bins=raw[:,150:].reshape(-1,3,4)
    np.testing.assert_allclose(bins[:,1:].sum((1,2)),raw[:,:50].sum(1),atol=1e-11)
    bias=base['readout_intercept']
    spectral=[]
    for key,k,tilt in [('residual',8,False),('position_slope',6,True)]:
        op=Pooled(x,k,tilt)
        bias+=params[key+'_bias']
        for v in op.parity(params[key]):
            for mask in [op.degree<=2,(op.degree>=3)&(op.degree<=4),op.degree>=5]:
                a=v*mask*op.scale
                idx=op.X.indices.reshape(-1,80)
                t=op.lut(a)[idx]
                if tilt:
                    t*=np.arange(80)-39.5
                    t+=op.lut(a*op.mid)[idx]
                spectral.append(t.reshape(-1,4,20).sum(2))
    field=np.concatenate([bins,np.stack(spectral,axis=1)],axis=1)
    return np.column_stack([bias+field.sum((1,2)),raw[:,:150],field.reshape(len(x),-1)])

def extract(x):
    base=json.loads(Path('fixed.json').read_text())
    with np.load('corrections.npz',allow_pickle=False) as params:
        return np.vstack([decompose(x[i:i+20000],base,params) for i in range(0,len(x),20000)])

if __name__=='__main__':
    np.save('stage.npy',extract(np.load('second.npz')['x']))
