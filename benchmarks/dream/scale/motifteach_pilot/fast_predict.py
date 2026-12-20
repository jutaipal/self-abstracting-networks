"""Native matrix-free inference; validation against actual PyTorch forward."""
from pathlib import Path
import ctypes as ct
import numpy as np
from pilot import CNN,pred,K
lib=ct.CDLL(str(Path(__file__).resolve().with_name('fast_predict_native.so')))
P=ct.c_void_p
lib.predict.argtypes=[ct.c_int,P,P,P,P,ct.c_float,P,P]
lib.predict.restype=None
def native(model,x,chunk=None):
    x=np.ascontiguousarray(x,np.uint8)
    assert x.ndim==2 and x.shape[1]==80 and x.max()<4
    s=model.state_dict()
    w,b,r=[np.ascontiguousarray(s[k].detach().cpu().numpy(),np.float32) for k in ('filters','bias','readout')]
    y=np.empty(len(x),np.float64);c=np.empty((len(x),K),np.float64)
    lib.predict(len(x),x.ctypes.data,w.ctypes.data,b.ctypes.data,r.ctypes.data,float(s['intercept']),y.ctypes.data,c.ctypes.data)
    assert np.isfinite(y).all() and np.isfinite(c).all()
    return y,c
if __name__=='__main__':
    import torch,time
    torch.set_num_threads(2)
    m=CNN();m.load_state_dict(torch.load('pwm_1729.pt',weights_only=True)['model'])
    x=np.load('scaled.npz')['x'][300000:301024]
    t=time.monotonic();a,b=native(m,x);print('native elapsed',time.monotonic()-t,flush=True)
    p,c=pred(m,x,chunk=256)
    np.testing.assert_allclose(a,p,atol=3e-6,rtol=1e-5)
    np.testing.assert_allclose(b,c,atol=1e-6,rtol=1e-5)
    print('PASS native vs PyTorch inference',float(np.max(abs(a-p))),flush=True)
