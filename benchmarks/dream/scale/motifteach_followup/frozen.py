"""Read only our pinned, trusted float32 checkpoint, without installing torch.
The restricted unpickler recognizes only the three constructors in that
specific PyTorch archive. Validate shapes, dtype, storage and hash first.
"""
import ctypes as C
import hashlib,io,pickle,zipfile,collections,os
from pathlib import Path
import numpy as np
from scipy.special import expit

K=64; M=50; W=17; L=80
PARENT=Path(os.environ.get('DREAM_MOTIFTEACH_PILOT',str(Path(__file__).resolve().parent.parent/'motifteach_pilot')))
# This exact checkpoint SHA is verified independently against the Git blob.
EXPECTED='47d6409b571b05406163ae38853071f5ca9d7a86'
def gitsha(path):
    b=Path(path).read_bytes()
    return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()

def load_checkpoint(path=PARENT/'pwm_1729.pt'):
    assert gitsha(path)==EXPECTED, 'checkpoint content differs from pinned archive'
    with zipfile.ZipFile(path) as z:
        files=z.namelist()
        root=next(f for f in files if f.endswith('/data.pkl')).rsplit('/',1)[0]
        class FloatStorage:pass
        def rebuild(storage,offset,size,stride,grad,hooks):
            count=int(np.prod(size,dtype=int))
            assert offset==0 and count==len(storage)
            expected=tuple(int(np.prod(size[i+1:],dtype=int)) for i in range(len(size)))
            assert tuple(stride)==expected
            return storage.reshape(size).copy()
        class Restricted(pickle.Unpickler):
            def find_class(self,module,name):
                allowed={('collections','OrderedDict'):collections.OrderedDict,
                    ('torch._utils','_rebuild_tensor_v2'):rebuild,
                    ('torch','FloatStorage'):FloatStorage}
                if (module,name) not in allowed:raise pickle.UnpicklingError('unrecognized constructor')
                return allowed[module,name]
            def persistent_load(self,pid):
                typ,storage,key,location,n=pid
                assert typ=='storage' and storage is FloatStorage and location=='cpu' and key.isdigit()
                raw=z.read(root+'/data/'+key)
                assert len(raw)==4*n
                return np.frombuffer(raw,dtype='<f4')
        d=Restricted(io.BytesIO(z.read(root+'/data.pkl'))).load()
    assert d['arm']=='pwm' and d['seed']==1729
    assert {k:a.shape for k,a in d['model'].items()}=={
        'filters':(64,4,17),'bias':(64,),'readout':(64,2,2,4),'intercept':()}
    return d

def calc(x,weights,grad=False):
    """Vectorized exact differentiable forward and analytic gradient x input.
    x may be a onehot array (n,4,80) with values off the simplex for FD.
    """
    n=len(x);w=np.concatenate((weights['filters'],weights['filters'][:,::-1,::-1]),axis=0).reshape(2*K,-1)
    bias=np.tile(weights['bias'],2)
    r=weights['readout'].transpose(1,0,2,3).reshape(2*K,2,4)
    a=np.lib.stride_tricks.sliding_window_view(np.pad(x,((0,0),(0,0),(W//2,W//2))),W,axis=2).transpose(0,2,1,3).copy()
    z=(a.reshape(n,L,-1) @ w.T+bias).reshape(n,4,20,2*K)
    h=np.logaddexp(0.,z)-np.log(2.)
    v=3*h; mx=v.max(2,keepdims=True);ev=np.exp(v-mx);norm=ev.sum(2,keepdims=True)
    gm=h.mean(2);gs=((mx+np.log(norm)).squeeze(2)-np.log(20))/3
    c=(gm*r[:,0,:].T+gs*r[:,1,:].T).sum(1).reshape(n,2,K).sum(1)
    out=c.sum(1)+float(weights['intercept'])
    if not grad:return out,c
    dh=r[:,0,:].T[None,:,None,:]/20 + (ev/norm)*r[:,1,:].T[None,:,None,:]
    dz=(dh*expit(z)).reshape(n,L,2*K)
    wg=(dz@w).reshape(n,L,4,W)
    obs=np.sum(wg*a,axis=2)
    att=np.zeros((n,L),dtype=obs.dtype)
    for j in range(W):
        t=max(0,W//2-j);u=min(L,L+W//2-j)
        att[:,t+j-W//2:u+j-W//2]+=obs[:,t:u,j]
    return out,c,att
def encode(x):
    return np.eye(4,dtype=np.float64)[x].transpose(0,2,1)

def native(x,d):
    lib=C.CDLL(str((PARENT/'fast_predict_native.so').resolve()))
    p=C.c_void_p
    lib.predict.argtypes=[C.c_int,p,p,p,p,C.c_float,p,p];lib.predict.restype=None
    m=d['model'];x=np.ascontiguousarray(x,np.uint8); assert x.shape[1:]==(80,) and x.max()<4
    w,b,r=[np.ascontiguousarray(m[k],dtype=np.float32) for k in ('filters','bias','readout')]
    out=np.empty(len(x),np.float64);c=np.empty((len(x),K),np.float64)
    lib.predict(len(x),x.ctypes.data,w.ctypes.data,b.ctypes.data,r.ctypes.data,float(m['intercept']),out.ctypes.data,c.ctypes.data)
    assert np.isfinite(out).all() and np.isfinite(c).all()
    return out,c

def check(d,x):
    w=d['model'];u=encode(x[:12]);out,c,att=calc(u,w,True)
    a,b=native(x[:12],d)
    np.testing.assert_allclose(out,a,rtol=1e-5,atol=2e-6)
    np.testing.assert_allclose(c,b,rtol=1e-5,atol=1e-6)
    rng=np.random.default_rng(371)
    for _ in range(24):
        i=int(rng.integers(len(u)));p=int(rng.integers(80));s=x[i,p];v=u[i:i+1].copy()
        eps=1e-5;v[0,s,p]+=eps;hi=calc(v,w)[0][0];v[0,s,p]-=2*eps;lo=calc(v,w)[0][0]
        np.testing.assert_allclose((hi-lo)/(2*eps),att[i,p],rtol=2e-6,atol=1e-8)
    print('PASS restricted checkpoint; NumPy analytic forward/native equivalence; 24 finite differences',flush=True)

if __name__=='__main__':check(load_checkpoint(),np.load(PARENT/'scaled.npz')['x'][:12])
