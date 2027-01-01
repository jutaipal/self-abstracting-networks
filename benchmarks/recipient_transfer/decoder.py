import numpy as np
from san.hasa.residual_transfer import DenseReLU, _Reader, join_residual, _restore


def decode(data):
    src = _Reader(data)
    tag,divisor,n,p,size,exact = src.field("<4sIBBBB")
    a,b,c,d = src.field("<4H")
    if (tag,n,size)!=(b"RCT1",3,6) or exact>1 or bytes(src.take(6))!=bytes([5,12,4,31,3,0]):
        raise ValueError("expected online model")

    def layer(m,n):
        bias = np.frombuffer(src.take(4*n),"<f4").copy()
        def band(k):
            return src.band((m//k,n),None)
        if src.take(1)[0]:
            return join_residual([band(k) for k in (16,16,8,4,2)]),bias
        return band(1),bias

    def restore(r,x):
        u = v = 0
        n = len(r)
        for i in range(n):
            gain = min(31,max(0,(16*u+v//2)//max(1,v)))
            scale = 4096*(n+2*i)
            y = x[i]@x[:i].T@r[:i]
            h = np.clip((2*n*y+scale//2)//scale,-32767,32767)
            r[i] += (h*gain+8)//16
            u += int(h@r[i])
            v += int(h@h)

    middle,b2 = layer(b,c)
    first,b1 = layer(a,b)
    last,b3 = layer(c,d)
    x = np.clip(np.floor(middle*2.**(5-p)+.5),-127,127).astype(np.int64)
    restore(first.T,x)
    restore(last,x.T)
    weights = tuple(w.astype(np.float32)*np.float32(2.**-p) for w in (first,middle,last))
    model = DenseReLU(weights,(b1,b2,b3),divisor)
    if exact:
        model = _restore(model,src.take(src.field("<I")[0]))
    if src.pos!=len(data):
        raise ValueError("trailing data")
    return model
