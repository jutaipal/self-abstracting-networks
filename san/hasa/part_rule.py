"""Decoder of a pair-of-score predictor. No pixels, labels or network."""
import numpy as np


def predict(rule,parts):
    if parts.ndim!=4 or parts.shape[2:]!=(2,10) or parts.dtype!=np.float32:
        raise ValueError("expected model x case x two x ten float32")
    n,m = parts.shape[:2]
    code = memoryview(rule)
    def take(count):
        nonlocal code
        if len(code)<count:
            raise ValueError("short rule")
        head,code = code[:count],code[count:]
        return head
    mode,k = take(2)
    if mode>2 or k>2 or (mode==0 and k):
        raise ValueError("bad rule header")
    a,b = np.moveaxis(parts.astype(float)/8,2,0)
    ops = (abs,lambda v:np.maximum(0,v),np.add,np.subtract,np.multiply,np.maximum)
    def term(depth=0):
        tag, = take(1)
        if tag>7 or depth>8:
            raise ValueError("invalid operation")
        if tag<2:
            return (a,b)[tag]
        f = ops[tag-2]
        return f(term(depth+1)) if tag<4 else f(term(depth+1),term(depth+1))
    features = np.stack([a,b]+[term() for _ in range(k)],axis=2)
    bias = np.frombuffer(take(n*40),"<f4").reshape(n,1,10)
    value = parts.astype(float).sum(2)+bias
    if mode:
        step = np.frombuffer(take(n*4),"<f4").reshape(n,1,1).astype(float)
        dim = (k+2)*(10 if mode==2 else 1)
        w = np.frombuffer(take(n*dim*10),"i1").reshape(n,dim,10)*step
        if mode==2:
            value += np.einsum("nmi,nij->nmj",features.reshape(n,m,-1),w,optimize=False)
        else:
            value += (features*w[:,None]).sum(2)
    if len(code) or not np.isfinite(value).all():
        raise ValueError("bad prediction")
    return value


def restore(packet,parts):
    """Restore a score archive when the two score arrays are available."""
    import struct
    from .logit_stream import decode
    if len(packet)<2:
        raise ValueError("short model")
    size, = struct.unpack_from("<H",packet)
    return decode(packet[2+size:],predict(packet[2:2+size],parts))
