"""Exact float32 response archive. Only a predictor's mean is optional."""
import struct
import numpy as np

TOTAL = 1<<18
L = 1<<23


def cdf(scale,keys):
    j = np.arange(-1024,1025,dtype=np.int32)
    x = (np.minimum(abs(j),1020).astype("<u4")<<21).view("<f4").astype(float)*np.sign(j)
    t = np.clip((x[None,:]-keys[:,None]/8.)*(16./scale),-60,60)
    return (np.arange(2049)+np.rint((TOTAL-2048)/(1+np.exp(-t)))).astype(np.int32)


def index(mean,scale):
    keys,rows = np.unique(np.clip(np.rint(mean.ravel()*8),-512,511).astype(int),return_inverse=True)
    return cdf(scale,keys),rows


def decode(blob,mean=None):
    if len(blob)<13:
        raise ValueError("short float archive")
    magic,n,m,scale = struct.unpack_from("<4sHHB",blob)
    if magic!=b"LS01" or not (1<=n<=256 and 1<=m and n*m<=400000 and scale):
        raise ValueError("invalid header")
    count = n*m*10
    k = 9+(count*21+7)//8
    if len(blob)<k+4:
        raise ValueError("truncated floats")
    if mean is None:
        mean = np.zeros((n,m,10))
    if mean.shape!=(n,m,10) or not np.isfinite(mean).all():
        raise ValueError("expected matching part predictions")
    table,rows = index(mean,scale)
    buf = memoryview(blob)
    low = np.unpackbits(np.frombuffer(buf[9:k],np.uint8),bitorder="little")
    if low[count*21:].any():
        raise ValueError("padding")
    tail = np.packbits(np.pad(low[:count*21].reshape(count,21),((0,0),(0,11))),axis=1,bitorder="little")
    words = tail.view("<u4").ravel()
    state, = struct.unpack_from("<I",blob,k)
    k += 4
    for i,row in enumerate(rows):
        values = table[row]
        r = state & (TOTAL-1)
        j = int(values.searchsorted(r,"right"))-1
        a,b = int(values[j]),int(values[j+1])
        words[i] |= (2047-j if j<1024 else j-1024)<<21
        state = (state>>18)*(b-a)+r-a
        while state<L:
            if k>=len(buf):
                raise ValueError("truncated residual")
            state = (state<<8)+buf[k]
            k += 1
    if state!=L or k!=len(buf):
        raise ValueError("bad termination")
    return words.view("<f4").reshape(n,m,10)
