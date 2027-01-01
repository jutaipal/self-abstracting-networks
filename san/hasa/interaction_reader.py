"""CI01 decoder for the 64-72-48-32-10 pilot, with no dataset dependency."""
import struct
import numpy as np
from .prefix_reader import decode_collection

WIDTHS = (64,72,48,32,10)
SHAPES = tuple(zip(WIDTHS,WIDTHS[1:]))
MASK = np.concatenate([np.r_[np.full(n*m,j==0),np.ones(m,bool)]
                       for j,(n,m) in enumerate(SHAPES)])
TAIL = (len(MASK)*21+7)//8
KEEP = np.ones(TAIL*8,bool)
KEEP[20:len(MASK)*21:21] = MASK
REMOVE = int((~KEEP).sum())//8
L = 1<<23


def features(net,mode,correction=None):
    # Yield before using any coefficients from the matrix whose signs are next.
    i,j = np.triu_indices(64,1)
    u = np.eye(64)
    h = np.stack((0*u[i],u[i],u[j]))
    d = np.zeros_like(h[0])
    for t,(w,b) in enumerate(zip(net.weights[:-1],net.biases[:-1])):
        w = w.astype(float)
        if mode==0:
            yield w
            continue
        z = h@w+b
        h = np.maximum(0,z)
        q = z[1]+z[2]-z[0]
        a = h[1]+h[2]-h[0]
        r = d@w
        d = np.maximum(q+r,0)-a if correction is None else correction(t,q,a,r)
        yield a+d if mode==1 else d


def gram(z):
    # Preserve scale near zero but limit integer products.
    x = np.rint(np.clip(z,-8,8)*4096).astype(np.int64)
    s = x.sum(0)
    return len(x)*(x.T@x)-s[:,None]*s


def causal(g,seed):
    if seed:
        order = np.random.default_rng(seed).permutation(len(g))
        g = g[np.ix_(order,order)]
    return np.tril(g,-1)


def context(g,signs):
    score = g@signs
    norm = np.maximum(1,np.linalg.norm(g.astype(float),axis=1,keepdims=True))
    return np.sign(score),np.minimum(7,np.floor(2*np.abs(score)/norm)).astype(int)


def decode(blob):
    if not isinstance(blob,bytes) or len(blob)>64*1024**2:
        raise ValueError("expected CI01 bytes")
    buf = memoryview(blob)
    def take(n):
        nonlocal buf
        if not 0<=n<=len(buf):
            raise ValueError("truncated archive")
        a,buf = buf[:n],buf[n:]
        return a
    magic,mode,seed,extra = struct.unpack("<4sBHB",take(8))
    if magic!=b"CI01" or mode>2:
        raise ValueError("invalid header")
    prob = np.asarray(list(take(8)),int)
    if prob.min()<128:
        raise ValueError("bad table")
    take(extra)  # Optional source expressions. The receiver runs the compiled law.
    sig,count,b,k = struct.unpack("<4sHBH",take(9))
    if sig!=b"PFX1" or not 1<=count<=256 or b!=3:
        raise ValueError("book header")
    header = struct.pack("<4sHBH",sig,1,b,k)+bytes(take(3*k))
    result = []
    for _ in range(count):
        n,size = struct.unpack("<HH",take(4))
        raw = take(n)
        cut = n-TAIL+REMOVE
        if cut<19 or size<4:
            raise ValueError("short model")
        tail = np.zeros(TAIL*8,np.uint8)
        tail[KEEP] = np.unpackbits(np.frombuffer(raw[cut:],np.uint8),bitorder="little")
        net, = decode_collection(header+bytes(raw[:cut])+np.packbits(tail,bitorder="little").tobytes())
        if tuple(a.shape for a in net.weights)!=SHAPES:
            raise ValueError("wrong shape")
        state, = struct.unpack("<I",take(4))
        stream = take(size-4)
        offset = 0
        for w,z in zip(net.weights[1:],features(net,mode),strict=True):
            g = causal(gram(z),seed)
            signs = np.zeros_like(w,dtype=np.int64)
            for i in range(len(g)):
                pred,level = context(g[i:i+1],signs)
                p = 128+pred[0]*(prob[level[0]]-128)
                for j,f in enumerate(p.tolist()):
                    y = state & 255
                    bit = int(y>=256-f)
                    state = (state>>8)*(f if bit else 256-f)+y-(256-f if bit else 0)
                    if state<L:
                        if offset>=len(stream):
                            raise ValueError("missing corrections")
                        state = (state<<8)+stream[offset]
                        offset += 1
                    signs[i,j] = 2*bit-1
            w.view(np.uint32)[:] |= (signs>0).astype(np.uint32)<<31
        if state!=L or offset!=len(stream):
            raise ValueError("bad rANS termination")
        result.append(net)
    if buf:
        raise ValueError("trailing data")
    return tuple(result)
