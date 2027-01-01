"""SW01: exact middle-layer sign prediction on 64-96-64-10 float32 archives."""
import struct
import numpy as np
from .prefix_reader import decode_collection

N = 96*64
START = 65*96
CELLS = START+97*64+65*10
TAIL = (CELLS*21+7)//8
SIGN = (np.arange(N)+START)*21+20
L = 1 << 23


def switches(net):
    w = net.weights[0].astype(float)
    b = net.biases[0].astype(float)
    i,j = np.triu_indices(64,1)
    return (b>0,w[j]+b>0,w[i]+b>0,(w[i]+w[j])+b>0)


def kernel(net,rule):
    mode,a,b,gate = rule
    if mode==0:
        z = np.rint(net.weights[0].astype(float)*4096).astype(np.int64)
    elif mode in (1,2):
        t = switches(net)
        z = t[3] if mode==1 else (gate >> (2*t[a].astype(int)+t[b])) & 1
        z = np.asarray(z,dtype=np.int64)
    else:
        raise ValueError("unknown mode")
    # Centered Gram. Integer counts preserve decoder agreement.
    sums = z.sum(0)
    g = len(z)*(z.T@z) - sums[:,None]*sums
    if mode==0:
        g = g//4096
    return np.tril(g,-1)


def contexts(g,signs):
    # Causality comes from the strictly lower triangular Gram.
    dot = g@signs
    scale = np.maximum(1,np.sqrt((g.astype(float)**2).sum(1,keepdims=True)))
    level = np.minimum(7,np.floor(2*np.abs(dot)/scale)).astype(int)
    return np.sign(dot),level


def decode(blob):
    if not isinstance(blob,bytes) or len(blob)>64*1024**2:
        raise ValueError("expected SW01 bytes")
    buf = memoryview(blob)

    def take(n):
        nonlocal buf
        if n<0 or n>len(buf):
            raise ValueError("truncated data")
        out,buf = buf[:n],buf[n:]
        return out

    if bytes(take(4))!=b"SW01":
        raise ValueError("wrong magic")
    rule = tuple(take(4))
    if max(rule[1:3])>3 or rule[-1]>15:
        raise ValueError("invalid rule")
    prob = np.asarray(list(take(8)),int)
    if np.any(prob<128):
        raise ValueError("invalid probabilities")
    seed,extra = struct.unpack("<HH",take(4))
    take(extra)  # optional reproducible writer provenance
    tag,n,b,k = struct.unpack("<4sHBH",take(9))
    if tag!=b"PFX1" or not 1<=n<=256 or b!=3:
        raise ValueError("wrong base archive")
    book = struct.pack("<4sHBH",tag,1,b,k)+bytes(take(k*3))
    group = []
    for _ in range(n):
        size,cost = struct.unpack("<HH",take(4))
        data = take(size)
        if len(data)<TAIL-N//8 or cost<4:
            raise ValueError("bad model length")
        prefix = bytes(data[:size-TAIL+N//8])
        mask = np.ones(8*TAIL,bool)
        mask[SIGN] = False
        tail = np.zeros(len(mask),np.uint8)
        tail[mask] = np.unpackbits(np.frombuffer(data[len(prefix):],np.uint8),bitorder="little")
        net, = decode_collection(book+prefix+np.packbits(tail,bitorder="little").tobytes())
        if [a.shape for a in net.weights]!=[(64,96),(96,64),(64,10)]:
            raise ValueError("wrong network dimensions")
        g = kernel(net,rule)
        if seed:
            p = np.random.default_rng(seed).permutation(96)
            g = np.tril((g+g.T)[np.ix_(p,p)],-1)
        state, = struct.unpack("<I",take(4))
        stream = take(cost-4)
        offset = 0
        signs = np.zeros((96,64),np.int64)
        for i in range(96):
            pred,level = contexts(g[i:i+1],signs)
            p1 = 128+pred[0]*(prob[level[0]]-128)
            for j,f in enumerate(p1.tolist()):
                y = state & 255
                bit = int(y >= 256-f)
                state = ((state >> 8)*(f if bit else 256-f)
                         + y - (256-f if bit else 0))
                if state<L:
                    if offset>=len(stream):
                        raise ValueError("short sign stream")
                    state = (state << 8) | stream[offset]
                    offset += 1
                signs[i,j] = 2*bit-1
        if state!=L or offset!=len(stream):
            raise ValueError("invalid terminal state")
        net.weights[1].view(np.uint32)[:] |= (signs>0).astype(np.uint32)<<31
        group.append(net)
    if buf:
        raise ValueError("trailing bytes")
    return tuple(group)
