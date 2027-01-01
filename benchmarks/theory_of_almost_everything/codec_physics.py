"""Small explicit conditional code. Header, scalars, exceptions, no learned decoder."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

PREC=(8,12,16,20,24,32)
MODES="CBSDLFG"  # constant, Bohr, shared defect, orbital, extended orbital, fine, graph
ERRORS=(1,10,100,1000,5000)


def rms(z):
    return float(np.sqrt(np.mean(z*z)))


def pack_values(w,bits):
    """One shared signed binary exponent, then signed fixed-width mantissas."""
    if not len(w):
        return b""
    top=2**(bits-1)-1
    maximum=float(np.max(np.abs(w)))
    exp=int(np.ceil(np.log2(maximum/top))) if maximum>0 else 0
    q=np.rint(np.ldexp(w,-exp)).astype(np.int64)
    if not np.all(np.abs(q)<=top):
        raise OverflowError("mantissa")
    buf=0
    for k in q:
        buf=(buf<<bits)|(int(k)%(1<<bits))
    return bytes([exp+128])+buf.to_bytes((len(w)*bits+7)//8,"big")


def unpack_values(raw,n,bits):
    if not n:
        return np.empty(0),raw
    length=(n*bits+7)//8
    if len(raw)<length+1:
        raise ValueError("short mantissas")
    k=int.from_bytes(raw[1:length+1],"big")
    q=np.empty(n)
    for i in range(n-1,-1,-1):
        val=k% (1<<bits)
        q[i]=val if val<2**(bits-1) else val-(1<<bits)
        k>>=bits
    if k:
        raise ValueError("nonzero padding")
    return np.ldexp(q,raw[0]-128),raw[length+1:]


def group(v,mode):
    if mode=="S":
        return np.zeros(len(v),dtype=int)
    if mode in "DL":
        return np.unique(v[:,1],return_inverse=True)[1]
    if mode=="F":
        return np.unique(v[:,1:],axis=0,return_inverse=True)[1]
    raise ValueError(mode)


def size(v,mode):
    if mode=="C":
        return 1
    if mode=="B":
        return 0
    if mode=="G":
        return len(v)
    return int(group(v,mode).max()+1)*(2 if mode=="L" else 1)


def potential(v,scale,mode,w):
    n=v[:,0].astype(float)
    if mode=="G":
        return w
    if mode=="B":
        return scale/n**2
    g=group(v,mode)
    d=w[g]
    if mode=="L":
        d=d+w[len(w)//2+g]/n**2
    return scale/np.maximum(.3,n-d)**2


def fit(v,a,y,scale,mode):
    if mode=="G":
        return np.linalg.lstsq(a,y,rcond=None)[0]
    if mode=="C":
        return np.array([np.mean(y)])
    if mode=="B":
        return np.empty(0)
    g=group(v,mode)
    m=np.max(g)+1
    nmin=np.array([np.min(v[g==j,0]) for j in range(m)])
    lo=np.full(m,-1.5)
    hi=nmin-.55
    if mode=="L":
        lo=np.r_[lo,np.full(m,-6.)]
        hi=np.r_[hi,np.full(m,6.)]
    alive=np.bincount(g,weights=np.sum(np.abs(a),axis=0))>0
    if mode=="L":
        alive=np.tile(alive,2)
    def residual(w):
        u=np.zeros(len(lo))
        u[alive]=w
        return a@potential(v,scale,mode,u)-y
    sol=least_squares(residual,np.zeros(alive.sum()),bounds=(lo[alive],hi[alive]),
                      max_nfev=600,ftol=1e-10,xtol=1e-10)
    if not sol.success:
        raise RuntimeError((mode,sol.message))
    w=np.zeros(len(lo))
    w[alive]=sol.x
    return w


def encode(v,mode,precision,w,ids=(),offsets=()):
    if len(w)!=size(v,mode) or len(ids)!=len(offsets) or len(ids)>255:
        raise ValueError("wrong payload")
    flag=bool(len(ids))
    header=MODES.index(mode)*16+PREC.index(precision)*2+int(flag)
    raw=bytes([header])+pack_values(w,precision)
    if flag:
        if mode in "CG" or len(v)>256:
            raise ValueError("hybrid requires one-byte level addresses and a formula")
        raw+=bytes([len(ids)])+bytes(int(i) for i in ids)+pack_values(offsets,precision)
    return raw


def decode(raw,v,a,scale):
    """Prediction uses only the received packet and fixed input design."""
    tag=raw[0]
    mode=MODES[tag//16]
    b=PREC[(tag%16)//2]
    w,raw=unpack_values(raw[1:],size(v,mode),b)
    if mode=="C":
        if raw or tag%2:
            raise ValueError("invalid constant")
        return np.full(len(a),w[0])
    pot=potential(v,scale,mode,w)
    if tag%2:
        n=raw[0]
        ids=list(raw[1:n+1])
        shift,raw=unpack_values(raw[n+1:],n,b)
        if len(set(ids))!=n or not n or mode=="G":
            raise ValueError("bad correction list")
        pot[ids]+=shift
    if raw or not np.isfinite(pot).all():
        raise ValueError("bad body")
    return a@pot


@dataclass
class Program:
    family:str
    mode:str
    precision:int
    count:int
    raw:bytes
    pred:np.ndarray

    @property
    def bits(self):
        return 8*len(self.raw)


def catalogue(v,a,ytrain,train,scale):
    """Training labels only. No validation or test labels in this function."""
    x=a[train]
    if len(ytrain)!=len(x):
        raise ValueError("use training labels only")
    seen=set()
    result=[]
    def emit(mode,w,ids=(),offsets=()):
        family="hybrid" if len(ids) else {"C":"mean","G":"graph"}.get(mode,"formula")
        for b in (PREC[:1] if mode=="B" and not len(ids) else PREC):
            raw=encode(v,mode,b,w,ids,offsets)
            if raw not in seen:
                seen.add(raw)
                result.append(Program(family,mode,b,len(ids),raw,decode(raw,v,a,scale)))
    for mode in MODES:
        w=fit(v,x,ytrain,scale,mode)
        emit(mode,w)
        if mode in "CG":
            continue
        target=ytrain-x@potential(v,scale,mode,w)
        residual=target
        dirs=x.copy()
        ids=[]
        for _ in range(min(16,len(v))):
            # Forward selection by exact unquantised training reduction.
            energy=(dirs*dirs).sum(0)
            score=np.divide((residual@dirs)**2,energy,out=np.zeros(len(v)),where=energy>1.e-14)
            i=int(np.argmax(score))
            if score[i]<1.e-14:
                break
            ids.append(i)
            unit=dirs[:,i]/np.sqrt(energy[i])
            dirs-=unit[:,None]*(unit@dirs)[None,:]
            offsets=np.linalg.lstsq(x[:,ids],target,rcond=None)[0]
            residual=target-x[:,ids]@offsets
            emit(mode,w,ids,offsets)
    return result


def pick(menu,validation,e,family=None):
    allowed=[i for i,p in enumerate(menu) if not family or p.family==family]
    if not allowed:
        raise ValueError("empty specialist")
    keep=[i for i in allowed if validation[i]<=e]
    key=lambda i:(menu[i].bits,validation[i],menu[i].raw)
    return (min(keep,key=key),True) if keep else (
        min(allowed,key=lambda i:(validation[i],menu[i].bits,menu[i].raw)),False)
