"""Shared conditional decoder, independent of fitting code, stored labels or director."""
import zlib
import struct
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

ATOMS=("H","Li","Na","K","Be","Rb","Cs","Mg","Ca","Sr","Ba")


def design_bytes(items):
    raw=bytearray(b"TAE1")
    for name,x in items:
        b=name.encode("ascii")
        raw+=struct.pack("<BHB",len(b),*x.shape)+b+x.astype("<f8").tobytes()
    return zlib.compress(bytes(raw),9)


def inputs(buf):
    raw=zlib.decompress(buf)
    if raw[:4]!=b"TAE1":
        raise ValueError("invalid input header")
    i=4
    while i<len(raw):
        k,n,d=struct.unpack_from("<BHB",raw,i)
        i+=4
        name=raw[i:i+k].decode("ascii")
        i+=k
        x=np.frombuffer(raw,dtype="<f8",count=n*d,offset=i).reshape(n,d)
        yield name,x
        i+=n*d*8
    if i!=len(raw):
        raise ValueError("bad design length")


def anchors(x):
    """Bipartite graph to knots on a line or to landmarks in more dimensions."""
    points=np.unique(x,axis=0)
    n=min(64,len(points))
    if x.shape[1]==1:
        knots=points[np.linspace(0,len(points)-1,n).round().astype(int),0]
        j=np.clip(np.searchsorted(knots,x[:,0],side="right"),1,n-1)
        w=(x[:,0]-knots[j-1])/(knots[j]-knots[j-1])
        graph=np.zeros((len(x),n))
        graph[np.arange(len(x)),j-1]=1-w
        graph[np.arange(len(x)),j]=w
        return graph
    # Deterministic farthest-first anchors. Use distance only, never labels.
    take=[0]
    near=np.full(len(points),np.inf)
    while len(take)<n:
        near=np.minimum(near,((points-points[take[-1]])**2).sum(1))
        take.append(int(np.argmax(near)))
    dist=cdist(x,points[take],"sqeuclidean")
    ix=np.argsort(dist,axis=1,kind="stable")[:,:3]
    g=np.zeros_like(dist)
    ii=np.arange(len(x))[:,None]
    g[ii,ix]=1./np.maximum(1.e-14,dist[ii,ix])
    return g/g.sum(1,keepdims=True)


def dictionary(name,x):
    """The X-only grammar is shared by encoder and decoder. First feature is bias."""
    u=x[:,:4] if name=="SPARC" else x
    z=2.*(u-u.min(0))/np.maximum(np.ptp(u,axis=0),1.e-14)-1.
    cols=[np.ones(len(x))]
    keys=["bias"]
    def add(key,c):
        cols.append(np.asarray(c,dtype=float))
        keys.append(key)
    for j,w in enumerate(z.T):
        for i,v in enumerate(np.polynomial.chebyshev.chebvander(w,8).T[1:],1):
            add(f"T{i}(x{j})",v)
        if u[:,j].min()>0:
            add(f"log(x{j})",np.log(u[:,j]))
            add(f"1/x{j}",1./u[:,j])
            add(f"sqrt(x{j})",np.sqrt(u[:,j]))
        for k in range(j):
            add(f"x{j}*x{k}",w*z[:,k])
    generic=len(cols)
    if name in ATOMS:
        lo,hi=x[:,:3],x[:,3:]
        levels,idx=np.unique(np.vstack((lo,hi)),axis=0,return_inverse=True)
        a=np.zeros((len(x),len(levels)))
        a[np.arange(len(a)),idx[:len(a)]]=1
        a[np.arange(len(a)),idx[len(a):]]=-1
        n,l,j=levels.T
        add("inverse-square difference",a@(n**-2))
        for k in np.unique(l):
            for p in (2,3,4,5):
                add(f"delta(l={int(k)},n^-{p})",a@((l==k)*n**(-p)))
            add(f"fine(l={int(k)})",a@((l==k)*(j-2*l)*n**-3))
        graph=a
    else:
        if name=="SPARC":
            r,gas,disk,bulge=u.T
            w=gas*np.abs(gas)+.5*disk*np.abs(disk)+.7*bulge*np.abs(bulge)
            add("baryonic speed",np.sqrt(np.maximum(0.,w)))
            add("fourth root",np.maximum(0.,r*w)**.25)
        elif name=="AME":
            n,p=x.T
            mass=n+p
            add("surface",mass**(-1/3))
            add("Coulomb",p*(p-1)*mass**(-4/3))
            add("asymmetry",((n-p)/mass)**2)
            add("pairing",((1-2*(n%2))+(1-2*(p%2)))*mass**-1.5)
        elif name=="CO2":
            for k in (1,2):
                add(f"cos{k}",np.cos(2*np.pi*k*x[:,0]))
                add(f"sin{k}",np.sin(2*np.pi*k*x[:,0]))
        elif name=="Sunspots":
            add("cos11",np.cos(2*np.pi*x[:,0]/11))
            add("sin11",np.sin(2*np.pi*x[:,0]/11))
        elif name=="Pantheon":
            add("log(1+z)",np.log1p(x[:,0]))
        graph=anchors(z)
        if name=="SPARC":
            graph=np.c_[graph,np.eye(int(x[:,4].max()+1))[x[:,4].astype(int)]]
    first_graph=len(cols)
    for j,v in enumerate(graph.T):
        add(f"node{j}",v)
    a=np.column_stack(cols)
    a/=np.maximum(1.e-20,np.max(np.abs(a),axis=0))
    assert np.isfinite(a).all() and a.shape[1]<65536
    return a,generic,first_graph,keys


def model(idx,w):
    return bytes([len(idx)])+b"".join(struct.pack("<Hf",int(i),float(v)) for i,v in zip(idx,w))


def eval_model(a,b):
    if len(b)!=1+6*b[0]:
        raise ValueError("invalid model")
    out=np.zeros(len(a))
    for j,v in struct.iter_unpack("<Hf",b[1:]):
        out+=a[:,j]*v
    return out


def correction(q):
    """Lossless compression of signed integers, trying both absolute and delta codes."""
    if not np.any(q):
        return b"\0"
    best=None
    for mode,u in enumerate((q,np.diff(q,prepend=np.int64(0)))):
        for shift,dtype in enumerate(("i1","<i2","<i4","<i8")):
            if u.min()>=np.iinfo(dtype).min and u.max()<=np.iinfo(dtype).max:
                t=u.astype(dtype).tobytes()
                for packed,b in enumerate((t,zlib.compress(t,6))):
                    payload=bytes([1+shift+4*mode+8*packed])+b
                    if best is None or len(payload)<len(best):
                        best=payload
                break
    return best


def seal(b,pred,y,tol):
    # A small margin keeps points at half-steps away from the rounding boundary.
    step=float(1.99999*tol)
    scaled=(y-pred)/step
    if not np.all(np.isfinite(scaled)) or np.max(np.abs(scaled))>=2.**48:
        raise ArithmeticError("invalid quantisation range")
    q=np.rint(scaled).astype(np.int64)
    blob=struct.pack("<d",step)+b+correction(q)
    return struct.pack("<I",len(blob))+blob


def open_one(a,packet):
    length,step=struct.unpack_from("<Id",packet,0)
    if length!=len(packet)-4 or not 0<step<np.inf:
        raise ValueError("invalid packet length or scale")
    end=13+6*packet[12]
    pred=eval_model(a,packet[12:end])
    mode=packet[end]-1
    payload=packet[end+1:]
    if mode==-1:
        if payload:
            raise ValueError("unexpected residual")
        return pred
    if mode>15:
        raise ValueError("invalid flags")
    data=zlib.decompress(payload) if mode>=8 else payload
    q=np.frombuffer(data,dtype=("i1","<i2","<i4","<i8")[mode%4]).astype(np.int64)
    if len(q)!=len(a):
        raise ValueError("invalid residual count")
    if mode&4:
        q=q.cumsum()
    return pred+step*q


def read_archive(design,stream):
    pos=0
    for name,x in inputs(design):
        size=4+struct.unpack_from("<I",stream,pos)[0]
        a=dictionary(name,x)[0]
        yield name,open_one(a,stream[pos:pos+size])
        pos+=size
    if pos!=len(stream):
        raise ValueError("unexpected trailing payload")


if __name__=="__main__":
    import sys
    path=Path("results")
    stream=(Path(sys.argv[1]) if len(sys.argv)>1 else path/"hasa.bin").read_bytes()
    print("task\tindex\treconstructed")
    for name,y in read_archive((path/"design.bin").read_bytes(),stream):
        for i,u in enumerate(y):
            print(name,i,u,sep="\t")
