"""Post-hoc lossless recoding of the frozen residuals. Inputs and bytes only."""
import csv
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from language import inputs, dictionary, correction, eval_model, open_one

ROOT=Path("results")


def tree(name,x):
    # Nearest preceding point after unit-range scaling. Resolve ties by index.
    u=(x-x.min(0))/np.maximum(np.ptp(x,axis=0),1.e-12)
    if name=="SPARC":
        # Use the galaxy membership as an equality test, not an ordered number.
        u=np.c_[u[:,:4],2*np.eye(int(x[:,4].max()+1))[x[:,4].astype(int)]]
    parent=np.zeros(len(u),dtype=int)
    for k in range(1,len(x),128):
        hi=min(len(x),k+128)
        d=cdist(u[k:hi],u[:hi],"sqeuclidean")
        d[np.arange(hi)[None,:]>=np.arange(k,hi)[:,None]]=np.inf
        parent[k:hi]=d.argmin(1)
    assert np.all(parent[1:]<np.arange(1,len(x)))
    return parent


def chunks(design,stream):
    start=0
    for name,x in inputs(design):
        n=struct.unpack_from("<I",stream,start)[0]+4
        p=stream[start:start+n]
        if len(p)!=n:
            raise ValueError("truncated packet")
        yield name,x,p
        start+=n
    if start!=len(stream):
        raise ValueError("trailing payload")


def decorate(packet,q):
    k=13+packet[12]*6
    c=correction(q)
    # Bit 5 of the existing mode byte selects the tree. No additional header.
    b=packet[4:k]+bytes([32|c[0]])+c[1:]
    return struct.pack("<I",len(b))+b


def decode(name,x,p):
    a=dictionary(name,x)[0]
    k=13+p[12]*6
    if not p[k]&32:
        return open_one(a,p)
    plain=p[:k]+bytes([p[k]^32])+p[k+1:]
    base=eval_model(a,p[12:k])
    # Decode the integer innovations using a zero model and unit scale.
    b=struct.pack("<dB",1.,0)+plain[k:]
    delta=open_one(a,struct.pack("<I",len(b))+b).astype(np.int64)
    parent=tree(name,x)
    for j in range(1,len(x)):
        delta[j]+=delta[parent[j]]
    return base+struct.unpack_from("<d",p,4)[0]*delta


def main():
    design=(ROOT/"design.bin").read_bytes()
    if len(sys.argv)>1:
        print("task\tindex\treconstructed")
        for name,x,p in chunks(design,Path(sys.argv[1]).read_bytes()):
            for i,y in enumerate(decode(name,x,p)):
                print(name,i,y,sep="\t")
        return
    with (ROOT/"trees.tsv").open("w",newline="") as f:
        out=csv.writer(f,delimiter="\t",lineterminator="\n")
        out.writerow(["policy","task","original","tree","chosen"])
        for policy in ("direct","hasa","all"):
            data=(ROOT/(policy+".bin")).read_bytes()
            stream=bytearray()
            for name,x,p in chunks(design,data):
                k=13+p[12]*6
                a=dictionary(name,x)[0]
                old=open_one(a,p)
                base=eval_model(a,p[12:k])
                q=np.rint((old-base)/struct.unpack_from("<d",p,4)[0]).astype(np.int64)
                parent=tree(name,x)
                hops=q.copy()
                hops[1:]-=q[parent[1:]]
                new=decorate(p,hops)
                np.testing.assert_array_equal(decode(name,x,new),old)
                chosen=p if len(p)<=len(new) else new
                stream.extend(chosen)
                out.writerow([policy,name,len(p),len(new),len(chosen)])
            print(policy,len(data),len(stream))
            (ROOT/(policy+"_graph.bin")).write_bytes(stream)
    # Reapply the size fallback after adding the tree option. The mode and
    # empty model already identify a direct packet. No external selector.
    fields={}
    for k in ("direct","hasa"):
        fields[k]=list(chunks(design,(ROOT/(k+"_graph.bin")).read_bytes()))
    chosen=bytearray()
    for direct,routed in zip(fields["direct"],fields["hasa"],strict=True):
        assert direct[0]==routed[0] and np.array_equal(direct[1],routed[1])
        chosen.extend(min((direct[2],routed[2]),key=len))
    (ROOT/"combined.bin").write_bytes(chosen)
    print("combined",len(chosen))


if __name__=="__main__":
    main()
