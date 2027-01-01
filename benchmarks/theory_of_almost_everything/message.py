"""Transmit all eleven conditional spectra at e=100. No training needed to decode."""
import csv
import struct
import sys
from pathlib import Path
import numpy as np
from codec_physics import decode,MODES,PREC,size,rms
from measurements import DEV,TARGET,data


def topology(v,a):
    v=np.asarray(v,dtype=int)
    if len(v)>255 or (v[:,0]>255).any() or (v[:,1:]>15).any():
        raise ValueError("graph too large")
    header=struct.pack(">BH",len(v),len(a))
    nodes=np.column_stack([v[:,0],16*v[:,1]+v[:,2]]).astype("u1").tobytes()
    edges=np.column_stack([a.argmax(1),a.argmin(1)]).astype("u1").tobytes()
    return header+nodes+edges


def take_graph(raw):
    n,m=struct.unpack(">BH",raw[:3])
    z=np.frombuffer(raw[3:3+2*n],dtype="u1").reshape(n,2)
    v=np.column_stack([z[:,0],z[:,1]//16,z[:,1]%16]).astype(int)
    t=3+2*n
    endpoints=np.frombuffer(raw[t:t+2*m],dtype="u1").reshape(m,2)
    a=np.zeros((m,n))
    a[np.arange(m),endpoints[:,0]]=1.
    a[np.arange(m),endpoints[:,1]]=-1.
    if np.any(a.sum(1)):
        raise ValueError("bad graph")
    return v,a,raw[t+2*m:]


def take_packet(raw,v):
    tag=raw[0]
    mode=MODES[tag//16]
    b=PREC[tag%16//2]
    count=size(v,mode)
    n=1+int(count>0)+(count*b+7)//8
    if tag%2:
        m=raw[n]
        n+=2+m+(m*b+7)//8
    if len(raw)<n:
        raise ValueError("truncated message")
    return raw[:n],raw[n:]


def unpack(path,pooled=False):
    graph=(path/"design.bin").read_bytes()
    stream=(path/("pooled100.bin" if pooled else "theory100.bin")).read_bytes()
    for s in DEV+TARGET:
        v,a,graph=take_graph(graph)
        raw,stream=take_packet(stream,v)
        scale=109737. if s in ("H","Li","Na","K","Rb","Cs") else 4*109737.
        yield s,v,a,decode(raw,v,a,scale),raw
    if graph or stream:
        raise ValueError("unexpected trailing bytes")


def build(path):
    import gzip
    with gzip.open(path/"descriptive.tsv.gz","rt") as fp:
        table={r["species"]:bytes.fromhex(r["program"]) for r in csv.DictReader(fp,delimiter="\t")
               if r["policy"]=="all" and r["e"]=="100" and r["feasible"]=="1"}
    (path/"design.bin").write_bytes(b"".join(topology(*data(s)[:2]) for s in DEV+TARGET))
    (path/"theory100.bin").write_bytes(b"".join(table[s] for s in DEV+TARGET))
    residual=[]
    for s,v,a,pred,raw in unpack(path):
        v0,a0,y,*_=data(s)
        np.testing.assert_array_equal(v0,v)
        np.testing.assert_array_equal(a0,a)
        assert rms(pred-y)<=100 and raw==table[s]
        residual.extend(pred-y)
        print(s,len(raw),len(a),rms(pred-y))
    print("pooled RMS",rms(np.array(residual)))
    print("design bytes",(path/"design.bin").stat().st_size)
    print("model bytes",(path/"theory100.bin").stat().st_size)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--pooled"],["--build"]):
        raise SystemExit("usage: message.py [--pooled | --build]")
    if sys.argv[1:]==["--build"]:
        build(Path("results"))
    else:
        w=csv.writer(sys.stdout,delimiter="\t",lineterminator="\n")
        w.writerow(["species","lower_n_l_2j","upper_n_l_2j","pred_cm_inv"])
        for name,v,a,values,raw in unpack(Path("results"),pooled="--pooled" in sys.argv):
            for edge,p in zip(a,values):
                w.writerow([name,str(v[edge.argmax()].tolist()),str(v[edge.argmin()].tolist()),p])
