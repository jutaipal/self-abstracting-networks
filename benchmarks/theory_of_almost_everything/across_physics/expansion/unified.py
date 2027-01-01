"""A finite algebraic representation of the four observed electron cores.
Rebuild in canonical order. Only the stored X design and the code are needed to decode.
"""
import csv
from fractions import Fraction
import math
import os
from pathlib import Path
import struct
import sys
import numpy as np
from language import inputs
from edges import decode,chunks
from extend import OUT,ORIGINAL,SEED,data,task,write
from observations import get
from sharing import partition,specification,basis,restore

KNOTS=(0,2,10,18)


def cardinal(s,nodes):
    return [math.prod(Fraction(s-j,k-j) for j in nodes if j!=k) for k in nodes]


def affine(nodes,effective,s):
    # Weights are exact rationals. Coefficients are transmitted binary32 values.
    return np.array([float(sum(q*Fraction(float(a)) for q,a in zip(cardinal(s,nodes),column)))
                     for column in effective.T])


def algebra(xmap,packet):
    if packet[0]!=4:
        raise ValueError("expected algebraic packet")
    pos=1
    coeff={}
    resid={}
    for keys in partition(sorted(xmap),"specialists"):
        count=packet[pos]
        if not 1<=count<=5:
            raise ValueError("unexpected term count")
        pos+=1
        vec=np.zeros(4)
        vec[:count-1]=np.frombuffer(packet,dtype="<f4",count=count-1,offset=pos)
        coeff[specification(keys[0])[1]]=vec
        pos+=4*(count-1)
        for k in keys:
            n=4+struct.unpack_from("<I",packet,pos)[0]
            resid[k]=decode("H",xmap[k],packet[pos:pos+n])
            pos+=n
    assert set(coeff)==set(KNOTS) and pos==len(packet)
    effective=np.stack([coeff[k] for k in KNOTS])
    for k in xmap:
        n,electrons=specification(k)
        w=affine(KNOTS,effective,electrons)
        # Same five-term expression for every observation, no fitted class selector.
        pred=basis(k,xmap[k])@np.r_[1.,w]
        yield k,pred+resid[k]


def read(design,payload):
    # Version 1. Original packets, stellar packets, then one multi-spectrum description.
    if payload[0]!=1:
        raise ValueError("unsupported version")
    store=dict(inputs(design))
    ions={k:x for k,x in store.items() if "_" in k}
    pos=1
    for k,x in store.items():
        if k in ions: continue
        n=4+struct.unpack_from("<I",payload,pos)[0]
        yield k,decode(k,x,payload[pos:pos+n])
        pos+=n
    yield from algebra(ions,payload[pos:])


def leave_core_out(tasks,dest):
    # Can the polynomial anticipate a core for which no measurements are available?
    coef={}
    for n in KNOTS:
        matrices=[]
        targets=[]
        for k,t in tasks.items():
            if specification(k)[1]!=n: continue
            x=basis(k,t.x)
            scale=t.y[t.parts(SEED)[0]].std()*np.sqrt(len(t.y))
            matrices.append(x[:,1:]/scale)
            targets.append((t.y-x[:,0])/scale)
        coef[n]=np.linalg.lstsq(np.vstack(matrices),np.concatenate(targets),rcond=1.e-8)[0].astype("<f4")
    scores=[]
    for k,t in tasks.items():
        n=specification(k)[1]
        knots=[j for j in KNOTS if j!=n]
        w=affine(knots,np.stack([coef[j] for j in knots]),n)
        err=basis(k,t.x)@np.r_[1.,w]-t.y
        scores.append(dict(ion=k,core=n,sd=t.y[t.parts(SEED)[0]].std(),
            normalised=np.mean(err*err)**.5/t.y[t.parts(SEED)[0]].std(),
            rms=np.mean(err*err)**.5,coefficients=str(w.tolist())))
    write(dest/"new_core.tsv",scores)


def run(dest):
    design=(dest/"design.bin").read_bytes()
    old=(dest/"combined.bin").read_bytes()
    fixed=b"".join(p for name,x,p in chunks(design,old) if "_" not in name)
    ions={k:x for k,x in inputs(design) if "_" in k}
    tasks={d["name"]:task(d) for d in data() if "q" in d}
    out=[]
    for i,k in enumerate(KNOTS):
        assert cardinal(k,KNOTS)==[int(j==i) for j in range(4)]
    with (dest/"sharing.tsv").open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            if row["mode"]!="specialists": continue
            raw=bytes.fromhex(row["packet"])
            new=bytes([4])+raw[1:]
            reference=dict(restore(dict(sorted(ions.items())),raw))
            actual=dict(algebra(ions,new))
            worst=0.
            for k in actual:
                t=tasks[k]
                diff=np.max(abs(actual[k]-reference[k]))
                worst=max(worst,diff)
                np.testing.assert_allclose(actual[k],reference[k],atol=1.e-8,rtol=0)
                assert max(abs(actual[k]-t.y))<=float(row["e"])*t.y[t.parts(SEED)[0]].std()
            out.append(dict(e=row["e"],bytes=len(new),max_difference=worst,packet=new.hex()))
            if row["e"]=="0.1":
                (dest/"unified.bin").write_bytes(bytes([1])+fixed+new)
    write(dest/"polynomial.tsv",out)
    full=(dest/"unified.bin").read_bytes()
    restored=dict(read(design,full))
    os.environ["TAE_SNAPSHOT"]=str(ORIGINAL/"results")
    all_tasks=list(get())+[task(d) for d in data()]
    assert len(restored)==len(all_tasks)==42
    for t in all_tasks:
        assert max(abs(restored[t.name]-t.y))<=.1*t.y[t.parts(SEED)[0]].std()
    leave_core_out(tasks,dest)
    print(len(full),"bytes,",sum(len(t.y) for t in all_tasks),"verified target values.")


if __name__=="__main__":
    if sys.argv[1:]==["--decode"]:
        print("task\tindex\tvalue")
        for key,y in read((OUT/"design.bin").read_bytes(),(OUT/"unified.bin").read_bytes()):
            for j,z in enumerate(y):
                print(key,j,z,sep="\t")
    elif not sys.argv[1:]:
        run(OUT)
    else:
        raise SystemExit("expected --decode or no arguments")
