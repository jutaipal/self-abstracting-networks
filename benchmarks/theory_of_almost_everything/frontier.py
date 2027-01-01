"""Exact bounds on byte minima within an explicitly emitted finite catalogue."""
from fractions import Fraction as F
from pathlib import Path
import math
import csv
import numpy as np
from codec_physics import catalogue,unpack_values,decode,MODES,PREC,size,group,ERRORS
from measurements import data,DEV,TARGET
from dual import printed
from message import take_packet

SCALE=10**7
OPTIONS={"formula":{"mean","formula"},"graph":{"graph"},
         "either":{"mean","formula","graph"},"all":{"mean","formula","graph","hybrid"}}


def floor_units(x):
    return (x.numerator*SCALE)//x.denominator


def exact_parts(raw,v,scale):
    """Evaluate the ideal rational decoder. No fitted float energy enters the bound."""
    tag=raw[0]
    mode=MODES[tag//16]
    bits=PREC[tag%16//2]
    w,raw=unpack_values(raw[1:],size(v,mode),bits)
    # Every stored coefficient is a <=32 bit mantissa times an exact binary power.
    coeff=[F(float(t)) for t in w]
    if mode=="C":
        return floor_units(coeff[0])
    if mode=="G":
        pot=coeff
    elif mode=="B":
        pot=[F(int(scale),int(n)**2) for n in v[:,0]]
    else:
        gi=group(v,mode)
        pot=[]
        for n,g in zip(v[:,0],gi):
            d=coeff[int(g)]
            if mode=="L":
                d+=coeff[len(coeff)//2+int(g)]/int(n)**2
            pot.append(int(scale)/max(F(3,10),int(n)-d)**2)
    if tag%2:
        k=raw[0]
        delta,raw2=unpack_values(raw[k+1:],k,bits)
        if raw2:
            raise ValueError("bad packet")
        for i,val in zip(raw[1:k+1],delta):
            pot[i]+=F(float(val))
    return [floor_units(u) for u in pot]


def enclose(units,truth,edges):
    # For (true - lower + upper), three errors from rounding downward
    # lie between -1 and 2 integer units. Use a symmetric bound of 2.
    if isinstance(units,int):
        d=[abs(y-units) for y in truth]
    else:
        d=[abs(y-units[i]+units[j]) for (i,j),y in zip(edges,truth)]
    return sum(max(0,t-2)**2 for t in d),sum((t+2)**2 for t in d)


def frontier(rows,allowed,which):
    """One optimum per exact byte count. Prune weakly dominated longer codes."""
    best={0:(0,())}
    for species in DEV+TARGET:
        local={}
        for f,raw,lo,hi in rows[species]:
            if f not in allowed:
                continue
            k=len(raw)
            pair=(lo if which=="lo" else hi,raw)
            if k not in local or pair<local[k]:
                local[k]=pair
        new={}
        for cost,(loss,prior) in best.items():
            for k,(err,raw) in local.items():
                candidate=(loss+err,prior+(raw,))
                if cost+k not in new or candidate<new[cost+k]:
                    new[cost+k]=candidate
        best={}
        record=None
        for k in sorted(new):
            if record is None or new[k][0]<record:
                best[k]=new[k]
                record=new[k][0]
    return best


def winner(tbl,limit):
    return next((k for k in sorted(tbl) if tbl[k][0]<=limit),None)


def run(dest):
    rows={}
    n=0
    table=[]
    for name in DEV+TARGET:
        v,a,y,groups,refs,scale,ids,_=data(name)
        truth=list(map(floor_units,printed(name,ids)))
        edges=list(zip(a.argmax(1).tolist(),a.argmin(1).tolist()))
        n+=len(y)
        rows[name]=[]
        for p in catalogue(v,a,y,np.ones(len(a),bool),scale):
            low,high=enclose(exact_parts(p.raw,v,scale),truth,edges)
            assert low<=high
            rows[name].append((p.family,p.raw,low,high))
            table.append([name,p.family,len(p.raw),low,high,p.raw.hex()])
    with (dest/"catalogue.tsv").open("w",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["species","family","bytes","lower","upper","packet"])
        w.writerows(table)
    with (dest/"frontier.tsv").open("w",newline="") as fp:
        wr=csv.writer(fp,delimiter="\t",lineterminator="\n")
        wr.writerow(["policy","e","lower_bytes","upper_bytes","rmse_upper","formula","graph","hybrid","packet"])
        for policy,allowed in OPTIONS.items():
            lo=frontier(rows,allowed,"lo")
            hi=frontier(rows,allowed,"hi")
            for e in ERRORS:
                limit=n*(SCALE*e)**2
                l=winner(lo,limit)
                h=winner(hi,limit)
                if l!=h:
                    raise ArithmeticError("interval inconclusive, increase SCALE")
                if h is None:
                    wr.writerow([policy,e,"","","","","","",""])
                    continue
                err,pieces=hi[h]
                raw=b"".join(pieces)
                assert len(raw)==l
                if policy=="all" and e==100:
                    (dest/"pooled100.bin").write_bytes(raw)
                tally=dict(formula=0,graph=0,hybrid=0)
                for s,p in zip(DEV+TARGET,pieces):
                    f=next(f for f,x,_,_ in rows[s] if x==p)
                    tally["formula" if f=="mean" else f]+=1
                wr.writerow([policy,e,l,h,math.sqrt(err/n)/SCALE,*tally.values(),raw.hex()])
    print(len(table),"packets",n,"lines")


if __name__=="__main__":
    run(Path("results"))
