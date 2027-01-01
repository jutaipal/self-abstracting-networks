"""Independent decoding, certificate and finite-minimum checks on archived data."""
from pathlib import Path
import csv
import gzip
from collections import defaultdict
from fractions import Fraction as F
import json
import numpy as np
from measurements import data,DEV,TARGET
from message import take_packet,take_graph,unpack
from codec_physics import rms,decode,MODES,PREC,size,unpack_values,group
from dual import printed,verify
from query import reconstruct

ROOT=Path("results")


def rows(name):
    path=ROOT/name
    with (gzip.open(path,"rt") if str(path).endswith(".gz") else path.open()) as f:
        yield from csv.DictReader(f,delimiter="\t")


def minima(catalogue,allowed):
    # Independent integer DP. Retain every length, including dominated ones.
    # Align all alternatives of a species by shifting a vector of prior costs.
    vec=np.array([0],dtype=object)
    infinity=10**52
    for s in DEV+TARGET:
        cost={}
        for p in catalogue[s]:
            if p["family"] in allowed:
                j=int(p["bytes"])
                cost[j]=min(cost.get(j,infinity),int(p["lower"]))
        new=np.full(len(vec)+max(cost),infinity,dtype=object)
        for j,u in cost.items():
            new[j:j+len(vec)]=np.minimum(new[j:j+len(vec)],vec+u)
        vec=new
    return vec


def ideal(v,scale,packet):
    """Decode the selected packet directly into rational potentials."""
    tag=packet[0]
    mode=MODES[tag//16]
    bits=PREC[(tag%16)//2]
    coeff,rest=unpack_values(packet[1:],size(v,mode),bits)
    w=list(map(F.from_float,map(float,coeff)))
    if mode=="C":
        return w[0]
    if mode=="G":
        ans=w
    else:
        categories=group(v,mode) if mode!="B" else [0]*len(v)
        ans=[]
        for (n,_,_),k in zip(v,categories):
            x=F(int(n))
            if mode!="B":
                x-=w[k]
            if mode=="L":
                x-=w[k+len(w)//2]/int(n)**2
            ans.append(int(scale)/max(F(3,10),x)**2)
    if rest:
        k=rest[0]
        z,_=unpack_values(rest[k+1:],k,bits)
        for idx,value in zip(rest[1:k+1],z):
            ans[idx]+=F.from_float(float(value))
    return ans


def check():
    design={}
    total=0
    for s,v,a,pred,pkt in unpack(ROOT):
        v0,a0,y,g,r,scale,ids,_=data(s)
        assert np.array_equal(v,v0) and np.array_equal(a,a0) and rms(pred-y)<=100
        exact=printed(s,ids)
        design[s]=v,a,y,scale,exact
        total+=len(y)
    for row in rows("dual.tsv"):
        _,a,_,_,truth=design[row["species"]]
        b=verify(a,truth,list(map(int,row["integer_circulation"].split(","))))
        assert int(b>1)==int(row["excludes_e1"])
    for row in rows("witness.tsv"):
        _,a,y,_,_=design[row["species"]]
        if row["status"]=="witness":
            assert rms(reconstruct(a,bytes.fromhex(row["program"]))-y)<=int(row["e"])
    menus=defaultdict(list)
    for r in rows("catalogue.tsv.gz"):
        name=r["species"]
        v,a,y,scale,truth=design[name]
        packet=bytes.fromhex(r["packet"])
        assert len(packet)==int(r["bytes"])
        mode=MODES[packet[0]//16]
        tag="hybrid" if packet[0]%2 else {"G":"graph","C":"mean"}.get(mode,"formula")
        assert tag==r["family"]
        potentials=ideal(v,scale,packet)
        # Second rational checker, deriving bounds directly in squared units.
        cost_lo=cost_hi=0
        for i,j,t in zip(a.argmax(1),a.argmin(1),truth):
            u=potentials if isinstance(potentials,F) else potentials[i]-potentials[j]
            q=(t-u)**2
            num=q.numerator*10**14
            cost_lo+=num//q.denominator
            cost_hi+=-((-num)//q.denominator)
        assert int(r["lower"])<=cost_lo<=cost_hi<=int(r["upper"])
        menus[name].append(r)
    opts={"formula":{"formula","mean"},"graph":{"graph"},
          "either":{"mean","graph","formula"},"all":{"mean","formula","graph","hybrid"}}
    all_dp={f:minima(menus,allowed) for f,allowed in opts.items()}
    nproof=0
    for r in rows("frontier.tsv"):
        policy,e=r["policy"],int(r["e"])
        table=all_dp[policy]
        feasible=np.flatnonzero(table<=total*(10**7*e)**2)
        if not len(feasible):
            assert not r["packet"]
            continue
        raw=bytes.fromhex(r["packet"])
        assert feasible[0]==len(raw)==int(r["lower_bytes"])==int(r["upper_bytes"])
        if e==100 and policy=="all":
            assert raw==(ROOT/"pooled100.bin").read_bytes()
        exact_upper=0
        for s in DEV+TARGET:
            v,a,y,scale,truth=design[s]
            pkt,raw=take_packet(raw,v)
            assert any(p["packet"]==pkt.hex() and p["family"] in opts[policy] for p in menus[s])
            potentials=ideal(v,scale,pkt)
            for i,j,t in zip(a.argmax(1),a.argmin(1),truth):
                u=potentials if isinstance(potentials,F) else potentials[i]-potentials[j]
                err=(u-t)**2
                exact_upper+=-((-err.numerator*10**12)//err.denominator)
        assert not raw and exact_upper<=total*e*e*10**12
        nproof+=1
    print(total,"edges;",nproof,"feasible byte minima independently checked")
    print("Exact cycle and constructive certificates verified")
    # Validation choice is independent of held-out target changes by construction.
    choices=defaultdict(list)
    for row in rows("packets.tsv.gz"):
        choices[row["species"],row["regime"]].append(row)
    partitions=defaultdict(list)
    for row in rows("assign.tsv.gz"):
        partitions[row["species"],row["regime"]].append(row)
    count=0
    for row in rows("predictive.tsv.gz"):
        s,regime=row["species"],row["regime"]
        allowed=row["policy"]
        if allowed=="hasa":
            allowed="mean" if row["route"]=="stop" else row["route"]
        candidates=[p for p in choices[s,regime] if allowed=="all" or p["family"]==allowed]
        e=int(row["e"])
        passed=[p for p in candidates if float(p["validation"])<=e]
        if passed:
            best=min(passed,key=lambda p:(int(p["bits"]),float(p["validation"]),p["program"]))
        else:
            best=min(candidates,key=lambda p:(float(p["validation"]),int(p["bits"]),p["program"]))
        assert bool(passed)==bool(int(row["val_ok"])) and best["program"]==row["program"]
        v,a,y,scale,_=design[s]
        mask=np.array([r["partition"]=="test" for r in partitions[s,regime]])
        error=rms(decode(bytes.fromhex(row["program"]),v,a,scale)[mask]-y[mask])
        np.testing.assert_allclose(error,float(row["test_rmse"]),rtol=1.e-12,atol=1.e-10)
        assert int(bool(passed) and error<=e)==int(row["success"])
        count+=1
    print(count,"validation decisions and decoded test results matched")


if __name__=="__main__":
    check()
