"""Offset/stride audit conditional on three public generators. No network I/O."""
from decimal import Decimal
from math import comb, isqrt
from pathlib import Path
import csv
import json
import os
import numpy as np
from compositional_physics_observables import _pi_binary_bits

SEED,PERM=270108,270109
N=512
START=288
TOTAL=START+N
WIDTH=20480
STRIDES=(1,2,3,5)
RULES=("pi","root","circle")
OFFSETS=(1<<14,1<<14,13)
OUT=Path("out")


def material():
    pi=_pi_binary_bits(WIDTH)
    # Guard consistency of the supplied routine at two working lengths.
    assert pi[:20000]==_pi_binary_bits(20000)
    root=format(isqrt(2<<(2*WIDTH))-(1<<WIDTH),f"0{WIDTH}b")
    digit=lambda s:np.frombuffer(s.encode("ascii"),dtype=np.uint8)-48
    return (digit(pi),digit(root),((5*np.arange(WIDTH))%13<5).astype(np.uint8))


def extract(file):
    with file.open() as f:
        it=csv.reader(f)
        next(it)
        t=[]
        for i,row in enumerate(it,1):
            assert int(row[0])==i
            t.append(Decimal(row[1].strip()))
    assert all(x<y for x,y in zip(t,t[1:]))
    diff=[2*b-a-c for a,b,c in zip(t[::3],t[1::3],t[2::3])]
    usable=[int(d>0) for d in diff if d!=0]
    assert len(usable)>=TOTAL
    return np.array(usable[:TOTAL],dtype=np.uint8),dict(events=len(t),bits=len(usable),ties=diff.count(0))


def candidates(tapes):
    parts,arrays=[],[]
    for i,step_tape in enumerate(tapes):
        for j,stride in enumerate(STRIDES):
            ix=np.arange(OFFSETS[i])[:,None]+stride*np.arange(256)
            arrays.append(np.packbits(step_tape[ix],axis=1))
            parts.extend((i,k,j) for k in range(OFFSETS[i]))
    return parts,np.vstack(arrays)


def train(head,bank):
    assert head.shape==(256,)
    params,packed=bank
    mismatches=np.bitwise_count(packed^np.packbits(head)).sum(1,dtype=np.int32)
    losses=np.minimum(mismatches,256-mismatches)
    idx=int(np.argmin(losses))
    return (*params[idx],int(mismatches[idx]>128)),int(losses[idx]),int(np.sum(losses==losses[idx]))


def predict(spec,tapes):
    i,k,j,flip=spec
    return tapes[i][k+STRIDES[j]*np.arange(TOTAL)]^flip


def tally(n,k):
    return (comb(n,k)-1).bit_length()


def encode(spec,bad):
    i,k,j,flip=spec
    ids=np.flatnonzero(bad).tolist()
    m=len(ids)
    rank=sum(comb(pos,idx) for idx,pos in enumerate(ids,1))
    length=tally(N,m)
    assert rank<comb(N,m)
    return f"{i:02b}{k:014b}{j:02b}{flip:01b}{m:010b}"+(format(rank,f"0{length}b") if length else "")


def decode(packet,tapes):
    i,k,j,flip,m=[int(packet[a:b],2) for a,b in ((0,2),(2,16),(16,18),(18,19),(19,29))]
    assert i<len(tapes) and k<OFFSETS[i] and m<=N and len(packet)==29+tally(N,m)
    tail=predict((i,k,j,flip),tapes)[START:].copy()
    rank=int(packet[29:] or "0",2)
    assert rank<comb(N,m)
    r=N-1
    for idx in range(m,0,-1):
        while comb(r,idx)>rank:
            r-=1
        tail[r]^=1
        rank-=comb(r,idx)
        r-=1
    assert rank==0
    return tail


def test(bits,bank,tapes):
    spec,loss,ties=train(bits[:256],bank)
    i,k,j,flip=spec
    forecast=predict(spec,tapes)[START:]
    tail=bits[START:]
    bad=forecast^tail
    packet=encode(spec,bad)
    assert np.array_equal(decode(packet,tapes),tail)
    majority=int(bits[:256].sum()>128)
    return dict(rule=RULES[i],offset=k,stride=STRIDES[j],invert=flip,fit_errors=loss,
                tied_heads=ties,tail_errors=int(bad.sum()),tail_ones=int(tail.sum()),
                majority_errors=int((tail!=majority).sum()),packet_bits=len(packet),
                gain=N-len(packet),count_code=10+tally(N,int(tail.sum())),packet=packet),forecast


def main():
    assert __debug__
    tapes=material()
    bank=candidates(tapes)
    rng=np.random.default_rng(SEED)
    controls=[]
    # Include the calculator's planted offset. Use a separate prefix and later tail.
    for i in range(3):
        for j in range(4):
            for m in (0,64,160):
                k=13729 if (i,j)==(0,0) else int(rng.integers(OFFSETS[i]))
                y=predict((i,k,j,j%2),tapes)
                y[START+rng.choice(N,size=m,replace=False)]^=1
                row,_=test(y,bank,tapes)
                assert row["tail_errors"]==m
                controls.append(dict(source=RULES[i],position=k,damage=m,**row))
    for _ in range(32):
        row,_=test(rng.integers(2,size=TOTAL,dtype=np.uint8),bank,tapes)
        controls.append(dict(source="fair",position=-1,damage=-1,**row))
    results={}
    null=np.random.default_rng(PERM)
    perms=null.random((999,16)).argsort(1)
    scores=[]
    for name in ("Pechblende","Radon"):
        bits,stats=extract(Path(os.environ["RADIATION"])/(name+".csv"))
        row,forecast=test(bits,bank,tapes)
        # Flip the entire future including the guard interval and verify no fitting leak.
        changed=bits.copy()
        changed[256:]^=1
        alt,check=test(changed,bank,tapes)
        assert np.array_equal(check,forecast)
        assert alt["tail_errors"]+row["tail_errors"]==N
        shuffled=bits[START:].reshape(16,32)[perms].reshape(999,N)
        errors=np.count_nonzero(shuffled!=forecast,axis=1)
        scores.append(errors)
        results[name]=dict(**stats,**row,
            p_accuracy=(1+int(np.sum(errors<=row["tail_errors"])))/1000,
            p_short=(1+sum(tally(N,int(m))<=row["packet_bits"]-29 for m in errors))/1000)
    np.savetxt(OUT/"shuffle.tsv",np.stack(scores,axis=1),fmt="%d",delimiter="\t",
               header="Pechblende\tRadon",comments="")
    with (OUT/"stream_controls.tsv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(controls[0]),delimiter="\t",lineterminator="\n")
        wr.writeheader()
        wr.writerows(controls)
    report=dict(seed=SEED,perm=PERM,candidates=2*len(bank[0]),controls=len(controls),
                planted_gain50=sum(x["gain"]>=50 for x in controls[:36]),
                fair_gain50=sum(x["gain"]>=50 for x in controls[36:]),data=results)
    (OUT/"streams.json").write_text(json.dumps(report,indent=1)+"\n")
    for row in results.values():
        del row["packet"]
    print(report)


if __name__=="__main__":
    main()
