"""Frozen-design evaluation on finite populations and independent sampled counts."""
from collections import Counter
import csv
from itertools import combinations, permutations, product
import json
from pathlib import Path
import numpy as np
from design import TYPES, GROUP, Engine, score
from terrain import chance, adaptive

OUT=Path("out")
SEED=270105
NULL=270106


def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n",delimiter="\t")
        wr.writeheader()
        wr.writerows(rows)


def census(half):
    # Every permutation U, every within-sector permutation V, every
    # uniform pair of distinct initial plus states. Calibration is applied
    # before consulting any echo. This finite slice is narrower than Lean.
    n=2*half
    u=np.array(list(permutations(range(n))))
    v=np.array([a+b for a in permutations(range(half))
                for b in permutations(range(half,n))])
    ids=np.arange(len(u))[:,None]
    hist=np.zeros((7,3),dtype=int)
    witness={}
    for start in combinations(range(half),2):
        t=u[:,start]
        eligible=((t<half).sum(1)==1)&(u[ids,t]>=half).all(1)
        fn=u[eligible]
        middle=t[eligible]
        indices=np.arange(len(fn))[:,None,None]
        tmp=np.broadcast_to(middle[:,None,:],(len(fn),len(v),2))
        for k in range(7):
            returns=(fn[indices,tmp]<half).sum(-1)
            hist[k]+=np.bincount(returns.ravel(),minlength=3)
            if k not in witness and np.any(returns==2):
                i,j=np.argwhere(returns==2)[0]
                witness[k]=dict(start=start,U=fn[i].tolist(),V=v[j].tolist())
            tmp=v[np.arange(len(v))[None,:,None],tmp]
    assert len(set(hist.sum(1)))==1 and hist[6,1:].sum()==0
    return dict(states=n,calibrated=int(hist[0].sum()),by_repeats=hist.tolist(),
                full_return_witness=witness)


def controls():
    # Four plus states and three minus. Echo gain reaches exactly 1/2.
    U=[2,4,5,0,6,1,3]
    V=[1,2,3,0,4,5,6]
    assert sorted(U)==sorted(V)==list(range(7))
    values=[]
    for i in (0,1):
        j=U[i]
        for k in range(6):
            j=V[j]
        values.append((int(U[i]<4),int(U[U[i]]<4),int(U[j]<4)))
    assert tuple(map(sum,zip(*values)))==(1,0,1)
    # Cheat on the fixed-update assumption. A clock flips the hidden
    # sign every second V. Counting the clock doubles the four states.
    cheating=[]
    for k in range(7):
        out=[]
        for i in (2,3):
            j=(i+1)%4
            for tick in range(k):
                j^=tick%2
            out.append(int((j+1)%4>=2))
        cheating.append(sum(out))
    assert cheating[2]==cheating[6]==2
    # Calibration and finite error. Test the adverse endpoints for all
    # three readings, including the first failing integer radius.
    sweeps=[]
    for n in (16,32,64,128,256):
        for r in range(n//10+2):
            def verdict(p,b,e):
                return e-b>max(p,n-p)+3*r
            noisy=[]
            for dp,db,de in product((-r,r),repeat=3):
                p=n//2+dp
                b=max(db,0)
                noisy.append(verdict(p,b,min(n,n+de)))
                assert not verdict(p,b,n//2+de)
            assert all(noisy)==(n>12*r)
            sweeps.append(dict(tickets=n,radius=r,all_corners=int(all(noisy))))
    write("precision.tsv",sweeps)
    return dict(seven=dict(U=U,V=V,mid_baseline_echo=values),clock_returns_of_two=cheating)


def words(plans):
    totals=0
    shortest={}
    detail=[]
    for depth in range(1,7):
        for w in map("".join,product("UVM",repeat=depth)):
            vals=[int(64*chance(k,w)) for k in TYPES]
            assert all(chance(k,w)*64==v==score(k,w) for k,v in zip(TYPES,vals))
            assert vals[0]==vals[1]
            if "V" not in w:
                assert all(v==vals[0] for v in vals[6:])
            for tag,block in (("passive",vals[2:6]),("disturbed",vals[6:])):
                if all(x!=vals[0] for x in block):
                    shortest.setdefault(tag,depth)
            totals+=1
            detail.append(dict(word=w,**dict(zip(TYPES,vals))))
    write("words.tsv",detail)
    for k,d in shortest.items():
        assert d==plans[k]["depth"]
    assert shortest==dict(passive=3,disturbed=4)
    return totals


def policies():
    # Previous outcomes select different subsequent pulse blocks.
    rng=np.random.default_rng(SEED+2)
    count=0
    for symbols in ("U","UV"):
        for _ in range(48):
            pol=[["".join(rng.choice(list(symbols),size=int(rng.integers(1,8))))
                  for _ in range(4)] for _ in range(6)]
            ref=adaptive("wave",pol)
            assert ref==adaptive("eight",pol)
            if symbols=="U":
                assert ref==adaptive("reset0",pol)
            count+=1
    return count


def sample(plans):
    rng=np.random.default_rng(SEED)
    # Four mechanisms, three identifiable groups under the specified menu.
    # Fresh population of 128 per word. Independent binomial draws within
    # each block. No exposure to the generated counts when choosing probes.
    names=plans["joint"]["words"]
    assert names==["UMU","UVVU"]
    chosen=[]
    for w in names:
        vec=np.array([2*score(k,w) for k in TYPES])
        from san.hasa.urhasa.experiment import Probe
        chosen.append(Probe(tuple(w),"total",vec,vec))
    assert Engine.design(GROUP,chosen,radius=31).indices
    assert not Engine.design(GROUP,chosen,radius=32).indices
    decisions=[]
    predicted=[]
    truth=np.array(["either","either","reset","passive"])
    for i in range(128):
        variants=["wave","eight","reset"+str(rng.integers(4)),"passive"+str(rng.integers(4))]
        guesses=[""]*4
        for j in rng.permutation(4):
            a=variants[j]
            raw=[int(rng.binomial(128,float(chance(a,w)))) for w in names]
            labels=Engine.compatible(GROUP,chosen,raw,radius=24)
            guess=labels[0] if len(labels)==1 else "undecided"
            guesses[j]=guess
            decisions.append(dict(block=i,model=a,first=raw[0],second=raw[1],guess=guess))
        predicted.append(guesses)
    write("sample.tsv",decisions)
    predictions=np.array(predicted)
    correct=int((predictions==truth).sum())
    unknown=int((predictions=="undecided").sum())
    shuffled=np.random.default_rng(NULL)
    scores=[]
    for _ in range(999):
        perm=shuffled.random(predictions.shape).argsort(1)
        scores.append(int((predictions==truth[perm]).sum()))
    (OUT/"null.txt").write_text("\n".join(map(str,scores))+"\n")
    return dict(seed=SEED,blocks=128,cases=len(decisions),correct=correct,unknown=unknown,
                wrong=len(decisions)-correct-unknown,calls=dict(Counter(predictions.ravel().tolist())),
                permutation_seed=NULL,maximum=max(scores),mean=float(np.mean(scores)),
                p=(1+sum(v>=correct for v in scores))/1000)


def main():
    assert __debug__
    OUT.mkdir()
    plans=json.loads(Path("design.json").read_text())
    c4,c6=census(2),census(3)
    assert all((c4["by_repeats"][k][2]+c6["by_repeats"][k][2])>0 for k in (2,4))
    results=dict(words=words(plans),policies=policies(),four=c4,six=c6,controls=controls(),
                 sample=sample(plans))
    print(results)
    (OUT/"results.json").write_text(json.dumps(results,indent=1)+"\n")


if __name__=="__main__":
    main()
