"""Out-of-design nuisance mixtures, matched controls and exact finite sweeps."""
from pathlib import Path
from itertools import product
from fractions import Fraction
import csv
import json
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine, Probe
from terrain import apparatus

OUT=Path("out")
LEVELS=(2,3,5,11,37)
DATA_SEED=172019
SHUFFLE_SEED=172020


def predict(rule,counts,s,floor,err):
    w=np.array(rule["coefficients"])
    # Positive floor adds floor successes and floor failures to every setting.
    lo=s*np.array(rule["low"])+floor*w.sum()
    hi=s*np.array(rule["high"])+floor*w.sum()
    y=int(w@counts)
    opt=Engine.compatible((0,1),[Probe((),"sum",lo,hi)],[y],radius=err*len(w))
    assert len(opt)==1
    return opt[0],y


def structural():
    checks=[]
    for n in (0,1,*LEVELS):
        v=np.arange(2*n+2)
        out=(v>n)
        next_bit=(np.minimum(v+1,2*n+1)>n)
        flips=int((next_bit!=out).sum())
        unresolved=any(len(set(next_bit[out==b]))>1 for b in (False,True))
        assert flips==1 and unresolved==(n>0)
        assert np.array_equal(out[::-1],~out)
        # Exhaust both routes and both sectors. The feedback bit is the
        # next route. A locked transition always preserves sector.
        cells=0
        for bit,i,sector in product((0,1),v,(0,1)):
            readings=[]
            for l,r in product((0,1),repeat=2):
                active=l if bit else r
                j=min(i+active,2*n+1)
                readings.append(int(active and j>n))
                for unlock in (0,1):
                    assert ((sector^unlock)!=sector)==bool(unlock)
                cells+=1
            assert readings[0]+readings[3]==readings[1]+readings[2]
        checks.append(dict(points=len(v),adjacent_jumps=flips,
                           hidden_ambiguity=unresolved,shutter_cases=cells))
    # All 2x2 integer residuals on a signed grid, tested with strictly
    # positive product probes. Positive mixtures can fail rank one.
    x=np.array(list(product((1,2),repeat=2)))
    probes=np.array([np.outer(u,v).ravel() for u in x for v in x])
    matrices=np.array(list(product(range(-2,3),repeat=4)))
    invisible=(matrices@probes.T==0).all(axis=1)
    assert np.array_equal(invisible,(matrices==0).all(axis=1))
    u,v=np.array([1,2]),np.array([2,1])
    mix=np.outer(u,u)+np.outer(v,v)
    assert mix.tolist()==[[5,4],[4,5]]
    return dict(grid=checks,residuals=len(matrices),positive_probes=len(probes),
                nonzero_invisible=0,mixture=mix.tolist())


def run():
    assert __debug__
    rule=json.loads((OUT/"plans.json").read_text())
    rng=np.random.default_rng(DATA_SEED)
    records=[]
    accuracy=[]
    all_decisions=[]
    for s in LEVELS:
        block=[]
        for code,bits in enumerate(product((0,1),repeat=4)):
            decoded=[[],[]]
            for k,b in zip("STRE",bits):
                base=np.array(apparatus(k,b,s,rng))
                limit=Fraction(rule[k]["strict_error_limit"])*s
                assert limit.denominator==1
                err=int(limit)-1
                eps=rng.integers(-err,err+1,len(base))
                for floor in (0,1):
                    n=32*s+2*floor
                    observed=base+floor
                    if floor:
                        assert np.all((observed>0)&(observed<n))
                    noisy=np.clip(base+eps,0,32*s)+floor
                    pred,value=predict(rule[k],noisy,s,floor,err)
                    exact,_=predict(rule[k],observed,s,floor,0)
                    assert pred==exact
                    decoded[floor].append(pred)
                    records.append([s,code,k,b,n,floor,err,*[" ".join(map(str,v)) for v in
                                  (observed,noisy)],value,pred])
            assert decoded[0]==decoded[1]
            block.append(decoded[1])
        all_decisions.append(block)
        truth=np.array(list(product((0,1),repeat=4)))
        accuracy.append(int((np.array(block)==truth).all(axis=1).sum()))
    with (OUT/"blind.tsv").open("w",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow("scale code kind enabled total floor error exact observed statistic prediction".split())
        w.writerows(records)
    # Matched permutations move a whole 4-bit assignment within each
    # resolution. Padded/unpadded twins are counted only once.
    pred=np.array(all_decisions)
    obs=int((pred==truth).all(axis=2).sum())
    gen=np.random.default_rng(SHUFFLE_SEED)
    ix=np.argsort(gen.random((999,len(LEVELS),16)),axis=2)
    null=(truth[ix]==pred[None]).all(axis=3).sum(axis=(1,2))
    np.savetxt(OUT/"null.txt",null,fmt="%d")
    assert obs==80
    summary=dict(seed=DATA_SEED,permutation_seed=SHUFFLE_SEED,levels=LEVELS,
                 correct_by_resolution=accuracy,correct_joint=obs,correct_per_test=80,
                 same_positive_twin_checks=sum(r[3]==1 and r[5]==1 for r in records),
                 null_mean=float(null.mean()),null_max=int(null.max()),
                 p=float((1+(null>=obs).sum())/(len(null)+1)),checks=structural())
    print(summary)
    (OUT/"results.json").write_text(json.dumps(summary,indent=1)+"\n")


if __name__=="__main__":
    run()
