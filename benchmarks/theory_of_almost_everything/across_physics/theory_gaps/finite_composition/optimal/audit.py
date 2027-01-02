"""Score the frozen candidates on all hidden completions, including counterexamples."""
import base64
import csv
from itertools import product
import json
from pathlib import Path
import zlib
import numpy as np
from solver import (POS, ROWS, RECORDS, VARIANTS, catalogue_costs, prices, signatures,
                    design, per_bit, solve, LIMIT)
from terrain import population

OUT = Path("out")
SEED = 270102
BUDGETS = (8,12,32)
ERRORS = (0,1)
BITS = 1 << POS


def tsv(name, rows):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pack(name, records):
    # Actual score arrays. Stable row order, little-endian signed 32-bit.
    raw = np.stack(records).astype("<i4")
    stream = base64.b64encode(zlib.compress(raw.tobytes(),9)).decode()
    assert np.array_equal(raw,np.frombuffer(zlib.decompress(base64.b64decode(stream)),
                                            dtype="<i4").reshape(raw.shape))
    for i in range(0,len(stream),48000):
        (OUT/f"{name}.{i//48000:02}.b64").write_text(stream[i:i+48000]+"\n")
    print(name, raw.shape, len(stream), "base64 characters")


def evaluate(pred, true, fits, isshared):
    _,nw,bits,eligible,winning = pred.T
    sign = per_bit(winning)
    forced = sign!=0
    forced_by_size = forced & (per_bit(eligible)==0)
    correct = (sign[:,None,:]>0)==true
    mask = forced[:,None,:]
    wrong = mask & ~correct
    full = forced.all(1)
    joint_error = full[:,None] & ~correct.all(2)
    def number(x):
        return int(np.count_nonzero(x))
    return dict(empty=number(nw==0), multi_world=number(nw>1),
                multi_label=number((nw>0)&~full), complete=number(full),
                joint_right=number(full)*16-number(joint_error),
                joint_wrong=number(joint_error), forced=number(forced)*16,
                wrong=number(wrong), length_only=number(forced_by_size)*16,
                length_wrong=number(wrong & forced_by_size[:,None,:]),
                truth_fits=number(fits), wrong_when_fits=number(wrong & fits[:,:,None]),
                shared_calls=number(mask & isshared[:,:,None]),
                shared_wrong=number(wrong & isshared[:,:,None]),
                max_bits=int(bits.max()))


def check_baselines(pred, flags):
    eligible = per_bit(pred[:,3])
    opt = per_bit(pred[:,4])
    assert np.all((eligible==0) | (eligible==opt))
    # If both completions change a bit, each occurs eight times.
    ambiguous = flags.min(1)!=flags.max(1)
    assert np.array_equal(eligible==0,ambiguous)
    assert (flags.sum(1)[ambiguous]==8).all()
    assert ((eligible[:,None,:]==0) | ((eligible[:,None,:]>0)==flags)).all()
    return ambiguous


def active_test(outputs, flags, ambiguous):
    hist = np.bincount(ambiguous.sum(1),minlength=5)
    answers = np.zeros_like(flags)
    choices = np.zeros((4096,4),dtype=int)-1
    for k in range(4096):
        plan = design(k)
        assert set(plan)==set(np.nonzero(ambiguous[k])[0])
        # Each selected question is indispensable. Change only one
        # withheld controller bit and preserve every other observation.
        for j in POS:
            if j not in plan:
                answers[k,:,j] = (signatures(ROWS[k,0]) & BITS[j])!=0
                continue
            (q,x,y), p = plan[j]
            assert (q,x,y)==(j,1,1)
            assert flags[k,0,j]!=flags[k,1<<j,j]
            choices[k,j] = 4*q+2*x+y
            assert np.array_equal(p.low,outputs[k,:,q,2*x+y])
            # Decode by intersecting the measured value with the full
            # candidate profiles. Include +/-5 count endpoints.
            candidate = (signatures(ROWS[k]) & BITS[j])!=0
            for delta in (-5,0,5):
                hits = abs(outputs[k,:,q,2*x+y,None]+delta-p.low)<=5
                assert hits.any(1).all()
                predicted = (hits & candidate).any(1)
                assert not np.any(predicted & (hits & ~candidate).any(1))
                answers[k,:,j] = predicted
                assert np.array_equal(predicted,flags[k,:,j])
    assert np.array_equal(flags,answers)
    pack("plans",[choices])
    return dict(min_readings_hist=hist.tolist(), per_property=ambiguous.sum(0).tolist(),
                whole_correct=int(answers.all(2).size), worst_readings=int(ambiguous.sum(1).max()),
                readings_total_per_record_sum=int(ambiguous.sum()))


def null_test(flags, pred, ambiguous):
    """Single hidden replicate per record, then 999 random whole-vector swaps
    in each 16-member stratum. Preserve ties, sharing in the joint response,
    and every training record. Census above is the primary exact null."""
    rng = np.random.default_rng(SEED)
    sign = per_bit(pred[:,4])
    active = (sign!=0)&ambiguous
    # Draw one full answer per record before the swaps. A uniform cyclic
    # shift of all 16 indices is a bijection in each stratum.
    start = rng.integers(16,size=4096)
    scores = []
    for i in range(1000):
        index = start if i==0 else (start+rng.integers(16,size=4096))%16
        actual = flags[RECORDS,index]
        scores.append(int(np.sum(((sign>0)==actual)&active)))
    (OUT/"null.txt").write_text("\n".join(map(str,scores))+"\n")
    return dict(seed=SEED,n=int(active.sum()), observed=scores[0],
                shuffled_mean=float(np.mean(scores[1:])),
                p_upper=(1+sum(x>=scores[0] for x in scores[1:]))/1000)


def detailed(pred, flags):
    sign = per_bit(pred[:,4])
    ref = per_bit(pred[:,3])
    result = []
    for j in POS:
        p = sign[:,None,j]
        truth = flags[:,:,j]
        result.append(dict(test="STRE"[j], pos=int(truth.sum()), neg=int((~truth).sum()),
            tp=int(((p==1)&truth).sum()),fp=int(((p==1)&~truth).sum()),
            tn=int(((p==-1)&~truth).sum()),fn=int(((p==-1)&truth).sum()),
            unresolved=int((p==0).sum()*16), from_fit=int((ref[:,j]!=0).sum()*16)))
    return result


def frontier(costs):
    result = []
    labels = signatures(ROWS).ravel()
    # All-high record. Number of zero bits in the 12 observed positions.
    distance = np.repeat([12-int(i).bit_count() for i in RECORDS],16)
    for name,B in product(VARIANTS,range(8,33)):
        size = prices(costs,name,B).ravel()
        # Minimum for each exact error and joint label, then allow <= e.
        curve = np.full((13,16),LIMIT,dtype=int)
        np.minimum.at(curve,(distance,labels),size)
        for e,v in enumerate(np.minimum.accumulate(curve,axis=0)):
            value = int(v.min())
            labels_here = np.flatnonzero((v==value)&(v<LIMIT)).tolist()
            if name=="nand":
                assert (labels_here==[15])==(B>=12 and e<4)
            if name=="nor" and B>=28 and e==0:
                assert labels_here==[0]
            if name in ("flat","pool") and B>=12 and e==0:
                assert labels_here==[0,15]
            result.append(dict(language=name,B=B,e=e,bits=value if value<LIMIT else -1,
                               labels=",".join(map(str,labels_here))))
    tsv("boundary.tsv",result)


def main():
    assert __debug__
    OUT.mkdir(exist_ok=False)
    rows,outputs,flags = population()
    assert np.array_equal(rows,ROWS)
    assert np.array_equal((flags*BITS).sum(2),signatures(ROWS))
    assert np.all(outputs[:,:,:,0:3]==outputs[:,0:1,:,0:3])
    assert np.all(np.bincount(signatures(ROWS).ravel(),minlength=16)>0)
    costs = catalogue_costs()
    isshared = (ROWS==ROWS[:,:,:1]).all(2)
    assert isshared.sum()==16
    raw,summary,detail,primary = [],[],[],{}
    for name,B,e in product(VARIANTS,BUDGETS,ERRORS):
        size = prices(costs,name,B)
        pred = solve(size,RECORDS,e)
        raw.append(pred)
        summary.append(dict(language=name,B=B,e=e,**evaluate(pred,flags,size<LIMIT,isshared)))
        if (B,e)==(32,0):
            assert (pred[:,0]==16).all()
            ambiguous = check_baselines(pred,flags)
            assert 2*summary[-1]["length_wrong"]==summary[-1]["length_only"]
            detail.extend(dict(language=name,**s) for s in detailed(pred,flags))
            primary[name] = pred
    pack("records",raw)
    tsv("scores.tsv",summary)
    tsv("effects.tsv",detail)
    frontier(costs)
    nand,nor = [per_bit(primary[l][:,4]) for l in ("nand","nor")]
    results = dict(worlds=int(flags.size//4), records=len(RECORDS),
        signature_counts=np.bincount(signatures(ROWS).ravel()).tolist(),
        gates_opposite=((nand*nor)==-1).sum(0).tolist(),
        active=active_test(outputs,flags,ambiguous),
        conditional_shuffle_nand=null_test(flags,primary["nand"],ambiguous))
    print(results)
    (OUT/"results.json").write_text(json.dumps(results,indent=1)+"\n")


if __name__=="__main__":
    main()
