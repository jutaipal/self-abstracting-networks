"""Finite zero-error message sizes conditional on requested output and tolerance."""
from math import factorial,log2,prod
from pathlib import Path
import csv
import gzip
import json
import numpy as np
from bench import OUT,NORMALS,N,save,rows
from receiver import receive,transmit
from particles import CASES,counts


def partitions(n):
    def go(i,blocks):
        if i==n:
            yield blocks
            return
        for j,b in enumerate(blocks):
            yield from go(i+1,blocks[:j]+(b|(1<<i),)+blocks[j+1:])
        yield from go(i+1,blocks+(1<<i,))
    return list(go(1,(1,)))


def frontier(outputs,parts):
    # A common reply exists for a block exactly when the largest
    # coordinate range in the block is at most twice the tolerance.
    radius = {}
    for b in range(1,256):
        values = outputs[[i for i in range(8) if (1<<i)&b]]
        radius[b] = float(np.max(np.ptp(values,axis=0)))/2
    cost = [(max(radius[b] for b in p),p) for p in parts]
    for bits in range(4):
        r,split = min((entry for entry in cost if len(entry[1])<=2**bits),
                      key=lambda rp:(round(rp[0],13),len(rp[1])))
        yield dict(bits=bits,min_worst_error=r,groups="|".join(
             "".join(str(i) for i in range(8) if b&(1<<i)) for b in split))


def compile_rule(plan):
    # Six-bit support. Each selected feature has a shared or variable sign
    # and one three-bit integer amplitude in half units with offset four.
    basis = plan["basis"]
    rule = "".join(str(int(j in basis)) for j in range(6))
    payloads = [""]*8
    for column in np.array(plan["coefficients"]).T:
        levels = set(column)
        assert len(levels)==1 or (len(levels)==2 and min(levels)==-max(levels))
        code = int(2*max(levels))+4
        assert 0<=code<=7 and code-4==2*max(levels)
        varies = len(levels)>1
        rule += str(int(varies))+format(code,"03b")
        if varies:
            payloads = [bits+str(int(v>0)) for bits,v in zip(payloads,column)]
    assert len(set(payloads))==8
    return rule,payloads


def main():
    plan = json.loads((OUT/"plan.json").read_text())["gas"]
    rule,states = compile_rule(plan)
    response = np.array([receive(rule+s,NORMALS) for s in states])
    actual = np.array([[float(r[f"case{i}"]) for i in range(8)] for r in rows("predictions.tsv")]).T
    np.testing.assert_allclose(actual,response,atol=1e-12,rtol=0)
    parts = partitions(8)
    assert len(parts)==4140
    face = NORMALS.index((1,1,0))
    outputs = {"scalar":response[:,[NORMALS.index((0,0,1))]],
               "one_face":response[:,[face]],"chosen":response[:,[plan["sensor"]]],"all":response}
    results = [dict(task=task,**row) for task,y in outputs.items() for row in frontier(y,parts)]
    save("frontier.tsv",results)
    # Same detector setting on every trial, no template lookup by world index.
    sent = []
    with gzip.open(OUT/"gas_readings.tsv.gz","rt") as f:
        for t in csv.DictReader(f,delimiter="\t"):
            if t["policy"]!="designed":
                continue
            payload = transmit(rule,plan["normal"],float(t["reading"]))
            predicted = receive(rule+payload,NORMALS)
            error = abs(predicted-actual[int(t["world"])]).max()
            assert error<1e-12
            sent.append(dict(seed=t["seed"],draw=t["draw"],case=t["world"],data=payload,max_error=error))
    assert len(sent)==2048
    save("messages.tsv",sent)
    details = []
    for i,s in enumerate(CASES):
        sizes = counts(s)
        # Given the histogram every tagged ordering is equally likely.
        choices = factorial(N)//prod(factorial(int(x)) for x in sizes)
        details.append(dict(case=i,occupancies=",".join(map(str,sizes)),state=states[i],
            log2_microstates=log2(choices),fixed_bits_for_order=(choices-1).bit_length()))
    save("reverse.tsv",details)
    size = Path("receiver.py").stat().st_size
    print("Delivery",rule,len(rule),"bits plus",len(states[0]),"per gas.",
          len(NORMALS),"normals,",len(sent),"decodes. Receiver bytes",size,"bits with length",8*size+2*size.bit_length()-1)
    print("Mean bits in random order given exact counts",np.mean([d["log2_microstates"] for d in details]))
    print("Probe index",format(plan["sensor"],"08b"))


if __name__=="__main__":
    main()
