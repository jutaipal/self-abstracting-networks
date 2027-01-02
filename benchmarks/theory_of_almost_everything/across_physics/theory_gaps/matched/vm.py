"""End-to-end discrete controller. Only the other job's success reaches the policy."""
import json
import csv
from itertools import product
import numpy as np

from search import SEEDS, OUT, Engine, save, synthesis

RELEASE = 32


def trial(target, packet, arm, threshold, baseline, shared, fee, jitter, pad=False, mirror=True):
    # The receiver knows its packet only after delivery. An independent
    # path may install it without using the lane shared with the observer.
    bypass = arm=="bypass"
    early = arm=="ready"
    dictionary = list(packet) if early else [None]*len(packet)
    # The operator reserves a barrier. Only a fixed lane of common
    # background tasks, per-transaction fee and dictionary writes precede it.
    work = ["background"]*(RELEASE-baseline-jitter)
    if arm=="fresh" or (bypass and mirror):
        work.extend(["fee"]*fee)
    if not (early or bypass):
        for i,orientation in enumerate(packet):
            dictionary[i]=orientation
            if shared:
                work.append("install")
    if pad and not (arm=="fresh" and shared):
        work.extend(["dummy"]*len(packet))
    assert len(work)<=RELEASE
    # Issue unit jobs until the wall at the reserved release tick.
    done=0
    for _ in range(threshold):
        if len(work)==RELEASE: break
        work.append("job")
        done+=1
    work.extend(["idle"]*(RELEASE-len(work)))
    # Private command conversion uses its own fixed reserved slots.
    tape=[]
    for tick,address in enumerate(target,start=len(work)):
        if bypass:
            out=address
        else:
            logical=address ^ packet[address//2]
            out=logical ^ dictionary[logical//2]
        tape.append((tick,out))
    assert tape==list(enumerate(target,start=RELEASE))
    # Challenge every possible request after the load, even unused ones.
    if not bypass:
        assert all((q ^ dictionary[q//2])==(q ^ packet[q//2]) for q in range(2*len(packet)))
    return int(done==threshold)


def decode_fixed(model):
    rows=model["rows"]
    probes=synthesis(rows,model["radius"])
    index={p.word[0]:p for p in probes}
    batch=[index[tuple(q)] for q in model["fixed"]]
    labels=[label for label,_ in rows]
    def decode(bits):
        ans=Engine.compatible(labels,batch,bits,radius=0)
        assert len(ans)==1
        return ans[0]
    return decode


def run_model(model,key,seed,ordinal):
    rng=np.random.default_rng([seed,ordinal])
    m=6 if key=="noisy" else 2
    read=decode_fixed(model)
    raw=[]
    for block in range(16):
        packet=rng.integers(0,2,size=m).tolist()
        target=rng.permutation(2*m).tolist()
        for b,c,fee in product(range(8,16),[0,1],(0,2) if key=="bypass" else (0,)):
            def ask(q):
                r=model["radius"]
                error=int(rng.integers(-r,r+1))
                return trial(target,packet,*q,b,c,fee,error)
            resp=[ask(q) for q in model["fixed"]]
            fixed=read(resp)
            t=model["tree"]
            path=[]
            while not isinstance(t,int):
                v=ask(t[0])
                path.append(v)
                t=t[1+v]
            assert t==fixed==c
            raw.append([block,b,c,fee,"".join(map(str,packet)),".".join(map(str,target)),
                        "".join(map(str,resp)),"".join(map(str,path)),fixed,t])
    with (OUT/f"{key}_{seed}.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["block","baseline","shared","fee","map","targets","fixed_bits","adaptive_bits",
                    "fixed_result","adaptive_result"])
        w.writerows(raw)
    return dict(cases=len(raw),fixed=len(model["fixed"]),
                adaptive_max=max(len(r[7]) for r in raw),adaptive_mean=sum(len(r[7]) for r in raw)/len(raw))


def adversarial(models):
    packet=[0,1]
    target=[3,2,1,0]
    def run(key,b,shared,fee,pad=False,mirror=True):
        t=models[key]["tree"]
        while not isinstance(t,int):
            bit=trial(target,packet,*t[0],b,shared,fee,0,pad,mirror)
            t=t[1+bit]
        return t
    # Matched fee is exactly confounded without the extra route.
    hidden=[run("main",b,0,2) for b in range(8,16)]
    bypass=[run("bypass",b,0,2) for b in range(8,16)]
    fake=[run("bypass",b,0,2,mirror=False) for b in range(8,16)]
    assert hidden==fake==[1]*8 and bypass==[0]*8
    # Full padding makes every order and threshold invisible.
    for b,k,arm in product(range(8,16),range(1,17),["fresh","ready"]):
        assert trial(target,packet,arm,k,b,0,0,0,True)==trial(target,packet,arm,k,b,1,0,0,True)
    return dict(plain_false=sum(hidden),matched_false=sum(bypass),unmatched_false=sum(fake),
                padded_equal_pairs=256)


def main():
    assert __debug__
    models=json.loads((OUT/"search.json").read_text())
    report={"controls":adversarial(models)}
    for j,key in enumerate(["main","noisy","bypass"]):
        report[key]={str(s):run_model(models[key],key,s,j) for s in SEEDS}
    save("vm.json",report)
    print("Verified fixed commands, post-load challenges, tree and fixed probes and deceptive controls.")


if __name__=="__main__":
    main()
