"""Controlled counterfactuals on recorded panels. The clock is a specified VM."""
import itertools

import numpy as np
from codec import Engine, save, audit, mi
from lines import panels, FRESH, OLD, learn


def emit(n,values):
    # One public time counter with an unobserved additive start-up in
    # [0,96]. A paired experiment uses one common start-up for its runs.
    actions = {m:(lambda state,m=m: m if not state else None) for m in range(1,n+1)}
    def total(m):
        if m:
            return values[m]-1,values[m]+97
    def delta(m):
        if m and m>1:
            v = values[m]-values[1]
            return v-2,v+2
    return Engine.probes(0,actions,{"total":total,"minus_one":delta},depth=1)


def plan(values,labels):
    for m in range(1,9):
        probes = emit(m,values)
        design = Engine.design(labels,probes,radius=0,max_readings=1)
        if design.indices:
            p = probes[design.indices[0]]
            return dict(largest=m,read=p.sensor,word=p.word,margin=design.gap,
                        lo=p.low.tolist(),hi=p.high.tolist()),p
    return None,None


def real_times():
    signs,_ = learn(*panels(OLD))
    x,y = panels(FRESH)
    header = "10"+"".join("1" if s<0 else "0" for s in signs)
    vals = {}
    for k in range(1,9):
        rates = audit(x[:k],y[:k],10000,{"code":(header,x[:k]@signs)},True)
        vals[k] = rates["code"][1]
    return vals


def resource_test():
    base = real_times()
    result = dict(ticks=base)
    for kind,extra in {"hidden":[0,0],"slow":[0,2],"compiled":[0,0],
                       "padded":[2,2],"aliases":[0,2,0]}.items():
        ts = {k:(np.zeros(len(extra),dtype=int) if kind=="hidden" else
                 val+k*np.array(extra)) for k,val in base.items()}
        labels = [0]+[1]*(len(extra)-1)
        solution,p = plan(ts,labels)
        assert (p is not None)==(kind=="slow")
        if p is not None:
            assert solution["largest"]==4 and p.sensor=="minus_one"
            for a in range(len(labels)):
                for start in range(97):
                    for u,v in itertools.product([-1,0,1],repeat=2):
                        reading = (ts[4][a]+start+u)-(ts[1][a]+start+v)
                        assert Engine.compatible(labels,[p],[reading],radius=0)==(labels[a],)
        # Enumerate a fair implementation label. In aliases the second
        # implementation compiles with probability 1/2. Replicate the first
        # label twice. All have identical predictions and the same old record.
        state = [0,0,1,2] if kind=="aliases" else [0,1]
        draws = [(labels[j],int(ts[4][j]-ts[1][j]+u-v)) for j in state
                 for u,v in itertools.product([-1,0,1],repeat=2)]
        threshold = (base[4]-base[1]+3) if kind!="hidden" else 3
        info = mi([x for x,y in draws],[y>=threshold for x,y in draws])
        result[kind] = dict(plan=solution,conditional_bits=info,draws=draws)
    return result


def communication():
    # U is the sign of a recorded panel discrepancy, used only as a
    # nonconstant common source. A=U normally. Clamp A to either bit.
    x,y = panels(FRESH)
    u = ((x@learn(*panels(OLD))[0])>y).astype(int)
    assert set(u)=={0,1}
    # The writer sees response pairs for legal commands and searches
    # over readouts of a fixed, public bit on the receiver side.
    def obs(state):
        cmd,j = state
        code = {"observe":u[j],"clamp0":0,"clamp1":1}[cmd]
        v = np.array([code,u[j]])
        return v,v
    def search(cmds):
        actions = {c:(lambda s,c=c:(c,s[1])) for c in cmds}
        ps = Engine.probes(("observe",0),actions,{"receiver":obs},depth=1)
        sol = Engine.design(["direct","common"],ps,radius=0)
        return [ps[j].word for j in sol.indices]
    a,b = search(["observe"]),search(["observe","clamp0","clamp1"])
    assert not a and len(b)==1
    # Fully crossed intervention, balanced within each actual record.
    background = np.repeat(u,2)
    free = np.tile([0,1],len(u))
    assert mi(free,free)==1 and abs(mi(free,background))<1e-12
    return dict(passive_word=a,intervention_word=b,n=len(u),background=u.tolist(),
                passive_bits_both=mi(u,u),crossed_direct=mi(free,free),
                crossed_common=mi(free,background))


if __name__=="__main__":
    assert __debug__
    r = resource_test()
    r["communication"] = communication()
    save("meter.json",r)
    print("Meter boundary and paired interventions checked.")
