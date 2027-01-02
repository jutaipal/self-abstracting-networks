"""Exploratory comparison conditional on the receiver's own past."""
import json
import numpy as np
from codec import gamma, decode, encode, mi, best, save, OUT
from clock import header, clock, window, record, FS, E, B, TEST


def conditional(y,x):
    t = y[:-1]>=0
    current = y[1:]>=0
    tx = x[1:]>=0
    return float(sum(m.mean()*mi(current[m],tx[m]) for m in [t,~t] if m.any()))


def recover(stream,n,at):
    q = 0
    result = []
    for _ in range(n):
        j = stream.index("1",at)
        width = j-at+1
        v = int(stream[j:j+width],2)
        at = j+width
        q += v//2 if v%2 else -(v//2)
        result.append(q)
    assert at==len(stream)
    return np.array(result)


def trial(h,l,w):
    k = w["second"]
    x,y = window(h,l,k*FS+round(.4*FS),TEST)
    preds = {"zero":("01",np.zeros(len(y),dtype=int))}
    for name,v in w["metrics"].items():
        d,g = v["lag_quarters"],v["gain_halves"]
        preds[name]=(header(d,g),clock(x,d,g,True))
    delay = w["metrics"]["flex"]["lag_quarters"]
    info = conditional(y,clock(x,delay,2,True))
    results = {}
    for e in E:
        raw = w["prices"][str(e)]["costs"]
        costs = {k:[a+1,b+1,c,d] for k,(a,b,c,d) in raw.items()}
        for name,(head,p) in preds.items():
            indices = (y-p+e)//(2*e+1)
            increments = np.diff(indices,prepend=0)
            stream = "1"+head+"".join(gamma(int(z)) for z in increments)
            restored = recover(stream,len(y),1+len(head))
            assert np.array_equal(restored,indices)
            # Use the original header from the stream and restore the
            # absolute residual words before calling either interpreter.
            original = stream[1:1+len(head)]+"".join(gamma(int(z)) for z in restored)
            assert original==encode(y,p,e,head)
            for graph in (True,False):
                out,t,m = decode(x,len(y),e,original,False,graph)
                assert int(max(abs(out-y)))<=e
            costs["diff_"+name]=[len(stream),t-len(original)+len(stream)+len(y),m+64,
                                 int(max(abs(out-y)))]
        base = [k for k in costs if k in ("literal","zero","diff_zero")]
        free = base+["sync","diff_sync"]
        results[e] = {name:best(costs,keys,len(y),B)
                      for name,keys in [("own",base),("sync",free),("all",list(costs))]}
    return [k,info,results]


def main():
    assert __debug__
    for tag in ["primary","dc"]:
        h,l = [record(site,tag=="dc") for site in ["H1","L1"]]
        source = [w for a in (0,8,16) for w in json.loads((OUT/f"{tag}_{a}.json").read_text())]
        rows = [trial(h,l,w) for w in source]
        event, = [r for r in rows if r[0]==15]
        order = sum(r[1]>=event[1] for r in rows)
        print(tag,"empirical sign CMI",event[1],"inclusive rank",order,len(rows))
        save(tag+"_history.json",rows)


if __name__=="__main__":
    main()
