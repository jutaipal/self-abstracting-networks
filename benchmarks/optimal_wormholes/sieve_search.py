"""Replay policies using only requested screen evaluations. Confirmation is a fresh comparison."""
import sys
from pathlib import Path
from time import perf_counter_ns as clock
from statistics import median
import json
import numpy as np
import pandas as pd
from check_entry import save
from sieve_wave import read,features,FAMILIES,ENDPOINTS,SEEDS,label

# Prefix notation. Each head has a known arity. Tokens are five bits per node
# with one bit per list entry and a terminator. The library is a modelling choice.
EXPR={
 "Q":"Square ZMeans",
 "H":"Pair Radius White ZMeans Excess95 Radius White ZMeans",
 "L":"Pair Peak Center Trace Peak Diff Trace",
 "F":"Pair Peak FFT Center Trace Ratio Peak FFT Center Trace Norm FFT Center Trace",
 "G":"GroupNorm Peel ZMeans",
 "T":"Generate Homology Peel ZMeans"}
ARITY={"ZMeans":0,"Trace":0,"Pair":2,"Ratio":2}
ATOMS=(1,2,4,8,16,32)
CODES=("macro","mask","expr","weights")
POLICIES=("forward","backward","withdraw","halves","orthogonal","layers","short","expr_short",
          "cheap_all","exhaustive")


def language():
    tokens=sorted({w for s in EXPR.values() for w in s.split()})
    assert len(tokens)<=32
    for s in EXPR.values():
        pending=1
        for w in s.split():
            assert pending>0
            pending+=ARITY.get(w,1)-1
        assert pending==0
    return tokens


def price(mask,code,params=0):
    if code=="mask": return 6
    if code=="expr":
        return 1+sum(1+5*len(EXPR[k].split()) for i,k in enumerate(FAMILIES) if mask>>i&1)
    if code=="weights": return 1+4*mask.bit_count()+params
    if code=="macro": return 1+4*mask.bit_count()
    raise ValueError(code)


def novelty(parts,fit):
    # Sequentially maximise the fraction of feature energy not explained
    # by the span already selected. Paying for all views is necessary here.
    z=parts[0][fit]
    rem=list(range(1,7))
    order=[]
    while rem:
        def score(i):
            f=parts[i][fit]
            residual=f-z@np.linalg.lstsq(z,f,rcond=1.e-8)[0]
            return float(np.sum(residual**2)/max(1e-10,np.sum(f**2)))
        j=max(rem,key=score)
        rem.remove(j)
        order.append(1<<(j-1))
        z=np.column_stack([z,parts[j][fit]])
    return order


def walk(kind,key,order):
    # First visit is charged. A hit in this local cache reuses the fitted model.
    visited={}
    def visit(m):
        if m not in visited: visited[m]=key(m)
        return visited[m]
    visit(0)
    if kind in ("forward","backward","orthogonal"):
        current=63 if kind=="backward" else 0
        visit(current)
        for a in (order if kind=="orthogonal" else ATOMS):
            new=current^a
            if visit(new)<visit(current): current=new
    elif kind=="withdraw":
        visit(63)
        for a in ATOMS: visit(63^a)
    elif kind=="halves":
        halves=[(1,4,16),(2,8,32)]
        halves.sort(key=lambda g:visit(sum(g)))
        for a,b,c in halves:
            visit(a+c)
            visit(b)
        a,b,c=halves[0]
        visit(min((a,c),key=lambda i:price(i,"expr")))
    elif kind=="layers":
        for m in [1,3,7,15,31,63,16]: visit(m)
    elif kind in ("short","expr_short"):
        code="macro" if kind=="short" else "expr"
        for m in sorted(range(1,64),key=lambda v:(price(v,code),v))[:7]:
            visit(m)
    elif kind in ("exhaustive","cheap_all"):
        for m in range(64 if kind=="exhaustive" else 32): visit(m)
    else:
        raise ValueError(kind)
    assert kind in ("exhaustive","cheap_all") or len(visited)<=8
    return min(visited,key=visited.get),list(visited)


def raw_rows(out):
    for k in ENDPOINTS:
        frame=pd.read_csv(out/f"{k}_scores.tsv",sep="\t",dtype={"mask":str},float_precision="round_trip")
        for (seed,shift),rows in frame.groupby(["seed","shift"]):
            D={(int(r.mask) if r.mask.isdigit() else r.mask,r.split):r
               for r in rows.itertuples(index=False)}
            yield k,int(seed),int(shift),D


def rmse(r):
    return (r.sse/r.n)**.5


def length(r,mask,code):
    return int(r.rice)+price(mask,code,int(r.params))


def ratings(d,part,code):
    return {m:(length(d[m,part],m,code),rmse(d[m,part]),m.bit_count(),m) for m in range(64)}


def promote(d,mask,base,code):
    a,b=d[mask,"confirm"],d[base,"confirm"]
    return mask if a.sse<b.sse and length(a,mask,code)<length(b,base,code) else base


def timings(out):
    clocks=pd.read_csv(out/"times.tsv",sep="\t",dtype={"mask":str})
    return {(k,int(m) if m.isdigit() else m):float(np.median(rs.ns))/1e6
            for (k,m),rs in clocks.groupby(["task","mask"])}


def bill(keys,gas,t,orth_ms=0):
    union=0
    for m in keys: union|=m
    if orth_ms: union=63
    if union&32: union|=16
    return (t["features","raw"]+sum(t["features",k] for i,k in enumerate(FAMILIES) if union>>i&1)
            +sum(t[gas,m] for m in keys)+orth_ms)


def main(path,out):
    data,days,split,dates,ys=read(path,out)
    parts,_,_=features(data,split=="fit")
    t=timings(out)
    clocks=[]
    for _ in range(5):
        start=clock()
        order=novelty(parts,split=="fit")
        clocks.append((clock()-start)/1e6)
    orth_ms=median(clocks)
    save(out/"orthogonal_time.tsv",[dict(rep=i,ms=v) for i,v in enumerate(clocks)])
    save(out/"language.tsv",[dict(symbol=x,head=EXPR[x],macro=4,expr=price(1<<i,"expr")-1)
                             for i,x in enumerate(FAMILIES)])
    print("Prefix symbols",language(),"orthogonal order",list(map(label,order)))
    runs,oracle,interactions,peeling=[],[],[],[]
    for gas,seed,shift,d in raw_rows(out):
        common=dict(gas=gas,seed=seed,shift=shift)
        for code in (("macro",) if shift else CODES):
            keys=ratings(d,"screen",code)
            best=min(keys,key=keys.get)
            # Only the keys of models visited by the policy are exposed.
            for kind in POLICIES:
                chosen,visited=walk(kind,keys.__getitem__,order)
                assert chosen==min(visited,key=keys.get)
                keep=promote(d,chosen,0,code)
                old=d[0,"test"]
                ans=d[keep,"test"]
                runs.append(dict(**common,code=code,policy=kind,proposed=chosen,keep=keep,
                    fits=len(visited),path=",".join(map(str,visited)),gap=keys[chosen][0]-keys[best][0],
                    screen_bits=keys[chosen][0],test_bits=length(ans,keep,code),
                    delta=length(old,0,code)-length(ans,keep,code),
                    rmse=rmse(ans),screen_winner_test=rmse(d[chosen,"test"]),
                    bias=ans.bias,large=ans.extreme))
            gate=promote(d,63,31,code)
            accept=gate==63
            for part in ("screen","confirm","test"):
                prior,full=d[31,part],d[63,part]
                peeling.append(dict(**common,code=code,split=part,accepted=int(accept),
                     prior=length(prior,31,code),full=length(full,63,code),
                     gain=length(prior,31,code)-length(full,63,code),
                     old_rmse=rmse(prior),full_rmse=rmse(full),n=prior.n))
        if shift: continue
        # All remaining queries are diagnostics after screen decisions are fixed.
        acceptable=[m for m in range(64) if rmse(d[m,"screen"])<=1.01*rmse(d[63,"screen"])]
        smallest=min(acceptable,key=lambda m:(m.bit_count(),d[m,"screen"].sse,m))
        for name,m in [("raw",0),("all",63),("without_T",31),("smallest",smallest),
                       ("screen_rmse",min(range(64),key=lambda k:d[k,"screen"].sse)),
                       ("test_oracle",min(range(64),key=lambda k:d[k,"test"].sse)),
                       ("affine","affine"),("ridge","ridge"),("trees","trees")]:
            v=d[m,"test"]
            oracle.append(dict(**common,method=name,mask=m,screen=rmse(d[m,"screen"]),
                test=rmse(v),bias=v.bias,n=v.n,large=v.extreme,worst=v.peak,tail_n=v.tail_n,
                tail_rmse=(v.tail_sse/v.tail_n)**.5 if v.tail_n else "NA"))
        for a in ATOMS:
            for b in ATOMS:
                if a>=b: continue
                if min(d[a,"screen"].sse,d[b,"screen"].sse)>=d[0,"screen"].sse-1.e-10 and (
                        d[a+b,"screen"].sse < .99*d[0,"screen"].sse):
                    interactions.append(dict(**common,pair=label(a+b),**{s:rmse(d[0,s])-rmse(d[a+b,s])
                                             for s in ("screen","confirm","test")}))
    save(out/"policies.tsv",runs)
    save(out/"comparators.tsv",oracle)
    save(out/"peeling.tsv",peeling)
    if interactions: save(out/"interactions.tsv",interactions)
    else: (out/"interactions.tsv").write_text("gas\tseed\tshift\tpair\tscreen\tconfirm\ttest\n")
    pay=[]
    for r in runs:
        if r["seed"]==SEEDS[0] and r["code"]=="macro" and not r["shift"]:
            keys=list(map(int,r["path"].split(",")))
            pay.append(dict(gas=r["gas"],policy=r["policy"],ms=bill(keys,r["gas"],t,
                         orth_ms if r["policy"]=="orthogonal" else 0.)))
    save(out/"policy_times.tsv",pay)
    print("Incremental timing ms",t["features","G"],t["features","T"])
    print("Paths",len(runs),"singleton misses",len(interactions))
    for r in oracle:
        if r["seed"]==SEEDS[0]: print(r["gas"],r["method"],r["mask"],round(r["screen"],4),round(r["test"],4))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
