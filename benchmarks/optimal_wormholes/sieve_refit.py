"""Exploratory follow-up. Different solver seeds, same physical samples."""
import sys
from pathlib import Path
import numpy as np
from check_entry import save
from sieve_search import raw_rows,rmse,ATOMS
from sieve_wave import read,features,fit_sc,columns,ENDPOINTS,SEEDS,label

FRESH=(3001,3163,3319,3461,3613,3761,3911,4057)


def run(path,out):
    X,days,split,dates,Y=read(path,out)
    panel={(g,s):d for g,s,h,d in raw_rows(out) if not h}
    def ratio(d,m,k):
        return rmse(d[m,k])/rmse(d[63,k])
    def worst(m):
        return max(ratio(d,m,"screen") for d in panel.values())
    # Use only the old screen to find a common set. A fit always includes means.
    viable=[m for m in range(64) if worst(m)<=1.01]
    pick=min(viable,key=lambda m:(m.bit_count(),worst(m),m))
    assert pick==15
    ids=("screen","confirm","test")
    rows=[]
    for (gas,seed),d in panel.items():
        # Leave-one-out, recombine the individually necessary families, and re-evaluate.
        required=sum(b for b in ATOMS if ratio(d,63-b,"screen")>1.01)
        # Also re-test each deletion from the current set with the same fixed threshold.
        mask=63
        checked={63}
        while mask:
            children=[mask-a for a in ATOMS if mask&a]
            checked.update(children)
            first=min(children,key=lambda a:(ratio(d,a,"screen"),a))
            if ratio(d,first,"screen")>1.01: break
            mask=first
        minimum=min((m for m in range(64) if ratio(d,m,"screen")<=1.01),
                    key=lambda m:(m.bit_count(),ratio(d,m,"screen"),m))
        for key,m,n in [("withdraw_refit",required,len({63,required,*[63-b for b in ATOMS]})),
                        ("adaptive_drop",mask,len(checked)),("minimum",minimum,64),("shared",pick,64)]:
            rows.append(dict(gas=gas,seed=seed,method=key,subset=label(m),size=m.bit_count(),
                tried=n,**{k:ratio(d,m,k) for k in ids}))
    save(out/"withdrawal.tsv",rows)
    print("Shared feasible on screen",list(map(label,viable)),"smallest",label(pick))
    for method in ("withdraw_refit","adaptive_drop","minimum","shared"):
        r=[v for v in rows if v["method"]==method]
        print(method,"sizes",[v["size"] for v in r],"fits",sum(v["tried"] for v in r),
              "within 1% or better",*[sum(v[k]<=1.01 for v in r) for k in ids],
              "worst test increase %",round(100*(max(v["test"] for v in r)-1),3))
    bank,_,_=features(X,split=="fit")
    records=[]
    forecasts=[]
    for j,gas in enumerate(ENDPOINTS):
        y=Y[:,j]
        fit=(split=="fit")&np.isfinite(y)
        valid=(split=="test")&np.isfinite(y)
        for seed in FRESH:
            errs={}
            pp={}
            for m in (0,pick,31,63):
                pred,_=fit_sc(columns(bank,m),fit,y[fit],days//7,seed)
                pp[label(m)]=pred[valid]
                errs[label(m)]=float(np.sqrt(np.mean((pred[valid]-y[valid])**2)))
            records.append(dict(gas=gas,seed=seed,**errs,ratio=errs[label(pick)]/errs["QHLFGT"]))
            forecasts.extend(dict(gas=gas,seed=seed,day=dt,**{k:float(a[i]) for k,a in pp.items()})
                             for i,dt in enumerate(dates[valid]))
    save(out/"fresh.tsv",records)
    save(out/"fresh_predictions.tsv",forecasts)
    print("Fresh repeats within 1% or better",sum(x["ratio"]<=1.01 for x in records),
          "of",len(records),"worst ratio",max(x["ratio"] for x in records))
    for g in ENDPOINTS:
        r=[x for x in records if x["gas"]==g]
        for before,after in [("QHLFGT","QHLF"),("QHLFG","QHLFGT"),("raw","QHLF")]:
            diff=np.array([x[after]-x[before] for x in r])
            print(g,after,"vs",before,"wins/ties/losses",int((diff< -1e-10).sum()),
                  int((abs(diff)<=1e-10).sum()),int((diff>1e-10).sum()))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
