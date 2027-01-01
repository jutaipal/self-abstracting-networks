"""Sequential withdrawal and held-out pricing. Secondary stress check on the same site."""
from pathlib import Path
from time import perf_counter_ns as clock
import sys
import json
import numpy as np
from check_entry import save
from sieve_wave import read,features,columns,fit_sc,ENDPOINTS,label
from sieve_fit import rice
from sieve_search import ATOMS,price
from sieve_refit import FRESH


def withdraw(query,tolerance=1.01):
    """query returns screen RMSE, with no confirmation or test data."""
    m=63
    cap=query(m)*tolerance
    path=[m]
    while m:
        nxt=min((m-b for b in ATOMS if b&m),key=lambda k:(query(k),k))
        if query(nxt)>cap: break
        m=nxt
        path.append(m)
    return m,path


def run(path,out):
    x,days,split,dates,targets=read(path,out)
    bank,_,_=features(x,split=="fit")
    results=[]
    routes=[]
    for j,(gas,(nom,unit)) in enumerate(ENDPOINTS.items()):
        y=targets[:,j]
        fit,screen,confirm,test=[(split==s)&np.isfinite(y) for s in ("fit","screen","confirm","test")]
        def err(p,ix):
            return float(np.sqrt(np.mean((y[ix]-p[ix])**2)))
        def measure(p,m,ix):
            return rice(y[ix],p[ix],unit)[0]+price(m,"macro")
        for seed in FRESH:
            cache={}
            def ask(m):
                if m not in cache:
                    p,_=fit_sc(columns(bank,m),fit,y[fit],days//7,seed)
                    cache[m]=(p,err(p,screen))
                return cache[m][1]
            chosen,path_taken=withdraw(ask)
            # Both endpoints of this separate contrast have been fit at the first deletion.
            pred=cache[chosen][0]
            allp=cache[63][0]
            cheap=cache[31][0]
            safe=chosen if err(pred,confirm)<=1.01*err(allp,confirm) else 63
            paid=all(err(allp,i)<err(cheap,i) and measure(allp,63,i)<measure(cheap,31,i)
                     for i in (screen,confirm))
            ratio=err(pred,test)/err(allp,test)
            results.append(dict(gas=gas,seed=seed,queries=len(cache),chosen=chosen,kept=safe,
                     size=chosen.bit_count(),path=",".join(map(str,path_taken)),
                     ratio=ratio,confirmed_ratio=err(cache[safe][0],test)/err(allp,test),
                     full_gain=measure(cheap,31,test)-measure(allp,63,test),promoted=int(paid),
                     full_test=err(allp,test),group_test=err(cheap,test)))
            for m,(p,e) in cache.items():
                routes.append(dict(gas=gas,seed=seed,mask=m,screen=e,confirm=err(p,confirm),
                             test=err(p,test),screen_bits=measure(p,m,screen),
                             confirm_bits=measure(p,m,confirm),test_bits=measure(p,m,test)))
    save(out/"adaptive.tsv",results)
    save(out/"queries.tsv",routes)
    print("queries",len(routes),"of",64*len(results))
    print("families retained",sum(a["size"] for a in results),"of",6*len(results))
    for key in ("ratio","confirmed_ratio"):
        print(key,"at most 1% worse",sum(a[key]<=1.01 for a in results),"of",len(results),
              "largest ratio",round(max(a[key] for a in results),5))
    print("Positive full gains",sum(a["full_gain"]>0 for a in results),
          "promotions",sum(a["promoted"] for a in results),
          "gross gain retained",sum(a["promoted"]*a["full_gain"] for a in results))
    print("Post hoc savings ceiling with perfect retention",
          sum(max(a["full_gain"],0) for a in results),"total equivalent bits before any search charge")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
