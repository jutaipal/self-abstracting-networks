"""Meter additional work from cached fast groups. No oracle access during routing."""
import sys
from pathlib import Path
from time import perf_counter_ns as now
import numpy as np
import pandas as pd
from check_entry import save
from sieve_fit import rice
from sieve_wave import read,features,columns,enrich,normalize,fit_sc,ENDPOINTS
from sieve_fast import attempted_upgrade
from sieve_search import price
from sieve_refit import FRESH


def run(path,out):
    X,day,split,_,Y=read(path,out)
    fit=split=="fit"
    parts,peel,_=features(X,fit,full=False)
    checks=pd.read_csv(out/"adaptive.tsv",sep="\t")
    ledger=[]
    for mode in ("separate","shared"):
        if mode=="shared":
            start=now()
            _,extra=enrich(peel,X.mean(axis=1))
            bank=parts+[normalize(extra.X_features,fit)]
            geometry=now()-start
        for j,(gas,(_,unit)) in enumerate(ENDPOINTS.items()):
            y=Y[:,j]
            dev=np.where((split=="test")|(split=="gap"),np.nan,y)
            tr,sc,cf=[(split==p)&np.isfinite(dev) for p in ("fit","screen","confirm")]
            test=(split=="test")&np.isfinite(y)
            for seed in FRESH:
                base,_=fit_sc(columns(parts,31),tr,dev[tr],day//7,seed)
                if mode=="separate":
                    charge,new=attempted_upgrade(X,parts,peel,tr,sc,cf,dev,day//7,seed,unit,base)
                else:
                    t=now()
                    new,_=fit_sc(columns(bank,63),tr,dev[tr],day//7,seed)
                    u=now()
                    checks_pass=[]
                    for s in (sc,cf):
                        a=rice(dev[s],base[s],unit)[0]+price(31,"macro")
                        b=rice(dev[s],new[s],unit)[0]+price(63,"macro")
                        checks_pass.append(b<a and np.sum((dev[s]-new[s])**2)<np.sum((dev[s]-base[s])**2))
                    use=int(all(checks_pass))
                    stop=now()
                    charge=dict(geometry=geometry,refit=u-t,decision=stop-u,total=geometry+stop-t,admitted=use)
                    geometry=0
                gain=rice(y[test],base[test],unit)[0]-rice(y[test],new[test],unit)[0]-4
                row=checks[(checks.gas==gas)&(checks.seed==seed)].iloc[0]
                assert gain==row.full_gain and charge["admitted"]==row.promoted
                assert charge["geometry"]+charge["refit"]+charge["decision"]==charge["total"]
                ledger.append(dict(mode=mode,gas=gas,seed=seed,**charge,net_before_clock=charge["admitted"]*gain))
        jobs=[r for r in ledger if r["mode"]==mode]
        ns=sum(r["total"] for r in jobs)
        gross=sum(r["net_before_clock"] for r in jobs)
        print(mode,"ms",round(ns/1.e6,3),"gross bits",gross,"break-even bits per second",
              round(1.e9*gross/ns,4),"rejections",sum(1-r["admitted"] for r in jobs))
    save(out/"paid.tsv",ledger)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
