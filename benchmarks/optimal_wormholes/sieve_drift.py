"""Post hoc calibration diagnostic, with no new fitted data from the test interval."""
from pathlib import Path
import sys
import numpy as np
from check_entry import save
from sieve_wave import read,normalize,fit_sc,baselines,ENDPOINTS,SEEDS


def run(path,out):
    data,day,part,dates,Y=read(path,out)
    x=data.mean(axis=1)
    summary,rows,preds=[],[],[]
    for j,(name,(nom,_)) in enumerate(ENDPOINTS.items()):
        y=Y[:,j]
        fit,screen,cal,test=[(part==s)&np.isfinite(y) for s in ("fit","screen","confirm","test")]
        more=fit|screen|cal
        assert day[test].min()>day[more].max()+7
        for s,k in zip(("fit","screen","confirm","test"),(fit,screen,cal,test)):
            summary.append(dict(gas=name,split=s,n=int(k.sum()),first=dates[k][0],last=dates[k][-1],
                   reference=float(y[k].mean()),std=float(y[k].std()),q90=float(np.quantile(y[k],.9)),
                   nominal=float(data[k,:,nom].mean())))
        for seed in SEEDS:
            def model(idx,bank):
                return fit_sc(normalize(x,bank),idx,y[idx],day//7,seed)[0]
            a=model(fit,part=="fit")
            b=model(more,np.isin(part,["fit","screen","confirm"]))
            c=model(cal,part=="confirm")
            r=baselines(data,[normalize(x,more)],more,y[more],nom,seed)["ridge"]
            plans=dict(initial=a,offset_only=a+np.mean(y[cal]-a[cal]),expanded_SC=b,
                       recent_SC=c,expanded_ridge=r,recent_constant=np.full(len(a),y[cal].mean()))
            for plan,p in plans.items():
                delta=p[test]-y[test]
                rows.append(dict(gas=name,seed=seed,method=plan,n=len(delta),
                      rmse=float(np.sqrt(np.mean(delta**2))),bias=float(delta.mean()),
                      large=int((np.abs(delta)>np.std(y[fit])).sum())))
            preds.extend(dict(gas=name,seed=seed,day=dates[i],**{k:v[i] for k,v in plans.items()})
                         for i in np.flatnonzero(test))
    save(out/"periods.tsv",summary)
    save(out/"recalibration.tsv",rows)
    save(out/"recalibrated_predictions.tsv",preds)
    print("RMSE over seeds on same dates. Later readings for calibration are additional supervision.")
    for gas in ENDPOINTS:
        for method in plans:
            a=[r["rmse"] for r in rows if r["gas"]==gas and r["method"]==method]
            print(gas,method,*(round(k,4) for k in a))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
