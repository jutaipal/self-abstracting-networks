"""Exploratory robustness only. The final tail has already been scored."""
import json
from pathlib import Path
import numpy as np
from panels import blocks
from search import predict,loss
from evaluate import compare


def main():
    out = {}
    for name in ("room10","room60"):
        train,sc,cf,test = blocks(name)
        pred = predict(train,[test],True)[0]
        times = test["origin"]
        # Non-overlapping target intervals, even at the longest allowed horizon.
        separation = (630 if name=="room10" else 3780)
        idx=[]
        for i,t in enumerate(times):
            if not idx or t>=times[idx[-1]]+separation:
                idx.append(i)
        y=test["y"][idx]
        fan=pred["state"][idx]
        ref=pred["clock"][idx]
        check = compare(y,ref,fan,80123)
        check.update(n=len(y),rmse_clock=loss(y,ref)**.5,rmse_fan=loss(y,fan)**.5)
        # Restrict the fan channel to status already recorded six samples earlier.
        def lag_only(record):
            cut=dict(record)
            cut["state"]=cut["state"][:,4:]
            return cut
        alt=predict(lag_only(train),[lag_only(test)])[0]
        check["lagged_fan_rmse"]=loss(y,alt["state"][idx])**.5
        check["future_fan_diagnostic_excluded"]=True
        out[name]=check
        print(name, len(y),check["rmse_clock"],check["rmse_fan"],check["halves"],
              check["lagged_fan_rmse"],check["p_sign"],check["p_shift"])
    for name in ("pitch","balloon"):
        tr,sc,cf,ts = blocks(name)
        # Local-history centering is causal. The measure uses the previous pulse
        # and never the pulse whose waiting interval is being predicted.
        y=ts["y"]
        x=ts["aux"][:,0]
        drift=ts["simple"]
        z=y-drift
        out[name]=dict(pulse_loggap_corr=float(np.corrcoef(x,y)[0,1]),
            pulse_centered_corr=float(np.corrcoef(x,z)[0,1]),
            causal64_rmse=loss(y,drift)**.5,
            fixed_rmse=loss(y,tr["y"].mean())**.5,
            mean_gap_seconds=[float(np.exp(b["y"]).mean()) for b in (tr,sc,cf,ts)])
        print(name,out[name])
    Path("sensitivity.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
