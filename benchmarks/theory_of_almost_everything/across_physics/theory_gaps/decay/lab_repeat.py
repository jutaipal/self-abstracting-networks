"""Frozen C14 and Ra226 forecast and synchronization checks on a later calendar."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lab_data import fetch, SOURCES
from lab_forecast import panel,pieces
from lab_sync import calendar,correlation,center
from search import predict,loss
from evaluate import compare


def later():
    files=fetch()
    dates=pd.date_range("2016-01-01","2016-12-13",inclusive="left",freq="h")
    data=[]
    for k,cols in [(2,[2]),(5,[6]),(6,[2,3,4])]:
        df=pd.read_csv(files[k],usecols=[0,1]+cols,skiprows=6 if k==6 else 0)
        t=pd.to_datetime(df.iloc[:,0]+" "+df.iloc[:,1],format="%m/%d/%Y %H:%M:%S")
        assert t.is_unique and t.is_monotonic_increasing
        x=df.iloc[:,2:].set_index(t).reindex(dates,method="ffill",tolerance="40min")
        data.append(x.to_numpy(float))
    return dates.to_numpy('datetime64[s]').astype('int64'),np.column_stack(data)


def paired(t,values,source):
    # The common panel builder uses six slots. Non-participating columns are
    # inert and all corresponding features are dropped before fitting.
    z=np.ones((len(t),9))
    z[:,[2,5,6,7,8]]=values
    out=panel(t,z,source)
    other=[j for j in range(6) if j!=source].index(5 if source==2 else 2)
    out["state"]=out["state"][:,3*other:3*other+3]
    out["mix"]=out["mix"][:,:4]
    return out


def tests(tr,ts,temp=True):
    def items(x):
        return x if temp else {**x,"aux":x["aux"][:,4:]}
    return predict(items(tr),[items(ts)])[0]


def sync_checks(t,x,y):
    ids,groups=calendar(t)
    a,b=center(x[ids]),center(y[ids])
    res=correlation(a,b,groups,56781)
    diff=correlation(center(np.diff(a,axis=1)),center(np.diff(b,axis=1)),groups,56781)
    controls=[]
    for seed in range(92600,92632):
        rng=np.random.default_rng(seed)
        u=center(rng.normal(size=a.shape))
        v=center(rng.normal(size=a.shape))
        controls.append([seed,correlation(u,v,groups,seed+100)["p"],
                         correlation(u,v+.25*u,groups,seed+100)["p"]])
    return dict(n_days=len(ids),blocks=[len(g) for g in groups],
                within_day=res,change=diff,controls=controls)


def main():
    trtime=pd.date_range("2015-05-05","2015-12-24",inclusive="left",freq="h")
    trtime=trtime.to_numpy("datetime64[s]").astype("int64")
    n=int(.4*len(trtime))
    # Only use the original training region and the two sources plus sensors.
    time,obs=later()
    grid=np.load("lab_grid.npz")
    np.testing.assert_array_equal(trtime,grid["time"])
    trval=grid["obs"][:n,[2,5,6,7,8]]
    col={}
    for source in (2,5):
        name=SOURCES[source]
        tr=paired(trtime[:n],trval,source)
        ts=paired(time,obs,source)
        old=pieces(trtime,grid["obs"],source)[0]
        for key in ("origin","hist","clock","y","aux"):
            np.testing.assert_array_equal(tr[key],old[key])
        assert tr["origin"][-1]<ts["origin"][0]
        pred=tests(tr,ts)
        if source==2:
            col["origin"]=ts["origin"]
            col["C14_no_temp"]=tests(tr,ts,False)["aux"]
        else:
            np.testing.assert_array_equal(col["origin"],ts["origin"])
        col[name+"_y"]=ts["y"]
        for model in ("history","clock","aux","both"):
            col[name+"_"+model]=pred[model]
    results={"rows":len(col["origin"]),"tests":{}}
    for j,(label,target,a,b) in enumerate([("environment","C14","aux","clock"),
                                           ("temperature","C14","aux","no_temp"),
                                           ("earlier_C14","Ra226","both","aux")]):
        y=col[target+"_y"]
        p=col[target+"_"+a]
        ref=col[target+"_"+b]
        stats=compare(y,ref,p,99040+j)
        ok=min(stats["halves"])>0 and max(stats["p_sign"],stats["p_shift"])<.05/4
        results["tests"][label]=dict(accepted=ok,base_rmse=loss(y,ref)**.5,
              rmse=loss(y,p)**.5,base_mae=float(abs(y-ref).mean()),mae=float(abs(y-p).mean()),**stats)
    out=sync_checks(col["origin"],col["C14_y"]-col["C14_aux"],col["Ra226_y"]-col["Ra226_aux"])
    results["sync"]=out
    np.savetxt("repeat_predictions.tsv",np.column_stack(list(col.values())),fmt="%.10g",
               header="\t".join(col),delimiter="\t",comments="")
    Path("repeat_scores.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")
    print(results["rows"],results["tests"])
    print({k:v for k,v in out.items() if k!="controls"})
    print("controls passing",np.sum(np.array(out["controls"])[:,1:]<.05/4,axis=0))


if __name__=="__main__":
    main()
