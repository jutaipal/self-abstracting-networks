"""Matched hourly windows, a shared clock and a two-tick embargo."""
import itertools
import json
from pathlib import Path
import numpy as np
from lab_data import SOURCES, ENV
from panels import periodic, subset
from search import policy, run, loss, predict
from evaluate import compare, audit

def panel(time,obs,k,lag=2):
    # Tick i vs i-lag and earlier only. Rows are never squeezed before lagging.
    assert np.all(np.diff(time)==3600) and lag>=2
    n=len(obs)
    start=lag+23
    i=np.arange(start,n)
    finite=np.isfinite(obs).all(axis=1)
    ok=np.lib.stride_tricks.sliding_window_view(finite,start+1).all(axis=1)
    i=i[ok]
    past=i[:,None]-lag-np.arange(24)
    z=1e6*np.log(obs[:,:len(SOURCES)])
    center=z[past].mean(axis=1)
    y=z[i,k]-center[:,k]
    u=z[past]-center[:,None,:]
    banks=np.stack([u[:,0],u[:,1],u[:,2],u[:,:4].mean(axis=1),u[:,:12].mean(axis=1),
                    u[:,11],u[:,22],u[:,23]],axis=2)
    hist=banks[:,k,:]
    local=np.column_stack([hist[:,:3]**2,hist[:,0]*hist[:,1]])
    env=obs[past,len(SOURCES):]
    aux=np.stack([env[:,0],env[:,0]-env[:,1],env[:,0]-env[:,5],
                  env[:,0]-env[:,23]],axis=2).reshape(len(y),-1)
    others=np.delete(banks,k,axis=1)
    state=others[:,:,[0,3,4]].reshape(len(y),-1)
    mix=np.column_stack([hist[:,0,None]*aux[:,::4],others[:,:,0]*hist[:,0,None]])
    return dict(y=y,hist=hist,local=local,clock=periodic(time[i],(86400,43200,604800)),
                aux=aux,state=state,mix=mix,simple=np.zeros(len(y)),origin=time[i])


def pieces(time,obs,k,lag=2):
    cuts=[int(len(time)*f) for f in (0,.4,.55,.7,1)]
    return [panel(time[a:b],obs[a:b],k,lag) for a,b in zip(cuts,cuts[1:])]


def omit(x,group,j,width):
    return {**x,group:np.delete(x[group],np.arange(j*width,(j+1)*width),axis=1)}


def score(time,obs,k,director,lag=2):
    data=pieces(time,obs,k,lag)
    tr,_,_,test=data
    rec,p=run(director,data)
    y=test["y"]
    checks={"environment":("aux","clock"),"other_after_env":("both","aux"),
            "other":("state","clock"),"joint":("both","clock"),
            "audit":(audit(rec),rec["baseline"])}
    seed=90200+k
    rec["tests"]={key:compare(y,p[b],p[a],seed) for key,(a,b) in checks.items()}
    rec["rmse"]={key:float(loss(y,v)**.5) for key,v in p.items()}
    rec["leave_one_out"]={}
    for group,names,width in [("aux",ENV,4),("state",[s for s in SOURCES if s!=SOURCES[k]],3)]:
        for j,name in enumerate(names):
            a=omit(tr,group,j,width)
            b=omit(test,group,j,width)
            out=predict(a,[b])[0]["both"]
            rec["leave_one_out"][name]=float(loss(y,out)**.5)
    return rec,dict(origin=test["origin"],y=y,**p)


def synthetic_check(t,obs,director,**gate_options):
    # Keep timing, missingness, and real predictor autocorrelations. Plant
    # dependence in the response only. Each label is independent under the null.
    results=[]
    for j,kind in itertools.product(range(8),("null","sensor","peer")):
        seed=34011+j
        rng=np.random.default_rng(seed)
        data=pieces(t,obs,j%len(SOURCES))
        field="state" if kind=="peer" else "aux"
        x=data[0][field][:,1 if field=="aux" else 0]
        for a in data:
            v=a[field][:,1 if field=="aux" else 0]
            signal=(v-x.mean())/x.std()
            a["y"]=rng.normal(size=len(v))+(.0 if kind=="null" else .55)*signal
        rec,p=run(director,data,**gate_options)
        y=data[-1]["y"]
        vals={name:1-loss(y,p[name])/loss(y,p[rec["baseline"]]) for name in p}
        results.append(dict(seed=seed,kind=kind,default=rec["choice"],audit=audit(rec),
                            baseline=rec["baseline"],test_gain=vals,gate=rec["gate"]))
    return results


def leakage(t,obs):
    for k in range(len(SOURCES)):
        ref=pieces(t,obs,k)
        for a,b in zip(ref,ref[1:]):
            assert b["origin"][0]-a["origin"][-1]>25*3600
        # Vary all channels in the gap and at/after a test target.
        n=len(ref[-1]["y"])//2
        tick=ref[-1]["origin"][n]
        other=obs.copy()
        other[t>=tick-3600]*=1.2
        check=pieces(t,other,k)[-1]
        for key in check:
            if key!="y":
                np.testing.assert_array_equal(ref[-1][key][:n+1],check[key][:n+1])
        assert ref[-1]["y"][n]!=check["y"][n]


def main():
    z=np.load("lab_grid.npz")
    t,obs=z['time'],z['obs']
    leakage(t,obs)
    actor=policy()
    assert json.loads(json.dumps(actor.summary_dict()))==json.loads(Path("director.json").read_text())
    out={}
    rows={}
    for k,name in enumerate(SOURCES):
        rec,p=score(t,obs,k,actor)
        out[name]=rec
        print(name,rec["rows"],rec["director"],rec["choice"],rec["rmse"])
        for key in ("environment","other_after_env"):
            h=rec["tests"][key]
            print(key,h["rmse_ratio"],h["p_sign"],h["p_shift"],h["halves"])
        if k:
            np.testing.assert_array_equal(rows["origin"],p["origin"])
        else:
            rows["origin"]=p["origin"]
        for col,v in p.items():
            if col!="origin":
                rows[name+"_"+col]=v
    out["controls"]=synthetic_check(t,obs,actor)
    for kind in ("null","sensor","peer"):
        rr=[r for r in out["controls"] if r["kind"]==kind]
        print(kind,[(r["default"],r["audit"],round(r["test_gain"][r["audit"]],4)) for r in rr])
    Path("lab_scores.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    # Portable forecast table, one shared time column and all candidate scores.
    np.savetxt("lab_predictions.tsv",np.column_stack(list(rows.values())),fmt="%.10g",
               header="\t".join(rows),delimiter="\t",comments="")


if __name__=="__main__":
    main()
