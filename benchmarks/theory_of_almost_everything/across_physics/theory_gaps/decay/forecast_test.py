"""Paired Tier 0 trials. Run from verified/ with frozen director and source files."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from lab_forecast import pieces,synthetic_check,SOURCES
from lab_totals import published
from search import policy,run,synthetic,loss,subset,blocks,TASKS
from san.hasa.forecast import ForecastGatekeeper

def split(z):
    return [subset(z,i) for i in np.split(np.arange(5000),[2000,2750,3500])]


def trial(actor,data):
    orig,_=run(actor,data)
    rec,pr=run(actor,data,gate_type=ForecastGatekeeper)
    keys=("baseline","director","challenger","costs")
    assert all(orig[k]==rec[k] for k in keys)
    b=rec["baseline"]
    y=data[-1]["y"]
    def gain(c):
        return 1-loss(y,pr[c])/loss(y,pr[b])
    return dict(baseline=b,old=orig["choice"],new=rec["choice"],
                old_gain=gain(orig["choice"]),gain=gain(rec["choice"]),
                proposals=rec["gate"])


def replay(actor,grid):
    out={}
    cases=json.loads(Path("../controls.json").read_text())
    rows=[]
    for c in cases:
        data=split(synthetic(c["seed"],c["kind"],5000))
        r=trial(actor,data)
        assert r["old"]==c["choice"]
        rows.append(dict(seed=c["seed"],kind=c["kind"],**r))
    out["original"]=rows
    tt,xx,_=published()
    np.testing.assert_array_equal(tt,grid["time"])
    for key in (0,1,2,3,5,6,7,8):
        np.testing.assert_array_equal(xx[:,key],grid["obs"][:,key])
    np.testing.assert_array_equal(np.isnan(xx),np.isnan(grid["obs"]))
    for tag,x,old in [("published",xx,"../lab_scores.json"),("raw",grid["obs"],"lab_scores.json")]:
        prev=json.loads(Path(old).read_text())["controls"]
        now=synthetic_check(tt,x,actor,gate_type=ForecastGatekeeper)
        rows=[]
        for c,m in zip(prev,now,strict=True):
            assert all(c[k]==m[k] for k in ("seed","kind","baseline","test_gain"))
            rows.append(dict(seed=m["seed"],kind=m["kind"],baseline=m["baseline"],
                             old=c["default"],new=m["default"],gain=m["test_gain"][m["default"]],
                             proposals=m["gate"]))
        out[tag]=rows
    for tag,rows in out.items():
        print(tag,Counter((r["kind"],r["new"]!=r["baseline"],r["gain"]>0) for r in rows),flush=True)
    out["observations"]={name:trial(actor,blocks(name)) for name in TASKS}
    for k,name in enumerate(SOURCES):
        out["observations"][name]=trial(actor,pieces(tt,grid["obs"],k))
    for name,r in out["observations"].items():
        print(name,r["old"],r["new"],r["gain"],flush=True)
    Path("gate_replay.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


def fresh(actor,grid):
    templates=[pieces(grid["time"],grid["obs"],k) for k in range(6)]
    kinds=("iid","persistent","heavy","calendar","linear","product","weak")
    with open("fresh.tsv","w") as f:
        print("kind","seed","baseline","old","new","old_gain","gain","max_bits","reason",sep="\t",file=f)
        for m,kind in enumerate(kinds):
            hits=0
            for j in range(128 if m<4 else 64):
                seed=317000+1000*m+j
                rng=np.random.default_rng(seed+19000)
                if kind=="calendar":
                    data=[dict(x,y=rng.normal(size=len(x["y"]))) for x in templates[j%6]]
                else:
                    z=synthetic(seed,{"linear":2,"product":5}.get(kind,0),5000)
                    if kind=="persistent":
                        def ar(x):
                            return lfilter([.6],[1.,-.8],x,axis=0)
                        z["y"]=ar(z["y"])
                        z["aux"]=ar(z["aux"])
                        z["state"]=ar(z["state"])
                        z["mix"]=(z["aux"][:,0]*z["state"][:,0])[:,None]
                    if kind=="heavy":
                        z["y"]=rng.standard_t(3,size=5000)/np.sqrt(3)
                    if kind=="weak":
                        z["y"]+=.15*z["aux"][:,0]
                    data=split(z)
                r=trial(actor,data)
                hits+=r["new"]!=r["baseline"]
                winner=max(r["proposals"],key=lambda d:d["bits"])
                print(kind,seed,*(r[k] for k in ("baseline","old","new","old_gain","gain")),
                      winner["bits"],"accept" if winner["accepted"] else "|".join(winner["reasons"]),
                      sep="\t",file=f)
            f.flush()
            print(kind,hits,flush=True)


if __name__=="__main__":
    actor=policy()
    assert json.loads(json.dumps(actor.summary_dict()))==json.loads(Path("director.json").read_text())
    grid=np.load("lab_grid.npz")
    replay(actor,grid)
    fresh(actor,grid)
