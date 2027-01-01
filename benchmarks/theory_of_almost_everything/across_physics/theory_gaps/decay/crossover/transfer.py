"""Retrospective station / instrument test with SAN's frozen attribution specialist."""
import json
from pathlib import Path
import numpy as np
from evaluate import compare
from iron import catalog,transfers
from san.hasa.source_detector import decide,designs,rank

# New assignment (0,0), its station's prior (0,1), its detector's prior (1,0).
EDGES=((0,0),(0,1),(1,0))
MODES={"concurrent":("x","y"),"leading":("lead","y"),"corrected":("x","corrected")}


def mse(a,b):
    return float(np.mean((a-b)**2))


def slope(x,y):
    if not np.any(x):
        raise ValueError("Missing temperature contrast")
    return float((x@y)/(x@x))


def transfer(edges,mode,seed,alpha):
    a,b=MODES[mode]
    now,place,device=edges
    assert max(place.time.max(),device.time.max())<now.start.min()
    def fit(frame):
        return slope(frame[a].to_numpy(),frame[b].to_numpy())
    weights={"site":fit(place),"instrument":fit(device),"persistence":0.}
    x,y=now[a].to_numpy(),now[b].to_numpy()
    preds={k:w*x for k,w in weights.items()}
    checks={}
    for k in ("site","instrument"):
        checks[k]={}
        for other,z in preds.items():
            if k==other:
                continue
            s=compare(y,z,preds[k],seed)
            s["pass"]=bool(min(s["halves"])>0 and max(s["p_sign"],s["p_shift"])<alpha)
            checks[k][other]=s
    return dict(prior_slopes=weights,observed_slope=fit(now),
                rmse={k:mse(y,v)**.5 for k,v in preds.items()},checks=checks)


def panels(edges,mode):
    # Reset differenced features at each time boundary. Sort each stage by
    # calendar time before blocking so adjacent dates stay together.
    a,b=MODES[mode]
    parts=[]
    for lo,hi in zip([0,.4,.55,.7],[.4,.55,.7,1.]):
        rows=[]
        for (s,d),frame in zip(EDGES,edges,strict=True):
            l,r=int(len(frame)*lo),int(len(frame)*hi)
            z=frame.iloc[l:r]
            if l:
                z=z[z.start>frame.time.iloc[l-1]]
            if len(z)==0:
                raise ValueError("Empty temporal fold")
            rows.append((z.time.to_numpy(),np.full(len(z),s),np.full(len(z),d),
                         z[a].to_numpy(),z[b].to_numpy()))
        packed=[np.concatenate(v) for v in zip(*rows)]
        order=np.argsort(packed[0],kind="stable")
        parts.append(tuple(v[order] for v in packed[1:]))
    return parts


def evaluate(parts, pair_order=EDGES):
    call,details,coeff=decide(*parts[:3],2)
    assert call!="unidentified"
    s,d,x,y=parts[-1]
    preds={k:mat@coeff[k] for k,mat in designs(parts[-1],2).items()}
    selected=call if call in preds else "common"
    masks=[(s==i)&(d==j) for i,j in pair_order]
    if not all(m.any() for m in masks) or not np.all(np.sum(masks,axis=0)==1):
        raise ValueError('Test rows must match the supplied assignment labels')
    return dict(call=call,detail=details,rows=[len(p[0]) for p in parts],
        coeff={k:v.tolist() for k,v in coeff.items()},
        rmse={k:mse(y,v)**.5 for k,v in preds.items()},
        selected_gain=1-mse(y,preds[selected])/mse(y,preds["common"]),
        selected_gain_by_pair=[1-mse(y[m],preds[selected][m])/mse(y[m],preds["common"][m]) for m in masks])


def main():
    reg,frames=catalog()
    all_keys=list(transfers(reg,frames))
    alpha=.05/(2*len(all_keys))
    out={}
    for j,keys in enumerate(all_keys):
        site=keys[0][0]
        dfs=[frames[k] for k in keys]
        checks={mode:transfer(dfs,mode,201900+j,alpha) for mode in MODES}
        calls={mode:evaluate(panels(dfs,mode)) for mode in MODES}
        winners=[]
        for k in ("site","instrument"):
            if (all(v["pass"] for v in checks["concurrent"]["checks"][k].values()) and
                all(v["rmse_ratio"]<1 for v in checks["leading"]["checks"][k].values())):
                winners.append(k)
        out[site]=dict(keys=keys,rows=[len(f) for f in dfs],
             thermometers=[sorted(set(f.thermo)) for f in dfs],alpha=alpha,transfer=checks,
             hasa=calls,winner=winners or ["unresolved"])
        print(site,out[site]["winner"],flush=True)
        for k,t in checks.items():
            h=calls[k]
            print(k,t["prior_slopes"],t["observed_slope"],t["rmse"],
                  h["call"],h["selected_gain"],flush=True)
    Path("results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
