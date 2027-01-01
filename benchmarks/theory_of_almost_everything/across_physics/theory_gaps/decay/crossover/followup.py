"""Replacements held out at experiment level. See FOLLOWUP.md."""
import json
from pathlib import Path
import numpy as np
from iron import catalog
from transfer import MODES,compare,mse,slope


def main():
    reg,frames=catalog()
    priors={"GALL2":("GALL2","AERC-102180-B"),"SANB":("SANB","AERC-102180-B")}
    pending=[]
    for r in reg.itertuples():
        key=(r.site,r.serial)
        if r.site in priors and key in frames and frames[key].start.min()>frames[priors[r.site]].time.max():
            assert (reg.serial==r.serial).sum()==1
            pending.append(key)
    guard=.05/(3*len(pending))
    results={}
    for key in pending:
        site,serial=key
        z=frames[key]
        record=dict(site=site,rows=len(z),alpha=guard,modes={})
        for mode,(a,b) in MODES.items():
            src={k:slope(frames[v][a].to_numpy(),frames[v][b].to_numpy()) for k,v in priors.items()}
            x=z[a].to_numpy()
            y=z[b].to_numpy()
            own=src[site]
            opposite=src["GALL2" if site=="SANB" else "SANB"]
            means=dict(site=own,other=opposite,pooled=(own+opposite)/2,persistence=0.)
            stats={k:compare(y,w*x,own*x,330001+j) for j,(k,w) in enumerate(means.items()) if k!="site"}
            ok=all(max(s["p_shift"],s["p_sign"])<guard and min(s["halves"])>0 for s in stats.values())
            record["modes"][mode]=dict(slopes=means,actual_slope=slope(x,y),
                    rmse={k:mse(y,w*x)**.5 for k,w in means.items()},comparisons=stats,passed=ok)
            print(site,serial,mode,ok,round(slope(x,y),4),
                  [round(a["rmse_ratio"],5) for a in stats.values()],
                  [round(a["p_sign"],5) for a in stats.values()])
        results[serial]=record
    Path("followup.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
