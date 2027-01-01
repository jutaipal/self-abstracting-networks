"""Decode every archive. Recheck one- and two-program minima without the MIP."""
import csv
from pathlib import Path
from itertools import combinations
import numpy as np
from wire import unpack,applies,constants,program_bytes
from emit import directors,tasks,SEED,SEED_NULL,control
from select_mdl import get_menu,Menu,OUT,IDS
from continuous import write


def observed(t,i,negative):
    if not negative:return t.y
    tr,_,_=t.parts(SEED)
    centre=t.y[tr].mean()
    group=np.arange(len(t.y))//12 if t.kind=="run" else t.group
    signs=np.random.default_rng(SEED_NULL+i).choice([-1,1],size=group.max()+1)
    return centre+signs[group]*(t.y-centre)


def table(name):
    with (OUT/(name+".tsv")).open() as fp:return list(csv.DictReader(fp,delimiter="\t"))


def small_check(menu):
    # Independently compare all active singleton and pair subsets.
    keys=menu.prog
    gains=np.zeros((len(keys),len(menu.rows)),dtype=int)
    for (t,p),c in menu.edges.items():
        gains[keys.index(p),t]=c["gain"]
    def price(ix):
        subset=[keys[j] for j in ix]
        v=gains[list(ix)]
        if len(ix)==2 and np.any((v>0).sum(axis=0)) and np.any(v.max(0)>0):
            if np.count_nonzero(v.max(0))<2:return None
            # Require both selected programs to be used at least once.
            best=v.max(0)
            loss=max(min((best[i]-a for i,a in enumerate(row) if a>0)) for row in v)
            gain=best.sum()-loss
        else:
            gain=v.sum()
        return menu.base+sum(len(program_bytes(p,IDS,menu.wide)) for p in subset)+len(constants(subset))-gain
    return [min((s for ix in combinations(range(len(keys)),k) if (s:=price(ix)) is not None),default=None)
            for k in (1,2)]


def run():
    directors()
    ts=tasks()
    menus=[get_menu(),get_menu(1)]
    frontier={(row["label"],int(row["k"])):int(row["total"]) for row in table("frontier")}
    checks=[]
    pairs=0
    for row in table("summary"):
        label=row["label"]
        e=float(row["e"])
        null=int(row["control"])
        scope=row["scope"]
        payload=(OUT/"packets"/(label+".bin")).read_bytes()
        assert len(payload)==int(row["total"])
        dec=dict(unpack(payload))
        target=[(i,t) for i,t in enumerate(ts) if applies(t.name,scope)]
        assert [t.name for i,t in target]==list(dec)
        for i,t in target:
            y=observed(t,i,null)
            bound=e*t.y[t.parts(SEED)[0]].std()
            worst=np.max(np.abs(dec[t.name]-y))
            assert worst<=bound,(label,t.name,worst,bound)
            checks.append(dict(label=label,name=t.name,n=len(y),bound=bound,worst=worst))
        if (label,1) in frontier:
            m=Menu([r for r in menus[null] if r["e"]==e and applies(r["name"],scope)],scope,row["method"])
            for k,n in enumerate(small_check(m),1):
                assert n==frontier.get((label,k)),(label,k,n)
            pairs+=1
    write(OUT/"verified.tsv",checks)
    print("Decoded",len(table("summary")),"archives,",sum(d["n"] for d in checks),
          "values including controls and repeated encodings.")
    print("One and two program minima checked independently on",pairs,"frontiers.")


if __name__=="__main__":run()
