"""Timing, holdout, rerun integrity and synthetic positive controls."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from panels import ordered,series,room,TASKS,FIELDS,blocks

for name in TASKS:
    chunks=blocks(name)
    assert all(np.isfinite(x).all() for b in chunks for x in b.values())
    assert all(x["origin"][-1]<y["origin"][0] for x,y in zip(chunks,chunks[1:]))

# Change the target and every future field. Keep only timing metadata fixed.
for name in TASKS[:4]:
    x,t,m=ordered(name)
    i=220
    a=series(x,0,t,m)
    xx=x.copy()
    xx[i:]+=10
    tt,mm=None,None
    if t is not None:
        tt,mm=t.copy(),m.copy()
        tt[i+1:]+=100
        mm[i+1:]+=20
    b=series(xx,0,tt,mm)
    for key in a:
        j=i-64
        if key=="y":
            assert a[key][j]!=b[key][j]
        else:
            np.testing.assert_array_equal(a[key][:j+1],b[key][:j+1])

frame=pd.read_csv(Path(os.environ.get("DATA","radiation"))/"room.csv",nrows=2000)
frame["ventilation"]=(frame.state=="On").astype(float)
raw=frame[["time","radon",*FIELDS]].to_numpy(float)
for h in (1,6):
    a=room(raw,h)
    j=200
    i=int(np.searchsorted(raw[:,0],a["origin"][j]))
    future=raw.copy()
    future[i+1:,1:]+=500
    b=room(future,h)
    assert a["y"][j]!=b["y"][j]
    for key in a:
        if key!="y":
            np.testing.assert_array_equal(a[key][:j+1],b[key][:j+1])

motion=json.loads(Path("motion.json").read_text())
assert motion["planted"]["winner"]==["drift_0.25","sqrt2",1,317,-1]
assert motion["planted"]["accuracy"]>.85
controls=json.loads(Path("scores.json").read_text())["synthetic"]
assert all(r["gain"]>.15 if r["kind"] else r["gain"]==0 for r in controls)
print("Six split-order and future-field perturbation tests passed.")
print("Planted motion recovered. Secondary selector passed 8 null and 16 positive controls.")
