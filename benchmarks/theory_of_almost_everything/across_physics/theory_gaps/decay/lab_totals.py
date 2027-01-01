"""Independent comparison with published totals, including the rounded NaI integrals."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lab_data import fetch


def published():
    ticks=pd.date_range("2015-05-05 00:00:00","2015-12-23 23:00:00",freq="h")
    values=[]
    audit={}
    for i,path in enumerate(fetch()):
        pos=([2],[2],[2],[7],[7],[6],[2,3,4])[i]
        f=pd.read_csv(path,skiprows=6 if i==6 else 0,usecols=[0,1]+pos)
        stamp=pd.to_datetime(f.iloc[:,0]+" "+f.iloc[:,1],format="%m/%d/%Y %H:%M:%S")
        assert stamp.is_monotonic_increasing and stamp.is_unique
        tab=f.iloc[:,2:].set_index(stamp).reindex(ticks,method="ffill",tolerance="40min")
        audit[path.name]=dict(rows=len(f),missing=int(tab.isna().any(axis=1).sum()))
        values.append(tab.to_numpy(dtype=float))
    time=ticks.to_numpy("datetime64[s]").astype("int64")
    return time,np.column_stack(values),audit


if __name__=="__main__":
    t,x,r=published()
    np.savez("lab_grid.npz",time=t,obs=x)
    print(r)
    Path("lab_totals_meta.json").write_text(json.dumps(r,indent=1)+"\n")
