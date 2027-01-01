"""Independent input check, real pairing ambiguity and seeded replay."""
import csv
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from crossing_test import generate
from forecast_test import trial,split
from lab_data import fetch,SOURCES
from lab_forecast import pieces
from search import policy,synthetic
from san.hasa.source_detector import decide,designs,rank


def check_spectra(t,x):
    # Independently select by timestamp and sum integer-valued channels with
    # the CSV parser. Check every eligible measured spectrum.
    clocks=pd.to_datetime(t,unit="s")
    out={}
    for k,path in enumerate(fetch()):
        if k not in (3,4):
            continue
        meta=pd.read_csv(path,usecols=[0,1])
        stamp=pd.to_datetime(meta.iloc[:,0]+" "+meta.iloc[:,1],format="%m/%d/%Y %H:%M:%S")
        idx=pd.DatetimeIndex(stamp).get_indexer(clocks,method="pad",tolerance="40min")
        selected={int(line):j for j,line in enumerate(idx) if line>=0}
        assert len(selected)==sum(idx>=0)
        np.testing.assert_array_equal(np.isnan(x[:,k]),idx<0)
        seen=0
        with path.open(newline="") as f:
            next(f)
            for line,buf in enumerate(f):
                if line in selected:
                    fields=next(csv.reader([buf]))
                    assert len(fields)==2057
                    total=np.asarray(fields[9:],dtype=np.int64).sum()
                    assert total==x[selected[line],k]
                    seen+=1
        assert seen==len(selected)
        out[SOURCES[k]]=seen
    return out


def real_pairings(t,x):
    sets=[pieces(t,x,k) for k in range(len(SOURCES))]
    def aligned(j):
        # One source per counter throughout. Use the environmental deviation
        # already available at forecast time, with the first difference in T.
        z=sets[0][j]["aux"][:,1]
        y=np.column_stack([u[j]["y"] for u in sets]).ravel()
        s=np.tile(np.arange(len(SOURCES)),len(z))
        return s,s.copy(),np.repeat(z,len(SOURCES)),y
    tr,sc,cf,ts=[aligned(j) for j in range(4)]
    n=len(SOURCES)
    verdict=decide(tr,sc,cf,n)[0]
    assert verdict=="unidentified"
    fit,test=designs(tr,n),designs(ts,n)
    p={}
    for family in ("source","detector"):
        coef=np.linalg.lstsq(fit[family],tr[-1],rcond=None)[0]
        p[family]=test[family]@coef
    np.testing.assert_array_equal(p["source"],p["detector"])
    return dict(rank=rank(tr[0],tr[1],n),required=2*n-1,call=verdict,
                test_rows=len(ts[-1]),max_gap=float(abs(p["source"]-p["detector"]).max()))


def replay(g):
    actor=policy()
    for seed,kind in [(321000,2),(322000,5),(317000,0)]:
        row=pd.read_csv("fresh.tsv",sep="\t").set_index("seed").loc[seed]
        zz=split(synthetic(seed,kind,5000))
        a=trial(actor,zz)
        assert row["new"]==a["new"] and abs(row.gain-a["gain"])<1e-12
        zz[-1]["y"]=-zz[-1]["y"]*10.
        b=trial(actor,zz)
        assert a["proposals"]==b["proposals"] and a["new"]==b["new"]
    temp=np.diff(g["obs"][:,6])
    v=(temp-temp[:1500].mean())/temp[:1500].std()
    tsv=pd.read_csv("crossings.tsv",sep="\t")
    for row in tsv[tsv.seed==409700].itertuples():
        data,_=generate(row.seed,row.truth,row.amplitude,v,1)
        call,detail,coef=decide(*data[:3],6)
        assert call==row.forecast
        assert abs(detail["source"][1]-row.source_bits)<1e-9
        assert abs(detail["detector"][1]-row.detector_bits)<1e-9
    return dict(fresh_replayed=3,holdout_perturbations=3,crossings_replayed=7)


if __name__=="__main__":
    g=np.load("lab_grid.npz")
    counts=check_spectra(g["time"],g["obs"])
    print(counts,flush=True)
    fixed=real_pairings(g["time"],g["obs"])
    print(fixed,flush=True)
    seeds=replay(g)
    print(seeds)
    Path("audit.json").write_text(json.dumps(dict(spectra=counts,fixed=fixed,seeds=seeds),indent=1)+"\n")
