"""Goddard 2020, Mendeley Data v1, CC BY 4.0. https://doi.org/10.17632/tfcc3jk869.1"""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LAB","lab"))
URL = "https://data.mendeley.com/public-api/zip/tfcc3jk869/download/1"
SOURCES = ("Sr90","Tl204","C14","Co60","Mn54","Ra226")
ENV = ("temperature","humidity","pressure")
PREFIX = ("GM_Sr","GM_Tl","Triatheler","NaI_Co","NaI_Mn","Perals","envirodata")


def fetch():
    ROOT.mkdir(parents=True,exist_ok=True)
    hashes = json.loads(Path("lab_hashes.json").read_text())
    archive = ROOT/"archive.zip"
    if not all((ROOT/k).exists() for k in hashes):
        if not archive.exists():
            with urllib.request.urlopen(URL,timeout=150) as src, archive.open("wb") as f:
                shutil.copyfileobj(src,f,1024**2)
        with zipfile.ZipFile(archive) as z:
            for name in hashes:
                dest = ROOT/name
                if not dest.exists():
                    with z.open("Multi year radiation measurement data/"+name) as src, dest.open("wb") as f:
                        shutil.copyfileobj(src,f,1024**2)
    for name,digest in hashes.items():
        with (ROOT/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError("SHA-256 mismatch for "+name)
    return [ROOT/next(k for k in hashes if k.startswith(x)) for x in PREFIX]


def channel_sums(path,indices):
    """Parse only the selected acquisitions. A bad eligible cell is fatal."""
    indices=np.asarray(indices,dtype=np.int64)
    if len(indices)==0 or indices[0]<0 or np.any(np.diff(indices)<=0):
        raise ValueError("Expected increasing, unique acquisition indices")
    totals=np.empty(len(indices),dtype=np.int64)
    seen=0
    with path.open("rb") as f:
        next(f)
        for i,line in enumerate(f):
            if i!=indices[seen]:
                continue
            cells=line.rstrip(b"\r\n").split(b",",9)
            if len(cells)!=10 or cells[8]!=b"2048" or cells[9].count(b",")!=2047:
                raise ValueError(f"Bad channel count at {path.name} line {i+2}")
            try:
                values=np.asarray(cells[9].split(b","),dtype=np.float64)
            except ValueError as e:
                raise ValueError(f"Invalid spectral cell at {path.name} line {i+2}") from e
            if not (np.isfinite(values).all() and values.min()>=0 and
                    values.max()<2**40 and (values==np.floor(values)).all()):
                raise ValueError(f"Invalid count at {path.name} line {i+2}")
            totals[seen]=values.sum(dtype=np.int64)
            seen+=1
            if seen==len(indices):
                return totals
    raise ValueError(f"Truncated spectrum file {path.name}")


def build():
    dates = pd.date_range("2015-05-05","2015-12-24",inclusive="left",freq="h")
    grid = dates.to_numpy('datetime64[s]').astype('int64')
    cols,meta = [],{}
    for k,path in enumerate(fetch()):
        n = [3,3,3,9,9,8,5][k]
        r = pd.read_csv(path,skiprows=6 if k==6 else 0,usecols=range(n),dtype=str)
        t = pd.to_datetime(r.iloc[:,0]+" "+r.iloc[:,1],format="%m/%d/%Y %H:%M:%S")
        t = t.to_numpy('datetime64[s]').astype('int64')
        assert np.all(np.diff(t)>0)
        j = np.searchsorted(t,grid,side="right")-1
        assert j.min()>=0
        age = grid-t[j]
        good = age<=2400
        assert np.all(age>=0)
        info = dict(rows=len(t),missing=int(sum(~good)),max_age_seconds=int(age[good].max()))
        if k in (3,4):
            use=j[good]
            assert np.all(r.iloc[use,2].to_numpy(float)==1800)
            assert np.all(r.iloc[use,3].to_numpy(float)<=2100)
            total=channel_sums(path,use)
            rounded=r.iloc[use,7].to_numpy(float)
            z=np.ones((len(grid),1),dtype=float)
            z[good,0]=total
            info.update(spectra=len(use),channels=2048,
                        changed_vs_published=int(np.count_nonzero(total!=rounded)),
                        max_absolute_difference=float(abs(total-rounded).max()))
        elif k==5:
            assert np.all(r.iloc[j,2].to_numpy(float)==1800)
            z=r.iloc[j,[6]].to_numpy(float)
        elif k==6:
            z=r.iloc[j,2:5].to_numpy(float)
        else:
            z=r.iloc[j,[2]].to_numpy(float)
        assert np.isfinite(z).all()
        if k<6:
            assert z.min()>0
        z[~good]=np.nan
        cols.append(z)
        meta[path.name]=info
        print(path.name,info,flush=True)
    print("Grid",len(grid))
    np.savez("lab_grid.npz",time=grid,obs=np.column_stack(cols))
    Path("lab_metadata.json").write_text(json.dumps(meta,indent=1)+"\n")


if __name__=="__main__":
    build()
