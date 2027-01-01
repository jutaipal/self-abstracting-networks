"""Piersanti et al., IRON, Figshare 27292554 v1 (CC BY 4.0)."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(os.environ.get("IRON","iron"))
URL="https://ndownloader.figshare.com/articles/27292554/versions/1"
HASHES=json.loads(Path(__file__).with_name("files.json").read_text())


def fetch():
    ROOT.mkdir(exist_ok=True,parents=True)
    if not all((ROOT/name).exists() for name in HASHES):
        archive=ROOT/"figshare.zip"
        if not archive.is_file():
            with urllib.request.urlopen(URL,timeout=150) as src,archive.open("wb") as dst:
                shutil.copyfileobj(src,dst,1024**2)
        with zipfile.ZipFile(archive) as z:
            for name,digest in HASHES.items():
                data=z.read(name)
                if hashlib.sha256(data).hexdigest()!=digest:
                    raise ValueError("Unexpected file "+name)
                if not (ROOT/name).exists():
                    (ROOT/name).write_bytes(data)
    for name,digest in HASHES.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Input verification failed for "+name)


def table(station,kind):
    path=ROOT/f"{kind}_Time_Serie_of_{station}.csv"
    if not path.exists():
        return None
    d=pd.read_csv(path,sep=";",encoding="latin1")
    d.columns=["t","v","alt","device","origin"]
    d.t=pd.to_datetime(d.t,format="%Y-%m-%d %H:%M:%S.%f")
    # Keep exact time order, remove duplicate exports and ambiguous hours.
    priority=d.origin.map({"tool":0,"mirad":1,"website":2})
    assert priority.notna().all()
    keep=priority==priority.groupby(d.t).transform("min")
    z=d.loc[keep].drop_duplicates()
    return z.loc[~z.t.duplicated(keep=False)].sort_values("t").reset_index(drop=True)


def differences(d):
    t=d.t.to_numpy("datetime64[s]").astype(np.int64)
    seconds=np.diff(t)
    if len(t)<3 or np.median(seconds)>86400:
        return None
    dt=int(np.median(seconds))
    prev=pd.Index(t).get_indexer(t-86400,method="nearest",tolerance=600)
    j=np.flatnonzero(prev>=1)
    i=prev[j]
    # The previous-reading sensitivity check must use the same regular hours.
    ok=(abs(t[j]-t[j-1]-dt)<=600)&(abs(t[i]-t[i-1]-dt)<=600)
    thermometer=d.thermo.to_numpy()
    tt=d.temp.to_numpy(float)
    raw,alt=d.v.to_numpy(float),d.alt.to_numpy(float)
    ok &= (raw[i]>=0)&(raw[j]>=0)&(alt[i]>=0)&(alt[j]>=0)
    for h in [i,j,i-1,j-1]:
        ok &= (thermometer[h]==thermometer[j]) & np.isfinite(tt[h])
    i,j=i[ok],j[ok]
    return pd.DataFrame(dict(time=t[j],start=t[i-1],x=tt[j]-tt[i],lead=tt[j-1]-tt[i-1],
               y=np.log1p(raw[j])-np.log1p(raw[i]),corrected=np.log1p(alt[j])-np.log1p(alt[i]),
               step=dt,thermo=thermometer[j]))


def catalog():
    fetch()
    reg=pd.read_csv(ROOT/"Instruments_installation_details.csv",sep=";").apply(lambda a:a.str.strip())
    reg=reg[reg.iloc[:,2]=="radon sensor"]
    frames,rows={},[]
    for name in sorted(HASHES):
        if not name.startswith("Radon_"):
            continue
        station=name.split("_")[-1][:-4]
        r=table(station,"Radon")
        m=table(station,"Meteo")
        if m is not None:
            m=m[["t","v","device"]].rename(columns={"v":"temp","device":"thermo"})
            r=pd.merge_asof(r,m,on="t",direction="backward",tolerance=pd.Timedelta(minutes=75))
        for serial,d in r.groupby("device"):
            meta=reg[(reg.Station==station)&(reg.Instrument==serial)]
            start,end=d.t.min(),d.t.max()
            valid=any(pd.to_datetime(v.From,format="%d/%m/%y")<=start and
                      end<pd.to_datetime(v.To,format="%d/%m/%y")+pd.Timedelta(days=1)
                      for v in meta.itertuples())
            a=None if m is None else differences(d)
            n=0 if a is None else len(a)
            rows.append(dict(site=station,serial=serial,start=start,end=end,cleaned=len(d),
                             matched=0 if m is None else int(d.temp.notna().sum()),diffs=n,
                             registry=valid))
            if valid and n>=120 and np.std(a.x)>0:
                frames[station,serial]=a
    return pd.DataFrame(rows).sort_values("start"),frames


def transfers(reg,frames):
    for r in reg.itertuples():
        k=(r.site,r.serial)
        prior=reg[reg.end<r.start].sort_values("end",ascending=False)
        candidates=[(v.site,v.serial) for v in prior.itertuples() if (v.site,v.serial) in frames]
        site=next((a for a in candidates if a[0]==r.site),None)
        det=next((a for a in candidates if a[1]==r.serial),None)
        if k in frames and site and det:
            assert site[1]!=r.serial and det[0]!=r.site
            yield (k,site,det)


if __name__=="__main__":
    reg,frames=catalog()
    reg.to_csv("assignments.tsv",sep="\t",index=False)
    print(len(reg),len(frames),reg.registry.sum())
    print(reg[~reg.registry].to_string(index=False))
    for k in transfers(reg,frames):
        print(k,[len(frames[a]) for a in k])
    print(reg[reg.site.isin(["TRAQ","CMPL","MSDA","FRME","GALL2","ISCA","ECO","PTRL"])].to_string(index=False))
