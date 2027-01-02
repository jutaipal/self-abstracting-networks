"""New UCI daily forecasts. Only complete calendar days are eligible."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from load_blocks import Job

DATA={
 'Seoul':('560','Date','Rented Bike Count','139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4'),
 'Metro':('492','date_time','traffic_volume','b99aeabcbd6cc86f642da3a79d90883425798f58abd3b3302da2fa19dda73768'),
 'Home':('374','date','Appliances','2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a'),
 'Tetouan':('849','DateTime','Zone 1 Power Consumption','3c4bf684161180937043a9fb65701a83d44b740b0d42f0492b6e7aec57ddbbfe')}
CASES=[(17011,0),(18013,0),(19001,0),(17011,13)]

def series(folder,name):
    num,time,target,expected=DATA[name]
    path=folder/(num+'.zip')
    assert sha256(path.read_bytes()).hexdigest()==expected
    with ZipFile(path) as z:
        assert len(z.namelist())==1
        f=pd.read_csv(z.open(z.namelist()[0]),encoding='latin1',
                      compression='gzip' if name=='Metro' else None)
    stamp=pd.to_datetime(f[time],dayfirst=name=='Seoul')
    if name=='Seoul':stamp+=pd.to_timedelta(f.Hour,unit='h')
    assert not stamp.isna().any() and not f[target].isna().any()
    groups=f.groupby(stamp)[target]
    assert groups.nunique().max()==1
    per_hour=6 if name in ('Tetouan','Home') else 1
    first=stamp.min().normalize()
    last=stamp.max().normalize()
    full=pd.date_range(first,last+pd.Timedelta(days=1),inclusive='left',freq=f'{60//per_hour}min')
    observed=groups.mean()
    assert observed.index.isin(full).all()
    v=observed.reindex(full).to_numpy(float).reshape(-1,24,per_hour)
    eligible=np.isfinite(v).all((1,2))
    nd=len(eligible)
    day=np.arange(nd)
    part=np.full(nd,-1)
    part[day<nd//2]=0
    part[(day>=nd//2+7)&(day<3*nd//4)]=1
    part[day>=3*nd//4+7]=2
    part[~eligible]=-1
    middle=np.flatnonzero(part==1)
    part[middle[:len(middle)%8]]=-1
    ok=part>=0
    v=v[ok].mean(axis=2)
    part=part[ok]
    day=day[ok]
    assert min(np.bincount(part))>=16 and sum(part==1)%8==0
    assert day[part==0].max()+7<day[part==1].min()
    assert day[part==1].max()+7<day[part==2].min()
    x=v[:,:16].reshape(-1,8,2).mean(2)
    y=v[:,16:].mean(1)
    assert not np.shares_memory(x,y)
    mu,sd=y[part==0].mean(),y[part==0].std()
    assert sd>0
    return first,day,part,x,(y-mu)/sd,float(mu),float(sd)

def jobs(folder,manifest,training):
    for name in DATA:
        first,day,part,x,y,mu,sd=series(folder,name)
        for p in range(3):
            d=day[part==p]
            stamp=lambda i:(first+pd.Timedelta(days=int(i))).strftime('%Y-%m-%d')
            manifest.append(dict(source=name,part=p,first=stamp(d.min()),last=stamp(d.max()),
                    n=len(d),days=sha256(d.astype('<i8').tobytes()).hexdigest(),fit_mean=mu,fit_sd=sd))
        take=part<2 if training else part>=0
        for seed,roll in CASES:
            yy=y[take].copy()
            if roll:
                for p in np.unique(part[take]):
                    ind=part[take]==p
                    yy[ind]=np.roll(yy[ind],roll)
            yield Job(name,'evening',seed,roll,day[take],part[take],x[take],yy)
