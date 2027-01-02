"""Beijing Multi-Site Air Quality, S. Chen, UCI 501, CC BY 4.0."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd

SHA='d1b9261c54132f04c374f762f1e5e512af19f95c95fd6bfa1e8ac7e927e3b0b8'
GASES={'PM':'PM2.5','O3':'O3'}
CHANNELS=['PM2.5','SO2','NO2','CO','O3','TEMP','PRES','DEWP','WSPM']
SPLITS=((0,365),(372,485),(492,605),(612,730))

@dataclass
class Job:
    station: str
    gas: str
    seed: int
    shift: int
    day: np.ndarray
    part: np.ndarray
    x: np.ndarray
    y: np.ndarray

    def tag(self):
        return f'{self.station}_{self.gas}_{self.seed}_{self.shift}'

    def early(self):
        a=self.part<2
        return Job(self.station,self.gas,self.seed,self.shift,self.day[a],
                   self.part[a],self.x[a],self.y[a])

def jobs(path,dev,manifest):
    with ZipFile(path) as z:
        raw=z.read('PRSA2017_Data_20130301-20170228.zip')
    assert sha256(raw).hexdigest()==SHA
    z=ZipFile(BytesIO(raw))
    files=sorted(n for n in z.namelist() if n.endswith('.csv'))
    assert len(files)==12
    origin=pd.Timestamp('2013-03-01')
    start=0 if dev else 731
    for j,file in enumerate(files):
        if j%2!=int(not dev):continue
        df=pd.read_csv(z.open(file))
        dtime=pd.to_datetime(df[['year','month','day','hour']])
        assert dtime.equals(pd.Series(pd.date_range(origin,periods=1461*24,freq='h')))
        name=df.station.iloc[0]
        assert df.station.nunique()==1 and name==file.split('/')[-1].split('_')[2]
        ds=np.arange(1461)
        part=np.full(len(ds),-1)
        for k,(a,b) in enumerate(SPLITS[:2] if dev else SPLITS):
            part[(ds>=start+a)&(ds<start+b)]=k
        for gas,target in GASES.items():
            channels=[c for c in CHANNELS if c!=target]
            assert len(channels)==8 and target not in channels and 'PM10' not in channels
            block=df[channels].to_numpy(float).reshape(-1,24,8)
            ref=df[target].to_numpy(float).reshape(-1,24)
            ok=(part>=0)&np.isfinite(block).all((1,2))&(np.isfinite(ref).sum(1)>=18)
            for k in range(2 if dev else 4):
                m=ok&(part==k)
                assert m.sum()>=24
                digest=sha256(ds[m].astype('<i8').tobytes()+block[m].astype('<f8').tobytes())
                manifest.append(dict(site=name,stage='train' if dev else 'transfer',gas=gas,split=k,
                    n=int(m.sum()),first=int(ds[m][0]),last=int(ds[m][-1]),sha=digest.hexdigest()))
            ix=part[ok]
            x=block[ok].mean(1)
            y=np.nanmean(ref[ok],axis=1)
            assert np.isfinite(x).all() and np.isfinite(y).all()
            assert len(np.unique(x,axis=0))==len(y)
            for seed,shift in ([(13007,0)] if dev else [(13007,0),(14009,0),(13007,28)]):
                label=y.copy()
                if shift:
                    for p in np.unique(ix):label[ix==p]=np.roll(y[ix==p],shift)
                yield Job(name,gas,seed,shift,ds[ok],ix,x,label)
