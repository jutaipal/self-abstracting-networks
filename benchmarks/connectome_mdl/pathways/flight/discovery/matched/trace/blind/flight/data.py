"""Read deposited NWB traces. Keep movie ID and recording date. No video processing or smoothing."""
import os,json,sys,hashlib,re
from pathlib import Path
import h5py,numpy as np,pandas as pd
MAP={'SS41039':'i1','SS37246':'i2','SS98650':'b3','SS01062':'EV','SS010162':'U'}
BODY=['Roll','Pitch','Yaw']
COLUMNS=['BodyOrientation/SpatialSeriesBody'+k for k in BODY]+['WingAngles/SpatialSeries'+side+'Wing'+q for side in ['Left','Right'] for q in ['Stroke','Deviation','Pitch']]
def read(root):
    meta=[];data=[]
    items=json.loads((root/'manifest.json').read_text())
    for rec in items:
        path=root/'nwb'/(rec['id']+'.nwb')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['sha256']
        with h5py.File(path) as h:
            genotype=h['general/subject/genotype'][()].decode()
            driver,eff=genotype.split('/UAS-')
            session=h['session_start_time'][()].decode()[:10]
            subject=h['general/subject/subject_id'][()].decode()
            acq=h['acquisition']
            t=np.asarray(acq[COLUMNS[0]]['timestamps'])
            values=np.array([acq[c]['data'][()] for c in COLUMNS]).T
            same=all(np.array_equal(t,acq[c]['timestamps'][()]) for c in COLUMNS)
            meta.append(dict(id=rec['id'],session=session,subject=subject,driver=driver,action=eff,arm=MAP[driver],
                       n=len(t),finite=np.isfinite(values).all(),aligned=same,
                       clock=bool(len(t)==401 and np.allclose(t,np.arange(-80,321)/8000)),
                       unique_body=hashlib.sha256(values[:,:3].tobytes()).hexdigest(),
                       unique_wing=hashlib.sha256(values[:,3:].tobytes()).hexdigest()))
            data.append(values)
    d=pd.DataFrame(meta)
    print(d.groupby(['driver','action','arm']).agg(n=('id','size'),dates=('session','nunique'),animals=('subject','nunique'),
          body=('unique_body','nunique'),wing=('unique_wing','nunique'),aligned=('aligned','sum'),clock=('clock','sum'),finite=('finite','sum')))
    for c in ['subject','unique_body','unique_wing']:
        dup=d[d.duplicated(c,False)]
        print(c,len(dup),dup.groupby('driver').size().to_dict())
    print(d.groupby(['n','aligned','clock','finite']).size())
    print(d.groupby(['session','arm','action']).size().to_string()[:1500])
    d.to_csv(root/'raw.csv',index=False)
    if d.n.nunique()==1:np.save(root/'traces.npy',np.stack(data))
if __name__=='__main__':read(Path(sys.argv[1]))
