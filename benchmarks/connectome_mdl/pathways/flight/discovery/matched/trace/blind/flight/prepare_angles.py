"""Common-clock extracts, with key, hash, date and trace leakage checks."""
from pathlib import Path
import sys,json,gzip,hashlib
import numpy as np,pandas as pd,h5py
from data import COLUMNS
from inputs import save
def build(root,out):
    d=pd.read_csv(root/'raw.csv')
    assert len(d)==866 and d.aligned.all() and d.finite.all()
    pairs=[d.duplicated(k,False) for k in ('subject','unique_body','unique_wing')]
    dup=np.logical_or.reduce(pairs)
    assert all(np.array_equal(dup,s) for s in pairs)
    assert (d[dup].groupby('unique_body').driver.nunique()>1).all()
    reason=np.select([dup,~d.clock,d.arm.eq('U')],['conflict','short','unverified line'],default='usable')
    d['reason']=reason
    d.to_csv(out/'files.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    (out/'manifest.json.gz').write_bytes(gzip.compress((root/'manifest.json').read_bytes(),mtime=0))
    d=d[reason=='usable'].reset_index(drop=True)
    body=[];wing=[]
    for name in d.id:
        with h5py.File(root/'nwb'/(name+'.nwb')) as h:
            x=np.array([h['acquisition/'+k+'/data'][()] for k in COLUMNS]).T
            body.append(x[:,:3]);wing.append(x[:,[3,6]])
    # Wrapped angle change over each window. Stroke range on each side uses no future frames.
    B=np.stack(body);W=np.stack(wing)
    assert np.unique(B[:,:177].reshape(len(d),-1),axis=0).shape[0]==len(d)
    def at(t):return 80+8*t
    def amps(t):return np.ptp(W[:,at(t-5):at(t)+1],axis=1)
    def delta(t,v):return (B[:,at(v)]-B[:,at(t)]+180)%360-180
    def feat(t):
        wings=amps(t)-amps(0)
        return np.c_[delta(t-4,t),wings.mean(1),wings[:,0]-wings[:,1],d.arm.ne('EV').to_numpy(float)]
    h=np.stack([feat(t) for t in [4,8,12]],axis=1);y=delta(12,30)
    for j in range(3):
        for k in range(6):d[f'x{j}_{k}']=h[:,j,k]
    for i,tag in enumerate(['roll','pitch','yaw']):
        d['future_'+tag]=y[:,i];d['total_'+tag]=delta(0,30)[:,i];d['before_'+tag]=delta(-10,0)[:,i]
    d['stroke_change']=(amps(30)-amps(0)).mean(1)
    d.to_csv(out/'angles.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    r=dict(n=len(d),counts=pd.Series(reason).value_counts().to_dict(),conflicts=int(dup.sum()),dates=d.session.nunique(),
           cross_label_groups=int(pd.read_csv(root/'raw.csv')[dup].unique_body.nunique()))
    print(r);print(d.groupby(['arm','action'])[['total_roll','total_pitch','total_yaw','stroke_change']].mean())
    save(out/'nwb.json',r)
if __name__=='__main__':build(*map(Path,sys.argv[1:]))
