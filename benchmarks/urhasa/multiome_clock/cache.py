"""Compute library means once, then keep the union of training-only feature lists."""
from pathlib import Path
import sys
import numpy as np
from scipy import sparse as sp

p=Path(sys.argv[1])/'panel'
def read(folder):
    z=np.load(folder/'meta.npz')
    nr=int(z['nr'])
    X=sp.csr_matrix(tuple(np.load(folder/(key+'.npy'),mmap_mode='r') for key in ['data','indices','indptr']),
                    shape=(len(z['r']),nr+57001))
    return z,nr,X
for cohort,prefix in [('EB','Day_'),('NE','MS')]:
    if len(sys.argv)>2 and sys.argv[2]!=cohort: continue
    folders=sorted(p.glob(prefix+'*'))
    assert len(folders)==(7 if cohort=='EB' else 8)
    means=[]; days=[]
    for folder in folders:
        z,nr,X=read(folder)
        depth=np.column_stack([z['r'],z['a']])
        days.append(float(z['day']))
        F=X.sqrt().astype(float)
        rows=[]
        for threshold in [500,1000]:
            mask=depth.min(axis=1)>=threshold
            assert mask.sum()>=50
            v=np.column_stack([mask/np.sqrt(t) for t in depth.T])/mask.sum()
            avg=F.T@v
            rows.append(np.r_[avg[:nr,0],avg[nr:-1,1]])
        means.append(rows)
        del X,F
    days=np.array(days)
    means=np.array(means)
    folds={str(day):np.flatnonzero(days!=day) for day in np.unique(days)}
    folds['ends']=np.flatnonzero((days==days.min())|(days==days.max()))
    if cohort=='EB':
        folds['san']=np.array([0,3,5])
        if 'gate' in sys.argv[3:]:
            for k in range(3):
                folds['gate'+str(k)]=np.delete(np.array([0,3,5]),k)
    if cohort=='NE' and 'nested' in sys.argv[3:]:
        for k in range(8):
            folds['train'+str(k)]=np.delete(np.arange(8),k)[::2]
    keep={};indices=[]
    for k,v in folds.items():
        for a in (0,1):
            var=np.var(means[v,a],axis=0)
            panel=np.stack((np.argsort(-var[:nr],kind='stable')[:128],
                            nr+np.argsort(-var[nr:],kind='stable')[:128]))
            assert var[panel].min()>0
            keep[str(a)+'_'+k]=panel
            indices.append(panel)
    union=np.unique(indices)
    np.savez(p/(cohort+'.npz'),union=union,days=days,names=np.array([d.name for d in folders]),
             means=means[:,:,union],nr=nr,**{k:np.searchsorted(union,v) for k,v in keep.items()})
    for folder in folders:
        z,nr,X=read(folder)
        counts=X[:,union].toarray()
        assert counts.max()<65536
        np.save(folder/'counts.npy',counts.astype(np.uint16))
        del X
    print(cohort,days,len(union),flush=True)
