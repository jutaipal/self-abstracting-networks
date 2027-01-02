"""Convert original per-library matrices to sparse count panels. No labels used for selection."""
from pathlib import Path
import sys
import h5py
from eb_ids import verify
import numpy as np
import pandas as pd
from scipy import sparse as sp

w=Path(sys.argv[1])
out=w/'panel'
out.mkdir(exist_ok=True)
qc=[]
def feature_map(names,types,chrom,start,end):
    r=types=='Gene Expression'
    assert np.array_equal(r,np.arange(len(r))<r.sum()) and np.all(types[~r]=='Peaks')
    nr=int(r.sum())
    good=np.isin(chrom,np.arange(1,20).astype(str))
    good[:nr] &= ~np.char.startswith(names[:nr].astype(str),('Rpl')) & ~np.char.startswith(names[:nr].astype(str),'Rps')
    ch=pd.to_numeric(pd.Series(chrom),errors='coerce').fillna(0).to_numpy().astype(int)
    bins=(start+end)//200000
    assert np.all((bins[good&~r]>=0)&(bins[good&~r]<3000))
    code=np.where(r,np.arange(len(r)),nr+3000*(ch-1)+bins)
    code[~good]=nr+57000
    return code.astype(np.int32),nr

def save(name,day,bar,X,code,nr):
    assert len(bar)==len(set(bar))==X.shape[0] and len(code)==X.shape[1]
    assert X.data.min()>0 and X.data.max()<1000000
    X.sort_indices()
    assert X.has_canonical_format
    # Sum both modalities before the chromosome filter.
    pos=np.arange(X.shape[0])
    depth=np.asarray(X.sum(axis=1,dtype=np.int64)).ravel()
    r=np.bincount(np.repeat(pos,np.diff(X.indptr)),weights=np.where(X.indices<nr,X.data,0),minlength=len(pos)).astype(np.int64)
    a=depth-r
    assert np.all((r>=0)&(a>=0))
    mask=(r>=500)&(a>=500)
    raw=len(bar)
    B=X[mask]
    del X
    B=sp.csr_matrix((B.data.astype(np.int32,copy=False),code[B.indices],B.indptr),shape=(B.shape[0],nr+57001))
    B.sum_duplicates()
    assert np.array_equal(np.asarray(B.sum(axis=1)).ravel(),depth[mask])
    path=out/name
    path.mkdir(exist_ok=True)
    np.savez(path/'meta.npz',day=day,nr=nr,bar=bar[mask],r=r[mask],a=a[mask])
    for key,data in [('indptr',B.indptr),('indices',B.indices),('data',B.data)]:
        np.save(path/(key+'.npy'),data)
    row=dict(library=name,day=day,raw=raw,n=len(B.indptr)-1,n1000=int(sum(np.minimum(a,r)>=1000)),
             rna=int(r.sum()),atac=int(a.sum()),r_med=float(np.median(r[mask])),a_med=float(np.median(a[mask])))
    print(row,flush=True)
    qc.append(row)

def embryoid():
    geneids=None
    for p in sorted(w.glob('Day_*.h5')):
        with h5py.File(p) as f:
            name=p.stem
            verify(name, f.attrs['library_ids'])
            m=f['matrix']
            ft=m['features']
            names=ft['name'].asstr()[:]
            k=ft['feature_type'].asstr()[:]
            loc=pd.Series(ft['interval'].asstr()[:]).str.extract(r'^(?:chr)?([^:]+):(\d+)-(\d+)$').fillna('0')
            mapping,nr=feature_map(names,k,loc[0].to_numpy(),loc[1].to_numpy(dtype='int64'),loc[2].to_numpy(dtype='int64'))
            assert np.sum(mapping[nr:]<nr+57000)>50000
            ids=ft['id'].asstr()[:nr]
            if geneids is None:
                geneids=ids
                pd.DataFrame({'id':ids,'gene':names[:nr]}).to_csv(out/'EB.tsv',index=False,sep='\t')
            assert np.array_equal(geneids,ids)
            X=sp.csr_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=tuple(m['shape'][:][::-1]))
            save(name,float(name[4]),m['barcodes'][:],X,mapping,nr)
            del X
    assert len(qc)==7
def neural():
    f=pd.read_csv(w/'ms_features.tsv.gz',header=None,sep='\t',dtype=str,keep_default_na=False)
    assert len(f)==302719
    mapping,nr=feature_map(f[1].to_numpy(),f[2].to_numpy(),f[3].str.replace('^chr','',regex=True).to_numpy(),
                            f[4].astype(int).to_numpy(),f[5].astype(int).to_numpy())
    assert nr==22667
    pd.DataFrame({'id':f[0][:nr],'gene':f[1][:nr]}).to_csv(out/'NE.tsv',index=False,sep='\t')
    bar=pd.read_csv(w/'ms_barcodes.tsv.gz',header=None)[0].to_numpy(dtype='S32')
    lbl=np.fromfile(w/'ms.lib',np.uint8)
    assert len(set(bar))==len(bar)==len(lbl)==81059
    for i,h in enumerate([0,8,24,48,72,96,168,240],1):
        ids=np.flatnonzero(lbl==i)
        rev=np.full(len(lbl),-1,np.int32)
        rev[ids]=np.arange(len(ids))
        tri=np.memmap(w/f'ms{i}.bin',dtype=np.uint32,mode='r').reshape(-1,3)
        ind=rev[tri[:,0]]
        assert ind.min()>=0 and np.all(np.diff(ind)>=0)
        ptr=np.r_[0,np.cumsum(np.bincount(ind,minlength=len(ids)))]
        X=sp.csr_matrix((tri[:,2].astype(np.int32),tri[:,1].astype(np.int32),ptr),shape=(len(ids),len(f)))
        del ind,tri
        save(f'MS{i}',h/24,bar[ids],X,mapping,nr)
        del X
if __name__=='__main__':
    cohort=sys.argv[2] if len(sys.argv)>2 else 'both'
    if cohort in ('EB','both'):
        embryoid()
    if cohort in ('NE','both'):
        neural()
    assert qc
    pd.DataFrame(qc).to_csv(out/'qc.tsv',index=False,sep='\t')
