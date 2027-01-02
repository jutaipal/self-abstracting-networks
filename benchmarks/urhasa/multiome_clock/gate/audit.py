"""Audit supplied identities, split integrity, null allocations and scores."""
from pathlib import Path
import hashlib,json,sys
import h5py
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from eb_ids import verify,EXPECTED

def identities(w):
    seen=set()
    for name in EXPECTED:
        with h5py.File(w/(name+'.h5'),'r') as src,np.load(w/'panel'/name/'meta.npz') as z:
            verify(name,src.attrs['library_ids'])
            m=src['matrix']
            count=m['data'][:].astype(np.int64)
            gene=m['indices'][:]<int(z['nr'])
            ptr=m['indptr'][:-1]
            r=np.add.reduceat(count*gene,ptr)
            a=np.add.reduceat(count,ptr)-r
            keep=np.minimum(r,a)>=500
            assert np.array_equal(r[keep],z['r']) and np.array_equal(a[keep],z['a'])
            assert np.array_equal(m['barcodes'][:][keep],z['bar'])
            assert float(name[4])==z['day']
            assert len(set(z['bar']))==len(z['bar'])
            seen.update((name,bar) for bar in z['bar'])
    return len(seen)

def null_check(records,archive):
    events=[]; denom=0; native=0; screened=0
    with np.load(archive) as a:
        for tag,groups in records.items():
            for kind,b in groups.items():
                k=tag+'_'+kind+'_'
                values=a[k+'gain']; ref=a[k+'ref']
                assert len(values)==b['n']==999 and len(ref)==3999
                p=(4000-np.searchsorted(np.sort(ref),values-1e-14))/4000
                np.testing.assert_array_equal(p,a[k+'p'])
                mask=a[k+'added_local']
                assert b['native']==sum(a[k+'native'])
                assert sum(mask)==b['extra_local']==b['local']-b['native']
                assert b['suppress_bound']<.65 and b['native']==0
                assert np.all((p[mask]<=.05/6)&(values[mask]>0))
                denom+=len(values); native+=b['native']; screened+=b['screen_only']
                for i in np.flatnonzero(mask):
                    events.append(dict(tag=tag,kind=kind,index=int(i),p=p[i],z=a[k+'z'][i],gain=values[i]))
    return dict(allocations=denom,after_screen=screened,native=native,added=events)

def report(w,g):
    n=identities(w)
    qc=pd.read_table(g/'embryoid.tsv')
    assert n==qc.n.sum()
    p=g/'results'
    read=lambda name:json.loads((p/(name+'.json')).read_text())
    tab=lambda name:pd.read_table(p/(name+'.tsv'))
    primary=[r for r in read('decisions') if r['arm']=='primary']
    assert len(primary)==6
    for r in primary:
        ids=r['train']+r['screen']+r['confirm']+r['test']
        assert sorted(ids)==list(range(7))
        assert r['test']==np.flatnonzero(qc.day==r['day']).tolist()
    policies=tab('policies').query("arm=='primary'")
    checks=null_check(read('controls'),p/'draws.npz')
    assert checks['allocations']==11988 and not checks['added']
    tasks=tab('scale_tasks')
    rows=tab('scale_libraries')
    scales=read('scale')
    panels={}
    for j in (0,1):
        data=tasks[tasks.panel==j]
        libs=rows[(rows.panel==j)&(rows.accepted==1)]
        log=[r for r in scales if r['panel']==j]
        assert len(log)==len(data)==6
        for r in log:
            k=next(u for u in primary if u['day']==r['day'] and u['direction']==r['direction'])
            if j: assert not np.intersect1d(k['panel'],r['ids']).size
            else: assert k['panel']==r['ids']
            assert r['alpha']==np.clip(min(r['kappas']),0,1)
            assert (libs.tag==r['tag']).any()==r['choice']['local']
        assert (libs.delta_mse>0).all()
        checks_j=null_check({r['tag']:r['null'] for r in log},p/'scale_null.npz')
        panels[j]=dict(accepted=int(data.accepted.sum()),harm=int(data.nonbenefit.sum()),
            positive_library_instances=len(libs),null=checks_j,
            mean_gain=data[['raw','half','scaled','gated','ridge']].mean().to_dict(),
            library_instances_with_more_large_errors=int((libs.delta_err3>0).sum()))
    assert sum(len(r['null']['added']) for r in panels.values())==1
    sha={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.iterdir()) if f.is_file()}
    return dict(study='GSE223041',branch='urhasa-single-cell-clock',plan='5008939b',locked='305a6a39',
      primary_scores='3478baf0',scale_plan='3eb7b3c2',scaled_scores='dc9fdf25',
      retained=n,primary=policies.to_dict('records'),null=checks,exploratory=panels,sha256=sha)

if __name__=='__main__':
    w,g,out=map(Path,sys.argv[1:4])
    out.write_text(json.dumps(report(w,g),indent=2,allow_nan=False)+'\n')
