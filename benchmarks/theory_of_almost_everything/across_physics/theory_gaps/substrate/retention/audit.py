"""Verify saved certificates and diagnose errors without changing any decisions."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
import codec as co
import experiment as ex
from evaluate import load


def frozen(x,model):
    # The four selected terms are now fixed. No candidate generation or
    # removal of duplicate probes on a singleton or constant stream.
    assert model['terms']==['angle0','angle2','angle0/divide_length','angle2/divide_length']
    length=x[:,0]/1000.
    now,previous=x[:,1],x[:,3]
    return np.column_stack([np.ones(len(x)),now,previous,now/length,previous/length])@model['coef']


def layout(book,d):
    c=[np.asarray(z,dtype=np.int64) for z in book['centers']]
    f,g=[np.asarray(z,dtype=np.int64) for z in book['parent']]
    for z in c:
        assert z.shape==(len(z),d) and np.max(abs(z))<32768
    for i,p in enumerate([f,g]):
        assert p.shape==(len(c[i]),) and np.array_equal(np.unique(p),np.arange(len(c[i+1])))
        assert p.max()<65536
    exn=np.asarray(book['exceptions'],dtype=np.int64)
    assert exn.shape[1]==5 and np.max(abs(exn[:,:4]))<32768
    assert 0<=exn[:,4].min()<=exn[:,4].max()<len(c[0])<=65536
    assert len(np.unique(exn[:,:4],axis=0))==len(exn)
    return np.stack([c[0],c[1][f],c[2][g[f]]],axis=1)


def certificates(x,t,book,saved):
    # Recompute key extrema via sorted segments, independent of fit().
    order=np.lexsort(x.T[::-1])
    start=np.r_[0,1+np.flatnonzero(np.any(np.diff(x[order],axis=0),axis=1))]
    low=np.minimum.reduceat(t[order],start,axis=0)
    high=np.maximum.reduceat(t[order],start,axis=0)
    assert len(low)==saved['keys']
    for j,e in enumerate(ex.BUDGET):
        r=saved['levels'][j]
        w=r['witness']
        assert r['e']==e and min(w)>=0 and max(w)<len(low) and len(w)==r['lower']
        a,b=high[w]-e,low[w]+e
        overlap=np.all(np.maximum(a[:,None],a[None,:])<=np.minimum(b[:,None],b[None,:]),axis=2)
        assert np.array_equal(overlap,np.eye(len(w),dtype=bool))
        n=len(book['centers'][j])
        assert n==r['upper'] and (n-1).bit_length()==(len(w)-1).bit_length()==r['min_bits']==r['achieved_bits']
        if t.shape[1]==1:
            pts=np.array(r['independent_optimum_centers'])
            assert len(pts)==len(w) and np.all(((high-e<=pts)&(pts<=low+e)).any(axis=1))


def diagnose(t,paths,ids,expected):
    # Post hoc oracle. Row-wise access to true successors is used only here.
    levels=[]
    joint=np.ones((len(t),len(paths)),dtype=bool)
    actual=np.ones(len(t),dtype=bool)
    for j,e in enumerate(ex.BUDGET):
        allowed=np.ones_like(joint)
        for k in range(t.shape[1]):
            allowed &= np.abs(t[:,None,k]-paths[None,:,j,k])<=e
        joint &= allowed
        correct=allowed[np.arange(len(t)),ids]
        actual &= correct
        miss=int((~correct).sum())
        assert miss==expected[int(e)]
        no_symbol=int((~allowed.any(axis=1)).sum())
        levels.append(dict(e=int(e),miss=miss,no_symbol=no_symbol,alternative_exists=miss-no_symbol))
    return dict(levels=levels,any_miss=int((~actual).sum()),no_joint_path=int((~joint.any(axis=1)).sum()))


def audit(folder,out):
    with (out/'metrics.csv').open() as f:
        rows=list(csv.DictReader(f))
    saved=load(out/'bounds.json')['targets']
    model=load(out/'model.json')
    report={}
    for split in ['train','validation','test']:
        _,_,x,y=ex.records(folder,split)
        p=frozen(x,model)
        assert np.allclose(p,ex.forecast(x,model),atol=1e-9,rtol=0)
        report[split]={}
        for d,name in [(1,'angle'),(2,'delay')]:
            book=load(out/(name+'.json'))
            paths=layout(book,d)
            q=np.column_stack([p,x[:,1]])[:,:d]
            # Independent argmin with fixed tie rule. Confirm the batch implementation.
            distance=np.zeros((len(x),len(paths)))
            for j,e in enumerate(ex.BUDGET):
                for k in range(d):
                    err=abs(q[:,None,k]-paths[None,:,j,k])
                    distance=np.maximum(distance,err*(200//e))
            table={tuple(row[:4]):row[4] for row in book['exceptions']}
            ids=np.array([table.get(tuple(a),i) for a,i in zip(x,distance.argmin(axis=1))])
            baseline=co.assign(co.project(x,model,d),co.books(book))
            assert np.array_equal(ids,co.existing_ids(x,baseline,book['exceptions']))
            truth=np.column_stack([y,x[:,1]])[:,:d]
            if split=='train':
                certificates(x,truth,book,saved[name])
                assert set(table)<=set(map(tuple,x))
            expected={int(r['e']):int(r['miss']) for r in rows if r['method']=='nested'
                      and r['target']==name and r['split']==split}
            report[split][name]=diagnose(truth,paths,ids,expected)
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
