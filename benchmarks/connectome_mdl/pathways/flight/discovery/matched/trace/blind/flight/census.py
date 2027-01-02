"""Reopen original graph after ranking. Include weak contacts and retain every hypothesis."""
from pathlib import Path
import sys,json,numpy as np,pandas as pd,pyarrow as pa
from extract import check
from inputs import save
TYPES=['i1','i2','b3']
def run(root,out):
    check(root/'body-ann.feather','f48c3143f0e8920fa1b4799c9ae51c8c')
    check(root/'weights.feather','041906b37b2c3f51267547a7c6d5cca7')
    b=pd.read_feather(root/'body-ann.feather').set_index('bodyId')
    u=np.random.default_rng(270702).permutation(b.index.to_numpy())
    p=Path('../results')
    a,h=(np.load(p/(k+'.npz')) for k in ['first','second'])
    ref=pd.read_csv(p/'motor_proposals.csv')
    s=np.isin(u[a['outputs']],ref.target)
    target=u[np.repeat(a['outputs'][s],400)]
    mid=np.repeat(a['top'][s].ravel(),20)
    start=h['top'][np.searchsorted(h['units'],mid[::20])].ravel()
    assert min(start.min(),mid.min())>=0
    d=pd.DataFrame(dict(first=u[start],mid=u[mid],last=target,first_rank=np.tile(np.arange(1,21),120),
                        mid_rank=np.tile(np.repeat(np.arange(1,21),20),6)))
    assert not d.duplicated(['first','mid','last']).any()
    assert set(zip(d.mid,d['last']))==set(zip(ref.sender,ref.target))
    for k in ['first','mid','last']:
        d[k+'_label']=d[k].map(b.instance)
        d[k+'_type']=d[k].map(b.type)
    d['arm']=d.last_type.str.split(' ').str[0]
    assert set(d.arm)==set(TYPES)
    # Filter incoming partners to all 64 middle and six terminal cells, then join on the ordered pair.
    posts=np.unique(np.r_[d.mid,d['last']])
    take=np.zeros(int(posts.max())+1,bool);take[posts]=True
    blocks=[]
    with pa.memory_map(str(root/'weights.feather'),'r') as fh:
        db=pa.ipc.open_file(fh)
        for j in range(db.num_record_batches):
            i,k,w=[c.to_numpy() for c in db.get_batch(j).columns]
            sel=(k<len(take))&take[np.minimum(k,len(take)-1)]
            if sel.any():blocks.append(np.stack([i[sel],k[sel],w[sel]],axis=1))
    e=pd.DataFrame(np.vstack(blocks),columns=['pre','post','n']).set_index(['pre','post'])
    assert e.index.is_unique
    for v,w,name in [('first','mid','in_count'),('mid','last','out_count')]:
        d[name]=e.n.reindex(pd.MultiIndex.from_arrays([d[v],d[w]]),fill_value=0).values
    d['weaker']=d[['in_count','out_count']].min(1)
    d['optogenetic_mid']=d.mid_type.eq('DNa10')
    d['visual_pair']=d.first_type.isin(['LPT27','LPT49'])&d.optogenetic_mid
    d['observability']=d.arm+' / '+np.where(d.optogenetic_mid,'DNa10','other')+' / '+np.where(d.visual_pair,'dual','single')
    d.to_csv(out/'candidates.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    good=d[d.weaker.ge(5)]
    good.to_csv(out/'supported.csv',index=False)
    # Count occurrences of each upstream ordered pair in each terminal class.
    H=pd.crosstab(d.arm,[d['first'],d.mid]).loc[TYPES].values.astype(float)
    H/=np.linalg.norm(H,axis=1)[:,None]
    stage=pd.get_dummies(d.arm).to_numpy(float)
    augmented=np.c_[stage,d.optogenetic_mid.astype(float),d.visual_pair.astype(float)]
    r=dict(n=len(d),relays=int(d.mid.nunique()),sources=int(d['first'].nunique()),prefixes=H.shape[1],
           counts={str(k):int(d.weaker.ge(k).sum()) for k in [1,2,3,5,10,20,40,80]},
           terminal_rank=int(np.linalg.matrix_rank(stage)),optimistic_rank=int(np.linalg.matrix_rank(augmented)),
           cells=d.observability.value_counts().to_dict(),order=TYPES,similarity=H@H.T)
    print(r,flush=True);save(out/'census.json',r)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
