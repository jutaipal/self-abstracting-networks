"""Feedforward stage comparisons. No diagonal exclusion on cross-layer matrices."""
from mine import *
rows=[]
for name in ['worm','fly']:
    f=np.load('../data/'+name+'.npz')
    lab=f['labels']
    for left,right in ([('input','early'),('early','higher')] if name=='fly' else [('early','higher'),('higher','motor')]):
        src=np.isin(lab,circuit(name,left)[1])
        dst=np.isin(lab,circuit(name,right)[1])
        assert not np.any(src&dst)
        mat=f['mat'][np.ix_(src,dst)]
        for cut in [1,3]:
            m=int((mat>=cut).sum())
            for seed in ([0]+list(range(8101,8107)) if (left,right)==('early','higher') else [0]):
                if seed:
                    w=np.load('models/%s%d.npz'%(name,seed))['bridge']
                    assert w.shape==mat.shape
                    a=np.zeros_like(w,bool)
                    a.flat[np.argpartition(np.abs(w).ravel(),-m)[-m:]]=True
                else:a=mat>=cut
                s,t=edges(a)
                t+=len(a)
                n=sum(a.shape)
                obs=tally(n,s,t)[14:19]
                null=[]
                for j in range(99 if seed==0 else 39):
                    x,y=s.copy(),t.copy()
                    fm._L.null_directed(m,x,y,np.zeros(m,np.int32),np.arange(m,dtype=np.int64),np.array([0,m],np.int64),m*15,fm._seed64([698,m,seed,j]))
                    assert (y>=len(a)).all() and np.array_equal(np.bincount(t),np.bincount(y)) and len(np.unique(x*n+y))==m
                    null.append(tally(n,x,y)[14:19])
                for k,feature in enumerate(names[14:19]):
                    z=np.array(null)[:,k]
                    rows.append([name,left,right,cut,seed,*a.shape,m,feature,obs[k],z.mean(),z.min(),z.max(),obs[k]/z.mean() if z.mean() else np.nan])
                print(name,left,right,cut,seed,obs[0],np.mean(null,0)[0],flush=True)
pd.DataFrame(rows,columns='animal from to cut seed senders receivers edges metric observed expected min_null max_null fold'.split()).to_csv('projections.tsv',sep='\t',index=False)
