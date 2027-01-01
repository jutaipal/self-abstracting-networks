"""Decompose actual directed paths. Use no functional annotation for scoring."""
from pathlib import Path
import sys,itertools,json,zipfile
import numpy as np,pandas as pd
from inputs import save
from inspect_flight import PAIR
CANDIDATES=['DNa10','DNa15','DNb01','DNg02','DNp03','DNp20']
def census(root,out):
    a=pd.read_parquet(root/'edges.parquet')
    d=pd.read_feather(root/'body-ann.feather',columns=['bodyId','type','instance','superclass','somaSide']).set_index('bodyId')
    d['branch']=d.type.str.split('_').str[0]
    ds=d[d.superclass=='descending_neuron']
    m={i:k for k,v in PAIR.items() for i in v}
    u=a[a.pre.isin(d.index[d.type.isin(['LPT27','LPT49'])])&a.post.isin(ds.index)]
    y=a[a.pre.isin(ds.index)&a.post.isin(m)]
    rows=[]
    for k in ['LPT27','LPT49']:
        e=u[u.pre.isin(d.index[d.type==k])];r=e.groupby('post').n.sum().rename(k);rows.append(r)
    for k,ids in PAIR.items():
        for side,j in zip(['L','R'],ids):
            r=y[y.post==j].groupby('pre').n.sum().rename(k+side);rows.append(r)
    count=pd.concat(rows,axis=1).reindex(ds.index).fillna(0).astype(int)
    screen=ds[['type','instance','somaSide','branch']].join(count)
    screen['input']=count.iloc[:,:2].sum(1);screen['output']=count.iloc[:,2:].sum(1)
    screen['score']=np.minimum(screen.input,screen.output)
    screen=screen.sort_values('score',ascending=False,kind='stable')
    screen.to_csv(out/'survey.csv',index=True)
    print(screen[screen.score>0].head(8).to_string())
    rank={str(k):int((screen.score>=k).sum()) for k in [1,5,20,50]}
    a1=a[a.post.isin(ds[ds.branch.isin(CANDIDATES)].index)&a.pre.isin(d[d.superclass=='visual_projection'].index)].copy()
    a1['pre_type']=a1.pre.map(d.type);a1['post_type']=a1.post.map(d.branch)
    pre=a1.groupby(['post_type','pre_type'],as_index=False).n.sum().sort_values('n',ascending=False)
    pre.groupby('post_type').head(15).to_csv(out/'visual_partners.csv',index=False)
    # Relative to DN soma side, not the termination side of its axon.
    y=y[y.pre.isin(ds.index[ds.branch.isin(CANDIDATES)])].copy()
    y['family']=y.pre.map(d.branch);y['muscle']=y.post.map(m)
    y['ipsi']=y.pre.map(d.somaSide).values==y.post.map(d.somaSide).values
    totals=y.groupby(['family','muscle','ipsi']).n.sum().unstack(fill_value=0)
    totals.to_csv(out/'laterality.csv')
    print(totals.to_string())
    # Independent assessment of full motor counts vs a masked i2. Which DN receives LPT27 and LPT49?
    best=screen.assign(heldout_i2=screen.i2L+screen.i2R, key=np.minimum(screen.LPT27,screen.LPT49)).sort_values(['key','instance'],ascending=[False,True])
    pair=best.head(2);pool=best.heldout_i2.to_numpy()
    score=int(pool[:2].sum());i,j=np.triu_indices(len(best),1)
    pairtest=dict(ids=pair.index.to_list(),contact_sum=score,pairs=len(i),at_least=int(np.sum(pool[i]+pool[j]>=score)),
                  each_rank=[1+int((pool>p).sum()) for p in pool[:2]],min_both=pair.key.values,
                  next=int(best.key.iloc[2]))
    print('heldout i2',pairtest)
    # Reverse direction. Withhold optic inputs, select top i2 contacts among DNs.
    top=best.nlargest(2,'heldout_i2')
    save(out/'survey.json',dict(candidate_counts=rank,hold_motor=pairtest,
         hold_visual=dict(ids=top.index.tolist(),inputs=top[['LPT27','LPT49']].values),neurons=len(ds)))
def ambiguity(out):
    # Which observations distinguish the two previously constructed distributed witnesses?
    p=json.loads(Path('../results/ambiguity.json').read_text())
    g=np.load('../../../results/wing12.npz');lab={z:k+s for k,v in PAIR.items() for z,s in zip(v,'LR')}
    names=[lab[i] for i in g['dst']];a,b=np.array(p['example_motor_vectors']).T
    np.testing.assert_allclose(np.array(p['readout'])@np.stack([a,b]).T,[1,1],atol=1e-10)
    assert np.min(a)>0 and np.min(b)>0
    # Per-channel bounded relative error, one unknown positive gain per model.
    r=np.log(b/a)
    # Known drive: log gap > twice atanh(error). Unknown gain: spread of log gaps > four times atanh(error).
    ix=np.argmax(abs(r));j,k=np.argmin(r),np.argmax(r)
    details=dict(names=names,A=a,B=b,known_best=names[ix],known_tol=np.tanh(abs(r[ix])/2),
        free_best=[names[j],names[k]],free_tol=np.tanh((r[k]-r[j])/4),log_ratio=r)
    for e in [0,.001,.002,.005,.01,.02]:
        possible=[ [names[i],names[j]] for i,j in itertools.combinations(range(12),2) if abs(r[i]-r[j])>4*np.arctanh(e)]
        details[str(e)]=dict(known=int((abs(r)>2*np.arctanh(e)).sum()),unknown_pairs=len(possible))
    save(out/'witness.json',details);print('witness',details['known_best'],details['known_tol'],details['free_best'],details['free_tol'])
if __name__=='__main__':
    root,out=map(Path,sys.argv[1:]);census(root,out);ambiguity(out)
