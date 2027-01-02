"""Finite interventions via native urH-ASA minimax and independent exhaustive panel search."""
from itertools import combinations,permutations
from pathlib import Path
import sys,zipfile,io
import numpy as np,pandas as pd
from san.hasa.urhasa import Probe,NoisyLanguage,Limits
from inspect_flight import PAIR
from inputs import save
from extract import check
NAMES=['DNa10','DNa15','DNb01','DNg02','DNp03','DNp20']
M=list(PAIR)
def groups(a,ix):
    return len(np.unique(a[:,list(ix)],axis=0)) if ix else 1

class Finite:
    """Each query partitions candidate identities. Reuse the native exact policy search."""
    def __init__(self,a,names):
        self.a=a;self.limits=Limits();self.menus=('identify',)
        self.probes=tuple(Probe('left',x,()) for x in names)
        self.maps={p:{int(x):sum(1<<i for i,j in enumerate(y) if j==x)
                      for x in np.unique(y)} for p,y in zip(self.probes,a.T)}
    def coverage(self,live):return int(live.bit_count()==1)
    def answers(self,p):return self.maps[p]

def policy(a,names):
    m=Finite(a,names);q=NoisyLanguage(m,((1<<len(a))-1,))
    def tree(p):
        if p.experiment is None:return None
        return {p.experiment.name:{str(k):tree(c) for k,c in p.branches}}
    fixed=[];curve=[]
    for k in range(len(names)+1):
        if k:
            choices=list(combinations(range(len(names)),k))
            curve.append(max(groups(a,s) for s in choices))
            fixed=[list(s) for s in choices if groups(a,s)==len(a)]
        if fixed:break
    if not fixed:return dict(identified=False,max_separated=curve)
    p=q.plan(len(fixed[0]));assert p.guaranteed and q.plan(p.worst_cost-1).guaranteed==0
    # Independent minimax and path-by-path regression checks for the adapter.
    from functools import lru_cache
    @lru_cache(None)
    def cost(rows):
        if len(rows)==1:return 0
        ways=[]
        for j in range(len(names)):
            parts={k:tuple(i for i in rows if a[i,j]==k) for k in set(a[list(rows),j])}
            if len(parts)>1:ways.append(1+max(cost(r) for r in parts.values()))
        return min(ways)
    assert cost(tuple(range(len(a))))==p.worst_cost
    for i,row in enumerate(a):
        state=q;node=p
        while node.experiment:
            j=names.index(node.experiment.name);y=int(row[j])
            state=state.observe(node.experiment,y);node=node.after(y)
        assert state.world_count==1 and state._state[0]==1<<i
    return dict(identified=True,minimum=len(fixed[0]),panels=[[names[j] for j in s] for s in fixed],
                max_separated=curve,adaptive=p.worst_cost,tree=tree(p))

def blind(train,test,edges):
    # No right-hand response used for planning, tie-breaking or bin choice.
    a=np.digitize(train,edges);design=policy(a,M)
    def perf(panel):
        ix=[M.index(t) for t in panel]
        dist=abs(np.log1p(test[:,None,ix])-np.log1p(train[None,:,ix])).sum(axis=2)
        guesses=np.argsort(dist,axis=1,kind='stable')
        pred=np.where(np.isclose(np.sort(dist)[:,0],np.sort(dist)[:,1]),-1,guesses[:,0])
        certain=[int(i) for i,r in enumerate(np.digitize(test,edges)[:,ix]) if (a[i,ix]==r).all()]
        return dict(panel=panel,nearest=[NAMES[i] if i>=0 else '?' for i in pred],
                    recovered=int((pred==np.arange(len(a))).sum()),exact_codes=len(certain),
                    permutation_fraction=sum((pred==np.array(x)).sum()>=(pred==np.arange(len(a))).sum()
                                             for x in permutations(range(len(a))))/720)
    design.update(edges=edges,codes=a,all_channels=perf(M))
    if design['identified']:
        design['blind']=[perf(p) for p in design['panels']]
        design['same_size']=[perf(p) for p in combinations(M,design['minimum'])]
    return design

def circuit(folder,out):
    b=pd.read_feather(folder/'body-ann.feather',columns=['bodyId','type','somaSide','superclass','instance','mancType']).set_index('bodyId')
    b['family']=b.type.str.split('_').str[0]
    dn=b.loc[b.superclass=='descending_neuron'];sel=dn.loc[dn.family.isin(NAMES)]
    a=pd.read_parquet(folder/'edges.parquet');assert len(sel)==39
    motor=sum(PAIR.values(),[])
    o=a[a.post.isin(motor)].copy()
    o['motor']=o.post.map({x:k for k,v in PAIR.items() for x in v})
    o['sender']=o.pre.map(b.type);o['source_side']=o.pre.map(b.somaSide);o['motor_side']=o.post.map(b.somaSide)
    outs=o[o.pre.isin(sel.index)].copy()
    outs['branch']=outs.pre.map(b.family)
    outs.to_csv(out/'direct.csv',index=False)
    sides={}
    for side in ['L','R']:
        df=outs.loc[outs.source_side.eq(side)]
        sides[side]=df.pivot_table(index='branch',columns='motor',values='n',aggfunc='sum').reindex(index=NAMES,columns=M).fillna(0).values.astype(int)
    result=dict(classes=NAMES,muscles=M,ids=PAIR,soma_group_counts=sides)
    print('L',sides['L'],'R',sides['R'])
    result['hide']={}
    for k,bins in [('coarse',[5,25,100]),('primary',[5,25,50,100,200]),('wide',[10,50,200])]:
        result['hide'][k]=[blind(sides[a1],sides[a2],bins) for a1,a2 in [('L','R'),('R','L')]]
        print(k,[{key:v for key,v in d.items() if key in ('identified','panels','adaptive','blind')} for d in result['hide'][k]])
    # Include all 1314 annotated DNs as alternatives for localising the symmetrical route.
    incoming=a[a.post.isin(dn.index)].copy()
    incoming['sender']=incoming.pre.map(b.type);incoming['family']=incoming.post.map(b.family)
    lpt=incoming[incoming.sender.isin(['LPT27','LPT49'])]
    routes=lpt[lpt.post.isin(sel.index)].copy()
    routes['pre_name']=routes.pre.map(b.instance);routes['post_name']=routes.post.map(b.instance)
    routes.to_csv(out/'optic.csv',index=False)
    scan=dn[['type','instance','somaSide','family']].copy()
    for n in ['LPT27','LPT49']:scan[n]=lpt[lpt.sender==n].groupby('post').n.sum().reindex(scan.index,fill_value=0)
    for n in M:scan[n]=o[o.motor==n].groupby('pre').n.sum().reindex(scan.index,fill_value=0)
    # No selection based on descending cell names.
    scan['bottleneck']=np.minimum(scan[['LPT27','LPT49']].sum(axis=1),scan[M].sum(axis=1))
    ranked=scan.sort_values('bottleneck',ascending=False,kind='stable')
    ranked.to_csv(out/'descending.csv',index=True)
    print(ranked.head(5).to_string())
    result['both_edges_at_5']=int((scan.bottleneck>=5).sum())
    result['both_edges_at_20']=int((scan.bottleneck>=20).sum())
    result['both_edges_at_1']=int((scan.bottleneck>=1).sum())
    # Retain every direct pair and top two-hop route via VNC interneurons.
    a1=a[a.pre.isin(sel.index)&a.post.isin(b[b.superclass=='vnc_intrinsic'].index)].copy()
    q=a1.merge(o,left_on='post',right_on='pre',suffixes=('_1','_2'))
    q['bridge']=q.post_1.map(b.instance)
    q['branch']=q.pre_1.map(b.family);q['neck_side']=q.pre_1.map(b.somaSide)
    q['weaker_edge']=np.minimum(q.n_1,q.n_2)
    q.sort_values('weaker_edge',ascending=False,kind='stable').groupby(['branch','motor','neck_side','motor_side']).head(3).to_csv(out/'two_hop.csv',index=False)
    # Cross-specimen checks by type, never matching on shared numeric IDs.
    check(folder/'connectomics.zip','1d77943d8f6124bcdc1b1cc9e0d8154b')
    z=zipfile.ZipFile(folder/'connectomics.zip')
    fafb=pd.read_csv(z.open(next(f for f in z.namelist() if 'FAFB/' in f and f.endswith('.csv'))))
    manc=pd.read_csv(z.open(next(f for f in z.namelist() if 'MANC/' in f and f.endswith('.csv'))))
    src=['LPT27','LPT49'];dst=['b3','i1','i2']
    dn10=scan[scan.family=='DNa10']
    result['male']=dn10[src+M].sum().to_dict()
    result['fafb']=fafb.groupby('pre_cell_type').weight.sum().reindex(src,fill_value=0).to_dict()
    result['manc']={k:int(manc.loc[manc.type_post.eq(k+' MN'),'weight'].sum()) for k in M}
    result['heldout_manc']={}
    for s in ('left','right'):
        vec=np.array([manc.loc[manc.type_post.eq(k+' MN')&manc.pre_side.eq(s),'weight'].sum() for k in M])
        scores=abs(np.log1p(.5*(sides['L']+sides['R']))-np.log1p(vec)).sum(1)
        result['heldout_manc'][s]=dict(observed=vec,distances=scores,nearest=NAMES[scores.argmin()])
    print(result['male'],result['fafb'],result['manc'],result['heldout_manc'])
    save(out/'trace.json',result)
if __name__=='__main__':circuit(*map(Path,sys.argv[1:]))
