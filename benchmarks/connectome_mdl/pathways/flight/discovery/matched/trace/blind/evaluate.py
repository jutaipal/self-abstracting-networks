"""Read annotations only after score files and deletion test have been frozen."""
import numpy as np,pandas as pd,hashlib,sys,json,itertools,math
from pathlib import Path
from scipy import sparse as sp
from scipy.stats import rankdata
from withhold import PATTERNS
PRIMARY=['DNa10','DNp03','DNa15','DNb01','DNg02']
REF=PRIMARY+['DNa04','DNa05','DNp20','DNp26','DNa01','DNa02']
FOCUS=['b3 MN','i1 MN','i2 MN']
SEED=270705
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def status(v,k):return [int(2*np.sum(v<=k)>=len(v)),int(np.all(v<=k))]
def graph(file):
    g=np.load(file);n=int(g['n'])
    return sp.csr_matrix((g['w'].astype(float),(g['i'],g['j'])),shape=(n,n))
def decoys(frame):
    # Conditional, finite population reference. Keep morphology families intact.
    z=frame.groupby('family').agg(n=('bodyId','size'),s=('degree','mean'))
    pairs=z.loc[z.n==2,'s']
    strata=pd.qcut(pairs,10,labels=False)
    rng=np.random.default_rng(SEED)
    slots={}
    for pool in [list(strata.index[strata==k]) for k in range(10)]+[list(z.index[z.n>=16])]:
        pos=[name for name in PRIMARY if name in pool]
        if pos:
            perm=np.argsort(rng.random((10000,len(pool))),axis=1)[:,:len(pos)]
            for j,name in enumerate(pos):slots[name]=(np.array(pool)[perm[:,j]],pool)
    assert len(slots)==5
    return slots
def assess(frame,rank,k,slots):
    table=frame.assign(hit=frame[rank]<=k).groupby('family').hit.mean()
    search=sum((table.loc[slots[p][0]].to_numpy()>=.5).astype(int) for p in PRIMARY)
    x=table.loc[PRIMARY].to_numpy()
    h=int(np.sum(x>=.5))
    return dict(half=h,all=int(np.sum(x==1)),cells=int(frame.loc[frame.family.isin(PRIMARY),rank].le(k).sum()),
                control_mean=float(search.mean()),control_ge=float(np.mean(search>=h)),hist=np.bincount(search,minlength=6).tolist())

def complete(b,base,work,out):
    A=graph(work/'edges.npz');Z=graph(work/'masked.npz')
    # For each potential sender u the feature is the same masked three-hop map.
    # W D_in^-1 W^T D_out^-1 W. No annotation-specific path weights.
    n=len(b);ones=np.ones(n)
    sin=Z.T@ones;sout=Z@ones
    expected=sp.dok_matrix(A.shape,dtype=float)
    records=[]
    for label,stages in PATTERNS.items():
        for stage,(src,dst) in enumerate(stages):
            for u in np.flatnonzero(b.type.isin(src)):
                z=Z.getrow(u).toarray().ravel()
                eligible=(z==0)&(np.arange(n)!=u)
                co=Z@(z/np.maximum(1,sin))
                probe=Z.T@(co/np.maximum(1,sout))
                def ranks(x):
                    r=np.zeros(n,int)
                    r[eligible]=rankdata(-x[eligible],method='max').astype(int)
                    return r
                p,q=ranks(probe),ranks(sin)
                for v in np.flatnonzero(b.type.isin(dst)):
                    assert Z[u,v]==Z[v,u]==0
                    expected[u,v]=A[u,v];expected[v,u]=A[v,u]
                    if A[u,v]>0:
                        records.append([label,stage,b.index[u],b.index[v],b.instance.iloc[u],b.instance.iloc[v],
                                  int(A[u,v]),int(eligible.sum()),int(p[v]),int(q[v]),probe[v]])
    assert (A-Z-expected.tocsr()).nnz==0
    df=pd.DataFrame(records,columns='pattern stage pre post sender recipient contacts absent rank strength_rank score'.split())
    df.to_csv(out/'links.csv',index=False)
    def stats(f):return dict(count=len(f),top20=int(f['rank'].le(20).sum()),top100=int(f['rank'].le(100).sum()),
                            base100=int(f.strength_rank.le(100).sum()),median=float(f['rank'].median()))
    return dict(removed=(A-Z).nnz,overall=stats(df),**{k:stats(v) for k,v in df.groupby('pattern')})

def groups(b,scores,out,key):
    g=np.load(scores/(key+'.npz'));u=g['rows'];o=g['partition'];keep=g['keep'];top=g['top']
    members=b.iloc[u].copy();members['cluster']=o
    members[['cluster','type','instance','superclass','subclass','wing']].sort_values('cluster').to_csv(
        out/(key+'.csv.gz'),compression=dict(method='gzip',mtime=0))
    np.savetxt(out/(key+'_top.tsv'),np.column_stack((keep,np.where(top>=0,b.index.to_numpy()[top],-1)))[:,:51],fmt='%d',delimiter='\t')
    focus=set(b.index[b.type.isin(FOCUS)]);assert len(focus)==6
    agg=members.groupby('cluster').wing.agg(['size','sum'])
    triples=b.loc[b.wing].groupby('type')
    pairs=[set(v.index) for name,v in triples if len(v)==2]
    modules=[set(t.index) for _,t in members.groupby('cluster') if len(t)==6]
    possible={frozenset(set.union(*t)) for t in itertools.combinations(pairs,3)}
    hits=sum(frozenset(m) in possible for m in modules)
    selected=[int(x) for x,t in members.groupby('cluster') if set(t.index)==focus]
    summary=dict(count=len(agg),retained=len(keep),wing_total=int(b.wing.sum()),wing_sinks=int(members.wing.sum()),
                 pure_groups=int(((agg['size']==agg['sum'])&(agg['size']>=4)).sum()),
                 pure_cells=int(agg.loc[(agg['size']==agg['sum'])&(agg['size']>=4),'sum'].sum()),
                 six_groups=len(modules),pair_types=len(pairs),possible=len(possible),exact_triplets=hits,
                 exact_descent_groups=selected,hashes={k:digest(g[k]) for k in g.files})
    if selected:
        ids=top[keep==selected[0]][0]
        truth=b.iloc[ids[ids>=0]].copy();truth['rank']=np.arange(1,len(truth)+1)
        truth[['rank','instance','type','superclass']].to_csv(out/(key+'_focus.csv'))
        summary['within']={p:truth.loc[truth.family.eq(p),'rank'].tolist() for p in REF}
    return summary

def run(base,work,scores,out):
    out.mkdir(exist_ok=True)
    ids=np.load(work/'lookup.npy')
    b=pd.read_feather(base/'body-ann.feather',columns=['bodyId','type','instance','superclass','subclass']).set_index('bodyId').loc[ids]
    b['family']=b.type.str.split('_').str[0];b['wing']=b.superclass.eq('vnc_motor')&b.subclass.eq('wm')
    dn=b.superclass.eq('descending_neuron').to_numpy();assert dn.sum()==1314
    d=b[dn].copy().reset_index();d['degree']=np.load(scores/'graph.npz')['degree'][dn]
    slots=decoys(d)
    summary=dict(seed=SEED,decoys={name:v[1] for name,v in slots.items()},primary=PRIMARY,results={})
    rows=[];alltop=[];tests=[]
    for path in sorted(scores.glob('*.json')):
        key=path.stem;f=np.load(scores/(key+'.npz'))
        info=json.loads(path.read_text());assert all(digest(f[k])==h for k,h in info['digest'].items())
        (out/path.name).write_bytes(path.read_bytes())
        for method in ['learned','degree','direct','incoming','outgoing','pooled','train']:
            z=f[method]
            global_r=rankdata(-z,method='max').astype(int);r=rankdata(-z[dn],method='max').astype(int)
            gname=key+'_'+method
            d[gname]=global_r[dn]
            tmp=d.assign(global_rank=global_r[dn],dn_rank=r)
            a=assess(tmp,'global_rank',100,slots);c=assess(tmp,'dn_rank',20,slots)
            tests.append([key,method,*[a[q] for q in ('half','all','cells','control_mean','control_ge')],
                          *[c[q] for q in ('half','all','cells','control_mean','control_ge')]])
            if method=='learned':
                top=b.loc[global_r<=100,['instance','type','superclass']].copy()
                top['rank']=global_r[global_r<=100];top['score']=z[global_r<=100];top['run']=key
                alltop.append(top.sort_values('rank'))
                summary['results'][key]=dict(global100=a,dn20=c,proxy=info['test_hits'],term=info['term'])
                for p in REF:
                    m=tmp[tmp.family.eq(p)].sort_values('global_rank')
                    assert len(m)
                    for rec in m.itertuples():
                        rows.append([key,p,rec.bodyId,rec.instance,rec.global_rank,rec.dn_rank])
    pd.concat(alltop).to_csv(out/'top100.csv')
    pd.DataFrame(rows,columns='run family bodyId instance global_rank dn_rank'.split()).to_csv(out/'reference.csv',index=False)
    d.to_csv(out/'all_descending.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    cols='run method global_half global_all global_cells global_null_mean global_null_ge dn_half dn_all dn_cells dn_null_mean dn_null_ge'
    tests=pd.DataFrame(tests,columns=cols.split());tests.to_csv(out/'scorecard.csv',index=False)
    print(tests[tests.run.isin(['graph','ports']) | ((tests.method=='learned'))].to_string(index=False))
    summary['groups']={k:groups(b,scores,out,k) for k in ['groups','groups_masked']}
    summary['edges']=complete(b,base,work,out)
    print(summary['edges'],summary['groups']['groups'])
    (out/'report.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
