"""Flight-relevant projections of the previously fixed adult transfer model."""
from pathlib import Path
import numpy as np, pandas as pd
import tarfile,io,json,sys,hashlib
from routes import solve,files
SEED=270401
# Virtual Fly Brain, MaleCNS IDs. Order left then right.
PAIR={'b1':[801310,804301],'b2':[801137,801350],'b3':[801292,802120],
      'i1':[801220,800637],'i2':[800381,800573],'tp1':[802315,802028]}
DNAMES=['DNa10','DNg02','DNa15','DNb01','DNp03','DNp20']
def width(s,e):
    return int(np.searchsorted(np.cumsum(s**2),(1-e*e)*np.dot(s,s))+1)
def run(root,dest):
    for name in ('bridge.csv','flow.tar.gz'):
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==files[name]
    d=pd.read_csv(root/'bridge.csv')
    dn={k:d.bodyId[d.type.fillna('').str.split('_').str[0]==k].to_numpy() for k in DNAMES}
    assert set(dn['DNa10'])=={10379,523329}
    targets=np.r_[PAIR['b3'],PAIR['i1'],PAIR['i2']]
    result={};all_readouts=[];direct=[]
    with tarfile.open(root/'flow.tar.gz') as tar:
        for file in tar:
            if not ('/motor=wm/' in file.name and file.name.endswith('.parquet')):continue
            domain=file.name.split('sensory=')[1].split('/')[0]
            if domain not in {'visual','mechanosensory','mechanosensory_proprioceptive'}:continue
            f=pd.read_parquet(io.BytesIO(tar.extractfile(file).read()))
            ids,src,dst,out,inc,q,T,depth,check=solve(f)
            endpoints=ids[dst]
            assert set(sum(PAIR.values(),[]))<=set(endpoints) and len(endpoints)==67
            # Sum the direct flow over a named class, retaining every motor.
            bridges={}
            for k,inputs in dn.items():
                edge=f[f.pre.isin(inputs)&f.post.isin(endpoints)]
                group=edge.groupby('post').weight.sum().reindex(endpoints,fill_value=0)
                top=group[group>0].sort_values(ascending=False)
                bridges[k]=dict(annotated=len(inputs),active=np.isin(inputs,ids).sum(),direct_targets=len(top),
                     top=top.index.to_numpy()[:6],selected6=group.loc[targets].sum(),direct_total=group.sum())
                if k=='DNa10':
                    assert group.sum()>0
                    for i in inputs:
                        vals=edge[edge.pre==i].set_index('post').weight.reindex(endpoints,fill_value=0)
                        for j,w in vals.items():direct.append([domain,i,j,w])
            u,s,v=np.linalg.svd(T,full_matrices=False)
            np.testing.assert_allclose((u*s)@v,T,rtol=1e-11,atol=1e-14)
            readouts={}
            for k,(a,b) in PAIR.items():
                x=(endpoints==a).astype(float);y=(endpoints==b).astype(float)
                for sign,m in [('sum',x+y),('diff',x-y)]:
                    readouts[k+'_'+sign]=m
            readouts['altitude_sum']=np.isin(endpoints,targets).astype(float)
            rows=[]
            for k,m in readouts.items():
                g=m@T;power=np.linalg.norm(g)
                assert power>0
                err=np.sqrt(np.maximum(0,1-np.cumsum((m@u*s)**2)/power**2))
                need=int(np.where(err<=.1)[0][0]+1)
                for r in (1,2,4,5,6,10,16,need):
                    actual=np.linalg.norm(g-((m@u[:,:r])*s[:r])@v[:r])/power
                    np.testing.assert_allclose(actual,err[r-1],atol=1e-6)
                rows.append([domain,k,power,need,*[err[r-1] for r in (1,2,4,5,6,10,16)]])
            all_readouts+=rows
            # An explicit task-specific safeguard. Preserve every row of the
            # linear readouts by adding the omitted projection in output space.
            P=np.eye(len(endpoints))[:,np.isin(endpoints,sum(PAIR.values(),[]))]
            r=width(s,.10)
            approx=(u[:,:r]*s[:r])@v[:r]
            residual=P.T@(T-approx)
            protected=approx+P@residual
            R=np.stack(list(readouts.values()))
            max_abs=np.max(abs(R@(T-protected)))
            assert max_abs<1e-14
            rng=np.random.default_rng(SEED)
            X=rng.normal(size=(len(src),128))
            np.testing.assert_allclose(R@(T@X),R@(approx@X+P@(residual@X)),atol=1e-12,rtol=0)
            result[domain]=dict(n=len(ids),edges=len(f),inputs=len(src),motors=len(dst),check=check,
                global_ranks=[width(s,e) for e in (.01,.05,.10,.2)],global_error=np.linalg.norm(T-approx)/np.linalg.norm(T),
                protected_error=np.linalg.norm(T-protected)/np.linalg.norm(T),protected_max_abs=max_abs,
                bridges=bridges,required_all=max(vv[3] for vv in rows))
            if domain=='visual':
                ref=json.loads(Path('../results/adult.json').read_text())['domains']['wm']
                np.testing.assert_allclose(s,ref['s'],rtol=1e-10,atol=1e-14)
                named=endpoints[np.isin(endpoints,sum(PAIR.values(),[]))]
                np.savez_compressed(dest/'wing12.npz',src=ids[src],dst=named,transfer=P.T@T)
    assert len(result)==3
    pd.DataFrame(all_readouts,columns=['domain','readout','norm','modes10','e1','e2','e4','e5','e6','e10','e16']).to_csv(dest/'signals.csv',index=False)
    pd.DataFrame(direct,columns=['domain','DNa10','motor','direct_flow']).to_csv(dest/'direct.csv',index=False)
    # Six named bilateral targets vs all outputs. Use a paired control over
    # six annotated bilateral muscle pairs with a 3-pair selection.
    import itertools
    df=pd.DataFrame(direct,columns=['domain','dn','motor','weight'])
    flow=df[df.domain=='visual'].groupby('motor').weight.sum()
    def count(keys):return flow.loc[sum((PAIR[k] for k in keys),[])].sum()
    observed=count(['i1','i2','b3'])
    permutations={' '.join(t):count(t) for t in itertools.combinations(PAIR,3)}
    obj=dict(seed=SEED,pairs=PAIR,descending=dn,domains=result,three_pair_totals=permutations,
             at_least=sum(v>=observed-1e-12 for v in permutations.values()),six_share=observed/flow.sum())
    (dest/'checks.json').write_text(json.dumps(obj,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
