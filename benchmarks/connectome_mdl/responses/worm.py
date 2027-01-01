"""Whole-graph discovery for worm stimulation response. No supplied partitions."""
from worm_data import prepare
from engine import Bank,metrics,bootstrap,predict,fit,linear
from pathlib import Path
import numpy as np
import pandas as pd
import json,sys

SEED=270201
def run(raw,dest,reps=39):
    df,audit,c,g,names=prepare(raw)
    n=len(c);x=np.eye(n)
    din=np.maximum((c+g).sum(0),1)
    dout=np.maximum((c+g).sum(1),1)
    bank=Bank({'C':(1,lambda v:v@c),'G':(1,lambda v:v@g),
               'I':(1,lambda v:v/din),'O':(1,lambda v:v/dout),
               'root':(1,np.sqrt),'log':(1,np.log1p),'product':(2,np.multiply)})
    allowed={'full':lambda ops:True,'one_hop':lambda o:o.count('C')+o.count('G')<=1,
           'no_gap':lambda o:'G' not in o,'no_chemical':lambda o:'C' not in o,
           'linear':lambda o:not set(o)&{'log','root','product'},
           'no_norm':lambda o:not set(o)&{'I','O'},'no_root':lambda o:'root' not in o,
           'no_log':lambda o:'log' not in o,'no_product':lambda o:'product' not in o}
    f=bank.features(x)
    # Groups are exclusively for evaluation. An unseen stimulation class also
    # cannot appear as a recorded target until evaluation in that fold.
    source=df.stimulated_group.to_numpy();target=df.recorded_group.to_numpy()
    groups=np.unique(np.r_[source,target]);rng=np.random.default_rng(SEED)
    fold={s:i%5 for i,s in enumerate(rng.permutation(groups))}
    sf=np.array([fold[k] for k in source]);tf=np.array([fold[k] for k in target])
    df['fold']=sf;df['double_cold']=sf==tf
    rows=df.source.to_numpy();cols=df.target.to_numpy()
    y=df['median'].to_numpy()
    groups_ix={}
    for name,group in zip(df.stimulated,source):
        groups_ix.setdefault(group,{})[name]=names.index(name)
    bins={}
    for base,d in groups_ix.items():
        key=tuple(sorted(s[len(base):] for s in d))
        bins.setdefault(key,[]).append([d[s] for s in sorted(d)])
    def control(k):
        ix=np.arange(n)
        rng=np.random.default_rng([SEED,1,k])
        for a in bins.values():
            block=np.array(a);ix[block]=block[rng.permutation(len(block))]
        assert np.array_equal(np.sort(ix),np.arange(n))
        return ix
    def model(lookup,real):
        z=f[lookup[rows],cols]
        out={};history=[]
        def save(label,test,values):
            if label not in out:out[label]=np.full(len(y),np.nan)
            out[label][test]=values
        for k in range(5):
            h=(k+1)%5
            tr=(sf!=k)&(tf!=k)&(sf!=h)&(tf!=h)
            va=(sf==h)&(tf!=k)
            te=sf==k
            assert not (set(source[te])&(set(source[tr])|set(target[tr])|set(source[va])|set(target[va])))
            assert min(tr.sum(),va.sum(),te.sum())>0
            ms=fit(z[tr],y[tr],z[va],y[va],bank,allowed if real else {'full':allowed['full']})
            for tag,m in ms.items():save(tag,te,predict(z[te],m))
            if real:
                rawpair=np.c_[c[rows,cols],g[rows,cols]]
                pr={}
                for key,base in [('chemical',rawpair[:,:1]),('direct',rawpair),
                        ('degree',np.log1p(np.c_[din[rows],dout[rows],din[cols],dout[cols]])),
                        ('walk_ridge',z[:,bank.allow(allowed['linear'])])]:
                    pred,pr[key]=linear(base[tr],y[tr],base[va],y[va],base[te])
                    save(key,te,pred)
                save('mean',te,np.full(te.sum(),y[tr].mean()))
                save('zero',te,np.zeros(te.sum()))
                m=ms['full']
                if m['index']:
                    replay,numeric=bank.replay(m,x,lambda v:v[rows[te],cols[te]])
                    np.testing.assert_allclose(numeric,z[te][:,m['index']],rtol=1e-12,atol=1e-12)
                else:replay=None
                history.append(dict(fold=k,train=int(tr.sum()),valid=int(va.sum()),test=int(te.sum()),
                                    replay=replay,models=ms,baselines=pr))
        assert all(np.isfinite(u).all() for u in out.values())
        return out,history
    out,history=model(np.arange(n),True)
    print('selected',[h['models']['full']['terms'] for h in history],flush=True)
    def scores(sel):
        return {k:metrics(y[sel],v[sel]) for k,v in out.items()}
    def contrast(sel):
        return {k:bootstrap(y[sel],out['full'][sel],v[sel],source[sel],SEED+2) for k,v in out.items() if k!='full'}
    allrows=np.ones(len(y),bool)
    report=dict(seed=SEED,audit=audit,candidates=len(bank.terms),native_attempts=bank.attempts,
                class_fold=fold,history=history,scores=scores(allrows),double_cold=scores(sf==tf),
                comparisons=contrast(allrows),double_cold_contrasts=contrast(sf==tf),
                mean_sensitivity={k:metrics(df['mean'].to_numpy(),v) for k,v in out.items()})
    print({k:[round(s['r2'],5),round(s['r'],4) if s['r'] else None] for k,s in report['scores'].items()},flush=True)
    for name,pred in out.items():df['pred_'+name]=pred
    df.to_csv(dest/'worm.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.10g')
    null=[]
    for j in range(reps):
        ix=control(j)
        fitnull=model(ix,False)[0]['full']
        if j==0:np.testing.assert_array_equal(model(control(j),False)[0]['full'],fitnull)
        null.append(dict(draw=j,reassigned=int(np.sum(ix[rows]!=rows)),**metrics(y,fitnull)))
    report['null']=null
    report['p']=(1+sum(v['r2']>=report['scores']['full']['r2'] for v in null))/(1+len(null))
    (dest/'worm.json').write_text(json.dumps(report,allow_nan=False,indent=1)+'\n')
    print('p',report['p'])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
