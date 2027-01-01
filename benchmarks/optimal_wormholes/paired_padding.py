"""Can the original positions alone account for the refit contrast?"""
from pathlib import Path
import sys
import numpy as np
from paired_run import upstream,ENDPOINTS,Layer1,columns,ROOT,digest,loss
from paired_audit import save,table,load
from paired_search import name,VIEWS

def run(path,out,target):
    x,parts,f,days=upstream.load(path)
    bank=Layer1(x,parts[0])
    jobs=load(out)
    results=[]
    for r in table(out/'core.tsv'):
        if (r['track'],r['arm'],r['rule'])!=('hourly','sieve','small'):continue
        gas=r['gas']
        row=next(u for u in jobs[f"hourly_{gas}_{r['seed']}_0"]['sieve']
                 if 'small' in u['selected'].split(','))
        y=f[gas+'(GT)'].to_numpy(float)
        ix=[m&np.isfinite(y)&(y!=-200) for m in parts]
        m,live,seed=int(r['mask']),int(r['live']),int(r['solver'])
        z=bank.evaluate(ROOT[m])
        ports=columns(ROOT[m],bank)
        keep=np.asarray([k in columns(ROOT[live],bank) for k in ports],bool)
        np.testing.assert_array_equal(z[:,keep],bank.evaluate(ROOT[live]))
        assert (~keep).any()
        zero=z.copy()
        zero[:,~keep]=0.
        rolled=z.copy()
        for a in parts:
            at=np.ix_(a,~keep)
            rolled[at]=np.roll(z[at],168,axis=0)
        key=name(m)
        assert key not in VIEWS
        # The name affects only unused recipe metadata in upstream.fit.
        VIEWS[key]=ROOT[m]
        try:
            for label,values in [('original',z),('zero',zero),('shift',rolled)]:
                _,p=upstream.fit(values,y,ix,days,seed,key,ENDPOINTS[gas][1])
                pred=p.predictor_fn(values)[ix[4]]
                subset=p.predictor_fn(values[ix[4]])
                drift=float(np.max(abs(pred-subset)))
                np.testing.assert_allclose(pred,subset,atol=1e-10,rtol=1e-12)
                same=digest(pred)==row['digest']
                if label=='original':assert same
                results.append(dict(gas=gas,seed=r['seed'],solver=seed,mode=label,
                    mask=m,live=live,inactive=int((~keep).sum()),n=p.n_candidates_searched,
                    match=int(same),batch_difference=drift,test=loss(y[ix[4]],pred),digest=digest(pred)))
        finally:
            del VIEWS[key]
    save(target,results)
    for mode in ('original','zero','shift'):
        g=[r for r in results if r['mode']==mode]
        assert len(g)==9
        print(mode,'exact',sum(r['match'] for r in g),'RMSE',*[round(r['test'],4) for r in g])
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
