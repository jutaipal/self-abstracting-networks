"""Independent 5 ms body-frame increment test, including a whole-episode sign control."""
import numpy as np
import pandas as pd
from pathlib import Path
from inputs import parts,save
from synth import blocks,priors,freeze,modelstep,fitrows,N
import gzip,json,sys
def main(root,dest):
    data=blocks(parts(root/'motion')[0])
    folds=json.loads((dest/'folds.json').read_text())
    assert list(map(lambda z:z['id'],data))==[z['id'] for z in folds]
    info=np.array([z['fold'] for z in folds])
    with np.load(dest/'prior.npz') as z:prior=priors(z['A'],z['G'])
    rows=[];books=[]
    for k in range(5):
        te=info==k;va=info==(k+1)%5
        tr,valid,test=[[z for z,a in zip(data,idx) if a] for idx in (~(te|va),va,te)]
        ms=freeze(tr,valid,prior)
        books.append(dict(fold=k,models=ms))
        w=fitrows(test)
        y=w['Y'];last=w['h'][:,-1]
        unit=np.array([10,10,10,180/np.pi,180/np.pi,180/np.pi])
        for key,m in ms.items():
            pred,cl=modelstep(m,w['h'],w['R'])
            for j,z in enumerate(test):
                mask=w['e']==j
                innovation=(y[mask]-last[mask])*unit
                estimate=(pred[mask]-last[mask])*unit
                error=innovation-estimate
                for a,axis in enumerate(('body_x','body_y','body_z','roll','pitch','yaw')):
                    rows.append([k,z['id'],z['kind'],key,axis,len(error),np.mean(error[:,a]**2),
                        np.mean(innovation[:,a]**2),np.mean(estimate[:,a]**2),
                        np.mean(innovation[:,a]*estimate[:,a]),np.mean(innovation[:,a]*estimate[:,a]>0),
                        np.max(abs(error[:,a])),np.sum(cl[mask])])
    df=pd.DataFrame(rows,columns='fold id kind method axis n mse ref power cross sign_hit maximum clipped'.split())
    assert not df.duplicated(['id','method','axis']).any()
    df.to_csv(dest/'increments.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    signs=np.random.default_rng(270504).choice([-1.,1.],size=(1999,len(data)))
    result={}
    for label,g in df.groupby('method'):
        by={}
        for ax,t in g.groupby('axis'):
            t=t.sort_values('id')
            assert t.id.nunique()==len(data)
            # Flip the predicted innovation of an entire manoeuvre together.
            # The null tests alignment after fitting, never frame-level independence.
            null=(2*signs@t.cross.values-t.power.sum())/t.ref.sum()
            obs=1-t.mse.sum()/t.ref.sum()
            by[ax]=dict(skill=obs,rmse=np.sqrt(t.mse.mean()),sign=t.sign_hit.mean(),null95=np.quantile(null,.95),
                        fraction=(1+np.count_nonzero(null>=obs))/2000,max_error=float(t.maximum.max()))
        result[label]=by
    save(dest/'increment_scores.json',result)
    (dest/'increment_models.json.gz').write_bytes(gzip.compress(json.dumps(books,default=lambda x:x.tolist(),allow_nan=False,separators=(',',':')).encode(),mtime=0))
    for k,v in result.items():print(k,' '.join(f"{a} {r['skill']:.4f}" for a,r in v.items()))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
