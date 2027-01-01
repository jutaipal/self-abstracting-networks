"""Budget confirmation. 20 warm starts plus four candidates. Same worker both sides."""
from run import SANSession,SessionBudget,SymbolicASAWorker,encode,model_bits,rice
import experiment as ex
import numpy as np
import time,sys,json
from pathlib import Path

def exact(x,y,ix,day,seed,name,unit):
    tr,va,sc,cf,te=ix
    start=time.process_time()
    s=SANSession(x[tr],y[tr],x[va],y[va],seed=seed,val_groups=day[va]//7,
        task='regression',budget=SessionBudget(max_total_candidates=4,max_rounds=1),
        strategy={'univariate_nl_corr_floor':0.})
    p=SymbolicASAWorker(s,rounds_per_dispatch=1,warm_start_max_features=8).run(
        x[tr],y[tr],x[sc],y[sc],x[cf],cycle_idx=1)
    assert p.n_candidates_searched==24,p.n_candidates_searched
    return dict(id=name,seed=seed,n=24,native=s._model_bits(s.active_features),
        intrinsic=min(map(len,encode(ex.VIEWS[name]))),model=model_bits(s),
        residual=rice(y[sc],p.pred_screen,unit),rmse=float(np.mean((p.pred_screen-y[sc])**2)**.5),
        features=[f.feature_id for f in s.active_features],seconds=time.process_time()-start),p

if __name__=='__main__':
    folder,out=map(Path,sys.argv[1:])
    out.mkdir()
    for name,a,unit,digest in ex.series(folder):
        x,y,parts=ex.data(a)
        for seed,shift in [(13513,False),(14717,False),(15919,False),(13513,True)]:
            d=ex.episode(x,y,parts,unit,seed,shift,worker=exact,cap=192)
            d.update(digest=digest,unit=unit)
            tag=f'{name}_{seed}_{int(shift)}'
            (out/(tag+'.json')).write_text(json.dumps(d,allow_nan=False)+'\n')
            print(tag,flush=True)
