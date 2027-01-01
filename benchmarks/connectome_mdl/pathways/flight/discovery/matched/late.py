"""Frozen model audit on disjoint samples from the same held-out recipients."""
from pathlib import Path
import sys,json,gzip
import pandas as pd,numpy as np
from replay import load
from model import predict,interval
from confirm import restore
from inputs import save

def score(root,out):
    tq,p,h,fold,d,log=load(root)
    periods=log['periods']-1
    def donor(f):
        raw=np.vstack([np.fromfile(root/(f+s+'.dta'),'<i2').reshape(6,2,1201) for s in 'abcde'])
        return raw[:,1,1:].reshape(15,2400)[periods]
    match=np.stack([donor(f.replace('repl','long')) for f in d.FILE])==p
    P,T,H,M=[r.reshape(-1,20) for r in (p,tq,h,match)]
    # No sample belongs to both first and second forecast windows.
    assert set(range(3,11)).isdisjoint(range(11,19))
    motion=((np.diff(P[:,11:16],axis=1)+2048)%4096-2048)*360/4096
    base=np.stack([T[:,12:16],H[:,12:16]],axis=2)
    y=T[:,16:19].mean(1);amp=abs(motion).max(1)
    cold=~H[:,8:19].any(1);clean=M[:,11:19].all(1)&(amp<90)
    f=np.repeat(fold,960)
    res=pd.DataFrame(dict(fly=np.repeat(d.FILE.values,960),fold=f,date=np.repeat(d.DATE.values,960),
        period=np.tile(np.repeat(periods+1,120),30),second=np.tile(np.arange(120),240),
        actual=y,peak=amp,cold=cold,clean=clean))
    def grab(n):
        with gzip.open(out/n,'rt') as fh:return json.load(fh)
    base_book=grab('replay_models.json.gz');cor=grab('branch_models.json.gz')
    for b,g in zip(base_book,cor,strict=True):
        assert b['test']==g['test']
        sel=f==b['test']
        _,bm=restore(b['models']['heat'])
        yp=predict(bm,base[sel])[:,0];res.loc[sel,'base']=yp
        for tag,key,sign in [('motion','motion',1),('linear','motion_linear',1),('mirror','motion',-1)]:
            _,m=restore(g['models'][key])
            res.loc[sel,tag]=yp+predict(m,sign*motion[sel,:,None])[:,0]
    assert not res.isna().any().any()
    log={}
    for name,mask in [('all',amp>=0),('cold',cold),('turn',amp>=10),('cold_turn',cold&(amp>=10)),
                      ('clean_cold_turn',cold&clean&(amp>=10))]:
        sub=res[mask]
        err={k:(sub[k].values-sub.actual.values)**2 for k in ['motion','base','linear','mirror']}
        comp={k:interval(err['motion'],z,sub.fold.values) for k,z in err.items()}
        comp['by_fold']=[1-err['motion'][sub.fold==k].sum()/err['base'][sub.fold==k].sum() for k in sorted(set(sub.fold))]
        comp['n']=len(sub);comp['flies']=sub.fly.nunique()
        comp['rmse']={k:np.sqrt(v.mean()) for k,v in err.items()}
        print(name,comp['n'],comp['flies'],comp['base'],comp['by_fold'],comp['linear']['skill'])
        log[name]=comp
    save(out/'late.json',log)
    res.to_csv(out/'late_predictions.csv.gz',index=False,float_format='%.8g',compression=dict(method='gzip',mtime=0))
if __name__=='__main__':score(*map(Path,sys.argv[1:]))
