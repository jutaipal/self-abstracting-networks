"""Blind temporal generalisation across larvae, receptor identities and time."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from engine import Bank,metrics,bootstrap,fit,predict,linear
from fly_data import load_fly
SEED=270202
GROUPS=[['35a','59a','22c'],['13a','45a','67b'],['47a','85c','1a']]
DT=.03203
TRAIN=slice(600,3000)
VALID=slice(3400,4400)
TEST=slice(4800,6500)
CAL=slice(600,1700)
def delay(w):
    return lambda x: np.pad(x[:-w],(w,0))
def box(w):
    return lambda x: lfilter(np.ones(w)/w,[1.],x)
def scale(p,y):
    # Only the early non-evaluation prefix of a new trial is used here.
    a=p[CAL];b=y[:,CAL]
    z=a-a.mean()
    gain=(b@z)/(z@z) if z@z>1e-15 else np.zeros(len(b))
    intercept=b.mean(1)-gain*a.mean()
    return intercept[:,None]+gain[:,None]*p[TEST],gain,intercept
def cor(y,p):
    a=y-y.mean(1,keepdims=True);b=p-p.mean(1,keepdims=True)
    return (a*b).sum(1)/np.maximum(1e-15,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
def run(raw,dest):
    d,s=load_fly(raw)
    grid=.16+np.arange(6700)*DT
    def sample(t,v):
        assert np.all(np.diff(t)>0) and t[0]<=grid[0] and t[-1]>=grid[-1] and np.isfinite(v).all()
        return np.interp(grid,t,v)
    yy=np.stack([sample(t,v) for t,v in zip(d.t,d.s)])
    u,v=(sample(*s[k]) for k in ['mseq_exp','inverse_mseq_exp'])
    assert d.exp_id.nunique()==len(d) and d.groupby('animal_id').ORN.nunique().max()==1
    assert VALID.start-TRAIN.stop>384 and TEST.start-VALID.stop>384 and TEST.start-CAL.stop>384
    temporal={**{'avg'+str(w):(1,box(w)) for w in [4,16,64,128]},
              **{'lag'+str(w):(1,delay(w)) for w in [8,32]},
              'root':(1,lambda x:np.sqrt(np.maximum(x,0))),'product':(2,np.multiply)}
    bank=Bank(temporal)
    a=bank.features(u)
    b=bank.features(v)
    def fir(x):
        return np.lib.stride_tricks.sliding_window_view(np.pad(x,(384,0)),385)[:,::-1]
    train_fir= fir(u);test_fir=fir(v)
    allowed={'full':lambda o:True,'instant':lambda o:not any(n.startswith(('avg','lag')) for n in o),
       'one_op':lambda o:len(o)<=1,'no_average':lambda o:not any(n.startswith('avg') for n in o),
       'no_delay':lambda o:not any(n.startswith('lag') for n in o),
       'linear':lambda o:not set(o)&{'product','root'},'no_root':lambda o:'root' not in o,
       'no_product':lambda o:'product' not in o}
    d['fold']=d.ORN.map({key:j for j,r in enumerate(GROUPS) for key in r})
    assert d.fold.notna().all()
    md=d.stim=='mseq_exp'
    hist=[];records=[];rawpred={};calpred={};order=[];curves=[]
    def mean_by_animal(ix):
        return np.mean([yy[ix&(d.animal_id==q)].mean(0) for q in d.loc[ix,'animal_id'].unique()],axis=0)
    for j in range(3):
        tr=md&(d.fold==(j+2)%3);va=md&(d.fold==(j+1)%3);te=(~md)&(d.fold==j)
        for key in ['animal_id','ORN','exp_id']:
            sets=[set(d.loc[ix,key]) for ix in (tr,va,te)]
            assert sum(map(len,sets))==len(set.union(*sets))
        y=mean_by_animal(tr);yv=mean_by_animal(va)
        ms=fit(a[TRAIN],y[TRAIN],a[VALID],yv[VALID],bank,allowed)
        candidates={k:predict(b,m) for k,m in ms.items()}
        candidates['mean']=np.full(len(grid),y[TRAIN].mean())
        candidates['FIR'],fir_model=linear(train_fir[TRAIN],y[TRAIN],train_fir[VALID],yv[VALID],test_fir,penalties=(.0001,.01,.1,1.,10.,100.))
        m=ms['full'];replay=None
        if m['index']:
            replay,z=bank.replay(m,v)
            np.testing.assert_allclose(z,b[:,m['index']],rtol=1e-10,atol=1e-10)
        hist.append(dict(fold=j,n_train=int(tr.sum()),n_valid=int(va.sum()),n_test=int(te.sum()),
                         program=replay,models=ms,FIR=fir_model))
        print('fold',j,m['terms'],flush=True)
        order.extend(d.index[te].tolist());obs=yy[te,TEST]
        stats=d.loc[te,['animal_id','exp_id','odor','concentration','ORN','fold']].to_dict('records')
        for label,p in candidates.items():
            pred=np.broadcast_to(p[TEST],obs.shape)
            adjust,gain,icpt=scale(p,yy[te])
            rawpred.setdefault(label,[]).append(pred)
            calpred.setdefault(label,[]).append(adjust)
            r=cor(obs,pred)
            for k,row in enumerate(stats):
                row[label+'_r']=r[k]
                row[label+'_mse']=np.mean((pred[k]-obs[k])**2)
                row[label+'_adjusted_mse']=np.mean((adjust[k]-obs[k])**2)
                row[label+'_gain']=gain[k];row[label+'_offset']=icpt[k]
        records+=stats
        curves.append(pd.DataFrame(dict(fold=j,time=grid[TEST],stimulus=v[TEST],**{k:p[TEST] for k,p in candidates.items()})))
    assert sorted(order)==d.index[~md].tolist()
    actual=yy[order,TEST];animals=d.loc[order,'animal_id'].to_numpy()
    stat=pd.DataFrame(records)
    stat.to_csv(dest/'fly_trials.csv',index=False,float_format='%.11g')
    pd.concat(curves).to_csv(dest/'fly_curves.csv.gz',index=False,float_format='%.9g',compression={'method':'gzip','mtime':0})
    q=stat.groupby('animal_id').mean(numeric_only=True)
    def collect(pred):
        p={k:np.concatenate(v) for k,v in pred.items()}
        scores={k:metrics(actual,v) for k,v in p.items()}
        def loss(z):return np.mean((z-actual)**2,axis=1)
        comp={}
        for k,v in p.items():
            if k=='full':continue
            # One paired mean squared error per animal, irrespective of trace count.
            dif=pd.Series(loss(v)-loss(p['full'])).groupby(animals).mean().to_numpy()
            idx=np.random.default_rng(SEED).integers(len(dif),size=(2000,len(dif)))
            lo,hi=np.quantile(dif[idx].mean(1),[.025,.975])
            comp[k]=dict(gain=float(dif.mean()),lo=float(lo),hi=float(hi))
        return dict(metrics=scores,paired=comp)
    # A common circular shift preserves dependence across experiments and all
    # autocorrelations within each periodic test interval. No iid time-point test.
    pp=np.concatenate(rawpred['full']);z=pp-pp.mean(1,keepdims=True);w=actual-actual.mean(1,keepdims=True)
    cross=np.fft.irfft(np.fft.rfft(w)*np.conj(np.fft.rfft(z)),n=w.shape[1],axis=1)
    cross/=np.maximum(1e-15,np.linalg.norm(w,axis=1)*np.linalg.norm(z,axis=1))[:,None]
    np.testing.assert_allclose(cross[:,0],stat.full_r,atol=1e-12)
    null=pd.DataFrame(cross).groupby(animals).mean().mean(0).to_numpy()
    pd.DataFrame(dict(shift=np.arange(len(null)),animal_mean_r=null)).to_csv(dest/'fly_shifts.csv',index=False)
    comparisons={}
    for tag in rawpred:
        r_difference=(q.full_r-q[tag+'_r']).values
        ix=np.random.default_rng(SEED).integers(len(r_difference),size=(2000,len(r_difference)))
        lo,hi=np.quantile(r_difference[ix].mean(1),[.025,.975])
        comparisons[tag]=dict(animal_mean_r=float(q[tag+'_r'].mean()),r_gain=float(r_difference.mean()),low=float(lo),high=float(hi))
    report=dict(seed=SEED,records=len(d),animals=d.animal_id.nunique(),test_records=len(order),
          test_animals=len(q),receptors=d.ORN.nunique(),stimulus_r=float(np.corrcoef(u[300:6500],v[300:6500])[0,1]),
          dt=DT,steps=[(z.start,z.stop) for z in (TRAIN,VALID,TEST,CAL)],groups=GROUPS,
          mean_correlations=comparisons,synchronous_shift_fraction=float(np.mean(null>=null[0]-1e-12)),
          blind=collect(rawpred),prefix_adjusted=collect(calpred),attempts=bank.attempts,candidates=len(bank.terms),history=hist)
    print('r',comparisons,'blind',report['blind']['metrics']['full'],'adjusted',report['prefix_adjusted']['metrics']['full'],flush=True)
    (dest/'fly.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
