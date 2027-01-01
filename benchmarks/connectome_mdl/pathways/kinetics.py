"""Effective (not synaptic) signed leaky states on the existing response folds."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.optimize import nnls
from engine import Bank,fit,predict,metrics,linear
from fly import GROUPS,DT,delay,cor,load_fly
from worm_data import prepare
from larva import write
SEED=270302
def leak(ms):
    a=np.exp(-DT*1000/ms)
    return lambda x:lfilter([1-a],[1.,-a],x)
def fly(raw,dest):
    d,s=load_fly(raw)
    grid=.16+np.arange(6700)*DT
    def sample(t,v):
        assert np.all(np.diff(t)>0) and t[0]<=grid[0] and t[-1]>=grid[-1]
        return np.interp(grid,t,v)
    y=np.stack([sample(t,v) for t,v in zip(d.t,d.s)])
    u,v=(sample(*s[k]) for k in ['mseq_exp','inverse_mseq_exp'])
    windows=[(0,600,3000),(3000,3400,4400),(4400,4800,6500)]
    tau=[64,160,400,1000,2000]
    bank=Bank({**{'lp'+str(i):(1,leak(i)) for i in tau},'lag8':(1,delay(8)),'lag32':(1,delay(32)),'product':(2,np.multiply)})
    def fir(x):return np.lib.stride_tricks.sliding_window_view(np.pad(x,(384,0)),385)[:,::-1]
    def features(fn):return [fn(x[i:k])[j-i:] for x,(i,j,k) in zip([u,u,v],windows)]
    a,b,c=features(bank.features)
    fa,fb,fc=features(fir)
    restrict={'states':lambda o:True,'linear':lambda o:'product' not in o,
       'one_op':lambda o:len(o)<=1,'no_state':lambda o:not any(i.startswith('lp') for i in o),
       'no_delay':lambda o:not any(i.startswith('lag') for i in o)}
    folds=d.ORN.map({s:i for i,g in enumerate(GROUPS) for s in g})
    assert folds.notna().all()
    md=d.stim=='mseq_exp'
    assert set(d.stim)=={'mseq_exp','inverse_mseq_exp'}
    def response(ix,h):
        _,i,k=windows[h]
        return np.mean([y[ix&(d.animal_id==q),i:k].mean(0) for q in d.loc[ix,'animal_id'].unique()],axis=0)
    hist=[];meta=[];pred={};obs=[]
    for j in range(3):
        tr=md&(folds==(j+2)%3);va=md&(folds==(j+1)%3);te=(~md)&(folds==j)
        for key in ['animal_id','ORN','exp_id']:
            sets=[set(d.loc[ix,key]) for ix in (tr,va,te)]
            assert sum(map(len,sets))==len(set.union(*sets))
        h=response(tr,0);z=response(va,1)
        ms=fit(a,h,b,z,bank,restrict)
        m=ms['states'];ix=m['index']
        program=None
        if ix:
            program,numeric=bank.replay(m,v[4400:6500])
            np.testing.assert_allclose(numeric[400:],c[:,ix],rtol=1e-10,atol=1e-10)
        # A monotone refit on exactly the terms picked by the signed alternative.
        mu=a[:,ix].mean(0)
        pos=nnls(a[:,ix]-mu,h-h.mean())[0] if ix else np.zeros(0)
        pp={k:predict(c,o) for k,o in ms.items()}
        pp['monotone_refit']=h.mean()+(c[:,ix]-mu)@pos
        pp['FIR'],fm=linear(fa,h,fb,z,fc,penalties=(.0001,.01,.1,1.,10.,100.))
        hist.append(dict(fold=j,models=ms,program=program,monotone_coeff=pos,FIR=fm))
        sub=d.loc[te,['animal_id','exp_id','ORN']].copy()
        sub['fold']=j
        obs.append(y[te,4800:6500]);meta.append(sub)
        for label,p in pp.items():
            pred.setdefault(label,[]).append(p)
            sub[label]=cor(obs[-1],p[None,:])
    tab=pd.concat(meta,ignore_index=True)
    tab.to_csv(dest/'state_trials.csv',index=False)
    by=tab.groupby('animal_id')[list(pred)].mean()
    assert (len(tab),len(by))==(93,65)
    yr=np.vstack(obs)
    scores={}
    draw=np.random.default_rng(SEED).integers(len(by),size=(2000,len(by)))
    for k in pred:
        pr=np.stack(pred[k])[tab.fold.to_numpy()]
        delta=(by.states-by[k]).to_numpy()
        scores[k]=dict(animal_r=by[k].mean(),paired_r_gain=delta.mean(),
            conditional95=np.quantile(delta[draw].mean(1),[.025,.975]),**metrics(yr,pr))
    pp=np.stack(pred['states'])[tab.fold.to_numpy()]
    z=pp-pp.mean(1,keepdims=True);w=yr-yr.mean(1,keepdims=True)
    cross=np.fft.irfft(np.fft.rfft(w)*np.conj(np.fft.rfft(z)),n=w.shape[1],axis=1)
    cross/=np.maximum(1e-15,np.linalg.norm(w,axis=1)*np.linalg.norm(z,axis=1))[:,None]
    null=pd.DataFrame(cross).groupby(tab.animal_id).mean().mean(0).to_numpy()
    np.testing.assert_allclose(null[0],scores['states']['animal_r'],atol=1e-13)
    np.savetxt(dest/'shifts.tsv',null,fmt='%.12g')
    pd.DataFrame({f'{k}_{j}':v for k,ps in pred.items() for j,v in enumerate(ps)}).to_csv(dest/'predictions.csv.gz',index=False,
       compression={'method':'gzip','mtime':0},float_format='%.9g')
    write(dest/'states.json',dict(seed=SEED,dt=DT,tau_ms=tau,groups=GROUPS,windows=windows,candidates=len(bank.terms),
        animals=len(by),trials=len(tab),scores=scores,history=hist,shift_fraction=np.mean(null>=null[0]-1e-12)))
    print('fly',[(k,round(v['animal_r'],4),round(v['r2'],4)) for k,v in scores.items()],flush=True)
def worm(raw,dest):
    df,audit,c,g,names=prepare(raw)
    folds=json.loads(Path('../responses/results/worm.json').read_text())['class_fold']
    sf=df.stimulated_group.map(folds).to_numpy()
    tf=df.recorded_group.map(folds).to_numpy()
    assert np.isfinite(sf+tf).all()
    ix=df.source.to_numpy();iy=df.target.to_numpy();y=df['median'].to_numpy()
    norm=np.maximum((c+g).sum(1),1.)[:,None]
    grid=[];cols=[];eye=np.eye(len(c))
    # Integrated impulse at a separate, unknown recording gain. Stable by the absolute row sum.
    for chem in [-.9,-.5,-.1,0,.1,.5,.9]:
        for gap in [-.9,-.5,-.1,0,.1,.5,.9]:
            A=(chem*c+gap*g)/norm
            assert np.max(np.abs(A).sum(1))<=.9000000001
            sol=np.linalg.solve(eye-A,A)
            np.testing.assert_allclose(sol,A+A@sol,atol=1e-12)
            grid.append((chem,gap));cols.append(sol[ix,iy])
    X=np.stack(cols,axis=1)
    out=df[['stimulated','recorded','median']].copy()
    out['fold']=sf
    hist=[];tags={'signed':np.ones(len(grid),bool),'positive':np.min(grid,axis=1)>=0}
    for k in range(5):
        h=(k+1)%5;te=sf==k
        tr=(sf!=k)&(tf!=k)&(sf!=h)&(tf!=h);va=(sf==h)&(tf!=k)
        assert not np.any((sf[tr]==k)|(tf[tr]==k))
        mu=X[tr].mean(0);z=X[tr]-mu
        slope=np.maximum(0,(y[tr]-y[tr].mean())@z/np.maximum(1e-30,(z*z).sum(0)))
        bias=y[tr].mean()-slope*mu
        risk=((X[va]*slope+bias-y[va,None])**2).mean(0)
        rec=dict(fold=k,risk=risk)
        for tag,mask in tags.items():
            b=int(np.argmin(np.where(mask,risk,np.inf)))
            out.loc[te,tag]=X[te,b]*slope[b]+bias[b]
            rec[tag]=dict(chem_gap=grid[b],gain=slope[b],offset=bias[b])
        hist.append(rec)
    assert not out.isna().any().any()
    out.to_csv(dest/'worm_states.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    scores={tag:metrics(y,out[tag].to_numpy()) for tag in tags}
    write(dest/'worm_states.json',dict(audit=audit,grid=grid,history=hist,scores=scores))
    print('worm',scores,flush=True)
if __name__=='__main__':
    for fn in (fly,worm):fn(*map(Path,sys.argv[1:]))
