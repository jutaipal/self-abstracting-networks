"""Held-out yaw torque in yoked visual/heat replay, Brembs DFS binary archive."""
from pathlib import Path
import sys, hashlib
import numpy as np, pandas as pd
from model import fit, predict, interval, save_book
from inputs import save

def load(root):
    # TLEARN-E.PAS, Data record, ReadFile, WriteFile, ReplayMode.
    def read(f):
        files=[np.fromfile(root/(f+i+'.dta'),'<i2').reshape(6,2,1201) for i in 'abcde']
        return np.vstack(files)[:,:,1:].transpose(0,2,1).reshape(15,2400,2).astype(float)
    a,b=[pd.read_csv(root/(n+'_edited.txt'),sep=';') for n in ('lreplay','long')]
    assert len(a)==len(b)==30 and a.FILE.str[5:].equals(b.FILE.str[5:]) and a.HEAT.equals(b.HEAT)
    ri=[j for j,k in enumerate(a.columns[3:]) if k.startswith('tr')]
    assert ri==[2,3,5,6,8,9,11,12]
    t,d=[np.stack([read(f)[ri] for f in q.FILE]) for q in (a,b)]
    # Connect all pairs sharing either a donor or a recipient date.
    labels=np.arange(len(a)); dates=list(zip(a.DATE,b.DATE))
    for i,ds in enumerate(dates):
        for j,dt in enumerate(dates[:i]):
            if set(ds)&set(dt):labels[labels==labels[i]]=labels[j]
    _,fold=np.unique(labels,return_inverse=True)
    for k in set(fold):
        left=set(sum([list(ds) for i,ds in enumerate(dates) if fold[i]==k],[]))
        right=set(sum([list(ds) for i,ds in enumerate(dates) if fold[i]!=k],[]))
        assert left.isdisjoint(right)
    assert len(set(fold))>=4
    torque,pos=t.transpose(3,0,1,2)
    quadrant=np.where((abs(pos)<512)|(abs(pos)>1536),1,-1)
    hot=(quadrant*a.HEAT.values[:,None,None]>0).astype(float)
    error=abs(1-2*hot.mean(2)-a.iloc[:,np.array(ri)+3].values)
    assert error.max()<.01
    # Use the recipient's saved replay positions. Source code includes border repair.
    align=(t==d).mean(2)
    assert align[:,:,1].min()>.25 and align[:,:,0].max()<.025
    assert len({hashlib.sha256(p.tobytes()).hexdigest() for p in pos.reshape(-1,2400)})==240
    log=dict(samples=int(pos.size),periods=(np.array(ri)+1),max_pi_difference=error.max(),
             exact_replay_position=align[:,:,1].mean(),exact_torque=align[:,:,0].mean(),
             date_blocks=fold,dates=dates,ids=a.FILE.tolist())
    return torque,pos,hot,fold,a,log

def compute(root,out):
    torque,pos,hot,fold,a,log=load(root)
    # Separate one-second blocks. Last 4 samples at 0.20..0.35 s, next 3 at 0.40..0.50 s.
    def blocks(x):return x.reshape(-1,20)
    P=blocks(pos);T=blocks(torque);H=blocks(hot)
    signed=((np.diff(P,axis=1)+2048)%4096-2048)[:,3:7]*360/4096
    phase=P[:,4:8]*4*np.pi/4096
    h=np.stack((T[:,4:8],H[:,4:8],signed,np.sin(phase),np.cos(phase)),axis=2)
    y=T[:,8:11].mean(axis=1,keepdims=True)
    # Auxiliary audit subsets use only programmed exposures, never future torque.
    cold=np.max(H[:,:11],axis=1)==0
    turn=np.max(abs(signed),axis=1)>=10
    info=pd.DataFrame(dict(fly=np.repeat(a.FILE.values,960),date=np.repeat(a.DATE.values,960),
            fold=np.repeat(fold,960),period=np.tile(np.repeat(log['periods'],120),30),
            second=np.tile(np.arange(120),240),cold=cold,turn=turn,actual=y[:,0],last=T[:,7]))
    assign=info.fold.values
    outputs={name:np.full(len(y),np.nan) for name in ['own','heat','joint','linear','no_torque']}
    book=[]; rng=np.random.default_rng(270620)
    shifted=np.zeros(999)
    for k in range(fold.max()+1):
        te=assign==k;va=assign==((k+1)%(fold.max()+1));tr=~(te|va)
        rec=dict(test=k,models={})
        for name,idx in [('own',[0]),('heat',[0,1]),('joint',list(range(5))),('no_torque',[1,2,3,4])]:
            x=np.ascontiguousarray(h[:,:,idx])
            m,linear=fit(x,y,tr,va,True)
            outputs[name][te]=predict(m,x[te])[:,0]
            rec['models'][name]=[idx,m]
            if name=='joint':
                outputs['linear'][te]=predict(linear,x[te])[:,0]
                rec['models']['linear']=[idx,linear]
                # Circularly shift *whole* stimulus histories by whole seconds,
                # within each recipient and period, leaving torque intact.
                xs=x[te].reshape(-1,120,4,5);yt=y[te].reshape(-1,120)
                err=[]
                for s in range(120):
                    alt=xs.copy();alt[:,:,:,1:]=np.roll(xs[:,:,:,1:],s,axis=1)
                    yp=predict(m,alt.reshape(-1,4,5)).reshape(-1,120)
                    err.append(((yp-yt)**2).sum(1))
                err=np.stack(err)
                np.testing.assert_allclose(err[0].sum(),np.sum((outputs[name][te]-y[te,0])**2))
                offsets=rng.integers(0,120,(999,err.shape[1]))
                shifted+=err[offsets,np.arange(err.shape[1])].sum(axis=1)
        print('fold',k,tr.sum(),va.sum(),te.sum(),rec['models']['joint'][1]['terms'],flush=True)
        book.append(rec)
    for name,v in outputs.items():
        assert np.isfinite(v).all()
        info[name]=v
    info['zero']=0.
    log['scores']={}
    for tag,sub in [('all',np.ones(len(y),bool)),('cold',cold),('turn',turn),('cold_turn',cold&turn)]:
        loc=info[sub]
        errors={k:(loc[k].values-loc.actual.values)**2 for k in [*outputs,'last','zero']}
        sc={k:dict(rmse=v.mean()**.5,**interval(errors['joint'],v,loc.date.values)) for k,v in errors.items()}
        sc['sensory_vs_zero']=interval(errors['no_torque'],errors['zero'],loc.date.values)
        sc['n']=len(loc)
        sc['by_block']={str(i):1-errors['joint'][loc.fold==i].sum()/errors['heat'][loc.fold==i].sum() for i in set(loc.fold)}
        log['scores'][tag]=sc
        print(tag,len(loc),sc['heat'],sc['by_block'],flush=True)
    real=np.sum((outputs['joint']-y[:,0])**2)
    log['shift']=dict(skill=1-real/shifted.mean(),fraction=(1+int((shifted<=real).sum()))/1000,
                      mse=shifted/len(y))
    print('joint shift',log['shift']['skill'],log['shift']['fraction'])
    save(out/'replay.json',log)
    save_book(out/'replay_models.json.gz',book)
    info.to_csv(out/'replay_predictions.csv.gz',index=False,float_format='%.8g',compression=dict(method='gzip',mtime=0))

if __name__=='__main__':
    compute(*map(Path,sys.argv[1:]))
