"""Separate tests for successive stages. No linkage of individual flies across recording cohorts."""
from pathlib import Path
import numpy as np,pandas as pd,itertools,sys,hashlib
from model import fit,predict,save_book
from inputs import save
def visual(root,out):
    d=pd.read_csv(root/'fly_means.csv')
    pair=['LPT49','LPT27']
    x=d[d.cell.isin(pair)].pivot_table(index='stim',columns='cell',values='dff')[pair]
    groups={'vertical':['up','down'],'yaw':['yawL','yawR'],'pitch':['pitchDown','pitchUp']}
    assert set(x.index)==set(sum(groups.values(),[]))
    q=d[d.cell.eq('DNa10')&d.stim.isin(x.index)].copy()
    assert not set(q.date)&set(d[d.cell.isin(pair)].date)
    q['block']=np.where(q.stim.isin(groups['vertical']),'vertical','rotation')
    days={k:i%3 for _,g in q.groupby('block') for i,k in enumerate(sorted(g.date.unique()))}
    fold=q.date.map(days).values
    Y=q[['dff','sum']].values
    sel=x.loc[q.stim].values
    rows=[];books=[]
    for name,axis in groups.items():
        hidden=q.stim.isin(axis).values
        for k in range(3):
            te=hidden&(fold==k)
            tr=(~hidden)&(fold==(k+1)%3);va=(~hidden)&(fold==(k+2)%3)
            assert not (set(q.date[te])&set(q.date[tr|va]) or set(q.stim[te])&set(q.stim[tr|va]))
            assert set(q.stim[te])==set(axis)
            r=dict(axis=name,fold=k,train=sorted(set(q.date[tr])),valid=sorted(set(q.date[va])),test=sorted(set(q.date[te])),models={})
            pred={'mean':np.tile(Y[tr].mean(0),(te.sum(),1))}
            for mode,ix in [('LPT49',[0]),('LPT27',[1]),('both',[0,1])]:
                # Recorded upstream response profile is available for the held-out stimulus.
                h=np.ascontiguousarray(sel[:,None,ix])
                m,l=fit(h,Y,tr,va,True)
                pred[mode]=predict(m,h[te]);pred[mode+'_linear']=predict(l,h[te])
                r['models'][mode]=[m,l]
            books.append(r)
            for mode,p in pred.items():
                table=pd.DataFrame(np.c_[Y[te],p],columns=['dff','wing','pred_dff','pred_wing'])
                table['stim']=q.stim.values[te]
                for key,g in table.groupby('stim'):
                    rows.append(dict(axis=name,fold=k,stim=key,mode=mode,n=len(g),**g.mean(numeric_only=True).to_dict()))
    table=pd.DataFrame(rows);table.to_csv(out/'visual.csv',index=False)
    log={}
    for name,g in table.groupby('mode'):
        a=g[['dff','wing']].values;b=g[['pred_dff','pred_wing']].values
        log[name]=dict(rmse=np.sqrt(np.mean((a-b)**2,0)),sign=(a*b>0).sum(0),
             by_axis={k:np.sqrt(np.mean((a[g.axis.eq(k)]-b[g.axis.eq(k)])**2,0)) for k in groups})
    save_book(out/'visual_models.json.gz',books)
    print('held out response pairs',[(k,np.round(v['rmse'],3)) for k,v in log.items()])
    return log
def altitude(root,out):
    d=pd.read_csv(root/'flight.csv.gz');d=d[d.keep].reset_index(drop=True)
    # Raw date-pair transfer of arm-specific mean on-sham effects. Split by dates, not windows.
    d['active']=d.arm.eq('CsChrimson').astype(int);d['on']=d.exposure.eq(100).astype(int)
    assert set(d.exposure)=={0,100} and d.obj_id_unique.is_unique
    unique=sorted(d.day.unique());assert len(unique)==4
    d['fold']=d.day.map({k:i%2 for i,k in enumerate(unique)})
    assert d.groupby(['fold','arm']).day.nunique().eq(1).all()
    measured=d.groupby(['fold','active','on'])[['change_cm','pre_cm']].mean()
    def diff(k,axis):
        f=measured.loc[k,axis].unstack()
        return float((f.loc[1,1]-f.loc[1,0])-(f.loc[0,1]-f.loc[0,0]))
    effects=[diff(k,'change_cm') for k in range(2)]
    for k in range(2):
        tr=d.fold.ne(k);te=~tr
        assert not set(d.day[tr])&set(d.day[te])
        m=d[tr].groupby(['active','on']).change_cm.mean()
        d.loc[te,'with_interaction']=m.reindex(pd.MultiIndex.from_frame(d.loc[te,['active','on']])).values
        q=m.unstack()
        d.loc[te,'additive']=q.mean(1).loc[d.active[te]].values+q.mean(0).loc[d.on[te]].values-q.to_numpy().mean()
    d.to_csv(out/'altitude.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    score={k:float(np.sqrt((d.change_cm-d[k]).pow(2).groupby([d.fold,d.active,d.on]).mean().mean())) for k in ['with_interaction','additive']}
    r=dict(n=len(d),effects_cm=effects,pre_cm=[diff(k,'pre_cm') for k in range(2)],
           transfer_abs_error=abs(effects[0]-effects[1]),balanced_movie_rmse=score)
    print('altitude',r)
    return r
if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    checks=__import__('json').loads(Path('../../audit.json').read_text())['sha256']
    for p in ['fly_means.csv','flight.csv.gz']:assert hashlib.sha256((root/p).read_bytes()).hexdigest()==checks[p]
    save(out/'stages.json',dict(visual=visual(root,out),altitude=altitude(root,out)))
