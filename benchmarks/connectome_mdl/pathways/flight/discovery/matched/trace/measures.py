"""Independent neural and behavioural checks using the Caltech archive's CSVs."""
from pathlib import Path
import zipfile,sys
import numpy as np,pandas as pd
from extract import check
from inputs import save
def flights(folder,out):
    check(folder/'free_flight.zip','2fcd8104007d4f6d1e0a5cb103ca2ce7')
    z=zipfile.ZipFile(folder/'free_flight.zip');frames=[]
    for n in sorted(z.namelist()):
        if not n.endswith('csv'):continue
        a=pd.read_csv(z.open(n),usecols=['obj_id_unique','time stamp','duration','z','xvel','yvel','zvel'])
        q=a.assign(speed=np.hypot(a.xvel,a.yvel),vertical=a.zvel.abs()).groupby('obj_id_unique')
        b=q.agg(first=('time stamp','min'),last=('time stamp','max'),ground=('speed','max'),
                vertical=('vertical','max'),exposure=('duration','first'))
        assert q.duration.nunique().max()==1
        for t in [-200,0,200,500,1000]:
            b[str(t)]=a[a['time stamp']==t].groupby('obj_id_unique').z.first()
        b['keep']=(b['first']<=-200)&(b['last']>=1000)&(b.ground<=2)&(b.vertical<=2)&b['0'].notna()&b['1000'].notna()
        b['day']=n.split('/')[-1][:8];b['arm']=n.split('/')[1]
        b['change_cm']=100*(b['1000']-b['0']);b['pre_cm']=100*(b['0']-b['-200'])
        frames.append(b)
    allrows=pd.concat(frames);assert allrows.index.is_unique
    good=allrows[allrows.keep]
    stats=[]
    for (arm,day),t in good.groupby(['arm','day']):
        row=dict(arm=arm,day=day)
        for var in ['change_cm','pre_cm']:
            r=t.groupby('exposure')[var].mean()
            row[var]=float(r[100]-r[0]);row['sham_'+var]=r[0];row['on_'+var]=r[100]
        row['on']=int((t.exposure==100).sum());row['sham']=int((t.exposure==0).sum())
        stats.append(row)
    def diff(k):
        v=pd.DataFrame(stats).groupby('arm')[k].mean()
        return float(v['CsChrimson']-v['EV'])
    s=dict(total=len(allrows),retained=len(good),days=stats,equal_day_effect_cm=diff('change_cm'),baseline_effect_cm=diff('pre_cm'))
    print(s,flush=True)
    allrows.to_csv(out/'flight.csv.gz',compression=dict(method='gzip',mtime=0))
    save(out/'flight.json',s)
def image(folder,out):
    check(folder/'2p.zip','e87f147b85bb860c5a37312ffcf79fc7')
    z=zipfile.ZipFile(folder/'2p.zip')
    patterns={'LPT27/panel':[-3,3,-2,2,-5.5,5.5],'LPT49/panel':[-3,3,-2,2,-5.5,5.5],
              'DNa10/panel':[-2.5,2.5,-2,2,-1.5,1.5,-3,3],'DNa10/translation_up_down':[-5.5,5.5,-4,4,-3,3,-2,2,-1,1,6]}
    labels=['yawL','yawR','pitchUp','pitchDown']
    rows=[]
    for key,volts in patterns.items():
        names=labels+(['rollR','rollL','regressive','progressive'] if key=='DNa10/panel' else ['up','down'])
        names+=['up75','down75','up37','down37','up25','down25','up12','down12','static']
        def table(which):
            file=next(f for f in z.namelist() if key+'/' in f and f.endswith(which+'_combined.csv'))
            return pd.read_csv(z.open(file))
        stim=table('AIMeanFrames');signal=table('dFF')
        if 'up_down' in key:names=names[4:]
        if 'dFF' not in signal:signal['dFF']=(signal.dFF_left+signal.dFF_right)*.5
        cols=['date','fly_id','trial_num']
        a=stim.groupby(cols);b=signal.groupby(cols)
        assert set(a.groups)==set(b.groups)
        for (date,fly,trial),x in a:
            y=b.get_group((date,fly,trial))
            t=x.timeVec.to_numpy();s=y.frameTimes.to_numpy()
            assert np.all(np.diff(t)>0) and np.all(np.diff(s)>0)
            v=x.AuxPhidgAO1.to_numpy()
            vals=[(s,y.dFF.to_numpy()),(t,x.LW_filt.to_numpy()),(t,x.RW_filt.to_numpy())]
            for target,label in zip(volts,names):
                ok=abs(v-target)<.19
                starts,stops=np.where(np.diff(np.r_[0,ok,0])==1)[0],np.where(np.diff(np.r_[0,ok,0])==-1)[0]-1
                for i,j in zip(starts,stops):
                    lo=t[i];hi=t[j]
                    if hi-lo<2.5 or hi-lo>3.5:continue
                    stable=(x.aux_kinefly_filt.values[(t>=lo-.5)&(t<hi+1)]>=.14).all()
                    clear=(x.air_puff.values[(t>=lo-1.5)&(t<hi+1)]<=2).all()
                    row=dict(cell=key.split('/')[0],protocol=key.split('/')[1],date=date,fly=fly,
                             trial=trial,stim=label,command=target,start=lo,end=hi,flight=stable,clear=clear)
                    for name,(clock,value) in zip(['dff','left','right'],vals):
                        base=value[(clock>=lo-.5)&(clock<lo)]
                        cond=value[(clock>=lo)&(clock<hi)]
                        row[name]=(cond.mean()-base.mean()) if len(base)>1 and len(cond)>2 else np.nan
                    rows.append(row)
    d=pd.DataFrame(rows)
    d['keep']=d.clear&d.flight&np.isfinite(d[['dff','left','right']]).all(axis=1)
    d['sum']=d.left+d.right;d['asym']=d.left-d.right
    d.to_csv(out/'imaging.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    cell=d[d.keep].groupby(['cell','date','fly','stim'])[['dff','sum','asym']].mean().reset_index()
    cell.to_csv(out/'fly_means.csv',index=False)
    print(d.groupby(['cell','protocol']).keep.agg(['size','sum']))
    print(cell.groupby(['cell','stim']).agg(n=('dff','size'),signal=('dff','mean'),wing=('sum','mean')).round(3).to_string())
if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    flights(root,out);image(root,out)
