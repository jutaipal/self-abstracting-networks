"""Independent prediction-only scorer for frozen EB decisions."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import Study
from score import perf

def assess(root,frozen,dest):
    dest.mkdir(exist_ok=True,parents=True)
    for line in (frozen/'predictions.sha256').read_text().splitlines():
        h,file=line.split()
        assert hashlib.sha256((frozen/file).read_bytes()).hexdigest()==h
    studies={k:Study(root,'EB',k) for k in (0,1)}
    decisions=json.loads((frozen/'decisions.json').read_text())
    assert len(decisions)==18
    rows=[];choices=[];features=[]
    for row in decisions:
        arm=row['arm']
        s=studies[int(arm=='strict')]
        m=row['m'];k=row['k']
        tr,te=s.split(k)
        assert row['test']==te.tolist()
        assert sorted(row['train']+row['screen']+row['confirm'])==tr.tolist()
        assert s.days[te[0]]==row['day']
        X,ids=s.panels('gate'+str(k),row['train'])
        assert ids.tolist()==row['panel']
        R=s.centred(row['train'],X)
        for i in te:
            y=R[i][1-m]
            with np.load(frozen/(row['tag']+f'_{i}.npz')) as P:
                assert np.array_equal(P['cells'],s.cells[i])
                b=P['one'];sc=P['sc'];full=P['full']
            base=np.mean((y-b)**2)
            delta=np.mean((y-b)**2-(y-sc)**2,axis=0)
            features.extend([[row['tag'],s.names[i],feature,v] for feature,v in zip(ids[1-m],delta)])
            for name,p in [('one',b),('sc',sc),('full',full)]:
                e=y-p
                rev=b-(y-b)
                neg=y<=-1
                pos=y>=.5
                metrics=perf(y,p)
                rows.append(dict(arm=arm,tag=row['tag'],day=row['day'],library=s.names[i],
                    direction=row['direction'],model=name,**metrics,mse=np.mean(e**2),
                    gain=1-np.mean(e**2)/base,neg_inv=np.mean(p[neg]>=0),pos_inv=np.mean(p[pos]<=0),
                    reversed_gain=1-np.mean((rev-p)**2)/base,weak_rmse=np.sqrt(np.mean(e[abs(y)<.5]**2)),
                    strong_rmse=np.sqrt(np.mean(e[abs(y)>2]**2)),sd_ratio=p.std()/y.std(),
                    sc_feature_wins=int(sum(delta>0)),cells=len(y)))
        choices.append(dict(tag=row['tag'],arm=arm,day=row['day'],direction=row['direction'],
               **row['choice'],screen_gain=row['screen_gain'],confirm_gain=row['confirm_gain'],
               screen_z=row['screen_z'],confirm_z=row['confirm_z'],p=row['p']))
    raw=pd.DataFrame(rows)
    choice=pd.DataFrame(choices)
    group=raw.groupby(['tag','model']).mean(numeric_only=True)
    results=[]
    for row in choices:
        tag=row['tag']
        a=group.loc[tag,'one'];s=group.loc[tag,'sc'];f=group.loc[tag,'full']
        for policy in ['native','drop_only','absolute','local','screen','sc','one','full']:
            yes=row.get(policy,policy in ['sc','full'])
            m=(f if policy=='full' else s) if yes else a
            results.append(dict(tag=tag,arm=row['arm'],day=row['day'],direction=row['direction'],policy=policy,
                accepted=int(yes),nonbenefit=int(yes and m.mse>=a.mse),delta_r2=m.r2-a.r2,
                delta_mse=a.mse-m.mse,delta_q99=m.q99-a.q99,delta_err3=m.err3-a.err3,
                delta_neg=m.neg_inv-a.neg_inv,delta_pos=m.pos_inv-a.pos_inv,**m.drop('day').to_dict()))
    res=pd.DataFrame(results)
    report=res.groupby(['arm','policy']).agg({'accepted':'sum','nonbenefit':'sum',
        **{k:'mean' for k in ['gain','r2','mae','delta_r2','delta_mse','delta_q99','delta_err3','delta_neg','reversed_gain']}})
    for n,z in [('libraries',raw),('choices',choice),('tasks',res),('policies',report.reset_index()),
                ('features',pd.DataFrame(features,columns=['tag','library','feature','mse_reduction']))]:
        z.to_csv(dest/(n+'.tsv'),index=False,sep='\t',float_format='%.10g')
    print(report.loc['primary'].to_string())
    print(res[(res.policy=='sc')&(res.arm=='primary')][['tag','gain','delta_r2','delta_neg','delta_q99','delta_err3']])
    print(raw[(raw.tag=='primary_0_1')][['library','model','r2','gain','neg_inv','q99','err3','reversed_gain']])
if __name__=='__main__':
    assess(*map(Path,sys.argv[1:4]))
