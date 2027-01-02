"""No intervention outcome is used to weight a path. Full sensor-to-muscle activity is unavailable."""
import sys,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
from model import fit,predict,save_book
from inputs import save
from data import BODY
def wrap(z):return (z+180)%360-180
def cvsplit(d,allowed):
    val=[]
    for name,z in d[allowed].groupby('arm'):
        cnt=z.session.value_counts()
        if len(cnt)>=2:
            chosen=(cnt-.2*len(z)).abs().sort_values(kind='stable').index[0]
            val.append(chosen)
    valid=d.session.isin(val).values&allowed;train=allowed&~valid
    assert set(d.arm[train])==set(d.arm[allowed]) and valid.any()
    return train,valid
def responses(d):
    day=d.groupby(['action','arm','session'])[['total_roll','total_pitch','total_yaw','stroke_change']].mean().reset_index()
    return day
def analyze(out):
    d=pd.read_csv(out/'angles.csv.gz')
    day=responses(d);day.to_csv(out/'responses.csv',index=False)
    a=json.loads((out/'census.json').read_text());arms=a['order']
    K=np.array(a['similarity']);n=len(d)
    h=d[[f'x{j}_{i}' for j in range(3) for i in range(6)]].values.copy(order='C').reshape(n,3,6)
    y=d[['future_'+k for k in BODY]].values
    trial=[];books=[];active=d.action.eq('CsChrimson').values
    perms=list(itertools.permutations(range(3)))
    for j,label in enumerate(arms+['activation']):
        te=((d.arm==label).values&~active) if j<3 else active
        allowed=~active&~te&~d.session.isin(d.session[te]).values
        tr,va=cvsplit(d,allowed)
        assert not set(d.session[te])&set(d.session[tr|va])
        assert not set(d.unique_body[te])&set(d.unique_body[tr|va])
        if j<3:assert not d.arm[tr|va].eq(label).any()
        rec=dict(test=label,train=sorted(set(d.session[tr])),valid=sorted(set(d.session[va])),held=sorted(set(d.session[te])),models={})
        pred={'rate':wrap(h[te,-1,:3]*4.5),'zero':np.zeros_like(y[te])}
        for name,x in [('body',h[:,:,:3]),('wing_body',h[:,:,:5]),('full',h)]:
            m,lin=fit(np.ascontiguousarray(x),y,tr,va,True)
            pred[name]=wrap(predict(m,x[te]));rec['models'][name]=m
            if name=='full':
                rec['models']['linear']=lin;pred['linear']=wrap(predict(lin,x[te]))
                if j<3:
                    # Residual means conditional on each observed perturbation, equalised over dates.
                    errs=wrap(y[tr]-predict(m,x[tr]))
                    e=pd.DataFrame(errs,columns=BODY);e['session']=d.session.values[tr];e['arm']=d.arm.values[tr]
                    e=e.groupby(['arm','session'])[BODY].mean().groupby('arm').mean()
                    idx=[k for k in range(3) if k!=j]
                    residual=e.loc[[arms[k] for k in idx]].values
                    pred['uniform']=wrap(pred[name]+residual.mean(0))
                    rec['residuals']=residual
                    for l,p in enumerate(perms):
                        w=K[p[j],[p[k] for k in idx]];assert w.sum()>0
                        pred['map'+str(l)]=wrap(pred[name]+w@residual/w.sum())
        books.append(rec)
        block=d.loc[te,['id','arm','session','action']].copy();block['test']=label
        for name,v in dict(actual=y[te],**pred).items():
            for q,ax in enumerate(BODY):block[name+'_'+ax]=v[:,q]
        trial.append(block)
    save_book(out/'rotation_models.json.gz',books)
    table=pd.concat(trial,ignore_index=True)
    table.to_csv(out/'rotation_predictions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    assert table.id.is_unique
    def score(d):
        r={}
        for k in ['zero','rate','body','wing_body','full','linear','uniform']+['map'+str(i) for i in range(6)]:
            z=wrap(d[[k+'_'+a for a in BODY]].values-d[['actual_'+a for a in BODY]].values)
            if np.isnan(z).all():continue
            assert np.isfinite(z).all()
            mse=pd.DataFrame(z*z,columns=BODY)
            mse['test']=d.test.values;mse['session']=d.session.values
            armscore=mse.groupby(['test','session'])[BODY].mean().groupby('test').mean()
            r[k]=np.sqrt(armscore.mean().values)
        return r
    scores={k:score(v) for k,v in table.groupby('test')}
    scores['inhibition']=score(table[table.test.ne('activation')])
    m=scores['inhibition'];loss=np.array([np.mean(m['map'+str(i)]**2) for i in range(6)])
    result=dict(axes=BODY,rmse=scores,permutations=perms,perm_mse=loss,true_rank=int((loss<=loss[0]+1e-12).sum()),
                uniform_mse=float((m['uniform']**2).mean()),full_mse=float((m['full']**2).mean()),
                n=table.test.value_counts().to_dict(),terms={r['test']:r['models']['full']['terms'] for r in books})
    save(out/'rotations.json',result)
    print(result['n'],result['terms']);print(pd.DataFrame(m,index=BODY).T.round(4))
    print('inhibition rank',result['true_rank'],loss)
    for k in scores:print(k,{q:np.round(s,3).tolist() for q,s in scores[k].items() if q in ['rate','full','uniform','map0']})
if __name__=='__main__':analyze(Path(sys.argv[1]))
