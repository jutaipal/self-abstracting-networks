"""Two additional tests. Keep free motor and tethered visual cohorts independent."""
from model import fit,predict,interval,save_book,masks
from inputs import save
from inspect_flight import PAIR
import numpy as np,pandas as pd,sys
from pathlib import Path

def motor(folder,out):
    d=pd.read_csv(folder/'motor.csv.gz')
    z=d[['v'+str(i) for i in range(38)]].to_numpy()
    assert len(z)==1152
    v,pre,post,y=np.split(z,[6,19,32],axis=1)
    # Condition on driver as well as pre-stimulus rates and wing profile.
    identity=pd.get_dummies(d.driver,dtype=float).values
    axes=['X','Y','Z','roll','pitch','yaw']
    x=np.c_[post-pre,pre,v,identity]
    base=np.c_[v,pre,identity]
    # Give equal term-search access to all 3 angle types, period and 2 main body rates.
    order=[0,4,8,12,30,29]+[i for i in range(x.shape[1]) if i not in [0,4,8,12,30,29]]
    x=x[:,order]
    outputs={k:np.full_like(y,np.nan) for k in ['rates','before','matched','linear','swapped']}
    books=[];null={};rng=np.random.default_rng(270614)
    for label,tr,va,te in masks(d.session.values,d.source.values,270613):
        b=dict(test=str(label),train=d.id[tr].tolist(),val=d.id[va].tolist(),ids=d.id[te].tolist(),models={})
        for name,h in [('rates',np.c_[v,identity]),('before',base),('matched',x)]:
            a=h[:,None,:]
            m,lin=fit(a,y,tr,va,True)
            b['models'][name]=m
            outputs[name][te]=predict(m,a[te])
            if name=='matched':
                b['models']['linear']=lin
                outputs['linear'][te]=predict(lin,a[te])
                # Keep each session, driver and pre-window intact. Randomly reassign
                # complete wing changes within the same session at test only.
                perms=[];idx=np.flatnonzero(te)
                strata=[np.flatnonzero((d.session==key).values) for key in np.unique(d.session[te])]
                assert all(d.driver.iloc[g].nunique()==1 for g in strata)
                for j in range(199):
                    perm=np.arange(len(d))
                    for g in strata:perm[g]=rng.permutation(g)
                    false=np.c_[(post-pre)[perm],pre,v,identity][:,order]
                    p=predict(m,false[te,None,:])
                    if j==0:outputs['swapped'][te]=p
                    perms.append(((p-y[te])**2).sum(0))
                null[str(label)]=np.stack(perms)
        books.append(b)
    table=d[['id','session','driver','source']].copy()
    for k,z in dict(actual=y,**outputs).items():
        assert np.isfinite(z).all()
        for i,ax in enumerate(axes):table[k+'_'+ax]=z[:,i]
    table.to_csv(out/'motor_predictions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    save_book(out/'motor_models.json.gz',books)
    summary={}
    for source in ['all','activation','silencing']:
        ids=np.ones(len(d),bool) if source=='all' else (d.source==source).values
        nsh=sum(null.values()) if source=='all' else null[source]
        report={}
        for i,ax in enumerate(axes):
            sq={k:(p[ids,i]-y[ids,i])**2 for k,p in outputs.items()}
            report[ax]={k:dict(rmse=np.sqrt(w.mean()),q95=np.sqrt(np.quantile(w,.95)),
                        **interval(sq['matched'],w,d.session.values[ids])) for k,w in sq.items()}
            report[ax]['shuffle']=dict(fraction=(1+int((nsh[:,i]<=sq['matched'].sum()).sum()))/200,
                         skill=1-sq['matched'].sum()/nsh[:,i].mean())
        summary[source]=report
        print('motor',source,'vs before',np.round([a['before']['skill'] for a in report.values()],3),
              'vs swap',np.round([a['shuffle']['skill'] for a in report.values()],3),flush=True)
    save(out/'motor_scores.json',summary)

def visual(folder,out):
    d=pd.read_csv(folder/'visual.csv.gz')
    names=['left_amp','right_amp','x_pos','y_pos','wb_freq','b1','b2','b3','i1','iii1','iii3','hg1','hg2','hg3','hg4','iii24']
    a=d[names].values.reshape(-1,201,len(names))
    info=d.iloc[::201].reset_index(drop=True)
    assert np.array_equal(np.repeat(info.fly.values,201),d.fly.values)
    # 12 disjoint 200 ms windows per trial around fixation initiation.
    origins=np.arange(56,152,8)
    h=np.stack([a[:,i-3:i+1] for i in origins],1).reshape(-1,4,len(names))
    y=a[:,origins+4,:2].reshape(-1,2)
    group=np.repeat(info.fly.values,len(origins))
    # All 4 independent bilateral modes of shared muscle labels, no spatial grouping.
    with np.load('../../results/wing12.npz') as z:
        maps=np.stack([z['transfer'][[list(z['dst']).index(i) for i in PAIR[n]]].reshape(-1) for n in names[5:9]])
    U,s,_=np.linalg.svd(maps,full_matrices=False)
    assert len(s)==4 and s[-1]>0
    rng=np.random.default_rng(270615)
    Q=np.linalg.qr(rng.normal(size=(4,4)))[0]
    # Keep every muscle channel for all three changes of basis.
    def basis(rotation):
        f=h[:,:,5:9]@rotation
        np.testing.assert_allclose(f@rotation.T,h[:,:,5:9],atol=1e-12)
        return np.concatenate([f,h[:,:,:5],h[:,:,9:]],axis=2)
    views={'wings':h[:,:,[0,1,4]],'visual':h[:,:,:5],'calcium':np.concatenate([h[:,:,5:9],h[:,:,:5],h[:,:,9:]],axis=2),
           'connectome':basis(U),'rotation':basis(Q),'no_display':np.concatenate([h[:,:,5:9],h[:,:,[0,1,4]],h[:,:,9:]],axis=2)}
    book=[];outputs={k:np.full_like(y,np.nan) for k in list(views)+['linear']}
    for condition,tr,va,te in masks(group,np.repeat(info.condition.values,len(origins)),270616):
        b=dict(test=str(condition),train=np.unique(group[tr]),valid=np.unique(group[va]),flies=np.unique(group[te]),models={})
        for k,x in views.items():
            m,l=fit(x,y,tr,va,k in ('calcium','connectome'))
            outputs[k][te]=predict(m,x[te]);b['models'][k]=m
            if k=='calcium':
                outputs['linear'][te]=predict(l,x[te]);b['models']['linear']=l
        print('tethered',condition,'test flies',len(b['flies']),flush=True)
        book.append(b)
    save_book(out/'visual_models.json.gz',dict(U=U,Q=Q,s=s,models=book))
    table=info[['condition','fly','trial']].iloc[np.repeat(np.arange(len(info)),len(origins))].reset_index(drop=True)
    table['origin']=np.tile(origins,len(info))
    for k,z in dict(actual=y,**outputs).items():
        assert np.isfinite(z).all()
        table[k+'_L']=z[:,0];table[k+'_R']=z[:,1]
    table.to_csv(out/'visual_predictions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    results={}
    for tag,contrast in [('L',[1,0]),('R',[0,1]),('LminusR',[1,-1])]:
        loss={k:((p-y)@contrast)**2 for k,p in outputs.items()}
        results[tag]={k:{j:dict(rmse=np.sqrt(t.mean()),**interval(loss[k],t,group)) for j,t in loss.items()}
                     for k in ['visual','calcium','connectome']}
        print(tag,'visual vs wing',results[tag]['visual']['wings']['skill'],'all vs visual',results[tag]['calcium']['visual']['skill'],
              'graph vs raw',results[tag]['connectome']['calcium']['skill'],flush=True)
    save(out/'visual_scores.json',results)
if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:])
    motor(root,dest)
    visual(root,dest)
