"""Select stimuli only from graph-connected visual cells. Reveal DNa10 and wing means afterwards."""
from pathlib import Path
import itertools,sys
import numpy as np,pandas as pd
from inputs import save
from model import predict,fit,save_book
from synth import compile_program
def run(folder,out):
    table=pd.read_csv(out/'fly_means.csv')
    b=pd.read_feather(folder/'body-ann.feather',columns=['bodyId','type']).set_index('bodyId')
    a=pd.read_parquet(folder/'edges.parquet')
    nodes=['LPT27','LPT49']
    dn=a[a.post.isin(b.index[b.type=='DNa10'])]
    weights=dn.groupby(dn.pre.map(b.type)).n.sum().reindex(nodes).values
    assert (weights>0).all()
    # Only presynaptic cohorts enter this choice. These animals have no DNa10 recording here.
    upstream=table[table.cell.isin(nodes)].pivot_table(index='stim',columns='cell',values='dff')[nodes]
    assert upstream.shape==(6,2) and not upstream.isna().any().any()
    names=upstream.index.to_numpy()
    X=np.column_stack([np.ones(6),upstream.to_numpy()]);panels=[]
    for k in [1,2,3]:
        for s in itertools.combinations(range(6),k):
            g=X[list(s)];panels.append(dict(idx=list(s),probes=names[list(s)],rank=int(np.linalg.matrix_rank(g)),volume=float(abs(np.linalg.det(g))) if k==3 else 0))
    chosen=max(panels,key=lambda r:r['volume']);assert chosen['rank']==3
    print('frozen',chosen,flush=True)
    tr=np.array(chosen['idx']);te=np.setdiff1d(np.arange(6),tr)
    # Distinct imaging dates. Split within each DNa10 protocol to avoid confounding protocol and split.
    q=table[(table.cell=='DNa10')&table.stim.isin(names)].copy()
    q['regime']=np.where(q.stim.isin(['up','down']),'translation','rotation')
    mapping={day:i%3 for _,g in q.groupby('regime') for i,day in enumerate(sorted(g.date.unique()))}
    q['split']=q.date.map(mapping);q['id']=q.date.astype(str)+'_'+q.fly.astype(str)
    def get(which):return q[which].groupby('stim')[['dff','sum']].mean().reindex(names).values
    def linear(A,Y,idx):
        return A@np.linalg.lstsq(A[idx],Y[idx],rcond=None)[0]
    def model(xx,yy,idx):
        # Fitted readout of each active port, plus a separate synapse-count-weighted restriction.
        y=yy[:,0:1];w=yy[:,1:2];pred={}
        for k,r in [('intercept',xx[:,:1]),('LPT27',xx[:,[0,1]]),('LPT49',xx[:,[0,2]]),
                    ('counts',np.c_[xx[:,0],xx[:,1:]@weights/weights.sum()]),('both',xx)]:
            z=linear(r,y,idx)
            pred[k]=np.c_[z,linear(np.c_[np.ones(6),z],w,idx)]
        return pred
    rec=[];models=[];perms=list(itertools.permutations(range(6)))
    null=[];all_design=[]
    for fold in range(3):
        test=q.split==fold;valid=q.split==((fold+1)%3);train=~(test|valid)
        assert not set(q.date[test])&set(q.date[~test])
        dev=get(~test);trues=get(test)
        assert np.isfinite(dev[tr]).all() and np.isfinite(trues[te]).all()
        outputs=model(X,dev,tr)
        # Constrained urH-ASA search on the same two anatomical ports. Only the three
        # chosen conditions from the other dates can enter estimation and validation.
        known=q[(~test)&q.stim.isin(names[tr])].copy()
        ix=upstream.index.get_indexer(known.stim)
        h=np.ascontiguousarray(X[ix,None,1:])
        isval=(known.split==(fold+1)%3).values
        m,lin=fit(h,known[['dff']].values,~isval,isval,True)
        z=predict(m,X[:,None,1:])
        outputs['urHASA']=np.c_[z,linear(np.c_[np.ones(6),z],dev[:,1:2],tr)]
        models.append(dict(test=fold,dev_dates=sorted(set(q.date[~test])),test_dates=sorted(set(q.date[test])),
                    train_conditions=names[tr],terms=m,fit=np.linalg.solve(X[tr],dev[tr,0])))
        # One permutation of complete stimulus profiles shared across folds.
        null.append(np.stack([((model(X[list(o)],dev,tr)['both'][te]-trues[te])**2).mean(0) for o in perms]))
        for tag,v in outputs.items():
            for i in te:rec.append([fold,tag,names[i],*trues[i],*v[i]])
        # Sensitivity to all other triples on their respective complements.
        for c in panels:
            if c['rank']!=3:continue
            use=c['idx'];other=np.setdiff1d(np.arange(6),use)
            pred=model(X,dev,use)['both']
            if np.isfinite(trues[other]).all() and np.isfinite(dev[use]).all():
                all_design.append([fold,'+'.join(c['probes']),c['volume'],*np.mean((trues[other]-pred[other])**2,axis=0)])
    df=pd.DataFrame(rec,columns=['heldout','model','stim','dff','wing','pred_dff','pred_wing'])
    df.to_csv(out/'blind.csv',index=False)
    pd.DataFrame(all_design,columns=['fold','panel','volume','mse_dff','mse_wing']).to_csv(out/'triples.csv',index=False)
    save_book(out/'hidden_models.json.gz',models)
    result={}
    for k,r in df.groupby('model'):
        y=r[['dff','wing']].values;p=r[['pred_dff','pred_wing']].values
        result[k]=dict(rmse=np.sqrt(((y-p)**2).mean(0)),max_abs=abs(y-p).max(0),sign_hits=((y*p)>0).sum(0))
        print(k,result[k]['rmse'],result[k]['sign_hits'])
    perm=np.mean(null,axis=0)
    np.testing.assert_allclose(perm[0],result['both']['rmse']**2,atol=1e-10)
    print('permuted profiles',(perm<=perm[0]+1e-10).mean(0))
    save(out/'hidden.json',dict(weights=weights,stimuli=names,upstream=X,design=panels,selected=chosen,
         test=names[te],scores=result,permuted_mse=perm,fraction=(perm<=perm[0]+1e-10).mean(0)))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
