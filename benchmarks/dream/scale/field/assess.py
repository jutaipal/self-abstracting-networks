"""Score fixed models and compare paired squared losses on separate data."""
from pathlib import Path
import csv
import numpy as np
from features import extract
from evaluate import score,private_indices,compare
from fit_field import N,MODELS,predict
from gate import infer,slope
from refresh import predict_update
from compress import components

def predictions(a,x):
    f=a[:,0]
    u=predict_update(x,np.load('update.npz'))
    heads=np.load('heads.npz')
    out={'frozen':f,'refresh':f+u}
    for name in MODELS:
        out[name]=f+predict(a,name,heads[name])
        out[name+'_refresh']=out[name]+u
    modes=components(a,np.load('modes.npz')).cumsum(1)
    np.testing.assert_allclose(f+modes[:,-1],out['spatial'],atol=1e-10,rtol=0)
    for k in (1,2,3,9):
        name='rank'+str(k)
        out[name]=f+modes[:,k]
        out[name+'_refresh']=out[name]+u
    for name,coef in np.load('gates.npz').items():
        out[name]=f+infer(a,heads['calibrate'],coef,name)
        out[name+'_refresh']=out[name]+u
        out[name+'_sensitive']=out[name]+slope(f,heads['calibrate'])*u
    assert all(np.isfinite(p).all() for p in out.values())
    return out

def write(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def main():
    d=np.load('holdout.npz')
    test=np.load('scaled.npz')
    x=np.vstack([d['x'],test['xt']])
    y=d['y'].astype(float)
    n=len(y)
    assert n==100000 and len(x)==171103
    a=extract(x)
    out=predictions(a,x)
    old=sum(np.load(k+'.npy')[340000:411103] for k in ['pos','residual','position_slope'])
    np.testing.assert_allclose(old,out['frozen'][n:],atol=1e-10,rtol=0)
    idx=private_indices(Path('data'))
    frequency=(np.load('stage.npy',mmap_mode='r')[:N,51:101]>=100).mean(0)
    match=(frequency>0)&(frequency<=.01)
    rare=(a[:n,51:101][:,match]>=100).any(1)
    print('Rare channels',match.sum(),'rows',rare.sum())
    rows=[]
    for name,p in out.items():
        s=score(test['yt'].astype(float),p[n:],idx)
        row=dict(model=name,mse=np.mean((p[:n]-y)**2),r2=np.corrcoef(p[:n],y)[0,1]**2,
                 pearson_score=s['pearson_score'],spearman_score=s['spearman_score'])
        row.update({k+'_r2':v['pearson_r2'] for k,v in s['subsets'].items()})
        rows.append(row)
    write('field_scores.tsv',rows)
    rows=[]
    for label,mask in [('all',np.ones(n,bool)),('rare',rare),('rest',~rare)]:
        for candidate in ['rank9_refresh','rank9']:
            p=out[candidate][:n][mask]
            for name,q in out.items():
                if name==candidate: continue
                ref=q[:n][mask]
                delta,low,high=compare(y[mask],p,ref)
                rows.append(dict(subset=label,n=mask.sum(),candidate=candidate,reference=name,
                                 mse=np.mean((p-y[mask])**2),ref_mse=np.mean((ref-y[mask])**2),
                                 delta=delta,low=low,high=high))
    write('field_paired.tsv',rows)
    np.save('field_primary.npy',out['rank9_refresh'][n:])

if __name__=='__main__':
    main()
