"""Score a frozen encoder. No validation or test outcomes enter prediction."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.spatial import cKDTree
import experiment as ex
import codec as co


def load(path):
    return json.loads(path.read_text())


def direct(x,x_train,y_train,n,d):
    # Equal-width bins of current angle alone or of current and previous angle.
    # One conditional midrange per cell. No length input. Use nearest occupied cell for empty bins.
    bins=1<<(n//d)
    assert bins**d==2**n
    left=x_train[:,1:1+d].min(axis=0)
    width=x_train[:,1:1+d].max(axis=0)-left+1
    def ids(a):
        j=np.clip((a[:,1:1+d]-left)*bins//width,0,bins-1)
        return np.ravel_multi_index(j.T,(bins,)*d)
    k=ids(x_train)
    lo=np.full((2**n,d),99999)
    hi=-lo
    np.minimum.at(lo,k,y_train)
    np.maximum.at(hi,k,y_train)
    mid=(hi+lo)//2
    # Decode empty cells from the closest occupied cell, without a raw side channel.
    used=np.flatnonzero(hi[:,0]>=lo[:,0])
    coords=np.array(np.unravel_index(np.arange(2**n),(bins,)*d)).T
    nearest=cKDTree(coords[used]).query(coords)[1]
    return mid[used[nearest]][ids(x)]


def summary(err,e):
    return dict(n=len(err),rmse=round(float(np.sqrt(np.mean(err**2))),6),
                max=round(float(err.max()),6),miss=int(np.sum(err>e)),
                catastrophic=int(np.sum(err>2*e)))


def evaluate(folder,out):
    _,_,tx,ty=ex.records(folder,'train')
    model=load(out/'model.json')
    coef=np.linalg.lstsq(np.column_stack((np.ones(len(tx)),tx[:,1])),ty,rcond=None)[0]
    tree=cKDTree(tx[:,1:])
    stats=[]
    detail=[]
    null={}
    overlap={}
    for split in ['train','validation','test']:
        names,run,x,y=ex.records(folder,split)
        q=ex.forecast(x,model)
        nearest=tree.query(x[:,1:],p=np.inf)[0]
        issue=dict(exact_history=int((nearest==0).sum()),within10=int((nearest<=10).sum()),
                   exact_key=int((cKDTree(tx).query(x,p=np.inf)[0]==0).sum()),n=len(y))
        overlap[split]=issue
        if split=='test':
            assert issue['exact_key']==0 and set(x[:,0]).isdisjoint(set(tx[:,0]))
            base=float(np.sqrt(np.mean((q-y)**2)))
            negative=np.array([np.sqrt(np.mean((ex.forecast(x,m)-y)**2))
                               for m in load(out/'shifted.json')])
            null=dict(observed=base,shifted_rmse=negative.tolist(),
                      rank_p=(1+int(np.sum(negative<=base)))/(len(negative)+1))
        for d,key in [(1,'angle'),(2,'delay')]:
            book=load(out/(key+'.json'))
            b=co.books(book)
            fp=co.assign(co.project(x,model,d),b)
            ids=co.existing_ids(x,fp,book['exceptions'])
            truth=np.column_stack([y,x[:,1]])[:,:d]
            train_truth=np.column_stack([ty,tx[:,1]])[:,:d]
            for j,e in enumerate(ex.BUDGET):
                n=co.bits(len(book['centers'][j]))
                errors=dict(nested=np.abs(b[ids,j]-truth).max(axis=1),
                            no_table=np.abs(b[fp,j]-truth).max(axis=1),
                            direct=np.abs(direct(x,tx,train_truth,n,d)-truth).max(axis=1),
                            raw=np.abs(q-y),persistence=np.abs(x[:,1]-y),
                            current_only=np.abs(coef[0]+coef[1]*x[:,1]-y),
                            constant_speed=np.abs(2*x[:,1]-x[:,2]-y))
                if split=='train':
                    assert errors['nested'].max()<=e
                for method,err in errors.items():
                    byrun=[summary(err[run==i],e) for i in range(len(names))]
                    tags=dict(split=split,target=key,e=int(e),method=method)
                    stats.append(dict(**tags,**summary(err,e),
                               complete=sum(a['miss']==0 for a in byrun),
                               worst_miss=max(a['miss'] for a in byrun)))
                    detail.extend(dict(**tags,file=name,**row) for name,row in zip(names,byrun))
    for name,rows in [('metrics.csv',stats),('runs.csv',detail)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    (out/'controls.json').write_text(json.dumps(dict(overlap=overlap,null=null),indent=2)+'\n')


if __name__=='__main__':
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
