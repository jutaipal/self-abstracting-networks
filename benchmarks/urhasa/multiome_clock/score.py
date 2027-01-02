"""Evaluate frozen held-day readouts and cross-modal maps. Library is the unit of shuffling."""
import numpy as np
import pandas as pd
import sys,itertools,json
from pathlib import Path
from core import Study,remove

def standard(x):
    x=x-x.mean()
    return x/np.sqrt(x@x)
def permutations(D,seed):
    # Subdivide each library by quintiles of RNA and ATAC depth and preserve those bins.
    rng=np.random.default_rng(seed)
    bins=np.column_stack([np.searchsorted(np.quantile(x,[.2,.4,.6,.8]),x) for x in D.T])
    g=bins[:,0]*5+bins[:,1]
    order=np.argsort(g,kind='stable')
    dest=np.empty((199,len(g)),np.int32)
    dest[:,order]=np.argsort(g+rng.random(dest.shape),axis=1)
    assert np.all(g[dest]==g)
    return dest
def perf(y,p):
    e=y-p
    m=np.mean(y*y)
    a=abs(e)
    tail=a>3
    win=np.mean(e**2,axis=0)<np.mean(y**2,axis=0)
    return dict(r2=1-np.mean(e*e)/m,mae=a.mean(),q99=np.quantile(a,.99),err3=tail.mean(),
                tail_mean=a[tail].mean() if tail.any() else 0,wins=win.sum(),
                corr=np.mean(y*p)/np.sqrt(m*np.mean(p*p)) if p.any() else np.nan,
                sign_flip=np.mean(p*y<0) if p.any() else np.nan,scale=np.sqrt(np.mean(p*p)/m),
                slope=np.mean(y*p)/m)
def average(t):
    return t.groupby('day').mean(numeric_only=True).mean()
def run(root,folder):
    s=Study(root,folder.name[:2],int(folder.name[-1]))
    meta=json.loads((folder/'manifest.json').read_text())
    assert meta['names']==s.names.tolist()
    clock=[];molecular=[];paired=[];nulls=[];pred=[]
    for row in meta['folds']:
        k=row['k']
        tr,te=s.split(k)
        assert tr.tolist()==row['train'] and te.tolist()==row['test']
        X,ix=s.panels(str(s.times[k]),tr)
        assert ix.tolist()==row['indices']
        R=s.centred(tr,X)
        for i in te:
            P=np.load(folder/(str(i)+'.npz'))
            D=s.depth[i]
            assert np.array_equal(P['cells'],s.cells[i]) and np.array_equal(D,P['D'])
            h={a:P[a] for a in ['rna','atac','depth']}
            h['mean']=np.broadcast_to((np.arange(len(s.times))!=k)/(len(s.times)-1),h['rna'].shape)
            h['joint']=(h['rna']+h['atac'])/2
            scores={}
            about=dict(library=s.names[i],day=s.days[i],cells=len(D))
            for label,q in h.items():
                v=q@s.times
                scores[label]=v
                clock.append(dict(**about,model=label,prediction=v.mean(),abs_error=abs(v.mean()-s.days[i]),
                                  cell_mae=abs(v-s.days[i]).mean(),cell_median=np.median(v)))
                pred.append((k,label,q.mean(0)))
            rho=[standard(remove(scores[a],D)) for a in ['rna','atac']]
            perm=permutations(D,1129+int(i))
            null=rho[0][perm]@rho[1]
            observed=rho[0]@rho[1]
            paired.append(dict(**about,rho=observed,raw_rho=standard(scores['rna'])@standard(scores['atac']),
                null_mean=null.mean(),excess=observed-null.mean(),rna_progress=meta['progress']['0'][i],
                atac_progress=meta['progress']['1'][i]))
            nulls.append(dict(day=s.days[i],library=s.names[i],**{str(j):v for j,v in enumerate(null)}))
            for m,name in enumerate(['R_to_A','A_to_R']):
                y=R[i][1-m]
                models={'zero':np.zeros_like(y)}
                models.update({key[1:]:P[key].astype(float) for key in P.files if key.startswith(str(m))})
                for model in ['one','full']:
                    # A pairing decoy has the same marginal prediction and target distributions.
                    b=models[model]
                    models['unpaired_'+model]=b[perm[0]]
                for model,b in models.items():
                    molecular.append(dict(**about,direction=name,model=model,**perf(y,b)))
            P.close()
    outputs=dict(clock=pd.DataFrame(clock),maps=pd.DataFrame(molecular),pair=pd.DataFrame(paired),
                 null=pd.DataFrame(nulls))
    summary={}
    perms=np.array(list(itertools.permutations(s.times)))
    for label in ['rna','atac','joint','depth','mean']:
        A=np.stack([np.mean([v for k,a,v in pred if k==i and a==label],0) for i in range(len(s.times))])
        assert np.all(np.diag(A)==0)
        t=outputs['clock'].query('model==@label')
        m=t.groupby('day').mean(numeric_only=True)
        mae=np.mean(np.abs(perms@A.T-perms),axis=1)
        order=np.argsort(np.argsort(m.prediction.to_numpy()))
        summary[label]=dict(mae=m.abs_error.mean(),interior_mae=m.abs_error.iloc[1:-1].mean(),
            cell_mae=m.cell_mae.mean(),day_spearman=np.corrcoef(np.arange(len(order)),order)[0,1],
            centroid_mae=mae[0],perm_p=np.mean(mae<=mae[0]+1e-10),perm_n=len(perms),
            perm_median=np.median(mae))
    a=outputs['pair'].groupby('day').mean(numeric_only=True)
    null=outputs['null'].groupby('day').mean(numeric_only=True).mean(0).to_numpy()
    rho=a.rho.mean()
    summary['paired']=dict(rho=rho,unadjusted=a.raw_rho.mean(),positive=int((a.rho>0).sum()),
        null_mean=null.mean(),null_q975=np.quantile(null,.975),p=(1+np.sum(null>=rho))/200,
        progress_diff=(a.atac_progress-a.rna_progress).iloc[1:-1].mean())
    for direction in ['R_to_A','A_to_R']:
        M=outputs['maps'].query('direction==@direction')
        z=M.groupby(['model','day']).r2.mean().unstack()
        summary[direction]=dict(mean=z.mean(1).to_dict(),days_positive=(z>0).sum(1).to_dict(),
                full_better_days=int((z.loc['full']>z.loc['one']).sum()))
    return summary,outputs

if __name__=='__main__':
    src,frozen,dst=map(Path,sys.argv[1:4])
    dst.mkdir(parents=True,exist_ok=True)
    summary={}
    for folder in sorted(frozen.iterdir()):
        if not folder.is_dir(): continue
        r,outs=run(src,folder)
        summary[folder.name]=r
        for key,t in outs.items():
            t.to_csv(dst/(folder.name+'_'+key+'.tsv'),index=False,sep='\t',float_format='%.10g',na_rep='NA')
        print(folder.name,r['paired'],r['R_to_A']['mean'],r['A_to_R']['mean'],flush=True)
    (dst/'scores.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
