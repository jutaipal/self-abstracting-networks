"""No parameter fitting on either holdout or the designed sequences."""
from pathlib import Path
import numpy as np
import json,csv
import pandas as pd
from scipy.stats import pearsonr,spearmanr
SINGLES={'high':'high_exp_seqs.csv','low':'low_exp_seqs.csv','yeast':'yeast_seqs.csv','random':'all_random_seqs.csv','challenging':'challenging_seqs.csv'}
PAIRS={'SNVs':'all_SNVs_seqs.csv','motif_perturbation':'motif_perturbation_seqs.csv','motif_tiling':'motif_tiling_seqs.csv'}
PUBLIC={'high':'high','low':'low','yeast':'yeast','random':'random','challenging':'challenging','SNVs':'SNVs','motif_perturbation':'motif_perturbation','motif_tiling':'motif_tiling'}
WEIGHT={'all':1,'high':.3,'low':.3,'yeast':.3,'random':.3,'challenging':.5,'SNVs':1.25,'motif_perturbation':.3,'motif_tiling':.4}

def private_indices(d):
    seq=np.load('scaled.npz')['seqt']
    y=np.load('scaled.npz')['yt']
    for name in [*SINGLES.values(),*PAIRS.values()]:
        path=d/'test_subset_ids'/name
        if not path.exists(): path=path.with_name('motif_perturbation_seqs.csv')
        df=pd.read_csv(path)
        for pre in ([''] if 'pos' in df else ['alt_','ref_']):
            assert np.array_equal(seq[df[pre+'pos']],df[pre+'sequence'].str.slice(17,97).to_numpy(dtype='S80'))
    singles={k:np.unique(pd.read_csv(d/'test_subset_ids'/v)['pos'].to_numpy()) for k,v in SINGLES.items()}
    pairs={}
    for k,v in PAIRS.items():
        p=d/'test_subset_ids'/v
        if not p.exists() and k=='motif_perturbation':p=p.with_name('motif_perturbation_seqs.csv')
        a=pd.read_csv(p);pairs[k]=np.unique(a[['alt_pos','ref_pos']].to_numpy(),axis=0)
    ps={k:[int(v) for v in json.loads((d/'public_leaderboard_ids'/f'{PUBLIC[k]}_exp_indices.json').read_text())] for k in singles}
    pp={k:[tuple(map(int,v.split(','))) for v in json.loads((d/'public_leaderboard_ids'/f'{PUBLIC[k]}_exp_indices.json').read_text())] for k in pairs}
    public_ids=set(sum(ps.values(),[]));public_pairs=set(sum(pp.values(),[]))
    for p in public_pairs:public_ids.update(p)
    # Match official private scoring: remove all public indices from all single
    # subsets, remove exact public pairs from all pair subsets (not their endpoints).
    private={'all':np.array([i for i in range(len(y)) if i not in public_ids])}
    private.update({k:np.array([i for i in v if i not in public_ids]) for k,v in singles.items()})
    private.update({k:np.array([p for p in v if tuple(p) not in public_pairs]) for k,v in pairs.items()})

    assert [len(private[k]) for k in WEIGHT]==[62058,872,898,370,5616,1758,39904,2959,2361]
    return private

def score(y,p,indices):
    out={}
    for k,ids in indices.items():
        if ids.ndim==2:
            a=y[ids[:,1]]-y[ids[:,0]];b=p[ids[:,1]]-p[ids[:,0]]
        else:a=y[ids];b=p[ids]
        r=float(pearsonr(a,b).statistic);rho=float(spearmanr(a,b).statistic)
        out[k]={'n':len(ids),'pearson_r':r,'pearson_r2':r*r,'spearman':rho}
    return {'pearson_score':sum(WEIGHT[k]*out[k]['pearson_r2'] for k in WEIGHT)/sum(WEIGHT.values()),'spearman_score':sum(WEIGHT[k]*out[k]['spearman'] for k in WEIGHT)/sum(WEIGHT.values()),'subsets':out}


def load(name):
    a=np.load(name+'.npy').astype(float)
    assert a.shape==(461103,) and np.isfinite(a).all()
    return a

def compare(y,p,q):
    diff=(y-p)**2-(y-q)**2
    # Negative favours first argument. Paired iid, conditional on fitted predictors.
    d=float(diff.mean())
    h=float(1.96*diff.std(ddof=1)/np.sqrt(len(diff)))
    return [d,d-h,d+h]

def main():
    y=load('y')
    val=slice(300000,320000)
    test=slice(320000,340000)
    design=slice(340000,411103)
    confirm=slice(411103,None)
    idx=private_indices(Path('data'))
    models={k:load(k) for k in ['short','pos','flat','no_parity','full','adapted']}
    models['full_slope']=models['full']+load('tilt')
    models['adapted_slope']=models['adapted']+load('gradient')
    for k in ['resshort','resflat','resnoparity','correction','residual']:
        models['pos_'+k]=models['pos']+load(k)
    models['pos_residual_slope']=models['pos_residual']+load('position_slope')
    # Standard two-model stacking control on calibration fold only.
    X=np.column_stack([np.ones(len(y)),models['short'],models['pos']])
    models['blend']=X@np.linalg.lstsq(X[val],y[val],rcond=None)[0]
    out=[]
    for name,p in models.items():
        row={'name':name,'val_mse':np.mean((y[val]-p[val])**2)}
        for k,s in [('random',test),('fresh',confirm)]:
            row[k+'_r2']=pearsonr(y[s],p[s]).statistic**2
            row[k+'_mse']=np.mean((y[s]-p[s])**2)
        res=score(y[design],p[design],idx)
        row.update({k:res[k] for k in ['pearson_score','spearman_score']})
        row.update({'subset_'+k+'_r2':v['pearson_r2'] for k,v in res['subsets'].items()})
        out.append(row)
    with open('results.tsv','w') as file:
        writer=csv.DictWriter(file,fieldnames=out[0],delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    with open('paired.tsv','w') as file:
        writer=csv.writer(file,delimiter='\t',lineterminator='\n')
        writer.writerow(['candidate','reference','delta_mse','low','high'])
        for k in ['pos_residual','pos_residual_slope']:
            for j in ['pos','short','blend','pos_resshort','pos_resnoparity','pos_residual']:
                if k!=j:writer.writerow([k,j,*compare(y[confirm],models[k][confirm],models[j][confirm])])
if __name__=='__main__':
    main()
