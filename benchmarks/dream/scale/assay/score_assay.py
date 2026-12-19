"""Read evaluation labels ONLY after fit and predictions are frozen.
Designed labels have different units: report correlations, not MAUDE MSE.
For iid random test report paired MSE intervals. Quality proxy used only as
an evaluation stratum, never as a prediction input.
"""
import csv,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr

SINGLES={'high':'high_exp_seqs.csv','low':'low_exp_seqs.csv','yeast':'yeast_seqs.csv','random':'all_random_seqs.csv','challenging':'challenging_seqs.csv'}
PAIRS={'SNVs':'all_SNVs_seqs.csv','motif_perturbation':'motif_perturbation_seqs.csv','motif_tiling':'motif_tiling_seqs.csv'}
WEIGHT={'all':1,'high':.3,'low':.3,'yeast':.3,'random':.3,'challenging':.5,'SNVs':1.25,'motif_perturbation':.3,'motif_tiling':.4}
NVAL=20000
RANDOM=slice(0,20000)
DESIGN=slice(20000,91103)
FRESH=slice(91103,None)

def private_indices(d,seq):
    for filename in [*SINGLES.values(),*PAIRS.values()]:
        df=pd.read_csv(d/'test_subset_ids'/filename)
        for pre in ([''] if 'pos' in df else ['alt_','ref_']):
            assert np.array_equal(seq[df[pre+'pos']],df[pre+'sequence'].str.slice(17,97).to_numpy(dtype='S80'))
    singles={k:np.unique(pd.read_csv(d/'test_subset_ids'/v)['pos'].to_numpy()) for k,v in SINGLES.items()}
    pairs={k:np.unique(pd.read_csv(d/'test_subset_ids'/v)[['alt_pos','ref_pos']].to_numpy(),axis=0) for k,v in PAIRS.items()}
    ps={k:[int(v) for v in json.loads((d/'public_leaderboard_ids'/f'{k}_exp_indices.json').read_text())] for k in singles}
    pp={k:[tuple(map(int,v.split(','))) for v in json.loads((d/'public_leaderboard_ids'/f'{k}_exp_indices.json').read_text())] for k in pairs}
    public_ids=set(sum(ps.values(),[]));public_pairs=set(sum(pp.values(),[]))
    for p in public_pairs:public_ids.update(p)
    private={'all':np.array([i for i in range(len(seq)) if i not in public_ids])}
    private.update({k:np.array([i for i in v if i not in public_ids]) for k,v in singles.items()})
    private.update({k:np.array([p for p in v if tuple(p) not in public_pairs]) for k,v in pairs.items()})
    assert [len(private[k]) for k in WEIGHT]==[62058,872,898,370,5616,1758,39904,2959,2361]
    return private

def score(y,p,ids):
    out={}
    for k,ix in ids.items():
        if ix.ndim==2: a=y[ix[:,1]]-y[ix[:,0]];b=p[ix[:,1]]-p[ix[:,0]]
        else:a=y[ix];b=p[ix]
        r=float(pearsonr(a,b).statistic);rho=float(spearmanr(a,b).statistic)
        out[k]={'n':len(ix),'r2':r*r,'rho':rho,'r':r}
    return out

def corr(a,b):
    r=float(pearsonr(a,b).statistic)
    return dict(mse=float(np.mean((a-b)**2)),r2=r*r,rho=float(spearmanr(a,b).statistic))
def paired(y,p,q):
    e=(y-p)**2-(y-q)**2
    d=float(e.mean());h=float(1.96*e.std(ddof=1)/np.sqrt(len(e)))
    return d,d-h,d+h

def main():
    y=np.load('eval_y.npy').astype(float);assert len(y)==141103
    sd=np.load('scaled.npz')
    assert np.allclose(y[DESIGN],sd['yt'],rtol=0,atol=0)
    ids=private_indices(Path('data'),sd['seqt'])
    fits=json.loads(Path('fit_manifest.json').read_text())['fit']
    p=dict(np.load('predictions.npz'))
    if Path('position_predictions.npz').exists():
        p.update(dict(np.load('position_predictions.npz')))
        fits.update(json.loads(Path('position_fit.json').read_text())['fit'])
    models={k:v[NVAL:].astype(float) for k,v in p.items()}
    assert all(a.shape==y.shape and np.isfinite(a).all() for a in models.values())
    summary=[]; full={}; paired_rows=[]
    for name,p in models.items():
        r={'model':name,**fits[name]}
        for split,sl in [('random',RANDOM),('fresh',FRESH)]:
            a,b=y[sl],p[sl]
            hh=a!=np.rint(a)
            z=corr(a,b);z_h=corr(a[hh],b[hh])
            r.update({split+'_mse':z['mse'],split+'_r2':z['r2'],split+'_rho':z['rho'],split+'_noninteger_mse':z_h['mse'],split+'_noninteger_r2':z_h['r2']})
            ref='positional_frozen' if name.startswith('positional') else 'mse_ridge'
            d,lo,hi=paired(a,b,models[ref][sl])
            paired_rows.append(dict(model=name,reference=ref,split=split,delta_mse=d,low95=lo,high95=hi))
        s=score(y[DESIGN],p[DESIGN],ids)
        r['weighted_pearson']=sum(WEIGHT[k]*s[k]['r2'] for k in WEIGHT)/sum(WEIGHT.values())
        r['weighted_spearman']=sum(WEIGHT[k]*s[k]['rho'] for k in WEIGHT)/sum(WEIGHT.values())
        for k,v in s.items():
            r[k+'_r2']=v['r2'];r[k+'_rho']=v['rho']
        summary.append(r);full[name]=dict(summary=r,subsets=s)
    # Direct matched-head comparison and monotone calibration diagnostic.
    for q,c in [('mse_18bin','kl_18bin'),('mse_18bin_quality','kl_18bin_quality')]:
        for split,sl in [('random',RANDOM),('fresh',FRESH)]:
            d,lo,hi=paired(y[sl],models[c][sl],models[q][sl])
            paired_rows.append(dict(model=c,reference=q,split=split,delta_mse=d,low95=lo,high95=hi))
    if 'positional_fit_cdf' in models:
        ix=ids['SNVs'];yt=y[DESIGN];a=models['positional_frozen'][DESIGN];b=models['positional_fit_cdf'][DESIGN]
        dy=yt[ix[:,1]]-yt[ix[:,0]]
        da=a[ix[:,1]]-a[ix[:,0]];db=b[ix[:,1]]-b[ix[:,0]]
        diag=dict(pairs=len(ix),fraction_unchanged_sign=float(np.mean(np.sign(da)==np.sign(db))),
                  original_sign_accuracy=float(np.mean(np.sign(da)==np.sign(dy))),
                  calibrated_sign_accuracy=float(np.mean(np.sign(db)==np.sign(dy))))
        Path('snv_calibration.json').write_text(json.dumps(diag,indent=2)+'\n')
    fields=list(dict.fromkeys(k for r in summary for k in r))
    with open('scores.tsv','w') as f:
        wr=csv.DictWriter(f,fieldnames=fields,delimiter='\t');wr.writeheader();wr.writerows(summary)
    with open('paired.tsv','w') as f:
        wr=csv.DictWriter(f,fieldnames=list(paired_rows[0]),delimiter='\t');wr.writeheader();wr.writerows(paired_rows)
    Path('scores.json').write_text(json.dumps(full,indent=2)+'\n')
    print(pd.DataFrame(summary)[['model','val_mse','fresh_mse','fresh_r2','fresh_noninteger_mse','weighted_pearson','SNVs_r2','motif_tiling_r2','all_r2']].to_string(index=False,float_format=lambda a:f'{a:.5f}'))
if __name__=='__main__':main()
