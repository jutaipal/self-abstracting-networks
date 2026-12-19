"""Score frozen predictions; no model selection or fitting occurs here."""
from pathlib import Path
import numpy as np
import pandas as pd
from score_assay import private_indices,score,WEIGHT,corr,paired,NVAL,RANDOM,DESIGN,FRESH
def main():
    assert Path('scaled_corrections.npz').exists()
    y=np.load('y_eval.npy').astype(float)
    ye=np.load('y_validation.npy').astype(float)
    sd=np.load('scaled.npz')
    assert len(y)==141103 and np.array_equal(y[DESIGN],sd['yt'])
    ids=private_indices(Path('data'),sd['seqt'])
    p=dict(np.load('frozen_predictions.npz'))
    assert len(p)==24 and all(a.shape==(161103,) and np.isfinite(a).all() for a in p.values())
    summary=[]; comparisons=[]; snvs=[]
    for name,v in p.items():
        r={'model':name,'val_mse':float(np.mean((ye-v[:NVAL])**2))}
        a=v[NVAL:]
        for split,sl in [('random',RANDOM),('fresh',FRESH)]:
            r.update({split+'_'+k:v for k,v in corr(y[sl],a[sl]).items()})
        s=score(y[DESIGN],a[DESIGN],ids)
        r['weighted_pearson']=sum(WEIGHT[k]*s[k]['r2'] for k in WEIGHT)/sum(WEIGHT.values())
        r['weighted_spearman']=sum(WEIGHT[k]*s[k]['rho'] for k in WEIGHT)/sum(WEIGHT.values())
        for k,vv in s.items():
            r[k+'_r2']=vv['r2'];r[k+'_rho']=vv['rho']
        summary.append(r)
        if name.endswith('_raw'):continue
        ref=name.rsplit('_',1)[0]+'_raw' if name.endswith('_affine') else name.rsplit('_',2)[0]+'_raw'
        for split,sl in [('random',RANDOM),('fresh',FRESH)]:
            d,lo,hi=paired(y[sl],a[sl],p[ref][NVAL:][sl])
            comparisons.append(dict(model=name,reference=ref,split=split,delta_mse=d,low95=lo,high95=hi))
    for method in ('raw','fit_cdf'):
        for model,ref in [('spectrum300','positional300'),('spectrum600','spectrum300'),('spectrum1000','spectrum300'),('spectrum1000','spectrum600')]:
            for split,sl in [('random',RANDOM),('fresh',FRESH)]:
                a,b=model+'_'+method,ref+'_'+method
                d,lo,hi=paired(y[sl],p[a][NVAL:][sl],p[b][NVAL:][sl])
                comparisons.append(dict(model=a,reference=b,split=split,delta_mse=d,low95=lo,high95=hi))
    ix=ids['SNVs']
    def signs(a):
        a=a[DESIGN];return np.sign(a[ix[:,1]]-a[ix[:,0]])
    sy=signs(y)
    for model in ('positional300','spectrum300','spectrum600_span8','spectrum600','spectrum1000_span8','spectrum1000'):
        sr=signs(p[model+'_raw'][NVAL:])
        sc=signs(p[model+'_fit_cdf'][NVAL:])
        snvs.append(dict(model=model,pairs=len(ix),fraction_unchanged_sign=np.mean(sr==sc),
            raw_sign_accuracy=np.mean(sr==sy),calibrated_sign_accuracy=np.mean(sc==sy),
            fraction_changed_vs_spectrum300=np.mean(sr!=signs(p['spectrum300_raw'][NVAL:]))))
    df=pd.DataFrame(summary);df.to_csv('scores.tsv',sep='\t',index=False)
    pd.DataFrame(comparisons).to_csv('paired.tsv',sep='\t',index=False)
    pd.DataFrame(snvs).to_csv('snv_diagnostics.tsv',sep='\t',index=False)
    print(df[['model','val_mse','fresh_mse','fresh_r2','weighted_pearson','SNVs_r2','motif_tiling_r2','all_r2']].to_string(index=False,float_format=lambda a:f'{a:.6f}'))
    assert abs(df.loc[df.model=='spectrum300_raw','weighted_pearson'].iloc[0]-.42590)<1e-5
    assert abs(df.loc[df.model=='spectrum300_raw','SNVs_r2'].iloc[0]-.30049)<1e-5
    print(pd.DataFrame(snvs).to_string(index=False))
    print(pd.DataFrame(comparisons).query("split=='fresh'").to_string(index=False))
if __name__=='__main__':main()
