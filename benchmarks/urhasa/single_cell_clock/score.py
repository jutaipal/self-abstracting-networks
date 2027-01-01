"""Score only the frozen predictions. Replicate pairs and blocks never split within bootstrap."""
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
import pandas as pd
from fit import read, M, DOSE, TIME, D, Z

def sub(rows,title,seed=2177):
    models=sorted(rows.model.unique())
    mats=rows.groupby(['model','drug']).mse.mean().unstack().loc[models].to_numpy()
    rng=np.random.default_rng(seed)
    ids=rng.integers(mats.shape[1],size=(4000,mats.shape[1]))
    boot=np.sqrt(mats[:,ids].mean(-1))
    ref=models.index("dose")
    records=[]
    for j,name in enumerate(models):
        sel=rows[rows.model==name]
        rm=np.sqrt(mats[j].mean())
        delta=boot[j]-boot[ref]
        lo,hi=np.quantile(delta,[.025,.975])
        records.append(dict(task=title,model=name,rmse=rm,delta=rm-np.sqrt(mats[ref].mean()),
                   lo=lo,hi=hi,wins=int(np.sum(mats[j]<mats[ref])),n=mats.shape[1],
                   mae=sel.mae.mean(),p95_block_rmse=np.quantile(np.sqrt(sel.mse),.95),
                   q99_abs=np.quantile(sel.peak,.99),excess_vs_zero=100*(rm/np.sqrt(mats[models.index('zero')].mean())-1)))
    return records

def score(out,save,stem):
    which='log' if stem.startswith('log') else 'detection'
    js=json.loads((out/(stem+'.json')).read_text())
    A=np.load(out/(stem+'.npz'))
    ids=js['compounds']
    agg=[]; allnull=[]; raw=[]
    for fold in js['folds']:
        key,t,r=fold["key"],fold["test"],fold['rep']
        # Select genes by SOURCE replicate and permitted training times.
        target=observed(ids,r,fold['visit'],which,t)
        for name in fold["models"]+["reference"]:
            y=read(ids,r,fold['visit'],which,t) if name=="reference" else A[key+'_'+name]
            err=y-target
            mse=np.mean(err**2,axis=2)
            mae=np.abs(err).mean(axis=2)
            peak=np.abs(err).max(axis=2)
            for j,z in enumerate(t):
                for i,drug in enumerate(ids):
                    raw.append((fold['kind'],r,drug,TIME[z],D[DOSE[z]],name,mse[i,j],mae[i,j],peak[i,j]))
        if fold['kind']=='time':
            # Predictions and labels at opposite times. Entire dose profiles travel
            # together in each random relabelling, with common mapping across directions.
            allnull.append(np.mean((A[key+'_dose'][:,:,None,:]-target[:,None,:,:])**2,axis=-1))
    B=pd.DataFrame(raw,columns="kind source drug hour dose_nM model mse mae peak".split())
    B.to_csv(save/(stem+'_raw.tsv.gz'),index=False,sep='\t',float_format='%.10g',compression={'method':'gzip','mtime':0})
    for task in ['time','joint','dose']:
        s=B[B.kind==task]
        agg.extend(sub(s,task))
        if task in ('time','joint'):
            for hold in (24,72):
                agg.extend(sub(s[s.hour==hold],task+'_'+str(hold)))
        if task=='dose':
            for d in D:
                agg.extend(sub(s[s.dose_nM==d],'dose_'+str(d)))
            for kind,kk in [('interior',[100,1000]),('edge',[10,10000])]:
                agg.extend(sub(s[s.dose_nM.isin(kk)],kind))
    pd.DataFrame(agg).to_csv(save/(stem+'.tsv'),index=False,sep='\t',float_format='%.10g')
    v=np.mean(allnull,axis=0)
    obs=float(np.sqrt(np.diagonal(v,axis1=1,axis2=2).mean()))
    rng=np.random.default_rng(76219)
    order=rng.random((999,len(ids),4)).argsort(axis=-1)
    random=np.sqrt(v[np.arange(len(ids))[None,:,None],np.arange(4)[None,None,:],order].mean(axis=(1,2)))
    np.savetxt(save/(stem+'_null.txt'),random,fmt='%.10g')
    trace=js['trace']
    info=dict(n=len(ids),time_observed=obs,null_median=float(np.median(random)),null_p=float((1+sum(random<=obs))/1000),
              betas=Counter(str(t['selected']) for t in trace),inject=sum(t['injector_accepted'] for t in trace),
              passed_screen=sum(t['use'] for t in trace),passed_gate=sum(bool(t['champion']) for t in trace))
    (save/(stem+'_audit.json')).write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')
    (save/(stem+'_trace.json')).write_text(json.dumps(js,sort_keys=True,separators=(',',':'))+'\n')
    print(stem,info)

def observed(ids,source,visit,which,t):
    # Independent direct scorer: vehicle and treated rows are from the other replicate.
    # Keep original gene order, never select a new panel from the target.
    col=Z[f'p{source}_{visit}']
    available=M[M.replicate.eq('rep'+str(3-source))]
    pos={(a.treatment,a.time_point,a.dose):a.Index for a in available.itertuples()}
    rows=np.array([[pos[name,TIME[j],D[DOSE[j]]] for j in t] for name in ids])
    v=np.array([pos['S0000',TIME[j],0] for j in t])
    if which=='log':
        C=Z['umi'][:,col].astype(float)
        E=np.log2(1.+C*1e4/M.human_umi.to_numpy()[:,None])
    else:
        E=Z['detect'][:,col]/M.n.to_numpy()[:,None]
    return E[rows]-E[v]

if __name__=='__main__':
    out,save=map(Path,sys.argv[1:3])
    save.mkdir(parents=True,exist_ok=True)
    (save/'writer.json').write_bytes((out/'writer.json').read_bytes())
    for stem in ['log20','log5','detection20']:
        score(out,save,stem)
