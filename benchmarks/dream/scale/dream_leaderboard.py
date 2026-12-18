#!/usr/bin/env python3
"""Score saved DREAM linear PWM exports and ridge controls using the archived
official private leaderboard indices, or all official rows. No model selection.
Source: de-Boer-Lab/random-promoter-dream-challenge-2022/prixfixe/evaluation.py
and Zenodo 7395397 Evaluation.ipynb. Original test data not redistributed.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
import torch as T
from scipy.stats import pearsonr,spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from dream_scale import bank_tensor,conv_max,act,kmers
from dream_scale_data import LEFT,RIGHT,ENC
SINGLES={'high':'high_exp_seqs.csv','low':'low_exp_seqs.csv','yeast':'yeast_seqs.csv','random':'all_random_seqs.csv','challenging':'challenging_seqs.csv'}
PAIRS={'SNVs':'all_SNVs_seqs.csv','motif_perturbation':'motif_perturbation.csv','motif_tiling':'motif_tiling_seqs.csv'}
PUBLIC={'high':'high','low':'low','yeast':'yeast','random':'random','challenging':'challenging','SNVs':'SNVs','motif_perturbation':'motif_perturbation','motif_tiling':'motif_tiling'}
WEIGHT={'all':1,'high':.3,'low':.3,'yeast':.3,'random':.3,'challenging':.5,'SNVs':1.25,'motif_perturbation':.3,'motif_tiling':.4}
def load_official(directory):
    d=Path(directory);g=pd.read_csv(d/'filtered_test_data_with_MAUDE_expression.txt',sep='\t',header=None)
    seq=[s.encode() for s in g[0]]; y=g[1].to_numpy()
    assert len(y)==71103 and all(len(s)==110 and s.startswith(LEFT) and s.endswith(RIGHT) and set(s)<=set(b'ACGT') for s in seq)
    seq=np.array([s[len(LEFT):-len(RIGHT)] for s in seq],dtype='S80');x=ENC[seq.view(np.uint8).reshape(-1,80)]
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
    full={'all':np.arange(len(y)),**singles,**pairs}
    assert [len(private[k]) for k in WEIGHT]==[62058,872,898,370,5616,1758,39904,2959,2361],{k:len(v) for k,v in private.items()}
    return seq,x,y,private,full

def score(y,p,indices):
    out={}
    for k,ids in indices.items():
        if ids.ndim==2:
            a=y[ids[:,1]]-y[ids[:,0]];b=p[ids[:,1]]-p[ids[:,0]]
        else:a=y[ids];b=p[ids]
        r=float(pearsonr(a,b).statistic);rho=float(spearmanr(a,b).statistic)
        out[k]={'n':len(ids),'pearson_r':r,'pearson_r2':r*r,'spearman':rho}
    return {'pearson_score':sum(WEIGHT[k]*out[k]['pearson_r2'] for k in WEIGHT)/sum(WEIGHT.values()),'spearman_score':sum(WEIGHT[k]*out[k]['spearman'] for k in WEIGHT)/sum(WEIGHT.values()),'subsets':out}

def predict_pwm(x,path,threads=6,batch=2048):
    d=json.loads(Path(path).read_text()); p,w=bank_tensor(d['pfm_effective'],'cpu')
    k=d['background_k']; out=[]
    with T.no_grad():
        for i in range(0,len(x),batch):
            xb=x[i:i+batch];s=T.as_tensor(xb)
            f=act(conv_max(s,T.log(p*4),w)).numpy()
            b=kmers(xb,k).toarray()
            z=np.concatenate([f,b],axis=1)
            h=((z-np.asarray(d['feature_mean']))/np.asarray(d['feature_std']))@np.asarray(d['readout_weight'])+d['readout_bias']
            out.append(h*d['target_std']+d['target_mean'])
    return np.concatenate(out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--official',required=True);ap.add_argument('--sample',required=True);ap.add_argument('--models',nargs='+',required=True);ap.add_argument('--out',required=True);ap.add_argument('--ridge',nargs='*',type=int,default=[]);ap.add_argument('--threads',type=int,default=6);a=ap.parse_args()
    T.set_num_threads(a.threads)
    seq,x,y,private,full=load_official(a.official);d=np.load(a.sample)
    # Identity/order check against the previous experiment; labels differ only by float32 storage.
    assert np.array_equal(seq,d['seqt']) and np.array_equal(x,d['xt']) and np.allclose(y,d['yt'],atol=1e-7)
    print('official row alignment and private subset counts verified',flush=True)
    results={}
    def add(name,p):
        results[name]={'private':score(y,p,private),'full':score(y,p,full)}
        Path(a.out).write_text(json.dumps(results,indent=2)+'\n')
        print(name,results[name]['private']['pearson_score'],results[name]['private']['spearman_score'],results[name]['private']['subsets']['all']['pearson_r2'],results[name]['full']['subsets']['all']['pearson_r2'],flush=True)
    for path in a.models:add(Path(path).stem,predict_pwm(x,path,threads=a.threads))
    for k in a.ridge:
        # Previously selected regularization, refit on the same exact training sample.
        alpha={1:1000,3:10,5:100}[k]; tr=d['x'][:300000];yt=d['y'][:300000]
        X=kmers(tr,k);sc=StandardScaler(with_mean=False).fit(X);m=Ridge(alpha=alpha,solver='lsqr',tol=1e-4,max_iter=150).fit(sc.transform(X),yt)
        add(f'kmer_1_{k}',m.predict(sc.transform(kmers(x,k))))
