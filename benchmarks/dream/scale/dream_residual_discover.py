#!/usr/bin/env python3
"""Discovery on training-only residual expression after 1-3-mer regression.
Adds a second bank to raw-tail bank without reading validation or test labels.
"""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from dream_scale import kmers
from dream_scale_discover import discover
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('--raw-bank',required=True);p.add_argument('--out',required=True);p.add_argument('--ntrain',type=int,default=300000);p.add_argument('--cap',type=int,default=25000);p.add_argument('--top',type=int,default=60);p.add_argument('--threads',type=int,default=3);a=p.parse_args()
    d=np.load(a.data);x=d['x'][:a.ntrain];y=d['y'][:a.ntrain]
    K=kmers(x,3)
    sc=StandardScaler(with_mean=False).fit(K);K=sc.transform(K)
    model=Ridge(alpha=10,solver='lsqr',tol=1e-4,max_iter=150).fit(K,y)
    res=y-model.predict(K);print('training residual variance',np.var(res),flush=True)
    bank=discover(d['seq'][:a.ntrain],res,a.threads,a.cap,a.top)
    raw=json.loads(Path(a.raw_bank).read_text()); raw['pfms']+=bank['pfms'];raw['motifs'] += [dict(m,discovery='short_kmer_residual') for m in bank['motifs']];raw['residual_bank_n']=len(bank['pfms']);raw['n_discovery_pool']=a.ntrain
    Path(a.out).write_text(json.dumps(raw,indent=1)+'\n');print('residual bank size',len(bank['pfms']),'combined',len(raw['pfms']),flush=True)
