#!/usr/bin/env python3
"""Call pinned motifscan on training-only expression tails, not on held-out sequences."""
import argparse, json, tempfile,time
from pathlib import Path
import numpy as np
import tss_motif as tm

def discover(seqs,y,threads=4,cap=25000,top=60):
    rng=np.random.default_rng(453)
    ps=[]; info=[]
    for sign in (1,-1):
        order=np.argsort(sign*y)
        hi=order[-min(cap,len(y)//4):];lo=order[:min(cap,len(y)//4)]
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'signal.fa';b=Path(d)/'background.fa'
            for p,idx in [(a,hi),(b,lo)]:
                with open(p,'wb') as f:
                    for i in idx:f.write(b'>'+str(i).encode()+b'\n'+seqs[i]+b'\n')
            tick=time.monotonic()
            print('discovery',sign,len(hi),flush=True)
            r=tm.autoseed(str(a),str(b),min_k=5,max_k=8,top_n=top,threads=threads,best_match=False,known=False,adm=False,svg=False,fast=True)
            print('discovery completed',sign,len(r['motifs']),time.monotonic()-tick,flush=True)
        for m in r['motifs']:
            c=np.asarray(m['counts'],float)
            if c.ndim==2 and c.shape[0]==4 and c.shape[1]>=4 and np.all(c.sum(axis=0)>0):
                p=((c+0.5)/(c+0.5).sum(axis=0)).T
                ps.append(p.tolist())
                info.append({'sign':sign,'seed':m['refined_seed'],'width':c.shape[1]})
    return {'motifs':info,'pfms':ps,'cap':cap,'top':top}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('--n',type=int,default=300000);p.add_argument('--cap',type=int,default=25000);p.add_argument('--top',type=int,default=60);p.add_argument('--threads',type=int,default=4);p.add_argument('--out',required=True);a=p.parse_args()
    d=np.load(a.dataset);r=discover(d['seq'][:a.n],d['y'][:a.n],a.threads,a.cap,a.top);r['n_discovery_pool']=a.n;Path(a.out).write_text(json.dumps(r,indent=1)+'\n');print('motifs',r['motifs'],flush=True)
