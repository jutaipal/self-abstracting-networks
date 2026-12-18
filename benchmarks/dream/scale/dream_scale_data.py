#!/usr/bin/env python3
"""Random sample across both processed DREAM supervised training shards.
The official training data is split into HF train/validation; only train is used here.
Deduplicate exact/RC central sequences before splitting. Designed test is separate.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
LEFT=b'TGCATTTTTTTCACATC'; RIGHT=b'GGTTACGGCTGTT'
ENC=np.full(256,255,np.uint8)
for i,b in enumerate(b'ACGT'): ENC[b]=i
def sample(paths, n, seed):
    rng=np.random.default_rng(seed); seq=[]; yy=[]; total=0
    for file in paths:
        p=pq.ParquetFile(file); total+=p.metadata.num_rows
        for batch in p.iter_batches(batch_size=65536,columns=['sequence','activity','sequence_length']):
            s,y,l=batch.columns; valid=np.flatnonzero((l.to_numpy()==110)&np.isfinite(y.to_numpy()))
            # Uniform random ranking across each streamed chunk, retain slightly more than needed.
            ix=valid[rng.random(len(valid)) < min(1,1.6*n/6065325)] if n else valid
            for q,v in zip(s.take(ix).to_pylist(), y.take(ix).to_pylist()):
                b=q.encode()
                if b.startswith(LEFT) and b.endswith(RIGHT) and set(b)<=set(b'ACGT'):
                    seq.append(b[len(LEFT):-len(RIGHT)]); yy.append(v)
    if n:
        order=rng.permutation(len(seq)); seq=[seq[i] for i in order]; yy=np.asarray(yy,np.float32)[order]
    seen=set(); keep=[]; trans=bytes.maketrans(b'ACGT',b'TGCA')
    for i,s in enumerate(seq):
        key=min(s,s.translate(trans)[::-1])
        if key not in seen:
            seen.add(key); keep.append(i)
    if n: keep=keep[:n]
    arr=np.array([seq[i] for i in keep],dtype='S80'); x=ENC[arr.view(np.uint8).reshape(-1,80)]
    return x,np.asarray(yy,dtype=np.float32)[keep],arr,total

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--train',nargs='+',required=True);a.add_argument('--test',required=True);a.add_argument('--out',required=True);a.add_argument('--n',type=int,default=340000);a.add_argument('--seed',type=int,default=1729);args=a.parse_args()
    x,y,s,total=sample(args.train,args.n,args.seed)
    xt,yt,st,tt=sample([args.test],0,args.seed)
    print('train source',total,'sample',len(y),'designed source',tt,'intact unique',len(yt),flush=True)
    # Remove any exact/RC overlap from designed evaluation.
    trans=bytes.maketrans(b'ACGT',b'TGCA');seen={min(bytes(a),bytes(a).translate(trans)[::-1]) for a in s}
    keep=np.array([min(bytes(a),bytes(a).translate(trans)[::-1]) not in seen for a in st])
    print('designed disjoint',keep.sum(), flush=True)
    np.savez(args.out,x=x,y=y,seq=s,xt=xt[keep],yt=yt[keep],seqt=st[keep],source_rows=total)
