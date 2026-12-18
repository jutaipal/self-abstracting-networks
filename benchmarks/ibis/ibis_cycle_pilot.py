#!/usr/bin/env python3
"""Actual IBIS HTS training-cycle holdout (NOT official IBIS ranking).
Training: R0 (R1 for NACC2) C3 vs C1; holdout: C4 vs C1.
Split exact sequences and reverse complements by stable hash across rounds,
then reservoir sample reads (preserving abundance) for bounded runtime.
"""
import argparse, hashlib, json, re, tempfile, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from ibis_pwm import sequences, train
from ibis_smoke import parse_pfm, score
TRANS=str.maketrans('ACGT','TGCA')

def sample(path, heldout, limit, rng):
    # Archives contain 40 nt already-trimmed sequences; fail closed otherwise.
    # User can supply different input to ibis_pwm after explicit preprocessing.
    result=[]; count=0
    for seq in sequences(path):
        if len(seq)!=40 or not re.fullmatch('[ACGT]+',seq): continue
        key=min(seq,seq.translate(TRANS)[::-1]); k=int.from_bytes(hashlib.blake2b(key.encode(),digest_size=8).digest(),'little')
        if ((k%5)==0)!=heldout: continue
        count+=1
        if len(result)<limit: result.append(seq)
        else:
            i=rng.integers(count)
            if i<limit: result[i]=seq
    return result,count

def run(root, tf, out, limit, test_limit, threads, top_n, fast):
    t=time.monotonic(); rng=np.random.default_rng(1729); rep='R1' if tf=='NACC2' else 'R0'
    paths={c:next((root/tf).glob(f'{tf}_{rep}_C{c}_*.fastq.gz')) for c in [1,3,4]}
    sig,ns=sample(paths[3],False,limit,rng); bg,nb=sample(paths[1],False,limit,rng)
    pos,np_=sample(paths[4],True,test_limit,rng); neg,nn=sample(paths[1],True,test_limit,rng)
    if min(len(sig),len(bg),len(pos),len(neg))==0: raise ValueError('Missing valid 40nt reads')
    trainkeys={min(s,s.translate(TRANS)[::-1]) for s in sig+bg}
    testkeys={min(s,s.translate(TRANS)[::-1]) for s in pos+neg}
    assert not trainkeys&testkeys
    with tempfile.TemporaryDirectory() as d:
        d=Path(d); s=d/'sig.seq';b=d/'bg.seq'
        s.write_text('\n'.join(sig)+'\n');b.write_text('\n'.join(bg)+'\n')
        path=out/f'{tf}.txt'; m=train(tf,s,b,path,threads,top_n,fast)
    truth=np.repeat([1,0],[len(pos),len(neg)]); results=[]
    for i,p in enumerate(parse_pfm(path)):
        pred=score(pos+neg,p);results.append(dict(i=i+1,seed=m['models'][i]['seed'],consensus=''.join('ACGT'[j] for j in p.argmax(axis=1)),auc=roc_auc_score(truth,pred),ap=average_precision_score(truth,pred)))
    meta=dict(tf=tf,rep=rep,n_train_pos=len(sig),n_train_neg=len(bg),n_test_pos=len(pos),n_test_neg=len(neg),eligible_counts=[ns,nb,np_,nn],seconds=time.monotonic()-t,models=results)
    print(json.dumps(meta),flush=True);return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path,default=Path('ibis_cycle'));p.add_argument('--train-limit',type=int,default=50000);p.add_argument('--test-limit',type=int,default=20000);p.add_argument('--threads',type=int,default=4);p.add_argument('--top-n',type=int,default=100);p.add_argument('--fast',action='store_true');p.add_argument('--tfs',nargs='+',default=['LEF1','NACC2','NFKB1','RORB','TIGD3']);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    result=[]
    for tf in a.tfs:
        result.append(run(a.root,tf,a.out,a.train_limit,a.test_limit,a.threads,a.top_n,a.fast))
        (a.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    (a.out/'submission.txt').write_text(''.join((a.out/f'{tf}.txt').read_text() for tf in a.tfs))
