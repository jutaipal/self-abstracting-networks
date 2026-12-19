"""Independent calibration and a fresh evaluation shard, excluding earlier rows."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'field'))
from dream_scale_data import sample
from split import key
from features import extract

def canonical(x):
    assert x.dtype==np.uint8 and x.ndim==2 and x.shape[1]==80 and x.max()<4
    s=np.frombuffer(b'ACGT',np.uint8)[x].view('S80').ravel()
    return {key(z) for z in s}

def main():
    seen=canonical(np.load('x.npy'))
    seen.update(canonical(np.load('holdout.npz')['x']))
    seen.update(canonical(np.load('second.npz')['x']))
    assert len(seen)==886103
    x,y,s,_=sample(['data/validation-00000-of-00001.parquet'],0,1729)
    ids=[i for i in np.random.default_rng(9067).permutation(len(s)) if key(s[i]) not in seen]
    print('Eligible HF validation rows',len(ids),flush=True)
    ids=ids[:250000]
    assert len(ids)==250000
    seen.update(canonical(x[ids]))
    assert len(seen)==1136103
    np.savez('rep_test.npz',x=x[ids],y=y[ids])
    x,y,s,_=sample(sorted(Path('data').glob('train-*.parquet')),800000,18201)
    ix=[i for i,t in enumerate(s) if key(t) not in seen][:600000]
    assert len(ix)==600000
    seen.update(canonical(x[ix]))
    assert len(seen)==1736103
    np.savez('rep_fit.npz',x=x[ix],y=y[ix])
    print('Verified 1736103 distinct canonical inputs',flush=True)
    del seen
    np.save('rep_train_features.npy',extract(x[ix]))
    print('Training decomposition complete')

if __name__=='__main__':
    main()
