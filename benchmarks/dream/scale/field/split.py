"""Reconstruct the previous exclusions, sample disjoint new rows and seal the holdout."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dream_scale_data import sample

def key(s):
    b=bytes(s)
    return min(b,b.translate(TRANS)[::-1])
TRANS=bytes.maketrans(b'ACGT',b'TGCA')

def main():
    d=np.load('scaled.npz')
    seen={key(z) for z in np.r_[d['seq'],d['seqt']]}
    assert len(seen)==411103
    x,y,s,_=sample(['data/validation-00000-of-00001.parquet'],0,1729)
    ids=[i for i in np.random.default_rng(9067).permutation(len(s)) if key(s[i]) not in seen]
    old=ids[:50000]
    new=ids[50000:150000]
    assert np.array_equal(x[old],np.load('x.npy')[-50000:])
    seen.update(key(z) for z in s[old+new])
    assert len(seen)==561103
    np.savez('holdout.npz',x=x[new],y=y[new])
    x,y,s,_=sample(sorted(Path('data').glob('train-*.parquet')),420000,8432)
    ix=[i for i,t in enumerate(s) if key(t) not in seen][:325000]
    assert len(ix)==325000 and len({key(z) for z in s[ix]})==325000
    np.savez('second.npz',x=x[ix],y=y[ix])
    print('Disjoint canonical inputs checked, 300000 fit, 25000 tune, 100000 sealed.')

if __name__=='__main__':
    main()
