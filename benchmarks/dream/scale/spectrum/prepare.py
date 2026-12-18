"""Build a fresh 50k confirmation split, removing exact/RC overlap with prior data."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dream_scale_data import sample

def main():
    d=np.load('scaled.npz')
    assert (len(d['y']),len(d['yt']))==(340000,71103)
    xf,yf,s,_=sample(['data/validation-00000-of-00001.parquet'],0,1729)
    trans=bytes.maketrans(b'ACGT',b'TGCA')
    def key(z):
        z=bytes(z)
        return min(z,z.translate(trans)[::-1])
    seen={key(z) for z in np.r_[d['seq'],d['seqt']]}
    ix=[i for i in np.random.default_rng(9067).permutation(len(s)) if key(s[i]) not in seen][:50000]
    assert len({key(z) for z in s[ix]})==50000
    np.save('x.npy',np.vstack([d['x'],d['xt'],xf[ix]]))
    np.save('y.npy',np.r_[d['y'],d['yt'],yf[ix]])
if __name__=='__main__': main()
